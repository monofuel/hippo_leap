## Pure-Hippo quantized and floating-point linear (GEMV / batched GEMM) kernels.
## Supports Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, F16, BF16, F32.
## Uses token-major layout: x is [seqLen, nCols], dst is [seqLen, nRows].
## Compiles cleanly on both HIP GPU (wave32 multi-warp) and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_quant requires Nim's C++ backend. Build with `nim cpp`.".}

import
  hippo,
  ../model,
  ./[types, kernels_norm]

const
  RowsPerBlock* = GpuWarpsPerBlock # 8 output rows per 256-thread block (1 warp/row on wave32)

# ---------------------------------------------------------------------------
# Warp-cooperative row dot-product templates (work on both HIP wave32 & SIMPLE)
# ---------------------------------------------------------------------------

template warpDotLoop*(lane: cint, stride: cint, body: untyped) =
  ## Iterate sub-lane index `l` across 0..<32 cleanly on both wave32 (1 iter) and SIMPLE (32 iters).
  var l {.inject.} = lane
  while l < 32'i32:
    body
    l = l + stride

template finalizeWarpRow(acc: var cfloat, lane: cint, dstArr: untyped,
                         outIdx: cint, accumMode: static bool) =
  ## Reduce `acc` across the warp and write or accumulate into `dstArr[outIdx]`.
  when HippoWarpSize >= 32:
    acc = warpReduceSum(acc)
  if lane == 0'i32:
    when accumMode:
      dstArr[outIdx] = dstArr[outIdx] + acc
    else:
      dstArr[outIdx] = acc

# ---------------------------------------------------------------------------
# Q4_K dot product (144 bytes per 256 elements)
# ---------------------------------------------------------------------------

template q4kRowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                   rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  var blkIdx = 0'i32
  while blkIdx < nBlocks:
    let bs = rowBase + int64(blkIdx) * 144'i64
    let eb = blkIdx * 256'i32
    let ddm = hippoLoadU32(addr w[bs])
    let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
    let dMin = hippoHalfToFloat(uint16(ddm shr 16))
    let scales = cast[ptr UncheckedArray[uint8]](addr w[bs + 4])
    let qs = cast[ptr UncheckedArray[uint8]](addr w[bs + 16])
    var isIdx = 0'i32
    var qOff = 0'i32
    for grp in 0'i32 .. 3'i32:
      var sc0, mn0, sc1, mn1: uint8
      getScaleMinK4Device(isIdx, scales, sc0, mn0)
      getScaleMinK4Device(isIdx + 1'i32, scales, sc1, mn1)
      let d1 = dAll * cfloat(sc0)
      let m1 = dMin * cfloat(mn0)
      let d2 = dAll * cfloat(sc1)
      let m2 = dMin * cfloat(mn1)
      let xBase = eb + grp * 64'i32
      warpDotLoop(lane, laneStride):
        let qByte = qs[qOff + l]
        acc = hippoFmaf(d1 * cfloat(qByte and 0x0F'u8) - m1, xRow[xBase + l], acc)
        acc = hippoFmaf(d2 * cfloat(qByte shr 4'u8) - m2, xRow[xBase + 32'i32 + l], acc)
      isIdx = isIdx + 2'i32
      qOff = qOff + 32'i32
    blkIdx = blkIdx + 1'i32
  acc

# ---------------------------------------------------------------------------
# Q5_K dot product (176 bytes per 256 elements)
# ---------------------------------------------------------------------------

template q5kRowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                   rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  var blkIdx = 0'i32
  while blkIdx < nBlocks:
    let bs = rowBase + int64(blkIdx) * 176'i64
    let eb = blkIdx * 256'i32
    let ddm = hippoLoadU32(addr w[bs])
    let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
    let dMin = hippoHalfToFloat(uint16(ddm shr 16))
    let scales = cast[ptr UncheckedArray[uint8]](addr w[bs + 4])
    let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 16])
    let qs = cast[ptr UncheckedArray[uint8]](addr w[bs + 48])
    var isIdx = 0'i32
    var qOff = 0'i32
    var u1 = 1'u8
    var u2 = 2'u8
    for grp in 0'i32 .. 3'i32:
      var sc0, mn0, sc1, mn1: uint8
      getScaleMinK4Device(isIdx, scales, sc0, mn0)
      getScaleMinK4Device(isIdx + 1'i32, scales, sc1, mn1)
      let d1 = dAll * cfloat(sc0)
      let m1 = dMin * cfloat(mn0)
      let d2 = dAll * cfloat(sc1)
      let m2 = dMin * cfloat(mn1)
      let xBase = eb + grp * 64'i32
      warpDotLoop(lane, laneStride):
        let qByte = qs[qOff + l]
        let hByte = qh[l]
        let q0 = (qByte and 0x0F'u8) + (if (hByte and u1) != 0'u8: 16'u8 else: 0'u8)
        let q1 = (qByte shr 4'u8) + (if (hByte and u2) != 0'u8: 16'u8 else: 0'u8)
        acc = hippoFmaf(d1 * cfloat(q0) - m1, xRow[xBase + l], acc)
        acc = hippoFmaf(d2 * cfloat(q1) - m2, xRow[xBase + 32'i32 + l], acc)
      isIdx = isIdx + 2'i32
      qOff = qOff + 32'i32
      u1 = u1 shl 2'u8
      u2 = u2 shl 2'u8
    blkIdx = blkIdx + 1'i32
  acc

# ---------------------------------------------------------------------------
# Q6_K dot product (210 bytes per 256 elements)
# ---------------------------------------------------------------------------

template q6kRowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                   rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  var blkIdx = 0'i32
  while blkIdx < nBlocks:
    let bs = rowBase + int64(blkIdx) * 210'i64
    let eb = blkIdx * 256'i32
    let ql = cast[ptr UncheckedArray[uint8]](addr w[bs])
    let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 128])
    let sc = cast[ptr UncheckedArray[int8]](addr w[bs + 192])
    let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
    for half in 0'i32 .. 1'i32:
      let qlBase = half * 64'i32
      let qhBase = half * 32'i32
      let scBase = half * 8'i32
      let xBase = eb + half * 128'i32
      warpDotLoop(lane, laneStride):
        let isOff = l shr 4'i32
        let ql0 = ql[qlBase + l]
        let ql1 = ql[qlBase + 32'i32 + l]
        let qhb = qh[qhBase + l]
        let q1 = cint((ql0 and 0x0F'u8) or (((qhb shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32
        let q2 = cint((ql1 and 0x0F'u8) or (((qhb shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32
        let q3 = cint((ql0 shr 4'u8) or (((qhb shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32
        let q4 = cint((ql1 shr 4'u8) or (((qhb shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32
        acc = hippoFmaf(dScale * cfloat(sc[scBase + isOff]) * cfloat(q1), xRow[xBase + l], acc)
        acc = hippoFmaf(dScale * cfloat(sc[scBase + isOff + 2'i32]) * cfloat(q2), xRow[xBase + 32'i32 + l], acc)
        acc = hippoFmaf(dScale * cfloat(sc[scBase + isOff + 4'i32]) * cfloat(q3), xRow[xBase + 64'i32 + l], acc)
        acc = hippoFmaf(dScale * cfloat(sc[scBase + isOff + 6'i32]) * cfloat(q4), xRow[xBase + 96'i32 + l], acc)
    blkIdx = blkIdx + 1'i32
  acc

# ---------------------------------------------------------------------------
# Q8_0 dot product (34 bytes per 32 elements)
# ---------------------------------------------------------------------------

template q8_0RowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                    rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  var blkIdx = 0'i32
  while blkIdx < nBlocks:
    let bs = rowBase + int64(blkIdx) * 34'i64
    let eb = blkIdx * 32'i32
    let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
    warpDotLoop(lane, laneStride):
      let q = cast[int8](w[bs + 2 + int64(l)])
      acc = hippoFmaf(dScale * cfloat(q), xRow[eb + l], acc)
    blkIdx = blkIdx + 1'i32
  acc

# ---------------------------------------------------------------------------
# Q5_0 dot product (22 bytes per 32 elements)
# ---------------------------------------------------------------------------

template q5_0RowDot(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                    rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  var blkIdx = 0'i32
  while blkIdx < nBlocks:
    let bs = rowBase + int64(blkIdx) * 22'i64
    let eb = blkIdx * 32'i32
    let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
    let qh = hippoLoadU32(addr w[bs + 2])
    warpDotLoop(lane, laneStride):
      let j = l and 15'i32
      let qByte = w[bs + 6 + int64(j)]
      if l < 16'i32:
        let hi = ((qh shr uint32(j)) and 1'u32) shl 4'u32
        let q = cint((uint32(qByte and 0x0F'u8) or hi)) - 16'i32
        acc = hippoFmaf(dScale * cfloat(q), xRow[eb + l], acc)
      else:
        let hi = ((qh shr uint32(j + 12'i32)) and 0x10'u32)
        let q = cint((uint32(qByte shr 4'u8) or hi)) - 16'i32
        acc = hippoFmaf(dScale * cfloat(q), xRow[eb + l], acc)
    blkIdx = blkIdx + 1'i32
  acc

# ---------------------------------------------------------------------------
# IQ4_NL dot product (18 bytes per 32 elements)
# ---------------------------------------------------------------------------

proc iq4nlLut(idx: uint8): cfloat {.hippoDeviceInline.} =
  ## Non-linear 4-bit lookup table for IQ4_NL.
  case idx
  of 0'u8: -127.0'f32
  of 1'u8: -104.0'f32
  of 2'u8: -83.0'f32
  of 3'u8: -65.0'f32
  of 4'u8: -49.0'f32
  of 5'u8: -35.0'f32
  of 6'u8: -22.0'f32
  of 7'u8: -10.0'f32
  of 8'u8: 1.0'f32
  of 9'u8: 13.0'f32
  of 10'u8: 25.0'f32
  of 11'u8: 38.0'f32
  of 12'u8: 53.0'f32
  of 13'u8: 69.0'f32
  of 14'u8: 89.0'f32
  else: 113.0'f32

template iq4nlRowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                     rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  var blkIdx = 0'i32
  while blkIdx < nBlocks:
    let bs = rowBase + int64(blkIdx) * 18'i64
    let eb = blkIdx * 32'i32
    let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
    warpDotLoop(lane, laneStride):
      let j = l and 15'i32
      let qByte = w[bs + 2 + int64(j)]
      let nib = if l < 16'i32: (qByte and 0x0F'u8) else: (qByte shr 4'u8)
      acc = hippoFmaf(dScale * iq4nlLut(nib), xRow[eb + l], acc)
    blkIdx = blkIdx + 1'i32
  acc

# ---------------------------------------------------------------------------
# Q2_K / Q3_K dot products (kept for TinyLlama / Llama regression compatibility)
# ---------------------------------------------------------------------------

template q2kRowDot(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                   rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  var blkIdx = 0'i32
  while blkIdx < nBlocks:
    let bs = rowBase + int64(blkIdx) * 84'i64
    let eb = blkIdx * 256'i32
    let ddm = hippoLoadU32(addr w[bs + 80])
    let d = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
    let dmin = hippoHalfToFloat(uint16(ddm shr 16))
    for half in 0'i32 .. 1'i32:
      let qOff = bs + 16 + int64(half) * 32'i64
      let scBase = bs + int64(half) * 8'i64
      let xBase = eb + half * 128'i32
      warpDotLoop(lane, laneStride):
        let qByte = w[qOff + int64(l)]
        let sub = l shr 4'i32
        let s0 = w[scBase + int64(sub)]
        let s1 = w[scBase + int64(sub + 2'i32)]
        let s2 = w[scBase + int64(sub + 4'i32)]
        let s3 = w[scBase + int64(sub + 6'i32)]
        acc = hippoFmaf(d * cfloat(s0 and 0x0F'u8) * cfloat(qByte and 3'u8) - dmin * cfloat(s0 shr 4'u8),
                        xRow[xBase + l], acc)
        acc = hippoFmaf(d * cfloat(s1 and 0x0F'u8) * cfloat((qByte shr 2'u8) and 3'u8) - dmin * cfloat(s1 shr 4'u8),
                        xRow[xBase + 32'i32 + l], acc)
        acc = hippoFmaf(d * cfloat(s2 and 0x0F'u8) * cfloat((qByte shr 4'u8) and 3'u8) - dmin * cfloat(s2 shr 4'u8),
                        xRow[xBase + 64'i32 + l], acc)
        acc = hippoFmaf(d * cfloat(s3 and 0x0F'u8) * cfloat((qByte shr 6'u8) and 3'u8) - dmin * cfloat(s3 shr 4'u8),
                        xRow[xBase + 96'i32 + l], acc)
    blkIdx = blkIdx + 1'i32
  acc

template q3kRowDot(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                   rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  var blkIdx = 0'i32
  while blkIdx < nBlocks:
    let bs = rowBase + int64(blkIdx) * 110'i64
    let eb = blkIdx * 256'i32
    let dAll = hippoHalfToFloat(uint16(w[bs + 108]) or (uint16(w[bs + 109]) shl 8))
    let a0 = hippoLoadU32(addr w[bs + 96])
    let a1 = hippoLoadU32(addr w[bs + 100])
    let a2 = hippoLoadU32(addr w[bs + 104])
    const Km1 = 0x03030303'u32
    const Km2 = 0x0F0F0F0F'u32
    let sc0 = (a0 and Km2) or (((a2 shr 0'u32) and Km1) shl 4'u32)
    let sc1 = (a1 and Km2) or (((a2 shr 2'u32) and Km1) shl 4'u32)
    let sc2 = ((a0 shr 4'u32) and Km2) or (((a2 shr 4'u32) and Km1) shl 4'u32)
    let sc3 = ((a1 shr 4'u32) and Km2) or (((a2 shr 6'u32) and Km1) shl 4'u32)
    for half in 0'i32 .. 1'i32:
      let qOff = bs + 32 + int64(half) * 32'i64
      let xBase = eb + half * 128'i32
      let mBase = uint8(half * 4'i32)
      warpDotLoop(lane, laneStride):
        let qByte = w[qOff + int64(l)]
        let hByte = w[bs + int64(l)]
        let sub = l shr 4'i32
        let wLo = if half == 0'i32: sc0 else: sc2
        let wHi = if half == 0'i32: sc1 else: sc3
        let s0 = cint((wLo shr uint32(sub * 8'i32)) and 0xFF'u32) - 32'i32
        let s1 = cint((wLo shr uint32((sub + 2'i32) * 8'i32)) and 0xFF'u32) - 32'i32
        let s2 = cint((wHi shr uint32(sub * 8'i32)) and 0xFF'u32) - 32'i32
        let s3 = cint((wHi shr uint32((sub + 2'i32) * 8'i32)) and 0xFF'u32) - 32'i32
        let q0 = cint(qByte and 3'u8) - (if ((hByte shr (mBase + 0'u8)) and 1'u8) != 0'u8: 0'i32 else: 4'i32)
        let q1 = cint((qByte shr 2'u8) and 3'u8) - (if ((hByte shr (mBase + 1'u8)) and 1'u8) != 0'u8: 0'i32 else: 4'i32)
        let q2 = cint((qByte shr 4'u8) and 3'u8) - (if ((hByte shr (mBase + 2'u8)) and 1'u8) != 0'u8: 0'i32 else: 4'i32)
        let q3 = cint((qByte shr 6'u8) and 3'u8) - (if ((hByte shr (mBase + 3'u8)) and 1'u8) != 0'u8: 0'i32 else: 4'i32)
        acc = hippoFmaf(dAll * cfloat(s0 * q0), xRow[xBase + l], acc)
        acc = hippoFmaf(dAll * cfloat(s1 * q1), xRow[xBase + 32'i32 + l], acc)
        acc = hippoFmaf(dAll * cfloat(s2 * q2), xRow[xBase + 64'i32 + l], acc)
        acc = hippoFmaf(dAll * cfloat(s3 * q3), xRow[xBase + 96'i32 + l], acc)
    blkIdx = blkIdx + 1'i32
  acc

# ---------------------------------------------------------------------------
# Generic quantized & floating-point GEMV/GEMM kernels (grid.x = row blocks, grid.y = seqLen)
# ---------------------------------------------------------------------------

template defineQuantLinearKernel(procName: untyped, blockElems: static int,
                                 blockBytes: static int, dotExpr: untyped,
                                 accumMode: static bool) =
  proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                nCols, nRows: cint) {.hippoGlobal.} =
    let tid = cint(threadIdx.x)
    when HippoWarpSize >= 32:
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let laneStride = 32'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    else:
      let lane = 0'i32
      let laneStride = 1'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
      if tid >= RowsPerBlock.cint:
        return
    if row >= nRows:
      return
    let tok = cint(blockIdx.y)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let nBlocks = nCols div blockElems.cint
    let rowBase = int64(row) * int64(nBlocks) * int64(blockBytes)
    var acc = dotExpr(w, xRow, rowBase, nBlocks, lane, laneStride)
    finalizeWarpRow(acc, lane, dst, tok * nRows + row, accumMode)

defineQuantLinearKernel(linearQ4KKernel, 256, 144, q4kRowDot, false)
defineQuantLinearKernel(linearQ4KAccumKernel, 256, 144, q4kRowDot, true)
defineQuantLinearKernel(linearQ5KKernel, 256, 176, q5kRowDot, false)
defineQuantLinearKernel(linearQ5KAccumKernel, 256, 176, q5kRowDot, true)
defineQuantLinearKernel(linearQ6KKernel, 256, 210, q6kRowDot, false)
defineQuantLinearKernel(linearQ6KAccumKernel, 256, 210, q6kRowDot, true)
defineQuantLinearKernel(linearQ8_0Kernel, 32, 34, q8_0RowDot, false)
defineQuantLinearKernel(linearQ8_0AccumKernel, 32, 34, q8_0RowDot, true)
defineQuantLinearKernel(linearQ5_0Kernel, 32, 22, q5_0RowDot, false)
defineQuantLinearKernel(linearQ5_0AccumKernel, 32, 22, q5_0RowDot, true)
defineQuantLinearKernel(linearIQ4NLKernel, 32, 18, iq4nlRowDot, false)
defineQuantLinearKernel(linearIQ4NLAccumKernel, 32, 18, iq4nlRowDot, true)
defineQuantLinearKernel(linearQ2KKernel, 256, 84, q2kRowDot, false)
defineQuantLinearKernel(linearQ2KAccumKernel, 256, 84, q2kRowDot, true)
defineQuantLinearKernel(linearQ3KKernel, 256, 110, q3kRowDot, false)
defineQuantLinearKernel(linearQ3KAccumKernel, 256, 110, q3kRowDot, true)

proc linearF32Kernel(dstData, xData, wData: ptr cfloat,
                     nCols, nRows: cint, accumFlag: cint) {.hippoGlobal.} =
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let stride = 32'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
  else:
    let lane = 0'i32
    let stride = 1'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
    if tid >= RowsPerBlock.cint:
      return
  if row >= nRows:
    return
  let tok = cint(blockIdx.y)
  let w = cast[ptr UncheckedArray[cfloat]](wData)
  let x = cast[ptr UncheckedArray[cfloat]](xData)
  let dst = cast[ptr UncheckedArray[cfloat]](dstData)
  let xBase = tok * nCols
  let wBase = int64(row) * int64(nCols)
  var acc = 0.0'f32
  var c = lane
  while c < nCols:
    acc = hippoFmaf(w[wBase + int64(c)], x[xBase + c], acc)
    c = c + stride
  when HippoWarpSize >= 32:
    acc = warpReduceSum(acc)
  if lane == 0'i32:
    let outIdx = tok * nRows + row
    if accumFlag != 0'i32:
      dst[outIdx] = dst[outIdx] + acc
    else:
      dst[outIdx] = acc

proc linearF16Kernel(dstData, xData: ptr cfloat, wData: ptr uint16,
                     nCols, nRows: cint, accumFlag: cint) {.hippoGlobal.} =
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let stride = 32'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
  else:
    let lane = 0'i32
    let stride = 1'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
    if tid >= RowsPerBlock.cint:
      return
  if row >= nRows:
    return
  let tok = cint(blockIdx.y)
  let w = cast[ptr UncheckedArray[uint16]](wData)
  let x = cast[ptr UncheckedArray[cfloat]](xData)
  let dst = cast[ptr UncheckedArray[cfloat]](dstData)
  let xBase = tok * nCols
  let wBase = int64(row) * int64(nCols)
  var acc = 0.0'f32
  var c = lane
  while c < nCols:
    acc = hippoFmaf(hippoHalfToFloat(w[wBase + int64(c)]), x[xBase + c], acc)
    c = c + stride
  when HippoWarpSize >= 32:
    acc = warpReduceSum(acc)
  if lane == 0'i32:
    let outIdx = tok * nRows + row
    if accumFlag != 0'i32:
      dst[outIdx] = dst[outIdx] + acc
    else:
      dst[outIdx] = acc

proc linearBf16Kernel(dstData, xData: ptr cfloat, wData: ptr uint16,
                      nCols, nRows: cint, accumFlag: cint) {.hippoGlobal.} =
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let stride = 32'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
  else:
    let lane = 0'i32
    let stride = 1'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
    if tid >= RowsPerBlock.cint:
      return
  if row >= nRows:
    return
  let tok = cint(blockIdx.y)
  let w = cast[ptr UncheckedArray[uint16]](wData)
  let x = cast[ptr UncheckedArray[cfloat]](xData)
  let dst = cast[ptr UncheckedArray[cfloat]](dstData)
  let xBase = tok * nCols
  let wBase = int64(row) * int64(nCols)
  var acc = 0.0'f32
  var c = lane
  while c < nCols:
    acc = hippoFmaf(bf16BitsToFloat(w[wBase + int64(c)]), x[xBase + c], acc)
    c = c + stride
  when HippoWarpSize >= 32:
    acc = warpReduceSum(acc)
  if lane == 0'i32:
    let outIdx = tok * nRows + row
    if accumFlag != 0'i32:
      dst[outIdx] = dst[outIdx] + acc
    else:
      dst[outIdx] = acc

# ---------------------------------------------------------------------------
# Fused Gate+Up+SiLU kernel for Q4_K (reads activation x once for dense FFN)
# ---------------------------------------------------------------------------

proc fusedGateUpSiluQ4KKernel(dstData, xData: ptr cfloat,
                              gateW, upW: ptr uint8,
                              nCols, nRows: cint) {.hippoGlobal.} =
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let laneStride = 32'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
  else:
    let lane = 0'i32
    let laneStride = 1'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
    if tid >= RowsPerBlock.cint:
      return
  if row >= nRows:
    return
  let tok = cint(blockIdx.y)
  let gw = cast[ptr UncheckedArray[uint8]](gateW)
  let uw = cast[ptr UncheckedArray[uint8]](upW)
  let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
  let dst = cast[ptr UncheckedArray[cfloat]](dstData)
  let nBlocks = nCols div 256'i32
  let rowBase = int64(row) * int64(nBlocks) * 144'i64
  var gAcc = q4kRowDot(gw, xRow, rowBase, nBlocks, lane, laneStride)
  var uAcc = q4kRowDot(uw, xRow, rowBase, nBlocks, lane, laneStride)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    dst[tok * nRows + row] = (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

# ---------------------------------------------------------------------------
# Public host dispatch helpers
# ---------------------------------------------------------------------------

proc linearBlockDim(): Dim3 =
  ## Return the thread block size matching the active Hippo runtime.
  when HippoWarpSize >= 32:
    newDim3(GpuBlockSize.uint32)
  else:
    newDim3(RowsPerBlock.uint32)

proc gpuLinear*(dst, x: pointer, w: GpuQuantMatrix, seqLen: int,
                stream: HippoStream, accum = false) =
  ## Compute dst[t, r] = dot(w[r], x[t]) (or += if accum) for all tokens 0..<seqLen.
  let grid = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32, seqLen.uint32)
  let blk = linearBlockDim()
  var dPtr = dst; var xPtr = x; var wPtr = w.buf.devPtr
  var nc = w.nCols.cint; var nr = w.nRows.cint
  var accFlag = (if accum: 1'i32 else: 0'i32)
  case w.qType
  of GgmlTypeF32:
    hippoLaunchKernel(linearF32Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, accFlag))
  of GgmlTypeF16:
    hippoLaunchKernel(linearF16Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, accFlag))
  of GgmlTypeBF16:
    hippoLaunchKernel(linearBf16Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, accFlag))
  of GgmlTypeQ4K:
    if accum:
      hippoLaunchKernel(linearQ4KAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      hippoLaunchKernel(linearQ4KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ5K:
    if accum:
      hippoLaunchKernel(linearQ5KAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      hippoLaunchKernel(linearQ5KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ6K:
    if accum:
      hippoLaunchKernel(linearQ6KAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      hippoLaunchKernel(linearQ6KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ8_0:
    if accum:
      hippoLaunchKernel(linearQ8_0AccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      hippoLaunchKernel(linearQ8_0Kernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ5_0:
    if accum:
      hippoLaunchKernel(linearQ5_0AccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      hippoLaunchKernel(linearQ5_0Kernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeIQ4NL:
    if accum:
      hippoLaunchKernel(linearIQ4NLAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      hippoLaunchKernel(linearIQ4NLKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ2K:
    if accum:
      hippoLaunchKernel(linearQ2KAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      hippoLaunchKernel(linearQ2KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ3K:
    if accum:
      hippoLaunchKernel(linearQ3KAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      hippoLaunchKernel(linearQ3KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  else:
    raise newException(ValueError, "unsupported quant type for GPU linear: " & $w.qType)

proc gpuFusedGateUpSilu*(dst, x, tmpUp: pointer, wGate, wUp: GpuQuantMatrix,
                         seqLen: int, stream: HippoStream) =
  ## Compute dst = silu(wGate * x) * (wUp * x), using a fused Q4_K kernel when both match.
  if wGate.qType == GgmlTypeQ4K and wUp.qType == GgmlTypeQ4K:
    let grid = newDim3(((wGate.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32, seqLen.uint32)
    let blk = linearBlockDim()
    var dPtr = dst; var xPtr = x
    var gPtr = wGate.buf.devPtr; var uPtr = wUp.buf.devPtr
    var nc = wGate.nCols.cint; var nr = wGate.nRows.cint
    hippoLaunchKernel(fusedGateUpSiluQ4KKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr))
  else:
    gpuLinear(dst, x, wGate, seqLen, stream)
    gpuLinear(tmpUp, x, wUp, seqLen, stream)
    gpuSiluMul(dst, dst, tmpUp, wGate.nRows * seqLen, stream)
