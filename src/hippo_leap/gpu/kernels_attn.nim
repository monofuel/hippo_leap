## Pure-Hippo RoPE, FP16 KV cache store, and GQA decode/prefill attention kernels.
## Token-major layout: Q is [seqLen, nHead, headDim], FP16 KV cache is [maxLen, nHeadKv, headDim].
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_attn requires Nim's C++ backend. Build with `nim cpp`.".}

import hippo except hippoLoadU32, hippoLoadU64, hippoLoadF32x4
import
  std/math,
  ./[types, kernels_norm, kernels_quant]

# ---------------------------------------------------------------------------
# RoPE kernel (supports both NeoX half-split and standard adjacent pairs)
# ---------------------------------------------------------------------------

proc ropeKernel(data: ptr cfloat, nHeads, headDim, ropeDim,
                startPos, seqLen: cint, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Apply rotary position embeddings in-place across seqLen tokens starting at startPos.
  let halfRope = ropeDim shr 1'i32
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * nHeads * halfRope
  if idx >= total:
    return
  let pair = idx mod halfRope
  let rem = idx div halfRope
  let h = rem mod nHeads
  let t = rem div nHeads
  let pos = cfloat(startPos + t)
  let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
  let angle = pos * invFreq
  let c = hippoCos(angle)
  let s = hippoSin(angle)
  let arr = cast[ptr UncheckedArray[cfloat]](data)
  let base = (t * nHeads + h) * headDim
  if neoxFlag != 0'i32:
    let x0 = arr[base + pair]
    let x1 = arr[base + pair + halfRope]
    arr[base + pair] = x0 * c - x1 * s
    arr[base + pair + halfRope] = x0 * s + x1 * c
  else:
    let p2 = pair * 2'i32
    let x0 = arr[base + p2]
    let x1 = arr[base + p2 + 1'i32]
    arr[base + p2] = x0 * c - x1 * s
    arr[base + p2 + 1'i32] = x0 * s + x1 * c

proc gpuRope*(data: pointer, nHeads, headDim, ropeDim, startPos, seqLen: int,
              freqBase: float32, neox: bool, stream: HippoStream) =
  ## Apply rotary position embeddings in-place over [seqLen, nHeads, headDim].
  let halfRope = ropeDim shr 1
  if halfRope <= 0:
    return
  let total = seqLen * nHeads * halfRope
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = data
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var sp = startPos.cint; var sl = seqLen.cint
  var fb = freqBase.cfloat
  var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(ropeKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, nh, hd, rd, sp, sl, fb, nf))

proc ropePosKernel(data: ptr cfloat, posPtr: ptr cint, nHeads, headDim, ropeDim,
                   seqLen: cint, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## RoPE kernel reading startPos from a device pointer (for HIP Graph decode replay).
  let startPos = posPtr[]
  let halfRope = ropeDim shr 1'i32
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * nHeads * halfRope
  if idx >= total:
    return
  let pair = idx mod halfRope
  let rem = idx div halfRope
  let h = rem mod nHeads
  let t = rem div nHeads
  let pos = cfloat(startPos + t)
  let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
  let angle = pos * invFreq
  let c = hippoCos(angle)
  let s = hippoSin(angle)
  let arr = cast[ptr UncheckedArray[cfloat]](data)
  let base = (t * nHeads + h) * headDim
  if neoxFlag != 0'i32:
    let x0 = arr[base + pair]
    let x1 = arr[base + pair + halfRope]
    arr[base + pair] = x0 * c - x1 * s
    arr[base + pair + halfRope] = x0 * s + x1 * c
  else:
    let p2 = pair * 2'i32
    let x0 = arr[base + p2]
    let x1 = arr[base + p2 + 1'i32]
    arr[base + p2] = x0 * c - x1 * s
    arr[base + p2 + 1'i32] = x0 * s + x1 * c

proc gpuRopeDevPos*(data, posBuf: pointer, nHeads, headDim, ropeDim, seqLen: int,
                    freqBase: float32, neox: bool, stream: HippoStream) =
  ## Apply RoPE reading startPos from device buffer posBuf (HIP Graph compatible).
  let halfRope = ropeDim shr 1
  if halfRope <= 0:
    return
  let total = seqLen * nHeads * halfRope
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = data; var pPtr = posBuf
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var sl = seqLen.cint; var fb = freqBase.cfloat
  var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(ropePosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, pPtr, nh, hd, rd, sl, fb, nf))

# ---------------------------------------------------------------------------
# FP16 KV cache store: converts F32 [seqLen, kvDim] -> FP16 cache[startPos ..< startPos + seqLen, kvDim]
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Split-layout Q8_0 KV cache helpers (int8[maxCtx * kvDim] + fp16 scales at +kvScaleOffBytes)
# ---------------------------------------------------------------------------

template kvQuantStoreGroupQ8*(cacheBase: pointer, scaleOffBytes: int64,
                              dstElemOff: int64, valExpr: cfloat,
                              tid: int, active: bool, sAbs: untyped) =
  ## Quantize 32 consecutive elements across lanes 0..31 of a warp into int8 + FP16 scale.
  ## All threads in the block must reach this template when HippoWarpSize < 32.
  block:
    let v = if active: valExpr else: 0.0'f32
    var m = if active: hippoFabsf(v) else: 0.0'f32
    when HippoWarpSize >= 32:
      m = hippoFmaxf(m, shflXor(m, 16'i32))
      m = hippoFmaxf(m, shflXor(m, 8'i32))
      m = hippoFmaxf(m, shflXor(m, 4'i32))
      m = hippoFmaxf(m, shflXor(m, 2'i32))
      m = hippoFmaxf(m, shflXor(m, 1'i32))
    else:
      hippoSyncthreads()
      sAbs[tid] = m
      hippoSyncthreads()
      let gBase = tid and (not 31)
      var gi = 0
      m = 0.0'f32
      while gi < 32:
        m = hippoFmaxf(m, sAbs[gBase + gi])
        gi += 1
      hippoSyncthreads()
    if active:
      let sc = m * (1.0'f32 / 127.0'f32)
      let invSc = if m > 0.0'f32: 127.0'f32 / m else: 0.0'f32
      let qf = v * invSc
      let qi = cint(if qf >= 0.0'f32: qf + 0.5'f32 else: qf - 0.5'f32)
      let qc = if qi > 127'i32: 127'i32 elif qi < -127'i32: -127'i32 else: qi
      cast[ptr UncheckedArray[int8]](cacheBase)[dstElemOff] = int8(qc)
      if (tid and 31) == 0:
        let scArr = cast[ptr UncheckedArray[uint16]](cast[uint](cacheBase) + uint(scaleOffBytes))
        scArr[dstElemOff shr 5] = hippoFloatToHalf(sc)

template kvLoadElemQ8*(cacheBase: pointer, scaleOffBytes: int64, elemOff: int64): cfloat =
  ## Dequantize a single Q8_0 KV element from split-layout cache.
  block:
    let q = cast[ptr UncheckedArray[int8]](cacheBase)[elemOff]
    let scArr = cast[ptr UncheckedArray[uint16]](cast[uint](cacheBase) + uint(scaleOffBytes))
    cfloat(q) * hippoHalfToFloat(scArr[elemOff shr 5])

template kvLoadHalf4Q8*(cacheBase: pointer, scaleOffBytes: int64, elemOff: int64): uint64 =
  ## Load 4 consecutive 4-byte-aligned Q8_0 KV elements and dequantize to 4 packed FP16s (uint64).
  block:
    let q4 =
      when declared(hippoLoadU32Aligned):
        hippoLoadU32Aligned(addr cast[ptr UncheckedArray[uint8]](cacheBase)[elemOff])
      elif declared(hippoLoadU32):
        hippoLoadU32(addr cast[ptr UncheckedArray[uint8]](cacheBase)[elemOff])
      else:
        cast[ptr uint32](addr cast[ptr UncheckedArray[uint8]](cacheBase)[elemOff])[]
    let scArr = cast[ptr UncheckedArray[uint16]](cast[uint](cacheBase) + uint(scaleOffBytes))
    let sc = hippoHalfToFloat(scArr[elemOff shr 5])
    let f0 = cfloat(cast[int8](uint8(q4 and 0xFF'u32))) * sc
    let f1 = cfloat(cast[int8](uint8((q4 shr 8'u32) and 0xFF'u32))) * sc
    let f2 = cfloat(cast[int8](uint8((q4 shr 16'u32) and 0xFF'u32))) * sc
    let f3 = cfloat(cast[int8](uint8(q4 shr 24'u32))) * sc
    when declared(wmmaPackHalf4Dev):
      wmmaPackHalf4Dev(f0, f1, f2, f3)
    else:
      uint64(hippoFloatToHalf(f0)) or
      (uint64(hippoFloatToHalf(f1)) shl 16'u64) or
      (uint64(hippoFloatToHalf(f2)) shl 32'u64) or
      (uint64(hippoFloatToHalf(f3)) shl 48'u64)

proc storeKvPosQ8Kernel(kCache, vCache: ptr uint8, kSrc, vSrc: ptr cfloat, posPtr: ptr cint,
                        kvDim, seqLen: cint, kvScaleOffBytes: int64) {.hippoGlobal.} =
  ## Append K/V vectors as split-layout Q8_0 to cache reading startPos from a device pointer.
  var sAbs {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = posPtr[]
  let tid = int(threadIdx.x)
  let warpInBlk = cint(tid shr 5)
  let lane = cint(tid and 31)
  let blkIdx = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpInBlk
  let blocksPerTok = kvDim shr 5'i32
  let totalBlocks = seqLen * blocksPerTok
  let active = blkIdx < totalBlocks
  var srcOff = 0'i32
  var dstOff = 0'i64
  if active:
    let t = blkIdx div blocksPerTok
    let bInTok = blkIdx mod blocksPerTok
    let col = (bInTok shl 5'i32) + lane
    srcOff = t * kvDim + col
    dstOff = int64(startPos + t) * int64(kvDim) + int64(col)
  let kVal = if active: cast[ptr UncheckedArray[cfloat]](kSrc)[srcOff] else: 0.0'f32
  let vVal = if active: cast[ptr UncheckedArray[cfloat]](vSrc)[srcOff] else: 0.0'f32
  kvQuantStoreGroupQ8(kCache, kvScaleOffBytes, dstOff, kVal, tid, active, sAbs)
  kvQuantStoreGroupQ8(vCache, kvScaleOffBytes, dstOff, vVal, tid, active, sAbs)

proc storeKvQ8Kernel(kCache, vCache: ptr uint8, kSrc, vSrc: ptr cfloat,
                     kvDim, startPos, seqLen: cint, kvScaleOffBytes: int64) {.hippoGlobal.} =
  ## Append K/V vectors as split-layout Q8_0 to the layer KV cache starting at startPos.
  var sAbs {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpInBlk = cint(tid shr 5)
  let lane = cint(tid and 31)
  let blkIdx = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpInBlk
  let blocksPerTok = kvDim shr 5'i32
  let totalBlocks = seqLen * blocksPerTok
  let active = blkIdx < totalBlocks
  var srcOff = 0'i32
  var dstOff = 0'i64
  if active:
    let t = blkIdx div blocksPerTok
    let bInTok = blkIdx mod blocksPerTok
    let col = (bInTok shl 5'i32) + lane
    srcOff = t * kvDim + col
    dstOff = int64(startPos + t) * int64(kvDim) + int64(col)
  let kVal = if active: cast[ptr UncheckedArray[cfloat]](kSrc)[srcOff] else: 0.0'f32
  let vVal = if active: cast[ptr UncheckedArray[cfloat]](vSrc)[srcOff] else: 0.0'f32
  kvQuantStoreGroupQ8(kCache, kvScaleOffBytes, dstOff, kVal, tid, active, sAbs)
  kvQuantStoreGroupQ8(vCache, kvScaleOffBytes, dstOff, vVal, tid, active, sAbs)

proc storeKvPosKernel(kCache, vCache: ptr uint16, kSrc, vSrc: ptr cfloat, posPtr: ptr cint,
                      kvDim, seqLen: cint) {.hippoGlobal.} =
  ## Append K/V vectors as FP16 to cache reading startPos from a device pointer.
  let startPos = posPtr[]
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * kvDim
  if idx >= total:
    return
  let t = idx div kvDim
  let c = idx mod kvDim
  let dstOff = (startPos + t) * kvDim + c
  cast[ptr UncheckedArray[uint16]](kCache)[dstOff] =
    hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](kSrc)[idx])
  cast[ptr UncheckedArray[uint16]](vCache)[dstOff] =
    hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](vSrc)[idx])

proc gpuStoreKvDevPos*(kCache, vCache, kSrc, vSrc, posBuf: pointer,
                       kvDim, seqLen: int, stream: HippoStream,
                       kvScaleOffBytes = 0) =
  ## Append seqLen token K/V vectors as FP16 or Q8_0 reading startPos from posBuf (HIP Graph compatible).
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var pp = posBuf
  var kd = kvDim.cint; var sl = seqLen.cint
  if kvScaleOffBytes > 0:
    let totalBlocks = seqLen * (kvDim div 32)
    let grid = newDim3(((totalBlocks + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32)
    var scOff = int64(kvScaleOffBytes)
    hippoLaunchKernel(storeKvPosQ8Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, pp, kd, sl, scOff))
  else:
    let total = seqLen * kvDim
    let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
    hippoLaunchKernel(storeKvPosKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, pp, kd, sl))

proc storeKvKernel(kCache, vCache: ptr uint16, kSrc, vSrc: ptr cfloat,
                   kvDim, startPos, seqLen: cint) {.hippoGlobal.} =
  ## Append K/V vectors as FP16 to the layer KV cache starting at startPos.
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * kvDim
  if idx >= total:
    return
  let t = idx div kvDim
  let c = idx mod kvDim
  let dstOff = (startPos + t) * kvDim + c
  cast[ptr UncheckedArray[uint16]](kCache)[dstOff] =
    hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](kSrc)[idx])
  cast[ptr UncheckedArray[uint16]](vCache)[dstOff] =
    hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](vSrc)[idx])

proc gpuStoreKv*(kCache, vCache, kSrc, vSrc: pointer,
                 kvDim, startPos, seqLen: int, stream: HippoStream,
                 kvScaleOffBytes = 0) =
  ## Append seqLen token K/V vectors as FP16 or Q8_0 to the layer KV cache starting at startPos.
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc
  var kd = kvDim.cint; var sp = startPos.cint; var sl = seqLen.cint
  if kvScaleOffBytes > 0:
    let totalBlocks = seqLen * (kvDim div 32)
    let grid = newDim3(((totalBlocks + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32)
    var scOff = int64(kvScaleOffBytes)
    hippoLaunchKernel(storeKvQ8Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, kd, sp, sl, scOff))
  else:
    let total = seqLen * kvDim
    let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
    hippoLaunchKernel(storeKvKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, kd, sp, sl))

# ---------------------------------------------------------------------------
# Fused Q-prep (optional DeinterleaveQGate + optional RMSNorm + RoPE) and
# Fused KV-prep (optional K RMSNorm + K RoPE + FP16 K/V cache store).
# Cuts 4 kernel launches and 6 intermediate global round-trips per attention layer.
# ---------------------------------------------------------------------------

template ropeElemFromShared*(sBuf: untyped, d, ropeDim: cint,
                             posF, freqBase: cfloat, neoxFlag: cint): cfloat =
  ## Apply NeoX or adjacent-pair RoPE to element d from shared memory sBuf[0..<headDim].
  block:
    var outV = sBuf[int(d)]
    if d < ropeDim:
      let halfRope = ropeDim shr 1'i32
      if neoxFlag != 0'i32:
        let pair = if d < halfRope: d else: d - halfRope
        let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
        let angle = posF * invFreq
        let c = hippoCos(angle)
        let s = hippoSin(angle)
        let x0 = sBuf[int(pair)]
        let x1 = sBuf[int(pair + halfRope)]
        outV = if d < halfRope: x0 * c - x1 * s else: x0 * s + x1 * c
      else:
        let pair = d shr 1'i32
        let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
        let angle = posF * invFreq
        let c = hippoCos(angle)
        let s = hippoSin(angle)
        let x0 = sBuf[int(pair * 2'i32)]
        let x1 = sBuf[int(pair * 2'i32 + 1'i32)]
        outV = if (d and 1'i32) == 0'i32: x0 * c - x1 * s else: x0 * s + x1 * c
    outV

template headRmsNormAndRopeBody*(qValExpr: cfloat, normWPtr: ptr cfloat,
                                 tid: int, d, headDim, ropeDim: cint,
                                 posF, eps, freqBase: cfloat, neoxFlag: cint,
                                 sSq, sHead: untyped): cfloat =
  ## Normalize head element (if normWPtr != nil), sync to sHead, and apply RoPE.
  block:
    var v = qValExpr
    if normWPtr != nil:
      let sq = if d < headDim: v * v else: 0.0'f32
      var totalSq = 0.0'f32
      when HippoWarpSize >= 32:
        let warpId = tid shr 5
        let lane = tid and 31
        let ws = warpReduceSum(sq)
        if lane == 0:
          sSq[warpId] = ws
        hippoSyncthreads()
        var wi = 0
        while wi < GpuWarpsPerBlock:
          totalSq = totalSq + sSq[wi]
          wi += 1
      else:
        sSq[tid] = sq
        hippoSyncthreads()
        blockReduceSumShared(sSq, tid, GpuBlockSize)
        totalSq = sSq[0]
      let invRms = hippoRsqrtf(totalSq / cfloat(headDim) + eps)
      if d < headDim:
        v = v * invRms * cast[ptr UncheckedArray[cfloat]](normWPtr)[d]
    if d < headDim:
      sHead[tid] = v
    hippoSyncthreads()
    if d < headDim:
      ropeElemFromShared(sHead, d, ropeDim, posF, freqBase, neoxFlag)
    else:
      0.0'f32

proc prepQGateRmsRopeKernel(qOut, gateOut, srcIn, normW: ptr cfloat,
                            nHeads, headDim, ropeDim, startPos, hasQGate: cint,
                            eps, freqBase: cfloat, neoxFlag,
                            inFp16Flag, outFp16Flag: cint) {.hippoGlobal.} =
  ## Fused DeinterleaveQGate (optional) + Q RMSNorm (optional) + RoPE for headDim <= 256 (optional FP16 in/out).
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let outBase = (t * nHeads + h) * headDim
  let src = cast[ptr UncheckedArray[cfloat]](srcIn)
  let src16 = cast[ptr UncheckedArray[uint16]](srcIn)
  var qVal = 0.0'f32
  if d < headDim:
    if hasQGate != 0'i32:
      let inBase = (t * nHeads + h) * (2'i32 * headDim)
      if inFp16Flag != 0'i32:
        qVal = hippoHalfToFloat(src16[inBase + d])
        if outFp16Flag != 0'i32:
          cast[ptr UncheckedArray[uint16]](gateOut)[outBase + d] = src16[inBase + headDim + d]
        else:
          cast[ptr UncheckedArray[cfloat]](gateOut)[outBase + d] = hippoHalfToFloat(src16[inBase + headDim + d])
      else:
        qVal = src[inBase + d]
        let gv = src[inBase + headDim + d]
        if outFp16Flag != 0'i32:
          cast[ptr UncheckedArray[uint16]](gateOut)[outBase + d] = hippoFloatToHalf(gv)
        else:
          cast[ptr UncheckedArray[cfloat]](gateOut)[outBase + d] = gv
    else:
      qVal = if inFp16Flag != 0'i32: hippoHalfToFloat(src16[outBase + d]) else: src[outBase + d]
  let rotated = headRmsNormAndRopeBody(qVal, normW, tid, d, headDim, ropeDim,
                                       cfloat(startPos + t), eps, freqBase, neoxFlag,
                                       sSq, sHead)
  if d < headDim:
    if outFp16Flag != 0'i32:
      cast[ptr UncheckedArray[uint16]](qOut)[outBase + d] = hippoFloatToHalf(rotated)
    else:
      cast[ptr UncheckedArray[cfloat]](qOut)[outBase + d] = rotated

proc prepQGateRmsRopePosKernel(qOut, gateOut, srcIn, normW: ptr cfloat, posPtr: ptr cint,
                               nHeads, headDim, ropeDim, hasQGate: cint,
                               eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Graph-captureable fused DeinterleaveQGate + Q RMSNorm + RoPE reading startPos from posPtr.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = posPtr[]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let outBase = (t * nHeads + h) * headDim
  let src = cast[ptr UncheckedArray[cfloat]](srcIn)
  var qVal = 0.0'f32
  if d < headDim:
    if hasQGate != 0'i32:
      let inBase = (t * nHeads + h) * (2'i32 * headDim)
      qVal = src[inBase + d]
      cast[ptr UncheckedArray[cfloat]](gateOut)[outBase + d] = src[inBase + headDim + d]
    else:
      qVal = src[outBase + d]
  let rotated = headRmsNormAndRopeBody(qVal, normW, tid, d, headDim, ropeDim,
                                       cfloat(startPos + t), eps, freqBase, neoxFlag,
                                       sSq, sHead)
  if d < headDim:
    cast[ptr UncheckedArray[cfloat]](qOut)[outBase + d] = rotated

proc prepKvRmsRopeStoreKernel(kCache, vCache: ptr uint16, kSrc, vSrc, kNormW: ptr cfloat,
                              nHeadKv, headDim, ropeDim, startPos: cint,
                              eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Fused K RMSNorm (optional) + K RoPE + FP16 K/V cache store for headDim <= 256.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let kvDim = nHeadKv * headDim
  let srcBase = (t * nHeadKv + h) * headDim
  let kVal = if d < headDim: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
  let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                    cfloat(startPos + t), eps, freqBase, neoxFlag,
                                    sSq, sHead)
  if d < headDim:
    let dstOff = (startPos + t) * kvDim + h * headDim + d
    cast[ptr UncheckedArray[uint16]](kCache)[dstOff] = hippoFloatToHalf(kRot)
    cast[ptr UncheckedArray[uint16]](vCache)[dstOff] =
      hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d])

proc prepKvRmsRopeStorePosKernel(kCache, vCache: ptr uint16, kSrc, vSrc, kNormW: ptr cfloat,
                                 posPtr: ptr cint,
                                 nHeadKv, headDim, ropeDim: cint,
                                 eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Graph-captureable fused K RMSNorm + K RoPE + FP16 K/V cache store reading startPos from posPtr.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = posPtr[]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let kvDim = nHeadKv * headDim
  let srcBase = (t * nHeadKv + h) * headDim
  let kVal = if d < headDim: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
  let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                    cfloat(startPos + t), eps, freqBase, neoxFlag,
                                    sSq, sHead)
  if d < headDim:
    let dstOff = (startPos + t) * kvDim + h * headDim + d
    cast[ptr UncheckedArray[uint16]](kCache)[dstOff] = hippoFloatToHalf(kRot)
    cast[ptr UncheckedArray[uint16]](vCache)[dstOff] =
      hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d])

proc prepKvRmsRopeStoreQ8Kernel(kCache, vCache: ptr uint8, kSrc, vSrc, kNormW: ptr cfloat,
                                nHeadKv, headDim, ropeDim, startPos: cint,
                                kvScaleOffBytes: int64,
                                eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Fused K RMSNorm (optional) + K RoPE + split-layout Q8_0 K/V cache store for headDim <= 256.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let kvDim = nHeadKv * headDim
  let srcBase = (t * nHeadKv + h) * headDim
  let active = d < headDim
  let kVal = if active: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
  let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                    cfloat(startPos + t), eps, freqBase, neoxFlag,
                                    sSq, sHead)
  let vVal = if active: cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d] else: 0.0'f32
  let dstOff = int64(startPos + t) * int64(kvDim) + int64(h * headDim + d)
  kvQuantStoreGroupQ8(kCache, kvScaleOffBytes, dstOff, kRot, tid, active, sHead)
  kvQuantStoreGroupQ8(vCache, kvScaleOffBytes, dstOff, vVal, tid, active, sHead)

proc prepKvRmsRopeStorePosQ8Kernel(kCache, vCache: ptr uint8, kSrc, vSrc, kNormW: ptr cfloat,
                                   posPtr: ptr cint,
                                   nHeadKv, headDim, ropeDim: cint,
                                   kvScaleOffBytes: int64,
                                   eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Graph-captureable fused K RMSNorm + K RoPE + Q8_0 K/V cache store reading startPos from posPtr.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = posPtr[]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let kvDim = nHeadKv * headDim
  let srcBase = (t * nHeadKv + h) * headDim
  let active = d < headDim
  let kVal = if active: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
  let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                    cfloat(startPos + t), eps, freqBase, neoxFlag,
                                    sSq, sHead)
  let vVal = if active: cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d] else: 0.0'f32
  let dstOff = int64(startPos + t) * int64(kvDim) + int64(h * headDim + d)
  kvQuantStoreGroupQ8(kCache, kvScaleOffBytes, dstOff, kRot, tid, active, sHead)
  kvQuantStoreGroupQ8(vCache, kvScaleOffBytes, dstOff, vVal, tid, active, sHead)

proc gpuPrepQGateRmsRope*(qOut, gateOut, srcIn, normW: pointer,
                          nHeads, headDim, ropeDim, startPos, seqLen: int,
                          hasQGate: bool, eps, freqBase: float32, neox: bool,
                          stream: HippoStream,
                          inIsFp16 = false, outIsFp16 = false) =
  ## Fused optional DeinterleaveQGate + optional Q RMSNorm + RoPE (requires headDim <= 256; optional FP16 in/out).
  let grid = newDim3(nHeads.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qp = qOut; var gp = gateOut; var sp = srcIn; var nw = normW
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var stp = startPos.cint; var hqg = (if hasQGate: 1'i32 else: 0'i32)
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  var in16 = (if inIsFp16: 1'i32 else: 0'i32)
  var out16 = (if outIsFp16: 1'i32 else: 0'i32)
  hippoLaunchKernel(prepQGateRmsRopeKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(qp, gp, sp, nw, nh, hd, rd, stp, hqg, e, fb, nf, in16, out16))

proc gpuPrepQGateRmsRopeDevPos*(qOut, gateOut, srcIn, normW, posBuf: pointer,
                                nHeads, headDim, ropeDim, seqLen: int,
                                hasQGate: bool, eps, freqBase: float32, neox: bool,
                                stream: HippoStream) =
  ## Graph-captureable fused optional DeinterleaveQGate + optional Q RMSNorm + RoPE.
  let grid = newDim3(nHeads.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qp = qOut; var gp = gateOut; var sp = srcIn; var nw = normW; var pb = posBuf
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var hqg = (if hasQGate: 1'i32 else: 0'i32)
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(prepQGateRmsRopePosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(qp, gp, sp, nw, pb, nh, hd, rd, hqg, e, fb, nf))

proc gpuPrepKvRmsRopeStore*(kCache, vCache, kSrc, vSrc, kNormW: pointer,
                            nHeadKv, headDim, ropeDim, startPos, seqLen: int,
                            eps, freqBase: float32, neox: bool,
                            stream: HippoStream,
                            kvScaleOffBytes = 0) =
  ## Fused optional K RMSNorm + K RoPE + FP16 or Q8_0 K/V cache store (requires headDim <= 256).
  let grid = newDim3(nHeadKv.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var nw = kNormW
  var nhk = nHeadKv.cint; var hd = headDim.cint; var rd = ropeDim.cint; var stp = startPos.cint
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  if kvScaleOffBytes > 0:
    var scOff = int64(kvScaleOffBytes)
    hippoLaunchKernel(prepKvRmsRopeStoreQ8Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, nw, nhk, hd, rd, stp, scOff, e, fb, nf))
  else:
    hippoLaunchKernel(prepKvRmsRopeStoreKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, nw, nhk, hd, rd, stp, e, fb, nf))

proc gpuPrepKvRmsRopeStoreDevPos*(kCache, vCache, kSrc, vSrc, kNormW, posBuf: pointer,
                                  nHeadKv, headDim, ropeDim, seqLen: int,
                                  eps, freqBase: float32, neox: bool,
                                  stream: HippoStream,
                                  kvScaleOffBytes = 0) =
  ## Graph-captureable fused optional K RMSNorm + K RoPE + FP16 or Q8_0 K/V cache store.
  let grid = newDim3(nHeadKv.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var nw = kNormW; var pb = posBuf
  var nhk = nHeadKv.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  if kvScaleOffBytes > 0:
    var scOff = int64(kvScaleOffBytes)
    hippoLaunchKernel(prepKvRmsRopeStorePosQ8Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, nw, pb, nhk, hd, rd, scOff, e, fb, nf))
  else:
    hippoLaunchKernel(prepKvRmsRopeStorePosKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, nw, pb, nhk, hd, rd, e, fb, nf))

# ---------------------------------------------------------------------------
# Causal GQA attention over FP16 KV cache (register-resident Q + warp-shuffle reduce)
# Grid: (nHead, seqLen), Block: GpuBlockSize (256 threads)
# ---------------------------------------------------------------------------

template attnStepFp16*(kpExpr: cint, stepIdxExpr: cint,
                       kvDim, kvHead, headDim, tid: untyped,
                       d0, d1, d2, d3: cint,
                       q0, q1, q2, q3: cfloat,
                       kArr, vArr, sBuf: untyped,
                       scale: cfloat,
                       maxScore, sumExp, acc0, acc1, acc2, acc3: var cfloat) =
  ## Score a single FP16 KV position and update online-softmax accumulators with 2 barriers on GPU.
  let kBase = kpExpr * kvDim + kvHead * headDim
  var dot = 0.0'f32
  if d0 < headDim: dot = hippoFmaf(q0, hippoHalfToFloat(kArr[kBase + d0]), dot)
  if d1 < headDim: dot = hippoFmaf(q1, hippoHalfToFloat(kArr[kBase + d1]), dot)
  if d2 < headDim: dot = hippoFmaf(q2, hippoHalfToFloat(kArr[kBase + d2]), dot)
  if d3 < headDim: dot = hippoFmaf(q3, hippoHalfToFloat(kArr[kBase + d3]), dot)

  var totalDot = 0.0'f32
  when HippoWarpSize >= 32:
    let slotBase = int(stepIdxExpr and 1'i32) * GpuWarpsPerBlock
    let lane = tid and 31
    let warpId = tid shr 5
    let wSum = warpReduceSum(dot)
    if lane == 0:
      sBuf[slotBase + warpId] = wSum
    hippoSyncthreads()
    if warpId == 0:
      var bVal = if lane < GpuWarpsPerBlock: sBuf[slotBase + lane] else: 0.0'f32
      bVal = warpReduceSum(bVal)
      if lane == 0:
        sBuf[slotBase] = bVal
    hippoSyncthreads()
    totalDot = sBuf[slotBase]
  else:
    sBuf[tid] = dot
    hippoSyncthreads()
    blockReduceSumShared(sBuf, tid, GpuBlockSize)
    totalDot = sBuf[0]

  let score = totalDot * scale
  let newMax = hippoFmaxf(maxScore, score)
  let oldScale = hippoExpf(maxScore - newMax)
  let curWeight = hippoExpf(score - newMax)
  sumExp = sumExp * oldScale + curWeight
  maxScore = newMax

  if d0 < headDim: acc0 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + d0]), acc0 * oldScale)
  if d1 < headDim: acc1 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + d1]), acc1 * oldScale)
  if d2 < headDim: acc2 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + d2]), acc2 * oldScale)
  if d3 < headDim: acc3 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + d3]), acc3 * oldScale)
  when HippoWarpSize < 32:
    hippoSyncthreads()

proc attentionCausalKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                           nHead, nHeadKv, headDim, startPos: cint,
                           scale: cfloat) {.hippoGlobal.} =
  ## Causal online-softmax GQA attention over FP16 KV cache.
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let maxKeyPos = startPos + t
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let kArr = cast[ptr UncheckedArray[uint16]](kCache)
  let vArr = cast[ptr UncheckedArray[uint16]](vCache)
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)

  let d0 = cint(tid)
  let d1 = d0 + GpuBlockSize.cint
  let d2 = d1 + GpuBlockSize.cint
  let d3 = d2 + GpuBlockSize.cint
  let q0 = if d0 < headDim: qArr[qBase + d0] else: 0.0'f32
  let q1 = if d1 < headDim: qArr[qBase + d1] else: 0.0'f32
  let q2 = if d2 < headDim: qArr[qBase + d2] else: 0.0'f32
  let q3 = if d3 < headDim: qArr[qBase + d3] else: 0.0'f32

  var acc0 = 0.0'f32
  var acc1 = 0.0'f32
  var acc2 = 0.0'f32
  var acc3 = 0.0'f32
  var maxScore = -1e30'f32
  var sumExp = 0.0'f32

  var kp = 0'i32
  while kp <= maxKeyPos:
    attnStepFp16(kp, kp, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                 q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                 maxScore, sumExp, acc0, acc1, acc2, acc3)
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

proc attentionCausalPosKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                              posPtr: ptr cint,
                              nHead, nHeadKv, headDim: cint,
                              scale: cfloat) {.hippoGlobal.} =
  ## Causal online-softmax GQA attention over FP16 KV cache reading startPos from posPtr.
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = posPtr[]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let maxKeyPos = startPos + t
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let kArr = cast[ptr UncheckedArray[uint16]](kCache)
  let vArr = cast[ptr UncheckedArray[uint16]](vCache)
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)

  let d0 = cint(tid)
  let d1 = d0 + GpuBlockSize.cint
  let d2 = d1 + GpuBlockSize.cint
  let d3 = d2 + GpuBlockSize.cint
  let q0 = if d0 < headDim: qArr[qBase + d0] else: 0.0'f32
  let q1 = if d1 < headDim: qArr[qBase + d1] else: 0.0'f32
  let q2 = if d2 < headDim: qArr[qBase + d2] else: 0.0'f32
  let q3 = if d3 < headDim: qArr[qBase + d3] else: 0.0'f32

  var acc0 = 0.0'f32
  var acc1 = 0.0'f32
  var acc2 = 0.0'f32
  var acc3 = 0.0'f32
  var maxScore = -1e30'f32
  var sumExp = 0.0'f32

  var kp = 0'i32
  while kp <= maxKeyPos:
    attnStepFp16(kp, kp, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                 q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                 maxScore, sumExp, acc0, acc1, acc2, acc3)
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

template attnStepQ8*(kpExpr: cint, stepIdxExpr: cint,
                     kvDim, kvHead, headDim, tid: untyped,
                     d0, d1, d2, d3: cint,
                     q0, q1, q2, q3: cfloat,
                     kBasePtr, vBasePtr: pointer, kvScaleOffBytes: int64,
                     sBuf: untyped, scale: cfloat,
                     maxScore, sumExp, acc0, acc1, acc2, acc3: var cfloat) =
  ## Score a single split-layout Q8_0 KV position and update online-softmax accumulators.
  let kBase = int64(kpExpr) * int64(kvDim) + int64(kvHead * headDim)
  var dot = 0.0'f32
  if d0 < headDim: dot = hippoFmaf(q0, kvLoadElemQ8(kBasePtr, kvScaleOffBytes, kBase + int64(d0)), dot)
  if d1 < headDim: dot = hippoFmaf(q1, kvLoadElemQ8(kBasePtr, kvScaleOffBytes, kBase + int64(d1)), dot)
  if d2 < headDim: dot = hippoFmaf(q2, kvLoadElemQ8(kBasePtr, kvScaleOffBytes, kBase + int64(d2)), dot)
  if d3 < headDim: dot = hippoFmaf(q3, kvLoadElemQ8(kBasePtr, kvScaleOffBytes, kBase + int64(d3)), dot)

  var totalDot = 0.0'f32
  when HippoWarpSize >= 32:
    let slotBase = int(stepIdxExpr and 1'i32) * GpuWarpsPerBlock
    let lane = tid and 31
    let warpId = tid shr 5
    let wSum = warpReduceSum(dot)
    if lane == 0:
      sBuf[slotBase + warpId] = wSum
    hippoSyncthreads()
    if warpId == 0:
      var bVal = if lane < GpuWarpsPerBlock: sBuf[slotBase + lane] else: 0.0'f32
      bVal = warpReduceSum(bVal)
      if lane == 0:
        sBuf[slotBase] = bVal
    hippoSyncthreads()
    totalDot = sBuf[slotBase]
  else:
    sBuf[tid] = dot
    hippoSyncthreads()
    blockReduceSumShared(sBuf, tid, GpuBlockSize)
    totalDot = sBuf[0]

  let score = totalDot * scale
  let newMax = hippoFmaxf(maxScore, score)
  let oldScale = hippoExpf(maxScore - newMax)
  let curWeight = hippoExpf(score - newMax)
  sumExp = sumExp * oldScale + curWeight
  maxScore = newMax

  if d0 < headDim: acc0 = hippoFmaf(curWeight, kvLoadElemQ8(vBasePtr, kvScaleOffBytes, kBase + int64(d0)), acc0 * oldScale)
  if d1 < headDim: acc1 = hippoFmaf(curWeight, kvLoadElemQ8(vBasePtr, kvScaleOffBytes, kBase + int64(d1)), acc1 * oldScale)
  if d2 < headDim: acc2 = hippoFmaf(curWeight, kvLoadElemQ8(vBasePtr, kvScaleOffBytes, kBase + int64(d2)), acc2 * oldScale)
  if d3 < headDim: acc3 = hippoFmaf(curWeight, kvLoadElemQ8(vBasePtr, kvScaleOffBytes, kBase + int64(d3)), acc3 * oldScale)
  when HippoWarpSize < 32:
    hippoSyncthreads()

proc attentionCausalQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                             nHead, nHeadKv, headDim, startPos: cint,
                             kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
  ## Causal online-softmax GQA attention over split-layout Q8_0 KV cache (fallback / SIMPLE).
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let maxKeyPos = startPos + t
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)

  let d0 = cint(tid)
  let d1 = d0 + GpuBlockSize.cint
  let d2 = d1 + GpuBlockSize.cint
  let d3 = d2 + GpuBlockSize.cint
  let q0 = if d0 < headDim: qArr[qBase + d0] else: 0.0'f32
  let q1 = if d1 < headDim: qArr[qBase + d1] else: 0.0'f32
  let q2 = if d2 < headDim: qArr[qBase + d2] else: 0.0'f32
  let q3 = if d3 < headDim: qArr[qBase + d3] else: 0.0'f32

  var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32
  var maxScore = -1e30'f32; var sumExp = 0.0'f32
  var kp = 0'i32
  while kp <= maxKeyPos:
    attnStepQ8(kp, kp, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
               q0, q1, q2, q3, kCache, vCache, kvScaleOffBytes, sBuf, scale,
               maxScore, sumExp, acc0, acc1, acc2, acc3)
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

proc attentionCausalPosQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                posPtr: ptr cint,
                                nHead, nHeadKv, headDim: cint,
                                kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
  ## Causal online-softmax GQA attention over Q8_0 KV cache reading startPos from posPtr.
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = posPtr[]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let maxKeyPos = startPos + t
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)

  let d0 = cint(tid)
  let d1 = d0 + GpuBlockSize.cint
  let d2 = d1 + GpuBlockSize.cint
  let d3 = d2 + GpuBlockSize.cint
  let q0 = if d0 < headDim: qArr[qBase + d0] else: 0.0'f32
  let q1 = if d1 < headDim: qArr[qBase + d1] else: 0.0'f32
  let q2 = if d2 < headDim: qArr[qBase + d2] else: 0.0'f32
  let q3 = if d3 < headDim: qArr[qBase + d3] else: 0.0'f32

  var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32
  var maxScore = -1e30'f32; var sumExp = 0.0'f32
  var kp = 0'i32
  while kp <= maxKeyPos:
    attnStepQ8(kp, kp, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
               q0, q1, q2, q3, kCache, vCache, kvScaleOffBytes, sBuf, scale,
               maxScore, sumExp, acc0, acc1, acc2, acc3)
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

const
  AttnFlashMaxHeadDim* = 256
  AttnSplitMaxSeq* = 16
  AttnSplitMaxK* = 32
  Gqa8LdsStrideU64* = 65 # 64 uint64 (256 fp16) + 1 uint64 padding -> zero LDS bank conflicts
  Gqa8LdsStrideU32* = 65 # 64 uint32 (256 int8) + 1 uint32 padding -> zero LDS bank conflicts

when HippoWarpSize >= 32:
  template warpAllReduceSum*(valExpr: cfloat): cfloat =
    ## Butterfly all-reduce sum across all 32 lanes of a warp with zero LDS or barriers.
    block:
      var s = valExpr
      s = s + shflXor(s, 16'i32)
      s = s + shflXor(s, 8'i32)
      s = s + shflXor(s, 4'i32)
      s = s + shflXor(s, 2'i32)
      s = s + shflXor(s, 1'i32)
      s

  template attnWarpStepFp16*(kpExpr: cint,
                             kvDim, kvHeadOff, b0, b1: cint,
                             has0, has1: bool,
                             q0, q1, q2, q3, q4, q5, q6, q7: cfloat,
                             kArr, vArr: untyped,
                             scale: cfloat,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7: var cfloat) =
    ## Score one FP16 KV key position inside a single wave32 with zero block barriers.
    let kBase = kpExpr * kvDim + kvHeadOff
    var dot = 0.0'f32
    if has0:
      when declared(hippoLoadU64):
        let pk0 = hippoLoadU64(cast[ptr uint8](addr kArr[kBase + b0]))
        dot = hippoFmaf(q0, hippoHalfToFloat(uint16(pk0 and 0xFFFF'u64)), dot)
        dot = hippoFmaf(q1, hippoHalfToFloat(uint16((pk0 shr 16'u64) and 0xFFFF'u64)), dot)
        dot = hippoFmaf(q2, hippoHalfToFloat(uint16((pk0 shr 32'u64) and 0xFFFF'u64)), dot)
        dot = hippoFmaf(q3, hippoHalfToFloat(uint16(pk0 shr 48'u64)), dot)
      else:
        dot = hippoFmaf(q0, hippoHalfToFloat(kArr[kBase + b0]), dot)
        dot = hippoFmaf(q1, hippoHalfToFloat(kArr[kBase + b0 + 1'i32]), dot)
        dot = hippoFmaf(q2, hippoHalfToFloat(kArr[kBase + b0 + 2'i32]), dot)
        dot = hippoFmaf(q3, hippoHalfToFloat(kArr[kBase + b0 + 3'i32]), dot)
    if has1:
      when declared(hippoLoadU64):
        let pk1 = hippoLoadU64(cast[ptr uint8](addr kArr[kBase + b1]))
        dot = hippoFmaf(q4, hippoHalfToFloat(uint16(pk1 and 0xFFFF'u64)), dot)
        dot = hippoFmaf(q5, hippoHalfToFloat(uint16((pk1 shr 16'u64) and 0xFFFF'u64)), dot)
        dot = hippoFmaf(q6, hippoHalfToFloat(uint16((pk1 shr 32'u64) and 0xFFFF'u64)), dot)
        dot = hippoFmaf(q7, hippoHalfToFloat(uint16(pk1 shr 48'u64)), dot)
      else:
        dot = hippoFmaf(q4, hippoHalfToFloat(kArr[kBase + b1]), dot)
        dot = hippoFmaf(q5, hippoHalfToFloat(kArr[kBase + b1 + 1'i32]), dot)
        dot = hippoFmaf(q6, hippoHalfToFloat(kArr[kBase + b1 + 2'i32]), dot)
        dot = hippoFmaf(q7, hippoHalfToFloat(kArr[kBase + b1 + 3'i32]), dot)

    let totalDot = warpAllReduceSum(dot)
    let score = totalDot * scale
    let newMax = hippoFmaxf(wMax, score)
    let oldScale = hippoExpf(wMax - newMax)
    let curWeight = hippoExpf(score - newMax)
    wSum = wSum * oldScale + curWeight
    wMax = newMax

    if has0:
      when declared(hippoLoadU64):
        let pv0 = hippoLoadU64(cast[ptr uint8](addr vArr[kBase + b0]))
        a0 = hippoFmaf(curWeight, hippoHalfToFloat(uint16(pv0 and 0xFFFF'u64)), a0 * oldScale)
        a1 = hippoFmaf(curWeight, hippoHalfToFloat(uint16((pv0 shr 16'u64) and 0xFFFF'u64)), a1 * oldScale)
        a2 = hippoFmaf(curWeight, hippoHalfToFloat(uint16((pv0 shr 32'u64) and 0xFFFF'u64)), a2 * oldScale)
        a3 = hippoFmaf(curWeight, hippoHalfToFloat(uint16(pv0 shr 48'u64)), a3 * oldScale)
      else:
        a0 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + b0]), a0 * oldScale)
        a1 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + b0 + 1'i32]), a1 * oldScale)
        a2 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + b0 + 2'i32]), a2 * oldScale)
        a3 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + b0 + 3'i32]), a3 * oldScale)
    if has1:
      when declared(hippoLoadU64):
        let pv1 = hippoLoadU64(cast[ptr uint8](addr vArr[kBase + b1]))
        a4 = hippoFmaf(curWeight, hippoHalfToFloat(uint16(pv1 and 0xFFFF'u64)), a4 * oldScale)
        a5 = hippoFmaf(curWeight, hippoHalfToFloat(uint16((pv1 shr 16'u64) and 0xFFFF'u64)), a5 * oldScale)
        a6 = hippoFmaf(curWeight, hippoHalfToFloat(uint16((pv1 shr 32'u64) and 0xFFFF'u64)), a6 * oldScale)
        a7 = hippoFmaf(curWeight, hippoHalfToFloat(uint16(pv1 shr 48'u64)), a7 * oldScale)
      else:
        a4 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + b1]), a4 * oldScale)
        a5 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + b1 + 1'i32]), a5 * oldScale)
        a6 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + b1 + 2'i32]), a6 * oldScale)
        a7 = hippoFmaf(curWeight, hippoHalfToFloat(vArr[kBase + b1 + 3'i32]), a7 * oldScale)

  template attnWarpStepQ8*(kpExpr: cint,
                           kvDim, kvHeadOff, b0, b1: cint,
                           has0, has1: bool,
                           q0, q1, q2, q3, q4, q5, q6, q7: cfloat,
                           kBasePtr, vBasePtr: pointer, kvScaleOffBytes: int64,
                           scale: cfloat,
                           wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7: var cfloat) =
    ## Score one split-layout Q8_0 KV position inside a single wave32 with zero block barriers.
    let kBase = int64(kpExpr) * int64(kvDim) + int64(kvHeadOff)
    let kScArr = cast[ptr UncheckedArray[uint16]](cast[uint](kBasePtr) + uint(kvScaleOffBytes))
    let vScArr = cast[ptr UncheckedArray[uint16]](cast[uint](vBasePtr) + uint(kvScaleOffBytes))
    var dot = 0.0'f32
    if has0:
      let off0 = kBase + int64(b0)
      let pk0 =
        when declared(hippoLoadU32):
          hippoLoadU32(addr cast[ptr UncheckedArray[uint8]](kBasePtr)[off0])
        else:
          cast[ptr uint32](addr cast[ptr UncheckedArray[uint8]](kBasePtr)[off0])[]
      let kSc0 = hippoHalfToFloat(kScArr[off0 shr 5])
      var d0 = q0 * cfloat(cast[int8](uint8(pk0 and 0xFF'u32)))
      d0 = hippoFmaf(q1, cfloat(cast[int8](uint8((pk0 shr 8'u32) and 0xFF'u32))), d0)
      d0 = hippoFmaf(q2, cfloat(cast[int8](uint8((pk0 shr 16'u32) and 0xFF'u32))), d0)
      d0 = hippoFmaf(q3, cfloat(cast[int8](uint8(pk0 shr 24'u32))), d0)
      dot = hippoFmaf(kSc0, d0, dot)
    if has1:
      let off1 = kBase + int64(b1)
      let pk1 =
        when declared(hippoLoadU32):
          hippoLoadU32(addr cast[ptr UncheckedArray[uint8]](kBasePtr)[off1])
        else:
          cast[ptr uint32](addr cast[ptr UncheckedArray[uint8]](kBasePtr)[off1])[]
      let kSc1 = hippoHalfToFloat(kScArr[off1 shr 5])
      var d1 = q4 * cfloat(cast[int8](uint8(pk1 and 0xFF'u32)))
      d1 = hippoFmaf(q5, cfloat(cast[int8](uint8((pk1 shr 8'u32) and 0xFF'u32))), d1)
      d1 = hippoFmaf(q6, cfloat(cast[int8](uint8((pk1 shr 16'u32) and 0xFF'u32))), d1)
      d1 = hippoFmaf(q7, cfloat(cast[int8](uint8(pk1 shr 24'u32))), d1)
      dot = hippoFmaf(kSc1, d1, dot)

    let totalDot = warpAllReduceSum(dot)
    let score = totalDot * scale
    let newMax = hippoFmaxf(wMax, score)
    let oldScale = hippoExpf(wMax - newMax)
    let curWeight = hippoExpf(score - newMax)
    wSum = wSum * oldScale + curWeight
    wMax = newMax

    if has0:
      let off0 = kBase + int64(b0)
      let pv0 =
        when declared(hippoLoadU32):
          hippoLoadU32(addr cast[ptr UncheckedArray[uint8]](vBasePtr)[off0])
        else:
          cast[ptr uint32](addr cast[ptr UncheckedArray[uint8]](vBasePtr)[off0])[]
      let w0 = curWeight * hippoHalfToFloat(vScArr[off0 shr 5])
      a0 = hippoFmaf(w0, cfloat(cast[int8](uint8(pv0 and 0xFF'u32))), a0 * oldScale)
      a1 = hippoFmaf(w0, cfloat(cast[int8](uint8((pv0 shr 8'u32) and 0xFF'u32))), a1 * oldScale)
      a2 = hippoFmaf(w0, cfloat(cast[int8](uint8((pv0 shr 16'u32) and 0xFF'u32))), a2 * oldScale)
      a3 = hippoFmaf(w0, cfloat(cast[int8](uint8(pv0 shr 24'u32))), a3 * oldScale)
    if has1:
      let off1 = kBase + int64(b1)
      let pv1 =
        when declared(hippoLoadU32):
          hippoLoadU32(addr cast[ptr UncheckedArray[uint8]](vBasePtr)[off1])
        else:
          cast[ptr uint32](addr cast[ptr UncheckedArray[uint8]](vBasePtr)[off1])[]
      let w1 = curWeight * hippoHalfToFloat(vScArr[off1 shr 5])
      a4 = hippoFmaf(w1, cfloat(cast[int8](uint8(pv1 and 0xFF'u32))), a4 * oldScale)
      a5 = hippoFmaf(w1, cfloat(cast[int8](uint8((pv1 shr 8'u32) and 0xFF'u32))), a5 * oldScale)
      a6 = hippoFmaf(w1, cfloat(cast[int8](uint8((pv1 shr 16'u32) and 0xFF'u32))), a6 * oldScale)
      a7 = hippoFmaf(w1, cfloat(cast[int8](uint8(pv1 shr 24'u32))), a7 * oldScale)

  template attnWarpMergeLds*(warpId, lane, tid: int, headDim, b0, b1: cint,
                             has0, has1: bool,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7: cfloat,
                             sMax, sSum, sAcc: untyped,
                             gMaxOut, totalSumOut, totalAccOut: var cfloat) =
    ## Merge 8 independent warp online-softmax accumulators in LDS using a single barrier.
    if lane == 0:
      sMax[warpId] = wMax
      sSum[warpId] = wSum
    let wBase = warpId * AttnFlashMaxHeadDim
    if has0:
      sAcc[wBase + int(b0)] = a0
      sAcc[wBase + int(b0) + 1] = a1
      sAcc[wBase + int(b0) + 2] = a2
      sAcc[wBase + int(b0) + 3] = a3
    if has1:
      sAcc[wBase + int(b1)] = a4
      sAcc[wBase + int(b1) + 1] = a5
      sAcc[wBase + int(b1) + 2] = a6
      sAcc[wBase + int(b1) + 3] = a7
    hippoSyncthreads()

    gMaxOut = -1e30'f32
    totalSumOut = 0.0'f32
    totalAccOut = 0.0'f32
    if cint(tid) < headDim:
      var w = 0
      while w < GpuWarpsPerBlock:
        if sSum[w] > 0.0'f32:
          gMaxOut = hippoFmaxf(gMaxOut, sMax[w])
        w += 1
      w = 0
      while w < GpuWarpsPerBlock:
        let ws = sSum[w]
        if ws > 0.0'f32:
          let sw = hippoExpf(sMax[w] - gMaxOut)
          totalSumOut = hippoFmaf(ws, sw, totalSumOut)
          totalAccOut = hippoFmaf(sAcc[w * AttnFlashMaxHeadDim + tid], sw, totalAccOut)
        w += 1

  proc attentionCausal8WarpKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                  nHead, nHeadKv, headDim, startPos: cint,
                                  scale: cfloat) {.hippoGlobal.} =
    ## Zero-inner-barrier 8-warp Flash-Decoding GQA attention for headDim <= 256.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let maxKeyPos = startPos + t
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](kCache)
    let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32
    var wSum = 0.0'f32

    var kp = cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + GpuWarpsPerBlock.cint

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    if cint(tid) < headDim:
      outArr[qBase + cint(tid)] = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32

  proc attentionCausalPos8WarpKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                     posPtr: ptr cint,
                                     nHead, nHeadKv, headDim: cint,
                                     scale: cfloat) {.hippoGlobal.} =
    ## Zero-inner-barrier 8-warp Flash-Decoding GQA attention reading startPos from posPtr.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let startPos = posPtr[]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let maxKeyPos = startPos + t
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](kCache)
    let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32
    var wSum = 0.0'f32

    var kp = cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + GpuWarpsPerBlock.cint

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    if cint(tid) < headDim:
      outArr[qBase + cint(tid)] = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32

  proc attentionCausalSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                  kCache, vCache: ptr uint16,
                                  nHead, nHeadKv, headDim, startPos, nSplits: cint,
                                  scale: cfloat) {.hippoGlobal.} =
    ## Split-K 8-warp Flash-Decoding phase 1: each block (h, t, s) processes 1/nSplits of KV.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let s = cint(blockIdx.z)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let maxKeyPos = startPos + t
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](kCache)
    let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
    let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
    let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32
    var wSum = 0.0'f32

    let step = nSplits * GpuWarpsPerBlock.cint
    var kp = s * GpuWarpsPerBlock.cint + cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + step

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    let slot = (t * nHead + h) * nSplits + s
    if cint(tid) < headDim:
      if tid == 0:
        pMax[slot] = gMax
        pSum[slot] = totalSum
      pAcc[slot * headDim + cint(tid)] = totalAcc

  proc attentionCausalPosSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                     kCache, vCache: ptr uint16,
                                     posPtr: ptr cint,
                                     nHead, nHeadKv, headDim, nSplits: cint,
                                     scale: cfloat) {.hippoGlobal.} =
    ## Split-K 8-warp Flash-Decoding phase 1 reading startPos from posPtr (HIP Graph safe).
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let startPos = posPtr[]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let s = cint(blockIdx.z)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let maxKeyPos = startPos + t
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](kCache)
    let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
    let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
    let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32
    var wSum = 0.0'f32

    let step = nSplits * GpuWarpsPerBlock.cint
    var kp = s * GpuWarpsPerBlock.cint + cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + step

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    let slot = (t * nHead + h) * nSplits + s
    if cint(tid) < headDim:
      if tid == 0:
        pMax[slot] = gMax
        pSum[slot] = totalSum
      pAcc[slot * headDim + cint(tid)] = totalAcc

  proc attentionCausal8WarpQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                    nHead, nHeadKv, headDim, startPos: cint,
                                    kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## Zero-inner-barrier 8-warp Flash-Decoding GQA attention over split-layout Q8_0 KV cache.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let maxKeyPos = startPos + t
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32; var wSum = 0.0'f32
    var kp = cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                     q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + GpuWarpsPerBlock.cint

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    if cint(tid) < headDim:
      outArr[qBase + cint(tid)] = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32

  proc attentionCausalPos8WarpQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                       posPtr: ptr cint,
                                       nHead, nHeadKv, headDim: cint,
                                       kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## Zero-inner-barrier 8-warp Flash-Decoding GQA attention over Q8_0 KV cache reading startPos from posPtr.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let startPos = posPtr[]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let maxKeyPos = startPos + t
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32; var wSum = 0.0'f32
    var kp = cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                     q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + GpuWarpsPerBlock.cint

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    if cint(tid) < headDim:
      outArr[qBase + cint(tid)] = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32

  proc attentionCausalSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                    kCache, vCache: ptr uint8,
                                    nHead, nHeadKv, headDim, startPos, nSplits: cint,
                                    kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## Split-K 8-warp Flash-Decoding phase 1 over split-layout Q8_0 KV cache.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let s = cint(blockIdx.z)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let maxKeyPos = startPos + t
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
    let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
    let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32; var wSum = 0.0'f32
    let step = nSplits * GpuWarpsPerBlock.cint
    var kp = s * GpuWarpsPerBlock.cint + cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                     q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + step

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    let slot = (t * nHead + h) * nSplits + s
    if cint(tid) < headDim:
      if tid == 0:
        pMax[slot] = gMax
        pSum[slot] = totalSum
      pAcc[slot * headDim + cint(tid)] = totalAcc

  proc attentionCausalPosSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                       kCache, vCache: ptr uint8,
                                       posPtr: ptr cint,
                                       nHead, nHeadKv, headDim, nSplits: cint,
                                       kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## Split-K 8-warp Flash-Decoding phase 1 over Q8_0 KV cache reading startPos from posPtr.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let startPos = posPtr[]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let s = cint(blockIdx.z)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let maxKeyPos = startPos + t
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
    let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
    let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32; var wSum = 0.0'f32
    let step = nSplits * GpuWarpsPerBlock.cint
    var kp = s * GpuWarpsPerBlock.cint + cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                     q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + step

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    let slot = (t * nHead + h) * nSplits + s
    if cint(tid) < headDim:
      if tid == 0:
        pMax[slot] = gMax
        pSum[slot] = totalSum
      pAcc[slot * headDim + cint(tid)] = totalAcc

  proc attentionSplitCombineKernel*(dst, partAcc, partMax, partSum, gateData: ptr cfloat,
                                    nHead, headDim, nSplits: cint) {.hippoGlobal.} =
    ## Split-K Flash-Decoding phase 2: merge nSplits partial online-softmax states (+ optional sigmoid gate).
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let d = cint(threadIdx.x)
    if d >= headDim:
      return
    let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
    let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
    let pSum = cast[ptr UncheckedArray[cfloat]](partSum)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)
    let slotBase = (t * nHead + h) * nSplits

    var gMax = -1e30'f32
    var s = 0'i32
    while s < nSplits:
      if pSum[slotBase + s] > 0.0'f32:
        gMax = hippoFmaxf(gMax, pMax[slotBase + s])
      s += 1'i32
    var totalSum = 0.0'f32
    var totalAcc = 0.0'f32
    s = 0'i32
    while s < nSplits:
      let ps = pSum[slotBase + s]
      if ps > 0.0'f32:
        let sw = hippoExpf(pMax[slotBase + s] - gMax)
        totalSum = hippoFmaf(ps, sw, totalSum)
        totalAcc = hippoFmaf(pAcc[(slotBase + s) * headDim + d], sw, totalAcc)
      s += 1'i32
    let outIdx = (t * nHead + h) * headDim + d
    var val = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32
    if gateData != nil:
      let g = cast[ptr UncheckedArray[cfloat]](gateData)[outIdx]
      val = val / (1.0'f32 + hippoExpf(-g))
    outArr[outIdx] = val

  proc attentionSplitCombineFp16Kernel*(dst, partAcc, partMax, partSum, gateData: ptr cfloat,
                                        nHead, headDim, nSplits: cint) {.hippoGlobal.} =
    ## Opt #130: Split-K Flash-Decoding phase 2 writing direct FP16 output (+ optional sigmoid gate).
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let d = cint(threadIdx.x)
    if d >= headDim:
      return
    let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
    let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
    let pSum = cast[ptr UncheckedArray[cfloat]](partSum)
    let outArr = cast[ptr UncheckedArray[uint16]](dst)
    let slotBase = (t * nHead + h) * nSplits

    var gMax = -1e30'f32
    var s = 0'i32
    while s < nSplits:
      if pSum[slotBase + s] > 0.0'f32:
        gMax = hippoFmaxf(gMax, pMax[slotBase + s])
      s += 1'i32
    var totalSum = 0.0'f32
    var totalAcc = 0.0'f32
    s = 0'i32
    while s < nSplits:
      let ps = pSum[slotBase + s]
      if ps > 0.0'f32:
        let sw = hippoExpf(pMax[slotBase + s] - gMax)
        totalSum = hippoFmaf(ps, sw, totalSum)
        totalAcc = hippoFmaf(pAcc[(slotBase + s) * headDim + d], sw, totalAcc)
      s += 1'i32
    let outIdx = (t * nHead + h) * headDim + d
    var val = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32
    if gateData != nil:
      let g = cast[ptr UncheckedArray[cfloat]](gateData)[outIdx]
      val = val / (1.0'f32 + hippoExpf(-g))
    outArr[outIdx] = hippoFloatToHalf(val)

  when declared(hippoLoadU64):
    template gqa8LdsScoreTile8*(sK, sV, lane, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7: untyped) =
      ## Score a full 8-KV uint64 LDS tile with deferred tile-level online softmax (1 rescale/8 keys).
      block:
        template scoreKey(m: static int): cfloat =
          block:
            let pk0 = sK[m * Gqa8LdsStrideU64 + lane]
            let pk1 = sK[m * Gqa8LdsStrideU64 + 32 + lane]
            var d = hippoFmaf(q0, hippoHalfToFloat(uint16(pk0 and 0xFFFF'u64)),
                    hippoFmaf(q1, hippoHalfToFloat(uint16((pk0 shr 16'u64) and 0xFFFF'u64)),
                    hippoFmaf(q2, hippoHalfToFloat(uint16((pk0 shr 32'u64) and 0xFFFF'u64)),
                              q3 * hippoHalfToFloat(uint16(pk0 shr 48'u64)))))
            d = hippoFmaf(q4, hippoHalfToFloat(uint16(pk1 and 0xFFFF'u64)),
                hippoFmaf(q5, hippoHalfToFloat(uint16((pk1 shr 16'u64) and 0xFFFF'u64)),
                hippoFmaf(q6, hippoHalfToFloat(uint16((pk1 shr 32'u64) and 0xFFFF'u64)),
                hippoFmaf(q7, hippoHalfToFloat(uint16(pk1 shr 48'u64)), d))))
            warpAllReduceSum(d) * scale
        let sc0 = scoreKey(0); let sc1 = scoreKey(1)
        let sc2 = scoreKey(2); let sc3 = scoreKey(3)
        let sc4 = scoreKey(4); let sc5 = scoreKey(5)
        let sc6 = scoreKey(6); let sc7 = scoreKey(7)
        let tMax = hippoFmaxf(hippoFmaxf(hippoFmaxf(sc0, sc1), hippoFmaxf(sc2, sc3)),
                              hippoFmaxf(hippoFmaxf(sc4, sc5), hippoFmaxf(sc6, sc7)))
        let newMax = hippoFmaxf(wMax, tMax)
        let oldScale = hippoExpf(wMax - newMax)
        wMax = newMax
        a0 = a0 * oldScale; a1 = a1 * oldScale; a2 = a2 * oldScale; a3 = a3 * oldScale
        a4 = a4 * oldScale; a5 = a5 * oldScale; a6 = a6 * oldScale; a7 = a7 * oldScale
        let w0 = hippoExpf(sc0 - newMax); let w1 = hippoExpf(sc1 - newMax)
        let w2 = hippoExpf(sc2 - newMax); let w3 = hippoExpf(sc3 - newMax)
        let w4 = hippoExpf(sc4 - newMax); let w5 = hippoExpf(sc5 - newMax)
        let w6 = hippoExpf(sc6 - newMax); let w7 = hippoExpf(sc7 - newMax)
        wSum = wSum * oldScale + (w0 + w1 + w2 + w3) + (w4 + w5 + w6 + w7)
        template accVal(m: static int, wm: cfloat) =
          block:
            let pv0 = sV[m * Gqa8LdsStrideU64 + lane]
            let pv1 = sV[m * Gqa8LdsStrideU64 + 32 + lane]
            a0 = hippoFmaf(wm, hippoHalfToFloat(uint16(pv0 and 0xFFFF'u64)), a0)
            a1 = hippoFmaf(wm, hippoHalfToFloat(uint16((pv0 shr 16'u64) and 0xFFFF'u64)), a1)
            a2 = hippoFmaf(wm, hippoHalfToFloat(uint16((pv0 shr 32'u64) and 0xFFFF'u64)), a2)
            a3 = hippoFmaf(wm, hippoHalfToFloat(uint16(pv0 shr 48'u64)), a3)
            a4 = hippoFmaf(wm, hippoHalfToFloat(uint16(pv1 and 0xFFFF'u64)), a4)
            a5 = hippoFmaf(wm, hippoHalfToFloat(uint16((pv1 shr 16'u64) and 0xFFFF'u64)), a5)
            a6 = hippoFmaf(wm, hippoHalfToFloat(uint16((pv1 shr 32'u64) and 0xFFFF'u64)), a6)
            a7 = hippoFmaf(wm, hippoHalfToFloat(uint16(pv1 shr 48'u64)), a7)
        accVal(0, w0); accVal(1, w1); accVal(2, w2); accVal(3, w3)
        accVal(4, w4); accVal(5, w5); accVal(6, w6); accVal(7, w7)

    template gqa8LdsScoreOne*(sK, sV, lane, mIdx, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                              wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7: untyped) =
      ## Score a single key index mIdx from the uint64 LDS tile with online softmax.
      block:
        let pk0 = sK[mIdx * Gqa8LdsStrideU64 + lane]
        let pk1 = sK[mIdx * Gqa8LdsStrideU64 + 32 + lane]
        var d = hippoFmaf(q0, hippoHalfToFloat(uint16(pk0 and 0xFFFF'u64)),
                hippoFmaf(q1, hippoHalfToFloat(uint16((pk0 shr 16'u64) and 0xFFFF'u64)),
                hippoFmaf(q2, hippoHalfToFloat(uint16((pk0 shr 32'u64) and 0xFFFF'u64)),
                          q3 * hippoHalfToFloat(uint16(pk0 shr 48'u64)))))
        d = hippoFmaf(q4, hippoHalfToFloat(uint16(pk1 and 0xFFFF'u64)),
            hippoFmaf(q5, hippoHalfToFloat(uint16((pk1 shr 16'u64) and 0xFFFF'u64)),
            hippoFmaf(q6, hippoHalfToFloat(uint16((pk1 shr 32'u64) and 0xFFFF'u64)),
            hippoFmaf(q7, hippoHalfToFloat(uint16(pk1 shr 48'u64)), d))))
        let sc = warpAllReduceSum(d) * scale
        let newMax = hippoFmaxf(wMax, sc)
        let oldScale = hippoExpf(wMax - newMax)
        let cw = hippoExpf(sc - newMax)
        wSum = wSum * oldScale + cw
        wMax = newMax
        let pv0 = sV[mIdx * Gqa8LdsStrideU64 + lane]
        let pv1 = sV[mIdx * Gqa8LdsStrideU64 + 32 + lane]
        a0 = hippoFmaf(cw, hippoHalfToFloat(uint16(pv0 and 0xFFFF'u64)), a0 * oldScale)
        a1 = hippoFmaf(cw, hippoHalfToFloat(uint16((pv0 shr 16'u64) and 0xFFFF'u64)), a1 * oldScale)
        a2 = hippoFmaf(cw, hippoHalfToFloat(uint16((pv0 shr 32'u64) and 0xFFFF'u64)), a2 * oldScale)
        a3 = hippoFmaf(cw, hippoHalfToFloat(uint16(pv0 shr 48'u64)), a3 * oldScale)
        a4 = hippoFmaf(cw, hippoHalfToFloat(uint16(pv1 and 0xFFFF'u64)), a4 * oldScale)
        a5 = hippoFmaf(cw, hippoHalfToFloat(uint16((pv1 shr 16'u64) and 0xFFFF'u64)), a5 * oldScale)
        a6 = hippoFmaf(cw, hippoHalfToFloat(uint16((pv1 shr 32'u64) and 0xFFFF'u64)), a6 * oldScale)
        a7 = hippoFmaf(cw, hippoHalfToFloat(uint16(pv1 shr 48'u64)), a7 * oldScale)

    template gqa8LdsDenseLoop*(kArr, vArr, sK, sV, lane, warpId, kvDim, kvHeadOff,
                               b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                               wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                               kStart, kEnd: untyped) =
      ## Cooperative 8-KV uint64 LDS dense range loop for GQA-8 headDim=256 FlashDecoding.
      block:
        let myW0 = warpId * Gqa8LdsStrideU64 + lane
        let myW1 = myW0 + 32
        var kpBase = kStart
        while kpBase < kEnd:
          let myKp = kpBase + cint(warpId)
          if myKp < kEnd:
            let kb = myKp * kvDim + kvHeadOff
            sK[myW0] = hippoLoadU64(cast[ptr uint8](addr kArr[kb + b0]))
            sK[myW1] = hippoLoadU64(cast[ptr uint8](addr kArr[kb + b1]))
            sV[myW0] = hippoLoadU64(cast[ptr uint8](addr vArr[kb + b0]))
            sV[myW1] = hippoLoadU64(cast[ptr uint8](addr vArr[kb + b1]))
          hippoSyncthreads()
          let rem = kEnd - kpBase
          if rem >= 8'i32:
            gqa8LdsScoreTile8(sK, sV, lane, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                              wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          else:
            let tl = int(rem)
            var m = 0
            while m < tl:
              gqa8LdsScoreOne(sK, sV, lane, m, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                              wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
              m += 1
          hippoSyncthreads()
          kpBase = kpBase + 8'i32

    proc attentionCausalGqa8LdsSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                           kCache, vCache: ptr uint16,
                                           nHead, nHeadKv, headDim, startPos, nSplits: cint,
                                           scale: cfloat) {.hippoGlobal.} =
      ## GQA-8 cooperative LDS-T8 split-K FlashDecoding (headDim=256, 8 Q-heads share 1 KV load).
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let maxKeyPos = startPos + t
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qBase = (t * nHead + h) * headDim
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
      let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
      let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
      let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

      let b0 = cint(lane * 4)
      let b1 = cint(128 + lane * 4)
      let q0 = qArr[qBase + b0]; let q1 = qArr[qBase + b0 + 1'i32]
      let q2 = qArr[qBase + b0 + 2'i32]; let q3 = qArr[qBase + b0 + 3'i32]
      let q4 = qArr[qBase + b1]; let q5 = qArr[qBase + b1 + 1'i32]
      let q6 = qArr[qBase + b1 + 2'i32]; let q7 = qArr[qBase + b1 + 3'i32]
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var wMax = -1e30'f32; var wSum = 0.0'f32

      let nKeys = maxKeyPos + 1'i32
      let chunk = (nKeys + nSplits - 1'i32) div nSplits
      let kStart = s * chunk
      var kEnd = kStart + chunk
      if kEnd > nKeys: kEnd = nKeys
      gqa8LdsDenseLoop(kArr, vArr, sK, sV, lane, warpId, kvDim, kvHeadOff,
                       b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7, kStart, kEnd)

      let slot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[slot] = wMax; pSum[slot] = wSum
      let accBase = slot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

    proc attentionCausalPosGqa8LdsSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                              kCache, vCache: ptr uint16,
                                              posPtr: ptr cint,
                                              nHead, nHeadKv, headDim, nSplits: cint,
                                              scale: cfloat) {.hippoGlobal.} =
      ## GQA-8 cooperative LDS-T8 split-K FlashDecoding reading startPos from posPtr[] (HIP Graph safe).
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let startPos = posPtr[]
      let maxKeyPos = startPos + t
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qBase = (t * nHead + h) * headDim
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
      let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
      let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
      let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

      let b0 = cint(lane * 4)
      let b1 = cint(128 + lane * 4)
      let q0 = qArr[qBase + b0]; let q1 = qArr[qBase + b0 + 1'i32]
      let q2 = qArr[qBase + b0 + 2'i32]; let q3 = qArr[qBase + b0 + 3'i32]
      let q4 = qArr[qBase + b1]; let q5 = qArr[qBase + b1 + 1'i32]
      let q6 = qArr[qBase + b1 + 2'i32]; let q7 = qArr[qBase + b1 + 3'i32]
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var wMax = -1e30'f32; var wSum = 0.0'f32

      let nKeys = maxKeyPos + 1'i32
      let chunk = (nKeys + nSplits - 1'i32) div nSplits
      let kStart = s * chunk
      var kEnd = kStart + chunk
      if kEnd > nKeys: kEnd = nKeys
      gqa8LdsDenseLoop(kArr, vArr, sK, sV, lane, warpId, kvDim, kvHeadOff,
                       b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7, kStart, kEnd)

      let slot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[slot] = wMax; pSum[slot] = wSum
      let accBase = slot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

    proc attentionBatchedGqa8LdsSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                            kCache, vCache: ptr uint16,
                                            posArr, slotArr: ptr cint,
                                            nHead, nHeadKv, headDim, maxContextLen, nSplits: cint,
                                            scale: cfloat) {.hippoGlobal.} =
      ## Batched multi-slot GQA-8 cooperative LDS-T8 split-K FlashDecoding (headDim=256, 8x less KV reads).
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
      let slotIdx = cast[ptr UncheckedArray[cint]](slotArr)[t]
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let slotKvOff = int64(slotIdx) * int64(maxContextLen) * int64(kvDim)
      let qBase = (t * nHead + h) * headDim
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let kArr = cast[ptr UncheckedArray[uint16]](addr cast[ptr UncheckedArray[uint16]](kCache)[slotKvOff])
      let vArr = cast[ptr UncheckedArray[uint16]](addr cast[ptr UncheckedArray[uint16]](vCache)[slotKvOff])
      let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
      let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
      let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

      let b0 = cint(lane * 4)
      let b1 = cint(128 + lane * 4)
      let q0 = qArr[qBase + b0]; let q1 = qArr[qBase + b0 + 1'i32]
      let q2 = qArr[qBase + b0 + 2'i32]; let q3 = qArr[qBase + b0 + 3'i32]
      let q4 = qArr[qBase + b1]; let q5 = qArr[qBase + b1 + 1'i32]
      let q6 = qArr[qBase + b1 + 2'i32]; let q7 = qArr[qBase + b1 + 3'i32]
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var wMax = -1e30'f32; var wSum = 0.0'f32

      let nKeys = maxKeyPos + 1'i32
      let chunk = (nKeys + nSplits - 1'i32) div nSplits
      let kStart = s * chunk
      var kEnd = kStart + chunk
      if kEnd > nKeys: kEnd = nKeys
      gqa8LdsDenseLoop(kArr, vArr, sK, sV, lane, warpId, kvDim, kvHeadOff,
                       b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7, kStart, kEnd)

      let pSlot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[pSlot] = wMax; pSum[pSlot] = wSum
      let accBase = pSlot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

    template gqa8LdsScoreTile8Q8*(sK, sV, sKS, sVS, lane, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                  wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7: untyped) =
      ## Opt #146: Score a full 8-KV direct-Q8 uint32 LDS tile (4.7 KB LDS, zero FP16 round-trip, 1000x higher precision).
      block:
        let g0 = lane shr 3
        let g1 = 4 + g0
        template scoreKey(m: static int): cfloat =
          block:
            let pk0 = sK[m * Gqa8LdsStrideU32 + lane]
            let pk1 = sK[m * Gqa8LdsStrideU32 + 32 + lane]
            let d0 = hippoFmaf(q0, cfloat(cast[int8](uint8(pk0 and 0xFF'u32))),
                     hippoFmaf(q1, cfloat(cast[int8](uint8((pk0 shr 8'u32) and 0xFF'u32))),
                     hippoFmaf(q2, cfloat(cast[int8](uint8((pk0 shr 16'u32) and 0xFF'u32))),
                               q3 * cfloat(cast[int8](uint8(pk0 shr 24'u32))))))
            let d1 = hippoFmaf(q4, cfloat(cast[int8](uint8(pk1 and 0xFF'u32))),
                     hippoFmaf(q5, cfloat(cast[int8](uint8((pk1 shr 8'u32) and 0xFF'u32))),
                     hippoFmaf(q6, cfloat(cast[int8](uint8((pk1 shr 16'u32) and 0xFF'u32))),
                               q7 * cfloat(cast[int8](uint8(pk1 shr 24'u32))))))
            warpAllReduceSum(hippoFmaf(d0, sKS[m * 8 + g0], d1 * sKS[m * 8 + g1])) * scale
        let sc0 = scoreKey(0); let sc1 = scoreKey(1)
        let sc2 = scoreKey(2); let sc3 = scoreKey(3)
        let sc4 = scoreKey(4); let sc5 = scoreKey(5)
        let sc6 = scoreKey(6); let sc7 = scoreKey(7)
        let tMax = hippoFmaxf(hippoFmaxf(hippoFmaxf(sc0, sc1), hippoFmaxf(sc2, sc3)),
                              hippoFmaxf(hippoFmaxf(sc4, sc5), hippoFmaxf(sc6, sc7)))
        let newMax = hippoFmaxf(wMax, tMax)
        let oldScale = hippoExpf(wMax - newMax)
        wMax = newMax
        a0 = a0 * oldScale; a1 = a1 * oldScale; a2 = a2 * oldScale; a3 = a3 * oldScale
        a4 = a4 * oldScale; a5 = a5 * oldScale; a6 = a6 * oldScale; a7 = a7 * oldScale
        let w0 = hippoExpf(sc0 - newMax); let w1 = hippoExpf(sc1 - newMax)
        let w2 = hippoExpf(sc2 - newMax); let w3 = hippoExpf(sc3 - newMax)
        let w4 = hippoExpf(sc4 - newMax); let w5 = hippoExpf(sc5 - newMax)
        let w6 = hippoExpf(sc6 - newMax); let w7 = hippoExpf(sc7 - newMax)
        wSum = wSum * oldScale + (w0 + w1 + w2 + w3) + (w4 + w5 + w6 + w7)
        template accVal(m: static int, wm: cfloat) =
          block:
            let pv0 = sV[m * Gqa8LdsStrideU32 + lane]
            let pv1 = sV[m * Gqa8LdsStrideU32 + 32 + lane]
            let w0s = wm * sVS[m * 8 + g0]
            let w1s = wm * sVS[m * 8 + g1]
            a0 = hippoFmaf(w0s, cfloat(cast[int8](uint8(pv0 and 0xFF'u32))), a0)
            a1 = hippoFmaf(w0s, cfloat(cast[int8](uint8((pv0 shr 8'u32) and 0xFF'u32))), a1)
            a2 = hippoFmaf(w0s, cfloat(cast[int8](uint8((pv0 shr 16'u32) and 0xFF'u32))), a2)
            a3 = hippoFmaf(w0s, cfloat(cast[int8](uint8(pv0 shr 24'u32))), a3)
            a4 = hippoFmaf(w1s, cfloat(cast[int8](uint8(pv1 and 0xFF'u32))), a4)
            a5 = hippoFmaf(w1s, cfloat(cast[int8](uint8((pv1 shr 8'u32) and 0xFF'u32))), a5)
            a6 = hippoFmaf(w1s, cfloat(cast[int8](uint8((pv1 shr 16'u32) and 0xFF'u32))), a6)
            a7 = hippoFmaf(w1s, cfloat(cast[int8](uint8(pv1 shr 24'u32))), a7)
        accVal(0, w0); accVal(1, w1); accVal(2, w2); accVal(3, w3)
        accVal(4, w4); accVal(5, w5); accVal(6, w6); accVal(7, w7)

    template gqa8LdsScoreOneQ8*(sK, sV, sKS, sVS, lane, mIdx, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7: untyped) =
      ## Opt #146: Score a single key index mIdx from the direct-Q8 uint32 LDS tile with online softmax.
      block:
        let g0 = lane shr 3
        let g1 = 4 + g0
        let pk0 = sK[mIdx * Gqa8LdsStrideU32 + lane]
        let pk1 = sK[mIdx * Gqa8LdsStrideU32 + 32 + lane]
        let d0 = hippoFmaf(q0, cfloat(cast[int8](uint8(pk0 and 0xFF'u32))),
                 hippoFmaf(q1, cfloat(cast[int8](uint8((pk0 shr 8'u32) and 0xFF'u32))),
                 hippoFmaf(q2, cfloat(cast[int8](uint8((pk0 shr 16'u32) and 0xFF'u32))),
                           q3 * cfloat(cast[int8](uint8(pk0 shr 24'u32))))))
        let d1 = hippoFmaf(q4, cfloat(cast[int8](uint8(pk1 and 0xFF'u32))),
                 hippoFmaf(q5, cfloat(cast[int8](uint8((pk1 shr 8'u32) and 0xFF'u32))),
                 hippoFmaf(q6, cfloat(cast[int8](uint8((pk1 shr 16'u32) and 0xFF'u32))),
                           q7 * cfloat(cast[int8](uint8(pk1 shr 24'u32))))))
        let sc = warpAllReduceSum(hippoFmaf(d0, sKS[mIdx * 8 + g0], d1 * sKS[mIdx * 8 + g1])) * scale
        let newMax = hippoFmaxf(wMax, sc)
        let oldScale = hippoExpf(wMax - newMax)
        let cw = hippoExpf(sc - newMax)
        wSum = wSum * oldScale + cw
        wMax = newMax
        let pv0 = sV[mIdx * Gqa8LdsStrideU32 + lane]
        let pv1 = sV[mIdx * Gqa8LdsStrideU32 + 32 + lane]
        let w0s = cw * sVS[mIdx * 8 + g0]
        let w1s = cw * sVS[mIdx * 8 + g1]
        a0 = hippoFmaf(w0s, cfloat(cast[int8](uint8(pv0 and 0xFF'u32))), a0 * oldScale)
        a1 = hippoFmaf(w0s, cfloat(cast[int8](uint8((pv0 shr 8'u32) and 0xFF'u32))), a1 * oldScale)
        a2 = hippoFmaf(w0s, cfloat(cast[int8](uint8((pv0 shr 16'u32) and 0xFF'u32))), a2 * oldScale)
        a3 = hippoFmaf(w0s, cfloat(cast[int8](uint8(pv0 shr 24'u32))), a3 * oldScale)
        a4 = hippoFmaf(w1s, cfloat(cast[int8](uint8(pv1 and 0xFF'u32))), a4 * oldScale)
        a5 = hippoFmaf(w1s, cfloat(cast[int8](uint8((pv1 shr 8'u32) and 0xFF'u32))), a5 * oldScale)
        a6 = hippoFmaf(w1s, cfloat(cast[int8](uint8((pv1 shr 16'u32) and 0xFF'u32))), a6 * oldScale)
        a7 = hippoFmaf(w1s, cfloat(cast[int8](uint8(pv1 shr 24'u32))), a7 * oldScale)

    template gqa8LdsDenseLoopQ8*(kBasePtr, vBasePtr, kvScaleOffBytes, sK, sV, sKS, sVS, lane, warpId, kvDim, kvHeadOff,
                                 b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                 wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                                 kStart, kEnd: untyped) =
      ## Cooperative 8-KV direct-Q8 uint32 LDS dense range loop for GQA-8 headDim=256 FlashDecoding.
      block:
        let kBytes = cast[ptr UncheckedArray[uint8]](kBasePtr)
        let vBytes = cast[ptr UncheckedArray[uint8]](vBasePtr)
        let kSc = cast[ptr UncheckedArray[uint16]](cast[uint](kBasePtr) + uint(kvScaleOffBytes))
        let vSc = cast[ptr UncheckedArray[uint16]](cast[uint](vBasePtr) + uint(kvScaleOffBytes))
        let myW0 = warpId * Gqa8LdsStrideU32 + lane
        let myW1 = myW0 + 32
        var kpBase = kStart
        while kpBase < kEnd:
          let myKp = kpBase + cint(warpId)
          if myKp < kEnd:
            let kb = int64(myKp) * int64(kvDim) + int64(kvHeadOff)
            sK[myW0] = hippoLoadU32(addr kBytes[kb + int64(b0)])
            sK[myW1] = hippoLoadU32(addr kBytes[kb + int64(b1)])
            sV[myW0] = hippoLoadU32(addr vBytes[kb + int64(b0)])
            sV[myW1] = hippoLoadU32(addr vBytes[kb + int64(b1)])
            if lane < 8:
              let scBase = kb shr 5
              sKS[warpId * 8 + lane] = hippoHalfToFloat(kSc[scBase + int64(lane)])
              sVS[warpId * 8 + lane] = hippoHalfToFloat(vSc[scBase + int64(lane)])
          hippoSyncthreads()
          let rem = kEnd - kpBase
          if rem >= 8'i32:
            gqa8LdsScoreTile8Q8(sK, sV, sKS, sVS, lane, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          else:
            let tl = int(rem)
            var m = 0
            while m < tl:
              gqa8LdsScoreOneQ8(sK, sV, sKS, sVS, lane, m, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
              m += 1
          hippoSyncthreads()
          kpBase = kpBase + 8'i32

    proc attentionCausalGqa8LdsSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                             kCache, vCache: ptr uint8,
                                             nHead, nHeadKv, headDim, startPos, nSplits: cint,
                                             kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
      ## GQA-8 cooperative direct-Q8 LDS-T8 split-K FlashDecoding over split-layout Q8_0 KV cache (headDim=256).
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sKS {.hippoShared.}: array[8 * 8, cfloat]
      var sVS {.hippoShared.}: array[8 * 8, cfloat]
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let maxKeyPos = startPos + t
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qBase = (t * nHead + h) * headDim
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
      let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
      let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

      let b0 = cint(lane * 4)
      let b1 = cint(128 + lane * 4)
      let q0 = qArr[qBase + b0]; let q1 = qArr[qBase + b0 + 1'i32]
      let q2 = qArr[qBase + b0 + 2'i32]; let q3 = qArr[qBase + b0 + 3'i32]
      let q4 = qArr[qBase + b1]; let q5 = qArr[qBase + b1 + 1'i32]
      let q6 = qArr[qBase + b1 + 2'i32]; let q7 = qArr[qBase + b1 + 3'i32]
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var wMax = -1e30'f32; var wSum = 0.0'f32

      let nKeys = maxKeyPos + 1'i32
      let chunk = (nKeys + nSplits - 1'i32) div nSplits
      let kStart = s * chunk
      var kEnd = kStart + chunk
      if kEnd > nKeys: kEnd = nKeys
      gqa8LdsDenseLoopQ8(kCache, vCache, kvScaleOffBytes, sK, sV, sKS, sVS, lane, warpId, kvDim, kvHeadOff,
                         b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                         wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7, kStart, kEnd)

      let slot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[slot] = wMax; pSum[slot] = wSum
      let accBase = slot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

    proc attentionCausalPosGqa8LdsSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                                kCache, vCache: ptr uint8,
                                                posPtr: ptr cint,
                                                nHead, nHeadKv, headDim, nSplits: cint,
                                                kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
      ## GQA-8 cooperative direct-Q8 LDS-T8 split-K FlashDecoding over Q8_0 KV cache reading startPos from posPtr[].
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sKS {.hippoShared.}: array[8 * 8, cfloat]
      var sVS {.hippoShared.}: array[8 * 8, cfloat]
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let startPos = posPtr[]
      let maxKeyPos = startPos + t
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qBase = (t * nHead + h) * headDim
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
      let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
      let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

      let b0 = cint(lane * 4)
      let b1 = cint(128 + lane * 4)
      let q0 = qArr[qBase + b0]; let q1 = qArr[qBase + b0 + 1'i32]
      let q2 = qArr[qBase + b0 + 2'i32]; let q3 = qArr[qBase + b0 + 3'i32]
      let q4 = qArr[qBase + b1]; let q5 = qArr[qBase + b1 + 1'i32]
      let q6 = qArr[qBase + b1 + 2'i32]; let q7 = qArr[qBase + b1 + 3'i32]
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var wMax = -1e30'f32; var wSum = 0.0'f32

      let nKeys = maxKeyPos + 1'i32
      let chunk = (nKeys + nSplits - 1'i32) div nSplits
      let kStart = s * chunk
      var kEnd = kStart + chunk
      if kEnd > nKeys: kEnd = nKeys
      gqa8LdsDenseLoopQ8(kCache, vCache, kvScaleOffBytes, sK, sV, sKS, sVS, lane, warpId, kvDim, kvHeadOff,
                         b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                         wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7, kStart, kEnd)

      let slot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[slot] = wMax; pSum[slot] = wSum
      let accBase = slot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

    proc attentionBatchedGqa8LdsSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                              kCache, vCache: ptr uint8,
                                              posArr, slotArr: ptr cint,
                                              nHead, nHeadKv, headDim, nSplits: cint,
                                              kvSlotBytes, kvScaleOffBytes: int64,
                                              scale: cfloat) {.hippoGlobal.} =
      ## Batched multi-slot GQA-8 cooperative direct-Q8 LDS-T8 split-K FlashDecoding over Q8_0 KV cache.
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sKS {.hippoShared.}: array[8 * 8, cfloat]
      var sVS {.hippoShared.}: array[8 * 8, cfloat]
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
      let slotIdx = cast[ptr UncheckedArray[cint]](slotArr)[t]
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let slotByteOff = int64(slotIdx) * kvSlotBytes
      let qBase = (t * nHead + h) * headDim
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let kSlot = cast[pointer](cast[uint](kCache) + uint(slotByteOff))
      let vSlot = cast[pointer](cast[uint](vCache) + uint(slotByteOff))
      let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
      let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
      let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

      let b0 = cint(lane * 4)
      let b1 = cint(128 + lane * 4)
      let q0 = qArr[qBase + b0]; let q1 = qArr[qBase + b0 + 1'i32]
      let q2 = qArr[qBase + b0 + 2'i32]; let q3 = qArr[qBase + b0 + 3'i32]
      let q4 = qArr[qBase + b1]; let q5 = qArr[qBase + b1 + 1'i32]
      let q6 = qArr[qBase + b1 + 2'i32]; let q7 = qArr[qBase + b1 + 3'i32]
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var wMax = -1e30'f32; var wSum = 0.0'f32

      let nKeys = maxKeyPos + 1'i32
      let chunk = (nKeys + nSplits - 1'i32) div nSplits
      let kStart = s * chunk
      var kEnd = kStart + chunk
      if kEnd > nKeys: kEnd = nKeys
      gqa8LdsDenseLoopQ8(kSlot, vSlot, kvScaleOffBytes, sK, sV, sKS, sVS, lane, warpId, kvDim, kvHeadOff,
                         b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                         wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7, kStart, kEnd)

      let pSlot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[pSlot] = wMax; pSum[pSlot] = wSum
      let accBase = pSlot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

when HasWmma16:
  const
    FaWmmaBc = 16
    FaWmmaKvStride256 = when HippoRuntime == "CUDA": 256 else: 264 # CUDA fits 48 KiB static shared cap; HIP pads +8 for bank-free LDS.
    FaWmmaKvStride128 = 136 # 128 + 8 uint16 padding -> zero LDS bank conflicts.
    FaWmmaVtStride32 = when HippoRuntime == "CUDA": 32 else: 34 # CUDA fits 48 KiB static shared and 16B-aligns LDS.128; HIP uses odd stride.
    FaWmmaLog2E = 1.4426950408889634'f32

  template faFastExp2f(x: cfloat): cfloat =
    wmmaFastExp2fDev(x)

  template faLoadFrag16Vec(frag: var HippoWmmaHalf16, arr: untyped, baseIdx: int) =
    wmmaLoadFrag16Vec(frag, addr arr[baseIdx])

  template faUnroll16(i: untyped, body: untyped) =
    block:
      const i = 0; body
    block:
      const i = 1; body
    block:
      const i = 2; body
    block:
      const i = 3; body
    block:
      const i = 4; body
    block:
      const i = 5; body
    block:
      const i = 6; body
    block:
      const i = 7; body
    block:
      const i = 8; body
    block:
      const i = 9; body
    block:
      const i = 10; body
    block:
      const i = 11; body
    block:
      const i = 12; body
    block:
      const i = 13; body
    block:
      const i = 14; body
    block:
      const i = 15; body

  template faUnroll8(i: untyped, body: untyped) =
    block:
      const i = 0; body
    block:
      const i = 1; body
    block:
      const i = 2; body
    block:
      const i = 3; body
    block:
      const i = 4; body
    block:
      const i = 5; body
    block:
      const i = 6; body
    block:
      const i = 7; body

  template faLoadFragQ(dstFrag: var HippoWmmaHalf16, qArr: ptr UncheckedArray[cfloat],
                       qBase, dBase, headDim: cint, active: bool) =
    if active:
      faUnroll16(ii):
        let d = dBase + cint(ii)
        let v = if d < headDim: hippoFloatToHalf(qArr[qBase + d]) else: 0'u16
        hippoWmmaSetF16(dstFrag, ii, v)
    else:
      faUnroll16(ii):
        hippoWmmaSetF16(dstFrag, ii, 0'u16)

  template faQkWmmaStep(sPart: var HippoWmmaFloat8, sK: untyped, kRowOff, dBase: int,
                        qFrag: HippoWmmaHalf16) =
    block:
      var fragK {.noinit.}: HippoWmmaHalf16
      faUnroll16(ii):
        hippoWmmaSetF16(fragK, ii, sK[kRowOff + dBase + ii])
      sPart = hippoWmmaF32_16x16x16_f16(fragK, qFrag, sPart)

  template faPvWmmaStep(acc: var HippoWmmaFloat8, sV: untyped, kvStride: static int,
                        dCol: int, fragP: HippoWmmaHalf16) =
    block:
      var fragV {.noinit.}: HippoWmmaHalf16
      faUnroll16(kk):
        hippoWmmaSetF16(fragV, kk, sV[kk * kvStride + dCol])
      acc = hippoWmmaF32_16x16x16_f16(fragV, fragP, acc)

  template faRescaleAcc(acc: var HippoWmmaFloat8, oldScale: cfloat) =
    faUnroll8(ii):
      hippoWmmaSetF32(acc, ii, hippoWmmaGetF32(acc, ii) * oldScale)

  template faStoreAcc(outArr, gateArr: ptr UncheckedArray[cfloat], hasGate: bool,
                      outBase, dBase, headDim: cint,
                      acc: HippoWmmaFloat8, invSum: cfloat) =
    faUnroll8(ii):
      let d = dBase + cint(ii * 2)
      if d < headDim:
        var v = hippoWmmaGetF32(acc, ii) * invSum
        if hasGate:
          v = v / (1.0'f32 + hippoExpf(-gateArr[outBase + d]))
        outArr[outBase + d] = v

  template faLoadKvTile(sK, sV: untyped, kArr, vArr: ptr UncheckedArray[uint16],
                        kBase, maxKeyInBlock, kvDim, kvHeadOff, headDim,
                        loadRow0, loadColBase: cint, colStep, kvStride: static int) =
    let kp = kBase + loadRow0
    let dstRowOff = int(loadRow0) * kvStride
    if kp <= maxKeyInBlock:
      let srcBase = kp * kvDim + kvHeadOff
      var c = loadColBase
      while c < headDim:
        when declared(hippoLoadU64):
          let pk = hippoLoadU64(cast[ptr uint8](addr kArr[srcBase + c]))
          let pv = hippoLoadU64(cast[ptr uint8](addr vArr[srcBase + c]))
          sK[dstRowOff + int(c) + 0] = uint16(pk and 0xFFFF'u64)
          sK[dstRowOff + int(c) + 1] = uint16((pk shr 16'u64) and 0xFFFF'u64)
          sK[dstRowOff + int(c) + 2] = uint16((pk shr 32'u64) and 0xFFFF'u64)
          sK[dstRowOff + int(c) + 3] = uint16((pk shr 48'u64) and 0xFFFF'u64)
          sV[dstRowOff + int(c) + 0] = uint16(pv and 0xFFFF'u64)
          sV[dstRowOff + int(c) + 1] = uint16((pv shr 16'u64) and 0xFFFF'u64)
          sV[dstRowOff + int(c) + 2] = uint16((pv shr 32'u64) and 0xFFFF'u64)
          sV[dstRowOff + int(c) + 3] = uint16((pv shr 48'u64) and 0xFFFF'u64)
        else:
          sK[dstRowOff + int(c) + 0] = kArr[srcBase + c + 0'i32]
          sK[dstRowOff + int(c) + 1] = kArr[srcBase + c + 1'i32]
          sK[dstRowOff + int(c) + 2] = kArr[srcBase + c + 2'i32]
          sK[dstRowOff + int(c) + 3] = kArr[srcBase + c + 3'i32]
          sV[dstRowOff + int(c) + 0] = vArr[srcBase + c + 0'i32]
          sV[dstRowOff + int(c) + 1] = vArr[srcBase + c + 1'i32]
          sV[dstRowOff + int(c) + 2] = vArr[srcBase + c + 2'i32]
          sV[dstRowOff + int(c) + 3] = vArr[srcBase + c + 3'i32]
        c = c + colStep.cint
    else:
      var c = loadColBase
      while c < headDim:
        sK[dstRowOff + int(c) + 0] = 0'u16; sK[dstRowOff + int(c) + 1] = 0'u16
        sK[dstRowOff + int(c) + 2] = 0'u16; sK[dstRowOff + int(c) + 3] = 0'u16
        sV[dstRowOff + int(c) + 0] = 0'u16; sV[dstRowOff + int(c) + 1] = 0'u16
        sV[dstRowOff + int(c) + 2] = 0'u16; sV[dstRowOff + int(c) + 3] = 0'u16
        c = c + colStep.cint

  template faLoadKvTileQ8(sK, sV: untyped, kBasePtr, vBasePtr: pointer,
                          kvScaleOffBytes: int64,
                          kBase, maxKeyInBlock, kvDim, kvHeadOff, headDim,
                          loadRow0, loadColBase: cint, colStep, kvStride: static int) =
    let kp = kBase + loadRow0
    let dstRowOff = int(loadRow0) * kvStride
    if kp <= maxKeyInBlock:
      let srcBase = int64(kp) * int64(kvDim) + int64(kvHeadOff)
      var c = loadColBase
      while c < headDim:
        let pk = kvLoadHalf4Q8(kBasePtr, kvScaleOffBytes, srcBase + int64(c))
        let pv = kvLoadHalf4Q8(vBasePtr, kvScaleOffBytes, srcBase + int64(c))
        sK[dstRowOff + int(c) + 0] = uint16(pk and 0xFFFF'u64)
        sK[dstRowOff + int(c) + 1] = uint16((pk shr 16'u64) and 0xFFFF'u64)
        sK[dstRowOff + int(c) + 2] = uint16((pk shr 32'u64) and 0xFFFF'u64)
        sK[dstRowOff + int(c) + 3] = uint16(pk shr 48'u64)
        sV[dstRowOff + int(c) + 0] = uint16(pv and 0xFFFF'u64)
        sV[dstRowOff + int(c) + 1] = uint16((pv shr 16'u64) and 0xFFFF'u64)
        sV[dstRowOff + int(c) + 2] = uint16((pv shr 32'u64) and 0xFFFF'u64)
        sV[dstRowOff + int(c) + 3] = uint16(pv shr 48'u64)
        c = c + colStep.cint
    else:
      var c = loadColBase
      while c < headDim:
        sK[dstRowOff + int(c) + 0] = 0'u16; sK[dstRowOff + int(c) + 1] = 0'u16
        sK[dstRowOff + int(c) + 2] = 0'u16; sK[dstRowOff + int(c) + 3] = 0'u16
        sV[dstRowOff + int(c) + 0] = 0'u16; sV[dstRowOff + int(c) + 1] = 0'u16
        sV[dstRowOff + int(c) + 2] = 0'u16; sV[dstRowOff + int(c) + 3] = 0'u16
        c = c + colStep.cint

  template faPackFragP(fragP: var HippoWmmaHalf16, laneHi: cint,
                       p0, p1, p2, p3, p4, p5, p6, p7: cfloat) =
    let m0 = cast[cint](wmmaPackHalf2Dev(p0, p1))
    let m1 = cast[cint](wmmaPackHalf2Dev(p2, p3))
    let m2 = cast[cint](wmmaPackHalf2Dev(p4, p5))
    let m3 = cast[cint](wmmaPackHalf2Dev(p6, p7))
    let r0 = hippoShflXor(m0, 16); let r1 = hippoShflXor(m1, 16)
    let r2 = hippoShflXor(m2, 16); let r3 = hippoShflXor(m3, 16)
    let ev0 = cast[uint32](if laneHi == 0'i32: m0 else: r0)
    let od0 = cast[uint32](if laneHi == 0'i32: r0 else: m0)
    let ev1 = cast[uint32](if laneHi == 0'i32: m1 else: r1)
    let od1 = cast[uint32](if laneHi == 0'i32: r1 else: m1)
    let ev2 = cast[uint32](if laneHi == 0'i32: m2 else: r2)
    let od2 = cast[uint32](if laneHi == 0'i32: r2 else: m2)
    let ev3 = cast[uint32](if laneHi == 0'i32: m3 else: r3)
    let od3 = cast[uint32](if laneHi == 0'i32: r3 else: m3)
    hippoWmmaSetF16(fragP, 0, uint16(ev0 and 0xFFFF'u32)); hippoWmmaSetF16(fragP, 1, uint16(od0 and 0xFFFF'u32))
    hippoWmmaSetF16(fragP, 2, uint16(ev0 shr 16'u32)); hippoWmmaSetF16(fragP, 3, uint16(od0 shr 16'u32))
    hippoWmmaSetF16(fragP, 4, uint16(ev1 and 0xFFFF'u32)); hippoWmmaSetF16(fragP, 5, uint16(od1 and 0xFFFF'u32))
    hippoWmmaSetF16(fragP, 6, uint16(ev1 shr 16'u32)); hippoWmmaSetF16(fragP, 7, uint16(od1 shr 16'u32))
    hippoWmmaSetF16(fragP, 8, uint16(ev2 and 0xFFFF'u32)); hippoWmmaSetF16(fragP, 9, uint16(od2 and 0xFFFF'u32))
    hippoWmmaSetF16(fragP, 10, uint16(ev2 shr 16'u32)); hippoWmmaSetF16(fragP, 11, uint16(od2 shr 16'u32))
    hippoWmmaSetF16(fragP, 12, uint16(ev3 and 0xFFFF'u32)); hippoWmmaSetF16(fragP, 13, uint16(od3 and 0xFFFF'u32))
    hippoWmmaSetF16(fragP, 14, uint16(ev3 shr 16'u32)); hippoWmmaSetF16(fragP, 15, uint16(od3 shr 16'u32))

  template attnFlashWmma2DBody(qGroups, rowShift, colMask, colStep: static int,
                               kvQ8: static bool, kvScaleOffBytes: int64) {.dirty.} =
      var sK {.hippoShared16.}: array[FaWmmaBc * FaWmmaKvStride256, uint16]
      var sV {.hippoShared16.}: array[FaWmmaBc * FaWmmaKvStride256, uint16]
      var sS {.hippoShared.}: array[qGroups * 2 * 256, cfloat]

      let h = cint(blockIdx.x)
      let qBlock = cint(blockIdx.y) * cint(qGroups * 16)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let lane16 = cint(lane and 15)
      let laneHi = cint(lane shr 4)
      let warpQ = warpId shr 1
      let warpD = warpId and 1

      let kvGroup = nHead div nHeadKv
      let kvHead = h div kvGroup
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qDim = nHead * headDim

      let qTok = qBlock + cint(warpQ * 16) + lane16
      let qValid = qTok < seqLen
      let qPos = startPos + qTok
      let blockEndTok = if qBlock + cint(qGroups * 16 - 1) < seqLen:
        qBlock + cint(qGroups * 16 - 1) else: seqLen - 1'i32
      let maxKeyInBlock = startPos + blockEndTok
      let warpMinQPos = startPos + qBlock + cint(warpQ * 16)
      let warpMaxQPos = warpMinQPos + 15'i32

      let halfD = ((headDim + 31'i32) div 32'i32) * 16'i32
      let dOff = cint(warpD) * halfD
      let dTiles = ((if dOff + halfD <= headDim: dOff + halfD else: headDim) - dOff + 15'i32) div 16'i32

      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      when not kvQ8:
        let kArr = cast[ptr UncheckedArray[uint16]](kCache)
        let vArr = cast[ptr UncheckedArray[uint16]](vCache)
      let outArr = cast[ptr UncheckedArray[cfloat]](dst)

      let qBase = qTok * qDim + h * headDim
      var q0 {.noinit.}: HippoWmmaHalf16; var q1 {.noinit.}: HippoWmmaHalf16
      var q2 {.noinit.}: HippoWmmaHalf16; var q3 {.noinit.}: HippoWmmaHalf16
      var q4 {.noinit.}: HippoWmmaHalf16; var q5 {.noinit.}: HippoWmmaHalf16
      var q6 {.noinit.}: HippoWmmaHalf16; var q7 {.noinit.}: HippoWmmaHalf16
      faLoadFragQ(q0, qArr, qBase, dOff + 0'i32, headDim, qValid and dTiles > 0'i32)
      faLoadFragQ(q1, qArr, qBase, dOff + 16'i32, headDim, qValid and dTiles > 1'i32)
      faLoadFragQ(q2, qArr, qBase, dOff + 32'i32, headDim, qValid and dTiles > 2'i32)
      faLoadFragQ(q3, qArr, qBase, dOff + 48'i32, headDim, qValid and dTiles > 3'i32)
      faLoadFragQ(q4, qArr, qBase, dOff + 64'i32, headDim, qValid and dTiles > 4'i32)
      faLoadFragQ(q5, qArr, qBase, dOff + 80'i32, headDim, qValid and dTiles > 5'i32)
      faLoadFragQ(q6, qArr, qBase, dOff + 96'i32, headDim, qValid and dTiles > 6'i32)
      faLoadFragQ(q7, qArr, qBase, dOff + 112'i32, headDim, qValid and dTiles > 7'i32)

      var o0 = hippoWmmaZeroF32(); var o1 = hippoWmmaZeroF32()
      var o2 = hippoWmmaZeroF32(); var o3 = hippoWmmaZeroF32()
      var o4 = hippoWmmaZeroF32(); var o5 = hippoWmmaZeroF32()
      var o6 = hippoWmmaZeroF32(); var o7 = hippoWmmaZeroF32()
      var rowMax = -1e30'f32
      var rowSum = 0.0'f32

      let loadRow0 = cint(tid shr rowShift)
      let loadColBase = cint((tid and colMask) * 4)
      let kRowOff = int(lane16) * FaWmmaKvStride256
      let dOffI = int(dOff)
      let dColBase = dOffI + int(lane16)
      let mySBase = (warpQ * 2 + warpD) * 256 + lane * 8
      let otherSBase = (warpQ * 2 + (1 - warpD)) * 256 + lane * 8

      var kBase = 0'i32
      while kBase <= maxKeyInBlock:
        when kvQ8:
          faLoadKvTileQ8(sK, sV, kCache, vCache, kvScaleOffBytes, kBase, maxKeyInBlock, kvDim, kvHeadOff, headDim,
                         loadRow0, loadColBase, colStep, FaWmmaKvStride256)
        else:
          faLoadKvTile(sK, sV, kArr, vArr, kBase, maxKeyInBlock, kvDim, kvHeadOff, headDim,
                       loadRow0, loadColBase, colStep, FaWmmaKvStride256)
        hippoSyncthreads()

        let warpActive = kBase <= warpMaxQPos
        var sPart = hippoWmmaZeroF32()
        if warpActive:
          if dTiles > 0'i32: faQkWmmaStep(sPart, sK, kRowOff, dOffI + 0, q0)
          if dTiles > 1'i32: faQkWmmaStep(sPart, sK, kRowOff, dOffI + 16, q1)
          if dTiles > 2'i32: faQkWmmaStep(sPart, sK, kRowOff, dOffI + 32, q2)
          if dTiles > 3'i32: faQkWmmaStep(sPart, sK, kRowOff, dOffI + 48, q3)
          if dTiles > 4'i32: faQkWmmaStep(sPart, sK, kRowOff, dOffI + 64, q4)
          if dTiles > 5'i32: faQkWmmaStep(sPart, sK, kRowOff, dOffI + 80, q5)
          if dTiles > 6'i32: faQkWmmaStep(sPart, sK, kRowOff, dOffI + 96, q6)
          if dTiles > 7'i32: faQkWmmaStep(sPart, sK, kRowOff, dOffI + 112, q7)
          faUnroll8(ii):
            sS[mySBase + ii] = hippoWmmaGetF32(sPart, ii)
        hippoSyncthreads()

        if warpActive:
          var sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7: cfloat
          let needMask = (kBase + 15'i32) > warpMinQPos
          template calcSc(dstSc: var cfloat, ii: static int) =
            let kIdx = kBase + laneHi + cint(ii * 2)
            var sc = (hippoWmmaGetF32(sPart, ii) + sS[otherSBase + ii]) * scale
            if (needMask and kIdx > qPos) or (not qValid):
              sc = -1e30'f32
            dstSc = sc
          calcSc(sc0, 0); calcSc(sc1, 1); calcSc(sc2, 2); calcSc(sc3, 3)
          calcSc(sc4, 4); calcSc(sc5, 5); calcSc(sc6, 6); calcSc(sc7, 7)

          let localMax = hippoFmaxf(
            hippoFmaxf(hippoFmaxf(sc0, sc1), hippoFmaxf(sc2, sc3)),
            hippoFmaxf(hippoFmaxf(sc4, sc5), hippoFmaxf(sc6, sc7)))
          let blockMax = hippoFmaxf(localMax, hippoShflXor(localMax, 16))
          let newMax = hippoFmaxf(rowMax, blockMax)
          let oldScale = if rowSum > 0.0'f32 and newMax > rowMax: hippoExpf(rowMax - newMax) else: 1.0'f32

          let p0 = if sc0 > -1e29'f32: hippoExpf(sc0 - newMax) else: 0.0'f32
          let p1 = if sc1 > -1e29'f32: hippoExpf(sc1 - newMax) else: 0.0'f32
          let p2 = if sc2 > -1e29'f32: hippoExpf(sc2 - newMax) else: 0.0'f32
          let p3 = if sc3 > -1e29'f32: hippoExpf(sc3 - newMax) else: 0.0'f32
          let p4 = if sc4 > -1e29'f32: hippoExpf(sc4 - newMax) else: 0.0'f32
          let p5 = if sc5 > -1e29'f32: hippoExpf(sc5 - newMax) else: 0.0'f32
          let p6 = if sc6 > -1e29'f32: hippoExpf(sc6 - newMax) else: 0.0'f32
          let p7 = if sc7 > -1e29'f32: hippoExpf(sc7 - newMax) else: 0.0'f32
          let localSum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
          let blockSum = localSum + hippoShflXor(localSum, 16)

          if oldScale != 1.0'f32:
            if dTiles > 0'i32: faRescaleAcc(o0, oldScale)
            if dTiles > 1'i32: faRescaleAcc(o1, oldScale)
            if dTiles > 2'i32: faRescaleAcc(o2, oldScale)
            if dTiles > 3'i32: faRescaleAcc(o3, oldScale)
            if dTiles > 4'i32: faRescaleAcc(o4, oldScale)
            if dTiles > 5'i32: faRescaleAcc(o5, oldScale)
            if dTiles > 6'i32: faRescaleAcc(o6, oldScale)
            if dTiles > 7'i32: faRescaleAcc(o7, oldScale)
          rowSum = rowSum * oldScale + blockSum
          rowMax = newMax

          var fragP {.noinit.}: HippoWmmaHalf16
          faPackFragP(fragP, laneHi, p0, p1, p2, p3, p4, p5, p6, p7)
          if dTiles > 0'i32: faPvWmmaStep(o0, sV, FaWmmaKvStride256, dColBase + 0, fragP)
          if dTiles > 1'i32: faPvWmmaStep(o1, sV, FaWmmaKvStride256, dColBase + 16, fragP)
          if dTiles > 2'i32: faPvWmmaStep(o2, sV, FaWmmaKvStride256, dColBase + 32, fragP)
          if dTiles > 3'i32: faPvWmmaStep(o3, sV, FaWmmaKvStride256, dColBase + 48, fragP)
          if dTiles > 4'i32: faPvWmmaStep(o4, sV, FaWmmaKvStride256, dColBase + 64, fragP)
          if dTiles > 5'i32: faPvWmmaStep(o5, sV, FaWmmaKvStride256, dColBase + 80, fragP)
          if dTiles > 6'i32: faPvWmmaStep(o6, sV, FaWmmaKvStride256, dColBase + 96, fragP)
          if dTiles > 7'i32: faPvWmmaStep(o7, sV, FaWmmaKvStride256, dColBase + 112, fragP)

        hippoSyncthreads()
        kBase = kBase + FaWmmaBc.cint

      if qValid:
        let invSum = if rowSum > 0.0'f32: 1.0'f32 / rowSum else: 0.0'f32
        let outBase = qTok * qDim + h * headDim
        let gateArr = cast[ptr UncheckedArray[cfloat]](gateData)
        let hasGate = gateData != nil
        if dTiles > 0'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, dOff + 0'i32 + laneHi, headDim, o0, invSum)
        if dTiles > 1'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, dOff + 16'i32 + laneHi, headDim, o1, invSum)
        if dTiles > 2'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, dOff + 32'i32 + laneHi, headDim, o2, invSum)
        if dTiles > 3'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, dOff + 48'i32 + laneHi, headDim, o3, invSum)
        if dTiles > 4'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, dOff + 64'i32 + laneHi, headDim, o4, invSum)
        if dTiles > 5'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, dOff + 80'i32 + laneHi, headDim, o5, invSum)
        if dTiles > 6'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, dOff + 96'i32 + laneHi, headDim, o6, invSum)
        if dTiles > 7'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, dOff + 112'i32 + laneHi, headDim, o7, invSum)

  template defineAttnFlashWmma2DKernel(procName: untyped, qGroups: static int,
                                       rowShift, colMask, colStep: static int) {.dirty.} =
    proc procName(dst, qData, gateData: ptr cfloat, kCache, vCache: ptr uint16,
                  nHead, nHeadKv, headDim, startPos, seqLen: cint,
                  scale: cfloat) {.hippoGlobal.} =
      ## RDNA3/3.5 WMMA FlashAttention-2 causal prefill (Br = qGroups*16, 2D split, headDim <= 256).
      attnFlashWmma2DBody(qGroups, rowShift, colMask, colStep, false, 0'i64)

  template defineAttnFlashWmma2DQ8Kernel(procName: untyped, qGroups: static int,
                                         rowShift, colMask, colStep: static int) {.dirty.} =
    proc procName(dst, qData, gateData: ptr cfloat, kCache, vCache: ptr uint8,
                  nHead, nHeadKv, headDim, startPos, seqLen: cint,
                  kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
      ## RDNA3/3.5 WMMA FlashAttention-2 causal prefill over Q8_0 KV cache (Br = qGroups*16, headDim <= 256).
      attnFlashWmma2DBody(qGroups, rowShift, colMask, colStep, true, kvScaleOffBytes)

  defineAttnFlashWmma2DKernel(attentionFlashWmma32Kernel, 2, 3, 7, 32)
  defineAttnFlashWmma2DKernel(attentionFlashWmma64Kernel, 4, 4, 15, 64)
  defineAttnFlashWmma2DQ8Kernel(attentionFlashWmma32Q8Kernel, 2, 3, 7, 32)
  defineAttnFlashWmma2DQ8Kernel(attentionFlashWmma64Q8Kernel, 4, 4, 15, 64)

  template attnFlashWmmaGqa4Bc32Body(kvQ8: static bool, kvScaleOffBytes: int64) {.dirty.} =
    var sK {.hippoShared16.}: array[32 * FaWmmaKvStride256, uint16]
    var sVT {.hippoShared16.}: array[256 * FaWmmaVtStride32, uint16]
    var sS {.hippoShared.}: array[4 * 2 * 2 * 256, cfloat]

    let nQBlocks = (seqLen + 15'i32) shr 4'i32
    let qBlock = (nQBlocks - 1'i32 - cint(blockIdx.x)) * 16'i32
    let gqaBlk = cint(blockIdx.y)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let lane16 = cint(lane and 15)
    let laneHi = cint(lane shr 4)
    let warpH = warpId shr 1
    let warpD = warpId and 1

    let h = gqaBlk * 4'i32 + cint(warpH)
    let kvGroup = nHead div nHeadKv
    let kvHead = (gqaBlk * 4'i32) div kvGroup
    let kvDim = nHeadKv * 256'i32
    let kvHeadOff = kvHead * 256'i32
    let qDim = nHead * 256'i32

    let qTok = qBlock + lane16
    let qValid = qTok < seqLen
    let qPos = startPos + qTok
    let blockEndTok = if qBlock + 15'i32 < seqLen: qBlock + 15'i32 else: seqLen - 1'i32
    let maxKeyInBlock = startPos + blockEndTok
    let warpMinQPos = startPos + qBlock
    let dOff = cint(warpD * 128)

    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    when not kvQ8:
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let qBase = qTok * qDim + h * 256'i32
    var q0 {.noinit.}: HippoWmmaHalf16; var q1 {.noinit.}: HippoWmmaHalf16
    var q2 {.noinit.}: HippoWmmaHalf16; var q3 {.noinit.}: HippoWmmaHalf16
    var q4 {.noinit.}: HippoWmmaHalf16; var q5 {.noinit.}: HippoWmmaHalf16
    var q6 {.noinit.}: HippoWmmaHalf16; var q7 {.noinit.}: HippoWmmaHalf16
    if qIsFp16 != 0'i32:
      let qArr16 = cast[ptr UncheckedArray[uint16]](qData)
      let okQ = if qValid: 1'i32 else: 0'i32
      template ldQ16Vec(dstFrag: untyped, dBase: cint) =
        block:
          var tmp0 {.noinit.}: WmmaX16Dev
          var tmp1 {.noinit.}: WmmaX16Dev
          wmmaLoad16BOutDev(addr tmp0, addr qArr16[qBase + dBase], okQ)
          wmmaLoad16BOutDev(addr tmp1, addr qArr16[qBase + dBase + 8'i32], okQ)
          let dp = cast[ptr UncheckedArray[uint32]](addr dstFrag)
          let p0 = cast[ptr UncheckedArray[uint32]](addr tmp0)
          let p1 = cast[ptr UncheckedArray[uint32]](addr tmp1)
          dp[0] = p0[0]; dp[1] = p0[1]; dp[2] = p0[2]; dp[3] = p0[3]
          dp[4] = p1[0]; dp[5] = p1[1]; dp[6] = p1[2]; dp[7] = p1[3]
      ldQ16Vec(q0, dOff + 0'i32);  ldQ16Vec(q1, dOff + 16'i32)
      ldQ16Vec(q2, dOff + 32'i32); ldQ16Vec(q3, dOff + 48'i32)
      ldQ16Vec(q4, dOff + 64'i32); ldQ16Vec(q5, dOff + 80'i32)
      ldQ16Vec(q6, dOff + 96'i32); ldQ16Vec(q7, dOff + 112'i32)
    else:
      faLoadFragQ(q0, qArr, qBase, dOff + 0'i32, 256'i32, qValid)
      faLoadFragQ(q1, qArr, qBase, dOff + 16'i32, 256'i32, qValid)
      faLoadFragQ(q2, qArr, qBase, dOff + 32'i32, 256'i32, qValid)
      faLoadFragQ(q3, qArr, qBase, dOff + 48'i32, 256'i32, qValid)
      faLoadFragQ(q4, qArr, qBase, dOff + 64'i32, 256'i32, qValid)
      faLoadFragQ(q5, qArr, qBase, dOff + 80'i32, 256'i32, qValid)
      faLoadFragQ(q6, qArr, qBase, dOff + 96'i32, 256'i32, qValid)
      faLoadFragQ(q7, qArr, qBase, dOff + 112'i32, 256'i32, qValid)

    let qn0 = wmmaPackTileFromHalf16(q0); let qn1 = wmmaPackTileFromHalf16(q1)
    let qn2 = wmmaPackTileFromHalf16(q2); let qn3 = wmmaPackTileFromHalf16(q3)
    let qn4 = wmmaPackTileFromHalf16(q4); let qn5 = wmmaPackTileFromHalf16(q5)
    let qn6 = wmmaPackTileFromHalf16(q6); let qn7 = wmmaPackTileFromHalf16(q7)

    var o0 = hippoWmmaZeroF32(); var o1 = hippoWmmaZeroF32()
    var o2 = hippoWmmaZeroF32(); var o3 = hippoWmmaZeroF32()
    var o4 = hippoWmmaZeroF32(); var o5 = hippoWmmaZeroF32()
    var o6 = hippoWmmaZeroF32(); var o7 = hippoWmmaZeroF32()
    var rowMax = -1e30'f32
    var rowSum = 0.0'f32

    let loadRow = cint(tid shr 4)
    let loadCol0 = cint((tid and 15) * 4)
    let kRow0Off = int(lane16) * FaWmmaKvStride256
    let kRow1Off = int(16'i32 + lane16) * FaWmmaKvStride256
    let dOffI = int(dOff)
    let dColBase = dOffI + int(lane16)
    let myS0Base = (warpH * 2 + warpD) * 512 + lane
    let otherS0Base = (warpH * 2 + (1 - warpD)) * 512 + lane
    let myS1Base = myS0Base + 256
    let otherS1Base = otherS0Base + 256

    var kBase = 0'i32
    while kBase <= maxKeyInBlock:
      let lr0 = loadRow
      let lr1 = loadRow + 16'i32
      let kp0 = kBase + lr0
      let kp1 = kBase + lr1
      let ok0 = kp0 <= maxKeyInBlock
      let ok1 = kp1 <= maxKeyInBlock
      let src0 = int64(kp0) * int64(kvDim) + int64(kvHeadOff)
      let src1 = int64(kp1) * int64(kvDim) + int64(kvHeadOff)
      let skRow0 = int(lr0) * FaWmmaKvStride256
      let skRow1 = int(lr1) * FaWmmaKvStride256

      when declared(hippoLoadU64):
        let swz0 = when HippoRuntime == "CUDA": (int(lr0) and 7) shl 3 else: 0
        let swz1 = when HippoRuntime == "CUDA": (int(lr1) and 7) shl 3 else: 0
        if ok0:
          for pass in 0 ..< 4:
            let c = loadCol0 + cint(pass * 64)
            let cDst = int(c) xor swz0
            when kvQ8:
              cast[ptr uint64](addr sK[skRow0 + cDst])[] = kvLoadHalf4Q8(kCache, kvScaleOffBytes, src0 + int64(c))
            else:
              cast[ptr uint64](addr sK[skRow0 + cDst])[] = hippoLoadU64(cast[ptr uint8](addr kArr[src0 + int64(c)]))
        else:
          for pass in 0 ..< 4:
            let c = loadCol0 + cint(pass * 64)
            cast[ptr uint64](addr sK[skRow0 + (int(c) xor swz0)])[] = 0'u64
        if ok1:
          for pass in 0 ..< 4:
            let c = loadCol0 + cint(pass * 64)
            let cDst = int(c) xor swz1
            when kvQ8:
              cast[ptr uint64](addr sK[skRow1 + cDst])[] = kvLoadHalf4Q8(kCache, kvScaleOffBytes, src1 + int64(c))
            else:
              cast[ptr uint64](addr sK[skRow1 + cDst])[] = hippoLoadU64(cast[ptr uint8](addr kArr[src1 + int64(c)]))
        else:
          for pass in 0 ..< 4:
            let c = loadCol0 + cint(pass * 64)
            cast[ptr uint64](addr sK[skRow1 + (int(c) xor swz1)])[] = 0'u64
        hippoSyncthreads()

        var v00, v01, v02, v03: uint64
        var v10, v11, v12, v13: uint64
        if ok0:
          when kvQ8:
            v00 = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src0 + int64(loadCol0 + 0'i32))
            v01 = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src0 + int64(loadCol0 + 64'i32))
            v02 = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src0 + int64(loadCol0 + 128'i32))
            v03 = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src0 + int64(loadCol0 + 192'i32))
          else:
            v00 = hippoLoadU64(cast[ptr uint8](addr vArr[src0 + int64(loadCol0 + 0'i32)]))
            v01 = hippoLoadU64(cast[ptr uint8](addr vArr[src0 + int64(loadCol0 + 64'i32)]))
            v02 = hippoLoadU64(cast[ptr uint8](addr vArr[src0 + int64(loadCol0 + 128'i32)]))
            v03 = hippoLoadU64(cast[ptr uint8](addr vArr[src0 + int64(loadCol0 + 192'i32)]))
        else:
          v00 = 0'u64; v01 = 0'u64; v02 = 0'u64; v03 = 0'u64
        if ok1:
          when kvQ8:
            v10 = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src1 + int64(loadCol0 + 0'i32))
            v11 = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src1 + int64(loadCol0 + 64'i32))
            v12 = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src1 + int64(loadCol0 + 128'i32))
            v13 = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src1 + int64(loadCol0 + 192'i32))
          else:
            v10 = hippoLoadU64(cast[ptr uint8](addr vArr[src1 + int64(loadCol0 + 0'i32)]))
            v11 = hippoLoadU64(cast[ptr uint8](addr vArr[src1 + int64(loadCol0 + 64'i32)]))
            v12 = hippoLoadU64(cast[ptr uint8](addr vArr[src1 + int64(loadCol0 + 128'i32)]))
            v13 = hippoLoadU64(cast[ptr uint8](addr vArr[src1 + int64(loadCol0 + 192'i32)]))
        else:
          v10 = 0'u64; v11 = 0'u64; v12 = 0'u64; v13 = 0'u64
      else:
        template loadHalfFallback(okF: bool, srcB: int64, skR: int, lrV: cint) =
          if okF:
            for pass in 0 ..< 4:
              let c = loadCol0 + cint(pass * 64)
              for j in 0 ..< 4:
                when kvQ8:
                  sK[skR + int(c) + j] = hippoFloatToHalf(kvLoadElemQ8(kCache, kvScaleOffBytes, srcB + int64(c + cint(j))))
                  sVT[(int(c) + j) * FaWmmaVtStride32 + int(lrV)] = hippoFloatToHalf(kvLoadElemQ8(vCache, kvScaleOffBytes, srcB + int64(c + cint(j))))
                else:
                  sK[skR + int(c) + j] = kArr[srcB + int64(c + cint(j))]
                  sVT[(int(c) + j) * FaWmmaVtStride32 + int(lrV)] = vArr[srcB + int64(c + cint(j))]
          else:
            for pass in 0 ..< 4:
              let c = loadCol0 + cint(pass * 64)
              for j in 0 ..< 4:
                sK[skR + int(c) + j] = 0'u16
                sVT[(int(c) + j) * FaWmmaVtStride32 + int(lrV)] = 0'u16
        loadHalfFallback(ok0, src0, skRow0, lr0)
        loadHalfFallback(ok1, src1, skRow1, lr1)
        hippoSyncthreads()

      var sPart0 = hippoWmmaZeroF32()
      var sPart1 = hippoWmmaZeroF32()
      template qkStep2(dSub: static int, qf: HippoWmmaTileFrag) =
        block:
          var fK0 {.noinit.}: HippoWmmaTileFrag
          var fK1 {.noinit.}: HippoWmmaTileFrag
          when HippoRuntime == "CUDA" and declared(hippoLoadU64):
            wmmaLoadTile16Swz256(fK0, addr sK[0], 0, dOffI + dSub)
            wmmaLoadTile16Swz256(fK1, addr sK[0], 16, dOffI + dSub)
          else:
            wmmaLoadTile16(fK0, addr sK[dOffI + dSub], FaWmmaKvStride256, lane16)
            wmmaLoadTile16(fK1, addr sK[16 * FaWmmaKvStride256 + dOffI + dSub], FaWmmaKvStride256, lane16)
          sPart0 = wmmaMmaNative(fK0, qf, sPart0)
          sPart1 = wmmaMmaNative(fK1, qf, sPart1)
      qkStep2(0, qn0); qkStep2(16, qn1); qkStep2(32, qn2); qkStep2(48, qn3)
      qkStep2(64, qn4); qkStep2(80, qn5); qkStep2(96, qn6); qkStep2(112, qn7)
      wmmaFinalizeAcc(sPart0)
      wmmaFinalizeAcc(sPart1)
      faUnroll8(ii):
        sS[myS0Base + ii * 32] = hippoWmmaGetF32(sPart0, ii)
        sS[myS1Base + ii * 32] = hippoWmmaGetF32(sPart1, ii)

      when declared(hippoLoadU64):
        template stVT(pv: uint64, cOff: static int, lrV: cint) =
          let ci = int(loadCol0) + cOff
          when HippoRuntime == "CUDA":
            let l0 = int(lrV) xor (((ci shr 1) and 3) shl 3)
            let l2 = int(lrV) xor ((((ci + 2) shr 1) and 3) shl 3)
            sVT[(ci + 0) * FaWmmaVtStride32 + l0] = uint16(pv and 0xFFFF'u64)
            sVT[(ci + 1) * FaWmmaVtStride32 + l0] = uint16((pv shr 16'u64) and 0xFFFF'u64)
            sVT[(ci + 2) * FaWmmaVtStride32 + l2] = uint16((pv shr 32'u64) and 0xFFFF'u64)
            sVT[(ci + 3) * FaWmmaVtStride32 + l2] = uint16(pv shr 48'u64)
          else:
            sVT[(ci + 0) * FaWmmaVtStride32 + int(lrV)] = uint16(pv and 0xFFFF'u64)
            sVT[(ci + 1) * FaWmmaVtStride32 + int(lrV)] = uint16((pv shr 16'u64) and 0xFFFF'u64)
            sVT[(ci + 2) * FaWmmaVtStride32 + int(lrV)] = uint16((pv shr 32'u64) and 0xFFFF'u64)
            sVT[(ci + 3) * FaWmmaVtStride32 + int(lrV)] = uint16(pv shr 48'u64)
        stVT(v00, 0, lr0); stVT(v01, 64, lr0); stVT(v02, 128, lr0); stVT(v03, 192, lr0)
        stVT(v10, 0, lr1); stVT(v11, 64, lr1); stVT(v12, 128, lr1); stVT(v13, 192, lr1)
      hippoSyncthreads()

      let needMask = (kBase + 31'i32) > warpMinQPos
      var a0, a1, a2, a3, a4, a5, a6, a7: cfloat
      var b0, b1, b2, b3, b4, b5, b6, b7: cfloat
      template calcSc(sPart: HippoWmmaFloat8, oBase: int, kOff: static cint,
                      r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
        block:
          template one(dstSc: var cfloat, ii: static int) =
            let kIdx = kBase + kOff + laneHi + cint(ii * 2)
            var sc = (hippoWmmaGetF32(sPart, ii) + sS[oBase + ii * 32]) * scaleLog2
            if (needMask and kIdx > qPos) or (not qValid):
              sc = -1e30'f32
            dstSc = sc
          one(r0, 0); one(r1, 1); one(r2, 2); one(r3, 3)
          one(r4, 4); one(r5, 5); one(r6, 6); one(r7, 7)
      calcSc(sPart0, otherS0Base, 0'i32, a0, a1, a2, a3, a4, a5, a6, a7)
      calcSc(sPart1, otherS1Base, 16'i32, b0, b1, b2, b3, b4, b5, b6, b7)

      let maxA = hippoFmaxf(hippoFmaxf(hippoFmaxf(a0, a1), hippoFmaxf(a2, a3)),
                            hippoFmaxf(hippoFmaxf(a4, a5), hippoFmaxf(a6, a7)))
      let maxB = hippoFmaxf(hippoFmaxf(hippoFmaxf(b0, b1), hippoFmaxf(b2, b3)),
                            hippoFmaxf(hippoFmaxf(b4, b5), hippoFmaxf(b6, b7)))
      let localMax = hippoFmaxf(maxA, maxB)
      let blockMax = hippoFmaxf(localMax, hippoShflXor(localMax, 16))
      let newMax = hippoFmaxf(rowMax, blockMax)
      let safeMax = if newMax > -1e29'f32: newMax else: 0.0'f32
      let oldScale = if rowSum > 0.0'f32 and newMax > rowMax: faFastExp2f(rowMax - newMax) else: 1.0'f32
      rowSum = rowSum * oldScale
      rowMax = newMax

      when HippoRuntime == "CUDA":
        if wmmaWarpAnyDev(if oldScale != 1.0'f32: 1'i32 else: 0'i32) != 0'i32:
          let t4 = (cint(lane) and 3'i32) shl 1'i32
          let sE0 = hippoShfl(oldScale, t4)
          let sO0 = hippoShfl(oldScale, t4 + 1'i32)
          let sE1 = hippoShfl(oldScale, t4 + 8'i32)
          let sO1 = hippoShfl(oldScale, t4 + 9'i32)
          wmmaRescaleNativeAcc(o0, sE0, sO0, sE1, sO1); wmmaRescaleNativeAcc(o1, sE0, sO0, sE1, sO1)
          wmmaRescaleNativeAcc(o2, sE0, sO0, sE1, sO1); wmmaRescaleNativeAcc(o3, sE0, sO0, sE1, sO1)
          wmmaRescaleNativeAcc(o4, sE0, sO0, sE1, sO1); wmmaRescaleNativeAcc(o5, sE0, sO0, sE1, sO1)
          wmmaRescaleNativeAcc(o6, sE0, sO0, sE1, sO1); wmmaRescaleNativeAcc(o7, sE0, sO0, sE1, sO1)
      else:
        if oldScale != 1.0'f32:
          faRescaleAcc(o0, oldScale); faRescaleAcc(o1, oldScale)
          faRescaleAcc(o2, oldScale); faRescaleAcc(o3, oldScale)
          faRescaleAcc(o4, oldScale); faRescaleAcc(o5, oldScale)
          faRescaleAcc(o6, oldScale); faRescaleAcc(o7, oldScale)

      var localSum = 0.0'f32
      when HippoRuntime == "CUDA":
        template pvHalfCuda(r0, r1, r2, r3, r4, r5, r6, r7: cfloat, vOff: static int) =
          block:
            let p0 = faFastExp2f(r0 - safeMax); let p1 = faFastExp2f(r1 - safeMax)
            let p2 = faFastExp2f(r2 - safeMax); let p3 = faFastExp2f(r3 - safeMax)
            let p4 = faFastExp2f(r4 - safeMax); let p5 = faFastExp2f(r5 - safeMax)
            let p6 = faFastExp2f(r6 - safeMax); let p7 = faFastExp2f(r7 - safeMax)
            localSum = localSum + ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
            let fragPN = wmmaPackPToTile(p0, p1, p2, p3, p4, p5, p6, p7)
            template step(acc: var HippoWmmaFloat8, dSub: static int) =
              var fV {.noinit.}: HippoWmmaTileFrag
              when declared(hippoLoadU64):
                wmmaLoadTile16Swz32(fV, addr sVT[0], dOffI + dSub, vOff)
              else:
                wmmaLoadTile16(fV, addr sVT[(dOffI + dSub) * FaWmmaVtStride32 + vOff], FaWmmaVtStride32, lane16)
              acc = wmmaMmaNative(fV, fragPN, acc)
            step(o0, 0); step(o1, 16); step(o2, 32); step(o3, 48)
            step(o4, 64); step(o5, 80); step(o6, 96); step(o7, 112)
        pvHalfCuda(a0, a1, a2, a3, a4, a5, a6, a7, 0)
        pvHalfCuda(b0, b1, b2, b3, b4, b5, b6, b7, 16)
        rowSum = rowSum + (localSum + hippoShflXor(localSum, 16))
      else:
        template expAndPack(r0, r1, r2, r3, r4, r5, r6, r7: cfloat, fP, sumV: untyped) =
          block:
            let p0 = faFastExp2f(r0 - safeMax); let p1 = faFastExp2f(r1 - safeMax)
            let p2 = faFastExp2f(r2 - safeMax); let p3 = faFastExp2f(r3 - safeMax)
            let p4 = faFastExp2f(r4 - safeMax); let p5 = faFastExp2f(r5 - safeMax)
            let p6 = faFastExp2f(r6 - safeMax); let p7 = faFastExp2f(r7 - safeMax)
            sumV = sumV + ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
            let fp = cast[ptr UncheckedArray[uint32]](addr fP)
            template pk(idx: static int, v: cfloat) =
              let oth = hippoShflXor(v, 16'i32)
              let ev = if laneHi == 0'i32: v else: oth
              let od = if laneHi == 0'i32: oth else: v
              fp[idx] = wmmaPackHalf2Dev(ev, od)
            pk(0, p0); pk(1, p1); pk(2, p2); pk(3, p3)
            pk(4, p4); pk(5, p5); pk(6, p6); pk(7, p7)
        var fragP {.noinit.}: HippoWmmaHalf16
        expAndPack(a0, a1, a2, a3, a4, a5, a6, a7, fragP, localSum)
        template pvHalf(vOff: static int) =
          block:
            let fragPN = wmmaPackTileFromHalf16(fragP)
            template step(acc: var HippoWmmaFloat8, dSub: static int) =
              var fV {.noinit.}: HippoWmmaTileFrag
              wmmaLoadTile16(fV, addr sVT[(dOffI + dSub) * FaWmmaVtStride32 + vOff], FaWmmaVtStride32, lane16)
              acc = wmmaMmaNative(fV, fragPN, acc)
            step(o0, 0); step(o1, 16); step(o2, 32); step(o3, 48)
            step(o4, 64); step(o5, 80); step(o6, 96); step(o7, 112)
        pvHalf(0)

        expAndPack(b0, b1, b2, b3, b4, b5, b6, b7, fragP, localSum)
        rowSum = rowSum + (localSum + hippoShflXor(localSum, 16))
        pvHalf(16)

      hippoSyncthreads()
      kBase = kBase + 32'i32

    wmmaFinalizeAcc(o0); wmmaFinalizeAcc(o1); wmmaFinalizeAcc(o2); wmmaFinalizeAcc(o3)
    wmmaFinalizeAcc(o4); wmmaFinalizeAcc(o5); wmmaFinalizeAcc(o6); wmmaFinalizeAcc(o7)
    if qValid:
      let invSum = if rowSum > 0.0'f32: 1.0'f32 / rowSum else: 0.0'f32
      let outBase = qTok * qDim + h * 256'i32
      let gateArr = cast[ptr UncheckedArray[cfloat]](gateData)
      let gateArr16 = cast[ptr UncheckedArray[uint16]](gateData)
      let hasGate = gateData != nil
      if outIsFp16 != 0'i32:
        let outArr16 = cast[ptr UncheckedArray[uint16]](dst)
        template store16(dOffBase: cint, accVar: HippoWmmaFloat8) =
          faUnroll8(ii):
            let d = dOffBase + cint(ii * 2)
            var val = hippoWmmaGetF32(accVar, ii) * invSum
            if hasGate:
              let gv = if gateIsFp16 != 0'i32: hippoHalfToFloat(gateArr16[outBase + d])
                       else: gateArr[outBase + d]
              val = val * wmmaFastSigmoidDev(gv)
            outArr16[outBase + d] = hippoFloatToHalf(val)
        store16(dOff + 0'i32 + laneHi, o0)
        store16(dOff + 16'i32 + laneHi, o1)
        store16(dOff + 32'i32 + laneHi, o2)
        store16(dOff + 48'i32 + laneHi, o3)
        store16(dOff + 64'i32 + laneHi, o4)
        store16(dOff + 80'i32 + laneHi, o5)
        store16(dOff + 96'i32 + laneHi, o6)
        store16(dOff + 112'i32 + laneHi, o7)
      else:
        template store32(dOffBase: cint, accVar: HippoWmmaFloat8) =
          faUnroll8(ii):
            let d = dOffBase + cint(ii * 2)
            var val = hippoWmmaGetF32(accVar, ii) * invSum
            if hasGate:
              let gv = if gateIsFp16 != 0'i32: hippoHalfToFloat(gateArr16[outBase + d])
                       else: gateArr[outBase + d]
              val = val * wmmaFastSigmoidDev(gv)
            outArr[outBase + d] = val
        store32(dOff + 0'i32 + laneHi, o0)
        store32(dOff + 16'i32 + laneHi, o1)
        store32(dOff + 32'i32 + laneHi, o2)
        store32(dOff + 48'i32 + laneHi, o3)
        store32(dOff + 64'i32 + laneHi, o4)
        store32(dOff + 80'i32 + laneHi, o5)
        store32(dOff + 96'i32 + laneHi, o6)
        store32(dOff + 112'i32 + laneHi, o7)

  when HippoRuntime == "CUDA":
    template attnFlashWmmaGqa4Bc32CudaBody(kvQ8: static bool, kvScaleOffBytes: int64) {.dirty.} =
      ## Opt #195: 256T (8 warps = 4 heads x 2 D-halves, <=128 regs -> 2 blocks/SM = 16 warps/SM)
      ## native CUDA m16n8k16 0-shuffle FlashAttention-2 with Swz256 128-bit K/V loads, ldmatrix.trans for V (0 STS.U16).
      var sK {.hippoShared16.}: array[32 * 256, uint16]
      var sV {.hippoShared16.}: array[32 * 256, uint16]
      var sS {.hippoShared.}: array[4 * 2 * 2 * 256, cfloat]

      let nQBlocks = (seqLen + 15'i32) shr 4'i32
      let qBlock = (nQBlocks - 1'i32 - cint(blockIdx.x)) * 16'i32
      let gqaBlk = cint(blockIdx.y)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let warpH = warpId shr 1
      let warpD = warpId and 1
      let g = cint(lane shr 2)
      let t = cint(lane and 3)
      let t2 = t shl 1'i32

      let h = gqaBlk * 4'i32 + cint(warpH)
      let kvGroup = nHead div nHeadKv
      let kvHead = (gqaBlk * 4'i32) div kvGroup
      let kvDim = nHeadKv * 256'i32
      let kvHeadOff = kvHead * 256'i32
      let qDim = nHead * 256'i32
      let dOffI = warpD * 128

      let qTok0 = qBlock + g
      let qTok1 = qTok0 + 8'i32
      let qValid0 = qTok0 < seqLen
      let qValid1 = qTok1 < seqLen
      let qPos0 = startPos + qTok0
      let qPos1 = startPos + qTok1
      let blockEndTok = if qBlock + 15'i32 < seqLen: qBlock + 15'i32 else: seqLen - 1'i32
      let maxKeyInBlock = startPos + blockEndTok
      let warpMinQPos = startPos + qBlock

      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let qArr16 = cast[ptr UncheckedArray[uint16]](qData)
      when not kvQ8:
        let kArr = cast[ptr UncheckedArray[uint16]](kCache)
        let vArr = cast[ptr UncheckedArray[uint16]](vCache)

      # Stage Q[4 heads, 16 tokens, 256] into sK (heads 0..1) + sV (heads 2..3) with Swz256, then LDSM (0 shuffles).
      let ldRow0 = cint(tid shr 5)
      let ldCol = cint((tid and 31) * 8)
      let swzCol = int(ldCol) xor ((int(ldRow0) and 7) shl 3)
      var itQ = 0'i32
      while itQ < 8'i32:
        let hr = itQ * 8'i32 + ldRow0
        let headLoc = hr shr 4'i32
        let tokLoc = hr and 15'i32
        let gTok = qBlock + tokLoc
        let gHead = gqaBlk * 4'i32 + headLoc
        let okQ = if gTok < seqLen: 1'i32 else: 0'i32
        let sRow = int(hr and 31'i32)
        let dstOff = sRow * 256 + swzCol
        if qIsFp16 != 0'i32:
          let qSrc = int64(if okQ != 0'i32: gTok else: 0'i32) * int64(qDim) + int64(gHead) * 256'i64 + int64(ldCol)
          var tmpQ {.noinit.}: WmmaX16Dev
          wmmaLoad16BOutDev(addr tmpQ, addr qArr16[qSrc], okQ)
          if hr < 32'i32:
            wmmaStore16BToLdsDev(addr sK[dstOff], addr tmpQ)
          else:
            wmmaStore16BToLdsDev(addr sV[dstOff], addr tmpQ)
        else:
          var loQ = 0'u64; var hiQ = 0'u64
          if okQ != 0'i32:
            let qSrc = int64(gTok) * int64(qDim) + int64(gHead) * 256'i64 + int64(ldCol)
            var f0, f1, f2, f3, f4, f5, f6, f7: cfloat
            hippoLoadF32x4Aligned(addr qArr[qSrc], f0, f1, f2, f3)
            hippoLoadF32x4Aligned(addr qArr[qSrc + 4'i64], f4, f5, f6, f7)
            loQ = wmmaPackHalf4Dev(f0, f1, f2, f3)
            hiQ = wmmaPackHalf4Dev(f4, f5, f6, f7)
          if hr < 32'i32:
            cast[ptr uint64](addr sK[dstOff])[] = loQ
            cast[ptr uint64](addr sK[dstOff + 4])[] = hiQ
          else:
            cast[ptr uint64](addr sV[dstOff])[] = loQ
            cast[ptr uint64](addr sV[dstOff + 4])[] = hiQ
        itQ = itQ + 1'i32
      hippoSyncthreads()

      let qSmemBase = if warpH < 2: addr sK[0] else: addr sV[0]
      let qSmemRow = (warpH and 1) * 16
      var q0 {.noinit.}: HippoWmmaTileFrag; var q1 {.noinit.}: HippoWmmaTileFrag
      var q2 {.noinit.}: HippoWmmaTileFrag; var q3 {.noinit.}: HippoWmmaTileFrag
      var q4 {.noinit.}: HippoWmmaTileFrag; var q5 {.noinit.}: HippoWmmaTileFrag
      var q6 {.noinit.}: HippoWmmaTileFrag; var q7 {.noinit.}: HippoWmmaTileFrag
      wmmaLoadTile16Swz256(q0, qSmemBase, qSmemRow, dOffI + 0)
      wmmaLoadTile16Swz256(q1, qSmemBase, qSmemRow, dOffI + 16)
      wmmaLoadTile16Swz256(q2, qSmemBase, qSmemRow, dOffI + 32)
      wmmaLoadTile16Swz256(q3, qSmemBase, qSmemRow, dOffI + 48)
      wmmaLoadTile16Swz256(q4, qSmemBase, qSmemRow, dOffI + 64)
      wmmaLoadTile16Swz256(q5, qSmemBase, qSmemRow, dOffI + 80)
      wmmaLoadTile16Swz256(q6, qSmemBase, qSmemRow, dOffI + 96)
      wmmaLoadTile16Swz256(q7, qSmemBase, qSmemRow, dOffI + 112)
      hippoSyncthreads()

      var o0 = hippoWmmaZeroF32(); var o1 = hippoWmmaZeroF32()
      var o2 = hippoWmmaZeroF32(); var o3 = hippoWmmaZeroF32()
      var o4 = hippoWmmaZeroF32(); var o5 = hippoWmmaZeroF32()
      var o6 = hippoWmmaZeroF32(); var o7 = hippoWmmaZeroF32()
      var rowMax0 = -1e30'f32; var rowMax1 = -1e30'f32
      var rowSum0 = 0.0'f32;   var rowSum1 = 0.0'f32

      let myS0Base = (warpH * 2 + warpD) * 512 + lane
      let otherS0Base = (warpH * 2 + (1 - warpD)) * 512 + lane
      var kBase = 0'i32
      while kBase <= maxKeyInBlock:
        template ldKRow(ri: static int) =
          block:
            let lr = ldRow0 + cint(ri)
            let kp = kBase + lr
            let ok = if kp <= maxKeyInBlock: 1'i32 else: 0'i32
            let dstOff = int(lr) * 256 + swzCol
            when kvQ8:
              if ok != 0'i32:
                let src = int64(kp) * int64(kvDim) + int64(kvHeadOff) + int64(ldCol)
                cast[ptr uint64](addr sK[dstOff])[] = kvLoadHalf4Q8(kCache, kvScaleOffBytes, src)
                cast[ptr uint64](addr sK[dstOff + 4])[] = kvLoadHalf4Q8(kCache, kvScaleOffBytes, src + 4'i64)
              else:
                cast[ptr uint64](addr sK[dstOff])[] = 0'u64; cast[ptr uint64](addr sK[dstOff + 4])[] = 0'u64
            else:
              let src = int64(if ok != 0'i32: kp else: 0'i32) * int64(kvDim) + int64(kvHeadOff) + int64(ldCol)
              var tmpK {.noinit.}: WmmaX16Dev
              wmmaLoad16BOutDev(addr tmpK, addr kArr[src], ok)
              wmmaStore16BToLdsDev(addr sK[dstOff], addr tmpK)
        ldKRow(0); ldKRow(8); ldKRow(16); ldKRow(24)
        hippoSyncthreads()

        # PipeV: issue V 128-bit loads before QK^T so V DRAM/L2 latency overlaps Tensor Core HMMA.
        when kvQ8:
          var v0a, v0b, v1a, v1b, v2a, v2b, v3a, v3b: uint64
          template prefVQ8(ri: static int, aV, bV: var uint64) =
            let kp = kBase + ldRow0 + cint(ri)
            if kp <= maxKeyInBlock:
              let src = int64(kp) * int64(kvDim) + int64(kvHeadOff) + int64(ldCol)
              aV = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src)
              bV = kvLoadHalf4Q8(vCache, kvScaleOffBytes, src + 4'i64)
            else:
              aV = 0'u64; bV = 0'u64
          prefVQ8(0, v0a, v0b); prefVQ8(8, v1a, v1b); prefVQ8(16, v2a, v2b); prefVQ8(24, v3a, v3b)
        else:
          var v0 {.noinit.}: WmmaX16Dev; var v1 {.noinit.}: WmmaX16Dev
          var v2 {.noinit.}: WmmaX16Dev; var v3 {.noinit.}: WmmaX16Dev
          template prefV16(ri: static int, dstV: var WmmaX16Dev) =
            let kp = kBase + ldRow0 + cint(ri)
            let ok = if kp <= maxKeyInBlock: 1'i32 else: 0'i32
            let src = int64(if ok != 0'i32: kp else: 0'i32) * int64(kvDim) + int64(kvHeadOff) + int64(ldCol)
            wmmaLoad16BOutDev(addr dstV, addr vArr[src], ok)
          prefV16(0, v0); prefV16(8, v1); prefV16(16, v2); prefV16(24, v3)

        var sPart0 = hippoWmmaZeroF32()
        var sPart1 = hippoWmmaZeroF32()
        template qkStep(dSub: static int, qf: HippoWmmaTileFrag) =
          block:
            var fK0 {.noinit.}: HippoWmmaTileFrag
            var fK1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz256(fK0, addr sK[0], 0, dOffI + dSub)
            wmmaLoadTile16Swz256(fK1, addr sK[0], 16, dOffI + dSub)
            sPart0 = wmmaMmaNative(qf, fK0, sPart0)
            sPart1 = wmmaMmaNative(qf, fK1, sPart1)
        qkStep(0, q0);  qkStep(16, q1); qkStep(32, q2); qkStep(48, q3)
        qkStep(64, q4); qkStep(80, q5); qkStep(96, q6); qkStep(112, q7)

        faUnroll8(ii):
          sS[myS0Base + ii * 32] = hippoWmmaGetF32(sPart0, ii)
          sS[myS0Base + 256 + ii * 32] = hippoWmmaGetF32(sPart1, ii)
        when kvQ8:
          template stVQ8(ri: static int, aV, bV: uint64) =
            let dstOff = int(ldRow0 + cint(ri)) * 256 + swzCol
            cast[ptr uint64](addr sV[dstOff])[] = aV
            cast[ptr uint64](addr sV[dstOff + 4])[] = bV
          stVQ8(0, v0a, v0b); stVQ8(8, v1a, v1b); stVQ8(16, v2a, v2b); stVQ8(24, v3a, v3b)
        else:
          wmmaStore16BToLdsDev(addr sV[int(ldRow0 + 0'i32) * 256 + swzCol], addr v0)
          wmmaStore16BToLdsDev(addr sV[int(ldRow0 + 8'i32) * 256 + swzCol], addr v1)
          wmmaStore16BToLdsDev(addr sV[int(ldRow0 + 16'i32) * 256 + swzCol], addr v2)
          wmmaStore16BToLdsDev(addr sV[int(ldRow0 + 24'i32) * 256 + swzCol], addr v3)
        hippoSyncthreads()

        let needMask = (kBase + 31'i32) > warpMinQPos
        let k0 = kBase + t2;      let k1 = k0 + 1'i32
        let k2 = k0 + 8'i32;      let k3 = k0 + 9'i32
        let k4 = k0 + 16'i32;     let k5 = k0 + 17'i32
        let k6 = k0 + 24'i32;     let k7 = k0 + 25'i32
        template maskSc(v0, v1: cfloat, kIdx, qPosV: cint, qVal: bool): cfloat =
          if (needMask and kIdx > qPosV) or (not qVal): -1e30'f32 else: (v0 + v1) * scaleLog2
        let a0 = maskSc(hippoWmmaGetF32(sPart0, 0), sS[otherS0Base + 0 * 32], k0, qPos0, qValid0)
        let a1 = maskSc(hippoWmmaGetF32(sPart0, 1), sS[otherS0Base + 1 * 32], k1, qPos0, qValid0)
        let a2 = maskSc(hippoWmmaGetF32(sPart0, 4), sS[otherS0Base + 4 * 32], k2, qPos0, qValid0)
        let a3 = maskSc(hippoWmmaGetF32(sPart0, 5), sS[otherS0Base + 5 * 32], k3, qPos0, qValid0)
        let a4 = maskSc(hippoWmmaGetF32(sPart1, 0), sS[otherS0Base + 256 + 0 * 32], k4, qPos0, qValid0)
        let a5 = maskSc(hippoWmmaGetF32(sPart1, 1), sS[otherS0Base + 256 + 1 * 32], k5, qPos0, qValid0)
        let a6 = maskSc(hippoWmmaGetF32(sPart1, 4), sS[otherS0Base + 256 + 4 * 32], k6, qPos0, qValid0)
        let a7 = maskSc(hippoWmmaGetF32(sPart1, 5), sS[otherS0Base + 256 + 5 * 32], k7, qPos0, qValid0)
        let b0 = maskSc(hippoWmmaGetF32(sPart0, 2), sS[otherS0Base + 2 * 32], k0, qPos1, qValid1)
        let b1 = maskSc(hippoWmmaGetF32(sPart0, 3), sS[otherS0Base + 3 * 32], k1, qPos1, qValid1)
        let b2 = maskSc(hippoWmmaGetF32(sPart0, 6), sS[otherS0Base + 6 * 32], k2, qPos1, qValid1)
        let b3 = maskSc(hippoWmmaGetF32(sPart0, 7), sS[otherS0Base + 7 * 32], k3, qPos1, qValid1)
        let b4 = maskSc(hippoWmmaGetF32(sPart1, 2), sS[otherS0Base + 256 + 2 * 32], k4, qPos1, qValid1)
        let b5 = maskSc(hippoWmmaGetF32(sPart1, 3), sS[otherS0Base + 256 + 3 * 32], k5, qPos1, qValid1)
        let b6 = maskSc(hippoWmmaGetF32(sPart1, 6), sS[otherS0Base + 256 + 6 * 32], k6, qPos1, qValid1)
        let b7 = maskSc(hippoWmmaGetF32(sPart1, 7), sS[otherS0Base + 256 + 7 * 32], k7, qPos1, qValid1)

        var m0 = hippoFmaxf(hippoFmaxf(hippoFmaxf(a0, a1), hippoFmaxf(a2, a3)),
                            hippoFmaxf(hippoFmaxf(a4, a5), hippoFmaxf(a6, a7)))
        m0 = hippoFmaxf(m0, hippoShflXor(m0, 1))
        m0 = hippoFmaxf(m0, hippoShflXor(m0, 2))
        let newMax0 = hippoFmaxf(rowMax0, m0)
        let safeMax0 = if newMax0 > -1e29'f32: newMax0 else: 0.0'f32
        let oldScale0 = if rowSum0 > 0.0'f32 and newMax0 > rowMax0: faFastExp2f(rowMax0 - newMax0) else: 1.0'f32
        rowSum0 = rowSum0 * oldScale0
        rowMax0 = newMax0

        var m1 = hippoFmaxf(hippoFmaxf(hippoFmaxf(b0, b1), hippoFmaxf(b2, b3)),
                            hippoFmaxf(hippoFmaxf(b4, b5), hippoFmaxf(b6, b7)))
        m1 = hippoFmaxf(m1, hippoShflXor(m1, 1))
        m1 = hippoFmaxf(m1, hippoShflXor(m1, 2))
        let newMax1 = hippoFmaxf(rowMax1, m1)
        let safeMax1 = if newMax1 > -1e29'f32: newMax1 else: 0.0'f32
        let oldScale1 = if rowSum1 > 0.0'f32 and newMax1 > rowMax1: faFastExp2f(rowMax1 - newMax1) else: 1.0'f32
        rowSum1 = rowSum1 * oldScale1
        rowMax1 = newMax1

        if wmmaWarpAnyDev(if oldScale0 != 1.0'f32 or oldScale1 != 1.0'f32: 1'i32 else: 0'i32) != 0'i32:
          wmmaRescaleNativeRowPair(o0, oldScale0, oldScale1); wmmaRescaleNativeRowPair(o1, oldScale0, oldScale1)
          wmmaRescaleNativeRowPair(o2, oldScale0, oldScale1); wmmaRescaleNativeRowPair(o3, oldScale0, oldScale1)
          wmmaRescaleNativeRowPair(o4, oldScale0, oldScale1); wmmaRescaleNativeRowPair(o5, oldScale0, oldScale1)
          wmmaRescaleNativeRowPair(o6, oldScale0, oldScale1); wmmaRescaleNativeRowPair(o7, oldScale0, oldScale1)

        let p00 = faFastExp2f(a0 - safeMax0); let p01 = faFastExp2f(a1 - safeMax0)
        let p02 = faFastExp2f(a2 - safeMax0); let p03 = faFastExp2f(a3 - safeMax0)
        let p10 = faFastExp2f(b0 - safeMax1); let p11 = faFastExp2f(b1 - safeMax1)
        let p12 = faFastExp2f(b2 - safeMax1); let p13 = faFastExp2f(b3 - safeMax1)
        var s0 = (p00 + p01) + (p02 + p03)
        var s1 = (p10 + p11) + (p12 + p13)
        block:
          let fragP0 = cCudaPackFrag4FromNativeAcc(p00, p01, p10, p11, p02, p03, p12, p13)
          template pvStep0(dSub: static int, acc: var HippoWmmaFloat8) =
            var fV0 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16TransSwz256(fV0, addr sV[0], 0, dOffI + dSub)
            acc = wmmaMmaNative(fragP0, fV0, acc)
          pvStep0(0, o0);  pvStep0(16, o1); pvStep0(32, o2); pvStep0(48, o3)
          pvStep0(64, o4); pvStep0(80, o5); pvStep0(96, o6); pvStep0(112, o7)

        let p04 = faFastExp2f(a4 - safeMax0); let p05 = faFastExp2f(a5 - safeMax0)
        let p06 = faFastExp2f(a6 - safeMax0); let p07 = faFastExp2f(a7 - safeMax0)
        let p14 = faFastExp2f(b4 - safeMax1); let p15 = faFastExp2f(b5 - safeMax1)
        let p16 = faFastExp2f(b6 - safeMax1); let p17 = faFastExp2f(b7 - safeMax1)
        s0 = s0 + ((p04 + p05) + (p06 + p07))
        s0 = s0 + hippoShflXor(s0, 1); s0 = s0 + hippoShflXor(s0, 2)
        rowSum0 = rowSum0 + s0
        s1 = s1 + ((p14 + p15) + (p16 + p17))
        s1 = s1 + hippoShflXor(s1, 1); s1 = s1 + hippoShflXor(s1, 2)
        rowSum1 = rowSum1 + s1
        block:
          let fragP1 = cCudaPackFrag4FromNativeAcc(p04, p05, p14, p15, p06, p07, p16, p17)
          template pvStep1(dSub: static int, acc: var HippoWmmaFloat8) =
            var fV1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16TransSwz256(fV1, addr sV[0], 16, dOffI + dSub)
            acc = wmmaMmaNative(fragP1, fV1, acc)
          pvStep1(0, o0);  pvStep1(16, o1); pvStep1(32, o2); pvStep1(48, o3)
          pvStep1(64, o4); pvStep1(80, o5); pvStep1(96, o6); pvStep1(112, o7)

        hippoSyncthreads()
        kBase = kBase + 32'i32

      let invSum0 = if rowSum0 > 0.0'f32: 1.0'f32 / rowSum0 else: 0.0'f32
      let invSum1 = if rowSum1 > 0.0'f32: 1.0'f32 / rowSum1 else: 0.0'f32
      let outArr = cast[ptr UncheckedArray[cfloat]](dst)
      let outArr16 = cast[ptr UncheckedArray[uint16]](dst)
      let gateArr = cast[ptr UncheckedArray[cfloat]](gateData)
      let gateArr16 = cast[ptr UncheckedArray[uint16]](gateData)
      let hasGate = gateData != nil
      let outBase0 = int64(qTok0) * int64(qDim) + int64(h) * 256'i64
      let outBase1 = int64(qTok1) * int64(qDim) + int64(h) * 256'i64

      template emitPair(baseOff: int64, dOffE: int64, x0, x1, invS: cfloat) =
        block:
          var v0 = x0 * invS
          var v1 = x1 * invS
          let off = baseOff + dOffE
          if hasGate:
            var g0, g1: cfloat
            if gateIsFp16 != 0'i32:
              wmmaUnpackHalf2F32Dev(cast[ptr uint32](addr gateArr16[off])[], addr g0, addr g1)
            else:
              g0 = gateArr[off]; g1 = gateArr[off + 1'i64]
            v0 = v0 * wmmaFastSigmoidDev(g0)
            v1 = v1 * wmmaFastSigmoidDev(g1)
          if outIsFp16 != 0'i32:
            cast[ptr uint32](addr outArr16[off])[] = wmmaPackHalf2Dev(v0, v1)
          else:
            let p64 = uint64(cast[uint32](v0)) or (uint64(cast[uint32](v1)) shl 32'u64)
            cast[ptr uint64](addr outArr[off])[] = p64

      template storeTileNat(dSub: static int, acc: HippoWmmaFloat8) =
        let dLo = int64(dOffI + dSub) + int64(t2)
        let dHi = dLo + 8'i64
        if qValid0:
          emitPair(outBase0, dLo, hippoWmmaGetF32(acc, 0), hippoWmmaGetF32(acc, 1), invSum0)
          emitPair(outBase0, dHi, hippoWmmaGetF32(acc, 4), hippoWmmaGetF32(acc, 5), invSum0)
        if qValid1:
          emitPair(outBase1, dLo, hippoWmmaGetF32(acc, 2), hippoWmmaGetF32(acc, 3), invSum1)
          emitPair(outBase1, dHi, hippoWmmaGetF32(acc, 6), hippoWmmaGetF32(acc, 7), invSum1)

      storeTileNat(0, o0);  storeTileNat(16, o1); storeTileNat(32, o2); storeTileNat(48, o3)
      storeTileNat(64, o4); storeTileNat(80, o5); storeTileNat(96, o6); storeTileNat(112, o7)

  {.push stackTrace: off, checks: off.}
  proc attentionFlashWmmaGqa4Bc32Kernel(dst, qData, gateData: ptr cfloat, kCache, vCache: ptr uint16,
                                        nHead, nHeadKv, startPos, seqLen: cint,
                                        scaleLog2: cfloat, qIsFp16, gateIsFp16, outIsFp16: cint)
      {.exportc, codegenDecl: "__global__ __launch_bounds__(256, 1) $# $#$#".} =
    ## Opt #100/#195: GQA-4 Bc=32 FlashAttention-2 (CUDA: 256T native 0-shuffle Swz256 ldmatrix.trans 0-spill; HIP: 256T PipeV).
    when HippoRuntime == "CUDA":
      attnFlashWmmaGqa4Bc32CudaBody(false, 0'i64)
    else:
      attnFlashWmmaGqa4Bc32Body(false, 0'i64)

  proc attentionFlashWmmaGqa4Bc32Q8Kernel(dst, qData, gateData: ptr cfloat, kCache, vCache: ptr uint8,
                                          nHead, nHeadKv, startPos, seqLen: cint,
                                          kvScaleOffBytes: int64,
                                          scaleLog2: cfloat, qIsFp16, gateIsFp16, outIsFp16: cint)
      {.exportc, codegenDecl: "__global__ __launch_bounds__(256, 1) $# $#$#".} =
    ## Opt #100/#195: GQA-4 Bc=32 FlashAttention-2 over split-layout Q8_0 KV cache.
    when HippoRuntime == "CUDA":
      attnFlashWmmaGqa4Bc32CudaBody(true, kvScaleOffBytes)
    else:
      attnFlashWmmaGqa4Bc32Body(true, kvScaleOffBytes)
  {.pop.}

  template attnFlashWmma64D128Body(kvQ8: static bool, kvScaleOffBytes: int64) {.dirty.} =
    var sK {.hippoShared16.}: array[FaWmmaBc * FaWmmaKvStride128, uint16]
    var sV {.hippoShared16.}: array[FaWmmaBc * FaWmmaKvStride128, uint16]

    let h = cint(blockIdx.x)
    let qBlock = cint(blockIdx.y) * 64'i32
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let lane16 = cint(lane and 15)
    let laneHi = cint(lane shr 4)

    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim

    let qTok = qBlock + cint(warpId * 16) + lane16
    let qValid = qTok < seqLen
    let qPos = startPos + qTok
    let blockEndTok = if qBlock + 63'i32 < seqLen: qBlock + 63'i32 else: seqLen - 1'i32
    let maxKeyInBlock = startPos + blockEndTok
    let warpMinQPos = startPos + qBlock + cint(warpId * 16)
    let warpMaxQPos = warpMinQPos + 15'i32
    let dTiles = (headDim + 15'i32) div 16'i32

    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    when not kvQ8:
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let qBase = qTok * qDim + h * headDim
    var q0 {.noinit.}: HippoWmmaHalf16; var q1 {.noinit.}: HippoWmmaHalf16
    var q2 {.noinit.}: HippoWmmaHalf16; var q3 {.noinit.}: HippoWmmaHalf16
    var q4 {.noinit.}: HippoWmmaHalf16; var q5 {.noinit.}: HippoWmmaHalf16
    var q6 {.noinit.}: HippoWmmaHalf16; var q7 {.noinit.}: HippoWmmaHalf16
    faLoadFragQ(q0, qArr, qBase, 0'i32, headDim, qValid and dTiles > 0'i32)
    faLoadFragQ(q1, qArr, qBase, 16'i32, headDim, qValid and dTiles > 1'i32)
    faLoadFragQ(q2, qArr, qBase, 32'i32, headDim, qValid and dTiles > 2'i32)
    faLoadFragQ(q3, qArr, qBase, 48'i32, headDim, qValid and dTiles > 3'i32)
    faLoadFragQ(q4, qArr, qBase, 64'i32, headDim, qValid and dTiles > 4'i32)
    faLoadFragQ(q5, qArr, qBase, 80'i32, headDim, qValid and dTiles > 5'i32)
    faLoadFragQ(q6, qArr, qBase, 96'i32, headDim, qValid and dTiles > 6'i32)
    faLoadFragQ(q7, qArr, qBase, 112'i32, headDim, qValid and dTiles > 7'i32)

    var o0 = hippoWmmaZeroF32(); var o1 = hippoWmmaZeroF32()
    var o2 = hippoWmmaZeroF32(); var o3 = hippoWmmaZeroF32()
    var o4 = hippoWmmaZeroF32(); var o5 = hippoWmmaZeroF32()
    var o6 = hippoWmmaZeroF32(); var o7 = hippoWmmaZeroF32()
    var rowMax = -1e30'f32
    var rowSum = 0.0'f32

    let loadRow0 = cint(tid shr 3)
    let loadColBase = cint((tid and 7) * 4)
    let kRowOff = int(lane16) * FaWmmaKvStride128
    let dColBase = int(lane16)

    var kBase = 0'i32
    while kBase <= maxKeyInBlock:
      when kvQ8:
        faLoadKvTileQ8(sK, sV, kCache, vCache, kvScaleOffBytes, kBase, maxKeyInBlock, kvDim, kvHeadOff, headDim,
                       loadRow0, loadColBase, 32, FaWmmaKvStride128)
      else:
        faLoadKvTile(sK, sV, kArr, vArr, kBase, maxKeyInBlock, kvDim, kvHeadOff, headDim,
                     loadRow0, loadColBase, 32, FaWmmaKvStride128)
      hippoSyncthreads()

      if kBase <= warpMaxQPos:
        var sPart = hippoWmmaZeroF32()
        if dTiles > 0'i32: faQkWmmaStep(sPart, sK, kRowOff, 0, q0)
        if dTiles > 1'i32: faQkWmmaStep(sPart, sK, kRowOff, 16, q1)
        if dTiles > 2'i32: faQkWmmaStep(sPart, sK, kRowOff, 32, q2)
        if dTiles > 3'i32: faQkWmmaStep(sPart, sK, kRowOff, 48, q3)
        if dTiles > 4'i32: faQkWmmaStep(sPart, sK, kRowOff, 64, q4)
        if dTiles > 5'i32: faQkWmmaStep(sPart, sK, kRowOff, 80, q5)
        if dTiles > 6'i32: faQkWmmaStep(sPart, sK, kRowOff, 96, q6)
        if dTiles > 7'i32: faQkWmmaStep(sPart, sK, kRowOff, 112, q7)

        var sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7: cfloat
        let needMask = (kBase + 15'i32) > warpMinQPos
        template calcSc(dstSc: var cfloat, ii: static int) =
          let kIdx = kBase + laneHi + cint(ii * 2)
          var sc = hippoWmmaGetF32(sPart, ii) * scale
          if (needMask and kIdx > qPos) or (not qValid):
            sc = -1e30'f32
          dstSc = sc
        calcSc(sc0, 0); calcSc(sc1, 1); calcSc(sc2, 2); calcSc(sc3, 3)
        calcSc(sc4, 4); calcSc(sc5, 5); calcSc(sc6, 6); calcSc(sc7, 7)

        let localMax = hippoFmaxf(
          hippoFmaxf(hippoFmaxf(sc0, sc1), hippoFmaxf(sc2, sc3)),
          hippoFmaxf(hippoFmaxf(sc4, sc5), hippoFmaxf(sc6, sc7)))
        let blockMax = hippoFmaxf(localMax, hippoShflXor(localMax, 16))
        let newMax = hippoFmaxf(rowMax, blockMax)
        let oldScale = if rowSum > 0.0'f32 and newMax > rowMax: hippoExpf(rowMax - newMax) else: 1.0'f32

        let p0 = if sc0 > -1e29'f32: hippoExpf(sc0 - newMax) else: 0.0'f32
        let p1 = if sc1 > -1e29'f32: hippoExpf(sc1 - newMax) else: 0.0'f32
        let p2 = if sc2 > -1e29'f32: hippoExpf(sc2 - newMax) else: 0.0'f32
        let p3 = if sc3 > -1e29'f32: hippoExpf(sc3 - newMax) else: 0.0'f32
        let p4 = if sc4 > -1e29'f32: hippoExpf(sc4 - newMax) else: 0.0'f32
        let p5 = if sc5 > -1e29'f32: hippoExpf(sc5 - newMax) else: 0.0'f32
        let p6 = if sc6 > -1e29'f32: hippoExpf(sc6 - newMax) else: 0.0'f32
        let p7 = if sc7 > -1e29'f32: hippoExpf(sc7 - newMax) else: 0.0'f32
        let localSum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
        let blockSum = localSum + hippoShflXor(localSum, 16)

        if oldScale != 1.0'f32:
          if dTiles > 0'i32: faRescaleAcc(o0, oldScale)
          if dTiles > 1'i32: faRescaleAcc(o1, oldScale)
          if dTiles > 2'i32: faRescaleAcc(o2, oldScale)
          if dTiles > 3'i32: faRescaleAcc(o3, oldScale)
          if dTiles > 4'i32: faRescaleAcc(o4, oldScale)
          if dTiles > 5'i32: faRescaleAcc(o5, oldScale)
          if dTiles > 6'i32: faRescaleAcc(o6, oldScale)
          if dTiles > 7'i32: faRescaleAcc(o7, oldScale)
        rowSum = rowSum * oldScale + blockSum
        rowMax = newMax

        var fragP {.noinit.}: HippoWmmaHalf16
        faPackFragP(fragP, laneHi, p0, p1, p2, p3, p4, p5, p6, p7)
        if dTiles > 0'i32: faPvWmmaStep(o0, sV, FaWmmaKvStride128, dColBase + 0, fragP)
        if dTiles > 1'i32: faPvWmmaStep(o1, sV, FaWmmaKvStride128, dColBase + 16, fragP)
        if dTiles > 2'i32: faPvWmmaStep(o2, sV, FaWmmaKvStride128, dColBase + 32, fragP)
        if dTiles > 3'i32: faPvWmmaStep(o3, sV, FaWmmaKvStride128, dColBase + 48, fragP)
        if dTiles > 4'i32: faPvWmmaStep(o4, sV, FaWmmaKvStride128, dColBase + 64, fragP)
        if dTiles > 5'i32: faPvWmmaStep(o5, sV, FaWmmaKvStride128, dColBase + 80, fragP)
        if dTiles > 6'i32: faPvWmmaStep(o6, sV, FaWmmaKvStride128, dColBase + 96, fragP)
        if dTiles > 7'i32: faPvWmmaStep(o7, sV, FaWmmaKvStride128, dColBase + 112, fragP)

      hippoSyncthreads()
      kBase = kBase + FaWmmaBc.cint

    if qValid:
      let invSum = if rowSum > 0.0'f32: 1.0'f32 / rowSum else: 0.0'f32
      let outBase = qTok * qDim + h * headDim
      let gateArr = cast[ptr UncheckedArray[cfloat]](gateData)
      let hasGate = gateData != nil
      if dTiles > 0'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, 0'i32 + laneHi, headDim, o0, invSum)
      if dTiles > 1'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, 16'i32 + laneHi, headDim, o1, invSum)
      if dTiles > 2'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, 32'i32 + laneHi, headDim, o2, invSum)
      if dTiles > 3'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, 48'i32 + laneHi, headDim, o3, invSum)
      if dTiles > 4'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, 64'i32 + laneHi, headDim, o4, invSum)
      if dTiles > 5'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, 80'i32 + laneHi, headDim, o5, invSum)
      if dTiles > 6'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, 96'i32 + laneHi, headDim, o6, invSum)
      if dTiles > 7'i32: faStoreAcc(outArr, gateArr, hasGate, outBase, 112'i32 + laneHi, headDim, o7, invSum)

  proc attentionFlashWmma64D128Kernel(dst, qData, gateData: ptr cfloat, kCache, vCache: ptr uint16,
                                      nHead, nHeadKv, headDim, startPos, seqLen: cint,
                                      scale: cfloat) {.hippoGlobal.} =
    ## RDNA3/3.5 WMMA FlashAttention-2 causal prefill for headDim <= 128 (Br=64, 4 warps = 4Q x 1D, zero sS barrier).
    attnFlashWmma64D128Body(false, 0'i64)

  proc attentionFlashWmma64D128Q8Kernel(dst, qData, gateData: ptr cfloat, kCache, vCache: ptr uint8,
                                        nHead, nHeadKv, headDim, startPos, seqLen: cint,
                                        kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## RDNA3/3.5 WMMA FlashAttention-2 causal prefill over Q8_0 KV cache for headDim <= 128.
    attnFlashWmma64D128Body(true, kvScaleOffBytes)

proc gpuAttentionDevPos*(dst, q, kCache, vCache, posBuf: pointer,
                         nHead, nHeadKv, headDim, seqLen: int,
                         stream: HippoStream,
                         partAcc: pointer = nil, partMax: pointer = nil, partSum: pointer = nil,
                         gate: pointer = nil,
                         kvScaleOffBytes = 0) =
  ## Run causal GQA attention over FP16 or Q8_0 KV cache reading startPos from device posBuf (optional fused gate).
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache; var pPtr = posBuf
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var sc = cfloat(1.0 / math.sqrt(float(headDim)))
  let isQ8 = kvScaleOffBytes > 0
  var scOff = int64(kvScaleOffBytes)
  when HippoWarpSize >= 32:
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and seqLen <= AttnSplitMaxSeq:
        var pa = partAcc; var pm = partMax; var ps = partSum; var gp = gate
        when declared(hippoLoadU64):
          if headDim == 256 and nHeadKv > 0 and nHead == nHeadKv * 8:
            var nsp = (if seqLen >= 9: 4'i32 elif seqLen >= 5: 8'i32 else: 16'i32)
            if isQ8:
              hippoLaunchKernel(attentionCausalPosGqa8LdsSplitQ8Kernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, nsp, scOff, sc))
            else:
              hippoLaunchKernel(attentionCausalPosGqa8LdsSplitKernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, nsp, sc))
            hippoLaunchKernel(attentionSplitCombineKernel,
                              gridDim = newDim3(nHead.uint32, seqLen.uint32),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
            return
        var nsp = (if seqLen == 1: 8'i32 else: 4'i32)
        if isQ8:
          hippoLaunchKernel(attentionCausalPosSplitQ8Kernel,
                            gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, nsp, scOff, sc))
        else:
          hippoLaunchKernel(attentionCausalPosSplitKernel,
                            gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, nsp, sc))
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
        return
      if isQ8:
        hippoLaunchKernel(attentionCausalPos8WarpQ8Kernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, scOff, sc))
      else:
        hippoLaunchKernel(attentionCausalPos8WarpKernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, sc))
      if gate != nil:
        gpuAttnGate(dst, gate, nHead * headDim * seqLen, stream)
      return
  let grid = newDim3(nHead.uint32, seqLen.uint32)
  if isQ8:
    hippoLaunchKernel(attentionCausalPosQ8Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, scOff, sc))
  else:
    hippoLaunchKernel(attentionCausalPosKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, sc))
  if gate != nil:
    gpuAttnGate(dst, gate, nHead * headDim * seqLen, stream)

proc canAttentionDirectFp16Out*(nHead, nHeadKv, headDim, startPos, seqLen: int): bool =
  ## Return true when gpuAttention dispatches the GQA-4 Bc32 FlashWmma kernel supporting direct FP16 output.
  when HippoWarpSize >= 32 and HasWmma16:
    gpuSupportsWmma16() and
      headDim == 256 and nHeadKv > 0 and (nHead and 3) == 0 and
      (nHead div nHeadKv) >= 4 and ((nHead div nHeadKv) and 3) == 0 and
      ((seqLen >= 64 and (startPos + seqLen) >= 128) or
       (gpuSupportsSmallWmma16() and seqLen >= 32 and (startPos + seqLen) >= 256))
  else:
    discard nHead; discard nHeadKv; discard headDim; discard startPos; discard seqLen
    false

proc gpuAttention*(dst, q, kCache, vCache: pointer,
                   nHead, nHeadKv, headDim, startPos, seqLen: int,
                   stream: HippoStream,
                   partAcc: pointer = nil, partMax: pointer = nil, partSum: pointer = nil,
                   gate: pointer = nil, outIsFp16 = false,
                   qIsFp16 = false, gateIsFp16 = false,
                   kvScaleOffBytes = 0) =
  ## Run causal online-softmax GQA attention over FP16 or Q8_0 KV cache (optional fused gate and FP16 Q/gate/output).
  when not (HippoWarpSize >= 32 and HasWmma16):
    discard outIsFp16; discard qIsFp16; discard gateIsFp16
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var sp = startPos.cint
  var sc = cfloat(1.0 / math.sqrt(float(headDim)))
  let isQ8 = kvScaleOffBytes > 0
  var scOff = int64(kvScaleOffBytes)
  when HippoWarpSize >= 32:
    when HasWmma16:
      if gpuSupportsWmma16() and headDim >= 16 and headDim <= AttnFlashMaxHeadDim and (headDim and 15) == 0 and
         ((seqLen >= 64 and (startPos + seqLen) >= 128) or
          (gpuSupportsSmallWmma16() and seqLen >= 32 and (startPos + seqLen) >= 256)):
        var sl = seqLen.cint
        var gp = gate
        if headDim <= 128:
          if isQ8:
            hippoLaunchKernel(attentionFlashWmma64D128Q8Kernel,
                              gridDim = newDim3(nHead.uint32, ((seqLen + 63) div 64).uint32),
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, nh, nhk, hd, sp, sl, scOff, sc))
          else:
            hippoLaunchKernel(attentionFlashWmma64D128Kernel,
                              gridDim = newDim3(nHead.uint32, ((seqLen + 63) div 64).uint32),
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, nh, nhk, hd, sp, sl, sc))
        elif headDim == 256 and nHeadKv > 0 and (nHead and 3) == 0 and
             (nHead div nHeadKv) >= 4 and ((nHead div nHeadKv) and 3) == 0:
          var scLog2 = cfloat(float(sc) * float(FaWmmaLog2E))
          var f16Q = if qIsFp16: 1'i32 else: 0'i32
          var f16G = if gateIsFp16: 1'i32 else: 0'i32
          var f16Out = if outIsFp16: 1'i32 else: 0'i32
          let gqaBlkDim = newDim3(256'u32)
          if isQ8:
            hippoLaunchKernel(attentionFlashWmmaGqa4Bc32Q8Kernel,
                              gridDim = newDim3(((seqLen + 15) div 16).uint32, (nHead div 4).uint32),
                              blockDim = gqaBlkDim, stream = stream,
                              args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, nh, nhk, sp, sl, scOff, scLog2, f16Q, f16G, f16Out))
          else:
            hippoLaunchKernel(attentionFlashWmmaGqa4Bc32Kernel,
                              gridDim = newDim3(((seqLen + 15) div 16).uint32, (nHead div 4).uint32),
                              blockDim = gqaBlkDim, stream = stream,
                              args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, nh, nhk, sp, sl, scLog2, f16Q, f16G, f16Out))
        elif seqLen >= 256:
          if isQ8:
            hippoLaunchKernel(attentionFlashWmma64Q8Kernel,
                              gridDim = newDim3(nHead.uint32, ((seqLen + 63) div 64).uint32),
                              blockDim = newDim3(256'u32), stream = stream,
                              args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, nh, nhk, hd, sp, sl, scOff, sc))
          else:
            hippoLaunchKernel(attentionFlashWmma64Kernel,
                              gridDim = newDim3(nHead.uint32, ((seqLen + 63) div 64).uint32),
                              blockDim = newDim3(256'u32), stream = stream,
                              args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, nh, nhk, hd, sp, sl, sc))
        else:
          if isQ8:
            hippoLaunchKernel(attentionFlashWmma32Q8Kernel,
                              gridDim = newDim3(nHead.uint32, ((seqLen + 31) div 32).uint32),
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, nh, nhk, hd, sp, sl, scOff, sc))
          else:
            hippoLaunchKernel(attentionFlashWmma32Kernel,
                              gridDim = newDim3(nHead.uint32, ((seqLen + 31) div 32).uint32),
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, nh, nhk, hd, sp, sl, sc))
        return
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and
         seqLen <= AttnSplitMaxSeq and (startPos + seqLen) >= 64:
        var pa = partAcc; var pm = partMax; var ps = partSum; var gp = gate
        when declared(hippoLoadU64):
          if headDim == 256 and nHeadKv > 0 and nHead == nHeadKv * 8:
            let nKeys = startPos + seqLen
            var nsp = (if nKeys <= 256: 8'i32 elif seqLen == 1 and nKeys >= 1024: 32'i32 else: 16'i32)
            if isQ8:
              hippoLaunchKernel(attentionCausalGqa8LdsSplitQ8Kernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, nsp, scOff, sc))
            else:
              hippoLaunchKernel(attentionCausalGqa8LdsSplitKernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, nsp, sc))
            hippoLaunchKernel(attentionSplitCombineKernel,
                              gridDim = newDim3(nHead.uint32, seqLen.uint32),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
            return
        var nsp = (if seqLen == 1: 8'i32 else: 4'i32)
        if isQ8:
          hippoLaunchKernel(attentionCausalSplitQ8Kernel,
                            gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, nsp, scOff, sc))
        else:
          hippoLaunchKernel(attentionCausalSplitKernel,
                            gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, nsp, sc))
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
        return
      if isQ8:
        hippoLaunchKernel(attentionCausal8WarpQ8Kernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, scOff, sc))
      else:
        hippoLaunchKernel(attentionCausal8WarpKernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, sc))
      if gate != nil:
        gpuAttnGate(dst, gate, nHead * headDim * seqLen, stream)
      return
  let grid = newDim3(nHead.uint32, seqLen.uint32)
  if isQ8:
    hippoLaunchKernel(attentionCausalQ8Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, scOff, sc))
  else:
    hippoLaunchKernel(attentionCausalKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, sc))
  if gate != nil:
    gpuAttnGate(dst, gate, nHead * headDim * seqLen, stream)

# ---------------------------------------------------------------------------
# Multi-slot batched decode kernels (independent per-slot pos and KV slices)
# Each batch item t in [0..<batchSize] reads posArr[t] and slotArr[t].
# ---------------------------------------------------------------------------

proc prepQGateRmsRopeBatchedKernel(qOut, gateOut, srcIn, normW: ptr cfloat, posArr: ptr cint,
                                   nHeads, headDim, ropeDim, hasQGate: cint,
                                   eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Batched fused optional DeinterleaveQGate + optional Q RMSNorm + RoPE using per-item posArr[t].
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let outBase = (t * nHeads + h) * headDim
  let src = cast[ptr UncheckedArray[cfloat]](srcIn)
  var qVal = 0.0'f32
  if d < headDim:
    if hasQGate != 0'i32:
      let inBase = (t * nHeads + h) * (2'i32 * headDim)
      qVal = src[inBase + d]
      cast[ptr UncheckedArray[cfloat]](gateOut)[outBase + d] = src[inBase + headDim + d]
    else:
      qVal = src[outBase + d]
  let rotated = headRmsNormAndRopeBody(qVal, normW, tid, d, headDim, ropeDim,
                                       cfloat(pos), eps, freqBase, neoxFlag,
                                       sSq, sHead)
  if d < headDim:
    cast[ptr UncheckedArray[cfloat]](qOut)[outBase + d] = rotated

proc prepKvRmsRopeStoreBatchedKernel(kCache, vCache: ptr uint16, kSrc, vSrc, kNormW: ptr cfloat,
                                     posArr, slotArr: ptr cint,
                                     nHeadKv, headDim, ropeDim, maxContextLen: cint,
                                     eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Batched fused K RMSNorm + RoPE + FP16 KV store into each item's (slotArr[t], posArr[t]).
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let kvDim = nHeadKv * headDim
  let srcBase = (t * nHeadKv + h) * headDim
  let kVal = if d < headDim: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
  let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                    cfloat(pos), eps, freqBase, neoxFlag,
                                    sSq, sHead)
  if d < headDim:
    let dstOff = (int64(slot) * int64(maxContextLen) + int64(pos)) * int64(kvDim) + int64(h * headDim + d)
    cast[ptr UncheckedArray[uint16]](kCache)[dstOff] = hippoFloatToHalf(kRot)
    cast[ptr UncheckedArray[uint16]](vCache)[dstOff] =
      hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d])

proc attentionBatchedFallbackKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                    posArr, slotArr: ptr cint,
                                    nHead, nHeadKv, headDim, maxContextLen: cint,
                                    scale: cfloat) {.hippoGlobal.} =
  ## Batched multi-slot GQA attention fallback for SIMPLE CPU or headDim > 256.
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let kvSlotOff = int64(slot) * int64(maxContextLen) * int64(kvDim)
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let kArr = cast[ptr UncheckedArray[uint16]](addr cast[ptr UncheckedArray[uint16]](kCache)[kvSlotOff])
  let vArr = cast[ptr UncheckedArray[uint16]](addr cast[ptr UncheckedArray[uint16]](vCache)[kvSlotOff])
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)

  let d0 = cint(tid)
  let d1 = d0 + GpuBlockSize.cint
  let d2 = d1 + GpuBlockSize.cint
  let d3 = d2 + GpuBlockSize.cint
  let q0 = if d0 < headDim: qArr[qBase + d0] else: 0.0'f32
  let q1 = if d1 < headDim: qArr[qBase + d1] else: 0.0'f32
  let q2 = if d2 < headDim: qArr[qBase + d2] else: 0.0'f32
  let q3 = if d3 < headDim: qArr[qBase + d3] else: 0.0'f32

  var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32
  var maxScore = -1e30'f32
  var sumExp = 0.0'f32
  var kp = 0'i32
  while kp <= maxKeyPos:
    attnStepFp16(kp, kp, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                 q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                 maxScore, sumExp, acc0, acc1, acc2, acc3)
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

when HippoWarpSize >= 32:
  proc attentionBatched8WarpKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                   posArr, slotArr: ptr cint,
                                   nHead, nHeadKv, headDim, maxContextLen: cint,
                                   scale: cfloat) {.hippoGlobal.} =
    ## Batched zero-inner-barrier 8-warp Flash-Decoding GQA attention across independent slots.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let kvSlotOff = int64(slot) * int64(maxContextLen) * int64(kvDim)
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](addr cast[ptr UncheckedArray[uint16]](kCache)[kvSlotOff])
    let vArr = cast[ptr UncheckedArray[uint16]](addr cast[ptr UncheckedArray[uint16]](vCache)[kvSlotOff])
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32
    var wSum = 0.0'f32

    var kp = cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + GpuWarpsPerBlock.cint

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    if cint(tid) < headDim:
      outArr[qBase + cint(tid)] = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32

  proc attentionBatchedSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                   kCache, vCache: ptr uint16,
                                   posArr, slotArr: ptr cint,
                                   nHead, nHeadKv, headDim, maxContextLen, nSplits: cint,
                                   scale: cfloat) {.hippoGlobal.} =
    ## Batched Split-K 8-warp Flash-Decoding phase 1 across independent sequence slots.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let s = cint(blockIdx.z)
    let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let kvSlotOff = int64(slot) * int64(maxContextLen) * int64(kvDim)
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](addr cast[ptr UncheckedArray[uint16]](kCache)[kvSlotOff])
    let vArr = cast[ptr UncheckedArray[uint16]](addr cast[ptr UncheckedArray[uint16]](vCache)[kvSlotOff])
    let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
    let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
    let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32
    var wSum = 0.0'f32

    let step = nSplits * GpuWarpsPerBlock.cint
    var kp = s * GpuWarpsPerBlock.cint + cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + step

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    let pSlot = (t * nHead + h) * nSplits + s
    if cint(tid) < headDim:
      if tid == 0:
        pMax[pSlot] = gMax
        pSum[pSlot] = totalSum
      pAcc[pSlot * headDim + cint(tid)] = totalAcc

proc prepKvRmsRopeStoreBatchedQ8Kernel(kCache, vCache: ptr uint8, kSrc, vSrc, kNormW: ptr cfloat,
                                       posArr, slotArr: ptr cint,
                                       nHeadKv, headDim, ropeDim: cint,
                                       kvSlotBytes, kvScaleOffBytes: int64,
                                       eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Batched fused K RMSNorm + RoPE + split-layout Q8_0 KV store into each item's (slotArr[t], posArr[t]).
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let kvDim = nHeadKv * headDim
  let srcBase = (t * nHeadKv + h) * headDim
  let active = d < headDim
  let kVal = if active: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
  let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                    cfloat(pos), eps, freqBase, neoxFlag,
                                    sSq, sHead)
  let vVal = if active: cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d] else: 0.0'f32
  let slotByteOff = int64(slot) * kvSlotBytes
  let kSlot = cast[pointer](cast[uint](kCache) + uint(slotByteOff))
  let vSlot = cast[pointer](cast[uint](vCache) + uint(slotByteOff))
  let dstOff = int64(pos) * int64(kvDim) + int64(h * headDim + d)
  kvQuantStoreGroupQ8(kSlot, kvScaleOffBytes, dstOff, kRot, tid, active, sHead)
  kvQuantStoreGroupQ8(vSlot, kvScaleOffBytes, dstOff, vVal, tid, active, sHead)

proc attentionBatchedFallbackQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                      posArr, slotArr: ptr cint,
                                      nHead, nHeadKv, headDim: cint,
                                      kvSlotBytes, kvScaleOffBytes: int64,
                                      scale: cfloat) {.hippoGlobal.} =
  ## Batched multi-slot GQA attention fallback over Q8_0 KV cache for SIMPLE CPU or headDim > 256.
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let slotByteOff = int64(slot) * kvSlotBytes
  let kSlot = cast[pointer](cast[uint](kCache) + uint(slotByteOff))
  let vSlot = cast[pointer](cast[uint](vCache) + uint(slotByteOff))
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)

  let d0 = cint(tid)
  let d1 = d0 + GpuBlockSize.cint
  let d2 = d1 + GpuBlockSize.cint
  let d3 = d2 + GpuBlockSize.cint
  let q0 = if d0 < headDim: qArr[qBase + d0] else: 0.0'f32
  let q1 = if d1 < headDim: qArr[qBase + d1] else: 0.0'f32
  let q2 = if d2 < headDim: qArr[qBase + d2] else: 0.0'f32
  let q3 = if d3 < headDim: qArr[qBase + d3] else: 0.0'f32

  var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32
  var maxScore = -1e30'f32; var sumExp = 0.0'f32
  var kp = 0'i32
  while kp <= maxKeyPos:
    attnStepQ8(kp, kp, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
               q0, q1, q2, q3, kSlot, vSlot, kvScaleOffBytes, sBuf, scale,
               maxScore, sumExp, acc0, acc1, acc2, acc3)
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

when HippoWarpSize >= 32:
  proc attentionBatched8WarpQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                     posArr, slotArr: ptr cint,
                                     nHead, nHeadKv, headDim: cint,
                                     kvSlotBytes, kvScaleOffBytes: int64,
                                     scale: cfloat) {.hippoGlobal.} =
    ## Batched zero-inner-barrier 8-warp Flash-Decoding GQA attention over Q8_0 KV cache.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let slotByteOff = int64(slot) * kvSlotBytes
    let kSlot = cast[pointer](cast[uint](kCache) + uint(slotByteOff))
    let vSlot = cast[pointer](cast[uint](vCache) + uint(slotByteOff))
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32; var wSum = 0.0'f32
    var kp = cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                     q0, q1, q2, q3, q4, q5, q6, q7, kSlot, vSlot, kvScaleOffBytes, scale,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + GpuWarpsPerBlock.cint

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    if cint(tid) < headDim:
      outArr[qBase + cint(tid)] = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32

  proc attentionBatchedSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                     kCache, vCache: ptr uint8,
                                     posArr, slotArr: ptr cint,
                                     nHead, nHeadKv, headDim, nSplits: cint,
                                     kvSlotBytes, kvScaleOffBytes: int64,
                                     scale: cfloat) {.hippoGlobal.} =
    ## Batched Split-K 8-warp Flash-Decoding phase 1 over Q8_0 KV cache.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let s = cint(blockIdx.z)
    let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kvGroup = nHead div nHeadKv
    let kvHead = h div kvGroup
    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qDim = nHead * headDim
    let qBase = t * qDim + h * headDim
    let slotByteOff = int64(slot) * kvSlotBytes
    let kSlot = cast[pointer](cast[uint](kCache) + uint(slotByteOff))
    let vSlot = cast[pointer](cast[uint](vCache) + uint(slotByteOff))
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let pAcc = cast[ptr UncheckedArray[cfloat]](partAcc)
    let pMax = cast[ptr UncheckedArray[cfloat]](partMax)
    let pSum = cast[ptr UncheckedArray[cfloat]](partSum)

    let b0 = cint(lane * 4)
    let b1 = cint(128 + lane * 4)
    let has0 = b0 < headDim
    let has1 = b1 < headDim
    let q0 = if has0: qArr[qBase + b0] else: 0.0'f32
    let q1 = if has0: qArr[qBase + b0 + 1'i32] else: 0.0'f32
    let q2 = if has0: qArr[qBase + b0 + 2'i32] else: 0.0'f32
    let q3 = if has0: qArr[qBase + b0 + 3'i32] else: 0.0'f32
    let q4 = if has1: qArr[qBase + b1] else: 0.0'f32
    let q5 = if has1: qArr[qBase + b1 + 1'i32] else: 0.0'f32
    let q6 = if has1: qArr[qBase + b1 + 2'i32] else: 0.0'f32
    let q7 = if has1: qArr[qBase + b1 + 3'i32] else: 0.0'f32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var wMax = -1e30'f32; var wSum = 0.0'f32
    let step = nSplits * GpuWarpsPerBlock.cint
    var kp = s * GpuWarpsPerBlock.cint + cint(warpId)
    while kp <= maxKeyPos:
      attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                     q0, q1, q2, q3, q4, q5, q6, q7, kSlot, vSlot, kvScaleOffBytes, scale,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
      kp = kp + step

    var gMax, totalSum, totalAcc: cfloat
    attnWarpMergeLds(warpId, lane, tid, headDim, b0, b1, has0, has1,
                     wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                     sMax, sSum, sAcc, gMax, totalSum, totalAcc)
    let pSlot = (t * nHead + h) * nSplits + s
    if cint(tid) < headDim:
      if tid == 0:
        pMax[pSlot] = gMax
        pSum[pSlot] = totalSum
      pAcc[pSlot * headDim + cint(tid)] = totalAcc

proc gpuPrepQGateRmsRopeBatched*(qOut, gateOut, srcIn, normW, posBuf: pointer,
                                 nHeads, headDim, ropeDim, batchSize: int,
                                 hasQGate: bool, eps, freqBase: float32, neox: bool,
                                 stream: HippoStream) =
  ## Batched fused optional DeinterleaveQGate + optional Q RMSNorm + RoPE using per-item posBuf[t].
  let grid = newDim3(nHeads.uint32, batchSize.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qp = qOut; var gp = gateOut; var sp = srcIn; var nw = normW; var pb = posBuf
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var hqg = (if hasQGate: 1'i32 else: 0'i32)
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(prepQGateRmsRopeBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(qp, gp, sp, nw, pb, nh, hd, rd, hqg, e, fb, nf))

proc gpuPrepKvRmsRopeStoreBatched*(kCache, vCache, kSrc, vSrc, kNormW, posBuf, slotBuf: pointer,
                                   nHeadKv, headDim, ropeDim, maxContextLen, batchSize: int,
                                   eps, freqBase: float32, neox: bool,
                                   stream: HippoStream,
                                   kvSlotBytes = 0, kvScaleOffBytes = 0) =
  ## Batched fused K RMSNorm + RoPE + FP16 or Q8_0 KV cache store across independent slots.
  let grid = newDim3(nHeadKv.uint32, batchSize.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var nw = kNormW
  var pb = posBuf; var sb = slotBuf
  var nhk = nHeadKv.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  if kvScaleOffBytes > 0:
    var slB = int64(kvSlotBytes); var scOff = int64(kvScaleOffBytes)
    hippoLaunchKernel(prepKvRmsRopeStoreBatchedQ8Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, nw, pb, sb, nhk, hd, rd, slB, scOff, e, fb, nf))
  else:
    var mcl = maxContextLen.cint
    hippoLaunchKernel(prepKvRmsRopeStoreBatchedKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(kc, vc, ks, vs, nw, pb, sb, nhk, hd, rd, mcl, e, fb, nf))

proc gpuAttentionBatched*(dst, q, kCache, vCache, posBuf, slotBuf: pointer,
                          nHead, nHeadKv, headDim, maxContextLen, batchSize: int,
                          stream: HippoStream,
                          partAcc: pointer = nil, partMax: pointer = nil, partSum: pointer = nil,
                          gate: pointer = nil,
                          kvSlotBytes = 0, kvScaleOffBytes = 0,
                          outIsFp16 = false): bool {.discardable.} =
  ## Batched multi-slot GQA decode attention over FP16 or Q8_0 KV caches with per-item posBuf[t] and slotBuf[t].
  ## Returns true when output was written directly in FP16 format.
  result = false
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache
  var pPtr = posBuf; var sPtr = slotBuf
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint; var mcl = maxContextLen.cint
  var sc = cfloat(1.0 / math.sqrt(float(headDim)))
  let isQ8 = kvScaleOffBytes > 0
  var slB = int64(kvSlotBytes); var scOff = int64(kvScaleOffBytes)
  when HippoWarpSize >= 32:
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and batchSize <= AttnSplitMaxSeq:
        var pa = partAcc; var pm = partMax; var ps = partSum; var gp = gate
        when declared(hippoLoadU64):
          if headDim == 256 and nHeadKv > 0 and nHead == nHeadKv * 8:
            var nsp = (if batchSize >= 9: 4'i32 elif batchSize >= 5: 8'i32 else: 16'i32)
            if isQ8:
              hippoLaunchKernel(attentionBatchedGqa8LdsSplitQ8Kernel,
                                gridDim = newDim3(nHeadKv.uint32, batchSize.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, nsp, slB, scOff, sc))
            else:
              hippoLaunchKernel(attentionBatchedGqa8LdsSplitKernel,
                                gridDim = newDim3(nHeadKv.uint32, batchSize.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, mcl, nsp, sc))
            if outIsFp16:
              hippoLaunchKernel(attentionSplitCombineFp16Kernel,
                                gridDim = newDim3(nHead.uint32, batchSize.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
              return true
            hippoLaunchKernel(attentionSplitCombineKernel,
                              gridDim = newDim3(nHead.uint32, batchSize.uint32),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
            return false
        var nsp = (if batchSize == 1: 8'i32 else: 4'i32)
        if isQ8:
          hippoLaunchKernel(attentionBatchedSplitQ8Kernel,
                            gridDim = newDim3(nHead.uint32, batchSize.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, nsp, slB, scOff, sc))
        else:
          hippoLaunchKernel(attentionBatchedSplitKernel,
                            gridDim = newDim3(nHead.uint32, batchSize.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, mcl, nsp, sc))
        if outIsFp16:
          hippoLaunchKernel(attentionSplitCombineFp16Kernel,
                            gridDim = newDim3(nHead.uint32, batchSize.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
          return true
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = newDim3(nHead.uint32, batchSize.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
        return false
      if isQ8:
        hippoLaunchKernel(attentionBatched8WarpQ8Kernel,
                          gridDim = newDim3(nHead.uint32, batchSize.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, slB, scOff, sc))
      else:
        hippoLaunchKernel(attentionBatched8WarpKernel,
                          gridDim = newDim3(nHead.uint32, batchSize.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, mcl, sc))
      if gate != nil:
        gpuAttnGate(dst, gate, nHead * headDim * batchSize, stream)
      return false
  else:
    discard outIsFp16
  if isQ8:
    hippoLaunchKernel(attentionBatchedFallbackQ8Kernel,
                      gridDim = newDim3(nHead.uint32, batchSize.uint32),
                      blockDim = blk, stream = stream,
                      args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, slB, scOff, sc))
  else:
    hippoLaunchKernel(attentionBatchedFallbackKernel,
                      gridDim = newDim3(nHead.uint32, batchSize.uint32),
                      blockDim = blk, stream = stream,
                      args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, mcl, sc))
  if gate != nil:
    gpuAttnGate(dst, gate, nHead * headDim * batchSize, stream)
