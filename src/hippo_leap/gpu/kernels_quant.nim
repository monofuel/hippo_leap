## Pure-Hippo quantized and floating-point linear (GEMV / batched GEMM) kernels.
## Supports Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, Q5_1, Q2_K, Q3_K, IQ4_NL, F16, BF16, F32.
## Uses token-major layout: x is [seqLen, nCols], dst is [seqLen, nRows].
## Compiles cleanly on both HIP GPU (wave32 multi-warp) and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_quant requires Nim's C++ backend. Build with `nim cpp`.".}

import hippo except hippoLoadU32, hippoLoadU64, hippoLoadF32x4
import
  ../model,
  ./[types, kernels_norm]

const
  RowsPerBlock* = GpuWarpsPerBlock # 8 output rows per 256-thread block (1 warp/row on wave32)
  PrefillTileT* = 4                # scalar-VGPR tile (4 tokens/weight load, zero scratch spill)
  PrefillTileT8* = 8               # scalar-VGPR tile (8 tokens/weight load for B=5..15)

template loadX4*(xArr: untyped, idx: cint,
                 x0, x1, x2, x3: var cfloat) =
  ## Load 4 consecutive float32 values using 128-bit vector load when available in hippo.
  when declared(hippoLoadF32x4):
    hippoLoadF32x4(addr xArr[idx], x0, x1, x2, x3)
  else:
    x0 = xArr[idx]
    x1 = xArr[idx + 1'i32]
    x2 = xArr[idx + 2'i32]
    x3 = xArr[idx + 3'i32]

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
# On wave32 GPUs: 4 sub-groups x 8 lanes = 128-byte coalesced uint32 loads of
# qs[0..127], decoding only 1 scale pair per lane and factoring d1/m1/d2/m2
# across 4 elements. Falls back to warpDotLoop on SIMPLE CPU runtime.
# ---------------------------------------------------------------------------

template q4kRowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                   rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  when HippoWarpSize >= 32:
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let nPairs = nBlocks and (not 1'i32)
    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let bs = rowBase + int64(curBlk) * 144'i64
      let xb = curBlk * 256'i32 + xOff2
      when declared(hippoLoadU64Aligned):
        let hdr0 = hippoLoadU64Aligned(addr w[bs]); let hdr1 = hippoLoadU64Aligned(addr w[bs + 8'i64])
        let q64 = hippoLoadU64Aligned(addr w[bs + 16'i64 + int64(qOff2)])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      elif declared(hippoLoadU64):
        let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
        let q64 = hippoLoadU64(addr w[bs + 16'i64 + int64(qOff2)])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      else:
        let ddm = hippoLoadU32(addr w[bs])
        let sw0 = hippoLoadU32(addr w[bs + 4'i64])
        let sw1 = hippoLoadU32(addr w[bs + 8'i64])
        let sw2 = hippoLoadU32(addr w[bs + 12'i64])
        let qa = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff2)])
        let qb = hippoLoadU32(addr w[bs + 20'i64 + int64(qOff2)])
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      when declared(hippoLoadF32x4Aligned):
        hippoLoadF32x4Aligned(addr xRow[xb], x0, x1, x2, x3)
        hippoLoadF32x4Aligned(addr xRow[xb + 4'i32], x4, x5, x6, x7)
      else:
        loadX4(xRow, xb, x0, x1, x2, x3)
        loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
      let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
      let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
      when declared(hippoLoadF32x4Aligned):
        hippoLoadF32x4Aligned(addr xRow[xb + 32'i32], x0, x1, x2, x3)
        hippoLoadF32x4Aligned(addr xRow[xb + 36'i32], x4, x5, x6, x7)
      else:
        loadX4(xRow, xb + 32'i32, x0, x1, x2, x3)
        loadX4(xRow, xb + 36'i32, x4, x5, x6, x7)
      let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
      let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x0,
                hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x1,
                hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x2,
                hippoFmaf(cfloat(qa shr 28'u32), x3,
                hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x4,
                hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x5,
                hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x6, cfloat(qb shr 28'u32) * x7)))))))
      acc = hippoFmaf(dAll * cfloat(sc0), sLo,
            hippoFmaf(-(dMin * cfloat(mn0)), xLo,
            hippoFmaf(dAll * cfloat(sc1), sHi,
            hippoFmaf(-(dMin * cfloat(mn1)), xHi, acc))))
      blkIdx = blkIdx + 2'i32
    if blkIdx < nBlocks:
      let sub = lane shr 3'i32
      let subLane = lane and 7'i32
      let qOff = sub * 32'i32 + subLane * 4'i32
      let xOff = sub * 64'i32 + subLane * 4'i32
      let bs = rowBase + int64(blkIdx) * 144'i64
      let xb = blkIdx * 256'i32 + xOff
      let ddm = hippoLoadU32(addr w[bs])
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub, hippoLoadU32(addr w[bs + 4'i64]),
                             hippoLoadU32(addr w[bs + 8'i64]),
                             hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
      let q4 = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff)])
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 32'i32, x4, x5, x6, x7)
      let sLo = hippoFmaf(cfloat(q4 and 0x0F'u32), x0,
                hippoFmaf(cfloat((q4 shr 8'u32) and 0x0F'u32), x1,
                hippoFmaf(cfloat((q4 shr 16'u32) and 0x0F'u32), x2, cfloat((q4 shr 24'u32) and 0x0F'u32) * x3)))
      let sHi = hippoFmaf(cfloat((q4 shr 4'u32) and 0x0F'u32), x4,
                hippoFmaf(cfloat((q4 shr 12'u32) and 0x0F'u32), x5,
                hippoFmaf(cfloat((q4 shr 20'u32) and 0x0F'u32), x6, cfloat(q4 shr 28'u32) * x7)))
      let xLo = (x0 + x1) + (x2 + x3)
      let xHi = (x4 + x5) + (x6 + x7)
      acc = hippoFmaf(dAll * cfloat(sc0), sLo,
            hippoFmaf(-(dMin * cfloat(mn0)), xLo,
            hippoFmaf(dAll * cfloat(sc1), sHi,
            hippoFmaf(-(dMin * cfloat(mn1)), xHi, acc))))
  else:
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

template q4kDualRowDot*(wA, wB: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                        rowBaseA, rowBaseB: int64, nBlocks: cint,
                        lane, laneStride: cint, accA, accB: var cfloat) =
  ## Compute two Q4_K row dot products sharing a single read of xRow[0..nCols-1] (2 super-blocks/iter).
  when HippoWarpSize >= 32:
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let nPairs = nBlocks and (not 1'i32)
    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let blkOff = int64(curBlk) * 144'i64
      let xb = curBlk * 256'i32 + xOff2
      when declared(hippoLoadU64Aligned):
        let bsA = rowBaseA + blkOff
        let bsB = rowBaseB + blkOff
        let ah0 = hippoLoadU64Aligned(addr wA[bsA]); let ah1 = hippoLoadU64Aligned(addr wA[bsA + 8'i64])
        let aq64 = hippoLoadU64Aligned(addr wA[bsA + 16'i64 + int64(qOff2)])
        let bh0 = hippoLoadU64Aligned(addr wB[bsB]); let bh1 = hippoLoadU64Aligned(addr wB[bsB + 8'i64])
        let bq64 = hippoLoadU64Aligned(addr wB[bsB + 16'i64 + int64(qOff2)])
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      var x8, x9, x10, x11, x12, x13, x14, x15: cfloat
      hippoLoadF32x4Aligned(addr xRow[xb], x0, x1, x2, x3)
      hippoLoadF32x4Aligned(addr xRow[xb + 4'i32], x4, x5, x6, x7)
      hippoLoadF32x4Aligned(addr xRow[xb + 32'i32], x8, x9, x10, x11)
      hippoLoadF32x4Aligned(addr xRow[xb + 36'i32], x12, x13, x14, x15)
      let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
      let xHi = ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15))

      template finishQ4Row2(ddm, sw0, sw1, sw2, qa, qb: uint32, accOut: var cfloat) =
        block:
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                    hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                    hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                    hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                    hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                    hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                    hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
          let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x8,
                    hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x9,
                    hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x10,
                    hippoFmaf(cfloat(qa shr 28'u32), x11,
                    hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x12,
                    hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x13,
                    hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x14, cfloat(qb shr 28'u32) * x15)))))))
          accOut = hippoFmaf(dAll * cfloat(sc0), sLo,
                   hippoFmaf(-(dMin * cfloat(mn0)), xLo,
                   hippoFmaf(dAll * cfloat(sc1), sHi,
                   hippoFmaf(-(dMin * cfloat(mn1)), xHi, accOut))))

      when declared(hippoLoadU64):
        finishQ4Row2(uint32(ah0 and 0xFFFFFFFF'u64), uint32(ah0 shr 32'u64),
                     uint32(ah1 and 0xFFFFFFFF'u64), uint32(ah1 shr 32'u64),
                     uint32(aq64 and 0xFFFFFFFF'u64), uint32(aq64 shr 32'u64), accA)
        finishQ4Row2(uint32(bh0 and 0xFFFFFFFF'u64), uint32(bh0 shr 32'u64),
                     uint32(bh1 and 0xFFFFFFFF'u64), uint32(bh1 shr 32'u64),
                     uint32(bq64 and 0xFFFFFFFF'u64), uint32(bq64 shr 32'u64), accB)
      else:
        template doQ4Row2Fallback(wPtr: ptr UncheckedArray[uint8], rb: int64, accOut: var cfloat) =
          let bs = rb + blkOff
          finishQ4Row2(hippoLoadU32(addr wPtr[bs]),
                       hippoLoadU32(addr wPtr[bs + 4'i64]),
                       hippoLoadU32(addr wPtr[bs + 8'i64]),
                       hippoLoadU32(addr wPtr[bs + 12'i64]),
                       hippoLoadU32(addr wPtr[bs + 16'i64 + int64(qOff2)]),
                       hippoLoadU32(addr wPtr[bs + 20'i64 + int64(qOff2)]), accOut)
        doQ4Row2Fallback(wA, rowBaseA, accA)
        doQ4Row2Fallback(wB, rowBaseB, accB)
      blkIdx = blkIdx + 2'i32
    if blkIdx < nBlocks:
      let sub = lane shr 3'i32
      let subLane = lane and 7'i32
      let qOff = sub * 32'i32 + subLane * 4'i32
      let xOff = sub * 64'i32 + subLane * 4'i32
      let blkOff = int64(blkIdx) * 144'i64
      let xb = blkIdx * 256'i32 + xOff
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 32'i32, x4, x5, x6, x7)
      let xLo = (x0 + x1) + (x2 + x3)
      let xHi = (x4 + x5) + (x6 + x7)
      template doQ4Tail(wPtr: ptr UncheckedArray[uint8], rb: int64, accOut: var cfloat) =
        block:
          let bs = rb + blkOff
          let ddm = hippoLoadU32(addr wPtr[bs])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub, hippoLoadU32(addr wPtr[bs + 4'i64]),
                                 hippoLoadU32(addr wPtr[bs + 8'i64]),
                                 hippoLoadU32(addr wPtr[bs + 12'i64]), sc0, mn0, sc1, mn1)
          let q4 = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(qOff)])
          let sLo = hippoFmaf(cfloat(q4 and 0x0F'u32), x0,
                    hippoFmaf(cfloat((q4 shr 8'u32) and 0x0F'u32), x1,
                    hippoFmaf(cfloat((q4 shr 16'u32) and 0x0F'u32), x2, cfloat((q4 shr 24'u32) and 0x0F'u32) * x3)))
          let sHi = hippoFmaf(cfloat((q4 shr 4'u32) and 0x0F'u32), x4,
                    hippoFmaf(cfloat((q4 shr 12'u32) and 0x0F'u32), x5,
                    hippoFmaf(cfloat((q4 shr 20'u32) and 0x0F'u32), x6, cfloat(q4 shr 28'u32) * x7)))
          accOut = hippoFmaf(dAll * cfloat(sc0), sLo,
                   hippoFmaf(-(dMin * cfloat(mn0)), xLo,
                   hippoFmaf(dAll * cfloat(sc1), sHi,
                   hippoFmaf(-(dMin * cfloat(mn1)), xHi, accOut))))
      doQ4Tail(wA, rowBaseA, accA)
      doQ4Tail(wB, rowBaseB, accB)
  else:
    accA = q4kRowDot(wA, xRow, rowBaseA, nBlocks, lane, laneStride)
    accB = q4kRowDot(wB, xRow, rowBaseB, nBlocks, lane, laneStride)

# ---------------------------------------------------------------------------
# Q5_K dot product (176 bytes per 256 elements)
# ---------------------------------------------------------------------------

template q5kRowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                   rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  when HippoWarpSize >= 32:
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    let nPairs = nBlocks and (not 1'i32)
    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let bs = rowBase + int64(curBlk) * 176'i64
      let xb = curBlk * 256'i32 + xOff2
      when declared(hippoLoadU64Aligned):
        let hdr0 = hippoLoadU64Aligned(addr w[bs]); let hdr1 = hippoLoadU64Aligned(addr w[bs + 8'i64])
        let qh64 = hippoLoadU64Aligned(addr w[bs + 16'i64 + int64(hOff2)])
        let q64 = hippoLoadU64Aligned(addr w[bs + 48'i64 + int64(qOff2)])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
        let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      elif declared(hippoLoadU64):
        let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
        let qh64 = hippoLoadU64(addr w[bs + 16'i64 + int64(hOff2)])
        let q64 = hippoLoadU64(addr w[bs + 48'i64 + int64(qOff2)])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
        let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      else:
        let ddm = hippoLoadU32(addr w[bs])
        let sw0 = hippoLoadU32(addr w[bs + 4'i64])
        let sw1 = hippoLoadU32(addr w[bs + 8'i64])
        let sw2 = hippoLoadU32(addr w[bs + 12'i64])
        let qha = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff2)])
        let qhb = hippoLoadU32(addr w[bs + 20'i64 + int64(hOff2)])
        let qa = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff2)])
        let qb = hippoLoadU32(addr w[bs + 52'i64 + int64(qOff2)])
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      when declared(hippoLoadF32x4Aligned):
        hippoLoadF32x4Aligned(addr xRow[xb], x0, x1, x2, x3)
        hippoLoadF32x4Aligned(addr xRow[xb + 4'i32], x4, x5, x6, x7)
      else:
        loadX4(xRow, xb, x0, x1, x2, x3)
        loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
      let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
      let sLo = hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), x0,
                hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), x4,
                hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                          cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
      when declared(hippoLoadF32x4Aligned):
        hippoLoadF32x4Aligned(addr xRow[xb + 32'i32], x0, x1, x2, x3)
        hippoLoadF32x4Aligned(addr xRow[xb + 36'i32], x4, x5, x6, x7)
      else:
        loadX4(xRow, xb + 32'i32, x0, x1, x2, x3)
        loadX4(xRow, xb + 36'i32, x4, x5, x6, x7)
      let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
      let sHi = hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), x0,
                hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x1,
                hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x2,
                hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), x3,
                hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), x4,
                hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x5,
                hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x6,
                          cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * x7)))))))
      acc = hippoFmaf(dAll * cfloat(sc0), sLo,
            hippoFmaf(-(dMin * cfloat(mn0)), xLo,
            hippoFmaf(dAll * cfloat(sc1), sHi,
            hippoFmaf(-(dMin * cfloat(mn1)), xHi, acc))))
      blkIdx = blkIdx + 2'i32
    if blkIdx < nBlocks:
      let sub = lane shr 3'i32
      let subLane = lane and 7'i32
      let qOff = sub * 32'i32 + subLane * 4'i32
      let hOff = subLane * 4'i32
      let xOff = sub * 64'i32 + subLane * 4'i32
      let shLo = uint32(sub * 2'i32)
      let shHi = shLo + 1'u32
      let bs = rowBase + int64(blkIdx) * 176'i64
      let xb = blkIdx * 256'i32 + xOff
      let ddm = hippoLoadU32(addr w[bs])
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub, hippoLoadU32(addr w[bs + 4'i64]),
                             hippoLoadU32(addr w[bs + 8'i64]),
                             hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
      let qh4 = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff)])
      let q4 = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff)])
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 32'i32, x4, x5, x6, x7)
      let b0 = q4 and 0xFF'u32; let h0 = qh4 and 0xFF'u32
      let b1 = (q4 shr 8'u32) and 0xFF'u32; let h1 = (qh4 shr 8'u32) and 0xFF'u32
      let b2 = (q4 shr 16'u32) and 0xFF'u32; let h2 = (qh4 shr 16'u32) and 0xFF'u32
      let b3 = q4 shr 24'u32; let h3 = qh4 shr 24'u32
      let sLo = hippoFmaf(cfloat((b0 and 0x0F'u32) or (((h0 shr shLo) and 1'u32) shl 4'u32)), x0,
                hippoFmaf(cfloat((b1 and 0x0F'u32) or (((h1 shr shLo) and 1'u32) shl 4'u32)), x1,
                hippoFmaf(cfloat((b2 and 0x0F'u32) or (((h2 shr shLo) and 1'u32) shl 4'u32)), x2,
                          cfloat((b3 and 0x0F'u32) or (((h3 shr shLo) and 1'u32) shl 4'u32)) * x3)))
      let sHi = hippoFmaf(cfloat((b0 shr 4'u32) or (((h0 shr shHi) and 1'u32) shl 4'u32)), x4,
                hippoFmaf(cfloat((b1 shr 4'u32) or (((h1 shr shHi) and 1'u32) shl 4'u32)), x5,
                hippoFmaf(cfloat((b2 shr 4'u32) or (((h2 shr shHi) and 1'u32) shl 4'u32)), x6,
                          cfloat((b3 shr 4'u32) or (((h3 shr shHi) and 1'u32) shl 4'u32)) * x7)))
      let xLo = (x0 + x1) + (x2 + x3)
      let xHi = (x4 + x5) + (x6 + x7)
      acc = hippoFmaf(dAll * cfloat(sc0), sLo,
            hippoFmaf(-(dMin * cfloat(mn0)), xLo,
            hippoFmaf(dAll * cfloat(sc1), sHi,
            hippoFmaf(-(dMin * cfloat(mn1)), xHi, acc))))
  else:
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

template q5kDualRowDot*(w0, w1: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                        rowBase0, rowBase1: int64, nBlocks: cint, lane, laneStride: cint,
                        acc0, acc1: var cfloat) =
  ## Compute two Q5_K row dot products sharing activation loads (2 super-blocks/iter).
  when HippoWarpSize >= 32:
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    let nPairs = nBlocks and (not 1'i32)
    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let blkOff = int64(curBlk) * 176'i64
      let xb = curBlk * 256'i32 + xOff2
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      var x8, x9, x10, x11, x12, x13, x14, x15: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
      loadX4(xRow, xb + 32'i32, x8, x9, x10, x11)
      loadX4(xRow, xb + 36'i32, x12, x13, x14, x15)
      let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
      let xHi = ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15))
      template doQ5Row2(wPtr: ptr UncheckedArray[uint8], rb: int64, accOut: var cfloat) =
        block:
          let bs = rb + blkOff
          when declared(hippoLoadU64):
            let hdr0 = hippoLoadU64(addr wPtr[bs]); let hdr1 = hippoLoadU64(addr wPtr[bs + 8'i64])
            let qh64 = hippoLoadU64(addr wPtr[bs + 16'i64 + int64(hOff2)])
            let q64 = hippoLoadU64(addr wPtr[bs + 48'i64 + int64(qOff2)])
            let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
            let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
            let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
            let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
          else:
            let ddm = hippoLoadU32(addr wPtr[bs])
            let sw0 = hippoLoadU32(addr wPtr[bs + 4'i64])
            let sw1 = hippoLoadU32(addr wPtr[bs + 8'i64])
            let sw2 = hippoLoadU32(addr wPtr[bs + 12'i64])
            let qha = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(hOff2)])
            let qhb = hippoLoadU32(addr wPtr[bs + 20'i64 + int64(hOff2)])
            let qa = hippoLoadU32(addr wPtr[bs + 48'i64 + int64(qOff2)])
            let qb = hippoLoadU32(addr wPtr[bs + 52'i64 + int64(qOff2)])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let sLo = hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), x0,
                    hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                    hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                    hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                    hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), x4,
                    hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                    hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                              cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
          let sHi = hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), x8,
                    hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x9,
                    hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x10,
                    hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), x11,
                    hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), x12,
                    hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x13,
                    hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x14,
                              cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * x15)))))))
          accOut = hippoFmaf(dAll * cfloat(sc0), sLo,
                   hippoFmaf(-(dMin * cfloat(mn0)), xLo,
                   hippoFmaf(dAll * cfloat(sc1), sHi,
                   hippoFmaf(-(dMin * cfloat(mn1)), xHi, accOut))))
      doQ5Row2(w0, rowBase0, acc0)
      doQ5Row2(w1, rowBase1, acc1)
      blkIdx = blkIdx + 2'i32
    if blkIdx < nBlocks:
      let xTail = cast[ptr UncheckedArray[cfloat]](addr xRow[blkIdx * 256'i32])
      acc0 = acc0 + q5kRowDot(w0, xTail, rowBase0 + int64(blkIdx) * 176'i64, 1'i32, lane, laneStride)
      acc1 = acc1 + q5kRowDot(w1, xTail, rowBase1 + int64(blkIdx) * 176'i64, 1'i32, lane, laneStride)
  else:
    acc0 = acc0 + q5kRowDot(w0, xRow, rowBase0, nBlocks, lane, laneStride)
    acc1 = acc1 + q5kRowDot(w1, xRow, rowBase1, nBlocks, lane, laneStride)

# ---------------------------------------------------------------------------
# Q6_K dot product (210 bytes per 256 elements)
# On wave32 GPUs with even nBlocks: processes 2 super-blocks (512 elements)
# per iteration using 4-byte uint32 loads of ql0, ql1, qh, factoring both
# sub-block scales (sc) and super-block scale (dScale) out of inner FMAs.
# ---------------------------------------------------------------------------

template q6kRowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                   rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  when HippoWarpSize >= 32:
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let nPairs = nBlocks and (not 1'i32)
    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let bs = rowBase + int64(curBlk) * 210'i64
      let xb = curBlk * 256'i32 + half * 128'i32 + lOff
      let ql0w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + lOff)])
      let ql1w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + 32'i32 + lOff)])
      let qhw = hippoLoadU32(addr w[bs + 128'i64 + int64(half * 32'i32 + lOff)])
      let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
      let sc0 = cfloat(cast[int8](w[scBase]))
      let sc1 = cfloat(cast[int8](w[scBase + 2]))
      let sc2 = cfloat(cast[int8](w[scBase + 4]))
      let sc3 = cfloat(cast[int8](w[scBase + 6]))
      let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
      var sum0 = 0.0'f32
      var sum1 = 0.0'f32
      var sum2 = 0.0'f32
      var sum3 = 0.0'f32
      var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 32'i32, x4, x5, x6, x7)
      loadX4(xRow, xb + 64'i32, x8, x9, x10, x11)
      loadX4(xRow, xb + 96'i32, x12, x13, x14, x15)
      template q6ByteAcc(shExpr: uint32, xa, xb2, xc, xd: cfloat) =
        let a0 = (ql0w shr shExpr) and 0xFF'u32
        let a1 = (ql1w shr shExpr) and 0xFF'u32
        let ah = (qhw shr shExpr) and 0xFF'u32
        let q1 = cint((a0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32
        let q2 = cint((a1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32
        let q3 = cint((a0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32
        let q4 = cint((a1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32
        sum0 = hippoFmaf(cfloat(q1), xa, sum0)
        sum1 = hippoFmaf(cfloat(q2), xb2, sum1)
        sum2 = hippoFmaf(cfloat(q3), xc, sum2)
        sum3 = hippoFmaf(cfloat(q4), xd, sum3)
      q6ByteAcc(0'u32, x0, x4, x8, x12)
      q6ByteAcc(8'u32, x1, x5, x9, x13)
      q6ByteAcc(16'u32, x2, x6, x10, x14)
      q6ByteAcc(24'u32, x3, x7, x11, x15)
      let blkDot = hippoFmaf(sc0, sum0, hippoFmaf(sc1, sum1, hippoFmaf(sc2, sum2, sc3 * sum3)))
      acc = hippoFmaf(dScale, blkDot, acc)
      blkIdx = blkIdx + 2'i32
    if blkIdx < nBlocks:
      let bs = rowBase + int64(blkIdx) * 210'i64
      let eb = blkIdx * 256'i32
      let ql = cast[ptr UncheckedArray[uint8]](addr w[bs])
      let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 128])
      let sc = cast[ptr UncheckedArray[int8]](addr w[bs + 192])
      let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
      var blkAcc = 0.0'f32
      for h2 in 0'i32 .. 1'i32:
        let qlBase = h2 * 64'i32
        let qhBase = h2 * 32'i32
        let scBase = h2 * 8'i32
        let xBase = eb + h2 * 128'i32
        let isOff = lane shr 4'i32
        let ql0 = ql[qlBase + lane]
        let ql1 = ql[qlBase + 32'i32 + lane]
        let qhb = qh[qhBase + lane]
        let q1 = cint((ql0 and 0x0F'u8) or (((qhb shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32
        let q2 = cint((ql1 and 0x0F'u8) or (((qhb shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32
        let q3 = cint((ql0 shr 4'u8) or (((qhb shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32
        let q4 = cint((ql1 shr 4'u8) or (((qhb shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32
        blkAcc = hippoFmaf(cfloat(sc[scBase + isOff]) * cfloat(q1), xRow[xBase + lane], blkAcc)
        blkAcc = hippoFmaf(cfloat(sc[scBase + isOff + 2'i32]) * cfloat(q2), xRow[xBase + 32'i32 + lane], blkAcc)
        blkAcc = hippoFmaf(cfloat(sc[scBase + isOff + 4'i32]) * cfloat(q3), xRow[xBase + 64'i32 + lane], blkAcc)
        blkAcc = hippoFmaf(cfloat(sc[scBase + isOff + 6'i32]) * cfloat(q4), xRow[xBase + 96'i32 + lane], blkAcc)
      acc = hippoFmaf(dScale, blkAcc, acc)
  else:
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

template q6kDualRowDot*(wA, wB: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                        rowBaseA, rowBaseB: int64, nBlocks: cint,
                        lane, laneStride: cint, accA, accB: var cfloat) =
  ## Compute two Q6_K row dot products sharing a single read of xRow[0..nCols-1].
  when HippoWarpSize >= 32:
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let nPairs = nBlocks and (not 1'i32)
    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let blkOff = int64(curBlk) * 210'i64
      let xb = curBlk * 256'i32 + half * 128'i32 + lOff
      var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 32'i32, x4, x5, x6, x7)
      loadX4(xRow, xb + 64'i32, x8, x9, x10, x11)
      loadX4(xRow, xb + 96'i32, x12, x13, x14, x15)

      template q6RowStep(wPtr: ptr UncheckedArray[uint8], rb: int64, accOut: var cfloat) =
        block:
          let bs = rb + blkOff
          let ql0w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + lOff)])
          let ql1w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
          let qhw = hippoLoadU32(addr wPtr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
          let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
          let sc0 = cfloat(cast[int8](wPtr[scBase]))
          let sc1 = cfloat(cast[int8](wPtr[scBase + 2]))
          let sc2 = cfloat(cast[int8](wPtr[scBase + 4]))
          let sc3 = cfloat(cast[int8](wPtr[scBase + 6]))
          let dScale = hippoHalfToFloat(uint16(wPtr[bs + 208]) or (uint16(wPtr[bs + 209]) shl 8))
          var sum0 = 0.0'f32
          var sum1 = 0.0'f32
          var sum2 = 0.0'f32
          var sum3 = 0.0'f32
          template q6ByteAcc2(shExpr: uint32, xa, xb2, xc, xd: cfloat) =
            let a0 = (ql0w shr shExpr) and 0xFF'u32
            let a1 = (ql1w shr shExpr) and 0xFF'u32
            let ah = (qhw shr shExpr) and 0xFF'u32
            let q1 = cint((a0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32
            let q2 = cint((a1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32
            let q3 = cint((a0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32
            let q4 = cint((a1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32
            sum0 = hippoFmaf(cfloat(q1), xa, sum0)
            sum1 = hippoFmaf(cfloat(q2), xb2, sum1)
            sum2 = hippoFmaf(cfloat(q3), xc, sum2)
            sum3 = hippoFmaf(cfloat(q4), xd, sum3)
          q6ByteAcc2(0'u32, x0, x4, x8, x12)
          q6ByteAcc2(8'u32, x1, x5, x9, x13)
          q6ByteAcc2(16'u32, x2, x6, x10, x14)
          q6ByteAcc2(24'u32, x3, x7, x11, x15)
          let blkDot = hippoFmaf(sc0, sum0, hippoFmaf(sc1, sum1, hippoFmaf(sc2, sum2, sc3 * sum3)))
          accOut = hippoFmaf(dScale, blkDot, accOut)

      q6RowStep(wA, rowBaseA, accA)
      q6RowStep(wB, rowBaseB, accB)
      blkIdx = blkIdx + 2'i32
    if blkIdx < nBlocks:
      let xTail = cast[ptr UncheckedArray[cfloat]](addr xRow[blkIdx * 256'i32])
      accA = accA + q6kRowDot(wA, xTail, rowBaseA + int64(blkIdx) * 210'i64, 1'i32, lane, laneStride)
      accB = accB + q6kRowDot(wB, xTail, rowBaseB + int64(blkIdx) * 210'i64, 1'i32, lane, laneStride)
  else:
    accA = q6kRowDot(wA, xRow, rowBaseA, nBlocks, lane, laneStride)
    accB = q6kRowDot(wB, xRow, rowBaseB, nBlocks, lane, laneStride)

# ---------------------------------------------------------------------------
# Q8_0 dot product (34 bytes per 32 elements)
# ---------------------------------------------------------------------------

template q8_0RowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                    rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  when HippoWarpSize >= 32:
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let nOcts = nBlocks and (not 7'i32)
    var blkIdx = 0'i32
    while blkIdx < nOcts:
      let curBlk = blkIdx + blkPar
      let bs = rowBase + int64(curBlk) * 34'i64
      let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
      let qa = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
      let qb = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
      let xb = curBlk * 32'i32 + subOff
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
      let dot8 = hippoFmaf(cfloat(cast[int8](qa and 0xFF'u32)), x0,
                 hippoFmaf(cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32)), x1,
                 hippoFmaf(cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32)), x2,
                 hippoFmaf(cfloat(cast[int8](qa shr 24'u32)), x3,
                 hippoFmaf(cfloat(cast[int8](qb and 0xFF'u32)), x4,
                 hippoFmaf(cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32)), x5,
                 hippoFmaf(cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32)), x6,
                           cfloat(cast[int8](qb shr 24'u32)) * x7)))))))
      acc = hippoFmaf(dScale, dot8, acc)
      blkIdx = blkIdx + 8'i32
    while blkIdx < nBlocks:
      let bs = rowBase + int64(blkIdx) * 34'i64
      let eb = blkIdx * 32'i32
      let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
      let q = cast[int8](w[bs + 2'i64 + int64(lane)])
      acc = hippoFmaf(dScale * cfloat(q), xRow[eb + lane], acc)
      blkIdx = blkIdx + 1'i32
  else:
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

proc iq4nlLut*(idx: uint8): cfloat {.hippoDeviceInline.} =
  ## Non-linear 4-bit lookup table for IQ4_NL and IQ4_XS.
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

proc iq4xsScaleFromHdr*(hdr: uint64, ib: cint): cfloat {.hippoDeviceInline.} =
  ## Unpack sub-block scale dl = d * (ls - 32) for sub-block ib (0..7) from 8-byte IQ4_XS header.
  let d = hippoHalfToFloat(uint16(hdr and 0xFFFF'u64))
  let scH = uint32((hdr shr 16'u64) and 0xFFFF'u64)
  let scL = uint32(hdr shr 32'u64)
  let ls = ((scL shr uint32(ib * 4'i32)) and 0x0F'u32) or
           (((scH shr uint32(ib * 2'i32)) and 3'u32) shl 4'u32)
  d * cfloat(cint(ls) - 32'i32)

template iq4xsRowDot*(w: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                      rowBase: int64, nBlocks: cint, lane: cint, laneStride: cint): cfloat =
  var acc = 0.0'f32
  when HippoWarpSize >= 32:
    let iqLut = iq4nlLut(uint8(lane and 15'i32))
    let blkPar = lane shr 4'i32
    let ib2 = (lane shr 1'i32) and 7'i32
    let half8 = lane and 1'i32
    let qOff2 = 8'i64 + int64(ib2 * 16'i32 + half8 * 8'i32)
    let xOff2 = ib2 * 32'i32 + half8 * 8'i32
    let nPairs = nBlocks and (not 1'i32)
    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let bs = rowBase + int64(curBlk) * 136'i64
      let xb = curBlk * 256'i32 + xOff2
      when declared(hippoLoadU64):
        let hdr = hippoLoadU64(addr w[bs])
        let q64 = hippoLoadU64(addr w[bs + qOff2])
        let qa = uint32(q64 and 0xFFFFFFFF'u64)
        let qb = uint32(q64 shr 32'u64)
      else:
        let hdr = uint64(hippoLoadU32(addr w[bs])) or (uint64(hippoLoadU32(addr w[bs + 4'i64])) shl 32'u64)
        let qa = hippoLoadU32(addr w[bs + qOff2])
        let qb = hippoLoadU32(addr w[bs + qOff2 + 4'i64])
      let dl = iq4xsScaleFromHdr(hdr, ib2)
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
      let sLo = hippoFmaf(shfl(iqLut, cint(qa and 0x0F'u32)), x0,
                hippoFmaf(shfl(iqLut, cint((qa shr 8'u32) and 0x0F'u32)), x1,
                hippoFmaf(shfl(iqLut, cint((qa shr 16'u32) and 0x0F'u32)), x2,
                hippoFmaf(shfl(iqLut, cint((qa shr 24'u32) and 0x0F'u32)), x3,
                hippoFmaf(shfl(iqLut, cint(qb and 0x0F'u32)), x4,
                hippoFmaf(shfl(iqLut, cint((qb shr 8'u32) and 0x0F'u32)), x5,
                hippoFmaf(shfl(iqLut, cint((qb shr 16'u32) and 0x0F'u32)), x6,
                          shfl(iqLut, cint((qb shr 24'u32) and 0x0F'u32)) * x7)))))))
      loadX4(xRow, xb + 16'i32, x0, x1, x2, x3)
      loadX4(xRow, xb + 20'i32, x4, x5, x6, x7)
      let sHi = hippoFmaf(shfl(iqLut, cint((qa shr 4'u32) and 0x0F'u32)), x0,
                hippoFmaf(shfl(iqLut, cint((qa shr 12'u32) and 0x0F'u32)), x1,
                hippoFmaf(shfl(iqLut, cint((qa shr 20'u32) and 0x0F'u32)), x2,
                hippoFmaf(shfl(iqLut, cint(qa shr 28'u32)), x3,
                hippoFmaf(shfl(iqLut, cint((qb shr 4'u32) and 0x0F'u32)), x4,
                hippoFmaf(shfl(iqLut, cint((qb shr 12'u32) and 0x0F'u32)), x5,
                hippoFmaf(shfl(iqLut, cint((qb shr 20'u32) and 0x0F'u32)), x6,
                          shfl(iqLut, cint(qb shr 28'u32)) * x7)))))))
      acc = hippoFmaf(dl, sLo + sHi, acc)
      blkIdx = blkIdx + 2'i32
    if blkIdx < nBlocks:
      let bs = rowBase + int64(blkIdx) * 136'i64
      let ib = lane shr 2'i32
      let qLane = lane and 3'i32
      let xb = blkIdx * 256'i32 + ib * 32'i32 + qLane * 4'i32
      when declared(hippoLoadU64):
        let hdr = hippoLoadU64(addr w[bs])
      else:
        let hdr = uint64(hippoLoadU32(addr w[bs])) or (uint64(hippoLoadU32(addr w[bs + 4'i64])) shl 32'u64)
      let dl = iq4xsScaleFromHdr(hdr, ib)
      let q4 = hippoLoadU32(addr w[bs + 8'i64 + int64(ib * 16'i32 + qLane * 4'i32)])
      var x0, x1, x2, x3: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      let sLo = hippoFmaf(shfl(iqLut, cint(q4 and 0x0F'u32)), x0,
                hippoFmaf(shfl(iqLut, cint((q4 shr 8'u32) and 0x0F'u32)), x1,
                hippoFmaf(shfl(iqLut, cint((q4 shr 16'u32) and 0x0F'u32)), x2,
                          shfl(iqLut, cint((q4 shr 24'u32) and 0x0F'u32)) * x3)))
      loadX4(xRow, xb + 16'i32, x0, x1, x2, x3)
      let sHi = hippoFmaf(shfl(iqLut, cint((q4 shr 4'u32) and 0x0F'u32)), x0,
                hippoFmaf(shfl(iqLut, cint((q4 shr 12'u32) and 0x0F'u32)), x1,
                hippoFmaf(shfl(iqLut, cint((q4 shr 20'u32) and 0x0F'u32)), x2,
                          shfl(iqLut, cint(q4 shr 28'u32)) * x3)))
      acc = hippoFmaf(dl, sLo + sHi, acc)
  else:
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let bs = rowBase + int64(blkIdx) * 136'i64
      let eb = blkIdx * 256'i32
      let d = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
      let scH = uint32(w[bs + 2'i64]) or (uint32(w[bs + 3'i64]) shl 8)
      for ib in 0'i32 .. 7'i32:
        let scLByte = uint32(w[bs + 4'i64 + int64(ib shr 1'i32)])
        let ls = ((scLByte shr uint32((ib and 1'i32) * 4'i32)) and 0x0F'u32) or
                 (((scH shr uint32(ib * 2'i32)) and 3'u32) shl 4'u32)
        let dl = d * cfloat(cint(ls) - 32'i32)
        let qBase = bs + 8'i64 + int64(ib * 16'i32)
        let xBase = eb + ib * 32'i32
        warpDotLoop(lane, laneStride):
          let j = l and 15'i32
          let qByte = w[qBase + int64(j)]
          let nib = if l < 16'i32: (qByte and 0x0F'u8) else: (qByte shr 4'u8)
          acc = hippoFmaf(dl * iq4nlLut(nib), xRow[xBase + l], acc)
      blkIdx = blkIdx + 1'i32
  acc

template iq4xsDualRowDot*(wA, wB: ptr UncheckedArray[uint8], xRow: ptr UncheckedArray[cfloat],
                          rowBaseA, rowBaseB: int64, nBlocks: cint, lane, laneStride: cint,
                          accA, accB: var cfloat) =
  ## Compute two IQ4_XS row dot products against the same xRow, loading xRow once.
  when HippoWarpSize >= 32:
    let iqLut = iq4nlLut(uint8(lane and 15'i32))
    let blkPar = lane shr 4'i32
    let ib2 = (lane shr 1'i32) and 7'i32
    let half8 = lane and 1'i32
    let qOff2 = 8'i64 + int64(ib2 * 16'i32 + half8 * 8'i32)
    let xOff2 = ib2 * 32'i32 + half8 * 8'i32
    let nPairs = nBlocks and (not 1'i32)
    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let bo = int64(curBlk) * 136'i64
      let xb = curBlk * 256'i32 + xOff2
      let bsA = rowBaseA + bo
      let bsB = rowBaseB + bo
      when declared(hippoLoadU64):
        let hdrA = hippoLoadU64(addr wA[bsA]); let q64A = hippoLoadU64(addr wA[bsA + qOff2])
        let hdrB = hippoLoadU64(addr wB[bsB]); let q64B = hippoLoadU64(addr wB[bsB + qOff2])
        let qaA = uint32(q64A and 0xFFFFFFFF'u64); let qbA = uint32(q64A shr 32'u64)
        let qaB = uint32(q64B and 0xFFFFFFFF'u64); let qbB = uint32(q64B shr 32'u64)
      else:
        let hdrA = uint64(hippoLoadU32(addr wA[bsA])) or (uint64(hippoLoadU32(addr wA[bsA + 4'i64])) shl 32'u64)
        let hdrB = uint64(hippoLoadU32(addr wB[bsB])) or (uint64(hippoLoadU32(addr wB[bsB + 4'i64])) shl 32'u64)
        let qaA = hippoLoadU32(addr wA[bsA + qOff2]); let qbA = hippoLoadU32(addr wA[bsA + qOff2 + 4'i64])
        let qaB = hippoLoadU32(addr wB[bsB + qOff2]); let qbB = hippoLoadU32(addr wB[bsB + qOff2 + 4'i64])
      let dlA = iq4xsScaleFromHdr(hdrA, ib2)
      let dlB = iq4xsScaleFromHdr(hdrB, ib2)
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
      let sLoA = hippoFmaf(shfl(iqLut, cint(qaA and 0x0F'u32)), x0,
                 hippoFmaf(shfl(iqLut, cint((qaA shr 8'u32) and 0x0F'u32)), x1,
                 hippoFmaf(shfl(iqLut, cint((qaA shr 16'u32) and 0x0F'u32)), x2,
                 hippoFmaf(shfl(iqLut, cint((qaA shr 24'u32) and 0x0F'u32)), x3,
                 hippoFmaf(shfl(iqLut, cint(qbA and 0x0F'u32)), x4,
                 hippoFmaf(shfl(iqLut, cint((qbA shr 8'u32) and 0x0F'u32)), x5,
                 hippoFmaf(shfl(iqLut, cint((qbA shr 16'u32) and 0x0F'u32)), x6,
                           shfl(iqLut, cint((qbA shr 24'u32) and 0x0F'u32)) * x7)))))))
      let sLoB = hippoFmaf(shfl(iqLut, cint(qaB and 0x0F'u32)), x0,
                 hippoFmaf(shfl(iqLut, cint((qaB shr 8'u32) and 0x0F'u32)), x1,
                 hippoFmaf(shfl(iqLut, cint((qaB shr 16'u32) and 0x0F'u32)), x2,
                 hippoFmaf(shfl(iqLut, cint((qaB shr 24'u32) and 0x0F'u32)), x3,
                 hippoFmaf(shfl(iqLut, cint(qbB and 0x0F'u32)), x4,
                 hippoFmaf(shfl(iqLut, cint((qbB shr 8'u32) and 0x0F'u32)), x5,
                 hippoFmaf(shfl(iqLut, cint((qbB shr 16'u32) and 0x0F'u32)), x6,
                           shfl(iqLut, cint((qbB shr 24'u32) and 0x0F'u32)) * x7)))))))
      loadX4(xRow, xb + 16'i32, x0, x1, x2, x3)
      loadX4(xRow, xb + 20'i32, x4, x5, x6, x7)
      let sHiA = hippoFmaf(shfl(iqLut, cint((qaA shr 4'u32) and 0x0F'u32)), x0,
                 hippoFmaf(shfl(iqLut, cint((qaA shr 12'u32) and 0x0F'u32)), x1,
                 hippoFmaf(shfl(iqLut, cint((qaA shr 20'u32) and 0x0F'u32)), x2,
                 hippoFmaf(shfl(iqLut, cint(qaA shr 28'u32)), x3,
                 hippoFmaf(shfl(iqLut, cint((qbA shr 4'u32) and 0x0F'u32)), x4,
                 hippoFmaf(shfl(iqLut, cint((qbA shr 12'u32) and 0x0F'u32)), x5,
                 hippoFmaf(shfl(iqLut, cint((qbA shr 20'u32) and 0x0F'u32)), x6,
                           shfl(iqLut, cint(qbA shr 28'u32)) * x7)))))))
      let sHiB = hippoFmaf(shfl(iqLut, cint((qaB shr 4'u32) and 0x0F'u32)), x0,
                 hippoFmaf(shfl(iqLut, cint((qaB shr 12'u32) and 0x0F'u32)), x1,
                 hippoFmaf(shfl(iqLut, cint((qaB shr 20'u32) and 0x0F'u32)), x2,
                 hippoFmaf(shfl(iqLut, cint(qaB shr 28'u32)), x3,
                 hippoFmaf(shfl(iqLut, cint((qbB shr 4'u32) and 0x0F'u32)), x4,
                 hippoFmaf(shfl(iqLut, cint((qbB shr 12'u32) and 0x0F'u32)), x5,
                 hippoFmaf(shfl(iqLut, cint((qbB shr 20'u32) and 0x0F'u32)), x6,
                           shfl(iqLut, cint(qbB shr 28'u32)) * x7)))))))
      accA = hippoFmaf(dlA, sLoA + sHiA, accA)
      accB = hippoFmaf(dlB, sLoB + sHiB, accB)
      blkIdx = blkIdx + 2'i32
    if blkIdx < nBlocks:
      let bo = int64(blkIdx) * 136'i64
      let ib = lane shr 2'i32
      let qLane = lane and 3'i32
      let qOff = 8'i64 + int64(ib * 16'i32 + qLane * 4'i32)
      let xb = blkIdx * 256'i32 + ib * 32'i32 + qLane * 4'i32
      let bsA = rowBaseA + bo; let bsB = rowBaseB + bo
      when declared(hippoLoadU64):
        let hdrA = hippoLoadU64(addr wA[bsA]); let hdrB = hippoLoadU64(addr wB[bsB])
      else:
        let hdrA = uint64(hippoLoadU32(addr wA[bsA])) or (uint64(hippoLoadU32(addr wA[bsA + 4'i64])) shl 32'u64)
        let hdrB = uint64(hippoLoadU32(addr wB[bsB])) or (uint64(hippoLoadU32(addr wB[bsB + 4'i64])) shl 32'u64)
      let dlA = iq4xsScaleFromHdr(hdrA, ib); let dlB = iq4xsScaleFromHdr(hdrB, ib)
      let qA = hippoLoadU32(addr wA[bsA + qOff]); let qB = hippoLoadU32(addr wB[bsB + qOff])
      var x0, x1, x2, x3: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      let sLoA = hippoFmaf(shfl(iqLut, cint(qA and 0x0F'u32)), x0,
                 hippoFmaf(shfl(iqLut, cint((qA shr 8'u32) and 0x0F'u32)), x1,
                 hippoFmaf(shfl(iqLut, cint((qA shr 16'u32) and 0x0F'u32)), x2,
                           shfl(iqLut, cint((qA shr 24'u32) and 0x0F'u32)) * x3)))
      let sLoB = hippoFmaf(shfl(iqLut, cint(qB and 0x0F'u32)), x0,
                 hippoFmaf(shfl(iqLut, cint((qB shr 8'u32) and 0x0F'u32)), x1,
                 hippoFmaf(shfl(iqLut, cint((qB shr 16'u32) and 0x0F'u32)), x2,
                           shfl(iqLut, cint((qB shr 24'u32) and 0x0F'u32)) * x3)))
      loadX4(xRow, xb + 16'i32, x0, x1, x2, x3)
      let sHiA = hippoFmaf(shfl(iqLut, cint((qA shr 4'u32) and 0x0F'u32)), x0,
                 hippoFmaf(shfl(iqLut, cint((qA shr 12'u32) and 0x0F'u32)), x1,
                 hippoFmaf(shfl(iqLut, cint((qA shr 20'u32) and 0x0F'u32)), x2,
                           shfl(iqLut, cint(qA shr 28'u32)) * x3)))
      let sHiB = hippoFmaf(shfl(iqLut, cint((qB shr 4'u32) and 0x0F'u32)), x0,
                 hippoFmaf(shfl(iqLut, cint((qB shr 12'u32) and 0x0F'u32)), x1,
                 hippoFmaf(shfl(iqLut, cint((qB shr 20'u32) and 0x0F'u32)), x2,
                           shfl(iqLut, cint(qB shr 28'u32)) * x3)))
      accA = hippoFmaf(dlA, sLoA + sHiA, accA)
      accB = hippoFmaf(dlB, sLoB + sHiB, accB)
  else:
    accA = iq4xsRowDot(wA, xRow, rowBaseA, nBlocks, lane, laneStride)
    accB = iq4xsRowDot(wB, xRow, rowBaseB, nBlocks, lane, laneStride)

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
defineQuantLinearKernel(linearIQ4XSKernel, 256, 136, iq4xsRowDot, false)
defineQuantLinearKernel(linearIQ4XSAccumKernel, 256, 136, iq4xsRowDot, true)
defineQuantLinearKernel(linearQ2KKernel, 256, 84, q2kRowDot, false)
defineQuantLinearKernel(linearQ2KAccumKernel, 256, 84, q2kRowDot, true)
defineQuantLinearKernel(linearQ3KKernel, 256, 110, q3kRowDot, false)
defineQuantLinearKernel(linearQ3KAccumKernel, 256, 110, q3kRowDot, true)

proc linearF32SmallRowKernel(dstData, xData, wData: ptr cfloat,
                             nCols, nRows: cint, accumFlag: cint) {.hippoGlobal.} =
  ## 1 block (256 threads) per row vectorized F32 GEMV for small-nRows matrices (e.g. MoE router).
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let row = cint(blockIdx.x)
  let tok = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let w = cast[ptr UncheckedArray[cfloat]](wData)
  let x = cast[ptr UncheckedArray[cfloat]](xData)
  let xBase = tok * nCols
  let wBase = int64(row) * int64(nCols)
  var acc = 0.0'f32
  let nVec = nCols and (not 3'i32)
  var c = cint(tid) * 4'i32
  while c < nVec:
    var w0, w1, w2, w3, x0, x1, x2, x3: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr w[wBase + int64(c)], w0, w1, w2, w3)
      hippoLoadF32x4(addr x[xBase + c], x0, x1, x2, x3)
    else:
      w0 = w[wBase + int64(c)]; w1 = w[wBase + int64(c) + 1'i64]
      w2 = w[wBase + int64(c) + 2'i64]; w3 = w[wBase + int64(c) + 3'i64]
      x0 = x[xBase + c]; x1 = x[xBase + c + 1'i32]
      x2 = x[xBase + c + 2'i32]; x3 = x[xBase + c + 3'i32]
    acc = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, acc))))
    c = c + GpuBlockSize.cint * 4'i32
  var rem = nVec + cint(tid)
  while rem < nCols:
    acc = hippoFmaf(w[wBase + int64(rem)], x[xBase + rem], acc)
    rem = rem + GpuBlockSize.cint
  sdata[tid] = acc
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  if tid == 0:
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let outIdx = tok * nRows + row
    if accumFlag != 0'i32:
      dst[outIdx] = dst[outIdx] + sdata[0]
    else:
      dst[outIdx] = sdata[0]

when HippoWarpSize >= 32:
  proc linearF32SmallRowDecodeKernel(dstData, xData, wData: ptr cfloat,
                                     nCols, nRows: cint) {.hippoGlobal.} =
    ## Single-token 8-warp/row (256-thread/row) 1-barrier F32 GEMV for small-nRows matrices (e.g. MoE router).
    var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    let row = cint(blockIdx.x)
    if row >= nRows:
      return
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let w = cast[ptr UncheckedArray[cfloat]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let wBase = int64(row) * int64(nCols)
    var acc = 0.0'f32
    var c = tid * 4'i32
    while c < nCols:
      var w0, w1, w2, w3, x0, x1, x2, x3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr w[wBase + int64(c)], w0, w1, w2, w3)
        hippoLoadF32x4(addr x[c], x0, x1, x2, x3)
      else:
        w0 = w[wBase + int64(c)]; w1 = w[wBase + int64(c) + 1'i64]
        w2 = w[wBase + int64(c) + 2'i64]; w3 = w[wBase + int64(c) + 3'i64]
        x0 = x[c]; x1 = x[c + 1'i32]; x2 = x[c + 2'i32]; x3 = x[c + 3'i32]
      acc = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, acc))))
      c = c + GpuBlockSize.cint * 4'i32
    let ws = warpReduceSum(acc)
    if lane == 0'i32:
      sWarp[warpId] = ws
    hippoSyncthreads()
    if warpId == 0'i32:
      var v = if lane < GpuWarpsPerBlock.cint: sWarp[lane] else: 0.0'f32
      v = warpReduceSum(v)
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](dstData)[row] = v

  proc linearF32SmallRowTile4Kernel(dstData, xData, wData: ptr cfloat,
                                    nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## Multi-token (up to 4 tok/tile) 8-warp/row 1-barrier F32 GEMM reusing weights across tokens (MoE router).
    var sWarp {.hippoShared.}: array[PrefillTileT * GpuWarpsPerBlock, cfloat]
    let row = cint(blockIdx.x)
    if row >= nRows:
      return
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let w = cast[ptr UncheckedArray[cfloat]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let wBase = int64(row) * int64(nCols)
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var c = tid * 4'i32
    while c < nCols:
      var w0, w1, w2, w3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr w[wBase + int64(c)], w0, w1, w2, w3)
      else:
        w0 = w[wBase + int64(c)]; w1 = w[wBase + int64(c) + 1'i64]
        w2 = w[wBase + int64(c) + 2'i64]; w3 = w[wBase + int64(c) + 3'i64]
      template accTok(tIdx: cint, accVar: var cfloat) =
        var x0, x1, x2, x3: cfloat
        loadX4(x, (tokBase + tIdx) * nCols + c, x0, x1, x2, x3)
        accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accVar))))
      if nTok > 0'i32: accTok(0'i32, a0)
      if nTok > 1'i32: accTok(1'i32, a1)
      if nTok > 2'i32: accTok(2'i32, a2)
      if nTok > 3'i32: accTok(3'i32, a3)
      c = c + GpuBlockSize.cint * 4'i32
    let s0 = warpReduceSum(a0)
    let s1 = warpReduceSum(a1)
    let s2 = warpReduceSum(a2)
    let s3 = warpReduceSum(a3)
    if lane == 0'i32:
      sWarp[warpId] = s0
      sWarp[GpuWarpsPerBlock.cint + warpId] = s1
      sWarp[2'i32 * GpuWarpsPerBlock.cint + warpId] = s2
      sWarp[3'i32 * GpuWarpsPerBlock.cint + warpId] = s3
    hippoSyncthreads()
    if warpId < nTok:
      var v = if lane < GpuWarpsPerBlock.cint: sWarp[warpId * GpuWarpsPerBlock.cint + lane] else: 0.0'f32
      v = warpReduceSum(v)
      if lane == 0'i32:
        dst[(tokBase + warpId) * nRows + row] = v

  template defineLinearF32SmallRowTile16Kernel(kName: untyped, xF16: static bool) =
    proc kName(dstData, xData, wData: ptr cfloat,
               nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Single-pass exact-FP32 8-warp/row GEMM for small-row matrices (MoE router) across 16-token tiles (F32 or FP16 x).
      var sWarp {.hippoShared.}: array[16 * GpuWarpsPerBlock, cfloat]
      let row = cint(blockIdx.x)
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * 16'i32
      let rem = seqLen - tokBase
      if rem <= 0'i32:
        return
      let tileLen = if rem > 16'i32: 16'i32 else: rem
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let w = cast[ptr UncheckedArray[cfloat]](wData)
      when xF16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let wBase = int64(row) * int64(nCols)
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var a8 = 0.0'f32; var a9 = 0.0'f32; var a10 = 0.0'f32; var a11 = 0.0'f32
      var a12 = 0.0'f32; var a13 = 0.0'f32; var a14 = 0.0'f32; var a15 = 0.0'f32
      var c = tid * 4'i32
      while c < nCols:
        var w0, w1, w2, w3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr w[wBase + int64(c)], w0, w1, w2, w3)
        else:
          w0 = w[wBase + int64(c)]; w1 = w[wBase + int64(c) + 1'i64]
          w2 = w[wBase + int64(c) + 2'i64]; w3 = w[wBase + int64(c) + 3'i64]
        template accTok(tIdx: cint, accVar: var cfloat) =
          var x0, x1, x2, x3: cfloat
          when xF16:
            let pk = cast[ptr uint64](addr x16[(tokBase + tIdx) * nCols + c])[]
            x0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
            x1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
            x2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
            x3 = hippoHalfToFloat(uint16(pk shr 48'u64))
          else:
            loadX4(x, (tokBase + tIdx) * nCols + c, x0, x1, x2, x3)
          accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accVar))))
        accTok(0'i32, a0)
        if tileLen > 1'i32: accTok(1'i32, a1)
        if tileLen > 2'i32: accTok(2'i32, a2)
        if tileLen > 3'i32: accTok(3'i32, a3)
        if tileLen > 4'i32: accTok(4'i32, a4)
        if tileLen > 5'i32: accTok(5'i32, a5)
        if tileLen > 6'i32: accTok(6'i32, a6)
        if tileLen > 7'i32: accTok(7'i32, a7)
        if tileLen > 8'i32: accTok(8'i32, a8)
        if tileLen > 9'i32: accTok(9'i32, a9)
        if tileLen > 10'i32: accTok(10'i32, a10)
        if tileLen > 11'i32: accTok(11'i32, a11)
        if tileLen > 12'i32: accTok(12'i32, a12)
        if tileLen > 13'i32: accTok(13'i32, a13)
        if tileLen > 14'i32: accTok(14'i32, a14)
        if tileLen > 15'i32: accTok(15'i32, a15)
        c = c + GpuBlockSize.cint * 4'i32
      template emitWarp(tIdx: cint, accVal: cfloat) =
        let sv = warpReduceSum(accVal)
        if lane == 0'i32:
          sWarp[tIdx * GpuWarpsPerBlock.cint + warpId] = sv
      emitWarp(0'i32, a0)
      if tileLen > 1'i32: emitWarp(1'i32, a1)
      if tileLen > 2'i32: emitWarp(2'i32, a2)
      if tileLen > 3'i32: emitWarp(3'i32, a3)
      if tileLen > 4'i32: emitWarp(4'i32, a4)
      if tileLen > 5'i32: emitWarp(5'i32, a5)
      if tileLen > 6'i32: emitWarp(6'i32, a6)
      if tileLen > 7'i32: emitWarp(7'i32, a7)
      if tileLen > 8'i32: emitWarp(8'i32, a8)
      if tileLen > 9'i32: emitWarp(9'i32, a9)
      if tileLen > 10'i32: emitWarp(10'i32, a10)
      if tileLen > 11'i32: emitWarp(11'i32, a11)
      if tileLen > 12'i32: emitWarp(12'i32, a12)
      if tileLen > 13'i32: emitWarp(13'i32, a13)
      if tileLen > 14'i32: emitWarp(14'i32, a14)
      if tileLen > 15'i32: emitWarp(15'i32, a15)
      hippoSyncthreads()
      if tid < tileLen:
        let b = tid * GpuWarpsPerBlock.cint
        let v = (sWarp[b + 0'i32] + sWarp[b + 1'i32] + sWarp[b + 2'i32] + sWarp[b + 3'i32]) +
                (sWarp[b + 4'i32] + sWarp[b + 5'i32] + sWarp[b + 6'i32] + sWarp[b + 7'i32])
        dst[(tokBase + tid) * nRows + row] = v

  defineLinearF32SmallRowTile16Kernel(linearF32SmallRowTile16Kernel, false)
  defineLinearF32SmallRowTile16Kernel(linearF32SmallRowTile16F16XKernel, true)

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

proc linearQ4K2RowKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                         nCols, nRows: cint) {.hippoGlobal.} =
  ## 2-rows-per-warp Q4_K GEMV sharing x loads across adjacent rows.
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let laneStride = 32'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
  else:
    let lane = 0'i32
    let laneStride = 1'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + tid) * 2'i32
    if tid >= RowsPerBlock.cint:
      return
  if row0 >= nRows:
    return
  let tok = cint(blockIdx.y)
  let w = cast[ptr UncheckedArray[uint8]](wData)
  let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
  let dst = cast[ptr UncheckedArray[cfloat]](dstData)
  let nBlocks = nCols div 256'i32
  let rowStride = int64(nBlocks) * 144'i64
  let rowBase0 = int64(row0) * rowStride
  let row1 = row0 + 1'i32
  if row1 < nRows:
    var acc0 = 0.0'f32
    var acc1 = 0.0'f32
    q4kDualRowDot(w, w, xRow, rowBase0, rowBase0 + rowStride, nBlocks, lane, laneStride, acc0, acc1)
    finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)
    finalizeWarpRow(acc1, lane, dst, tok * nRows + row1, false)
  else:
    var acc0 = q4kRowDot(w, xRow, rowBase0, nBlocks, lane, laneStride)
    finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)

when HippoWarpSize >= 32:
  proc linearQ8_02RowKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                            nCols, nRows: cint) {.hippoGlobal.} =
    ## 2-rows-per-warp Q8_0 GEMV sharing x loads across adjacent rows (1.26-1.53x on UD-Q4_K_XL).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= nRows:
      return
    let row1 = row0 + 1'i32
    let hasR1 = row1 < nRows
    let tok = cint(blockIdx.y)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let nBlocks = nCols div 32'i32
    let rowStride = int64(nBlocks) * 34'i64
    let r0Base = int64(row0) * rowStride
    let r1Base = int64(row1) * rowStride
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let nOcts = nBlocks and (not 7'i32)
    var acc0 = 0.0'f32
    var acc1 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nOcts:
      let curBlk = blkIdx + blkPar
      let offB = int64(curBlk) * 34'i64
      let xb = curBlk * 32'i32 + subOff
      var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
      let bs0 = r0Base + offB
      let d0 = hippoHalfToFloat(uint16(w[bs0]) or (uint16(w[bs0 + 1'i64]) shl 8))
      let qa0 = hippoLoadU32(addr w[bs0 + 2'i64 + int64(subOff)])
      let qb0 = hippoLoadU32(addr w[bs0 + 6'i64 + int64(subOff)])
      let dot0 = hippoFmaf(cfloat(cast[int8](qa0 and 0xFF'u32)), x0,
                 hippoFmaf(cfloat(cast[int8]((qa0 shr 8'u32) and 0xFF'u32)), x1,
                 hippoFmaf(cfloat(cast[int8]((qa0 shr 16'u32) and 0xFF'u32)), x2,
                 hippoFmaf(cfloat(cast[int8](qa0 shr 24'u32)), x3,
                 hippoFmaf(cfloat(cast[int8](qb0 and 0xFF'u32)), x4,
                 hippoFmaf(cfloat(cast[int8]((qb0 shr 8'u32) and 0xFF'u32)), x5,
                 hippoFmaf(cfloat(cast[int8]((qb0 shr 16'u32) and 0xFF'u32)), x6,
                           cfloat(cast[int8](qb0 shr 24'u32)) * x7)))))))
      acc0 = hippoFmaf(d0, dot0, acc0)
      if hasR1:
        let bs1 = r1Base + offB
        let d1 = hippoHalfToFloat(uint16(w[bs1]) or (uint16(w[bs1 + 1'i64]) shl 8))
        let qa1 = hippoLoadU32(addr w[bs1 + 2'i64 + int64(subOff)])
        let qb1 = hippoLoadU32(addr w[bs1 + 6'i64 + int64(subOff)])
        let dot1 = hippoFmaf(cfloat(cast[int8](qa1 and 0xFF'u32)), x0,
                   hippoFmaf(cfloat(cast[int8]((qa1 shr 8'u32) and 0xFF'u32)), x1,
                   hippoFmaf(cfloat(cast[int8]((qa1 shr 16'u32) and 0xFF'u32)), x2,
                   hippoFmaf(cfloat(cast[int8](qa1 shr 24'u32)), x3,
                   hippoFmaf(cfloat(cast[int8](qb1 and 0xFF'u32)), x4,
                   hippoFmaf(cfloat(cast[int8]((qb1 shr 8'u32) and 0xFF'u32)), x5,
                   hippoFmaf(cfloat(cast[int8]((qb1 shr 16'u32) and 0xFF'u32)), x6,
                             cfloat(cast[int8](qb1 shr 24'u32)) * x7)))))))
        acc1 = hippoFmaf(d1, dot1, acc1)
      blkIdx = blkIdx + 8'i32
    while blkIdx < nBlocks:
      let offB = int64(blkIdx) * 34'i64
      let xv = xRow[blkIdx * 32'i32 + lane]
      let bs0 = r0Base + offB
      let d0 = hippoHalfToFloat(uint16(w[bs0]) or (uint16(w[bs0 + 1]) shl 8))
      acc0 = hippoFmaf(d0 * cfloat(cast[int8](w[bs0 + 2'i64 + int64(lane)])), xv, acc0)
      if hasR1:
        let bs1 = r1Base + offB
        let d1 = hippoHalfToFloat(uint16(w[bs1]) or (uint16(w[bs1 + 1]) shl 8))
        acc1 = hippoFmaf(d1 * cfloat(cast[int8](w[bs1 + 2'i64 + int64(lane)])), xv, acc1)
      blkIdx = blkIdx + 1'i32
    finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)
    if hasR1:
      finalizeWarpRow(acc1, lane, dst, tok * nRows + row1, false)

  proc linearQ5K2RowKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                           nCols, nRows: cint) {.hippoGlobal.} =
    ## 2-rows-per-warp Q5_K GEMV sharing x loads across adjacent rows.
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= nRows:
      return
    let tok = cint(blockIdx.y)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let nBlocks = nCols div 256'i32
    let rowStride = int64(nBlocks) * 176'i64
    let rowBase0 = int64(row0) * rowStride
    let row1 = row0 + 1'i32
    if row1 < nRows:
      var acc0 = 0.0'f32
      var acc1 = 0.0'f32
      q5kDualRowDot(w, w, xRow, rowBase0, rowBase0 + rowStride, nBlocks, lane, 32'i32, acc0, acc1)
      finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)
      finalizeWarpRow(acc1, lane, dst, tok * nRows + row1, false)
    else:
      var acc0 = q5kRowDot(w, xRow, rowBase0, nBlocks, lane, 32'i32)
      finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)

  proc linearQ6K2RowKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                           nCols, nRows: cint) {.hippoGlobal.} =
    ## 2-rows-per-warp Q6_K GEMV sharing x loads across adjacent rows (1024 <= nRows <= 16384).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= nRows:
      return
    let tok = cint(blockIdx.y)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let nBlocks = nCols div 256'i32
    let rowStride = int64(nBlocks) * 210'i64
    let rowBase0 = int64(row0) * rowStride
    let row1 = row0 + 1'i32
    if row1 < nRows:
      var acc0 = 0.0'f32
      var acc1 = 0.0'f32
      q6kDualRowDot(w, w, xRow, rowBase0, rowBase0 + rowStride, nBlocks, lane, 32'i32, acc0, acc1)
      finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)
      finalizeWarpRow(acc1, lane, dst, tok * nRows + row1, false)
    else:
      var acc0 = q6kRowDot(w, xRow, rowBase0, nBlocks, lane, 32'i32)
      finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)

  proc linearIQ4XS2RowKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                             nCols, nRows: cint) {.hippoGlobal.} =
    ## 2-rows-per-warp IQ4_XS decode GEMV reusing activation x across adjacent rows.
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= nRows:
      return
    let tok = cint(blockIdx.y)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let nBlocks = nCols div 256'i32
    let rowStride = int64(nBlocks) * 136'i64
    let rowBase0 = int64(row0) * rowStride
    let row1 = row0 + 1'i32
    if row1 < nRows:
      var acc0 = 0.0'f32
      var acc1 = 0.0'f32
      iq4xsDualRowDot(w, w, xRow, rowBase0, rowBase0 + rowStride, nBlocks, lane, 32'i32, acc0, acc1)
      finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)
      finalizeWarpRow(acc1, lane, dst, tok * nRows + row1, false)
    else:
      var acc0 = iq4xsRowDot(w, xRow, rowBase0, nBlocks, lane, 32'i32)
      finalizeWarpRow(acc0, lane, dst, tok * nRows + row0, false)

proc linearBf16Kernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                      nCols, nRows: cint, accumFlag: cint) {.hippoGlobal.} =
  ## Vectorized 2-rows-per-warp BF16 GEMV using uint32 (2x BF16) loads with x reuse.
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
  else:
    let lane = 0'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + tid) * 2'i32
    if tid >= RowsPerBlock.cint:
      return
  if row0 >= nRows:
    return
  let tok = cint(blockIdx.y)
  let w = cast[ptr UncheckedArray[uint8]](wData)
  let x = cast[ptr UncheckedArray[cfloat]](xData)
  let dst = cast[ptr UncheckedArray[cfloat]](dstData)
  let xBase = tok * nCols
  let rowBytes = int64(nCols) * 2'i64
  let wBase0 = int64(row0) * rowBytes
  let row1 = row0 + 1'i32
  let hasRow1 = row1 < nRows
  let wBase1 = wBase0 + rowBytes

  var acc0 = 0.0'f32
  var acc1 = 0.0'f32
  when HippoWarpSize >= 32:
    let nVec = nCols and (not 3'i32)
    var c = lane * 4'i32
    while c < nVec:
      var x0, x1, x2, x3: cfloat
      loadX4(x, xBase + c, x0, x1, x2, x3)
      let byteOff = int64(c) * 2'i64
      let u0a = hippoLoadU32(addr w[wBase0 + byteOff])
      let u0b = hippoLoadU32(addr w[wBase0 + byteOff + 4'i64])
      acc0 = hippoFmaf(cast[cfloat](u0a shl 16'u32), x0, acc0)
      acc0 = hippoFmaf(cast[cfloat](u0a and 0xFFFF0000'u32), x1, acc0)
      acc0 = hippoFmaf(cast[cfloat](u0b shl 16'u32), x2, acc0)
      acc0 = hippoFmaf(cast[cfloat](u0b and 0xFFFF0000'u32), x3, acc0)
      if hasRow1:
        let u1a = hippoLoadU32(addr w[wBase1 + byteOff])
        let u1b = hippoLoadU32(addr w[wBase1 + byteOff + 4'i64])
        acc1 = hippoFmaf(cast[cfloat](u1a shl 16'u32), x0, acc1)
        acc1 = hippoFmaf(cast[cfloat](u1a and 0xFFFF0000'u32), x1, acc1)
        acc1 = hippoFmaf(cast[cfloat](u1b shl 16'u32), x2, acc1)
        acc1 = hippoFmaf(cast[cfloat](u1b and 0xFFFF0000'u32), x3, acc1)
      c = c + 128'i32
    var rem = nVec + lane
    while rem < nCols:
      let xv = x[xBase + rem]
      let bo = int64(rem) * 2'i64
      let b0 = uint16(w[wBase0 + bo]) or (uint16(w[wBase0 + bo + 1'i64]) shl 8)
      acc0 = hippoFmaf(bf16BitsToFloat(b0), xv, acc0)
      if hasRow1:
        let b1 = uint16(w[wBase1 + bo]) or (uint16(w[wBase1 + bo + 1'i64]) shl 8)
        acc1 = hippoFmaf(bf16BitsToFloat(b1), xv, acc1)
      rem = rem + 32'i32
    acc0 = warpReduceSum(acc0)
    if hasRow1:
      acc1 = warpReduceSum(acc1)
  else:
    var c = 0'i32
    while c < nCols:
      let xv = x[xBase + c]
      let bo = int64(c) * 2'i64
      let b0 = uint16(w[wBase0 + bo]) or (uint16(w[wBase0 + bo + 1'i64]) shl 8)
      acc0 = hippoFmaf(bf16BitsToFloat(b0), xv, acc0)
      if hasRow1:
        let b1 = uint16(w[wBase1 + bo]) or (uint16(w[wBase1 + bo + 1'i64]) shl 8)
        acc1 = hippoFmaf(bf16BitsToFloat(b1), xv, acc1)
      c = c + 1'i32
  if lane == 0'i32:
    let outIdx0 = tok * nRows + row0
    if accumFlag != 0'i32:
      dst[outIdx0] = dst[outIdx0] + acc0
      if hasRow1:
        dst[outIdx0 + 1'i32] = dst[outIdx0 + 1'i32] + acc1
    else:
      dst[outIdx0] = acc0
      if hasRow1:
        dst[outIdx0 + 1'i32] = acc1

when HippoWarpSize >= 32:
  proc linearBf16SmallRowDecodeKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                      nCols, nRows: cint) {.hippoGlobal.} =
    ## Single-token 8-warp/row (256-thread/row) BF16 GEMV with 1-barrier warp reduction.
    var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    let row = cint(blockIdx.x)
    if row >= nRows:
      return
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let wBase = int64(row) * int64(nCols) * 2'i64
    var acc = 0.0'f32
    var c = tid * 4'i32
    while c < nCols:
      var x0, x1, x2, x3: cfloat
      loadX4(x, c, x0, x1, x2, x3)
      let bo = wBase + int64(c) * 2'i64
      let ua = hippoLoadU32(addr w[bo])
      let ub = hippoLoadU32(addr w[bo + 4'i64])
      acc = hippoFmaf(cast[cfloat](ua shl 16'u32), x0, acc)
      acc = hippoFmaf(cast[cfloat](ua and 0xFFFF0000'u32), x1, acc)
      acc = hippoFmaf(cast[cfloat](ub shl 16'u32), x2, acc)
      acc = hippoFmaf(cast[cfloat](ub and 0xFFFF0000'u32), x3, acc)
      c = c + GpuBlockSize.cint * 4'i32
    let wSum = warpReduceSum(acc)
    if lane == 0'i32:
      sWarp[warpId] = wSum
    hippoSyncthreads()
    if warpId == 0'i32:
      var v = if lane < GpuWarpsPerBlock.cint: sWarp[lane] else: 0.0'f32
      v = warpReduceSum(v)
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](dstData)[row] = v

  proc linearBf16SmallRowTile4Kernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                     nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## Multi-token (up to 4 tok/tile) 8-warp/row BF16 GEMM reusing weights across tokens with 1 barrier.
    var sWarp {.hippoShared.}: array[PrefillTileT * GpuWarpsPerBlock, cfloat]
    let row = cint(blockIdx.x)
    if row >= nRows:
      return
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let wBase = int64(row) * int64(nCols) * 2'i64
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var c = tid * 4'i32
    while c < nCols:
      let bo = wBase + int64(c) * 2'i64
      let ua = hippoLoadU32(addr w[bo])
      let ub = hippoLoadU32(addr w[bo + 4'i64])
      let w0 = cast[cfloat](ua shl 16'u32)
      let w1 = cast[cfloat](ua and 0xFFFF0000'u32)
      let w2 = cast[cfloat](ub shl 16'u32)
      let w3 = cast[cfloat](ub and 0xFFFF0000'u32)
      template accTok(tIdx: cint, accVar: var cfloat) =
        var x0, x1, x2, x3: cfloat
        loadX4(x, (tokBase + tIdx) * nCols + c, x0, x1, x2, x3)
        accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accVar))))
      if nTok > 0'i32: accTok(0'i32, a0)
      if nTok > 1'i32: accTok(1'i32, a1)
      if nTok > 2'i32: accTok(2'i32, a2)
      if nTok > 3'i32: accTok(3'i32, a3)
      c = c + GpuBlockSize.cint * 4'i32
    let s0 = warpReduceSum(a0)
    let s1 = warpReduceSum(a1)
    let s2 = warpReduceSum(a2)
    let s3 = warpReduceSum(a3)
    if lane == 0'i32:
      sWarp[warpId] = s0
      sWarp[GpuWarpsPerBlock.cint + warpId] = s1
      sWarp[2'i32 * GpuWarpsPerBlock.cint + warpId] = s2
      sWarp[3'i32 * GpuWarpsPerBlock.cint + warpId] = s3
    hippoSyncthreads()
    if warpId < nTok:
      var v = if lane < GpuWarpsPerBlock.cint: sWarp[warpId * GpuWarpsPerBlock.cint + lane] else: 0.0'f32
      v = warpReduceSum(v)
      if lane == 0'i32:
        dst[(tokBase + warpId) * nRows + row] = v

  template defineLinearBf16SmallRowTile16Kernel(kName: untyped, xF16: static bool) =
    proc kName(dstData, xData: ptr cfloat, wData: ptr uint8,
               nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Single-pass exact-FP32 8-warp/row BF16 GEMM for small-row matrices across 16-token tiles (F32 or FP16 x).
      var sWarp {.hippoShared.}: array[16 * GpuWarpsPerBlock, cfloat]
      let row = cint(blockIdx.x)
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * 16'i32
      let rem = seqLen - tokBase
      if rem <= 0'i32:
        return
      let tileLen = if rem > 16'i32: 16'i32 else: rem
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xF16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let wBase = int64(row) * int64(nCols) * 2'i64
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var a8 = 0.0'f32; var a9 = 0.0'f32; var a10 = 0.0'f32; var a11 = 0.0'f32
      var a12 = 0.0'f32; var a13 = 0.0'f32; var a14 = 0.0'f32; var a15 = 0.0'f32
      var c = tid * 4'i32
      while c < nCols:
        let bo = wBase + int64(c) * 2'i64
        let ua = hippoLoadU32(addr w[bo])
        let ub = hippoLoadU32(addr w[bo + 4'i64])
        let w0 = cast[cfloat](ua shl 16'u32)
        let w1 = cast[cfloat](ua and 0xFFFF0000'u32)
        let w2 = cast[cfloat](ub shl 16'u32)
        let w3 = cast[cfloat](ub and 0xFFFF0000'u32)
        template accTok(tIdx: cint, accVar: var cfloat) =
          var x0, x1, x2, x3: cfloat
          when xF16:
            let pk = cast[ptr uint64](addr x16[(tokBase + tIdx) * nCols + c])[]
            x0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
            x1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
            x2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
            x3 = hippoHalfToFloat(uint16(pk shr 48'u64))
          else:
            loadX4(x, (tokBase + tIdx) * nCols + c, x0, x1, x2, x3)
          accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accVar))))
        accTok(0'i32, a0)
        if tileLen > 1'i32: accTok(1'i32, a1)
        if tileLen > 2'i32: accTok(2'i32, a2)
        if tileLen > 3'i32: accTok(3'i32, a3)
        if tileLen > 4'i32: accTok(4'i32, a4)
        if tileLen > 5'i32: accTok(5'i32, a5)
        if tileLen > 6'i32: accTok(6'i32, a6)
        if tileLen > 7'i32: accTok(7'i32, a7)
        if tileLen > 8'i32: accTok(8'i32, a8)
        if tileLen > 9'i32: accTok(9'i32, a9)
        if tileLen > 10'i32: accTok(10'i32, a10)
        if tileLen > 11'i32: accTok(11'i32, a11)
        if tileLen > 12'i32: accTok(12'i32, a12)
        if tileLen > 13'i32: accTok(13'i32, a13)
        if tileLen > 14'i32: accTok(14'i32, a14)
        if tileLen > 15'i32: accTok(15'i32, a15)
        c = c + GpuBlockSize.cint * 4'i32
      template emitWarp(tIdx: cint, accVal: cfloat) =
        let sv = warpReduceSum(accVal)
        if lane == 0'i32:
          sWarp[tIdx * GpuWarpsPerBlock.cint + warpId] = sv
      emitWarp(0'i32, a0)
      if tileLen > 1'i32: emitWarp(1'i32, a1)
      if tileLen > 2'i32: emitWarp(2'i32, a2)
      if tileLen > 3'i32: emitWarp(3'i32, a3)
      if tileLen > 4'i32: emitWarp(4'i32, a4)
      if tileLen > 5'i32: emitWarp(5'i32, a5)
      if tileLen > 6'i32: emitWarp(6'i32, a6)
      if tileLen > 7'i32: emitWarp(7'i32, a7)
      if tileLen > 8'i32: emitWarp(8'i32, a8)
      if tileLen > 9'i32: emitWarp(9'i32, a9)
      if tileLen > 10'i32: emitWarp(10'i32, a10)
      if tileLen > 11'i32: emitWarp(11'i32, a11)
      if tileLen > 12'i32: emitWarp(12'i32, a12)
      if tileLen > 13'i32: emitWarp(13'i32, a13)
      if tileLen > 14'i32: emitWarp(14'i32, a14)
      if tileLen > 15'i32: emitWarp(15'i32, a15)
      hippoSyncthreads()
      if tid < tileLen:
        let b = tid * GpuWarpsPerBlock.cint
        let v = (sWarp[b + 0'i32] + sWarp[b + 1'i32] + sWarp[b + 2'i32] + sWarp[b + 3'i32]) +
                (sWarp[b + 4'i32] + sWarp[b + 5'i32] + sWarp[b + 6'i32] + sWarp[b + 7'i32])
        dst[(tokBase + tid) * nRows + row] = v

  defineLinearBf16SmallRowTile16Kernel(linearBf16SmallRowTile16Kernel, false)
  defineLinearBf16SmallRowTile16Kernel(linearBf16SmallRowTile16F16XKernel, true)

  proc linearDualBf16SmallRowDecodeKernel(dstA, dstB, xData: ptr cfloat, wA, wB: ptr uint8,
                                          nCols, nRowsA, nRowsB: cint) {.hippoGlobal.} =
    ## Fused single-token 8-warp/row dual BF16 GEMV (dstA = wA*x, dstB = wB*x).
    var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    let bx = cint(blockIdx.x)
    let isB = bx >= nRowsA
    let row = if isB: bx - nRowsA else: bx
    let nRows = if isB: nRowsB else: nRowsA
    if row >= nRows:
      return
    let dstPtr = if isB: dstB else: dstA
    let wPtr = if isB: wB else: wA
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let w = cast[ptr UncheckedArray[uint8]](wPtr)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let wBase = int64(row) * int64(nCols) * 2'i64
    var acc = 0.0'f32
    var c = tid * 4'i32
    while c < nCols:
      var x0, x1, x2, x3: cfloat
      loadX4(x, c, x0, x1, x2, x3)
      let bo = wBase + int64(c) * 2'i64
      let ua = hippoLoadU32(addr w[bo])
      let ub = hippoLoadU32(addr w[bo + 4'i64])
      acc = hippoFmaf(cast[cfloat](ua shl 16'u32), x0, acc)
      acc = hippoFmaf(cast[cfloat](ua and 0xFFFF0000'u32), x1, acc)
      acc = hippoFmaf(cast[cfloat](ub shl 16'u32), x2, acc)
      acc = hippoFmaf(cast[cfloat](ub and 0xFFFF0000'u32), x3, acc)
      c = c + GpuBlockSize.cint * 4'i32
    let wSum = warpReduceSum(acc)
    if lane == 0'i32:
      sWarp[warpId] = wSum
    hippoSyncthreads()
    if warpId == 0'i32:
      var v = if lane < GpuWarpsPerBlock.cint: sWarp[lane] else: 0.0'f32
      v = warpReduceSum(v)
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](dstPtr)[row] = v

  proc linearDualBf16SmallRowTile4Kernel(dstA, dstB, xData: ptr cfloat, wA, wB: ptr uint8,
                                         nCols, nRowsA, nRowsB, seqLen: cint) {.hippoGlobal.} =
    ## Fused multi-token (up to 4 tok/tile) 8-warp/row dual BF16 GEMM reusing weights across tokens.
    var sWarp {.hippoShared.}: array[PrefillTileT * GpuWarpsPerBlock, cfloat]
    let bx = cint(blockIdx.x)
    let isB = bx >= nRowsA
    let row = if isB: bx - nRowsA else: bx
    let nRows = if isB: nRowsB else: nRowsA
    if row >= nRows:
      return
    let dst = cast[ptr UncheckedArray[cfloat]](if isB: dstB else: dstA)
    let w = cast[ptr UncheckedArray[uint8]](if isB: wB else: wA)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let wBase = int64(row) * int64(nCols) * 2'i64
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var c = tid * 4'i32
    while c < nCols:
      let bo = wBase + int64(c) * 2'i64
      let ua = hippoLoadU32(addr w[bo])
      let ub = hippoLoadU32(addr w[bo + 4'i64])
      let w0 = cast[cfloat](ua shl 16'u32)
      let w1 = cast[cfloat](ua and 0xFFFF0000'u32)
      let w2 = cast[cfloat](ub shl 16'u32)
      let w3 = cast[cfloat](ub and 0xFFFF0000'u32)
      template accTok(tIdx: cint, accVar: var cfloat) =
        var x0, x1, x2, x3: cfloat
        loadX4(x, (tokBase + tIdx) * nCols + c, x0, x1, x2, x3)
        accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accVar))))
      if nTok > 0'i32: accTok(0'i32, a0)
      if nTok > 1'i32: accTok(1'i32, a1)
      if nTok > 2'i32: accTok(2'i32, a2)
      if nTok > 3'i32: accTok(3'i32, a3)
      c = c + GpuBlockSize.cint * 4'i32
    let s0 = warpReduceSum(a0)
    let s1 = warpReduceSum(a1)
    let s2 = warpReduceSum(a2)
    let s3 = warpReduceSum(a3)
    if lane == 0'i32:
      sWarp[warpId] = s0
      sWarp[GpuWarpsPerBlock.cint + warpId] = s1
      sWarp[2'i32 * GpuWarpsPerBlock.cint + warpId] = s2
      sWarp[3'i32 * GpuWarpsPerBlock.cint + warpId] = s3
    hippoSyncthreads()
    if warpId < nTok:
      var v = if lane < GpuWarpsPerBlock.cint: sWarp[warpId * GpuWarpsPerBlock.cint + lane] else: 0.0'f32
      v = warpReduceSum(v)
      if lane == 0'i32:
        dst[(tokBase + warpId) * nRows + row] = v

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
  var gAcc = 0.0'f32
  var uAcc = 0.0'f32
  q4kDualRowDot(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    dst[tok * nRows + row] = (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc fusedGateUpSiluQ6KKernel(dstData, xData: ptr cfloat,
                              gateW, upW: ptr uint8,
                              nCols, nRows: cint) {.hippoGlobal.} =
  ## Fused Q6_K Gate+Up+SiLU reading activation x once via q6kDualRowDot.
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
  let rowBase = int64(row) * int64(nBlocks) * 210'i64
  var gAcc = 0.0'f32
  var uAcc = 0.0'f32
  q6kDualRowDot(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    dst[tok * nRows + row] = (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

template defineFusedGateUpSiluKernel(procName: untyped, blockElems: static int,
                                     blockBytes: static int, dotExpr: untyped) =
  proc procName(dstData, xData: ptr cfloat,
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
    let nBlocks = nCols div blockElems.cint
    let rowBase = int64(row) * int64(nBlocks) * int64(blockBytes)
    var gAcc = dotExpr(gw, xRow, rowBase, nBlocks, lane, laneStride)
    var uAcc = dotExpr(uw, xRow, rowBase, nBlocks, lane, laneStride)
    when HippoWarpSize >= 32:
      gAcc = warpReduceSum(gAcc)
      uAcc = warpReduceSum(uAcc)
    if lane == 0'i32:
      dst[tok * nRows + row] = (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc fusedGateUpSiluQ5KKernel(dstData, xData: ptr cfloat,
                              gateW, upW: ptr uint8,
                              nCols, nRows: cint) {.hippoGlobal.} =
  ## Fused Q5_K Gate+Up+SiLU reading activation x once via q5kDualRowDot.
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
  let rowBase = int64(row) * int64(nBlocks) * 176'i64
  var gAcc = 0.0'f32
  var uAcc = 0.0'f32
  q5kDualRowDot(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    dst[tok * nRows + row] = (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc fusedGateUpSiluIQ4XSKernel(dstData, xData: ptr cfloat,
                                gateW, upW: ptr uint8,
                                nCols, nRows: cint) {.hippoGlobal.} =
  ## Fused IQ4_XS Gate+Up+SiLU reading activation x once via iq4xsDualRowDot.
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
  let rowBase = int64(row) * int64(nBlocks) * 136'i64
  var gAcc = 0.0'f32
  var uAcc = 0.0'f32
  iq4xsDualRowDot(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    dst[tok * nRows + row] = (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

defineFusedGateUpSiluKernel(fusedGateUpSiluQ8_0Kernel, 32, 34, q8_0RowDot)

# ---------------------------------------------------------------------------
# Weight-reusing 8-token tiled prefill GEMM kernels (8x fewer weight loads!)
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  proc linearQ6KSmallRowKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                               nCols, nRows: cint) {.hippoGlobal.} =
    ## 1 block (256 threads = 8 warps) per row Q6_K GEMV for small-nRows matrices (e.g. HC/SSM Q6_K).
    var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
    let row = cint(blockIdx.x)
    let tok = cint(blockIdx.y)
    let tid = int(threadIdx.x)
    let warpId = cint(tid shr 5)
    let lane = cint(tid and 31)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let nBlocks = nCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 210'i64
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let nPairs = nBlocks and (not 1'i32)
    var acc = 0.0'f32
    var blkIdx = warpId * 2'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let bs = rowBase + int64(curBlk) * 210'i64
      let xb = curBlk * 256'i32 + half * 128'i32 + lOff
      let ql0w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + lOff)])
      let ql1w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + 32'i32 + lOff)])
      let qhw = hippoLoadU32(addr w[bs + 128'i64 + int64(half * 32'i32 + lOff)])
      let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
      let sc0 = cfloat(cast[int8](w[scBase]))
      let sc1 = cfloat(cast[int8](w[scBase + 2]))
      let sc2 = cfloat(cast[int8](w[scBase + 4]))
      let sc3 = cfloat(cast[int8](w[scBase + 6]))
      let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
      var sum0 = 0.0'f32; var sum1 = 0.0'f32; var sum2 = 0.0'f32; var sum3 = 0.0'f32
      var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 32'i32, x4, x5, x6, x7)
      loadX4(xRow, xb + 64'i32, x8, x9, x10, x11)
      loadX4(xRow, xb + 96'i32, x12, x13, x14, x15)
      template q6SAcc(shExpr: uint32, xa, xb2, xc, xd: cfloat) =
        let a0 = (ql0w shr shExpr) and 0xFF'u32
        let a1 = (ql1w shr shExpr) and 0xFF'u32
        let ah = (qhw shr shExpr) and 0xFF'u32
        sum0 = hippoFmaf(cfloat(cint((a0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32), xa, sum0)
        sum1 = hippoFmaf(cfloat(cint((a1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32), xb2, sum1)
        sum2 = hippoFmaf(cfloat(cint((a0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32), xc, sum2)
        sum3 = hippoFmaf(cfloat(cint((a1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32), xd, sum3)
      q6SAcc(0'u32, x0, x4, x8, x12)
      q6SAcc(8'u32, x1, x5, x9, x13)
      q6SAcc(16'u32, x2, x6, x10, x14)
      q6SAcc(24'u32, x3, x7, x11, x15)
      let blkDot = hippoFmaf(sc0, sum0, hippoFmaf(sc1, sum1, hippoFmaf(sc2, sum2, sc3 * sum3)))
      acc = hippoFmaf(dScale, blkDot, acc)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32
    sdata[tid] = acc
    hippoSyncthreads()
    blockReduceSumShared(sdata, tid, GpuBlockSize)
    if tid == 0:
      cast[ptr UncheckedArray[cfloat]](dstData)[tok * nRows + row] = sdata[0]

  template forTile4(nTokExpr: cint, a0, a1, a2, a3: var cfloat, body: untyped) =
    ## Unrolled 4-token tile helper keeping all 4 accumulators strictly in VGPRs (zero scratch spill).
    block:
      if nTokExpr > 0'i32:
        let t {.inject.} = 0'i32
        template accVar: var cfloat {.inject.} = a0
        body
      if nTokExpr > 1'i32:
        let t {.inject.} = 1'i32
        template accVar: var cfloat {.inject.} = a1
        body
      if nTokExpr > 2'i32:
        let t {.inject.} = 2'i32
        template accVar: var cfloat {.inject.} = a2
        body
      if nTokExpr > 3'i32:
        let t {.inject.} = 3'i32
        template accVar: var cfloat {.inject.} = a3
        body

  template forTile8(nTokExpr: cint,
                    a0, a1, a2, a3, a4, a5, a6, a7: var cfloat, body: untyped) =
    ## Unrolled 8-token tile helper keeping all 8 accumulators strictly in VGPRs (zero scratch spill).
    block:
      if nTokExpr > 0'i32:
        let t {.inject.} = 0'i32
        template accVar: var cfloat {.inject.} = a0
        body
      if nTokExpr > 1'i32:
        let t {.inject.} = 1'i32
        template accVar: var cfloat {.inject.} = a1
        body
      if nTokExpr > 2'i32:
        let t {.inject.} = 2'i32
        template accVar: var cfloat {.inject.} = a2
        body
      if nTokExpr > 3'i32:
        let t {.inject.} = 3'i32
        template accVar: var cfloat {.inject.} = a3
        body
      if nTokExpr > 4'i32:
        let t {.inject.} = 4'i32
        template accVar: var cfloat {.inject.} = a4
        body
      if nTokExpr > 5'i32:
        let t {.inject.} = 5'i32
        template accVar: var cfloat {.inject.} = a5
        body
      if nTokExpr > 6'i32:
        let t {.inject.} = 6'i32
        template accVar: var cfloat {.inject.} = a6
        body
      if nTokExpr > 7'i32:
        let t {.inject.} = 7'i32
        template accVar: var cfloat {.inject.} = a7
        body

  template forTileN(tileT: static int, nTokExpr: cint,
                    a0, a1, a2, a3, a4, a5, a6, a7: var cfloat, body: untyped) =
    ## Dispatch static 4-token or 8-token unrolled tile loop.
    when tileT == 4:
      forTile4(nTokExpr, a0, a1, a2, a3, body)
    else:
      forTile8(nTokExpr, a0, a1, a2, a3, a4, a5, a6, a7, body)

  template defineLinearQ4KTiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Tiled Q4_K GEMM (2 super-blocks/iter; Tile4 uses 16B-aligned LDS sX + U64 + pre-dequantized w0..w15).
      when tileT == 4:
        var sX {.hippoShared.}: array[4 * 544, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      when tileT != 4:
        if row >= nRows:
          return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 144'i64
      let blkPar = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let subLane2 = lane and 3'i32
      let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
      let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
      let nPairs = nBlocks and (not 1'i32)

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32

      when tileT == 4:
        let loadTok = tid shr 6'i32
        let loadOff0 = (tid and 63'i32) * 4'i32
        let loadOff1 = loadOff0 + 256'i32
        let dstL0 = loadTok * 544'i32 + loadOff0 + (loadOff0 shr 6'i32) * 4'i32
        let dstL1 = loadTok * 544'i32 + loadOff1 + (loadOff1 shr 6'i32) * 4'i32
        let xLdsOff = blkPar * 272'i32 + sub2 * 68'i32 + subLane2 * 8'i32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        when tileT == 4:
          if loadTok < nTok:
            let xBase = (tokBase + loadTok) * nCols + blkIdx * 256'i32
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            loadX4(x, xBase + loadOff0, v0, v1, v2, v3)
            loadX4(x, xBase + loadOff1, v4, v5, v6, v7)
            sX[dstL0 + 0'i32] = v0; sX[dstL0 + 1'i32] = v1; sX[dstL0 + 2'i32] = v2; sX[dstL0 + 3'i32] = v3
            sX[dstL1 + 0'i32] = v4; sX[dstL1 + 1'i32] = v5; sX[dstL1 + 2'i32] = v6; sX[dstL1 + 3'i32] = v7
          hippoSyncthreads()
          if row < nRows:
            let curBlk = blkIdx + blkPar
            let bs = rowBase + int64(curBlk) * 144'i64
            when declared(hippoLoadU64):
              let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
              let q64 = hippoLoadU64(addr w[bs + 16'i64 + int64(qOff2)])
              let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
              let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
              let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
            else:
              let ddm = hippoLoadU32(addr w[bs])
              let sw0 = hippoLoadU32(addr w[bs + 4'i64])
              let sw1 = hippoLoadU32(addr w[bs + 8'i64])
              let sw2 = hippoLoadU32(addr w[bs + 12'i64])
              let qa = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff2)])
              let qb = hippoLoadU32(addr w[bs + 20'i64 + int64(qOff2)])
            let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(ddm shr 16))
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
            let d0 = dAll * cfloat(sc0); let m0 = -dMin * cfloat(mn0)
            let d1 = dAll * cfloat(sc1); let m1 = -dMin * cfloat(mn1)
            let w0 = hippoFmaf(d0, cfloat(qa and 0x0F'u32), m0)
            let w1 = hippoFmaf(d0, cfloat((qa shr 8'u32) and 0x0F'u32), m0)
            let w2 = hippoFmaf(d0, cfloat((qa shr 16'u32) and 0x0F'u32), m0)
            let w3 = hippoFmaf(d0, cfloat((qa shr 24'u32) and 0x0F'u32), m0)
            let w4 = hippoFmaf(d0, cfloat(qb and 0x0F'u32), m0)
            let w5 = hippoFmaf(d0, cfloat((qb shr 8'u32) and 0x0F'u32), m0)
            let w6 = hippoFmaf(d0, cfloat((qb shr 16'u32) and 0x0F'u32), m0)
            let w7 = hippoFmaf(d0, cfloat((qb shr 24'u32) and 0x0F'u32), m0)
            let w8  = hippoFmaf(d1, cfloat((qa shr 4'u32) and 0x0F'u32), m1)
            let w9  = hippoFmaf(d1, cfloat((qa shr 12'u32) and 0x0F'u32), m1)
            let w10 = hippoFmaf(d1, cfloat((qa shr 20'u32) and 0x0F'u32), m1)
            let w11 = hippoFmaf(d1, cfloat(qa shr 28'u32), m1)
            let w12 = hippoFmaf(d1, cfloat((qb shr 4'u32) and 0x0F'u32), m1)
            let w13 = hippoFmaf(d1, cfloat((qb shr 12'u32) and 0x0F'u32), m1)
            let w14 = hippoFmaf(d1, cfloat((qb shr 20'u32) and 0x0F'u32), m1)
            let w15 = hippoFmaf(d1, cfloat(qb shr 28'u32), m1)
            forTile4(nTok, a0, a1, a2, a3):
              let lb = t * 544'i32 + xLdsOff
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(sX, lb, x0, x1, x2, x3)
              loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
              var tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                        hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
              loadX4(sX, lb + 32'i32, x0, x1, x2, x3)
              loadX4(sX, lb + 36'i32, x4, x5, x6, x7)
              accVar = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3,
                       hippoFmaf(w12, x4, hippoFmaf(w13, x5, hippoFmaf(w14, x6, hippoFmaf(w15, x7, tmp))))))))
          hippoSyncthreads()
        else:
          let curBlk = blkIdx + blkPar
          let bs = rowBase + int64(curBlk) * 144'i64
          let xb = curBlk * 256'i32 + xOff2
          let ddm = hippoLoadU32(addr w[bs])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, hippoLoadU32(addr w[bs + 4'i64]),
                                 hippoLoadU32(addr w[bs + 8'i64]),
                                 hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
          let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
          let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
          let qa = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff2)])
          let qb = hippoLoadU32(addr w[bs + 20'i64 + int64(qOff2)])
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + xb
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                      hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                      hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                      hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                      hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                      hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                      hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
            loadX4(x, tb + 32'i32, x0, x1, x2, x3)
            loadX4(x, tb + 36'i32, x4, x5, x6, x7)
            let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x0,
                      hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x1,
                      hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x2,
                      hippoFmaf(cfloat(qa shr 28'u32), x3,
                      hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x4,
                      hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x5,
                      hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x6, cfloat(qb shr 28'u32) * x7)))))))
            accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))
        blkIdx = blkIdx + 2'i32

      when tileT == 4:
        if row >= nRows:
          return

      if blkIdx < nBlocks:
        let sub = lane shr 3'i32
        let subLane = lane and 7'i32
        let qOff = sub * 32'i32 + subLane * 4'i32
        let xOff = sub * 64'i32 + subLane * 4'i32
        let bs = rowBase + int64(blkIdx) * 144'i64
        let xb = blkIdx * 256'i32 + xOff
        let ddm = hippoLoadU32(addr w[bs])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub, hippoLoadU32(addr w[bs + 4'i64]),
                               hippoLoadU32(addr w[bs + 8'i64]),
                               hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        let q4 = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff)])
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          loadX4(x, tb + 32'i32, x4, x5, x6, x7)
          let xLo = (x0 + x1) + (x2 + x3)
          let xHi = (x4 + x5) + (x6 + x7)
          let sLo = hippoFmaf(cfloat(q4 and 0x0F'u32), x0,
                    hippoFmaf(cfloat((q4 shr 8'u32) and 0x0F'u32), x1,
                    hippoFmaf(cfloat((q4 shr 16'u32) and 0x0F'u32), x2, cfloat((q4 shr 24'u32) and 0x0F'u32) * x3)))
          let sHi = hippoFmaf(cfloat((q4 shr 4'u32) and 0x0F'u32), x4,
                    hippoFmaf(cfloat((q4 shr 12'u32) and 0x0F'u32), x5,
                    hippoFmaf(cfloat((q4 shr 20'u32) and 0x0F'u32), x6, cfloat(q4 shr 28'u32) * x7)))
          accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))

      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  defineLinearQ4KTiledKernel(linearQ4KPrefillKernel, PrefillTileT)
  defineLinearQ4KTiledKernel(linearQ4KTile8Kernel, PrefillTileT8)

  template defineLinearQ6KTiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Tiled Q6_K GEMM reusing each weight block across up to tileT tokens.
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 210'i64
      let half = lane shr 4'i32
      let sub = (lane shr 3'i32) and 1'i32
      let blkPar = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      let nPairs = nBlocks and (not 1'i32)

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        let ql0w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + lOff)])
        let ql1w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + 32'i32 + lOff)])
        let qhw = hippoLoadU32(addr w[bs + 128'i64 + int64(half * 32'i32 + lOff)])
        let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
        let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
        let s0 = dScale * cfloat(cast[int8](w[scBase]))
        let s1 = dScale * cfloat(cast[int8](w[scBase + 2]))
        let s2 = dScale * cfloat(cast[int8](w[scBase + 4]))
        let s3 = dScale * cfloat(cast[int8](w[scBase + 6]))

        var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
        template decQ6(shExpr: uint32, o0, o1, o2, o3: var cfloat) =
          let q0 = (ql0w shr shExpr) and 0xFF'u32
          let q1 = (ql1w shr shExpr) and 0xFF'u32
          let ah = (qhw shr shExpr) and 0xFF'u32
          o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
          o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
        decQ6(0'u32, w0, w4, w8, w12)
        decQ6(8'u32, w1, w5, w9, w13)
        decQ6(16'u32, w2, w6, w10, w14)
        decQ6(24'u32, w3, w7, w11, w15)

        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3: cfloat
          var tmp = accVar
          loadX4(x, tb, x0, x1, x2, x3)
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          loadX4(x, tb + 32'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
          loadX4(x, tb + 64'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
          loadX4(x, tb + 96'i32, x0, x1, x2, x3)
          accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 210'i64
        let eb = blkIdx * 256'i32
        let ql = cast[ptr UncheckedArray[uint8]](addr w[bs])
        let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 128])
        let sc = cast[ptr UncheckedArray[int8]](addr w[bs + 192])
        let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
        let isOff = lane shr 4'i32
        for h2 in 0'i32 .. 1'i32:
          let qlBase = h2 * 64'i32
          let qhBase = h2 * 32'i32
          let scBase = h2 * 8'i32
          let xBase = eb + h2 * 128'i32 + lane
          let ql0 = ql[qlBase + lane]
          let ql1 = ql[qlBase + 32'i32 + lane]
          let qhb = qh[qhBase + lane]
          let w0 = dScale * cfloat(sc[scBase + isOff]) *
            cfloat(cint((ql0 and 0x0F'u8) or (((qhb shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32)
          let w1 = dScale * cfloat(sc[scBase + isOff + 2'i32]) *
            cfloat(cint((ql1 and 0x0F'u8) or (((qhb shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32)
          let w2 = dScale * cfloat(sc[scBase + isOff + 4'i32]) *
            cfloat(cint((ql0 shr 4'u8) or (((qhb shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32)
          let w3 = dScale * cfloat(sc[scBase + isOff + 6'i32]) *
            cfloat(cint((ql1 shr 4'u8) or (((qhb shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32)
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + xBase
            var tmp = accVar
            tmp = hippoFmaf(w0, x[tb], tmp)
            tmp = hippoFmaf(w1, x[tb + 32'i32], tmp)
            tmp = hippoFmaf(w2, x[tb + 64'i32], tmp)
            accVar = hippoFmaf(w3, x[tb + 96'i32], tmp)

      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  defineLinearQ6KTiledKernel(linearQ6KPrefillKernel, PrefillTileT)
  defineLinearQ6KTiledKernel(linearQ6KTile8Kernel, PrefillTileT8)

  template q6kTile4_2RowBody(dst, x: ptr UncheckedArray[cfloat], w: ptr UncheckedArray[uint8],
                             row0, nRows, nCols, tokBase, nTok, lane: cint) =
    let row1 = row0 + 1'i32
    let hasR1 = row1 < nRows
    let nBlocks = nCols div 256'i32
    let rowBytes = int64(nBlocks) * 210'i64
    let rb0 = int64(row0) * rowBytes
    let rb1 = if hasR1: int64(row1) * rowBytes else: rb0
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let nPairs = nBlocks and (not 1'i32)
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32

    template doQ6Half(xbCur, offA, offB: cint,
                      w0, w1, w2, w3, w4, w5, w6, w7,
                      v0, v1, v2, v3, v4, v5, v6, v7: cfloat) =
      block:
        template fmaTokHalf(tOff: cint, accA, accB: var cfloat) =
          block:
            let tb = (tokBase + tOff) * nCols + xbCur
            var x0, x1, x2, x3: cfloat
            loadX4(x, tb + offA, x0, x1, x2, x3)
            accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accA))))
            accB = hippoFmaf(v0, x0, hippoFmaf(v1, x1, hippoFmaf(v2, x2, hippoFmaf(v3, x3, accB))))
            loadX4(x, tb + offB, x0, x1, x2, x3)
            accA = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accA))))
            accB = hippoFmaf(v4, x0, hippoFmaf(v5, x1, hippoFmaf(v6, x2, hippoFmaf(v7, x3, accB))))
        if nTok == 4'i32:
          fmaTokHalf(0'i32, a0, b0)
          fmaTokHalf(1'i32, a1, b1)
          fmaTokHalf(2'i32, a2, b2)
          fmaTokHalf(3'i32, a3, b3)
        else:
          fmaTokHalf(0'i32, a0, b0)
          if nTok > 1'i32:
            fmaTokHalf(1'i32, a1, b1)
          if nTok > 2'i32:
            fmaTokHalf(2'i32, a2, b2)

    var blkIdx = 0'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let blkOff = int64(curBlk) * 210'i64
      let xb = curBlk * 256'i32 + half * 128'i32 + lOff
      let bs0 = rb0 + blkOff
      let bs1 = rb1 + blkOff
      let ql0_0 = hippoLoadU32(addr w[bs0 + int64(half * 64'i32 + lOff)])
      let ql1_0 = hippoLoadU32(addr w[bs0 + int64(half * 64'i32 + 32'i32 + lOff)])
      let qh_0 = hippoLoadU32(addr w[bs0 + 128'i64 + int64(half * 32'i32 + lOff)])
      let d0 = hippoHalfToFloat(uint16(w[bs0 + 208]) or (uint16(w[bs0 + 209]) shl 8))
      let scB0 = bs0 + 192'i64 + int64(half * 8'i32 + sub)
      let ql0_1 = hippoLoadU32(addr w[bs1 + int64(half * 64'i32 + lOff)])
      let ql1_1 = hippoLoadU32(addr w[bs1 + int64(half * 64'i32 + 32'i32 + lOff)])
      let qh_1 = hippoLoadU32(addr w[bs1 + 128'i64 + int64(half * 32'i32 + lOff)])
      let d1 = hippoHalfToFloat(uint16(w[bs1 + 208]) or (uint16(w[bs1 + 209]) shl 8))
      let scB1 = bs1 + 192'i64 + int64(half * 8'i32 + sub)

      # Split-half pre-dequantization keeps peak live weights at 16 VGPRs (vs 32) for higher occupancy.
      let s00 = d0 * cfloat(cast[int8](w[scB0]))
      let s02 = d0 * cfloat(cast[int8](w[scB0 + 4]))
      let s10 = d1 * cfloat(cast[int8](w[scB1]))
      let s12 = d1 * cfloat(cast[int8](w[scB1 + 4]))
      template decQ6Half0(qlW, qhW: uint32, sa, sb: cfloat, u0, u1, u2, u3, u4, u5, u6, u7: var cfloat) =
        block:
          template g2(sh: uint32, oa, ob: var cfloat) =
            let q = (qlW shr sh) and 0xFF'u32
            let ah = (qhW shr sh) and 0xFF'u32
            oa = sa * cfloat(cint((q and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
            ob = sb * cfloat(cint((q shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
          g2(0'u32, u0, u4); g2(8'u32, u1, u5); g2(16'u32, u2, u6); g2(24'u32, u3, u7)
      var w0, w1, w2, w3, w4, w5, w6, w7: cfloat
      var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
      decQ6Half0(ql0_0, qh_0, s00, s02, w0, w1, w2, w3, w4, w5, w6, w7)
      decQ6Half0(ql0_1, qh_1, s10, s12, v0, v1, v2, v3, v4, v5, v6, v7)
      doQ6Half(xb, 0'i32, 64'i32, w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7)

      let s01 = d0 * cfloat(cast[int8](w[scB0 + 2]))
      let s03 = d0 * cfloat(cast[int8](w[scB0 + 6]))
      let s11 = d1 * cfloat(cast[int8](w[scB1 + 2]))
      let s13 = d1 * cfloat(cast[int8](w[scB1 + 6]))
      template decQ6Half1(qlW, qhW: uint32, sa, sb: cfloat, u0, u1, u2, u3, u4, u5, u6, u7: var cfloat) =
        block:
          template g2(sh: uint32, oa, ob: var cfloat) =
            let q = (qlW shr sh) and 0xFF'u32
            let ah = (qhW shr sh) and 0xFF'u32
            oa = sa * cfloat(cint((q and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
            ob = sb * cfloat(cint((q shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
          g2(0'u32, u0, u4); g2(8'u32, u1, u5); g2(16'u32, u2, u6); g2(24'u32, u3, u7)
      decQ6Half1(ql1_0, qh_0, s01, s03, w0, w1, w2, w3, w4, w5, w6, w7)
      decQ6Half1(ql1_1, qh_1, s11, s13, v0, v1, v2, v3, v4, v5, v6, v7)
      doQ6Half(xb, 32'i32, 96'i32, w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7)
      blkIdx = blkIdx + 2'i32

    if blkIdx < nBlocks:
      let blkOff = int64(blkIdx) * 210'i64
      let eb = blkIdx * 256'i32
      let isOff = lane shr 4'i32
      template doRemRowQ6(rb: int64, r0, r1, r2, r3: var cfloat) =
        block:
          let bs = rb + blkOff
          let ql = cast[ptr UncheckedArray[uint8]](addr w[bs])
          let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 128])
          let sc = cast[ptr UncheckedArray[int8]](addr w[bs + 192])
          let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
          for h2 in 0'i32 .. 1'i32:
            let qlBase = h2 * 64'i32
            let qhBase = h2 * 32'i32
            let scBase = h2 * 8'i32
            let xBase = eb + h2 * 128'i32 + lane
            let ql0 = ql[qlBase + lane]
            let ql1 = ql[qlBase + 32'i32 + lane]
            let qhb = qh[qhBase + lane]
            let w0 = dScale * cfloat(sc[scBase + isOff]) *
              cfloat(cint((ql0 and 0x0F'u8) or (((qhb shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32)
            let w1 = dScale * cfloat(sc[scBase + isOff + 2'i32]) *
              cfloat(cint((ql1 and 0x0F'u8) or (((qhb shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32)
            let w2 = dScale * cfloat(sc[scBase + isOff + 4'i32]) *
              cfloat(cint((ql0 shr 4'u8) or (((qhb shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32)
            let w3 = dScale * cfloat(sc[scBase + isOff + 6'i32]) *
              cfloat(cint((ql1 shr 4'u8) or (((qhb shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32)
            template remTok(tOff: cint, accVar: var cfloat) =
              let tb = (tokBase + tOff) * nCols + xBase
              accVar = hippoFmaf(w3, x[tb + 96'i32],
                       hippoFmaf(w2, x[tb + 64'i32],
                       hippoFmaf(w1, x[tb + 32'i32], hippoFmaf(w0, x[tb], accVar))))
            remTok(0'i32, r0)
            if nTok > 1'i32: remTok(1'i32, r1)
            if nTok > 2'i32: remTok(2'i32, r2)
            if nTok > 3'i32: remTok(3'i32, r3)
      doRemRowQ6(rb0, a0, a1, a2, a3)
      if hasR1:
        doRemRowQ6(rb1, b0, b1, b2, b3)

    template emitTokQ6_2R(tOff: cint, av, bv: cfloat) =
      let ra = warpReduceSum(av)
      let rb = warpReduceSum(bv)
      if lane == 0'i32:
        dst[(tokBase + tOff) * nRows + row0] = ra
        if hasR1:
          dst[(tokBase + tOff) * nRows + row1] = rb
    emitTokQ6_2R(0'i32, a0, b0)
    if nTok > 1'i32: emitTokQ6_2R(1'i32, a1, b1)
    if nTok > 2'i32: emitTokQ6_2R(2'i32, a2, b2)
    if nTok > 3'i32: emitTokQ6_2R(3'i32, a3, b3)

  proc linearQ6KPrefill2RowKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 2-rows-per-warp Q6_K Tile4 GEMM (halves x loads with zero LDS/sync; fast path for nTok==4).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= nRows:
      return
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    q6kTile4_2RowBody(dst, x, w, row0, nRows, nCols, tokBase, nTok, lane)

  proc linearQ6KTile4_1RPreDeq64TKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                        nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 64-thread (2 warps/block) 1-row/warp Q6_K Tile4 GEMM for mid-sized nRows (1024..3072) at B=2..3.
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * 2'i32 + warpId
    if row >= nRows:
      return
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let nBlocks = nCols div 256'i32
    let rb = int64(row) * int64(nBlocks) * 210'i64
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let bs = rb + int64(curBlk) * 210'i64
      let xb = curBlk * 256'i32 + half * 128'i32 + lOff
      let ql0 = hippoLoadU32(addr w[bs + int64(half * 64'i32 + lOff)])
      let ql1 = hippoLoadU32(addr w[bs + int64(half * 64'i32 + 32'i32 + lOff)])
      let qh = hippoLoadU32(addr w[bs + 128'i64 + int64(half * 32'i32 + lOff)])
      let d0 = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
      let scB = bs + 192'i64 + int64(half * 8'i32 + sub)
      let s0 = d0 * cfloat(cast[int8](w[scB])); let s1 = d0 * cfloat(cast[int8](w[scB + 2]))
      let s2 = d0 * cfloat(cast[int8](w[scB + 4])); let s3 = d0 * cfloat(cast[int8](w[scB + 6]))
      var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
      template decAll(sh: uint32, o0, o1, o2, o3: var cfloat) =
        let q0 = (ql0 shr sh) and 0xFF'u32; let q1 = (ql1 shr sh) and 0xFF'u32; let ah = (qh shr sh) and 0xFF'u32
        o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
        o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
        o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
        o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
      decAll(0'u32, w0, w4, w8, w12); decAll(8'u32, w1, w5, w9, w13)
      decAll(16'u32, w2, w6, w10, w14); decAll(24'u32, w3, w7, w11, w15)
      template ft1(tOff: cint, acc: var cfloat) =
        block:
          let tb = (tokBase + tOff) * nCols + xb
          var x0, x1, x2, x3: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          acc = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, acc))))
          loadX4(x, tb + 32'i32, x0, x1, x2, x3)
          acc = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, acc))))
          loadX4(x, tb + 64'i32, x0, x1, x2, x3)
          acc = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, acc))))
          loadX4(x, tb + 96'i32, x0, x1, x2, x3)
          acc = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, acc))))
      if nTok == 4'i32: ft1(0'i32, a0); ft1(1'i32, a1); ft1(2'i32, a2); ft1(3'i32, a3)
      elif nTok == 2'i32: ft1(0'i32, a0); ft1(1'i32, a1)
      elif nTok == 3'i32: ft1(0'i32, a0); ft1(1'i32, a1); ft1(2'i32, a2)
      else: ft1(0'i32, a0)
      blkIdx = blkIdx + 2'i32
    template emit1(tOff: cint, av: cfloat) =
      let r = warpReduceSum(av)
      if lane == 0'i32: dst[(tokBase + tOff) * nRows + row] = r
    emit1(0'i32, a0)
    if nTok > 1'i32: emit1(1'i32, a1)
    if nTok > 2'i32: emit1(2'i32, a2)
    if nTok > 3'i32: emit1(3'i32, a3)

  proc linearQ6KTile4_2RKw2_64TKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                      nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 64-thread (2 warps K-split x 2 rows/block) Q6_K Tile4 GEMM for mid-sized nRows (1024..3072) at B=4.
    var sWarp {.hippoShared.}: array[16, cfloat]
    let tid = cint(threadIdx.x)
    let kw = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = cint(blockIdx.x) * 2'i32
    if row0 >= nRows:
      return
    let row1 = row0 + 1'i32
    let hasR1 = row1 < nRows
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let nBlocks = nCols div 256'i32
    let rowBytes = int64(nBlocks) * 210'i64
    let rb0 = int64(row0) * rowBytes
    let rb1 = if hasR1: int64(row1) * rowBytes else: rb0
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
    template doH(xbCur, oA, oB: cint,
                 w0, w1, w2, w3, w4, w5, w6, w7,
                 v0, v1, v2, v3, v4, v5, v6, v7: cfloat) =
      block:
        template ft(tOff: cint, accA, accB: var cfloat) =
          block:
            let tb = (tokBase + tOff) * nCols + xbCur
            var x0, x1, x2, x3: cfloat
            loadX4(x, tb + oA, x0, x1, x2, x3)
            accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accA))))
            accB = hippoFmaf(v0, x0, hippoFmaf(v1, x1, hippoFmaf(v2, x2, hippoFmaf(v3, x3, accB))))
            loadX4(x, tb + oB, x0, x1, x2, x3)
            accA = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accA))))
            accB = hippoFmaf(v4, x0, hippoFmaf(v5, x1, hippoFmaf(v6, x2, hippoFmaf(v7, x3, accB))))
        if nTok == 4'i32: ft(0'i32, a0, b0); ft(1'i32, a1, b1); ft(2'i32, a2, b2); ft(3'i32, a3, b3)
        elif nTok == 2'i32: ft(0'i32, a0, b0); ft(1'i32, a1, b1)
        elif nTok == 3'i32: ft(0'i32, a0, b0); ft(1'i32, a1, b1); ft(2'i32, a2, b2)
        else: ft(0'i32, a0, b0)
    var blkIdx = kw * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let blkOff = int64(curBlk) * 210'i64
      let xb = curBlk * 256'i32 + half * 128'i32 + lOff
      let bs0 = rb0 + blkOff; let bs1 = rb1 + blkOff
      let ql0_0 = hippoLoadU32(addr w[bs0 + int64(half * 64'i32 + lOff)])
      let ql1_0 = hippoLoadU32(addr w[bs0 + int64(half * 64'i32 + 32'i32 + lOff)])
      let qh_0 = hippoLoadU32(addr w[bs0 + 128'i64 + int64(half * 32'i32 + lOff)])
      let d0 = hippoHalfToFloat(uint16(w[bs0 + 208]) or (uint16(w[bs0 + 209]) shl 8))
      let scB0 = bs0 + 192'i64 + int64(half * 8'i32 + sub)
      let ql0_1 = hippoLoadU32(addr w[bs1 + int64(half * 64'i32 + lOff)])
      let ql1_1 = hippoLoadU32(addr w[bs1 + int64(half * 64'i32 + 32'i32 + lOff)])
      let qh_1 = hippoLoadU32(addr w[bs1 + 128'i64 + int64(half * 32'i32 + lOff)])
      let d1 = hippoHalfToFloat(uint16(w[bs1 + 208]) or (uint16(w[bs1 + 209]) shl 8))
      let scB1 = bs1 + 192'i64 + int64(half * 8'i32 + sub)
      let s00 = d0 * cfloat(cast[int8](w[scB0])); let s02 = d0 * cfloat(cast[int8](w[scB0 + 4]))
      let s10 = d1 * cfloat(cast[int8](w[scB1])); let s12 = d1 * cfloat(cast[int8](w[scB1 + 4]))
      var w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7: cfloat
      template dec0(qlW, qhW: uint32, sa, sb: cfloat, u0, u1, u2, u3, u4, u5, u6, u7: var cfloat) =
        block:
          template g2(sh: uint32, oa, ob: var cfloat) =
            let q = (qlW shr sh) and 0xFF'u32; let ah = (qhW shr sh) and 0xFF'u32
            oa = sa * cfloat(cint((q and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
            ob = sb * cfloat(cint((q shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
          g2(0'u32, u0, u4); g2(8'u32, u1, u5); g2(16'u32, u2, u6); g2(24'u32, u3, u7)
      dec0(ql0_0, qh_0, s00, s02, w0, w1, w2, w3, w4, w5, w6, w7)
      dec0(ql0_1, qh_1, s10, s12, v0, v1, v2, v3, v4, v5, v6, v7)
      doH(xb, 0'i32, 64'i32, w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7)
      let s01 = d0 * cfloat(cast[int8](w[scB0 + 2])); let s03 = d0 * cfloat(cast[int8](w[scB0 + 6]))
      let s11 = d1 * cfloat(cast[int8](w[scB1 + 2])); let s13 = d1 * cfloat(cast[int8](w[scB1 + 6]))
      template dec1(qlW, qhW: uint32, sa, sb: cfloat, u0, u1, u2, u3, u4, u5, u6, u7: var cfloat) =
        block:
          template g2(sh: uint32, oa, ob: var cfloat) =
            let q = (qlW shr sh) and 0xFF'u32; let ah = (qhW shr sh) and 0xFF'u32
            oa = sa * cfloat(cint((q and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
            ob = sb * cfloat(cint((q shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
          g2(0'u32, u0, u4); g2(8'u32, u1, u5); g2(16'u32, u2, u6); g2(24'u32, u3, u7)
      dec1(ql1_0, qh_0, s01, s03, w0, w1, w2, w3, w4, w5, w6, w7)
      dec1(ql1_1, qh_1, s11, s13, v0, v1, v2, v3, v4, v5, v6, v7)
      doH(xb, 32'i32, 96'i32, w0, w1, w2, w3, w4, w5, w6, w7, v0, v1, v2, v3, v4, v5, v6, v7)
      blkIdx = blkIdx + 4'i32
    let ra0 = warpReduceSum(a0); let rb0s = warpReduceSum(b0)
    let ra1 = if nTok > 1'i32: warpReduceSum(a1) else: 0.0'f32
    let rb1s = if nTok > 1'i32: warpReduceSum(b1) else: 0.0'f32
    let ra2 = if nTok > 2'i32: warpReduceSum(a2) else: 0.0'f32
    let rb2s = if nTok > 2'i32: warpReduceSum(b2) else: 0.0'f32
    let ra3 = if nTok > 3'i32: warpReduceSum(a3) else: 0.0'f32
    let rb3s = if nTok > 3'i32: warpReduceSum(b3) else: 0.0'f32
    if lane == 0'i32:
      let sBase = kw * 8'i32
      sWarp[sBase + 0'i32] = ra0; sWarp[sBase + 1'i32] = ra1; sWarp[sBase + 2'i32] = ra2; sWarp[sBase + 3'i32] = ra3
      sWarp[sBase + 4'i32] = rb0s; sWarp[sBase + 5'i32] = rb1s; sWarp[sBase + 6'i32] = rb2s; sWarp[sBase + 7'i32] = rb3s
    hippoSyncthreads()
    if kw == 0'i32 and lane < 8'i32:
      let isB = lane >= 4'i32
      let tOff = lane and 3'i32
      if tOff < nTok and (not isB or hasR1):
        dst[(tokBase + tOff) * nRows + (if isB: row1 else: row0)] = sWarp[lane] + sWarp[8'i32 + lane]

  proc linearQ6KSmallRowPrefillKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                      nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 1 block (8 warps) per row Q6_K tiled prefill GEMM for small-nRows matrices.
    var sWarp {.hippoShared.}: array[GpuWarpsPerBlock * PrefillTileT, cfloat]
    let row = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let tid = int(threadIdx.x)
    let warpId = cint(tid shr 5)
    let lane = cint(tid and 31)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let nBlocks = nCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 210'i64
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let nPairs = nBlocks and (not 1'i32)

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

    var blkIdx = warpId * 2'i32
    while blkIdx < nPairs:
      let curBlk = blkIdx + blkPar
      let bs = rowBase + int64(curBlk) * 210'i64
      let xb = curBlk * 256'i32 + half * 128'i32 + lOff
      let ql0w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + lOff)])
      let ql1w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + 32'i32 + lOff)])
      let qhw = hippoLoadU32(addr w[bs + 128'i64 + int64(half * 32'i32 + lOff)])
      let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
      let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
      let s0 = dScale * cfloat(cast[int8](w[scBase]))
      let s1 = dScale * cfloat(cast[int8](w[scBase + 2]))
      let s2 = dScale * cfloat(cast[int8](w[scBase + 4]))
      let s3 = dScale * cfloat(cast[int8](w[scBase + 6]))

      var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
      template decQ6S(shExpr: uint32, o0, o1, o2, o3: var cfloat) =
        let q0 = (ql0w shr shExpr) and 0xFF'u32
        let q1 = (ql1w shr shExpr) and 0xFF'u32
        let ah = (qhw shr shExpr) and 0xFF'u32
        o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
        o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
        o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
        o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
      decQ6S(0'u32, w0, w4, w8, w12)
      decQ6S(8'u32, w1, w5, w9, w13)
      decQ6S(16'u32, w2, w6, w10, w14)
      decQ6S(24'u32, w3, w7, w11, w15)

      forTile4(nTok, a0, a1, a2, a3):
        let tb = (tokBase + t) * nCols + xb
        var x0, x1, x2, x3: cfloat
        var tmp = accVar
        loadX4(x, tb, x0, x1, x2, x3)
        tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
        loadX4(x, tb + 32'i32, x0, x1, x2, x3)
        tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
        loadX4(x, tb + 64'i32, x0, x1, x2, x3)
        tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
        loadX4(x, tb + 96'i32, x0, x1, x2, x3)
        accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

    forTile4(nTok, a0, a1, a2, a3):
      let s = warpReduceSum(accVar)
      if lane == 0'i32:
        sWarp[int(t) * GpuWarpsPerBlock + int(warpId)] = s
    hippoSyncthreads()

    if tid < int(nTok):
      var total = 0.0'f32
      let baseW = tid * GpuWarpsPerBlock
      for wIdx in 0 ..< GpuWarpsPerBlock:
        total = total + sWarp[baseW + wIdx]
      dst[(tokBase + cint(tid)) * nRows + row] = total

  template defineLinearQ5KTiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Tiled Q5_K GEMM (2 super-blocks/iter; Tile4 uses 16B-aligned LDS sX + U64 + pre-dequantized w0..w15).
      when tileT == 4:
        var sX {.hippoShared.}: array[4 * 544, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      when tileT != 4:
        if row >= nRows:
          return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 176'i64
      let blkPar = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let subLane2 = lane and 3'i32
      let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
      let hOff2 = subLane2 * 8'i32
      let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
      let shLo2 = uint32(sub2 * 2'i32)
      let shHi2 = shLo2 + 1'u32
      let nPairs = nBlocks and (not 1'i32)

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32

      when tileT == 4:
        let loadTok = tid shr 6'i32
        let loadOff0 = (tid and 63'i32) * 4'i32
        let loadOff1 = loadOff0 + 256'i32
        let dstL0 = loadTok * 544'i32 + loadOff0 + (loadOff0 shr 6'i32) * 4'i32
        let dstL1 = loadTok * 544'i32 + loadOff1 + (loadOff1 shr 6'i32) * 4'i32
        let xLdsOff = blkPar * 272'i32 + sub2 * 68'i32 + subLane2 * 8'i32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        when tileT == 4:
          if loadTok < nTok:
            let xBase = (tokBase + loadTok) * nCols + blkIdx * 256'i32
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            loadX4(x, xBase + loadOff0, v0, v1, v2, v3)
            loadX4(x, xBase + loadOff1, v4, v5, v6, v7)
            sX[dstL0 + 0'i32] = v0; sX[dstL0 + 1'i32] = v1; sX[dstL0 + 2'i32] = v2; sX[dstL0 + 3'i32] = v3
            sX[dstL1 + 0'i32] = v4; sX[dstL1 + 1'i32] = v5; sX[dstL1 + 2'i32] = v6; sX[dstL1 + 3'i32] = v7
          hippoSyncthreads()
          if row < nRows:
            let curBlk = blkIdx + blkPar
            let bs = rowBase + int64(curBlk) * 176'i64
            when declared(hippoLoadU64):
              let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
              let qh64 = hippoLoadU64(addr w[bs + 16'i64 + int64(hOff2)])
              let q64 = hippoLoadU64(addr w[bs + 48'i64 + int64(qOff2)])
              let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
              let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
              let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
              let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
            else:
              let ddm = hippoLoadU32(addr w[bs])
              let sw0 = hippoLoadU32(addr w[bs + 4'i64])
              let sw1 = hippoLoadU32(addr w[bs + 8'i64])
              let sw2 = hippoLoadU32(addr w[bs + 12'i64])
              let qha = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff2)])
              let qhb = hippoLoadU32(addr w[bs + 20'i64 + int64(hOff2)])
              let qa = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff2)])
              let qb = hippoLoadU32(addr w[bs + 52'i64 + int64(qOff2)])
            let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(ddm shr 16))
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
            let d0 = dAll * cfloat(sc0); let m0 = -dMin * cfloat(mn0)
            let d1 = dAll * cfloat(sc1); let m1 = -dMin * cfloat(mn1)
            let w0 = hippoFmaf(d0, cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), m0)
            let w1 = hippoFmaf(d0, cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
            let w2 = hippoFmaf(d0, cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
            let w3 = hippoFmaf(d0, cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
            let w4 = hippoFmaf(d0, cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), m0)
            let w5 = hippoFmaf(d0, cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
            let w6 = hippoFmaf(d0, cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
            let w7 = hippoFmaf(d0, cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
            let w8  = hippoFmaf(d1, cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), m1)
            let w9  = hippoFmaf(d1, cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
            let w10 = hippoFmaf(d1, cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
            let w11 = hippoFmaf(d1, cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
            let w12 = hippoFmaf(d1, cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), m1)
            let w13 = hippoFmaf(d1, cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
            let w14 = hippoFmaf(d1, cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
            let w15 = hippoFmaf(d1, cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
            forTile4(nTok, a0, a1, a2, a3):
              let lb = t * 544'i32 + xLdsOff
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(sX, lb, x0, x1, x2, x3)
              loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
              var tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                        hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
              loadX4(sX, lb + 32'i32, x0, x1, x2, x3)
              loadX4(sX, lb + 36'i32, x4, x5, x6, x7)
              accVar = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3,
                       hippoFmaf(w12, x4, hippoFmaf(w13, x5, hippoFmaf(w14, x6, hippoFmaf(w15, x7, tmp))))))))
          hippoSyncthreads()
        else:
          let curBlk = blkIdx + blkPar
          let bs = rowBase + int64(curBlk) * 176'i64
          let xb = curBlk * 256'i32 + xOff2
          let ddm = hippoLoadU32(addr w[bs])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, hippoLoadU32(addr w[bs + 4'i64]),
                                 hippoLoadU32(addr w[bs + 8'i64]),
                                 hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
          let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
          let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
          let qha = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff2)])
          let qhb = hippoLoadU32(addr w[bs + 20'i64 + int64(hOff2)])
          let qa = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff2)])
          let qb = hippoLoadU32(addr w[bs + 52'i64 + int64(qOff2)])
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + xb
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sLo = hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), x0,
                      hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                      hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                      hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                      hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), x4,
                      hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                      hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                                cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
            loadX4(x, tb + 32'i32, x0, x1, x2, x3)
            loadX4(x, tb + 36'i32, x4, x5, x6, x7)
            let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sHi = hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), x0,
                      hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x1,
                      hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x2,
                      hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), x3,
                      hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), x4,
                      hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x5,
                      hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x6,
                                cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * x7)))))))
            accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))
        blkIdx = blkIdx + 2'i32

      when tileT == 4:
        if row >= nRows:
          return

      if blkIdx < nBlocks:
        let sub = lane shr 3'i32
        let subLane = lane and 7'i32
        let qOff = sub * 32'i32 + subLane * 4'i32
        let hOff = subLane * 4'i32
        let xOff = sub * 64'i32 + subLane * 4'i32
        let shLo = uint32(sub * 2'i32)
        let shHi = shLo + 1'u32
        let bs = rowBase + int64(blkIdx) * 176'i64
        let xb = blkIdx * 256'i32 + xOff
        let ddm = hippoLoadU32(addr w[bs])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub, hippoLoadU32(addr w[bs + 4'i64]),
                               hippoLoadU32(addr w[bs + 8'i64]),
                               hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        let qh4 = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff)])
        let q4 = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff)])
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          loadX4(x, tb + 32'i32, x4, x5, x6, x7)
          let xLo = (x0 + x1) + (x2 + x3)
          let xHi = (x4 + x5) + (x6 + x7)
          let sLo = hippoFmaf(cfloat((q4 and 0x0F'u32) or (((qh4 shr shLo) and 1'u32) shl 4'u32)), x0,
                    hippoFmaf(cfloat(((q4 shr 8'u32) and 0x0F'u32) or ((((qh4 shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), x1,
                    hippoFmaf(cfloat(((q4 shr 16'u32) and 0x0F'u32) or ((((qh4 shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), x2,
                              cfloat(((q4 shr 24'u32) and 0x0F'u32) or ((((qh4 shr 24'u32) shr shLo) and 1'u32) shl 4'u32)) * x3)))
          let sHi = hippoFmaf(cfloat(((q4 shr 4'u32) and 0x0F'u32) or (((qh4 shr shHi) and 1'u32) shl 4'u32)), x4,
                    hippoFmaf(cfloat(((q4 shr 12'u32) and 0x0F'u32) or ((((qh4 shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), x5,
                    hippoFmaf(cfloat(((q4 shr 20'u32) and 0x0F'u32) or ((((qh4 shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), x6,
                              cfloat((q4 shr 28'u32) or ((((qh4 shr 24'u32) shr shHi) and 1'u32) shl 4'u32)) * x7)))
          accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))

      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  defineLinearQ5KTiledKernel(linearQ5KPrefillKernel, PrefillTileT)
  defineLinearQ5KTiledKernel(linearQ5KTile8Kernel, PrefillTileT8)

  template defineLinearIQ4XSTiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Weight-reusing tileT-token tiled IQ4_XS GEMM (2 superblocks/iter, wave32 shfl LUT).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let rem = seqLen - tokBase
      let nTok = if rem < tileT.cint: rem else: tileT.cint
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 136'i64
      let iqLut = iq4nlLut(uint8(lane and 15'i32))
      let blkPar = lane shr 4'i32
      let ib2 = (lane shr 1'i32) and 7'i32
      let half8 = lane and 1'i32
      let qOff2 = 8'i64 + int64(ib2 * 16'i32 + half8 * 8'i32)
      let xOff2 = ib2 * 32'i32 + half8 * 8'i32
      let nPairs = nBlocks and (not 1'i32)

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 136'i64
        let xb = curBlk * 256'i32 + xOff2
        when declared(hippoLoadU64):
          let hdr = hippoLoadU64(addr w[bs])
          let q64 = hippoLoadU64(addr w[bs + qOff2])
          let qa = uint32(q64 and 0xFFFFFFFF'u64)
          let qb = uint32(q64 shr 32'u64)
        else:
          let hdr = uint64(hippoLoadU32(addr w[bs])) or (uint64(hippoLoadU32(addr w[bs + 4'i64])) shl 32'u64)
          let qa = hippoLoadU32(addr w[bs + qOff2])
          let qb = hippoLoadU32(addr w[bs + qOff2 + 4'i64])
        let dl = iq4xsScaleFromHdr(hdr, ib2)
        let wL0 = shfl(iqLut, cint(qa and 0x0F'u32))
        let wL1 = shfl(iqLut, cint((qa shr 8'u32) and 0x0F'u32))
        let wL2 = shfl(iqLut, cint((qa shr 16'u32) and 0x0F'u32))
        let wL3 = shfl(iqLut, cint((qa shr 24'u32) and 0x0F'u32))
        let wL4 = shfl(iqLut, cint(qb and 0x0F'u32))
        let wL5 = shfl(iqLut, cint((qb shr 8'u32) and 0x0F'u32))
        let wL6 = shfl(iqLut, cint((qb shr 16'u32) and 0x0F'u32))
        let wL7 = shfl(iqLut, cint((qb shr 24'u32) and 0x0F'u32))
        let wH0 = shfl(iqLut, cint((qa shr 4'u32) and 0x0F'u32))
        let wH1 = shfl(iqLut, cint((qa shr 12'u32) and 0x0F'u32))
        let wH2 = shfl(iqLut, cint((qa shr 20'u32) and 0x0F'u32))
        let wH3 = shfl(iqLut, cint(qa shr 28'u32))
        let wH4 = shfl(iqLut, cint((qb shr 4'u32) and 0x0F'u32))
        let wH5 = shfl(iqLut, cint((qb shr 12'u32) and 0x0F'u32))
        let wH6 = shfl(iqLut, cint((qb shr 20'u32) and 0x0F'u32))
        let wH7 = shfl(iqLut, cint(qb shr 28'u32))
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3); loadX4(x, tb + 4'i32, x4, x5, x6, x7)
          let sLo = hippoFmaf(wL0, x0, hippoFmaf(wL1, x1, hippoFmaf(wL2, x2, hippoFmaf(wL3, x3,
                    hippoFmaf(wL4, x4, hippoFmaf(wL5, x5, hippoFmaf(wL6, x6, wL7 * x7)))))))
          loadX4(x, tb + 16'i32, x0, x1, x2, x3); loadX4(x, tb + 20'i32, x4, x5, x6, x7)
          let sHi = hippoFmaf(wH0, x0, hippoFmaf(wH1, x1, hippoFmaf(wH2, x2, hippoFmaf(wH3, x3,
                    hippoFmaf(wH4, x4, hippoFmaf(wH5, x5, hippoFmaf(wH6, x6, wH7 * x7)))))))
          accVar = hippoFmaf(dl, sLo + sHi, accVar)
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 136'i64
        let ib = lane shr 2'i32
        let qLane = lane and 3'i32
        let xb = blkIdx * 256'i32 + ib * 32'i32 + qLane * 4'i32
        when declared(hippoLoadU64):
          let hdr = hippoLoadU64(addr w[bs])
        else:
          let hdr = uint64(hippoLoadU32(addr w[bs])) or (uint64(hippoLoadU32(addr w[bs + 4'i64])) shl 32'u64)
        let dl = iq4xsScaleFromHdr(hdr, ib)
        let q4 = hippoLoadU32(addr w[bs + 8'i64 + int64(ib * 16'i32 + qLane * 4'i32)])
        let wL0 = shfl(iqLut, cint(q4 and 0x0F'u32))
        let wL1 = shfl(iqLut, cint((q4 shr 8'u32) and 0x0F'u32))
        let wL2 = shfl(iqLut, cint((q4 shr 16'u32) and 0x0F'u32))
        let wL3 = shfl(iqLut, cint((q4 shr 24'u32) and 0x0F'u32))
        let wH0 = shfl(iqLut, cint((q4 shr 4'u32) and 0x0F'u32))
        let wH1 = shfl(iqLut, cint((q4 shr 12'u32) and 0x0F'u32))
        let wH2 = shfl(iqLut, cint((q4 shr 20'u32) and 0x0F'u32))
        let wH3 = shfl(iqLut, cint(q4 shr 28'u32))
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          let sLo = hippoFmaf(wL0, x0, hippoFmaf(wL1, x1, hippoFmaf(wL2, x2, wL3 * x3)))
          loadX4(x, tb + 16'i32, x0, x1, x2, x3)
          let sHi = hippoFmaf(wH0, x0, hippoFmaf(wH1, x1, hippoFmaf(wH2, x2, wH3 * x3)))
          accVar = hippoFmaf(dl, sLo + sHi, accVar)

      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  defineLinearIQ4XSTiledKernel(linearIQ4XSPrefillKernel, PrefillTileT)
  defineLinearIQ4XSTiledKernel(linearIQ4XSTile8Kernel, PrefillTileT8)

  template defineLinearQ8_0TiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Tiled Q8_0 GEMM (Tile4 uses 16B-aligned LDS sX with ds_read_b128).
      when tileT == 4:
        var sX {.hippoShared.}: array[4 * 288, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      when tileT != 4:
        if row >= nRows:
          return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 32'i32
      let rowBase = int64(row) * int64(nBlocks) * 34'i64
      let blkPar = lane shr 2'i32
      let subOff = (lane and 3'i32) * 8'i32
      let nOcts = nBlocks and (not 7'i32)

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32

      when tileT == 4:
        let loadTok = tid shr 6'i32
        let loadOff = (tid and 63'i32) * 4'i32
        let dstL = loadTok * 288'i32 + loadOff + (loadOff shr 5'i32) * 4'i32
        let xLdsOff = blkPar * 36'i32 + subOff

      var blkIdx = 0'i32
      while blkIdx < nOcts:
        when tileT == 4:
          if loadTok < nTok:
            let xBase = (tokBase + loadTok) * nCols + blkIdx * 32'i32
            var v0, v1, v2, v3: cfloat
            loadX4(x, xBase + loadOff, v0, v1, v2, v3)
            sX[dstL + 0'i32] = v0; sX[dstL + 1'i32] = v1; sX[dstL + 2'i32] = v2; sX[dstL + 3'i32] = v3
          hippoSyncthreads()
          if row < nRows:
            let curBlk = blkIdx + blkPar
            let bs = rowBase + int64(curBlk) * 34'i64
            let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
            let qa = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
            let qb = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
            let w0 = dScale * cfloat(cast[int8](qa and 0xFF'u32))
            let w1 = dScale * cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32))
            let w2 = dScale * cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32))
            let w3 = dScale * cfloat(cast[int8](qa shr 24'u32))
            let w4 = dScale * cfloat(cast[int8](qb and 0xFF'u32))
            let w5 = dScale * cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32))
            let w6 = dScale * cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32))
            let w7 = dScale * cfloat(cast[int8](qb shr 24'u32))
            forTile4(nTok, a0, a1, a2, a3):
              let lb = t * 288'i32 + xLdsOff
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(sX, lb, x0, x1, x2, x3)
              loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
              accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                       hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
          hippoSyncthreads()
        else:
          let curBlk = blkIdx + blkPar
          let bs = rowBase + int64(curBlk) * 34'i64
          let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
          let qa = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
          let qb = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
          let w0 = dScale * cfloat(cast[int8](qa and 0xFF'u32))
          let w1 = dScale * cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32))
          let w2 = dScale * cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32))
          let w3 = dScale * cfloat(cast[int8](qa shr 24'u32))
          let w4 = dScale * cfloat(cast[int8](qb and 0xFF'u32))
          let w5 = dScale * cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32))
          let w6 = dScale * cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32))
          let w7 = dScale * cfloat(cast[int8](qb shr 24'u32))
          let xb = curBlk * 32'i32 + subOff
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + xb
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                     hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
        blkIdx = blkIdx + 8'i32

      when tileT == 4:
        if row >= nRows:
          return

      while blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 34'i64
        let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
        let wv = dScale * cfloat(cast[int8](w[bs + 2'i64 + int64(lane)]))
        let xb = blkIdx * 32'i32 + lane
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          accVar = hippoFmaf(wv, x[(tokBase + t) * nCols + xb], accVar)
        blkIdx = blkIdx + 1'i32

      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  defineLinearQ8_0TiledKernel(linearQ8_0PrefillKernel, PrefillTileT)
  defineLinearQ8_0TiledKernel(linearQ8_0Tile8Kernel, PrefillTileT8)

  template q4kTile4_2RowLdsBody(dst, x: ptr UncheckedArray[cfloat], w: ptr UncheckedArray[uint8],
                                sX: untyped, row0, nRows, nCols, tokBase, nTok, tid, lane: cint) =
    let row1 = row0 + 1'i32
    let hasR1 = row1 < nRows
    let nBlocks = nCols div 256'i32
    let rowStride = int64(nBlocks) * 144'i64
    let r0Base = int64(row0) * rowStride
    let r1Base = if hasR1: int64(row1) * rowStride else: r0Base
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = int64(sub2 * 32'i32 + subLane2 * 8'i32)
    let loadTok = tid shr 6'i32
    let loadOff = (tid and 63'i32) * 8'i32
    let dstL = loadTok * 544'i32 + loadOff + (loadOff shr 6'i32) * 4'i32
    let xLdsOff = blkPar * 272'i32 + sub2 * 68'i32 + subLane2 * 8'i32
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32

    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      if loadTok < nTok:
        let xBase = (tokBase + loadTok) * nCols + blkIdx * 256'i32
        var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
        loadX4(x, xBase + loadOff, v0, v1, v2, v3)
        loadX4(x, xBase + loadOff + 4'i32, v4, v5, v6, v7)
        sX[dstL + 0'i32] = v0; sX[dstL + 1'i32] = v1; sX[dstL + 2'i32] = v2; sX[dstL + 3'i32] = v3
        sX[dstL + 4'i32] = v4; sX[dstL + 5'i32] = v5; sX[dstL + 6'i32] = v6; sX[dstL + 7'i32] = v7
      hippoSyncthreads()
      if row0 < nRows:
        let blkOff = int64(blkIdx + blkPar) * 144'i64
        let p0 = r0Base + blkOff
        let p1 = r1Base + blkOff
        # Issue both rows' U64 loads upfront and share LDS x loads + xLo/xHi sums across both rows.
        when declared(hippoLoadU64):
          let h0a = hippoLoadU64(addr w[p0]); let h0b = hippoLoadU64(addr w[p0 + 8'i64])
          let q0_64 = hippoLoadU64(addr w[p0 + 16'i64 + qOff2])
          let h1a = hippoLoadU64(addr w[p1]); let h1b = hippoLoadU64(addr w[p1 + 8'i64])
          let q1_64 = hippoLoadU64(addr w[p1 + 16'i64 + qOff2])
          let ddm0 = uint32(h0a and 0xFFFFFFFF'u64); let sw00 = uint32(h0a shr 32'u64)
          let sw01 = uint32(h0b and 0xFFFFFFFF'u64); let sw02 = uint32(h0b shr 32'u64)
          let q0a = uint32(q0_64 and 0xFFFFFFFF'u64); let q0b = uint32(q0_64 shr 32'u64)
          let ddm1 = uint32(h1a and 0xFFFFFFFF'u64); let sw10 = uint32(h1a shr 32'u64)
          let sw11 = uint32(h1b and 0xFFFFFFFF'u64); let sw12 = uint32(h1b shr 32'u64)
          let q1a = uint32(q1_64 and 0xFFFFFFFF'u64); let q1b = uint32(q1_64 shr 32'u64)
        else:
          let ddm0 = hippoLoadU32(addr w[p0]); let sw00 = hippoLoadU32(addr w[p0 + 4'i64])
          let sw01 = hippoLoadU32(addr w[p0 + 8'i64]); let sw02 = hippoLoadU32(addr w[p0 + 12'i64])
          let q0a = hippoLoadU32(addr w[p0 + 16'i64 + qOff2]); let q0b = hippoLoadU32(addr w[p0 + 20'i64 + qOff2])
          let ddm1 = hippoLoadU32(addr w[p1]); let sw10 = hippoLoadU32(addr w[p1 + 4'i64])
          let sw11 = hippoLoadU32(addr w[p1 + 8'i64]); let sw12 = hippoLoadU32(addr w[p1 + 12'i64])
          let q1a = hippoLoadU32(addr w[p1 + 16'i64 + qOff2]); let q1b = hippoLoadU32(addr w[p1 + 20'i64 + qOff2])
        let dAll0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32))
        let dMin0 = hippoHalfToFloat(uint16(ddm0 shr 16))
        var sc00, mn00, sc01, mn01: uint32
        getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
        let ds00 = dAll0 * cfloat(sc00); let md00 = -(dMin0 * cfloat(mn00))
        let ds01 = dAll0 * cfloat(sc01); let md01 = -(dMin0 * cfloat(mn01))
        let dAll1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32))
        let dMin1 = hippoHalfToFloat(uint16(ddm1 shr 16))
        var sc10, mn10, sc11, mn11: uint32
        getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
        let ds10 = dAll1 * cfloat(sc10); let md10 = -(dMin1 * cfloat(mn10))
        let ds11 = dAll1 * cfloat(sc11); let md11 = -(dMin1 * cfloat(mn11))
        block:
          let w0 = hippoFmaf(ds00, cfloat(q0a and 0x0F'u32), md00)
          let w1 = hippoFmaf(ds00, cfloat((q0a shr 8'u32) and 0x0F'u32), md00)
          let w2 = hippoFmaf(ds00, cfloat((q0a shr 16'u32) and 0x0F'u32), md00)
          let w3 = hippoFmaf(ds00, cfloat((q0a shr 24'u32) and 0x0F'u32), md00)
          let w4 = hippoFmaf(ds00, cfloat(q0b and 0x0F'u32), md00)
          let w5 = hippoFmaf(ds00, cfloat((q0b shr 8'u32) and 0x0F'u32), md00)
          let w6 = hippoFmaf(ds00, cfloat((q0b shr 16'u32) and 0x0F'u32), md00)
          let w7 = hippoFmaf(ds00, cfloat((q0b shr 24'u32) and 0x0F'u32), md00)
          let v0 = hippoFmaf(ds10, cfloat(q1a and 0x0F'u32), md10)
          let v1 = hippoFmaf(ds10, cfloat((q1a shr 8'u32) and 0x0F'u32), md10)
          let v2 = hippoFmaf(ds10, cfloat((q1a shr 16'u32) and 0x0F'u32), md10)
          let v3 = hippoFmaf(ds10, cfloat((q1a shr 24'u32) and 0x0F'u32), md10)
          let v4 = hippoFmaf(ds10, cfloat(q1b and 0x0F'u32), md10)
          let v5 = hippoFmaf(ds10, cfloat((q1b shr 8'u32) and 0x0F'u32), md10)
          let v6 = hippoFmaf(ds10, cfloat((q1b shr 16'u32) and 0x0F'u32), md10)
          let v7 = hippoFmaf(ds10, cfloat((q1b shr 24'u32) and 0x0F'u32), md10)
          template doLo2R(t: cint, accA, accB: var cfloat) =
            block:
              let lb = t * 544'i32 + xLdsOff
              var x0, x1, x2, x3: cfloat
              loadX4(sX, lb, x0, x1, x2, x3)
              accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accA))))
              accB = hippoFmaf(v0, x0, hippoFmaf(v1, x1, hippoFmaf(v2, x2, hippoFmaf(v3, x3, accB))))
              loadX4(sX, lb + 4'i32, x0, x1, x2, x3)
              accA = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accA))))
              accB = hippoFmaf(v4, x0, hippoFmaf(v5, x1, hippoFmaf(v6, x2, hippoFmaf(v7, x3, accB))))
          if nTok == 4'i32:
            doLo2R(0'i32, a0, b0); doLo2R(1'i32, a1, b1); doLo2R(2'i32, a2, b2); doLo2R(3'i32, a3, b3)
          else:
            doLo2R(0'i32, a0, b0)
            if nTok > 1'i32: doLo2R(1'i32, a1, b1)
            if nTok > 2'i32: doLo2R(2'i32, a2, b2)
        block:
          let w0 = hippoFmaf(ds01, cfloat((q0a shr 4'u32) and 0x0F'u32), md01)
          let w1 = hippoFmaf(ds01, cfloat((q0a shr 12'u32) and 0x0F'u32), md01)
          let w2 = hippoFmaf(ds01, cfloat((q0a shr 20'u32) and 0x0F'u32), md01)
          let w3 = hippoFmaf(ds01, cfloat(q0a shr 28'u32), md01)
          let w4 = hippoFmaf(ds01, cfloat((q0b shr 4'u32) and 0x0F'u32), md01)
          let w5 = hippoFmaf(ds01, cfloat((q0b shr 12'u32) and 0x0F'u32), md01)
          let w6 = hippoFmaf(ds01, cfloat((q0b shr 20'u32) and 0x0F'u32), md01)
          let w7 = hippoFmaf(ds01, cfloat(q0b shr 28'u32), md01)
          let v0 = hippoFmaf(ds11, cfloat((q1a shr 4'u32) and 0x0F'u32), md11)
          let v1 = hippoFmaf(ds11, cfloat((q1a shr 12'u32) and 0x0F'u32), md11)
          let v2 = hippoFmaf(ds11, cfloat((q1a shr 20'u32) and 0x0F'u32), md11)
          let v3 = hippoFmaf(ds11, cfloat(q1a shr 28'u32), md11)
          let v4 = hippoFmaf(ds11, cfloat((q1b shr 4'u32) and 0x0F'u32), md11)
          let v5 = hippoFmaf(ds11, cfloat((q1b shr 12'u32) and 0x0F'u32), md11)
          let v6 = hippoFmaf(ds11, cfloat((q1b shr 20'u32) and 0x0F'u32), md11)
          let v7 = hippoFmaf(ds11, cfloat(q1b shr 28'u32), md11)
          template doHi2R(t: cint, accA, accB: var cfloat) =
            block:
              let lb = t * 544'i32 + xLdsOff + 32'i32
              var x0, x1, x2, x3: cfloat
              loadX4(sX, lb, x0, x1, x2, x3)
              accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accA))))
              accB = hippoFmaf(v0, x0, hippoFmaf(v1, x1, hippoFmaf(v2, x2, hippoFmaf(v3, x3, accB))))
              loadX4(sX, lb + 4'i32, x0, x1, x2, x3)
              accA = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accA))))
              accB = hippoFmaf(v4, x0, hippoFmaf(v5, x1, hippoFmaf(v6, x2, hippoFmaf(v7, x3, accB))))
          if nTok == 4'i32:
            doHi2R(0'i32, a0, b0); doHi2R(1'i32, a1, b1); doHi2R(2'i32, a2, b2); doHi2R(3'i32, a3, b3)
          else:
            doHi2R(0'i32, a0, b0)
            if nTok > 1'i32: doHi2R(1'i32, a1, b1)
            if nTok > 2'i32: doHi2R(2'i32, a2, b2)
      hippoSyncthreads()
      blkIdx = blkIdx + 2'i32
    if row0 < nRows:
      template emitQ4R(tOff: cint, av, bv: cfloat) =
        let sA = warpReduceSum(av)
        let sB = warpReduceSum(bv)
        if lane == 0'i32:
          dst[(tokBase + tOff) * nRows + row0] = sA
          if hasR1:
            dst[(tokBase + tOff) * nRows + row1] = sB
      emitQ4R(0'i32, a0, b0)
      if nTok > 1'i32: emitQ4R(1'i32, a1, b1)
      if nTok > 2'i32: emitQ4R(2'i32, a2, b2)
      if nTok > 3'i32: emitQ4R(3'i32, a3, b3)

  proc linearQ4KPrefill2RowLdsKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                     nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 2-rows-per-warp LDS-tiled Q4_K Tile4 GEMM (even nBlocks, nRows >= 2048).
    var sX {.hippoShared.}: array[4 * 544, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    q4kTile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstData),
                         cast[ptr UncheckedArray[cfloat]](xData),
                         cast[ptr UncheckedArray[uint8]](wData),
                         sX, row0, nRows, nCols, tokBase, nTok, tid, lane)

  template q5kTile4_2RowLdsBody(dst, x: ptr UncheckedArray[cfloat], w: ptr UncheckedArray[uint8],
                                sX: untyped, row0, nRows, nCols, tokBase, nTok, tid, lane: cint) =
    let row1 = row0 + 1'i32
    let hasR1 = row1 < nRows
    let nBlocks = nCols div 256'i32
    let rowStride = int64(nBlocks) * 176'i64
    let r0Base = int64(row0) * rowStride
    let r1Base = if hasR1: int64(row1) * rowStride else: r0Base
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = int64(sub2 * 32'i32 + subLane2 * 8'i32)
    let hOff2 = int64(subLane2 * 8'i32)
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    let loadTok = tid shr 6'i32
    let loadOff = (tid and 63'i32) * 8'i32
    let dstL = loadTok * 544'i32 + loadOff + (loadOff shr 6'i32) * 4'i32
    let xLdsOff = blkPar * 272'i32 + sub2 * 68'i32 + subLane2 * 8'i32
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32

    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      if loadTok < nTok:
        let xBase = (tokBase + loadTok) * nCols + blkIdx * 256'i32
        var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
        loadX4(x, xBase + loadOff, v0, v1, v2, v3)
        loadX4(x, xBase + loadOff + 4'i32, v4, v5, v6, v7)
        sX[dstL + 0'i32] = v0; sX[dstL + 1'i32] = v1; sX[dstL + 2'i32] = v2; sX[dstL + 3'i32] = v3
        sX[dstL + 4'i32] = v4; sX[dstL + 5'i32] = v5; sX[dstL + 6'i32] = v6; sX[dstL + 7'i32] = v7
      hippoSyncthreads()
      if row0 < nRows:
        let blkOff = int64(blkIdx + blkPar) * 176'i64
        let p0 = r0Base + blkOff
        let p1 = r1Base + blkOff
        when declared(hippoLoadU64):
          let h0a = hippoLoadU64(addr w[p0]); let h0b = hippoLoadU64(addr w[p0 + 8'i64])
          let qh0 = hippoLoadU64(addr w[p0 + 16'i64 + hOff2])
          let q0_64 = hippoLoadU64(addr w[p0 + 48'i64 + qOff2])
          let h1a = hippoLoadU64(addr w[p1]); let h1b = hippoLoadU64(addr w[p1 + 8'i64])
          let qh1 = hippoLoadU64(addr w[p1 + 16'i64 + hOff2])
          let q1_64 = hippoLoadU64(addr w[p1 + 48'i64 + qOff2])
          let ddm0 = uint32(h0a and 0xFFFFFFFF'u64); let sw00 = uint32(h0a shr 32'u64)
          let sw01 = uint32(h0b and 0xFFFFFFFF'u64); let sw02 = uint32(h0b shr 32'u64)
          let qh0a = uint32(qh0 and 0xFFFFFFFF'u64); let qh0b = uint32(qh0 shr 32'u64)
          let q0a = uint32(q0_64 and 0xFFFFFFFF'u64); let q0b = uint32(q0_64 shr 32'u64)
          let ddm1 = uint32(h1a and 0xFFFFFFFF'u64); let sw10 = uint32(h1a shr 32'u64)
          let sw11 = uint32(h1b and 0xFFFFFFFF'u64); let sw12 = uint32(h1b shr 32'u64)
          let qh1a = uint32(qh1 and 0xFFFFFFFF'u64); let qh1b = uint32(qh1 shr 32'u64)
          let q1a = uint32(q1_64 and 0xFFFFFFFF'u64); let q1b = uint32(q1_64 shr 32'u64)
        else:
          let ddm0 = hippoLoadU32(addr w[p0]); let sw00 = hippoLoadU32(addr w[p0 + 4'i64])
          let sw01 = hippoLoadU32(addr w[p0 + 8'i64]); let sw02 = hippoLoadU32(addr w[p0 + 12'i64])
          let qh0a = hippoLoadU32(addr w[p0 + 16'i64 + hOff2]); let qh0b = hippoLoadU32(addr w[p0 + 20'i64 + hOff2])
          let q0a = hippoLoadU32(addr w[p0 + 48'i64 + qOff2]); let q0b = hippoLoadU32(addr w[p0 + 52'i64 + qOff2])
          let ddm1 = hippoLoadU32(addr w[p1]); let sw10 = hippoLoadU32(addr w[p1 + 4'i64])
          let sw11 = hippoLoadU32(addr w[p1 + 8'i64]); let sw12 = hippoLoadU32(addr w[p1 + 12'i64])
          let qh1a = hippoLoadU32(addr w[p1 + 16'i64 + hOff2]); let qh1b = hippoLoadU32(addr w[p1 + 20'i64 + hOff2])
          let q1a = hippoLoadU32(addr w[p1 + 48'i64 + qOff2]); let q1b = hippoLoadU32(addr w[p1 + 52'i64 + qOff2])
        let dAll0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32))
        let dMin0 = hippoHalfToFloat(uint16(ddm0 shr 16))
        var sc00, mn00, sc01, mn01: uint32
        getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
        let ds00 = dAll0 * cfloat(sc00); let md00 = -(dMin0 * cfloat(mn00))
        let ds01 = dAll0 * cfloat(sc01); let md01 = -(dMin0 * cfloat(mn01))
        let dAll1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32))
        let dMin1 = hippoHalfToFloat(uint16(ddm1 shr 16))
        var sc10, mn10, sc11, mn11: uint32
        getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
        let ds10 = dAll1 * cfloat(sc10); let md10 = -(dMin1 * cfloat(mn10))
        let ds11 = dAll1 * cfloat(sc11); let md11 = -(dMin1 * cfloat(mn11))
        template doT5_2R(t: cint, accA, accB: var cfloat) =
          block:
            let lb = t * 544'i32 + xLdsOff
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(sX, lb, x0, x1, x2, x3); loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
            let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sLo0 = hippoFmaf(cfloat((q0a and 0x0F'u32) or (((qh0a shr shLo2) and 1'u32) shl 4'u32)), x0,
                       hippoFmaf(cfloat(((q0a shr 8'u32) and 0x0F'u32) or ((((qh0a shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                       hippoFmaf(cfloat(((q0a shr 16'u32) and 0x0F'u32) or ((((qh0a shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                       hippoFmaf(cfloat(((q0a shr 24'u32) and 0x0F'u32) or ((((qh0a shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                       hippoFmaf(cfloat((q0b and 0x0F'u32) or (((qh0b shr shLo2) and 1'u32) shl 4'u32)), x4,
                       hippoFmaf(cfloat(((q0b shr 8'u32) and 0x0F'u32) or ((((qh0b shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                       hippoFmaf(cfloat(((q0b shr 16'u32) and 0x0F'u32) or ((((qh0b shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                                 cfloat(((q0b shr 24'u32) and 0x0F'u32) or ((((qh0b shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
            let sLo1 = hippoFmaf(cfloat((q1a and 0x0F'u32) or (((qh1a shr shLo2) and 1'u32) shl 4'u32)), x0,
                       hippoFmaf(cfloat(((q1a shr 8'u32) and 0x0F'u32) or ((((qh1a shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                       hippoFmaf(cfloat(((q1a shr 16'u32) and 0x0F'u32) or ((((qh1a shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                       hippoFmaf(cfloat(((q1a shr 24'u32) and 0x0F'u32) or ((((qh1a shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                       hippoFmaf(cfloat((q1b and 0x0F'u32) or (((qh1b shr shLo2) and 1'u32) shl 4'u32)), x4,
                       hippoFmaf(cfloat(((q1b shr 8'u32) and 0x0F'u32) or ((((qh1b shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                       hippoFmaf(cfloat(((q1b shr 16'u32) and 0x0F'u32) or ((((qh1b shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                                 cfloat(((q1b shr 24'u32) and 0x0F'u32) or ((((qh1b shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
            accA = hippoFmaf(ds00, sLo0, hippoFmaf(md00, xLo, accA))
            accB = hippoFmaf(ds10, sLo1, hippoFmaf(md10, xLo, accB))
            loadX4(sX, lb + 32'i32, x0, x1, x2, x3); loadX4(sX, lb + 36'i32, x4, x5, x6, x7)
            let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sHi0 = hippoFmaf(cfloat(((q0a shr 4'u32) and 0x0F'u32) or (((qh0a shr shHi2) and 1'u32) shl 4'u32)), x0,
                       hippoFmaf(cfloat(((q0a shr 12'u32) and 0x0F'u32) or ((((qh0a shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x1,
                       hippoFmaf(cfloat(((q0a shr 20'u32) and 0x0F'u32) or ((((qh0a shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x2,
                       hippoFmaf(cfloat((q0a shr 28'u32) or ((((qh0a shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), x3,
                       hippoFmaf(cfloat(((q0b shr 4'u32) and 0x0F'u32) or (((qh0b shr shHi2) and 1'u32) shl 4'u32)), x4,
                       hippoFmaf(cfloat(((q0b shr 12'u32) and 0x0F'u32) or ((((qh0b shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x5,
                       hippoFmaf(cfloat(((q0b shr 20'u32) and 0x0F'u32) or ((((qh0b shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x6,
                                 cfloat((q0b shr 28'u32) or ((((qh0b shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * x7)))))))
            let sHi1 = hippoFmaf(cfloat(((q1a shr 4'u32) and 0x0F'u32) or (((qh1a shr shHi2) and 1'u32) shl 4'u32)), x0,
                       hippoFmaf(cfloat(((q1a shr 12'u32) and 0x0F'u32) or ((((qh1a shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x1,
                       hippoFmaf(cfloat(((q1a shr 20'u32) and 0x0F'u32) or ((((qh1a shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x2,
                       hippoFmaf(cfloat((q1a shr 28'u32) or ((((qh1a shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), x3,
                       hippoFmaf(cfloat(((q1b shr 4'u32) and 0x0F'u32) or (((qh1b shr shHi2) and 1'u32) shl 4'u32)), x4,
                       hippoFmaf(cfloat(((q1b shr 12'u32) and 0x0F'u32) or ((((qh1b shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x5,
                       hippoFmaf(cfloat(((q1b shr 20'u32) and 0x0F'u32) or ((((qh1b shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x6,
                                 cfloat((q1b shr 28'u32) or ((((qh1b shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * x7)))))))
            accA = hippoFmaf(ds01, sHi0, hippoFmaf(md01, xHi, accA))
            accB = hippoFmaf(ds11, sHi1, hippoFmaf(md11, xHi, accB))
        if nTok == 4'i32:
          doT5_2R(0'i32, a0, b0); doT5_2R(1'i32, a1, b1); doT5_2R(2'i32, a2, b2); doT5_2R(3'i32, a3, b3)
        else:
          doT5_2R(0'i32, a0, b0)
          if nTok > 1'i32: doT5_2R(1'i32, a1, b1)
          if nTok > 2'i32: doT5_2R(2'i32, a2, b2)
      hippoSyncthreads()
      blkIdx = blkIdx + 2'i32
    if row0 < nRows:
      template emitQ5R(tOff: cint, av, bv: cfloat) =
        let sA = warpReduceSum(av)
        let sB = warpReduceSum(bv)
        if lane == 0'i32:
          dst[(tokBase + tOff) * nRows + row0] = sA
          if hasR1:
            dst[(tokBase + tOff) * nRows + row1] = sB
      emitQ5R(0'i32, a0, b0)
      if nTok > 1'i32: emitQ5R(1'i32, a1, b1)
      if nTok > 2'i32: emitQ5R(2'i32, a2, b2)
      if nTok > 3'i32: emitQ5R(3'i32, a3, b3)

  proc linearQ5KPrefill2RowLdsKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                     nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 2-rows-per-warp LDS-tiled Q5_K Tile4 GEMM (even nBlocks, nRows >= 2048).
    var sX {.hippoShared.}: array[4 * 544, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    q5kTile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstData),
                         cast[ptr UncheckedArray[cfloat]](xData),
                         cast[ptr UncheckedArray[uint8]](wData),
                         sX, row0, nRows, nCols, tokBase, nTok, tid, lane)

  template q8_0Tile4_2RowLdsBody(dst, x: ptr UncheckedArray[cfloat], w: ptr UncheckedArray[uint8],
                                 sX: untyped, row0, nRows, nCols, tokBase, nTok, tid, lane: cint) =
    let row1 = row0 + 1'i32
    let hasR1 = row1 < nRows
    let nBlocks = nCols div 32'i32
    let rowStride = int64(nBlocks) * 34'i64
    let r0Base = int64(row0) * rowStride
    let r1Base = if hasR1: int64(row1) * rowStride else: r0Base
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let loadTok = tid shr 6'i32
    let loadOff = (tid and 63'i32) * 4'i32
    let dstL = loadTok * 288'i32 + loadOff + (loadOff shr 5'i32) * 4'i32
    let xLdsOff = blkPar * 36'i32 + subOff
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32

    template deqQ8(rb, offB: int64, o0, o1, o2, o3, o4, o5, o6, o7: var cfloat) =
      block:
        let bs = rb + offB
        let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
        let qa = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
        let qb = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
        o0 = dScale * cfloat(cast[int8](qa and 0xFF'u32))
        o1 = dScale * cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32))
        o2 = dScale * cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32))
        o3 = dScale * cfloat(cast[int8](qa shr 24'u32))
        o4 = dScale * cfloat(cast[int8](qb and 0xFF'u32))
        o5 = dScale * cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32))
        o6 = dScale * cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32))
        o7 = dScale * cfloat(cast[int8](qb shr 24'u32))

    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      if loadTok < nTok:
        let xBase = (tokBase + loadTok) * nCols + blkIdx * 32'i32
        var v0, v1, v2, v3: cfloat
        loadX4(x, xBase + loadOff, v0, v1, v2, v3)
        sX[dstL + 0'i32] = v0; sX[dstL + 1'i32] = v1; sX[dstL + 2'i32] = v2; sX[dstL + 3'i32] = v3
      hippoSyncthreads()
      if row0 < nRows:
        let offB = int64(blkIdx + blkPar) * 34'i64
        var w0, w1, w2, w3, w4, w5, w6, w7: cfloat
        var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
        deqQ8(r0Base, offB, w0, w1, w2, w3, w4, w5, w6, w7)
        deqQ8(r1Base, offB, v0, v1, v2, v3, v4, v5, v6, v7)
        template doT8(tOff: cint, accA, accB: var cfloat) =
          block:
            let lb = tOff * 288'i32 + xLdsOff
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(sX, lb, x0, x1, x2, x3); loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
            accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                   hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accA))))))))
            accB = hippoFmaf(v0, x0, hippoFmaf(v1, x1, hippoFmaf(v2, x2, hippoFmaf(v3, x3,
                   hippoFmaf(v4, x4, hippoFmaf(v5, x5, hippoFmaf(v6, x6, hippoFmaf(v7, x7, accB))))))))
        if nTok == 4'i32:
          doT8(0'i32, a0, b0); doT8(1'i32, a1, b1); doT8(2'i32, a2, b2); doT8(3'i32, a3, b3)
        else:
          doT8(0'i32, a0, b0)
          if nTok > 1'i32: doT8(1'i32, a1, b1)
          if nTok > 2'i32: doT8(2'i32, a2, b2)
      hippoSyncthreads()
      blkIdx = blkIdx + 8'i32
    if row0 < nRows:
      template emitQ8R(tOff: cint, av, bv: cfloat) =
        let sA = warpReduceSum(av)
        let sB = warpReduceSum(bv)
        if lane == 0'i32:
          dst[(tokBase + tOff) * nRows + row0] = sA
          if hasR1:
            dst[(tokBase + tOff) * nRows + row1] = sB
      emitQ8R(0'i32, a0, b0)
      if nTok > 1'i32: emitQ8R(1'i32, a1, b1)
      if nTok > 2'i32: emitQ8R(2'i32, a2, b2)
      if nTok > 3'i32: emitQ8R(3'i32, a3, b3)

  proc linearQ8_0Prefill2RowLdsKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                      nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 2-rows-per-warp LDS-tiled Q8_0 Tile4 GEMM (nCols multiple of 256, nRows >= 2048).
    var sX {.hippoShared.}: array[4 * 288, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    q8_0Tile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstData),
                          cast[ptr UncheckedArray[cfloat]](xData),
                          cast[ptr UncheckedArray[uint8]](wData),
                          sX, row0, nRows, nCols, tokBase, nTok, tid, lane)

  template defineLinearBf16TiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Tiled BF16 GEMM (Tile4 uses 16B-aligned LDS sX with ds_read_b128 + U64 BF16 loads).
      when tileT == 4:
        var sX {.hippoShared.}: array[4 * 256, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      when tileT != 4:
        if row >= nRows:
          return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let rowBase = int64(row) * int64(nCols) * 2'i64
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      let nVec = nCols and (not 255'i32)
      when tileT == 4:
        let loadTok = tid shr 6'i32
        let loadOff = (tid and 63'i32) * 4'i32
        let dstL = loadTok * 256'i32 + loadOff
        let xLdsOff = lane * 8'i32
        var cBase = 0'i32
        while cBase < nVec:
          if loadTok < nTok:
            let xBase = (tokBase + loadTok) * nCols + cBase + loadOff
            var v0, v1, v2, v3: cfloat
            loadX4(x, xBase, v0, v1, v2, v3)
            sX[dstL + 0'i32] = v0; sX[dstL + 1'i32] = v1; sX[dstL + 2'i32] = v2; sX[dstL + 3'i32] = v3
          hippoSyncthreads()
          if row < nRows:
            let bo = rowBase + int64(cBase + xLdsOff) * 2'i64
            when declared(hippoLoadU64):
              let q0 = hippoLoadU64(addr w[bo]); let q1 = hippoLoadU64(addr w[bo + 8'i64])
              let u0 = uint32(q0 and 0xFFFFFFFF'u64); let u1 = uint32(q0 shr 32'u64)
              let u2 = uint32(q1 and 0xFFFFFFFF'u64); let u3 = uint32(q1 shr 32'u64)
            else:
              let u0 = hippoLoadU32(addr w[bo]); let u1 = hippoLoadU32(addr w[bo + 4'i64])
              let u2 = hippoLoadU32(addr w[bo + 8'i64]); let u3 = hippoLoadU32(addr w[bo + 12'i64])
            let w0 = cast[cfloat](u0 shl 16'u32); let w1 = cast[cfloat](u0 and 0xFFFF0000'u32)
            let w2 = cast[cfloat](u1 shl 16'u32); let w3 = cast[cfloat](u1 and 0xFFFF0000'u32)
            let w4 = cast[cfloat](u2 shl 16'u32); let w5 = cast[cfloat](u2 and 0xFFFF0000'u32)
            let w6 = cast[cfloat](u3 shl 16'u32); let w7 = cast[cfloat](u3 and 0xFFFF0000'u32)
            forTile4(nTok, a0, a1, a2, a3):
              let lb = t * 256'i32 + xLdsOff
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(sX, lb, x0, x1, x2, x3)
              loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
              accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                       hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
          hippoSyncthreads()
          cBase = cBase + 256'i32
        if row >= nRows:
          return
      else:
        var c = lane * 8'i32
        while c < nVec:
          let bo = rowBase + int64(c) * 2'i64
          let u0 = hippoLoadU32(addr w[bo])
          let u1 = hippoLoadU32(addr w[bo + 4'i64])
          let u2 = hippoLoadU32(addr w[bo + 8'i64])
          let u3 = hippoLoadU32(addr w[bo + 12'i64])
          let w0 = cast[cfloat](u0 shl 16'u32); let w1 = cast[cfloat](u0 and 0xFFFF0000'u32)
          let w2 = cast[cfloat](u1 shl 16'u32); let w3 = cast[cfloat](u1 and 0xFFFF0000'u32)
          let w4 = cast[cfloat](u2 shl 16'u32); let w5 = cast[cfloat](u2 and 0xFFFF0000'u32)
          let w6 = cast[cfloat](u3 shl 16'u32); let w7 = cast[cfloat](u3 and 0xFFFF0000'u32)
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + c
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                     hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
          c = c + 256'i32
      var rem = nVec + lane * 8'i32
      while rem < nCols:
        let bo = rowBase + int64(rem) * 2'i64
        let u0 = hippoLoadU32(addr w[bo])
        let u1 = hippoLoadU32(addr w[bo + 4'i64])
        let u2 = hippoLoadU32(addr w[bo + 8'i64])
        let u3 = hippoLoadU32(addr w[bo + 12'i64])
        let w0 = cast[cfloat](u0 shl 16'u32); let w1 = cast[cfloat](u0 and 0xFFFF0000'u32)
        let w2 = cast[cfloat](u1 shl 16'u32); let w3 = cast[cfloat](u1 and 0xFFFF0000'u32)
        let w4 = cast[cfloat](u2 shl 16'u32); let w5 = cast[cfloat](u2 and 0xFFFF0000'u32)
        let w6 = cast[cfloat](u3 shl 16'u32); let w7 = cast[cfloat](u3 and 0xFFFF0000'u32)
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + rem
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          loadX4(x, tb + 4'i32, x4, x5, x6, x7)
          accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                   hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
        rem = rem + 256'i32
      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  defineLinearBf16TiledKernel(linearBf16Tile4Kernel, PrefillTileT)
  defineLinearBf16TiledKernel(linearBf16Tile8Kernel, PrefillTileT8)

  template forTile8Pair(nTokExpr: cint,
                        g0, g1, g2, g3, g4, g5, g6, g7,
                        u0, u1, u2, u3, u4, u5, u6, u7: var cfloat, body: untyped) =
    ## Unrolled 8-token tile helper keeping 8 Gate and 8 Up accumulators in VGPRs.
    block:
      if nTokExpr > 0'i32:
        let t {.inject.} = 0'i32
        template gAcc: var cfloat {.inject.} = g0
        template uAcc: var cfloat {.inject.} = u0
        body
      if nTokExpr > 1'i32:
        let t {.inject.} = 1'i32
        template gAcc: var cfloat {.inject.} = g1
        template uAcc: var cfloat {.inject.} = u1
        body
      if nTokExpr > 2'i32:
        let t {.inject.} = 2'i32
        template gAcc: var cfloat {.inject.} = g2
        template uAcc: var cfloat {.inject.} = u2
        body
      if nTokExpr > 3'i32:
        let t {.inject.} = 3'i32
        template gAcc: var cfloat {.inject.} = g3
        template uAcc: var cfloat {.inject.} = u3
        body
      if nTokExpr > 4'i32:
        let t {.inject.} = 4'i32
        template gAcc: var cfloat {.inject.} = g4
        template uAcc: var cfloat {.inject.} = u4
        body
      if nTokExpr > 5'i32:
        let t {.inject.} = 5'i32
        template gAcc: var cfloat {.inject.} = g5
        template uAcc: var cfloat {.inject.} = u5
        body
      if nTokExpr > 6'i32:
        let t {.inject.} = 6'i32
        template gAcc: var cfloat {.inject.} = g6
        template uAcc: var cfloat {.inject.} = u6
        body
      if nTokExpr > 7'i32:
        let t {.inject.} = 7'i32
        template gAcc: var cfloat {.inject.} = g7
        template uAcc: var cfloat {.inject.} = u7
        body

  template forTile4Pair(nTokExpr: cint, g0, g1, g2, g3, u0, u1, u2, u3: var cfloat, body: untyped) =
    ## Unrolled 4-token tile helper keeping 4 Gate and 4 Up accumulators in VGPRs.
    block:
      if nTokExpr > 0'i32:
        let t {.inject.} = 0'i32
        template gAcc: var cfloat {.inject.} = g0
        template uAcc: var cfloat {.inject.} = u0
        body
      if nTokExpr > 1'i32:
        let t {.inject.} = 1'i32
        template gAcc: var cfloat {.inject.} = g1
        template uAcc: var cfloat {.inject.} = u1
        body
      if nTokExpr > 2'i32:
        let t {.inject.} = 2'i32
        template gAcc: var cfloat {.inject.} = g2
        template uAcc: var cfloat {.inject.} = u2
        body
      if nTokExpr > 3'i32:
        let t {.inject.} = 3'i32
        template gAcc: var cfloat {.inject.} = g3
        template uAcc: var cfloat {.inject.} = u3
        body

  template forTileNPair(tileT: static int, nTokExpr: cint,
                        g0, g1, g2, g3, g4, g5, g6, g7,
                        u0, u1, u2, u3, u4, u5, u6, u7: var cfloat, body: untyped) =
    ## Dispatch static 4-token or 8-token unrolled Gate+Up tile loop.
    when tileT == 4:
      forTile4Pair(nTokExpr, g0, g1, g2, g3, u0, u1, u2, u3, body)
    else:
      forTile8Pair(nTokExpr, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7, body)

  template defineFusedGateUpSiluQ4KTiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Weight-reusing tileT-token tiled fused Q4_K Gate+Up+SiLU for batched decode (seqLen 2..15).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let gw = cast[ptr UncheckedArray[uint8]](gateW)
      let uw = cast[ptr UncheckedArray[uint8]](upW)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 144'i64
      let sub = lane shr 3'i32
      let subLane = lane and 7'i32
      let qOff = sub * 32'i32 + subLane * 4'i32
      let xOff = sub * 64'i32 + subLane * 4'i32

      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var g4 = 0.0'f32; var g5 = 0.0'f32; var g6 = 0.0'f32; var g7 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
      var u4 = 0.0'f32; var u5 = 0.0'f32; var u6 = 0.0'f32; var u7 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 144'i64
        let xb = blkIdx * 256'i32 + xOff
        template runQ4Blk(wArr: ptr UncheckedArray[uint8],
                          a0, a1, a2, a3, a4, a5, a6, a7: var cfloat) =
          block:
            let ddm = hippoLoadU32(addr wArr[bs])
            let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(ddm shr 16))
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sub, hippoLoadU32(addr wArr[bs + 4'i64]),
                                   hippoLoadU32(addr wArr[bs + 8'i64]),
                                   hippoLoadU32(addr wArr[bs + 12'i64]), sc0, mn0, sc1, mn1)
            let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
            let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
            let q4 = hippoLoadU32(addr wArr[bs + 16'i64 + int64(qOff)])
            let b0 = q4 and 0xFF'u32; let b1 = (q4 shr 8'u32) and 0xFF'u32
            let b2 = (q4 shr 16'u32) and 0xFF'u32; let b3 = q4 shr 24'u32
            let w0 = hippoFmaf(d0, cfloat(b0 and 0x0F'u32), -m0)
            let w1 = hippoFmaf(d0, cfloat(b1 and 0x0F'u32), -m0)
            let w2 = hippoFmaf(d0, cfloat(b2 and 0x0F'u32), -m0)
            let w3 = hippoFmaf(d0, cfloat(b3 and 0x0F'u32), -m0)
            let w4 = hippoFmaf(d1, cfloat(b0 shr 4'u32), -m1)
            let w5 = hippoFmaf(d1, cfloat(b1 shr 4'u32), -m1)
            let w6 = hippoFmaf(d1, cfloat(b2 shr 4'u32), -m1)
            let w7 = hippoFmaf(d1, cfloat(b3 shr 4'u32), -m1)
            forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
              let tb = (tokBase + t) * nCols + xb
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(x, tb, x0, x1, x2, x3)
              loadX4(x, tb + 32'i32, x4, x5, x6, x7)
              accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                       hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
        runQ4Blk(gw, g0, g1, g2, g3, g4, g5, g6, g7)
        runQ4Blk(uw, u0, u1, u2, u3, u4, u5, u6, u7)
        blkIdx = blkIdx + 1'i32

      forTileNPair(tileT, nTok, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7):
        let gs = warpReduceSum(gAcc)
        let us = warpReduceSum(uAcc)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = (gs / (1.0'f32 + hippoExpf(-gs))) * us

  defineFusedGateUpSiluQ4KTiledKernel(fusedGateUpSiluQ4KTiledKernel, PrefillTileT)
  defineFusedGateUpSiluQ4KTiledKernel(fusedGateUpSiluQ4KTile8Kernel, PrefillTileT8)

  template defineFusedGateUpSiluQ5KTiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Weight-reusing tileT-token tiled fused Q5_K Gate+Up+SiLU for batched decode (seqLen 2..15).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let gw = cast[ptr UncheckedArray[uint8]](gateW)
      let uw = cast[ptr UncheckedArray[uint8]](upW)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 176'i64
      let sub = lane shr 3'i32
      let subLane = lane and 7'i32
      let qOff = sub * 32'i32 + subLane * 4'i32
      let hOff = subLane * 4'i32
      let xOff = sub * 64'i32 + subLane * 4'i32
      let shLo = uint32(sub * 2'i32)
      let shHi = shLo + 1'u32

      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var g4 = 0.0'f32; var g5 = 0.0'f32; var g6 = 0.0'f32; var g7 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
      var u4 = 0.0'f32; var u5 = 0.0'f32; var u6 = 0.0'f32; var u7 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 176'i64
        let xb = blkIdx * 256'i32 + xOff
        template runQ5Blk(wArr: ptr UncheckedArray[uint8],
                          a0, a1, a2, a3, a4, a5, a6, a7: var cfloat) =
          block:
            let ddm = hippoLoadU32(addr wArr[bs])
            let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(ddm shr 16))
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sub, hippoLoadU32(addr wArr[bs + 4'i64]),
                                   hippoLoadU32(addr wArr[bs + 8'i64]),
                                   hippoLoadU32(addr wArr[bs + 12'i64]), sc0, mn0, sc1, mn1)
            let d1 = dAll * cfloat(sc0); let m1 = dMin * cfloat(mn0)
            let d2 = dAll * cfloat(sc1); let m2 = dMin * cfloat(mn1)
            let qh4 = hippoLoadU32(addr wArr[bs + 16'i64 + int64(hOff)])
            let q4 = hippoLoadU32(addr wArr[bs + 48'i64 + int64(qOff)])
            let b0 = q4 and 0xFF'u32; let h0 = qh4 and 0xFF'u32
            let b1 = (q4 shr 8'u32) and 0xFF'u32; let h1 = (qh4 shr 8'u32) and 0xFF'u32
            let b2 = (q4 shr 16'u32) and 0xFF'u32; let h2 = (qh4 shr 16'u32) and 0xFF'u32
            let b3 = q4 shr 24'u32; let h3 = qh4 shr 24'u32
            let w0 = d1 * cfloat((b0 and 0x0F'u32) or (((h0 shr shLo) and 1'u32) shl 4'u32)) - m1
            let w1 = d1 * cfloat((b1 and 0x0F'u32) or (((h1 shr shLo) and 1'u32) shl 4'u32)) - m1
            let w2 = d1 * cfloat((b2 and 0x0F'u32) or (((h2 shr shLo) and 1'u32) shl 4'u32)) - m1
            let w3 = d1 * cfloat((b3 and 0x0F'u32) or (((h3 shr shLo) and 1'u32) shl 4'u32)) - m1
            let w4 = d2 * cfloat((b0 shr 4'u32) or (((h0 shr shHi) and 1'u32) shl 4'u32)) - m2
            let w5 = d2 * cfloat((b1 shr 4'u32) or (((h1 shr shHi) and 1'u32) shl 4'u32)) - m2
            let w6 = d2 * cfloat((b2 shr 4'u32) or (((h2 shr shHi) and 1'u32) shl 4'u32)) - m2
            let w7 = d2 * cfloat((b3 shr 4'u32) or (((h3 shr shHi) and 1'u32) shl 4'u32)) - m2
            forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
              let tb = (tokBase + t) * nCols + xb
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(x, tb, x0, x1, x2, x3)
              loadX4(x, tb + 32'i32, x4, x5, x6, x7)
              var tmp = accVar
              tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
              accVar = hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, tmp))))
        runQ5Blk(gw, g0, g1, g2, g3, g4, g5, g6, g7)
        runQ5Blk(uw, u0, u1, u2, u3, u4, u5, u6, u7)
        blkIdx = blkIdx + 1'i32

      forTileNPair(tileT, nTok, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7):
        let gs = warpReduceSum(gAcc)
        let us = warpReduceSum(uAcc)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = (gs / (1.0'f32 + hippoExpf(-gs))) * us

  defineFusedGateUpSiluQ5KTiledKernel(fusedGateUpSiluQ5KTiledKernel, PrefillTileT)
  defineFusedGateUpSiluQ5KTiledKernel(fusedGateUpSiluQ5KTile8Kernel, PrefillTileT8)

  template defineFusedGateUpSiluIQ4XSTiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Weight-reusing tileT-token tiled fused IQ4_XS Gate+Up+SiLU for batched decode (seqLen 2..15).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let rem = seqLen - tokBase
      let nTok = if rem < tileT.cint: rem else: tileT.cint
      let gw = cast[ptr UncheckedArray[uint8]](gateW)
      let uw = cast[ptr UncheckedArray[uint8]](upW)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 136'i64
      let iqLut = iq4nlLut(uint8(lane and 15'i32))
      let ib = lane shr 2'i32
      let qLane = lane and 3'i32
      let qOff = 8'i64 + int64(ib * 16'i32 + qLane * 4'i32)
      let xOff = ib * 32'i32 + qLane * 4'i32

      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var g4 = 0.0'f32; var g5 = 0.0'f32; var g6 = 0.0'f32; var g7 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
      var u4 = 0.0'f32; var u5 = 0.0'f32; var u6 = 0.0'f32; var u7 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 136'i64
        let xb = blkIdx * 256'i32 + xOff
        template runIq4Blk(wArr: ptr UncheckedArray[uint8],
                           c0, c1, c2, c3, c4, c5, c6, c7: var cfloat) =
          when declared(hippoLoadU64):
            let hdr = hippoLoadU64(addr wArr[bs])
          else:
            let hdr = uint64(hippoLoadU32(addr wArr[bs])) or (uint64(hippoLoadU32(addr wArr[bs + 4'i64])) shl 32'u64)
          let dl = iq4xsScaleFromHdr(hdr, ib)
          let q4 = hippoLoadU32(addr wArr[bs + qOff])
          let wL0 = shfl(iqLut, cint(q4 and 0x0F'u32))
          let wL1 = shfl(iqLut, cint((q4 shr 8'u32) and 0x0F'u32))
          let wL2 = shfl(iqLut, cint((q4 shr 16'u32) and 0x0F'u32))
          let wL3 = shfl(iqLut, cint((q4 shr 24'u32) and 0x0F'u32))
          let wH0 = shfl(iqLut, cint((q4 shr 4'u32) and 0x0F'u32))
          let wH1 = shfl(iqLut, cint((q4 shr 12'u32) and 0x0F'u32))
          let wH2 = shfl(iqLut, cint((q4 shr 20'u32) and 0x0F'u32))
          let wH3 = shfl(iqLut, cint(q4 shr 28'u32))
          forTileN(tileT, nTok, c0, c1, c2, c3, c4, c5, c6, c7):
            let tb = (tokBase + t) * nCols + xb
            var x0, x1, x2, x3: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            let sLo = hippoFmaf(wL0, x0, hippoFmaf(wL1, x1, hippoFmaf(wL2, x2, wL3 * x3)))
            loadX4(x, tb + 16'i32, x0, x1, x2, x3)
            let sHi = hippoFmaf(wH0, x0, hippoFmaf(wH1, x1, hippoFmaf(wH2, x2, wH3 * x3)))
            accVar = hippoFmaf(dl, sLo + sHi, accVar)
        runIq4Blk(gw, g0, g1, g2, g3, g4, g5, g6, g7)
        runIq4Blk(uw, u0, u1, u2, u3, u4, u5, u6, u7)
        blkIdx = blkIdx + 1'i32

      forTileNPair(tileT, nTok, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7):
        let gs = warpReduceSum(gAcc)
        let us = warpReduceSum(uAcc)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = (gs / (1.0'f32 + hippoExpf(-gs))) * us

  defineFusedGateUpSiluIQ4XSTiledKernel(fusedGateUpSiluIQ4XSTiledKernel, PrefillTileT)
  defineFusedGateUpSiluIQ4XSTiledKernel(fusedGateUpSiluIQ4XSTile8Kernel, PrefillTileT8)

  template defineFusedGateUpSiluQ6KTiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Weight-reusing tileT-token tiled fused Q6_K Gate+Up+SiLU for batched decode (seqLen 2..15).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let gw = cast[ptr UncheckedArray[uint8]](gateW)
      let uw = cast[ptr UncheckedArray[uint8]](upW)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 210'i64
      let half = lane shr 4'i32
      let sub = (lane shr 3'i32) and 1'i32
      let blkPar = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      let nPairs = nBlocks and (not 1'i32)

      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var g4 = 0.0'f32; var g5 = 0.0'f32; var g6 = 0.0'f32; var g7 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
      var u4 = 0.0'f32; var u5 = 0.0'f32; var u6 = 0.0'f32; var u7 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        template runQ6Pair(wArr: ptr UncheckedArray[uint8],
                           a0, a1, a2, a3, a4, a5, a6, a7: var cfloat) =
          block:
            let ql0w = hippoLoadU32(addr wArr[bs + int64(half * 64'i32 + lOff)])
            let ql1w = hippoLoadU32(addr wArr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
            let qhw = hippoLoadU32(addr wArr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
            let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
            let dScale = hippoHalfToFloat(uint16(wArr[bs + 208]) or (uint16(wArr[bs + 209]) shl 8))
            let s0 = dScale * cfloat(cast[int8](wArr[scBase]))
            let s1 = dScale * cfloat(cast[int8](wArr[scBase + 2]))
            let s2 = dScale * cfloat(cast[int8](wArr[scBase + 4]))
            let s3 = dScale * cfloat(cast[int8](wArr[scBase + 6]))
            var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
            template decQ6T(shExpr: uint32, o0, o1, o2, o3: var cfloat) =
              let q0 = (ql0w shr shExpr) and 0xFF'u32
              let q1 = (ql1w shr shExpr) and 0xFF'u32
              let ah = (qhw shr shExpr) and 0xFF'u32
              o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
              o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
              o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
              o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
            decQ6T(0'u32, w0, w4, w8, w12)
            decQ6T(8'u32, w1, w5, w9, w13)
            decQ6T(16'u32, w2, w6, w10, w14)
            decQ6T(24'u32, w3, w7, w11, w15)
            forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
              let tb = (tokBase + t) * nCols + xb
              var x0, x1, x2, x3: cfloat
              var tmp = accVar
              loadX4(x, tb, x0, x1, x2, x3)
              tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
              loadX4(x, tb + 32'i32, x0, x1, x2, x3)
              tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
              loadX4(x, tb + 64'i32, x0, x1, x2, x3)
              tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
              loadX4(x, tb + 96'i32, x0, x1, x2, x3)
              accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
        runQ6Pair(gw, g0, g1, g2, g3, g4, g5, g6, g7)
        runQ6Pair(uw, u0, u1, u2, u3, u4, u5, u6, u7)
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 210'i64
        let eb = blkIdx * 256'i32
        let isOff = lane shr 4'i32
        template runQ6Tail(wArr: ptr UncheckedArray[uint8],
                           a0, a1, a2, a3, a4, a5, a6, a7: var cfloat) =
          block:
            let ql = cast[ptr UncheckedArray[uint8]](addr wArr[bs])
            let qh = cast[ptr UncheckedArray[uint8]](addr wArr[bs + 128])
            let sc = cast[ptr UncheckedArray[int8]](addr wArr[bs + 192])
            let dScale = hippoHalfToFloat(uint16(wArr[bs + 208]) or (uint16(wArr[bs + 209]) shl 8))
            for h2 in 0'i32 .. 1'i32:
              let qlBase = h2 * 64'i32
              let qhBase = h2 * 32'i32
              let scBase = h2 * 8'i32
              let xBase = eb + h2 * 128'i32 + lane
              let ql0 = ql[qlBase + lane]
              let ql1 = ql[qlBase + 32'i32 + lane]
              let qhb = qh[qhBase + lane]
              let w0 = dScale * cfloat(sc[scBase + isOff]) *
                cfloat(cint((ql0 and 0x0F'u8) or (((qhb shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32)
              let w1 = dScale * cfloat(sc[scBase + isOff + 2'i32]) *
                cfloat(cint((ql1 and 0x0F'u8) or (((qhb shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32)
              let w2 = dScale * cfloat(sc[scBase + isOff + 4'i32]) *
                cfloat(cint((ql0 shr 4'u8) or (((qhb shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32)
              let w3 = dScale * cfloat(sc[scBase + isOff + 6'i32]) *
                cfloat(cint((ql1 shr 4'u8) or (((qhb shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32)
              forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
                let tb = (tokBase + t) * nCols + xBase
                var tmp = accVar
                tmp = hippoFmaf(w0, x[tb], tmp)
                tmp = hippoFmaf(w1, x[tb + 32'i32], tmp)
                tmp = hippoFmaf(w2, x[tb + 64'i32], tmp)
                accVar = hippoFmaf(w3, x[tb + 96'i32], tmp)
        runQ6Tail(gw, g0, g1, g2, g3, g4, g5, g6, g7)
        runQ6Tail(uw, u0, u1, u2, u3, u4, u5, u6, u7)

      forTileNPair(tileT, nTok, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7):
        let gs = warpReduceSum(gAcc)
        let us = warpReduceSum(uAcc)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = (gs / (1.0'f32 + hippoExpf(-gs))) * us

  defineFusedGateUpSiluQ6KTiledKernel(fusedGateUpSiluQ6KTiledKernel, PrefillTileT)
  defineFusedGateUpSiluQ6KTiledKernel(fusedGateUpSiluQ6KTile8Kernel, PrefillTileT8)

  template defineFusedGateUpSiluQ8_0TiledKernel(procName: untyped, tileT: static int) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Weight-reusing tileT-token tiled fused Q8_0 Gate+Up+SiLU for batched decode (seqLen 2..15).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows:
        return
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let gw = cast[ptr UncheckedArray[uint8]](gateW)
      let uw = cast[ptr UncheckedArray[uint8]](upW)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 32'i32
      let rowBase = int64(row) * int64(nBlocks) * 34'i64
      let blkPar = lane shr 3'i32
      let subOff = (lane and 7'i32) * 4'i32
      let nQuads = nBlocks and (not 3'i32)

      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var g4 = 0.0'f32; var g5 = 0.0'f32; var g6 = 0.0'f32; var g7 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
      var u4 = 0.0'f32; var u5 = 0.0'f32; var u6 = 0.0'f32; var u7 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nQuads:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 34'i64
        let dg = hippoHalfToFloat(uint16(gw[bs]) or (uint16(gw[bs + 1]) shl 8))
        let qg = hippoLoadU32(addr gw[bs + 2'i64 + int64(subOff)])
        let gw0 = dg * cfloat(cast[int8](qg and 0xFF'u32))
        let gw1 = dg * cfloat(cast[int8]((qg shr 8'u32) and 0xFF'u32))
        let gw2 = dg * cfloat(cast[int8]((qg shr 16'u32) and 0xFF'u32))
        let gw3 = dg * cfloat(cast[int8](qg shr 24'u32))
        let du = hippoHalfToFloat(uint16(uw[bs]) or (uint16(uw[bs + 1]) shl 8))
        let qu = hippoLoadU32(addr uw[bs + 2'i64 + int64(subOff)])
        let uw0 = du * cfloat(cast[int8](qu and 0xFF'u32))
        let uw1 = du * cfloat(cast[int8]((qu shr 8'u32) and 0xFF'u32))
        let uw2 = du * cfloat(cast[int8]((qu shr 16'u32) and 0xFF'u32))
        let uw3 = du * cfloat(cast[int8](qu shr 24'u32))
        let xb = curBlk * 32'i32 + subOff
        forTileNPair(tileT, nTok, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7):
          var x0, x1, x2, x3: cfloat
          loadX4(x, (tokBase + t) * nCols + xb, x0, x1, x2, x3)
          gAcc = hippoFmaf(gw0, x0, hippoFmaf(gw1, x1, hippoFmaf(gw2, x2, hippoFmaf(gw3, x3, gAcc))))
          uAcc = hippoFmaf(uw0, x0, hippoFmaf(uw1, x1, hippoFmaf(uw2, x2, hippoFmaf(uw3, x3, uAcc))))
        blkIdx = blkIdx + 4'i32

      while blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 34'i64
        let dg = hippoHalfToFloat(uint16(gw[bs]) or (uint16(gw[bs + 1]) shl 8))
        let gwv = dg * cfloat(cast[int8](gw[bs + 2'i64 + int64(lane)]))
        let du = hippoHalfToFloat(uint16(uw[bs]) or (uint16(uw[bs + 1]) shl 8))
        let uwv = du * cfloat(cast[int8](uw[bs + 2'i64 + int64(lane)]))
        let xb = blkIdx * 32'i32 + lane
        forTileNPair(tileT, nTok, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7):
          let xv = x[(tokBase + t) * nCols + xb]
          gAcc = hippoFmaf(gwv, xv, gAcc)
          uAcc = hippoFmaf(uwv, xv, uAcc)
        blkIdx = blkIdx + 1'i32

      forTileNPair(tileT, nTok, g0, g1, g2, g3, g4, g5, g6, g7, u0, u1, u2, u3, u4, u5, u6, u7):
        let gs = warpReduceSum(gAcc)
        let us = warpReduceSum(uAcc)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = (gs / (1.0'f32 + hippoExpf(-gs))) * us

  defineFusedGateUpSiluQ8_0TiledKernel(fusedGateUpSiluQ8_0TiledKernel, PrefillTileT)
  defineFusedGateUpSiluQ8_0TiledKernel(fusedGateUpSiluQ8_0Tile8Kernel, PrefillTileT8)

  proc linearF32PrefillKernel(dstData, xData, wData: ptr cfloat,
                              nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## Tiled F32 prefill GEMM reusing each weight vector across up to PrefillTileT tokens.
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    if row >= nRows:
      return
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let w = cast[ptr UncheckedArray[cfloat]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let wBase = int64(row) * int64(nCols)
    let nVec = nCols and (not 3'i32)

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

    var c = lane * 4'i32
    while c < nVec:
      var w0, w1, w2, w3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr w[wBase + int64(c)], w0, w1, w2, w3)
      else:
        w0 = w[wBase + int64(c)]; w1 = w[wBase + int64(c) + 1'i64]
        w2 = w[wBase + int64(c) + 2'i64]; w3 = w[wBase + int64(c) + 3'i64]
      forTile4(nTok, a0, a1, a2, a3):
        var x0, x1, x2, x3: cfloat
        loadX4(x, (tokBase + t) * nCols + c, x0, x1, x2, x3)
        accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accVar))))
      c = c + 128'i32

    forTile4(nTok, a0, a1, a2, a3):
      let s = warpReduceSum(accVar)
      if lane == 0'i32:
        dst[(tokBase + t) * nRows + row] = s

  proc linearQ4KSmallRowPrefillKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                      nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 1 block (8 warps) per row 2Blk Q4_K GEMV/tiled GEMM for small-nRows matrices.
    var sWarp {.hippoShared.}: array[GpuWarpsPerBlock * PrefillTileT, cfloat]
    let row = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let tid = int(threadIdx.x)
    let warpId = cint(tid shr 5)
    let lane = cint(tid and 31)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let nBlocks = nCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 144'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 144'i64
        let xb = curBlk * 256'i32 + xOff2
        when declared(hippoLoadU64):
          let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
          let q64 = hippoLoadU64(addr w[bs + 16'i64 + int64(qOff2)])
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
          let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
        else:
          let ddm = hippoLoadU32(addr w[bs])
          let sw0 = hippoLoadU32(addr w[bs + 4'i64])
          let sw1 = hippoLoadU32(addr w[bs + 8'i64])
          let sw2 = hippoLoadU32(addr w[bs + 12'i64])
          let qa = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff2)])
          let qb = hippoLoadU32(addr w[bs + 20'i64 + int64(qOff2)])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        forTile4(nTok, a0, a1, a2, a3):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          loadX4(x, tb + 4'i32, x4, x5, x6, x7)
          let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
          let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                    hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                    hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                    hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                    hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                    hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                    hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
          loadX4(x, tb + 32'i32, x0, x1, x2, x3)
          loadX4(x, tb + 36'i32, x4, x5, x6, x7)
          let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
          let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x0,
                    hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x1,
                    hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x2,
                    hippoFmaf(cfloat(qa shr 28'u32), x3,
                    hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x4,
                    hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x5,
                    hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x6, cfloat(qb shr 28'u32) * x7)))))))
          accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

    forTile4(nTok, a0, a1, a2, a3):
      let s = warpReduceSum(accVar)
      if lane == 0'i32:
        sWarp[int(t) * GpuWarpsPerBlock + int(warpId)] = s
    hippoSyncthreads()

    if tid < int(nTok):
      var total = 0.0'f32
      let baseW = tid * GpuWarpsPerBlock
      for wIdx in 0 ..< GpuWarpsPerBlock:
        total = total + sWarp[baseW + wIdx]
      dst[(tokBase + cint(tid)) * nRows + row] = total

  template defineLinearQ8_0SmallRowPrefillKernel(procName: untyped, xF16: static bool) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## 1 block (8 warps) per row 8Blk Q8_0 GEMV/tiled GEMM for small-nRows matrices (FP32 or direct FP16 x).
      var sWarp {.hippoShared.}: array[GpuWarpsPerBlock * PrefillTileT, cfloat]
      let row = cint(blockIdx.x)
      let tokBase = cint(blockIdx.y) * PrefillTileT.cint
      let nTok = min(PrefillTileT.cint, seqLen - tokBase)
      let tid = int(threadIdx.x)
      let warpId = cint(tid shr 5)
      let lane = cint(tid and 31)
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xF16:
        let xU8 = cast[ptr UncheckedArray[uint8]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let nBlocks = nCols div 32'i32
      let rowBase = int64(row) * int64(nBlocks) * 34'i64
      let blkPar = lane shr 2'i32
      let subOff = (lane and 3'i32) * 8'i32

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

      var blkIdx = warpId * 8'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        if curBlk < nBlocks:
          let bs = rowBase + int64(curBlk) * 34'i64
          let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
          let qa = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
          let qb = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
          let w0 = dScale * cfloat(cast[int8](qa and 0xFF'u32))
          let w1 = dScale * cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32))
          let w2 = dScale * cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32))
          let w3 = dScale * cfloat(cast[int8](qa shr 24'u32))
          let w4 = dScale * cfloat(cast[int8](qb and 0xFF'u32))
          let w5 = dScale * cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32))
          let w6 = dScale * cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32))
          let w7 = dScale * cfloat(cast[int8](qb shr 24'u32))
          let xb = curBlk * 32'i32 + subOff
          forTile4(nTok, a0, a1, a2, a3):
            let tb = (tokBase + t) * nCols + xb
            when xF16:
              let p0 = hippoLoadU32(addr xU8[int64(tb) * 2'i64])
              let p1 = hippoLoadU32(addr xU8[int64(tb + 2'i32) * 2'i64])
              let p2 = hippoLoadU32(addr xU8[int64(tb + 4'i32) * 2'i64])
              let p3 = hippoLoadU32(addr xU8[int64(tb + 6'i32) * 2'i64])
              let x0 = hippoHalfToFloat(uint16(p0 and 0xFFFF'u32))
              let x1 = hippoHalfToFloat(uint16(p0 shr 16'u32))
              let x2 = hippoHalfToFloat(uint16(p1 and 0xFFFF'u32))
              let x3 = hippoHalfToFloat(uint16(p1 shr 16'u32))
              let x4 = hippoHalfToFloat(uint16(p2 and 0xFFFF'u32))
              let x5 = hippoHalfToFloat(uint16(p2 shr 16'u32))
              let x6 = hippoHalfToFloat(uint16(p3 and 0xFFFF'u32))
              let x7 = hippoHalfToFloat(uint16(p3 shr 16'u32))
            else:
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(x, tb, x0, x1, x2, x3)
              loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                     hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
        blkIdx = blkIdx + GpuWarpsPerBlock.cint * 8'i32

      forTile4(nTok, a0, a1, a2, a3):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          sWarp[int(t) * GpuWarpsPerBlock + int(warpId)] = s
      hippoSyncthreads()

      if tid < int(nTok):
        var total = 0.0'f32
        let baseW = tid * GpuWarpsPerBlock
        for wIdx in 0 ..< GpuWarpsPerBlock:
          total = total + sWarp[baseW + wIdx]
        dst[(tokBase + cint(tid)) * nRows + row] = total

  defineLinearQ8_0SmallRowPrefillKernel(linearQ8_0SmallRowPrefillKernel, false)
  defineLinearQ8_0SmallRowPrefillKernel(linearQ8_0SmallRowPrefillF16XKernel, true)

# ---------------------------------------------------------------------------
# RDNA3 / RDNA3.5 WMMA (16x16x16 FP16->FP32) quantized tiled prefill GEMM
# 64x32 (2x1 tiles/warp, seqLen 16..63 or small grids) and 64x64 (2x2 tiles/warp)
# ---------------------------------------------------------------------------

when HasWmma16:
  const
    WmmaBm* = 64
    WmmaBn32* = 32
    WmmaBn64* = 64
    WmmaBk* = 32
    WmmaStride* = when HippoRuntime == "CUDA": 40 else: 36
    WmmaBk64* = 64
    WmmaStride64* = when HippoRuntime == "CUDA": 72 else: 68
    WmmaThreads* = 128

  template wmmaUnroll4*(idx: untyped, body: untyped) =
    block:
      const idx = 0'i32
      body
    block:
      const idx = 1'i32
      body
    block:
      const idx = 2'i32
      body
    block:
      const idx = 3'i32
      body

  template wmmaUnroll8(idx: untyped, body: untyped) =
    block:
      const idx = 0'i32
      body
    block:
      const idx = 1'i32
      body
    block:
      const idx = 2'i32
      body
    block:
      const idx = 3'i32
      body
    block:
      const idx = 4'i32
      body
    block:
      const idx = 5'i32
      body
    block:
      const idx = 6'i32
      body
    block:
      const idx = 7'i32
      body

  template wmmaLoadTileQ4K*(w: ptr UncheckedArray[uint8], sW: untyped,
                            gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    let nBlocks = nCols div 256'i32
    let blk = kBase shr 8'i32
    let kSub = (kBase shr 5'i32) and 7'i32
    let subPair = kSub shr 1'i32
    let isHigh = kSub and 1'i32
    let bs = int64(gRow) * int64(nBlocks) * 144'i64 + int64(blk) * 144'i64
    let ddm = hippoLoadU32(addr w[bs])
    let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
    let dMin = hippoHalfToFloat(uint16(ddm shr 16))
    var sc0, mn0, sc1, mn1: uint32
    getScaleMinK4PairWords(subPair, hippoLoadU32(addr w[bs + 4'i64]),
                           hippoLoadU32(addr w[bs + 8'i64]),
                           hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
    let d = if isHigh == 0'i32: dAll * cfloat(sc0) else: dAll * cfloat(sc1)
    let m = if isHigh == 0'i32: dMin * cfloat(mn0) else: dMin * cfloat(mn1)
    let qByteBase = bs + 16'i64 + int64(subPair * 32'i32 + wHalf * 16'i32)
    let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
    let sh = uint32(isHigh * 4'i32)
    wmmaUnroll4(qIdx):
      let q4 = hippoLoadU32(addr w[qByteBase + int64(qIdx * 4'i32)])
      let b0 = q4 and 0xFF'u32
      let b1 = (q4 shr 8'u32) and 0xFF'u32
      let b2 = (q4 shr 16'u32) and 0xFF'u32
      let b3 = q4 shr 24'u32
      let outOff = dstBase + int(qIdx) * 4
      sW[outOff + 0] = hippoFloatToHalf(hippoFmaf(d, cfloat((b0 shr sh) and 0x0F'u32), -m))
      sW[outOff + 1] = hippoFloatToHalf(hippoFmaf(d, cfloat((b1 shr sh) and 0x0F'u32), -m))
      sW[outOff + 2] = hippoFloatToHalf(hippoFmaf(d, cfloat((b2 shr sh) and 0x0F'u32), -m))
      sW[outOff + 3] = hippoFloatToHalf(hippoFmaf(d, cfloat((b3 shr sh) and 0x0F'u32), -m))

  template wmmaLoadTileIQ4XS*(w: ptr UncheckedArray[uint8], sW: untyped,
                              gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    ## Load a 64x32 IQ4_XS tile into LDS (2 threads/row: wHalf=0 lo nibbles, wHalf=1 hi nibbles).
    let nBlocks = nCols div 256'i32
    let blk = kBase shr 8'i32
    let ib = (kBase shr 5'i32) and 7'i32
    let bs = int64(gRow) * int64(nBlocks) * 136'i64 + int64(blk) * 136'i64
    when declared(hippoLoadU64):
      let hdr = hippoLoadU64(addr w[bs])
    else:
      let hdr = uint64(hippoLoadU32(addr w[bs])) or (uint64(hippoLoadU32(addr w[bs + 4'i64])) shl 32'u64)
    let dl = iq4xsScaleFromHdr(hdr, ib)
    let qByteBase = bs + 8'i64 + int64(ib * 16'i32)
    let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
    let sh = uint32(wHalf * 4'i32)
    wmmaUnroll4(qIdx):
      let q4 = hippoLoadU32(addr w[qByteBase + int64(qIdx * 4'i32)])
      let b0 = uint8((q4 shr sh) and 0x0F'u32)
      let b1 = uint8(((q4 shr 8'u32) shr sh) and 0x0F'u32)
      let b2 = uint8(((q4 shr 16'u32) shr sh) and 0x0F'u32)
      let b3 = uint8(((q4 shr 24'u32) shr sh) and 0x0F'u32)
      let outOff = dstBase + int(qIdx) * 4
      sW[outOff + 0] = hippoFloatToHalf(dl * iq4nlLut(b0))
      sW[outOff + 1] = hippoFloatToHalf(dl * iq4nlLut(b1))
      sW[outOff + 2] = hippoFloatToHalf(dl * iq4nlLut(b2))
      sW[outOff + 3] = hippoFloatToHalf(dl * iq4nlLut(b3))

  template wmmaLoadTileQ5K*(w: ptr UncheckedArray[uint8], sW: untyped,
                            gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    let nBlocks = nCols div 256'i32
    let blk = kBase shr 8'i32
    let kSub = (kBase shr 5'i32) and 7'i32
    let subPair = kSub shr 1'i32
    let isHigh = kSub and 1'i32
    let bs = int64(gRow) * int64(nBlocks) * 176'i64 + int64(blk) * 176'i64
    let ddm = hippoLoadU32(addr w[bs])
    let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
    let dMin = hippoHalfToFloat(uint16(ddm shr 16))
    var sc0, mn0, sc1, mn1: uint32
    getScaleMinK4PairWords(subPair, hippoLoadU32(addr w[bs + 4'i64]),
                           hippoLoadU32(addr w[bs + 8'i64]),
                           hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
    let d = if isHigh == 0'i32: dAll * cfloat(sc0) else: dAll * cfloat(sc1)
    let m = if isHigh == 0'i32: dMin * cfloat(mn0) else: dMin * cfloat(mn1)
    let qhByteBase = bs + 16'i64 + int64(wHalf * 16'i32)
    let qByteBase = bs + 48'i64 + int64(subPair * 32'i32 + wHalf * 16'i32)
    let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
    let qSh = uint32(isHigh * 4'i32)
    let hSh = uint32(kSub)
    wmmaUnroll4(qIdx):
      let q4 = hippoLoadU32(addr w[qByteBase + int64(qIdx * 4'i32)])
      let qh4 = hippoLoadU32(addr w[qhByteBase + int64(qIdx * 4'i32)])
      let outOff = dstBase + int(qIdx) * 4
      template unpackQ5(shB: uint32, idxOff: int) =
        let lb = (q4 shr shB) and 0xFF'u32
        let hb = (qh4 shr shB) and 0xFF'u32
        let qv = ((lb shr qSh) and 0x0F'u32) or (((hb shr hSh) and 1'u32) shl 4'u32)
        sW[outOff + idxOff] = hippoFloatToHalf(hippoFmaf(d, cfloat(qv), -m))
      unpackQ5(0'u32, 0)
      unpackQ5(8'u32, 1)
      unpackQ5(16'u32, 2)
      unpackQ5(24'u32, 3)

  template wmmaLoadTileQ6K*(w: ptr UncheckedArray[uint8], sW: untyped,
                            gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    let nBlocks = nCols div 256'i32
    let blk = kBase shr 8'i32
    let kSub = (kBase shr 5'i32) and 7'i32
    let h2 = kSub shr 2'i32
    let quad = kSub and 3'i32
    let bs = int64(gRow) * int64(nBlocks) * 210'i64 + int64(blk) * 210'i64
    let dScale = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8))
    let scVal = cfloat(cast[int8](w[bs + 192'i64 + int64(h2 * 8'i32 + quad * 2'i32 + wHalf)]))
    let scale = dScale * scVal
    let qlOff = bs + int64(h2 * 64'i32 + (quad and 1'i32) * 32'i32 + wHalf * 16'i32)
    let qhOff = bs + 128'i64 + int64(h2 * 32'i32 + wHalf * 16'i32)
    let qlShift = uint32((quad shr 1'i32) * 4'i32)
    let qhShift = uint32(quad * 2'i32)
    let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
    wmmaUnroll4(qIdx):
      let qlw = hippoLoadU32(addr w[qlOff + int64(qIdx * 4'i32)])
      let qhw = hippoLoadU32(addr w[qhOff + int64(qIdx * 4'i32)])
      let outOff = dstBase + int(qIdx) * 4
      template unpackQ6(shB: uint32, idxOff: int) =
        let lb = (qlw shr shB) and 0xFF'u32
        let hb = (qhw shr shB) and 0xFF'u32
        let qv = cint(((lb shr qlShift) and 0x0F'u32) or (((hb shr qhShift) and 3'u32) shl 4'u32)) - 32'i32
        sW[outOff + idxOff] = hippoFloatToHalf(scale * cfloat(qv))
      unpackQ6(0'u32, 0)
      unpackQ6(8'u32, 1)
      unpackQ6(16'u32, 2)
      unpackQ6(24'u32, 3)

  template wmmaLoadTile64Q4K*(w: ptr UncheckedArray[uint8], sW: untyped,
                              gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    ## Load a 64x64 Q4_K tile into LDS in one superblock header+qs pass using 64-bit loads.
    let nBlocks = nCols div 256'i32
    let blk = kBase shr 8'i32
    let subPair = (kBase shr 6'i32) and 3'i32
    let bs = int64(gRow) * int64(nBlocks) * 144'i64 + int64(blk) * 144'i64
    var sc0, mn0, sc1, mn1: uint32
    var ddm: uint32
    when declared(hippoLoadU64):
      let hdr0 = hippoLoadU64(addr w[bs])
      let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
      ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
      getScaleMinK4PairWords(subPair, uint32(hdr0 shr 32'u64),
                             uint32(hdr1 and 0xFFFFFFFF'u64),
                             uint32(hdr1 shr 32'u64), sc0, mn0, sc1, mn1)
    else:
      ddm = hippoLoadU32(addr w[bs])
      getScaleMinK4PairWords(subPair, hippoLoadU32(addr w[bs + 4'i64]),
                             hippoLoadU32(addr w[bs + 8'i64]),
                             hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
    let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
    let dMin = hippoHalfToFloat(uint16(ddm shr 16))
    let d0 = dAll * cfloat(sc0)
    let m0 = -(dMin * cfloat(mn0))
    let d1 = dAll * cfloat(sc1)
    let m1 = -(dMin * cfloat(mn1))
    let qByteBase = bs + 16'i64 + int64(subPair * 32'i32 + wHalf * 16'i32)
    let dstLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
    let dstHi = dstLo + 32
    template unpackQ4Word(q4: uint32, qOff: int) =
      let b0 = q4 and 0xFF'u32
      let b1 = (q4 shr 8'u32) and 0xFF'u32
      let b2 = (q4 shr 16'u32) and 0xFF'u32
      let b3 = q4 shr 24'u32
      sW[dstLo + qOff + 0] = hippoFloatToHalf(hippoFmaf(d0, cfloat(b0 and 0x0F'u32), m0))
      sW[dstLo + qOff + 1] = hippoFloatToHalf(hippoFmaf(d0, cfloat(b1 and 0x0F'u32), m0))
      sW[dstLo + qOff + 2] = hippoFloatToHalf(hippoFmaf(d0, cfloat(b2 and 0x0F'u32), m0))
      sW[dstLo + qOff + 3] = hippoFloatToHalf(hippoFmaf(d0, cfloat(b3 and 0x0F'u32), m0))
      sW[dstHi + qOff + 0] = hippoFloatToHalf(hippoFmaf(d1, cfloat(b0 shr 4'u32), m1))
      sW[dstHi + qOff + 1] = hippoFloatToHalf(hippoFmaf(d1, cfloat(b1 shr 4'u32), m1))
      sW[dstHi + qOff + 2] = hippoFloatToHalf(hippoFmaf(d1, cfloat(b2 shr 4'u32), m1))
      sW[dstHi + qOff + 3] = hippoFloatToHalf(hippoFmaf(d1, cfloat(b3 shr 4'u32), m1))
    when declared(hippoLoadU64):
      let q64a = hippoLoadU64(addr w[qByteBase])
      let q64b = hippoLoadU64(addr w[qByteBase + 8'i64])
      unpackQ4Word(uint32(q64a and 0xFFFFFFFF'u64), 0)
      unpackQ4Word(uint32(q64a shr 32'u64), 4)
      unpackQ4Word(uint32(q64b and 0xFFFFFFFF'u64), 8)
      unpackQ4Word(uint32(q64b shr 32'u64), 12)
    else:
      wmmaUnroll4(qIdx):
        unpackQ4Word(hippoLoadU32(addr w[qByteBase + int64(qIdx * 4'i32)]), int(qIdx) * 4)

  template wmmaLoadTile64IQ4XS*(w: ptr UncheckedArray[uint8], sW: untyped,
                                gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    ## Load a 64x64 IQ4_XS tile into LDS (2 threads/row, 1 sub-block of 32 elems per thread).
    let nBlocks = nCols div 256'i32
    let blk = kBase shr 8'i32
    let subPair = (kBase shr 6'i32) and 3'i32
    let ib = subPair * 2'i32 + wHalf
    let bs = int64(gRow) * int64(nBlocks) * 136'i64 + int64(blk) * 136'i64
    when declared(hippoLoadU64):
      let hdr = hippoLoadU64(addr w[bs])
    else:
      let hdr = uint64(hippoLoadU32(addr w[bs])) or (uint64(hippoLoadU32(addr w[bs + 4'i64])) shl 32'u64)
    let dl = iq4xsScaleFromHdr(hdr, ib)
    let qByteBase = bs + 8'i64 + int64(ib * 16'i32)
    let dstLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 32
    let dstHi = dstLo + 16
    template unpackIq4Word(q4: uint32, qOff: int) =
      let b0 = q4 and 0xFF'u32
      let b1 = (q4 shr 8'u32) and 0xFF'u32
      let b2 = (q4 shr 16'u32) and 0xFF'u32
      let b3 = q4 shr 24'u32
      sW[dstLo + qOff + 0] = hippoFloatToHalf(dl * iq4nlLut(uint8(b0 and 0x0F'u32)))
      sW[dstLo + qOff + 1] = hippoFloatToHalf(dl * iq4nlLut(uint8(b1 and 0x0F'u32)))
      sW[dstLo + qOff + 2] = hippoFloatToHalf(dl * iq4nlLut(uint8(b2 and 0x0F'u32)))
      sW[dstLo + qOff + 3] = hippoFloatToHalf(dl * iq4nlLut(uint8(b3 and 0x0F'u32)))
      sW[dstHi + qOff + 0] = hippoFloatToHalf(dl * iq4nlLut(uint8(b0 shr 4'u32)))
      sW[dstHi + qOff + 1] = hippoFloatToHalf(dl * iq4nlLut(uint8(b1 shr 4'u32)))
      sW[dstHi + qOff + 2] = hippoFloatToHalf(dl * iq4nlLut(uint8(b2 shr 4'u32)))
      sW[dstHi + qOff + 3] = hippoFloatToHalf(dl * iq4nlLut(uint8(b3 shr 4'u32)))
    when declared(hippoLoadU64):
      let q64a = hippoLoadU64(addr w[qByteBase])
      let q64b = hippoLoadU64(addr w[qByteBase + 8'i64])
      unpackIq4Word(uint32(q64a and 0xFFFFFFFF'u64), 0)
      unpackIq4Word(uint32(q64a shr 32'u64), 4)
      unpackIq4Word(uint32(q64b and 0xFFFFFFFF'u64), 8)
      unpackIq4Word(uint32(q64b shr 32'u64), 12)
    else:
      wmmaUnroll4(qIdx):
        unpackIq4Word(hippoLoadU32(addr w[qByteBase + int64(qIdx * 4'i32)]), int(qIdx) * 4)

  template wmmaLoadTile64Q5K*(w: ptr UncheckedArray[uint8], sW: untyped,
                              gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    ## Load a 64x64 Q5_K tile into LDS in one superblock header+qs+qh pass using 64-bit loads.
    let nBlocks = nCols div 256'i32
    let blk = kBase shr 8'i32
    let subPair = (kBase shr 6'i32) and 3'i32
    let bs = int64(gRow) * int64(nBlocks) * 176'i64 + int64(blk) * 176'i64
    var sc0, mn0, sc1, mn1: uint32
    var ddm: uint32
    when declared(hippoLoadU64):
      let hdr0 = hippoLoadU64(addr w[bs])
      let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
      ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
      getScaleMinK4PairWords(subPair, uint32(hdr0 shr 32),
                             uint32(hdr1 and 0xFFFFFFFF'u64),
                             uint32(hdr1 shr 32), sc0, mn0, sc1, mn1)
    else:
      ddm = hippoLoadU32(addr w[bs])
      getScaleMinK4PairWords(subPair, hippoLoadU32(addr w[bs + 4'i64]),
                             hippoLoadU32(addr w[bs + 8'i64]),
                             hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
    let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
    let dMin = hippoHalfToFloat(uint16(ddm shr 16))
    let d0 = dAll * cfloat(sc0)
    let m0 = -(dMin * cfloat(mn0))
    let d1 = dAll * cfloat(sc1)
    let m1 = -(dMin * cfloat(mn1))
    let qhByteBase = bs + 16'i64 + int64(wHalf * 16'i32)
    let qByteBase = bs + 48'i64 + int64(subPair * 32'i32 + wHalf * 16'i32)
    let dstLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
    let dstHi = dstLo + 32
    let hShLo = uint32(subPair * 2'i32)
    let hShHi = hShLo + 1'u32
    template unpackQ5Word(q4, qh4: uint32, qOff: int) =
      block:
        template unpackQ5Pair(shB: uint32, idxOff: int) =
          let lb = (q4 shr shB) and 0xFF'u32
          let hb = (qh4 shr shB) and 0xFF'u32
          let qvLo = (lb and 0x0F'u32) or (((hb shr hShLo) and 1'u32) shl 4'u32)
          let qvHi = (lb shr 4'u32) or (((hb shr hShHi) and 1'u32) shl 4'u32)
          sW[dstLo + qOff + idxOff] = hippoFloatToHalf(hippoFmaf(d0, cfloat(qvLo), m0))
          sW[dstHi + qOff + idxOff] = hippoFloatToHalf(hippoFmaf(d1, cfloat(qvHi), m1))
        unpackQ5Pair(0'u32, 0)
        unpackQ5Pair(8'u32, 1)
        unpackQ5Pair(16'u32, 2)
        unpackQ5Pair(24'u32, 3)
    when declared(hippoLoadU64):
      let qh64a = hippoLoadU64(addr w[qhByteBase])
      let qh64b = hippoLoadU64(addr w[qhByteBase + 8'i64])
      let q64a = hippoLoadU64(addr w[qByteBase])
      let q64b = hippoLoadU64(addr w[qByteBase + 8'i64])
      unpackQ5Word(uint32(q64a and 0xFFFFFFFF'u64), uint32(qh64a and 0xFFFFFFFF'u64), 0)
      unpackQ5Word(uint32(q64a shr 32'u64), uint32(qh64a shr 32'u64), 4)
      unpackQ5Word(uint32(q64b and 0xFFFFFFFF'u64), uint32(qh64b and 0xFFFFFFFF'u64), 8)
      unpackQ5Word(uint32(q64b shr 32'u64), uint32(qh64b shr 32'u64), 12)
    else:
      wmmaUnroll4(qIdx):
        unpackQ5Word(hippoLoadU32(addr w[qByteBase + int64(qIdx * 4'i32)]),
                     hippoLoadU32(addr w[qhByteBase + int64(qIdx * 4'i32)]), int(qIdx) * 4)

  template wmmaLoadTile64Q6K*(w: ptr UncheckedArray[uint8], sW: untyped,
                              gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    ## Load a 64x64 Q6_K tile into LDS sharing dScale and qh across two adjacent 32-col quads using 64-bit loads.
    let nBlocks = nCols div 256'i32
    let blk = kBase shr 8'i32
    let kPair = (kBase shr 6'i32) and 3'i32
    let h2 = kPair shr 1'i32
    let hiNib = kPair and 1'i32
    let quad0 = hiNib * 2'i32
    let quad1 = quad0 + 1'i32
    let bs = int64(gRow) * int64(nBlocks) * 210'i64 + int64(blk) * 210'i64
    let dScale = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8))
    let scBase = bs + 192'i64 + int64(h2 * 8'i32 + quad0 * 2'i32 + wHalf)
    let scale0 = dScale * cfloat(cast[int8](w[scBase]))
    let scale1 = dScale * cfloat(cast[int8](w[scBase + 2'i64]))
    let qlOff0 = bs + int64(h2 * 64'i32 + wHalf * 16'i32)
    let qlOff1 = qlOff0 + 32'i64
    let qhOff = bs + 128'i64 + int64(h2 * 32'i32 + wHalf * 16'i32)
    let qlShift = uint32(hiNib * 4'i32)
    let qhShift0 = uint32(quad0 * 2'i32)
    let qhShift1 = uint32(quad1 * 2'i32)
    let dstLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
    let dstHi = dstLo + 32
    template unpackQ6Word(qlw0, qlw1, qhw: uint32, qOff: int) =
      block:
        template unpackQ6Pair(shB: uint32, idxOff: int) =
          let lb0 = (qlw0 shr shB) and 0xFF'u32
          let lb1 = (qlw1 shr shB) and 0xFF'u32
          let hb = (qhw shr shB) and 0xFF'u32
          let qv0 = cint(((lb0 shr qlShift) and 0x0F'u32) or (((hb shr qhShift0) and 3'u32) shl 4'u32)) - 32'i32
          let qv1 = cint(((lb1 shr qlShift) and 0x0F'u32) or (((hb shr qhShift1) and 3'u32) shl 4'u32)) - 32'i32
          sW[dstLo + qOff + idxOff] = hippoFloatToHalf(scale0 * cfloat(qv0))
          sW[dstHi + qOff + idxOff] = hippoFloatToHalf(scale1 * cfloat(qv1))
        unpackQ6Pair(0'u32, 0)
        unpackQ6Pair(8'u32, 1)
        unpackQ6Pair(16'u32, 2)
        unpackQ6Pair(24'u32, 3)
    when declared(hippoLoadU64):
      let ql0a = hippoLoadU64(addr w[qlOff0]); let ql0b = hippoLoadU64(addr w[qlOff0 + 8'i64])
      let ql1a = hippoLoadU64(addr w[qlOff1]); let ql1b = hippoLoadU64(addr w[qlOff1 + 8'i64])
      let qha = hippoLoadU64(addr w[qhOff]); let qhb = hippoLoadU64(addr w[qhOff + 8'i64])
      unpackQ6Word(uint32(ql0a and 0xFFFFFFFF'u64), uint32(ql1a and 0xFFFFFFFF'u64), uint32(qha and 0xFFFFFFFF'u64), 0)
      unpackQ6Word(uint32(ql0a shr 32'u64), uint32(ql1a shr 32'u64), uint32(qha shr 32'u64), 4)
      unpackQ6Word(uint32(ql0b and 0xFFFFFFFF'u64), uint32(ql1b and 0xFFFFFFFF'u64), uint32(qhb and 0xFFFFFFFF'u64), 8)
      unpackQ6Word(uint32(ql0b shr 32'u64), uint32(ql1b shr 32'u64), uint32(qhb shr 32'u64), 12)
    else:
      wmmaUnroll4(qIdx):
        unpackQ6Word(hippoLoadU32(addr w[qlOff0 + int64(qIdx * 4'i32)]),
                     hippoLoadU32(addr w[qlOff1 + int64(qIdx * 4'i32)]),
                     hippoLoadU32(addr w[qhOff + int64(qIdx * 4'i32)]), int(qIdx) * 4)

  template wmmaLoadTile64Q6KCoal4*(w: ptr UncheckedArray[uint8], sW: untyped,
                                   rowBase, nCols, nRows, kBase, tid: cint) =
    ## Load a 64x64 Q6_K tile with 4 adjacent lanes per row (32-byte coalesced ql0/ql1/qh loads).
    block:
      let nBlocks = nCols div 256'i32
      let blk = kBase shr 8'i32
      let kPair = (kBase shr 6'i32) and 3'i32
      let h2 = kPair shr 1'i32
      let hiNib = kPair and 1'i32
      let quad0 = hiNib * 2'i32
      let quad1 = quad0 + 1'i32
      let q4 = tid and 3'i32
      let wHalf = q4 shr 1'i32
      let localRow0 = tid shr 2'i32
      let rowStride = int64(nBlocks) * 210'i64
      let blkOff = int64(blk) * 210'i64
      let qlOff0 = int64(h2 * 64'i32 + q4 * 8'i32)
      let qlOff1 = qlOff0 + 32'i64
      let qhOff = 128'i64 + int64(h2 * 32'i32 + q4 * 8'i32)
      let scOff = 192'i64 + int64(h2 * 8'i32 + quad0 * 2'i32 + wHalf)
      let qlShift = uint32(hiNib * 4'i32)
      let qhShift0 = uint32(quad0 * 2'i32)
      let qhShift1 = uint32(quad1 * 2'i32)
      template loadPass(rOff: static cint) =
        block:
          let lr = localRow0 + rOff
          let gRow = rowBase + lr
          let oLo = int(lr) * WmmaStride64 + int(q4) * 8
          let oHi = oLo + 32
          if gRow < nRows:
            let bs = int64(gRow) * rowStride + blkOff
            let dScale = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8))
            let scale0 = dScale * cfloat(cast[int8](w[bs + scOff]))
            let scale1 = dScale * cfloat(cast[int8](w[bs + scOff + 2'i64]))
            template unpack4(qlw0, qlw1, qhw: uint32, off: int) =
              block:
                template u1(shB: uint32, idxOff: int) =
                  let lb0 = (qlw0 shr shB) and 0xFF'u32
                  let lb1 = (qlw1 shr shB) and 0xFF'u32
                  let hb = (qhw shr shB) and 0xFF'u32
                  let qv0 = cint(((lb0 shr qlShift) and 0x0F'u32) or (((hb shr qhShift0) and 3'u32) shl 4'u32)) - 32'i32
                  let qv1 = cint(((lb1 shr qlShift) and 0x0F'u32) or (((hb shr qhShift1) and 3'u32) shl 4'u32)) - 32'i32
                  sW[oLo + off + idxOff] = hippoFloatToHalf(scale0 * cfloat(qv0))
                  sW[oHi + off + idxOff] = hippoFloatToHalf(scale1 * cfloat(qv1))
                u1(0'u32, 0); u1(8'u32, 1); u1(16'u32, 2); u1(24'u32, 3)
            when declared(hippoLoadU64):
              let ql0_64 = hippoLoadU64(addr w[bs + qlOff0])
              let ql1_64 = hippoLoadU64(addr w[bs + qlOff1])
              let qh_64 = hippoLoadU64(addr w[bs + qhOff])
              unpack4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
              unpack4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
            else:
              unpack4(hippoLoadU32(addr w[bs + qlOff0]), hippoLoadU32(addr w[bs + qlOff1]), hippoLoadU32(addr w[bs + qhOff]), 0)
              unpack4(hippoLoadU32(addr w[bs + qlOff0 + 4'i64]), hippoLoadU32(addr w[bs + qlOff1 + 4'i64]), hippoLoadU32(addr w[bs + qhOff + 4'i64]), 4)
          else:
            for j in 0 ..< 8:
              sW[oLo + j] = 0'u16
              sW[oHi + j] = 0'u16
      loadPass(0'i32)
      loadPass(32'i32)

  proc wmmaDevMemcpy*(dst, src: pointer, n: csize_t) {.importc: "__builtin_memcpy", nodecl.}

  const
    WmmaDevHelpersHeader = currentSourcePath()[0 ..< currentSourcePath().len - "kernels_quant.nim".len] & "wmma_dev_helpers.hpp"
  type
    WmmaX32Dev* {.importc: "WmmaX32Dev", header: WmmaDevHelpersHeader.} = object
    WmmaX16Dev* {.importc: "WmmaX16Dev", header: WmmaDevHelpersHeader.} = object
  proc wmmaPackHalf2Dev*(a, b: cfloat): uint32 {.importc: "wmmaPackHalf2Dev", header: WmmaDevHelpersHeader.}
  proc wmmaPackHalf4Dev*(a, b, c, d: cfloat): uint64 {.importc: "wmmaPackHalf4Dev", header: WmmaDevHelpersHeader.}
  proc wmmaPackBf16PairDev*(a, b: cfloat): uint32 {.importc: "wmmaPackBf16PairDev", header: WmmaDevHelpersHeader.}
  proc wmmaStoreF32x4Dev*(p: ptr cfloat, a, b, c, d: cfloat) {.importc: "wmmaStoreF32x4Dev", header: WmmaDevHelpersHeader.}
  proc wmmaPackBf16x4Dev*(a, b, c, d: cfloat): uint64 {.importc: "wmmaPackBf16x4Dev", header: WmmaDevHelpersHeader.}
  proc wmmaBf16ToF32Dev*(h: uint16): cfloat {.importc: "wmmaBf16ToF32Dev", header: WmmaDevHelpersHeader.}
  proc wmmaLoad32BOutDev*(dst: ptr WmmaX32Dev, src: ptr uint16, valid: cint) {.importc: "wmmaLoad32BOutDev", header: WmmaDevHelpersHeader.}
  proc wmmaStore32BToLdsDev*(dst: ptr uint16, v: ptr WmmaX32Dev) {.importc: "wmmaStore32BToLdsDev", header: WmmaDevHelpersHeader.}
  proc wmmaStore32BToLdsPairDev*(dst0, dst1: ptr uint16, v: ptr WmmaX32Dev) {.importc: "wmmaStore32BToLdsPairDev", header: WmmaDevHelpersHeader.}
  proc wmmaLoad16BOutDev*(dst: ptr WmmaX16Dev, src: ptr uint16, valid: cint) {.importc: "wmmaLoad16BOutDev", header: WmmaDevHelpersHeader.}
  proc wmmaStore16BToLdsDev*(dst: ptr uint16, v: ptr WmmaX16Dev) {.importc: "wmmaStore16BToLdsDev", header: WmmaDevHelpersHeader.}
  proc wmmaCopy32BToLdsDev*(dst, src: ptr uint16, valid: cint) {.importc: "wmmaCopy32BToLdsDev", header: WmmaDevHelpersHeader.}
  proc wmmaFastSigmoidDev*(x: cfloat): cfloat {.importc: "wmmaFastSigmoidDev", header: WmmaDevHelpersHeader.}
  proc wmmaFastSiluDev*(x: cfloat): cfloat {.importc: "wmmaFastSiluDev", header: WmmaDevHelpersHeader.}
  proc wmmaWarpAnyDev*(pred: cint): cint {.importc: "wmmaWarpAnyDev", header: WmmaDevHelpersHeader.}
  proc wmmaLoad16BNtDev*(dst: ptr WmmaX16Dev, src: ptr uint16) {.importc: "wmmaLoad16BNtDev", header: WmmaDevHelpersHeader.}
  proc wmmaStore16BNtDev*(dst: ptr uint16, lo, hi: uint64) {.importc: "wmmaStore16BNtDev", header: WmmaDevHelpersHeader.}
  proc wmmaFdot2Dev*(a, b: uint32, acc: cfloat): cfloat {.importc: "wmmaFdot2Dev", header: WmmaDevHelpersHeader.}
  proc wmmaHalf4DotF32Dev*(x4: uint64, a0, a1, a2, a3, acc: cfloat): cfloat {.importc: "wmmaHalf4DotF32Dev", header: WmmaDevHelpersHeader.}
  proc wmmaUnpackHalf2F32Dev*(a2: uint32, a0, a1: ptr cfloat) {.importc: "wmmaUnpackHalf2F32Dev", header: WmmaDevHelpersHeader.}
  proc wmmaUnpackHalf4F32Dev*(a4: uint64, a0, a1, a2, a3: ptr cfloat) {.importc: "wmmaUnpackHalf4F32Dev", header: WmmaDevHelpersHeader.}
  proc wmmaHalf4DotHalf4F32Dev*(a4, x4: uint64, acc: cfloat): cfloat {.importc: "wmmaHalf4DotHalf4F32Dev", header: WmmaDevHelpersHeader.}
  proc wmmaHalf4FmaBroadcastDev*(b4: uint64, t: cfloat, a0, a1, a2, a3: ptr cfloat) {.importc: "wmmaHalf4FmaBroadcastDev", header: WmmaDevHelpersHeader.}
  proc wmmaLoadU64PairDev*(src, lo, hi: pointer) {.importc: "wmmaLoadU64PairDev", header: WmmaDevHelpersHeader.}
  proc wmmaPermB32Dev*(hi, lo, sel: uint32): uint32 {.importc: "wmmaPermB32Dev", header: WmmaDevHelpersHeader.}
  proc wmmaPackSameHalf2Dev*(v: cfloat): uint32 {.importc: "wmmaPackSameHalf2Dev", header: WmmaDevHelpersHeader.}
  proc wmmaUnpackQ4Half2Dev*(bits02, dsH2, mdH2: uint32): uint32 {.importc: "wmmaUnpackQ4Half2Dev", header: WmmaDevHelpersHeader.}
  proc wmmaUnpackQ6Sub32Half2Dev*(bits02: uint32): uint32 {.importc: "wmmaUnpackQ6Sub32Half2Dev", header: WmmaDevHelpersHeader.}
  proc wmmaUnpackQ4LoHi4U64Dev*(q4w, ds0H2, md0H2, ds1H2, md1H2: uint32, outLo, outHi: ptr uint64) {.importc: "wmmaUnpackQ4LoHi4U64Dev", header: WmmaDevHelpersHeader.}
  proc wmmaUnpackQ5LoHi4U64Dev*(q4w, qh4w, hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2: uint32, outLo, outHi: ptr uint64) {.importc: "wmmaUnpackQ5LoHi4U64Dev", header: WmmaDevHelpersHeader.}
  proc wmmaUnpackQ6Half4U64Dev*(qlw, qhw, qlSh, qhSh, scH2: uint32): uint64 {.importc: "wmmaUnpackQ6Half4U64Dev", header: WmmaDevHelpersHeader.}
  proc wmmaUnpackQ8Half4U64Dev*(q4w, dH2: uint32): uint64 {.importc: "wmmaUnpackQ8Half4U64Dev", header: WmmaDevHelpersHeader.}
  proc wmmaDsSwizzleXor16F32Dev*(v: cfloat): cfloat {.importc: "wmmaDsSwizzleXor16F32Dev", header: WmmaDevHelpersHeader.}
  proc wmmaWarpAllReduceSumSwizzleDev*(v: cfloat): cfloat {.importc: "wmmaWarpAllReduceSumSwizzleDev", header: WmmaDevHelpersHeader.}
  proc wmmaAtomicAddF32Dev*(p: ptr cfloat, v: cfloat) {.importc: "wmmaAtomicAddF32Dev", header: WmmaDevHelpersHeader.}
  proc wmmaSchedBarrierDev*() {.importc: "wmmaSchedBarrierDev", header: WmmaDevHelpersHeader.}
  proc wmmaFastExp2fDev*(x: cfloat): cfloat {.importc: "wmmaFastExp2fDev", header: WmmaDevHelpersHeader.}
  proc wmmaLoadFrag16VecDev*(dst, src: pointer) {.importc: "wmmaLoadFrag16VecDev", header: WmmaDevHelpersHeader.}
  proc draftUnpackQ3ToFrag16Dev(fragPtr: pointer, w0, w1: uint32, d16: uint16) {.importc: "draftUnpackQ3ToFrag16Dev", header: WmmaDevHelpersHeader.}
  proc draftUnpackQ2ToFrag16Dev(fragPtr: pointer, w0: uint32, d16: uint16) {.importc: "draftUnpackQ2ToFrag16Dev", header: WmmaDevHelpersHeader.}
  proc draftUnpackQ4ToFrag16Dev(fragPtr: pointer, w0, w1: uint32, d16: uint16) {.importc: "draftUnpackQ4ToFrag16Dev", header: WmmaDevHelpersHeader.}

  template wmmaLoadFrag16Vec*(frag: var HippoWmmaHalf16, basePtr: pointer) =
    ## Vectorized 32-byte LDS fragment load (alignment-safe 128-bit/64-bit on CUDA, 2x ds_load_b128 on HIP).
    wmmaLoadFrag16VecDev(addr frag, basePtr)

  when HippoRuntime == "CUDA":
    type HippoWmmaTileFrag* = HippoCudaMmaFrag4

    template wmmaLoadTile16*(frag: var HippoWmmaTileFrag, tilePtr: ptr uint16, strideU16: int, lane16: cint) =
      ## Load 16x16 FP16 shared tile into native CUDA MMA fragment via ldmatrix.sync.aligned.m8n8.x4.shared.b16 (sm_80+).
      discard lane16
      frag = cCudaLdmatrix16x16(tilePtr, strideU16.cint)

    template wmmaLoadTile16Swz64*(frag: var HippoWmmaTileFrag, sBase: ptr uint16, rowOff, colOff: int) =
      ## Load 16x16 FP16 tile from XOR-swizzled 64-stride shared sW/sX with zero bank conflicts.
      frag = cCudaLdmatrix16x16Swz64(sBase, rowOff.cint, colOff.cint)

    template wmmaLoadTile16Swz256*(frag: var HippoWmmaTileFrag, sBase: ptr uint16, rowOff, colOff: int) =
      ## Load 16x16 FP16 tile from XOR-swizzled 256-stride shared sK with zero bank conflicts.
      frag = cCudaLdmatrix16x16Swz256(sBase, rowOff.cint, colOff.cint)

    template wmmaLoadTile16TransSwz256*(frag: var HippoWmmaTileFrag, sBase: ptr uint16, kOff, dOff: int) =
      ## Load transposed 16x16 FP16 tile from XOR-swizzled 256-stride row-major shared sV with zero bank conflicts.
      frag = cCudaLdmatrix16x16TransSwz256(sBase, kOff.cint, dOff.cint)

    template wmmaRescaleNativeRowPair*(c: var HippoWmmaFloat8, sRow0, sRow1: cfloat) =
      ## Rescale a native CUDA m16n8k16 accumulator by per-row scales (row0 in f[0,1,4,5], row1 in f[2,3,6,7], 0 shuffles).
      hippoWmmaSetF32(c, 0, hippoWmmaGetF32(c, 0) * sRow0)
      hippoWmmaSetF32(c, 1, hippoWmmaGetF32(c, 1) * sRow0)
      hippoWmmaSetF32(c, 2, hippoWmmaGetF32(c, 2) * sRow1)
      hippoWmmaSetF32(c, 3, hippoWmmaGetF32(c, 3) * sRow1)
      hippoWmmaSetF32(c, 4, hippoWmmaGetF32(c, 4) * sRow0)
      hippoWmmaSetF32(c, 5, hippoWmmaGetF32(c, 5) * sRow0)
      hippoWmmaSetF32(c, 6, hippoWmmaGetF32(c, 6) * sRow1)
      hippoWmmaSetF32(c, 7, hippoWmmaGetF32(c, 7) * sRow1)

    template wmmaLoadTile16Swz32*(frag: var HippoWmmaTileFrag, sBase: ptr uint16, rowOff, colOff: int) =
      ## Load 16x16 FP16 tile from XOR-swizzled 32-stride shared sVT with zero bank conflicts.
      frag = cCudaLdmatrix16x16Swz32(sBase, rowOff.cint, colOff.cint)

    template wmmaLoadTile16Swz128*(frag: var HippoWmmaTileFrag, sBase: ptr uint16, rowOff, colOff: int) =
      ## Load 16x16 FP16 tile from XOR-swizzled 128-stride shared memory with zero bank conflicts.
      frag = cCudaLdmatrix16x16Swz128(sBase, rowOff.cint, colOff.cint)

    template wmmaLoadTile16TransSwz128*(frag: var HippoWmmaTileFrag, sBase: ptr uint16, kOff, dOff: int) =
      ## Load transposed 16x16 FP16 tile from XOR-swizzled 128-stride shared memory with zero bank conflicts.
      frag = cCudaLdmatrix16x16TransSwz128(sBase, kOff.cint, dOff.cint)

    template wmmaLoadTile16TransSwz32*(frag: var HippoWmmaTileFrag, sBase: ptr uint16, kOff, dOff: int) =
      ## Load transposed 16x16 FP16 tile from XOR-swizzled 32-stride shared memory with zero bank conflicts.
      frag = cCudaLdmatrix16x16TransSwz32(sBase, kOff.cint, dOff.cint)

    template wmmaPackTileFromHalf16*(f: HippoWmmaHalf16): HippoWmmaTileFrag =
      ## Pack a row-major HippoWmmaHalf16 into native CUDA MMA fragment layout once before a loop.
      cCudaPackFrag4FromHalf16(f)

    template wmmaPackPToTile*(p0, p1, p2, p3, p4, p5, p6, p7: cfloat): HippoWmmaTileFrag =
      ## Directly pack RDNA3-layout softmax probabilities into native CUDA MMA fragment (12 shuffles, 4 half2).
      cCudaPackPToFrag4(p0, p1, p2, p3, p4, p5, p6, p7)

    template wmmaMmaNative*(a, b: HippoWmmaTileFrag, c: HippoWmmaFloat8): HippoWmmaFloat8 =
      ## Accumulate 16x16x16 FP16->FP32 in native CUDA m16n8k16 register layout (2 HMMAs, 0 warp shuffles).
      cCudaMmaNative16x16x16(a, b, c)

    template wmmaFinalizeAcc*(c: var HippoWmmaFloat8) =
      ## Transpose native CUDA m16n8k16 accumulator to RDNA3 epilogue layout ONCE after the K-loop.
      c = cCudaWmmaFinalizeToRdna3(c)

    template wmmaRescaleNativeAcc*(c: var HippoWmmaFloat8, sE0, sO0, sE1, sO1: cfloat) =
      ## Rescale a native CUDA m16n8k16 accumulator by per-column scales (q = 2*t, 2*t+1, 8+2*t, 8+2*t+1).
      hippoWmmaSetF32(c, 0, hippoWmmaGetF32(c, 0) * sE0)
      hippoWmmaSetF32(c, 1, hippoWmmaGetF32(c, 1) * sO0)
      hippoWmmaSetF32(c, 2, hippoWmmaGetF32(c, 2) * sE0)
      hippoWmmaSetF32(c, 3, hippoWmmaGetF32(c, 3) * sO0)
      hippoWmmaSetF32(c, 4, hippoWmmaGetF32(c, 4) * sE1)
      hippoWmmaSetF32(c, 5, hippoWmmaGetF32(c, 5) * sO1)
      hippoWmmaSetF32(c, 6, hippoWmmaGetF32(c, 6) * sE1)
      hippoWmmaSetF32(c, 7, hippoWmmaGetF32(c, 7) * sO1)
  else:
    type HippoWmmaTileFrag* = HippoWmmaHalf16

    template wmmaLoadTile16*(frag: var HippoWmmaTileFrag, tilePtr: ptr uint16, strideU16: int, lane16: cint) =
      ## Load 16x16 FP16 shared tile row into RDNA3 WMMA fragment via ds_load_b128.
      wmmaLoadFrag16Vec(frag, cast[pointer](cast[uint](tilePtr) + uint(int(lane16) * strideU16 * sizeof(uint16))))

    template wmmaPackTileFromHalf16*(f: HippoWmmaHalf16): HippoWmmaTileFrag =
      ## Identity on HIP (HippoWmmaTileFrag is HippoWmmaHalf16).
      f

    template wmmaMmaNative*(a, b: HippoWmmaTileFrag, c: HippoWmmaFloat8): HippoWmmaFloat8 =
      ## Execute native RDNA3 16x16x16 FP16->FP32 WMMA.
      hippoWmmaF32_16x16x16_f16(a, b, c)

    template wmmaFinalizeAcc*(c: var HippoWmmaFloat8) =
      ## No-op on HIP (accumulator is already in RDNA3 epilogue layout).
      discard

  template wmmaStoreHalf4U64*(dstArr: untyped, idx: int, a, b, c, d: cfloat) =
    ## Pack 4 FP32 values into 1 uint64 (4x FP16) via __floats2half2_rn for a single ds_store_b64 LDS write.
    cast[ptr uint64](addr dstArr[idx])[] = wmmaPackHalf4Dev(a, b, c, d)

  template wmmaLoadTile64Q6KCoal4_256*(w: ptr UncheckedArray[uint8], sW: untyped,
                                       rowBase, nCols, nRows, kBase, tid: cint) =
    ## Load a 64x64 Q6_K tile with 256 threads (4 adjacent lanes per row, 1 pass).
    block:
      let nBlocks = nCols div 256'i32
      let blk = kBase shr 8'i32
      let kPair = (kBase shr 6'i32) and 3'i32
      let h2 = kPair shr 1'i32
      let hiNib = kPair and 1'i32
      let quad0 = hiNib * 2'i32
      let quad1 = quad0 + 1'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let wHalf = q4 shr 1'i32
      let gRow = rowBase + lr
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let oHi = oLo + 32
      if gRow < nRows:
        let bs = int64(gRow) * int64(nBlocks) * 210'i64 + int64(blk) * 210'i64
        let dScale = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8))
        let scOff = 192'i64 + int64(h2 * 8'i32 + quad0 * 2'i32 + wHalf)
        let scale0 = dScale * cfloat(cast[int8](w[bs + scOff]))
        let scale1 = dScale * cfloat(cast[int8](w[bs + scOff + 2'i64]))
        let qlOff0 = int64(h2 * 64'i32 + q4 * 8'i32)
        let qlOff1 = qlOff0 + 32'i64
        let qhOff = 128'i64 + int64(h2 * 32'i32 + q4 * 8'i32)
        let qlShift = uint32(hiNib * 4'i32)
        let qhShift0 = uint32(quad0 * 2'i32)
        let qhShift1 = uint32(quad1 * 2'i32)
        template unpack4(qlw0, qlw1, qhw: uint32, off: int) =
          block:
            template u1(shB: uint32, idxOff: int) =
              let lb0 = (qlw0 shr shB) and 0xFF'u32
              let lb1 = (qlw1 shr shB) and 0xFF'u32
              let hb = (qhw shr shB) and 0xFF'u32
              let qv0 = cint(((lb0 shr qlShift) and 0x0F'u32) or (((hb shr qhShift0) and 3'u32) shl 4'u32)) - 32'i32
              let qv1 = cint(((lb1 shr qlShift) and 0x0F'u32) or (((hb shr qhShift1) and 3'u32) shl 4'u32)) - 32'i32
              sW[oLo + off + idxOff] = hippoFloatToHalf(scale0 * cfloat(qv0))
              sW[oHi + off + idxOff] = hippoFloatToHalf(scale1 * cfloat(qv1))
            u1(0'u32, 0); u1(8'u32, 1); u1(16'u32, 2); u1(24'u32, 3)
        when declared(hippoLoadU64):
          let ql0_64 = hippoLoadU64(addr w[bs + qlOff0])
          let ql1_64 = hippoLoadU64(addr w[bs + qlOff1])
          let qh_64 = hippoLoadU64(addr w[bs + qhOff])
          unpack4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          unpack4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          unpack4(hippoLoadU32(addr w[bs + qlOff0]), hippoLoadU32(addr w[bs + qlOff1]), hippoLoadU32(addr w[bs + qhOff]), 0)
          unpack4(hippoLoadU32(addr w[bs + qlOff0 + 4'i64]), hippoLoadU32(addr w[bs + qlOff1 + 4'i64]), hippoLoadU32(addr w[bs + qhOff + 4'i64]), 4)
      else:
        for j in 0 ..< 8:
          sW[oLo + j] = 0'u16
          sW[oHi + j] = 0'u16

  template wmmaLoadTile64Q4KCoal4_256*(w: ptr UncheckedArray[uint8], sW: untyped,
                                       rowBase, nCols, nRows, kBase, tid: cint) =
    ## Load a 64x64 Q4_K tile with 256 threads (4 threads/row, U64 header + ds_store_b64).
    block:
      let rLocal = tid shr 2'i32
      let qLane = tid and 3'i32
      let gRow = rowBase + rLocal
      let dstOff = int(rLocal) * WmmaStride64 + int(qLane * 16'i32)
      if gRow < nRows:
        let sb = kBase shr 8'i32
        let grp = (kBase and 255'i32) shr 6'i32
        let isHi = qLane shr 1'i32
        let subHalf = (qLane and 1'i32) * 16'i32
        let nBlocks = nCols shr 8'i32
        let blk = int64(gRow) * int64(nBlocks) * 144'i64 + int64(sb) * 144'i64
        when declared(hippoLoadU64):
          let hdr0 = hippoLoadU64(addr w[blk])
          let hdr1 = hippoLoadU64(addr w[blk + 8'i64])
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
          let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
          let sw2 = uint32(hdr1 shr 32'u64)
          let d = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmin = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(grp, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let sc = d * cfloat(if isHi == 0'i32: sc0 else: sc1)
          let mn = -dmin * cfloat(if isHi == 0'i32: mn0 else: mn1)
          let qsOff = blk + 16'i64 + int64(grp * 32'i32 + subHalf)
          let sh = uint32(isHi * 4'i32)
          let q0 = hippoLoadU64(addr w[qsOff])
          let q1 = hippoLoadU64(addr w[qsOff + 8'i64])
          template unpack4S(qw: uint32, off: int) =
            let v0 = hippoFmaf(sc, cfloat((qw shr sh) and 0xF'u32), mn)
            let v1 = hippoFmaf(sc, cfloat(((qw shr 8'u32) shr sh) and 0xF'u32), mn)
            let v2 = hippoFmaf(sc, cfloat(((qw shr 16'u32) shr sh) and 0xF'u32), mn)
            let v3 = hippoFmaf(sc, cfloat(((qw shr 24'u32) shr sh) and 0xF'u32), mn)
            wmmaStoreHalf4U64(sW, dstOff + off, v0, v1, v2, v3)
          unpack4S(uint32(q0 and 0xFFFFFFFF'u64), 0)
          unpack4S(uint32(q0 shr 32'u64), 4)
          unpack4S(uint32(q1 and 0xFFFFFFFF'u64), 8)
          unpack4S(uint32(q1 shr 32'u64), 12)
        else:
          let d = hippoHalfToFloat(uint16(w[blk]) or (uint16(w[blk + 1'i64]) shl 8))
          let dmin = hippoHalfToFloat(uint16(w[blk + 2'i64]) or (uint16(w[blk + 3'i64]) shl 8))
          let scIdx = grp * 2'i32 + isHi
          var scB, mB: uint32
          if scIdx < 4'i32:
            scB = uint32(w[blk + 4'i64 + int64(scIdx)]) and 63'u32
            mB = uint32(w[blk + 8'i64 + int64(scIdx)]) and 63'u32
          else:
            let j = scIdx - 4'i32
            let b0 = uint32(w[blk + 12'i64 + int64(j)])
            let b1 = uint32(w[blk + 4'i64 + int64(j)])
            let b2 = uint32(w[blk + 8'i64 + int64(j)])
            scB = (b0 and 0xF'u32) or ((b1 shr 6) shl 4)
            mB = (b0 shr 4) or ((b2 shr 6) shl 4)
          let sc = d * cfloat(scB)
          let mn = -dmin * cfloat(mB)
          let qsOff = blk + 16'i64 + int64(grp * 32'i32 + subHalf)
          let sh = uint32(isHi * 4'i32)
          for j in 0 ..< 16:
            let qb = uint32(w[qsOff + int64(j)])
            sW[dstOff + j] = hippoFloatToHalf(hippoFmaf(sc, cfloat((qb shr sh) and 0xF'u32), mn))
      else:
        for q in 0 ..< 4:
          cast[ptr uint64](addr sW[dstOff + q * 4])[] = 0'u64

  template wmmaLoadTile64IQ4XSCoal4_256*(w: ptr UncheckedArray[uint8], sW: untyped,
                                         rowBase, nCols, nRows, kBase, tid: cint) =
    ## Load a 64x64 IQ4_XS tile with 256 threads (4 threads/row, U64 header + branchless shfl LUT + ds_store_b64).
    block:
      let rLocal = tid shr 2'i32
      let qLane = tid and 3'i32
      let gRow = rowBase + rLocal
      let dstOff = int(rLocal) * WmmaStride64 + int(qLane * 16'i32)
      let inBounds = gRow < nRows
      let gRowSafe = if inBounds: gRow else: 0'i32
      let sb = kBase shr 8'i32
      let grp = (kBase and 255'i32) shr 6'i32
      let ib = grp * 2'i32 + (qLane shr 1'i32)
      let isHi = qLane and 1'i32
      let sh = uint32(isHi * 4'i32)
      let nBlocks = nCols shr 8'i32
      let blk = int64(gRowSafe) * int64(nBlocks) * 136'i64 + int64(sb) * 136'i64
      when declared(hippoLoadU64):
        let iqLut = iq4nlLut(uint8(tid and 15'i32))
        let hdr = hippoLoadU64(addr w[blk])
        let dl = if inBounds: iq4xsScaleFromHdr(hdr, ib) else: 0.0'f32
        let qsOff = blk + 8'i64 + int64(ib * 16'i32)
        template unpack4Iq(qw: uint32, off: int) =
          let v0 = dl * shfl(iqLut, cint((qw shr sh) and 0x0F'u32))
          let v1 = dl * shfl(iqLut, cint(((qw shr 8'u32) shr sh) and 0x0F'u32))
          let v2 = dl * shfl(iqLut, cint(((qw shr 16'u32) shr sh) and 0x0F'u32))
          let v3 = dl * shfl(iqLut, cint(((qw shr 24'u32) shr sh) and 0x0F'u32))
          wmmaStoreHalf4U64(sW, dstOff + off, v0, v1, v2, v3)
        block:
          let q0 = hippoLoadU64(addr w[qsOff])
          unpack4Iq(uint32(q0 and 0xFFFFFFFF'u64), 0)
          unpack4Iq(uint32(q0 shr 32'u64), 4)
        block:
          let q1 = hippoLoadU64(addr w[qsOff + 8'i64])
          unpack4Iq(uint32(q1 and 0xFFFFFFFF'u64), 8)
          unpack4Iq(uint32(q1 shr 32'u64), 12)
      else:
        if inBounds:
          let hdr = uint64(hippoLoadU32(addr w[blk])) or (uint64(hippoLoadU32(addr w[blk + 4'i64])) shl 32'u64)
          let dl = iq4xsScaleFromHdr(hdr, ib)
          let qsOff = blk + 8'i64 + int64(ib * 16'i32)
          for j in 0 ..< 16:
            let qb = uint32(w[qsOff + int64(j)])
            sW[dstOff + j] = hippoFloatToHalf(dl * iq4nlLut(uint8((qb shr sh) and 0x0F'u32)))
        else:
          for q in 0 ..< 4:
            cast[ptr uint64](addr sW[dstOff + q * 4])[] = 0'u64

  template wmmaLoadTile64Q5KCoal4_256*(w: ptr UncheckedArray[uint8], sW: untyped,
                                       rowBase, nCols, nRows, kBase, tid: cint) =
    ## Load a 64x64 Q5_K tile with 256 threads (4 threads/row, U64 header + ds_store_b64).
    block:
      let rLocal = tid shr 2'i32
      let qLane = tid and 3'i32
      let gRow = rowBase + rLocal
      let dstOff = int(rLocal) * WmmaStride64 + int(qLane * 16'i32)
      if gRow < nRows:
        let sb = kBase shr 8'i32
        let grp = (kBase and 255'i32) shr 6'i32
        let isHi = qLane shr 1'i32
        let subHalf = (qLane and 1'i32) * 16'i32
        let nBlocks = nCols shr 8'i32
        let blk = int64(gRow) * int64(nBlocks) * 176'i64 + int64(sb) * 176'i64
        when declared(hippoLoadU64):
          let hdr0 = hippoLoadU64(addr w[blk])
          let hdr1 = hippoLoadU64(addr w[blk + 8'i64])
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
          let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
          let sw2 = uint32(hdr1 shr 32'u64)
          let d = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmin = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(grp, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let sc = d * cfloat(if isHi == 0'i32: sc0 else: sc1)
          let mn = -dmin * cfloat(if isHi == 0'i32: mn0 else: mn1)
          let qsOff = blk + 48'i64 + int64(grp * 32'i32 + subHalf)
          let qhOff = blk + 16'i64 + int64(subHalf)
          let sh = uint32(isHi * 4'i32)
          let hbBit = uint32(grp * 2'i32 + isHi)
          let q0 = hippoLoadU64(addr w[qsOff])
          let q1 = hippoLoadU64(addr w[qsOff + 8'i64])
          let h0 = hippoLoadU64(addr w[qhOff])
          let h1 = hippoLoadU64(addr w[qhOff + 8'i64])
          template unpack4S5(qw, hw: uint32, off: int) =
            let v0 = hippoFmaf(sc, cfloat(((qw shr sh) and 0xF'u32) or (((hw shr hbBit) and 1'u32) shl 4'u32)), mn)
            let v1 = hippoFmaf(sc, cfloat((((qw shr 8'u32) shr sh) and 0xF'u32) or ((((hw shr 8'u32) shr hbBit) and 1'u32) shl 4'u32)), mn)
            let v2 = hippoFmaf(sc, cfloat((((qw shr 16'u32) shr sh) and 0xF'u32) or ((((hw shr 16'u32) shr hbBit) and 1'u32) shl 4'u32)), mn)
            let v3 = hippoFmaf(sc, cfloat((((qw shr 24'u32) shr sh) and 0xF'u32) or ((((hw shr 24'u32) shr hbBit) and 1'u32) shl 4'u32)), mn)
            wmmaStoreHalf4U64(sW, dstOff + off, v0, v1, v2, v3)
          unpack4S5(uint32(q0 and 0xFFFFFFFF'u64), uint32(h0 and 0xFFFFFFFF'u64), 0)
          unpack4S5(uint32(q0 shr 32'u64), uint32(h0 shr 32'u64), 4)
          unpack4S5(uint32(q1 and 0xFFFFFFFF'u64), uint32(h1 and 0xFFFFFFFF'u64), 8)
          unpack4S5(uint32(q1 shr 32'u64), uint32(h1 shr 32'u64), 12)
        else:
          let d = hippoHalfToFloat(uint16(w[blk]) or (uint16(w[blk + 1'i64]) shl 8))
          let dmin = hippoHalfToFloat(uint16(w[blk + 2'i64]) or (uint16(w[blk + 3'i64]) shl 8))
          let scIdx = grp * 2'i32 + isHi
          var scB, mB: uint32
          if scIdx < 4'i32:
            scB = uint32(w[blk + 4'i64 + int64(scIdx)]) and 63'u32
            mB = uint32(w[blk + 8'i64 + int64(scIdx)]) and 63'u32
          else:
            let j = scIdx - 4'i32
            let b0 = uint32(w[blk + 12'i64 + int64(j)])
            let b1 = uint32(w[blk + 4'i64 + int64(j)])
            let b2 = uint32(w[blk + 8'i64 + int64(j)])
            scB = (b0 and 0xF'u32) or ((b1 shr 6) shl 4)
            mB = (b0 shr 4) or ((b2 shr 6) shl 4)
          let sc = d * cfloat(scB)
          let mn = -dmin * cfloat(mB)
          let qsOff = blk + 48'i64 + int64(grp * 32'i32 + subHalf)
          let qhOff = blk + 16'i64 + int64(subHalf)
          let sh = uint32(isHi * 4'i32)
          let hbBit = uint32(grp * 2'i32 + isHi)
          for j in 0 ..< 16:
            let qb = uint32(w[qsOff + int64(j)])
            let hb = uint32(w[qhOff + int64(j)])
            let qv = ((qb shr sh) and 0xF'u32) or (((hb shr hbBit) and 1'u32) shl 4)
            sW[dstOff + j] = hippoFloatToHalf(hippoFmaf(sc, cfloat(qv), mn))
      else:
        for q in 0 ..< 4:
          cast[ptr uint64](addr sW[dstOff + q * 4])[] = 0'u64

  template wmmaLoadTile64Q8_0Coal4_256*(w: ptr UncheckedArray[uint8], sW: untyped,
                                        rowBase, nCols, nRows, kBase, tid: cint) =
    ## Load a 64x64 Q8_0 tile with 256 threads (4 threads/row, 16 elems/thread, zero idle threads).
    block:
      let rLocal = tid shr 2'i32
      let qLane = tid and 3'i32
      let gRow = rowBase + rLocal
      let dstOff = int(rLocal) * WmmaStride64 + int(qLane * 16'i32)
      if gRow < nRows:
        let blkIdx = (kBase shr 5'i32) + (qLane shr 1'i32)
        let nBlocks = nCols shr 5'i32
        let blk = int64(gRow) * int64(nBlocks) * 34'i64 + int64(blkIdx) * 34'i64
        let d = hippoHalfToFloat(uint16(w[blk]) or (uint16(w[blk + 1'i64]) shl 8))
        let subOff = blk + 2'i64 + int64((qLane and 1'i32) * 16'i32)
        when declared(hippoLoadU64):
          let q0 = hippoLoadU64(addr w[subOff])
          let q1 = hippoLoadU64(addr w[subOff + 8'i64])
          for j in 0 ..< 8:
            sW[dstOff + j] = hippoFloatToHalf(d * cfloat(cast[int8](uint8((q0 shr (j * 8)) and 0xFF'u64))))
            sW[dstOff + 8 + j] = hippoFloatToHalf(d * cfloat(cast[int8](uint8((q1 shr (j * 8)) and 0xFF'u64))))
        else:
          for j in 0 ..< 16:
            sW[dstOff + j] = hippoFloatToHalf(d * cfloat(cast[int8](w[subOff + int64(j)])))
      else:
        for j in 0 ..< 16:
          sW[dstOff + j] = 0'u16

  template wmmaLoadTileQ8_0(w: ptr UncheckedArray[uint8], sW: untyped,
                            gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    let nBlocks = nCols div 32'i32
    let blk = kBase shr 5'i32
    let bs = int64(gRow) * int64(nBlocks) * 34'i64 + int64(blk) * 34'i64
    let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
    let qByteBase = bs + 2'i64 + int64(wHalf * 16'i32)
    let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
    wmmaUnroll4(qIdx):
      let q4 = hippoLoadU32(addr w[qByteBase + int64(qIdx * 4'i32)])
      let outOff = dstBase + int(qIdx) * 4
      sW[outOff + 0] = hippoFloatToHalf(dScale * cfloat(cast[int8](q4 and 0xFF'u32)))
      sW[outOff + 1] = hippoFloatToHalf(dScale * cfloat(cast[int8]((q4 shr 8'u32) and 0xFF'u32)))
      sW[outOff + 2] = hippoFloatToHalf(dScale * cfloat(cast[int8]((q4 shr 16'u32) and 0xFF'u32)))
      sW[outOff + 3] = hippoFloatToHalf(dScale * cfloat(cast[int8](q4 shr 24'u32)))

  template wmmaLoadTile64Q8_0*(w: ptr UncheckedArray[uint8], sW: untyped,
                               gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    ## Load a 64x64 Q8_0 tile (two adjacent 32-elem blocks) into LDS using 64-bit loads.
    let nBlocks = nCols div 32'i32
    let blk0 = kBase shr 5'i32
    let bs0 = int64(gRow) * int64(nBlocks) * 34'i64 + int64(blk0) * 34'i64
    let bs1 = bs0 + 34'i64
    let d0 = hippoHalfToFloat(uint16(w[bs0]) or (uint16(w[bs0 + 1'i64]) shl 8))
    let d1 = hippoHalfToFloat(uint16(w[bs1]) or (uint16(w[bs1 + 1'i64]) shl 8))
    let qOff0 = bs0 + 2'i64 + int64(wHalf * 16'i32)
    let qOff1 = bs1 + 2'i64 + int64(wHalf * 16'i32)
    let dstLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
    let dstHi = dstLo + 32
    template unpackQ8Words(q0, q1: uint32, qOff: int) =
      sW[dstLo + qOff + 0] = hippoFloatToHalf(d0 * cfloat(cast[int8](q0 and 0xFF'u32)))
      sW[dstLo + qOff + 1] = hippoFloatToHalf(d0 * cfloat(cast[int8]((q0 shr 8'u32) and 0xFF'u32)))
      sW[dstLo + qOff + 2] = hippoFloatToHalf(d0 * cfloat(cast[int8]((q0 shr 16'u32) and 0xFF'u32)))
      sW[dstLo + qOff + 3] = hippoFloatToHalf(d0 * cfloat(cast[int8](q0 shr 24'u32)))
      sW[dstHi + qOff + 0] = hippoFloatToHalf(d1 * cfloat(cast[int8](q1 and 0xFF'u32)))
      sW[dstHi + qOff + 1] = hippoFloatToHalf(d1 * cfloat(cast[int8]((q1 shr 8'u32) and 0xFF'u32)))
      sW[dstHi + qOff + 2] = hippoFloatToHalf(d1 * cfloat(cast[int8]((q1 shr 16'u32) and 0xFF'u32)))
      sW[dstHi + qOff + 3] = hippoFloatToHalf(d1 * cfloat(cast[int8](q1 shr 24'u32)))
    when declared(hippoLoadU64):
      let q0a = hippoLoadU64(addr w[qOff0]); let q0b = hippoLoadU64(addr w[qOff0 + 8'i64])
      let q1a = hippoLoadU64(addr w[qOff1]); let q1b = hippoLoadU64(addr w[qOff1 + 8'i64])
      unpackQ8Words(uint32(q0a and 0xFFFFFFFF'u64), uint32(q1a and 0xFFFFFFFF'u64), 0)
      unpackQ8Words(uint32(q0a shr 32'u64), uint32(q1a shr 32'u64), 4)
      unpackQ8Words(uint32(q0b and 0xFFFFFFFF'u64), uint32(q1b and 0xFFFFFFFF'u64), 8)
      unpackQ8Words(uint32(q0b shr 32'u64), uint32(q1b shr 32'u64), 12)
    else:
      wmmaUnroll4(qIdx):
        unpackQ8Words(hippoLoadU32(addr w[qOff0 + int64(qIdx * 4'i32)]),
                      hippoLoadU32(addr w[qOff1 + int64(qIdx * 4'i32)]), int(qIdx) * 4)

  template wmmaLoadTileBF16(w: ptr UncheckedArray[uint8], sW: untyped,
                            gRow, wLocalRow, wHalf, nCols, kBase: cint) =
    let byteBase = (int64(gRow) * int64(nCols) + int64(kBase + wHalf * 16'i32)) * 2'i64
    let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
    wmmaUnroll8(qIdx):
      let u = hippoLoadU32(addr w[byteBase + int64(qIdx * 4'i32)])
      let outOff = dstBase + int(qIdx) * 2
      sW[outOff + 0] = hippoFloatToHalf(cast[cfloat](u shl 16'u32))
      sW[outOff + 1] = hippoFloatToHalf(cast[cfloat](u and 0xFFFF0000'u32))

  template defineWmmaPrefill32Kernel(procName: untyped, loadWTile: untyped) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## RDNA3/3.5 WMMA 16x16x16 FP16->FP32 quantized prefill GEMM (64 rows x 32 tokens/block).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn32.cint
      let wLocalRow = tid and 63'i32
      let wHalf = tid shr 6'i32
      let gRow = rowBase + wLocalRow

      let xLocalTok = tid shr 2'i32
      let xColOff = (tid and 3'i32) * 8'i32
      let gTok = tokBase + xLocalTok

      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)

      var c0 = hippoWmmaZeroF32()
      var c1 = hippoWmmaZeroF32()

      var kBase = 0'i32
      while kBase < nCols:
        if gRow < nRows:
          loadWTile(w, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
          for j in 0 ..< 16:
            sW[dstBase + j] = 0'u16

        let xDstBase = int(xLocalTok) * WmmaStride + int(xColOff)
        if gTok < seqLen:
          let xSrcBase = gTok * nCols + kBase + xColOff
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, xSrcBase, x0, x1, x2, x3)
          loadX4(x, xSrcBase + 4'i32, x4, x5, x6, x7)
          sX[xDstBase + 0] = hippoFloatToHalf(x0)
          sX[xDstBase + 1] = hippoFloatToHalf(x1)
          sX[xDstBase + 2] = hippoFloatToHalf(x2)
          sX[xDstBase + 3] = hippoFloatToHalf(x3)
          sX[xDstBase + 4] = hippoFloatToHalf(x4)
          sX[xDstBase + 5] = hippoFloatToHalf(x5)
          sX[xDstBase + 6] = hippoFloatToHalf(x6)
          sX[xDstBase + 7] = hippoFloatToHalf(x7)
        else:
          for j in 0 ..< 8:
            sX[xDstBase + j] = 0'u16

        hippoSyncthreads()

        let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride
        let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride
        let a1RowBase = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride

        template stepK(kOff: static int) =
          var fragB {.noinit.}: HippoWmmaHalf16
          var fragA0 {.noinit.}: HippoWmmaHalf16
          var fragA1 {.noinit.}: HippoWmmaHalf16
          for i in 0 ..< 16:
            hippoWmmaSetF16(fragB, i, sX[bRowBase + kOff + i])
            hippoWmmaSetF16(fragA0, i, sW[a0RowBase + kOff + i])
            hippoWmmaSetF16(fragA1, i, sW[a1RowBase + kOff + i])
          c0 = hippoWmmaF32_16x16x16_f16(fragB, fragA0, c0)
          c1 = hippoWmmaF32_16x16x16_f16(fragB, fragA1, c1)
        stepK(0)
        stepK(16)

        hippoSyncthreads()
        kBase = kBase + WmmaBk.cint

      let r0 = rowBase + warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase = tokBase + warpN * 16'i32 + laneHi
      for i in 0 ..< 8:
        let outTok = tBase + cint(i * 2)
        if outTok < seqLen:
          let outBase = outTok * nRows
          if r0 < nRows:
            dst[outBase + r0] = hippoWmmaGetF32(c0, i)
          if r1 < nRows:
            dst[outBase + r1] = hippoWmmaGetF32(c1, i)

  template wmmaStoreTile2x2Epilogue(dstData: ptr cfloat, outFp16Flag: cint,
                                    rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen: cint,
                                    c00, c01, c10, c11: HippoWmmaFloat8) =
    let r0 = rowBase + warpM * 32'i32 + lane16
    let r1 = r0 + 16'i32
    let tBase0 = tokBase + warpN * 32'i32 + laneHi
    let tBase1 = tBase0 + 16'i32
    if outFp16Flag != 0'i32:
      let dst16 = cast[ptr UncheckedArray[uint16]](dstData)
      for i in 0 ..< 8:
        let outTok0 = tBase0 + cint(i * 2)
        if outTok0 < seqLen:
          let outBase = outTok0 * nRows
          if r0 < nRows:
            dst16[outBase + r0] = hippoFloatToHalf(hippoWmmaGetF32(c00, i))
          if r1 < nRows:
            dst16[outBase + r1] = hippoFloatToHalf(hippoWmmaGetF32(c10, i))
        let outTok1 = tBase1 + cint(i * 2)
        if outTok1 < seqLen:
          let outBase = outTok1 * nRows
          if r0 < nRows:
            dst16[outBase + r0] = hippoFloatToHalf(hippoWmmaGetF32(c01, i))
          if r1 < nRows:
            dst16[outBase + r1] = hippoFloatToHalf(hippoWmmaGetF32(c11, i))
    else:
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      for i in 0 ..< 8:
        let outTok0 = tBase0 + cint(i * 2)
        if outTok0 < seqLen:
          let outBase = outTok0 * nRows
          if r0 < nRows:
            dst[outBase + r0] = hippoWmmaGetF32(c00, i)
          if r1 < nRows:
            dst[outBase + r1] = hippoWmmaGetF32(c10, i)
        let outTok1 = tBase1 + cint(i * 2)
        if outTok1 < seqLen:
          let outBase = outTok1 * nRows
          if r0 < nRows:
            dst[outBase + r0] = hippoWmmaGetF32(c01, i)
          if r1 < nRows:
            dst[outBase + r1] = hippoWmmaGetF32(c11, i)

  template wmmaStoreTile2x2EpilogueCoalNt(dstData: ptr cfloat, outFp16Flag: cint, sX: untyped,
                                          rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen: cint,
                                          c00, c01, c10, c11: var HippoWmmaFloat8,
                                          sStride: static int = WmmaStride64,
                                          nativeCuda: static bool = false) =
    ## Opt #103/#180: Coalesced 128-bit Non-Temporal FP16 epilogue reusing dead sX (0-shuffle native CUDA + 32-bit packed writes).
    if outFp16Flag != 0'i32 and (nRows and 63'i32) == 0'i32 and rowBase + 64'i32 <= nRows:
      let dst16 = cast[ptr UncheckedArray[uint16]](dstData)
      let eTid = cint(threadIdx.x)
      let eW = eTid shr 5'i32
      let eL = eTid and 31'i32
      when nativeCuda and HippoRuntime == "CUDA":
        let gE = eL shr 2'i32
        let t2 = (eL and 3'i32) shl 1'i32
        let cBase0 = (eW shr 2'i32) * 32'i32 + t2
        let cBase1 = cBase0 + 16'i32
        let t0a = (eW and 3'i32) * 32'i32 + gE
        let t0b = t0a + 8'i32
        let t1a = t0a + 16'i32
        let t1b = t0a + 24'i32
        template stNat(cv: HippoWmmaFloat8, rLo, rHi, colB: cint) =
          cast[ptr uint32](addr sX[int(rLo) * sStride + int(colB)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
          cast[ptr uint32](addr sX[int(rHi) * sStride + int(colB)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
          cast[ptr uint32](addr sX[int(rLo) * sStride + int(colB + 8'i32)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
          cast[ptr uint32](addr sX[int(rHi) * sStride + int(colB + 8'i32)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
        stNat(c00, t0a, t0b, cBase0)
        stNat(c10, t0a, t0b, cBase1)
        stNat(c01, t1a, t1b, cBase0)
        stNat(c11, t1a, t1b, cBase1)
      else:
        let lr0 = (eW shr 2'i32) * 32'i32 + (eL and 15'i32)
        let lr1 = lr0 + 16'i32
        let lt0 = (eW and 3'i32) * 32'i32 + (eL shr 4'i32)
        let lt1 = lt0 + 16'i32
        for i in 0 ..< 8:
          let t0 = lt0 + cint(i * 2)
          let t1 = lt1 + cint(i * 2)
          sX[int(t0) * sStride + int(lr0)] = hippoFloatToHalf(hippoWmmaGetF32(c00, i))
          sX[int(t0) * sStride + int(lr1)] = hippoFloatToHalf(hippoWmmaGetF32(c10, i))
          sX[int(t1) * sStride + int(lr0)] = hippoFloatToHalf(hippoWmmaGetF32(c01, i))
          sX[int(t1) * sStride + int(lr1)] = hippoFloatToHalf(hippoWmmaGetF32(c11, i))
      hippoSyncthreads()
      let cOff = (eTid and 7'i32) * 8'i32
      let tOff = eTid shr 3'i32
      var pass = 0'i32
      while pass < 4'i32:
        let lt = pass * 32'i32 + tOff
        let gt = tokBase + lt
        if gt < seqLen:
          let lo = cast[ptr uint64](addr sX[int(lt) * sStride + int(cOff)])[]
          let hi = cast[ptr uint64](addr sX[int(lt) * sStride + int(cOff) + 4])[]
          wmmaStore16BNtDev(addr dst16[gt * nRows + rowBase + cOff], lo, hi)
        pass = pass + 1'i32
    else:
      when nativeCuda and HippoRuntime == "CUDA":
        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
        wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
      wmmaStoreTile2x2Epilogue(dstData, outFp16Flag,
                               rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                               c00, c01, c10, c11)

  template defineWmmaPrefill64Kernel(procName: untyped, loadWTile: untyped) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen, outFp16Flag: cint) {.hippoGlobal.} =
      ## RDNA3/3.5 WMMA 16x16x16 FP16->FP32 quantized prefill GEMM (64 rows x 64 tokens/block, 2x2 tiles/warp).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride, uint16]
      var sX {.hippoShared16.}: array[WmmaBn64 * WmmaStride, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn64.cint
      let wLocalRow = tid shr 1'i32
      let wHalf = tid and 1'i32
      let gRow = rowBase + wLocalRow

      let xLocalTok = tid shr 1'i32
      let xHalf = tid and 1'i32
      let gTok = tokBase + xLocalTok

      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)

      var c00 = hippoWmmaZeroF32()
      var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32()
      var c11 = hippoWmmaZeroF32()

      var kBase = 0'i32
      while kBase < nCols:
        if gRow < nRows:
          loadWTile(w, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
          for j in 0 ..< 16:
            sW[dstBase + j] = 0'u16

        let xDstBase = int(xLocalTok) * WmmaStride + int(xHalf) * 16
        if gTok < seqLen:
          let xSrcBase = gTok * nCols + kBase + xHalf * 16'i32
          wmmaUnroll4(q):
            var x0, x1, x2, x3: cfloat
            loadX4(x, xSrcBase + q * 4'i32, x0, x1, x2, x3)
            let d = xDstBase + int(q) * 4
            sX[d + 0] = hippoFloatToHalf(x0)
            sX[d + 1] = hippoFloatToHalf(x1)
            sX[d + 2] = hippoFloatToHalf(x2)
            sX[d + 3] = hippoFloatToHalf(x3)
        else:
          for j in 0 ..< 16:
            sX[xDstBase + j] = 0'u16

        hippoSyncthreads()

        let b0RowBase = int(warpN * 32'i32 + lane16) * WmmaStride
        let b1RowBase = int(warpN * 32'i32 + 16'i32 + lane16) * WmmaStride
        let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride
        let a1RowBase = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride

        template stepK(kOff: static int) =
          var fragB0 {.noinit.}: HippoWmmaHalf16
          var fragB1 {.noinit.}: HippoWmmaHalf16
          var fragA0 {.noinit.}: HippoWmmaHalf16
          var fragA1 {.noinit.}: HippoWmmaHalf16
          for i in 0 ..< 16:
            hippoWmmaSetF16(fragB0, i, sX[b0RowBase + kOff + i])
            hippoWmmaSetF16(fragB1, i, sX[b1RowBase + kOff + i])
            hippoWmmaSetF16(fragA0, i, sW[a0RowBase + kOff + i])
            hippoWmmaSetF16(fragA1, i, sW[a1RowBase + kOff + i])
          c00 = hippoWmmaF32_16x16x16_f16(fragB0, fragA0, c00)
          c01 = hippoWmmaF32_16x16x16_f16(fragB1, fragA0, c01)
          c10 = hippoWmmaF32_16x16x16_f16(fragB0, fragA1, c10)
          c11 = hippoWmmaF32_16x16x16_f16(fragB1, fragA1, c11)
        stepK(0)
        stepK(16)

        hippoSyncthreads()
        kBase = kBase + WmmaBk.cint

      wmmaStoreTile2x2Epilogue(dstData, outFp16Flag,
                               rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                               c00, c01, c10, c11)

  template defineWmmaPrefill32Bk64Kernel(procName: untyped, loadWTile64: untyped) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## RDNA3/3.5 WMMA 16x16x16 Bk=64 quantized prefill GEMM (64 rows x 32 tokens/block, 2x fewer metadata loads & barriers).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn32.cint
      let wLocalRow = tid shr 1'i32
      let wHalf = tid and 1'i32
      let gRow = rowBase + wLocalRow
      let xLocalTok = tid shr 2'i32
      let xColOff = (tid and 3'i32) * 16'i32
      let gTok = tokBase + xLocalTok

      let w = cast[ptr UncheckedArray[uint8]](wData)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)

      var c0 = hippoWmmaZeroF32()
      var c1 = hippoWmmaZeroF32()
      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride64
      let a1RowBase = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride64

      var kBase = 0'i32
      while kBase < nCols:
        if gRow < nRows:
          loadWTile64(w, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
          for j in 0 ..< 16:
            sW[dLo + j] = 0'u16
            sW[dLo + 32 + j] = 0'u16

        let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
        if gTok < seqLen:
          let xSrc = gTok * nCols + kBase + xColOff
          wmmaUnroll4(q):
            var x0, x1, x2, x3: cfloat
            loadX4(x, xSrc + q * 4'i32, x0, x1, x2, x3)
            let d = xDstBase + int(q) * 4
            sX[d + 0] = hippoFloatToHalf(x0)
            sX[d + 1] = hippoFloatToHalf(x1)
            sX[d + 2] = hippoFloatToHalf(x2)
            sX[d + 3] = hippoFloatToHalf(x3)
        else:
          for j in 0 ..< 16:
            sX[xDstBase + j] = 0'u16
        hippoSyncthreads()

        template stepK(kOff: static int) =
          var fragB {.noinit.}: HippoWmmaHalf16
          var fragA0 {.noinit.}: HippoWmmaHalf16
          var fragA1 {.noinit.}: HippoWmmaHalf16
          for i in 0 ..< 16:
            hippoWmmaSetF16(fragB, i, sX[bRowBase + kOff + i])
            hippoWmmaSetF16(fragA0, i, sW[a0RowBase + kOff + i])
            hippoWmmaSetF16(fragA1, i, sW[a1RowBase + kOff + i])
          c0 = hippoWmmaF32_16x16x16_f16(fragB, fragA0, c0)
          c1 = hippoWmmaF32_16x16x16_f16(fragB, fragA1, c1)
        stepK(0)
        stepK(16)
        stepK(32)
        stepK(48)
        hippoSyncthreads()
        kBase = kBase + WmmaBk64.cint

      let r0 = rowBase + warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase = tokBase + warpN * 16'i32 + laneHi
      for i in 0 ..< 8:
        let outTok = tBase + cint(i * 2)
        if outTok < seqLen:
          let outBase = outTok * nRows
          if r0 < nRows:
            dst[outBase + r0] = hippoWmmaGetF32(c0, i)
          if r1 < nRows:
            dst[outBase + r1] = hippoWmmaGetF32(c1, i)

  template defineWmmaPrefill64Bk64Kernel(procName: untyped, loadWTile64: untyped,
                                         xIsFp16: static bool = false) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen, outFp16Flag: cint) {.hippoGlobal.} =
      ## RDNA3/3.5 & CUDA LDSM WMMA 16x16x16 Bk=64 quantized prefill GEMM (64x64, optional FP16 x/out).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn64 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn64.cint
      let wLocalRow = tid shr 1'i32
      let wHalf = tid and 1'i32
      let gRow = rowBase + wLocalRow
      let xRow0 = tid shr 2'i32
      let xQ = (tid and 3'i32) * 16'i32

      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)

      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
      let b0TileBase = int(warpN * 32'i32) * WmmaStride64
      let b1TileBase = int(warpN * 32'i32 + 16'i32) * WmmaStride64
      let a0TileBase = int(warpM * 32'i32) * WmmaStride64
      let a1TileBase = int(warpM * 32'i32 + 16'i32) * WmmaStride64

      var kBase = 0'i32
      while kBase < nCols:
        if gRow < nRows:
          loadWTile64(w, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
          for j in 0 ..< 16:
            sW[dLo + j] = 0'u16
            sW[dLo + 32 + j] = 0'u16

        # 4 adjacent lanes per token load 64 contiguous elems across 2 passes.
        template loadXPass(tOff: static cint) =
          block:
            let lt = xRow0 + tOff
            let gTok = tokBase + lt
            let dBase = int(lt) * WmmaStride64 + int(xQ)
            if gTok < seqLen:
              let xSrc = gTok * nCols + kBase + xQ
              when xIsFp16:
                wmmaCopy32BToLdsDev(addr sX[dBase], addr x16[xSrc], 1'i32)
              else:
                wmmaUnroll4(q):
                  var x0, x1, x2, x3: cfloat
                  loadX4(x, xSrc + q * 4'i32, x0, x1, x2, x3)
                  wmmaStoreHalf4U64(sX, dBase + int(q) * 4, x0, x1, x2, x3)
            else:
              for q in 0 ..< 4:
                cast[ptr uint64](addr sX[dBase + q * 4])[] = 0'u64
        loadXPass(0'i32)
        loadXPass(32'i32)
        hippoSyncthreads()

        template stepK(kOff: static int) =
          var fragA0 {.noinit.}: HippoWmmaTileFrag
          var fragA1 {.noinit.}: HippoWmmaTileFrag
          var fragB0 {.noinit.}: HippoWmmaTileFrag
          var fragB1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragA0, addr sW[a0TileBase + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fragA1, addr sW[a1TileBase + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fragB0, addr sX[b0TileBase + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fragB1, addr sX[b1TileBase + kOff], WmmaStride64, lane16)
          c00 = wmmaMmaNative(fragB0, fragA0, c00)
          c01 = wmmaMmaNative(fragB1, fragA0, c01)
          c10 = wmmaMmaNative(fragB0, fragA1, c10)
          c11 = wmmaMmaNative(fragB1, fragA1, c11)
        stepK(0)
        stepK(16)
        stepK(32)
        stepK(48)
        hippoSyncthreads()
        kBase = kBase + WmmaBk64.cint

      wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
      wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
      wmmaStoreTile2x2Epilogue(dstData, outFp16Flag,
                               rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                               c00, c01, c10, c11)

  template defineWmmaPrefill64x128Kernel(procName: untyped, loadWTile64_256: untyped,
                                         xIsFp16: static bool = false) =
    proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen, outFp16Flag, mBlocks, nBlocks, groupN: cint) {.hippoGlobal.} =
      ## RDNA3/3.5 & CUDA LDSM 256T WMMA 64x128 Bk=64 quantized prefill GEMM (VGPR-pipelined FP16 x, 2D L2 swizzle).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[128 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 2'i32
      let warpN = warpId and 3'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let linId = cint(blockIdx.x)
      var mb, nb: cint
      if groupN <= 1'i32:
        nb = linId div mBlocks
        mb = linId - nb * mBlocks
      else:
        let grpSize = mBlocks * groupN
        let grpId = linId div grpSize
        let rem = linId - grpId * grpSize
        let nStart = grpId * groupN
        let curGN = min(groupN, nBlocks - nStart)
        mb = rem div curGN
        nb = nStart + (rem - mb * curGN)
      let rowBase = mb * WmmaBm.cint
      let tokBase = nb * 128'i32
      let xRow0 = tid shr 2'i32
      let xQ = (tid and 3'i32) * 16'i32

      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
        let gTok0 = tokBase + xRow0
        let gTok1 = tokBase + xRow0 + 64'i32
        let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
        let okT1 = if gTok1 < seqLen: 1'i32 else: 0'i32
        let dBaseX0 = int(xRow0) * WmmaStride64 + int(xQ)
        let dBaseX1 = int(xRow0 + 64'i32) * WmmaStride64 + int(xQ)
        var xv0 {.noinit.}: WmmaX32Dev
        var xv1 {.noinit.}: WmmaX32Dev
        wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * nCols + xQ], okT0)
        wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * nCols + xQ], okT1)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)

      var c00 = hippoWmmaZeroF32()
      var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32()
      var c11 = hippoWmmaZeroF32()
      let b0TileBase = int(warpN * 32'i32) * WmmaStride64
      let b1TileBase = int(warpN * 32'i32 + 16'i32) * WmmaStride64
      let a0TileBase = int(warpM * 32'i32) * WmmaStride64
      let a1TileBase = int(warpM * 32'i32 + 16'i32) * WmmaStride64

      var kBase = 0'i32
      while kBase < nCols:
        loadWTile64_256(w, sW, rowBase, nCols, nRows, kBase, tid)

        when xIsFp16:
          wmmaStore32BToLdsDev(addr sX[dBaseX0], addr xv0)
          wmmaStore32BToLdsDev(addr sX[dBaseX1], addr xv1)
        else:
          template loadXPass(tOff: static cint) =
            block:
              let lt = xRow0 + tOff
              let gTok = tokBase + lt
              let dBase = int(lt) * WmmaStride64 + int(xQ)
              if gTok < seqLen:
                let xSrc = gTok * nCols + kBase + xQ
                wmmaUnroll4(q):
                  var x0, x1, x2, x3: cfloat
                  loadX4(x, xSrc + q * 4'i32, x0, x1, x2, x3)
                  wmmaStoreHalf4U64(sX, dBase + int(q) * 4, x0, x1, x2, x3)
              else:
                for q in 0 ..< 4:
                  cast[ptr uint64](addr sX[dBase + q * 4])[] = 0'u64
          loadXPass(0'i32)
          loadXPass(64'i32)
        hippoSyncthreads()

        when xIsFp16:
          let nxtCol = kBase + WmmaBk64.cint
          if nxtCol < nCols:
            wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * nCols + nxtCol + xQ], okT0)
            wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * nCols + nxtCol + xQ], okT1)

        template stepK(kOff: static int) =
          var fragA0 {.noinit.}: HippoWmmaTileFrag
          var fragA1 {.noinit.}: HippoWmmaTileFrag
          var fragB0 {.noinit.}: HippoWmmaTileFrag
          var fragB1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragA0, addr sW[a0TileBase + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fragA1, addr sW[a1TileBase + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fragB0, addr sX[b0TileBase + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fragB1, addr sX[b1TileBase + kOff], WmmaStride64, lane16)
          c00 = wmmaMmaNative(fragB0, fragA0, c00)
          c01 = wmmaMmaNative(fragB1, fragA0, c01)
          c10 = wmmaMmaNative(fragB0, fragA1, c10)
          c11 = wmmaMmaNative(fragB1, fragA1, c11)
        stepK(0)
        stepK(16)
        stepK(32)
        stepK(48)
        hippoSyncthreads()
        kBase = kBase + WmmaBk64.cint

      wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
      wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
      wmmaStoreTile2x2Epilogue(dstData, outFp16Flag,
                               rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                               c00, c01, c10, c11)

  when HippoRuntime == "CUDA":
    {.pragma: hippoGlobalLb256x3, exportc, codegenDecl: "__global__ __launch_bounds__(256, 3) $# $#$#".}
  elif HippoRuntime == "HIP":
    {.pragma: hippoGlobalLb256x3, exportc, codegenDecl: "__global__ $# $#$#".}
  else:
    {.pragma: hippoGlobalLb256x3.}

  template wmmaStoreTile2x2Cuda0ShflEpilogue(dstData: ptr cfloat, outFp16Flag: cint, sX: untyped,
                                             tid, lane, warpM, warpN, rowBase, tokBase, nRows, seqLen: cint,
                                             c00, c01, c10, c11: var HippoWmmaFloat8,
                                             sStride: static int = 64) =
    ## Opt #202/#203: Zero-shuffle CUDA FP32/FP16 epilogue (coalesced STG.128 NT when aligned, direct paired stores on tail; 0 SHFL).
    let cg = lane shr 2'i32
    let ct2 = (lane and 3'i32) shl 1'i32
    if outFp16Flag == 0'i32:
      let dstF = cast[ptr UncheckedArray[cfloat]](dstData)
      let evenRows = (nRows and 1'i32) == 0'i32
      template stF32Pair(t, r: cint, v0, v1: cfloat) =
        if t < seqLen:
          if evenRows and r + 1'i32 < nRows:
            let idx = int64(t) * int64(nRows) + int64(r)
            let p = uint64(cast[uint32](v0)) or (uint64(cast[uint32](v1)) shl 32'u64)
            cast[ptr uint64](addr dstF[idx])[] = p
          else:
            if r < nRows:
              dstF[int64(t) * int64(nRows) + int64(r)] = v0
            if r + 1'i32 < nRows:
              dstF[int64(t) * int64(nRows) + int64(r + 1'i32)] = v1
      template stF32Tile(cv: untyped, tBase, rBase: cint) =
        block:
          let t0 = tBase + cg
          let t1 = t0 + 8'i32
          let rLo = rBase + ct2
          let rHi = rLo + 8'i32
          stF32Pair(t0, rLo, hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
          stF32Pair(t1, rLo, hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
          stF32Pair(t0, rHi, hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
          stF32Pair(t1, rHi, hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
      stF32Tile(c00, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32)
      stF32Tile(c01, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32)
      stF32Tile(c10, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32 + 16'i32)
      stF32Tile(c11, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32 + 16'i32)
    elif (nRows and 63'i32) == 0'i32 and rowBase + 64'i32 <= nRows:
      let dst16 = cast[ptr UncheckedArray[uint16]](dstData)
      let cBase0 = warpM * 32'i32 + ct2
      let cBase1 = cBase0 + 16'i32
      let t0a = warpN * 32'i32 + cg
      let t0b = t0a + 8'i32
      let t1a = t0a + 16'i32
      let t1b = t0a + 24'i32
      template stNat(cv: HippoWmmaFloat8, rLo, rHi, colB: cint) =
        cast[ptr uint32](addr sX[int(rLo) * sStride + int(colB)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
        cast[ptr uint32](addr sX[int(rHi) * sStride + int(colB)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
        cast[ptr uint32](addr sX[int(rLo) * sStride + int(colB + 8'i32)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
        cast[ptr uint32](addr sX[int(rHi) * sStride + int(colB + 8'i32)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
      stNat(c00, t0a, t0b, cBase0)
      stNat(c10, t0a, t0b, cBase1)
      stNat(c01, t1a, t1b, cBase0)
      stNat(c11, t1a, t1b, cBase1)
      hippoSyncthreads()
      let cOff = (tid and 7'i32) * 8'i32
      let tOff = tid shr 3'i32
      var pass = 0'i32
      while pass < 4'i32:
        let lt = pass * 32'i32 + tOff
        let gt = tokBase + lt
        if gt < seqLen:
          let lo = cast[ptr uint64](addr sX[int(lt) * sStride + int(cOff)])[]
          let hi = cast[ptr uint64](addr sX[int(lt) * sStride + int(cOff) + 4])[]
          wmmaStore16BNtDev(addr dst16[int64(gt) * int64(nRows) + int64(rowBase + cOff)], lo, hi)
        pass = pass + 1'i32
    else:
      let dst16 = cast[ptr UncheckedArray[uint16]](dstData)
      let evenRows = (nRows and 1'i32) == 0'i32
      template stF16Pair(t, r: cint, v0, v1: cfloat) =
        if t < seqLen:
          if evenRows and r + 1'i32 < nRows:
            cast[ptr uint32](addr dst16[int64(t) * int64(nRows) + int64(r)])[] = wmmaPackHalf2Dev(v0, v1)
          else:
            if r < nRows:
              dst16[int64(t) * int64(nRows) + int64(r)] = hippoFloatToHalf(v0)
            if r + 1'i32 < nRows:
              dst16[int64(t) * int64(nRows) + int64(r + 1'i32)] = hippoFloatToHalf(v1)
      template stF16Tile(cv: untyped, tBase, rBase: cint) =
        block:
          let t0 = tBase + cg
          let t1 = t0 + 8'i32
          let rLo = rBase + ct2
          let rHi = rLo + 8'i32
          stF16Pair(t0, rLo, hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
          stF16Pair(t1, rLo, hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
          stF16Pair(t0, rHi, hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
          stF16Pair(t1, rHi, hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
      stF16Tile(c00, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32)
      stF16Tile(c01, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32)
      stF16Tile(c10, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32 + 16'i32)
      stF16Tile(c11, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32 + 16'i32)

  {.push stackTrace: off, checks: off.}
  proc linearQ4KWmma64x128F16XKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                     nCols, nRows, seqLen, outFp16Flag, mBlocks, nBlocks, groupN: cint) {.hippoGlobal.} =
    ## Opt #98/#170/#180/#205: 256T PipeW+PipeX WMMA 64x128 Q4_K F16-X prefill GEMM with Swz64 ldmatrix & 0-shuffle CUDA epilogue.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
    var sX {.hippoShared16.}: array[128 * Stride64, uint16]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 2'i32
    let warpN = warpId and 3'i32
    when HippoRuntime != "CUDA":
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

    let linId = cint(blockIdx.x)
    var mb, nb: cint
    if groupN <= 1'i32:
      nb = linId div mBlocks
      mb = linId - nb * mBlocks
    else:
      let grpSize = mBlocks * groupN
      let grpId = linId div grpSize
      let rem = linId - grpId * grpSize
      let nStart = grpId * groupN
      let curGN = min(groupN, nBlocks - nStart)
      mb = rem div curGN
      nb = nStart + (rem - mb * curGN)
    let rowBase = mb * WmmaBm.cint
    let tokBase = nb * 128'i32
    let lr = tid shr 2'i32
    let q4 = tid and 3'i32
    let gRow = rowBase + lr
    let okRow = gRow < nRows
    let xQ = q4 * 16'i32
    let gTok0 = tokBase + lr
    let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
    let okT1 = if gTok0 + 64'i32 < seqLen: 1'i32 else: 0'i32
    let swzL = when HippoRuntime == "CUDA": (lr and 7'i32) shl 3'i32 else: 0'i32
    let dBaseX0a = lr * Stride64.cint + (xQ xor swzL)
    let dBaseX0b = when HippoRuntime == "CUDA": dBaseX0a xor 8'i32 else: dBaseX0a + 8'i32
    let oLo0 = lr * Stride64.cint + ((q4 * 8'i32) xor swzL)
    let oLo1 = when HippoRuntime == "CUDA": oLo0 xor 32'i32 else: oLo0 + 32'i32
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x16 = cast[ptr UncheckedArray[uint16]](xData)

    var c00 = hippoWmmaZeroF32()
    var c01 = hippoWmmaZeroF32()
    var c10 = hippoWmmaZeroF32()
    var c11 = hippoWmmaZeroF32()
    let b0RowOff = int(warpN * 32'i32)
    let a0RowOff = int(warpM * 32'i32)
    when HippoRuntime != "CUDA":
      let b0TileBase = b0RowOff * Stride64
      let a0TileBase = a0RowOff * Stride64

    var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 144'i64
    var xRow0 = int64(gTok0) * int64(nCols) + int64(xQ)

    var xv0 {.noinit.}: WmmaX32Dev
    var xv1 {.noinit.}: WmmaX32Dev
    wmmaLoad32BOutDev(addr xv0, addr x16[xRow0], okT0)
    wmmaLoad32BOutDev(addr xv1, addr x16[xRow0 + (int64(nCols) shl 6'i64)], okT1)

    var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
    var qb0 = 0'u64; var qb1 = 0'u64; var qb2 = 0'u64; var qb3 = 0'u64
    template prefetchQ4Blk(bs: int64) =
      if okRow:
        when declared(hippoLoadU64):
          let ha = hippoLoadU64Aligned(addr w[bs]); let hb = hippoLoadU64Aligned(addr w[bs + 8'i64])
          h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
          h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
          let qBase = bs + 16'i64 + int64(q4 * 8'i32)
          qb0 = hippoLoadU64Aligned(addr w[qBase])
          qb1 = hippoLoadU64Aligned(addr w[qBase + 32'i64])
          qb2 = hippoLoadU64Aligned(addr w[qBase + 64'i64])
          qb3 = hippoLoadU64Aligned(addr w[qBase + 96'i64])
        else:
          h0 = hippoLoadU32Aligned(addr w[bs]); h1 = hippoLoadU32Aligned(addr w[bs + 4'i64])
          h2 = hippoLoadU32Aligned(addr w[bs + 8'i64]); h3 = hippoLoadU32Aligned(addr w[bs + 12'i64])
          let qBase = bs + 16'i64 + int64(q4 * 8'i32)
          qb0 = uint64(hippoLoadU32Aligned(addr w[qBase])) or (uint64(hippoLoadU32Aligned(addr w[qBase + 4'i64])) shl 32'u64)
          qb1 = uint64(hippoLoadU32Aligned(addr w[qBase + 32'i64])) or (uint64(hippoLoadU32Aligned(addr w[qBase + 36'i64])) shl 32'u64)
          qb2 = uint64(hippoLoadU32Aligned(addr w[qBase + 64'i64])) or (uint64(hippoLoadU32Aligned(addr w[qBase + 68'i64])) shl 32'u64)
          qb3 = uint64(hippoLoadU32Aligned(addr w[qBase + 96'i64])) or (uint64(hippoLoadU32Aligned(addr w[qBase + 100'i64])) shl 32'u64)
    prefetchQ4Blk(bsCur)

    var kCol = 0'i32
    while kCol < nCols:
      let sp = (kCol shr 6'i32) and 3'i32
      let q64 = if sp == 0'i32: qb0 elif sp == 1'i32: qb1 elif sp == 2'i32: qb2 else: qb3
      if okRow:
        let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
        let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
        let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
        let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
        let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
        wmmaUnpackQ4LoHi4U64Dev(uint32(q64 and 0xFFFFFFFF'u64), ds0H2, md0H2, ds1H2, md1H2,
                                cast[ptr uint64](addr sW[oLo0]),
                                cast[ptr uint64](addr sW[oLo1]))
        wmmaUnpackQ4LoHi4U64Dev(uint32(q64 shr 32'u64), ds0H2, md0H2, ds1H2, md1H2,
                                cast[ptr uint64](addr sW[oLo0 + 4'i32]),
                                cast[ptr uint64](addr sW[oLo1 + 4'i32]))
      else:
        cast[ptr uint64](addr sW[oLo0])[] = 0'u64; cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = 0'u64
        cast[ptr uint64](addr sW[oLo1])[] = 0'u64; cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = 0'u64
      when HippoRuntime == "CUDA":
        wmmaStore32BToLdsPairDev(addr sX[dBaseX0a], addr sX[dBaseX0b], addr xv0)
        wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr sX[dBaseX0b + 64'i32 * Stride64.cint], addr xv1)
      else:
        wmmaStore32BToLdsDev(addr sX[dBaseX0a], addr xv0)
        wmmaStore32BToLdsDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr xv1)
      hippoSyncthreads()

      let nxtCol = kCol + 64'i32
      if nxtCol < nCols:
        xRow0 = xRow0 + 64'i64
        wmmaLoad32BOutDev(addr xv0, addr x16[xRow0], okT0)
        wmmaLoad32BOutDev(addr xv1, addr x16[xRow0 + (int64(nCols) shl 6'i64)], okT1)
        if sp == 3'i32:
          bsCur = bsCur + 144'i64
          prefetchQ4Blk(bsCur)

      template stepK(kOff: static int) =
        var fragA {.noinit.}: HippoWmmaTileFrag
        var fragB0 {.noinit.}: HippoWmmaTileFrag
        var fragB1 {.noinit.}: HippoWmmaTileFrag
        when HippoRuntime == "CUDA":
          wmmaLoadTile16Swz64(fragB0, addr sX[0], b0RowOff, kOff)
          wmmaLoadTile16Swz64(fragB1, addr sX[0], b0RowOff + 16, kOff)
          wmmaLoadTile16Swz64(fragA, addr sW[0], a0RowOff, kOff)
        else:
          wmmaLoadTile16(fragB0, addr sX[b0TileBase + kOff], Stride64, lane16)
          wmmaLoadTile16(fragB1, addr sX[b0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
          wmmaLoadTile16(fragA, addr sW[a0TileBase + kOff], Stride64, lane16)
        c00 = wmmaMmaNative(fragB0, fragA, c00)
        c01 = wmmaMmaNative(fragB1, fragA, c01)
        when HippoRuntime == "CUDA":
          wmmaLoadTile16Swz64(fragA, addr sW[0], a0RowOff + 16, kOff)
        else:
          wmmaLoadTile16(fragA, addr sW[a0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
        c10 = wmmaMmaNative(fragB0, fragA, c10)
        c11 = wmmaMmaNative(fragB1, fragA, c11)
      stepK(0)
      stepK(16)
      stepK(32)
      stepK(48)
      hippoSyncthreads()
      kCol = nxtCol

    when HippoRuntime == "CUDA":
      wmmaStoreTile2x2Cuda0ShflEpilogue(dstData, outFp16Flag, sX,
                                        tid, lane, warpM, warpN, rowBase, tokBase, nRows, seqLen,
                                        c00, c01, c10, c11, sStride = Stride64)
    else:
      wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
      wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
      wmmaStoreTile2x2EpilogueCoalNt(dstData, outFp16Flag, sX,
                                     rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                                     c00, c01, c10, c11, sStride = Stride64, nativeCuda = true)

  proc linearQ6KWmma64x128F16XKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                     nCols, nRows, seqLen, outFp16Flag, mBlocks, nBlocks, groupN: cint) {.hippoGlobal.} =
    ## Opt #98/#170/#180/#205: 256T PipeW+PipeX WMMA 64x128 Q6_K F16-X prefill GEMM with Swz64 ldmatrix & 0-shuffle CUDA epilogue.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
    var sX {.hippoShared16.}: array[128 * Stride64, uint16]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 2'i32
    let warpN = warpId and 3'i32
    when HippoRuntime != "CUDA":
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

    let linId = cint(blockIdx.x)
    var mb, nb: cint
    if groupN <= 1'i32:
      nb = linId div mBlocks
      mb = linId - nb * mBlocks
    else:
      let grpSize = mBlocks * groupN
      let grpId = linId div grpSize
      let rem = linId - grpId * grpSize
      let nStart = grpId * groupN
      let curGN = min(groupN, nBlocks - nStart)
      mb = rem div curGN
      nb = nStart + (rem - mb * curGN)
    let rowBase = mb * WmmaBm.cint
    let tokBase = nb * 128'i32
    let lr = tid shr 2'i32
    let q4 = tid and 3'i32
    let gRow = rowBase + lr
    let okRow = gRow < nRows
    let xQ = q4 * 16'i32
    let gTok0 = tokBase + lr
    let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
    let okT1 = if gTok0 + 64'i32 < seqLen: 1'i32 else: 0'i32
    let swzL = when HippoRuntime == "CUDA": (lr and 7'i32) shl 3'i32 else: 0'i32
    let dBaseX0a = lr * Stride64.cint + (xQ xor swzL)
    let dBaseX0b = when HippoRuntime == "CUDA": dBaseX0a xor 8'i32 else: dBaseX0a + 8'i32
    let oLo0 = lr * Stride64.cint + ((q4 * 8'i32) xor swzL)
    let oLo1 = when HippoRuntime == "CUDA": oLo0 xor 32'i32 else: oLo0 + 32'i32
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x16 = cast[ptr UncheckedArray[uint16]](xData)

    var c00 = hippoWmmaZeroF32()
    var c01 = hippoWmmaZeroF32()
    var c10 = hippoWmmaZeroF32()
    var c11 = hippoWmmaZeroF32()
    let b0RowOff = int(warpN * 32'i32)
    let a0RowOff = int(warpM * 32'i32)
    when HippoRuntime != "CUDA":
      let b0TileBase = b0RowOff * Stride64
      let a0TileBase = a0RowOff * Stride64

    let sh0 = uint32((q4 shr 1'i32) * 8'i32)
    var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 210'i64
    var xRow0 = int64(gTok0) * int64(nCols) + int64(xQ)

    var xv0 {.noinit.}: WmmaX32Dev
    var xv1 {.noinit.}: WmmaX32Dev
    wmmaLoad32BOutDev(addr xv0, addr x16[xRow0], okT0)
    wmmaLoad32BOutDev(addr xv1, addr x16[xRow0 + (int64(nCols) shl 6'i64)], okT1)

    var dVal = 0.0'f32
    var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
    template prefetchQ6Half(bsBase: int64, hi: cint) =
      if okRow:
        let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
        let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
        let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          sc64 = hippoLoadU64(addr w[scOff])
          ql0_64 = hippoLoadU64(addr w[qlOff])
          ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
          qh_64 = hippoLoadU64(addr w[qhOff])
        else:
          sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
          ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
          ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
          qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
    if okRow:
      dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
      prefetchQ6Half(bsCur, 0'i32)

    var kCol = 0'i32
    while kCol < nCols:
      let spRel = (kCol shr 6'i32) and 1'i32
      let hIdx = (kCol shr 7'i32) and 1'i32
      if okRow:
        let scSh = sh0 + uint32(spRel * 32'i32)
        let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
        let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
        let qlSh = uint32(spRel * 4'i32)
        let qhSh0 = uint32(spRel * 4'i32)
        let qhSh1 = qhSh0 + 2'u32
        cast[ptr uint64](addr sW[oLo0])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), qlSh, qhSh0, dAH2)
        cast[ptr uint64](addr sW[oLo1])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), qlSh, qhSh1, dBH2)
        cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0_64 shr 32'u64), uint32(qh_64 shr 32'u64), qlSh, qhSh0, dAH2)
        cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), qlSh, qhSh1, dBH2)
      else:
        cast[ptr uint64](addr sW[oLo0])[] = 0'u64; cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = 0'u64
        cast[ptr uint64](addr sW[oLo1])[] = 0'u64; cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = 0'u64
      when HippoRuntime == "CUDA":
        wmmaStore32BToLdsPairDev(addr sX[dBaseX0a], addr sX[dBaseX0b], addr xv0)
        wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr sX[dBaseX0b + 64'i32 * Stride64.cint], addr xv1)
      else:
        wmmaStore32BToLdsDev(addr sX[dBaseX0a], addr xv0)
        wmmaStore32BToLdsDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr xv1)
      hippoSyncthreads()

      let nxtCol = kCol + 64'i32
      if nxtCol < nCols:
        xRow0 = xRow0 + 64'i64
        wmmaLoad32BOutDev(addr xv0, addr x16[xRow0], okT0)
        wmmaLoad32BOutDev(addr xv1, addr x16[xRow0 + (int64(nCols) shl 6'i64)], okT1)
        if spRel == 1'i32:
          if hIdx == 0'i32:
            prefetchQ6Half(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
              prefetchQ6Half(bsCur, 0'i32)

      template stepK(kOff: static int) =
        var fragA {.noinit.}: HippoWmmaTileFrag
        var fragB0 {.noinit.}: HippoWmmaTileFrag
        var fragB1 {.noinit.}: HippoWmmaTileFrag
        when HippoRuntime == "CUDA":
          wmmaLoadTile16Swz64(fragB0, addr sX[0], b0RowOff, kOff)
          wmmaLoadTile16Swz64(fragB1, addr sX[0], b0RowOff + 16, kOff)
          wmmaLoadTile16Swz64(fragA, addr sW[0], a0RowOff, kOff)
        else:
          wmmaLoadTile16(fragB0, addr sX[b0TileBase + kOff], Stride64, lane16)
          wmmaLoadTile16(fragB1, addr sX[b0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
          wmmaLoadTile16(fragA, addr sW[a0TileBase + kOff], Stride64, lane16)
        c00 = wmmaMmaNative(fragB0, fragA, c00)
        c01 = wmmaMmaNative(fragB1, fragA, c01)
        when HippoRuntime == "CUDA":
          wmmaLoadTile16Swz64(fragA, addr sW[0], a0RowOff + 16, kOff)
        else:
          wmmaLoadTile16(fragA, addr sW[a0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
        c10 = wmmaMmaNative(fragB0, fragA, c10)
        c11 = wmmaMmaNative(fragB1, fragA, c11)
      stepK(0)
      stepK(16)
      stepK(32)
      stepK(48)
      hippoSyncthreads()
      kCol = nxtCol

    when HippoRuntime == "CUDA":
      wmmaStoreTile2x2Cuda0ShflEpilogue(dstData, outFp16Flag, sX,
                                        tid, lane, warpM, warpN, rowBase, tokBase, nRows, seqLen,
                                        c00, c01, c10, c11, sStride = Stride64)
    else:
      wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
      wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
      wmmaStoreTile2x2EpilogueCoalNt(dstData, outFp16Flag, sX,
                                     rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                                     c00, c01, c10, c11, sStride = Stride64, nativeCuda = true)

  proc linearQ8_0Wmma64x128Bk64F16XKernel(dstData, xData: ptr cfloat, wData: ptr uint8,
                                          nCols, nRows, seqLen, outFp16Flag, mBlocks, nBlocks, groupN: cint) {.hippoGlobalLb256x3.} =
    ## Opt #190/#202: 256T 3-block/SM WMMA 64x128 Q8_0 F16-X prefill GEMM with 4B-aligned PipeW+PipeX, SWAR-FP16 unpack, Swz64 ldmatrix, and 0-shuffle CUDA epilogue.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
    var sX {.hippoShared16.}: array[128 * Stride64, uint16]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 2'i32
    let warpN = warpId and 3'i32
    when HippoRuntime != "CUDA":
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

    let linId = cint(blockIdx.x)
    var mb, nb: cint
    if groupN <= 1'i32:
      nb = linId div mBlocks
      mb = linId - nb * mBlocks
    else:
      let grpSize = mBlocks * groupN
      let grpId = linId div grpSize
      let rem = linId - grpId * grpSize
      let nStart = grpId * groupN
      let curGN = min(groupN, nBlocks - nStart)
      mb = rem div curGN
      nb = nStart + (rem - mb * curGN)
    let rowBase = mb * WmmaBm.cint
    let tokBase = nb * 128'i32
    let lr = tid shr 2'i32
    let q4 = tid and 3'i32
    let gRow = rowBase + lr
    let okRow = gRow < nRows
    let xQ = q4 * 16'i32
    let gTok0 = tokBase + lr
    let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
    let okT1 = if gTok0 + 64'i32 < seqLen: 1'i32 else: 0'i32
    let swzL = when HippoRuntime == "CUDA": (lr and 7'i32) shl 3'i32 else: 0'i32
    let dBaseX0a = lr * Stride64.cint + (xQ xor swzL)
    let oLo = lr * Stride64.cint + ((q4 * 8'i32) xor swzL)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x16 = cast[ptr UncheckedArray[uint16]](xData)

    var c00 = hippoWmmaZeroF32()
    var c01 = hippoWmmaZeroF32()
    var c10 = hippoWmmaZeroF32()
    var c11 = hippoWmmaZeroF32()
    let b0RowOff = int(warpN * 32'i32)
    let a0RowOff = int(warpM * 32'i32)
    when HippoRuntime != "CUDA":
      let b0TileBase = b0RowOff * Stride64
      let a0TileBase = a0RowOff * Stride64

    var bsCur = int64(gRow) * int64(nCols shr 6'i32) * 68'i64
    var xRow0 = int64(gTok0) * int64(nCols) + int64(xQ)

    when HippoRuntime == "CUDA":
      # Opt #208B: 4-thread warp-quad Q8_0 loader (4.25 LDG.U32/thread vs 7 LDGs, 0 LDG.U16, exact same 5 u32 regs).
      let quadBase = int(lane and (not 3'i32))
      var pV0 = 0'u32; var pV1 = 0'u32; var pV2 = 0'u32
      var pQ1a = 0'u32; var pQ1b = 0'u32
      template prefetchQ8Pair(bs: int64) =
        if okRow:
          let p0 = bs + int64(q4 * 8'i32)
          pV0 = hippoLoadU32Aligned(addr w[p0])
          pV1 = hippoLoadU32Aligned(addr w[p0 + 4'i64])
          if q4 == 3'i32:
            pV2 = hippoLoadU32Aligned(addr w[bs + 32'i64])
          let p1 = bs + 36'i64 + int64(q4 * 8'i32)
          pQ1a = hippoLoadU32Aligned(addr w[p1])
          pQ1b = hippoLoadU32Aligned(addr w[p1 + 4'i64])
      prefetchQ8Pair(bsCur)
    else:
      var pD01 = 0'u32
      var pQ0a = 0'u32; var pQ0b = 0'u32; var pQ1a = 0'u32; var pQ1b = 0'u32
      template prefetchQ8Pair(bs: int64) =
        if okRow:
          let d0 = uint32(cast[ptr uint16](addr w[bs])[])
          let d1 = uint32(cast[ptr uint16](addr w[bs + 34'i64])[])
          pD01 = d0 or (d1 shl 16'u32)
          let p0 = bs + int64(q4 * 8'i32)
          let a0 = hippoLoadU32Aligned(addr w[p0])
          let a1 = hippoLoadU32Aligned(addr w[p0 + 4'i64])
          let a2 = hippoLoadU32Aligned(addr w[p0 + 8'i64])
          pQ0a = (a0 shr 16'u32) or (a1 shl 16'u32)
          pQ0b = (a1 shr 16'u32) or (a2 shl 16'u32)
          let p1 = bs + 36'i64 + int64(q4 * 8'i32)
          pQ1a = hippoLoadU32Aligned(addr w[p1])
          pQ1b = hippoLoadU32Aligned(addr w[p1 + 4'i64])
      prefetchQ8Pair(bsCur)

    var kCol = 0'i32
    while kCol < nCols:
      var xv {.noinit.}: WmmaX32Dev
      wmmaLoad32BOutDev(addr xv, addr x16[xRow0], okT0)
      when HippoRuntime == "CUDA":
        let d0Sh = cast[uint32](hippoShfl(cast[cint](pV0), quadBase)) and 0xFFFF'u32
        let vNxtSh = uint32(hippoShflDown(cuint(pV0), 1))
        let d1Sh = cast[uint32](hippoShfl(cast[cint](pV2), quadBase + 3)) shr 16'u32
        if okRow:
          let d0H2 = d0Sh or (d0Sh shl 16'u32)
          let q0a = (pV0 shr 16'u32) or (pV1 shl 16'u32)
          let q0b = (pV1 shr 16'u32) or ((if q4 < 3'i32: vNxtSh else: pV2) shl 16'u32)
          cast[ptr uint64](addr sW[oLo])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
          cast[ptr uint64](addr sW[oLo + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4'i32])[] = 0'u64
      else:
        if okRow:
          let d0 = pD01 and 0xFFFF'u32
          let d0H2 = d0 or (d0 shl 16'u32)
          cast[ptr uint64](addr sW[oLo])[] = wmmaUnpackQ8Half4U64Dev(pQ0a, d0H2)
          cast[ptr uint64](addr sW[oLo + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ0b, d0H2)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4'i32])[] = 0'u64
      when HippoRuntime == "CUDA":
        let dBaseX0b = dBaseX0a xor 8'i32
        wmmaStore32BToLdsPairDev(addr sX[dBaseX0a], addr sX[dBaseX0b], addr xv)
      else:
        wmmaStore32BToLdsDev(addr sX[dBaseX0a], addr xv)

      wmmaLoad32BOutDev(addr xv, addr x16[xRow0 + (int64(nCols) shl 6'i64)], okT1)
      let oHi = when HippoRuntime == "CUDA": oLo xor 32'i32 else: oLo + 32'i32
      if okRow:
        let d1 = when HippoRuntime == "CUDA": d1Sh else: (pD01 shr 16'u32)
        let d1H2 = d1 or (d1 shl 16'u32)
        cast[ptr uint64](addr sW[oHi])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
        cast[ptr uint64](addr sW[oHi + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)
      else:
        cast[ptr uint64](addr sW[oHi])[] = 0'u64; cast[ptr uint64](addr sW[oHi + 4'i32])[] = 0'u64
      when HippoRuntime == "CUDA":
        wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr sX[dBaseX0b + 64'i32 * Stride64.cint], addr xv)
      else:
        wmmaStore32BToLdsDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr xv)
      hippoSyncthreads()

      let nxtCol = kCol + 64'i32
      if nxtCol < nCols:
        xRow0 = xRow0 + 64'i64
        bsCur = bsCur + 68'i64
        prefetchQ8Pair(bsCur)

      template stepK(kOff: static int) =
        var fragA {.noinit.}: HippoWmmaTileFrag
        var fragB0 {.noinit.}: HippoWmmaTileFrag
        var fragB1 {.noinit.}: HippoWmmaTileFrag
        when HippoRuntime == "CUDA":
          wmmaLoadTile16Swz64(fragB0, addr sX[0], b0RowOff, kOff)
          wmmaLoadTile16Swz64(fragB1, addr sX[0], b0RowOff + 16, kOff)
          wmmaLoadTile16Swz64(fragA, addr sW[0], a0RowOff, kOff)
        else:
          wmmaLoadTile16(fragB0, addr sX[b0TileBase + kOff], Stride64, lane16)
          wmmaLoadTile16(fragB1, addr sX[b0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
          wmmaLoadTile16(fragA, addr sW[a0TileBase + kOff], Stride64, lane16)
        c00 = wmmaMmaNative(fragB0, fragA, c00)
        c01 = wmmaMmaNative(fragB1, fragA, c01)
        when HippoRuntime == "CUDA":
          wmmaLoadTile16Swz64(fragA, addr sW[0], a0RowOff + 16, kOff)
        else:
          wmmaLoadTile16(fragA, addr sW[a0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
        c10 = wmmaMmaNative(fragB0, fragA, c10)
        c11 = wmmaMmaNative(fragB1, fragA, c11)
      stepK(0)
      stepK(16)
      stepK(32)
      stepK(48)
      hippoSyncthreads()
      kCol = nxtCol

    when HippoRuntime == "CUDA":
      let cg = lane shr 2'i32
      let ct2 = (lane and 3'i32) shl 1'i32
      if outFp16Flag == 0'i32:
        let dstF = cast[ptr UncheckedArray[cfloat]](dstData)
        let evenRows = (nRows and 1'i32) == 0'i32
        template stF32Pair(t, r: cint, v0, v1: cfloat) =
          if t < seqLen:
            if evenRows and r + 1'i32 < nRows:
              let idx = int64(t) * int64(nRows) + int64(r)
              let p = uint64(cast[uint32](v0)) or (uint64(cast[uint32](v1)) shl 32'u64)
              cast[ptr uint64](addr dstF[idx])[] = p
            else:
              if r < nRows:
                dstF[int64(t) * int64(nRows) + int64(r)] = v0
              if r + 1'i32 < nRows:
                dstF[int64(t) * int64(nRows) + int64(r + 1'i32)] = v1
        template stF32Tile(cv: untyped, tBase, rBase: cint) =
          block:
            let t0 = tBase + cg
            let t1 = t0 + 8'i32
            let rLo = rBase + ct2
            let rHi = rLo + 8'i32
            stF32Pair(t0, rLo, hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
            stF32Pair(t1, rLo, hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
            stF32Pair(t0, rHi, hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
            stF32Pair(t1, rHi, hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
        stF32Tile(c00, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32)
        stF32Tile(c01, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32)
        stF32Tile(c10, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32 + 16'i32)
        stF32Tile(c11, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32 + 16'i32)
      elif (nRows and 63'i32) == 0'i32 and rowBase + 64'i32 <= nRows:
        let dst16 = cast[ptr UncheckedArray[uint16]](dstData)
        let cBase0 = warpM * 32'i32 + ct2
        let cBase1 = cBase0 + 16'i32
        let t0a = warpN * 32'i32 + cg
        let t0b = t0a + 8'i32
        let t1a = t0a + 16'i32
        let t1b = t0a + 24'i32
        template stNat(cv: HippoWmmaFloat8, rLo, rHi, colB: cint) =
          cast[ptr uint32](addr sX[int(rLo) * Stride64 + int(colB)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
          cast[ptr uint32](addr sX[int(rHi) * Stride64 + int(colB)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
          cast[ptr uint32](addr sX[int(rLo) * Stride64 + int(colB + 8'i32)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
          cast[ptr uint32](addr sX[int(rHi) * Stride64 + int(colB + 8'i32)])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
        stNat(c00, t0a, t0b, cBase0)
        stNat(c10, t0a, t0b, cBase1)
        stNat(c01, t1a, t1b, cBase0)
        stNat(c11, t1a, t1b, cBase1)
        hippoSyncthreads()
        let cOff = (tid and 7'i32) * 8'i32
        let tOff = tid shr 3'i32
        var pass = 0'i32
        while pass < 4'i32:
          let lt = pass * 32'i32 + tOff
          let gt = tokBase + lt
          if gt < seqLen:
            let lo = cast[ptr uint64](addr sX[int(lt) * Stride64 + int(cOff)])[]
            let hi = cast[ptr uint64](addr sX[int(lt) * Stride64 + int(cOff) + 4])[]
            wmmaStore16BNtDev(addr dst16[int64(gt) * int64(nRows) + int64(rowBase + cOff)], lo, hi)
          pass = pass + 1'i32
      else:
        let dst16 = cast[ptr UncheckedArray[uint16]](dstData)
        let evenRows = (nRows and 1'i32) == 0'i32
        template stF16Pair(t, r: cint, v0, v1: cfloat) =
          if t < seqLen:
            if evenRows and r + 1'i32 < nRows:
              cast[ptr uint32](addr dst16[int64(t) * int64(nRows) + int64(r)])[] = wmmaPackHalf2Dev(v0, v1)
            else:
              if r < nRows:
                dst16[int64(t) * int64(nRows) + int64(r)] = hippoFloatToHalf(v0)
              if r + 1'i32 < nRows:
                dst16[int64(t) * int64(nRows) + int64(r + 1'i32)] = hippoFloatToHalf(v1)
        template stF16Tile(cv: untyped, tBase, rBase: cint) =
          block:
            let t0 = tBase + cg
            let t1 = t0 + 8'i32
            let rLo = rBase + ct2
            let rHi = rLo + 8'i32
            stF16Pair(t0, rLo, hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
            stF16Pair(t1, rLo, hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
            stF16Pair(t0, rHi, hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
            stF16Pair(t1, rHi, hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
        stF16Tile(c00, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32)
        stF16Tile(c01, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32)
        stF16Tile(c10, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32 + 16'i32)
        stF16Tile(c11, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32 + 16'i32)
    else:
      wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
      wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
      wmmaStoreTile2x2EpilogueCoalNt(dstData, outFp16Flag, sX,
                                     rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                                     c00, c01, c10, c11, sStride = Stride64, nativeCuda = true)

  when HippoRuntime == "CUDA":
    template defineLinearWmma16x64Bk64F16XKernel(procName: untyped, quantKind: static int) =
      proc procName(dstData, xData: ptr cfloat, wData: ptr uint8,
                    nCols, nRows, seqLen, outFp16Flag: cint)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(64, 4) $# $#$#".} =
        ## Opt #206: 64T (2W) 16x64 Swz64 PipeW 0-SHFL CUDA GEMM for seqLen<=64 (4x more blocks on 188-SM GPUs, 10KB smem).
        const Stride64 = 64
        var sW {.hippoShared16.}: array[16 * Stride64, uint16]
        var sX {.hippoShared16.}: array[64 * Stride64, uint16]
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let rowBase = cint(blockIdx.x) * 16'i32
        let tokBase = cint(blockIdx.y) * 64'i32
        let lr = tid shr 2'i32
        let q4 = tid and 3'i32
        let gRow = rowBase + lr
        let okRow = gRow < nRows
        let xQ = q4 * 16'i32
        let gTok0 = tokBase + lr
        let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
        let okT1 = if gTok0 + 16'i32 < seqLen: 1'i32 else: 0'i32
        let okT2 = if gTok0 + 32'i32 < seqLen: 1'i32 else: 0'i32
        let okT3 = if gTok0 + 48'i32 < seqLen: 1'i32 else: 0'i32
        let swzL = (lr and 7'i32) shl 3'i32
        let dBaseX0a = lr * Stride64.cint + (xQ xor swzL)
        let dBaseX0b = dBaseX0a xor 8'i32
        let oLo0 = lr * Stride64.cint + ((q4 * 8'i32) xor swzL)
        let oLo1 = oLo0 xor 32'i32
        let w = cast[ptr UncheckedArray[uint8]](wData)
        let x16 = cast[ptr UncheckedArray[uint16]](xData)

        var c0 = hippoWmmaZeroF32()
        var c1 = hippoWmmaZeroF32()
        let b0RowOff = int(warpId * 32'i32)
        var xRow0 = int64(gTok0) * int64(nCols) + int64(xQ)
        let xStride16 = int64(nCols) shl 4'i64

        when quantKind == 4:
          var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 144'i64
          var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
          var qb0 = 0'u64; var qb1 = 0'u64; var qb2 = 0'u64; var qb3 = 0'u64
          template prefetchW(bs: int64) =
            if okRow:
              let ha = hippoLoadU64Aligned(addr w[bs]); let hb = hippoLoadU64Aligned(addr w[bs + 8'i64])
              h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
              h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
              let qBase = bs + 16'i64 + int64(q4 * 8'i32)
              qb0 = hippoLoadU64Aligned(addr w[qBase])
              qb1 = hippoLoadU64Aligned(addr w[qBase + 32'i64])
              qb2 = hippoLoadU64Aligned(addr w[qBase + 64'i64])
              qb3 = hippoLoadU64Aligned(addr w[qBase + 96'i64])
          prefetchW(bsCur)
        elif quantKind == 6:
          let sh0 = uint32((q4 shr 1'i32) * 8'i32)
          var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 210'i64
          var dVal = 0.0'f32
          var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
          template prefetchQ6H(bsBase: int64, hi: cint) =
            if okRow:
              let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
              let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
              let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
              sc64 = hippoLoadU64(addr w[scOff])
              ql0_64 = hippoLoadU64(addr w[qlOff])
              ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
              qh_64 = hippoLoadU64(addr w[qhOff])
          if okRow:
            dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
            prefetchQ6H(bsCur, 0'i32)
        else:
          let quadBase = int(lane and (not 3'i32))
          var bsCur = int64(gRow) * int64(nCols shr 6'i32) * 68'i64
          var pV0 = 0'u32; var pV1 = 0'u32; var pV2 = 0'u32
          var pQ1a = 0'u32; var pQ1b = 0'u32
          template prefetchQ8(bs: int64) =
            if okRow:
              let p0 = bs + int64(q4 * 8'i32)
              pV0 = hippoLoadU32Aligned(addr w[p0])
              pV1 = hippoLoadU32Aligned(addr w[p0 + 4'i64])
              if q4 == 3'i32:
                pV2 = hippoLoadU32Aligned(addr w[bs + 32'i64])
              let p1 = bs + 36'i64 + int64(q4 * 8'i32)
              pQ1a = hippoLoadU32Aligned(addr w[p1])
              pQ1b = hippoLoadU32Aligned(addr w[p1 + 4'i64])
          prefetchQ8(bsCur)

        var kCol = 0'i32
        while kCol < nCols:
          var xv {.noinit.}: WmmaX32Dev
          wmmaLoad32BOutDev(addr xv, addr x16[xRow0], okT0)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a], addr sX[dBaseX0b], addr xv)
          wmmaLoad32BOutDev(addr xv, addr x16[xRow0 + xStride16], okT1)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 16'i32 * Stride64.cint], addr sX[dBaseX0b + 16'i32 * Stride64.cint], addr xv)
          wmmaLoad32BOutDev(addr xv, addr x16[xRow0 + xStride16 * 2'i64], okT2)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 32'i32 * Stride64.cint], addr sX[dBaseX0b + 32'i32 * Stride64.cint], addr xv)
          wmmaLoad32BOutDev(addr xv, addr x16[xRow0 + xStride16 * 3'i64], okT3)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 48'i32 * Stride64.cint], addr sX[dBaseX0b + 48'i32 * Stride64.cint], addr xv)

          when quantKind == 4:
            let sp = (kCol shr 6'i32) and 3'i32
            let q64 = if sp == 0'i32: qb0 elif sp == 1'i32: qb1 elif sp == 2'i32: qb2 else: qb3
            if okRow:
              let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
              let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
              let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
              let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
              let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
              let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
              wmmaUnpackQ4LoHi4U64Dev(uint32(q64 and 0xFFFFFFFF'u64), ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[oLo0]), cast[ptr uint64](addr sW[oLo1]))
              wmmaUnpackQ4LoHi4U64Dev(uint32(q64 shr 32'u64), ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[oLo0 + 4'i32]), cast[ptr uint64](addr sW[oLo1 + 4'i32]))
            else:
              cast[ptr uint64](addr sW[oLo0])[] = 0'u64; cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = 0'u64
              cast[ptr uint64](addr sW[oLo1])[] = 0'u64; cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = 0'u64
          elif quantKind == 6:
            let spRel = (kCol shr 6'i32) and 1'i32
            let hIdx = (kCol shr 7'i32) and 1'i32
            if okRow:
              let scSh = sh0 + uint32(spRel * 32'i32)
              let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
              let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
              let qlSh = uint32(spRel * 4'i32)
              let qhSh0 = uint32(spRel * 4'i32)
              let qhSh1 = qhSh0 + 2'u32
              cast[ptr uint64](addr sW[oLo0])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), qlSh, qhSh0, dAH2)
              cast[ptr uint64](addr sW[oLo1])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), qlSh, qhSh1, dBH2)
              cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0_64 shr 32'u64), uint32(qh_64 shr 32'u64), qlSh, qhSh0, dAH2)
              cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), qlSh, qhSh1, dBH2)
            else:
              cast[ptr uint64](addr sW[oLo0])[] = 0'u64; cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = 0'u64
              cast[ptr uint64](addr sW[oLo1])[] = 0'u64; cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = 0'u64
          else:
            let d0Sh = cast[uint32](hippoShfl(cast[cint](pV0), quadBase)) and 0xFFFF'u32
            let vNxtSh = uint32(hippoShflDown(cuint(pV0), 1))
            let d1Sh = cast[uint32](hippoShfl(cast[cint](pV2), quadBase + 3)) shr 16'u32
            if okRow:
              let d0H2 = d0Sh or (d0Sh shl 16'u32)
              let d1H2 = d1Sh or (d1Sh shl 16'u32)
              let q0a = (pV0 shr 16'u32) or (pV1 shl 16'u32)
              let q0b = (pV1 shr 16'u32) or ((if q4 < 3'i32: vNxtSh else: pV2) shl 16'u32)
              cast[ptr uint64](addr sW[oLo0])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
              cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
              cast[ptr uint64](addr sW[oLo1])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
              cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)
            else:
              cast[ptr uint64](addr sW[oLo0])[] = 0'u64; cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = 0'u64
              cast[ptr uint64](addr sW[oLo1])[] = 0'u64; cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = 0'u64
          hippoSyncthreads()

          let nxtCol = kCol + 64'i32
          if nxtCol < nCols:
            xRow0 = xRow0 + 64'i64
            when quantKind == 4:
              if sp == 3'i32:
                bsCur = bsCur + 144'i64
                prefetchW(bsCur)
            elif quantKind == 6:
              if spRel == 1'i32:
                if hIdx == 0'i32:
                  prefetchQ6H(bsCur, 1'i32)
                else:
                  bsCur = bsCur + 210'i64
                  if okRow:
                    dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
                    prefetchQ6H(bsCur, 0'i32)
            else:
              bsCur = bsCur + 68'i64
              prefetchQ8(bsCur)

          template stepK(kOff: static int) =
            var fragA {.noinit.}: HippoWmmaTileFrag
            var fragB0 {.noinit.}: HippoWmmaTileFrag
            var fragB1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz64(fragA, addr sW[0], 0, kOff)
            wmmaLoadTile16Swz64(fragB0, addr sX[0], b0RowOff, kOff)
            wmmaLoadTile16Swz64(fragB1, addr sX[0], b0RowOff + 16, kOff)
            c0 = wmmaMmaNative(fragB0, fragA, c0)
            c1 = wmmaMmaNative(fragB1, fragA, c1)
          stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()
          kCol = nxtCol

        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        let rLo = rowBase + ct2
        let rHi = rLo + 8'i32
        let t0a = tokBase + warpId * 32'i32 + cg
        let t0b = t0a + 8'i32
        let t1a = t0a + 16'i32
        let t1b = t0a + 24'i32
        let evenRows = (nRows and 1'i32) == 0'i32
        if outFp16Flag == 0'i32:
          let dstF = cast[ptr UncheckedArray[cfloat]](dstData)
          template stF32Pair(t, r: cint, v0, v1: cfloat) =
            if t < seqLen:
              if evenRows and r + 1'i32 < nRows:
                let idx = int64(t) * int64(nRows) + int64(r)
                cast[ptr uint64](addr dstF[idx])[] = uint64(cast[uint32](v0)) or (uint64(cast[uint32](v1)) shl 32'u64)
              else:
                if r < nRows: dstF[int64(t) * int64(nRows) + int64(r)] = v0
                if r + 1'i32 < nRows: dstF[int64(t) * int64(nRows) + int64(r + 1'i32)] = v1
          stF32Pair(t0a, rLo, hippoWmmaGetF32(c0, 0), hippoWmmaGetF32(c0, 1))
          stF32Pair(t0b, rLo, hippoWmmaGetF32(c0, 2), hippoWmmaGetF32(c0, 3))
          stF32Pair(t0a, rHi, hippoWmmaGetF32(c0, 4), hippoWmmaGetF32(c0, 5))
          stF32Pair(t0b, rHi, hippoWmmaGetF32(c0, 6), hippoWmmaGetF32(c0, 7))
          stF32Pair(t1a, rLo, hippoWmmaGetF32(c1, 0), hippoWmmaGetF32(c1, 1))
          stF32Pair(t1b, rLo, hippoWmmaGetF32(c1, 2), hippoWmmaGetF32(c1, 3))
          stF32Pair(t1a, rHi, hippoWmmaGetF32(c1, 4), hippoWmmaGetF32(c1, 5))
          stF32Pair(t1b, rHi, hippoWmmaGetF32(c1, 6), hippoWmmaGetF32(c1, 7))
        else:
          let dst16 = cast[ptr UncheckedArray[uint16]](dstData)
          template stF16Pair(t, r: cint, v0, v1: cfloat) =
            if t < seqLen:
              if evenRows and r + 1'i32 < nRows:
                cast[ptr uint32](addr dst16[int64(t) * int64(nRows) + int64(r)])[] = wmmaPackHalf2Dev(v0, v1)
              else:
                if r < nRows: dst16[int64(t) * int64(nRows) + int64(r)] = hippoFloatToHalf(v0)
                if r + 1'i32 < nRows: dst16[int64(t) * int64(nRows) + int64(r + 1'i32)] = hippoFloatToHalf(v1)
          stF16Pair(t0a, rLo, hippoWmmaGetF32(c0, 0), hippoWmmaGetF32(c0, 1))
          stF16Pair(t0b, rLo, hippoWmmaGetF32(c0, 2), hippoWmmaGetF32(c0, 3))
          stF16Pair(t0a, rHi, hippoWmmaGetF32(c0, 4), hippoWmmaGetF32(c0, 5))
          stF16Pair(t0b, rHi, hippoWmmaGetF32(c0, 6), hippoWmmaGetF32(c0, 7))
          stF16Pair(t1a, rLo, hippoWmmaGetF32(c1, 0), hippoWmmaGetF32(c1, 1))
          stF16Pair(t1b, rLo, hippoWmmaGetF32(c1, 2), hippoWmmaGetF32(c1, 3))
          stF16Pair(t1a, rHi, hippoWmmaGetF32(c1, 4), hippoWmmaGetF32(c1, 5))
          stF16Pair(t1b, rHi, hippoWmmaGetF32(c1, 6), hippoWmmaGetF32(c1, 7))

    defineLinearWmma16x64Bk64F16XKernel(linearQ4KWmma16x64Bk64F16XKernel, 4)
    defineLinearWmma16x64Bk64F16XKernel(linearQ6KWmma16x64Bk64F16XKernel, 6)
    defineLinearWmma16x64Bk64F16XKernel(linearQ8_0Wmma16x64Bk64F16XKernel, 8)

    # Opt #208A: 64T (2W = 1Mx2K Split-K, 4KB smem, 4-thread shfl Q8_0 loader) 16x16 WMMA for seqLen 5..16 (Single/Dual/Triple, FP16/FP32 x).
    template emitLinearQ8_0Wmma16x16Body(dstPtrIn: ptr cfloat, wPtrIn: ptr uint8,
                                         xDataIn: ptr cfloat,
                                         nColsIn, nRowsIn, rowBaseIn, seqLenIn, outFp16In: cint,
                                         xIsFp16: static bool) =
      const Stride64 = 64
      var sW {.hippoShared16.}: array[16 * Stride64, uint16]
      var sX {.hippoShared16.}: array[16 * Stride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBaseIn + lr
      let okRow = gRow < nRowsIn
      let xQ = q4 * 16'i32
      let okT0 = if lr < seqLenIn: 1'i32 else: 0'i32
      let swzL = (lr and 7'i32) shl 3'i32
      let dBaseX0a = lr * Stride64.cint + (xQ xor swzL)
      let dBaseX0b = dBaseX0a xor 8'i32
      let oLo0 = lr * Stride64.cint + ((q4 * 8'i32) xor swzL)
      let oLo1 = oLo0 xor 32'i32
      let w = cast[ptr UncheckedArray[uint8]](wPtrIn)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xDataIn)
      else:
        let x32 = cast[ptr UncheckedArray[cfloat]](xDataIn)

      var c0 = hippoWmmaZeroF32()
      var xRow0 = int64(if okT0 != 0'i32: lr else: 0'i32) * int64(nColsIn) + int64(xQ)
      var bsCur = int64(gRow) * int64(nColsIn shr 6'i32) * 68'i64
      let quadBase = int(lane and (not 3'i32))
      var pV0 = 0'u32; var pV1 = 0'u32; var pV2 = 0'u32
      var pQ1a = 0'u32; var pQ1b = 0'u32
      template prefetchQ8_16(bs: int64) =
        if okRow:
          let p0 = bs + int64(q4 * 8'i32)
          pV0 = hippoLoadU32Aligned(addr w[p0])
          pV1 = hippoLoadU32Aligned(addr w[p0 + 4'i64])
          if q4 == 3'i32:
            pV2 = hippoLoadU32Aligned(addr w[bs + 32'i64])
          let p1 = bs + 36'i64 + int64(q4 * 8'i32)
          pQ1a = hippoLoadU32Aligned(addr w[p1])
          pQ1b = hippoLoadU32Aligned(addr w[p1 + 4'i64])
      prefetchQ8_16(bsCur)

      var kCol = 0'i32
      while kCol < nColsIn:
        when xIsFp16:
          var xv {.noinit.}: WmmaX32Dev
          wmmaLoad32BOutDev(addr xv, addr x16[xRow0], okT0)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a], addr sX[dBaseX0b], addr xv)
        else:
          if okT0 != 0'i32:
            var a0, a1, a2, a3, b0, b1, b2, b3: cfloat
            hippoLoadF32x4(addr x32[xRow0], a0, a1, a2, a3)
            hippoLoadF32x4(addr x32[xRow0 + 4'i64], b0, b1, b2, b3)
            cast[ptr uint64](addr sX[dBaseX0a])[] = wmmaPackHalf4Dev(a0, a1, a2, a3)
            cast[ptr uint64](addr sX[dBaseX0a + 4'i32])[] = wmmaPackHalf4Dev(b0, b1, b2, b3)
            hippoLoadF32x4(addr x32[xRow0 + 8'i64], a0, a1, a2, a3)
            hippoLoadF32x4(addr x32[xRow0 + 12'i64], b0, b1, b2, b3)
            cast[ptr uint64](addr sX[dBaseX0b])[] = wmmaPackHalf4Dev(a0, a1, a2, a3)
            cast[ptr uint64](addr sX[dBaseX0b + 4'i32])[] = wmmaPackHalf4Dev(b0, b1, b2, b3)
          else:
            cast[ptr uint64](addr sX[dBaseX0a])[] = 0'u64; cast[ptr uint64](addr sX[dBaseX0a + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sX[dBaseX0b])[] = 0'u64; cast[ptr uint64](addr sX[dBaseX0b + 4'i32])[] = 0'u64

        let d0Sh = cast[uint32](hippoShfl(cast[cint](pV0), quadBase)) and 0xFFFF'u32
        let vNxtSh = uint32(hippoShflDown(cuint(pV0), 1))
        let d1Sh = cast[uint32](hippoShfl(cast[cint](pV2), quadBase + 3)) shr 16'u32
        if okRow:
          let d0H2 = d0Sh or (d0Sh shl 16'u32)
          let d1H2 = d1Sh or (d1Sh shl 16'u32)
          let q0a = (pV0 shr 16'u32) or (pV1 shl 16'u32)
          let q0b = (pV1 shr 16'u32) or ((if q4 < 3'i32: vNxtSh else: pV2) shl 16'u32)
          cast[ptr uint64](addr sW[oLo0])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
          cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
          cast[ptr uint64](addr sW[oLo1])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
          cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)
        else:
          cast[ptr uint64](addr sW[oLo0])[] = 0'u64; cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = 0'u64
          cast[ptr uint64](addr sW[oLo1])[] = 0'u64; cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = 0'u64
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < nColsIn:
          xRow0 = xRow0 + 64'i64
          bsCur = bsCur + 68'i64
          prefetchQ8_16(bsCur)

        if warpId == 0'i32:
          var fA {.noinit.}: HippoWmmaTileFrag
          var fB {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16Swz64(fA, addr sW[0], 0, 0)
          wmmaLoadTile16Swz64(fB, addr sX[0], 0, 0)
          c0 = wmmaMmaNative(fB, fA, c0)
          wmmaLoadTile16Swz64(fA, addr sW[0], 0, 16)
          wmmaLoadTile16Swz64(fB, addr sX[0], 0, 16)
          c0 = wmmaMmaNative(fB, fA, c0)
        else:
          var fA {.noinit.}: HippoWmmaTileFrag
          var fB {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16Swz64(fA, addr sW[0], 0, 32)
          wmmaLoadTile16Swz64(fB, addr sX[0], 0, 32)
          c0 = wmmaMmaNative(fB, fA, c0)
          wmmaLoadTile16Swz64(fA, addr sW[0], 0, 48)
          wmmaLoadTile16Swz64(fB, addr sX[0], 0, 48)
          c0 = wmmaMmaNative(fB, fA, c0)
        hippoSyncthreads()
        kCol = nxtCol

      # Zero-bank-conflict K-split reduction aliasing dead sW[16*64] (2048 B >= 256 floats = 1024 B).
      let sRed = cast[ptr UncheckedArray[cfloat]](addr sW[0])
      if warpId == 1'i32:
        sRed[0 * 32 + int(lane)] = hippoWmmaGetF32(c0, 0)
        sRed[1 * 32 + int(lane)] = hippoWmmaGetF32(c0, 1)
        sRed[2 * 32 + int(lane)] = hippoWmmaGetF32(c0, 2)
        sRed[3 * 32 + int(lane)] = hippoWmmaGetF32(c0, 3)
        sRed[4 * 32 + int(lane)] = hippoWmmaGetF32(c0, 4)
        sRed[5 * 32 + int(lane)] = hippoWmmaGetF32(c0, 5)
        sRed[6 * 32 + int(lane)] = hippoWmmaGetF32(c0, 6)
        sRed[7 * 32 + int(lane)] = hippoWmmaGetF32(c0, 7)
      hippoSyncthreads()
      if warpId == 0'i32:
        let v0 = hippoWmmaGetF32(c0, 0) + sRed[0 * 32 + int(lane)]
        let v1 = hippoWmmaGetF32(c0, 1) + sRed[1 * 32 + int(lane)]
        let v2 = hippoWmmaGetF32(c0, 2) + sRed[2 * 32 + int(lane)]
        let v3 = hippoWmmaGetF32(c0, 3) + sRed[3 * 32 + int(lane)]
        let v4 = hippoWmmaGetF32(c0, 4) + sRed[4 * 32 + int(lane)]
        let v5 = hippoWmmaGetF32(c0, 5) + sRed[5 * 32 + int(lane)]
        let v6 = hippoWmmaGetF32(c0, 6) + sRed[6 * 32 + int(lane)]
        let v7 = hippoWmmaGetF32(c0, 7) + sRed[7 * 32 + int(lane)]
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        let rLo = rowBaseIn + ct2
        let rHi = rLo + 8'i32
        let t0 = cg
        let t1 = cg + 8'i32
        let evenRows = (nRowsIn and 1'i32) == 0'i32
        if outFp16In == 0'i32:
          let dstF = cast[ptr UncheckedArray[cfloat]](dstPtrIn)
          template stF32Pair16(t, r: cint, a, b: cfloat) =
            if t < seqLenIn:
              if evenRows and r + 1'i32 < nRowsIn:
                cast[ptr uint64](addr dstF[int64(t) * int64(nRowsIn) + int64(r)])[] =
                  uint64(cast[uint32](a)) or (uint64(cast[uint32](b)) shl 32'u64)
              else:
                if r < nRowsIn: dstF[int64(t) * int64(nRowsIn) + int64(r)] = a
                if r + 1'i32 < nRowsIn: dstF[int64(t) * int64(nRowsIn) + int64(r + 1'i32)] = b
          stF32Pair16(t0, rLo, v0, v1)
          stF32Pair16(t1, rLo, v2, v3)
          stF32Pair16(t0, rHi, v4, v5)
          stF32Pair16(t1, rHi, v6, v7)
        else:
          let dst16 = cast[ptr UncheckedArray[uint16]](dstPtrIn)
          template stF16Pair16(t, r: cint, a, b: cfloat) =
            if t < seqLenIn:
              if evenRows and r + 1'i32 < nRowsIn:
                cast[ptr uint32](addr dst16[int64(t) * int64(nRowsIn) + int64(r)])[] = wmmaPackHalf2Dev(a, b)
              else:
                if r < nRowsIn: dst16[int64(t) * int64(nRowsIn) + int64(r)] = hippoFloatToHalf(a)
                if r + 1'i32 < nRowsIn: dst16[int64(t) * int64(nRowsIn) + int64(r + 1'i32)] = hippoFloatToHalf(b)
          stF16Pair16(t0, rLo, v0, v1)
          stF16Pair16(t1, rLo, v2, v3)
          stF16Pair16(t0, rHi, v4, v5)
          stF16Pair16(t1, rHi, v6, v7)

    template defineLinearQ8_0Wmma16x16Kernels(suf: untyped, xIsFp16: static bool) =
      proc `linearQ8_0Wmma16x16Bk64 suf`(dstData, xData: ptr cfloat, wData: ptr uint8,
                                         nCols, nRows, seqLen, outFp16Flag: cint)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(64, 8) $# $#$#".} =
        ## Opt #208A: 64T 1Mx2K Split-K 16x16 Q8_0 WMMA for seqLen 5..16.
        emitLinearQ8_0Wmma16x16Body(dstData, wData, xData, nCols, nRows, cint(blockIdx.x) * 16'i32, seqLen, outFp16Flag, xIsFp16)

      proc `linearDualQ8_0Wmma16x16Bk64 suf`(dstA, dstB, xData: ptr cfloat, wA, wB: ptr uint8,
                                             nCols, nRowsA, nRowsB, blocksA, seqLen: cint)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(64, 8) $# $#$#".} =
        ## Opt #208A: 64T 1Mx2K Split-K 16x16 Dual Q8_0 WMMA for seqLen 5..16 (wqkv+ssmGate).
        let bx = cint(blockIdx.x)
        if bx < blocksA:
          emitLinearQ8_0Wmma16x16Body(dstA, wA, xData, nCols, nRowsA, bx * 16'i32, seqLen, 0'i32, xIsFp16)
        else:
          emitLinearQ8_0Wmma16x16Body(dstB, wB, xData, nCols, nRowsB, (bx - blocksA) * 16'i32, seqLen, 0'i32, xIsFp16)

      proc `linearTripleQ8_0Wmma16x16Bk64 suf`(dstA, dstB, dstC, xData: ptr cfloat, wA, wB, wC: ptr uint8,
                                               nCols, nRowsA, nRowsB, nRowsC, blocksA, blocksAB, seqLen: cint)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(64, 8) $# $#$#".} =
        ## Opt #208A: 64T 1Mx2K Split-K 16x16 Triple Q8_0 WMMA for seqLen 5..16 (wq+wk+wv).
        let bx = cint(blockIdx.x)
        if bx < blocksA:
          emitLinearQ8_0Wmma16x16Body(dstA, wA, xData, nCols, nRowsA, bx * 16'i32, seqLen, 0'i32, xIsFp16)
        elif bx < blocksAB:
          emitLinearQ8_0Wmma16x16Body(dstB, wB, xData, nCols, nRowsB, (bx - blocksA) * 16'i32, seqLen, 0'i32, xIsFp16)
        else:
          emitLinearQ8_0Wmma16x16Body(dstC, wC, xData, nCols, nRowsC, (bx - blocksAB) * 16'i32, seqLen, 0'i32, xIsFp16)

    defineLinearQ8_0Wmma16x16Kernels(Kernel, false)
    defineLinearQ8_0Wmma16x16Kernels(F16XKernel, true)
  {.pop.}

  template defineLinearQ6KWmma64x16PipeWKernel(kName: untyped, xIsFp16: static bool) =
    proc kName(dstData, xData: ptr cfloat, wData: ptr uint8,
               nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Opt #103/#130: 256T K-split2 PipeW Q6_K WMMA 64x16 (optional direct FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpK = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = cint(blockIdx.x) * 64'i32
      let tokBase = cint(blockIdx.y) * 16'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 4'i32
      let xCol4 = (tid and 15'i32) * 4'i32
      let gTok = tokBase + xTok
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64 + int(warpK * 32'i32)
      let bTile = int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 210'i64
      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template pfH(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr w[scOff])
            ql0_64 = hippoLoadU64(addr w[qlOff])
            ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr w[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
      if okRow:
        dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
        pfH(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let spRel = (kCol shr 6'i32) and 1'i32
        let hIdx = (kCol shr 7'i32) and 1'i32
        if okRow:
          let scSh = sh0 + uint32(spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = uint32(spRel * 4'i32)
          let qhSh1 = qhSh0 + 2'u32
          template u4(qlw0, qlw1, qhw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
          u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol4)
        if gTok < seqLen:
          when xIsFp16:
            cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[gTok * nCols + kCol + xCol4])[]
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, gTok * nCols + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and spRel == 1'i32:
          if hIdx == 0'i32:
            pfH(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
              pfH(bsCur, 0'i32)
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0)
        sk(16)
        hippoSyncthreads()
        kCol = nxtCol
      wmmaFinalizeAcc(acc)
      let lrOut = warpM * 16'i32 + lane16
      if warpK == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpK == 0'i32:
        let r = rowBase + lrOut
        if r < nRows:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            let gt = tokBase + lt
            if gt < seqLen:
              dst[gt * nRows + r] = hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]

  defineLinearQ6KWmma64x16PipeWKernel(linearQ6KWmma64x16PipeWKernel, false)
  defineLinearQ6KWmma64x16PipeWKernel(linearQ6KWmma64x16PipeWF16XKernel, true)

  template defineLinearQ4KWmma64x16PipeWKernel(kName: untyped, xIsFp16: static bool) =
    proc kName(dstData, xData: ptr cfloat, wData: ptr uint8,
               nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Opt #115/#130/#173: 256T K-split2 PipeW Q4_K WMMA 64x16 with native LDSM+HMMA+PRMT (optional direct FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpK = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = cint(blockIdx.x) * 64'i32
      let tokBase = cint(blockIdx.y) * 16'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 4'i32
      let xCol4 = (tid and 15'i32) * 4'i32
      let gTok = tokBase + xTok
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64 + int(warpK * 32'i32)
      let bTile = int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 144'i64
      var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
      template pfHdr(bsBase: int64) =
        when declared(hippoLoadU64):
          hdr0 = hippoLoadU64Aligned(addr w[bsBase])
          hdr1 = hippoLoadU64Aligned(addr w[bsBase + 8'i64])
        else:
          hdr0 = uint64(hippoLoadU32(addr w[bsBase])) or (uint64(hippoLoadU32(addr w[bsBase + 4'i64])) shl 32'u64)
          hdr1 = uint64(hippoLoadU32(addr w[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr w[bsBase + 12'i64])) shl 32'u64)
      template pfQ(bsBase: int64, grpIdx: cint) =
        let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          q64 = hippoLoadU64Aligned(addr w[qOff])
        else:
          q64 = uint64(hippoLoadU32(addr w[qOff])) or (uint64(hippoLoadU32(addr w[qOff + 4'i64])) shl 32'u64)
      if okRow:
        pfHdr(bsCur)
        pfQ(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let grp = (kCol shr 6'i32) and 3'i32
        if okRow:
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
          let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
          let sw2 = uint32(hdr1 shr 32'u64)
          let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(grp, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let ds0H2 = wmmaPackSameHalf2Dev(dVal * cfloat(sc0))
          let md0H2 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn0)))
          let ds1H2 = wmmaPackSameHalf2Dev(dVal * cfloat(sc1))
          let md1H2 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn1)))
          template u4(qw: uint32, off: static int) =
            wmmaUnpackQ4LoHi4U64Dev(qw, ds0H2, md0H2, ds1H2, md1H2,
                                    cast[ptr uint64](addr sW[oLo + off]),
                                    cast[ptr uint64](addr sW[oLo + 32 + off]))
          u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(q64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol4)
        if gTok < seqLen:
          when xIsFp16:
            cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[gTok * nCols + kCol + xCol4])[]
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, gTok * nCols + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and okRow:
          if grp < 3'i32:
            pfQ(bsCur, grp + 1'i32)
          else:
            bsCur = bsCur + 144'i64
            pfHdr(bsCur)
            pfQ(bsCur, 0'i32)
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0)
        sk(16)
        hippoSyncthreads()
        kCol = nxtCol
      wmmaFinalizeAcc(acc)
      let lrOut = warpM * 16'i32 + lane16
      if warpK == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpK == 0'i32:
        let r = rowBase + lrOut
        if r < nRows:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            let gt = tokBase + lt
            if gt < seqLen:
              dst[gt * nRows + r] = hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]

  defineLinearQ4KWmma64x16PipeWKernel(linearQ4KWmma64x16PipeWKernel, false)
  defineLinearQ4KWmma64x16PipeWKernel(linearQ4KWmma64x16PipeWF16XKernel, true)

  template defineLinearQ6KWmma64x32PipeWLowRegKernel(kName: untyped, xIsFp16: static bool) =
    proc kName(dstData, xData: ptr cfloat, wData: ptr uint8,
               nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Opt #122/#130/#173: 256T PipeW LowReg Q6_K WMMA 64x32 with native LDSM+HMMA (optional direct FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = cint(blockIdx.x) * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64
      let bTile = int(warpN * 16'i32) * WmmaStride64
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 210'i64
      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template pfH(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr w[scOff])
            ql0_64 = hippoLoadU64(addr w[qlOff])
            ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr w[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
      if okRow:
        dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
        pfH(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let spRel = (kCol shr 6'i32) and 1'i32
        let hIdx = (kCol shr 7'i32) and 1'i32
        if okRow:
          let scSh = sh0 + uint32(spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = uint32(spRel * 4'i32)
          let qhSh1 = qhSh0 + 2'u32
          template u4(qlw0, qlw1, qhw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
          u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol8)
        if xTok < seqLen:
          let xSrc = xTok * nCols + kCol + xCol8
          when xIsFp16:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr x16[xSrc], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, xSrc, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            loadX4(x, xSrc + 4'i32, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and spRel == 1'i32:
          if hIdx == 0'i32:
            pfH(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
              pfH(bsCur, 0'i32)
        wmmaSchedBarrierDev()
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0); sk(16); sk(32); sk(48)
        hippoSyncthreads()
        kCol = nxtCol
      wmmaFinalizeAcc(acc)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < nRows:
        let tBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let gt = tBase + cint(i * 2)
          if gt < seqLen:
            dst[gt * nRows + r] = hippoWmmaGetF32(acc, i)

  defineLinearQ6KWmma64x32PipeWLowRegKernel(linearQ6KWmma64x32PipeWLowRegKernel, false)
  defineLinearQ6KWmma64x32PipeWLowRegKernel(linearQ6KWmma64x32PipeWLowRegF16XKernel, true)

  template defineLinearQ4KWmma64x32PipeWLowRegKernel(kName: untyped, xIsFp16: static bool) =
    proc kName(dstData, xData: ptr cfloat, wData: ptr uint8,
               nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Opt #122/#130/#173: 256T PipeW LowReg Q4_K WMMA 64x32 with native LDSM+HMMA+PRMT (optional direct FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = cint(blockIdx.x) * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64
      let bTile = int(warpN * 16'i32) * WmmaStride64
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 144'i64
      var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
      template pfHdr(bsBase: int64) =
        when declared(hippoLoadU64):
          hdr0 = hippoLoadU64Aligned(addr w[bsBase])
          hdr1 = hippoLoadU64Aligned(addr w[bsBase + 8'i64])
        else:
          hdr0 = uint64(hippoLoadU32(addr w[bsBase])) or (uint64(hippoLoadU32(addr w[bsBase + 4'i64])) shl 32'u64)
          hdr1 = uint64(hippoLoadU32(addr w[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr w[bsBase + 12'i64])) shl 32'u64)
      template pfQ(bsBase: int64, grpIdx: cint) =
        let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          q64 = hippoLoadU64Aligned(addr w[qOff])
        else:
          q64 = uint64(hippoLoadU32(addr w[qOff])) or (uint64(hippoLoadU32(addr w[qOff + 4'i64])) shl 32'u64)
      if okRow:
        pfHdr(bsCur)
        pfQ(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let grp = (kCol shr 6'i32) and 3'i32
        if okRow:
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
          let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
          let sw2 = uint32(hdr1 shr 32'u64)
          let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(grp, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let ds0H2 = wmmaPackSameHalf2Dev(dVal * cfloat(sc0))
          let md0H2 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn0)))
          let ds1H2 = wmmaPackSameHalf2Dev(dVal * cfloat(sc1))
          let md1H2 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn1)))
          template u4(qw: uint32, off: static int) =
            wmmaUnpackQ4LoHi4U64Dev(qw, ds0H2, md0H2, ds1H2, md1H2,
                                    cast[ptr uint64](addr sW[oLo + off]),
                                    cast[ptr uint64](addr sW[oLo + 32 + off]))
          u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(q64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol8)
        if xTok < seqLen:
          let xSrc = xTok * nCols + kCol + xCol8
          when xIsFp16:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr x16[xSrc], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, xSrc, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            loadX4(x, xSrc + 4'i32, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and okRow:
          if grp < 3'i32:
            pfQ(bsCur, grp + 1'i32)
          else:
            bsCur = bsCur + 144'i64
            pfHdr(bsCur)
            pfQ(bsCur, 0'i32)
        wmmaSchedBarrierDev()
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0); sk(16); sk(32); sk(48)
        hippoSyncthreads()
        kCol = nxtCol
      wmmaFinalizeAcc(acc)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < nRows:
        let tBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let gt = tBase + cint(i * 2)
          if gt < seqLen:
            dst[gt * nRows + r] = hippoWmmaGetF32(acc, i)

  defineLinearQ4KWmma64x32PipeWLowRegKernel(linearQ4KWmma64x32PipeWLowRegKernel, false)
  defineLinearQ4KWmma64x32PipeWLowRegKernel(linearQ4KWmma64x32PipeWLowRegF16XKernel, true)

  template defineLinearF32Wmma16x32K4Kernel(kName: untyped, xF16: static bool) =
    proc kName(
      dstData, xData, wData: ptr cfloat,
      nCols, nRows, seqLen: cint
    ) {.hippoGlobal.} =
      ## Opt #123/#132/#173: 256T (1M x 2N x 4K) Bk=128 F32->FP16 WMMA small-row router with native LDSM+HMMA (seqLen 13..32, F32 or FP16 x).
      const St128 = 136
      var sW {.hippoShared16.}: array[16 * St128, uint16]
      var sX {.hippoShared16.}: array[32 * St128, uint16]
      var sRed {.hippoShared.}: array[4 * 16 * 32, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpN = warpId and 1'i32
      let warpK = warpId shr 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = cint(blockIdx.x) * 16'i32
      let w = cast[ptr UncheckedArray[cfloat]](wData)
      when xF16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)

      let wRow = tid shr 4'i32
      let wCol8 = (tid and 15'i32) * 8'i32
      let gRow = rowBase + wRow
      let okW = gRow < nRows
      let wDst = int(wRow) * St128 + int(wCol8)
      let xTok0 = tid shr 4'i32
      let xDst0 = int(xTok0) * St128 + int(wCol8)
      let xDst1 = int(xTok0 + 16'i32) * St128 + int(wCol8)

      var acc = hippoWmmaZeroF32()
      let aTile = int(warpK * 32'i32)
      let bTile = int(warpN * 16'i32) * St128 + int(warpK * 32'i32)

      var kCol = 0'i32
      while kCol < nCols:
        var v0, v1, v2, v3: cfloat
        if okW:
          let wSrc = gRow * nCols + kCol + wCol8
          loadX4(w, wSrc, v0, v1, v2, v3); wmmaStoreHalf4U64(sW, wDst, v0, v1, v2, v3)
          loadX4(w, wSrc + 4'i32, v0, v1, v2, v3); wmmaStoreHalf4U64(sW, wDst + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sW[wDst])[] = 0'u64; cast[ptr uint64](addr sW[wDst + 4])[] = 0'u64
        if xTok0 < seqLen:
          let xSrc0 = xTok0 * nCols + kCol + wCol8
          when xF16:
            var xv0 {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv0, addr x16[xSrc0], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst0], addr xv0)
          else:
            loadX4(x, xSrc0, v0, v1, v2, v3); wmmaStoreHalf4U64(sX, xDst0, v0, v1, v2, v3)
            loadX4(x, xSrc0 + 4'i32, v0, v1, v2, v3); wmmaStoreHalf4U64(sX, xDst0 + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst0])[] = 0'u64; cast[ptr uint64](addr sX[xDst0 + 4])[] = 0'u64
        if xTok0 + 16'i32 < seqLen:
          let xSrc1 = (xTok0 + 16'i32) * nCols + kCol + wCol8
          when xF16:
            var xv1 {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv1, addr x16[xSrc1], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst1], addr xv1)
          else:
            loadX4(x, xSrc1, v0, v1, v2, v3); wmmaStoreHalf4U64(sX, xDst1, v0, v1, v2, v3)
            loadX4(x, xSrc1 + 4'i32, v0, v1, v2, v3); wmmaStoreHalf4U64(sX, xDst1 + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst1])[] = 0'u64; cast[ptr uint64](addr sX[xDst1 + 4])[] = 0'u64
        hippoSyncthreads()

        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], St128, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], St128, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0); sk(16)
        hippoSyncthreads()
        kCol = kCol + 128'i32

      wmmaFinalizeAcc(acc)
      let tBase = warpN * 16'i32 + laneHi
      for i in 0 ..< 8:
        let lt = tBase + cint(i * 2)
        sRed[(int(warpK) * 16 + int(lane16)) * 32 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpK == 0'i32:
        let r = rowBase + lane16
        if r < nRows:
          for i in 0 ..< 8:
            let lt = tBase + cint(i * 2)
            if lt < seqLen:
              let o0 = int(lane16) * 32 + int(lt)
              dst[lt * nRows + r] = (sRed[o0] + sRed[512 + o0]) + (sRed[1024 + o0] + sRed[1536 + o0])

  defineLinearF32Wmma16x32K4Kernel(linearF32Wmma16x32K4Kernel, false)
  defineLinearF32Wmma16x32K4Kernel(linearF32Wmma16x32K4F16XKernel, true)

  defineWmmaPrefill32Bk64Kernel(linearQ4KWmma32Kernel, wmmaLoadTile64Q4K)
  defineWmmaPrefill64Bk64Kernel(linearQ4KWmma64Kernel, wmmaLoadTile64Q4K)
  defineWmmaPrefill64x128Kernel(linearQ4KWmma64x128Kernel, wmmaLoadTile64Q4KCoal4_256)
  defineWmmaPrefill64Bk64Kernel(linearQ4KWmma64F16XKernel, wmmaLoadTile64Q4K, true)
  defineWmmaPrefill32Bk64Kernel(linearQ5KWmma32Kernel, wmmaLoadTile64Q5K)
  defineWmmaPrefill64Bk64Kernel(linearQ5KWmma64Kernel, wmmaLoadTile64Q5K)
  defineWmmaPrefill64x128Kernel(linearQ5KWmma64x128Kernel, wmmaLoadTile64Q5KCoal4_256)
  defineWmmaPrefill64Bk64Kernel(linearQ5KWmma64F16XKernel, wmmaLoadTile64Q5K, true)
  defineWmmaPrefill64x128Kernel(linearQ5KWmma64x128F16XKernel, wmmaLoadTile64Q5KCoal4_256, true)
  defineWmmaPrefill32Bk64Kernel(linearIQ4XSWmma32Kernel, wmmaLoadTile64IQ4XS)
  defineWmmaPrefill64Bk64Kernel(linearIQ4XSWmma64Kernel, wmmaLoadTile64IQ4XS)
  defineWmmaPrefill64x128Kernel(linearIQ4XSWmma64x128Kernel, wmmaLoadTile64IQ4XSCoal4_256)
  defineWmmaPrefill64Bk64Kernel(linearIQ4XSWmma64F16XKernel, wmmaLoadTile64IQ4XS, true)
  defineWmmaPrefill64x128Kernel(linearIQ4XSWmma64x128F16XKernel, wmmaLoadTile64IQ4XSCoal4_256, true)
  defineWmmaPrefill32Bk64Kernel(linearQ6KWmma32Kernel, wmmaLoadTile64Q6K)
  defineWmmaPrefill64Bk64Kernel(linearQ6KWmma64Kernel, wmmaLoadTile64Q6K)
  defineWmmaPrefill64x128Kernel(linearQ6KWmma64x128Kernel, wmmaLoadTile64Q6KCoal4_256)
  defineWmmaPrefill64Bk64Kernel(linearQ6KWmma64F16XKernel, wmmaLoadTile64Q6K, true)
  defineWmmaPrefill32Kernel(linearQ8_0Wmma32Kernel, wmmaLoadTileQ8_0)
  defineWmmaPrefill64Kernel(linearQ8_0Wmma64Kernel, wmmaLoadTileQ8_0)
  defineWmmaPrefill32Bk64Kernel(linearQ8_0Wmma32Bk64Kernel, wmmaLoadTile64Q8_0)
  defineWmmaPrefill64Bk64Kernel(linearQ8_0Wmma64Bk64Kernel, wmmaLoadTile64Q8_0)
  defineWmmaPrefill64x128Kernel(linearQ8_0Wmma64x128Bk64Kernel, wmmaLoadTile64Q8_0Coal4_256)
  defineWmmaPrefill64Bk64Kernel(linearQ8_0Wmma64Bk64F16XKernel, wmmaLoadTile64Q8_0, true)
  defineWmmaPrefill32Kernel(linearBF16Wmma32Kernel, wmmaLoadTileBF16)
  defineWmmaPrefill64Kernel(linearBF16Wmma64Kernel, wmmaLoadTileBF16)

  proc linearF32Wmma32x32Kernel(dstData, xData, wData: ptr cfloat,
                                nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 128T 32x32 Bk=64 unrolled-load F32 WMMA prefill with coalesced (X, W) epilogue.
    var sW {.hippoShared16.}: array[32 * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[32 * WmmaStride64, uint16]
    let rowBase = cint(blockIdx.x) * 32'i32
    let tokBase = cint(blockIdx.y) * 32'i32
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let w = cast[ptr UncheckedArray[cfloat]](wData)
    let loadRow = tid shr 4'i32
    let loadCol = (tid and 15'i32) * 4'i32

    let gr0 = rowBase + loadRow; let gr1 = gr0 + 8'i32
    let gr2 = gr0 + 16'i32; let gr3 = gr0 + 24'i32
    let gt0 = tokBase + loadRow; let gt1 = gt0 + 8'i32
    let gt2 = gt0 + 16'i32; let gt3 = gt0 + 24'i32
    let vW0 = gr0 < nRows; let vW1 = gr1 < nRows; let vW2 = gr2 < nRows; let vW3 = gr3 < nRows
    let vX0 = gt0 < seqLen; let vX1 = gt1 < seqLen; let vX2 = gt2 < seqLen; let vX3 = gt3 < seqLen
    let wOff0 = int64(if vW0: gr0 else: 0'i32) * int64(nCols) + int64(loadCol)
    let wOff1 = int64(if vW1: gr1 else: 0'i32) * int64(nCols) + int64(loadCol)
    let wOff2 = int64(if vW2: gr2 else: 0'i32) * int64(nCols) + int64(loadCol)
    let wOff3 = int64(if vW3: gr3 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff0 = int64(if vX0: gt0 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff1 = int64(if vX1: gt1 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff2 = int64(if vX2: gt2 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff3 = int64(if vX3: gt3 else: 0'i32) * int64(nCols) + int64(loadCol)
    let dOff0 = int(loadRow) * WmmaStride64 + int(loadCol)

    var c0 = hippoWmmaZeroF32()
    var kBase = 0'i32
    while kBase < nCols:
      let kb = int64(kBase)
      var w0a, w0b, w0c, w0d, w1a, w1b, w1c, w1d: cfloat
      var w2a, w2b, w2c, w2d, w3a, w3b, w3c, w3d: cfloat
      var x0a, x0b, x0c, x0d, x1a, x1b, x1c, x1d: cfloat
      var x2a, x2b, x2c, x2d, x3a, x3b, x3c, x3d: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr w[wOff0 + kb], w0a, w0b, w0c, w0d)
        hippoLoadF32x4(addr w[wOff1 + kb], w1a, w1b, w1c, w1d)
        hippoLoadF32x4(addr w[wOff2 + kb], w2a, w2b, w2c, w2d)
        hippoLoadF32x4(addr w[wOff3 + kb], w3a, w3b, w3c, w3d)
        hippoLoadF32x4(addr x[xOff0 + kb], x0a, x0b, x0c, x0d)
        hippoLoadF32x4(addr x[xOff1 + kb], x1a, x1b, x1c, x1d)
        hippoLoadF32x4(addr x[xOff2 + kb], x2a, x2b, x2c, x2d)
        hippoLoadF32x4(addr x[xOff3 + kb], x3a, x3b, x3c, x3d)
      else:
        template ld4(arr: untyped, off: int64, a, b, c, d: var cfloat) =
          a = arr[off]; b = arr[off + 1'i64]; c = arr[off + 2'i64]; d = arr[off + 3'i64]
        ld4(w, wOff0 + kb, w0a, w0b, w0c, w0d); ld4(w, wOff1 + kb, w1a, w1b, w1c, w1d)
        ld4(w, wOff2 + kb, w2a, w2b, w2c, w2d); ld4(w, wOff3 + kb, w3a, w3b, w3c, w3d)
        ld4(x, xOff0 + kb, x0a, x0b, x0c, x0d); ld4(x, xOff1 + kb, x1a, x1b, x1c, x1d)
        ld4(x, xOff2 + kb, x2a, x2b, x2c, x2d); ld4(x, xOff3 + kb, x3a, x3b, x3c, x3d)
      template st4(arr: untyped, off: int, ok: bool, a, b, c, d: cfloat) =
        arr[off + 0] = if ok: hippoFloatToHalf(a) else: 0'u16
        arr[off + 1] = if ok: hippoFloatToHalf(b) else: 0'u16
        arr[off + 2] = if ok: hippoFloatToHalf(c) else: 0'u16
        arr[off + 3] = if ok: hippoFloatToHalf(d) else: 0'u16
      st4(sW, dOff0 + 0 * WmmaStride64, vW0, w0a, w0b, w0c, w0d)
      st4(sW, dOff0 + 8 * WmmaStride64, vW1, w1a, w1b, w1c, w1d)
      st4(sW, dOff0 + 16 * WmmaStride64, vW2, w2a, w2b, w2c, w2d)
      st4(sW, dOff0 + 24 * WmmaStride64, vW3, w3a, w3b, w3c, w3d)
      st4(sX, dOff0 + 0 * WmmaStride64, vX0, x0a, x0b, x0c, x0d)
      st4(sX, dOff0 + 8 * WmmaStride64, vX1, x1a, x1b, x1c, x1d)
      st4(sX, dOff0 + 16 * WmmaStride64, vX2, x2a, x2b, x2c, x2d)
      st4(sX, dOff0 + 24 * WmmaStride64, vX3, x3a, x3b, x3c, x3d)
      hippoSyncthreads()

      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64
      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      template stepK(kOff: static int) =
        var fA {.noinit.}: HippoWmmaHalf16
        var fB {.noinit.}: HippoWmmaHalf16
        for i in 0 ..< 16:
          hippoWmmaSetF16(fA, i, sW[aRowBase + kOff + i])
          hippoWmmaSetF16(fB, i, sX[bRowBase + kOff + i])
        c0 = hippoWmmaF32_16x16x16_f16(fB, fA, c0)
      stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kBase = kBase + 64'i32

    let r = rowBase + warpM * 16'i32 + lane16
    if r < nRows:
      let tBase = tokBase + warpN * 16'i32 + laneHi
      for i in 0 ..< 8:
        let t = tBase + cint(i * 2)
        if t < seqLen:
          dst[t * nRows + r] = hippoWmmaGetF32(c0, i)

  proc linearF32Wmma16x64Kernel(dstData, xData, wData: ptr cfloat,
                                nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 128T 16x64 Bk=64 unrolled-load F32 WMMA prefill (halves W traffic for MoE routers).
    var sW {.hippoShared16.}: array[16 * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[64 * WmmaStride64, uint16]
    let rowBase = cint(blockIdx.x) * 16'i32
    let tokBase = cint(blockIdx.y) * 64'i32
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let w = cast[ptr UncheckedArray[cfloat]](wData)
    let loadRow = tid shr 4'i32
    let loadCol = (tid and 15'i32) * 4'i32

    let gr0 = rowBase + loadRow; let gr1 = gr0 + 8'i32
    let vW0 = gr0 < nRows; let vW1 = gr1 < nRows
    let wOff0 = int64(if vW0: gr0 else: 0'i32) * int64(nCols) + int64(loadCol)
    let wOff1 = int64(if vW1: gr1 else: 0'i32) * int64(nCols) + int64(loadCol)
    let gt0 = tokBase + loadRow; let gt1 = gt0 + 8'i32; let gt2 = gt0 + 16'i32; let gt3 = gt0 + 24'i32
    let gt4 = gt0 + 32'i32; let gt5 = gt0 + 40'i32; let gt6 = gt0 + 48'i32; let gt7 = gt0 + 56'i32
    let vX0 = gt0 < seqLen; let vX1 = gt1 < seqLen; let vX2 = gt2 < seqLen; let vX3 = gt3 < seqLen
    let vX4 = gt4 < seqLen; let vX5 = gt5 < seqLen; let vX6 = gt6 < seqLen; let vX7 = gt7 < seqLen
    let xOff0 = int64(if vX0: gt0 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff1 = int64(if vX1: gt1 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff2 = int64(if vX2: gt2 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff3 = int64(if vX3: gt3 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff4 = int64(if vX4: gt4 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff5 = int64(if vX5: gt5 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff6 = int64(if vX6: gt6 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff7 = int64(if vX7: gt7 else: 0'i32) * int64(nCols) + int64(loadCol)
    let dOff0 = int(loadRow) * WmmaStride64 + int(loadCol)

    var c0 = hippoWmmaZeroF32()
    var kBase = 0'i32
    while kBase < nCols:
      let kb = int64(kBase)
      var w0a, w0b, w0c, w0d, w1a, w1b, w1c, w1d: cfloat
      var x0a, x0b, x0c, x0d, x1a, x1b, x1c, x1d: cfloat
      var x2a, x2b, x2c, x2d, x3a, x3b, x3c, x3d: cfloat
      var x4a, x4b, x4c, x4d, x5a, x5b, x5c, x5d: cfloat
      var x6a, x6b, x6c, x6d, x7a, x7b, x7c, x7d: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr w[wOff0 + kb], w0a, w0b, w0c, w0d)
        hippoLoadF32x4(addr w[wOff1 + kb], w1a, w1b, w1c, w1d)
        hippoLoadF32x4(addr x[xOff0 + kb], x0a, x0b, x0c, x0d)
        hippoLoadF32x4(addr x[xOff1 + kb], x1a, x1b, x1c, x1d)
        hippoLoadF32x4(addr x[xOff2 + kb], x2a, x2b, x2c, x2d)
        hippoLoadF32x4(addr x[xOff3 + kb], x3a, x3b, x3c, x3d)
        hippoLoadF32x4(addr x[xOff4 + kb], x4a, x4b, x4c, x4d)
        hippoLoadF32x4(addr x[xOff5 + kb], x5a, x5b, x5c, x5d)
        hippoLoadF32x4(addr x[xOff6 + kb], x6a, x6b, x6c, x6d)
        hippoLoadF32x4(addr x[xOff7 + kb], x7a, x7b, x7c, x7d)
      else:
        template ld4(arr: untyped, off: int64, a, b, c, d: var cfloat) =
          a = arr[off]; b = arr[off + 1'i64]; c = arr[off + 2'i64]; d = arr[off + 3'i64]
        ld4(w, wOff0 + kb, w0a, w0b, w0c, w0d); ld4(w, wOff1 + kb, w1a, w1b, w1c, w1d)
        ld4(x, xOff0 + kb, x0a, x0b, x0c, x0d); ld4(x, xOff1 + kb, x1a, x1b, x1c, x1d)
        ld4(x, xOff2 + kb, x2a, x2b, x2c, x2d); ld4(x, xOff3 + kb, x3a, x3b, x3c, x3d)
        ld4(x, xOff4 + kb, x4a, x4b, x4c, x4d); ld4(x, xOff5 + kb, x5a, x5b, x5c, x5d)
        ld4(x, xOff6 + kb, x6a, x6b, x6c, x6d); ld4(x, xOff7 + kb, x7a, x7b, x7c, x7d)
      template st4(arr: untyped, off: int, ok: bool, a, b, c, d: cfloat) =
        arr[off + 0] = if ok: hippoFloatToHalf(a) else: 0'u16
        arr[off + 1] = if ok: hippoFloatToHalf(b) else: 0'u16
        arr[off + 2] = if ok: hippoFloatToHalf(c) else: 0'u16
        arr[off + 3] = if ok: hippoFloatToHalf(d) else: 0'u16
      st4(sW, dOff0 + 0 * WmmaStride64, vW0, w0a, w0b, w0c, w0d)
      st4(sW, dOff0 + 8 * WmmaStride64, vW1, w1a, w1b, w1c, w1d)
      st4(sX, dOff0 + 0 * WmmaStride64, vX0, x0a, x0b, x0c, x0d)
      st4(sX, dOff0 + 8 * WmmaStride64, vX1, x1a, x1b, x1c, x1d)
      st4(sX, dOff0 + 16 * WmmaStride64, vX2, x2a, x2b, x2c, x2d)
      st4(sX, dOff0 + 24 * WmmaStride64, vX3, x3a, x3b, x3c, x3d)
      st4(sX, dOff0 + 32 * WmmaStride64, vX4, x4a, x4b, x4c, x4d)
      st4(sX, dOff0 + 40 * WmmaStride64, vX5, x5a, x5b, x5c, x5d)
      st4(sX, dOff0 + 48 * WmmaStride64, vX6, x6a, x6b, x6c, x6d)
      st4(sX, dOff0 + 56 * WmmaStride64, vX7, x7a, x7b, x7c, x7d)
      hippoSyncthreads()

      let aRowBase = int(lane16) * WmmaStride64
      let bRowBase = int(warpId * 16'i32 + lane16) * WmmaStride64
      template stepK(kOff: static int) =
        var fA {.noinit.}: HippoWmmaHalf16
        var fB {.noinit.}: HippoWmmaHalf16
        for i in 0 ..< 16:
          hippoWmmaSetF16(fA, i, sW[aRowBase + kOff + i])
          hippoWmmaSetF16(fB, i, sX[bRowBase + kOff + i])
        c0 = hippoWmmaF32_16x16x16_f16(fB, fA, c0)
      stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kBase = kBase + 64'i32

    let r = rowBase + lane16
    if r < nRows:
      let tBase = tokBase + warpId * 16'i32 + laneHi
      for i in 0 ..< 8:
        let t = tBase + cint(i * 2)
        if t < seqLen:
          dst[t * nRows + r] = hippoWmmaGetF32(c0, i)

  proc linearF32Wmma64x64F16XKernel(dstData, xData, wData: ptr cfloat,
                                    nCols, nRows, seqLen, outFp16Flag: cint) {.hippoGlobal.} =
    ## 128T 64x64 Bk=64 F32-weight x FP16-activation WMMA prefill (ds_load_b128, zero spill, MoE router).
    var sW {.hippoShared16.}: array[64 * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[64 * WmmaStride64, uint16]
    let rowBase = cint(blockIdx.x) * 64'i32
    let tokBase = cint(blockIdx.y) * 64'i32
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let x16 = cast[ptr UncheckedArray[uint16]](xData)
    let w = cast[ptr UncheckedArray[cfloat]](wData)
    let wRow0 = tid shr 4'i32
    let wCol = (tid and 15'i32) * 4'i32
    let xRow0 = tid shr 2'i32
    let xCol = (tid and 3'i32) * 16'i32
    let b0Tile = int(warpN * 32'i32) * WmmaStride64
    let b1Tile = int(warpN * 32'i32 + 16'i32) * WmmaStride64
    let a0Tile = int(warpM * 32'i32) * WmmaStride64
    let a1Tile = int(warpM * 32'i32 + 16'i32) * WmmaStride64

    var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
    var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
    var fA0 {.noinit.}: HippoWmmaTileFrag; var fA1 {.noinit.}: HippoWmmaTileFrag
    var fB0 {.noinit.}: HippoWmmaTileFrag; var fB1 {.noinit.}: HippoWmmaTileFrag
    var kBase = 0'i32
    while kBase < nCols:
      var rp = 0'i32
      while rp < 64'i32:
        let lr = wRow0 + rp
        let gr = rowBase + lr
        let dOff = int(lr) * WmmaStride64 + int(wCol)
        if gr < nRows:
          var a, b, c, d: cfloat
          when declared(hippoLoadF32x4Aligned):
            hippoLoadF32x4Aligned(addr w[int64(gr) * int64(nCols) + int64(kBase + wCol)], a, b, c, d)
          elif declared(hippoLoadF32x4):
            hippoLoadF32x4(addr w[int64(gr) * int64(nCols) + int64(kBase + wCol)], a, b, c, d)
          else:
            let wb = int64(gr) * int64(nCols) + int64(kBase + wCol)
            a = w[wb]; b = w[wb + 1'i64]; c = w[wb + 2'i64]; d = w[wb + 3'i64]
          wmmaStoreHalf4U64(sW, dOff, a, b, c, d)
        else:
          cast[ptr uint64](addr sW[dOff])[] = 0'u64
        rp = rp + 8'i32
      template ldX(tOff: static cint) =
        block:
          let lt = xRow0 + tOff
          let gt = tokBase + lt
          let dOff = int(lt) * WmmaStride64 + int(xCol)
          wmmaCopy32BToLdsDev(addr sX[dOff],
                              addr x16[int64(gt) * int64(nCols) + int64(kBase + xCol)],
                              if gt < seqLen: 1'i32 else: 0'i32)
      ldX(0'i32); ldX(32'i32)
      hippoSyncthreads()

      template stepK(ko: static int) =
        wmmaLoadTile16(fA0, addr sW[a0Tile + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fA1, addr sW[a1Tile + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fB0, addr sX[b0Tile + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fB1, addr sX[b1Tile + ko], WmmaStride64, lane16)
        c00 = wmmaMmaNative(fB0, fA0, c00)
        c01 = wmmaMmaNative(fB1, fA0, c01)
        c10 = wmmaMmaNative(fB0, fA1, c10)
        c11 = wmmaMmaNative(fB1, fA1, c11)
      stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kBase = kBase + 64'i32

    wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
    wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
    wmmaStoreTile2x2Epilogue(dstData, outFp16Flag,
                             rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                             c00, c01, c10, c11)

  proc linearF32Wmma32x32PipeF16XKernel(dstData, xData, wData: ptr cfloat,
                                        nCols, nRows, seqLen, outFp16Flag: cint) {.hippoGlobal.} =
    ## Opt #185: 128T 32x32 Bk=64 PipeW+PipeX F32-weight x FP16-activation WMMA (4x higher grid for MoE router, CUDA Swz64, 0 spill).
    when HippoRuntime == "CUDA":
      const Stride64 = 64
    else:
      const Stride64 = WmmaStride64
    var sW {.hippoShared16.}: array[32 * Stride64, uint16]
    var sX {.hippoShared16.}: array[32 * Stride64, uint16]
    let rowBase = cint(blockIdx.x) * 32'i32
    let tokBase = cint(blockIdx.y) * 32'i32
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let x16 = cast[ptr UncheckedArray[uint16]](xData)
    let w = cast[ptr UncheckedArray[cfloat]](wData)

    let wRow0 = tid shr 4'i32
    let wCol = (tid and 15'i32) * 4'i32
    let gr0 = rowBase + wRow0
    let gr1 = gr0 + 8'i32
    let gr2 = gr0 + 16'i32
    let gr3 = gr0 + 24'i32
    let okW0 = gr0 < nRows
    let okW1 = gr1 < nRows
    let okW2 = gr2 < nRows
    let okW3 = gr3 < nRows
    let wOff0 = int64(gr0) * int64(nCols) + int64(wCol)
    let wOff1 = int64(gr1) * int64(nCols) + int64(wCol)
    let wOff2 = int64(gr2) * int64(nCols) + int64(wCol)
    let wOff3 = int64(gr3) * int64(nCols) + int64(wCol)
    when HippoRuntime == "CUDA":
      let dWCol = int(wCol) xor ((int(wRow0) and 7) shl 3)
    else:
      let dWCol = int(wCol)
    let dW0 = int(wRow0) * Stride64 + dWCol
    let dW1 = dW0 + 8 * Stride64
    let dW2 = dW0 + 16 * Stride64
    let dW3 = dW0 + 24 * Stride64

    let xRow = tid shr 2'i32
    let xCol = (tid and 3'i32) * 16'i32
    let gTok = tokBase + xRow
    let okT = if gTok < seqLen: 1'i32 else: 0'i32
    let xOff = int64(gTok) * int64(nCols) + int64(xCol)
    when HippoRuntime == "CUDA":
      let swzX = (int(xRow) and 7) shl 3
      let dXa = int(xRow) * Stride64 + (int(xCol) xor swzX)
      let dXb = int(xRow) * Stride64 + ((int(xCol) + 8) xor swzX)
    else:
      let dXa = int(xRow) * Stride64 + int(xCol)

    let aRowOff = int(warpM * 16'i32)
    let bRowOff = int(warpN * 16'i32)
    let aTile = aRowOff * Stride64
    let bTile = bRowOff * Stride64

    var c0 = hippoWmmaZeroF32()
    var xv {.noinit.}: WmmaX32Dev
    var w0a = 0.0'f32; var w0b = 0.0'f32; var w0c = 0.0'f32; var w0d = 0.0'f32
    var w1a = 0.0'f32; var w1b = 0.0'f32; var w1c = 0.0'f32; var w1d = 0.0'f32
    var w2a = 0.0'f32; var w2b = 0.0'f32; var w2c = 0.0'f32; var w2d = 0.0'f32
    var w3a = 0.0'f32; var w3b = 0.0'f32; var w3c = 0.0'f32; var w3d = 0.0'f32

    template prefRowW(okFlag: bool, offBase: int64, kb: int64, a, b, c, d: var cfloat) =
      if okFlag:
        when declared(hippoLoadF32x4Aligned):
          hippoLoadF32x4Aligned(addr w[offBase + kb], a, b, c, d)
        elif declared(hippoLoadF32x4):
          hippoLoadF32x4(addr w[offBase + kb], a, b, c, d)
        else:
          let p = offBase + kb
          a = w[p]; b = w[p + 1'i64]; c = w[p + 2'i64]; d = w[p + 3'i64]

    template prefAll(kb: cint) =
      let kb64 = int64(kb)
      prefRowW(okW0, wOff0, kb64, w0a, w0b, w0c, w0d)
      prefRowW(okW1, wOff1, kb64, w1a, w1b, w1c, w1d)
      prefRowW(okW2, wOff2, kb64, w2a, w2b, w2c, w2d)
      prefRowW(okW3, wOff3, kb64, w3a, w3b, w3c, w3d)
      wmmaLoad32BOutDev(addr xv, addr x16[xOff + kb64], okT)

    prefAll(0'i32)

    var kBase = 0'i32
    while kBase < nCols:
      cast[ptr uint64](addr sW[dW0])[] = if okW0: wmmaPackHalf4Dev(w0a, w0b, w0c, w0d) else: 0'u64
      cast[ptr uint64](addr sW[dW1])[] = if okW1: wmmaPackHalf4Dev(w1a, w1b, w1c, w1d) else: 0'u64
      cast[ptr uint64](addr sW[dW2])[] = if okW2: wmmaPackHalf4Dev(w2a, w2b, w2c, w2d) else: 0'u64
      cast[ptr uint64](addr sW[dW3])[] = if okW3: wmmaPackHalf4Dev(w3a, w3b, w3c, w3d) else: 0'u64
      when HippoRuntime == "CUDA":
        wmmaStore32BToLdsPairDev(addr sX[dXa], addr sX[dXb], addr xv)
      else:
        wmmaStore32BToLdsDev(addr sX[dXa], addr xv)
      hippoSyncthreads()

      let nextK = kBase + 64'i32
      if nextK < nCols:
        prefAll(nextK)

      template stepK(ko: static int) =
        var fA {.noinit.}: HippoWmmaTileFrag
        var fB {.noinit.}: HippoWmmaTileFrag
        when HippoRuntime == "CUDA":
          wmmaLoadTile16Swz64(fA, addr sW[0], aRowOff, ko)
          wmmaLoadTile16Swz64(fB, addr sX[0], bRowOff, ko)
        else:
          wmmaLoadTile16(fA, addr sW[aTile + ko], Stride64, lane16)
          wmmaLoadTile16(fB, addr sX[bTile + ko], Stride64, lane16)
        c0 = wmmaMmaNative(fB, fA, c0)
      stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kBase = nextK

    wmmaFinalizeAcc(c0)
    let r = rowBase + warpM * 16'i32 + lane16
    if r < nRows:
      let tBase = tokBase + warpN * 16'i32 + laneHi
      if outFp16Flag != 0'i32:
        let dst16 = cast[ptr UncheckedArray[uint16]](dstData)
        for i in 0 ..< 8:
          let ot = tBase + cint(i * 2)
          if ot < seqLen:
            dst16[int64(ot) * int64(nRows) + int64(r)] = hippoFloatToHalf(hippoWmmaGetF32(c0, i))
      else:
        let dst = cast[ptr UncheckedArray[cfloat]](dstData)
        for i in 0 ..< 8:
          let ot = tBase + cint(i * 2)
          if ot < seqLen:
            dst[int64(ot) * int64(nRows) + int64(r)] = hippoWmmaGetF32(c0, i)

  proc linearF32Wmma32x256Bk64F16XKernel(dstData, xData, wData: ptr cfloat,
                                         nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## Opt #96: 256T 32x256 Bk=64 PipeW+PipeX F32-weight x FP16-activation WMMA (4x fewer router weight reads, 0 spill).
    var sW {.hippoShared16.}: array[32 * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[256 * WmmaStride64, uint16]
    let rowBase = cint(blockIdx.x) * 32'i32
    let tokBase = cint(blockIdx.y) * 256'i32
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 2'i32
    let warpN = warpId and 3'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let x16 = cast[ptr UncheckedArray[uint16]](xData)
    let w = cast[ptr UncheckedArray[cfloat]](wData)
    let wLr0 = tid shr 4'i32
    let wCol = (tid and 15'i32) * 4'i32
    let gRow0 = rowBase + wLr0
    let gRow1 = gRow0 + 16'i32
    let okW0 = gRow0 < nRows
    let okW1 = gRow1 < nRows
    let dW0 = int(wLr0) * WmmaStride64 + int(wCol)
    let dW1 = int(wLr0 + 16'i32) * WmmaStride64 + int(wCol)
    let xRow0 = tid shr 2'i32
    let xCol = (tid and 3'i32) * 16'i32
    let gT0 = tokBase + xRow0
    let gT1 = gT0 + 64'i32
    let gT2 = gT0 + 128'i32
    let gT3 = gT0 + 192'i32
    let okT0 = if gT0 < seqLen: 1'i32 else: 0'i32
    let okT1 = if gT1 < seqLen: 1'i32 else: 0'i32
    let okT2 = if gT2 < seqLen: 1'i32 else: 0'i32
    let okT3 = if gT3 < seqLen: 1'i32 else: 0'i32
    let dX0 = int(xRow0) * WmmaStride64 + int(xCol)
    let dX1 = int(xRow0 + 64'i32) * WmmaStride64 + int(xCol)
    let dX2 = int(xRow0 + 128'i32) * WmmaStride64 + int(xCol)
    let dX3 = int(xRow0 + 192'i32) * WmmaStride64 + int(xCol)
    let aRow = int(warpM * 16'i32 + lane16) * WmmaStride64
    let bBase = int(warpN * 64'i32 + lane16) * WmmaStride64

    var c0 = hippoWmmaZeroF32(); var c1 = hippoWmmaZeroF32()
    var c2 = hippoWmmaZeroF32(); var c3 = hippoWmmaZeroF32()
    var xv0 {.noinit.}: WmmaX32Dev; var xv1 {.noinit.}: WmmaX32Dev
    var xv2 {.noinit.}: WmmaX32Dev; var xv3 {.noinit.}: WmmaX32Dev
    var w0a, w0b, w0c, w0d, w1a, w1b, w1c, w1d: cfloat
    template prefAll(kb: cint) =
      if okW0:
        when declared(hippoLoadF32x4Aligned):
          hippoLoadF32x4Aligned(addr w[int64(gRow0) * int64(nCols) + int64(kb + wCol)], w0a, w0b, w0c, w0d)
        elif declared(hippoLoadF32x4):
          hippoLoadF32x4(addr w[int64(gRow0) * int64(nCols) + int64(kb + wCol)], w0a, w0b, w0c, w0d)
        else:
          let wb0 = int64(gRow0) * int64(nCols) + int64(kb + wCol)
          w0a = w[wb0]; w0b = w[wb0 + 1'i64]; w0c = w[wb0 + 2'i64]; w0d = w[wb0 + 3'i64]
      if okW1:
        when declared(hippoLoadF32x4Aligned):
          hippoLoadF32x4Aligned(addr w[int64(gRow1) * int64(nCols) + int64(kb + wCol)], w1a, w1b, w1c, w1d)
        elif declared(hippoLoadF32x4):
          hippoLoadF32x4(addr w[int64(gRow1) * int64(nCols) + int64(kb + wCol)], w1a, w1b, w1c, w1d)
        else:
          let wb1 = int64(gRow1) * int64(nCols) + int64(kb + wCol)
          w1a = w[wb1]; w1b = w[wb1 + 1'i64]; w1c = w[wb1 + 2'i64]; w1d = w[wb1 + 3'i64]
      wmmaLoad32BOutDev(addr xv0, addr x16[gT0 * nCols + kb + xCol], okT0)
      wmmaLoad32BOutDev(addr xv1, addr x16[gT1 * nCols + kb + xCol], okT1)
      wmmaLoad32BOutDev(addr xv2, addr x16[gT2 * nCols + kb + xCol], okT2)
      wmmaLoad32BOutDev(addr xv3, addr x16[gT3 * nCols + kb + xCol], okT3)
    prefAll(0'i32)

    var kBase = 0'i32
    while kBase < nCols:
      cast[ptr uint64](addr sW[dW0])[] = if okW0: wmmaPackHalf4Dev(w0a, w0b, w0c, w0d) else: 0'u64
      cast[ptr uint64](addr sW[dW1])[] = if okW1: wmmaPackHalf4Dev(w1a, w1b, w1c, w1d) else: 0'u64
      wmmaStore32BToLdsDev(addr sX[dX0], addr xv0)
      wmmaStore32BToLdsDev(addr sX[dX1], addr xv1)
      wmmaStore32BToLdsDev(addr sX[dX2], addr xv2)
      wmmaStore32BToLdsDev(addr sX[dX3], addr xv3)
      hippoSyncthreads()

      let nextK = kBase + 64'i32
      if nextK < nCols:
        prefAll(nextK)

      let aTile = int(warpM * 16'i32) * WmmaStride64
      let bTile = int(warpN * 64'i32) * WmmaStride64
      template stepK(ko: static int) =
        var fA {.noinit.}: HippoWmmaTileFrag
        var fB0 {.noinit.}: HippoWmmaTileFrag
        var fB1 {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fA, addr sW[aTile + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fB0, addr sX[bTile + 0 * WmmaStride64 + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fB1, addr sX[bTile + 16 * WmmaStride64 + ko], WmmaStride64, lane16)
        c0 = wmmaMmaNative(fB0, fA, c0)
        c1 = wmmaMmaNative(fB1, fA, c1)
        wmmaLoadTile16(fB0, addr sX[bTile + 32 * WmmaStride64 + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fB1, addr sX[bTile + 48 * WmmaStride64 + ko], WmmaStride64, lane16)
        c2 = wmmaMmaNative(fB0, fA, c2)
        c3 = wmmaMmaNative(fB1, fA, c3)
      stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kBase = nextK

    wmmaFinalizeAcc(c0); wmmaFinalizeAcc(c1)
    wmmaFinalizeAcc(c2); wmmaFinalizeAcc(c3)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let r = rowBase + warpM * 16'i32 + lane16
    if r < nRows:
      let tBase = tokBase + warpN * 64'i32 + laneHi
      template st16(cv: HippoWmmaFloat8, tOff: static cint) =
        for i in 0 ..< 8:
          let ot = tBase + tOff + cint(i * 2)
          if ot < seqLen:
            dst[int64(ot) * int64(nRows) + int64(r)] = hippoWmmaGetF32(cv, i)
      st16(c0, 0'i32); st16(c1, 16'i32); st16(c2, 32'i32); st16(c3, 48'i32)

  proc linearBF16Wmma32x32Bk64Kernel(dstData, xData: ptr cfloat, wData: ptr uint16,
                                     nCols, nRows, seqLen: cint) {.hippoGlobal.} =
    ## 128T 32x32 Bk=64 unrolled-load BF16 WMMA prefill with coalesced (X, W) epilogue.
    var sW {.hippoShared16.}: array[32 * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[32 * WmmaStride64, uint16]
    let rowBase = cint(blockIdx.x) * 32'i32
    let tokBase = cint(blockIdx.y) * 32'i32
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let w = cast[ptr UncheckedArray[uint16]](wData)
    let loadRow = tid shr 4'i32
    let loadCol = (tid and 15'i32) * 4'i32

    let gr0 = rowBase + loadRow; let gr1 = gr0 + 8'i32
    let gr2 = gr0 + 16'i32; let gr3 = gr0 + 24'i32
    let gt0 = tokBase + loadRow; let gt1 = gt0 + 8'i32
    let gt2 = gt0 + 16'i32; let gt3 = gt0 + 24'i32
    let vW0 = gr0 < nRows; let vW1 = gr1 < nRows; let vW2 = gr2 < nRows; let vW3 = gr3 < nRows
    let vX0 = gt0 < seqLen; let vX1 = gt1 < seqLen; let vX2 = gt2 < seqLen; let vX3 = gt3 < seqLen
    let wOff0 = int64(if vW0: gr0 else: 0'i32) * int64(nCols) + int64(loadCol)
    let wOff1 = int64(if vW1: gr1 else: 0'i32) * int64(nCols) + int64(loadCol)
    let wOff2 = int64(if vW2: gr2 else: 0'i32) * int64(nCols) + int64(loadCol)
    let wOff3 = int64(if vW3: gr3 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff0 = int64(if vX0: gt0 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff1 = int64(if vX1: gt1 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff2 = int64(if vX2: gt2 else: 0'i32) * int64(nCols) + int64(loadCol)
    let xOff3 = int64(if vX3: gt3 else: 0'i32) * int64(nCols) + int64(loadCol)
    let dOff0 = int(loadRow) * WmmaStride64 + int(loadCol)

    var c0 = hippoWmmaZeroF32()
    var kBase = 0'i32
    while kBase < nCols:
      let kb = int64(kBase)
      var x0a, x0b, x0c, x0d, x1a, x1b, x1c, x1d: cfloat
      var x2a, x2b, x2c, x2d, x3a, x3b, x3c, x3d: cfloat
      when declared(hippoLoadU64):
        let pk0 = hippoLoadU64(cast[ptr uint8](addr w[wOff0 + kb]))
        let pk1 = hippoLoadU64(cast[ptr uint8](addr w[wOff1 + kb]))
        let pk2 = hippoLoadU64(cast[ptr uint8](addr w[wOff2 + kb]))
        let pk3 = hippoLoadU64(cast[ptr uint8](addr w[wOff3 + kb]))
      else:
        template ldU64(off: int64): uint64 =
          uint64(w[off]) or (uint64(w[off + 1'i64]) shl 16) or
          (uint64(w[off + 2'i64]) shl 32) or (uint64(w[off + 3'i64]) shl 48)
        let pk0 = ldU64(wOff0 + kb); let pk1 = ldU64(wOff1 + kb)
        let pk2 = ldU64(wOff2 + kb); let pk3 = ldU64(wOff3 + kb)
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr x[xOff0 + kb], x0a, x0b, x0c, x0d)
        hippoLoadF32x4(addr x[xOff1 + kb], x1a, x1b, x1c, x1d)
        hippoLoadF32x4(addr x[xOff2 + kb], x2a, x2b, x2c, x2d)
        hippoLoadF32x4(addr x[xOff3 + kb], x3a, x3b, x3c, x3d)
      else:
        template ld4(arr: untyped, off: int64, a, b, c, d: var cfloat) =
          a = arr[off]; b = arr[off + 1'i64]; c = arr[off + 2'i64]; d = arr[off + 3'i64]
        ld4(x, xOff0 + kb, x0a, x0b, x0c, x0d); ld4(x, xOff1 + kb, x1a, x1b, x1c, x1d)
        ld4(x, xOff2 + kb, x2a, x2b, x2c, x2d); ld4(x, xOff3 + kb, x3a, x3b, x3c, x3d)
      template stBf(off: int, ok: bool, pk: uint64) =
        sW[off + 0] = if ok: hippoFloatToHalf(cast[cfloat](uint32(pk and 0xFFFF'u64) shl 16)) else: 0'u16
        sW[off + 1] = if ok: hippoFloatToHalf(cast[cfloat](uint32((pk shr 16) and 0xFFFF'u64) shl 16)) else: 0'u16
        sW[off + 2] = if ok: hippoFloatToHalf(cast[cfloat](uint32((pk shr 32) and 0xFFFF'u64) shl 16)) else: 0'u16
        sW[off + 3] = if ok: hippoFloatToHalf(cast[cfloat](uint32(pk shr 48) shl 16)) else: 0'u16
      template stX(off: int, ok: bool, a, b, c, d: cfloat) =
        sX[off + 0] = if ok: hippoFloatToHalf(a) else: 0'u16
        sX[off + 1] = if ok: hippoFloatToHalf(b) else: 0'u16
        sX[off + 2] = if ok: hippoFloatToHalf(c) else: 0'u16
        sX[off + 3] = if ok: hippoFloatToHalf(d) else: 0'u16
      stBf(dOff0 + 0 * WmmaStride64, vW0, pk0); stBf(dOff0 + 8 * WmmaStride64, vW1, pk1)
      stBf(dOff0 + 16 * WmmaStride64, vW2, pk2); stBf(dOff0 + 24 * WmmaStride64, vW3, pk3)
      stX(dOff0 + 0 * WmmaStride64, vX0, x0a, x0b, x0c, x0d); stX(dOff0 + 8 * WmmaStride64, vX1, x1a, x1b, x1c, x1d)
      stX(dOff0 + 16 * WmmaStride64, vX2, x2a, x2b, x2c, x2d); stX(dOff0 + 24 * WmmaStride64, vX3, x3a, x3b, x3c, x3d)
      hippoSyncthreads()

      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64
      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      template stepK(kOff: static int) =
        var fA {.noinit.}: HippoWmmaHalf16
        var fB {.noinit.}: HippoWmmaHalf16
        for i in 0 ..< 16:
          hippoWmmaSetF16(fA, i, sW[aRowBase + kOff + i])
          hippoWmmaSetF16(fB, i, sX[bRowBase + kOff + i])
        c0 = hippoWmmaF32_16x16x16_f16(fB, fA, c0)
      stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kBase = kBase + 64'i32

    let r = rowBase + warpM * 16'i32 + lane16
    if r < nRows:
      let tBase = tokBase + warpN * 16'i32 + laneHi
      for i in 0 ..< 8:
        let t = tBase + cint(i * 2)
        if t < seqLen:
          dst[t * nRows + r] = hippoWmmaGetF32(c0, i)

  proc linearBF16Wmma64x128PipeF16XKernel(dstData, xData: ptr cfloat, wData: ptr uint16,
                                          nCols, nRows, seqLen, outFp16Flag: cint) {.hippoGlobal.} =
    ## Opt #97/#170: 256T 64x128 Bk=64 PipeW+PipeX BF16-weight x FP16-activation WMMA with CUDA LDSM/native MMA.
    var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[128 * WmmaStride64, uint16]
    let rowBase = cint(blockIdx.x) * 64'i32
    let tokBase = cint(blockIdx.y) * 128'i32
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 2'i32
    let warpN = warpId and 3'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let x16 = cast[ptr UncheckedArray[uint16]](xData)
    let w = cast[ptr UncheckedArray[uint16]](wData)
    let wRow0 = tid shr 4'i32
    let wCol = (tid and 15'i32) * 4'i32
    let xRow0 = tid shr 2'i32
    let xCol = (tid and 3'i32) * 16'i32
    let gT0 = tokBase + xRow0
    let gT1 = gT0 + 64'i32
    let okT0 = if gT0 < seqLen: 1'i32 else: 0'i32
    let okT1 = if gT1 < seqLen: 1'i32 else: 0'i32
    let dX0 = int(xRow0) * WmmaStride64 + int(xCol)
    let dX1 = int(xRow0 + 64'i32) * WmmaStride64 + int(xCol)
    let b0Tile = int(warpN * 32'i32) * WmmaStride64
    let b1Tile = int(warpN * 32'i32 + 16'i32) * WmmaStride64
    let a0Tile = int(warpM * 32'i32) * WmmaStride64
    let a1Tile = int(warpM * 32'i32 + 16'i32) * WmmaStride64

    var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
    var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
    var xv0 {.noinit.}: WmmaX32Dev
    var xv1 {.noinit.}: WmmaX32Dev
    var p0 = 0'u64; var p1 = 0'u64; var p2 = 0'u64; var p3 = 0'u64
    let gr0 = rowBase + wRow0; let gr1 = gr0 + 16'i32; let gr2 = gr0 + 32'i32; let gr3 = gr0 + 48'i32
    let ok0 = gr0 < nRows; let ok1 = gr1 < nRows; let ok2 = gr2 < nRows; let ok3 = gr3 < nRows
    template ldBf64(gr: cint, kb: cint): uint64 =
      when declared(hippoLoadU64):
        hippoLoadU64Aligned(cast[ptr uint8](addr w[int64(gr) * int64(nCols) + int64(kb + wCol)]))
      else:
        let off = int64(gr) * int64(nCols) + int64(kb + wCol)
        uint64(w[off]) or (uint64(w[off + 1'i64]) shl 16'u64) or
        (uint64(w[off + 2'i64]) shl 32'u64) or (uint64(w[off + 3'i64]) shl 48'u64)
    template prefAll(kb: cint) =
      if ok0: p0 = ldBf64(gr0, kb)
      if ok1: p1 = ldBf64(gr1, kb)
      if ok2: p2 = ldBf64(gr2, kb)
      if ok3: p3 = ldBf64(gr3, kb)
      wmmaLoad32BOutDev(addr xv0, addr x16[gT0 * nCols + kb + xCol], okT0)
      wmmaLoad32BOutDev(addr xv1, addr x16[gT1 * nCols + kb + xCol], okT1)
    prefAll(0'i32)

    var kBase = 0'i32
    while kBase < nCols:
      template stBf(rp: static int, ok: bool, pk: uint64) =
        let dOff = int(wRow0 + rp.cint) * WmmaStride64 + int(wCol)
        cast[ptr uint64](addr sW[dOff])[] = if ok: wmmaPackHalf4Dev(
          cast[cfloat](uint32(pk and 0xFFFF'u64) shl 16'u32),
          cast[cfloat](uint32((pk shr 16'u64) and 0xFFFF'u64) shl 16'u32),
          cast[cfloat](uint32((pk shr 32'u64) and 0xFFFF'u64) shl 16'u32),
          cast[cfloat](uint32(pk shr 48'u64) shl 16'u32)) else: 0'u64
      stBf(0, ok0, p0); stBf(16, ok1, p1); stBf(32, ok2, p2); stBf(48, ok3, p3)
      wmmaStore32BToLdsDev(addr sX[dX0], addr xv0)
      wmmaStore32BToLdsDev(addr sX[dX1], addr xv1)
      hippoSyncthreads()

      let nextK = kBase + 64'i32
      if nextK < nCols:
        prefAll(nextK)

      template stepK(ko: static int) =
        var fA0 {.noinit.}: HippoWmmaTileFrag; var fA1 {.noinit.}: HippoWmmaTileFrag
        var fB0 {.noinit.}: HippoWmmaTileFrag; var fB1 {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fA0, addr sW[a0Tile + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fA1, addr sW[a1Tile + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fB0, addr sX[b0Tile + ko], WmmaStride64, lane16)
        wmmaLoadTile16(fB1, addr sX[b1Tile + ko], WmmaStride64, lane16)
        c00 = wmmaMmaNative(fB0, fA0, c00); c01 = wmmaMmaNative(fB1, fA0, c01)
        c10 = wmmaMmaNative(fB0, fA1, c10); c11 = wmmaMmaNative(fB1, fA1, c11)
      stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kBase = nextK

    wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
    wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
    wmmaStoreTile2x2EpilogueCoalNt(dstData, outFp16Flag, sX,
                                   rowBase, tokBase, warpM, warpN, lane16, laneHi, nRows, seqLen,
                                   c00, c01, c10, c11)

  template launchWmmaPrefill(k32, k64: untyped, dPtr, xPtr, wPtr: pointer,
                             nCols, nRows, seqLen: int, stream: HippoStream) =
    var dP = dPtr; var xP = xPtr; var wP = wPtr
    var nc = nCols.cint; var nr = nRows.cint; var sl = seqLen.cint
    let mBlocks = (nRows + WmmaBm - 1) div WmmaBm
    let nBlocks64 = (seqLen + WmmaBn64 - 1) div WmmaBn64
    if seqLen >= 64 and mBlocks * nBlocks64 >= 32:
      var out16 = 0'i32
      hippoLaunchKernel(k64, gridDim = newDim3(mBlocks.uint32, nBlocks64.uint32),
                        blockDim = newDim3(WmmaThreads.uint32), stream = stream,
                        args = hippoArgs(dP, xP, wP, nc, nr, sl, out16))
    else:
      let nBlocks32 = (seqLen + WmmaBn32 - 1) div WmmaBn32
      hippoLaunchKernel(k32, gridDim = newDim3(mBlocks.uint32, nBlocks32.uint32),
                        blockDim = newDim3(WmmaThreads.uint32), stream = stream,
                        args = hippoArgs(dP, xP, wP, nc, nr, sl))

  var gQuantCuCount = -1
  proc getCachedQuantCuCount(): int =
    ## Return cached GPU CU count for L2-swizzle tile grouping.
    if gQuantCuCount < 0:
      gQuantCuCount = max(1, hippoDeviceInfo().cuCount)
    gQuantCuCount

  template launchWmmaPrefill128(k32, k64, k64x128: untyped, dPtr, xPtr, wPtr: pointer,
                                nCols, nRows, seqLen: int, stream: HippoStream) =
    let mBlocks = (nRows + WmmaBm - 1) div WmmaBm
    let nBlocks128 = (seqLen + 127) div 128
    if seqLen >= 128 and nRows <= 6144 and mBlocks * nBlocks128 >= 64:
      var dP = dPtr; var xP = xPtr; var wP = wPtr
      var nc = nCols.cint; var nr = nRows.cint; var sl = seqLen.cint
      var out16 = 0'i32; var mb = mBlocks.cint; var nb = nBlocks128.cint; var gn = 1'i32
      hippoLaunchKernel(k64x128, gridDim = newDim3(uint32(mBlocks * nBlocks128)),
                        blockDim = newDim3(256'u32), stream = stream,
                        args = hippoArgs(dP, xP, wP, nc, nr, sl, out16, mb, nb, gn))
    else:
      launchWmmaPrefill(k32, k64, dPtr, xPtr, wPtr, nCols, nRows, seqLen, stream)

  template launchWmmaPrefill128F16X(k64, k64x128: untyped, dPtr, xPtr, wPtr: pointer,
                                    nCols, nRows, seqLen: int, stream: HippoStream,
                                    outIsFp16 = false) =
    var dP = dPtr; var xP = xPtr; var wP = wPtr
    var nc = nCols.cint; var nr = nRows.cint; var sl = seqLen.cint
    var out16 = if outIsFp16: 1'i32 else: 0'i32
    let mBlocks = (nRows + WmmaBm - 1) div WmmaBm
    let nBlocks128 = (seqLen + 127) div 128
    let cu = getCachedQuantCuCount()
    let minBlocks = if cu <= 16: 24
                    elif HippoRuntime == "CUDA" and cu >= 64 and seqLen >= 256: 32
                    else: 64
    if seqLen >= 128 and mBlocks * nBlocks128 >= minBlocks:
      var mb = mBlocks.cint; var nb = nBlocks128.cint
      var gn = if HippoRuntime == "CUDA" and cu >= 64 and mBlocks >= 32:
                 if nBlocks128 >= 4: 4'i32 elif nBlocks128 >= 2: 2'i32 else: 1'i32
               elif nCols <= 2048 and nBlocks128 >= 2 and mBlocks >= 32 and cu > 16 and cu <= 40: 2'i32
               else: 1'i32
      hippoLaunchKernel(k64x128, gridDim = newDim3(uint32(mBlocks * nBlocks128)),
                        blockDim = newDim3(256'u32), stream = stream,
                        args = hippoArgs(dP, xP, wP, nc, nr, sl, out16, mb, nb, gn))
    else:
      let nBlocks64 = (seqLen + WmmaBn64 - 1) div WmmaBn64
      hippoLaunchKernel(k64, gridDim = newDim3(mBlocks.uint32, nBlocks64.uint32),
                        blockDim = newDim3(WmmaThreads.uint32), stream = stream,
                        args = hippoArgs(dP, xP, wP, nc, nr, sl, out16))

  template defineWmmaFusedGateUp32Kernel(procName: untyped, loadWTile: untyped) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Fused WMMA 64x32 Gate+Up+SiLU: loads sX once, reuses sW across gate & up, fuses epilogue.
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn32.cint
      let wLocalRow = tid and 63'i32
      let wHalf = tid shr 6'i32
      let gRow = rowBase + wLocalRow
      let xLocalTok = tid shr 2'i32
      let xColOff = (tid and 3'i32) * 8'i32
      let gTok = tokBase + xLocalTok

      let wg = cast[ptr UncheckedArray[uint8]](gateW)
      let wu = cast[ptr UncheckedArray[uint8]](upW)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)

      var g0 = hippoWmmaZeroF32(); var g1 = hippoWmmaZeroF32()
      var u0 = hippoWmmaZeroF32(); var u1 = hippoWmmaZeroF32()

      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride
      let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride
      let a1RowBase = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride

      var kBase = 0'i32
      while kBase < nCols:
        let xDstBase = int(xLocalTok) * WmmaStride + int(xColOff)
        if gTok < seqLen:
          let xSrcBase = gTok * nCols + kBase + xColOff
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, xSrcBase, x0, x1, x2, x3)
          loadX4(x, xSrcBase + 4'i32, x4, x5, x6, x7)
          sX[xDstBase + 0] = hippoFloatToHalf(x0); sX[xDstBase + 1] = hippoFloatToHalf(x1)
          sX[xDstBase + 2] = hippoFloatToHalf(x2); sX[xDstBase + 3] = hippoFloatToHalf(x3)
          sX[xDstBase + 4] = hippoFloatToHalf(x4); sX[xDstBase + 5] = hippoFloatToHalf(x5)
          sX[xDstBase + 6] = hippoFloatToHalf(x6); sX[xDstBase + 7] = hippoFloatToHalf(x7)
        else:
          for j in 0 ..< 8: sX[xDstBase + j] = 0'u16

        if gRow < nRows:
          loadWTile(wg, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
          for j in 0 ..< 16: sW[dstBase + j] = 0'u16
        hippoSyncthreads()

        var fragB0 {.noinit.}: HippoWmmaHalf16
        var fragB1 {.noinit.}: HippoWmmaHalf16
        for i in 0 ..< 16:
          hippoWmmaSetF16(fragB0, i, sX[bRowBase + i])
          hippoWmmaSetF16(fragB1, i, sX[bRowBase + 16 + i])

        block:
          var a0 {.noinit.}: HippoWmmaHalf16; var a1 {.noinit.}: HippoWmmaHalf16
          for i in 0 ..< 16:
            hippoWmmaSetF16(a0, i, sW[a0RowBase + i])
            hippoWmmaSetF16(a1, i, sW[a1RowBase + i])
          g0 = hippoWmmaF32_16x16x16_f16(fragB0, a0, g0)
          g1 = hippoWmmaF32_16x16x16_f16(fragB0, a1, g1)
          for i in 0 ..< 16:
            hippoWmmaSetF16(a0, i, sW[a0RowBase + 16 + i])
            hippoWmmaSetF16(a1, i, sW[a1RowBase + 16 + i])
          g0 = hippoWmmaF32_16x16x16_f16(fragB1, a0, g0)
          g1 = hippoWmmaF32_16x16x16_f16(fragB1, a1, g1)
        hippoSyncthreads()

        if gRow < nRows:
          loadWTile(wu, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
          for j in 0 ..< 16: sW[dstBase + j] = 0'u16
        hippoSyncthreads()

        block:
          var a0 {.noinit.}: HippoWmmaHalf16; var a1 {.noinit.}: HippoWmmaHalf16
          for i in 0 ..< 16:
            hippoWmmaSetF16(a0, i, sW[a0RowBase + i])
            hippoWmmaSetF16(a1, i, sW[a1RowBase + i])
          u0 = hippoWmmaF32_16x16x16_f16(fragB0, a0, u0)
          u1 = hippoWmmaF32_16x16x16_f16(fragB0, a1, u1)
          for i in 0 ..< 16:
            hippoWmmaSetF16(a0, i, sW[a0RowBase + 16 + i])
            hippoWmmaSetF16(a1, i, sW[a1RowBase + 16 + i])
          u0 = hippoWmmaF32_16x16x16_f16(fragB1, a0, u0)
          u1 = hippoWmmaF32_16x16x16_f16(fragB1, a1, u1)
        hippoSyncthreads()
        kBase = kBase + WmmaBk.cint

      let r0 = rowBase + warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase = tokBase + warpN * 16'i32 + laneHi
      for i in 0 ..< 8:
        let outTok = tBase + cint(i * 2)
        if outTok < seqLen:
          let outBase = outTok * nRows
          if r0 < nRows:
            let gv = hippoWmmaGetF32(g0, i)
            dst[outBase + r0] = (gv / (1.0'f32 + hippoExpf(-gv))) * hippoWmmaGetF32(u0, i)
          if r1 < nRows:
            let gv = hippoWmmaGetF32(g1, i)
            dst[outBase + r1] = (gv / (1.0'f32 + hippoExpf(-gv))) * hippoWmmaGetF32(u1, i)

  template defineWmmaFusedGateUp64Kernel(procName: untyped, loadWTile: untyped) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Fused WMMA 64x64 Gate+Up+SiLU: loads sX once, reuses sW across gate & up, fuses epilogue.
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride, uint16]
      var sX {.hippoShared16.}: array[WmmaBn64 * WmmaStride, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn64.cint
      let wLocalRow = tid shr 1'i32
      let wHalf = tid and 1'i32
      let gRow = rowBase + wLocalRow
      let xLocalTok = tid shr 1'i32
      let xHalf = tid and 1'i32
      let gTok = tokBase + xLocalTok

      let wg = cast[ptr UncheckedArray[uint8]](gateW)
      let wu = cast[ptr UncheckedArray[uint8]](upW)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)

      var g00 = hippoWmmaZeroF32(); var g10 = hippoWmmaZeroF32()
      var g01 = hippoWmmaZeroF32(); var g11 = hippoWmmaZeroF32()
      var u00 = hippoWmmaZeroF32(); var u10 = hippoWmmaZeroF32()
      var u01 = hippoWmmaZeroF32(); var u11 = hippoWmmaZeroF32()

      let b0Base = int(warpN * 32'i32 + lane16) * WmmaStride
      let b1Base = int(warpN * 32'i32 + 16'i32 + lane16) * WmmaStride
      let a0Base = int(warpM * 32'i32 + lane16) * WmmaStride
      let a1Base = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride

      var kBase = 0'i32
      while kBase < nCols:
        let xDstBase = int(xLocalTok) * WmmaStride + int(xHalf) * 16
        if gTok < seqLen:
          let xSrcBase = gTok * nCols + kBase + xHalf * 16'i32
          wmmaUnroll4(q):
            var x0, x1, x2, x3: cfloat
            loadX4(x, xSrcBase + q * 4'i32, x0, x1, x2, x3)
            let d = xDstBase + int(q) * 4
            sX[d + 0] = hippoFloatToHalf(x0)
            sX[d + 1] = hippoFloatToHalf(x1)
            sX[d + 2] = hippoFloatToHalf(x2)
            sX[d + 3] = hippoFloatToHalf(x3)
        else:
          for j in 0 ..< 16: sX[xDstBase + j] = 0'u16

        if gRow < nRows:
          loadWTile(wg, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
          for j in 0 ..< 16: sW[dstBase + j] = 0'u16
        hippoSyncthreads()

        var b0_0 {.noinit.}: HippoWmmaHalf16; var b1_0 {.noinit.}: HippoWmmaHalf16
        var b0_1 {.noinit.}: HippoWmmaHalf16; var b1_1 {.noinit.}: HippoWmmaHalf16
        for i in 0 ..< 16:
          hippoWmmaSetF16(b0_0, i, sX[b0Base + i])
          hippoWmmaSetF16(b1_0, i, sX[b1Base + i])
          hippoWmmaSetF16(b0_1, i, sX[b0Base + 16 + i])
          hippoWmmaSetF16(b1_1, i, sX[b1Base + 16 + i])

        block:
          var a0 {.noinit.}: HippoWmmaHalf16; var a1 {.noinit.}: HippoWmmaHalf16
          for i in 0 ..< 16:
            hippoWmmaSetF16(a0, i, sW[a0Base + i])
            hippoWmmaSetF16(a1, i, sW[a1Base + i])
          g00 = hippoWmmaF32_16x16x16_f16(b0_0, a0, g00)
          g10 = hippoWmmaF32_16x16x16_f16(b0_0, a1, g10)
          g01 = hippoWmmaF32_16x16x16_f16(b1_0, a0, g01)
          g11 = hippoWmmaF32_16x16x16_f16(b1_0, a1, g11)
          for i in 0 ..< 16:
            hippoWmmaSetF16(a0, i, sW[a0Base + 16 + i])
            hippoWmmaSetF16(a1, i, sW[a1Base + 16 + i])
          g00 = hippoWmmaF32_16x16x16_f16(b0_1, a0, g00)
          g10 = hippoWmmaF32_16x16x16_f16(b0_1, a1, g10)
          g01 = hippoWmmaF32_16x16x16_f16(b1_1, a0, g01)
          g11 = hippoWmmaF32_16x16x16_f16(b1_1, a1, g11)
        hippoSyncthreads()

        if gRow < nRows:
          loadWTile(wu, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dstBase = int(wLocalRow) * WmmaStride + int(wHalf) * 16
          for j in 0 ..< 16: sW[dstBase + j] = 0'u16
        hippoSyncthreads()

        block:
          var a0 {.noinit.}: HippoWmmaHalf16; var a1 {.noinit.}: HippoWmmaHalf16
          for i in 0 ..< 16:
            hippoWmmaSetF16(a0, i, sW[a0Base + i])
            hippoWmmaSetF16(a1, i, sW[a1Base + i])
          u00 = hippoWmmaF32_16x16x16_f16(b0_0, a0, u00)
          u10 = hippoWmmaF32_16x16x16_f16(b0_0, a1, u10)
          u01 = hippoWmmaF32_16x16x16_f16(b1_0, a0, u01)
          u11 = hippoWmmaF32_16x16x16_f16(b1_0, a1, u11)
          for i in 0 ..< 16:
            hippoWmmaSetF16(a0, i, sW[a0Base + 16 + i])
            hippoWmmaSetF16(a1, i, sW[a1Base + 16 + i])
          u00 = hippoWmmaF32_16x16x16_f16(b0_1, a0, u00)
          u10 = hippoWmmaF32_16x16x16_f16(b0_1, a1, u10)
          u01 = hippoWmmaF32_16x16x16_f16(b1_1, a0, u01)
          u11 = hippoWmmaF32_16x16x16_f16(b1_1, a1, u11)
        hippoSyncthreads()
        kBase = kBase + WmmaBk.cint

      let r0 = rowBase + warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase0 = tokBase + warpN * 32'i32 + laneHi
      let tBase1 = tBase0 + 16'i32
      for i in 0 ..< 8:
        let outTok0 = tBase0 + cint(i * 2)
        if outTok0 < seqLen:
          let outBase = outTok0 * nRows
          if r0 < nRows:
            let gv = hippoWmmaGetF32(g00, i)
            dst[outBase + r0] = (gv / (1.0'f32 + hippoExpf(-gv))) * hippoWmmaGetF32(u00, i)
          if r1 < nRows:
            let gv = hippoWmmaGetF32(g10, i)
            dst[outBase + r1] = (gv / (1.0'f32 + hippoExpf(-gv))) * hippoWmmaGetF32(u10, i)
        let outTok1 = tBase1 + cint(i * 2)
        if outTok1 < seqLen:
          let outBase = outTok1 * nRows
          if r0 < nRows:
            let gv = hippoWmmaGetF32(g01, i)
            dst[outBase + r0] = (gv / (1.0'f32 + hippoExpf(-gv))) * hippoWmmaGetF32(u01, i)
          if r1 < nRows:
            let gv = hippoWmmaGetF32(g11, i)
            dst[outBase + r1] = (gv / (1.0'f32 + hippoExpf(-gv))) * hippoWmmaGetF32(u11, i)

  defineWmmaFusedGateUp32Kernel(fusedGateUpQ4KWmma32Kernel, wmmaLoadTileQ4K)
  defineWmmaFusedGateUp64Kernel(fusedGateUpQ4KWmma64Kernel, wmmaLoadTileQ4K)
  defineWmmaFusedGateUp32Kernel(fusedGateUpQ5KWmma32Kernel, wmmaLoadTileQ5K)
  defineWmmaFusedGateUp64Kernel(fusedGateUpQ5KWmma64Kernel, wmmaLoadTileQ5K)
  defineWmmaFusedGateUp32Kernel(fusedGateUpIQ4XSWmma32Kernel, wmmaLoadTileIQ4XS)
  defineWmmaFusedGateUp64Kernel(fusedGateUpIQ4XSWmma64Kernel, wmmaLoadTileIQ4XS)
  defineWmmaFusedGateUp32Kernel(fusedGateUpQ6KWmma32Kernel, wmmaLoadTileQ6K)
  defineWmmaFusedGateUp64Kernel(fusedGateUpQ6KWmma64Kernel, wmmaLoadTileQ6K)
  defineWmmaFusedGateUp32Kernel(fusedGateUpQ8_0Wmma32Kernel, wmmaLoadTileQ8_0)
  defineWmmaFusedGateUp64Kernel(fusedGateUpQ8_0Wmma64Kernel, wmmaLoadTileQ8_0)
  defineWmmaFusedGateUp32Kernel(fusedGateUpBF16Wmma32Kernel, wmmaLoadTileBF16)
  defineWmmaFusedGateUp64Kernel(fusedGateUpBF16Wmma64Kernel, wmmaLoadTileBF16)

  # Opt #72B / #85 / #87: 256T 64x64 Bk=64 Parallel-sWg/sWu Fused Gate+Up+SiLU (ds_load_b128 + optional FP16 x/out).
  template defineWmmaFusedGateUp64Bk64Kernel(procName: untyped, loadWTile64: untyped,
                                             xIsFp16: static bool = false) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen, outIsFp16: cint) {.hippoGlobal.} =
      ## 256T 64x64 Bk=64 Parallel-sWg/sWu Coal2 Fused Gate+Up+SiLU (CUDA LDSM/native MMA, optional FP16 x/out).
      var sWg {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sWu {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn64 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn64.cint
      let wSubTid = tid and 127'i32
      let wIsUp = tid shr 7'i32
      let wLocalRow = wSubTid shr 1'i32
      let wHalf = wSubTid and 1'i32
      let gRow = rowBase + wLocalRow
      let xLocalTok = tid shr 2'i32
      let xColOff = (tid and 3'i32) * 16'i32
      let gTok = tokBase + xLocalTok

      let wg = cast[ptr UncheckedArray[uint8]](gateW)
      let wu = cast[ptr UncheckedArray[uint8]](upW)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let dst16 = cast[ptr UncheckedArray[uint16]](dstData)

      let b0TileBase = int(warpN * 32'i32) * WmmaStride64
      let b1TileBase = int(warpN * 32'i32 + 16'i32) * WmmaStride64
      let aTileBase = int(warpM * 16'i32) * WmmaStride64

      var cg0 = hippoWmmaZeroF32(); var cg1 = hippoWmmaZeroF32()
      var cu0 = hippoWmmaZeroF32(); var cu1 = hippoWmmaZeroF32()

      var kBase = 0'i32
      while kBase < nCols:
        if gRow < nRows:
          if wIsUp == 0'i32:
            block: loadWTile64(wg, sWg, gRow, wLocalRow, wHalf, nCols, kBase)
          else:
            block: loadWTile64(wu, sWu, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
          if wIsUp == 0'i32:
            for j in 0 ..< 16: sWg[dLo + j] = 0'u16; sWg[dLo + 32 + j] = 0'u16
          else:
            for j in 0 ..< 16: sWu[dLo + j] = 0'u16; sWu[dLo + 32 + j] = 0'u16

        let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
        when xIsFp16:
          wmmaCopy32BToLdsDev(addr sX[xDstBase], addr x16[gTok * nCols + kBase + xColOff],
                              if gTok < seqLen: 1'i32 else: 0'i32)
        else:
          if gTok < seqLen:
            let xSrc = gTok * nCols + kBase + xColOff
            wmmaUnroll4(q):
              var x0, x1, x2, x3: cfloat
              loadX4(x, xSrc + q * 4'i32, x0, x1, x2, x3)
              wmmaStoreHalf4U64(sX, xDstBase + int(q) * 4, x0, x1, x2, x3)
          else:
            for q in 0 ..< 4: cast[ptr uint64](addr sX[xDstBase + q * 4])[] = 0'u64
        hippoSyncthreads()

        template stepK(kOff: static int) =
          var fB0 {.noinit.}: HippoWmmaTileFrag
          var fB1 {.noinit.}: HippoWmmaTileFrag
          var fA {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fB0, addr sX[b0TileBase + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fB1, addr sX[b1TileBase + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fA, addr sWg[aTileBase + kOff], WmmaStride64, lane16)
          cg0 = wmmaMmaNative(fB0, fA, cg0)
          cg1 = wmmaMmaNative(fB1, fA, cg1)
          wmmaLoadTile16(fA, addr sWu[aTileBase + kOff], WmmaStride64, lane16)
          cu0 = wmmaMmaNative(fB0, fA, cu0)
          cu1 = wmmaMmaNative(fB1, fA, cu1)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        kBase = kBase + WmmaBk64.cint

      wmmaFinalizeAcc(cg0); wmmaFinalizeAcc(cg1)
      wmmaFinalizeAcc(cu0); wmmaFinalizeAcc(cu1)

      let r = rowBase + warpM * 16'i32 + lane16
      if r < nRows:
        let tBase0 = tokBase + warpN * 32'i32 + laneHi
        let tBase1 = tBase0 + 16'i32
        for i in 0 ..< 8:
          let outTok0 = tBase0 + cint(i * 2)
          if outTok0 < seqLen:
            let gv = hippoWmmaGetF32(cg0, i)
            let v0 = wmmaFastSiluDev(gv) * hippoWmmaGetF32(cu0, i)
            if outIsFp16 != 0'i32: dst16[outTok0 * nRows + r] = hippoFloatToHalf(v0)
            else: dst[outTok0 * nRows + r] = v0
          let outTok1 = tBase1 + cint(i * 2)
          if outTok1 < seqLen:
            let gv = hippoWmmaGetF32(cg1, i)
            let v1 = wmmaFastSiluDev(gv) * hippoWmmaGetF32(cu1, i)
            if outIsFp16 != 0'i32: dst16[outTok1 * nRows + r] = hippoFloatToHalf(v1)
            else: dst[outTok1 * nRows + r] = v1

  proc fusedGateUpQ4KWmma64Bk64F16XKernel(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                                          nCols, nRows, seqLen, outIsFp16: cint) {.hippoGlobal.} =
    ## Opt #93: Zero-spill 256T 64x64 Bk=64 Hoist-256 + PackHalf4 + PipeK Fused Gate+Up+SiLU Q4_K (FP16 x).
    var sWg {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
    var sWu {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[WmmaBn64 * WmmaStride64, uint16]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32

    let rowBase = cint(blockIdx.x) * WmmaBm.cint
    let tokBase = cint(blockIdx.y) * WmmaBn64.cint
    let wSubTid = tid and 127'i32
    let wIsUp = tid shr 7'i32
    let wLr = wSubTid shr 1'i32
    let wHalf = wSubTid and 1'i32
    let gRow = rowBase + wLr
    let xLocalTok = tid shr 2'i32
    let xColOff = (tid and 3'i32) * 16'i32
    let gTok = tokBase + xLocalTok
    let okT = if gTok < seqLen: 1'i32 else: 0'i32
    let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)

    let wMat = if wIsUp == 0'i32: cast[ptr UncheckedArray[uint8]](gateW)
               else: cast[ptr UncheckedArray[uint8]](upW)
    let x16 = cast[ptr UncheckedArray[uint16]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let dst16 = cast[ptr UncheckedArray[uint16]](dstData)

    let b0RowBase = int(warpN * 32'i32 + lane16) * WmmaStride64
    let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64

    var cg0 = hippoWmmaZeroF32(); var cg1 = hippoWmmaZeroF32()
    var cu0 = hippoWmmaZeroF32(); var cu1 = hippoWmmaZeroF32()

    let nBlocks = nCols div 256'i32
    let rowBaseBytes = int64(gRow) * int64(nBlocks) * 144'i64
    let rowOk = gRow < nRows
    let oLo = int(wLr) * WmmaStride64 + int(wHalf) * 16

    var xv {.noinit.}: WmmaX32Dev
    wmmaLoad32BOutDev(addr xv, addr x16[gTok * nCols + xColOff], okT)

    var ha = 0'u64; var hb = 0'u64; var q64a = 0'u64; var q64b = 0'u64
    when declared(hippoLoadU64):
      if rowOk:
        ha = hippoLoadU64Aligned(addr wMat[rowBaseBytes])
        hb = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 8'i64])
        let qb0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
        q64a = hippoLoadU64Aligned(addr wMat[qb0])
        q64b = hippoLoadU64Aligned(addr wMat[qb0 + 8'i64])

    var kBase = 0'i32
    while kBase < nCols:
      let blk = kBase shr 8'i32
      let bs = rowBaseBytes + int64(blk) * 144'i64
      var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
      when declared(hippoLoadU64):
        h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
        h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
      else:
        if rowOk:
          h0 = hippoLoadU32(addr wMat[bs]); h1 = hippoLoadU32(addr wMat[bs + 4'i64])
          h2 = hippoLoadU32(addr wMat[bs + 8'i64]); h3 = hippoLoadU32(addr wMat[bs + 12'i64])
      let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

      var sp = 0'i32
      while sp < 4'i32:
        let kCol = kBase + sp * 64'i32
        if rowOk:
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
          let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
          let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
          let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
          let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
          template u4(q4w: uint32, qOff: static int) =
            var pLo, pHi: uint64
            wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2, addr pLo, addr pHi)
            if wIsUp == 0'i32:
              cast[ptr uint64](addr sWg[oLo + qOff])[] = pLo
              cast[ptr uint64](addr sWg[oLo + 32 + qOff])[] = pHi
            else:
              cast[ptr uint64](addr sWu[oLo + qOff])[] = pLo
              cast[ptr uint64](addr sWu[oLo + 32 + qOff])[] = pHi
          when declared(hippoLoadU64):
            u4(uint32(q64a and 0xFFFFFFFF'u64), 0); u4(uint32(q64a shr 32'u64), 4)
            u4(uint32(q64b and 0xFFFFFFFF'u64), 8); u4(uint32(q64b shr 32'u64), 12)
          else:
            let qb = bs + 16'i64 + int64(sp * 32'i32 + wHalf * 16'i32)
            u4(hippoLoadU32(addr wMat[qb]), 0); u4(hippoLoadU32(addr wMat[qb + 4'i64]), 4)
            u4(hippoLoadU32(addr wMat[qb + 8'i64]), 8); u4(hippoLoadU32(addr wMat[qb + 12'i64]), 12)
        else:
          if wIsUp == 0'i32:
            for q in 0 ..< 4:
              cast[ptr uint64](addr sWg[oLo + q * 4])[] = 0'u64
              cast[ptr uint64](addr sWg[oLo + 32 + q * 4])[] = 0'u64
          else:
            for q in 0 ..< 4:
              cast[ptr uint64](addr sWu[oLo + q * 4])[] = 0'u64
              cast[ptr uint64](addr sWu[oLo + 32 + q * 4])[] = 0'u64

        wmmaStore32BToLdsDev(addr sX[xDstBase], addr xv)
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < nCols:
          wmmaLoad32BOutDev(addr xv, addr x16[gTok * nCols + nxtCol + xColOff], okT)
          when declared(hippoLoadU64):
            if rowOk:
              if sp < 3'i32:
                let nQb = bs + 16'i64 + int64((sp + 1'i32) * 32'i32 + wHalf * 16'i32)
                q64a = hippoLoadU64Aligned(addr wMat[nQb])
                q64b = hippoLoadU64Aligned(addr wMat[nQb + 8'i64])
              else:
                let nBs = bs + 144'i64
                ha = hippoLoadU64Aligned(addr wMat[nBs])
                hb = hippoLoadU64Aligned(addr wMat[nBs + 8'i64])
                let nQb = nBs + 16'i64 + int64(wHalf * 16'i32)
                q64a = hippoLoadU64Aligned(addr wMat[nQb])
                q64b = hippoLoadU64Aligned(addr wMat[nQb + 8'i64])

        let b0Tile = int(warpN * 32'i32) * WmmaStride64
        let aTile = int(warpM * 16'i32) * WmmaStride64
        template stepK(kOff: static int) =
          var fB {.noinit.}: HippoWmmaTileFrag
          var fAg {.noinit.}: HippoWmmaTileFrag
          var fAu {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fB, addr sX[b0Tile + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fAg, addr sWg[aTile + kOff], WmmaStride64, lane16)
          cg0 = wmmaMmaNative(fB, fAg, cg0)
          wmmaLoadTile16(fAu, addr sWu[aTile + kOff], WmmaStride64, lane16)
          cu0 = wmmaMmaNative(fB, fAu, cu0)
          wmmaLoadTile16(fB, addr sX[b0Tile + 16 * WmmaStride64 + kOff], WmmaStride64, lane16)
          cg1 = wmmaMmaNative(fB, fAg, cg1)
          cu1 = wmmaMmaNative(fB, fAu, cu1)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        sp = sp + 1'i32
      kBase = kBase + 256'i32

    wmmaFinalizeAcc(cg0); wmmaFinalizeAcc(cg1)
    wmmaFinalizeAcc(cu0); wmmaFinalizeAcc(cu1)
    let r = rowBase + warpM * 16'i32 + lane16
    if r < nRows:
      let tBase0 = tokBase + warpN * 32'i32 + laneHi
      let tBase1 = tBase0 + 16'i32
      for i in 0 ..< 8:
        let outTok0 = tBase0 + cint(i * 2)
        if outTok0 < seqLen:
          let gv = hippoWmmaGetF32(cg0, i)
          let v0 = wmmaFastSiluDev(gv) * hippoWmmaGetF32(cu0, i)
          if outIsFp16 != 0'i32: dst16[outTok0 * nRows + r] = hippoFloatToHalf(v0)
          else: dst[outTok0 * nRows + r] = v0
        let outTok1 = tBase1 + cint(i * 2)
        if outTok1 < seqLen:
          let gv = hippoWmmaGetF32(cg1, i)
          let v1 = wmmaFastSiluDev(gv) * hippoWmmaGetF32(cu1, i)
          if outIsFp16 != 0'i32: dst16[outTok1 * nRows + r] = hippoFloatToHalf(v1)
          else: dst[outTok1 * nRows + r] = v1

  {.push stackTrace: off, checks: off.}
  template defineWmmaFusedGateUpQ8_0Bk64F16XFastKernel(procName: untyped, tileBn: static int) =
    proc procName(dstData, xData: ptr cfloat, gateW, upW: ptr uint8,
                  nCols, nRows, seqLen, outIsFp16: cint) {.hippoGlobalLb256x3.} =
      ## Opt #193/#203: 256T 3-block/SM 64x{32,64} Q8_0 F16-X Fused Gate+Up+SiLU with 4B-aligned PipeW, SWAR-FP16 unpack, Swz64 ldmatrix, and 0-shuffle coalesced CUDA epilogue.
      const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
      var sWg {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
      var sWu {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * Stride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      when HippoRuntime != "CUDA":
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * tileBn.cint
      let wSubTid = tid and 127'i32
      let wIsUp = tid shr 7'i32
      let wLr = wSubTid shr 1'i32
      let wHalf = wSubTid and 1'i32
      let gRow = rowBase + wLr
      let okRow = gRow < nRows
      when tileBn == WmmaBn64:
        let xLr = tid shr 2'i32
        let xQ = (tid and 3'i32) * 16'i32
      else:
        let xLr = tid shr 3'i32
        let xQ = (tid and 7'i32) * 8'i32
      let gTok = tokBase + xLr
      let okT = if gTok < seqLen: 1'i32 else: 0'i32

      let swzW = when HippoRuntime == "CUDA": (wLr and 7'i32) shl 3'i32 else: 0'i32
      let swzX = when HippoRuntime == "CUDA": (xLr and 7'i32) shl 3'i32 else: 0'i32
      let oLoA = wLr * Stride64.cint + ((wHalf * 16'i32) xor swzW)
      let dBaseXa = xLr * Stride64.cint + (xQ xor swzX)

      let wMat = if wIsUp == 0'i32: cast[ptr UncheckedArray[uint8]](gateW)
                 else: cast[ptr UncheckedArray[uint8]](upW)
      let x16 = cast[ptr UncheckedArray[uint16]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      let dst16 = cast[ptr UncheckedArray[uint16]](dstData)

      var cg0 = hippoWmmaZeroF32(); var cu0 = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        var cg1 = hippoWmmaZeroF32(); var cu1 = hippoWmmaZeroF32()

      let aRowOff = int(warpM * 16'i32)
      let bRowOff = int(warpN * (when tileBn == WmmaBn64: 32'i32 else: 16'i32))
      when HippoRuntime != "CUDA":
        let aTileBase = aRowOff * Stride64
        let b0TileBase = bRowOff * Stride64

      var xRowBase = int64(gTok) * int64(nCols) + int64(xQ)
      var bsCur = int64(gRow) * int64(nCols shr 6'i32) * 68'i64

      when HippoRuntime == "CUDA":
        let pairBase = lane and (not 1'i32)
        var pA0 = 0'u32; var pA1 = 0'u32; var pA2 = 0'u32; var pA3 = 0'u32; var pA4 = 0'u32
        var pQ1a = 0'u32; var pQ1b = 0'u32; var pQ1c = 0'u32; var pQ1d = 0'u32
        template prefetchQ8Half(bs: int64) =
          if okRow:
            let p0 = bs + int64(wHalf * 16'i32)
            pA0 = hippoLoadU32Aligned(addr wMat[p0])
            pA1 = hippoLoadU32Aligned(addr wMat[p0 + 4'i64])
            pA2 = hippoLoadU32Aligned(addr wMat[p0 + 8'i64])
            pA3 = hippoLoadU32Aligned(addr wMat[p0 + 12'i64])
            if wHalf == 1'i32:
              pA4 = hippoLoadU32Aligned(addr wMat[bs + 32'i64])
            let p1 = bs + 36'i64 + int64(wHalf * 16'i32)
            pQ1a = hippoLoadU32Aligned(addr wMat[p1])
            pQ1b = hippoLoadU32Aligned(addr wMat[p1 + 4'i64])
            pQ1c = hippoLoadU32Aligned(addr wMat[p1 + 8'i64])
            pQ1d = hippoLoadU32Aligned(addr wMat[p1 + 12'i64])
      else:
        var pD01 = 0'u32
        var pQ0a = 0'u32; var pQ0b = 0'u32; var pQ0c = 0'u32; var pQ0d = 0'u32
        var pQ1a = 0'u32; var pQ1b = 0'u32; var pQ1c = 0'u32; var pQ1d = 0'u32
        template prefetchQ8Half(bs: int64) =
          if okRow:
            let d0 = uint32(cast[ptr uint16](addr wMat[bs])[])
            let d1 = uint32(cast[ptr uint16](addr wMat[bs + 34'i64])[])
            pD01 = d0 or (d1 shl 16'u32)
            let p0 = bs + int64(wHalf * 16'i32)
            let a0 = hippoLoadU32Aligned(addr wMat[p0])
            let a1 = hippoLoadU32Aligned(addr wMat[p0 + 4'i64])
            let a2 = hippoLoadU32Aligned(addr wMat[p0 + 8'i64])
            let a3 = hippoLoadU32Aligned(addr wMat[p0 + 12'i64])
            let a4 = hippoLoadU32Aligned(addr wMat[p0 + 16'i64])
            pQ0a = (a0 shr 16'u32) or (a1 shl 16'u32)
            pQ0b = (a1 shr 16'u32) or (a2 shl 16'u32)
            pQ0c = (a2 shr 16'u32) or (a3 shl 16'u32)
            pQ0d = (a3 shr 16'u32) or (a4 shl 16'u32)
            let p1 = bs + 36'i64 + int64(wHalf * 16'i32)
            pQ1a = hippoLoadU32Aligned(addr wMat[p1])
            pQ1b = hippoLoadU32Aligned(addr wMat[p1 + 4'i64])
            pQ1c = hippoLoadU32Aligned(addr wMat[p1 + 8'i64])
            pQ1d = hippoLoadU32Aligned(addr wMat[p1 + 12'i64])
      prefetchQ8Half(bsCur)

      var kCol = 0'i32
      while kCol < nCols:
        var xv {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv, addr x16[xRowBase], okT)
        let oLoB = when HippoRuntime == "CUDA": oLoA xor 8'i32 else: oLoA + 8'i32
        let oHiA = when HippoRuntime == "CUDA": oLoA xor 32'i32 else: oLoA + 32'i32
        let oHiB = when HippoRuntime == "CUDA": oLoA xor 40'i32 else: oLoA + 40'i32
        when HippoRuntime == "CUDA":
          let d0Sh = cast[uint32](hippoShfl(cast[cint](pA0), pairBase)) and 0xFFFF'u32
          let aNxtSh = cast[uint32](hippoShfl(cast[cint](pA0), pairBase + 1))
          let d1Sh = cast[uint32](hippoShfl(cast[cint](pA4), pairBase + 1)) shr 16'u32
        if okRow:
          when HippoRuntime == "CUDA":
            let d0H2 = d0Sh or (d0Sh shl 16'u32)
            let a4Eff = if wHalf == 0'i32: aNxtSh else: pA4
            let q0a = (pA0 shr 16'u32) or (pA1 shl 16'u32)
            let q0b = (pA1 shr 16'u32) or (pA2 shl 16'u32)
            let q0c = (pA2 shr 16'u32) or (pA3 shl 16'u32)
            let q0d = (pA3 shr 16'u32) or (a4Eff shl 16'u32)
          else:
            let d0 = pD01 and 0xFFFF'u32
            let d0H2 = d0 or (d0 shl 16'u32)
            let q0a = pQ0a; let q0b = pQ0b; let q0c = pQ0c; let q0d = pQ0d
          if wIsUp == 0'i32:
            cast[ptr uint64](addr sWg[oLoA])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
            cast[ptr uint64](addr sWg[oLoA + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
            cast[ptr uint64](addr sWg[oLoB])[] = wmmaUnpackQ8Half4U64Dev(q0c, d0H2)
            cast[ptr uint64](addr sWg[oLoB + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0d, d0H2)
          else:
            cast[ptr uint64](addr sWu[oLoA])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
            cast[ptr uint64](addr sWu[oLoA + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
            cast[ptr uint64](addr sWu[oLoB])[] = wmmaUnpackQ8Half4U64Dev(q0c, d0H2)
            cast[ptr uint64](addr sWu[oLoB + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0d, d0H2)
          wmmaStore16BToLdsDev(addr sX[dBaseXa], addr xv)
          when tileBn == WmmaBn64:
            wmmaLoad16BOutDev(addr xv, addr x16[xRowBase + 8'i64], okT)
          when HippoRuntime == "CUDA":
            let d1H2 = d1Sh or (d1Sh shl 16'u32)
          else:
            let d1 = pD01 shr 16'u32
            let d1H2 = d1 or (d1 shl 16'u32)
          if wIsUp == 0'i32:
            cast[ptr uint64](addr sWg[oHiA])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
            cast[ptr uint64](addr sWg[oHiA + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)
            cast[ptr uint64](addr sWg[oHiB])[] = wmmaUnpackQ8Half4U64Dev(pQ1c, d1H2)
            cast[ptr uint64](addr sWg[oHiB + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1d, d1H2)
          else:
            cast[ptr uint64](addr sWu[oHiA])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
            cast[ptr uint64](addr sWu[oHiA + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)
            cast[ptr uint64](addr sWu[oHiB])[] = wmmaUnpackQ8Half4U64Dev(pQ1c, d1H2)
            cast[ptr uint64](addr sWu[oHiB + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1d, d1H2)
          when tileBn == WmmaBn64:
            when HippoRuntime == "CUDA":
              wmmaStore16BToLdsDev(addr sX[dBaseXa xor 8'i32], addr xv)
            else:
              wmmaStore16BToLdsDev(addr sX[dBaseXa + 8'i32], addr xv)
        else:
          if wIsUp == 0'i32:
            cast[ptr uint64](addr sWg[oLoA])[] = 0'u64; cast[ptr uint64](addr sWg[oLoA + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sWg[oLoB])[] = 0'u64; cast[ptr uint64](addr sWg[oLoB + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sWg[oHiA])[] = 0'u64; cast[ptr uint64](addr sWg[oHiA + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sWg[oHiB])[] = 0'u64; cast[ptr uint64](addr sWg[oHiB + 4'i32])[] = 0'u64
          else:
            cast[ptr uint64](addr sWu[oLoA])[] = 0'u64; cast[ptr uint64](addr sWu[oLoA + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sWu[oLoB])[] = 0'u64; cast[ptr uint64](addr sWu[oLoB + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sWu[oHiA])[] = 0'u64; cast[ptr uint64](addr sWu[oHiA + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sWu[oHiB])[] = 0'u64; cast[ptr uint64](addr sWu[oHiB + 4'i32])[] = 0'u64
          wmmaStore16BToLdsDev(addr sX[dBaseXa], addr xv)
          when tileBn == WmmaBn64:
            wmmaLoad16BOutDev(addr xv, addr x16[xRowBase + 8'i64], okT)
            when HippoRuntime == "CUDA":
              wmmaStore16BToLdsDev(addr sX[dBaseXa xor 8'i32], addr xv)
            else:
              wmmaStore16BToLdsDev(addr sX[dBaseXa + 8'i32], addr xv)
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < nCols:
          xRowBase = xRowBase + 64'i64
          bsCur = bsCur + 68'i64
          prefetchQ8Half(bsCur)

        template stepK(kOff: static int) =
          var fB0 {.noinit.}: HippoWmmaTileFrag
          var fAg {.noinit.}: HippoWmmaTileFrag
          var fAu {.noinit.}: HippoWmmaTileFrag
          when HippoRuntime == "CUDA":
            wmmaLoadTile16Swz64(fB0, addr sX[0], bRowOff, kOff)
            wmmaLoadTile16Swz64(fAg, addr sWg[0], aRowOff, kOff)
            wmmaLoadTile16Swz64(fAu, addr sWu[0], aRowOff, kOff)
          else:
            wmmaLoadTile16(fB0, addr sX[b0TileBase + kOff], Stride64, lane16)
            wmmaLoadTile16(fAg, addr sWg[aTileBase + kOff], Stride64, lane16)
            wmmaLoadTile16(fAu, addr sWu[aTileBase + kOff], Stride64, lane16)
          cg0 = wmmaMmaNative(fB0, fAg, cg0)
          cu0 = wmmaMmaNative(fB0, fAu, cu0)
          when tileBn == WmmaBn64:
            var fB1 {.noinit.}: HippoWmmaTileFrag
            when HippoRuntime == "CUDA":
              wmmaLoadTile16Swz64(fB1, addr sX[0], bRowOff + 16, kOff)
            else:
              wmmaLoadTile16(fB1, addr sX[b0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
            cg1 = wmmaMmaNative(fB1, fAg, cg1)
            cu1 = wmmaMmaNative(fB1, fAu, cu1)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        kCol = nxtCol

      when HippoRuntime == "CUDA":
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        if outIsFp16 != 0'i32 and (nRows and 7'i32) == 0'i32 and rowBase + 64'i32 <= nRows:
          template stEpF16(cgV, cuV: untyped, ltBase, lrBase: cint) =
            block:
              let lt0 = ltBase + cg
              let lt1 = lt0 + 8'i32
              let rLo = lrBase + ct2
              let rHi = rLo + 8'i32
              cast[ptr uint32](addr sWg[int(lt0) * 64 + int(rLo)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(hippoWmmaGetF32(cgV, 0)) * hippoWmmaGetF32(cuV, 0),
                                 wmmaFastSiluDev(hippoWmmaGetF32(cgV, 1)) * hippoWmmaGetF32(cuV, 1))
              cast[ptr uint32](addr sWg[int(lt1) * 64 + int(rLo)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(hippoWmmaGetF32(cgV, 2)) * hippoWmmaGetF32(cuV, 2),
                                 wmmaFastSiluDev(hippoWmmaGetF32(cgV, 3)) * hippoWmmaGetF32(cuV, 3))
              cast[ptr uint32](addr sWg[int(lt0) * 64 + int(rHi)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(hippoWmmaGetF32(cgV, 4)) * hippoWmmaGetF32(cuV, 4),
                                 wmmaFastSiluDev(hippoWmmaGetF32(cgV, 5)) * hippoWmmaGetF32(cuV, 5))
              cast[ptr uint32](addr sWg[int(lt1) * 64 + int(rHi)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(hippoWmmaGetF32(cgV, 6)) * hippoWmmaGetF32(cuV, 6),
                                 wmmaFastSiluDev(hippoWmmaGetF32(cgV, 7)) * hippoWmmaGetF32(cuV, 7))
          stEpF16(cg0, cu0, cint(bRowOff), cint(aRowOff))
          when tileBn == WmmaBn64:
            stEpF16(cg1, cu1, cint(bRowOff) + 16'i32, cint(aRowOff))
          hippoSyncthreads()
          let cOff = (tid and 7'i32) * 8'i32
          let tOff = tid shr 3'i32
          let gTok0 = tokBase + tOff
          if gTok0 < seqLen:
            let sOff = int(tOff) * 64 + int(cOff)
            wmmaStore16BNtDev(addr dst16[int64(gTok0) * int64(nRows) + int64(rowBase + cOff)],
                              cast[ptr uint64](addr sWg[sOff])[],
                              cast[ptr uint64](addr sWg[sOff + 4])[])
          when tileBn == WmmaBn64:
            let lt1 = tOff + 32'i32
            let gTok1 = tokBase + lt1
            if gTok1 < seqLen:
              let sOff = int(lt1) * 64 + int(cOff)
              wmmaStore16BNtDev(addr dst16[int64(gTok1) * int64(nRows) + int64(rowBase + cOff)],
                                cast[ptr uint64](addr sWg[sOff])[],
                                cast[ptr uint64](addr sWg[sOff + 4])[])
        else:
          let evenRows = (nRows and 1'i32) == 0'i32
          template stPair(t, r: cint, g0, u0, g1, u1: cfloat) =
            if t < seqLen:
              let v0 = wmmaFastSiluDev(g0) * u0
              let v1 = wmmaFastSiluDev(g1) * u1
              let ob = int64(t) * int64(nRows)
              if outIsFp16 != 0'i32:
                if evenRows and r + 1'i32 < nRows:
                  cast[ptr uint32](addr dst16[ob + int64(r)])[] = wmmaPackHalf2Dev(v0, v1)
                else:
                  if r < nRows: dst16[ob + int64(r)] = hippoFloatToHalf(v0)
                  if r + 1'i32 < nRows: dst16[ob + int64(r + 1'i32)] = hippoFloatToHalf(v1)
              else:
                if evenRows and r + 1'i32 < nRows:
                  let p = uint64(cast[uint32](v0)) or (uint64(cast[uint32](v1)) shl 32'u64)
                  cast[ptr uint64](addr dst[ob + int64(r)])[] = p
                else:
                  if r < nRows: dst[ob + int64(r)] = v0
                  if r + 1'i32 < nRows: dst[ob + int64(r + 1'i32)] = v1
          template stTile(cgV, cuV: untyped, tBase, rBase: cint) =
            block:
              let t0 = tBase + cg
              let t1 = t0 + 8'i32
              let rLo = rBase + ct2
              let rHi = rLo + 8'i32
              stPair(t0, rLo, hippoWmmaGetF32(cgV, 0), hippoWmmaGetF32(cuV, 0), hippoWmmaGetF32(cgV, 1), hippoWmmaGetF32(cuV, 1))
              stPair(t1, rLo, hippoWmmaGetF32(cgV, 2), hippoWmmaGetF32(cuV, 2), hippoWmmaGetF32(cgV, 3), hippoWmmaGetF32(cuV, 3))
              stPair(t0, rHi, hippoWmmaGetF32(cgV, 4), hippoWmmaGetF32(cuV, 4), hippoWmmaGetF32(cgV, 5), hippoWmmaGetF32(cuV, 5))
              stPair(t1, rHi, hippoWmmaGetF32(cgV, 6), hippoWmmaGetF32(cuV, 6), hippoWmmaGetF32(cgV, 7), hippoWmmaGetF32(cuV, 7))
          stTile(cg0, cu0, tokBase + cint(bRowOff), rowBase + cint(aRowOff))
          when tileBn == WmmaBn64:
            stTile(cg1, cu1, tokBase + cint(bRowOff) + 16'i32, rowBase + cint(aRowOff))
      else:
        wmmaFinalizeAcc(cg0); wmmaFinalizeAcc(cu0)
        when tileBn == WmmaBn64:
          wmmaFinalizeAcc(cg1); wmmaFinalizeAcc(cu1)
        let r = rowBase + warpM * 16'i32 + lane16
        if r < nRows:
          let tBase0 = tokBase + cint(bRowOff) + laneHi
          when tileBn == WmmaBn64:
            let tBase1 = tBase0 + 16'i32
          for i in 0 ..< 8:
            let outTok0 = tBase0 + cint(i * 2)
            if outTok0 < seqLen:
              let v0 = wmmaFastSiluDev(hippoWmmaGetF32(cg0, i)) * hippoWmmaGetF32(cu0, i)
              if outIsFp16 != 0'i32: dst16[outTok0 * nRows + r] = hippoFloatToHalf(v0)
              else: dst[outTok0 * nRows + r] = v0
            when tileBn == WmmaBn64:
              let outTok1 = tBase1 + cint(i * 2)
              if outTok1 < seqLen:
                let v1 = wmmaFastSiluDev(hippoWmmaGetF32(cg1, i)) * hippoWmmaGetF32(cu1, i)
                if outIsFp16 != 0'i32: dst16[outTok1 * nRows + r] = hippoFloatToHalf(v1)
                else: dst[outTok1 * nRows + r] = v1

  defineWmmaFusedGateUp64Bk64Kernel(fusedGateUpQ4KWmma64Bk64Kernel, wmmaLoadTile64Q4K)
  defineWmmaFusedGateUp64Bk64Kernel(fusedGateUpQ5KWmma64Bk64Kernel, wmmaLoadTile64Q5K)
  defineWmmaFusedGateUp64Bk64Kernel(fusedGateUpQ6KWmma64Bk64Kernel, wmmaLoadTile64Q6K)
  defineWmmaFusedGateUp64Bk64Kernel(fusedGateUpQ8_0Wmma64Bk64Kernel, wmmaLoadTile64Q8_0)
  defineWmmaFusedGateUp64Bk64Kernel(fusedGateUpQ5KWmma64Bk64F16XKernel, wmmaLoadTile64Q5K, true)
  defineWmmaFusedGateUp64Bk64Kernel(fusedGateUpQ6KWmma64Bk64F16XKernel, wmmaLoadTile64Q6K, true)
  defineWmmaFusedGateUpQ8_0Bk64F16XFastKernel(fusedGateUpQ8_0Wmma64Bk64F16XKernel, WmmaBn64)
  defineWmmaFusedGateUpQ8_0Bk64F16XFastKernel(fusedGateUpQ8_0Wmma64x32Bk64F16XKernel, WmmaBn32)
  {.pop.}
  defineWmmaFusedGateUp64Bk64Kernel(fusedGateUpIQ4XSWmma64Bk64Kernel, wmmaLoadTile64IQ4XS)
  defineWmmaFusedGateUp64Bk64Kernel(fusedGateUpIQ4XSWmma64Bk64F16XKernel, wmmaLoadTile64IQ4XS, true)

  template launchWmmaFusedGateUp(k32, k64: untyped, dPtr, xPtr, gPtr, uPtr: pointer,
                                 nCols, nRows, seqLen: int, stream: HippoStream,
                                 blk64: static uint32 = WmmaThreads.uint32) =
    var dP = dPtr; var xP = xPtr; var gP = gPtr; var uP = uPtr
    var nc = nCols.cint; var nr = nRows.cint; var sl = seqLen.cint
    let mBlocks = (nRows + WmmaBm - 1) div WmmaBm
    let nBlocks64 = (seqLen + WmmaBn64 - 1) div WmmaBn64
    if seqLen >= 64 and mBlocks * nBlocks64 >= 32:
      when blk64 == 256'u32:
        var f16Out = 0'i32
        hippoLaunchKernel(k64, gridDim = newDim3(mBlocks.uint32, nBlocks64.uint32),
                          blockDim = newDim3(blk64), stream = stream,
                          args = hippoArgs(dP, xP, gP, uP, nc, nr, sl, f16Out))
      else:
        hippoLaunchKernel(k64, gridDim = newDim3(mBlocks.uint32, nBlocks64.uint32),
                          blockDim = newDim3(blk64), stream = stream,
                          args = hippoArgs(dP, xP, gP, uP, nc, nr, sl))
    else:
      let nBlocks32 = (seqLen + WmmaBn32 - 1) div WmmaBn32
      hippoLaunchKernel(k32, gridDim = newDim3(mBlocks.uint32, nBlocks32.uint32),
                        blockDim = newDim3(WmmaThreads.uint32), stream = stream,
                        args = hippoArgs(dP, xP, gP, uP, nc, nr, sl))

# ---------------------------------------------------------------------------
# Public host dispatch helpers
# ---------------------------------------------------------------------------

proc linearBlockDim(): Dim3 =
  ## Return the thread block size matching the active Hippo runtime.
  when HippoWarpSize >= 32:
    newDim3(GpuBlockSize.uint32)
  else:
    newDim3(RowsPerBlock.uint32)

proc canLinearWmmaFp16X*(w: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when gpuLinear supports pre-converted FP16 input activations via WMMA.
  when HasWmma16:
    if not gpuSupportsWmma16() or seqLen < PrefillWmmaMinSeq:
      return false
    case w.qType
    of GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeIQ4XS:
      (w.nCols and 255) == 0
    of GgmlTypeQ8_0, GgmlTypeF32, GgmlTypeBF16:
      (w.nCols and 63) == 0
    else:
      false
  else:
    discard w; discard seqLen
    false

proc canFusedGateUpWmmaFp16X*(wGate, wUp: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when gpuFusedGateUpSilu supports pre-converted FP16 input activations via 256T Bk64 WMMA.
  when HasWmma16:
    let minSeq = when HippoRuntime == "CUDA": PrefillWmmaMinSeq else: 64
    if not gpuSupportsWmma16() or seqLen < minSeq or wGate.qType != wUp.qType:
      return false
    let mBlocks = (wGate.nRows + WmmaBm - 1) div WmmaBm
    let nBlocks64 = (seqLen + WmmaBn64 - 1) div WmmaBn64
    let minBlks = when HippoRuntime == "CUDA": 8 else: 32
    if mBlocks * nBlocks64 < minBlks:
      return false
    case wGate.qType
    of GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeIQ4XS:
      (wGate.nCols and 255) == 0
    of GgmlTypeQ8_0:
      (wGate.nCols and 63) == 0
    else:
      false
  else:
    discard wGate; discard wUp; discard seqLen
    false

when HasWmma16 and declared(wmmaFdot2Dev):
  template opt162LoadU64(p: pointer): uint64 =
    when declared(hippoLoadU64):
      hippoLoadU64(cast[ptr uint8](p))
    else:
      let pb = cast[ptr UncheckedArray[uint8]](p)
      uint64(hippoLoadU32(addr pb[0])) or (uint64(hippoLoadU32(addr pb[4])) shl 32'u64)

  template opt162WarpSumXor(v: cfloat): cfloat =
    var s = v
    s = s + hippoShflXor(s, 16'i32)
    s = s + hippoShflXor(s, 8'i32)
    s = s + hippoShflXor(s, 4'i32)
    s = s + hippoShflXor(s, 2'i32)
    s = s + hippoShflXor(s, 1'i32)
    s

  template opt162LoadU64Aligned(p: pointer): uint64 =
    hippoLoadU64Aligned(cast[ptr uint8](p))

  template opt168LoadX4Pack0213(xPtr: pointer, idx: cint, xF16: static bool, p02, p13: var uint32) =
    when xF16:
      let x16 = cast[ptr UncheckedArray[uint16]](xPtr)
      let v = opt162LoadU64Aligned(addr x16[idx])
      let loV = uint32(v and 0xFFFFFFFF'u64)
      let hiV = uint32(v shr 32'u64)
      p02 = wmmaPermB32Dev(hiV, loV, 0x05040100'u32)
      p13 = wmmaPermB32Dev(hiV, loV, 0x07060302'u32)
    else:
      let x32 = cast[ptr UncheckedArray[cfloat]](xPtr)
      var f0, f1, f2, f3: cfloat
      hippoLoadF32x4Aligned(addr x32[idx], f0, f1, f2, f3)
      p02 = wmmaPackHalf2Dev(f0, f2)
      p13 = wmmaPackHalf2Dev(f1, f3)

  template q4k2RowPipeWFdot2Body(dst: ptr UncheckedArray[cfloat], xPtr: pointer,
                                 w: ptr UncheckedArray[uint8], nCols, nRows, seqLen, row0, lane: cint,
                                 xF16: static bool) =
    block:
      let row1 = row0 + 1'i32
      let hasR1 = row1 < nRows
      let nBlocks = nCols shr 8'i32
      let rb0 = int64(row0) * int64(nBlocks) * 144'i64
      let rb1 = if hasR1: int64(row1) * int64(nBlocks) * 144'i64 else: rb0
      let blkPar = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let g = lane and 3'i32
      let qOff = int64(16'i32 + sub2 * 32'i32 + g * 8'i32)
      let xOff = sub2 * 64'i32 + g * 8'i32
      let t0 = 0'i32; let t1 = nCols; let t2 = 2'i32 * nCols; let t3 = 3'i32 * nCols

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
      var blkIdx = 0'i32
      var h0A, h0B, q0C, h1A, h1B, q1C: uint64
      if blkPar < nBlocks:
        let p00 = rb0 + int64(blkPar) * 144'i64
        let p10 = rb1 + int64(blkPar) * 144'i64
        h0A = opt162LoadU64Aligned(addr w[p00]); h0B = opt162LoadU64Aligned(addr w[p00 + 8'i64]); q0C = opt162LoadU64Aligned(addr w[p00 + qOff])
        h1A = opt162LoadU64Aligned(addr w[p10]); h1B = opt162LoadU64Aligned(addr w[p10 + 8'i64]); q1C = opt162LoadU64Aligned(addr w[p10 + qOff])
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        if curBlk < nBlocks:
          let c0H0 = h0A; let c0H1 = h0B; let c0Q = q0C
          let c1H0 = h1A; let c1H1 = h1B; let c1Q = q1C
          let nxtBlk = curBlk + 2'i32
          if nxtBlk < nBlocks:
            let np0 = rb0 + int64(nxtBlk) * 144'i64
            let np1 = rb1 + int64(nxtBlk) * 144'i64
            h0A = opt162LoadU64Aligned(addr w[np0]); h0B = opt162LoadU64Aligned(addr w[np0 + 8'i64]); q0C = opt162LoadU64Aligned(addr w[np0 + qOff])
            h1A = opt162LoadU64Aligned(addr w[np1]); h1B = opt162LoadU64Aligned(addr w[np1 + 8'i64]); q1C = opt162LoadU64Aligned(addr w[np1 + qOff])
          let ddm0 = uint32(c0H0 and 0xFFFFFFFF'u64); let sw00 = uint32(c0H0 shr 32'u64)
          let sw01 = uint32(c0H1 and 0xFFFFFFFF'u64); let sw02 = uint32(c0H1 shr 32'u64)
          let q0a = uint32(c0Q and 0xFFFFFFFF'u64); let q0b = uint32(c0Q shr 32'u64)
          let ddm1 = uint32(c1H0 and 0xFFFFFFFF'u64); let sw10 = uint32(c1H0 shr 32'u64)
          let sw11 = uint32(c1H1 and 0xFFFFFFFF'u64); let sw12 = uint32(c1H1 shr 32'u64)
          let q1a = uint32(c1Q and 0xFFFFFFFF'u64); let q1b = uint32(c1Q shr 32'u64)
          let d0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32)); let dm0 = hippoHalfToFloat(uint16(ddm0 shr 16'u32))
          let d1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32)); let dm1 = hippoHalfToFloat(uint16(ddm1 shr 16'u32))
          var sc00, mn00, sc01, mn01, sc10, mn10, sc11, mn11: uint32
          getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
          getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
          let ds00 = wmmaPackSameHalf2Dev(d0 * cfloat(sc00)); let md00 = wmmaPackSameHalf2Dev(-(dm0 * cfloat(mn00)))
          let ds01 = wmmaPackSameHalf2Dev(d0 * cfloat(sc01)); let md01 = wmmaPackSameHalf2Dev(-(dm0 * cfloat(mn01)))
          let ds10 = wmmaPackSameHalf2Dev(d1 * cfloat(sc10)); let md10 = wmmaPackSameHalf2Dev(-(dm1 * cfloat(mn10)))
          let ds11 = wmmaPackSameHalf2Dev(d1 * cfloat(sc11)); let md11 = wmmaPackSameHalf2Dev(-(dm1 * cfloat(mn11)))
          let xb = curBlk * 256'i32 + xOff
          block:
            let w02 = wmmaUnpackQ4Half2Dev(q0a and 0x000F000F'u32, ds00, md00)
            let w13 = wmmaUnpackQ4Half2Dev((q0a shr 8'u32) and 0x000F000F'u32, ds00, md00)
            let w46 = wmmaUnpackQ4Half2Dev(q0b and 0x000F000F'u32, ds00, md00)
            let w57 = wmmaUnpackQ4Half2Dev((q0b shr 8'u32) and 0x000F000F'u32, ds00, md00)
            let v02 = wmmaUnpackQ4Half2Dev(q1a and 0x000F000F'u32, ds10, md10)
            let v13 = wmmaUnpackQ4Half2Dev((q1a shr 8'u32) and 0x000F000F'u32, ds10, md10)
            let v46 = wmmaUnpackQ4Half2Dev(q1b and 0x000F000F'u32, ds10, md10)
            let v57 = wmmaUnpackQ4Half2Dev((q1b shr 8'u32) and 0x000F000F'u32, ds10, md10)
            template doT(tOff: cint, accA, accB: var cfloat) =
              var x02, x13, x46, x57: uint32
              opt168LoadX4Pack0213(xPtr, tOff + xb, xF16, x02, x13)
              opt168LoadX4Pack0213(xPtr, tOff + xb + 4'i32, xF16, x46, x57)
              accA = wmmaFdot2Dev(w57, x57, wmmaFdot2Dev(w46, x46, wmmaFdot2Dev(w13, x13, wmmaFdot2Dev(w02, x02, accA))))
              accB = wmmaFdot2Dev(v57, x57, wmmaFdot2Dev(v46, x46, wmmaFdot2Dev(v13, x13, wmmaFdot2Dev(v02, x02, accB))))
            if seqLen == 4'i32: doT(t0, a0, b0); doT(t1, a1, b1); doT(t2, a2, b2); doT(t3, a3, b3)
            elif seqLen == 3'i32: doT(t0, a0, b0); doT(t1, a1, b1); doT(t2, a2, b2)
            else:
              doT(t0, a0, b0)
              if seqLen > 1'i32: doT(t1, a1, b1)
          block:
            let w02 = wmmaUnpackQ4Half2Dev((q0a shr 4'u32) and 0x000F000F'u32, ds01, md01)
            let w13 = wmmaUnpackQ4Half2Dev((q0a shr 12'u32) and 0x000F000F'u32, ds01, md01)
            let w46 = wmmaUnpackQ4Half2Dev((q0b shr 4'u32) and 0x000F000F'u32, ds01, md01)
            let w57 = wmmaUnpackQ4Half2Dev((q0b shr 12'u32) and 0x000F000F'u32, ds01, md01)
            let v02 = wmmaUnpackQ4Half2Dev((q1a shr 4'u32) and 0x000F000F'u32, ds11, md11)
            let v13 = wmmaUnpackQ4Half2Dev((q1a shr 12'u32) and 0x000F000F'u32, ds11, md11)
            let v46 = wmmaUnpackQ4Half2Dev((q1b shr 4'u32) and 0x000F000F'u32, ds11, md11)
            let v57 = wmmaUnpackQ4Half2Dev((q1b shr 12'u32) and 0x000F000F'u32, ds11, md11)
            template doT(tOff: cint, accA, accB: var cfloat) =
              var x02, x13, x46, x57: uint32
              opt168LoadX4Pack0213(xPtr, tOff + xb + 32'i32, xF16, x02, x13)
              opt168LoadX4Pack0213(xPtr, tOff + xb + 36'i32, xF16, x46, x57)
              accA = wmmaFdot2Dev(w57, x57, wmmaFdot2Dev(w46, x46, wmmaFdot2Dev(w13, x13, wmmaFdot2Dev(w02, x02, accA))))
              accB = wmmaFdot2Dev(v57, x57, wmmaFdot2Dev(v46, x46, wmmaFdot2Dev(v13, x13, wmmaFdot2Dev(v02, x02, accB))))
            if seqLen == 4'i32: doT(t0, a0, b0); doT(t1, a1, b1); doT(t2, a2, b2); doT(t3, a3, b3)
            elif seqLen == 3'i32: doT(t0, a0, b0); doT(t1, a1, b1); doT(t2, a2, b2)
            else:
              doT(t0, a0, b0)
              if seqLen > 1'i32: doT(t1, a1, b1)
        blkIdx = blkIdx + 2'i32
      let s0 = opt162WarpSumXor(a0)
      let s1 = if seqLen > 1'i32: opt162WarpSumXor(a1) else: 0.0'f32
      let s2 = if seqLen > 2'i32: opt162WarpSumXor(a2) else: 0.0'f32
      let s3 = if seqLen > 3'i32: opt162WarpSumXor(a3) else: 0.0'f32
      if lane < seqLen:
        dst[lane * nRows + row0] = if lane == 0'i32: s0 elif lane == 1'i32: s1 elif lane == 2'i32: s2 else: s3
      if hasR1:
        let r0 = opt162WarpSumXor(b0)
        let r1 = if seqLen > 1'i32: opt162WarpSumXor(b1) else: 0.0'f32
        let r2 = if seqLen > 2'i32: opt162WarpSumXor(b2) else: 0.0'f32
        let r3 = if seqLen > 3'i32: opt162WarpSumXor(b3) else: 0.0'f32
        if lane < seqLen:
          dst[lane * nRows + row1] = if lane == 0'i32: r0 elif lane == 1'i32: r1 elif lane == 2'i32: r2 else: r3

  template q6k1RowBitTrickFdot2Body(dst: ptr UncheckedArray[cfloat], xPtr: pointer,
                                    w: ptr UncheckedArray[uint8], nCols, nRows, seqLen, row, lane: cint,
                                    xF16: static bool) =
    block:
      let nBlocks = nCols shr 8'i32
      let rb = int64(row) * int64(nBlocks) * 210'i64
      let half = lane shr 4'i32
      let group = (lane shr 3'i32) and 1'i32
      let sub = (lane shr 2'i32) and 1'i32
      let lOff = (lane and 3'i32) * 4'i32
      let qlOff = int64(half * 64'i32 + group * 32'i32 + sub * 16'i32 + lOff)
      let qhOff = int64(128'i32 + half * 32'i32 + sub * 16'i32 + lOff)
      let scIdx0 = int64(192'i32 + half * 8'i32 + group * 2'i32 + sub)
      let scIdx1 = scIdx0 + 4'i64
      let xBase0 = half * 128'i32 + group * 32'i32 + sub * 16'i32 + lOff
      let qhShift0 = uint32(group * 2'i32)
      let qhShift1 = qhShift0 + 4'u32
      let t0 = 0'i32; let t1 = nCols; let t2 = 2'i32 * nCols; let t3 = 3'i32 * nCols
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let bs = rb + int64(blkIdx) * 210'i64
        let ql = hippoLoadU32(addr w[bs + qlOff])
        let qh = hippoLoadU32(addr w[bs + qhOff])
        let d = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8'u16))
        let ds0 = d * cfloat(cast[int8](w[bs + scIdx0]))
        let ds1 = d * cfloat(cast[int8](w[bs + scIdx1]))
        let xb = blkIdx * 256'i32 + xBase0
        block:
          let qhS = qh shr qhShift0
          let w02 = wmmaUnpackQ6Sub32Half2Dev((ql and 0x000F000F'u32) or ((qhS and 0x00030003'u32) shl 4'u32))
          let w13 = wmmaUnpackQ6Sub32Half2Dev(((ql shr 8'u32) and 0x000F000F'u32) or (((qhS shr 8'u32) and 0x00030003'u32) shl 4'u32))
          template doT(tOff: cint, acc: var cfloat) =
            var x02, x13: uint32
            opt168LoadX4Pack0213(xPtr, tOff + xb, xF16, x02, x13)
            acc = hippoFmaf(ds0, wmmaFdot2Dev(w13, x13, wmmaFdot2Dev(w02, x02, 0.0'f32)), acc)
          if seqLen == 4'i32: doT(t0, a0); doT(t1, a1); doT(t2, a2); doT(t3, a3)
          elif seqLen == 3'i32: doT(t0, a0); doT(t1, a1); doT(t2, a2)
          else:
            doT(t0, a0)
            if seqLen > 1'i32: doT(t1, a1)
        block:
          let qhS = qh shr qhShift1
          let w02 = wmmaUnpackQ6Sub32Half2Dev(((ql shr 4'u32) and 0x000F000F'u32) or ((qhS and 0x00030003'u32) shl 4'u32))
          let w13 = wmmaUnpackQ6Sub32Half2Dev(((ql shr 12'u32) and 0x000F000F'u32) or (((qhS shr 8'u32) and 0x00030003'u32) shl 4'u32))
          template doT(tOff: cint, acc: var cfloat) =
            var x02, x13: uint32
            opt168LoadX4Pack0213(xPtr, tOff + xb + 64'i32, xF16, x02, x13)
            acc = hippoFmaf(ds1, wmmaFdot2Dev(w13, x13, wmmaFdot2Dev(w02, x02, 0.0'f32)), acc)
          if seqLen == 4'i32: doT(t0, a0); doT(t1, a1); doT(t2, a2); doT(t3, a3)
          elif seqLen == 3'i32: doT(t0, a0); doT(t1, a1); doT(t2, a2)
          else:
            doT(t0, a0)
            if seqLen > 1'i32: doT(t1, a1)
        blkIdx = blkIdx + 1'i32
      let s0 = opt162WarpSumXor(a0)
      let s1 = if seqLen > 1'i32: opt162WarpSumXor(a1) else: 0.0'f32
      let s2 = if seqLen > 2'i32: opt162WarpSumXor(a2) else: 0.0'f32
      let s3 = if seqLen > 3'i32: opt162WarpSumXor(a3) else: 0.0'f32
      if lane < seqLen:
        dst[lane * nRows + row] = if lane == 0'i32: s0 elif lane == 1'i32: s1 elif lane == 2'i32: s2 else: s3

  template defineOpt162Linear2Row4WKernels(suf: untyped, xF16: static bool) =
    proc `linearQ4K2Row4W suf`(dstPtr, xPtr: ptr cfloat, wPtr: ptr uint8,
                               nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Opt #162/#168: Zero-barrier 4W (128T, 8 rows/blk) BitTrick PipeW Q4_K fdot2 linear (seqLen 2..4).
      let tid = cint(threadIdx.x)
      let row0 = (cint(blockIdx.x) * 4'i32 + (tid shr 5'i32)) * 2'i32
      if row0 >= nRows: return
      q4k2RowPipeWFdot2Body(cast[ptr UncheckedArray[cfloat]](dstPtr), cast[pointer](xPtr),
                            cast[ptr UncheckedArray[uint8]](wPtr), nCols, nRows, seqLen, row0, tid and 31'i32, xF16)

    proc `linearQ6K2Row4W suf`(dstPtr, xPtr: ptr cfloat, wPtr: ptr uint8,
                               nCols, nRows, seqLen: cint) {.hippoGlobal.} =
      ## Opt #168: Zero-barrier 4W (128T, 4 rows/blk, 1 row/warp) BitTrick Q6_K fdot2 linear (seqLen 2..4).
      let tid = cint(threadIdx.x)
      let row = cint(blockIdx.x) * 4'i32 + (tid shr 5'i32)
      if row >= nRows: return
      q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstPtr), cast[pointer](xPtr),
                               cast[ptr UncheckedArray[uint8]](wPtr), nCols, nRows, seqLen, row, tid and 31'i32, xF16)

    proc `linearDualQ4K_Q4K2Row4W suf`(dstA, dstB, xPtr: ptr cfloat, wA, wB: ptr uint8,
                                       nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #162/#168: Zero-barrier 4W (128T) BitTrick PipeW Dual Q4_K+Q4_K fdot2 linear (seqLen 2..4).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      if bx < blocksA:
        let row0 = (bx * 4'i32 + warpId) * 2'i32
        if row0 >= nRowsA: return
        q4k2RowPipeWFdot2Body(cast[ptr UncheckedArray[cfloat]](dstA), cast[pointer](xPtr),
                              cast[ptr UncheckedArray[uint8]](wA), nCols, nRowsA, seqLen, row0, lane, xF16)
      else:
        let row0 = ((bx - blocksA) * 4'i32 + warpId) * 2'i32
        if row0 >= nRowsB: return
        q4k2RowPipeWFdot2Body(cast[ptr UncheckedArray[cfloat]](dstB), cast[pointer](xPtr),
                              cast[ptr UncheckedArray[uint8]](wB), nCols, nRowsB, seqLen, row0, lane, xF16)

    proc `linearDualQ6K_Q6K2Row4W suf`(dstA, dstB, xPtr: ptr cfloat, wA, wB: ptr uint8,
                                       nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #168: Zero-barrier 4W (128T, 1 row/warp) BitTrick Dual Q6_K+Q6_K fdot2 linear (seqLen 2..4).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      if bx < blocksA:
        let row = bx * 4'i32 + warpId
        if row >= nRowsA: return
        q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstA), cast[pointer](xPtr),
                                 cast[ptr UncheckedArray[uint8]](wA), nCols, nRowsA, seqLen, row, lane, xF16)
      else:
        let row = (bx - blocksA) * 4'i32 + warpId
        if row >= nRowsB: return
        q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstB), cast[pointer](xPtr),
                                 cast[ptr UncheckedArray[uint8]](wB), nCols, nRowsB, seqLen, row, lane, xF16)

    proc `linearDualQ6K_Q4K2Row4W suf`(dstA, dstB, xPtr: ptr cfloat, wA, wB: ptr uint8,
                                       nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #168: Zero-barrier 4W (128T) BitTrick Dual Q6_K (1R/W) + Q4_K (2R/W) fdot2 linear (seqLen 2..4).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      if bx < blocksA:
        let row = bx * 4'i32 + warpId
        if row >= nRowsA: return
        q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstA), cast[pointer](xPtr),
                                 cast[ptr UncheckedArray[uint8]](wA), nCols, nRowsA, seqLen, row, lane, xF16)
      else:
        let row0 = ((bx - blocksA) * 4'i32 + warpId) * 2'i32
        if row0 >= nRowsB: return
        q4k2RowPipeWFdot2Body(cast[ptr UncheckedArray[cfloat]](dstB), cast[pointer](xPtr),
                              cast[ptr UncheckedArray[uint8]](wB), nCols, nRowsB, seqLen, row0, lane, xF16)

    proc `linearTripleQ4K2Row4W suf`(dstA, dstB, dstC, xPtr: ptr cfloat, wA, wB, wC: ptr uint8,
                                     nCols, nRowsA, nRowsB, nRowsC, blocksA, blocksAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #162/#168: Zero-barrier 4W (128T) BitTrick PipeW Triple Q4_K fdot2 linear (seqLen 2..4).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      if bx < blocksA:
        let row0 = (bx * 4'i32 + warpId) * 2'i32
        if row0 >= nRowsA: return
        q4k2RowPipeWFdot2Body(cast[ptr UncheckedArray[cfloat]](dstA), cast[pointer](xPtr),
                              cast[ptr UncheckedArray[uint8]](wA), nCols, nRowsA, seqLen, row0, lane, xF16)
      elif bx < blocksAB:
        let row0 = ((bx - blocksA) * 4'i32 + warpId) * 2'i32
        if row0 >= nRowsB: return
        q4k2RowPipeWFdot2Body(cast[ptr UncheckedArray[cfloat]](dstB), cast[pointer](xPtr),
                              cast[ptr UncheckedArray[uint8]](wB), nCols, nRowsB, seqLen, row0, lane, xF16)
      else:
        let row0 = ((bx - blocksAB) * 4'i32 + warpId) * 2'i32
        if row0 >= nRowsC: return
        q4k2RowPipeWFdot2Body(cast[ptr UncheckedArray[cfloat]](dstC), cast[pointer](xPtr),
                              cast[ptr UncheckedArray[uint8]](wC), nCols, nRowsC, seqLen, row0, lane, xF16)

    proc `linearTripleQ6K2Row4W suf`(dstA, dstB, dstC, xPtr: ptr cfloat, wA, wB, wC: ptr uint8,
                                     nCols, nRowsA, nRowsB, nRowsC, blocksA, blocksAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #168: Zero-barrier 4W (128T, 1 row/warp) BitTrick Triple Q6_K fdot2 linear (seqLen 2..4).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      if bx < blocksA:
        let row = bx * 4'i32 + warpId
        if row >= nRowsA: return
        q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstA), cast[pointer](xPtr),
                                 cast[ptr UncheckedArray[uint8]](wA), nCols, nRowsA, seqLen, row, lane, xF16)
      elif bx < blocksAB:
        let row = (bx - blocksA) * 4'i32 + warpId
        if row >= nRowsB: return
        q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstB), cast[pointer](xPtr),
                                 cast[ptr UncheckedArray[uint8]](wB), nCols, nRowsB, seqLen, row, lane, xF16)
      else:
        let row = (bx - blocksAB) * 4'i32 + warpId
        if row >= nRowsC: return
        q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstC), cast[pointer](xPtr),
                                 cast[ptr UncheckedArray[uint8]](wC), nCols, nRowsC, seqLen, row, lane, xF16)

    proc `linearTripleQ4K_Q6K_Q6K2Row4W suf`(dstA, dstB, dstC, xPtr: ptr cfloat, wA, wB, wC: ptr uint8,
                                             nCols, nRowsA, nRowsB, nRowsC, blocksA, blocksAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #168: Zero-barrier 4W (128T) BitTrick Triple Q4_K (2R/W) + Q6_K (1R/W) + Q6_K (1R/W) fdot2 linear (seqLen 2..4).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      if bx < blocksA:
        let row0 = (bx * 4'i32 + warpId) * 2'i32
        if row0 >= nRowsA: return
        q4k2RowPipeWFdot2Body(cast[ptr UncheckedArray[cfloat]](dstA), cast[pointer](xPtr),
                              cast[ptr UncheckedArray[uint8]](wA), nCols, nRowsA, seqLen, row0, lane, xF16)
      elif bx < blocksAB:
        let row = (bx - blocksA) * 4'i32 + warpId
        if row >= nRowsB: return
        q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstB), cast[pointer](xPtr),
                                 cast[ptr UncheckedArray[uint8]](wB), nCols, nRowsB, seqLen, row, lane, xF16)
      else:
        let row = (bx - blocksAB) * 4'i32 + warpId
        if row >= nRowsC: return
        q6k1RowBitTrickFdot2Body(cast[ptr UncheckedArray[cfloat]](dstC), cast[pointer](xPtr),
                                 cast[ptr UncheckedArray[uint8]](wC), nCols, nRowsC, seqLen, row, lane, xF16)

  defineOpt162Linear2Row4WKernels(Kernel, false)
  defineOpt162Linear2Row4WKernels(F16XKernel, true)

proc gpuLinear*(dst, x: pointer, w: GpuQuantMatrix, seqLen: int,
                stream: HippoStream, accum = false, xIsFp16 = false,
                outIsFp16 = false) =
  ## Compute dst[t, r] = dot(w[r], x[t]) (or += if accum) for all tokens 0..<seqLen.
  let grid = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32, seqLen.uint32)
  let blk = linearBlockDim()
  var dPtr = dst; var xPtr = x; var wPtr = w.buf.devPtr
  var nc = w.nCols.cint; var nr = w.nRows.cint
  var accFlag = (if accum: 1'i32 else: 0'i32)
  when not HasWmma16:
    discard xIsFp16
    discard outIsFp16
  case w.qType
  of GgmlTypeF32:
    when HasWmma16:
      if gpuSupportsWmma16() and seqLen >= 13 and seqLen <= 32 and not accum and (not outIsFp16) and
         w.nRows <= 512 and w.nCols >= 1024 and (w.nCols and 127) == 0:
        var sl = seqLen.cint
        let grid16 = newDim3(((w.nRows + 15) div 16).uint32, 1'u32)
        if xIsFp16:
          hippoLaunchKernel(linearF32Wmma16x32K4F16XKernel, gridDim = grid16,
                            blockDim = newDim3(256'u32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        else:
          hippoLaunchKernel(linearF32Wmma16x32K4Kernel, gridDim = grid16,
                            blockDim = newDim3(256'u32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        return
      if gpuSupportsWmma16() and ((xIsFp16 and seqLen >= PrefillWmmaMinSeq) or seqLen >= 64) and not accum and (w.nCols and 63) == 0:
        var sl = seqLen.cint
        if xIsFp16:
          if (not outIsFp16) and seqLen >= 256 and w.nRows <= 512 and getCachedQuantCuCount() < 32:
            let grid32x256 = newDim3(((w.nRows + 31) div 32).uint32, ((seqLen + 255) div 256).uint32)
            hippoLaunchKernel(linearF32Wmma32x256Bk64F16XKernel, gridDim = grid32x256,
                              blockDim = newDim3(256'u32), stream = stream,
                              args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          elif w.nRows <= 512:
            var out16 = if outIsFp16: 1'i32 else: 0'i32
            let grid32 = newDim3(((w.nRows + 31) div 32).uint32, ((seqLen + 31) div 32).uint32)
            hippoLaunchKernel(linearF32Wmma32x32PipeF16XKernel, gridDim = grid32,
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl, out16))
          else:
            var out16 = if outIsFp16: 1'i32 else: 0'i32
            let grid64 = newDim3(((w.nRows + 63) div 64).uint32, ((seqLen + 63) div 64).uint32)
            hippoLaunchKernel(linearF32Wmma64x64F16XKernel, gridDim = grid64,
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl, out16))
        elif w.nRows <= 384 and seqLen >= 128:
          let grid16 = newDim3(((w.nRows + 15) div 16).uint32, ((seqLen + 63) div 64).uint32)
          hippoLaunchKernel(linearF32Wmma16x64Kernel, gridDim = grid16,
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        else:
          let grid32 = newDim3(((w.nRows + 31) div 32).uint32, ((seqLen + 31) div 32).uint32)
          hippoLaunchKernel(linearF32Wmma32x32Kernel, gridDim = grid32,
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        return
    when HippoWarpSize >= 32:
      if not accum and w.nRows <= 512 and w.nCols >= 1024 and (w.nCols and 3) == 0:
        if seqLen == 1:
          hippoLaunchKernel(linearF32SmallRowDecodeKernel, gridDim = newDim3(w.nRows.uint32),
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
          return
        if seqLen <= 4:
          let gridSP = newDim3(w.nRows.uint32, ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearF32SmallRowTile4Kernel, gridDim = gridSP,
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if seqLen <= 32:
          var sl = seqLen.cint
          let grid16 = newDim3(w.nRows.uint32, ((seqLen + 15) div 16).uint32)
          if xIsFp16:
            hippoLaunchKernel(linearF32SmallRowTile16F16XKernel, gridDim = grid16,
                              blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                              args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          else:
            hippoLaunchKernel(linearF32SmallRowTile16Kernel, gridDim = grid16,
                              blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                              args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
      if seqLen >= 2 and not accum and (w.nCols and 3) == 0:
        let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                            ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
        var sl = seqLen.cint
        hippoLaunchKernel(linearF32PrefillKernel, gridDim = gridP, blockDim = blk,
                          stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        return
    if w.nRows <= 512 and w.nCols >= 1024:
      let gridSmall = newDim3(w.nRows.uint32, seqLen.uint32)
      hippoLaunchKernel(linearF32SmallRowKernel, gridDim = gridSmall, blockDim = newDim3(GpuBlockSize.uint32),
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, accFlag))
    else:
      hippoLaunchKernel(linearF32Kernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, accFlag))
  of GgmlTypeF16:
    hippoLaunchKernel(linearF16Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, accFlag))
  of GgmlTypeBF16:
    when HasWmma16:
      if gpuSupportsWmma16() and xIsFp16 and seqLen >= PrefillWmmaMinSeq and not accum and (w.nCols and 63) == 0:
        var sl = seqLen.cint
        var out16 = if outIsFp16: 1'i32 else: 0'i32
        let grid128 = newDim3(((w.nRows + 63) div 64).uint32, ((seqLen + 127) div 128).uint32)
        hippoLaunchKernel(linearBF16Wmma64x128PipeF16XKernel, gridDim = grid128,
                          blockDim = newDim3(256'u32), stream = stream,
                          args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl, out16))
        return
      if gpuSupportsWmma16() and xIsFp16 and seqLen >= 2 and seqLen <= 32 and not accum and (not outIsFp16) and
         w.nRows <= 512 and w.nCols >= 1024 and (w.nCols and 3) == 0:
        var sl = seqLen.cint
        let grid16 = newDim3(w.nRows.uint32, ((seqLen + 15) div 16).uint32)
        hippoLaunchKernel(linearBf16SmallRowTile16F16XKernel, gridDim = grid16,
                          blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                          args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        return
      if ((gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 32)) and
         (not xIsFp16) and not accum and (w.nCols and 63) == 0 and w.nRows <= 1024:
        var sl = seqLen.cint
        let grid32 = newDim3(((w.nRows + 31) div 32).uint32, ((seqLen + 31) div 32).uint32)
        hippoLaunchKernel(linearBF16Wmma32x32Bk64Kernel, gridDim = grid32,
                          blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        return
      if ((gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 16)) and
         (not xIsFp16) and not accum and (w.nCols and 31) == 0 and
         not (seqLen <= 16 and w.nRows <= 512 and w.nCols >= 1024 and (w.nCols and 3) == 0):
        launchWmmaPrefill(linearBF16Wmma32Kernel, linearBF16Wmma64Kernel,
                          dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream)
        return
    when HippoWarpSize >= 32:
      if not accum and w.nRows <= 512 and w.nCols >= 1024 and (w.nCols and 3) == 0:
        if seqLen == 1:
          hippoLaunchKernel(linearBf16SmallRowDecodeKernel, gridDim = newDim3(w.nRows.uint32),
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
          return
        if seqLen <= 4:
          let gridSP = newDim3(w.nRows.uint32, ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearBf16SmallRowTile4Kernel, gridDim = gridSP,
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if seqLen <= 32:
          var sl = seqLen.cint
          let grid16 = newDim3(w.nRows.uint32, ((seqLen + 15) div 16).uint32)
          hippoLaunchKernel(linearBf16SmallRowTile16Kernel, gridDim = grid16,
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        let gridSP = newDim3(w.nRows.uint32, ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
        var sl = seqLen.cint
        hippoLaunchKernel(linearBf16SmallRowTile4Kernel, gridDim = gridSP,
                          blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                          args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        return
      if not accum and seqLen >= 2 and (w.nCols and 7) == 0:
        var sl = seqLen.cint
        if seqLen >= 5:
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT8 - 1) div PrefillTileT8).uint32)
          hippoLaunchKernel(linearBf16Tile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                            ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
        hippoLaunchKernel(linearBf16Tile4Kernel, gridDim = gridP, blockDim = blk,
                          stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
        return
    let grid2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32, seqLen.uint32)
    hippoLaunchKernel(linearBf16Kernel, gridDim = grid2, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, accFlag))
  of GgmlTypeQ4K:
    if accum:
      hippoLaunchKernel(linearQ4KAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      when HasWmma16:
        if gpuSupportsWmma16():
          when declared(wmmaFdot2Dev):
            if xIsFp16 and seqLen >= 2 and seqLen <= 4 and (not outIsFp16) and
               w.nRows >= 512 and w.nRows <= 16384 and w.nCols >= 1024 and (w.nCols and 255) == 0:
              let g4 = newDim3(((w.nRows + 7) div 8).uint32)
              var sl = seqLen.cint
              hippoLaunchKernel(linearQ4K2Row4WF16XKernel, gridDim = g4, blockDim = newDim3(128'u32),
                                stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
              return
          if xIsFp16 and seqLen >= PrefillWmmaMinSeq and (w.nCols and 255) == 0:
            when HippoRuntime == "CUDA":
              if seqLen <= 64 and w.nRows >= 16 and (w.nRows and 15) == 0:
                var sl = seqLen.cint
                var out16 = if outIsFp16: 1'i32 else: 0'i32
                hippoLaunchKernel(linearQ4KWmma16x64Bk64F16XKernel,
                                  gridDim = newDim3((w.nRows div 16).uint32, 1'u32),
                                  blockDim = newDim3(64'u32), stream = stream,
                                  args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl, out16))
                return
            launchWmmaPrefill128F16X(linearQ4KWmma64F16XKernel, linearQ4KWmma64x128F16XKernel,
                                     dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream, outIsFp16 = outIsFp16)
            return
          if ((gpuSupportsSmallWmma16() and seqLen >= 5) or seqLen >= 9) and seqLen <= 16 and w.nRows >= 512 and w.nCols >= 1024 and (w.nCols and 255) == 0:
            let gW = newDim3(((w.nRows + 63) div 64).uint32, 1'u32)
            var sl = seqLen.cint
            if xIsFp16:
              hippoLaunchKernel(linearQ4KWmma64x16PipeWF16XKernel, gridDim = gW,
                                blockDim = newDim3(256'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            else:
              hippoLaunchKernel(linearQ4KWmma64x16PipeWKernel, gridDim = gW,
                                blockDim = newDim3(256'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          if seqLen >= 17 and seqLen <= 32 and w.nRows >= 512 and w.nCols >= 1024 and (w.nCols and 255) == 0:
            let gW = newDim3(((w.nRows + 63) div 64).uint32, 1'u32)
            var sl = seqLen.cint
            if xIsFp16:
              hippoLaunchKernel(linearQ4KWmma64x32PipeWLowRegF16XKernel, gridDim = gW,
                                blockDim = newDim3(256'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            else:
              hippoLaunchKernel(linearQ4KWmma64x32PipeWLowRegKernel, gridDim = gW,
                                blockDim = newDim3(256'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          if ((gpuSupportsSmallWmma16() and seqLen >= 16) or seqLen >= 64) and (w.nCols and 255) == 0:
            launchWmmaPrefill128(linearQ4KWmma32Kernel, linearQ4KWmma64Kernel, linearQ4KWmma64x128Kernel,
                                 dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream)
            return
      when HippoWarpSize >= 32:
        if w.nRows <= 260 and w.nCols >= 2048:
          let gridSP = newDim3(w.nRows.uint32,
                               ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ4KSmallRowPrefillKernel, gridDim = gridSP,
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if seqLen >= 5:
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT8 - 1) div PrefillTileT8).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ4KTile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if seqLen >= 2:
          if w.nRows >= 2048 and (w.nCols and 511) == 0:
            let gridP2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                                 ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
            var sl = seqLen.cint
            hippoLaunchKernel(linearQ4KPrefill2RowLdsKernel, gridDim = gridP2, blockDim = blk,
                              stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ4KPrefillKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
      let grid2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32, seqLen.uint32)
      hippoLaunchKernel(linearQ4K2RowKernel, gridDim = grid2, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ5K:
    if accum:
      hippoLaunchKernel(linearQ5KAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      when HasWmma16:
        if gpuSupportsWmma16():
          if xIsFp16 and seqLen >= PrefillWmmaMinSeq and (w.nCols and 255) == 0:
            launchWmmaPrefill128F16X(linearQ5KWmma64F16XKernel, linearQ5KWmma64x128F16XKernel,
                                     dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream, outIsFp16 = outIsFp16)
            return
          if ((gpuSupportsSmallWmma16() and seqLen >= 16) or seqLen >= 64) and (w.nCols and 255) == 0:
            launchWmmaPrefill128(linearQ5KWmma32Kernel, linearQ5KWmma64Kernel, linearQ5KWmma64x128Kernel,
                                 dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream)
            return
      when HippoWarpSize >= 32:
        if seqLen >= 5:
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT8 - 1) div PrefillTileT8).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ5KTile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if seqLen >= 2:
          if w.nRows >= 2048 and (w.nCols and 511) == 0:
            let gridP2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                                 ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
            var sl = seqLen.cint
            hippoLaunchKernel(linearQ5KPrefill2RowLdsKernel, gridDim = gridP2, blockDim = blk,
                              stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ5KPrefillKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if w.nRows >= 1024:
          let grid2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32, seqLen.uint32)
          hippoLaunchKernel(linearQ5K2RowKernel, gridDim = grid2, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
          return
      hippoLaunchKernel(linearQ5KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ6K:
    if accum:
      hippoLaunchKernel(linearQ6KAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      when HasWmma16:
        if gpuSupportsWmma16():
          when declared(wmmaFdot2Dev):
            if xIsFp16 and seqLen >= 2 and seqLen <= 4 and (not outIsFp16) and
               w.nRows >= 512 and w.nCols >= 1024 and (w.nCols and 255) == 0:
              let g4 = newDim3(((w.nRows + 3) div 4).uint32)
              var sl = seqLen.cint
              hippoLaunchKernel(linearQ6K2Row4WF16XKernel, gridDim = g4, blockDim = newDim3(128'u32),
                                stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
              return
          if xIsFp16 and seqLen >= PrefillWmmaMinSeq and (w.nCols and 255) == 0:
            when HippoRuntime == "CUDA":
              if seqLen <= 64 and w.nRows >= 16 and (w.nRows and 15) == 0:
                var sl = seqLen.cint
                var out16 = if outIsFp16: 1'i32 else: 0'i32
                hippoLaunchKernel(linearQ6KWmma16x64Bk64F16XKernel,
                                  gridDim = newDim3((w.nRows div 16).uint32, 1'u32),
                                  blockDim = newDim3(64'u32), stream = stream,
                                  args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl, out16))
                return
            launchWmmaPrefill128F16X(linearQ6KWmma64F16XKernel, linearQ6KWmma64x128F16XKernel,
                                     dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream, outIsFp16 = outIsFp16)
            return
          if ((((gpuSupportsSmallWmma16() and seqLen >= 5) or seqLen >= 9) and seqLen <= 16 and w.nRows >= 512 and w.nCols >= 1024) or
              (gpuSupportsSmallWmma16() and seqLen == 4 and w.nRows >= 32768 and getCachedQuantCuCount() < 32)) and
             (w.nCols and 255) == 0:
            let gW = newDim3(((w.nRows + 63) div 64).uint32, 1'u32)
            var sl = seqLen.cint
            if xIsFp16:
              hippoLaunchKernel(linearQ6KWmma64x16PipeWF16XKernel, gridDim = gW,
                                blockDim = newDim3(256'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            else:
              hippoLaunchKernel(linearQ6KWmma64x16PipeWKernel, gridDim = gW,
                                blockDim = newDim3(256'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          if seqLen >= 17 and seqLen <= 32 and w.nRows >= 512 and w.nCols >= 1024 and (w.nCols and 255) == 0:
            let gW = newDim3(((w.nRows + 63) div 64).uint32, 1'u32)
            var sl = seqLen.cint
            if xIsFp16:
              hippoLaunchKernel(linearQ6KWmma64x32PipeWLowRegF16XKernel, gridDim = gW,
                                blockDim = newDim3(256'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            else:
              hippoLaunchKernel(linearQ6KWmma64x32PipeWLowRegKernel, gridDim = gW,
                                blockDim = newDim3(256'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          if ((gpuSupportsSmallWmma16() and seqLen >= 16) or seqLen >= 64) and (w.nCols and 255) == 0:
            launchWmmaPrefill128(linearQ6KWmma32Kernel, linearQ6KWmma64Kernel, linearQ6KWmma64x128Kernel,
                                 dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream)
            return
      when HippoWarpSize >= 32:
        if seqLen >= 2:
          if w.nRows <= 256 and w.nCols >= 2048 and ((w.nCols div 256) and 1) == 0:
            let gridSP = newDim3(w.nRows.uint32,
                                 ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
            var sl = seqLen.cint
            hippoLaunchKernel(linearQ6KSmallRowPrefillKernel, gridDim = gridSP,
                              blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                              args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          if seqLen >= 5:
            let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                                ((seqLen + PrefillTileT8 - 1) div PrefillTileT8).uint32)
            var sl = seqLen.cint
            hippoLaunchKernel(linearQ6KTile8Kernel, gridDim = gridP, blockDim = blk,
                              stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          if w.nRows >= 1024 and w.nRows <= 3072 and w.nCols >= 2048 and (w.nCols and 511) == 0:
            let gridMid = newDim3(((w.nRows + 1) div 2).uint32,
                                  ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
            var sl = seqLen.cint
            if seqLen == 4:
              hippoLaunchKernel(linearQ6KTile4_2RKw2_64TKernel, gridDim = gridMid,
                                blockDim = newDim3(64'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            else:
              hippoLaunchKernel(linearQ6KTile4_1RPreDeq64TKernel, gridDim = gridMid,
                                blockDim = newDim3(64'u32), stream = stream,
                                args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          if w.nRows >= 2048:
            let gridP2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                                 ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
            var sl = seqLen.cint
            hippoLaunchKernel(linearQ6KPrefill2RowKernel, gridDim = gridP2, blockDim = blk,
                              stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ6KPrefillKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if w.nRows <= 256 and w.nCols >= 2048 and ((w.nCols div 256) and 1) == 0:
          let gridS = newDim3(w.nRows.uint32, seqLen.uint32)
          hippoLaunchKernel(linearQ6KSmallRowKernel, gridDim = gridS,
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
          return
        if w.nRows >= 1024 and w.nRows <= 16384:
          let grid2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32, seqLen.uint32)
          hippoLaunchKernel(linearQ6K2RowKernel, gridDim = grid2, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
          return
      hippoLaunchKernel(linearQ6KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
  of GgmlTypeQ8_0:
    if accum:
      hippoLaunchKernel(linearQ8_0AccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      when HasWmma16:
        if gpuSupportsWmma16():
          when HippoRuntime == "CUDA":
            if seqLen >= 5 and seqLen <= 16 and w.nRows >= 512 and w.nCols >= 1024 and (w.nCols and 63) == 0:
              var sl = seqLen.cint
              var out16 = if outIsFp16: 1'i32 else: 0'i32
              let g16 = newDim3(((w.nRows + 15) div 16).uint32, 1'u32)
              if xIsFp16:
                hippoLaunchKernel(linearQ8_0Wmma16x16Bk64F16XKernel, gridDim = g16, blockDim = newDim3(64'u32),
                                  stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl, out16))
              else:
                hippoLaunchKernel(linearQ8_0Wmma16x16Bk64Kernel, gridDim = g16, blockDim = newDim3(64'u32),
                                  stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl, out16))
              return
          if xIsFp16 and seqLen >= PrefillWmmaMinSeq and (w.nCols and 63) == 0:
            when HippoRuntime == "CUDA":
              if seqLen <= 64 and w.nRows >= 16 and (w.nRows and 15) == 0:
                var sl = seqLen.cint
                var out16 = if outIsFp16: 1'i32 else: 0'i32
                hippoLaunchKernel(linearQ8_0Wmma16x64Bk64F16XKernel,
                                  gridDim = newDim3((w.nRows div 16).uint32, 1'u32),
                                  blockDim = newDim3(64'u32), stream = stream,
                                  args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl, out16))
                return
            launchWmmaPrefill128F16X(linearQ8_0Wmma64Bk64F16XKernel, linearQ8_0Wmma64x128Bk64F16XKernel,
                                     dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream, outIsFp16 = outIsFp16)
            return
          if (not xIsFp16) and ((gpuSupportsSmallWmma16() and seqLen >= 16) or seqLen >= 64) and (w.nCols and 63) == 0:
            launchWmmaPrefill128(linearQ8_0Wmma32Bk64Kernel, linearQ8_0Wmma64Bk64Kernel, linearQ8_0Wmma64x128Bk64Kernel,
                                 dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream)
            return
          if (not xIsFp16) and ((gpuSupportsSmallWmma16() and seqLen >= 16) or seqLen >= 64) and (w.nCols and 31) == 0:
            launchWmmaPrefill(linearQ8_0Wmma32Kernel, linearQ8_0Wmma64Kernel,
                              dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream)
            return
      when HippoWarpSize >= 32:
        if xIsFp16 and seqLen >= 1 and seqLen <= 32 and (not outIsFp16) and
           w.nRows <= 260 and w.nCols >= 1024 and ((w.nCols div 32) and 3) == 0:
          let gridSP = newDim3(w.nRows.uint32,
                               ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ8_0SmallRowPrefillF16XKernel, gridDim = gridSP,
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if (not xIsFp16) and w.nRows <= 260 and w.nCols >= 2048 and ((w.nCols div 32) and 3) == 0:
          let gridSP = newDim3(w.nRows.uint32,
                               ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ8_0SmallRowPrefillKernel, gridDim = gridSP,
                            blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                            args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if seqLen >= 5:
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT8 - 1) div PrefillTileT8).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ8_0Tile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if seqLen >= 2:
          if w.nRows >= 2048 and (w.nCols and 255) == 0:
            let gridP2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                                 ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
            var sl = seqLen.cint
            hippoLaunchKernel(linearQ8_0Prefill2RowLdsKernel, gridDim = gridP2, blockDim = blk,
                              stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
            return
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearQ8_0PrefillKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        let grid2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32, seqLen.uint32)
        hippoLaunchKernel(linearQ8_02RowKernel, gridDim = grid2, blockDim = blk,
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
  of GgmlTypeIQ4XS:
    if accum:
      hippoLaunchKernel(linearIQ4XSAccumKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
    else:
      when HasWmma16:
        if gpuSupportsWmma16():
          if xIsFp16 and seqLen >= PrefillWmmaMinSeq and (w.nCols and 255) == 0:
            launchWmmaPrefill128F16X(linearIQ4XSWmma64F16XKernel, linearIQ4XSWmma64x128F16XKernel,
                                     dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream, outIsFp16 = outIsFp16)
            return
          if ((gpuSupportsSmallWmma16() and seqLen >= 16) or seqLen >= 64) and (w.nCols and 255) == 0:
            launchWmmaPrefill128(linearIQ4XSWmma32Kernel, linearIQ4XSWmma64Kernel, linearIQ4XSWmma64x128Kernel,
                                 dPtr, xPtr, wPtr, w.nCols, w.nRows, seqLen, stream)
            return
      when HippoWarpSize >= 32:
        if seqLen >= 5:
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT8 - 1) div PrefillTileT8).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearIQ4XSTile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        if seqLen >= 2:
          let gridP = newDim3(((w.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                              ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
          var sl = seqLen.cint
          hippoLaunchKernel(linearIQ4XSPrefillKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr, sl))
          return
        let grid2 = newDim3(((w.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32, seqLen.uint32)
        hippoLaunchKernel(linearIQ4XS2RowKernel, gridDim = grid2, blockDim = blk,
                          stream = stream, args = hippoArgs(dPtr, xPtr, wPtr, nc, nr))
        return
      hippoLaunchKernel(linearIQ4XSKernel, gridDim = grid, blockDim = blk,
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
                         seqLen: int, stream: HippoStream, xIsFp16 = false,
                         outIsFp16 = false) =
  ## Compute dst = silu(wGate * x) * (wUp * x), using fused WMMA for seqLen>=16 and fused GEMV for decode (optional FP16 x/out).
  when not HasWmma16:
    discard xIsFp16; discard outIsFp16
  when HasWmma16:
    if gpuSupportsWmma16() and xIsFp16 and canFusedGateUpWmmaFp16X(wGate, wUp, seqLen):
      var dP = dst; var xP = x; var gP = wGate.buf.devPtr; var uP = wUp.buf.devPtr
      var nc = wGate.nCols.cint; var nr = wGate.nRows.cint; var sl = seqLen.cint
      var f16Out = if outIsFp16: 1'i32 else: 0'i32
      let grid = newDim3(((wGate.nRows + WmmaBm - 1) div WmmaBm).uint32,
                         ((seqLen + WmmaBn64 - 1) div WmmaBn64).uint32)
      let blk = newDim3(256'u32)
      case wGate.qType
      of GgmlTypeQ4K:
        hippoLaunchKernel(fusedGateUpQ4KWmma64Bk64F16XKernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(dP, xP, gP, uP, nc, nr, sl, f16Out))
        return
      of GgmlTypeQ5K:
        hippoLaunchKernel(fusedGateUpQ5KWmma64Bk64F16XKernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(dP, xP, gP, uP, nc, nr, sl, f16Out))
        return
      of GgmlTypeQ6K:
        hippoLaunchKernel(fusedGateUpQ6KWmma64Bk64F16XKernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(dP, xP, gP, uP, nc, nr, sl, f16Out))
        return
      of GgmlTypeQ8_0:
        let mBlks = (wGate.nRows + WmmaBm - 1) div WmmaBm
        let nBlks64 = (seqLen + WmmaBn64 - 1) div WmmaBn64
        if mBlks * nBlks64 < getCachedQuantCuCount() or (seqLen <= 128 and mBlks * nBlks64 < 64):
          let grid32 = newDim3(mBlks.uint32, ((seqLen + WmmaBn32 - 1) div WmmaBn32).uint32)
          hippoLaunchKernel(fusedGateUpQ8_0Wmma64x32Bk64F16XKernel, gridDim = grid32, blockDim = blk,
                            stream = stream, args = hippoArgs(dP, xP, gP, uP, nc, nr, sl, f16Out))
        else:
          hippoLaunchKernel(fusedGateUpQ8_0Wmma64Bk64F16XKernel, gridDim = grid, blockDim = blk,
                            stream = stream, args = hippoArgs(dP, xP, gP, uP, nc, nr, sl, f16Out))
        return
      of GgmlTypeIQ4XS:
        hippoLaunchKernel(fusedGateUpIQ4XSWmma64Bk64F16XKernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(dP, xP, gP, uP, nc, nr, sl, f16Out))
        return
      else:
        discard
    if ((gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 16)) and
       wGate.qType == wUp.qType:
      case wGate.qType
      of GgmlTypeQ4K:
        if (wGate.nCols and 255) == 0:
          launchWmmaFusedGateUp(fusedGateUpQ4KWmma32Kernel, fusedGateUpQ4KWmma64Bk64Kernel,
                                dst, x, wGate.buf.devPtr, wUp.buf.devPtr,
                                wGate.nCols, wGate.nRows, seqLen, stream, blk64 = 256'u32)
          return
      of GgmlTypeQ5K:
        if (wGate.nCols and 255) == 0:
          launchWmmaFusedGateUp(fusedGateUpQ5KWmma32Kernel, fusedGateUpQ5KWmma64Bk64Kernel,
                                dst, x, wGate.buf.devPtr, wUp.buf.devPtr,
                                wGate.nCols, wGate.nRows, seqLen, stream, blk64 = 256'u32)
          return
      of GgmlTypeQ6K:
        if (wGate.nCols and 255) == 0:
          launchWmmaFusedGateUp(fusedGateUpQ6KWmma32Kernel, fusedGateUpQ6KWmma64Bk64Kernel,
                                dst, x, wGate.buf.devPtr, wUp.buf.devPtr,
                                wGate.nCols, wGate.nRows, seqLen, stream, blk64 = 256'u32)
          return
      of GgmlTypeIQ4XS:
        if (wGate.nCols and 255) == 0:
          launchWmmaFusedGateUp(fusedGateUpIQ4XSWmma32Kernel, fusedGateUpIQ4XSWmma64Bk64Kernel,
                                dst, x, wGate.buf.devPtr, wUp.buf.devPtr,
                                wGate.nCols, wGate.nRows, seqLen, stream, blk64 = 256'u32)
          return
      of GgmlTypeQ8_0:
        if (wGate.nCols and 63) == 0:
          launchWmmaFusedGateUp(fusedGateUpQ8_0Wmma32Kernel, fusedGateUpQ8_0Wmma64Bk64Kernel,
                                dst, x, wGate.buf.devPtr, wUp.buf.devPtr,
                                wGate.nCols, wGate.nRows, seqLen, stream, blk64 = 256'u32)
          return
        if (wGate.nCols and 31) == 0:
          launchWmmaFusedGateUp(fusedGateUpQ8_0Wmma32Kernel, fusedGateUpQ8_0Wmma64Kernel,
                                dst, x, wGate.buf.devPtr, wUp.buf.devPtr,
                                wGate.nCols, wGate.nRows, seqLen, stream)
          return
      of GgmlTypeBF16:
        if (wGate.nCols and 31) == 0:
          launchWmmaFusedGateUp(fusedGateUpBF16Wmma32Kernel, fusedGateUpBF16Wmma64Kernel,
                                dst, x, wGate.buf.devPtr, wUp.buf.devPtr,
                                wGate.nCols, wGate.nRows, seqLen, stream)
          return
      else:
        discard
  if seqLen < 16 and wGate.qType == wUp.qType and
     wGate.qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0, GgmlTypeIQ4XS]:
    let blk = linearBlockDim()
    var dPtr = dst; var xPtr = x
    var gPtr = wGate.buf.devPtr; var uPtr = wUp.buf.devPtr
    var nc = wGate.nCols.cint; var nr = wGate.nRows.cint
    when HippoWarpSize >= 32:
      if seqLen >= 5:
        let gridP = newDim3(((wGate.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                            ((seqLen + PrefillTileT8 - 1) div PrefillTileT8).uint32)
        var sl = seqLen.cint
        case wGate.qType
        of GgmlTypeQ4K:
          hippoLaunchKernel(fusedGateUpSiluQ4KTile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        of GgmlTypeQ5K:
          hippoLaunchKernel(fusedGateUpSiluQ5KTile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        of GgmlTypeQ6K:
          hippoLaunchKernel(fusedGateUpSiluQ6KTile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        of GgmlTypeQ8_0:
          hippoLaunchKernel(fusedGateUpSiluQ8_0Tile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        of GgmlTypeIQ4XS:
          hippoLaunchKernel(fusedGateUpSiluIQ4XSTile8Kernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        else:
          discard
        return
      if seqLen >= 2:
        let gridP = newDim3(((wGate.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                            ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
        var sl = seqLen.cint
        case wGate.qType
        of GgmlTypeQ4K:
          hippoLaunchKernel(fusedGateUpSiluQ4KTiledKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        of GgmlTypeQ5K:
          hippoLaunchKernel(fusedGateUpSiluQ5KTiledKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        of GgmlTypeQ6K:
          hippoLaunchKernel(fusedGateUpSiluQ6KTiledKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        of GgmlTypeQ8_0:
          hippoLaunchKernel(fusedGateUpSiluQ8_0TiledKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        of GgmlTypeIQ4XS:
          hippoLaunchKernel(fusedGateUpSiluIQ4XSTiledKernel, gridDim = gridP, blockDim = blk,
                            stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr, sl))
        else:
          discard
        return
    let grid = newDim3(((wGate.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32, seqLen.uint32)
    case wGate.qType
    of GgmlTypeQ4K:
      hippoLaunchKernel(fusedGateUpSiluQ4KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr))
    of GgmlTypeQ5K:
      hippoLaunchKernel(fusedGateUpSiluQ5KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr))
    of GgmlTypeQ6K:
      hippoLaunchKernel(fusedGateUpSiluQ6KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr))
    of GgmlTypeQ8_0:
      hippoLaunchKernel(fusedGateUpSiluQ8_0Kernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr))
    of GgmlTypeIQ4XS:
      hippoLaunchKernel(fusedGateUpSiluIQ4XSKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, xPtr, gPtr, uPtr, nc, nr))
    else:
      discard
  else:
    gpuLinear(dst, x, wGate, seqLen, stream)
    gpuLinear(tmpUp, x, wUp, seqLen, stream)
    gpuSiluMul(dst, dst, tmpUp, wGate.nRows * seqLen, stream)

# ---------------------------------------------------------------------------
# Fused Dual-Output Quantized Linear (shared input x, independent outputs A & B)
# Eliminates kernel-drain barriers between wk+wv (10x/tok) and wqkv+ssmGate (30x/tok).
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  template dualDecodeQ4K(dstPtr: ptr cfloat, xRow: ptr UncheckedArray[cfloat],
                         wData: ptr uint8, blkIdx, nCols, nRows, warpId, lane: cint) =
    let row0 = (blkIdx * RowsPerBlock.cint + warpId) * 2'i32
    if row0 < nRows:
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 144'i64
      let rowBase0 = int64(row0) * rowStride
      let row1 = row0 + 1'i32
      if row1 < nRows:
        var acc0 = 0.0'f32
        var acc1 = 0.0'f32
        q4kDualRowDot(w, w, xRow, rowBase0, rowBase0 + rowStride, nBlocks, lane, 32'i32, acc0, acc1)
        finalizeWarpRow(acc0, lane, dst, row0, false)
        finalizeWarpRow(acc1, lane, dst, row1, false)
      else:
        var acc0 = q4kRowDot(w, xRow, rowBase0, nBlocks, lane, 32'i32)
        finalizeWarpRow(acc0, lane, dst, row0, false)

  template dualDecodeQ6K(dstPtr: ptr cfloat, xRow: ptr UncheckedArray[cfloat],
                         wData: ptr uint8, blkIdx, nCols, nRows, warpId, lane: cint) =
    let row = blkIdx * RowsPerBlock.cint + warpId
    if row < nRows:
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 210'i64
      var acc = q6kRowDot(w, xRow, rowBase, nBlocks, lane, 32'i32)
      finalizeWarpRow(acc, lane, dst, row, false)

  template dualDecodeQ6K2Row(dstPtr: ptr cfloat, xRow: ptr UncheckedArray[cfloat],
                             wData: ptr uint8, blkIdx, nCols, nRows, warpId, lane: cint) =
    let row0 = (blkIdx * RowsPerBlock.cint + warpId) * 2'i32
    if row0 < nRows:
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 210'i64
      let rowBase0 = int64(row0) * rowStride
      let row1 = row0 + 1'i32
      if row1 < nRows:
        var acc0 = 0.0'f32
        var acc1 = 0.0'f32
        q6kDualRowDot(w, w, xRow, rowBase0, rowBase0 + rowStride, nBlocks, lane, 32'i32, acc0, acc1)
        finalizeWarpRow(acc0, lane, dst, row0, false)
        finalizeWarpRow(acc1, lane, dst, row1, false)
      else:
        var acc0 = q6kRowDot(w, xRow, rowBase0, nBlocks, lane, 32'i32)
        finalizeWarpRow(acc0, lane, dst, row0, false)

  template dualDecodeQ5K(dstPtr: ptr cfloat, xRow: ptr UncheckedArray[cfloat],
                         wData: ptr uint8, blkIdx, nCols, nRows, warpId, lane: cint) =
    let row0 = (blkIdx * RowsPerBlock.cint + warpId) * 2'i32
    if row0 < nRows:
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 176'i64
      let rowBase0 = int64(row0) * rowStride
      let row1 = row0 + 1'i32
      if row1 < nRows:
        var acc0 = 0.0'f32
        var acc1 = 0.0'f32
        q5kDualRowDot(w, w, xRow, rowBase0, rowBase0 + rowStride, nBlocks, lane, 32'i32, acc0, acc1)
        finalizeWarpRow(acc0, lane, dst, row0, false)
        finalizeWarpRow(acc1, lane, dst, row1, false)
      else:
        var acc0 = q5kRowDot(w, xRow, rowBase0, nBlocks, lane, 32'i32)
        finalizeWarpRow(acc0, lane, dst, row0, false)

  template dualDecodeQ8_0(dstPtr: ptr cfloat, xRow: ptr UncheckedArray[cfloat],
                          wData: ptr uint8, blkIdx, nCols, nRows, warpId, lane: cint) =
    let row0 = (blkIdx * RowsPerBlock.cint + warpId) * 2'i32
    if row0 < nRows:
      let row1 = row0 + 1'i32
      let hasR1 = row1 < nRows
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
      let nBlocks = nCols div 32'i32
      let rowStride = int64(nBlocks) * 34'i64
      let r0Base = int64(row0) * rowStride
      let r1Base = int64(row1) * rowStride
      let blkPar = lane shr 2'i32
      let subOff = (lane and 3'i32) * 8'i32
      let nOcts = nBlocks and (not 7'i32)
      var acc0 = 0.0'f32
      var acc1 = 0.0'f32
      var bi = 0'i32
      while bi < nOcts:
        let curBlk = bi + blkPar
        let offB = int64(curBlk) * 34'i64
        let xb = curBlk * 32'i32 + subOff
        var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
        loadX4(xRow, xb, x0, x1, x2, x3)
        loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
        let bs0 = r0Base + offB
        let d0 = hippoHalfToFloat(uint16(w[bs0]) or (uint16(w[bs0 + 1'i64]) shl 8))
        let qa0 = hippoLoadU32(addr w[bs0 + 2'i64 + int64(subOff)])
        let qb0 = hippoLoadU32(addr w[bs0 + 6'i64 + int64(subOff)])
        let dot0 = hippoFmaf(cfloat(cast[int8](qa0 and 0xFF'u32)), x0,
                   hippoFmaf(cfloat(cast[int8]((qa0 shr 8'u32) and 0xFF'u32)), x1,
                   hippoFmaf(cfloat(cast[int8]((qa0 shr 16'u32) and 0xFF'u32)), x2,
                   hippoFmaf(cfloat(cast[int8](qa0 shr 24'u32)), x3,
                   hippoFmaf(cfloat(cast[int8](qb0 and 0xFF'u32)), x4,
                   hippoFmaf(cfloat(cast[int8]((qb0 shr 8'u32) and 0xFF'u32)), x5,
                   hippoFmaf(cfloat(cast[int8]((qb0 shr 16'u32) and 0xFF'u32)), x6,
                             cfloat(cast[int8](qb0 shr 24'u32)) * x7)))))))
        acc0 = hippoFmaf(d0, dot0, acc0)
        if hasR1:
          let bs1 = r1Base + offB
          let d1 = hippoHalfToFloat(uint16(w[bs1]) or (uint16(w[bs1 + 1'i64]) shl 8))
          let qa1 = hippoLoadU32(addr w[bs1 + 2'i64 + int64(subOff)])
          let qb1 = hippoLoadU32(addr w[bs1 + 6'i64 + int64(subOff)])
          let dot1 = hippoFmaf(cfloat(cast[int8](qa1 and 0xFF'u32)), x0,
                     hippoFmaf(cfloat(cast[int8]((qa1 shr 8'u32) and 0xFF'u32)), x1,
                     hippoFmaf(cfloat(cast[int8]((qa1 shr 16'u32) and 0xFF'u32)), x2,
                     hippoFmaf(cfloat(cast[int8](qa1 shr 24'u32)), x3,
                     hippoFmaf(cfloat(cast[int8](qb1 and 0xFF'u32)), x4,
                     hippoFmaf(cfloat(cast[int8]((qb1 shr 8'u32) and 0xFF'u32)), x5,
                     hippoFmaf(cfloat(cast[int8]((qb1 shr 16'u32) and 0xFF'u32)), x6,
                               cfloat(cast[int8](qb1 shr 24'u32)) * x7)))))))
          acc1 = hippoFmaf(d1, dot1, acc1)
        bi = bi + 8'i32
      while bi < nBlocks:
        let offB = int64(bi) * 34'i64
        let xv = xRow[bi * 32'i32 + lane]
        let bs0 = r0Base + offB
        let d0 = hippoHalfToFloat(uint16(w[bs0]) or (uint16(w[bs0 + 1]) shl 8))
        acc0 = hippoFmaf(d0 * cfloat(cast[int8](w[bs0 + 2'i64 + int64(lane)])), xv, acc0)
        if hasR1:
          let bs1 = r1Base + offB
          let d1 = hippoHalfToFloat(uint16(w[bs1]) or (uint16(w[bs1 + 1]) shl 8))
          acc1 = hippoFmaf(d1 * cfloat(cast[int8](w[bs1 + 2'i64 + int64(lane)])), xv, acc1)
        bi = bi + 1'i32
      finalizeWarpRow(acc0, lane, dst, row0, false)
      if hasR1:
        finalizeWarpRow(acc1, lane, dst, row1, false)

  template defineLinearDualDecodeKernel(procName: untyped, bodyA, bodyB: untyped) =
    proc procName(dstA, dstB, xData: ptr cfloat, wA, wB: ptr uint8,
                  nCols, nRowsA, nRowsB, blkA: cint) {.hippoGlobal.} =
      ## Fused single-token dual-output quantized GEMV (dstA = wA*x, dstB = wB*x).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      let xRow = cast[ptr UncheckedArray[cfloat]](xData)
      if bx < blkA:
        bodyA(dstA, xRow, wA, bx, nCols, nRowsA, warpId, lane)
      else:
        bodyB(dstB, xRow, wB, bx - blkA, nCols, nRowsB, warpId, lane)

  template defineLinearDualSameDecodeKernel(procName: untyped, body: untyped) =
    proc procName(dstA, dstB, xData: ptr cfloat, wA, wB: ptr uint8,
                  nCols, nRowsA, nRowsB, blkA: cint) {.hippoGlobal.} =
      ## Zero-VGPR-duplication single-token same-quant dual-output GEMV.
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      let xRow = cast[ptr UncheckedArray[cfloat]](xData)
      let isB = bx >= blkA
      let dstPtr = if isB: dstB else: dstA
      let wPtr = if isB: wB else: wA
      let localBx = if isB: bx - blkA else: bx
      let nRows = if isB: nRowsB else: nRowsA
      body(dstPtr, xRow, wPtr, localBx, nCols, nRows, warpId, lane)

  defineLinearDualDecodeKernel(linearDualQ6K_Q4KDecodeKernel, dualDecodeQ6K, dualDecodeQ4K)
  defineLinearDualDecodeKernel(linearDualQ6K_Q4KDecode2RowKernel, dualDecodeQ6K2Row, dualDecodeQ4K)
  defineLinearDualSameDecodeKernel(linearDualQ6K_Q6KDecodeKernel, dualDecodeQ6K)
  defineLinearDualSameDecodeKernel(linearDualQ6K_Q6KDecode2RowKernel, dualDecodeQ6K2Row)
  defineLinearDualSameDecodeKernel(linearDualQ4K_Q4KDecodeKernel, dualDecodeQ4K)
  defineLinearDualSameDecodeKernel(linearDualQ5K_Q5KDecodeKernel, dualDecodeQ5K)
  defineLinearDualSameDecodeKernel(linearDualQ8_0_Q8_0DecodeKernel, dualDecodeQ8_0)
  defineLinearDualDecodeKernel(linearDualQ8_0_Q4KDecodeKernel, dualDecodeQ8_0, dualDecodeQ4K)
  defineLinearDualDecodeKernel(linearDualQ5K_Q4KDecodeKernel, dualDecodeQ5K, dualDecodeQ4K)

  template dualTileQ4K(dstPtr: ptr cfloat, x: ptr UncheckedArray[cfloat], wData: ptr uint8,
                       blkIdx, tokBase, nTok, nCols, nRows, tid, warpId, lane: cint,
                       tileT: static int, sX: untyped) =
    let row = blkIdx * RowsPerBlock.cint + warpId
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
    let nBlocks = nCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 144'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let nPairs = nBlocks and (not 1'i32)
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    when tileT == 4:
      let loadTok = tid shr 6'i32
      let loadOff0 = (tid and 63'i32) * 4'i32
      let loadOff1 = loadOff0 + 256'i32
      let dstL0 = loadTok * 544'i32 + loadOff0 + (loadOff0 shr 6'i32) * 4'i32
      let dstL1 = loadTok * 544'i32 + loadOff1 + (loadOff1 shr 6'i32) * 4'i32
      let xLdsOff = blkPar * 272'i32 + sub2 * 68'i32 + subLane2 * 8'i32
      var bi = 0'i32
      while bi < nPairs:
        if loadTok < nTok:
          let xBase = (tokBase + loadTok) * nCols + bi * 256'i32
          var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
          loadX4(x, xBase + loadOff0, v0, v1, v2, v3)
          loadX4(x, xBase + loadOff1, v4, v5, v6, v7)
          sX[dstL0 + 0'i32] = v0; sX[dstL0 + 1'i32] = v1; sX[dstL0 + 2'i32] = v2; sX[dstL0 + 3'i32] = v3
          sX[dstL1 + 0'i32] = v4; sX[dstL1 + 1'i32] = v5; sX[dstL1 + 2'i32] = v6; sX[dstL1 + 3'i32] = v7
        hippoSyncthreads()
        if row < nRows:
          let curBlk = bi + blkPar
          let bs = rowBase + int64(curBlk) * 144'i64
          when declared(hippoLoadU64):
            let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
            let q64 = hippoLoadU64(addr w[bs + 16'i64 + int64(qOff2)])
            let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
            let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
            let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
          else:
            let ddm = hippoLoadU32(addr w[bs])
            let sw0 = hippoLoadU32(addr w[bs + 4'i64])
            let sw1 = hippoLoadU32(addr w[bs + 8'i64])
            let sw2 = hippoLoadU32(addr w[bs + 12'i64])
            let qa = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff2)])
            let qb = hippoLoadU32(addr w[bs + 20'i64 + int64(qOff2)])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let d0 = dAll * cfloat(sc0); let m0 = -dMin * cfloat(mn0)
          let d1 = dAll * cfloat(sc1); let m1 = -dMin * cfloat(mn1)
          let w0 = hippoFmaf(d0, cfloat(qa and 0x0F'u32), m0)
          let w1 = hippoFmaf(d0, cfloat((qa shr 8'u32) and 0x0F'u32), m0)
          let w2 = hippoFmaf(d0, cfloat((qa shr 16'u32) and 0x0F'u32), m0)
          let w3 = hippoFmaf(d0, cfloat((qa shr 24'u32) and 0x0F'u32), m0)
          let w4 = hippoFmaf(d0, cfloat(qb and 0x0F'u32), m0)
          let w5 = hippoFmaf(d0, cfloat((qb shr 8'u32) and 0x0F'u32), m0)
          let w6 = hippoFmaf(d0, cfloat((qb shr 16'u32) and 0x0F'u32), m0)
          let w7 = hippoFmaf(d0, cfloat((qb shr 24'u32) and 0x0F'u32), m0)
          let w8  = hippoFmaf(d1, cfloat((qa shr 4'u32) and 0x0F'u32), m1)
          let w9  = hippoFmaf(d1, cfloat((qa shr 12'u32) and 0x0F'u32), m1)
          let w10 = hippoFmaf(d1, cfloat((qa shr 20'u32) and 0x0F'u32), m1)
          let w11 = hippoFmaf(d1, cfloat(qa shr 28'u32), m1)
          let w12 = hippoFmaf(d1, cfloat((qb shr 4'u32) and 0x0F'u32), m1)
          let w13 = hippoFmaf(d1, cfloat((qb shr 12'u32) and 0x0F'u32), m1)
          let w14 = hippoFmaf(d1, cfloat((qb shr 20'u32) and 0x0F'u32), m1)
          let w15 = hippoFmaf(d1, cfloat(qb shr 28'u32), m1)
          forTile4(nTok, a0, a1, a2, a3):
            let lb = t * 544'i32 + xLdsOff
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(sX, lb, x0, x1, x2, x3)
            loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
            var tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                      hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
            loadX4(sX, lb + 32'i32, x0, x1, x2, x3)
            loadX4(sX, lb + 36'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3,
                     hippoFmaf(w12, x4, hippoFmaf(w13, x5, hippoFmaf(w14, x6, hippoFmaf(w15, x7, tmp))))))))
        hippoSyncthreads()
        bi = bi + 2'i32
    else:
      var bi = 0'i32
      if row < nRows:
        while bi < nPairs:
          let curBlk = bi + blkPar
          let bs = rowBase + int64(curBlk) * 144'i64
          let xb = curBlk * 256'i32 + xOff2
          let ddm = hippoLoadU32(addr w[bs])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, hippoLoadU32(addr w[bs + 4'i64]),
                                 hippoLoadU32(addr w[bs + 8'i64]),
                                 hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
          let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
          let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
          let qa = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff2)])
          let qb = hippoLoadU32(addr w[bs + 20'i64 + int64(qOff2)])
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + xb
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                      hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                      hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                      hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                      hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                      hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                      hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
            loadX4(x, tb + 32'i32, x0, x1, x2, x3)
            loadX4(x, tb + 36'i32, x4, x5, x6, x7)
            let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x0,
                      hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x1,
                      hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x2,
                      hippoFmaf(cfloat(qa shr 28'u32), x3,
                      hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x4,
                      hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x5,
                      hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x6, cfloat(qb shr 28'u32) * x7)))))))
            accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))
          bi = bi + 2'i32
    if row < nRows:
      if bi < nBlocks:
        let sub = lane shr 3'i32
        let subLane = lane and 7'i32
        let qOff = sub * 32'i32 + subLane * 4'i32
        let xOff = sub * 64'i32 + subLane * 4'i32
        let bs = rowBase + int64(bi) * 144'i64
        let xb = bi * 256'i32 + xOff
        let ddm = hippoLoadU32(addr w[bs])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub, hippoLoadU32(addr w[bs + 4'i64]),
                               hippoLoadU32(addr w[bs + 8'i64]),
                               hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        let q4 = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff)])
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          loadX4(x, tb + 32'i32, x4, x5, x6, x7)
          let xLo = (x0 + x1) + (x2 + x3)
          let xHi = (x4 + x5) + (x6 + x7)
          let sLo = hippoFmaf(cfloat(q4 and 0x0F'u32), x0,
                    hippoFmaf(cfloat((q4 shr 8'u32) and 0x0F'u32), x1,
                    hippoFmaf(cfloat((q4 shr 16'u32) and 0x0F'u32), x2, cfloat((q4 shr 24'u32) and 0x0F'u32) * x3)))
          let sHi = hippoFmaf(cfloat((q4 shr 4'u32) and 0x0F'u32), x4,
                    hippoFmaf(cfloat((q4 shr 12'u32) and 0x0F'u32), x5,
                    hippoFmaf(cfloat((q4 shr 20'u32) and 0x0F'u32), x6, cfloat(q4 shr 28'u32) * x7)))
          accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))
      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  template dualTileQ6K(dstPtr: ptr cfloat, x: ptr UncheckedArray[cfloat], wData: ptr uint8,
                       blkIdx, tokBase, nTok, nCols, nRows, tid, warpId, lane: cint,
                       tileT: static int, sX: untyped) =
    let row = blkIdx * RowsPerBlock.cint + warpId
    if row < nRows:
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
      let nBlocks = nCols div 256'i32
      let rowBase = int64(row) * int64(nBlocks) * 210'i64
      let half = lane shr 4'i32
      let sub = (lane shr 3'i32) and 1'i32
      let blkPar = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      let nPairs = nBlocks and (not 1'i32)
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var bi = 0'i32
      while bi < nPairs:
        let curBlk = bi + blkPar
        let bs = rowBase + int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        let ql0w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + lOff)])
        let ql1w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + 32'i32 + lOff)])
        let qhw = hippoLoadU32(addr w[bs + 128'i64 + int64(half * 32'i32 + lOff)])
        let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
        let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
        let s0 = dScale * cfloat(cast[int8](w[scBase]))
        let s1 = dScale * cfloat(cast[int8](w[scBase + 2]))
        let s2 = dScale * cfloat(cast[int8](w[scBase + 4]))
        let s3 = dScale * cfloat(cast[int8](w[scBase + 6]))
        var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
        template decQ6D(shExpr: uint32, o0, o1, o2, o3: var cfloat) =
          let q0 = (ql0w shr shExpr) and 0xFF'u32
          let q1 = (ql1w shr shExpr) and 0xFF'u32
          let ah = (qhw shr shExpr) and 0xFF'u32
          o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
          o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
        decQ6D(0'u32, w0, w4, w8, w12)
        decQ6D(8'u32, w1, w5, w9, w13)
        decQ6D(16'u32, w2, w6, w10, w14)
        decQ6D(24'u32, w3, w7, w11, w15)
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3: cfloat
          var tmp = accVar
          loadX4(x, tb, x0, x1, x2, x3)
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          loadX4(x, tb + 32'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
          loadX4(x, tb + 64'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
          loadX4(x, tb + 96'i32, x0, x1, x2, x3)
          accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
        bi = bi + 2'i32
      if bi < nBlocks:
        let bs = rowBase + int64(bi) * 210'i64
        let eb = bi * 256'i32
        let ql = cast[ptr UncheckedArray[uint8]](addr w[bs])
        let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 128])
        let sc = cast[ptr UncheckedArray[int8]](addr w[bs + 192])
        let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
        let isOff = lane shr 4'i32
        for h2 in 0'i32 .. 1'i32:
          let qlBase = h2 * 64'i32
          let qhBase = h2 * 32'i32
          let scBase = h2 * 8'i32
          let xBase = eb + h2 * 128'i32 + lane
          let ql0 = ql[qlBase + lane]
          let ql1 = ql[qlBase + 32'i32 + lane]
          let qhb = qh[qhBase + lane]
          let w0 = dScale * cfloat(sc[scBase + isOff]) *
            cfloat(cint((ql0 and 0x0F'u8) or (((qhb shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32)
          let w1 = dScale * cfloat(sc[scBase + isOff + 2'i32]) *
            cfloat(cint((ql1 and 0x0F'u8) or (((qhb shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32)
          let w2 = dScale * cfloat(sc[scBase + isOff + 4'i32]) *
            cfloat(cint((ql0 shr 4'u8) or (((qhb shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32)
          let w3 = dScale * cfloat(sc[scBase + isOff + 6'i32]) *
            cfloat(cint((ql1 shr 4'u8) or (((qhb shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32)
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + xBase
            var tmp = accVar
            tmp = hippoFmaf(w0, x[tb], tmp)
            tmp = hippoFmaf(w1, x[tb + 32'i32], tmp)
            tmp = hippoFmaf(w2, x[tb + 64'i32], tmp)
            accVar = hippoFmaf(w3, x[tb + 96'i32], tmp)
      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  template dualTileQ5K(dstPtr: ptr cfloat, x: ptr UncheckedArray[cfloat], wData: ptr uint8,
                       blkIdx, tokBase, nTok, nCols, nRows, tid, warpId, lane: cint,
                       tileT: static int, sX: untyped) =
    let row = blkIdx * RowsPerBlock.cint + warpId
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
    let nBlocks = nCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 176'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    let nPairs = nBlocks and (not 1'i32)
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var bi = 0'i32
    when tileT == 4:
      let loadTok = tid shr 6'i32
      let loadOff0 = (tid and 63'i32) * 4'i32
      let loadOff1 = loadOff0 + 256'i32
      let dstL0 = loadTok * 544'i32 + loadOff0 + (loadOff0 shr 6'i32) * 4'i32
      let dstL1 = loadTok * 544'i32 + loadOff1 + (loadOff1 shr 6'i32) * 4'i32
      let xLdsOff = blkPar * 272'i32 + sub2 * 68'i32 + subLane2 * 8'i32
      while bi < nPairs:
        if loadTok < nTok:
          let xBase = (tokBase + loadTok) * nCols + bi * 256'i32
          var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
          loadX4(x, xBase + loadOff0, v0, v1, v2, v3)
          loadX4(x, xBase + loadOff1, v4, v5, v6, v7)
          sX[dstL0 + 0'i32] = v0; sX[dstL0 + 1'i32] = v1; sX[dstL0 + 2'i32] = v2; sX[dstL0 + 3'i32] = v3
          sX[dstL1 + 0'i32] = v4; sX[dstL1 + 1'i32] = v5; sX[dstL1 + 2'i32] = v6; sX[dstL1 + 3'i32] = v7
        hippoSyncthreads()
        if row < nRows:
          let curBlk = bi + blkPar
          let bs = rowBase + int64(curBlk) * 176'i64
          when declared(hippoLoadU64):
            let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
            let qh64 = hippoLoadU64(addr w[bs + 16'i64 + int64(hOff2)])
            let q64 = hippoLoadU64(addr w[bs + 48'i64 + int64(qOff2)])
            let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
            let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
            let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
            let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
          else:
            let ddm = hippoLoadU32(addr w[bs])
            let sw0 = hippoLoadU32(addr w[bs + 4'i64])
            let sw1 = hippoLoadU32(addr w[bs + 8'i64])
            let sw2 = hippoLoadU32(addr w[bs + 12'i64])
            let qha = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff2)])
            let qhb = hippoLoadU32(addr w[bs + 20'i64 + int64(hOff2)])
            let qa = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff2)])
            let qb = hippoLoadU32(addr w[bs + 52'i64 + int64(qOff2)])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let d0 = dAll * cfloat(sc0); let m0 = -dMin * cfloat(mn0)
          let d1 = dAll * cfloat(sc1); let m1 = -dMin * cfloat(mn1)
          let w0 = hippoFmaf(d0, cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), m0)
          let w1 = hippoFmaf(d0, cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
          let w2 = hippoFmaf(d0, cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
          let w3 = hippoFmaf(d0, cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
          let w4 = hippoFmaf(d0, cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), m0)
          let w5 = hippoFmaf(d0, cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
          let w6 = hippoFmaf(d0, cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
          let w7 = hippoFmaf(d0, cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), m0)
          let w8  = hippoFmaf(d1, cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), m1)
          let w9  = hippoFmaf(d1, cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
          let w10 = hippoFmaf(d1, cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
          let w11 = hippoFmaf(d1, cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
          let w12 = hippoFmaf(d1, cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), m1)
          let w13 = hippoFmaf(d1, cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
          let w14 = hippoFmaf(d1, cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
          let w15 = hippoFmaf(d1, cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), m1)
          forTile4(nTok, a0, a1, a2, a3):
            let lb = t * 544'i32 + xLdsOff
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(sX, lb, x0, x1, x2, x3)
            loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
            var tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                      hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
            loadX4(sX, lb + 32'i32, x0, x1, x2, x3)
            loadX4(sX, lb + 36'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3,
                     hippoFmaf(w12, x4, hippoFmaf(w13, x5, hippoFmaf(w14, x6, hippoFmaf(w15, x7, tmp))))))))
        hippoSyncthreads()
        bi = bi + 2'i32
    else:
      if row < nRows:
        while bi < nPairs:
          let curBlk = bi + blkPar
          let bs = rowBase + int64(curBlk) * 176'i64
          let xb = curBlk * 256'i32 + xOff2
          let ddm = hippoLoadU32(addr w[bs])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, hippoLoadU32(addr w[bs + 4'i64]),
                                 hippoLoadU32(addr w[bs + 8'i64]),
                                 hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
          let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
          let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
          let qha = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff2)])
          let qhb = hippoLoadU32(addr w[bs + 20'i64 + int64(hOff2)])
          let qa = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff2)])
          let qb = hippoLoadU32(addr w[bs + 52'i64 + int64(qOff2)])
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + xb
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sLo = hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), x0,
                      hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                      hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                      hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                      hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), x4,
                      hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                      hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                                cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
            loadX4(x, tb + 32'i32, x0, x1, x2, x3)
            loadX4(x, tb + 36'i32, x4, x5, x6, x7)
            let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
            let sHi = hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), x0,
                      hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x1,
                      hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x2,
                      hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), x3,
                      hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), x4,
                      hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x5,
                      hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x6,
                                cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * x7)))))))
            accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))
          bi = bi + 2'i32
    if row < nRows:
      if bi < nBlocks:
        let sub = lane shr 3'i32
        let subLane = lane and 7'i32
        let qOff = sub * 32'i32 + subLane * 4'i32
        let hOff = subLane * 4'i32
        let xOff = sub * 64'i32 + subLane * 4'i32
        let shLo = uint32(sub * 2'i32)
        let shHi = shLo + 1'u32
        let bs = rowBase + int64(bi) * 176'i64
        let xb = bi * 256'i32 + xOff
        let ddm = hippoLoadU32(addr w[bs])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub, hippoLoadU32(addr w[bs + 4'i64]),
                               hippoLoadU32(addr w[bs + 8'i64]),
                               hippoLoadU32(addr w[bs + 12'i64]), sc0, mn0, sc1, mn1)
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        let qh4 = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff)])
        let q4 = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff)])
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          loadX4(x, tb + 32'i32, x4, x5, x6, x7)
          let xLo = (x0 + x1) + (x2 + x3)
          let xHi = (x4 + x5) + (x6 + x7)
          let sLo = hippoFmaf(cfloat((q4 and 0x0F'u32) or (((qh4 shr shLo) and 1'u32) shl 4'u32)), x0,
                    hippoFmaf(cfloat(((q4 shr 8'u32) and 0x0F'u32) or ((((qh4 shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), x1,
                    hippoFmaf(cfloat(((q4 shr 16'u32) and 0x0F'u32) or ((((qh4 shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), x2,
                              cfloat(((q4 shr 24'u32) and 0x0F'u32) or ((((qh4 shr 24'u32) shr shLo) and 1'u32) shl 4'u32)) * x3)))
          let sHi = hippoFmaf(cfloat(((q4 shr 4'u32) and 0x0F'u32) or (((qh4 shr shHi) and 1'u32) shl 4'u32)), x4,
                    hippoFmaf(cfloat(((q4 shr 12'u32) and 0x0F'u32) or ((((qh4 shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), x5,
                    hippoFmaf(cfloat(((q4 shr 20'u32) and 0x0F'u32) or ((((qh4 shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), x6,
                              cfloat((q4 shr 28'u32) or ((((qh4 shr 24'u32) shr shHi) and 1'u32) shl 4'u32)) * x7)))
          accVar = hippoFmaf(d0, sLo, hippoFmaf(-m0, xLo, hippoFmaf(d1, sHi, hippoFmaf(-m1, xHi, accVar))))
      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  template dualTileQ8_0(dstPtr: ptr cfloat, x: ptr UncheckedArray[cfloat], wData: ptr uint8,
                        blkIdx, tokBase, nTok, nCols, nRows, tid, warpId, lane: cint,
                        tileT: static int, sX: untyped) =
    let row = blkIdx * RowsPerBlock.cint + warpId
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
    let nBlocks = nCols div 32'i32
    let rowBase = int64(row) * int64(nBlocks) * 34'i64
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let nOcts = nBlocks and (not 7'i32)
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    var bi = 0'i32
    when tileT == 4:
      let loadTok = tid shr 6'i32
      let loadOff = (tid and 63'i32) * 4'i32
      let dstL = loadTok * 288'i32 + loadOff + (loadOff shr 5'i32) * 4'i32
      let xLdsOff = blkPar * 36'i32 + subOff
      while bi < nOcts:
        if loadTok < nTok:
          let xBase = (tokBase + loadTok) * nCols + bi * 32'i32
          var v0, v1, v2, v3: cfloat
          loadX4(x, xBase + loadOff, v0, v1, v2, v3)
          sX[dstL + 0'i32] = v0; sX[dstL + 1'i32] = v1; sX[dstL + 2'i32] = v2; sX[dstL + 3'i32] = v3
        hippoSyncthreads()
        if row < nRows:
          let curBlk = bi + blkPar
          let bs = rowBase + int64(curBlk) * 34'i64
          let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
          let qa = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
          let qb = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
          let w0 = dScale * cfloat(cast[int8](qa and 0xFF'u32))
          let w1 = dScale * cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32))
          let w2 = dScale * cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32))
          let w3 = dScale * cfloat(cast[int8](qa shr 24'u32))
          let w4 = dScale * cfloat(cast[int8](qb and 0xFF'u32))
          let w5 = dScale * cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32))
          let w6 = dScale * cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32))
          let w7 = dScale * cfloat(cast[int8](qb shr 24'u32))
          forTile4(nTok, a0, a1, a2, a3):
            let lb = t * 288'i32 + xLdsOff
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(sX, lb, x0, x1, x2, x3)
            loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                     hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
        hippoSyncthreads()
        bi = bi + 8'i32
    else:
      if row < nRows:
        while bi < nOcts:
          let curBlk = bi + blkPar
          let bs = rowBase + int64(curBlk) * 34'i64
          let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
          let qa = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
          let qb = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
          let w0 = dScale * cfloat(cast[int8](qa and 0xFF'u32))
          let w1 = dScale * cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32))
          let w2 = dScale * cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32))
          let w3 = dScale * cfloat(cast[int8](qa shr 24'u32))
          let w4 = dScale * cfloat(cast[int8](qb and 0xFF'u32))
          let w5 = dScale * cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32))
          let w6 = dScale * cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32))
          let w7 = dScale * cfloat(cast[int8](qb shr 24'u32))
          let xb = curBlk * 32'i32 + subOff
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + xb
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                     hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
          bi = bi + 8'i32
    if row < nRows:
      while bi < nBlocks:
        let bs = rowBase + int64(bi) * 34'i64
        let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
        let wv = dScale * cfloat(cast[int8](w[bs + 2'i64 + int64(lane)]))
        let xb = bi * 32'i32 + lane
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          accVar = hippoFmaf(wv, x[(tokBase + t) * nCols + xb], accVar)
        bi = bi + 1'i32
      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  template defineLinearDualSameTiledKernel(procName: untyped, body: untyped,
                                           tileT: static int, ldsSize: static int) =
    proc procName(dstA, dstB, xData: ptr cfloat, wA, wB: ptr uint8,
                  nCols, nRowsA, nRowsB, blkA, seqLen: cint) {.hippoGlobal.} =
      ## Zero-VGPR-overhead same-quant tiled dual-output GEMM (dstA = wA*x, dstB = wB*x).
      when ldsSize > 0:
        var sX {.hippoShared.}: array[ldsSize, cfloat]
      else:
        let sX = 0'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let isB = bx >= blkA
      let dstPtr = if isB: dstB else: dstA
      let wPtr = if isB: wB else: wA
      let localBx = if isB: bx - blkA else: bx
      let nRows = if isB: nRowsB else: nRowsA
      body(dstPtr, x, wPtr, localBx, tokBase, nTok, nCols, nRows, tid, warpId, lane, tileT, sX)

  template defineLinearDualMixedTiledKernel(procName: untyped, bodyA, bodyB: untyped,
                                            tileT: static int, ldsSize: static int) =
    proc procName(dstA, dstB, xData: ptr cfloat, wA, wB: ptr uint8,
                  nCols, nRowsA, nRowsB, blkA, seqLen: cint) {.hippoGlobal.} =
      ## Fused mixed-quant tiled dual-output GEMM (dstA = wA*x, dstB = wB*x).
      when ldsSize > 0:
        var sX {.hippoShared.}: array[ldsSize, cfloat]
      else:
        let sX = 0'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      let tokBase = cint(blockIdx.y) * tileT.cint
      let nTok = min(tileT.cint, seqLen - tokBase)
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      if bx < blkA:
        bodyA(dstA, x, wA, bx, tokBase, nTok, nCols, nRowsA, tid, warpId, lane, tileT, sX)
      else:
        bodyB(dstB, x, wB, bx - blkA, tokBase, nTok, nCols, nRowsB, tid, warpId, lane, tileT, sX)

  template dualTileBF16(dstPtr: ptr cfloat, x: ptr UncheckedArray[cfloat], wData: ptr uint8,
                        blkIdx, tokBase, nTok, nCols, nRows, tid, warpId, lane: cint,
                        tileT: static int, sX: untyped) =
    let row = blkIdx * RowsPerBlock.cint + warpId
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstPtr)
    let rowBase = int64(row) * int64(nCols) * 2'i64
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
    let nVec = nCols and (not 255'i32)
    when tileT == 4:
      let loadTok = tid shr 6'i32
      let loadOff = (tid and 63'i32) * 4'i32
      let dstL = loadTok * 256'i32 + loadOff
      let xLdsOff = lane * 8'i32
      var cBase = 0'i32
      while cBase < nVec:
        if loadTok < nTok:
          let xBase = (tokBase + loadTok) * nCols + cBase + loadOff
          var v0, v1, v2, v3: cfloat
          loadX4(x, xBase, v0, v1, v2, v3)
          sX[dstL + 0'i32] = v0; sX[dstL + 1'i32] = v1; sX[dstL + 2'i32] = v2; sX[dstL + 3'i32] = v3
        hippoSyncthreads()
        if row < nRows:
          let bo = rowBase + int64(cBase + xLdsOff) * 2'i64
          when declared(hippoLoadU64):
            let q0 = hippoLoadU64(addr w[bo]); let q1 = hippoLoadU64(addr w[bo + 8'i64])
            let u0 = uint32(q0 and 0xFFFFFFFF'u64); let u1 = uint32(q0 shr 32'u64)
            let u2 = uint32(q1 and 0xFFFFFFFF'u64); let u3 = uint32(q1 shr 32'u64)
          else:
            let u0 = hippoLoadU32(addr w[bo]); let u1 = hippoLoadU32(addr w[bo + 4'i64])
            let u2 = hippoLoadU32(addr w[bo + 8'i64]); let u3 = hippoLoadU32(addr w[bo + 12'i64])
          let w0 = cast[cfloat](u0 shl 16'u32); let w1 = cast[cfloat](u0 and 0xFFFF0000'u32)
          let w2 = cast[cfloat](u1 shl 16'u32); let w3 = cast[cfloat](u1 and 0xFFFF0000'u32)
          let w4 = cast[cfloat](u2 shl 16'u32); let w5 = cast[cfloat](u2 and 0xFFFF0000'u32)
          let w6 = cast[cfloat](u3 shl 16'u32); let w7 = cast[cfloat](u3 and 0xFFFF0000'u32)
          forTile4(nTok, a0, a1, a2, a3):
            let lb = t * 256'i32 + xLdsOff
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(sX, lb, x0, x1, x2, x3)
            loadX4(sX, lb + 4'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                     hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
        hippoSyncthreads()
        cBase = cBase + 256'i32
    else:
      if row < nRows:
        var c = lane * 8'i32
        while c < nVec:
          let bo = rowBase + int64(c) * 2'i64
          let u0 = hippoLoadU32(addr w[bo])
          let u1 = hippoLoadU32(addr w[bo + 4'i64])
          let u2 = hippoLoadU32(addr w[bo + 8'i64])
          let u3 = hippoLoadU32(addr w[bo + 12'i64])
          let w0 = cast[cfloat](u0 shl 16'u32); let w1 = cast[cfloat](u0 and 0xFFFF0000'u32)
          let w2 = cast[cfloat](u1 shl 16'u32); let w3 = cast[cfloat](u1 and 0xFFFF0000'u32)
          let w4 = cast[cfloat](u2 shl 16'u32); let w5 = cast[cfloat](u2 and 0xFFFF0000'u32)
          let w6 = cast[cfloat](u3 shl 16'u32); let w7 = cast[cfloat](u3 and 0xFFFF0000'u32)
          forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
            let tb = (tokBase + t) * nCols + c
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(x, tb, x0, x1, x2, x3)
            loadX4(x, tb + 4'i32, x4, x5, x6, x7)
            accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                     hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
          c = c + 256'i32
    if row < nRows:
      var rem = nVec + lane * 8'i32
      while rem < nCols:
        let bo = rowBase + int64(rem) * 2'i64
        let u0 = hippoLoadU32(addr w[bo])
        let u1 = hippoLoadU32(addr w[bo + 4'i64])
        let u2 = hippoLoadU32(addr w[bo + 8'i64])
        let u3 = hippoLoadU32(addr w[bo + 12'i64])
        let w0 = cast[cfloat](u0 shl 16'u32); let w1 = cast[cfloat](u0 and 0xFFFF0000'u32)
        let w2 = cast[cfloat](u1 shl 16'u32); let w3 = cast[cfloat](u1 and 0xFFFF0000'u32)
        let w4 = cast[cfloat](u2 shl 16'u32); let w5 = cast[cfloat](u2 and 0xFFFF0000'u32)
        let w6 = cast[cfloat](u3 shl 16'u32); let w7 = cast[cfloat](u3 and 0xFFFF0000'u32)
        forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
          let tb = (tokBase + t) * nCols + rem
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          loadX4(x, tb + 4'i32, x4, x5, x6, x7)
          accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                   hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
        rem = rem + 256'i32
      forTileN(tileT, nTok, a0, a1, a2, a3, a4, a5, a6, a7):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          dst[(tokBase + t) * nRows + row] = s

  defineLinearDualSameTiledKernel(linearDualBf16LargeTile4Kernel, dualTileBF16, PrefillTileT, 4 * 256)
  defineLinearDualSameTiledKernel(linearDualBf16LargeTile8Kernel, dualTileBF16, PrefillTileT8, 0)

  defineLinearDualSameTiledKernel(linearDualQ6K_Q6KTile4Kernel, dualTileQ6K, PrefillTileT, 0)

  proc linearDualQ6K_Q6KTile4_2RowKernel(dstA, dstB, xData: ptr cfloat,
                                         wAData, wBData: ptr uint8,
                                         nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
    ## Fused 2-rows-per-warp dual Q6_K Tile4 GEMM for large paired Q6_K projections (nRowsA + nRowsB >= 2048).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let useB = bx >= blocksA
    let localBx = if useB: bx - blocksA else: bx
    let nRows = if useB: nRowsB else: nRowsA
    let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= nRows:
      return
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let w = cast[ptr UncheckedArray[uint8]](if useB: wBData else: wAData)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](if useB: dstB else: dstA)
    q6kTile4_2RowBody(dst, x, w, row0, nRows, nCols, tokBase, nTok, lane)
  defineLinearDualSameTiledKernel(linearDualQ4K_Q4KTile4Kernel, dualTileQ4K, PrefillTileT, 4 * 544)
  defineLinearDualSameTiledKernel(linearDualQ5K_Q5KTile4Kernel, dualTileQ5K, PrefillTileT, 4 * 544)
  defineLinearDualSameTiledKernel(linearDualQ8_0_Q8_0Tile4Kernel, dualTileQ8_0, PrefillTileT, 4 * 288)

  template defineLinearDualSameTile4_2RowLdsKernel(procName: untyped, bodyTmpl: untyped, ldsElems: static int) =
    proc procName(dstA, dstB, xData: ptr cfloat,
                  wAData, wBData: ptr uint8,
                  nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Fused 2-rows-per-warp LDS-tiled dual Tile4 GEMM sharing sX across both rows and all <=4 tokens.
      var sX {.hippoShared.}: array[ldsElems, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      let useB = bx >= blocksA
      let localBx = if useB: bx - blocksA else: bx
      let nRows = if useB: nRowsB else: nRowsA
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      let tokBase = cint(blockIdx.y) * PrefillTileT.cint
      let nTok = min(PrefillTileT.cint, seqLen - tokBase)
      let dst = cast[ptr UncheckedArray[cfloat]](if useB: dstB else: dstA)
      let w = cast[ptr UncheckedArray[uint8]](if useB: wBData else: wAData)
      bodyTmpl(dst, cast[ptr UncheckedArray[cfloat]](xData), w, sX,
               row0, nRows, nCols, tokBase, nTok, tid, lane)

  defineLinearDualSameTile4_2RowLdsKernel(linearDualQ4K_Q4KTile4_2RowLdsKernel, q4kTile4_2RowLdsBody, 4 * 544)
  defineLinearDualSameTile4_2RowLdsKernel(linearDualQ5K_Q5KTile4_2RowLdsKernel, q5kTile4_2RowLdsBody, 4 * 544)
  defineLinearDualSameTile4_2RowLdsKernel(linearDualQ8_0_Q8_0Tile4_2RowLdsKernel, q8_0Tile4_2RowLdsBody, 4 * 288)
  defineLinearDualMixedTiledKernel(linearDualQ6K_Q4KTile4Kernel, dualTileQ6K, dualTileQ4K, PrefillTileT, 4 * 544)

  proc linearDualQ6K_Q4KTile4_2RowKernel(dstA, dstB, xData: ptr cfloat,
                                         wAData, wBData: ptr uint8,
                                         nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
    ## Fused mixed-quant Tile4 dual GEMM: 2-rows-per-warp Q6_K (blocks < blocksA) + 2-rows-per-warp LDS-tiled Q4_K (blocks >= blocksA).
    var sX {.hippoShared.}: array[4 * 544, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blocksA:
      let row0 = (bx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRowsA:
        return
      q6kTile4_2RowBody(cast[ptr UncheckedArray[cfloat]](dstA), x,
                        cast[ptr UncheckedArray[uint8]](wAData),
                        row0, nRowsA, nCols, tokBase, nTok, lane)
    else:
      let row0 = ((bx - blocksA) * RowsPerBlock.cint + warpId) * 2'i32
      q4kTile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstB), x,
                           cast[ptr UncheckedArray[uint8]](wBData),
                           sX, row0, nRowsB, nCols, tokBase, nTok, tid, lane)
  defineLinearDualMixedTiledKernel(linearDualQ8_0_Q4KTile4Kernel, dualTileQ8_0, dualTileQ4K, PrefillTileT, 4 * 544)
  defineLinearDualMixedTiledKernel(linearDualQ5K_Q4KTile4Kernel, dualTileQ5K, dualTileQ4K, PrefillTileT, 4 * 544)

  defineLinearDualSameTiledKernel(linearDualQ6K_Q6KTile8Kernel, dualTileQ6K, PrefillTileT8, 0)
  defineLinearDualSameTiledKernel(linearDualQ4K_Q4KTile8Kernel, dualTileQ4K, PrefillTileT8, 0)
  defineLinearDualSameTiledKernel(linearDualQ5K_Q5KTile8Kernel, dualTileQ5K, PrefillTileT8, 0)
  defineLinearDualSameTiledKernel(linearDualQ8_0_Q8_0Tile8Kernel, dualTileQ8_0, PrefillTileT8, 0)
  defineLinearDualMixedTiledKernel(linearDualQ6K_Q4KTile8Kernel, dualTileQ6K, dualTileQ4K, PrefillTileT8, 0)
  defineLinearDualMixedTiledKernel(linearDualQ8_0_Q4KTile8Kernel, dualTileQ8_0, dualTileQ4K, PrefillTileT8, 0)
  defineLinearDualMixedTiledKernel(linearDualQ5K_Q4KTile8Kernel, dualTileQ5K, dualTileQ4K, PrefillTileT8, 0)

when HasWmma16:
  template pipeW64x32Q4KBody(sW, sX: untyped, dstData, xData: ptr cfloat, wData: ptr uint8,
                             localBx, nCols, nRows, seqLen: cint,
                             xIsFp16: static bool = false) =
    block:
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = localBx * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64
      let bTile = int(warpN * 16'i32) * WmmaStride64
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 144'i64
      var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
      template pfHdr(bsBase: int64) =
        when declared(hippoLoadU64):
          hdr0 = hippoLoadU64Aligned(addr w[bsBase])
          hdr1 = hippoLoadU64Aligned(addr w[bsBase + 8'i64])
        else:
          hdr0 = uint64(hippoLoadU32(addr w[bsBase])) or (uint64(hippoLoadU32(addr w[bsBase + 4'i64])) shl 32'u64)
          hdr1 = uint64(hippoLoadU32(addr w[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr w[bsBase + 12'i64])) shl 32'u64)
      template pfQ(bsBase: int64, grpIdx: cint) =
        let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          q64 = hippoLoadU64Aligned(addr w[qOff])
        else:
          q64 = uint64(hippoLoadU32(addr w[qOff])) or (uint64(hippoLoadU32(addr w[qOff + 4'i64])) shl 32'u64)
      if okRow:
        pfHdr(bsCur)
        pfQ(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let grp = (kCol shr 6'i32) and 3'i32
        if okRow:
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
          let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
          let sw2 = uint32(hdr1 shr 32'u64)
          let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(grp, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let ds0H2 = wmmaPackSameHalf2Dev(dVal * cfloat(sc0))
          let md0H2 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn0)))
          let ds1H2 = wmmaPackSameHalf2Dev(dVal * cfloat(sc1))
          let md1H2 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn1)))
          template u4(qw: uint32, off: static int) =
            wmmaUnpackQ4LoHi4U64Dev(qw, ds0H2, md0H2, ds1H2, md1H2,
                                    cast[ptr uint64](addr sW[oLo + off]),
                                    cast[ptr uint64](addr sW[oLo + 32 + off]))
          u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(q64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol8)
        if xTok < seqLen:
          let xSrc = xTok * nCols + kCol + xCol8
          when xIsFp16:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr x16[xSrc], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, xSrc, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            loadX4(x, xSrc + 4'i32, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and okRow:
          if grp < 3'i32:
            pfQ(bsCur, grp + 1'i32)
          else:
            bsCur = bsCur + 144'i64
            pfHdr(bsCur)
            pfQ(bsCur, 0'i32)
        wmmaSchedBarrierDev()
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0); sk(16); sk(32); sk(48)
        hippoSyncthreads()
        kCol = nxtCol
      wmmaFinalizeAcc(acc)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < nRows:
        let tBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let gt = tBase + cint(i * 2)
          if gt < seqLen:
            dst[gt * nRows + r] = hippoWmmaGetF32(acc, i)

  template pipeW64x32Q6KBody(sW, sX: untyped, dstData, xData: ptr cfloat, wData: ptr uint8,
                             localBx, nCols, nRows, seqLen: cint,
                             xIsFp16: static bool = false) =
    block:
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = localBx * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64
      let bTile = int(warpN * 16'i32) * WmmaStride64
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 210'i64
      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template pfH(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr w[scOff])
            ql0_64 = hippoLoadU64(addr w[qlOff])
            ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr w[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
      if okRow:
        dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
        pfH(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let spRel = (kCol shr 6'i32) and 1'i32
        let hIdx = (kCol shr 7'i32) and 1'i32
        if okRow:
          let scSh = sh0 + uint32(spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = uint32(spRel * 4'i32)
          let qhSh1 = qhSh0 + 2'u32
          template u4(qlw0, qlw1, qhw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
          u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol8)
        if xTok < seqLen:
          let xSrc = xTok * nCols + kCol + xCol8
          when xIsFp16:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr x16[xSrc], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, xSrc, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            loadX4(x, xSrc + 4'i32, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and spRel == 1'i32:
          if hIdx == 0'i32:
            pfH(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
              pfH(bsCur, 0'i32)
        wmmaSchedBarrierDev()
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0); sk(16); sk(32); sk(48)
        hippoSyncthreads()
        kCol = nxtCol
      wmmaFinalizeAcc(acc)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < nRows:
        let tBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let gt = tBase + cint(i * 2)
          if gt < seqLen:
            dst[gt * nRows + r] = hippoWmmaGetF32(acc, i)

  template pipeW64x16Q4KBody(sW, sX, sRed: untyped, dstData, xData: ptr cfloat, wData: ptr uint8,
                             localBx, nCols, nRows, seqLen: cint,
                             xIsFp16: static bool = false) =
    block:
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpK = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = localBx * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 4'i32
      let xCol4 = (tid and 15'i32) * 4'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64 + int(warpK * 32'i32)
      let bTile = int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 144'i64
      var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
      template pfHdr(bsBase: int64) =
        when declared(hippoLoadU64):
          hdr0 = hippoLoadU64Aligned(addr w[bsBase])
          hdr1 = hippoLoadU64Aligned(addr w[bsBase + 8'i64])
        else:
          hdr0 = uint64(hippoLoadU32(addr w[bsBase])) or (uint64(hippoLoadU32(addr w[bsBase + 4'i64])) shl 32'u64)
          hdr1 = uint64(hippoLoadU32(addr w[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr w[bsBase + 12'i64])) shl 32'u64)
      template pfQ(bsBase: int64, grpIdx: cint) =
        let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          q64 = hippoLoadU64Aligned(addr w[qOff])
        else:
          q64 = uint64(hippoLoadU32(addr w[qOff])) or (uint64(hippoLoadU32(addr w[qOff + 4'i64])) shl 32'u64)
      if okRow:
        pfHdr(bsCur)
        pfQ(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let grp = (kCol shr 6'i32) and 3'i32
        if okRow:
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
          let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
          let sw2 = uint32(hdr1 shr 32'u64)
          let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(grp, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let ds0H2 = wmmaPackSameHalf2Dev(dVal * cfloat(sc0))
          let md0H2 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn0)))
          let ds1H2 = wmmaPackSameHalf2Dev(dVal * cfloat(sc1))
          let md1H2 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn1)))
          template u4(qw: uint32, off: static int) =
            wmmaUnpackQ4LoHi4U64Dev(qw, ds0H2, md0H2, ds1H2, md1H2,
                                    cast[ptr uint64](addr sW[oLo + off]),
                                    cast[ptr uint64](addr sW[oLo + 32 + off]))
          u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(q64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol4)
        if xTok < seqLen:
          when xIsFp16:
            cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[xTok * nCols + kCol + xCol4])[]
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, xTok * nCols + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and okRow:
          if grp < 3'i32:
            pfQ(bsCur, grp + 1'i32)
          else:
            bsCur = bsCur + 144'i64
            pfHdr(bsCur)
            pfQ(bsCur, 0'i32)
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0); sk(16)
        hippoSyncthreads()
        kCol = nxtCol
      wmmaFinalizeAcc(acc)
      let lrOut = warpM * 16'i32 + lane16
      if warpK == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpK == 0'i32:
        let r = rowBase + lrOut
        if r < nRows:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            if lt < seqLen:
              dst[lt * nRows + r] = hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]

  template pipeW64x16Q6KBody(sW, sX, sRed: untyped, dstData, xData: ptr cfloat, wData: ptr uint8,
                             localBx, nCols, nRows, seqLen: cint,
                             xIsFp16: static bool = false) =
    block:
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpK = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = localBx * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 4'i32
      let xCol4 = (tid and 15'i32) * 4'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](dstData)
      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64 + int(warpK * 32'i32)
      let bTile = int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 210'i64
      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template pfH(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr w[scOff])
            ql0_64 = hippoLoadU64(addr w[qlOff])
            ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr w[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
      if okRow:
        dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
        pfH(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let spRel = (kCol shr 6'i32) and 1'i32
        let hIdx = (kCol shr 7'i32) and 1'i32
        if okRow:
          let scSh = sh0 + uint32(spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = uint32(spRel * 4'i32)
          let qhSh1 = qhSh0 + 2'u32
          template u4(qlw0, qlw1, qhw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
          u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol4)
        if xTok < seqLen:
          when xIsFp16:
            cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[xTok * nCols + kCol + xCol4])[]
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, xTok * nCols + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and spRel == 1'i32:
          if hIdx == 0'i32:
            pfH(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
              pfH(bsCur, 0'i32)
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0); sk(16)
        hippoSyncthreads()
        kCol = nxtCol
      wmmaFinalizeAcc(acc)
      let lrOut = warpM * 16'i32 + lane16
      if warpK == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpK == 0'i32:
        let r = rowBase + lrOut
        if r < nRows:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            if lt < seqLen:
              dst[lt * nRows + r] = hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]

  template defineLinearDualPipeWKernels(suf: untyped, xF16: static bool) =
    proc `linearDualQ4K_Q4KWmma64x32PipeW suf`(dstA, dstB, xData: ptr cfloat,
                                               wAData, wBData: ptr uint8,
                                               nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Dual Q4_K+Q4_K PipeW LowReg WMMA 64x32 (seqLen 17..32, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let bx = cint(blockIdx.x)
      let useB = bx >= blocksA
      let localBx = if useB: bx - blocksA else: bx
      let dstPtr = if useB: dstB else: dstA
      let wPtr = if useB: wBData else: wAData
      let nRows = if useB: nRowsB else: nRowsA
      pipeW64x32Q4KBody(sW, sX, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearDualQ6K_Q6KWmma64x32PipeW suf`(dstA, dstB, xData: ptr cfloat,
                                               wAData, wBData: ptr uint8,
                                               nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Dual Q6_K+Q6_K PipeW LowReg WMMA 64x32 (seqLen 17..32, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let bx = cint(blockIdx.x)
      let useB = bx >= blocksA
      let localBx = if useB: bx - blocksA else: bx
      let dstPtr = if useB: dstB else: dstA
      let wPtr = if useB: wBData else: wAData
      let nRows = if useB: nRowsB else: nRowsA
      pipeW64x32Q6KBody(sW, sX, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearDualQ6K_Q4KWmma64x32PipeW suf`(dstA, dstB, xData: ptr cfloat,
                                               wAData, wBData: ptr uint8,
                                               nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Dual Q6_K+Q4_K PipeW LowReg WMMA 64x32 (seqLen 17..32, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let bx = cint(blockIdx.x)
      if bx < blocksA:
        pipeW64x32Q6KBody(sW, sX, dstA, xData, wAData, bx, nCols, nRowsA, seqLen, xF16)
      else:
        pipeW64x32Q4KBody(sW, sX, dstB, xData, wBData, bx - blocksA, nCols, nRowsB, seqLen, xF16)

    proc `linearDualQ4K_Q4KWmma64x16PipeW suf`(dstA, dstB, xData: ptr cfloat,
                                               wAData, wBData: ptr uint8,
                                               nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Dual Q4_K+Q4_K PipeW WMMA 64x16 (seqLen 5..16, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let bx = cint(blockIdx.x)
      let useB = bx >= blocksA
      let localBx = if useB: bx - blocksA else: bx
      let dstPtr = if useB: dstB else: dstA
      let wPtr = if useB: wBData else: wAData
      let nRows = if useB: nRowsB else: nRowsA
      pipeW64x16Q4KBody(sW, sX, sRed, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearDualQ6K_Q6KWmma64x16PipeW suf`(dstA, dstB, xData: ptr cfloat,
                                               wAData, wBData: ptr uint8,
                                               nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Dual Q6_K+Q6_K PipeW WMMA 64x16 (seqLen 5..16, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let bx = cint(blockIdx.x)
      let useB = bx >= blocksA
      let localBx = if useB: bx - blocksA else: bx
      let dstPtr = if useB: dstB else: dstA
      let wPtr = if useB: wBData else: wAData
      let nRows = if useB: nRowsB else: nRowsA
      pipeW64x16Q6KBody(sW, sX, sRed, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearDualQ6K_Q4KWmma64x16PipeW suf`(dstA, dstB, xData: ptr cfloat,
                                               wAData, wBData: ptr uint8,
                                               nCols, nRowsA, nRowsB, blocksA, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Dual Q6_K+Q4_K PipeW WMMA 64x16 (seqLen 5..16, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let bx = cint(blockIdx.x)
      if bx < blocksA:
        pipeW64x16Q6KBody(sW, sX, sRed, dstA, xData, wAData, bx, nCols, nRowsA, seqLen, xF16)
      else:
        pipeW64x16Q4KBody(sW, sX, sRed, dstB, xData, wBData, bx - blocksA, nCols, nRowsB, seqLen, xF16)

  defineLinearDualPipeWKernels(Kernel, false)
  defineLinearDualPipeWKernels(F16XKernel, true)


proc gpuLinearDual*(dstA, dstB, x: pointer, matA, matB: GpuQuantMatrix,
                    seqLen: int, stream: HippoStream, xIsFp16 = false) =
  ## Compute dstA = matA*x and dstB = matB*x in a single fused kernel launch for decode and small-batch tiles (optional direct FP16 x on PipeW).
  when HippoWarpSize >= 32:
    if (not xIsFp16) and seqLen >= 1 and seqLen <= 15 and matA.qType == GgmlTypeBF16 and matB.qType == GgmlTypeBF16 and
       matA.nCols == matB.nCols and matA.nCols >= 1024 and (matA.nCols and 3) == 0 and
       matA.nRows <= 1024 and matB.nRows <= 1024:
      var dA = dstA; var dB = dstB; var xPtr = x
      var wAPtr = matA.buf.devPtr; var wBPtr = matB.buf.devPtr
      var nc = matA.nCols.cint; var nrA = matA.nRows.cint; var nrB = matB.nRows.cint
      let totalRows = uint32(matA.nRows + matB.nRows)
      if seqLen == 1:
        hippoLaunchKernel(linearDualBf16SmallRowDecodeKernel, gridDim = newDim3(totalRows),
                          blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                          args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB))
      else:
        var sl = seqLen.cint
        let gridT = newDim3(totalRows, ((seqLen + PrefillTileT - 1) div PrefillTileT).uint32)
        hippoLaunchKernel(linearDualBf16SmallRowTile4Kernel, gridDim = gridT,
                          blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                          args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, sl))
      return
    if (not xIsFp16) and seqLen >= 2 and seqLen <= 8 and matA.qType == GgmlTypeBF16 and matB.qType == GgmlTypeBF16 and
       matA.nCols == matB.nCols and (matA.nCols and 7) == 0:
      var dA = dstA; var dB = dstB; var xPtr = x
      var wAPtr = matA.buf.devPtr; var wBPtr = matB.buf.devPtr
      var nc = matA.nCols.cint; var nrA = matA.nRows.cint; var nrB = matB.nRows.cint
      var bA = cint((matA.nRows + RowsPerBlock - 1) div RowsPerBlock)
      let bB = cint((matB.nRows + RowsPerBlock - 1) div RowsPerBlock)
      var sl = seqLen.cint
      let gridT = newDim3(uint32(bA + bB), 1'u32)
      let blk = linearBlockDim()
      if seqLen <= 4:
        hippoLaunchKernel(linearDualBf16LargeTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
      else:
        hippoLaunchKernel(linearDualBf16LargeTile8Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
      return
    when HasWmma16:
      when declared(wmmaFdot2Dev):
        if gpuSupportsWmma16() and ((xIsFp16 and seqLen >= 2 and seqLen <= 4) or seqLen == 4) and matA.nCols == matB.nCols and
           matA.nCols >= 1024 and (matA.nCols and 255) == 0 and
           matA.nRows >= 512 and matB.nRows >= 512 and
           matA.qType in [GgmlTypeQ4K, GgmlTypeQ6K] and matB.qType in [GgmlTypeQ4K, GgmlTypeQ6K]:
          var dA = dstA; var dB = dstB
          var mA = matA; var mB = matB
          if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ6K:
            swap(dA, dB)
            swap(mA, mB)
          var xPtr = x; var wAPtr = mA.buf.devPtr; var wBPtr = mB.buf.devPtr
          var nc = mA.nCols.cint; var nrA = mA.nRows.cint; var nrB = mB.nRows.cint
          var bA = cint(if mA.qType == GgmlTypeQ6K: (mA.nRows + 3) div 4 else: (mA.nRows + 7) div 8)
          let bB = cint(if mB.qType == GgmlTypeQ6K: (mB.nRows + 3) div 4 else: (mB.nRows + 7) div 8)
          var sl = seqLen.cint
          let grid4 = newDim3(uint32(bA + bB))
          let blk4 = newDim3(128'u32)
          if xIsFp16:
            if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ4K:
              hippoLaunchKernel(linearDualQ4K_Q4K2Row4WF16XKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            elif mA.qType == GgmlTypeQ6K and mB.qType == GgmlTypeQ6K:
              hippoLaunchKernel(linearDualQ6K_Q6K2Row4WF16XKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            else:
              hippoLaunchKernel(linearDualQ6K_Q4K2Row4WF16XKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          else:
            if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ4K:
              hippoLaunchKernel(linearDualQ4K_Q4K2Row4WKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            elif mA.qType == GgmlTypeQ6K and mB.qType == GgmlTypeQ6K:
              hippoLaunchKernel(linearDualQ6K_Q6K2Row4WKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            else:
              hippoLaunchKernel(linearDualQ6K_Q4K2Row4WKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          return
      when HippoRuntime == "CUDA":
        if gpuSupportsWmma16() and seqLen >= 5 and seqLen <= 16 and matA.nCols == matB.nCols and
           matA.nCols >= 1024 and (matA.nCols and 63) == 0 and
           matA.nRows >= 512 and matB.nRows >= 512 and
           matA.qType == GgmlTypeQ8_0 and matB.qType == GgmlTypeQ8_0:
          var dA = dstA; var dB = dstB; var xPtr = x
          var wAPtr = matA.buf.devPtr; var wBPtr = matB.buf.devPtr
          var nc = matA.nCols.cint; var nrA = matA.nRows.cint; var nrB = matB.nRows.cint
          var bA = cint((matA.nRows + 15) div 16)
          let bB = cint((matB.nRows + 15) div 16)
          var sl = seqLen.cint
          let gridW = newDim3(uint32(bA + bB), 1'u32)
          if xIsFp16:
            hippoLaunchKernel(linearDualQ8_0Wmma16x16Bk64F16XKernel, gridDim = gridW, blockDim = newDim3(64'u32), stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          else:
            hippoLaunchKernel(linearDualQ8_0Wmma16x16Bk64Kernel, gridDim = gridW, blockDim = newDim3(64'u32), stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          return
      if ((gpuSupportsSmallWmma16() and seqLen >= 4) or (gpuSupportsWmma16() and seqLen >= 9)) and seqLen <= 32 and matA.nCols == matB.nCols and
         matA.nCols >= 1024 and (matA.nCols and 255) == 0 and
         matA.nRows >= 512 and matB.nRows >= 512 and
         matA.qType in [GgmlTypeQ4K, GgmlTypeQ6K] and matB.qType in [GgmlTypeQ4K, GgmlTypeQ6K]:
        var dA = dstA; var dB = dstB
        var mA = matA; var mB = matB
        if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ6K:
          swap(dA, dB)
          swap(mA, mB)
        var xPtr = x; var wAPtr = mA.buf.devPtr; var wBPtr = mB.buf.devPtr
        var nc = mA.nCols.cint; var nrA = mA.nRows.cint; var nrB = mB.nRows.cint
        var bA = cint((mA.nRows + 63) div 64)
        let bB = cint((mB.nRows + 63) div 64)
        var sl = seqLen.cint
        let gridW = newDim3(uint32(bA + bB), 1'u32)
        let blkW = newDim3(256'u32)
        if seqLen <= 16:
          if xIsFp16:
            if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ4K:
              hippoLaunchKernel(linearDualQ4K_Q4KWmma64x16PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            elif mA.qType == GgmlTypeQ6K and mB.qType == GgmlTypeQ6K:
              hippoLaunchKernel(linearDualQ6K_Q6KWmma64x16PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            else:
              hippoLaunchKernel(linearDualQ6K_Q4KWmma64x16PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          else:
            if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ4K:
              hippoLaunchKernel(linearDualQ4K_Q4KWmma64x16PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            elif mA.qType == GgmlTypeQ6K and mB.qType == GgmlTypeQ6K:
              hippoLaunchKernel(linearDualQ6K_Q6KWmma64x16PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            else:
              hippoLaunchKernel(linearDualQ6K_Q4KWmma64x16PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        else:
          if xIsFp16:
            if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ4K:
              hippoLaunchKernel(linearDualQ4K_Q4KWmma64x32PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            elif mA.qType == GgmlTypeQ6K and mB.qType == GgmlTypeQ6K:
              hippoLaunchKernel(linearDualQ6K_Q6KWmma64x32PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            else:
              hippoLaunchKernel(linearDualQ6K_Q4KWmma64x32PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          else:
            if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ4K:
              hippoLaunchKernel(linearDualQ4K_Q4KWmma64x32PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            elif mA.qType == GgmlTypeQ6K and mB.qType == GgmlTypeQ6K:
              hippoLaunchKernel(linearDualQ6K_Q6KWmma64x32PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
            else:
              hippoLaunchKernel(linearDualQ6K_Q4KWmma64x32PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        return
    if (not xIsFp16) and seqLen >= 1 and seqLen <= 8 and matA.nCols == matB.nCols and
       (matA.nCols and 255) == 0 and matA.nRows > 260 and matB.nRows > 260:
      var dA = dstA; var dB = dstB
      var mA = matA; var mB = matB
      if (mA.qType == GgmlTypeQ4K and mB.qType in [GgmlTypeQ6K, GgmlTypeQ8_0, GgmlTypeQ5K]):
        swap(dA, dB)
        swap(mA, mB)
      let qA = mA.qType
      let qB = mB.qType
      let supported =
        (qA == GgmlTypeQ6K and qB == GgmlTypeQ4K) or
        (qA == GgmlTypeQ6K and qB == GgmlTypeQ6K) or
        (qA == GgmlTypeQ4K and qB == GgmlTypeQ4K) or
        (qA == GgmlTypeQ5K and qB == GgmlTypeQ5K) or
        (qA == GgmlTypeQ8_0 and qB == GgmlTypeQ8_0) or
        (qA == GgmlTypeQ8_0 and qB == GgmlTypeQ4K) or
        (qA == GgmlTypeQ5K and qB == GgmlTypeQ4K)
      if supported:
        let blk = linearBlockDim()
        var xPtr = x; var wAPtr = mA.buf.devPtr; var wBPtr = mB.buf.devPtr
        var nc = mA.nCols.cint; var nrA = mA.nRows.cint; var nrB = mB.nRows.cint
        if seqLen == 1:
          let useQ6_2R = mA.nRows + mB.nRows >= 2048
          let rpbA = if qA in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ8_0] or (qA == GgmlTypeQ6K and useQ6_2R):
                       RowsPerBlock * 2
                     else:
                       RowsPerBlock
          let rpbB = if qB in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ8_0] or (qB == GgmlTypeQ6K and useQ6_2R):
                       RowsPerBlock * 2
                     else:
                       RowsPerBlock
          var bA = cint((mA.nRows + rpbA - 1) div rpbA)
          let bB = cint((mB.nRows + rpbB - 1) div rpbB)
          let grid1 = newDim3(uint32(bA + bB))
          if qA == GgmlTypeQ6K and qB == GgmlTypeQ4K:
            if useQ6_2R:
              hippoLaunchKernel(linearDualQ6K_Q4KDecode2RowKernel, gridDim = grid1, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
            else:
              hippoLaunchKernel(linearDualQ6K_Q4KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
          elif qA == GgmlTypeQ6K and qB == GgmlTypeQ6K:
            if useQ6_2R:
              hippoLaunchKernel(linearDualQ6K_Q6KDecode2RowKernel, gridDim = grid1, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
            else:
              hippoLaunchKernel(linearDualQ6K_Q6KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
          elif qA == GgmlTypeQ4K and qB == GgmlTypeQ4K:
            hippoLaunchKernel(linearDualQ4K_Q4KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
          elif qA == GgmlTypeQ5K and qB == GgmlTypeQ5K:
            hippoLaunchKernel(linearDualQ5K_Q5KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
          elif qA == GgmlTypeQ8_0 and qB == GgmlTypeQ8_0:
            hippoLaunchKernel(linearDualQ8_0_Q8_0DecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
          elif qA == GgmlTypeQ8_0 and qB == GgmlTypeQ4K:
            hippoLaunchKernel(linearDualQ8_0_Q4KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
          else:
            hippoLaunchKernel(linearDualQ5K_Q4KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA))
          return
        var bA = cint((mA.nRows + RowsPerBlock - 1) div RowsPerBlock)
        let bB = cint((mB.nRows + RowsPerBlock - 1) div RowsPerBlock)
        var sl = seqLen.cint
        let gridT = newDim3(uint32(bA + bB), 1'u32)
        if seqLen <= 4:
          if qA == GgmlTypeQ6K and qB == GgmlTypeQ4K:
            if mA.nRows >= 2048 and (mA.nCols and 511) == 0:
              var bA2 = cint((mA.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let bB2 = cint((mB.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let gridT2 = newDim3(uint32(bA2 + bB2), 1'u32)
              hippoLaunchKernel(linearDualQ6K_Q4KTile4_2RowKernel, gridDim = gridT2, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA2, sl))
            else:
              hippoLaunchKernel(linearDualQ6K_Q4KTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          elif qA == GgmlTypeQ6K and qB == GgmlTypeQ6K:
            if mA.nRows + mB.nRows >= 2048:
              var bA2 = cint((mA.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let bB2 = cint((mB.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let gridT2 = newDim3(uint32(bA2 + bB2), 1'u32)
              hippoLaunchKernel(linearDualQ6K_Q6KTile4_2RowKernel, gridDim = gridT2, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA2, sl))
            else:
              hippoLaunchKernel(linearDualQ6K_Q6KTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          elif qA == GgmlTypeQ4K and qB == GgmlTypeQ4K:
            if mA.nRows + mB.nRows >= 2048 and (mA.nCols and 511) == 0:
              var bA2 = cint((mA.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let bB2 = cint((mB.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let gridT2 = newDim3(uint32(bA2 + bB2), 1'u32)
              hippoLaunchKernel(linearDualQ4K_Q4KTile4_2RowLdsKernel, gridDim = gridT2, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA2, sl))
            else:
              hippoLaunchKernel(linearDualQ4K_Q4KTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          elif qA == GgmlTypeQ5K and qB == GgmlTypeQ5K:
            if mA.nRows + mB.nRows >= 2048 and (mA.nCols and 511) == 0:
              var bA2 = cint((mA.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let bB2 = cint((mB.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let gridT2 = newDim3(uint32(bA2 + bB2), 1'u32)
              hippoLaunchKernel(linearDualQ5K_Q5KTile4_2RowLdsKernel, gridDim = gridT2, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA2, sl))
            else:
              hippoLaunchKernel(linearDualQ5K_Q5KTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          elif qA == GgmlTypeQ8_0 and qB == GgmlTypeQ8_0:
            if mA.nRows + mB.nRows >= 2048 and (mA.nCols and 255) == 0:
              var bA2 = cint((mA.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let bB2 = cint((mB.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2))
              let gridT2 = newDim3(uint32(bA2 + bB2), 1'u32)
              hippoLaunchKernel(linearDualQ8_0_Q8_0Tile4_2RowLdsKernel, gridDim = gridT2, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA2, sl))
            else:
              hippoLaunchKernel(linearDualQ8_0_Q8_0Tile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                                args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          elif qA == GgmlTypeQ8_0 and qB == GgmlTypeQ4K:
            hippoLaunchKernel(linearDualQ8_0_Q4KTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          else:
            hippoLaunchKernel(linearDualQ5K_Q4KTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
          return
        if qA == GgmlTypeQ6K and qB == GgmlTypeQ4K:
          hippoLaunchKernel(linearDualQ6K_Q4KTile8Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        elif qA == GgmlTypeQ6K and qB == GgmlTypeQ6K:
          hippoLaunchKernel(linearDualQ6K_Q6KTile8Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        elif qA == GgmlTypeQ4K and qB == GgmlTypeQ4K:
          hippoLaunchKernel(linearDualQ4K_Q4KTile8Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        elif qA == GgmlTypeQ5K and qB == GgmlTypeQ5K:
          hippoLaunchKernel(linearDualQ5K_Q5KTile8Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        elif qA == GgmlTypeQ8_0 and qB == GgmlTypeQ8_0:
          hippoLaunchKernel(linearDualQ8_0_Q8_0Tile8Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        elif qA == GgmlTypeQ8_0 and qB == GgmlTypeQ4K:
          hippoLaunchKernel(linearDualQ8_0_Q4KTile8Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        else:
          hippoLaunchKernel(linearDualQ5K_Q4KTile8Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, xPtr, wAPtr, wBPtr, nc, nrA, nrB, bA, sl))
        return
  gpuLinear(dstA, x, matA, seqLen, stream, xIsFp16 = xIsFp16)
  gpuLinear(dstB, x, matB, seqLen, stream, xIsFp16 = xIsFp16)

# ---------------------------------------------------------------------------
# Fused Triple-Output Quantized Linear (FullAttn wq + wk + wv in 1 launch)
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  proc linearTripleQ6KDecode2RowKernel(dstA, dstB, dstC, xData: ptr cfloat,
                                       wA, wB, wC: ptr uint8,
                                       nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB: cint) {.hippoGlobal.} =
    ## Fused single-token 2-row Q6_K triple GEMV (wq+wk+wv).
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let xRow = cast[ptr UncheckedArray[cfloat]](xData)
    let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
    let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
    let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
    let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
    dualDecodeQ6K2Row(dstPtr, xRow, wPtr, localBx, nCols, nRows, warpId, lane)

  proc linearTripleQ8_0Decode2RowKernel(dstA, dstB, dstC, xData: ptr cfloat,
                                        wA, wB, wC: ptr uint8,
                                        nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB: cint) {.hippoGlobal.} =
    ## Fused single-token 2-row Q8_0 triple GEMV (wq+wk+wv for UD-Q4_K_XL).
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let xRow = cast[ptr UncheckedArray[cfloat]](xData)
    let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
    let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
    let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
    let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
    dualDecodeQ8_0(dstPtr, xRow, wPtr, localBx, nCols, nRows, warpId, lane)

  proc linearTripleQ4K_Q6K_Q6KDecode2RowKernel(dstA, dstB, dstC, xData: ptr cfloat,
                                               wA, wB, wC: ptr uint8,
                                               nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB: cint) {.hippoGlobal.} =
    ## Fused single-token 2-row Q4_K + Q6_K + Q6_K triple GEMV (wq+wk+wv for racha Q4_K_XL).
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let xRow = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkA:
      dualDecodeQ4K(dstA, xRow, wA, bx, nCols, nRowsA, warpId, lane)
    else:
      let isC = bx >= blkAB
      let dstPtr = if isC: dstC else: dstB
      let wPtr = if isC: wC else: wB
      let localBx = if isC: bx - blkAB else: bx - blkA
      let nRows = if isC: nRowsC else: nRowsB
      dualDecodeQ6K2Row(dstPtr, xRow, wPtr, localBx, nCols, nRows, warpId, lane)

  proc linearTripleQ6KTile4_2RowKernel(dstA, dstB, dstC, xData: ptr cfloat,
                                       wA, wB, wC: ptr uint8,
                                       nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
    ## Fused Tile4 2-row Q6_K triple GEMM (wq+wk+wv at seqLen=2..4).
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
    let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
    let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
    let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
    let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= nRows:
      return
    q6kTile4_2RowBody(cast[ptr UncheckedArray[cfloat]](dstPtr),
                      cast[ptr UncheckedArray[cfloat]](xData),
                      cast[ptr UncheckedArray[uint8]](wPtr),
                      row0, nRows, nCols, tokBase, nTok, lane)

  proc linearTripleQ8_0Tile4_2RowLdsKernel(dstA, dstB, dstC, xData: ptr cfloat,
                                           wA, wB, wC: ptr uint8,
                                           nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
    ## Fused Tile4 2-row LDS-tiled Q8_0 triple GEMM (wq+wk+wv for UD-Q4_K_XL at seqLen=2..4).
    var sX {.hippoShared.}: array[4 * 288, cfloat]
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
    let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
    let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
    let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
    let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
    q8_0Tile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstPtr),
                          cast[ptr UncheckedArray[cfloat]](xData),
                          cast[ptr UncheckedArray[uint8]](wPtr),
                          sX, row0, nRows, nCols, tokBase, nTok, tid, lane)

  proc linearTripleQ4K_Q6K_Q6KTile4_2RowKernel(dstA, dstB, dstC, xData: ptr cfloat,
                                               wA, wB, wC: ptr uint8,
                                               nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
    ## Fused Tile4 2-row Q4_K (LDS) + Q6_K + Q6_K triple GEMM (wq+wk+wv for racha Q4_K_XL at seqLen=2..4).
    var sX {.hippoShared.}: array[4 * 544, cfloat]
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkA:
      let row0 = (bx * RowsPerBlock.cint + warpId) * 2'i32
      q4kTile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstA), x,
                           cast[ptr UncheckedArray[uint8]](wA),
                           sX, row0, nRowsA, nCols, tokBase, nTok, tid, lane)
    else:
      let isC = bx >= blkAB
      let dstPtr = if isC: dstC else: dstB
      let wPtr = if isC: wC else: wB
      let localBx = if isC: bx - blkAB else: bx - blkA
      let nRows = if isC: nRowsC else: nRowsB
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows:
        return
      q6kTile4_2RowBody(cast[ptr UncheckedArray[cfloat]](dstPtr), x,
                        cast[ptr UncheckedArray[uint8]](wPtr),
                        row0, nRows, nCols, tokBase, nTok, lane)

when HasWmma16:
  template defineLinearTriplePipeWKernels(suf: untyped, xF16: static bool) =
    proc `linearTripleQ4KWmma64x32PipeW suf`(dstA, dstB, dstC, xData: ptr cfloat,
                                             wA, wB, wC: ptr uint8,
                                             nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Triple Q4_K PipeW LowReg WMMA 64x32 (wq+wk+wv at seqLen 17..32, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let bx = cint(blockIdx.x)
      let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
      let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
      let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
      let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
      pipeW64x32Q4KBody(sW, sX, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearTripleQ6KWmma64x32PipeW suf`(dstA, dstB, dstC, xData: ptr cfloat,
                                             wA, wB, wC: ptr uint8,
                                             nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Triple Q6_K PipeW LowReg WMMA 64x32 (wq+wk+wv at seqLen 17..32, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let bx = cint(blockIdx.x)
      let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
      let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
      let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
      let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
      pipeW64x32Q6KBody(sW, sX, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearTripleQ4K_Q6K_Q6KWmma64x32PipeW suf`(dstA, dstB, dstC, xData: ptr cfloat,
                                                     wA, wB, wC: ptr uint8,
                                                     nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Triple Q4_K+Q6_K+Q6_K PipeW LowReg WMMA 64x32 (wq+wk+wv at seqLen 17..32, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      let bx = cint(blockIdx.x)
      if bx < blkA:
        pipeW64x32Q4KBody(sW, sX, dstA, xData, wA, bx, nCols, nRowsA, seqLen, xF16)
      else:
        let isC = bx >= blkAB
        let dstPtr = if isC: dstC else: dstB
        let wPtr = if isC: wC else: wB
        let localBx = if isC: bx - blkAB else: bx - blkA
        let nRows = if isC: nRowsC else: nRowsB
        pipeW64x32Q6KBody(sW, sX, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearTripleQ4KWmma64x16PipeW suf`(dstA, dstB, dstC, xData: ptr cfloat,
                                             wA, wB, wC: ptr uint8,
                                             nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Triple Q4_K PipeW WMMA 64x16 (wq+wk+wv at seqLen 5..16, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let bx = cint(blockIdx.x)
      let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
      let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
      let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
      let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
      pipeW64x16Q4KBody(sW, sX, sRed, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearTripleQ6KWmma64x16PipeW suf`(dstA, dstB, dstC, xData: ptr cfloat,
                                             wA, wB, wC: ptr uint8,
                                             nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Triple Q6_K PipeW WMMA 64x16 (wq+wk+wv at seqLen 5..16, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let bx = cint(blockIdx.x)
      let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
      let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
      let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
      let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
      pipeW64x16Q6KBody(sW, sX, sRed, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

    proc `linearTripleQ4K_Q6K_Q6KWmma64x16PipeW suf`(dstA, dstB, dstC, xData: ptr cfloat,
                                                     wA, wB, wC: ptr uint8,
                                                     nCols, nRowsA, nRowsB, nRowsC, blkA, blkAB, seqLen: cint) {.hippoGlobal.} =
      ## Opt #126/#131: Fused Triple Q4_K+Q6_K+Q6_K PipeW WMMA 64x16 (wq+wk+wv at seqLen 5..16, F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let bx = cint(blockIdx.x)
      if bx < blkA:
        pipeW64x16Q4KBody(sW, sX, sRed, dstA, xData, wA, bx, nCols, nRowsA, seqLen, xF16)
      else:
        let isC = bx >= blkAB
        let dstPtr = if isC: dstC else: dstB
        let wPtr = if isC: wC else: wB
        let localBx = if isC: bx - blkAB else: bx - blkA
        let nRows = if isC: nRowsC else: nRowsB
        pipeW64x16Q6KBody(sW, sX, sRed, dstPtr, xData, wPtr, localBx, nCols, nRows, seqLen, xF16)

  defineLinearTriplePipeWKernels(Kernel, false)
  defineLinearTriplePipeWKernels(F16XKernel, true)

proc gpuLinearTriple*(dstA, dstB, dstC, x: pointer, matA, matB, matC: GpuQuantMatrix,
                      seqLen: int, stream: HippoStream, xIsFp16 = false) =
  ## Compute dstA = matA*x, dstB = matB*x, dstC = matC*x in a single launch for FullAttn wq+wk+wv (optional direct FP16 x on PipeW).
  when HippoWarpSize >= 32:
    when HasWmma16:
      when declared(wmmaFdot2Dev):
        if gpuSupportsWmma16() and ((xIsFp16 and seqLen >= 2 and seqLen <= 4) or seqLen == 4) and matA.nCols == matB.nCols and matA.nCols == matC.nCols and
           matA.nCols >= 1024 and (matA.nCols and 255) == 0 and
           matA.nRows >= 512 and matB.nRows >= 512 and matC.nRows >= 512:
          let qA = matA.qType; let qB = matB.qType; let qC = matC.qType
          let isQ4 = qA == GgmlTypeQ4K and qB == GgmlTypeQ4K and qC == GgmlTypeQ4K
          let isQ6 = qA == GgmlTypeQ6K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K
          let isQ466 = qA == GgmlTypeQ4K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K
          if isQ4 or isQ6 or isQ466:
            var dA = dstA; var dB = dstB; var dC = dstC; var xPtr = x
            var wA = matA.buf.devPtr; var wB = matB.buf.devPtr; var wC = matC.buf.devPtr
            var nc = matA.nCols.cint; var nrA = matA.nRows.cint; var nrB = matB.nRows.cint; var nrC = matC.nRows.cint
            var bA = cint(if qA == GgmlTypeQ6K: (matA.nRows + 3) div 4 else: (matA.nRows + 7) div 8)
            let bB = cint(if qB == GgmlTypeQ6K: (matB.nRows + 3) div 4 else: (matB.nRows + 7) div 8)
            let bC = cint(if qC == GgmlTypeQ6K: (matC.nRows + 3) div 4 else: (matC.nRows + 7) div 8)
            var bAB = bA + bB
            var sl = seqLen.cint
            let grid4 = newDim3(uint32(bAB + bC))
            let blk4 = newDim3(128'u32)
            if xIsFp16:
              if isQ4:
                hippoLaunchKernel(linearTripleQ4K2Row4WF16XKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              elif isQ6:
                hippoLaunchKernel(linearTripleQ6K2Row4WF16XKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              else:
                hippoLaunchKernel(linearTripleQ4K_Q6K_Q6K2Row4WF16XKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
            else:
              if isQ4:
                hippoLaunchKernel(linearTripleQ4K2Row4WKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              elif isQ6:
                hippoLaunchKernel(linearTripleQ6K2Row4WKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              else:
                hippoLaunchKernel(linearTripleQ4K_Q6K_Q6K2Row4WKernel, gridDim = grid4, blockDim = blk4, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
            return
      when HippoRuntime == "CUDA":
        if gpuSupportsWmma16() and seqLen >= 5 and seqLen <= 16 and matA.nCols == matB.nCols and matA.nCols == matC.nCols and
           matA.nCols >= 1024 and (matA.nCols and 63) == 0 and
           matA.nRows >= 512 and matB.nRows >= 512 and matC.nRows >= 512 and
           matA.qType == GgmlTypeQ8_0 and matB.qType == GgmlTypeQ8_0 and matC.qType == GgmlTypeQ8_0:
          var dA = dstA; var dB = dstB; var dC = dstC; var xPtr = x
          var wA = matA.buf.devPtr; var wB = matB.buf.devPtr; var wC = matC.buf.devPtr
          var nc = matA.nCols.cint; var nrA = matA.nRows.cint; var nrB = matB.nRows.cint; var nrC = matC.nRows.cint
          var bA = cint((matA.nRows + 15) div 16)
          let bB = cint((matB.nRows + 15) div 16)
          let bC = cint((matC.nRows + 15) div 16)
          var bAB = bA + bB
          var sl = seqLen.cint
          let gridW = newDim3(uint32(bAB + bC), 1'u32)
          if xIsFp16:
            hippoLaunchKernel(linearTripleQ8_0Wmma16x16Bk64F16XKernel, gridDim = gridW, blockDim = newDim3(64'u32), stream = stream,
                              args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
          else:
            hippoLaunchKernel(linearTripleQ8_0Wmma16x16Bk64Kernel, gridDim = gridW, blockDim = newDim3(64'u32), stream = stream,
                              args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
          return
      if ((gpuSupportsSmallWmma16() and seqLen >= 4) or (gpuSupportsWmma16() and seqLen >= 9)) and seqLen <= 32 and matA.nCols == matB.nCols and matA.nCols == matC.nCols and
         matA.nCols >= 1024 and (matA.nCols and 255) == 0 and
         matA.nRows >= 512 and matB.nRows >= 512 and matC.nRows >= 512:
        let qA = matA.qType; let qB = matB.qType; let qC = matC.qType
        let isQ4 = qA == GgmlTypeQ4K and qB == GgmlTypeQ4K and qC == GgmlTypeQ4K
        let isQ6 = qA == GgmlTypeQ6K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K
        let isQ466 = qA == GgmlTypeQ4K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K
        if isQ4 or isQ6 or isQ466:
          var dA = dstA; var dB = dstB; var dC = dstC; var xPtr = x
          var wA = matA.buf.devPtr; var wB = matB.buf.devPtr; var wC = matC.buf.devPtr
          var nc = matA.nCols.cint; var nrA = matA.nRows.cint; var nrB = matB.nRows.cint; var nrC = matC.nRows.cint
          var bA = cint((matA.nRows + 63) div 64)
          let bB = cint((matB.nRows + 63) div 64)
          let bC = cint((matC.nRows + 63) div 64)
          var bAB = bA + bB
          var sl = seqLen.cint
          let gridW = newDim3(uint32(bAB + bC), 1'u32)
          let blkW = newDim3(256'u32)
          if seqLen <= 16:
            if xIsFp16:
              if isQ4:
                hippoLaunchKernel(linearTripleQ4KWmma64x16PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              elif isQ6:
                hippoLaunchKernel(linearTripleQ6KWmma64x16PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              else:
                hippoLaunchKernel(linearTripleQ4K_Q6K_Q6KWmma64x16PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
            else:
              if isQ4:
                hippoLaunchKernel(linearTripleQ4KWmma64x16PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              elif isQ6:
                hippoLaunchKernel(linearTripleQ6KWmma64x16PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              else:
                hippoLaunchKernel(linearTripleQ4K_Q6K_Q6KWmma64x16PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
          else:
            if xIsFp16:
              if isQ4:
                hippoLaunchKernel(linearTripleQ4KWmma64x32PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              elif isQ6:
                hippoLaunchKernel(linearTripleQ6KWmma64x32PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              else:
                hippoLaunchKernel(linearTripleQ4K_Q6K_Q6KWmma64x32PipeWF16XKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
            else:
              if isQ4:
                hippoLaunchKernel(linearTripleQ4KWmma64x32PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              elif isQ6:
                hippoLaunchKernel(linearTripleQ6KWmma64x32PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
              else:
                hippoLaunchKernel(linearTripleQ4K_Q6K_Q6KWmma64x32PipeWKernel, gridDim = gridW, blockDim = blkW, stream = stream,
                                  args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
          return
    if (not xIsFp16) and seqLen >= 1 and seqLen <= 4 and matA.nCols == matB.nCols and matA.nCols == matC.nCols and
       (matA.nCols and 511) == 0 and matA.nRows >= 2048 and matB.nRows > 260 and matC.nRows > 260:
      let qA = matA.qType; let qB = matB.qType; let qC = matC.qType
      let isQ6 = qA == GgmlTypeQ6K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K
      let isQ8 = qA == GgmlTypeQ8_0 and qB == GgmlTypeQ8_0 and qC == GgmlTypeQ8_0
      let isQ466 = qA == GgmlTypeQ4K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K
      if isQ6 or isQ8 or isQ466:
        let blk = linearBlockDim()
        var dA = dstA; var dB = dstB; var dC = dstC; var xPtr = x
        var wA = matA.buf.devPtr; var wB = matB.buf.devPtr; var wC = matC.buf.devPtr
        var nc = matA.nCols.cint; var nrA = matA.nRows.cint; var nrB = matB.nRows.cint; var nrC = matC.nRows.cint
        let rpb = RowsPerBlock * 2
        var bA = cint((matA.nRows + rpb - 1) div rpb)
        let bB = cint((matB.nRows + rpb - 1) div rpb)
        let bC = cint((matC.nRows + rpb - 1) div rpb)
        var bAB = bA + bB
        if seqLen == 1:
          let grid1 = newDim3(uint32(bAB + bC))
          if isQ6:
            hippoLaunchKernel(linearTripleQ6KDecode2RowKernel, gridDim = grid1, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB))
          elif isQ8:
            hippoLaunchKernel(linearTripleQ8_0Decode2RowKernel, gridDim = grid1, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB))
          else:
            hippoLaunchKernel(linearTripleQ4K_Q6K_Q6KDecode2RowKernel, gridDim = grid1, blockDim = blk, stream = stream,
                              args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB))
          return
        var sl = seqLen.cint
        let gridT = newDim3(uint32(bAB + bC), 1'u32)
        if isQ6:
          hippoLaunchKernel(linearTripleQ6KTile4_2RowKernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
        elif isQ8:
          hippoLaunchKernel(linearTripleQ8_0Tile4_2RowLdsKernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
        else:
          hippoLaunchKernel(linearTripleQ4K_Q6K_Q6KTile4_2RowKernel, gridDim = gridT, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, dC, xPtr, wA, wB, wC, nc, nrA, nrB, nrC, bA, bAB, sl))
        return
  gpuLinear(dstA, x, matA, seqLen, stream, xIsFp16 = xIsFp16)
  gpuLinearDual(dstB, dstC, x, matB, matC, seqLen, stream, xIsFp16 = xIsFp16)

# ---------------------------------------------------------------------------
# Opt #67: Horizontal block-append DeltaNet (wqkv + ssmGate) + ssmBetaAlpha fusion.
# Appends ceil(nVHeads / 8) blocks (4 blocks for 32 heads) onto the existing
# Dual/Single projection grid with zero atomics and zero extra barriers.
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  template emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA: ptr cfloat,
                                   h, tok, nVHeads: cint, bRaw, aRaw: cfloat) =
    let outIdx = tok * nVHeads + h
    let xGate = aRaw + cast[ptr UncheckedArray[cfloat]](dtBias)[h]
    let sp = if xGate > 20.0'f32: xGate else: hippoLog(1.0'f32 + hippoExpf(xGate))
    cast[ptr UncheckedArray[cfloat]](gateOut)[outIdx] = cast[ptr UncheckedArray[cfloat]](ssmA)[h] * sp
    cast[ptr UncheckedArray[cfloat]](betaOut)[outIdx] = 1.0'f32 / (1.0'f32 + hippoExpf(-bRaw))

  template betaAlphaQ8_0DecodeWarp(gateOut, betaOut: ptr cfloat, xRow: ptr UncheckedArray[cfloat],
                                   wBetaData, wAlphaData: ptr uint8, dtBias, ssmA: ptr cfloat,
                                   h, nCols, nVHeads, isSplit, lane: cint) =
    if h < nVHeads:
      let wB = cast[ptr UncheckedArray[uint8]](wBetaData)
      let wA = cast[ptr UncheckedArray[uint8]](if isSplit != 0'i32: wAlphaData else: wBetaData)
      let nBlocks = nCols div 32'i32
      let rowStride = int64(nBlocks) * 34'i64
      let rbB = int64(h) * rowStride
      let rbA = int64(if isSplit != 0'i32: h else: h + nVHeads) * rowStride
      let blkPar = lane shr 2'i32
      let subOff = (lane and 3'i32) * 8'i32
      var accB = 0.0'f32
      var accA = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx + 7'i32 < nBlocks:
        let curBlk = blkIdx + blkPar
        let offB = int64(curBlk) * 34'i64
        let xb = curBlk * 32'i32 + subOff
        var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
        loadX4(xRow, xb, x0, x1, x2, x3)
        loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
        template doQ8(wPtr: ptr UncheckedArray[uint8], bs: int64, acc: var cfloat) =
          let d = hippoHalfToFloat(uint16(wPtr[bs]) or (uint16(wPtr[bs + 1'i64]) shl 8))
          when declared(hippoLoadU64):
            let q64 = hippoLoadU64(addr wPtr[bs + 2'i64 + int64(subOff)])
            let qa = uint32(q64 and 0xFFFFFFFF'u64)
            let qb = uint32(q64 shr 32'u64)
          else:
            let qa = hippoLoadU32(addr wPtr[bs + 2'i64 + int64(subOff)])
            let qb = hippoLoadU32(addr wPtr[bs + 6'i64 + int64(subOff)])
          let dot = hippoFmaf(cfloat(cast[int8](qa and 0xFF'u32)), x0,
                    hippoFmaf(cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32)), x1,
                    hippoFmaf(cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32)), x2,
                    hippoFmaf(cfloat(cast[int8](qa shr 24'u32)), x3,
                    hippoFmaf(cfloat(cast[int8](qb and 0xFF'u32)), x4,
                    hippoFmaf(cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32)), x5,
                    hippoFmaf(cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32)), x6,
                              cfloat(cast[int8](qb shr 24'u32)) * x7)))))))
          acc = hippoFmaf(d, dot, acc)
        doQ8(wB, rbB + offB, accB)
        doQ8(wA, rbA + offB, accA)
        blkIdx = blkIdx + 8'i32
      let bRaw = warpReduceSum(accB)
      let aRaw = warpReduceSum(accA)
      if lane == 0'i32:
        emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, 0'i32, nVHeads, bRaw, aRaw)

  template betaAlphaQ6KDecodeWarp(gateOut, betaOut: ptr cfloat, xRow: ptr UncheckedArray[cfloat],
                                  wBetaData, wAlphaData: ptr uint8, dtBias, ssmA: ptr cfloat,
                                  h, nCols, nVHeads, isSplit, lane: cint) =
    if h < nVHeads:
      let wB = cast[ptr UncheckedArray[uint8]](wBetaData)
      let wA = cast[ptr UncheckedArray[uint8]](if isSplit != 0'i32: wAlphaData else: wBetaData)
      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 210'i64
      let rbB = int64(h) * rowStride
      let rbA = int64(if isSplit != 0'i32: h else: h + nVHeads) * rowStride
      var accB = 0.0'f32
      var accA = 0.0'f32
      q6kDualRowDot(wB, wA, xRow, rbB, rbA, nBlocks, lane, 32'i32, accB, accA)
      let bRaw = warpReduceSum(accB)
      let aRaw = warpReduceSum(accA)
      if lane == 0'i32:
        emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, 0'i32, nVHeads, bRaw, aRaw)

  template betaAlphaQ8_0Tile4Body(sX: untyped, gateOut, betaOut: ptr cfloat, xArr: ptr UncheckedArray[cfloat],
                                  wBetaData, wAlphaData: ptr uint8, dtBias, ssmA: ptr cfloat,
                                  h, nCols, nVHeads, isSplit, tokBase, nTok, tid, lane: cint) =
    let wB = cast[ptr UncheckedArray[uint8]](wBetaData)
    let wA = cast[ptr UncheckedArray[uint8]](if isSplit != 0'i32: wAlphaData else: wBetaData)
    let nBlocksQ8 = nCols div 32'i32
    let rowStride = int64(nBlocksQ8) * 34'i64
    let rbB = int64(h) * rowStride
    let rbA = int64(if isSplit != 0'i32: h else: h + nVHeads) * rowStride
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let loadTok = tid shr 6'i32
    let loadCol = (tid and 63'i32) * 4'i32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocksQ8:
      let colBase = blkIdx * 32'i32
      if loadTok < nTok:
        let xOff = (tokBase + loadTok) * nCols + colBase + loadCol
        var xv0, xv1, xv2, xv3: cfloat
        loadX4(xArr, xOff, xv0, xv1, xv2, xv3)
        let sOff = loadTok * 256'i32 + loadCol
        sX[sOff] = xv0; sX[sOff + 1'i32] = xv1; sX[sOff + 2'i32] = xv2; sX[sOff + 3'i32] = xv3
      hippoSyncthreads()
      if h < nVHeads:
        let curBlk = blkIdx + blkPar
        let offB = int64(curBlk) * 34'i64
        let sxOff = blkPar * 32'i32 + subOff
        let dB = hippoHalfToFloat(uint16(wB[rbB + offB]) or (uint16(wB[rbB + offB + 1'i64]) shl 8))
        let dA = hippoHalfToFloat(uint16(wA[rbA + offB]) or (uint16(wA[rbA + offB + 1'i64]) shl 8))
        when declared(hippoLoadU64):
          let qB64 = hippoLoadU64(addr wB[rbB + offB + 2'i64 + int64(subOff)])
          let qBa = uint32(qB64 and 0xFFFFFFFF'u64); let qBb = uint32(qB64 shr 32'u64)
          let qA64 = hippoLoadU64(addr wA[rbA + offB + 2'i64 + int64(subOff)])
          let qAa = uint32(qA64 and 0xFFFFFFFF'u64); let qAb = uint32(qA64 shr 32'u64)
        else:
          let qBa = hippoLoadU32(addr wB[rbB + offB + 2'i64 + int64(subOff)])
          let qBb = hippoLoadU32(addr wB[rbB + offB + 6'i64 + int64(subOff)])
          let qAa = hippoLoadU32(addr wA[rbA + offB + 2'i64 + int64(subOff)])
          let qAb = hippoLoadU32(addr wA[rbA + offB + 6'i64 + int64(subOff)])
        template doT(t: cint, accB, accA: var cfloat) =
          let sb = t * 256'i32 + sxOff
          let x0 = sX[sb]; let x1 = sX[sb + 1'i32]; let x2 = sX[sb + 2'i32]; let x3 = sX[sb + 3'i32]
          let x4 = sX[sb + 4'i32]; let x5 = sX[sb + 5'i32]; let x6 = sX[sb + 6'i32]; let x7 = sX[sb + 7'i32]
          let dotB = hippoFmaf(cfloat(cast[int8](qBa and 0xFF'u32)), x0,
                     hippoFmaf(cfloat(cast[int8]((qBa shr 8'u32) and 0xFF'u32)), x1,
                     hippoFmaf(cfloat(cast[int8]((qBa shr 16'u32) and 0xFF'u32)), x2,
                     hippoFmaf(cfloat(cast[int8](qBa shr 24'u32)), x3,
                     hippoFmaf(cfloat(cast[int8](qBb and 0xFF'u32)), x4,
                     hippoFmaf(cfloat(cast[int8]((qBb shr 8'u32) and 0xFF'u32)), x5,
                     hippoFmaf(cfloat(cast[int8]((qBb shr 16'u32) and 0xFF'u32)), x6,
                               cfloat(cast[int8](qBb shr 24'u32)) * x7)))))))
          let dotA = hippoFmaf(cfloat(cast[int8](qAa and 0xFF'u32)), x0,
                     hippoFmaf(cfloat(cast[int8]((qAa shr 8'u32) and 0xFF'u32)), x1,
                     hippoFmaf(cfloat(cast[int8]((qAa shr 16'u32) and 0xFF'u32)), x2,
                     hippoFmaf(cfloat(cast[int8](qAa shr 24'u32)), x3,
                     hippoFmaf(cfloat(cast[int8](qAb and 0xFF'u32)), x4,
                     hippoFmaf(cfloat(cast[int8]((qAb shr 8'u32) and 0xFF'u32)), x5,
                     hippoFmaf(cfloat(cast[int8]((qAb shr 16'u32) and 0xFF'u32)), x6,
                               cfloat(cast[int8](qAb shr 24'u32)) * x7)))))))
          accB = hippoFmaf(dB, dotB, accB)
          accA = hippoFmaf(dA, dotA, accA)
        if nTok == 4'i32:
          doT(0'i32, b0, a0); doT(1'i32, b1, a1); doT(2'i32, b2, a2); doT(3'i32, b3, a3)
        else:
          doT(0'i32, b0, a0)
          if nTok > 1'i32: doT(1'i32, b1, a1)
          if nTok > 2'i32: doT(2'i32, b2, a2)
      hippoSyncthreads()
      blkIdx = blkIdx + 8'i32
    if h < nVHeads:
      let rb0 = warpReduceSum(b0); let ra0 = warpReduceSum(a0)
      let rb1 = if nTok > 1'i32: warpReduceSum(b1) else: 0.0'f32
      let ra1 = if nTok > 1'i32: warpReduceSum(a1) else: 0.0'f32
      let rb2 = if nTok > 2'i32: warpReduceSum(b2) else: 0.0'f32
      let ra2 = if nTok > 2'i32: warpReduceSum(a2) else: 0.0'f32
      let rb3 = if nTok > 3'i32: warpReduceSum(b3) else: 0.0'f32
      let ra3 = if nTok > 3'i32: warpReduceSum(a3) else: 0.0'f32
      if lane == 0'i32:
        emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, tokBase, nVHeads, rb0, ra0)
        if nTok > 1'i32: emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, tokBase + 1'i32, nVHeads, rb1, ra1)
        if nTok > 2'i32: emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, tokBase + 2'i32, nVHeads, rb2, ra2)
        if nTok > 3'i32: emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, tokBase + 3'i32, nVHeads, rb3, ra3)

  template betaAlphaQ6KTile4Body(gateOut, betaOut: ptr cfloat, xArr: ptr UncheckedArray[cfloat],
                                 wBetaData, wAlphaData: ptr uint8, dtBias, ssmA: ptr cfloat,
                                 h, nCols, nVHeads, isSplit, tokBase, nTok, lane: cint) =
    if h < nVHeads:
      let wB = cast[ptr UncheckedArray[uint8]](wBetaData)
      let wA = cast[ptr UncheckedArray[uint8]](if isSplit != 0'i32: wAlphaData else: wBetaData)
      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 210'i64
      let rbB = int64(h) * rowStride
      let rbA = int64(if isSplit != 0'i32: h else: h + nVHeads) * rowStride
      let half = lane shr 4'i32
      let sub = (lane shr 3'i32) and 1'i32
      let blkPar = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        let blkOff = int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        template stepQ6(wPtr: ptr UncheckedArray[uint8], bs: int64, o0, o1, o2, o3: var cfloat) =
          block:
            let ql0w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + lOff)])
            let ql1w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
            let qhw = hippoLoadU32(addr wPtr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
            let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
            let dScale = hippoHalfToFloat(uint16(wPtr[bs + 208'i64]) or (uint16(wPtr[bs + 209'i64]) shl 8))
            let s0 = dScale * cfloat(cast[int8](wPtr[scBase]))
            let s1 = dScale * cfloat(cast[int8](wPtr[scBase + 2'i64]))
            let s2 = dScale * cfloat(cast[int8](wPtr[scBase + 4'i64]))
            let s3 = dScale * cfloat(cast[int8](wPtr[scBase + 6'i64]))
            template dotT(tOff: cint, acc: var cfloat) =
              block:
                let tb = (tokBase + tOff) * nCols + xb
                var x0, x1, x2, x3: cfloat
                loadX4(xArr, tb, x0, x1, x2, x3)
                let u0 = hippoFmaf(cfloat(cint((ql0w and 0x0F'u32) or ((qhw and 3'u32) shl 4'u32)) - 32'i32), x0,
                         hippoFmaf(cfloat(cint(((ql0w shr 8'u32) and 0x0F'u32) or (((qhw shr 8'u32) and 3'u32) shl 4'u32)) - 32'i32), x1,
                         hippoFmaf(cfloat(cint(((ql0w shr 16'u32) and 0x0F'u32) or (((qhw shr 16'u32) and 3'u32) shl 4'u32)) - 32'i32), x2,
                                   cfloat(cint(((ql0w shr 24'u32) and 0x0F'u32) or (((qhw shr 24'u32) and 3'u32) shl 4'u32)) - 32'i32) * x3)))
                loadX4(xArr, tb + 32'i32, x0, x1, x2, x3)
                let u1 = hippoFmaf(cfloat(cint((ql1w and 0x0F'u32) or (((qhw shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32), x0,
                         hippoFmaf(cfloat(cint(((ql1w shr 8'u32) and 0x0F'u32) or (((qhw shr 10'u32) and 3'u32) shl 4'u32)) - 32'i32), x1,
                         hippoFmaf(cfloat(cint(((ql1w shr 16'u32) and 0x0F'u32) or (((qhw shr 18'u32) and 3'u32) shl 4'u32)) - 32'i32), x2,
                                   cfloat(cint(((ql1w shr 24'u32) and 0x0F'u32) or (((qhw shr 26'u32) and 3'u32) shl 4'u32)) - 32'i32) * x3)))
                loadX4(xArr, tb + 64'i32, x0, x1, x2, x3)
                let u2 = hippoFmaf(cfloat(cint(((ql0w shr 4'u32) and 0x0F'u32) or (((qhw shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32), x0,
                         hippoFmaf(cfloat(cint(((ql0w shr 12'u32) and 0x0F'u32) or (((qhw shr 12'u32) and 3'u32) shl 4'u32)) - 32'i32), x1,
                         hippoFmaf(cfloat(cint(((ql0w shr 20'u32) and 0x0F'u32) or (((qhw shr 20'u32) and 3'u32) shl 4'u32)) - 32'i32), x2,
                                   cfloat(cint((ql0w shr 28'u32) or (((qhw shr 28'u32) and 3'u32) shl 4'u32)) - 32'i32) * x3)))
                loadX4(xArr, tb + 96'i32, x0, x1, x2, x3)
                let u3 = hippoFmaf(cfloat(cint(((ql1w shr 4'u32) and 0x0F'u32) or (((qhw shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32), x0,
                         hippoFmaf(cfloat(cint(((ql1w shr 12'u32) and 0x0F'u32) or (((qhw shr 14'u32) and 3'u32) shl 4'u32)) - 32'i32), x1,
                         hippoFmaf(cfloat(cint(((ql1w shr 20'u32) and 0x0F'u32) or (((qhw shr 22'u32) and 3'u32) shl 4'u32)) - 32'i32), x2,
                                   cfloat(cint((ql1w shr 28'u32) or (((qhw shr 30'u32) and 3'u32) shl 4'u32)) - 32'i32) * x3)))
                acc = hippoFmaf(s0, u0, hippoFmaf(s1, u1, hippoFmaf(s2, u2, hippoFmaf(s3, u3, acc))))
            if nTok == 4'i32:
              dotT(0'i32, o0); dotT(1'i32, o1); dotT(2'i32, o2); dotT(3'i32, o3)
            else:
              dotT(0'i32, o0)
              if nTok > 1'i32: dotT(1'i32, o1)
              if nTok > 2'i32: dotT(2'i32, o2)
        stepQ6(wB, rbB + blkOff, b0, b1, b2, b3)
        stepQ6(wA, rbA + blkOff, a0, a1, a2, a3)
        blkIdx = blkIdx + 2'i32
      let rb0 = warpReduceSum(b0); let ra0 = warpReduceSum(a0)
      let rb1 = if nTok > 1'i32: warpReduceSum(b1) else: 0.0'f32
      let ra1 = if nTok > 1'i32: warpReduceSum(a1) else: 0.0'f32
      let rb2 = if nTok > 2'i32: warpReduceSum(b2) else: 0.0'f32
      let ra2 = if nTok > 2'i32: warpReduceSum(a2) else: 0.0'f32
      let rb3 = if nTok > 3'i32: warpReduceSum(b3) else: 0.0'f32
      let ra3 = if nTok > 3'i32: warpReduceSum(a3) else: 0.0'f32
      if lane == 0'i32:
        emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, tokBase, nVHeads, rb0, ra0)
        if nTok > 1'i32: emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, tokBase + 1'i32, nVHeads, rb1, ra1)
        if nTok > 2'i32: emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, tokBase + 2'i32, nVHeads, rb2, ra2)
        if nTok > 3'i32: emitBetaAlphaGateScalar(gateOut, betaOut, dtBias, ssmA, h, tokBase + 3'i32, nVHeads, rb3, ra3)

  template defineDualPlusBaSameDecodeKernel(procName: untyped, bodyAB, bodyBa: untyped) =
    proc procName(dstA, dstB, gateOut, betaOut, xData: ptr cfloat,
                  wA, wB, wBeta, wAlpha: ptr uint8, dtBias, ssmA: ptr cfloat,
                  nCols, nRowsA, nRowsB, blkA, blkAB, nVHeads, isSplit: cint) {.hippoGlobal.} =
      ## Fused B=1 same-quant Dual GEMV + horizontal block-append DeltaNet BetaAlpha activation.
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let bx = cint(blockIdx.x)
      let xRow = cast[ptr UncheckedArray[cfloat]](xData)
      if bx < blkAB:
        let isB = bx >= blkA
        let dstPtr = if isB: dstB else: dstA
        let wPtr = if isB: wB else: wA
        let localBx = if isB: bx - blkA else: bx
        let nRows = if isB: nRowsB else: nRowsA
        bodyAB(dstPtr, xRow, wPtr, localBx, nCols, nRows, warpId, lane)
      else:
        let h = (bx - blkAB) * RowsPerBlock.cint + warpId
        bodyBa(gateOut, betaOut, xRow, wBeta, wAlpha, dtBias, ssmA, h, nCols, nVHeads, isSplit, lane)

  defineDualPlusBaSameDecodeKernel(linearDualQ4K_Q4KPlusBaQ8_0DecodeKernel, dualDecodeQ4K, betaAlphaQ8_0DecodeWarp)
  defineDualPlusBaSameDecodeKernel(linearDualQ6K_Q6KPlusBaQ6KDecodeKernel, dualDecodeQ6K2Row, betaAlphaQ6KDecodeWarp)
  defineDualPlusBaSameDecodeKernel(linearDualQ6K_Q6KPlusBaQ8_0DecodeKernel, dualDecodeQ6K2Row, betaAlphaQ8_0DecodeWarp)

  proc linearDualQ6K_Q4KPlusBaQ8_0DecodeKernel(dstA, dstB, gateOut, betaOut, xData: ptr cfloat,
                                               wA, wB, wBeta, wAlpha: ptr uint8, dtBias, ssmA: ptr cfloat,
                                               nCols, nRowsA, nRowsB, blkA, blkAB, nVHeads, isSplit: cint) {.hippoGlobal.} =
    ## Fused B=1 mixed Q6_K + Q4_K Dual GEMV + horizontal block-append Q8_0 BetaAlpha activation.
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let xRow = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkA:
      dualDecodeQ6K2Row(dstA, xRow, wA, bx, nCols, nRowsA, warpId, lane)
    elif bx < blkAB:
      dualDecodeQ4K(dstB, xRow, wB, bx - blkA, nCols, nRowsB, warpId, lane)
    else:
      let h = (bx - blkAB) * RowsPerBlock.cint + warpId
      betaAlphaQ8_0DecodeWarp(gateOut, betaOut, xRow, wBeta, wAlpha, dtBias, ssmA, h, nCols, nVHeads, isSplit, lane)

  proc linearQ8_0PlusBaQ8_0DecodeKernel(dstA, gateOut, betaOut, xData: ptr cfloat,
                                        wA, wBeta, wAlpha: ptr uint8, dtBias, ssmA: ptr cfloat,
                                        nCols, nRowsA, blkA, nVHeads, isSplit: cint) {.hippoGlobal.} =
    ## Fused B=1 Q8_0 GEMV + horizontal block-append Q8_0 BetaAlpha activation (UD-Q4_K_XL wqkvGate).
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let xRow = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkA:
      dualDecodeQ8_0(dstA, xRow, wA, bx, nCols, nRowsA, warpId, lane)
    else:
      let h = (bx - blkA) * RowsPerBlock.cint + warpId
      betaAlphaQ8_0DecodeWarp(gateOut, betaOut, xRow, wBeta, wAlpha, dtBias, ssmA, h, nCols, nVHeads, isSplit, lane)

  proc linearDualQ4K_Q4KPlusBaQ8_0Tile4Kernel(dstA, dstB, gateOut, betaOut, xData: ptr cfloat,
                                              wA, wB, wBeta, wAlpha: ptr uint8, dtBias, ssmA: ptr cfloat,
                                              nCols, nRowsA, nRowsB, blkA, blkAB, nVHeads, isSplit, seqLen: cint) {.hippoGlobal.} =
    ## Fused Tile4 Q4_K + Q4_K 2-row LDS GEMM + horizontal block-append Q8_0 BetaAlpha activation.
    var sX {.hippoShared.}: array[4 * 544, cfloat]
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkAB:
      let isB = bx >= blkA
      let dstPtr = if isB: dstB else: dstA
      let wPtr = if isB: wB else: wA
      let localBx = if isB: bx - blkA else: bx
      let nRows = if isB: nRowsB else: nRowsA
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      q4kTile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                           cast[ptr UncheckedArray[uint8]](wPtr),
                           sX, row0, nRows, nCols, tokBase, nTok, tid, lane)
    else:
      let h = (bx - blkAB) * RowsPerBlock.cint + warpId
      betaAlphaQ8_0Tile4Body(sX, gateOut, betaOut, xArr, wBeta, wAlpha, dtBias, ssmA,
                             h, nCols, nVHeads, isSplit, tokBase, nTok, tid, lane)

  proc linearDualQ6K_Q4KPlusBaQ8_0Tile4Kernel(dstA, dstB, gateOut, betaOut, xData: ptr cfloat,
                                              wA, wB, wBeta, wAlpha: ptr uint8, dtBias, ssmA: ptr cfloat,
                                              nCols, nRowsA, nRowsB, blkA, blkAB, nVHeads, isSplit, seqLen: cint) {.hippoGlobal.} =
    ## Fused Tile4 mixed Q6_K + Q4_K 2-row GEMM + horizontal block-append Q8_0 BetaAlpha activation.
    var sX {.hippoShared.}: array[4 * 544, cfloat]
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkA:
      let row0 = (bx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRowsA: return
      q6kTile4_2RowBody(cast[ptr UncheckedArray[cfloat]](dstA), xArr,
                        cast[ptr UncheckedArray[uint8]](wA),
                        row0, nRowsA, nCols, tokBase, nTok, lane)
    elif bx < blkAB:
      let row0 = ((bx - blkA) * RowsPerBlock.cint + warpId) * 2'i32
      q4kTile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstB), xArr,
                           cast[ptr UncheckedArray[uint8]](wB),
                           sX, row0, nRowsB, nCols, tokBase, nTok, tid, lane)
    else:
      let h = (bx - blkAB) * RowsPerBlock.cint + warpId
      betaAlphaQ8_0Tile4Body(sX, gateOut, betaOut, xArr, wBeta, wAlpha, dtBias, ssmA,
                             h, nCols, nVHeads, isSplit, tokBase, nTok, tid, lane)

  proc linearDualQ6K_Q6KPlusBaQ6KTile4Kernel(dstA, dstB, gateOut, betaOut, xData: ptr cfloat,
                                             wA, wB, wBeta, wAlpha: ptr uint8, dtBias, ssmA: ptr cfloat,
                                             nCols, nRowsA, nRowsB, blkA, blkAB, nVHeads, isSplit, seqLen: cint) {.hippoGlobal.} =
    ## Fused Tile4 Q6_K + Q6_K 2-row GEMM + horizontal block-append Q6_K BetaAlpha activation (racha-v9-Q6_K).
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkAB:
      let isB = bx >= blkA
      let dstPtr = if isB: dstB else: dstA
      let wPtr = if isB: wB else: wA
      let localBx = if isB: bx - blkA else: bx
      let nRows = if isB: nRowsB else: nRowsA
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      q6kTile4_2RowBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                        cast[ptr UncheckedArray[uint8]](wPtr),
                        row0, nRows, nCols, tokBase, nTok, lane)
    else:
      let h = (bx - blkAB) * RowsPerBlock.cint + warpId
      betaAlphaQ6KTile4Body(gateOut, betaOut, xArr, wBeta, wAlpha, dtBias, ssmA,
                            h, nCols, nVHeads, isSplit, tokBase, nTok, lane)

  proc linearDualQ6K_Q6KPlusBaQ8_0Tile4Kernel(dstA, dstB, gateOut, betaOut, xData: ptr cfloat,
                                              wA, wB, wBeta, wAlpha: ptr uint8, dtBias, ssmA: ptr cfloat,
                                              nCols, nRowsA, nRowsB, blkA, blkAB, nVHeads, isSplit, seqLen: cint) {.hippoGlobal.} =
    ## Fused Tile4 Q6_K + Q6_K 2-row GEMM + horizontal block-append Q8_0 BetaAlpha activation.
    var sX {.hippoShared.}: array[4 * 256, cfloat]
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkAB:
      let isB = bx >= blkA
      let dstPtr = if isB: dstB else: dstA
      let wPtr = if isB: wB else: wA
      let localBx = if isB: bx - blkA else: bx
      let nRows = if isB: nRowsB else: nRowsA
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      q6kTile4_2RowBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                        cast[ptr UncheckedArray[uint8]](wPtr),
                        row0, nRows, nCols, tokBase, nTok, lane)
    else:
      let h = (bx - blkAB) * RowsPerBlock.cint + warpId
      betaAlphaQ8_0Tile4Body(sX, gateOut, betaOut, xArr, wBeta, wAlpha, dtBias, ssmA,
                             h, nCols, nVHeads, isSplit, tokBase, nTok, tid, lane)

  proc linearQ8_0PlusBaQ8_0Tile4Kernel(dstA, gateOut, betaOut, xData: ptr cfloat,
                                       wA, wBeta, wAlpha: ptr uint8, dtBias, ssmA: ptr cfloat,
                                       nCols, nRowsA, blkA, nVHeads, isSplit, seqLen: cint) {.hippoGlobal.} =
    ## Fused Tile4 Q8_0 2-row LDS GEMM + horizontal block-append Q8_0 BetaAlpha activation (UD-Q4_K_XL).
    var sX {.hippoShared.}: array[4 * 288, cfloat]
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkA:
      let row0 = (bx * RowsPerBlock.cint + warpId) * 2'i32
      q8_0Tile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstA), xArr,
                            cast[ptr UncheckedArray[uint8]](wA),
                            sX, row0, nRowsA, nCols, tokBase, nTok, tid, lane)
    else:
      let h = (bx - blkA) * RowsPerBlock.cint + warpId
      betaAlphaQ8_0Tile4Body(sX, gateOut, betaOut, xArr, wBeta, wAlpha, dtBias, ssmA,
                             h, nCols, nVHeads, isSplit, tokBase, nTok, tid, lane)

proc canLinearDualPlusBetaAlpha*(matA, matB: GpuQuantMatrix, qBaType: int32,
                                 nVHeads, seqLen: int): bool =
  ## Return true when matA + matB + DeltaNet BetaAlpha can be fused into a single launch.
  when HippoWarpSize >= 32:
    if seqLen < 1 or seqLen > 4 or nVHeads <= 0 or matA.nCols != matB.nCols or
       (matA.nCols and 511) != 0 or matA.nRows < 2048 or matB.nRows < 2048:
      return false
    var qA = matA.qType
    var qB = matB.qType
    if qA == GgmlTypeQ4K and qB == GgmlTypeQ6K:
      swap(qA, qB)
    return (qA == GgmlTypeQ4K and qB == GgmlTypeQ4K and qBaType == GgmlTypeQ8_0) or
           (qA == GgmlTypeQ6K and qB == GgmlTypeQ4K and qBaType == GgmlTypeQ8_0) or
           (qA == GgmlTypeQ6K and qB == GgmlTypeQ6K and qBaType in [GgmlTypeQ6K, GgmlTypeQ8_0])
  else:
    false

proc gpuLinearDualPlusBetaAlpha*(dstA, dstB, gateOut, betaOut, x: pointer,
                                 matA, matB: GpuQuantMatrix,
                                 wBeta, wAlpha, dtBias, ssmA: pointer,
                                 qBaType: int32, nVHeads: int, isSplit: bool,
                                 seqLen: int, stream: HippoStream) =
  ## Compute dstA = matA*x, dstB = matB*x, and DeltaNet gate/beta in one fused launch.
  when HippoWarpSize >= 32:
    var dA = dstA; var dB = dstB
    var mA = matA; var mB = matB
    if mA.qType == GgmlTypeQ4K and mB.qType == GgmlTypeQ6K:
      swap(dA, dB)
      swap(mA, mB)
    let qA = mA.qType; let qB = mB.qType
    let blk = linearBlockDim()
    var go = gateOut; var bo = betaOut; var xPtr = x
    var wAPtr = mA.buf.devPtr; var wBPtr = mB.buf.devPtr
    var wBe = wBeta; var wAl = wAlpha; var dt = dtBias; var sA = ssmA
    var nc = mA.nCols.cint; var nrA = mA.nRows.cint; var nrB = mB.nRows.cint
    let rpb = RowsPerBlock * 2
    var bA = cint((mA.nRows + rpb - 1) div rpb)
    let bB = cint((mB.nRows + rpb - 1) div rpb)
    var bAB = bA + bB
    let bBa = cint((nVHeads + RowsPerBlock - 1) div RowsPerBlock)
    var nv = nVHeads.cint
    var spl = if isSplit: 1'i32 else: 0'i32
    if seqLen == 1:
      let grid1 = newDim3(uint32(bAB + bBa))
      if qA == GgmlTypeQ4K and qB == GgmlTypeQ4K and qBaType == GgmlTypeQ8_0:
        hippoLaunchKernel(linearDualQ4K_Q4KPlusBaQ8_0DecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, go, bo, xPtr, wAPtr, wBPtr, wBe, wAl, dt, sA,
                                           nc, nrA, nrB, bA, bAB, nv, spl))
      elif qA == GgmlTypeQ6K and qB == GgmlTypeQ4K and qBaType == GgmlTypeQ8_0:
        hippoLaunchKernel(linearDualQ6K_Q4KPlusBaQ8_0DecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, go, bo, xPtr, wAPtr, wBPtr, wBe, wAl, dt, sA,
                                           nc, nrA, nrB, bA, bAB, nv, spl))
      elif qA == GgmlTypeQ6K and qB == GgmlTypeQ6K and qBaType == GgmlTypeQ6K:
        hippoLaunchKernel(linearDualQ6K_Q6KPlusBaQ6KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, go, bo, xPtr, wAPtr, wBPtr, wBe, wAl, dt, sA,
                                           nc, nrA, nrB, bA, bAB, nv, spl))
      else:
        hippoLaunchKernel(linearDualQ6K_Q6KPlusBaQ8_0DecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, go, bo, xPtr, wAPtr, wBPtr, wBe, wAl, dt, sA,
                                           nc, nrA, nrB, bA, bAB, nv, spl))
    else:
      var sl = seqLen.cint
      let gridT = newDim3(uint32(bAB + bBa), 1'u32)
      if qA == GgmlTypeQ4K and qB == GgmlTypeQ4K and qBaType == GgmlTypeQ8_0:
        hippoLaunchKernel(linearDualQ4K_Q4KPlusBaQ8_0Tile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, go, bo, xPtr, wAPtr, wBPtr, wBe, wAl, dt, sA,
                                           nc, nrA, nrB, bA, bAB, nv, spl, sl))
      elif qA == GgmlTypeQ6K and qB == GgmlTypeQ4K and qBaType == GgmlTypeQ8_0:
        hippoLaunchKernel(linearDualQ6K_Q4KPlusBaQ8_0Tile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, go, bo, xPtr, wAPtr, wBPtr, wBe, wAl, dt, sA,
                                           nc, nrA, nrB, bA, bAB, nv, spl, sl))
      elif qA == GgmlTypeQ6K and qB == GgmlTypeQ6K and qBaType == GgmlTypeQ6K:
        hippoLaunchKernel(linearDualQ6K_Q6KPlusBaQ6KTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, go, bo, xPtr, wAPtr, wBPtr, wBe, wAl, dt, sA,
                                           nc, nrA, nrB, bA, bAB, nv, spl, sl))
      else:
        hippoLaunchKernel(linearDualQ6K_Q6KPlusBaQ8_0Tile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, go, bo, xPtr, wAPtr, wBPtr, wBe, wAl, dt, sA,
                                           nc, nrA, nrB, bA, bAB, nv, spl, sl))

proc canLinearPlusBetaAlpha*(matA: GpuQuantMatrix, qBaType: int32, nVHeads, seqLen: int): bool =
  ## Return true when matA (Q8_0) + DeltaNet BetaAlpha (Q8_0) can be fused into one launch.
  when HippoWarpSize >= 32:
    seqLen >= 1 and seqLen <= 4 and nVHeads > 0 and
      matA.qType == GgmlTypeQ8_0 and qBaType == GgmlTypeQ8_0 and
      (matA.nCols and 255) == 0 and matA.nRows >= 2048
  else:
    false

proc gpuLinearPlusBetaAlpha*(dstA, gateOut, betaOut, x: pointer, matA: GpuQuantMatrix,
                             wBeta, wAlpha, dtBias, ssmA: pointer,
                             qBaType: int32, nVHeads: int, isSplit: bool,
                             seqLen: int, stream: HippoStream) =
  ## Compute dstA = matA*x and DeltaNet gate/beta in a single fused Q8_0 launch.
  when HippoWarpSize >= 32:
    let blk = linearBlockDim()
    var dA = dstA; var go = gateOut; var bo = betaOut; var xPtr = x
    var wAPtr = matA.buf.devPtr
    var wBe = wBeta; var wAl = wAlpha; var dt = dtBias; var sA = ssmA
    var nc = matA.nCols.cint; var nrA = matA.nRows.cint
    let rpb = RowsPerBlock * 2
    var bA = cint((matA.nRows + rpb - 1) div rpb)
    let bBa = cint((nVHeads + RowsPerBlock - 1) div RowsPerBlock)
    var nv = nVHeads.cint
    var spl = if isSplit: 1'i32 else: 0'i32
    if seqLen == 1:
      hippoLaunchKernel(linearQ8_0PlusBaQ8_0DecodeKernel, gridDim = newDim3(uint32(bA + bBa)),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(dA, go, bo, xPtr, wAPtr, wBe, wAl, dt, sA,
                                         nc, nrA, bA, nv, spl))
    else:
      var sl = seqLen.cint
      hippoLaunchKernel(linearQ8_0PlusBaQ8_0Tile4Kernel, gridDim = newDim3(uint32(bA + bBa), 1'u32),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(dA, go, bo, xPtr, wAPtr, wBe, wAl, dt, sA,
                                         nc, nrA, bA, nv, spl, sl))

# ---------------------------------------------------------------------------
# Opt #69: Horizontal block-append FullAttn (wq + wk + wv) + BF16 idxK [+ idxQ].
# Appends ceil(nRowsK/16) (+ optional ceil(nRowsQ/16)) zero-LDS 2Row BF16 blocks
# onto gpuLinearTriple, eliminating 10 launches/step across all 3 Qwen4 models.
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  template bf16Row2DecodeBody(dst, x: ptr UncheckedArray[cfloat], w: ptr UncheckedArray[uint8],
                            row0, nRows, nCols, lane: cint) =
    let row1 = row0 + 1'i32
    let hasR1 = row1 < nRows
    let rb0 = int64(row0) * int64(nCols) * 2'i64
    let rb1 = if hasR1: int64(row1) * int64(nCols) * 2'i64 else: rb0
    var a0 = 0.0'f32; var a1 = 0.0'f32
    var c = lane * 4'i32
    while c < nCols:
      var x0, x1, x2, x3: cfloat
      loadX4(x, c, x0, x1, x2, x3)
      let off = int64(c) * 2'i64
      when declared(hippoLoadU64):
        let u0 = hippoLoadU64(addr w[rb0 + off])
        let u1 = hippoLoadU64(addr w[rb1 + off])
        let u0a = uint32(u0 and 0xFFFFFFFF'u64); let u0b = uint32(u0 shr 32'u64)
        let u1a = uint32(u1 and 0xFFFFFFFF'u64); let u1b = uint32(u1 shr 32'u64)
      else:
        let u0a = hippoLoadU32(addr w[rb0 + off]); let u0b = hippoLoadU32(addr w[rb0 + off + 4'i64])
        let u1a = hippoLoadU32(addr w[rb1 + off]); let u1b = hippoLoadU32(addr w[rb1 + off + 4'i64])
      a0 = hippoFmaf(cast[cfloat](u0a shl 16'u32), x0,
           hippoFmaf(cast[cfloat](u0a and 0xFFFF0000'u32), x1,
           hippoFmaf(cast[cfloat](u0b shl 16'u32), x2,
           hippoFmaf(cast[cfloat](u0b and 0xFFFF0000'u32), x3, a0))))
      a1 = hippoFmaf(cast[cfloat](u1a shl 16'u32), x0,
           hippoFmaf(cast[cfloat](u1a and 0xFFFF0000'u32), x1,
           hippoFmaf(cast[cfloat](u1b shl 16'u32), x2,
           hippoFmaf(cast[cfloat](u1b and 0xFFFF0000'u32), x3, a1))))
      c = c + 128'i32
    let r0 = warpReduceSum(a0)
    let r1 = warpReduceSum(a1)
    if lane == 0'i32:
      dst[row0] = r0
      if hasR1:
        dst[row1] = r1

  template bf16Row2Tile4Body(dst, x: ptr UncheckedArray[cfloat], w: ptr UncheckedArray[uint8],
                           row0, nRows, nCols, tokBase, nTok, lane: cint) =
    let row1 = row0 + 1'i32
    let hasR1 = row1 < nRows
    let rb0 = int64(row0) * int64(nCols) * 2'i64
    let rb1 = if hasR1: int64(row1) * int64(nCols) * 2'i64 else: rb0
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
    var c = lane * 4'i32
    while c < nCols:
      let off = int64(c) * 2'i64
      when declared(hippoLoadU64):
        let u0 = hippoLoadU64(addr w[rb0 + off])
        let u1 = hippoLoadU64(addr w[rb1 + off])
        let u0a = uint32(u0 and 0xFFFFFFFF'u64); let u0b = uint32(u0 shr 32'u64)
        let u1a = uint32(u1 and 0xFFFFFFFF'u64); let u1b = uint32(u1 shr 32'u64)
      else:
        let u0a = hippoLoadU32(addr w[rb0 + off]); let u0b = hippoLoadU32(addr w[rb0 + off + 4'i64])
        let u1a = hippoLoadU32(addr w[rb1 + off]); let u1b = hippoLoadU32(addr w[rb1 + off + 4'i64])
      let w0 = cast[cfloat](u0a shl 16'u32); let w1 = cast[cfloat](u0a and 0xFFFF0000'u32)
      let w2 = cast[cfloat](u0b shl 16'u32); let w3 = cast[cfloat](u0b and 0xFFFF0000'u32)
      let v0 = cast[cfloat](u1a shl 16'u32); let v1 = cast[cfloat](u1a and 0xFFFF0000'u32)
      let v2 = cast[cfloat](u1b shl 16'u32); let v3 = cast[cfloat](u1b and 0xFFFF0000'u32)
      template doT(tOff: cint, aa, bb: var cfloat) =
        block:
          var x0, x1, x2, x3: cfloat
          loadX4(x, (tokBase + tOff) * nCols + c, x0, x1, x2, x3)
          aa = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, aa))))
          bb = hippoFmaf(v0, x0, hippoFmaf(v1, x1, hippoFmaf(v2, x2, hippoFmaf(v3, x3, bb))))
      if nTok == 4'i32:
        doT(0'i32, a0, b0); doT(1'i32, a1, b1); doT(2'i32, a2, b2); doT(3'i32, a3, b3)
      else:
        doT(0'i32, a0, b0)
        if nTok > 1'i32: doT(1'i32, a1, b1)
        if nTok > 2'i32: doT(2'i32, a2, b2)
      c = c + 128'i32
    template emitT(tOff: cint, av, bv: cfloat) =
      let ra = warpReduceSum(av); let rb = warpReduceSum(bv)
      if lane == 0'i32:
        dst[(tokBase + tOff) * nRows + row0] = ra
        if hasR1: dst[(tokBase + tOff) * nRows + row1] = rb
    emitT(0'i32, a0, b0)
    if nTok > 1'i32: emitT(1'i32, a1, b1)
    if nTok > 2'i32: emitT(2'i32, a2, b2)
    if nTok > 3'i32: emitT(3'i32, a3, b3)

  proc linearTripleQ4K_Q6K_Q6KPlusIdxDecodeKernel(
      dstA, dstB, dstC, dstK, dstQ, xData: ptr cfloat,
      wA, wB, wC, wK, wQ: ptr uint8,
      nCols, nRowsA, nRowsB, nRowsC, nRowsK, nRowsQ: cint,
      blkA, blkAB, blkABC, blkABCK: cint) {.hippoGlobal.} =
    ## Fused B=1 FullAttn Q4_K+Q6_K+Q6_K (wq+wk+wv) + BF16 idxK [+ idxQ].
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let xRow = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkA:
      dualDecodeQ4K(dstA, xRow, wA, bx, nCols, nRowsA, warpId, lane)
    elif bx < blkABC:
      let isC = bx >= blkAB
      let dstPtr = if isC: dstC else: dstB
      let wPtr = if isC: wC else: wB
      let localBx = if isC: bx - blkAB else: bx - blkA
      let nRows = if isC: nRowsC else: nRowsB
      dualDecodeQ6K2Row(dstPtr, xRow, wPtr, localBx, nCols, nRows, warpId, lane)
    else:
      let isQ = bx >= blkABCK
      let dstPtr = if isQ: dstQ else: dstK
      let wPtr = if isQ: wQ else: wK
      let localBx = if isQ: bx - blkABCK else: bx - blkABC
      let nRows = if isQ: nRowsQ else: nRowsK
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      bf16Row2DecodeBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xRow,
                         cast[ptr UncheckedArray[uint8]](wPtr), row0, nRows, nCols, lane)

  proc linearTripleQ6KPlusIdxDecodeKernel(
      dstA, dstB, dstC, dstK, dstQ, xData: ptr cfloat,
      wA, wB, wC, wK, wQ: ptr uint8,
      nCols, nRowsA, nRowsB, nRowsC, nRowsK, nRowsQ: cint,
      blkA, blkAB, blkABC, blkABCK: cint) {.hippoGlobal.} =
    ## Fused B=1 FullAttn Q6_K+Q6_K+Q6_K (wq+wk+wv) + BF16 idxK [+ idxQ].
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let xRow = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkABC:
      let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
      let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
      let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
      let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
      dualDecodeQ6K2Row(dstPtr, xRow, wPtr, localBx, nCols, nRows, warpId, lane)
    else:
      let isQ = bx >= blkABCK
      let dstPtr = if isQ: dstQ else: dstK
      let wPtr = if isQ: wQ else: wK
      let localBx = if isQ: bx - blkABCK else: bx - blkABC
      let nRows = if isQ: nRowsQ else: nRowsK
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      bf16Row2DecodeBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xRow,
                         cast[ptr UncheckedArray[uint8]](wPtr), row0, nRows, nCols, lane)

  proc linearTripleQ8_0PlusIdxDecodeKernel(
      dstA, dstB, dstC, dstK, dstQ, xData: ptr cfloat,
      wA, wB, wC, wK, wQ: ptr uint8,
      nCols, nRowsA, nRowsB, nRowsC, nRowsK, nRowsQ: cint,
      blkA, blkAB, blkABC, blkABCK: cint) {.hippoGlobal.} =
    ## Fused B=1 FullAttn Q8_0+Q8_0+Q8_0 (wq+wk+wv) + BF16 idxK [+ idxQ].
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let xRow = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkABC:
      let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
      let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
      let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
      let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
      dualDecodeQ8_0(dstPtr, xRow, wPtr, localBx, nCols, nRows, warpId, lane)
    else:
      let isQ = bx >= blkABCK
      let dstPtr = if isQ: dstQ else: dstK
      let wPtr = if isQ: wQ else: wK
      let localBx = if isQ: bx - blkABCK else: bx - blkABC
      let nRows = if isQ: nRowsQ else: nRowsK
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      bf16Row2DecodeBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xRow,
                         cast[ptr UncheckedArray[uint8]](wPtr), row0, nRows, nCols, lane)

  proc linearTripleQ4K_Q6K_Q6KPlusIdxTile4Kernel(
      dstA, dstB, dstC, dstK, dstQ, xData: ptr cfloat,
      wA, wB, wC, wK, wQ: ptr uint8,
      nCols, nRowsA, nRowsB, nRowsC, nRowsK, nRowsQ, seqLen: cint,
      blkA, blkAB, blkABC, blkABCK: cint) {.hippoGlobal.} =
    ## Fused Tile4 FullAttn Q4_K+Q6_K+Q6_K (wq+wk+wv) + BF16 idxK [+ idxQ].
    var sX {.hippoShared.}: array[4 * 544, cfloat]
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkA:
      let row0 = (bx * RowsPerBlock.cint + warpId) * 2'i32
      q4kTile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstA), xArr,
                           cast[ptr UncheckedArray[uint8]](wA), sX,
                           row0, nRowsA, nCols, tokBase, nTok, tid, lane)
    elif bx < blkABC:
      let isC = bx >= blkAB
      let dstPtr = if isC: dstC else: dstB
      let wPtr = if isC: wC else: wB
      let localBx = if isC: bx - blkAB else: bx - blkA
      let nRows = if isC: nRowsC else: nRowsB
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      q6kTile4_2RowBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                        cast[ptr UncheckedArray[uint8]](wPtr),
                        row0, nRows, nCols, tokBase, nTok, lane)
    else:
      let isQ = bx >= blkABCK
      let dstPtr = if isQ: dstQ else: dstK
      let wPtr = if isQ: wQ else: wK
      let localBx = if isQ: bx - blkABCK else: bx - blkABC
      let nRows = if isQ: nRowsQ else: nRowsK
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      bf16Row2Tile4Body(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                        cast[ptr UncheckedArray[uint8]](wPtr),
                        row0, nRows, nCols, tokBase, nTok, lane)

  proc linearTripleQ6KPlusIdxTile4Kernel(
      dstA, dstB, dstC, dstK, dstQ, xData: ptr cfloat,
      wA, wB, wC, wK, wQ: ptr uint8,
      nCols, nRowsA, nRowsB, nRowsC, nRowsK, nRowsQ, seqLen: cint,
      blkA, blkAB, blkABC, blkABCK: cint) {.hippoGlobal.} =
    ## Fused Tile4 FullAttn Q6_K+Q6_K+Q6_K (wq+wk+wv) + BF16 idxK [+ idxQ].
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkABC:
      let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
      let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
      let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
      let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      q6kTile4_2RowBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                        cast[ptr UncheckedArray[uint8]](wPtr),
                        row0, nRows, nCols, tokBase, nTok, lane)
    else:
      let isQ = bx >= blkABCK
      let dstPtr = if isQ: dstQ else: dstK
      let wPtr = if isQ: wQ else: wK
      let localBx = if isQ: bx - blkABCK else: bx - blkABC
      let nRows = if isQ: nRowsQ else: nRowsK
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      bf16Row2Tile4Body(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                        cast[ptr UncheckedArray[uint8]](wPtr),
                        row0, nRows, nCols, tokBase, nTok, lane)

  proc linearTripleQ8_0PlusIdxTile4Kernel(
      dstA, dstB, dstC, dstK, dstQ, xData: ptr cfloat,
      wA, wB, wC, wK, wQ: ptr uint8,
      nCols, nRowsA, nRowsB, nRowsC, nRowsK, nRowsQ, seqLen: cint,
      blkA, blkAB, blkABC, blkABCK: cint) {.hippoGlobal.} =
    ## Fused Tile4 FullAttn Q8_0+Q8_0+Q8_0 (wq+wk+wv) + BF16 idxK [+ idxQ].
    var sX {.hippoShared.}: array[4 * 288, cfloat]
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let bx = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * PrefillTileT.cint
    let nTok = min(PrefillTileT.cint, seqLen - tokBase)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    if bx < blkABC:
      let dstPtr = if bx < blkA: dstA elif bx < blkAB: dstB else: dstC
      let wPtr = if bx < blkA: wA elif bx < blkAB: wB else: wC
      let localBx = if bx < blkA: bx elif bx < blkAB: bx - blkA else: bx - blkAB
      let nRows = if bx < blkA: nRowsA elif bx < blkAB: nRowsB else: nRowsC
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      q8_0Tile4_2RowLdsBody(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                            cast[ptr UncheckedArray[uint8]](wPtr), sX,
                            row0, nRows, nCols, tokBase, nTok, tid, lane)
    else:
      let isQ = bx >= blkABCK
      let dstPtr = if isQ: dstQ else: dstK
      let wPtr = if isQ: wQ else: wK
      let localBx = if isQ: bx - blkABCK else: bx - blkABC
      let nRows = if isQ: nRowsQ else: nRowsK
      let row0 = (localBx * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      bf16Row2Tile4Body(cast[ptr UncheckedArray[cfloat]](dstPtr), xArr,
                        cast[ptr UncheckedArray[uint8]](wPtr),
                        row0, nRows, nCols, tokBase, nTok, lane)

proc canLinearTriplePlusIdx*(matA, matB, matC, matK, matQ: GpuQuantMatrix,
                             withQ: bool, seqLen: int): bool =
  ## Return true when FullAttn wq+wk+wv + BF16 idxK [+ idxQ] can fuse into one launch.
  when HippoWarpSize >= 32:
    if seqLen < 1 or seqLen > 4 or matA.nCols != matB.nCols or matA.nCols != matC.nCols or
       matA.nCols != matK.nCols or (matA.nCols and 511) != 0 or
       matA.nRows < 2048 or matB.nRows <= 260 or matC.nRows <= 260 or
       matK.qType != GgmlTypeBF16 or matK.nRows <= 0:
      return false
    if withQ and (matQ.qType != GgmlTypeBF16 or matQ.nCols != matA.nCols or matQ.nRows <= 0):
      return false
    let qA = matA.qType; let qB = matB.qType; let qC = matC.qType
    (qA == GgmlTypeQ4K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K) or
      (qA == GgmlTypeQ6K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K) or
      (qA == GgmlTypeQ8_0 and qB == GgmlTypeQ8_0 and qC == GgmlTypeQ8_0)
  else:
    false

proc gpuLinearTriplePlusIdx*(dstA, dstB, dstC, dstK, dstQ, x: pointer,
                             matA, matB, matC, matK, matQ: GpuQuantMatrix,
                             withQ: bool, seqLen: int, stream: HippoStream) =
  ## Compute wq+wk+wv + BF16 idxK [+ idxQ] in a single fused launch (with safe fallback).
  when HippoWarpSize >= 32:
    if canLinearTriplePlusIdx(matA, matB, matC, matK, matQ, withQ, seqLen):
      let blk = linearBlockDim()
      var dA = dstA; var dB = dstB; var dC = dstC; var dK = dstK
      var dQ = if withQ: dstQ else: dstK
      var xPtr = x
      var wA = matA.buf.devPtr; var wB = matB.buf.devPtr; var wC = matC.buf.devPtr
      var wK = matK.buf.devPtr; var wQ = if withQ: matQ.buf.devPtr else: matK.buf.devPtr
      var nc = matA.nCols.cint
      var nrA = matA.nRows.cint; var nrB = matB.nRows.cint; var nrC = matC.nRows.cint
      var nrK = matK.nRows.cint; var nrQ = if withQ: matQ.nRows.cint else: 0'i32
      let rpb = RowsPerBlock * 2
      var bA = cint((matA.nRows + rpb - 1) div rpb)
      let bB = cint((matB.nRows + rpb - 1) div rpb)
      let bC = cint((matC.nRows + rpb - 1) div rpb)
      let bK = cint((matK.nRows + rpb - 1) div rpb)
      let bQ = if withQ: cint((matQ.nRows + rpb - 1) div rpb) else: 0'i32
      var bAB = bA + bB
      var bABC = bAB + bC
      var bABCK = bABC + bK
      let totalBlk = uint32(bABCK + bQ)
      let qA = matA.qType
      if seqLen == 1:
        let grid1 = newDim3(totalBlk)
        if qA == GgmlTypeQ4K:
          hippoLaunchKernel(linearTripleQ4K_Q6K_Q6KPlusIdxDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, dC, dK, dQ, xPtr, wA, wB, wC, wK, wQ,
                                             nc, nrA, nrB, nrC, nrK, nrQ, bA, bAB, bABC, bABCK))
        elif qA == GgmlTypeQ6K:
          hippoLaunchKernel(linearTripleQ6KPlusIdxDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, dC, dK, dQ, xPtr, wA, wB, wC, wK, wQ,
                                             nc, nrA, nrB, nrC, nrK, nrQ, bA, bAB, bABC, bABCK))
        else:
          hippoLaunchKernel(linearTripleQ8_0PlusIdxDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                            args = hippoArgs(dA, dB, dC, dK, dQ, xPtr, wA, wB, wC, wK, wQ,
                                             nc, nrA, nrB, nrC, nrK, nrQ, bA, bAB, bABC, bABCK))
        return
      var sl = seqLen.cint
      let gridT = newDim3(totalBlk, 1'u32)
      if qA == GgmlTypeQ4K:
        hippoLaunchKernel(linearTripleQ4K_Q6K_Q6KPlusIdxTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, dC, dK, dQ, xPtr, wA, wB, wC, wK, wQ,
                                           nc, nrA, nrB, nrC, nrK, nrQ, sl, bA, bAB, bABC, bABCK))
      elif qA == GgmlTypeQ6K:
        hippoLaunchKernel(linearTripleQ6KPlusIdxTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, dC, dK, dQ, xPtr, wA, wB, wC, wK, wQ,
                                           nc, nrA, nrB, nrC, nrK, nrQ, sl, bA, bAB, bABC, bABCK))
      else:
        hippoLaunchKernel(linearTripleQ8_0PlusIdxTile4Kernel, gridDim = gridT, blockDim = blk, stream = stream,
                          args = hippoArgs(dA, dB, dC, dK, dQ, xPtr, wA, wB, wC, wK, wQ,
                                           nc, nrA, nrB, nrC, nrK, nrQ, sl, bA, bAB, bABC, bABCK))
      return
  gpuLinearTriple(dstA, dstB, dstC, x, matA, matB, matC, seqLen, stream)
  if withQ:
    gpuLinearDual(dstQ, dstK, x, matQ, matK, seqLen, stream)
  else:
    gpuLinear(dstK, x, matK, seqLen, stream)

# ---------------------------------------------------------------------------
# Opt #108: Lossless GPU-quantized Draft LM Head (Q2_S32 / Q3_S32) + Fused Block-Argmax
# Used exclusively for MTP Phase A drafting (Phase B verify uses exact outputWeight).
# Layout per 1024-elem chunk (32 groups of 32 elems, 64B cache-line aligned):
#   Q2_S32 (320 B / 1024): scales[32] (64B FP16) + qLo[32] (256B u64, 2 bits/elem)
#   Q3_S32 (448 B / 1024): scales[32] (64B FP16) + qLo[32] (256B u64) + qHi[32] (128B u32)
# ---------------------------------------------------------------------------

const
  DraftChunkElems* = 1024
  DraftQ2ChunkBytes* = 320
  DraftQ3ChunkBytes* = 448
  DraftQ4ChunkBytes* = 576
  DraftArgmaxRowsPerBlock* = 64
  DraftReg128RowsPerBlock* = 128
  DraftReg128Q2GrpBytes* = 1280'i64
  DraftReg128Q3GrpBytes* = 1792'i64
  DraftReg128Q4GrpBytes* = 2304'i64
  DraftLdsGrpStride = when HippoRuntime == "CUDA": 40 else: 36
  DraftRegSXStride256 = 264

proc canBuildDraftLmHead*(mat: GpuQuantMatrix, bits: int): bool =
  ## Return true when mat can be quantized on GPU into a compact 2-bit, 3-bit, or 4-bit draft LM head.
  if bits != 2 and bits != 3 and bits != 4:
    return false
  if mat.buf.devPtr == nil or mat.nRows <= 0 or mat.nCols < DraftChunkElems or
     (mat.nCols and (DraftChunkElems - 1)) != 0:
    return false
  mat.qType in [GgmlTypeQ6K, GgmlTypeQ8_0, GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeBF16]

proc draftLmHeadUsesReg128*(): bool {.inline.} =
  ## Return true when Draft LM Head uses the WMMA Reg128 packed layout (RDNA3 HIP, or CUDA when forced).
  when HasWmma16:
    gpuSupportsSmallWmma16()
  else:
    false

proc draftLmHeadBytes*(nRows, nCols, bits: int): int64 =
  ## Return byte size required for a packed Q2/Q3/Q4 draft LM head buffer.
  if draftLmHeadUsesReg128():
    let nRowBlks = (nRows + DraftReg128RowsPerBlock - 1) div DraftReg128RowsPerBlock
    let grpBytes = if bits == 4: DraftReg128Q4GrpBytes
                   elif bits == 3: DraftReg128Q3GrpBytes
                   else: DraftReg128Q2GrpBytes
    int64(nRowBlks) * int64(nCols div 32) * grpBytes
  else:
    let chunkBytes = if bits == 4: DraftQ4ChunkBytes
                     elif bits == 3: DraftQ3ChunkBytes
                     else: DraftQ2ChunkBytes
    int64(nRows) * int64(nCols div DraftChunkElems) * int64(chunkBytes)

proc quantizeToDraftLmHeadKernel(dstData, srcData: ptr uint8,
                                 nCols, nRows, srcQType, bits,
                                 baseCount, tailStart, useReg128: cint) {.hippoGlobal.} =
  ## Quantize one 256-elem weight superblock per block (8 groups of 32) into packed draft LM head layout.
  ## Supports optional lossless BPE shortlist mapping: row >= baseCount reads srcRow = tailStart + (row - baseCount).
  var sVal {.hippoShared.}: array[256, cfloat]
  var sQ {.hippoShared.}: array[256, uint8]
  let row = cint(blockIdx.x)
  let blk256 = cint(blockIdx.y)
  let tid = cint(threadIdx.x)
  if useReg128 != 0'i32:
    if row >= nRows:
      let g = tid shr 5'i32
      let l = tid and 31'i32
      if l == 0'i32:
        let gGlobal = blk256 * 8'i32 + g
        let rBlk = row shr 7'i32
        let lRow = row and 127'i32
        let nGrps32 = nCols shr 5'i32
        let dst = cast[ptr UncheckedArray[uint8]](dstData)
        if bits == 4'i32:
          let gb = (int64(rBlk) * int64(nGrps32) + int64(gGlobal)) * DraftReg128Q4GrpBytes
          cast[ptr uint16](addr dst[gb + int64(lRow * 2'i32)])[] = 0'u16
          cast[ptr uint64](addr dst[gb + 256'i64 + int64(lRow * 8'i32)])[] = 0'u64
          cast[ptr uint64](addr dst[gb + 1280'i64 + int64(lRow * 8'i32)])[] = 0'u64
        elif bits == 3'i32:
          let gb = (int64(rBlk) * int64(nGrps32) + int64(gGlobal)) * DraftReg128Q3GrpBytes
          cast[ptr uint16](addr dst[gb + int64(lRow * 2'i32)])[] = 0'u16
          cast[ptr uint32](addr dst[gb + 256'i64 + int64(lRow * 4'i32)])[] = 0'u32
          cast[ptr uint16](addr dst[gb + 768'i64 + int64(lRow * 2'i32)])[] = 0'u16
          cast[ptr uint32](addr dst[gb + 1024'i64 + int64(lRow * 4'i32)])[] = 0'u32
          cast[ptr uint16](addr dst[gb + 1536'i64 + int64(lRow * 2'i32)])[] = 0'u16
        else:
          let gb = (int64(rBlk) * int64(nGrps32) + int64(gGlobal)) * DraftReg128Q2GrpBytes
          cast[ptr uint16](addr dst[gb + int64(lRow * 2'i32)])[] = 0'u16
          cast[ptr uint32](addr dst[gb + 256'i64 + int64(lRow * 4'i32)])[] = 0'u32
          cast[ptr uint32](addr dst[gb + 768'i64 + int64(lRow * 4'i32)])[] = 0'u32
      return
  else:
    if row >= nRows:
      return
  let src = cast[ptr UncheckedArray[uint8]](srcData)
  let nBlocks256 = nCols div 256'i32
  let srcRow = if row >= baseCount: tailStart + (row - baseCount) else: row

  var val = 0.0'f32
  if srcQType == GgmlTypeQ6K.cint:
    let bs = (int64(srcRow) * int64(nBlocks256) + int64(blk256)) * 210'i64
    let half = tid shr 7'i32
    let r = tid and 127'i32
    let quad = r shr 5'i32
    let l = r and 31'i32
    let isOff = l shr 4'i32
    let qlByte = src[bs + int64(half * 64'i32 + (quad and 1'i32) * 32'i32 + l)]
    let qlNib = if quad < 2'i32: qlByte and 0x0F'u8 else: qlByte shr 4'u8
    let qhByte = src[bs + 128'i64 + int64(half * 32'i32 + l)]
    let qh2 = (qhByte shr uint8(quad * 2'i32)) and 3'u8
    let q = cint(qlNib or (qh2 shl 4'u8)) - 32'i32
    let sc = cfloat(cast[int8](src[bs + 192'i64 + int64(half * 8'i32 + quad * 2'i32 + isOff)]))
    let dScale = hippoHalfToFloat(uint16(src[bs + 208'i64]) or (uint16(src[bs + 209'i64]) shl 8))
    val = dScale * sc * cfloat(q)
  elif srcQType == GgmlTypeQ8_0.cint:
    let g = tid shr 5'i32
    let l = tid and 31'i32
    let bs = (int64(srcRow) * int64(nCols div 32'i32) + int64(blk256 * 8'i32 + g)) * 34'i64
    let dScale = hippoHalfToFloat(uint16(src[bs]) or (uint16(src[bs + 1'i64]) shl 8))
    val = dScale * cfloat(cast[int8](src[bs + 2'i64 + int64(l)]))
  elif srcQType == GgmlTypeQ4K.cint:
    let bs = (int64(srcRow) * int64(nBlocks256) + int64(blk256)) * 144'i64
    let grp = tid shr 6'i32
    let hiHalf = (tid shr 5'i32) and 1'i32
    let l = tid and 31'i32
    let isIdx = grp * 2'i32 + hiHalf
    var sc, mn: uint8
    getScaleMinK4Device(isIdx, cast[ptr UncheckedArray[uint8]](addr src[bs + 4'i64]), sc, mn)
    let dAll = hippoHalfToFloat(uint16(src[bs]) or (uint16(src[bs + 1'i64]) shl 8))
    let dMin = hippoHalfToFloat(uint16(src[bs + 2'i64]) or (uint16(src[bs + 3'i64]) shl 8))
    let qByte = src[bs + 16'i64 + int64(grp * 32'i32 + l)]
    let qNib = if hiHalf == 0'i32: qByte and 0x0F'u8 else: qByte shr 4'u8
    val = dAll * cfloat(sc) * cfloat(qNib) - dMin * cfloat(mn)
  elif srcQType == GgmlTypeQ5K.cint:
    let bs = (int64(srcRow) * int64(nBlocks256) + int64(blk256)) * 176'i64
    let grp = tid shr 6'i32
    let hiHalf = (tid shr 5'i32) and 1'i32
    let l = tid and 31'i32
    let isIdx = grp * 2'i32 + hiHalf
    var sc, mn: uint8
    getScaleMinK4Device(isIdx, cast[ptr UncheckedArray[uint8]](addr src[bs + 4'i64]), sc, mn)
    let dAll = hippoHalfToFloat(uint16(src[bs]) or (uint16(src[bs + 1'i64]) shl 8))
    let dMin = hippoHalfToFloat(uint16(src[bs + 2'i64]) or (uint16(src[bs + 3'i64]) shl 8))
    let qhByte = src[bs + 16'i64 + int64(l)]
    let qhBit = (qhByte shr uint8(isIdx)) and 1'u8
    let qByte = src[bs + 48'i64 + int64(grp * 32'i32 + l)]
    let qNib = if hiHalf == 0'i32: qByte and 0x0F'u8 else: qByte shr 4'u8
    val = dAll * cfloat(sc) * cfloat(qNib or (qhBit shl 4'u8)) - dMin * cfloat(mn)
  elif srcQType == GgmlTypeBF16.cint:
    let bs = (int64(srcRow) * int64(nCols) + int64(blk256 * 256'i32 + tid)) * 2'i64
    let u = uint32(src[bs]) or (uint32(src[bs + 1'i64]) shl 8)
    val = cast[cfloat](u shl 16'u32)

  sVal[tid] = val
  hippoSyncthreads()

  let g = tid shr 5'i32
  let l = tid and 31'i32
  var sumSq = 0.0'f32
  when HippoWarpSize >= 32:
    sumSq = warpReduceSum(val * val)
    sumSq = hippoShfl(sumSq, 0'i32)
  else:
    let gBase = g * 32'i32
    for i in 0'i32 ..< 32'i32:
      let v = sVal[gBase + i]
      sumSq = sumSq + v * v

  let meanSq = sumSq * (1.0'f32 / 32.0'f32)
  let rms = if meanSq > 1e-24'f32: meanSq * hippoRsqrtf(meanSq) else: 0.0'f32
  # Lloyd-Max optimal uniform mid-riser step sizes for Gaussian weights (4-level, 8-level, and 16-level).
  let stepMult = if bits == 4'i32: 0.3352'f32
                 elif bits == 3'i32: 0.5860'f32
                 else: 0.9956'f32
  let d16 = hippoFloatToHalf(rms * stepMult)
  let dReal = hippoHalfToFloat(d16)
  let invD = if dReal > 1e-12'f32: 1.0'f32 / dReal else: 0.0'f32

  var qVal: uint8
  if bits == 4'i32:
    let qf = val * invD + 8.0'f32
    qVal = if qf <= 0.0'f32: 0'u8 elif qf >= 15.0'f32: 15'u8 else: uint8(cint(qf))
  elif bits == 3'i32:
    let qf = val * invD + 4.0'f32
    qVal = if qf <= 0.0'f32: 0'u8 elif qf >= 7.0'f32: 7'u8 else: uint8(cint(qf))
  else:
    let qf = val * invD + 2.0'f32
    qVal = if qf <= 0.0'f32: 0'u8 elif qf >= 3.0'f32: 3'u8 else: uint8(cint(qf))

  sQ[tid] = qVal
  hippoSyncthreads()

  if l == 0'i32:
    let gGlobal = blk256 * 8'i32 + g
    let dst = cast[ptr UncheckedArray[uint8]](dstData)
    let gBase = g * 32'i32
    if useReg128 != 0'i32:
      let rBlk = row shr 7'i32
      let lRow = row and 127'i32
      let nGrps32 = nCols shr 5'i32
      if bits == 4'i32:
        let gb = (int64(rBlk) * int64(nGrps32) + int64(gGlobal)) * DraftReg128Q4GrpBytes
        cast[ptr uint16](addr dst[gb + int64(lRow * 2'i32)])[] = d16
        for h in 0'i32 ..< 2'i32:
          let hBase = gBase + h * 16'i32
          var wLo = 0'u32
          var wHi = 0'u32
          for p in 0'i32 ..< 4'i32:
            let sh = uint32(p * 4'i32)
            wLo = wLo or ((uint32(sQ[hBase + p * 2'i32]) and 15'u32) shl sh) or
                         ((uint32(sQ[hBase + p * 2'i32 + 1'i32]) and 15'u32) shl (16'u32 + sh))
            wHi = wHi or ((uint32(sQ[hBase + 8'i32 + p * 2'i32]) and 15'u32) shl sh) or
                         ((uint32(sQ[hBase + 8'i32 + p * 2'i32 + 1'i32]) and 15'u32) shl (16'u32 + sh))
          let halfOff = int64(h) * 1024'i64
          cast[ptr uint64](addr dst[gb + 256'i64 + halfOff + int64(lRow * 8'i32)])[] =
            uint64(wLo) or (uint64(wHi) shl 32'u64)
      elif bits == 3'i32:
        let gb = (int64(rBlk) * int64(nGrps32) + int64(gGlobal)) * DraftReg128Q3GrpBytes
        cast[ptr uint16](addr dst[gb + int64(lRow * 2'i32)])[] = d16
        for h in 0'i32 ..< 2'i32:
          let hBase = gBase + h * 16'i32
          var w0 = 0'u32
          w0 = w0 or (uint32(sQ[hBase + 0]) and 7'u32) or ((uint32(sQ[hBase + 1]) and 7'u32) shl 16'u32)
          w0 = w0 or ((uint32(sQ[hBase + 2]) and 7'u32) shl 3'u32) or ((uint32(sQ[hBase + 3]) and 7'u32) shl 19'u32)
          w0 = w0 or ((uint32(sQ[hBase + 4]) and 7'u32) shl 6'u32) or ((uint32(sQ[hBase + 5]) and 7'u32) shl 22'u32)
          w0 = w0 or ((uint32(sQ[hBase + 6]) and 7'u32) shl 9'u32) or ((uint32(sQ[hBase + 7]) and 7'u32) shl 25'u32)
          w0 = w0 or ((uint32(sQ[hBase + 8]) and 7'u32) shl 12'u32) or ((uint32(sQ[hBase + 9]) and 7'u32) shl 28'u32)
          let q14 = uint32(sQ[hBase + 14]) and 7'u32
          let q15 = uint32(sQ[hBase + 15]) and 7'u32
          w0 = w0 or ((q14 shr 2'u32) shl 15'u32) or ((q15 shr 2'u32) shl 31'u32)
          let loByte = (uint32(sQ[hBase + 10]) and 7'u32) or
                       ((uint32(sQ[hBase + 12]) and 7'u32) shl 3'u32) or
                       ((q14 and 3'u32) shl 6'u32)
          let hiByte = (uint32(sQ[hBase + 11]) and 7'u32) or
                       ((uint32(sQ[hBase + 13]) and 7'u32) shl 3'u32) or
                       ((q15 and 3'u32) shl 6'u32)
          let w1 = uint16(loByte or (hiByte shl 8'u32))
          let halfOff = int64(h) * 768'i64
          cast[ptr uint32](addr dst[gb + 256'i64 + halfOff + int64(lRow * 4'i32)])[] = w0
          cast[ptr uint16](addr dst[gb + 768'i64 + halfOff + int64(lRow * 2'i32)])[] = w1
      else:
        let gb = (int64(rBlk) * int64(nGrps32) + int64(gGlobal)) * DraftReg128Q2GrpBytes
        cast[ptr uint16](addr dst[gb + int64(lRow * 2'i32)])[] = d16
        for h in 0'i32 ..< 2'i32:
          let hBase = gBase + h * 16'i32
          var w0 = 0'u32
          for p in 0'i32 ..< 8'i32:
            let sh = uint32(p * 2'i32)
            w0 = w0 or ((uint32(sQ[hBase + p * 2'i32]) and 3'u32) shl sh) or
                       ((uint32(sQ[hBase + p * 2'i32 + 1'i32]) and 3'u32) shl (16'u32 + sh))
          let halfOff = int64(h) * 512'i64
          cast[ptr uint32](addr dst[gb + 256'i64 + halfOff + int64(lRow * 4'i32)])[] = w0
    else:
      let chunk = gGlobal shr 5'i32
      let gInChunk = gGlobal and 31'i32
      let chunkBytes = if bits == 4'i32: DraftQ4ChunkBytes.int64
                       elif bits == 3'i32: DraftQ3ChunkBytes.int64
                       else: DraftQ2ChunkBytes.int64
      let rowStride = int64(nCols div DraftChunkElems.cint) * chunkBytes
      let cBase = int64(row) * rowStride + int64(chunk) * chunkBytes
      var lo64 = 0'u64
      var hi64 = 0'u64
      var hi32 = 0'u32
      for i in 0'i32 ..< 32'i32:
        let qv = sQ[gBase + i]
        lo64 = lo64 or (uint64(qv and 3'u8) shl uint64(i * 2'i32))
        if bits == 4'i32:
          hi64 = hi64 or (uint64((qv shr 2'u8) and 3'u8) shl uint64(i * 2'i32))
        elif bits == 3'i32:
          hi32 = hi32 or (uint32((qv shr 2'u8) and 1'u8) shl uint32(i))
      cast[ptr uint16](addr dst[cBase + int64(gInChunk * 2'i32)])[] = d16
      cast[ptr uint64](addr dst[cBase + 64'i64 + int64(gInChunk * 8'i32)])[] = lo64
      if bits == 4'i32:
        cast[ptr uint64](addr dst[cBase + 320'i64 + int64(gInChunk * 8'i32)])[] = hi64
      elif bits == 3'i32:
        cast[ptr uint32](addr dst[cBase + 320'i64 + int64(gInChunk * 4'i32)])[] = hi32

when HippoWarpSize >= 32:
  template defineDraftLmHeadArgmaxKernel(procName: untyped, bitWidth: static int) =
    proc procName(partVal, partVal2: ptr cfloat, partIdx: ptr cint,
                  xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows: cint) {.hippoGlobal.} =
      ## Fused Q2_S32/Q3_S32/Q4_S32 Draft LM Head GEMV + per-block top-2 argmax (64 rows/block, zero-conflict LDS x).
      var sX {.hippoShared.}: array[32 * DraftLdsGrpStride, cfloat]
      var sBestVal {.hippoShared.}: array[8, cfloat]
      var sBestVal2 {.hippoShared.}: array[8, cfloat]
      var sBestIdx {.hippoShared.}: array[8, cint]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let rowBase = cint(blockIdx.x) * DraftArgmaxRowsPerBlock.cint + warpId * 8'i32
      let xArr = cast[ptr UncheckedArray[cfloat]](xData)
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let nChunks = nCols div DraftChunkElems.cint
      const ChunkBytes = when bitWidth == 4: DraftQ4ChunkBytes.int64
                         elif bitWidth == 3: DraftQ3ChunkBytes.int64
                         else: DraftQ2ChunkBytes.int64
      const NegBias = when bitWidth == 4: -7.5'f32
                      elif bitWidth == 3: -3.5'f32
                      else: -1.5'f32
      let rowStride = int64(nChunks) * ChunkBytes
      let gLoad = tid shr 3'i32
      let oLoad = (tid and 7'i32) * 4'i32
      let sLoadDst = gLoad * DraftLdsGrpStride.cint + oLoad
      let lBase = lane * DraftLdsGrpStride.cint

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32

      var chunk = 0'i32
      while chunk < nChunks:
        var lx0, lx1, lx2, lx3: cfloat
        loadX4(xArr, chunk * DraftChunkElems.cint + tid * 4'i32, lx0, lx1, lx2, lx3)
        sX[sLoadDst + 0'i32] = lx0; sX[sLoadDst + 1'i32] = lx1
        sX[sLoadDst + 2'i32] = lx2; sX[sLoadDst + 3'i32] = lx3
        hippoSyncthreads()

        var xSum = 0.0'f32
        block:
          var s0, s1, s2, s3: cfloat
          for k in 0'i32 ..< 8'i32:
            loadX4(sX, lBase + k * 4'i32, s0, s1, s2, s3)
            xSum = xSum + ((s0 + s1) + (s2 + s3))

        let cOff = int64(chunk) * ChunkBytes
        template evalRow(rOff: cint, acc: var cfloat) =
          block:
            let r = rowBase + rOff
            let safeR = if r < nRows: r else: nRows - 1'i32
            let cb = int64(safeR) * rowStride + cOff
            let d = hippoHalfToFloat(cast[ptr uint16](addr w[cb + int64(lane * 2'i32)])[])
            let qLo = hippoLoadU64(addr w[cb + 64'i64 + int64(lane * 8'i32)])
            var lo0 = uint32(qLo and 0xFFFFFFFF'u64)
            var lo1 = uint32(qLo shr 32'u64)
            when bitWidth == 4:
              let qHi = hippoLoadU64(addr w[cb + 320'i64 + int64(lane * 8'i32)])
              var hi0 = uint32(qHi and 0xFFFFFFFF'u64)
              var hi1 = uint32(qHi shr 32'u64)
            elif bitWidth == 3:
              var hiW = hippoLoadU32(addr w[cb + 320'i64 + int64(lane * 4'i32)])
            var dotQ = 0.0'f32
            template step4(loWord: var uint32, hiWord: var uint32, kOff: cint) =
              block:
                var xv0, xv1, xv2, xv3: cfloat
                loadX4(sX, lBase + kOff, xv0, xv1, xv2, xv3)
                when bitWidth == 4:
                  let q0 = (loWord and 3'u32) or ((hiWord and 3'u32) shl 2'u32)
                  let q1 = ((loWord shr 2'u32) and 3'u32) or (((hiWord shr 2'u32) and 3'u32) shl 2'u32)
                  let q2 = ((loWord shr 4'u32) and 3'u32) or (((hiWord shr 4'u32) and 3'u32) shl 2'u32)
                  let q3 = ((loWord shr 6'u32) and 3'u32) or (((hiWord shr 6'u32) and 3'u32) shl 2'u32)
                  hiWord = hiWord shr 8'u32
                elif bitWidth == 3:
                  let q0 = (loWord and 3'u32) or ((hiWord and 1'u32) shl 2'u32)
                  let q1 = ((loWord shr 2'u32) and 3'u32) or (((hiWord shr 1'u32) and 1'u32) shl 2'u32)
                  let q2 = ((loWord shr 4'u32) and 3'u32) or (((hiWord shr 2'u32) and 1'u32) shl 2'u32)
                  let q3 = ((loWord shr 6'u32) and 3'u32) or (((hiWord shr 3'u32) and 1'u32) shl 2'u32)
                  hiWord = hiWord shr 4'u32
                else:
                  let q0 = loWord and 3'u32
                  let q1 = (loWord shr 2'u32) and 3'u32
                  let q2 = (loWord shr 4'u32) and 3'u32
                  let q3 = (loWord shr 6'u32) and 3'u32
                loWord = loWord shr 8'u32
                dotQ = hippoFmaf(cfloat(q0), xv0, hippoFmaf(cfloat(q1), xv1,
                       hippoFmaf(cfloat(q2), xv2, hippoFmaf(cfloat(q3), xv3, dotQ))))
            when bitWidth == 4:
              step4(lo0, hi0, 0'i32); step4(lo0, hi0, 4'i32); step4(lo0, hi0, 8'i32); step4(lo0, hi0, 12'i32)
              step4(lo1, hi1, 16'i32); step4(lo1, hi1, 20'i32); step4(lo1, hi1, 24'i32); step4(lo1, hi1, 28'i32)
            elif bitWidth == 3:
              step4(lo0, hiW, 0'i32); step4(lo0, hiW, 4'i32); step4(lo0, hiW, 8'i32); step4(lo0, hiW, 12'i32)
              step4(lo1, hiW, 16'i32); step4(lo1, hiW, 20'i32); step4(lo1, hiW, 24'i32); step4(lo1, hiW, 28'i32)
            else:
              var dummyHi = 0'u32
              step4(lo0, dummyHi, 0'i32); step4(lo0, dummyHi, 4'i32); step4(lo0, dummyHi, 8'i32); step4(lo0, dummyHi, 12'i32)
              step4(lo1, dummyHi, 16'i32); step4(lo1, dummyHi, 20'i32); step4(lo1, dummyHi, 24'i32); step4(lo1, dummyHi, 28'i32)
            acc = hippoFmaf(d, hippoFmaf(NegBias, xSum, dotQ), acc)

        evalRow(0'i32, a0); evalRow(1'i32, a1); evalRow(2'i32, a2); evalRow(3'i32, a3)
        evalRow(4'i32, a4); evalRow(5'i32, a5); evalRow(6'i32, a6); evalRow(7'i32, a7)
        hippoSyncthreads()
        chunk = chunk + 1'i32

      let r0 = warpReduceSum(a0); let r1 = warpReduceSum(a1)
      let r2 = warpReduceSum(a2); let r3 = warpReduceSum(a3)
      let r4 = warpReduceSum(a4); let r5 = warpReduceSum(a5)
      let r6 = warpReduceSum(a6); let r7 = warpReduceSum(a7)
      if lane == 0'i32:
        var bVal = -1e30'f32
        var bVal2 = -1e30'f32
        var bIdx = 0'i32
        template upd(off: cint, v: cfloat) =
          let rr = rowBase + off
          if rr < nRows:
            if v > bVal:
              bVal2 = bVal
              bVal = v
              bIdx = rr
            elif v > bVal2:
              bVal2 = v
        upd(0'i32, r0); upd(1'i32, r1); upd(2'i32, r2); upd(3'i32, r3)
        upd(4'i32, r4); upd(5'i32, r5); upd(6'i32, r6); upd(7'i32, r7)
        sBestVal[warpId] = bVal
        sBestVal2[warpId] = bVal2
        sBestIdx[warpId] = bIdx
      hippoSyncthreads()
      if tid == 0'i32:
        var bVal = sBestVal[0]
        var bVal2 = sBestVal2[0]
        var bIdx = sBestIdx[0]
        for wIdx in 1'i32 ..< 8'i32:
          let v1 = sBestVal[wIdx]
          let v2 = sBestVal2[wIdx]
          if v1 > bVal:
            bVal2 = if bVal > v2: bVal else: v2
            bVal = v1
            bIdx = sBestIdx[wIdx]
          elif v1 > bVal2:
            bVal2 = v1
        cast[ptr UncheckedArray[cfloat]](partVal)[blockIdx.x] = bVal
        cast[ptr UncheckedArray[cfloat]](partVal2)[blockIdx.x] = bVal2
        cast[ptr UncheckedArray[cint]](partIdx)[blockIdx.x] = bIdx

  defineDraftLmHeadArgmaxKernel(draftLmHeadArgmaxQ2Kernel, 2)
  defineDraftLmHeadArgmaxKernel(draftLmHeadArgmaxQ3Kernel, 3)
  defineDraftLmHeadArgmaxKernel(draftLmHeadArgmaxQ4Kernel, 4)

else:
  proc draftLmHeadArgmaxSimpleKernel(partVal, partVal2: ptr cfloat, partIdx: ptr cint,
                                     xData: ptr cfloat, wData: ptr uint8,
                                     nCols, nRows, bits: cint) {.hippoGlobal.} =
    ## Scalar fallback Draft LM Head GEMV + top-2 argmax for SIMPLE CPU runtime.
    let blk = cint(blockIdx.x)
    let rStart = blk * DraftArgmaxRowsPerBlock.cint
    let rEnd = min(rStart + DraftArgmaxRowsPerBlock.cint, nRows)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let nChunks = nCols div DraftChunkElems.cint
    let chunkBytes = if bits == 4'i32: DraftQ4ChunkBytes.int64
                     elif bits == 3'i32: DraftQ3ChunkBytes.int64
                     else: DraftQ2ChunkBytes.int64
    let negBias = if bits == 4'i32: -7.5'f32
                  elif bits == 3'i32: -3.5'f32
                  else: -1.5'f32
    let rowStride = int64(nChunks) * chunkBytes
    var bVal = -1e30'f32
    var bVal2 = -1e30'f32
    var bIdx = 0'i32
    for row in rStart ..< rEnd:
      var acc = 0.0'f32
      for chunk in 0'i32 ..< nChunks:
        let cb = int64(row) * rowStride + int64(chunk) * chunkBytes
        for g in 0'i32 ..< 32'i32:
          let d = hippoHalfToFloat(cast[ptr uint16](addr w[cb + int64(g * 2'i32)])[])
          let qLo = cast[ptr uint64](addr w[cb + 64'i64 + int64(g * 8'i32)])[]
          let qHi64 = if bits == 4'i32: cast[ptr uint64](addr w[cb + 320'i64 + int64(g * 8'i32)])[] else: 0'u64
          let qHi = if bits == 3'i32: cast[ptr uint32](addr w[cb + 320'i64 + int64(g * 4'i32)])[] else: 0'u32
          let xBase = chunk * DraftChunkElems.cint + g * 32'i32
          var xSum = 0.0'f32
          var dotQ = 0.0'f32
          for i in 0'i32 ..< 32'i32:
            let xv = xArr[xBase + i]
            xSum = xSum + xv
            let q2 = uint32((qLo shr uint64(i * 2'i32)) and 3'u64)
            let q = if bits == 4'i32: q2 or (uint32((qHi64 shr uint64(i * 2'i32)) and 3'u64) shl 2'u32)
                    elif bits == 3'i32: q2 or (((qHi shr uint32(i)) and 1'u32) shl 2'u32)
                    else: q2
            dotQ = dotQ + cfloat(q) * xv
          acc = acc + d * (dotQ + negBias * xSum)
      if acc > bVal:
        bVal2 = bVal; bVal = acc; bIdx = row
      elif acc > bVal2:
        bVal2 = acc
    cast[ptr UncheckedArray[cfloat]](partVal)[blk] = bVal
    cast[ptr UncheckedArray[cfloat]](partVal2)[blk] = bVal2
    cast[ptr UncheckedArray[cint]](partIdx)[blk] = bIdx

proc draftArgmaxFinalizeKernel(resultOut: ptr cint, marginOut: ptr cfloat,
                               partVal, partVal2: ptr cfloat,
                               partIdx: ptr cint, nBlocks,
                               baseCount, tailStart: cint) {.hippoGlobal.} =
  ## Reduce per-block (val, val2, idx) pairs into resultOut[0] (mapped via optional shortlist) and marginOut[0].
  var sVal {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sVal2 {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sIdx {.hippoShared.}: array[GpuBlockSize, cint]
  let tid = cint(threadIdx.x)
  let pv = cast[ptr UncheckedArray[cfloat]](partVal)
  let pv2 = cast[ptr UncheckedArray[cfloat]](partVal2)
  let pi = cast[ptr UncheckedArray[cint]](partIdx)
  var bVal = -1e30'f32
  var bVal2 = -1e30'f32
  var bIdx = 0'i32
  var i = tid
  while i < nBlocks:
    let v1 = pv[i]
    let v2 = pv2[i]
    if v1 > bVal:
      bVal2 = if bVal > v2: bVal else: v2
      bVal = v1
      bIdx = pi[i]
    elif v1 > bVal2:
      bVal2 = v1
    i = i + GpuBlockSize.cint
  sVal[tid] = bVal
  sVal2[tid] = bVal2
  sIdx[tid] = bIdx
  hippoSyncthreads()
  var stride = GpuBlockSize.cint shr 1'i32
  while stride > 0'i32:
    if tid < stride:
      let ov1 = sVal[tid + stride]
      let ov2 = sVal2[tid + stride]
      if ov1 > sVal[tid]:
        let prev = sVal[tid]
        sVal2[tid] = if prev > ov2: prev else: ov2
        sVal[tid] = ov1
        sIdx[tid] = sIdx[tid + stride]
      elif ov1 > sVal2[tid]:
        sVal2[tid] = ov1
    hippoSyncthreads()
    stride = stride shr 1'i32
  if tid == 0'i32:
    let bestRow = sIdx[0]
    let mappedId = if bestRow >= baseCount: tailStart + (bestRow - baseCount) else: bestRow
    cast[ptr UncheckedArray[cint]](resultOut)[0] = mappedId
    if marginOut != nil:
      cast[ptr UncheckedArray[cfloat]](marginOut)[0] = sVal[0] - sVal2[0]

proc gpuQuantizeDraftLmHead*(dstBuf: pointer, mat: GpuQuantMatrix,
                             bits: int, stream: HippoStream,
                             draftRows = 0, baseCount = 0, tailStart = 0) =
  ## Quantize an on-GPU outputWeight matrix (or lossless BPE shortlist subset) into packed Q2/Q3/Q4 draft LM head format.
  if not canBuildDraftLmHead(mat, bits):
    raise newException(ValueError, "unsupported matrix or bitwidth for draft LM head")
  let effRows = if draftRows > 0: draftRows else: mat.nRows
  let effBase = if baseCount > 0: baseCount else: effRows
  let effTail = if tailStart > 0: tailStart else: effRows
  let useReg = draftLmHeadUsesReg128()
  let gridRows = if useReg:
    ((effRows + DraftReg128RowsPerBlock - 1) div DraftReg128RowsPerBlock) * DraftReg128RowsPerBlock
  else:
    effRows
  let grid = newDim3(uint32(gridRows), uint32(mat.nCols div 256))
  let blk = newDim3(256'u32)
  var dPtr = dstBuf; var sPtr = mat.buf.devPtr
  var nc = mat.nCols.cint; var nr = effRows.cint
  var qt = mat.qType.cint; var b = bits.cint
  var bc = effBase.cint; var ts = effTail.cint
  var ur = if useReg: 1'i32 else: 0'i32
  hippoLaunchKernel(quantizeToDraftLmHeadKernel, gridDim = grid, blockDim = blk, stream = stream,
                    args = hippoArgs(dPtr, sPtr, nc, nr, qt, b, bc, ts, ur))

const
  DraftBatchRowsPerBlock* = 16
  DraftBatchTileT* = 4
  DraftBatchLdsTokStride = 32 * DraftLdsGrpStride

when HippoWarpSize >= 32:
  template defineDraftLmHeadArgmaxTile4Kernel(procName: untyped, bitWidth: static int,
                                              wantLogitsOut: static bool = false) =
    proc procName(partVal, partVal2: ptr cfloat, partIdx: ptr cint,
                  logitsOut: ptr cfloat,
                  xData: ptr cfloat, wData: ptr uint8,
                  nCols, nRows, seqLen, nBlocksGrid: cint) {.hippoGlobal.} =
      ## Batched (Tile4) fused Q2_S32/Q3_S32/Q4_S32 Draft LM Head + per-block top-2 argmax (+ optional logits, 16 rows/block).
      var sX {.hippoShared.}: array[DraftBatchTileT * DraftBatchLdsTokStride, cfloat]
      var sBestVal {.hippoShared.}: array[DraftBatchTileT * 8, cfloat]
      var sBestVal2 {.hippoShared.}: array[DraftBatchTileT * 8, cfloat]
      var sBestIdx {.hippoShared.}: array[DraftBatchTileT * 8, cint]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let rowBase = cint(blockIdx.x) * DraftBatchRowsPerBlock.cint + warpId * 2'i32
      let tokBase = cint(blockIdx.y) * DraftBatchTileT.cint
      let nTok = min(DraftBatchTileT.cint, seqLen - tokBase)
      let xArr = cast[ptr UncheckedArray[cfloat]](xData)
      let w = cast[ptr UncheckedArray[uint8]](wData)
      let nChunks = nCols div DraftChunkElems.cint
      const ChunkBytes = when bitWidth == 4: DraftQ4ChunkBytes.int64
                         elif bitWidth == 3: DraftQ3ChunkBytes.int64
                         else: DraftQ2ChunkBytes.int64
      const NegBias = when bitWidth == 4: -7.5'f32
                      elif bitWidth == 3: -3.5'f32
                      else: -1.5'f32
      let rowStride = int64(nChunks) * ChunkBytes
      let gLoad = tid shr 3'i32
      let oLoad = (tid and 7'i32) * 4'i32
      let sLoadDst = gLoad * DraftLdsGrpStride.cint + oLoad
      let lBase = lane * DraftLdsGrpStride.cint

      var a00 = 0.0'f32; var a01 = 0.0'f32; var a02 = 0.0'f32; var a03 = 0.0'f32
      var a10 = 0.0'f32; var a11 = 0.0'f32; var a12 = 0.0'f32; var a13 = 0.0'f32

      var chunk = 0'i32
      while chunk < nChunks:
        let cXOff = chunk * DraftChunkElems.cint + tid * 4'i32
        var ti = 0'i32
        while ti < nTok:
          var lx0, lx1, lx2, lx3: cfloat
          loadX4(xArr, (tokBase + ti) * nCols + cXOff, lx0, lx1, lx2, lx3)
          let dstBase = ti * DraftBatchLdsTokStride.cint + sLoadDst
          sX[dstBase + 0'i32] = lx0; sX[dstBase + 1'i32] = lx1
          sX[dstBase + 2'i32] = lx2; sX[dstBase + 3'i32] = lx3
          ti = ti + 1'i32
        hippoSyncthreads()

        var xSum0 = 0.0'f32; var xSum1 = 0.0'f32; var xSum2 = 0.0'f32; var xSum3 = 0.0'f32
        template compSum(tokOff: static int, outSum: var cfloat) =
          if nTok > tokOff.cint:
            let tb = tokOff.cint * DraftBatchLdsTokStride.cint + lBase
            var s0, s1, s2, s3: cfloat
            var kk = 0'i32
            while kk < 32'i32:
              loadX4(sX, tb + kk, s0, s1, s2, s3)
              outSum = outSum + ((s0 + s1) + (s2 + s3))
              kk = kk + 4'i32
        compSum(0, xSum0); compSum(1, xSum1); compSum(2, xSum2); compSum(3, xSum3)

        let cOff = int64(chunk) * ChunkBytes
        template evalRow2(rOff: cint, ac0, ac1, ac2, ac3: var cfloat) =
          block:
            let r = rowBase + rOff
            let safeR = if r < nRows: r else: nRows - 1'i32
            let cb = int64(safeR) * rowStride + cOff
            let d = hippoHalfToFloat(cast[ptr uint16](addr w[cb + int64(lane * 2'i32)])[])
            var qLoCur = hippoLoadU64(addr w[cb + 64'i64 + int64(lane * 8'i32)])
            when bitWidth == 4:
              var hi64 = hippoLoadU64(addr w[cb + 320'i64 + int64(lane * 8'i32)])
            elif bitWidth == 3:
              var hiW = hippoLoadU32(addr w[cb + 320'i64 + int64(lane * 4'i32)])
            var dot0 = 0.0'f32; var dot1 = 0.0'f32; var dot2 = 0.0'f32; var dot3 = 0.0'f32
            var kOff = 0'i32
            while kOff < 32'i32:
              let bLo = uint32(qLoCur and 0xFF'u64)
              qLoCur = qLoCur shr 8'u64
              when bitWidth == 4:
                let bHi = uint32(hi64 and 0xFF'u64)
                hi64 = hi64 shr 8'u64
                let f0 = cfloat((bLo and 3'u32) or ((bHi and 3'u32) shl 2'u32))
                let f1 = cfloat(((bLo shr 2'u32) and 3'u32) or (((bHi shr 2'u32) and 3'u32) shl 2'u32))
                let f2 = cfloat(((bLo shr 4'u32) and 3'u32) or (((bHi shr 4'u32) and 3'u32) shl 2'u32))
                let f3 = cfloat(((bLo shr 6'u32) and 3'u32) or (((bHi shr 6'u32) and 3'u32) shl 2'u32))
              elif bitWidth == 3:
                let f0 = cfloat((bLo and 3'u32) or ((hiW and 1'u32) shl 2'u32))
                let f1 = cfloat(((bLo shr 2'u32) and 3'u32) or (((hiW shr 1'u32) and 1'u32) shl 2'u32))
                let f2 = cfloat(((bLo shr 4'u32) and 3'u32) or (((hiW shr 2'u32) and 1'u32) shl 2'u32))
                let f3 = cfloat(((bLo shr 6'u32) and 3'u32) or (((hiW shr 3'u32) and 1'u32) shl 2'u32))
                hiW = hiW shr 4'u32
              else:
                let f0 = cfloat(bLo and 3'u32)
                let f1 = cfloat((bLo shr 2'u32) and 3'u32)
                let f2 = cfloat((bLo shr 4'u32) and 3'u32)
                let f3 = cfloat((bLo shr 6'u32) and 3'u32)
              var xv0, xv1, xv2, xv3: cfloat
              loadX4(sX, lBase + kOff, xv0, xv1, xv2, xv3)
              dot0 = hippoFmaf(f0, xv0, hippoFmaf(f1, xv1, hippoFmaf(f2, xv2, hippoFmaf(f3, xv3, dot0))))
              if nTok > 1'i32:
                loadX4(sX, DraftBatchLdsTokStride.cint + lBase + kOff, xv0, xv1, xv2, xv3)
                dot1 = hippoFmaf(f0, xv0, hippoFmaf(f1, xv1, hippoFmaf(f2, xv2, hippoFmaf(f3, xv3, dot1))))
              if nTok > 2'i32:
                loadX4(sX, (2 * DraftBatchLdsTokStride).cint + lBase + kOff, xv0, xv1, xv2, xv3)
                dot2 = hippoFmaf(f0, xv0, hippoFmaf(f1, xv1, hippoFmaf(f2, xv2, hippoFmaf(f3, xv3, dot2))))
              if nTok > 3'i32:
                loadX4(sX, (3 * DraftBatchLdsTokStride).cint + lBase + kOff, xv0, xv1, xv2, xv3)
                dot3 = hippoFmaf(f0, xv0, hippoFmaf(f1, xv1, hippoFmaf(f2, xv2, hippoFmaf(f3, xv3, dot3))))
              kOff = kOff + 4'i32
            ac0 = hippoFmaf(d, hippoFmaf(NegBias, xSum0, dot0), ac0)
            if nTok > 1'i32:
              ac1 = hippoFmaf(d, hippoFmaf(NegBias, xSum1, dot1), ac1)
            if nTok > 2'i32:
              ac2 = hippoFmaf(d, hippoFmaf(NegBias, xSum2, dot2), ac2)
            if nTok > 3'i32:
              ac3 = hippoFmaf(d, hippoFmaf(NegBias, xSum3, dot3), ac3)

        evalRow2(0'i32, a00, a01, a02, a03)
        when defined(HippoRuntime) and HippoRuntime == "HIP":
          wmmaSchedBarrierDev()
        evalRow2(1'i32, a10, a11, a12, a13)
        hippoSyncthreads()
        chunk = chunk + 1'i32

      template reduceTok(tokOff: static int, v0, v1: cfloat) =
        if nTok > tokOff.cint:
          let r0 = warpReduceSum(v0); let r1 = warpReduceSum(v1)
          if lane == 0'i32:
            var bVal = -1e30'f32
            var bVal2 = -1e30'f32
            var bIdx = 0'i32
            template upd(off: cint, v: cfloat) =
              let rr = rowBase + off
              if rr < nRows:
                when wantLogitsOut:
                  cast[ptr UncheckedArray[cfloat]](logitsOut)[int64(tokBase + tokOff.cint) * int64(nRows) + int64(rr)] = v
                if v > bVal:
                  bVal2 = bVal
                  bVal = v
                  bIdx = rr
                elif v > bVal2:
                  bVal2 = v
            upd(0'i32, r0); upd(1'i32, r1)
            let sOff = tokOff.cint * 8'i32 + warpId
            sBestVal[sOff] = bVal
            sBestVal2[sOff] = bVal2
            sBestIdx[sOff] = bIdx
      reduceTok(0, a00, a10)
      reduceTok(1, a01, a11)
      reduceTok(2, a02, a12)
      reduceTok(3, a03, a13)
      hippoSyncthreads()

      if tid < nTok:
        let sBase = tid * 8'i32
        var bVal = sBestVal[sBase]
        var bVal2 = sBestVal2[sBase]
        var bIdx = sBestIdx[sBase]
        for wIdx in 1'i32 ..< 8'i32:
          let v1 = sBestVal[sBase + wIdx]
          let v2 = sBestVal2[sBase + wIdx]
          if v1 > bVal:
            bVal2 = if bVal > v2: bVal else: v2
            bVal = v1
            bIdx = sBestIdx[sBase + wIdx]
          elif v1 > bVal2:
            bVal2 = v1
        let outPos = (tokBase + tid) * nBlocksGrid + cint(blockIdx.x)
        cast[ptr UncheckedArray[cfloat]](partVal)[outPos] = bVal
        cast[ptr UncheckedArray[cfloat]](partVal2)[outPos] = bVal2
        cast[ptr UncheckedArray[cint]](partIdx)[outPos] = bIdx

  defineDraftLmHeadArgmaxTile4Kernel(draftLmHeadArgmaxQ2Tile4Kernel, 2, false)
  defineDraftLmHeadArgmaxTile4Kernel(draftLmHeadArgmaxQ3Tile4Kernel, 3, false)
  defineDraftLmHeadArgmaxTile4Kernel(draftLmHeadArgmaxQ4Tile4Kernel, 4, false)
  defineDraftLmHeadArgmaxTile4Kernel(draftLmHeadLogitsQ2Tile4Kernel, 2, true)
  defineDraftLmHeadArgmaxTile4Kernel(draftLmHeadLogitsQ3Tile4Kernel, 3, true)
  defineDraftLmHeadArgmaxTile4Kernel(draftLmHeadLogitsQ4Tile4Kernel, 4, true)

  when HasWmma16:
    const
      DraftBatchWmmaRowsPerBlock* = 64
      DraftBatchWmmaTileT* = 16

    template defineDraftLmHeadArgmaxWmma64x16Kernel(procName: untyped, is3Bit: static bool) =
      proc procName(partVal, partVal2: ptr cfloat, partIdx: ptr cint,
                    xData: ptr cfloat, wData: ptr uint8,
                    nCols, nRows, seqLen, nBlocksGrid: cint) {.hippoGlobal.} =
        ## PipeW 256T K-split2 WMMA 64x16 Q2_S32/Q3_S32 Draft LM Head + fused per-block top-2 argmax.
        var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
        var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
        var sRed {.hippoShared.}: array[64 * 16, cfloat]
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let warpM = warpId shr 1'i32
        let warpK = warpId and 1'i32
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32
        let rowBase = cint(blockIdx.x) * 64'i32
        let tokBase = cint(blockIdx.y) * 16'i32
        let nTok = min(16'i32, seqLen - tokBase)
        let lr = tid shr 2'i32
        let g2 = (tid shr 1'i32) and 1'i32
        let h16 = tid and 1'i32
        let gRow = rowBase + lr
        let okRow = gRow < nRows
        let xTok = tid shr 4'i32
        let xCol4 = (tid and 15'i32) * 4'i32
        let gTok = tokBase + xTok
        let w = cast[ptr UncheckedArray[uint8]](wData)
        let x = cast[ptr UncheckedArray[cfloat]](xData)
        const ChunkBytes = when is3Bit: DraftQ3ChunkBytes.int64 else: DraftQ2ChunkBytes.int64
        const Bias = when is3Bit: 3.5'f32 else: 1.5'f32
        let nChunks = nCols div DraftChunkElems.cint
        let rowStride = int64(nChunks) * ChunkBytes
        let rBase = int64(gRow) * rowStride
        let oLo = int(lr) * WmmaStride64 + int(g2 * 32'i32 + h16 * 16'i32)
        let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64 + int(warpK * 32'i32)
        let bRowBase = int(lane16) * WmmaStride64 + int(warpK * 32'i32)
        let xDst = int(xTok) * WmmaStride64 + int(xCol4)

        var dVal = 0.0'f32
        var qLo32 = 0'u32
        when is3Bit:
          var qHi16 = 0'u32
        template pfDraft(kc: cint) =
          if okRow:
            let ch = kc shr 10'i32
            let grp = ((kc shr 5'i32) and 31'i32) + g2
            let cb = rBase + int64(ch) * ChunkBytes
            dVal = hippoHalfToFloat(cast[ptr uint16](addr w[cb + int64(grp * 2'i32)])[])
            qLo32 = hippoLoadU32(addr w[cb + 64'i64 + int64(grp * 8'i32 + h16 * 4'i32)])
            when is3Bit:
              qHi16 = uint32(cast[ptr uint16](addr w[cb + 320'i64 + int64(grp * 4'i32 + h16 * 2'i32)])[])

        pfDraft(0'i32)
        var acc = hippoWmmaZeroF32()
        var kCol = 0'i32
        while kCol < nCols:
          if okRow:
            template unpack4(loSh, hiSh: static uint32, off: static int) =
              block:
                when is3Bit:
                  let w0 = dVal * (cfloat(((qLo32 shr loSh) and 3'u32) or (((qHi16 shr hiSh) and 1'u32) shl 2'u32)) - Bias)
                  let w1 = dVal * (cfloat(((qLo32 shr (loSh + 2'u32)) and 3'u32) or (((qHi16 shr (hiSh + 1'u32)) and 1'u32) shl 2'u32)) - Bias)
                  let w2 = dVal * (cfloat(((qLo32 shr (loSh + 4'u32)) and 3'u32) or (((qHi16 shr (hiSh + 2'u32)) and 1'u32) shl 2'u32)) - Bias)
                  let w3 = dVal * (cfloat(((qLo32 shr (loSh + 6'u32)) and 3'u32) or (((qHi16 shr (hiSh + 3'u32)) and 1'u32) shl 2'u32)) - Bias)
                else:
                  let w0 = dVal * (cfloat((qLo32 shr loSh) and 3'u32) - Bias)
                  let w1 = dVal * (cfloat((qLo32 shr (loSh + 2'u32)) and 3'u32) - Bias)
                  let w2 = dVal * (cfloat((qLo32 shr (loSh + 4'u32)) and 3'u32) - Bias)
                  let w3 = dVal * (cfloat((qLo32 shr (loSh + 6'u32)) and 3'u32) - Bias)
                cast[ptr uint64](addr sW[oLo + off])[] = wmmaPackHalf4Dev(w0, w1, w2, w3)
            unpack4(0'u32, 0'u32, 0)
            unpack4(8'u32, 4'u32, 4)
            unpack4(16'u32, 8'u32, 8)
            unpack4(24'u32, 12'u32, 12)
          else:
            cast[ptr uint64](addr sW[oLo + 0])[] = 0'u64
            cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oLo + 8])[] = 0'u64
            cast[ptr uint64](addr sW[oLo + 12])[] = 0'u64
          if gTok < seqLen:
            var v0, v1, v2, v3: cfloat
            loadX4(x, gTok * nCols + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
          else:
            cast[ptr uint64](addr sX[xDst])[] = 0'u64
          hippoSyncthreads()

          let nxtCol = kCol + 64'i32
          if nxtCol < nCols:
            pfDraft(nxtCol)
          template sk(ko: static int) =
            var fa {.noinit.}: HippoWmmaHalf16
            var fb {.noinit.}: HippoWmmaHalf16
            wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
            wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
            acc = hippoWmmaF32_16x16x16_f16(fb, fa, acc)
          sk(0)
          sk(16)
          hippoSyncthreads()
          kCol = nxtCol

        let lrOut = warpM * 16'i32 + lane16
        if warpK == 1'i32:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
        hippoSyncthreads()
        if warpK == 0'i32:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            let sIdx = int(lrOut) * 16 + int(lt)
            sRed[sIdx] = hippoWmmaGetF32(acc, i) + sRed[sIdx]
        hippoSyncthreads()

        if tid < nTok:
          var bVal = -1e30'f32
          var bVal2 = -1e30'f32
          var bIdx = 0'i32
          var r = 0'i32
          while r < 64'i32:
            let rr = rowBase + r
            if rr < nRows:
              let v = sRed[int(r) * 16 + int(tid)]
              if v > bVal:
                bVal2 = bVal
                bVal = v
                bIdx = rr
              elif v > bVal2:
                bVal2 = v
            r = r + 1'i32
          let outPos = (tokBase + tid) * nBlocksGrid + cint(blockIdx.x)
          cast[ptr UncheckedArray[cfloat]](partVal)[outPos] = bVal
          cast[ptr UncheckedArray[cfloat]](partVal2)[outPos] = bVal2
          cast[ptr UncheckedArray[cint]](partIdx)[outPos] = bIdx

    defineDraftLmHeadArgmaxWmma64x16Kernel(draftLmHeadArgmaxQ2Wmma64x16Kernel, false)
    defineDraftLmHeadArgmaxWmma64x16Kernel(draftLmHeadArgmaxQ3Wmma64x16Kernel, true)

    template draftUnpackQ4ToFrag16(frag: var HippoWmmaHalf16, w0, w1: uint32, d16: uint16) =
      ## Unpack 16 4-bit values directly into a HippoWmmaHalf16 fragment using IEEE FP16 0x6000 (512.0, ULP 0.5).
      draftUnpackQ4ToFrag16Dev(addr frag, w0, w1, d16)

    template draftUnpackQ3ToFrag16(frag: var HippoWmmaHalf16, w0, w1: uint32, d16: uint16) =
      ## Unpack 16 3-bit values directly into a HippoWmmaHalf16 fragment using IEEE FP16 0x6000 (512.0, ULP 0.5).
      draftUnpackQ3ToFrag16Dev(addr frag, w0, w1, d16)

    template draftUnpackQ2ToFrag16(frag: var HippoWmmaHalf16, w0: uint32, d16: uint16) =
      ## Unpack 16 2-bit values directly into a HippoWmmaHalf16 fragment using IEEE FP16 0x6000 (512.0, ULP 0.5).
      draftUnpackQ2ToFrag16Dev(addr frag, w0, d16)

    template defineDraftLmHeadReg128_256TKernel(procName: untyped, bitWidth: static int,
                                                wantLogitsOut: static bool = false) =
      proc procName(partVal, partVal2: ptr cfloat, partIdx: ptr cint,
                    logitsOut: ptr cfloat,
                    xData: ptr cfloat, wData: ptr uint8,
                    nCols, nRows, seqLen, nBlocksGrid: cint) {.hippoGlobal.} =
        ## Opt #120/#151/#155: 256T (8-warp, 128 rows/block) ZERO-sW Register-Direct Q2/Q3/Q4 WMMA Draft LM Head + top-2 argmax (+ optional logits).
        var sX {.hippoShared16.}: array[16 * DraftRegSXStride256, uint16]
        var sBestVal {.hippoShared.}: array[8 * 16, cfloat]
        var sBestVal2 {.hippoShared.}: array[8 * 16, cfloat]
        var sBestIdx {.hippoShared.}: array[8 * 16, cint]
        let tid = cint(threadIdx.x)
        let warpM = tid shr 5'i32
        let lane = tid and 31'i32
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32
        let rowBase = cint(blockIdx.x) * 128'i32
        let tokBase = cint(blockIdx.y) * 16'i32
        let nTok = min(16'i32, seqLen - tokBase)
        let lRow = warpM * 16'i32 + lane16
        let gRow = rowBase + lRow
        let w = cast[ptr UncheckedArray[uint8]](wData)
        let x = cast[ptr UncheckedArray[cfloat]](xData)
        let nGrps32 = nCols shr 5'i32
        const GrpBytes = when bitWidth == 4: DraftReg128Q4GrpBytes
                         elif bitWidth == 3: DraftReg128Q3GrpBytes
                         else: DraftReg128Q2GrpBytes
        const HalfStride = when bitWidth == 4: 1024'i64
                           elif bitWidth == 3: 768'i64
                           else: 512'i64
        let blkBase = int64(blockIdx.x) * int64(nGrps32) * GrpBytes
        let bRowBase = int(lane16) * DraftRegSXStride256
        let xTok = tid shr 4'i32
        let xCol16 = (tid and 15'i32) * 16'i32
        let gTok = tokBase + xTok
        let xDstBase = int(xTok) * DraftRegSXStride256 + int(xCol16)
        let halfOff = int64(laneHi) * HalfStride
        let dRowOff = int64(lRow * 2'i32)
        when bitWidth == 4:
          let w64RowOff = 256'i64 + halfOff + int64(lRow * 8'i32)
        else:
          let w0RowOff = 256'i64 + halfOff + int64(lRow * 4'i32)
          when bitWidth == 3:
            let w1RowOff = 768'i64 + halfOff + int64(lRow * 2'i32)

        var dCur: uint16
        var w0Cur: uint32
        when bitWidth >= 3:
          var w1Cur: uint32
        template pfG(gIdx: cint) =
          let gb = blkBase + int64(gIdx) * GrpBytes
          dCur = cast[ptr uint16](addr w[gb + dRowOff])[]
          when bitWidth == 4:
            let w64 = hippoLoadU64(addr w[gb + w64RowOff])
            w0Cur = uint32(w64 and 0xFFFF_FFFF'u64)
            w1Cur = uint32(w64 shr 32'u64)
          else:
            w0Cur = hippoLoadU32(addr w[gb + w0RowOff])
            when bitWidth == 3:
              w1Cur = uint32(cast[ptr uint16](addr w[gb + w1RowOff])[])

        pfG(0'i32)
        var acc = hippoWmmaZeroF32()
        var kChunk = 0'i32
        while kChunk < nCols:
          if gTok < seqLen:
            let xSrc = gTok * nCols + kChunk + xCol16
            for j in 0 ..< 4:
              var v0, v1, v2, v3: cfloat
              loadX4(x, xSrc + cint(j * 4), v0, v1, v2, v3)
              wmmaStoreHalf4U64(sX, xDstBase + j * 4, v0, v1, v2, v3)
          else:
            for j in 0 ..< 4:
              cast[ptr uint64](addr sX[xDstBase + j * 4])[] = 0'u64
          hippoSyncthreads()

          let gStart = kChunk shr 5'i32
          var g = 0'i32
          while g < 8'i32:
            let dUse = dCur
            let myW0 = w0Cur
            when bitWidth >= 3:
              let myW1 = w1Cur
            let nxtG = gStart + g + 1'i32
            if nxtG < nGrps32:
              pfG(nxtG)
            let othW0 = cast[uint32](hippoShflXor(cast[cint](myW0), 16'i32))
            let w0A = if laneHi == 0'i32: myW0 else: othW0
            let w0B = if laneHi == 0'i32: othW0 else: myW0
            when bitWidth >= 3:
              let othW1 = cast[uint32](hippoShflXor(cast[cint](myW1), 16'i32))
              let w1A = if laneHi == 0'i32: myW1 else: othW1
              let w1B = if laneHi == 0'i32: othW1 else: myW1
            let ko = int(g * 32'i32)
            var fa0 {.noinit.}: HippoWmmaHalf16
            var fb0 {.noinit.}: HippoWmmaHalf16
            when bitWidth == 4:
              draftUnpackQ4ToFrag16(fa0, w0A, w1A, dUse)
            elif bitWidth == 3:
              draftUnpackQ3ToFrag16(fa0, w0A, w1A, dUse)
            else:
              draftUnpackQ2ToFrag16(fa0, w0A, dUse)
            wmmaLoadFrag16Vec(fb0, addr sX[bRowBase + ko])
            acc = hippoWmmaF32_16x16x16_f16(fb0, fa0, acc)
            var fa1 {.noinit.}: HippoWmmaHalf16
            var fb1 {.noinit.}: HippoWmmaHalf16
            when bitWidth == 4:
              draftUnpackQ4ToFrag16(fa1, w0B, w1B, dUse)
            elif bitWidth == 3:
              draftUnpackQ3ToFrag16(fa1, w0B, w1B, dUse)
            else:
              draftUnpackQ2ToFrag16(fa1, w0B, dUse)
            wmmaLoadFrag16Vec(fb1, addr sX[bRowBase + ko + 16])
            acc = hippoWmmaF32_16x16x16_f16(fb1, fa1, acc)
            g = g + 1'i32
          hippoSyncthreads()
          kChunk = kChunk + 256'i32

        let okRow = gRow < nRows
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          var b1 = if okRow: hippoWmmaGetF32(acc, i) else: -1e30'f32
          when wantLogitsOut:
            if okRow and lt < nTok:
              cast[ptr UncheckedArray[cfloat]](logitsOut)[int64(tokBase + lt) * int64(nRows) + int64(gRow)] = b1
          var b2 = -1e30'f32
          var bi = gRow
          template shflMerge(mask: static int32) =
            let o1 = hippoShflXor(b1, mask)
            let o2 = hippoShflXor(b2, mask)
            let oi = hippoShflXor(bi, mask)
            if o1 > b1:
              b2 = if b1 > o2: b1 else: o2
              b1 = o1
              bi = oi
            elif o1 > b2:
              b2 = o1
          shflMerge(8'i32); shflMerge(4'i32); shflMerge(2'i32); shflMerge(1'i32)
          if lane16 == 0'i32:
            sBestVal[int(warpM) * 16 + int(lt)] = b1
            sBestVal2[int(warpM) * 16 + int(lt)] = b2
            sBestIdx[int(warpM) * 16 + int(lt)] = bi
        hippoSyncthreads()
        if tid < nTok:
          var b1 = sBestVal[int(tid)]
          var b2 = sBestVal2[int(tid)]
          var bi = sBestIdx[int(tid)]
          for wm in 1 ..< 8:
            let o1 = sBestVal[wm * 16 + int(tid)]
            let o2 = sBestVal2[wm * 16 + int(tid)]
            if o1 > b1:
              b2 = if b1 > o2: b1 else: o2
              b1 = o1
              bi = sBestIdx[wm * 16 + int(tid)]
            elif o1 > b2:
              b2 = o1
          let outPos = (tokBase + tid) * nBlocksGrid + cint(blockIdx.x)
          cast[ptr UncheckedArray[cfloat]](partVal)[outPos] = b1
          cast[ptr UncheckedArray[cfloat]](partVal2)[outPos] = b2
          cast[ptr UncheckedArray[cint]](partIdx)[outPos] = bi

    template defineDraftLmHeadReg128_128T2RKernel(procName: untyped, bitWidth: static int,
                                                  wantLogitsOut: static bool = false) =
      proc procName(partVal, partVal2: ptr cfloat, partIdx: ptr cint,
                    logitsOut: ptr cfloat,
                    xData: ptr cfloat, wData: ptr uint8,
                    nCols, nRows, seqLen, nBlocksGrid: cint) {.hippoGlobal.} =
        ## Opt #120/#151/#155: 128T (4-warp x 2 row-tiles = 128 rows/block) ZERO-sW Register-Direct Q2/Q3/Q4 WMMA Draft LM Head (+ optional logits).
        var sX {.hippoShared16.}: array[16 * DraftRegSXStride256, uint16]
        var sBestVal {.hippoShared.}: array[4 * 16, cfloat]
        var sBestVal2 {.hippoShared.}: array[4 * 16, cfloat]
        var sBestIdx {.hippoShared.}: array[4 * 16, cint]
        let tid = cint(threadIdx.x)
        let warpM = tid shr 5'i32
        let lane = tid and 31'i32
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32
        let rowBase = cint(blockIdx.x) * 128'i32
        let tokBase = cint(blockIdx.y) * 16'i32
        let nTok = min(16'i32, seqLen - tokBase)
        let lRow0 = warpM * 16'i32 + lane16
        let lRow1 = lRow0 + 64'i32
        let gRow0 = rowBase + lRow0
        let gRow1 = rowBase + lRow1
        let w = cast[ptr UncheckedArray[uint8]](wData)
        let x = cast[ptr UncheckedArray[cfloat]](xData)
        let nGrps32 = nCols shr 5'i32
        const GrpBytes = when bitWidth == 4: DraftReg128Q4GrpBytes
                         elif bitWidth == 3: DraftReg128Q3GrpBytes
                         else: DraftReg128Q2GrpBytes
        const HalfStride = when bitWidth == 4: 1024'i64
                           elif bitWidth == 3: 768'i64
                           else: 512'i64
        let blkBase = int64(blockIdx.x) * int64(nGrps32) * GrpBytes
        let bRowBase = int(lane16) * DraftRegSXStride256
        let xTok = tid shr 3'i32
        let xCol32 = (tid and 7'i32) * 32'i32
        let gTok = tokBase + xTok
        let xDstBase = int(xTok) * DraftRegSXStride256 + int(xCol32)
        let halfOff = int64(laneHi) * HalfStride
        let dRow0 = int64(lRow0 * 2'i32); let dRow1 = int64(lRow1 * 2'i32)
        when bitWidth == 4:
          let w64R0 = 256'i64 + halfOff + int64(lRow0 * 8'i32)
          let w64R1 = 256'i64 + halfOff + int64(lRow1 * 8'i32)
        else:
          let w0R0 = 256'i64 + halfOff + int64(lRow0 * 4'i32)
          let w0R1 = 256'i64 + halfOff + int64(lRow1 * 4'i32)
          when bitWidth == 3:
            let w1R0 = 768'i64 + halfOff + int64(lRow0 * 2'i32)
            let w1R1 = 768'i64 + halfOff + int64(lRow1 * 2'i32)

        var dC0, dC1: uint16
        var w0C0, w0C1: uint32
        when bitWidth >= 3:
          var w1C0, w1C1: uint32
        template pfG2(gIdx: cint) =
          let gb = blkBase + int64(gIdx) * GrpBytes
          dC0 = cast[ptr uint16](addr w[gb + dRow0])[]
          dC1 = cast[ptr uint16](addr w[gb + dRow1])[]
          when bitWidth == 4:
            let w64_0 = hippoLoadU64(addr w[gb + w64R0])
            let w64_1 = hippoLoadU64(addr w[gb + w64R1])
            w0C0 = uint32(w64_0 and 0xFFFF_FFFF'u64)
            w1C0 = uint32(w64_0 shr 32'u64)
            w0C1 = uint32(w64_1 and 0xFFFF_FFFF'u64)
            w1C1 = uint32(w64_1 shr 32'u64)
          else:
            w0C0 = hippoLoadU32(addr w[gb + w0R0])
            w0C1 = hippoLoadU32(addr w[gb + w0R1])
            when bitWidth == 3:
              w1C0 = uint32(cast[ptr uint16](addr w[gb + w1R0])[])
              w1C1 = uint32(cast[ptr uint16](addr w[gb + w1R1])[])

        pfG2(0'i32)
        var acc0 = hippoWmmaZeroF32()
        var acc1 = hippoWmmaZeroF32()
        var kChunk = 0'i32
        while kChunk < nCols:
          if gTok < seqLen:
            let xSrc = gTok * nCols + kChunk + xCol32
            for j in 0 ..< 8:
              var v0, v1, v2, v3: cfloat
              loadX4(x, xSrc + cint(j * 4), v0, v1, v2, v3)
              wmmaStoreHalf4U64(sX, xDstBase + j * 4, v0, v1, v2, v3)
          else:
            for j in 0 ..< 8:
              cast[ptr uint64](addr sX[xDstBase + j * 4])[] = 0'u64
          hippoSyncthreads()

          let gStart = kChunk shr 5'i32
          var g = 0'i32
          while g < 8'i32:
            let dU0 = dC0; let dU1 = dC1
            let aW0 = w0C0; let bW0 = w0C1
            when bitWidth >= 3:
              let aW1 = w1C0; let bW1 = w1C1
            let nxtG = gStart + g + 1'i32
            if nxtG < nGrps32:
              pfG2(nxtG)
            let ko = int(g * 32'i32)
            var fb0 {.noinit.}: HippoWmmaHalf16
            var fb1 {.noinit.}: HippoWmmaHalf16
            wmmaLoadFrag16Vec(fb0, addr sX[bRowBase + ko])
            wmmaLoadFrag16Vec(fb1, addr sX[bRowBase + ko + 16])

            block:
              let othW0 = cast[uint32](hippoShflXor(cast[cint](aW0), 16'i32))
              var fa0 {.noinit.}: HippoWmmaHalf16
              var fa1 {.noinit.}: HippoWmmaHalf16
              when bitWidth == 4:
                let othW1 = cast[uint32](hippoShflXor(cast[cint](aW1), 16'i32))
                draftUnpackQ4ToFrag16(fa0, (if laneHi == 0'i32: aW0 else: othW0), (if laneHi == 0'i32: aW1 else: othW1), dU0)
                acc0 = hippoWmmaF32_16x16x16_f16(fb0, fa0, acc0)
                draftUnpackQ4ToFrag16(fa1, (if laneHi == 0'i32: othW0 else: aW0), (if laneHi == 0'i32: othW1 else: aW1), dU0)
                acc0 = hippoWmmaF32_16x16x16_f16(fb1, fa1, acc0)
              elif bitWidth == 3:
                let othW1 = cast[uint32](hippoShflXor(cast[cint](aW1), 16'i32))
                draftUnpackQ3ToFrag16(fa0, (if laneHi == 0'i32: aW0 else: othW0), (if laneHi == 0'i32: aW1 else: othW1), dU0)
                acc0 = hippoWmmaF32_16x16x16_f16(fb0, fa0, acc0)
                draftUnpackQ3ToFrag16(fa1, (if laneHi == 0'i32: othW0 else: aW0), (if laneHi == 0'i32: othW1 else: aW1), dU0)
                acc0 = hippoWmmaF32_16x16x16_f16(fb1, fa1, acc0)
              else:
                draftUnpackQ2ToFrag16(fa0, (if laneHi == 0'i32: aW0 else: othW0), dU0)
                acc0 = hippoWmmaF32_16x16x16_f16(fb0, fa0, acc0)
                draftUnpackQ2ToFrag16(fa1, (if laneHi == 0'i32: othW0 else: aW0), dU0)
                acc0 = hippoWmmaF32_16x16x16_f16(fb1, fa1, acc0)
            block:
              let othW0 = cast[uint32](hippoShflXor(cast[cint](bW0), 16'i32))
              var fa0 {.noinit.}: HippoWmmaHalf16
              var fa1 {.noinit.}: HippoWmmaHalf16
              when bitWidth == 4:
                let othW1 = cast[uint32](hippoShflXor(cast[cint](bW1), 16'i32))
                draftUnpackQ4ToFrag16(fa0, (if laneHi == 0'i32: bW0 else: othW0), (if laneHi == 0'i32: bW1 else: othW1), dU1)
                acc1 = hippoWmmaF32_16x16x16_f16(fb0, fa0, acc1)
                draftUnpackQ4ToFrag16(fa1, (if laneHi == 0'i32: othW0 else: bW0), (if laneHi == 0'i32: othW1 else: bW1), dU1)
                acc1 = hippoWmmaF32_16x16x16_f16(fb1, fa1, acc1)
              elif bitWidth == 3:
                let othW1 = cast[uint32](hippoShflXor(cast[cint](bW1), 16'i32))
                draftUnpackQ3ToFrag16(fa0, (if laneHi == 0'i32: bW0 else: othW0), (if laneHi == 0'i32: bW1 else: othW1), dU1)
                acc1 = hippoWmmaF32_16x16x16_f16(fb0, fa0, acc1)
                draftUnpackQ3ToFrag16(fa1, (if laneHi == 0'i32: othW0 else: bW0), (if laneHi == 0'i32: othW1 else: bW1), dU1)
                acc1 = hippoWmmaF32_16x16x16_f16(fb1, fa1, acc1)
              else:
                draftUnpackQ2ToFrag16(fa0, (if laneHi == 0'i32: bW0 else: othW0), dU1)
                acc1 = hippoWmmaF32_16x16x16_f16(fb0, fa0, acc1)
                draftUnpackQ2ToFrag16(fa1, (if laneHi == 0'i32: othW0 else: bW0), dU1)
                acc1 = hippoWmmaF32_16x16x16_f16(fb1, fa1, acc1)
            g = g + 1'i32
          hippoSyncthreads()
          kChunk = kChunk + 256'i32

        let ok0 = gRow0 < nRows
        let ok1 = gRow1 < nRows
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          let v0 = if ok0: hippoWmmaGetF32(acc0, i) else: -1e30'f32
          let v1 = if ok1: hippoWmmaGetF32(acc1, i) else: -1e30'f32
          when wantLogitsOut:
            if lt < nTok:
              let outBase = int64(tokBase + lt) * int64(nRows)
              if ok0:
                cast[ptr UncheckedArray[cfloat]](logitsOut)[outBase + int64(gRow0)] = v0
              if ok1:
                cast[ptr UncheckedArray[cfloat]](logitsOut)[outBase + int64(gRow1)] = v1
          var b1 = if v0 >= v1: v0 else: v1
          var b2 = if v0 >= v1: v1 else: v0
          var bi = if v0 >= v1: gRow0 else: gRow1
          template shflMerge(mask: static int32) =
            let o1 = hippoShflXor(b1, mask)
            let o2 = hippoShflXor(b2, mask)
            let oi = hippoShflXor(bi, mask)
            if o1 > b1:
              b2 = if b1 > o2: b1 else: o2
              b1 = o1
              bi = oi
            elif o1 > b2:
              b2 = o1
          shflMerge(8'i32); shflMerge(4'i32); shflMerge(2'i32); shflMerge(1'i32)
          if lane16 == 0'i32:
            sBestVal[int(warpM) * 16 + int(lt)] = b1
            sBestVal2[int(warpM) * 16 + int(lt)] = b2
            sBestIdx[int(warpM) * 16 + int(lt)] = bi
        hippoSyncthreads()
        if tid < nTok:
          var b1 = sBestVal[int(tid)]
          var b2 = sBestVal2[int(tid)]
          var bi = sBestIdx[int(tid)]
          for wm in 1 ..< 4:
            let o1 = sBestVal[wm * 16 + int(tid)]
            let o2 = sBestVal2[wm * 16 + int(tid)]
            if o1 > b1:
              b2 = if b1 > o2: b1 else: o2
              b1 = o1
              bi = sBestIdx[wm * 16 + int(tid)]
            elif o1 > b2:
              b2 = o1
          let outPos = (tokBase + tid) * nBlocksGrid + cint(blockIdx.x)
          cast[ptr UncheckedArray[cfloat]](partVal)[outPos] = b1
          cast[ptr UncheckedArray[cfloat]](partVal2)[outPos] = b2
          cast[ptr UncheckedArray[cint]](partIdx)[outPos] = bi

    defineDraftLmHeadReg128_256TKernel(draftLmHeadArgmaxQ2Reg128_256TKernel, 2, false)
    defineDraftLmHeadReg128_256TKernel(draftLmHeadArgmaxQ3Reg128_256TKernel, 3, false)
    defineDraftLmHeadReg128_256TKernel(draftLmHeadArgmaxQ4Reg128_256TKernel, 4, false)
    defineDraftLmHeadReg128_128T2RKernel(draftLmHeadArgmaxQ2Reg128_128T2RKernel, 2, false)
    defineDraftLmHeadReg128_128T2RKernel(draftLmHeadArgmaxQ3Reg128_128T2RKernel, 3, false)
    defineDraftLmHeadReg128_128T2RKernel(draftLmHeadArgmaxQ4Reg128_128T2RKernel, 4, false)
    defineDraftLmHeadReg128_256TKernel(draftLmHeadLogitsQ2Reg128_256TKernel, 2, true)
    defineDraftLmHeadReg128_256TKernel(draftLmHeadLogitsQ3Reg128_256TKernel, 3, true)
    defineDraftLmHeadReg128_256TKernel(draftLmHeadLogitsQ4Reg128_256TKernel, 4, true)
    defineDraftLmHeadReg128_128T2RKernel(draftLmHeadLogitsQ2Reg128_128T2RKernel, 2, true)
    defineDraftLmHeadReg128_128T2RKernel(draftLmHeadLogitsQ3Reg128_128T2RKernel, 3, true)
    defineDraftLmHeadReg128_128T2RKernel(draftLmHeadLogitsQ4Reg128_128T2RKernel, 4, true)
else:
  proc draftLmHeadArgmaxBatchSimpleKernel(partVal, partVal2: ptr cfloat, partIdx: ptr cint,
                                          logitsOut: ptr cfloat,
                                          xData: ptr cfloat, wData: ptr uint8,
                                          nCols, nRows, seqLen, nBlocksGrid, bits: cint) {.hippoGlobal.} =
    ## CPU SIMPLE fallback for batched Q2_S32/Q3_S32/Q4_S32 draft LM head + per-block top-2 argmax (+ optional logits).
    let blk = cint(blockIdx.x)
    let tok = cint(blockIdx.y)
    if tok >= seqLen:
      return
    let rowStart = blk * DraftBatchRowsPerBlock.cint
    let rowEnd = min(rowStart + DraftBatchRowsPerBlock.cint, nRows)
    let xArr = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let nChunks = nCols div DraftChunkElems.cint
    let chunkBytes = if bits == 4'i32: DraftQ4ChunkBytes.int64
                     elif bits == 3'i32: DraftQ3ChunkBytes.int64
                     else: DraftQ2ChunkBytes.int64
    let negBias = if bits == 4'i32: -7.5'f32
                  elif bits == 3'i32: -3.5'f32
                  else: -1.5'f32
    let rowStride = int64(nChunks) * chunkBytes
    var bVal = -1e30'f32
    var bVal2 = -1e30'f32
    var bIdx = rowStart
    for row in rowStart ..< rowEnd:
      var acc = 0.0'f32
      for chunk in 0'i32 ..< nChunks:
        let cb = int64(row) * rowStride + int64(chunk) * chunkBytes
        for g in 0'i32 ..< 32'i32:
          let d = hippoHalfToFloat(cast[ptr uint16](addr w[cb + int64(g * 2'i32)])[])
          let qLo = cast[ptr uint64](addr w[cb + 64'i64 + int64(g * 8'i32)])[]
          let qHi64 = if bits == 4'i32: cast[ptr uint64](addr w[cb + 320'i64 + int64(g * 8'i32)])[] else: 0'u64
          let qHi = if bits == 3'i32: cast[ptr uint32](addr w[cb + 320'i64 + int64(g * 4'i32)])[] else: 0'u32
          let xBase = chunk * DraftChunkElems.cint + g * 32'i32
          var xSum = 0.0'f32
          var dotQ = 0.0'f32
          for i in 0'i32 ..< 32'i32:
            let xv = xArr[xBase + i]
            xSum = xSum + xv
            let q2 = uint32((qLo shr uint64(i * 2'i32)) and 3'u64)
            let q = if bits == 4'i32: q2 or (uint32((qHi64 shr uint64(i * 2'i32)) and 3'u64) shl 2'u32)
                    elif bits == 3'i32: q2 or (((qHi shr uint32(i)) and 1'u32) shl 2'u32)
                    else: q2
            dotQ = dotQ + cfloat(q) * xv
          acc = acc + d * (dotQ + negBias * xSum)
      if logitsOut != nil:
        cast[ptr UncheckedArray[cfloat]](logitsOut)[int64(tok) * int64(nRows) + int64(row)] = acc
      if acc > bVal:
        bVal2 = bVal; bVal = acc; bIdx = row
      elif acc > bVal2:
        bVal2 = acc
    let outPos = tok * nBlocksGrid + blk
    cast[ptr UncheckedArray[cfloat]](partVal)[outPos] = bVal
    cast[ptr UncheckedArray[cfloat]](partVal2)[outPos] = bVal2
    cast[ptr UncheckedArray[cint]](partIdx)[outPos] = bIdx

proc draftArgmaxFinalizeBatchKernel(resultOut: ptr cint, marginOut: ptr cfloat,
                                    partVal, partVal2: ptr cfloat,
                                    partIdx: ptr cint, nBlocks,
                                    baseCount, tailStart: cint) {.hippoGlobal.} =
  ## Reduce per-block (val, val2, idx) triples into resultOut[tok] (mapped via optional shortlist) and marginOut[tok].
  var sVal {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sVal2 {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sIdx {.hippoShared.}: array[GpuBlockSize, cint]
  let tok = cint(blockIdx.x)
  let tid = cint(threadIdx.x)
  let base = tok * nBlocks
  let pv = cast[ptr UncheckedArray[cfloat]](partVal)
  let pv2 = cast[ptr UncheckedArray[cfloat]](partVal2)
  let pi = cast[ptr UncheckedArray[cint]](partIdx)
  var bVal = -1e30'f32
  var bVal2 = -1e30'f32
  var bIdx = 0'i32
  var i = tid
  while i < nBlocks:
    let v1 = pv[base + i]
    let v2 = pv2[base + i]
    if v1 > bVal:
      bVal2 = if bVal > v2: bVal else: v2
      bVal = v1
      bIdx = pi[base + i]
    elif v1 > bVal2:
      bVal2 = v1
    i = i + GpuBlockSize.cint
  sVal[tid] = bVal
  sVal2[tid] = bVal2
  sIdx[tid] = bIdx
  hippoSyncthreads()
  var stride = GpuBlockSize.cint shr 1'i32
  while stride > 0'i32:
    if tid < stride:
      let ov1 = sVal[tid + stride]
      let ov2 = sVal2[tid + stride]
      if ov1 > sVal[tid]:
        let prev = sVal[tid]
        sVal2[tid] = if prev > ov2: prev else: ov2
        sVal[tid] = ov1
        sIdx[tid] = sIdx[tid + stride]
      elif ov1 > sVal2[tid]:
        sVal2[tid] = ov1
    hippoSyncthreads()
    stride = stride shr 1'i32
  if tid == 0'i32:
    let bestRow = sIdx[0]
    let mappedId = if bestRow >= baseCount: tailStart + (bestRow - baseCount) else: bestRow
    cast[ptr UncheckedArray[cint]](resultOut)[tok] = mappedId
    if marginOut != nil:
      cast[ptr UncheckedArray[cfloat]](marginOut)[tok] = sVal[0] - sVal2[0]

proc gpuDraftLmHeadArgmax*(resultOut, scratchBuf, x, draftW: pointer,
                           nCols, nRows, bits: int, stream: HippoStream,
                           marginOut: pointer = nil,
                           baseCount = 0, tailStart = 0) =
  ## Run fused Q2/Q3/Q4 Draft LM Head GEMV + top-2 argmax using scratchBuf (>= 3*aligned(nBlocks*4)).
  let useReg = draftLmHeadUsesReg128()
  let rowsPerBlk = if useReg:
    DraftReg128RowsPerBlock
  else:
    DraftArgmaxRowsPerBlock
  let nBlocks = (nRows + rowsPerBlk - 1) div rowsPerBlk
  let partStride = ((nBlocks * sizeof(float32) + 255) div 256) * 256
  let partValPtr = scratchBuf
  let partVal2Ptr = cast[pointer](cast[uint](scratchBuf) + uint(partStride))
  let partIdxPtr = cast[pointer](cast[uint](scratchBuf) + uint(2 * partStride))
  var pv = partValPtr; var pv2 = partVal2Ptr; var pi = partIdxPtr
  var xp = x; var wp = draftW
  var nc = nCols.cint; var nr = nRows.cint; var nb = nBlocks.cint
  var dispatched = false
  when HasWmma16:
    if useReg:
      var sl1 = 1'i32
      var loNil: pointer = nil
      let grid = newDim3(uint32(nBlocks), 1'u32)
      let blk = newDim3(128'u32)
      if bits == 4:
        hippoLaunchKernel(draftLmHeadArgmaxQ4Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl1, nb))
      elif bits == 3:
        hippoLaunchKernel(draftLmHeadArgmaxQ3Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl1, nb))
      else:
        hippoLaunchKernel(draftLmHeadArgmaxQ2Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl1, nb))
      dispatched = true
  if not dispatched:
    when HippoWarpSize >= 32:
      let grid = newDim3(uint32(nBlocks))
      let blk = newDim3(256'u32)
      if bits == 4:
        hippoLaunchKernel(draftLmHeadArgmaxQ4Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, xp, wp, nc, nr))
      elif bits == 3:
        hippoLaunchKernel(draftLmHeadArgmaxQ3Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, xp, wp, nc, nr))
      else:
        hippoLaunchKernel(draftLmHeadArgmaxQ2Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, xp, wp, nc, nr))
    else:
      var b = bits.cint
      hippoLaunchKernel(draftLmHeadArgmaxSimpleKernel, gridDim = newDim3(uint32(nBlocks)),
                        blockDim = newDim3(1'u32), stream = stream,
                        args = hippoArgs(pv, pv2, pi, xp, wp, nc, nr, b))
  var ro = resultOut; var mo = marginOut
  var bc = (if baseCount > 0: baseCount else: nRows).cint
  var ts = (if tailStart > 0: tailStart else: nRows).cint
  hippoLaunchKernel(draftArgmaxFinalizeKernel, gridDim = newDim3(1'u32),
                    blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                    args = hippoArgs(ro, mo, pv, pv2, pi, nb, bc, ts))

proc draftLmHeadBatchScratchBytes*(nRows, seqLen: int): int =
  ## Return required scratch bytes for gpuDraftLmHeadArgmaxBatch.
  let rowsPerBlk = if draftLmHeadUsesReg128():
    DraftReg128RowsPerBlock
  else:
    DraftBatchRowsPerBlock
  let nBlocks = (nRows + rowsPerBlk - 1) div rowsPerBlk
  let partStride = ((seqLen * nBlocks * sizeof(float32) + 255) div 256) * 256
  3 * partStride

proc gpuDraftLmHeadArgmaxBatch*(resultOut, scratchBuf, x, draftW: pointer,
                                nCols, nRows, seqLen, bits: int, stream: HippoStream,
                                marginOut: pointer = nil,
                                baseCount = 0, tailStart = 0) =
  ## Run batched fused Q2/Q3/Q4 Draft LM Head + per-token top-2 argmax.
  let useReg = draftLmHeadUsesReg128()
  let rowsPerBlk = if useReg:
    DraftReg128RowsPerBlock
  else:
    DraftBatchRowsPerBlock
  let nBlocks = (nRows + rowsPerBlk - 1) div rowsPerBlk
  let partStride = ((seqLen * nBlocks * sizeof(float32) + 255) div 256) * 256
  let partValPtr = scratchBuf
  let partVal2Ptr = cast[pointer](cast[uint](scratchBuf) + uint(partStride))
  let partIdxPtr = cast[pointer](cast[uint](scratchBuf) + uint(2 * partStride))
  var pv = partValPtr; var pv2 = partVal2Ptr; var pi = partIdxPtr
  var xp = x; var wp = draftW
  var nc = nCols.cint; var nr = nRows.cint; var sl = seqLen.cint; var nb = nBlocks.cint
  var dispatched = false
  when HasWmma16:
    if useReg:
      let yTiles = (seqLen + DraftBatchWmmaTileT - 1) div DraftBatchWmmaTileT
      let grid = newDim3(uint32(nBlocks), uint32(yTiles))
      var loNil: pointer = nil
      if seqLen <= 4:
        let blk = newDim3(128'u32)
        if bits == 4:
          hippoLaunchKernel(draftLmHeadArgmaxQ4Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
        elif bits == 3:
          hippoLaunchKernel(draftLmHeadArgmaxQ3Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
        else:
          hippoLaunchKernel(draftLmHeadArgmaxQ2Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
      else:
        let blk = newDim3(256'u32)
        if bits == 4:
          hippoLaunchKernel(draftLmHeadArgmaxQ4Reg128_256TKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
        elif bits == 3:
          hippoLaunchKernel(draftLmHeadArgmaxQ3Reg128_256TKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
        else:
          hippoLaunchKernel(draftLmHeadArgmaxQ2Reg128_256TKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
      dispatched = true
  if not dispatched:
    when HippoWarpSize >= 32:
      let yTiles = (seqLen + DraftBatchTileT - 1) div DraftBatchTileT
      let grid = newDim3(uint32(nBlocks), uint32(yTiles))
      let blk = newDim3(256'u32)
      var loNil: pointer = nil
      if bits == 4:
        hippoLaunchKernel(draftLmHeadArgmaxQ4Tile4Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
      elif bits == 3:
        hippoLaunchKernel(draftLmHeadArgmaxQ3Tile4Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
      else:
        hippoLaunchKernel(draftLmHeadArgmaxQ2Tile4Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb))
    else:
      var b = bits.cint
      var loNil: pointer = nil
      hippoLaunchKernel(draftLmHeadArgmaxBatchSimpleKernel,
                        gridDim = newDim3(uint32(nBlocks), uint32(seqLen)),
                        blockDim = newDim3(1'u32), stream = stream,
                        args = hippoArgs(pv, pv2, pi, loNil, xp, wp, nc, nr, sl, nb, b))
  var ro = resultOut; var mo = marginOut
  var bc = (if baseCount > 0: baseCount else: nRows).cint
  var ts = (if tailStart > 0: tailStart else: nRows).cint
  hippoLaunchKernel(draftArgmaxFinalizeBatchKernel, gridDim = newDim3(uint32(seqLen)),
                    blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                    args = hippoArgs(ro, mo, pv, pv2, pi, nb, bc, ts))

proc canDraftLmHeadLogits*(): bool {.inline.} =
  ## Return true when fused Q2/Q3/Q4 draft LM head logits + argmax kernels are available on this runtime.
  true

proc gpuDraftLmHeadLogitsAndArgmaxBatch*(logitsOut, resultOut, scratchBuf, x, draftW: pointer,
                                         nCols, nRows, seqLen, bits: int, stream: HippoStream,
                                         marginOut: pointer = nil) =
  ## Run batched fused Q2/Q3 Draft LM Head writing FP32 logits to logitsOut AND computing per-token argmax.
  let useReg = draftLmHeadUsesReg128()
  let rowsPerBlk = if useReg:
    DraftReg128RowsPerBlock
  else:
    DraftBatchRowsPerBlock
  let nBlocks = (nRows + rowsPerBlk - 1) div rowsPerBlk
  let partStride = ((seqLen * nBlocks * sizeof(float32) + 255) div 256) * 256
  let partValPtr = scratchBuf
  let partVal2Ptr = cast[pointer](cast[uint](scratchBuf) + uint(partStride))
  let partIdxPtr = cast[pointer](cast[uint](scratchBuf) + uint(2 * partStride))
  var pv = partValPtr; var pv2 = partVal2Ptr; var pi = partIdxPtr
  var lo = logitsOut; var xp = x; var wp = draftW
  var nc = nCols.cint; var nr = nRows.cint; var sl = seqLen.cint; var nb = nBlocks.cint
  var dispatched = false
  when HasWmma16:
    if useReg:
      let yTiles = (seqLen + DraftBatchWmmaTileT - 1) div DraftBatchWmmaTileT
      let grid = newDim3(uint32(nBlocks), uint32(yTiles))
      if seqLen <= 4:
        let blk = newDim3(128'u32)
        if bits == 4:
          hippoLaunchKernel(draftLmHeadLogitsQ4Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
        elif bits == 3:
          hippoLaunchKernel(draftLmHeadLogitsQ3Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
        else:
          hippoLaunchKernel(draftLmHeadLogitsQ2Reg128_128T2RKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
      else:
        let blk = newDim3(256'u32)
        if bits == 4:
          hippoLaunchKernel(draftLmHeadLogitsQ4Reg128_256TKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
        elif bits == 3:
          hippoLaunchKernel(draftLmHeadLogitsQ3Reg128_256TKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
        else:
          hippoLaunchKernel(draftLmHeadLogitsQ2Reg128_256TKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
      dispatched = true
  if not dispatched:
    when HippoWarpSize >= 32:
      let yTiles = (seqLen + DraftBatchTileT - 1) div DraftBatchTileT
      let grid = newDim3(uint32(nBlocks), uint32(yTiles))
      let blk = newDim3(256'u32)
      if bits == 4:
        hippoLaunchKernel(draftLmHeadLogitsQ4Tile4Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
      elif bits == 3:
        hippoLaunchKernel(draftLmHeadLogitsQ3Tile4Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
      else:
        hippoLaunchKernel(draftLmHeadLogitsQ2Tile4Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb))
    else:
      var b = bits.cint
      hippoLaunchKernel(draftLmHeadArgmaxBatchSimpleKernel,
                        gridDim = newDim3(uint32(nBlocks), uint32(seqLen)),
                        blockDim = newDim3(1'u32), stream = stream,
                        args = hippoArgs(pv, pv2, pi, lo, xp, wp, nc, nr, sl, nb, b))
  var ro = resultOut; var mo = marginOut
  var bc = nRows.cint; var ts = nRows.cint
  hippoLaunchKernel(draftArgmaxFinalizeBatchKernel, gridDim = newDim3(uint32(seqLen)),
                    blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                    args = hippoArgs(ro, mo, pv, pv2, pi, nb, bc, ts))

const
  LmHeadQ6KArgmaxRowsPerBlock* = 64

when HasWmma16:
  template defineLmHeadArgmaxQ6KWmma64x16PipeWKernel(kName: untyped, xIsFp16: static bool) =
    proc kName(
      partVal: ptr cfloat, partIdx: ptr cint,
      xData: ptr cfloat, wData: ptr uint8,
      nCols, nRows, seqLen, nBlocks: cint
    ) {.hippoGlobal.} =
      ## Opt #121/#130: Fused greedy Q6_K LM Head + per-block argmax (64x16 PipeW K-split2, optional direct FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      var sMaxVal {.hippoShared.}: array[16 * 4, cfloat]
      var sMaxIdx {.hippoShared.}: array[16 * 4, cint]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpK = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = cint(blockIdx.x) * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 4'i32
      let xCol4 = (tid and 15'i32) * 4'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let pv = cast[ptr UncheckedArray[cfloat]](partVal)
      let pi = cast[ptr UncheckedArray[cint]](partIdx)
      var acc = hippoWmmaZeroF32()
      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64 + int(warpK * 32'i32)
      let bRowBase = int(lane16) * WmmaStride64 + int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 210'i64
      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template pfH(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr w[scOff])
            ql0_64 = hippoLoadU64(addr w[qlOff])
            ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr w[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
      if okRow:
        dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
        pfH(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let spRel = (kCol shr 6'i32) and 1'i32
        let hIdx = (kCol shr 7'i32) and 1'i32
        if okRow:
          let scSh = sh0 + uint32(spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = uint32(spRel * 4'i32)
          let qhSh1 = qhSh0 + 2'u32
          template u4(qlw0, qlw1, qhw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
          u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol4)
        if xTok < seqLen:
          when xIsFp16:
            cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[xTok * nCols + kCol + xCol4])[]
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, xTok * nCols + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and spRel == 1'i32:
          if hIdx == 0'i32:
            pfH(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
              pfH(bsCur, 0'i32)
        let aTile = int(warpM * 16'i32) * WmmaStride64 + int(warpK * 32'i32)
        let bTile = int(warpK * 32'i32)
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0)
        sk(16)
        hippoSyncthreads()
        kCol = nxtCol

      wmmaFinalizeAcc(acc)
      let lrOut = warpM * 16'i32 + lane16
      if warpK == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()

      if warpK == 0'i32:
        let r = rowBase + lrOut
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          var bv = if r < nRows: hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)] else: -1e30'f32
          var bi = r
          template rStep(mask: static cint) =
            let ov = hippoShflXor(bv, mask)
            let oi = hippoShflXor(bi, mask)
            if ov > bv or (ov == bv and oi < bi):
              bv = ov
              bi = oi
          rStep(8); rStep(4); rStep(2); rStep(1)
          if lane16 == 0'i32 and lt < seqLen:
            sMaxVal[int(lt) * 4 + int(warpM)] = bv
            sMaxIdx[int(lt) * 4 + int(warpM)] = bi
      hippoSyncthreads()

      if tid < seqLen:
        let base4 = int(tid) * 4
        var bv = sMaxVal[base4]
        var bi = sMaxIdx[base4]
        for wm in 1 ..< 4:
          let ov = sMaxVal[base4 + wm]
          let oi = sMaxIdx[base4 + wm]
          if ov > bv or (ov == bv and oi < bi):
            bv = ov
            bi = oi
        let outIdx = tid * nBlocks + cint(blockIdx.x)
        pv[outIdx] = bv
        pi[outIdx] = bi

  defineLmHeadArgmaxQ6KWmma64x16PipeWKernel(lmHeadArgmaxQ6KWmma64x16PipeWKernel, false)
  defineLmHeadArgmaxQ6KWmma64x16PipeWKernel(lmHeadArgmaxQ6KWmma64x16PipeWF16XKernel, true)

  template defineLmHeadArgmaxQ6KWmma64x32PipeWLowRegKernel(kName: untyped, xIsFp16: static bool) =
    proc kName(
      partVal: ptr cfloat, partIdx: ptr cint,
      xData: ptr cfloat, wData: ptr uint8,
      nCols, nRows, seqLen, nBlocks: cint
    ) {.hippoGlobal.} =
      ## Opt #121/#130: Fused greedy Q6_K LM Head + per-block argmax (64x32 PipeW LowReg, 60 VGPRs Occ=16, optional FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      var sMaxVal {.hippoShared.}: array[WmmaBn32 * 4, cfloat]
      var sMaxIdx {.hippoShared.}: array[WmmaBn32 * 4, cint]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = cint(blockIdx.x) * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      let w = cast[ptr UncheckedArray[uint8]](wData)
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let pv = cast[ptr UncheckedArray[cfloat]](partVal)
      let pi = cast[ptr UncheckedArray[cint]](partIdx)
      var acc = hippoWmmaZeroF32()
      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64
      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = int64(gRow) * int64(nCols shr 8'i32) * 210'i64
      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template pfH(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr w[scOff])
            ql0_64 = hippoLoadU64(addr w[qlOff])
            ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr w[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
      if okRow:
        dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
        pfH(bsCur, 0'i32)
      var kCol = 0'i32
      while kCol < nCols:
        let spRel = (kCol shr 6'i32) and 1'i32
        let hIdx = (kCol shr 7'i32) and 1'i32
        if okRow:
          let scSh = sh0 + uint32(spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = uint32(spRel * 4'i32)
          let qhSh1 = qhSh0 + 2'u32
          template u4(qlw0, qlw1, qhw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
          u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        let xDst = int(xTok) * WmmaStride64 + int(xCol8)
        if xTok < seqLen:
          let xSrc = xTok * nCols + kCol + xCol8
          when xIsFp16:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr x16[xSrc], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, xSrc, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            loadX4(x, xSrc + 4'i32, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and spRel == 1'i32:
          if hIdx == 0'i32:
            pfH(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
              pfH(bsCur, 0'i32)
        wmmaSchedBarrierDev()
        let aTile = int(warpM * 16'i32) * WmmaStride64
        let bTile = int(warpN * 16'i32) * WmmaStride64
        template sk(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
          wmmaSchedBarrierDev()
        sk(0)
        sk(16)
        sk(32)
        sk(48)
        hippoSyncthreads()
        kCol = nxtCol

      wmmaFinalizeAcc(acc)
      let r = rowBase + warpM * 16'i32 + lane16
      let tokBaseW = warpN * 16'i32
      for i in 0 ..< 8:
        let lt = tokBaseW + laneHi + cint(i * 2)
        var bv = if r < nRows: hippoWmmaGetF32(acc, i) else: -1e30'f32
        var bi = r
        template rStep(mask: static cint) =
          let ov = hippoShflXor(bv, mask)
          let oi = hippoShflXor(bi, mask)
          if ov > bv or (ov == bv and oi < bi):
            bv = ov
            bi = oi
        rStep(8); rStep(4); rStep(2); rStep(1)
        if lane16 == 0'i32 and lt < seqLen:
          sMaxVal[int(lt) * 4 + int(warpM)] = bv
          sMaxIdx[int(lt) * 4 + int(warpM)] = bi
      hippoSyncthreads()

      if tid < seqLen:
        let base4 = int(tid) * 4
        var bv = sMaxVal[base4]
        var bi = sMaxIdx[base4]
        for wm in 1 ..< 4:
          let ov = sMaxVal[base4 + wm]
          let oi = sMaxIdx[base4 + wm]
          if ov > bv or (ov == bv and oi < bi):
            bv = ov
            bi = oi
        let outIdx = tid * nBlocks + cint(blockIdx.x)
        pv[outIdx] = bv
        pi[outIdx] = bi

  defineLmHeadArgmaxQ6KWmma64x32PipeWLowRegKernel(lmHeadArgmaxQ6KWmma64x32PipeWLowRegKernel, false)
  defineLmHeadArgmaxQ6KWmma64x32PipeWLowRegKernel(lmHeadArgmaxQ6KWmma64x32PipeWLowRegF16XKernel, true)

  proc lmHeadArgmaxFinalizeBatchKernel(
    resultOut: ptr cint,
    partVal: ptr cfloat, partIdx: ptr cint,
    nBlocks: cint
  ) {.hippoGlobal.} =
    ## Finalize batched fused Q6_K LM Head argmax across per-block partials with smallest-index tie-breaking.
    var sVal {.hippoShared.}: array[GpuBlockSize, cfloat]
    var sIdx {.hippoShared.}: array[GpuBlockSize, cint]
    let tok = cint(blockIdx.x)
    let tid = cint(threadIdx.x)
    let base = tok * nBlocks
    let pv = cast[ptr UncheckedArray[cfloat]](partVal)
    let pi = cast[ptr UncheckedArray[cint]](partIdx)
    var bVal = -1e30'f32
    var bIdx = 0'i32
    var i = tid
    while i < nBlocks:
      let v = pv[base + i]
      let idx = pi[base + i]
      if v > bVal or (v == bVal and idx < bIdx):
        bVal = v
        bIdx = idx
      i = i + GpuBlockSize.cint
    sVal[tid] = bVal
    sIdx[tid] = bIdx
    hippoSyncthreads()
    var stride = GpuBlockSize.cint shr 1'i32
    while stride > 0'i32:
      if tid < stride:
        let ov = sVal[tid + stride]
        let oi = sIdx[tid + stride]
        if ov > sVal[tid] or (ov == sVal[tid] and oi < sIdx[tid]):
          sVal[tid] = ov
          sIdx[tid] = oi
      hippoSyncthreads()
      stride = stride shr 1'i32
    if tid == 0'i32:
      cast[ptr UncheckedArray[cint]](resultOut)[tok] = sIdx[0]

proc lmHeadArgmaxBatchScratchBytes*(nRows, seqLen: int): int =
  ## Return required scratch bytes for gpuLinearQ6KArgmaxBatch.
  let nBlocks = (nRows + LmHeadQ6KArgmaxRowsPerBlock - 1) div LmHeadQ6KArgmaxRowsPerBlock
  let partStride = ((seqLen * nBlocks * sizeof(float32) + 255) div 256) * 256
  2 * partStride

proc canLinearPipeWFp16X*(w: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when PipeW 2Row4W (seqLen 2..4) or 64x16/64x32 (seqLen 5..32) linear supports direct FP16 x input.
  when HasWmma16:
    if not gpuSupportsWmma16():
      return false
    let okTiny =
      when declared(wmmaFdot2Dev):
        seqLen >= 2 and seqLen <= 4 and w.nRows <= 16384
      else:
        false
    when HippoRuntime == "CUDA":
      if seqLen >= 5 and seqLen <= 16 and w.qType == GgmlTypeQ8_0 and
         w.nRows >= 512 and w.nCols >= 1024 and (w.nCols and 63) == 0:
        return true
    let okSmall = (gpuSupportsSmallWmma16() and seqLen >= 5 and seqLen <= 32) or (seqLen >= 9 and seqLen <= 32)
    (okSmall or okTiny) and w.nRows >= 512 and w.nCols >= 1024 and
      (w.nCols and 255) == 0 and (w.qType == GgmlTypeQ4K or w.qType == GgmlTypeQ6K)
  else:
    discard w; discard seqLen
    false

proc canLinearQ6KPipeWLogitsFp16X*(w: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when gpuLinear uses PipeW FP16-X for Q6_K LM Head logits (seqLen 2..4 via Opt #162/#164 zero-barrier PipeW fdot2, or 5..32 via WMMA).
  when HasWmma16:
    if not gpuSupportsWmma16():
      return false
    let okTiny =
      when declared(wmmaFdot2Dev):
        seqLen >= 2 and seqLen <= 4 and w.nRows >= 512 and w.nCols >= 1024
      else:
        false
    let okSmall =
      ((((gpuSupportsSmallWmma16() and seqLen >= 5) or seqLen >= 9) and seqLen <= 32 and w.nRows >= 512 and w.nCols >= 1024) or
       (gpuSupportsSmallWmma16() and seqLen == 4 and w.nRows >= 32768 and getCachedQuantCuCount() < 32))
    w.qType == GgmlTypeQ6K and (w.nCols and 255) == 0 and (okTiny or okSmall)
  else:
    discard w; discard seqLen
    false

proc canLinearPipeWDualFp16X*(matA, matB: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when fused PipeW 2Row4W (seqLen 2..4) or 64x16/64x32 (seqLen 5..32) dual linear supports direct FP16 x input.
  when HasWmma16:
    if not gpuSupportsWmma16():
      return false
    let okTiny =
      when declared(wmmaFdot2Dev):
        seqLen >= 2 and seqLen <= 4
      else:
        false
    when HippoRuntime == "CUDA":
      if seqLen >= 5 and seqLen <= 16 and matA.qType == GgmlTypeQ8_0 and matB.qType == GgmlTypeQ8_0 and
         matA.nCols == matB.nCols and matA.nCols >= 1024 and (matA.nCols and 63) == 0 and
         matA.nRows >= 512 and matB.nRows >= 512:
        return true
    let okSmall = (gpuSupportsSmallWmma16() and seqLen >= 4 and seqLen <= 32) or (seqLen >= 9 and seqLen <= 32)
    (okTiny or okSmall) and matA.nCols == matB.nCols and
      matA.nCols >= 1024 and (matA.nCols and 255) == 0 and
      matA.nRows >= 512 and matB.nRows >= 512 and
      matA.qType in [GgmlTypeQ4K, GgmlTypeQ6K] and matB.qType in [GgmlTypeQ4K, GgmlTypeQ6K]
  else:
    discard matA; discard matB; discard seqLen
    false

proc canLinearPipeWTripleFp16X*(matA, matB, matC: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when fused PipeW 2Row4W (seqLen 2..4) or 64x16/64x32 (seqLen 5..32) triple linear supports direct FP16 x input.
  when HasWmma16:
    if not gpuSupportsWmma16():
      return false
    let okTiny =
      when declared(wmmaFdot2Dev):
        seqLen >= 2 and seqLen <= 4
      else:
        false
    when HippoRuntime == "CUDA":
      if seqLen >= 5 and seqLen <= 16 and
         matA.qType == GgmlTypeQ8_0 and matB.qType == GgmlTypeQ8_0 and matC.qType == GgmlTypeQ8_0 and
         matA.nCols == matB.nCols and matA.nCols == matC.nCols and
         matA.nCols >= 1024 and (matA.nCols and 63) == 0 and
         matA.nRows >= 512 and matB.nRows >= 512 and matC.nRows >= 512:
        return true
    let okSmall = (gpuSupportsSmallWmma16() and seqLen >= 4 and seqLen <= 32) or (seqLen >= 9 and seqLen <= 32)
    if (not okTiny and not okSmall) or matA.nCols != matB.nCols or matA.nCols != matC.nCols or
       matA.nCols < 1024 or (matA.nCols and 255) != 0 or
       matA.nRows < 512 or matB.nRows < 512 or matC.nRows < 512:
      return false
    let qA = matA.qType; let qB = matB.qType; let qC = matC.qType
    (qA == GgmlTypeQ4K and qB == GgmlTypeQ4K and qC == GgmlTypeQ4K) or
      (qA == GgmlTypeQ6K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K) or
      (qA == GgmlTypeQ4K and qB == GgmlTypeQ6K and qC == GgmlTypeQ6K)
  else:
    discard matA; discard matB; discard matC; discard seqLen
    false

proc canLinearBf16SmallRowFp16X*(w: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when BF16 small-row Tile16 linear supports direct FP16 x input for seqLen in 2..32.
  when HasWmma16:
    gpuSupportsWmma16() and seqLen >= 2 and seqLen <= 32 and w.qType == GgmlTypeBF16 and
      w.nRows > 0 and w.nRows <= 512 and w.nCols >= 1024 and (w.nCols and 3) == 0
  else:
    discard w; discard seqLen
    false

proc canLinearQ8_0SmallRowFp16X*(w: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when Q8_0 small-row Tile4 linear supports direct FP16 x input for seqLen in 1..32.
  when HippoWarpSize >= 32:
    seqLen >= 1 and seqLen <= 32 and w.qType == GgmlTypeQ8_0 and
      w.nRows > 0 and w.nRows <= 260 and w.nCols >= 1024 and ((w.nCols div 32) and 3) == 0
  else:
    discard w; discard seqLen
    false

proc canLinearF32SmallRowFp16X*(w: GpuQuantMatrix, seqLen: int): bool =
  ## Return true when F32 small-row (MoE router) linear supports direct FP16 x input for seqLen in 5..32.
  when HasWmma16:
    gpuSupportsWmma16() and seqLen >= 5 and seqLen <= 32 and w.qType == GgmlTypeF32 and
      w.nRows > 0 and w.nRows <= 512 and w.nCols >= 1024 and (w.nCols and 127) == 0
  else:
    discard w; discard seqLen
    false

proc canFuseQ6KLmHeadArgmaxBatch*(qType: int32, nCols, nRows, seqLen, scratchBytes: int): bool =
  ## Check whether fused greedy Q6_K LM Head + argmax is supported for this shape and scratch budget.
  when HasWmma16:
    ((gpuSupportsSmallWmma16() and seqLen >= 4) or (gpuSupportsWmma16() and seqLen >= 9)) and
      qType == GgmlTypeQ6K.int32 and seqLen <= 32 and
      nCols > 0 and (nCols and 255) == 0 and nRows > 0 and
      scratchBytes >= lmHeadArgmaxBatchScratchBytes(nRows, seqLen)
  else:
    discard qType; discard nCols; discard nRows; discard seqLen; discard scratchBytes
    false

proc gpuLinearQ6KArgmaxBatch*(resultOut, scratchBuf, x, wData: pointer,
                              nCols, nRows, seqLen: int, stream: HippoStream,
                              xIsFp16 = false) =
  ## Run fused greedy Q6_K LM Head + per-token argmax for seqLen in 5..32 (optional direct FP16 x).
  when HasWmma16:
    let nBlocks = (nRows + LmHeadQ6KArgmaxRowsPerBlock - 1) div LmHeadQ6KArgmaxRowsPerBlock
    let partStride = ((seqLen * nBlocks * sizeof(float32) + 255) div 256) * 256
    let partValPtr = scratchBuf
    let partIdxPtr = cast[pointer](cast[uint](scratchBuf) + uint(partStride))
    var pv = partValPtr; var pi = partIdxPtr
    var xp = x; var wp = wData
    var nc = nCols.cint; var nr = nRows.cint; var sl = seqLen.cint; var nb = nBlocks.cint
    let grid = newDim3(uint32(nBlocks), 1'u32)
    let blk = newDim3(256'u32)
    if seqLen <= 16:
      if xIsFp16:
        hippoLaunchKernel(lmHeadArgmaxQ6KWmma64x16PipeWF16XKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pi, xp, wp, nc, nr, sl, nb))
      else:
        hippoLaunchKernel(lmHeadArgmaxQ6KWmma64x16PipeWKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pi, xp, wp, nc, nr, sl, nb))
    else:
      if xIsFp16:
        hippoLaunchKernel(lmHeadArgmaxQ6KWmma64x32PipeWLowRegF16XKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pi, xp, wp, nc, nr, sl, nb))
      else:
        hippoLaunchKernel(lmHeadArgmaxQ6KWmma64x32PipeWLowRegKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pv, pi, xp, wp, nc, nr, sl, nb))
    var ro = resultOut
    hippoLaunchKernel(lmHeadArgmaxFinalizeBatchKernel, gridDim = newDim3(uint32(seqLen)),
                      blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                      args = hippoArgs(ro, pv, pi, nb))
  else:
    discard resultOut; discard scratchBuf; discard x; discard wData
    discard nCols; discard nRows; discard seqLen; discard stream; discard xIsFp16
    raise newException(ValueError, "gpuLinearQ6KArgmaxBatch requires HIP WMMA runtime")
