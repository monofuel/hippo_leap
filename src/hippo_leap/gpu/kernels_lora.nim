## Pure-Hippo GPU kernels for runtime FP16 LoRA delta projection (y += scale * B * (A * x)).
## Stores A and transposed B in FP16 (halving LoRA VRAM, H2D load time, and memory bandwidth).

when not defined(cpp):
  {.error: "gpu/kernels_lora requires Nim's C++ backend. Build with `nim cpp`.".}

import hippo except hippoLoadU32, hippoLoadU64, hippoLoadF32x4
import
  ./[types, kernels_quant]

const
  LoraMaxSharedRank* = 256
  LoraGroupTileMax* = 64
  LoraGroupChunkM = 16
  LoraGroupSharedTmpMax = 2048
  LoraRegRankMax = 16

template loraSingleRowDotBody(acc, xPtr, aRowU8, aRowU16, xRowIdx, inD, xIsFp16, lane: untyped) =
  ## Opt #179: 128-bit vectorized FP16/FP32 single-row Stage-A dot (wmmaFdot2Dev on HIP, wmmaHalf4DotF32Dev on CUDA).
  if xIsFp16 != 0'i32:
    let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](xPtr) + uint(int64(xRowIdx) * int64(inD) * int64(sizeof(uint16))))
    let xRowU16 = cast[ptr UncheckedArray[uint16]](xRowU8)
    when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaLoadU64PairDev):
      if (inD and 7) == 0:
        let n8 = inD shr 3
        var i = lane
        while i < n8:
          let byteOff = i shl 4
          var pLo, pHi, xLo, xHi: uint64
          wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
          wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
          when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev):
            acc = wmmaFdot2Dev(uint32(pLo and 0xFFFF_FFFF'u64), uint32(xLo and 0xFFFF_FFFF'u64), acc)
            acc = wmmaFdot2Dev(uint32(pLo shr 32'u64), uint32(xLo shr 32'u64), acc)
            acc = wmmaFdot2Dev(uint32(pHi and 0xFFFF_FFFF'u64), uint32(xHi and 0xFFFF_FFFF'u64), acc)
            acc = wmmaFdot2Dev(uint32(pHi shr 32'u64), uint32(xHi shr 32'u64), acc)
          elif HippoRuntime == "CUDA" and declared(wmmaHalf4DotHalf4F32Dev):
            acc = wmmaHalf4DotHalf4F32Dev(pHi, xHi, wmmaHalf4DotHalf4F32Dev(pLo, xLo, acc))
          else:
            acc = hippoFmaf(hippoHalfToFloat(uint16(xLo and 0xFFFF'u64)), hippoHalfToFloat(uint16(pLo and 0xFFFF'u64)), acc)
            acc = hippoFmaf(hippoHalfToFloat(uint16((xLo shr 16'u64) and 0xFFFF'u64)), hippoHalfToFloat(uint16((pLo shr 16'u64) and 0xFFFF'u64)), acc)
            acc = hippoFmaf(hippoHalfToFloat(uint16((xLo shr 32'u64) and 0xFFFF'u64)), hippoHalfToFloat(uint16((pLo shr 32'u64) and 0xFFFF'u64)), acc)
            acc = hippoFmaf(hippoHalfToFloat(uint16(xLo shr 48'u64)), hippoHalfToFloat(uint16(pLo shr 48'u64)), acc)
            acc = hippoFmaf(hippoHalfToFloat(uint16(xHi and 0xFFFF'u64)), hippoHalfToFloat(uint16(pHi and 0xFFFF'u64)), acc)
            acc = hippoFmaf(hippoHalfToFloat(uint16((xHi shr 16'u64) and 0xFFFF'u64)), hippoHalfToFloat(uint16((pHi shr 16'u64) and 0xFFFF'u64)), acc)
            acc = hippoFmaf(hippoHalfToFloat(uint16((xHi shr 32'u64) and 0xFFFF'u64)), hippoHalfToFloat(uint16((pHi shr 32'u64) and 0xFFFF'u64)), acc)
            acc = hippoFmaf(hippoHalfToFloat(uint16(xHi shr 48'u64)), hippoHalfToFloat(uint16(pHi shr 48'u64)), acc)
          i = i + GpuWarpSize
      elif (inD and 3) == 0:
        let n4 = inD shr 2
        var i = lane
        while i < n4:
          let off = i shl 2
          let xp01 = hippoLoadU32(addr xRowU8[off * 2])
          let xp23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          acc = hippoFmaf(hippoHalfToFloat(uint16(xp01 and 0xFFFF'u32)), hippoHalfToFloat(uint16(p01 and 0xFFFF'u32)),
                hippoFmaf(hippoHalfToFloat(uint16(xp01 shr 16)), hippoHalfToFloat(uint16(p01 shr 16)),
                hippoFmaf(hippoHalfToFloat(uint16(xp23 and 0xFFFF'u32)), hippoHalfToFloat(uint16(p23 and 0xFFFF'u32)),
                hippoFmaf(hippoHalfToFloat(uint16(xp23 shr 16)), hippoHalfToFloat(uint16(p23 shr 16)), acc))))
          i = i + GpuWarpSize
      else:
        var i = lane
        while i < inD:
          acc = hippoFmaf(hippoHalfToFloat(xRowU16[i]), hippoHalfToFloat(aRowU16[i]), acc)
          i = i + GpuWarpSize
    else:
      if (inD and 3) == 0:
        let n4 = inD shr 2
        var i = lane
        while i < n4:
          let off = i shl 2
          let xp01 = hippoLoadU32(addr xRowU8[off * 2])
          let xp23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          acc = hippoFmaf(hippoHalfToFloat(uint16(xp01 and 0xFFFF'u32)), hippoHalfToFloat(uint16(p01 and 0xFFFF'u32)),
                hippoFmaf(hippoHalfToFloat(uint16(xp01 shr 16)), hippoHalfToFloat(uint16(p01 shr 16)),
                hippoFmaf(hippoHalfToFloat(uint16(xp23 and 0xFFFF'u32)), hippoHalfToFloat(uint16(p23 and 0xFFFF'u32)),
                hippoFmaf(hippoHalfToFloat(uint16(xp23 shr 16)), hippoHalfToFloat(uint16(p23 shr 16)), acc))))
          i = i + GpuWarpSize
      else:
        var i = lane
        while i < inD:
          acc = hippoFmaf(hippoHalfToFloat(xRowU16[i]), hippoHalfToFloat(aRowU16[i]), acc)
          i = i + GpuWarpSize
  else:
    let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](xPtr) + uint(int64(xRowIdx) * int64(inD) * int64(sizeof(cfloat))))
    if (inD and 3) == 0:
      let n4 = inD shr 2
      var i = lane
      while i < n4:
        let off = i shl 2
        var x0, x1, x2, x3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
        else:
          x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
        when declared(hippoLoadU64):
          let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
          let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
          let p23 = uint32(p64 shr 32'u64)
        else:
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
        let a0v = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
        let a1v = hippoHalfToFloat(uint16(p01 shr 16))
        let a2v = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
        let a3v = hippoHalfToFloat(uint16(p23 shr 16))
        acc = hippoFmaf(x0, a0v, hippoFmaf(x1, a1v, hippoFmaf(x2, a2v, hippoFmaf(x3, a3v, acc))))
        i = i + GpuWarpSize
    else:
      var i = lane
      while i < inD:
        acc = hippoFmaf(xRow[i], hippoHalfToFloat(aRowU16[i]), acc)
        i = i + GpuWarpSize

proc loraProjectAF16Kernel(tmp, x, aMat: pointer, inDim, rank, seqLen, xIsFp16: cint) {.hippoGlobal.} =
  ## Compute tmp[t, k] = dot(A_f16[k, 0..<inDim], x[t, 0..<inDim]) with one warp per (t, k).
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let t = int(blockIdx.y)

  var acc = 0.0'f32
  if k < int(rank) and t < int(seqLen):
    let inD = int(inDim)
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aMat) + uint(int64(k) * int64(inD) * int64(sizeof(uint16))))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)
    loraSingleRowDotBody(acc, x, aRowU8, aRowU16, t, inD, xIsFp16, lane)

  when HippoRuntime in ["HIP", "CUDA"]:
    if k < int(rank) and t < int(seqLen):
      acc = warpReduceSum(acc)
      if lane == 0:
        cast[ptr UncheckedArray[cfloat]](tmp)[t * int(rank) + k] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < int(rank) and t < int(seqLen):
      cast[ptr UncheckedArray[cfloat]](tmp)[t * int(rank) + k] = sWarp[tid]

proc loraProjectBAddF16Kernel(y, tmp, bMatT: pointer, outDim, rank, seqLen, yIsFp16: cint,
                              scale: cfloat) {.hippoGlobal.} =
  ## Compute y[t, o] += scale * dot(B_T_f16[0..<rank, o], tmp[t, 0..<rank]) with coalesced B_T reads (FP32 or FP16 y).
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let r = int(rank)
  let outD = int(outDim)
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmp) + uint(t * r * sizeof(cfloat)))

  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let bT = cast[ptr UncheckedArray[uint16]](bMatT)
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(sTmp[k], b0, hippoFmaf(sTmp[k + 1], b1, hippoFmaf(sTmp[k + 2], b2, hippoFmaf(sTmp[k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(sTmp[k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = hippoFmaf(tmpRow[k], hippoHalfToFloat(bT[k * outD + o]), acc)

  let idx = int64(t) * int64(outD) + int64(o)
  if yIsFp16 != 0'i32:
    let yArr16 = cast[ptr UncheckedArray[uint16]](y)
    yArr16[idx] = hippoFloatToHalf(hippoFmaf(scale, acc, hippoHalfToFloat(yArr16[idx])))
  else:
    let yArr = cast[ptr UncheckedArray[cfloat]](y)
    yArr[idx] = hippoFmaf(scale, acc, yArr[idx])

when HasWmma16:
  const
    LoraWmmaAStride = 72
    LoraWmmaBStride = 40

  proc loraProjectAWmmaF16Kernel(tmp, x, aMat: pointer,
                                 inDim, rank, seqLen, xIsFp16: cint) {.hippoGlobal.} =
    ## Opt #138: WMMA 32x32 (Bk=64) FP16 Stage-A LoRA GEMM (tmp[seqLen, rank] = x @ A^T).
    var sA {.hippoShared16.}: array[32 * LoraWmmaAStride, uint16]
    var sX {.hippoShared16.}: array[32 * LoraWmmaAStride, uint16]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let rBase = cint(blockIdx.x) * 32'i32
    let tBase = cint(blockIdx.y) * 32'i32
    let lr = tid shr 3'i32
    let lc = (tid and 7'i32) * 8'i32
    let alignedIn = (inDim and 3'i32) == 0'i32
    let aArr = cast[ptr UncheckedArray[uint16]](aMat)
    let xArr16 = cast[ptr UncheckedArray[uint16]](x)
    let xArr32 = cast[ptr UncheckedArray[cfloat]](x)
    var acc = hippoWmmaZeroF32()
    let aRowBase = int(warpM * 16'i32 + lane16) * LoraWmmaAStride
    let xRowBase = int(warpN * 16'i32 + lane16) * LoraWmmaAStride

    var kCol = 0'i32
    while kCol < inDim:
      let col = kCol + lc
      let full8 = alignedIn and (col + 7'i32 < inDim)
      for pass in 0 ..< 2:
        let lRow = lr + cint(pass * 16)
        let gr = rBase + lRow
        let aDst = int(lRow) * LoraWmmaAStride + int(lc)
        if gr < rank:
          let gOff = int64(gr) * int64(inDim) + int64(col)
          if full8:
            cast[ptr uint64](addr sA[aDst])[] = hippoLoadU64Aligned(cast[ptr uint8](addr aArr[gOff]))
            cast[ptr uint64](addr sA[aDst + 4])[] = hippoLoadU64Aligned(cast[ptr uint8](addr aArr[gOff + 4'i64]))
          else:
            for j in 0'i32 ..< 8'i32:
              sA[aDst + int(j)] = if col + j < inDim: aArr[gOff + int64(j)] else: 0'u16
        else:
          cast[ptr uint64](addr sA[aDst])[] = 0'u64
          cast[ptr uint64](addr sA[aDst + 4])[] = 0'u64

        let gt = tBase + lRow
        let xDst = int(lRow) * LoraWmmaAStride + int(lc)
        if gt < seqLen:
          let gOff = int64(gt) * int64(inDim) + int64(col)
          if xIsFp16 != 0'i32:
            if full8:
              cast[ptr uint64](addr sX[xDst])[] = hippoLoadU64Aligned(cast[ptr uint8](addr xArr16[gOff]))
              cast[ptr uint64](addr sX[xDst + 4])[] = hippoLoadU64Aligned(cast[ptr uint8](addr xArr16[gOff + 4'i64]))
            else:
              for j in 0'i32 ..< 8'i32:
                sX[xDst + int(j)] = if col + j < inDim: xArr16[gOff + int64(j)] else: 0'u16
          else:
            if col + 7'i32 < inDim:
              for j in 0'i32 ..< 8'i32:
                sX[xDst + int(j)] = hippoFloatToHalf(xArr32[gOff + int64(j)])
            else:
              for j in 0'i32 ..< 8'i32:
                sX[xDst + int(j)] = if col + j < inDim: hippoFloatToHalf(xArr32[gOff + int64(j)]) else: 0'u16
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
      hippoSyncthreads()

      let aTile = int(warpM * 16'i32) * LoraWmmaAStride
      let xTile = int(warpN * 16'i32) * LoraWmmaAStride
      template stepA(ko: static int) =
        var fa {.noinit.}: HippoWmmaTileFrag
        var fb {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fa, addr sA[aTile + ko], LoraWmmaAStride, lane16)
        wmmaLoadTile16(fb, addr sX[xTile + ko], LoraWmmaAStride, lane16)
        acc = wmmaMmaNative(fb, fa, acc)
      stepA(0); stepA(16); stepA(32); stepA(48)
      hippoSyncthreads()
      kCol = kCol + 64'i32

    wmmaFinalizeAcc(acc)
    let rOut = rBase + warpM * 16'i32 + lane16
    if rOut < rank:
      let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
      let tOff = tBase + warpN * 16'i32 + laneHi
      for i in 0 ..< 8:
        let gt = tOff + cint(i * 2)
        if gt < seqLen:
          tmpArr[int64(gt) * int64(rank) + int64(rOut)] = hippoWmmaGetF32(acc, i)

  template defineLoraProjectMultiAWmma32F16Kernel(procName: untyped, nMats: static int) =
    proc procName(tmp0, tmp1, tmp2, tmp3, x, a0, a1, a2, a3: pointer,
                  inDim, rank0, rank1, rank2, rank3, seqLen: cint) {.hippoGlobal.} =
      ## Opt #150: Shared-x multi-target (2/3/4x) WMMA 32x32 (Bk=64) Stage-A LoRA GEMM (reads x once for all targets, rank <= 32).
      var sX {.hippoShared16.}: array[32 * LoraWmmaAStride, uint16]
      var sA {.hippoShared16.}: array[32 * LoraWmmaAStride, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let tBase = cint(blockIdx.x) * 32'i32
      let lr = tid shr 3'i32
      let lc = (tid and 7'i32) * 8'i32
      let xArr16 = cast[ptr UncheckedArray[uint16]](x)
      let a0Arr = cast[ptr UncheckedArray[uint16]](a0)
      let a1Arr = cast[ptr UncheckedArray[uint16]](a1)
      when nMats >= 3:
        let a2Arr = cast[ptr UncheckedArray[uint16]](a2)
      else:
        discard tmp2; discard a2; discard rank2
      when nMats >= 4:
        let a3Arr = cast[ptr UncheckedArray[uint16]](a3)
      else:
        discard tmp3; discard a3; discard rank3
      let aRowBase = int(warpM * 16'i32 + lane16) * LoraWmmaAStride
      let xRowBase = int(warpN * 16'i32 + lane16) * LoraWmmaAStride
      var acc0 = hippoWmmaZeroF32()
      var acc1 = hippoWmmaZeroF32()
      when nMats >= 3:
        var acc2 = hippoWmmaZeroF32()
      when nMats >= 4:
        var acc3 = hippoWmmaZeroF32()

      let alignedIn = (inDim and 3'i32) == 0'i32
      var kCol = 0'i32
      while kCol < inDim:
        let col = kCol + lc
        let full8 = alignedIn and (col + 7'i32 < inDim)
        for pass in 0 ..< 2:
          let lRow = lr + cint(pass * 16)
          let gt = tBase + lRow
          let xDst = int(lRow) * LoraWmmaAStride + int(lc)
          if gt < seqLen:
            let gOff = int64(gt) * int64(inDim) + int64(col)
            if full8:
              cast[ptr uint64](addr sX[xDst])[] = hippoLoadU64Aligned(cast[ptr uint8](addr xArr16[gOff]))
              cast[ptr uint64](addr sX[xDst + 4])[] = hippoLoadU64Aligned(cast[ptr uint8](addr xArr16[gOff + 4'i64]))
            else:
              for j in 0'i32 ..< 8'i32:
                sX[xDst + int(j)] = if col + j < inDim: xArr16[gOff + int64(j)] else: 0'u16
          else:
            cast[ptr uint64](addr sX[xDst])[] = 0'u64
            cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64

        template doMatA(srcA, rLim, accVar: untyped) =
          block:
            for pass in 0 ..< 2:
              let lRow = lr + cint(pass * 16)
              let aDst = int(lRow) * LoraWmmaAStride + int(lc)
              if lRow < rLim:
                let gOff = int64(lRow) * int64(inDim) + int64(col)
                if full8:
                  cast[ptr uint64](addr sA[aDst])[] = hippoLoadU64Aligned(cast[ptr uint8](addr srcA[gOff]))
                  cast[ptr uint64](addr sA[aDst + 4])[] = hippoLoadU64Aligned(cast[ptr uint8](addr srcA[gOff + 4'i64]))
                else:
                  for j in 0'i32 ..< 8'i32:
                    sA[aDst + int(j)] = if col + j < inDim: srcA[gOff + int64(j)] else: 0'u16
              else:
                cast[ptr uint64](addr sA[aDst])[] = 0'u64
                cast[ptr uint64](addr sA[aDst + 4])[] = 0'u64
            hippoSyncthreads()
            let aTile = int(warpM * 16'i32) * LoraWmmaAStride
            let xTile = int(warpN * 16'i32) * LoraWmmaAStride
            for ks in 0 ..< 4:
              let ko = ks * 16
              var fa {.noinit.}: HippoWmmaTileFrag
              var fb {.noinit.}: HippoWmmaTileFrag
              wmmaLoadTile16(fa, addr sA[aTile + ko], LoraWmmaAStride, lane16)
              wmmaLoadTile16(fb, addr sX[xTile + ko], LoraWmmaAStride, lane16)
              accVar = wmmaMmaNative(fb, fa, accVar)
            hippoSyncthreads()

        doMatA(a0Arr, rank0, acc0)
        doMatA(a1Arr, rank1, acc1)
        when nMats >= 3:
          doMatA(a2Arr, rank2, acc2)
        when nMats >= 4:
          doMatA(a3Arr, rank3, acc3)
        kCol = kCol + 64'i32

      wmmaFinalizeAcc(acc0)
      wmmaFinalizeAcc(acc1)
      when nMats >= 3:
        wmmaFinalizeAcc(acc2)
      when nMats >= 4:
        wmmaFinalizeAcc(acc3)
      let rOut = warpM * 16'i32 + lane16
      let tOff = tBase + warpN * 16'i32 + laneHi
      template storeMatA(dstPtr, rLim, accVar: untyped) =
        block:
          if rOut < rLim:
            let dArr = cast[ptr UncheckedArray[cfloat]](dstPtr)
            for i in 0 ..< 8:
              let gt = tOff + cint(i * 2)
              if gt < seqLen:
                dArr[int64(gt) * int64(rLim) + int64(rOut)] = hippoWmmaGetF32(accVar, i)
      storeMatA(tmp0, rank0, acc0)
      storeMatA(tmp1, rank1, acc1)
      when nMats >= 3:
        storeMatA(tmp2, rank2, acc2)
      when nMats >= 4:
        storeMatA(tmp3, rank3, acc3)

  defineLoraProjectMultiAWmma32F16Kernel(loraProjectDualAWmma32F16Kernel, 2)
  defineLoraProjectMultiAWmma32F16Kernel(loraProjectTripleAWmma32F16Kernel, 3)
  defineLoraProjectMultiAWmma32F16Kernel(loraProjectQuadAWmma32F16Kernel, 4)

  template defineLoraProjectBAddWmmaF16Kernel(procName: untyped, tileN: static int, yF16: static bool) =
    proc procName(y, tmp, bMatT: pointer,
                  outDim, rank, seqLen: cint,
                  scale: cfloat) {.hippoGlobal.} =
      ## Opt #138/#139: WMMA 64x{16,32} (Bk=32) FP16 Stage-B LoRA GEMM (y += scale * tmp @ B_T, FP32 or FP16 y).
      var sB {.hippoShared16.}: array[64 * LoraWmmaBStride, uint16]
      var sT {.hippoShared16.}: array[tileN * LoraWmmaBStride, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let oBase = cint(blockIdx.x) * 64'i32
      let tBase = cint(blockIdx.y) * cint(tileN)
      let lkBase = tid shr 4'i32
      let loBase = (tid and 15'i32) * 4'i32
      let lt = tid shr 3'i32
      let lkt = (tid and 7'i32) * 4'i32
      let alignedO = (outDim and 3'i32) == 0'i32
      let bT = cast[ptr UncheckedArray[uint16]](bMatT)
      let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
      var acc0 = hippoWmmaZeroF32()
      when tileN == 32:
        var acc1 = hippoWmmaZeroF32()
      let bRowBase = int(warpId * 16'i32 + lane16) * LoraWmmaBStride
      let tRowBase0 = int(lane16) * LoraWmmaBStride
      when tileN == 32:
        let tRowBase1 = int(16'i32 + lane16) * LoraWmmaBStride

      var kCol = 0'i32
      while kCol < rank:
        let go0 = oBase + loBase
        let fullO4 = alignedO and (go0 + 3'i32 < outDim)
        for pass in 0 ..< 4:
          let lk = lkBase + cint(pass * 8)
          let gk = kCol + lk
          if gk < rank:
            let bOff = int64(gk) * int64(outDim) + int64(go0)
            if fullO4:
              let w64 = hippoLoadU64Aligned(cast[ptr uint8](addr bT[bOff]))
              sB[int(loBase) * LoraWmmaBStride + int(lk)] = uint16(w64 and 0xFFFF'u64)
              sB[int(loBase + 1'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 16'u64) and 0xFFFF'u64)
              sB[int(loBase + 2'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 32'u64) and 0xFFFF'u64)
              sB[int(loBase + 3'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 48'u64) and 0xFFFF'u64)
            else:
              for j in 0'i32 ..< 4'i32:
                sB[int(loBase + j) * LoraWmmaBStride + int(lk)] =
                  if go0 + j < outDim: bT[bOff + int64(j)] else: 0'u16
          else:
            for j in 0'i32 ..< 4'i32:
              sB[int(loBase + j) * LoraWmmaBStride + int(lk)] = 0'u16

        for tPass in 0 ..< (tileN div 16):
          let ltP = lt + cint(tPass * 16)
          let gt = tBase + ltP
          let tDst = int(ltP) * LoraWmmaBStride + int(lkt)
          if gt < seqLen:
            let tOff = int64(gt) * int64(rank) + int64(kCol + lkt)
            for j in 0'i32 ..< 4'i32:
              sT[tDst + int(j)] =
                if kCol + lkt + j < rank: hippoFloatToHalf(tmpArr[tOff + int64(j)]) else: 0'u16
          else:
            cast[ptr uint64](addr sT[tDst])[] = 0'u64
        hippoSyncthreads()

        let bTile = int(warpId * 16'i32) * LoraWmmaBStride
        template stepB(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb0 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sB[bTile + ko], LoraWmmaBStride, lane16)
          wmmaLoadTile16(fb0, addr sT[ko], LoraWmmaBStride, lane16)
          acc0 = wmmaMmaNative(fb0, fa, acc0)
          when tileN == 32:
            var fb1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fb1, addr sT[16 * LoraWmmaBStride + ko], LoraWmmaBStride, lane16)
            acc1 = wmmaMmaNative(fb1, fa, acc1)
        stepB(0)
        if kCol + 16'i32 < rank:
          stepB(16)
        hippoSyncthreads()
        kCol = kCol + 32'i32

      wmmaFinalizeAcc(acc0)
      when tileN == 32:
        wmmaFinalizeAcc(acc1)
      when yF16:
        if (outDim and 7'i32) == 0'i32 and (oBase + 64'i32) <= outDim:
          const EpStride = 68
          let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
          let et = tid shr 3'i32
          let ec = (tid and 7'i32) * 8'i32
          let yArr16 = cast[ptr UncheckedArray[uint16]](y)
          template emitCoalesced16(accVec: untyped, tOffBase: cint) =
            block:
              let oLocal = warpId * 16'i32 + lane16
              for i in 0 ..< 8:
                let ltE = laneHi + cint(i * 2)
                sEp[int(ltE) * EpStride + int(oLocal)] = scale * hippoWmmaGetF32(accVec, i)
              hippoSyncthreads()
              let gt = tOffBase + et
              if gt < seqLen:
                let idx = int64(gt) * int64(outDim) + int64(oBase + ec)
                let lo = hippoLoadU64Aligned(cast[ptr uint8](addr yArr16[idx]))
                let hi = hippoLoadU64Aligned(cast[ptr uint8](addr yArr16[idx + 4'i64]))
                let sOff = int(et) * EpStride + int(ec)
                let v0 = hippoHalfToFloat(uint16(lo and 0xFFFF'u64)) + sEp[sOff + 0]
                let v1 = hippoHalfToFloat(uint16((lo shr 16'u64) and 0xFFFF'u64)) + sEp[sOff + 1]
                let v2 = hippoHalfToFloat(uint16((lo shr 32'u64) and 0xFFFF'u64)) + sEp[sOff + 2]
                let v3 = hippoHalfToFloat(uint16(lo shr 48'u64)) + sEp[sOff + 3]
                let v4 = hippoHalfToFloat(uint16(hi and 0xFFFF'u64)) + sEp[sOff + 4]
                let v5 = hippoHalfToFloat(uint16((hi shr 16'u64) and 0xFFFF'u64)) + sEp[sOff + 5]
                let v6 = hippoHalfToFloat(uint16((hi shr 32'u64) and 0xFFFF'u64)) + sEp[sOff + 6]
                let v7 = hippoHalfToFloat(uint16(hi shr 48'u64)) + sEp[sOff + 7]
                cast[ptr uint64](addr yArr16[idx])[] = wmmaPackHalf4Dev(v0, v1, v2, v3)
                cast[ptr uint64](addr yArr16[idx + 4'i64])[] = wmmaPackHalf4Dev(v4, v5, v6, v7)
              hippoSyncthreads()
          emitCoalesced16(acc0, tBase)
          when tileN == 32:
            emitCoalesced16(acc1, tBase + 16'i32)
          return
      else:
        if (outDim and 3'i32) == 0'i32 and (oBase + 64'i32) <= outDim:
          const EpStride = 68
          let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
          let et = tid shr 3'i32
          let ec = (tid and 7'i32) * 8'i32
          let yArr = cast[ptr UncheckedArray[cfloat]](y)
          template emitCoalescedF32_16(accVec: untyped, tOffBase: cint) =
            block:
              let oLocal = warpId * 16'i32 + lane16
              for i in 0 ..< 8:
                let ltE = laneHi + cint(i * 2)
                sEp[int(ltE) * EpStride + int(oLocal)] = scale * hippoWmmaGetF32(accVec, i)
              hippoSyncthreads()
              let gt = tOffBase + et
              if gt < seqLen:
                let idx = int64(gt) * int64(outDim) + int64(oBase + ec)
                let sOff = int(et) * EpStride + int(ec)
                var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
                hippoLoadF32x4Aligned(addr yArr[idx], v0, v1, v2, v3)
                hippoLoadF32x4Aligned(addr yArr[idx + 4'i64], v4, v5, v6, v7)
                when declared(wmmaStoreF32x4Dev):
                  wmmaStoreF32x4Dev(addr yArr[idx],
                                    v0 + sEp[sOff + 0], v1 + sEp[sOff + 1],
                                    v2 + sEp[sOff + 2], v3 + sEp[sOff + 3])
                  wmmaStoreF32x4Dev(addr yArr[idx + 4'i64],
                                    v4 + sEp[sOff + 4], v5 + sEp[sOff + 5],
                                    v6 + sEp[sOff + 6], v7 + sEp[sOff + 7])
                else:
                  yArr[idx + 0'i64] = v0 + sEp[sOff + 0]
                  yArr[idx + 1'i64] = v1 + sEp[sOff + 1]
                  yArr[idx + 2'i64] = v2 + sEp[sOff + 2]
                  yArr[idx + 3'i64] = v3 + sEp[sOff + 3]
                  yArr[idx + 4'i64] = v4 + sEp[sOff + 4]
                  yArr[idx + 5'i64] = v5 + sEp[sOff + 5]
                  yArr[idx + 6'i64] = v6 + sEp[sOff + 6]
                  yArr[idx + 7'i64] = v7 + sEp[sOff + 7]
              hippoSyncthreads()
          emitCoalescedF32_16(acc0, tBase)
          when tileN == 32:
            emitCoalescedF32_16(acc1, tBase + 16'i32)
          return

      let oOut = oBase + warpId * 16'i32 + lane16
      if oOut < outDim:
        template emitAcc(accVec: untyped, tOffBase: cint) =
          for i in 0 ..< 8:
            let gt = tOffBase + laneHi + cint(i * 2)
            if gt < seqLen:
              let idx = int64(gt) * int64(outDim) + int64(oOut)
              when yF16:
                let yArr16 = cast[ptr UncheckedArray[uint16]](y)
                yArr16[idx] = hippoFloatToHalf(hippoFmaf(scale, hippoWmmaGetF32(accVec, i), hippoHalfToFloat(yArr16[idx])))
              else:
                let yArr = cast[ptr UncheckedArray[cfloat]](y)
                yArr[idx] = hippoFmaf(scale, hippoWmmaGetF32(accVec, i), yArr[idx])
        emitAcc(acc0, tBase)
        when tileN == 32:
          emitAcc(acc1, tBase + 16'i32)

  defineLoraProjectBAddWmmaF16Kernel(loraProjectBAddWmma64x16F32Kernel, 16, false)
  defineLoraProjectBAddWmmaF16Kernel(loraProjectBAddWmma64x16F16Kernel, 16, true)
  defineLoraProjectBAddWmmaF16Kernel(loraProjectBAddWmma64x32F32Kernel, 32, false)
  defineLoraProjectBAddWmmaF16Kernel(loraProjectBAddWmma64x32F16Kernel, 32, true)

  template loraWmma16x16KLoop(sB, sT, bMatT, tmp, outDim, rank, seqLen, oBase, tBase, acc0: untyped) =
    let tid = cint(threadIdx.x)
    let lane16 = tid and 15'i32
    let lkBase = tid shr 2'i32
    let loBase = (tid and 3'i32) * 4'i32
    let ltBase = tid shr 3'i32
    let lkt = (tid and 7'i32) * 4'i32
    let alignedO = (outDim and 3'i32) == 0'i32
    let bT = cast[ptr UncheckedArray[uint16]](bMatT)
    let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
    var kCol = 0'i32
    while kCol < rank:
      let go0 = oBase + loBase
      let fullO4 = alignedO and (go0 + 3'i32 < outDim)
      for pass in 0 ..< 4:
        let lk = lkBase + cint(pass * 8)
        let gk = kCol + lk
        if gk < rank:
          let bOff = int64(gk) * int64(outDim) + int64(go0)
          if fullO4:
            let w64 = hippoLoadU64Aligned(cast[ptr uint8](addr bT[bOff]))
            sB[int(loBase) * LoraWmmaBStride + int(lk)] = uint16(w64 and 0xFFFF'u64)
            sB[int(loBase + 1'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 16'u64) and 0xFFFF'u64)
            sB[int(loBase + 2'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 32'u64) and 0xFFFF'u64)
            sB[int(loBase + 3'i32) * LoraWmmaBStride + int(lk)] = uint16(w64 shr 48'u64)
          else:
            for j in 0'i32 ..< 4'i32:
              sB[int(loBase + j) * LoraWmmaBStride + int(lk)] =
                if go0 + j < outDim: bT[bOff + int64(j)] else: 0'u16
        else:
          for j in 0'i32 ..< 4'i32:
            sB[int(loBase + j) * LoraWmmaBStride + int(lk)] = 0'u16
      for pass in 0 ..< 4:
        let lt = ltBase + cint(pass * 4)
        let gt = tBase + lt
        let tDst = int(lt) * LoraWmmaBStride + int(lkt)
        if gt < seqLen:
          let tOff = int64(gt) * int64(rank) + int64(kCol + lkt)
          for j in 0'i32 ..< 4'i32:
            sT[tDst + int(j)] =
              if kCol + lkt + j < rank: hippoFloatToHalf(tmpArr[tOff + int64(j)]) else: 0'u16
        else:
          cast[ptr uint64](addr sT[tDst])[] = 0'u64
      hippoSyncthreads()
      template step16(ko: static int) =
        var fa {.noinit.}: HippoWmmaTileFrag
        var fb0 {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fa, addr sB[ko], LoraWmmaBStride, lane16)
        wmmaLoadTile16(fb0, addr sT[ko], LoraWmmaBStride, lane16)
        acc0 = wmmaMmaNative(fb0, fa, acc0)
      step16(0)
      if kCol + 16'i32 < rank:
        step16(16)
      hippoSyncthreads()
      kCol = kCol + 32'i32
    wmmaFinalizeAcc(acc0)

  template defineLoraProjectBAddWmma16x16Kernel(procName: untyped, yF16: static bool) =
    proc procName(y, tmp, bMatT: pointer, outDim, rank, seqLen: cint, scale: cfloat) {.hippoGlobal.} =
      ## Opt #176: 1-warp (32T) 16x16 WMMA Stage-B LoRA add for 4x higher SM utilization on large-CU CUDA (seqLen 9..32).
      var sB {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
      var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
      let oBase = cint(blockIdx.x) * 16'i32
      let tBase = cint(blockIdx.y) * 16'i32
      var acc0 = hippoWmmaZeroF32()
      loraWmma16x16KLoop(sB, sT, bMatT, tmp, outDim, rank, seqLen, oBase, tBase, acc0)
      let tid = cint(threadIdx.x)
      let lane16 = tid and 15'i32
      let laneHi = tid shr 4'i32
      when not yF16:
        if (outDim and 3'i32) == 0'i32 and (oBase + 16'i32) <= outDim:
          const EpStride16 = 20
          let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
          for i in 0 ..< 8:
            sEp[int(laneHi + cint(i * 2)) * EpStride16 + int(lane16)] = scale * hippoWmmaGetF32(acc0, i)
          hippoSyncthreads()
          let et0 = tid shr 2'i32
          let ec = (tid and 3'i32) * 4'i32
          let yArr = cast[ptr UncheckedArray[cfloat]](y)
          for pass in 0'i32 ..< 2'i32:
            let et = et0 + pass * 8'i32
            let gt = tBase + et
            if gt < seqLen:
              let idx = int64(gt) * int64(outDim) + int64(oBase + ec)
              let sOff = int(et) * EpStride16 + int(ec)
              var v0, v1, v2, v3: cfloat
              hippoLoadF32x4Aligned(addr yArr[idx], v0, v1, v2, v3)
              when declared(wmmaStoreF32x4Dev):
                wmmaStoreF32x4Dev(addr yArr[idx],
                                  v0 + sEp[sOff + 0], v1 + sEp[sOff + 1],
                                  v2 + sEp[sOff + 2], v3 + sEp[sOff + 3])
              else:
                yArr[idx + 0'i64] = v0 + sEp[sOff + 0]
                yArr[idx + 1'i64] = v1 + sEp[sOff + 1]
                yArr[idx + 2'i64] = v2 + sEp[sOff + 2]
                yArr[idx + 3'i64] = v3 + sEp[sOff + 3]
          return
      let oOut = oBase + lane16
      if oOut < outDim:
        for i in 0 ..< 8:
          let gt = tBase + laneHi + cint(i * 2)
          if gt < seqLen:
            let idx = int64(gt) * int64(outDim) + int64(oOut)
            when yF16:
              let yArr16 = cast[ptr UncheckedArray[uint16]](y)
              yArr16[idx] = hippoFloatToHalf(hippoFmaf(scale, hippoWmmaGetF32(acc0, i), hippoHalfToFloat(yArr16[idx])))
            else:
              let yArr = cast[ptr UncheckedArray[cfloat]](y)
              yArr[idx] = hippoFmaf(scale, hippoWmmaGetF32(acc0, i), yArr[idx])

  defineLoraProjectBAddWmma16x16Kernel(loraProjectBAddWmma16x16F32Kernel, false)
  defineLoraProjectBAddWmma16x16Kernel(loraProjectBAddWmma16x16F16Kernel, true)

  proc loraProjectDualBWriteWmma16x16Kernel(outGateUp, tmpG, tmpU, bTG, bTU: pointer,
                                            outDim, rankG, rankU, seqLen: cint,
                                            scaleG, scaleU: cfloat) {.hippoGlobal.} =
    ## Opt #176: 1-warp (32T) Dual 16x16 WMMA Stage-B write for shared-expert gate+up LoRA (4x SM utilization on CUDA).
    var sB {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    let tid = cint(threadIdx.x)
    let lane16 = tid and 15'i32
    let laneHi = tid shr 4'i32
    let isUp = cint(blockIdx.z) != 0'i32
    let rank = if isUp: rankU else: rankG
    let scale = if isUp: scaleU else: scaleG
    let tmp = if isUp: tmpU else: tmpG
    let bMatT = if isUp: bTU else: bTG
    let oBase = cint(blockIdx.x) * 16'i32
    let tBase = cint(blockIdx.y) * 16'i32
    let outOff = if isUp: outDim else: 0'i32
    let outStride = 2'i32 * outDim
    let dstArr = cast[ptr UncheckedArray[cfloat]](outGateUp)
    if rank <= 0'i32:
      let oOut = oBase + lane16
      if oOut < outDim:
        for i in 0 ..< 8:
          let gt = tBase + laneHi + cint(i * 2)
          if gt < seqLen:
            dstArr[int64(gt) * int64(outStride) + int64(outOff) + int64(oOut)] = 0.0'f32
      return
    var acc0 = hippoWmmaZeroF32()
    loraWmma16x16KLoop(sB, sT, bMatT, tmp, outDim, rank, seqLen, oBase, tBase, acc0)
    if (outDim and 3'i32) == 0'i32 and (oBase + 16'i32) <= outDim:
      const EpStride16 = 20
      let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
      for i in 0 ..< 8:
        sEp[int(laneHi + cint(i * 2)) * EpStride16 + int(lane16)] = scale * hippoWmmaGetF32(acc0, i)
      hippoSyncthreads()
      let et0 = tid shr 2'i32
      let ec = (tid and 3'i32) * 4'i32
      for pass in 0'i32 ..< 2'i32:
        let et = et0 + pass * 8'i32
        let gt = tBase + et
        if gt < seqLen:
          let idx = int64(gt) * int64(outStride) + int64(outOff) + int64(oBase + ec)
          let sOff = int(et) * EpStride16 + int(ec)
          when declared(wmmaStoreF32x4Dev):
            wmmaStoreF32x4Dev(addr dstArr[idx], sEp[sOff + 0], sEp[sOff + 1], sEp[sOff + 2], sEp[sOff + 3])
          else:
            dstArr[idx + 0'i64] = sEp[sOff + 0]
            dstArr[idx + 1'i64] = sEp[sOff + 1]
            dstArr[idx + 2'i64] = sEp[sOff + 2]
            dstArr[idx + 3'i64] = sEp[sOff + 3]
      return
    let oOut = oBase + lane16
    if oOut < outDim:
      for i in 0 ..< 8:
        let gt = tBase + laneHi + cint(i * 2)
        if gt < seqLen:
          dstArr[int64(gt) * int64(outStride) + int64(outOff) + int64(oOut)] = scale * hippoWmmaGetF32(acc0, i)

  proc loraProjectBAddWeightedWmma16x16Kernel(dst, tmp, bMatT, weights: pointer,
                                              outDim, outOff, outStride, rank, slotIdx, weightStride, seqLen: cint,
                                              scale: cfloat) {.hippoGlobal.} =
    ## Opt #176: 1-warp (32T) 16x16 WMMA Stage-B weighted add for shared-expert down LoRA (4x SM utilization on CUDA).
    var sB {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    let tid = cint(threadIdx.x)
    let lane16 = tid and 15'i32
    let laneHi = tid shr 4'i32
    let oBase = cint(blockIdx.x) * 16'i32
    let tBase = cint(blockIdx.y) * 16'i32
    var acc0 = hippoWmmaZeroF32()
    loraWmma16x16KLoop(sB, sT, bMatT, tmp, outDim, rank, seqLen, oBase, tBase, acc0)
    let dstArr = cast[ptr UncheckedArray[cfloat]](dst)
    let wArr = cast[ptr UncheckedArray[cfloat]](weights)
    if (outDim and 3'i32) == 0'i32 and (outOff and 3'i32) == 0'i32 and (outStride and 3'i32) == 0'i32 and
       (oBase + 16'i32) <= outDim:
      const EpStride16 = 20
      let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
      for i in 0 ..< 8:
        sEp[int(laneHi + cint(i * 2)) * EpStride16 + int(lane16)] = scale * hippoWmmaGetF32(acc0, i)
      hippoSyncthreads()
      let et0 = tid shr 2'i32
      let ec = (tid and 3'i32) * 4'i32
      for pass in 0'i32 ..< 2'i32:
        let et = et0 + pass * 8'i32
        let gt = tBase + et
        if gt < seqLen:
          let wt = wArr[int64(gt) * int64(weightStride) + int64(slotIdx)]
          let idx = int64(gt) * int64(outStride) + int64(outOff) + int64(oBase + ec)
          let sOff = int(et) * EpStride16 + int(ec)
          var v0, v1, v2, v3: cfloat
          hippoLoadF32x4Aligned(addr dstArr[idx], v0, v1, v2, v3)
          when declared(wmmaStoreF32x4Dev):
            wmmaStoreF32x4Dev(addr dstArr[idx],
                              hippoFmaf(wt, sEp[sOff + 0], v0), hippoFmaf(wt, sEp[sOff + 1], v1),
                              hippoFmaf(wt, sEp[sOff + 2], v2), hippoFmaf(wt, sEp[sOff + 3], v3))
          else:
            dstArr[idx + 0'i64] = hippoFmaf(wt, sEp[sOff + 0], v0)
            dstArr[idx + 1'i64] = hippoFmaf(wt, sEp[sOff + 1], v1)
            dstArr[idx + 2'i64] = hippoFmaf(wt, sEp[sOff + 2], v2)
            dstArr[idx + 3'i64] = hippoFmaf(wt, sEp[sOff + 3], v3)
      return
    let oOut = oBase + lane16
    if oOut < outDim:
      for i in 0 ..< 8:
        let gt = tBase + laneHi + cint(i * 2)
        if gt < seqLen:
          let effSc = scale * wArr[int64(gt) * int64(weightStride) + int64(slotIdx)]
          let idx = int64(gt) * int64(outStride) + int64(outOff) + int64(oOut)
          dstArr[idx] = hippoFmaf(effSc, hippoWmmaGetF32(acc0, i), dstArr[idx])

  template defineLoraProjectBExtWmma64x16Kernel(procName: untyped, isWriteStrided: static bool) =
    proc procName(dst, tmp, bMatT, weights: pointer,
                  outDim, outOff, outStride, rank, slotIdx, weightStride, seqLen: cint,
                  scale: cfloat) {.hippoGlobal.} =
      ## Opt #149: WMMA 64x16 (Bk=32) FP16 Stage-B LoRA for strided write (shGate/shUp) or weighted add (shDown).
      var sB {.hippoShared16.}: array[64 * LoraWmmaBStride, uint16]
      var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let oBase = cint(blockIdx.x) * 64'i32
      let tBase = cint(blockIdx.y) * 16'i32
      let lkBase = tid shr 4'i32
      let loBase = (tid and 15'i32) * 4'i32
      let lt = tid shr 3'i32
      let lkt = (tid and 7'i32) * 4'i32
      let alignedO = (outDim and 3'i32) == 0'i32
      let bT = cast[ptr UncheckedArray[uint16]](bMatT)
      let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
      var acc0 = hippoWmmaZeroF32()
      let bRowBase = int(warpId * 16'i32 + lane16) * LoraWmmaBStride
      let tRowBase0 = int(lane16) * LoraWmmaBStride

      var kCol = 0'i32
      while kCol < rank:
        let go0 = oBase + loBase
        let fullO4 = alignedO and (go0 + 3'i32 < outDim)
        for pass in 0 ..< 4:
          let lk = lkBase + cint(pass * 8)
          let gk = kCol + lk
          if gk < rank:
            let bOff = int64(gk) * int64(outDim) + int64(go0)
            if fullO4:
              let w64 = hippoLoadU64Aligned(cast[ptr uint8](addr bT[bOff]))
              sB[int(loBase) * LoraWmmaBStride + int(lk)] = uint16(w64 and 0xFFFF'u64)
              sB[int(loBase + 1'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 16'u64) and 0xFFFF'u64)
              sB[int(loBase + 2'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 32'u64) and 0xFFFF'u64)
              sB[int(loBase + 3'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 48'u64) and 0xFFFF'u64)
            else:
              for j in 0'i32 ..< 4'i32:
                sB[int(loBase + j) * LoraWmmaBStride + int(lk)] =
                  if go0 + j < outDim: bT[bOff + int64(j)] else: 0'u16
          else:
            for j in 0'i32 ..< 4'i32:
              sB[int(loBase + j) * LoraWmmaBStride + int(lk)] = 0'u16

        let gt = tBase + lt
        let tDst = int(lt) * LoraWmmaBStride + int(lkt)
        if gt < seqLen:
          let tOff = int64(gt) * int64(rank) + int64(kCol + lkt)
          for j in 0'i32 ..< 4'i32:
            sT[tDst + int(j)] =
              if kCol + lkt + j < rank: hippoFloatToHalf(tmpArr[tOff + int64(j)]) else: 0'u16
        else:
          cast[ptr uint64](addr sT[tDst])[] = 0'u64
        hippoSyncthreads()

        let bTile = int(warpId * 16'i32) * LoraWmmaBStride
        template stepB(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb0 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sB[bTile + ko], LoraWmmaBStride, lane16)
          wmmaLoadTile16(fb0, addr sT[ko], LoraWmmaBStride, lane16)
          acc0 = wmmaMmaNative(fb0, fa, acc0)
        stepB(0)
        if kCol + 16'i32 < rank:
          stepB(16)
        hippoSyncthreads()
        kCol = kCol + 32'i32

      wmmaFinalizeAcc(acc0)
      if (outDim and 3'i32) == 0'i32 and (outOff and 3'i32) == 0'i32 and (outStride and 3'i32) == 0'i32 and
         (oBase + 64'i32) <= outDim:
        const EpStride = 68
        let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
        let et = tid shr 3'i32
        let ec = (tid and 7'i32) * 8'i32
        let dstArr = cast[ptr UncheckedArray[cfloat]](dst)
        let oLocal = warpId * 16'i32 + lane16
        for i in 0 ..< 8:
          let ltE = laneHi + cint(i * 2)
          sEp[int(ltE) * EpStride + int(oLocal)] = scale * hippoWmmaGetF32(acc0, i)
        hippoSyncthreads()
        let gt = tBase + et
        if gt < seqLen:
          let idx = int64(gt) * int64(outStride) + int64(outOff) + int64(oBase + ec)
          let sOff = int(et) * EpStride + int(ec)
          when isWriteStrided:
            discard weights; discard slotIdx; discard weightStride
            when declared(wmmaStoreF32x4Dev):
              wmmaStoreF32x4Dev(addr dstArr[idx], sEp[sOff + 0], sEp[sOff + 1], sEp[sOff + 2], sEp[sOff + 3])
              wmmaStoreF32x4Dev(addr dstArr[idx + 4'i64], sEp[sOff + 4], sEp[sOff + 5], sEp[sOff + 6], sEp[sOff + 7])
            else:
              dstArr[idx + 0'i64] = sEp[sOff + 0]
              dstArr[idx + 1'i64] = sEp[sOff + 1]
              dstArr[idx + 2'i64] = sEp[sOff + 2]
              dstArr[idx + 3'i64] = sEp[sOff + 3]
              dstArr[idx + 4'i64] = sEp[sOff + 4]
              dstArr[idx + 5'i64] = sEp[sOff + 5]
              dstArr[idx + 6'i64] = sEp[sOff + 6]
              dstArr[idx + 7'i64] = sEp[sOff + 7]
          else:
            let wArr = cast[ptr UncheckedArray[cfloat]](weights)
            let wt = wArr[int64(gt) * int64(weightStride) + int64(slotIdx)]
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            hippoLoadF32x4Aligned(addr dstArr[idx], v0, v1, v2, v3)
            hippoLoadF32x4Aligned(addr dstArr[idx + 4'i64], v4, v5, v6, v7)
            when declared(wmmaStoreF32x4Dev):
              wmmaStoreF32x4Dev(addr dstArr[idx],
                                hippoFmaf(wt, sEp[sOff + 0], v0), hippoFmaf(wt, sEp[sOff + 1], v1),
                                hippoFmaf(wt, sEp[sOff + 2], v2), hippoFmaf(wt, sEp[sOff + 3], v3))
              wmmaStoreF32x4Dev(addr dstArr[idx + 4'i64],
                                hippoFmaf(wt, sEp[sOff + 4], v4), hippoFmaf(wt, sEp[sOff + 5], v5),
                                hippoFmaf(wt, sEp[sOff + 6], v6), hippoFmaf(wt, sEp[sOff + 7], v7))
            else:
              dstArr[idx + 0'i64] = hippoFmaf(wt, sEp[sOff + 0], v0)
              dstArr[idx + 1'i64] = hippoFmaf(wt, sEp[sOff + 1], v1)
              dstArr[idx + 2'i64] = hippoFmaf(wt, sEp[sOff + 2], v2)
              dstArr[idx + 3'i64] = hippoFmaf(wt, sEp[sOff + 3], v3)
              dstArr[idx + 4'i64] = hippoFmaf(wt, sEp[sOff + 4], v4)
              dstArr[idx + 5'i64] = hippoFmaf(wt, sEp[sOff + 5], v5)
              dstArr[idx + 6'i64] = hippoFmaf(wt, sEp[sOff + 6], v6)
              dstArr[idx + 7'i64] = hippoFmaf(wt, sEp[sOff + 7], v7)
        return
      let oOut = oBase + warpId * 16'i32 + lane16
      if oOut < outDim:
        let dstArr = cast[ptr UncheckedArray[cfloat]](dst)
        when isWriteStrided:
          discard weights; discard slotIdx; discard weightStride
          for i in 0 ..< 8:
            let gt = tBase + laneHi + cint(i * 2)
            if gt < seqLen:
              dstArr[int64(gt) * int64(outStride) + int64(outOff) + int64(oOut)] = scale * hippoWmmaGetF32(acc0, i)
        else:
          let wArr = cast[ptr UncheckedArray[cfloat]](weights)
          for i in 0 ..< 8:
            let gt = tBase + laneHi + cint(i * 2)
            if gt < seqLen:
              let effSc = scale * wArr[int64(gt) * int64(weightStride) + int64(slotIdx)]
              let idx = int64(gt) * int64(outStride) + int64(outOff) + int64(oOut)
              dstArr[idx] = hippoFmaf(effSc, hippoWmmaGetF32(acc0, i), dstArr[idx])

  defineLoraProjectBExtWmma64x16Kernel(loraProjectBWriteStridedWmma64x16Kernel, true)
  defineLoraProjectBExtWmma64x16Kernel(loraProjectBAddWeightedWmma64x16Kernel, false)

  proc loraProjectDualBWriteWmma64x16Kernel(outGateUp, tmpG, tmpU, bTG, bTU: pointer,
                                            outDim, rankG, rankU, seqLen: cint,
                                            scaleG, scaleU: cfloat) {.hippoGlobal.} =
    ## Opt #174: 1-launch Dual WMMA 64x16 (Bk=32) Stage-B write for shared-expert gate+up LoRA (blockIdx.z = 0/1).
    var sB {.hippoShared16.}: array[64 * LoraWmmaBStride, uint16]
    var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let isUp = cint(blockIdx.z) != 0'i32
    let rank = if isUp: rankU else: rankG
    let scale = if isUp: scaleU else: scaleG
    let tmp = if isUp: tmpU else: tmpG
    let bMatT = if isUp: bTU else: bTG
    let oBase = cint(blockIdx.x) * 64'i32
    let tBase = cint(blockIdx.y) * 16'i32
    let outOff = if isUp: outDim else: 0'i32
    let outStride = 2'i32 * outDim
    let dstArr = cast[ptr UncheckedArray[cfloat]](outGateUp)
    if rank <= 0'i32:
      let oOut = oBase + warpId * 16'i32 + lane16
      if oOut < outDim:
        for i in 0 ..< 8:
          let gt = tBase + laneHi + cint(i * 2)
          if gt < seqLen:
            dstArr[int64(gt) * int64(outStride) + int64(outOff) + int64(oOut)] = 0.0'f32
      return
    let lkBase = tid shr 4'i32
    let loBase = (tid and 15'i32) * 4'i32
    let lt = tid shr 3'i32
    let lkt = (tid and 7'i32) * 4'i32
    let alignedO = (outDim and 3'i32) == 0'i32
    let bT = cast[ptr UncheckedArray[uint16]](bMatT)
    let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
    var acc0 = hippoWmmaZeroF32()

    var kCol = 0'i32
    while kCol < rank:
      let go0 = oBase + loBase
      let fullO4 = alignedO and (go0 + 3'i32 < outDim)
      for pass in 0 ..< 4:
        let lk = lkBase + cint(pass * 8)
        let gk = kCol + lk
        if gk < rank:
          let bOff = int64(gk) * int64(outDim) + int64(go0)
          if fullO4:
            let w64 = hippoLoadU64Aligned(cast[ptr uint8](addr bT[bOff]))
            sB[int(loBase) * LoraWmmaBStride + int(lk)] = uint16(w64 and 0xFFFF'u64)
            sB[int(loBase + 1'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 16'u64) and 0xFFFF'u64)
            sB[int(loBase + 2'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 32'u64) and 0xFFFF'u64)
            sB[int(loBase + 3'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 48'u64) and 0xFFFF'u64)
          else:
            for j in 0'i32 ..< 4'i32:
              sB[int(loBase + j) * LoraWmmaBStride + int(lk)] =
                if go0 + j < outDim: bT[bOff + int64(j)] else: 0'u16
        else:
          for j in 0'i32 ..< 4'i32:
            sB[int(loBase + j) * LoraWmmaBStride + int(lk)] = 0'u16
      let gt = tBase + lt
      let tDst = int(lt) * LoraWmmaBStride + int(lkt)
      if gt < seqLen:
        let tOff = int64(gt) * int64(rank) + int64(kCol + lkt)
        for j in 0'i32 ..< 4'i32:
          sT[tDst + int(j)] =
            if kCol + lkt + j < rank: hippoFloatToHalf(tmpArr[tOff + int64(j)]) else: 0'u16
      else:
        cast[ptr uint64](addr sT[tDst])[] = 0'u64
      hippoSyncthreads()
      let bTile = int(warpId * 16'i32) * LoraWmmaBStride
      template stepB(ko: static int) =
        var fa {.noinit.}: HippoWmmaTileFrag
        var fb0 {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fa, addr sB[bTile + ko], LoraWmmaBStride, lane16)
        wmmaLoadTile16(fb0, addr sT[ko], LoraWmmaBStride, lane16)
        acc0 = wmmaMmaNative(fb0, fa, acc0)
      stepB(0)
      if kCol + 16'i32 < rank:
        stepB(16)
      hippoSyncthreads()
      kCol = kCol + 32'i32

    wmmaFinalizeAcc(acc0)
    if alignedO and (oBase + 64'i32) <= outDim:
      const EpStride = 68
      let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
      let et = tid shr 3'i32
      let ec = (tid and 7'i32) * 8'i32
      let oLocal = warpId * 16'i32 + lane16
      for i in 0 ..< 8:
        let ltE = laneHi + cint(i * 2)
        sEp[int(ltE) * EpStride + int(oLocal)] = scale * hippoWmmaGetF32(acc0, i)
      hippoSyncthreads()
      let gt = tBase + et
      if gt < seqLen:
        let idx = int64(gt) * int64(outStride) + int64(outOff) + int64(oBase + ec)
        let sOff = int(et) * EpStride + int(ec)
        when declared(wmmaStoreF32x4Dev):
          wmmaStoreF32x4Dev(addr dstArr[idx], sEp[sOff + 0], sEp[sOff + 1], sEp[sOff + 2], sEp[sOff + 3])
          wmmaStoreF32x4Dev(addr dstArr[idx + 4'i64], sEp[sOff + 4], sEp[sOff + 5], sEp[sOff + 6], sEp[sOff + 7])
        else:
          dstArr[idx + 0'i64] = sEp[sOff + 0]
          dstArr[idx + 1'i64] = sEp[sOff + 1]
          dstArr[idx + 2'i64] = sEp[sOff + 2]
          dstArr[idx + 3'i64] = sEp[sOff + 3]
          dstArr[idx + 4'i64] = sEp[sOff + 4]
          dstArr[idx + 5'i64] = sEp[sOff + 5]
          dstArr[idx + 6'i64] = sEp[sOff + 6]
          dstArr[idx + 7'i64] = sEp[sOff + 7]
      return
    let oOut = oBase + warpId * 16'i32 + lane16
    if oOut < outDim:
      for i in 0 ..< 8:
        let gt = tBase + laneHi + cint(i * 2)
        if gt < seqLen:
          dstArr[int64(gt) * int64(outStride) + int64(outOff) + int64(oOut)] = scale * hippoWmmaGetF32(acc0, i)

  template loraMultiBAddWmma64x16Body(sB, sT, y, tmp, bMatT, outDim, rank, seqLen, oBase, tBase, scale: untyped,
                                      yF16: static bool) =
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let lkBase = tid shr 4'i32
    let loBase = (tid and 15'i32) * 4'i32
    let lt = tid shr 3'i32
    let lkt = (tid and 7'i32) * 4'i32
    let alignedO = (outDim and 3'i32) == 0'i32
    let bT = cast[ptr UncheckedArray[uint16]](bMatT)
    let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
    var acc0 = hippoWmmaZeroF32()

    var kCol = 0'i32
    while kCol < rank:
      let go0 = oBase + loBase
      let fullO4 = alignedO and (go0 + 3'i32 < outDim)
      for pass in 0 ..< 4:
        let lk = lkBase + cint(pass * 8)
        let gk = kCol + lk
        if gk < rank:
          let bOff = int64(gk) * int64(outDim) + int64(go0)
          if fullO4:
            let w64 = hippoLoadU64Aligned(cast[ptr uint8](addr bT[bOff]))
            sB[int(loBase) * LoraWmmaBStride + int(lk)] = uint16(w64 and 0xFFFF'u64)
            sB[int(loBase + 1'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 16'u64) and 0xFFFF'u64)
            sB[int(loBase + 2'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 32'u64) and 0xFFFF'u64)
            sB[int(loBase + 3'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 48'u64) and 0xFFFF'u64)
          else:
            for j in 0'i32 ..< 4'i32:
              sB[int(loBase + j) * LoraWmmaBStride + int(lk)] =
                if go0 + j < outDim: bT[bOff + int64(j)] else: 0'u16
        else:
          for j in 0'i32 ..< 4'i32:
            sB[int(loBase + j) * LoraWmmaBStride + int(lk)] = 0'u16
      let gt = tBase + lt
      let tDst = int(lt) * LoraWmmaBStride + int(lkt)
      if gt < seqLen:
        let tOff = int64(gt) * int64(rank) + int64(kCol + lkt)
        for j in 0'i32 ..< 4'i32:
          sT[tDst + int(j)] =
            if kCol + lkt + j < rank: hippoFloatToHalf(tmpArr[tOff + int64(j)]) else: 0'u16
      else:
        cast[ptr uint64](addr sT[tDst])[] = 0'u64
      hippoSyncthreads()
      let bTile = int(warpId * 16'i32) * LoraWmmaBStride
      template stepB(ko: static int) =
        var fa {.noinit.}: HippoWmmaTileFrag
        var fb0 {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fa, addr sB[bTile + ko], LoraWmmaBStride, lane16)
        wmmaLoadTile16(fb0, addr sT[ko], LoraWmmaBStride, lane16)
        acc0 = wmmaMmaNative(fb0, fa, acc0)
      stepB(0)
      if kCol + 16'i32 < rank:
        stepB(16)
      hippoSyncthreads()
      kCol = kCol + 32'i32

    wmmaFinalizeAcc(acc0)
    when yF16:
      if (outDim and 7'i32) == 0'i32 and (oBase + 64'i32) <= outDim:
        const EpStride = 68
        let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
        let et = tid shr 3'i32
        let ec = (tid and 7'i32) * 8'i32
        let yArr16 = cast[ptr UncheckedArray[uint16]](y)
        let oLocal = warpId * 16'i32 + lane16
        for i in 0 ..< 8:
          let ltE = laneHi + cint(i * 2)
          sEp[int(ltE) * EpStride + int(oLocal)] = scale * hippoWmmaGetF32(acc0, i)
        hippoSyncthreads()
        let gt = tBase + et
        if gt < seqLen:
          let idx = int64(gt) * int64(outDim) + int64(oBase + ec)
          let lo = hippoLoadU64Aligned(cast[ptr uint8](addr yArr16[idx]))
          let hi = hippoLoadU64Aligned(cast[ptr uint8](addr yArr16[idx + 4'i64]))
          let sOff = int(et) * EpStride + int(ec)
          let v0 = hippoHalfToFloat(uint16(lo and 0xFFFF'u64)) + sEp[sOff + 0]
          let v1 = hippoHalfToFloat(uint16((lo shr 16'u64) and 0xFFFF'u64)) + sEp[sOff + 1]
          let v2 = hippoHalfToFloat(uint16((lo shr 32'u64) and 0xFFFF'u64)) + sEp[sOff + 2]
          let v3 = hippoHalfToFloat(uint16(lo shr 48'u64)) + sEp[sOff + 3]
          let v4 = hippoHalfToFloat(uint16(hi and 0xFFFF'u64)) + sEp[sOff + 4]
          let v5 = hippoHalfToFloat(uint16((hi shr 16'u64) and 0xFFFF'u64)) + sEp[sOff + 5]
          let v6 = hippoHalfToFloat(uint16((hi shr 32'u64) and 0xFFFF'u64)) + sEp[sOff + 6]
          let v7 = hippoHalfToFloat(uint16(hi shr 48'u64)) + sEp[sOff + 7]
          cast[ptr uint64](addr yArr16[idx])[] = wmmaPackHalf4Dev(v0, v1, v2, v3)
          cast[ptr uint64](addr yArr16[idx + 4'i64])[] = wmmaPackHalf4Dev(v4, v5, v6, v7)
        return
    else:
      if alignedO and (oBase + 64'i32) <= outDim:
        const EpStride = 68
        let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
        let et = tid shr 3'i32
        let ec = (tid and 7'i32) * 8'i32
        let yArr = cast[ptr UncheckedArray[cfloat]](y)
        let oLocal = warpId * 16'i32 + lane16
        for i in 0 ..< 8:
          let ltE = laneHi + cint(i * 2)
          sEp[int(ltE) * EpStride + int(oLocal)] = scale * hippoWmmaGetF32(acc0, i)
        hippoSyncthreads()
        let gt = tBase + et
        if gt < seqLen:
          let idx = int64(gt) * int64(outDim) + int64(oBase + ec)
          let sOff = int(et) * EpStride + int(ec)
          var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
          hippoLoadF32x4Aligned(addr yArr[idx], v0, v1, v2, v3)
          hippoLoadF32x4Aligned(addr yArr[idx + 4'i64], v4, v5, v6, v7)
          when declared(wmmaStoreF32x4Dev):
            wmmaStoreF32x4Dev(addr yArr[idx],
                              v0 + sEp[sOff + 0], v1 + sEp[sOff + 1],
                              v2 + sEp[sOff + 2], v3 + sEp[sOff + 3])
            wmmaStoreF32x4Dev(addr yArr[idx + 4'i64],
                              v4 + sEp[sOff + 4], v5 + sEp[sOff + 5],
                              v6 + sEp[sOff + 6], v7 + sEp[sOff + 7])
          else:
            yArr[idx + 0'i64] = v0 + sEp[sOff + 0]
            yArr[idx + 1'i64] = v1 + sEp[sOff + 1]
            yArr[idx + 2'i64] = v2 + sEp[sOff + 2]
            yArr[idx + 3'i64] = v3 + sEp[sOff + 3]
            yArr[idx + 4'i64] = v4 + sEp[sOff + 4]
            yArr[idx + 5'i64] = v5 + sEp[sOff + 5]
            yArr[idx + 6'i64] = v6 + sEp[sOff + 6]
            yArr[idx + 7'i64] = v7 + sEp[sOff + 7]
        return
    let oOut = oBase + warpId * 16'i32 + lane16
    if oOut < outDim:
      for i in 0 ..< 8:
        let gt = tBase + laneHi + cint(i * 2)
        if gt < seqLen:
          let idx = int64(gt) * int64(outDim) + int64(oOut)
          when yF16:
            let yArr16 = cast[ptr UncheckedArray[uint16]](y)
            yArr16[idx] = hippoFloatToHalf(hippoFmaf(scale, hippoWmmaGetF32(acc0, i), hippoHalfToFloat(yArr16[idx])))
          else:
            let yArr = cast[ptr UncheckedArray[cfloat]](y)
            yArr[idx] = hippoFmaf(scale, hippoWmmaGetF32(acc0, i), yArr[idx])

  template defineLoraDualBAddWmma64x16Kernel(procName: untyped, yF16: static bool) =
    proc procName(y0, y1, tmp0, tmp1, bT0, bT1: pointer,
                  outDim0, outDim1, rank0, rank1, blk0, seqLen: cint,
                  scale0, scale1: cfloat) {.hippoGlobal.} =
      ## Opt #174: 1-launch flat-grid Dual WMMA 64x16 Stage-B LoRA add with coalesced 128-bit epilogue.
      var sB {.hippoShared16.}: array[64 * LoraWmmaBStride, uint16]
      var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
      let bx = cint(blockIdx.x)
      let tBase = cint(blockIdx.y) * 16'i32
      let is1 = bx >= blk0
      let localBlk = if is1: bx - blk0 else: bx
      let rank = if is1: rank1 else: rank0
      if rank <= 0'i32: return
      let outDim = if is1: outDim1 else: outDim0
      let scale = if is1: scale1 else: scale0
      let tmp = if is1: tmp1 else: tmp0
      let bMatT = if is1: bT1 else: bT0
      let y = if is1: y1 else: y0
      let oBase = localBlk * 64'i32
      loraMultiBAddWmma64x16Body(sB, sT, y, tmp, bMatT, outDim, rank, seqLen, oBase, tBase, scale, yF16)

  defineLoraDualBAddWmma64x16Kernel(loraProjectDualBAddWmma64x16F32Kernel, false)
  defineLoraDualBAddWmma64x16Kernel(loraProjectDualBAddWmma64x16F16Kernel, true)

  template defineLoraDualBAddWmma16x16Kernel(procName: untyped, yF16: static bool) =
    proc procName(y0, y1, tmp0, tmp1, bT0, bT1: pointer,
                  outDim0, outDim1, rank0, rank1, blk0, seqLen: cint,
                  scale0, scale1: cfloat) {.hippoGlobal.} =
      ## Opt #179: 1-warp (32T) flat-grid Dual 16x16 WMMA Stage-B LoRA add for 4x higher SM utilization on CUDA (seqLen 9..32).
      var sB {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
      var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
      let bx = cint(blockIdx.x)
      let tBase = cint(blockIdx.y) * 16'i32
      let is1 = bx >= blk0
      let localBlk = if is1: bx - blk0 else: bx
      let rank = if is1: rank1 else: rank0
      if rank <= 0'i32: return
      let outDim = if is1: outDim1 else: outDim0
      let scale = if is1: scale1 else: scale0
      let tmp = if is1: tmp1 else: tmp0
      let bMatT = if is1: bT1 else: bT0
      let y = if is1: y1 else: y0
      let oBase = localBlk * 16'i32
      var acc0 = hippoWmmaZeroF32()
      loraWmma16x16KLoop(sB, sT, bMatT, tmp, outDim, rank, seqLen, oBase, tBase, acc0)
      let tid = cint(threadIdx.x)
      let lane16 = tid and 15'i32
      let laneHi = tid shr 4'i32
      when not yF16:
        let yArr = cast[ptr UncheckedArray[cfloat]](y)
        if (outDim and 3'i32) == 0'i32 and (oBase + 16'i32) <= outDim:
          const EpStride = 20
          let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
          for i in 0 ..< 8:
            let ltE = laneHi + cint(i * 2)
            sEp[int(ltE) * EpStride + int(lane16)] = scale * hippoWmmaGetF32(acc0, i)
          hippoSyncthreads()
          let et = tid shr 2'i32
          let ec = (tid and 3'i32) * 4'i32
          for pass in 0 ..< 2:
            let lt = et + cint(pass * 8)
            let gt = tBase + lt
            if gt < seqLen:
              let idx = int64(gt) * int64(outDim) + int64(oBase + ec)
              let sOff = int(lt) * EpStride + int(ec)
              var v0, v1, v2, v3: cfloat
              hippoLoadF32x4Aligned(addr yArr[idx], v0, v1, v2, v3)
              when declared(wmmaStoreF32x4Dev):
                wmmaStoreF32x4Dev(addr yArr[idx],
                                  v0 + sEp[sOff + 0], v1 + sEp[sOff + 1],
                                  v2 + sEp[sOff + 2], v3 + sEp[sOff + 3])
              else:
                yArr[idx + 0'i64] = v0 + sEp[sOff + 0]
                yArr[idx + 1'i64] = v1 + sEp[sOff + 1]
                yArr[idx + 2'i64] = v2 + sEp[sOff + 2]
                yArr[idx + 3'i64] = v3 + sEp[sOff + 3]
          return
      let oOut = oBase + lane16
      if oOut < outDim:
        for i in 0 ..< 8:
          let gt = tBase + laneHi + cint(i * 2)
          if gt < seqLen:
            let idx = int64(gt) * int64(outDim) + int64(oOut)
            when yF16:
              let yArr16 = cast[ptr UncheckedArray[uint16]](y)
              yArr16[idx] = hippoFloatToHalf(hippoFmaf(scale, hippoWmmaGetF32(acc0, i), hippoHalfToFloat(yArr16[idx])))
            else:
              let yArr = cast[ptr UncheckedArray[cfloat]](y)
              yArr[idx] = hippoFmaf(scale, hippoWmmaGetF32(acc0, i), yArr[idx])

  defineLoraDualBAddWmma16x16Kernel(loraProjectDualBAddWmma16x16F32Kernel, false)
  defineLoraDualBAddWmma16x16Kernel(loraProjectDualBAddWmma16x16F16Kernel, true)

  proc loraProjectTripleBAddWmma64x16F32Kernel(y0, y1, y2, tmp0, tmp1, tmp2, bT0, bT1, bT2: pointer,
                                               outDim0, outDim1, outDim2, rank0, rank1, rank2,
                                               blk0, blk01, seqLen: cint,
                                               scale0, scale1, scale2: cfloat) {.hippoGlobal.} =
    ## Opt #174: 1-launch flat-grid Triple WMMA 64x16 Stage-B LoRA add with coalesced 128-bit epilogue.
    var sB {.hippoShared16.}: array[64 * LoraWmmaBStride, uint16]
    var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    let bx = cint(blockIdx.x)
    let tBase = cint(blockIdx.y) * 16'i32
    var localBlk, outDim, rank: cint
    var scale: cfloat
    var tmp, bMatT, y: pointer
    if bx < blk0:
      localBlk = bx; outDim = outDim0; rank = rank0; scale = scale0; tmp = tmp0; bMatT = bT0; y = y0
    elif bx < blk01:
      localBlk = bx - blk0; outDim = outDim1; rank = rank1; scale = scale1; tmp = tmp1; bMatT = bT1; y = y1
    else:
      localBlk = bx - blk01; outDim = outDim2; rank = rank2; scale = scale2; tmp = tmp2; bMatT = bT2; y = y2
    if rank <= 0'i32: return
    let oBase = localBlk * 64'i32
    loraMultiBAddWmma64x16Body(sB, sT, y, tmp, bMatT, outDim, rank, seqLen, oBase, tBase, scale, false)

  proc loraProjectTripleBAddWmma16x16F32Kernel(y0, y1, y2, tmp0, tmp1, tmp2, bT0, bT1, bT2: pointer,
                                               outDim0, outDim1, outDim2, rank0, rank1, rank2,
                                               blk0, blk01, seqLen: cint,
                                               scale0, scale1, scale2: cfloat) {.hippoGlobal.} =
    ## Opt #177: 1-warp (32T) flat-grid Triple 16x16 WMMA Stage-B LoRA add for 4x higher SM occupancy on CUDA (seqLen 9..32).
    var sB {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    let bx = cint(blockIdx.x)
    let tBase = cint(blockIdx.y) * 16'i32
    var localBlk, outDim, rank: cint
    var scale: cfloat
    var tmp, bMatT, y: pointer
    if bx < blk0:
      localBlk = bx; outDim = outDim0; rank = rank0; scale = scale0; tmp = tmp0; bMatT = bT0; y = y0
    elif bx < blk01:
      localBlk = bx - blk0; outDim = outDim1; rank = rank1; scale = scale1; tmp = tmp1; bMatT = bT1; y = y1
    else:
      localBlk = bx - blk01; outDim = outDim2; rank = rank2; scale = scale2; tmp = tmp2; bMatT = bT2; y = y2
    if rank <= 0'i32: return
    let oBase = localBlk * 16'i32
    var acc0 = hippoWmmaZeroF32()
    loraWmma16x16KLoop(sB, sT, bMatT, tmp, outDim, rank, seqLen, oBase, tBase, acc0)
    let tid = cint(threadIdx.x)
    let lane16 = tid and 15'i32
    let laneHi = tid shr 4'i32
    let yArr = cast[ptr UncheckedArray[cfloat]](y)
    if (outDim and 3'i32) == 0'i32 and (oBase + 16'i32) <= outDim:
      const EpStride = 20
      let sEp = cast[ptr UncheckedArray[cfloat]](addr sB[0])
      for i in 0 ..< 8:
        let ltE = laneHi + cint(i * 2)
        sEp[int(ltE) * EpStride + int(lane16)] = scale * hippoWmmaGetF32(acc0, i)
      hippoSyncthreads()
      let et = tid shr 2'i32
      let ec = (tid and 3'i32) * 4'i32
      for pass in 0 ..< 2:
        let lt = et + cint(pass * 8)
        let gt = tBase + lt
        if gt < seqLen:
          let idx = int64(gt) * int64(outDim) + int64(oBase + ec)
          let sOff = int(lt) * EpStride + int(ec)
          var v0, v1, v2, v3: cfloat
          hippoLoadF32x4Aligned(addr yArr[idx], v0, v1, v2, v3)
          when declared(wmmaStoreF32x4Dev):
            wmmaStoreF32x4Dev(addr yArr[idx],
                              v0 + sEp[sOff + 0], v1 + sEp[sOff + 1],
                              v2 + sEp[sOff + 2], v3 + sEp[sOff + 3])
          else:
            yArr[idx + 0'i64] = v0 + sEp[sOff + 0]
            yArr[idx + 1'i64] = v1 + sEp[sOff + 1]
            yArr[idx + 2'i64] = v2 + sEp[sOff + 2]
            yArr[idx + 3'i64] = v3 + sEp[sOff + 3]
      return
    let oOut = oBase + lane16
    if oOut < outDim:
      for i in 0 ..< 8:
        let gt = tBase + laneHi + cint(i * 2)
        if gt < seqLen:
          let idx = int64(gt) * int64(outDim) + int64(oOut)
          yArr[idx] = hippoFmaf(scale, hippoWmmaGetF32(acc0, i), yArr[idx])

  proc loraProjectQuadBAddWmma64x16F32Kernel(y0, y1, y2, y3, tmp0, tmp1, tmp2, tmp3,
                                             bT0, bT1, bT2, bT3,
                                             baRawPacked, dtBias, ssmA: pointer,
                                             outDim0, outDim1, outDim2, outDim3,
                                             rank0, rank1, rank2, rank3,
                                             blk0, blk01, blk012, seqLen: cint,
                                             scale0, scale1, scale2, scale3: cfloat) {.hippoGlobal.} =
    ## Opt #174/#175: 1-launch flat-grid Quad WMMA 64x16 Stage-B LoRA add (wqkv+ssmGate+alpha+beta) with optional fused packed-BA split + DeltaNetGate.
    var sB {.hippoShared16.}: array[64 * LoraWmmaBStride, uint16]
    var sT {.hippoShared16.}: array[16 * LoraWmmaBStride, uint16]
    let bx = cint(blockIdx.x)
    let tBase = cint(blockIdx.y) * 16'i32
    var localBlk, outDim, rank, baMode: cint
    var scale: cfloat
    var tmp, bMatT, y: pointer
    baMode = 0'i32
    if bx < blk0:
      localBlk = bx; outDim = outDim0; rank = rank0; scale = scale0; tmp = tmp0; bMatT = bT0; y = y0
    elif bx < blk01:
      localBlk = bx - blk0; outDim = outDim1; rank = rank1; scale = scale1; tmp = tmp1; bMatT = bT1; y = y1
    elif bx < blk012:
      localBlk = bx - blk01; outDim = outDim2; rank = rank2; scale = scale2; tmp = tmp2; bMatT = bT2; y = y2
      if dtBias != nil and ssmA != nil:
        baMode = 1'i32
    else:
      localBlk = bx - blk012; outDim = outDim3; rank = rank3; scale = scale3; tmp = tmp3; bMatT = bT3; y = y3
      if dtBias != nil and ssmA != nil:
        baMode = 2'i32
    if rank <= 0'i32: return
    let oBase = localBlk * 64'i32
    if baMode == 0'i32:
      loraMultiBAddWmma64x16Body(sB, sT, y, tmp, bMatT, outDim, rank, seqLen, oBase, tBase, scale, false)
      return
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let lkBase = tid shr 4'i32
    let loBase = (tid and 15'i32) * 4'i32
    let lt = tid shr 3'i32
    let lkt = (tid and 7'i32) * 4'i32
    let alignedO = (outDim and 3'i32) == 0'i32
    let bT = cast[ptr UncheckedArray[uint16]](bMatT)
    let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
    var acc0 = hippoWmmaZeroF32()
    var kCol = 0'i32
    while kCol < rank:
      let go0 = oBase + loBase
      let fullO4 = alignedO and (go0 + 3'i32 < outDim)
      for pass in 0 ..< 4:
        let lk = lkBase + cint(pass * 8)
        let gk = kCol + lk
        if gk < rank:
          let bOff = int64(gk) * int64(outDim) + int64(go0)
          if fullO4:
            let w64 = hippoLoadU64Aligned(cast[ptr uint8](addr bT[bOff]))
            sB[int(loBase) * LoraWmmaBStride + int(lk)] = uint16(w64 and 0xFFFF'u64)
            sB[int(loBase + 1'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 16'u64) and 0xFFFF'u64)
            sB[int(loBase + 2'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 32'u64) and 0xFFFF'u64)
            sB[int(loBase + 3'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 48'u64))
          else:
            for j in 0'i32 ..< 4'i32:
              sB[int(loBase + j) * LoraWmmaBStride + int(lk)] =
                if go0 + j < outDim: bT[bOff + int64(j)] else: 0'u16
        else:
          for j in 0'i32 ..< 4'i32:
            sB[int(loBase + j) * LoraWmmaBStride + int(lk)] = 0'u16
      let gt = tBase + lt
      let tDst = int(lt) * LoraWmmaBStride + int(lkt)
      if gt < seqLen:
        let tOff = int64(gt) * int64(rank) + int64(kCol + lkt)
        for j in 0'i32 ..< 4'i32:
          sT[tDst + int(j)] =
            if kCol + lkt + j < rank: hippoFloatToHalf(tmpArr[tOff + int64(j)]) else: 0'u16
      else:
        cast[ptr uint64](addr sT[tDst])[] = 0'u64
      hippoSyncthreads()
      let bTile = int(warpId * 16'i32) * LoraWmmaBStride
      template stepBa(ko: static int) =
        var fa {.noinit.}: HippoWmmaTileFrag
        var fb0 {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fa, addr sB[bTile + ko], LoraWmmaBStride, lane16)
        wmmaLoadTile16(fb0, addr sT[ko], LoraWmmaBStride, lane16)
        acc0 = wmmaMmaNative(fb0, fa, acc0)
      stepBa(0)
      if kCol + 16'i32 < rank:
        stepBa(16)
      hippoSyncthreads()
      kCol = kCol + 32'i32
    wmmaFinalizeAcc(acc0)
    let oOut = oBase + warpId * 16'i32 + lane16
    if oOut < outDim:
      let yArr = cast[ptr UncheckedArray[cfloat]](y)
      let pkArr = cast[ptr UncheckedArray[cfloat]](baRawPacked)
      let dtVal = if baMode == 1'i32: cast[ptr UncheckedArray[cfloat]](dtBias)[oOut] else: 0.0'f32
      let aVal = if baMode == 1'i32: cast[ptr UncheckedArray[cfloat]](ssmA)[oOut] else: 0.0'f32
      for i in 0 ..< 8:
        let gt = tBase + laneHi + cint(i * 2)
        if gt < seqLen:
          let idx = int64(gt) * int64(outDim) + int64(oOut)
          let baseV = if baRawPacked != nil:
            pkArr[int64(gt) * int64(2'i32 * outDim) + int64(if baMode == 1'i32: outDim + oOut else: oOut)]
          else:
            yArr[idx]
          let rawV = hippoFmaf(scale, hippoWmmaGetF32(acc0, i), baseV)
          if baMode == 1'i32:
            let xv = rawV + dtVal
            let sp = if xv > 20.0'f32: xv else: hippoLog(1.0'f32 + hippoExpf(xv))
            yArr[idx] = aVal * sp
          else:
            yArr[idx] = 1.0'f32 / (1.0'f32 + hippoExpf(-rawV))

when HippoWarpSize >= 32 and declared(hippoLoadU64):
  const
    LoraTileBMaxRank = 64
    LoraTileBThreads = 64

  template loraATileDotBody(sRed, tmpOut, xPtr, aRowBasePtr, inD, outRank, kOut, tBase, nTok,
                            xIsFp16, xRowStride, xRowOff: untyped, tileT: static int,
                            nThreads: static int = 256) =
    const nWarps = nThreads div 32
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let aRowU8 = cast[ptr UncheckedArray[uint8]](aRowBasePtr)
    var acc {.noinit.}: array[tileT, cfloat]
    for t in 0 ..< tileT:
      acc[t] = 0.0'f32
    let n8 = inD shr 3'i32
    var i = tid
    while i < n8:
      let off = i shl 3'i32
      var w0, w1: uint64
      when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaLoadU64PairDev):
        wmmaLoadU64PairDev(addr aRowU8[off * 2'i32], addr w0, addr w1)
      else:
        w0 = hippoLoadU64Aligned(addr aRowU8[off * 2'i32])
        w1 = hippoLoadU64Aligned(addr aRowU8[off * 2'i32 + 8'i32])
      if xIsFp16 != 0'i32:
        when HippoRuntime != "CUDA" and declared(wmmaFdot2Dev):
          let a01 = uint32(w0 and 0xFFFFFFFF'u64)
          let a23 = uint32(w0 shr 32'u64)
          let a45 = uint32(w1 and 0xFFFFFFFF'u64)
          let a67 = uint32(w1 shr 32'u64)
          for t in 0 ..< tileT:
            if cint(t) < nTok:
              let xRowIdx = int64(tBase + cint(t)) * int64(xRowStride) + int64(xRowOff)
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](xPtr) + uint(xRowIdx * int64(inD) * 2'i64))
              var xw0, xw1: uint64
              when declared(wmmaLoadU64PairDev):
                wmmaLoadU64PairDev(addr xRowU8[off * 2'i32], addr xw0, addr xw1)
              else:
                xw0 = hippoLoadU64Aligned(addr xRowU8[off * 2'i32])
                xw1 = hippoLoadU64Aligned(addr xRowU8[off * 2'i32 + 8'i32])
              var v = acc[t]
              v = wmmaFdot2Dev(a01, uint32(xw0 and 0xFFFFFFFF'u64), v)
              v = wmmaFdot2Dev(a23, uint32(xw0 shr 32'u64), v)
              v = wmmaFdot2Dev(a45, uint32(xw1 and 0xFFFFFFFF'u64), v)
              v = wmmaFdot2Dev(a67, uint32(xw1 shr 32'u64), v)
              acc[t] = v
        else:
          let a0 = hippoHalfToFloat(uint16(w0 and 0xFFFF'u64))
          let a1 = hippoHalfToFloat(uint16((w0 shr 16'u64) and 0xFFFF'u64))
          let a2 = hippoHalfToFloat(uint16((w0 shr 32'u64) and 0xFFFF'u64))
          let a3 = hippoHalfToFloat(uint16(w0 shr 48'u64))
          let a4 = hippoHalfToFloat(uint16(w1 and 0xFFFF'u64))
          let a5 = hippoHalfToFloat(uint16((w1 shr 16'u64) and 0xFFFF'u64))
          let a6 = hippoHalfToFloat(uint16((w1 shr 32'u64) and 0xFFFF'u64))
          let a7 = hippoHalfToFloat(uint16(w1 shr 48'u64))
          for t in 0 ..< tileT:
            if cint(t) < nTok:
              let xRowIdx = int64(tBase + cint(t)) * int64(xRowStride) + int64(xRowOff)
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](xPtr) + uint(xRowIdx * int64(inD) * 2'i64))
              var xw0, xw1: uint64
              when HippoRuntime == "CUDA" and declared(wmmaLoadU64PairDev):
                wmmaLoadU64PairDev(addr xRowU8[off * 2'i32], addr xw0, addr xw1)
              else:
                xw0 = hippoLoadU64Aligned(addr xRowU8[off * 2'i32])
                xw1 = hippoLoadU64Aligned(addr xRowU8[off * 2'i32 + 8'i32])
              var v = acc[t]
              when HippoRuntime == "CUDA" and declared(wmmaHalf4DotF32Dev):
                v = wmmaHalf4DotF32Dev(xw0, a0, a1, a2, a3, v)
                v = wmmaHalf4DotF32Dev(xw1, a4, a5, a6, a7, v)
              else:
                v = hippoFmaf(hippoHalfToFloat(uint16(xw0 and 0xFFFF'u64)), a0, v)
                v = hippoFmaf(hippoHalfToFloat(uint16((xw0 shr 16'u64) and 0xFFFF'u64)), a1, v)
                v = hippoFmaf(hippoHalfToFloat(uint16((xw0 shr 32'u64) and 0xFFFF'u64)), a2, v)
                v = hippoFmaf(hippoHalfToFloat(uint16(xw0 shr 48'u64)), a3, v)
                v = hippoFmaf(hippoHalfToFloat(uint16(xw1 and 0xFFFF'u64)), a4, v)
                v = hippoFmaf(hippoHalfToFloat(uint16((xw1 shr 16'u64) and 0xFFFF'u64)), a5, v)
                v = hippoFmaf(hippoHalfToFloat(uint16((xw1 shr 32'u64) and 0xFFFF'u64)), a6, v)
                v = hippoFmaf(hippoHalfToFloat(uint16(xw1 shr 48'u64)), a7, v)
              acc[t] = v
      else:
        let a0 = hippoHalfToFloat(uint16(w0 and 0xFFFF'u64))
        let a1 = hippoHalfToFloat(uint16((w0 shr 16'u64) and 0xFFFF'u64))
        let a2 = hippoHalfToFloat(uint16((w0 shr 32'u64) and 0xFFFF'u64))
        let a3 = hippoHalfToFloat(uint16(w0 shr 48'u64))
        let a4 = hippoHalfToFloat(uint16(w1 and 0xFFFF'u64))
        let a5 = hippoHalfToFloat(uint16((w1 shr 16'u64) and 0xFFFF'u64))
        let a6 = hippoHalfToFloat(uint16((w1 shr 32'u64) and 0xFFFF'u64))
        let a7 = hippoHalfToFloat(uint16(w1 shr 48'u64))
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            let xRowIdx = int64(tBase + cint(t)) * int64(xRowStride) + int64(xRowOff)
            let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](xPtr) + uint(xRowIdx * int64(inD) * 4'i64))
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
            hippoLoadF32x4Aligned(addr xRow[off + 4'i32], x4, x5, x6, x7)
            var v = acc[t]
            v = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, v))))
            v = hippoFmaf(x4, a4, hippoFmaf(x5, a5, hippoFmaf(x6, a6, hippoFmaf(x7, a7, v))))
            acc[t] = v
      i = i + cint(nThreads)
    for t in 0 ..< tileT:
      if cint(t) < nTok:
        let s = warpReduceSum(acc[t])
        if lane == 0'i32:
          sRed[int(warpId) * tileT + t] = s
    hippoSyncthreads()
    if warpId == 0'i32 and lane < nTok:
      var tot = 0.0'f32
      for w in 0 ..< nWarps:
        tot = tot + sRed[w * tileT + int(lane)]
      cast[ptr UncheckedArray[cfloat]](tmpOut)[int64(tBase + lane) * int64(outRank) + int64(kOut)] = tot

  template defineLoraATileKernels(tileT, nThreads: static int, sName, dName, tName, qName, slName: untyped) =
    const nWarps = nThreads div 32
    proc sName(tmp, x, aMat: pointer, inDim, rank, seqLen, xIsFp16: cint) {.hippoGlobal.} =
      ## Opt #149/#174: 1x-weight-read token-tiled Stage-A LoRA (1 block per rank row x tileT tokens).
      var sRed {.hippoShared.}: array[nWarps * tileT, cfloat]
      let k = cint(blockIdx.x)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if k >= rank or tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let aRowPtr = cast[pointer](cast[uint](aMat) + uint(int64(k) * int64(inDim) * 2'i64))
      loraATileDotBody(sRed, tmp, x, aRowPtr, inDim, rank, k, tBase, nTok, xIsFp16, 1'i32, 0'i32, tileT, nThreads)

    proc dName(tmp0, tmp1, x, a0, a1: pointer, inDim, rank0, rank1, seqLen, xIsFp16: cint) {.hippoGlobal.} =
      ## Opt #149/#174: 1x-weight-read token-tiled dual Stage-A LoRA sharing input x.
      var sRed {.hippoShared.}: array[nWarps * tileT, cfloat]
      let k = cint(blockIdx.x)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if k >= rank0 + rank1 or tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let is1 = k >= rank0
      let kLoc = if is1: k - rank0 else: k
      let rOut = if is1: rank1 else: rank0
      let aBase = if is1: a1 else: a0
      let tmpOut = if is1: tmp1 else: tmp0
      let aRowPtr = cast[pointer](cast[uint](aBase) + uint(int64(kLoc) * int64(inDim) * 2'i64))
      loraATileDotBody(sRed, tmpOut, x, aRowPtr, inDim, rOut, kLoc, tBase, nTok, xIsFp16, 1'i32, 0'i32, tileT, nThreads)

    proc tName(tmp0, tmp1, tmp2, x, a0, a1, a2: pointer,
               inDim, rank0, rank1, rank2, seqLen, xIsFp16: cint) {.hippoGlobal.} =
      ## Opt #149/#174: 1x-weight-read token-tiled triple Stage-A LoRA sharing input x.
      var sRed {.hippoShared.}: array[nWarps * tileT, cfloat]
      let k = cint(blockIdx.x)
      let tBase = cint(blockIdx.y) * cint(tileT)
      let r01 = rank0 + rank1
      if k >= r01 + rank2 or tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      var aBase, tmpOut: pointer
      var kLoc, rOut: cint
      if k < rank0:
        aBase = a0; tmpOut = tmp0; kLoc = k; rOut = rank0
      elif k < r01:
        aBase = a1; tmpOut = tmp1; kLoc = k - rank0; rOut = rank1
      else:
        aBase = a2; tmpOut = tmp2; kLoc = k - r01; rOut = rank2
      let aRowPtr = cast[pointer](cast[uint](aBase) + uint(int64(kLoc) * int64(inDim) * 2'i64))
      loraATileDotBody(sRed, tmpOut, x, aRowPtr, inDim, rOut, kLoc, tBase, nTok, xIsFp16, 1'i32, 0'i32, tileT, nThreads)

    proc qName(tmp0, tmp1, tmp2, tmp3, x, a0, a1, a2, a3: pointer,
               inDim, rank0, rank1, rank2, rank3, seqLen, xIsFp16: cint) {.hippoGlobal.} =
      ## Opt #167/#174: 1x-weight-read token-tiled quad Stage-A LoRA for DeltaNet (wqkv+ssmGate+alpha+beta).
      var sRed {.hippoShared.}: array[nWarps * tileT, cfloat]
      let k = cint(blockIdx.x)
      let tBase = cint(blockIdx.y) * cint(tileT)
      let r01 = rank0 + rank1
      let r012 = r01 + rank2
      let totalR = r012 + rank3
      if k >= totalR or tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      var aBase, tmpOut: pointer
      var kLoc, rOut: cint
      if k < rank0:
        aBase = a0; tmpOut = tmp0; kLoc = k; rOut = rank0
      elif k < r01:
        aBase = a1; tmpOut = tmp1; kLoc = k - rank0; rOut = rank1
      elif k < r012:
        aBase = a2; tmpOut = tmp2; kLoc = k - r01; rOut = rank2
      else:
        aBase = a3; tmpOut = tmp3; kLoc = k - r012; rOut = rank3
      let aRowPtr = cast[pointer](cast[uint](aBase) + uint(int64(kLoc) * int64(inDim) * 2'i64))
      loraATileDotBody(sRed, tmpOut, x, aRowPtr, inDim, rOut, kLoc, tBase, nTok, xIsFp16, 1'i32, 0'i32, tileT, nThreads)

    proc slName(tmp, inter, aMat: pointer,
                inDim, rank, slotIdx, slotStride, seqLen, interIsFp16: cint) {.hippoGlobal.} =
      ## Opt #149/#174: 1x-weight-read token-tiled Stage-A LoRA reading strided expert slot inter.
      var sRed {.hippoShared.}: array[nWarps * tileT, cfloat]
      let k = cint(blockIdx.x)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if k >= rank or tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let aRowPtr = cast[pointer](cast[uint](aMat) + uint(int64(k) * int64(inDim) * 2'i64))
      loraATileDotBody(sRed, tmp, inter, aRowPtr, inDim, rank, k, tBase, nTok, interIsFp16, slotStride, slotIdx, tileT, nThreads)

  defineLoraATileKernels(4, 128, loraProjectATile4F16Kernel, loraProjectDualATile4F16Kernel,
                         loraProjectTripleATile4F16Kernel, loraProjectQuadATile4F16Kernel,
                         loraProjectASlotTile4F16Kernel)
  defineLoraATileKernels(8, 256, loraProjectATile8F16Kernel, loraProjectDualATile8F16Kernel,
                         loraProjectTripleATile8F16Kernel, loraProjectQuadATile8F16Kernel,
                         loraProjectASlotTile8F16Kernel)
  defineLoraATileKernels(16, 256, loraProjectATile16F16Kernel, loraProjectDualATile16F16Kernel,
                         loraProjectTripleATile16F16Kernel, loraProjectQuadATile16F16Kernel,
                         loraProjectASlotTile16F16Kernel)

  template loraBTileDotBody(sTmp, tmpBase, bMatT, outD, r, tBase, nTok, o, acc: untyped,
                            tileT: static int, bThreads: static int = LoraTileBThreads) =
    let tid = int(threadIdx.x)
    let totalLoad = int(nTok) * r
    let tmpArr = cast[ptr UncheckedArray[cfloat]](tmpBase)
    var idx = tid
    while idx < totalLoad:
      let lt = idx div r
      let lk = idx - lt * r
      sTmp[lt * r + lk] = tmpArr[int64(tBase + cint(lt)) * int64(r) + int64(lk)]
      idx = idx + bThreads
    hippoSyncthreads()
    if o < outD:
      let bT = cast[ptr UncheckedArray[uint16]](bMatT)
      for t in 0 ..< tileT:
        acc[t] = 0.0'f32
      var k = 0
      while k + 3 < r:
        let b0 = hippoHalfToFloat(bT[k * outD + o])
        let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
        let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
        let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            let tb = t * r + k
            acc[t] = hippoFmaf(sTmp[tb], b0, hippoFmaf(sTmp[tb + 1], b1,
                     hippoFmaf(sTmp[tb + 2], b2, hippoFmaf(sTmp[tb + 3], b3, acc[t]))))
        k = k + 4
      while k < r:
        let bk = hippoHalfToFloat(bT[k * outD + o])
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            acc[t] = hippoFmaf(sTmp[t * r + k], bk, acc[t])
        k = k + 1

  template defineLoraBTileKernels(tileT, bThreads: static int, sName, dName, tName, qName, wName, wtName: untyped) =
    proc sName(y, tmp, bMatT: pointer,
               outDim, rank, seqLen, yIsFp16: cint,
               scale: cfloat) {.hippoGlobal.} =
      ## Opt #149/#172/#184: Token-tiled Stage-B LoRA add (up to tileT tokens/block, bThreads/block, rank <= 64).
      var sTmp {.hippoShared.}: array[tileT * LoraTileBMaxRank, cfloat]
      let o = int(blockIdx.x) * bThreads + int(threadIdx.x)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let r = int(rank)
      let outD = int(outDim)
      var acc {.noinit.}: array[tileT, cfloat]
      loraBTileDotBody(sTmp, tmp, bMatT, outD, r, tBase, nTok, o, acc, tileT, bThreads)
      if o >= outD:
        return
      if yIsFp16 != 0'i32:
        let yArr16 = cast[ptr UncheckedArray[uint16]](y)
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            let yi = int64(tBase + cint(t)) * int64(outD) + int64(o)
            yArr16[yi] = hippoFloatToHalf(hippoFmaf(scale, acc[t], hippoHalfToFloat(yArr16[yi])))
      else:
        let yArr = cast[ptr UncheckedArray[cfloat]](y)
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            let yi = int64(tBase + cint(t)) * int64(outD) + int64(o)
            yArr[yi] = hippoFmaf(scale, acc[t], yArr[yi])

    proc dName(y0, y1, tmp0, tmp1, bT0, bT1: pointer,
               outDim0, outDim1, rank0, rank1, blk0, seqLen, yIsFp16: cint,
               scale0, scale1: cfloat) {.hippoGlobal.} =
      ## Opt #149/#167/#172/#184: Flat-grid token-tiled dual Stage-B LoRA add (bThreads/block, rank <= 64).
      var sTmp {.hippoShared.}: array[tileT * LoraTileBMaxRank, cfloat]
      let bx = int(blockIdx.x)
      let is1 = bx >= int(blk0)
      let localBlk = if is1: bx - int(blk0) else: bx
      let r = if is1: int(rank1) else: int(rank0)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if r <= 0 or tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let o = localBlk * bThreads + int(threadIdx.x)
      let outD = if is1: int(outDim1) else: int(outDim0)
      let sc = if is1: scale1 else: scale0
      let tmpBase = if is1: tmp1 else: tmp0
      let bMatT = if is1: bT1 else: bT0
      let yBase = if is1: y1 else: y0
      var acc {.noinit.}: array[tileT, cfloat]
      loraBTileDotBody(sTmp, tmpBase, bMatT, outD, r, tBase, nTok, o, acc, tileT, bThreads)
      if o >= outD:
        return
      if yIsFp16 != 0'i32:
        let yArr16 = cast[ptr UncheckedArray[uint16]](yBase)
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            let yi = int64(tBase + cint(t)) * int64(outD) + int64(o)
            yArr16[yi] = hippoFloatToHalf(hippoFmaf(sc, acc[t], hippoHalfToFloat(yArr16[yi])))
      else:
        let yArr = cast[ptr UncheckedArray[cfloat]](yBase)
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            let yi = int64(tBase + cint(t)) * int64(outD) + int64(o)
            yArr[yi] = hippoFmaf(sc, acc[t], yArr[yi])

    proc tName(y0, y1, y2, tmp0, tmp1, tmp2, bT0, bT1, bT2: pointer,
               outDim0, outDim1, outDim2, rank0, rank1, rank2,
               blk0, blk01, seqLen: cint,
               scale0, scale1, scale2: cfloat) {.hippoGlobal.} =
      ## Opt #149/#167/#172/#184: Flat-grid token-tiled triple Stage-B LoRA add (bThreads/block, rank <= 64).
      var sTmp {.hippoShared.}: array[tileT * LoraTileBMaxRank, cfloat]
      let bx = int(blockIdx.x)
      let b0 = int(blk0)
      let b01 = int(blk01)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if tBase >= seqLen:
        return
      var localBlk, r, outD: int
      var sc: cfloat
      var tmpBase, bMatT, yBase: pointer
      if bx < b0:
        localBlk = bx; r = int(rank0); outD = int(outDim0); sc = scale0; tmpBase = tmp0; bMatT = bT0; yBase = y0
      elif bx < b01:
        localBlk = bx - b0; r = int(rank1); outD = int(outDim1); sc = scale1; tmpBase = tmp1; bMatT = bT1; yBase = y1
      else:
        localBlk = bx - b01; r = int(rank2); outD = int(outDim2); sc = scale2; tmpBase = tmp2; bMatT = bT2; yBase = y2
      if r <= 0:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let o = localBlk * bThreads + int(threadIdx.x)
      var acc {.noinit.}: array[tileT, cfloat]
      loraBTileDotBody(sTmp, tmpBase, bMatT, outD, r, tBase, nTok, o, acc, tileT, bThreads)
      if o >= outD:
        return
      let yArr = cast[ptr UncheckedArray[cfloat]](yBase)
      for t in 0 ..< tileT:
        if cint(t) < nTok:
          let yi = int64(tBase + cint(t)) * int64(outD) + int64(o)
          yArr[yi] = hippoFmaf(sc, acc[t], yArr[yi])

    proc qName(y0, y1, y2, y3, tmp0, tmp1, tmp2, tmp3,
               bT0, bT1, bT2, bT3,
               baRawPacked, dtBias, ssmA: pointer,
               outDim0, outDim1, outDim2, outDim3,
               rank0, rank1, rank2, rank3,
               blk0, blk01, blk012, seqLen: cint,
               scale0, scale1, scale2, scale3: cfloat) {.hippoGlobal.} =
      ## Opt #167/#172/#175/#184: Flat-grid token-tiled quad Stage-B LoRA add with optional fused packed-BA split + DeltaNetGate.
      var sTmp {.hippoShared.}: array[tileT * LoraTileBMaxRank, cfloat]
      let bx = int(blockIdx.x)
      let b0 = int(blk0)
      let b01 = int(blk01)
      let b012 = int(blk012)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if tBase >= seqLen:
        return
      var localBlk, r, outD, baMode: int
      var sc: cfloat
      var tmpBase, bMatT, yBase: pointer
      baMode = 0
      if bx < b0:
        localBlk = bx; r = int(rank0); outD = int(outDim0); sc = scale0; tmpBase = tmp0; bMatT = bT0; yBase = y0
      elif bx < b01:
        localBlk = bx - b0; r = int(rank1); outD = int(outDim1); sc = scale1; tmpBase = tmp1; bMatT = bT1; yBase = y1
      elif bx < b012:
        localBlk = bx - b01; r = int(rank2); outD = int(outDim2); sc = scale2; tmpBase = tmp2; bMatT = bT2; yBase = y2
        if dtBias != nil and ssmA != nil:
          baMode = 1
      else:
        localBlk = bx - b012; r = int(rank3); outD = int(outDim3); sc = scale3; tmpBase = tmp3; bMatT = bT3; yBase = y3
        if dtBias != nil and ssmA != nil:
          baMode = 2
      if r <= 0:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let o = localBlk * bThreads + int(threadIdx.x)
      var acc {.noinit.}: array[tileT, cfloat]
      loraBTileDotBody(sTmp, tmpBase, bMatT, outD, r, tBase, nTok, o, acc, tileT, bThreads)
      if o >= outD:
        return
      let yArr = cast[ptr UncheckedArray[cfloat]](yBase)
      if baMode == 0:
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            let yi = int64(tBase + cint(t)) * int64(outD) + int64(o)
            yArr[yi] = hippoFmaf(sc, acc[t], yArr[yi])
      else:
        let pkArr = cast[ptr UncheckedArray[cfloat]](baRawPacked)
        let dtVal = if baMode == 1: cast[ptr UncheckedArray[cfloat]](dtBias)[o] else: 0.0'f32
        let aVal = if baMode == 1: cast[ptr UncheckedArray[cfloat]](ssmA)[o] else: 0.0'f32
        for t in 0 ..< tileT:
          if cint(t) < nTok:
            let gt = int64(tBase + cint(t))
            let yi = gt * int64(outD) + int64(o)
            let baseV = if baRawPacked != nil:
              pkArr[gt * int64(2 * outD) + int64(if baMode == 1: outD + o else: o)]
            else:
              yArr[yi]
            let rawV = hippoFmaf(sc, acc[t], baseV)
            if baMode == 1:
              let xv = rawV + dtVal
              let sp = if xv > 20.0'f32: xv else: hippoLog(1.0'f32 + hippoExpf(xv))
              yArr[yi] = aVal * sp
            else:
              yArr[yi] = 1.0'f32 / (1.0'f32 + hippoExpf(-rawV))

    proc wName(outGateUp, tmpG, tmpU, bTG, bTU: pointer,
               outDim, rankG, rankU, seqLen: cint,
               scaleG, scaleU: cfloat) {.hippoGlobal.} =
      ## Opt #149/#172: Token-tiled dual Stage-B write for shared-expert gate+up LoRA (rank <= 64).
      var sTmp {.hippoShared.}: array[tileT * LoraTileBMaxRank, cfloat]
      let isUp = int(blockIdx.z) != 0
      let r = if isUp: int(rankU) else: int(rankG)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let o = int(blockIdx.x) * bThreads + int(threadIdx.x)
      let outD = int(outDim)
      let dstArr = cast[ptr UncheckedArray[cfloat]](outGateUp)
      let halfOff = if isUp: outD else: 0
      if r <= 0:
        if o < outD:
          for t in 0 ..< tileT:
            if cint(t) < nTok:
              dstArr[int64(tBase + cint(t)) * int64(2 * outD) + int64(halfOff + o)] = 0.0'f32
        return
      let sc = if isUp: scaleU else: scaleG
      let tmpBase = if isUp: tmpU else: tmpG
      let bMatT = if isUp: bTU else: bTG
      var acc {.noinit.}: array[tileT, cfloat]
      loraBTileDotBody(sTmp, tmpBase, bMatT, outD, r, tBase, nTok, o, acc, tileT, bThreads)
      if o >= outD:
        return
      for t in 0 ..< tileT:
        if cint(t) < nTok:
          dstArr[int64(tBase + cint(t)) * int64(2 * outD) + int64(halfOff + o)] = sc * acc[t]

    proc wtName(y, tmp, bMatT, weights: pointer,
                outDim, rank, slotIdx, weightStride, dstSlotStride, dstSlotOff, seqLen: cint,
                scale: cfloat) {.hippoGlobal.} =
      ## Opt #149/#164/#172: Token-tiled weighted Stage-B LoRA add for shared-expert down (rank <= 64).
      var sTmp {.hippoShared.}: array[tileT * LoraTileBMaxRank, cfloat]
      let o = int(blockIdx.x) * bThreads + int(threadIdx.x)
      let tBase = cint(blockIdx.y) * cint(tileT)
      if tBase >= seqLen:
        return
      let nTok = min(cint(tileT), seqLen - tBase)
      let r = int(rank)
      let outD = int(outDim)
      var acc {.noinit.}: array[tileT, cfloat]
      loraBTileDotBody(sTmp, tmp, bMatT, outD, r, tBase, nTok, o, acc, tileT, bThreads)
      if o >= outD:
        return
      let yArr = cast[ptr UncheckedArray[cfloat]](y)
      let wArr = cast[ptr UncheckedArray[cfloat]](weights)
      let dStr = int64(dstSlotStride)
      let dOff = int64(dstSlotOff)
      for t in 0 ..< tileT:
        if cint(t) < nTok:
          let gt = tBase + cint(t)
          let effSc = scale * wArr[int64(gt) * int64(weightStride) + int64(slotIdx)]
          let yi = (int64(gt) * dStr + dOff) * int64(outD) + int64(o)
          yArr[yi] = hippoFmaf(effSc, acc[t], yArr[yi])

  when HippoRuntime == "CUDA":
    defineLoraBTileKernels(4, 32, loraProjectBAddTile4W32F16Kernel, loraProjectDualBAddTile4W32F16Kernel,
                           loraProjectTripleBAddTile4W32F16Kernel, loraProjectQuadBAddTile4W32F16Kernel,
                           loraProjectDualBWriteTile4W32F16Kernel, loraProjectBAddWeightedTile4W32F16Kernel)
  defineLoraBTileKernels(8, LoraTileBThreads, loraProjectBAddTile8F16Kernel, loraProjectDualBAddTile8F16Kernel,
                         loraProjectTripleBAddTile8F16Kernel, loraProjectQuadBAddTile8F16Kernel,
                         loraProjectDualBWriteTile8F16Kernel, loraProjectBAddWeightedTile8F16Kernel)
  defineLoraBTileKernels(16, LoraTileBThreads, loraProjectBAddTile16F16Kernel, loraProjectDualBAddTile16F16Kernel,
                         loraProjectTripleBAddTile16F16Kernel, loraProjectQuadBAddTile16F16Kernel,
                         loraProjectDualBWriteTile16F16Kernel, loraProjectBAddWeightedTile16F16Kernel)

proc gpuLoraProjectBAdd*(y, tmp, bTBuf: pointer,
                         outDim, rank, seqLen: int,
                         scale: float32, stream: HippoStream = nil,
                         yIsFp16 = false) =
  ## Apply Stage-B LoRA add (y += scale * tmp @ B_T) from precomputed tmp[seqLen, rank].
  if rank <= 0 or seqLen <= 0 or scale == 0.0'f32:
    return
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var yP = y; var tmpP = tmp; var bTP = bTBuf
  var outC = cint(outDim); var rC = cint(rank); var seqC = cint(seqLen)
  var yF16C = cint(if yIsFp16: 1 else: 0)
  var scC = cfloat(scale)
  when HasWmma16:
    if gpuSupportsWmma16() and seqLen >= 64:
      let g32 = newDim3(uint32((outDim + 63) div 64), uint32((seqLen + 31) div 32))
      if yIsFp16:
        hippoLaunchKernel(loraProjectBAddWmma64x32F16Kernel,
                          gridDim = g32, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
      else:
        hippoLaunchKernel(loraProjectBAddWmma64x32F32Kernel,
                          gridDim = g32, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
      return
    elif ((gpuSupportsWmma16() and seqLen >= 9) or (gpuSupportsSmallWmma16() and seqLen >= 6)) and outDim >= 256:
      let tBlks16 = (seqLen + 15) div 16
      when HippoRuntime == "CUDA":
        if seqLen <= 32 and ((outDim + 63) div 64) * tBlks16 < 64:
          let g16w = newDim3(uint32((outDim + 15) div 16), uint32(tBlks16))
          if yIsFp16:
            hippoLaunchKernel(loraProjectBAddWmma16x16F16Kernel,
                              gridDim = g16w, blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
          else:
            hippoLaunchKernel(loraProjectBAddWmma16x16F32Kernel,
                              gridDim = g16w, blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
          return
      let g16 = newDim3(uint32((outDim + 63) div 64), uint32(tBlks16))
      if yIsFp16:
        hippoLaunchKernel(loraProjectBAddWmma64x16F16Kernel,
                          gridDim = g16, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
      else:
        hippoLaunchKernel(loraProjectBAddWmma64x16F32Kernel,
                          gridDim = g16, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
      return
    elif seqLen >= 2 and rank <= LoraTileBMaxRank:
      when declared(hippoLoadU64):
        when HippoRuntime == "CUDA":
          if seqLen <= 4:
            let gridB32 = uint32((outDim + 31) div 32)
            hippoLaunchKernel(loraProjectBAddTile4W32F16Kernel,
                              gridDim = newDim3(gridB32, 1'u32),
                              blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))
            return
        let gridB64 = uint32((outDim + LoraTileBThreads - 1) div LoraTileBThreads)
        let blkB64 = newDim3(LoraTileBThreads.uint32)
        if seqLen <= 8:
          hippoLaunchKernel(loraProjectBAddTile8F16Kernel,
                            gridDim = newDim3(gridB64, uint32((seqLen + 7) div 8)),
                            blockDim = blkB64, stream = stream,
                            args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))
        else:
          hippoLaunchKernel(loraProjectBAddTile16F16Kernel,
                            gridDim = newDim3(gridB64, uint32((seqLen + 15) div 16)),
                            blockDim = blkB64, stream = stream,
                            args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))
        return
  hippoLaunchKernel(loraProjectBAddF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))

proc canLoraMultiAWmma*(inDim, seqLen: int, xIsFp16: bool, maxRank: int): bool {.inline.} =
  ## Return true when shared-x multi-target WMMA Stage-A (2/3/4x) is supported on the active runtime.
  when HasWmma16:
    ((gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 32)) and
      xIsFp16 and (inDim and 7) == 0 and maxRank > 0 and maxRank <= 32
  else:
    false

proc gpuLoraProjectDualA*(tmp0, tmp1, x, a0, a1: pointer,
                          inDim, rank0, rank1, seqLen: int,
                          xIsFp16 = true, stream: HippoStream = nil) =
  ## Compute two shared-x Stage-A LoRA projections (tmp0, tmp1) reading x once when WMMA eligible.
  if seqLen <= 0 or rank0 <= 0 or rank1 <= 0:
    return
  var t0P = tmp0; var t1P = tmp1; var nilP: pointer = nil
  var xP = x; var a0P = a0; var a1P = a1
  var inC = cint(inDim); var r0C = cint(rank0); var r1C = cint(rank1); var zC = 0'i32; var seqC = cint(seqLen)
  when HasWmma16:
    if ((gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 32)) and
       xIsFp16 and (inDim and 7) == 0 and rank0 <= 32 and rank1 <= 32:
      hippoLaunchKernel(loraProjectDualAWmma32F16Kernel,
                        gridDim = newDim3(uint32((seqLen + 31) div 32)),
                        blockDim = newDim3(128'u32), stream = stream,
                        args = hippoArgs(t0P, t1P, nilP, nilP, xP, a0P, a1P, nilP, nilP, inC, r0C, r1C, zC, zC, seqC))
      return
  var xF16C = cint(if xIsFp16: 1 else: 0)
  let blk = newDim3(GpuBlockSize.uint32)
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank0 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t0P, xP, a0P, inC, r0C, seqC, xF16C))
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank1 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t1P, xP, a1P, inC, r1C, seqC, xF16C))

proc gpuLoraProjectTripleA*(tmp0, tmp1, tmp2, x, a0, a1, a2: pointer,
                            inDim, rank0, rank1, rank2, seqLen: int,
                            xIsFp16 = true, stream: HippoStream = nil) =
  ## Compute three shared-x Stage-A LoRA projections (tmp0, tmp1, tmp2) reading x once when WMMA eligible.
  if seqLen <= 0 or rank0 <= 0 or rank1 <= 0 or rank2 <= 0:
    return
  var t0P = tmp0; var t1P = tmp1; var t2P = tmp2; var nilP: pointer = nil
  var xP = x; var a0P = a0; var a1P = a1; var a2P = a2
  var inC = cint(inDim); var r0C = cint(rank0); var r1C = cint(rank1); var r2C = cint(rank2); var zC = 0'i32; var seqC = cint(seqLen)
  when HasWmma16:
    if ((gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 32)) and
       xIsFp16 and (inDim and 7) == 0 and rank0 <= 32 and rank1 <= 32 and rank2 <= 32:
      hippoLaunchKernel(loraProjectTripleAWmma32F16Kernel,
                        gridDim = newDim3(uint32((seqLen + 31) div 32)),
                        blockDim = newDim3(128'u32), stream = stream,
                        args = hippoArgs(t0P, t1P, t2P, nilP, xP, a0P, a1P, a2P, nilP, inC, r0C, r1C, r2C, zC, seqC))
      return
  var xF16C = cint(if xIsFp16: 1 else: 0)
  let blk = newDim3(GpuBlockSize.uint32)
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank0 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t0P, xP, a0P, inC, r0C, seqC, xF16C))
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank1 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t1P, xP, a1P, inC, r1C, seqC, xF16C))
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank2 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t2P, xP, a2P, inC, r2C, seqC, xF16C))

proc gpuLoraProjectQuadA*(tmp0, tmp1, tmp2, tmp3, x, a0, a1, a2, a3: pointer,
                          inDim, rank0, rank1, rank2, rank3, seqLen: int,
                          xIsFp16 = true, stream: HippoStream = nil) =
  ## Compute four shared-x Stage-A LoRA projections (tmp0..tmp3) reading x once when WMMA eligible.
  if seqLen <= 0 or rank0 <= 0 or rank1 <= 0 or rank2 <= 0 or rank3 <= 0:
    return
  var t0P = tmp0; var t1P = tmp1; var t2P = tmp2; var t3P = tmp3
  var xP = x; var a0P = a0; var a1P = a1; var a2P = a2; var a3P = a3
  var inC = cint(inDim); var r0C = cint(rank0); var r1C = cint(rank1)
  var r2C = cint(rank2); var r3C = cint(rank3); var seqC = cint(seqLen)
  when HasWmma16:
    if ((gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 32)) and
       xIsFp16 and (inDim and 7) == 0 and
       rank0 <= 32 and rank1 <= 32 and rank2 <= 32 and rank3 <= 32:
      hippoLaunchKernel(loraProjectQuadAWmma32F16Kernel,
                        gridDim = newDim3(uint32((seqLen + 31) div 32)),
                        blockDim = newDim3(128'u32), stream = stream,
                        args = hippoArgs(t0P, t1P, t2P, t3P, xP, a0P, a1P, a2P, a3P, inC, r0C, r1C, r2C, r3C, seqC))
      return
  var xF16C = cint(if xIsFp16: 1 else: 0)
  let blk = newDim3(GpuBlockSize.uint32)
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank0 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t0P, xP, a0P, inC, r0C, seqC, xF16C))
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank1 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t1P, xP, a1P, inC, r1C, seqC, xF16C))
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank2 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t2P, xP, a2P, inC, r2C, seqC, xF16C))
  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(uint32((rank3 + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock), seqLen.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(t3P, xP, a3P, inC, r3C, seqC, xF16C))

proc gpuLoraAdd*(y, tmp, x, aBuf, bTBuf: pointer,
                 inDim, outDim, rank, seqLen: int,
                 scale: float32, stream: HippoStream = nil,
                 xIsFp16 = false, yIsFp16 = false) =
  ## Add an FP16 LoRA delta (scale * B * (A * x)) in-place to y[seqLen, outDim] (F32 or FP16 x and y).
  if rank <= 0 or seqLen <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp
  var xP = x
  var aP = aBuf
  var yP = y
  var bTP = bTBuf
  var inC = cint(inDim)
  var outC = cint(outDim)
  var rC = cint(rank)
  var seqC = cint(seqLen)
  var xF16C = cint(if xIsFp16: 1 else: 0)
  var yF16C = cint(if yIsFp16: 1 else: 0)
  var scC = cfloat(scale)

  when HasWmma16:
    if (gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 32):
      hippoLaunchKernel(loraProjectAWmmaF16Kernel,
                        gridDim = newDim3(uint32((rank + 31) div 32), uint32((seqLen + 31) div 32)),
                        blockDim = newDim3(128'u32),
                        stream = stream,
                        args = hippoArgs(tmpP, xP, aP, inC, rC, seqC, xF16C))
    elif seqLen >= 2 and (inDim and 7) == 0:
      when declared(hippoLoadU64):
        when HippoRuntime == "CUDA":
          if seqLen <= 16:
            hippoLaunchKernel(loraProjectATile4F16Kernel,
                              gridDim = newDim3(uint32(rank), uint32((seqLen + 3) div 4)),
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(tmpP, xP, aP, inC, rC, seqC, xF16C))
          else:
            hippoLaunchKernel(loraProjectATile16F16Kernel,
                              gridDim = newDim3(uint32(rank), uint32((seqLen + 15) div 16)),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(tmpP, xP, aP, inC, rC, seqC, xF16C))
        else:
          if seqLen <= 8:
            hippoLaunchKernel(loraProjectATile8F16Kernel,
                              gridDim = newDim3(uint32(rank), uint32((seqLen + 7) div 8)),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(tmpP, xP, aP, inC, rC, seqC, xF16C))
          else:
            hippoLaunchKernel(loraProjectATile16F16Kernel,
                              gridDim = newDim3(uint32(rank), uint32((seqLen + 15) div 16)),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(tmpP, xP, aP, inC, rC, seqC, xF16C))
      else:
        hippoLaunchKernel(loraProjectAF16Kernel,
                          gridDim = newDim3(gridAX, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(tmpP, xP, aP, inC, rC, seqC, xF16C))
    else:
      hippoLaunchKernel(loraProjectAF16Kernel,
                        gridDim = newDim3(gridAX, seqLen.uint32),
                        blockDim = blk,
                        stream = stream,
                        args = hippoArgs(tmpP, xP, aP, inC, rC, seqC, xF16C))
    if gpuSupportsWmma16() and seqLen >= 64:
      let g32 = newDim3(uint32((outDim + 63) div 64), uint32((seqLen + 31) div 32))
      if yIsFp16:
        hippoLaunchKernel(loraProjectBAddWmma64x32F16Kernel,
                          gridDim = g32, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
      else:
        hippoLaunchKernel(loraProjectBAddWmma64x32F32Kernel,
                          gridDim = g32, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
    elif ((gpuSupportsWmma16() and seqLen >= 9) or (gpuSupportsSmallWmma16() and seqLen >= 6)) and outDim >= 256:
      let tBlks16 = (seqLen + 15) div 16
      when HippoRuntime == "CUDA":
        if seqLen <= 32 and ((outDim + 63) div 64) * tBlks16 < 64:
          let g16w = newDim3(uint32((outDim + 15) div 16), uint32(tBlks16))
          if yIsFp16:
            hippoLaunchKernel(loraProjectBAddWmma16x16F16Kernel,
                              gridDim = g16w, blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
          else:
            hippoLaunchKernel(loraProjectBAddWmma16x16F32Kernel,
                              gridDim = g16w, blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
          return
      let g16 = newDim3(uint32((outDim + 63) div 64), uint32(tBlks16))
      if yIsFp16:
        hippoLaunchKernel(loraProjectBAddWmma64x16F16Kernel,
                          gridDim = g16, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
      else:
        hippoLaunchKernel(loraProjectBAddWmma64x16F32Kernel,
                          gridDim = g16, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
    elif seqLen >= 2 and rank <= LoraTileBMaxRank:
      when declared(hippoLoadU64):
        when HippoRuntime == "CUDA":
          if seqLen <= 4:
            let gridB32 = uint32((outDim + 31) div 32)
            hippoLaunchKernel(loraProjectBAddTile4W32F16Kernel,
                              gridDim = newDim3(gridB32, 1'u32),
                              blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))
            return
        let gridB64 = uint32((outDim + LoraTileBThreads - 1) div LoraTileBThreads)
        let blkB64 = newDim3(LoraTileBThreads.uint32)
        if seqLen <= 8:
          hippoLaunchKernel(loraProjectBAddTile8F16Kernel,
                            gridDim = newDim3(gridB64, uint32((seqLen + 7) div 8)),
                            blockDim = blkB64, stream = stream,
                            args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))
        else:
          hippoLaunchKernel(loraProjectBAddTile16F16Kernel,
                            gridDim = newDim3(gridB64, uint32((seqLen + 15) div 16)),
                            blockDim = blkB64, stream = stream,
                            args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))
      else:
        hippoLaunchKernel(loraProjectBAddF16Kernel,
                          gridDim = newDim3(gridBX, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))
    else:
      hippoLaunchKernel(loraProjectBAddF16Kernel,
                        gridDim = newDim3(gridBX, seqLen.uint32),
                        blockDim = blk,
                        stream = stream,
                        args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))
  else:
    hippoLaunchKernel(loraProjectAF16Kernel,
                      gridDim = newDim3(gridAX, seqLen.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(tmpP, xP, aP, inC, rC, seqC, xF16C))
    hippoLaunchKernel(loraProjectBAddF16Kernel,
                      gridDim = newDim3(gridBX, seqLen.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, yF16C, scC))

proc loraProjectDualAF16Kernel(tmpG, tmpU, x, aG, aU: pointer,
                               inDim, rankG, rankU, seqLen, xIsFp16: cint) {.hippoGlobal.} =
  ## Compute tmpG[t, k] = dot(A_g[k], x[t]) and tmpU[t, k] = dot(A_u[k], x[t]) in one launch.
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let t = int(blockIdx.y)
  let rG = int(rankG)
  let rU = int(rankU)
  let totalR = rG + rU

  var acc = 0.0'f32
  if k < totalR and t < int(seqLen):
    let inD = int(inDim)
    let isUp = k >= rG
    let kLocal = if isUp: k - rG else: k
    let aBase = if isUp: aU else: aG
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBase) + uint(int64(kLocal) * int64(inD) * int64(sizeof(uint16))))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)
    loraSingleRowDotBody(acc, x, aRowU8, aRowU16, t, inD, xIsFp16, lane)

  when HippoRuntime in ["HIP", "CUDA"]:
    if k < totalR and t < int(seqLen):
      acc = warpReduceSum(acc)
      if lane == 0:
        if k < rG:
          cast[ptr UncheckedArray[cfloat]](tmpG)[t * rG + k] = acc
        else:
          cast[ptr UncheckedArray[cfloat]](tmpU)[t * rU + (k - rG)] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < totalR and t < int(seqLen):
      if k < rG:
        cast[ptr UncheckedArray[cfloat]](tmpG)[t * rG + k] = sWarp[tid]
      else:
        cast[ptr UncheckedArray[cfloat]](tmpU)[t * rU + (k - rG)] = sWarp[tid]

proc loraProjectDualBWriteF16Kernel(outGateUp, tmpG, tmpU, bTG, bTU: pointer,
                                    outDim, rankG, rankU, seqLen: cint,
                                    scaleG, scaleU: cfloat) {.hippoGlobal.} =
  ## Write outGateUp[t, 0..<outDim] (z=0) and outGateUp[t, outDim..<2*outDim] (z=1) from shared-expert LoRA.
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let isUp = int(blockIdx.z) != 0
  let outD = int(outDim)
  let r = if isUp: int(rankU) else: int(rankG)
  let sc = if isUp: scaleU else: scaleG
  let dstOff = t * (2 * outD) + (if isUp: outD else: 0) + o

  if r <= 0:
    if o < outD and t < int(seqLen):
      cast[ptr UncheckedArray[cfloat]](outGateUp)[dstOff] = 0.0'f32
    return

  let tmpBase = if isUp: tmpU else: tmpG
  let bMatT = if isUp: bTU else: bTG
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmpBase) + uint(int64(t) * int64(r) * int64(sizeof(cfloat))))
  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let bT = cast[ptr UncheckedArray[uint16]](bMatT)
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(sTmp[k], b0, hippoFmaf(sTmp[k + 1], b1, hippoFmaf(sTmp[k + 2], b2, hippoFmaf(sTmp[k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(sTmp[k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = hippoFmaf(tmpRow[k], hippoHalfToFloat(bT[k * outD + o]), acc)
  cast[ptr UncheckedArray[cfloat]](outGateUp)[dstOff] = sc * acc

proc gpuLoraWriteGateUpPair*(outGateUp, tmp, x, aG, bTG, aU, bTU: pointer,
                             inDim, outDim, rankG, rankU, seqLen: int,
                             scaleG, scaleU: float32,
                             xIsFp16 = false, stream: HippoStream = nil) =
  ## Compute shared-expert gate+up LoRA deltas into outGateUp[seqLen, 2 * outDim] in 2 launches.
  let effRG = if rankG > 0 and scaleG != 0.0'f32 and aG != nil and bTG != nil: rankG else: 0
  let effRU = if rankU > 0 and scaleU != 0.0'f32 and aU != nil and bTU != nil: rankU else: 0
  if (effRG + effRU) <= 0 or seqLen <= 0:
    return
  let totalR = effRG + effRU
  let gridAX = uint32((totalR + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpGP = tmp
  var tmpUP = cast[pointer](cast[uint](tmp) + uint(seqLen * effRG * sizeof(float32)))
  var xP = x
  var aGP = aG; var aUP = aU
  var bTGP = bTG; var bTUP = bTU
  var outP = outGateUp
  var inC = cint(inDim); var outC = cint(outDim)
  var rGC = cint(effRG); var rUC = cint(effRU)
  var seqC = cint(seqLen)
  var xF16C = cint(if xIsFp16: 1 else: 0)
  var scGC = cfloat(scaleG); var scUC = cfloat(scaleU)

  when HippoWarpSize >= 32 and declared(hippoLoadU64):
    if seqLen >= 2 and (inDim and 7) == 0:
      when HippoRuntime == "CUDA":
        if seqLen <= 16:
          hippoLaunchKernel(loraProjectDualATile4F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 3) div 4)),
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(tmpGP, tmpUP, xP, aGP, aUP, inC, rGC, rUC, seqC, xF16C))
        else:
          hippoLaunchKernel(loraProjectDualATile16F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmpGP, tmpUP, xP, aGP, aUP, inC, rGC, rUC, seqC, xF16C))
      else:
        if seqLen <= 8:
          hippoLaunchKernel(loraProjectDualATile8F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 7) div 8)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmpGP, tmpUP, xP, aGP, aUP, inC, rGC, rUC, seqC, xF16C))
        else:
          hippoLaunchKernel(loraProjectDualATile16F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmpGP, tmpUP, xP, aGP, aUP, inC, rGC, rUC, seqC, xF16C))
    else:
      hippoLaunchKernel(loraProjectDualAF16Kernel,
                        gridDim = newDim3(gridAX, seqLen.uint32),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(tmpGP, tmpUP, xP, aGP, aUP, inC, rGC, rUC, seqC, xF16C))
    when HasWmma16:
      if ((gpuSupportsWmma16() and seqLen >= 9) or (gpuSupportsSmallWmma16() and seqLen >= 6)) and
         outDim >= 256 and effRG > 0 and effRU > 0:
        let tBlks16 = (seqLen + 15) div 16
        when HippoRuntime == "CUDA":
          if seqLen <= 32 and 2 * ((outDim + 63) div 64) * tBlks16 < 64:
            let gW16 = newDim3(uint32((outDim + 15) div 16), uint32(tBlks16), 2'u32)
            hippoLaunchKernel(loraProjectDualBWriteWmma16x16Kernel,
                              gridDim = gW16, blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(outP, tmpGP, tmpUP, bTGP, bTUP, outC, rGC, rUC, seqC, scGC, scUC))
            return
        let gW = newDim3(uint32((outDim + 63) div 64), uint32(tBlks16), 2'u32)
        hippoLaunchKernel(loraProjectDualBWriteWmma64x16Kernel,
                          gridDim = gW, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(outP, tmpGP, tmpUP, bTGP, bTUP, outC, rGC, rUC, seqC, scGC, scUC))
        return
    if seqLen >= 2 and max(effRG, effRU) <= LoraTileBMaxRank:
      let gridB64 = uint32((outDim + LoraTileBThreads - 1) div LoraTileBThreads)
      let blkB64 = newDim3(LoraTileBThreads.uint32)
      if seqLen <= 8:
        hippoLaunchKernel(loraProjectDualBWriteTile8F16Kernel,
                          gridDim = newDim3(gridB64, uint32((seqLen + 7) div 8), 2'u32),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(outP, tmpGP, tmpUP, bTGP, bTUP, outC, rGC, rUC, seqC, scGC, scUC))
      else:
        hippoLaunchKernel(loraProjectDualBWriteTile16F16Kernel,
                          gridDim = newDim3(gridB64, uint32((seqLen + 15) div 16), 2'u32),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(outP, tmpGP, tmpUP, bTGP, bTUP, outC, rGC, rUC, seqC, scGC, scUC))
      return
  else:
    hippoLaunchKernel(loraProjectDualAF16Kernel,
                      gridDim = newDim3(gridAX, seqLen.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(tmpGP, tmpUP, xP, aGP, aUP, inC, rGC, rUC, seqC, xF16C))
  hippoLaunchKernel(loraProjectDualBWriteF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32, 2'u32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(outP, tmpGP, tmpUP, bTGP, bTUP, outC, rGC, rUC, seqC, scGC, scUC))

proc loraProjectDualBAddF16Kernel(y0, y1, tmp0, tmp1, bT0, bT1: pointer,
                                  outDim0, outDim1, rank0, rank1, seqLen, yIsFp16: cint,
                                  scale0, scale1: cfloat) {.hippoGlobal.} =
  ## Add two FP16 LoRA deltas in-place to separate outputs y0 (z=0) and y1 (z=1) in one launch (FP32 or FP16 y).
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let is1 = int(blockIdx.z) != 0
  let r = if is1: int(rank1) else: int(rank0)
  if r <= 0:
    return
  let outD = if is1: int(outDim1) else: int(outDim0)
  let sc = if is1: scale1 else: scale0
  let tmpBase = if is1: tmp1 else: tmp0
  let bMatT = if is1: bT1 else: bT0
  let yBase = if is1: y1 else: y0
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmpBase) + uint(int64(t) * int64(r) * int64(sizeof(cfloat))))
  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let bT = cast[ptr UncheckedArray[uint16]](bMatT)
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(sTmp[k], b0, hippoFmaf(sTmp[k + 1], b1, hippoFmaf(sTmp[k + 2], b2, hippoFmaf(sTmp[k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(sTmp[k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = hippoFmaf(tmpRow[k], hippoHalfToFloat(bT[k * outD + o]), acc)
  let idx = int64(t) * int64(outD) + int64(o)
  if yIsFp16 != 0'i32:
    let yArr16 = cast[ptr UncheckedArray[uint16]](yBase)
    yArr16[idx] = hippoFloatToHalf(hippoFmaf(sc, acc, hippoHalfToFloat(yArr16[idx])))
  else:
    let yArr = cast[ptr UncheckedArray[cfloat]](yBase)
    yArr[idx] = hippoFmaf(sc, acc, yArr[idx])

proc gpuLoraAddDual*(y0, y1, tmp, x, a0, bT0, a1, bT1: pointer,
                     inDim, outDim0, outDim1, rank0, rank1, seqLen: int,
                     scale0, scale1: float32,
                     xIsFp16 = false, yIsFp16 = false, stream: HippoStream = nil) =
  ## Add two FP16 LoRA deltas sharing input x in-place to y0 and y1 in 2 launches total.
  let effR0 = if rank0 > 0 and scale0 != 0.0'f32 and a0 != nil and bT0 != nil and y0 != nil: rank0 else: 0
  let effR1 = if rank1 > 0 and scale1 != 0.0'f32 and a1 != nil and bT1 != nil and y1 != nil: rank1 else: 0
  let totalR = effR0 + effR1
  if totalR <= 0 or seqLen <= 0:
    return
  when HasWmma16:
    if (gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 32):
      if effR0 > 0 and effR1 > 0 and xIsFp16 and (inDim and 7) == 0 and effR0 <= 32 and effR1 <= 32:
        let tmp1P = cast[pointer](cast[uint](tmp) + uint(seqLen * effR0 * sizeof(float32)))
        gpuLoraProjectDualA(tmp, tmp1P, x, a0, a1, inDim, effR0, effR1, seqLen, xIsFp16 = true, stream = stream)
        gpuLoraProjectBAdd(y0, tmp, bT0, outDim0, effR0, seqLen, scale0, stream = stream, yIsFp16 = yIsFp16)
        gpuLoraProjectBAdd(y1, tmp1P, bT1, outDim1, effR1, seqLen, scale1, stream = stream, yIsFp16 = yIsFp16)
        return
      if effR0 > 0:
        gpuLoraAdd(y0, tmp, x, a0, bT0, inDim, outDim0, effR0, seqLen, scale0, stream,
                   xIsFp16 = xIsFp16, yIsFp16 = yIsFp16)
      if effR1 > 0:
        gpuLoraAdd(y1, tmp, x, a1, bT1, inDim, outDim1, effR1, seqLen, scale1, stream,
                   xIsFp16 = xIsFp16, yIsFp16 = yIsFp16)
      return
  let maxOut = max(if effR0 > 0: outDim0 else: 0, if effR1 > 0: outDim1 else: 0)
  let gridAX = uint32((totalR + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((maxOut + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmp0P = tmp
  var tmp1P = cast[pointer](cast[uint](tmp) + uint(seqLen * effR0 * sizeof(float32)))
  var xP = x
  var a0P = a0; var a1P = a1
  var bT0P = bT0; var bT1P = bT1
  var y0P = y0; var y1P = y1
  var inC = cint(inDim)
  var out0C = cint(outDim0); var out1C = cint(outDim1)
  var r0C = cint(effR0); var r1C = cint(effR1)
  var seqC = cint(seqLen)
  var xF16C = cint(if xIsFp16: 1 else: 0)
  var yF16C = cint(if yIsFp16: 1 else: 0)
  var sc0C = cfloat(scale0); var sc1C = cfloat(scale1)

  when HippoWarpSize >= 32 and declared(hippoLoadU64):
    if seqLen >= 2 and (inDim and 7) == 0:
      when HippoRuntime == "CUDA":
        if seqLen <= 16:
          hippoLaunchKernel(loraProjectDualATile4F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 3) div 4)),
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, xP, a0P, a1P, inC, r0C, r1C, seqC, xF16C))
        else:
          hippoLaunchKernel(loraProjectDualATile16F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, xP, a0P, a1P, inC, r0C, r1C, seqC, xF16C))
      else:
        if seqLen <= 8:
          hippoLaunchKernel(loraProjectDualATile8F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 7) div 8)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, xP, a0P, a1P, inC, r0C, r1C, seqC, xF16C))
        else:
          hippoLaunchKernel(loraProjectDualATile16F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, xP, a0P, a1P, inC, r0C, r1C, seqC, xF16C))
    else:
      hippoLaunchKernel(loraProjectDualAF16Kernel,
                        gridDim = newDim3(gridAX, seqLen.uint32),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(tmp0P, tmp1P, xP, a0P, a1P, inC, r0C, r1C, seqC, xF16C))
  else:
    hippoLaunchKernel(loraProjectDualAF16Kernel,
                      gridDim = newDim3(gridAX, seqLen.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(tmp0P, tmp1P, xP, a0P, a1P, inC, r0C, r1C, seqC, xF16C))
  when HasWmma16:
    if ((gpuSupportsWmma16() and seqLen >= 9) or (gpuSupportsSmallWmma16() and seqLen >= 6)) and maxOut >= 256:
      let tBlks16 = (seqLen + 15) div 16
      let b0 = if effR0 > 0: (outDim0 + 63) div 64 else: 0
      let b1 = if effR1 > 0: (outDim1 + 63) div 64 else: 0
      when HippoRuntime == "CUDA":
        if seqLen <= 32 and (b0 + b1) * tBlks16 < 64:
          let b0w = if effR0 > 0: (outDim0 + 15) div 16 else: 0
          let b1w = if effR1 > 0: (outDim1 + 15) div 16 else: 0
          var b0wC = cint(b0w)
          let gDw = newDim3(uint32(b0w + b1w), uint32(tBlks16))
          if yIsFp16:
            hippoLaunchKernel(loraProjectDualBAddWmma16x16F16Kernel,
                              gridDim = gDw, blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(y0P, y1P, tmp0P, tmp1P, bT0P, bT1P,
                                               out0C, out1C, r0C, r1C, b0wC, seqC, sc0C, sc1C))
          else:
            hippoLaunchKernel(loraProjectDualBAddWmma16x16F32Kernel,
                              gridDim = gDw, blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(y0P, y1P, tmp0P, tmp1P, bT0P, bT1P,
                                               out0C, out1C, r0C, r1C, b0wC, seqC, sc0C, sc1C))
          return
      var b0C = cint(b0)
      let gD = newDim3(uint32(b0 + b1), uint32(tBlks16))
      if yIsFp16:
        hippoLaunchKernel(loraProjectDualBAddWmma64x16F16Kernel,
                          gridDim = gD, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(y0P, y1P, tmp0P, tmp1P, bT0P, bT1P,
                                           out0C, out1C, r0C, r1C, b0C, seqC, sc0C, sc1C))
      else:
        hippoLaunchKernel(loraProjectDualBAddWmma64x16F32Kernel,
                          gridDim = gD, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(y0P, y1P, tmp0P, tmp1P, bT0P, bT1P,
                                           out0C, out1C, r0C, r1C, b0C, seqC, sc0C, sc1C))
      return
  when HippoWarpSize >= 32 and declared(hippoLoadU64):
    if seqLen >= 2 and max(effR0, effR1) <= LoraTileBMaxRank:
      when HippoRuntime == "CUDA":
        if seqLen <= 4:
          let b0w = if effR0 > 0: (outDim0 + 31) div 32 else: 0
          let b1w = if effR1 > 0: (outDim1 + 31) div 32 else: 0
          var b0wC = cint(b0w)
          hippoLaunchKernel(loraProjectDualBAddTile4W32F16Kernel,
                            gridDim = newDim3(uint32(b0w + b1w), 1'u32),
                            blockDim = newDim3(32'u32), stream = stream,
                            args = hippoArgs(y0P, y1P, tmp0P, tmp1P, bT0P, bT1P,
                                             out0C, out1C, r0C, r1C, b0wC, seqC, yF16C, sc0C, sc1C))
          return
      let b0 = if effR0 > 0: (outDim0 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      let b1 = if effR1 > 0: (outDim1 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      var b0C = cint(b0)
      let blkB64 = newDim3(LoraTileBThreads.uint32)
      if seqLen <= 8:
        hippoLaunchKernel(loraProjectDualBAddTile8F16Kernel,
                          gridDim = newDim3(uint32(b0 + b1), uint32((seqLen + 7) div 8)),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(y0P, y1P, tmp0P, tmp1P, bT0P, bT1P,
                                           out0C, out1C, r0C, r1C, b0C, seqC, yF16C, sc0C, sc1C))
      else:
        hippoLaunchKernel(loraProjectDualBAddTile16F16Kernel,
                          gridDim = newDim3(uint32(b0 + b1), uint32((seqLen + 15) div 16)),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(y0P, y1P, tmp0P, tmp1P, bT0P, bT1P,
                                           out0C, out1C, r0C, r1C, b0C, seqC, yF16C, sc0C, sc1C))
      return
  hippoLaunchKernel(loraProjectDualBAddF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32, 2'u32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(y0P, y1P, tmp0P, tmp1P, bT0P, bT1P, out0C, out1C, r0C, r1C, seqC, yF16C, sc0C, sc1C))

proc loraProjectTripleAF16Kernel(tmp0, tmp1, tmp2, x, a0, a1, a2: pointer,
                                 inDim, rank0, rank1, rank2, seqLen, xIsFp16: cint) {.hippoGlobal.} =
  ## Compute tmp{0,1,2}[t, k] = dot(A_{0,1,2}[k], x[t]) for 3 shared-input LoRAs in one launch.
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let t = int(blockIdx.y)
  let r0 = int(rank0)
  let r1 = int(rank1)
  let r01 = r0 + r1
  let totalR = r01 + int(rank2)

  var acc = 0.0'f32
  if k < totalR and t < int(seqLen):
    let inD = int(inDim)
    var aBase: pointer
    var kLocal: int
    if k < r0:
      aBase = a0; kLocal = k
    elif k < r01:
      aBase = a1; kLocal = k - r0
    else:
      aBase = a2; kLocal = k - r01
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBase) + uint(int64(kLocal) * int64(inD) * int64(sizeof(uint16))))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)
    loraSingleRowDotBody(acc, x, aRowU8, aRowU16, t, inD, xIsFp16, lane)

  when HippoRuntime in ["HIP", "CUDA"]:
    if k < totalR and t < int(seqLen):
      acc = warpReduceSum(acc)
      if lane == 0:
        if k < r0:
          cast[ptr UncheckedArray[cfloat]](tmp0)[t * r0 + k] = acc
        elif k < r01:
          cast[ptr UncheckedArray[cfloat]](tmp1)[t * r1 + (k - r0)] = acc
        else:
          cast[ptr UncheckedArray[cfloat]](tmp2)[t * int(rank2) + (k - r01)] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < totalR and t < int(seqLen):
      if k < r0:
        cast[ptr UncheckedArray[cfloat]](tmp0)[t * r0 + k] = sWarp[tid]
      elif k < r01:
        cast[ptr UncheckedArray[cfloat]](tmp1)[t * r1 + (k - r0)] = sWarp[tid]
      else:
        cast[ptr UncheckedArray[cfloat]](tmp2)[t * int(rank2) + (k - r01)] = sWarp[tid]

proc loraProjectTripleBAddF16Kernel(y0, y1, y2, tmp0, tmp1, tmp2, bT0, bT1, bT2: pointer,
                                    outDim0, outDim1, outDim2, rank0, rank1, rank2, seqLen: cint,
                                    scale0, scale1, scale2: cfloat) {.hippoGlobal.} =
  ## Add three FP16 LoRA deltas in-place to y0 (z=0), y1 (z=1), and y2 (z=2) in one launch.
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let z = int(blockIdx.z)
  let r = if z == 0: int(rank0) elif z == 1: int(rank1) else: int(rank2)
  if r <= 0:
    return
  let outD = if z == 0: int(outDim0) elif z == 1: int(outDim1) else: int(outDim2)
  let sc = if z == 0: scale0 elif z == 1: scale1 else: scale2
  let tmpBase = if z == 0: tmp0 elif z == 1: tmp1 else: tmp2
  let bMatT = if z == 0: bT0 elif z == 1: bT1 else: bT2
  let yBase = if z == 0: y0 elif z == 1: y1 else: y2
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmpBase) + uint(int64(t) * int64(r) * int64(sizeof(cfloat))))
  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let bT = cast[ptr UncheckedArray[uint16]](bMatT)
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(sTmp[k], b0, hippoFmaf(sTmp[k + 1], b1, hippoFmaf(sTmp[k + 2], b2, hippoFmaf(sTmp[k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(sTmp[k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = hippoFmaf(tmpRow[k], hippoHalfToFloat(bT[k * outD + o]), acc)
  let yArr = cast[ptr UncheckedArray[cfloat]](yBase)
  yArr[t * outD + o] = hippoFmaf(sc, acc, yArr[t * outD + o])

proc gpuLoraAddTriple*(y0, y1, y2, tmp, x, a0, bT0, a1, bT1, a2, bT2: pointer,
                       inDim, outDim0, outDim1, outDim2, rank0, rank1, rank2, seqLen: int,
                       scale0, scale1, scale2: float32,
                       xIsFp16 = false, stream: HippoStream = nil) =
  ## Add three FP16 LoRA deltas sharing input x in-place to y0, y1, y2 in 2 launches total.
  let effR0 = if rank0 > 0 and scale0 != 0.0'f32 and a0 != nil and bT0 != nil and y0 != nil: rank0 else: 0
  let effR1 = if rank1 > 0 and scale1 != 0.0'f32 and a1 != nil and bT1 != nil and y1 != nil: rank1 else: 0
  let effR2 = if rank2 > 0 and scale2 != 0.0'f32 and a2 != nil and bT2 != nil and y2 != nil: rank2 else: 0
  let totalR = effR0 + effR1 + effR2
  if totalR <= 0 or seqLen <= 0:
    return
  when HasWmma16:
    if (gpuSupportsWmma16() and seqLen >= 64) or (gpuSupportsSmallWmma16() and seqLen >= 32):
      if effR0 > 0 and effR1 > 0 and effR2 > 0 and xIsFp16 and (inDim and 7) == 0 and
         effR0 <= 32 and effR1 <= 32 and effR2 <= 32:
        let tmp1P = cast[pointer](cast[uint](tmp) + uint(seqLen * effR0 * sizeof(float32)))
        let tmp2P = cast[pointer](cast[uint](tmp1P) + uint(seqLen * effR1 * sizeof(float32)))
        gpuLoraProjectTripleA(tmp, tmp1P, tmp2P, x, a0, a1, a2, inDim, effR0, effR1, effR2, seqLen,
                              xIsFp16 = true, stream = stream)
        gpuLoraProjectBAdd(y0, tmp, bT0, outDim0, effR0, seqLen, scale0, stream = stream)
        gpuLoraProjectBAdd(y1, tmp1P, bT1, outDim1, effR1, seqLen, scale1, stream = stream)
        gpuLoraProjectBAdd(y2, tmp2P, bT2, outDim2, effR2, seqLen, scale2, stream = stream)
        return
      if effR0 > 0:
        gpuLoraAdd(y0, tmp, x, a0, bT0, inDim, outDim0, effR0, seqLen, scale0, stream, xIsFp16 = xIsFp16)
      if effR1 > 0:
        gpuLoraAdd(y1, tmp, x, a1, bT1, inDim, outDim1, effR1, seqLen, scale1, stream, xIsFp16 = xIsFp16)
      if effR2 > 0:
        gpuLoraAdd(y2, tmp, x, a2, bT2, inDim, outDim2, effR2, seqLen, scale2, stream, xIsFp16 = xIsFp16)
      return
  let maxOut = max(max(if effR0 > 0: outDim0 else: 0, if effR1 > 0: outDim1 else: 0),
                   if effR2 > 0: outDim2 else: 0)
  let gridAX = uint32((totalR + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((maxOut + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmp0P = tmp
  var tmp1P = cast[pointer](cast[uint](tmp) + uint(seqLen * effR0 * sizeof(float32)))
  var tmp2P = cast[pointer](cast[uint](tmp1P) + uint(seqLen * effR1 * sizeof(float32)))
  var xP = x
  var a0P = a0; var a1P = a1; var a2P = a2
  var bT0P = bT0; var bT1P = bT1; var bT2P = bT2
  var y0P = y0; var y1P = y1; var y2P = y2
  var inC = cint(inDim)
  var out0C = cint(outDim0); var out1C = cint(outDim1); var out2C = cint(outDim2)
  var r0C = cint(effR0); var r1C = cint(effR1); var r2C = cint(effR2)
  var seqC = cint(seqLen)
  var xF16C = cint(if xIsFp16: 1 else: 0)
  var sc0C = cfloat(scale0); var sc1C = cfloat(scale1); var sc2C = cfloat(scale2)

  when HippoWarpSize >= 32 and declared(hippoLoadU64):
    if seqLen >= 2 and (inDim and 7) == 0:
      when HippoRuntime == "CUDA":
        if seqLen <= 16:
          hippoLaunchKernel(loraProjectTripleATile4F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 3) div 4)),
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, tmp2P, xP, a0P, a1P, a2P, inC, r0C, r1C, r2C, seqC, xF16C))
        else:
          hippoLaunchKernel(loraProjectTripleATile16F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, tmp2P, xP, a0P, a1P, a2P, inC, r0C, r1C, r2C, seqC, xF16C))
      else:
        if seqLen <= 8:
          hippoLaunchKernel(loraProjectTripleATile8F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 7) div 8)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, tmp2P, xP, a0P, a1P, a2P, inC, r0C, r1C, r2C, seqC, xF16C))
        else:
          hippoLaunchKernel(loraProjectTripleATile16F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, tmp2P, xP, a0P, a1P, a2P, inC, r0C, r1C, r2C, seqC, xF16C))
    else:
      hippoLaunchKernel(loraProjectTripleAF16Kernel,
                        gridDim = newDim3(gridAX, seqLen.uint32),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(tmp0P, tmp1P, tmp2P, xP, a0P, a1P, a2P, inC, r0C, r1C, r2C, seqC, xF16C))
  else:
    hippoLaunchKernel(loraProjectTripleAF16Kernel,
                      gridDim = newDim3(gridAX, seqLen.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(tmp0P, tmp1P, tmp2P, xP, a0P, a1P, a2P, inC, r0C, r1C, r2C, seqC, xF16C))
  when HasWmma16:
    if ((gpuSupportsWmma16() and seqLen >= 9) or (gpuSupportsSmallWmma16() and seqLen >= 6)) and maxOut >= 256:
      let tBlks16 = (seqLen + 15) div 16
      let b0 = if effR0 > 0: (outDim0 + 63) div 64 else: 0
      let b1 = if effR1 > 0: (outDim1 + 63) div 64 else: 0
      let b2 = if effR2 > 0: (outDim2 + 63) div 64 else: 0
      when HippoRuntime == "CUDA":
        if seqLen <= 32 and (b0 + b1 + b2) * tBlks16 < 128:
          let b0w = if effR0 > 0: (outDim0 + 15) div 16 else: 0
          let b1w = if effR1 > 0: (outDim1 + 15) div 16 else: 0
          let b2w = if effR2 > 0: (outDim2 + 15) div 16 else: 0
          var b0wC = cint(b0w); var b01wC = cint(b0w + b1w)
          hippoLaunchKernel(loraProjectTripleBAddWmma16x16F32Kernel,
                            gridDim = newDim3(uint32(b0w + b1w + b2w), uint32(tBlks16)),
                            blockDim = newDim3(32'u32), stream = stream,
                            args = hippoArgs(y0P, y1P, y2P, tmp0P, tmp1P, tmp2P, bT0P, bT1P, bT2P,
                                             out0C, out1C, out2C, r0C, r1C, r2C, b0wC, b01wC, seqC,
                                             sc0C, sc1C, sc2C))
          return
      var b0C = cint(b0); var b01C = cint(b0 + b1)
      hippoLaunchKernel(loraProjectTripleBAddWmma64x16F32Kernel,
                        gridDim = newDim3(uint32(b0 + b1 + b2), uint32(tBlks16)),
                        blockDim = newDim3(128'u32), stream = stream,
                        args = hippoArgs(y0P, y1P, y2P, tmp0P, tmp1P, tmp2P, bT0P, bT1P, bT2P,
                                         out0C, out1C, out2C, r0C, r1C, r2C, b0C, b01C, seqC,
                                         sc0C, sc1C, sc2C))
      return
  when HippoWarpSize >= 32 and declared(hippoLoadU64):
    if seqLen >= 2 and max(max(effR0, effR1), effR2) <= LoraTileBMaxRank:
      when HippoRuntime == "CUDA":
        if seqLen <= 4:
          let b0w = if effR0 > 0: (outDim0 + 31) div 32 else: 0
          let b1w = if effR1 > 0: (outDim1 + 31) div 32 else: 0
          let b2w = if effR2 > 0: (outDim2 + 31) div 32 else: 0
          var b0wC = cint(b0w)
          var b01wC = cint(b0w + b1w)
          hippoLaunchKernel(loraProjectTripleBAddTile4W32F16Kernel,
                            gridDim = newDim3(uint32(b0w + b1w + b2w), 1'u32),
                            blockDim = newDim3(32'u32), stream = stream,
                            args = hippoArgs(y0P, y1P, y2P, tmp0P, tmp1P, tmp2P, bT0P, bT1P, bT2P,
                                             out0C, out1C, out2C, r0C, r1C, r2C, b0wC, b01wC, seqC, sc0C, sc1C, sc2C))
          return
      let b0 = if effR0 > 0: (outDim0 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      let b1 = if effR1 > 0: (outDim1 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      let b2 = if effR2 > 0: (outDim2 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      var b0C = cint(b0)
      var b01C = cint(b0 + b1)
      let blkB64 = newDim3(LoraTileBThreads.uint32)
      if seqLen <= 8:
        hippoLaunchKernel(loraProjectTripleBAddTile8F16Kernel,
                          gridDim = newDim3(uint32(b0 + b1 + b2), uint32((seqLen + 7) div 8)),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(y0P, y1P, y2P, tmp0P, tmp1P, tmp2P, bT0P, bT1P, bT2P,
                                           out0C, out1C, out2C, r0C, r1C, r2C, b0C, b01C, seqC, sc0C, sc1C, sc2C))
      else:
        hippoLaunchKernel(loraProjectTripleBAddTile16F16Kernel,
                          gridDim = newDim3(uint32(b0 + b1 + b2), uint32((seqLen + 15) div 16)),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(y0P, y1P, y2P, tmp0P, tmp1P, tmp2P, bT0P, bT1P, bT2P,
                                           out0C, out1C, out2C, r0C, r1C, r2C, b0C, b01C, seqC, sc0C, sc1C, sc2C))
      return
  hippoLaunchKernel(loraProjectTripleBAddF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32, 3'u32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(y0P, y1P, y2P, tmp0P, tmp1P, tmp2P, bT0P, bT1P, bT2P,
                                     out0C, out1C, out2C, r0C, r1C, r2C, seqC, sc0C, sc1C, sc2C))

proc canLoraAddQuadFusedGate*(inDim, outDim2, outDim3, rank2, rank3, maxRank, seqLen: int): bool {.inline.} =
  ## Return true when gpuLoraAddQuad can fuse packed-BA split and DeltaNet gate/beta activation into Stage B.
  when HippoWarpSize >= 32 and declared(hippoLoadU64):
    seqLen >= 2 and seqLen < 32 and (inDim and 7) == 0 and
      rank2 > 0 and rank3 > 0 and outDim2 > 0 and outDim2 == outDim3 and
      maxRank <= LoraTileBMaxRank
  else:
    false

proc gpuLoraAddQuad*(y0, y1, y2, y3, tmp, x, a0, bT0, a1, bT1, a2, bT2, a3, bT3: pointer,
                     inDim, outDim0, outDim1, outDim2, outDim3,
                     rank0, rank1, rank2, rank3, seqLen: int,
                     scale0, scale1, scale2, scale3: float32,
                     xIsFp16 = false, stream: HippoStream = nil,
                     baRawPacked: pointer = nil, dtBias: pointer = nil, ssmA: pointer = nil) =
  ## Opt #167/#175: Add four FP16 LoRA deltas sharing input x in-place to y0..y3 in 2 launches (optional fused packed-BA split + DeltaNetGate on y2/y3).
  let effR0 = if rank0 > 0 and scale0 != 0.0'f32 and a0 != nil and bT0 != nil and y0 != nil: rank0 else: 0
  let effR1 = if rank1 > 0 and scale1 != 0.0'f32 and a1 != nil and bT1 != nil and y1 != nil: rank1 else: 0
  let effR2 = if rank2 > 0 and scale2 != 0.0'f32 and a2 != nil and bT2 != nil and y2 != nil: rank2 else: 0
  let effR3 = if rank3 > 0 and scale3 != 0.0'f32 and a3 != nil and bT3 != nil and y3 != nil: rank3 else: 0
  let totalR = effR0 + effR1 + effR2 + effR3
  if totalR <= 0 or seqLen <= 0:
    return
  when HippoWarpSize >= 32 and declared(hippoLoadU64):
    let maxR = max(max(effR0, effR1), max(effR2, effR3))
    if seqLen >= 2 and seqLen < 32 and (inDim and 7) == 0 and maxR <= LoraTileBMaxRank:
      let blk = newDim3(GpuBlockSize.uint32)
      var tmp0P = tmp
      var tmp1P = cast[pointer](cast[uint](tmp) + uint(seqLen * effR0 * sizeof(float32)))
      var tmp2P = cast[pointer](cast[uint](tmp1P) + uint(seqLen * effR1 * sizeof(float32)))
      var tmp3P = cast[pointer](cast[uint](tmp2P) + uint(seqLen * effR2 * sizeof(float32)))
      var xP = x
      var a0P = a0; var a1P = a1; var a2P = a2; var a3P = a3
      var bT0P = bT0; var bT1P = bT1; var bT2P = bT2; var bT3P = bT3
      var y0P = y0; var y1P = y1; var y2P = y2; var y3P = y3
      var pkP = baRawPacked; var dtP = dtBias; var saP = ssmA
      var inC = cint(inDim)
      var out0C = cint(outDim0); var out1C = cint(outDim1)
      var out2C = cint(outDim2); var out3C = cint(outDim3)
      var r0C = cint(effR0); var r1C = cint(effR1)
      var r2C = cint(effR2); var r3C = cint(effR3)
      var seqC = cint(seqLen)
      var xF16C = cint(if xIsFp16: 1 else: 0)
      var sc0C = cfloat(scale0); var sc1C = cfloat(scale1)
      var sc2C = cfloat(scale2); var sc3C = cfloat(scale3)
      when HippoRuntime == "CUDA":
        if seqLen <= 16:
          hippoLaunchKernel(loraProjectQuadATile4F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 3) div 4)),
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, tmp2P, tmp3P, xP, a0P, a1P, a2P, a3P,
                                             inC, r0C, r1C, r2C, r3C, seqC, xF16C))
        else:
          hippoLaunchKernel(loraProjectQuadATile16F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, tmp2P, tmp3P, xP, a0P, a1P, a2P, a3P,
                                             inC, r0C, r1C, r2C, r3C, seqC, xF16C))
      else:
        if seqLen <= 8:
          hippoLaunchKernel(loraProjectQuadATile8F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 7) div 8)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, tmp2P, tmp3P, xP, a0P, a1P, a2P, a3P,
                                             inC, r0C, r1C, r2C, r3C, seqC, xF16C))
        else:
          hippoLaunchKernel(loraProjectQuadATile16F16Kernel,
                            gridDim = newDim3(uint32(totalR), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmp0P, tmp1P, tmp2P, tmp3P, xP, a0P, a1P, a2P, a3P,
                                             inC, r0C, r1C, r2C, r3C, seqC, xF16C))
      when HasWmma16:
        let maxOutQ = max(max(if effR0 > 0: outDim0 else: 0, if effR1 > 0: outDim1 else: 0),
                          max(if effR2 > 0: outDim2 else: 0, if effR3 > 0: outDim3 else: 0))
        if ((gpuSupportsWmma16() and seqLen >= 9) or (gpuSupportsSmallWmma16() and seqLen >= 6)) and maxOutQ >= 256:
          let b0W = if effR0 > 0: (outDim0 + 63) div 64 else: 0
          let b1W = if effR1 > 0: (outDim1 + 63) div 64 else: 0
          let b2W = if effR2 > 0: (outDim2 + 63) div 64 else: 0
          let b3W = if effR3 > 0: (outDim3 + 63) div 64 else: 0
          var b0WC = cint(b0W); var b01WC = cint(b0W + b1W); var b012WC = cint(b0W + b1W + b2W)
          hippoLaunchKernel(loraProjectQuadBAddWmma64x16F32Kernel,
                            gridDim = newDim3(uint32(b0W + b1W + b2W + b3W), uint32((seqLen + 15) div 16)),
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(y0P, y1P, y2P, y3P, tmp0P, tmp1P, tmp2P, tmp3P,
                                             bT0P, bT1P, bT2P, bT3P, pkP, dtP, saP,
                                             out0C, out1C, out2C, out3C,
                                             r0C, r1C, r2C, r3C, b0WC, b01WC, b012WC, seqC,
                                             sc0C, sc1C, sc2C, sc3C))
          return
      when HippoRuntime == "CUDA":
        if seqLen <= 4:
          let b0w = if effR0 > 0: (outDim0 + 31) div 32 else: 0
          let b1w = if effR1 > 0: (outDim1 + 31) div 32 else: 0
          let b2w = if effR2 > 0: (outDim2 + 31) div 32 else: 0
          let b3w = if effR3 > 0: (outDim3 + 31) div 32 else: 0
          var b0wC = cint(b0w); var b01wC = cint(b0w + b1w); var b012wC = cint(b0w + b1w + b2w)
          hippoLaunchKernel(loraProjectQuadBAddTile4W32F16Kernel,
                            gridDim = newDim3(uint32(b0w + b1w + b2w + b3w), 1'u32),
                            blockDim = newDim3(32'u32), stream = stream,
                            args = hippoArgs(y0P, y1P, y2P, y3P, tmp0P, tmp1P, tmp2P, tmp3P,
                                             bT0P, bT1P, bT2P, bT3P, pkP, dtP, saP,
                                             out0C, out1C, out2C, out3C,
                                             r0C, r1C, r2C, r3C, b0wC, b01wC, b012wC, seqC,
                                             sc0C, sc1C, sc2C, sc3C))
          return
      let b0 = if effR0 > 0: (outDim0 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      let b1 = if effR1 > 0: (outDim1 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      let b2 = if effR2 > 0: (outDim2 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      let b3 = if effR3 > 0: (outDim3 + LoraTileBThreads - 1) div LoraTileBThreads else: 0
      var b0C = cint(b0); var b01C = cint(b0 + b1); var b012C = cint(b0 + b1 + b2)
      let blkB64 = newDim3(LoraTileBThreads.uint32)
      if seqLen <= 8:
        hippoLaunchKernel(loraProjectQuadBAddTile8F16Kernel,
                          gridDim = newDim3(uint32(b0 + b1 + b2 + b3), uint32((seqLen + 7) div 8)),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(y0P, y1P, y2P, y3P, tmp0P, tmp1P, tmp2P, tmp3P,
                                           bT0P, bT1P, bT2P, bT3P, pkP, dtP, saP,
                                           out0C, out1C, out2C, out3C,
                                           r0C, r1C, r2C, r3C, b0C, b01C, b012C, seqC,
                                           sc0C, sc1C, sc2C, sc3C))
      else:
        hippoLaunchKernel(loraProjectQuadBAddTile16F16Kernel,
                          gridDim = newDim3(uint32(b0 + b1 + b2 + b3), uint32((seqLen + 15) div 16)),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(y0P, y1P, y2P, y3P, tmp0P, tmp1P, tmp2P, tmp3P,
                                           bT0P, bT1P, bT2P, bT3P, pkP, dtP, saP,
                                           out0C, out1C, out2C, out3C,
                                           r0C, r1C, r2C, r3C, b0C, b01C, b012C, seqC,
                                           sc0C, sc1C, sc2C, sc3C))
      return
  discard baRawPacked; discard dtBias; discard ssmA
  if effR0 > 0 or effR1 > 0:
    gpuLoraAddDual(y0, y1, tmp, x, a0, bT0, a1, bT1, inDim, outDim0, outDim1, effR0, effR1,
                   seqLen, scale0, scale1, xIsFp16 = xIsFp16, stream = stream)
  if effR2 > 0 or effR3 > 0:
    gpuLoraAddDual(y2, y3, tmp, x, a2, bT2, a3, bT3, inDim, outDim2, outDim3, effR2, effR3,
                   seqLen, scale2, scale3, xIsFp16 = xIsFp16, stream = stream)

proc loraProjectASlotF16Kernel(tmp, inter, aMat: pointer,
                               inDim, rank, slotIdx, slotStride, seqLen, interIsFp16: cint) {.hippoGlobal.} =
  ## Compute tmp[t, k] = dot(A_f16[k, 0..<inDim], inter[(t * slotStride + slotIdx) * inDim]).
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let t = int(blockIdx.y)

  var acc = 0.0'f32
  if k < int(rank) and t < int(seqLen):
    let inD = int(inDim)
    let xRowIdx = int64(t) * int64(slotStride) + int64(slotIdx)
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aMat) + uint(int64(k) * int64(inD) * int64(sizeof(uint16))))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)
    loraSingleRowDotBody(acc, inter, aRowU8, aRowU16, xRowIdx, inD, interIsFp16, lane)

  when HippoRuntime in ["HIP", "CUDA"]:
    if k < int(rank) and t < int(seqLen):
      acc = warpReduceSum(acc)
      if lane == 0:
        cast[ptr UncheckedArray[cfloat]](tmp)[t * int(rank) + k] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < int(rank) and t < int(seqLen):
      cast[ptr UncheckedArray[cfloat]](tmp)[t * int(rank) + k] = sWarp[tid]

proc loraProjectBAddWeightedF16Kernel(y, tmp, bMatT, weights: pointer,
                                      outDim, rank, slotIdx, weightStride, dstSlotStride, dstSlotOff, seqLen: cint,
                                      scale: cfloat) {.hippoGlobal.} =
  ## Compute y[t * dstSlotStride + dstSlotOff, o] += (scale * weights[t * weightStride + slotIdx]) * dot(B_T[0..<rank, o], tmp[t, 0..<rank]).
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let r = int(rank)
  let outD = int(outDim)
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmp) + uint(int64(t) * int64(r) * int64(sizeof(cfloat))))

  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let w = cast[ptr UncheckedArray[cfloat]](weights)[t * int(weightStride) + int(slotIdx)]
  let effScale = scale * w
  let bT = cast[ptr UncheckedArray[uint16]](bMatT)
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(sTmp[k], b0, hippoFmaf(sTmp[k + 1], b1, hippoFmaf(sTmp[k + 2], b2, hippoFmaf(sTmp[k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(sTmp[k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = hippoFmaf(tmpRow[k], hippoHalfToFloat(bT[k * outD + o]), acc)
  let yArr = cast[ptr UncheckedArray[cfloat]](y)
  let yi = (int64(t) * int64(dstSlotStride) + int64(dstSlotOff)) * int64(outD) + int64(o)
  yArr[yi] = hippoFmaf(effScale, acc, yArr[yi])

proc gpuLoraAddWeightedSlot*(y, tmp, inter, aBuf, bTBuf, weights: pointer,
                             inDim, outDim, rank, slotIdx, slotStride, weightStride, seqLen: int,
                             scale: float32, interIsFp16 = false, dstIsPairOut = false,
                             stream: HippoStream = nil) =
  ## Add a scalar-weighted FP16 LoRA delta reading inter from a strided expert slot (optionally directly into Tile4 pairOut slot).
  if rank <= 0 or seqLen <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var interP = inter; var aP = aBuf
  var yP = y; var bTP = bTBuf; var wP = weights
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var slotC = cint(slotIdx); var sStrideC = cint(slotStride); var wStrideC = cint(weightStride)
  var dstSlotStrideC = cint(if dstIsPairOut: slotStride else: 1)
  var dstSlotOffC = cint(if dstIsPairOut: slotIdx else: 0)
  var seqC = cint(seqLen); var f16C = cint(if interIsFp16: 1 else: 0)
  var scC = cfloat(scale)

  when HippoWarpSize >= 32 and declared(hippoLoadU64):
    if seqLen >= 2 and (inDim and 7) == 0:
      when HippoRuntime == "CUDA":
        if seqLen <= 16:
          hippoLaunchKernel(loraProjectASlotTile4F16Kernel,
                            gridDim = newDim3(uint32(rank), uint32((seqLen + 3) div 4)),
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(tmpP, interP, aP, inC, rC, slotC, sStrideC, seqC, f16C))
        else:
          hippoLaunchKernel(loraProjectASlotTile16F16Kernel,
                            gridDim = newDim3(uint32(rank), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmpP, interP, aP, inC, rC, slotC, sStrideC, seqC, f16C))
      else:
        if seqLen <= 8:
          hippoLaunchKernel(loraProjectASlotTile8F16Kernel,
                            gridDim = newDim3(uint32(rank), uint32((seqLen + 7) div 8)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmpP, interP, aP, inC, rC, slotC, sStrideC, seqC, f16C))
        else:
          hippoLaunchKernel(loraProjectASlotTile16F16Kernel,
                            gridDim = newDim3(uint32(rank), uint32((seqLen + 15) div 16)),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(tmpP, interP, aP, inC, rC, slotC, sStrideC, seqC, f16C))
    else:
      hippoLaunchKernel(loraProjectASlotF16Kernel,
                        gridDim = newDim3(gridAX, seqLen.uint32),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(tmpP, interP, aP, inC, rC, slotC, sStrideC, seqC, f16C))
    when HasWmma16:
      if ((gpuSupportsWmma16() and seqLen >= 9) or (gpuSupportsSmallWmma16() and seqLen >= 6)) and outDim >= 256:
        let tBlks16 = (seqLen + 15) div 16
        var outOffC = cint(if dstIsPairOut: slotIdx * outDim else: 0)
        var outStrideC = cint(if dstIsPairOut: slotStride * outDim else: outDim)
        when HippoRuntime == "CUDA":
          if seqLen <= 32 and ((outDim + 63) div 64) * tBlks16 < 128:
            let gW16 = newDim3(uint32((outDim + 15) div 16), uint32(tBlks16))
            hippoLaunchKernel(loraProjectBAddWeightedWmma16x16Kernel,
                              gridDim = gW16, blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(yP, tmpP, bTP, wP, outC, outOffC, outStrideC, rC, slotC, wStrideC, seqC, scC))
            return
        let gW = newDim3(uint32((outDim + 63) div 64), uint32(tBlks16))
        hippoLaunchKernel(loraProjectBAddWeightedWmma64x16Kernel,
                          gridDim = gW, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, wP, outC, outOffC, outStrideC, rC, slotC, wStrideC, seqC, scC))
        return
    if seqLen >= 2 and rank <= LoraTileBMaxRank:
      let gridB64 = uint32((outDim + LoraTileBThreads - 1) div LoraTileBThreads)
      let blkB64 = newDim3(LoraTileBThreads.uint32)
      if seqLen <= 8:
        hippoLaunchKernel(loraProjectBAddWeightedTile8F16Kernel,
                          gridDim = newDim3(gridB64, uint32((seqLen + 7) div 8)),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, wP, outC, rC, slotC, wStrideC, dstSlotStrideC, dstSlotOffC, seqC, scC))
      else:
        hippoLaunchKernel(loraProjectBAddWeightedTile16F16Kernel,
                          gridDim = newDim3(gridB64, uint32((seqLen + 15) div 16)),
                          blockDim = blkB64, stream = stream,
                          args = hippoArgs(yP, tmpP, bTP, wP, outC, rC, slotC, wStrideC, dstSlotStrideC, dstSlotOffC, seqC, scC))
      return
  else:
    hippoLaunchKernel(loraProjectASlotF16Kernel,
                      gridDim = newDim3(gridAX, seqLen.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(tmpP, interP, aP, inC, rC, slotC, sStrideC, seqC, f16C))
  hippoLaunchKernel(loraProjectBAddWeightedF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(yP, tmpP, bTP, wP, outC, rC, slotC, wStrideC, dstSlotStrideC, dstSlotOffC, seqC, scC))

proc moeLoraProjectAF16Kernel(tmp, x, aBank, indices: pointer,
                              inDim, rank, topK, nPairs, xPerPair, xSlotStride: cint) {.hippoGlobal.} =
  ## Compute tmp[pair, k] = dot(A_f16[e, k, 0..<inDim], x[row, 0..<inDim]) for routed expert e = indices[pair].
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let pairIdx = int(blockIdx.y)

  var acc = 0.0'f32
  if k < int(rank) and pairIdx < int(nPairs):
    let inD = int(inDim)
    let r = int(rank)
    let tk = int(topK)
    let e = int(cast[ptr UncheckedArray[int32]](indices)[pairIdx])
    let xRowIdx = if xPerPair != 0'i32:
      (pairIdx div tk) * int(xSlotStride) + (pairIdx mod tk)
    else:
      pairIdx div tk
    let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(xRowIdx) * int64(inD) * int64(sizeof(cfloat))))
    let aOffBytes = (int64(e) * int64(r) + int64(k)) * int64(inD) * int64(sizeof(uint16))
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)

    if (inD and 3) == 0:
      let n4 = inD shr 2
      var i = lane
      while i < n4:
        let off = i shl 2
        var x0, x1, x2, x3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
        else:
          x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
        when declared(hippoLoadU64):
          let p64 = hippoLoadU64(addr aRowU8[off * 2])
          let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
          let p23 = uint32(p64 shr 32'u64)
        else:
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
        let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
        let a1 = hippoHalfToFloat(uint16(p01 shr 16))
        let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
        let a3 = hippoHalfToFloat(uint16(p23 shr 16))
        acc = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc))))
        i = i + GpuWarpSize
    else:
      var i = lane
      while i < inD:
        acc = hippoFmaf(xRow[i], hippoHalfToFloat(aRowU16[i]), acc)
        i = i + GpuWarpSize

  when HippoRuntime in ["HIP", "CUDA"]:
    if k < int(rank) and pairIdx < int(nPairs):
      acc = warpReduceSum(acc)
      if lane == 0:
        cast[ptr UncheckedArray[cfloat]](tmp)[pairIdx * int(rank) + k] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < int(rank) and pairIdx < int(nPairs):
      cast[ptr UncheckedArray[cfloat]](tmp)[pairIdx * int(rank) + k] = sWarp[tid]

proc moeLoraProjectBWriteF16Kernel(outDelta, tmp, bTBank, indices: pointer,
                                   outDim, rank, nPairs: cint,
                                   scale: cfloat) {.hippoGlobal.} =
  ## Write outDelta[pair, o] = scale * dot(B_T_f16[e, 0..<rank, o], tmp[pair, 0..<rank]) for routed expert e.
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let pairIdx = int(blockIdx.y)
  let r = int(rank)
  let outD = int(outDim)
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmp) + uint(int64(pairIdx) * int64(r) * int64(sizeof(cfloat))))

  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or pairIdx >= int(nPairs):
    return

  let e = int(cast[ptr UncheckedArray[int32]](indices)[pairIdx])
  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(sTmp[k], b0, hippoFmaf(sTmp[k + 1], b1, hippoFmaf(sTmp[k + 2], b2, hippoFmaf(sTmp[k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(sTmp[k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = hippoFmaf(tmpRow[k], hippoHalfToFloat(bT[k * outD + o]), acc)

  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)
  outArr[int64(pairIdx) * int64(outD) + int64(o)] = scale * acc

proc moeLoraDownBAddF16Kernel(y, tmp, bTBank, indices, weights: pointer,
                              outDim, rank, topK, weightStride, seqLen: cint,
                              scale: cfloat) {.hippoGlobal.} =
  ## Accumulate y[t, o] += scale * sum_slot(w[t, slot] * dot(B_T_f16[e, 0..<rank, o], tmp[t*topK+slot, 0..<rank])).
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let outD = int(outDim)
  let r = int(rank)
  let tk = int(topK)
  let wStride = int(weightStride)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let tokTmpCount = tk * r
  let useShared = tokTmpCount <= LoraMaxSharedRank
  if useShared and t < int(seqLen):
    let tokTmpBase = t * tokTmpCount
    var idx = tid
    while idx < tokTmpCount:
      sTmp[idx] = tmpArr[tokTmpBase + idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let idxArr = cast[ptr UncheckedArray[int32]](indices)
  let wArr = cast[ptr UncheckedArray[cfloat]](weights)
  var total = 0.0'f32
  var slot = 0
  while slot < tk:
    let pairIdx = t * tk + slot
    let e = int(idxArr[pairIdx])
    let w = wArr[t * wStride + slot]
    let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
    let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
    var acc = 0.0'f32
    var k = 0
    if useShared:
      let sBase = slot * r
      while k + 3 < r:
        let b0 = hippoHalfToFloat(bT[k * outD + o])
        let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
        let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
        let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
        acc = hippoFmaf(sTmp[sBase + k], b0,
                hippoFmaf(sTmp[sBase + k + 1], b1,
                  hippoFmaf(sTmp[sBase + k + 2], b2,
                    hippoFmaf(sTmp[sBase + k + 3], b3, acc))))
        k = k + 4
      while k < r:
        acc = hippoFmaf(sTmp[sBase + k], hippoHalfToFloat(bT[k * outD + o]), acc)
        k = k + 1
    else:
      let tmpBase = pairIdx * r
      while k + 3 < r:
        let b0 = hippoHalfToFloat(bT[k * outD + o])
        let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
        let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
        let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
        acc = hippoFmaf(tmpArr[tmpBase + k], b0,
                hippoFmaf(tmpArr[tmpBase + k + 1], b1,
                  hippoFmaf(tmpArr[tmpBase + k + 2], b2,
                    hippoFmaf(tmpArr[tmpBase + k + 3], b3, acc))))
        k = k + 4
      while k < r:
        acc = hippoFmaf(tmpArr[tmpBase + k], hippoHalfToFloat(bT[k * outD + o]), acc)
        k = k + 1
    total = hippoFmaf(w, acc, total)
    slot = slot + 1

  let yArr = cast[ptr UncheckedArray[cfloat]](y)
  yArr[t * outD + o] = hippoFmaf(scale, total, yArr[t * outD + o])

proc moeLoraGateUpFusedVec4F16Kernel(outDelta, x, aBank, bTBank, indices: pointer,
                                     inDim, outDim, rank, topK, nPairs: cint,
                                     scale: cfloat) {.hippoGlobal.} =
  ## Opt #154: Single-launch fused A+B Gate+Up routed-MoE LoRA (r<=16, outDim<=1024, zero global tmp, uint64 A/B loads + 128-bit stores).
  var sTmp {.hippoShared.}: array[16, cfloat]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let pairIdx = int(blockIdx.y)
  if pairIdx >= int(nPairs):
    return
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let inD = int(inDim)
  let outD = int(outDim)
  let r = int(rank)
  let tk = int(topK)
  let e = int(cast[ptr UncheckedArray[int32]](indices)[pairIdx])
  let tok = pairIdx div tk
  let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(tok) * int64(inD) * int64(sizeof(cfloat))))
  let n4 = inD shr 2

  var kPass = 0
  while kPass < r:
    let k = kPass + warpId
    var acc = 0.0'f32
    if k < r:
      let aOffBytes = (int64(e) * int64(r) + int64(k)) * int64(inD) * int64(sizeof(uint16))
      let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
      var i = lane
      while i < n4:
        let off = i shl 2
        var x0, x1, x2, x3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
        else:
          x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
        when declared(hippoLoadU64):
          let p64 = hippoLoadU64(addr aRowU8[off * 2])
          let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
          let p23 = uint32(p64 shr 32'u64)
        else:
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
        let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
        let a1 = hippoHalfToFloat(uint16(p01 shr 16))
        let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
        let a3 = hippoHalfToFloat(uint16(p23 shr 16))
        acc = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc))))
        i = i + GpuWarpSize
    when HippoRuntime in ["HIP", "CUDA"]:
      if k < r:
        acc = warpReduceSum(acc)
        if lane == 0:
          sTmp[k] = acc
    else:
      sWarp[tid] = acc
      hippoSyncthreads()
      var stride = GpuWarpSize shr 1
      while stride > 0:
        if lane < stride:
          sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
        hippoSyncthreads()
        stride = stride shr 1
      if lane == 0 and k < r:
        sTmp[k] = sWarp[tid]
      hippoSyncthreads()
    kPass = kPass + GpuWarpsPerBlock
  hippoSyncthreads()

  let o4 = tid * 4
  if o4 + 3 >= outD:
    return
  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
  for k in 0 ..< r:
    let tv = sTmp[k]
    when declared(hippoLoadU64):
      let pk = hippoLoadU64(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      a0 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
      a1 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
      a2 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
      a3 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)
    else:
      let bT = cast[ptr UncheckedArray[uint16]](bTU8)
      let bo = k * outD + o4
      a0 = hippoFmaf(tv, hippoHalfToFloat(bT[bo]), a0)
      a1 = hippoFmaf(tv, hippoHalfToFloat(bT[bo + 1]), a1)
      a2 = hippoFmaf(tv, hippoHalfToFloat(bT[bo + 2]), a2)
      a3 = hippoFmaf(tv, hippoHalfToFloat(bT[bo + 3]), a3)
  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)
  let dstOff = int64(pairIdx) * int64(outD) + int64(o4)
  when HippoRuntime in ["HIP", "CUDA"]:
    cast[ptr uint64](addr outArr[dstOff])[] =
      uint64(cast[uint32](scale * a0)) or (uint64(cast[uint32](scale * a1)) shl 32'u64)
    cast[ptr uint64](addr outArr[dstOff + 2'i64])[] =
      uint64(cast[uint32](scale * a2)) or (uint64(cast[uint32](scale * a3)) shl 32'u64)
  else:
    outArr[dstOff] = scale * a0
    outArr[dstOff + 1'i64] = scale * a1
    outArr[dstOff + 2'i64] = scale * a2
    outArr[dstOff + 3'i64] = scale * a3

proc gpuMoeLoraGateUpDelta*(outDelta, tmp, x, aBank, bTBank, indices: pointer,
                            inDim, outDim, rank, topK, seqLen: int,
                            scale: float32, stream: HippoStream = nil) =
  ## Compute routed-MoE Gate+Up LoRA deltas outDelta[seqLen*topK, outDim] = scale * B[e] * (A[e] * x[t]).
  if rank <= 0 or seqLen <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let nPairs = seqLen * topK
  let blk = newDim3(GpuBlockSize.uint32)
  var xP = x; var aP = aBank; var bTP = bTBank; var idxP = indices; var outP = outDelta
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var npC = cint(nPairs); var scC = cfloat(scale)
  if rank <= 16 and (inDim and 3) == 0 and (outDim and 3) == 0 and outDim <= GpuBlockSize * 4:
    hippoLaunchKernel(moeLoraGateUpFusedVec4F16Kernel,
                      gridDim = newDim3(1'u32, nPairs.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(outP, xP, aP, bTP, idxP, inC, outC, rC, tkC, npC, scC))
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  var tmpP = tmp
  var perPairC = 0'i32; var xStrideC = cint(topK)
  hippoLaunchKernel(moeLoraProjectAF16Kernel,
                    gridDim = newDim3(gridAX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, idxP, inC, rC, tkC, npC, perPairC, xStrideC))
  hippoLaunchKernel(moeLoraProjectBWriteF16Kernel,
                    gridDim = newDim3(gridBX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(outP, tmpP, bTP, idxP, outC, rC, npC, scC))

proc gpuMoeLoraDownAdd*(y, tmp, interBuf, aBank, bTBank, indices, weights: pointer,
                        inDim, outDim, rank, topK, seqLen: int,
                        scale: float32, stream: HippoStream = nil,
                        interSlotStride = 0, weightStride = 0) =
  ## Add weighted routed-MoE Down LoRA deltas in-place to y[seqLen, outDim].
  if rank <= 0 or seqLen <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let effInterStride = if interSlotStride > 0: interSlotStride else: topK
  let effWeightStride = if weightStride > 0: weightStride else: topK
  let nPairs = seqLen * topK
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = interBuf; var aP = aBank; var bTP = bTBank
  var idxP = indices; var wP = weights; var yP = y
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var npC = cint(nPairs); var seqC = cint(seqLen); var perPairC = 1'i32
  var xStrideC = cint(effInterStride); var wStrideC = cint(effWeightStride)
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraProjectAF16Kernel,
                    gridDim = newDim3(gridAX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, idxP, inC, rC, tkC, npC, perPairC, xStrideC))
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  hippoLaunchKernel(moeLoraDownBAddF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(yP, tmpP, bTP, idxP, wP, outC, rC, tkC, wStrideC, seqC, scC))

template loraAtomicAddF32(p: ptr cfloat, v: cfloat) =
  when HasWmma16 and declared(wmmaAtomicAddF32Dev):
    wmmaAtomicAddF32Dev(p, v)
  else:
    discard hippoAtomicAdd(p, float32(v))

proc moeLoraGroupedTilesProjectAF16Kernel(tmp, x, aBank, countsData, offsetsData, tilesData, pairsData: pointer,
                                          inDim, rank, tileBn, xIsFp16, xInCsrOrder: cint) {.hippoGlobal.} =
  ## Grouped-by-expert CSR tile A-projection: loads A[e, k] once per <=16 tokens in a tile and writes tmp[pos, k].
  var sTok {.hippoShared.}: array[LoraGroupTileMax, cint]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let warpsPerBlock = int(blockDim.x) div GpuWarpSize
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * warpsPerBlock + warpId
  let r = int(rank)
  let inD = int(inDim)

  if xInCsrOrder == 0'i32:
    if tid < pLen:
      let p = cast[ptr UncheckedArray[int32]](pairsData)[baseOff + pStart + tid]
      sTok[tid] = cint(p shr 8'i32)
    hippoSyncthreads()

  let validK = k < r
  let aOffBytes = (int64(e) * int64(r) + int64(if validK: k else: 0)) * int64(inD) * int64(sizeof(uint16))
  let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
  let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)

  var ltBase = 0
  while ltBase < pLen:
    let mLen = min(4, pLen - ltBase)
    let r0 = if xInCsrOrder != 0'i32: baseOff + pStart + ltBase else: int(sTok[ltBase])
    let r1 = if mLen > 1: (if xInCsrOrder != 0'i32: baseOff + pStart + ltBase + 1 else: int(sTok[ltBase + 1])) else: 0
    let r2 = if mLen > 2: (if xInCsrOrder != 0'i32: baseOff + pStart + ltBase + 2 else: int(sTok[ltBase + 2])) else: 0
    let r3 = if mLen > 3: (if xInCsrOrder != 0'i32: baseOff + pStart + ltBase + 3 else: int(sTok[ltBase + 3])) else: 0
    var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32

    if validK:
      if (inD and 3) == 0:
        let n4 = inD shr 2
        var i = lane
        while i < n4:
          let off = i shl 2
          let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
          let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
          let p23 = uint32(p64 shr 32'u64)
          if xIsFp16 != 0'i32:
            when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev):
              template dotH16(rowIdx: int, accV: var cfloat) =
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                accV = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                       wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), accV))
              dotH16(r0, acc0)
              if mLen > 1: dotH16(r1, acc1)
              if mLen > 2: dotH16(r2, acc2)
              if mLen > 3: dotH16(r3, acc3)
            else:
              let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let a1 = hippoHalfToFloat(uint16(p01 shr 16))
              let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let a3 = hippoHalfToFloat(uint16(p23 shr 16))
              template dotC16(rowIdx: int, accV: var cfloat) =
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                when HippoRuntime == "CUDA" and declared(wmmaHalf4DotF32Dev):
                  accV = wmmaHalf4DotF32Dev(x64, a0, a1, a2, a3, accV)
                else:
                  let x01 = uint32(x64 and 0xFFFF_FFFF'u64)
                  let x23 = uint32(x64 shr 32'u64)
                  let x0 = hippoHalfToFloat(uint16(x01 and 0xFFFF'u32))
                  let x1 = hippoHalfToFloat(uint16(x01 shr 16))
                  let x2 = hippoHalfToFloat(uint16(x23 and 0xFFFF'u32))
                  let x3 = hippoHalfToFloat(uint16(x23 shr 16))
                  accV = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, accV))))
              dotC16(r0, acc0)
              if mLen > 1: dotC16(r1, acc1)
              if mLen > 2: dotC16(r2, acc2)
              if mLen > 3: dotC16(r3, acc3)
          else:
            let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let a1 = hippoHalfToFloat(uint16(p01 shr 16))
            let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let a3 = hippoHalfToFloat(uint16(p23 shr 16))
            template dotF32(rowIdx: int, accV: var cfloat) =
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              accV = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, accV))))
            dotF32(r0, acc0)
            if mLen > 1: dotF32(r1, acc1)
            if mLen > 2: dotF32(r2, acc2)
            if mLen > 3: dotF32(r3, acc3)
          i = i + GpuWarpSize
      else:
        var i = lane
        while i < inD:
          let av = hippoHalfToFloat(aRowU16[i])
          template dotS(rowIdx: int, accV: var cfloat) =
            let xv = if xIsFp16 != 0'i32:
              hippoHalfToFloat(cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))[i])
            else:
              cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))[i]
            accV = hippoFmaf(xv, av, accV)
          dotS(r0, acc0)
          if mLen > 1: dotS(r1, acc1)
          if mLen > 2: dotS(r2, acc2)
          if mLen > 3: dotS(r3, acc3)
          i = i + GpuWarpSize

    template emitTileA(mOff: int, accV: cfloat) =
      when HippoRuntime in ["HIP", "CUDA"]:
        if validK:
          let s = warpReduceSum(accV)
          if lane == 0:
            tmpArr[(baseOff + pStart + ltBase + mOff) * r + k] = s
      else:
        sWarp[tid] = accV
        hippoSyncthreads()
        var stride = GpuWarpSize shr 1
        while stride > 0:
          if lane < stride:
            sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
          hippoSyncthreads()
          stride = stride shr 1
        if lane == 0 and validK:
          tmpArr[(baseOff + pStart + ltBase + mOff) * r + k] = sWarp[tid]
        hippoSyncthreads()

    emitTileA(0, acc0)
    if mLen > 1: emitTileA(1, acc1)
    if mLen > 2: emitTileA(2, acc2)
    if mLen > 3: emitTileA(3, acc3)

    ltBase = ltBase + 4

proc moeLoraGroupedTilesProjectBWriteF16Kernel(outDelta, tmp, bTBank, countsData, offsetsData, tilesData: pointer,
                                               outDim, rank, tileBn, outIsFp16: cint, scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert CSR tile B-projection: reads B_T[e, 0..<r, o] once per tile and writes outDelta[pos, o] (F32 or FP16).
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tmpBase = (baseOff + pStart) * r
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let useShared = pLen * r <= LoraGroupSharedTmpMax
  if useShared:
    let totalElems = pLen * r
    var idx = tid
    while idx < totalElems:
      sTmp[idx] = tmpArr[tmpBase + idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)
  let outArr16 = cast[ptr UncheckedArray[uint16]](outDelta)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      let outIdx = int64(baseOff + pStart + lt) * int64(outD) + int64(o)
      if outIsFp16 != 0'i32:
        outArr16[outIdx] = hippoFloatToHalf(scale * acc)
      else:
        outArr[outIdx] = scale * acc
  else:
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      let outIdx = int64(baseOff + pStart + lt) * int64(outD) + int64(o)
      if outIsFp16 != 0'i32:
        outArr16[outIdx] = hippoFloatToHalf(scale * acc)
      else:
        outArr[outIdx] = scale * acc

proc moeLoraGroupedTilesDownBAddF16Kernel(dstOut, tmp, bTBank, countsData, offsetsData, tilesData, pairsData, weightsData: pointer,
                                          outDim, rank, topK, tileBn: cint, scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert CSR tile Down B-projection: loads B_T[e, 0..<r, o] once per tile and atomic-adds weighted deltas into FP32 dstOut.
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]
  var sTok {.hippoShared.}: array[LoraGroupTileMax, cint]
  var sW {.hippoShared.}: array[LoraGroupTileMax, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let tmpBase = (baseOff + pStart) * r
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let pairsArr = cast[ptr UncheckedArray[int32]](pairsData)
  let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)
  let useShared = pLen * r <= LoraGroupSharedTmpMax

  if tid < pLen:
    let p = pairsArr[baseOff + pStart + tid]
    let tok = int(p shr 8'i32)
    let slot = int(p and 0xFF'i32)
    sTok[tid] = cint(tok)
    sW[tid] = scale * wArr[tok * tk + slot]
  if useShared:
    let totalElems = pLen * r
    var idx = tid
    while idx < totalElems:
      sTmp[idx] = tmpArr[tmpBase + idx]
      idx = idx + GpuBlockSize
  hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      let val = sW[lt] * acc
      loraAtomicAddF32(addr dstArr[int64(sTok[lt]) * int64(outD) + int64(o)], val)
  else:
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      let val = sW[lt] * acc
      loraAtomicAddF32(addr dstArr[int64(sTok[lt]) * int64(outD) + int64(o)], val)

proc moeLoraGroupedTilesDownBPairAddBf16Kernel(pairOut, tmp, bTBank, countsData, offsetsData, tilesData, pairsData, weightsData: pointer,
                                               outDim, rank, topK, tileBn: cint, scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert CSR tile Down B-projection: zero-atomic coalesced weighted BF16 add into pairOut[tok*topK+slot, o].
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]
  var sPair {.hippoShared.}: array[LoraGroupTileMax, cint]
  var sW {.hippoShared.}: array[LoraGroupTileMax, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let tmpBase = (baseOff + pStart) * r
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let pairsArr = cast[ptr UncheckedArray[int32]](pairsData)
  let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)
  let useShared = pLen * r <= LoraGroupSharedTmpMax

  if tid < pLen:
    let p = pairsArr[baseOff + pStart + tid]
    let fp = int(p shr 8'i32) * tk + int(p and 0xFF'i32)
    sPair[tid] = cint(fp)
    sW[tid] = scale * wArr[fp]
  if useShared:
    let totalElems = pLen * r
    var idx = tid
    while idx < totalElems:
      sTmp[idx] = tmpArr[tmpBase + idx]
      idx = idx + GpuBlockSize
  hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let pairArr = cast[ptr UncheckedArray[uint16]](pairOut)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      let idx = int64(sPair[lt]) * int64(outD) + int64(o)
      let cur = cast[cfloat](uint32(pairArr[idx]) shl 16'u32)
      let nv = hippoFmaf(sW[lt], acc, cur)
      let u = cast[uint32](nv)
      pairArr[idx] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
  else:
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      let idx = int64(sPair[lt]) * int64(outD) + int64(o)
      let cur = cast[cfloat](uint32(pairArr[idx]) shl 16'u32)
      let nv = hippoFmaf(sW[lt], acc, cur)
      let u = cast[uint32](nv)
      pairArr[idx] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)

when HasWmma16:
  proc moeLoraGroupedTilesProjectAWmmaF16Kernel(tmp, x, aBank, countsData, offsetsData, tilesData, pairsData: pointer,
                                                inDim, rank, tileBn, xIsFp16, xInCsrOrder, outInPairOrder, topK: cint) {.hippoGlobal.} =
    ## Opt #139/#150: WMMA 16x64 (Bk=64, 128T) cooperative-LDS CSR Stage-A MoE LoRA GEMM (CSR or token-pair tmp output).
    var sA {.hippoShared16.}: array[16 * LoraWmmaAStride, uint16]
    var sX {.hippoShared16.}: array[64 * LoraWmmaAStride, uint16]
    var sTok {.hippoShared.}: array[64, cint]
    var sPair {.hippoShared.}: array[64, cint]

    let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
    if tp < 0'i32:
      return
    let e = tp shr 16'i32
    let pStart = tp and 0xFFFF'i32
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[e]
    let pLen = min(tileBn, cnt - pStart)
    if pLen <= 0'i32:
      return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[e]

    let tid = cint(threadIdx.x)
    if xInCsrOrder == 0'i32 or outInPairOrder != 0'i32:
      if tid < pLen:
        let p = cast[ptr UncheckedArray[int32]](pairsData)[baseOff + pStart + tid]
        let tok = p shr 8'i32
        sTok[tid] = tok
        if outInPairOrder != 0'i32:
          sPair[tid] = tok * topK + (p and 0xFF'i32)
      hippoSyncthreads()

    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let rBase = cint(blockIdx.x) * 16'i32
    let lr = tid shr 3'i32
    let lc = (tid and 7'i32) * 8'i32
    let alignedIn = (inDim and 3'i32) == 0'i32
    let aArr = cast[ptr UncheckedArray[uint16]](aBank)
    let xArr16 = cast[ptr UncheckedArray[uint16]](x)
    let xArr32 = cast[ptr UncheckedArray[cfloat]](x)
    let aExpBase = int64(e) * int64(rank) * int64(inDim)
    let aRowBase = int(lane16) * LoraWmmaAStride
    let xRowBase = int(warpId * 16'i32 + lane16) * LoraWmmaAStride
    let activeWarp = (warpId * 16'i32) < pLen
    var acc = hippoWmmaZeroF32()

    var kCol = 0'i32
    while kCol < inDim:
      let col = kCol + lc
      let full8 = alignedIn and (col + 7'i32 < inDim)
      let gr = rBase + lr
      let aDst = int(lr) * LoraWmmaAStride + int(lc)
      if gr < rank:
        let gOff = aExpBase + int64(gr) * int64(inDim) + int64(col)
        if full8:
          cast[ptr uint64](addr sA[aDst])[] = hippoLoadU64(cast[ptr uint8](addr aArr[gOff]))
          cast[ptr uint64](addr sA[aDst + 4])[] = hippoLoadU64(cast[ptr uint8](addr aArr[gOff + 4'i64]))
        else:
          for j in 0'i32 ..< 8'i32:
            sA[aDst + int(j)] = if col + j < inDim: aArr[gOff + int64(j)] else: 0'u16
      else:
        cast[ptr uint64](addr sA[aDst])[] = 0'u64
        cast[ptr uint64](addr sA[aDst + 4])[] = 0'u64

      for pass in 0 ..< 4:
        let passOff = cint(pass * 16)
        if passOff < pLen:
          let lp = passOff + lr
          let xDst = int(lp) * LoraWmmaAStride + int(lc)
          if lp < pLen:
            let rowIdx = if xInCsrOrder != 0'i32: int64(baseOff + pStart + lp)
                         else: int64(sTok[lp])
            let gOff = rowIdx * int64(inDim) + int64(col)
            if xIsFp16 != 0'i32:
              if full8:
                cast[ptr uint64](addr sX[xDst])[] = hippoLoadU64(cast[ptr uint8](addr xArr16[gOff]))
                cast[ptr uint64](addr sX[xDst + 4])[] = hippoLoadU64(cast[ptr uint8](addr xArr16[gOff + 4'i64]))
              else:
                for j in 0'i32 ..< 8'i32:
                  sX[xDst + int(j)] = if col + j < inDim: xArr16[gOff + int64(j)] else: 0'u16
            else:
              for j in 0'i32 ..< 8'i32:
                sX[xDst + int(j)] = if col + j < inDim: hippoFloatToHalf(xArr32[gOff + int64(j)]) else: 0'u16
          else:
            cast[ptr uint64](addr sX[xDst])[] = 0'u64
            cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
      hippoSyncthreads()

      if activeWarp:
        let xTile = int(warpId * 16'i32) * LoraWmmaAStride
        template stepA(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sA[ko], LoraWmmaAStride, lane16)
          wmmaLoadTile16(fb, addr sX[xTile + ko], LoraWmmaAStride, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
        stepA(0); stepA(16); stepA(32); stepA(48)
      hippoSyncthreads()
      kCol = kCol + 64'i32

    if activeWarp:
      wmmaFinalizeAcc(acc)
    let rOut = rBase + lane16
    if activeWarp and rOut < rank:
      let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
      let pOff = warpId * 16'i32 + laneHi
      for i in 0 ..< 8:
        let lp = pOff + cint(i * 2)
        if lp < pLen:
          let dstRow = if outInPairOrder != 0'i32: int64(sPair[lp]) else: int64(baseOff + pStart + lp)
          tmpArr[dstRow * int64(rank) + int64(rOut)] = hippoWmmaGetF32(acc, i)

  proc moeLoraGroupedTilesProjectAKSplitWmmaF16Kernel(tmp, x, aBank, countsData, offsetsData, tilesData, pairsData: pointer,
                                                      inDim, rank, tileBn, kChunk: cint) {.hippoGlobal.} =
    ## Opt #150: x-major K-split WMMA Stage-A MoE LoRA GEMM (keeps x[:, kStrip] L2-resident across all 256 experts, rank <= 16).
    var sA {.hippoShared16.}: array[16 * LoraWmmaAStride, uint16]
    var sX {.hippoShared16.}: array[64 * LoraWmmaAStride, uint16]
    var sTok {.hippoShared.}: array[64, cint]

    let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.x]
    if tp < 0'i32:
      return
    let e = tp shr 16'i32
    let pStart = tp and 0xFFFF'i32
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[e]
    let pLen = min(tileBn, cnt - pStart)
    if pLen <= 0'i32:
      return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[e]

    let tid = cint(threadIdx.x)
    if tid < pLen:
      sTok[tid] = cast[ptr UncheckedArray[int32]](pairsData)[baseOff + pStart + tid] shr 8'i32
    hippoSyncthreads()

    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let lr = tid shr 3'i32
    let lc = (tid and 7'i32) * 8'i32
    let aArr = cast[ptr UncheckedArray[uint16]](aBank)
    let xArr16 = cast[ptr UncheckedArray[uint16]](x)
    let aExpBase = int64(e) * int64(rank) * int64(inDim)
    let aRowBase = int(lane16) * LoraWmmaAStride
    let xRowBase = int(warpId * 16'i32 + lane16) * LoraWmmaAStride
    let activeWarp = (warpId * 16'i32) < pLen
    var acc = hippoWmmaZeroF32()

    var kCol = cint(blockIdx.y) * kChunk
    let kEnd = min(inDim, kCol + kChunk)
    while kCol < kEnd:
      let col = kCol + lc
      let aDst = int(lr) * LoraWmmaAStride + int(lc)
      if lr < rank:
        let gOff = aExpBase + int64(lr) * int64(inDim) + int64(col)
        cast[ptr uint64](addr sA[aDst])[] = hippoLoadU64(cast[ptr uint8](addr aArr[gOff]))
        cast[ptr uint64](addr sA[aDst + 4])[] = hippoLoadU64(cast[ptr uint8](addr aArr[gOff + 4'i64]))
      else:
        cast[ptr uint64](addr sA[aDst])[] = 0'u64
        cast[ptr uint64](addr sA[aDst + 4])[] = 0'u64

      for pass in 0 ..< 4:
        let passOff = cint(pass * 16)
        if passOff < pLen:
          let lp = passOff + lr
          let xDst = int(lp) * LoraWmmaAStride + int(lc)
          if lp < pLen:
            let gOff = int64(sTok[lp]) * int64(inDim) + int64(col)
            cast[ptr uint64](addr sX[xDst])[] = hippoLoadU64(cast[ptr uint8](addr xArr16[gOff]))
            cast[ptr uint64](addr sX[xDst + 4])[] = hippoLoadU64(cast[ptr uint8](addr xArr16[gOff + 4'i64]))
          else:
            cast[ptr uint64](addr sX[xDst])[] = 0'u64
            cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
      hippoSyncthreads()

      if activeWarp:
        let xTile = int(warpId * 16'i32) * LoraWmmaAStride
        template stepK(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          var fb {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sA[ko], LoraWmmaAStride, lane16)
          wmmaLoadTile16(fb, addr sX[xTile + ko], LoraWmmaAStride, lane16)
          acc = wmmaMmaNative(fb, fa, acc)
        stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kCol = kCol + 64'i32

    if activeWarp:
      wmmaFinalizeAcc(acc)
    if activeWarp and lane16 < rank:
      let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
      let pOff = warpId * 16'i32 + laneHi
      for i in 0 ..< 8:
        let lp = pOff + cint(i * 2)
        if lp < pLen:
          loraAtomicAddF32(addr tmpArr[int64(baseOff + pStart + lp) * int64(rank) + int64(lane16)],
                           hippoWmmaGetF32(acc, i))

  proc moeLoraGroupedTilesProjectBWriteSmallRankF16Kernel(outDelta, tmp, bTBank, countsData, offsetsData, tilesData: pointer,
                                                          outDim, rank, tileBn: cint, scale: cfloat) {.hippoGlobal.} =
    ## Opt #150: Register-tiled small-rank (r <= 16) coalesced 64-bit FP16 GateUp Stage-B (128T x 4 cols = 512 cols/block, 1 barrier).
    var sT {.hippoShared.}: array[LoraGroupTileMax * LoraRegRankMax, cfloat]
    let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
    if tp < 0'i32:
      return
    let e = tp shr 16'i32
    let pStart = tp and 0xFFFF'i32
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[e]
    let pLen = min(tileBn, cnt - pStart)
    if pLen <= 0'i32:
      return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[e]
    let tid = int(threadIdx.x)
    let r = int(rank)
    let outD = int(outDim)
    let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
    let totalT = int(pLen) * r
    let tmpBase = int64(baseOff + pStart) * int64(r)
    var i = tid
    while i < totalT:
      sT[i] = tmpArr[tmpBase + int64(i)]
      i = i + 128
    hippoSyncthreads()

    let oBase = (int(blockIdx.x) * 128 + tid) * 4
    if oBase + 3 >= outD:
      return
    let bT = cast[ptr UncheckedArray[uint16]](bTBank)
    let bExpBase = int64(e) * int64(r) * int64(outD) + int64(oBase)
    var b0 {.noinit.}: array[LoraRegRankMax, cfloat]
    var b1 {.noinit.}: array[LoraRegRankMax, cfloat]
    var b2 {.noinit.}: array[LoraRegRankMax, cfloat]
    var b3 {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      let w64 = hippoLoadU64(cast[ptr uint8](addr bT[bExpBase + int64(k) * int64(outD)]))
      b0[k] = hippoHalfToFloat(uint16(w64 and 0xFFFF'u64))
      b1[k] = hippoHalfToFloat(uint16((w64 shr 16'u64) and 0xFFFF'u64))
      b2[k] = hippoHalfToFloat(uint16((w64 shr 32'u64) and 0xFFFF'u64))
      b3[k] = hippoHalfToFloat(uint16(w64 shr 48'u64))

    let outArr = cast[ptr UncheckedArray[uint16]](outDelta)
    let sc = scale
    for lp in 0 ..< int(pLen):
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      let tOff = lp * r
      for k in 0 ..< r:
        let tv = sT[tOff + k]
        a0 = hippoFmaf(tv, b0[k], a0)
        a1 = hippoFmaf(tv, b1[k], a1)
        a2 = hippoFmaf(tv, b2[k], a2)
        a3 = hippoFmaf(tv, b3[k], a3)
      let idx = int64(baseOff + pStart + cint(lp)) * int64(outD) + int64(oBase)
      cast[ptr uint64](addr outArr[idx])[] = wmmaPackHalf4Dev(sc * a0, sc * a1, sc * a2, sc * a3)

  proc moeLoraDownBTokenOrder256Kernel(dstOut, tmpPair, bTBank, indicesData, weightsData: pointer,
                                       outDim, rank, topK, seqLen, addToDst: cint, scale: cfloat) {.hippoGlobal.} =
    ## Opt #150: Zero-atomic x-major token-order MoE Down Stage-B (4 tokens/block x 256 cols/strip keeps B[:, :, oStrip] L2-resident).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let tok = cint(blockIdx.x) * 4'i32 + warpId
    if tok >= seqLen:
      return
    let oBase = cint(blockIdx.y) * 256'i32 + lane * 8'i32
    if oBase >= outDim:
      return
    let idxArr = cast[ptr UncheckedArray[int32]](indicesData)
    let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)
    let tmpArr = cast[ptr UncheckedArray[cfloat]](tmpPair)
    let bT = cast[ptr UncheckedArray[uint16]](bTBank)
    let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)

    var acc {.noinit.}: array[8, cfloat]
    for j in 0 ..< 8:
      acc[j] = 0.0'f32
    let pairBase = tok * topK
    let r = int(rank)
    let outD = int(outDim)
    for s in 0'i32 ..< topK:
      let fp = pairBase + s
      let e = idxArr[fp]
      let w = scale * wArr[fp]
      let bExpBase = int64(e) * int64(r) * int64(outD) + int64(oBase)
      let tBase = int64(fp) * int64(r)
      var s0 = 0.0'f32; var s1 = 0.0'f32; var s2 = 0.0'f32; var s3 = 0.0'f32
      var s4 = 0.0'f32; var s5 = 0.0'f32; var s6 = 0.0'f32; var s7 = 0.0'f32
      for k in 0 ..< r:
        let tv = tmpArr[tBase + int64(k)]
        let bOff = bExpBase + int64(k) * int64(outD)
        let lo = hippoLoadU64(cast[ptr uint8](addr bT[bOff]))
        let hi = hippoLoadU64(cast[ptr uint8](addr bT[bOff + 4'i64]))
        s0 = hippoFmaf(tv, hippoHalfToFloat(uint16(lo and 0xFFFF'u64)), s0)
        s1 = hippoFmaf(tv, hippoHalfToFloat(uint16((lo shr 16'u64) and 0xFFFF'u64)), s1)
        s2 = hippoFmaf(tv, hippoHalfToFloat(uint16((lo shr 32'u64) and 0xFFFF'u64)), s2)
        s3 = hippoFmaf(tv, hippoHalfToFloat(uint16(lo shr 48'u64)), s3)
        s4 = hippoFmaf(tv, hippoHalfToFloat(uint16(hi and 0xFFFF'u64)), s4)
        s5 = hippoFmaf(tv, hippoHalfToFloat(uint16((hi shr 16'u64) and 0xFFFF'u64)), s5)
        s6 = hippoFmaf(tv, hippoHalfToFloat(uint16((hi shr 32'u64) and 0xFFFF'u64)), s6)
        s7 = hippoFmaf(tv, hippoHalfToFloat(uint16(hi shr 48'u64)), s7)
      acc[0] = hippoFmaf(w, s0, acc[0]); acc[1] = hippoFmaf(w, s1, acc[1])
      acc[2] = hippoFmaf(w, s2, acc[2]); acc[3] = hippoFmaf(w, s3, acc[3])
      acc[4] = hippoFmaf(w, s4, acc[4]); acc[5] = hippoFmaf(w, s5, acc[5])
      acc[6] = hippoFmaf(w, s6, acc[6]); acc[7] = hippoFmaf(w, s7, acc[7])
    let dIdx = int64(tok) * int64(outD) + int64(oBase)
    if addToDst != 0'i32:
      for j in 0 ..< 8:
        dstArr[dIdx + int64(j)] = dstArr[dIdx + int64(j)] + acc[j]
    else:
      when declared(wmmaStoreF32x4Dev):
        wmmaStoreF32x4Dev(addr dstArr[dIdx], acc[0], acc[1], acc[2], acc[3])
        wmmaStoreF32x4Dev(addr dstArr[dIdx + 4'i64], acc[4], acc[5], acc[6], acc[7])
      else:
        for j in 0 ..< 8:
          dstArr[dIdx + int64(j)] = acc[j]

  # mode: 0 = F32 GateUp write, 1 = FP16 GateUp write (128-bit coalesced), 2 = BF16 pairOut add, 3 = F32 atomicAdd dstOut.
  template defineMoeLoraGroupedTilesProjectBWmmaF16Kernel(procName: untyped, epMode: static int) =
    proc procName(dstOut, tmp, bTBank, countsData, offsetsData, tilesData, pairsData, weightsData: pointer,
                  outDim, rank, topK, tileBn: cint, scale: cfloat) {.hippoGlobal.} =
      ## Opt #139: WMMA 64x64 (Bk=32, 128T) CSR Stage-B MoE LoRA GEMM (F32/FP16 GateUp write, BF16 pairOut, or F32 dstOut atomicAdd).
      var sB {.hippoShared16.}: array[64 * LoraWmmaBStride, uint16]
      var sT {.hippoShared16.}: array[64 * LoraWmmaBStride, uint16]
      when epMode == 2 or epMode == 3:
        var sPair {.hippoShared.}: array[64, cint]
        var sW {.hippoShared.}: array[64, cfloat]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32:
        return
      let e = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[e]
      let pLen = min(tileBn, cnt - pStart)
      if pLen <= 0'i32:
        return
      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[e]

      let tid = cint(threadIdx.x)
      when epMode == 2:
        if tid < pLen:
          let p = cast[ptr UncheckedArray[int32]](pairsData)[baseOff + pStart + tid]
          let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
          sPair[tid] = fp
          sW[tid] = scale * cast[ptr UncheckedArray[cfloat]](weightsData)[fp]
      elif epMode == 3:
        if tid < pLen:
          let p = cast[ptr UncheckedArray[int32]](pairsData)[baseOff + pStart + tid]
          let tok = p shr 8'i32
          let fp = tok * topK + (p and 0xFF'i32)
          sPair[tid] = tok
          sW[tid] = scale * cast[ptr UncheckedArray[cfloat]](weightsData)[fp]

      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let oBase = cint(blockIdx.x) * 64'i32
      let lkBase = tid shr 4'i32
      let loBase = (tid and 15'i32) * 4'i32
      let lt = tid shr 3'i32
      let lkt = (tid and 7'i32) * 4'i32
      let alignedO = (outDim and 3'i32) == 0'i32
      let bExpBase = int64(e) * int64(rank) * int64(outDim)
      let bT = cast[ptr UncheckedArray[uint16]](bTBank)
      let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
      let bRowBase = int(warpId * 16'i32 + lane16) * LoraWmmaBStride
      let tRowBase0 = int(lane16) * LoraWmmaBStride
      let tRowBase1 = int(16'i32 + lane16) * LoraWmmaBStride
      let tRowBase2 = int(32'i32 + lane16) * LoraWmmaBStride
      let tRowBase3 = int(48'i32 + lane16) * LoraWmmaBStride
      var acc0 = hippoWmmaZeroF32()
      var acc1 = hippoWmmaZeroF32()
      var acc2 = hippoWmmaZeroF32()
      var acc3 = hippoWmmaZeroF32()

      var kCol = 0'i32
      while kCol < rank:
        let go0 = oBase + loBase
        let fullO4 = alignedO and (go0 + 3'i32 < outDim)
        for pass in 0 ..< 4:
          let lk = lkBase + cint(pass * 8)
          let gk = kCol + lk
          if gk < rank:
            let bOff = bExpBase + int64(gk) * int64(outDim) + int64(go0)
            if fullO4:
              let w64 = hippoLoadU64Aligned(cast[ptr uint8](addr bT[bOff]))
              sB[int(loBase) * LoraWmmaBStride + int(lk)] = uint16(w64 and 0xFFFF'u64)
              sB[int(loBase + 1'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 16'u64) and 0xFFFF'u64)
              sB[int(loBase + 2'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 32'u64) and 0xFFFF'u64)
              sB[int(loBase + 3'i32) * LoraWmmaBStride + int(lk)] = uint16((w64 shr 48'u64) and 0xFFFF'u64)
            else:
              for j in 0'i32 ..< 4'i32:
                sB[int(loBase + j) * LoraWmmaBStride + int(lk)] =
                  if go0 + j < outDim: bT[bOff + int64(j)] else: 0'u16
          else:
            for j in 0'i32 ..< 4'i32:
              sB[int(loBase + j) * LoraWmmaBStride + int(lk)] = 0'u16

        for pass in 0 ..< 4:
          let passOff = cint(pass * 16)
          if passOff < pLen:
            let lp = passOff + lt
            let tDst = int(lp) * LoraWmmaBStride + int(lkt)
            if lp < pLen:
              let tOff = int64(baseOff + pStart + lp) * int64(rank) + int64(kCol + lkt)
              for j in 0'i32 ..< 4'i32:
                sT[tDst + int(j)] =
                  if kCol + lkt + j < rank: hippoFloatToHalf(tmpArr[tOff + int64(j)]) else: 0'u16
            else:
              cast[ptr uint64](addr sT[tDst])[] = 0'u64
        hippoSyncthreads()

        let bTile = int(warpId * 16'i32) * LoraWmmaBStride
        template stepB(ko: static int) =
          var fa {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fa, addr sB[bTile + ko], LoraWmmaBStride, lane16)
          block:
            var fb0 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fb0, addr sT[ko], LoraWmmaBStride, lane16)
            acc0 = wmmaMmaNative(fb0, fa, acc0)
          if pLen > 16'i32:
            var fb1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fb1, addr sT[16 * LoraWmmaBStride + ko], LoraWmmaBStride, lane16)
            acc1 = wmmaMmaNative(fb1, fa, acc1)
          if pLen > 32'i32:
            var fb2 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fb2, addr sT[32 * LoraWmmaBStride + ko], LoraWmmaBStride, lane16)
            acc2 = wmmaMmaNative(fb2, fa, acc2)
          if pLen > 48'i32:
            var fb3 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fb3, addr sT[48 * LoraWmmaBStride + ko], LoraWmmaBStride, lane16)
            acc3 = wmmaMmaNative(fb3, fa, acc3)
        stepB(0)
        if kCol + 16'i32 < rank:
          stepB(16)
        hippoSyncthreads()
        kCol = kCol + 32'i32

      wmmaFinalizeAcc(acc0)
      if pLen > 16'i32: wmmaFinalizeAcc(acc1)
      if pLen > 32'i32: wmmaFinalizeAcc(acc2)
      if pLen > 48'i32: wmmaFinalizeAcc(acc3)
      when epMode == 1:
        if (outDim and 7'i32) == 0'i32 and (oBase + 64'i32) <= outDim:
          const EpStride = 68
          let sEp16 = cast[ptr UncheckedArray[uint16]](addr sB[0])
          let et = tid shr 3'i32
          let ec = (tid and 7'i32) * 8'i32
          let outArr16 = cast[ptr UncheckedArray[uint16]](dstOut)
          template emitF16Coalesced(accVec: untyped, pOff: cint) =
            block:
              let oLocal = warpId * 16'i32 + lane16
              for i in 0 ..< 8:
                let ltE = laneHi + cint(i * 2)
                sEp16[int(ltE) * EpStride + int(oLocal)] = hippoFloatToHalf(scale * hippoWmmaGetF32(accVec, i))
              hippoSyncthreads()
              let lp = pOff + et
              if lp < pLen:
                let idx = int64(baseOff + pStart + lp) * int64(outDim) + int64(oBase + ec)
                let sOff = int(et) * EpStride + int(ec)
                let lo = cast[ptr uint64](addr sEp16[sOff])[]
                let hi = cast[ptr uint64](addr sEp16[sOff + 4])[]
                cast[ptr uint64](addr outArr16[idx])[] = lo
                cast[ptr uint64](addr outArr16[idx + 4'i64])[] = hi
              hippoSyncthreads()
          emitF16Coalesced(acc0, 0'i32)
          if pLen > 16'i32:
            emitF16Coalesced(acc1, 16'i32)
          if pLen > 32'i32:
            emitF16Coalesced(acc2, 32'i32)
          if pLen > 48'i32:
            emitF16Coalesced(acc3, 48'i32)
          return

      let oOut = oBase + warpId * 16'i32 + lane16
      if oOut < outDim:
        template emitTile(accVec: untyped, pOff: cint) =
          for i in 0 ..< 8:
            let lp = pOff + laneHi + cint(i * 2)
            if lp < pLen:
              when epMode == 2:
                let pairArr = cast[ptr UncheckedArray[uint16]](dstOut)
                let idx = int64(sPair[lp]) * int64(outDim) + int64(oOut)
                let cur = cast[cfloat](uint32(pairArr[idx]) shl 16'u32)
                let nv = hippoFmaf(sW[lp], hippoWmmaGetF32(accVec, i), cur)
                let u = cast[uint32](nv)
                pairArr[idx] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
              elif epMode == 3:
                let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)
                loraAtomicAddF32(addr dstArr[int64(sPair[lp]) * int64(outDim) + int64(oOut)],
                                 sW[lp] * hippoWmmaGetF32(accVec, i))
              elif epMode == 1:
                let outArr16 = cast[ptr UncheckedArray[uint16]](dstOut)
                outArr16[int64(baseOff + pStart + lp) * int64(outDim) + int64(oOut)] =
                  hippoFloatToHalf(scale * hippoWmmaGetF32(accVec, i))
              else:
                let outArr = cast[ptr UncheckedArray[cfloat]](dstOut)
                outArr[int64(baseOff + pStart + lp) * int64(outDim) + int64(oOut)] = scale * hippoWmmaGetF32(accVec, i)
        emitTile(acc0, 0'i32)
        if pLen > 16'i32:
          emitTile(acc1, 16'i32)
        if pLen > 32'i32:
          emitTile(acc2, 32'i32)
        if pLen > 48'i32:
          emitTile(acc3, 48'i32)

  defineMoeLoraGroupedTilesProjectBWmmaF16Kernel(moeLoraGroupedTilesProjectBWriteWmmaF16Kernel, 0)
  defineMoeLoraGroupedTilesProjectBWmmaF16Kernel(moeLoraGroupedTilesProjectBWriteF16OutWmmaF16Kernel, 1)
  defineMoeLoraGroupedTilesProjectBWmmaF16Kernel(moeLoraGroupedTilesDownBPairAddBf16WmmaF16Kernel, 2)
  defineMoeLoraGroupedTilesProjectBWmmaF16Kernel(moeLoraGroupedTilesDownBAddWmmaF16Kernel, 3)

proc moeLoraGateUpGroupedTilesFusedF16Kernel(
    outDelta, x, aBank, bTBank, countsData, offsetsData, tilesData, pairsData: pointer,
    inDim, outDim, rank, tileBn, xIsFp16, outIsFp16: cint, scale: cfloat) {.hippoGlobal.} =
  ## Opt #205: Single-launch fused A+B Gate+Up CSR-tile LoRA for sparse prefill (r<=16, tileBn<=32, outDim<=1024, 0 global tmp).
  var sTok {.hippoShared.}: array[32, cint]
  var sTmp {.hippoShared.}: array[32 * 16, cfloat]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let warpsPerBlock = int(blockDim.x) div GpuWarpSize
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let inD = int(inDim)
  let outD = int(outDim)
  let r = int(rank)

  if tid < pLen:
    let p = cast[ptr UncheckedArray[int32]](pairsData)[baseOff + pStart + tid]
    sTok[tid] = cint(p shr 8'i32)
  hippoSyncthreads()

  let n4 = inD shr 2
  var kPass = 0
  while kPass < r:
    let k = kPass + warpId
    let validK = k < r
    let aOffBytes = (int64(e) * int64(r) + int64(if validK: k else: 0)) * int64(inD) * int64(sizeof(uint16))
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
    var ltBase = 0
    while ltBase < pLen:
      let mLen = min(4, pLen - ltBase)
      let r0 = int(sTok[ltBase])
      let r1 = if mLen > 1: int(sTok[ltBase + 1]) else: 0
      let r2 = if mLen > 2: int(sTok[ltBase + 2]) else: 0
      let r3 = if mLen > 3: int(sTok[ltBase + 3]) else: 0
      var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32
      if validK:
        var i = lane
        while i < n4:
          let off = i shl 2
          when declared(hippoLoadU64):
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
            let p23 = uint32(p64 shr 32'u64)
          else:
            let p01 = hippoLoadU32(addr aRowU8[off * 2])
            let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
          let a1 = hippoHalfToFloat(uint16(p01 shr 16))
          let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
          let a3 = hippoHalfToFloat(uint16(p23 shr 16))
          template dotRow(tokIdx: int, accV: var cfloat) =
            if xIsFp16 != 0'i32:
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(tokIdx) * int64(inD) * int64(sizeof(uint16))))
              when declared(hippoLoadU64):
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                let x01 = uint32(x64 and 0xFFFF_FFFF'u64)
                let x23 = uint32(x64 shr 32'u64)
              else:
                let x01 = hippoLoadU32(addr xRowU8[off * 2])
                let x23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
              accV = hippoFmaf(hippoHalfToFloat(uint16(x01 and 0xFFFF'u32)), a0,
                     hippoFmaf(hippoHalfToFloat(uint16(x01 shr 16)), a1,
                     hippoFmaf(hippoHalfToFloat(uint16(x23 and 0xFFFF'u32)), a2,
                     hippoFmaf(hippoHalfToFloat(uint16(x23 shr 16)), a3, accV))))
            else:
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(tokIdx) * int64(inD) * int64(sizeof(cfloat))))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              accV = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, accV))))
          dotRow(r0, acc0)
          if mLen > 1: dotRow(r1, acc1)
          if mLen > 2: dotRow(r2, acc2)
          if mLen > 3: dotRow(r3, acc3)
          i = i + GpuWarpSize
      template commitAcc(mIdx: int, accV: var cfloat) =
        when HippoRuntime in ["HIP", "CUDA"]:
          if validK:
            accV = warpReduceSum(accV)
            if lane == 0:
              sTmp[(ltBase + mIdx) * r + k] = accV
        else:
          sWarp[tid] = accV
          hippoSyncthreads()
          var stride = GpuWarpSize shr 1
          while stride > 0:
            if lane < stride:
              sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
            hippoSyncthreads()
            stride = stride shr 1
          if lane == 0 and validK:
            sTmp[(ltBase + mIdx) * r + k] = sWarp[tid]
          hippoSyncthreads()
      commitAcc(0, acc0)
      if mLen > 1: commitAcc(1, acc1)
      if mLen > 2: commitAcc(2, acc2)
      if mLen > 3: commitAcc(3, acc3)
      ltBase = ltBase + 4
    kPass = kPass + warpsPerBlock
  hippoSyncthreads()

  let o4 = tid * 4
  if o4 + 3 >= outD:
    return
  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  let outArr16 = cast[ptr UncheckedArray[uint16]](outDelta)
  let outArr32 = cast[ptr UncheckedArray[cfloat]](outDelta)

  var ltBase = 0
  while ltBase < pLen:
    let mLen = min(4, pLen - ltBase)
    var y00 = 0.0'f32; var y01 = 0.0'f32; var y02 = 0.0'f32; var y03 = 0.0'f32
    var y10 = 0.0'f32; var y11 = 0.0'f32; var y12 = 0.0'f32; var y13 = 0.0'f32
    var y20 = 0.0'f32; var y21 = 0.0'f32; var y22 = 0.0'f32; var y23 = 0.0'f32
    var y30 = 0.0'f32; var y31 = 0.0'f32; var y32 = 0.0'f32; var y33 = 0.0'f32
    for k in 0 ..< r:
      var b0, b1, b2, b3: cfloat
      when declared(hippoLoadU64):
        let pk = hippoLoadU64(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
        b0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
        b1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
        b2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
        b3 = hippoHalfToFloat(uint16(pk shr 48'u64))
      else:
        let bT = cast[ptr UncheckedArray[uint16]](bTU8)
        let bo = k * outD + o4
        b0 = hippoHalfToFloat(bT[bo]); b1 = hippoHalfToFloat(bT[bo + 1])
        b2 = hippoHalfToFloat(bT[bo + 2]); b3 = hippoHalfToFloat(bT[bo + 3])
      let t0 = sTmp[ltBase * r + k]
      y00 = hippoFmaf(t0, b0, y00); y01 = hippoFmaf(t0, b1, y01); y02 = hippoFmaf(t0, b2, y02); y03 = hippoFmaf(t0, b3, y03)
      if mLen > 1:
        let t1 = sTmp[(ltBase + 1) * r + k]
        y10 = hippoFmaf(t1, b0, y10); y11 = hippoFmaf(t1, b1, y11); y12 = hippoFmaf(t1, b2, y12); y13 = hippoFmaf(t1, b3, y13)
      if mLen > 2:
        let t2 = sTmp[(ltBase + 2) * r + k]
        y20 = hippoFmaf(t2, b0, y20); y21 = hippoFmaf(t2, b1, y21); y22 = hippoFmaf(t2, b2, y22); y23 = hippoFmaf(t2, b3, y23)
      if mLen > 3:
        let t3 = sTmp[(ltBase + 3) * r + k]
        y30 = hippoFmaf(t3, b0, y30); y31 = hippoFmaf(t3, b1, y31); y32 = hippoFmaf(t3, b2, y32); y33 = hippoFmaf(t3, b3, y33)
    template storeOut4(mIdx: int, v0, v1, v2, v3: cfloat) =
      let dstOff = int64(baseOff + pStart + ltBase + mIdx) * int64(outD) + int64(o4)
      let s0 = scale * v0; let s1 = scale * v1; let s2 = scale * v2; let s3 = scale * v3
      if outIsFp16 != 0'i32:
        let pkO = uint64(hippoFloatToHalf(s0)) or (uint64(hippoFloatToHalf(s1)) shl 16'u64) or
                  (uint64(hippoFloatToHalf(s2)) shl 32'u64) or (uint64(hippoFloatToHalf(s3)) shl 48'u64)
        cast[ptr uint64](addr outArr16[dstOff])[] = pkO
      else:
        when HippoRuntime in ["HIP", "CUDA"]:
          cast[ptr uint64](addr outArr32[dstOff])[] =
            uint64(cast[uint32](s0)) or (uint64(cast[uint32](s1)) shl 32'u64)
          cast[ptr uint64](addr outArr32[dstOff + 2'i64])[] =
            uint64(cast[uint32](s2)) or (uint64(cast[uint32](s3)) shl 32'u64)
        else:
          outArr32[dstOff] = s0; outArr32[dstOff + 1'i64] = s1
          outArr32[dstOff + 2'i64] = s2; outArr32[dstOff + 3'i64] = s3
    storeOut4(0, y00, y01, y02, y03)
    if mLen > 1: storeOut4(1, y10, y11, y12, y13)
    if mLen > 2: storeOut4(2, y20, y21, y22, y23)
    if mLen > 3: storeOut4(3, y30, y31, y32, y33)
    ltBase = ltBase + 4

proc moeLoraDownGroupedTilesFusedPairAddBf16Kernel(
    pairOut, interBuf, aBank, bTBank, countsData, offsetsData, tilesData, pairsData, weightsData: pointer,
    inDim, outDim, rank, topK, tileBn, interIsFp16: cint, scale: cfloat) {.hippoGlobal.} =
  ## Opt #205: Single-launch fused A+B Down CSR-tile LoRA + coalesced 64-bit BF16 pairOut add for sparse prefill (r<=16, tileBn<=32, outDim<=2048).
  var sPair {.hippoShared.}: array[32, cint]
  var sW {.hippoShared.}: array[32, cfloat]
  var sTmp {.hippoShared.}: array[32 * 16, cfloat]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let warpsPerBlock = int(blockDim.x) div GpuWarpSize
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let inD = int(inDim)
  let outD = int(outDim)
  let r = int(rank)
  let tk = int(topK)

  if tid < pLen:
    let p = cast[ptr UncheckedArray[int32]](pairsData)[baseOff + pStart + tid]
    let fp = int(p shr 8'i32) * tk + int(p and 0xFF'i32)
    sPair[tid] = cint(fp)
    sW[tid] = scale * cast[ptr UncheckedArray[cfloat]](weightsData)[fp]

  let n4 = inD shr 2
  var kPass = 0
  while kPass < r:
    let k = kPass + warpId
    let validK = k < r
    let aOffBytes = (int64(e) * int64(r) + int64(if validK: k else: 0)) * int64(inD) * int64(sizeof(uint16))
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
    var ltBase = 0
    while ltBase < pLen:
      let mLen = min(4, pLen - ltBase)
      let r0 = baseOff + pStart + ltBase
      let r1 = r0 + 1; let r2 = r0 + 2; let r3 = r0 + 3
      var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32
      if validK:
        var i = lane
        while i < n4:
          let off = i shl 2
          when declared(hippoLoadU64):
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
            let p23 = uint32(p64 shr 32'u64)
          else:
            let p01 = hippoLoadU32(addr aRowU8[off * 2])
            let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
          let a1 = hippoHalfToFloat(uint16(p01 shr 16))
          let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
          let a3 = hippoHalfToFloat(uint16(p23 shr 16))
          template dotRow(rowIdx: int, accV: var cfloat) =
            if interIsFp16 != 0'i32:
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](interBuf) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              when declared(hippoLoadU64):
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                let x01 = uint32(x64 and 0xFFFF_FFFF'u64)
                let x23 = uint32(x64 shr 32'u64)
              else:
                let x01 = hippoLoadU32(addr xRowU8[off * 2])
                let x23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
              accV = hippoFmaf(hippoHalfToFloat(uint16(x01 and 0xFFFF'u32)), a0,
                     hippoFmaf(hippoHalfToFloat(uint16(x01 shr 16)), a1,
                     hippoFmaf(hippoHalfToFloat(uint16(x23 and 0xFFFF'u32)), a2,
                     hippoFmaf(hippoHalfToFloat(uint16(x23 shr 16)), a3, accV))))
            else:
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](interBuf) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              accV = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, accV))))
          dotRow(r0, acc0)
          if mLen > 1: dotRow(r1, acc1)
          if mLen > 2: dotRow(r2, acc2)
          if mLen > 3: dotRow(r3, acc3)
          i = i + GpuWarpSize
      template commitAcc(mIdx: int, accV: var cfloat) =
        when HippoRuntime in ["HIP", "CUDA"]:
          if validK:
            accV = warpReduceSum(accV)
            if lane == 0:
              sTmp[(ltBase + mIdx) * r + k] = accV
        else:
          sWarp[tid] = accV
          hippoSyncthreads()
          var stride = GpuWarpSize shr 1
          while stride > 0:
            if lane < stride:
              sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
            hippoSyncthreads()
            stride = stride shr 1
          if lane == 0 and validK:
            sTmp[(ltBase + mIdx) * r + k] = sWarp[tid]
          hippoSyncthreads()
      commitAcc(0, acc0)
      if mLen > 1: commitAcc(1, acc1)
      if mLen > 2: commitAcc(2, acc2)
      if mLen > 3: commitAcc(3, acc3)
      ltBase = ltBase + 4
    kPass = kPass + warpsPerBlock
  hippoSyncthreads()

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  let pairArr = cast[ptr UncheckedArray[uint16]](pairOut)

  var colPass = 0
  while colPass < 2:
    let o4 = colPass * 1024 + tid * 4
    if o4 + 3 < outD:
      var ltBase = 0
      while ltBase < pLen:
        let mLen = min(4, pLen - ltBase)
        var y00 = 0.0'f32; var y01 = 0.0'f32; var y02 = 0.0'f32; var y03 = 0.0'f32
        var y10 = 0.0'f32; var y11 = 0.0'f32; var y12 = 0.0'f32; var y13 = 0.0'f32
        var y20 = 0.0'f32; var y21 = 0.0'f32; var y22 = 0.0'f32; var y23 = 0.0'f32
        var y30 = 0.0'f32; var y31 = 0.0'f32; var y32 = 0.0'f32; var y33 = 0.0'f32
        for k in 0 ..< r:
          var b0, b1, b2, b3: cfloat
          when declared(hippoLoadU64):
            let pk = hippoLoadU64(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
            b0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
            b1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
            b2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
            b3 = hippoHalfToFloat(uint16(pk shr 48'u64))
          else:
            let bT = cast[ptr UncheckedArray[uint16]](bTU8)
            let bo = k * outD + o4
            b0 = hippoHalfToFloat(bT[bo]); b1 = hippoHalfToFloat(bT[bo + 1])
            b2 = hippoHalfToFloat(bT[bo + 2]); b3 = hippoHalfToFloat(bT[bo + 3])
          let t0 = sTmp[ltBase * r + k]
          y00 = hippoFmaf(t0, b0, y00); y01 = hippoFmaf(t0, b1, y01); y02 = hippoFmaf(t0, b2, y02); y03 = hippoFmaf(t0, b3, y03)
          if mLen > 1:
            let t1 = sTmp[(ltBase + 1) * r + k]
            y10 = hippoFmaf(t1, b0, y10); y11 = hippoFmaf(t1, b1, y11); y12 = hippoFmaf(t1, b2, y12); y13 = hippoFmaf(t1, b3, y13)
          if mLen > 2:
            let t2 = sTmp[(ltBase + 2) * r + k]
            y20 = hippoFmaf(t2, b0, y20); y21 = hippoFmaf(t2, b1, y21); y22 = hippoFmaf(t2, b2, y22); y23 = hippoFmaf(t2, b3, y23)
          if mLen > 3:
            let t3 = sTmp[(ltBase + 3) * r + k]
            y30 = hippoFmaf(t3, b0, y30); y31 = hippoFmaf(t3, b1, y31); y32 = hippoFmaf(t3, b2, y32); y33 = hippoFmaf(t3, b3, y33)
        template addPairBf16_4(mIdx: int, v0, v1, v2, v3: cfloat) =
          let lt = ltBase + mIdx
          let wv = sW[lt]
          let idx = int64(sPair[lt]) * int64(outD) + int64(o4)
          let old64 = cast[ptr uint64](addr pairArr[idx])[]
          template add1(u16: uint16, d: cfloat): uint16 =
            let cur = cast[cfloat](uint32(u16) shl 16'u32)
            let nv = hippoFmaf(wv, d, cur)
            let u = cast[uint32](nv)
            uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
          let n0 = add1(uint16(old64 and 0xFFFF'u64), v0)
          let n1 = add1(uint16((old64 shr 16'u64) and 0xFFFF'u64), v1)
          let n2 = add1(uint16((old64 shr 32'u64) and 0xFFFF'u64), v2)
          let n3 = add1(uint16(old64 shr 48'u64), v3)
          cast[ptr uint64](addr pairArr[idx])[] =
            uint64(n0) or (uint64(n1) shl 16'u64) or (uint64(n2) shl 32'u64) or (uint64(n3) shl 48'u64)
        addPairBf16_4(0, y00, y01, y02, y03)
        if mLen > 1: addPairBf16_4(1, y10, y11, y12, y13)
        if mLen > 2: addPairBf16_4(2, y20, y21, y22, y23)
        if mLen > 3: addPairBf16_4(3, y30, y31, y32, y33)
        ltBase = ltBase + 4
    colPass = colPass + 1

proc moeLoraGateUpFusedVec4CsrF16Kernel(outDelta, x, aBank, bTBank, pairsData, indices: pointer,
                                        inDim, outDim, rank, topK, totalPairs, xIsFp16, outIsFp16: cint,
                                        scale: cfloat) {.hippoGlobal.} =
  ## Opt #206: Pair-parallel 1-launch fused A+B CSR Gate+Up routed-MoE LoRA (zero empty tiles, 64B smem, FP16/F32 x & out).
  var sTmp {.hippoShared.}: array[16, cfloat]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let pos = int(blockIdx.y)
  if pos >= int(totalPairs):
    return
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let inD = int(inDim)
  let outD = int(outDim)
  let r = int(rank)
  let p = cast[ptr UncheckedArray[int32]](pairsData)[pos]
  let tok = int(p shr 8'i32)
  let slot = int(p and 0xFF'i32)
  let e = int(cast[ptr UncheckedArray[int32]](indices)[tok * int(topK) + slot])
  let n4 = inD shr 2

  var kPass = 0
  while kPass < r:
    let k = kPass + warpId
    var acc = 0.0'f32
    if k < r:
      let aOffBytes = (int64(e) * int64(r) + int64(k)) * int64(inD) * int64(sizeof(uint16))
      let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
      var i = lane
      if xIsFp16 != 0'i32:
        let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(tok) * int64(inD) * int64(sizeof(uint16))))
        while i < n4:
          let off = i shl 2
          when declared(hippoLoadU64):
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
            when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev):
              acc = wmmaFdot2Dev(uint32(p64 and 0xFFFF_FFFF'u64), uint32(x64 and 0xFFFF_FFFF'u64),
                    wmmaFdot2Dev(uint32(p64 shr 32'u64), uint32(x64 shr 32'u64), acc))
            elif HippoRuntime == "CUDA" and HasWmma16 and declared(wmmaHalf4DotF32Dev):
              let a0 = hippoHalfToFloat(uint16(p64 and 0xFFFF'u64))
              let a1 = hippoHalfToFloat(uint16((p64 shr 16'u64) and 0xFFFF'u64))
              let a2 = hippoHalfToFloat(uint16((p64 shr 32'u64) and 0xFFFF'u64))
              let a3 = hippoHalfToFloat(uint16(p64 shr 48'u64))
              acc = wmmaHalf4DotF32Dev(x64, a0, a1, a2, a3, acc)
            else:
              acc = hippoFmaf(hippoHalfToFloat(uint16(x64 and 0xFFFF'u64)), hippoHalfToFloat(uint16(p64 and 0xFFFF'u64)),
                    hippoFmaf(hippoHalfToFloat(uint16((x64 shr 16'u64) and 0xFFFF'u64)), hippoHalfToFloat(uint16((p64 shr 16'u64) and 0xFFFF'u64)),
                    hippoFmaf(hippoHalfToFloat(uint16((x64 shr 32'u64) and 0xFFFF'u64)), hippoHalfToFloat(uint16((p64 shr 32'u64) and 0xFFFF'u64)),
                    hippoFmaf(hippoHalfToFloat(uint16(x64 shr 48'u64)), hippoHalfToFloat(uint16(p64 shr 48'u64)), acc))))
          else:
            let x16 = cast[ptr UncheckedArray[uint16]](xRowU8)
            let a16 = cast[ptr UncheckedArray[uint16]](aRowU8)
            acc = hippoFmaf(hippoHalfToFloat(x16[off]), hippoHalfToFloat(a16[off]),
                  hippoFmaf(hippoHalfToFloat(x16[off + 1]), hippoHalfToFloat(a16[off + 1]),
                  hippoFmaf(hippoHalfToFloat(x16[off + 2]), hippoHalfToFloat(a16[off + 2]),
                  hippoFmaf(hippoHalfToFloat(x16[off + 3]), hippoHalfToFloat(a16[off + 3]), acc))))
          i = i + GpuWarpSize
      else:
        let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(tok) * int64(inD) * int64(sizeof(cfloat))))
        while i < n4:
          let off = i shl 2
          var x0, x1, x2, x3: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
          else:
            x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
          when declared(hippoLoadU64):
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let a0 = hippoHalfToFloat(uint16(p64 and 0xFFFF'u64))
            let a1 = hippoHalfToFloat(uint16((p64 shr 16'u64) and 0xFFFF'u64))
            let a2 = hippoHalfToFloat(uint16((p64 shr 32'u64) and 0xFFFF'u64))
            let a3 = hippoHalfToFloat(uint16(p64 shr 48'u64))
          else:
            let a16 = cast[ptr UncheckedArray[uint16]](aRowU8)
            let a0 = hippoHalfToFloat(a16[off]); let a1 = hippoHalfToFloat(a16[off + 1])
            let a2 = hippoHalfToFloat(a16[off + 2]); let a3 = hippoHalfToFloat(a16[off + 3])
          acc = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc))))
          i = i + GpuWarpSize
    when HippoRuntime in ["HIP", "CUDA"]:
      if k < r:
        acc = warpReduceSum(acc)
        if lane == 0:
          sTmp[k] = acc
    else:
      sWarp[tid] = acc
      hippoSyncthreads()
      var stride = GpuWarpSize shr 1
      while stride > 0:
        if lane < stride:
          sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
        hippoSyncthreads()
        stride = stride shr 1
      if lane == 0 and k < r:
        sTmp[k] = sWarp[tid]
      hippoSyncthreads()
    kPass = kPass + GpuWarpsPerBlock
  hippoSyncthreads()

  let o4 = tid * 4
  if o4 + 3 >= outD:
    return
  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
  for k in 0 ..< r:
    let tv = sTmp[k]
    when declared(hippoLoadU64):
      let pk = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      a0 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
      a1 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
      a2 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
      a3 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)
    else:
      let bT = cast[ptr UncheckedArray[uint16]](bTU8)
      let bo = k * outD + o4
      a0 = hippoFmaf(tv, hippoHalfToFloat(bT[bo]), a0)
      a1 = hippoFmaf(tv, hippoHalfToFloat(bT[bo + 1]), a1)
      a2 = hippoFmaf(tv, hippoHalfToFloat(bT[bo + 2]), a2)
      a3 = hippoFmaf(tv, hippoHalfToFloat(bT[bo + 3]), a3)
  let dstOff = int64(pos) * int64(outD) + int64(o4)
  if outIsFp16 != 0'i32:
    let outArr16 = cast[ptr UncheckedArray[uint16]](outDelta)
    when HasWmma16 and declared(wmmaPackHalf4Dev):
      cast[ptr uint64](addr outArr16[dstOff])[] = wmmaPackHalf4Dev(scale * a0, scale * a1, scale * a2, scale * a3)
    else:
      outArr16[dstOff] = hippoFloatToHalf(scale * a0)
      outArr16[dstOff + 1'i64] = hippoFloatToHalf(scale * a1)
      outArr16[dstOff + 2'i64] = hippoFloatToHalf(scale * a2)
      outArr16[dstOff + 3'i64] = hippoFloatToHalf(scale * a3)
  else:
    let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)
    when declared(wmmaStoreF32x4Dev):
      wmmaStoreF32x4Dev(addr outArr[dstOff], scale * a0, scale * a1, scale * a2, scale * a3)
    else:
      outArr[dstOff] = scale * a0; outArr[dstOff + 1'i64] = scale * a1
      outArr[dstOff + 2'i64] = scale * a2; outArr[dstOff + 3'i64] = scale * a3

proc moeLoraProjectACsrToPairF16Kernel(tmpPair, interBuf, aBank, pairsData, indices: pointer,
                                       inDim, rank, topK, totalPairs, xIsFp16: cint) {.hippoGlobal.} =
  ## Opt #206: Pair-parallel CSR-inter -> pair-ordered tmp Stage-A for sparse MoE Down LoRA (zero empty tiles).
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let pos = int(blockIdx.y)
  if pos >= int(totalPairs):
    return
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let r = int(rank)
  let inD = int(inDim)
  let p = cast[ptr UncheckedArray[int32]](pairsData)[pos]
  let fp = int(p shr 8'i32) * int(topK) + int(p and 0xFF'i32)
  let e = int(cast[ptr UncheckedArray[int32]](indices)[fp])
  var acc = 0.0'f32
  if k < r:
    let aOffBytes = (int64(e) * int64(r) + int64(k)) * int64(inD) * int64(sizeof(uint16))
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
    let n4 = inD shr 2
    var i = lane
    if xIsFp16 != 0'i32:
      let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](interBuf) + uint(int64(pos) * int64(inD) * int64(sizeof(uint16))))
      while i < n4:
        let off = i shl 2
        when declared(hippoLoadU64):
          let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
          let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
          when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev):
            acc = wmmaFdot2Dev(uint32(p64 and 0xFFFF_FFFF'u64), uint32(x64 and 0xFFFF_FFFF'u64),
                  wmmaFdot2Dev(uint32(p64 shr 32'u64), uint32(x64 shr 32'u64), acc))
          elif HippoRuntime == "CUDA" and HasWmma16 and declared(wmmaHalf4DotF32Dev):
            let a0 = hippoHalfToFloat(uint16(p64 and 0xFFFF'u64))
            let a1 = hippoHalfToFloat(uint16((p64 shr 16'u64) and 0xFFFF'u64))
            let a2 = hippoHalfToFloat(uint16((p64 shr 32'u64) and 0xFFFF'u64))
            let a3 = hippoHalfToFloat(uint16(p64 shr 48'u64))
            acc = wmmaHalf4DotF32Dev(x64, a0, a1, a2, a3, acc)
          else:
            acc = hippoFmaf(hippoHalfToFloat(uint16(x64 and 0xFFFF'u64)), hippoHalfToFloat(uint16(p64 and 0xFFFF'u64)),
                  hippoFmaf(hippoHalfToFloat(uint16((x64 shr 16'u64) and 0xFFFF'u64)), hippoHalfToFloat(uint16((p64 shr 16'u64) and 0xFFFF'u64)),
                  hippoFmaf(hippoHalfToFloat(uint16((x64 shr 32'u64) and 0xFFFF'u64)), hippoHalfToFloat(uint16((p64 shr 32'u64) and 0xFFFF'u64)),
                  hippoFmaf(hippoHalfToFloat(uint16(x64 shr 48'u64)), hippoHalfToFloat(uint16(p64 shr 48'u64)), acc))))
        else:
          let x16 = cast[ptr UncheckedArray[uint16]](xRowU8)
          let a16 = cast[ptr UncheckedArray[uint16]](aRowU8)
          acc = hippoFmaf(hippoHalfToFloat(x16[off]), hippoHalfToFloat(a16[off]),
                hippoFmaf(hippoHalfToFloat(x16[off + 1]), hippoHalfToFloat(a16[off + 1]),
                hippoFmaf(hippoHalfToFloat(x16[off + 2]), hippoHalfToFloat(a16[off + 2]),
                hippoFmaf(hippoHalfToFloat(x16[off + 3]), hippoHalfToFloat(a16[off + 3]), acc))))
        i = i + GpuWarpSize
    else:
      let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](interBuf) + uint(int64(pos) * int64(inD) * int64(sizeof(cfloat))))
      while i < n4:
        let off = i shl 2
        var x0, x1, x2, x3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
        else:
          x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
        when declared(hippoLoadU64):
          let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
          let a0 = hippoHalfToFloat(uint16(p64 and 0xFFFF'u64))
          let a1 = hippoHalfToFloat(uint16((p64 shr 16'u64) and 0xFFFF'u64))
          let a2 = hippoHalfToFloat(uint16((p64 shr 32'u64) and 0xFFFF'u64))
          let a3 = hippoHalfToFloat(uint16(p64 shr 48'u64))
        else:
          let a16 = cast[ptr UncheckedArray[uint16]](aRowU8)
          let a0 = hippoHalfToFloat(a16[off]); let a1 = hippoHalfToFloat(a16[off + 1])
          let a2 = hippoHalfToFloat(a16[off + 2]); let a3 = hippoHalfToFloat(a16[off + 3])
        acc = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc))))
        i = i + GpuWarpSize
  when HippoRuntime in ["HIP", "CUDA"]:
    if k < r:
      acc = warpReduceSum(acc)
      if lane == 0:
        cast[ptr UncheckedArray[cfloat]](tmpPair)[int64(fp) * int64(r) + int64(k)] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < r:
      cast[ptr UncheckedArray[cfloat]](tmpPair)[int64(fp) * int64(r) + int64(k)] = sWarp[tid]

proc gpuMoeLoraGateUpDeltaGroupedTiles*(outDelta, tmp, x, aBank, bTBank,
                                        counts, offsets, tiles, pairs: pointer,
                                        inDim, outDim, rank, tileBn, maxTiles: int,
                                        scale: float32, xIsFp16 = false,
                                        outIsFp16 = false, totalPairs = 0,
                                        indices: pointer = nil, topK = 0,
                                        stream: HippoStream = nil) =
  ## Compute CSR-ordered routed-MoE Gate+Up LoRA deltas outDelta[pos, outDim] (F32 or FP16) using expert-grouped tiles.
  if rank <= 0 or maxTiles <= 0 or tileBn <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = x; var aP = aBank; var bTP = bTBank
  var cP = counts; var oP = offsets; var tP = tiles; var pP = pairs; var outP = outDelta
  var wNil: pointer = nil
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkZero = 0'i32
  var bnC = cint(tileBn); var f16C = cint(if xIsFp16: 1 else: 0); var outF16C = cint(if outIsFp16: 1 else: 0)
  var csrC = 0'i32; var pairOrdZero = 0'i32
  var scC = cfloat(scale)
  when HasWmma16:
    if gpuSupportsWmma16() and tileBn <= 64:
      let useSparseProjA = totalPairs > 0 and totalPairs < 4 * maxTiles
      if useSparseProjA:
        if indices != nil and topK > 0 and rank <= 16 and (inDim and 3) == 0 and (outDim and 3) == 0 and outDim <= GpuBlockSize * 4:
          var idxP = indices; var tkC = cint(topK); var tpC = cint(totalPairs)
          hippoLaunchKernel(moeLoraGateUpFusedVec4CsrF16Kernel,
                            gridDim = newDim3(1'u32, totalPairs.uint32),
                            blockDim = blk,
                            stream = stream,
                            args = hippoArgs(outP, xP, aP, bTP, pP, idxP, inC, outC, rC, tkC, tpC, f16C, outF16C, scC))
          return
        if rank <= 16 and tileBn <= 32 and (inDim and 3) == 0 and (outDim and 3) == 0 and outDim <= 1024:
          hippoLaunchKernel(moeLoraGateUpGroupedTilesFusedF16Kernel,
                            gridDim = newDim3(1'u32, maxTiles.uint32),
                            blockDim = blk,
                            stream = stream,
                            args = hippoArgs(outP, xP, aP, bTP, cP, oP, tP, pP, inC, outC, rC, bnC, f16C, outF16C, scC))
          return
        hippoLaunchKernel(moeLoraGroupedTilesProjectAF16Kernel,
                          gridDim = newDim3(gridAX, maxTiles.uint32),
                          blockDim = blk,
                          stream = stream,
                          args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC))
      elif xIsFp16 and rank <= 16 and totalPairs >= 1024 and inDim >= 1024 and (inDim and 63) == 0:
        let kSplits = if inDim >= 2048: 4 else: 2
        var kChunkC = cint(((inDim div kSplits + 63) div 64) * 64)
        let effSplits = (inDim + int(kChunkC) - 1) div int(kChunkC)
        hippoMemsetAsync(tmpP, 0, totalPairs * rank * sizeof(float32), stream)
        hippoLaunchKernel(moeLoraGroupedTilesProjectAKSplitWmmaF16Kernel,
                          gridDim = newDim3(maxTiles.uint32, effSplits.uint32),
                          blockDim = newDim3(128'u32),
                          stream = stream,
                          args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, kChunkC))
      else:
        hippoLaunchKernel(moeLoraGroupedTilesProjectAWmmaF16Kernel,
                          gridDim = newDim3(uint32((rank + 15) div 16), maxTiles.uint32),
                          blockDim = newDim3(128'u32),
                          stream = stream,
                          args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC, pairOrdZero, tkZero))
      if outIsFp16 and rank <= LoraRegRankMax and (outDim and 3) == 0:
        hippoLaunchKernel(moeLoraGroupedTilesProjectBWriteSmallRankF16Kernel,
                          gridDim = newDim3(uint32((outDim + 511) div 512), maxTiles.uint32),
                          blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(outP, tmpP, bTP, cP, oP, tP, outC, rC, bnC, scC))
        return
      let gB = newDim3(uint32((outDim + 63) div 64), maxTiles.uint32)
      if outIsFp16:
        hippoLaunchKernel(moeLoraGroupedTilesProjectBWriteF16OutWmmaF16Kernel,
                          gridDim = gB, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(outP, tmpP, bTP, cP, oP, tP, pP, wNil, outC, rC, tkZero, bnC, scC))
      else:
        hippoLaunchKernel(moeLoraGroupedTilesProjectBWriteWmmaF16Kernel,
                          gridDim = gB, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(outP, tmpP, bTP, cP, oP, tP, pP, wNil, outC, rC, tkZero, bnC, scC))
      return
  hippoLaunchKernel(moeLoraGroupedTilesProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC))
  hippoLaunchKernel(moeLoraGroupedTilesProjectBWriteF16Kernel,
                    gridDim = newDim3(gridBX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(outP, tmpP, bTP, cP, oP, tP, outC, rC, bnC, outF16C, scC))

proc gpuMoeLoraDownAddPairsGroupedTiles*(pairOut, tmp, interBuf, aBank, bTBank,
                                         counts, offsets, tiles, pairs, weights: pointer,
                                         inDim, outDim, rank, topK, tileBn, maxTiles: int,
                                         scale: float32, interIsFp16 = true,
                                         totalPairs = 0,
                                         stream: HippoStream = nil) =
  ## Zero-atomic add of weighted routed-MoE Down LoRA deltas into BF16 pairOut[tok*topK+slot, outDim] using CSR tiles.
  if rank <= 0 or maxTiles <= 0 or tileBn <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = interBuf; var aP = aBank; var bTP = bTBank
  var cP = counts; var oP = offsets; var tP = tiles; var pP = pairs
  var wP = weights; var pairP = pairOut
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var bnC = cint(tileBn)
  var f16C = cint(if interIsFp16: 1 else: 0); var csrC = 1'i32; var pairOrdZero = 0'i32
  var scC = cfloat(scale)
  when HasWmma16:
    let useSparse = totalPairs > 0 and totalPairs < 4 * maxTiles
    if useSparse and rank <= 16 and tileBn <= 32 and (inDim and 3) == 0 and (outDim and 3) == 0 and outDim <= 2048:
      hippoLaunchKernel(moeLoraDownGroupedTilesFusedPairAddBf16Kernel,
                        gridDim = newDim3(1'u32, maxTiles.uint32),
                        blockDim = blk,
                        stream = stream,
                        args = hippoArgs(pairP, xP, aP, bTP, cP, oP, tP, pP, wP, inC, outC, rC, tkC, bnC, f16C, scC))
      return
    if gpuSupportsWmma16() and tileBn <= 64 and not useSparse:
      hippoLaunchKernel(moeLoraGroupedTilesProjectAWmmaF16Kernel,
                        gridDim = newDim3(uint32((rank + 15) div 16), maxTiles.uint32),
                        blockDim = newDim3(128'u32),
                        stream = stream,
                        args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC, pairOrdZero, tkC))
      hippoLaunchKernel(moeLoraGroupedTilesDownBPairAddBf16WmmaF16Kernel,
                        gridDim = newDim3(uint32((outDim + 63) div 64), maxTiles.uint32),
                        blockDim = newDim3(128'u32),
                        stream = stream,
                        args = hippoArgs(pairP, tmpP, bTP, cP, oP, tP, pP, wP, outC, rC, tkC, bnC, scC))
      return
  hippoLaunchKernel(moeLoraGroupedTilesProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC))
  hippoLaunchKernel(moeLoraGroupedTilesDownBPairAddBf16Kernel,
                    gridDim = newDim3(gridBX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(pairP, tmpP, bTP, cP, oP, tP, pP, wP, outC, rC, tkC, bnC, scC))

proc gpuMoeLoraDownAddGroupedTiles*(dstOut, tmp, interBuf, aBank, bTBank,
                                    counts, offsets, tiles, pairs, weights: pointer,
                                    inDim, outDim, rank, topK, tileBn, maxTiles: int,
                                    scale: float32, interIsFp16 = true,
                                    indices: pointer = nil, seqLen = 0, overwriteDst = false,
                                    totalPairs = 0,
                                    stream: HippoStream = nil) =
  ## Add (or overwrite) weighted routed-MoE Down LoRA deltas into FP32 dstOut[seqLen, outDim] using CSR-ordered expert tiles.
  if rank <= 0 or maxTiles <= 0 or tileBn <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = interBuf; var aP = aBank; var bTP = bTBank
  var cP = counts; var oP = offsets; var tP = tiles; var pP = pairs
  var wP = weights; var dstP = dstOut
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var bnC = cint(tileBn)
  var f16C = cint(if interIsFp16: 1 else: 0); var csrC = 1'i32
  var scC = cfloat(scale)
  when HasWmma16:
    if gpuSupportsWmma16() and tileBn <= 64:
      let useTokOrder = indices != nil and seqLen >= PrefillWmmaMinSeq and (outDim and 7) == 0
      let useSparsePairA = totalPairs > 0 and totalPairs < 4 * maxTiles and useTokOrder and (inDim and 3) == 0
      if useSparsePairA:
        var idxP = indices; var tpC = cint(totalPairs); var slC = cint(seqLen)
        var addC = cint(if overwriteDst: 0 else: 1)
        hippoLaunchKernel(moeLoraProjectACsrToPairF16Kernel,
                          gridDim = newDim3(gridAX, totalPairs.uint32),
                          blockDim = blk,
                          stream = stream,
                          args = hippoArgs(tmpP, xP, aP, pP, idxP, inC, rC, tkC, tpC, f16C))
        hippoLaunchKernel(moeLoraDownBTokenOrder256Kernel,
                          gridDim = newDim3(uint32((seqLen + 3) div 4), uint32((outDim + 255) div 256)),
                          blockDim = newDim3(128'u32),
                          stream = stream,
                          args = hippoArgs(dstP, tmpP, bTP, idxP, wP, outC, rC, tkC, slC, addC, scC))
        return
      var pairOrdC = cint(if useTokOrder: 1 else: 0)
      hippoLaunchKernel(moeLoraGroupedTilesProjectAWmmaF16Kernel,
                        gridDim = newDim3(uint32((rank + 15) div 16), maxTiles.uint32),
                        blockDim = newDim3(128'u32),
                        stream = stream,
                        args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC, pairOrdC, tkC))
      if useTokOrder:
        var idxP = indices
        var slC = cint(seqLen)
        var addC = cint(if overwriteDst: 0 else: 1)
        hippoLaunchKernel(moeLoraDownBTokenOrder256Kernel,
                          gridDim = newDim3(uint32((seqLen + 3) div 4), uint32((outDim + 255) div 256)),
                          blockDim = newDim3(128'u32),
                          stream = stream,
                          args = hippoArgs(dstP, tmpP, bTP, idxP, wP, outC, rC, tkC, slC, addC, scC))
        return
      if overwriteDst and seqLen > 0:
        hippoMemsetAsync(dstP, 0, seqLen * outDim * sizeof(float32), stream)
      hippoLaunchKernel(moeLoraGroupedTilesDownBAddWmmaF16Kernel,
                        gridDim = newDim3(uint32((outDim + 63) div 64), maxTiles.uint32),
                        blockDim = newDim3(128'u32),
                        stream = stream,
                        args = hippoArgs(dstP, tmpP, bTP, cP, oP, tP, pP, wP, outC, rC, tkC, bnC, scC))
      return
  if overwriteDst and seqLen > 0:
    hippoMemsetAsync(dstP, 0, seqLen * outDim * sizeof(float32), stream)
  hippoLaunchKernel(moeLoraGroupedTilesProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC))
  hippoLaunchKernel(moeLoraGroupedTilesDownBAddF16Kernel,
                    gridDim = newDim3(gridBX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(dstP, tmpP, bTP, cP, oP, tP, pP, wP, outC, rC, tkC, bnC, scC))

proc moeLoraGroupedMetaProjectAF16Kernel(tmp, x, aBank, grpMeta: pointer,
                                         inDim, rank, topK, metaStride, xIsFp16, xSlotStride: cint) {.hippoGlobal.} =
  ## Grouped-by-expert grpMeta (Tile4 stride=6 / Tile32 stride=34) A-projection; writes tmp[tok*topK+slot, k].
  var sRow {.hippoShared.}: array[32, cint]
  var sPair {.hippoShared.}: array[32, cint]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0:
    return

  let tid = int(threadIdx.x)
  let warpsPerBlock = int(blockDim.x) div GpuWarpSize
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * warpsPerBlock + warpId
  let r = int(rank)
  let inD = int(inDim)
  let tk = int(topK)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sPair[tid] = cint(tok * tk + slot)
    if xSlotStride > 0'i32:
      sRow[tid] = cint(tok * int(xSlotStride) + slot)
    else:
      sRow[tid] = cint(tok)
  hippoSyncthreads()

  let validK = k < r
  let aOffBytes = (int64(e) * int64(r) + int64(if validK: k else: 0)) * int64(inD) * int64(sizeof(uint16))
  let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
  let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)

  # Opt #177: Zero-stack-frame explicit scalar registers (cnt == 1 fast path + 4-reg chunk) + wmmaHalf4DotF32Dev.
  template emitMetaA(ltIdx: int, accV: cfloat) =
    when HippoRuntime in ["HIP", "CUDA"]:
      if validK:
        let s = warpReduceSum(accV)
        if lane == 0:
          tmpArr[int(sPair[ltIdx]) * r + k] = s
    else:
      sWarp[tid] = accV
      hippoSyncthreads()
      var stride = GpuWarpSize shr 1
      while stride > 0:
        if lane < stride:
          sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
        hippoSyncthreads()
        stride = stride shr 1
      if lane == 0 and validK:
        tmpArr[int(sPair[ltIdx]) * r + k] = sWarp[tid]
      hippoSyncthreads()

  if cnt == 1 and (inD and 3) == 0:
    let row0 = int(sRow[0])
    var acc0 = 0.0'f32
    if validK:
      if xIsFp16 != 0'i32:
        let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(row0) * int64(inD) * int64(sizeof(uint16))))
        when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(wmmaLoadU64PairDev):
          if (inD and 7) == 0:
            let n8 = inD shr 3
            var i = lane
            while i < n8:
              let byteOff = i shl 4
              var pLo, pHi, xLo, xHi: uint64
              wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
              wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
              acc0 = wmmaFdot2Dev(uint32(pLo and 0xFFFF_FFFF'u64), uint32(xLo and 0xFFFF_FFFF'u64), acc0)
              acc0 = wmmaFdot2Dev(uint32(pLo shr 32'u64), uint32(xLo shr 32'u64), acc0)
              acc0 = wmmaFdot2Dev(uint32(pHi and 0xFFFF_FFFF'u64), uint32(xHi and 0xFFFF_FFFF'u64), acc0)
              acc0 = wmmaFdot2Dev(uint32(pHi shr 32'u64), uint32(xHi shr 32'u64), acc0)
              i = i + GpuWarpSize
          else:
            let n4 = inD shr 2
            var i = lane
            while i < n4:
              let off = i shl 2
              let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
              let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
              acc0 = wmmaFdot2Dev(uint32(p64 and 0xFFFF_FFFF'u64), uint32(x64 and 0xFFFF_FFFF'u64),
                     wmmaFdot2Dev(uint32(p64 shr 32'u64), uint32(x64 shr 32'u64), acc0))
              i = i + GpuWarpSize
        elif HippoRuntime == "CUDA" and declared(wmmaLoadU64PairDev) and declared(wmmaHalf4DotHalf4F32Dev):
          if (inD and 7) == 0:
            let n8 = inD shr 3
            var i = lane
            while i < n8:
              let byteOff = i shl 4
              var pLo, pHi, xLo, xHi: uint64
              wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
              wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
              acc0 = wmmaHalf4DotHalf4F32Dev(pHi, xHi, wmmaHalf4DotHalf4F32Dev(pLo, xLo, acc0))
              i = i + GpuWarpSize
          else:
            let n4 = inD shr 2
            var i = lane
            while i < n4:
              let off = i shl 2
              let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
              let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
              acc0 = wmmaHalf4DotHalf4F32Dev(p64, x64, acc0)
              i = i + GpuWarpSize
        else:
          let n4 = inD shr 2
          var i = lane
          while i < n4:
            let off = i shl 2
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
            let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
            let p23 = uint32(p64 shr 32'u64)
            when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev):
              acc0 = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                     wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), acc0))
            else:
              let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let a1 = hippoHalfToFloat(uint16(p01 shr 16))
              let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let a3 = hippoHalfToFloat(uint16(p23 shr 16))
              let x01 = uint32(x64 and 0xFFFF_FFFF'u64)
              let x23 = uint32(x64 shr 32'u64)
              acc0 = hippoFmaf(hippoHalfToFloat(uint16(x01 and 0xFFFF'u32)), a0,
                     hippoFmaf(hippoHalfToFloat(uint16(x01 shr 16)), a1,
                     hippoFmaf(hippoHalfToFloat(uint16(x23 and 0xFFFF'u32)), a2,
                     hippoFmaf(hippoHalfToFloat(uint16(x23 shr 16)), a3, acc0))))
            i = i + GpuWarpSize
      else:
        let n4 = inD shr 2
        var i = lane
        let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(row0) * int64(inD) * int64(sizeof(cfloat))))
        while i < n4:
          let off = i shl 2
          let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
          let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
          let p23 = uint32(p64 shr 32'u64)
          let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
          let a1 = hippoHalfToFloat(uint16(p01 shr 16))
          let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
          let a3 = hippoHalfToFloat(uint16(p23 shr 16))
          var x0, x1, x2, x3: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
          else:
            x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
          acc0 = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc0))))
          i = i + GpuWarpSize
    emitMetaA(0, acc0)
    return

  var ltBase = 0
  while ltBase < cnt:
    let mLen = min(4, cnt - ltBase)
    let row0 = int(sRow[ltBase])
    let row1 = if mLen > 1: int(sRow[ltBase + 1]) else: 0
    let row2 = if mLen > 2: int(sRow[ltBase + 2]) else: 0
    let row3 = if mLen > 3: int(sRow[ltBase + 3]) else: 0
    var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32

    if validK:
      if xIsFp16 != 0'i32 and (inD and 7) == 0 and (HippoRuntime == "CUDA" or (HasWmma16 and declared(wmmaFdot2Dev))):
        when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(wmmaLoadU64PairDev):
          let n8 = inD shr 3
          var i = lane
          while i < n8:
            let byteOff = i shl 4
            var pLo, pHi: uint64
            wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
            let p01 = uint32(pLo and 0xFFFF_FFFF'u64)
            let p23 = uint32(pLo shr 32'u64)
            let p45 = uint32(pHi and 0xFFFF_FFFF'u64)
            let p67 = uint32(pHi shr 32'u64)
            template dotH16x8(rowIdx: int, accV: var cfloat) =
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              var xLo, xHi: uint64
              wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
              accV = wmmaFdot2Dev(p01, uint32(xLo and 0xFFFF_FFFF'u64), accV)
              accV = wmmaFdot2Dev(p23, uint32(xLo shr 32'u64), accV)
              accV = wmmaFdot2Dev(p45, uint32(xHi and 0xFFFF_FFFF'u64), accV)
              accV = wmmaFdot2Dev(p67, uint32(xHi shr 32'u64), accV)
            dotH16x8(row0, acc0)
            if mLen > 1: dotH16x8(row1, acc1)
            if mLen > 2: dotH16x8(row2, acc2)
            if mLen > 3: dotH16x8(row3, acc3)
            i = i + GpuWarpSize
        elif HippoRuntime == "CUDA" and declared(wmmaLoadU64PairDev) and declared(wmmaUnpackHalf4F32Dev) and declared(wmmaHalf4DotF32Dev):
          let n8 = inD shr 3
          var i = lane
          while i < n8:
            let byteOff = i shl 4
            var pLo, pHi: uint64
            wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
            var a0, a1, a2, a3, a4, a5, a6, a7: cfloat
            wmmaUnpackHalf4F32Dev(pLo, addr a0, addr a1, addr a2, addr a3)
            wmmaUnpackHalf4F32Dev(pHi, addr a4, addr a5, addr a6, addr a7)
            template dotC16x8(rowIdx: int, accV: var cfloat) =
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              var xLo, xHi: uint64
              wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
              accV = wmmaHalf4DotF32Dev(xHi, a4, a5, a6, a7, wmmaHalf4DotF32Dev(xLo, a0, a1, a2, a3, accV))
            dotC16x8(row0, acc0)
            if mLen > 1: dotC16x8(row1, acc1)
            if mLen > 2: dotC16x8(row2, acc2)
            if mLen > 3: dotC16x8(row3, acc3)
            i = i + GpuWarpSize
      elif (inD and 3) == 0:
        let n4 = inD shr 2
        var i = lane
        while i < n4:
          let off = i shl 2
          let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
          let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
          let p23 = uint32(p64 shr 32'u64)
          if xIsFp16 != 0'i32:
            when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev):
              template dotH16(rowIdx: int, accV: var cfloat) =
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                accV = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                       wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), accV))
              dotH16(row0, acc0)
              if mLen > 1: dotH16(row1, acc1)
              if mLen > 2: dotH16(row2, acc2)
              if mLen > 3: dotH16(row3, acc3)
            else:
              let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let a1 = hippoHalfToFloat(uint16(p01 shr 16))
              let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let a3 = hippoHalfToFloat(uint16(p23 shr 16))
              template dotC16(rowIdx: int, accV: var cfloat) =
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                when HippoRuntime == "CUDA" and declared(wmmaHalf4DotF32Dev):
                  accV = wmmaHalf4DotF32Dev(x64, a0, a1, a2, a3, accV)
                else:
                  let x01 = uint32(x64 and 0xFFFF_FFFF'u64)
                  let x23 = uint32(x64 shr 32'u64)
                  let x0 = hippoHalfToFloat(uint16(x01 and 0xFFFF'u32))
                  let x1 = hippoHalfToFloat(uint16(x01 shr 16))
                  let x2 = hippoHalfToFloat(uint16(x23 and 0xFFFF'u32))
                  let x3 = hippoHalfToFloat(uint16(x23 shr 16))
                  accV = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, accV))))
              dotC16(row0, acc0)
              if mLen > 1: dotC16(row1, acc1)
              if mLen > 2: dotC16(row2, acc2)
              if mLen > 3: dotC16(row3, acc3)
          else:
            let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let a1 = hippoHalfToFloat(uint16(p01 shr 16))
            let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let a3 = hippoHalfToFloat(uint16(p23 shr 16))
            template dotF32(rowIdx: int, accV: var cfloat) =
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              accV = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, accV))))
            dotF32(row0, acc0)
            if mLen > 1: dotF32(row1, acc1)
            if mLen > 2: dotF32(row2, acc2)
            if mLen > 3: dotF32(row3, acc3)
          i = i + GpuWarpSize
      else:
        var i = lane
        while i < inD:
          let av = hippoHalfToFloat(aRowU16[i])
          template dotS(rowIdx: int, accV: var cfloat) =
            let xv = if xIsFp16 != 0'i32:
              hippoHalfToFloat(cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))[i])
            else:
              cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))[i]
            accV = hippoFmaf(xv, av, accV)
          dotS(row0, acc0)
          if mLen > 1: dotS(row1, acc1)
          if mLen > 2: dotS(row2, acc2)
          if mLen > 3: dotS(row3, acc3)
          i = i + GpuWarpSize

    emitMetaA(ltBase, acc0)
    if mLen > 1: emitMetaA(ltBase + 1, acc1)
    if mLen > 2: emitMetaA(ltBase + 2, acc2)
    if mLen > 3: emitMetaA(ltBase + 3, acc3)

    ltBase = ltBase + 4

proc moeLoraGroupedMetaProjectBWriteF16Kernel(outDelta, tmp, bTBank, grpMeta: pointer,
                                              outDim, rank, topK, metaStride: cint,
                                              scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert grpMeta Gate+Up B-projection: writes outDelta[tok*topK+slot, o].
  var sPair {.hippoShared.}: array[32, cint]
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0:
    return

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    sPair[tid] = cint(int(ts shr 8'i32) * tk + int(ts and 0xFF'i32))
  hippoSyncthreads()

  let useShared = cnt * r <= LoraGroupSharedTmpMax
  if useShared:
    let totalElems = cnt * r
    var idx = tid
    while idx < totalElems:
      let lt = idx div r
      let kk = idx - lt * r
      sTmp[idx] = tmpArr[int(sPair[lt]) * r + kk]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< cnt:
      var acc = 0.0'f32
      if useShared:
        let tOff = lt * r
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        let tOff = int(sPair[lt]) * r
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      outArr[int64(sPair[lt]) * int64(outD) + int64(o)] = scale * acc
  else:
    for lt in 0 ..< cnt:
      var acc = 0.0'f32
      if useShared:
        let tOff = lt * r
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        let tOff = int(sPair[lt]) * r
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      outArr[int64(sPair[lt]) * int64(outD) + int64(o)] = scale * acc

proc moeLoraGroupedMetaDownBAddF16Kernel(dstOut, tmp, bTBank, grpMeta, weightsData: pointer,
                                         outDim, rank, topK, weightStride, metaStride: cint,
                                         scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert grpMeta Down B-projection: loads B_T[e, 0..<r, o] once per group and atomic-adds into FP32 dstOut.
  var sTok {.hippoShared.}: array[32, cint]
  var sPair {.hippoShared.}: array[32, cint]
  var sW {.hippoShared.}: array[32, cfloat]
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0:
    return

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let ws = int(weightStride)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sTok[tid] = cint(tok)
    sPair[tid] = cint(tok * tk + slot)
    sW[tid] = scale * wArr[tok * ws + slot]
  hippoSyncthreads()

  let useShared = cnt * r <= LoraGroupSharedTmpMax
  if useShared:
    let totalElems = cnt * r
    var idx = tid
    while idx < totalElems:
      let lt = idx div r
      let kk = idx - lt * r
      sTmp[idx] = tmpArr[int(sPair[lt]) * r + kk]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< cnt:
      var acc = 0.0'f32
      if useShared:
        let tOff = lt * r
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        let tOff = int(sPair[lt]) * r
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      let val = sW[lt] * acc
      loraAtomicAddF32(addr dstArr[int64(sTok[lt]) * int64(outD) + int64(o)], val)
  else:
    for lt in 0 ..< cnt:
      var acc = 0.0'f32
      if useShared:
        let tOff = lt * r
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        let tOff = int(sPair[lt]) * r
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      let val = sW[lt] * acc
      loraAtomicAddF32(addr dstArr[int64(sTok[lt]) * int64(outD) + int64(o)], val)

proc moeLoraGroupedMetaProjectBWriteVec4F16Kernel(outDelta, tmp, bTBank, grpMeta: pointer,
                                                  outDim, rank, topK, metaStride: cint,
                                                  scale: cfloat) {.hippoGlobal.} =
  ## Opt #142: 4-wide vectorized grpMeta Gate+Up Stage-B (uint64 bT loads, 128-bit coalesced stores, 4x fewer blocks).
  var sPair {.hippoShared.}: array[32, cint]
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0:
    return

  let tid = int(threadIdx.x)
  let bDim = int(blockDim.x)
  let o4 = (int(blockIdx.x) * bDim + tid) * 4
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    sPair[tid] = cint(int(ts shr 8'i32) * tk + int(ts and 0xFF'i32))
  hippoSyncthreads()

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)

  template store4(pairIdx: int, v0, v1, v2, v3: cfloat) =
    let dstOff = int64(pairIdx) * int64(outD) + int64(o4)
    when declared(wmmaStoreF32x4Dev):
      wmmaStoreF32x4Dev(addr outArr[dstOff], scale * v0, scale * v1, scale * v2, scale * v3)
    else:
      let lo = uint64(cast[uint32](scale * v0)) or (uint64(cast[uint32](scale * v1)) shl 32'u64)
      let hi = uint64(cast[uint32](scale * v2)) or (uint64(cast[uint32](scale * v3)) shl 32'u64)
      cast[ptr uint64](addr outArr[dstOff])[] = lo
      cast[ptr uint64](addr outArr[dstOff + 2'i64])[] = hi

  if cnt == 1 and r > 8:
    # Opt #178: Skip sTmp fill + barrier on cnt==1 (80% of MoE groups); tmpArr[p0*r+k] broadcasts uniformly from L1.
    if o4 + 3 >= outD:
      return
    let p0 = int(sPair[0])
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var k = 0
    while k + 1 < r:
      let pk0 = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      let pk1 = hippoLoadU64Aligned(addr bTU8[(int64(k + 1) * int64(outD) + int64(o4)) * 2'i64])
      let t0 = tmpArr[p0 * r + k]
      let t1 = tmpArr[p0 * r + k + 1]
      when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaHalf4FmaBroadcastDev):
        wmmaHalf4FmaBroadcastDev(pk0, t0, addr a0, addr a1, addr a2, addr a3)
        wmmaHalf4FmaBroadcastDev(pk1, t1, addr a0, addr a1, addr a2, addr a3)
      else:
        a0 = hippoFmaf(t0, hippoHalfToFloat(uint16(pk0 and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(t0, hippoHalfToFloat(uint16((pk0 shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(t0, hippoHalfToFloat(uint16((pk0 shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(t0, hippoHalfToFloat(uint16(pk0 shr 48'u64)), a3)
        a0 = hippoFmaf(t1, hippoHalfToFloat(uint16(pk1 and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(t1, hippoHalfToFloat(uint16((pk1 shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(t1, hippoHalfToFloat(uint16((pk1 shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(t1, hippoHalfToFloat(uint16(pk1 shr 48'u64)), a3)
      k = k + 2
    if k < r:
      let pk = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      let t0 = tmpArr[p0 * r + k]
      when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaHalf4FmaBroadcastDev):
        wmmaHalf4FmaBroadcastDev(pk, t0, addr a0, addr a1, addr a2, addr a3)
      else:
        a0 = hippoFmaf(t0, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(t0, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(t0, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(t0, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)
    store4(p0, a0, a1, a2, a3)
    return

  let useShared = cnt * r <= LoraGroupSharedTmpMax
  if useShared:
    let totalElems = cnt * r
    var idx = tid
    while idx < totalElems:
      let lt = idx div r
      let kk = idx - lt * r
      sTmp[idx] = tmpArr[int(sPair[lt]) * r + kk]
      idx = idx + bDim
    hippoSyncthreads()

  if o4 + 3 >= outD:
    return

  if r <= 8:
    # Load B_T[e, 0..<r, o4..o4+3] strictly ONCE across all 1..32 tokens into 8 packed uint64 VGPRs (0 scratch).
    let bp0 = if r > 0: hippoLoadU64Aligned(addr bTU8[(0'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp1 = if r > 1: hippoLoadU64Aligned(addr bTU8[(1'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp2 = if r > 2: hippoLoadU64Aligned(addr bTU8[(2'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp3 = if r > 3: hippoLoadU64Aligned(addr bTU8[(3'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp4 = if r > 4: hippoLoadU64Aligned(addr bTU8[(4'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp5 = if r > 5: hippoLoadU64Aligned(addr bTU8[(5'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp6 = if r > 6: hippoLoadU64Aligned(addr bTU8[(6'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp7 = if r > 7: hippoLoadU64Aligned(addr bTU8[(7'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    template accK(kIdx: static int, pk: uint64, tBase: int, a0, a1, a2, a3: var cfloat) =
      if r > kIdx:
        let tv = if useShared: sTmp[tBase + kIdx] else: tmpArr[tBase + kIdx]
        a0 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)
    for lt in 0 ..< cnt:
      let pIdx = int(sPair[lt])
      let tBase = if useShared: lt * r else: pIdx * r
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      accK(0, bp0, tBase, a0, a1, a2, a3)
      accK(1, bp1, tBase, a0, a1, a2, a3)
      accK(2, bp2, tBase, a0, a1, a2, a3)
      accK(3, bp3, tBase, a0, a1, a2, a3)
      accK(4, bp4, tBase, a0, a1, a2, a3)
      accK(5, bp5, tBase, a0, a1, a2, a3)
      accK(6, bp6, tBase, a0, a1, a2, a3)
      accK(7, bp7, tBase, a0, a1, a2, a3)
      store4(pIdx, a0, a1, a2, a3)
    return

  var ltBase = 0
  while ltBase < cnt:
    let mLen = min(4, cnt - ltBase)
    let p0 = int(sPair[ltBase])
    let p1 = if mLen > 1: int(sPair[ltBase + 1]) else: 0
    let p2 = if mLen > 2: int(sPair[ltBase + 2]) else: 0
    let p3 = if mLen > 3: int(sPair[ltBase + 3]) else: 0
    var a00 = 0.0'f32; var a01 = 0.0'f32; var a02 = 0.0'f32; var a03 = 0.0'f32
    var a10 = 0.0'f32; var a11 = 0.0'f32; var a12 = 0.0'f32; var a13 = 0.0'f32
    var a20 = 0.0'f32; var a21 = 0.0'f32; var a22 = 0.0'f32; var a23 = 0.0'f32
    var a30 = 0.0'f32; var a31 = 0.0'f32; var a32 = 0.0'f32; var a33 = 0.0'f32
    template stepKMetaB(pk: uint64, kIdx: int) =
      when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaHalf4FmaBroadcastDev):
        let t0 = if useShared: sTmp[ltBase * r + kIdx] else: tmpArr[p0 * r + kIdx]
        wmmaHalf4FmaBroadcastDev(pk, t0, addr a00, addr a01, addr a02, addr a03)
        if mLen > 1:
          let t1 = if useShared: sTmp[(ltBase + 1) * r + kIdx] else: tmpArr[p1 * r + kIdx]
          wmmaHalf4FmaBroadcastDev(pk, t1, addr a10, addr a11, addr a12, addr a13)
        if mLen > 2:
          let t2 = if useShared: sTmp[(ltBase + 2) * r + kIdx] else: tmpArr[p2 * r + kIdx]
          wmmaHalf4FmaBroadcastDev(pk, t2, addr a20, addr a21, addr a22, addr a23)
        if mLen > 3:
          let t3 = if useShared: sTmp[(ltBase + 3) * r + kIdx] else: tmpArr[p3 * r + kIdx]
          wmmaHalf4FmaBroadcastDev(pk, t3, addr a30, addr a31, addr a32, addr a33)
      else:
        let b0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
        let b1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
        let b2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
        let b3 = hippoHalfToFloat(uint16(pk shr 48'u64))
        let t0 = if useShared: sTmp[ltBase * r + kIdx] else: tmpArr[p0 * r + kIdx]
        a00 = hippoFmaf(t0, b0, a00); a01 = hippoFmaf(t0, b1, a01)
        a02 = hippoFmaf(t0, b2, a02); a03 = hippoFmaf(t0, b3, a03)
        if mLen > 1:
          let t1 = if useShared: sTmp[(ltBase + 1) * r + kIdx] else: tmpArr[p1 * r + kIdx]
          a10 = hippoFmaf(t1, b0, a10); a11 = hippoFmaf(t1, b1, a11)
          a12 = hippoFmaf(t1, b2, a12); a13 = hippoFmaf(t1, b3, a13)
        if mLen > 2:
          let t2 = if useShared: sTmp[(ltBase + 2) * r + kIdx] else: tmpArr[p2 * r + kIdx]
          a20 = hippoFmaf(t2, b0, a20); a21 = hippoFmaf(t2, b1, a21)
          a22 = hippoFmaf(t2, b2, a22); a23 = hippoFmaf(t2, b3, a23)
        if mLen > 3:
          let t3 = if useShared: sTmp[(ltBase + 3) * r + kIdx] else: tmpArr[p3 * r + kIdx]
          a30 = hippoFmaf(t3, b0, a30); a31 = hippoFmaf(t3, b1, a31)
          a32 = hippoFmaf(t3, b2, a32); a33 = hippoFmaf(t3, b3, a33)
    var k = 0
    while k + 1 < r:
      let pk0 = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      let pk1 = hippoLoadU64Aligned(addr bTU8[(int64(k + 1) * int64(outD) + int64(o4)) * 2'i64])
      stepKMetaB(pk0, k)
      stepKMetaB(pk1, k + 1)
      k = k + 2
    if k < r:
      let pk = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      stepKMetaB(pk, k)
    store4(p0, a00, a01, a02, a03)
    if mLen > 1: store4(p1, a10, a11, a12, a13)
    if mLen > 2: store4(p2, a20, a21, a22, a23)
    if mLen > 3: store4(p3, a30, a31, a32, a33)
    ltBase = ltBase + 4

proc moeLoraGroupedMetaDownBAddVec4F16Kernel(dstOut, tmp, bTBank, grpMeta, weightsData: pointer,
                                             outDim, rank, topK, weightStride, pairSlotStride,
                                             metaStride, dstIsPairOut: cint,
                                             scale: cfloat) {.hippoGlobal.} =
  ## Opt #142: 4-wide vectorized grpMeta Down Stage-B (zero-atomic float4 pairOut add or atomic dstOut add, 4x fewer blocks).
  var sTok {.hippoShared.}: array[32, cint]
  var sPair {.hippoShared.}: array[32, cint]
  var sOutPair {.hippoShared.}: array[32, cint]
  var sW {.hippoShared.}: array[32, cfloat]
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0:
    return

  let tid = int(threadIdx.x)
  let bDim = int(blockDim.x)
  let o4 = (int(blockIdx.x) * bDim + tid) * 4
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let ws = int(weightStride)
  let ps = int(pairSlotStride)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sTok[tid] = cint(tok)
    sPair[tid] = cint(tok * tk + slot)
    sOutPair[tid] = cint(tok * ps + slot)
    sW[tid] = scale * wArr[tok * ws + slot]
  hippoSyncthreads()

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)

  template emit4(idxLt: int, v0, v1, v2, v3: cfloat) =
    let wv = sW[idxLt]
    if dstIsPairOut != 0'i32:
      let off = int64(sOutPair[idxLt]) * int64(outD) + int64(o4)
      var c0, c1, c2, c3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4Aligned(addr dstArr[off], c0, c1, c2, c3)
      else:
        c0 = dstArr[off]; c1 = dstArr[off + 1'i64]; c2 = dstArr[off + 2'i64]; c3 = dstArr[off + 3'i64]
      when declared(wmmaStoreF32x4Dev):
        wmmaStoreF32x4Dev(addr dstArr[off],
                          hippoFmaf(wv, v0, c0), hippoFmaf(wv, v1, c1),
                          hippoFmaf(wv, v2, c2), hippoFmaf(wv, v3, c3))
      else:
        let lo = uint64(cast[uint32](hippoFmaf(wv, v0, c0))) or
                 (uint64(cast[uint32](hippoFmaf(wv, v1, c1))) shl 32'u64)
        let hi = uint64(cast[uint32](hippoFmaf(wv, v2, c2))) or
                 (uint64(cast[uint32](hippoFmaf(wv, v3, c3))) shl 32'u64)
        cast[ptr uint64](addr dstArr[off])[] = lo
        cast[ptr uint64](addr dstArr[off + 2'i64])[] = hi
    else:
      let off = int64(sTok[idxLt]) * int64(outD) + int64(o4)
      loraAtomicAddF32(addr dstArr[off], wv * v0)
      loraAtomicAddF32(addr dstArr[off + 1'i64], wv * v1)
      loraAtomicAddF32(addr dstArr[off + 2'i64], wv * v2)
      loraAtomicAddF32(addr dstArr[off + 3'i64], wv * v3)

  if cnt == 1 and r > 8:
    if o4 + 3 >= outD:
      return
    let p0 = int(sPair[0])
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var k = 0
    while k + 1 < r:
      let pk0 = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      let pk1 = hippoLoadU64Aligned(addr bTU8[(int64(k + 1) * int64(outD) + int64(o4)) * 2'i64])
      let t0 = tmpArr[p0 * r + k]
      let t1 = tmpArr[p0 * r + k + 1]
      when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaHalf4FmaBroadcastDev):
        wmmaHalf4FmaBroadcastDev(pk0, t0, addr a0, addr a1, addr a2, addr a3)
        wmmaHalf4FmaBroadcastDev(pk1, t1, addr a0, addr a1, addr a2, addr a3)
      else:
        a0 = hippoFmaf(t0, hippoHalfToFloat(uint16(pk0 and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(t0, hippoHalfToFloat(uint16((pk0 shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(t0, hippoHalfToFloat(uint16((pk0 shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(t0, hippoHalfToFloat(uint16(pk0 shr 48'u64)), a3)
        a0 = hippoFmaf(t1, hippoHalfToFloat(uint16(pk1 and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(t1, hippoHalfToFloat(uint16((pk1 shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(t1, hippoHalfToFloat(uint16((pk1 shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(t1, hippoHalfToFloat(uint16(pk1 shr 48'u64)), a3)
      k = k + 2
    if k < r:
      let pk = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      let t0 = tmpArr[p0 * r + k]
      when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaHalf4FmaBroadcastDev):
        wmmaHalf4FmaBroadcastDev(pk, t0, addr a0, addr a1, addr a2, addr a3)
      else:
        a0 = hippoFmaf(t0, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(t0, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(t0, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(t0, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)
    emit4(0, a0, a1, a2, a3)
    return

  let useShared = cnt * r <= LoraGroupSharedTmpMax
  if useShared:
    let totalElems = cnt * r
    var idx = tid
    while idx < totalElems:
      let lt = idx div r
      let kk = idx - lt * r
      sTmp[idx] = tmpArr[int(sPair[lt]) * r + kk]
      idx = idx + bDim
    hippoSyncthreads()

  if o4 + 3 >= outD:
    return

  if r <= 8:
    let bp0 = if r > 0: hippoLoadU64Aligned(addr bTU8[(0'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp1 = if r > 1: hippoLoadU64Aligned(addr bTU8[(1'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp2 = if r > 2: hippoLoadU64Aligned(addr bTU8[(2'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp3 = if r > 3: hippoLoadU64Aligned(addr bTU8[(3'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp4 = if r > 4: hippoLoadU64Aligned(addr bTU8[(4'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp5 = if r > 5: hippoLoadU64Aligned(addr bTU8[(5'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp6 = if r > 6: hippoLoadU64Aligned(addr bTU8[(6'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    let bp7 = if r > 7: hippoLoadU64Aligned(addr bTU8[(7'i64 * int64(outD) + int64(o4)) * 2'i64]) else: 0'u64
    template accK(kIdx: static int, pk: uint64, tBase: int, a0, a1, a2, a3: var cfloat) =
      if r > kIdx:
        let tv = if useShared: sTmp[tBase + kIdx] else: tmpArr[tBase + kIdx]
        a0 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)
    for lt in 0 ..< cnt:
      let pIdx = int(sPair[lt])
      let tBase = if useShared: lt * r else: pIdx * r
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      accK(0, bp0, tBase, a0, a1, a2, a3)
      accK(1, bp1, tBase, a0, a1, a2, a3)
      accK(2, bp2, tBase, a0, a1, a2, a3)
      accK(3, bp3, tBase, a0, a1, a2, a3)
      accK(4, bp4, tBase, a0, a1, a2, a3)
      accK(5, bp5, tBase, a0, a1, a2, a3)
      accK(6, bp6, tBase, a0, a1, a2, a3)
      accK(7, bp7, tBase, a0, a1, a2, a3)
      emit4(lt, a0, a1, a2, a3)
    return

  var ltBase = 0
  while ltBase < cnt:
    let mLen = min(4, cnt - ltBase)
    let p0 = int(sPair[ltBase])
    let p1 = if mLen > 1: int(sPair[ltBase + 1]) else: 0
    let p2 = if mLen > 2: int(sPair[ltBase + 2]) else: 0
    let p3 = if mLen > 3: int(sPair[ltBase + 3]) else: 0
    var a00 = 0.0'f32; var a01 = 0.0'f32; var a02 = 0.0'f32; var a03 = 0.0'f32
    var a10 = 0.0'f32; var a11 = 0.0'f32; var a12 = 0.0'f32; var a13 = 0.0'f32
    var a20 = 0.0'f32; var a21 = 0.0'f32; var a22 = 0.0'f32; var a23 = 0.0'f32
    var a30 = 0.0'f32; var a31 = 0.0'f32; var a32 = 0.0'f32; var a33 = 0.0'f32
    template stepKMetaB(pk: uint64, kIdx: int) =
      when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaHalf4FmaBroadcastDev):
        let t0 = if useShared: sTmp[ltBase * r + kIdx] else: tmpArr[p0 * r + kIdx]
        wmmaHalf4FmaBroadcastDev(pk, t0, addr a00, addr a01, addr a02, addr a03)
        if mLen > 1:
          let t1 = if useShared: sTmp[(ltBase + 1) * r + kIdx] else: tmpArr[p1 * r + kIdx]
          wmmaHalf4FmaBroadcastDev(pk, t1, addr a10, addr a11, addr a12, addr a13)
        if mLen > 2:
          let t2 = if useShared: sTmp[(ltBase + 2) * r + kIdx] else: tmpArr[p2 * r + kIdx]
          wmmaHalf4FmaBroadcastDev(pk, t2, addr a20, addr a21, addr a22, addr a23)
        if mLen > 3:
          let t3 = if useShared: sTmp[(ltBase + 3) * r + kIdx] else: tmpArr[p3 * r + kIdx]
          wmmaHalf4FmaBroadcastDev(pk, t3, addr a30, addr a31, addr a32, addr a33)
      else:
        let b0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
        let b1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
        let b2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
        let b3 = hippoHalfToFloat(uint16(pk shr 48'u64))
        let t0 = if useShared: sTmp[ltBase * r + kIdx] else: tmpArr[p0 * r + kIdx]
        a00 = hippoFmaf(t0, b0, a00); a01 = hippoFmaf(t0, b1, a01)
        a02 = hippoFmaf(t0, b2, a02); a03 = hippoFmaf(t0, b3, a03)
        if mLen > 1:
          let t1 = if useShared: sTmp[(ltBase + 1) * r + kIdx] else: tmpArr[p1 * r + kIdx]
          a10 = hippoFmaf(t1, b0, a10); a11 = hippoFmaf(t1, b1, a11)
          a12 = hippoFmaf(t1, b2, a12); a13 = hippoFmaf(t1, b3, a13)
        if mLen > 2:
          let t2 = if useShared: sTmp[(ltBase + 2) * r + kIdx] else: tmpArr[p2 * r + kIdx]
          a20 = hippoFmaf(t2, b0, a20); a21 = hippoFmaf(t2, b1, a21)
          a22 = hippoFmaf(t2, b2, a22); a23 = hippoFmaf(t2, b3, a23)
        if mLen > 3:
          let t3 = if useShared: sTmp[(ltBase + 3) * r + kIdx] else: tmpArr[p3 * r + kIdx]
          a30 = hippoFmaf(t3, b0, a30); a31 = hippoFmaf(t3, b1, a31)
          a32 = hippoFmaf(t3, b2, a32); a33 = hippoFmaf(t3, b3, a33)
    var k = 0
    while k + 1 < r:
      let pk0 = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      let pk1 = hippoLoadU64Aligned(addr bTU8[(int64(k + 1) * int64(outD) + int64(o4)) * 2'i64])
      stepKMetaB(pk0, k)
      stepKMetaB(pk1, k + 1)
      k = k + 2
    if k < r:
      let pk = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
      stepKMetaB(pk, k)
    emit4(ltBase, a00, a01, a02, a03)
    if mLen > 1: emit4(ltBase + 1, a10, a11, a12, a13)
    if mLen > 2: emit4(ltBase + 2, a20, a21, a22, a23)
    if mLen > 3: emit4(ltBase + 3, a30, a31, a32, a33)
    ltBase = ltBase + 4

proc moeLoraGroupedMetaGateUpFusedVec4F16Kernel(outDelta, x, aBank, bTBank, grpMeta: pointer,
                                                inDim, outDim, rank, topK, metaStride, xIsFp16: cint,
                                                scale: cfloat) {.hippoGlobal.} =
  ## Opt #154: Single-launch fused A+B grpMeta Gate+Up routed-MoE LoRA (r<=8, cnt<=32, outDim<=1024, zero global tmp).
  var sRow {.hippoShared.}: array[32, cint]
  var sPair {.hippoShared.}: array[32, cint]
  var sTmp {.hippoShared.}: array[256, cfloat]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0 or cnt > 32:
    return

  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let r = int(rank)
  let inD = int(inDim)
  let outD = int(outDim)
  let tk = int(topK)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sRow[tid] = cint(tok)
    sPair[tid] = cint(tok * tk + slot)
  hippoSyncthreads()

  let validK = warpId < r
  let aOffBytes = (int64(e) * int64(r) + int64(if validK: warpId else: 0)) * int64(inD) * int64(sizeof(uint16))
  let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
  let n4 = inD shr 2

  var ltBase = 0
  while ltBase < cnt:
    let mLen = min(4, cnt - ltBase)
    var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32
    let rIdx0 = int(sRow[ltBase])
    let rIdx1 = if mLen > 1: int(sRow[ltBase + 1]) else: 0
    let rIdx2 = if mLen > 2: int(sRow[ltBase + 2]) else: 0
    let rIdx3 = if mLen > 3: int(sRow[ltBase + 3]) else: 0
    if validK:
      if xIsFp16 != 0'i32 and (inD and 7) == 0 and (HippoRuntime == "CUDA" or (HasWmma16 and declared(wmmaFdot2Dev))):
        when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(wmmaLoadU64PairDev):
          let n8 = inD shr 3
          var i = lane
          while i < n8:
            let byteOff = i shl 4
            var pLo, pHi: uint64
            wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
            let p01 = uint32(pLo and 0xFFFF_FFFF'u64)
            let p23 = uint32(pLo shr 32'u64)
            let p45 = uint32(pHi and 0xFFFF_FFFF'u64)
            let p67 = uint32(pHi shr 32'u64)
            template dotGuHip128(rowIdx: int, accV: var cfloat) =
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              var xLo, xHi: uint64
              wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
              accV = wmmaFdot2Dev(p01, uint32(xLo and 0xFFFF_FFFF'u64), accV)
              accV = wmmaFdot2Dev(p23, uint32(xLo shr 32'u64), accV)
              accV = wmmaFdot2Dev(p45, uint32(xHi and 0xFFFF_FFFF'u64), accV)
              accV = wmmaFdot2Dev(p67, uint32(xHi shr 32'u64), accV)
            dotGuHip128(rIdx0, acc0)
            if mLen > 1: dotGuHip128(rIdx1, acc1)
            if mLen > 2: dotGuHip128(rIdx2, acc2)
            if mLen > 3: dotGuHip128(rIdx3, acc3)
            i = i + GpuWarpSize
        elif HippoRuntime == "CUDA" and declared(wmmaLoadU64PairDev) and declared(wmmaUnpackHalf4F32Dev) and declared(wmmaHalf4DotF32Dev):
          let n8 = inD shr 3
          var i = lane
          while i < n8:
            let byteOff = i shl 4
            var pLo, pHi: uint64
            wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
            var a0, a1, a2, a3, a4, a5, a6, a7: cfloat
            wmmaUnpackHalf4F32Dev(pLo, addr a0, addr a1, addr a2, addr a3)
            wmmaUnpackHalf4F32Dev(pHi, addr a4, addr a5, addr a6, addr a7)
            template dotGuCuda128(rowIdx: int, accV: var cfloat) =
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              var xLo, xHi: uint64
              wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
              accV = wmmaHalf4DotF32Dev(xHi, a4, a5, a6, a7, wmmaHalf4DotF32Dev(xLo, a0, a1, a2, a3, accV))
            dotGuCuda128(rIdx0, acc0)
            if mLen > 1: dotGuCuda128(rIdx1, acc1)
            if mLen > 2: dotGuCuda128(rIdx2, acc2)
            if mLen > 3: dotGuCuda128(rIdx3, acc3)
            i = i + GpuWarpSize
      else:
        var i = lane
        while i < n4:
          let off = i shl 2
          when declared(hippoLoadU64):
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
            let p23 = uint32(p64 shr 32'u64)
          else:
            let p01 = hippoLoadU32(addr aRowU8[off * 2])
            let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          if xIsFp16 != 0'i32:
            when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(hippoLoadU64):
              template dotGuHipF16(rowIdx: int, accV: var cfloat) =
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                accV = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                       wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), accV))
              dotGuHipF16(rIdx0, acc0)
              if mLen > 1: dotGuHipF16(rIdx1, acc1)
              if mLen > 2: dotGuHipF16(rIdx2, acc2)
              if mLen > 3: dotGuHipF16(rIdx3, acc3)
            else:
              let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let a1 = hippoHalfToFloat(uint16(p01 shr 16))
              let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let a3 = hippoHalfToFloat(uint16(p23 shr 16))
              template dotGuF16(rowIdx: int, accV: var cfloat) =
                when declared(hippoLoadU64):
                  let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                  let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                  when HippoRuntime == "CUDA" and declared(wmmaHalf4DotF32Dev):
                    accV = wmmaHalf4DotF32Dev(x64, a0, a1, a2, a3, accV)
                  else:
                    let x01 = uint32(x64 and 0xFFFF_FFFF'u64)
                    let x23 = uint32(x64 shr 32'u64)
                    accV = hippoFmaf(hippoHalfToFloat(uint16(x01 and 0xFFFF'u32)), a0,
                           hippoFmaf(hippoHalfToFloat(uint16(x01 shr 16)), a1,
                           hippoFmaf(hippoHalfToFloat(uint16(x23 and 0xFFFF'u32)), a2,
                           hippoFmaf(hippoHalfToFloat(uint16(x23 shr 16)), a3, accV))))
                else:
                  let xRowU16 = cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                  accV = hippoFmaf(hippoHalfToFloat(xRowU16[off]), a0,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 1]), a1,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 2]), a2,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 3]), a3, accV))))
              dotGuF16(rIdx0, acc0)
              if mLen > 1: dotGuF16(rIdx1, acc1)
              if mLen > 2: dotGuF16(rIdx2, acc2)
              if mLen > 3: dotGuF16(rIdx3, acc3)
          else:
            let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let a1 = hippoHalfToFloat(uint16(p01 shr 16))
            let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let a3 = hippoHalfToFloat(uint16(p23 shr 16))
            template dotGuF32(rowIdx: int, accV: var cfloat) =
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              accV = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, accV))))
            dotGuF32(rIdx0, acc0)
            if mLen > 1: dotGuF32(rIdx1, acc1)
            if mLen > 2: dotGuF32(rIdx2, acc2)
            if mLen > 3: dotGuF32(rIdx3, acc3)
          i = i + GpuWarpSize

    when HippoRuntime in ["HIP", "CUDA"]:
      if validK:
        let s0 = warpReduceSum(acc0)
        if lane == 0: sTmp[ltBase * r + warpId] = s0
        if mLen > 1:
          let s1 = warpReduceSum(acc1)
          if lane == 0: sTmp[(ltBase + 1) * r + warpId] = s1
        if mLen > 2:
          let s2 = warpReduceSum(acc2)
          if lane == 0: sTmp[(ltBase + 2) * r + warpId] = s2
        if mLen > 3:
          let s3 = warpReduceSum(acc3)
          if lane == 0: sTmp[(ltBase + 3) * r + warpId] = s3
    else:
      template redGuCpu(mOff: int, accV: cfloat) =
        sWarp[tid] = accV
        hippoSyncthreads()
        var stride = GpuWarpSize shr 1
        while stride > 0:
          if lane < stride:
            sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
          hippoSyncthreads()
          stride = stride shr 1
        if lane == 0 and validK:
          sTmp[(ltBase + mOff) * r + warpId] = sWarp[tid]
        hippoSyncthreads()
      redGuCpu(0, acc0)
      if mLen > 1: redGuCpu(1, acc1)
      if mLen > 2: redGuCpu(2, acc2)
      if mLen > 3: redGuCpu(3, acc3)
    ltBase = ltBase + 4
  hippoSyncthreads()

  let o4 = tid * 4
  if o4 + 3 >= outD:
    return
  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)

  template loadB4Gu(kIdx: int): uint64 =
    when declared(hippoLoadU64):
      hippoLoadU64Aligned(addr bTU8[(int64(kIdx) * int64(outD) + int64(o4)) * 2'i64])
    else:
      let bT = cast[ptr UncheckedArray[uint16]](bTU8)
      let bo = kIdx * outD + o4
      uint64(bT[bo]) or (uint64(bT[bo + 1]) shl 16'u64) or
        (uint64(bT[bo + 2]) shl 32'u64) or (uint64(bT[bo + 3]) shl 48'u64)

  let bp0 = if r > 0: loadB4Gu(0) else: 0'u64
  let bp1 = if r > 1: loadB4Gu(1) else: 0'u64
  let bp2 = if r > 2: loadB4Gu(2) else: 0'u64
  let bp3 = if r > 3: loadB4Gu(3) else: 0'u64
  let bp4 = if r > 4: loadB4Gu(4) else: 0'u64
  let bp5 = if r > 5: loadB4Gu(5) else: 0'u64
  let bp6 = if r > 6: loadB4Gu(6) else: 0'u64
  let bp7 = if r > 7: loadB4Gu(7) else: 0'u64

  template accKGu(kIdx: static int, pk: uint64, tBase: int, a0, a1, a2, a3: var cfloat) =
    if r > kIdx:
      let tv = sTmp[tBase + kIdx]
      when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaHalf4FmaBroadcastDev):
        wmmaHalf4FmaBroadcastDev(pk, tv, addr a0, addr a1, addr a2, addr a3)
      else:
        a0 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
        a1 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
        a2 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
        a3 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)

  for lt in 0 ..< cnt:
    let tBase = lt * r
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    accKGu(0, bp0, tBase, a0, a1, a2, a3)
    accKGu(1, bp1, tBase, a0, a1, a2, a3)
    accKGu(2, bp2, tBase, a0, a1, a2, a3)
    accKGu(3, bp3, tBase, a0, a1, a2, a3)
    accKGu(4, bp4, tBase, a0, a1, a2, a3)
    accKGu(5, bp5, tBase, a0, a1, a2, a3)
    accKGu(6, bp6, tBase, a0, a1, a2, a3)
    accKGu(7, bp7, tBase, a0, a1, a2, a3)
    let dstOff = int64(sPair[lt]) * int64(outD) + int64(o4)
    when declared(wmmaStoreF32x4Dev):
      wmmaStoreF32x4Dev(addr outArr[dstOff], scale * a0, scale * a1, scale * a2, scale * a3)
    elif HippoRuntime in ["HIP", "CUDA"]:
      cast[ptr uint64](addr outArr[dstOff])[] =
        uint64(cast[uint32](scale * a0)) or (uint64(cast[uint32](scale * a1)) shl 32'u64)
      cast[ptr uint64](addr outArr[dstOff + 2'i64])[] =
        uint64(cast[uint32](scale * a2)) or (uint64(cast[uint32](scale * a3)) shl 32'u64)
    else:
      outArr[dstOff] = scale * a0
      outArr[dstOff + 1'i64] = scale * a1
      outArr[dstOff + 2'i64] = scale * a2
      outArr[dstOff + 3'i64] = scale * a3

proc moeLoraGroupedMetaDownFusedVec8F16Kernel(dstOut, x, aBank, bTBank, grpMeta, weightsData: pointer,
                                              inDim, outDim, rank, topK, weightStride, pairSlotStride,
                                              metaStride, xIsFp16, dstIsPairOut: cint,
                                              scale: cfloat) {.hippoGlobal.} =
  ## Opt #154: Single-launch fused A+B grpMeta Down routed-MoE LoRA (r<=8, cnt<=32, outDim<=2048, zero global tmp).
  var sTok {.hippoShared.}: array[32, cint]
  var sRow {.hippoShared.}: array[32, cint]
  var sW {.hippoShared.}: array[32, cfloat]
  var sTmp {.hippoShared.}: array[256, cfloat]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0 or cnt > 32:
    return

  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let r = int(rank)
  let inD = int(inDim)
  let outD = int(outDim)
  let ws = int(weightStride)
  let ps = int(pairSlotStride)
  let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sTok[tid] = cint(tok)
    sRow[tid] = cint(tok * ps + slot)
    sW[tid] = scale * wArr[tok * ws + slot]
  hippoSyncthreads()

  let validK = warpId < r
  let aOffBytes = (int64(e) * int64(r) + int64(if validK: warpId else: 0)) * int64(inD) * int64(sizeof(uint16))
  let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
  let n4 = inD shr 2

  var ltBase = 0
  while ltBase < cnt:
    let mLen = min(4, cnt - ltBase)
    var acc0 = 0.0'f32; var acc1 = 0.0'f32; var acc2 = 0.0'f32; var acc3 = 0.0'f32
    let rIdx0 = int(sRow[ltBase])
    let rIdx1 = if mLen > 1: int(sRow[ltBase + 1]) else: 0
    let rIdx2 = if mLen > 2: int(sRow[ltBase + 2]) else: 0
    let rIdx3 = if mLen > 3: int(sRow[ltBase + 3]) else: 0
    if validK:
      if xIsFp16 != 0'i32 and (inD and 7) == 0 and (HippoRuntime == "CUDA" or (HasWmma16 and declared(wmmaFdot2Dev))):
        when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(wmmaLoadU64PairDev):
          let n8 = inD shr 3
          var i = lane
          while i < n8:
            let byteOff = i shl 4
            var pLo, pHi: uint64
            wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
            let p01 = uint32(pLo and 0xFFFF_FFFF'u64)
            let p23 = uint32(pLo shr 32'u64)
            let p45 = uint32(pHi and 0xFFFF_FFFF'u64)
            let p67 = uint32(pHi shr 32'u64)
            template dotDnHip128(rowIdx: int, accV: var cfloat) =
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              var xLo, xHi: uint64
              wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
              accV = wmmaFdot2Dev(p01, uint32(xLo and 0xFFFF_FFFF'u64), accV)
              accV = wmmaFdot2Dev(p23, uint32(xLo shr 32'u64), accV)
              accV = wmmaFdot2Dev(p45, uint32(xHi and 0xFFFF_FFFF'u64), accV)
              accV = wmmaFdot2Dev(p67, uint32(xHi shr 32'u64), accV)
            dotDnHip128(rIdx0, acc0)
            if mLen > 1: dotDnHip128(rIdx1, acc1)
            if mLen > 2: dotDnHip128(rIdx2, acc2)
            if mLen > 3: dotDnHip128(rIdx3, acc3)
            i = i + GpuWarpSize
        elif HippoRuntime == "CUDA" and declared(wmmaLoadU64PairDev) and declared(wmmaUnpackHalf4F32Dev) and declared(wmmaHalf4DotF32Dev):
          let n8 = inD shr 3
          var i = lane
          while i < n8:
            let byteOff = i shl 4
            var pLo, pHi: uint64
            wmmaLoadU64PairDev(addr aRowU8[byteOff], addr pLo, addr pHi)
            var a0, a1, a2, a3, a4, a5, a6, a7: cfloat
            wmmaUnpackHalf4F32Dev(pLo, addr a0, addr a1, addr a2, addr a3)
            wmmaUnpackHalf4F32Dev(pHi, addr a4, addr a5, addr a6, addr a7)
            template dotDnCuda128(rowIdx: int, accV: var cfloat) =
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              var xLo, xHi: uint64
              wmmaLoadU64PairDev(addr xRowU8[byteOff], addr xLo, addr xHi)
              accV = wmmaHalf4DotF32Dev(xHi, a4, a5, a6, a7, wmmaHalf4DotF32Dev(xLo, a0, a1, a2, a3, accV))
            dotDnCuda128(rIdx0, acc0)
            if mLen > 1: dotDnCuda128(rIdx1, acc1)
            if mLen > 2: dotDnCuda128(rIdx2, acc2)
            if mLen > 3: dotDnCuda128(rIdx3, acc3)
            i = i + GpuWarpSize
      else:
        var i = lane
        while i < n4:
          let off = i shl 2
          when declared(hippoLoadU64):
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
            let p23 = uint32(p64 shr 32'u64)
          else:
            let p01 = hippoLoadU32(addr aRowU8[off * 2])
            let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          if xIsFp16 != 0'i32:
            when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(hippoLoadU64):
              template dotDnHipF16(rowIdx: int, accV: var cfloat) =
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                accV = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                       wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), accV))
              dotDnHipF16(rIdx0, acc0)
              if mLen > 1: dotDnHipF16(rIdx1, acc1)
              if mLen > 2: dotDnHipF16(rIdx2, acc2)
              if mLen > 3: dotDnHipF16(rIdx3, acc3)
            else:
              let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let a1 = hippoHalfToFloat(uint16(p01 shr 16))
              let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let a3 = hippoHalfToFloat(uint16(p23 shr 16))
              template dotDnF16(rowIdx: int, accV: var cfloat) =
                when declared(hippoLoadU64):
                  let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                  let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                  when HippoRuntime == "CUDA" and declared(wmmaHalf4DotF32Dev):
                    accV = wmmaHalf4DotF32Dev(x64, a0, a1, a2, a3, accV)
                  else:
                    let x01 = uint32(x64 and 0xFFFF_FFFF'u64)
                    let x23 = uint32(x64 shr 32'u64)
                    accV = hippoFmaf(hippoHalfToFloat(uint16(x01 and 0xFFFF'u32)), a0,
                           hippoFmaf(hippoHalfToFloat(uint16(x01 shr 16)), a1,
                           hippoFmaf(hippoHalfToFloat(uint16(x23 and 0xFFFF'u32)), a2,
                           hippoFmaf(hippoHalfToFloat(uint16(x23 shr 16)), a3, accV))))
                else:
                  let xRowU16 = cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                  accV = hippoFmaf(hippoHalfToFloat(xRowU16[off]), a0,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 1]), a1,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 2]), a2,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 3]), a3, accV))))
              dotDnF16(rIdx0, acc0)
              if mLen > 1: dotDnF16(rIdx1, acc1)
              if mLen > 2: dotDnF16(rIdx2, acc2)
              if mLen > 3: dotDnF16(rIdx3, acc3)
          else:
            let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let a1 = hippoHalfToFloat(uint16(p01 shr 16))
            let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let a3 = hippoHalfToFloat(uint16(p23 shr 16))
            template dotDnF32(rowIdx: int, accV: var cfloat) =
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              accV = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, accV))))
            dotDnF32(rIdx0, acc0)
            if mLen > 1: dotDnF32(rIdx1, acc1)
            if mLen > 2: dotDnF32(rIdx2, acc2)
            if mLen > 3: dotDnF32(rIdx3, acc3)
          i = i + GpuWarpSize

    when HippoRuntime in ["HIP", "CUDA"]:
      if validK:
        let s0 = warpReduceSum(acc0)
        if lane == 0: sTmp[ltBase * r + warpId] = s0
        if mLen > 1:
          let s1 = warpReduceSum(acc1)
          if lane == 0: sTmp[(ltBase + 1) * r + warpId] = s1
        if mLen > 2:
          let s2 = warpReduceSum(acc2)
          if lane == 0: sTmp[(ltBase + 2) * r + warpId] = s2
        if mLen > 3:
          let s3 = warpReduceSum(acc3)
          if lane == 0: sTmp[(ltBase + 3) * r + warpId] = s3
    else:
      template redDnCpu(mOff: int, accV: cfloat) =
        sWarp[tid] = accV
        hippoSyncthreads()
        var stride = GpuWarpSize shr 1
        while stride > 0:
          if lane < stride:
            sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
          hippoSyncthreads()
          stride = stride shr 1
        if lane == 0 and validK:
          sTmp[(ltBase + mOff) * r + warpId] = sWarp[tid]
        hippoSyncthreads()
      redDnCpu(0, acc0)
      if mLen > 1: redDnCpu(1, acc1)
      if mLen > 2: redDnCpu(2, acc2)
      if mLen > 3: redDnCpu(3, acc3)
    ltBase = ltBase + 4
  hippoSyncthreads()

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)

  for halfPass in 0 ..< 2:
    let o4 = (halfPass * GpuBlockSize + tid) * 4
    if o4 + 3 < outD:
      template loadB4Dn(kIdx: int): uint64 =
        when declared(hippoLoadU64):
          hippoLoadU64Aligned(addr bTU8[(int64(kIdx) * int64(outD) + int64(o4)) * 2'i64])
        else:
          let bT = cast[ptr UncheckedArray[uint16]](bTU8)
          let bo = kIdx * outD + o4
          uint64(bT[bo]) or (uint64(bT[bo + 1]) shl 16'u64) or
            (uint64(bT[bo + 2]) shl 32'u64) or (uint64(bT[bo + 3]) shl 48'u64)

      let bp0 = if r > 0: loadB4Dn(0) else: 0'u64
      let bp1 = if r > 1: loadB4Dn(1) else: 0'u64
      let bp2 = if r > 2: loadB4Dn(2) else: 0'u64
      let bp3 = if r > 3: loadB4Dn(3) else: 0'u64
      let bp4 = if r > 4: loadB4Dn(4) else: 0'u64
      let bp5 = if r > 5: loadB4Dn(5) else: 0'u64
      let bp6 = if r > 6: loadB4Dn(6) else: 0'u64
      let bp7 = if r > 7: loadB4Dn(7) else: 0'u64

      template accKDn(kIdx: static int, pk: uint64, tBase: int, a0, a1, a2, a3: var cfloat) =
        if r > kIdx:
          let tv = sTmp[tBase + kIdx]
          when HippoRuntime in ["HIP", "CUDA"] and declared(wmmaHalf4FmaBroadcastDev):
            wmmaHalf4FmaBroadcastDev(pk, tv, addr a0, addr a1, addr a2, addr a3)
          else:
            a0 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
            a1 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
            a2 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
            a3 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)

      for lt in 0 ..< cnt:
        let tBase = lt * r
        var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
        accKDn(0, bp0, tBase, a0, a1, a2, a3)
        accKDn(1, bp1, tBase, a0, a1, a2, a3)
        accKDn(2, bp2, tBase, a0, a1, a2, a3)
        accKDn(3, bp3, tBase, a0, a1, a2, a3)
        accKDn(4, bp4, tBase, a0, a1, a2, a3)
        accKDn(5, bp5, tBase, a0, a1, a2, a3)
        accKDn(6, bp6, tBase, a0, a1, a2, a3)
        accKDn(7, bp7, tBase, a0, a1, a2, a3)
        let wv = sW[lt]
        if dstIsPairOut != 0'i32:
          let off = int64(sRow[lt]) * int64(outD) + int64(o4)
          var c0, c1, c2, c3: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4Aligned(addr dstArr[off], c0, c1, c2, c3)
          else:
            c0 = dstArr[off]; c1 = dstArr[off + 1'i64]; c2 = dstArr[off + 2'i64]; c3 = dstArr[off + 3'i64]
          when declared(wmmaStoreF32x4Dev):
            wmmaStoreF32x4Dev(addr dstArr[off],
                              hippoFmaf(wv, a0, c0), hippoFmaf(wv, a1, c1),
                              hippoFmaf(wv, a2, c2), hippoFmaf(wv, a3, c3))
          elif HippoRuntime in ["HIP", "CUDA"]:
            cast[ptr uint64](addr dstArr[off])[] =
              uint64(cast[uint32](hippoFmaf(wv, a0, c0))) or
              (uint64(cast[uint32](hippoFmaf(wv, a1, c1))) shl 32'u64)
            cast[ptr uint64](addr dstArr[off + 2'i64])[] =
              uint64(cast[uint32](hippoFmaf(wv, a2, c2))) or
              (uint64(cast[uint32](hippoFmaf(wv, a3, c3))) shl 32'u64)
          else:
            dstArr[off] = hippoFmaf(wv, a0, c0)
            dstArr[off + 1'i64] = hippoFmaf(wv, a1, c1)
            dstArr[off + 2'i64] = hippoFmaf(wv, a2, c2)
            dstArr[off + 3'i64] = hippoFmaf(wv, a3, c3)
        else:
          let off = int64(sTok[lt]) * int64(outD) + int64(o4)
          loraAtomicAddF32(addr dstArr[off], wv * a0)
          loraAtomicAddF32(addr dstArr[off + 1'i64], wv * a1)
          loraAtomicAddF32(addr dstArr[off + 2'i64], wv * a2)
          loraAtomicAddF32(addr dstArr[off + 3'i64], wv * a3)

proc moeLoraGroupedMetaGateUpWithShFusedVec4F16Kernel(
    outDelta, shOutGateUp, x, aBank, bTBank, grpMeta, shAG, shBTG, shAU, shBTU: pointer,
    inDim, outDim, rank, topK, metaStride, maxGroups, xIsFp16: cint,
    shOutDim, shRankG, shRankU, seqLen: cint,
    scale, shScaleG, shScaleU: cfloat) {.hippoGlobal.} =
  ## Opt #175: Single-launch combined routed-MoE Gate+Up (r<=8) + shared-expert Gate+Up (r<=32, 4 tok/blk, zero global tmp) LoRA.
  var sRow {.hippoShared.}: array[32, cint]
  var sPair {.hippoShared.}: array[32, cint]
  var sTmp {.hippoShared.}: array[256, cfloat]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let inD = int(inDim)
  let n4 = inD shr 2
  let g = cint(blockIdx.y)

  if g >= maxGroups:
    let shIdx = int(g - maxGroups)
    let nTokBlks = (int(seqLen) + 3) div 4
    let isUp = shIdx >= nTokBlks
    let tBlk = if isUp: shIdx - nTokBlks else: shIdx
    let tBase = tBlk * 4
    let mTok = min(4, int(seqLen) - tBase)
    if mTok <= 0:
      return
    let r = if isUp: int(shRankU) else: int(shRankG)
    let outD = int(shOutDim)
    let halfOff = if isUp: outD else: 0
    let o4 = tid * 4
    let outArr = cast[ptr UncheckedArray[cfloat]](shOutGateUp)
    if r <= 0:
      if o4 + 3 < outD:
        for lt in 0 ..< mTok:
          let dstOff = int64(tBase + lt) * int64(2 * outD) + int64(halfOff + o4)
          when declared(wmmaStoreF32x4Dev):
            wmmaStoreF32x4Dev(addr outArr[dstOff], 0.0'f32, 0.0'f32, 0.0'f32, 0.0'f32)
          else:
            outArr[dstOff] = 0.0'f32; outArr[dstOff + 1'i64] = 0.0'f32
            outArr[dstOff + 2'i64] = 0.0'f32; outArr[dstOff + 3'i64] = 0.0'f32
      return
    let aBasePtr = if isUp: shAU else: shAG
    let bTBasePtr = if isUp: shBTU else: shBTG
    let sc = if isUp: shScaleU else: shScaleG

    var kPass = 0
    while kPass < r:
      let k = kPass + warpId
      var a0t = 0.0'f32; var a1t = 0.0'f32; var a2t = 0.0'f32; var a3t = 0.0'f32
      if k < r:
        let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBasePtr) + uint(int64(k) * int64(inD) * 2'i64))
        var i = lane
        while i < n4:
          let off = i shl 2
          when declared(hippoLoadU64):
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
            let p23 = uint32(p64 shr 32'u64)
          else:
            let p01 = hippoLoadU32(addr aRowU8[off * 2])
            let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          if xIsFp16 != 0'i32:
            when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(hippoLoadU64):
              template dotShF16(mIdx: int, accV: var cfloat) =
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(tBase + mIdx) * int64(inD) * 2'i64))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                accV = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                       wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), accV))
              dotShF16(0, a0t)
              if mTok > 1: dotShF16(1, a1t)
              if mTok > 2: dotShF16(2, a2t)
              if mTok > 3: dotShF16(3, a3t)
            else:
              let av0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let av1 = hippoHalfToFloat(uint16(p01 shr 16))
              let av2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let av3 = hippoHalfToFloat(uint16(p23 shr 16))
              template dotShF16S(mIdx: int, accV: var cfloat) =
                when declared(hippoLoadU64):
                  let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(tBase + mIdx) * int64(inD) * 2'i64))
                  let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                  accV = hippoFmaf(hippoHalfToFloat(uint16(x64 and 0xFFFF'u64)), av0,
                         hippoFmaf(hippoHalfToFloat(uint16((x64 shr 16'u64) and 0xFFFF'u64)), av1,
                         hippoFmaf(hippoHalfToFloat(uint16((x64 shr 32'u64) and 0xFFFF'u64)), av2,
                         hippoFmaf(hippoHalfToFloat(uint16(x64 shr 48'u64)), av3, accV))))
                else:
                  let xRowU16 = cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(tBase + mIdx) * int64(inD) * 2'i64))
                  accV = hippoFmaf(hippoHalfToFloat(xRowU16[off]), av0,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 1]), av1,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 2]), av2,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 3]), av3, accV))))
              dotShF16S(0, a0t)
              if mTok > 1: dotShF16S(1, a1t)
              if mTok > 2: dotShF16S(2, a2t)
              if mTok > 3: dotShF16S(3, a3t)
          else:
            let av0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let av1 = hippoHalfToFloat(uint16(p01 shr 16))
            let av2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let av3 = hippoHalfToFloat(uint16(p23 shr 16))
            template dotShF32(mIdx: int, accV: var cfloat) =
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(tBase + mIdx) * int64(inD) * 4'i64))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              accV = hippoFmaf(x0, av0, hippoFmaf(x1, av1, hippoFmaf(x2, av2, hippoFmaf(x3, av3, accV))))
            dotShF32(0, a0t)
            if mTok > 1: dotShF32(1, a1t)
            if mTok > 2: dotShF32(2, a2t)
            if mTok > 3: dotShF32(3, a3t)
          i = i + GpuWarpSize
      when HippoRuntime in ["HIP", "CUDA"]:
        if k < r:
          let s0 = warpReduceSum(a0t)
          if lane == 0: sTmp[0 * r + k] = s0
          if mTok > 1:
            let s1 = warpReduceSum(a1t)
            if lane == 0: sTmp[1 * r + k] = s1
          if mTok > 2:
            let s2 = warpReduceSum(a2t)
            if lane == 0: sTmp[2 * r + k] = s2
          if mTok > 3:
            let s3 = warpReduceSum(a3t)
            if lane == 0: sTmp[3 * r + k] = s3
      else:
        template redShCpu(mIdx: int, accV: cfloat) =
          sWarp[tid] = accV
          hippoSyncthreads()
          var st = GpuWarpSize shr 1
          while st > 0:
            if lane < st: sWarp[tid] = sWarp[tid] + sWarp[tid + st]
            hippoSyncthreads()
            st = st shr 1
          if lane == 0 and k < r:
            sTmp[mIdx * r + k] = sWarp[tid]
          hippoSyncthreads()
        redShCpu(0, a0t)
        if mTok > 1: redShCpu(1, a1t)
        if mTok > 2: redShCpu(2, a2t)
        if mTok > 3: redShCpu(3, a3t)
      kPass = kPass + GpuWarpsPerBlock
    hippoSyncthreads()

    if o4 + 3 >= outD:
      return
    let bTU8 = cast[ptr UncheckedArray[uint8]](bTBasePtr)
    var o00 = 0.0'f32; var o01 = 0.0'f32; var o02 = 0.0'f32; var o03 = 0.0'f32
    var o10 = 0.0'f32; var o11 = 0.0'f32; var o12 = 0.0'f32; var o13 = 0.0'f32
    var o20 = 0.0'f32; var o21 = 0.0'f32; var o22 = 0.0'f32; var o23 = 0.0'f32
    var o30 = 0.0'f32; var o31 = 0.0'f32; var o32 = 0.0'f32; var o33 = 0.0'f32
    for k in 0 ..< r:
      when declared(hippoLoadU64):
        let pk = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
        let b0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
        let b1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
        let b2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
        let b3 = hippoHalfToFloat(uint16(pk shr 48'u64))
      else:
        let bT = cast[ptr UncheckedArray[uint16]](bTU8)
        let bo = k * outD + o4
        let b0 = hippoHalfToFloat(bT[bo]); let b1 = hippoHalfToFloat(bT[bo + 1])
        let b2 = hippoHalfToFloat(bT[bo + 2]); let b3 = hippoHalfToFloat(bT[bo + 3])
      let t0 = sTmp[0 * r + k]
      o00 = hippoFmaf(t0, b0, o00); o01 = hippoFmaf(t0, b1, o01)
      o02 = hippoFmaf(t0, b2, o02); o03 = hippoFmaf(t0, b3, o03)
      if mTok > 1:
        let t1 = sTmp[1 * r + k]
        o10 = hippoFmaf(t1, b0, o10); o11 = hippoFmaf(t1, b1, o11)
        o12 = hippoFmaf(t1, b2, o12); o13 = hippoFmaf(t1, b3, o13)
      if mTok > 2:
        let t2 = sTmp[2 * r + k]
        o20 = hippoFmaf(t2, b0, o20); o21 = hippoFmaf(t2, b1, o21)
        o22 = hippoFmaf(t2, b2, o22); o23 = hippoFmaf(t2, b3, o23)
      if mTok > 3:
        let t3 = sTmp[3 * r + k]
        o30 = hippoFmaf(t3, b0, o30); o31 = hippoFmaf(t3, b1, o31)
        o32 = hippoFmaf(t3, b2, o32); o33 = hippoFmaf(t3, b3, o33)
    template storeShGu4(ltIdx: int, v0, v1, v2, v3: cfloat) =
      let dstOff = int64(tBase + ltIdx) * int64(2 * outD) + int64(halfOff + o4)
      when declared(wmmaStoreF32x4Dev):
        wmmaStoreF32x4Dev(addr outArr[dstOff], sc * v0, sc * v1, sc * v2, sc * v3)
      elif HippoRuntime in ["HIP", "CUDA"]:
        cast[ptr uint64](addr outArr[dstOff])[] =
          uint64(cast[uint32](sc * v0)) or (uint64(cast[uint32](sc * v1)) shl 32'u64)
        cast[ptr uint64](addr outArr[dstOff + 2'i64])[] =
          uint64(cast[uint32](sc * v2)) or (uint64(cast[uint32](sc * v3)) shl 32'u64)
      else:
        outArr[dstOff] = sc * v0; outArr[dstOff + 1'i64] = sc * v1
        outArr[dstOff + 2'i64] = sc * v2; outArr[dstOff + 3'i64] = sc * v3
    storeShGu4(0, o00, o01, o02, o03)
    if mTok > 1: storeShGu4(1, o10, o11, o12, o13)
    if mTok > 2: storeShGu4(2, o20, o21, o22, o23)
    if mTok > 3: storeShGu4(3, o30, o31, o32, o33)
    return

  if rank <= 0'i32:
    return
  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0 or cnt > 32:
    return
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sRow[tid] = cint(tok)
    sPair[tid] = cint(tok * tk + slot)
  hippoSyncthreads()

  let validK = warpId < r
  let aOffBytes = (int64(e) * int64(r) + int64(if validK: warpId else: 0)) * int64(inD) * int64(sizeof(uint16))
  let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))

  var ltBase = 0
  while ltBase < cnt:
    let mLen = min(LoraGroupChunkM, cnt - ltBase)
    var acc {.noinit.}: array[LoraGroupChunkM, cfloat]
    for m in 0 ..< LoraGroupChunkM:
      acc[m] = 0.0'f32
    if validK:
      var i = lane
      while i < n4:
        let off = i shl 2
        when declared(hippoLoadU64):
          let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
          let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
          let p23 = uint32(p64 shr 32'u64)
        else:
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
        if xIsFp16 != 0'i32:
          when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(hippoLoadU64):
            for m in 0 ..< mLen:
              let rowIdx = int(sRow[ltBase + m])
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
              acc[m] = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                       wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), acc[m]))
          else:
            let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let a1 = hippoHalfToFloat(uint16(p01 shr 16))
            let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let a3 = hippoHalfToFloat(uint16(p23 shr 16))
            for m in 0 ..< mLen:
              let rowIdx = int(sRow[ltBase + m])
              when declared(hippoLoadU64):
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                acc[m] = hippoFmaf(hippoHalfToFloat(uint16(x64 and 0xFFFF'u64)), a0,
                         hippoFmaf(hippoHalfToFloat(uint16((x64 shr 16'u64) and 0xFFFF'u64)), a1,
                         hippoFmaf(hippoHalfToFloat(uint16((x64 shr 32'u64) and 0xFFFF'u64)), a2,
                         hippoFmaf(hippoHalfToFloat(uint16(x64 shr 48'u64)), a3, acc[m]))))
              else:
                let xRowU16 = cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                acc[m] = hippoFmaf(hippoHalfToFloat(xRowU16[off]), a0,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 1]), a1,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 2]), a2,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 3]), a3, acc[m]))))
        else:
          let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
          let a1 = hippoHalfToFloat(uint16(p01 shr 16))
          let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
          let a3 = hippoHalfToFloat(uint16(p23 shr 16))
          for m in 0 ..< mLen:
            let rowIdx = int(sRow[ltBase + m])
            let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
            var x0, x1, x2, x3: cfloat
            when declared(hippoLoadF32x4):
              hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
            else:
              x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
            acc[m] = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc[m]))))
        i = i + GpuWarpSize

    when HippoRuntime in ["HIP", "CUDA"]:
      if validK:
        for m in 0 ..< mLen:
          let s = warpReduceSum(acc[m])
          if lane == 0:
            sTmp[(ltBase + m) * r + warpId] = s
    else:
      for m in 0 ..< mLen:
        sWarp[tid] = acc[m]
        hippoSyncthreads()
        var stride = GpuWarpSize shr 1
        while stride > 0:
          if lane < stride:
            sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
          hippoSyncthreads()
          stride = stride shr 1
        if lane == 0 and validK:
          sTmp[(ltBase + m) * r + warpId] = sWarp[tid]
        hippoSyncthreads()
    ltBase = ltBase + LoraGroupChunkM
  hippoSyncthreads()

  let o4 = tid * 4
  if o4 + 3 >= outD:
    return
  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))
  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)

  template loadB4GuS(kIdx: int): uint64 =
    when declared(hippoLoadU64):
      hippoLoadU64Aligned(addr bTU8[(int64(kIdx) * int64(outD) + int64(o4)) * 2'i64])
    else:
      let bT = cast[ptr UncheckedArray[uint16]](bTU8)
      let bo = kIdx * outD + o4
      uint64(bT[bo]) or (uint64(bT[bo + 1]) shl 16'u64) or
        (uint64(bT[bo + 2]) shl 32'u64) or (uint64(bT[bo + 3]) shl 48'u64)

  let bp0 = if r > 0: loadB4GuS(0) else: 0'u64
  let bp1 = if r > 1: loadB4GuS(1) else: 0'u64
  let bp2 = if r > 2: loadB4GuS(2) else: 0'u64
  let bp3 = if r > 3: loadB4GuS(3) else: 0'u64
  let bp4 = if r > 4: loadB4GuS(4) else: 0'u64
  let bp5 = if r > 5: loadB4GuS(5) else: 0'u64
  let bp6 = if r > 6: loadB4GuS(6) else: 0'u64
  let bp7 = if r > 7: loadB4GuS(7) else: 0'u64

  template accKGuS(kIdx: static int, pk: uint64, tBase: int, a0, a1, a2, a3: var cfloat) =
    if r > kIdx:
      let tv = sTmp[tBase + kIdx]
      a0 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
      a1 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
      a2 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
      a3 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)

  for lt in 0 ..< cnt:
    let tBase = lt * r
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    accKGuS(0, bp0, tBase, a0, a1, a2, a3)
    accKGuS(1, bp1, tBase, a0, a1, a2, a3)
    accKGuS(2, bp2, tBase, a0, a1, a2, a3)
    accKGuS(3, bp3, tBase, a0, a1, a2, a3)
    accKGuS(4, bp4, tBase, a0, a1, a2, a3)
    accKGuS(5, bp5, tBase, a0, a1, a2, a3)
    accKGuS(6, bp6, tBase, a0, a1, a2, a3)
    accKGuS(7, bp7, tBase, a0, a1, a2, a3)
    let dstOff = int64(sPair[lt]) * int64(outD) + int64(o4)
    when declared(wmmaStoreF32x4Dev):
      wmmaStoreF32x4Dev(addr outArr[dstOff], scale * a0, scale * a1, scale * a2, scale * a3)
    elif HippoRuntime in ["HIP", "CUDA"]:
      cast[ptr uint64](addr outArr[dstOff])[] =
        uint64(cast[uint32](scale * a0)) or (uint64(cast[uint32](scale * a1)) shl 32'u64)
      cast[ptr uint64](addr outArr[dstOff + 2'i64])[] =
        uint64(cast[uint32](scale * a2)) or (uint64(cast[uint32](scale * a3)) shl 32'u64)
    else:
      outArr[dstOff] = scale * a0
      outArr[dstOff + 1'i64] = scale * a1
      outArr[dstOff + 2'i64] = scale * a2
      outArr[dstOff + 3'i64] = scale * a3

proc moeLoraGroupedMetaDownWithShFusedVec4F16Kernel(
    dstOut, x, aBank, bTBank, grpMeta, weightsData, shA, shBT: pointer,
    inDim, outDim, rank, topK, weightStride, pairSlotStride,
    metaStride, maxGroups, xIsFp16, dstIsPairOut: cint,
    shRank, shSlotIdx, seqLen: cint,
    scale, shScale: cfloat) {.hippoGlobal.} =
  ## Opt #175: Single-launch 2x-grid (1024 cols/block) combined routed-MoE Down (r<=8) + shared-expert Down (r<=32, 4 tok/blk, zero global tmp) LoRA.
  var sTok {.hippoShared.}: array[32, cint]
  var sRow {.hippoShared.}: array[32, cint]
  var sW {.hippoShared.}: array[32, cfloat]
  var sTmp {.hippoShared.}: array[256, cfloat]
  when HippoRuntime notin ["HIP", "CUDA"]:
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let inD = int(inDim)
  let outD = int(outDim)
  let ws = int(weightStride)
  let ps = int(pairSlotStride)
  let n4 = inD shr 2
  let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)
  let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)
  let o4 = (int(blockIdx.x) * GpuBlockSize + tid) * 4
  let g = cint(blockIdx.y)

  if g >= maxGroups:
    let tBlk = int(g - maxGroups)
    let tBase = tBlk * 4
    let mTok = min(4, int(seqLen) - tBase)
    let r = int(shRank)
    if mTok <= 0 or r <= 0:
      return
    let sSlot = int(shSlotIdx)
    if tid < mTok:
      sW[tid] = shScale * wArr[(tBase + tid) * ws + sSlot]
    hippoSyncthreads()

    var kPass = 0
    while kPass < r:
      let k = kPass + warpId
      var a0t = 0.0'f32; var a1t = 0.0'f32; var a2t = 0.0'f32; var a3t = 0.0'f32
      if k < r:
        let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](shA) + uint(int64(k) * int64(inD) * 2'i64))
        var i = lane
        while i < n4:
          let off = i shl 2
          when declared(hippoLoadU64):
            let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
            let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
            let p23 = uint32(p64 shr 32'u64)
          else:
            let p01 = hippoLoadU32(addr aRowU8[off * 2])
            let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          if xIsFp16 != 0'i32:
            when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(hippoLoadU64):
              template dotShDnF16(mIdx: int, accV: var cfloat) =
                let rowIdx = (tBase + mIdx) * ps + sSlot
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * 2'i64))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                accV = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                       wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), accV))
              dotShDnF16(0, a0t)
              if mTok > 1: dotShDnF16(1, a1t)
              if mTok > 2: dotShDnF16(2, a2t)
              if mTok > 3: dotShDnF16(3, a3t)
            else:
              let av0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let av1 = hippoHalfToFloat(uint16(p01 shr 16))
              let av2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let av3 = hippoHalfToFloat(uint16(p23 shr 16))
              template dotShDnF16S(mIdx: int, accV: var cfloat) =
                let rowIdx = (tBase + mIdx) * ps + sSlot
                when declared(hippoLoadU64):
                  let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * 2'i64))
                  let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                  accV = hippoFmaf(hippoHalfToFloat(uint16(x64 and 0xFFFF'u64)), av0,
                         hippoFmaf(hippoHalfToFloat(uint16((x64 shr 16'u64) and 0xFFFF'u64)), av1,
                         hippoFmaf(hippoHalfToFloat(uint16((x64 shr 32'u64) and 0xFFFF'u64)), av2,
                         hippoFmaf(hippoHalfToFloat(uint16(x64 shr 48'u64)), av3, accV))))
                else:
                  let xRowU16 = cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * 2'i64))
                  accV = hippoFmaf(hippoHalfToFloat(xRowU16[off]), av0,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 1]), av1,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 2]), av2,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 3]), av3, accV))))
              dotShDnF16S(0, a0t)
              if mTok > 1: dotShDnF16S(1, a1t)
              if mTok > 2: dotShDnF16S(2, a2t)
              if mTok > 3: dotShDnF16S(3, a3t)
          else:
            let av0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let av1 = hippoHalfToFloat(uint16(p01 shr 16))
            let av2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let av3 = hippoHalfToFloat(uint16(p23 shr 16))
            template dotShDnF32(mIdx: int, accV: var cfloat) =
              let rowIdx = (tBase + mIdx) * ps + sSlot
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * 4'i64))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              accV = hippoFmaf(x0, av0, hippoFmaf(x1, av1, hippoFmaf(x2, av2, hippoFmaf(x3, av3, accV))))
            dotShDnF32(0, a0t)
            if mTok > 1: dotShDnF32(1, a1t)
            if mTok > 2: dotShDnF32(2, a2t)
            if mTok > 3: dotShDnF32(3, a3t)
          i = i + GpuWarpSize
      when HippoRuntime in ["HIP", "CUDA"]:
        if k < r:
          let s0 = warpReduceSum(a0t)
          if lane == 0: sTmp[0 * r + k] = s0
          if mTok > 1:
            let s1 = warpReduceSum(a1t)
            if lane == 0: sTmp[1 * r + k] = s1
          if mTok > 2:
            let s2 = warpReduceSum(a2t)
            if lane == 0: sTmp[2 * r + k] = s2
          if mTok > 3:
            let s3 = warpReduceSum(a3t)
            if lane == 0: sTmp[3 * r + k] = s3
      else:
        template redShDnCpu(mIdx: int, accV: cfloat) =
          sWarp[tid] = accV
          hippoSyncthreads()
          var st = GpuWarpSize shr 1
          while st > 0:
            if lane < st: sWarp[tid] = sWarp[tid] + sWarp[tid + st]
            hippoSyncthreads()
            st = st shr 1
          if lane == 0 and k < r:
            sTmp[mIdx * r + k] = sWarp[tid]
          hippoSyncthreads()
        redShDnCpu(0, a0t)
        if mTok > 1: redShDnCpu(1, a1t)
        if mTok > 2: redShDnCpu(2, a2t)
        if mTok > 3: redShDnCpu(3, a3t)
      kPass = kPass + GpuWarpsPerBlock
    hippoSyncthreads()

    if o4 + 3 >= outD:
      return
    let bTU8 = cast[ptr UncheckedArray[uint8]](shBT)
    var o00 = 0.0'f32; var o01 = 0.0'f32; var o02 = 0.0'f32; var o03 = 0.0'f32
    var o10 = 0.0'f32; var o11 = 0.0'f32; var o12 = 0.0'f32; var o13 = 0.0'f32
    var o20 = 0.0'f32; var o21 = 0.0'f32; var o22 = 0.0'f32; var o23 = 0.0'f32
    var o30 = 0.0'f32; var o31 = 0.0'f32; var o32 = 0.0'f32; var o33 = 0.0'f32
    for k in 0 ..< r:
      when declared(hippoLoadU64):
        let pk = hippoLoadU64Aligned(addr bTU8[(int64(k) * int64(outD) + int64(o4)) * 2'i64])
        let b0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
        let b1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
        let b2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
        let b3 = hippoHalfToFloat(uint16(pk shr 48'u64))
      else:
        let bT = cast[ptr UncheckedArray[uint16]](bTU8)
        let bo = k * outD + o4
        let b0 = hippoHalfToFloat(bT[bo]); let b1 = hippoHalfToFloat(bT[bo + 1])
        let b2 = hippoHalfToFloat(bT[bo + 2]); let b3 = hippoHalfToFloat(bT[bo + 3])
      let t0 = sTmp[0 * r + k]
      o00 = hippoFmaf(t0, b0, o00); o01 = hippoFmaf(t0, b1, o01)
      o02 = hippoFmaf(t0, b2, o02); o03 = hippoFmaf(t0, b3, o03)
      if mTok > 1:
        let t1 = sTmp[1 * r + k]
        o10 = hippoFmaf(t1, b0, o10); o11 = hippoFmaf(t1, b1, o11)
        o12 = hippoFmaf(t1, b2, o12); o13 = hippoFmaf(t1, b3, o13)
      if mTok > 2:
        let t2 = sTmp[2 * r + k]
        o20 = hippoFmaf(t2, b0, o20); o21 = hippoFmaf(t2, b1, o21)
        o22 = hippoFmaf(t2, b2, o22); o23 = hippoFmaf(t2, b3, o23)
      if mTok > 3:
        let t3 = sTmp[3 * r + k]
        o30 = hippoFmaf(t3, b0, o30); o31 = hippoFmaf(t3, b1, o31)
        o32 = hippoFmaf(t3, b2, o32); o33 = hippoFmaf(t3, b3, o33)
    template emitShDn4(ltIdx: int, v0, v1, v2, v3: cfloat) =
      let wv = sW[ltIdx]
      if dstIsPairOut != 0'i32:
        let off = int64((tBase + ltIdx) * ps + sSlot) * int64(outD) + int64(o4)
        var c0, c1, c2, c3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4Aligned(addr dstArr[off], c0, c1, c2, c3)
        else:
          c0 = dstArr[off]; c1 = dstArr[off + 1'i64]; c2 = dstArr[off + 2'i64]; c3 = dstArr[off + 3'i64]
        when declared(wmmaStoreF32x4Dev):
          wmmaStoreF32x4Dev(addr dstArr[off],
                            hippoFmaf(wv, v0, c0), hippoFmaf(wv, v1, c1),
                            hippoFmaf(wv, v2, c2), hippoFmaf(wv, v3, c3))
        elif HippoRuntime in ["HIP", "CUDA"]:
          cast[ptr uint64](addr dstArr[off])[] =
            uint64(cast[uint32](hippoFmaf(wv, v0, c0))) or
            (uint64(cast[uint32](hippoFmaf(wv, v1, c1))) shl 32'u64)
          cast[ptr uint64](addr dstArr[off + 2'i64])[] =
            uint64(cast[uint32](hippoFmaf(wv, v2, c2))) or
            (uint64(cast[uint32](hippoFmaf(wv, v3, c3))) shl 32'u64)
        else:
          dstArr[off] = hippoFmaf(wv, v0, c0); dstArr[off + 1'i64] = hippoFmaf(wv, v1, c1)
          dstArr[off + 2'i64] = hippoFmaf(wv, v2, c2); dstArr[off + 3'i64] = hippoFmaf(wv, v3, c3)
      else:
        let off = int64(tBase + ltIdx) * int64(outD) + int64(o4)
        loraAtomicAddF32(addr dstArr[off], wv * v0)
        loraAtomicAddF32(addr dstArr[off + 1'i64], wv * v1)
        loraAtomicAddF32(addr dstArr[off + 2'i64], wv * v2)
        loraAtomicAddF32(addr dstArr[off + 3'i64], wv * v3)
    emitShDn4(0, o00, o01, o02, o03)
    if mTok > 1: emitShDn4(1, o10, o11, o12, o13)
    if mTok > 2: emitShDn4(2, o20, o21, o22, o23)
    if mTok > 3: emitShDn4(3, o30, o31, o32, o33)
    return

  if rank <= 0'i32:
    return
  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0 or cnt > 32:
    return
  let r = int(rank)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sTok[tid] = cint(tok)
    sRow[tid] = cint(tok * ps + slot)
    sW[tid] = scale * wArr[tok * ws + slot]
  hippoSyncthreads()

  let validK = warpId < r
  let aOffBytes = (int64(e) * int64(r) + int64(if validK: warpId else: 0)) * int64(inD) * int64(sizeof(uint16))
  let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))

  var ltBase = 0
  while ltBase < cnt:
    let mLen = min(LoraGroupChunkM, cnt - ltBase)
    var acc {.noinit.}: array[LoraGroupChunkM, cfloat]
    for m in 0 ..< LoraGroupChunkM:
      acc[m] = 0.0'f32
    if validK:
      var i = lane
      while i < n4:
        let off = i shl 2
        when declared(hippoLoadU64):
          let p64 = hippoLoadU64Aligned(addr aRowU8[off * 2])
          let p01 = uint32(p64 and 0xFFFF_FFFF'u64)
          let p23 = uint32(p64 shr 32'u64)
        else:
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
        if xIsFp16 != 0'i32:
          when HippoRuntime != "CUDA" and HasWmma16 and declared(wmmaFdot2Dev) and declared(hippoLoadU64):
            for m in 0 ..< mLen:
              let rowIdx = int(sRow[ltBase + m])
              let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
              let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
              acc[m] = wmmaFdot2Dev(p01, uint32(x64 and 0xFFFF_FFFF'u64),
                       wmmaFdot2Dev(p23, uint32(x64 shr 32'u64), acc[m]))
          else:
            let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let a1 = hippoHalfToFloat(uint16(p01 shr 16))
            let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let a3 = hippoHalfToFloat(uint16(p23 shr 16))
            for m in 0 ..< mLen:
              let rowIdx = int(sRow[ltBase + m])
              when declared(hippoLoadU64):
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x64 = hippoLoadU64Aligned(addr xRowU8[off * 2])
                acc[m] = hippoFmaf(hippoHalfToFloat(uint16(x64 and 0xFFFF'u64)), a0,
                         hippoFmaf(hippoHalfToFloat(uint16((x64 shr 16'u64) and 0xFFFF'u64)), a1,
                         hippoFmaf(hippoHalfToFloat(uint16((x64 shr 32'u64) and 0xFFFF'u64)), a2,
                         hippoFmaf(hippoHalfToFloat(uint16(x64 shr 48'u64)), a3, acc[m]))))
              else:
                let xRowU16 = cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                acc[m] = hippoFmaf(hippoHalfToFloat(xRowU16[off]), a0,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 1]), a1,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 2]), a2,
                         hippoFmaf(hippoHalfToFloat(xRowU16[off + 3]), a3, acc[m]))))
        else:
          let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
          let a1 = hippoHalfToFloat(uint16(p01 shr 16))
          let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
          let a3 = hippoHalfToFloat(uint16(p23 shr 16))
          for m in 0 ..< mLen:
            let rowIdx = int(sRow[ltBase + m])
            let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
            var x0, x1, x2, x3: cfloat
            when declared(hippoLoadF32x4):
              hippoLoadF32x4Aligned(addr xRow[off], x0, x1, x2, x3)
            else:
              x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
            acc[m] = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc[m]))))
        i = i + GpuWarpSize

    when HippoRuntime in ["HIP", "CUDA"]:
      if validK:
        for m in 0 ..< mLen:
          let s = warpReduceSum(acc[m])
          if lane == 0:
            sTmp[(ltBase + m) * r + warpId] = s
    else:
      for m in 0 ..< mLen:
        sWarp[tid] = acc[m]
        hippoSyncthreads()
        var stride = GpuWarpSize shr 1
        while stride > 0:
          if lane < stride:
            sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
          hippoSyncthreads()
          stride = stride shr 1
        if lane == 0 and validK:
          sTmp[(ltBase + m) * r + warpId] = sWarp[tid]
        hippoSyncthreads()
    ltBase = ltBase + LoraGroupChunkM
  hippoSyncthreads()

  if o4 + 3 >= outD:
    return
  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bTU8 = cast[ptr UncheckedArray[uint8]](cast[uint](bTBank) + uint(bOffBytes))

  template loadB4DnS(kIdx: int): uint64 =
    when declared(hippoLoadU64):
      hippoLoadU64Aligned(addr bTU8[(int64(kIdx) * int64(outD) + int64(o4)) * 2'i64])
    else:
      let bT = cast[ptr UncheckedArray[uint16]](bTU8)
      let bo = kIdx * outD + o4
      uint64(bT[bo]) or (uint64(bT[bo + 1]) shl 16'u64) or
        (uint64(bT[bo + 2]) shl 32'u64) or (uint64(bT[bo + 3]) shl 48'u64)

  let bp0 = if r > 0: loadB4DnS(0) else: 0'u64
  let bp1 = if r > 1: loadB4DnS(1) else: 0'u64
  let bp2 = if r > 2: loadB4DnS(2) else: 0'u64
  let bp3 = if r > 3: loadB4DnS(3) else: 0'u64
  let bp4 = if r > 4: loadB4DnS(4) else: 0'u64
  let bp5 = if r > 5: loadB4DnS(5) else: 0'u64
  let bp6 = if r > 6: loadB4DnS(6) else: 0'u64
  let bp7 = if r > 7: loadB4DnS(7) else: 0'u64

  template accKDnS(kIdx: static int, pk: uint64, tBase: int, a0, a1, a2, a3: var cfloat) =
    if r > kIdx:
      let tv = sTmp[tBase + kIdx]
      a0 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk and 0xFFFF'u64)), a0)
      a1 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64)), a1)
      a2 = hippoFmaf(tv, hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64)), a2)
      a3 = hippoFmaf(tv, hippoHalfToFloat(uint16(pk shr 48'u64)), a3)

  for lt in 0 ..< cnt:
    let tBase = lt * r
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    accKDnS(0, bp0, tBase, a0, a1, a2, a3)
    accKDnS(1, bp1, tBase, a0, a1, a2, a3)
    accKDnS(2, bp2, tBase, a0, a1, a2, a3)
    accKDnS(3, bp3, tBase, a0, a1, a2, a3)
    accKDnS(4, bp4, tBase, a0, a1, a2, a3)
    accKDnS(5, bp5, tBase, a0, a1, a2, a3)
    accKDnS(6, bp6, tBase, a0, a1, a2, a3)
    accKDnS(7, bp7, tBase, a0, a1, a2, a3)
    let wv = sW[lt]
    if dstIsPairOut != 0'i32:
      let off = int64(sRow[lt]) * int64(outD) + int64(o4)
      var c0, c1, c2, c3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4Aligned(addr dstArr[off], c0, c1, c2, c3)
      else:
        c0 = dstArr[off]; c1 = dstArr[off + 1'i64]; c2 = dstArr[off + 2'i64]; c3 = dstArr[off + 3'i64]
      when declared(wmmaStoreF32x4Dev):
        wmmaStoreF32x4Dev(addr dstArr[off],
                          hippoFmaf(wv, a0, c0), hippoFmaf(wv, a1, c1),
                          hippoFmaf(wv, a2, c2), hippoFmaf(wv, a3, c3))
      elif HippoRuntime in ["HIP", "CUDA"]:
        cast[ptr uint64](addr dstArr[off])[] =
          uint64(cast[uint32](hippoFmaf(wv, a0, c0))) or
          (uint64(cast[uint32](hippoFmaf(wv, a1, c1))) shl 32'u64)
        cast[ptr uint64](addr dstArr[off + 2'i64])[] =
          uint64(cast[uint32](hippoFmaf(wv, a2, c2))) or
          (uint64(cast[uint32](hippoFmaf(wv, a3, c3))) shl 32'u64)
      else:
        dstArr[off] = hippoFmaf(wv, a0, c0); dstArr[off + 1'i64] = hippoFmaf(wv, a1, c1)
        dstArr[off + 2'i64] = hippoFmaf(wv, a2, c2); dstArr[off + 3'i64] = hippoFmaf(wv, a3, c3)
    else:
      let off = int64(sTok[lt]) * int64(outD) + int64(o4)
      loraAtomicAddF32(addr dstArr[off], wv * a0)
      loraAtomicAddF32(addr dstArr[off + 1'i64], wv * a1)
      loraAtomicAddF32(addr dstArr[off + 2'i64], wv * a2)
      loraAtomicAddF32(addr dstArr[off + 3'i64], wv * a3)

proc gpuMoeLoraGateUpDeltaGroupedMeta*(outDelta, tmp, x, aBank, bTBank, grpMeta: pointer,
                                       inDim, outDim, rank, topK, metaStride, maxGroups: int,
                                       scale: float32, xIsFp16 = false,
                                       stream: HippoStream = nil)
proc gpuMoeLoraDownAddGroupedMeta*(dstOut, tmp, interBuf, aBank, bTBank, grpMeta, weights: pointer,
                                   inDim, outDim, rank, topK, weightStride, interSlotStride,
                                   metaStride, maxGroups: int,
                                   scale: float32, interIsFp16 = true,
                                   dstIsPairOut = false,
                                   stream: HippoStream = nil)

proc gpuMoeLoraGateUpWithShGroupedMeta*(outDelta, shOutGateUp, tmp, x, aBank, bTBank, grpMeta: pointer,
                                        shAG, shBTG, shAU, shBTU: pointer,
                                        inDim, outDim, rank, topK, metaStride, maxGroups: int,
                                        shOutDim, shRankG, shRankU, seqLen: int,
                                        scale, shScaleG, shScaleU: float32,
                                        xIsFp16 = false, stream: HippoStream = nil) =
  ## Opt #175: Compute routed-MoE Gate+Up + shared-expert Gate+Up LoRA deltas in 1 combined launch when eligible.
  let effR = if rank > 0 and scale != 0.0'f32 and aBank != nil and bTBank != nil and outDelta != nil: rank else: 0
  let effShG = if shRankG > 0 and shScaleG != 0.0'f32 and shAG != nil and shBTG != nil and shOutGateUp != nil: shRankG else: 0
  let effShU = if shRankU > 0 and shScaleU != 0.0'f32 and shAU != nil and shBTU != nil and shOutGateUp != nil: shRankU else: 0
  let hasSh = (effShG + effShU) > 0
  if effR <= 0 and not hasSh:
    return
  let routedOk = (effR == 0) or (effR <= 8 and (outDim and 3) == 0 and outDim <= GpuBlockSize * 4 and metaStride <= 34)
  let sharedOk = (not hasSh) or (effShG <= 32 and effShU <= 32 and (shOutDim and 3) == 0 and shOutDim <= GpuBlockSize * 4 and seqLen <= 32)
  if routedOk and sharedOk and (inDim and 3) == 0 and maxGroups > 0 and seqLen > 0:
    let shBlks = if hasSh: 2 * ((seqLen + 3) div 4) else: 0
    let mg = if effR > 0: maxGroups else: 0
    var outP = outDelta; var shOutP = shOutGateUp; var xP = x
    var aP = aBank; var bTP = bTBank; var mP = grpMeta
    var sgA = shAG; var sgBT = shBTG; var suA = shAU; var suBT = shBTU
    var inC = cint(inDim); var outC = cint(outDim); var rC = cint(effR)
    var tkC = cint(topK); var msC = cint(metaStride); var mgC = cint(mg)
    var f16C = cint(if xIsFp16: 1 else: 0)
    var shOutC = cint(shOutDim); var shRGC = cint(effShG); var shRUC = cint(effShU); var seqC = cint(seqLen)
    var scC = cfloat(scale); var shScGC = cfloat(shScaleG); var shScUC = cfloat(shScaleU)
    hippoLaunchKernel(moeLoraGroupedMetaGateUpWithShFusedVec4F16Kernel,
                      gridDim = newDim3(1'u32, uint32(mg + shBlks)),
                      blockDim = newDim3(GpuBlockSize.uint32),
                      stream = stream,
                      args = hippoArgs(outP, shOutP, xP, aP, bTP, mP, sgA, sgBT, suA, suBT,
                                       inC, outC, rC, tkC, msC, mgC, f16C,
                                       shOutC, shRGC, shRUC, seqC,
                                       scC, shScGC, shScUC))
    return
  if effR > 0:
    gpuMoeLoraGateUpDeltaGroupedMeta(outDelta, tmp, x, aBank, bTBank, grpMeta,
                                     inDim, outDim, effR, topK, metaStride, maxGroups,
                                     scale, xIsFp16 = xIsFp16, stream = stream)
  if hasSh:
    gpuLoraWriteGateUpPair(shOutGateUp, tmp, x, shAG, shBTG, shAU, shBTU,
                           inDim, shOutDim, effShG, effShU, seqLen,
                           shScaleG, shScaleU, xIsFp16 = xIsFp16, stream = stream)

proc gpuMoeLoraDownWithShGroupedMeta*(dstOut, tmp, interBuf, aBank, bTBank, grpMeta, weights: pointer,
                                      shA, shBT: pointer,
                                      inDim, outDim, rank, topK, weightStride, interSlotStride,
                                      metaStride, maxGroups: int,
                                      shRank, shSlotIdx, seqLen: int,
                                      scale, shScale: float32,
                                      interIsFp16 = true, dstIsPairOut = false,
                                      stream: HippoStream = nil) =
  ## Opt #175: Add weighted routed-MoE Down + shared-expert Down LoRA deltas in 1 combined 2x-grid launch when eligible.
  let effR = if rank > 0 and scale != 0.0'f32 and aBank != nil and bTBank != nil: rank else: 0
  let effSh = if shRank > 0 and shScale != 0.0'f32 and shA != nil and shBT != nil: shRank else: 0
  if effR <= 0 and effSh <= 0:
    return
  let routedOk = (effR == 0) or (effR <= 8 and metaStride <= 34)
  let sharedOk = (effSh == 0) or (effSh <= 32 and seqLen <= 32)
  if routedOk and sharedOk and (inDim and 3) == 0 and (outDim and 3) == 0 and maxGroups > 0 and seqLen > 0:
    let gridX = uint32(((outDim div 4) + GpuBlockSize - 1) div GpuBlockSize)
    let shBlks = if effSh > 0: (seqLen + 3) div 4 else: 0
    let mg = if effR > 0: maxGroups else: 0
    var dstP = dstOut; var xP = interBuf; var aP = aBank; var bTP = bTBank
    var mP = grpMeta; var wP = weights; var shAP = shA; var shBTP = shBT
    var inC = cint(inDim); var outC = cint(outDim); var rC = cint(effR)
    var tkC = cint(topK); var wsC = cint(weightStride); var xssC = cint(interSlotStride)
    var msC = cint(metaStride); var mgC = cint(mg)
    var f16C = cint(if interIsFp16: 1 else: 0); var dipC = cint(if dstIsPairOut: 1 else: 0)
    var shRC = cint(effSh); var shSlC = cint(shSlotIdx); var seqC = cint(seqLen)
    var scC = cfloat(scale); var shScC = cfloat(shScale)
    hippoLaunchKernel(moeLoraGroupedMetaDownWithShFusedVec4F16Kernel,
                      gridDim = newDim3(gridX, uint32(mg + shBlks)),
                      blockDim = newDim3(GpuBlockSize.uint32),
                      stream = stream,
                      args = hippoArgs(dstP, xP, aP, bTP, mP, wP, shAP, shBTP,
                                       inC, outC, rC, tkC, wsC, xssC, msC, mgC, f16C, dipC,
                                       shRC, shSlC, seqC, scC, shScC))
    return
  if effR > 0:
    gpuMoeLoraDownAddGroupedMeta(dstOut, tmp, interBuf, aBank, bTBank, grpMeta, weights,
                                 inDim, outDim, effR, topK, weightStride, interSlotStride,
                                 metaStride, maxGroups, scale,
                                 interIsFp16 = interIsFp16, dstIsPairOut = dstIsPairOut,
                                 stream = stream)
  if effSh > 0:
    gpuLoraAddWeightedSlot(dstOut, tmp, interBuf, shA, shBT, weights,
                           inDim, outDim, effSh, shSlotIdx, interSlotStride, weightStride,
                           seqLen, shScale, interIsFp16 = interIsFp16, dstIsPairOut = dstIsPairOut,
                           stream = stream)

proc gpuMoeLoraGateUpDeltaGroupedMeta*(outDelta, tmp, x, aBank, bTBank, grpMeta: pointer,
                                       inDim, outDim, rank, topK, metaStride, maxGroups: int,
                                       scale: float32, xIsFp16 = false,
                                       stream: HippoStream = nil) =
  ## Compute routed-MoE Gate+Up LoRA deltas outDelta[tok*topK+slot, outDim] using grpMeta expert groups.
  if rank <= 0 or maxGroups <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let blk = newDim3(GpuBlockSize.uint32)
  var xP = x; var aP = aBank; var bTP = bTBank; var mP = grpMeta; var outP = outDelta
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var msC = cint(metaStride)
  var f16C = cint(if xIsFp16: 1 else: 0)
  var scC = cfloat(scale)
  if rank <= 8 and (inDim and 3) == 0 and (outDim and 3) == 0 and outDim <= GpuBlockSize * 4 and metaStride <= 34:
    hippoLaunchKernel(moeLoraGroupedMetaGateUpFusedVec4F16Kernel,
                      gridDim = newDim3(1'u32, maxGroups.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(outP, xP, aP, bTP, mP, inC, outC, rC, tkC, msC, f16C, scC))
    return
  let aThreads = when HippoRuntime in ["HIP", "CUDA"]: 128 else: GpuBlockSize
  let aWarps = aThreads div GpuWarpSize
  let gridAX = uint32((rank + aWarps - 1) div aWarps)
  var tmpP = tmp; var xssC = 0'i32
  hippoLaunchKernel(moeLoraGroupedMetaProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxGroups.uint32),
                    blockDim = newDim3(aThreads.uint32),
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, mP, inC, rC, tkC, msC, f16C, xssC))
  if (outDim and 3) == 0:
    let bThreads = when HippoRuntime in ["HIP", "CUDA"]: 128 else: GpuBlockSize
    let gridBX = uint32(((outDim div 4) + bThreads - 1) div bThreads)
    hippoLaunchKernel(moeLoraGroupedMetaProjectBWriteVec4F16Kernel,
                      gridDim = newDim3(gridBX, maxGroups.uint32),
                      blockDim = newDim3(bThreads.uint32),
                      stream = stream,
                      args = hippoArgs(outP, tmpP, bTP, mP, outC, rC, tkC, msC, scC))
  else:
    let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
    hippoLaunchKernel(moeLoraGroupedMetaProjectBWriteF16Kernel,
                      gridDim = newDim3(gridBX, maxGroups.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(outP, tmpP, bTP, mP, outC, rC, tkC, msC, scC))

proc gpuMoeLoraDownAddGroupedMeta*(dstOut, tmp, interBuf, aBank, bTBank, grpMeta, weights: pointer,
                                   inDim, outDim, rank, topK, weightStride, interSlotStride,
                                   metaStride, maxGroups: int,
                                   scale: float32, interIsFp16 = true,
                                   dstIsPairOut = false,
                                   stream: HippoStream = nil) =
  ## Add weighted routed-MoE Down LoRA deltas into FP32 dstOut[seqLen, outDim] or non-atomic pairOut[seqLen*interSlotStride, outDim].
  if rank <= 0 or maxGroups <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let blk = newDim3(GpuBlockSize.uint32)
  var xP = interBuf; var aP = aBank; var bTP = bTBank
  var mP = grpMeta; var wP = weights; var dstP = dstOut
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var wsC = cint(weightStride); var msC = cint(metaStride)
  var f16C = cint(if interIsFp16: 1 else: 0); var xssC = cint(interSlotStride)
  var dipC = cint(if dstIsPairOut: 1 else: 0)
  var scC = cfloat(scale)
  if rank <= 8 and (inDim and 3) == 0 and (outDim and 3) == 0 and outDim <= GpuBlockSize * 8 and metaStride <= 34:
    hippoLaunchKernel(moeLoraGroupedMetaDownFusedVec8F16Kernel,
                      gridDim = newDim3(1'u32, maxGroups.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(dstP, xP, aP, bTP, mP, wP, inC, outC, rC, tkC, wsC, xssC, msC, f16C, dipC, scC))
    return
  let aThreads = when HippoRuntime in ["HIP", "CUDA"]: 128 else: GpuBlockSize
  let aWarps = aThreads div GpuWarpSize
  let gridAX = uint32((rank + aWarps - 1) div aWarps)
  var tmpP = tmp
  hippoLaunchKernel(moeLoraGroupedMetaProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxGroups.uint32),
                    blockDim = newDim3(aThreads.uint32),
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, mP, inC, rC, tkC, msC, f16C, xssC))
  if (outDim and 3) == 0:
    let bThreads = when HippoRuntime in ["HIP", "CUDA"]: 128 else: GpuBlockSize
    let gridBX = uint32(((outDim div 4) + bThreads - 1) div bThreads)
    hippoLaunchKernel(moeLoraGroupedMetaDownBAddVec4F16Kernel,
                      gridDim = newDim3(gridBX, maxGroups.uint32),
                      blockDim = newDim3(bThreads.uint32),
                      stream = stream,
                      args = hippoArgs(dstP, tmpP, bTP, mP, wP, outC, rC, tkC, wsC, xssC, msC, dipC, scC))
  else:
    let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
    hippoLaunchKernel(moeLoraGroupedMetaDownBAddF16Kernel,
                      gridDim = newDim3(gridBX, maxGroups.uint32),
                      blockDim = blk,
                      stream = stream,
                      args = hippoArgs(dstP, tmpP, bTP, mP, wP, outC, rC, tkC, wsC, msC, scC))
