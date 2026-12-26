## Pure-Hippo Qwen4 (qwen4exp) kernels: Hyper-Connections (HC), Per-Layer
## Embeddings (PLE) with dilated causal conv1d, fused projection splits, and
## QSA sparse attention indexer.
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_qwen4 requires Nim's C++ backend. Build with `nim cpp`.".}

import hippo except hippoLoadU32, hippoLoadU64, hippoLoadF32x4
import
  std/math,
  ../model,
  ./[types, kernels_norm, kernels_quant, kernels_attn]

var cachedGpuCuCount = 0

proc getCachedGpuCuCount(): int =
  ## Query and cache the active Hippo GPU compute unit count once.
  if cachedGpuCuCount <= 0:
    when declared(hippoDeviceInfo):
      cachedGpuCuCount = max(1, hippoDeviceInfo().cuCount)
    else:
      cachedGpuCuCount = 1
  cachedGpuCuCount

# ---------------------------------------------------------------------------
# Hyper-Connections (HC): wide residual state [seqLen, hc, nEmb]
# ---------------------------------------------------------------------------

proc hcInitKernel(hcState, tokEmb: ptr cfloat, hc, nEmb, seqLen: cint) {.hippoGlobal.} =
  ## Replicate each token's [nEmb] embedding into hc identical residual streams.
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * hc * nEmb
  if idx >= total:
    return
  let d = idx mod nEmb
  let rem = idx div nEmb
  let tok = rem div hc
  cast[ptr UncheckedArray[cfloat]](hcState)[idx] =
    cast[ptr UncheckedArray[cfloat]](tokEmb)[tok * nEmb + d]

proc gpuHcInit*(hcState, tokEmb: pointer, hc, nEmb, seqLen: int, stream: HippoStream) =
  ## Initialize wide HC residual state [seqLen, hc, nEmb] by repeating tokEmb [seqLen, nEmb].
  let total = seqLen * hc * nEmb
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var hs = hcState; var te = tokEmb
  var c = hc.cint; var ne = nEmb.cint; var sl = seqLen.cint
  hippoLaunchKernel(hcInitKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(hs, te, c, ne, sl))

proc hcGroupedRmsNormKernel(dst, src, weight: ptr cfloat,
                            hc, nEmb: cint, eps: cfloat) {.hippoGlobal.} =
  ## Grouped RMSNorm over each stream [nEmb] with per-stream weight [hc, nEmb].
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = cint(blockIdx.y)
  let c = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let s = cast[ptr UncheckedArray[cfloat]](src)
  let d = cast[ptr UncheckedArray[cfloat]](dst)
  let w = cast[ptr UncheckedArray[cfloat]](weight)
  let base = (tok * hc + c) * nEmb
  let wBase = c * nEmb

  var sumSq = 0.0'f32
  var i = cint(tid)
  while i < nEmb:
    let v = s[base + i]
    sumSq = hippoFmaf(v, v, sumSq)
    i = i + GpuBlockSize.cint
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(nEmb) + eps)

  i = cint(tid)
  while i < nEmb:
    d[base + i] = s[base + i] * invRms * w[wBase + i]
    i = i + GpuBlockSize.cint

when HippoWarpSize >= 32:
  template pack4Half(h0, h1, h2, h3: uint16): uint64 =
    uint64(h0) or (uint64(h1) shl 16'u64) or (uint64(h2) shl 32'u64) or (uint64(h3) shl 48'u64)

  template defineHcGroupedRmsNorm2048Kernel(procName: untyped, outFp16: static bool) =
    proc procName(dst, src, weight: ptr cfloat,
                  hc: cint, eps: cfloat) {.hippoGlobal.} =
      ## Single-pass VGPR + 1-barrier 8-warp grouped RMSNorm for nEmb == 2048 (FP32 or packed FP16 output).
      var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
      let tok = cint(blockIdx.y)
      let c = cint(blockIdx.x)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let s = cast[ptr UncheckedArray[cfloat]](src)
      when outFp16:
        let dU64 = cast[ptr UncheckedArray[uint64]](dst)
      else:
        let d = cast[ptr UncheckedArray[cfloat]](dst)
      let w = cast[ptr UncheckedArray[cfloat]](weight)
      let base = (tok * hc + c) * 2048'i32
      let wBase = c * 2048'i32
      let i0 = cint(tid) * 4'i32
      let i1 = i0 + 1024'i32
      var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr s[base + i0], v0, v1, v2, v3)
        hippoLoadF32x4(addr s[base + i1], v4, v5, v6, v7)
      else:
        v0 = s[base + i0]; v1 = s[base + i0 + 1'i32]; v2 = s[base + i0 + 2'i32]; v3 = s[base + i0 + 3'i32]
        v4 = s[base + i1]; v5 = s[base + i1 + 1'i32]; v6 = s[base + i1 + 2'i32]; v7 = s[base + i1 + 3'i32]
      let sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
               hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
      let wSum = warpReduceSum(sq)
      if lane == 0:
        sWarp[warpId] = wSum
      hippoSyncthreads()
      let total = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) +
                  ((sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]))
      let invRms = hippoRsqrtf(total * (1.0'f32 / 2048.0'f32) + eps)
      var w0, w1, w2, w3, w4, w5, w6, w7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr w[wBase + i0], w0, w1, w2, w3)
        hippoLoadF32x4(addr w[wBase + i1], w4, w5, w6, w7)
      else:
        w0 = w[wBase + i0]; w1 = w[wBase + i0 + 1'i32]; w2 = w[wBase + i0 + 2'i32]; w3 = w[wBase + i0 + 3'i32]
        w4 = w[wBase + i1]; w5 = w[wBase + i1 + 1'i32]; w6 = w[wBase + i1 + 2'i32]; w7 = w[wBase + i1 + 3'i32]
      when outFp16:
        dU64[(base + i0) shr 2'i32] = pack4Half(hippoFloatToHalf(v0 * invRms * w0),
                                                hippoFloatToHalf(v1 * invRms * w1),
                                                hippoFloatToHalf(v2 * invRms * w2),
                                                hippoFloatToHalf(v3 * invRms * w3))
        dU64[(base + i1) shr 2'i32] = pack4Half(hippoFloatToHalf(v4 * invRms * w4),
                                                hippoFloatToHalf(v5 * invRms * w5),
                                                hippoFloatToHalf(v6 * invRms * w6),
                                                hippoFloatToHalf(v7 * invRms * w7))
      else:
        d[base + i0] = v0 * invRms * w0; d[base + i0 + 1'i32] = v1 * invRms * w1
        d[base + i0 + 2'i32] = v2 * invRms * w2; d[base + i0 + 3'i32] = v3 * invRms * w3
        d[base + i1] = v4 * invRms * w4; d[base + i1 + 1'i32] = v5 * invRms * w5
        d[base + i1 + 2'i32] = v6 * invRms * w6; d[base + i1 + 3'i32] = v7 * invRms * w7

  defineHcGroupedRmsNorm2048Kernel(hcGroupedRmsNorm2048Kernel, false)
  defineHcGroupedRmsNorm2048Kernel(hcGroupedRmsNorm2048F16Kernel, true)

proc gpuHcGroupedRmsNorm*(dst, src, weight: pointer, hc, nEmb, seqLen: int,
                          eps: float32, stream: HippoStream, outFp16 = false) =
  ## Apply grouped RMSNorm over [seqLen, hc, nEmb] with weight [hc, nEmb] (optional FP16 output for nEmb == 2048).
  let grid = newDim3(hc.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var sPtr = src; var wPtr = weight
  var c = hc.cint; var ne = nEmb.cint; var e = eps.cfloat
  when HippoWarpSize >= 32:
    if nEmb == 2048:
      if outFp16:
        hippoLaunchKernel(hcGroupedRmsNorm2048F16Kernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(dPtr, sPtr, wPtr, c, e))
      else:
        hippoLaunchKernel(hcGroupedRmsNorm2048Kernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(dPtr, sPtr, wPtr, c, e))
      return
  if outFp16:
    raise newException(ValueError, "gpuHcGroupedRmsNorm FP16 output requires GPU warp runtime and nEmb == 2048")
  hippoLaunchKernel(hcGroupedRmsNormKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, sPtr, wPtr, c, ne, e))

proc hcScaleSiluSplitKernel(loOut, injectOut, src: ptr cfloat,
                            hcLowRank, hc, seqLen: cint,
                            invHc: cfloat, hasInject: cint) {.hippoGlobal.} =
  ## Scale lo_inject by 1/hc, apply SiLU to the low-rank prefix, and split out inject.
  let outCols = if hasInject != 0'i32: hcLowRank + hc else: hcLowRank
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * outCols
  if idx >= total:
    return
  let tok = idx div outCols
  let col = idx mod outCols
  let val = cast[ptr UncheckedArray[cfloat]](src)[idx] * invHc
  if col < hcLowRank:
    cast[ptr UncheckedArray[cfloat]](loOut)[tok * hcLowRank + col] =
      val / (1.0'f32 + hippoExpf(-val))
  elif hasInject != 0'i32:
    cast[ptr UncheckedArray[cfloat]](injectOut)[tok * hc + (col - hcLowRank)] = val

proc gpuHcScaleSiluSplit*(loOut, injectOut, src: pointer,
                          hcLowRank, hc, seqLen: int, stream: HippoStream) =
  ## Compute lo = silu(src[:, :hcLowRank] / hc) and optional inject = src[:, hcLowRank:] / hc.
  let hasInject = if injectOut != nil: 1'i32 else: 0'i32
  let outCols = if injectOut != nil: hcLowRank + hc else: hcLowRank
  let total = seqLen * outCols
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var lp = loOut; var ip = injectOut; var sp = src
  var lr = hcLowRank.cint; var c = hc.cint; var sl = seqLen.cint
  var invHc = cfloat(1.0 / float(hc))
  var hi = hasInject
  hippoLaunchKernel(hcScaleSiluSplitKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(lp, ip, sp, lr, c, sl, invHc, hi))

proc hcGatedMeanKernel(mixedOut, xn, gate: ptr cfloat,
                       hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
  ## Compute mixed[t, d] = (1/hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d]).
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * nEmb
  if idx >= total:
    return
  let tok = idx div nEmb
  let d = idx mod nEmb
  let xArr = cast[ptr UncheckedArray[cfloat]](xn)
  let gArr = cast[ptr UncheckedArray[cfloat]](gate)
  var sum = 0.0'f32
  var c = 0'i32
  while c < hc:
    let off = (tok * hc + c) * nEmb + d
    let sig = 1.0'f32 / (1.0'f32 + hippoExpf(-gArr[off]))
    sum = hippoFmaf(xArr[off], sig, sum)
    c = c + 1'i32
  cast[ptr UncheckedArray[cfloat]](mixedOut)[idx] = sum * invHc

proc gpuHcGatedMean*(mixedOut, xn, gate: pointer, hc, nEmb, seqLen: int, stream: HippoStream) =
  ## Fuse sigmoid gating and stream averaging for Hyper-Connections pre-mix.
  let total = seqLen * nEmb
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var mp = mixedOut; var xp = xn; var gp = gate
  var c = hc.cint; var ne = nEmb.cint; var sl = seqLen.cint
  var invHc = cfloat(1.0 / float(hc))
  hippoLaunchKernel(hcGatedMeanKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(mp, xp, gp, c, ne, sl, invHc))

proc hcCombineKernel(resHcOut, resHcIn, blockOut, inject: ptr cfloat,
                     hc, nEmb, seqLen, blockOutFp16Flag, resInBf16Flag: cint) {.hippoGlobal.} =
  ## Scatter blockOut (FP32/FP16) into HC streams (FP32/BF16 input -> FP32 output): resHcOut = resHcIn + 2*sigmoid(inject)*blockOut.
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * hc * nEmb
  if idx >= total:
    return
  let d = idx mod nEmb
  let rem = idx div nEmb
  let c = rem mod hc
  let tok = rem div hc
  let inj = cast[ptr UncheckedArray[cfloat]](inject)[tok * hc + c]
  let w = 2.0'f32 / (1.0'f32 + hippoExpf(-inj))
  let bo = if blockOutFp16Flag != 0'i32:
             hippoHalfToFloat(cast[ptr UncheckedArray[uint16]](blockOut)[tok * nEmb + d])
           else:
             cast[ptr UncheckedArray[cfloat]](blockOut)[tok * nEmb + d]
  let rIn = if resInBf16Flag != 0'i32:
              cast[cfloat](uint32(cast[ptr UncheckedArray[uint16]](resHcIn)[idx]) shl 16'u32)
            else:
              cast[ptr UncheckedArray[cfloat]](resHcIn)[idx]
  cast[ptr UncheckedArray[cfloat]](resHcOut)[idx] = hippoFmaf(w, bo, rIn)

proc gpuHcCombine*(resHc, blockOut, inject: pointer, hc, nEmb, seqLen: int, stream: HippoStream,
                   blockOutFp16 = false, resHcIn: pointer = nil, resInBf16 = false) =
  ## Add 2*sigmoid(inject[t, c]) * blockOut[t, d] into resHc[t, c, d] (optional FP16 blockOut and BF16 resHcIn -> FP32 resHc).
  let total = seqLen * hc * nEmb
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var rp = resHc
  var rInP = if resHcIn != nil: resHcIn else: resHc
  var bp = blockOut; var ip = inject
  var c = hc.cint; var ne = nEmb.cint; var sl = seqLen.cint
  var b16 = if blockOutFp16: 1'i32 else: 0'i32
  var rBf = if resInBf16: 1'i32 else: 0'i32
  hippoLaunchKernel(hcCombineKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(rp, rInP, bp, ip, c, ne, sl, b16, rBf))

proc hcCombineGroupedRmsNormKernel(xnOut, resHc, blockOut, inject, normW: ptr cfloat,
                                   hc, nEmb: cint, eps: cfloat) {.hippoGlobal.} =
  ## Fused HC residual combine + next grouped RMSNorm (eliminates 80 barriers/tok).
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = cint(blockIdx.y)
  let c = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let rArr = cast[ptr UncheckedArray[cfloat]](resHc)
  let bArr = cast[ptr UncheckedArray[cfloat]](blockOut)
  let oArr = cast[ptr UncheckedArray[cfloat]](xnOut)
  let wArr = cast[ptr UncheckedArray[cfloat]](normW)
  let inj = cast[ptr UncheckedArray[cfloat]](inject)[tok * hc + c]
  let wInj = 2.0'f32 / (1.0'f32 + hippoExpf(-inj))
  let base = (tok * hc + c) * nEmb
  let bBase = tok * nEmb
  let wBase = c * nEmb

  var sumSq = 0.0'f32
  let nVec = nEmb and (not 3'i32)
  var i = cint(tid) * 4'i32
  while i < nVec:
    var r0, r1, r2, r3, b0, b1, b2, b3: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr rArr[base + i], r0, r1, r2, r3)
      hippoLoadF32x4(addr bArr[bBase + i], b0, b1, b2, b3)
    else:
      r0 = rArr[base + i]; r1 = rArr[base + i + 1'i32]
      r2 = rArr[base + i + 2'i32]; r3 = rArr[base + i + 3'i32]
      b0 = bArr[bBase + i]; b1 = bArr[bBase + i + 1'i32]
      b2 = bArr[bBase + i + 2'i32]; b3 = bArr[bBase + i + 3'i32]
    let v0 = hippoFmaf(wInj, b0, r0); rArr[base + i] = v0
    let v1 = hippoFmaf(wInj, b1, r1); rArr[base + i + 1'i32] = v1
    let v2 = hippoFmaf(wInj, b2, r2); rArr[base + i + 2'i32] = v2
    let v3 = hippoFmaf(wInj, b3, r3); rArr[base + i + 3'i32] = v3
    sumSq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3, sumSq))))
    i = i + GpuBlockSize.cint * 4'i32
  var rem = nVec + cint(tid)
  while rem < nEmb:
    let v = hippoFmaf(wInj, bArr[bBase + rem], rArr[base + rem])
    rArr[base + rem] = v
    sumSq = hippoFmaf(v, v, sumSq)
    rem = rem + GpuBlockSize.cint
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(nEmb) + eps)

  i = cint(tid) * 4'i32
  while i < nVec:
    var v0, v1, v2, v3, nw0, nw1, nw2, nw3: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr rArr[base + i], v0, v1, v2, v3)
      hippoLoadF32x4(addr wArr[wBase + i], nw0, nw1, nw2, nw3)
    else:
      v0 = rArr[base + i]; v1 = rArr[base + i + 1'i32]
      v2 = rArr[base + i + 2'i32]; v3 = rArr[base + i + 3'i32]
      nw0 = wArr[wBase + i]; nw1 = wArr[wBase + i + 1'i32]
      nw2 = wArr[wBase + i + 2'i32]; nw3 = wArr[wBase + i + 3'i32]
    oArr[base + i] = v0 * invRms * nw0
    oArr[base + i + 1'i32] = v1 * invRms * nw1
    oArr[base + i + 2'i32] = v2 * invRms * nw2
    oArr[base + i + 3'i32] = v3 * invRms * nw3
    i = i + GpuBlockSize.cint * 4'i32
  rem = nVec + cint(tid)
  while rem < nEmb:
    oArr[base + rem] = rArr[base + rem] * invRms * wArr[wBase + rem]
    rem = rem + GpuBlockSize.cint

when HippoWarpSize >= 32:
  template defineHcCombineGroupedRmsNorm2048Kernel(procName: untyped, outFp16: static bool) =
    proc procName(xnOut, resHc, blockOut, inject, normW: ptr cfloat,
                  hc: cint, eps: cfloat, blockOutFp16Flag: cint) {.hippoGlobal.} =
      ## Single-pass VGPR + 1-barrier 8-warp HC combine + grouped RMSNorm for nEmb == 2048 (FP32/FP16 blockOut, FP32/FP16 xnOut).
      var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
      let tok = cint(blockIdx.y)
      let c = cint(blockIdx.x)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let rArr = cast[ptr UncheckedArray[cfloat]](resHc)
      let bArr = cast[ptr UncheckedArray[cfloat]](blockOut)
      when outFp16:
        let oU64 = cast[ptr UncheckedArray[uint64]](xnOut)
      else:
        let oArr = cast[ptr UncheckedArray[cfloat]](xnOut)
      let wArr = cast[ptr UncheckedArray[cfloat]](normW)
      let inj = cast[ptr UncheckedArray[cfloat]](inject)[tok * hc + c]
      let wInj = 2.0'f32 / (1.0'f32 + hippoExpf(-inj))
      let base = (tok * hc + c) * 2048'i32
      let bBase = tok * 2048'i32
      let wBase = c * 2048'i32
      let i0 = cint(tid) * 4'i32
      let i1 = i0 + 1024'i32
      var r0, r1, r2, r3, b0, b1, b2, b3: cfloat
      var r4, r5, r6, r7, b4, b5, b6, b7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr rArr[base + i0], r0, r1, r2, r3)
        hippoLoadF32x4(addr rArr[base + i1], r4, r5, r6, r7)
      else:
        r0 = rArr[base + i0]; r1 = rArr[base + i0 + 1'i32]; r2 = rArr[base + i0 + 2'i32]; r3 = rArr[base + i0 + 3'i32]
        r4 = rArr[base + i1]; r5 = rArr[base + i1 + 1'i32]; r6 = rArr[base + i1 + 2'i32]; r7 = rArr[base + i1 + 3'i32]
      if blockOutFp16Flag != 0'i32:
        let b16 = cast[ptr UncheckedArray[uint16]](blockOut)
        let pb0 = cast[ptr uint64](addr b16[bBase + i0])[]
        let pb1 = cast[ptr uint64](addr b16[bBase + i1])[]
        b0 = hippoHalfToFloat(uint16(pb0 and 0xFFFF'u64))
        b1 = hippoHalfToFloat(uint16((pb0 shr 16'u64) and 0xFFFF'u64))
        b2 = hippoHalfToFloat(uint16((pb0 shr 32'u64) and 0xFFFF'u64))
        b3 = hippoHalfToFloat(uint16(pb0 shr 48'u64))
        b4 = hippoHalfToFloat(uint16(pb1 and 0xFFFF'u64))
        b5 = hippoHalfToFloat(uint16((pb1 shr 16'u64) and 0xFFFF'u64))
        b6 = hippoHalfToFloat(uint16((pb1 shr 32'u64) and 0xFFFF'u64))
        b7 = hippoHalfToFloat(uint16(pb1 shr 48'u64))
      else:
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr bArr[bBase + i0], b0, b1, b2, b3)
          hippoLoadF32x4(addr bArr[bBase + i1], b4, b5, b6, b7)
        else:
          b0 = bArr[bBase + i0]; b1 = bArr[bBase + i0 + 1'i32]; b2 = bArr[bBase + i0 + 2'i32]; b3 = bArr[bBase + i0 + 3'i32]
          b4 = bArr[bBase + i1]; b5 = bArr[bBase + i1 + 1'i32]; b6 = bArr[bBase + i1 + 2'i32]; b7 = bArr[bBase + i1 + 3'i32]
      let v0 = hippoFmaf(wInj, b0, r0); let v1 = hippoFmaf(wInj, b1, r1)
      let v2 = hippoFmaf(wInj, b2, r2); let v3 = hippoFmaf(wInj, b3, r3)
      let v4 = hippoFmaf(wInj, b4, r4); let v5 = hippoFmaf(wInj, b5, r5)
      let v6 = hippoFmaf(wInj, b6, r6); let v7 = hippoFmaf(wInj, b7, r7)
      when HasWmma16:
        wmmaStoreF32x4Dev(addr rArr[base + i0], v0, v1, v2, v3)
        wmmaStoreF32x4Dev(addr rArr[base + i1], v4, v5, v6, v7)
      else:
        rArr[base + i0] = v0; rArr[base + i0 + 1'i32] = v1
        rArr[base + i0 + 2'i32] = v2; rArr[base + i0 + 3'i32] = v3
        rArr[base + i1] = v4; rArr[base + i1 + 1'i32] = v5
        rArr[base + i1 + 2'i32] = v6; rArr[base + i1 + 3'i32] = v7
      let sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
               hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
      let ws = warpReduceSum(sq)
      if lane == 0:
        sWarp[warpId] = ws
      hippoSyncthreads()
      let totalSq = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) +
                    (sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7])
      let invRms = hippoRsqrtf(totalSq * (1.0'f32 / 2048.0'f32) + eps)
      var nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr wArr[wBase + i0], nw0, nw1, nw2, nw3)
        hippoLoadF32x4(addr wArr[wBase + i1], nw4, nw5, nw6, nw7)
      else:
        nw0 = wArr[wBase + i0]; nw1 = wArr[wBase + i0 + 1'i32]; nw2 = wArr[wBase + i0 + 2'i32]; nw3 = wArr[wBase + i0 + 3'i32]
        nw4 = wArr[wBase + i1]; nw5 = wArr[wBase + i1 + 1'i32]; nw6 = wArr[wBase + i1 + 2'i32]; nw7 = wArr[wBase + i1 + 3'i32]
      when outFp16:
        when HasWmma16:
          oU64[(base + i0) shr 2'i32] = wmmaPackHalf4Dev(v0 * invRms * nw0, v1 * invRms * nw1,
                                                         v2 * invRms * nw2, v3 * invRms * nw3)
          oU64[(base + i1) shr 2'i32] = wmmaPackHalf4Dev(v4 * invRms * nw4, v5 * invRms * nw5,
                                                         v6 * invRms * nw6, v7 * invRms * nw7)
        else:
          oU64[(base + i0) shr 2'i32] = pack4Half(hippoFloatToHalf(v0 * invRms * nw0),
                                                  hippoFloatToHalf(v1 * invRms * nw1),
                                                  hippoFloatToHalf(v2 * invRms * nw2),
                                                  hippoFloatToHalf(v3 * invRms * nw3))
          oU64[(base + i1) shr 2'i32] = pack4Half(hippoFloatToHalf(v4 * invRms * nw4),
                                                  hippoFloatToHalf(v5 * invRms * nw5),
                                                  hippoFloatToHalf(v6 * invRms * nw6),
                                                  hippoFloatToHalf(v7 * invRms * nw7))
      else:
        when HasWmma16:
          wmmaStoreF32x4Dev(addr oArr[base + i0], v0 * invRms * nw0, v1 * invRms * nw1,
                            v2 * invRms * nw2, v3 * invRms * nw3)
          wmmaStoreF32x4Dev(addr oArr[base + i1], v4 * invRms * nw4, v5 * invRms * nw5,
                            v6 * invRms * nw6, v7 * invRms * nw7)
        else:
          oArr[base + i0] = v0 * invRms * nw0; oArr[base + i0 + 1'i32] = v1 * invRms * nw1
          oArr[base + i0 + 2'i32] = v2 * invRms * nw2; oArr[base + i0 + 3'i32] = v3 * invRms * nw3
          oArr[base + i1] = v4 * invRms * nw4; oArr[base + i1 + 1'i32] = v5 * invRms * nw5
          oArr[base + i1 + 2'i32] = v6 * invRms * nw6; oArr[base + i1 + 3'i32] = v7 * invRms * nw7

  defineHcCombineGroupedRmsNorm2048Kernel(hcCombineGroupedRmsNorm2048Kernel, false)
  defineHcCombineGroupedRmsNorm2048Kernel(hcCombineGroupedRmsNorm2048F16Kernel, true)

  when HasWmma16:
    proc hcCombineGroupedRmsNorm2048Bf16Kernel(xnOut, resHcOut, resHcIn, blockOut, inject, normW: ptr cfloat,
                                               hc: cint, eps: cfloat,
                                               blockOutFp16Flag, resInBf16Flag, resOutBf16Flag, outFp16Flag: cint) {.hippoGlobal.} =
      ## Opt #94: BF16 residual-stream HC combine + grouped RMSNorm for nEmb == 2048 (halves resHc DDR5 bandwidth, 32 VGPRs, 0 spill).
      var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
      let tok = cint(blockIdx.y)
      let c = cint(blockIdx.x)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let wArr = cast[ptr UncheckedArray[cfloat]](normW)
      let inj = cast[ptr UncheckedArray[cfloat]](inject)[tok * hc + c]
      let wInj = 2.0'f32 / (1.0'f32 + hippoExpf(-inj))
      let base = (tok * hc + c) * 2048'i32
      let bBase = tok * 2048'i32
      let wBase = c * 2048'i32
      let i0 = cint(tid) * 4'i32
      let i1 = i0 + 1024'i32

      var r0, r1, r2, r3, r4, r5, r6, r7: cfloat
      if resInBf16Flag != 0'i32:
        let rU64 = cast[ptr UncheckedArray[uint64]](resHcIn)
        let pr0 = rU64[(base + i0) shr 2'i32]
        let pr1 = rU64[(base + i1) shr 2'i32]
        r0 = wmmaBf16ToF32Dev(uint16(pr0 and 0xFFFF'u64))
        r1 = wmmaBf16ToF32Dev(uint16((pr0 shr 16'u64) and 0xFFFF'u64))
        r2 = wmmaBf16ToF32Dev(uint16((pr0 shr 32'u64) and 0xFFFF'u64))
        r3 = wmmaBf16ToF32Dev(uint16(pr0 shr 48'u64))
        r4 = wmmaBf16ToF32Dev(uint16(pr1 and 0xFFFF'u64))
        r5 = wmmaBf16ToF32Dev(uint16((pr1 shr 16'u64) and 0xFFFF'u64))
        r6 = wmmaBf16ToF32Dev(uint16((pr1 shr 32'u64) and 0xFFFF'u64))
        r7 = wmmaBf16ToF32Dev(uint16(pr1 shr 48'u64))
      else:
        let rArr = cast[ptr UncheckedArray[cfloat]](resHcIn)
        hippoLoadF32x4(addr rArr[base + i0], r0, r1, r2, r3)
        hippoLoadF32x4(addr rArr[base + i1], r4, r5, r6, r7)

      var b0, b1, b2, b3, b4, b5, b6, b7: cfloat
      if blockOutFp16Flag != 0'i32:
        let b16 = cast[ptr UncheckedArray[uint16]](blockOut)
        let pb0 = cast[ptr uint64](addr b16[bBase + i0])[]
        let pb1 = cast[ptr uint64](addr b16[bBase + i1])[]
        b0 = hippoHalfToFloat(uint16(pb0 and 0xFFFF'u64))
        b1 = hippoHalfToFloat(uint16((pb0 shr 16'u64) and 0xFFFF'u64))
        b2 = hippoHalfToFloat(uint16((pb0 shr 32'u64) and 0xFFFF'u64))
        b3 = hippoHalfToFloat(uint16(pb0 shr 48'u64))
        b4 = hippoHalfToFloat(uint16(pb1 and 0xFFFF'u64))
        b5 = hippoHalfToFloat(uint16((pb1 shr 16'u64) and 0xFFFF'u64))
        b6 = hippoHalfToFloat(uint16((pb1 shr 32'u64) and 0xFFFF'u64))
        b7 = hippoHalfToFloat(uint16(pb1 shr 48'u64))
      else:
        let bArr = cast[ptr UncheckedArray[cfloat]](blockOut)
        hippoLoadF32x4(addr bArr[bBase + i0], b0, b1, b2, b3)
        hippoLoadF32x4(addr bArr[bBase + i1], b4, b5, b6, b7)

      let v0 = hippoFmaf(wInj, b0, r0); let v1 = hippoFmaf(wInj, b1, r1)
      let v2 = hippoFmaf(wInj, b2, r2); let v3 = hippoFmaf(wInj, b3, r3)
      let v4 = hippoFmaf(wInj, b4, r4); let v5 = hippoFmaf(wInj, b5, r5)
      let v6 = hippoFmaf(wInj, b6, r6); let v7 = hippoFmaf(wInj, b7, r7)
      if resOutBf16Flag != 0'i32:
        let roU64 = cast[ptr UncheckedArray[uint64]](resHcOut)
        roU64[(base + i0) shr 2'i32] = wmmaPackBf16x4Dev(v0, v1, v2, v3)
        roU64[(base + i1) shr 2'i32] = wmmaPackBf16x4Dev(v4, v5, v6, v7)
      else:
        let roArr = cast[ptr UncheckedArray[cfloat]](resHcOut)
        wmmaStoreF32x4Dev(addr roArr[base + i0], v0, v1, v2, v3)
        wmmaStoreF32x4Dev(addr roArr[base + i1], v4, v5, v6, v7)

      let sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
               hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
      let ws = warpReduceSum(sq)
      if lane == 0:
        sWarp[warpId] = ws
      hippoSyncthreads()
      let totalSq = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) +
                    (sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7])
      let invRms = hippoRsqrtf(totalSq * (1.0'f32 / 2048.0'f32) + eps)
      var nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7: cfloat
      hippoLoadF32x4(addr wArr[wBase + i0], nw0, nw1, nw2, nw3)
      hippoLoadF32x4(addr wArr[wBase + i1], nw4, nw5, nw6, nw7)
      if outFp16Flag != 0'i32:
        let oU64 = cast[ptr UncheckedArray[uint64]](xnOut)
        oU64[(base + i0) shr 2'i32] = wmmaPackHalf4Dev(v0 * invRms * nw0, v1 * invRms * nw1,
                                                       v2 * invRms * nw2, v3 * invRms * nw3)
        oU64[(base + i1) shr 2'i32] = wmmaPackHalf4Dev(v4 * invRms * nw4, v5 * invRms * nw5,
                                                       v6 * invRms * nw6, v7 * invRms * nw7)
      else:
        let oArr = cast[ptr UncheckedArray[cfloat]](xnOut)
        wmmaStoreF32x4Dev(addr oArr[base + i0], v0 * invRms * nw0, v1 * invRms * nw1,
                          v2 * invRms * nw2, v3 * invRms * nw3)
        wmmaStoreF32x4Dev(addr oArr[base + i1], v4 * invRms * nw4, v5 * invRms * nw5,
                          v6 * invRms * nw6, v7 * invRms * nw7)

    template defineHcCombineGroupedRmsNorm2048Bf16LoopKernel(kName: untyped, ntXn: static bool) =
      proc kName(xnOut, resHcOut, resHcIn, blockOut, inject, normW: ptr cfloat,
                 hc: cint, eps: cfloat, blockOutFp16Flag: cint) {.hippoGlobal.} =
        ## Opt #102/#127: 1-block/token looping c=0..<hc with 128-bit coalesced BF16 resHc NT load/store and optional cached FP16 xnOut.
        var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
        let tok = cint(blockIdx.x)
        let tid = int(threadIdx.x)
        let warpId = tid shr 5
        let lane = tid and 31
        let i0 = cint(tid) * 8'i32
        let wArr = cast[ptr UncheckedArray[cfloat]](normW)
        let injArr = cast[ptr UncheckedArray[cfloat]](inject)
        let rIn16 = cast[ptr UncheckedArray[uint16]](resHcIn)
        let rOut16 = cast[ptr UncheckedArray[uint16]](resHcOut)
        when ntXn:
          let oOut16 = cast[ptr UncheckedArray[uint16]](xnOut)

        var b0, b1, b2, b3, b4, b5, b6, b7: cfloat
        let bIdx = tok * 2048'i32 + i0
        if blockOutFp16Flag != 0'i32:
          let b16 = cast[ptr UncheckedArray[uint16]](blockOut)
          var bt {.noinit.}: WmmaX16Dev
          wmmaLoad16BNtDev(addr bt, addr b16[bIdx])
          let bp = cast[ptr UncheckedArray[uint16]](addr bt)
          b0 = hippoHalfToFloat(bp[0]); b1 = hippoHalfToFloat(bp[1])
          b2 = hippoHalfToFloat(bp[2]); b3 = hippoHalfToFloat(bp[3])
          b4 = hippoHalfToFloat(bp[4]); b5 = hippoHalfToFloat(bp[5])
          b6 = hippoHalfToFloat(bp[6]); b7 = hippoHalfToFloat(bp[7])
        else:
          let bArr = cast[ptr UncheckedArray[cfloat]](blockOut)
          hippoLoadF32x4(addr bArr[bIdx], b0, b1, b2, b3)
          hippoLoadF32x4(addr bArr[bIdx + 4'i32], b4, b5, b6, b7)

        var c = 0'i32
        while c < hc:
          let wInj = 2.0'f32 / (1.0'f32 + hippoExpf(-injArr[tok * hc + c]))
          let base = (tok * hc + c) * 2048'i32 + i0
          let wBase = c * 2048'i32 + i0
          var rt {.noinit.}: WmmaX16Dev
          wmmaLoad16BNtDev(addr rt, addr rIn16[base])
          let rp = cast[ptr UncheckedArray[uint16]](addr rt)
          let v0 = hippoFmaf(wInj, b0, wmmaBf16ToF32Dev(rp[0]))
          let v1 = hippoFmaf(wInj, b1, wmmaBf16ToF32Dev(rp[1]))
          let v2 = hippoFmaf(wInj, b2, wmmaBf16ToF32Dev(rp[2]))
          let v3 = hippoFmaf(wInj, b3, wmmaBf16ToF32Dev(rp[3]))
          let v4 = hippoFmaf(wInj, b4, wmmaBf16ToF32Dev(rp[4]))
          let v5 = hippoFmaf(wInj, b5, wmmaBf16ToF32Dev(rp[5]))
          let v6 = hippoFmaf(wInj, b6, wmmaBf16ToF32Dev(rp[6]))
          let v7 = hippoFmaf(wInj, b7, wmmaBf16ToF32Dev(rp[7]))
          wmmaStore16BNtDev(addr rOut16[base],
                            wmmaPackBf16x4Dev(v0, v1, v2, v3),
                            wmmaPackBf16x4Dev(v4, v5, v6, v7))
          let sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
                   hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
          let ws = wmmaWarpAllReduceSumSwizzleDev(sq)
          if lane == 0:
            sWarp[warpId] = ws
          hippoSyncthreads()
          let totalSq = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) +
                        (sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7])
          let invRms = hippoRsqrtf(totalSq * (1.0'f32 / 2048.0'f32) + eps)
          var nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7: cfloat
          hippoLoadF32x4(addr wArr[wBase], nw0, nw1, nw2, nw3)
          hippoLoadF32x4(addr wArr[wBase + 4'i32], nw4, nw5, nw6, nw7)
          let pLo = wmmaPackHalf4Dev(v0 * invRms * nw0, v1 * invRms * nw1,
                                     v2 * invRms * nw2, v3 * invRms * nw3)
          let pHi = wmmaPackHalf4Dev(v4 * invRms * nw4, v5 * invRms * nw5,
                                     v6 * invRms * nw6, v7 * invRms * nw7)
          when ntXn:
            wmmaStore16BNtDev(addr oOut16[base], pLo, pHi)
          else:
            let oU64 = cast[ptr UncheckedArray[uint64]](xnOut)
            oU64[base shr 2'i32] = pLo
            oU64[(base shr 2'i32) + 1'i32] = pHi
          c = c + 1'i32
          if c < hc:
            hippoSyncthreads()

    defineHcCombineGroupedRmsNorm2048Bf16LoopKernel(hcCombineGroupedRmsNorm2048Bf16LoopNtKernel, true)
    defineHcCombineGroupedRmsNorm2048Bf16LoopKernel(hcCombineGroupedRmsNorm2048Bf16LoopCachedXnKernel, false)

proc hcCombineGroupedRmsNormBf16RefKernel(xnOut, resHcOut, resHcIn, blockOut, inject, normW: ptr cfloat,
                                          hc, nEmb: cint, eps: cfloat,
                                          blockOutFp16Flag, resInBf16Flag, resOutBf16Flag, outFp16Flag: cint) {.hippoGlobal.} =
  ## Portable fallback for BF16 residual-stream HC combine + grouped RMSNorm (SIMPLE/non-2048).
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = cint(blockIdx.y)
  let c = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let wArr = cast[ptr UncheckedArray[cfloat]](normW)
  let inj = cast[ptr UncheckedArray[cfloat]](inject)[tok * hc + c]
  let wInj = 2.0'f32 / (1.0'f32 + hippoExpf(-inj))
  let base = (tok * hc + c) * nEmb
  let bBase = tok * nEmb
  let wBase = c * nEmb
  var sqSum = 0.0'f32
  var d = cint(tid)
  while d < nEmb:
    let rIn = if resInBf16Flag != 0'i32:
                cast[cfloat](uint32(cast[ptr UncheckedArray[uint16]](resHcIn)[base + d]) shl 16'u32)
              else:
                cast[ptr UncheckedArray[cfloat]](resHcIn)[base + d]
    let bo = if blockOutFp16Flag != 0'i32:
               hippoHalfToFloat(cast[ptr UncheckedArray[uint16]](blockOut)[bBase + d])
             else:
               cast[ptr UncheckedArray[cfloat]](blockOut)[bBase + d]
    let v = hippoFmaf(wInj, bo, rIn)
    if resOutBf16Flag != 0'i32:
      let u = cast[uint32](v)
      cast[ptr UncheckedArray[uint16]](resHcOut)[base + d] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
    else:
      cast[ptr UncheckedArray[cfloat]](resHcOut)[base + d] = v
    sqSum = hippoFmaf(v, v, sqSum)
    d = d + GpuBlockSize.cint
  sdata[tid] = sqSum
  hippoSyncthreads()
  var stride = GpuBlockSize shr 1
  while stride > 0:
    if tid < stride:
      sdata[tid] = sdata[tid] + sdata[tid + stride]
    hippoSyncthreads()
    stride = stride shr 1
  let invRms = hippoRsqrtf(sdata[0] / cfloat(nEmb) + eps)
  d = cint(tid)
  while d < nEmb:
    let rVal = if resOutBf16Flag != 0'i32:
                 cast[cfloat](uint32(cast[ptr UncheckedArray[uint16]](resHcOut)[base + d]) shl 16'u32)
               else:
                 cast[ptr UncheckedArray[cfloat]](resHcOut)[base + d]
    let outV = rVal * invRms * wArr[wBase + d]
    if outFp16Flag != 0'i32:
      cast[ptr UncheckedArray[uint16]](xnOut)[base + d] = hippoFloatToHalf(outV)
    else:
      cast[ptr UncheckedArray[cfloat]](xnOut)[base + d] = outV
    d = d + GpuBlockSize.cint

proc gpuHcCombineGroupedRmsNorm*(xnOut, resHc, blockOut, inject, normW: pointer,
                                 hc, nEmb, seqLen: int, eps: float32, stream: HippoStream,
                                 outFp16 = false, blockOutFp16 = false,
                                 resHcIn: pointer = nil, resInBf16 = false, resOutBf16 = false) =
  ## Fuse resHcOut = resHcIn + 2*sigmoid(inject)*blockOut followed by grouped RMSNorm into xnOut (optional FP16 blockOut/xnOut and BF16 resHc).
  let grid = newDim3(hc.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var op = xnOut; var rp = resHc; var rInP = if resHcIn != nil: resHcIn else: resHc
  var bp = blockOut; var ip = inject; var wp = normW
  var c = hc.cint; var ne = nEmb.cint; var e = eps.cfloat
  var b16 = if blockOutFp16: 1'i32 else: 0'i32
  var rInBf = if resInBf16: 1'i32 else: 0'i32
  var rOutBf = if resOutBf16: 1'i32 else: 0'i32
  var o16 = if outFp16: 1'i32 else: 0'i32
  if resInBf16 or resOutBf16 or resHcIn != nil:
    when HippoWarpSize >= 32 and HasWmma16:
      if gpuSupportsWmma16() and nEmb == 2048:
        if seqLen >= 16 and resInBf16 and resOutBf16 and outFp16 and getCachedGpuCuCount() < 32:
          if seqLen <= 64:
            hippoLaunchKernel(hcCombineGroupedRmsNorm2048Bf16LoopCachedXnKernel,
                              gridDim = newDim3(seqLen.uint32), blockDim = blk,
                              stream = stream,
                              args = hippoArgs(op, rp, rInP, bp, ip, wp, c, e, b16))
          else:
            hippoLaunchKernel(hcCombineGroupedRmsNorm2048Bf16LoopNtKernel,
                              gridDim = newDim3(seqLen.uint32), blockDim = blk,
                              stream = stream,
                              args = hippoArgs(op, rp, rInP, bp, ip, wp, c, e, b16))
          return
        hippoLaunchKernel(hcCombineGroupedRmsNorm2048Bf16Kernel, gridDim = grid, blockDim = blk,
                          stream = stream,
                          args = hippoArgs(op, rp, rInP, bp, ip, wp, c, e, b16, rInBf, rOutBf, o16))
        return
    hippoLaunchKernel(hcCombineGroupedRmsNormBf16RefKernel, gridDim = grid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(op, rp, rInP, bp, ip, wp, c, ne, e, b16, rInBf, rOutBf, o16))
    return
  when HippoWarpSize >= 32:
    if nEmb == 2048:
      if outFp16:
        hippoLaunchKernel(hcCombineGroupedRmsNorm2048F16Kernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(op, rp, bp, ip, wp, c, e, b16))
      else:
        hippoLaunchKernel(hcCombineGroupedRmsNorm2048Kernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(op, rp, bp, ip, wp, c, e, b16))
      return
  if outFp16 or blockOutFp16:
    raise newException(ValueError, "gpuHcCombineGroupedRmsNorm FP16 requires GPU warp runtime and nEmb == 2048")
  hippoLaunchKernel(hcCombineGroupedRmsNormKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(op, rp, bp, ip, wp, c, ne, e))

proc deltaNetBetaAlphaGateBf16Kernel(gateOut, betaOut, xNorm: ptr cfloat,
                                     wBetaAlpha: ptr uint8,
                                     dtBias, aData: ptr cfloat,
                                     nCols, nVHeads: cint) {.hippoGlobal.} =
  ## Fused BF16 ssm_beta_alpha projection + sigmoid(beta) + softplus(alpha+dtBias)*A (1 block/head).
  var sBeta {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sAlpha {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let tok = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let w = cast[ptr UncheckedArray[uint8]](wBetaAlpha)
  let x = cast[ptr UncheckedArray[cfloat]](xNorm)
  let xBase = tok * nCols
  let rowBytes = int64(nCols) * 2'i64
  let wBaseBeta = int64(h) * rowBytes
  let wBaseAlpha = int64(nVHeads + h) * rowBytes

  var bAcc = 0.0'f32
  var aAcc = 0.0'f32
  let nVec = nCols and (not 3'i32)
  var c = cint(tid) * 4'i32
  while c < nVec:
    let bo = int64(c) * 2'i64
    let ub0 = hippoLoadU32(addr w[wBaseBeta + bo])
    let ub1 = hippoLoadU32(addr w[wBaseBeta + bo + 4'i64])
    let ua0 = hippoLoadU32(addr w[wBaseAlpha + bo])
    let ua1 = hippoLoadU32(addr w[wBaseAlpha + bo + 4'i64])
    var x0, x1, x2, x3: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr x[xBase + c], x0, x1, x2, x3)
    else:
      x0 = x[xBase + c]; x1 = x[xBase + c + 1'i32]
      x2 = x[xBase + c + 2'i32]; x3 = x[xBase + c + 3'i32]
    bAcc = hippoFmaf(cast[cfloat](ub0 shl 16'u32), x0, bAcc)
    bAcc = hippoFmaf(cast[cfloat](ub0 and 0xFFFF0000'u32), x1, bAcc)
    bAcc = hippoFmaf(cast[cfloat](ub1 shl 16'u32), x2, bAcc)
    bAcc = hippoFmaf(cast[cfloat](ub1 and 0xFFFF0000'u32), x3, bAcc)
    aAcc = hippoFmaf(cast[cfloat](ua0 shl 16'u32), x0, aAcc)
    aAcc = hippoFmaf(cast[cfloat](ua0 and 0xFFFF0000'u32), x1, aAcc)
    aAcc = hippoFmaf(cast[cfloat](ua1 shl 16'u32), x2, aAcc)
    aAcc = hippoFmaf(cast[cfloat](ua1 and 0xFFFF0000'u32), x3, aAcc)
    c = c + GpuBlockSize.cint * 4'i32
  var rem = nVec + cint(tid)
  while rem < nCols:
    let bo = int64(rem) * 2'i64
    let xv = x[xBase + rem]
    let bb = uint16(w[wBaseBeta + bo]) or (uint16(w[wBaseBeta + bo + 1'i64]) shl 8)
    let ba = uint16(w[wBaseAlpha + bo]) or (uint16(w[wBaseAlpha + bo + 1'i64]) shl 8)
    bAcc = hippoFmaf(bf16BitsToFloat(bb), xv, bAcc)
    aAcc = hippoFmaf(bf16BitsToFloat(ba), xv, aAcc)
    rem = rem + GpuBlockSize.cint
  sBeta[tid] = bAcc
  sAlpha[tid] = aAcc
  hippoSyncthreads()
  var stride = GpuBlockSize shr 1
  while stride > 0:
    if tid < stride:
      sBeta[tid] = sBeta[tid] + sBeta[tid + stride]
      sAlpha[tid] = sAlpha[tid] + sAlpha[tid + stride]
    hippoSyncthreads()
    stride = stride shr 1
  if tid == 0:
    let outIdx = tok * nVHeads + h
    let xGate = sAlpha[0] + cast[ptr UncheckedArray[cfloat]](dtBias)[h]
    let sp = if xGate > 20.0'f32: xGate else: hippoLog(1.0'f32 + hippoExpf(xGate))
    cast[ptr UncheckedArray[cfloat]](gateOut)[outIdx] = cast[ptr UncheckedArray[cfloat]](aData)[h] * sp
    cast[ptr UncheckedArray[cfloat]](betaOut)[outIdx] = 1.0'f32 / (1.0'f32 + hippoExpf(-sBeta[0]))

proc gpuDeltaNetBetaAlphaGateBf16*(gateOut, betaOut, xNorm, wBetaAlpha, dtBias, aData: pointer,
                                   nCols, nVHeads, seqLen: int, stream: HippoStream) =
  ## Fused BF16 ssm_beta_alpha projection and DeltaNet gate/beta activation (1 block per V head).
  let grid = newDim3(nVHeads.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var go = gateOut; var bo = betaOut; var xp = xNorm; var wp = wBetaAlpha
  var dt = dtBias; var ad = aData; var nc = nCols.cint; var nv = nVHeads.cint
  hippoLaunchKernel(deltaNetBetaAlphaGateBf16Kernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(go, bo, xp, wp, dt, ad, nc, nv))

when HippoWarpSize >= 32:
  template finalizeBetaAlphaGate(bAcc, aAcc: cfloat, tid, h, tok, nVHeads: cint,
                                 gateOut, betaOut, dtBias, aData: ptr cfloat) =
    var sBeta {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAlpha {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let wb = warpReduceSum(bAcc)
    let wa = warpReduceSum(aAcc)
    if lane == 0'i32:
      sBeta[int(warpId)] = wb
      sAlpha[int(warpId)] = wa
    hippoSyncthreads()
    if tid == 0'i32:
      var totB = 0.0'f32
      var totA = 0.0'f32
      for wIdx in 0 ..< GpuWarpsPerBlock:
        totB = totB + sBeta[wIdx]
        totA = totA + sAlpha[wIdx]
      let outIdx = tok * nVHeads + h
      let xGate = totA + cast[ptr UncheckedArray[cfloat]](dtBias)[h]
      let sp = if xGate > 20.0'f32: xGate else: hippoLog(1.0'f32 + hippoExpf(xGate))
      cast[ptr UncheckedArray[cfloat]](gateOut)[outIdx] = cast[ptr UncheckedArray[cfloat]](aData)[h] * sp
      cast[ptr UncheckedArray[cfloat]](betaOut)[outIdx] = 1.0'f32 / (1.0'f32 + hippoExpf(-totB))

  template defineDeltaNetBetaAlphaGateQ8_0Kernel(kName: untyped, xF16: static bool) =
    proc kName(
      gateOut, betaOut, xNorm: ptr cfloat, wBetaData, wAlphaData: ptr uint8,
      dtBias, aData: ptr cfloat, nCols, nVHeads, isSplit: cint
    ) {.hippoGlobal.} =
      ## Fused 8Blk Q8_0 ssm_beta_alpha (or split ssm_beta + ssm_alpha) + gate/beta activation (F32 or FP16 x).
      let h = cint(blockIdx.x)
      let tok = cint(blockIdx.y)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let blkPar = lane shr 2'i32
      let subOff = (lane and 3'i32) * 8'i32
      let nBlocks = nCols div 32'i32
      let rowBytes = int64(nBlocks) * 34'i64
      let wb = cast[ptr UncheckedArray[uint8]](wBetaData)
      let wa = if isSplit != 0'i32: cast[ptr UncheckedArray[uint8]](wAlphaData) else: wb
      let betaBase = int64(h) * rowBytes
      let alphaBase = if isSplit != 0'i32: int64(h) * rowBytes else: int64(nVHeads + h) * rowBytes
      when xF16:
        let x16 = cast[ptr UncheckedArray[uint16]](xNorm)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xNorm)
      let xBase = tok * nCols

      var bAcc = 0.0'f32
      var aAcc = 0.0'f32
      var blkIdx = warpId * 8'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        if curBlk < nBlocks:
          let xb = xBase + curBlk * 32'i32 + subOff
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          when xF16:
            let p0 = cast[ptr uint64](addr x16[xb])[]
            let p1 = cast[ptr uint64](addr x16[xb + 4'i32])[]
            x0 = hippoHalfToFloat(uint16(p0 and 0xFFFF'u64))
            x1 = hippoHalfToFloat(uint16((p0 shr 16'u64) and 0xFFFF'u64))
            x2 = hippoHalfToFloat(uint16((p0 shr 32'u64) and 0xFFFF'u64))
            x3 = hippoHalfToFloat(uint16(p0 shr 48'u64))
            x4 = hippoHalfToFloat(uint16(p1 and 0xFFFF'u64))
            x5 = hippoHalfToFloat(uint16((p1 shr 16'u64) and 0xFFFF'u64))
            x6 = hippoHalfToFloat(uint16((p1 shr 32'u64) and 0xFFFF'u64))
            x7 = hippoHalfToFloat(uint16(p1 shr 48'u64))
          else:
            when declared(hippoLoadF32x4):
              hippoLoadF32x4(addr x[xb], x0, x1, x2, x3)
              hippoLoadF32x4(addr x[xb + 4'i32], x4, x5, x6, x7)
            else:
              x0 = x[xb]; x1 = x[xb + 1'i32]; x2 = x[xb + 2'i32]; x3 = x[xb + 3'i32]
              x4 = x[xb + 4'i32]; x5 = x[xb + 5'i32]; x6 = x[xb + 6'i32]; x7 = x[xb + 7'i32]

          let bsB = betaBase + int64(curBlk) * 34'i64
          let dB = hippoHalfToFloat(uint16(wb[bsB]) or (uint16(wb[bsB + 1'i64]) shl 8))
          let qBa = hippoLoadU32(addr wb[bsB + 2'i64 + int64(subOff)])
          let qBb = hippoLoadU32(addr wb[bsB + 6'i64 + int64(subOff)])
          let dotB = hippoFmaf(cfloat(cast[int8](qBa and 0xFF'u32)), x0,
                     hippoFmaf(cfloat(cast[int8]((qBa shr 8'u32) and 0xFF'u32)), x1,
                     hippoFmaf(cfloat(cast[int8]((qBa shr 16'u32) and 0xFF'u32)), x2,
                     hippoFmaf(cfloat(cast[int8](qBa shr 24'u32)), x3,
                     hippoFmaf(cfloat(cast[int8](qBb and 0xFF'u32)), x4,
                     hippoFmaf(cfloat(cast[int8]((qBb shr 8'u32) and 0xFF'u32)), x5,
                     hippoFmaf(cfloat(cast[int8]((qBb shr 16'u32) and 0xFF'u32)), x6,
                               cfloat(cast[int8](qBb shr 24'u32)) * x7)))))))
          bAcc = hippoFmaf(dB, dotB, bAcc)

          let bsA = alphaBase + int64(curBlk) * 34'i64
          let dA = hippoHalfToFloat(uint16(wa[bsA]) or (uint16(wa[bsA + 1'i64]) shl 8))
          let qAa = hippoLoadU32(addr wa[bsA + 2'i64 + int64(subOff)])
          let qAb = hippoLoadU32(addr wa[bsA + 6'i64 + int64(subOff)])
          let dotA = hippoFmaf(cfloat(cast[int8](qAa and 0xFF'u32)), x0,
                     hippoFmaf(cfloat(cast[int8]((qAa shr 8'u32) and 0xFF'u32)), x1,
                     hippoFmaf(cfloat(cast[int8]((qAa shr 16'u32) and 0xFF'u32)), x2,
                     hippoFmaf(cfloat(cast[int8](qAa shr 24'u32)), x3,
                     hippoFmaf(cfloat(cast[int8](qAb and 0xFF'u32)), x4,
                     hippoFmaf(cfloat(cast[int8]((qAb shr 8'u32) and 0xFF'u32)), x5,
                     hippoFmaf(cfloat(cast[int8]((qAb shr 16'u32) and 0xFF'u32)), x6,
                               cfloat(cast[int8](qAb shr 24'u32)) * x7)))))))
          aAcc = hippoFmaf(dA, dotA, aAcc)
        blkIdx = blkIdx + GpuWarpsPerBlock.cint * 8'i32
      finalizeBetaAlphaGate(bAcc, aAcc, tid, h, tok, nVHeads, gateOut, betaOut, dtBias, aData)

  defineDeltaNetBetaAlphaGateQ8_0Kernel(deltaNetBetaAlphaGateQ8_0Kernel, false)
  defineDeltaNetBetaAlphaGateQ8_0Kernel(deltaNetBetaAlphaGateQ8_0F16XKernel, true)

  proc deltaNetBetaAlphaGateQ6KKernel(
    gateOut, betaOut, xNorm: ptr cfloat, wBetaData, wAlphaData: ptr uint8,
    dtBias, aData: ptr cfloat, nCols, nVHeads, isSplit: cint
  ) {.hippoGlobal.} =
    ## Fused Q6_K ssm_beta_alpha (or split ssm_beta + ssm_alpha) + gate/beta activation.
    let h = cint(blockIdx.x)
    let tok = cint(blockIdx.y)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let nBlocks = nCols div 256'i32
    let rowBytes = int64(nBlocks) * 210'i64
    let wb = cast[ptr UncheckedArray[uint8]](wBetaData)
    let wa = if isSplit != 0'i32: cast[ptr UncheckedArray[uint8]](wAlphaData) else: wb
    let betaBase = int64(h) * rowBytes
    let alphaBase = if isSplit != 0'i32: int64(h) * rowBytes else: int64(nVHeads + h) * rowBytes
    let x = cast[ptr UncheckedArray[cfloat]](xNorm)
    let xBase = tok * nCols

    var bAcc = 0.0'f32
    var aAcc = 0.0'f32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let xb = xBase + curBlk * 256'i32 + half * 128'i32 + lOff
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        template ld4(offExpr: cint, r0, r1, r2, r3: var cfloat) =
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr x[offExpr], r0, r1, r2, r3)
          else:
            r0 = x[offExpr]; r1 = x[offExpr + 1'i32]; r2 = x[offExpr + 2'i32]; r3 = x[offExpr + 3'i32]
        ld4(xb, x0, x1, x2, x3)
        ld4(xb + 32'i32, x4, x5, x6, x7)
        ld4(xb + 64'i32, x8, x9, x10, x11)
        ld4(xb + 96'i32, x12, x13, x14, x15)

        template dotQ6Blk(wArr: ptr UncheckedArray[uint8], baseOff: int64, dstAcc: var cfloat) =
          block:
            let bs = baseOff + int64(curBlk) * 210'i64
            let ql0w = hippoLoadU32(addr wArr[bs + int64(half * 64'i32 + lOff)])
            let ql1w = hippoLoadU32(addr wArr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
            let qhw = hippoLoadU32(addr wArr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
            let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
            let sc0 = cfloat(cast[int8](wArr[scBase]))
            let sc1 = cfloat(cast[int8](wArr[scBase + 2]))
            let sc2 = cfloat(cast[int8](wArr[scBase + 4]))
            let sc3 = cfloat(cast[int8](wArr[scBase + 6]))
            let dScale = hippoHalfToFloat(uint16(wArr[bs + 208]) or (uint16(wArr[bs + 209]) shl 8))
            var sum0 = 0.0'f32; var sum1 = 0.0'f32; var sum2 = 0.0'f32; var sum3 = 0.0'f32
            template q6Step(shE: uint32, xa, xb2, xc, xd: cfloat) =
              let p0 = (ql0w shr shE) and 0xFF'u32
              let p1 = (ql1w shr shE) and 0xFF'u32
              let ph = (qhw shr shE) and 0xFF'u32
              sum0 = hippoFmaf(cfloat(cint((p0 and 0x0F'u32) or ((ph and 3'u32) shl 4'u32)) - 32'i32), xa, sum0)
              sum1 = hippoFmaf(cfloat(cint((p1 and 0x0F'u32) or (((ph shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32), xb2, sum1)
              sum2 = hippoFmaf(cfloat(cint((p0 shr 4'u32) or (((ph shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32), xc, sum2)
              sum3 = hippoFmaf(cfloat(cint((p1 shr 4'u32) or (((ph shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32), xd, sum3)
            q6Step(0'u32, x0, x4, x8, x12)
            q6Step(8'u32, x1, x5, x9, x13)
            q6Step(16'u32, x2, x6, x10, x14)
            q6Step(24'u32, x3, x7, x11, x15)
            let blkDot = hippoFmaf(sc0, sum0, hippoFmaf(sc1, sum1, hippoFmaf(sc2, sum2, sc3 * sum3)))
            dstAcc = hippoFmaf(dScale, blkDot, dstAcc)

        dotQ6Blk(wb, betaBase, bAcc)
        dotQ6Blk(wa, alphaBase, aAcc)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32
    finalizeBetaAlphaGate(bAcc, aAcc, tid, h, tok, nVHeads, gateOut, betaOut, dtBias, aData)

  proc deltaNetBetaAlphaGateF32Kernel(
    gateOut, betaOut, xNorm: ptr cfloat, wBetaData, wAlphaData: ptr cfloat,
    dtBias, aData: ptr cfloat, nCols, nVHeads, isSplit: cint
  ) {.hippoGlobal.} =
    ## Fused F32 ssm_beta_alpha (or split ssm_beta + ssm_alpha) + gate/beta activation.
    let h = cint(blockIdx.x)
    let tok = cint(blockIdx.y)
    let tid = cint(threadIdx.x)
    let wb = cast[ptr UncheckedArray[cfloat]](wBetaData)
    let wa = if isSplit != 0'i32: cast[ptr UncheckedArray[cfloat]](wAlphaData) else: wb
    let betaBase = int64(h) * int64(nCols)
    let alphaBase = if isSplit != 0'i32: int64(h) * int64(nCols) else: int64(nVHeads + h) * int64(nCols)
    let x = cast[ptr UncheckedArray[cfloat]](xNorm)
    let xBase = tok * nCols

    var bAcc = 0.0'f32
    var aAcc = 0.0'f32
    var c = tid * 4'i32
    while c < nCols:
      var x0, x1, x2, x3, b0, b1, b2, b3, a0, a1, a2, a3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr x[xBase + c], x0, x1, x2, x3)
        hippoLoadF32x4(addr wb[betaBase + int64(c)], b0, b1, b2, b3)
        hippoLoadF32x4(addr wa[alphaBase + int64(c)], a0, a1, a2, a3)
      else:
        x0 = x[xBase + c]; x1 = x[xBase + c + 1'i32]; x2 = x[xBase + c + 2'i32]; x3 = x[xBase + c + 3'i32]
        b0 = wb[betaBase + int64(c)]; b1 = wb[betaBase + int64(c) + 1]; b2 = wb[betaBase + int64(c) + 2]; b3 = wb[betaBase + int64(c) + 3]
        a0 = wa[alphaBase + int64(c)]; a1 = wa[alphaBase + int64(c) + 1]; a2 = wa[alphaBase + int64(c) + 2]; a3 = wa[alphaBase + int64(c) + 3]
      bAcc = hippoFmaf(b0, x0, hippoFmaf(b1, x1, hippoFmaf(b2, x2, hippoFmaf(b3, x3, bAcc))))
      aAcc = hippoFmaf(a0, x0, hippoFmaf(a1, x1, hippoFmaf(a2, x2, hippoFmaf(a3, x3, aAcc))))
      c = c + GpuBlockSize.cint * 4'i32
    finalizeBetaAlphaGate(bAcc, aAcc, tid, h, tok, nVHeads, gateOut, betaOut, dtBias, aData)

when HasWmma16:
  template defineDeltaNetBaWmma64x16Kernel(procName: untyped, loadWTile64: untyped) =
    proc procName(gateOut, betaOut, xNorm: ptr cfloat, wBetaData, wAlphaData: ptr uint8,
                  dtBias, aData: ptr cfloat, nCols, nVHeads, seqLen, isSplit, xFp16Flag: cint) {.hippoGlobal.} =
      ## 128T (4-warp) 64x16 Bk64 single-launch fused DeltaNet Beta+Alpha+Gate WMMA prefill (optional FP16 x, ds_load_b128).
      var sW {.hippoShared16.}: array[64 * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let tokBase = cint(blockIdx.x) * 16'i32
      let wLocalRow = tid and 63'i32
      let wHalf = tid shr 6'i32
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32
      let gTok = tokBase + xLocalTok

      let wb = cast[ptr UncheckedArray[uint8]](wBetaData)
      let wa = if isSplit != 0'i32: cast[ptr UncheckedArray[uint8]](wAlphaData) else: wb
      let x = cast[ptr UncheckedArray[cfloat]](xNorm)
      let x16 = cast[ptr UncheckedArray[uint16]](xNorm)
      let isAlphaRow = wLocalRow >= nVHeads
      let gRow = if isSplit != 0'i32 and isAlphaRow: wLocalRow - nVHeads else: wLocalRow
      let rowValid = wLocalRow < 2'i32 * nVHeads

      var acc = hippoWmmaZeroF32()
      var kBase = 0'i32
      while kBase < nCols:
        if rowValid:
          if isSplit != 0'i32 and isAlphaRow:
            loadWTile64(wa, sW, gRow, wLocalRow, wHalf, nCols, kBase)
          else:
            loadWTile64(wb, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dstBase = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
          for i in 0 ..< 16:
            sW[dstBase + i] = 0'u16
            sW[dstBase + 32 + i] = 0'u16

        let xDst = int(xLocalTok) * WmmaStride64 + int(xColOff)
        if gTok < seqLen:
          let xSrc = gTok * nCols + kBase + xColOff
          if xFp16Flag != 0'i32:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr x16[xSrc], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            when declared(hippoLoadF32x4):
              hippoLoadF32x4(addr x[xSrc], v0, v1, v2, v3)
              hippoLoadF32x4(addr x[xSrc + 4'i32], v4, v5, v6, v7)
            else:
              v0 = x[xSrc]; v1 = x[xSrc + 1'i32]; v2 = x[xSrc + 2'i32]; v3 = x[xSrc + 3'i32]
              v4 = x[xSrc + 4'i32]; v5 = x[xSrc + 5'i32]; v6 = x[xSrc + 6'i32]; v7 = x[xSrc + 7'i32]
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v4, v5, v6, v7)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()

        let aTile = int(warpId * 16'i32) * WmmaStride64
        template stepK(ko: static int) =
          var fragA {.noinit.}: HippoWmmaTileFrag
          var fragB {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragA, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fragB, addr sX[ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fragB, fragA, acc)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        kBase = kBase + 64'i32

      wmmaFinalizeAcc(acc)
      let r = warpId * 16'i32 + lane16
      if r < 2'i32 * nVHeads:
        let gOut = cast[ptr UncheckedArray[cfloat]](gateOut)
        let bOut = cast[ptr UncheckedArray[cfloat]](betaOut)
        let dtb = cast[ptr UncheckedArray[cfloat]](dtBias)
        let ad = cast[ptr UncheckedArray[cfloat]](aData)
        let tBase = tokBase + laneHi
        if r < nVHeads:
          for i in 0 ..< 8:
            let tok = tBase + cint(i * 2)
            if tok < seqLen:
              let v = hippoWmmaGetF32(acc, i)
              bOut[tok * nVHeads + r] = 1.0'f32 / (1.0'f32 + hippoExpf(-v))
        else:
          let h = r - nVHeads
          let dtVal = dtb[h]
          let aVal = ad[h]
          for i in 0 ..< 8:
            let tok = tBase + cint(i * 2)
            if tok < seqLen:
              let v = hippoWmmaGetF32(acc, i)
              let xGate = v + dtVal
              let sp = if xGate > 20.0'f32: xGate else: hippoLog(1.0'f32 + hippoExpf(xGate))
              gOut[tok * nVHeads + h] = aVal * sp

  template defineDeltaNetBaWmma64x16SplitKernel(procName: untyped, loadWTile64: untyped) =
    proc procName(partOut, xNorm: ptr cfloat, wBetaData, wAlphaData: ptr uint8,
                  nCols, nVHeads, seqLen, kSplits, isSplit, xFp16Flag: cint) {.hippoGlobal.} =
      ## 128T (4-warp) 64x16 Bk64 Split-K WMMA DeltaNet Beta+Alpha phase 1 with native LDSM+HMMA (optional FP16 x).
      var sW {.hippoShared16.}: array[64 * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let tokBase = cint(blockIdx.x) * 16'i32
      let ks = cint(blockIdx.y)
      let wLocalRow = tid and 63'i32
      let wHalf = tid shr 6'i32
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32
      let gTok = tokBase + xLocalTok

      let wb = cast[ptr UncheckedArray[uint8]](wBetaData)
      let wa = if isSplit != 0'i32: cast[ptr UncheckedArray[uint8]](wAlphaData) else: wb
      let x = cast[ptr UncheckedArray[cfloat]](xNorm)
      let x16 = cast[ptr UncheckedArray[uint16]](xNorm)
      let isAlphaRow = wLocalRow >= nVHeads
      let gRow = if isSplit != 0'i32 and isAlphaRow: wLocalRow - nVHeads else: wLocalRow
      let rowValid = wLocalRow < 2'i32 * nVHeads

      let kTiles = nCols div 64'i32
      let baseT = kTiles div kSplits
      let remT = kTiles - baseT * kSplits
      let tStart = ks * baseT + (if ks < remT: ks else: remT)
      let tCnt = baseT + (if ks < remT: 1'i32 else: 0'i32)
      let kStart = tStart * 64'i32
      let kEnd = (tStart + tCnt) * 64'i32

      var acc = hippoWmmaZeroF32()
      var kBase = kStart
      while kBase < kEnd:
        if rowValid:
          if isSplit != 0'i32 and isAlphaRow:
            loadWTile64(wa, sW, gRow, wLocalRow, wHalf, nCols, kBase)
          else:
            loadWTile64(wb, sW, gRow, wLocalRow, wHalf, nCols, kBase)
        else:
          let dstBase = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
          for i in 0 ..< 16:
            sW[dstBase + i] = 0'u16
            sW[dstBase + 32 + i] = 0'u16

        let xDst = int(xLocalTok) * WmmaStride64 + int(xColOff)
        if gTok < seqLen:
          let xSrc = gTok * nCols + kBase + xColOff
          if xFp16Flag != 0'i32:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr x16[xSrc], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            when declared(hippoLoadF32x4):
              hippoLoadF32x4(addr x[xSrc], v0, v1, v2, v3)
              hippoLoadF32x4(addr x[xSrc + 4'i32], v4, v5, v6, v7)
            else:
              v0 = x[xSrc]; v1 = x[xSrc + 1'i32]; v2 = x[xSrc + 2'i32]; v3 = x[xSrc + 3'i32]
              v4 = x[xSrc + 4'i32]; v5 = x[xSrc + 5'i32]; v6 = x[xSrc + 6'i32]; v7 = x[xSrc + 7'i32]
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v4, v5, v6, v7)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()

        let aTile = int(warpId * 16'i32) * WmmaStride64
        template stepK(ko: static int) =
          var fragA {.noinit.}: HippoWmmaTileFrag
          var fragB {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragA, addr sW[aTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fragB, addr sX[ko], WmmaStride64, lane16)
          acc = wmmaMmaNative(fragB, fragA, acc)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        kBase = kBase + 64'i32

      wmmaFinalizeAcc(acc)
      let outCols = 2'i32 * nVHeads
      let r = warpId * 16'i32 + lane16
      if r < outCols:
        let dst = cast[ptr UncheckedArray[cfloat]](partOut)
        let sliceBase = int64(ks) * int64(seqLen) * int64(outCols)
        let tBase = tokBase + laneHi
        for i in 0 ..< 8:
          let tok = tBase + cint(i * 2)
          if tok < seqLen:
            dst[sliceBase + int64(tok) * int64(outCols) + int64(r)] = hippoWmmaGetF32(acc, i)

  proc deltaNetBaSplitReduceKernel(gateOut, betaOut, partIn, dtBias, aData: ptr cfloat,
                                   nVHeads, seqLen, kSplits: cint) {.hippoGlobal.} =
    ## Reduce Split-K partial slices and apply sigmoid beta + softplus*A gate activation.
    let outCols = 2'i32 * nVHeads
    let total = seqLen * outCols
    let idx = cint(blockIdx.x) * 256'i32 + cint(threadIdx.x)
    if idx >= total:
      return
    let p = cast[ptr UncheckedArray[cfloat]](partIn)
    var sum = 0.0'f32
    var ks = 0'i32
    while ks < kSplits:
      sum = sum + p[int64(ks) * int64(total) + int64(idx)]
      ks = ks + 1'i32
    let tok = idx div outCols
    let col = idx mod outCols
    if col < nVHeads:
      cast[ptr UncheckedArray[cfloat]](betaOut)[tok * nVHeads + col] = 1.0'f32 / (1.0'f32 + hippoExpf(-sum))
    else:
      let h = col - nVHeads
      let xGate = sum + cast[ptr UncheckedArray[cfloat]](dtBias)[h]
      let sp = if xGate > 20.0'f32: xGate else: hippoLog(1.0'f32 + hippoExpf(xGate))
      cast[ptr UncheckedArray[cfloat]](gateOut)[tok * nVHeads + h] = cast[ptr UncheckedArray[cfloat]](aData)[h] * sp

  template defineDeltaNetBaWmma64x32Q8_0Body(isSplitK: static bool) =
    ## Opt #188: 256T (8-warp 4x2) 64x32 Bk64 PipeX+Swz64 Q8_0 DeltaNet BA+Gate WMMA (0 LDG.U8, 0 SHFL CUDA epilogue).
    when HippoRuntime == "CUDA":
      const Stride64 = 64
    else:
      const Stride64 = WmmaStride64
    var sW {.hippoShared16.}: array[64 * Stride64, uint16]
    var sX {.hippoShared16.}: array[32 * Stride64, uint16]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let tokBase = cint(blockIdx.x) * 32'i32
    let wLr = tid shr 2'i32
    let wQ4 = tid and 3'i32
    let xLocalTok = tid shr 3'i32
    let xColOff = (tid and 7'i32) * 8'i32
    let gTok = tokBase + xLocalTok

    let wb = cast[ptr UncheckedArray[uint8]](wBetaData)
    let wa = if isSplit != 0'i32: cast[ptr UncheckedArray[uint8]](wAlphaData) else: wb
    let x = cast[ptr UncheckedArray[cfloat]](xNorm)
    let x16 = cast[ptr UncheckedArray[uint16]](xNorm)
    let isAlphaRow = wLr >= nVHeads
    let gRow = if isSplit != 0'i32 and isAlphaRow: wLr - nVHeads else: wLr
    let wSrc = if isSplit != 0'i32 and isAlphaRow: wa else: wb
    let rowValid = wLr < 2'i32 * nVHeads

    when HippoRuntime == "CUDA":
      let swzW = (int(wLr) and 7) shl 3
      let swzX = (int(xLocalTok) and 7) shl 3
    else:
      let swzW = 0
      let swzX = 0
    let oLo = int(wLr) * Stride64 + ((int(wQ4) * 8) xor swzW)
    let oHi = int(wLr) * Stride64 + ((int(wQ4) * 8 + 32) xor swzW)
    let xDst = int(xLocalTok) * Stride64 + (int(xColOff) xor swzX)
    let aRowOff = int(warpM * 16'i32)
    let bRowOff = int(warpN * 16'i32)
    let aTile = aRowOff * Stride64
    let bTile = bRowOff * Stride64

    when isSplitK:
      let ks = cint(blockIdx.y)
      let kTiles = nCols div 64'i32
      let baseT = kTiles div kSplits
      let remT = kTiles - baseT * kSplits
      let tStart = ks * baseT + (if ks < remT: ks else: remT)
      let tCnt = baseT + (if ks < remT: 1'i32 else: 0'i32)
      let kStart = tStart * 64'i32
      let kEnd = (tStart + tCnt) * 64'i32
    else:
      let kStart = 0'i32
      let kEnd = nCols

    let rowBytes = int64(nCols shr 5'i32) * 34'i64
    let rowBaseBytes = int64(gRow) * rowBytes
    let okX = if gTok < seqLen: 1'i32 else: 0'i32
    let xRowOff = int64(if okX != 0'i32: gTok else: 0'i32) * int64(nCols) + int64(xColOff)
    var xv {.noinit.}: WmmaX16Dev
    if xFp16Flag != 0'i32 and kStart < kEnd:
      wmmaLoad16BOutDev(addr xv, addr x16[xRowOff + int64(kStart)], okX)

    var acc = hippoWmmaZeroF32()
    var kBase = kStart
    while kBase < kEnd:
      if rowValid:
        let blk0 = kBase shr 5'i32
        let bs0 = rowBaseBytes + int64(blk0) * 34'i64
        let d0 = hippoHalfToFloat(cast[ptr uint16](addr wSrc[bs0])[])
        let d1 = hippoHalfToFloat(cast[ptr uint16](addr wSrc[bs0 + 34'i64])[])
        let p0 = bs0 + int64(wQ4 * 8'i32)
        let a0 = hippoLoadU32Aligned(addr wSrc[p0])
        let a1 = hippoLoadU32Aligned(addr wSrc[p0 + 4'i64])
        let a2 = hippoLoadU32Aligned(addr wSrc[p0 + 8'i64])
        let q0a = (a0 shr 16'u32) or (a1 shl 16'u32)
        let q0b = (a1 shr 16'u32) or (a2 shl 16'u32)
        let p1 = bs0 + 36'i64 + int64(wQ4 * 8'i32)
        let q1a = hippoLoadU32Aligned(addr wSrc[p1])
        let q1b = hippoLoadU32Aligned(addr wSrc[p1 + 4'i64])
        wmmaStoreHalf4U64(sW, oLo,
          d0 * cfloat(cast[int8](q0a and 0xFF'u32)),
          d0 * cfloat(cast[int8]((q0a shr 8'u32) and 0xFF'u32)),
          d0 * cfloat(cast[int8]((q0a shr 16'u32) and 0xFF'u32)),
          d0 * cfloat(cast[int8](q0a shr 24'u32)))
        wmmaStoreHalf4U64(sW, oLo + 4,
          d0 * cfloat(cast[int8](q0b and 0xFF'u32)),
          d0 * cfloat(cast[int8]((q0b shr 8'u32) and 0xFF'u32)),
          d0 * cfloat(cast[int8]((q0b shr 16'u32) and 0xFF'u32)),
          d0 * cfloat(cast[int8](q0b shr 24'u32)))
        wmmaStoreHalf4U64(sW, oHi,
          d1 * cfloat(cast[int8](q1a and 0xFF'u32)),
          d1 * cfloat(cast[int8]((q1a shr 8'u32) and 0xFF'u32)),
          d1 * cfloat(cast[int8]((q1a shr 16'u32) and 0xFF'u32)),
          d1 * cfloat(cast[int8](q1a shr 24'u32)))
        wmmaStoreHalf4U64(sW, oHi + 4,
          d1 * cfloat(cast[int8](q1b and 0xFF'u32)),
          d1 * cfloat(cast[int8]((q1b shr 8'u32) and 0xFF'u32)),
          d1 * cfloat(cast[int8]((q1b shr 16'u32) and 0xFF'u32)),
          d1 * cfloat(cast[int8](q1b shr 24'u32)))
      else:
        cast[ptr uint64](addr sW[oLo])[] = 0'u64
        cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
        cast[ptr uint64](addr sW[oHi])[] = 0'u64
        cast[ptr uint64](addr sW[oHi + 4])[] = 0'u64

      if xFp16Flag != 0'i32:
        wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
      elif okX != 0'i32:
        let xSrc = gTok * nCols + kBase + xColOff
        var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr x[xSrc], v0, v1, v2, v3)
          hippoLoadF32x4(addr x[xSrc + 4'i32], v4, v5, v6, v7)
        else:
          v0 = x[xSrc]; v1 = x[xSrc + 1'i32]; v2 = x[xSrc + 2'i32]; v3 = x[xSrc + 3'i32]
          v4 = x[xSrc + 4'i32]; v5 = x[xSrc + 5'i32]; v6 = x[xSrc + 6'i32]; v7 = x[xSrc + 7'i32]
        wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        wmmaStoreHalf4U64(sX, xDst + 4, v4, v5, v6, v7)
      else:
        cast[ptr uint64](addr sX[xDst])[] = 0'u64
        cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
      hippoSyncthreads()

      let nxtK = kBase + 64'i32
      if xFp16Flag != 0'i32 and nxtK < kEnd:
        wmmaLoad16BOutDev(addr xv, addr x16[xRowOff + int64(nxtK)], okX)

      template stepK(ko: static int) =
        var fragA {.noinit.}: HippoWmmaTileFrag
        var fragB {.noinit.}: HippoWmmaTileFrag
        when HippoRuntime == "CUDA":
          wmmaLoadTile16Swz64(fragA, addr sW[0], aRowOff, ko)
          wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, ko)
        else:
          wmmaLoadTile16(fragA, addr sW[aTile + ko], Stride64, lane16)
          wmmaLoadTile16(fragB, addr sX[bTile + ko], Stride64, lane16)
        acc = wmmaMmaNative(fragB, fragA, acc)
      stepK(0); stepK(16); stepK(32); stepK(48)
      hippoSyncthreads()
      kBase = nxtK

    let outCols = 2'i32 * nVHeads
    when HippoRuntime == "CUDA":
      let cg = lane shr 2'i32
      let ct2 = (lane and 3'i32) shl 1'i32
      let tok0 = tokBase + warpN * 16'i32 + cg
      let tok1 = tok0 + 8'i32
      let rLo0 = warpM * 16'i32 + ct2
      let rHi0 = rLo0 + 8'i32
      when isSplitK:
        let dst = cast[ptr UncheckedArray[cfloat]](partOut)
        let sliceBase = int64(ks) * int64(seqLen) * int64(outCols)
        template stSplit(tok, r: cint, v: cfloat) =
          if tok < seqLen and r < outCols:
            dst[sliceBase + int64(tok) * int64(outCols) + int64(r)] = v
        stSplit(tok0, rLo0, hippoWmmaGetF32(acc, 0))
        stSplit(tok0, rLo0 + 1'i32, hippoWmmaGetF32(acc, 1))
        stSplit(tok1, rLo0, hippoWmmaGetF32(acc, 2))
        stSplit(tok1, rLo0 + 1'i32, hippoWmmaGetF32(acc, 3))
        stSplit(tok0, rHi0, hippoWmmaGetF32(acc, 4))
        stSplit(tok0, rHi0 + 1'i32, hippoWmmaGetF32(acc, 5))
        stSplit(tok1, rHi0, hippoWmmaGetF32(acc, 6))
        stSplit(tok1, rHi0 + 1'i32, hippoWmmaGetF32(acc, 7))
      else:
        let gOut = cast[ptr UncheckedArray[cfloat]](gateOut)
        let bOut = cast[ptr UncheckedArray[cfloat]](betaOut)
        let dtb = cast[ptr UncheckedArray[cfloat]](dtBias)
        let ad = cast[ptr UncheckedArray[cfloat]](aData)
        template stFused(tok, r: cint, v: cfloat) =
          if tok < seqLen and r < outCols:
            if r < nVHeads:
              bOut[tok * nVHeads + r] = 1.0'f32 / (1.0'f32 + hippoExpf(-v))
            else:
              let h = r - nVHeads
              let xGate = v + dtb[h]
              let sp = if xGate > 20.0'f32: xGate else: hippoLog(1.0'f32 + hippoExpf(xGate))
              gOut[tok * nVHeads + h] = ad[h] * sp
        stFused(tok0, rLo0, hippoWmmaGetF32(acc, 0))
        stFused(tok0, rLo0 + 1'i32, hippoWmmaGetF32(acc, 1))
        stFused(tok1, rLo0, hippoWmmaGetF32(acc, 2))
        stFused(tok1, rLo0 + 1'i32, hippoWmmaGetF32(acc, 3))
        stFused(tok0, rHi0, hippoWmmaGetF32(acc, 4))
        stFused(tok0, rHi0 + 1'i32, hippoWmmaGetF32(acc, 5))
        stFused(tok1, rHi0, hippoWmmaGetF32(acc, 6))
        stFused(tok1, rHi0 + 1'i32, hippoWmmaGetF32(acc, 7))
    else:
      wmmaFinalizeAcc(acc)
      let r = warpM * 16'i32 + lane16
      if r < outCols:
        let tBase = tokBase + warpN * 16'i32 + laneHi
        when isSplitK:
          let dst = cast[ptr UncheckedArray[cfloat]](partOut)
          let sliceBase = int64(ks) * int64(seqLen) * int64(outCols)
          for i in 0 ..< 8:
            let tok = tBase + cint(i * 2)
            if tok < seqLen:
              dst[sliceBase + int64(tok) * int64(outCols) + int64(r)] = hippoWmmaGetF32(acc, i)
        else:
          let gOut = cast[ptr UncheckedArray[cfloat]](gateOut)
          let bOut = cast[ptr UncheckedArray[cfloat]](betaOut)
          let dtb = cast[ptr UncheckedArray[cfloat]](dtBias)
          let ad = cast[ptr UncheckedArray[cfloat]](aData)
          if r < nVHeads:
            for i in 0 ..< 8:
              let tok = tBase + cint(i * 2)
              if tok < seqLen:
                let v = hippoWmmaGetF32(acc, i)
                bOut[tok * nVHeads + r] = 1.0'f32 / (1.0'f32 + hippoExpf(-v))
          else:
            let h = r - nVHeads
            let dtVal = dtb[h]
            let aVal = ad[h]
            for i in 0 ..< 8:
              let tok = tBase + cint(i * 2)
              if tok < seqLen:
                let v = hippoWmmaGetF32(acc, i)
                let xGate = v + dtVal
                let sp = if xGate > 20.0'f32: xGate else: hippoLog(1.0'f32 + hippoExpf(xGate))
                gOut[tok * nVHeads + h] = aVal * sp

  proc deltaNetBaWmma64x32Q8_0Kernel(gateOut, betaOut, xNorm: ptr cfloat, wBetaData, wAlphaData: ptr uint8,
                                     dtBias, aData: ptr cfloat, nCols, nVHeads, seqLen, isSplit, xFp16Flag: cint) {.hippoGlobal.} =
    ## Opt #188: 256T 64x32 Bk64 PipeX+Swz64 single-launch Q8_0 DeltaNet Beta+Alpha+Gate WMMA prefill.
    defineDeltaNetBaWmma64x32Q8_0Body(false)

  proc deltaNetBaWmma64x32SplitQ8_0Kernel(partOut, xNorm: ptr cfloat, wBetaData, wAlphaData: ptr uint8,
                                          nCols, nVHeads, seqLen, kSplits, isSplit, xFp16Flag: cint) {.hippoGlobal.} =
    ## Opt #188: 256T 64x32 Bk64 PipeX+Swz64 Split-K Q8_0 DeltaNet Beta+Alpha WMMA prefill phase 1.
    defineDeltaNetBaWmma64x32Q8_0Body(true)

  defineDeltaNetBaWmma64x16Kernel(deltaNetBaWmma64x16Q6KKernel, wmmaLoadTile64Q6K)
  defineDeltaNetBaWmma64x16Kernel(deltaNetBaWmma64x16Q4KKernel, wmmaLoadTile64Q4K)
  defineDeltaNetBaWmma64x16Kernel(deltaNetBaWmma64x16Q5KKernel, wmmaLoadTile64Q5K)
  defineDeltaNetBaWmma64x16SplitKernel(deltaNetBaWmma64x16SplitQ6KKernel, wmmaLoadTile64Q6K)
  defineDeltaNetBaWmma64x16SplitKernel(deltaNetBaWmma64x16SplitQ4KKernel, wmmaLoadTile64Q4K)
  defineDeltaNetBaWmma64x16SplitKernel(deltaNetBaWmma64x16SplitQ5KKernel, wmmaLoadTile64Q5K)

proc canDeltaNetBaWmmaFp16X*(qType: int32, nCols, nVHeads, seqLen: int): bool =
  ## Return true when gpuDeltaNetBetaAlphaGateQuant dispatches the WMMA prefill path supporting FP16 input activations.
  when HasWmma16:
    gpuSupportsWmma16() and seqLen >= 9 and
      nVHeads > 0 and nVHeads <= 32 and
      ((qType == GgmlTypeQ8_0 and (nCols and 63) == 0) or
       (qType in [GgmlTypeQ6K, GgmlTypeQ4K, GgmlTypeQ5K] and (nCols and 255) == 0))
  else:
    discard qType; discard nCols; discard nVHeads; discard seqLen
    false

proc canDeltaNetBaFp16X*(qType: int32, nCols, nVHeads, seqLen: int): bool =
  ## Return true when gpuDeltaNetBetaAlphaGateQuant supports direct FP16 input activations (WMMA or Q8_0 small-batch).
  if canDeltaNetBaWmmaFp16X(qType, nCols, nVHeads, seqLen):
    return true
  when HippoWarpSize >= 32:
    seqLen >= 1 and seqLen <= 8 and nVHeads > 0 and qType == GgmlTypeQ8_0 and (nCols and 31) == 0
  else:
    false

proc gpuDeltaNetBetaAlphaGateQuant*(gateOut, betaOut, xNorm, wBeta, wAlpha, dtBias, aData: pointer,
                                    qType: int32, nCols, nVHeads, seqLen: int,
                                    isSplit: bool, stream: HippoStream,
                                    partBuf: pointer = nil, partBufBytes: int = 0,
                                    xIsFp16 = false): bool =
  ## Fused quantized (Q8_0, Q6_K, Q4_K, Q5_K, F32) ssm_beta_alpha / split ssm_beta+alpha + gate/beta (optional FP16 x on WMMA).
  when not HasWmma16:
    discard xIsFp16
  when HasWmma16:
    if gpuSupportsWmma16() and seqLen >= 9 and
       nVHeads > 0 and nVHeads <= 32:
      let q8Ok = qType == GgmlTypeQ8_0 and (nCols and 63) == 0
      let qkOk = qType in [GgmlTypeQ6K, GgmlTypeQ4K, GgmlTypeQ5K] and (nCols and 255) == 0
      if q8Ok or qkOk:
        var go = gateOut; var bo = betaOut; var xp = xNorm
        var wb = wBeta; var wa = wAlpha; var dt = dtBias; var ad = aData
        var nc = nCols.cint; var nv = nVHeads.cint; var sl = seqLen.cint
        var sp = (if isSplit: 1'i32 else: 0'i32)
        var x16F = (if xIsFp16: 1'i32 else: 0'i32)
        let kTiles = nCols div 64
        let cu = getCachedGpuCuCount()
        if qType == GgmlTypeQ8_0:
          let tBlksInt = (seqLen + 31) div 32
          let tBlks = uint32(tBlksInt)
          let targetBlocks = if HippoRuntime == "CUDA" and cu >= 64: cu * 2
                             else: min(64, max(32, cu * 2))
          var kSplits =
            if partBuf == nil:
              1
            elif HippoRuntime == "CUDA" and cu >= 64:
              if tBlksInt >= cu: 1
              else: min(16, max(1, targetBlocks div tBlksInt))
            elif tBlksInt >= 16:
              1
            else:
              min(8, max(1, (targetBlocks + tBlksInt - 1) div tBlksInt))
          let sliceBytes = seqLen * 2 * nVHeads * sizeof(float32)
          if kSplits > kTiles:
            kSplits = kTiles
          if sliceBytes > 0 and kSplits * sliceBytes > partBufBytes:
            kSplits = partBufBytes div sliceBytes
          let blkW = newDim3(256'u32)
          if kSplits > 1:
            var pp = partBuf; var ksp = kSplits.cint
            hippoLaunchKernel(deltaNetBaWmma64x32SplitQ8_0Kernel,
                              gridDim = newDim3(tBlks, kSplits.uint32), blockDim = blkW,
                              stream = stream, args = hippoArgs(pp, xp, wb, wa, nc, nv, sl, ksp, sp, x16F))
            let redBlks = uint32((seqLen * 2 * nVHeads + 255) div 256)
            hippoLaunchKernel(deltaNetBaSplitReduceKernel, gridDim = newDim3(redBlks),
                              blockDim = newDim3(256'u32), stream = stream,
                              args = hippoArgs(go, bo, pp, dt, ad, nv, sl, ksp))
          else:
            hippoLaunchKernel(deltaNetBaWmma64x32Q8_0Kernel, gridDim = newDim3(tBlks), blockDim = blkW,
                              stream = stream, args = hippoArgs(go, bo, xp, wb, wa, dt, ad, nc, nv, sl, sp, x16F))
          return true
        let tBlksInt = (seqLen + 15) div 16
        let tBlks = uint32(tBlksInt)
        let targetBlocks = if cu >= 64: cu * 2 elif cu >= 16: cu * 4 else: max(1, cu * 2)
        var kSplits = if partBuf == nil: 1 else: min(8, max(1, (targetBlocks + tBlksInt - 1) div tBlksInt))
        let sliceBytes = seqLen * 2 * nVHeads * sizeof(float32)
        if kSplits > kTiles:
          kSplits = kTiles
        if sliceBytes > 0 and kSplits * sliceBytes > partBufBytes:
          kSplits = partBufBytes div sliceBytes
        if kSplits > 1:
          var pp = partBuf; var ksp = kSplits.cint
          let gridS = newDim3(tBlks, kSplits.uint32)
          let blkW = newDim3(128'u32)
          case qType
          of GgmlTypeQ6K:
            hippoLaunchKernel(deltaNetBaWmma64x16SplitQ6KKernel, gridDim = gridS, blockDim = blkW,
                              stream = stream, args = hippoArgs(pp, xp, wb, wa, nc, nv, sl, ksp, sp, x16F))
          of GgmlTypeQ4K:
            hippoLaunchKernel(deltaNetBaWmma64x16SplitQ4KKernel, gridDim = gridS, blockDim = blkW,
                              stream = stream, args = hippoArgs(pp, xp, wb, wa, nc, nv, sl, ksp, sp, x16F))
          else:
            hippoLaunchKernel(deltaNetBaWmma64x16SplitQ5KKernel, gridDim = gridS, blockDim = blkW,
                              stream = stream, args = hippoArgs(pp, xp, wb, wa, nc, nv, sl, ksp, sp, x16F))
          let redBlks = uint32((seqLen * 2 * nVHeads + 255) div 256)
          hippoLaunchKernel(deltaNetBaSplitReduceKernel, gridDim = newDim3(redBlks),
                            blockDim = newDim3(256'u32), stream = stream,
                            args = hippoArgs(go, bo, pp, dt, ad, nv, sl, ksp))
          return true
        let grid1 = newDim3(tBlks)
        let blkW = newDim3(128'u32)
        case qType
        of GgmlTypeQ6K:
          hippoLaunchKernel(deltaNetBaWmma64x16Q6KKernel, gridDim = grid1, blockDim = blkW,
                            stream = stream, args = hippoArgs(go, bo, xp, wb, wa, dt, ad, nc, nv, sl, sp, x16F))
        of GgmlTypeQ4K:
          hippoLaunchKernel(deltaNetBaWmma64x16Q4KKernel, gridDim = grid1, blockDim = blkW,
                            stream = stream, args = hippoArgs(go, bo, xp, wb, wa, dt, ad, nc, nv, sl, sp, x16F))
        else:
          hippoLaunchKernel(deltaNetBaWmma64x16Q5KKernel, gridDim = grid1, blockDim = blkW,
                            stream = stream, args = hippoArgs(go, bo, xp, wb, wa, dt, ad, nc, nv, sl, sp, x16F))
        return true
  when HippoWarpSize >= 32:
    if seqLen > 8:
      return false
    let grid = newDim3(nVHeads.uint32, seqLen.uint32)
    let blk = newDim3(GpuBlockSize.uint32)
    var go = gateOut; var bo = betaOut; var xp = xNorm
    var wb = wBeta; var wa = wAlpha; var dt = dtBias; var ad = aData
    var nc = nCols.cint; var nv = nVHeads.cint
    var sp = (if isSplit: 1'i32 else: 0'i32)
    if qType == GgmlTypeQ8_0 and (nCols and 31) == 0:
      if xIsFp16:
        hippoLaunchKernel(deltaNetBetaAlphaGateQ8_0F16XKernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(go, bo, xp, wb, wa, dt, ad, nc, nv, sp))
      else:
        hippoLaunchKernel(deltaNetBetaAlphaGateQ8_0Kernel, gridDim = grid, blockDim = blk,
                          stream = stream, args = hippoArgs(go, bo, xp, wb, wa, dt, ad, nc, nv, sp))
      return true
    if xIsFp16:
      return false
    if qType == GgmlTypeQ6K and (nCols and 255) == 0:
      hippoLaunchKernel(deltaNetBetaAlphaGateQ6KKernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(go, bo, xp, wb, wa, dt, ad, nc, nv, sp))
      return true
    if qType == GgmlTypeF32 and (nCols and 3) == 0:
      hippoLaunchKernel(deltaNetBetaAlphaGateF32Kernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(go, bo, xp, wb, wa, dt, ad, nc, nv, sp))
      return true
  else:
    discard gateOut; discard betaOut; discard xNorm; discard wBeta; discard wAlpha
    discard dtBias; discard aData; discard qType; discard nCols; discard nVHeads
    discard seqLen; discard isSplit; discard stream; discard partBuf; discard partBufBytes
  false

# ---------------------------------------------------------------------------
# Fused BF16 Hyper-Connections kernels (full CU occupancy + zero gate buffer)
# ---------------------------------------------------------------------------

proc hcDownInjectSiluBf16Kernel(loOut, injectOut, xn: ptr cfloat, wData: ptr uint8,
                                hcDim, hcLowRank, hc: cint,
                                invHc: cfloat, hasInject: cint) {.hippoGlobal.} =
  ## 1 block (256 threads) per output row for BF16 hc_down_inject + 1/hc scale + SiLU/split.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let row = cint(blockIdx.x)
  let tok = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let w = cast[ptr UncheckedArray[uint8]](wData)
  let x = cast[ptr UncheckedArray[cfloat]](xn)
  let xBase = tok * hcDim
  let wBase = int64(row) * int64(hcDim) * 2'i64

  var acc = 0.0'f32
  let nVec = hcDim and (not 3'i32)
  var c = cint(tid) * 4'i32
  when declared(hippoLoadF32x4):
    var x0, x1, x2, x3: cfloat
  while c < nVec:
    let bo = wBase + int64(c) * 2'i64
    let u0 = hippoLoadU32(addr w[bo])
    let u1 = hippoLoadU32(addr w[bo + 4'i64])
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr x[xBase + c], x0, x1, x2, x3)
      acc = hippoFmaf(cast[cfloat](u0 shl 16'u32), x0, acc)
      acc = hippoFmaf(cast[cfloat](u0 and 0xFFFF0000'u32), x1, acc)
      acc = hippoFmaf(cast[cfloat](u1 shl 16'u32), x2, acc)
      acc = hippoFmaf(cast[cfloat](u1 and 0xFFFF0000'u32), x3, acc)
    else:
      acc = hippoFmaf(cast[cfloat](u0 shl 16'u32), x[xBase + c], acc)
      acc = hippoFmaf(cast[cfloat](u0 and 0xFFFF0000'u32), x[xBase + c + 1'i32], acc)
      acc = hippoFmaf(cast[cfloat](u1 shl 16'u32), x[xBase + c + 2'i32], acc)
      acc = hippoFmaf(cast[cfloat](u1 and 0xFFFF0000'u32), x[xBase + c + 3'i32], acc)
    c = c + GpuBlockSize.cint * 4'i32
  var rem = nVec + cint(tid)
  while rem < hcDim:
    let bo = wBase + int64(rem) * 2'i64
    let b = uint16(w[bo]) or (uint16(w[bo + 1'i64]) shl 8)
    acc = hippoFmaf(bf16BitsToFloat(b), x[xBase + rem], acc)
    rem = rem + GpuBlockSize.cint

  sdata[tid] = acc
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  if tid == 0:
    let val = sdata[0] * invHc
    if row < hcLowRank:
      cast[ptr UncheckedArray[cfloat]](loOut)[tok * hcLowRank + row] =
        val / (1.0'f32 + hippoExpf(-val))
    elif hasInject != 0'i32:
      cast[ptr UncheckedArray[cfloat]](injectOut)[tok * hc + (row - hcLowRank)] = val

when HippoWarpSize >= 32:
  const HcPrefillTileT = 4

  template forHcTile4(nTokExpr: cint, a0, a1, a2, a3: var cfloat, body: untyped) =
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

  proc hcDownInjectSiluBf16PrefillKernel(loOut, injectOut, xn: ptr cfloat, wData: ptr uint8,
                                         hcDim, hcLowRank, hc, nRows, seqLen: cint,
                                         invHc: cfloat, hasInject: cint) {.hippoGlobal.} =
    ## Tiled BF16 HC down+inject prefill kernel reusing each weight row across 4 tokens in VGPRs.
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if row >= nRows:
      return
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let w = cast[ptr UncheckedArray[uint8]](wData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let wBase = int64(row) * int64(hcDim) * 2'i64
    let nVec = hcDim and (not 3'i32)

    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

    var c = lane * 4'i32
    while c < nVec:
      let bo = wBase + int64(c) * 2'i64
      when declared(hippoLoadU64):
        let qw = hippoLoadU64(addr w[bo])
        let u0 = uint32(qw and 0xFFFFFFFF'u64)
        let u1 = uint32(qw shr 32'u64)
      else:
        let u0 = hippoLoadU32(addr w[bo])
        let u1 = hippoLoadU32(addr w[bo + 4'i64])
      let w0 = cast[cfloat](u0 shl 16'u32)
      let w1 = cast[cfloat](u0 and 0xFFFF0000'u32)
      let w2 = cast[cfloat](u1 shl 16'u32)
      let w3 = cast[cfloat](u1 and 0xFFFF0000'u32)
      forHcTile4(nTok, a0, a1, a2, a3):
        var x0, x1, x2, x3: cfloat
        let xb = (tokBase + t) * hcDim + c
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr x[xb], x0, x1, x2, x3)
        else:
          x0 = x[xb]; x1 = x[xb + 1'i32]; x2 = x[xb + 2'i32]; x3 = x[xb + 3'i32]
        accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accVar))))
      c = c + 128'i32

    forHcTile4(nTok, a0, a1, a2, a3):
      let sum = warpReduceSum(accVar)
      if lane == 0'i32:
        let val = sum * invHc
        let tok = tokBase + t
        if row < hcLowRank:
          cast[ptr UncheckedArray[cfloat]](loOut)[tok * hcLowRank + row] =
            val / (1.0'f32 + hippoExpf(-val))
        elif hasInject != 0'i32:
          cast[ptr UncheckedArray[cfloat]](injectOut)[tok * hc + (row - hcLowRank)] = val

  proc hcUpGatedMeanBf16PrefillKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                      hc, nEmb, hcLowRank, seqLen: cint,
                                      invHc: cfloat) {.hippoGlobal.} =
    ## Tiled BF16 HC up-projection + sigmoid gate + stream mean reusing weights across 4 tokens in VGPRs.
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    let rowBytes = int64(hcLowRank) * 2'i64
    let nVec = hcLowRank and (not 3'i32)

    var s0 = 0.0'f32; var s1 = 0.0'f32; var s2 = 0.0'f32; var s3 = 0.0'f32

    var s = 0'i32
    while s < hc:
      let wBase = int64(s * nEmb + d) * rowBytes
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var c = lane * 4'i32
      while c < nVec:
        let bo = wBase + int64(c) * 2'i64
        when declared(hippoLoadU64):
          let qw = hippoLoadU64(addr w[bo])
          let u0 = uint32(qw and 0xFFFFFFFF'u64)
          let u1 = uint32(qw shr 32'u64)
        else:
          let u0 = hippoLoadU32(addr w[bo])
          let u1 = hippoLoadU32(addr w[bo + 4'i64])
        let w0 = cast[cfloat](u0 shl 16'u32)
        let w1 = cast[cfloat](u0 and 0xFFFF0000'u32)
        let w2 = cast[cfloat](u1 shl 16'u32)
        let w3 = cast[cfloat](u1 and 0xFFFF0000'u32)
        forHcTile4(nTok, g0, g1, g2, g3):
          var l0, l1, l2, l3: cfloat
          let lb = (tokBase + t) * hcLowRank + c
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr loArr[lb], l0, l1, l2, l3)
          else:
            l0 = loArr[lb]; l1 = loArr[lb + 1'i32]; l2 = loArr[lb + 2'i32]; l3 = loArr[lb + 3'i32]
          accVar = hippoFmaf(w0, l0, hippoFmaf(w1, l1, hippoFmaf(w2, l2, hippoFmaf(w3, l3, accVar))))
        c = c + 128'i32
      let gv0 = warpReduceSum(g0)
      let gv1 = warpReduceSum(g1)
      let gv2 = warpReduceSum(g2)
      let gv3 = warpReduceSum(g3)
      if lane == 0'i32:
        if nTok > 0'i32: s0 = s0 + x[((tokBase + 0'i32) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv0))
        if nTok > 1'i32: s1 = s1 + x[((tokBase + 1'i32) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv1))
        if nTok > 2'i32: s2 = s2 + x[((tokBase + 2'i32) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv2))
        if nTok > 3'i32: s3 = s3 + x[((tokBase + 3'i32) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv3))
      s = s + 1'i32

    if lane == 0'i32:
      if nTok > 0'i32: cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + 0'i32) * nEmb + d] = s0 * invHc
      if nTok > 1'i32: cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + 1'i32) * nEmb + d] = s1 * invHc
      if nTok > 2'i32: cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + 2'i32) * nEmb + d] = s2 * invHc
      if nTok > 3'i32: cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + 3'i32) * nEmb + d] = s3 * invHc

proc gpuHcDownInjectSiluBf16*(loOut, injectOut, xn, wDownInject: pointer,
                              hcDim, hcLowRank, hc, nRows, seqLen: int,
                              stream: HippoStream) =
  ## Fused BF16 HC down+inject matmul + 1/hc scale + SiLU/split (tiled across tokens during prefill).
  var lp = loOut; var ip = injectOut; var xp = xn; var wp = wDownInject
  var hd = hcDim.cint; var lr = hcLowRank.cint; var c = hc.cint
  var invHc = cfloat(1.0 / float(hc))
  var hi = if injectOut != nil: 1'i32 else: 0'i32
  when HippoWarpSize >= 32:
    if seqLen >= 2 and (hcDim and 3) == 0:
      let gridP = newDim3(((nRows + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32,
                          ((seqLen + HcPrefillTileT - 1) div HcPrefillTileT).uint32)
      var nr = nRows.cint; var sl = seqLen.cint
      hippoLaunchKernel(hcDownInjectSiluBf16PrefillKernel, gridDim = gridP,
                        blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                        args = hippoArgs(lp, ip, xp, wp, hd, lr, c, nr, sl, invHc, hi))
      return
  let grid = newDim3(nRows.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  hippoLaunchKernel(hcDownInjectSiluBf16Kernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(lp, ip, xp, wp, hd, lr, c, invHc, hi))

proc hcUpGatedMeanBf16Kernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                             hc, nEmb, hcLowRank: cint, invHc: cfloat) {.hippoGlobal.} =
  ## Fused BF16 wUp * lo + sigmoid gate + stream mean across hc streams (reads lo once per d).
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
  else:
    let lane = 0'i32
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + tid
    if tid >= GpuWarpsPerBlock.cint:
      return
  if d >= nEmb:
    return
  let tok = cint(blockIdx.y)
  let w = cast[ptr UncheckedArray[uint8]](wUpData)
  let x = cast[ptr UncheckedArray[cfloat]](xn)
  let loArr = cast[ptr UncheckedArray[cfloat]](lo)
  let loBase = tok * hcLowRank
  let rowBytes = int64(hcLowRank) * 2'i64

  if hc == 4'i32:
    let wBase0 = int64(d) * rowBytes
    let wBase1 = int64(nEmb + d) * rowBytes
    let wBase2 = int64(2'i32 * nEmb + d) * rowBytes
    let wBase3 = int64(3'i32 * nEmb + d) * rowBytes
    var g0 = 0.0'f32
    var g1 = 0.0'f32
    var g2 = 0.0'f32
    var g3 = 0.0'f32
    when HippoWarpSize >= 32:
      let nVec = hcLowRank and (not 3'i32)
      var c = lane * 4'i32
      while c < nVec:
        var l0, l1, l2, l3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[loBase + c], l0, l1, l2, l3)
        else:
          l0 = loArr[loBase + c]
          l1 = loArr[loBase + c + 1'i32]
          l2 = loArr[loBase + c + 2'i32]
          l3 = loArr[loBase + c + 3'i32]
        let bo = int64(c) * 2'i64
        when declared(hippoLoadU64):
          let q0 = hippoLoadU64(addr w[wBase0 + bo])
          let a0 = uint32(q0 and 0xFFFFFFFF'u64); let b0 = uint32(q0 shr 32'u64)
          g0 = hippoFmaf(cast[cfloat](a0 shl 16'u32), l0, g0)
          g0 = hippoFmaf(cast[cfloat](a0 and 0xFFFF0000'u32), l1, g0)
          g0 = hippoFmaf(cast[cfloat](b0 shl 16'u32), l2, g0)
          g0 = hippoFmaf(cast[cfloat](b0 and 0xFFFF0000'u32), l3, g0)
          let q1 = hippoLoadU64(addr w[wBase1 + bo])
          let a1 = uint32(q1 and 0xFFFFFFFF'u64); let b1 = uint32(q1 shr 32'u64)
          g1 = hippoFmaf(cast[cfloat](a1 shl 16'u32), l0, g1)
          g1 = hippoFmaf(cast[cfloat](a1 and 0xFFFF0000'u32), l1, g1)
          g1 = hippoFmaf(cast[cfloat](b1 shl 16'u32), l2, g1)
          g1 = hippoFmaf(cast[cfloat](b1 and 0xFFFF0000'u32), l3, g1)
          let q2 = hippoLoadU64(addr w[wBase2 + bo])
          let a2 = uint32(q2 and 0xFFFFFFFF'u64); let b2 = uint32(q2 shr 32'u64)
          g2 = hippoFmaf(cast[cfloat](a2 shl 16'u32), l0, g2)
          g2 = hippoFmaf(cast[cfloat](a2 and 0xFFFF0000'u32), l1, g2)
          g2 = hippoFmaf(cast[cfloat](b2 shl 16'u32), l2, g2)
          g2 = hippoFmaf(cast[cfloat](b2 and 0xFFFF0000'u32), l3, g2)
          let q3 = hippoLoadU64(addr w[wBase3 + bo])
          let a3 = uint32(q3 and 0xFFFFFFFF'u64); let b3 = uint32(q3 shr 32'u64)
          g3 = hippoFmaf(cast[cfloat](a3 shl 16'u32), l0, g3)
          g3 = hippoFmaf(cast[cfloat](a3 and 0xFFFF0000'u32), l1, g3)
          g3 = hippoFmaf(cast[cfloat](b3 shl 16'u32), l2, g3)
          g3 = hippoFmaf(cast[cfloat](b3 and 0xFFFF0000'u32), l3, g3)
        else:
          let a0 = hippoLoadU32(addr w[wBase0 + bo]); let b0 = hippoLoadU32(addr w[wBase0 + bo + 4'i64])
          g0 = hippoFmaf(cast[cfloat](a0 shl 16'u32), l0, g0)
          g0 = hippoFmaf(cast[cfloat](a0 and 0xFFFF0000'u32), l1, g0)
          g0 = hippoFmaf(cast[cfloat](b0 shl 16'u32), l2, g0)
          g0 = hippoFmaf(cast[cfloat](b0 and 0xFFFF0000'u32), l3, g0)
          let a1 = hippoLoadU32(addr w[wBase1 + bo]); let b1 = hippoLoadU32(addr w[wBase1 + bo + 4'i64])
          g1 = hippoFmaf(cast[cfloat](a1 shl 16'u32), l0, g1)
          g1 = hippoFmaf(cast[cfloat](a1 and 0xFFFF0000'u32), l1, g1)
          g1 = hippoFmaf(cast[cfloat](b1 shl 16'u32), l2, g1)
          g1 = hippoFmaf(cast[cfloat](b1 and 0xFFFF0000'u32), l3, g1)
          let a2 = hippoLoadU32(addr w[wBase2 + bo]); let b2 = hippoLoadU32(addr w[wBase2 + bo + 4'i64])
          g2 = hippoFmaf(cast[cfloat](a2 shl 16'u32), l0, g2)
          g2 = hippoFmaf(cast[cfloat](a2 and 0xFFFF0000'u32), l1, g2)
          g2 = hippoFmaf(cast[cfloat](b2 shl 16'u32), l2, g2)
          g2 = hippoFmaf(cast[cfloat](b2 and 0xFFFF0000'u32), l3, g2)
          let a3 = hippoLoadU32(addr w[wBase3 + bo]); let b3 = hippoLoadU32(addr w[wBase3 + bo + 4'i64])
          g3 = hippoFmaf(cast[cfloat](a3 shl 16'u32), l0, g3)
          g3 = hippoFmaf(cast[cfloat](a3 and 0xFFFF0000'u32), l1, g3)
          g3 = hippoFmaf(cast[cfloat](b3 shl 16'u32), l2, g3)
          g3 = hippoFmaf(cast[cfloat](b3 and 0xFFFF0000'u32), l3, g3)
        c = c + 128'i32
      g0 = warpReduceSum(g0)
      g1 = warpReduceSum(g1)
      g2 = warpReduceSum(g2)
      g3 = warpReduceSum(g3)
    else:
      var c = 0'i32
      while c < hcLowRank:
        let lv = loArr[loBase + c]
        let bo = int64(c) * 2'i64
        g0 = hippoFmaf(bf16BitsToFloat(uint16(w[wBase0 + bo]) or (uint16(w[wBase0 + bo + 1'i64]) shl 8)), lv, g0)
        g1 = hippoFmaf(bf16BitsToFloat(uint16(w[wBase1 + bo]) or (uint16(w[wBase1 + bo + 1'i64]) shl 8)), lv, g1)
        g2 = hippoFmaf(bf16BitsToFloat(uint16(w[wBase2 + bo]) or (uint16(w[wBase2 + bo + 1'i64]) shl 8)), lv, g2)
        g3 = hippoFmaf(bf16BitsToFloat(uint16(w[wBase3 + bo]) or (uint16(w[wBase3 + bo + 1'i64]) shl 8)), lv, g3)
        c = c + 1'i32
    if lane == 0'i32:
      let xb = tok * 4'i32 * nEmb + d
      let sum = x[xb] / (1.0'f32 + hippoExpf(-g0)) +
                x[xb + nEmb] / (1.0'f32 + hippoExpf(-g1)) +
                x[xb + 2'i32 * nEmb] / (1.0'f32 + hippoExpf(-g2)) +
                x[xb + 3'i32 * nEmb] / (1.0'f32 + hippoExpf(-g3))
      cast[ptr UncheckedArray[cfloat]](mixedOut)[tok * nEmb + d] = sum * invHc
  else:
    var sum = 0.0'f32
    var s = 0'i32
    while s < hc:
      let wBase = int64(s * nEmb + d) * rowBytes
      var g = 0.0'f32
      when HippoWarpSize >= 32:
        var c = lane
        while c < hcLowRank:
          let bo = int64(c) * 2'i64
          let b = uint16(w[wBase + bo]) or (uint16(w[wBase + bo + 1'i64]) shl 8)
          g = hippoFmaf(bf16BitsToFloat(b), loArr[loBase + c], g)
          c = c + 32'i32
        g = warpReduceSum(g)
      else:
        var c = 0'i32
        while c < hcLowRank:
          let bo = int64(c) * 2'i64
          let b = uint16(w[wBase + bo]) or (uint16(w[wBase + bo + 1'i64]) shl 8)
          g = hippoFmaf(bf16BitsToFloat(b), loArr[loBase + c], g)
          c = c + 1'i32
      if lane == 0'i32:
        sum = sum + x[(tok * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-g))
      s = s + 1'i32
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[tok * nEmb + d] = sum * invHc

proc gpuHcUpGatedMeanBf16*(mixedOut, xn, lo, wUp: pointer,
                           hc, nEmb, hcLowRank, seqLen: int, stream: HippoStream) =
  ## Fused BF16 HC up-projection + sigmoid gate + stream mean into mixedOut [seqLen, nEmb].
  var mp = mixedOut; var xp = xn; var lp = lo; var wp = wUp
  var c = hc.cint; var ne = nEmb.cint; var lr = hcLowRank.cint
  var invHc = cfloat(1.0 / float(hc))
  when HippoWarpSize >= 32:
    if seqLen >= 2 and (hcLowRank and 3) == 0:
      let gridP = newDim3(((nEmb + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32,
                          ((seqLen + HcPrefillTileT - 1) div HcPrefillTileT).uint32)
      var sl = seqLen.cint
      hippoLaunchKernel(hcUpGatedMeanBf16PrefillKernel, gridDim = gridP,
                        blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                        args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
      return
  let grid = newDim3(((nEmb + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32, seqLen.uint32)
  let blk = when HippoWarpSize >= 32: newDim3(GpuBlockSize.uint32) else: newDim3(GpuWarpsPerBlock.uint32)
  hippoLaunchKernel(hcUpGatedMeanBf16Kernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(mp, xp, lp, wp, c, ne, lr, invHc))

# ---------------------------------------------------------------------------
# Fused Quantized Hyper-Connections kernels (Q4_K, Q6_K, Q8_0)
# Eliminates separate wInject launch, scale+SiLU launch, gate buffer, and gatedMean launch.
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  template hcDownRowDotQ4K(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                           rowIdx, hcDim, tokBase, nTok, warpId, lane: cint,
                           a0, a1, a2, a3: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 144'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 144'i64
        let xb = curBlk * 256'i32 + xOff2
        when declared(hippoLoadU64):
          let hdr0 = hippoLoadU64(addr wPtr[bs]); let hdr1 = hippoLoadU64(addr wPtr[bs + 8'i64])
          let q64 = hippoLoadU64(addr wPtr[bs + 16'i64 + int64(qOff2)])
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
          let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
        else:
          let ddm = hippoLoadU32(addr wPtr[bs])
          let sw0 = hippoLoadU32(addr wPtr[bs + 4'i64])
          let sw1 = hippoLoadU32(addr wPtr[bs + 8'i64])
          let sw2 = hippoLoadU32(addr wPtr[bs + 12'i64])
          let qa = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(qOff2)])
          let qb = hippoLoadU32(addr wPtr[bs + 20'i64 + int64(qOff2)])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        forHcTile4(nTok, a0, a1, a2, a3):
          let tb = (tokBase + t) * hcDim + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb], x0, x1, x2, x3)
            hippoLoadF32x4(addr xPtr[tb + 4'i32], x4, x5, x6, x7)
          else:
            x0 = xPtr[tb]; x1 = xPtr[tb + 1'i32]; x2 = xPtr[tb + 2'i32]; x3 = xPtr[tb + 3'i32]
            x4 = xPtr[tb + 4'i32]; x5 = xPtr[tb + 5'i32]; x6 = xPtr[tb + 6'i32]; x7 = xPtr[tb + 7'i32]
          let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
          let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                    hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                    hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                    hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                    hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                    hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                    hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb + 32'i32], x0, x1, x2, x3)
            hippoLoadF32x4(addr xPtr[tb + 36'i32], x4, x5, x6, x7)
          else:
            x0 = xPtr[tb + 32'i32]; x1 = xPtr[tb + 33'i32]; x2 = xPtr[tb + 34'i32]; x3 = xPtr[tb + 35'i32]
            x4 = xPtr[tb + 36'i32]; x5 = xPtr[tb + 37'i32]; x6 = xPtr[tb + 38'i32]; x7 = xPtr[tb + 39'i32]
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

  template hcDownRowDotQ6K(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                           rowIdx, hcDim, tokBase, nTok, warpId, lane: cint,
                           a0, a1, a2, a3: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 210'i64
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        let ql0w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + lOff)])
        let ql1w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
        let qhw = hippoLoadU32(addr wPtr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
        let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
        let dScale = hippoHalfToFloat(uint16(wPtr[bs + 208'i64]) or (uint16(wPtr[bs + 209'i64]) shl 8))
        let s0 = dScale * cfloat(cast[int8](wPtr[scBase]))
        let s1 = dScale * cfloat(cast[int8](wPtr[scBase + 2'i64]))
        let s2 = dScale * cfloat(cast[int8](wPtr[scBase + 4'i64]))
        let s3 = dScale * cfloat(cast[int8](wPtr[scBase + 6'i64]))
        var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
        template decQ6H(shExpr: uint32, o0, o1, o2, o3: var cfloat) =
          let q0 = (ql0w shr shExpr) and 0xFF'u32
          let q1 = (ql1w shr shExpr) and 0xFF'u32
          let ah = (qhw shr shExpr) and 0xFF'u32
          o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
          o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
        decQ6H(0'u32, w0, w4, w8, w12)
        decQ6H(8'u32, w1, w5, w9, w13)
        decQ6H(16'u32, w2, w6, w10, w14)
        decQ6H(24'u32, w3, w7, w11, w15)
        forHcTile4(nTok, a0, a1, a2, a3):
          let tb = (tokBase + t) * hcDim + xb
          var x0, x1, x2, x3: cfloat
          var tmp = accVar
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb], x0, x1, x2, x3)
          else:
            x0 = xPtr[tb]; x1 = xPtr[tb + 1'i32]; x2 = xPtr[tb + 2'i32]; x3 = xPtr[tb + 3'i32]
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb + 32'i32], x0, x1, x2, x3)
          else:
            x0 = xPtr[tb + 32'i32]; x1 = xPtr[tb + 33'i32]; x2 = xPtr[tb + 34'i32]; x3 = xPtr[tb + 35'i32]
          tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb + 64'i32], x0, x1, x2, x3)
          else:
            x0 = xPtr[tb + 64'i32]; x1 = xPtr[tb + 65'i32]; x2 = xPtr[tb + 66'i32]; x3 = xPtr[tb + 67'i32]
          tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb + 96'i32], x0, x1, x2, x3)
          else:
            x0 = xPtr[tb + 96'i32]; x1 = xPtr[tb + 97'i32]; x2 = xPtr[tb + 98'i32]; x3 = xPtr[tb + 99'i32]
          accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  template hcDownRowDotQ8_0(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                            rowIdx, hcDim, tokBase, nTok, warpId, lane: cint,
                            a0, a1, a2, a3: var cfloat) =
    let nBlocks = hcDim div 32'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 34'i64
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    var blkIdx = warpId * 8'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 34'i64
        let dScale = hippoHalfToFloat(uint16(wPtr[bs]) or (uint16(wPtr[bs + 1'i64]) shl 8))
        let qa = hippoLoadU32(addr wPtr[bs + 2'i64 + int64(subOff)])
        let qb = hippoLoadU32(addr wPtr[bs + 6'i64 + int64(subOff)])
        let w0 = dScale * cfloat(cast[int8](qa and 0xFF'u32))
        let w1 = dScale * cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32))
        let w2 = dScale * cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32))
        let w3 = dScale * cfloat(cast[int8](qa shr 24'u32))
        let w4 = dScale * cfloat(cast[int8](qb and 0xFF'u32))
        let w5 = dScale * cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32))
        let w6 = dScale * cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32))
        let w7 = dScale * cfloat(cast[int8](qb shr 24'u32))
        let xb = curBlk * 32'i32 + subOff
        forHcTile4(nTok, a0, a1, a2, a3):
          let tb = (tokBase + t) * hcDim + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb], x0, x1, x2, x3)
            hippoLoadF32x4(addr xPtr[tb + 4'i32], x4, x5, x6, x7)
          else:
            x0 = xPtr[tb]; x1 = xPtr[tb + 1'i32]; x2 = xPtr[tb + 2'i32]; x3 = xPtr[tb + 3'i32]
            x4 = xPtr[tb + 4'i32]; x5 = xPtr[tb + 5'i32]; x6 = xPtr[tb + 6'i32]; x7 = xPtr[tb + 7'i32]
          accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                   hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 8'i32

  template defineHcDownInjectQuantKernel(procName: untyped, dotDown, dotInj: untyped) =
    proc procName(loOut, injectOut, xn: ptr cfloat, wDownData, wInjData: ptr uint8,
                  hcDim, hcLowRank, hc, seqLen: cint,
                  invHc: cfloat, separateInj: cint) {.hippoGlobal.} =
      ## Fused 8-warp/row quantized HC down+inject matmul + 1/hc scale + SiLU/split (TileT=4).
      var sWarp {.hippoShared.}: array[GpuWarpsPerBlock * HcPrefillTileT, cfloat]
      let row = cint(blockIdx.x)
      let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
      let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
      let tid = int(threadIdx.x)
      let warpId = cint(tid shr 5)
      let lane = cint(tid and 31)
      let x = cast[ptr UncheckedArray[cfloat]](xn)

      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      if row < hcLowRank:
        let wD = cast[ptr UncheckedArray[uint8]](wDownData)
        dotDown(wD, x, row, hcDim, tokBase, nTok, warpId, lane, a0, a1, a2, a3)
      elif separateInj != 0'i32:
        let wI = cast[ptr UncheckedArray[uint8]](wInjData)
        dotInj(wI, x, row - hcLowRank, hcDim, tokBase, nTok, warpId, lane, a0, a1, a2, a3)
      else:
        let wD = cast[ptr UncheckedArray[uint8]](wDownData)
        dotDown(wD, x, row, hcDim, tokBase, nTok, warpId, lane, a0, a1, a2, a3)

      forHcTile4(nTok, a0, a1, a2, a3):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          sWarp[int(t) * GpuWarpsPerBlock + int(warpId)] = s
      hippoSyncthreads()

      if tid < int(nTok):
        var total = 0.0'f32
        let baseW = tid * GpuWarpsPerBlock
        for wIdx in 0 ..< GpuWarpsPerBlock:
          total = total + sWarp[baseW + wIdx]
        let val = total * invHc
        let tok = tokBase + cint(tid)
        if row < hcLowRank:
          cast[ptr UncheckedArray[cfloat]](loOut)[tok * hcLowRank + row] =
            val / (1.0'f32 + hippoExpf(-val))
        else:
          cast[ptr UncheckedArray[cfloat]](injectOut)[tok * hc + (row - hcLowRank)] = val

  template hcDownRowDotQ5K(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                           rowIdx, hcDim, tokBase, nTok, warpId, lane: cint,
                           a0, a1, a2, a3: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 176'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 176'i64
        let xb = curBlk * 256'i32 + xOff2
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
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        forHcTile4(nTok, a0, a1, a2, a3):
          let tb = (tokBase + t) * hcDim + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb], x0, x1, x2, x3)
            hippoLoadF32x4(addr xPtr[tb + 4'i32], x4, x5, x6, x7)
          else:
            x0 = xPtr[tb]; x1 = xPtr[tb + 1'i32]; x2 = xPtr[tb + 2'i32]; x3 = xPtr[tb + 3'i32]
            x4 = xPtr[tb + 4'i32]; x5 = xPtr[tb + 5'i32]; x6 = xPtr[tb + 6'i32]; x7 = xPtr[tb + 7'i32]
          let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
          let sLo = hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), x0,
                    hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                    hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                    hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                    hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), x4,
                    hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                    hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                              cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb + 32'i32], x0, x1, x2, x3)
            hippoLoadF32x4(addr xPtr[tb + 36'i32], x4, x5, x6, x7)
          else:
            x0 = xPtr[tb + 32'i32]; x1 = xPtr[tb + 33'i32]; x2 = xPtr[tb + 34'i32]; x3 = xPtr[tb + 35'i32]
            x4 = xPtr[tb + 36'i32]; x5 = xPtr[tb + 37'i32]; x6 = xPtr[tb + 38'i32]; x7 = xPtr[tb + 39'i32]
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
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  defineHcDownInjectQuantKernel(hcDownInjectQ4K_Q4K, hcDownRowDotQ4K, hcDownRowDotQ4K)
  defineHcDownInjectQuantKernel(hcDownInjectQ5K_Q5K, hcDownRowDotQ5K, hcDownRowDotQ5K)
  defineHcDownInjectQuantKernel(hcDownInjectQ6K_Q4K, hcDownRowDotQ6K, hcDownRowDotQ4K)
  defineHcDownInjectQuantKernel(hcDownInjectQ6K_Q6K, hcDownRowDotQ6K, hcDownRowDotQ6K)
  defineHcDownInjectQuantKernel(hcDownInjectQ8_0_Q8_0, hcDownRowDotQ8_0, hcDownRowDotQ8_0)

  template hcDownRowDotQ4KDecode(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                 rowIdx, hcDim, warpId, lane: cint, a0: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 144'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 144'i64
        let xb = curBlk * 256'i32 + xOff2
        when declared(hippoLoadU64):
          let hdr0 = hippoLoadU64(addr wPtr[bs]); let hdr1 = hippoLoadU64(addr wPtr[bs + 8'i64])
          let q64 = hippoLoadU64(addr wPtr[bs + 16'i64 + int64(qOff2)])
          let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
          let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
          let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
        else:
          let ddm = hippoLoadU32(addr wPtr[bs])
          let sw0 = hippoLoadU32(addr wPtr[bs + 4'i64])
          let sw1 = hippoLoadU32(addr wPtr[bs + 8'i64])
          let sw2 = hippoLoadU32(addr wPtr[bs + 12'i64])
          let qa = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(qOff2)])
          let qb = hippoLoadU32(addr wPtr[bs + 20'i64 + int64(qOff2)])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
        var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 4'i32], x4, x5, x6, x7)
        else:
          x0 = xPtr[xb]; x1 = xPtr[xb + 1'i32]; x2 = xPtr[xb + 2'i32]; x3 = xPtr[xb + 3'i32]
          x4 = xPtr[xb + 4'i32]; x5 = xPtr[xb + 5'i32]; x6 = xPtr[xb + 6'i32]; x7 = xPtr[xb + 7'i32]
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                  hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                  hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                  hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                  hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                  hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                  hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb + 32'i32], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 36'i32], x4, x5, x6, x7)
        else:
          x0 = xPtr[xb + 32'i32]; x1 = xPtr[xb + 33'i32]; x2 = xPtr[xb + 34'i32]; x3 = xPtr[xb + 35'i32]
          x4 = xPtr[xb + 36'i32]; x5 = xPtr[xb + 37'i32]; x6 = xPtr[xb + 38'i32]; x7 = xPtr[xb + 39'i32]
        let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x0,
                  hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x1,
                  hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x2,
                  hippoFmaf(cfloat(qa shr 28'u32), x3,
                  hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x4,
                  hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x5,
                  hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x6, cfloat(qb shr 28'u32) * x7)))))))
        a0 = hippoFmaf(dAll * cfloat(sc0), sLo,
             hippoFmaf(-(dMin * cfloat(mn0)), xLo,
             hippoFmaf(dAll * cfloat(sc1), sHi,
             hippoFmaf(-(dMin * cfloat(mn1)), xHi, a0))))
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  template hcDownRowDotQ6KDecode(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                 rowIdx, hcDim, warpId, lane: cint, a0: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 210'i64
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        let ql0w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + lOff)])
        let ql1w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
        let qhw = hippoLoadU32(addr wPtr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
        let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
        let dScale = hippoHalfToFloat(uint16(wPtr[bs + 208'i64]) or (uint16(wPtr[bs + 209'i64]) shl 8))
        let sc0 = cfloat(cast[int8](wPtr[scBase]))
        let sc1 = cfloat(cast[int8](wPtr[scBase + 2'i64]))
        let sc2 = cfloat(cast[int8](wPtr[scBase + 4'i64]))
        let sc3 = cfloat(cast[int8](wPtr[scBase + 6'i64]))
        var x0, x1, x2, x3: cfloat
        var blkDot = 0.0'f32
        template q6Quad(xOff: cint, scVal: cfloat, qlw: uint32, loNib: static bool, qhSh: static uint32) =
          block:
            when declared(hippoLoadF32x4):
              hippoLoadF32x4(addr xPtr[xb + xOff], x0, x1, x2, x3)
            else:
              x0 = xPtr[xb + xOff]; x1 = xPtr[xb + xOff + 1'i32]
              x2 = xPtr[xb + xOff + 2'i32]; x3 = xPtr[xb + xOff + 3'i32]
            var s = 0.0'f32
            template stepB(shB: uint32, xv: cfloat) =
              let lb = (qlw shr shB) and 0xFF'u32
              let hb = (qhw shr shB) and 0xFF'u32
              let qv = cint((when loNib: lb and 0x0F'u32 else: lb shr 4'u32) or (((hb shr qhSh) and 3'u32) shl 4'u32)) - 32'i32
              s = hippoFmaf(cfloat(qv), xv, s)
            stepB(0'u32, x0); stepB(8'u32, x1); stepB(16'u32, x2); stepB(24'u32, x3)
            blkDot = hippoFmaf(scVal, s, blkDot)
        q6Quad(0'i32, sc0, ql0w, true, 0'u32)
        q6Quad(32'i32, sc1, ql1w, true, 2'u32)
        q6Quad(64'i32, sc2, ql0w, false, 4'u32)
        q6Quad(96'i32, sc3, ql1w, false, 6'u32)
        a0 = hippoFmaf(dScale, blkDot, a0)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  template hcDownRowDotQ8_0Decode(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                  rowIdx, hcDim, warpId, lane: cint, a0: var cfloat) =
    let nBlocks = hcDim div 32'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 34'i64
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    var blkIdx = warpId * 8'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 34'i64
        let dScale = hippoHalfToFloat(uint16(wPtr[bs]) or (uint16(wPtr[bs + 1'i64]) shl 8))
        let qa = hippoLoadU32(addr wPtr[bs + 2'i64 + int64(subOff)])
        let qb = hippoLoadU32(addr wPtr[bs + 6'i64 + int64(subOff)])
        let xb = curBlk * 32'i32 + subOff
        var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 4'i32], x4, x5, x6, x7)
        else:
          x0 = xPtr[xb]; x1 = xPtr[xb + 1'i32]; x2 = xPtr[xb + 2'i32]; x3 = xPtr[xb + 3'i32]
          x4 = xPtr[xb + 4'i32]; x5 = xPtr[xb + 5'i32]; x6 = xPtr[xb + 6'i32]; x7 = xPtr[xb + 7'i32]
        let dot8 = hippoFmaf(cfloat(cast[int8](qa and 0xFF'u32)), x0,
                   hippoFmaf(cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32)), x1,
                   hippoFmaf(cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32)), x2,
                   hippoFmaf(cfloat(cast[int8](qa shr 24'u32)), x3,
                   hippoFmaf(cfloat(cast[int8](qb and 0xFF'u32)), x4,
                   hippoFmaf(cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32)), x5,
                   hippoFmaf(cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32)), x6,
                             cfloat(cast[int8](qb shr 24'u32)) * x7)))))))
        a0 = hippoFmaf(dScale, dot8, a0)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 8'i32

  template defineHcDownInjectDecodeKernel(procName: untyped, dotDown, dotInj: untyped) =
    proc procName(loOut, injectOut, xn: ptr cfloat, wDownData, wInjData: ptr uint8,
                  hcDim, hcLowRank, hc: cint,
                  invHc: cfloat, separateInj: cint) {.hippoGlobal.} =
      ## Single-token 8-warp/row quantized HC down+inject matmul + 1/hc scale + SiLU/split.
      var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
      let row = cint(blockIdx.x)
      let tid = int(threadIdx.x)
      let warpId = cint(tid shr 5)
      let lane = cint(tid and 31)
      let x = cast[ptr UncheckedArray[cfloat]](xn)
      var a0 = 0.0'f32
      if row < hcLowRank:
        let wD = cast[ptr UncheckedArray[uint8]](wDownData)
        dotDown(wD, x, row, hcDim, warpId, lane, a0)
      elif separateInj != 0'i32:
        let wI = cast[ptr UncheckedArray[uint8]](wInjData)
        dotInj(wI, x, row - hcLowRank, hcDim, warpId, lane, a0)
      else:
        let wD = cast[ptr UncheckedArray[uint8]](wDownData)
        dotDown(wD, x, row, hcDim, warpId, lane, a0)
      let s = warpReduceSum(a0)
      if lane == 0'i32:
        sWarp[int(warpId)] = s
      hippoSyncthreads()
      if tid == 0:
        var total = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] +
                    sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
        let val = total * invHc
        if row < hcLowRank:
          cast[ptr UncheckedArray[cfloat]](loOut)[row] = val / (1.0'f32 + hippoExpf(-val))
        else:
          cast[ptr UncheckedArray[cfloat]](injectOut)[row - hcLowRank] = val

  template hcDownRowDotQ5KDecode(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                 rowIdx, hcDim, warpId, lane: cint, a0: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 176'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 176'i64
        let xb = curBlk * 256'i32 + xOff2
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
        var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 4'i32], x4, x5, x6, x7)
        else:
          x0 = xPtr[xb]; x1 = xPtr[xb + 1'i32]; x2 = xPtr[xb + 2'i32]; x3 = xPtr[xb + 3'i32]
          x4 = xPtr[xb + 4'i32]; x5 = xPtr[xb + 5'i32]; x6 = xPtr[xb + 6'i32]; x7 = xPtr[xb + 7'i32]
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let sLo = hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), x0,
                  hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                  hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                  hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                  hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), x4,
                  hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                  hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                            cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb + 32'i32], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 36'i32], x4, x5, x6, x7)
        else:
          x0 = xPtr[xb + 32'i32]; x1 = xPtr[xb + 33'i32]; x2 = xPtr[xb + 34'i32]; x3 = xPtr[xb + 35'i32]
          x4 = xPtr[xb + 36'i32]; x5 = xPtr[xb + 37'i32]; x6 = xPtr[xb + 38'i32]; x7 = xPtr[xb + 39'i32]
        let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let sHi = hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), x0,
                  hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x1,
                  hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x2,
                  hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), x3,
                  hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), x4,
                  hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x5,
                  hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x6,
                            cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * x7)))))))
        a0 = hippoFmaf(dAll * cfloat(sc0), sLo,
             hippoFmaf(-(dMin * cfloat(mn0)), xLo,
             hippoFmaf(dAll * cfloat(sc1), sHi,
             hippoFmaf(-(dMin * cfloat(mn1)), xHi, a0))))
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  defineHcDownInjectDecodeKernel(hcDownInjectQ4K_Q4KDecode, hcDownRowDotQ4KDecode, hcDownRowDotQ4KDecode)
  defineHcDownInjectDecodeKernel(hcDownInjectQ5K_Q5KDecode, hcDownRowDotQ5KDecode, hcDownRowDotQ5KDecode)
  defineHcDownInjectDecodeKernel(hcDownInjectQ6K_Q4KDecode, hcDownRowDotQ6KDecode, hcDownRowDotQ4KDecode)
  defineHcDownInjectDecodeKernel(hcDownInjectQ6K_Q6KDecode, hcDownRowDotQ6KDecode, hcDownRowDotQ6KDecode)
  defineHcDownInjectDecodeKernel(hcDownInjectQ8_0_Q8_0Decode, hcDownRowDotQ8_0Decode, hcDownRowDotQ8_0Decode)

  # Opt #61: 2-Row-Per-Block HC Down+Inject Decode (B=1, all 5 combos, 1.20x-1.27x) and Tile4 (Q6K/Q8_0, 1.07x-1.14x).
  # Dispatched when (hcLowRank and 1) == 0 so a row pair never straddles hcLowRank.
  template hcDown2RowDotQ4KDecode(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                  r0, hcDim, warpId, lane: cint, hasR1: bool, a0, b0: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase0 = int64(r0) * int64(nBlocks) * 144'i64
    let rowBase1 = if hasR1: int64(r0 + 1'i32) * int64(nBlocks) * 144'i64 else: rowBase0
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let xb = curBlk * 256'i32 + xOff2
        var x0, x1, x2, x3, x4, x5, x6, x7, y0, y1, y2, y3, y4, y5, y6, y7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 4'i32], x4, x5, x6, x7)
          hippoLoadF32x4(addr xPtr[xb + 32'i32], y0, y1, y2, y3)
          hippoLoadF32x4(addr xPtr[xb + 36'i32], y4, y5, y6, y7)
        else:
          x0 = xPtr[xb]; x1 = xPtr[xb + 1'i32]; x2 = xPtr[xb + 2'i32]; x3 = xPtr[xb + 3'i32]
          x4 = xPtr[xb + 4'i32]; x5 = xPtr[xb + 5'i32]; x6 = xPtr[xb + 6'i32]; x7 = xPtr[xb + 7'i32]
          y0 = xPtr[xb + 32'i32]; y1 = xPtr[xb + 33'i32]; y2 = xPtr[xb + 34'i32]; y3 = xPtr[xb + 35'i32]
          y4 = xPtr[xb + 36'i32]; y5 = xPtr[xb + 37'i32]; y6 = xPtr[xb + 38'i32]; y7 = xPtr[xb + 39'i32]
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let xHi = ((y0 + y1) + (y2 + y3)) + ((y4 + y5) + (y6 + y7))
        template stepR(bs: int64, acc: var cfloat) =
          when declared(hippoLoadU64):
            let hdr0 = hippoLoadU64(addr wPtr[bs]); let hdr1 = hippoLoadU64(addr wPtr[bs + 8'i64])
            let q64 = hippoLoadU64(addr wPtr[bs + 16'i64 + int64(qOff2)])
            let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
            let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
            let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
          else:
            let ddm = hippoLoadU32(addr wPtr[bs]); let sw0 = hippoLoadU32(addr wPtr[bs + 4'i64])
            let sw1 = hippoLoadU32(addr wPtr[bs + 8'i64]); let sw2 = hippoLoadU32(addr wPtr[bs + 12'i64])
            let qa = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(qOff2)])
            let qb = hippoLoadU32(addr wPtr[bs + 20'i64 + int64(qOff2)])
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
          let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), y0,
                    hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), y1,
                    hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), y2,
                    hippoFmaf(cfloat(qa shr 28'u32), y3,
                    hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), y4,
                    hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), y5,
                    hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), y6, cfloat(qb shr 28'u32) * y7)))))))
          acc = hippoFmaf(dAll * cfloat(sc0), sLo,
                hippoFmaf(-(dMin * cfloat(mn0)), xLo,
                hippoFmaf(dAll * cfloat(sc1), sHi,
                hippoFmaf(-(dMin * cfloat(mn1)), xHi, acc))))
        stepR(rowBase0 + int64(curBlk) * 144'i64, a0)
        if hasR1:
          stepR(rowBase1 + int64(curBlk) * 144'i64, b0)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  template hcDown2RowDotQ5KDecode(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                  r0, hcDim, warpId, lane: cint, hasR1: bool, a0, b0: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase0 = int64(r0) * int64(nBlocks) * 176'i64
    let rowBase1 = if hasR1: int64(r0 + 1'i32) * int64(nBlocks) * 176'i64 else: rowBase0
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let xb = curBlk * 256'i32 + xOff2
        var x0, x1, x2, x3, x4, x5, x6, x7, y0, y1, y2, y3, y4, y5, y6, y7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 4'i32], x4, x5, x6, x7)
          hippoLoadF32x4(addr xPtr[xb + 32'i32], y0, y1, y2, y3)
          hippoLoadF32x4(addr xPtr[xb + 36'i32], y4, y5, y6, y7)
        else:
          x0 = xPtr[xb]; x1 = xPtr[xb + 1'i32]; x2 = xPtr[xb + 2'i32]; x3 = xPtr[xb + 3'i32]
          x4 = xPtr[xb + 4'i32]; x5 = xPtr[xb + 5'i32]; x6 = xPtr[xb + 6'i32]; x7 = xPtr[xb + 7'i32]
          y0 = xPtr[xb + 32'i32]; y1 = xPtr[xb + 33'i32]; y2 = xPtr[xb + 34'i32]; y3 = xPtr[xb + 35'i32]
          y4 = xPtr[xb + 36'i32]; y5 = xPtr[xb + 37'i32]; y6 = xPtr[xb + 38'i32]; y7 = xPtr[xb + 39'i32]
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let xHi = ((y0 + y1) + (y2 + y3)) + ((y4 + y5) + (y6 + y7))
        template stepR(bs: int64, acc: var cfloat) =
          when declared(hippoLoadU64):
            let hdr0 = hippoLoadU64(addr wPtr[bs]); let hdr1 = hippoLoadU64(addr wPtr[bs + 8'i64])
            let qh64 = hippoLoadU64(addr wPtr[bs + 16'i64 + int64(hOff2)])
            let q64 = hippoLoadU64(addr wPtr[bs + 48'i64 + int64(qOff2)])
            let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
            let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
            let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
            let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
          else:
            let ddm = hippoLoadU32(addr wPtr[bs]); let sw0 = hippoLoadU32(addr wPtr[bs + 4'i64])
            let sw1 = hippoLoadU32(addr wPtr[bs + 8'i64]); let sw2 = hippoLoadU32(addr wPtr[bs + 12'i64])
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
          let sHi = hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), y0,
                    hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), y1,
                    hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), y2,
                    hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), y3,
                    hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), y4,
                    hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), y5,
                    hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), y6,
                              cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * y7)))))))
          acc = hippoFmaf(dAll * cfloat(sc0), sLo,
                hippoFmaf(-(dMin * cfloat(mn0)), xLo,
                hippoFmaf(dAll * cfloat(sc1), sHi,
                hippoFmaf(-(dMin * cfloat(mn1)), xHi, acc))))
        stepR(rowBase0 + int64(curBlk) * 176'i64, a0)
        if hasR1:
          stepR(rowBase1 + int64(curBlk) * 176'i64, b0)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  template hcDown2RowDotQ6KDecode(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                  r0, hcDim, warpId, lane: cint, hasR1: bool, a0, b0: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase0 = int64(r0) * int64(nBlocks) * 210'i64
    let rowBase1 = if hasR1: int64(r0 + 1'i32) * int64(nBlocks) * 210'i64 else: rowBase0
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 32'i32], x4, x5, x6, x7)
          hippoLoadF32x4(addr xPtr[xb + 64'i32], x8, x9, x10, x11)
          hippoLoadF32x4(addr xPtr[xb + 96'i32], x12, x13, x14, x15)
        else:
          x0 = xPtr[xb]; x1 = xPtr[xb + 1'i32]; x2 = xPtr[xb + 2'i32]; x3 = xPtr[xb + 3'i32]
          x4 = xPtr[xb + 32'i32]; x5 = xPtr[xb + 33'i32]; x6 = xPtr[xb + 34'i32]; x7 = xPtr[xb + 35'i32]
          x8 = xPtr[xb + 64'i32]; x9 = xPtr[xb + 65'i32]; x10 = xPtr[xb + 66'i32]; x11 = xPtr[xb + 67'i32]
          x12 = xPtr[xb + 96'i32]; x13 = xPtr[xb + 97'i32]; x14 = xPtr[xb + 98'i32]; x15 = xPtr[xb + 99'i32]
        template stepR(bs: int64, acc: var cfloat) =
          block:
            let ql0w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + lOff)])
            let ql1w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
            let qhw = hippoLoadU32(addr wPtr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
            let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
            let dScale = hippoHalfToFloat(uint16(wPtr[bs + 208'i64]) or (uint16(wPtr[bs + 209'i64]) shl 8))
            let sc0 = cfloat(cast[int8](wPtr[scBase]))
            let sc1 = cfloat(cast[int8](wPtr[scBase + 2'i64]))
            let sc2 = cfloat(cast[int8](wPtr[scBase + 4'i64]))
            let sc3 = cfloat(cast[int8](wPtr[scBase + 6'i64]))
            var sum0 = 0.0'f32; var sum1 = 0.0'f32; var sum2 = 0.0'f32; var sum3 = 0.0'f32
            template qa(sh: uint32, xa, xb2, xc, xd: cfloat) =
              let lb0 = (ql0w shr sh) and 0xFF'u32
              let lb1 = (ql1w shr sh) and 0xFF'u32
              let ah = (qhw shr sh) and 0xFF'u32
              sum0 = hippoFmaf(cfloat(cint((lb0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32), xa, sum0)
              sum1 = hippoFmaf(cfloat(cint((lb1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32), xb2, sum1)
              sum2 = hippoFmaf(cfloat(cint((lb0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32), xc, sum2)
              sum3 = hippoFmaf(cfloat(cint((lb1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32), xd, sum3)
            qa(0'u32, x0, x4, x8, x12); qa(8'u32, x1, x5, x9, x13)
            qa(16'u32, x2, x6, x10, x14); qa(24'u32, x3, x7, x11, x15)
            acc = hippoFmaf(dScale, hippoFmaf(sc0, sum0, hippoFmaf(sc1, sum1, hippoFmaf(sc2, sum2, sc3 * sum3))), acc)
        stepR(rowBase0 + int64(curBlk) * 210'i64, a0)
        if hasR1:
          stepR(rowBase1 + int64(curBlk) * 210'i64, b0)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  template hcDown2RowDotQ8_0Decode(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                   r0, hcDim, warpId, lane: cint, hasR1: bool, a0, b0: var cfloat) =
    let nBlocks = hcDim div 32'i32
    let rowBase0 = int64(r0) * int64(nBlocks) * 34'i64
    let rowBase1 = if hasR1: int64(r0 + 1'i32) * int64(nBlocks) * 34'i64 else: rowBase0
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    var blkIdx = warpId * 8'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let xb = curBlk * 32'i32 + subOff
        var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xPtr[xb], x0, x1, x2, x3)
          hippoLoadF32x4(addr xPtr[xb + 4'i32], x4, x5, x6, x7)
        else:
          x0 = xPtr[xb]; x1 = xPtr[xb + 1'i32]; x2 = xPtr[xb + 2'i32]; x3 = xPtr[xb + 3'i32]
          x4 = xPtr[xb + 4'i32]; x5 = xPtr[xb + 5'i32]; x6 = xPtr[xb + 6'i32]; x7 = xPtr[xb + 7'i32]
        template stepR(bs: int64, acc: var cfloat) =
          let dScale = hippoHalfToFloat(uint16(wPtr[bs]) or (uint16(wPtr[bs + 1'i64]) shl 8))
          when declared(hippoLoadU64):
            let q64 = hippoLoadU64(addr wPtr[bs + 2'i64 + int64(subOff)])
            let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
          else:
            let qa = hippoLoadU32(addr wPtr[bs + 2'i64 + int64(subOff)])
            let qb = hippoLoadU32(addr wPtr[bs + 6'i64 + int64(subOff)])
          let dot8 = hippoFmaf(cfloat(cast[int8](qa and 0xFF'u32)), x0,
                     hippoFmaf(cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32)), x1,
                     hippoFmaf(cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32)), x2,
                     hippoFmaf(cfloat(cast[int8](qa shr 24'u32)), x3,
                     hippoFmaf(cfloat(cast[int8](qb and 0xFF'u32)), x4,
                     hippoFmaf(cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32)), x5,
                     hippoFmaf(cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32)), x6,
                               cfloat(cast[int8](qb shr 24'u32)) * x7)))))))
          acc = hippoFmaf(dScale, dot8, acc)
        stepR(rowBase0 + int64(curBlk) * 34'i64, a0)
        if hasR1:
          stepR(rowBase1 + int64(curBlk) * 34'i64, b0)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 8'i32

  template defineHcDownInjectDecode2RowKernel(procName: untyped, dotDown2R, dotInj2R: untyped) =
    proc procName(loOut, injectOut, xn: ptr cfloat, wDownData, wInjData: ptr uint8,
                  hcDim, hcLowRank, totalRows: cint,
                  invHc: cfloat, separateInj: cint) {.hippoGlobal.} =
      ## Single-token 2-row-per-block 8-warp quantized HC down+inject matmul + 1/hc scale + SiLU/split.
      var sWarp0 {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
      var sWarp1 {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
      let row0 = cint(blockIdx.x) * 2'i32
      let row1 = row0 + 1'i32
      let hasR1 = row1 < totalRows
      let tid = int(threadIdx.x)
      let warpId = cint(tid shr 5)
      let lane = cint(tid and 31)
      let x = cast[ptr UncheckedArray[cfloat]](xn)
      var a0 = 0.0'f32; var b0 = 0.0'f32
      if row0 < hcLowRank:
        let wD = cast[ptr UncheckedArray[uint8]](wDownData)
        dotDown2R(wD, x, row0, hcDim, warpId, lane, hasR1, a0, b0)
      elif separateInj != 0'i32:
        let wI = cast[ptr UncheckedArray[uint8]](wInjData)
        dotInj2R(wI, x, row0 - hcLowRank, hcDim, warpId, lane, hasR1, a0, b0)
      else:
        let wD = cast[ptr UncheckedArray[uint8]](wDownData)
        dotDown2R(wD, x, row0, hcDim, warpId, lane, hasR1, a0, b0)
      let s0 = warpReduceSum(a0)
      let s1 = if hasR1: warpReduceSum(b0) else: 0.0'f32
      if lane == 0'i32:
        sWarp0[int(warpId)] = s0
        sWarp1[int(warpId)] = s1
      hippoSyncthreads()
      if tid == 0:
        let val0 = ((sWarp0[0] + sWarp0[1] + sWarp0[2] + sWarp0[3]) +
                    (sWarp0[4] + sWarp0[5] + sWarp0[6] + sWarp0[7])) * invHc
        if row0 < hcLowRank:
          cast[ptr UncheckedArray[cfloat]](loOut)[row0] = val0 / (1.0'f32 + hippoExpf(-val0))
        else:
          cast[ptr UncheckedArray[cfloat]](injectOut)[row0 - hcLowRank] = val0
        if hasR1:
          let val1 = ((sWarp1[0] + sWarp1[1] + sWarp1[2] + sWarp1[3]) +
                      (sWarp1[4] + sWarp1[5] + sWarp1[6] + sWarp1[7])) * invHc
          if row1 < hcLowRank:
            cast[ptr UncheckedArray[cfloat]](loOut)[row1] = val1 / (1.0'f32 + hippoExpf(-val1))
          else:
            cast[ptr UncheckedArray[cfloat]](injectOut)[row1 - hcLowRank] = val1

  defineHcDownInjectDecode2RowKernel(hcDownInjectQ4K_Q4KDecode2Row, hcDown2RowDotQ4KDecode, hcDown2RowDotQ4KDecode)
  defineHcDownInjectDecode2RowKernel(hcDownInjectQ5K_Q5KDecode2Row, hcDown2RowDotQ5KDecode, hcDown2RowDotQ5KDecode)
  defineHcDownInjectDecode2RowKernel(hcDownInjectQ6K_Q4KDecode2Row, hcDown2RowDotQ6KDecode, hcDown2RowDotQ4KDecode)
  defineHcDownInjectDecode2RowKernel(hcDownInjectQ6K_Q6KDecode2Row, hcDown2RowDotQ6KDecode, hcDown2RowDotQ6KDecode)
  defineHcDownInjectDecode2RowKernel(hcDownInjectQ8_0_Q8_0Decode2Row, hcDown2RowDotQ8_0Decode, hcDown2RowDotQ8_0Decode)

  # Opt #67: 1-row 128T (4 warps/row, 260 blocks) overlapped-2x Q4_K HC down+inject decode kernel.
  proc hcDownInjectQ4K_Q4KDecode1Row128Ovl2(loOut, injectOut, xn: ptr cfloat, wDownData, wInjData: ptr uint8,
                                            hcDim, hcLowRank, hc: cint,
                                            invHc: cfloat, separateInj: cint) {.hippoGlobal.} =
    ## Single-token 1-row 128T (4-warp) overlapped-2x Q4_K HC down+inject + 1/hc scale + SiLU/split.
    var sWarp {.hippoShared.}: array[4, cfloat]
    let row = cint(blockIdx.x)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let isInj = row >= hcLowRank
    let useSep = isInj and (separateInj != 0'i32)
    let w = cast[ptr UncheckedArray[uint8]](if useSep: wInjData else: wDownData)
    let wRow = if useSep: row - hcLowRank else: row
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let nBlocks = hcDim div 256'i32
    let rowBase = int64(wRow) * int64(nBlocks) * 144'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let g = lane and 3'i32
    let qOff = int64(16'i32 + sub2 * 32'i32 + g * 8'i32)
    let xOff = sub2 * 64'i32 + g * 8'i32
    var acc = 0.0'f32

    template evalQ4Blk(curBlk: cint, ddm, sw0, sw1, sw2, qa, qb: uint32) =
      block:
        let xb = curBlk * 256'i32 + xOff
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr x[xb], x0, x1, x2, x3)
          hippoLoadF32x4(addr x[xb + 4'i32], x4, x5, x6, x7)
          hippoLoadF32x4(addr x[xb + 32'i32], x8, x9, x10, x11)
          hippoLoadF32x4(addr x[xb + 36'i32], x12, x13, x14, x15)
        else:
          x0 = x[xb]; x1 = x[xb + 1'i32]; x2 = x[xb + 2'i32]; x3 = x[xb + 3'i32]
          x4 = x[xb + 4'i32]; x5 = x[xb + 5'i32]; x6 = x[xb + 6'i32]; x7 = x[xb + 7'i32]
          x8 = x[xb + 32'i32]; x9 = x[xb + 33'i32]; x10 = x[xb + 34'i32]; x11 = x[xb + 35'i32]
          x12 = x[xb + 36'i32]; x13 = x[xb + 37'i32]; x14 = x[xb + 38'i32]; x15 = x[xb + 39'i32]
        let d = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dm = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let xHi = ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15))
        let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0, hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                  hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2, hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                  hippoFmaf(cfloat(qb and 0x0F'u32), x4, hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                  hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
        let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x8, hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x9,
                  hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x10, hippoFmaf(cfloat(qa shr 28'u32), x11,
                  hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x12, hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x13,
                  hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x14, cfloat(qb shr 28'u32) * x15)))))))
        acc = hippoFmaf(d * cfloat(sc0), sLo, hippoFmaf(-(dm * cfloat(mn0)), xLo,
              hippoFmaf(d * cfloat(sc1), sHi, hippoFmaf(-(dm * cfloat(mn1)), xHi, acc))))

    var blkIdx = warpId * 2'i32
    while blkIdx + 9'i32 < nBlocks:
      let bA = blkIdx + blkPar
      let bB = bA + 8'i32
      let bsA = rowBase + int64(bA) * 144'i64
      let bsB = rowBase + int64(bB) * 144'i64
      when declared(hippoLoadU64):
        let h0a = hippoLoadU64(addr w[bsA]); let h0b = hippoLoadU64(addr w[bsA + 8'i64])
        let q0 = hippoLoadU64(addr w[bsA + qOff])
        let h1a = hippoLoadU64(addr w[bsB]); let h1b = hippoLoadU64(addr w[bsB + 8'i64])
        let q1 = hippoLoadU64(addr w[bsB + qOff])
        evalQ4Blk(bA, uint32(h0a and 0xFFFFFFFF'u64), uint32(h0a shr 32'u64),
                  uint32(h0b and 0xFFFFFFFF'u64), uint32(h0b shr 32'u64),
                  uint32(q0 and 0xFFFFFFFF'u64), uint32(q0 shr 32'u64))
        evalQ4Blk(bB, uint32(h1a and 0xFFFFFFFF'u64), uint32(h1a shr 32'u64),
                  uint32(h1b and 0xFFFFFFFF'u64), uint32(h1b shr 32'u64),
                  uint32(q1 and 0xFFFFFFFF'u64), uint32(q1 shr 32'u64))
      else:
        evalQ4Blk(bA, hippoLoadU32(addr w[bsA]), hippoLoadU32(addr w[bsA + 4'i64]),
                  hippoLoadU32(addr w[bsA + 8'i64]), hippoLoadU32(addr w[bsA + 12'i64]),
                  hippoLoadU32(addr w[bsA + qOff]), hippoLoadU32(addr w[bsA + qOff + 4'i64]))
        evalQ4Blk(bB, hippoLoadU32(addr w[bsB]), hippoLoadU32(addr w[bsB + 4'i64]),
                  hippoLoadU32(addr w[bsB + 8'i64]), hippoLoadU32(addr w[bsB + 12'i64]),
                  hippoLoadU32(addr w[bsB + qOff]), hippoLoadU32(addr w[bsB + qOff + 4'i64]))
      blkIdx = blkIdx + 16'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let bs = rowBase + int64(curBlk) * 144'i64
        when declared(hippoLoadU64):
          let ha = hippoLoadU64(addr w[bs]); let hb = hippoLoadU64(addr w[bs + 8'i64])
          let q64 = hippoLoadU64(addr w[bs + qOff])
          evalQ4Blk(curBlk, uint32(ha and 0xFFFFFFFF'u64), uint32(ha shr 32'u64),
                    uint32(hb and 0xFFFFFFFF'u64), uint32(hb shr 32'u64),
                    uint32(q64 and 0xFFFFFFFF'u64), uint32(q64 shr 32'u64))
        else:
          evalQ4Blk(curBlk, hippoLoadU32(addr w[bs]), hippoLoadU32(addr w[bs + 4'i64]),
                    hippoLoadU32(addr w[bs + 8'i64]), hippoLoadU32(addr w[bs + 12'i64]),
                    hippoLoadU32(addr w[bs + qOff]), hippoLoadU32(addr w[bs + qOff + 4'i64]))
      blkIdx = blkIdx + 8'i32
    let ws = warpReduceSum(acc)
    if lane == 0'i32:
      sWarp[int(warpId)] = ws
    hippoSyncthreads()
    if tid == 0'i32:
      let val = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) * invHc
      if row < hcLowRank:
        cast[ptr UncheckedArray[cfloat]](loOut)[row] = val / (1.0'f32 + hippoExpf(-val))
      else:
        cast[ptr UncheckedArray[cfloat]](injectOut)[row - hcLowRank] = val

  template hcDown2RowDotQ6KTile4(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                 r0, hcDim, tokBase, nTok, warpId, lane: cint, hasR1: bool,
                                 a0, a1, a2, a3, b0, b1, b2, b3: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase0 = int64(r0) * int64(nBlocks) * 210'i64
    let rowBase1 = if hasR1: int64(r0 + 1'i32) * int64(nBlocks) * 210'i64 else: rowBase0
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    template deqQ6(bs: int64, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: var cfloat) =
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
        template dq(shExpr: uint32, o0, o1, o2, o3: var cfloat) =
          let q0 = (ql0w shr shExpr) and 0xFF'u32
          let q1 = (ql1w shr shExpr) and 0xFF'u32
          let ah = (qhw shr shExpr) and 0xFF'u32
          o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
          o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
        dq(0'u32, w0, w4, w8, w12); dq(8'u32, w1, w5, w9, w13)
        dq(16'u32, w2, w6, w10, w14); dq(24'u32, w3, w7, w11, w15)
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
        var u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15: cfloat
        deqQ6(rowBase0 + int64(curBlk) * 210'i64, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15)
        if hasR1:
          deqQ6(rowBase1 + int64(curBlk) * 210'i64, u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15)
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        template dotT(tOff: cint, accA, accB: var cfloat) =
          block:
            let tb = (tokBase + tOff) * hcDim + xb
            var x0, x1, x2, x3: cfloat
            template load4(off: cint) =
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xPtr[tb + off], x0, x1, x2, x3)
              else:
                x0 = xPtr[tb + off]; x1 = xPtr[tb + off + 1'i32]; x2 = xPtr[tb + off + 2'i32]; x3 = xPtr[tb + off + 3'i32]
            load4(0'i32)
            accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accA))))
            if hasR1: accB = hippoFmaf(u0, x0, hippoFmaf(u1, x1, hippoFmaf(u2, x2, hippoFmaf(u3, x3, accB))))
            load4(32'i32)
            accA = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accA))))
            if hasR1: accB = hippoFmaf(u4, x0, hippoFmaf(u5, x1, hippoFmaf(u6, x2, hippoFmaf(u7, x3, accB))))
            load4(64'i32)
            accA = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, accA))))
            if hasR1: accB = hippoFmaf(u8, x0, hippoFmaf(u9, x1, hippoFmaf(u10, x2, hippoFmaf(u11, x3, accB))))
            load4(96'i32)
            accA = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, accA))))
            if hasR1: accB = hippoFmaf(u12, x0, hippoFmaf(u13, x1, hippoFmaf(u14, x2, hippoFmaf(u15, x3, accB))))
        if nTok == 4'i32:
          dotT(0'i32, a0, b0); dotT(1'i32, a1, b1); dotT(2'i32, a2, b2); dotT(3'i32, a3, b3)
        else:
          dotT(0'i32, a0, b0)
          if nTok > 1'i32: dotT(1'i32, a1, b1)
          if nTok > 2'i32: dotT(2'i32, a2, b2)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  template hcDown2RowDotQ8_0Tile4(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                  r0, hcDim, tokBase, nTok, warpId, lane: cint, hasR1: bool,
                                  a0, a1, a2, a3, b0, b1, b2, b3: var cfloat) =
    let nBlocks = hcDim div 32'i32
    let rowBase0 = int64(r0) * int64(nBlocks) * 34'i64
    let rowBase1 = if hasR1: int64(r0 + 1'i32) * int64(nBlocks) * 34'i64 else: rowBase0
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    template deqQ8(bs: int64, w0, w1, w2, w3, w4, w5, w6, w7: var cfloat) =
      let dScale = hippoHalfToFloat(uint16(wPtr[bs]) or (uint16(wPtr[bs + 1'i64]) shl 8))
      when declared(hippoLoadU64):
        let q64 = hippoLoadU64(addr wPtr[bs + 2'i64 + int64(subOff)])
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      else:
        let qa = hippoLoadU32(addr wPtr[bs + 2'i64 + int64(subOff)])
        let qb = hippoLoadU32(addr wPtr[bs + 6'i64 + int64(subOff)])
      w0 = dScale * cfloat(cast[int8](qa and 0xFF'u32))
      w1 = dScale * cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32))
      w2 = dScale * cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32))
      w3 = dScale * cfloat(cast[int8](qa shr 24'u32))
      w4 = dScale * cfloat(cast[int8](qb and 0xFF'u32))
      w5 = dScale * cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32))
      w6 = dScale * cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32))
      w7 = dScale * cfloat(cast[int8](qb shr 24'u32))
    var blkIdx = warpId * 8'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        var w0, w1, w2, w3, w4, w5, w6, w7, u0, u1, u2, u3, u4, u5, u6, u7: cfloat
        deqQ8(rowBase0 + int64(curBlk) * 34'i64, w0, w1, w2, w3, w4, w5, w6, w7)
        if hasR1:
          deqQ8(rowBase1 + int64(curBlk) * 34'i64, u0, u1, u2, u3, u4, u5, u6, u7)
        let xb = curBlk * 32'i32 + subOff
        template dotT(tOff: cint, accA, accB: var cfloat) =
          let tb = (tokBase + tOff) * hcDim + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr xPtr[tb], x0, x1, x2, x3)
            hippoLoadF32x4(addr xPtr[tb + 4'i32], x4, x5, x6, x7)
          else:
            x0 = xPtr[tb]; x1 = xPtr[tb + 1'i32]; x2 = xPtr[tb + 2'i32]; x3 = xPtr[tb + 3'i32]
            x4 = xPtr[tb + 4'i32]; x5 = xPtr[tb + 5'i32]; x6 = xPtr[tb + 6'i32]; x7 = xPtr[tb + 7'i32]
          accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                 hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accA))))))))
          if hasR1:
            accB = hippoFmaf(u0, x0, hippoFmaf(u1, x1, hippoFmaf(u2, x2, hippoFmaf(u3, x3,
                   hippoFmaf(u4, x4, hippoFmaf(u5, x5, hippoFmaf(u6, x6, hippoFmaf(u7, x7, accB))))))))
        if nTok == 4'i32:
          dotT(0'i32, a0, b0); dotT(1'i32, a1, b1); dotT(2'i32, a2, b2); dotT(3'i32, a3, b3)
        else:
          dotT(0'i32, a0, b0)
          if nTok > 1'i32: dotT(1'i32, a1, b1)
          if nTok > 2'i32: dotT(2'i32, a2, b2)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 8'i32

  template hcDown2RowDotQ4KTile4(wPtr: ptr UncheckedArray[uint8], xPtr: ptr UncheckedArray[cfloat],
                                 r0, hcDim, tokBase, nTok, warpId, lane: cint, hasR1: bool,
                                 a0, a1, a2, a3, b0, b1, b2, b3: var cfloat) =
    let nBlocks = hcDim div 256'i32
    let rowBase0 = int64(r0) * int64(nBlocks) * 144'i64
    let rowBase1 = if hasR1: int64(r0 + 1'i32) * int64(nBlocks) * 144'i64 else: rowBase0
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff = int64(16'i32 + sub2 * 32'i32 + subLane2 * 8'i32)
    let xOff = sub2 * 64'i32 + subLane2 * 8'i32
    let t0 = tokBase * hcDim
    let t1 = (tokBase + 1'i32) * hcDim
    let t2 = (tokBase + 2'i32) * hcDim
    let t3 = (tokBase + 3'i32) * hcDim
    var blkIdx = warpId * 2'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let blkOff = int64(curBlk) * 144'i64
        let p0 = rowBase0 + blkOff
        let p1 = rowBase1 + blkOff
        when declared(hippoLoadU64):
          let h0a = hippoLoadU64(addr wPtr[p0]); let h0b = hippoLoadU64(addr wPtr[p0 + 8'i64])
          let q0_64 = hippoLoadU64(addr wPtr[p0 + qOff])
          let h1a = hippoLoadU64(addr wPtr[p1]); let h1b = hippoLoadU64(addr wPtr[p1 + 8'i64])
          let q1_64 = hippoLoadU64(addr wPtr[p1 + qOff])
          let ddm0 = uint32(h0a and 0xFFFFFFFF'u64); let sw00 = uint32(h0a shr 32'u64)
          let sw01 = uint32(h0b and 0xFFFFFFFF'u64); let sw02 = uint32(h0b shr 32'u64)
          let q0a = uint32(q0_64 and 0xFFFFFFFF'u64); let q0b = uint32(q0_64 shr 32'u64)
          let ddm1 = uint32(h1a and 0xFFFFFFFF'u64); let sw10 = uint32(h1a shr 32'u64)
          let sw11 = uint32(h1b and 0xFFFFFFFF'u64); let sw12 = uint32(h1b shr 32'u64)
          let q1a = uint32(q1_64 and 0xFFFFFFFF'u64); let q1b = uint32(q1_64 shr 32'u64)
        else:
          let ddm0 = hippoLoadU32(addr wPtr[p0]); let sw00 = hippoLoadU32(addr wPtr[p0 + 4'i64])
          let sw01 = hippoLoadU32(addr wPtr[p0 + 8'i64]); let sw02 = hippoLoadU32(addr wPtr[p0 + 12'i64])
          let q0a = hippoLoadU32(addr wPtr[p0 + qOff]); let q0b = hippoLoadU32(addr wPtr[p0 + qOff + 4'i64])
          let ddm1 = hippoLoadU32(addr wPtr[p1]); let sw10 = hippoLoadU32(addr wPtr[p1 + 4'i64])
          let sw11 = hippoLoadU32(addr wPtr[p1 + 8'i64]); let sw12 = hippoLoadU32(addr wPtr[p1 + 12'i64])
          let q1a = hippoLoadU32(addr wPtr[p1 + qOff]); let q1b = hippoLoadU32(addr wPtr[p1 + qOff + 4'i64])
        let d0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32))
        let dm0 = hippoHalfToFloat(uint16(ddm0 shr 16))
        var sc00, mn00, sc01, mn01: uint32
        getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
        let ds00 = d0 * cfloat(sc00); let md00 = -(dm0 * cfloat(mn00))
        let ds01 = d0 * cfloat(sc01); let md01 = -(dm0 * cfloat(mn01))
        let d1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32))
        let dm1 = hippoHalfToFloat(uint16(ddm1 shr 16))
        var sc10, mn10, sc11, mn11: uint32
        getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
        let ds10 = d1 * cfloat(sc10); let md10 = -(dm1 * cfloat(mn10))
        let ds11 = d1 * cfloat(sc11); let md11 = -(dm1 * cfloat(mn11))
        let xb = curBlk * 256'i32 + xOff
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
          template dotLoT(tOff: cint, accA, accB: var cfloat) =
            block:
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xPtr[tOff + xb], x0, x1, x2, x3)
              else:
                let b = tOff + xb
                x0 = xPtr[b]; x1 = xPtr[b + 1'i32]; x2 = xPtr[b + 2'i32]; x3 = xPtr[b + 3'i32]
              accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accA))))
              accB = hippoFmaf(v0, x0, hippoFmaf(v1, x1, hippoFmaf(v2, x2, hippoFmaf(v3, x3, accB))))
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xPtr[tOff + xb + 4'i32], x0, x1, x2, x3)
              else:
                let b4 = tOff + xb + 4'i32
                x0 = xPtr[b4]; x1 = xPtr[b4 + 1'i32]; x2 = xPtr[b4 + 2'i32]; x3 = xPtr[b4 + 3'i32]
              accA = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accA))))
              accB = hippoFmaf(v4, x0, hippoFmaf(v5, x1, hippoFmaf(v6, x2, hippoFmaf(v7, x3, accB))))
          if nTok == 4'i32:
            dotLoT(t0, a0, b0); dotLoT(t1, a1, b1); dotLoT(t2, a2, b2); dotLoT(t3, a3, b3)
          else:
            dotLoT(t0, a0, b0)
            if nTok > 1'i32: dotLoT(t1, a1, b1)
            if nTok > 2'i32: dotLoT(t2, a2, b2)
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
          template dotHiT(tOff: cint, accA, accB: var cfloat) =
            block:
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xPtr[tOff + xb + 32'i32], x0, x1, x2, x3)
              else:
                let b2 = tOff + xb + 32'i32
                x0 = xPtr[b2]; x1 = xPtr[b2 + 1'i32]; x2 = xPtr[b2 + 2'i32]; x3 = xPtr[b2 + 3'i32]
              accA = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accA))))
              accB = hippoFmaf(v0, x0, hippoFmaf(v1, x1, hippoFmaf(v2, x2, hippoFmaf(v3, x3, accB))))
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xPtr[tOff + xb + 36'i32], x0, x1, x2, x3)
              else:
                let b6 = tOff + xb + 36'i32
                x0 = xPtr[b6]; x1 = xPtr[b6 + 1'i32]; x2 = xPtr[b6 + 2'i32]; x3 = xPtr[b6 + 3'i32]
              accA = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accA))))
              accB = hippoFmaf(v4, x0, hippoFmaf(v5, x1, hippoFmaf(v6, x2, hippoFmaf(v7, x3, accB))))
          if nTok == 4'i32:
            dotHiT(t0, a0, b0); dotHiT(t1, a1, b1); dotHiT(t2, a2, b2); dotHiT(t3, a3, b3)
          else:
            dotHiT(t0, a0, b0)
            if nTok > 1'i32: dotHiT(t1, a1, b1)
            if nTok > 2'i32: dotHiT(t2, a2, b2)
      blkIdx = blkIdx + GpuWarpsPerBlock.cint * 2'i32

  template defineHcDownInjectTile4_2RowKernel(procName: untyped, dotDown2R, dotInj2R: untyped) =
    proc procName(loOut, injectOut, xn: ptr cfloat, wDownData, wInjData: ptr uint8,
                  hcDim, hcLowRank, hc, totalRows, seqLen: cint,
                  invHc: cfloat, separateInj: cint) {.hippoGlobal.} =
      ## Tile4 2-row-per-block 8-warp quantized HC down+inject matmul + 1/hc scale + SiLU/split.
      var sWarp {.hippoShared.}: array[8 * GpuWarpsPerBlock, cfloat]
      let row0 = cint(blockIdx.x) * 2'i32
      let row1 = row0 + 1'i32
      let hasR1 = row1 < totalRows
      let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
      let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
      let tid = int(threadIdx.x)
      let warpId = cint(tid shr 5)
      let lane = cint(tid and 31)
      let x = cast[ptr UncheckedArray[cfloat]](xn)
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
      if row0 < hcLowRank:
        let wD = cast[ptr UncheckedArray[uint8]](wDownData)
        dotDown2R(wD, x, row0, hcDim, tokBase, nTok, warpId, lane, hasR1, a0, a1, a2, a3, b0, b1, b2, b3)
      elif separateInj != 0'i32:
        let wI = cast[ptr UncheckedArray[uint8]](wInjData)
        dotInj2R(wI, x, row0 - hcLowRank, hcDim, tokBase, nTok, warpId, lane, hasR1, a0, a1, a2, a3, b0, b1, b2, b3)
      else:
        let wD = cast[ptr UncheckedArray[uint8]](wDownData)
        dotDown2R(wD, x, row0, hcDim, tokBase, nTok, warpId, lane, hasR1, a0, a1, a2, a3, b0, b1, b2, b3)
      template redRow(rIdx: int, v0, v1, v2, v3: cfloat) =
        let s0 = warpReduceSum(v0)
        let s1 = if nTok > 1'i32: warpReduceSum(v1) else: 0.0'f32
        let s2 = if nTok > 2'i32: warpReduceSum(v2) else: 0.0'f32
        let s3 = if nTok > 3'i32: warpReduceSum(v3) else: 0.0'f32
        if lane == 0'i32:
          sWarp[(rIdx * 4 + 0) * GpuWarpsPerBlock + int(warpId)] = s0
          sWarp[(rIdx * 4 + 1) * GpuWarpsPerBlock + int(warpId)] = s1
          sWarp[(rIdx * 4 + 2) * GpuWarpsPerBlock + int(warpId)] = s2
          sWarp[(rIdx * 4 + 3) * GpuWarpsPerBlock + int(warpId)] = s3
      redRow(0, a0, a1, a2, a3)
      if hasR1:
        redRow(1, b0, b1, b2, b3)
      hippoSyncthreads()
      if tid < 8:
        let rr = tid shr 2
        let tt = cint(tid and 3)
        if tt < nTok and (rr == 0 or hasR1):
          let b = tid * GpuWarpsPerBlock
          let val = ((sWarp[b + 0] + sWarp[b + 1] + sWarp[b + 2] + sWarp[b + 3]) +
                     (sWarp[b + 4] + sWarp[b + 5] + sWarp[b + 6] + sWarp[b + 7])) * invHc
          let tok = tokBase + tt
          let row = if rr == 0: row0 else: row1
          if row < hcLowRank:
            cast[ptr UncheckedArray[cfloat]](loOut)[tok * hcLowRank + row] = val / (1.0'f32 + hippoExpf(-val))
          else:
            cast[ptr UncheckedArray[cfloat]](injectOut)[tok * hc + (row - hcLowRank)] = val

  defineHcDownInjectTile4_2RowKernel(hcDownInjectQ4K_Q4K_2Row, hcDown2RowDotQ4KTile4, hcDown2RowDotQ4KTile4)
  defineHcDownInjectTile4_2RowKernel(hcDownInjectQ6K_Q4K_2Row, hcDown2RowDotQ6KTile4, hcDown2RowDotQ4KTile4)
  defineHcDownInjectTile4_2RowKernel(hcDownInjectQ6K_Q6K_2Row, hcDown2RowDotQ6KTile4, hcDown2RowDotQ6KTile4)
  defineHcDownInjectTile4_2RowKernel(hcDownInjectQ8_0_Q8_0_2Row, hcDown2RowDotQ8_0Tile4, hcDown2RowDotQ8_0Tile4)

  when HasWmma16 and declared(wmmaFdot2Dev):
    template hcLoadU64Opt161(p: pointer): uint64 =
      when declared(hippoLoadU64):
        hippoLoadU64(cast[ptr uint8](p))
      else:
        let pb = cast[ptr UncheckedArray[uint8]](p)
        uint64(hippoLoadU32(addr pb[0])) or (uint64(hippoLoadU32(addr pb[4])) shl 32'u64)

    template hcDown1Row4WF16DotQ4K(wPtr: ptr UncheckedArray[uint8], x16: ptr UncheckedArray[uint16],
                                   r0, hcDim, tokBase, nTok, warpId, lane: cint,
                                   a0, a1, a2, a3: var cfloat) =
      let nBlocks = hcDim shr 8'i32
      let rowBase = int64(r0) * int64(nBlocks) * 144'i64
      let blkPar = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let g = lane and 3'i32
      let qOff = int64(16'i32 + sub2 * 32'i32 + g * 8'i32)
      let xOff = sub2 * 64'i32 + g * 8'i32
      let t0 = tokBase * hcDim
      let t1 = (tokBase + 1'i32) * hcDim
      let t2 = (tokBase + 2'i32) * hcDim
      let t3 = (tokBase + 3'i32) * hcDim
      var blkIdx = warpId * 2'i32
      var hA, hB, qC: uint64
      if blkIdx + blkPar < nBlocks:
        let p0 = rowBase + int64(blkIdx + blkPar) * 144'i64
        hA = hcLoadU64Opt161(addr wPtr[p0]); hB = hcLoadU64Opt161(addr wPtr[p0 + 8'i64]); qC = hcLoadU64Opt161(addr wPtr[p0 + qOff])
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        if curBlk < nBlocks:
          let ch0 = hA; let ch1 = hB; let cq = qC
          let nxtBlk = curBlk + 8'i32
          if nxtBlk < nBlocks:
            let np = rowBase + int64(nxtBlk) * 144'i64
            hA = hcLoadU64Opt161(addr wPtr[np]); hB = hcLoadU64Opt161(addr wPtr[np + 8'i64]); qC = hcLoadU64Opt161(addr wPtr[np + qOff])
          let ddm = uint32(ch0 and 0xFFFFFFFF'u64); let sw0 = uint32(ch0 shr 32'u64)
          let sw1 = uint32(ch1 and 0xFFFFFFFF'u64); let sw2 = uint32(ch1 shr 32'u64)
          let qa = uint32(cq and 0xFFFFFFFF'u64); let qb = uint32(cq shr 32'u64)
          let d = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32)); let dm = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let ds0 = wmmaPackSameHalf2Dev(d * cfloat(sc0)); let md0 = wmmaPackSameHalf2Dev(-(dm * cfloat(mn0)))
          let ds1 = wmmaPackSameHalf2Dev(d * cfloat(sc1)); let md1 = wmmaPackSameHalf2Dev(-(dm * cfloat(mn1)))
          let xb = curBlk * 256'i32 + xOff
          block:
            let w02 = wmmaUnpackQ4Half2Dev(qa and 0x000F000F'u32, ds0, md0)
            let w13 = wmmaUnpackQ4Half2Dev((qa shr 8'u32) and 0x000F000F'u32, ds0, md0)
            let w46 = wmmaUnpackQ4Half2Dev(qb and 0x000F000F'u32, ds0, md0)
            let w57 = wmmaUnpackQ4Half2Dev((qb shr 8'u32) and 0x000F000F'u32, ds0, md0)
            template doT(tOff: cint, acc: var cfloat) =
              let xA = hcLoadU64Opt161(addr x16[tOff + xb]); let xB = hcLoadU64Opt161(addr x16[tOff + xb + 4'i32])
              let loA = uint32(xA and 0xFFFFFFFF'u64); let hiA = uint32(xA shr 32'u64)
              let loB = uint32(xB and 0xFFFFFFFF'u64); let hiB = uint32(xB shr 32'u64)
              acc = wmmaFdot2Dev(w57, wmmaPermB32Dev(hiB, loB, 0x07060302'u32),
                    wmmaFdot2Dev(w46, wmmaPermB32Dev(hiB, loB, 0x05040100'u32),
                    wmmaFdot2Dev(w13, wmmaPermB32Dev(hiA, loA, 0x07060302'u32),
                    wmmaFdot2Dev(w02, wmmaPermB32Dev(hiA, loA, 0x05040100'u32), acc))))
            if nTok == 4'i32:
              doT(t0, a0); doT(t1, a1); doT(t2, a2); doT(t3, a3)
            else:
              doT(t0, a0)
              if nTok > 1'i32: doT(t1, a1)
              if nTok > 2'i32: doT(t2, a2)
          block:
            let w02 = wmmaUnpackQ4Half2Dev((qa shr 4'u32) and 0x000F000F'u32, ds1, md1)
            let w13 = wmmaUnpackQ4Half2Dev((qa shr 12'u32) and 0x000F000F'u32, ds1, md1)
            let w46 = wmmaUnpackQ4Half2Dev((qb shr 4'u32) and 0x000F000F'u32, ds1, md1)
            let w57 = wmmaUnpackQ4Half2Dev((qb shr 12'u32) and 0x000F000F'u32, ds1, md1)
            template doT(tOff: cint, acc: var cfloat) =
              let xA = hcLoadU64Opt161(addr x16[tOff + xb + 32'i32]); let xB = hcLoadU64Opt161(addr x16[tOff + xb + 36'i32])
              let loA = uint32(xA and 0xFFFFFFFF'u64); let hiA = uint32(xA shr 32'u64)
              let loB = uint32(xB and 0xFFFFFFFF'u64); let hiB = uint32(xB shr 32'u64)
              acc = wmmaFdot2Dev(w57, wmmaPermB32Dev(hiB, loB, 0x07060302'u32),
                    wmmaFdot2Dev(w46, wmmaPermB32Dev(hiB, loB, 0x05040100'u32),
                    wmmaFdot2Dev(w13, wmmaPermB32Dev(hiA, loA, 0x07060302'u32),
                    wmmaFdot2Dev(w02, wmmaPermB32Dev(hiA, loA, 0x05040100'u32), acc))))
            if nTok == 4'i32:
              doT(t0, a0); doT(t1, a1); doT(t2, a2); doT(t3, a3)
            else:
              doT(t0, a0)
              if nTok > 1'i32: doT(t1, a1)
              if nTok > 2'i32: doT(t2, a2)
        blkIdx = blkIdx + 8'i32

    template hcDown1Row4WF16DotQ6K(wPtr: ptr UncheckedArray[uint8], x16: ptr UncheckedArray[uint16],
                                   r0, hcDim, tokBase, nTok, warpId, lane: cint,
                                   a0, a1, a2, a3: var cfloat) =
      let nBlocks = hcDim shr 8'i32
      let rowBase = int64(r0) * int64(nBlocks) * 210'i64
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
      let t0 = tokBase * hcDim
      let t1 = (tokBase + 1'i32) * hcDim
      let t2 = (tokBase + 2'i32) * hcDim
      let t3 = (tokBase + 3'i32) * hcDim
      var blkIdx = warpId
      while blkIdx < nBlocks:
        let bs = rowBase + int64(blkIdx) * 210'i64
        let ql = hippoLoadU32(addr wPtr[bs + qlOff])
        let qh = hippoLoadU32(addr wPtr[bs + qhOff])
        let d = hippoHalfToFloat(uint16(wPtr[bs + 208'i64]) or (uint16(wPtr[bs + 209'i64]) shl 8'u16))
        let ds0 = d * cfloat(cast[int8](wPtr[bs + scIdx0]))
        let ds1 = d * cfloat(cast[int8](wPtr[bs + scIdx1]))
        let xb = blkIdx * 256'i32 + xBase0
        block:
          let qhS = qh shr qhShift0
          let w02 = wmmaUnpackQ6Sub32Half2Dev((ql and 0x000F000F'u32) or ((qhS and 0x00030003'u32) shl 4'u32))
          let w13 = wmmaUnpackQ6Sub32Half2Dev(((ql shr 8'u32) and 0x000F000F'u32) or (((qhS shr 8'u32) and 0x00030003'u32) shl 4'u32))
          template doT(tOff: cint, acc: var cfloat) =
            let xA = hcLoadU64Opt161(addr x16[tOff + xb])
            let loA = uint32(xA and 0xFFFFFFFF'u64); let hiA = uint32(xA shr 32'u64)
            acc = hippoFmaf(ds0, wmmaFdot2Dev(w13, wmmaPermB32Dev(hiA, loA, 0x07060302'u32),
                                 wmmaFdot2Dev(w02, wmmaPermB32Dev(hiA, loA, 0x05040100'u32), 0.0'f32)), acc)
          if nTok == 4'i32:
            doT(t0, a0); doT(t1, a1); doT(t2, a2); doT(t3, a3)
          else:
            doT(t0, a0)
            if nTok > 1'i32: doT(t1, a1)
            if nTok > 2'i32: doT(t2, a2)
        block:
          let qhS = qh shr qhShift1
          let w02 = wmmaUnpackQ6Sub32Half2Dev(((ql shr 4'u32) and 0x000F000F'u32) or ((qhS and 0x00030003'u32) shl 4'u32))
          let w13 = wmmaUnpackQ6Sub32Half2Dev(((ql shr 12'u32) and 0x000F000F'u32) or (((qhS shr 8'u32) and 0x00030003'u32) shl 4'u32))
          template doT(tOff: cint, acc: var cfloat) =
            let xA = hcLoadU64Opt161(addr x16[tOff + xb + 64'i32])
            let loA = uint32(xA and 0xFFFFFFFF'u64); let hiA = uint32(xA shr 32'u64)
            acc = hippoFmaf(ds1, wmmaFdot2Dev(w13, wmmaPermB32Dev(hiA, loA, 0x07060302'u32),
                                 wmmaFdot2Dev(w02, wmmaPermB32Dev(hiA, loA, 0x05040100'u32), 0.0'f32)), acc)
          if nTok == 4'i32:
            doT(t0, a0); doT(t1, a1); doT(t2, a2); doT(t3, a3)
          else:
            doT(t0, a0)
            if nTok > 1'i32: doT(t1, a1)
            if nTok > 2'i32: doT(t2, a2)
        blkIdx = blkIdx + 4'i32

    template defineHcDownInjectTile4_1Row4WF16Kernel(procName: untyped, dotDown1R, dotInj1R: untyped) =
      proc procName(loOut, injectOut: ptr cfloat, xn16: ptr uint16, wDownData, wInjData: ptr uint8,
                    hcDim, hcLowRank, hc, totalRows, seqLen: cint,
                    invHc: cfloat, separateInj: cint) {.hippoGlobal.} =
        ## Opt #168: 4-warp (128T) 1-row-per-block BitTrick PipeW FP16+fdot2 HC down+inject+scale+SiLU (seqLen 2..4).
        var sWarp {.hippoShared.}: array[16, cfloat]
        let row = cint(blockIdx.x)
        if row >= totalRows: return
        let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
        let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let x16 = cast[ptr UncheckedArray[uint16]](xn16)
        var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
        if row < hcLowRank:
          let wD = cast[ptr UncheckedArray[uint8]](wDownData)
          dotDown1R(wD, x16, row, hcDim, tokBase, nTok, warpId, lane, a0, a1, a2, a3)
        elif separateInj != 0'i32:
          let wI = cast[ptr UncheckedArray[uint8]](wInjData)
          dotInj1R(wI, x16, row - hcLowRank, hcDim, tokBase, nTok, warpId, lane, a0, a1, a2, a3)
        else:
          let wD = cast[ptr UncheckedArray[uint8]](wDownData)
          dotDown1R(wD, x16, row, hcDim, tokBase, nTok, warpId, lane, a0, a1, a2, a3)
        let s0 = warpReduceSum(a0)
        let s1 = if nTok > 1'i32: warpReduceSum(a1) else: 0.0'f32
        let s2 = if nTok > 2'i32: warpReduceSum(a2) else: 0.0'f32
        let s3 = if nTok > 3'i32: warpReduceSum(a3) else: 0.0'f32
        if lane == 0'i32:
          sWarp[0 * 4 + int(warpId)] = s0
          sWarp[1 * 4 + int(warpId)] = s1
          sWarp[2 * 4 + int(warpId)] = s2
          sWarp[3 * 4 + int(warpId)] = s3
        hippoSyncthreads()
        if tid < nTok:
          let b = int(tid) * 4
          let val = ((sWarp[b + 0] + sWarp[b + 1]) + (sWarp[b + 2] + sWarp[b + 3])) * invHc
          let tok = tokBase + tid
          if row < hcLowRank:
            cast[ptr UncheckedArray[cfloat]](loOut)[tok * hcLowRank + row] = val / (1.0'f32 + hippoExpf(-val))
          else:
            cast[ptr UncheckedArray[cfloat]](injectOut)[tok * hc + (row - hcLowRank)] = val

    defineHcDownInjectTile4_1Row4WF16Kernel(hcDownInjectQ4K_Q4K_1Row4WF16, hcDown1Row4WF16DotQ4K, hcDown1Row4WF16DotQ4K)
    defineHcDownInjectTile4_1Row4WF16Kernel(hcDownInjectQ6K_Q4K_1Row4WF16, hcDown1Row4WF16DotQ6K, hcDown1Row4WF16DotQ4K)
    defineHcDownInjectTile4_1Row4WF16Kernel(hcDownInjectQ6K_Q6K_1Row4WF16, hcDown1Row4WF16DotQ6K, hcDown1Row4WF16DotQ6K)

  template hcUpWarpHalfReduceSum(val: cfloat): cfloat =
    var v = val
    v = v + hippoShflXor(v, 8'i32)
    v = v + hippoShflXor(v, 4'i32)
    v = v + hippoShflXor(v, 2'i32)
    v = v + hippoShflXor(v, 1'i32)
    v

  template hcUpWarpReduceSumXor(val: cfloat): cfloat =
    var v = val
    v = v + hippoShflXor(v, 16'i32)
    v = v + hippoShflXor(v, 8'i32)
    v = v + hippoShflXor(v, 4'i32)
    v = v + hippoShflXor(v, 2'i32)
    v = v + hippoShflXor(v, 1'i32)
    v

  proc hcUpGatedMeanQ4KDecodeKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                    hc, nEmb: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Zero-LDS single-token Q4_K HC up-projection + sigmoid gate + stream mean (2-stream half-warp for hc==4).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)

    if hc == 4'i32:
      let sHalf = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let subLane2 = lane and 3'i32
      let qOff2 = int64(sub2 * 32'i32 + subLane2 * 8'i32)
      let xb = sub2 * 64'i32 + subLane2 * 8'i32
      var l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr loArr[xb], l0, l1, l2, l3)
        hippoLoadF32x4(addr loArr[xb + 4'i32], l4, l5, l6, l7)
        hippoLoadF32x4(addr loArr[xb + 32'i32], l8, l9, l10, l11)
        hippoLoadF32x4(addr loArr[xb + 36'i32], l12, l13, l14, l15)
      else:
        l0 = loArr[xb]; l1 = loArr[xb + 1'i32]; l2 = loArr[xb + 2'i32]; l3 = loArr[xb + 3'i32]
        l4 = loArr[xb + 4'i32]; l5 = loArr[xb + 5'i32]; l6 = loArr[xb + 6'i32]; l7 = loArr[xb + 7'i32]
        l8 = loArr[xb + 32'i32]; l9 = loArr[xb + 33'i32]; l10 = loArr[xb + 34'i32]; l11 = loArr[xb + 35'i32]
        l12 = loArr[xb + 36'i32]; l13 = loArr[xb + 37'i32]; l14 = loArr[xb + 38'i32]; l15 = loArr[xb + 39'i32]
      let sumLo0 = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
      let sumLo1 = ((l8 + l9) + (l10 + l11)) + ((l12 + l13) + (l14 + l15))

      template evalQ4KPair(baseS: static cint): cfloat =
        block:
          let bs = int64((baseS + sHalf) * nEmb + d) * 144'i64
          when declared(hippoLoadU64):
            let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
            let q64 = hippoLoadU64(addr w[bs + 16'i64 + qOff2])
            let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
            let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
            let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
          else:
            let ddm = hippoLoadU32(addr w[bs]); let sw0 = hippoLoadU32(addr w[bs + 4'i64])
            let sw1 = hippoLoadU32(addr w[bs + 8'i64]); let sw2 = hippoLoadU32(addr w[bs + 12'i64])
            let qa = hippoLoadU32(addr w[bs + 16'i64 + qOff2]); let qb = hippoLoadU32(addr w[bs + 20'i64 + qOff2])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), l0,
                    hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), l1,
                    hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), l2,
                    hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), l3,
                    hippoFmaf(cfloat(qb and 0x0F'u32), l4,
                    hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), l5,
                    hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), l6,
                              cfloat((qb shr 24'u32) and 0x0F'u32) * l7)))))))
          let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), l8,
                    hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), l9,
                    hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), l10,
                    hippoFmaf(cfloat(qa shr 28'u32), l11,
                    hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), l12,
                    hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), l13,
                    hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), l14,
                              cfloat(qb shr 28'u32) * l15)))))))
          hippoFmaf(dAll * cfloat(sc0), sLo,
            hippoFmaf(-(dMin * cfloat(mn0)), sumLo0,
              hippoFmaf(dAll * cfloat(sc1), sHi, -(dMin * cfloat(mn1)) * sumLo1)))

      let g01 = hcUpWarpHalfReduceSum(evalQ4KPair(0'i32))
      let g23 = hcUpWarpHalfReduceSum(evalQ4KPair(2'i32))
      let myG = if (lane and 1'i32) == 0'i32: g01 else: g23
      let myS = sHalf + (lane and 1'i32) * 2'i32
      var contrib = 0.0'f32
      if (lane and 14'i32) == 0'i32:
        contrib = x[myS * nEmb + d] / (1.0'f32 + hippoExpf(-myG))
      let sSum = (contrib + hippoShflXor(contrib, 1'i32)) +
                 (hippoShflXor(contrib, 16'i32) + hippoShflXor(contrib, 17'i32))
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc
      return

    let sub = lane shr 3'i32
    let subLane = lane and 7'i32
    let qOff = sub * 32'i32 + subLane * 4'i32
    let xb = sub * 64'i32 + subLane * 4'i32
    var l0, l1, l2, l3, l4, l5, l6, l7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr loArr[xb], l0, l1, l2, l3)
      hippoLoadF32x4(addr loArr[xb + 32'i32], l4, l5, l6, l7)
    else:
      l0 = loArr[xb]; l1 = loArr[xb + 1'i32]; l2 = loArr[xb + 2'i32]; l3 = loArr[xb + 3'i32]
      l4 = loArr[xb + 32'i32]; l5 = loArr[xb + 33'i32]; l6 = loArr[xb + 34'i32]; l7 = loArr[xb + 35'i32]
    let sumLo0 = (l0 + l1) + (l2 + l3)
    let sumLo1 = (l4 + l5) + (l6 + l7)

    template evalQ4KStream(sIdx: cint): cfloat =
      let bs = int64(sIdx * nEmb + d) * 144'i64
      when declared(hippoLoadU64):
        let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
      else:
        let ddm = hippoLoadU32(addr w[bs])
        let sw0 = hippoLoadU32(addr w[bs + 4'i64])
        let sw1 = hippoLoadU32(addr w[bs + 8'i64])
        let sw2 = hippoLoadU32(addr w[bs + 12'i64])
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
      let q4 = hippoLoadU32(addr w[bs + 16'i64 + int64(qOff)])
      let dot0 = hippoFmaf(cfloat(q4 and 0x0F'u32), l0,
                 hippoFmaf(cfloat((q4 shr 8'u32) and 0x0F'u32), l1,
                 hippoFmaf(cfloat((q4 shr 16'u32) and 0x0F'u32), l2, cfloat((q4 shr 24'u32) and 0x0F'u32) * l3)))
      let dot1 = hippoFmaf(cfloat((q4 shr 4'u32) and 0x0F'u32), l4,
                 hippoFmaf(cfloat((q4 shr 12'u32) and 0x0F'u32), l5,
                 hippoFmaf(cfloat((q4 shr 20'u32) and 0x0F'u32), l6, cfloat(q4 shr 28'u32) * l7)))
      hippoFmaf(dAll * cfloat(sc0), dot0,
        hippoFmaf(-(dMin * cfloat(mn0)), sumLo0,
          hippoFmaf(dAll * cfloat(sc1), dot1, -(dMin * cfloat(mn1)) * sumLo1)))

    var sSum = 0.0'f32
    var s = 0'i32
    while s < hc:
      let gv = warpReduceSum(evalQ4KStream(s))
      if lane == 0'i32:
        sSum = sSum + x[s * nEmb + d] / (1.0'f32 + hippoExpf(-gv))
      s = s + 1'i32
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc

  proc hcUpGatedMeanQ4KDecodeOvl64Kernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                         nEmb: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Opt #67: 64T (2 warps/block, 1024 blocks) 4-stream overlapped U64 Q4_K HC up-projection decode (hc == 4, hcLowRank == 256).
    let tid = cint(threadIdx.x)
    let nWarps = cint(blockDim.x) shr 5'i32
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let d = cint(blockIdx.x) * nWarps + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    let sHalf = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = int64(16'i32 + sub2 * 32'i32 + subLane2 * 8'i32)
    let xb = sub2 * 64'i32 + subLane2 * 8'i32
    var l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr loArr[xb], l0, l1, l2, l3)
      hippoLoadF32x4(addr loArr[xb + 4'i32], l4, l5, l6, l7)
      hippoLoadF32x4(addr loArr[xb + 32'i32], l8, l9, l10, l11)
      hippoLoadF32x4(addr loArr[xb + 36'i32], l12, l13, l14, l15)
    else:
      l0 = loArr[xb]; l1 = loArr[xb + 1'i32]; l2 = loArr[xb + 2'i32]; l3 = loArr[xb + 3'i32]
      l4 = loArr[xb + 4'i32]; l5 = loArr[xb + 5'i32]; l6 = loArr[xb + 6'i32]; l7 = loArr[xb + 7'i32]
      l8 = loArr[xb + 32'i32]; l9 = loArr[xb + 33'i32]; l10 = loArr[xb + 34'i32]; l11 = loArr[xb + 35'i32]
      l12 = loArr[xb + 36'i32]; l13 = loArr[xb + 37'i32]; l14 = loArr[xb + 38'i32]; l15 = loArr[xb + 39'i32]
    let sumLo0 = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
    let sumLo1 = ((l8 + l9) + (l10 + l11)) + ((l12 + l13) + (l14 + l15))
    let bsA = int64(sHalf * nEmb + d) * 144'i64
    let bsB = int64((2'i32 + sHalf) * nEmb + d) * 144'i64
    template evalQ4Pair(ddm, sw0, sw1, sw2, qa, qb: uint32): cfloat =
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
      let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), l0,
                hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), l1,
                hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), l2,
                hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), l3,
                hippoFmaf(cfloat(qb and 0x0F'u32), l4,
                hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), l5,
                hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), l6,
                          cfloat((qb shr 24'u32) and 0x0F'u32) * l7)))))))
      let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), l8,
                hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), l9,
                hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), l10,
                hippoFmaf(cfloat(qa shr 28'u32), l11,
                hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), l12,
                hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), l13,
                hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), l14,
                          cfloat(qb shr 28'u32) * l15)))))))
      hippoFmaf(dAll * cfloat(sc0), sLo,
        hippoFmaf(-(dMin * cfloat(mn0)), sumLo0,
          hippoFmaf(dAll * cfloat(sc1), sHi, -(dMin * cfloat(mn1)) * sumLo1)))
    var v01, v23: cfloat
    when declared(hippoLoadU64):
      let h0a = hippoLoadU64(addr w[bsA]); let h0b = hippoLoadU64(addr w[bsA + 8'i64]); let q0 = hippoLoadU64(addr w[bsA + qOff2])
      let h1a = hippoLoadU64(addr w[bsB]); let h1b = hippoLoadU64(addr w[bsB + 8'i64]); let q1 = hippoLoadU64(addr w[bsB + qOff2])
      v01 = evalQ4Pair(uint32(h0a and 0xFFFFFFFF'u64), uint32(h0a shr 32'u64),
                       uint32(h0b and 0xFFFFFFFF'u64), uint32(h0b shr 32'u64),
                       uint32(q0 and 0xFFFFFFFF'u64), uint32(q0 shr 32'u64))
      v23 = evalQ4Pair(uint32(h1a and 0xFFFFFFFF'u64), uint32(h1a shr 32'u64),
                       uint32(h1b and 0xFFFFFFFF'u64), uint32(h1b shr 32'u64),
                       uint32(q1 and 0xFFFFFFFF'u64), uint32(q1 shr 32'u64))
    else:
      v01 = evalQ4Pair(hippoLoadU32(addr w[bsA]), hippoLoadU32(addr w[bsA + 4'i64]),
                       hippoLoadU32(addr w[bsA + 8'i64]), hippoLoadU32(addr w[bsA + 12'i64]),
                       hippoLoadU32(addr w[bsA + qOff2]), hippoLoadU32(addr w[bsA + qOff2 + 4'i64]))
      v23 = evalQ4Pair(hippoLoadU32(addr w[bsB]), hippoLoadU32(addr w[bsB + 4'i64]),
                       hippoLoadU32(addr w[bsB + 8'i64]), hippoLoadU32(addr w[bsB + 12'i64]),
                       hippoLoadU32(addr w[bsB + qOff2]), hippoLoadU32(addr w[bsB + qOff2 + 4'i64]))
    let g01 = hcUpWarpHalfReduceSum(v01)
    let g23 = hcUpWarpHalfReduceSum(v23)
    let myG = if (lane and 1'i32) == 0'i32: g01 else: g23
    let myS = sHalf + (lane and 1'i32) * 2'i32
    var contrib = 0.0'f32
    if (lane and 14'i32) == 0'i32:
      contrib = x[myS * nEmb + d] / (1.0'f32 + hippoExpf(-myG))
    let sSum = (contrib + hippoShflXor(contrib, 1'i32)) +
               (hippoShflXor(contrib, 16'i32) + hippoShflXor(contrib, 17'i32))
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc

  proc hcUpGatedMeanQ5KDecodeKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                    hc, nEmb: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Zero-LDS single-token Q5_K HC up-projection + sigmoid gate + stream mean (2-stream half-warp for hc==4).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)

    if hc == 4'i32:
      let sHalf = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let subLane2 = lane and 3'i32
      let qOff2 = int64(sub2 * 32'i32 + subLane2 * 8'i32)
      let hOff2 = int64(subLane2 * 8'i32)
      let xb = sub2 * 64'i32 + subLane2 * 8'i32
      let shLo2 = uint32(sub2 * 2'i32)
      let shHi2 = shLo2 + 1'u32
      var l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr loArr[xb], l0, l1, l2, l3)
        hippoLoadF32x4(addr loArr[xb + 4'i32], l4, l5, l6, l7)
        hippoLoadF32x4(addr loArr[xb + 32'i32], l8, l9, l10, l11)
        hippoLoadF32x4(addr loArr[xb + 36'i32], l12, l13, l14, l15)
      else:
        l0 = loArr[xb]; l1 = loArr[xb + 1'i32]; l2 = loArr[xb + 2'i32]; l3 = loArr[xb + 3'i32]
        l4 = loArr[xb + 4'i32]; l5 = loArr[xb + 5'i32]; l6 = loArr[xb + 6'i32]; l7 = loArr[xb + 7'i32]
        l8 = loArr[xb + 32'i32]; l9 = loArr[xb + 33'i32]; l10 = loArr[xb + 34'i32]; l11 = loArr[xb + 35'i32]
        l12 = loArr[xb + 36'i32]; l13 = loArr[xb + 37'i32]; l14 = loArr[xb + 38'i32]; l15 = loArr[xb + 39'i32]
      let sumLo0 = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
      let sumLo1 = ((l8 + l9) + (l10 + l11)) + ((l12 + l13) + (l14 + l15))

      template evalQ5KPair(baseS: static cint): cfloat =
        block:
          let bs = int64((baseS + sHalf) * nEmb + d) * 176'i64
          when declared(hippoLoadU64):
            let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
            let qh64 = hippoLoadU64(addr w[bs + 16'i64 + hOff2])
            let q64 = hippoLoadU64(addr w[bs + 48'i64 + qOff2])
            let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
            let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
            let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
            let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
          else:
            let ddm = hippoLoadU32(addr w[bs]); let sw0 = hippoLoadU32(addr w[bs + 4'i64])
            let sw1 = hippoLoadU32(addr w[bs + 8'i64]); let sw2 = hippoLoadU32(addr w[bs + 12'i64])
            let qha = hippoLoadU32(addr w[bs + 16'i64 + hOff2]); let qhb = hippoLoadU32(addr w[bs + 20'i64 + hOff2])
            let qa = hippoLoadU32(addr w[bs + 48'i64 + qOff2]); let qb = hippoLoadU32(addr w[bs + 52'i64 + qOff2])
          let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(ddm shr 16))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let sLo = hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), l0,
                    hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), l1,
                    hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), l2,
                    hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), l3,
                    hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), l4,
                    hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), l5,
                    hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), l6,
                              cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * l7)))))))
          let sHi = hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), l8,
                    hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), l9,
                    hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), l10,
                    hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), l11,
                    hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), l12,
                    hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), l13,
                    hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), l14,
                              cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * l15)))))))
          hippoFmaf(dAll * cfloat(sc0), sLo,
            hippoFmaf(-(dMin * cfloat(mn0)), sumLo0,
              hippoFmaf(dAll * cfloat(sc1), sHi, -(dMin * cfloat(mn1)) * sumLo1)))

      let g01 = hcUpWarpHalfReduceSum(evalQ5KPair(0'i32))
      let g23 = hcUpWarpHalfReduceSum(evalQ5KPair(2'i32))
      let myG = if (lane and 1'i32) == 0'i32: g01 else: g23
      let myS = sHalf + (lane and 1'i32) * 2'i32
      var contrib = 0.0'f32
      if (lane and 14'i32) == 0'i32:
        contrib = x[myS * nEmb + d] / (1.0'f32 + hippoExpf(-myG))
      let sSum = (contrib + hippoShflXor(contrib, 1'i32)) +
                 (hippoShflXor(contrib, 16'i32) + hippoShflXor(contrib, 17'i32))
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc
      return

    let sub = lane shr 3'i32
    let subLane = lane and 7'i32
    let qOff = sub * 32'i32 + subLane * 4'i32
    let hOff = subLane * 4'i32
    let xb = sub * 64'i32 + subLane * 4'i32
    let shLo = uint32(sub * 2'i32)
    let shHi = shLo + 1'u32
    var l0, l1, l2, l3, l4, l5, l6, l7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr loArr[xb], l0, l1, l2, l3)
      hippoLoadF32x4(addr loArr[xb + 32'i32], l4, l5, l6, l7)
    else:
      l0 = loArr[xb]; l1 = loArr[xb + 1'i32]; l2 = loArr[xb + 2'i32]; l3 = loArr[xb + 3'i32]
      l4 = loArr[xb + 32'i32]; l5 = loArr[xb + 33'i32]; l6 = loArr[xb + 34'i32]; l7 = loArr[xb + 35'i32]
    let sumLo0 = (l0 + l1) + (l2 + l3)
    let sumLo1 = (l4 + l5) + (l6 + l7)

    template evalQ5KStream(sIdx: cint): cfloat =
      let bs = int64(sIdx * nEmb + d) * 176'i64
      when declared(hippoLoadU64):
        let hdr0 = hippoLoadU64(addr w[bs]); let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
      else:
        let ddm = hippoLoadU32(addr w[bs])
        let sw0 = hippoLoadU32(addr w[bs + 4'i64])
        let sw1 = hippoLoadU32(addr w[bs + 8'i64])
        let sw2 = hippoLoadU32(addr w[bs + 12'i64])
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
      let qh4 = hippoLoadU32(addr w[bs + 16'i64 + int64(hOff)])
      let q4 = hippoLoadU32(addr w[bs + 48'i64 + int64(qOff)])
      let b0 = q4 and 0xFF'u32; let h0 = qh4 and 0xFF'u32
      let b1 = (q4 shr 8'u32) and 0xFF'u32; let h1 = (qh4 shr 8'u32) and 0xFF'u32
      let b2 = (q4 shr 16'u32) and 0xFF'u32; let h2 = (qh4 shr 16'u32) and 0xFF'u32
      let b3 = q4 shr 24'u32; let h3 = qh4 shr 24'u32
      let dot0 = hippoFmaf(cfloat((b0 and 0x0F'u32) or (((h0 shr shLo) and 1'u32) shl 4'u32)), l0,
                 hippoFmaf(cfloat((b1 and 0x0F'u32) or (((h1 shr shLo) and 1'u32) shl 4'u32)), l1,
                 hippoFmaf(cfloat((b2 and 0x0F'u32) or (((h2 shr shLo) and 1'u32) shl 4'u32)), l2,
                           cfloat((b3 and 0x0F'u32) or (((h3 shr shLo) and 1'u32) shl 4'u32)) * l3)))
      let dot1 = hippoFmaf(cfloat((b0 shr 4'u32) or (((h0 shr shHi) and 1'u32) shl 4'u32)), l4,
                 hippoFmaf(cfloat((b1 shr 4'u32) or (((h1 shr shHi) and 1'u32) shl 4'u32)), l5,
                 hippoFmaf(cfloat((b2 shr 4'u32) or (((h2 shr shHi) and 1'u32) shl 4'u32)), l6,
                           cfloat((b3 shr 4'u32) or (((h3 shr shHi) and 1'u32) shl 4'u32)) * l7)))
      hippoFmaf(dAll * cfloat(sc0), dot0,
        hippoFmaf(-(dMin * cfloat(mn0)), sumLo0,
          hippoFmaf(dAll * cfloat(sc1), dot1, -(dMin * cfloat(mn1)) * sumLo1)))

    var sSum = 0.0'f32
    var s = 0'i32
    while s < hc:
      let gv = warpReduceSum(evalQ5KStream(s))
      if lane == 0'i32:
        sSum = sSum + x[s * nEmb + d] / (1.0'f32 + hippoExpf(-gv))
      s = s + 1'i32
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc

  proc hcUpGatedMeanQ6KDecodeKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                    hc, nEmb: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Zero-LDS single-token Q6_K HC up-projection + sigmoid gate + stream mean (2-stream half-warp for hc==4).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)

    if hc == 4'i32:
      let sHalf = lane shr 4'i32
      let half = (lane shr 3'i32) and 1'i32
      let sub = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      let xb = half * 128'i32 + lOff
      var l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr loArr[xb], l0, l1, l2, l3)
        hippoLoadF32x4(addr loArr[xb + 32'i32], l4, l5, l6, l7)
        hippoLoadF32x4(addr loArr[xb + 64'i32], l8, l9, l10, l11)
        hippoLoadF32x4(addr loArr[xb + 96'i32], l12, l13, l14, l15)
      else:
        l0 = loArr[xb]; l1 = loArr[xb + 1'i32]; l2 = loArr[xb + 2'i32]; l3 = loArr[xb + 3'i32]
        l4 = loArr[xb + 32'i32]; l5 = loArr[xb + 33'i32]; l6 = loArr[xb + 34'i32]; l7 = loArr[xb + 35'i32]
        l8 = loArr[xb + 64'i32]; l9 = loArr[xb + 65'i32]; l10 = loArr[xb + 66'i32]; l11 = loArr[xb + 67'i32]
        l12 = loArr[xb + 96'i32]; l13 = loArr[xb + 97'i32]; l14 = loArr[xb + 98'i32]; l15 = loArr[xb + 99'i32]

      template evalQ6KPair(baseS: static cint): cfloat =
        block:
          let bs = int64((baseS + sHalf) * nEmb + d) * 210'i64
          let ql0w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + lOff)])
          let ql1w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + 32'i32 + lOff)])
          let qhw = hippoLoadU32(addr w[bs + 128'i64 + int64(half * 32'i32 + lOff)])
          # Avoid ptxas 12.9 sm_61 miscompilation folding bfi.b32(bfe(tid,3,1), bfe(tid,2,1), 3, 1) into BFE 0x202.
          let scBase = bs + (if half != 0'i32: 200'i64 else: 192'i64) + int64(sub)
          let sc0 = cfloat(cast[int8](w[scBase])); let sc1 = cfloat(cast[int8](w[scBase + 2'i64]))
          let sc2 = cfloat(cast[int8](w[scBase + 4'i64])); let sc3 = cfloat(cast[int8](w[scBase + 6'i64]))
          let dScale = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8))
          var sum0 = 0.0'f32; var sum1 = 0.0'f32; var sum2 = 0.0'f32; var sum3 = 0.0'f32
          template qa(sh: uint32, xa, xb2, xc, xd: cfloat) =
            let a0 = (ql0w shr sh) and 0xFF'u32
            let a1 = (ql1w shr sh) and 0xFF'u32
            let ah = (qhw shr sh) and 0xFF'u32
            sum0 = hippoFmaf(cfloat(cint((a0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32), xa, sum0)
            sum1 = hippoFmaf(cfloat(cint((a1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32), xb2, sum1)
            sum2 = hippoFmaf(cfloat(cint((a0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32), xc, sum2)
            sum3 = hippoFmaf(cfloat(cint((a1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32), xd, sum3)
          qa(0'u32, l0, l4, l8, l12)
          qa(8'u32, l1, l5, l9, l13)
          qa(16'u32, l2, l6, l10, l14)
          qa(24'u32, l3, l7, l11, l15)
          dScale * hippoFmaf(sc0, sum0, hippoFmaf(sc1, sum1, hippoFmaf(sc2, sum2, sc3 * sum3)))

      let g01 = hcUpWarpHalfReduceSum(evalQ6KPair(0'i32))
      let g23 = hcUpWarpHalfReduceSum(evalQ6KPair(2'i32))
      let myG = if (lane and 1'i32) == 0'i32: g01 else: g23
      let myS = sHalf + (lane and 1'i32) * 2'i32
      var contrib = 0.0'f32
      if (lane and 14'i32) == 0'i32:
        contrib = x[myS * nEmb + d] / (1.0'f32 + hippoExpf(-myG))
      let sSum = (contrib + hippoShflXor(contrib, 1'i32)) +
                 (hippoShflXor(contrib, 16'i32) + hippoShflXor(contrib, 17'i32))
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc
      return

    let isOff = lane shr 4'i32
    let l0 = loArr[lane]
    let l1 = loArr[lane + 32'i32]
    let l2 = loArr[lane + 64'i32]
    let l3 = loArr[lane + 96'i32]
    let l4 = loArr[lane + 128'i32]
    let l5 = loArr[lane + 160'i32]
    let l6 = loArr[lane + 192'i32]
    let l7 = loArr[lane + 224'i32]

    template evalQ6KStream(sIdx: cint): cfloat =
      let bs = int64(sIdx * nEmb + d) * 210'i64
      let ql = cast[ptr UncheckedArray[uint8]](addr w[bs])
      let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 128'i64])
      let sc = cast[ptr UncheckedArray[int8]](addr w[bs + 192'i64])
      let dScale = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8))
      let ql0a = ql[lane]; let ql1a = ql[32'i32 + lane]; let qha = qh[lane]
      let gA = hippoFmaf(cfloat(sc[isOff]) * cfloat(cint((ql0a and 0x0F'u8) or (((qha shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32), l0,
               hippoFmaf(cfloat(sc[isOff + 2'i32]) * cfloat(cint((ql1a and 0x0F'u8) or (((qha shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32), l1,
               hippoFmaf(cfloat(sc[isOff + 4'i32]) * cfloat(cint((ql0a shr 4'u8) or (((qha shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32), l2,
                         cfloat(sc[isOff + 6'i32]) * cfloat(cint((ql1a shr 4'u8) or (((qha shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32) * l3)))
      let ql0b = ql[64'i32 + lane]; let ql1b = ql[96'i32 + lane]; let qhb = qh[32'i32 + lane]
      let gB = hippoFmaf(cfloat(sc[8'i32 + isOff]) * cfloat(cint((ql0b and 0x0F'u8) or (((qhb shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32), l4,
               hippoFmaf(cfloat(sc[8'i32 + isOff + 2'i32]) * cfloat(cint((ql1b and 0x0F'u8) or (((qhb shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32), l5,
               hippoFmaf(cfloat(sc[8'i32 + isOff + 4'i32]) * cfloat(cint((ql0b shr 4'u8) or (((qhb shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32), l6,
                         cfloat(sc[8'i32 + isOff + 6'i32]) * cfloat(cint((ql1b shr 4'u8) or (((qhb shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32) * l7)))
      dScale * (gA + gB)

    var sSum = 0.0'f32
    var s = 0'i32
    while s < hc:
      let gv = warpReduceSum(evalQ6KStream(s))
      if lane == 0'i32:
        sSum = sSum + x[s * nEmb + d] / (1.0'f32 + hippoExpf(-gv))
      s = s + 1'i32
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc

  proc hcUpGatedMeanQ8_0DecodeKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                     hc, nEmb: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Zero-LDS single-token Q8_0 HC up-projection + sigmoid gate + stream mean (2-stream half-warp for hc==4).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)

    if hc == 4'i32:
      let sHalf = lane shr 4'i32
      let blkPar = (lane shr 1'i32) and 7'i32
      let subOff = (lane and 1'i32) * 16'i32
      let xb = blkPar * 32'i32 + subOff
      var l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr loArr[xb], l0, l1, l2, l3)
        hippoLoadF32x4(addr loArr[xb + 4'i32], l4, l5, l6, l7)
        hippoLoadF32x4(addr loArr[xb + 8'i32], l8, l9, l10, l11)
        hippoLoadF32x4(addr loArr[xb + 12'i32], l12, l13, l14, l15)
      else:
        l0 = loArr[xb]; l1 = loArr[xb + 1'i32]; l2 = loArr[xb + 2'i32]; l3 = loArr[xb + 3'i32]
        l4 = loArr[xb + 4'i32]; l5 = loArr[xb + 5'i32]; l6 = loArr[xb + 6'i32]; l7 = loArr[xb + 7'i32]
        l8 = loArr[xb + 8'i32]; l9 = loArr[xb + 9'i32]; l10 = loArr[xb + 10'i32]; l11 = loArr[xb + 11'i32]
        l12 = loArr[xb + 12'i32]; l13 = loArr[xb + 13'i32]; l14 = loArr[xb + 14'i32]; l15 = loArr[xb + 15'i32]

      template evalQ8Pair(baseS: static cint): cfloat =
        block:
          let bs = int64((baseS + sHalf) * nEmb + d) * 272'i64 + int64(blkPar) * 34'i64
          let d0 = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
          let q0 = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
          let q1 = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
          let q2 = hippoLoadU32(addr w[bs + 10'i64 + int64(subOff)])
          let q3 = hippoLoadU32(addr w[bs + 14'i64 + int64(subOff)])
          let dotA = hippoFmaf(cfloat(cast[int8](q0 and 0xFF'u32)), l0,
                     hippoFmaf(cfloat(cast[int8]((q0 shr 8'u32) and 0xFF'u32)), l1,
                     hippoFmaf(cfloat(cast[int8]((q0 shr 16'u32) and 0xFF'u32)), l2,
                     hippoFmaf(cfloat(cast[int8](q0 shr 24'u32)), l3,
                     hippoFmaf(cfloat(cast[int8](q1 and 0xFF'u32)), l4,
                     hippoFmaf(cfloat(cast[int8]((q1 shr 8'u32) and 0xFF'u32)), l5,
                     hippoFmaf(cfloat(cast[int8]((q1 shr 16'u32) and 0xFF'u32)), l6,
                               cfloat(cast[int8](q1 shr 24'u32)) * l7)))))))
          let dotB = hippoFmaf(cfloat(cast[int8](q2 and 0xFF'u32)), l8,
                     hippoFmaf(cfloat(cast[int8]((q2 shr 8'u32) and 0xFF'u32)), l9,
                     hippoFmaf(cfloat(cast[int8]((q2 shr 16'u32) and 0xFF'u32)), l10,
                     hippoFmaf(cfloat(cast[int8](q2 shr 24'u32)), l11,
                     hippoFmaf(cfloat(cast[int8](q3 and 0xFF'u32)), l12,
                     hippoFmaf(cfloat(cast[int8]((q3 shr 8'u32) and 0xFF'u32)), l13,
                     hippoFmaf(cfloat(cast[int8]((q3 shr 16'u32) and 0xFF'u32)), l14,
                               cfloat(cast[int8](q3 shr 24'u32)) * l15)))))))
          d0 * (dotA + dotB)

      let g01 = hcUpWarpHalfReduceSum(evalQ8Pair(0'i32))
      let g23 = hcUpWarpHalfReduceSum(evalQ8Pair(2'i32))
      let myG = if (lane and 1'i32) == 0'i32: g01 else: g23
      let myS = sHalf + (lane and 1'i32) * 2'i32
      var contrib = 0.0'f32
      if (lane and 14'i32) == 0'i32:
        contrib = x[myS * nEmb + d] / (1.0'f32 + hippoExpf(-myG))
      let sSum = (contrib + hippoShflXor(contrib, 1'i32)) +
                 (hippoShflXor(contrib, 16'i32) + hippoShflXor(contrib, 17'i32))
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc
      return

    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let xb = blkPar * 32'i32 + subOff
    var l0, l1, l2, l3, l4, l5, l6, l7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr loArr[xb], l0, l1, l2, l3)
      hippoLoadF32x4(addr loArr[xb + 4'i32], l4, l5, l6, l7)
    else:
      l0 = loArr[xb]; l1 = loArr[xb + 1'i32]; l2 = loArr[xb + 2'i32]; l3 = loArr[xb + 3'i32]
      l4 = loArr[xb + 4'i32]; l5 = loArr[xb + 5'i32]; l6 = loArr[xb + 6'i32]; l7 = loArr[xb + 7'i32]

    template evalQ8Stream(sIdx: cint): cfloat =
      let bs = int64(sIdx * nEmb + d) * 8'i64 * 34'i64 + int64(blkPar) * 34'i64
      let d0 = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
      let qa = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
      let qb = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
      let dot = hippoFmaf(cfloat(cast[int8](qa and 0xFF'u32)), l0,
                hippoFmaf(cfloat(cast[int8]((qa shr 8'u32) and 0xFF'u32)), l1,
                hippoFmaf(cfloat(cast[int8]((qa shr 16'u32) and 0xFF'u32)), l2,
                hippoFmaf(cfloat(cast[int8](qa shr 24'u32)), l3,
                hippoFmaf(cfloat(cast[int8](qb and 0xFF'u32)), l4,
                hippoFmaf(cfloat(cast[int8]((qb shr 8'u32) and 0xFF'u32)), l5,
                hippoFmaf(cfloat(cast[int8]((qb shr 16'u32) and 0xFF'u32)), l6,
                          cfloat(cast[int8](qb shr 24'u32)) * l7)))))))
      d0 * dot

    var sSum = 0.0'f32
    var s = 0'i32
    while s < hc:
      let gv = warpReduceSum(evalQ8Stream(s))
      if lane == 0'i32:
        sSum = sSum + x[s * nEmb + d] / (1.0'f32 + hippoExpf(-gv))
      s = s + 1'i32
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[d] = sSum * invHc

  proc hcUpGatedMeanQ4KTile4Lds2StrKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                          hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Bank-conflict-free LDS + 2-stream half-warp Tile4 Q4_K HC up-projection + sigmoid + mean (hcLowRank == 256, even hc).
    var sLo {.hippoShared.}: array[4 * 264, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    block:
      let tIdx = tid shr 6'i32
      let elemOff = (tid and 63'i32) * 4'i32
      if tIdx < nTok:
        let grp = elemOff shr 6'i32
        let dstOff = tIdx * 264'i32 + elemOff + grp * 2'i32
        var v0, v1, v2, v3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[(tokBase + tIdx) * 256'i32 + elemOff], v0, v1, v2, v3)
        else:
          let lb = (tokBase + tIdx) * 256'i32 + elemOff
          v0 = loArr[lb]; v1 = loArr[lb + 1'i32]; v2 = loArr[lb + 2'i32]; v3 = loArr[lb + 3'i32]
        sLo[dstOff + 0'i32] = v0
        sLo[dstOff + 1'i32] = v1
        sLo[dstOff + 2'i32] = v2
        sLo[dstOff + 3'i32] = v3
    hippoSyncthreads()
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let strPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xb = sub2 * 66'i32 + subLane2 * 8'i32

    var accLane = 0.0'f32
    var sBase = 0'i32
    while sBase + 1'i32 < hc:
      let bs = int64((sBase + strPar) * nEmb + d) * 144'i64
      when declared(hippoLoadU64):
        let hdr0 = hippoLoadU64(addr w[bs])
        let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
        let q64 = hippoLoadU64(addr w[bs + 16'i64 + int64(qOff2)])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
        let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
        let sw2 = uint32(hdr1 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64)
        let qb = uint32(q64 shr 32'u64)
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
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      template dotQ4S(tIdx: cint, gOut: var cfloat) =
        let lb = tIdx * 264'i32 + xb
        var tmp = hippoFmaf(w0, sLo[lb], hippoFmaf(w1, sLo[lb + 1'i32], hippoFmaf(w2, sLo[lb + 2'i32],
                  hippoFmaf(w3, sLo[lb + 3'i32], hippoFmaf(w4, sLo[lb + 4'i32], hippoFmaf(w5, sLo[lb + 5'i32],
                  hippoFmaf(w6, sLo[lb + 6'i32], w7 * sLo[lb + 7'i32])))))))
        gOut = hippoFmaf(w8, sLo[lb + 32'i32], hippoFmaf(w9, sLo[lb + 33'i32], hippoFmaf(w10, sLo[lb + 34'i32],
               hippoFmaf(w11, sLo[lb + 35'i32], hippoFmaf(w12, sLo[lb + 36'i32], hippoFmaf(w13, sLo[lb + 37'i32],
               hippoFmaf(w14, sLo[lb + 38'i32], hippoFmaf(w15, sLo[lb + 39'i32], tmp))))))))
      if nTok > 0'i32: dotQ4S(0'i32, g0)
      if nTok > 1'i32: dotQ4S(1'i32, g1)
      if nTok > 2'i32: dotQ4S(2'i32, g2)
      if nTok > 3'i32: dotQ4S(3'i32, g3)
      let gv0 = hcUpWarpHalfReduceSum(g0); let gv0b = hippoShflXor(gv0, 16'i32)
      let gv1 = if nTok > 1'i32: hcUpWarpHalfReduceSum(g1) else: 0.0'f32
      let gv1b = if nTok > 1'i32: hippoShflXor(gv1, 16'i32) else: 0.0'f32
      let gv2 = if nTok > 2'i32: hcUpWarpHalfReduceSum(g2) else: 0.0'f32
      let gv2b = if nTok > 2'i32: hippoShflXor(gv2, 16'i32) else: 0.0'f32
      let gv3 = if nTok > 3'i32: hcUpWarpHalfReduceSum(g3) else: 0.0'f32
      let gv3b = if nTok > 3'i32: hippoShflXor(gv3, 16'i32) else: 0.0'f32
      if lane < nTok:
        let gva = if lane == 0'i32: gv0 elif lane == 1'i32: gv1 elif lane == 2'i32: gv2 else: gv3
        let gvb = if lane == 0'i32: gv0b elif lane == 1'i32: gv1b elif lane == 2'i32: gv2b else: gv3b
        let tb = ((tokBase + lane) * hc + sBase) * nEmb + d
        accLane = accLane + x[tb] / (1.0'f32 + hippoExpf(-gva)) + x[tb + nEmb] / (1.0'f32 + hippoExpf(-gvb))
      sBase = sBase + 2'i32
    if lane < nTok:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + lane) * nEmb + d] = accLane * invHc

  proc hcUpGatedMeanQ5KTile4Lds2StrKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                          hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Bank-conflict-free LDS + 2-stream half-warp Tile4 Q5_K HC up-projection + sigmoid + mean (hcLowRank == 256, even hc).
    var sLo {.hippoShared.}: array[4 * 264, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    block:
      let tIdx = tid shr 6'i32
      let elemOff = (tid and 63'i32) * 4'i32
      if tIdx < nTok:
        let grp = elemOff shr 6'i32
        let dstOff = tIdx * 264'i32 + elemOff + grp * 2'i32
        var v0, v1, v2, v3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[(tokBase + tIdx) * 256'i32 + elemOff], v0, v1, v2, v3)
        else:
          let lb = (tokBase + tIdx) * 256'i32 + elemOff
          v0 = loArr[lb]; v1 = loArr[lb + 1'i32]; v2 = loArr[lb + 2'i32]; v3 = loArr[lb + 3'i32]
        sLo[dstOff + 0'i32] = v0
        sLo[dstOff + 1'i32] = v1
        sLo[dstOff + 2'i32] = v2
        sLo[dstOff + 3'i32] = v3
    hippoSyncthreads()
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let strPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xb = sub2 * 66'i32 + subLane2 * 8'i32
    let shLo = uint32(sub2 * 2'i32)
    let shHi = shLo + 1'u32

    var accLane = 0.0'f32
    var sBase = 0'i32
    while sBase + 1'i32 < hc:
      let bs = int64((sBase + strPar) * nEmb + d) * 176'i64
      when declared(hippoLoadU64):
        let hdr0 = hippoLoadU64(addr w[bs])
        let hdr1 = hippoLoadU64(addr w[bs + 8'i64])
        let qh64 = hippoLoadU64(addr w[bs + 16'i64 + int64(hOff2)])
        let q64 = hippoLoadU64(addr w[bs + 48'i64 + int64(qOff2)])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
        let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
        let sw2 = uint32(hdr1 shr 32'u64)
        let qha = uint32(qh64 and 0xFFFFFFFF'u64)
        let qhb = uint32(qh64 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64)
        let qb = uint32(q64 shr 32'u64)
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
      let w0 = hippoFmaf(d0, cfloat((qa and 0x0F'u32) or (((qha shr shLo) and 1'u32) shl 4'u32)), m0)
      let w1 = hippoFmaf(d0, cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), m0)
      let w2 = hippoFmaf(d0, cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), m0)
      let w3 = hippoFmaf(d0, cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), m0)
      let w4 = hippoFmaf(d0, cfloat((qb and 0x0F'u32) or (((qhb shr shLo) and 1'u32) shl 4'u32)), m0)
      let w5 = hippoFmaf(d0, cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), m0)
      let w6 = hippoFmaf(d0, cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), m0)
      let w7 = hippoFmaf(d0, cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), m0)
      let w8  = hippoFmaf(d1, cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi) and 1'u32) shl 4'u32)), m1)
      let w9  = hippoFmaf(d1, cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), m1)
      let w10 = hippoFmaf(d1, cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), m1)
      let w11 = hippoFmaf(d1, cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), m1)
      let w12 = hippoFmaf(d1, cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi) and 1'u32) shl 4'u32)), m1)
      let w13 = hippoFmaf(d1, cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), m1)
      let w14 = hippoFmaf(d1, cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), m1)
      let w15 = hippoFmaf(d1, cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), m1)
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      template dotQ5S(tIdx: cint, gOut: var cfloat) =
        let lb = tIdx * 264'i32 + xb
        var tmp = hippoFmaf(w0, sLo[lb], hippoFmaf(w1, sLo[lb + 1'i32], hippoFmaf(w2, sLo[lb + 2'i32],
                  hippoFmaf(w3, sLo[lb + 3'i32], hippoFmaf(w4, sLo[lb + 4'i32], hippoFmaf(w5, sLo[lb + 5'i32],
                  hippoFmaf(w6, sLo[lb + 6'i32], w7 * sLo[lb + 7'i32])))))))
        gOut = hippoFmaf(w8, sLo[lb + 32'i32], hippoFmaf(w9, sLo[lb + 33'i32], hippoFmaf(w10, sLo[lb + 34'i32],
               hippoFmaf(w11, sLo[lb + 35'i32], hippoFmaf(w12, sLo[lb + 36'i32], hippoFmaf(w13, sLo[lb + 37'i32],
               hippoFmaf(w14, sLo[lb + 38'i32], hippoFmaf(w15, sLo[lb + 39'i32], tmp))))))))
      if nTok > 0'i32: dotQ5S(0'i32, g0)
      if nTok > 1'i32: dotQ5S(1'i32, g1)
      if nTok > 2'i32: dotQ5S(2'i32, g2)
      if nTok > 3'i32: dotQ5S(3'i32, g3)
      let gv0 = hcUpWarpHalfReduceSum(g0); let gv0b = hippoShflXor(gv0, 16'i32)
      let gv1 = if nTok > 1'i32: hcUpWarpHalfReduceSum(g1) else: 0.0'f32
      let gv1b = if nTok > 1'i32: hippoShflXor(gv1, 16'i32) else: 0.0'f32
      let gv2 = if nTok > 2'i32: hcUpWarpHalfReduceSum(g2) else: 0.0'f32
      let gv2b = if nTok > 2'i32: hippoShflXor(gv2, 16'i32) else: 0.0'f32
      let gv3 = if nTok > 3'i32: hcUpWarpHalfReduceSum(g3) else: 0.0'f32
      let gv3b = if nTok > 3'i32: hippoShflXor(gv3, 16'i32) else: 0.0'f32
      if lane < nTok:
        let gva = if lane == 0'i32: gv0 elif lane == 1'i32: gv1 elif lane == 2'i32: gv2 else: gv3
        let gvb = if lane == 0'i32: gv0b elif lane == 1'i32: gv1b elif lane == 2'i32: gv2b else: gv3b
        let tb = ((tokBase + lane) * hc + sBase) * nEmb + d
        accLane = accLane + x[tb] / (1.0'f32 + hippoExpf(-gva)) + x[tb + nEmb] / (1.0'f32 + hippoExpf(-gvb))
      sBase = sBase + 2'i32
    if lane < nTok:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + lane) * nEmb + d] = accLane * invHc

  proc hcUpGatedMeanQ6KTile4Lds2StrKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                          hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Bank-conflict-free LDS + 2-stream half-warp U32 Tile4 Q6_K HC up-projection + sigmoid + mean (hcLowRank == 256, even hc).
    var sLo {.hippoShared.}: array[4 * 260, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    block:
      let tIdx = tid shr 6'i32
      let elemOff = (tid and 63'i32) * 4'i32
      if tIdx < nTok:
        let dstOff = tIdx * 260'i32 + elemOff + (elemOff shr 7'i32) * 2'i32
        var v0, v1, v2, v3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[(tokBase + tIdx) * 256'i32 + elemOff], v0, v1, v2, v3)
        else:
          let lb = (tokBase + tIdx) * 256'i32 + elemOff
          v0 = loArr[lb]; v1 = loArr[lb + 1'i32]; v2 = loArr[lb + 2'i32]; v3 = loArr[lb + 3'i32]
        sLo[dstOff + 0'i32] = v0
        sLo[dstOff + 1'i32] = v1
        sLo[dstOff + 2'i32] = v2
        sLo[dstOff + 3'i32] = v3
    hippoSyncthreads()
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let strPar = lane shr 4'i32
    let half = (lane shr 3'i32) and 1'i32
    let sub = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let xb = half * 130'i32 + lOff

    var accLane = 0.0'f32
    var sBase = 0'i32
    while sBase + 1'i32 < hc:
      let bs = int64((sBase + strPar) * nEmb + d) * 210'i64
      let ql0w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + lOff)])
      let ql1w = hippoLoadU32(addr w[bs + int64(half * 64'i32 + 32'i32 + lOff)])
      let qhw = hippoLoadU32(addr w[bs + 128'i64 + int64(half * 32'i32 + lOff)])
      # Avoid ptxas 12.9 sm_61 miscompilation folding bfi.b32(bfe(tid,3,1), bfe(tid,2,1), 3, 1) into BFE 0x202.
      let scBase = bs + (if half != 0'i32: 200'i64 else: 192'i64) + int64(sub)
      let dScale = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8))
      let s0 = dScale * cfloat(cast[int8](w[scBase]))
      let s1 = dScale * cfloat(cast[int8](w[scBase + 2'i64]))
      let s2 = dScale * cfloat(cast[int8](w[scBase + 4'i64]))
      let s3 = dScale * cfloat(cast[int8](w[scBase + 6'i64]))
      var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
      template decQ6U(shB: uint32, o0, o1, o2, o3: var cfloat) =
        let q0 = (ql0w shr shB) and 0xFF'u32
        let q1 = (ql1w shr shB) and 0xFF'u32
        let ah = (qhw shr shB) and 0xFF'u32
        o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
        o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
        o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
        o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
      decQ6U(0'u32, w0, w4, w8, w12)
      decQ6U(8'u32, w1, w5, w9, w13)
      decQ6U(16'u32, w2, w6, w10, w14)
      decQ6U(24'u32, w3, w7, w11, w15)
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      template dotQ6S(tIdx: cint, gOut: var cfloat) =
        let lb = tIdx * 260'i32 + xb
        var tmp = hippoFmaf(w0, sLo[lb], hippoFmaf(w1, sLo[lb + 1'i32], hippoFmaf(w2, sLo[lb + 2'i32], w3 * sLo[lb + 3'i32])))
        tmp = hippoFmaf(w4, sLo[lb + 32'i32], hippoFmaf(w5, sLo[lb + 33'i32], hippoFmaf(w6, sLo[lb + 34'i32], hippoFmaf(w7, sLo[lb + 35'i32], tmp))))
        tmp = hippoFmaf(w8, sLo[lb + 64'i32], hippoFmaf(w9, sLo[lb + 65'i32], hippoFmaf(w10, sLo[lb + 66'i32], hippoFmaf(w11, sLo[lb + 67'i32], tmp))))
        gOut = hippoFmaf(w12, sLo[lb + 96'i32], hippoFmaf(w13, sLo[lb + 97'i32], hippoFmaf(w14, sLo[lb + 98'i32], hippoFmaf(w15, sLo[lb + 99'i32], tmp))))
      if nTok > 0'i32: dotQ6S(0'i32, g0)
      if nTok > 1'i32: dotQ6S(1'i32, g1)
      if nTok > 2'i32: dotQ6S(2'i32, g2)
      if nTok > 3'i32: dotQ6S(3'i32, g3)
      let gv0 = hcUpWarpHalfReduceSum(g0); let gv0b = hippoShflXor(gv0, 16'i32)
      let gv1 = if nTok > 1'i32: hcUpWarpHalfReduceSum(g1) else: 0.0'f32
      let gv1b = if nTok > 1'i32: hippoShflXor(gv1, 16'i32) else: 0.0'f32
      let gv2 = if nTok > 2'i32: hcUpWarpHalfReduceSum(g2) else: 0.0'f32
      let gv2b = if nTok > 2'i32: hippoShflXor(gv2, 16'i32) else: 0.0'f32
      let gv3 = if nTok > 3'i32: hcUpWarpHalfReduceSum(g3) else: 0.0'f32
      let gv3b = if nTok > 3'i32: hippoShflXor(gv3, 16'i32) else: 0.0'f32
      if lane < nTok:
        let gva = if lane == 0'i32: gv0 elif lane == 1'i32: gv1 elif lane == 2'i32: gv2 else: gv3
        let gvb = if lane == 0'i32: gv0b elif lane == 1'i32: gv1b elif lane == 2'i32: gv2b else: gv3b
        let tb = ((tokBase + lane) * hc + sBase) * nEmb + d
        accLane = accLane + x[tb] / (1.0'f32 + hippoExpf(-gva)) + x[tb + nEmb] / (1.0'f32 + hippoExpf(-gvb))
      sBase = sBase + 2'i32
    if lane < nTok:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + lane) * nEmb + d] = accLane * invHc

  proc hcUpGatedMeanQ8_0Tile4Lds2StrKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                          hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Bank-conflict-free LDS + 2-stream half-warp Tile4 Q8_0 HC up-projection + sigmoid + mean (hcLowRank == 256, even hc).
    var sLo {.hippoShared.}: array[4 * 264, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    block:
      let tIdx = tid shr 6'i32
      let elemOff = (tid and 63'i32) * 4'i32
      if tIdx < nTok:
        let dstOff = tIdx * 264'i32 + elemOff + (elemOff shr 5'i32)
        var v0, v1, v2, v3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[(tokBase + tIdx) * 256'i32 + elemOff], v0, v1, v2, v3)
        else:
          let lb = (tokBase + tIdx) * 256'i32 + elemOff
          v0 = loArr[lb]; v1 = loArr[lb + 1'i32]; v2 = loArr[lb + 2'i32]; v3 = loArr[lb + 3'i32]
        sLo[dstOff + 0'i32] = v0
        sLo[dstOff + 1'i32] = v1
        sLo[dstOff + 2'i32] = v2
        sLo[dstOff + 3'i32] = v3
    hippoSyncthreads()
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let strPar = lane shr 4'i32
    let blkPar = (lane shr 1'i32) and 7'i32
    let subOff = (lane and 1'i32) * 16'i32
    let xb = blkPar * 33'i32 + subOff

    var accLane = 0.0'f32
    var sBase = 0'i32
    while sBase + 1'i32 < hc:
      let bs = int64((sBase + strPar) * nEmb + d) * 272'i64 + int64(blkPar) * 34'i64
      let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
      let q0 = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
      let q1 = hippoLoadU32(addr w[bs + 6'i64 + int64(subOff)])
      let q2 = hippoLoadU32(addr w[bs + 10'i64 + int64(subOff)])
      let q3 = hippoLoadU32(addr w[bs + 14'i64 + int64(subOff)])
      let w0 = dScale * cfloat(cast[int8](q0 and 0xFF'u32))
      let w1 = dScale * cfloat(cast[int8]((q0 shr 8'u32) and 0xFF'u32))
      let w2 = dScale * cfloat(cast[int8]((q0 shr 16'u32) and 0xFF'u32))
      let w3 = dScale * cfloat(cast[int8](q0 shr 24'u32))
      let w4 = dScale * cfloat(cast[int8](q1 and 0xFF'u32))
      let w5 = dScale * cfloat(cast[int8]((q1 shr 8'u32) and 0xFF'u32))
      let w6 = dScale * cfloat(cast[int8]((q1 shr 16'u32) and 0xFF'u32))
      let w7 = dScale * cfloat(cast[int8](q1 shr 24'u32))
      let w8 = dScale * cfloat(cast[int8](q2 and 0xFF'u32))
      let w9 = dScale * cfloat(cast[int8]((q2 shr 8'u32) and 0xFF'u32))
      let w10 = dScale * cfloat(cast[int8]((q2 shr 16'u32) and 0xFF'u32))
      let w11 = dScale * cfloat(cast[int8](q2 shr 24'u32))
      let w12 = dScale * cfloat(cast[int8](q3 and 0xFF'u32))
      let w13 = dScale * cfloat(cast[int8]((q3 shr 8'u32) and 0xFF'u32))
      let w14 = dScale * cfloat(cast[int8]((q3 shr 16'u32) and 0xFF'u32))
      let w15 = dScale * cfloat(cast[int8](q3 shr 24'u32))
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      template dotQ8S2(tIdx: cint, gOut: var cfloat) =
        let lb = tIdx * 264'i32 + xb
        let pA = hippoFmaf(w0, sLo[lb], hippoFmaf(w1, sLo[lb + 1'i32], hippoFmaf(w2, sLo[lb + 2'i32],
                 hippoFmaf(w3, sLo[lb + 3'i32], hippoFmaf(w4, sLo[lb + 4'i32], hippoFmaf(w5, sLo[lb + 5'i32],
                 hippoFmaf(w6, sLo[lb + 6'i32], w7 * sLo[lb + 7'i32])))))))
        gOut = hippoFmaf(w8, sLo[lb + 8'i32], hippoFmaf(w9, sLo[lb + 9'i32], hippoFmaf(w10, sLo[lb + 10'i32],
               hippoFmaf(w11, sLo[lb + 11'i32], hippoFmaf(w12, sLo[lb + 12'i32], hippoFmaf(w13, sLo[lb + 13'i32],
               hippoFmaf(w14, sLo[lb + 14'i32], hippoFmaf(w15, sLo[lb + 15'i32], pA))))))))
      if nTok == 4'i32:
        dotQ8S2(0'i32, g0); dotQ8S2(1'i32, g1); dotQ8S2(2'i32, g2); dotQ8S2(3'i32, g3)
      else:
        dotQ8S2(0'i32, g0)
        if nTok > 1'i32: dotQ8S2(1'i32, g1)
        if nTok > 2'i32: dotQ8S2(2'i32, g2)
      let gv0 = hcUpWarpHalfReduceSum(g0); let gv0b = hippoShflXor(gv0, 16'i32)
      let gv1 = if nTok > 1'i32: hcUpWarpHalfReduceSum(g1) else: 0.0'f32
      let gv1b = if nTok > 1'i32: hippoShflXor(gv1, 16'i32) else: 0.0'f32
      let gv2 = if nTok > 2'i32: hcUpWarpHalfReduceSum(g2) else: 0.0'f32
      let gv2b = if nTok > 2'i32: hippoShflXor(gv2, 16'i32) else: 0.0'f32
      let gv3 = if nTok > 3'i32: hcUpWarpHalfReduceSum(g3) else: 0.0'f32
      let gv3b = if nTok > 3'i32: hippoShflXor(gv3, 16'i32) else: 0.0'f32
      if lane < nTok:
        let gva = if lane == 0'i32: gv0 elif lane == 1'i32: gv1 elif lane == 2'i32: gv2 else: gv3
        let gvb = if lane == 0'i32: gv0b elif lane == 1'i32: gv1b elif lane == 2'i32: gv2b else: gv3b
        let tb = ((tokBase + lane) * hc + sBase) * nEmb + d
        accLane = accLane + x[tb] / (1.0'f32 + hippoExpf(-gva)) + x[tb + nEmb] / (1.0'f32 + hippoExpf(-gvb))
      sBase = sBase + 2'i32
    if lane < nTok:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + lane) * nEmb + d] = accLane * invHc

  proc hcUpGatedMeanQ4KTile4Ovl4StrKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                          nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Opt #67: Zero-LDS 64T 4-stream overlapped Q4_K HC up-projection Tile4 (hc == 4, hcLowRank == 256).
    let tid = cint(threadIdx.x)
    let nWarps = cint(blockDim.x) shr 5'i32
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let d = cint(blockIdx.x) * nWarps + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    let strPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let g = lane and 3'i32
    let qOff2 = int64(16'i32 + sub2 * 32'i32 + g * 8'i32)
    let xb = sub2 * 64'i32 + g * 8'i32
    let bsA = int64(strPar * nEmb + d) * 144'i64
    let bsB = int64((2'i32 + strPar) * nEmb + d) * 144'i64
    when declared(hippoLoadU64):
      let h0a = hippoLoadU64(addr w[bsA]); let h0b = hippoLoadU64(addr w[bsA + 8'i64]); let q0_64 = hippoLoadU64(addr w[bsA + qOff2])
      let h1a = hippoLoadU64(addr w[bsB]); let h1b = hippoLoadU64(addr w[bsB + 8'i64]); let q1_64 = hippoLoadU64(addr w[bsB + qOff2])
      let ddm0 = uint32(h0a and 0xFFFFFFFF'u64); let sw00 = uint32(h0a shr 32'u64)
      let sw01 = uint32(h0b and 0xFFFFFFFF'u64); let sw02 = uint32(h0b shr 32'u64)
      let q0a = uint32(q0_64 and 0xFFFFFFFF'u64); let q0b = uint32(q0_64 shr 32'u64)
      let ddm1 = uint32(h1a and 0xFFFFFFFF'u64); let sw10 = uint32(h1a shr 32'u64)
      let sw11 = uint32(h1b and 0xFFFFFFFF'u64); let sw12 = uint32(h1b shr 32'u64)
      let q1a = uint32(q1_64 and 0xFFFFFFFF'u64); let q1b = uint32(q1_64 shr 32'u64)
    else:
      let ddm0 = hippoLoadU32(addr w[bsA]); let sw00 = hippoLoadU32(addr w[bsA + 4'i64])
      let sw01 = hippoLoadU32(addr w[bsA + 8'i64]); let sw02 = hippoLoadU32(addr w[bsA + 12'i64])
      let q0a = hippoLoadU32(addr w[bsA + qOff2]); let q0b = hippoLoadU32(addr w[bsA + qOff2 + 4'i64])
      let ddm1 = hippoLoadU32(addr w[bsB]); let sw10 = hippoLoadU32(addr w[bsB + 4'i64])
      let sw11 = hippoLoadU32(addr w[bsB + 8'i64]); let sw12 = hippoLoadU32(addr w[bsB + 12'i64])
      let q1a = hippoLoadU32(addr w[bsB + qOff2]); let q1b = hippoLoadU32(addr w[bsB + qOff2 + 4'i64])
    let dA0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32)); let dm0 = hippoHalfToFloat(uint16(ddm0 shr 16))
    var sc00, mn00, sc01, mn01: uint32
    getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
    let ds00 = dA0 * cfloat(sc00); let md00 = -(dm0 * cfloat(mn00))
    let ds01 = dA0 * cfloat(sc01); let md01 = -(dm0 * cfloat(mn01))
    let dA1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32)); let dm1 = hippoHalfToFloat(uint16(ddm1 shr 16))
    var sc10, mn10, sc11, mn11: uint32
    getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
    let ds10 = dA1 * cfloat(sc10); let md10 = -(dm1 * cfloat(mn10))
    let ds11 = dA1 * cfloat(sc11); let md11 = -(dm1 * cfloat(mn11))
    let lb0 = (tokBase + 0'i32) * 256'i32 + xb
    let lb1 = (tokBase + 1'i32) * 256'i32 + xb
    let lb2 = (tokBase + 2'i32) * 256'i32 + xb
    let lb3 = (tokBase + 3'i32) * 256'i32 + xb
    var ga0 = 0.0'f32; var ga1 = 0.0'f32; var ga2 = 0.0'f32; var ga3 = 0.0'f32
    var gb0 = 0.0'f32; var gb1 = 0.0'f32; var gb2 = 0.0'f32; var gb3 = 0.0'f32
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
      template dotLo2(lb: cint, gA, gB: var cfloat) =
        block:
          var l0, l1, l2, l3: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr loArr[lb], l0, l1, l2, l3)
          else:
            l0 = loArr[lb]; l1 = loArr[lb + 1'i32]; l2 = loArr[lb + 2'i32]; l3 = loArr[lb + 3'i32]
          gA = hippoFmaf(w0, l0, hippoFmaf(w1, l1, hippoFmaf(w2, l2, w3 * l3)))
          gB = hippoFmaf(v0, l0, hippoFmaf(v1, l1, hippoFmaf(v2, l2, v3 * l3)))
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr loArr[lb + 4'i32], l0, l1, l2, l3)
          else:
            l0 = loArr[lb + 4'i32]; l1 = loArr[lb + 5'i32]; l2 = loArr[lb + 6'i32]; l3 = loArr[lb + 7'i32]
          gA = hippoFmaf(w4, l0, hippoFmaf(w5, l1, hippoFmaf(w6, l2, hippoFmaf(w7, l3, gA))))
          gB = hippoFmaf(v4, l0, hippoFmaf(v5, l1, hippoFmaf(v6, l2, hippoFmaf(v7, l3, gB))))
      if nTok == 4'i32:
        dotLo2(lb0, ga0, gb0); dotLo2(lb1, ga1, gb1); dotLo2(lb2, ga2, gb2); dotLo2(lb3, ga3, gb3)
      else:
        dotLo2(lb0, ga0, gb0)
        if nTok > 1'i32: dotLo2(lb1, ga1, gb1)
        if nTok > 2'i32: dotLo2(lb2, ga2, gb2)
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
      template dotHi2(lb: cint, gA, gB: var cfloat) =
        block:
          var l0, l1, l2, l3: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr loArr[lb + 32'i32], l0, l1, l2, l3)
          else:
            l0 = loArr[lb + 32'i32]; l1 = loArr[lb + 33'i32]; l2 = loArr[lb + 34'i32]; l3 = loArr[lb + 35'i32]
          gA = hippoFmaf(w0, l0, hippoFmaf(w1, l1, hippoFmaf(w2, l2, hippoFmaf(w3, l3, gA))))
          gB = hippoFmaf(v0, l0, hippoFmaf(v1, l1, hippoFmaf(v2, l2, hippoFmaf(v3, l3, gB))))
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr loArr[lb + 36'i32], l0, l1, l2, l3)
          else:
            l0 = loArr[lb + 36'i32]; l1 = loArr[lb + 37'i32]; l2 = loArr[lb + 38'i32]; l3 = loArr[lb + 39'i32]
          gA = hippoFmaf(w4, l0, hippoFmaf(w5, l1, hippoFmaf(w6, l2, hippoFmaf(w7, l3, gA))))
          gB = hippoFmaf(v4, l0, hippoFmaf(v5, l1, hippoFmaf(v6, l2, hippoFmaf(v7, l3, gB))))
      if nTok == 4'i32:
        dotHi2(lb0, ga0, gb0); dotHi2(lb1, ga1, gb1); dotHi2(lb2, ga2, gb2); dotHi2(lb3, ga3, gb3)
      else:
        dotHi2(lb0, ga0, gb0)
        if nTok > 1'i32: dotHi2(lb1, ga1, gb1)
        if nTok > 2'i32: dotHi2(lb2, ga2, gb2)
    let ra0 = hcUpWarpHalfReduceSum(ga0); let ra0b = hippoShflXor(ra0, 16'i32)
    let ra1 = if nTok > 1'i32: hcUpWarpHalfReduceSum(ga1) else: 0.0'f32
    let ra1b = if nTok > 1'i32: hippoShflXor(ra1, 16'i32) else: 0.0'f32
    let ra2 = if nTok > 2'i32: hcUpWarpHalfReduceSum(ga2) else: 0.0'f32
    let ra2b = if nTok > 2'i32: hippoShflXor(ra2, 16'i32) else: 0.0'f32
    let ra3 = if nTok > 3'i32: hcUpWarpHalfReduceSum(ga3) else: 0.0'f32
    let ra3b = if nTok > 3'i32: hippoShflXor(ra3, 16'i32) else: 0.0'f32
    var accLane = 0.0'f32
    if lane < nTok:
      let g0 = if lane == 0'i32: ra0 elif lane == 1'i32: ra1 elif lane == 2'i32: ra2 else: ra3
      let g1 = if lane == 0'i32: ra0b elif lane == 1'i32: ra1b elif lane == 2'i32: ra2b else: ra3b
      let tb = (tokBase + lane) * 4'i32 * nEmb + d
      accLane = x[tb] / (1.0'f32 + hippoExpf(-g0)) + x[tb + nEmb] / (1.0'f32 + hippoExpf(-g1))
    let rb0 = hcUpWarpHalfReduceSum(gb0); let rb0b = hippoShflXor(rb0, 16'i32)
    let rb1 = if nTok > 1'i32: hcUpWarpHalfReduceSum(gb1) else: 0.0'f32
    let rb1b = if nTok > 1'i32: hippoShflXor(rb1, 16'i32) else: 0.0'f32
    let rb2 = if nTok > 2'i32: hcUpWarpHalfReduceSum(gb2) else: 0.0'f32
    let rb2b = if nTok > 2'i32: hippoShflXor(rb2, 16'i32) else: 0.0'f32
    let rb3 = if nTok > 3'i32: hcUpWarpHalfReduceSum(gb3) else: 0.0'f32
    let rb3b = if nTok > 3'i32: hippoShflXor(rb3, 16'i32) else: 0.0'f32
    if lane < nTok:
      let g2 = if lane == 0'i32: rb0 elif lane == 1'i32: rb1 elif lane == 2'i32: rb2 else: rb3
      let g3 = if lane == 0'i32: rb0b elif lane == 1'i32: rb1b elif lane == 2'i32: rb2b else: rb3b
      let tb = (tokBase + lane) * 4'i32 * nEmb + d
      accLane = accLane + x[tb + 2'i32 * nEmb] / (1.0'f32 + hippoExpf(-g2)) +
                          x[tb + 3'i32 * nEmb] / (1.0'f32 + hippoExpf(-g3))
      cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + lane) * nEmb + d] = accLane * invHc

  proc hcUpGatedMeanQ6KTile4Ovl4StrKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                          nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Opt #67: Zero-LDS 64T 4-stream overlapped Q6_K HC up-projection Tile4 (hc == 4, hcLowRank == 256).
    let tid = cint(threadIdx.x)
    let nWarps = cint(blockDim.x) shr 5'i32
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let d = cint(blockIdx.x) * nWarps + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    let strPar = lane shr 4'i32
    let half = (lane shr 3'i32) and 1'i32
    let sub = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let xb = half * 128'i32 + lOff
    let bsA = int64(strPar * nEmb + d) * 210'i64
    let bsB = int64((2'i32 + strPar) * nEmb + d) * 210'i64
    let ql0A = hippoLoadU32(addr w[bsA + int64(half * 64'i32 + lOff)])
    let ql1A = hippoLoadU32(addr w[bsA + int64(half * 64'i32 + 32'i32 + lOff)])
    let qhA = hippoLoadU32(addr w[bsA + 128'i64 + int64(half * 32'i32 + lOff)])
    let ql0B = hippoLoadU32(addr w[bsB + int64(half * 64'i32 + lOff)])
    let ql1B = hippoLoadU32(addr w[bsB + int64(half * 64'i32 + 32'i32 + lOff)])
    let qhB = hippoLoadU32(addr w[bsB + 128'i64 + int64(half * 32'i32 + lOff)])
    # Avoid ptxas 12.9 sm_61 miscompilation folding bfi.b32(bfe(tid,3,1), bfe(tid,2,1), 3, 1) into BFE 0x202.
    let scOff = (if half != 0'i32: 200'i64 else: 192'i64) + int64(sub)
    let scBaseA = bsA + scOff
    let dA = hippoHalfToFloat(uint16(w[bsA + 208'i64]) or (uint16(w[bsA + 209'i64]) shl 8))
    let sA0 = dA * cfloat(cast[int8](w[scBaseA])); let sA1 = dA * cfloat(cast[int8](w[scBaseA + 2'i64]))
    let sA2 = dA * cfloat(cast[int8](w[scBaseA + 4'i64])); let sA3 = dA * cfloat(cast[int8](w[scBaseA + 6'i64]))
    let scBaseB = bsB + scOff
    let dB = hippoHalfToFloat(uint16(w[bsB + 208'i64]) or (uint16(w[bsB + 209'i64]) shl 8))
    let sB0 = dB * cfloat(cast[int8](w[scBaseB])); let sB1 = dB * cfloat(cast[int8](w[scBaseB + 2'i64]))
    let sB2 = dB * cfloat(cast[int8](w[scBaseB + 4'i64])); let sB3 = dB * cfloat(cast[int8](w[scBaseB + 6'i64]))
    let lb0 = (tokBase + 0'i32) * 256'i32 + xb
    let lb1 = (tokBase + 1'i32) * 256'i32 + xb
    let lb2 = (tokBase + 2'i32) * 256'i32 + xb
    let lb3 = (tokBase + 3'i32) * 256'i32 + xb
    template dotQ6T2(lb: cint, gA, gB: var cfloat) =
      block:
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[lb], x0, x1, x2, x3)
          hippoLoadF32x4(addr loArr[lb + 32'i32], x4, x5, x6, x7)
          hippoLoadF32x4(addr loArr[lb + 64'i32], x8, x9, x10, x11)
          hippoLoadF32x4(addr loArr[lb + 96'i32], x12, x13, x14, x15)
        else:
          x0 = loArr[lb]; x1 = loArr[lb + 1'i32]; x2 = loArr[lb + 2'i32]; x3 = loArr[lb + 3'i32]
          x4 = loArr[lb + 32'i32]; x5 = loArr[lb + 33'i32]; x6 = loArr[lb + 34'i32]; x7 = loArr[lb + 35'i32]
          x8 = loArr[lb + 64'i32]; x9 = loArr[lb + 65'i32]; x10 = loArr[lb + 66'i32]; x11 = loArr[lb + 67'i32]
          x12 = loArr[lb + 96'i32]; x13 = loArr[lb + 97'i32]; x14 = loArr[lb + 98'i32]; x15 = loArr[lb + 99'i32]
        template evalFrom(ql0w, ql1w, qhw: uint32, s0, s1, s2, s3: cfloat): cfloat =
          block:
            var sum0 = 0.0'f32; var sum1 = 0.0'f32; var sum2 = 0.0'f32; var sum3 = 0.0'f32
            template qa(sh: uint32, xa, xb2, xc, xd: cfloat) =
              let lb0b = (ql0w shr sh) and 0xFF'u32; let lb1b = (ql1w shr sh) and 0xFF'u32; let ah = (qhw shr sh) and 0xFF'u32
              sum0 = hippoFmaf(cfloat(cint((lb0b and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32), xa, sum0)
              sum1 = hippoFmaf(cfloat(cint((lb1b and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32), xb2, sum1)
              sum2 = hippoFmaf(cfloat(cint((lb0b shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32), xc, sum2)
              sum3 = hippoFmaf(cfloat(cint((lb1b shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32), xd, sum3)
            qa(0'u32, x0, x4, x8, x12); qa(8'u32, x1, x5, x9, x13)
            qa(16'u32, x2, x6, x10, x14); qa(24'u32, x3, x7, x11, x15)
            hippoFmaf(s0, sum0, hippoFmaf(s1, sum1, hippoFmaf(s2, sum2, s3 * sum3)))
        gA = evalFrom(ql0A, ql1A, qhA, sA0, sA1, sA2, sA3)
        gB = evalFrom(ql0B, ql1B, qhB, sB0, sB1, sB2, sB3)
    var ga0 = 0.0'f32; var ga1 = 0.0'f32; var ga2 = 0.0'f32; var ga3 = 0.0'f32
    var gb0 = 0.0'f32; var gb1 = 0.0'f32; var gb2 = 0.0'f32; var gb3 = 0.0'f32
    if nTok == 4'i32:
      dotQ6T2(lb0, ga0, gb0); dotQ6T2(lb1, ga1, gb1); dotQ6T2(lb2, ga2, gb2); dotQ6T2(lb3, ga3, gb3)
    else:
      dotQ6T2(lb0, ga0, gb0)
      if nTok > 1'i32: dotQ6T2(lb1, ga1, gb1)
      if nTok > 2'i32: dotQ6T2(lb2, ga2, gb2)
    let ra0 = hcUpWarpHalfReduceSum(ga0); let ra0b = hippoShflXor(ra0, 16'i32)
    let ra1 = if nTok > 1'i32: hcUpWarpHalfReduceSum(ga1) else: 0.0'f32
    let ra1b = if nTok > 1'i32: hippoShflXor(ra1, 16'i32) else: 0.0'f32
    let ra2 = if nTok > 2'i32: hcUpWarpHalfReduceSum(ga2) else: 0.0'f32
    let ra2b = if nTok > 2'i32: hippoShflXor(ra2, 16'i32) else: 0.0'f32
    let ra3 = if nTok > 3'i32: hcUpWarpHalfReduceSum(ga3) else: 0.0'f32
    let ra3b = if nTok > 3'i32: hippoShflXor(ra3, 16'i32) else: 0.0'f32
    var accLane = 0.0'f32
    if lane < nTok:
      let g0 = if lane == 0'i32: ra0 elif lane == 1'i32: ra1 elif lane == 2'i32: ra2 else: ra3
      let g1 = if lane == 0'i32: ra0b elif lane == 1'i32: ra1b elif lane == 2'i32: ra2b else: ra3b
      let tb = (tokBase + lane) * 4'i32 * nEmb + d
      accLane = x[tb] / (1.0'f32 + hippoExpf(-g0)) + x[tb + nEmb] / (1.0'f32 + hippoExpf(-g1))
    let rb0 = hcUpWarpHalfReduceSum(gb0); let rb0b = hippoShflXor(rb0, 16'i32)
    let rb1 = if nTok > 1'i32: hcUpWarpHalfReduceSum(gb1) else: 0.0'f32
    let rb1b = if nTok > 1'i32: hippoShflXor(rb1, 16'i32) else: 0.0'f32
    let rb2 = if nTok > 2'i32: hcUpWarpHalfReduceSum(gb2) else: 0.0'f32
    let rb2b = if nTok > 2'i32: hippoShflXor(rb2, 16'i32) else: 0.0'f32
    let rb3 = if nTok > 3'i32: hcUpWarpHalfReduceSum(gb3) else: 0.0'f32
    let rb3b = if nTok > 3'i32: hippoShflXor(rb3, 16'i32) else: 0.0'f32
    if lane < nTok:
      let g2 = if lane == 0'i32: rb0 elif lane == 1'i32: rb1 elif lane == 2'i32: rb2 else: rb3
      let g3 = if lane == 0'i32: rb0b elif lane == 1'i32: rb1b elif lane == 2'i32: rb2b else: rb3b
      let tb = (tokBase + lane) * 4'i32 * nEmb + d
      accLane = accLane + x[tb + 2'i32 * nEmb] / (1.0'f32 + hippoExpf(-g2)) +
                          x[tb + 3'i32 * nEmb] / (1.0'f32 + hippoExpf(-g3))
      cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + lane) * nEmb + d] = accLane * invHc

  proc hcUpGatedMeanQ8_0Tile4LdsKernel(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                                       hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Bank-conflict-free LDS + 8Blk Tile4 Q8_0 HC up-projection + sigmoid + mean for hcLowRank == 256.
    var sLo {.hippoShared.}: array[4 * 264, cfloat]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
    let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
    let loArr = cast[ptr UncheckedArray[cfloat]](lo)
    block:
      let tIdx = tid shr 6'i32
      let elemOff = (tid and 63'i32) * 4'i32
      if tIdx < nTok:
        let dstOff = tIdx * 264'i32 + elemOff + (elemOff shr 5'i32)
        var v0, v1, v2, v3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[(tokBase + tIdx) * 256'i32 + elemOff], v0, v1, v2, v3)
        else:
          let lb = (tokBase + tIdx) * 256'i32 + elemOff
          v0 = loArr[lb]; v1 = loArr[lb + 1'i32]; v2 = loArr[lb + 2'i32]; v3 = loArr[lb + 3'i32]
        sLo[dstOff + 0'i32] = v0
        sLo[dstOff + 1'i32] = v1
        sLo[dstOff + 2'i32] = v2
        sLo[dstOff + 3'i32] = v3
    hippoSyncthreads()
    let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if d >= nEmb:
      return
    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let x = cast[ptr UncheckedArray[cfloat]](xn)
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let xb = blkPar * 33'i32 + subOff

    var accLane = 0.0'f32
    var s = 0'i32
    while s < hc:
      let bs = int64(s * nEmb + d) * 8'i64 * 34'i64 + int64(blkPar) * 34'i64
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
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      template dotQ8S(tIdx: cint, gOut: var cfloat) =
        let lb = tIdx * 264'i32 + xb
        gOut = hippoFmaf(w0, sLo[lb], hippoFmaf(w1, sLo[lb + 1'i32], hippoFmaf(w2, sLo[lb + 2'i32],
               hippoFmaf(w3, sLo[lb + 3'i32], hippoFmaf(w4, sLo[lb + 4'i32], hippoFmaf(w5, sLo[lb + 5'i32],
               hippoFmaf(w6, sLo[lb + 6'i32], w7 * sLo[lb + 7'i32])))))))
      if nTok > 0'i32: dotQ8S(0'i32, g0)
      if nTok > 1'i32: dotQ8S(1'i32, g1)
      if nTok > 2'i32: dotQ8S(2'i32, g2)
      if nTok > 3'i32: dotQ8S(3'i32, g3)
      let gv0 = hcUpWarpReduceSumXor(g0)
      let gv1 = if nTok > 1'i32: hcUpWarpReduceSumXor(g1) else: 0.0'f32
      let gv2 = if nTok > 2'i32: hcUpWarpReduceSumXor(g2) else: 0.0'f32
      let gv3 = if nTok > 3'i32: hcUpWarpReduceSumXor(g3) else: 0.0'f32
      if lane < nTok:
        let gv = if lane == 0'i32: gv0 elif lane == 1'i32: gv1 elif lane == 2'i32: gv2 else: gv3
        accLane = accLane + x[((tokBase + lane) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv))
      s = s + 1'i32
    if lane < nTok:
      cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + lane) * nEmb + d] = accLane * invHc

  template hcUpStreamDotQ4K(w: ptr UncheckedArray[uint8], loArr: ptr UncheckedArray[cfloat],
                            rowIdx, hcLowRank, tokBase, nTok, lane: cint,
                            g0, g1, g2, g3: var cfloat) =
    let nBlocks = hcLowRank div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 144'i64
    let sub = lane shr 3'i32
    let subLane = lane and 7'i32
    let qOff = sub * 32'i32 + subLane * 4'i32
    let xOff = sub * 64'i32 + subLane * 4'i32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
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
      forHcTile4(nTok, g0, g1, g2, g3):
        let lb = (tokBase + t) * hcLowRank + xb
        var l0, l1, l2, l3, l4, l5, l6, l7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[lb], l0, l1, l2, l3)
          hippoLoadF32x4(addr loArr[lb + 32'i32], l4, l5, l6, l7)
        else:
          l0 = loArr[lb]; l1 = loArr[lb + 1'i32]; l2 = loArr[lb + 2'i32]; l3 = loArr[lb + 3'i32]
          l4 = loArr[lb + 32'i32]; l5 = loArr[lb + 33'i32]; l6 = loArr[lb + 34'i32]; l7 = loArr[lb + 35'i32]
        accVar = hippoFmaf(w0, l0, hippoFmaf(w1, l1, hippoFmaf(w2, l2,
                 hippoFmaf(w3, l3, hippoFmaf(w4, l4, hippoFmaf(w5, l5,
                 hippoFmaf(w6, l6, hippoFmaf(w7, l7, accVar))))))))
      blkIdx = blkIdx + 1'i32

  template hcUpStreamDotQ6K(w: ptr UncheckedArray[uint8], loArr: ptr UncheckedArray[cfloat],
                            rowIdx, hcLowRank, tokBase, nTok, lane: cint,
                            g0, g1, g2, g3: var cfloat) =
    let nBlocks = hcLowRank div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 210'i64
    let isOff = lane shr 4'i32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let bs = rowBase + int64(blkIdx) * 210'i64
      let eb = blkIdx * 256'i32
      let ql = cast[ptr UncheckedArray[uint8]](addr w[bs])
      let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 128'i64])
      let sc = cast[ptr UncheckedArray[int8]](addr w[bs + 192'i64])
      let dScale = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8))
      for h2 in 0'i32 .. 1'i32:
        let qlBase = h2 * 64'i32
        let qhBase = h2 * 32'i32
        let scBase = h2 * 8'i32
        let xBase = eb + h2 * 128'i32 + lane
        let ql0 = ql[qlBase + lane]
        let ql1 = ql[qlBase + 32'i32 + lane]
        let qhb = qh[qhBase + lane]
        let w1 = dScale * cfloat(sc[scBase + isOff]) *
                 cfloat(cint((ql0 and 0x0F'u8) or (((qhb shr 0'u8) and 3'u8) shl 4'u8)) - 32'i32)
        let w2 = dScale * cfloat(sc[scBase + isOff + 2'i32]) *
                 cfloat(cint((ql1 and 0x0F'u8) or (((qhb shr 2'u8) and 3'u8) shl 4'u8)) - 32'i32)
        let w3 = dScale * cfloat(sc[scBase + isOff + 4'i32]) *
                 cfloat(cint((ql0 shr 4'u8) or (((qhb shr 4'u8) and 3'u8) shl 4'u8)) - 32'i32)
        let w4 = dScale * cfloat(sc[scBase + isOff + 6'i32]) *
                 cfloat(cint((ql1 shr 4'u8) or (((qhb shr 6'u8) and 3'u8) shl 4'u8)) - 32'i32)
        forHcTile4(nTok, g0, g1, g2, g3):
          let lb = (tokBase + t) * hcLowRank + xBase
          accVar = hippoFmaf(w1, loArr[lb],
                   hippoFmaf(w2, loArr[lb + 32'i32],
                   hippoFmaf(w3, loArr[lb + 64'i32],
                   hippoFmaf(w4, loArr[lb + 96'i32], accVar))))
      blkIdx = blkIdx + 1'i32

  template hcUpStreamDotQ8_0(w: ptr UncheckedArray[uint8], loArr: ptr UncheckedArray[cfloat],
                             rowIdx, hcLowRank, tokBase, nTok, lane: cint,
                             g0, g1, g2, g3: var cfloat) =
    let nBlocks = hcLowRank div 32'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 34'i64
    let blkPar = lane shr 3'i32
    let subOff = (lane and 7'i32) * 4'i32
    let nQuads = nBlocks and (not 3'i32)
    var blkIdx = 0'i32
    while blkIdx < nQuads:
      let curBlk = blkIdx + blkPar
      let bs = rowBase + int64(curBlk) * 34'i64
      let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
      let q4 = hippoLoadU32(addr w[bs + 2'i64 + int64(subOff)])
      let w0 = dScale * cfloat(cast[int8](q4 and 0xFF'u32))
      let w1 = dScale * cfloat(cast[int8]((q4 shr 8'u32) and 0xFF'u32))
      let w2 = dScale * cfloat(cast[int8]((q4 shr 16'u32) and 0xFF'u32))
      let w3 = dScale * cfloat(cast[int8](q4 shr 24'u32))
      let xb = curBlk * 32'i32 + subOff
      forHcTile4(nTok, g0, g1, g2, g3):
        let lb = (tokBase + t) * hcLowRank + xb
        var l0, l1, l2, l3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[lb], l0, l1, l2, l3)
        else:
          l0 = loArr[lb]; l1 = loArr[lb + 1'i32]; l2 = loArr[lb + 2'i32]; l3 = loArr[lb + 3'i32]
        accVar = hippoFmaf(w0, l0, hippoFmaf(w1, l1,
                 hippoFmaf(w2, l2, hippoFmaf(w3, l3, accVar))))
      blkIdx = blkIdx + 4'i32

  template defineHcUpGatedMeanQuantKernel(procName: untyped, streamDot: untyped) =
    proc procName(mixedOut, xn, lo: ptr cfloat, wUpData: ptr uint8,
                  hc, nEmb, hcLowRank, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Zero-LDS fused quantized HC wUp*lo + sigmoid gate + stream mean (L1-direct lo, TileT=4).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let tokBase = cint(blockIdx.y) * HcPrefillTileT.cint
      let nTok = min(HcPrefillTileT.cint, seqLen - tokBase)
      let d = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
      if d >= nEmb:
        return
      let loArr = cast[ptr UncheckedArray[cfloat]](lo)
      let w = cast[ptr UncheckedArray[uint8]](wUpData)
      let x = cast[ptr UncheckedArray[cfloat]](xn)
      var s0 = 0.0'f32; var s1 = 0.0'f32; var s2 = 0.0'f32; var s3 = 0.0'f32
      var s = 0'i32
      while s < hc:
        var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
        streamDot(w, loArr, s * nEmb + d, hcLowRank, tokBase, nTok, lane, g0, g1, g2, g3)
        let gv0 = warpReduceSum(g0)
        let gv1 = warpReduceSum(g1)
        let gv2 = warpReduceSum(g2)
        let gv3 = warpReduceSum(g3)
        if lane == 0'i32:
          if nTok > 0'i32: s0 = s0 + x[((tokBase + 0'i32) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv0))
          if nTok > 1'i32: s1 = s1 + x[((tokBase + 1'i32) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv1))
          if nTok > 2'i32: s2 = s2 + x[((tokBase + 2'i32) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv2))
          if nTok > 3'i32: s3 = s3 + x[((tokBase + 3'i32) * hc + s) * nEmb + d] / (1.0'f32 + hippoExpf(-gv3))
        s = s + 1'i32
      if lane == 0'i32:
        if nTok > 0'i32: cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + 0'i32) * nEmb + d] = s0 * invHc
        if nTok > 1'i32: cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + 1'i32) * nEmb + d] = s1 * invHc
        if nTok > 2'i32: cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + 2'i32) * nEmb + d] = s2 * invHc
        if nTok > 3'i32: cast[ptr UncheckedArray[cfloat]](mixedOut)[(tokBase + 3'i32) * nEmb + d] = s3 * invHc

  template hcUpStreamDotQ5K(w: ptr UncheckedArray[uint8], loArr: ptr UncheckedArray[cfloat],
                            rowIdx, hcLowRank, tokBase, nTok, lane: cint,
                            g0, g1, g2, g3: var cfloat) =
    let nBlocks = hcLowRank div 256'i32
    let rowBase = int64(rowIdx) * int64(nBlocks) * 176'i64
    let sub = lane shr 3'i32
    let subLane = lane and 7'i32
    let qOff = sub * 32'i32 + subLane * 4'i32
    let hOff = subLane * 4'i32
    let xOff = sub * 64'i32 + subLane * 4'i32
    let shLo = uint32(sub * 2'i32)
    let shHi = shLo + 1'u32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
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
      let b0 = q4 and 0xFF'u32; let h0 = qh4 and 0xFF'u32
      let b1 = (q4 shr 8'u32) and 0xFF'u32; let h1 = (qh4 shr 8'u32) and 0xFF'u32
      let b2 = (q4 shr 16'u32) and 0xFF'u32; let h2 = (qh4 shr 16'u32) and 0xFF'u32
      let b3 = q4 shr 24'u32; let h3 = qh4 shr 24'u32
      let w0 = hippoFmaf(d0, cfloat((b0 and 0x0F'u32) or (((h0 shr shLo) and 1'u32) shl 4'u32)), -m0)
      let w1 = hippoFmaf(d0, cfloat((b1 and 0x0F'u32) or (((h1 shr shLo) and 1'u32) shl 4'u32)), -m0)
      let w2 = hippoFmaf(d0, cfloat((b2 and 0x0F'u32) or (((h2 shr shLo) and 1'u32) shl 4'u32)), -m0)
      let w3 = hippoFmaf(d0, cfloat((b3 and 0x0F'u32) or (((h3 shr shLo) and 1'u32) shl 4'u32)), -m0)
      let w4 = hippoFmaf(d1, cfloat((b0 shr 4'u32) or (((h0 shr shHi) and 1'u32) shl 4'u32)), -m1)
      let w5 = hippoFmaf(d1, cfloat((b1 shr 4'u32) or (((h1 shr shHi) and 1'u32) shl 4'u32)), -m1)
      let w6 = hippoFmaf(d1, cfloat((b2 shr 4'u32) or (((h2 shr shHi) and 1'u32) shl 4'u32)), -m1)
      let w7 = hippoFmaf(d1, cfloat((b3 shr 4'u32) or (((h3 shr shHi) and 1'u32) shl 4'u32)), -m1)
      forHcTile4(nTok, g0, g1, g2, g3):
        let lb = (tokBase + t) * hcLowRank + xb
        var l0, l1, l2, l3, l4, l5, l6, l7: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr loArr[lb], l0, l1, l2, l3)
          hippoLoadF32x4(addr loArr[lb + 32'i32], l4, l5, l6, l7)
        else:
          l0 = loArr[lb]; l1 = loArr[lb + 1'i32]; l2 = loArr[lb + 2'i32]; l3 = loArr[lb + 3'i32]
          l4 = loArr[lb + 32'i32]; l5 = loArr[lb + 33'i32]; l6 = loArr[lb + 34'i32]; l7 = loArr[lb + 35'i32]
        accVar = hippoFmaf(w0, l0, hippoFmaf(w1, l1, hippoFmaf(w2, l2,
                 hippoFmaf(w3, l3, hippoFmaf(w4, l4, hippoFmaf(w5, l5,
                 hippoFmaf(w6, l6, hippoFmaf(w7, l7, accVar))))))))
      blkIdx = blkIdx + 1'i32

  defineHcUpGatedMeanQuantKernel(hcUpGatedMeanQ4KKernel, hcUpStreamDotQ4K)
  defineHcUpGatedMeanQuantKernel(hcUpGatedMeanQ5KKernel, hcUpStreamDotQ5K)
  defineHcUpGatedMeanQuantKernel(hcUpGatedMeanQ6KKernel, hcUpStreamDotQ6K)
  defineHcUpGatedMeanQuantKernel(hcUpGatedMeanQ8_0Kernel, hcUpStreamDotQ8_0)

proc gpuHcDownInjectSiluQuant*(loOut, injectOut, xn, wDownData, wInjData: pointer,
                               qDownType, qInjType: int32,
                               hcDim, hcLowRank, hc, seqLen: int,
                               wantInject, separateInj: bool,
                               stream: HippoStream,
                               xnIsFp16 = false): bool =
  ## Launch fused quantized HC down+inject+scale+SiLU kernel when supported, returning false otherwise.
  when HippoWarpSize >= 32:
    if seqLen > 8 or (hcDim and 255) != 0:
      return false
    let nRows = if wantInject: hcLowRank + hc else: hcLowRank
    let blk = newDim3(GpuBlockSize.uint32)
    var lp = loOut; var ip = injectOut; var xp = xn
    var wd = wDownData; var wi = wInjData
    var hd = hcDim.cint; var lr = hcLowRank.cint; var c = hc.cint; var sl = seqLen.cint
    var invHc = cfloat(1.0 / float(hc))
    var sep = if separateInj: 1'i32 else: 0'i32
    let effInjType = if separateInj and wantInject: qInjType else: qDownType
    let can2Row = (hcLowRank and 1) == 0 and nRows >= 2
    var nr = nRows.cint
    if xnIsFp16:
      when HasWmma16 and declared(wmmaFdot2Dev):
        if gpuSupportsWmma16() and seqLen >= 2 and seqLen <= 4:
          let grid1 = newDim3(nRows.uint32, 1'u32)
          let blk4W = newDim3(128'u32)
          if qDownType == GgmlTypeQ4_K and effInjType == GgmlTypeQ4_K:
            hippoLaunchKernel(hcDownInjectQ4K_Q4K_1Row4WF16, gridDim = grid1, blockDim = blk4W, stream = stream,
                              args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, nr, sl, invHc, sep))
            return true
          if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ4_K:
            hippoLaunchKernel(hcDownInjectQ6K_Q4K_1Row4WF16, gridDim = grid1, blockDim = blk4W, stream = stream,
                              args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, nr, sl, invHc, sep))
            return true
          if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ6_K:
            hippoLaunchKernel(hcDownInjectQ6K_Q6K_1Row4WF16, gridDim = grid1, blockDim = blk4W, stream = stream,
                              args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, nr, sl, invHc, sep))
            return true
      return false
    if seqLen == 1:
      if qDownType == GgmlTypeQ4_K and effInjType == GgmlTypeQ4_K:
        let grid1 = newDim3(nRows.uint32)
        hippoLaunchKernel(hcDownInjectQ4K_Q4KDecode1Row128Ovl2, gridDim = grid1, blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, invHc, sep))
        return true
      if can2Row:
        let grid2 = newDim3(((nRows + 1) div 2).uint32)
        if qDownType == GgmlTypeQ5_K and effInjType == GgmlTypeQ5_K:
          hippoLaunchKernel(hcDownInjectQ5K_Q5KDecode2Row, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, nr, invHc, sep))
          return true
        if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ4_K:
          hippoLaunchKernel(hcDownInjectQ6K_Q4KDecode2Row, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, nr, invHc, sep))
          return true
        if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ6_K:
          hippoLaunchKernel(hcDownInjectQ6K_Q6KDecode2Row, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, nr, invHc, sep))
          return true
        if qDownType == GgmlTypeQ8_0 and effInjType == GgmlTypeQ8_0:
          hippoLaunchKernel(hcDownInjectQ8_0_Q8_0Decode2Row, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, nr, invHc, sep))
          return true
      let grid1 = newDim3(nRows.uint32)
      if qDownType == GgmlTypeQ4_K and effInjType == GgmlTypeQ4_K:
        hippoLaunchKernel(hcDownInjectQ4K_Q4KDecode, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, invHc, sep))
        return true
      if qDownType == GgmlTypeQ5_K and effInjType == GgmlTypeQ5_K:
        hippoLaunchKernel(hcDownInjectQ5K_Q5KDecode, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, invHc, sep))
        return true
      if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ4_K:
        hippoLaunchKernel(hcDownInjectQ6K_Q4KDecode, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, invHc, sep))
        return true
      if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ6_K:
        hippoLaunchKernel(hcDownInjectQ6K_Q6KDecode, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, invHc, sep))
        return true
      if qDownType == GgmlTypeQ8_0 and effInjType == GgmlTypeQ8_0:
        hippoLaunchKernel(hcDownInjectQ8_0_Q8_0Decode, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, invHc, sep))
        return true
    let yTiles = ((seqLen + HcPrefillTileT - 1) div HcPrefillTileT).uint32
    if can2Row:
      let grid2 = newDim3(((nRows + 1) div 2).uint32, yTiles)
      if qDownType == GgmlTypeQ4_K and effInjType == GgmlTypeQ4_K:
        hippoLaunchKernel(hcDownInjectQ4K_Q4K_2Row, gridDim = grid2, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, nr, sl, invHc, sep))
        return true
      if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ4_K:
        hippoLaunchKernel(hcDownInjectQ6K_Q4K_2Row, gridDim = grid2, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, nr, sl, invHc, sep))
        return true
      if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ6_K:
        hippoLaunchKernel(hcDownInjectQ6K_Q6K_2Row, gridDim = grid2, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, nr, sl, invHc, sep))
        return true
      if qDownType == GgmlTypeQ8_0 and effInjType == GgmlTypeQ8_0:
        hippoLaunchKernel(hcDownInjectQ8_0_Q8_0_2Row, gridDim = grid2, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, nr, sl, invHc, sep))
        return true
    let grid = newDim3(nRows.uint32, yTiles)
    if qDownType == GgmlTypeQ4_K and effInjType == GgmlTypeQ4_K:
      hippoLaunchKernel(hcDownInjectQ4K_Q4K, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, invHc, sep))
      return true
    if qDownType == GgmlTypeQ5_K and effInjType == GgmlTypeQ5_K:
      hippoLaunchKernel(hcDownInjectQ5K_Q5K, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, invHc, sep))
      return true
    if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ4_K:
      hippoLaunchKernel(hcDownInjectQ6K_Q4K, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, invHc, sep))
      return true
    if qDownType == GgmlTypeQ6_K and effInjType == GgmlTypeQ6_K:
      hippoLaunchKernel(hcDownInjectQ6K_Q6K, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, invHc, sep))
      return true
    if qDownType == GgmlTypeQ8_0 and effInjType == GgmlTypeQ8_0:
      hippoLaunchKernel(hcDownInjectQ8_0_Q8_0, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, invHc, sep))
      return true
  false

when HasWmma16:
  const HcUpStride256 = when HippoRuntime == "CUDA": 264 else: 260

  template defineHcUpGatedMeanWmma32Kernel(procName: untyped, loadWTile64: untyped) =
    proc procName(mixedOut, xnData, loData: ptr cfloat, wUpData: ptr uint8,
                  hc, nEmb, hcLowRank, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Fused WMMA 64x32 HC wUp + sigmoid*xn + stream mean (keeps all K<=256 lo in LDS across hc streams).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * HcUpStride256, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let dBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn32.cint
      let wLocalRow = tid shr 1'i32
      let wHalf = tid and 1'i32
      let dRow = dBase + wLocalRow

      let w = cast[ptr UncheckedArray[uint8]](wUpData)
      let lo = cast[ptr UncheckedArray[cfloat]](loData)
      let xn = cast[ptr UncheckedArray[cfloat]](xnData)
      let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)

      let xLocalTok = tid shr 2'i32
      let xLane = tid and 3'i32
      let gTok = tokBase + xLocalTok
      var kLoad = 0'i32
      while kLoad < hcLowRank:
        let col = kLoad + xLane * 16'i32
        let sxb = int(xLocalTok) * HcUpStride256 + int(col)
        if gTok < seqLen and col < hcLowRank:
          let src = gTok * hcLowRank + col
          wmmaUnroll4(q):
            var v0, v1, v2, v3: cfloat
            loadX4(lo, src + q * 4'i32, v0, v1, v2, v3)
            let d = sxb + int(q) * 4
            sX[d + 0] = hippoFloatToHalf(v0); sX[d + 1] = hippoFloatToHalf(v1)
            sX[d + 2] = hippoFloatToHalf(v2); sX[d + 3] = hippoFloatToHalf(v3)
        else:
          for j in 0 ..< 16: sX[sxb + j] = 0'u16
        kLoad = kLoad + 64'i32

      let bRowBase = int(warpN * 16'i32 + lane16) * HcUpStride256
      let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride64
      let a1RowBase = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride64

      let r0 = dBase + warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase = tokBase + warpN * 16'i32 + laneHi

      var sum0 {.noinit.}: array[8, cfloat]
      var sum1 {.noinit.}: array[8, cfloat]
      for i in 0 ..< 8:
        sum0[i] = 0.0'f32
        sum1[i] = 0.0'f32

      var c = 0'i32
      while c < hc:
        var c0 = hippoWmmaZeroF32()
        var c1 = hippoWmmaZeroF32()
        let gRow = c * nEmb + dRow
        var kBase = 0'i32
        while kBase < hcLowRank:
          if dRow < nEmb:
            loadWTile64(w, sW, gRow, wLocalRow, wHalf, hcLowRank, kBase)
          else:
            let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
            for j in 0 ..< 16:
              sW[dLo + j] = 0'u16
              sW[dLo + 32 + j] = 0'u16
          hippoSyncthreads()

          let bTile = int(warpN * 16'i32) * HcUpStride256
          let a0Tile = int(warpM * 32'i32) * WmmaStride64
          let a1Tile = int(warpM * 32'i32 + 16'i32) * WmmaStride64
          template stepK(kOff: static int) =
            var fragB {.noinit.}: HippoWmmaTileFrag
            var fragA0 {.noinit.}: HippoWmmaTileFrag
            var fragA1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fragB, addr sX[bTile + int(kBase) + kOff], HcUpStride256, lane16)
            wmmaLoadTile16(fragA0, addr sW[a0Tile + kOff], WmmaStride64, lane16)
            wmmaLoadTile16(fragA1, addr sW[a1Tile + kOff], WmmaStride64, lane16)
            c0 = wmmaMmaNative(fragB, fragA0, c0)
            c1 = wmmaMmaNative(fragB, fragA1, c1)
          stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()
          kBase = kBase + WmmaBk64.cint

        wmmaFinalizeAcc(c0); wmmaFinalizeAcc(c1)
        for i in 0 ..< 8:
          let outTok = tBase + cint(i * 2)
          if outTok < seqLen:
            let xBase = (outTok * hc + c) * nEmb
            if r0 < nEmb:
              let g = hippoWmmaGetF32(c0, i)
              sum0[i] = hippoFmaf(xn[xBase + r0], 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sum0[i])
            if r1 < nEmb:
              let g = hippoWmmaGetF32(c1, i)
              sum1[i] = hippoFmaf(xn[xBase + r1], 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sum1[i])
        c = c + 1'i32

      for i in 0 ..< 8:
        let outTok = tBase + cint(i * 2)
        if outTok < seqLen:
          let oBase = outTok * nEmb
          if r0 < nEmb: dst[oBase + r0] = sum0[i] * invHc
          if r1 < nEmb: dst[oBase + r1] = sum1[i] * invHc

  template defineHcUpGatedMeanWmma64Kernel(procName: untyped, loadWTile64: untyped,
                                           xnIsFp16: static bool = false) =
    proc procName(mixedOut, xnData, loData: ptr cfloat, xFp16Out: ptr uint16,
                  wUpData: ptr uint8,
                  hc, nEmb, hcLowRank, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Fused WMMA 64x64 HC wUp + sigmoid*xn + stream mean (FP32 or FP16 xn, optional FP16 mixedOut).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn64 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let dBase = cint(blockIdx.x) * WmmaBm.cint
      let tokBase = cint(blockIdx.y) * WmmaBn64.cint
      let wLocalRow = tid shr 1'i32
      let wHalf = tid and 1'i32
      let dRow = dBase + wLocalRow
      let xLocalTok = tid shr 1'i32
      let xHalf = tid and 1'i32
      let gTok = tokBase + xLocalTok

      let w = cast[ptr UncheckedArray[uint8]](wUpData)
      let lo = cast[ptr UncheckedArray[cfloat]](loData)
      when xnIsFp16:
        let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
        template loadXn(idx: cint): cfloat = hippoHalfToFloat(xn16[idx])
      else:
        let xn = cast[ptr UncheckedArray[cfloat]](xnData)
        template loadXn(idx: cint): cfloat = xn[idx]
      let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)

      let b0Tile = int(warpN * 32'i32) * WmmaStride64
      let b1Tile = int(warpN * 32'i32 + 16'i32) * WmmaStride64
      let a0Tile = int(warpM * 32'i32) * WmmaStride64
      let a1Tile = int(warpM * 32'i32 + 16'i32) * WmmaStride64

      let r0 = dBase + warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase0 = tokBase + warpN * 32'i32 + laneHi
      let tBase1 = tBase0 + 16'i32

      var sum00 {.noinit.}: array[8, cfloat]; var sum01 {.noinit.}: array[8, cfloat]
      var sum10 {.noinit.}: array[8, cfloat]; var sum11 {.noinit.}: array[8, cfloat]
      for i in 0 ..< 8:
        sum00[i] = 0.0'f32; sum01[i] = 0.0'f32; sum10[i] = 0.0'f32; sum11[i] = 0.0'f32

      var c = 0'i32
      while c < hc:
        var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
        var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
        let gRow = c * nEmb + dRow
        var kBase = 0'i32
        while kBase < hcLowRank:
          if dRow < nEmb:
            loadWTile64(w, sW, gRow, wLocalRow, wHalf, hcLowRank, kBase)
          else:
            let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
            for j in 0 ..< 16:
              sW[dLo + j] = 0'u16
              sW[dLo + 32 + j] = 0'u16
          let xDstBase = int(xLocalTok) * WmmaStride64 + int(xHalf) * 32
          if gTok < seqLen:
            let xSrc = gTok * hcLowRank + kBase + xHalf * 32'i32
            wmmaUnroll4(q):
              var x0, x1, x2, x3: cfloat
              loadX4(lo, xSrc + q * 4'i32, x0, x1, x2, x3)
              wmmaStoreHalf4U64(sX, xDstBase + int(q) * 4, x0, x1, x2, x3)
            wmmaUnroll4(q):
              var x0, x1, x2, x3: cfloat
              loadX4(lo, xSrc + (q + 4'i32) * 4'i32, x0, x1, x2, x3)
              wmmaStoreHalf4U64(sX, xDstBase + 16 + int(q) * 4, x0, x1, x2, x3)
          else:
            for q in 0 ..< 8: cast[ptr uint64](addr sX[xDstBase + q * 4])[] = 0'u64
          hippoSyncthreads()

          template stepK(kOff: static int) =
            var fragB0 {.noinit.}: HippoWmmaTileFrag
            var fragB1 {.noinit.}: HippoWmmaTileFrag
            var fragA0 {.noinit.}: HippoWmmaTileFrag
            var fragA1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fragB0, addr sX[b0Tile + kOff], WmmaStride64, lane16)
            wmmaLoadTile16(fragB1, addr sX[b1Tile + kOff], WmmaStride64, lane16)
            wmmaLoadTile16(fragA0, addr sW[a0Tile + kOff], WmmaStride64, lane16)
            wmmaLoadTile16(fragA1, addr sW[a1Tile + kOff], WmmaStride64, lane16)
            c00 = wmmaMmaNative(fragB0, fragA0, c00)
            c01 = wmmaMmaNative(fragB1, fragA0, c01)
            c10 = wmmaMmaNative(fragB0, fragA1, c10)
            c11 = wmmaMmaNative(fragB1, fragA1, c11)
          stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()
          kBase = kBase + WmmaBk64.cint

        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
        wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
        for i in 0 ..< 8:
          let tok0 = tBase0 + cint(i * 2)
          if tok0 < seqLen:
            let xBase0 = (tok0 * hc + c) * nEmb
            if r0 < nEmb:
              let g = hippoWmmaGetF32(c00, i)
              sum00[i] = hippoFmaf(loadXn(xBase0 + r0), 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sum00[i])
            if r1 < nEmb:
              let g = hippoWmmaGetF32(c10, i)
              sum10[i] = hippoFmaf(loadXn(xBase0 + r1), 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sum10[i])
          let tok1 = tBase1 + cint(i * 2)
          if tok1 < seqLen:
            let xBase1 = (tok1 * hc + c) * nEmb
            if r0 < nEmb:
              let g = hippoWmmaGetF32(c01, i)
              sum01[i] = hippoFmaf(loadXn(xBase1 + r0), 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sum01[i])
            if r1 < nEmb:
              let g = hippoWmmaGetF32(c11, i)
              sum11[i] = hippoFmaf(loadXn(xBase1 + r1), 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sum11[i])
        c = c + 1'i32

      let dst16 = cast[ptr UncheckedArray[uint16]](xFp16Out)
      for i in 0 ..< 8:
        let tok0 = tBase0 + cint(i * 2)
        if tok0 < seqLen:
          let oBase0 = tok0 * nEmb
          if r0 < nEmb:
            let v = sum00[i] * invHc
            if mixedOut != nil: dst[oBase0 + r0] = v
            if xFp16Out != nil: dst16[oBase0 + r0] = hippoFloatToHalf(v)
          if r1 < nEmb:
            let v = sum10[i] * invHc
            if mixedOut != nil: dst[oBase0 + r1] = v
            if xFp16Out != nil: dst16[oBase0 + r1] = hippoFloatToHalf(v)
        let tok1 = tBase1 + cint(i * 2)
        if tok1 < seqLen:
          let oBase1 = tok1 * nEmb
          if r0 < nEmb:
            let v = sum01[i] * invHc
            if mixedOut != nil: dst[oBase1 + r0] = v
            if xFp16Out != nil: dst16[oBase1 + r0] = hippoFloatToHalf(v)
          if r1 < nEmb:
            let v = sum11[i] * invHc
            if mixedOut != nil: dst[oBase1 + r1] = v
            if xFp16Out != nil: dst16[oBase1 + r1] = hippoFloatToHalf(v)

  when HippoRuntime == "CUDA":
    {.pragma: hippoGlobalLb256x2, exportc, codegenDecl: "__global__ __launch_bounds__(256, 2) $# $#$#".}
    {.pragma: hippoGlobalLb256x3, exportc, codegenDecl: "__global__ __launch_bounds__(256, 3) $# $#$#".}
  elif HippoRuntime == "HIP":
    {.pragma: hippoGlobalLb256x2, exportc, codegenDecl: "__global__ $# $#$#".}
    {.pragma: hippoGlobalLb256x3, exportc, codegenDecl: "__global__ $# $#$#".}
  else:
    {.pragma: hippoGlobalLb256x2.}
    {.pragma: hippoGlobalLb256x3.}

  {.push stackTrace: off, checks: off.}
  template defineHcUpGatedMeanWmma64x128Kernel(procName: untyped, loadWTile64_256: untyped,
                                               xnIsFp16: static bool = false) =
    proc procName(mixedOut, xnData, loData: ptr cfloat, xFp16Out: ptr uint16,
                  wUpData: ptr uint8,
                  hc, nEmb, hcLowRank, seqLen, loFp16Flag, mBlocks, nBlocks, groupN: cint,
                  invHc: cfloat) {.hippoGlobalLb256x2.} =
      ## Fused 256T WMMA 64x128 HC wUp + sigmoid*xn + stream mean (FP32/FP16 xn & lo, 2D L2 swizzle, optional FP16 mixedOut).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[128 * WmmaStride64, uint16]
      when HippoRuntime == "CUDA":
        var sSum1 {.hippoShared.}: array[16 * 256, cfloat]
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
      let dBase = mb * WmmaBm.cint
      let tokBase = nb * 128'i32
      let xRow0 = tid shr 2'i32
      let xQ = (tid and 3'i32) * 16'i32

      let w = cast[ptr UncheckedArray[uint8]](wUpData)
      let lo = cast[ptr UncheckedArray[cfloat]](loData)
      let lo16 = cast[ptr UncheckedArray[uint16]](loData)
      when xnIsFp16:
        let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
        template loadXn(idx: cint): cfloat = hippoHalfToFloat(xn16[idx])
      else:
        let xn = cast[ptr UncheckedArray[cfloat]](xnData)
        template loadXn(idx: cint): cfloat = xn[idx]
      let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)

      let b0RowBase = int(warpN * 32'i32 + lane16) * WmmaStride64
      let b1RowBase = int(warpN * 32'i32 + 16'i32 + lane16) * WmmaStride64
      let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride64
      let a1RowBase = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride64

      let r0 = dBase + warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase0 = tokBase + warpN * 32'i32 + laneHi
      let tBase1 = tBase0 + 16'i32

      var sum00 {.noinit.}: array[8, cfloat]
      var sum10 {.noinit.}: array[8, cfloat]
      when HippoRuntime != "CUDA":
        var sum01 {.noinit.}: array[8, cfloat]
        var sum11 {.noinit.}: array[8, cfloat]
      for i in 0 ..< 8:
        sum00[i] = 0.0'f32; sum10[i] = 0.0'f32
        when HippoRuntime != "CUDA":
          sum01[i] = 0.0'f32; sum11[i] = 0.0'f32

      var c = 0'i32
      while c < hc:
        var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
        var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
        var kBase = 0'i32
        while kBase < hcLowRank:
          loadWTile64_256(w, sW, c * nEmb + dBase, hcLowRank, (c + 1'i32) * nEmb, kBase, tid)
          template loadXPass(tOff: static cint) =
            block:
              let lt = xRow0 + tOff
              let gTok = tokBase + lt
              let dB = int(lt) * WmmaStride64 + int(xQ)
              if loFp16Flag != 0'i32:
                wmmaCopy32BToLdsDev(addr sX[dB], addr lo16[gTok * hcLowRank + kBase + xQ],
                                    if gTok < seqLen: 1'i32 else: 0'i32)
              elif gTok < seqLen:
                let xSrc = gTok * hcLowRank + kBase + xQ
                wmmaUnroll4(q):
                  var x0, x1, x2, x3: cfloat
                  loadX4(lo, xSrc + q * 4'i32, x0, x1, x2, x3)
                  wmmaStoreHalf4U64(sX, dB + int(q) * 4, x0, x1, x2, x3)
              else:
                for q in 0 ..< 4: cast[ptr uint64](addr sX[dB + q * 4])[] = 0'u64
          loadXPass(0'i32); loadXPass(64'i32)
          hippoSyncthreads()

          let b0Tile = int(warpN * 32'i32) * WmmaStride64
          let b1Tile = int(warpN * 32'i32 + 16'i32) * WmmaStride64
          let a0Tile = int(warpM * 32'i32) * WmmaStride64
          let a1Tile = int(warpM * 32'i32 + 16'i32) * WmmaStride64
          template stepK(kOff: static int) =
            var fragB0 {.noinit.}: HippoWmmaTileFrag
            var fragB1 {.noinit.}: HippoWmmaTileFrag
            var fragA {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fragB0, addr sX[b0Tile + kOff], WmmaStride64, lane16)
            wmmaLoadTile16(fragB1, addr sX[b1Tile + kOff], WmmaStride64, lane16)
            wmmaLoadTile16(fragA, addr sW[a0Tile + kOff], WmmaStride64, lane16)
            c00 = wmmaMmaNative(fragB0, fragA, c00)
            c01 = wmmaMmaNative(fragB1, fragA, c01)
            wmmaLoadTile16(fragA, addr sW[a1Tile + kOff], WmmaStride64, lane16)
            c10 = wmmaMmaNative(fragB0, fragA, c10)
            c11 = wmmaMmaNative(fragB1, fragA, c11)
          stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()
          kBase = kBase + WmmaBk64.cint

        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
        wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
        for i in 0 ..< 8:
          let tok0 = tBase0 + cint(i * 2)
          if tok0 < seqLen:
            let xBase0 = (tok0 * hc + c) * nEmb
            if r0 < nEmb:
              let g = hippoWmmaGetF32(c00, i)
              sum00[i] = hippoFmaf(loadXn(xBase0 + r0), 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sum00[i])
            if r1 < nEmb:
              let g = hippoWmmaGetF32(c10, i)
              sum10[i] = hippoFmaf(loadXn(xBase0 + r1), 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sum10[i])
          let tok1 = tBase1 + cint(i * 2)
          if tok1 < seqLen:
            let xBase1 = (tok1 * hc + c) * nEmb
            if r0 < nEmb:
              let g = hippoWmmaGetF32(c01, i)
              let prod = loadXn(xBase1 + r0) * (1.0'f32 / (1.0'f32 + hippoExpf(-g)))
              when HippoRuntime == "CUDA":
                let si = i * 256 + int(tid)
                sSum1[si] = if c == 0'i32: prod else: sSum1[si] + prod
              else:
                sum01[i] = sum01[i] + prod
            if r1 < nEmb:
              let g = hippoWmmaGetF32(c11, i)
              let prod = loadXn(xBase1 + r1) * (1.0'f32 / (1.0'f32 + hippoExpf(-g)))
              when HippoRuntime == "CUDA":
                let si = (8 + i) * 256 + int(tid)
                sSum1[si] = if c == 0'i32: prod else: sSum1[si] + prod
              else:
                sum11[i] = sum11[i] + prod
        c = c + 1'i32

      let dst16 = cast[ptr UncheckedArray[uint16]](xFp16Out)
      for i in 0 ..< 8:
        let tok0 = tBase0 + cint(i * 2)
        if tok0 < seqLen:
          let oBase0 = tok0 * nEmb
          if r0 < nEmb:
            let v = sum00[i] * invHc
            if mixedOut != nil: dst[oBase0 + r0] = v
            if xFp16Out != nil: dst16[oBase0 + r0] = hippoFloatToHalf(v)
          if r1 < nEmb:
            let v = sum10[i] * invHc
            if mixedOut != nil: dst[oBase0 + r1] = v
            if xFp16Out != nil: dst16[oBase0 + r1] = hippoFloatToHalf(v)
        let tok1 = tBase1 + cint(i * 2)
        if tok1 < seqLen:
          let oBase1 = tok1 * nEmb
          if r0 < nEmb:
            let s01 = when HippoRuntime == "CUDA": sSum1[i * 256 + int(tid)] else: sum01[i]
            let v = s01 * invHc
            if mixedOut != nil: dst[oBase1 + r0] = v
            if xFp16Out != nil: dst16[oBase1 + r0] = hippoFloatToHalf(v)
          if r1 < nEmb:
            let s11 = when HippoRuntime == "CUDA": sSum1[(8 + i) * 256 + int(tid)] else: sum11[i]
            let v = s11 * invHc
            if mixedOut != nil: dst[oBase1 + r1] = v
            if xFp16Out != nil: dst16[oBase1 + r1] = hippoFloatToHalf(v)

  defineHcUpGatedMeanWmma32Kernel(hcUpGatedMeanWmma32Q4KKernel, wmmaLoadTile64Q4K)
  defineHcUpGatedMeanWmma32Kernel(hcUpGatedMeanWmma32Q5KKernel, wmmaLoadTile64Q5K)
  defineHcUpGatedMeanWmma32Kernel(hcUpGatedMeanWmma32Q6KKernel, wmmaLoadTile64Q6K)
  defineHcUpGatedMeanWmma32Kernel(hcUpGatedMeanWmma32Q8_0Kernel, wmmaLoadTile64Q8_0)
  defineHcUpGatedMeanWmma64Kernel(hcUpGatedMeanWmma64Q4KKernel, wmmaLoadTile64Q4K, false)
  defineHcUpGatedMeanWmma64Kernel(hcUpGatedMeanWmma64Q5KKernel, wmmaLoadTile64Q5K, false)
  defineHcUpGatedMeanWmma64Kernel(hcUpGatedMeanWmma64Q6KKernel, wmmaLoadTile64Q6K, false)
  defineHcUpGatedMeanWmma64Kernel(hcUpGatedMeanWmma64Q8_0Kernel, wmmaLoadTile64Q8_0, false)
  defineHcUpGatedMeanWmma64Kernel(hcUpGatedMeanWmma64Q4KF16Kernel, wmmaLoadTile64Q4K, true)
  defineHcUpGatedMeanWmma64Kernel(hcUpGatedMeanWmma64Q5KF16Kernel, wmmaLoadTile64Q5K, true)
  defineHcUpGatedMeanWmma64Kernel(hcUpGatedMeanWmma64Q6KF16Kernel, wmmaLoadTile64Q6K, true)
  defineHcUpGatedMeanWmma64Kernel(hcUpGatedMeanWmma64Q8_0F16Kernel, wmmaLoadTile64Q8_0, true)
  proc hcUpGatedMeanWmma64x128Q4KF16Kernel(mixedOut, xnData, loData, xFp16Out: ptr cfloat,
                                           wUpData: ptr uint8,
                                           hc, nEmb, hcLowRank, seqLen, loFp16Flag, mBlocks, nBlocks, groupN: cint,
                                           invHc: cfloat) {.hippoGlobalLb256x2.} =
    ## Opt #93: Zero-spill 256T 64x128 Hoist-256 + PackHalf4 + Copy32B + fragA-reuse Q4_K HC Up (FP16 xn).
    var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[128 * WmmaStride64, uint16]
    when HippoRuntime == "CUDA":
      var sSum1 {.hippoShared.}: array[16 * 256, cfloat]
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
    let dBase = mb * WmmaBm.cint
    let tokBase = nb * 128'i32
    let wLr = tid shr 2'i32
    let wSub = tid and 3'i32
    let xRow0 = tid shr 2'i32
    let xQ = (tid and 3'i32) * 16'i32
    let dBaseX0 = int(xRow0) * WmmaStride64 + int(xQ)

    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let lo = cast[ptr UncheckedArray[cfloat]](loData)
    let lo16 = cast[ptr UncheckedArray[uint16]](loData)
    let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
    let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)
    let dst16 = cast[ptr UncheckedArray[uint16]](xFp16Out)

    let b0RowBase = int(warpN * 32'i32 + lane16) * WmmaStride64
    let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride64
    let r0 = dBase + warpM * 32'i32 + lane16
    let tBase0 = tokBase + warpN * 32'i32 + laneHi
    let nBlocksK = hcLowRank div 256'i32
    let rowStride = int64(nBlocksK) * 144'i64

    var sum00 = hippoWmmaZeroF32()
    var sum10 = hippoWmmaZeroF32()
    when HippoRuntime != "CUDA":
      var sum01 = hippoWmmaZeroF32()
      var sum11 = hippoWmmaZeroF32()

    var c = 0'i32
    while c < hc:
      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
      let gRow = c * nEmb + dBase + wLr
      let maxRow = (c + 1'i32) * nEmb
      var kBase = 0'i32
      while kBase < hcLowRank:
        let blk = kBase shr 8'i32
        let bs = int64(gRow) * rowStride + int64(blk) * 144'i64
        var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
        var dAll = 0.0'f32; var dMin = 0.0'f32
        var q0a = 0'u64; var q0b = 0'u64; var q1a = 0'u64; var q1b = 0'u64
        if gRow < maxRow:
          when declared(hippoLoadU64):
            let ha = hippoLoadU64Aligned(addr w[bs]); let hb = hippoLoadU64Aligned(addr w[bs + 8'i64])
            h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
            h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
            let qBase = bs + 16'i64 + int64(wSub * 8'i32)
            q0a = hippoLoadU64Aligned(addr w[qBase])
            q0b = hippoLoadU64Aligned(addr w[qBase + 32'i64])
            q1a = hippoLoadU64Aligned(addr w[qBase + 64'i64])
            q1b = hippoLoadU64Aligned(addr w[qBase + 96'i64])
          else:
            h0 = hippoLoadU32(addr w[bs]); h1 = hippoLoadU32(addr w[bs + 4'i64])
            h2 = hippoLoadU32(addr w[bs + 8'i64]); h3 = hippoLoadU32(addr w[bs + 12'i64])
          dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
          dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

        var sp = 0'i32
        while sp < 4'i32:
          let kCol = kBase + sp * 64'i32
          if gRow < maxRow:
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
            let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
            let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
            let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
            let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
            let dOff = int(wLr) * WmmaStride64 + int(wSub) * 8
            template u4(q4w: uint32, qOff: static int) =
              wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[dOff + qOff]),
                                      cast[ptr uint64](addr sW[dOff + 32 + qOff]))
            when declared(hippoLoadU64):
              let q64 = if sp == 0'i32: q0a elif sp == 1'i32: q0b elif sp == 2'i32: q1a else: q1b
              u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
              u4(uint32(q64 shr 32'u64), 4)
            else:
              let qb = bs + 16'i64 + int64(sp * 32'i32 + wSub * 8'i32)
              u4(hippoLoadU32(addr w[qb]), 0)
              u4(hippoLoadU32(addr w[qb + 4'i64]), 4)
          else:
            let dOff = int(wLr) * WmmaStride64 + int(wSub) * 8
            cast[ptr uint64](addr sW[dOff])[] = 0'u64; cast[ptr uint64](addr sW[dOff + 4])[] = 0'u64
            cast[ptr uint64](addr sW[dOff + 32])[] = 0'u64; cast[ptr uint64](addr sW[dOff + 36])[] = 0'u64

          if loFp16Flag != 0'i32:
            let gt0 = tokBase + xRow0
            wmmaCopy32BToLdsDev(addr sX[dBaseX0], addr lo16[gt0 * hcLowRank + kCol + xQ],
                                if gt0 < seqLen: 1'i32 else: 0'i32)
            let gt1 = gt0 + 64'i32
            wmmaCopy32BToLdsDev(addr sX[dBaseX0 + 64 * WmmaStride64], addr lo16[gt1 * hcLowRank + kCol + xQ],
                                if gt1 < seqLen: 1'i32 else: 0'i32)
          else:
            template loadLoF32(tOff: static cint, dOff: static int) =
              block:
                let gt = tokBase + xRow0 + tOff
                if gt < seqLen:
                  let xSrc = gt * hcLowRank + kCol + xQ
                  wmmaUnroll4(q):
                    var x0, x1, x2, x3: cfloat
                    loadX4(lo, xSrc + q * 4'i32, x0, x1, x2, x3)
                    wmmaStoreHalf4U64(sX, dBaseX0 + dOff + int(q) * 4, x0, x1, x2, x3)
                else:
                  for q in 0 ..< 4: cast[ptr uint64](addr sX[dBaseX0 + dOff + q * 4])[] = 0'u64
            loadLoF32(0'i32, 0); loadLoF32(64'i32, 64 * WmmaStride64)
          hippoSyncthreads()

          let b0Tile = int(warpN * 32'i32) * WmmaStride64
          let a0Tile = int(warpM * 32'i32) * WmmaStride64
          template stepK(kOff: static int) =
            var fragB0 {.noinit.}: HippoWmmaTileFrag
            var fragB1 {.noinit.}: HippoWmmaTileFrag
            var fragA {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fragB0, addr sX[b0Tile + kOff], WmmaStride64, lane16)
            wmmaLoadTile16(fragB1, addr sX[b0Tile + 16 * WmmaStride64 + kOff], WmmaStride64, lane16)
            wmmaLoadTile16(fragA, addr sW[a0Tile + kOff], WmmaStride64, lane16)
            c00 = wmmaMmaNative(fragB0, fragA, c00)
            c01 = wmmaMmaNative(fragB1, fragA, c01)
            wmmaLoadTile16(fragA, addr sW[a0Tile + 16 * WmmaStride64 + kOff], WmmaStride64, lane16)
            c10 = wmmaMmaNative(fragB0, fragA, c10)
            c11 = wmmaMmaNative(fragB1, fragA, c11)
          stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()
          sp = sp + 1'i32
        kBase = kBase + 256'i32

      wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
      wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
      let r1 = r0 + 16'i32
      let tBase1 = tBase0 + 16'i32
      for i in 0 ..< 8:
        let tok0 = tBase0 + cint(i * 2)
        if tok0 < seqLen:
          let xBase0 = (tok0 * hc + c) * nEmb
          if r0 < nEmb:
            let g = hippoWmmaGetF32(c00, i)
            hippoWmmaSetF32(sum00, i, hippoFmaf(hippoHalfToFloat(xn16[xBase0 + r0]), wmmaFastSigmoidDev(g), hippoWmmaGetF32(sum00, i)))
          if r1 < nEmb:
            let g = hippoWmmaGetF32(c10, i)
            hippoWmmaSetF32(sum10, i, hippoFmaf(hippoHalfToFloat(xn16[xBase0 + r1]), wmmaFastSigmoidDev(g), hippoWmmaGetF32(sum10, i)))
        let tok1 = tBase1 + cint(i * 2)
        if tok1 < seqLen:
          let xBase1 = (tok1 * hc + c) * nEmb
          if r0 < nEmb:
            let g = hippoWmmaGetF32(c01, i)
            let prod = hippoHalfToFloat(xn16[xBase1 + r0]) * wmmaFastSigmoidDev(g)
            when HippoRuntime == "CUDA":
              let si = i * 256 + int(tid)
              sSum1[si] = if c == 0'i32: prod else: sSum1[si] + prod
            else:
              hippoWmmaSetF32(sum01, i, hippoWmmaGetF32(sum01, i) + prod)
          if r1 < nEmb:
            let g = hippoWmmaGetF32(c11, i)
            let prod = hippoHalfToFloat(xn16[xBase1 + r1]) * wmmaFastSigmoidDev(g)
            when HippoRuntime == "CUDA":
              let si = (8 + i) * 256 + int(tid)
              sSum1[si] = if c == 0'i32: prod else: sSum1[si] + prod
            else:
              hippoWmmaSetF32(sum11, i, hippoWmmaGetF32(sum11, i) + prod)
      c = c + 1'i32

    let r1 = r0 + 16'i32
    let tBase1 = tBase0 + 16'i32
    for i in 0 ..< 8:
      let tok0 = tBase0 + cint(i * 2)
      if tok0 < seqLen:
        let oBase0 = tok0 * nEmb
        if r0 < nEmb:
          let v = hippoWmmaGetF32(sum00, i) * invHc
          if mixedOut != nil: dst[oBase0 + r0] = v
          if xFp16Out != nil: dst16[oBase0 + r0] = hippoFloatToHalf(v)
        if r1 < nEmb:
          let v = hippoWmmaGetF32(sum10, i) * invHc
          if mixedOut != nil: dst[oBase0 + r1] = v
          if xFp16Out != nil: dst16[oBase0 + r1] = hippoFloatToHalf(v)
      let tok1 = tBase1 + cint(i * 2)
      if tok1 < seqLen:
        let oBase1 = tok1 * nEmb
        if r0 < nEmb:
          let s01 = when HippoRuntime == "CUDA": sSum1[i * 256 + int(tid)] else: hippoWmmaGetF32(sum01, i)
          let v = s01 * invHc
          if mixedOut != nil: dst[oBase1 + r0] = v
          if xFp16Out != nil: dst16[oBase1 + r0] = hippoFloatToHalf(v)
        if r1 < nEmb:
          let s11 = when HippoRuntime == "CUDA": sSum1[(8 + i) * 256 + int(tid)] else: hippoWmmaGetF32(sum11, i)
          let v = s11 * invHc
          if mixedOut != nil: dst[oBase1 + r1] = v
          if xFp16Out != nil: dst16[oBase1 + r1] = hippoFloatToHalf(v)

  proc hcUpGatedMeanWmma64x128Q4KF16Fast256Kernel(mixedOut, xnData, loData, xFp16Out: ptr cfloat,
                                                  wUpData: ptr uint8,
                                                  nEmb, seqLen, mBlocks, nBlocks, groupN: cint,
                                                  invHc: cfloat) {.hippoGlobalLb256x2.} =
    ## Opt #101/#170/#204: Zero-spill hc=4, hcLowRank=256 FP16-lo/xn Q4_K HC Up with CUDA Swz64 LDSM (4 ldmatrix/stepK), 0-SHFL STS.32 epilogue, and 128-bit NT.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
    var sX {.hippoShared16.}: array[128 * Stride64, uint16]
    when HippoRuntime == "CUDA":
      var sAccUV {.hippoShared.}: array[16 * 256, cfloat]
    let sEp = cast[ptr UncheckedArray[uint16]](addr sX[0])

    var accS0, accS1, accS2, accS3, accS4, accS5, accS6, accS7: cfloat
    var accT0, accT1, accT2, accT3, accT4, accT5, accT6, accT7: cfloat
    accS0 = 0'f32; accS1 = 0'f32; accS2 = 0'f32; accS3 = 0'f32
    accS4 = 0'f32; accS5 = 0'f32; accS6 = 0'f32; accS7 = 0'f32
    accT0 = 0'f32; accT1 = 0'f32; accT2 = 0'f32; accT3 = 0'f32
    accT4 = 0'f32; accT5 = 0'f32; accT6 = 0'f32; accT7 = 0'f32
    when HippoRuntime != "CUDA":
      var accU0, accU1, accU2, accU3, accU4, accU5, accU6, accU7: cfloat
      var accV0, accV1, accV2, accV3, accV4, accV5, accV6, accV7: cfloat
      accU0 = 0'f32; accU1 = 0'f32; accU2 = 0'f32; accU3 = 0'f32
      accU4 = 0'f32; accU5 = 0'f32; accU6 = 0'f32; accU7 = 0'f32
      accV0 = 0'f32; accV1 = 0'f32; accV2 = 0'f32; accV3 = 0'f32
      accV4 = 0'f32; accV5 = 0'f32; accV6 = 0'f32; accV7 = 0'f32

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
    let dBase = mb * WmmaBm.cint
    let tokBase = nb * 128'i32

    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let lo16 = cast[ptr UncheckedArray[uint16]](loData)
    let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
    let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)
    let dst16 = cast[ptr UncheckedArray[uint16]](xFp16Out)
    let wLr = tid shr 2'i32
    let wSub = tid and 3'i32
    let swzW = when HippoRuntime == "CUDA": (wLr and 7'i32) shl 3'i32 else: 0'i32
    let dOffLo = wLr * Stride64.cint + ((wSub * 8'i32) xor swzW)
    let xQ = wSub * 16'i32
    let dBaseX0 = wLr * Stride64.cint + (xQ xor swzW)

    var c = 0'i32
    while c < 4'i32:
      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
      let bs = int64(c * nEmb + dBase + wLr) * 144'i64
      when declared(hippoLoadU64):
        let ha = hippoLoadU64Aligned(addr w[bs]); let hb = hippoLoadU64Aligned(addr w[bs + 8'i64])
      else:
        let ha = uint64(hippoLoadU32Aligned(addr w[bs])) or (uint64(hippoLoadU32Aligned(addr w[bs + 4'i64])) shl 32'u64)
        let hb = uint64(hippoLoadU32Aligned(addr w[bs + 8'i64])) or (uint64(hippoLoadU32Aligned(addr w[bs + 12'i64])) shl 32'u64)

      var sp = 0'i32
      while sp < 4'i32:
        let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
        let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
        let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
        let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
        let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
        let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
        let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
        let dOffHi = when HippoRuntime == "CUDA": dOffLo xor 32'i32 else: dOffLo + 32'i32
        template u4(q4w: uint32, qOff: static int) =
          wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2,
                                  cast[ptr uint64](addr sW[dOffLo + cint(qOff)]),
                                  cast[ptr uint64](addr sW[dOffHi + cint(qOff)]))
        let qb = bs + 16'i64 + int64(sp * 32'i32 + wSub * 8'i32)
        when declared(hippoLoadU64):
          let q64 = hippoLoadU64Aligned(addr w[qb])
          u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(q64 shr 32'u64), 4)
        else:
          u4(hippoLoadU32(addr w[qb]), 0)
          u4(hippoLoadU32(addr w[qb + 4'i64]), 4)
        let kCol = sp * 64'i32
        let gt0 = tokBase + wLr
        let gt1 = gt0 + 64'i32
        when HippoRuntime == "CUDA":
          let dBaseX0B = dBaseX0 xor 8'i32
          var xv {.noinit.}: WmmaX16Dev
          let ok0 = if gt0 < seqLen: 1'i32 else: 0'i32
          let ok1 = if gt1 < seqLen: 1'i32 else: 0'i32
          let p0 = gt0 * 256'i32 + kCol + xQ
          wmmaLoad16BOutDev(addr xv, addr lo16[p0], ok0)
          wmmaStore16BToLdsDev(addr sX[dBaseX0], addr xv)
          wmmaLoad16BOutDev(addr xv, addr lo16[p0 + 8'i32], ok0)
          wmmaStore16BToLdsDev(addr sX[dBaseX0B], addr xv)
          let p1 = gt1 * 256'i32 + kCol + xQ
          wmmaLoad16BOutDev(addr xv, addr lo16[p1], ok1)
          wmmaStore16BToLdsDev(addr sX[dBaseX0 + 64'i32 * Stride64.cint], addr xv)
          wmmaLoad16BOutDev(addr xv, addr lo16[p1 + 8'i32], ok1)
          wmmaStore16BToLdsDev(addr sX[dBaseX0B + 64'i32 * Stride64.cint], addr xv)
        else:
          wmmaCopy32BToLdsDev(addr sX[dBaseX0], addr lo16[gt0 * 256'i32 + kCol + xQ],
                              if gt0 < seqLen: 1'i32 else: 0'i32)
          wmmaCopy32BToLdsDev(addr sX[dBaseX0 + 64'i32 * Stride64.cint], addr lo16[gt1 * 256'i32 + kCol + xQ],
                              if gt1 < seqLen: 1'i32 else: 0'i32)
        hippoSyncthreads()

        let aRowOff0 = int(warpM * 32'i32)
        let bRowOff0 = int(warpN * 32'i32)
        when HippoRuntime != "CUDA":
          let b0TileBase = bRowOff0 * Stride64
          let a0TileBase = aRowOff0 * Stride64
        template stepK(kOff: static int) =
          block:
            var fragA0 {.noinit.}: HippoWmmaTileFrag
            var fragA1 {.noinit.}: HippoWmmaTileFrag
            var fragB {.noinit.}: HippoWmmaTileFrag
            when HippoRuntime == "CUDA":
              wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff0, kOff)
              wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, kOff)
              wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, kOff)
              c00 = wmmaMmaNative(fragB, fragA0, c00)
              c10 = wmmaMmaNative(fragB, fragA1, c10)
              wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff0 + 16, kOff)
              c01 = wmmaMmaNative(fragB, fragA0, c01)
              c11 = wmmaMmaNative(fragB, fragA1, c11)
            else:
              wmmaLoadTile16(fragB, addr sX[b0TileBase + kOff], Stride64, lane16)
              wmmaLoadTile16(fragA0, addr sW[a0TileBase + kOff], Stride64, lane16)
              c00 = wmmaMmaNative(fragB, fragA0, c00)
              wmmaLoadTile16(fragA1, addr sW[a0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
              c10 = wmmaMmaNative(fragB, fragA1, c10)
              wmmaLoadTile16(fragB, addr sX[b0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
              c01 = wmmaMmaNative(fragB, fragA0, c01)
              c11 = wmmaMmaNative(fragB, fragA1, c11)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        sp = sp + 1'i32

      when HippoRuntime == "CUDA":
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        let cBase0 = warpM * 32'i32 + t2
        let cBase1 = cBase0 + 16'i32
        let lt0 = warpN * 32'i32 + gE
        let lt1 = lt0 + 8'i32
        let lt2 = lt0 + 16'i32
        let lt3 = lt1 + 16'i32
        template stSig2(lt, cb: cint, v0, v1: cfloat) =
          cast[ptr uint32](addr sEp[int(lt) * Stride64 + int(cb)])[] =
            wmmaPackHalf2Dev(wmmaFastSigmoidDev(v0), wmmaFastSigmoidDev(v1))
        stSig2(lt0, cBase0, hippoWmmaGetF32(c00, 0), hippoWmmaGetF32(c00, 1))
        stSig2(lt0, cBase0 + 8'i32, hippoWmmaGetF32(c00, 4), hippoWmmaGetF32(c00, 5))
        stSig2(lt0, cBase1, hippoWmmaGetF32(c10, 0), hippoWmmaGetF32(c10, 1))
        stSig2(lt0, cBase1 + 8'i32, hippoWmmaGetF32(c10, 4), hippoWmmaGetF32(c10, 5))
        stSig2(lt1, cBase0, hippoWmmaGetF32(c00, 2), hippoWmmaGetF32(c00, 3))
        stSig2(lt1, cBase0 + 8'i32, hippoWmmaGetF32(c00, 6), hippoWmmaGetF32(c00, 7))
        stSig2(lt1, cBase1, hippoWmmaGetF32(c10, 2), hippoWmmaGetF32(c10, 3))
        stSig2(lt1, cBase1 + 8'i32, hippoWmmaGetF32(c10, 6), hippoWmmaGetF32(c10, 7))
        stSig2(lt2, cBase0, hippoWmmaGetF32(c01, 0), hippoWmmaGetF32(c01, 1))
        stSig2(lt2, cBase0 + 8'i32, hippoWmmaGetF32(c01, 4), hippoWmmaGetF32(c01, 5))
        stSig2(lt2, cBase1, hippoWmmaGetF32(c11, 0), hippoWmmaGetF32(c11, 1))
        stSig2(lt2, cBase1 + 8'i32, hippoWmmaGetF32(c11, 4), hippoWmmaGetF32(c11, 5))
        stSig2(lt3, cBase0, hippoWmmaGetF32(c01, 2), hippoWmmaGetF32(c01, 3))
        stSig2(lt3, cBase0 + 8'i32, hippoWmmaGetF32(c01, 6), hippoWmmaGetF32(c01, 7))
        stSig2(lt3, cBase1, hippoWmmaGetF32(c11, 2), hippoWmmaGetF32(c11, 3))
        stSig2(lt3, cBase1 + 8'i32, hippoWmmaGetF32(c11, 6), hippoWmmaGetF32(c11, 7))
      else:
        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
        wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
        let lc0 = int(warpM * 32'i32 + lane16)
        let ltBase = int(warpN * 32'i32 + laneHi)
        for i in 0 ..< 8:
          let lt0 = ltBase + i * 2
          let lt1 = lt0 + 16
          sEp[lt0 * Stride64 + lc0] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c00, i)))
          sEp[lt0 * Stride64 + lc0 + 16] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c10, i)))
          sEp[lt1 * Stride64 + lc0] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c01, i)))
          sEp[lt1 * Stride64 + lc0 + 16] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c11, i)))
      hippoSyncthreads()

      let epRow0 = tid shr 3'i32
      let epCol8 = (tid and 7'i32) * 8'i32
      template epPass(rOff: static int, a0, a1, a2, a3, a4, a5, a6, a7: var cfloat) =
        block:
          let lt = epRow0 + cint(rOff)
          let gt = tokBase + lt
          if gt < seqLen:
            var xTmp {.noinit.}: WmmaX16Dev
            wmmaLoad16BNtDev(addr xTmp, addr xn16[(gt * 4'i32 + c) * nEmb + dBase + epCol8])
            let xp = cast[ptr UncheckedArray[uint16]](addr xTmp)
            let epOff = int(lt) * Stride64 + int(epCol8)
            let g0 = cast[ptr uint64](addr sEp[epOff])[]
            let g1 = cast[ptr uint64](addr sEp[epOff + 4])[]
            a0 = hippoFmaf(hippoHalfToFloat(xp[0]), hippoHalfToFloat(uint16(g0 and 0xFFFF'u64)), a0)
            a1 = hippoFmaf(hippoHalfToFloat(xp[1]), hippoHalfToFloat(uint16((g0 shr 16'u64) and 0xFFFF'u64)), a1)
            a2 = hippoFmaf(hippoHalfToFloat(xp[2]), hippoHalfToFloat(uint16((g0 shr 32'u64) and 0xFFFF'u64)), a2)
            a3 = hippoFmaf(hippoHalfToFloat(xp[3]), hippoHalfToFloat(uint16(g0 shr 48'u64)), a3)
            a4 = hippoFmaf(hippoHalfToFloat(xp[4]), hippoHalfToFloat(uint16(g1 and 0xFFFF'u64)), a4)
            a5 = hippoFmaf(hippoHalfToFloat(xp[5]), hippoHalfToFloat(uint16((g1 shr 16'u64) and 0xFFFF'u64)), a5)
            a6 = hippoFmaf(hippoHalfToFloat(xp[6]), hippoHalfToFloat(uint16((g1 shr 32'u64) and 0xFFFF'u64)), a6)
            a7 = hippoFmaf(hippoHalfToFloat(xp[7]), hippoHalfToFloat(uint16(g1 shr 48'u64)), a7)
      epPass(0, accS0, accS1, accS2, accS3, accS4, accS5, accS6, accS7)
      epPass(32, accT0, accT1, accT2, accT3, accT4, accT5, accT6, accT7)
      when HippoRuntime == "CUDA":
        template epPassSmem(rOff: static int, sBase: static int) =
          block:
            let lt = epRow0 + cint(rOff)
            let gt = tokBase + lt
            if gt < seqLen:
              var xTmp {.noinit.}: WmmaX16Dev
              wmmaLoad16BNtDev(addr xTmp, addr xn16[(gt * 4'i32 + c) * nEmb + dBase + epCol8])
              let xp = cast[ptr UncheckedArray[uint16]](addr xTmp)
              let epOff = int(lt) * Stride64 + int(epCol8)
              let g0 = cast[ptr uint64](addr sEp[epOff])[]
              let g1 = cast[ptr uint64](addr sEp[epOff + 4])[]
              let tI = int(tid)
              template updS(k: static int, gWord: uint64, sh: static uint64) =
                let p = hippoHalfToFloat(xp[k]) * hippoHalfToFloat(uint16((gWord shr sh) and 0xFFFF'u64))
                let si = (sBase + k) * 256 + tI
                sAccUV[si] = if c == 0'i32: p else: sAccUV[si] + p
              updS(0, g0, 0'u64); updS(1, g0, 16'u64); updS(2, g0, 32'u64); updS(3, g0, 48'u64)
              updS(4, g1, 0'u64); updS(5, g1, 16'u64); updS(6, g1, 32'u64); updS(7, g1, 48'u64)
        epPassSmem(64, 0)
        epPassSmem(96, 8)
      else:
        epPass(64, accU0, accU1, accU2, accU3, accU4, accU5, accU6, accU7)
        epPass(96, accV0, accV1, accV2, accV3, accV4, accV5, accV6, accV7)
      if c < 3'i32:
        hippoSyncthreads()
      c = c + 1'i32

    let epRow0 = tid shr 3'i32
    let epCol8 = (tid and 7'i32) * 8'i32
    template stPass(rOff: static int, a0, a1, a2, a3, a4, a5, a6, a7: cfloat) =
      block:
        let gt = tokBase + epRow0 + cint(rOff)
        if gt < seqLen:
          let oIdx = gt * nEmb + dBase + epCol8
          if xFp16Out != nil:
            wmmaStore16BNtDev(addr dst16[oIdx],
                              wmmaPackHalf4Dev(a0 * invHc, a1 * invHc, a2 * invHc, a3 * invHc),
                              wmmaPackHalf4Dev(a4 * invHc, a5 * invHc, a6 * invHc, a7 * invHc))
          if mixedOut != nil:
            dst[oIdx + 0'i32] = a0 * invHc; dst[oIdx + 1'i32] = a1 * invHc
            dst[oIdx + 2'i32] = a2 * invHc; dst[oIdx + 3'i32] = a3 * invHc
            dst[oIdx + 4'i32] = a4 * invHc; dst[oIdx + 5'i32] = a5 * invHc
            dst[oIdx + 6'i32] = a6 * invHc; dst[oIdx + 7'i32] = a7 * invHc
    stPass(0, accS0, accS1, accS2, accS3, accS4, accS5, accS6, accS7)
    stPass(32, accT0, accT1, accT2, accT3, accT4, accT5, accT6, accT7)
    when HippoRuntime == "CUDA":
      let tI = int(tid)
      stPass(64, sAccUV[0 * 256 + tI], sAccUV[1 * 256 + tI], sAccUV[2 * 256 + tI], sAccUV[3 * 256 + tI],
                 sAccUV[4 * 256 + tI], sAccUV[5 * 256 + tI], sAccUV[6 * 256 + tI], sAccUV[7 * 256 + tI])
      stPass(96, sAccUV[8 * 256 + tI], sAccUV[9 * 256 + tI], sAccUV[10 * 256 + tI], sAccUV[11 * 256 + tI],
                 sAccUV[12 * 256 + tI], sAccUV[13 * 256 + tI], sAccUV[14 * 256 + tI], sAccUV[15 * 256 + tI])
    else:
      stPass(64, accU0, accU1, accU2, accU3, accU4, accU5, accU6, accU7)
      stPass(96, accV0, accV1, accV2, accV3, accV4, accV5, accV6, accV7)

  proc hcUpGatedMeanWmma64x128Q8_0F16Fast256Kernel(mixedOut, xnData, loData, xFp16Out: ptr cfloat,
                                                   wUpData: ptr uint8,
                                                   nEmb, seqLen, mBlocks, nBlocks, groupN: cint,
                                                   invHc: cfloat) {.hippoGlobalLb256x2.} =
    ## Opt #189: Zero-spill hc=4, hcLowRank=256 FP16-lo/xn Q8_0 HC Up with 4B-aligned loads, PipeX+Swz64, 0-shuffle CUDA sEp, and coalesced 128-bit NT.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
    var sX {.hippoShared16.}: array[128 * Stride64, uint16]
    when HippoRuntime == "CUDA":
      var sAccUV {.hippoShared.}: array[16 * 256, cfloat]
    let sEp = cast[ptr UncheckedArray[uint16]](addr sX[0])

    var accS0, accS1, accS2, accS3, accS4, accS5, accS6, accS7: cfloat
    var accT0, accT1, accT2, accT3, accT4, accT5, accT6, accT7: cfloat
    accS0 = 0'f32; accS1 = 0'f32; accS2 = 0'f32; accS3 = 0'f32
    accS4 = 0'f32; accS5 = 0'f32; accS6 = 0'f32; accS7 = 0'f32
    accT0 = 0'f32; accT1 = 0'f32; accT2 = 0'f32; accT3 = 0'f32
    accT4 = 0'f32; accT5 = 0'f32; accT6 = 0'f32; accT7 = 0'f32
    when HippoRuntime != "CUDA":
      var accU0, accU1, accU2, accU3, accU4, accU5, accU6, accU7: cfloat
      var accV0, accV1, accV2, accV3, accV4, accV5, accV6, accV7: cfloat
      accU0 = 0'f32; accU1 = 0'f32; accU2 = 0'f32; accU3 = 0'f32
      accU4 = 0'f32; accU5 = 0'f32; accU6 = 0'f32; accU7 = 0'f32
      accV0 = 0'f32; accV1 = 0'f32; accV2 = 0'f32; accV3 = 0'f32
      accV4 = 0'f32; accV5 = 0'f32; accV6 = 0'f32; accV7 = 0'f32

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
    let dBase = mb * WmmaBm.cint
    let tokBase = nb * 128'i32

    let w = cast[ptr UncheckedArray[uint8]](wUpData)
    let lo16 = cast[ptr UncheckedArray[uint16]](loData)
    let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
    let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)
    let dst16 = cast[ptr UncheckedArray[uint16]](xFp16Out)

    var c = 0'i32
    while c < 4'i32:
      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
      let wLr = tid shr 2'i32
      let wSub = tid and 3'i32
      let swzW = when HippoRuntime == "CUDA": (int(wLr) and 7) shl 3 else: 0
      let oLo = int(wLr) * Stride64 + ((int(wSub) * 8) xor swzW)
      let oHi = int(wLr) * Stride64 + ((int(wSub) * 8 + 32) xor swzW)
      let xQ = wSub * 16'i32
      let dBaseX0a = int(wLr) * Stride64 + (int(xQ) xor swzW)
      let dBaseX0b = int(wLr) * Stride64 + ((int(xQ) + 8) xor swzW)
      let gt0 = tokBase + wLr
      let gt1 = gt0 + 64'i32
      let okT0 = if gt0 < seqLen: 1'i32 else: 0'i32
      let okT1 = if gt1 < seqLen: 1'i32 else: 0'i32
      let rowBs = int64(c * nEmb + dBase + wLr) * 272'i64
      var pD01 = 0'u32
      var pQ0a = 0'u32; var pQ0b = 0'u32; var pQ1a = 0'u32; var pQ1b = 0'u32
      template prefetchHcUpQ8(bs0: int64) =
        let d0 = uint32(cast[ptr uint16](addr w[bs0])[])
        let d1 = uint32(cast[ptr uint16](addr w[bs0 + 34'i64])[])
        pD01 = d0 or (d1 shl 16'u32)
        let p0 = bs0 + int64(wSub * 8'i32)
        let a0 = hippoLoadU32Aligned(addr w[p0])
        let a1 = hippoLoadU32Aligned(addr w[p0 + 4'i64])
        let a2 = hippoLoadU32Aligned(addr w[p0 + 8'i64])
        pQ0a = (a0 shr 16'u32) or (a1 shl 16'u32)
        pQ0b = (a1 shr 16'u32) or (a2 shl 16'u32)
        let p1 = bs0 + 36'i64 + int64(wSub * 8'i32)
        pQ1a = hippoLoadU32Aligned(addr w[p1])
        pQ1b = hippoLoadU32Aligned(addr w[p1 + 4'i64])
      prefetchHcUpQ8(rowBs)

      var sp = 0'i32
      while sp < 4'i32:
        let kCol = sp * 64'i32
        var xv0 {.noinit.}: WmmaX32Dev
        var xv1 {.noinit.}: WmmaX32Dev
        wmmaLoad32BOutDev(addr xv0, addr lo16[gt0 * 256'i32 + kCol + xQ], okT0)
        wmmaLoad32BOutDev(addr xv1, addr lo16[gt1 * 256'i32 + kCol + xQ], okT1)

        let d0 = pD01 and 0xFFFF'u32
        let d1 = pD01 shr 16'u32
        let d0H2 = d0 or (d0 shl 16'u32)
        let d1H2 = d1 or (d1 shl 16'u32)
        cast[ptr uint64](addr sW[oLo])[] = wmmaUnpackQ8Half4U64Dev(pQ0a, d0H2)
        cast[ptr uint64](addr sW[oLo + 4])[] = wmmaUnpackQ8Half4U64Dev(pQ0b, d0H2)
        cast[ptr uint64](addr sW[oHi])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
        cast[ptr uint64](addr sW[oHi + 4])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)

        when HippoRuntime == "CUDA":
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a], addr sX[dBaseX0b], addr xv0)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 64 * Stride64], addr sX[dBaseX0b + 64 * Stride64], addr xv1)
        else:
          wmmaStore32BToLdsDev(addr sX[dBaseX0a], addr xv0)
          wmmaStore32BToLdsDev(addr sX[dBaseX0a + 64 * Stride64], addr xv1)
        hippoSyncthreads()

        let nxtSp = sp + 1'i32
        if nxtSp < 4'i32:
          prefetchHcUpQ8(rowBs + int64(nxtSp) * 68'i64)

        let a0RowOff = int(warpM * 32'i32)
        let b0RowOff = int(warpN * 32'i32)
        when HippoRuntime != "CUDA":
          let a0TileBase = a0RowOff * Stride64
          let b0TileBase = b0RowOff * Stride64
        template stepK(kOff: static int) =
          block:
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
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        sp = nxtSp

      when HippoRuntime == "CUDA":
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        template stEpTile(acc: untyped, ltBase, lcBase: cint) =
          block:
            let lt0 = ltBase + cg
            let lt1 = lt0 + 8'i32
            let sw = (int(lt0) and 7) shl 3
            let lcLo = int(lcBase + ct2)
            let lcHi = lcLo + 8
            cast[ptr uint32](addr sEp[int(lt0) * 64 + (lcLo xor sw)])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(acc, 0)),
                               wmmaFastSigmoidDev(hippoWmmaGetF32(acc, 1)))
            cast[ptr uint32](addr sEp[int(lt1) * 64 + (lcLo xor sw)])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(acc, 2)),
                               wmmaFastSigmoidDev(hippoWmmaGetF32(acc, 3)))
            cast[ptr uint32](addr sEp[int(lt0) * 64 + (lcHi xor sw)])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(acc, 4)),
                               wmmaFastSigmoidDev(hippoWmmaGetF32(acc, 5)))
            cast[ptr uint32](addr sEp[int(lt1) * 64 + (lcHi xor sw)])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(acc, 6)),
                               wmmaFastSigmoidDev(hippoWmmaGetF32(acc, 7)))
        stEpTile(c00, warpN * 32'i32, warpM * 32'i32)
        stEpTile(c01, warpN * 32'i32 + 16'i32, warpM * 32'i32)
        stEpTile(c10, warpN * 32'i32, warpM * 32'i32 + 16'i32)
        stEpTile(c11, warpN * 32'i32 + 16'i32, warpM * 32'i32 + 16'i32)
      else:
        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
        wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
        let lc0 = int(warpM * 32'i32 + lane16)
        let ltBase = int(warpN * 32'i32 + laneHi)
        for i in 0 ..< 8:
          let lt0 = ltBase + i * 2
          let lt1 = lt0 + 16
          sEp[lt0 * Stride64 + lc0] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c00, i)))
          sEp[lt0 * Stride64 + lc0 + 16] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c10, i)))
          sEp[lt1 * Stride64 + lc0] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c01, i)))
          sEp[lt1 * Stride64 + lc0 + 16] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c11, i)))
      hippoSyncthreads()

      let epRow0 = tid shr 3'i32
      let epCol8 = (tid and 7'i32) * 8'i32
      template epPass(rOff: static int, a0, a1, a2, a3, a4, a5, a6, a7: var cfloat) =
        block:
          let lt = epRow0 + cint(rOff)
          let gt = tokBase + lt
          if gt < seqLen:
            var xTmp {.noinit.}: WmmaX16Dev
            wmmaLoad16BNtDev(addr xTmp, addr xn16[(gt * 4'i32 + c) * nEmb + dBase + epCol8])
            let xp = cast[ptr UncheckedArray[uint16]](addr xTmp)
            let epCol = when HippoRuntime == "CUDA": int(epCol8) xor ((int(lt) and 7) shl 3) else: int(epCol8)
            let epOff = int(lt) * Stride64 + epCol
            let g0 = cast[ptr uint64](addr sEp[epOff])[]
            let g1 = cast[ptr uint64](addr sEp[epOff + 4])[]
            a0 = hippoFmaf(hippoHalfToFloat(xp[0]), hippoHalfToFloat(uint16(g0 and 0xFFFF'u64)), a0)
            a1 = hippoFmaf(hippoHalfToFloat(xp[1]), hippoHalfToFloat(uint16((g0 shr 16'u64) and 0xFFFF'u64)), a1)
            a2 = hippoFmaf(hippoHalfToFloat(xp[2]), hippoHalfToFloat(uint16((g0 shr 32'u64) and 0xFFFF'u64)), a2)
            a3 = hippoFmaf(hippoHalfToFloat(xp[3]), hippoHalfToFloat(uint16(g0 shr 48'u64)), a3)
            a4 = hippoFmaf(hippoHalfToFloat(xp[4]), hippoHalfToFloat(uint16(g1 and 0xFFFF'u64)), a4)
            a5 = hippoFmaf(hippoHalfToFloat(xp[5]), hippoHalfToFloat(uint16((g1 shr 16'u64) and 0xFFFF'u64)), a5)
            a6 = hippoFmaf(hippoHalfToFloat(xp[6]), hippoHalfToFloat(uint16((g1 shr 32'u64) and 0xFFFF'u64)), a6)
            a7 = hippoFmaf(hippoHalfToFloat(xp[7]), hippoHalfToFloat(uint16(g1 shr 48'u64)), a7)
      epPass(0, accS0, accS1, accS2, accS3, accS4, accS5, accS6, accS7)
      epPass(32, accT0, accT1, accT2, accT3, accT4, accT5, accT6, accT7)
      when HippoRuntime == "CUDA":
        template epPassSmem(rOff: static int, sBase: static int) =
          block:
            let lt = epRow0 + cint(rOff)
            let gt = tokBase + lt
            if gt < seqLen:
              var xTmp {.noinit.}: WmmaX16Dev
              wmmaLoad16BNtDev(addr xTmp, addr xn16[(gt * 4'i32 + c) * nEmb + dBase + epCol8])
              let xp = cast[ptr UncheckedArray[uint16]](addr xTmp)
              let epOff = int(lt) * Stride64 + (int(epCol8) xor ((int(lt) and 7) shl 3))
              let g0 = cast[ptr uint64](addr sEp[epOff])[]
              let g1 = cast[ptr uint64](addr sEp[epOff + 4])[]
              let tI = int(tid)
              template updS(k: static int, gWord: uint64, sh: static uint64) =
                let p = hippoHalfToFloat(xp[k]) * hippoHalfToFloat(uint16((gWord shr sh) and 0xFFFF'u64))
                let si = (sBase + k) * 256 + tI
                sAccUV[si] = if c == 0'i32: p else: sAccUV[si] + p
              updS(0, g0, 0'u64); updS(1, g0, 16'u64); updS(2, g0, 32'u64); updS(3, g0, 48'u64)
              updS(4, g1, 0'u64); updS(5, g1, 16'u64); updS(6, g1, 32'u64); updS(7, g1, 48'u64)
        epPassSmem(64, 0)
        epPassSmem(96, 8)
      else:
        epPass(64, accU0, accU1, accU2, accU3, accU4, accU5, accU6, accU7)
        epPass(96, accV0, accV1, accV2, accV3, accV4, accV5, accV6, accV7)
      if c < 3'i32:
        hippoSyncthreads()
      c = c + 1'i32

    let epRow0 = tid shr 3'i32
    let epCol8 = (tid and 7'i32) * 8'i32
    template stPass(rOff: static int, a0, a1, a2, a3, a4, a5, a6, a7: cfloat) =
      block:
        let gt = tokBase + epRow0 + cint(rOff)
        if gt < seqLen:
          let oIdx = gt * nEmb + dBase + epCol8
          if xFp16Out != nil:
            wmmaStore16BNtDev(addr dst16[oIdx],
                              wmmaPackHalf4Dev(a0 * invHc, a1 * invHc, a2 * invHc, a3 * invHc),
                              wmmaPackHalf4Dev(a4 * invHc, a5 * invHc, a6 * invHc, a7 * invHc))
          if mixedOut != nil:
            dst[oIdx + 0'i32] = a0 * invHc; dst[oIdx + 1'i32] = a1 * invHc
            dst[oIdx + 2'i32] = a2 * invHc; dst[oIdx + 3'i32] = a3 * invHc
            dst[oIdx + 4'i32] = a4 * invHc; dst[oIdx + 5'i32] = a5 * invHc
            dst[oIdx + 6'i32] = a6 * invHc; dst[oIdx + 7'i32] = a7 * invHc
    stPass(0, accS0, accS1, accS2, accS3, accS4, accS5, accS6, accS7)
    stPass(32, accT0, accT1, accT2, accT3, accT4, accT5, accT6, accT7)
    when HippoRuntime == "CUDA":
      let tI = int(tid)
      stPass(64, sAccUV[0 * 256 + tI], sAccUV[1 * 256 + tI], sAccUV[2 * 256 + tI], sAccUV[3 * 256 + tI],
                 sAccUV[4 * 256 + tI], sAccUV[5 * 256 + tI], sAccUV[6 * 256 + tI], sAccUV[7 * 256 + tI])
      stPass(96, sAccUV[8 * 256 + tI], sAccUV[9 * 256 + tI], sAccUV[10 * 256 + tI], sAccUV[11 * 256 + tI],
                 sAccUV[12 * 256 + tI], sAccUV[13 * 256 + tI], sAccUV[14 * 256 + tI], sAccUV[15 * 256 + tI])
    else:
      stPass(64, accU0, accU1, accU2, accU3, accU4, accU5, accU6, accU7)
      stPass(96, accV0, accV1, accV2, accV3, accV4, accV5, accV6, accV7)

  {.push stackTrace: off, checks: off.}
  template defineHcUpGatedMeanWmma16x64C4F16Kernel(procName: untyped, quantKind: static int) =
    proc procName(mixedOut, xnData, loData, xFp16Out: ptr cfloat,
                  wUpData: ptr uint8, nEmb, seqLen, loFp16Flag: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Opt #205: 128T (4 warps = 4 HC streams) 16x64 WMMA HC Up+Sigmoid+Mean for seqLen=33..127 (4x more blocks on 188-SM GPUs, 16KB smem, 5 barriers, 0 SHFL).
      const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
      var sW {.hippoShared16.}: array[4 * 16 * Stride64, uint16]
      var sX {.hippoShared16.}: array[64 * Stride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let dBase = cint(blockIdx.x) * 16'i32
      let tokBase = cint(blockIdx.y) * 64'i32
      let wLr = lane shr 1'i32
      let wHalf = lane and 1'i32
      let swzW = when HippoRuntime == "CUDA": (wLr and 7'i32) shl 3'i32 else: 0'i32
      let sWRowBase = warpId * 16'i32 * Stride64.cint + wLr * Stride64.cint
      let gRow = warpId * nEmb + dBase + wLr

      let w = cast[ptr UncheckedArray[uint8]](wUpData)
      let lo = cast[ptr UncheckedArray[cfloat]](loData)
      let lo16 = cast[ptr UncheckedArray[uint16]](loData)
      let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
      let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)
      let dst16 = cast[ptr UncheckedArray[uint16]](xFp16Out)

      let xRow = tid shr 1'i32
      let xHalf = tid and 1'i32
      let xColBase = xHalf * 32'i32
      let gTok = tokBase + xRow
      let okT = if gTok < seqLen: 1'i32 else: 0'i32
      let swzX = when HippoRuntime == "CUDA": (xRow and 7'i32) shl 3'i32 else: 0'i32

      var c0 = hippoWmmaZeroF32()
      var c1 = hippoWmmaZeroF32()
      var c2 = hippoWmmaZeroF32()
      var c3 = hippoWmmaZeroF32()

      when quantKind == 4:
        let bs = int64(gRow) * 144'i64
        when declared(hippoLoadU64):
          let ha = hippoLoadU64Aligned(addr w[bs]); let hb = hippoLoadU64Aligned(addr w[bs + 8'i64])
        else:
          let ha = uint64(hippoLoadU32Aligned(addr w[bs])) or (uint64(hippoLoadU32Aligned(addr w[bs + 4'i64])) shl 32'u64)
          let hb = uint64(hippoLoadU32Aligned(addr w[bs + 8'i64])) or (uint64(hippoLoadU32Aligned(addr w[bs + 12'i64])) shl 32'u64)
        let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
        let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
        let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
      elif quantKind == 6:
        let bs = int64(gRow) * 210'i64
        let dVal = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8'u16))
      else:
        let bsRow = int64(gRow) * 272'i64

      var sp = 0'i32
      while sp < 4'i32:
        when quantKind == 4:
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
          let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
          let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
          let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
          let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
          template unpackQ4Sub(j: static int) =
            block:
              let qSub = wHalf * 2'i32 + cint(j)
              let dLo = sWRowBase + ((qSub * 8'i32) xor swzW)
              let dHi = when HippoRuntime == "CUDA": dLo xor 32'i32 else: dLo + 32'i32
              let qb = bs + 16'i64 + int64(sp * 32'i32 + qSub * 8'i32)
              when declared(hippoLoadU64):
                let q64 = hippoLoadU64Aligned(addr w[qb])
                let q0 = uint32(q64 and 0xFFFFFFFF'u64); let q1 = uint32(q64 shr 32'u64)
              else:
                let q0 = hippoLoadU32(addr w[qb]); let q1 = hippoLoadU32(addr w[qb + 4'i64])
              wmmaUnpackQ4LoHi4U64Dev(q0, ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[dLo]), cast[ptr uint64](addr sW[dHi]))
              wmmaUnpackQ4LoHi4U64Dev(q1, ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[dLo + 4'i32]), cast[ptr uint64](addr sW[dHi + 4'i32]))
          unpackQ4Sub(0); unpackQ4Sub(1)
        elif quantKind == 6:
          let hIdx = sp shr 1'i32
          let spRel = sp and 1'i32
          let scOff = bs + 192'i64 + int64(hIdx * 8'i32)
          when declared(hippoLoadU64):
            let sc64 = hippoLoadU64(addr w[scOff])
          else:
            let sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
          let scSh = uint32(wHalf * 8'i32 + spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = qlSh
          let qhSh1 = qlSh + 2'u32
          template unpackQ6Sub(j: static int) =
            block:
              let qSub = wHalf * 2'i32 + cint(j)
              let dLo = sWRowBase + ((qSub * 8'i32) xor swzW)
              let dHi = when HippoRuntime == "CUDA": dLo xor 32'i32 else: dLo + 32'i32
              let qlOff = bs + int64(hIdx * 64'i32 + qSub * 8'i32)
              let qhOff = bs + 128'i64 + int64(hIdx * 32'i32 + qSub * 8'i32)
              when declared(hippoLoadU64):
                let ql0 = hippoLoadU64(addr w[qlOff])
                let ql1 = hippoLoadU64(addr w[qlOff + 32'i64])
                let qh = hippoLoadU64(addr w[qhOff])
              else:
                let ql0 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
                let ql1 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
                let qh = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
              cast[ptr uint64](addr sW[dLo])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0 and 0xFFFFFFFF'u64), uint32(qh and 0xFFFFFFFF'u64), qlSh, qhSh0, dAH2)
              cast[ptr uint64](addr sW[dHi])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1 and 0xFFFFFFFF'u64), uint32(qh and 0xFFFFFFFF'u64), qlSh, qhSh1, dBH2)
              cast[ptr uint64](addr sW[dLo + 4'i32])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0 shr 32'u64), uint32(qh shr 32'u64), qlSh, qhSh0, dAH2)
              cast[ptr uint64](addr sW[dHi + 4'i32])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1 shr 32'u64), uint32(qh shr 32'u64), qlSh, qhSh1, dBH2)
          unpackQ6Sub(0); unpackQ6Sub(1)
        else:
          let bs = bsRow + int64(sp) * 68'i64
          let d0 = uint32(cast[ptr uint16](addr w[bs])[])
          let d1 = uint32(cast[ptr uint16](addr w[bs + 34'i64])[])
          let d0H2 = d0 or (d0 shl 16'u32)
          let d1H2 = d1 or (d1 shl 16'u32)
          template unpackQ8Sub(j: static int) =
            block:
              let qSub = wHalf * 2'i32 + cint(j)
              let dLo = sWRowBase + ((qSub * 8'i32) xor swzW)
              let dHi = when HippoRuntime == "CUDA": dLo xor 32'i32 else: dLo + 32'i32
              let p0 = bs + int64(qSub * 8'i32)
              let a0 = hippoLoadU32Aligned(addr w[p0])
              let a1 = hippoLoadU32Aligned(addr w[p0 + 4'i64])
              let a2 = hippoLoadU32Aligned(addr w[p0 + 8'i64])
              let q0a = (a0 shr 16'u32) or (a1 shl 16'u32)
              let q0b = (a1 shr 16'u32) or (a2 shl 16'u32)
              let p1 = bs + 36'i64 + int64(qSub * 8'i32)
              let q1a = hippoLoadU32Aligned(addr w[p1])
              let q1b = hippoLoadU32Aligned(addr w[p1 + 4'i64])
              cast[ptr uint64](addr sW[dLo])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
              cast[ptr uint64](addr sW[dLo + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
              cast[ptr uint64](addr sW[dHi])[] = wmmaUnpackQ8Half4U64Dev(q1a, d1H2)
              cast[ptr uint64](addr sW[dHi + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q1b, d1H2)
          unpackQ8Sub(0); unpackQ8Sub(1)

        let kCol = sp * 64'i32
        template ldX8(j: static int) =
          block:
            let cOff = xColBase + cint(j * 8)
            let dOff = xRow * Stride64.cint + (cOff xor swzX)
            if loFp16Flag != 0'i32:
              when HippoRuntime == "CUDA":
                var xv {.noinit.}: WmmaX16Dev
                wmmaLoad16BOutDev(addr xv, addr lo16[gTok * 256'i32 + kCol + cOff], okT)
                wmmaStore16BToLdsDev(addr sX[dOff], addr xv)
              else:
                if okT != 0'i32:
                  let src = gTok * 256'i32 + kCol + cOff
                  cast[ptr uint64](addr sX[dOff])[] = cast[ptr uint64](addr lo16[src])[]
                  cast[ptr uint64](addr sX[dOff + 4'i32])[] = cast[ptr uint64](addr lo16[src + 4'i32])[]
                else:
                  cast[ptr uint64](addr sX[dOff])[] = 0'u64
                  cast[ptr uint64](addr sX[dOff + 4'i32])[] = 0'u64
            else:
              if okT != 0'i32:
                let src = gTok * 256'i32 + kCol + cOff
                var f0, f1, f2, f3: cfloat
                loadX4(lo, src, f0, f1, f2, f3)
                wmmaStoreHalf4U64(sX, int(dOff), f0, f1, f2, f3)
                loadX4(lo, src + 4'i32, f0, f1, f2, f3)
                wmmaStoreHalf4U64(sX, int(dOff) + 4, f0, f1, f2, f3)
              else:
                cast[ptr uint64](addr sX[dOff])[] = 0'u64
                cast[ptr uint64](addr sX[dOff + 4'i32])[] = 0'u64
        ldX8(0); ldX8(1); ldX8(2); ldX8(3)
        hippoSyncthreads()

        let wTileBase = int(warpId) * 16 * Stride64
        template stepK(ko: static int) =
          var fA {.noinit.}: HippoWmmaTileFrag
          var fB0 {.noinit.}: HippoWmmaTileFrag
          var fB1 {.noinit.}: HippoWmmaTileFrag
          when HippoRuntime == "CUDA":
            wmmaLoadTile16Swz64(fA, addr sW[wTileBase], 0, ko)
            wmmaLoadTile16Swz64(fB0, addr sX[0], 0, ko)
            wmmaLoadTile16Swz64(fB1, addr sX[0], 16, ko)
            c0 = wmmaMmaNative(fB0, fA, c0)
            c1 = wmmaMmaNative(fB1, fA, c1)
            wmmaLoadTile16Swz64(fB0, addr sX[0], 32, ko)
            wmmaLoadTile16Swz64(fB1, addr sX[0], 48, ko)
            c2 = wmmaMmaNative(fB0, fA, c2)
            c3 = wmmaMmaNative(fB1, fA, c3)
          else:
            let lane16 = lane and 15'i32
            wmmaLoadTile16(fA, addr sW[wTileBase + ko], Stride64, lane16)
            wmmaLoadTile16(fB0, addr sX[ko], Stride64, lane16)
            wmmaLoadTile16(fB1, addr sX[16 * Stride64 + ko], Stride64, lane16)
            c0 = wmmaMmaNative(fB0, fA, c0)
            c1 = wmmaMmaNative(fB1, fA, c1)
            wmmaLoadTile16(fB0, addr sX[32 * Stride64 + ko], Stride64, lane16)
            wmmaLoadTile16(fB1, addr sX[48 * Stride64 + ko], Stride64, lane16)
            c2 = wmmaMmaNative(fB0, fA, c2)
            c3 = wmmaMmaNative(fB1, fA, c3)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        sp = sp + 1'i32

      let sEp = cast[ptr UncheckedArray[uint16]](addr sW[0])
      let epCBase = int(warpId) * 64 * 16
      when HippoRuntime == "CUDA":
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        template stSigTile(cv: untyped, tOff: static int) =
          block:
            let lt0 = tOff + int(gE)
            let lt1 = lt0 + 8
            cast[ptr uint32](addr sEp[epCBase + lt0 * 16 + int(t2)])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 0)), wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 1)))
            cast[ptr uint32](addr sEp[epCBase + lt0 * 16 + int(t2) + 8])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 4)), wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 5)))
            cast[ptr uint32](addr sEp[epCBase + lt1 * 16 + int(t2)])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 2)), wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 3)))
            cast[ptr uint32](addr sEp[epCBase + lt1 * 16 + int(t2) + 8])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 6)), wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 7)))
        stSigTile(c0, 0); stSigTile(c1, 16); stSigTile(c2, 32); stSigTile(c3, 48)
      else:
        wmmaFinalizeAcc(c0); wmmaFinalizeAcc(c1); wmmaFinalizeAcc(c2); wmmaFinalizeAcc(c3)
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32
        for i in 0 ..< 8:
          let lt0 = int(laneHi) + i * 2
          sEp[epCBase + lt0 * 16 + int(lane16)] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c0, i)))
          sEp[epCBase + (lt0 + 16) * 16 + int(lane16)] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c1, i)))
          sEp[epCBase + (lt0 + 32) * 16 + int(lane16)] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c2, i)))
          sEp[epCBase + (lt0 + 48) * 16 + int(lane16)] = hippoFloatToHalf(wmmaFastSigmoidDev(hippoWmmaGetF32(c3, i)))
      hippoSyncthreads()

      let epRow = tid shr 1'i32
      let epCol = (tid and 1'i32) * 8'i32
      let gt = tokBase + epRow
      if gt < seqLen:
        var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
        var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
        var c = 0'i32
        while c < 4'i32:
          var xTmp {.noinit.}: WmmaX16Dev
          wmmaLoad16BNtDev(addr xTmp, addr xn16[(gt * 4'i32 + c) * nEmb + dBase + epCol])
          let xp = cast[ptr UncheckedArray[uint16]](addr xTmp)
          let epOff = (int(c) * 64 + int(epRow)) * 16 + int(epCol)
          let g0 = cast[ptr uint64](addr sEp[epOff])[]
          let g1 = cast[ptr uint64](addr sEp[epOff + 4])[]
          a0 = hippoFmaf(hippoHalfToFloat(xp[0]), hippoHalfToFloat(uint16(g0 and 0xFFFF'u64)), a0)
          a1 = hippoFmaf(hippoHalfToFloat(xp[1]), hippoHalfToFloat(uint16((g0 shr 16'u64) and 0xFFFF'u64)), a1)
          a2 = hippoFmaf(hippoHalfToFloat(xp[2]), hippoHalfToFloat(uint16((g0 shr 32'u64) and 0xFFFF'u64)), a2)
          a3 = hippoFmaf(hippoHalfToFloat(xp[3]), hippoHalfToFloat(uint16(g0 shr 48'u64)), a3)
          a4 = hippoFmaf(hippoHalfToFloat(xp[4]), hippoHalfToFloat(uint16(g1 and 0xFFFF'u64)), a4)
          a5 = hippoFmaf(hippoHalfToFloat(xp[5]), hippoHalfToFloat(uint16((g1 shr 16'u64) and 0xFFFF'u64)), a5)
          a6 = hippoFmaf(hippoHalfToFloat(xp[6]), hippoHalfToFloat(uint16((g1 shr 32'u64) and 0xFFFF'u64)), a6)
          a7 = hippoFmaf(hippoHalfToFloat(xp[7]), hippoHalfToFloat(uint16(g1 shr 48'u64)), a7)
          c = c + 1'i32
        a0 = a0 * invHc; a1 = a1 * invHc; a2 = a2 * invHc; a3 = a3 * invHc
        a4 = a4 * invHc; a5 = a5 * invHc; a6 = a6 * invHc; a7 = a7 * invHc
        let outBase = gt * nEmb + dBase + epCol
        if dst != nil:
          wmmaStoreF32x4Dev(addr dst[outBase], a0, a1, a2, a3)
          wmmaStoreF32x4Dev(addr dst[outBase + 4'i32], a4, a5, a6, a7)
        if dst16 != nil:
          wmmaStore16BNtDev(addr dst16[outBase],
                            wmmaPackHalf4Dev(a0, a1, a2, a3),
                            wmmaPackHalf4Dev(a4, a5, a6, a7))

  defineHcUpGatedMeanWmma16x64C4F16Kernel(hcUpGatedMeanWmma16x64C4Q4KF16Kernel, 4)
  defineHcUpGatedMeanWmma16x64C4F16Kernel(hcUpGatedMeanWmma16x64C4Q6KF16Kernel, 6)
  defineHcUpGatedMeanWmma16x64C4F16Kernel(hcUpGatedMeanWmma16x64C4Q8_0F16Kernel, 8)

  when HippoRuntime == "CUDA":
    template defineHcUpGatedMeanWmma16x16C4F16Kernel(procName: untyped, quantKind: static int) =
      proc procName(mixedOut, xnData, loData, xFp16Out: ptr cfloat,
                    wUpData: ptr uint8, nEmb, seqLen, loFp16Flag: cint,
                    invHc: cfloat) {.exportc, codegenDecl: "__global__ __launch_bounds__(128, 6) $# $#$#".} =
        ## Opt #209B: 128T (4 warps = 4 HC streams, 128 blocks vs 32 on 188-SM GPUs, 10KB smem, Swz64, 4T shfl Q8_0) 16x16 CUDA HC Up+Sigmoid+Mean for seqLen <= 16.
        const Stride64 = 64
        var sW {.hippoShared16.}: array[4 * 16 * Stride64, uint16]
        var sX {.hippoShared16.}: array[16 * Stride64, uint16]
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let dBase = cint(blockIdx.x) * 16'i32

        let w = cast[ptr UncheckedArray[uint8]](wUpData)
        let lo = cast[ptr UncheckedArray[cfloat]](loData)
        let lo16 = cast[ptr UncheckedArray[uint16]](loData)
        let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
        let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)
        let dst16 = cast[ptr UncheckedArray[uint16]](xFp16Out)

        let xRow = tid shr 3'i32
        let xCol = (tid and 7'i32) * 8'i32
        let okT = if xRow < seqLen: 1'i32 else: 0'i32
        let swzX = (xRow and 7'i32) shl 3'i32
        let xDst = xRow * Stride64.cint + (xCol xor swzX)

        var c0 = hippoWmmaZeroF32()

        when quantKind == 4:
          let wLr = lane shr 1'i32
          let wHalf = lane and 1'i32
          let swzW = (wLr and 7'i32) shl 3'i32
          let sWRowBase = warpId * 16'i32 * Stride64.cint + wLr * Stride64.cint
          let gRow = warpId * nEmb + dBase + wLr
          let bs = int64(gRow) * 144'i64
          let ha = hippoLoadU64Aligned(addr w[bs]); let hb = hippoLoadU64Aligned(addr w[bs + 8'i64])
          let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
          let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
          let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
        elif quantKind == 6:
          let wLr = lane shr 1'i32
          let wHalf = lane and 1'i32
          let swzW = (wLr and 7'i32) shl 3'i32
          let sWRowBase = warpId * 16'i32 * Stride64.cint + wLr * Stride64.cint
          let gRow = warpId * nEmb + dBase + wLr
          let bs = int64(gRow) * 210'i64
          let dVal = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8'u16))
        else:
          let wRow0 = tid shr 2'i32
          let q4 = tid and 3'i32
          let quadBase = lane and (not 3'i32)
          let cIdx0 = wRow0 shr 4'i32
          let wLr0 = wRow0 and 15'i32
          let swzW0 = (wLr0 and 7'i32) shl 3'i32
          let oLoA0 = wRow0 * Stride64.cint + ((q4 * 8'i32) xor swzW0)
          let oHiA0 = oLoA0 xor 32'i32
          let oLoB0 = oLoA0 + 32'i32 * Stride64.cint
          let oHiB0 = oLoB0 xor 32'i32
          let bsRowA = int64(cIdx0 * nEmb + dBase + wLr0) * 272'i64
          let bsRowB = int64((cIdx0 + 2'i32) * nEmb + dBase + wLr0) * 272'i64

        var sp = 0'i32
        while sp < 4'i32:
          when quantKind == 4:
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
            let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
            let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
            let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
            let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
            template unpackQ4Sub(j: static int) =
              block:
                let qSub = wHalf * 2'i32 + cint(j)
                let dLo = sWRowBase + ((qSub * 8'i32) xor swzW)
                let dHi = dLo xor 32'i32
                let qb = bs + 16'i64 + int64(sp * 32'i32 + qSub * 8'i32)
                let q64 = hippoLoadU64Aligned(addr w[qb])
                let q0 = uint32(q64 and 0xFFFFFFFF'u64); let q1 = uint32(q64 shr 32'u64)
                wmmaUnpackQ4LoHi4U64Dev(q0, ds0H2, md0H2, ds1H2, md1H2,
                                        cast[ptr uint64](addr sW[dLo]), cast[ptr uint64](addr sW[dHi]))
                wmmaUnpackQ4LoHi4U64Dev(q1, ds0H2, md0H2, ds1H2, md1H2,
                                        cast[ptr uint64](addr sW[dLo + 4'i32]), cast[ptr uint64](addr sW[dHi + 4'i32]))
            unpackQ4Sub(0); unpackQ4Sub(1)
          elif quantKind == 6:
            let hIdx = sp shr 1'i32
            let spRel = sp and 1'i32
            let sc64 = hippoLoadU64(addr w[bs + 192'i64 + int64(hIdx * 8'i32)])
            let scSh = uint32(wHalf * 8'i32 + spRel * 32'i32)
            let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
            let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
            let qlSh = uint32(spRel * 4'i32)
            let qhSh0 = qlSh
            let qhSh1 = qlSh + 2'u32
            template unpackQ6Sub(j: static int) =
              block:
                let qSub = wHalf * 2'i32 + cint(j)
                let dLo = sWRowBase + ((qSub * 8'i32) xor swzW)
                let dHi = dLo xor 32'i32
                let qlOff = bs + int64(hIdx * 64'i32 + qSub * 8'i32)
                let qhOff = bs + 128'i64 + int64(hIdx * 32'i32 + qSub * 8'i32)
                let ql0 = hippoLoadU64(addr w[qlOff])
                let ql1 = hippoLoadU64(addr w[qlOff + 32'i64])
                let qh = hippoLoadU64(addr w[qhOff])
                cast[ptr uint64](addr sW[dLo])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0 and 0xFFFFFFFF'u64), uint32(qh and 0xFFFFFFFF'u64), qlSh, qhSh0, dAH2)
                cast[ptr uint64](addr sW[dHi])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1 and 0xFFFFFFFF'u64), uint32(qh and 0xFFFFFFFF'u64), qlSh, qhSh1, dBH2)
                cast[ptr uint64](addr sW[dLo + 4'i32])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0 shr 32'u64), uint32(qh shr 32'u64), qlSh, qhSh0, dAH2)
                cast[ptr uint64](addr sW[dHi + 4'i32])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1 shr 32'u64), uint32(qh shr 32'u64), qlSh, qhSh1, dBH2)
            unpackQ6Sub(0); unpackQ6Sub(1)
          else:
            template loadQ8Row(bsBase: int64, oLo, oHi: cint) =
              block:
                let bs = bsBase + int64(sp) * 68'i64
                let p0 = bs + int64(q4 * 8'i32)
                let v0 = hippoLoadU32Aligned(addr w[p0])
                let v1 = hippoLoadU32Aligned(addr w[p0 + 4'i64])
                let v2 = if q4 == 3'i32: hippoLoadU32Aligned(addr w[bs + 32'i64]) else: 0'u32
                let p1 = bs + 36'i64 + int64(q4 * 8'i32)
                let q1a = hippoLoadU32Aligned(addr w[p1])
                let q1b = hippoLoadU32Aligned(addr w[p1 + 4'i64])
                let d0Sh = cast[uint32](hippoShfl(cast[cint](v0), quadBase)) and 0xFFFF'u32
                let vNxtSh = uint32(hippoShflDown(cuint(v0), 1))
                let d1Sh = cast[uint32](hippoShfl(cast[cint](v2), quadBase + 3)) shr 16'u32
                let d0H2 = d0Sh or (d0Sh shl 16'u32)
                let d1H2 = d1Sh or (d1Sh shl 16'u32)
                let q0a = (v0 shr 16'u32) or (v1 shl 16'u32)
                let q0b = (v1 shr 16'u32) or ((if q4 < 3'i32: vNxtSh else: v2) shl 16'u32)
                cast[ptr uint64](addr sW[oLo])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
                cast[ptr uint64](addr sW[oLo + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
                cast[ptr uint64](addr sW[oHi])[] = wmmaUnpackQ8Half4U64Dev(q1a, d1H2)
                cast[ptr uint64](addr sW[oHi + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q1b, d1H2)
            loadQ8Row(bsRowA, oLoA0, oHiA0)
            loadQ8Row(bsRowB, oLoB0, oHiB0)

          let kCol = sp * 64'i32
          if loFp16Flag != 0'i32:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr lo16[xRow * 256'i32 + kCol + xCol], okT)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            if okT != 0'i32:
              let src = xRow * 256'i32 + kCol + xCol
              var f0, f1, f2, f3: cfloat
              loadX4(lo, src, f0, f1, f2, f3)
              wmmaStoreHalf4U64(sX, int(xDst), f0, f1, f2, f3)
              loadX4(lo, src + 4'i32, f0, f1, f2, f3)
              wmmaStoreHalf4U64(sX, int(xDst) + 4, f0, f1, f2, f3)
            else:
              cast[ptr uint64](addr sX[xDst])[] = 0'u64
              cast[ptr uint64](addr sX[xDst + 4'i32])[] = 0'u64
          hippoSyncthreads()

          let wTileBase = int(warpId) * 16 * Stride64
          template stepK(ko: static int) =
            var fA {.noinit.}: HippoWmmaTileFrag
            var fB0 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz64(fA, addr sW[wTileBase], 0, ko)
            wmmaLoadTile16Swz64(fB0, addr sX[0], 0, ko)
            c0 = wmmaMmaNative(fB0, fA, c0)
          stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()
          sp = sp + 1'i32

        let sEp = cast[ptr UncheckedArray[uint16]](addr sW[0])
        let epCBase = int(warpId) * 16 * 16
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        let lt0 = int(gE)
        let lt1 = lt0 + 8
        cast[ptr uint32](addr sEp[epCBase + lt0 * 16 + int(t2)])[] =
          wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(c0, 0)), wmmaFastSigmoidDev(hippoWmmaGetF32(c0, 1)))
        cast[ptr uint32](addr sEp[epCBase + lt0 * 16 + int(t2) + 8])[] =
          wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(c0, 4)), wmmaFastSigmoidDev(hippoWmmaGetF32(c0, 5)))
        cast[ptr uint32](addr sEp[epCBase + lt1 * 16 + int(t2)])[] =
          wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(c0, 2)), wmmaFastSigmoidDev(hippoWmmaGetF32(c0, 3)))
        cast[ptr uint32](addr sEp[epCBase + lt1 * 16 + int(t2) + 8])[] =
          wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(c0, 6)), wmmaFastSigmoidDev(hippoWmmaGetF32(c0, 7)))
        hippoSyncthreads()

        if tid < 32'i32:
          let epRow = tid shr 1'i32
          let epCol = (tid and 1'i32) * 8'i32
          if epRow < seqLen:
            var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
            var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
            var c = 0'i32
            while c < 4'i32:
              var xTmp {.noinit.}: WmmaX16Dev
              wmmaLoad16BNtDev(addr xTmp, addr xn16[(epRow * 4'i32 + c) * nEmb + dBase + epCol])
              let xp = cast[ptr UncheckedArray[uint16]](addr xTmp)
              let epOff = (int(c) * 16 + int(epRow)) * 16 + int(epCol)
              let g0 = cast[ptr uint64](addr sEp[epOff])[]
              let g1 = cast[ptr uint64](addr sEp[epOff + 4])[]
              a0 = hippoFmaf(hippoHalfToFloat(xp[0]), hippoHalfToFloat(uint16(g0 and 0xFFFF'u64)), a0)
              a1 = hippoFmaf(hippoHalfToFloat(xp[1]), hippoHalfToFloat(uint16((g0 shr 16'u64) and 0xFFFF'u64)), a1)
              a2 = hippoFmaf(hippoHalfToFloat(xp[2]), hippoHalfToFloat(uint16((g0 shr 32'u64) and 0xFFFF'u64)), a2)
              a3 = hippoFmaf(hippoHalfToFloat(xp[3]), hippoHalfToFloat(uint16(g0 shr 48'u64)), a3)
              a4 = hippoFmaf(hippoHalfToFloat(xp[4]), hippoHalfToFloat(uint16(g1 and 0xFFFF'u64)), a4)
              a5 = hippoFmaf(hippoHalfToFloat(xp[5]), hippoHalfToFloat(uint16((g1 shr 16'u64) and 0xFFFF'u64)), a5)
              a6 = hippoFmaf(hippoHalfToFloat(xp[6]), hippoHalfToFloat(uint16((g1 shr 32'u64) and 0xFFFF'u64)), a6)
              a7 = hippoFmaf(hippoHalfToFloat(xp[7]), hippoHalfToFloat(uint16(g1 shr 48'u64)), a7)
              c = c + 1'i32
            a0 = a0 * invHc; a1 = a1 * invHc; a2 = a2 * invHc; a3 = a3 * invHc
            a4 = a4 * invHc; a5 = a5 * invHc; a6 = a6 * invHc; a7 = a7 * invHc
            let outBase = epRow * nEmb + dBase + epCol
            if dst != nil:
              wmmaStoreF32x4Dev(addr dst[outBase], a0, a1, a2, a3)
              wmmaStoreF32x4Dev(addr dst[outBase + 4'i32], a4, a5, a6, a7)
            if dst16 != nil:
              wmmaStore16BNtDev(addr dst16[outBase],
                                wmmaPackHalf4Dev(a0, a1, a2, a3),
                                wmmaPackHalf4Dev(a4, a5, a6, a7))

    defineHcUpGatedMeanWmma16x16C4F16Kernel(hcUpGatedMeanWmma16x16C4Q4KF16Kernel, 4)
    defineHcUpGatedMeanWmma16x16C4F16Kernel(hcUpGatedMeanWmma16x16C4Q6KF16Kernel, 6)
    defineHcUpGatedMeanWmma16x16C4F16Kernel(hcUpGatedMeanWmma16x16C4Q8_0F16Kernel, 8)

  when HippoRuntime == "CUDA":
    template defineHcUpGatedMeanWmma16x128C4F16Kernel(procName: untyped, quantKind: static int) =
      proc procName(mixedOut, xnData, loData, xFp16Out: ptr cfloat,
                    wUpData: ptr uint8, nEmb, seqLen, mBlocks, nBlocks, groupN: cint,
                    invHc: cfloat) {.hippoGlobalLb256x3.} =
        ## Opt #206: 256T (3-block/SM, 24KB smem, 9 barriers vs 39, 1x lo16 load) 4-stream simultaneous 16x128 CUDA HC Up+Sigmoid+Mean.
        const Stride64 = 64
        var sW {.hippoShared16.}: array[4 * 16 * Stride64, uint16]
        var sX {.hippoShared16.}: array[128 * Stride64, uint16]
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let warpC = warpId shr 1'i32
        let warpN = warpId and 1'i32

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
        let dBase = mb * 16'i32
        let tokBase = nb * 128'i32

        let wRow = tid shr 2'i32
        let cIdx = wRow shr 4'i32
        let wLr = wRow and 15'i32
        let q4 = tid and 3'i32
        let gRow = cIdx * nEmb + dBase + wLr
        let swzW = (wLr and 7'i32) shl 3'i32
        let oLo0 = wRow * Stride64.cint + ((q4 * 8'i32) xor swzW)
        let oLo1 = oLo0 xor 32'i32

        let xQ = q4 * 16'i32
        let gt0 = tokBase + wRow
        let gt1 = gt0 + 64'i32
        let okT0 = if gt0 < seqLen: 1'i32 else: 0'i32
        let okT1 = if gt1 < seqLen: 1'i32 else: 0'i32
        let dBaseX0a = wRow * Stride64.cint + (xQ xor swzW)
        let dBaseX0b = dBaseX0a xor 8'i32

        let w = cast[ptr UncheckedArray[uint8]](wUpData)
        let lo16 = cast[ptr UncheckedArray[uint16]](loData)
        let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
        let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)
        let dst16 = cast[ptr UncheckedArray[uint16]](xFp16Out)

        var c0 = hippoWmmaZeroF32()
        var c1 = hippoWmmaZeroF32()
        var c2 = hippoWmmaZeroF32()
        var c3 = hippoWmmaZeroF32()

        when quantKind == 4:
          let bs = int64(gRow) * 144'i64
          let ha = hippoLoadU64Aligned(addr w[bs]); let hb = hippoLoadU64Aligned(addr w[bs + 8'i64])
          let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
          let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
          let qBase = bs + 16'i64 + int64(q4 * 8'i32)
        elif quantKind == 6:
          let sh0 = uint32((q4 shr 1'i32) * 8'i32)
          let bs = int64(gRow) * 210'i64
          let dVal = hippoHalfToFloat(uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8'u16))
          var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
          template prefetchQ6H(hi: cint) =
            let scOff = bs + 192'i64 + int64(hi * 8'i32)
            let qlOff = bs + int64(hi * 64'i32) + int64(q4) * 8'i64
            let qhOff = bs + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
            sc64 = hippoLoadU64(addr w[scOff])
            ql0_64 = hippoLoadU64(addr w[qlOff])
            ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr w[qhOff])
          prefetchQ6H(0'i32)
        else:
          let bsRow = int64(gRow) * 272'i64
          let quadBase = lane and (not 3'i32)
          var pV0 = 0'u32; var pV1 = 0'u32; var pV2 = 0'u32
          var pQ1a = 0'u32; var pQ1b = 0'u32
          template prefetchQ8(bs: int64) =
            let p0 = bs + int64(q4 * 8'i32)
            pV0 = hippoLoadU32Aligned(addr w[p0])
            pV1 = hippoLoadU32Aligned(addr w[p0 + 4'i64])
            if q4 == 3'i32:
              pV2 = hippoLoadU32Aligned(addr w[bs + 32'i64])
            let p1 = bs + 36'i64 + int64(q4 * 8'i32)
            pQ1a = hippoLoadU32Aligned(addr w[p1])
            pQ1b = hippoLoadU32Aligned(addr w[p1 + 4'i64])
          prefetchQ8(bsRow)

        let wTileBase = int(warpC) * 16 * Stride64
        let bRowBase = int(warpN) * 64
        var sp = 0'i32
        while sp < 4'i32:
          let kCol = sp * 64'i32
          var xv {.noinit.}: WmmaX32Dev
          wmmaLoad32BOutDev(addr xv, addr lo16[gt0 * 256'i32 + kCol + xQ], okT0)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a], addr sX[dBaseX0b], addr xv)
          wmmaLoad32BOutDev(addr xv, addr lo16[gt1 * 256'i32 + kCol + xQ], okT1)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr sX[dBaseX0b + 64'i32 * Stride64.cint], addr xv)

          when quantKind == 4:
            let q64 = hippoLoadU64Aligned(addr w[qBase + int64(sp) * 32'i64])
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
          elif quantKind == 6:
            let spRel = sp and 1'i32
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
            let d0Sh = cast[uint32](hippoShfl(cast[cint](pV0), quadBase)) and 0xFFFF'u32
            let vNxtSh = uint32(hippoShflDown(cuint(pV0), 1))
            let d1Sh = cast[uint32](hippoShfl(cast[cint](pV2), quadBase + 3)) shr 16'u32
            let d0H2 = d0Sh or (d0Sh shl 16'u32)
            let d1H2 = d1Sh or (d1Sh shl 16'u32)
            let q0a = (pV0 shr 16'u32) or (pV1 shl 16'u32)
            let q0b = (pV1 shr 16'u32) or ((if q4 < 3'i32: vNxtSh else: pV2) shl 16'u32)
            cast[ptr uint64](addr sW[oLo0])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
            cast[ptr uint64](addr sW[oLo0 + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
            cast[ptr uint64](addr sW[oLo1])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
            cast[ptr uint64](addr sW[oLo1 + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)
          hippoSyncthreads()

          let nxtSp = sp + 1'i32
          when quantKind == 6:
            if nxtSp == 2'i32:
              prefetchQ6H(1'i32)
          elif quantKind == 8:
            if nxtSp < 4'i32:
              prefetchQ8(bsRow + int64(nxtSp) * 68'i64)

          template stepK(ko: static int) =
            var fA {.noinit.}: HippoWmmaTileFrag
            var fB0 {.noinit.}: HippoWmmaTileFrag
            var fB1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz64(fA, addr sW[wTileBase], 0, ko)
            wmmaLoadTile16Swz64(fB0, addr sX[0], bRowBase + 0, ko)
            wmmaLoadTile16Swz64(fB1, addr sX[0], bRowBase + 16, ko)
            c0 = wmmaMmaNative(fB0, fA, c0)
            c1 = wmmaMmaNative(fB1, fA, c1)
            wmmaLoadTile16Swz64(fB0, addr sX[0], bRowBase + 32, ko)
            wmmaLoadTile16Swz64(fB1, addr sX[0], bRowBase + 48, ko)
            c2 = wmmaMmaNative(fB0, fA, c2)
            c3 = wmmaMmaNative(fB1, fA, c3)
          stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()
          sp = nxtSp

        let sEp = cast[ptr UncheckedArray[uint16]](addr sX[0])
        let epCBase = int(warpC) * 128 * 16 + int(warpN) * 64 * 16
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        template stSigTile(cv: untyped, tOff: static int) =
          block:
            let lt0 = tOff + int(gE)
            let lt1 = lt0 + 8
            cast[ptr uint32](addr sEp[epCBase + lt0 * 16 + int(t2)])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 0)), wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 1)))
            cast[ptr uint32](addr sEp[epCBase + lt0 * 16 + int(t2) + 8])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 4)), wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 5)))
            cast[ptr uint32](addr sEp[epCBase + lt1 * 16 + int(t2)])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 2)), wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 3)))
            cast[ptr uint32](addr sEp[epCBase + lt1 * 16 + int(t2) + 8])[] =
              wmmaPackHalf2Dev(wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 6)), wmmaFastSigmoidDev(hippoWmmaGetF32(cv, 7)))
        stSigTile(c0, 0); stSigTile(c1, 16); stSigTile(c2, 32); stSigTile(c3, 48)
        hippoSyncthreads()

        let epRow = tid shr 1'i32
        let epCol = (tid and 1'i32) * 8'i32
        let gt = tokBase + epRow
        if gt < seqLen:
          var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
          var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
          var c = 0'i32
          while c < 4'i32:
            var xTmp {.noinit.}: WmmaX16Dev
            wmmaLoad16BNtDev(addr xTmp, addr xn16[(gt * 4'i32 + c) * nEmb + dBase + epCol])
            let xp = cast[ptr UncheckedArray[uint16]](addr xTmp)
            let epOff = (int(c) * 128 + int(epRow)) * 16 + int(epCol)
            let g0 = cast[ptr uint64](addr sEp[epOff])[]
            let g1 = cast[ptr uint64](addr sEp[epOff + 4])[]
            a0 = hippoFmaf(hippoHalfToFloat(xp[0]), hippoHalfToFloat(uint16(g0 and 0xFFFF'u64)), a0)
            a1 = hippoFmaf(hippoHalfToFloat(xp[1]), hippoHalfToFloat(uint16((g0 shr 16'u64) and 0xFFFF'u64)), a1)
            a2 = hippoFmaf(hippoHalfToFloat(xp[2]), hippoHalfToFloat(uint16((g0 shr 32'u64) and 0xFFFF'u64)), a2)
            a3 = hippoFmaf(hippoHalfToFloat(xp[3]), hippoHalfToFloat(uint16(g0 shr 48'u64)), a3)
            a4 = hippoFmaf(hippoHalfToFloat(xp[4]), hippoHalfToFloat(uint16(g1 and 0xFFFF'u64)), a4)
            a5 = hippoFmaf(hippoHalfToFloat(xp[5]), hippoHalfToFloat(uint16((g1 shr 16'u64) and 0xFFFF'u64)), a5)
            a6 = hippoFmaf(hippoHalfToFloat(xp[6]), hippoHalfToFloat(uint16((g1 shr 32'u64) and 0xFFFF'u64)), a6)
            a7 = hippoFmaf(hippoHalfToFloat(xp[7]), hippoHalfToFloat(uint16(g1 shr 48'u64)), a7)
            c = c + 1'i32
          a0 = a0 * invHc; a1 = a1 * invHc; a2 = a2 * invHc; a3 = a3 * invHc
          a4 = a4 * invHc; a5 = a5 * invHc; a6 = a6 * invHc; a7 = a7 * invHc
          let outBase = gt * nEmb + dBase + epCol
          if dst != nil:
            wmmaStoreF32x4Dev(addr dst[outBase], a0, a1, a2, a3)
            wmmaStoreF32x4Dev(addr dst[outBase + 4'i32], a4, a5, a6, a7)
          if dst16 != nil:
            wmmaStore16BNtDev(addr dst16[outBase],
                              wmmaPackHalf4Dev(a0, a1, a2, a3),
                              wmmaPackHalf4Dev(a4, a5, a6, a7))

    defineHcUpGatedMeanWmma16x128C4F16Kernel(hcUpGatedMeanWmma16x128C4Q4KF16Kernel, 4)
    defineHcUpGatedMeanWmma16x128C4F16Kernel(hcUpGatedMeanWmma16x128C4Q6KF16Kernel, 6)
    defineHcUpGatedMeanWmma16x128C4F16Kernel(hcUpGatedMeanWmma16x128C4Q8_0F16Kernel, 8)
  {.pop.}

  defineHcUpGatedMeanWmma64x128Kernel(hcUpGatedMeanWmma64x128Q4KKernel, wmmaLoadTile64Q4KCoal4_256, false)
  defineHcUpGatedMeanWmma64x128Kernel(hcUpGatedMeanWmma64x128Q5KKernel, wmmaLoadTile64Q5KCoal4_256, false)
  defineHcUpGatedMeanWmma64x128Kernel(hcUpGatedMeanWmma64x128Q6KKernel, wmmaLoadTile64Q6KCoal4_256, false)
  defineHcUpGatedMeanWmma64x128Kernel(hcUpGatedMeanWmma64x128Q8_0Kernel, wmmaLoadTile64Q8_0Coal4_256, false)
  defineHcUpGatedMeanWmma64x128Kernel(hcUpGatedMeanWmma64x128Q5KF16Kernel, wmmaLoadTile64Q5KCoal4_256, true)
  defineHcUpGatedMeanWmma64x128Kernel(hcUpGatedMeanWmma64x128Q6KF16Kernel, wmmaLoadTile64Q6KCoal4_256, true)
  defineHcUpGatedMeanWmma64x128Kernel(hcUpGatedMeanWmma64x128Q8_0F16Kernel, wmmaLoadTile64Q8_0Coal4_256, true)
  {.pop.}

  template defineHcUpGatedMeanWmma64x16Q4KPipeWKernel(kName: untyped, fp16Xn: static bool,
                                                      outIsFp16: static bool = false) =
    proc kName(mixedOut, xnData, loData: ptr cfloat, wUpData: ptr uint8,
               hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Opt #117/#119/#127/#131: 256T K-split2 PipeW Q4_K WMMA 64x16 HC wUp+sigmoid*xn+mean (hcLowRank==256, seqLen 5..16, F32 or FP16 xn/out).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sLo {.hippoShared16.}: array[16 * HcUpStride256, uint16]
      var sRed {.hippoShared.}: array[64 * 16, cfloat]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpK = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let dBase = cint(blockIdx.x) * 64'i32
      let tokBase = cint(blockIdx.y) * 16'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let dRow = dBase + lr
      let okRow = dRow < nEmb
      let w = cast[ptr UncheckedArray[uint8]](wUpData)
      let lo = cast[ptr UncheckedArray[cfloat]](loData)
      when fp16Xn:
        let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
      else:
        let xn = cast[ptr UncheckedArray[cfloat]](xnData)
      when outIsFp16:
        let dst16 = cast[ptr UncheckedArray[uint16]](mixedOut)
      else:
        let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)

      # Load [16, 256] lo tile once into sLo (256 threads x 4 float4s = 16x256).
      let xTok = tid shr 4'i32
      let gTokLoad = tokBase + xTok
      let xCol4 = (tid and 15'i32) * 4'i32
      var kLoad = 0'i32
      while kLoad < 256'i32:
        let sDst = int(xTok) * HcUpStride256 + int(kLoad + xCol4)
        if gTokLoad < seqLen:
          var v0, v1, v2, v3: cfloat
          loadX4(lo, gTokLoad * 256'i32 + kLoad + xCol4, v0, v1, v2, v3)
          wmmaStoreHalf4U64(sLo, sDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sLo[sDst])[] = 0'u64
        kLoad = kLoad + 64'i32

      let aTile = int(warpM * 16'i32) * WmmaStride64 + int(warpK * 32'i32)
      let bTile = int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let streamStride = int64(nEmb) * 144'i64
      var bsCur = int64(dRow) * 144'i64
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

      var sumAcc {.noinit.}: array[8, cfloat]
      for i in 0 ..< 8:
        sumAcc[i] = 0.0'f32
      let lrOut = warpM * 16'i32 + lane16
      let outRow = dBase + lrOut

      var c = 0'i32
      while c < hc:
        var acc = hippoWmmaZeroF32()
        var grp = 0'i32
        while grp < 4'i32:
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
          hippoSyncthreads()

          if okRow:
            if grp < 3'i32:
              pfQ(bsCur, grp + 1'i32)
            elif c + 1'i32 < hc:
              bsCur = bsCur + streamStride
              pfHdr(bsCur)
              pfQ(bsCur, 0'i32)

          let kOff = int(grp) * 64
          template sk(ko: static int) =
            var fa {.noinit.}: HippoWmmaTileFrag
            var fb {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
            wmmaLoadTile16(fb, addr sLo[bTile + kOff + ko], HcUpStride256, lane16)
            acc = wmmaMmaNative(fb, fa, acc)
            wmmaSchedBarrierDev()
          sk(0)
          sk(16)
          hippoSyncthreads()
          grp = grp + 1'i32

        wmmaFinalizeAcc(acc)
        if warpK == 1'i32:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
        hippoSyncthreads()
        if warpK == 0'i32 and outRow < nEmb:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            let gt = tokBase + lt
            if gt < seqLen:
              let g = hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]
              let xVal =
                when fp16Xn: hippoHalfToFloat(xn16[(gt * hc + c) * nEmb + outRow])
                else: xn[(gt * hc + c) * nEmb + outRow]
              sumAcc[i] = hippoFmaf(xVal, 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sumAcc[i])
        hippoSyncthreads()
        c = c + 1'i32

      if warpK == 0'i32 and outRow < nEmb:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          let gt = tokBase + lt
          if gt < seqLen:
            when outIsFp16:
              dst16[gt * nEmb + outRow] = hippoFloatToHalf(sumAcc[i] * invHc)
            else:
              dst[gt * nEmb + outRow] = sumAcc[i] * invHc

  defineHcUpGatedMeanWmma64x16Q4KPipeWKernel(hcUpGatedMeanWmma64x16Q4KPipeWKernel, false, false)
  defineHcUpGatedMeanWmma64x16Q4KPipeWKernel(hcUpGatedMeanWmma64x16Q4KPipeWF16Kernel, true, false)
  defineHcUpGatedMeanWmma64x16Q4KPipeWKernel(hcUpGatedMeanWmma64x16Q4KPipeWOutF16Kernel, false, true)
  defineHcUpGatedMeanWmma64x16Q4KPipeWKernel(hcUpGatedMeanWmma64x16Q4KPipeWF16OutF16Kernel, true, true)

  template defineHcUpGatedMeanWmma64x32Q4KPipeWLowRegKernel(kName: untyped, fp16Xn: static bool,
                                                            outIsFp16: static bool = false) =
    proc kName(mixedOut, xnData, loData: ptr cfloat, wUpData: ptr uint8,
               hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Opt #122/#127/#131: 256T PipeW LowReg Q4_K WMMA 64x32 HC wUp+sigmoid*xn+mean (1x wUp read, zero sRed, seqLen 17..32, F32 or FP16 xn/out).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sLo {.hippoShared16.}: array[WmmaBn32 * HcUpStride256, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let dBase = cint(blockIdx.x) * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let dRow = dBase + lr
      let okRow = dRow < nEmb
      let w = cast[ptr UncheckedArray[uint8]](wUpData)
      let lo = cast[ptr UncheckedArray[cfloat]](loData)
      when fp16Xn:
        let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
      else:
        let xn = cast[ptr UncheckedArray[cfloat]](xnData)
      when outIsFp16:
        let dst16 = cast[ptr UncheckedArray[uint16]](mixedOut)
      else:
        let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)

      # Load [32, 256] lo tile once into sLo (256 threads x 8 floats x 4 passes = 32x256).
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      var kLoad = 0'i32
      while kLoad < 256'i32:
        let sDst = int(xTok) * HcUpStride256 + int(kLoad + xCol8)
        if xTok < seqLen:
          var v0, v1, v2, v3: cfloat
          let loSrc = xTok * 256'i32 + kLoad + xCol8
          loadX4(lo, loSrc, v0, v1, v2, v3)
          wmmaStoreHalf4U64(sLo, sDst, v0, v1, v2, v3)
          loadX4(lo, loSrc + 4'i32, v0, v1, v2, v3)
          wmmaStoreHalf4U64(sLo, sDst + 4, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sLo[sDst])[] = 0'u64
          cast[ptr uint64](addr sLo[sDst + 4])[] = 0'u64
        kLoad = kLoad + 64'i32

      let aTile = int(warpM * 16'i32) * WmmaStride64
      let bTile = int(warpN * 16'i32) * HcUpStride256
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let streamStride = int64(nEmb) * 144'i64
      var bsCur = int64(dRow) * 144'i64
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

      var sumAcc {.noinit.}: array[8, cfloat]
      for i in 0 ..< 8:
        sumAcc[i] = 0.0'f32
      let outRow = dBase + warpM * 16'i32 + lane16
      let tokBaseW = warpN * 16'i32

      var c = 0'i32
      while c < hc:
        var acc = hippoWmmaZeroF32()
        var grp = 0'i32
        while grp < 4'i32:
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
          hippoSyncthreads()

          if okRow:
            if grp < 3'i32:
              pfQ(bsCur, grp + 1'i32)
            elif c + 1'i32 < hc:
              bsCur = bsCur + streamStride
              pfHdr(bsCur)
              pfQ(bsCur, 0'i32)

          wmmaSchedBarrierDev()
          let kOff = int(grp) * 64
          template sk(ko: static int) =
            var fa {.noinit.}: HippoWmmaTileFrag
            var fb {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
            wmmaLoadTile16(fb, addr sLo[bTile + kOff + ko], HcUpStride256, lane16)
            acc = wmmaMmaNative(fb, fa, acc)
            wmmaSchedBarrierDev()
          sk(0); sk(16); sk(32); sk(48)
          hippoSyncthreads()
          grp = grp + 1'i32

        wmmaFinalizeAcc(acc)
        if outRow < nEmb:
          for i in 0 ..< 8:
            let gt = tokBaseW + laneHi + cint(i * 2)
            if gt < seqLen:
              let g = hippoWmmaGetF32(acc, i)
              let xVal =
                when fp16Xn: hippoHalfToFloat(xn16[(gt * hc + c) * nEmb + outRow])
                else: xn[(gt * hc + c) * nEmb + outRow]
              sumAcc[i] = hippoFmaf(xVal, 1.0'f32 / (1.0'f32 + hippoExpf(-g)), sumAcc[i])
        c = c + 1'i32

      if outRow < nEmb:
        for i in 0 ..< 8:
          let gt = tokBaseW + laneHi + cint(i * 2)
          if gt < seqLen:
            when outIsFp16:
              dst16[gt * nEmb + outRow] = hippoFloatToHalf(sumAcc[i] * invHc)
            else:
              dst[gt * nEmb + outRow] = sumAcc[i] * invHc

  defineHcUpGatedMeanWmma64x32Q4KPipeWLowRegKernel(hcUpGatedMeanWmma64x32Q4KPipeWLowRegKernel, false, false)
  defineHcUpGatedMeanWmma64x32Q4KPipeWLowRegKernel(hcUpGatedMeanWmma64x32Q4KPipeWLowRegF16Kernel, true, false)
  defineHcUpGatedMeanWmma64x32Q4KPipeWLowRegKernel(hcUpGatedMeanWmma64x32Q4KPipeWLowRegOutF16Kernel, false, true)
  defineHcUpGatedMeanWmma64x32Q4KPipeWLowRegKernel(hcUpGatedMeanWmma64x32Q4KPipeWLowRegF16OutF16Kernel, true, true)

  when declared(wmmaFdot2Dev):
    template defineHcUpGatedMeanFdot2HWQ4KKernel(kName: untyped, fp16Xn: static bool,
                                                 outIsFp16: static bool = false) =
      proc kName(mixedOut, xnData, loData: ptr cfloat, wUpData: ptr uint8,
                 hc, nEmb, seqLen: cint, invHc: cfloat) {.hippoGlobal.} =
        ## Opt #168: Zero-barrier 128T (8 rows/blk, 16 lanes/row) BitTrick PipeW HC wUp+sigmoid*xn+mean with pre-permuted sLo (seqLen 2..4).
        var sLo {.hippoShared16.}: array[4 * 256, uint16]
        let tid = cint(threadIdx.x)
        let lo = cast[ptr UncheckedArray[cfloat]](loData)
        var loadIdx = tid
        while loadIdx < 256'i32:
          let tLoad = loadIdx shr 6'i32
          let colLoad = (loadIdx and 63'i32) * 4'i32
          let sDst = int(tLoad) * 256 + int(colLoad)
          if tLoad < seqLen:
            var v0, v1, v2, v3: cfloat
            loadX4(lo, tLoad * 256'i32 + colLoad, v0, v1, v2, v3)
            cast[ptr uint64](addr sLo[sDst])[] = wmmaPackHalf4Dev(v0, v2, v1, v3)
          else:
            cast[ptr uint64](addr sLo[sDst])[] = 0'u64
          loadIdx = loadIdx + 128'i32
        hippoSyncthreads()

        let row = cint(blockIdx.x) * 8'i32 + (tid shr 4'i32)
        if row >= nEmb: return
        let lane16 = tid and 15'i32
        let sub2 = lane16 shr 2'i32
        let g = lane16 and 3'i32
        let qOff = int64(16'i32 + sub2 * 32'i32 + g * 8'i32)
        let xOff = int(sub2 * 64'i32 + g * 8'i32)
        let w = cast[ptr UncheckedArray[uint8]](wUpData)
        when fp16Xn:
          let xn16 = cast[ptr UncheckedArray[uint16]](xnData)
        else:
          let xn = cast[ptr UncheckedArray[cfloat]](xnData)
        when outIsFp16:
          let dst16 = cast[ptr UncheckedArray[uint16]](mixedOut)
        else:
          let dst = cast[ptr UncheckedArray[cfloat]](mixedOut)
        let streamStride = int64(nEmb) * 144'i64
        var bs = int64(row) * 144'i64
        var h0 = hcLoadU64Opt161(addr w[bs])
        var h1 = hcLoadU64Opt161(addr w[bs + 8'i64])
        var q64 = hcLoadU64Opt161(addr w[bs + qOff])

        var mySum = 0.0'f32
        var c = 0'i32
        while c < hc:
          let ch0 = h0; let ch1 = h1; let cq = q64
          if c + 1'i32 < hc:
            bs = bs + streamStride
            h0 = hcLoadU64Opt161(addr w[bs])
            h1 = hcLoadU64Opt161(addr w[bs + 8'i64])
            q64 = hcLoadU64Opt161(addr w[bs + qOff])

          let ddm = uint32(ch0 and 0xFFFFFFFF'u64); let sw0 = uint32(ch0 shr 32'u64)
          let sw1 = uint32(ch1 and 0xFFFFFFFF'u64); let sw2 = uint32(ch1 shr 32'u64)
          let qa = uint32(cq and 0xFFFFFFFF'u64); let qb = uint32(cq shr 32'u64)
          let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let ds0 = wmmaPackSameHalf2Dev(dVal * cfloat(sc0)); let md0 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn0)))
          let ds1 = wmmaPackSameHalf2Dev(dVal * cfloat(sc1)); let md1 = wmmaPackSameHalf2Dev(-(dmVal * cfloat(mn1)))

          let w02 = wmmaUnpackQ4Half2Dev(qa and 0x000F000F'u32, ds0, md0)
          let w13 = wmmaUnpackQ4Half2Dev((qa shr 8'u32) and 0x000F000F'u32, ds0, md0)
          let w46 = wmmaUnpackQ4Half2Dev(qb and 0x000F000F'u32, ds0, md0)
          let w57 = wmmaUnpackQ4Half2Dev((qb shr 8'u32) and 0x000F000F'u32, ds0, md0)
          let v02 = wmmaUnpackQ4Half2Dev((qa shr 4'u32) and 0x000F000F'u32, ds1, md1)
          let v13 = wmmaUnpackQ4Half2Dev((qa shr 12'u32) and 0x000F000F'u32, ds1, md1)
          let v46 = wmmaUnpackQ4Half2Dev((qb shr 4'u32) and 0x000F000F'u32, ds1, md1)
          let v57 = wmmaUnpackQ4Half2Dev((qb shr 12'u32) and 0x000F000F'u32, ds1, md1)

          var gVal = 0.0'f32
          template dotOne(tIdx: static int): cfloat =
            let xA = cast[ptr uint64](addr sLo[tIdx * 256 + xOff])[]
            let xB = cast[ptr uint64](addr sLo[tIdx * 256 + xOff + 4])[]
            let yA = cast[ptr uint64](addr sLo[tIdx * 256 + xOff + 32])[]
            let yB = cast[ptr uint64](addr sLo[tIdx * 256 + xOff + 36])[]
            var a = wmmaFdot2Dev(w02, uint32(xA and 0xFFFFFFFF'u64), 0.0'f32)
            var b = wmmaFdot2Dev(w46, uint32(xB and 0xFFFFFFFF'u64), 0.0'f32)
            a = wmmaFdot2Dev(w13, uint32(xA shr 32'u64), a)
            b = wmmaFdot2Dev(w57, uint32(xB shr 32'u64), b)
            a = wmmaFdot2Dev(v02, uint32(yA and 0xFFFFFFFF'u64), a)
            b = wmmaFdot2Dev(v46, uint32(yB and 0xFFFFFFFF'u64), b)
            a = wmmaFdot2Dev(v13, uint32(yA shr 32'u64), a)
            b = wmmaFdot2Dev(v57, uint32(yB shr 32'u64), b)
            hcUpWarpHalfReduceSum(a + b)

          if seqLen == 4'i32:
            let g0 = dotOne(0); let g1 = dotOne(1); let g2 = dotOne(2); let g3 = dotOne(3)
            gVal = if lane16 == 0'i32: g0 elif lane16 == 1'i32: g1 elif lane16 == 2'i32: g2 else: g3
          else:
            let g0 = dotOne(0)
            let g1 = if seqLen > 1'i32: dotOne(1) else: 0.0'f32
            let g2 = if seqLen > 2'i32: dotOne(2) else: 0.0'f32
            gVal = if lane16 == 0'i32: g0 elif lane16 == 1'i32: g1 else: g2

          if lane16 < seqLen:
            let xVal =
              when fp16Xn: hippoHalfToFloat(xn16[(lane16 * hc + c) * nEmb + row])
              else: xn[(lane16 * hc + c) * nEmb + row]
            mySum = hippoFmaf(xVal, 1.0'f32 / (1.0'f32 + hippoExpf(-gVal)), mySum)
          c = c + 1'i32

        if lane16 < seqLen:
          when outIsFp16:
            dst16[lane16 * nEmb + row] = hippoFloatToHalf(mySum * invHc)
          else:
            dst[lane16 * nEmb + row] = mySum * invHc

    defineHcUpGatedMeanFdot2HWQ4KKernel(hcUpGatedMeanFdot2HWQ4KKernel, false, false)
    defineHcUpGatedMeanFdot2HWQ4KKernel(hcUpGatedMeanFdot2HWQ4KF16Kernel, true, false)
    defineHcUpGatedMeanFdot2HWQ4KKernel(hcUpGatedMeanFdot2HWQ4KOutF16Kernel, false, true)
    defineHcUpGatedMeanFdot2HWQ4KKernel(hcUpGatedMeanFdot2HWQ4KF16OutF16Kernel, true, true)

proc gpuHcUpGatedMeanQuant*(mixedOut, xn, lo, wUpData: pointer,
                            qType: int32, hc, nEmb, hcLowRank, seqLen: int,
                            stream: HippoStream, xnIsFp16 = false,
                            xFp16Out: pointer = nil,
                            skipF32Out = false, loIsFp16 = false): bool =
  ## Launch fused quantized HC wUp+sigmoid+streamMean kernel when supported (optional FP16 xn/lo and FP16-only mixedOut), returning false otherwise.
  when not HasWmma16:
    discard xFp16Out; discard skipF32Out; discard loIsFp16
  when HasWmma16:
    when declared(wmmaFdot2Dev):
      if gpuSupportsWmma16() and seqLen >= 2 and seqLen <= 4 and hcLowRank == 256 and qType == GgmlTypeQ4K:
        var mp = mixedOut; var xp = xn; var lp = lo; var x16p = xFp16Out; var wp = wUpData
        var c = hc.cint; var ne = nEmb.cint; var sl = seqLen.cint
        var invHc = cfloat(1.0 / float(hc))
        let gridHw = newDim3(((nEmb + 7) div 8).uint32)
        let blkHw = newDim3(128'u32)
        let directF16Only = skipF32Out and xFp16Out != nil
        if directF16Only:
          if xnIsFp16:
            hippoLaunchKernel(hcUpGatedMeanFdot2HWQ4KF16OutF16Kernel, gridDim = gridHw, blockDim = blkHw,
                              stream = stream, args = hippoArgs(x16p, xp, lp, wp, c, ne, sl, invHc))
          else:
            hippoLaunchKernel(hcUpGatedMeanFdot2HWQ4KOutF16Kernel, gridDim = gridHw, blockDim = blkHw,
                              stream = stream, args = hippoArgs(x16p, xp, lp, wp, c, ne, sl, invHc))
          return true
        if xnIsFp16:
          hippoLaunchKernel(hcUpGatedMeanFdot2HWQ4KF16Kernel, gridDim = gridHw, blockDim = blkHw,
                            stream = stream, args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
        else:
          hippoLaunchKernel(hcUpGatedMeanFdot2HWQ4KKernel, gridDim = gridHw, blockDim = blkHw,
                            stream = stream, args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
        if xFp16Out != nil:
          gpuConvertF32ToF16(xFp16Out, mixedOut, seqLen * nEmb, stream)
        return true
    if ((gpuSupportsWmma16() and
         (seqLen >= PrefillWmmaMinSeq or
          (seqLen >= 9 and seqLen <= 32 and hcLowRank == 256 and
           (qType == GgmlTypeQ4K or
            (when HippoRuntime == "CUDA": seqLen <= 16 and qType in [GgmlTypeQ6K, GgmlTypeQ8_0] else: false))))) or
        (gpuSupportsSmallWmma16() and ((seqLen >= 5) or (seqLen == 4 and hcLowRank == 256 and qType == GgmlTypeQ4K)))) and
       hcLowRank >= 256 and (hcLowRank and 255) == 0 and
       qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
      var mp = mixedOut; var xp = xn; var lp = lo; var x16p = xFp16Out; var wp = wUpData
      var mpOpt = if skipF32Out and xFp16Out != nil: nil else: mixedOut
      var c = hc.cint; var ne = nEmb.cint; var lr = hcLowRank.cint; var sl = seqLen.cint
      var invHc = cfloat(1.0 / float(hc))
      let dBlks = (nEmb + WmmaBm - 1) div WmmaBm
      let tBlks128 = (seqLen + 127) div 128
      let tBlks64 = (seqLen + WmmaBn64 - 1) div WmmaBn64
      let blkW = newDim3(WmmaThreads.uint32)
      if seqLen >= 128 and dBlks * tBlks128 >= 64:
        let grid128 = newDim3(uint32(dBlks * tBlks128))
        let blk256 = newDim3(256'u32)
        var lo16F = if loIsFp16: 1'i32 else: 0'i32
        var mb = dBlks.cint; var nb = tBlks128.cint
        var gn = if HippoRuntime == "CUDA" and getCachedGpuCuCount() >= 64:
                   if tBlks128 >= 4: 4'i32 elif tBlks128 >= 2: 2'i32 else: 1'i32
                 elif getCachedGpuCuCount() <= 16: 1'i32
                 elif tBlks128 >= 2 and getCachedGpuCuCount() <= 40: 4'i32
                 else: 1'i32
        if xnIsFp16:
          when HippoRuntime == "CUDA":
            if loIsFp16 and hc == 4 and hcLowRank == 256 and (nEmb and 15) == 0 and
               qType in [GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeQ8_0]:
              let mBlks16 = nEmb div 16
              let grid16x128 = newDim3(uint32(mBlks16 * tBlks128))
              var mb16 = mBlks16.cint
              case qType
              of GgmlTypeQ4K:
                hippoLaunchKernel(hcUpGatedMeanWmma16x128C4Q4KF16Kernel, gridDim = grid16x128, blockDim = blk256, stream = stream,
                                  args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, mb16, nb, gn, invHc))
              of GgmlTypeQ6K:
                hippoLaunchKernel(hcUpGatedMeanWmma16x128C4Q6KF16Kernel, gridDim = grid16x128, blockDim = blk256, stream = stream,
                                  args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, mb16, nb, gn, invHc))
              else:
                hippoLaunchKernel(hcUpGatedMeanWmma16x128C4Q8_0F16Kernel, gridDim = grid16x128, blockDim = blk256, stream = stream,
                                  args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, mb16, nb, gn, invHc))
              return true
          case qType
          of GgmlTypeQ4K:
            if loIsFp16 and hc == 4 and hcLowRank == 256 and (nEmb and 63) == 0:
              hippoLaunchKernel(hcUpGatedMeanWmma64x128Q4KF16Fast256Kernel, gridDim = grid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, mb, nb, gn, invHc))
            else:
              hippoLaunchKernel(hcUpGatedMeanWmma64x128Q4KF16Kernel, gridDim = grid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, lo16F, mb, nb, gn, invHc))
          of GgmlTypeQ5K:
            hippoLaunchKernel(hcUpGatedMeanWmma64x128Q5KF16Kernel, gridDim = grid128, blockDim = blk256, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, lo16F, mb, nb, gn, invHc))
          of GgmlTypeQ6K:
            hippoLaunchKernel(hcUpGatedMeanWmma64x128Q6KF16Kernel, gridDim = grid128, blockDim = blk256, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, lo16F, mb, nb, gn, invHc))
          else:
            if loIsFp16 and hc == 4 and hcLowRank == 256 and (nEmb and 63) == 0:
              hippoLaunchKernel(hcUpGatedMeanWmma64x128Q8_0F16Fast256Kernel, gridDim = grid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, mb, nb, gn, invHc))
            else:
              hippoLaunchKernel(hcUpGatedMeanWmma64x128Q8_0F16Kernel, gridDim = grid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, lo16F, mb, nb, gn, invHc))
        else:
          case qType
          of GgmlTypeQ4K:
            hippoLaunchKernel(hcUpGatedMeanWmma64x128Q4KKernel, gridDim = grid128, blockDim = blk256, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, lo16F, mb, nb, gn, invHc))
          of GgmlTypeQ5K:
            hippoLaunchKernel(hcUpGatedMeanWmma64x128Q5KKernel, gridDim = grid128, blockDim = blk256, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, lo16F, mb, nb, gn, invHc))
          of GgmlTypeQ6K:
            hippoLaunchKernel(hcUpGatedMeanWmma64x128Q6KKernel, gridDim = grid128, blockDim = blk256, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, lo16F, mb, nb, gn, invHc))
          else:
            hippoLaunchKernel(hcUpGatedMeanWmma64x128Q8_0Kernel, gridDim = grid128, blockDim = blk256, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, lo16F, mb, nb, gn, invHc))
        return true
      if seqLen >= PrefillWmmaMinSeq and dBlks * tBlks64 >= 32:
        if xnIsFp16 and hc == 4 and hcLowRank == 256 and (nEmb and 15) == 0 and
           qType in [GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeQ8_0]:
          let grid16 = newDim3(uint32(nEmb div 16), tBlks64.uint32)
          let blk128 = newDim3(128'u32)
          var lo16F = if loIsFp16: 1'i32 else: 0'i32
          case qType
          of GgmlTypeQ4K:
            hippoLaunchKernel(hcUpGatedMeanWmma16x64C4Q4KF16Kernel, gridDim = grid16, blockDim = blk128, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, lo16F, invHc))
          of GgmlTypeQ6K:
            hippoLaunchKernel(hcUpGatedMeanWmma16x64C4Q6KF16Kernel, gridDim = grid16, blockDim = blk128, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, lo16F, invHc))
          else:
            hippoLaunchKernel(hcUpGatedMeanWmma16x64C4Q8_0F16Kernel, gridDim = grid16, blockDim = blk128, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, lo16F, invHc))
          return true
        let grid64 = newDim3(dBlks.uint32, tBlks64.uint32)
        if xnIsFp16:
          case qType
          of GgmlTypeQ4K:
            hippoLaunchKernel(hcUpGatedMeanWmma64Q4KF16Kernel, gridDim = grid64, blockDim = blkW, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, invHc))
          of GgmlTypeQ5K:
            hippoLaunchKernel(hcUpGatedMeanWmma64Q5KF16Kernel, gridDim = grid64, blockDim = blkW, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, invHc))
          of GgmlTypeQ6K:
            hippoLaunchKernel(hcUpGatedMeanWmma64Q6KF16Kernel, gridDim = grid64, blockDim = blkW, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, invHc))
          else:
            hippoLaunchKernel(hcUpGatedMeanWmma64Q8_0F16Kernel, gridDim = grid64, blockDim = blkW, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, invHc))
        else:
          case qType
          of GgmlTypeQ4K:
            hippoLaunchKernel(hcUpGatedMeanWmma64Q4KKernel, gridDim = grid64, blockDim = blkW, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, invHc))
          of GgmlTypeQ5K:
            hippoLaunchKernel(hcUpGatedMeanWmma64Q5KKernel, gridDim = grid64, blockDim = blkW, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, invHc))
          of GgmlTypeQ6K:
            hippoLaunchKernel(hcUpGatedMeanWmma64Q6KKernel, gridDim = grid64, blockDim = blkW, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, invHc))
          else:
            hippoLaunchKernel(hcUpGatedMeanWmma64Q8_0Kernel, gridDim = grid64, blockDim = blkW, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, c, ne, lr, sl, invHc))
        return true
      elif (when HippoRuntime == "CUDA": true else: false) and
           xnIsFp16 and hc == 4 and hcLowRank == 256 and seqLen <= 16 and (nEmb and 15) == 0 and
           qType in [GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeQ8_0]:
        when HippoRuntime == "CUDA":
          let grid16 = newDim3(uint32(nEmb div 16), 1'u32)
          let blk128 = newDim3(128'u32)
          var lo16F = if loIsFp16: 1'i32 else: 0'i32
          case qType
          of GgmlTypeQ4K:
            hippoLaunchKernel(hcUpGatedMeanWmma16x16C4Q4KF16Kernel, gridDim = grid16, blockDim = blk128, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, lo16F, invHc))
          of GgmlTypeQ6K:
            hippoLaunchKernel(hcUpGatedMeanWmma16x16C4Q6KF16Kernel, gridDim = grid16, blockDim = blk128, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, lo16F, invHc))
          else:
            hippoLaunchKernel(hcUpGatedMeanWmma16x16C4Q8_0F16Kernel, gridDim = grid16, blockDim = blk128, stream = stream,
                              args = hippoArgs(mpOpt, xp, lp, x16p, wp, ne, sl, lo16F, invHc))
          return true
      elif hcLowRank == 256 and seqLen <= 32 and qType == GgmlTypeQ4K:
        let directF16Only = skipF32Out and xFp16Out != nil
        if directF16Only:
          if seqLen <= 16:
            if xnIsFp16:
              hippoLaunchKernel(hcUpGatedMeanWmma64x16Q4KPipeWF16OutF16Kernel,
                                gridDim = newDim3(dBlks.uint32, 1'u32), blockDim = newDim3(256'u32),
                                stream = stream,
                                args = hippoArgs(x16p, xp, lp, wp, c, ne, sl, invHc))
            else:
              hippoLaunchKernel(hcUpGatedMeanWmma64x16Q4KPipeWOutF16Kernel,
                                gridDim = newDim3(dBlks.uint32, 1'u32), blockDim = newDim3(256'u32),
                                stream = stream,
                                args = hippoArgs(x16p, xp, lp, wp, c, ne, sl, invHc))
          else:
            if xnIsFp16:
              hippoLaunchKernel(hcUpGatedMeanWmma64x32Q4KPipeWLowRegF16OutF16Kernel,
                                gridDim = newDim3(dBlks.uint32, 1'u32), blockDim = newDim3(256'u32),
                                stream = stream,
                                args = hippoArgs(x16p, xp, lp, wp, c, ne, sl, invHc))
            else:
              hippoLaunchKernel(hcUpGatedMeanWmma64x32Q4KPipeWLowRegOutF16Kernel,
                                gridDim = newDim3(dBlks.uint32, 1'u32), blockDim = newDim3(256'u32),
                                stream = stream,
                                args = hippoArgs(x16p, xp, lp, wp, c, ne, sl, invHc))
          return true
        if seqLen <= 16:
          if xnIsFp16:
            hippoLaunchKernel(hcUpGatedMeanWmma64x16Q4KPipeWF16Kernel,
                              gridDim = newDim3(dBlks.uint32, 1'u32), blockDim = newDim3(256'u32),
                              stream = stream,
                              args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
          else:
            hippoLaunchKernel(hcUpGatedMeanWmma64x16Q4KPipeWKernel,
                              gridDim = newDim3(dBlks.uint32, 1'u32), blockDim = newDim3(256'u32),
                              stream = stream,
                              args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
        else:
          if xnIsFp16:
            hippoLaunchKernel(hcUpGatedMeanWmma64x32Q4KPipeWLowRegF16Kernel,
                              gridDim = newDim3(dBlks.uint32, 1'u32), blockDim = newDim3(256'u32),
                              stream = stream,
                              args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
          else:
            hippoLaunchKernel(hcUpGatedMeanWmma64x32Q4KPipeWLowRegKernel,
                              gridDim = newDim3(dBlks.uint32, 1'u32), blockDim = newDim3(256'u32),
                              stream = stream,
                              args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
        if xFp16Out != nil:
          gpuConvertF32ToF16(xFp16Out, mixedOut, seqLen * nEmb, stream)
        return true
      elif hcLowRank == 256 and not xnIsFp16:
        let tBlks32 = (seqLen + WmmaBn32 - 1) div WmmaBn32
        let grid32 = newDim3(dBlks.uint32, tBlks32.uint32)
        case qType
        of GgmlTypeQ4K:
          hippoLaunchKernel(hcUpGatedMeanWmma32Q4KKernel, gridDim = grid32, blockDim = blkW, stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
        of GgmlTypeQ5K:
          hippoLaunchKernel(hcUpGatedMeanWmma32Q5KKernel, gridDim = grid32, blockDim = blkW, stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
        of GgmlTypeQ6K:
          hippoLaunchKernel(hcUpGatedMeanWmma32Q6KKernel, gridDim = grid32, blockDim = blkW, stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
        else:
          hippoLaunchKernel(hcUpGatedMeanWmma32Q8_0Kernel, gridDim = grid32, blockDim = blkW, stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
        if xFp16Out != nil:
          gpuConvertF32ToF16(xFp16Out, mixedOut, seqLen * nEmb, stream)
        return true
  if xnIsFp16:
    return false
  when HippoWarpSize >= 32:
    if seqLen > 8 or hcLowRank > 256 or (hcLowRank and 255) != 0:
      return false
    let blk = newDim3(GpuBlockSize.uint32)
    var mp = mixedOut; var xp = xn; var lp = lo; var wp = wUpData
    var c = hc.cint; var ne = nEmb.cint; var lr = hcLowRank.cint; var sl = seqLen.cint
    var invHc = cfloat(1.0 / float(hc))
    if seqLen == 1 and hcLowRank == 256:
      if qType == GgmlTypeQ4_K and hc == 4:
        let grid64 = newDim3(((nEmb + 1) div 2).uint32)
        hippoLaunchKernel(hcUpGatedMeanQ4KDecodeOvl64Kernel, gridDim = grid64, blockDim = newDim3(64'u32), stream = stream,
                          args = hippoArgs(mp, xp, lp, wp, ne, invHc))
        return true
      let grid1 = newDim3(((nEmb + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32)
      case qType
      of GgmlTypeQ4_K:
        hippoLaunchKernel(hcUpGatedMeanQ4KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(mp, xp, lp, wp, c, ne, invHc))
        return true
      of GgmlTypeQ5_K:
        hippoLaunchKernel(hcUpGatedMeanQ5KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(mp, xp, lp, wp, c, ne, invHc))
        return true
      of GgmlTypeQ6_K:
        hippoLaunchKernel(hcUpGatedMeanQ6KDecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(mp, xp, lp, wp, c, ne, invHc))
        return true
      of GgmlTypeQ8_0:
        hippoLaunchKernel(hcUpGatedMeanQ8_0DecodeKernel, gridDim = grid1, blockDim = blk, stream = stream,
                          args = hippoArgs(mp, xp, lp, wp, c, ne, invHc))
        return true
      else:
        discard
    let yTiles = ((seqLen + HcPrefillTileT - 1) div HcPrefillTileT).uint32
    let grid = newDim3(((nEmb + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32, yTiles)
    if hcLowRank == 256:
      if hc == 4 and qType in [GgmlTypeQ4_K, GgmlTypeQ6_K]:
        let grid64 = newDim3(((nEmb + 1) div 2).uint32, yTiles)
        if qType == GgmlTypeQ4_K:
          hippoLaunchKernel(hcUpGatedMeanQ4KTile4Ovl4StrKernel, gridDim = grid64, blockDim = newDim3(64'u32), stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, ne, sl, invHc))
        else:
          hippoLaunchKernel(hcUpGatedMeanQ6KTile4Ovl4StrKernel, gridDim = grid64, blockDim = newDim3(64'u32), stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, ne, sl, invHc))
        return true
      if (hc and 1) == 0:
        case qType
        of GgmlTypeQ4_K:
          hippoLaunchKernel(hcUpGatedMeanQ4KTile4Lds2StrKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
          return true
        of GgmlTypeQ5_K:
          hippoLaunchKernel(hcUpGatedMeanQ5KTile4Lds2StrKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
          return true
        of GgmlTypeQ6_K:
          hippoLaunchKernel(hcUpGatedMeanQ6KTile4Lds2StrKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
          return true
        of GgmlTypeQ8_0:
          hippoLaunchKernel(hcUpGatedMeanQ8_0Tile4Lds2StrKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
          return true
        else:
          discard
      if qType == GgmlTypeQ8_0:
        hippoLaunchKernel(hcUpGatedMeanQ8_0Tile4LdsKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(mp, xp, lp, wp, c, ne, sl, invHc))
        return true
    case qType
    of GgmlTypeQ4_K:
      hippoLaunchKernel(hcUpGatedMeanQ4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
      return true
    of GgmlTypeQ5_K:
      hippoLaunchKernel(hcUpGatedMeanQ5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
      return true
    of GgmlTypeQ6_K:
      hippoLaunchKernel(hcUpGatedMeanQ6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
      return true
    of GgmlTypeQ8_0:
      hippoLaunchKernel(hcUpGatedMeanQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(mp, xp, lp, wp, c, ne, lr, sl, invHc))
      return true
    else:
      discard
  false

# ---------------------------------------------------------------------------
# Per-Layer Embeddings (PLE): gate + dilated causal conv1d + SiLU + residual add
# ---------------------------------------------------------------------------

proc pleGateKernel(gatedOut, keyNorm, queryNorm, value: ptr cfloat,
                   hc, nEmb: cint, invSqrtEmb: cfloat) {.hippoGlobal.} =
  ## Compute per-stream signed-sqrt sigmoid gate from dot(keyNorm, queryNorm) and gate value.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = cint(blockIdx.y)
  let c = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let kArr = cast[ptr UncheckedArray[cfloat]](keyNorm)
  let qArr = cast[ptr UncheckedArray[cfloat]](queryNorm)
  let vArr = cast[ptr UncheckedArray[cfloat]](value)
  let gArr = cast[ptr UncheckedArray[cfloat]](gatedOut)
  let base = (tok * hc + c) * nEmb
  let vBase = tok * nEmb

  var dot = 0.0'f32
  var i = cint(tid)
  while i < nEmb:
    dot = hippoFmaf(kArr[base + i], qArr[base + i], dot)
    i = i + GpuBlockSize.cint
  sdata[tid] = dot
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)

  let s = sdata[0] * invSqrtEmb
  let absS = if s < 0.0'f32: -s else: s
  let clamped = if absS < 1e-6'f32: 1e-6'f32 else: absS
  let mag = hippoSqrt(clamped)
  let signedMag = if s > 0.0'f32: mag elif s < 0.0'f32: -mag else: 0.0'f32
  let gate = 1.0'f32 / (1.0'f32 + hippoExpf(-signedMag))

  i = cint(tid)
  while i < nEmb:
    gArr[base + i] = vArr[vBase + i] * gate
    i = i + GpuBlockSize.cint

proc gpuPleGate*(gatedOut, keyNorm, queryNorm, value: pointer,
                 hc, nEmb, seqLen: int, stream: HippoStream) =
  ## Compute PLE gated values [seqLen, hc, nEmb] from normed key/query and broadcast value.
  let grid = newDim3(hc.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var gp = gatedOut; var kp = keyNorm; var qp = queryNorm; var vp = value
  var c = hc.cint; var ne = nEmb.cint
  var invS = cfloat(1.0 / math.sqrt(float(nEmb)))
  hippoLaunchKernel(pleGateKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(gp, kp, qp, vp, c, ne, invS))

when HippoWarpSize >= 32:
  proc pleFusedNormGateNorm2048Kernel(gatedOut, convInOut, keyIn, hcQueryIn, valIn,
                                      normKeyW, normQueryW, normConvW: ptr cfloat,
                                      hc: cint, eps, invSqrtEmb: cfloat) {.hippoGlobal.} =
    ## Fused 4-in-1 PLE: normKey + normQuery + signed-sqrt sigmoid gate + normConv in one pass (nEmb == 2048).
    var sW0 {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sW1 {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    let tok = cint(blockIdx.y)
    let c = cint(blockIdx.x)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let kArr = cast[ptr UncheckedArray[cfloat]](keyIn)
    let qArr = cast[ptr UncheckedArray[cfloat]](hcQueryIn)
    let vArr = cast[ptr UncheckedArray[cfloat]](valIn)
    let wkArr = cast[ptr UncheckedArray[cfloat]](normKeyW)
    let wqArr = cast[ptr UncheckedArray[cfloat]](normQueryW)
    let wcArr = cast[ptr UncheckedArray[cfloat]](normConvW)
    let gArr = cast[ptr UncheckedArray[cfloat]](gatedOut)
    let cArr = cast[ptr UncheckedArray[cfloat]](convInOut)
    let base = (tok * hc + c) * 2048'i32
    let vBase = tok * 2048'i32
    let wBase = c * 2048'i32
    let i0 = cint(tid) * 4'i32
    let i1 = i0 + 1024'i32
    var k0, k1, k2, k3, k4, k5, k6, k7: cfloat
    var q0, q1, q2, q3, q4, q5, q6, q7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr kArr[base + i0], k0, k1, k2, k3)
      hippoLoadF32x4(addr kArr[base + i1], k4, k5, k6, k7)
      hippoLoadF32x4(addr qArr[base + i0], q0, q1, q2, q3)
      hippoLoadF32x4(addr qArr[base + i1], q4, q5, q6, q7)
    else:
      k0 = kArr[base + i0]; k1 = kArr[base + i0 + 1'i32]; k2 = kArr[base + i0 + 2'i32]; k3 = kArr[base + i0 + 3'i32]
      k4 = kArr[base + i1]; k5 = kArr[base + i1 + 1'i32]; k6 = kArr[base + i1 + 2'i32]; k7 = kArr[base + i1 + 3'i32]
      q0 = qArr[base + i0]; q1 = qArr[base + i0 + 1'i32]; q2 = qArr[base + i0 + 2'i32]; q3 = qArr[base + i0 + 3'i32]
      q4 = qArr[base + i1]; q5 = qArr[base + i1 + 1'i32]; q6 = qArr[base + i1 + 2'i32]; q7 = qArr[base + i1 + 3'i32]
    let kSq = hippoFmaf(k0, k0, hippoFmaf(k1, k1, hippoFmaf(k2, k2, hippoFmaf(k3, k3,
              hippoFmaf(k4, k4, hippoFmaf(k5, k5, hippoFmaf(k6, k6, k7 * k7)))))))
    let qSq = hippoFmaf(q0, q0, hippoFmaf(q1, q1, hippoFmaf(q2, q2, hippoFmaf(q3, q3,
              hippoFmaf(q4, q4, hippoFmaf(q5, q5, hippoFmaf(q6, q6, q7 * q7)))))))
    let wkS = warpReduceSum(kSq)
    let wqS = warpReduceSum(qSq)
    if lane == 0:
      sW0[warpId] = wkS
      sW1[warpId] = wqS
    hippoSyncthreads()
    let invK = hippoRsqrtf(((sW0[0] + sW0[1] + sW0[2] + sW0[3]) + (sW0[4] + sW0[5] + sW0[6] + sW0[7])) * (1.0'f32 / 2048.0'f32) + eps)
    let invQ = hippoRsqrtf(((sW1[0] + sW1[1] + sW1[2] + sW1[3]) + (sW1[4] + sW1[5] + sW1[6] + sW1[7])) * (1.0'f32 / 2048.0'f32) + eps)
    var wk0, wk1, wk2, wk3, wk4, wk5, wk6, wk7: cfloat
    var wq0, wq1, wq2, wq3, wq4, wq5, wq6, wq7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr wkArr[wBase + i0], wk0, wk1, wk2, wk3)
      hippoLoadF32x4(addr wkArr[wBase + i1], wk4, wk5, wk6, wk7)
      hippoLoadF32x4(addr wqArr[wBase + i0], wq0, wq1, wq2, wq3)
      hippoLoadF32x4(addr wqArr[wBase + i1], wq4, wq5, wq6, wq7)
    else:
      wk0 = wkArr[wBase + i0]; wk1 = wkArr[wBase + i0 + 1'i32]; wk2 = wkArr[wBase + i0 + 2'i32]; wk3 = wkArr[wBase + i0 + 3'i32]
      wk4 = wkArr[wBase + i1]; wk5 = wkArr[wBase + i1 + 1'i32]; wk6 = wkArr[wBase + i1 + 2'i32]; wk7 = wkArr[wBase + i1 + 3'i32]
      wq0 = wqArr[wBase + i0]; wq1 = wqArr[wBase + i0 + 1'i32]; wq2 = wqArr[wBase + i0 + 2'i32]; wq3 = wqArr[wBase + i0 + 3'i32]
      wq4 = wqArr[wBase + i1]; wq5 = wqArr[wBase + i1 + 1'i32]; wq6 = wqArr[wBase + i1 + 2'i32]; wq7 = wqArr[wBase + i1 + 3'i32]
    let scKQ = invK * invQ
    let dot = scKQ * hippoFmaf(k0 * wk0, q0 * wq0, hippoFmaf(k1 * wk1, q1 * wq1, hippoFmaf(k2 * wk2, q2 * wq2, hippoFmaf(k3 * wk3, q3 * wq3,
                     hippoFmaf(k4 * wk4, q4 * wq4, hippoFmaf(k5 * wk5, q5 * wq5, hippoFmaf(k6 * wk6, q6 * wq6, (k7 * wk7) * (q7 * wq7))))))))
    var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr vArr[vBase + i0], v0, v1, v2, v3)
      hippoLoadF32x4(addr vArr[vBase + i1], v4, v5, v6, v7)
    else:
      v0 = vArr[vBase + i0]; v1 = vArr[vBase + i0 + 1'i32]; v2 = vArr[vBase + i0 + 2'i32]; v3 = vArr[vBase + i0 + 3'i32]
      v4 = vArr[vBase + i1]; v5 = vArr[vBase + i1 + 1'i32]; v6 = vArr[vBase + i1 + 2'i32]; v7 = vArr[vBase + i1 + 3'i32]
    let vSq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
              hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
    let wDot = warpReduceSum(dot)
    let wVSq = warpReduceSum(vSq)
    hippoSyncthreads()
    if lane == 0:
      sW0[warpId] = wDot
      sW1[warpId] = wVSq
    hippoSyncthreads()
    let s = ((sW0[0] + sW0[1] + sW0[2] + sW0[3]) + (sW0[4] + sW0[5] + sW0[6] + sW0[7])) * invSqrtEmb
    let absS = if s < 0.0'f32: -s else: s
    let clamped = if absS < 1e-6'f32: 1e-6'f32 else: absS
    let mag = hippoSqrt(clamped)
    let signedMag = if s > 0.0'f32: mag elif s < 0.0'f32: -mag else: 0.0'f32
    let gate = 1.0'f32 / (1.0'f32 + hippoExpf(-signedMag))
    let totalVSq = (sW1[0] + sW1[1] + sW1[2] + sW1[3]) + (sW1[4] + sW1[5] + sW1[6] + sW1[7])
    let invG = hippoRsqrtf((gate * gate * totalVSq) * (1.0'f32 / 2048.0'f32) + eps) * gate
    var wc0, wc1, wc2, wc3, wc4, wc5, wc6, wc7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr wcArr[wBase + i0], wc0, wc1, wc2, wc3)
      hippoLoadF32x4(addr wcArr[wBase + i1], wc4, wc5, wc6, wc7)
    else:
      wc0 = wcArr[wBase + i0]; wc1 = wcArr[wBase + i0 + 1'i32]; wc2 = wcArr[wBase + i0 + 2'i32]; wc3 = wcArr[wBase + i0 + 3'i32]
      wc4 = wcArr[wBase + i1]; wc5 = wcArr[wBase + i1 + 1'i32]; wc6 = wcArr[wBase + i1 + 2'i32]; wc7 = wcArr[wBase + i1 + 3'i32]
    gArr[base + i0] = v0 * gate; gArr[base + i0 + 1'i32] = v1 * gate
    gArr[base + i0 + 2'i32] = v2 * gate; gArr[base + i0 + 3'i32] = v3 * gate
    gArr[base + i1] = v4 * gate; gArr[base + i1 + 1'i32] = v5 * gate
    gArr[base + i1 + 2'i32] = v6 * gate; gArr[base + i1 + 3'i32] = v7 * gate
    cArr[base + i0] = v0 * invG * wc0; cArr[base + i0 + 1'i32] = v1 * invG * wc1
    cArr[base + i0 + 2'i32] = v2 * invG * wc2; cArr[base + i0 + 3'i32] = v3 * invG * wc3
    cArr[base + i1] = v4 * invG * wc4; cArr[base + i1 + 1'i32] = v5 * invG * wc5
    cArr[base + i1 + 2'i32] = v6 * invG * wc6; cArr[base + i1 + 3'i32] = v7 * invG * wc7

when HasWmma16:
  proc pleFusedNormGateNorm2048Fp16NtKernel(gatedOut16, convInOut16, keyIn16: ptr uint16,
                                           hcQueryIn: ptr cfloat, valIn16: ptr uint16,
                                           normKeyW, normQueryW, normConvW: ptr cfloat,
                                           hc: cint, eps, invSqrtEmb: cfloat) {.hippoGlobal.} =
    ## Opt #104: FP16-I/O coalesced 128-bit NT fused PLE normKey + normQuery + gate + normConv (1 block/tok looping c=0..<hc; 62 VGPRs, 0 spill, Occ 16).
    var sW0 {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sW1 {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    let tok = cint(blockIdx.x)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let k16 = cast[ptr UncheckedArray[uint16]](keyIn16)
    let qArr = cast[ptr UncheckedArray[cfloat]](hcQueryIn)
    let v16 = cast[ptr UncheckedArray[uint16]](valIn16)
    let wkArr = cast[ptr UncheckedArray[cfloat]](normKeyW)
    let wqArr = cast[ptr UncheckedArray[cfloat]](normQueryW)
    let wcArr = cast[ptr UncheckedArray[cfloat]](normConvW)
    let g16 = cast[ptr UncheckedArray[uint16]](gatedOut16)
    let c16 = cast[ptr UncheckedArray[uint16]](convInOut16)
    let i0 = cint(tid) * 8'i32
    let vBase = tok * 2048'i32 + i0
    var vt {.noinit.}: WmmaX16Dev
    wmmaLoad16BNtDev(addr vt, addr v16[vBase])
    let vp = cast[ptr UncheckedArray[uint16]](addr vt)
    let v0 = hippoHalfToFloat(vp[0]); let v1 = hippoHalfToFloat(vp[1])
    let v2 = hippoHalfToFloat(vp[2]); let v3 = hippoHalfToFloat(vp[3])
    let v4 = hippoHalfToFloat(vp[4]); let v5 = hippoHalfToFloat(vp[5])
    let v6 = hippoHalfToFloat(vp[6]); let v7 = hippoHalfToFloat(vp[7])
    let vSq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
              hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
    let wVSq = wmmaWarpAllReduceSumSwizzleDev(vSq)
    if lane == 0:
      sW0[warpId] = wVSq
    hippoSyncthreads()
    let totalVSq = (sW0[0] + sW0[1] + sW0[2] + sW0[3]) + (sW0[4] + sW0[5] + sW0[6] + sW0[7])
    var c = 0'i32
    while c < hc:
      let base = (tok * hc + c) * 2048'i32 + i0
      let wBase = c * 2048'i32 + i0
      var kt {.noinit.}: WmmaX16Dev
      wmmaLoad16BNtDev(addr kt, addr k16[base])
      let kp = cast[ptr UncheckedArray[uint16]](addr kt)
      let k0 = hippoHalfToFloat(kp[0]); let k1 = hippoHalfToFloat(kp[1])
      let k2 = hippoHalfToFloat(kp[2]); let k3 = hippoHalfToFloat(kp[3])
      let k4 = hippoHalfToFloat(kp[4]); let k5 = hippoHalfToFloat(kp[5])
      let k6 = hippoHalfToFloat(kp[6]); let k7 = hippoHalfToFloat(kp[7])
      var q0, q1, q2, q3, q4, q5, q6, q7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr qArr[base], q0, q1, q2, q3)
        hippoLoadF32x4(addr qArr[base + 4'i32], q4, q5, q6, q7)
      else:
        q0 = qArr[base]; q1 = qArr[base + 1'i32]; q2 = qArr[base + 2'i32]; q3 = qArr[base + 3'i32]
        q4 = qArr[base + 4'i32]; q5 = qArr[base + 5'i32]; q6 = qArr[base + 6'i32]; q7 = qArr[base + 7'i32]
      let kSq = hippoFmaf(k0, k0, hippoFmaf(k1, k1, hippoFmaf(k2, k2, hippoFmaf(k3, k3,
                hippoFmaf(k4, k4, hippoFmaf(k5, k5, hippoFmaf(k6, k6, k7 * k7)))))))
      let qSq = hippoFmaf(q0, q0, hippoFmaf(q1, q1, hippoFmaf(q2, q2, hippoFmaf(q3, q3,
                hippoFmaf(q4, q4, hippoFmaf(q5, q5, hippoFmaf(q6, q6, q7 * q7)))))))
      let wkS = wmmaWarpAllReduceSumSwizzleDev(kSq)
      let wqS = wmmaWarpAllReduceSumSwizzleDev(qSq)
      hippoSyncthreads()
      if lane == 0:
        sW0[warpId] = wkS
        sW1[warpId] = wqS
      hippoSyncthreads()
      let invK = hippoRsqrtf(((sW0[0] + sW0[1] + sW0[2] + sW0[3]) + (sW0[4] + sW0[5] + sW0[6] + sW0[7])) * (1.0'f32 / 2048.0'f32) + eps)
      let invQ = hippoRsqrtf(((sW1[0] + sW1[1] + sW1[2] + sW1[3]) + (sW1[4] + sW1[5] + sW1[6] + sW1[7])) * (1.0'f32 / 2048.0'f32) + eps)
      var wk0, wk1, wk2, wk3, wk4, wk5, wk6, wk7: cfloat
      var wq0, wq1, wq2, wq3, wq4, wq5, wq6, wq7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr wkArr[wBase], wk0, wk1, wk2, wk3)
        hippoLoadF32x4(addr wkArr[wBase + 4'i32], wk4, wk5, wk6, wk7)
        hippoLoadF32x4(addr wqArr[wBase], wq0, wq1, wq2, wq3)
        hippoLoadF32x4(addr wqArr[wBase + 4'i32], wq4, wq5, wq6, wq7)
      else:
        wk0 = wkArr[wBase]; wk1 = wkArr[wBase + 1'i32]; wk2 = wkArr[wBase + 2'i32]; wk3 = wkArr[wBase + 3'i32]
        wk4 = wkArr[wBase + 4'i32]; wk5 = wkArr[wBase + 5'i32]; wk6 = wkArr[wBase + 6'i32]; wk7 = wkArr[wBase + 7'i32]
        wq0 = wqArr[wBase]; wq1 = wqArr[wBase + 1'i32]; wq2 = wqArr[wBase + 2'i32]; wq3 = wqArr[wBase + 3'i32]
        wq4 = wqArr[wBase + 4'i32]; wq5 = wqArr[wBase + 5'i32]; wq6 = wqArr[wBase + 6'i32]; wq7 = wqArr[wBase + 7'i32]
      let dot = (invK * invQ) * hippoFmaf(k0 * wk0, q0 * wq0, hippoFmaf(k1 * wk1, q1 * wq1, hippoFmaf(k2 * wk2, q2 * wq2, hippoFmaf(k3 * wk3, q3 * wq3,
                                hippoFmaf(k4 * wk4, q4 * wq4, hippoFmaf(k5 * wk5, q5 * wq5, hippoFmaf(k6 * wk6, q6 * wq6, (k7 * wk7) * (q7 * wq7))))))))
      let wDot = wmmaWarpAllReduceSumSwizzleDev(dot)
      hippoSyncthreads()
      if lane == 0:
        sW0[warpId] = wDot
      hippoSyncthreads()
      let s = ((sW0[0] + sW0[1] + sW0[2] + sW0[3]) + (sW0[4] + sW0[5] + sW0[6] + sW0[7])) * invSqrtEmb
      let absS = if s < 0.0'f32: -s else: s
      let mag = hippoSqrt(if absS < 1e-6'f32: 1e-6'f32 else: absS)
      let signedMag = if s > 0.0'f32: mag elif s < 0.0'f32: -mag else: 0.0'f32
      let gate = wmmaFastSigmoidDev(signedMag)
      let invG = hippoRsqrtf((gate * gate * totalVSq) * (1.0'f32 / 2048.0'f32) + eps) * gate
      var wc0, wc1, wc2, wc3, wc4, wc5, wc6, wc7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr wcArr[wBase], wc0, wc1, wc2, wc3)
        hippoLoadF32x4(addr wcArr[wBase + 4'i32], wc4, wc5, wc6, wc7)
      else:
        wc0 = wcArr[wBase]; wc1 = wcArr[wBase + 1'i32]; wc2 = wcArr[wBase + 2'i32]; wc3 = wcArr[wBase + 3'i32]
        wc4 = wcArr[wBase + 4'i32]; wc5 = wcArr[wBase + 5'i32]; wc6 = wcArr[wBase + 6'i32]; wc7 = wcArr[wBase + 7'i32]
      wmmaStore16BNtDev(addr g16[base],
        wmmaPackHalf4Dev(v0 * gate, v1 * gate, v2 * gate, v3 * gate),
        wmmaPackHalf4Dev(v4 * gate, v5 * gate, v6 * gate, v7 * gate))
      wmmaStore16BNtDev(addr c16[base],
        wmmaPackHalf4Dev(v0 * invG * wc0, v1 * invG * wc1, v2 * invG * wc2, v3 * invG * wc3),
        wmmaPackHalf4Dev(v4 * invG * wc4, v5 * invG * wc5, v6 * invG * wc6, v7 * invG * wc7))
      c = c + 1'i32

proc gpuPleNormGateNorm*(gatedOut, convInOut, qNormScratch, keyIn, hcQueryIn, valIn,
                         normKeyW, normQueryW, normConvW: pointer,
                         hc, nEmb, seqLen: int, eps: float32, stream: HippoStream,
                         ioFp16 = false) =
  ## Fused PLE normKey + normQuery + gate + normConv (race-free in-place when gatedOut == keyIn; optional FP16 I/O).
  when HasWmma16:
    if gpuSupportsWmma16() and ioFp16 and nEmb == 2048:
      let grid = newDim3(seqLen.uint32)
      let blk = newDim3(GpuBlockSize.uint32)
      var gp = gatedOut; var cp = convInOut; var kp = keyIn; var qp = hcQueryIn; var vp = valIn
      var wkp = normKeyW; var wqp = normQueryW; var wcp = normConvW
      var c = hc.cint; var e = eps.cfloat; var invS = cfloat(1.0 / math.sqrt(float(nEmb)))
      hippoLaunchKernel(pleFusedNormGateNorm2048Fp16NtKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(gp, cp, kp, qp, vp, wkp, wqp, wcp, c, e, invS))
      return
  else:
    discard ioFp16
  when HippoWarpSize >= 32:
    if nEmb == 2048:
      let grid = newDim3(hc.uint32, seqLen.uint32)
      let blk = newDim3(GpuBlockSize.uint32)
      var gp = gatedOut; var cp = convInOut; var kp = keyIn; var qp = hcQueryIn; var vp = valIn
      var wkp = normKeyW; var wqp = normQueryW; var wcp = normConvW
      var c = hc.cint; var e = eps.cfloat; var invS = cfloat(1.0 / math.sqrt(float(nEmb)))
      hippoLaunchKernel(pleFusedNormGateNorm2048Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(gp, cp, kp, qp, vp, wkp, wqp, wcp, c, e, invS))
      return
  gpuHcGroupedRmsNorm(convInOut, keyIn, normKeyW, hc, nEmb, seqLen, eps, stream)
  gpuHcGroupedRmsNorm(qNormScratch, hcQueryIn, normQueryW, hc, nEmb, seqLen, eps, stream)
  gpuPleGate(gatedOut, convInOut, qNormScratch, valIn, hc, nEmb, seqLen, stream)
  gpuHcGroupedRmsNorm(convInOut, gatedOut, normConvW, hc, nEmb, seqLen, eps, stream)

proc pleDilatedConvSiluAddKernel(convState, resHc, gated, convIn, convW, snapOut: ptr cfloat,
                                 hcDim, kern, dil, seqLen: cint) {.hippoGlobal.} =
  ## Dilated causal depthwise conv1d + SiLU, updating convState and adding gated + convOut to resHc.
  let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if ch >= hcDim:
    return
  let st = cast[ptr UncheckedArray[cfloat]](convState)
  let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
  let res = cast[ptr UncheckedArray[cfloat]](resHc)
  let gt = cast[ptr UncheckedArray[cfloat]](gated)
  let inp = cast[ptr UncheckedArray[cfloat]](convIn)
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let hist = (kern - 1'i32) * dil
  let stateStride = int64(hist) * int64(hcDim)
  let wBase = ch * kern

  var t = 0'i32
  while t < seqLen:
    let xNew = inp[t * hcDim + ch]
    var sum = 0.0'f32
    var k = 0'i32
    while k < kern - 1'i32:
      # Tap k reads position (t - (kern - 1 - k) * dil) -> history index k * dil.
      sum = hippoFmaf(st[(k * dil) * hcDim + ch], w[wBase + k], sum)
      k = k + 1'i32
    sum = hippoFmaf(xNew, w[wBase + kern - 1'i32], sum)
    let convOut = sum / (1.0'f32 + hippoExpf(-sum))
    let pos = t * hcDim + ch
    res[pos] = res[pos] + gt[pos] + convOut

    # Shift history left by 1 and append xNew.
    var h = 0'i32
    while h < hist - 1'i32:
      st[h * hcDim + ch] = st[(h + 1'i32) * hcDim + ch]
      h = h + 1'i32
    if hist > 0'i32:
      st[(hist - 1'i32) * hcDim + ch] = xNew
    if snapOut != nil and t < seqLen - 1'i32:
      let snapBase = int64(t) * stateStride
      h = 0'i32
      while h < hist:
        snap[snapBase + int64(h) * int64(hcDim) + int64(ch)] = st[h * hcDim + ch]
        h = h + 1'i32
    t = t + 1'i32

proc pleDilatedConvSiluAddPrefillKernel(convState, resHc, gated, convIn, convW: ptr cfloat,
                                        hcDim, kern, dil, seqLen, toksPerBlk: cint) {.hippoGlobal.} =
  ## Token-parallel (toksPerBlk tok/blk) dilated causal depthwise conv1d + SiLU + residual add for prefill.
  let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if ch >= hcDim:
    return
  let st = cast[ptr UncheckedArray[cfloat]](convState)
  let res = cast[ptr UncheckedArray[cfloat]](resHc)
  let gt = cast[ptr UncheckedArray[cfloat]](gated)
  let inp = cast[ptr UncheckedArray[cfloat]](convIn)
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let hist = (kern - 1'i32) * dil
  let wBase = ch * kern
  let tBase = cint(blockIdx.y) * toksPerBlk
  if kern == 4'i32:
    let w0 = w[wBase]
    let w1 = w[wBase + 1'i32]
    let w2 = w[wBase + 2'i32]
    let w3 = w[wBase + 3'i32]
    var dt = 0'i32
    while dt < toksPerBlk:
      let t = tBase + dt
      if t >= seqLen:
        break
      let p0 = t - 3'i32 * dil
      let p1 = t - 2'i32 * dil
      let p2 = t - dil
      let v0 = if p0 < 0'i32: st[(hist + p0) * hcDim + ch] else: inp[p0 * hcDim + ch]
      let v1 = if p1 < 0'i32: st[(hist + p1) * hcDim + ch] else: inp[p1 * hcDim + ch]
      let v2 = if p2 < 0'i32: st[(hist + p2) * hcDim + ch] else: inp[p2 * hcDim + ch]
      let v3 = inp[t * hcDim + ch]
      var sum = hippoFmaf(v0, w0, 0.0'f32)
      sum = hippoFmaf(v1, w1, sum)
      sum = hippoFmaf(v2, w2, sum)
      sum = hippoFmaf(v3, w3, sum)
      let convOut = sum / (1.0'f32 + hippoExpf(-sum))
      let pos = t * hcDim + ch
      res[pos] = res[pos] + gt[pos] + convOut
      dt = dt + 1'i32
  else:
    var dt = 0'i32
    while dt < toksPerBlk:
      let t = tBase + dt
      if t >= seqLen:
        break
      var sum = 0.0'f32
      var k = 0'i32
      while k < kern - 1'i32:
        let srcPos = t - (kern - 1'i32 - k) * dil
        let v = if srcPos < 0'i32: st[(hist + srcPos) * hcDim + ch] else: inp[srcPos * hcDim + ch]
        sum = hippoFmaf(v, w[wBase + k], sum)
        k = k + 1'i32
      sum = hippoFmaf(inp[t * hcDim + ch], w[wBase + kern - 1'i32], sum)
      let convOut = sum / (1.0'f32 + hippoExpf(-sum))
      let pos = t * hcDim + ch
      res[pos] = res[pos] + gt[pos] + convOut
      dt = dt + 1'i32

proc pleDilatedConvUpdateStateKernel(convState, convIn: ptr cfloat,
                                     hcDim, hist, seqLen: cint) {.hippoGlobal.} =
  ## Write the final hist conv1d history entries once after token-parallel prefill.
  let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if ch >= hcDim or hist <= 0'i32:
    return
  let st = cast[ptr UncheckedArray[cfloat]](convState)
  let inp = cast[ptr UncheckedArray[cfloat]](convIn)
  if seqLen >= hist:
    let baseT = seqLen - hist
    var h = 0'i32
    while h < hist:
      st[h * hcDim + ch] = inp[(baseT + h) * hcDim + ch]
      h = h + 1'i32
  else:
    let keep = hist - seqLen
    var h = 0'i32
    while h < keep:
      st[h * hcDim + ch] = st[(h + seqLen) * hcDim + ch]
      h = h + 1'i32
    while h < hist:
      st[h * hcDim + ch] = inp[(h - keep) * hcDim + ch]
      h = h + 1'i32

when HasWmma16:
  proc pleDilatedConvSiluAddPrefillFp16Kernel(convState, resHc: ptr cfloat,
                                              gated16, convIn16: ptr uint16, convW: ptr cfloat,
                                              hcDim, dil, seqLen, toksPerBlk: cint) {.hippoGlobal.} =
    ## Opt #104: FP16-input shift-register dilated conv1d + SiLU + add (kern == 4; reads convIn once/token; 19 VGPRs, 0 spill, Occ 16).
    let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
    if ch >= hcDim:
      return
    let st = cast[ptr UncheckedArray[cfloat]](convState)
    let res = cast[ptr UncheckedArray[cfloat]](resHc)
    let gt = cast[ptr UncheckedArray[uint16]](gated16)
    let inp = cast[ptr UncheckedArray[uint16]](convIn16)
    let w = cast[ptr UncheckedArray[cfloat]](convW)
    let hist = 3'i32 * dil
    let wBase = ch * 4'i32
    let tBase = cint(blockIdx.y) * toksPerBlk
    let tEnd = min(seqLen, tBase + toksPerBlk)
    let w0 = w[wBase]
    let w1 = w[wBase + 1'i32]
    let w2 = w[wBase + 2'i32]
    let w3 = w[wBase + 3'i32]
    var r = 0'i32
    while r < dil:
      var t = tBase + r
      if t < tEnd:
        let p0 = t - 3'i32 * dil
        let p1 = t - 2'i32 * dil
        let p2 = t - dil
        var v0 = if p0 < 0'i32: st[(hist + p0) * hcDim + ch] else: hippoHalfToFloat(inp[p0 * hcDim + ch])
        var v1 = if p1 < 0'i32: st[(hist + p1) * hcDim + ch] else: hippoHalfToFloat(inp[p1 * hcDim + ch])
        var v2 = if p2 < 0'i32: st[(hist + p2) * hcDim + ch] else: hippoHalfToFloat(inp[p2 * hcDim + ch])
        while t < tEnd:
          let pos = t * hcDim + ch
          let v3 = hippoHalfToFloat(inp[pos])
          let sum = hippoFmaf(v3, w3, hippoFmaf(v2, w2, hippoFmaf(v1, w1, v0 * w0)))
          res[pos] = res[pos] + hippoHalfToFloat(gt[pos]) + wmmaFastSiluDev(sum)
          v0 = v1
          v1 = v2
          v2 = v3
          t = t + dil
      r = r + 1'i32

  proc pleDilatedConvUpdateStateFp16Kernel(convState: ptr cfloat, convIn16: ptr uint16,
                                           hcDim, hist, seqLen: cint) {.hippoGlobal.} =
    ## Write the final hist conv1d history entries from FP16 convIn into FP32 convState.
    let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
    if ch >= hcDim or hist <= 0'i32:
      return
    let st = cast[ptr UncheckedArray[cfloat]](convState)
    let inp = cast[ptr UncheckedArray[uint16]](convIn16)
    if seqLen >= hist:
      let baseT = seqLen - hist
      var h = 0'i32
      while h < hist:
        st[h * hcDim + ch] = hippoHalfToFloat(inp[(baseT + h) * hcDim + ch])
        h = h + 1'i32
    else:
      let keep = hist - seqLen
      var h = 0'i32
      while h < keep:
        st[h * hcDim + ch] = st[(h + seqLen) * hcDim + ch]
        h = h + 1'i32
      while h < hist:
        st[h * hcDim + ch] = hippoHalfToFloat(inp[(h - keep) * hcDim + ch])
        h = h + 1'i32

proc gpuPleDilatedConvSiluAdd*(convState, resHc, gated, convIn, convW: pointer,
                               hcDim, kern, dil, seqLen: int, stream: HippoStream,
                               snapOut: pointer = nil, ioFp16 = false) =
  ## Run PLE dilated depthwise conv1d + SiLU and accumulate gated + convOut into resHc.
  let chBlks = ((hcDim + GpuBlockSize - 1) div GpuBlockSize).uint32
  let blk = newDim3(GpuBlockSize.uint32)
  var stp = convState; var rp = resHc; var gp = gated; var ip = convIn; var wp = convW
  var hd = hcDim.cint; var k = kern.cint; var d = dil.cint; var sl = seqLen.cint
  when HasWmma16:
    if gpuSupportsWmma16() and ioFp16 and kern == 4 and seqLen >= 16 and snapOut == nil:
      var tpb = if seqLen >= 64: 64'i32 else: 16'i32
      let gridP = newDim3(chBlks, ((seqLen + int(tpb) - 1) div int(tpb)).uint32)
      hippoLaunchKernel(pleDilatedConvSiluAddPrefillFp16Kernel, gridDim = gridP, blockDim = blk,
                        stream = stream, args = hippoArgs(stp, rp, gp, ip, wp, hd, d, sl, tpb))
      var hist = cint((kern - 1) * dil)
      if hist > 0'i32:
        hippoLaunchKernel(pleDilatedConvUpdateStateFp16Kernel, gridDim = newDim3(chBlks), blockDim = blk,
                          stream = stream, args = hippoArgs(stp, ip, hd, hist, sl))
      return
  else:
    discard ioFp16
  if seqLen >= 16 and snapOut == nil:
    var tpb = if seqLen >= 64: 16'i32 else: 4'i32
    let gridP = newDim3(chBlks, ((seqLen + int(tpb) - 1) div int(tpb)).uint32)
    hippoLaunchKernel(pleDilatedConvSiluAddPrefillKernel, gridDim = gridP, blockDim = blk,
                      stream = stream, args = hippoArgs(stp, rp, gp, ip, wp, hd, k, d, sl, tpb))
    var hist = cint((kern - 1) * dil)
    if hist > 0'i32:
      hippoLaunchKernel(pleDilatedConvUpdateStateKernel, gridDim = newDim3(chBlks), blockDim = blk,
                        stream = stream, args = hippoArgs(stp, ip, hd, hist, sl))
    return
  let grid = newDim3(chBlks)
  var snp = snapOut
  hippoLaunchKernel(pleDilatedConvSiluAddKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(stp, rp, gp, ip, wp, snp, hd, k, d, sl))

# ---------------------------------------------------------------------------
# Qwen4 MTP input concatenation: [seqLen, hc, 2*nEmb] = [eNorm[t], hNorm[t, s]]
# ---------------------------------------------------------------------------

proc mtpConcatEhKernel(dst, eNorm, hNorm: ptr cfloat, hc, nEmb, seqLen: cint) {.hippoGlobal.} =
  ## Build eh_in[t, s] = concat(eNorm[t], hNorm[t, s]) for MTP eh_proj matmul.
  let twoEmb = 2'i32 * nEmb
  let total = seqLen * hc * twoEmb
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if idx >= total:
    return
  let row = idx div twoEmb
  let col = idx mod twoEmb
  let tok = row div hc
  let s = row mod hc
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)
  if col < nEmb:
    outArr[idx] = cast[ptr UncheckedArray[cfloat]](eNorm)[tok * nEmb + col]
  else:
    outArr[idx] = cast[ptr UncheckedArray[cfloat]](hNorm)[(tok * hc + s) * nEmb + (col - nEmb)]

proc gpuMtpConcatEh*(dst, eNorm, hNorm: pointer, hc, nEmb, seqLen: int, stream: HippoStream) =
  ## Concatenate repeated eNorm[seqLen, nEmb] and hNorm[seqLen, hc, nEmb] into [seqLen*hc, 2*nEmb].
  let total = seqLen * hc * 2 * nEmb
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dst; var ep = eNorm; var hp = hNorm
  var c = hc.cint; var ne = nEmb.cint; var sl = seqLen.cint
  hippoLaunchKernel(mtpConcatEhKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, ep, hp, c, ne, sl))

# ---------------------------------------------------------------------------
# Fused projection column split & Qwen4 sigmoid gated RMSNorm
# ---------------------------------------------------------------------------

proc splitColsKernel(dstA, dstB, src: ptr cfloat, dimA, dimB, seqLen: cint) {.hippoGlobal.} =
  ## Split token-major [seqLen, dimA + dimB] into [seqLen, dimA] and [seqLen, dimB].
  let rowStride = dimA + dimB
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * rowStride
  if idx >= total:
    return
  let tok = idx div rowStride
  let col = idx mod rowStride
  let v = cast[ptr UncheckedArray[cfloat]](src)[idx]
  if col < dimA:
    cast[ptr UncheckedArray[cfloat]](dstA)[tok * dimA + col] = v
  else:
    cast[ptr UncheckedArray[cfloat]](dstB)[tok * dimB + (col - dimA)] = v

proc gpuSplitCols*(dstA, dstB, src: pointer, dimA, dimB, seqLen: int, stream: HippoStream) =
  ## Split concatenated projection [seqLen, dimA + dimB] into dstA and dstB.
  let total = seqLen * (dimA + dimB)
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var ap = dstA; var bp = dstB; var sp = src
  var da = dimA.cint; var db = dimB.cint; var sl = seqLen.cint
  hippoLaunchKernel(splitColsKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(ap, bp, sp, da, db, sl))

proc gatedRmsNormSigmoidKernel(outData, xData, zData, weight: ptr cfloat,
                               nHeads, headDim: cint, eps: cfloat) {.hippoGlobal.} =
  ## Per-head gated RMSNorm with sigmoid output gate (Qwen4 DeltaNet).
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = int(blockIdx.y)
  let h = int(blockIdx.x)
  let tid = int(threadIdx.x)
  let o = cast[ptr UncheckedArray[cfloat]](outData)
  let x = cast[ptr UncheckedArray[cfloat]](xData)
  let z = cast[ptr UncheckedArray[cfloat]](zData)
  let w = cast[ptr UncheckedArray[cfloat]](weight)
  let base = (tok * int(nHeads) + h) * int(headDim)
  var sumSq = 0.0'f32
  var i = tid
  while i < int(headDim):
    let v = x[base + i]
    sumSq = sumSq + v * v
    i = i + GpuBlockSize
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(headDim) + eps)
  i = tid
  while i < int(headDim):
    let zv = z[base + i]
    let sigZ = 1.0'f32 / (1.0'f32 + hippoExpf(-zv))
    o[base + i] = x[base + i] * invRms * w[i] * sigZ
    i = i + GpuBlockSize

proc gpuGatedRmsNormSigmoid*(outData, xData, zData, weight: pointer,
                             nHeads, headDim, seqLen: int,
                             eps: float32, stream: HippoStream) =
  ## Per-head gated RMSNorm using sigmoid(z) gate for Qwen4 DeltaNet.
  let grid = newDim3(nHeads.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var oPtr = outData; var xPtr = xData; var zPtr = zData; var wPtr = weight
  var nh = nHeads.cint; var hd = headDim.cint; var e = eps.cfloat
  hippoLaunchKernel(gatedRmsNormSigmoidKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(oPtr, xPtr, zPtr, wPtr, nh, hd, e))

# ---------------------------------------------------------------------------
# QSA Sparse Attention Indexer (k-pool cache, scoring, top-K block selection)
# ---------------------------------------------------------------------------

proc storeIdxKRawKernel(idxKCache, kRaw: ptr cfloat,
                        idxDim, startPos, seqLen: cint) {.hippoGlobal.} =
  ## Store raw (unnormed, unrotated) indexer keys into idxKCache[startPos ..< startPos + seqLen].
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * idxDim
  if idx >= total:
    return
  let t = idx div idxDim
  let d = idx mod idxDim
  cast[ptr UncheckedArray[cfloat]](idxKCache)[(startPos + t) * idxDim + d] =
    cast[ptr UncheckedArray[cfloat]](kRaw)[idx]

proc storeIdxKRawPosKernel(idxKCache, kRaw: ptr cfloat, posPtr: ptr cint,
                           idxDim, seqLen: cint) {.hippoGlobal.} =
  ## Store raw indexer keys reading startPos from device posPtr (HIP Graph compatible).
  let startPos = posPtr[]
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * idxDim
  if idx >= total:
    return
  let t = idx div idxDim
  let d = idx mod idxDim
  cast[ptr UncheckedArray[cfloat]](idxKCache)[(startPos + t) * idxDim + d] =
    cast[ptr UncheckedArray[cfloat]](kRaw)[idx]

proc gpuStoreIdxKRawDevPos*(idxKCache, kRaw, posBuf: pointer, idxDim, seqLen: int,
                            stream: HippoStream) =
  ## Append raw indexer keys reading startPos from device posBuf (HIP Graph compatible).
  let total = seqLen * idxDim
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var cp = idxKCache; var kp = kRaw; var pp = posBuf
  var id = idxDim.cint; var sl = seqLen.cint
  hippoLaunchKernel(storeIdxKRawPosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(cp, kp, pp, id, sl))

proc gpuStoreIdxKRaw*(idxKCache, kRaw: pointer, idxDim, startPos, seqLen: int,
                      stream: HippoStream) =
  ## Append raw indexer keys [seqLen, idxDim] into the layer's indexer key cache.
  let total = seqLen * idxDim
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var cp = idxKCache; var kp = kRaw
  var id = idxDim.cint; var sp = startPos.cint; var sl = seqLen.cint
  hippoLaunchKernel(storeIdxKRawKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(cp, kp, id, sp, sl))

template qsaPoolOnePoolBody(outp: ptr UncheckedArray[uint16],
                            raw, nw: ptr UncheckedArray[cfloat],
                            sdata: var array[GpuBlockSize, cfloat],
                            sMean: var array[256, cfloat],
                            p, idxDim, kpool, ropeDim: cint,
                            outBase: int64, eps, freqBase: cfloat, tid: int) =
  let firstPos = p * kpool
  let invKpool = 1.0'f32 / cfloat(kpool)
  var sumSq = 0.0'f32
  var d = cint(tid)
  while d < idxDim:
    var m = 0.0'f32
    var j = 0'i32
    while j < kpool:
      m = m + raw[(firstPos + j) * idxDim + d]
      j = j + 1'i32
    m = m * invKpool
    sMean[d] = m
    sumSq = hippoFmaf(m, m, sumSq)
    d = d + GpuBlockSize.cint
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(idxDim) + eps)

  d = cint(tid)
  while d < idxDim:
    sMean[d] = sMean[d] * invRms * nw[d]
    d = d + GpuBlockSize.cint
  hippoSyncthreads()

  let halfRope = ropeDim shr 1'i32
  let posF = cfloat(firstPos)
  d = cint(tid)
  while d < idxDim:
    var val = sMean[d]
    if d < halfRope:
      let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(d) / cfloat(ropeDim))
      let angle = posF * invFreq
      val = sMean[d] * hippoCos(angle) - sMean[d + halfRope] * hippoSin(angle)
    elif d < ropeDim:
      let pair = d - halfRope
      let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
      let angle = posF * invFreq
      val = sMean[pair] * hippoSin(angle) + sMean[d] * hippoCos(angle)
    outp[outBase + int64(d)] = hippoFloatToHalf(val)
    d = d + GpuBlockSize.cint

proc qsaPoolKeysKernel(pooledOut: ptr uint16, idxKRaw, kNormW: ptr cfloat,
                       idxDim, kpool, ropeDim, nPools: cint,
                       eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Mean-pool raw indexer keys in blocks of kpool, RMSNorm, and apply NeoX RoPE at block start (FP16 output).
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat] # supports idxDim <= 256
  let p = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  if p >= nPools:
    return
  let raw = cast[ptr UncheckedArray[cfloat]](idxKRaw)
  let nw = cast[ptr UncheckedArray[cfloat]](kNormW)
  let outp = cast[ptr UncheckedArray[uint16]](pooledOut)
  qsaPoolOnePoolBody(outp, raw, nw, sdata, sMean, p, idxDim, kpool, ropeDim,
                     int64(p) * int64(idxDim), eps, freqBase, tid)

proc qsaPoolKeysRangeKernel(pooledOut: ptr uint16, idxKRaw, kNormW: ptr cfloat,
                            idxDim, kpool, ropeDim, startPool, nPools: cint,
                            eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Mean-pool, RMSNorm, and RoPE-rotate only pools [startPool ..< startPool + nPools] (FP16 output).
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]
  let rel = cint(blockIdx.x)
  if rel >= nPools:
    return
  let p = startPool + rel
  let tid = int(threadIdx.x)
  let raw = cast[ptr UncheckedArray[cfloat]](idxKRaw)
  let nw = cast[ptr UncheckedArray[cfloat]](kNormW)
  let outp = cast[ptr UncheckedArray[uint16]](pooledOut)
  qsaPoolOnePoolBody(outp, raw, nw, sdata, sMean, p, idxDim, kpool, ropeDim,
                     int64(p) * int64(idxDim), eps, freqBase, tid)

proc storeIdxKRawAndPool1DevPosKernel(idxKCache: ptr cfloat, pooledOut: ptr uint16,
                                      kRaw, kNormW: ptr cfloat,
                                      posPtr: ptr cint,
                                      idxDim, kpool, ropeDim: cint,
                                      eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Fused single-token raw indexer key store + O(1) incremental FP16 pool update at pool boundary.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]
  let pos = posPtr[]
  let tid = int(threadIdx.x)
  let raw = cast[ptr UncheckedArray[cfloat]](idxKCache)
  let src = cast[ptr UncheckedArray[cfloat]](kRaw)
  var d = cint(tid)
  while d < idxDim:
    raw[pos * idxDim + d] = src[d]
    d = d + GpuBlockSize.cint
  if ((pos + 1'i32) mod kpool) != 0'i32:
    return
  let p = (pos + 1'i32) div kpool - 1'i32
  let nw = cast[ptr UncheckedArray[cfloat]](kNormW)
  let outp = cast[ptr UncheckedArray[uint16]](pooledOut)
  qsaPoolOnePoolBody(outp, raw, nw, sdata, sMean, p, idxDim, kpool, ropeDim,
                     int64(p) * int64(idxDim), eps, freqBase, tid)

proc qsaPoolKeysIncDevPosKernel(pooledOut: ptr uint16, idxKRaw, kNormW: ptr cfloat, posBuf: ptr cint,
                                idxDim, kpool, ropeDim, seqLen: cint,
                                eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Graph-captureable O(seqLen/kpool) incremental FP16 pool update for [posBuf[0] ..< posBuf[0]+seqLen].
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]
  let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
  let firstPool = startPos div kpool
  let lastPoolExcl = (startPos + seqLen) div kpool
  let p = firstPool + cint(blockIdx.x)
  if p >= lastPoolExcl:
    return
  let tid = int(threadIdx.x)
  let raw = cast[ptr UncheckedArray[cfloat]](idxKRaw)
  let nw = cast[ptr UncheckedArray[cfloat]](kNormW)
  let outp = cast[ptr UncheckedArray[uint16]](pooledOut)
  qsaPoolOnePoolBody(outp, raw, nw, sdata, sMean, p, idxDim, kpool, ropeDim,
                     int64(p) * int64(idxDim), eps, freqBase, tid)

proc gpuQsaPoolKeysRange*(pooledOut, idxKRaw, kNormW: pointer,
                          idxDim, kpool, ropeDim, startPool, nPools: int,
                          eps, freqBase: float32, stream: HippoStream) =
  ## Incrementally build pooled/normed/RoPE indexer keys for pools [startPool ..< startPool+nPools].
  if nPools <= 0:
    return
  let grid = newDim3(nPools.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var po = pooledOut; var raw = idxKRaw; var nw = kNormW
  var id = idxDim.cint; var kp = kpool.cint; var rd = ropeDim.cint
  var sp = startPool.cint; var np = nPools.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(qsaPoolKeysRangeKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(po, raw, nw, id, kp, rd, sp, np, e, fb))

proc gpuStoreIdxKRawAndPool1DevPos*(idxKCache, pooledOut, kRaw, kNormW, posBuf: pointer,
                                    idxDim, kpool, ropeDim: int,
                                    eps, freqBase: float32, stream: HippoStream) =
  ## Fused single-token raw indexer key store + O(1) incremental pool update (HIP Graph safe).
  let grid = newDim3(1'u32)
  let blk = newDim3(GpuBlockSize.uint32)
  var cp = idxKCache; var po = pooledOut; var kp = kRaw; var nw = kNormW; var pb = posBuf
  var id = idxDim.cint; var kpl = kpool.cint; var rd = ropeDim.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(storeIdxKRawAndPool1DevPosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(cp, po, kp, nw, pb, id, kpl, rd, e, fb))

proc gpuQsaPoolKeysIncDevPos*(pooledOut, idxKRaw, kNormW, posBuf: pointer,
                              idxDim, kpool, ropeDim, seqLen: int,
                              eps, freqBase: float32, stream: HippoStream) =
  ## Graph-captureable incremental QSA key pooling for seqLen newly stored tokens.
  if seqLen <= 0 or kpool <= 0:
    return
  let maxNewPools = (seqLen + kpool - 1) div kpool + 1
  let grid = newDim3(maxNewPools.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var po = pooledOut; var raw = idxKRaw; var nw = kNormW; var pb = posBuf
  var id = idxDim.cint; var kp = kpool.cint; var rd = ropeDim.cint; var sl = seqLen.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(qsaPoolKeysIncDevPosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(po, raw, nw, pb, id, kp, rd, sl, e, fb))

proc gpuQsaPoolKeys*(pooledOut, idxKRaw, kNormW: pointer,
                     idxDim, kpool, ropeDim, nPools: int,
                     eps, freqBase: float32, stream: HippoStream) =
  ## Build pooled, RMS-normed, and RoPE-rotated indexer keys for all nPools complete blocks.
  if nPools <= 0:
    return
  let grid = newDim3(nPools.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var po = pooledOut; var raw = idxKRaw; var nw = kNormW
  var id = idxDim.cint; var kp = kpool.cint; var rd = ropeDim.cint; var np = nPools.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(qsaPoolKeysKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(po, raw, nw, id, kp, rd, np, e, fb))

proc qsaFloatToOrderedU32(x: cfloat): uint32 {.hippoDevice, inline.} =
  ## Map finite IEEE-754 float32 to order-preserving uint32 (normalizing -0.0 to +0.0).
  let fx = if x == 0.0'f32: 0.0'f32 else: x
  let u = cast[uint32](fx)
  if (u and 0x80000000'u32) != 0'u32:
    not u
  else:
    u xor 0x80000000'u32

template qsaBlockInclusiveScan256(valExpr: int32, tidExpr: int,
                                  sScanArr: untyped, sWarpSumArr: untyped,
                                  outInclVar, outTotalVar: var int32) =
  when HippoWarpSize >= 32:
    block:
      let warpId = tidExpr shr 5
      let lane = tidExpr and 31
      var v = valExpr
      var step = 1'i32
      while step < 32'i32:
        let src = if lane >= step: lane - step else: 0
        let other = int32(hippoShfl(cint(v), src))
        if lane >= step:
          v = v + other
        step = step shl 1'i32
      if lane == 31:
        sWarpSumArr[warpId] = v
      hippoSyncthreads()
      if warpId == 0:
        var ws = if lane < GpuWarpsPerBlock: sWarpSumArr[lane] else: 0'i32
        var wstep = 1'i32
        while wstep < GpuWarpsPerBlock.cint:
          let wsrc = if lane >= wstep: lane - wstep else: 0
          let wother = int32(hippoShfl(cint(ws), wsrc))
          if lane >= wstep:
            ws = ws + wother
          wstep = wstep shl 1'i32
        if lane < GpuWarpsPerBlock:
          sWarpSumArr[lane] = ws
      hippoSyncthreads()
      let warpBase = if warpId > 0: sWarpSumArr[warpId - 1] else: 0'i32
      outInclVar = v + warpBase
      outTotalVar = sWarpSumArr[GpuWarpsPerBlock - 1]
      hippoSyncthreads()
  else:
    block:
      sScanArr[tidExpr] = valExpr
      hippoSyncthreads()
      if tidExpr == 0:
        var acc = 0'i32
        var i = 0
        while i < GpuBlockSize:
          acc = acc + sScanArr[i]
          sScanArr[i] = acc
          i = i + 1
      hippoSyncthreads()
      outInclVar = sScanArr[tidExpr]
      outTotalVar = sScanArr[GpuBlockSize - 1]
      hippoSyncthreads()

template qsaTopKSelectBody(selArr, scoresArr: untyped,
                           sBaseExpr, oBaseExpr, nPoolsExpr, nTopPoolsExpr: cint,
                           tidExpr: int) =
  ## Exact 4-pass 8-bit descending radix Top-K with smallest-poolId tie-breaking and ascending emit.
  var sHist {.hippoShared.}: array[256, int32]
  when HippoWarpSize < 32:
    var sScan {.hippoShared.}: array[GpuBlockSize, int32]
  else:
    let sScan = 0'i32
  var sWarpSum {.hippoShared.}: array[GpuWarpsPerBlock, int32]
  var sState {.hippoShared.}: array[4, uint32]
  if nTopPoolsExpr > 0'i32:
    var prefix = 0'u32
    var prefixMask = 0'u32
    var remaining = int32(nTopPoolsExpr)
    var allValid = false
    var passIdx = 0'i32
    while passIdx < 4'i32:
      let shift = uint32((3'i32 - passIdx) * 8'i32)
      sHist[tidExpr] = 0'i32
      if tidExpr == 0:
        sState[0] = 0'u32
        sState[1] = 0'u32
        sState[2] = 0'u32
        sState[3] = 0'u32
      hippoSyncthreads()

      var p = cint(tidExpr)
      while p < nPoolsExpr:
        let v = scoresArr[sBaseExpr + p]
        if v > -1e30'f32:
          let key = qsaFloatToOrderedU32(v)
          if (key and prefixMask) == prefix:
            let b = int((key shr shift) and 0xFF'u32)
            discard hippoAtomicAdd(addr sHist[b], 1'i32)
        p = p + GpuBlockSize.cint
      hippoSyncthreads()

      let revBucket = 255 - tidExpr
      let cnt = sHist[revBucket]
      var incl = 0'i32
      var total = 0'i32
      qsaBlockInclusiveScan256(cnt, tidExpr, sScan, sWarpSum, incl, total)
      let excl = incl - cnt
      if passIdx == 0'i32 and total <= remaining:
        if tidExpr == 0:
          sState[2] = 1'u32
          sState[3] = uint32(total)
      elif excl < remaining and incl >= remaining:
        sState[0] = uint32(revBucket)
        sState[1] = uint32(excl)
      hippoSyncthreads()

      let stopFlag = sState[2]
      let winBucket = sState[0]
      let winExcl = int32(sState[1])
      hippoSyncthreads()

      if stopFlag != 0'u32:
        allValid = true
        break
      prefix = prefix or (winBucket shl shift)
      prefixMask = prefixMask or (0xFF'u32 shl shift)
      remaining = remaining - winExcl
      passIdx = passIdx + 1'i32

    if allValid:
      var outSoFar = 0'i32
      var chunkBase = 0'i32
      while chunkBase < nPoolsExpr:
        let p = chunkBase + cint(tidExpr)
        let isValid = p < nPoolsExpr and scoresArr[sBaseExpr + p] > -1e30'f32
        let flag = if isValid: 1'i32 else: 0'i32
        var incl = 0'i32
        var chunkTot = 0'i32
        qsaBlockInclusiveScan256(flag, tidExpr, sScan, sWarpSum, incl, chunkTot)
        if isValid:
          selArr[oBaseExpr + cint(outSoFar + incl - 1'i32)] = int32(p)
        outSoFar = outSoFar + chunkTot
        chunkBase = chunkBase + GpuBlockSize.cint
      var k = cint(outSoFar) + cint(tidExpr)
      while k < nTopPoolsExpr:
        selArr[oBaseExpr + k] = -1'i32
        k = k + GpuBlockSize.cint
    else:
      let threshKey = prefix
      var gtSoFar = 0'i32
      var eqSoFar = 0'i32
      var chunkBase = 0'i32
      while chunkBase < nPoolsExpr:
        let p = chunkBase + cint(tidExpr)
        let isValid = p < nPoolsExpr and scoresArr[sBaseExpr + p] > -1e30'f32
        let key = if isValid: qsaFloatToOrderedU32(scoresArr[sBaseExpr + p]) else: 0'u32
        let isGt = isValid and key > threshKey
        let isEq = isValid and key == threshKey
        let packed = (if isGt: 1'i32 shl 16'i32 else: 0'i32) or (if isEq: 1'i32 else: 0'i32)
        var packedIncl = 0'i32
        var packedTot = 0'i32
        qsaBlockInclusiveScan256(packed, tidExpr, sScan, sWarpSum, packedIncl, packedTot)
        let gtIncl = packedIncl shr 16'i32
        let eqIncl = packedIncl and 0xFFFF'i32
        let gtExcl = gtIncl - (if isGt: 1'i32 else: 0'i32)
        let eqExcl = eqIncl - (if isEq: 1'i32 else: 0'i32)
        let eqBefore = eqSoFar + eqExcl
        let takeEq = isEq and eqBefore < remaining
        if isGt or takeEq:
          let takenEqBefore = if eqBefore < remaining: eqBefore else: remaining
          let outPos = gtSoFar + gtExcl + takenEqBefore
          selArr[oBaseExpr + cint(outPos)] = int32(p)
        gtSoFar = gtSoFar + (packedTot shr 16'i32)
        eqSoFar = eqSoFar + (packedTot and 0xFFFF'i32)
        let eqUsed = if eqSoFar < remaining: eqSoFar else: remaining
        if gtSoFar + eqUsed >= int32(nTopPoolsExpr):
          break
        chunkBase = chunkBase + GpuBlockSize.cint

proc qsaScorePoolsKernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16,
                         nIdxHead, idxDim, kpool, startPos, nPools: cint,
                         scale: cfloat) {.hippoGlobal.} =
  ## Score each candidate FP16 pool block for query token t using sum_h relu(dot(q_h, k_pool)) * scale.
  let t = cint(blockIdx.y)
  let p = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if p >= nPools:
    return
  let qPos = startPos + t
  let blockLastPos = (p + 1'i32) * kpool - 1'i32
  let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
  # Only complete pools strictly before or up to qPos are eligible; incomplete tail is always attended.
  if blockLastPos > qPos:
    scores[t * nPools + p] = -1e30'f32
    return
  let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
  let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
  let kBase = p * idxDim
  var total = 0.0'f32
  var h = 0'i32
  while h < nIdxHead:
    let qBase = (t * nIdxHead + h) * idxDim
    var dot = 0.0'f32
    var d = 0'i32
    while d < idxDim:
      dot = hippoFmaf(qArr[qBase + d], hippoHalfToFloat(kArr[kBase + d]), dot)
      d = d + 1'i32
    if dot > 0.0'f32:
      total = total + dot * scale
    h = h + 1'i32
  scores[t * nPools + p] = total

when HippoWarpSize >= 32:
  template loadPooledK4Fp16(kArr: untyped, kOffExpr: int64, k0, k1, k2, k3: var cfloat) =
    when declared(hippoLoadU64):
      let pk = hippoLoadU64(cast[ptr uint8](addr kArr[kOffExpr]))
      k0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
      k1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
      k2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
      k3 = hippoHalfToFloat(uint16(pk shr 48'u64))
    else:
      k0 = hippoHalfToFloat(kArr[kOffExpr])
      k1 = hippoHalfToFloat(kArr[kOffExpr + 1'i64])
      k2 = hippoHalfToFloat(kArr[kOffExpr + 2'i64])
      k3 = hippoHalfToFloat(kArr[kOffExpr + 3'i64])

  template qsaScoreOnePoolWarp(scoresArr, qArr, kArr: untyped,
                               outOffExpr: cint, qTokOffExpr: cint, kBaseExpr: int64,
                               nIdxHeadExpr, idxDimExpr, laneExpr: cint, scaleExpr: cfloat) =
    var total = 0.0'f32
    if idxDimExpr == 128'i32:
      var k0, k1, k2, k3: cfloat
      let kOff = kBaseExpr + int64(laneExpr * 4'i32)
      loadPooledK4Fp16(kArr, kOff, k0, k1, k2, k3)
      var h = 0'i32
      while h < nIdxHeadExpr:
        let qOff = (qTokOffExpr + h) * 128'i32 + laneExpr * 4'i32
        var q0, q1, q2, q3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr qArr[qOff], q0, q1, q2, q3)
        else:
          q0 = qArr[qOff]; q1 = qArr[qOff + 1'i32]; q2 = qArr[qOff + 2'i32]; q3 = qArr[qOff + 3'i32]
        let dot = warpReduceSum(hippoFmaf(q0, k0, hippoFmaf(q1, k1, hippoFmaf(q2, k2, q3 * k3))))
        if laneExpr == 0'i32 and dot > 0.0'f32:
          total = total + dot * scaleExpr
        h = h + 1'i32
    else:
      var h = 0'i32
      while h < nIdxHeadExpr:
        let qBase = (qTokOffExpr + h) * idxDimExpr
        var acc = 0.0'f32
        var d = laneExpr * 4'i32
        while d < idxDimExpr:
          var q0, q1, q2, q3, k0, k1, k2, k3: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr qArr[qBase + d], q0, q1, q2, q3)
          else:
            q0 = qArr[qBase + d]; q1 = qArr[qBase + d + 1'i32]
            q2 = qArr[qBase + d + 2'i32]; q3 = qArr[qBase + d + 3'i32]
          loadPooledK4Fp16(kArr, kBaseExpr + int64(d), k0, k1, k2, k3)
          acc = hippoFmaf(q0, k0, hippoFmaf(q1, k1, hippoFmaf(q2, k2, hippoFmaf(q3, k3, acc))))
          d = d + 128'i32
        let dot = warpReduceSum(acc)
        if laneExpr == 0'i32 and dot > 0.0'f32:
          total = total + dot * scaleExpr
        h = h + 1'i32
    if laneExpr == 0'i32:
      scoresArr[outOffExpr] = total

  proc qsaScorePoolsWarpKernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16,
                               nIdxHead, idxDim, kpool, startPos, nPools: cint,
                               scale: cfloat) {.hippoGlobal.} =
    ## Warp-coalesced FP16 QSA pool scorer (1 warp per pool, 8 pools per block).
    let tid = int(threadIdx.x)
    let warpId = cint(tid shr 5)
    let lane = cint(tid and 31)
    let t = cint(blockIdx.y)
    let p = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if p >= nPools:
      return
    let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
    let qPos = startPos + t
    let blockLastPos = (p + 1'i32) * kpool - 1'i32
    if blockLastPos > qPos:
      if lane == 0'i32:
        scores[t * nPools + p] = -1e30'f32
      return
    let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
    let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
    qsaScoreOnePoolWarp(scores, qArr, kArr, t * nPools + p, t * nIdxHead,
                        int64(p) * int64(idxDim), nIdxHead, idxDim, lane, scale)

  when HasWmma16:
    const QsaWmmaStride128 = 136

    proc qsaScorePoolsWmma128Kernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16,
                                    nIdxHead, kpool, startPos, seqLen, nPools: cint,
                                    scale: cfloat) {.hippoGlobal.} =
      ## Opt #90/#145/#206: 128T (4-warp) 64x64 WMMA QSA pool scorer (CUDA: Swz128 0-bank-conflict ldmatrix + 0-SHFL native epilogue).
      const Stride128 = when HippoRuntime == "CUDA": 128 else: QsaWmmaStride128
      var sK {.hippoShared16.}: array[64 * Stride128, uint16]
      var sQ {.hippoShared16.}: array[64 * Stride128, uint16]
      let pBase = cint(blockIdx.x) * 64'i32
      let tBase = cint(blockIdx.y) * 64'i32
      let tid = cint(threadIdx.x)
      let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
      if (pBase + 1'i32) * kpool - 1'i32 > startPos + min(seqLen - 1'i32, tBase + 63'i32):
        var idx = tid
        while idx < 64'i32 * 64'i32:
          let ti = idx shr 6'i32
          let pi = idx and 63'i32
          let gt = tBase + ti
          let gp = pBase + pi
          if gt < seqLen and gp < nPools:
            scores[gt * nPools + gp] = -1e30'f32
          idx = idx + 128'i32
        return

      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      when HippoRuntime != "CUDA":
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32
      let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
      let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
      let ldRow0 = tid shr 5'i32
      let ldCol = (tid and 31'i32) * 4'i32
      var r = ldRow0
      while r < 64'i32:
        let gp = pBase + r
        let colDst = when HippoRuntime == "CUDA": int(ldCol) xor ((int(r) and 7) shl 3) else: int(ldCol)
        let dOff = int(r) * Stride128 + colDst
        if gp < nPools:
          when declared(hippoLoadU64Aligned):
            cast[ptr uint64](addr sK[dOff])[] = hippoLoadU64Aligned(cast[ptr uint8](addr kArr[int64(gp) * 128'i64 + int64(ldCol)]))
          elif declared(hippoLoadU64):
            cast[ptr uint64](addr sK[dOff])[] = hippoLoadU64(cast[ptr uint8](addr kArr[int64(gp) * 128'i64 + int64(ldCol)]))
          else:
            let kOff = int64(gp) * 128'i64 + int64(ldCol)
            sK[dOff + 0] = kArr[kOff + 0]; sK[dOff + 1] = kArr[kOff + 1]
            sK[dOff + 2] = kArr[kOff + 2]; sK[dOff + 3] = kArr[kOff + 3]
        else:
          cast[ptr uint64](addr sK[dOff])[] = 0'u64
        r = r + 4'i32

      when HippoRuntime != "CUDA":
        let kTile0 = int(warpM * 32'i32) * Stride128
        let kTile1 = int(warpM * 32'i32 + 16'i32) * Stride128
        let qTile0 = int(warpN * 32'i32) * Stride128
        let qTile1 = int(warpN * 32'i32 + 16'i32) * Stride128
      let kRowBase = int(warpM * 32'i32)
      let qRowBase = int(warpN * 32'i32)
      var tot00 = hippoWmmaZeroF32(); var tot01 = hippoWmmaZeroF32()
      var tot10 = hippoWmmaZeroF32(); var tot11 = hippoWmmaZeroF32()
      var fA0 {.noinit.}: HippoWmmaTileFrag; var fA1 {.noinit.}: HippoWmmaTileFrag
      var fB0 {.noinit.}: HippoWmmaTileFrag; var fB1 {.noinit.}: HippoWmmaTileFrag

      var h = 0'i32
      while h < nIdxHead:
        var tr = ldRow0
        while tr < 64'i32:
          let gt = tBase + tr
          let colDst = when HippoRuntime == "CUDA": int(ldCol) xor ((int(tr) and 7) shl 3) else: int(ldCol)
          let dOff = int(tr) * Stride128 + colDst
          if gt < seqLen:
            var a, b, c, d: cfloat
            when declared(hippoLoadF32x4Aligned):
              hippoLoadF32x4Aligned(addr qArr[(gt * nIdxHead + h) * 128'i32 + ldCol], a, b, c, d)
            else:
              hippoLoadF32x4(addr qArr[(gt * nIdxHead + h) * 128'i32 + ldCol], a, b, c, d)
            when HippoRuntime == "CUDA" and declared(wmmaPackHalf4Dev):
              cast[ptr uint64](addr sQ[dOff])[] = wmmaPackHalf4Dev(a, b, c, d)
            else:
              sQ[dOff + 0] = hippoFloatToHalf(a); sQ[dOff + 1] = hippoFloatToHalf(b)
              sQ[dOff + 2] = hippoFloatToHalf(c); sQ[dOff + 3] = hippoFloatToHalf(d)
          else:
            cast[ptr uint64](addr sQ[dOff])[] = 0'u64
          tr = tr + 4'i32
        hippoSyncthreads()

        var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
        var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
        template stepD(ko: static int) =
          when HippoRuntime == "CUDA":
            wmmaLoadTile16Swz128(fA0, addr sK[0], kRowBase, ko)
            wmmaLoadTile16Swz128(fA1, addr sK[0], kRowBase + 16, ko)
            wmmaLoadTile16Swz128(fB0, addr sQ[0], qRowBase, ko)
            wmmaLoadTile16Swz128(fB1, addr sQ[0], qRowBase + 16, ko)
          else:
            wmmaLoadTile16(fA0, addr sK[kTile0 + ko], Stride128, lane16)
            wmmaLoadTile16(fA1, addr sK[kTile1 + ko], Stride128, lane16)
            wmmaLoadTile16(fB0, addr sQ[qTile0 + ko], Stride128, lane16)
            wmmaLoadTile16(fB1, addr sQ[qTile1 + ko], Stride128, lane16)
          c00 = wmmaMmaNative(fB0, fA0, c00)
          c01 = wmmaMmaNative(fB1, fA0, c01)
          c10 = wmmaMmaNative(fB0, fA1, c10)
          c11 = wmmaMmaNative(fB1, fA1, c11)
        stepD(0); stepD(16); stepD(32); stepD(48)
        stepD(64); stepD(80); stepD(96); stepD(112)
        hippoSyncthreads()

        template addRelu(totV: var HippoWmmaFloat8, curV: HippoWmmaFloat8) =
          for i in 0 ..< 8:
            let v = hippoWmmaGetF32(curV, i)
            if v > 0.0'f32:
              hippoWmmaSetF32(totV, i, hippoWmmaGetF32(totV, i) + v * scale)
        addRelu(tot00, c00); addRelu(tot01, c01); addRelu(tot10, c10); addRelu(tot11, c11)
        h = h + 1'i32

      when HippoRuntime == "CUDA":
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        template emitNatCell(t, gp: cint, val: cfloat) =
          if t < seqLen and gp < nPools:
            let blkLast = (gp + 1'i32) * kpool - 1'i32
            scores[t * nPools + gp] = if blkLast > startPos + t: -1e30'f32 else: val
        template emitNatTile(tOff, pOff: cint, cv: HippoWmmaFloat8) =
          let t0 = tBase + tOff + cg
          let t1 = t0 + 8'i32
          let gp0 = pBase + pOff + ct2
          let gp1 = gp0 + 1'i32
          let gp2 = gp0 + 8'i32
          let gp3 = gp2 + 1'i32
          emitNatCell(t0, gp0, hippoWmmaGetF32(cv, 0))
          emitNatCell(t0, gp1, hippoWmmaGetF32(cv, 1))
          emitNatCell(t1, gp0, hippoWmmaGetF32(cv, 2))
          emitNatCell(t1, gp1, hippoWmmaGetF32(cv, 3))
          emitNatCell(t0, gp2, hippoWmmaGetF32(cv, 4))
          emitNatCell(t0, gp3, hippoWmmaGetF32(cv, 5))
          emitNatCell(t1, gp2, hippoWmmaGetF32(cv, 6))
          emitNatCell(t1, gp3, hippoWmmaGetF32(cv, 7))
        let wTB = warpN * 32'i32
        let wPB = warpM * 32'i32
        emitNatTile(wTB, wPB, tot00)
        emitNatTile(wTB + 16'i32, wPB, tot01)
        emitNatTile(wTB, wPB + 16'i32, tot10)
        emitNatTile(wTB + 16'i32, wPB + 16'i32, tot11)
      else:
        wmmaFinalizeAcc(tot00); wmmaFinalizeAcc(tot01)
        wmmaFinalizeAcc(tot10); wmmaFinalizeAcc(tot11)
        template emitTile(pOff: cint, cv0, cv1: HippoWmmaFloat8) =
          let gp = pBase + warpM * 32'i32 + pOff + lane16
          if gp < nPools:
            let blkLast = (gp + 1'i32) * kpool - 1'i32
            for i in 0 ..< 8:
              let t0 = tBase + warpN * 32'i32 + laneHi + cint(i * 2)
              if t0 < seqLen:
                scores[t0 * nPools + gp] = if blkLast > startPos + t0: -1e30'f32 else: hippoWmmaGetF32(cv0, i)
              let t1 = tBase + warpN * 32'i32 + 16'i32 + laneHi + cint(i * 2)
              if t1 < seqLen:
                scores[t1 * nPools + gp] = if blkLast > startPos + t1: -1e30'f32 else: hippoWmmaGetF32(cv1, i)
        emitTile(0'i32, tot00, tot01)
        emitTile(16'i32, tot10, tot11)

proc qsaTopKPoolsKernel(selPoolsOut: ptr int32, scoresIn: ptr cfloat,
                        nPools, nTopPools: cint) {.hippoGlobal.} =
  ## Exact 4-pass 8-bit radix Top-K pool selection per token with ascending poolId emit.
  let t = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let scores = cast[ptr UncheckedArray[cfloat]](scoresIn)
  let sel = cast[ptr UncheckedArray[int32]](selPoolsOut)
  let sBase = t * nPools
  let oBase = t * nTopPools
  qsaTopKSelectBody(sel, scores, sBase, oBase, nPools, nTopPools, tid)

proc attentionQsaSparseKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                              selPools: ptr int32,
                              nHead, nHeadKv, headDim, startPos, kpool, nTopPools: cint,
                              scale: cfloat) {.hippoGlobal.} =
  ## Sparse QSA GQA attention over FP16 KV cache for top selected pool blocks plus causal tail.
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
  let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let kArr = cast[ptr UncheckedArray[uint16]](kCache)
  let vArr = cast[ptr UncheckedArray[uint16]](vCache)
  let sel = cast[ptr UncheckedArray[int32]](selPools)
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
  var stepIdx = 0'i32

  var spIdx = 0'i32
  while spIdx < nTopPools:
    let poolId = sel[t * nTopPools + spIdx]
    if poolId >= 0'i32:
      var j = 0'i32
      while j < kpool:
        let kp = poolId * kpool + j
        if kp <= maxKeyPos:
          attnStepFp16(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                       q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                       maxScore, sumExp, acc0, acc1, acc2, acc3)
          stepIdx = stepIdx + 1'i32
        j = j + 1'i32
    spIdx = spIdx + 1'i32

  var kp = tailStart
  while kp <= maxKeyPos:
    attnStepFp16(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                 q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                 maxScore, sumExp, acc0, acc1, acc2, acc3)
    stepIdx = stepIdx + 1'i32
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

proc attentionQsaSparseQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                selPools: ptr int32,
                                nHead, nHeadKv, headDim, startPos, kpool, nTopPools: cint,
                                kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
  ## Sparse QSA GQA attention over split-layout Q8_0 KV cache (fallback / SIMPLE).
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
  let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let sel = cast[ptr UncheckedArray[int32]](selPools)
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
  var stepIdx = 0'i32
  var spIdx = 0'i32
  while spIdx < nTopPools:
    let poolId = sel[t * nTopPools + spIdx]
    if poolId >= 0'i32:
      var j = 0'i32
      while j < kpool:
        let kp = poolId * kpool + j
        if kp <= maxKeyPos:
          attnStepQ8(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                     q0, q1, q2, q3, kCache, vCache, kvScaleOffBytes, sBuf, scale,
                     maxScore, sumExp, acc0, acc1, acc2, acc3)
          stepIdx = stepIdx + 1'i32
        j = j + 1'i32
    spIdx = spIdx + 1'i32

  var kp = tailStart
  while kp <= maxKeyPos:
    attnStepQ8(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
               q0, q1, q2, q3, kCache, vCache, kvScaleOffBytes, sBuf, scale,
               maxScore, sumExp, acc0, acc1, acc2, acc3)
    stepIdx = stepIdx + 1'i32
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

when HippoWarpSize >= 32:
  proc attentionQsaSparse8WarpKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                     selPools: ptr int32,
                                     nHead, nHeadKv, headDim, startPos, kpool, nTopPools: cint,
                                     scale: cfloat) {.hippoGlobal.} =
    ## Zero-inner-barrier 8-warp Flash-Decoding sparse QSA attention for headDim <= 256.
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
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](kCache)
    let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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

    let selBase = t * nTopPools
    var spIdx = cint(warpId)
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        let kpBase = poolId * kpool
        var j = 0'i32
        while j < kpool:
          let kp = kpBase + j
          if kp <= maxKeyPos:
            attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                             q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          j = j + 1'i32
      spIdx = spIdx + GpuWarpsPerBlock.cint

    var kp = tailStart + cint(warpId)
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

  proc attentionQsaSparseSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                     kCache, vCache: ptr uint16,
                                     selPools: ptr int32,
                                     nHead, nHeadKv, headDim, startPos, kpool, nTopPools, nSplits: cint,
                                     scale: cfloat) {.hippoGlobal.} =
    ## Split-K 8-warp Flash-Decoding sparse QSA attention phase 1 for headDim <= 256.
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
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](kCache)
    let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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
    let selBase = t * nTopPools
    var spIdx = s * GpuWarpsPerBlock.cint + cint(warpId)
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        let kpBase = poolId * kpool
        var j = 0'i32
        while j < kpool:
          let kp = kpBase + j
          if kp <= maxKeyPos:
            attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                             q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          j = j + 1'i32
      spIdx = spIdx + step

    var kp = tailStart + s * GpuWarpsPerBlock.cint + cint(warpId)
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

  when declared(hippoLoadU64):
    template gqa8QsaSparseLoop(kArr, vArr, sel, sK, sV, sValid, lane, warpId,
                               kvDim, kvHeadOff, b0, b1,
                               q0, q1, q2, q3, q4, q5, q6, q7, scale,
                               wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                               selBase, nTopPools, maxKeyPos, tailStart, s, nSplits: untyped) =
      ## Cooperative 2-pool (8-KV) uint64 LDS loop for QSA sparse attention (kpool=4, headDim=256, kvGroup=8).
      block:
        let myW0 = warpId * Gqa8LdsStrideU64 + lane
        let myW1 = myW0 + 32
        let pChunk = (nTopPools + nSplits - 1'i32) div nSplits
        let pStart = s * pChunk
        var pEnd = pStart + pChunk
        if pEnd > nTopPools: pEnd = nTopPools
        let pSlotOff = cint(warpId shr 2)
        let inPool = cint(warpId and 3)
        var pIdx = pStart
        while pIdx < pEnd:
          let curP = pIdx + pSlotOff
          var myValid = 0'i32
          if curP < pEnd:
            let poolId = sel[selBase + curP]
            if poolId >= 0'i32:
              let kp = poolId * 4'i32 + inPool
              if kp <= maxKeyPos:
                let kb = kp * kvDim + kvHeadOff
                sK[myW0] = hippoLoadU64(cast[ptr uint8](addr kArr[kb + b0]))
                sK[myW1] = hippoLoadU64(cast[ptr uint8](addr kArr[kb + b1]))
                sV[myW0] = hippoLoadU64(cast[ptr uint8](addr vArr[kb + b0]))
                sV[myW1] = hippoLoadU64(cast[ptr uint8](addr vArr[kb + b1]))
                myValid = 1'i32
          if lane == 0:
            sValid[warpId] = myValid
          hippoSyncthreads()

          let allValid = (sValid[0] and sValid[1] and sValid[2] and sValid[3] and
                          sValid[4] and sValid[5] and sValid[6] and sValid[7]) != 0'i32
          if allValid:
            gqa8LdsScoreTile8(sK, sV, lane, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                              wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          else:
            var m = 0
            while m < 8:
              if sValid[m] != 0'i32:
                gqa8LdsScoreOne(sK, sV, lane, m, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
              m += 1
          hippoSyncthreads()
          pIdx = pIdx + 2'i32

        if s == 0'i32:
          var kp = tailStart
          while kp <= maxKeyPos:
            attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, true, true,
                             q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
            kp = kp + 1'i32

    proc attentionQsaSparseGqa8LdsSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                              kCache, vCache: ptr uint16,
                                              selPools: ptr int32,
                                              nHead, nHeadKv, headDim, startPos, kpool, nTopPools, nSplits: cint,
                                              scale: cfloat) {.hippoGlobal.} =
      ## GQA-8 cooperative LDS-T8 QSA sparse split-K FlashDecoding (kpool=4, headDim=256).
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sValid {.hippoShared.}: array[8, int32]
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qBase = (t * nHead + h) * headDim
      let maxKeyPos = startPos + t
      let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
      let sel = cast[ptr UncheckedArray[int32]](selPools)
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

      let selBase = t * nTopPools
      gqa8QsaSparseLoop(kArr, vArr, sel, sK, sV, sValid, lane, warpId,
                        kvDim, kvHeadOff, b0, b1,
                        q0, q1, q2, q3, q4, q5, q6, q7, scale,
                        wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                        selBase, nTopPools, maxKeyPos, tailStart, s, nSplits)

      let slot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[slot] = wMax; pSum[slot] = wSum
      let accBase = slot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

    template gqa8QsaSparseLoopQ8(kBasePtr, vBasePtr, kvScaleOffBytes, sel, sK, sV, sKS, sVS, sValid, lane, warpId,
                                 kvDim, kvHeadOff, b0, b1,
                                 q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                 wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                                 selBase, nTopPools, maxKeyPos, tailStart, s, nSplits: untyped) =
      ## Opt #146: Cooperative 2-pool (8-KV) direct-Q8 uint32 LDS loop for QSA sparse attention over Q8_0 KV cache.
      block:
        let kBytes = cast[ptr UncheckedArray[uint8]](kBasePtr)
        let vBytes = cast[ptr UncheckedArray[uint8]](vBasePtr)
        let kSc = cast[ptr UncheckedArray[uint16]](cast[uint](kBasePtr) + uint(kvScaleOffBytes))
        let vSc = cast[ptr UncheckedArray[uint16]](cast[uint](vBasePtr) + uint(kvScaleOffBytes))
        let myW0 = warpId * Gqa8LdsStrideU32 + lane
        let myW1 = myW0 + 32
        let pChunk = (nTopPools + nSplits - 1'i32) div nSplits
        let pStart = s * pChunk
        var pEnd = pStart + pChunk
        if pEnd > nTopPools: pEnd = nTopPools
        let pSlotOff = cint(warpId shr 2)
        let inPool = cint(warpId and 3)
        var pIdx = pStart
        while pIdx < pEnd:
          let curP = pIdx + pSlotOff
          var myValid = 0'i32
          if curP < pEnd:
            let poolId = sel[selBase + curP]
            if poolId >= 0'i32:
              let kp = poolId * 4'i32 + inPool
              if kp <= maxKeyPos:
                let kb = int64(kp) * int64(kvDim) + int64(kvHeadOff)
                sK[myW0] = hippoLoadU32(addr kBytes[kb + int64(b0)])
                sK[myW1] = hippoLoadU32(addr kBytes[kb + int64(b1)])
                sV[myW0] = hippoLoadU32(addr vBytes[kb + int64(b0)])
                sV[myW1] = hippoLoadU32(addr vBytes[kb + int64(b1)])
                if lane < 8:
                  let scBase = kb shr 5
                  sKS[warpId * 8 + lane] = hippoHalfToFloat(kSc[scBase + int64(lane)])
                  sVS[warpId * 8 + lane] = hippoHalfToFloat(vSc[scBase + int64(lane)])
                myValid = 1'i32
          if lane == 0:
            sValid[warpId] = myValid
          hippoSyncthreads()

          let allValid = (sValid[0] and sValid[1] and sValid[2] and sValid[3] and
                          sValid[4] and sValid[5] and sValid[6] and sValid[7]) != 0'i32
          if allValid:
            gqa8LdsScoreTile8Q8(sK, sV, sKS, sVS, lane, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          else:
            var m = 0
            while m < 8:
              if sValid[m] != 0'i32:
                gqa8LdsScoreOneQ8(sK, sV, sKS, sVS, lane, m, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                                  wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
              m += 1
          hippoSyncthreads()
          pIdx = pIdx + 2'i32

        if s == 0'i32:
          var kp = tailStart
          while kp <= maxKeyPos:
            attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, true, true,
                           q0, q1, q2, q3, q4, q5, q6, q7, kBasePtr, vBasePtr, kvScaleOffBytes, scale,
                           wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
            kp = kp + 1'i32

    proc attentionQsaSparseGqa8LdsSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                                kCache, vCache: ptr uint8,
                                                selPools: ptr int32,
                                                nHead, nHeadKv, headDim, startPos, kpool, nTopPools, nSplits: cint,
                                                kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
      ## GQA-8 cooperative direct-Q8 LDS-T8 QSA sparse split-K FlashDecoding over split-layout Q8_0 KV cache.
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sKS {.hippoShared.}: array[8 * 8, cfloat]
      var sVS {.hippoShared.}: array[8 * 8, cfloat]
      var sValid {.hippoShared.}: array[8, int32]
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qBase = (t * nHead + h) * headDim
      let maxKeyPos = startPos + t
      let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let sel = cast[ptr UncheckedArray[int32]](selPools)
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

      let selBase = t * nTopPools
      gqa8QsaSparseLoopQ8(kCache, vCache, kvScaleOffBytes, sel, sK, sV, sKS, sVS, sValid, lane, warpId,
                          kvDim, kvHeadOff, b0, b1,
                          q0, q1, q2, q3, q4, q5, q6, q7, scale,
                          wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                          selBase, nTopPools, maxKeyPos, tailStart, s, nSplits)

      let slot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[slot] = wMax; pSum[slot] = wSum
      let accBase = slot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

  proc attentionQsaSparse8WarpQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                       selPools: ptr int32,
                                       nHead, nHeadKv, headDim, startPos, kpool, nTopPools: cint,
                                       kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## Zero-inner-barrier 8-warp Flash-Decoding sparse QSA attention over Q8_0 KV cache.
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
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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
    let selBase = t * nTopPools
    var spIdx = cint(warpId)
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        let kpBase = poolId * kpool
        var j = 0'i32
        while j < kpool:
          let kp = kpBase + j
          if kp <= maxKeyPos:
            attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                           q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                           wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          j = j + 1'i32
      spIdx = spIdx + GpuWarpsPerBlock.cint

    var kp = tailStart + cint(warpId)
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

  proc attentionQsaSparseSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                       kCache, vCache: ptr uint8,
                                       selPools: ptr int32,
                                       nHead, nHeadKv, headDim, startPos, kpool, nTopPools, nSplits: cint,
                                       kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## Split-K 8-warp Flash-Decoding sparse QSA attention phase 1 over Q8_0 KV cache.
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
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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
    let selBase = t * nTopPools
    let step = nSplits * GpuWarpsPerBlock.cint
    var spIdx = s * GpuWarpsPerBlock.cint + cint(warpId)
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        let kpBase = poolId * kpool
        var j = 0'i32
        while j < kpool:
          let kp = kpBase + j
          if kp <= maxKeyPos:
            attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                           q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                           wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          j = j + 1'i32
      spIdx = spIdx + step

    if s == 0'i32:
      var kp = tailStart + cint(warpId)
      while kp <= maxKeyPos:
        attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
        kp = kp + GpuWarpsPerBlock.cint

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

when HasWmma16 and declared(hippoLoadU64):
  const
    QsaWmmaKvStride256 = when HippoRuntime == "CUDA": 256 else: 264 # CUDA fits 48 KiB static shared cap; HIP pads +8 for bank-free LDS.

  template qsaUnroll16(i: untyped, body: untyped) =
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

  template qsaUnroll8(i: untyped, body: untyped) =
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

  template qsaLoadFragQ(dstFrag: untyped, qArr: ptr UncheckedArray[cfloat],
                        qBase, dBase: cint, active: bool) =
    if active:
      qsaUnroll16(ii):
        hippoWmmaSetF16(dstFrag, ii, hippoFloatToHalf(qArr[qBase + dBase + cint(ii)]))
    else:
      qsaUnroll16(ii):
        hippoWmmaSetF16(dstFrag, ii, 0'u16)

  template qsaQkWmmaStep(sPart: untyped, sK: untyped, kRowOff, dBase: int, qFrag: untyped) =
    block:
      var fragK {.noinit.}: HippoWmmaHalf16
      qsaUnroll16(ii):
        hippoWmmaSetF16(fragK, ii, sK[kRowOff + dBase + ii])
      sPart = hippoWmmaF32_16x16x16_f16(fragK, qFrag, sPart)

  template qsaPvWmmaStep(acc: untyped, sV: untyped, dCol: int, fragP: untyped) =
    block:
      var fragV {.noinit.}: HippoWmmaHalf16
      qsaUnroll16(kk):
        hippoWmmaSetF16(fragV, kk, sV[kk * QsaWmmaKvStride256 + dCol])
      acc = hippoWmmaF32_16x16x16_f16(fragV, fragP, acc)

  template qsaRescaleAcc(acc: untyped, oldScale: cfloat) =
    qsaUnroll8(ii):
      hippoWmmaSetF32(acc, ii, hippoWmmaGetF32(acc, ii) * oldScale)

  template qsaPackFragP(fragP: untyped, laneHi: cint,
                        p0, p1, p2, p3, p4, p5, p6, p7: cfloat) =
    let m0 = cast[cint](wmmaPackHalf2Dev(p0, p1))
    let m1 = cast[cint](wmmaPackHalf2Dev(p2, p3))
    let m2 = cast[cint](wmmaPackHalf2Dev(p4, p5))
    let m3 = cast[cint](wmmaPackHalf2Dev(p6, p7))
    let r0 = hippoShflXor(m0, 16)
    let r1 = hippoShflXor(m1, 16)
    let r2 = hippoShflXor(m2, 16)
    let r3 = hippoShflXor(m3, 16)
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

  proc qsaBuildPoolMaskKernel(maskOut: ptr uint32, selPools: ptr int32,
                              seqLen, nTopPools, maskWords: cint) {.hippoGlobal.} =
    ## Build per-token pool bitmask [seqLen, maskWords] from selPools [seqLen, nTopPools].
    let t = cint(blockIdx.x)
    let tid = cint(threadIdx.x)
    let mArr = cast[ptr UncheckedArray[uint32]](maskOut)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
    let mBase = t * maskWords
    var w = tid
    while w < maskWords:
      mArr[mBase + w] = 0'u32
      w = w + 256'i32
    hippoSyncthreads()
    let sBase = t * nTopPools
    var i = tid
    while i < nTopPools:
      let pid = sel[sBase + i]
      if pid >= 0'i32:
        let wordIdx = pid shr 5'i32
        if wordIdx < maskWords:
          let bit = 1'u32 shl uint32(pid and 31'i32)
          discard hippoAtomicOr(addr mArr[mBase + wordIdx], bit)
      i = i + 256'i32

  template qsaMaskedFlashWmma64Body(kvQ8: static bool, kvScaleOffBytes: int64) {.dirty.} =
    var sK {.hippoShared16.}: array[16 * QsaWmmaKvStride256, uint16]
    var sV {.hippoShared16.}: array[16 * QsaWmmaKvStride256, uint16]
    var sS {.hippoShared.}: array[4 * 2 * 256, cfloat]
    var sAnyActive {.hippoShared.}: uint32

    let h = cint(blockIdx.x)
    let qBlock = cint(blockIdx.y) * 64'i32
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
    let tailStart = ((qPos + 1'i32) div kpool) * kpool
    let blockEndTok = if qBlock + 63'i32 < seqLen: qBlock + 63'i32 else: seqLen - 1'i32
    let maxKeyInBlock = startPos + blockEndTok
    let warpMaxQPos = startPos + qBlock + cint(warpQ * 16) + 15'i32

    let dOff = cint(warpD * 128)
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    when not kvQ8:
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let mArr = cast[ptr UncheckedArray[uint32]](poolMask)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    let qBase = qTok * qDim + h * headDim
    var q0 {.noinit.}: HippoWmmaHalf16; var q1 {.noinit.}: HippoWmmaHalf16
    var q2 {.noinit.}: HippoWmmaHalf16; var q3 {.noinit.}: HippoWmmaHalf16
    var q4 {.noinit.}: HippoWmmaHalf16; var q5 {.noinit.}: HippoWmmaHalf16
    var q6 {.noinit.}: HippoWmmaHalf16; var q7 {.noinit.}: HippoWmmaHalf16
    qsaLoadFragQ(q0, qArr, qBase, dOff + 0'i32, qValid)
    qsaLoadFragQ(q1, qArr, qBase, dOff + 16'i32, qValid)
    qsaLoadFragQ(q2, qArr, qBase, dOff + 32'i32, qValid)
    qsaLoadFragQ(q3, qArr, qBase, dOff + 48'i32, qValid)
    qsaLoadFragQ(q4, qArr, qBase, dOff + 64'i32, qValid)
    qsaLoadFragQ(q5, qArr, qBase, dOff + 80'i32, qValid)
    qsaLoadFragQ(q6, qArr, qBase, dOff + 96'i32, qValid)
    qsaLoadFragQ(q7, qArr, qBase, dOff + 112'i32, qValid)

    var o0 = hippoWmmaZeroF32(); var o1 = hippoWmmaZeroF32()
    var o2 = hippoWmmaZeroF32(); var o3 = hippoWmmaZeroF32()
    var o4 = hippoWmmaZeroF32(); var o5 = hippoWmmaZeroF32()
    var o6 = hippoWmmaZeroF32(); var o7 = hippoWmmaZeroF32()
    var rowMax = -1e30'f32
    var rowSum = 0.0'f32

    let loadRow0 = cint(tid shr 4)
    let loadColBase = cint((tid and 15) * 16)
    let kRowOff = int(lane16) * QsaWmmaKvStride256
    let dOffI = int(dOff)
    let dColBase = dOffI + int(lane16)
    let mySBase = (warpQ * 2 + warpD) * 256 + lane * 8
    let otherSBase = (warpQ * 2 + (1 - warpD)) * 256 + lane * 8
    let blockMinTailStart = ((startPos + qBlock + 1'i32) div kpool) * kpool

    var kBase = 0'i32
    while kBase <= maxKeyInBlock:
      let pBase = kBase shr 2'i32
      let mWord = pBase shr 5'i32
      let pShift = uint32(pBase and 31'i32)

      let maybeTail = (kBase + 15'i32) >= blockMinTailStart
      if not maybeTail:
        if tid == 0: sAnyActive = 0'u32
        hippoSyncthreads()
        if tid < 64:
          let bt = qBlock + cint(tid)
          if bt < seqLen and mWord < maskWords:
            let bits = (mArr[bt * maskWords + mWord] shr pShift) and 0xF'u32
            if bits != 0'u32:
              sAnyActive = 1'u32
        hippoSyncthreads()
        if sAnyActive == 0'u32:
          kBase = kBase + 16'i32
          continue

      let kp = kBase + loadRow0
      let dstOff = int(loadRow0) * QsaWmmaKvStride256 + int(loadColBase)
      if kp <= maxKeyInBlock:
        let srcOff = int64(kp) * int64(kvDim) + int64(kvHeadOff + loadColBase)
        for j in 0 ..< 4:
          when kvQ8:
            let uk = kvLoadHalf4Q8(kCache, kvScaleOffBytes, srcOff + int64(j * 4))
            let uv = kvLoadHalf4Q8(vCache, kvScaleOffBytes, srcOff + int64(j * 4))
          else:
            let uk = hippoLoadU64(cast[ptr uint8](addr kArr[srcOff + int64(j * 4)]))
            let uv = hippoLoadU64(cast[ptr uint8](addr vArr[srcOff + int64(j * 4)]))
          sK[dstOff + j * 4 + 0] = uint16(uk and 0xFFFF'u64)
          sK[dstOff + j * 4 + 1] = uint16((uk shr 16'u64) and 0xFFFF'u64)
          sK[dstOff + j * 4 + 2] = uint16((uk shr 32'u64) and 0xFFFF'u64)
          sK[dstOff + j * 4 + 3] = uint16(uk shr 48'u64)
          sV[dstOff + j * 4 + 0] = uint16(uv and 0xFFFF'u64)
          sV[dstOff + j * 4 + 1] = uint16((uv shr 16'u64) and 0xFFFF'u64)
          sV[dstOff + j * 4 + 2] = uint16((uv shr 32'u64) and 0xFFFF'u64)
          sV[dstOff + j * 4 + 3] = uint16(uv shr 48'u64)
      else:
        for j in 0 ..< 16:
          sK[dstOff + j] = 0'u16
          sV[dstOff + j] = 0'u16
      hippoSyncthreads()

      let warpActive = kBase <= warpMaxQPos
      var sPart = hippoWmmaZeroF32()
      if warpActive:
        qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 0, q0)
        qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 16, q1)
        qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 32, q2)
        qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 48, q3)
        qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 64, q4)
        qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 80, q5)
        qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 96, q6)
        qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 112, q7)
        qsaUnroll8(ii):
          sS[mySBase + ii] = hippoWmmaGetF32(sPart, ii)
      hippoSyncthreads()

      if warpActive:
        let myBits = if qValid and mWord < maskWords: (mArr[qTok * maskWords + mWord] shr pShift) and 0xF'u32 else: 0'u32
        var sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7: cfloat
        template calcSc(dstSc: var cfloat, ii: static int) =
          let kIdx = kBase + laneHi + cint(ii * 2)
          let pBit = (myBits shr uint32(ii shr 1)) and 1'u32
          let inTail = kIdx >= tailStart
          let allowed = qValid and (kIdx <= qPos) and ((pBit != 0'u32) or inTail)
          dstSc = if allowed: (hippoWmmaGetF32(sPart, ii) + sS[otherSBase + ii]) * scale else: -1e30'f32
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
          qsaRescaleAcc(o0, oldScale); qsaRescaleAcc(o1, oldScale)
          qsaRescaleAcc(o2, oldScale); qsaRescaleAcc(o3, oldScale)
          qsaRescaleAcc(o4, oldScale); qsaRescaleAcc(o5, oldScale)
          qsaRescaleAcc(o6, oldScale); qsaRescaleAcc(o7, oldScale)
        rowSum = rowSum * oldScale + blockSum
        rowMax = newMax

        var fragP {.noinit.}: HippoWmmaHalf16
        qsaPackFragP(fragP, laneHi, p0, p1, p2, p3, p4, p5, p6, p7)
        qsaPvWmmaStep(o0, sV, dColBase + 0, fragP)
        qsaPvWmmaStep(o1, sV, dColBase + 16, fragP)
        qsaPvWmmaStep(o2, sV, dColBase + 32, fragP)
        qsaPvWmmaStep(o3, sV, dColBase + 48, fragP)
        qsaPvWmmaStep(o4, sV, dColBase + 64, fragP)
        qsaPvWmmaStep(o5, sV, dColBase + 80, fragP)
        qsaPvWmmaStep(o6, sV, dColBase + 96, fragP)
        qsaPvWmmaStep(o7, sV, dColBase + 112, fragP)

      hippoSyncthreads()
      kBase = kBase + 16'i32

    if qValid:
      let invSum = if rowSum > 0.0'f32: 1.0'f32 / rowSum else: 0.0'f32
      let outBase = qTok * qDim + h * headDim
      let gArr = cast[ptr UncheckedArray[cfloat]](gateData)
      template storeTile(dBaseOff: cint, accVar: untyped) =
        qsaUnroll8(ii):
          let d = dBaseOff + laneHi + cint(ii * 2)
          var val = hippoWmmaGetF32(accVar, ii) * invSum
          if gateData != nil:
            let g = gArr[outBase + d]
            val = val / (1.0'f32 + hippoExpf(-g))
          outArr[outBase + d] = val
      storeTile(dOff + 0'i32, o0); storeTile(dOff + 16'i32, o1)
      storeTile(dOff + 32'i32, o2); storeTile(dOff + 48'i32, o3)
      storeTile(dOff + 64'i32, o4); storeTile(dOff + 80'i32, o5)
      storeTile(dOff + 96'i32, o6); storeTile(dOff + 112'i32, o7)

  proc attentionQsaMaskedFlashWmma64Kernel(dst, qData, gateData: ptr cfloat,
                                           kCache, vCache: ptr uint16,
                                           poolMask: ptr uint32,
                                           nHead, nHeadKv, headDim, startPos, seqLen,
                                           kpool, maskWords: cint,
                                           scale: cfloat) {.hippoGlobal.} =
    ## RDNA3/3.5 WMMA FlashAttention-2 QSA Masked prefill (Br=64, Bc=16=4 pools, kpool=4, headDim=256) + fused gate.
    qsaMaskedFlashWmma64Body(false, 0'i64)

  proc attentionQsaMaskedFlashWmma64Q8Kernel(dst, qData, gateData: ptr cfloat,
                                             kCache, vCache: ptr uint8,
                                             poolMask: ptr uint32,
                                             nHead, nHeadKv, headDim, startPos, seqLen,
                                             kpool, maskWords: cint,
                                             kvScaleOffBytes: int64,
                                             scale: cfloat) {.hippoGlobal.} =
    ## RDNA3/3.5 WMMA FlashAttention-2 QSA Masked prefill over split-layout Q8_0 KV cache + fused gate.
    qsaMaskedFlashWmma64Body(true, kvScaleOffBytes)

  const
    QsaWmmaVtStride32 = when HippoRuntime == "CUDA": 32 else: 34 # CUDA fits 48 KiB static shared and 16B-aligns LDS.128; HIP uses odd stride.
    QsaWmmaLog2E = 1.4426950408889634'f32

  template qsaFastExp2f(x: cfloat): cfloat =
    wmmaFastExp2fDev(x)

  template qsaMaskedFlashWmmaGqa4Bc32Body(kvQ8: static bool, kvScaleOffBytes: int64) {.dirty.} =
    var sK {.hippoShared16.}: array[32 * QsaWmmaKvStride256, uint16]
    var sVT {.hippoShared16.}: array[256 * QsaWmmaVtStride32, uint16]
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
    let tailStart = ((qPos + 1'i32) div kpool) * kpool
    let blockEndTok = if qBlock + 15'i32 < seqLen: qBlock + 15'i32 else: seqLen - 1'i32
    let maxKeyInBlock = startPos + blockEndTok
    let blockMinTailStart = ((startPos + qBlock + 1'i32) div kpool) * kpool
    let dOff = cint(warpD * 128)

    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    when not kvQ8:
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let mArr = cast[ptr UncheckedArray[uint32]](poolMask)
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
      qsaLoadFragQ(q0, qArr, qBase, dOff + 0'i32, qValid)
      qsaLoadFragQ(q1, qArr, qBase, dOff + 16'i32, qValid)
      qsaLoadFragQ(q2, qArr, qBase, dOff + 32'i32, qValid)
      qsaLoadFragQ(q3, qArr, qBase, dOff + 48'i32, qValid)
      qsaLoadFragQ(q4, qArr, qBase, dOff + 64'i32, qValid)
      qsaLoadFragQ(q5, qArr, qBase, dOff + 80'i32, qValid)
      qsaLoadFragQ(q6, qArr, qBase, dOff + 96'i32, qValid)
      qsaLoadFragQ(q7, qArr, qBase, dOff + 112'i32, qValid)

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
    let kRow0Off = int(lane16) * QsaWmmaKvStride256
    let kRow1Off = int(16'i32 + lane16) * QsaWmmaKvStride256
    let dOffI = int(dOff)
    let dColBase = dOffI + int(lane16)
    let myS0Base = (warpH * 2 + warpD) * 512 + lane
    let otherS0Base = (warpH * 2 + (1 - warpD)) * 512 + lane

    var kBase = 0'i32
    while kBase <= maxKeyInBlock:
      let pBase = kBase shr 2'i32
      let mWord = pBase shr 5'i32
      let pShift = uint32(pBase and 31'i32)

      let myBits = if qValid and mWord < maskWords: (mArr[qTok * maskWords + mWord] shr pShift) and 0xFF'u32 else: 0'u32
      let maybeTail = (kBase + 31'i32) >= blockMinTailStart
      if not maybeTail:
        if wmmaWarpAnyDev(if myBits != 0'u32: 1'i32 else: 0'i32) == 0'i32:
          kBase = kBase + 32'i32
          continue

      let lr0 = loadRow
      let lr1 = loadRow + 16'i32
      let kp0 = kBase + lr0
      let kp1 = kBase + lr1
      let ok0 = kp0 <= maxKeyInBlock
      let ok1 = kp1 <= maxKeyInBlock
      let src0 = int64(kp0) * int64(kvDim) + int64(kvHeadOff)
      let src1 = int64(kp1) * int64(kvDim) + int64(kvHeadOff)
      let skRow0 = int(lr0) * QsaWmmaKvStride256
      let skRow1 = int(lr1) * QsaWmmaKvStride256

      let swz0 = when HippoRuntime == "CUDA": (int(lr0) and 7) shl 3 else: 0
      let swz1 = when HippoRuntime == "CUDA": (int(lr1) and 7) shl 3 else: 0
      if ok0:
        for cp in 0 ..< 4:
          let c = loadCol0 + cint(cp * 64)
          let cDst = int(c) xor swz0
          when kvQ8:
            cast[ptr uint64](addr sK[skRow0 + cDst])[] = kvLoadHalf4Q8(kCache, kvScaleOffBytes, src0 + int64(c))
          else:
            cast[ptr uint64](addr sK[skRow0 + cDst])[] = hippoLoadU64(cast[ptr uint8](addr kArr[src0 + int64(c)]))
      else:
        for cp in 0 ..< 4:
          let c = loadCol0 + cint(cp * 64)
          cast[ptr uint64](addr sK[skRow0 + (int(c) xor swz0)])[] = 0'u64
      if ok1:
        for cp in 0 ..< 4:
          let c = loadCol0 + cint(cp * 64)
          let cDst = int(c) xor swz1
          when kvQ8:
            cast[ptr uint64](addr sK[skRow1 + cDst])[] = kvLoadHalf4Q8(kCache, kvScaleOffBytes, src1 + int64(c))
          else:
            cast[ptr uint64](addr sK[skRow1 + cDst])[] = hippoLoadU64(cast[ptr uint8](addr kArr[src1 + int64(c)]))
      else:
        for cp in 0 ..< 4:
          let c = loadCol0 + cint(cp * 64)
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

      var sPart0 = hippoWmmaZeroF32()
      var sPart1 = hippoWmmaZeroF32()
      template qkPair(off: static int, qf: HippoWmmaTileFrag) =
        block:
          var fk0 {.noinit.}: HippoWmmaTileFrag
          var fk1 {.noinit.}: HippoWmmaTileFrag
          when HippoRuntime == "CUDA":
            wmmaLoadTile16Swz256(fk0, addr sK[0], 0, dOffI + off)
            wmmaLoadTile16Swz256(fk1, addr sK[0], 16, dOffI + off)
          else:
            wmmaLoadTile16(fk0, addr sK[dOffI + off], QsaWmmaKvStride256, lane16)
            wmmaLoadTile16(fk1, addr sK[16 * QsaWmmaKvStride256 + dOffI + off], QsaWmmaKvStride256, lane16)
          sPart0 = wmmaMmaNative(fk0, qf, sPart0)
          sPart1 = wmmaMmaNative(fk1, qf, sPart1)
      qkPair(0, qn0); qkPair(16, qn1); qkPair(32, qn2); qkPair(48, qn3)
      qkPair(64, qn4); qkPair(80, qn5); qkPair(96, qn6); qkPair(112, qn7)
      wmmaFinalizeAcc(sPart0)
      wmmaFinalizeAcc(sPart1)
      qsaUnroll8(ii):
        sS[myS0Base + ii * 32] = hippoWmmaGetF32(sPart0, ii)
        sS[myS0Base + 256 + ii * 32] = hippoWmmaGetF32(sPart1, ii)

      template stVT(pv: uint64, cOff: static int, lrV: cint) =
        let ci = int(loadCol0) + cOff
        when HippoRuntime == "CUDA":
          let l0 = int(lrV) xor (((ci shr 1) and 3) shl 3)
          let l2 = int(lrV) xor ((((ci + 2) shr 1) and 3) shl 3)
          sVT[(ci + 0) * QsaWmmaVtStride32 + l0] = uint16(pv and 0xFFFF'u64)
          sVT[(ci + 1) * QsaWmmaVtStride32 + l0] = uint16((pv shr 16'u64) and 0xFFFF'u64)
          sVT[(ci + 2) * QsaWmmaVtStride32 + l2] = uint16((pv shr 32'u64) and 0xFFFF'u64)
          sVT[(ci + 3) * QsaWmmaVtStride32 + l2] = uint16(pv shr 48'u64)
        else:
          sVT[(ci + 0) * QsaWmmaVtStride32 + int(lrV)] = uint16(pv and 0xFFFF'u64)
          sVT[(ci + 1) * QsaWmmaVtStride32 + int(lrV)] = uint16((pv shr 16'u64) and 0xFFFF'u64)
          sVT[(ci + 2) * QsaWmmaVtStride32 + int(lrV)] = uint16((pv shr 32'u64) and 0xFFFF'u64)
          sVT[(ci + 3) * QsaWmmaVtStride32 + int(lrV)] = uint16(pv shr 48'u64)
      stVT(v00, 0, lr0); stVT(v01, 64, lr0); stVT(v02, 128, lr0); stVT(v03, 192, lr0)
      stVT(v10, 0, lr1); stVT(v11, 64, lr1); stVT(v12, 128, lr1); stVT(v13, 192, lr1)
      hippoSyncthreads()

      var sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7: cfloat
      var sc8, sc9, sc10, sc11, sc12, sc13, sc14, sc15: cfloat
      template calcSc0(dstSc: var cfloat, ii: static int) =
        let kIdx = kBase + laneHi + cint(ii * 2)
        let pBit = (myBits shr uint32(ii shr 1)) and 1'u32
        let allowed = qValid and (kIdx <= qPos) and ((pBit != 0'u32) or (kIdx >= tailStart))
        dstSc = if allowed: (hippoWmmaGetF32(sPart0, ii) + sS[otherS0Base + ii * 32]) * scaleLog2 else: -1e30'f32
      template calcSc1(dstSc: var cfloat, ii: static int) =
        let kIdx = kBase + 16'i32 + laneHi + cint(ii * 2)
        let pBit = (myBits shr uint32(4 + (ii shr 1))) and 1'u32
        let allowed = qValid and (kIdx <= qPos) and ((pBit != 0'u32) or (kIdx >= tailStart))
        dstSc = if allowed: (hippoWmmaGetF32(sPart1, ii) + sS[otherS0Base + 256 + ii * 32]) * scaleLog2 else: -1e30'f32
      calcSc0(sc0, 0); calcSc0(sc1, 1); calcSc0(sc2, 2); calcSc0(sc3, 3)
      calcSc0(sc4, 4); calcSc0(sc5, 5); calcSc0(sc6, 6); calcSc0(sc7, 7)
      calcSc1(sc8, 0); calcSc1(sc9, 1); calcSc1(sc10, 2); calcSc1(sc11, 3)
      calcSc1(sc12, 4); calcSc1(sc13, 5); calcSc1(sc14, 6); calcSc1(sc15, 7)

      let mA = hippoFmaxf(hippoFmaxf(hippoFmaxf(sc0, sc1), hippoFmaxf(sc2, sc3)),
                          hippoFmaxf(hippoFmaxf(sc4, sc5), hippoFmaxf(sc6, sc7)))
      let mB = hippoFmaxf(hippoFmaxf(hippoFmaxf(sc8, sc9), hippoFmaxf(sc10, sc11)),
                          hippoFmaxf(hippoFmaxf(sc12, sc13), hippoFmaxf(sc14, sc15)))
      let localMax = hippoFmaxf(mA, mB)
      let blockMax = hippoFmaxf(localMax, hippoShflXor(localMax, 16))
      let newMax = hippoFmaxf(rowMax, blockMax)
      let safeMax = if newMax > -1e29'f32: newMax else: 0.0'f32
      let oldScale = if rowSum > 0.0'f32 and newMax > rowMax: qsaFastExp2f(rowMax - newMax) else: 1.0'f32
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
          qsaRescaleAcc(o0, oldScale); qsaRescaleAcc(o1, oldScale)
          qsaRescaleAcc(o2, oldScale); qsaRescaleAcc(o3, oldScale)
          qsaRescaleAcc(o4, oldScale); qsaRescaleAcc(o5, oldScale)
          qsaRescaleAcc(o6, oldScale); qsaRescaleAcc(o7, oldScale)

      var localSum = 0.0'f32
      when HippoRuntime == "CUDA":
        template pvHalfCuda(r0, r1, r2, r3, r4, r5, r6, r7: cfloat, vOff: static int) =
          block:
            let p0 = qsaFastExp2f(r0 - safeMax); let p1 = qsaFastExp2f(r1 - safeMax)
            let p2 = qsaFastExp2f(r2 - safeMax); let p3 = qsaFastExp2f(r3 - safeMax)
            let p4 = qsaFastExp2f(r4 - safeMax); let p5 = qsaFastExp2f(r5 - safeMax)
            let p6 = qsaFastExp2f(r6 - safeMax); let p7 = qsaFastExp2f(r7 - safeMax)
            localSum = localSum + ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
            let fragPN = wmmaPackPToTile(p0, p1, p2, p3, p4, p5, p6, p7)
            template step(acc: var HippoWmmaFloat8, dTile: int) =
              var fv {.noinit.}: HippoWmmaTileFrag
              wmmaLoadTile16Swz32(fv, addr sVT[0], dTile, vOff)
              acc = wmmaMmaNative(fv, fragPN, acc)
            step(o0, dOffI + 0); step(o1, dOffI + 16)
            step(o2, dOffI + 32); step(o3, dOffI + 48)
            step(o4, dOffI + 64); step(o5, dOffI + 80)
            step(o6, dOffI + 96); step(o7, dOffI + 112)
        pvHalfCuda(sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7, 0)
        pvHalfCuda(sc8, sc9, sc10, sc11, sc12, sc13, sc14, sc15, 16)
        rowSum = rowSum + (localSum + hippoShflXor(localSum, 16))
      else:
        template expAndPack(r0, r1, r2, r3, r4, r5, r6, r7: cfloat, fP, sumV: untyped) =
          block:
            let p0 = qsaFastExp2f(r0 - safeMax); let p1 = qsaFastExp2f(r1 - safeMax)
            let p2 = qsaFastExp2f(r2 - safeMax); let p3 = qsaFastExp2f(r3 - safeMax)
            let p4 = qsaFastExp2f(r4 - safeMax); let p5 = qsaFastExp2f(r5 - safeMax)
            let p6 = qsaFastExp2f(r6 - safeMax); let p7 = qsaFastExp2f(r7 - safeMax)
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
        expAndPack(sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7, fragP, localSum)
        template pvHalf(vOff: static int) =
          block:
            let fragPN = wmmaPackTileFromHalf16(fragP)
            template step(acc: var HippoWmmaFloat8, dTile: int) =
              var fv {.noinit.}: HippoWmmaTileFrag
              wmmaLoadTile16(fv, addr sVT[dTile * QsaWmmaVtStride32 + vOff], QsaWmmaVtStride32, lane16)
              acc = wmmaMmaNative(fv, fragPN, acc)
            step(o0, dOffI + 0); step(o1, dOffI + 16)
            step(o2, dOffI + 32); step(o3, dOffI + 48)
            step(o4, dOffI + 64); step(o5, dOffI + 80)
            step(o6, dOffI + 96); step(o7, dOffI + 112)
        pvHalf(0)

        expAndPack(sc8, sc9, sc10, sc11, sc12, sc13, sc14, sc15, fragP, localSum)
        rowSum = rowSum + (localSum + hippoShflXor(localSum, 16))
        pvHalf(16)

      hippoSyncthreads()
      kBase = kBase + 32'i32

    wmmaFinalizeAcc(o0); wmmaFinalizeAcc(o1); wmmaFinalizeAcc(o2); wmmaFinalizeAcc(o3)
    wmmaFinalizeAcc(o4); wmmaFinalizeAcc(o5); wmmaFinalizeAcc(o6); wmmaFinalizeAcc(o7)
    if qValid:
      let invSum = if rowSum > 0.0'f32: 1.0'f32 / rowSum else: 0.0'f32
      let outBase = qTok * qDim + h * 256'i32
      let gArr = cast[ptr UncheckedArray[cfloat]](gateData)
      let gArr16 = cast[ptr UncheckedArray[uint16]](gateData)
      if outIsFp16 != 0'i32:
        let outArr16 = cast[ptr UncheckedArray[uint16]](dst)
        template storeTile16(dBaseOff: cint, accVar: untyped) =
          qsaUnroll8(ii):
            let d = dBaseOff + laneHi + cint(ii * 2)
            var val = hippoWmmaGetF32(accVar, ii) * invSum
            if gateData != nil:
              let g = if gateIsFp16 != 0'i32: hippoHalfToFloat(gArr16[outBase + d])
                      else: gArr[outBase + d]
              val = val * wmmaFastSigmoidDev(g)
            outArr16[outBase + d] = hippoFloatToHalf(val)
        storeTile16(dOff + 0'i32, o0); storeTile16(dOff + 16'i32, o1)
        storeTile16(dOff + 32'i32, o2); storeTile16(dOff + 48'i32, o3)
        storeTile16(dOff + 64'i32, o4); storeTile16(dOff + 80'i32, o5)
        storeTile16(dOff + 96'i32, o6); storeTile16(dOff + 112'i32, o7)
      else:
        template storeTile(dBaseOff: cint, accVar: untyped) =
          qsaUnroll8(ii):
            let d = dBaseOff + laneHi + cint(ii * 2)
            var val = hippoWmmaGetF32(accVar, ii) * invSum
            if gateData != nil:
              let g = if gateIsFp16 != 0'i32: hippoHalfToFloat(gArr16[outBase + d])
                      else: gArr[outBase + d]
              val = val * wmmaFastSigmoidDev(g)
            outArr[outBase + d] = val
        storeTile(dOff + 0'i32, o0); storeTile(dOff + 16'i32, o1)
        storeTile(dOff + 32'i32, o2); storeTile(dOff + 48'i32, o3)
        storeTile(dOff + 64'i32, o4); storeTile(dOff + 80'i32, o5)
        storeTile(dOff + 96'i32, o6); storeTile(dOff + 112'i32, o7)

  when HippoRuntime == "CUDA":
    template qsaMaskedFlashWmmaGqa4Bc32CudaBody(kvQ8: static bool, kvScaleOffBytes: int64) {.dirty.} =
      ## Opt #195: 256T (8 warps = 4 heads x 2 D-halves, <=128 regs -> 2 blocks/SM = 16 warps/SM)
      ## native CUDA m16n8k16 0-shuffle QSA Masked FlashAttention-2 with Swz256 128-bit K/V loads, ldmatrix.trans for V (0 STS.U16).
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
      let tailStart0 = ((qPos0 + 1'i32) div kpool) * kpool
      let tailStart1 = ((qPos1 + 1'i32) div kpool) * kpool
      let blockEndTok = if qBlock + 15'i32 < seqLen: qBlock + 15'i32 else: seqLen - 1'i32
      let maxKeyInBlock = startPos + blockEndTok
      let blockMinTailStart = ((startPos + qBlock + 1'i32) div kpool) * kpool

      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let qArr16 = cast[ptr UncheckedArray[uint16]](qData)
      when not kvQ8:
        let kArr = cast[ptr UncheckedArray[uint16]](kCache)
        let vArr = cast[ptr UncheckedArray[uint16]](vCache)
      let mArr = cast[ptr UncheckedArray[uint32]](poolMask)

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
      let pb0 = uint32(t shr 1'i32)
      var kBase = 0'i32
      while kBase <= maxKeyInBlock:
        let pBase = kBase shr 2'i32
        let mWord = pBase shr 5'i32
        let pShift = uint32(pBase and 31'i32)
        let myBits0 = if qValid0 and mWord < maskWords: (mArr[qTok0 * maskWords + mWord] shr pShift) and 0xFF'u32 else: 0'u32
        let myBits1 = if qValid1 and mWord < maskWords: (mArr[qTok1 * maskWords + mWord] shr pShift) and 0xFF'u32 else: 0'u32
        let maybeTail = (kBase + 31'i32) >= blockMinTailStart
        if not maybeTail:
          if wmmaWarpAnyDev(if (myBits0 or myBits1) != 0'u32: 1'i32 else: 0'i32) == 0'i32:
            kBase = kBase + 32'i32
            continue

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

        qsaUnroll8(ii):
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

        let k0 = kBase + t2;      let k1 = k0 + 1'i32
        let k2 = k0 + 8'i32;      let k3 = k0 + 9'i32
        let k4 = k0 + 16'i32;     let k5 = k0 + 17'i32
        let k6 = k0 + 24'i32;     let k7 = k0 + 25'i32
        let bit0A = ((myBits0 shr pb0) and 1'u32) != 0'u32
        let bit0B = ((myBits0 shr (pb0 + 2'u32)) and 1'u32) != 0'u32
        let bit0C = ((myBits0 shr (pb0 + 4'u32)) and 1'u32) != 0'u32
        let bit0D = ((myBits0 shr (pb0 + 6'u32)) and 1'u32) != 0'u32
        let bit1A = ((myBits1 shr pb0) and 1'u32) != 0'u32
        let bit1B = ((myBits1 shr (pb0 + 2'u32)) and 1'u32) != 0'u32
        let bit1C = ((myBits1 shr (pb0 + 4'u32)) and 1'u32) != 0'u32
        let bit1D = ((myBits1 shr (pb0 + 6'u32)) and 1'u32) != 0'u32
        template qsaMaskSc(v0, v1: cfloat, kIdx, qPosV, tStart: cint, qVal, pBit: bool): cfloat =
          if qVal and (kIdx <= qPosV) and (pBit or (kIdx >= tStart)): (v0 + v1) * scaleLog2 else: -1e30'f32
        let a0 = qsaMaskSc(hippoWmmaGetF32(sPart0, 0), sS[otherS0Base + 0 * 32], k0, qPos0, tailStart0, qValid0, bit0A)
        let a1 = qsaMaskSc(hippoWmmaGetF32(sPart0, 1), sS[otherS0Base + 1 * 32], k1, qPos0, tailStart0, qValid0, bit0A)
        let a2 = qsaMaskSc(hippoWmmaGetF32(sPart0, 4), sS[otherS0Base + 4 * 32], k2, qPos0, tailStart0, qValid0, bit0B)
        let a3 = qsaMaskSc(hippoWmmaGetF32(sPart0, 5), sS[otherS0Base + 5 * 32], k3, qPos0, tailStart0, qValid0, bit0B)
        let a4 = qsaMaskSc(hippoWmmaGetF32(sPart1, 0), sS[otherS0Base + 256 + 0 * 32], k4, qPos0, tailStart0, qValid0, bit0C)
        let a5 = qsaMaskSc(hippoWmmaGetF32(sPart1, 1), sS[otherS0Base + 256 + 1 * 32], k5, qPos0, tailStart0, qValid0, bit0C)
        let a6 = qsaMaskSc(hippoWmmaGetF32(sPart1, 4), sS[otherS0Base + 256 + 4 * 32], k6, qPos0, tailStart0, qValid0, bit0D)
        let a7 = qsaMaskSc(hippoWmmaGetF32(sPart1, 5), sS[otherS0Base + 256 + 5 * 32], k7, qPos0, tailStart0, qValid0, bit0D)
        let b0 = qsaMaskSc(hippoWmmaGetF32(sPart0, 2), sS[otherS0Base + 2 * 32], k0, qPos1, tailStart1, qValid1, bit1A)
        let b1 = qsaMaskSc(hippoWmmaGetF32(sPart0, 3), sS[otherS0Base + 3 * 32], k1, qPos1, tailStart1, qValid1, bit1A)
        let b2 = qsaMaskSc(hippoWmmaGetF32(sPart0, 6), sS[otherS0Base + 6 * 32], k2, qPos1, tailStart1, qValid1, bit1B)
        let b3 = qsaMaskSc(hippoWmmaGetF32(sPart0, 7), sS[otherS0Base + 7 * 32], k3, qPos1, tailStart1, qValid1, bit1B)
        let b4 = qsaMaskSc(hippoWmmaGetF32(sPart1, 2), sS[otherS0Base + 256 + 2 * 32], k4, qPos1, tailStart1, qValid1, bit1C)
        let b5 = qsaMaskSc(hippoWmmaGetF32(sPart1, 3), sS[otherS0Base + 256 + 3 * 32], k5, qPos1, tailStart1, qValid1, bit1C)
        let b6 = qsaMaskSc(hippoWmmaGetF32(sPart1, 6), sS[otherS0Base + 256 + 6 * 32], k6, qPos1, tailStart1, qValid1, bit1D)
        let b7 = qsaMaskSc(hippoWmmaGetF32(sPart1, 7), sS[otherS0Base + 256 + 7 * 32], k7, qPos1, tailStart1, qValid1, bit1D)

        var m0 = hippoFmaxf(hippoFmaxf(hippoFmaxf(a0, a1), hippoFmaxf(a2, a3)),
                            hippoFmaxf(hippoFmaxf(a4, a5), hippoFmaxf(a6, a7)))
        m0 = hippoFmaxf(m0, hippoShflXor(m0, 1))
        m0 = hippoFmaxf(m0, hippoShflXor(m0, 2))
        let newMax0 = hippoFmaxf(rowMax0, m0)
        let safeMax0 = if newMax0 > -1e29'f32: newMax0 else: 0.0'f32
        let oldScale0 = if rowSum0 > 0.0'f32 and newMax0 > rowMax0: qsaFastExp2f(rowMax0 - newMax0) else: 1.0'f32
        rowSum0 = rowSum0 * oldScale0
        rowMax0 = newMax0

        var m1 = hippoFmaxf(hippoFmaxf(hippoFmaxf(b0, b1), hippoFmaxf(b2, b3)),
                            hippoFmaxf(hippoFmaxf(b4, b5), hippoFmaxf(b6, b7)))
        m1 = hippoFmaxf(m1, hippoShflXor(m1, 1))
        m1 = hippoFmaxf(m1, hippoShflXor(m1, 2))
        let newMax1 = hippoFmaxf(rowMax1, m1)
        let safeMax1 = if newMax1 > -1e29'f32: newMax1 else: 0.0'f32
        let oldScale1 = if rowSum1 > 0.0'f32 and newMax1 > rowMax1: qsaFastExp2f(rowMax1 - newMax1) else: 1.0'f32
        rowSum1 = rowSum1 * oldScale1
        rowMax1 = newMax1

        if wmmaWarpAnyDev(if oldScale0 != 1.0'f32 or oldScale1 != 1.0'f32: 1'i32 else: 0'i32) != 0'i32:
          wmmaRescaleNativeRowPair(o0, oldScale0, oldScale1); wmmaRescaleNativeRowPair(o1, oldScale0, oldScale1)
          wmmaRescaleNativeRowPair(o2, oldScale0, oldScale1); wmmaRescaleNativeRowPair(o3, oldScale0, oldScale1)
          wmmaRescaleNativeRowPair(o4, oldScale0, oldScale1); wmmaRescaleNativeRowPair(o5, oldScale0, oldScale1)
          wmmaRescaleNativeRowPair(o6, oldScale0, oldScale1); wmmaRescaleNativeRowPair(o7, oldScale0, oldScale1)

        let p00 = qsaFastExp2f(a0 - safeMax0); let p01 = qsaFastExp2f(a1 - safeMax0)
        let p02 = qsaFastExp2f(a2 - safeMax0); let p03 = qsaFastExp2f(a3 - safeMax0)
        let p10 = qsaFastExp2f(b0 - safeMax1); let p11 = qsaFastExp2f(b1 - safeMax1)
        let p12 = qsaFastExp2f(b2 - safeMax1); let p13 = qsaFastExp2f(b3 - safeMax1)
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

        let p04 = qsaFastExp2f(a4 - safeMax0); let p05 = qsaFastExp2f(a5 - safeMax0)
        let p06 = qsaFastExp2f(a6 - safeMax0); let p07 = qsaFastExp2f(a7 - safeMax0)
        let p14 = qsaFastExp2f(b4 - safeMax1); let p15 = qsaFastExp2f(b5 - safeMax1)
        let p16 = qsaFastExp2f(b6 - safeMax1); let p17 = qsaFastExp2f(b7 - safeMax1)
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
  proc attentionQsaMaskedFlashWmmaGqa4Bc32Kernel(
      dst, qData, gateData: ptr cfloat,
      kCache, vCache: ptr uint16,
      poolMask: ptr uint32,
      nHead, nHeadKv, startPos, seqLen, kpool, maskWords: cint,
      scaleLog2: cfloat, qIsFp16, gateIsFp16, outIsFp16: cint)
      {.exportc, codegenDecl: "__global__ __launch_bounds__(256, 1) $# $#$#".} =
    ## Opt #100/#195: QSA GQA-4 Bc=32 Masked FlashAttention-2 (CUDA: 256T native 0-shuffle Swz256 ldmatrix.trans 0-spill; HIP: 256T PipeV).
    when HippoRuntime == "CUDA":
      qsaMaskedFlashWmmaGqa4Bc32CudaBody(false, 0'i64)
    else:
      qsaMaskedFlashWmmaGqa4Bc32Body(false, 0'i64)

  proc attentionQsaMaskedFlashWmmaGqa4Bc32Q8Kernel(
      dst, qData, gateData: ptr cfloat,
      kCache, vCache: ptr uint8,
      poolMask: ptr uint32,
      nHead, nHeadKv, startPos, seqLen, kpool, maskWords: cint,
      kvScaleOffBytes: int64,
      scaleLog2: cfloat, qIsFp16, gateIsFp16, outIsFp16: cint)
      {.exportc, codegenDecl: "__global__ __launch_bounds__(256, 1) $# $#$#".} =
    ## Opt #100/#195: QSA GQA-4 Bc=32 Masked FlashAttention-2 over split-layout Q8_0 KV cache.
    when HippoRuntime == "CUDA":
      qsaMaskedFlashWmmaGqa4Bc32CudaBody(true, kvScaleOffBytes)
    else:
      qsaMaskedFlashWmmaGqa4Bc32Body(true, kvScaleOffBytes)
  {.pop.}

  template qsaSparseGqa8Wmma128Body(kvQ8: static bool, kvScaleOffBytes: int64) {.dirty.} =
    var sK {.hippoShared16.}: array[16 * QsaWmmaKvStride256, uint16]
    var sV {.hippoShared16.}: array[16 * QsaWmmaKvStride256, uint16]
    var sS {.hippoShared.}: array[4 * 256, cfloat]
    var sKeyPos {.hippoShared.}: array[16, int32]

    let kvHead = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let tid = int(threadIdx.x)
    let warpD = tid shr 5
    let lane = tid and 31
    let lane16 = cint(lane and 15)
    let laneHi = cint(lane shr 4)

    let kvDim = nHeadKv * headDim
    let kvHeadOff = kvHead * headDim
    let qValid = lane16 < 8'i32
    let h = kvHead * 8'i32 + lane16
    let qBase = (t * nHead + h) * headDim
    let maxKeyPos = startPos + t
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let selBase = t * nTopPools
    let dOff = cint(warpD * 64)

    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    when not kvQ8:
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
    let outArr = cast[ptr UncheckedArray[cfloat]](dst)

    var q0 {.noinit.}: HippoWmmaHalf16; var q1 {.noinit.}: HippoWmmaHalf16
    var q2 {.noinit.}: HippoWmmaHalf16; var q3 {.noinit.}: HippoWmmaHalf16
    qsaLoadFragQ(q0, qArr, qBase, dOff + 0'i32, qValid)
    qsaLoadFragQ(q1, qArr, qBase, dOff + 16'i32, qValid)
    qsaLoadFragQ(q2, qArr, qBase, dOff + 32'i32, qValid)
    qsaLoadFragQ(q3, qArr, qBase, dOff + 48'i32, qValid)

    var o0 = hippoWmmaZeroF32(); var o1 = hippoWmmaZeroF32()
    var o2 = hippoWmmaZeroF32(); var o3 = hippoWmmaZeroF32()
    var rowMax = -1e30'f32
    var rowSum = 0.0'f32

    let loadRow = tid shr 3
    let loadColBase = cint((tid and 7) * 32)
    let kRowOff = int(lane16) * QsaWmmaKvStride256
    let dOffI = int(dOff)
    let dColBase = dOffI + int(lane16)

    let nPoolTiles = (nTopPools + 3'i32) div 4'i32
    let hasTail = if tailStart <= maxKeyPos: 1'i32 else: 0'i32
    let totalTiles = nPoolTiles + hasTail

    var tileIdx = 0'i32
    while tileIdx < totalTiles:
      if tid < 16:
        var kpVal = -1'i32
        if tileIdx < nPoolTiles:
          let pIdx = tileIdx * 4'i32 + cint(tid shr 2)
          if pIdx < nTopPools:
            let poolId = sel[selBase + pIdx]
            if poolId >= 0'i32:
              let kp = poolId * 4'i32 + cint(tid and 3)
              if kp <= maxKeyPos:
                kpVal = kp
        else:
          let kp = tailStart + cint(tid)
          if kp <= maxKeyPos:
            kpVal = kp
        sKeyPos[tid] = kpVal
      hippoSyncthreads()

      let kp = sKeyPos[loadRow]
      let dstOff = loadRow * QsaWmmaKvStride256 + int(loadColBase)
      if kp >= 0'i32:
        let srcOff = int64(kp) * int64(kvDim) + int64(kvHeadOff + loadColBase)
        for j in 0 ..< 8:
          when kvQ8:
            let uk = kvLoadHalf4Q8(kCache, kvScaleOffBytes, srcOff + int64(j * 4))
            let uv = kvLoadHalf4Q8(vCache, kvScaleOffBytes, srcOff + int64(j * 4))
          else:
            let uk = hippoLoadU64(cast[ptr uint8](addr kArr[srcOff + int64(j * 4)]))
            let uv = hippoLoadU64(cast[ptr uint8](addr vArr[srcOff + int64(j * 4)]))
          sK[dstOff + j * 4 + 0] = uint16(uk and 0xFFFF'u64)
          sK[dstOff + j * 4 + 1] = uint16((uk shr 16'u64) and 0xFFFF'u64)
          sK[dstOff + j * 4 + 2] = uint16((uk shr 32'u64) and 0xFFFF'u64)
          sK[dstOff + j * 4 + 3] = uint16(uk shr 48'u64)
          sV[dstOff + j * 4 + 0] = uint16(uv and 0xFFFF'u64)
          sV[dstOff + j * 4 + 1] = uint16((uv shr 16'u64) and 0xFFFF'u64)
          sV[dstOff + j * 4 + 2] = uint16((uv shr 32'u64) and 0xFFFF'u64)
          sV[dstOff + j * 4 + 3] = uint16(uv shr 48'u64)
      else:
        for j in 0 ..< 32:
          sK[dstOff + j] = 0'u16
          sV[dstOff + j] = 0'u16
      hippoSyncthreads()

      var sPart = hippoWmmaZeroF32()
      qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 0, q0)
      qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 16, q1)
      qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 32, q2)
      qsaQkWmmaStep(sPart, sK, kRowOff, dOffI + 48, q3)
      qsaUnroll8(ii):
        sS[warpD * 256 + lane * 8 + ii] = hippoWmmaGetF32(sPart, ii)
      hippoSyncthreads()

      var sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7: cfloat
      template calcSc(dstSc: var cfloat, ii: static int) =
        let lk = int(laneHi) + ii * 2
        let tot = (sS[0 * 256 + lane * 8 + ii] + sS[1 * 256 + lane * 8 + ii]) +
                  (sS[2 * 256 + lane * 8 + ii] + sS[3 * 256 + lane * 8 + ii])
        dstSc = if qValid and sKeyPos[lk] >= 0'i32: tot * scale else: -1e30'f32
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
        qsaRescaleAcc(o0, oldScale); qsaRescaleAcc(o1, oldScale)
        qsaRescaleAcc(o2, oldScale); qsaRescaleAcc(o3, oldScale)
      rowSum = rowSum * oldScale + blockSum
      rowMax = newMax

      var fragP {.noinit.}: HippoWmmaHalf16
      qsaPackFragP(fragP, laneHi, p0, p1, p2, p3, p4, p5, p6, p7)
      qsaPvWmmaStep(o0, sV, dColBase + 0, fragP)
      qsaPvWmmaStep(o1, sV, dColBase + 16, fragP)
      qsaPvWmmaStep(o2, sV, dColBase + 32, fragP)
      qsaPvWmmaStep(o3, sV, dColBase + 48, fragP)

      hippoSyncthreads()
      tileIdx = tileIdx + 1'i32

    if qValid:
      let invSum = if rowSum > 0.0'f32: 1.0'f32 / rowSum else: 0.0'f32
      let gArr = cast[ptr UncheckedArray[cfloat]](gateData)
      template storeTile(dBaseOff: cint, accVar: untyped) =
        qsaUnroll8(ii):
          let d = dBaseOff + laneHi + cint(ii * 2)
          var val = hippoWmmaGetF32(accVar, ii) * invSum
          if gateData != nil:
            let g = gArr[qBase + d]
            val = val / (1.0'f32 + hippoExpf(-g))
          outArr[qBase + d] = val
      storeTile(dOff + 0'i32, o0); storeTile(dOff + 16'i32, o1)
      storeTile(dOff + 32'i32, o2); storeTile(dOff + 48'i32, o3)

  proc attentionQsaSparseGqa8Wmma128Kernel(dst, qData, gateData: ptr cfloat,
                                           kCache, vCache: ptr uint16,
                                           selPools: ptr int32,
                                           nHead, nHeadKv, headDim, startPos, kpool, nTopPools: cint,
                                           scale: cfloat) {.hippoGlobal.} =
    ## 128T (4-warp x 64 dims) O(nTopPools) sparse-gather WMMA QSA prefill (kpool=4, headDim=256, kvGroup=8) + fused gate.
    qsaSparseGqa8Wmma128Body(false, 0'i64)

  proc attentionQsaSparseGqa8Wmma128Q8Kernel(dst, qData, gateData: ptr cfloat,
                                             kCache, vCache: ptr uint8,
                                             selPools: ptr int32,
                                             nHead, nHeadKv, headDim, startPos, kpool, nTopPools: cint,
                                             kvScaleOffBytes: int64,
                                             scale: cfloat) {.hippoGlobal.} =
    ## 128T sparse-gather WMMA QSA prefill over split-layout Q8_0 KV cache + fused gate.
    qsaSparseGqa8Wmma128Body(true, kvScaleOffBytes)

proc gpuQsaTopKPools*(selPoolsOut, scoresIn: pointer, seqLen, nPools, nTopPools: int,
                      stream: HippoStream) =
  ## Run exact 4-pass 8-bit descending radix Top-K pool selection for each query token.
  if seqLen <= 0 or nTopPools <= 0:
    return
  let topGrid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var selPtr = selPoolsOut; var scIn = scoresIn
  var np = nPools.cint; var ntp = nTopPools.cint
  hippoLaunchKernel(qsaTopKPoolsKernel, gridDim = topGrid, blockDim = blk,
                    stream = stream, args = hippoArgs(selPtr, scIn, np, ntp))

proc canQsaDirectFp16Out*(nHead, nHeadKv, headDim, seqLen, kpool, nPools, nTopPools: int): bool =
  ## Return true when gpuQsaSparseAttention dispatches the GQA-4 Bc32 kernel supporting direct FP16 output.
  when HippoWarpSize >= 32 and HasWmma16 and declared(hippoLoadU64):
    ((gpuSupportsWmma16() and seqLen >= PrefillWmmaMinSeq) or (gpuSupportsSmallWmma16() and seqLen >= 32)) and
      headDim == 256 and kpool == 4 and seqLen > AttnSplitMaxSeq and
      nPools > 0 and nPools <= 4 * nTopPools and
      nHeadKv > 0 and (nHead and 3) == 0 and (nHead div nHeadKv) >= 4 and ((nHead div nHeadKv) and 3) == 0
  else:
    discard nHead; discard nHeadKv; discard headDim; discard seqLen
    discard kpool; discard nPools; discard nTopPools
    false

const
  QsaScoreMaxSeq* = 128

proc qsaScoreMaxRows*(maxSeqLen, maxPools: int): int {.inline.} =
  ## Return QSA score buffer row capacity capped at 16 MiB so prefill scores and Top-K launch once instead of chunking at 128.
  if maxPools <= 0:
    return QsaScoreMaxSeq
  let capByMem = max(QsaScoreMaxSeq, (4 * 1024 * 1024) div maxPools)
  min(maxSeqLen, capByMem)

proc gpuQsaSparseAttention*(dst, q, kCache, vCache, idxQ, pooledK, scoresBuf, selPoolsBuf: pointer,
                            nHead, nHeadKv, headDim, nIdxHead, idxDim,
                            startPos, seqLen, kpool, nPools, nTopPools: int,
                            stream: HippoStream,
                            partAcc: pointer = nil, partMax: pointer = nil, partSum: pointer = nil,
                            gate: pointer = nil, outIsFp16 = false,
                            qIsFp16 = false, gateIsFp16 = false,
                            kvScaleOffBytes = 0,
                            scoreMaxRows: int = QsaScoreMaxSeq) =
  ## Score candidate pools with QSA indexer, pick top nTopPools blocks, and run sparse attention over FP16 or Q8_0 KV cache.
  when not (HippoWarpSize >= 32 and HasWmma16 and declared(hippoLoadU64)):
    discard outIsFp16; discard qIsFp16; discard gateIsFp16
  let blk = newDim3(GpuBlockSize.uint32)
  var scOut = scoresBuf; var pk = pooledK
  var nih = nIdxHead.cint; var id = idxDim.cint; var kp = kpool.cint
  var sp = startPos.cint; var np = nPools.cint
  var idxScale = cfloat(1.0 / math.sqrt(float(idxDim)))
  var ntp = nTopPools.cint
  let maxChunkRows = max(QsaScoreMaxSeq, scoreMaxRows)
  var qOff = 0
  while qOff < seqLen:
    let qChunk = min(maxChunkRows, seqLen - qOff)
    var iq = cast[pointer](cast[uint](idxQ) + uint(qOff * nIdxHead * idxDim * sizeof(float32)))
    var spChunk = cint(startPos + qOff)
    when HippoWarpSize >= 32:
      var usedWmmaScore = false
      when HasWmma16:
        if ((gpuSupportsWmma16() and qChunk >= PrefillWmmaMinSeq) or (gpuSupportsSmallWmma16() and qChunk >= 16)) and
           idxDim == 128 and nPools >= 32:
          var sl = qChunk.cint
          let wmmaGrid = newDim3(((nPools + 63) div 64).uint32, ((qChunk + 63) div 64).uint32)
          hippoLaunchKernel(qsaScorePoolsWmma128Kernel, gridDim = wmmaGrid,
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(scOut, iq, pk, nih, kp, spChunk, sl, np, idxScale))
          usedWmmaScore = true
      if not usedWmmaScore:
        if (idxDim and 3) == 0:
          let warpGrid = newDim3(((nPools + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32, qChunk.uint32)
          hippoLaunchKernel(qsaScorePoolsWarpKernel, gridDim = warpGrid, blockDim = blk,
                            stream = stream,
                            args = hippoArgs(scOut, iq, pk, nih, id, kp, spChunk, np, idxScale))
        else:
          let scoreGrid = newDim3(((nPools + GpuBlockSize - 1) div GpuBlockSize).uint32, qChunk.uint32)
          hippoLaunchKernel(qsaScorePoolsKernel, gridDim = scoreGrid, blockDim = blk,
                            stream = stream,
                            args = hippoArgs(scOut, iq, pk, nih, id, kp, spChunk, np, idxScale))
    else:
      let scoreGrid = newDim3(((nPools + GpuBlockSize - 1) div GpuBlockSize).uint32, qChunk.uint32)
      hippoLaunchKernel(qsaScorePoolsKernel, gridDim = scoreGrid, blockDim = blk,
                        stream = stream,
                        args = hippoArgs(scOut, iq, pk, nih, id, kp, spChunk, np, idxScale))

    let topGrid = newDim3(qChunk.uint32)
    var selChunk = cast[pointer](cast[uint](selPoolsBuf) + uint(qOff * nTopPools * sizeof(int32)))
    hippoLaunchKernel(qsaTopKPoolsKernel, gridDim = topGrid, blockDim = blk,
                      stream = stream, args = hippoArgs(selChunk, scOut, np, ntp))
    qOff += qChunk

  var selPtr = selPoolsBuf

  let attnGrid = newDim3(nHead.uint32, seqLen.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var attnScale = cfloat(1.0 / math.sqrt(float(headDim)))
  let isQ8 = kvScaleOffBytes > 0
  var scOff = int64(kvScaleOffBytes)
  when HippoWarpSize >= 32:
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and seqLen <= AttnSplitMaxSeq:
        var pa = partAcc; var pm = partMax; var ps = partSum; var gp = gate
        when declared(hippoLoadU64):
          if headDim == 256 and kpool == 4 and nHeadKv > 0 and nHead == nHeadKv * 8:
            var nsp = (if seqLen == 1: 32'i32 else: 16'i32)
            if isQ8:
              hippoLaunchKernel(attentionQsaSparseGqa8LdsSplitQ8Kernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr,
                                                 nh, nhk, hd, sp, kp, ntp, nsp, scOff, attnScale))
            else:
              hippoLaunchKernel(attentionQsaSparseGqa8LdsSplitKernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr,
                                                 nh, nhk, hd, sp, kp, ntp, nsp, attnScale))
            hippoLaunchKernel(attentionSplitCombineKernel,
                              gridDim = attnGrid, blockDim = blk, stream = stream,
                              args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
            return
        var nsp = (if seqLen == 1: 8'i32 else: 4'i32)
        if isQ8:
          hippoLaunchKernel(attentionQsaSparseSplitQ8Kernel,
                            gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr,
                                             nh, nhk, hd, sp, kp, ntp, nsp, scOff, attnScale))
        else:
          hippoLaunchKernel(attentionQsaSparseSplitKernel,
                            gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr,
                                             nh, nhk, hd, sp, kp, ntp, nsp, attnScale))
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = attnGrid, blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
        return
      when HasWmma16 and declared(hippoLoadU64):
        if ((gpuSupportsWmma16() and seqLen >= PrefillWmmaMinSeq) or (gpuSupportsSmallWmma16() and seqLen >= 32)) and
           headDim == 256 and kpool == 4 and seqLen > AttnSplitMaxSeq:
          var gp = gate
          if seqLen >= 32 and nPools > 0 and nPools <= 4 * nTopPools and
             nHeadKv > 0 and (nHead and 3) == 0 and (nHead div nHeadKv) >= 4 and ((nHead div nHeadKv) and 3) == 0:
            let maskWords = (nPools + 31) div 32
            var sl = seqLen.cint; var mw = maskWords.cint
            var scLog2 = cfloat(float(attnScale) * float(QsaWmmaLog2E))
            var f16Q = if qIsFp16: 1'i32 else: 0'i32
            var f16G = if gateIsFp16: 1'i32 else: 0'i32
            var f16Out = if outIsFp16: 1'i32 else: 0'i32
            hippoLaunchKernel(qsaBuildPoolMaskKernel, gridDim = newDim3(seqLen.uint32),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(scOut, selPtr, sl, ntp, mw))
            let gqaBlkDim = newDim3(256'u32)
            if isQ8:
              hippoLaunchKernel(attentionQsaMaskedFlashWmmaGqa4Bc32Q8Kernel,
                                gridDim = newDim3(((seqLen + 15) div 16).uint32, (nHead div 4).uint32),
                                blockDim = gqaBlkDim, stream = stream,
                                args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, scOut,
                                                 nh, nhk, sp, sl, kp, mw, scOff, scLog2, f16Q, f16G, f16Out))
            else:
              hippoLaunchKernel(attentionQsaMaskedFlashWmmaGqa4Bc32Kernel,
                                gridDim = newDim3(((seqLen + 15) div 16).uint32, (nHead div 4).uint32),
                                blockDim = gqaBlkDim, stream = stream,
                                args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, scOut,
                                                 nh, nhk, sp, sl, kp, mw, scLog2, f16Q, f16G, f16Out))
            return
          if seqLen >= 32 and nPools > 0 and nPools <= 3 * nTopPools:
            # scoresBuf is dead after qsaTopKPoolsKernel and has >= maskWords uint32s/token.
            let maskWords = (nPools + 31) div 32
            var sl = seqLen.cint; var mw = maskWords.cint
            hippoLaunchKernel(qsaBuildPoolMaskKernel, gridDim = newDim3(seqLen.uint32),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(scOut, selPtr, sl, ntp, mw))
            if isQ8:
              hippoLaunchKernel(attentionQsaMaskedFlashWmma64Q8Kernel,
                                gridDim = newDim3(nHead.uint32, ((seqLen + 63) div 64).uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, scOut,
                                                 nh, nhk, hd, sp, sl, kp, mw, scOff, attnScale))
            else:
              hippoLaunchKernel(attentionQsaMaskedFlashWmma64Kernel,
                                gridDim = newDim3(nHead.uint32, ((seqLen + 63) div 64).uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, scOut,
                                                 nh, nhk, hd, sp, sl, kp, mw, attnScale))
            return
          if nHeadKv > 0 and nHead == nHeadKv * 8:
            if isQ8:
              hippoLaunchKernel(attentionQsaSparseGqa8Wmma128Q8Kernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32),
                                blockDim = newDim3(128'u32), stream = stream,
                                args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, selPtr,
                                                 nh, nhk, hd, sp, kp, ntp, scOff, attnScale))
            else:
              hippoLaunchKernel(attentionQsaSparseGqa8Wmma128Kernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32),
                                blockDim = newDim3(128'u32), stream = stream,
                                args = hippoArgs(dPtr, qPtr, gp, kcPtr, vcPtr, selPtr,
                                                 nh, nhk, hd, sp, kp, ntp, attnScale))
            return
      if isQ8:
        hippoLaunchKernel(attentionQsaSparse8WarpQ8Kernel, gridDim = attnGrid, blockDim = blk,
                          stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr,
                                           nh, nhk, hd, sp, kp, ntp, scOff, attnScale))
      else:
        hippoLaunchKernel(attentionQsaSparse8WarpKernel, gridDim = attnGrid, blockDim = blk,
                          stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr,
                                           nh, nhk, hd, sp, kp, ntp, attnScale))
      if gate != nil:
        gpuAttnGate(dst, gate, nHead * headDim * seqLen, stream)
      return
  if isQ8:
    hippoLaunchKernel(attentionQsaSparseQ8Kernel, gridDim = attnGrid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr,
                                       nh, nhk, hd, sp, kp, ntp, scOff, attnScale))
  else:
    hippoLaunchKernel(attentionQsaSparseKernel, gridDim = attnGrid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr,
                                       nh, nhk, hd, sp, kp, ntp, attnScale))
  if gate != nil:
    gpuAttnGate(dst, gate, nHead * headDim * seqLen, stream)

# ---------------------------------------------------------------------------
# Device-position QSA sparse attention kernels (HIP Graph captureable > 2048)
# ---------------------------------------------------------------------------

proc qsaPoolKeysDevPosKernel(pooledOut: ptr uint16, idxKRaw, kNormW: ptr cfloat, posBuf: ptr cint,
                             idxDim, kpool, ropeDim, seqLen: cint,
                             eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Build FP16 pooled/normed/RoPE indexer keys for nPools = (posBuf[0] + seqLen) div kpool.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]
  let p = cint(blockIdx.x)
  let nPools = (cast[ptr UncheckedArray[cint]](posBuf)[0] + seqLen) div kpool
  if p >= nPools:
    return
  let tid = int(threadIdx.x)
  let raw = cast[ptr UncheckedArray[cfloat]](idxKRaw)
  let nw = cast[ptr UncheckedArray[cfloat]](kNormW)
  let outp = cast[ptr UncheckedArray[uint16]](pooledOut)
  let firstPos = p * kpool
  let invKpool = 1.0'f32 / cfloat(kpool)

  var sumSq = 0.0'f32
  var d = cint(tid)
  while d < idxDim:
    var m = 0.0'f32
    var j = 0'i32
    while j < kpool:
      m = m + raw[(firstPos + j) * idxDim + d]
      j = j + 1'i32
    m = m * invKpool
    sMean[d] = m
    sumSq = hippoFmaf(m, m, sumSq)
    d = d + GpuBlockSize.cint
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(idxDim) + eps)

  d = cint(tid)
  while d < idxDim:
    sMean[d] = sMean[d] * invRms * nw[d]
    d = d + GpuBlockSize.cint
  hippoSyncthreads()

  let halfRope = ropeDim shr 1'i32
  let posF = cfloat(firstPos)
  d = cint(tid)
  while d < idxDim:
    var val = sMean[d]
    if d < halfRope:
      let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(d) / cfloat(ropeDim))
      let angle = posF * invFreq
      val = sMean[d] * hippoCos(angle) - sMean[d + halfRope] * hippoSin(angle)
    elif d < ropeDim:
      let pair = d - halfRope
      let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
      let angle = posF * invFreq
      val = sMean[pair] * hippoSin(angle) + sMean[d] * hippoCos(angle)
    outp[p * idxDim + d] = hippoFloatToHalf(val)
    d = d + GpuBlockSize.cint

proc qsaScorePoolsDevPosKernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16, posBuf: ptr cint,
                               nIdxHead, idxDim, kpool, seqLen: cint,
                               scale: cfloat) {.hippoGlobal.} =
  ## Score candidate FP16 pools using startPos = posBuf[0] for HIP Graph capture.
  let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
  let nPools = (startPos + seqLen) div kpool
  let t = cint(blockIdx.y)
  let p = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if p >= nPools:
    return
  let qPos = startPos + t
  let blockLastPos = (p + 1'i32) * kpool - 1'i32
  let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
  if blockLastPos > qPos:
    scores[t * nPools + p] = -1e30'f32
    return
  let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
  let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
  let kBase = p * idxDim
  var total = 0.0'f32
  var h = 0'i32
  while h < nIdxHead:
    let qBase = (t * nIdxHead + h) * idxDim
    var dot = 0.0'f32
    var d = 0'i32
    while d < idxDim:
      dot = hippoFmaf(qArr[qBase + d], hippoHalfToFloat(kArr[kBase + d]), dot)
      d = d + 1'i32
    if dot > 0.0'f32:
      total = total + dot * scale
    h = h + 1'i32
  scores[t * nPools + p] = total

when HippoWarpSize >= 32:
  proc qsaScorePoolsDevPosWarpKernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16, posBuf: ptr cint,
                                     nIdxHead, idxDim, kpool, seqLen: cint,
                                     scale: cfloat) {.hippoGlobal.} =
    ## Warp-coalesced FP16 QSA pool scorer reading startPos from posBuf[0] (HIP Graph safe).
    let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
    let nPools = (startPos + seqLen) div kpool
    let tid = int(threadIdx.x)
    let warpId = cint(tid shr 5)
    let lane = cint(tid and 31)
    let t = cint(blockIdx.y)
    let p = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if p >= nPools:
      return
    let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
    let qPos = startPos + t
    let blockLastPos = (p + 1'i32) * kpool - 1'i32
    if blockLastPos > qPos:
      if lane == 0'i32:
        scores[t * nPools + p] = -1e30'f32
      return
    let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
    let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
    qsaScoreOnePoolWarp(scores, qArr, kArr, t * nPools + p, t * nIdxHead,
                        int64(p) * int64(idxDim), nIdxHead, idxDim, lane, scale)

  proc qsaScorePoolsDevPosMtpWarpKernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16, posBuf: ptr cint,
                                        nIdxHead, kpool, seqLen: cint,
                                        scale: cfloat) {.hippoGlobal.} =
    ## Opt #144/#145: Fused multi-token FP16 QSA pool scorer (idxDim=128) reading pooledK ONCE across all seqLen MTP tokens.
    let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
    let nPools = (startPos + seqLen) div kpool
    let tid = int(threadIdx.x)
    let warpId = cint(tid shr 5)
    let lane = cint(tid and 31)
    let p = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if p >= nPools:
      return
    let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
    let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
    let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
    var k0, k1, k2, k3: cfloat
    let kOff = int64(p) * 128'i64 + int64(lane * 4'i32)
    loadPooledK4Fp16(kArr, kOff, k0, k1, k2, k3)
    let blockLastPos = (p + 1'i32) * kpool - 1'i32
    var t = 0'i32
    while t < seqLen:
      let qPos = startPos + t
      if blockLastPos > qPos:
        if lane == 0'i32:
          scores[t * nPools + p] = -1e30'f32
      else:
        var total = 0.0'f32
        let qTokOff = t * nIdxHead
        var h = 0'i32
        while h < nIdxHead:
          let qOff = (qTokOff + h) * 128'i32 + lane * 4'i32
          var q0, q1, q2, q3: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr qArr[qOff], q0, q1, q2, q3)
          else:
            q0 = qArr[qOff]; q1 = qArr[qOff + 1'i32]; q2 = qArr[qOff + 2'i32]; q3 = qArr[qOff + 3'i32]
          let dot = warpReduceSum(hippoFmaf(q0, k0, hippoFmaf(q1, k1, hippoFmaf(q2, k2, q3 * k3))))
          if lane == 0'i32 and dot > 0.0'f32:
            total = total + dot * scale
          h = h + 1'i32
        if lane == 0'i32:
          scores[t * nPools + p] = total
      t = t + 1'i32

proc qsaTopKPoolsDevPosKernel(selPoolsOut: ptr int32, scoresIn: ptr cfloat, posBuf: ptr cint,
                              kpool, seqLen, maxTopPools: cint) {.hippoGlobal.} =
  ## Exact 4-pass 8-bit radix Top-K pool selection reading nPools from posBuf[0].
  let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
  let nPools = (startPos + seqLen) div kpool
  let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
  let t = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let scores = cast[ptr UncheckedArray[cfloat]](scoresIn)
  let sel = cast[ptr UncheckedArray[int32]](selPoolsOut)
  let sBase = t * nPools
  let oBase = t * nTopPools
  qsaTopKSelectBody(sel, scores, sBase, oBase, nPools, nTopPools, tid)

proc attentionQsaSparseDevPosKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                    selPools: ptr int32, posBuf: ptr cint,
                                    nHead, nHeadKv, headDim, seqLen, kpool, maxTopPools: cint,
                                    scale: cfloat) {.hippoGlobal.} =
  ## Sparse QSA GQA attention over FP16 KV cache reading startPos from posBuf[0].
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
  let nPools = (startPos + seqLen) div kpool
  let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let maxKeyPos = startPos + t
  let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let kArr = cast[ptr UncheckedArray[uint16]](kCache)
  let vArr = cast[ptr UncheckedArray[uint16]](vCache)
  let sel = cast[ptr UncheckedArray[int32]](selPools)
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
  var stepIdx = 0'i32

  var spIdx = 0'i32
  while spIdx < nTopPools:
    let poolId = sel[t * nTopPools + spIdx]
    if poolId >= 0'i32:
      var j = 0'i32
      while j < kpool:
        let kp = poolId * kpool + j
        if kp <= maxKeyPos:
          attnStepFp16(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                       q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                       maxScore, sumExp, acc0, acc1, acc2, acc3)
          stepIdx = stepIdx + 1'i32
        j = j + 1'i32
    spIdx = spIdx + 1'i32

  var kp = tailStart
  while kp <= maxKeyPos:
    attnStepFp16(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                 q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                 maxScore, sumExp, acc0, acc1, acc2, acc3)
    stepIdx = stepIdx + 1'i32
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

proc attentionQsaSparseDevPosQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                      selPools: ptr int32, posBuf: ptr cint,
                                      nHead, nHeadKv, headDim, seqLen, kpool, maxTopPools: cint,
                                      kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
  ## Sparse QSA GQA attention over Q8_0 KV cache reading startPos from posBuf[0] (fallback / SIMPLE).
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
  let nPools = (startPos + seqLen) div kpool
  let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let maxKeyPos = startPos + t
  let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let sel = cast[ptr UncheckedArray[int32]](selPools)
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
  var stepIdx = 0'i32
  var spIdx = 0'i32
  while spIdx < nTopPools:
    let poolId = sel[t * nTopPools + spIdx]
    if poolId >= 0'i32:
      var j = 0'i32
      while j < kpool:
        let kp = poolId * kpool + j
        if kp <= maxKeyPos:
          attnStepQ8(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                     q0, q1, q2, q3, kCache, vCache, kvScaleOffBytes, sBuf, scale,
                     maxScore, sumExp, acc0, acc1, acc2, acc3)
          stepIdx = stepIdx + 1'i32
        j = j + 1'i32
    spIdx = spIdx + 1'i32

  var kp = tailStart
  while kp <= maxKeyPos:
    attnStepQ8(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
               q0, q1, q2, q3, kCache, vCache, kvScaleOffBytes, sBuf, scale,
               maxScore, sumExp, acc0, acc1, acc2, acc3)
    stepIdx = stepIdx + 1'i32
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

proc gpuQsaPoolKeysDevPos*(pooledOut, idxKRaw, kNormW, posBuf: pointer,
                           idxDim, kpool, ropeDim, maxPools, seqLen: int,
                           eps, freqBase: float32, stream: HippoStream) =
  ## Graph-captureable QSA indexer key pooling reading current position from posBuf[0].
  if maxPools <= 0:
    return
  let grid = newDim3(maxPools.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var po = pooledOut; var raw = idxKRaw; var nw = kNormW; var pb = posBuf
  var id = idxDim.cint; var kp = kpool.cint; var rd = ropeDim.cint; var sl = seqLen.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(qsaPoolKeysDevPosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(po, raw, nw, pb, id, kp, rd, sl, e, fb))

when HippoWarpSize >= 32:
  proc attentionQsaSparseDevPos8WarpKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                           selPools: ptr int32, posBuf: ptr cint,
                                           nHead, nHeadKv, headDim, seqLen, kpool, maxTopPools: cint,
                                           scale: cfloat) {.hippoGlobal.} =
    ## Zero-inner-barrier 8-warp Flash-Decoding sparse QSA attention reading startPos from posBuf[0].
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
    let nPools = (startPos + seqLen) div kpool
    let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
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
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](kCache)
    let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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

    let selBase = t * nTopPools
    var spIdx = cint(warpId)
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        let kpBase = poolId * kpool
        var j = 0'i32
        while j < kpool:
          let kp = kpBase + j
          if kp <= maxKeyPos:
            attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                             q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          j = j + 1'i32
      spIdx = spIdx + GpuWarpsPerBlock.cint

    var kp = tailStart + cint(warpId)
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

  proc attentionQsaSparseDevPosSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                           kCache, vCache: ptr uint16,
                                           selPools: ptr int32, posBuf: ptr cint,
                                           nHead, nHeadKv, headDim, seqLen, kpool, maxTopPools, nSplits: cint,
                                           scale: cfloat) {.hippoGlobal.} =
    ## Split-K 8-warp Flash-Decoding sparse QSA phase 1 reading startPos from posBuf[0] (HIP Graph safe).
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
    let nPools = (startPos + seqLen) div kpool
    let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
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
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let kArr = cast[ptr UncheckedArray[uint16]](kCache)
    let vArr = cast[ptr UncheckedArray[uint16]](vCache)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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
    let selBase = t * nTopPools
    var spIdx = s * GpuWarpsPerBlock.cint + cint(warpId)
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        let kpBase = poolId * kpool
        var j = 0'i32
        while j < kpool:
          let kp = kpBase + j
          if kp <= maxKeyPos:
            attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                             q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          j = j + 1'i32
      spIdx = spIdx + step

    var kp = tailStart + s * GpuWarpsPerBlock.cint + cint(warpId)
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

  when declared(hippoLoadU64):
    proc attentionQsaSparseDevPosGqa8LdsSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                                    kCache, vCache: ptr uint16,
                                                    selPools: ptr int32, posBuf: ptr cint,
                                                    nHead, nHeadKv, headDim, seqLen, kpool, maxTopPools, nSplits: cint,
                                                    scale: cfloat) {.hippoGlobal.} =
      ## GQA-8 cooperative LDS-T8 QSA sparse split-K FlashDecoding reading startPos from posBuf[0] (HIP Graph safe).
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sValid {.hippoShared.}: array[8, int32]
      let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
      let nPools = (startPos + seqLen) div kpool
      let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qBase = (t * nHead + h) * headDim
      let maxKeyPos = startPos + t
      let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let kArr = cast[ptr UncheckedArray[uint16]](kCache)
      let vArr = cast[ptr UncheckedArray[uint16]](vCache)
      let sel = cast[ptr UncheckedArray[int32]](selPools)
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

      let selBase = t * nTopPools
      gqa8QsaSparseLoop(kArr, vArr, sel, sK, sV, sValid, lane, warpId,
                        kvDim, kvHeadOff, b0, b1,
                        q0, q1, q2, q3, q4, q5, q6, q7, scale,
                        wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                        selBase, nTopPools, maxKeyPos, tailStart, s, nSplits)

      let slot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[slot] = wMax; pSum[slot] = wSum
      let accBase = slot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

    proc attentionQsaSparseDevPosGqa8LdsSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                                      kCache, vCache: ptr uint8,
                                                      selPools: ptr int32, posBuf: ptr cint,
                                                      nHead, nHeadKv, headDim, seqLen, kpool, maxTopPools, nSplits: cint,
                                                      kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
      ## GQA-8 cooperative direct-Q8 LDS-T8 QSA sparse split-K FlashDecoding over Q8_0 KV cache reading startPos from posBuf[0].
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sKS {.hippoShared.}: array[8 * 8, cfloat]
      var sVS {.hippoShared.}: array[8 * 8, cfloat]
      var sValid {.hippoShared.}: array[8, int32]
      let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
      let nPools = (startPos + seqLen) div kpool
      let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
      let kvHead = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      let s = cint(blockIdx.z)
      let tid = int(threadIdx.x)
      let warpId = tid shr 5
      let lane = tid and 31
      let h = kvHead * 8'i32 + cint(warpId)
      let kvDim = nHeadKv * headDim
      let kvHeadOff = kvHead * headDim
      let qBase = (t * nHead + h) * headDim
      let maxKeyPos = startPos + t
      let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
      let qArr = cast[ptr UncheckedArray[cfloat]](qData)
      let sel = cast[ptr UncheckedArray[int32]](selPools)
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

      let selBase = t * nTopPools
      gqa8QsaSparseLoopQ8(kCache, vCache, kvScaleOffBytes, sel, sK, sV, sKS, sVS, sValid, lane, warpId,
                          kvDim, kvHeadOff, b0, b1,
                          q0, q1, q2, q3, q4, q5, q6, q7, scale,
                          wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                          selBase, nTopPools, maxKeyPos, tailStart, s, nSplits)

      let slot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[slot] = wMax; pSum[slot] = wSum
      let accBase = slot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

  proc attentionQsaSparseDevPos8WarpQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                             selPools: ptr int32, posBuf: ptr cint,
                                             nHead, nHeadKv, headDim, seqLen, kpool, maxTopPools: cint,
                                             kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## Zero-inner-barrier 8-warp Flash-Decoding sparse QSA attention over Q8_0 KV cache reading startPos from posBuf[0].
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
    let nPools = (startPos + seqLen) div kpool
    let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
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
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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
    let selBase = t * nTopPools
    var spIdx = cint(warpId)
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        let kpBase = poolId * kpool
        var j = 0'i32
        while j < kpool:
          let kp = kpBase + j
          if kp <= maxKeyPos:
            attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                           q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                           wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          j = j + 1'i32
      spIdx = spIdx + GpuWarpsPerBlock.cint

    var kp = tailStart + cint(warpId)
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

  proc attentionQsaSparseDevPosSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                             kCache, vCache: ptr uint8,
                                             selPools: ptr int32, posBuf: ptr cint,
                                             nHead, nHeadKv, headDim, seqLen, kpool, maxTopPools, nSplits: cint,
                                             kvScaleOffBytes: int64, scale: cfloat) {.hippoGlobal.} =
    ## Split-K 8-warp Flash-Decoding sparse QSA attention phase 1 over Q8_0 KV cache using posBuf[0].
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let startPos = cast[ptr UncheckedArray[cint]](posBuf)[0]
    let nPools = (startPos + seqLen) div kpool
    let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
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
    let tailStart = ((maxKeyPos + 1'i32) div kpool) * kpool
    let qArr = cast[ptr UncheckedArray[cfloat]](qData)
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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
    let selBase = t * nTopPools
    let step = nSplits * GpuWarpsPerBlock.cint
    var spIdx = s * GpuWarpsPerBlock.cint + cint(warpId)
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        let kpBase = poolId * kpool
        var j = 0'i32
        while j < kpool:
          let kp = kpBase + j
          if kp <= maxKeyPos:
            attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                           q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                           wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
          j = j + 1'i32
      spIdx = spIdx + step

    if s == 0'i32:
      var kp = tailStart + cint(warpId)
      while kp <= maxKeyPos:
        attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kCache, vCache, kvScaleOffBytes, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
        kp = kp + GpuWarpsPerBlock.cint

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

proc gpuQsaSparseAttentionDevPos*(dst, q, kCache, vCache, idxQ, pooledK, scoresBuf, selPoolsBuf, posBuf: pointer,
                                  nHead, nHeadKv, headDim, nIdxHead, idxDim,
                                  seqLen, kpool, maxPools, maxTopPools: int,
                                  stream: HippoStream,
                                  partAcc: pointer = nil, partMax: pointer = nil, partSum: pointer = nil,
                                  gate: pointer = nil,
                                  kvScaleOffBytes = 0,
                                  launchPools = 0) =
  ## Graph-captureable QSA sparse scoring, radix Top-K, and FP16 or Q8_0 KV sparse attention using posBuf[0].
  let blk = newDim3(GpuBlockSize.uint32)
  let effPools = if launchPools > 0 and launchPools < maxPools: launchPools else: maxPools
  var scOut = scoresBuf; var iq = idxQ; var pk = pooledK; var pb = posBuf
  var nih = nIdxHead.cint; var id = idxDim.cint; var kp = kpool.cint; var sl = seqLen.cint
  var idxScale = cfloat(1.0 / math.sqrt(float(idxDim)))
  when HippoWarpSize >= 32:
    if seqLen > 1 and idxDim == 128:
      let warpGrid = newDim3(((effPools + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32, 1'u32)
      hippoLaunchKernel(qsaScorePoolsDevPosMtpWarpKernel, gridDim = warpGrid, blockDim = blk,
                        stream = stream,
                        args = hippoArgs(scOut, iq, pk, pb, nih, kp, sl, idxScale))
    elif (idxDim and 3) == 0:
      let warpGrid = newDim3(((effPools + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32, seqLen.uint32)
      hippoLaunchKernel(qsaScorePoolsDevPosWarpKernel, gridDim = warpGrid, blockDim = blk,
                        stream = stream,
                        args = hippoArgs(scOut, iq, pk, pb, nih, id, kp, sl, idxScale))
    else:
      let scoreGrid = newDim3(((effPools + GpuBlockSize - 1) div GpuBlockSize).uint32, seqLen.uint32)
      hippoLaunchKernel(qsaScorePoolsDevPosKernel, gridDim = scoreGrid, blockDim = blk,
                        stream = stream,
                        args = hippoArgs(scOut, iq, pk, pb, nih, id, kp, sl, idxScale))
  else:
    let scoreGrid = newDim3(((effPools + GpuBlockSize - 1) div GpuBlockSize).uint32, seqLen.uint32)
    hippoLaunchKernel(qsaScorePoolsDevPosKernel, gridDim = scoreGrid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(scOut, iq, pk, pb, nih, id, kp, sl, idxScale))

  let topGrid = newDim3(seqLen.uint32)
  var selPtr = selPoolsBuf; var mtp = maxTopPools.cint
  hippoLaunchKernel(qsaTopKPoolsDevPosKernel, gridDim = topGrid, blockDim = blk,
                    stream = stream, args = hippoArgs(selPtr, scOut, pb, kp, sl, mtp))

  let attnGrid = newDim3(nHead.uint32, seqLen.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var attnScale = cfloat(1.0 / math.sqrt(float(headDim)))
  let isQ8 = kvScaleOffBytes > 0
  var scOff = int64(kvScaleOffBytes)
  when HippoWarpSize >= 32:
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and seqLen <= AttnSplitMaxSeq:
        var pa = partAcc; var pm = partMax; var ps = partSum; var gp = gate
        when declared(hippoLoadU64):
          if headDim == 256 and kpool == 4 and nHeadKv > 0 and nHead == nHeadKv * 8:
            var nsp = (if seqLen == 1: 32'i32 else: 16'i32)
            if isQ8:
              hippoLaunchKernel(attentionQsaSparseDevPosGqa8LdsSplitQ8Kernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr, pb,
                                                 nh, nhk, hd, sl, kp, mtp, nsp, scOff, attnScale))
            else:
              hippoLaunchKernel(attentionQsaSparseDevPosGqa8LdsSplitKernel,
                                gridDim = newDim3(nHeadKv.uint32, seqLen.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr, pb,
                                                 nh, nhk, hd, sl, kp, mtp, nsp, attnScale))
            hippoLaunchKernel(attentionSplitCombineKernel,
                              gridDim = attnGrid, blockDim = blk, stream = stream,
                              args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
            return
        var nsp = (if seqLen == 1: 8'i32 else: 4'i32)
        if isQ8:
          hippoLaunchKernel(attentionQsaSparseDevPosSplitQ8Kernel,
                            gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr, pb,
                                             nh, nhk, hd, sl, kp, mtp, nsp, scOff, attnScale))
        else:
          hippoLaunchKernel(attentionQsaSparseDevPosSplitKernel,
                            gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr, pb,
                                             nh, nhk, hd, sl, kp, mtp, nsp, attnScale))
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = attnGrid, blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
        return
      if isQ8:
        hippoLaunchKernel(attentionQsaSparseDevPos8WarpQ8Kernel, gridDim = attnGrid, blockDim = blk,
                          stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr, pb,
                                           nh, nhk, hd, sl, kp, mtp, scOff, attnScale))
      else:
        hippoLaunchKernel(attentionQsaSparseDevPos8WarpKernel, gridDim = attnGrid, blockDim = blk,
                          stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr, pb,
                                           nh, nhk, hd, sl, kp, mtp, attnScale))
      if gate != nil:
        gpuAttnGate(dst, gate, nHead * headDim * seqLen, stream)
      return
  if isQ8:
    hippoLaunchKernel(attentionQsaSparseDevPosQ8Kernel, gridDim = attnGrid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr, pb,
                                       nh, nhk, hd, sl, kp, mtp, scOff, attnScale))
  else:
    hippoLaunchKernel(attentionQsaSparseDevPosKernel, gridDim = attnGrid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr, pb,
                                       nh, nhk, hd, sl, kp, mtp, attnScale))
  if gate != nil:
    gpuAttnGate(dst, gate, nHead * headDim * seqLen, stream)

# ---------------------------------------------------------------------------
# Multi-slot batched PLE conv and QSA raw indexer K store
# ---------------------------------------------------------------------------

proc pleDilatedConvSiluAddBatchedKernel(convState, resHc, gated, convIn, convW: ptr cfloat,
                                        slotArr: ptr cint, pleSlotElems: int64,
                                        hcDim, kern, dil: cint) {.hippoGlobal.} =
  ## Batched PLE dilated depthwise conv1d + SiLU + residual add across independent slots.
  let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if ch >= hcDim:
    return
  let t = cint(blockIdx.y)
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let st = cast[ptr UncheckedArray[cfloat]](
    addr cast[ptr UncheckedArray[cfloat]](convState)[int64(slot) * pleSlotElems])
  let res = cast[ptr UncheckedArray[cfloat]](resHc)
  let gt = cast[ptr UncheckedArray[cfloat]](gated)
  let inp = cast[ptr UncheckedArray[cfloat]](convIn)
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let hist = (kern - 1'i32) * dil
  let wBase = ch * kern
  let pos = t * hcDim + ch
  let xNew = inp[pos]

  var sum = 0.0'f32
  var k = 0'i32
  while k < kern - 1'i32:
    sum = hippoFmaf(st[(k * dil) * hcDim + ch], w[wBase + k], sum)
    k = k + 1'i32
  sum = hippoFmaf(xNew, w[wBase + kern - 1'i32], sum)
  let convOut = sum / (1.0'f32 + hippoExpf(-sum))
  res[pos] = res[pos] + gt[pos] + convOut

  var h = 0'i32
  while h < hist - 1'i32:
    st[h * hcDim + ch] = st[(h + 1'i32) * hcDim + ch]
    h = h + 1'i32
  if hist > 0'i32:
    st[(hist - 1'i32) * hcDim + ch] = xNew

proc gpuPleDilatedConvSiluAddBatched*(convState, resHc, gated, convIn, convW, slotBuf: pointer,
                                      pleSlotElems: int64,
                                      hcDim, kern, dil, batchSize: int,
                                      stream: HippoStream) =
  ## Run batched multi-slot PLE dilated depthwise conv1d + SiLU + residual add.
  let grid = newDim3(((hcDim + GpuBlockSize - 1) div GpuBlockSize).uint32, batchSize.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var stp = convState; var rp = resHc; var gp = gated; var ip = convIn; var wp = convW
  var slp = slotBuf; var pse = pleSlotElems
  var hd = hcDim.cint; var k = kern.cint; var d = dil.cint
  hippoLaunchKernel(pleDilatedConvSiluAddBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(stp, rp, gp, ip, wp, slp, pse, hd, k, d))

proc pleDilatedConvSiluAddBatchedMtpKernel(convState, resHc, gated, convIn, convW,
                                           snapOut: ptr cfloat,
                                           slotArr: ptr cint, pleSlotElems: int64,
                                           hcDim, kern, dil, verifyLen, snapMaxSteps: cint) {.hippoGlobal.} =
  ## Batched MTP PLE dilated depthwise conv1d + SiLU + residual add with per-slot snapshots.
  let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if ch >= hcDim:
    return
  let b = cint(blockIdx.y)
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[b]
  let st = cast[ptr UncheckedArray[cfloat]](
    addr cast[ptr UncheckedArray[cfloat]](convState)[int64(slot) * pleSlotElems])
  let snapBaseSlot = int64(slot) * int64(snapMaxSteps) * pleSlotElems
  let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
  let res = cast[ptr UncheckedArray[cfloat]](resHc)
  let gt = cast[ptr UncheckedArray[cfloat]](gated)
  let inp = cast[ptr UncheckedArray[cfloat]](convIn)
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let hist = (kern - 1'i32) * dil
  let wBase = ch * kern
  let tokBase = b * verifyLen

  var v = 0'i32
  while v < verifyLen:
    let t = tokBase + v
    let pos = t * hcDim + ch
    let xNew = inp[pos]
    var sum = 0.0'f32
    var k = 0'i32
    while k < kern - 1'i32:
      sum = hippoFmaf(st[(k * dil) * hcDim + ch], w[wBase + k], sum)
      k = k + 1'i32
    sum = hippoFmaf(xNew, w[wBase + kern - 1'i32], sum)
    let convOut = sum / (1.0'f32 + hippoExpf(-sum))
    res[pos] = res[pos] + gt[pos] + convOut

    var h = 0'i32
    while h < hist - 1'i32:
      st[h * hcDim + ch] = st[(h + 1'i32) * hcDim + ch]
      h = h + 1'i32
    if hist > 0'i32:
      st[(hist - 1'i32) * hcDim + ch] = xNew
    if snapOut != nil and v < verifyLen - 1'i32:
      let sb = snapBaseSlot + int64(v) * pleSlotElems
      h = 0'i32
      while h < hist:
        snap[sb + int64(h) * int64(hcDim) + int64(ch)] = st[h * hcDim + ch]
        h = h + 1'i32
    v = v + 1'i32

proc gpuPleDilatedConvSiluAddBatchedMtp*(convState, resHc, gated, convIn, convW,
                                         slotIdBuf: pointer, pleSlotElems: int64,
                                         hcDim, kern, dil, batchSlots, verifyLen,
                                         snapMaxSteps: int, stream: HippoStream,
                                         snapOut: pointer = nil) =
  ## Run batched MTP PLE dilated depthwise conv1d + SiLU + residual add with per-slot snapshots.
  let grid = newDim3(((hcDim + GpuBlockSize - 1) div GpuBlockSize).uint32, batchSlots.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var stp = convState; var rp = resHc; var gp = gated; var ip = convIn; var wp = convW
  var snp = snapOut; var slp = slotIdBuf; var pse = pleSlotElems
  var hd = hcDim.cint; var k = kern.cint; var d = dil.cint
  var vl = verifyLen.cint; var sms = snapMaxSteps.cint
  hippoLaunchKernel(pleDilatedConvSiluAddBatchedMtpKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(stp, rp, gp, ip, wp, snp, slp, pse, hd, k, d, vl, sms))

proc qsaPoolCompletedBatchedKernel(idxKCache: ptr cfloat, pooledOut: ptr uint16, kNormW: ptr cfloat,
                                   posArr, slotArr: ptr cint,
                                   idxDim, kpool, ropeDim, maxContextLen, maxPools: cint,
                                   eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Update any QSA indexer FP16 pools completed by batched tokens (race-free after raw idxK store).
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  if ((pos + 1'i32) mod kpool) != 0'i32:
    return
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let p = (pos + 1'i32) div kpool - 1'i32
  let rawBase = int64(slot) * int64(maxContextLen) * int64(idxDim)
  let raw = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](idxKCache)[rawBase])
  let nw = cast[ptr UncheckedArray[cfloat]](kNormW)
  let outp = cast[ptr UncheckedArray[uint16]](pooledOut)
  let outBase = (int64(slot) * int64(maxPools) + int64(p)) * int64(idxDim)
  qsaPoolOnePoolBody(outp, raw, nw, sdata, sMean, p, idxDim, kpool, ropeDim,
                     outBase, eps, freqBase, tid)

proc gpuQsaPoolCompletedBatched*(idxKCache, pooledOut, kNormW, posBuf, slotBuf: pointer,
                                 idxDim, kpool, ropeDim, maxContextLen, maxPools, totalToks: int,
                                 eps, freqBase: float32, stream: HippoStream) =
  ## Compute newly completed QSA indexer pools after raw batched idxK writes complete.
  if totalToks <= 0 or kpool <= 0 or maxPools <= 0:
    return
  let grid = newDim3(1'u32, totalToks.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var cp = idxKCache; var po = pooledOut; var nw = kNormW
  var pp = posBuf; var slp = slotBuf
  var id = idxDim.cint; var kpl = kpool.cint; var rd = ropeDim.cint
  var mcl = maxContextLen.cint; var mp = maxPools.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(qsaPoolCompletedBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(cp, po, nw, pp, slp, id, kpl, rd, mcl, mp, e, fb))

proc storeIdxKRawBatchedKernel(idxKCache, idxKSrc: ptr cfloat, posArr, slotArr: ptr cint,
                               idxDim, maxContextLen: cint) {.hippoGlobal.} =
  ## Batched raw QSA indexer key store across independent slots.
  let d = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if d >= idxDim:
    return
  let t = cint(blockIdx.y)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let dstOff = (int64(slot) * int64(maxContextLen) + int64(pos)) * int64(idxDim) + int64(d)
  cast[ptr UncheckedArray[cfloat]](idxKCache)[dstOff] =
    cast[ptr UncheckedArray[cfloat]](idxKSrc)[t * idxDim + d]

proc storeIdxKRawAndPoolBatchedKernel(idxKCache: ptr cfloat, pooledOut: ptr uint16,
                                      idxKSrc, kNormW: ptr cfloat,
                                      posArr, slotArr: ptr cint,
                                      idxDim, kpool, ropeDim, maxContextLen, maxPools: cint,
                                      eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Fused batched raw QSA indexer key store + O(1) incremental FP16 pool update per slot.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let rawBase = int64(slot) * int64(maxContextLen) * int64(idxDim)
  let raw = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](idxKCache)[rawBase])
  let src = cast[ptr UncheckedArray[cfloat]](idxKSrc)
  var d = cint(tid)
  while d < idxDim:
    raw[pos * idxDim + d] = src[t * idxDim + d]
    d = d + GpuBlockSize.cint
  if ((pos + 1'i32) mod kpool) != 0'i32:
    return
  let p = (pos + 1'i32) div kpool - 1'i32
  let nw = cast[ptr UncheckedArray[cfloat]](kNormW)
  let outp = cast[ptr UncheckedArray[uint16]](pooledOut)
  let outBase = (int64(slot) * int64(maxPools) + int64(p)) * int64(idxDim)
  qsaPoolOnePoolBody(outp, raw, nw, sdata, sMean, p, idxDim, kpool, ropeDim,
                     outBase, eps, freqBase, tid)

proc gpuStoreIdxKRawAndPoolBatched*(idxKCache, pooledOut, idxKSrc, kNormW, posBuf, slotBuf: pointer,
                                    idxDim, kpool, ropeDim, maxContextLen, maxPools, batchSize: int,
                                    eps, freqBase: float32, stream: HippoStream) =
  ## Fused batched raw indexer key store + O(1) incremental pool update per slot (HIP Graph safe).
  if batchSize <= 0:
    return
  let grid = newDim3(1'u32, batchSize.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var cp = idxKCache; var po = pooledOut; var sp = idxKSrc; var nw = kNormW
  var pp = posBuf; var slp = slotBuf
  var id = idxDim.cint; var kpl = kpool.cint; var rd = ropeDim.cint
  var mcl = maxContextLen.cint; var mp = maxPools.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(storeIdxKRawAndPoolBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(cp, po, sp, nw, pp, slp, id, kpl, rd, mcl, mp, e, fb))

proc gpuStoreIdxKRawBatched*(idxKCache, idxKSrc, posBuf, slotBuf: pointer,
                             idxDim, maxContextLen, batchSize: int,
                             stream: HippoStream) =
  ## Store raw QSA indexer keys for a batch of independent sequence slots.
  let grid = newDim3(((idxDim + GpuBlockSize - 1) div GpuBlockSize).uint32, batchSize.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var cp = idxKCache; var sp = idxKSrc; var pp = posBuf; var slp = slotBuf
  var id = idxDim.cint; var mcl = maxContextLen.cint
  hippoLaunchKernel(storeIdxKRawBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(cp, sp, pp, slp, id, mcl))

# ---------------------------------------------------------------------------
# Batched mixed dense/sparse QSA kernels (HIP Graph captureable > topK)
# ---------------------------------------------------------------------------

proc qsaPoolKeysBatchedKernel(pooledOut: ptr uint16, idxKCache, kNormW: ptr cfloat,
                              posArr, slotArr: ptr cint,
                              idxDim, kpool, ropeDim, maxContextLen, maxPools, topK: cint,
                              eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Build FP16 pooled/normed/RoPE indexer keys per sparse slot in a multi-slot batch.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]
  let p = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let totalCtx = pos + 1'i32
  if totalCtx <= topK:
    return
  let nPools = totalCtx div kpool
  if p >= nPools:
    return
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let tid = int(threadIdx.x)
  let rawBase = int64(slot) * int64(maxContextLen) * int64(idxDim)
  let raw = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](idxKCache)[rawBase])
  let nw = cast[ptr UncheckedArray[cfloat]](kNormW)
  let outp = cast[ptr UncheckedArray[uint16]](pooledOut)
  let firstPos = p * kpool
  let invKpool = 1.0'f32 / cfloat(kpool)

  var sumSq = 0.0'f32
  var d = cint(tid)
  while d < idxDim:
    var m = 0.0'f32
    var j = 0'i32
    while j < kpool:
      m = m + raw[(firstPos + j) * idxDim + d]
      j = j + 1'i32
    m = m * invKpool
    sMean[d] = m
    sumSq = hippoFmaf(m, m, sumSq)
    d = d + GpuBlockSize.cint
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(idxDim) + eps)

  d = cint(tid)
  while d < idxDim:
    sMean[d] = sMean[d] * invRms * nw[d]
    d = d + GpuBlockSize.cint
  hippoSyncthreads()

  let halfRope = ropeDim shr 1'i32
  let posF = cfloat(firstPos)
  let outBase = (int64(t) * int64(maxPools) + int64(p)) * int64(idxDim)
  d = cint(tid)
  while d < idxDim:
    var val = sMean[d]
    if d < halfRope:
      let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(d) / cfloat(ropeDim))
      let angle = posF * invFreq
      val = sMean[d] * hippoCos(angle) - sMean[d + halfRope] * hippoSin(angle)
    elif d < ropeDim:
      let pair = d - halfRope
      let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
      let angle = posF * invFreq
      val = sMean[pair] * hippoSin(angle) + sMean[d] * hippoCos(angle)
    outp[outBase + int64(d)] = hippoFloatToHalf(val)
    d = d + GpuBlockSize.cint

proc qsaScorePoolsBatchedKernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16, posArr, slotArr: ptr cint,
                                nIdxHead, idxDim, kpool, maxPools, topK, pooledBySlot: cint,
                                scale: cfloat) {.hippoGlobal.} =
  ## Score candidate FP16 pools per sparse slot in a multi-slot batch.
  let t = cint(blockIdx.y)
  let p = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let totalCtx = pos + 1'i32
  if totalCtx <= topK:
    return
  let nPools = totalCtx div kpool
  if p >= nPools:
    return
  let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
  let blockLastPos = (p + 1'i32) * kpool - 1'i32
  if blockLastPos > pos:
    scores[t * maxPools + p] = -1e30'f32
    return
  let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
  let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
  let poolSlot = if pooledBySlot != 0'i32: cast[ptr UncheckedArray[cint]](slotArr)[t] else: t
  let kBase = (int64(poolSlot) * int64(maxPools) + int64(p)) * int64(idxDim)
  var total = 0.0'f32
  var h = 0'i32
  while h < nIdxHead:
    let qBase = (t * nIdxHead + h) * idxDim
    var dot = 0.0'f32
    var d = 0'i32
    while d < idxDim:
      dot = hippoFmaf(qArr[qBase + d], hippoHalfToFloat(kArr[kBase + int64(d)]), dot)
      d = d + 1'i32
    if dot > 0.0'f32:
      total = total + dot * scale
    h = h + 1'i32
  scores[t * maxPools + p] = total

when HippoWarpSize >= 32:
  proc qsaScorePoolsBatchedWarpKernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16, posArr, slotArr: ptr cint,
                                      nIdxHead, idxDim, kpool, maxPools, topK, pooledBySlot: cint,
                                      scale: cfloat) {.hippoGlobal.} =
    ## Warp-coalesced FP16 batched QSA pool scorer per sparse slot (HIP Graph safe).
    let t = cint(blockIdx.y)
    let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let totalCtx = pos + 1'i32
    if totalCtx <= topK:
      return
    let tid = int(threadIdx.x)
    let warpId = cint(tid shr 5)
    let lane = cint(tid and 31)
    let nPools = totalCtx div kpool
    let p = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if p >= nPools:
      return
    let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
    let blockLastPos = (p + 1'i32) * kpool - 1'i32
    if blockLastPos > pos:
      if lane == 0'i32:
        scores[t * maxPools + p] = -1e30'f32
      return
    let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
    let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
    let poolSlot = if pooledBySlot != 0'i32: cast[ptr UncheckedArray[cint]](slotArr)[t] else: t
    let kBase = (int64(poolSlot) * int64(maxPools) + int64(p)) * int64(idxDim)
    qsaScoreOnePoolWarp(scores, qArr, kArr, t * maxPools + p, t * nIdxHead,
                        kBase, nIdxHead, idxDim, lane, scale)

  proc qsaScorePoolsBatchedMtpWarpKernel(scoresOut, idxQ: ptr cfloat, pooledK: ptr uint16, posArr, slotArr: ptr cint,
                                         nIdxHead, kpool, maxPools, topK, verifyLen: cint,
                                         scale: cfloat) {.hippoGlobal.} =
    ## Opt #144/#145: Fused batched MTP FP16 QSA pool scorer (idxDim=128, pooledBySlot=true) reading pooledK ONCE per slot across all verifyLen tokens.
    let b = cint(blockIdx.y)
    let tBase = b * verifyLen
    let lastPos = cast[ptr UncheckedArray[cint]](posArr)[tBase + verifyLen - 1'i32]
    let maxTotalCtx = lastPos + 1'i32
    if maxTotalCtx <= topK:
      return
    let tid = int(threadIdx.x)
    let warpId = cint(tid shr 5)
    let lane = cint(tid and 31)
    let maxSlotPools = maxTotalCtx div kpool
    let p = cint(blockIdx.x) * GpuWarpsPerBlock.cint + warpId
    if p >= maxSlotPools:
      return
    let scores = cast[ptr UncheckedArray[cfloat]](scoresOut)
    let qArr = cast[ptr UncheckedArray[cfloat]](idxQ)
    let kArr = cast[ptr UncheckedArray[uint16]](pooledK)
    let poolSlot = cast[ptr UncheckedArray[cint]](slotArr)[tBase]
    let kOff = (int64(poolSlot) * int64(maxPools) + int64(p)) * 128'i64 + int64(lane * 4'i32)
    var k0, k1, k2, k3: cfloat
    loadPooledK4Fp16(kArr, kOff, k0, k1, k2, k3)
    let blockLastPos = (p + 1'i32) * kpool - 1'i32
    var step = 0'i32
    while step < verifyLen:
      let t = tBase + step
      let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
      let totalCtx = pos + 1'i32
      if totalCtx > topK and p < (totalCtx div kpool):
        if blockLastPos > pos:
          if lane == 0'i32:
            scores[t * maxPools + p] = -1e30'f32
        else:
          var total = 0.0'f32
          let qTokOff = t * nIdxHead
          var h = 0'i32
          while h < nIdxHead:
            let qOff = (qTokOff + h) * 128'i32 + lane * 4'i32
            var q0, q1, q2, q3: cfloat
            when declared(hippoLoadF32x4):
              hippoLoadF32x4(addr qArr[qOff], q0, q1, q2, q3)
            else:
              q0 = qArr[qOff]; q1 = qArr[qOff + 1'i32]; q2 = qArr[qOff + 2'i32]; q3 = qArr[qOff + 3'i32]
            let dot = warpReduceSum(hippoFmaf(q0, k0, hippoFmaf(q1, k1, hippoFmaf(q2, k2, q3 * k3))))
            if lane == 0'i32 and dot > 0.0'f32:
              total = total + dot * scale
            h = h + 1'i32
          if lane == 0'i32:
            scores[t * maxPools + p] = total
      step = step + 1'i32

proc qsaTopKPoolsBatchedKernel(selPoolsOut: ptr int32, scoresIn: ptr cfloat, posArr: ptr cint,
                               kpool, maxPools, maxTopPools, topK: cint) {.hippoGlobal.} =
  ## Exact 4-pass 8-bit radix Top-K pool selection per sparse slot in a multi-slot batch.
  let t = cint(blockIdx.x)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let totalCtx = pos + 1'i32
  if totalCtx <= topK:
    return
  let nPools = totalCtx div kpool
  let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
  let tid = int(threadIdx.x)
  let scores = cast[ptr UncheckedArray[cfloat]](scoresIn)
  let sel = cast[ptr UncheckedArray[int32]](selPoolsOut)
  let sBase = t * maxPools
  let oBase = t * maxTopPools
  qsaTopKSelectBody(sel, scores, sBase, oBase, nPools, nTopPools, tid)

proc attentionQsaSparseBatchedKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                     selPools: ptr int32, posArr, slotArr: ptr cint,
                                     nHead, nHeadKv, headDim, maxContextLen,
                                     kpool, maxTopPools, topK: cint,
                                     scale: cfloat) {.hippoGlobal.} =
  ## Batched mixed dense/sparse QSA GQA attention fallback for SIMPLE CPU or headDim > 256.
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let totalCtx = maxKeyPos + 1'i32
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
  let sel = cast[ptr UncheckedArray[int32]](selPools)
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
  var stepIdx = 0'i32

  if totalCtx <= topK:
    var kp = 0'i32
    while kp <= maxKeyPos:
      attnStepFp16(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                   q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                   maxScore, sumExp, acc0, acc1, acc2, acc3)
      stepIdx = stepIdx + 1'i32
      kp = kp + 1'i32
  else:
    let nPools = totalCtx div kpool
    let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
    let tailStart = nPools * kpool
    let selBase = t * maxTopPools
    var spIdx = 0'i32
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        var j = 0'i32
        while j < kpool:
          let kp = poolId * kpool + j
          if kp <= maxKeyPos:
            attnStepFp16(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                         q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                         maxScore, sumExp, acc0, acc1, acc2, acc3)
            stepIdx = stepIdx + 1'i32
          j = j + 1'i32
      spIdx = spIdx + 1'i32

    var kp = tailStart
    while kp <= maxKeyPos:
      attnStepFp16(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                   q0, q1, q2, q3, kArr, vArr, sBuf, scale,
                   maxScore, sumExp, acc0, acc1, acc2, acc3)
      stepIdx = stepIdx + 1'i32
      kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

when HippoWarpSize >= 32:
  proc attentionQsaSparseBatched8WarpKernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint16,
                                            selPools: ptr int32, posArr, slotArr: ptr cint,
                                            nHead, nHeadKv, headDim, maxContextLen,
                                            kpool, maxTopPools, topK: cint,
                                            scale: cfloat) {.hippoGlobal.} =
    ## Batched zero-inner-barrier 8-warp mixed dense/sparse QSA attention across independent slots.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let totalCtx = maxKeyPos + 1'i32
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
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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

    if totalCtx <= topK:
      var kp = cint(warpId)
      while kp <= maxKeyPos:
        attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                         q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                         wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
        kp = kp + GpuWarpsPerBlock.cint
    else:
      let nPools = totalCtx div kpool
      let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
      let tailStart = nPools * kpool
      let selBase = t * maxTopPools
      var spIdx = cint(warpId)
      while spIdx < nTopPools:
        let poolId = sel[selBase + spIdx]
        if poolId >= 0'i32:
          let kpBase = poolId * kpool
          var j = 0'i32
          while j < kpool:
            let kp = kpBase + j
            if kp <= maxKeyPos:
              attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                               q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                               wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
            j = j + 1'i32
        spIdx = spIdx + GpuWarpsPerBlock.cint

      var kp = tailStart + cint(warpId)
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

  proc attentionQsaSparseBatchedSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                            kCache, vCache: ptr uint16,
                                            selPools: ptr int32, posArr, slotArr: ptr cint,
                                            nHead, nHeadKv, headDim, maxContextLen,
                                            kpool, maxTopPools, topK, nSplits: cint,
                                            scale: cfloat) {.hippoGlobal.} =
    ## Batched Split-K 8-warp Flash-Decoding mixed dense/sparse QSA phase 1 (HIP Graph safe).
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let s = cint(blockIdx.z)
    let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let totalCtx = maxKeyPos + 1'i32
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
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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
    if totalCtx <= topK:
      var kp = s * GpuWarpsPerBlock.cint + cint(warpId)
      while kp <= maxKeyPos:
        attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                         q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                         wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
        kp = kp + step
    else:
      let nPools = totalCtx div kpool
      let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
      let tailStart = nPools * kpool
      let selBase = t * maxTopPools
      var spIdx = s * GpuWarpsPerBlock.cint + cint(warpId)
      while spIdx < nTopPools:
        let poolId = sel[selBase + spIdx]
        if poolId >= 0'i32:
          let kpBase = poolId * kpool
          var j = 0'i32
          while j < kpool:
            let kp = kpBase + j
            if kp <= maxKeyPos:
              attnWarpStepFp16(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                               q0, q1, q2, q3, q4, q5, q6, q7, kArr, vArr, scale,
                               wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
            j = j + 1'i32
        spIdx = spIdx + step

      var kp = tailStart + s * GpuWarpsPerBlock.cint + cint(warpId)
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

  when declared(hippoLoadU64):
    proc attentionQsaSparseBatchedGqa8LdsSplitKernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                                     kCache, vCache: ptr uint16,
                                                     selPools: ptr int32, posArr, slotArr: ptr cint,
                                                     nHead, nHeadKv, headDim, maxContextLen, kpool, maxTopPools, topK, nSplits: cint,
                                                     scale: cfloat) {.hippoGlobal.} =
      ## Batched multi-slot mixed dense/sparse GQA-8 cooperative LDS-T8 split-K FlashDecoding (headDim=256, kpool=4).
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU64, uint64]
      var sValid {.hippoShared.}: array[8, int32]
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
      let sel = cast[ptr UncheckedArray[int32]](selPools)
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

      if maxKeyPos + 1'i32 <= topK:
        let nKeys = maxKeyPos + 1'i32
        let chunk = (nKeys + nSplits - 1'i32) div nSplits
        let kStart = s * chunk
        var kEnd = kStart + chunk
        if kEnd > nKeys: kEnd = nKeys
        gqa8LdsDenseLoop(kArr, vArr, sK, sV, lane, warpId, kvDim, kvHeadOff,
                         b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                         wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7, kStart, kEnd)
      else:
        let nPools = (maxKeyPos + 1'i32) div kpool
        let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
        let tailStart = nPools * kpool
        let selBase = t * maxTopPools
        gqa8QsaSparseLoop(kArr, vArr, sel, sK, sV, sValid, lane, warpId,
                          kvDim, kvHeadOff, b0, b1,
                          q0, q1, q2, q3, q4, q5, q6, q7, scale,
                          wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                          selBase, nTopPools, maxKeyPos, tailStart, s, nSplits)

      let pSlot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[pSlot] = wMax; pSum[pSlot] = wSum
      let accBase = pSlot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

    proc attentionQsaSparseBatchedGqa8LdsSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                                       kCache, vCache: ptr uint8,
                                                       selPools: ptr int32, posArr, slotArr: ptr cint,
                                                       nHead, nHeadKv, headDim, kpool, maxTopPools, topK, nSplits: cint,
                                                       kvSlotBytes, kvScaleOffBytes: int64,
                                                       scale: cfloat) {.hippoGlobal.} =
      ## Batched multi-slot mixed dense/sparse GQA-8 cooperative direct-Q8 LDS-T8 split-K FlashDecoding over Q8_0 KV cache.
      var sK {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sV {.hippoShared.}: array[8 * Gqa8LdsStrideU32, uint32]
      var sKS {.hippoShared.}: array[8 * 8, cfloat]
      var sVS {.hippoShared.}: array[8 * 8, cfloat]
      var sValid {.hippoShared.}: array[8, int32]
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
      let sel = cast[ptr UncheckedArray[int32]](selPools)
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

      if maxKeyPos + 1'i32 <= topK:
        let nKeys = maxKeyPos + 1'i32
        let chunk = (nKeys + nSplits - 1'i32) div nSplits
        let kStart = s * chunk
        var kEnd = kStart + chunk
        if kEnd > nKeys: kEnd = nKeys
        gqa8LdsDenseLoopQ8(kSlot, vSlot, kvScaleOffBytes, sK, sV, sKS, sVS, lane, warpId, kvDim, kvHeadOff,
                           b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, scale,
                           wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7, kStart, kEnd)
      else:
        let nPools = (maxKeyPos + 1'i32) div kpool
        let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
        let tailStart = nPools * kpool
        let selBase = t * maxTopPools
        gqa8QsaSparseLoopQ8(kSlot, vSlot, kvScaleOffBytes, sel, sK, sV, sKS, sVS, sValid, lane, warpId,
                            kvDim, kvHeadOff, b0, b1,
                            q0, q1, q2, q3, q4, q5, q6, q7, scale,
                            wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7,
                            selBase, nTopPools, maxKeyPos, tailStart, s, nSplits)

      let pSlot = (t * nHead + h) * nSplits + s
      if lane == 0:
        pMax[pSlot] = wMax; pSum[pSlot] = wSum
      let accBase = pSlot * headDim
      pAcc[accBase + b0] = a0; pAcc[accBase + b0 + 1'i32] = a1
      pAcc[accBase + b0 + 2'i32] = a2; pAcc[accBase + b0 + 3'i32] = a3
      pAcc[accBase + b1] = a4; pAcc[accBase + b1 + 1'i32] = a5
      pAcc[accBase + b1 + 2'i32] = a6; pAcc[accBase + b1 + 3'i32] = a7

  proc attentionQsaSparseBatched8WarpQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                              selPools: ptr int32, posArr, slotArr: ptr cint,
                                              nHead, nHeadKv, headDim, kpool, maxTopPools, topK: cint,
                                              kvSlotBytes, kvScaleOffBytes: int64,
                                              scale: cfloat) {.hippoGlobal.} =
    ## Batched zero-inner-barrier 8-warp mixed dense/sparse QSA attention over Q8_0 KV cache.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let totalCtx = maxKeyPos + 1'i32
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
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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

    if totalCtx <= topK:
      var kp = cint(warpId)
      while kp <= maxKeyPos:
        attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kSlot, vSlot, kvScaleOffBytes, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
        kp = kp + GpuWarpsPerBlock.cint
    else:
      let nPools = totalCtx div kpool
      let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
      let tailStart = nPools * kpool
      let selBase = t * maxTopPools
      var spIdx = cint(warpId)
      while spIdx < nTopPools:
        let poolId = sel[selBase + spIdx]
        if poolId >= 0'i32:
          let kpBase = poolId * kpool
          var j = 0'i32
          while j < kpool:
            let kp = kpBase + j
            if kp <= maxKeyPos:
              attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                             q0, q1, q2, q3, q4, q5, q6, q7, kSlot, vSlot, kvScaleOffBytes, scale,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
            j = j + 1'i32
        spIdx = spIdx + GpuWarpsPerBlock.cint

      var kp = tailStart + cint(warpId)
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

  proc attentionQsaSparseBatchedSplitQ8Kernel(partAcc, partMax, partSum, qData: ptr cfloat,
                                              kCache, vCache: ptr uint8,
                                              selPools: ptr int32, posArr, slotArr: ptr cint,
                                              nHead, nHeadKv, headDim, kpool, maxTopPools, topK, nSplits: cint,
                                              kvSlotBytes, kvScaleOffBytes: int64,
                                              scale: cfloat) {.hippoGlobal.} =
    ## Batched Split-K 8-warp mixed dense/sparse QSA attention phase 1 over Q8_0 KV cache.
    var sMax {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sSum {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sAcc {.hippoShared.}: array[GpuWarpsPerBlock * AttnFlashMaxHeadDim, cfloat]
    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    let s = cint(blockIdx.z)
    let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let totalCtx = maxKeyPos + 1'i32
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
    let sel = cast[ptr UncheckedArray[int32]](selPools)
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

    if totalCtx <= topK:
      var kp = s * GpuWarpsPerBlock.cint + cint(warpId)
      while kp <= maxKeyPos:
        attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                       q0, q1, q2, q3, q4, q5, q6, q7, kSlot, vSlot, kvScaleOffBytes, scale,
                       wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
        kp = kp + step
    else:
      let nPools = totalCtx div kpool
      let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
      let tailStart = nPools * kpool
      let selBase = t * maxTopPools
      var spIdx = s * GpuWarpsPerBlock.cint + cint(warpId)
      while spIdx < nTopPools:
        let poolId = sel[selBase + spIdx]
        if poolId >= 0'i32:
          let kpBase = poolId * kpool
          var j = 0'i32
          while j < kpool:
            let kp = kpBase + j
            if kp <= maxKeyPos:
              attnWarpStepQ8(kp, kvDim, kvHeadOff, b0, b1, has0, has1,
                             q0, q1, q2, q3, q4, q5, q6, q7, kSlot, vSlot, kvScaleOffBytes, scale,
                             wMax, wSum, a0, a1, a2, a3, a4, a5, a6, a7)
            j = j + 1'i32
        spIdx = spIdx + step

      var kp = tailStart + s * GpuWarpsPerBlock.cint + cint(warpId)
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

proc attentionQsaSparseBatchedQ8Kernel(dst, qData: ptr cfloat, kCache, vCache: ptr uint8,
                                       selPools: ptr int32, posArr, slotArr: ptr cint,
                                       nHead, nHeadKv, headDim,
                                       kpool, maxTopPools, topK: cint,
                                       kvSlotBytes, kvScaleOffBytes: int64,
                                       scale: cfloat) {.hippoGlobal.} =
  ## Batched mixed dense/sparse QSA GQA attention fallback over Q8_0 KV cache (SIMPLE / headDim > 256).
  when HippoWarpSize >= 32:
    var sBuf {.hippoShared.}: array[GpuWarpsPerBlock * 2, cfloat]
  else:
    var sBuf {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let maxKeyPos = cast[ptr UncheckedArray[cint]](posArr)[t]
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let totalCtx = maxKeyPos + 1'i32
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
  let sel = cast[ptr UncheckedArray[int32]](selPools)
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
  var stepIdx = 0'i32

  if totalCtx <= topK:
    var kp = 0'i32
    while kp <= maxKeyPos:
      attnStepQ8(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                 q0, q1, q2, q3, kSlot, vSlot, kvScaleOffBytes, sBuf, scale,
                 maxScore, sumExp, acc0, acc1, acc2, acc3)
      stepIdx = stepIdx + 1'i32
      kp = kp + 1'i32
  else:
    let nPools = totalCtx div kpool
    let nTopPools = if nPools < maxTopPools: nPools else: maxTopPools
    let tailStart = nPools * kpool
    let selBase = t * maxTopPools
    var spIdx = 0'i32
    while spIdx < nTopPools:
      let poolId = sel[selBase + spIdx]
      if poolId >= 0'i32:
        var j = 0'i32
        while j < kpool:
          let kp = poolId * kpool + j
          if kp <= maxKeyPos:
            attnStepQ8(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                       q0, q1, q2, q3, kSlot, vSlot, kvScaleOffBytes, sBuf, scale,
                       maxScore, sumExp, acc0, acc1, acc2, acc3)
            stepIdx = stepIdx + 1'i32
          j = j + 1'i32
      spIdx = spIdx + 1'i32

    var kp = tailStart
    while kp <= maxKeyPos:
      attnStepQ8(kp, stepIdx, kvDim, kvHead, headDim, tid, d0, d1, d2, d3,
                 q0, q1, q2, q3, kSlot, vSlot, kvScaleOffBytes, sBuf, scale,
                 maxScore, sumExp, acc0, acc1, acc2, acc3)
      stepIdx = stepIdx + 1'i32
      kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

proc gpuQsaPoolKeysBatched*(pooledOut, idxKCache, kNormW, posBuf, slotBuf: pointer,
                            idxDim, kpool, ropeDim, maxContextLen, maxPools, topK, batchSize: int,
                            eps, freqBase: float32, stream: HippoStream) =
  ## Graph-captureable batched QSA indexer key pooling skipping dense slots (pos+1 <= topK).
  if maxPools <= 0 or batchSize <= 0:
    return
  let grid = newDim3(maxPools.uint32, batchSize.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var po = pooledOut; var raw = idxKCache; var nw = kNormW
  var pb = posBuf; var sb = slotBuf
  var id = idxDim.cint; var kp = kpool.cint; var rd = ropeDim.cint
  var mcl = maxContextLen.cint; var mp = maxPools.cint; var tk = topK.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(qsaPoolKeysBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(po, raw, nw, pb, sb, id, kp, rd, mcl, mp, tk, e, fb))

proc gpuQsaSparseAttentionBatched*(dst, q, kCache, vCache, idxQ, pooledK, scoresBuf, selPoolsBuf,
                                   posBuf, slotBuf: pointer,
                                   nHead, nHeadKv, headDim, nIdxHead, idxDim,
                                   maxContextLen, kpool, maxPools, maxTopPools, topK, batchSize: int,
                                   stream: HippoStream,
                                   partAcc: pointer = nil, partMax: pointer = nil,
                                   partSum: pointer = nil, gate: pointer = nil,
                                   pooledBySlot: bool = false,
                                   kvSlotBytes = 0, kvScaleOffBytes = 0,
                                   batchVerifyLen = 1,
                                   launchPools = 0,
                                   outIsFp16 = false): bool {.discardable.} =
  ## Graph-captureable batched mixed dense/sparse QSA scoring, radix Top-K, and FP16 or Q8_0 KV attention.
  ## Returns true when output was written directly in FP16 format.
  result = false
  let blk = newDim3(GpuBlockSize.uint32)
  let effPools = if launchPools > 0 and launchPools < maxPools: launchPools else: maxPools
  var scOut = scoresBuf; var iq = idxQ; var pk = pooledK
  var pb = posBuf; var sb = slotBuf
  var nih = nIdxHead.cint; var id = idxDim.cint; var kp = kpool.cint
  var mp = maxPools.cint; var mtp = maxTopPools.cint; var tk = topK.cint
  var pbs = if pooledBySlot: 1'i32 else: 0'i32
  var idxScale = cfloat(1.0 / math.sqrt(float(idxDim)))
  when HippoWarpSize >= 32:
    if pooledBySlot and batchVerifyLen > 1 and (batchSize mod batchVerifyLen) == 0 and idxDim == 128:
      let nSlotsBatch = batchSize div batchVerifyLen
      var vl = batchVerifyLen.cint
      let warpGrid = newDim3(((effPools + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32, nSlotsBatch.uint32)
      hippoLaunchKernel(qsaScorePoolsBatchedMtpWarpKernel, gridDim = warpGrid, blockDim = blk,
                        stream = stream,
                        args = hippoArgs(scOut, iq, pk, pb, sb, nih, kp, mp, tk, vl, idxScale))
    elif (idxDim and 3) == 0:
      let warpGrid = newDim3(((effPools + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock).uint32, batchSize.uint32)
      hippoLaunchKernel(qsaScorePoolsBatchedWarpKernel, gridDim = warpGrid, blockDim = blk,
                        stream = stream,
                        args = hippoArgs(scOut, iq, pk, pb, sb, nih, id, kp, mp, tk, pbs, idxScale))
    else:
      let scoreGrid = newDim3(((effPools + GpuBlockSize - 1) div GpuBlockSize).uint32, batchSize.uint32)
      hippoLaunchKernel(qsaScorePoolsBatchedKernel, gridDim = scoreGrid, blockDim = blk,
                        stream = stream,
                        args = hippoArgs(scOut, iq, pk, pb, sb, nih, id, kp, mp, tk, pbs, idxScale))
  else:
    let scoreGrid = newDim3(((effPools + GpuBlockSize - 1) div GpuBlockSize).uint32, batchSize.uint32)
    hippoLaunchKernel(qsaScorePoolsBatchedKernel, gridDim = scoreGrid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(scOut, iq, pk, pb, sb, nih, id, kp, mp, tk, pbs, idxScale))

  let topGrid = newDim3(batchSize.uint32)
  var selPtr = selPoolsBuf
  hippoLaunchKernel(qsaTopKPoolsBatchedKernel, gridDim = topGrid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(selPtr, scOut, pb, kp, mp, mtp, tk))

  let attnGrid = newDim3(nHead.uint32, batchSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var mcl = maxContextLen.cint
  var attnScale = cfloat(1.0 / math.sqrt(float(headDim)))
  let isQ8 = kvScaleOffBytes > 0
  var slB = int64(kvSlotBytes); var scOff = int64(kvScaleOffBytes)
  when HippoWarpSize >= 32:
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and batchSize <= AttnSplitMaxSeq:
        var pa = partAcc; var pm = partMax; var ps = partSum; var gp = gate
        when declared(hippoLoadU64):
          if headDim == 256 and kpool == 4 and nHeadKv > 0 and nHead == nHeadKv * 8:
            var nsp = (if batchSize >= 9: 4'i32 elif batchSize >= 5: 8'i32 else: 16'i32)
            if isQ8:
              hippoLaunchKernel(attentionQsaSparseBatchedGqa8LdsSplitQ8Kernel,
                                gridDim = newDim3(nHeadKv.uint32, batchSize.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr, pb, sb,
                                                 nh, nhk, hd, kp, mtp, tk, nsp, slB, scOff, attnScale))
            else:
              hippoLaunchKernel(attentionQsaSparseBatchedGqa8LdsSplitKernel,
                                gridDim = newDim3(nHeadKv.uint32, batchSize.uint32, nsp.uint32),
                                blockDim = blk, stream = stream,
                                args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr, pb, sb,
                                                 nh, nhk, hd, mcl, kp, mtp, tk, nsp, attnScale))
            if outIsFp16:
              hippoLaunchKernel(attentionSplitCombineFp16Kernel,
                                gridDim = attnGrid, blockDim = blk, stream = stream,
                                args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
              return true
            hippoLaunchKernel(attentionSplitCombineKernel,
                              gridDim = attnGrid, blockDim = blk, stream = stream,
                              args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
            return false
        var nsp = (if batchSize == 1: 8'i32 else: 4'i32)
        if isQ8:
          hippoLaunchKernel(attentionQsaSparseBatchedSplitQ8Kernel,
                            gridDim = newDim3(nHead.uint32, batchSize.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr, pb, sb,
                                             nh, nhk, hd, kp, mtp, tk, nsp, slB, scOff, attnScale))
        else:
          hippoLaunchKernel(attentionQsaSparseBatchedSplitKernel,
                            gridDim = newDim3(nHead.uint32, batchSize.uint32, nsp.uint32),
                            blockDim = blk, stream = stream,
                            args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, selPtr, pb, sb,
                                             nh, nhk, hd, mcl, kp, mtp, tk, nsp, attnScale))
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = attnGrid, blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, gp, nh, hd, nsp))
        return
      if isQ8:
        hippoLaunchKernel(attentionQsaSparseBatched8WarpQ8Kernel, gridDim = attnGrid, blockDim = blk,
                          stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr, pb, sb,
                                           nh, nhk, hd, kp, mtp, tk, slB, scOff, attnScale))
      else:
        hippoLaunchKernel(attentionQsaSparseBatched8WarpKernel, gridDim = attnGrid, blockDim = blk,
                          stream = stream,
                          args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr, pb, sb,
                                           nh, nhk, hd, mcl, kp, mtp, tk, attnScale))
      if gate != nil:
        gpuAttnGate(dst, gate, nHead * headDim * batchSize, stream)
      return
  if isQ8:
    hippoLaunchKernel(attentionQsaSparseBatchedQ8Kernel, gridDim = attnGrid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr, pb, sb,
                                       nh, nhk, hd, kp, mtp, tk, slB, scOff, attnScale))
  else:
    hippoLaunchKernel(attentionQsaSparseBatchedKernel, gridDim = attnGrid, blockDim = blk,
                      stream = stream,
                      args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, selPtr, pb, sb,
                                       nh, nhk, hd, mcl, kp, mtp, tk, attnScale))
  if gate != nil:
    gpuAttnGate(dst, gate, nHead * headDim * batchSize, stream)

proc mtpAdvanceDraftKernel(tokenIdBuf, posBuf, argmaxBuf, draftOutBuf: ptr cint,
                           draftIdx: cint) {.hippoGlobal.} =
  ## Chain one MTP draft step on GPU: store argmax token into draftOutBuf[draftIdx], feed tokenIdBuf[0], bump posBuf[0].
  if threadIdx.x == 0'u32 and blockIdx.x == 0'u32:
    let tok = cast[ptr UncheckedArray[cint]](argmaxBuf)[0]
    cast[ptr UncheckedArray[cint]](draftOutBuf)[draftIdx] = tok
    cast[ptr UncheckedArray[cint]](tokenIdBuf)[0] = tok
    let posArr = cast[ptr UncheckedArray[cint]](posBuf)
    posArr[0] = posArr[0] + 1'i32

proc gpuMtpAdvanceDraft*(tokenIdBuf, posBuf, argmaxBuf, draftOutBuf: pointer,
                         draftIdx: int, stream: HippoStream) =
  ## Advance MTP draft token and position on GPU so multi-step drafting runs inside one HIP Graph.
  var tb = tokenIdBuf; var pb = posBuf; var ab = argmaxBuf; var db = draftOutBuf
  var di = draftIdx.cint
  hippoLaunchKernel(mtpAdvanceDraftKernel, gridDim = newDim3(1'u32), blockDim = newDim3(1'u32),
                    stream = stream, args = hippoArgs(tb, pb, ab, db, di))

proc mtpAdvanceDraftBatchKernel(tokenIdBuf, batchPosBuf, argmaxBuf, draftOutBuf: ptr cint,
                                batchSize, kDraft, draftIdx: cint) {.hippoGlobal.} =
  ## Chain one batched MTP greedy draft step on GPU: record argmax tokens, update tokenIdBuf, increment batchPosBuf.
  let j = cint(threadIdx.x)
  if blockIdx.x == 0'u32 and j < batchSize:
    let tok = cast[ptr UncheckedArray[cint]](argmaxBuf)[j]
    cast[ptr UncheckedArray[cint]](draftOutBuf)[j * kDraft + draftIdx] = tok
    cast[ptr UncheckedArray[cint]](tokenIdBuf)[j] = tok
    let posArr = cast[ptr UncheckedArray[cint]](batchPosBuf)
    posArr[j] = posArr[j] + 1'i32

proc gpuMtpAdvanceDraftBatch*(tokenIdBuf, batchPosBuf, argmaxBuf, draftOutBuf: pointer,
                              batchSize, kDraft, draftIdx: int, stream: HippoStream) =
  ## Advance batched MTP draft tokens and positions on GPU so all kDraft greedy drafts execute in one HIP Graph.
  if batchSize <= 0:
    return
  var tb = tokenIdBuf; var pb = batchPosBuf; var ab = argmaxBuf; var db = draftOutBuf
  var bs = batchSize.cint; var kd = kDraft.cint; var di = draftIdx.cint
  let blk = max(1, min(batchSize, 64))
  hippoLaunchKernel(mtpAdvanceDraftBatchKernel, gridDim = newDim3(1'u32), blockDim = newDim3(uint32(blk)),
                    stream = stream, args = hippoArgs(tb, pb, ab, db, bs, kd, di))

proc prepAttnQkvIdxBatchedKernel(qOut, gateOut, qSrc, qNormW: ptr cfloat,
                                 kCache, vCache: ptr uint16, kSrc, vSrc, kNormW: ptr cfloat,
                                 idxKCache: ptr cfloat, idxKPool: ptr uint16, idxKSrc, idxKNormW: ptr cfloat,
                                 idxQOut, idxQSrc, idxQNormW: ptr cfloat,
                                 posArr, slotArr: ptr cint,
                                 nHeads, nHeadKv, headDim, ropeDim, hasQGate: cint,
                                 hasIdxK, doIdxPool, idxDim, kpool, maxContextLen, maxPools: cint,
                                 nIdxQHeads: cint,
                                 eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Fused batched Q+Gate RMSNorm+RoPE + KV RMSNorm+RoPE+FP16 store + IdxK store/pool + optional IdxQ prep.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]

  let bx = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]

  if bx < nHeads:
    let h = bx
    let outBase = (t * nHeads + h) * headDim
    let src = cast[ptr UncheckedArray[cfloat]](qSrc)
    var qVal = 0.0'f32
    if d < headDim:
      if hasQGate != 0'i32:
        let inBase = (t * nHeads + h) * (2'i32 * headDim)
        qVal = src[inBase + d]
        cast[ptr UncheckedArray[cfloat]](gateOut)[outBase + d] = src[inBase + headDim + d]
      else:
        qVal = src[outBase + d]
    let rot = headRmsNormAndRopeBody(qVal, qNormW, tid, d, headDim, ropeDim,
                                     cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < headDim:
      cast[ptr UncheckedArray[cfloat]](qOut)[outBase + d] = rot
    return

  if bx < nHeads + nHeadKv:
    let h = bx - nHeads
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let kvDim = nHeadKv * headDim
    let srcBase = (t * nHeadKv + h) * headDim
    let kVal = if d < headDim: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
    let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                      cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < headDim:
      let dstOff = (int64(slot) * int64(maxContextLen) + int64(pos)) * int64(kvDim) + int64(h * headDim + d)
      cast[ptr UncheckedArray[uint16]](kCache)[dstOff] = hippoFloatToHalf(kRot)
      cast[ptr UncheckedArray[uint16]](vCache)[dstOff] =
        hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d])
    return

  let idxBlk = nHeads + nHeadKv
  if hasIdxK != 0'i32 and bx == idxBlk:
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let rawBase = int64(slot) * int64(maxContextLen) * int64(idxDim)
    let raw = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](idxKCache)[rawBase])
    let src = cast[ptr UncheckedArray[cfloat]](idxKSrc)
    var dd = d
    while dd < idxDim:
      raw[pos * idxDim + dd] = src[t * idxDim + dd]
      dd = dd + GpuBlockSize.cint
    if doIdxPool != 0'i32 and ((pos + 1'i32) mod kpool) == 0'i32:
      let p = (pos + 1'i32) div kpool - 1'i32
      let nw = cast[ptr UncheckedArray[cfloat]](idxKNormW)
      let outp = cast[ptr UncheckedArray[uint16]](idxKPool)
      let outBase = (int64(slot) * int64(maxPools) + int64(p)) * int64(idxDim)
      qsaPoolOnePoolBody(outp, raw, nw, sHead, sMean, p, idxDim, kpool, ropeDim,
                         outBase, eps, freqBase, tid)
    return

  let iqH = bx - idxBlk - hasIdxK
  if iqH >= 0'i32 and iqH < nIdxQHeads:
    let outBase = (t * nIdxQHeads + iqH) * idxDim
    let qVal = if d < idxDim: cast[ptr UncheckedArray[cfloat]](idxQSrc)[outBase + d] else: 0.0'f32
    let rot = headRmsNormAndRopeBody(qVal, idxQNormW, tid, d, idxDim, ropeDim,
                                     cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < idxDim:
      cast[ptr UncheckedArray[cfloat]](idxQOut)[outBase + d] = rot

proc prepAttnQkvIdxDevPosKernel(qOut, gateOut, qSrc, qNormW: ptr cfloat,
                                kCache, vCache: ptr uint16, kSrc, vSrc, kNormW: ptr cfloat,
                                idxKCache: ptr cfloat, idxKPool: ptr uint16, idxKSrc, idxKNormW: ptr cfloat,
                                idxQOut, idxQSrc, idxQNormW: ptr cfloat,
                                posPtr: ptr cint,
                                nHeads, nHeadKv, headDim, ropeDim, hasQGate: cint,
                                hasIdxK, doIdxPool, idxDim, kpool, nIdxQHeads: cint,
                                eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Graph-captureable single-slot fused Q+Gate + KV store + IdxK store/pool + optional IdxQ prep.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]

  let startPos = posPtr[]
  let bx = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let pos = startPos + t
  let tid = int(threadIdx.x)
  let d = cint(tid)

  if bx < nHeads:
    let h = bx
    let outBase = (t * nHeads + h) * headDim
    let src = cast[ptr UncheckedArray[cfloat]](qSrc)
    var qVal = 0.0'f32
    if d < headDim:
      if hasQGate != 0'i32:
        let inBase = (t * nHeads + h) * (2'i32 * headDim)
        qVal = src[inBase + d]
        cast[ptr UncheckedArray[cfloat]](gateOut)[outBase + d] = src[inBase + headDim + d]
      else:
        qVal = src[outBase + d]
    let rot = headRmsNormAndRopeBody(qVal, qNormW, tid, d, headDim, ropeDim,
                                     cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < headDim:
      cast[ptr UncheckedArray[cfloat]](qOut)[outBase + d] = rot
    return

  if bx < nHeads + nHeadKv:
    let h = bx - nHeads
    let kvDim = nHeadKv * headDim
    let srcBase = (t * nHeadKv + h) * headDim
    let kVal = if d < headDim: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
    let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                      cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < headDim:
      let dstOff = pos * kvDim + h * headDim + d
      cast[ptr UncheckedArray[uint16]](kCache)[dstOff] = hippoFloatToHalf(kRot)
      cast[ptr UncheckedArray[uint16]](vCache)[dstOff] =
        hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d])
    return

  let idxBlk = nHeads + nHeadKv
  if hasIdxK != 0'i32 and bx == idxBlk:
    let raw = cast[ptr UncheckedArray[cfloat]](idxKCache)
    let src = cast[ptr UncheckedArray[cfloat]](idxKSrc)
    var dd = d
    while dd < idxDim:
      raw[pos * idxDim + dd] = src[t * idxDim + dd]
      dd = dd + GpuBlockSize.cint
    if doIdxPool != 0'i32 and ((pos + 1'i32) mod kpool) == 0'i32:
      let p = (pos + 1'i32) div kpool - 1'i32
      let nw = cast[ptr UncheckedArray[cfloat]](idxKNormW)
      let outp = cast[ptr UncheckedArray[uint16]](idxKPool)
      qsaPoolOnePoolBody(outp, raw, nw, sHead, sMean, p, idxDim, kpool, ropeDim,
                         int64(p) * int64(idxDim), eps, freqBase, tid)
    return

  let iqH = bx - idxBlk - hasIdxK
  if iqH >= 0'i32 and iqH < nIdxQHeads:
    let outBase = (t * nIdxQHeads + iqH) * idxDim
    let qVal = if d < idxDim: cast[ptr UncheckedArray[cfloat]](idxQSrc)[outBase + d] else: 0.0'f32
    let rot = headRmsNormAndRopeBody(qVal, idxQNormW, tid, d, idxDim, ropeDim,
                                     cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < idxDim:
      cast[ptr UncheckedArray[cfloat]](idxQOut)[outBase + d] = rot

proc prepAttnQkvIdxBatchedQ8Kernel(qOut, gateOut, qSrc, qNormW: ptr cfloat,
                                   kCache, vCache: ptr uint8, kSrc, vSrc, kNormW: ptr cfloat,
                                   idxKCache: ptr cfloat, idxKPool: ptr uint16, idxKSrc, idxKNormW: ptr cfloat,
                                   idxQOut, idxQSrc, idxQNormW: ptr cfloat,
                                   posArr, slotArr: ptr cint,
                                   nHeads, nHeadKv, headDim, ropeDim, hasQGate: cint,
                                   hasIdxK, doIdxPool, idxDim, kpool, maxContextLen, maxPools: cint,
                                   nIdxQHeads: cint,
                                   kvSlotBytes, kvScaleOffBytes: int64,
                                   eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Fused batched Q+Gate RMSNorm+RoPE + split-layout Q8_0 KV store + IdxK store/pool + optional IdxQ prep.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]

  let bx = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let pos = cast[ptr UncheckedArray[cint]](posArr)[t]

  if bx < nHeads:
    let h = bx
    let outBase = (t * nHeads + h) * headDim
    let src = cast[ptr UncheckedArray[cfloat]](qSrc)
    var qVal = 0.0'f32
    if d < headDim:
      if hasQGate != 0'i32:
        let inBase = (t * nHeads + h) * (2'i32 * headDim)
        qVal = src[inBase + d]
        cast[ptr UncheckedArray[cfloat]](gateOut)[outBase + d] = src[inBase + headDim + d]
      else:
        qVal = src[outBase + d]
    let rot = headRmsNormAndRopeBody(qVal, qNormW, tid, d, headDim, ropeDim,
                                     cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < headDim:
      cast[ptr UncheckedArray[cfloat]](qOut)[outBase + d] = rot
    return

  if bx < nHeads + nHeadKv:
    let h = bx - nHeads
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let kvDim = nHeadKv * headDim
    let srcBase = (t * nHeadKv + h) * headDim
    let active = d < headDim
    let kVal = if active: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
    let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                      cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    let vVal = if active: cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d] else: 0.0'f32
    let slotOff = int64(slot) * kvSlotBytes
    let kSlot = cast[pointer](cast[uint](kCache) + uint(slotOff))
    let vSlot = cast[pointer](cast[uint](vCache) + uint(slotOff))
    let dstOff = int64(pos) * int64(kvDim) + int64(h * headDim + d)
    kvQuantStoreGroupQ8(kSlot, kvScaleOffBytes, dstOff, kRot, tid, active, sHead)
    kvQuantStoreGroupQ8(vSlot, kvScaleOffBytes, dstOff, vVal, tid, active, sHead)
    return

  let idxBlk = nHeads + nHeadKv
  if hasIdxK != 0'i32 and bx == idxBlk:
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let rawBase = int64(slot) * int64(maxContextLen) * int64(idxDim)
    let raw = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](idxKCache)[rawBase])
    let src = cast[ptr UncheckedArray[cfloat]](idxKSrc)
    var dd = d
    while dd < idxDim:
      raw[pos * idxDim + dd] = src[t * idxDim + dd]
      dd = dd + GpuBlockSize.cint
    if doIdxPool != 0'i32 and ((pos + 1'i32) mod kpool) == 0'i32:
      let p = (pos + 1'i32) div kpool - 1'i32
      let nw = cast[ptr UncheckedArray[cfloat]](idxKNormW)
      let outp = cast[ptr UncheckedArray[uint16]](idxKPool)
      let outBase = (int64(slot) * int64(maxPools) + int64(p)) * int64(idxDim)
      qsaPoolOnePoolBody(outp, raw, nw, sHead, sMean, p, idxDim, kpool, ropeDim,
                         outBase, eps, freqBase, tid)
    return

  let iqH = bx - idxBlk - hasIdxK
  if iqH >= 0'i32 and iqH < nIdxQHeads:
    let outBase = (t * nIdxQHeads + iqH) * idxDim
    let qVal = if d < idxDim: cast[ptr UncheckedArray[cfloat]](idxQSrc)[outBase + d] else: 0.0'f32
    let rot = headRmsNormAndRopeBody(qVal, idxQNormW, tid, d, idxDim, ropeDim,
                                     cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < idxDim:
      cast[ptr UncheckedArray[cfloat]](idxQOut)[outBase + d] = rot

proc prepAttnQkvIdxDevPosQ8Kernel(qOut, gateOut, qSrc, qNormW: ptr cfloat,
                                  kCache, vCache: ptr uint8, kSrc, vSrc, kNormW: ptr cfloat,
                                  idxKCache: ptr cfloat, idxKPool: ptr uint16, idxKSrc, idxKNormW: ptr cfloat,
                                  idxQOut, idxQSrc, idxQNormW: ptr cfloat,
                                  posPtr: ptr cint,
                                  nHeads, nHeadKv, headDim, ropeDim, hasQGate: cint,
                                  hasIdxK, doIdxPool, idxDim, kpool, nIdxQHeads: cint,
                                  kvScaleOffBytes: int64,
                                  eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Graph-captureable single-slot fused Q+Gate + split-layout Q8_0 KV store + IdxK store/pool + optional IdxQ prep.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
  else:
    var sSq {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sHead {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sMean {.hippoShared.}: array[256, cfloat]

  let startPos = posPtr[]
  let bx = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let pos = startPos + t
  let tid = int(threadIdx.x)
  let d = cint(tid)

  if bx < nHeads:
    let h = bx
    let outBase = (t * nHeads + h) * headDim
    let src = cast[ptr UncheckedArray[cfloat]](qSrc)
    var qVal = 0.0'f32
    if d < headDim:
      if hasQGate != 0'i32:
        let inBase = (t * nHeads + h) * (2'i32 * headDim)
        qVal = src[inBase + d]
        cast[ptr UncheckedArray[cfloat]](gateOut)[outBase + d] = src[inBase + headDim + d]
      else:
        qVal = src[outBase + d]
    let rot = headRmsNormAndRopeBody(qVal, qNormW, tid, d, headDim, ropeDim,
                                     cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < headDim:
      cast[ptr UncheckedArray[cfloat]](qOut)[outBase + d] = rot
    return

  if bx < nHeads + nHeadKv:
    let h = bx - nHeads
    let kvDim = nHeadKv * headDim
    let srcBase = (t * nHeadKv + h) * headDim
    let active = d < headDim
    let kVal = if active: cast[ptr UncheckedArray[cfloat]](kSrc)[srcBase + d] else: 0.0'f32
    let kRot = headRmsNormAndRopeBody(kVal, kNormW, tid, d, headDim, ropeDim,
                                      cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    let vVal = if active: cast[ptr UncheckedArray[cfloat]](vSrc)[srcBase + d] else: 0.0'f32
    let dstOff = int64(pos) * int64(kvDim) + int64(h * headDim + d)
    kvQuantStoreGroupQ8(kCache, kvScaleOffBytes, dstOff, kRot, tid, active, sHead)
    kvQuantStoreGroupQ8(vCache, kvScaleOffBytes, dstOff, vVal, tid, active, sHead)
    return

  let idxBlk = nHeads + nHeadKv
  if hasIdxK != 0'i32 and bx == idxBlk:
    let raw = cast[ptr UncheckedArray[cfloat]](idxKCache)
    let src = cast[ptr UncheckedArray[cfloat]](idxKSrc)
    var dd = d
    while dd < idxDim:
      raw[pos * idxDim + dd] = src[t * idxDim + dd]
      dd = dd + GpuBlockSize.cint
    if doIdxPool != 0'i32 and ((pos + 1'i32) mod kpool) == 0'i32:
      let p = (pos + 1'i32) div kpool - 1'i32
      let nw = cast[ptr UncheckedArray[cfloat]](idxKNormW)
      let outp = cast[ptr UncheckedArray[uint16]](idxKPool)
      qsaPoolOnePoolBody(outp, raw, nw, sHead, sMean, p, idxDim, kpool, ropeDim,
                         int64(p) * int64(idxDim), eps, freqBase, tid)
    return

  let iqH = bx - idxBlk - hasIdxK
  if iqH >= 0'i32 and iqH < nIdxQHeads:
    let outBase = (t * nIdxQHeads + iqH) * idxDim
    let qVal = if d < idxDim: cast[ptr UncheckedArray[cfloat]](idxQSrc)[outBase + d] else: 0.0'f32
    let rot = headRmsNormAndRopeBody(qVal, idxQNormW, tid, d, idxDim, ropeDim,
                                     cfloat(pos), eps, freqBase, neoxFlag, sSq, sHead)
    if d < idxDim:
      cast[ptr UncheckedArray[cfloat]](idxQOut)[outBase + d] = rot

proc gpuPrepAttnQkvIdxBatched*(qOut, gateOut, qSrc, qNormW,
                               kCache, vCache, kSrc, vSrc, kNormW,
                               idxKCache, idxKPool, idxKSrc, idxKNormW,
                               idxQOut, idxQSrc, idxQNormW,
                               posBuf, slotBuf: pointer,
                               nHeads, nHeadKv, headDim, ropeDim: int, hasQGate: bool,
                               hasIdxK, doIdxPool: bool,
                               idxDim, kpool, maxContextLen, maxPools, nIdxQHeads, batchSize: int,
                               eps, freqBase: float32, neox: bool, stream: HippoStream,
                               kvSlotBytes: int = 0, kvScaleOffBytes: int = 0) =
  ## Launch one fused batched attention prep kernel replacing up to 4 separate launches per FullAttn layer.
  let hik = if hasIdxK: 1 else: 0
  let totalBlks = nHeads + nHeadKv + hik + nIdxQHeads
  let grid = newDim3(totalBlks.uint32, batchSize.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qo = qOut; var go = gateOut; var qs = qSrc; var qn = qNormW
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var kn = kNormW
  var ikc = idxKCache; var ikp = idxKPool; var iks = idxKSrc; var ikn = idxKNormW
  var iqo = idxQOut; var iqs = idxQSrc; var iqn = idxQNormW
  var pb = posBuf; var sb = slotBuf
  var nh = nHeads.cint; var nhk = nHeadKv.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var hqg = (if hasQGate: 1'i32 else: 0'i32)
  var hikC = hik.cint; var dip = (if doIdxPool: 1'i32 else: 0'i32)
  var id = idxDim.cint; var kp = kpool.cint; var mc = maxContextLen.cint; var mp = maxPools.cint
  var niq = nIdxQHeads.cint
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  if kvScaleOffBytes > 0:
    var slB = kvSlotBytes.int64
    var scOff = kvScaleOffBytes.int64
    hippoLaunchKernel(prepAttnQkvIdxBatchedQ8Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(qo, go, qs, qn, kc, vc, ks, vs, kn, ikc, ikp, iks, ikn,
                                       iqo, iqs, iqn, pb, sb, nh, nhk, hd, rd, hqg, hikC, dip,
                                       id, kp, mc, mp, niq, slB, scOff, e, fb, nf))
  else:
    hippoLaunchKernel(prepAttnQkvIdxBatchedKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(qo, go, qs, qn, kc, vc, ks, vs, kn, ikc, ikp, iks, ikn,
                                       iqo, iqs, iqn, pb, sb, nh, nhk, hd, rd, hqg, hikC, dip,
                                       id, kp, mc, mp, niq, e, fb, nf))

proc gpuPrepAttnQkvIdxDevPos*(qOut, gateOut, qSrc, qNormW,
                              kCache, vCache, kSrc, vSrc, kNormW,
                              idxKCache, idxKPool, idxKSrc, idxKNormW,
                              idxQOut, idxQSrc, idxQNormW,
                              posBuf: pointer,
                              nHeads, nHeadKv, headDim, ropeDim: int, hasQGate: bool,
                              hasIdxK, doIdxPool: bool,
                              idxDim, kpool, nIdxQHeads, seqLen: int,
                              eps, freqBase: float32, neox: bool, stream: HippoStream,
                              kvScaleOffBytes: int = 0) =
  ## Launch one graph-captureable single-slot fused attention prep kernel replacing up to 4 launches/layer.
  let hik = if hasIdxK: 1 else: 0
  let totalBlks = nHeads + nHeadKv + hik + nIdxQHeads
  let grid = newDim3(totalBlks.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qo = qOut; var go = gateOut; var qs = qSrc; var qn = qNormW
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var kn = kNormW
  var ikc = idxKCache; var ikp = idxKPool; var iks = idxKSrc; var ikn = idxKNormW
  var iqo = idxQOut; var iqs = idxQSrc; var iqn = idxQNormW
  var pb = posBuf
  var nh = nHeads.cint; var nhk = nHeadKv.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var hqg = (if hasQGate: 1'i32 else: 0'i32)
  var hikC = hik.cint; var dip = (if doIdxPool: 1'i32 else: 0'i32)
  var id = idxDim.cint; var kp = kpool.cint; var niq = nIdxQHeads.cint
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  if kvScaleOffBytes > 0:
    var scOff = kvScaleOffBytes.int64
    hippoLaunchKernel(prepAttnQkvIdxDevPosQ8Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(qo, go, qs, qn, kc, vc, ks, vs, kn, ikc, ikp, iks, ikn,
                                       iqo, iqs, iqn, pb, nh, nhk, hd, rd, hqg, hikC, dip,
                                       id, kp, niq, scOff, e, fb, nf))
  else:
    hippoLaunchKernel(prepAttnQkvIdxDevPosKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(qo, go, qs, qn, kc, vc, ks, vs, kn, ikc, ikp, iks, ikn,
                                       iqo, iqs, iqn, pb, nh, nhk, hd, rd, hqg, hikC, dip,
                                       id, kp, niq, e, fb, nf))

# ---------------------------------------------------------------------------
# Opt #70: Fused 1MBlk Split-K WMMA HC Down + Inject prefill (reads xn 1x!).
# Covers all 3 Qwen4 quant types (Q4_K, Q6_K, Q8_0), both fused and separate
# wInject, with zero extra barriers for the 4 inject rows (sW[128..131]).
# ---------------------------------------------------------------------------

when HasWmma16:
  template defineHcDownInj1MBlk16Kernel(procName: untyped, loadDownCoal4, loadInj64: untyped) =
    proc procName(
        partOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj: cint) {.hippoGlobal.} =
      ## 1MBlk Split-K WMMA (256r + 4 inj rows x 16t/block) with Coal4 U64 weight loads & vectorized 128-bit LDS fragments.
      var sW {.hippoShared16.}: array[144 * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let tokBase = cint(blockIdx.x) * 16'i32
      let kSplitId = cint(blockIdx.y)
      let wD = cast[ptr UncheckedArray[uint8]](wDownData)
      let wI = cast[ptr UncheckedArray[uint8]](if separateInj != 0'i32: wInjData else: wDownData)
      let x = cast[ptr UncheckedArray[cfloat]](xnData)
      let dst = cast[ptr UncheckedArray[cfloat]](partOut)
      let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank
      let wLocalRow = tid shr 1'i32 # 0..127
      let wHalf = tid and 1'i32
      let xLocalTok = tid shr 4'i32 # 0..15
      let xCol = (tid and 15'i32) * 4'i32
      let sWHi = cast[ptr UncheckedArray[uint16]](addr sW[64 * WmmaStride64])

      let kTilesTotal = hcDim div 64'i32
      let baseT = kTilesTotal div kSplits
      let remT = kTilesTotal - baseT * kSplits
      let tStart = kSplitId * baseT + (if kSplitId < remT: kSplitId else: remT)
      let tCnt = baseT + (if kSplitId < remT: 1'i32 else: 0'i32)
      let kStart = tStart * 64'i32
      let kEnd = (tStart + tCnt) * 64'i32

      var acc0 = hippoWmmaZeroF32()
      var acc1 = hippoWmmaZeroF32()
      var accInj = hippoWmmaZeroF32()

      let mTile = int(warpId * 16'i32) * WmmaStride64
      let injTile = 128 * WmmaStride64

      var kTile = kStart
      while kTile < kEnd:
        let tok = tokBase + xLocalTok
        let sxb = int(xLocalTok) * WmmaStride64 + int(xCol)
        if tok < seqLen:
          var v0, v1, v2, v3: cfloat
          loadX4(x, tok * hcDim + kTile + xCol, v0, v1, v2, v3)
          wmmaStoreHalf4U64(sX, sxb, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[sxb])[] = 0'u64

        # Pass 0: rows 0..127 via coalesced 4T/row U64 + optional 4 inject rows in sW[128..143].
        loadDownCoal4(wD, sW, 0'i32, hcDim, hcLowRank, kTile, tid)
        loadDownCoal4(wD, sWHi, 64'i32, hcDim, hcLowRank, kTile, tid)
        if wantInject != 0'i32 and wLocalRow < 16'i32:
          if wLocalRow < hc:
            let gInjRow = if separateInj != 0'i32: wLocalRow else: hcLowRank + wLocalRow
            loadInj64(wI, sW, gInjRow, 128'i32 + wLocalRow, wHalf, hcDim, kTile)
          else:
            let dLo = int(128'i32 + wLocalRow) * WmmaStride64 + int(wHalf) * 16
            for j in 0 ..< 16:
              sW[dLo + j] = 0'u16
              sW[dLo + 32 + j] = 0'u16
        hippoSyncthreads()

        template stepK0(ko: static int) =
          var fragA {.noinit.}: HippoWmmaTileFrag
          var fragB {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragA, addr sW[mTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fragB, addr sX[ko], WmmaStride64, lane16)
          acc0 = wmmaMmaNative(fragB, fragA, acc0)
          if wantInject != 0'i32 and warpId == 0'i32:
            wmmaLoadTile16(fragA, addr sW[injTile + ko], WmmaStride64, lane16)
            accInj = wmmaMmaNative(fragB, fragA, accInj)
        stepK0(0); stepK0(16); stepK0(32); stepK0(48)
        hippoSyncthreads()

        # Pass 1: rows 128..255 reusing the exact same sX.
        loadDownCoal4(wD, sW, 128'i32, hcDim, hcLowRank, kTile, tid)
        loadDownCoal4(wD, sWHi, 192'i32, hcDim, hcLowRank, kTile, tid)
        hippoSyncthreads()

        template stepK1(ko: static int) =
          var fragA {.noinit.}: HippoWmmaTileFrag
          var fragB {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragA, addr sW[mTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fragB, addr sX[ko], WmmaStride64, lane16)
          acc1 = wmmaMmaNative(fragB, fragA, acc1)
        stepK1(0); stepK1(16); stepK1(32); stepK1(48)
        hippoSyncthreads()
        kTile = kTile + 64'i32

      wmmaFinalizeAcc(acc0)
      wmmaFinalizeAcc(acc1)
      if wantInject != 0'i32 and warpId == 0'i32:
        wmmaFinalizeAcc(accInj)
      let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
      let r0 = warpId * 16'i32 + lane16
      let r1 = 128'i32 + r0
      let tBase = tokBase + laneHi
      for i in 0 ..< 8:
        let outTok = tBase + cint(i * 2)
        if outTok < seqLen:
          let outBase = sliceBase + int64(outTok) * int64(outCols)
          if r0 < hcLowRank:
            dst[outBase + int64(r0)] = hippoWmmaGetF32(acc0, i)
          if r1 < hcLowRank:
            dst[outBase + int64(r1)] = hippoWmmaGetF32(acc1, i)
          if wantInject != 0'i32 and warpId == 0'i32 and lane16 < hc:
            dst[outBase + int64(hcLowRank + lane16)] = hippoWmmaGetF32(accInj, i)

  defineHcDownInj1MBlk16Kernel(hcDownInj1MBlk16Q4KKernel, wmmaLoadTile64Q4KCoal4_256, wmmaLoadTile64Q4K)
  defineHcDownInj1MBlk16Kernel(hcDownInj1MBlk16Q5KKernel, wmmaLoadTile64Q5KCoal4_256, wmmaLoadTile64Q5K)
  defineHcDownInj1MBlk16Kernel(hcDownInj1MBlk16Q6K_Q4KKernel, wmmaLoadTile64Q6KCoal4_256, wmmaLoadTile64Q4K)
  defineHcDownInj1MBlk16Kernel(hcDownInj1MBlk16Q6KKernel, wmmaLoadTile64Q6KCoal4_256, wmmaLoadTile64Q6K)
  defineHcDownInj1MBlk16Kernel(hcDownInj1MBlk16Q8_0Kernel, wmmaLoadTile64Q8_0Coal4_256, wmmaLoadTile64Q8_0)

  template defineHcDownInj4MBlk16Q4KPipeWKernel(kName: untyped, fp16Xn: static bool) =
    proc kName(
        partOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj: cint) {.hippoGlobal.} =
      ## Opt #119/#127/#147: Zero-spill 256T K-split2 PipeW Q4_K 5MBlk Split-K WMMA (64r x 16t/block, parallel mBlk==mBlocksLo inject).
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
      let mBlk = cint(blockIdx.x)
      let kSplitId = cint(blockIdx.y)
      let tokBase = cint(blockIdx.z) * 16'i32
      let mBlocksLo = (hcLowRank + 63'i32) shr 6'i32
      let isInjBlk = mBlk >= mBlocksLo
      let rowBase = mBlk * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = if isInjBlk: (if separateInj != 0'i32: lr else: hcLowRank + lr) else: rowBase + lr
      let okRow = if isInjBlk: lr < hc else: gRow < hcLowRank
      let xTok = tid shr 4'i32
      let xCol4 = (tid and 15'i32) * 4'i32
      let gTok = tokBase + xTok
      let wD = cast[ptr UncheckedArray[uint8]](if isInjBlk and separateInj != 0'i32: wInjData else: wDownData)
      when fp16Xn:
        let x16 = cast[ptr UncheckedArray[uint16]](xnData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xnData)
      let dst = cast[ptr UncheckedArray[cfloat]](partOut)
      let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank

      let nSb = hcDim shr 8'i32
      let baseSb = nSb div kSplits
      let remSb = nSb - baseSb * kSplits
      let sbStart = kSplitId * baseSb + (if kSplitId < remSb: kSplitId else: remSb)
      let sbCnt = baseSb + (if kSplitId < remSb: 1'i32 else: 0'i32)
      let kStart = sbStart * 256'i32
      let kEnd = (sbStart + sbCnt) * 256'i32

      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64 + int(warpK * 32'i32)
      let bTile = int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let xDst = int(xTok) * WmmaStride64 + int(xCol4)
      var bsCur = (int64(gRow) * int64(nSb) + int64(sbStart)) * 144'i64
      var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
      template pfHdr(bsBase: int64) =
        when declared(hippoLoadU64):
          hdr0 = hippoLoadU64Aligned(addr wD[bsBase])
          hdr1 = hippoLoadU64Aligned(addr wD[bsBase + 8'i64])
        else:
          hdr0 = uint64(hippoLoadU32(addr wD[bsBase])) or (uint64(hippoLoadU32(addr wD[bsBase + 4'i64])) shl 32'u64)
          hdr1 = uint64(hippoLoadU32(addr wD[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr wD[bsBase + 12'i64])) shl 32'u64)
      template pfQ(bsBase: int64, grpIdx: cint) =
        let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          q64 = hippoLoadU64Aligned(addr wD[qOff])
        else:
          q64 = uint64(hippoLoadU32(addr wD[qOff])) or (uint64(hippoLoadU32(addr wD[qOff + 4'i64])) shl 32'u64)
      if okRow and kStart < kEnd:
        pfHdr(bsCur)
        pfQ(bsCur, 0'i32)

      var kCol = kStart
      while kCol < kEnd:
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

        if gTok < seqLen:
          when fp16Xn:
            cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[gTok * hcDim + kCol + xCol4])[]
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, gTok * hcDim + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < kEnd and okRow:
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
      let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
      let lrOut = warpM * 16'i32 + lane16
      if warpK == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpK == 0'i32:
        let outCol = if isInjBlk: hcLowRank + lrOut else: rowBase + lrOut
        let validOut = if isInjBlk: lrOut < hc else: outCol < hcLowRank
        if validOut:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            let gt = tokBase + lt
            if gt < seqLen:
              dst[sliceBase + int64(gt) * int64(outCols) + int64(outCol)] =
                hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]

  defineHcDownInj4MBlk16Q4KPipeWKernel(hcDownInj4MBlk16Q4KPipeWKernel, false)
  defineHcDownInj4MBlk16Q4KPipeWKernel(hcDownInj4MBlk16Q4KPipeWF16Kernel, true)

  template defineHcDownInj4MBlk16Q6K_Q4KPipeWKernel(kName: untyped, fp16Xn: static bool) =
    proc kName(
        partOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj: cint) {.hippoGlobal.} =
      ## Opt #119/#127/#147/#173: Zero-spill 256T K-split2 PipeW Q6_K/Q4_K 5MBlk Split-K WMMA with native LDSM+HMMA+PRMT (64r x 16t/block).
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
      let mBlk = cint(blockIdx.x)
      let kSplitId = cint(blockIdx.y)
      let tokBase = cint(blockIdx.z) * 16'i32
      let mBlocksLo = (hcLowRank + 63'i32) shr 6'i32
      let rowBase = mBlk * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let xTok = tid shr 4'i32
      let xCol4 = (tid and 15'i32) * 4'i32
      let gTok = tokBase + xTok
      when fp16Xn:
        let x16 = cast[ptr UncheckedArray[uint16]](xnData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xnData)
      let dst = cast[ptr UncheckedArray[cfloat]](partOut)
      let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank

      let nSb = hcDim shr 8'i32
      let baseSb = nSb div kSplits
      let remSb = nSb - baseSb * kSplits
      let sbStart = kSplitId * baseSb + (if kSplitId < remSb: kSplitId else: remSb)
      let sbCnt = baseSb + (if kSplitId < remSb: 1'i32 else: 0'i32)
      let kStart = sbStart * 256'i32
      let kEnd = (sbStart + sbCnt) * 256'i32

      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64 + int(warpK * 32'i32)
      let bTile = int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let xDst = int(xTok) * WmmaStride64 + int(xCol4)
      let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
      let lrOut = warpM * 16'i32 + lane16

      if mBlk >= mBlocksLo:
        let wI = cast[ptr UncheckedArray[uint8]](if separateInj != 0'i32: wInjData else: wDownData)
        let injRow = if separateInj != 0'i32: lr else: hcLowRank + lr
        let okInj = lr < hc
        var bsI = (int64(injRow) * int64(nSb) + int64(sbStart)) * 144'i64
        var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
        template pfHdrI(bsBase: int64) =
          when declared(hippoLoadU64):
            hdr0 = hippoLoadU64Aligned(addr wI[bsBase])
            hdr1 = hippoLoadU64Aligned(addr wI[bsBase + 8'i64])
          else:
            hdr0 = uint64(hippoLoadU32(addr wI[bsBase])) or (uint64(hippoLoadU32(addr wI[bsBase + 4'i64])) shl 32'u64)
            hdr1 = uint64(hippoLoadU32(addr wI[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr wI[bsBase + 12'i64])) shl 32'u64)
        template pfQI(bsBase: int64, grpIdx: cint) =
          let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            q64 = hippoLoadU64Aligned(addr wI[qOff])
          else:
            q64 = uint64(hippoLoadU32(addr wI[qOff])) or (uint64(hippoLoadU32(addr wI[qOff + 4'i64])) shl 32'u64)
        if okInj and kStart < kEnd:
          pfHdrI(bsI); pfQI(bsI, 0'i32)
        var kCol = kStart
        while kCol < kEnd:
          let grp = (kCol shr 6'i32) and 3'i32
          if okInj:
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
            template u4i(qw: uint32, off: static int) =
              wmmaUnpackQ4LoHi4U64Dev(qw, ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[oLo + off]),
                                      cast[ptr uint64](addr sW[oLo + 32 + off]))
            u4i(uint32(q64 and 0xFFFFFFFF'u64), 0)
            u4i(uint32(q64 shr 32'u64), 4)
          else:
            cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
          if gTok < seqLen:
            when fp16Xn:
              cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[gTok * hcDim + kCol + xCol4])[]
            else:
              var v0, v1, v2, v3: cfloat
              loadX4(x, gTok * hcDim + kCol + xCol4, v0, v1, v2, v3)
              wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
          else:
            cast[ptr uint64](addr sX[xDst])[] = 0'u64
          hippoSyncthreads()
          let nxtCol = kCol + 64'i32
          if nxtCol < kEnd and okInj:
            if grp < 3'i32: pfQI(bsI, grp + 1'i32)
            else:
              bsI = bsI + 144'i64
              pfHdrI(bsI); pfQI(bsI, 0'i32)
          if warpM == 0'i32:
            template ski(ko: static int) =
              var fa {.noinit.}: HippoWmmaTileFrag
              var fb {.noinit.}: HippoWmmaTileFrag
              wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
              wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
              acc = wmmaMmaNative(fb, fa, acc)
              wmmaSchedBarrierDev()
            ski(0); ski(16)
          hippoSyncthreads()
          kCol = nxtCol
        if warpM == 0'i32:
          wmmaFinalizeAcc(acc)
        if warpM == 0'i32 and warpK == 1'i32 and lane16 < hc:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            sRed[int(lane16) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
        hippoSyncthreads()
        if warpM == 0'i32 and warpK == 0'i32 and lane16 < hc:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            let gt = tokBase + lt
            if gt < seqLen:
              dst[sliceBase + int64(gt) * int64(outCols) + int64(hcLowRank + lane16)] =
                hippoWmmaGetF32(acc, i) + sRed[int(lane16) * 16 + int(lt)]
        return

      let gRow = rowBase + lr
      let okRow = gRow < hcLowRank
      let wD = cast[ptr UncheckedArray[uint8]](wDownData)
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = (int64(gRow) * int64(nSb) + int64(sbStart)) * 210'i64
      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template pfH(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr wD[scOff])
            ql0_64 = hippoLoadU64(addr wD[qlOff])
            ql1_64 = hippoLoadU64(addr wD[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr wD[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr wD[scOff])) or (uint64(hippoLoadU32(addr wD[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr wD[qlOff])) or (uint64(hippoLoadU32(addr wD[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr wD[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr wD[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr wD[qhOff])) or (uint64(hippoLoadU32(addr wD[qhOff + 4'i64])) shl 32'u64)
      if okRow and kStart < kEnd:
        dVal = hippoHalfToFloat(uint16(wD[bsCur + 208'i64]) or (uint16(wD[bsCur + 209'i64]) shl 8'u16))
        pfH(bsCur, 0'i32)

      var kCol = kStart
      while kCol < kEnd:
        let grp = (kCol shr 6'i32) and 3'i32
        let spRel = grp and 1'i32
        let hIdx = grp shr 1'i32
        if okRow:
          let scSh = sh0 + uint32(spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = qlSh
          let qhSh1 = qhSh0 + 2'u32
          template u4(qlw0, qlw1, qhw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
          u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64

        if gTok < seqLen:
          when fp16Xn:
            cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[gTok * hcDim + kCol + xCol4])[]
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, gTok * hcDim + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < kEnd and spRel == 1'i32:
          if hIdx == 0'i32:
            pfH(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(wD[bsCur + 208'i64]) or (uint16(wD[bsCur + 209'i64]) shl 8'u16))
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
      if warpK == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpK == 0'i32:
        let r = rowBase + lrOut
        if r < hcLowRank:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            let gt = tokBase + lt
            if gt < seqLen:
              dst[sliceBase + int64(gt) * int64(outCols) + int64(r)] =
                hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]

  defineHcDownInj4MBlk16Q6K_Q4KPipeWKernel(hcDownInj4MBlk16Q6K_Q4KPipeWKernel, false)
  defineHcDownInj4MBlk16Q6K_Q4KPipeWKernel(hcDownInj4MBlk16Q6K_Q4KPipeWF16Kernel, true)

  template defineHcDownInj4MBlk32Q4KPipeWKernel(kName: untyped, fp16Xn: static bool) =
    proc kName(
      partOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
      hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj: cint
    ) {.hippoGlobal.} =
      ## Opt #123/#127/#147/#173: 256T PipeW LowReg Q4_K 5MBlk Split-K WMMA with native LDSM+HMMA+PRMT (64r x 32t/block).
      var sW {.hippoShared16.}: array[64 * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[32 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let mBlk = cint(blockIdx.x)
      let kSplitId = cint(blockIdx.y)
      let mBlocksLo = (hcLowRank + 63'i32) shr 6'i32
      let isInjBlk = mBlk >= mBlocksLo
      let rowBase = mBlk * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = if isInjBlk: (if separateInj != 0'i32: lr else: hcLowRank + lr) else: rowBase + lr
      let okRow = if isInjBlk: lr < hc else: gRow < hcLowRank
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      let wD = cast[ptr UncheckedArray[uint8]](if isInjBlk and separateInj != 0'i32: wInjData else: wDownData)
      when fp16Xn:
        let x16 = cast[ptr UncheckedArray[uint16]](xnData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xnData)
      let dst = cast[ptr UncheckedArray[cfloat]](partOut)
      let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank

      let nSb = hcDim shr 8'i32
      let baseSb = nSb div kSplits
      let remSb = nSb - baseSb * kSplits
      let sbStart = kSplitId * baseSb + (if kSplitId < remSb: kSplitId else: remSb)
      let sbCnt = baseSb + (if kSplitId < remSb: 1'i32 else: 0'i32)
      let kStart = sbStart * 256'i32
      let kEnd = (sbStart + sbCnt) * 256'i32

      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64
      let bTile = int(warpN * 16'i32) * WmmaStride64
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let xDst = int(xTok) * WmmaStride64 + int(xCol8)
      var bsCur = (int64(gRow) * int64(nSb) + int64(sbStart)) * 144'i64
      var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
      template pfHdr(bsBase: int64) =
        when declared(hippoLoadU64):
          hdr0 = hippoLoadU64Aligned(addr wD[bsBase])
          hdr1 = hippoLoadU64Aligned(addr wD[bsBase + 8'i64])
        else:
          hdr0 = uint64(hippoLoadU32(addr wD[bsBase])) or (uint64(hippoLoadU32(addr wD[bsBase + 4'i64])) shl 32'u64)
          hdr1 = uint64(hippoLoadU32(addr wD[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr wD[bsBase + 12'i64])) shl 32'u64)
      template pfQ(bsBase: int64, grpIdx: cint) =
        let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          q64 = hippoLoadU64Aligned(addr wD[qOff])
        else:
          q64 = uint64(hippoLoadU32(addr wD[qOff])) or (uint64(hippoLoadU32(addr wD[qOff + 4'i64])) shl 32'u64)
      if okRow and kStart < kEnd:
        pfHdr(bsCur); pfQ(bsCur, 0'i32)

      var kCol = kStart
      while kCol < kEnd:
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
        wmmaSchedBarrierDev()

        when fp16Xn:
          var xt {.noinit.}: WmmaX16Dev
          let okX = if xTok < seqLen: 1'i32 else: 0'i32
          wmmaLoad16BOutDev(addr xt, addr x16[xTok * hcDim + kCol + xCol8], okX)
          wmmaStore16BToLdsDev(addr sX[xDst], addr xt)
        else:
          if xTok < seqLen:
            var v0, v1, v2, v3: cfloat
            let xSrc = xTok * hcDim + kCol + xCol8
            loadX4(x, xSrc, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            loadX4(x, xSrc + 4'i32, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
          else:
            cast[ptr uint64](addr sX[xDst])[] = 0'u64
            cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < kEnd and okRow:
          if grp < 3'i32:
            pfQ(bsCur, grp + 1'i32)
          else:
            bsCur = bsCur + 144'i64
            pfHdr(bsCur); pfQ(bsCur, 0'i32)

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
      let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
      let lrOut = warpM * 16'i32 + lane16
      let outCol = if isInjBlk: hcLowRank + lrOut else: rowBase + lrOut
      let validOut = if isInjBlk: lrOut < hc else: outCol < hcLowRank
      if validOut:
        let tBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let gt = tBase + cint(i * 2)
          if gt < seqLen:
            dst[sliceBase + int64(gt) * int64(outCols) + int64(outCol)] = hippoWmmaGetF32(acc, i)

  defineHcDownInj4MBlk32Q4KPipeWKernel(hcDownInj4MBlk32Q4KPipeWKernel, false)
  defineHcDownInj4MBlk32Q4KPipeWKernel(hcDownInj4MBlk32Q4KPipeWF16Kernel, true)

  template defineHcDownInj4MBlk32Q6K_Q4KPipeWKernel(kName: untyped, fp16Xn: static bool) =
    proc kName(
      partOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
      hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj: cint
    ) {.hippoGlobal.} =
      ## Opt #123/#127/#147/#173: 256T PipeW LowReg Q6_K/Q4_K 5MBlk Split-K WMMA with native LDSM+HMMA+PRMT (64r x 32t/block).
      var sW {.hippoShared16.}: array[64 * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[32 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let mBlk = cint(blockIdx.x)
      let kSplitId = cint(blockIdx.y)
      let mBlocksLo = (hcLowRank + 63'i32) shr 6'i32
      let rowBase = mBlk * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      when fp16Xn:
        let x16 = cast[ptr UncheckedArray[uint16]](xnData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xnData)
      let dst = cast[ptr UncheckedArray[cfloat]](partOut)
      let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank

      let nSb = hcDim shr 8'i32
      let baseSb = nSb div kSplits
      let remSb = nSb - baseSb * kSplits
      let sbStart = kSplitId * baseSb + (if kSplitId < remSb: kSplitId else: remSb)
      let sbCnt = baseSb + (if kSplitId < remSb: 1'i32 else: 0'i32)
      let kStart = sbStart * 256'i32
      let kEnd = (sbStart + sbCnt) * 256'i32

      var acc = hippoWmmaZeroF32()
      let aTile = int(warpM * 16'i32) * WmmaStride64
      let bTile = int(warpN * 16'i32) * WmmaStride64
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let xDst = int(xTok) * WmmaStride64 + int(xCol8)
      let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)

      if mBlk >= mBlocksLo:
        let wI = cast[ptr UncheckedArray[uint8]](if separateInj != 0'i32: wInjData else: wDownData)
        let injRow = if separateInj != 0'i32: lr else: hcLowRank + lr
        let okInj = lr < hc
        var bsI = (int64(injRow) * int64(nSb) + int64(sbStart)) * 144'i64
        var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
        template pfHdrI(bsBase: int64) =
          when declared(hippoLoadU64):
            hdr0 = hippoLoadU64Aligned(addr wI[bsBase])
            hdr1 = hippoLoadU64Aligned(addr wI[bsBase + 8'i64])
          else:
            hdr0 = uint64(hippoLoadU32(addr wI[bsBase])) or (uint64(hippoLoadU32(addr wI[bsBase + 4'i64])) shl 32'u64)
            hdr1 = uint64(hippoLoadU32(addr wI[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr wI[bsBase + 12'i64])) shl 32'u64)
        template pfQI(bsBase: int64, grpIdx: cint) =
          let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            q64 = hippoLoadU64Aligned(addr wI[qOff])
          else:
            q64 = uint64(hippoLoadU32(addr wI[qOff])) or (uint64(hippoLoadU32(addr wI[qOff + 4'i64])) shl 32'u64)
        if okInj and kStart < kEnd:
          pfHdrI(bsI); pfQI(bsI, 0'i32)
        var kCol = kStart
        while kCol < kEnd:
          let grp = (kCol shr 6'i32) and 3'i32
          if okInj:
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
            template u4i(qw: uint32, off: static int) =
              wmmaUnpackQ4LoHi4U64Dev(qw, ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[oLo + off]),
                                      cast[ptr uint64](addr sW[oLo + 32 + off]))
            u4i(uint32(q64 and 0xFFFFFFFF'u64), 0)
            u4i(uint32(q64 shr 32'u64), 4)
          else:
            cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
          wmmaSchedBarrierDev()
          when fp16Xn:
            var xt {.noinit.}: WmmaX16Dev
            let okX = if xTok < seqLen: 1'i32 else: 0'i32
            wmmaLoad16BOutDev(addr xt, addr x16[xTok * hcDim + kCol + xCol8], okX)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xt)
          else:
            if xTok < seqLen:
              var v0, v1, v2, v3: cfloat
              let xSrc = xTok * hcDim + kCol + xCol8
              loadX4(x, xSrc, v0, v1, v2, v3)
              wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
              loadX4(x, xSrc + 4'i32, v0, v1, v2, v3)
              wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
            else:
              cast[ptr uint64](addr sX[xDst])[] = 0'u64
              cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
          hippoSyncthreads()
          let nxtCol = kCol + 64'i32
          if nxtCol < kEnd and okInj:
            if grp < 3'i32: pfQI(bsI, grp + 1'i32)
            else:
              bsI = bsI + 144'i64
              pfHdrI(bsI); pfQI(bsI, 0'i32)
          wmmaSchedBarrierDev()
          if warpM == 0'i32:
            template ski(ko: static int) =
              var fa {.noinit.}: HippoWmmaTileFrag
              var fb {.noinit.}: HippoWmmaTileFrag
              wmmaLoadTile16(fa, addr sW[aTile + ko], WmmaStride64, lane16)
              wmmaLoadTile16(fb, addr sX[bTile + ko], WmmaStride64, lane16)
              acc = wmmaMmaNative(fb, fa, acc)
              wmmaSchedBarrierDev()
            ski(0); ski(16); ski(32); ski(48)
          hippoSyncthreads()
          kCol = nxtCol
        if warpM == 0'i32:
          wmmaFinalizeAcc(acc)
        if warpM == 0'i32 and lane16 < hc:
          let tBase = warpN * 16'i32 + laneHi
          for i in 0 ..< 8:
            let gt = tBase + cint(i * 2)
            if gt < seqLen:
              dst[sliceBase + int64(gt) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(acc, i)
        return

      let gRow = rowBase + lr
      let okRow = gRow < hcLowRank
      let wD = cast[ptr UncheckedArray[uint8]](wDownData)
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = (int64(gRow) * int64(nSb) + int64(sbStart)) * 210'i64
      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template pfH(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr wD[scOff])
            ql0_64 = hippoLoadU64(addr wD[qlOff])
            ql1_64 = hippoLoadU64(addr wD[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr wD[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr wD[scOff])) or (uint64(hippoLoadU32(addr wD[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr wD[qlOff])) or (uint64(hippoLoadU32(addr wD[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr wD[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr wD[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr wD[qhOff])) or (uint64(hippoLoadU32(addr wD[qhOff + 4'i64])) shl 32'u64)
      if okRow and kStart < kEnd:
        dVal = hippoHalfToFloat(uint16(wD[bsCur + 208'i64]) or (uint16(wD[bsCur + 209'i64]) shl 8'u16))
        pfH(bsCur, 0'i32)

      var kCol = kStart
      while kCol < kEnd:
        let grp = (kCol shr 6'i32) and 3'i32
        let spRel = grp and 1'i32
        let hIdx = grp shr 1'i32
        if okRow:
          let scSh = sh0 + uint32(spRel * 32'i32)
          let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
          let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
          let qlSh = uint32(spRel * 4'i32)
          let qhSh0 = qlSh
          let qhSh1 = qhSh0 + 2'u32
          template u4(qlw0, qlw1, qhw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
          u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
          u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
        wmmaSchedBarrierDev()

        when fp16Xn:
          var xt {.noinit.}: WmmaX16Dev
          let okX = if xTok < seqLen: 1'i32 else: 0'i32
          wmmaLoad16BOutDev(addr xt, addr x16[xTok * hcDim + kCol + xCol8], okX)
          wmmaStore16BToLdsDev(addr sX[xDst], addr xt)
        else:
          if xTok < seqLen:
            var v0, v1, v2, v3: cfloat
            let xSrc = xTok * hcDim + kCol + xCol8
            loadX4(x, xSrc, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            loadX4(x, xSrc + 4'i32, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
          else:
            cast[ptr uint64](addr sX[xDst])[] = 0'u64
            cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < kEnd and spRel == 1'i32:
          if hIdx == 0'i32:
            pfH(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(wD[bsCur + 208'i64]) or (uint16(wD[bsCur + 209'i64]) shl 8'u16))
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
      if r < hcLowRank:
        let tBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let gt = tBase + cint(i * 2)
          if gt < seqLen:
            dst[sliceBase + int64(gt) * int64(outCols) + int64(r)] = hippoWmmaGetF32(acc, i)

  defineHcDownInj4MBlk32Q6K_Q4KPipeWKernel(hcDownInj4MBlk32Q6K_Q4KPipeWKernel, false)
  defineHcDownInj4MBlk32Q6K_Q4KPipeWKernel(hcDownInj4MBlk32Q6K_Q4KPipeWF16Kernel, true)

  template defineHcDownInj1MBlk32Kernel(procName: untyped, loadDown64, loadInj64: untyped,
                                        xnIsFp16: static bool = false) =
    proc procName(
        partOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj: cint) {.hippoGlobal.} =
      ## 1MBlk Split-K WMMA (256r + 4 inj rows x 32t/block) with native LDSM+HMMA (FP32 or FP16 xn).
      var sW {.hippoShared16.}: array[144 * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[32 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let tokBase = cint(blockIdx.x) * 32'i32
      let kSplitId = cint(blockIdx.y)
      let wD = cast[ptr UncheckedArray[uint8]](wDownData)
      let wI = cast[ptr UncheckedArray[uint8]](if separateInj != 0'i32: wInjData else: wDownData)
      when xnIsFp16:
        when declared(hippoLoadU64):
          let xU8 = cast[ptr UncheckedArray[uint8]](xnData)
        else:
          let xU16 = cast[ptr UncheckedArray[uint16]](xnData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xnData)
      let dst = cast[ptr UncheckedArray[cfloat]](partOut)
      let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank
      let wLocalRow = tid shr 1'i32
      let wHalf = tid and 1'i32
      let xLocalTok = tid shr 3'i32
      let xCol = (tid and 7'i32) * 8'i32
      let gTok = tokBase + xLocalTok

      let kTilesTotal = hcDim div 64'i32
      let baseT = kTilesTotal div kSplits
      let remT = kTilesTotal - baseT * kSplits
      let tStart = kSplitId * baseT + (if kSplitId < remT: kSplitId else: remT)
      let tCnt = baseT + (if kSplitId < remT: 1'i32 else: 0'i32)
      let kStart = tStart * 64'i32
      let kEnd = (tStart + tCnt) * 64'i32

      var a00 = hippoWmmaZeroF32(); var a01 = hippoWmmaZeroF32()
      var a10 = hippoWmmaZeroF32(); var a11 = hippoWmmaZeroF32()
      var ai0 = hippoWmmaZeroF32(); var ai1 = hippoWmmaZeroF32()

      let mTile = int(warpId * 16'i32) * WmmaStride64
      let injTile = 128 * WmmaStride64
      let b0Tile = 0
      let b1Tile = 16 * WmmaStride64

      var kTile = kStart
      while kTile < kEnd:
        let sxb = int(xLocalTok) * WmmaStride64 + int(xCol)
        if gTok < seqLen:
          let xSrc = gTok * hcDim + kTile + xCol
          when xnIsFp16:
            when declared(hippoLoadU64):
              let bo = int64(xSrc) * 2'i64
              cast[ptr uint64](addr sX[sxb])[] = hippoLoadU64Aligned(addr xU8[bo])
              cast[ptr uint64](addr sX[sxb + 4])[] = hippoLoadU64Aligned(addr xU8[bo + 8'i64])
            else:
              for i in 0 ..< 8: sX[sxb + i] = xU16[xSrc + cint(i)]
          else:
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            loadX4(x, xSrc, v0, v1, v2, v3)
            loadX4(x, xSrc + 4'i32, v4, v5, v6, v7)
            wmmaStoreHalf4U64(sX, sxb, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, sxb + 4, v4, v5, v6, v7)
        else:
          cast[ptr uint64](addr sX[sxb])[] = 0'u64
          cast[ptr uint64](addr sX[sxb + 4])[] = 0'u64

        if wLocalRow < hcLowRank:
          loadDown64(wD, sW, wLocalRow, wLocalRow, wHalf, hcDim, kTile)
        if wantInject != 0'i32 and wLocalRow < 16'i32:
          if wLocalRow < hc:
            let gInjRow = if separateInj != 0'i32: wLocalRow else: hcLowRank + wLocalRow
            loadInj64(wI, sW, gInjRow, 128'i32 + wLocalRow, wHalf, hcDim, kTile)
          else:
            let dLo = int(128'i32 + wLocalRow) * WmmaStride64 + int(wHalf) * 16
            for j in 0 ..< 16:
              sW[dLo + j] = 0'u16
              sW[dLo + 32 + j] = 0'u16
        hippoSyncthreads()

        template stepK0(ko: static int) =
          var fragA {.noinit.}: HippoWmmaTileFrag
          var fragB0 {.noinit.}: HippoWmmaTileFrag
          var fragB1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragA, addr sW[mTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fragB0, addr sX[b0Tile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fragB1, addr sX[b1Tile + ko], WmmaStride64, lane16)
          a00 = wmmaMmaNative(fragB0, fragA, a00)
          a01 = wmmaMmaNative(fragB1, fragA, a01)
          if wantInject != 0'i32 and warpId == 0'i32:
            wmmaLoadTile16(fragA, addr sW[injTile + ko], WmmaStride64, lane16)
            ai0 = wmmaMmaNative(fragB0, fragA, ai0)
            ai1 = wmmaMmaNative(fragB1, fragA, ai1)
        stepK0(0); stepK0(16); stepK0(32); stepK0(48)
        hippoSyncthreads()

        if 128'i32 + wLocalRow < hcLowRank:
          loadDown64(wD, sW, 128'i32 + wLocalRow, wLocalRow, wHalf, hcDim, kTile)
        hippoSyncthreads()

        template stepK1(ko: static int) =
          var fragA {.noinit.}: HippoWmmaTileFrag
          var fragB0 {.noinit.}: HippoWmmaTileFrag
          var fragB1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragA, addr sW[mTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fragB0, addr sX[b0Tile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fragB1, addr sX[b1Tile + ko], WmmaStride64, lane16)
          a10 = wmmaMmaNative(fragB0, fragA, a10)
          a11 = wmmaMmaNative(fragB1, fragA, a11)
        stepK1(0); stepK1(16); stepK1(32); stepK1(48)
        hippoSyncthreads()
        kTile = kTile + 64'i32

      wmmaFinalizeAcc(a00); wmmaFinalizeAcc(a01)
      wmmaFinalizeAcc(a10); wmmaFinalizeAcc(a11)
      if wantInject != 0'i32 and warpId == 0'i32:
        wmmaFinalizeAcc(ai0); wmmaFinalizeAcc(ai1)
      let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
      let r0 = warpId * 16'i32 + lane16
      let r1 = r0 + 128'i32
      template emitHalf(tStart: cint, c0, c1, cInj: untyped) =
        let tBase = tStart + laneHi
        for i in 0 ..< 8:
          let outTok = tBase + cint(i * 2)
          if outTok < seqLen:
            let outBase = sliceBase + int64(outTok) * int64(outCols)
            if r0 < hcLowRank:
              dst[outBase + int64(r0)] = hippoWmmaGetF32(c0, i)
            if r1 < hcLowRank:
              dst[outBase + int64(r1)] = hippoWmmaGetF32(c1, i)
            if wantInject != 0'i32 and warpId == 0'i32 and lane16 < hc:
              dst[outBase + int64(hcLowRank + lane16)] = hippoWmmaGetF32(cInj, i)
      emitHalf(tokBase, a00, a10, ai0)
      emitHalf(tokBase + 16'i32, a01, a11, ai1)

  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q4KKernel, wmmaLoadTile64Q4K, wmmaLoadTile64Q4K, false)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q5KKernel, wmmaLoadTile64Q5K, wmmaLoadTile64Q5K, false)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q6K_Q4KKernel, wmmaLoadTile64Q6K, wmmaLoadTile64Q4K, false)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q6KKernel, wmmaLoadTile64Q6K, wmmaLoadTile64Q6K, false)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q8_0Kernel, wmmaLoadTile64Q8_0, wmmaLoadTile64Q8_0, false)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q4KF16Kernel, wmmaLoadTile64Q4K, wmmaLoadTile64Q4K, true)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q5KF16Kernel, wmmaLoadTile64Q5K, wmmaLoadTile64Q5K, true)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q6K_Q4KF16Kernel, wmmaLoadTile64Q6K, wmmaLoadTile64Q4K, true)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q6KF16Kernel, wmmaLoadTile64Q6K, wmmaLoadTile64Q6K, true)
  defineHcDownInj1MBlk32Kernel(hcDownInj1MBlk32Q8_0F16Kernel, wmmaLoadTile64Q8_0, wmmaLoadTile64Q8_0, true)

  template defineHcDownInj1MBlk64DirectKernel(procName: untyped, loadDown64, loadInj64: untyped,
                                              xnIsFp16: static bool = false) =
    proc procName(
        loOut, injOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, wantInject, separateInj, loFp16Flag: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Opt #83/#173: 1MBlk BN=64 direct-epilogue WMMA with native LDSM+HMMA (kSplits==1, 256+4 rows x 64t/block).
      var sW {.hippoShared16.}: array[144 * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[64 * WmmaStride64, uint16]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let tokBase = cint(blockIdx.x) * 64'i32
      let wD = cast[ptr UncheckedArray[uint8]](wDownData)
      let wI = cast[ptr UncheckedArray[uint8]](if separateInj != 0'i32: wInjData else: wDownData)
      when xnIsFp16:
        when declared(hippoLoadU64):
          let xU8 = cast[ptr UncheckedArray[uint8]](xnData)
        else:
          let xU16 = cast[ptr UncheckedArray[uint16]](xnData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xnData)
      let loDst = cast[ptr UncheckedArray[cfloat]](loOut)
      let injDst = cast[ptr UncheckedArray[cfloat]](injOut)
      let wLocalRow = tid shr 1'i32
      let wHalf = tid and 1'i32
      let xLocalTok = tid shr 3'i32
      let xCol = (tid and 7'i32) * 8'i32

      var a00 = hippoWmmaZeroF32(); var a01 = hippoWmmaZeroF32()
      var a02 = hippoWmmaZeroF32(); var a03 = hippoWmmaZeroF32()
      var a10 = hippoWmmaZeroF32(); var a11 = hippoWmmaZeroF32()
      var a12 = hippoWmmaZeroF32(); var a13 = hippoWmmaZeroF32()
      var ai0 = hippoWmmaZeroF32(); var ai1 = hippoWmmaZeroF32()
      var ai2 = hippoWmmaZeroF32(); var ai3 = hippoWmmaZeroF32()

      let mRow = int(warpId * 16'i32 + lane16) * WmmaStride64
      let injRow = int(128'i32 + (if lane16 < hc: lane16 else: 0'i32)) * WmmaStride64
      let b0Row = int(lane16) * WmmaStride64
      let b1Row = int(16'i32 + lane16) * WmmaStride64
      let b2Row = int(32'i32 + lane16) * WmmaStride64
      let b3Row = int(48'i32 + lane16) * WmmaStride64

      var kTile = 0'i32
      while kTile < hcDim:
        template loadX32(tOff: static cint) =
          block:
            let lt = xLocalTok + tOff
            let gTok = tokBase + lt
            let sxb = int(lt) * WmmaStride64 + int(xCol)
            if gTok < seqLen:
              let xSrc = gTok * hcDim + kTile + xCol
              when xnIsFp16:
                when declared(hippoLoadU64):
                  let bo = int64(xSrc) * 2'i64
                  let qa = hippoLoadU64(addr xU8[bo])
                  let qb = hippoLoadU64(addr xU8[bo + 8'i64])
                  sX[sxb + 0] = uint16(qa and 0xFFFF'u64); sX[sxb + 1] = uint16((qa shr 16'u64) and 0xFFFF'u64)
                  sX[sxb + 2] = uint16((qa shr 32'u64) and 0xFFFF'u64); sX[sxb + 3] = uint16(qa shr 48'u64)
                  sX[sxb + 4] = uint16(qb and 0xFFFF'u64); sX[sxb + 5] = uint16((qb shr 16'u64) and 0xFFFF'u64)
                  sX[sxb + 6] = uint16((qb shr 32'u64) and 0xFFFF'u64); sX[sxb + 7] = uint16(qb shr 48'u64)
                else:
                  for i in 0 ..< 8: sX[sxb + i] = xU16[xSrc + cint(i)]
              else:
                var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
                loadX4(x, xSrc, v0, v1, v2, v3)
                loadX4(x, xSrc + 4'i32, v4, v5, v6, v7)
                sX[sxb + 0] = hippoFloatToHalf(v0); sX[sxb + 1] = hippoFloatToHalf(v1)
                sX[sxb + 2] = hippoFloatToHalf(v2); sX[sxb + 3] = hippoFloatToHalf(v3)
                sX[sxb + 4] = hippoFloatToHalf(v4); sX[sxb + 5] = hippoFloatToHalf(v5)
                sX[sxb + 6] = hippoFloatToHalf(v6); sX[sxb + 7] = hippoFloatToHalf(v7)
            else:
              for i in 0 ..< 8: sX[sxb + i] = 0'u16
        loadX32(0'i32)
        loadX32(32'i32)

        if wLocalRow < hcLowRank:
          loadDown64(wD, sW, wLocalRow, wLocalRow, wHalf, hcDim, kTile)
        if wantInject != 0'i32 and wLocalRow < 16'i32:
          if wLocalRow < hc:
            let gInjRow = if separateInj != 0'i32: wLocalRow else: hcLowRank + wLocalRow
            loadInj64(wI, sW, gInjRow, 128'i32 + wLocalRow, wHalf, hcDim, kTile)
          else:
            let dLo = int(128'i32 + wLocalRow) * WmmaStride64 + int(wHalf) * 16
            for j in 0 ..< 16:
              sW[dLo + j] = 0'u16
              sW[dLo + 32 + j] = 0'u16
        hippoSyncthreads()

        let mTile = int(warpId * 16'i32) * WmmaStride64
        let injTile = 128 * WmmaStride64
        template stepK0(ko: static int) =
          var fA {.noinit.}: HippoWmmaTileFrag
          var fB0 {.noinit.}: HippoWmmaTileFrag; var fB1 {.noinit.}: HippoWmmaTileFrag
          var fB2 {.noinit.}: HippoWmmaTileFrag; var fB3 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fA, addr sW[mTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB0, addr sX[ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB1, addr sX[16 * WmmaStride64 + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB2, addr sX[32 * WmmaStride64 + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB3, addr sX[48 * WmmaStride64 + ko], WmmaStride64, lane16)
          a00 = wmmaMmaNative(fB0, fA, a00)
          a01 = wmmaMmaNative(fB1, fA, a01)
          a02 = wmmaMmaNative(fB2, fA, a02)
          a03 = wmmaMmaNative(fB3, fA, a03)
          if wantInject != 0'i32 and warpId == 0'i32:
            wmmaLoadTile16(fA, addr sW[injTile + ko], WmmaStride64, lane16)
            ai0 = wmmaMmaNative(fB0, fA, ai0)
            ai1 = wmmaMmaNative(fB1, fA, ai1)
            ai2 = wmmaMmaNative(fB2, fA, ai2)
            ai3 = wmmaMmaNative(fB3, fA, ai3)
        stepK0(0); stepK0(16); stepK0(32); stepK0(48)
        hippoSyncthreads()

        if 128'i32 + wLocalRow < hcLowRank:
          loadDown64(wD, sW, 128'i32 + wLocalRow, wLocalRow, wHalf, hcDim, kTile)
        hippoSyncthreads()

        template stepK1(ko: static int) =
          var fA {.noinit.}: HippoWmmaTileFrag
          var fB0 {.noinit.}: HippoWmmaTileFrag; var fB1 {.noinit.}: HippoWmmaTileFrag
          var fB2 {.noinit.}: HippoWmmaTileFrag; var fB3 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fA, addr sW[mTile + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB0, addr sX[ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB1, addr sX[16 * WmmaStride64 + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB2, addr sX[32 * WmmaStride64 + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB3, addr sX[48 * WmmaStride64 + ko], WmmaStride64, lane16)
          a10 = wmmaMmaNative(fB0, fA, a10)
          a11 = wmmaMmaNative(fB1, fA, a11)
          a12 = wmmaMmaNative(fB2, fA, a12)
          a13 = wmmaMmaNative(fB3, fA, a13)
        stepK1(0); stepK1(16); stepK1(32); stepK1(48)
        hippoSyncthreads()
        kTile = kTile + 64'i32

      wmmaFinalizeAcc(a00); wmmaFinalizeAcc(a01); wmmaFinalizeAcc(a02); wmmaFinalizeAcc(a03)
      wmmaFinalizeAcc(a10); wmmaFinalizeAcc(a11); wmmaFinalizeAcc(a12); wmmaFinalizeAcc(a13)
      if wantInject != 0'i32 and warpId == 0'i32:
        wmmaFinalizeAcc(ai0); wmmaFinalizeAcc(ai1); wmmaFinalizeAcc(ai2); wmmaFinalizeAcc(ai3)
      let r0 = warpId * 16'i32 + lane16
      let r1 = r0 + 128'i32
      let loDst16 = cast[ptr UncheckedArray[uint16]](loOut)
      template emitSlice(tOff: cint, c0, c1, cInj: untyped) =
        let tBase = tokBase + tOff + laneHi
        for i in 0 ..< 8:
          let outTok = tBase + cint(i * 2)
          if outTok < seqLen:
            let loBase = outTok * hcLowRank
            if r0 < hcLowRank:
              let v = hippoWmmaGetF32(c0, i) * invHc
              let sv = v / (1.0'f32 + hippoExpf(-v))
              if loFp16Flag != 0'i32: loDst16[loBase + r0] = hippoFloatToHalf(sv)
              else: loDst[loBase + r0] = sv
            if r1 < hcLowRank:
              let v = hippoWmmaGetF32(c1, i) * invHc
              let sv = v / (1.0'f32 + hippoExpf(-v))
              if loFp16Flag != 0'i32: loDst16[loBase + r1] = hippoFloatToHalf(sv)
              else: loDst[loBase + r1] = sv
            if wantInject != 0'i32 and warpId == 0'i32 and lane16 < hc:
              injDst[outTok * hc + lane16] = hippoWmmaGetF32(cInj, i) * invHc
      emitSlice(0'i32, a00, a10, ai0)
      emitSlice(16'i32, a01, a11, ai1)
      emitSlice(32'i32, a02, a12, ai2)
      emitSlice(48'i32, a03, a13, ai3)

  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ4KKernel, wmmaLoadTile64Q4K, wmmaLoadTile64Q4K, false)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ5KKernel, wmmaLoadTile64Q5K, wmmaLoadTile64Q5K, false)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ6K_Q4KKernel, wmmaLoadTile64Q6K, wmmaLoadTile64Q4K, false)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ6KKernel, wmmaLoadTile64Q6K, wmmaLoadTile64Q6K, false)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ8_0Kernel, wmmaLoadTile64Q8_0, wmmaLoadTile64Q8_0, false)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ4KF16Kernel, wmmaLoadTile64Q4K, wmmaLoadTile64Q4K, true)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ5KF16Kernel, wmmaLoadTile64Q5K, wmmaLoadTile64Q5K, true)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ6K_Q4KF16Kernel, wmmaLoadTile64Q6K, wmmaLoadTile64Q4K, true)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ6KF16Kernel, wmmaLoadTile64Q6K, wmmaLoadTile64Q6K, true)
  defineHcDownInj1MBlk64DirectKernel(hcDownInj1MBlk64DirQ8_0F16Kernel, wmmaLoadTile64Q8_0, wmmaLoadTile64Q8_0, true)

  template defineHcDownInj4MBlk128Kernel(procName: untyped, loadDown64_256, loadInj64_256: untyped) =
    proc procName(
        loOut, injOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, wantInject, separateInj, loFp16Flag: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Opt #89/#170: Zero-spill 256T 64x128 Coal4_256 FP16-xn HC Down+SiLU+Inject with CUDA LDSM/native MMA.
      ## Grid: (mBlocksLo + (1 if wantInject else 0), (seqLen + 127) div 128).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[128 * WmmaStride64, uint16]
      let mBlk = cint(blockIdx.x)
      let tokBase = cint(blockIdx.y) * 128'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 2'i32
      let warpN = warpId and 3'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let mBlocksLo = (hcLowRank + 63'i32) shr 6'i32
      let isInjBlk = mBlk >= mBlocksLo
      let rowBase = if isInjBlk: (if separateInj != 0'i32: 0'i32 else: hcLowRank) else: mBlk * 64'i32
      let nRowLim = if isInjBlk: (if separateInj != 0'i32: hc else: hcLowRank + hc) else: hcLowRank
      let xRow0 = tid shr 2'i32
      let xQ = (tid and 3'i32) * 16'i32
      let wD = cast[ptr UncheckedArray[uint8]](wDownData)
      let wI = cast[ptr UncheckedArray[uint8]](if separateInj != 0'i32: wInjData else: wDownData)
      let x16 = cast[ptr UncheckedArray[uint16]](xnData)
      let loDst = cast[ptr UncheckedArray[cfloat]](loOut)
      let injDst = cast[ptr UncheckedArray[cfloat]](injOut)

      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
      let b0TileBase = int(warpN * 32'i32) * WmmaStride64
      let b1TileBase = int(warpN * 32'i32 + 16'i32) * WmmaStride64
      let a0TileBase = int(warpM * 32'i32) * WmmaStride64
      let a1TileBase = int(warpM * 32'i32 + 16'i32) * WmmaStride64
      let gTok0 = tokBase + xRow0
      let gTok1 = gTok0 + 64'i32
      let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
      let okT1 = if gTok1 < seqLen: 1'i32 else: 0'i32
      let dBaseX0 = int(xRow0) * WmmaStride64 + int(xQ)
      let dBaseX1 = int(xRow0 + 64'i32) * WmmaStride64 + int(xQ)
      var xv0 {.noinit.}: WmmaX32Dev
      var xv1 {.noinit.}: WmmaX32Dev
      wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * hcDim + xQ], okT0)
      wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * hcDim + xQ], okT1)

      var kBase = 0'i32
      while kBase < hcDim:
        if isInjBlk:
          loadInj64_256(wI, sW, rowBase, hcDim, nRowLim, kBase, tid)
        else:
          loadDown64_256(wD, sW, rowBase, hcDim, nRowLim, kBase, tid)
        wmmaStore32BToLdsDev(addr sX[dBaseX0], addr xv0)
        wmmaStore32BToLdsDev(addr sX[dBaseX1], addr xv1)
        hippoSyncthreads()

        let nxtK = kBase + 64'i32
        if nxtK < hcDim:
          wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * hcDim + nxtK + xQ], okT0)
          wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * hcDim + nxtK + xQ], okT1)

        template stepK(ko: static int) =
          var fA0 {.noinit.}: HippoWmmaTileFrag; var fA1 {.noinit.}: HippoWmmaTileFrag
          var fB0 {.noinit.}: HippoWmmaTileFrag; var fB1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fA0, addr sW[a0TileBase + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fA1, addr sW[a1TileBase + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB0, addr sX[b0TileBase + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB1, addr sX[b1TileBase + ko], WmmaStride64, lane16)
          c00 = wmmaMmaNative(fB0, fA0, c00)
          c01 = wmmaMmaNative(fB1, fA0, c01)
          c10 = wmmaMmaNative(fB0, fA1, c10)
          c11 = wmmaMmaNative(fB1, fA1, c11)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        kBase = nxtK

      wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
      wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)

      let r0 = warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase0 = tokBase + warpN * 32'i32 + laneHi
      let tBase1 = tBase0 + 16'i32
      if isInjBlk:
        if wantInject != 0'i32 and warpM == 0'i32 and lane16 < hc:
          for i in 0 ..< 8:
            let ot0 = tBase0 + cint(i * 2)
            if ot0 < seqLen:
              injDst[ot0 * hc + lane16] = hippoWmmaGetF32(c00, i) * invHc
            let ot1 = tBase1 + cint(i * 2)
            if ot1 < seqLen:
              injDst[ot1 * hc + lane16] = hippoWmmaGetF32(c01, i) * invHc
      else:
        let gr0 = rowBase + r0
        let gr1 = rowBase + r1
        let loDst16 = cast[ptr UncheckedArray[uint16]](loOut)
        for i in 0 ..< 8:
          let ot0 = tBase0 + cint(i * 2)
          if ot0 < seqLen:
            let ob = ot0 * hcLowRank
            if gr0 < hcLowRank:
              let v = hippoWmmaGetF32(c00, i) * invHc
              let sv = v / (1.0'f32 + hippoExpf(-v))
              if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
              else: loDst[ob + gr0] = sv
            if gr1 < hcLowRank:
              let v = hippoWmmaGetF32(c10, i) * invHc
              let sv = v / (1.0'f32 + hippoExpf(-v))
              if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
              else: loDst[ob + gr1] = sv
          let ot1 = tBase1 + cint(i * 2)
          if ot1 < seqLen:
            let ob = ot1 * hcLowRank
            if gr0 < hcLowRank:
              let v = hippoWmmaGetF32(c01, i) * invHc
              let sv = v / (1.0'f32 + hippoExpf(-v))
              if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
              else: loDst[ob + gr0] = sv
            if gr1 < hcLowRank:
              let v = hippoWmmaGetF32(c11, i) * invHc
              let sv = v / (1.0'f32 + hippoExpf(-v))
              if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
              else: loDst[ob + gr1] = sv

  {.push stackTrace: off, checks: off.}
  template defineHcDownInj4MBlk128Q4KF16Kernel(procName: untyped, isSplitK: static bool) =
    proc procName(
        loOut, injOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj, loFp16Flag: cint, invHc: cfloat)
        {.exportc, codegenDecl: (when HippoRuntime == "CUDA": "__global__ __launch_bounds__(256, 3) $# $#$#" else: "__global__ $# $#$#").} =
      ## Opt #98/#170/#204/#205: 3-block/SM 0-spill 256T 64x128 Q4_K HC Down+SiLU+Inject (direct & Split-K) with CUDA Swz64 LDSM + 0-SHFL epilogue.
      const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
      var sW {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
      var sX {.hippoShared16.}: array[128 * Stride64, uint16]
      let mBlk = cint(blockIdx.x)
      let tokBase = cint(blockIdx.y) * 128'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 2'i32
      let warpN = warpId and 3'i32
      when HippoRuntime != "CUDA":
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32
      let mBlocksLo = (hcLowRank + 63'i32) shr 6'i32
      let isInjBlk = mBlk >= mBlocksLo
      let rowBase = if isInjBlk: (if separateInj != 0'i32: 0'i32 else: hcLowRank) else: mBlk * 64'i32
      let nRowLim = if isInjBlk: (if separateInj != 0'i32: hc else: hcLowRank + hc) else: hcLowRank
      let wLr = tid shr 2'i32
      let wSub = tid and 3'i32
      let gRow = rowBase + wLr
      let okRow = gRow < nRowLim
      let xQ = wSub * 16'i32
      let gTok0 = tokBase + wLr
      let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
      let okT1 = if gTok0 + 64'i32 < seqLen: 1'i32 else: 0'i32
      let swzW = when HippoRuntime == "CUDA": (wLr and 7'i32) shl 3'i32 else: 0'i32
      let dOffLo = wLr * Stride64.cint + ((wSub * 8'i32) xor swzW)
      let dOffHi = when HippoRuntime == "CUDA": dOffLo xor 32'i32 else: dOffLo + 32'i32
      let dBaseX0 = wLr * Stride64.cint + (xQ xor swzW)
      let dBaseX0B = when HippoRuntime == "CUDA": dBaseX0 xor 8'i32 else: dBaseX0 + 8'i32

      let wMat = cast[ptr UncheckedArray[uint8]](if isInjBlk and separateInj != 0'i32: wInjData else: wDownData)
      let x16 = cast[ptr UncheckedArray[uint16]](xnData)
      let loDst = cast[ptr UncheckedArray[cfloat]](loOut)
      let injDst = cast[ptr UncheckedArray[cfloat]](injOut)

      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
      let bRowOff0 = int(warpN * 32'i32)
      let aRowOff0 = int(warpM * 32'i32)
      when HippoRuntime != "CUDA":
        let b0TileBase = bRowOff0 * Stride64
        let a0TileBase = aRowOff0 * Stride64

      let nSb = hcDim shr 8'i32
      when isSplitK:
        let kSplitId = cint(blockIdx.z)
        let sbStart = (kSplitId * nSb) div kSplits
        let sbEnd = ((kSplitId + 1'i32) * nSb) div kSplits
        let kStart = sbStart shl 8'i32
        let kEnd = sbEnd shl 8'i32
      else:
        let sbStart = 0'i32
        let kStart = 0'i32
        let kEnd = hcDim
      var bsCur = (int64(gRow) * int64(nSb) + int64(sbStart)) * 144'i64

      var ha = 0'u64; var hb = 0'u64; var pQ = 0'u64
      if kStart < kEnd and okRow:
        when declared(hippoLoadU64):
          ha = hippoLoadU64Aligned(addr wMat[bsCur])
          hb = hippoLoadU64Aligned(addr wMat[bsCur + 8'i64])
          pQ = hippoLoadU64Aligned(addr wMat[bsCur + 16'i64 + int64(wSub * 8'i32)])
        else:
          ha = uint64(hippoLoadU32Aligned(addr wMat[bsCur])) or (uint64(hippoLoadU32Aligned(addr wMat[bsCur + 4'i64])) shl 32'u64)
          hb = uint64(hippoLoadU32Aligned(addr wMat[bsCur + 8'i64])) or (uint64(hippoLoadU32Aligned(addr wMat[bsCur + 12'i64])) shl 32'u64)
          let qb0 = bsCur + 16'i64 + int64(wSub * 8'i32)
          pQ = uint64(hippoLoadU32Aligned(addr wMat[qb0])) or (uint64(hippoLoadU32Aligned(addr wMat[qb0 + 4'i64])) shl 32'u64)

      var kCol = kStart
      while kCol < kEnd:
        let sp = (kCol shr 6'i32) and 3'i32
        if okRow:
          let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
          let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
          let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
          let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
          let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
          let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
          let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
          template u4(q4w: uint32, qOff: static int) =
            wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2,
                                    cast[ptr uint64](addr sW[dOffLo + cint(qOff)]),
                                    cast[ptr uint64](addr sW[dOffHi + cint(qOff)]))
          u4(uint32(pQ and 0xFFFFFFFF'u64), 0)
          u4(uint32(pQ shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[dOffLo])[] = 0'u64; cast[ptr uint64](addr sW[dOffLo + 4'i32])[] = 0'u64
          cast[ptr uint64](addr sW[dOffHi])[] = 0'u64; cast[ptr uint64](addr sW[dOffHi + 4'i32])[] = 0'u64

        when HippoRuntime == "CUDA":
          var xv {.noinit.}: WmmaX16Dev
          let xOff0 = gTok0 * hcDim + kCol + xQ
          wmmaLoad16BOutDev(addr xv, addr x16[xOff0], okT0)
          wmmaStore16BToLdsDev(addr sX[dBaseX0], addr xv)
          wmmaLoad16BOutDev(addr xv, addr x16[xOff0 + 8'i32], okT0)
          wmmaStore16BToLdsDev(addr sX[dBaseX0B], addr xv)
          let xOff1 = (gTok0 + 64'i32) * hcDim + kCol + xQ
          wmmaLoad16BOutDev(addr xv, addr x16[xOff1], okT1)
          wmmaStore16BToLdsDev(addr sX[dBaseX0 + 64'i32 * Stride64.cint], addr xv)
          wmmaLoad16BOutDev(addr xv, addr x16[xOff1 + 8'i32], okT1)
          wmmaStore16BToLdsDev(addr sX[dBaseX0B + 64'i32 * Stride64.cint], addr xv)
        else:
          wmmaCopy32BToLdsDev(addr sX[dBaseX0], addr x16[gTok0 * hcDim + kCol + xQ], okT0)
          wmmaCopy32BToLdsDev(addr sX[dBaseX0 + 64'i32 * Stride64.cint], addr x16[(gTok0 + 64'i32) * hcDim + kCol + xQ], okT1)
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < kEnd and okRow:
          if sp < 3'i32:
            let qb = bsCur + 16'i64 + int64((sp + 1'i32) * 32'i32 + wSub * 8'i32)
            when declared(hippoLoadU64):
              pQ = hippoLoadU64Aligned(addr wMat[qb])
            else:
              pQ = uint64(hippoLoadU32Aligned(addr wMat[qb])) or (uint64(hippoLoadU32Aligned(addr wMat[qb + 4'i64])) shl 32'u64)
          else:
            bsCur = bsCur + 144'i64
            when declared(hippoLoadU64):
              ha = hippoLoadU64Aligned(addr wMat[bsCur])
              hb = hippoLoadU64Aligned(addr wMat[bsCur + 8'i64])
              pQ = hippoLoadU64Aligned(addr wMat[bsCur + 16'i64 + int64(wSub * 8'i32)])
            else:
              ha = uint64(hippoLoadU32Aligned(addr wMat[bsCur])) or (uint64(hippoLoadU32Aligned(addr wMat[bsCur + 4'i64])) shl 32'u64)
              hb = uint64(hippoLoadU32Aligned(addr wMat[bsCur + 8'i64])) or (uint64(hippoLoadU32Aligned(addr wMat[bsCur + 12'i64])) shl 32'u64)
              let qb = bsCur + 16'i64 + int64(wSub * 8'i32)
              pQ = uint64(hippoLoadU32Aligned(addr wMat[qb])) or (uint64(hippoLoadU32Aligned(addr wMat[qb + 4'i64])) shl 32'u64)

        template stepK(ko: static int) =
          var fA {.noinit.}: HippoWmmaTileFrag
          var fB0 {.noinit.}: HippoWmmaTileFrag; var fB1 {.noinit.}: HippoWmmaTileFrag
          when HippoRuntime == "CUDA":
            wmmaLoadTile16Swz64(fB0, addr sX[0], bRowOff0, ko)
            wmmaLoadTile16Swz64(fB1, addr sX[0], bRowOff0 + 16, ko)
            wmmaLoadTile16Swz64(fA, addr sW[0], aRowOff0, ko)
            c00 = wmmaMmaNative(fB0, fA, c00)
            c01 = wmmaMmaNative(fB1, fA, c01)
            wmmaLoadTile16Swz64(fA, addr sW[0], aRowOff0 + 16, ko)
            c10 = wmmaMmaNative(fB0, fA, c10)
            c11 = wmmaMmaNative(fB1, fA, c11)
          else:
            wmmaLoadTile16(fB0, addr sX[b0TileBase + ko], Stride64, lane16)
            wmmaLoadTile16(fB1, addr sX[b0TileBase + 16 * Stride64 + ko], Stride64, lane16)
            wmmaLoadTile16(fA, addr sW[a0TileBase + ko], Stride64, lane16)
            c00 = wmmaMmaNative(fB0, fA, c00)
            c01 = wmmaMmaNative(fB1, fA, c01)
            wmmaLoadTile16(fA, addr sW[a0TileBase + 16 * Stride64 + ko], Stride64, lane16)
            c10 = wmmaMmaNative(fB0, fA, c10)
            c11 = wmmaMmaNative(fB1, fA, c11)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        kCol = nxtCol

      when isSplitK:
        let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank
        let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
        when HippoRuntime == "CUDA":
          let gE = lane shr 2'i32
          let t2 = (lane and 3'i32) shl 1'i32
          let t0 = tokBase + warpN * 32'i32 + gE
          let t1 = t0 + 8'i32
          let t2o = t0 + 16'i32
          let t3o = t1 + 16'i32
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32 and t2 < hc:
              template stPartInj2(ot: cint, v0, v1: cfloat) =
                if ot < seqLen:
                  let ob = sliceBase + int64(ot) * int64(outCols) + int64(hcLowRank + t2)
                  loDst[ob] = v0
                  if t2 + 1'i32 < hc:
                    loDst[ob + 1'i64] = v1
              stPartInj2(t0, hippoWmmaGetF32(c00, 0), hippoWmmaGetF32(c00, 1))
              stPartInj2(t1, hippoWmmaGetF32(c00, 2), hippoWmmaGetF32(c00, 3))
              stPartInj2(t2o, hippoWmmaGetF32(c01, 0), hippoWmmaGetF32(c01, 1))
              stPartInj2(t3o, hippoWmmaGetF32(c01, 2), hippoWmmaGetF32(c01, 3))
          else:
            let gr0 = rowBase + warpM * 32'i32 + t2
            let gr1 = gr0 + 16'i32
            template stPartLo2(ot, gr: cint, v0, v1: cfloat) =
              if ot < seqLen and gr < hcLowRank:
                let ob = sliceBase + int64(ot) * int64(outCols) + int64(gr)
                loDst[ob] = v0
                if gr + 1'i32 < hcLowRank:
                  loDst[ob + 1'i64] = v1
            stPartLo2(t0, gr0, hippoWmmaGetF32(c00, 0), hippoWmmaGetF32(c00, 1))
            stPartLo2(t0, gr0 + 8'i32, hippoWmmaGetF32(c00, 4), hippoWmmaGetF32(c00, 5))
            stPartLo2(t0, gr1, hippoWmmaGetF32(c10, 0), hippoWmmaGetF32(c10, 1))
            stPartLo2(t0, gr1 + 8'i32, hippoWmmaGetF32(c10, 4), hippoWmmaGetF32(c10, 5))
            stPartLo2(t1, gr0, hippoWmmaGetF32(c00, 2), hippoWmmaGetF32(c00, 3))
            stPartLo2(t1, gr0 + 8'i32, hippoWmmaGetF32(c00, 6), hippoWmmaGetF32(c00, 7))
            stPartLo2(t1, gr1, hippoWmmaGetF32(c10, 2), hippoWmmaGetF32(c10, 3))
            stPartLo2(t1, gr1 + 8'i32, hippoWmmaGetF32(c10, 6), hippoWmmaGetF32(c10, 7))
            stPartLo2(t2o, gr0, hippoWmmaGetF32(c01, 0), hippoWmmaGetF32(c01, 1))
            stPartLo2(t2o, gr0 + 8'i32, hippoWmmaGetF32(c01, 4), hippoWmmaGetF32(c01, 5))
            stPartLo2(t2o, gr1, hippoWmmaGetF32(c11, 0), hippoWmmaGetF32(c11, 1))
            stPartLo2(t2o, gr1 + 8'i32, hippoWmmaGetF32(c11, 4), hippoWmmaGetF32(c11, 5))
            stPartLo2(t3o, gr0, hippoWmmaGetF32(c01, 2), hippoWmmaGetF32(c01, 3))
            stPartLo2(t3o, gr0 + 8'i32, hippoWmmaGetF32(c01, 6), hippoWmmaGetF32(c01, 7))
            stPartLo2(t3o, gr1, hippoWmmaGetF32(c11, 2), hippoWmmaGetF32(c11, 3))
            stPartLo2(t3o, gr1 + 8'i32, hippoWmmaGetF32(c11, 6), hippoWmmaGetF32(c11, 7))
        else:
          wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
          let tBase0 = tokBase + warpN * 32'i32 + laneHi
          let tBase1 = tBase0 + 16'i32
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32 and lane16 < hc:
              for i in 0 ..< 8:
                let ot0 = tBase0 + cint(i * 2)
                if ot0 < seqLen: loDst[sliceBase + int64(ot0) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(c00, i)
                let ot1 = tBase1 + cint(i * 2)
                if ot1 < seqLen: loDst[sliceBase + int64(ot1) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(c01, i)
          else:
            wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
            let gr0 = rowBase + warpM * 32'i32 + lane16
            let gr1 = gr0 + 16'i32
            for i in 0 ..< 8:
              let ot0 = tBase0 + cint(i * 2)
              if ot0 < seqLen:
                let ob = sliceBase + int64(ot0) * int64(outCols)
                if gr0 < hcLowRank: loDst[ob + int64(gr0)] = hippoWmmaGetF32(c00, i)
                if gr1 < hcLowRank: loDst[ob + int64(gr1)] = hippoWmmaGetF32(c10, i)
              let ot1 = tBase1 + cint(i * 2)
              if ot1 < seqLen:
                let ob = sliceBase + int64(ot1) * int64(outCols)
                if gr0 < hcLowRank: loDst[ob + int64(gr0)] = hippoWmmaGetF32(c01, i)
                if gr1 < hcLowRank: loDst[ob + int64(gr1)] = hippoWmmaGetF32(c11, i)
      else:
        when HippoRuntime == "CUDA":
          let gE = lane shr 2'i32
          let t2 = (lane and 3'i32) shl 1'i32
          let t0 = tokBase + warpN * 32'i32 + gE
          let t1 = t0 + 8'i32
          let t2o = t0 + 16'i32
          let t3o = t1 + 16'i32
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32 and t2 < hc:
              template stInj2(ot: cint, v0, v1: cfloat) =
                if ot < seqLen:
                  injDst[ot * hc + t2] = v0 * invHc
                  if t2 + 1'i32 < hc:
                    injDst[ot * hc + t2 + 1'i32] = v1 * invHc
              stInj2(t0, hippoWmmaGetF32(c00, 0), hippoWmmaGetF32(c00, 1))
              stInj2(t1, hippoWmmaGetF32(c00, 2), hippoWmmaGetF32(c00, 3))
              stInj2(t2o, hippoWmmaGetF32(c01, 0), hippoWmmaGetF32(c01, 1))
              stInj2(t3o, hippoWmmaGetF32(c01, 2), hippoWmmaGetF32(c01, 3))
          else:
            let gr0 = rowBase + warpM * 32'i32 + t2
            let gr1 = gr0 + 16'i32
            let loDst16 = cast[ptr UncheckedArray[uint16]](loOut)
            template stLo2(ot, gr: cint, v0, v1: cfloat) =
              if ot < seqLen and gr < hcLowRank:
                let s0 = wmmaFastSiluDev(v0 * invHc)
                let s1 = wmmaFastSiluDev(v1 * invHc)
                let ob = ot * hcLowRank + gr
                if loFp16Flag != 0'i32:
                  cast[ptr uint32](addr loDst16[ob])[] = wmmaPackHalf2Dev(s0, s1)
                else:
                  loDst[ob] = s0; loDst[ob + 1'i32] = s1
            stLo2(t0, gr0, hippoWmmaGetF32(c00, 0), hippoWmmaGetF32(c00, 1))
            stLo2(t0, gr0 + 8'i32, hippoWmmaGetF32(c00, 4), hippoWmmaGetF32(c00, 5))
            stLo2(t0, gr1, hippoWmmaGetF32(c10, 0), hippoWmmaGetF32(c10, 1))
            stLo2(t0, gr1 + 8'i32, hippoWmmaGetF32(c10, 4), hippoWmmaGetF32(c10, 5))
            stLo2(t1, gr0, hippoWmmaGetF32(c00, 2), hippoWmmaGetF32(c00, 3))
            stLo2(t1, gr0 + 8'i32, hippoWmmaGetF32(c00, 6), hippoWmmaGetF32(c00, 7))
            stLo2(t1, gr1, hippoWmmaGetF32(c10, 2), hippoWmmaGetF32(c10, 3))
            stLo2(t1, gr1 + 8'i32, hippoWmmaGetF32(c10, 6), hippoWmmaGetF32(c10, 7))
            stLo2(t2o, gr0, hippoWmmaGetF32(c01, 0), hippoWmmaGetF32(c01, 1))
            stLo2(t2o, gr0 + 8'i32, hippoWmmaGetF32(c01, 4), hippoWmmaGetF32(c01, 5))
            stLo2(t2o, gr1, hippoWmmaGetF32(c11, 0), hippoWmmaGetF32(c11, 1))
            stLo2(t2o, gr1 + 8'i32, hippoWmmaGetF32(c11, 4), hippoWmmaGetF32(c11, 5))
            stLo2(t3o, gr0, hippoWmmaGetF32(c01, 2), hippoWmmaGetF32(c01, 3))
            stLo2(t3o, gr0 + 8'i32, hippoWmmaGetF32(c01, 6), hippoWmmaGetF32(c01, 7))
            stLo2(t3o, gr1, hippoWmmaGetF32(c11, 2), hippoWmmaGetF32(c11, 3))
            stLo2(t3o, gr1 + 8'i32, hippoWmmaGetF32(c11, 6), hippoWmmaGetF32(c11, 7))
        else:
          wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
          wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)

          let r0 = warpM * 32'i32 + lane16
          let r1 = r0 + 16'i32
          let tBase0 = tokBase + warpN * 32'i32 + laneHi
          let tBase1 = tBase0 + 16'i32
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32 and lane16 < hc:
              for i in 0 ..< 8:
                let ot0 = tBase0 + cint(i * 2)
                if ot0 < seqLen: injDst[ot0 * hc + lane16] = hippoWmmaGetF32(c00, i) * invHc
                let ot1 = tBase1 + cint(i * 2)
                if ot1 < seqLen: injDst[ot1 * hc + lane16] = hippoWmmaGetF32(c01, i) * invHc
          else:
            let gr0 = rowBase + r0
            let gr1 = rowBase + r1
            let loDst16 = cast[ptr UncheckedArray[uint16]](loOut)
            for i in 0 ..< 8:
              let ot0 = tBase0 + cint(i * 2)
              if ot0 < seqLen:
                let ob = ot0 * hcLowRank
                if gr0 < hcLowRank:
                  let v = hippoWmmaGetF32(c00, i) * invHc
                  let sv = wmmaFastSiluDev(v)
                  if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
                  else: loDst[ob + gr0] = sv
                if gr1 < hcLowRank:
                  let v = hippoWmmaGetF32(c10, i) * invHc
                  let sv = wmmaFastSiluDev(v)
                  if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
                  else: loDst[ob + gr1] = sv
              let ot1 = tBase1 + cint(i * 2)
              if ot1 < seqLen:
                let ob = ot1 * hcLowRank
                if gr0 < hcLowRank:
                  let v = hippoWmmaGetF32(c01, i) * invHc
                  let sv = wmmaFastSiluDev(v)
                  if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
                  else: loDst[ob + gr0] = sv
                if gr1 < hcLowRank:
                  let v = hippoWmmaGetF32(c11, i) * invHc
                  let sv = wmmaFastSiluDev(v)
                  if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
                  else: loDst[ob + gr1] = sv

  defineHcDownInj4MBlk128Q4KF16Kernel(hcDownInj4MBlk128Q4KF16Kernel, false)
  defineHcDownInj4MBlk128Q4KF16Kernel(hcDownInj4MBlk128SplitKQ4KF16Kernel, true)
  {.pop.}

  template defineHcDownInj4MBlk128Q6KPipeKernel(procName: untyped, injIsQ4K, isSplitK: static bool) =
    proc procName(
        loOut, injOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj, loFp16Flag: cint, invHc: cfloat) {.hippoGlobal.} =
      ## Opt #99/#170/#205: Zero-spill 256T 64x128 Dead-reg PipeW+PipeX Q6_K HC Down+SiLU+Inject (direct & Split-K) with CUDA LDSM/native MMA.
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[128 * WmmaStride64, uint16]
      let mBlk = cint(blockIdx.x)
      let tokBase = cint(blockIdx.y) * 128'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 2'i32
      let warpN = warpId and 3'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let mBlocksLo = (hcLowRank + 63'i32) shr 6'i32
      let isInjBlk = mBlk >= mBlocksLo
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let xQ = q4 * 16'i32
      let gTok0 = tokBase + lr
      let gTok1 = gTok0 + 64'i32
      let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
      let okT1 = if gTok1 < seqLen: 1'i32 else: 0'i32
      let dBaseX0 = int(lr) * WmmaStride64 + int(xQ)
      let x16 = cast[ptr UncheckedArray[uint16]](xnData)
      let b0TileBase = int(warpN * 32'i32) * WmmaStride64
      let a0TileBase = int(warpM * 32'i32) * WmmaStride64
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8

      let nSb = hcDim shr 8'i32
      when isSplitK:
        let kSplitId = cint(blockIdx.z)
        let sbStart = (kSplitId * nSb) div kSplits
        let sbEnd = ((kSplitId + 1'i32) * nSb) div kSplits
        let kStart = sbStart shl 8'i32
        let kEnd = sbEnd shl 8'i32
      else:
        let sbStart = 0'i32
        let kStart = 0'i32
        let kEnd = hcDim

      var xv0 {.noinit.}: WmmaX32Dev
      var xv1 {.noinit.}: WmmaX32Dev
      if kStart < kEnd:
        wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * hcDim + kStart + xQ], okT0)
        wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * hcDim + kStart + xQ], okT1)

      when injIsQ4K:
        if isInjBlk:
          let injRowBase = if separateInj != 0'i32: 0'i32 else: hcLowRank
          let injRowLim = if separateInj != 0'i32: hc else: hcLowRank + hc
          let wI = cast[ptr UncheckedArray[uint8]](if separateInj != 0'i32: wInjData else: wDownData)
          let injDst = cast[ptr UncheckedArray[cfloat]](injOut)
          let gRowI = injRowBase + lr
          let okRowI = gRowI < injRowLim
          var bsI = (int64(gRowI) * int64(nSb) + int64(sbStart)) * 144'i64
          var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
          var qb0 = 0'u64; var qb1 = 0'u64; var qb2 = 0'u64; var qb3 = 0'u64
          template prefQ4I(bs: int64) =
            if okRowI:
              when declared(hippoLoadU64):
                let ha = hippoLoadU64Aligned(addr wI[bs]); let hb = hippoLoadU64Aligned(addr wI[bs + 8'i64])
                h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
                h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
                let qB = bs + 16'i64 + int64(q4 * 8'i32)
                qb0 = hippoLoadU64Aligned(addr wI[qB]); qb1 = hippoLoadU64Aligned(addr wI[qB + 32'i64])
                qb2 = hippoLoadU64Aligned(addr wI[qB + 64'i64]); qb3 = hippoLoadU64Aligned(addr wI[qB + 96'i64])
              else:
                h0 = hippoLoadU32(addr wI[bs]); h1 = hippoLoadU32(addr wI[bs + 4'i64])
                h2 = hippoLoadU32(addr wI[bs + 8'i64]); h3 = hippoLoadU32(addr wI[bs + 12'i64])
          if kStart < kEnd:
            prefQ4I(bsI)
          var ci00 = hippoWmmaZeroF32(); var ci01 = hippoWmmaZeroF32()
          var kCol = kStart
          while kCol < kEnd:
            let sp = (kCol shr 6'i32) and 3'i32
            if okRowI:
              let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
              let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(sp, h1, h2, h3, sc0, mn0, sc1, mn1)
              let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
              let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
              let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
              let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
              template u4(q4w: uint32, qOff: static int) =
                wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2,
                                        cast[ptr uint64](addr sW[oLo + qOff]),
                                        cast[ptr uint64](addr sW[oLo + 32 + qOff]))
              when declared(hippoLoadU64):
                let q64 = if sp == 0'i32: qb0 elif sp == 1'i32: qb1 elif sp == 2'i32: qb2 else: qb3
                u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
                u4(uint32(q64 shr 32'u64), 4)
              else:
                let qB = bsI + 16'i64 + int64(sp * 32'i32 + q4 * 8'i32)
                u4(hippoLoadU32(addr wI[qB]), 0)
                u4(hippoLoadU32(addr wI[qB + 4'i64]), 4)
            else:
              cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
              cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
            wmmaStore32BToLdsDev(addr sX[dBaseX0], addr xv0)
            wmmaStore32BToLdsDev(addr sX[dBaseX0 + 64 * WmmaStride64], addr xv1)
            hippoSyncthreads()
            let nxtCol = kCol + 64'i32
            if nxtCol < kEnd:
              wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * hcDim + nxtCol + xQ], okT0)
              wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * hcDim + nxtCol + xQ], okT1)
              if sp == 3'i32:
                bsI = bsI + 144'i64
                prefQ4I(bsI)
            template stepKInj(ko: static int) =
              var fA0 {.noinit.}: HippoWmmaTileFrag; var fB0 {.noinit.}: HippoWmmaTileFrag
              var fB1 {.noinit.}: HippoWmmaTileFrag
              wmmaLoadTile16(fA0, addr sW[a0TileBase + ko], WmmaStride64, lane16)
              wmmaLoadTile16(fB0, addr sX[b0TileBase + ko], WmmaStride64, lane16)
              wmmaLoadTile16(fB1, addr sX[b0TileBase + 16 * WmmaStride64 + ko], WmmaStride64, lane16)
              ci00 = wmmaMmaNative(fB0, fA0, ci00)
              ci01 = wmmaMmaNative(fB1, fA0, ci01)
            stepKInj(0); stepKInj(16); stepKInj(32); stepKInj(48)
            hippoSyncthreads()
            kCol = nxtCol
          wmmaFinalizeAcc(ci00); wmmaFinalizeAcc(ci01)
          if wantInject != 0'i32 and warpM == 0'i32 and lane16 < hc:
            let tBase0 = tokBase + warpN * 32'i32 + laneHi
            let tBase1 = tBase0 + 16'i32
            when isSplitK:
              let outCols = hcLowRank + hc
              let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
              let dstF = cast[ptr UncheckedArray[cfloat]](loOut)
              for i in 0 ..< 8:
                let ot0 = tBase0 + cint(i * 2)
                if ot0 < seqLen: dstF[sliceBase + int64(ot0) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(ci00, i)
                let ot1 = tBase1 + cint(i * 2)
                if ot1 < seqLen: dstF[sliceBase + int64(ot1) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(ci01, i)
            else:
              for i in 0 ..< 8:
                let ot0 = tBase0 + cint(i * 2)
                if ot0 < seqLen: injDst[ot0 * hc + lane16] = hippoWmmaGetF32(ci00, i) * invHc
                let ot1 = tBase1 + cint(i * 2)
                if ot1 < seqLen: injDst[ot1 * hc + lane16] = hippoWmmaGetF32(ci01, i) * invHc
          return

      when injIsQ4K:
        let rowBase = mBlk * 64'i32
        let nRowLim = hcLowRank
        let wMat = cast[ptr UncheckedArray[uint8]](wDownData)
      else:
        let rowBase = if isInjBlk: (if separateInj != 0'i32: 0'i32 else: hcLowRank) else: mBlk * 64'i32
        let nRowLim = if isInjBlk: (if separateInj != 0'i32: hc else: hcLowRank + hc) else: hcLowRank
        let wMat = cast[ptr UncheckedArray[uint8]](if isInjBlk and separateInj != 0'i32: wInjData else: wDownData)
      let gRow = rowBase + lr
      let okRow = gRow < nRowLim
      let sh0 = uint32((q4 shr 1'i32) * 8'i32)
      var bsCur = (int64(gRow) * int64(nSb) + int64(sbStart)) * 210'i64
      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()

      var dVal = 0.0'f32
      var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
      template prefetchQ6Half(bsBase: int64, hi: cint) =
        if okRow:
          let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
          let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
          let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
          when declared(hippoLoadU64):
            sc64 = hippoLoadU64(addr wMat[scOff])
            ql0_64 = hippoLoadU64(addr wMat[qlOff])
            ql1_64 = hippoLoadU64(addr wMat[qlOff + 32'i64])
            qh_64 = hippoLoadU64(addr wMat[qhOff])
          else:
            sc64 = uint64(hippoLoadU32(addr wMat[scOff])) or (uint64(hippoLoadU32(addr wMat[scOff + 4'i64])) shl 32'u64)
            ql0_64 = uint64(hippoLoadU32(addr wMat[qlOff])) or (uint64(hippoLoadU32(addr wMat[qlOff + 4'i64])) shl 32'u64)
            ql1_64 = uint64(hippoLoadU32(addr wMat[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr wMat[qlOff + 36'i64])) shl 32'u64)
            qh_64 = uint64(hippoLoadU32(addr wMat[qhOff])) or (uint64(hippoLoadU32(addr wMat[qhOff + 4'i64])) shl 32'u64)
      if kStart < kEnd and okRow:
        dVal = hippoHalfToFloat(uint16(wMat[bsCur + 208'i64]) or (uint16(wMat[bsCur + 209'i64]) shl 8'u16))
        prefetchQ6Half(bsCur, 0'i32)

      var kCol = kStart
      while kCol < kEnd:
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

        wmmaStore32BToLdsDev(addr sX[dBaseX0], addr xv0)
        wmmaStore32BToLdsDev(addr sX[dBaseX0 + 64 * WmmaStride64], addr xv1)
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < kEnd:
          wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * hcDim + nxtCol + xQ], okT0)
          wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * hcDim + nxtCol + xQ], okT1)
          if spRel == 1'i32:
            if hIdx == 0'i32:
              prefetchQ6Half(bsCur, 1'i32)
            else:
              bsCur = bsCur + 210'i64
              if okRow:
                dVal = hippoHalfToFloat(uint16(wMat[bsCur + 208'i64]) or (uint16(wMat[bsCur + 209'i64]) shl 8'u16))
                prefetchQ6Half(bsCur, 0'i32)

        template stepK(ko: static int) =
          var fA {.noinit.}: HippoWmmaTileFrag
          var fB0 {.noinit.}: HippoWmmaTileFrag; var fB1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fB0, addr sX[b0TileBase + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fB1, addr sX[b0TileBase + 16 * WmmaStride64 + ko], WmmaStride64, lane16)
          wmmaLoadTile16(fA, addr sW[a0TileBase + ko], WmmaStride64, lane16)
          c00 = wmmaMmaNative(fB0, fA, c00)
          c01 = wmmaMmaNative(fB1, fA, c01)
          wmmaLoadTile16(fA, addr sW[a0TileBase + 16 * WmmaStride64 + ko], WmmaStride64, lane16)
          c10 = wmmaMmaNative(fB0, fA, c10)
          c11 = wmmaMmaNative(fB1, fA, c11)
        stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        kCol = nxtCol

      wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
      wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)

      let r0 = warpM * 32'i32 + lane16
      let r1 = r0 + 16'i32
      let tBase0 = tokBase + warpN * 32'i32 + laneHi
      let tBase1 = tBase0 + 16'i32
      when isSplitK:
        let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank
        let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
        let dstF = cast[ptr UncheckedArray[cfloat]](loOut)
        when not injIsQ4K:
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32 and lane16 < hc:
              for i in 0 ..< 8:
                let ot0 = tBase0 + cint(i * 2)
                if ot0 < seqLen: dstF[sliceBase + int64(ot0) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(c00, i)
                let ot1 = tBase1 + cint(i * 2)
                if ot1 < seqLen: dstF[sliceBase + int64(ot1) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(c01, i)
            return
        let gr0 = rowBase + r0
        let gr1 = rowBase + r1
        for i in 0 ..< 8:
          let ot0 = tBase0 + cint(i * 2)
          if ot0 < seqLen:
            let ob = sliceBase + int64(ot0) * int64(outCols)
            if gr0 < hcLowRank: dstF[ob + int64(gr0)] = hippoWmmaGetF32(c00, i)
            if gr1 < hcLowRank: dstF[ob + int64(gr1)] = hippoWmmaGetF32(c10, i)
          let ot1 = tBase1 + cint(i * 2)
          if ot1 < seqLen:
            let ob = sliceBase + int64(ot1) * int64(outCols)
            if gr0 < hcLowRank: dstF[ob + int64(gr0)] = hippoWmmaGetF32(c01, i)
            if gr1 < hcLowRank: dstF[ob + int64(gr1)] = hippoWmmaGetF32(c11, i)
      else:
        when not injIsQ4K:
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32 and lane16 < hc:
              let injDst = cast[ptr UncheckedArray[cfloat]](injOut)
              for i in 0 ..< 8:
                let ot0 = tBase0 + cint(i * 2)
                if ot0 < seqLen: injDst[ot0 * hc + lane16] = hippoWmmaGetF32(c00, i) * invHc
                let ot1 = tBase1 + cint(i * 2)
                if ot1 < seqLen: injDst[ot1 * hc + lane16] = hippoWmmaGetF32(c01, i) * invHc
            return
        let gr0 = rowBase + r0
        let gr1 = rowBase + r1
        let loDst = cast[ptr UncheckedArray[cfloat]](loOut)
        let loDst16 = cast[ptr UncheckedArray[uint16]](loOut)
        for i in 0 ..< 8:
          let ot0 = tBase0 + cint(i * 2)
          if ot0 < seqLen:
            let ob = ot0 * hcLowRank
            if gr0 < hcLowRank:
              let sv = wmmaFastSiluDev(hippoWmmaGetF32(c00, i) * invHc)
              if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
              else: loDst[ob + gr0] = sv
            if gr1 < hcLowRank:
              let sv = wmmaFastSiluDev(hippoWmmaGetF32(c10, i) * invHc)
              if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
              else: loDst[ob + gr1] = sv
          let ot1 = tBase1 + cint(i * 2)
          if ot1 < seqLen:
            let ob = ot1 * hcLowRank
            if gr0 < hcLowRank:
              let sv = wmmaFastSiluDev(hippoWmmaGetF32(c01, i) * invHc)
              if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
              else: loDst[ob + gr0] = sv
            if gr1 < hcLowRank:
              let sv = wmmaFastSiluDev(hippoWmmaGetF32(c11, i) * invHc)
              if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
              else: loDst[ob + gr1] = sv

  proc hcDownInj4MBlk128Q6K_Q4KF16FusedKernel(
      loOut, injOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
      hcDim, hcLowRank, hc, seqLen, wantInject, separateInj, loFp16Flag: cint,
      invHc: cfloat) {.hippoGlobal.} =
    ## Opt #101: Zero-spill 4-block Q6_K down + fused 1-row Q4_K inject per mBlock via sW row 64 + interleaved fdot2 (eliminates 5th inject block on small iGPUs).
    var sW {.hippoShared16.}: array[(WmmaBm + 1) * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[128 * WmmaStride64, uint16]

    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 2'i32
    let warpN = warpId and 3'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32

    let mBlk = cint(blockIdx.x)
    let tokBase = cint(blockIdx.y) * 128'i32
    let lr = tid shr 2'i32
    let q4 = tid and 3'i32
    let rowBase = mBlk * 64'i32
    let gRow = rowBase + lr
    let okRow = gRow < hcLowRank
    let xQ = q4 * 16'i32
    let gTok0 = tokBase + lr
    let gTok1 = gTok0 + 64'i32
    let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
    let okT1 = if gTok1 < seqLen: 1'i32 else: 0'i32
    let dBaseX0 = int(lr) * WmmaStride64 + int(xQ)

    let wD = cast[ptr UncheckedArray[uint8]](wDownData)
    let wI = cast[ptr UncheckedArray[uint8]](if separateInj != 0'i32: wInjData else: wDownData)
    let x16 = cast[ptr UncheckedArray[uint16]](xnData)
    let loDst = cast[ptr UncheckedArray[cfloat]](loOut)
    let loDst16 = cast[ptr UncheckedArray[uint16]](loOut)
    let injDst = cast[ptr UncheckedArray[cfloat]](injOut)

    let doInj = wantInject != 0'i32 and mBlk < hc
    let injRow = if separateInj != 0'i32: mBlk else: hcLowRank + mBlk
    let isInjLoader = doInj and tid < 4'i32

    var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
    var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
    var injAcc = 0.0'f32

    let b0RowBase = int(warpN * 32'i32 + lane16) * WmmaStride64
    let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride64
    let oLo = int(lr) * WmmaStride64 + int(q4) * 8

    var xv0 {.noinit.}: WmmaX32Dev
    var xv1 {.noinit.}: WmmaX32Dev
    wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * hcDim + xQ], okT0)
    wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * hcDim + xQ], okT1)

    let sh0 = uint32((q4 shr 1'i32) * 8'i32)
    var bsCur = int64(gRow) * int64(hcDim shr 8'i32) * 210'i64
    var dVal = 0.0'f32
    var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
    template prefD6(bsBase: int64, hi: cint) =
      if okRow:
        let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
        let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
        let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          sc64 = hippoLoadU64(addr wD[scOff])
          ql0_64 = hippoLoadU64(addr wD[qlOff])
          ql1_64 = hippoLoadU64(addr wD[qlOff + 32'i64])
          qh_64 = hippoLoadU64(addr wD[qhOff])
        else:
          sc64 = uint64(hippoLoadU32(addr wD[scOff])) or (uint64(hippoLoadU32(addr wD[scOff + 4'i64])) shl 32'u64)
          ql0_64 = uint64(hippoLoadU32(addr wD[qlOff])) or (uint64(hippoLoadU32(addr wD[qlOff + 4'i64])) shl 32'u64)
          ql1_64 = uint64(hippoLoadU32(addr wD[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr wD[qlOff + 36'i64])) shl 32'u64)
          qh_64 = uint64(hippoLoadU32(addr wD[qhOff])) or (uint64(hippoLoadU32(addr wD[qhOff + 4'i64])) shl 32'u64)
    if okRow:
      dVal = hippoHalfToFloat(uint16(wD[bsCur + 208'i64]) or (uint16(wD[bsCur + 209'i64]) shl 8'u16))
      prefD6(bsCur, 0'i32)

    let injRowBase = int64(injRow) * int64(hcDim shr 8'i32) * 144'i64
    let injTok = tid shr 1'i32
    let injHalfOff = int((tid and 1'i32) * 32'i32)
    let injXRowBase = int(injTok) * WmmaStride64 + injHalfOff

    if (not doInj) and tid < 4'i32:
      let io = 64 * WmmaStride64 + int(q4) * 8
      cast[ptr uint64](addr sW[io])[] = 0'u64; cast[ptr uint64](addr sW[io + 4])[] = 0'u64
      cast[ptr uint64](addr sW[io + 32])[] = 0'u64; cast[ptr uint64](addr sW[io + 36])[] = 0'u64

    var kCol = 0'i32
    while kCol < hcDim:
      let sp4 = (kCol shr 6'i32) and 3'i32
      let spRel = (kCol shr 6'i32) and 1'i32
      let hIdx = (kCol shr 7'i32) and 1'i32
      if okRow:
        let scSh = sh0 + uint32(spRel * 32'i32)
        let dAH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64))))
        let dBH2 = wmmaPackSameHalf2Dev(dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64))))
        let qlSh = uint32(spRel * 4'i32); let qhSh0 = qlSh; let qhSh1 = qlSh + 2'u32
        template u4(qlw0, qlw1, qhw: uint32, off: static int) =
          cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlSh, qhSh0, dAH2)
          cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlSh, qhSh1, dBH2)
        u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
        u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
      else:
        cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
        cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64

      if isInjLoader:
        let bsI = injRowBase + int64(kCol shr 8'i32) * 144'i64
        let io = 64 * WmmaStride64 + int(q4) * 8
        when declared(hippoLoadU64):
          let haI = hippoLoadU64Aligned(addr wI[bsI]); let hbI = hippoLoadU64Aligned(addr wI[bsI + 8'i64])
          let h0I = uint32(haI and 0xFFFFFFFF'u64)
          let h1I = uint32(haI shr 32'u64); let h2I = uint32(hbI and 0xFFFFFFFF'u64); let h3I = uint32(hbI shr 32'u64)
          let pqI = hippoLoadU64Aligned(addr wI[bsI + 16'i64 + int64(sp4 * 32'i32 + q4 * 8'i32)])
          let q0I = uint32(pqI and 0xFFFFFFFF'u64); let q1I = uint32(pqI shr 32'u64)
        else:
          let h0I = hippoLoadU32(addr wI[bsI]); let h1I = hippoLoadU32(addr wI[bsI + 4'i64])
          let h2I = hippoLoadU32(addr wI[bsI + 8'i64]); let h3I = hippoLoadU32(addr wI[bsI + 12'i64])
          let qB = bsI + 16'i64 + int64(sp4 * 32'i32 + q4 * 8'i32)
          let q0I = hippoLoadU32(addr wI[qB]); let q1I = hippoLoadU32(addr wI[qB + 4'i64])
        var sc0I, mn0I, sc1I, mn1I: uint32
        getScaleMinK4PairWords(sp4, h1I, h2I, h3I, sc0I, mn0I, sc1I, mn1I)
        let dAllI = hippoHalfToFloat(uint16(h0I and 0xFFFF'u32))
        let dMinI = hippoHalfToFloat(uint16(h0I shr 16'u32))
        let ds0IH2 = wmmaPackSameHalf2Dev(dAllI * cfloat(sc0I))
        let md0IH2 = wmmaPackSameHalf2Dev(-(dMinI * cfloat(mn0I)))
        let ds1IH2 = wmmaPackSameHalf2Dev(dAllI * cfloat(sc1I))
        let md1IH2 = wmmaPackSameHalf2Dev(-(dMinI * cfloat(mn1I)))
        template u4QI(q4w: uint32, qOff: static int) =
          wmmaUnpackQ4LoHi4U64Dev(q4w, ds0IH2, md0IH2, ds1IH2, md1IH2,
                                  cast[ptr uint64](addr sW[io + qOff]),
                                  cast[ptr uint64](addr sW[io + 32 + qOff]))
        u4QI(q0I, 0); u4QI(q1I, 4)

      wmmaStore32BToLdsDev(addr sX[dBaseX0], addr xv0)
      wmmaStore32BToLdsDev(addr sX[dBaseX0 + 64 * WmmaStride64], addr xv1)
      hippoSyncthreads()

      let nxtCol = kCol + 64'i32
      if nxtCol < hcDim:
        wmmaLoad32BOutDev(addr xv0, addr x16[gTok0 * hcDim + nxtCol + xQ], okT0)
        wmmaLoad32BOutDev(addr xv1, addr x16[gTok1 * hcDim + nxtCol + xQ], okT1)
        if spRel == 1'i32:
          if hIdx == 0'i32:
            prefD6(bsCur, 1'i32)
          else:
            bsCur = bsCur + 210'i64
            if okRow:
              dVal = hippoHalfToFloat(uint16(wD[bsCur + 208'i64]) or (uint16(wD[bsCur + 209'i64]) shl 8'u16))
              prefD6(bsCur, 0'i32)

      let b0Tile = int(warpN * 32'i32) * WmmaStride64
      let a0Tile = int(warpM * 32'i32) * WmmaStride64
      template stepK(kOff: static int) =
        block:
          var fragA {.noinit.}: HippoWmmaTileFrag
          var fragB0 {.noinit.}: HippoWmmaTileFrag
          var fragB1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fragB0, addr sX[b0Tile + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fragB1, addr sX[b0Tile + 16 * WmmaStride64 + kOff], WmmaStride64, lane16)
          wmmaLoadTile16(fragA, addr sW[a0Tile + kOff], WmmaStride64, lane16)
          c00 = wmmaMmaNative(fragB0, fragA, c00)
          c01 = wmmaMmaNative(fragB1, fragA, c01)
          wmmaLoadTile16(fragA, addr sW[a0Tile + 16 * WmmaStride64 + kOff], WmmaStride64, lane16)
          c10 = wmmaMmaNative(fragB0, fragA, c10)
          c11 = wmmaMmaNative(fragB1, fragA, c11)
      template dotChunk(st: static int) =
        for jj in st ..< st + 4:
          let px = cast[ptr uint32](addr sX[injXRowBase + jj * 2])[]
          let pw = cast[ptr uint32](addr sW[64 * WmmaStride64 + injHalfOff + jj * 2])[]
          injAcc = wmmaFdot2Dev(px, pw, injAcc)
      stepK(0); dotChunk(0)
      stepK(16); dotChunk(4)
      stepK(32); dotChunk(8)
      stepK(48); dotChunk(12)
      hippoSyncthreads()
      kCol = nxtCol

    wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
    wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
    if doInj:
      injAcc = injAcc + hippoShflXor(injAcc, 1'i32)
      let gtI = tokBase + injTok
      if (tid and 1'i32) == 0'i32 and gtI < seqLen:
        injDst[gtI * hc + mBlk] = injAcc * invHc

    let gr0 = rowBase + warpM * 32'i32 + lane16
    let gr1 = gr0 + 16'i32
    let tBase0 = tokBase + warpN * 32'i32 + laneHi
    let tBase1 = tBase0 + 16'i32
    for i in 0 ..< 8:
      let ot0 = tBase0 + cint(i * 2)
      if ot0 < seqLen:
        let ob = ot0 * hcLowRank
        if gr0 < hcLowRank:
          let sv = wmmaFastSiluDev(hippoWmmaGetF32(c00, i) * invHc)
          if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
          else: loDst[ob + gr0] = sv
        if gr1 < hcLowRank:
          let sv = wmmaFastSiluDev(hippoWmmaGetF32(c10, i) * invHc)
          if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
          else: loDst[ob + gr1] = sv
      let ot1 = tBase1 + cint(i * 2)
      if ot1 < seqLen:
        let ob = ot1 * hcLowRank
        if gr0 < hcLowRank:
          let sv = wmmaFastSiluDev(hippoWmmaGetF32(c01, i) * invHc)
          if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
          else: loDst[ob + gr0] = sv
        if gr1 < hcLowRank:
          let sv = wmmaFastSiluDev(hippoWmmaGetF32(c11, i) * invHc)
          if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
          else: loDst[ob + gr1] = sv

  {.push stackTrace: off, checks: off.}
  template defineHcDownInj4MBlk128Q8_0F16FastKernel(procName: untyped, isSplitK: static bool) =
    proc procName(
        loOut, injOut, xnData: ptr cfloat, wDownData, wInjData: ptr uint8,
        hcDim, hcLowRank, hc, seqLen, kSplits, wantInject, separateInj, loFp16Flag: cint,
        invHc: cfloat) {.hippoGlobalLb256x3.} =
      ## Opt #192/#202: 256T 3-block/SM 64x128 Q8_0 F16-xn HC Down+SiLU+Inject (direct or Split-K) with 4B-aligned PipeW+PipeX, SWAR-FP16 unpack, Swz64 ldmatrix, and 0-shuffle CUDA epilogue.
      const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
      var sW {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
      var sX {.hippoShared16.}: array[128 * Stride64, uint16]
      let mBlk = cint(blockIdx.x)
      let tokBase = cint(blockIdx.y) * 128'i32
      let kSplitId = when isSplitK: cint(blockIdx.z) else: 0'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 2'i32
      let warpN = warpId and 3'i32
      when HippoRuntime != "CUDA":
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32
      let mBlocksLo = (hcLowRank + 63'i32) shr 6'i32
      let isInjBlk = mBlk >= mBlocksLo
      let rowBase = if isInjBlk: (if separateInj != 0'i32: 0'i32 else: hcLowRank) else: mBlk * 64'i32
      let nRowLim = if isInjBlk: (if separateInj != 0'i32: hc else: hcLowRank + hc) else: hcLowRank
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRowLim
      let xQ = q4 * 16'i32
      let gTok0 = tokBase + lr
      let okT0 = if gTok0 < seqLen: 1'i32 else: 0'i32
      let okT1 = if gTok0 + 64'i32 < seqLen: 1'i32 else: 0'i32
      let swzL = when HippoRuntime == "CUDA": (lr and 7'i32) shl 3'i32 else: 0'i32
      let dBaseX0a = lr * Stride64.cint + (xQ xor swzL)
      let oLo = lr * Stride64.cint + ((q4 * 8'i32) xor swzL)
      let w = cast[ptr UncheckedArray[uint8]](if isInjBlk and separateInj != 0'i32: wInjData else: wDownData)
      let x16 = cast[ptr UncheckedArray[uint16]](xnData)

      let kTilesTotal = hcDim shr 6'i32
      when isSplitK:
        let baseT = kTilesTotal div kSplits
        let remT = kTilesTotal - baseT * kSplits
        let tStart = kSplitId * baseT + (if kSplitId < remT: kSplitId else: remT)
        let tCnt = baseT + (if kSplitId < remT: 1'i32 else: 0'i32)
        let kStart = tStart * 64'i32
        let kEnd = (tStart + tCnt) * 64'i32
      else:
        let tStart = 0'i32
        let kStart = 0'i32
        let kEnd = hcDim

      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()
      let b0RowOff = int(warpN * 32'i32)
      let a0RowOff = int(warpM * 32'i32)
      when HippoRuntime != "CUDA":
        let b0TileBase = b0RowOff * Stride64
        let a0TileBase = a0RowOff * Stride64

      var xRow0 = int64(gTok0) * int64(hcDim) + int64(xQ) + int64(kStart)
      var bsCur = int64(gRow) * int64(kTilesTotal) * 68'i64 + int64(tStart) * 68'i64

      when HippoRuntime == "CUDA":
        let quadBase = lane and (not 3'i32)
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

      var kCol = kStart
      while kCol < kEnd:
        var xv0 {.noinit.}: WmmaX32Dev
        var xv1 {.noinit.}: WmmaX32Dev
        wmmaLoad32BOutDev(addr xv0, addr x16[xRow0], okT0)
        wmmaLoad32BOutDev(addr xv1, addr x16[xRow0 + (int64(hcDim) shl 6'i64)], okT1)
        let oHi = when HippoRuntime == "CUDA": oLo xor 32'i32 else: oLo + 32'i32
        when HippoRuntime == "CUDA":
          let d0Sh = cast[uint32](hippoShfl(cast[cint](pV0), quadBase)) and 0xFFFF'u32
          let vNxtSh = uint32(hippoShflDown(cuint(pV0), 1))
          let d1Sh = cast[uint32](hippoShfl(cast[cint](pV2), quadBase + 3)) shr 16'u32
          if okRow:
            let d0H2 = d0Sh or (d0Sh shl 16'u32)
            let d1H2 = d1Sh or (d1Sh shl 16'u32)
            let q0a = (pV0 shr 16'u32) or (pV1 shl 16'u32)
            let q0b = (pV1 shr 16'u32) or ((if q4 < 3'i32: vNxtSh else: pV2) shl 16'u32)
            cast[ptr uint64](addr sW[oLo])[] = wmmaUnpackQ8Half4U64Dev(q0a, d0H2)
            cast[ptr uint64](addr sW[oLo + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(q0b, d0H2)
            cast[ptr uint64](addr sW[oHi])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
            cast[ptr uint64](addr sW[oHi + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)
          else:
            cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sW[oHi])[] = 0'u64; cast[ptr uint64](addr sW[oHi + 4'i32])[] = 0'u64
        else:
          if okRow:
            let d0 = pD01 and 0xFFFF'u32
            let d1 = pD01 shr 16'u32
            let d0H2 = d0 or (d0 shl 16'u32)
            let d1H2 = d1 or (d1 shl 16'u32)
            cast[ptr uint64](addr sW[oLo])[] = wmmaUnpackQ8Half4U64Dev(pQ0a, d0H2)
            cast[ptr uint64](addr sW[oLo + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ0b, d0H2)
            cast[ptr uint64](addr sW[oHi])[] = wmmaUnpackQ8Half4U64Dev(pQ1a, d1H2)
            cast[ptr uint64](addr sW[oHi + 4'i32])[] = wmmaUnpackQ8Half4U64Dev(pQ1b, d1H2)
          else:
            cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4'i32])[] = 0'u64
            cast[ptr uint64](addr sW[oHi])[] = 0'u64; cast[ptr uint64](addr sW[oHi + 4'i32])[] = 0'u64

        when HippoRuntime == "CUDA":
          let dBaseX0b = dBaseX0a xor 8'i32
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a], addr sX[dBaseX0b], addr xv0)
          wmmaStore32BToLdsPairDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr sX[dBaseX0b + 64'i32 * Stride64.cint], addr xv1)
        else:
          wmmaStore32BToLdsDev(addr sX[dBaseX0a], addr xv0)
          wmmaStore32BToLdsDev(addr sX[dBaseX0a + 64'i32 * Stride64.cint], addr xv1)
        hippoSyncthreads()

        let nxtCol = kCol + 64'i32
        if nxtCol < kEnd:
          xRow0 = xRow0 + 64'i64
          bsCur = bsCur + 68'i64
          prefetchQ8Pair(bsCur)

        if (not isInjBlk) or warpM == 0'i32:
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
            if not isInjBlk:
              when HippoRuntime == "CUDA":
                wmmaLoadTile16Swz64(fragA, addr sW[0], a0RowOff + 16, kOff)
              else:
                wmmaLoadTile16(fragA, addr sW[a0TileBase + 16 * Stride64 + kOff], Stride64, lane16)
              c10 = wmmaMmaNative(fragB0, fragA, c10)
              c11 = wmmaMmaNative(fragB1, fragA, c11)
          stepK(0); stepK(16); stepK(32); stepK(48)
        hippoSyncthreads()
        kCol = nxtCol

      when isSplitK:
        let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank
        let sliceBase = int64(kSplitId) * int64(seqLen) * int64(outCols)
        let dstF = cast[ptr UncheckedArray[cfloat]](loOut)
        when HippoRuntime == "CUDA":
          let cg = lane shr 2'i32
          let ct2 = (lane and 3'i32) shl 1'i32
          let evenCols = (outCols and 1'i32) == 0'i32
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32:
              let evenInj = evenCols and ((hcLowRank and 1'i32) == 0'i32)
              template stInjPair(t, r: cint, v0, v1: cfloat) =
                if t < seqLen:
                  let ob = sliceBase + int64(t) * int64(outCols) + int64(hcLowRank)
                  if evenInj and r + 1'i32 < hc:
                    let p = uint64(cast[uint32](v0)) or (uint64(cast[uint32](v1)) shl 32'u64)
                    cast[ptr uint64](addr dstF[ob + int64(r)])[] = p
                  else:
                    if r < hc: dstF[ob + int64(r)] = v0
                    if r + 1'i32 < hc: dstF[ob + int64(r + 1'i32)] = v1
              template stInjTile(cv: untyped, tBase: cint) =
                stInjPair(tBase + cg, ct2, hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
                stInjPair(tBase + cg + 8'i32, ct2, hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
              stInjTile(c00, tokBase + warpN * 32'i32)
              stInjTile(c01, tokBase + warpN * 32'i32 + 16'i32)
          else:
            template stPartPair(t, r: cint, v0, v1: cfloat) =
              if t < seqLen:
                let ob = sliceBase + int64(t) * int64(outCols)
                if evenCols and r + 1'i32 < hcLowRank:
                  let p = uint64(cast[uint32](v0)) or (uint64(cast[uint32](v1)) shl 32'u64)
                  cast[ptr uint64](addr dstF[ob + int64(r)])[] = p
                else:
                  if r < hcLowRank: dstF[ob + int64(r)] = v0
                  if r + 1'i32 < hcLowRank: dstF[ob + int64(r + 1'i32)] = v1
            template stPartTile(cv: untyped, tBase, rBase: cint) =
              block:
                let t0 = tBase + cg
                let t1 = t0 + 8'i32
                let rLo = rBase + ct2
                let rHi = rLo + 8'i32
                stPartPair(t0, rLo, hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
                stPartPair(t1, rLo, hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
                stPartPair(t0, rHi, hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
                stPartPair(t1, rHi, hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
            stPartTile(c00, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32)
            stPartTile(c01, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32)
            stPartTile(c10, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32 + 16'i32)
            stPartTile(c11, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32 + 16'i32)
        else:
          wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
          let tBase0 = tokBase + warpN * 32'i32 + laneHi
          let tBase1 = tBase0 + 16'i32
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32 and lane16 < hc:
              for i in 0 ..< 8:
                let ot0 = tBase0 + cint(i * 2)
                if ot0 < seqLen:
                  dstF[sliceBase + int64(ot0) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(c00, i)
                let ot1 = tBase1 + cint(i * 2)
                if ot1 < seqLen:
                  dstF[sliceBase + int64(ot1) * int64(outCols) + int64(hcLowRank + lane16)] = hippoWmmaGetF32(c01, i)
          else:
            wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
            let gr0 = rowBase + warpM * 32'i32 + lane16
            let gr1 = gr0 + 16'i32
            for i in 0 ..< 8:
              let ot0 = tBase0 + cint(i * 2)
              if ot0 < seqLen:
                let ob = sliceBase + int64(ot0) * int64(outCols)
                if gr0 < hcLowRank: dstF[ob + int64(gr0)] = hippoWmmaGetF32(c00, i)
                if gr1 < hcLowRank: dstF[ob + int64(gr1)] = hippoWmmaGetF32(c10, i)
              let ot1 = tBase1 + cint(i * 2)
              if ot1 < seqLen:
                let ob = sliceBase + int64(ot1) * int64(outCols)
                if gr0 < hcLowRank: dstF[ob + int64(gr0)] = hippoWmmaGetF32(c01, i)
                if gr1 < hcLowRank: dstF[ob + int64(gr1)] = hippoWmmaGetF32(c11, i)
      else:
        let loDst = cast[ptr UncheckedArray[cfloat]](loOut)
        let loDst16 = cast[ptr UncheckedArray[uint16]](loOut)
        let injDst = cast[ptr UncheckedArray[cfloat]](injOut)
        when HippoRuntime == "CUDA":
          let cg = lane shr 2'i32
          let ct2 = (lane and 3'i32) shl 1'i32
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32:
              let evenHc = (hc and 1'i32) == 0'i32
              template stDirInjPair(t, r: cint, v0, v1: cfloat) =
                if t < seqLen:
                  let s0 = v0 * invHc; let s1 = v1 * invHc
                  if evenHc and r + 1'i32 < hc:
                    let p = uint64(cast[uint32](s0)) or (uint64(cast[uint32](s1)) shl 32'u64)
                    cast[ptr uint64](addr injDst[int64(t) * int64(hc) + int64(r)])[] = p
                  else:
                    if r < hc: injDst[int64(t) * int64(hc) + int64(r)] = s0
                    if r + 1'i32 < hc: injDst[int64(t) * int64(hc) + int64(r + 1'i32)] = s1
              template stDirInjTile(cv: untyped, tBase: cint) =
                stDirInjPair(tBase + cg, ct2, hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
                stDirInjPair(tBase + cg + 8'i32, ct2, hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
              stDirInjTile(c00, tokBase + warpN * 32'i32)
              stDirInjTile(c01, tokBase + warpN * 32'i32 + 16'i32)
          else:
            if loFp16Flag != 0'i32 and (hcLowRank and 7'i32) == 0'i32 and rowBase + 64'i32 <= hcLowRank:
              template stEpF16Tile(cv: untyped, ltBase, lrBase: cint) =
                block:
                  let lt0 = ltBase + cg
                  let lt1 = lt0 + 8'i32
                  let rLo = lrBase + ct2
                  let rHi = rLo + 8'i32
                  cast[ptr uint32](addr sX[int(lt0) * 64 + int(rLo)])[] =
                    wmmaPackHalf2Dev(wmmaFastSiluDev(hippoWmmaGetF32(cv, 0) * invHc),
                                     wmmaFastSiluDev(hippoWmmaGetF32(cv, 1) * invHc))
                  cast[ptr uint32](addr sX[int(lt1) * 64 + int(rLo)])[] =
                    wmmaPackHalf2Dev(wmmaFastSiluDev(hippoWmmaGetF32(cv, 2) * invHc),
                                     wmmaFastSiluDev(hippoWmmaGetF32(cv, 3) * invHc))
                  cast[ptr uint32](addr sX[int(lt0) * 64 + int(rHi)])[] =
                    wmmaPackHalf2Dev(wmmaFastSiluDev(hippoWmmaGetF32(cv, 4) * invHc),
                                     wmmaFastSiluDev(hippoWmmaGetF32(cv, 5) * invHc))
                  cast[ptr uint32](addr sX[int(lt1) * 64 + int(rHi)])[] =
                    wmmaPackHalf2Dev(wmmaFastSiluDev(hippoWmmaGetF32(cv, 6) * invHc),
                                     wmmaFastSiluDev(hippoWmmaGetF32(cv, 7) * invHc))
              stEpF16Tile(c00, warpN * 32'i32, warpM * 32'i32)
              stEpF16Tile(c01, warpN * 32'i32 + 16'i32, warpM * 32'i32)
              stEpF16Tile(c10, warpN * 32'i32, warpM * 32'i32 + 16'i32)
              stEpF16Tile(c11, warpN * 32'i32 + 16'i32, warpM * 32'i32 + 16'i32)
              hippoSyncthreads()
              let cOff = (tid and 7'i32) * 8'i32
              let tOff = tid shr 3'i32
              for p in 0 ..< 4:
                let lt = tOff + cint(p * 32)
                let gt = tokBase + lt
                if gt < seqLen:
                  let sOff = int(lt) * 64 + int(cOff)
                  wmmaStore16BNtDev(addr loDst16[int64(gt) * int64(hcLowRank) + int64(rowBase + cOff)],
                                    cast[ptr uint64](addr sX[sOff])[],
                                    cast[ptr uint64](addr sX[sOff + 4])[])
            else:
              let evenLr = (hcLowRank and 1'i32) == 0'i32
              template stDirLoPair(t, r: cint, v0, v1: cfloat) =
                if t < seqLen:
                  let sv0 = wmmaFastSiluDev(v0 * invHc)
                  let sv1 = wmmaFastSiluDev(v1 * invHc)
                  let ob = int64(t) * int64(hcLowRank)
                  if loFp16Flag != 0'i32:
                    if evenLr and r + 1'i32 < hcLowRank:
                      cast[ptr uint32](addr loDst16[ob + int64(r)])[] = wmmaPackHalf2Dev(sv0, sv1)
                    else:
                      if r < hcLowRank: loDst16[ob + int64(r)] = hippoFloatToHalf(sv0)
                      if r + 1'i32 < hcLowRank: loDst16[ob + int64(r + 1'i32)] = hippoFloatToHalf(sv1)
                  else:
                    if evenLr and r + 1'i32 < hcLowRank:
                      let p = uint64(cast[uint32](sv0)) or (uint64(cast[uint32](sv1)) shl 32'u64)
                      cast[ptr uint64](addr loDst[ob + int64(r)])[] = p
                    else:
                      if r < hcLowRank: loDst[ob + int64(r)] = sv0
                      if r + 1'i32 < hcLowRank: loDst[ob + int64(r + 1'i32)] = sv1
              template stDirLoTile(cv: untyped, tBase, rBase: cint) =
                block:
                  let t0 = tBase + cg
                  let t1 = t0 + 8'i32
                  let rLo = rBase + ct2
                  let rHi = rLo + 8'i32
                  stDirLoPair(t0, rLo, hippoWmmaGetF32(cv, 0), hippoWmmaGetF32(cv, 1))
                  stDirLoPair(t1, rLo, hippoWmmaGetF32(cv, 2), hippoWmmaGetF32(cv, 3))
                  stDirLoPair(t0, rHi, hippoWmmaGetF32(cv, 4), hippoWmmaGetF32(cv, 5))
                  stDirLoPair(t1, rHi, hippoWmmaGetF32(cv, 6), hippoWmmaGetF32(cv, 7))
              stDirLoTile(c00, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32)
              stDirLoTile(c01, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32)
              stDirLoTile(c10, tokBase + warpN * 32'i32, rowBase + warpM * 32'i32 + 16'i32)
              stDirLoTile(c11, tokBase + warpN * 32'i32 + 16'i32, rowBase + warpM * 32'i32 + 16'i32)
        else:
          wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c01)
          let tBase0 = tokBase + warpN * 32'i32 + laneHi
          let tBase1 = tBase0 + 16'i32
          if isInjBlk:
            if wantInject != 0'i32 and warpM == 0'i32 and lane16 < hc:
              for i in 0 ..< 8:
                let ot0 = tBase0 + cint(i * 2)
                if ot0 < seqLen: injDst[ot0 * hc + lane16] = hippoWmmaGetF32(c00, i) * invHc
                let ot1 = tBase1 + cint(i * 2)
                if ot1 < seqLen: injDst[ot1 * hc + lane16] = hippoWmmaGetF32(c01, i) * invHc
          else:
            wmmaFinalizeAcc(c10); wmmaFinalizeAcc(c11)
            let gr0 = rowBase + warpM * 32'i32 + lane16
            let gr1 = gr0 + 16'i32
            for i in 0 ..< 8:
              let ot0 = tBase0 + cint(i * 2)
              if ot0 < seqLen:
                let ob = ot0 * hcLowRank
                if gr0 < hcLowRank:
                  let sv = wmmaFastSiluDev(hippoWmmaGetF32(c00, i) * invHc)
                  if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
                  else: loDst[ob + gr0] = sv
                if gr1 < hcLowRank:
                  let sv = wmmaFastSiluDev(hippoWmmaGetF32(c10, i) * invHc)
                  if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
                  else: loDst[ob + gr1] = sv
              let ot1 = tBase1 + cint(i * 2)
              if ot1 < seqLen:
                let ob = ot1 * hcLowRank
                if gr0 < hcLowRank:
                  let sv = wmmaFastSiluDev(hippoWmmaGetF32(c01, i) * invHc)
                  if loFp16Flag != 0'i32: loDst16[ob + gr0] = hippoFloatToHalf(sv)
                  else: loDst[ob + gr0] = sv
                if gr1 < hcLowRank:
                  let sv = wmmaFastSiluDev(hippoWmmaGetF32(c11, i) * invHc)
                  if loFp16Flag != 0'i32: loDst16[ob + gr1] = hippoFloatToHalf(sv)
                  else: loDst[ob + gr1] = sv

  defineHcDownInj4MBlk128Kernel(hcDownInj4MBlk128Q5KF16Kernel, wmmaLoadTile64Q5KCoal4_256, wmmaLoadTile64Q5KCoal4_256)
  defineHcDownInj4MBlk128Q6KPipeKernel(hcDownInj4MBlk128Q6K_Q4KF16Kernel, true, false)
  defineHcDownInj4MBlk128Q6KPipeKernel(hcDownInj4MBlk128SplitKQ6K_Q4KF16Kernel, true, true)
  defineHcDownInj4MBlk128Q6KPipeKernel(hcDownInj4MBlk128Q6KF16Kernel, false, false)
  defineHcDownInj4MBlk128Q6KPipeKernel(hcDownInj4MBlk128SplitKQ6KF16Kernel, false, true)
  defineHcDownInj4MBlk128Q8_0F16FastKernel(hcDownInj4MBlk128Q8_0F16Kernel, false)
  defineHcDownInj4MBlk128Q8_0F16FastKernel(hcDownInj4MBlk128SplitKQ8_0F16Kernel, true)
  {.pop.}

  proc hcDownInjSplitReduceKernel(
      loOut, injOut, partIn: ptr cfloat,
      hcLowRank, hc, seqLen, kSplits, wantInject, loFp16Flag: cint, invHc: cfloat) {.hippoGlobal.} =
    ## Zero-div block-per-token Split-K reduce, scale by 1/hc, apply SiLU to loOut (FP32 or FP16), and split injOut.
    let tok = cint(blockIdx.x)
    if tok >= seqLen:
      return
    let tid = cint(threadIdx.x)
    let outCols = if wantInject != 0'i32: hcLowRank + hc else: hcLowRank
    let sliceStride = int64(seqLen) * int64(outCols)
    let tokBase = int64(tok) * int64(outCols)
    let p = cast[ptr UncheckedArray[cfloat]](partIn)
    var col = tid
    while col < hcLowRank:
      var sum = 0.0'f32
      var ks = 0'i32
      while ks < kSplits:
        sum = sum + p[int64(ks) * sliceStride + tokBase + int64(col)]
        ks = ks + 1'i32
      let val = sum * invHc
      let sv = val / (1.0'f32 + hippoExpf(-val))
      if loFp16Flag != 0'i32:
        cast[ptr UncheckedArray[uint16]](loOut)[tok * hcLowRank + col] = hippoFloatToHalf(sv)
      else:
        cast[ptr UncheckedArray[cfloat]](loOut)[tok * hcLowRank + col] = sv
      col = col + 256'i32
    if wantInject != 0'i32 and tid < hc:
      var sum = 0.0'f32
      var ks = 0'i32
      let injCol = hcLowRank + tid
      while ks < kSplits:
        sum = sum + p[int64(ks) * sliceStride + tokBase + int64(injCol)]
        ks = ks + 1'i32
      cast[ptr UncheckedArray[cfloat]](injOut)[tok * hc + tid] = sum * invHc

proc gpuHcDownInjectSiluPrefillWmma*(loOut, injectOut, partBuf, xn, wDownData, wInjData: pointer,
                                     qDownType, qInjType: int32,
                                     hcDim, hcLowRank, hc, seqLen, partBufBytes: int,
                                     wantInject, separateInj: bool,
                                     stream: HippoStream, xnIsFp16 = false,
                                     loOutFp16 = false): bool =
  ## Fused WMMA HC down+inject+scale+SiLU for prefill (seqLen >= 16, optional FP16 xn & loOut), reading xn once.
  when HasWmma16:
    let effInjType = if wantInject and separateInj: qInjType else: qDownType
    let mBlocksLo = (hcLowRank + WmmaBm - 1) div WmmaBm
    let canSmallPipe4M = seqLen >= 9 and seqLen <= 32 and ((not wantInject) or mBlocksLo >= hc) and
                         effInjType == GgmlTypeQ4K and qDownType in [GgmlTypeQ4K, GgmlTypeQ6K]
    if not (gpuSupportsSmallWmma16() or (gpuSupportsWmma16() and (seqLen >= PrefillWmmaMinSeq or canSmallPipe4M))):
      return false
    let supported =
      (qDownType == GgmlTypeQ4K and effInjType == GgmlTypeQ4K) or
      (qDownType == GgmlTypeQ5K and effInjType == GgmlTypeQ5K) or
      (qDownType == GgmlTypeQ6K and effInjType in [GgmlTypeQ4K, GgmlTypeQ6K]) or
      (qDownType == GgmlTypeQ8_0 and effInjType == GgmlTypeQ8_0)
    if seqLen < 5 or hcLowRank <= 0 or hcLowRank > 256 or hc <= 0 or hc > 4 or
       hcDim < 256 or (hcDim and 255) != 0 or not supported or partBuf == nil:
      return false
    let outCols = if wantInject: hcLowRank + hc else: hcLowRank
    let canPipe4M = seqLen <= 64 and ((not wantInject) or mBlocksLo >= hc) and
                    effInjType == GgmlTypeQ4K and qDownType in [GgmlTypeQ4K, GgmlTypeQ6K]
    let useBn32 = seqLen >= 128 or (seqLen >= PrefillWmmaMinSeq and not canPipe4M)
    if xnIsFp16 and not useBn32 and not canPipe4M:
      return false
    let tBlks = if useBn32: (seqLen + 31) div 32 else: (seqLen + 15) div 16
    let kTiles = hcDim div 64
    let sliceBytes = seqLen * outCols * sizeof(float32)
    if sliceBytes <= 0 or sliceBytes > partBufBytes:
      return false
    let maxByBuf = partBufBytes div sliceBytes
    let cu = getCachedGpuCuCount()
    # Align grid = tBlks * kSplits to exact full waves (2 waves on 96-CU gfx1100, 4 on 40-CU gfx1151, 1 on small iGPUs).
    # Opt #176: On large-CU CUDA (e.g. 188-SM sm_120), use floor wave alignment (<= 2 waves) so neither pp512 nor pp2048 hits a sparse 3rd tail wave.
    let targetBlocks = if cu >= 64: cu * 2 elif cu >= 16: cu * 4 else: max(1, cu * 2)
    var kSplits =
      if HippoRuntime == "CUDA" and cu >= 64 and useBn32:
        max(1, targetBlocks div tBlks)
      else:
        max(1, (targetBlocks + tBlks - 1) div tBlks)
    let maxSplits = if useBn32: 24 else: 16
    if kSplits > maxSplits:
      kSplits = maxSplits
    if kSplits > kTiles:
      kSplits = kTiles
    if kSplits > maxByBuf:
      kSplits = maxByBuf
    var pp = partBuf; var xp = xn; var wd = wDownData
    var wi = if separateInj: wInjData else: wDownData
    var hd = hcDim.cint; var lr = hcLowRank.cint; var c = hc.cint
    var sl = seqLen.cint; var ksp = kSplits.cint
    var wInjF = if wantInject: 1'i32 else: 0'i32
    var sepF = if separateInj: 1'i32 else: 0'i32
    var lo16F = if loOutFp16: 1'i32 else: 0'i32
    let blk = newDim3(256'u32)
    let mBlocks4 = if wantInject: mBlocksLo + 1 else: mBlocksLo
    let nBlocks128 = (seqLen + 127) div 128
    # Opt #192/#204: Fast 64x128 4B-aligned PipeW+PipeX Swz64 Q8_0 HC Down+Inject (direct when saturated, else Split-K).
    if xnIsFp16 and seqLen >= PrefillWmmaMinSeq and qDownType == GgmlTypeQ8_0 and effInjType == GgmlTypeQ8_0:
      var lp = loOut; var ip = injectOut; var inv = cfloat(1.0 / float(hc))
      let baseGrid4 = mBlocks4 * nBlocks128
      var ks4 =
        if baseGrid4 >= cu or kSplits == 1:
          1
        elif HippoRuntime == "CUDA" and cu >= 64:
          max(1, targetBlocks div baseGrid4)
        else:
          max(1, (targetBlocks + baseGrid4 - 1) div baseGrid4)
      if ks4 > 16: ks4 = 16
      if ks4 > kTiles: ks4 = kTiles
      if ks4 > maxByBuf: ks4 = maxByBuf
      var ksp4 = ks4.cint
      if ks4 == 1:
        let g4 = newDim3(mBlocks4.uint32, nBlocks128.uint32)
        hippoLaunchKernel(hcDownInj4MBlk128Q8_0F16Kernel, gridDim = g4, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF, lo16F, inv))
      else:
        let g4k = newDim3(mBlocks4.uint32, nBlocks128.uint32, ks4.uint32)
        hippoLaunchKernel(hcDownInj4MBlk128SplitKQ8_0F16Kernel, gridDim = g4k, blockDim = blk, stream = stream,
                          args = hippoArgs(pp, ip, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF, lo16F, inv))
        hippoLaunchKernel(hcDownInjSplitReduceKernel, gridDim = newDim3(seqLen.uint32), blockDim = blk,
                          stream = stream, args = hippoArgs(lp, ip, pp, lr, c, sl, ksp4, wInjF, lo16F, inv))
      return true
    # Opt #205: Fast 64x128 Split-K & direct Q4_K / Q6_K+Q4_K / Q6_K HC Down+Inject for seqLen >= 33 (eliminates 4x weight traffic from 1MBlk32/4MBlk16 on 188-SM GPUs).
    if xnIsFp16 and seqLen >= PrefillWmmaMinSeq and
       ((qDownType == GgmlTypeQ4K and effInjType == GgmlTypeQ4K) or
        (qDownType == GgmlTypeQ6K and effInjType in [GgmlTypeQ4K, GgmlTypeQ6K])):
      var lp = loOut; var ip = injectOut; var inv = cfloat(1.0 / float(hc))
      let nSb = hcDim shr 8
      let baseGrid4 = mBlocks4 * nBlocks128
      var ks4: int
      if baseGrid4 >= cu or kSplits == 1:
        ks4 = 1
      elif HippoRuntime == "CUDA" and cu >= 64:
        let rawKs = max(1, (targetBlocks + baseGrid4 div 2) div baseGrid4)
        if nSb == 32:
          ks4 = if rawKs >= 24: 32 elif rawKs >= 12: 16 elif rawKs >= 6: 8 elif rawKs >= 3: 4 elif rawKs >= 2: 2 else: 1
        else:
          ks4 = min(32, rawKs)
      else:
        ks4 = max(1, (targetBlocks + baseGrid4 - 1) div baseGrid4)
        if ks4 > 16: ks4 = 16
      if ks4 > nSb: ks4 = nSb
      if ks4 > maxByBuf: ks4 = maxByBuf
      if ks4 < 1: ks4 = 1
      var ksp4 = ks4.cint
      if ks4 == 1:
        let g4 = newDim3(mBlocks4.uint32, nBlocks128.uint32)
        if qDownType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj4MBlk128Q4KF16Kernel, gridDim = g4, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF, lo16F, inv))
        elif effInjType == GgmlTypeQ4K:
          if cu < 32 and mBlocksLo >= hc:
            hippoLaunchKernel(hcDownInj4MBlk128Q6K_Q4KF16FusedKernel,
                              gridDim = newDim3(mBlocksLo.uint32, nBlocks128.uint32),
                              blockDim = blk, stream = stream,
                              args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
          else:
            hippoLaunchKernel(hcDownInj4MBlk128Q6K_Q4KF16Kernel, gridDim = g4, blockDim = blk, stream = stream,
                              args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF, lo16F, inv))
        else:
          hippoLaunchKernel(hcDownInj4MBlk128Q6KF16Kernel, gridDim = g4, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF, lo16F, inv))
      else:
        let g4k = newDim3(mBlocks4.uint32, nBlocks128.uint32, ks4.uint32)
        if qDownType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj4MBlk128SplitKQ4KF16Kernel, gridDim = g4k, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, ip, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF, lo16F, inv))
        elif effInjType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj4MBlk128SplitKQ6K_Q4KF16Kernel, gridDim = g4k, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, ip, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF, lo16F, inv))
        else:
          hippoLaunchKernel(hcDownInj4MBlk128SplitKQ6KF16Kernel, gridDim = g4k, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, ip, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF, lo16F, inv))
        hippoLaunchKernel(hcDownInjSplitReduceKernel, gridDim = newDim3(seqLen.uint32), blockDim = blk,
                          stream = stream, args = hippoArgs(lp, ip, pp, lr, c, sl, ksp4, wInjF, lo16F, inv))
      return true
    if xnIsFp16 and seqLen >= 256 and (mBlocks4 * nBlocks128 >= cu or kSplits == 1):
      var lp = loOut; var ip = injectOut; var inv = cfloat(1.0 / float(hc))
      let g4 = newDim3(mBlocks4.uint32, nBlocks128.uint32)
      if qDownType == GgmlTypeQ5K:
        hippoLaunchKernel(hcDownInj4MBlk128Q5KF16Kernel, gridDim = g4, blockDim = blk, stream = stream,
                          args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        return true
    if kSplits == 1 and seqLen >= 256:
      var lp = loOut; var ip = injectOut; var inv = cfloat(1.0 / float(hc))
      let g64 = newDim3(uint32((seqLen + 63) div 64))
      if xnIsFp16:
        if qDownType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ4KF16Kernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        elif qDownType == GgmlTypeQ5K:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ5KF16Kernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        elif qDownType == GgmlTypeQ6K and effInjType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ6K_Q4KF16Kernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        elif qDownType == GgmlTypeQ6K:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ6KF16Kernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        else:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ8_0F16Kernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
      else:
        if qDownType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ4KKernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        elif qDownType == GgmlTypeQ5K:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ5KKernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        elif qDownType == GgmlTypeQ6K and effInjType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ6K_Q4KKernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        elif qDownType == GgmlTypeQ6K:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ6KKernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
        else:
          hippoLaunchKernel(hcDownInj1MBlk64DirQ8_0Kernel, gridDim = g64, blockDim = blk, stream = stream,
                            args = hippoArgs(lp, ip, xp, wd, wi, hd, lr, c, sl, wInjF, sepF, lo16F, inv))
      return true
    let grid = newDim3(tBlks.uint32, kSplits.uint32)
    if useBn32:
      if xnIsFp16:
        if qDownType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj1MBlk32Q4KF16Kernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
        elif qDownType == GgmlTypeQ5K:
          hippoLaunchKernel(hcDownInj1MBlk32Q5KF16Kernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
        elif qDownType == GgmlTypeQ6K and effInjType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj1MBlk32Q6K_Q4KF16Kernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
        elif qDownType == GgmlTypeQ6K:
          hippoLaunchKernel(hcDownInj1MBlk32Q6KF16Kernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
        else:
          hippoLaunchKernel(hcDownInj1MBlk32Q8_0F16Kernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
      else:
        if qDownType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj1MBlk32Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
        elif qDownType == GgmlTypeQ5K:
          hippoLaunchKernel(hcDownInj1MBlk32Q5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
        elif qDownType == GgmlTypeQ6K and effInjType == GgmlTypeQ4K:
          hippoLaunchKernel(hcDownInj1MBlk32Q6K_Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
        elif qDownType == GgmlTypeQ6K:
          hippoLaunchKernel(hcDownInj1MBlk32Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
        else:
          hippoLaunchKernel(hcDownInj1MBlk32Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
    else:
      if canPipe4M and seqLen >= 17 and seqLen <= 32:
        let nSb = hcDim shr 8
        var kSplits4 = max(1, (targetBlocks + mBlocksLo - 1) div mBlocksLo)
        if kSplits4 > 16: kSplits4 = 16
        if kSplits4 > nSb: kSplits4 = nSb
        if kSplits4 > maxByBuf: kSplits4 = maxByBuf
        var ksp4 = kSplits4.cint
        let grid4 = newDim3(mBlocks4.uint32, kSplits4.uint32)
        if xnIsFp16:
          if qDownType == GgmlTypeQ4K:
            hippoLaunchKernel(hcDownInj4MBlk32Q4KPipeWF16Kernel, gridDim = grid4, blockDim = blk, stream = stream,
                              args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF))
          else:
            hippoLaunchKernel(hcDownInj4MBlk32Q6K_Q4KPipeWF16Kernel, gridDim = grid4, blockDim = blk, stream = stream,
                              args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF))
        else:
          if qDownType == GgmlTypeQ4K:
            hippoLaunchKernel(hcDownInj4MBlk32Q4KPipeWKernel, gridDim = grid4, blockDim = blk, stream = stream,
                              args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF))
          else:
            hippoLaunchKernel(hcDownInj4MBlk32Q6K_Q4KPipeWKernel, gridDim = grid4, blockDim = blk, stream = stream,
                              args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF))
        var lp = loOut; var ip = injectOut; var inv = cfloat(1.0 / float(hc))
        hippoLaunchKernel(hcDownInjSplitReduceKernel, gridDim = newDim3(seqLen.uint32), blockDim = blk,
                          stream = stream, args = hippoArgs(lp, ip, pp, lr, c, sl, ksp4, wInjF, lo16F, inv))
        return true
      if canPipe4M:
        let nSb = hcDim shr 8
        let totalM = mBlocksLo * tBlks
        let maxKs4 = if HippoRuntime == "CUDA" and cu >= 64 and nSb == 32: 32 else: 16
        var kSplits4 = max(1, (targetBlocks + totalM - 1) div totalM)
        if kSplits4 > maxKs4: kSplits4 = maxKs4
        if kSplits4 > nSb: kSplits4 = nSb
        if kSplits4 > maxByBuf: kSplits4 = maxByBuf
        var ksp4 = kSplits4.cint
        let grid4 = newDim3(mBlocks4.uint32, kSplits4.uint32, tBlks.uint32)
        if xnIsFp16:
          if qDownType == GgmlTypeQ4K:
            hippoLaunchKernel(hcDownInj4MBlk16Q4KPipeWF16Kernel, gridDim = grid4, blockDim = blk, stream = stream,
                              args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF))
          else:
            hippoLaunchKernel(hcDownInj4MBlk16Q6K_Q4KPipeWF16Kernel, gridDim = grid4, blockDim = blk, stream = stream,
                              args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF))
        else:
          if qDownType == GgmlTypeQ4K:
            hippoLaunchKernel(hcDownInj4MBlk16Q4KPipeWKernel, gridDim = grid4, blockDim = blk, stream = stream,
                              args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF))
          else:
            hippoLaunchKernel(hcDownInj4MBlk16Q6K_Q4KPipeWKernel, gridDim = grid4, blockDim = blk, stream = stream,
                              args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp4, wInjF, sepF))
        var lp = loOut; var ip = injectOut; var inv = cfloat(1.0 / float(hc))
        hippoLaunchKernel(hcDownInjSplitReduceKernel, gridDim = newDim3(seqLen.uint32), blockDim = blk,
                          stream = stream, args = hippoArgs(lp, ip, pp, lr, c, sl, ksp4, wInjF, lo16F, inv))
        return true
      if qDownType == GgmlTypeQ4K:
        hippoLaunchKernel(hcDownInj1MBlk16Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
      elif qDownType == GgmlTypeQ5K:
        hippoLaunchKernel(hcDownInj1MBlk16Q5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
      elif qDownType == GgmlTypeQ6K and effInjType == GgmlTypeQ4K:
        hippoLaunchKernel(hcDownInj1MBlk16Q6K_Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
      elif qDownType == GgmlTypeQ6K:
        hippoLaunchKernel(hcDownInj1MBlk16Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
      else:
        hippoLaunchKernel(hcDownInj1MBlk16Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(pp, xp, wd, wi, hd, lr, c, sl, ksp, wInjF, sepF))
    var lp = loOut; var ip = injectOut; var inv = cfloat(1.0 / float(hc))
    hippoLaunchKernel(hcDownInjSplitReduceKernel, gridDim = newDim3(seqLen.uint32), blockDim = blk,
                      stream = stream, args = hippoArgs(lp, ip, pp, lr, c, sl, ksp, wInjF, lo16F, inv))
    return true
  else:
    discard loOut; discard injectOut; discard partBuf; discard xn; discard wDownData; discard wInjData
    discard qDownType; discard qInjType; discard hcDim; discard hcLowRank; discard hc
    discard seqLen; discard partBufBytes; discard wantInject; discard separateInj; discard stream
    discard xnIsFp16; discard loOutFp16
    false
