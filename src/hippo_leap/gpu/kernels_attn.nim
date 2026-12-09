## Pure-Hippo RoPE, FP16 KV cache store, and GQA decode/prefill attention kernels.
## Token-major layout: Q is [seqLen, nHead, headDim], FP16 KV cache is [maxLen, nHeadKv, headDim].
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_attn requires Nim's C++ backend. Build with `nim cpp`.".}

import
  std/math,
  hippo,
  ./[types, kernels_norm]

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
                       kvDim, seqLen: int, stream: HippoStream) =
  ## Append seqLen token K/V vectors as FP16 reading startPos from posBuf (HIP Graph compatible).
  let total = seqLen * kvDim
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var pp = posBuf
  var kd = kvDim.cint; var sl = seqLen.cint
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
                 kvDim, startPos, seqLen: int, stream: HippoStream) =
  ## Append seqLen token K/V vectors as FP16 to the layer KV cache starting at startPos.
  let total = seqLen * kvDim
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc
  var kd = kvDim.cint; var sp = startPos.cint; var sl = seqLen.cint
  hippoLaunchKernel(storeKvKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(kc, vc, ks, vs, kd, sp, sl))

# ---------------------------------------------------------------------------
# Fused Q-prep (optional DeinterleaveQGate + optional RMSNorm + RoPE) and
# Fused KV-prep (optional K RMSNorm + K RoPE + FP16 K/V cache store).
# Cuts 4 kernel launches and 6 intermediate global round-trips per attention layer.
# ---------------------------------------------------------------------------

template ropeElemFromShared(sBuf: untyped, d, ropeDim: cint,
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

template headRmsNormAndRopeBody(qValExpr: cfloat, normWPtr: ptr cfloat,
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
                            eps, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## Fused DeinterleaveQGate (optional) + Q RMSNorm (optional) + RoPE for headDim <= 256.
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

proc gpuPrepQGateRmsRope*(qOut, gateOut, srcIn, normW: pointer,
                          nHeads, headDim, ropeDim, startPos, seqLen: int,
                          hasQGate: bool, eps, freqBase: float32, neox: bool,
                          stream: HippoStream) =
  ## Fused optional DeinterleaveQGate + optional Q RMSNorm + RoPE (requires headDim <= 256).
  let grid = newDim3(nHeads.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qp = qOut; var gp = gateOut; var sp = srcIn; var nw = normW
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var stp = startPos.cint; var hqg = (if hasQGate: 1'i32 else: 0'i32)
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(prepQGateRmsRopeKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(qp, gp, sp, nw, nh, hd, rd, stp, hqg, e, fb, nf))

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
                            stream: HippoStream) =
  ## Fused optional K RMSNorm + K RoPE + FP16 K/V cache store (requires headDim <= 256).
  let grid = newDim3(nHeadKv.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var nw = kNormW
  var nhk = nHeadKv.cint; var hd = headDim.cint; var rd = ropeDim.cint; var stp = startPos.cint
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(prepKvRmsRopeStoreKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(kc, vc, ks, vs, nw, nhk, hd, rd, stp, e, fb, nf))

proc gpuPrepKvRmsRopeStoreDevPos*(kCache, vCache, kSrc, vSrc, kNormW, posBuf: pointer,
                                  nHeadKv, headDim, ropeDim, seqLen: int,
                                  eps, freqBase: float32, neox: bool,
                                  stream: HippoStream) =
  ## Graph-captureable fused optional K RMSNorm + K RoPE + FP16 K/V cache store.
  let grid = newDim3(nHeadKv.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var nw = kNormW; var pb = posBuf
  var nhk = nHeadKv.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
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

const
  AttnFlashMaxHeadDim* = 256
  AttnSplitMaxSeq* = 8
  AttnSplitMaxK* = 8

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

  proc attentionSplitCombineKernel*(dst, partAcc, partMax, partSum: ptr cfloat,
                                    nHead, headDim, nSplits: cint) {.hippoGlobal.} =
    ## Split-K Flash-Decoding phase 2: merge nSplits partial online-softmax states per (h, t).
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
    outArr[(t * nHead + h) * headDim + d] = if totalSum > 0.0'f32: totalAcc / totalSum else: 0.0'f32

proc gpuAttentionDevPos*(dst, q, kCache, vCache, posBuf: pointer,
                         nHead, nHeadKv, headDim, seqLen: int,
                         stream: HippoStream,
                         partAcc: pointer = nil, partMax: pointer = nil, partSum: pointer = nil) =
  ## Run causal GQA attention over FP16 KV cache reading startPos from device posBuf.
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache; var pPtr = posBuf
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var sc = cfloat(1.0 / math.sqrt(float(headDim)))
  when HippoWarpSize >= 32:
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and seqLen <= AttnSplitMaxSeq:
        var nsp = (if seqLen == 1: 8'i32 else: 4'i32)
        var pa = partAcc; var pm = partMax; var ps = partSum
        hippoLaunchKernel(attentionCausalPosSplitKernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, nsp, sc))
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, nh, hd, nsp))
        return
      hippoLaunchKernel(attentionCausalPos8WarpKernel,
                        gridDim = newDim3(nHead.uint32, seqLen.uint32),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, sc))
      return
  let grid = newDim3(nHead.uint32, seqLen.uint32)
  hippoLaunchKernel(attentionCausalPosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, sc))

proc gpuAttention*(dst, q, kCache, vCache: pointer,
                   nHead, nHeadKv, headDim, startPos, seqLen: int,
                   stream: HippoStream,
                   partAcc: pointer = nil, partMax: pointer = nil, partSum: pointer = nil) =
  ## Run causal online-softmax GQA attention over FP16 KV cache for seqLen query tokens.
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var sp = startPos.cint
  var sc = cfloat(1.0 / math.sqrt(float(headDim)))
  when HippoWarpSize >= 32:
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and
         seqLen <= AttnSplitMaxSeq and (startPos + seqLen) >= 64:
        var nsp = (if seqLen == 1: 8'i32 else: 4'i32)
        var pa = partAcc; var pm = partMax; var ps = partSum
        hippoLaunchKernel(attentionCausalSplitKernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32, nsp.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, nsp, sc))
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = newDim3(nHead.uint32, seqLen.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, nh, hd, nsp))
        return
      hippoLaunchKernel(attentionCausal8WarpKernel,
                        gridDim = newDim3(nHead.uint32, seqLen.uint32),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, sc))
      return
  let grid = newDim3(nHead.uint32, seqLen.uint32)
  hippoLaunchKernel(attentionCausalKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, sc))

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
                                   stream: HippoStream) =
  ## Batched fused K RMSNorm + RoPE + FP16 KV cache store across independent slots.
  let grid = newDim3(nHeadKv.uint32, batchSize.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var nw = kNormW
  var pb = posBuf; var sb = slotBuf
  var nhk = nHeadKv.cint; var hd = headDim.cint; var rd = ropeDim.cint; var mcl = maxContextLen.cint
  var e = eps.cfloat; var fb = freqBase.cfloat; var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(prepKvRmsRopeStoreBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(kc, vc, ks, vs, nw, pb, sb, nhk, hd, rd, mcl, e, fb, nf))

proc gpuAttentionBatched*(dst, q, kCache, vCache, posBuf, slotBuf: pointer,
                          nHead, nHeadKv, headDim, maxContextLen, batchSize: int,
                          stream: HippoStream,
                          partAcc: pointer = nil, partMax: pointer = nil, partSum: pointer = nil) =
  ## Batched multi-slot GQA decode attention over FP16 KV caches with per-item posBuf[t] and slotBuf[t].
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache
  var pPtr = posBuf; var sPtr = slotBuf
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint; var mcl = maxContextLen.cint
  var sc = cfloat(1.0 / math.sqrt(float(headDim)))
  when HippoWarpSize >= 32:
    if headDim <= AttnFlashMaxHeadDim and (headDim and 3) == 0:
      if partAcc != nil and partMax != nil and partSum != nil and batchSize <= AttnSplitMaxSeq:
        var nsp = (if batchSize == 1: 8'i32 else: 4'i32)
        var pa = partAcc; var pm = partMax; var ps = partSum
        hippoLaunchKernel(attentionBatchedSplitKernel,
                          gridDim = newDim3(nHead.uint32, batchSize.uint32, nsp.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(pa, pm, ps, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, mcl, nsp, sc))
        hippoLaunchKernel(attentionSplitCombineKernel,
                          gridDim = newDim3(nHead.uint32, batchSize.uint32),
                          blockDim = blk, stream = stream,
                          args = hippoArgs(dPtr, pa, pm, ps, nh, hd, nsp))
        return
      hippoLaunchKernel(attentionBatched8WarpKernel,
                        gridDim = newDim3(nHead.uint32, batchSize.uint32),
                        blockDim = blk, stream = stream,
                        args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, mcl, sc))
      return
  hippoLaunchKernel(attentionBatchedFallbackKernel,
                    gridDim = newDim3(nHead.uint32, batchSize.uint32),
                    blockDim = blk, stream = stream,
                    args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, sPtr, nh, nhk, hd, mcl, sc))
