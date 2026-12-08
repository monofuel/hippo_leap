## Pure-Hippo Gated DeltaNet kernels (Qwen3.5, Qwen3.6, and Qwen4 recurrent layers).
## Handles causal depthwise conv1d + SiLU, alpha/beta gate computation, and
## Delta Rule recurrent state updates without redundant head-expansion buffers.
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_deltanet requires Nim's C++ backend. Build with `nim cpp`.".}

import
  std/math,
  hippo,
  ./types

# ---------------------------------------------------------------------------
# Causal depthwise conv1d + SiLU over seqLen tokens (updates convState in-place)
# convState layout: [(convK - 1), convDim] holding the previous (convK - 1) inputs.
# convW layout: [convDim, convK] (row-major per channel, matching GGUF ne=[convK, convDim]).
# input/output layout: [seqLen, convDim] (token-major).
# ---------------------------------------------------------------------------

proc conv1dSiluKernel(convState, output, input, convW, snapOut: ptr cfloat,
                      convDim, convK, seqLen: cint) {.hippoGlobal.} =
  let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if ch >= convDim:
    return
  let st = cast[ptr UncheckedArray[cfloat]](convState)
  let inp = cast[ptr UncheckedArray[cfloat]](input)
  let outp = cast[ptr UncheckedArray[cfloat]](output)
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
  let wBase = ch * convK
  let histLen = convK - 1'i32
  let stateStride = int64(histLen) * int64(convDim)

  var t = 0'i32
  while t < seqLen:
    let xNew = inp[t * convDim + ch]
    var sum = 0.0'f32
    var k = 0'i32
    while k < histLen:
      sum = hippoFmaf(st[k * convDim + ch], w[wBase + k], sum)
      k = k + 1'i32
    sum = hippoFmaf(xNew, w[wBase + histLen], sum)
    outp[t * convDim + ch] = sum / (1.0'f32 + hippoExpf(-sum))
    # Shift history left by 1 and append xNew.
    k = 0'i32
    while k < histLen - 1'i32:
      st[k * convDim + ch] = st[(k + 1'i32) * convDim + ch]
      k = k + 1'i32
    if histLen > 0'i32:
      st[(histLen - 1'i32) * convDim + ch] = xNew
    if snapOut != nil and t < seqLen - 1'i32:
      let snapBase = int64(t) * stateStride
      k = 0'i32
      while k < histLen:
        snap[snapBase + int64(k) * int64(convDim) + int64(ch)] = st[k * convDim + ch]
        k = k + 1'i32
    t = t + 1'i32

proc gpuConv1dSilu*(convState, output, input, convW: pointer,
                    convDim, convK, seqLen: int, stream: HippoStream,
                    snapOut: pointer = nil) =
  ## Run causal depthwise conv1d + SiLU across seqLen tokens and update convState.
  let grid = newDim3(((convDim + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var stPtr = convState; var oPtr = output; var iPtr = input; var wPtr = convW
  var snPtr = snapOut
  var cd = convDim.cint; var ck = convK.cint; var sl = seqLen.cint
  hippoLaunchKernel(conv1dSiluKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(stPtr, oPtr, iPtr, wPtr, snPtr, cd, ck, sl))

# ---------------------------------------------------------------------------
# DeltaNet decay gate + beta damping computation
# gate[t, h] = softplus(alpha[t, h] + dtBias[h]) * A[h]
# beta[t, h] = sigmoid(betaRaw[t, h])
# ---------------------------------------------------------------------------

proc deltaNetGateKernel(gateOut, betaOut, alphaData, dtBiasData, aData, betaRawData: ptr cfloat,
                        nHeads, seqLen: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nHeads * seqLen
  if idx >= total:
    return
  let h = idx mod nHeads
  let alpha = cast[ptr UncheckedArray[cfloat]](alphaData)[idx]
  let dtBias = cast[ptr UncheckedArray[cfloat]](dtBiasData)[h]
  let a = cast[ptr UncheckedArray[cfloat]](aData)[h]
  let betaRaw = cast[ptr UncheckedArray[cfloat]](betaRawData)[idx]
  let x = alpha + dtBias
  let sp = if x > 20.0'f32: x else: hippoLog(1.0'f32 + hippoExpf(x))
  cast[ptr UncheckedArray[cfloat]](gateOut)[idx] = a * sp
  cast[ptr UncheckedArray[cfloat]](betaOut)[idx] = 1.0'f32 / (1.0'f32 + hippoExpf(-betaRaw))

proc gpuDeltaNetGate*(gateOut, betaOut, alpha, dtBias, a, betaRaw: pointer,
                      nHeads, seqLen: int, stream: HippoStream) =
  ## Compute per-token, per-head DeltaNet decay gate and sigmoid beta.
  let total = nHeads * seqLen
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var goPtr = gateOut; var boPtr = betaOut
  var alPtr = alpha; var dtPtr = dtBias; var aPtr = a; var brPtr = betaRaw
  var nh = nHeads.cint; var sl = seqLen.cint
  hippoLaunchKernel(deltaNetGateKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(goPtr, boPtr, alPtr, dtPtr, aPtr, brPtr, nh, sl))

# ---------------------------------------------------------------------------
# Split fused [Q, K, V] from conv output into separate Q, K, V buffers (or in-place L2 norm)
# convOut layout: [seqLen, qDim + kDim + vDim] where qDim = kDim = nKHeads * headDim.
# ---------------------------------------------------------------------------

proc splitConvQkvKernel(qOut, kOut, vOut, convOut: ptr cfloat,
                        qDim, vDim, seqLen: cint) {.hippoGlobal.} =
  let totalPerTok = 2'i32 * qDim + vDim
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * totalPerTok
  if idx >= total:
    return
  let t = idx div totalPerTok
  let c = idx mod totalPerTok
  let val = cast[ptr UncheckedArray[cfloat]](convOut)[idx]
  if c < qDim:
    cast[ptr UncheckedArray[cfloat]](qOut)[t * qDim + c] = val
  elif c < 2'i32 * qDim:
    cast[ptr UncheckedArray[cfloat]](kOut)[t * qDim + (c - qDim)] = val
  else:
    cast[ptr UncheckedArray[cfloat]](vOut)[t * vDim + (c - 2'i32 * qDim)] = val

proc gpuSplitConvQkv*(qOut, kOut, vOut, convOut: pointer,
                      qDim, vDim, seqLen: int, stream: HippoStream) =
  ## De-interleave token-major conv1d output [seqLen, 2*qDim + vDim] into Q, K, V.
  let total = seqLen * (2 * qDim + vDim)
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qp = qOut; var kp = kOut; var vp = vOut; var cp = convOut
  var qd = qDim.cint; var vd = vDim.cint; var sl = seqLen.cint
  hippoLaunchKernel(splitConvQkvKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(qp, kp, vp, cp, qd, vd, sl))

# ---------------------------------------------------------------------------
# Gated DeltaNet recurrent update (handles seqLen >= 1 and nKHeads -> nVHeads modulo)
# State layout: [nVHeads, headKDim, headVDim] (k-major so adjacent vIdx threads
# coalesce 100% unit-stride across headVDim = 128 floats = 4x 128-byte cache lines!).
# Caches q[0..<headKDim] and k[0..<headKDim] in shared memory and writes S ONCE.
# ---------------------------------------------------------------------------

proc deltaNetRecurrentKernel(
  stateData, qData, kData, vData, gateData, betaData, outData, snapOut: ptr cfloat,
  nKHeads, nVHeads, headKDim, headVDim, seqLen: cint,
  qScale: cfloat
) {.hippoGlobal.} =
  var sQ {.hippoShared.}: array[256, cfloat]
  var sK {.hippoShared.}: array[256, cfloat]
  let h = cint(blockIdx.x)
  let tid = cint(threadIdx.x)
  if h >= nVHeads:
    return
  let kh = h mod nKHeads
  let S = cast[ptr UncheckedArray[cfloat]](stateData)
  let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
  let q = cast[ptr UncheckedArray[cfloat]](qData)
  let k = cast[ptr UncheckedArray[cfloat]](kData)
  let v = cast[ptr UncheckedArray[cfloat]](vData)
  let gate = cast[ptr UncheckedArray[cfloat]](gateData)
  let beta = cast[ptr UncheckedArray[cfloat]](betaData)
  let o = cast[ptr UncheckedArray[cfloat]](outData)
  let stateBase = int64(h) * int64(headKDim) * int64(headVDim)
  let stateTotalElems = int64(nVHeads) * int64(headKDim) * int64(headVDim)
  let qTokStride = nKHeads * headKDim
  let vTokStride = nVHeads * headVDim

  var t = 0'i32
  while t < seqLen:
    let qBase = t * qTokStride + kh * headKDim
    var loadIdx = tid
    while loadIdx < headKDim:
      sQ[loadIdx] = q[qBase + loadIdx]
      sK[loadIdx] = k[qBase + loadIdx]
      loadIdx = loadIdx + cint(blockDim.x)
    hippoSyncthreads()

    let decay = hippoExpf(gate[t * nVHeads + h])
    let b = beta[t * nVHeads + h]
    let saveSnap = snapOut != nil and t < seqLen - 1'i32
    let snapBase = int64(t) * stateTotalElems

    var vIdx = tid
    while vIdx < headVDim:
      let vVal = v[t * vTokStride + h * headVDim + vIdx]
      var kvMem = 0.0'f32
      var kIdx = 0'i32
      while kIdx < headKDim:
        let sVal = S[stateBase + int64(kIdx) * int64(headVDim) + int64(vIdx)]
        kvMem = hippoFmaf(sVal, sK[kIdx], kvMem)
        kIdx = kIdx + 1'i32
      kvMem = kvMem * decay

      let delta = b * (vVal - kvMem)
      var outVal = 0.0'f32
      kIdx = 0'i32
      while kIdx < headKDim:
        let off = stateBase + int64(kIdx) * int64(headVDim) + int64(vIdx)
        let newS = hippoFmaf(sK[kIdx], delta, decay * S[off])
        S[off] = newS
        if saveSnap:
          snap[snapBase + off] = newS
        outVal = hippoFmaf(sQ[kIdx], newS, outVal)
        kIdx = kIdx + 1'i32

      o[t * vTokStride + h * headVDim + vIdx] = qScale * outVal
      vIdx = vIdx + cint(blockDim.x)
    hippoSyncthreads()
    t = t + 1'i32

proc gpuDeltaNetStep*(state, q, k, v, gate, beta, output: pointer,
                      nKHeads, nVHeads, headKDim, headVDim, seqLen: int,
                      stream: HippoStream, snapOut: pointer = nil) =
  ## Run Gated DeltaNet recurrence across seqLen tokens, updating recurrent state in-place.
  let qScale = cfloat(1.0 / math.sqrt(float(headKDim)))
  let grid = newDim3(nVHeads.uint32)
  let blk = newDim3(min(headVDim, GpuBlockSize).uint32)
  var sPtr = state; var qPtr = q; var kPtr = k; var vPtr = v
  var gPtr = gate; var bPtr = beta; var oPtr = output; var snPtr = snapOut
  var nkh = nKHeads.cint; var nvh = nVHeads.cint
  var hkd = headKDim.cint; var hvd = headVDim.cint
  var sl = seqLen.cint; var qs = qScale
  hippoLaunchKernel(deltaNetRecurrentKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, oPtr, snPtr,
                                     nkh, nvh, hkd, hvd, sl, qs))

proc deltaNetRecurrentGatedKernel(
  stateData, qData, kData, vData, gateData, betaData, zData, normW, outData, snapOut: ptr cfloat,
  nKHeads, nVHeads, headKDim, headVDim, seqLen: cint,
  qScale, eps: cfloat, useSigmoidFlag: cint
) {.hippoGlobal.} =
  ## Fused Gated DeltaNet recurrence + per-head gated RMSNorm (eliminates 30 barriers/tok).
  var sQ {.hippoShared.}: array[256, cfloat]
  var sK {.hippoShared.}: array[256, cfloat]
  var sRed {.hippoShared.}: array[256, cfloat]
  let h = cint(blockIdx.x)
  let tid = cint(threadIdx.x)
  if h >= nVHeads:
    return
  let kh = h mod nKHeads
  let S = cast[ptr UncheckedArray[cfloat]](stateData)
  let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
  let q = cast[ptr UncheckedArray[cfloat]](qData)
  let k = cast[ptr UncheckedArray[cfloat]](kData)
  let v = cast[ptr UncheckedArray[cfloat]](vData)
  let gate = cast[ptr UncheckedArray[cfloat]](gateData)
  let beta = cast[ptr UncheckedArray[cfloat]](betaData)
  let z = cast[ptr UncheckedArray[cfloat]](zData)
  let nw = cast[ptr UncheckedArray[cfloat]](normW)
  let o = cast[ptr UncheckedArray[cfloat]](outData)
  let stateBase = int64(h) * int64(headKDim) * int64(headVDim)
  let stateTotalElems = int64(nVHeads) * int64(headKDim) * int64(headVDim)
  let qTokStride = nKHeads * headKDim
  let vTokStride = nVHeads * headVDim
  let blkThreads = int(blockDim.x)

  var t = 0'i32
  while t < seqLen:
    let qBase = t * qTokStride + kh * headKDim
    var loadIdx = tid
    while loadIdx < headKDim:
      sQ[loadIdx] = q[qBase + loadIdx]
      sK[loadIdx] = k[qBase + loadIdx]
      loadIdx = loadIdx + cint(blkThreads)
    hippoSyncthreads()

    let decay = hippoExpf(gate[t * nVHeads + h])
    let b = beta[t * nVHeads + h]
    let saveSnap = snapOut != nil and t < seqLen - 1'i32
    let snapBase = int64(t) * stateTotalElems

    # headVDim <= 256 (128 on Qwen3.5/3.6/4) -> 1 element per thread!
    var val = 0.0'f32
    if tid < headVDim:
      let vVal = v[t * vTokStride + h * headVDim + tid]
      var kvMem = 0.0'f32
      var kIdx = 0'i32
      while kIdx < headKDim:
        let sVal = S[stateBase + int64(kIdx) * int64(headVDim) + int64(tid)]
        kvMem = hippoFmaf(sVal, sK[kIdx], kvMem)
        kIdx = kIdx + 1'i32
      kvMem = kvMem * decay

      let delta = b * (vVal - kvMem)
      var outVal = 0.0'f32
      kIdx = 0'i32
      while kIdx < headKDim:
        let off = stateBase + int64(kIdx) * int64(headVDim) + int64(tid)
        let newS = hippoFmaf(sK[kIdx], delta, decay * S[off])
        S[off] = newS
        if saveSnap:
          snap[snapBase + off] = newS
        outVal = hippoFmaf(sQ[kIdx], newS, outVal)
        kIdx = kIdx + 1'i32
      val = qScale * outVal
      sRed[int(tid)] = val * val
    else:
      sRed[int(tid)] = 0.0'f32
    hippoSyncthreads()

    var stride = blkThreads shr 1
    while stride > 0:
      if int(tid) < stride:
        sRed[int(tid)] = sRed[int(tid)] + sRed[int(tid) + stride]
      hippoSyncthreads()
      stride = stride shr 1

    if tid < headVDim:
      let invRms = hippoRsqrtf(sRed[0] / cfloat(headVDim) + eps)
      let zv = z[t * vTokStride + h * headVDim + tid]
      let gVal = if useSigmoidFlag != 0'i32:
        1.0'f32 / (1.0'f32 + hippoExpf(-zv))
      else:
        zv / (1.0'f32 + hippoExpf(-zv))
      o[t * vTokStride + h * headVDim + tid] = val * invRms * nw[tid] * gVal
    hippoSyncthreads()
    t = t + 1'i32

proc gpuDeltaNetStepGated*(state, q, k, v, gate, beta, z, normW, output: pointer,
                           nKHeads, nVHeads, headKDim, headVDim, seqLen: int,
                           eps: float32, useSigmoid: bool, stream: HippoStream,
                           snapOut: pointer = nil) =
  ## Run fused DeltaNet recurrence + per-head gated RMSNorm in a single kernel launch.
  let qScale = cfloat(1.0 / math.sqrt(float(headKDim)))
  let grid = newDim3(nVHeads.uint32)
  # Round blockDim up to power of two >= headVDim for exact shared reduction.
  var bSize = 32
  while bSize < headVDim and bSize < GpuBlockSize:
    bSize = bSize shl 1
  let blk = newDim3(bSize.uint32)
  var sPtr = state; var qPtr = q; var kPtr = k; var vPtr = v
  var gPtr = gate; var bPtr = beta; var zPtr = z; var nwPtr = normW; var oPtr = output
  var snPtr = snapOut
  var nkh = nKHeads.cint; var nvh = nVHeads.cint
  var hkd = headKDim.cint; var hvd = headVDim.cint
  var sl = seqLen.cint; var qs = qScale; var e = eps.cfloat
  var sf = if useSigmoid: 1'i32 else: 0'i32
  hippoLaunchKernel(deltaNetRecurrentGatedKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr, snPtr,
                                     nkh, nvh, hkd, hvd, sl, qs, e, sf))
