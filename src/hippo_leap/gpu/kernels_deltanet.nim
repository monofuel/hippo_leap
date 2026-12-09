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
# Fused conv1d + SiLU + optional Z split + QKV split + Q/K per-head L2 norm
# Grid: (2*nKHeads + vDim/headDim [+ vDim/headDim if zOut != nil]), Block: (headDim)
# Eliminates 1-4 launches/layer and all intermediate s1/s2 memory traffic.
# ---------------------------------------------------------------------------

proc conv1dSiluSplitL2NormKernel(convState, qOut, kOut, vOut, zOut, input, convW, snapOut: ptr cfloat,
                                 inStride, nKHeads, headDim, vDim, convK, seqLen: cint,
                                 eps: cfloat) {.hippoGlobal.} =
  ## Fused causal depthwise conv1d + SiLU + Q/K/V/Z split + Q/K L2 norm with VGPR history for convK=4.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[16, cfloat]
  else:
    var sSq {.hippoShared.}: array[256, cfloat]
  let blk = cint(blockIdx.x)
  let d = cint(threadIdx.x)
  let tid = int(d)
  let qDim = nKHeads * headDim
  let convDim = 2'i32 * qDim + vDim
  let convBlocks = 2'i32 * nKHeads + (vDim div headDim)
  let inp = cast[ptr UncheckedArray[cfloat]](input)

  # Optional fused Z copy from [seqLen, convDim + vDim] without extra launch.
  if blk >= convBlocks:
    if zOut != nil:
      let zArr = cast[ptr UncheckedArray[cfloat]](zOut)
      let zCh = (blk - convBlocks) * headDim + d
      var t = 0'i32
      while t < seqLen:
        zArr[t * vDim + zCh] = inp[t * inStride + convDim + zCh]
        t = t + 1'i32
    return

  let ch = blk * headDim + d
  let isQK = blk < 2'i32 * nKHeads
  let st = cast[ptr UncheckedArray[cfloat]](convState)
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
  let qArr = cast[ptr UncheckedArray[cfloat]](qOut)
  let kArr = cast[ptr UncheckedArray[cfloat]](kOut)
  let vArr = cast[ptr UncheckedArray[cfloat]](vOut)
  let wBase = ch * convK
  let histLen = convK - 1'i32
  let stateStride = int64(histLen) * int64(convDim)

  var h0 = 0.0'f32; var h1 = 0.0'f32; var h2 = 0.0'f32
  var w0 = 0.0'f32; var w1 = 0.0'f32; var w2 = 0.0'f32; var w3 = 0.0'f32
  if convK == 4'i32:
    h0 = st[ch]
    h1 = st[convDim + ch]
    h2 = st[2'i32 * convDim + ch]
    w0 = w[wBase]
    w1 = w[wBase + 1'i32]
    w2 = w[wBase + 2'i32]
    w3 = w[wBase + 3'i32]

  var t = 0'i32
  while t < seqLen:
    let xNew = inp[t * inStride + ch]
    var sum = 0.0'f32
    if convK == 4'i32:
      sum = hippoFmaf(h0, w0, hippoFmaf(h1, w1, hippoFmaf(h2, w2, xNew * w3)))
      h0 = h1
      h1 = h2
      h2 = xNew
      if snapOut != nil and t < seqLen - 1'i32:
        let sb = int64(t) * stateStride + int64(ch)
        snap[sb] = h0
        snap[sb + int64(convDim)] = h1
        snap[sb + int64(2'i32 * convDim)] = h2
    else:
      var k = 0'i32
      while k < histLen:
        sum = hippoFmaf(st[k * convDim + ch], w[wBase + k], sum)
        k = k + 1'i32
      sum = hippoFmaf(xNew, w[wBase + histLen], sum)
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

    let val = sum / (1.0'f32 + hippoExpf(-sum))

    if isQK:
      var totalSq = 0.0'f32
      when HippoWarpSize >= 32:
        let nWarps = int(headDim) shr 5
        let slot = int(t and 1'i32) * 8
        let warpId = tid shr 5
        let lane = tid and 31
        let wSum = warpReduceSum(val * val)
        if lane == 0:
          sSq[slot + warpId] = wSum
        hippoSyncthreads()
        var wi = 0
        while wi < nWarps:
          totalSq = totalSq + sSq[slot + wi]
          wi += 1
      else:
        sSq[tid] = val * val
        hippoSyncthreads()
        var i = 0
        while i < int(headDim):
          totalSq = totalSq + sSq[i]
          i += 1
        hippoSyncthreads()
      let normVal = val * hippoRsqrtf(totalSq + eps)
      if blk < nKHeads:
        qArr[t * qDim + blk * headDim + d] = normVal
      else:
        kArr[t * qDim + (blk - nKHeads) * headDim + d] = normVal
    else:
      vArr[t * vDim + (blk - 2'i32 * nKHeads) * headDim + d] = val

    t = t + 1'i32

  if convK == 4'i32:
    st[ch] = h0
    st[convDim + ch] = h1
    st[2'i32 * convDim + ch] = h2

proc gpuConv1dSiluSplitL2Norm*(convState, qOut, kOut, vOut, zOut, input, convW: pointer,
                               inStride, nKHeads, headDim, vDim, convK, seqLen: int,
                               eps: float32, stream: HippoStream,
                               snapOut: pointer = nil) =
  ## Run fused conv1d + SiLU + optional Z split + QKV split + per-head Q/K L2 norm.
  let convBlocks = 2 * nKHeads + (vDim div headDim)
  let totalBlocks = if zOut != nil: convBlocks + (vDim div headDim) else: convBlocks
  let grid = newDim3(totalBlocks.uint32)
  let blk = newDim3(headDim.uint32)
  var stP = convState; var qP = qOut; var kP = kOut; var vP = vOut; var zP = zOut
  var iP = input; var wP = convW; var snP = snapOut
  var ins = inStride.cint; var nkh = nKHeads.cint; var hd = headDim.cint
  var vd = vDim.cint; var ck = convK.cint; var sl = seqLen.cint; var e = eps.cfloat
  hippoLaunchKernel(conv1dSiluSplitL2NormKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(stP, qP, kP, vP, zP, iP, wP, snP, ins, nkh, hd, vd, ck, sl, e))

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

when HippoWarpSize >= 32:
  proc deltaNetGated128RegKernel(
    stateData, qData, kData, vData, gateData, betaData, zData, normW, outData, snapOut: ptr cfloat,
    nKHeads, nVHeads, seqLen: cint,
    qScale, eps: cfloat, useSigmoidFlag: cint
  ) {.hippoGlobal.} =
    ## Register-resident 4-way K-split Gated DeltaNet + RMSNorm for 128x128 heads (512 threads/block).
    ## Loads S once before the token loop and writes S once after (32 scalar VGPRs/thread, zero spills).
    var sQ {.hippoShared.}: array[128, cfloat]
    var sK {.hippoShared.}: array[128, cfloat]
    var sV {.hippoShared.}: array[128, cfloat]
    var sZ {.hippoShared.}: array[128, cfloat]
    var sKv {.hippoShared.}: array[512, cfloat]
    var sOut {.hippoShared.}: array[512, cfloat]
    var sWarp {.hippoShared.}: array[4, cfloat]

    let h = cint(blockIdx.x)
    if h >= nVHeads:
      return
    let tid = cint(threadIdx.x)
    let vIdx = tid and 127'i32
    let kQ = tid shr 7'i32
    let kBase = kQ * 32'i32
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

    let stateBase = int64(h) * 16384'i64
    let stateTotalElems = int64(nVHeads) * 16384'i64
    let qTokStride = nKHeads * 128'i32
    let vTokStride = nVHeads * 128'i32
    let colBase = stateBase + int64(kBase) * 128'i64 + int64(vIdx)
    let nwVal = if kQ == 0'i32: nw[vIdx] else: 0.0'f32

    var
      s0, s1, s2, s3, s4, s5, s6, s7: cfloat
      s8, s9, s10, s11, s12, s13, s14, s15: cfloat
      s16, s17, s18, s19, s20, s21, s22, s23: cfloat
      s24, s25, s26, s27, s28, s29, s30, s31: cfloat

    template forS32(jSym, sSym: untyped, body: untyped) =
      block:
        template doOne(jSym: static[int], sSym: var cfloat) =
          body
        doOne(0, s0); doOne(1, s1); doOne(2, s2); doOne(3, s3)
        doOne(4, s4); doOne(5, s5); doOne(6, s6); doOne(7, s7)
        doOne(8, s8); doOne(9, s9); doOne(10, s10); doOne(11, s11)
        doOne(12, s12); doOne(13, s13); doOne(14, s14); doOne(15, s15)
        doOne(16, s16); doOne(17, s17); doOne(18, s18); doOne(19, s19)
        doOne(20, s20); doOne(21, s21); doOne(22, s22); doOne(23, s23)
        doOne(24, s24); doOne(25, s25); doOne(26, s26); doOne(27, s27)
        doOne(28, s28); doOne(29, s29); doOne(30, s30); doOne(31, s31)

    forS32(j, sv):
      sv = S[colBase + int64(j) * 128'i64]

    var t = 0'i32
    while t < seqLen:
      let qBase = t * qTokStride + kh * 128'i32
      let vBase = t * vTokStride + h * 128'i32
      if kQ == 0'i32:
        sQ[vIdx] = q[qBase + vIdx]
      elif kQ == 1'i32:
        sK[vIdx] = k[qBase + vIdx]
      elif kQ == 2'i32:
        sV[vIdx] = v[vBase + vIdx]
      else:
        sZ[vIdx] = z[vBase + vIdx]
      hippoSyncthreads()

      var kvPart = 0.0'f32
      forS32(j, sv):
        kvPart = hippoFmaf(sv, sK[int(kBase) + j], kvPart)
      sKv[int(tid)] = kvPart
      hippoSyncthreads()

      let decay = hippoExpf(gate[t * nVHeads + h])
      let b = beta[t * nVHeads + h]
      let kvMem = ((sKv[int(vIdx)] + sKv[128 + int(vIdx)]) +
                   (sKv[256 + int(vIdx)] + sKv[384 + int(vIdx)])) * decay
      let delta = b * (sV[int(vIdx)] - kvMem)

      var outPart = 0.0'f32
      forS32(j, sv):
        sv = hippoFmaf(sK[int(kBase) + j], delta, decay * sv)
        outPart = hippoFmaf(sQ[int(kBase) + j], sv, outPart)
      sOut[int(tid)] = outPart

      if snapOut != nil and t < seqLen - 1'i32:
        let snapBase = int64(t) * stateTotalElems + colBase
        forS32(j, sv):
          snap[snapBase + int64(j) * 128'i64] = sv
      hippoSyncthreads()

      var val = 0.0'f32
      var zv = 0.0'f32
      if kQ == 0'i32:
        val = qScale * ((sOut[int(vIdx)] + sOut[128 + int(vIdx)]) +
                        (sOut[256 + int(vIdx)] + sOut[384 + int(vIdx)]))
        zv = sZ[int(vIdx)]
        let wSum = warpReduceSum(val * val)
        if (tid and 31'i32) == 0'i32:
          sWarp[int(tid shr 5'i32)] = wSum
      hippoSyncthreads()

      if kQ == 0'i32:
        let sqSum = (sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])
        let invRms = hippoRsqrtf(sqSum * (1.0'f32 / 128.0'f32) + eps)
        let gVal = if useSigmoidFlag != 0'i32:
          1.0'f32 / (1.0'f32 + hippoExpf(-zv))
        else:
          zv / (1.0'f32 + hippoExpf(-zv))
        o[vBase + vIdx] = val * invRms * nwVal * gVal
      t = t + 1'i32

    forS32(j, sv):
      S[colBase + int64(j) * 128'i64] = sv

proc gpuDeltaNetStepGated*(state, q, k, v, gate, beta, z, normW, output: pointer,
                           nKHeads, nVHeads, headKDim, headVDim, seqLen: int,
                           eps: float32, useSigmoid: bool, stream: HippoStream,
                           snapOut: pointer = nil) =
  ## Run fused DeltaNet recurrence + per-head gated RMSNorm in a single kernel launch.
  let qScale = cfloat(1.0 / math.sqrt(float(headKDim)))
  let grid = newDim3(nVHeads.uint32)
  var sPtr = state; var qPtr = q; var kPtr = k; var vPtr = v
  var gPtr = gate; var bPtr = beta; var zPtr = z; var nwPtr = normW; var oPtr = output
  var snPtr = snapOut
  var nkh = nKHeads.cint; var nvh = nVHeads.cint
  var sl = seqLen.cint; var qs = qScale; var e = eps.cfloat
  var sf = if useSigmoid: 1'i32 else: 0'i32
  when HippoWarpSize >= 32:
    if headKDim == 128 and headVDim == 128:
      hippoLaunchKernel(deltaNetGated128RegKernel, gridDim = grid,
                        blockDim = newDim3(512'u32), stream = stream,
                        args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr, snPtr,
                                         nkh, nvh, sl, qs, e, sf))
      return
  # Fallback for non-128x128 head dimensions or SIMPLE CPU runtime.
  var bSize = 32
  while bSize < headVDim and bSize < GpuBlockSize:
    bSize = bSize shl 1
  let blk = newDim3(bSize.uint32)
  var hkd = headKDim.cint; var hvd = headVDim.cint
  hippoLaunchKernel(deltaNetRecurrentGatedKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr, snPtr,
                                     nkh, nvh, hkd, hvd, sl, qs, e, sf))

# ---------------------------------------------------------------------------
# Multi-slot batched decode kernels (1 token per slot in parallel across blockIdx.y)
# ---------------------------------------------------------------------------

proc conv1dSiluSplitL2NormBatchedKernel(convState, qOut, kOut, vOut, zOut, input, convW: ptr cfloat,
                                        slotArr: ptr cint, convSlotElems: int64,
                                        inStride, nKHeads, headDim, vDim, convK: cint,
                                        eps: cfloat) {.hippoGlobal.} =
  ## Batched fused conv1d + SiLU + optional Z split + QKV split + Q/K L2 norm across independent slots.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[8, cfloat]
  else:
    var sSq {.hippoShared.}: array[256, cfloat]
  let blk = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let d = cint(threadIdx.x)
  let tid = int(d)
  let qDim = nKHeads * headDim
  let convDim = 2'i32 * qDim + vDim
  let convBlocks = 2'i32 * nKHeads + (vDim div headDim)
  let inp = cast[ptr UncheckedArray[cfloat]](input)

  if blk >= convBlocks:
    if zOut != nil:
      let zArr = cast[ptr UncheckedArray[cfloat]](zOut)
      let zCh = (blk - convBlocks) * headDim + d
      zArr[t * vDim + zCh] = inp[t * inStride + convDim + zCh]
    return

  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let st = cast[ptr UncheckedArray[cfloat]](
    addr cast[ptr UncheckedArray[cfloat]](convState)[int64(slot) * convSlotElems])
  let ch = blk * headDim + d
  let isQK = blk < 2'i32 * nKHeads
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let qArr = cast[ptr UncheckedArray[cfloat]](qOut)
  let kArr = cast[ptr UncheckedArray[cfloat]](kOut)
  let vArr = cast[ptr UncheckedArray[cfloat]](vOut)
  let wBase = ch * convK
  let histLen = convK - 1'i32
  let xNew = inp[t * inStride + ch]

  var sum = 0.0'f32
  var k = 0'i32
  while k < histLen:
    sum = hippoFmaf(st[k * convDim + ch], w[wBase + k], sum)
    k = k + 1'i32
  sum = hippoFmaf(xNew, w[wBase + histLen], sum)

  k = 0'i32
  while k < histLen - 1'i32:
    st[k * convDim + ch] = st[(k + 1'i32) * convDim + ch]
    k = k + 1'i32
  if histLen > 0'i32:
    st[(histLen - 1'i32) * convDim + ch] = xNew

  let val = sum / (1.0'f32 + hippoExpf(-sum))
  if isQK:
    var totalSq = 0.0'f32
    when HippoWarpSize >= 32:
      let nWarps = int(headDim) shr 5
      let warpId = tid shr 5
      let lane = tid and 31
      let wSum = warpReduceSum(val * val)
      if lane == 0:
        sSq[warpId] = wSum
      hippoSyncthreads()
      var wi = 0
      while wi < nWarps:
        totalSq = totalSq + sSq[wi]
        wi += 1
    else:
      sSq[tid] = val * val
      hippoSyncthreads()
      var i = 0
      while i < int(headDim):
        totalSq = totalSq + sSq[i]
        i += 1
    let normVal = val * hippoRsqrtf(totalSq + eps)
    if blk < nKHeads:
      qArr[t * qDim + blk * headDim + d] = normVal
    else:
      kArr[t * qDim + (blk - nKHeads) * headDim + d] = normVal
  else:
    vArr[t * vDim + (blk - 2'i32 * nKHeads) * headDim + d] = val

proc gpuConv1dSiluSplitL2NormBatched*(convState, qOut, kOut, vOut, zOut, input, convW, slotBuf: pointer,
                                      convSlotElems: int64,
                                      inStride, nKHeads, headDim, vDim, convK, batchSize: int,
                                      eps: float32, stream: HippoStream) =
  ## Run batched multi-slot fused conv1d + SiLU + optional Z/QKV split + Q/K L2 norm.
  let convBlocks = 2 * nKHeads + (vDim div headDim)
  let totalBlocks = if zOut != nil: convBlocks + (vDim div headDim) else: convBlocks
  let grid = newDim3(totalBlocks.uint32, batchSize.uint32)
  let blk = newDim3(headDim.uint32)
  var stP = convState; var qP = qOut; var kP = kOut; var vP = vOut; var zP = zOut
  var iP = input; var wP = convW; var slP = slotBuf; var cse = convSlotElems
  var ins = inStride.cint; var nkh = nKHeads.cint; var hd = headDim.cint
  var vd = vDim.cint; var ck = convK.cint; var e = eps.cfloat
  hippoLaunchKernel(conv1dSiluSplitL2NormBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(stP, qP, kP, vP, zP, iP, wP, slP, cse, ins, nkh, hd, vd, ck, e))

proc deltaNetRecurrentGatedBatchedKernel(
  stateData, qData, kData, vData, gateData, betaData, zData, normW, outData: ptr cfloat,
  slotArr: ptr cint, recSlotElems: int64,
  nKHeads, nVHeads, headKDim, headVDim: cint,
  qScale, eps: cfloat, useSigmoidFlag: cint
) {.hippoGlobal.} =
  ## Batched fallback Gated DeltaNet recurrence + RMSNorm across independent slots.
  var sQ {.hippoShared.}: array[256, cfloat]
  var sK {.hippoShared.}: array[256, cfloat]
  var sRed {.hippoShared.}: array[256, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = cint(threadIdx.x)
  if h >= nVHeads:
    return
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
  let kh = h mod nKHeads
  let S = cast[ptr UncheckedArray[cfloat]](
    addr cast[ptr UncheckedArray[cfloat]](stateData)[int64(slot) * recSlotElems])
  let q = cast[ptr UncheckedArray[cfloat]](qData)
  let k = cast[ptr UncheckedArray[cfloat]](kData)
  let v = cast[ptr UncheckedArray[cfloat]](vData)
  let gate = cast[ptr UncheckedArray[cfloat]](gateData)
  let beta = cast[ptr UncheckedArray[cfloat]](betaData)
  let z = cast[ptr UncheckedArray[cfloat]](zData)
  let nw = cast[ptr UncheckedArray[cfloat]](normW)
  let o = cast[ptr UncheckedArray[cfloat]](outData)
  let stateBase = int64(h) * int64(headKDim) * int64(headVDim)
  let qTokStride = nKHeads * headKDim
  let vTokStride = nVHeads * headVDim
  let blkThreads = int(blockDim.x)

  let qBase = t * qTokStride + kh * headKDim
  var loadIdx = tid
  while loadIdx < headKDim:
    sQ[loadIdx] = q[qBase + loadIdx]
    sK[loadIdx] = k[qBase + loadIdx]
    loadIdx = loadIdx + cint(blkThreads)
  hippoSyncthreads()

  let decay = hippoExpf(gate[t * nVHeads + h])
  let b = beta[t * nVHeads + h]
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

when HippoWarpSize >= 32:
  proc deltaNetGated128RegBatchedKernel(
    stateData, qData, kData, vData, gateData, betaData, zData, normW, outData: ptr cfloat,
    slotArr: ptr cint, recSlotElems: int64,
    nKHeads, nVHeads: cint,
    qScale, eps: cfloat, useSigmoidFlag: cint
  ) {.hippoGlobal.} =
    ## Batched 4-way K-split register-resident Gated DeltaNet (128x128) across independent slots.
    var sQ {.hippoShared.}: array[128, cfloat]
    var sK {.hippoShared.}: array[128, cfloat]
    var sV {.hippoShared.}: array[128, cfloat]
    var sZ {.hippoShared.}: array[128, cfloat]
    var sKv {.hippoShared.}: array[512, cfloat]
    var sOut {.hippoShared.}: array[512, cfloat]
    var sWarp {.hippoShared.}: array[4, cfloat]

    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    if h >= nVHeads:
      return
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let tid = cint(threadIdx.x)
    let vIdx = tid and 127'i32
    let kQ = tid shr 7'i32
    let kBase = kQ * 32'i32
    let kh = h mod nKHeads

    let S = cast[ptr UncheckedArray[cfloat]](
      addr cast[ptr UncheckedArray[cfloat]](stateData)[int64(slot) * recSlotElems])
    let q = cast[ptr UncheckedArray[cfloat]](qData)
    let k = cast[ptr UncheckedArray[cfloat]](kData)
    let v = cast[ptr UncheckedArray[cfloat]](vData)
    let gate = cast[ptr UncheckedArray[cfloat]](gateData)
    let beta = cast[ptr UncheckedArray[cfloat]](betaData)
    let z = cast[ptr UncheckedArray[cfloat]](zData)
    let nw = cast[ptr UncheckedArray[cfloat]](normW)
    let o = cast[ptr UncheckedArray[cfloat]](outData)

    let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vIdx)
    let qBase = t * nKHeads * 128'i32 + kh * 128'i32
    let vBase = t * nVHeads * 128'i32 + h * 128'i32
    let nwVal = if kQ == 0'i32: nw[vIdx] else: 0.0'f32

    if kQ == 0'i32: sQ[vIdx] = q[qBase + vIdx]
    elif kQ == 1'i32: sK[vIdx] = k[qBase + vIdx]
    elif kQ == 2'i32: sV[vIdx] = v[vBase + vIdx]
    else: sZ[vIdx] = z[vBase + vIdx]

    var
      s0, s1, s2, s3, s4, s5, s6, s7: cfloat
      s8, s9, s10, s11, s12, s13, s14, s15: cfloat
      s16, s17, s18, s19, s20, s21, s22, s23: cfloat
      s24, s25, s26, s27, s28, s29, s30, s31: cfloat

    template forS32(jSym, sSym: untyped, body: untyped) =
      block:
        template doOne(jSym: static[int], sSym: var cfloat) =
          body
        doOne(0, s0); doOne(1, s1); doOne(2, s2); doOne(3, s3)
        doOne(4, s4); doOne(5, s5); doOne(6, s6); doOne(7, s7)
        doOne(8, s8); doOne(9, s9); doOne(10, s10); doOne(11, s11)
        doOne(12, s12); doOne(13, s13); doOne(14, s14); doOne(15, s15)
        doOne(16, s16); doOne(17, s17); doOne(18, s18); doOne(19, s19)
        doOne(20, s20); doOne(21, s21); doOne(22, s22); doOne(23, s23)
        doOne(24, s24); doOne(25, s25); doOne(26, s26); doOne(27, s27)
        doOne(28, s28); doOne(29, s29); doOne(30, s30); doOne(31, s31)

    forS32(j, sv):
      sv = S[colBase + int64(j) * 128'i64]
    hippoSyncthreads()

    var kvPart = 0.0'f32
    forS32(j, sv):
      kvPart = hippoFmaf(sv, sK[int(kBase) + j], kvPart)
    sKv[int(tid)] = kvPart
    hippoSyncthreads()

    let decay = hippoExpf(gate[t * nVHeads + h])
    let b = beta[t * nVHeads + h]
    let kvMem = ((sKv[int(vIdx)] + sKv[128 + int(vIdx)]) +
                 (sKv[256 + int(vIdx)] + sKv[384 + int(vIdx)])) * decay
    let delta = b * (sV[int(vIdx)] - kvMem)

    var outPart = 0.0'f32
    forS32(j, sv):
      sv = hippoFmaf(sK[int(kBase) + j], delta, decay * sv)
      outPart = hippoFmaf(sQ[int(kBase) + j], sv, outPart)
      S[colBase + int64(j) * 128'i64] = sv
    sOut[int(tid)] = outPart
    hippoSyncthreads()

    var val = 0.0'f32
    var zv = 0.0'f32
    if kQ == 0'i32:
      val = qScale * ((sOut[int(vIdx)] + sOut[128 + int(vIdx)]) +
                      (sOut[256 + int(vIdx)] + sOut[384 + int(vIdx)]))
      zv = sZ[int(vIdx)]
      let wSum = warpReduceSum(val * val)
      if (tid and 31'i32) == 0'i32:
        sWarp[int(tid shr 5'i32)] = wSum
    hippoSyncthreads()

    if kQ == 0'i32:
      let sqSum = (sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])
      let invRms = hippoRsqrtf(sqSum * (1.0'f32 / 128.0'f32) + eps)
      let gVal = if useSigmoidFlag != 0'i32:
        1.0'f32 / (1.0'f32 + hippoExpf(-zv))
      else:
        zv / (1.0'f32 + hippoExpf(-zv))
      o[vBase + vIdx] = val * invRms * nwVal * gVal

proc gpuDeltaNetStepGatedBatched*(state, q, k, v, gate, beta, z, normW, output, slotBuf: pointer,
                                  recSlotElems: int64,
                                  nKHeads, nVHeads, headKDim, headVDim, batchSize: int,
                                  eps: float32, useSigmoid: bool, stream: HippoStream) =
  ## Run batched multi-slot fused DeltaNet recurrence + gated RMSNorm in a single launch.
  let qScale = cfloat(1.0 / math.sqrt(float(headKDim)))
  let grid = newDim3(nVHeads.uint32, batchSize.uint32)
  var sPtr = state; var qPtr = q; var kPtr = k; var vPtr = v
  var gPtr = gate; var bPtr = beta; var zPtr = z; var nwPtr = normW; var oPtr = output
  var slPtr = slotBuf; var rse = recSlotElems
  var nkh = nKHeads.cint; var nvh = nVHeads.cint
  var qs = qScale; var e = eps.cfloat
  var sf = if useSigmoid: 1'i32 else: 0'i32
  when HippoWarpSize >= 32:
    if headKDim == 128 and headVDim == 128:
      hippoLaunchKernel(deltaNetGated128RegBatchedKernel, gridDim = grid,
                        blockDim = newDim3(512'u32), stream = stream,
                        args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                         slPtr, rse, nkh, nvh, qs, e, sf))
      return
  var bSize = 32
  while bSize < headVDim and bSize < GpuBlockSize:
    bSize = bSize shl 1
  let blk = newDim3(bSize.uint32)
  var hkd = headKDim.cint; var hvd = headVDim.cint
  hippoLaunchKernel(deltaNetRecurrentGatedBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                     slPtr, rse, nkh, nvh, hkd, hvd, qs, e, sf))
