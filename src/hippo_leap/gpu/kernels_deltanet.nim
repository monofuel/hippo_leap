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
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr w[wBase], w0, w1, w2, w3)
    else:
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

when HippoWarpSize >= 32:
  proc conv1dSiluSplitL2NormPrefill4Kernel(
      convState, qOut, kOut, vOut, zOut, input, convW: ptr cfloat,
      inStride, nKHeads, headDim, vDim, seqLen: cint,
      eps: cfloat) {.hippoGlobal.} =
    ## Token-parallel causal convK=4 depthwise conv1d + SiLU + Q/K/V/Z split + Q/K L2 norm for prefill.
    ## Grid: (totalBlocks, (seqLen + 3) div 4), Block: headDim threads.
    var sSq {.hippoShared.}: array[16, cfloat]
    let blk = cint(blockIdx.x)
    let tBase = cint(blockIdx.y) * 4'i32
    let d = cint(threadIdx.x)
    let qDim = nKHeads * headDim
    let convDim = 2'i32 * qDim + vDim
    let convBlocks = 2'i32 * nKHeads + (vDim div headDim)
    let inp = cast[ptr UncheckedArray[cfloat]](input)

    if blk >= convBlocks:
      if zOut != nil:
        let zArr = cast[ptr UncheckedArray[cfloat]](zOut)
        let zCh = (blk - convBlocks) * headDim + d
        var ti = 0'i32
        while ti < 4'i32:
          let t = tBase + ti
          if t < seqLen:
            zArr[t * vDim + zCh] = inp[t * inStride + convDim + zCh]
          ti = ti + 1'i32
      return

    let ch = blk * headDim + d
    let isQK = blk < 2'i32 * nKHeads
    let st = cast[ptr UncheckedArray[cfloat]](convState)
    let w = cast[ptr UncheckedArray[cfloat]](convW)
    let qArr = cast[ptr UncheckedArray[cfloat]](qOut)
    let kArr = cast[ptr UncheckedArray[cfloat]](kOut)
    let vArr = cast[ptr UncheckedArray[cfloat]](vOut)

    let wBase = ch * 4'i32
    var w0, w1, w2, w3: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr w[wBase], w0, w1, w2, w3)
    else:
      w0 = w[wBase]; w1 = w[wBase + 1'i32]; w2 = w[wBase + 2'i32]; w3 = w[wBase + 3'i32]

    template loadHist(tIdx: cint): cfloat =
      if tIdx < 0'i32: st[(tIdx + 3'i32) * convDim + ch]
      else: inp[tIdx * inStride + ch]

    var h0 = loadHist(tBase - 3'i32)
    var h1 = loadHist(tBase - 2'i32)
    var h2 = loadHist(tBase - 1'i32)

    let nWarps = headDim shr 5'i32
    let warpId = d shr 5'i32
    let lane = d and 31'i32

    var ti = 0'i32
    while ti < 4'i32:
      let t = tBase + ti
      if t >= seqLen:
        break
      let xNew = inp[t * inStride + ch]
      let sum = hippoFmaf(h0, w0, hippoFmaf(h1, w1, hippoFmaf(h2, w2, xNew * w3)))
      h0 = h1; h1 = h2; h2 = xNew
      let val = sum / (1.0'f32 + hippoExpf(-sum))
      if isQK:
        let slot = (ti and 1'i32) * 8'i32
        let wSum = warpReduceSum(val * val)
        if lane == 0'i32:
          sSq[slot + warpId] = wSum
        hippoSyncthreads()
        var totalSq = 0.0'f32
        var wi = 0'i32
        while wi < nWarps:
          totalSq = totalSq + sSq[slot + wi]
          wi = wi + 1'i32
        let normVal = val * hippoRsqrtf(totalSq + eps)
        if blk < nKHeads:
          qArr[t * qDim + blk * headDim + d] = normVal
        else:
          kArr[t * qDim + (blk - nKHeads) * headDim + d] = normVal
      else:
        vArr[t * vDim + (blk - 2'i32 * nKHeads) * headDim + d] = val
      ti = ti + 1'i32

  proc conv1dUpdateState4Kernel(convState, input: ptr cfloat, inStride, convDim, seqLen: cint) {.hippoGlobal.} =
    ## Copy the final 3 tokens of input into convState after token-parallel convK=4 prefill.
    let ch = cint(blockIdx.x) * 256'i32 + cint(threadIdx.x)
    if ch >= convDim:
      return
    let st = cast[ptr UncheckedArray[cfloat]](convState)
    let inp = cast[ptr UncheckedArray[cfloat]](input)
    st[ch] = inp[(seqLen - 3'i32) * inStride + ch]
    st[convDim + ch] = inp[(seqLen - 2'i32) * inStride + ch]
    st[2'i32 * convDim + ch] = inp[(seqLen - 1'i32) * inStride + ch]

proc gpuConv1dSiluSplitL2Norm*(convState, qOut, kOut, vOut, zOut, input, convW: pointer,
                               inStride, nKHeads, headDim, vDim, convK, seqLen: int,
                               eps: float32, stream: HippoStream,
                               snapOut: pointer = nil) =
  ## Run fused conv1d + SiLU + optional Z split + QKV split + per-head Q/K L2 norm.
  let convBlocks = 2 * nKHeads + (vDim div headDim)
  let totalBlocks = if zOut != nil: convBlocks + (vDim div headDim) else: convBlocks
  var stP = convState; var qP = qOut; var kP = kOut; var vP = vOut; var zP = zOut
  var iP = input; var wP = convW; var snP = snapOut
  var ins = inStride.cint; var nkh = nKHeads.cint; var hd = headDim.cint
  var vd = vDim.cint; var ck = convK.cint; var sl = seqLen.cint; var e = eps.cfloat
  when HippoWarpSize >= 32:
    if convK == 4 and seqLen >= 16 and snapOut == nil and headDim <= 256 and (headDim and 31) == 0:
      let gridP = newDim3(totalBlocks.uint32, ((seqLen + 3) div 4).uint32)
      let blkP = newDim3(headDim.uint32)
      hippoLaunchKernel(conv1dSiluSplitL2NormPrefill4Kernel, gridDim = gridP, blockDim = blkP,
                        stream = stream,
                        args = hippoArgs(stP, qP, kP, vP, zP, iP, wP, ins, nkh, hd, vd, sl, e))
      let convDim = 2 * nKHeads * headDim + vDim
      var cd = convDim.cint
      hippoLaunchKernel(conv1dUpdateState4Kernel,
                        gridDim = newDim3(((convDim + 255) div 256).uint32),
                        blockDim = newDim3(256'u32), stream = stream,
                        args = hippoArgs(stP, iP, ins, cd, sl))
      return
  let grid = newDim3(totalBlocks.uint32)
  let blk = newDim3(headDim.uint32)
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

when HippoRuntime == "HIP":
  {.emit: """
static __device__ __forceinline__ void dnHippoStoreF32x4(float* p, float x, float y, float z, float w) {
  float4 v;
  v.x = x; v.y = y; v.z = z; v.w = w;
  *reinterpret_cast<float4*>(p) = v;
}
""".}
  proc dnHippoStoreF32x4(p: ptr cfloat, x, y, z, w: cfloat) {.importcpp: "dnHippoStoreF32x4(@)", nodecl.}

when HippoWarpSize >= 32:
  template dnLoad4(arr: ptr UncheckedArray[cfloat], idx: int64,
                   v0, v1, v2, v3: var cfloat) =
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      v0 = arr[idx]; v1 = arr[idx + 1'i64]; v2 = arr[idx + 2'i64]; v3 = arr[idx + 3'i64]

  template dnLoad4i(arr: ptr UncheckedArray[cfloat], idx: cint,
                    v0, v1, v2, v3: var cfloat) =
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      v0 = arr[idx]; v1 = arr[idx + 1'i32]; v2 = arr[idx + 2'i32]; v3 = arr[idx + 3'i32]

  template dnStore4(arr: ptr UncheckedArray[cfloat], idx: int64,
                    v0, v1, v2, v3: cfloat) =
    when HippoRuntime == "HIP":
      dnHippoStoreF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      arr[idx] = v0; arr[idx + 1'i64] = v1; arr[idx + 2'i64] = v2; arr[idx + 3'i64] = v3

  template dnStore4i(arr: ptr UncheckedArray[cfloat], idx: cint,
                     v0, v1, v2, v3: cfloat) =
    when HippoRuntime == "HIP":
      dnHippoStoreF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      arr[idx] = v0; arr[idx + 1'i32] = v1; arr[idx + 2'i32] = v2; arr[idx + 3'i32] = v3

  template dnSum16Planar(arr: untyped, lane: cint): cfloat =
    (((arr[lane] + arr[32'i32 + lane]) + (arr[64'i32 + lane] + arr[96'i32 + lane])) +
     ((arr[128'i32 + lane] + arr[160'i32 + lane]) + (arr[192'i32 + lane] + arr[224'i32 + lane]))) +
    (((arr[256'i32 + lane] + arr[288'i32 + lane]) + (arr[320'i32 + lane] + arr[352'i32 + lane])) +
     ((arr[384'i32 + lane] + arr[416'i32 + lane]) + (arr[448'i32 + lane] + arr[480'i32 + lane])))

  template dn128F4Step(sK0, sK1, sK2, sK3, sO0, sO1, sO2, sO3: untyped,
                       S, q, k, v, gate, beta, z, nw, o: ptr UncheckedArray[cfloat],
                       r00, r01, r02, r03, r10, r11, r12, r13,
                       r20, r21, r22, r23, r30, r31, r32, r33,
                       r40, r41, r42, r43, r50, r51, r52, r53,
                       r60, r61, r62, r63, r70, r71, r72, r73: var cfloat,
                       colBase: int64, qkBase, vBase, gIdx, warpId, lane, vOff: cint,
                       qScale, eps: cfloat, useSigmoidFlag: cint,
                       storeSInline: static bool,
                       snapPtr: ptr UncheckedArray[cfloat], doSnap: bool, snapBase: int64) =
    block:
      var k0, k1, k2, k3, k4, k5, k6, k7: cfloat
      dnLoad4i(k, qkBase, k0, k1, k2, k3)
      dnLoad4i(k, qkBase + 4'i32, k4, k5, k6, k7)
      var v0, v1, v2, v3: cfloat
      dnLoad4i(v, vBase, v0, v1, v2, v3)

      let kv0 = hippoFmaf(r00, k0, hippoFmaf(r10, k1, hippoFmaf(r20, k2, hippoFmaf(r30, k3,
                hippoFmaf(r40, k4, hippoFmaf(r50, k5, hippoFmaf(r60, k6, r70 * k7)))))))
      let kv1 = hippoFmaf(r01, k0, hippoFmaf(r11, k1, hippoFmaf(r21, k2, hippoFmaf(r31, k3,
                hippoFmaf(r41, k4, hippoFmaf(r51, k5, hippoFmaf(r61, k6, r71 * k7)))))))
      let kv2 = hippoFmaf(r02, k0, hippoFmaf(r12, k1, hippoFmaf(r22, k2, hippoFmaf(r32, k3,
                hippoFmaf(r42, k4, hippoFmaf(r52, k5, hippoFmaf(r62, k6, r72 * k7)))))))
      let kv3 = hippoFmaf(r03, k0, hippoFmaf(r13, k1, hippoFmaf(r23, k2, hippoFmaf(r33, k3,
                hippoFmaf(r43, k4, hippoFmaf(r53, k5, hippoFmaf(r63, k6, r73 * k7)))))))
      let wSlot = warpId * 32'i32 + lane
      sK0[wSlot] = kv0; sK1[wSlot] = kv1; sK2[wSlot] = kv2; sK3[wSlot] = kv3
      hippoSyncthreads()

      let decay = hippoExpf(gate[gIdx])
      let b = beta[gIdx]
      let d0 = b * (v0 - dnSum16Planar(sK0, lane) * decay)
      let d1 = b * (v1 - dnSum16Planar(sK1, lane) * decay)
      let d2 = b * (v2 - dnSum16Planar(sK2, lane) * decay)
      let d3 = b * (v3 - dnSum16Planar(sK3, lane) * decay)

      var q0, q1, q2, q3, q4, q5, q6, q7: cfloat
      dnLoad4i(q, qkBase, q0, q1, q2, q3)
      dnLoad4i(q, qkBase + 4'i32, q4, q5, q6, q7)
      var o0 = 0.0'f32; var o1 = 0.0'f32; var o2 = 0.0'f32; var o3 = 0.0'f32
      template updRow(a0, a1, a2, a3: var cfloat, kv, qv: cfloat, rowOff: static[int64]) =
        a0 = hippoFmaf(kv, d0, decay * a0); o0 = hippoFmaf(qv, a0, o0)
        a1 = hippoFmaf(kv, d1, decay * a1); o1 = hippoFmaf(qv, a1, o1)
        a2 = hippoFmaf(kv, d2, decay * a2); o2 = hippoFmaf(qv, a2, o2)
        a3 = hippoFmaf(kv, d3, decay * a3); o3 = hippoFmaf(qv, a3, o3)
        when storeSInline:
          dnStore4(S, colBase + rowOff, a0, a1, a2, a3)
      updRow(r00, r01, r02, r03, k0, q0, 0'i64)
      updRow(r10, r11, r12, r13, k1, q1, 128'i64)
      updRow(r20, r21, r22, r23, k2, q2, 256'i64)
      updRow(r30, r31, r32, r33, k3, q3, 384'i64)
      updRow(r40, r41, r42, r43, k4, q4, 512'i64)
      updRow(r50, r51, r52, r53, k5, q5, 640'i64)
      updRow(r60, r61, r62, r63, k6, q6, 768'i64)
      updRow(r70, r71, r72, r73, k7, q7, 896'i64)

      if doSnap:
        template wrSnap(a0, a1, a2, a3: cfloat, rowOff: static[int64]) =
          dnStore4(snapPtr, snapBase + rowOff, a0, a1, a2, a3)
        wrSnap(r00, r01, r02, r03, 0'i64);   wrSnap(r10, r11, r12, r13, 128'i64)
        wrSnap(r20, r21, r22, r23, 256'i64); wrSnap(r30, r31, r32, r33, 384'i64)
        wrSnap(r40, r41, r42, r43, 512'i64); wrSnap(r50, r51, r52, r53, 640'i64)
        wrSnap(r60, r61, r62, r63, 768'i64); wrSnap(r70, r71, r72, r73, 896'i64)

      sO0[wSlot] = o0; sO1[wSlot] = o1; sO2[wSlot] = o2; sO3[wSlot] = o3
      hippoSyncthreads()

      if warpId == 0'i32:
        let y0 = qScale * dnSum16Planar(sO0, lane)
        let y1 = qScale * dnSum16Planar(sO1, lane)
        let y2 = qScale * dnSum16Planar(sO2, lane)
        let y3 = qScale * dnSum16Planar(sO3, lane)
        var sq = hippoFmaf(y0, y0, hippoFmaf(y1, y1, hippoFmaf(y2, y2, y3 * y3)))
        sq = sq + shflXor(sq, 16'i32)
        sq = sq + shflXor(sq, 8'i32)
        sq = sq + shflXor(sq, 4'i32)
        sq = sq + shflXor(sq, 2'i32)
        sq = sq + shflXor(sq, 1'i32)
        let invRms = hippoRsqrtf(sq * (1.0'f32 / 128.0'f32) + eps)
        var z0, z1, z2, z3, w0, w1, w2, w3: cfloat
        dnLoad4i(z, vBase, z0, z1, z2, z3)
        dnLoad4i(nw, vOff, w0, w1, w2, w3)
        template gateApp(yy, zz, ww: cfloat): cfloat =
          let gv = if useSigmoidFlag != 0'i32: 1.0'f32 / (1.0'f32 + hippoExpf(-zz))
                   else: zz / (1.0'f32 + hippoExpf(-zz))
          yy * invRms * ww * gv
        dnStore4i(o, vBase, gateApp(y0, z0, w0), gateApp(y1, z1, w1),
                  gateApp(y2, z2, w2), gateApp(y3, z3, w3))

  proc deltaNetGated128F4SingleKernel(
    stateData, qData, kData, vData, gateData, betaData, zData, normW, outData: ptr cfloat,
    nKHeads, nVHeads: cint,
    qScale, eps: cfloat, useSigmoidFlag: cint
  ) {.hippoGlobal.} =
    ## Single-step (seqLen==1) 16-warp float4 Gated DeltaNet + fused in-warp RMSNorm (8x b128 load/store, 2 barriers).
    var sK0 {.hippoShared.}: array[512, cfloat]
    var sK1 {.hippoShared.}: array[512, cfloat]
    var sK2 {.hippoShared.}: array[512, cfloat]
    var sK3 {.hippoShared.}: array[512, cfloat]
    var sO0 {.hippoShared.}: array[512, cfloat]
    var sO1 {.hippoShared.}: array[512, cfloat]
    var sO2 {.hippoShared.}: array[512, cfloat]
    var sO3 {.hippoShared.}: array[512, cfloat]
    let h = cint(blockIdx.x)
    if h >= nVHeads:
      return
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let kBase = warpId * 8'i32
    let vOff = lane * 4'i32
    let kh = h mod nKHeads

    let S = cast[ptr UncheckedArray[cfloat]](stateData)
    let q = cast[ptr UncheckedArray[cfloat]](qData)
    let k = cast[ptr UncheckedArray[cfloat]](kData)
    let v = cast[ptr UncheckedArray[cfloat]](vData)
    let gate = cast[ptr UncheckedArray[cfloat]](gateData)
    let beta = cast[ptr UncheckedArray[cfloat]](betaData)
    let z = cast[ptr UncheckedArray[cfloat]](zData)
    let nw = cast[ptr UncheckedArray[cfloat]](normW)
    let o = cast[ptr UncheckedArray[cfloat]](outData)
    let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vOff)
    let qkBase = kh * 128'i32 + kBase
    let vBase = h * 128'i32 + vOff

    var
      r00, r01, r02, r03, r10, r11, r12, r13: cfloat
      r20, r21, r22, r23, r30, r31, r32, r33: cfloat
      r40, r41, r42, r43, r50, r51, r52, r53: cfloat
      r60, r61, r62, r63, r70, r71, r72, r73: cfloat
    dnLoad4(S, colBase + 0'i64, r00, r01, r02, r03)
    dnLoad4(S, colBase + 128'i64, r10, r11, r12, r13)
    dnLoad4(S, colBase + 256'i64, r20, r21, r22, r23)
    dnLoad4(S, colBase + 384'i64, r30, r31, r32, r33)
    dnLoad4(S, colBase + 512'i64, r40, r41, r42, r43)
    dnLoad4(S, colBase + 640'i64, r50, r51, r52, r53)
    dnLoad4(S, colBase + 768'i64, r60, r61, r62, r63)
    dnLoad4(S, colBase + 896'i64, r70, r71, r72, r73)

    dn128F4Step(sK0, sK1, sK2, sK3, sO0, sO1, sO2, sO3, S, q, k, v, gate, beta, z, nw, o,
                r00, r01, r02, r03, r10, r11, r12, r13,
                r20, r21, r22, r23, r30, r31, r32, r33,
                r40, r41, r42, r43, r50, r51, r52, r53,
                r60, r61, r62, r63, r70, r71, r72, r73,
                colBase, qkBase, vBase, h, warpId, lane, vOff,
                qScale, eps, useSigmoidFlag, storeSInline = true,
                cast[ptr UncheckedArray[cfloat]](nil), false, 0'i64)

  proc deltaNetGated128RegKernel(
    stateData, qData, kData, vData, gateData, betaData, zData, normW, outData, snapOut: ptr cfloat,
    nKHeads, nVHeads, seqLen: cint,
    qScale, eps: cfloat, useSigmoidFlag: cint
  ) {.hippoGlobal.} =
    ## Multi-token (seqLen=2..15 / MTP snapshots) 16-warp float4 Gated DeltaNet + fused in-warp RMSNorm.
    var sK0 {.hippoShared.}: array[512, cfloat]
    var sK1 {.hippoShared.}: array[512, cfloat]
    var sK2 {.hippoShared.}: array[512, cfloat]
    var sK3 {.hippoShared.}: array[512, cfloat]
    var sO0 {.hippoShared.}: array[512, cfloat]
    var sO1 {.hippoShared.}: array[512, cfloat]
    var sO2 {.hippoShared.}: array[512, cfloat]
    var sO3 {.hippoShared.}: array[512, cfloat]
    let h = cint(blockIdx.x)
    if h >= nVHeads:
      return
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let kBase = warpId * 8'i32
    let vOff = lane * 4'i32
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
    let stateTotalElems = int64(nVHeads) * 16384'i64
    let qTokStride = nKHeads * 128'i32
    let vTokStride = nVHeads * 128'i32
    let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vOff)

    var
      r00, r01, r02, r03, r10, r11, r12, r13: cfloat
      r20, r21, r22, r23, r30, r31, r32, r33: cfloat
      r40, r41, r42, r43, r50, r51, r52, r53: cfloat
      r60, r61, r62, r63, r70, r71, r72, r73: cfloat
    dnLoad4(S, colBase + 0'i64, r00, r01, r02, r03)
    dnLoad4(S, colBase + 128'i64, r10, r11, r12, r13)
    dnLoad4(S, colBase + 256'i64, r20, r21, r22, r23)
    dnLoad4(S, colBase + 384'i64, r30, r31, r32, r33)
    dnLoad4(S, colBase + 512'i64, r40, r41, r42, r43)
    dnLoad4(S, colBase + 640'i64, r50, r51, r52, r53)
    dnLoad4(S, colBase + 768'i64, r60, r61, r62, r63)
    dnLoad4(S, colBase + 896'i64, r70, r71, r72, r73)

    var t = 0'i32
    while t < seqLen:
      let qkBase = t * qTokStride + kh * 128'i32 + kBase
      let vBase = t * vTokStride + h * 128'i32 + vOff
      let gIdx = t * nVHeads + h
      let doSnap = snapOut != nil and t < seqLen - 1'i32
      let snapBase = int64(t) * stateTotalElems + colBase
      dn128F4Step(sK0, sK1, sK2, sK3, sO0, sO1, sO2, sO3, S, q, k, v, gate, beta, z, nw, o,
                  r00, r01, r02, r03, r10, r11, r12, r13,
                  r20, r21, r22, r23, r30, r31, r32, r33,
                  r40, r41, r42, r43, r50, r51, r52, r53,
                  r60, r61, r62, r63, r70, r71, r72, r73,
                  colBase, qkBase, vBase, gIdx, warpId, lane, vOff,
                  qScale, eps, useSigmoidFlag, storeSInline = false,
                  snap, doSnap, snapBase)
      t = t + 1'i32

    template wrFinal(a0, a1, a2, a3: cfloat, rowOff: static[int64]) =
      dnStore4(S, colBase + rowOff, a0, a1, a2, a3)
    wrFinal(r00, r01, r02, r03, 0'i64);   wrFinal(r10, r11, r12, r13, 128'i64)
    wrFinal(r20, r21, r22, r23, 256'i64); wrFinal(r30, r31, r32, r33, 384'i64)
    wrFinal(r40, r41, r42, r43, 512'i64); wrFinal(r50, r51, r52, r53, 640'i64)
    wrFinal(r60, r61, r62, r63, 768'i64); wrFinal(r70, r71, r72, r73, 896'i64)

  proc deltaNet128ZeroBarrierKernel(
    stateData, qData, kData, vData, gateData, betaData, outRawData: ptr cfloat,
    nKHeads, nVHeads, seqLen: cint,
    qScale: cfloat
  ) {.hippoGlobal.} =
    ## Zero-barrier, zero-LDS, warp-shuffle 4-way K-split Gated DeltaNet for 128x128 prefill.
    ## Each warp computes 8 contiguous V-columns x 4 K-quarters (kQ = lane >> 3, vSub = lane & 7).
    ## Grid: (nVHeads, 8), Block: 64 threads (2 warps) -> 256 blocks on 32-head Qwen4.
    let h = cint(blockIdx.x)
    if h >= nVHeads:
      return
    let tid = cint(threadIdx.x)
    let warpInBlk = tid shr 5'i32
    let lane = tid and 31'i32
    let globalWarp = cint(blockIdx.y) * 2'i32 + warpInBlk
    let vIdx = globalWarp * 8'i32 + (lane and 7'i32)
    if vIdx >= 128'i32:
      return
    let kQ = lane shr 3'i32
    let kBase = kQ * 32'i32
    let kh = h mod nKHeads

    let S = cast[ptr UncheckedArray[cfloat]](stateData)
    let q = cast[ptr UncheckedArray[cfloat]](qData)
    let k = cast[ptr UncheckedArray[cfloat]](kData)
    let v = cast[ptr UncheckedArray[cfloat]](vData)
    let gate = cast[ptr UncheckedArray[cfloat]](gateData)
    let beta = cast[ptr UncheckedArray[cfloat]](betaData)
    let o = cast[ptr UncheckedArray[cfloat]](outRawData)

    let stateBase = int64(h) * 16384'i64
    let qTokStride = nKHeads * 128'i32
    let vTokStride = nVHeads * 128'i32
    let colBase = stateBase + int64(kBase) * 128'i64 + int64(vIdx)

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
      let qkBase = t * qTokStride + kh * 128'i32 + kBase
      let vBase = t * vTokStride + h * 128'i32
      let decay = hippoExpf(gate[t * nVHeads + h])
      let b = beta[t * nVHeads + h]
      let vVal = v[vBase + vIdx]

      var
        k0, k1, k2, k3, k4, k5, k6, k7: cfloat
        k8, k9, k10, k11, k12, k13, k14, k15: cfloat
        k16, k17, k18, k19, k20, k21, k22, k23: cfloat
        k24, k25, k26, k27, k28, k29, k30, k31: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr k[qkBase + 0'i32], k0, k1, k2, k3)
        hippoLoadF32x4(addr k[qkBase + 4'i32], k4, k5, k6, k7)
        hippoLoadF32x4(addr k[qkBase + 8'i32], k8, k9, k10, k11)
        hippoLoadF32x4(addr k[qkBase + 12'i32], k12, k13, k14, k15)
        hippoLoadF32x4(addr k[qkBase + 16'i32], k16, k17, k18, k19)
        hippoLoadF32x4(addr k[qkBase + 20'i32], k20, k21, k22, k23)
        hippoLoadF32x4(addr k[qkBase + 24'i32], k24, k25, k26, k27)
        hippoLoadF32x4(addr k[qkBase + 28'i32], k28, k29, k30, k31)
      else:
        k0 = k[qkBase + 0'i32]; k1 = k[qkBase + 1'i32]; k2 = k[qkBase + 2'i32]; k3 = k[qkBase + 3'i32]
        k4 = k[qkBase + 4'i32]; k5 = k[qkBase + 5'i32]; k6 = k[qkBase + 6'i32]; k7 = k[qkBase + 7'i32]
        k8 = k[qkBase + 8'i32]; k9 = k[qkBase + 9'i32]; k10 = k[qkBase + 10'i32]; k11 = k[qkBase + 11'i32]
        k12 = k[qkBase + 12'i32]; k13 = k[qkBase + 13'i32]; k14 = k[qkBase + 14'i32]; k15 = k[qkBase + 15'i32]
        k16 = k[qkBase + 16'i32]; k17 = k[qkBase + 17'i32]; k18 = k[qkBase + 18'i32]; k19 = k[qkBase + 19'i32]
        k20 = k[qkBase + 20'i32]; k21 = k[qkBase + 21'i32]; k22 = k[qkBase + 22'i32]; k23 = k[qkBase + 23'i32]
        k24 = k[qkBase + 24'i32]; k25 = k[qkBase + 25'i32]; k26 = k[qkBase + 26'i32]; k27 = k[qkBase + 27'i32]
        k28 = k[qkBase + 28'i32]; k29 = k[qkBase + 29'i32]; k30 = k[qkBase + 30'i32]; k31 = k[qkBase + 31'i32]

      var kvPart = 0.0'f32
      kvPart = hippoFmaf(s0, k0, hippoFmaf(s1, k1, hippoFmaf(s2, k2, hippoFmaf(s3, k3, kvPart))))
      kvPart = hippoFmaf(s4, k4, hippoFmaf(s5, k5, hippoFmaf(s6, k6, hippoFmaf(s7, k7, kvPart))))
      kvPart = hippoFmaf(s8, k8, hippoFmaf(s9, k9, hippoFmaf(s10, k10, hippoFmaf(s11, k11, kvPart))))
      kvPart = hippoFmaf(s12, k12, hippoFmaf(s13, k13, hippoFmaf(s14, k14, hippoFmaf(s15, k15, kvPart))))
      kvPart = hippoFmaf(s16, k16, hippoFmaf(s17, k17, hippoFmaf(s18, k18, hippoFmaf(s19, k19, kvPart))))
      kvPart = hippoFmaf(s20, k20, hippoFmaf(s21, k21, hippoFmaf(s22, k22, hippoFmaf(s23, k23, kvPart))))
      kvPart = hippoFmaf(s24, k24, hippoFmaf(s25, k25, hippoFmaf(s26, k26, hippoFmaf(s27, k27, kvPart))))
      kvPart = hippoFmaf(s28, k28, hippoFmaf(s29, k29, hippoFmaf(s30, k30, hippoFmaf(s31, k31, kvPart))))

      kvPart = kvPart + shflXor(kvPart, 8'i32)
      kvPart = kvPart + shflXor(kvPart, 16'i32)
      let delta = b * (vVal - kvPart * decay)

      var outPart = 0.0'f32
      template upd4(sv0, sv1, sv2, sv3: var cfloat, kv0, kv1, kv2, kv3: cfloat, off: static[int]) =
        block:
          var q0, q1, q2, q3: cfloat
          when declared(hippoLoadF32x4):
            hippoLoadF32x4(addr q[qkBase + off.cint], q0, q1, q2, q3)
          else:
            q0 = q[qkBase + off.cint]; q1 = q[qkBase + (off + 1).cint]
            q2 = q[qkBase + (off + 2).cint]; q3 = q[qkBase + (off + 3).cint]
          sv0 = hippoFmaf(kv0, delta, decay * sv0)
          sv1 = hippoFmaf(kv1, delta, decay * sv1)
          sv2 = hippoFmaf(kv2, delta, decay * sv2)
          sv3 = hippoFmaf(kv3, delta, decay * sv3)
          outPart = hippoFmaf(q0, sv0, hippoFmaf(q1, sv1, hippoFmaf(q2, sv2, hippoFmaf(q3, sv3, outPart))))

      upd4(s0, s1, s2, s3, k0, k1, k2, k3, 0)
      upd4(s4, s5, s6, s7, k4, k5, k6, k7, 4)
      upd4(s8, s9, s10, s11, k8, k9, k10, k11, 8)
      upd4(s12, s13, s14, s15, k12, k13, k14, k15, 12)
      upd4(s16, s17, s18, s19, k16, k17, k18, k19, 16)
      upd4(s20, s21, s22, s23, k20, k21, k22, k23, 20)
      upd4(s24, s25, s26, s27, k24, k25, k26, k27, 24)
      upd4(s28, s29, s30, s31, k28, k29, k30, k31, 28)

      outPart = outPart + shflXor(outPart, 8'i32)
      outPart = outPart + shflXor(outPart, 16'i32)
      if kQ == 0'i32:
        o[vBase + vIdx] = qScale * outPart
      t = t + 1'i32

    forS32(j, sv):
      S[colBase + int64(j) * 128'i64] = sv

  proc deltaNetGatedRmsNorm128Kernel(outData, zData, normW: ptr cfloat,
                                     nVHeads, seqLen: cint, eps: cfloat,
                                     useSigmoidFlag: cint) {.hippoGlobal.} =
    ## 1 warp per (head, token): zero-LDS RMSNorm + sigmoid/SiLU gate in-place on 128-dim heads.
    let idx = cint(blockIdx.x)
    if idx >= nVHeads * seqLen:
      return
    let lane = cint(threadIdx.x)
    let o = cast[ptr UncheckedArray[cfloat]](outData)
    let z = cast[ptr UncheckedArray[cfloat]](zData)
    let nw = cast[ptr UncheckedArray[cfloat]](normW)
    let base = idx * 128'i32 + lane * 4'i32
    var v0, v1, v2, v3, z0, z1, z2, z3, w0, w1, w2, w3: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr o[base], v0, v1, v2, v3)
      hippoLoadF32x4(addr z[base], z0, z1, z2, z3)
      hippoLoadF32x4(addr nw[lane * 4'i32], w0, w1, w2, w3)
    else:
      v0 = o[base]; v1 = o[base + 1'i32]; v2 = o[base + 2'i32]; v3 = o[base + 3'i32]
      z0 = z[base]; z1 = z[base + 1'i32]; z2 = z[base + 2'i32]; z3 = z[base + 3'i32]
      let lb = lane * 4'i32
      w0 = nw[lb]; w1 = nw[lb + 1'i32]; w2 = nw[lb + 2'i32]; w3 = nw[lb + 3'i32]
    var sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, v3 * v3)))
    sq = sq + shflXor(sq, 16'i32)
    sq = sq + shflXor(sq, 8'i32)
    sq = sq + shflXor(sq, 4'i32)
    sq = sq + shflXor(sq, 2'i32)
    sq = sq + shflXor(sq, 1'i32)
    let invRms = hippoRsqrtf(sq * (1.0'f32 / 128.0'f32) + eps)
    template applyG(vv, zz, ww: cfloat): cfloat =
      let g = if useSigmoidFlag != 0'i32: 1.0'f32 / (1.0'f32 + hippoExpf(-zz))
              else: zz / (1.0'f32 + hippoExpf(-zz))
      vv * invRms * ww * g
    o[base + 0'i32] = applyG(v0, z0, w0)
    o[base + 1'i32] = applyG(v1, z1, w1)
    o[base + 2'i32] = applyG(v2, z2, w2)
    o[base + 3'i32] = applyG(v3, z3, w3)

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
      if seqLen >= 16 and snapOut == nil:
        let gridP = newDim3(nVHeads.uint32, 8'u32)
        hippoLaunchKernel(deltaNet128ZeroBarrierKernel, gridDim = gridP,
                          blockDim = newDim3(64'u32), stream = stream,
                          args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, oPtr,
                                           nkh, nvh, sl, qs))
        hippoLaunchKernel(deltaNetGatedRmsNorm128Kernel,
                          gridDim = newDim3(uint32(nVHeads * seqLen)),
                          blockDim = newDim3(32'u32), stream = stream,
                          args = hippoArgs(oPtr, zPtr, nwPtr, nvh, sl, e, sf))
      elif seqLen == 1 and snapOut == nil:
        hippoLaunchKernel(deltaNetGated128F4SingleKernel, gridDim = grid,
                          blockDim = newDim3(512'u32), stream = stream,
                          args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                           nkh, nvh, qs, e, sf))
      else:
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
  if convK == 4'i32:
    let h0 = st[ch]
    let h1 = st[convDim + ch]
    let h2 = st[2'i32 * convDim + ch]
    var w0, w1, w2, w3: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr w[wBase], w0, w1, w2, w3)
    else:
      w0 = w[wBase]; w1 = w[wBase + 1'i32]; w2 = w[wBase + 2'i32]; w3 = w[wBase + 3'i32]
    sum = hippoFmaf(h0, w0, hippoFmaf(h1, w1, hippoFmaf(h2, w2, xNew * w3)))
    st[ch] = h1
    st[convDim + ch] = h2
    st[2'i32 * convDim + ch] = xNew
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

  let val = sum / (1.0'f32 + hippoExpf(-sum))
  if isQK:
    var totalSq = 0.0'f32
    when HippoWarpSize >= 32:
      let warpId = tid shr 5
      let lane = tid and 31
      let wSum = warpReduceSum(val * val)
      if lane == 0:
        sSq[warpId] = wSum
      hippoSyncthreads()
      if headDim == 128'i32:
        totalSq = (sSq[0] + sSq[1]) + (sSq[2] + sSq[3])
      else:
        let nWarps = int(headDim) shr 5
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
    ## Batched 16-warp float4 Gated DeltaNet + fused in-warp RMSNorm (8x b128 load/store, 2 barriers).
    var sK0 {.hippoShared.}: array[512, cfloat]
    var sK1 {.hippoShared.}: array[512, cfloat]
    var sK2 {.hippoShared.}: array[512, cfloat]
    var sK3 {.hippoShared.}: array[512, cfloat]
    var sO0 {.hippoShared.}: array[512, cfloat]
    var sO1 {.hippoShared.}: array[512, cfloat]
    var sO2 {.hippoShared.}: array[512, cfloat]
    var sO3 {.hippoShared.}: array[512, cfloat]

    let h = cint(blockIdx.x)
    let t = cint(blockIdx.y)
    if h >= nVHeads:
      return
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let kBase = warpId * 8'i32
    let vOff = lane * 4'i32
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

    let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vOff)
    let qkBase = t * nKHeads * 128'i32 + kh * 128'i32 + kBase
    let vBase = t * nVHeads * 128'i32 + h * 128'i32 + vOff
    let gIdx = t * nVHeads + h

    var
      r00, r01, r02, r03, r10, r11, r12, r13: cfloat
      r20, r21, r22, r23, r30, r31, r32, r33: cfloat
      r40, r41, r42, r43, r50, r51, r52, r53: cfloat
      r60, r61, r62, r63, r70, r71, r72, r73: cfloat
    dnLoad4(S, colBase + 0'i64, r00, r01, r02, r03)
    dnLoad4(S, colBase + 128'i64, r10, r11, r12, r13)
    dnLoad4(S, colBase + 256'i64, r20, r21, r22, r23)
    dnLoad4(S, colBase + 384'i64, r30, r31, r32, r33)
    dnLoad4(S, colBase + 512'i64, r40, r41, r42, r43)
    dnLoad4(S, colBase + 640'i64, r50, r51, r52, r53)
    dnLoad4(S, colBase + 768'i64, r60, r61, r62, r63)
    dnLoad4(S, colBase + 896'i64, r70, r71, r72, r73)

    dn128F4Step(sK0, sK1, sK2, sK3, sO0, sO1, sO2, sO3, S, q, k, v, gate, beta, z, nw, o,
                r00, r01, r02, r03, r10, r11, r12, r13,
                r20, r21, r22, r23, r30, r31, r32, r33,
                r40, r41, r42, r43, r50, r51, r52, r53,
                r60, r61, r62, r63, r70, r71, r72, r73,
                colBase, qkBase, vBase, gIdx, warpId, lane, vOff,
                qScale, eps, useSigmoidFlag, storeSInline = true,
                cast[ptr UncheckedArray[cfloat]](nil), false, 0'i64)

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
