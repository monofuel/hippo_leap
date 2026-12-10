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

proc conv1dSiluPrefill4Kernel(convState, output, input, convW: ptr cfloat,
                               convDim, convK, seqLen: cint) {.hippoGlobal.} =
  ## Token-parallel causal depthwise conv1d + SiLU (4 tokens/block) reading pre-chunk convState.
  let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let tBase = cint(blockIdx.y) * 4'i32
  if ch >= convDim or tBase >= seqLen:
    return
  let st = cast[ptr UncheckedArray[cfloat]](convState)
  let inp = cast[ptr UncheckedArray[cfloat]](input)
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let o = cast[ptr UncheckedArray[cfloat]](output)
  let histLen = convK - 1'i32
  let wBase = ch * convK

  template getTap(srcT: cint): cfloat =
    if srcT < 0'i32:
      st[(histLen + srcT) * convDim + ch]
    else:
      inp[srcT * convDim + ch]

  if convK == 4'i32:
    let w0 = w[wBase]
    let w1 = w[wBase + 1'i32]
    let w2 = w[wBase + 2'i32]
    let w3 = w[wBase + 3'i32]
    var x0 = getTap(tBase - 3'i32)
    var x1 = getTap(tBase - 2'i32)
    var x2 = getTap(tBase - 1'i32)
    var dt = 0'i32
    while dt < 4'i32:
      let t = tBase + dt
      if t >= seqLen:
        break
      let x3 = inp[t * convDim + ch]
      let acc = hippoFmaf(x0, w0, hippoFmaf(x1, w1, hippoFmaf(x2, w2, x3 * w3)))
      o[t * convDim + ch] = acc / (1.0'f32 + hippoExpf(-acc))
      x0 = x1
      x1 = x2
      x2 = x3
      dt = dt + 1'i32
  else:
    var dt = 0'i32
    while dt < 4'i32:
      let t = tBase + dt
      if t >= seqLen:
        break
      var acc = 0.0'f32
      var k = 0'i32
      while k < convK:
        acc = hippoFmaf(getTap(t - histLen + k), w[wBase + k], acc)
        k = k + 1'i32
      o[t * convDim + ch] = acc / (1.0'f32 + hippoExpf(-acc))
      dt = dt + 1'i32

proc conv1dUpdateStateKernel(convState, input: ptr cfloat,
                             convDim, convK, seqLen: cint) {.hippoGlobal.} =
  ## Shift convState left and append the final min(convK-1, seqLen) input tokens.
  let ch = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let histLen = convK - 1'i32
  if ch >= convDim or histLen <= 0'i32:
    return
  let st = cast[ptr UncheckedArray[cfloat]](convState)
  let inp = cast[ptr UncheckedArray[cfloat]](input)
  if seqLen >= histLen:
    var k = 0'i32
    while k < histLen:
      st[k * convDim + ch] = inp[(seqLen - histLen + k) * convDim + ch]
      k = k + 1'i32
  else:
    let keep = histLen - seqLen
    var k = 0'i32
    while k < keep:
      st[k * convDim + ch] = st[(k + seqLen) * convDim + ch]
      k = k + 1'i32
    k = 0'i32
    while k < seqLen:
      st[(keep + k) * convDim + ch] = inp[k * convDim + ch]
      k = k + 1'i32

proc gpuConv1dSilu*(convState, output, input, convW: pointer,
                    convDim, convK, seqLen: int, stream: HippoStream,
                    snapOut: pointer = nil) =
  ## Run causal depthwise conv1d + SiLU across seqLen tokens and update convState.
  let gridX = ((convDim + GpuBlockSize - 1) div GpuBlockSize).uint32
  let blk = newDim3(GpuBlockSize.uint32)
  var stPtr = convState; var oPtr = output; var iPtr = input; var wPtr = convW
  var snPtr = snapOut
  var cd = convDim.cint; var ck = convK.cint; var sl = seqLen.cint
  if seqLen >= 8 and snapOut == nil:
    let gridP = newDim3(gridX, ((seqLen + 3) div 4).uint32)
    hippoLaunchKernel(conv1dSiluPrefill4Kernel, gridDim = gridP, blockDim = blk,
                      stream = stream, args = hippoArgs(stPtr, oPtr, iPtr, wPtr, cd, ck, sl))
    hippoLaunchKernel(conv1dUpdateStateKernel, gridDim = newDim3(gridX), blockDim = blk,
                      stream = stream, args = hippoArgs(stPtr, iPtr, cd, ck, sl))
    return
  hippoLaunchKernel(conv1dSiluKernel, gridDim = newDim3(gridX), blockDim = blk,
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

  # Opt #72A: 2-Stage Chunkwise WY-Representation (C=16) 16x16x16 WMMA Gated DeltaNet prefill.
  # Stage 1 runs 100% parallel across (nVHeads, nChunks); Stage 2 keeps S[128x16/blk] strictly in
  # 16 scalar VGPRs (zero S LDS, zero S global writes) and executes pure WMMA state recurrence.
  when HippoRuntime == "HIP" and declared(hippoWmmaF32_16x16x16_f16):
    const
      DnWyStride128 = 132
      DnWyStride16 = 20

    template dnWyUnroll8(iSym: untyped, body: untyped) =
      block:
        template stepU(iSym: static int) = body
        stepU(0); stepU(1); stepU(2); stepU(3)
        stepU(4); stepU(5); stepU(6); stepU(7)

    proc deltaNet128WyStage1Kernel(
        wWyOut, u0Out, kDecOut, qDecOut, lqkOut: ptr uint16,
        gDecOut: ptr cfloat,
        qData, kData, vData, gateData, betaData: ptr cfloat,
        nKHeads, nVHeads, seqLen, nChunks: cint) {.hippoGlobal.} =
      ## Stage 1: parallel across (h, chunkIdx) with warp scan, coalesced U64 kDecT/qDec, and transposed sWT/sVT.
      var sK {.hippoShared.}: array[16 * DnWyStride128, uint16]
      var sQ {.hippoShared.}: array[16 * DnWyStride128, uint16]
      var sV {.hippoShared.}: array[16 * DnWyStride128, uint16]
      var sWT {.hippoShared.}: array[128 * DnWyStride16, uint16]
      var sVT {.hippoShared.}: array[128 * DnWyStride16, uint16]
      var sT {.hippoShared.}: array[16 * DnWyStride16, uint16]
      var sPart {.hippoShared.}: array[4 * 16 * DnWyStride16, cfloat]
      var sG {.hippoShared.}: array[16, cfloat]
      var sB {.hippoShared.}: array[16, cfloat]
      var sEg {.hippoShared.}: array[16, cfloat]
      var sEd {.hippoShared.}: array[16, cfloat]
      var sBg {.hippoShared.}: array[16, cfloat]

      let h = cint(blockIdx.x)
      let cIdx = cint(blockIdx.y)
      if h >= nVHeads or cIdx >= nChunks:
        return
      let tBase = cIdx * 16'i32
      let cLen = min(16'i32, seqLen - tBase)
      let kh = h mod nKHeads
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let kWarpBase = warpId * 32'i32

      let q = cast[ptr UncheckedArray[cfloat]](qData)
      let k = cast[ptr UncheckedArray[cfloat]](kData)
      let v = cast[ptr UncheckedArray[cfloat]](vData)
      let gate = cast[ptr UncheckedArray[cfloat]](gateData)
      let beta = cast[ptr UncheckedArray[cfloat]](betaData)
      let qTokStride = nKHeads * 128'i32
      let vTokStride = nVHeads * 128'i32

      if warpId == 0'i32:
        var gVal = if lane < cLen: gate[(tBase + lane) * nVHeads + h] else: 0.0'f32
        let bVal = if lane < cLen: beta[(tBase + lane) * nVHeads + h] else: 0.0'f32
        let p1 = hippoShfl(gVal, if lane >= 1'i32: lane - 1'i32 else: 0'i32)
        if lane >= 1'i32: gVal = gVal + p1
        let p2 = hippoShfl(gVal, if lane >= 2'i32: lane - 2'i32 else: 0'i32)
        if lane >= 2'i32: gVal = gVal + p2
        let p4 = hippoShfl(gVal, if lane >= 4'i32: lane - 4'i32 else: 0'i32)
        if lane >= 4'i32: gVal = gVal + p4
        let p8 = hippoShfl(gVal, if lane >= 8'i32: lane - 8'i32 else: 0'i32)
        if lane >= 8'i32: gVal = gVal + p8
        let gEnd = hippoShfl(gVal, cLen - 1'i32)
        if lane < 16'i32:
          sG[lane] = gVal
          sB[lane] = bVal
          let eg = if lane < cLen: hippoExpf(gVal) else: 0.0'f32
          let ed = if lane < cLen: hippoExpf(gEnd - gVal) else: 0.0'f32
          sEg[lane] = eg
          sEd[lane] = ed
          sBg[lane] = bVal * eg
        if lane == 0'i32:
          cast[ptr UncheckedArray[cfloat]](gDecOut)[h * nChunks + cIdx] = hippoExpf(gEnd)

      var idx = tid
      while idx < 512'i32:
        let ti = idx shr 5'i32
        let col = (idx and 31'i32) * 4'i32
        let dstOff = int(ti) * DnWyStride128 + int(col)
        if ti < cLen:
          let qkSrc = (tBase + ti) * qTokStride + kh * 128'i32 + col
          let vSrc = (tBase + ti) * vTokStride + h * 128'i32 + col
          var a0, a1, a2, a3: cfloat
          dnLoad4(q, int64(qkSrc), a0, a1, a2, a3)
          sQ[dstOff + 0] = hippoFloatToHalf(a0); sQ[dstOff + 1] = hippoFloatToHalf(a1)
          sQ[dstOff + 2] = hippoFloatToHalf(a2); sQ[dstOff + 3] = hippoFloatToHalf(a3)
          dnLoad4(k, int64(qkSrc), a0, a1, a2, a3)
          sK[dstOff + 0] = hippoFloatToHalf(a0); sK[dstOff + 1] = hippoFloatToHalf(a1)
          sK[dstOff + 2] = hippoFloatToHalf(a2); sK[dstOff + 3] = hippoFloatToHalf(a3)
          dnLoad4(v, int64(vSrc), a0, a1, a2, a3)
          sV[dstOff + 0] = hippoFloatToHalf(a0); sV[dstOff + 1] = hippoFloatToHalf(a1)
          sV[dstOff + 2] = hippoFloatToHalf(a2); sV[dstOff + 3] = hippoFloatToHalf(a3)
        else:
          for j in 0 ..< 4:
            sQ[dstOff + j] = 0'u16; sK[dstOff + j] = 0'u16; sV[dstOff + j] = 0'u16
        idx = idx + 128'i32
      hippoSyncthreads()

      block:
        let isQK = warpId shr 1'i32
        let kHalf = (warpId and 1'i32) * 64'i32
        var acc = hippoWmmaZeroF32()
        template stepG4(ko: static int) =
          var fA {.noinit.}: HippoWmmaHalf16
          var fB {.noinit.}: HippoWmmaHalf16
          for i in 0 ..< 16:
            let kb = int(lane16) * DnWyStride128 + int(kHalf) + ko + i
            hippoWmmaSetF16(fB, i, sK[kb])
            hippoWmmaSetF16(fA, i, if isQK == 0'i32: sK[kb] else: sQ[kb])
          acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
        stepG4(0); stepG4(16); stepG4(32); stepG4(48)
        let wBase = int(warpId) * 16 * DnWyStride16
        dnWyUnroll8(i):
          let m = laneHi + cint(i * 2)
          sPart[wBase + int(m) * DnWyStride16 + int(lane16)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()

      let lqkDst = cast[ptr UncheckedArray[uint16]](lqkOut)
      let lqkBase = (int(h) * int(nChunks) + int(cIdx)) * 256
      block:
        var j = tid
        while j < 256'i32:
          let m = j shr 4'i32; let n = j and 15'i32
          let off = int(m) * DnWyStride16 + int(n)
          let kk = sPart[off] + sPart[16 * DnWyStride16 + off]
          let qk = sPart[32 * DnWyStride16 + off] + sPart[48 * DnWyStride16 + off]
          let dec = if m >= n and m < cLen: hippoExpf(sG[m] - sG[n]) else: 0.0'f32
          sPart[off] = if m > n and m < cLen: sB[m] * dec * kk
                       elif m == n: 1.0'f32
                       else: 0.0'f32
          lqkDst[lqkBase + int(m) * 16 + int(n)] = hippoFloatToHalf(dec * qk)
          j = j + 128'i32
      hippoSyncthreads()

      let kDecDst = cast[ptr UncheckedArray[uint16]](kDecOut)
      let qDecDst = cast[ptr UncheckedArray[uint16]](qDecOut)
      let chunkElemBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 2048'i64
      if warpId == 0'i32:
        if lane < 16'i32:
          let j = lane
          let tOff = 16 * DnWyStride16
          var r = 0'i32
          while r < 16'i32:
            var tv = 0.0'f32
            if r == j: tv = 1.0'f32
            elif r > j:
              var sum = 0.0'f32
              var p = j
              while p < r:
                sum = hippoFmaf(sPart[int(r) * DnWyStride16 + int(p)],
                                sPart[tOff + int(p) * DnWyStride16 + int(j)], sum)
                p = p + 1'i32
              tv = -sum
            sPart[tOff + int(r) * DnWyStride16 + int(j)] = tv
            sT[int(r) * DnWyStride16 + int(j)] = hippoFloatToHalf(tv)
            r = r + 1'i32
      else:
        let subTid = tid - 32'i32
        var qIdx = subTid
        while qIdx < 512'i32:
          let ti = qIdx shr 5'i32
          let col = (qIdx and 31'i32) * 4'i32
          let off = int(ti) * DnWyStride128 + int(col)
          let eg = sEg[ti]
          let h0 = hippoFloatToHalf(hippoHalfToFloat(sQ[off + 0]) * eg)
          let h1 = hippoFloatToHalf(hippoHalfToFloat(sQ[off + 1]) * eg)
          let h2 = hippoFloatToHalf(hippoHalfToFloat(sQ[off + 2]) * eg)
          let h3 = hippoFloatToHalf(hippoHalfToFloat(sQ[off + 3]) * eg)
          let pkQ = uint64(h0) or (uint64(h1) shl 16'u64) or (uint64(h2) shl 32'u64) or (uint64(h3) shl 48'u64)
          cast[ptr uint64](addr qDecDst[chunkElemBase + int64(ti) * 128'i64 + int64(col)])[] = pkQ
          qIdx = qIdx + 96'i32
        var kIdx = subTid
        while kIdx < 512'i32:
          let ki = kIdx shr 2'i32
          let t4 = (kIdx and 3'i32) * 4'i32
          let dstBase = int(ki) * DnWyStride16 + int(t4)
          let kv0 = hippoHalfToFloat(sK[int(t4 + 0'i32) * DnWyStride128 + int(ki)])
          let kv1 = hippoHalfToFloat(sK[int(t4 + 1'i32) * DnWyStride128 + int(ki)])
          let kv2 = hippoHalfToFloat(sK[int(t4 + 2'i32) * DnWyStride128 + int(ki)])
          let kv3 = hippoHalfToFloat(sK[int(t4 + 3'i32) * DnWyStride128 + int(ki)])
          sWT[dstBase + 0] = hippoFloatToHalf(kv0 * sBg[t4 + 0'i32])
          sWT[dstBase + 1] = hippoFloatToHalf(kv1 * sBg[t4 + 1'i32])
          sWT[dstBase + 2] = hippoFloatToHalf(kv2 * sBg[t4 + 2'i32])
          sWT[dstBase + 3] = hippoFloatToHalf(kv3 * sBg[t4 + 3'i32])
          sVT[dstBase + 0] = hippoFloatToHalf(hippoHalfToFloat(sV[int(t4 + 0'i32) * DnWyStride128 + int(ki)]) * sB[t4 + 0'i32])
          sVT[dstBase + 1] = hippoFloatToHalf(hippoHalfToFloat(sV[int(t4 + 1'i32) * DnWyStride128 + int(ki)]) * sB[t4 + 1'i32])
          sVT[dstBase + 2] = hippoFloatToHalf(hippoHalfToFloat(sV[int(t4 + 2'i32) * DnWyStride128 + int(ki)]) * sB[t4 + 2'i32])
          sVT[dstBase + 3] = hippoFloatToHalf(hippoHalfToFloat(sV[int(t4 + 3'i32) * DnWyStride128 + int(ki)]) * sB[t4 + 3'i32])
          let kd0 = hippoFloatToHalf(kv0 * sEd[t4 + 0'i32])
          let kd1 = hippoFloatToHalf(kv1 * sEd[t4 + 1'i32])
          let kd2 = hippoFloatToHalf(kv2 * sEd[t4 + 2'i32])
          let kd3 = hippoFloatToHalf(kv3 * sEd[t4 + 3'i32])
          let pkK = uint64(kd0) or (uint64(kd1) shl 16'u64) or (uint64(kd2) shl 32'u64) or (uint64(kd3) shl 48'u64)
          cast[ptr uint64](addr kDecDst[chunkElemBase + int64(ki) * 16'i64 + int64(t4)])[] = pkK
          kIdx = kIdx + 96'i32
      hippoSyncthreads()

      let wWyDst = cast[ptr UncheckedArray[uint16]](wWyOut)
      let u0Dst = cast[ptr UncheckedArray[uint16]](u0Out)
      var fT {.noinit.}: HippoWmmaHalf16
      for p in 0 ..< 16:
        hippoWmmaSetF16(fT, p, sT[int(lane16) * DnWyStride16 + p])
      var fB0 {.noinit.}: HippoWmmaHalf16
      var fB1 {.noinit.}: HippoWmmaHalf16
      let k0Base = int(kWarpBase + lane16) * DnWyStride16
      let k1Base = int(kWarpBase + 16'i32 + lane16) * DnWyStride16
      for p in 0 ..< 16:
        hippoWmmaSetF16(fB0, p, sWT[k0Base + p])
        hippoWmmaSetF16(fB1, p, sWT[k1Base + p])
      let w0 = hippoWmmaF32_16x16x16_f16(fT, fB0, hippoWmmaZeroF32())
      let w1 = hippoWmmaF32_16x16x16_f16(fT, fB1, hippoWmmaZeroF32())
      for p in 0 ..< 16:
        hippoWmmaSetF16(fB0, p, sVT[k0Base + p])
        hippoWmmaSetF16(fB1, p, sVT[k1Base + p])
      let u0 = hippoWmmaF32_16x16x16_f16(fT, fB0, hippoWmmaZeroF32())
      let u1 = hippoWmmaF32_16x16x16_f16(fT, fB1, hippoWmmaZeroF32())
      dnWyUnroll8(i):
        let m = laneHi + cint(i * 2)
        let rowO = chunkElemBase + int64(m) * 128'i64 + int64(kWarpBase + lane16)
        wWyDst[rowO] = hippoFloatToHalf(hippoWmmaGetF32(w0, i))
        wWyDst[rowO + 16'i64] = hippoFloatToHalf(hippoWmmaGetF32(w1, i))
        u0Dst[rowO] = hippoFloatToHalf(hippoWmmaGetF32(u0, i))
        u0Dst[rowO + 16'i64] = hippoFloatToHalf(hippoWmmaGetF32(u1, i))

    proc deltaNet128WyStage2V16Kernel(
        stateData, outRawData: ptr cfloat,
        wWyIn, u0In, kDecIn, qDecIn, lqkIn: ptr uint16,
        gDecIn: ptr cfloat,
        nVHeads, seqLen, nChunks: cint, qScale: cfloat) {.hippoGlobal.} =
      ## Stage 2: Pure WMMA state recurrence with transposed sKdT/sU16T & LDS-cached sLq (0 ds_load_u16).
      var sW {.hippoShared.}: array[16 * DnWyStride128, uint16]
      var sQ {.hippoShared.}: array[16 * DnWyStride128, uint16]
      var sKdT {.hippoShared.}: array[128 * DnWyStride16, uint16]
      var sU16T {.hippoShared.}: array[16 * DnWyStride16, uint16]
      var sLq {.hippoShared.}: array[16 * DnWyStride16, uint16]
      var sPart {.hippoShared.}: array[4 * 16 * DnWyStride16, cfloat]
      var sV {.hippoShared.}: array[16 * DnWyStride16, cfloat]

      let h = cint(blockIdx.x)
      let vBlk = cint(blockIdx.y)
      if h >= nVHeads:
        return
      let vBase = vBlk * 16'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let kWarpBase = warpId * 32'i32

      let S = cast[ptr UncheckedArray[cfloat]](stateData)
      let o = cast[ptr UncheckedArray[cfloat]](outRawData)
      let wWy = cast[ptr UncheckedArray[uint16]](wWyIn)
      let u0A = cast[ptr UncheckedArray[uint16]](u0In)
      let kDec = cast[ptr UncheckedArray[uint16]](kDecIn)
      let qDec = cast[ptr UncheckedArray[uint16]](qDecIn)
      let lqk = cast[ptr UncheckedArray[uint16]](lqkIn)
      let gDecA = cast[ptr UncheckedArray[cfloat]](gDecIn)

      let stateBase = int64(h) * 16384'i64
      let vTokStride = nVHeads * 128'i32

      var sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7: cfloat
      var sH0, sH1, sH2, sH3, sH4, sH5, sH6, sH7: cfloat
      template loadS8(kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
        let vc = int64(vBase + lane16)
        r0 = S[stateBase + int64(kOff + laneHi + 0'i32) * 128'i64 + vc]
        r1 = S[stateBase + int64(kOff + laneHi + 2'i32) * 128'i64 + vc]
        r2 = S[stateBase + int64(kOff + laneHi + 4'i32) * 128'i64 + vc]
        r3 = S[stateBase + int64(kOff + laneHi + 6'i32) * 128'i64 + vc]
        r4 = S[stateBase + int64(kOff + laneHi + 8'i32) * 128'i64 + vc]
        r5 = S[stateBase + int64(kOff + laneHi + 10'i32) * 128'i64 + vc]
        r6 = S[stateBase + int64(kOff + laneHi + 12'i32) * 128'i64 + vc]
        r7 = S[stateBase + int64(kOff + laneHi + 14'i32) * 128'i64 + vc]
      loadS8(kWarpBase, sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7)
      loadS8(kWarpBase + 16'i32, sH0, sH1, sH2, sH3, sH4, sH5, sH6, sH7)

      template packS8(r0, r1, r2, r3, r4, r5, r6, r7: cfloat, fragB: var HippoWmmaHalf16) =
        block:
          template pPair(idx: static int, v: cfloat) =
            let oth = hippoShflXor(v, 16'i32)
            let ev = if laneHi == 0'i32: v else: oth
            let od = if laneHi == 0'i32: oth else: v
            hippoWmmaSetF16(fragB, idx * 2, hippoFloatToHalf(ev))
            hippoWmmaSetF16(fragB, idx * 2 + 1, hippoFloatToHalf(od))
          pPair(0, r0); pPair(1, r1); pPair(2, r2); pPair(3, r3)
          pPair(4, r4); pPair(5, r5); pPair(6, r6); pPair(7, r7)

      let wBase = int(warpId) * 16 * DnWyStride16
      var cIdx = 0'i32
      while cIdx < nChunks:
        let tBase = cIdx * 16'i32
        let cLen = min(16'i32, seqLen - tBase)
        let chunkBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 2048'i64

        var idx = tid
        while idx < 512'i32:
          let ti = idx shr 5'i32
          let col = (idx and 31'i32) * 4'i32
          let dstOff = int(ti) * DnWyStride128 + int(col)
          let srcOff = chunkBase + int64(ti) * 128'i64 + int64(col)
          cast[ptr uint64](addr sW[dstOff])[] = cast[ptr uint64](addr wWy[srcOff])[]
          cast[ptr uint64](addr sQ[dstOff])[] = cast[ptr uint64](addr qDec[srcOff])[]
          let kdRow = idx shr 2'i32
          let kdCol = (idx and 3'i32) * 4'i32
          cast[ptr uint64](addr sKdT[int(kdRow) * DnWyStride16 + int(kdCol)])[] =
            cast[ptr uint64](addr kDec[chunkBase + int64(kdRow) * 16'i64 + int64(kdCol)])[]
          idx = idx + 128'i32
        if tid < 64'i32:
          let lqRow = tid shr 2'i32
          let lqCol = (tid and 3'i32) * 4'i32
          let lqBase = (int(h) * int(nChunks) + int(cIdx)) * 256
          cast[ptr uint64](addr sLq[int(lqRow) * DnWyStride16 + int(lqCol)])[] =
            cast[ptr uint64](addr lqk[lqBase + int(lqRow) * 16 + int(lqCol)])[]
        var ui = tid
        while ui < 256'i32:
          let ti = ui shr 4'i32; let vc = ui and 15'i32
          sV[int(ti) * DnWyStride16 + int(vc)] =
            hippoHalfToFloat(u0A[chunkBase + int64(ti) * 128'i64 + int64(vBase + vc)])
          ui = ui + 128'i32
        hippoSyncthreads()

        var fBS0 {.noinit.}: HippoWmmaHalf16
        var fBS1 {.noinit.}: HippoWmmaHalf16
        packS8(sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7, fBS0)
        packS8(sH0, sH1, sH2, sH3, sH4, sH5, sH6, sH7, fBS1)

        var fA0 {.noinit.}: HippoWmmaHalf16
        var fA1 {.noinit.}: HippoWmmaHalf16
        for i in 0 ..< 16:
          hippoWmmaSetF16(fA0, i, sW[int(lane16) * DnWyStride128 + int(kWarpBase) + i])
          hippoWmmaSetF16(fA1, i, sW[int(lane16) * DnWyStride128 + int(kWarpBase) + 16 + i])
        var wsAcc = hippoWmmaF32_16x16x16_f16(fA0, fBS0, hippoWmmaZeroF32())
        wsAcc = hippoWmmaF32_16x16x16_f16(fA1, fBS1, wsAcc)

        for i in 0 ..< 16:
          hippoWmmaSetF16(fA0, i, sQ[int(lane16) * DnWyStride128 + int(kWarpBase) + i])
          hippoWmmaSetF16(fA1, i, sQ[int(lane16) * DnWyStride128 + int(kWarpBase) + 16 + i])
        var qsAcc = hippoWmmaF32_16x16x16_f16(fA0, fBS0, hippoWmmaZeroF32())
        qsAcc = hippoWmmaF32_16x16x16_f16(fA1, fBS1, qsAcc)

        dnWyUnroll8(i):
          let m = laneHi + cint(i * 2)
          sPart[wBase + int(m) * DnWyStride16 + int(lane16)] = hippoWmmaGetF32(wsAcc, i)
        hippoSyncthreads()

        ui = tid
        while ui < 256'i32:
          let ti = ui shr 4'i32; let vc = ui and 15'i32
          let off = int(ti) * DnWyStride16 + int(vc)
          let wsTot = (sPart[off] + sPart[16 * DnWyStride16 + off]) +
                      (sPart[32 * DnWyStride16 + off] + sPart[48 * DnWyStride16 + off])
          sU16T[int(vc) * DnWyStride16 + int(ti)] = hippoFloatToHalf(sV[off] - wsTot)
          ui = ui + 128'i32
        hippoSyncthreads()

        dnWyUnroll8(i):
          let m = laneHi + cint(i * 2)
          sPart[wBase + int(m) * DnWyStride16 + int(lane16)] = hippoWmmaGetF32(qsAcc, i)

        var fBU {.noinit.}: HippoWmmaHalf16
        let uBase = int(lane16) * DnWyStride16
        for t in 0 ..< 16:
          hippoWmmaSetF16(fBU, t, sU16T[uBase + t])
        var fKd0 {.noinit.}: HippoWmmaHalf16
        var fKd1 {.noinit.}: HippoWmmaHalf16
        let kd0Base = int(kWarpBase + lane16) * DnWyStride16
        let kd1Base = int(kWarpBase + 16'i32 + lane16) * DnWyStride16
        for t in 0 ..< 16:
          hippoWmmaSetF16(fKd0, t, sKdT[kd0Base + t])
          hippoWmmaSetF16(fKd1, t, sKdT[kd1Base + t])
        let dS0 = hippoWmmaF32_16x16x16_f16(fKd0, fBU, hippoWmmaZeroF32())
        let dS1 = hippoWmmaF32_16x16x16_f16(fKd1, fBU, hippoWmmaZeroF32())
        let gDecay = gDecA[h * nChunks + cIdx]
        sL0 = hippoFmaf(sL0, gDecay, hippoWmmaGetF32(dS0, 0)); sL1 = hippoFmaf(sL1, gDecay, hippoWmmaGetF32(dS0, 1))
        sL2 = hippoFmaf(sL2, gDecay, hippoWmmaGetF32(dS0, 2)); sL3 = hippoFmaf(sL3, gDecay, hippoWmmaGetF32(dS0, 3))
        sL4 = hippoFmaf(sL4, gDecay, hippoWmmaGetF32(dS0, 4)); sL5 = hippoFmaf(sL5, gDecay, hippoWmmaGetF32(dS0, 5))
        sL6 = hippoFmaf(sL6, gDecay, hippoWmmaGetF32(dS0, 6)); sL7 = hippoFmaf(sL7, gDecay, hippoWmmaGetF32(dS0, 7))
        sH0 = hippoFmaf(sH0, gDecay, hippoWmmaGetF32(dS1, 0)); sH1 = hippoFmaf(sH1, gDecay, hippoWmmaGetF32(dS1, 1))
        sH2 = hippoFmaf(sH2, gDecay, hippoWmmaGetF32(dS1, 2)); sH3 = hippoFmaf(sH3, gDecay, hippoWmmaGetF32(dS1, 3))
        sH4 = hippoFmaf(sH4, gDecay, hippoWmmaGetF32(dS1, 4)); sH5 = hippoFmaf(sH5, gDecay, hippoWmmaGetF32(dS1, 5))
        sH6 = hippoFmaf(sH6, gDecay, hippoWmmaGetF32(dS1, 6)); sH7 = hippoFmaf(sH7, gDecay, hippoWmmaGetF32(dS1, 7))

        if warpId == 0'i32:
          var fLq {.noinit.}: HippoWmmaHalf16
          let lqOff = int(lane16) * DnWyStride16
          for t in 0 ..< 16:
            hippoWmmaSetF16(fLq, t, sLq[lqOff + t])
          let oIntra = hippoWmmaF32_16x16x16_f16(fLq, fBU, hippoWmmaZeroF32())
          dnWyUnroll8(i):
            let m = laneHi + cint(i * 2)
            sV[int(m) * DnWyStride16 + int(lane16)] = hippoWmmaGetF32(oIntra, i)
        hippoSyncthreads()

        var oi = tid
        while oi < 256'i32:
          let ti = oi shr 4'i32; let vc = oi and 15'i32
          if ti < cLen:
            let off = int(ti) * DnWyStride16 + int(vc)
            let qsTot = (sPart[off] + sPart[16 * DnWyStride16 + off]) +
                        (sPart[32 * DnWyStride16 + off] + sPart[48 * DnWyStride16 + off])
            o[(tBase + ti) * vTokStride + h * 128'i32 + vBase + vc] = qScale * (qsTot + sV[off])
          oi = oi + 128'i32
        hippoSyncthreads()
        cIdx = cIdx + 1'i32

      template storeS8(kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: cfloat) =
        let vc = int64(vBase + lane16)
        S[stateBase + int64(kOff + laneHi + 0'i32) * 128'i64 + vc] = r0
        S[stateBase + int64(kOff + laneHi + 2'i32) * 128'i64 + vc] = r1
        S[stateBase + int64(kOff + laneHi + 4'i32) * 128'i64 + vc] = r2
        S[stateBase + int64(kOff + laneHi + 6'i32) * 128'i64 + vc] = r3
        S[stateBase + int64(kOff + laneHi + 8'i32) * 128'i64 + vc] = r4
        S[stateBase + int64(kOff + laneHi + 10'i32) * 128'i64 + vc] = r5
        S[stateBase + int64(kOff + laneHi + 12'i32) * 128'i64 + vc] = r6
        S[stateBase + int64(kOff + laneHi + 14'i32) * 128'i64 + vc] = r7
      storeS8(kWarpBase, sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7)
      storeS8(kWarpBase + 16'i32, sH0, sH1, sH2, sH3, sH4, sH5, sH6, sH7)

    proc deltaNet128WyStage2V32Kernel(
        stateData, outRawData: ptr cfloat,
        wWyIn, u0In, kDecIn, qDecIn, lqkIn: ptr uint16,
        gDecIn: ptr cfloat,
        nVHeads, seqLen, nChunks: cint, qScale: cfloat) {.hippoGlobal.} =
      ## Opt #83 Stage 2 V32: processes 32 V-cols/block (grid=(nVHeads, 4)), halving wWy/qDec/kDec/lqk DRAM & LDS reads.
      var sW {.hippoShared.}: array[16 * DnWyStride128, uint16]
      var sQ {.hippoShared.}: array[16 * DnWyStride128, uint16]
      var sKdT {.hippoShared.}: array[128 * DnWyStride16, uint16]
      var sLq {.hippoShared.}: array[16 * DnWyStride16, uint16]
      var sU16T0 {.hippoShared.}: array[16 * DnWyStride16, uint16]
      var sU16T1 {.hippoShared.}: array[16 * DnWyStride16, uint16]
      var sPart0 {.hippoShared.}: array[4 * 16 * DnWyStride16, cfloat]
      var sPart1 {.hippoShared.}: array[4 * 16 * DnWyStride16, cfloat]
      var sV0 {.hippoShared.}: array[16 * DnWyStride16, cfloat]
      var sV1 {.hippoShared.}: array[16 * DnWyStride16, cfloat]

      let h = cint(blockIdx.x)
      let vBlk = cint(blockIdx.y)
      if h >= nVHeads:
        return
      let vBase0 = vBlk * 32'i32
      let vBase1 = vBase0 + 16'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let kWarpBase = warpId * 32'i32

      let S = cast[ptr UncheckedArray[cfloat]](stateData)
      let o = cast[ptr UncheckedArray[cfloat]](outRawData)
      let wWy = cast[ptr UncheckedArray[uint16]](wWyIn)
      let u0A = cast[ptr UncheckedArray[uint16]](u0In)
      let kDec = cast[ptr UncheckedArray[uint16]](kDecIn)
      let qDec = cast[ptr UncheckedArray[uint16]](qDecIn)
      let lqk = cast[ptr UncheckedArray[uint16]](lqkIn)
      let gDecA = cast[ptr UncheckedArray[cfloat]](gDecIn)

      let stateBase = int64(h) * 16384'i64
      let vTokStride = nVHeads * 128'i32

      var aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7: cfloat
      var aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7: cfloat
      var bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7: cfloat
      var bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7: cfloat
      template loadS8(vb, kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
        let vc = int64(vb + lane16)
        r0 = S[stateBase + int64(kOff + laneHi + 0'i32) * 128'i64 + vc]
        r1 = S[stateBase + int64(kOff + laneHi + 2'i32) * 128'i64 + vc]
        r2 = S[stateBase + int64(kOff + laneHi + 4'i32) * 128'i64 + vc]
        r3 = S[stateBase + int64(kOff + laneHi + 6'i32) * 128'i64 + vc]
        r4 = S[stateBase + int64(kOff + laneHi + 8'i32) * 128'i64 + vc]
        r5 = S[stateBase + int64(kOff + laneHi + 10'i32) * 128'i64 + vc]
        r6 = S[stateBase + int64(kOff + laneHi + 12'i32) * 128'i64 + vc]
        r7 = S[stateBase + int64(kOff + laneHi + 14'i32) * 128'i64 + vc]
      loadS8(vBase0, kWarpBase, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
      loadS8(vBase0, kWarpBase + 16'i32, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
      loadS8(vBase1, kWarpBase, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
      loadS8(vBase1, kWarpBase + 16'i32, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

      template packS8(r0, r1, r2, r3, r4, r5, r6, r7: cfloat, fragB: var HippoWmmaHalf16) =
        block:
          template pPair(idx: static int, v: cfloat) =
            let oth = hippoShflXor(v, 16'i32)
            let ev = if laneHi == 0'i32: v else: oth
            let od = if laneHi == 0'i32: oth else: v
            hippoWmmaSetF16(fragB, idx * 2, hippoFloatToHalf(ev))
            hippoWmmaSetF16(fragB, idx * 2 + 1, hippoFloatToHalf(od))
          pPair(0, r0); pPair(1, r1); pPair(2, r2); pPair(3, r3)
          pPair(4, r4); pPair(5, r5); pPair(6, r6); pPair(7, r7)

      let wBase = int(warpId) * 16 * DnWyStride16
      var cIdx = 0'i32
      while cIdx < nChunks:
        let tBase = cIdx * 16'i32
        let cLen = min(16'i32, seqLen - tBase)
        let chunkBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 2048'i64

        var idx = tid
        while idx < 512'i32:
          let ti = idx shr 5'i32
          let col = (idx and 31'i32) * 4'i32
          let dstOff = int(ti) * DnWyStride128 + int(col)
          let srcOff = chunkBase + int64(ti) * 128'i64 + int64(col)
          cast[ptr uint64](addr sW[dstOff])[] = cast[ptr uint64](addr wWy[srcOff])[]
          cast[ptr uint64](addr sQ[dstOff])[] = cast[ptr uint64](addr qDec[srcOff])[]
          let kdRow = idx shr 2'i32
          let kdCol = (idx and 3'i32) * 4'i32
          cast[ptr uint64](addr sKdT[int(kdRow) * DnWyStride16 + int(kdCol)])[] =
            cast[ptr uint64](addr kDec[chunkBase + int64(kdRow) * 16'i64 + int64(kdCol)])[]
          idx = idx + 128'i32
        if tid < 64'i32:
          let lqRow = tid shr 2'i32
          let lqCol = (tid and 3'i32) * 4'i32
          let lqBase = (int(h) * int64(nChunks) + int64(cIdx)) * 256'i64
          cast[ptr uint64](addr sLq[int(lqRow) * DnWyStride16 + int(lqCol)])[] =
            cast[ptr uint64](addr lqk[lqBase + int64(lqRow) * 16'i64 + int64(lqCol)])[]
        var ui = tid
        while ui < 256'i32:
          let ti = ui shr 4'i32; let vc = ui and 15'i32
          let off = int(ti) * DnWyStride16 + int(vc)
          sV0[off] = hippoHalfToFloat(u0A[chunkBase + int64(ti) * 128'i64 + int64(vBase0 + vc)])
          sV1[off] = hippoHalfToFloat(u0A[chunkBase + int64(ti) * 128'i64 + int64(vBase1 + vc)])
          ui = ui + 128'i32
        hippoSyncthreads()

        var fA0 {.noinit.}: HippoWmmaHalf16
        var fA1 {.noinit.}: HippoWmmaHalf16
        var fBS0 {.noinit.}: HippoWmmaHalf16; var fBS1 {.noinit.}: HippoWmmaHalf16
        var fBS2 {.noinit.}: HippoWmmaHalf16; var fBS3 {.noinit.}: HippoWmmaHalf16
        packS8(aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7, fBS0)
        packS8(aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7, fBS1)
        packS8(bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7, fBS2)
        packS8(bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7, fBS3)

        for i in 0 ..< 16:
          hippoWmmaSetF16(fA0, i, sW[int(lane16) * DnWyStride128 + int(kWarpBase) + i])
          hippoWmmaSetF16(fA1, i, sW[int(lane16) * DnWyStride128 + int(kWarpBase) + 16 + i])
        var ws0 = hippoWmmaF32_16x16x16_f16(fA0, fBS0, hippoWmmaZeroF32())
        ws0 = hippoWmmaF32_16x16x16_f16(fA1, fBS1, ws0)
        var ws1 = hippoWmmaF32_16x16x16_f16(fA0, fBS2, hippoWmmaZeroF32())
        ws1 = hippoWmmaF32_16x16x16_f16(fA1, fBS3, ws1)

        for i in 0 ..< 16:
          hippoWmmaSetF16(fA0, i, sQ[int(lane16) * DnWyStride128 + int(kWarpBase) + i])
          hippoWmmaSetF16(fA1, i, sQ[int(lane16) * DnWyStride128 + int(kWarpBase) + 16 + i])
        var qs0 = hippoWmmaF32_16x16x16_f16(fA0, fBS0, hippoWmmaZeroF32())
        qs0 = hippoWmmaF32_16x16x16_f16(fA1, fBS1, qs0)
        var qs1 = hippoWmmaF32_16x16x16_f16(fA0, fBS2, hippoWmmaZeroF32())
        qs1 = hippoWmmaF32_16x16x16_f16(fA1, fBS3, qs1)

        dnWyUnroll8(i):
          let m = laneHi + cint(i * 2)
          let po = wBase + int(m) * DnWyStride16 + int(lane16)
          sPart0[po] = hippoWmmaGetF32(ws0, i)
          sPart1[po] = hippoWmmaGetF32(ws1, i)
        hippoSyncthreads()

        ui = tid
        while ui < 256'i32:
          let ti = ui shr 4'i32; let vc = ui and 15'i32
          let off = int(ti) * DnWyStride16 + int(vc)
          let wt0 = (sPart0[off] + sPart0[16 * DnWyStride16 + off]) +
                    (sPart0[32 * DnWyStride16 + off] + sPart0[48 * DnWyStride16 + off])
          let wt1 = (sPart1[off] + sPart1[16 * DnWyStride16 + off]) +
                    (sPart1[32 * DnWyStride16 + off] + sPart1[48 * DnWyStride16 + off])
          let toff = int(vc) * DnWyStride16 + int(ti)
          sU16T0[toff] = hippoFloatToHalf(sV0[off] - wt0)
          sU16T1[toff] = hippoFloatToHalf(sV1[off] - wt1)
          ui = ui + 128'i32
        hippoSyncthreads()

        dnWyUnroll8(i):
          let m = laneHi + cint(i * 2)
          let po = wBase + int(m) * DnWyStride16 + int(lane16)
          sPart0[po] = hippoWmmaGetF32(qs0, i)
          sPart1[po] = hippoWmmaGetF32(qs1, i)

        var fBU0 {.noinit.}: HippoWmmaHalf16
        var fBU1 {.noinit.}: HippoWmmaHalf16
        let uBase = int(lane16) * DnWyStride16
        for t in 0 ..< 16:
          hippoWmmaSetF16(fBU0, t, sU16T0[uBase + t])
          hippoWmmaSetF16(fBU1, t, sU16T1[uBase + t])
        var fKd0 {.noinit.}: HippoWmmaHalf16
        var fKd1 {.noinit.}: HippoWmmaHalf16
        let kd0Base = int(kWarpBase + lane16) * DnWyStride16
        let kd1Base = int(kWarpBase + 16'i32 + lane16) * DnWyStride16
        for t in 0 ..< 16:
          hippoWmmaSetF16(fKd0, t, sKdT[kd0Base + t])
          hippoWmmaSetF16(fKd1, t, sKdT[kd1Base + t])
        let gDecay = gDecA[h * nChunks + cIdx]
        template updS(fKd, fBU: untyped, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
          let dS = hippoWmmaF32_16x16x16_f16(fKd, fBU, hippoWmmaZeroF32())
          r0 = hippoFmaf(r0, gDecay, hippoWmmaGetF32(dS, 0)); r1 = hippoFmaf(r1, gDecay, hippoWmmaGetF32(dS, 1))
          r2 = hippoFmaf(r2, gDecay, hippoWmmaGetF32(dS, 2)); r3 = hippoFmaf(r3, gDecay, hippoWmmaGetF32(dS, 3))
          r4 = hippoFmaf(r4, gDecay, hippoWmmaGetF32(dS, 4)); r5 = hippoFmaf(r5, gDecay, hippoWmmaGetF32(dS, 5))
          r6 = hippoFmaf(r6, gDecay, hippoWmmaGetF32(dS, 6)); r7 = hippoFmaf(r7, gDecay, hippoWmmaGetF32(dS, 7))
        updS(fKd0, fBU0, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
        updS(fKd1, fBU0, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
        updS(fKd0, fBU1, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
        updS(fKd1, fBU1, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

        if warpId == 0'i32:
          var fLq {.noinit.}: HippoWmmaHalf16
          let lqOff = int(lane16) * DnWyStride16
          for t in 0 ..< 16:
            hippoWmmaSetF16(fLq, t, sLq[lqOff + t])
          let oI0 = hippoWmmaF32_16x16x16_f16(fLq, fBU0, hippoWmmaZeroF32())
          let oI1 = hippoWmmaF32_16x16x16_f16(fLq, fBU1, hippoWmmaZeroF32())
          dnWyUnroll8(i):
            let m = laneHi + cint(i * 2)
            let vo = int(m) * DnWyStride16 + int(lane16)
            sV0[vo] = hippoWmmaGetF32(oI0, i)
            sV1[vo] = hippoWmmaGetF32(oI1, i)
        hippoSyncthreads()

        var oi = tid
        while oi < 256'i32:
          let ti = oi shr 4'i32; let vc = oi and 15'i32
          if ti < cLen:
            let off = int(ti) * DnWyStride16 + int(vc)
            let qt0 = (sPart0[off] + sPart0[16 * DnWyStride16 + off]) +
                      (sPart0[32 * DnWyStride16 + off] + sPart0[48 * DnWyStride16 + off])
            let qt1 = (sPart1[off] + sPart1[16 * DnWyStride16 + off]) +
                      (sPart1[32 * DnWyStride16 + off] + sPart1[48 * DnWyStride16 + off])
            let ob = (tBase + ti) * vTokStride + h * 128'i32
            o[ob + vBase0 + vc] = qScale * (qt0 + sV0[off])
            o[ob + vBase1 + vc] = qScale * (qt1 + sV1[off])
          oi = oi + 128'i32
        hippoSyncthreads()
        cIdx = cIdx + 1'i32

      template storeS8(vb, kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: cfloat) =
        let vc = int64(vb + lane16)
        S[stateBase + int64(kOff + laneHi + 0'i32) * 128'i64 + vc] = r0
        S[stateBase + int64(kOff + laneHi + 2'i32) * 128'i64 + vc] = r1
        S[stateBase + int64(kOff + laneHi + 4'i32) * 128'i64 + vc] = r2
        S[stateBase + int64(kOff + laneHi + 6'i32) * 128'i64 + vc] = r3
        S[stateBase + int64(kOff + laneHi + 8'i32) * 128'i64 + vc] = r4
        S[stateBase + int64(kOff + laneHi + 10'i32) * 128'i64 + vc] = r5
        S[stateBase + int64(kOff + laneHi + 12'i32) * 128'i64 + vc] = r6
        S[stateBase + int64(kOff + laneHi + 14'i32) * 128'i64 + vc] = r7
      storeS8(vBase0, kWarpBase, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
      storeS8(vBase0, kWarpBase + 16'i32, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
      storeS8(vBase1, kWarpBase, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
      storeS8(vBase1, kWarpBase + 16'i32, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

    var gDeltaNetCuCount = -1
    proc getDeltaNetCuCount(): int =
      ## Return cached GPU CU/WGP count for DeltaNet prefill kernel selection.
      if gDeltaNetCuCount < 0:
        gDeltaNetCuCount = max(1, hippoDeviceInfo().cuCount)
      gDeltaNetCuCount

proc gpuDeltaNetStepGated*(state, q, k, v, gate, beta, z, normW, output: pointer,
                           nKHeads, nVHeads, headKDim, headVDim, seqLen: int,
                           eps: float32, useSigmoid: bool, stream: HippoStream,
                           snapOut: pointer = nil,
                           workBuf: pointer = nil, workBufBytes: int = 0) =
  ## Run fused DeltaNet recurrence + per-head gated RMSNorm (using 2-stage WY WMMA on long prefills).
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
      when HippoRuntime == "HIP" and declared(hippoWmmaF32_16x16x16_f16):
        if seqLen >= 64 and snapOut == nil and workBuf != nil:
          let nChunks = (seqLen + 15) div 16
          let matBytes = nVHeads * nChunks * 2048 * sizeof(uint16)
          let lqkBytes = nVHeads * nChunks * 256 * sizeof(uint16)
          let gDecBytes = nVHeads * nChunks * sizeof(float32)
          let needBytes = 4 * matBytes + lqkBytes + gDecBytes
          if workBufBytes >= needBytes:
            let baseAddr = cast[uint](workBuf)
            var wWyP = cast[pointer](baseAddr)
            var u0P = cast[pointer](baseAddr + uint(matBytes))
            var kDecP = cast[pointer](baseAddr + uint(2 * matBytes))
            var qDecP = cast[pointer](baseAddr + uint(3 * matBytes))
            var lqkP = cast[pointer](baseAddr + uint(4 * matBytes))
            var gDecP = cast[pointer](baseAddr + uint(4 * matBytes + lqkBytes))
            var nc = nChunks.cint
            hippoLaunchKernel(deltaNet128WyStage1Kernel,
                              gridDim = newDim3(nVHeads.uint32, nChunks.uint32),
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                               qPtr, kPtr, vPtr, gPtr, bPtr, nkh, nvh, sl, nc))
            if getDeltaNetCuCount() < 32:
              hippoLaunchKernel(deltaNet128WyStage2V32Kernel,
                                gridDim = newDim3(nVHeads.uint32, 4'u32),
                                blockDim = newDim3(128'u32), stream = stream,
                                args = hippoArgs(sPtr, oPtr, wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                 nvh, sl, nc, qs))
            else:
              hippoLaunchKernel(deltaNet128WyStage2V16Kernel,
                                gridDim = newDim3(nVHeads.uint32, 8'u32),
                                blockDim = newDim3(128'u32), stream = stream,
                                args = hippoArgs(sPtr, oPtr, wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                 nvh, sl, nc, qs))
            hippoLaunchKernel(deltaNetGatedRmsNorm128Kernel,
                              gridDim = newDim3(uint32(nVHeads * seqLen)),
                              blockDim = newDim3(32'u32), stream = stream,
                              args = hippoArgs(oPtr, zPtr, nwPtr, nvh, sl, e, sf))
            return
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
