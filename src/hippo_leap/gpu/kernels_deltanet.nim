## Pure-Hippo Gated DeltaNet kernels (Qwen3.5, Qwen3.6, and Qwen4 recurrent layers).
## Handles causal depthwise conv1d + SiLU, alpha/beta gate computation, and
## Delta Rule recurrent state updates without redundant head-expansion buffers.
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_deltanet requires Nim's C++ backend. Build with `nim cpp`.".}

import hippo except hippoLoadU32, hippoLoadU64, hippoLoadF32x4
import
  std/math,
  ./[types, kernels_quant]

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
      inStride, nKHeads, headDim, vDim, seqLen, toksPerBlk: cint,
      eps: cfloat, inFp16Flag, outFp16Flag: cint) {.hippoGlobal.} =
    ## Token-parallel causal convK=4 depthwise conv1d + SiLU + Q/K/V/Z split + Q/K L2 norm for prefill (optional FP16 in/out).
    ## Grid: (totalBlocks, (seqLen + toksPerBlk - 1) div toksPerBlk), Block: headDim threads.
    var sSq {.hippoShared.}: array[16, cfloat]
    let blk = cint(blockIdx.x)
    let tBase = cint(blockIdx.y) * toksPerBlk
    let d = cint(threadIdx.x)
    let qDim = nKHeads * headDim
    let convDim = 2'i32 * qDim + vDim
    let convBlocks = 2'i32 * nKHeads + (vDim div headDim)
    let inp = cast[ptr UncheckedArray[cfloat]](input)
    let inp16 = cast[ptr UncheckedArray[uint16]](input)

    template loadInp(idx: cint): cfloat =
      if inFp16Flag != 0'i32: hippoHalfToFloat(inp16[idx])
      else: inp[idx]

    if blk >= convBlocks:
      if zOut != nil:
        let zArr = cast[ptr UncheckedArray[cfloat]](zOut)
        let zArr16 = cast[ptr UncheckedArray[uint16]](zOut)
        let zCh = (blk - convBlocks) * headDim + d
        var ti = 0'i32
        while ti < toksPerBlk:
          let t = tBase + ti
          if t < seqLen:
            let srcIdx = t * inStride + convDim + zCh
            if outFp16Flag != 0'i32:
              zArr16[t * vDim + zCh] =
                if inFp16Flag != 0'i32: inp16[srcIdx]
                else: hippoFloatToHalf(inp[srcIdx])
            else:
              zArr[t * vDim + zCh] = loadInp(srcIdx)
          ti = ti + 1'i32
      return

    let ch = blk * headDim + d
    let isQK = blk < 2'i32 * nKHeads
    let st = cast[ptr UncheckedArray[cfloat]](convState)
    let w = cast[ptr UncheckedArray[cfloat]](convW)
    let qArr = cast[ptr UncheckedArray[cfloat]](qOut)
    let kArr = cast[ptr UncheckedArray[cfloat]](kOut)
    let vArr = cast[ptr UncheckedArray[cfloat]](vOut)
    let qArr16 = cast[ptr UncheckedArray[uint16]](qOut)
    let kArr16 = cast[ptr UncheckedArray[uint16]](kOut)
    let vArr16 = cast[ptr UncheckedArray[uint16]](vOut)

    let wBase = ch * 4'i32
    var w0, w1, w2, w3: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr w[wBase], w0, w1, w2, w3)
    else:
      w0 = w[wBase]; w1 = w[wBase + 1'i32]; w2 = w[wBase + 2'i32]; w3 = w[wBase + 3'i32]

    template loadHist(tIdx: cint): cfloat =
      if tIdx < 0'i32: st[(tIdx + 3'i32) * convDim + ch]
      else: loadInp(tIdx * inStride + ch)

    var h0 = loadHist(tBase - 3'i32)
    var h1 = loadHist(tBase - 2'i32)
    var h2 = loadHist(tBase - 1'i32)

    let nWarps = headDim shr 5'i32
    let warpId = d shr 5'i32
    let lane = d and 31'i32

    var ti = 0'i32
    while ti < toksPerBlk:
      let t = tBase + ti
      if t >= seqLen:
        break
      let xNew = loadInp(t * inStride + ch)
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
        if outFp16Flag != 0'i32:
          if blk < nKHeads:
            qArr16[t * qDim + blk * headDim + d] = hippoFloatToHalf(normVal)
          else:
            kArr16[t * qDim + (blk - nKHeads) * headDim + d] = hippoFloatToHalf(normVal)
        else:
          if blk < nKHeads:
            qArr[t * qDim + blk * headDim + d] = normVal
          else:
            kArr[t * qDim + (blk - nKHeads) * headDim + d] = normVal
      else:
        if outFp16Flag != 0'i32:
          vArr16[t * vDim + (blk - 2'i32 * nKHeads) * headDim + d] = hippoFloatToHalf(val)
        else:
          vArr[t * vDim + (blk - 2'i32 * nKHeads) * headDim + d] = val
      ti = ti + 1'i32

  when HasWmma16:
    proc conv1dSiluSplitL2Norm128Vec4Kernel(
        convState, qOut, kOut, vOut, zOut, input, convW: ptr cfloat,
        inStride, nKHeads, vDim, seqLen, toksPerBlk: cint, eps: cfloat,
        inFp16Flag: cint) {.hippoGlobal.} =
      ## Opt #94/#196: Zero-barrier 1-warp/head (4 heads/block = 128T) convK=4 + fast SiLU + optional Z split + Q/K L2 norm (FP16/FP32 in -> FP16 out).
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let blk = cint(blockIdx.x) * 4'i32 + warpId
      let qDim = nKHeads * 128'i32
      let convDim = 2'i32 * qDim + vDim
      let convBlocks = 2'i32 * nKHeads + (vDim shr 7'i32)
      let totalBlocks = if zOut != nil: convBlocks + (vDim shr 7'i32) else: convBlocks
      if blk >= totalBlocks:
        return
      let tBase = cint(blockIdx.y) * toksPerBlk
      let inp16 = cast[ptr UncheckedArray[uint16]](input)
      let inp32 = cast[ptr UncheckedArray[cfloat]](input)

      if blk >= convBlocks:
        let z16 = cast[ptr UncheckedArray[uint16]](zOut)
        let zCh0 = (blk - convBlocks) * 128'i32 + lane * 4'i32
        var ti = 0'i32
        while ti < toksPerBlk:
          let t = tBase + ti
          if t >= seqLen:
            break
          let srcIdx = t * inStride + convDim + zCh0
          if inFp16Flag != 0'i32:
            cast[ptr uint64](addr z16[t * vDim + zCh0])[] = cast[ptr uint64](addr inp16[srcIdx])[]
          else:
            var z0, z1, z2, z3: cfloat
            when declared(hippoLoadF32x4Aligned):
              hippoLoadF32x4Aligned(addr inp32[srcIdx], z0, z1, z2, z3)
            else:
              hippoLoadF32x4(addr inp32[srcIdx], z0, z1, z2, z3)
            cast[ptr uint64](addr z16[t * vDim + zCh0])[] = wmmaPackHalf4Dev(z0, z1, z2, z3)
          ti = ti + 1'i32
        return

      let ch0 = blk * 128'i32 + lane * 4'i32
      let isQK = blk < 2'i32 * nKHeads
      let st = cast[ptr UncheckedArray[cfloat]](convState)
      let w = cast[ptr UncheckedArray[cfloat]](convW)
      let q16 = cast[ptr UncheckedArray[uint16]](qOut)
      let k16 = cast[ptr UncheckedArray[uint16]](kOut)
      let v16 = cast[ptr UncheckedArray[uint16]](vOut)

      var w00, w01, w02, w03: cfloat
      var w10, w11, w12, w13: cfloat
      var w20, w21, w22, w23: cfloat
      var w30, w31, w32, w33: cfloat
      when declared(hippoLoadF32x4Aligned):
        hippoLoadF32x4Aligned(addr w[(ch0 + 0'i32) * 4'i32], w00, w01, w02, w03)
        hippoLoadF32x4Aligned(addr w[(ch0 + 1'i32) * 4'i32], w10, w11, w12, w13)
        hippoLoadF32x4Aligned(addr w[(ch0 + 2'i32) * 4'i32], w20, w21, w22, w23)
        hippoLoadF32x4Aligned(addr w[(ch0 + 3'i32) * 4'i32], w30, w31, w32, w33)
      else:
        hippoLoadF32x4(addr w[(ch0 + 0'i32) * 4'i32], w00, w01, w02, w03)
        hippoLoadF32x4(addr w[(ch0 + 1'i32) * 4'i32], w10, w11, w12, w13)
        hippoLoadF32x4(addr w[(ch0 + 2'i32) * 4'i32], w20, w21, w22, w23)
        hippoLoadF32x4(addr w[(ch0 + 3'i32) * 4'i32], w30, w31, w32, w33)

      template loadInp4(tIdx: cint, r0, r1, r2, r3: var cfloat) =
        if inFp16Flag != 0'i32:
          let pk = cast[ptr uint64](addr inp16[tIdx * inStride + ch0])[]
          when HippoRuntime == "CUDA" and declared(wmmaUnpackHalf4F32Dev):
            wmmaUnpackHalf4F32Dev(pk, addr r0, addr r1, addr r2, addr r3)
          else:
            r0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
            r1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
            r2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
            r3 = hippoHalfToFloat(uint16(pk shr 48'u64))
        else:
          when declared(hippoLoadF32x4Aligned):
            hippoLoadF32x4Aligned(addr inp32[tIdx * inStride + ch0], r0, r1, r2, r3)
          else:
            hippoLoadF32x4(addr inp32[tIdx * inStride + ch0], r0, r1, r2, r3)

      template load4(tIdx: cint, r0, r1, r2, r3: var cfloat) =
        if tIdx < 0'i32:
          let sb = (tIdx + 3'i32) * convDim + ch0
          when declared(hippoLoadF32x4Aligned):
            hippoLoadF32x4Aligned(addr st[sb], r0, r1, r2, r3)
          else:
            hippoLoadF32x4(addr st[sb], r0, r1, r2, r3)
        else:
          loadInp4(tIdx, r0, r1, r2, r3)

      var a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3: cfloat
      load4(tBase - 3'i32, a0, a1, a2, a3)
      load4(tBase - 2'i32, b0, b1, b2, b3)
      load4(tBase - 1'i32, c0, c1, c2, c3)

      let outChOff = if blk < nKHeads: blk * 128'i32 + lane * 4'i32
                     elif blk < 2'i32 * nKHeads: (blk - nKHeads) * 128'i32 + lane * 4'i32
                     else: (blk - 2'i32 * nKHeads) * 128'i32 + lane * 4'i32
      var ti = 0'i32
      while ti < toksPerBlk:
        let t = tBase + ti
        if t >= seqLen:
          break
        var x0, x1, x2, x3: cfloat
        loadInp4(t, x0, x1, x2, x3)
        let s0 = hippoFmaf(a0, w00, hippoFmaf(b0, w01, hippoFmaf(c0, w02, x0 * w03)))
        let s1 = hippoFmaf(a1, w10, hippoFmaf(b1, w11, hippoFmaf(c1, w12, x1 * w13)))
        let s2 = hippoFmaf(a2, w20, hippoFmaf(b2, w21, hippoFmaf(c2, w22, x2 * w23)))
        let s3 = hippoFmaf(a3, w30, hippoFmaf(b3, w31, hippoFmaf(c3, w32, x3 * w33)))
        a0 = b0; a1 = b1; a2 = b2; a3 = b3
        b0 = c0; b1 = c1; b2 = c2; b3 = c3
        c0 = x0; c1 = x1; c2 = x2; c3 = x3
        let v0 = wmmaFastSiluDev(s0)
        let v1 = wmmaFastSiluDev(s1)
        let v2 = wmmaFastSiluDev(s2)
        let v3 = wmmaFastSiluDev(s3)
        if isQK:
          var sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, v3 * v3)))
          sq = sq + shflXor(sq, 16'i32)
          sq = sq + shflXor(sq, 8'i32)
          sq = sq + shflXor(sq, 4'i32)
          sq = sq + shflXor(sq, 2'i32)
          sq = sq + shflXor(sq, 1'i32)
          let invN = hippoRsqrtf(sq + eps)
          let pkO = wmmaPackHalf4Dev(v0 * invN, v1 * invN, v2 * invN, v3 * invN)
          if blk < nKHeads: cast[ptr uint64](addr q16[t * qDim + outChOff])[] = pkO
          else: cast[ptr uint64](addr k16[t * qDim + outChOff])[] = pkO
        else:
          cast[ptr uint64](addr v16[t * vDim + outChOff])[] = wmmaPackHalf4Dev(v0, v1, v2, v3)
        ti = ti + 1'i32

  proc conv1dUpdateState4Kernel(convState, input: ptr cfloat, inStride, convDim, seqLen,
                                inFp16Flag: cint) {.hippoGlobal.} =
    ## Copy the final 3 tokens of input (FP32 or FP16) into convState after token-parallel convK=4 prefill.
    let ch = cint(blockIdx.x) * 256'i32 + cint(threadIdx.x)
    if ch >= convDim:
      return
    let st = cast[ptr UncheckedArray[cfloat]](convState)
    if inFp16Flag != 0'i32:
      let inp16 = cast[ptr UncheckedArray[uint16]](input)
      st[ch] = hippoHalfToFloat(inp16[(seqLen - 3'i32) * inStride + ch])
      st[convDim + ch] = hippoHalfToFloat(inp16[(seqLen - 2'i32) * inStride + ch])
      st[2'i32 * convDim + ch] = hippoHalfToFloat(inp16[(seqLen - 1'i32) * inStride + ch])
    else:
      let inp = cast[ptr UncheckedArray[cfloat]](input)
      st[ch] = inp[(seqLen - 3'i32) * inStride + ch]
      st[convDim + ch] = inp[(seqLen - 2'i32) * inStride + ch]
      st[2'i32 * convDim + ch] = inp[(seqLen - 1'i32) * inStride + ch]

proc gpuConv1dSiluSplitL2Norm*(convState, qOut, kOut, vOut, zOut, input, convW: pointer,
                               inStride, nKHeads, headDim, vDim, convK, seqLen: int,
                               eps: float32, stream: HippoStream,
                               snapOut: pointer = nil,
                               inIsFp16 = false, outIsFp16 = false) =
  ## Run fused conv1d + SiLU + optional Z split + QKV split + per-head Q/K L2 norm (optional FP16 in/out on prefill4).
  let convBlocks = 2 * nKHeads + (vDim div headDim)
  let totalBlocks = if zOut != nil: convBlocks + (vDim div headDim) else: convBlocks
  var stP = convState; var qP = qOut; var kP = kOut; var vP = vOut; var zP = zOut
  var iP = input; var wP = convW; var snP = snapOut
  var ins = inStride.cint; var nkh = nKHeads.cint; var hd = headDim.cint
  var vd = vDim.cint; var ck = convK.cint; var sl = seqLen.cint; var e = eps.cfloat
  when HippoWarpSize >= 32:
    if convK == 4 and seqLen >= 16 and snapOut == nil and headDim <= 256 and (headDim and 31) == 0:
      var in16 = if inIsFp16: 1'i32 else: 0'i32
      var out16 = if outIsFp16: 1'i32 else: 0'i32
      when HasWmma16:
        if gpuSupportsWmma16() and headDim == 128 and outIsFp16 and
           (totalBlocks and 3) == 0 and (inStride and 3) == 0 and (vDim and 127) == 0 and seqLen >= 32:
          let tpbInt = if seqLen >= 64: 32 else: 16
          var tpb = tpbInt.cint
          hippoLaunchKernel(conv1dSiluSplitL2Norm128Vec4Kernel,
                            gridDim = newDim3((totalBlocks div 4).uint32, ((seqLen + tpbInt - 1) div tpbInt).uint32),
                            blockDim = newDim3(128'u32), stream = stream,
                            args = hippoArgs(stP, qP, kP, vP, zP, iP, wP, ins, nkh, vd, sl, tpb, e, in16))
          let convDim = 2 * nKHeads * headDim + vDim
          var cd = convDim.cint
          hippoLaunchKernel(conv1dUpdateState4Kernel,
                            gridDim = newDim3(((convDim + 255) div 256).uint32),
                            blockDim = newDim3(256'u32), stream = stream,
                            args = hippoArgs(stP, iP, ins, cd, sl, in16))
          return
      let tpbInt = if seqLen >= 64: 16 else: 4
      var tpb = tpbInt.cint
      let gridP = newDim3(totalBlocks.uint32, ((seqLen + tpbInt - 1) div tpbInt).uint32)
      let blkP = newDim3(headDim.uint32)
      hippoLaunchKernel(conv1dSiluSplitL2NormPrefill4Kernel, gridDim = gridP, blockDim = blkP,
                        stream = stream,
                        args = hippoArgs(stP, qP, kP, vP, zP, iP, wP, ins, nkh, hd, vd, sl, tpb, e, in16, out16))
      let convDim = 2 * nKHeads * headDim + vDim
      var cd = convDim.cint
      hippoLaunchKernel(conv1dUpdateState4Kernel,
                        gridDim = newDim3(((convDim + 255) div 256).uint32),
                        blockDim = newDim3(256'u32), stream = stream,
                        args = hippoArgs(stP, iP, ins, cd, sl, in16))
      return
  else:
    discard inIsFp16; discard outIsFp16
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

when HippoRuntime in ["HIP", "CUDA"]:
  {.emit: """
static __device__ __forceinline__ void dnHippoStoreF32x4(float* p, float x, float y, float z, float w) {
  float4 v;
  v.x = x; v.y = y; v.z = z; v.w = w;
  *reinterpret_cast<float4*>(p) = v;
}
""".}
  proc dnHippoStoreF32x4(p: ptr cfloat, x, y, z, w: cfloat) {.importcpp: "dnHippoStoreF32x4(@)", nodecl.}

when HippoRuntime == "HIP":
  {.emit: """
typedef float dn_f32x4 __attribute__((ext_vector_type(4)));
static __device__ __forceinline__ void dnHippoLoadF32x4Nt(const float* p, float& x, float& y, float& z, float& w) {
  dn_f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const dn_f32x4*>(p));
  x = v[0]; y = v[1]; z = v[2]; w = v[3];
}
static __device__ __forceinline__ void dnHippoStoreF32x4Nt(float* p, float x, float y, float z, float w) {
  dn_f32x4 v = {x, y, z, w};
  __builtin_nontemporal_store(v, reinterpret_cast<dn_f32x4*>(p));
}
static __device__ __forceinline__ void dnHippoStoreF32Nt(float* p, float x) {
  __builtin_nontemporal_store(x, p);
}
""".}
  proc dnHippoLoadF32x4Nt(p: ptr cfloat, x, y, z, w: var cfloat) {.importcpp: "dnHippoLoadF32x4Nt(@)", nodecl.}
  proc dnHippoStoreF32x4Nt(p: ptr cfloat, x, y, z, w: cfloat) {.importcpp: "dnHippoStoreF32x4Nt(@)", nodecl.}
  proc dnHippoStoreF32Nt(p: ptr cfloat, x: cfloat) {.importcpp: "dnHippoStoreF32Nt(@)", nodecl.}

template dnStoreNtF32(arr: ptr UncheckedArray[cfloat], idx: int64, v: cfloat) =
  when HippoRuntime == "HIP":
    dnHippoStoreF32Nt(addr arr[idx], v)
  else:
    arr[idx] = v

when HippoWarpSize >= 32:
  template dnLoad4(arr: ptr UncheckedArray[cfloat], idx: int64,
                   v0, v1, v2, v3: var cfloat) =
    when declared(hippoLoadF32x4Aligned):
      hippoLoadF32x4Aligned(addr arr[idx], v0, v1, v2, v3)
    elif declared(hippoLoadF32x4):
      hippoLoadF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      v0 = arr[idx]; v1 = arr[idx + 1'i64]; v2 = arr[idx + 2'i64]; v3 = arr[idx + 3'i64]

  template dnLoad4Nt(arr: ptr UncheckedArray[cfloat], idx: int64,
                     v0, v1, v2, v3: var cfloat) =
    when HippoRuntime == "HIP":
      dnHippoLoadF32x4Nt(addr arr[idx], v0, v1, v2, v3)
    else:
      dnLoad4(arr, idx, v0, v1, v2, v3)

  template dnLoad4i(arr: ptr UncheckedArray[cfloat], idx: cint,
                    v0, v1, v2, v3: var cfloat) =
    when declared(hippoLoadF32x4Aligned):
      hippoLoadF32x4Aligned(addr arr[idx], v0, v1, v2, v3)
    elif declared(hippoLoadF32x4):
      hippoLoadF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      v0 = arr[idx]; v1 = arr[idx + 1'i32]; v2 = arr[idx + 2'i32]; v3 = arr[idx + 3'i32]

  template dnStore4(arr: ptr UncheckedArray[cfloat], idx: int64,
                    v0, v1, v2, v3: cfloat) =
    when HippoRuntime in ["HIP", "CUDA"]:
      dnHippoStoreF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      arr[idx] = v0; arr[idx + 1'i64] = v1; arr[idx + 2'i64] = v2; arr[idx + 3'i64] = v3

  template dnStore4Nt(arr: ptr UncheckedArray[cfloat], idx: int64,
                      v0, v1, v2, v3: cfloat) =
    when HippoRuntime == "HIP":
      dnHippoStoreF32x4Nt(addr arr[idx], v0, v1, v2, v3)
    else:
      dnStore4(arr, idx, v0, v1, v2, v3)

  template dnStore4i(arr: ptr UncheckedArray[cfloat], idx: cint,
                     v0, v1, v2, v3: cfloat) =
    when HippoRuntime in ["HIP", "CUDA"]:
      dnHippoStoreF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      arr[idx] = v0; arr[idx + 1'i32] = v1; arr[idx + 2'i32] = v2; arr[idx + 3'i32] = v3

  template dnLdsLoad4(arr: untyped, idx: int, v0, v1, v2, v3: var cfloat) =
    when declared(hippoLoadF32x4Aligned):
      hippoLoadF32x4Aligned(addr arr[idx], v0, v1, v2, v3)
    elif declared(hippoLoadF32x4):
      hippoLoadF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      v0 = arr[idx]; v1 = arr[idx + 1]; v2 = arr[idx + 2]; v3 = arr[idx + 3]

  template dnLdsStore4(arr: untyped, idx: int, v0, v1, v2, v3: cfloat) =
    when HippoRuntime in ["HIP", "CUDA"]:
      dnHippoStoreF32x4(addr arr[idx], v0, v1, v2, v3)
    else:
      arr[idx] = v0; arr[idx + 1] = v1; arr[idx + 2] = v2; arr[idx + 3] = v3

  template dnSum16F4(arr: untyped, lane: cint, s0, s1, s2, s3: var cfloat) =
    block:
      let l4 = int(lane) * 4
      var a0, a1, a2, a3, b0, b1, b2, b3: cfloat
      dnLdsLoad4(arr, 0 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 1 * 128 + l4, b0, b1, b2, b3)
      var q0 = a0 + b0; var q1 = a1 + b1; var q2 = a2 + b2; var q3 = a3 + b3
      dnLdsLoad4(arr, 2 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 3 * 128 + l4, b0, b1, b2, b3)
      q0 = q0 + (a0 + b0); q1 = q1 + (a1 + b1); q2 = q2 + (a2 + b2); q3 = q3 + (a3 + b3)
      dnLdsLoad4(arr, 4 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 5 * 128 + l4, b0, b1, b2, b3)
      var h0 = a0 + b0; var h1 = a1 + b1; var h2 = a2 + b2; var h3 = a3 + b3
      dnLdsLoad4(arr, 6 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 7 * 128 + l4, b0, b1, b2, b3)
      h0 = q0 + (h0 + (a0 + b0)); h1 = q1 + (h1 + (a1 + b1))
      h2 = q2 + (h2 + (a2 + b2)); h3 = q3 + (h3 + (a3 + b3))
      dnLdsLoad4(arr, 8 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 9 * 128 + l4, b0, b1, b2, b3)
      q0 = a0 + b0; q1 = a1 + b1; q2 = a2 + b2; q3 = a3 + b3
      dnLdsLoad4(arr, 10 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 11 * 128 + l4, b0, b1, b2, b3)
      q0 = q0 + (a0 + b0); q1 = q1 + (a1 + b1); q2 = q2 + (a2 + b2); q3 = q3 + (a3 + b3)
      dnLdsLoad4(arr, 12 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 13 * 128 + l4, b0, b1, b2, b3)
      var u0 = a0 + b0; var u1 = a1 + b1; var u2 = a2 + b2; var u3 = a3 + b3
      dnLdsLoad4(arr, 14 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 15 * 128 + l4, b0, b1, b2, b3)
      s0 = h0 + (q0 + (u0 + (a0 + b0))); s1 = h1 + (q1 + (u1 + (a1 + b1)))
      s2 = h2 + (q2 + (u2 + (a2 + b2))); s3 = h3 + (q3 + (u3 + (a3 + b3)))

  template dnTree4SumF4(arr: untyped, warpId, lane: cint, s0, s1, s2, s3: var cfloat) =
    ## Opt #134: 2-stage 4-warp tree reduction of 16 float4 rows in LDS (5 loads/warp vs 16 loads/warp, identical pairwise order).
    block:
      let l4 = int(lane) * 4
      if warpId < 4'i32:
        let baseW = int(warpId * 4'i32)
        var a0, a1, a2, a3, b0, b1, b2, b3: cfloat
        dnLdsLoad4(arr, baseW * 128 + l4, a0, a1, a2, a3)
        dnLdsLoad4(arr, (baseW + 1) * 128 + l4, b0, b1, b2, b3)
        var t0 = a0 + b0; var t1 = a1 + b1; var t2 = a2 + b2; var t3 = a3 + b3
        dnLdsLoad4(arr, (baseW + 2) * 128 + l4, a0, a1, a2, a3)
        dnLdsLoad4(arr, (baseW + 3) * 128 + l4, b0, b1, b2, b3)
        # Write back to disjoint baseW slot (0, 4, 8, 12) so warps 0..3 never race on rows 1..3.
        dnLdsStore4(arr, baseW * 128 + l4,
                    t0 + (a0 + b0), t1 + (a1 + b1), t2 + (a2 + b2), t3 + (a3 + b3))
      hippoSyncthreads()
      var a0, a1, a2, a3, b0, b1, b2, b3: cfloat
      dnLdsLoad4(arr, 0 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 4 * 128 + l4, b0, b1, b2, b3)
      var q0 = a0 + b0; var q1 = a1 + b1; var q2 = a2 + b2; var q3 = a3 + b3
      dnLdsLoad4(arr, 8 * 128 + l4, a0, a1, a2, a3)
      dnLdsLoad4(arr, 12 * 128 + l4, b0, b1, b2, b3)
      s0 = q0 + (a0 + b0); s1 = q1 + (a1 + b1)
      s2 = q2 + (a2 + b2); s3 = q3 + (a3 + b3)

  template dn128F4Step(sK, sO: untyped,
                       S, q, k, v, gate, beta, z, nw, o: ptr UncheckedArray[cfloat],
                       r00, r01, r02, r03, r10, r11, r12, r13,
                       r20, r21, r22, r23, r30, r31, r32, r33,
                       r40, r41, r42, r43, r50, r51, r52, r53,
                       r60, r61, r62, r63, r70, r71, r72, r73: var cfloat,
                       colBase: int64, qkBase, vBase, gIdx, warpId, lane, vOff: cint,
                       qScale, eps: cfloat, useSigmoidFlag: cint,
                       storeSInline: static bool,
                       snapPtr: ptr UncheckedArray[cfloat], doSnap: bool, snapBase: int64,
                       outIsFp16: static bool = false,
                       useTree4: static bool = false,
                       saveRep: bool = false,
                       repPtr: ptr UncheckedArray[cfloat] = nil,
                       repStepBase: int64 = 0'i64,
                       repH: cint = 0'i32, repNKHeads: cint = 0'i32,
                       repNVHeads: cint = 0'i32, repT: cint = 0'i32,
                       repQTokStride: cint = 0'i32, repVTokStride: cint = 0'i32) =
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
      let wSlot4 = int(warpId * 32'i32 + lane) * 4
      dnLdsStore4(sK, wSlot4, kv0, kv1, kv2, kv3)
      hippoSyncthreads()

      let gRaw = gate[gIdx]
      let decay = hippoExpf(gRaw)
      let b = beta[gIdx]
      var sk0, sk1, sk2, sk3: cfloat
      when useTree4:
        dnTree4SumF4(sK, warpId, lane, sk0, sk1, sk2, sk3)
      else:
        dnSum16F4(sK, lane, sk0, sk1, sk2, sk3)
      let d0 = b * (v0 - sk0 * decay)
      let d1 = b * (v1 - sk1 * decay)
      let d2 = b * (v2 - sk2 * decay)
      let d3 = b * (v3 - sk3 * decay)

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
          dnStore4Nt(S, colBase + rowOff, a0, a1, a2, a3)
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
          dnStore4Nt(snapPtr, snapBase + rowOff, a0, a1, a2, a3)
        wrSnap(r00, r01, r02, r03, 0'i64);   wrSnap(r10, r11, r12, r13, 128'i64)
        wrSnap(r20, r21, r22, r23, 256'i64); wrSnap(r30, r31, r32, r33, 384'i64)
        wrSnap(r40, r41, r42, r43, 512'i64); wrSnap(r50, r51, r52, r53, 640'i64)
        wrSnap(r60, r61, r62, r63, 768'i64); wrSnap(r70, r71, r72, r73, 896'i64)

      dnLdsStore4(sO, wSlot4, o0, o1, o2, o3)
      hippoSyncthreads()

      if warpId == 0'i32:
        var so0, so1, so2, so3: cfloat
        dnSum16F4(sO, lane, so0, so1, so2, so3)
        let y0 = qScale * so0
        let y1 = qScale * so1
        let y2 = qScale * so2
        let y3 = qScale * so3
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
        when outIsFp16:
          let oU64 = cast[ptr UncheckedArray[uint64]](o)
          let p0 = uint64(hippoFloatToHalf(gateApp(y0, z0, w0)))
          let p1 = uint64(hippoFloatToHalf(gateApp(y1, z1, w1)))
          let p2 = uint64(hippoFloatToHalf(gateApp(y2, z2, w2)))
          let p3 = uint64(hippoFloatToHalf(gateApp(y3, z3, w3)))
          oU64[vBase shr 2'i32] = p0 or (p1 shl 16'u64) or (p2 shl 32'u64) or (p3 shl 48'u64)
        else:
          dnStore4i(o, vBase, gateApp(y0, z0, w0), gateApp(y1, z1, w1),
                    gateApp(y2, z2, w2), gateApp(y3, z3, w3))
      elif saveRep:
        if warpId == 1'i32:
          dnStore4Nt(repPtr, repStepBase + int64(repQTokStride + repH * 128'i32 + vOff), v0, v1, v2, v3)
          if lane == 0'i32:
            dnStoreNtF32(repPtr, repStepBase + int64(repQTokStride + repVTokStride + repH), gRaw)
            dnStoreNtF32(repPtr, repStepBase + int64(repQTokStride + repVTokStride + repNVHeads + repH), b)
        elif warpId == 2'i32 and repH < repNKHeads:
          var rk0, rk1, rk2, rk3: cfloat
          dnLoad4i(k, repT * repQTokStride + repH * 128'i32 + vOff, rk0, rk1, rk2, rk3)
          dnStore4Nt(repPtr, repStepBase + int64(repH * 128'i32 + vOff), rk0, rk1, rk2, rk3)

  {.push stackTrace: off, checks: off.}
  proc deltaNetGated128F4SingleKernel(
    stateData, qData, kData, vData, gateData, betaData, zData, normW, outData: ptr cfloat,
    nKHeads, nVHeads: cint,
    qScale, eps: cfloat, useSigmoidFlag: cint
  ) {.exportc, codegenDecl: "__global__ __launch_bounds__(512, 1) $# $#$#".} =
    ## Single-step (seqLen==1) 16-warp float4 Gated DeltaNet + fused in-warp RMSNorm (8x b128 load/store, 2 barriers).
    var sK {.hippoShared.}: array[512 * 4, cfloat]
    var sO {.hippoShared.}: array[512 * 4, cfloat]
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
    dnLoad4Nt(S, colBase + 0'i64, r00, r01, r02, r03)
    dnLoad4Nt(S, colBase + 128'i64, r10, r11, r12, r13)
    dnLoad4Nt(S, colBase + 256'i64, r20, r21, r22, r23)
    dnLoad4Nt(S, colBase + 384'i64, r30, r31, r32, r33)
    dnLoad4Nt(S, colBase + 512'i64, r40, r41, r42, r43)
    dnLoad4Nt(S, colBase + 640'i64, r50, r51, r52, r53)
    dnLoad4Nt(S, colBase + 768'i64, r60, r61, r62, r63)
    dnLoad4Nt(S, colBase + 896'i64, r70, r71, r72, r73)

    dn128F4Step(sK, sO, S, q, k, v, gate, beta, z, nw, o,
                r00, r01, r02, r03, r10, r11, r12, r13,
                r20, r21, r22, r23, r30, r31, r32, r33,
                r40, r41, r42, r43, r50, r51, r52, r53,
                r60, r61, r62, r63, r70, r71, r72, r73,
                colBase, qkBase, vBase, h, warpId, lane, vOff,
                qScale, eps, useSigmoidFlag, storeSInline = true,
                cast[ptr UncheckedArray[cfloat]](nil), false, 0'i64)

  proc deltaNetGated128RegKernel(
    stateData, qData, kData, vData, gateData, betaData, zData, normW, outData, snapOut, replayOut: ptr cfloat,
    nKHeads, nVHeads, seqLen: cint,
    qScale, eps: cfloat, useSigmoidFlag: cint
  ) {.exportc, codegenDecl: "__global__ __launch_bounds__(512, 1) $# $#$#".} =
    ## Multi-token (seqLen=2..15 / MTP snapshots) 16-warp float4 Gated DeltaNet + fused in-warp RMSNorm.
    ## When replayOut != nil and snapOut != nil, uses deferred-commit ping-pong: keeps S_before_t0 untouched in
    ## stateData, writes S_final directly to snapOut (skipping snap0 write), and saves replay for t=0..seqLen-2.
    var sK {.hippoShared.}: array[512 * 4, cfloat]
    var sO {.hippoShared.}: array[512 * 4, cfloat]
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
    let rep = cast[ptr UncheckedArray[cfloat]](replayOut)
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
    let replayStepStride = int64((qTokStride + vTokStride + 2'i32 * nVHeads + 3'i32) and (not 3'i32))
    let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vOff)

    var
      r00, r01, r02, r03, r10, r11, r12, r13: cfloat
      r20, r21, r22, r23, r30, r31, r32, r33: cfloat
      r40, r41, r42, r43, r50, r51, r52, r53: cfloat
      r60, r61, r62, r63, r70, r71, r72, r73: cfloat
    dnLoad4Nt(S, colBase + 0'i64, r00, r01, r02, r03)
    dnLoad4Nt(S, colBase + 128'i64, r10, r11, r12, r13)
    dnLoad4Nt(S, colBase + 256'i64, r20, r21, r22, r23)
    dnLoad4Nt(S, colBase + 384'i64, r30, r31, r32, r33)
    dnLoad4Nt(S, colBase + 512'i64, r40, r41, r42, r43)
    dnLoad4Nt(S, colBase + 640'i64, r50, r51, r52, r53)
    dnLoad4Nt(S, colBase + 768'i64, r60, r61, r62, r63)
    dnLoad4Nt(S, colBase + 896'i64, r70, r71, r72, r73)

    let deferPingPong = snapOut != nil and replayOut != nil
    var t = 0'i32
    while t < seqLen:
      let qkBase = t * qTokStride + kh * 128'i32 + kBase
      let vBase = t * vTokStride + h * 128'i32 + vOff
      let gIdx = t * nVHeads + h
      if deferPingPong and t < seqLen - 1'i32 and warpId == 0'i32:
        let sBase = int64(t) * replayStepStride
        if h < nKHeads:
          var rk0, rk1, rk2, rk3: cfloat
          dnLoad4i(k, t * qTokStride + h * 128'i32 + vOff, rk0, rk1, rk2, rk3)
          dnStore4(rep, sBase + int64(h * 128'i32 + vOff), rk0, rk1, rk2, rk3)
        var rv0, rv1, rv2, rv3: cfloat
        dnLoad4i(v, vBase, rv0, rv1, rv2, rv3)
        dnStore4(rep, sBase + int64(qTokStride + h * 128'i32 + vOff), rv0, rv1, rv2, rv3)
        if lane == 0'i32:
          rep[sBase + int64(qTokStride + vTokStride + h)] = gate[gIdx]
          rep[sBase + int64(qTokStride + vTokStride + nVHeads + h)] = beta[gIdx]
      let doSnap = (snapOut != nil) and (not deferPingPong) and (t < seqLen - 1'i32)
      let snapBase = int64(t) * stateTotalElems + colBase
      dn128F4Step(sK, sO, S, q, k, v, gate, beta, z, nw, o,
                  r00, r01, r02, r03, r10, r11, r12, r13,
                  r20, r21, r22, r23, r30, r31, r32, r33,
                  r40, r41, r42, r43, r50, r51, r52, r53,
                  r60, r61, r62, r63, r70, r71, r72, r73,
                  colBase, qkBase, vBase, gIdx, warpId, lane, vOff,
                  qScale, eps, useSigmoidFlag, storeSInline = false,
                  snap, doSnap, snapBase)
      t = t + 1'i32

    let dstS = if deferPingPong: snap else: S
    template wrFinal(a0, a1, a2, a3: cfloat, rowOff: static[int64]) =
      dnStore4Nt(dstS, colBase + rowOff, a0, a1, a2, a3)
    wrFinal(r00, r01, r02, r03, 0'i64);   wrFinal(r10, r11, r12, r13, 128'i64)
    wrFinal(r20, r21, r22, r23, 256'i64); wrFinal(r30, r31, r32, r33, 384'i64)
    wrFinal(r40, r41, r42, r43, 512'i64); wrFinal(r50, r51, r52, r53, 640'i64)
    wrFinal(r60, r61, r62, r63, 768'i64); wrFinal(r70, r71, r72, r73, 896'i64)

  proc deltaNetReplay128FromSnap0Kernel(
    stateData, snap0Data, replayData: ptr cfloat,
    nKHeads, nVHeads, nReplay: cint
  ) {.exportc, codegenDecl: "__global__ __launch_bounds__(512, 1) $# $#$#".} =
    ## Restore DeltaNet 128x128 state from snap0 and replay nReplay steps in registers (bit-exact with full snapshots).
    var sK {.hippoShared.}: array[512 * 4, cfloat]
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
    let snap0 = cast[ptr UncheckedArray[cfloat]](snap0Data)
    let rep = cast[ptr UncheckedArray[cfloat]](replayData)
    let qTokStride = nKHeads * 128'i32
    let vTokStride = nVHeads * 128'i32
    let replayStepStride = int64((qTokStride + vTokStride + 2'i32 * nVHeads + 3'i32) and (not 3'i32))
    let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vOff)
    let wSlot4 = int(warpId * 32'i32 + lane) * 4

    var
      r00, r01, r02, r03, r10, r11, r12, r13: cfloat
      r20, r21, r22, r23, r30, r31, r32, r33: cfloat
      r40, r41, r42, r43, r50, r51, r52, r53: cfloat
      r60, r61, r62, r63, r70, r71, r72, r73: cfloat
    dnLoad4Nt(snap0, colBase + 0'i64, r00, r01, r02, r03)
    dnLoad4Nt(snap0, colBase + 128'i64, r10, r11, r12, r13)
    dnLoad4Nt(snap0, colBase + 256'i64, r20, r21, r22, r23)
    dnLoad4Nt(snap0, colBase + 384'i64, r30, r31, r32, r33)
    dnLoad4Nt(snap0, colBase + 512'i64, r40, r41, r42, r43)
    dnLoad4Nt(snap0, colBase + 640'i64, r50, r51, r52, r53)
    dnLoad4Nt(snap0, colBase + 768'i64, r60, r61, r62, r63)
    dnLoad4Nt(snap0, colBase + 896'i64, r70, r71, r72, r73)

    var s = 0'i32
    while s < nReplay:
      let sBase = int64(s) * replayStepStride
      let kIdx = sBase + int64(kh * 128'i32 + kBase)
      let vIdx = sBase + int64(qTokStride + h * 128'i32 + vOff)
      var k0, k1, k2, k3, k4, k5, k6, k7: cfloat
      dnLoad4(rep, kIdx, k0, k1, k2, k3)
      dnLoad4(rep, kIdx + 4'i64, k4, k5, k6, k7)
      var v0, v1, v2, v3: cfloat
      dnLoad4(rep, vIdx, v0, v1, v2, v3)

      let kv0 = hippoFmaf(r00, k0, hippoFmaf(r10, k1, hippoFmaf(r20, k2, hippoFmaf(r30, k3,
                hippoFmaf(r40, k4, hippoFmaf(r50, k5, hippoFmaf(r60, k6, r70 * k7)))))))
      let kv1 = hippoFmaf(r01, k0, hippoFmaf(r11, k1, hippoFmaf(r21, k2, hippoFmaf(r31, k3,
                hippoFmaf(r41, k4, hippoFmaf(r51, k5, hippoFmaf(r61, k6, r71 * k7)))))))
      let kv2 = hippoFmaf(r02, k0, hippoFmaf(r12, k1, hippoFmaf(r22, k2, hippoFmaf(r32, k3,
                hippoFmaf(r42, k4, hippoFmaf(r52, k5, hippoFmaf(r62, k6, r72 * k7)))))))
      let kv3 = hippoFmaf(r03, k0, hippoFmaf(r13, k1, hippoFmaf(r23, k2, hippoFmaf(r33, k3,
                hippoFmaf(r43, k4, hippoFmaf(r53, k5, hippoFmaf(r63, k6, r73 * k7)))))))
      dnLdsStore4(sK, wSlot4, kv0, kv1, kv2, kv3)
      hippoSyncthreads()

      let decay = hippoExpf(rep[sBase + int64(qTokStride + vTokStride + h)])
      let b = rep[sBase + int64(qTokStride + vTokStride + nVHeads + h)]
      var sk0, sk1, sk2, sk3: cfloat
      dnSum16F4(sK, lane, sk0, sk1, sk2, sk3)
      let d0 = b * (v0 - sk0 * decay)
      let d1 = b * (v1 - sk1 * decay)
      let d2 = b * (v2 - sk2 * decay)
      let d3 = b * (v3 - sk3 * decay)

      template updR(a0, a1, a2, a3: var cfloat, kv: cfloat) =
        a0 = hippoFmaf(kv, d0, decay * a0)
        a1 = hippoFmaf(kv, d1, decay * a1)
        a2 = hippoFmaf(kv, d2, decay * a2)
        a3 = hippoFmaf(kv, d3, decay * a3)
      updR(r00, r01, r02, r03, k0); updR(r10, r11, r12, r13, k1)
      updR(r20, r21, r22, r23, k2); updR(r30, r31, r32, r33, k3)
      updR(r40, r41, r42, r43, k4); updR(r50, r51, r52, r53, k5)
      updR(r60, r61, r62, r63, k6); updR(r70, r71, r72, r73, k7)
      s = s + 1'i32
      if s < nReplay:
        hippoSyncthreads()

    template wrFinal(a0, a1, a2, a3: cfloat, rowOff: static[int64]) =
      dnStore4Nt(S, colBase + rowOff, a0, a1, a2, a3)
    wrFinal(r00, r01, r02, r03, 0'i64);   wrFinal(r10, r11, r12, r13, 128'i64)
    wrFinal(r20, r21, r22, r23, 256'i64); wrFinal(r30, r31, r32, r33, 384'i64)
    wrFinal(r40, r41, r42, r43, 512'i64); wrFinal(r50, r51, r52, r53, 640'i64)
    wrFinal(r60, r61, r62, r63, 768'i64); wrFinal(r70, r71, r72, r73, 896'i64)
  {.pop.}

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
                                     outFp16: ptr uint16,
                                     nVHeads, seqLen: cint, eps: cfloat,
                                     useSigmoidFlag, inFp16Flag, zFp16Flag: cint) {.hippoGlobal.} =
    ## 4 warps per block (128T): zero-LDS RMSNorm + fast sigmoid/SiLU gate on 128-dim heads (optional FP16 in/z/out).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let idx = cint(blockIdx.x) * 4'i32 + warpId
    if idx >= nVHeads * seqLen:
      return
    let o = cast[ptr UncheckedArray[cfloat]](outData)
    let z = cast[ptr UncheckedArray[cfloat]](zData)
    let nw = cast[ptr UncheckedArray[cfloat]](normW)
    let base = idx * 128'i32 + lane * 4'i32
    var v0, v1, v2, v3, z0, z1, z2, z3, w0, w1, w2, w3: cfloat
    if inFp16Flag != 0'i32:
      let o16In = cast[ptr UncheckedArray[uint16]](outData)
      let pv = cast[ptr uint64](addr o16In[base])[]
      when HippoRuntime == "CUDA" and declared(wmmaUnpackHalf4F32Dev):
        wmmaUnpackHalf4F32Dev(pv, addr v0, addr v1, addr v2, addr v3)
      else:
        v0 = hippoHalfToFloat(uint16(pv and 0xFFFF'u64))
        v1 = hippoHalfToFloat(uint16((pv shr 16'u64) and 0xFFFF'u64))
        v2 = hippoHalfToFloat(uint16((pv shr 32'u64) and 0xFFFF'u64))
        v3 = hippoHalfToFloat(uint16(pv shr 48'u64))
    else:
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr o[base], v0, v1, v2, v3)
      else:
        v0 = o[base]; v1 = o[base + 1'i32]; v2 = o[base + 2'i32]; v3 = o[base + 3'i32]
    if zFp16Flag != 0'i32:
      let z16 = cast[ptr UncheckedArray[uint16]](zData)
      let pz = cast[ptr uint64](addr z16[base])[]
      when HippoRuntime == "CUDA" and declared(wmmaUnpackHalf4F32Dev):
        wmmaUnpackHalf4F32Dev(pz, addr z0, addr z1, addr z2, addr z3)
      else:
        z0 = hippoHalfToFloat(uint16(pz and 0xFFFF'u64))
        z1 = hippoHalfToFloat(uint16((pz shr 16'u64) and 0xFFFF'u64))
        z2 = hippoHalfToFloat(uint16((pz shr 32'u64) and 0xFFFF'u64))
        z3 = hippoHalfToFloat(uint16(pz shr 48'u64))
    else:
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr z[base], z0, z1, z2, z3)
      else:
        z0 = z[base]; z1 = z[base + 1'i32]; z2 = z[base + 2'i32]; z3 = z[base + 3'i32]
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr nw[lane * 4'i32], w0, w1, w2, w3)
    else:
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
      when HasWmma16:
        let g = if useSigmoidFlag != 0'i32: wmmaFastSigmoidDev(zz)
                else: wmmaFastSiluDev(zz)
      else:
        let g = if useSigmoidFlag != 0'i32: 1.0'f32 / (1.0'f32 + hippoExpf(-zz))
                else: zz / (1.0'f32 + hippoExpf(-zz))
      vv * invRms * ww * g
    let r0 = applyG(v0, z0, w0)
    let r1 = applyG(v1, z1, w1)
    let r2 = applyG(v2, z2, w2)
    let r3 = applyG(v3, z3, w3)
    if outFp16 != nil:
      let o16 = cast[ptr UncheckedArray[uint16]](outFp16)
      when HasWmma16:
        cast[ptr uint64](addr o16[base])[] = wmmaPackHalf4Dev(r0, r1, r2, r3)
      else:
        let p0 = uint64(hippoFloatToHalf(r0)) or (uint64(hippoFloatToHalf(r1)) shl 16'u64) or
                 (uint64(hippoFloatToHalf(r2)) shl 32'u64) or (uint64(hippoFloatToHalf(r3)) shl 48'u64)
        cast[ptr uint64](addr o16[base])[] = p0
    else:
      o[base + 0'i32] = r0
      o[base + 1'i32] = r1
      o[base + 2'i32] = r2
      o[base + 3'i32] = r3

  # Opt #72A: 2-Stage Chunkwise WY-Representation (C=16) 16x16x16 WMMA Gated DeltaNet prefill.
  # Stage 1 runs 100% parallel across (nVHeads, nChunks); Stage 2 keeps S[128x16/blk] strictly in
  # 16 scalar VGPRs (zero S LDS, zero S global writes) and executes pure WMMA state recurrence.
  when HasWmma16:
    const
      DnWyStride128 = 136
      DnWyStride16 = 24
      DnWyStride16C = 16

    template dnWyUnroll8(iSym: untyped, body: untyped) =
      block:
        template stepU(iSym: static int) = body
        stepU(0); stepU(1); stepU(2); stepU(3)
        stepU(4); stepU(5); stepU(6); stepU(7)

    proc deltaNet128WyStage1Kernel(
        wWyOut, u0Out, kDecOut, qDecOut, lqkOut: ptr uint16,
        gDecOut: ptr cfloat,
        qData, kData, vData, gateData, betaData: ptr cfloat,
        nKHeads, nVHeads, seqLen, nChunks, qkvFp16Flag: cint) {.hippoGlobal.} =
      ## Stage 1: parallel across (h, chunkIdx) with compact 18.2KB aliased LDS, warp scan, coalesced U64 kDecT/qDec, and optional FP16 QKV input.
      var sK {.hippoShared16.}: array[16 * DnWyStride128, uint16]
      var sV {.hippoShared16.}: array[16 * DnWyStride128, uint16]
      var sScratch {.hippoShared16.}: array[4352, uint16]
      var sT {.hippoShared16.}: array[16 * DnWyStride16C, uint16]
      var sG {.hippoShared.}: array[16, cfloat]
      var sB {.hippoShared.}: array[16, cfloat]
      var sEg {.hippoShared.}: array[16, cfloat]
      var sEd {.hippoShared.}: array[16, cfloat]
      var sBg {.hippoShared.}: array[16, cfloat]

      # Phase 1 aliases sQ[16*136 u16] + sPart[4*16*16 f32]; Phase 2 aliases sWT[128*16 u16] + sVT[128*16 u16].
      let sQ = cast[ptr UncheckedArray[uint16]](addr sScratch[0])
      let sPart = cast[ptr UncheckedArray[cfloat]](addr sScratch[2176])
      let sWT = cast[ptr UncheckedArray[uint16]](addr sScratch[0])
      let sVT = cast[ptr UncheckedArray[uint16]](addr sScratch[2048])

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

      let q16 = cast[ptr UncheckedArray[uint16]](qData)
      let k16 = cast[ptr UncheckedArray[uint16]](kData)
      let v16 = cast[ptr UncheckedArray[uint16]](vData)
      if qkvFp16Flag != 0'i32:
        let ti0 = tid shr 4'i32
        let col0 = (tid and 15'i32) * 8'i32
        var xTmp {.noinit.}: WmmaX16Dev
        template ldRow16(tiVal: cint) =
          block:
            let dstOff = int(tiVal) * DnWyStride128 + int(col0)
            let ok = if tiVal < cLen: 1'i32 else: 0'i32
            let qkSrc = (tBase + tiVal) * qTokStride + kh * 128'i32 + col0
            let vSrc = (tBase + tiVal) * vTokStride + h * 128'i32 + col0
            wmmaLoad16BOutDev(addr xTmp, addr q16[qkSrc], ok)
            wmmaStore16BToLdsDev(addr sQ[dstOff], addr xTmp)
            wmmaLoad16BOutDev(addr xTmp, addr k16[qkSrc], ok)
            wmmaStore16BToLdsDev(addr sK[dstOff], addr xTmp)
            wmmaLoad16BOutDev(addr xTmp, addr v16[vSrc], ok)
            wmmaStore16BToLdsDev(addr sV[dstOff], addr xTmp)
        ldRow16(ti0)
        ldRow16(ti0 + 8'i32)
      else:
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
            wmmaStoreHalf4U64(sQ, dstOff, a0, a1, a2, a3)
            dnLoad4(k, int64(qkSrc), a0, a1, a2, a3)
            wmmaStoreHalf4U64(sK, dstOff, a0, a1, a2, a3)
            dnLoad4(v, int64(vSrc), a0, a1, a2, a3)
            wmmaStoreHalf4U64(sV, dstOff, a0, a1, a2, a3)
          else:
            cast[ptr uint64](addr sQ[dstOff])[] = 0'u64
            cast[ptr uint64](addr sK[dstOff])[] = 0'u64
            cast[ptr uint64](addr sV[dstOff])[] = 0'u64
          idx = idx + 128'i32
      hippoSyncthreads()

      block:
        let isQK = warpId shr 1'i32
        let kHalf = (warpId and 1'i32) * 64'i32
        var acc = hippoWmmaZeroF32()
        template stepG4(ko: static int) =
          var fA {.noinit.}: HippoWmmaTileFrag
          var fB {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fB, addr sK[int(kHalf) + ko], DnWyStride128, lane16)
          if isQK == 0'i32: fA = fB
          else: wmmaLoadTile16(fA, addr sQ[int(kHalf) + ko], DnWyStride128, lane16)
          acc = wmmaMmaNative(fA, fB, acc)
        stepG4(0); stepG4(16); stepG4(32); stepG4(48)
        let wBase = int(warpId) * 256
        when HippoRuntime == "CUDA":
          let cg = lane shr 2'i32
          let ct2 = (lane and 3'i32) shl 1'i32
          let r0Off = wBase + int(cg) * 16 + int(ct2)
          let r1Off = r0Off + 8 * 16
          sPart[r0Off] = hippoWmmaGetF32(acc, 0); sPart[r0Off + 1] = hippoWmmaGetF32(acc, 1)
          sPart[r1Off] = hippoWmmaGetF32(acc, 2); sPart[r1Off + 1] = hippoWmmaGetF32(acc, 3)
          sPart[r0Off + 8] = hippoWmmaGetF32(acc, 4); sPart[r0Off + 9] = hippoWmmaGetF32(acc, 5)
          sPart[r1Off + 8] = hippoWmmaGetF32(acc, 6); sPart[r1Off + 9] = hippoWmmaGetF32(acc, 7)
        else:
          wmmaFinalizeAcc(acc)
          dnWyUnroll8(i):
            let m = laneHi + cint(i * 2)
            sPart[wBase + int(m) * 16 + int(lane16)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()

      let lqkDst = cast[ptr UncheckedArray[uint16]](lqkOut)
      let lqkBase = (int(h) * int(nChunks) + int(cIdx)) * 256
      if tid < 64'i32:
        let m = tid shr 2'i32
        let n4 = (tid and 3'i32) * 4'i32
        let off4 = int(m) * 16 + int(n4)
        let gM = sG[m]
        let bM = sB[m]
        template doLqkElem(k: static int, lqOut: var cfloat) =
          block:
            let n = n4 + cint(k)
            let off = off4 + k
            let kk = sPart[off] + sPart[256 + off]
            let qk = sPart[512 + off] + sPart[768 + off]
            let dec = if m >= n and m < cLen: hippoExpf(gM - sG[n]) else: 0.0'f32
            sPart[off] = if m > n and m < cLen: bM * dec * kk
                         elif m == n: 1.0'f32
                         else: 0.0'f32
            lqOut = dec * qk
        var l0, l1, l2, l3: cfloat
        doLqkElem(0, l0); doLqkElem(1, l1); doLqkElem(2, l2); doLqkElem(3, l3)
        cast[ptr uint64](addr lqkDst[lqkBase + off4])[] = wmmaPackHalf4Dev(l0, l1, l2, l3)
      hippoSyncthreads()

      let kDecDst = cast[ptr UncheckedArray[uint16]](kDecOut)
      let qDecDst = cast[ptr UncheckedArray[uint16]](qDecOut)
      let chunkElemBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 2048'i64
      if warpId == 0'i32:
        if lane < 16'i32:
          let j = lane
          var r = 0'i32
          while r < 16'i32:
            var tv = 0.0'f32
            if r == j: tv = 1.0'f32
            elif r > j:
              var sum = 0.0'f32
              var p = j
              while p < r:
                sum = hippoFmaf(sPart[int(r) * 16 + int(p)],
                                sPart[256 + int(p) * 16 + int(j)], sum)
                p = p + 1'i32
              tv = -sum
            sPart[256 + int(r) * 16 + int(j)] = tv
            sT[int(r) * DnWyStride16C + int(j)] = hippoFloatToHalf(tv)
            r = r + 1'i32
      else:
        let subTid = tid - 32'i32
        var qIdx = subTid
        while qIdx < 512'i32:
          let ti = qIdx shr 5'i32
          let col = (qIdx and 31'i32) * 4'i32
          let off = int(ti) * DnWyStride128 + int(col)
          let eg = sEg[ti]
          let pq = cast[ptr uint64](addr sQ[off])[]
          when HippoRuntime == "CUDA" and declared(wmmaUnpackHalf4F32Dev):
            var q0, q1, q2, q3: cfloat
            wmmaUnpackHalf4F32Dev(pq, addr q0, addr q1, addr q2, addr q3)
            cast[ptr uint64](addr qDecDst[chunkElemBase + int64(ti) * 128'i64 + int64(col)])[] =
              wmmaPackHalf4Dev(q0 * eg, q1 * eg, q2 * eg, q3 * eg)
          else:
            cast[ptr uint64](addr qDecDst[chunkElemBase + int64(ti) * 128'i64 + int64(col)])[] = wmmaPackHalf4Dev(
              hippoHalfToFloat(uint16(pq and 0xFFFF'u64)) * eg,
              hippoHalfToFloat(uint16((pq shr 16'u64) and 0xFFFF'u64)) * eg,
              hippoHalfToFloat(uint16((pq shr 32'u64) and 0xFFFF'u64)) * eg,
              hippoHalfToFloat(uint16(pq shr 48'u64)) * eg)
          qIdx = qIdx + 96'i32
      hippoSyncthreads()

      # Both sQ and sPart are now dead, so all 128 threads populate aliased sWT/sVT and kDecOut.
      var kIdx = tid
      while kIdx < 512'i32:
        let ki = kIdx shr 2'i32
        let t4 = (kIdx and 3'i32) * 4'i32
        let dstBase = int(ki) * DnWyStride16C + int(t4)
        let kv0 = hippoHalfToFloat(sK[int(t4 + 0'i32) * DnWyStride128 + int(ki)])
        let kv1 = hippoHalfToFloat(sK[int(t4 + 1'i32) * DnWyStride128 + int(ki)])
        let kv2 = hippoHalfToFloat(sK[int(t4 + 2'i32) * DnWyStride128 + int(ki)])
        let kv3 = hippoHalfToFloat(sK[int(t4 + 3'i32) * DnWyStride128 + int(ki)])
        wmmaStoreHalf4U64(sWT, dstBase,
          kv0 * sBg[t4 + 0'i32], kv1 * sBg[t4 + 1'i32],
          kv2 * sBg[t4 + 2'i32], kv3 * sBg[t4 + 3'i32])
        wmmaStoreHalf4U64(sVT, dstBase,
          hippoHalfToFloat(sV[int(t4 + 0'i32) * DnWyStride128 + int(ki)]) * sB[t4 + 0'i32],
          hippoHalfToFloat(sV[int(t4 + 1'i32) * DnWyStride128 + int(ki)]) * sB[t4 + 1'i32],
          hippoHalfToFloat(sV[int(t4 + 2'i32) * DnWyStride128 + int(ki)]) * sB[t4 + 2'i32],
          hippoHalfToFloat(sV[int(t4 + 3'i32) * DnWyStride128 + int(ki)]) * sB[t4 + 3'i32])
        cast[ptr uint64](addr kDecDst[chunkElemBase + int64(ki) * 16'i64 + int64(t4)])[] = wmmaPackHalf4Dev(
          kv0 * sEd[t4 + 0'i32], kv1 * sEd[t4 + 1'i32],
          kv2 * sEd[t4 + 2'i32], kv3 * sEd[t4 + 3'i32])
        kIdx = kIdx + 128'i32
      hippoSyncthreads()

      let wWyDst = cast[ptr UncheckedArray[uint16]](wWyOut)
      let u0Dst = cast[ptr UncheckedArray[uint16]](u0Out)
      var fT {.noinit.}: HippoWmmaTileFrag
      wmmaLoadTile16(fT, addr sT[0], DnWyStride16C, lane16)
      var fB0 {.noinit.}: HippoWmmaTileFrag
      var fB1 {.noinit.}: HippoWmmaTileFrag
      let k0Tile = int(kWarpBase) * DnWyStride16C
      let k1Tile = int(kWarpBase + 16'i32) * DnWyStride16C
      wmmaLoadTile16(fB0, addr sWT[k0Tile], DnWyStride16C, lane16)
      wmmaLoadTile16(fB1, addr sWT[k1Tile], DnWyStride16C, lane16)
      var w0 = wmmaMmaNative(fT, fB0, hippoWmmaZeroF32())
      var w1 = wmmaMmaNative(fT, fB1, hippoWmmaZeroF32())
      when HippoRuntime != "CUDA":
        wmmaFinalizeAcc(w0); wmmaFinalizeAcc(w1)
      wmmaLoadTile16(fB0, addr sVT[k0Tile], DnWyStride16C, lane16)
      wmmaLoadTile16(fB1, addr sVT[k1Tile], DnWyStride16C, lane16)
      var u0 = wmmaMmaNative(fT, fB0, hippoWmmaZeroF32())
      var u1 = wmmaMmaNative(fT, fB1, hippoWmmaZeroF32())
      when HippoRuntime == "CUDA":
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        let r0Base = chunkElemBase + int64(cg) * 128'i64 + int64(kWarpBase + ct2)
        let r1Base = r0Base + 8'i64 * 128'i64
        template stNatOut(dstArr: ptr UncheckedArray[uint16], a0, a1: HippoWmmaFloat8) =
          cast[ptr uint32](addr dstArr[r0Base])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a0, 0), hippoWmmaGetF32(a0, 1))
          cast[ptr uint32](addr dstArr[r0Base + 8'i64])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a0, 4), hippoWmmaGetF32(a0, 5))
          cast[ptr uint32](addr dstArr[r0Base + 16'i64])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a1, 0), hippoWmmaGetF32(a1, 1))
          cast[ptr uint32](addr dstArr[r0Base + 24'i64])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a1, 4), hippoWmmaGetF32(a1, 5))
          cast[ptr uint32](addr dstArr[r1Base])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a0, 2), hippoWmmaGetF32(a0, 3))
          cast[ptr uint32](addr dstArr[r1Base + 8'i64])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a0, 6), hippoWmmaGetF32(a0, 7))
          cast[ptr uint32](addr dstArr[r1Base + 16'i64])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a1, 2), hippoWmmaGetF32(a1, 3))
          cast[ptr uint32](addr dstArr[r1Base + 24'i64])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a1, 6), hippoWmmaGetF32(a1, 7))
        stNatOut(wWyDst, w0, w1)
        stNatOut(u0Dst, u0, u1)
      else:
        wmmaFinalizeAcc(u0); wmmaFinalizeAcc(u1)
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
        nVHeads, seqLen, nChunks: cint, qScale: cfloat, outRawFp16Flag: cint) {.hippoGlobal.} =
      ## Stage 2: Pure WMMA state recurrence with transposed sKdT/sU16T & LDS-cached sLq (0 ds_load_u16).
      var sW {.hippoShared16.}: array[16 * DnWyStride128, uint16]
      var sQ {.hippoShared16.}: array[16 * DnWyStride128, uint16]
      var sKdT {.hippoShared16.}: array[128 * DnWyStride16, uint16]
      var sU16T {.hippoShared16.}: array[16 * DnWyStride16, uint16]
      var sLq {.hippoShared16.}: array[16 * DnWyStride16, uint16]
      var sPart {.hippoShared.}: array[4 * 16 * DnWyStride16, cfloat]
      var sV {.hippoShared.}: array[16 * DnWyStride16, cfloat]

      let vBlk = cint(blockIdx.x)
      let h = cint(blockIdx.y)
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
      when HippoRuntime == "CUDA":
        # Opt #178: Keep S^T[v, k] directly in native CUDA m16n8k16 accumulator layout across all chunks
        # (eliminates all 72 warp shuffles/chunk: zero packS8, zero packTileFromHalf16, zero wmmaFinalizeAcc).
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        template loadS8Cuda(kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
          let v0 = int64(vBase + cg)
          let v1 = int64(vBase + cg + 8'i32)
          r0 = S[stateBase + int64(kOff + ct2) * 128'i64 + v0]
          r1 = S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v0]
          r2 = S[stateBase + int64(kOff + ct2) * 128'i64 + v1]
          r3 = S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v1]
          r4 = S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v0]
          r5 = S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v0]
          r6 = S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v1]
          r7 = S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v1]
        loadS8Cuda(kWarpBase, sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7)
        loadS8Cuda(kWarpBase + 16'i32, sH0, sH1, sH2, sH3, sH4, sH5, sH6, sH7)
      else:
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
            let fp = cast[ptr UncheckedArray[uint32]](addr fragB)
            template pPair(idx: static int, v: cfloat) =
              let oth = hippoShflXor(v, 16'i32)
              let ev = if laneHi == 0'i32: v else: oth
              let od = if laneHi == 0'i32: oth else: v
              fp[idx] = wmmaPackHalf2Dev(ev, od)
            pPair(0, r0); pPair(1, r1); pPair(2, r2); pPair(3, r3)
            pPair(4, r4); pPair(5, r5); pPair(6, r6); pPair(7, r7)

      let wBase = int(warpId) * 16 * DnWyStride16
      var cIdx = 0'i32
      while cIdx < nChunks:
        let tBase = cIdx * 16'i32
        let cLen = min(16'i32, seqLen - tBase)
        let chunkBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 2048'i64

        when HippoRuntime == "CUDA":
          var tmp16 {.noinit.}: WmmaX16Dev
          var idx = tid
          while idx < 256'i32:
            let ti = idx shr 4'i32
            let col = (idx and 15'i32) * 8'i32
            let dstOff = int(ti) * DnWyStride128 + int(col)
            let srcOff = chunkBase + int64(ti) * 128'i64 + int64(col)
            wmmaLoad16BOutDev(addr tmp16, addr wWy[srcOff], 1'i32)
            wmmaStore16BToLdsDev(addr sW[dstOff], addr tmp16)
            wmmaLoad16BOutDev(addr tmp16, addr qDec[srcOff], 1'i32)
            wmmaStore16BToLdsDev(addr sQ[dstOff], addr tmp16)
            let kdRow = idx shr 1'i32
            let kdCol = (idx and 1'i32) * 8'i32
            wmmaLoad16BOutDev(addr tmp16, addr kDec[chunkBase + int64(kdRow) * 16'i64 + int64(kdCol)], 1'i32)
            wmmaStore16BToLdsDev(addr sKdT[int(kdRow) * DnWyStride16 + int(kdCol)], addr tmp16)
            idx = idx + 128'i32
          if tid < 64'i32:
            let lqRow = tid shr 2'i32
            let lqCol = (tid and 3'i32) * 4'i32
            let lqBase = (int(h) * int(nChunks) + int(cIdx)) * 256
            cast[ptr uint64](addr sLq[int(lqRow) * DnWyStride16 + int(lqCol)])[] =
              cast[ptr uint64](addr lqk[lqBase + int(lqRow) * 16 + int(lqCol)])[]
            let pu = cast[ptr uint64](addr u0A[chunkBase + int64(lqRow) * 128'i64 + int64(vBase + lqCol)])[]
            var u0v, u1v, u2v, u3v: cfloat
            when declared(wmmaUnpackHalf4F32Dev):
              wmmaUnpackHalf4F32Dev(pu, addr u0v, addr u1v, addr u2v, addr u3v)
            else:
              u0v = hippoHalfToFloat(uint16(pu and 0xFFFF'u64))
              u1v = hippoHalfToFloat(uint16((pu shr 16'u64) and 0xFFFF'u64))
              u2v = hippoHalfToFloat(uint16((pu shr 32'u64) and 0xFFFF'u64))
              u3v = hippoHalfToFloat(uint16(pu shr 48'u64))
            let svOff = int(lqRow) * DnWyStride16 + int(lqCol)
            sV[svOff] = u0v; sV[svOff + 1] = u1v; sV[svOff + 2] = u2v; sV[svOff + 3] = u3v
        else:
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

        when HippoRuntime == "CUDA":
          let fBS0 = cCudaPackFrag4FromNativeAcc(sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7)
          let fBS1 = cCudaPackFrag4FromNativeAcc(sH0, sH1, sH2, sH3, sH4, sH5, sH6, sH7)
        else:
          var fBS0Raw {.noinit.}: HippoWmmaHalf16
          var fBS1Raw {.noinit.}: HippoWmmaHalf16
          packS8(sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7, fBS0Raw)
          packS8(sH0, sH1, sH2, sH3, sH4, sH5, sH6, sH7, fBS1Raw)
          let fBS0 = wmmaPackTileFromHalf16(fBS0Raw)
          let fBS1 = wmmaPackTileFromHalf16(fBS1Raw)

        var fA0 {.noinit.}: HippoWmmaTileFrag
        var fA1 {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fA0, addr sW[int(kWarpBase)], DnWyStride128, lane16)
        wmmaLoadTile16(fA1, addr sW[int(kWarpBase) + 16], DnWyStride128, lane16)
        var wsAcc = wmmaMmaNative(fA0, fBS0, hippoWmmaZeroF32())
        wsAcc = wmmaMmaNative(fA1, fBS1, wsAcc)
        when HippoRuntime != "CUDA":
          wmmaFinalizeAcc(wsAcc)

        wmmaLoadTile16(fA0, addr sQ[int(kWarpBase)], DnWyStride128, lane16)
        wmmaLoadTile16(fA1, addr sQ[int(kWarpBase) + 16], DnWyStride128, lane16)
        var qsAcc = wmmaMmaNative(fA0, fBS0, hippoWmmaZeroF32())
        qsAcc = wmmaMmaNative(fA1, fBS1, qsAcc)
        when HippoRuntime != "CUDA":
          wmmaFinalizeAcc(qsAcc)

        when HippoRuntime == "CUDA":
          template storeNativeToSmem(arr: untyped, baseOff: int, accV: HippoWmmaFloat8) =
            let r0Off = baseOff + int(cg) * DnWyStride16 + int(ct2)
            let r1Off = baseOff + int(cg + 8'i32) * DnWyStride16 + int(ct2)
            arr[r0Off] = hippoWmmaGetF32(accV, 0); arr[r0Off + 1] = hippoWmmaGetF32(accV, 1)
            arr[r1Off] = hippoWmmaGetF32(accV, 2); arr[r1Off + 1] = hippoWmmaGetF32(accV, 3)
            arr[r0Off + 8] = hippoWmmaGetF32(accV, 4); arr[r0Off + 9] = hippoWmmaGetF32(accV, 5)
            arr[r1Off + 8] = hippoWmmaGetF32(accV, 6); arr[r1Off + 9] = hippoWmmaGetF32(accV, 7)
          storeNativeToSmem(sPart, wBase, wsAcc)
        else:
          dnWyUnroll8(i):
            let m = laneHi + cint(i * 2)
            sPart[wBase + int(m) * DnWyStride16 + int(lane16)] = hippoWmmaGetF32(wsAcc, i)
        hippoSyncthreads()

        var ui2 = tid
        while ui2 < 256'i32:
          let ti = ui2 shr 4'i32; let vc = ui2 and 15'i32
          let off = int(ti) * DnWyStride16 + int(vc)
          let wsTot = (sPart[off] + sPart[16 * DnWyStride16 + off]) +
                      (sPart[32 * DnWyStride16 + off] + sPart[48 * DnWyStride16 + off])
          sU16T[int(vc) * DnWyStride16 + int(ti)] = hippoFloatToHalf(sV[off] - wsTot)
          ui2 = ui2 + 128'i32
        hippoSyncthreads()

        when HippoRuntime == "CUDA":
          storeNativeToSmem(sPart, wBase, qsAcc)
        else:
          dnWyUnroll8(i):
            let m = laneHi + cint(i * 2)
            sPart[wBase + int(m) * DnWyStride16 + int(lane16)] = hippoWmmaGetF32(qsAcc, i)

        var fBU {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16(fBU, addr sU16T[0], DnWyStride16, lane16)
        var fKd0 {.noinit.}: HippoWmmaTileFrag
        var fKd1 {.noinit.}: HippoWmmaTileFrag
        let kd0Tile = int(kWarpBase) * DnWyStride16
        let kd1Tile = int(kWarpBase + 16'i32) * DnWyStride16
        wmmaLoadTile16(fKd0, addr sKdT[kd0Tile], DnWyStride16, lane16)
        wmmaLoadTile16(fKd1, addr sKdT[kd1Tile], DnWyStride16, lane16)
        when HippoRuntime == "CUDA":
          var dS0 = wmmaMmaNative(fBU, fKd0, hippoWmmaZeroF32())
          var dS1 = wmmaMmaNative(fBU, fKd1, hippoWmmaZeroF32())
        else:
          var dS0 = wmmaMmaNative(fKd0, fBU, hippoWmmaZeroF32())
          var dS1 = wmmaMmaNative(fKd1, fBU, hippoWmmaZeroF32())
          wmmaFinalizeAcc(dS0); wmmaFinalizeAcc(dS1)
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
          var fLq {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16(fLq, addr sLq[0], DnWyStride16, lane16)
          var oIntra = wmmaMmaNative(fLq, fBU, hippoWmmaZeroF32())
          when HippoRuntime == "CUDA":
            storeNativeToSmem(sV, 0, oIntra)
          else:
            wmmaFinalizeAcc(oIntra)
            dnWyUnroll8(i):
              let m = laneHi + cint(i * 2)
              sV[int(m) * DnWyStride16 + int(lane16)] = hippoWmmaGetF32(oIntra, i)
        hippoSyncthreads()

        let o16 = cast[ptr UncheckedArray[uint16]](outRawData)
        if outRawFp16Flag != 0'i32:
          if tid < 64'i32:
            let ti = tid shr 2'i32
            let vc4 = (tid and 3'i32) * 4'i32
            if ti < cLen:
              let off0 = int(ti) * DnWyStride16 + int(vc4)
              template outVal(k: static int): cfloat =
                qScale * (((sPart[off0 + k] + sPart[16 * DnWyStride16 + off0 + k]) +
                           (sPart[32 * DnWyStride16 + off0 + k] + sPart[48 * DnWyStride16 + off0 + k])) + sV[off0 + k])
              let oIdx = (tBase + ti) * vTokStride + h * 128'i32 + vBase + vc4
              cast[ptr uint64](addr o16[oIdx])[] = wmmaPackHalf4Dev(outVal(0), outVal(1), outVal(2), outVal(3))
        else:
          var oi = tid
          while oi < 256'i32:
            let ti = oi shr 4'i32; let vc = oi and 15'i32
            if ti < cLen:
              let off = int(ti) * DnWyStride16 + int(vc)
              let qsTot = (sPart[off] + sPart[16 * DnWyStride16 + off]) +
                          (sPart[32 * DnWyStride16 + off] + sPart[48 * DnWyStride16 + off])
              let ov = qScale * (qsTot + sV[off])
              let oIdx = (tBase + ti) * vTokStride + h * 128'i32 + vBase + vc
              o[oIdx] = ov
            oi = oi + 128'i32
        hippoSyncthreads()
        cIdx = cIdx + 1'i32

      when HippoRuntime == "CUDA":
        template storeS8Cuda(kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: cfloat) =
          let v0 = int64(vBase + cg)
          let v1 = int64(vBase + cg + 8'i32)
          S[stateBase + int64(kOff + ct2) * 128'i64 + v0] = r0
          S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v0] = r1
          S[stateBase + int64(kOff + ct2) * 128'i64 + v1] = r2
          S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v1] = r3
          S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v0] = r4
          S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v0] = r5
          S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v1] = r6
          S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v1] = r7
        storeS8Cuda(kWarpBase, sL0, sL1, sL2, sL3, sL4, sL5, sL6, sL7)
        storeS8Cuda(kWarpBase + 16'i32, sH0, sH1, sH2, sH3, sH4, sH5, sH6, sH7)
      else:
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

    {.push stackTrace: off, checks: off.}
    proc deltaNet128WyStage2V32Kernel(
        stateData, outRawData: ptr cfloat,
        wWyIn, u0In, kDecIn, qDecIn, lqkIn: ptr uint16,
        gDecIn: ptr cfloat,
        nVHeads, seqLen, nChunks: cint, qScale: cfloat, outRawFp16Flag: cint)
        {.exportc, codegenDecl: "__global__ __launch_bounds__(128, 1) $# $#$#".} =
      ## Opt #90 Stage 2 V32: grid=(4, nVHeads) L2 sharing + aliased 19.2 KB LDS for 6 blocks/WGP occupancy.
      var sBuf {.hippoShared16.}: array[32 * DnWyStride128, uint16]
      var sKdT {.hippoShared16.}: array[128 * DnWyStride16, uint16]
      var sLq {.hippoShared16.}: array[16 * DnWyStride16, uint16]
      var sU16T0 {.hippoShared16.}: array[16 * DnWyStride16, uint16]
      var sU16T1 {.hippoShared16.}: array[16 * DnWyStride16, uint16]
      var sV0 {.hippoShared.}: array[16 * 16, cfloat]
      var sV1 {.hippoShared.}: array[16 * 16, cfloat]
      let sW = cast[ptr UncheckedArray[uint16]](addr sBuf[0])
      let sQ = cast[ptr UncheckedArray[uint16]](addr sBuf[16 * DnWyStride128])
      let sPart0 = cast[ptr UncheckedArray[cfloat]](addr sBuf[0])
      let sPart1 = cast[ptr UncheckedArray[cfloat]](addr sBuf[4 * 16 * 16 * 2])

      let vBlk = cint(blockIdx.x)
      let h = cint(blockIdx.y)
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
          let fp = cast[ptr UncheckedArray[uint32]](addr fragB)
          template pPair(idx: static int, v: cfloat) =
            let oth = hippoShflXor(v, 16'i32)
            let ev = if laneHi == 0'i32: v else: oth
            let od = if laneHi == 0'i32: oth else: v
            fp[idx] = wmmaPackHalf2Dev(ev, od)
          pPair(0, r0); pPair(1, r1); pPair(2, r2); pPair(3, r3)
          pPair(4, r4); pPair(5, r5); pPair(6, r6); pPair(7, r7)

      let wBase = int(warpId) * 256
      let o16 = cast[ptr UncheckedArray[uint16]](outRawData)
      let ti0 = tid shr 4'i32
      let col0 = (tid and 15'i32) * 8'i32
      let ti1 = ti0 + 8'i32
      let kdRow0 = tid shr 1'i32
      let kdCol0 = (tid and 1'i32) * 8'i32
      let kdRow1 = kdRow0 + 64'i32

      var cIdx = 0'i32
      while cIdx < nChunks:
        let tBase = cIdx * 16'i32
        let cLen = min(16'i32, seqLen - tBase)
        let chunkBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 2048'i64

        var xTmp {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xTmp, addr wWy[chunkBase + int64(ti0) * 128'i64 + int64(col0)], 1'i32)
        wmmaStore16BToLdsDev(addr sW[int(ti0) * DnWyStride128 + int(col0)], addr xTmp)
        wmmaLoad16BOutDev(addr xTmp, addr wWy[chunkBase + int64(ti1) * 128'i64 + int64(col0)], 1'i32)
        wmmaStore16BToLdsDev(addr sW[int(ti1) * DnWyStride128 + int(col0)], addr xTmp)

        wmmaLoad16BOutDev(addr xTmp, addr qDec[chunkBase + int64(ti0) * 128'i64 + int64(col0)], 1'i32)
        wmmaStore16BToLdsDev(addr sQ[int(ti0) * DnWyStride128 + int(col0)], addr xTmp)
        wmmaLoad16BOutDev(addr xTmp, addr qDec[chunkBase + int64(ti1) * 128'i64 + int64(col0)], 1'i32)
        wmmaStore16BToLdsDev(addr sQ[int(ti1) * DnWyStride128 + int(col0)], addr xTmp)

        wmmaLoad16BOutDev(addr xTmp, addr kDec[chunkBase + int64(kdRow0) * 16'i64 + int64(kdCol0)], 1'i32)
        wmmaStore16BToLdsDev(addr sKdT[int(kdRow0) * DnWyStride16 + int(kdCol0)], addr xTmp)
        wmmaLoad16BOutDev(addr xTmp, addr kDec[chunkBase + int64(kdRow1) * 16'i64 + int64(kdCol0)], 1'i32)
        wmmaStore16BToLdsDev(addr sKdT[int(kdRow1) * DnWyStride16 + int(kdCol0)], addr xTmp)

        if tid < 32'i32:
          let lqRow = tid shr 1'i32
          let lqCol = (tid and 1'i32) * 8'i32
          let lqBase = (int(h) * int64(nChunks) + int64(cIdx)) * 256'i64
          wmmaLoad16BOutDev(addr xTmp, addr lqk[lqBase + int64(lqRow) * 16'i64 + int64(lqCol)], 1'i32)
          wmmaStore16BToLdsDev(addr sLq[int(lqRow) * DnWyStride16 + int(lqCol)], addr xTmp)

        if tid < 64'i32:
          let ti = tid shr 2'i32
          let vc4 = (tid and 3'i32) * 4'i32
          let p0 = cast[ptr uint64](addr u0A[chunkBase + int64(ti) * 128'i64 + int64(vBase0 + vc4)])[]
          let p1 = cast[ptr uint64](addr u0A[chunkBase + int64(ti) * 128'i64 + int64(vBase1 + vc4)])[]
          let ui4 = int(ti) * 16 + int(vc4)
          sV0[ui4 + 0] = hippoHalfToFloat(uint16(p0 and 0xFFFF'u64))
          sV0[ui4 + 1] = hippoHalfToFloat(uint16((p0 shr 16'u64) and 0xFFFF'u64))
          sV0[ui4 + 2] = hippoHalfToFloat(uint16((p0 shr 32'u64) and 0xFFFF'u64))
          sV0[ui4 + 3] = hippoHalfToFloat(uint16(p0 shr 48'u64))
          sV1[ui4 + 0] = hippoHalfToFloat(uint16(p1 and 0xFFFF'u64))
          sV1[ui4 + 1] = hippoHalfToFloat(uint16((p1 shr 16'u64) and 0xFFFF'u64))
          sV1[ui4 + 2] = hippoHalfToFloat(uint16((p1 shr 32'u64) and 0xFFFF'u64))
          sV1[ui4 + 3] = hippoHalfToFloat(uint16(p1 shr 48'u64))
        hippoSyncthreads()

        var fA {.noinit.}: HippoWmmaTileFrag
        var fBS0Raw {.noinit.}: HippoWmmaHalf16
        var fBS1Raw {.noinit.}: HippoWmmaHalf16
        var ws0 = hippoWmmaZeroF32(); var ws1 = hippoWmmaZeroF32()
        var qs0 = hippoWmmaZeroF32(); var qs1 = hippoWmmaZeroF32()

        packS8(aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7, fBS0Raw)
        packS8(bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7, fBS1Raw)
        var fBS0 = wmmaPackTileFromHalf16(fBS0Raw)
        var fBS1 = wmmaPackTileFromHalf16(fBS1Raw)
        wmmaLoadTile16(fA, addr sW[int(kWarpBase)], DnWyStride128, lane16)
        ws0 = wmmaMmaNative(fA, fBS0, ws0)
        ws1 = wmmaMmaNative(fA, fBS1, ws1)
        wmmaLoadTile16(fA, addr sQ[int(kWarpBase)], DnWyStride128, lane16)
        qs0 = wmmaMmaNative(fA, fBS0, qs0)
        qs1 = wmmaMmaNative(fA, fBS1, qs1)

        packS8(aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7, fBS0Raw)
        packS8(bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7, fBS1Raw)
        fBS0 = wmmaPackTileFromHalf16(fBS0Raw)
        fBS1 = wmmaPackTileFromHalf16(fBS1Raw)
        wmmaLoadTile16(fA, addr sW[int(kWarpBase) + 16], DnWyStride128, lane16)
        ws0 = wmmaMmaNative(fA, fBS0, ws0)
        ws1 = wmmaMmaNative(fA, fBS1, ws1)
        wmmaLoadTile16(fA, addr sQ[int(kWarpBase) + 16], DnWyStride128, lane16)
        qs0 = wmmaMmaNative(fA, fBS0, qs0)
        qs1 = wmmaMmaNative(fA, fBS1, qs1)
        wmmaFinalizeAcc(ws0); wmmaFinalizeAcc(ws1)
        wmmaFinalizeAcc(qs0); wmmaFinalizeAcc(qs1)
        hippoSyncthreads()

        dnWyUnroll8(i):
          let m = laneHi + cint(i * 2)
          let po = wBase + int(m) * 16 + int(lane16)
          sPart0[po] = hippoWmmaGetF32(ws0, i)
          sPart1[po] = hippoWmmaGetF32(ws1, i)
        hippoSyncthreads()

        var ui = tid
        while ui < 256'i32:
          let ti = ui shr 4'i32; let vc = ui and 15'i32
          let wt0 = (sPart0[ui] + sPart0[256 + ui]) +
                    (sPart0[512 + ui] + sPart0[768 + ui])
          let wt1 = (sPart1[ui] + sPart1[256 + ui]) +
                    (sPart1[512 + ui] + sPart1[768 + ui])
          let toff = int(vc) * DnWyStride16 + int(ti)
          sU16T0[toff] = hippoFloatToHalf(sV0[ui] - wt0)
          sU16T1[toff] = hippoFloatToHalf(sV1[ui] - wt1)
          ui = ui + 128'i32
        hippoSyncthreads()

        dnWyUnroll8(i):
          let m = laneHi + cint(i * 2)
          let po = wBase + int(m) * 16 + int(lane16)
          sPart0[po] = hippoWmmaGetF32(qs0, i)
          sPart1[po] = hippoWmmaGetF32(qs1, i)

        let kd0Tile = int(kWarpBase) * DnWyStride16
        let kd1Tile = int(kWarpBase + 16'i32) * DnWyStride16
        let gDecay = gDecA[h * nChunks + cIdx]
        template updS(fKd, fBU: untyped, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
          var dS = wmmaMmaNative(fKd, fBU, hippoWmmaZeroF32())
          wmmaFinalizeAcc(dS)
          r0 = hippoFmaf(r0, gDecay, hippoWmmaGetF32(dS, 0)); r1 = hippoFmaf(r1, gDecay, hippoWmmaGetF32(dS, 1))
          r2 = hippoFmaf(r2, gDecay, hippoWmmaGetF32(dS, 2)); r3 = hippoFmaf(r3, gDecay, hippoWmmaGetF32(dS, 3))
          r4 = hippoFmaf(r4, gDecay, hippoWmmaGetF32(dS, 4)); r5 = hippoFmaf(r5, gDecay, hippoWmmaGetF32(dS, 5))
          r6 = hippoFmaf(r6, gDecay, hippoWmmaGetF32(dS, 6)); r7 = hippoFmaf(r7, gDecay, hippoWmmaGetF32(dS, 7))
        wmmaLoadTile16(fBS0, addr sU16T0[0], DnWyStride16, lane16)
        wmmaLoadTile16(fBS1, addr sU16T1[0], DnWyStride16, lane16)
        wmmaLoadTile16(fA, addr sKdT[kd0Tile], DnWyStride16, lane16)
        updS(fA, fBS0, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
        updS(fA, fBS1, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
        wmmaLoadTile16(fA, addr sKdT[kd1Tile], DnWyStride16, lane16)
        updS(fA, fBS0, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
        updS(fA, fBS1, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)
        if warpId == 0'i32:
          wmmaLoadTile16(fA, addr sLq[0], DnWyStride16, lane16)
          var oI0 = wmmaMmaNative(fA, fBS0, hippoWmmaZeroF32())
          wmmaFinalizeAcc(oI0)
          dnWyUnroll8(i):
            let m = laneHi + cint(i * 2)
            sV0[int(m) * 16 + int(lane16)] = hippoWmmaGetF32(oI0, i)
        elif warpId == 1'i32:
          wmmaLoadTile16(fA, addr sLq[0], DnWyStride16, lane16)
          var oI1 = wmmaMmaNative(fA, fBS1, hippoWmmaZeroF32())
          wmmaFinalizeAcc(oI1)
          dnWyUnroll8(i):
            let m = laneHi + cint(i * 2)
            sV1[int(m) * 16 + int(lane16)] = hippoWmmaGetF32(oI1, i)
        hippoSyncthreads()

        if outRawFp16Flag != 0'i32:
          if tid < 64'i32:
            let ti = tid shr 2'i32
            let vc4 = (tid and 3'i32) * 4'i32
            if ti < cLen:
              let ui4 = int(ti) * 16 + int(vc4)
              let ob = (tBase + ti) * vTokStride + h * 128'i32
              template outVal0(k: static int): cfloat =
                qScale * (((sPart0[ui4 + k] + sPart0[256 + ui4 + k]) +
                           (sPart0[512 + ui4 + k] + sPart0[768 + ui4 + k])) + sV0[ui4 + k])
              template outVal1(k: static int): cfloat =
                qScale * (((sPart1[ui4 + k] + sPart1[256 + ui4 + k]) +
                           (sPart1[512 + ui4 + k] + sPart1[768 + ui4 + k])) + sV1[ui4 + k])
              cast[ptr uint64](addr o16[ob + vBase0 + vc4])[] = wmmaPackHalf4Dev(
                outVal0(0), outVal0(1), outVal0(2), outVal0(3))
              cast[ptr uint64](addr o16[ob + vBase1 + vc4])[] = wmmaPackHalf4Dev(
                outVal1(0), outVal1(1), outVal1(2), outVal1(3))
        else:
          var oi = tid
          while oi < 256'i32:
            let ti = oi shr 4'i32; let vc = oi and 15'i32
            if ti < cLen:
              let qt0 = (sPart0[oi] + sPart0[256 + oi]) +
                        (sPart0[512 + oi] + sPart0[768 + oi])
              let qt1 = (sPart1[oi] + sPart1[256 + oi]) +
                        (sPart1[512 + oi] + sPart1[768 + oi])
              let ob = (tBase + ti) * vTokStride + h * 128'i32
              o[ob + vBase0 + vc] = qScale * (qt0 + sV0[oi])
              o[ob + vBase1 + vc] = qScale * (qt1 + sV1[oi])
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

    template defineDeltaNet128WyStage2Fused512(procName: untyped, useSigmoid: static bool) =
      proc procName(
          stateData, outFp16Data: ptr cfloat,
          wWyIn, u0In, kDecIn, qDecIn, lqkIn: ptr uint16,
          gDecIn, zData, normWData: ptr cfloat,
          nVHeads, seqLen, nChunks: cint,
          qScale, eps: cfloat)
          {.exportc, codegenDecl: "__global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 8))) $# $#$#".} =
        ## Opt #102: Zero-spill 4-barrier 512T (1 block/head, 4K x 4V) fused Stage2 + GatedRmsNorm128.
        ## Eliminates outRaw write+read (-16.8 MB/layer) and 4x Stage2V32 L2 re-reads via ds_swizzle (125 VGPRs, 0 spill, 8 waves/SIMD).
        var sW {.hippoShared16.}: array[16 * DnWyStride128, uint16]
        var sQ {.hippoShared16.}: array[16 * DnWyStride128, uint16]
        var sU0 {.hippoShared16.}: array[16 * DnWyStride128, uint16]
        var sKdT {.hippoShared16.}: array[128 * DnWyStride16, uint16]
        var sUNewT {.hippoShared16.}: array[128 * DnWyStride16, uint16]
        var sLq {.hippoShared16.}: array[16 * DnWyStride16, uint16]
        var sWork {.hippoShared.}: array[8192, cfloat]

        let h = cint(blockIdx.x)
        if h >= nVHeads:
          return
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let lane16 = lane and 15'i32
        let laneHi = lane shr 4'i32
        let kWarp = warpId shr 2'i32
        let vWarp = warpId and 3'i32
        let kWarpBase = kWarp * 32'i32
        let vWarpBase = vWarp * 32'i32

        let S = cast[ptr UncheckedArray[cfloat]](stateData)
        let o16 = cast[ptr UncheckedArray[uint16]](outFp16Data)
        let z16 = cast[ptr UncheckedArray[uint16]](zData)
        let wWy = cast[ptr UncheckedArray[uint16]](wWyIn)
        let u0A = cast[ptr UncheckedArray[uint16]](u0In)
        let kDec = cast[ptr UncheckedArray[uint16]](kDecIn)
        let qDec = cast[ptr UncheckedArray[uint16]](qDecIn)
        let lqk = cast[ptr UncheckedArray[uint16]](lqkIn)
        let gDecA = cast[ptr UncheckedArray[cfloat]](gDecIn)
        let nw = cast[ptr UncheckedArray[cfloat]](normWData)

        var aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7: cfloat
        var aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7: cfloat
        var bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7: cfloat
        var bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7: cfloat
        block:
          let stBase = h * 16384'i32
          template loadS8(vb, kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
            let idx0 = stBase + (kOff + laneHi) * 128'i32 + (vb + lane16)
            r0 = S[idx0]; r1 = S[idx0 + 256'i32]; r2 = S[idx0 + 512'i32]; r3 = S[idx0 + 768'i32]
            r4 = S[idx0 + 1024'i32]; r5 = S[idx0 + 1280'i32]; r6 = S[idx0 + 1536'i32]; r7 = S[idx0 + 1792'i32]
          loadS8(vWarpBase, kWarpBase, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
          loadS8(vWarpBase, kWarpBase + 16'i32, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
          loadS8(vWarpBase + 16'i32, kWarpBase, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
          loadS8(vWarpBase + 16'i32, kWarpBase + 16'i32, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

        template packS8(r0, r1, r2, r3, r4, r5, r6, r7: cfloat, fragB: var HippoWmmaHalf16) =
          block:
            let fp = cast[ptr UncheckedArray[uint32]](addr fragB)
            template pPair(idx: static int, v: cfloat) =
              let oth = wmmaDsSwizzleXor16F32Dev(v)
              let ev = if laneHi == 0'i32: v else: oth
              let od = if laneHi == 0'i32: oth else: v
              fp[idx] = wmmaPackHalf2Dev(ev, od)
            pPair(0, r0); pPair(1, r1); pPair(2, r2); pPair(3, r3)
            pPair(4, r4); pPair(5, r5); pPair(6, r6); pPair(7, r7)

        template loadChunk(cArg: cint) =
          block:
            let tLocal = cint(threadIdx.x)
            let ldsOff = int((tLocal shr 5'i32) * 8'i32 + tLocal * 4'i32)
            let cb = (h * nChunks + cArg) * 2048'i32
            let eOff = cb + tLocal * 4'i32
            cast[ptr uint64](addr sW[ldsOff])[] = cast[ptr uint64](addr wWy[eOff])[]
            cast[ptr uint64](addr sQ[ldsOff])[] = cast[ptr uint64](addr qDec[eOff])[]
            cast[ptr uint64](addr sU0[ldsOff])[] = cast[ptr uint64](addr u0A[eOff])[]
            cast[ptr uint64](addr sKdT[int((tLocal shr 2'i32) * 8'i32 + tLocal * 4'i32)])[] =
              cast[ptr uint64](addr kDec[eOff])[]

        if nChunks > 0'i32:
          loadChunk(0'i32)

        var cIdx = 0'i32
        while cIdx < nChunks:
          let tBase = cIdx * 16'i32
          hippoSyncthreads()

          let wRowBase = int(lane16) * DnWyStride128 + int(kWarpBase)
          let kwOff = int(kWarp) * 2048

          block:
            var fA {.noinit.}: HippoWmmaHalf16
            var fB {.noinit.}: HippoWmmaHalf16
            var acc = hippoWmmaZeroF32()
            packS8(aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7, fB)
            wmmaLoadFrag16Vec(fA, addr sW[wRowBase])
            acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            packS8(aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7, fB)
            wmmaLoadFrag16Vec(fA, addr sW[wRowBase + 16])
            acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            let pBase0 = kwOff + int(laneHi) * 128 + int(vWarpBase + lane16)
            dnWyUnroll8(i):
              sWork[pBase0 + i * 256] = hippoWmmaGetF32(acc, i)

          block:
            var fA {.noinit.}: HippoWmmaHalf16
            var fB {.noinit.}: HippoWmmaHalf16
            var acc = hippoWmmaZeroF32()
            packS8(bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7, fB)
            wmmaLoadFrag16Vec(fA, addr sW[wRowBase])
            acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            packS8(bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7, fB)
            wmmaLoadFrag16Vec(fA, addr sW[wRowBase + 16])
            acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            let pBase1 = kwOff + int(laneHi) * 128 + int(vWarpBase + lane16) + 16
            dnWyUnroll8(i):
              sWork[pBase1 + i * 256] = hippoWmmaGetF32(acc, i)
          hippoSyncthreads()

          if tid < 64'i32:
            let lqBase = (h * nChunks + cIdx) * 256'i32
            cast[ptr uint64](addr sLq[int(tid shr 2'i32) * DnWyStride16 + int((tid and 3'i32) * 4'i32)])[] =
              cast[ptr uint64](addr lqk[lqBase + tid * 4'i32])[]

          var ui = tid
          while ui < 2048'i32:
            let ti = ui shr 7'i32; let vc = ui and 127'i32
            let wt = (sWork[ui] + sWork[2048 + ui]) + (sWork[4096 + ui] + sWork[6144 + ui])
            sUNewT[int(vc) * DnWyStride16 + int(ti)] =
              hippoFloatToHalf(hippoHalfToFloat(sU0[int(ti) * DnWyStride128 + int(vc)]) - wt)
            ui = ui + 512'i32
          hippoSyncthreads()

          block:
            var fA {.noinit.}: HippoWmmaHalf16
            var fB {.noinit.}: HippoWmmaHalf16
            var acc = hippoWmmaZeroF32()
            packS8(aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7, fB)
            wmmaLoadFrag16Vec(fA, addr sQ[wRowBase])
            acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            packS8(aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7, fB)
            wmmaLoadFrag16Vec(fA, addr sQ[wRowBase + 16])
            acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            if kWarp == 0'i32:
              wmmaLoadFrag16Vec(fA, addr sLq[int(lane16) * DnWyStride16])
              wmmaLoadFrag16Vec(fB, addr sUNewT[int(vWarpBase + lane16) * DnWyStride16])
              acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            let pBase0 = kwOff + int(laneHi) * 128 + int(vWarpBase + lane16)
            dnWyUnroll8(i):
              sWork[pBase0 + i * 256] = hippoWmmaGetF32(acc, i)

          block:
            var fA {.noinit.}: HippoWmmaHalf16
            var fB {.noinit.}: HippoWmmaHalf16
            var acc = hippoWmmaZeroF32()
            packS8(bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7, fB)
            wmmaLoadFrag16Vec(fA, addr sQ[wRowBase])
            acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            packS8(bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7, fB)
            wmmaLoadFrag16Vec(fA, addr sQ[wRowBase + 16])
            acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            if kWarp == 0'i32:
              wmmaLoadFrag16Vec(fA, addr sLq[int(lane16) * DnWyStride16])
              wmmaLoadFrag16Vec(fB, addr sUNewT[int(vWarpBase + 16'i32 + lane16) * DnWyStride16])
              acc = hippoWmmaF32_16x16x16_f16(fA, fB, acc)
            let pBase1 = kwOff + int(laneHi) * 128 + int(vWarpBase + lane16) + 16
            dnWyUnroll8(i):
              sWork[pBase1 + i * 256] = hippoWmmaGetF32(acc, i)

          block:
            var fA {.noinit.}: HippoWmmaHalf16
            var fB {.noinit.}: HippoWmmaHalf16
            let gDecay = gDecA[h * nChunks + cIdx]
            let kd0Base = int(kWarpBase + lane16) * DnWyStride16
            let kd1Base = kd0Base + 16 * DnWyStride16
            template updS(fKd, fBU: untyped, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
              let dS = hippoWmmaF32_16x16x16_f16(fKd, fBU, hippoWmmaZeroF32())
              r0 = hippoFmaf(r0, gDecay, hippoWmmaGetF32(dS, 0)); r1 = hippoFmaf(r1, gDecay, hippoWmmaGetF32(dS, 1))
              r2 = hippoFmaf(r2, gDecay, hippoWmmaGetF32(dS, 2)); r3 = hippoFmaf(r3, gDecay, hippoWmmaGetF32(dS, 3))
              r4 = hippoFmaf(r4, gDecay, hippoWmmaGetF32(dS, 4)); r5 = hippoFmaf(r5, gDecay, hippoWmmaGetF32(dS, 5))
              r6 = hippoFmaf(r6, gDecay, hippoWmmaGetF32(dS, 6)); r7 = hippoFmaf(r7, gDecay, hippoWmmaGetF32(dS, 7))
            wmmaLoadFrag16Vec(fB, addr sUNewT[int(vWarpBase + lane16) * DnWyStride16])
            wmmaLoadFrag16Vec(fA, addr sKdT[kd0Base])
            updS(fA, fB, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
            wmmaLoadFrag16Vec(fA, addr sKdT[kd1Base])
            updS(fA, fB, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
            wmmaLoadFrag16Vec(fB, addr sUNewT[int(vWarpBase + 16'i32 + lane16) * DnWyStride16])
            wmmaLoadFrag16Vec(fA, addr sKdT[kd0Base])
            updS(fA, fB, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
            wmmaLoadFrag16Vec(fA, addr sKdT[kd1Base])
            updS(fA, fB, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)
          hippoSyncthreads()

          let t = tBase + warpId
          if t < seqLen:
            let rowO = int(warpId) * 128 + int(lane * 4'i32)
            let v0 = ((sWork[rowO + 0] + sWork[2048 + rowO + 0]) + (sWork[4096 + rowO + 0] + sWork[6144 + rowO + 0])) * qScale
            let v1 = ((sWork[rowO + 1] + sWork[2048 + rowO + 1]) + (sWork[4096 + rowO + 1] + sWork[6144 + rowO + 1])) * qScale
            let v2 = ((sWork[rowO + 2] + sWork[2048 + rowO + 2]) + (sWork[4096 + rowO + 2] + sWork[6144 + rowO + 2])) * qScale
            let v3 = ((sWork[rowO + 3] + sWork[2048 + rowO + 3]) + (sWork[4096 + rowO + 3] + sWork[6144 + rowO + 3])) * qScale
            let sq = wmmaWarpAllReduceSumSwizzleDev(
              hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, v3 * v3))))
            let invRms = hippoRsqrtf(sq * (1.0'f32 / 128.0'f32) + eps)
            var nw0, nw1, nw2, nw3: cfloat
            hippoLoadF32x4(addr nw[lane * 4'i32], nw0, nw1, nw2, nw3)
            let base = (t * nVHeads + h) * 128'i32 + lane * 4'i32
            let pz = cast[ptr uint64](addr z16[base])[]
            template applyG(vv, zz, ww: cfloat): cfloat =
              when useSigmoid:
                vv * invRms * ww * wmmaFastSigmoidDev(zz)
              else:
                vv * invRms * ww * wmmaFastSiluDev(zz)
            cast[ptr uint64](addr o16[base])[] = wmmaPackHalf4Dev(
              applyG(v0, hippoHalfToFloat(uint16(pz and 0xFFFF'u64)), nw0),
              applyG(v1, hippoHalfToFloat(uint16((pz shr 16'u64) and 0xFFFF'u64)), nw1),
              applyG(v2, hippoHalfToFloat(uint16((pz shr 32'u64) and 0xFFFF'u64)), nw2),
              applyG(v3, hippoHalfToFloat(uint16(pz shr 48'u64)), nw3))

          cIdx = cIdx + 1'i32
          if cIdx < nChunks:
            loadChunk(cIdx)

        block:
          let stBase = h * 16384'i32
          template storeS8(vb, kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: cfloat) =
            let idx0 = stBase + (kOff + laneHi) * 128'i32 + (vb + lane16)
            S[idx0] = r0; S[idx0 + 256'i32] = r1; S[idx0 + 512'i32] = r2; S[idx0 + 768'i32] = r3
            S[idx0 + 1024'i32] = r4; S[idx0 + 1280'i32] = r5; S[idx0 + 1536'i32] = r6; S[idx0 + 1792'i32] = r7
          storeS8(vWarpBase, kWarpBase, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
          storeS8(vWarpBase, kWarpBase + 16'i32, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
          storeS8(vWarpBase + 16'i32, kWarpBase, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
          storeS8(vWarpBase + 16'i32, kWarpBase + 16'i32, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

    when HippoRuntime == "HIP":
      defineDeltaNet128WyStage2Fused512(deltaNet128WyStage2Fused512SigmoidKernel, true)
      defineDeltaNet128WyStage2Fused512(deltaNet128WyStage2Fused512SiluKernel, false)

    when HippoRuntime == "CUDA":
      proc deltaNet128WyStage1C32CudaKernel(
          wWyOut, u0Out, kDecOut, qDecOut, lqkOut: ptr uint16,
          gDecOut: ptr cfloat,
          qData, kData, vData, gateData, betaData: ptr cfloat,
          nKHeads, nVHeads, seqLen, nChunks, qkvFp16Flag: cint)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(128, 2) $# $#$#".} =
        ## Opt #196: Native CUDA C=32 blockwise-inverse WY Stage 1 with Swz128/Swz32 + ldmatrix.trans (3 barriers, 0 transpose STS.U16).
        var sK {.hippoShared16.}: array[32 * 128, uint16]
        var sV {.hippoShared16.}: array[32 * 128, uint16]
        var sQ {.hippoShared16.}: array[32 * 128, uint16]
        var sT {.hippoShared16.}: array[32 * 32, uint16]
        var sA00 {.hippoShared.}: array[16 * 16, cfloat]
        var sA11 {.hippoShared.}: array[16 * 16, cfloat]
        var sT00 {.hippoShared.}: array[16 * 16, cfloat]
        var sT11 {.hippoShared.}: array[16 * 16, cfloat]
        var sG {.hippoShared.}: array[32, cfloat]
        var sB {.hippoShared.}: array[32, cfloat]
        var sEg {.hippoShared.}: array[32, cfloat]
        var sEd {.hippoShared.}: array[32, cfloat]
        var sBg {.hippoShared.}: array[32, cfloat]

        let h = cint(blockIdx.x)
        let cIdx = cint(blockIdx.y)
        if h >= nVHeads or cIdx >= nChunks:
          return
        let tBase = cIdx * 32'i32
        let cLen = min(32'i32, seqLen - tBase)
        let kh = h mod nKHeads
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32

        let q = cast[ptr UncheckedArray[cfloat]](qData)
        let k = cast[ptr UncheckedArray[cfloat]](kData)
        let v = cast[ptr UncheckedArray[cfloat]](vData)
        let q16 = cast[ptr UncheckedArray[uint16]](qData)
        let k16 = cast[ptr UncheckedArray[uint16]](kData)
        let v16 = cast[ptr UncheckedArray[uint16]](vData)
        let gate = cast[ptr UncheckedArray[cfloat]](gateData)
        let beta = cast[ptr UncheckedArray[cfloat]](betaData)
        let qTokStride = nKHeads * 128'i32
        let vTokStride = nVHeads * 128'i32
        let chunkElemBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 4096'i64
        let lqkBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 1024'i64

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
          let p16 = hippoShfl(gVal, if lane >= 16'i32: lane - 16'i32 else: 0'i32)
          if lane >= 16'i32: gVal = gVal + p16
          let gEnd = hippoShfl(gVal, cLen - 1'i32)
          sG[lane] = gVal
          sB[lane] = bVal
          const Log2E = 1.4426950408889634'f32
          let eg = if lane < cLen: wmmaFastExp2fDev(gVal * Log2E) else: 0.0'f32
          let ed = if lane < cLen: wmmaFastExp2fDev((gEnd - gVal) * Log2E) else: 0.0'f32
          sEg[lane] = eg
          sEd[lane] = ed
          sBg[lane] = bVal * eg
          if lane == 0'i32:
            cast[ptr UncheckedArray[cfloat]](gDecOut)[h * nChunks + cIdx] = wmmaFastExp2fDev(gEnd * Log2E)

        let ldRow0 = tid shr 4'i32
        let ldCol = (tid and 15'i32) * 8'i32
        let swzCol = int(ldCol) xor ((int(ldRow0) and 7) shl 3)
        template ldChunkRow(rOff: static int) =
          block:
            let ti = ldRow0 + cint(rOff)
            let dstOff = int(ti) * 128 + swzCol
            let ok = if ti < cLen: 1'i32 else: 0'i32
            if qkvFp16Flag != 0'i32:
              let qkSrc = int64(if ok != 0'i32: tBase + ti else: 0'i32) * int64(qTokStride) + int64(kh) * 128'i64 + int64(ldCol)
              let vSrc = int64(if ok != 0'i32: tBase + ti else: 0'i32) * int64(vTokStride) + int64(h) * 128'i64 + int64(ldCol)
              var xTmp {.noinit.}: WmmaX16Dev
              wmmaLoad16BOutDev(addr xTmp, addr q16[qkSrc], ok)
              wmmaStore16BToLdsDev(addr sQ[dstOff], addr xTmp)
              wmmaLoad16BOutDev(addr xTmp, addr k16[qkSrc], ok)
              wmmaStore16BToLdsDev(addr sK[dstOff], addr xTmp)
              wmmaLoad16BOutDev(addr xTmp, addr v16[vSrc], ok)
              wmmaStore16BToLdsDev(addr sV[dstOff], addr xTmp)
            else:
              if ok != 0'i32:
                let qkSrc = int64(tBase + ti) * int64(qTokStride) + int64(kh) * 128'i64 + int64(ldCol)
                let vSrc = int64(tBase + ti) * int64(vTokStride) + int64(h) * 128'i64 + int64(ldCol)
                var a0, a1, a2, a3, a4, a5, a6, a7: cfloat
                dnLoad4(q, qkSrc, a0, a1, a2, a3); dnLoad4(q, qkSrc + 4'i64, a4, a5, a6, a7)
                wmmaStoreHalf4U64(sQ, dstOff, a0, a1, a2, a3); wmmaStoreHalf4U64(sQ, dstOff + 4, a4, a5, a6, a7)
                dnLoad4(k, qkSrc, a0, a1, a2, a3); dnLoad4(k, qkSrc + 4'i64, a4, a5, a6, a7)
                wmmaStoreHalf4U64(sK, dstOff, a0, a1, a2, a3); wmmaStoreHalf4U64(sK, dstOff + 4, a4, a5, a6, a7)
                dnLoad4(v, vSrc, a0, a1, a2, a3); dnLoad4(v, vSrc + 4'i64, a4, a5, a6, a7)
                wmmaStoreHalf4U64(sV, dstOff, a0, a1, a2, a3); wmmaStoreHalf4U64(sV, dstOff + 4, a4, a5, a6, a7)
              else:
                cast[ptr uint64](addr sQ[dstOff])[] = 0'u64; cast[ptr uint64](addr sQ[dstOff + 4])[] = 0'u64
                cast[ptr uint64](addr sK[dstOff])[] = 0'u64; cast[ptr uint64](addr sK[dstOff + 4])[] = 0'u64
                cast[ptr uint64](addr sV[dstOff])[] = 0'u64; cast[ptr uint64](addr sV[dstOff + 4])[] = 0'u64
        ldChunkRow(0); ldChunkRow(8); ldChunkRow(16); ldChunkRow(24)
        hippoSyncthreads()

        let lqkDst = cast[ptr UncheckedArray[uint16]](lqkOut)
        let qDecDst = cast[ptr UncheckedArray[uint16]](qDecOut)
        let kDecDst = cast[ptr UncheckedArray[uint16]](kDecOut)

        template emitLqkTile(rBase, cBase: static int, qkAcc: HippoWmmaFloat8) =
          block:
            let r0 = cint(rBase) + cg
            let r1 = r0 + 8'i32
            let c0 = cint(cBase) + ct2
            let c1 = c0 + 1'i32
            let c2 = c0 + 8'i32
            let c3 = c2 + 1'i32
            let gR0 = sG[r0]; let gR1 = sG[r1]
            let gC0 = sG[c0]; let gC1 = sG[c1]; let gC2 = sG[c2]; let gC3 = sG[c3]
            template mLqk(rv, cv: cint, gR, gC, val: cfloat): cfloat =
              if rv >= cv and rv < cLen: wmmaFastExp2fDev((gR - gC) * 1.4426950408889634'f32) * val else: 0.0'f32
            cast[ptr uint32](addr lqkDst[lqkBase + int64(r0) * 32'i64 + int64(c0)])[] =
              wmmaPackHalf2Dev(mLqk(r0, c0, gR0, gC0, hippoWmmaGetF32(qkAcc, 0)),
                               mLqk(r0, c1, gR0, gC1, hippoWmmaGetF32(qkAcc, 1)))
            cast[ptr uint32](addr lqkDst[lqkBase + int64(r0) * 32'i64 + int64(c2)])[] =
              wmmaPackHalf2Dev(mLqk(r0, c2, gR0, gC2, hippoWmmaGetF32(qkAcc, 4)),
                               mLqk(r0, c3, gR0, gC3, hippoWmmaGetF32(qkAcc, 5)))
            cast[ptr uint32](addr lqkDst[lqkBase + int64(r1) * 32'i64 + int64(c0)])[] =
              wmmaPackHalf2Dev(mLqk(r1, c0, gR1, gC0, hippoWmmaGetF32(qkAcc, 2)),
                               mLqk(r1, c1, gR1, gC1, hippoWmmaGetF32(qkAcc, 3)))
            cast[ptr uint32](addr lqkDst[lqkBase + int64(r1) * 32'i64 + int64(c2)])[] =
              wmmaPackHalf2Dev(mLqk(r1, c2, gR1, gC2, hippoWmmaGetF32(qkAcc, 6)),
                               mLqk(r1, c3, gR1, gC3, hippoWmmaGetF32(qkAcc, 7)))

        template emitADiagTile(dstA: untyped, rOffBase: static int, kkAcc: HippoWmmaFloat8) =
          block:
            let r0 = cint(rOffBase) + cg
            let r1 = r0 + 8'i32
            let c0 = cint(rOffBase) + ct2
            let c1 = c0 + 1'i32
            let c2 = c0 + 8'i32
            let c3 = c2 + 1'i32
            let gR0 = sG[r0]; let bR0 = sB[r0]
            let gR1 = sG[r1]; let bR1 = sB[r1]
            let gC0 = sG[c0]; let gC1 = sG[c1]; let gC2 = sG[c2]; let gC3 = sG[c3]
            template mA(rv, cv: cint, gR, bR, gC, val: cfloat): cfloat =
              if rv > cv and rv < cLen: bR * wmmaFastExp2fDev((gR - gC) * 1.4426950408889634'f32) * val
              elif rv == cv: 1.0'f32
              else: 0.0'f32
            let l0 = int(cg) * 16 + int(ct2)
            let l1 = l0 + 8 * 16
            dstA[l0]     = mA(r0, c0, gR0, bR0, gC0, hippoWmmaGetF32(kkAcc, 0))
            dstA[l0 + 1] = mA(r0, c1, gR0, bR0, gC1, hippoWmmaGetF32(kkAcc, 1))
            dstA[l0 + 8] = mA(r0, c2, gR0, bR0, gC2, hippoWmmaGetF32(kkAcc, 4))
            dstA[l0 + 9] = mA(r0, c3, gR0, bR0, gC3, hippoWmmaGetF32(kkAcc, 5))
            dstA[l1]     = mA(r1, c0, gR1, bR1, gC0, hippoWmmaGetF32(kkAcc, 2))
            dstA[l1 + 1] = mA(r1, c1, gR1, bR1, gC1, hippoWmmaGetF32(kkAcc, 3))
            dstA[l1 + 8] = mA(r1, c2, gR1, bR1, gC2, hippoWmmaGetF32(kkAcc, 6))
            dstA[l1 + 9] = mA(r1, c3, gR1, bR1, gC3, hippoWmmaGetF32(kkAcc, 7))

        if warpId == 0'i32:
          var kk = hippoWmmaZeroF32(); var qk = hippoWmmaZeroF32()
          template step0(ko: static int) =
            var fK {.noinit.}: HippoWmmaTileFrag; var fQ {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz128(fK, addr sK[0], 0, ko)
            wmmaLoadTile16Swz128(fQ, addr sQ[0], 0, ko)
            kk = wmmaMmaNative(fK, fK, kk)
            qk = wmmaMmaNative(fQ, fK, qk)
          step0(0); step0(16); step0(32); step0(48); step0(64); step0(80); step0(96); step0(112)
          emitADiagTile(sA00, 0, kk)
          emitLqkTile(0, 0, qk)
        elif warpId == 1'i32:
          var kk = hippoWmmaZeroF32(); var qk = hippoWmmaZeroF32()
          template step1(ko: static int) =
            var fK {.noinit.}: HippoWmmaTileFrag; var fQ {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz128(fK, addr sK[0], 16, ko)
            wmmaLoadTile16Swz128(fQ, addr sQ[0], 16, ko)
            kk = wmmaMmaNative(fK, fK, kk)
            qk = wmmaMmaNative(fQ, fK, qk)
          step1(0); step1(16); step1(32); step1(48); step1(64); step1(80); step1(96); step1(112)
          emitADiagTile(sA11, 16, kk)
          emitLqkTile(16, 16, qk)
        elif warpId == 2'i32:
          var kk = hippoWmmaZeroF32(); var qk = hippoWmmaZeroF32()
          template step2(ko: static int) =
            var fK0 {.noinit.}: HippoWmmaTileFrag; var fK1 {.noinit.}: HippoWmmaTileFrag; var fQ1 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz128(fK0, addr sK[0], 0, ko)
            wmmaLoadTile16Swz128(fK1, addr sK[0], 16, ko)
            wmmaLoadTile16Swz128(fQ1, addr sQ[0], 16, ko)
            kk = wmmaMmaNative(fK1, fK0, kk)
            qk = wmmaMmaNative(fQ1, fK0, qk)
          step2(0); step2(16); step2(32); step2(48); step2(64); step2(80); step2(96); step2(112)
          emitLqkTile(16, 0, qk)
          let r0 = 16'i32 + cg; let r1 = r0 + 8'i32
          let c0 = ct2; let c1 = c0 + 1'i32; let c2 = c0 + 8'i32; let c3 = c2 + 1'i32
          let gR0 = sG[r0]; let bR0 = sB[r0]; let gR1 = sG[r1]; let bR1 = sB[r1]
          let gC0 = sG[c0]; let gC1 = sG[c1]; let gC2 = sG[c2]; let gC3 = sG[c3]
          let sw0 = ((int(r0) shr 1) and 3) shl 3
          let sw1 = ((int(r1) shr 1) and 3) shl 3
          template mA10(rv: cint, gR, bR, gC, val: cfloat): cfloat =
            if rv < cLen: bR * wmmaFastExp2fDev((gR - gC) * 1.4426950408889634'f32) * val else: 0.0'f32
          cast[ptr uint32](addr sT[int(r0) * 32 + (int(c0) xor sw0)])[] =
            wmmaPackHalf2Dev(mA10(r0, gR0, bR0, gC0, hippoWmmaGetF32(kk, 0)),
                             mA10(r0, gR0, bR0, gC1, hippoWmmaGetF32(kk, 1)))
          cast[ptr uint32](addr sT[int(r0) * 32 + (int(c2) xor sw0)])[] =
            wmmaPackHalf2Dev(mA10(r0, gR0, bR0, gC2, hippoWmmaGetF32(kk, 4)),
                             mA10(r0, gR0, bR0, gC3, hippoWmmaGetF32(kk, 5)))
          cast[ptr uint32](addr sT[int(r1) * 32 + (int(c0) xor sw1)])[] =
            wmmaPackHalf2Dev(mA10(r1, gR1, bR1, gC0, hippoWmmaGetF32(kk, 2)),
                             mA10(r1, gR1, bR1, gC1, hippoWmmaGetF32(kk, 3)))
          cast[ptr uint32](addr sT[int(r1) * 32 + (int(c2) xor sw1)])[] =
            wmmaPackHalf2Dev(mA10(r1, gR1, bR1, gC2, hippoWmmaGetF32(kk, 6)),
                             mA10(r1, gR1, bR1, gC3, hippoWmmaGetF32(kk, 7)))
        else:
          # Warp 3: zero upper-right Lqk(0, 1) and write qDecOut[32, 128] in parallel with KK/QK HMMAs.
          let zRow = lane shr 1'i32
          let zCol = 16'i32 + (lane and 1'i32) * 8'i32
          cast[ptr uint64](addr lqkDst[lqkBase + int64(zRow) * 32'i64 + int64(zCol)])[] = 0'u64
          cast[ptr uint64](addr lqkDst[lqkBase + int64(zRow) * 32'i64 + int64(zCol + 4'i32)])[] = 0'u64
          var qIdx = lane
          while qIdx < 512'i32:
            let ti = qIdx shr 4'i32
            let col = (qIdx and 15'i32) * 8'i32
            let swzC = int(col) xor ((int(ti) and 7) shl 3)
            let eg = sEg[ti]
            let off = int(ti) * 128 + swzC
            let pq0 = cast[ptr uint64](addr sQ[off])[]
            let pq1 = cast[ptr uint64](addr sQ[off + 4])[]
            var q0, q1, q2, q3, q4, q5, q6, q7: cfloat
            wmmaUnpackHalf4F32Dev(pq0, addr q0, addr q1, addr q2, addr q3)
            wmmaUnpackHalf4F32Dev(pq1, addr q4, addr q5, addr q6, addr q7)
            wmmaStore16BNtDev(addr qDecDst[chunkElemBase + int64(ti) * 128'i64 + int64(col)],
                              wmmaPackHalf4Dev(q0 * eg, q1 * eg, q2 * eg, q3 * eg),
                              wmmaPackHalf4Dev(q4 * eg, q5 * eg, q6 * eg, q7 * eg))
            qIdx = qIdx + 32'i32
        hippoSyncthreads()

        # Step 2: Parallel 16x16 forward-substitution T00 (Warp 0) + T11 (Warp 1), while Warps 2+3 write kDecOut & scale sK/sV in-place.
        template solveInv16(srcA, tmpT: untyped, rowOff, colOff: static int) =
          if lane < 16'i32:
            let j = lane
            var r = 0'i32
            while r < 16'i32:
              var tv = 0.0'f32
              if r == j: tv = 1.0'f32
              elif r > j:
                var sum = 0.0'f32
                var p = j
                while p < r:
                  sum = hippoFmaf(srcA[int(r) * 16 + int(p)], tmpT[int(p) * 16 + int(j)], sum)
                  p = p + 1'i32
                tv = -sum
              tmpT[int(r) * 16 + int(j)] = tv
              let gr = rowOff + int(r)
              let gc = colOff + int(j)
              let swz = ((gr shr 1) and 3) shl 3
              sT[gr * 32 + (gc xor swz)] = hippoFloatToHalf(tv)
              r = r + 1'i32

        if warpId == 0'i32:
          solveInv16(sA00, sT00, 0, 0)
        elif warpId == 1'i32:
          solveInv16(sA11, sT11, 16, 16)
        else:
          let subTid = tid - 64'i32
          var kIdx = subTid
          while kIdx < 512'i32:
            let ti = kIdx shr 4'i32
            let col = (kIdx and 15'i32) * 8'i32
            let swzC = int(col) xor ((int(ti) and 7) shl 3)
            let off = int(ti) * 128 + swzC
            let ed = sEd[ti]
            let bg = sBg[ti]
            let bv = sB[ti]
            let pk0 = cast[ptr uint64](addr sK[off])[]
            let pk1 = cast[ptr uint64](addr sK[off + 4])[]
            var k0, k1, k2, k3, k4, k5, k6, k7: cfloat
            wmmaUnpackHalf4F32Dev(pk0, addr k0, addr k1, addr k2, addr k3)
            wmmaUnpackHalf4F32Dev(pk1, addr k4, addr k5, addr k6, addr k7)
            wmmaStore16BNtDev(addr kDecDst[chunkElemBase + int64(ti) * 128'i64 + int64(col)],
                              wmmaPackHalf4Dev(k0 * ed, k1 * ed, k2 * ed, k3 * ed),
                              wmmaPackHalf4Dev(k4 * ed, k5 * ed, k6 * ed, k7 * ed))
            cast[ptr uint64](addr sK[off])[] = wmmaPackHalf4Dev(k0 * bg, k1 * bg, k2 * bg, k3 * bg)
            cast[ptr uint64](addr sK[off + 4])[] = wmmaPackHalf4Dev(k4 * bg, k5 * bg, k6 * bg, k7 * bg)
            let pv0 = cast[ptr uint64](addr sV[off])[]
            let pv1 = cast[ptr uint64](addr sV[off + 4])[]
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            wmmaUnpackHalf4F32Dev(pv0, addr v0, addr v1, addr v2, addr v3)
            wmmaUnpackHalf4F32Dev(pv1, addr v4, addr v5, addr v6, addr v7)
            cast[ptr uint64](addr sV[off])[] = wmmaPackHalf4Dev(v0 * bv, v1 * bv, v2 * bv, v3 * bv)
            cast[ptr uint64](addr sV[off + 4])[] = wmmaPackHalf4Dev(v4 * bv, v5 * bv, v6 * bv, v7 * bv)
            kIdx = kIdx + 64'i32
        hippoSyncthreads()

        # Step 3: T10 = -T11 * (A10 * T00) via 2 Tensor Core HMMAs on Warp 0 using sT[0..15, 16..31] as scratch.
        if warpId == 0'i32:
          var fA10 {.noinit.}: HippoWmmaTileFrag
          var fT00T {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16Swz32(fA10, addr sT[0], 16, 0)
          wmmaLoadTile16TransSwz32(fT00T, addr sT[0], 0, 0)
          let mAcc = wmmaMmaNative(fA10, fT00T, hippoWmmaZeroF32())
          let mr0 = int(cg); let mr1 = mr0 + 8
          let mc0 = 16 + int(ct2); let mc2 = mc0 + 8
          let msw0 = ((mr0 shr 1) and 3) shl 3
          let msw1 = ((mr1 shr 1) and 3) shl 3
          cast[ptr uint32](addr sT[mr0 * 32 + (mc0 xor msw0)])[] =
            wmmaPackHalf2Dev(hippoWmmaGetF32(mAcc, 0), hippoWmmaGetF32(mAcc, 1))
          cast[ptr uint32](addr sT[mr0 * 32 + (mc2 xor msw0)])[] =
            wmmaPackHalf2Dev(hippoWmmaGetF32(mAcc, 4), hippoWmmaGetF32(mAcc, 5))
          cast[ptr uint32](addr sT[mr1 * 32 + (mc0 xor msw1)])[] =
            wmmaPackHalf2Dev(hippoWmmaGetF32(mAcc, 2), hippoWmmaGetF32(mAcc, 3))
          cast[ptr uint32](addr sT[mr1 * 32 + (mc2 xor msw1)])[] =
            wmmaPackHalf2Dev(hippoWmmaGetF32(mAcc, 6), hippoWmmaGetF32(mAcc, 7))
          cCudaSyncwarp()
          var fT11 {.noinit.}: HippoWmmaTileFrag
          var fMT {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16Swz32(fT11, addr sT[0], 16, 16)
          wmmaLoadTile16TransSwz32(fMT, addr sT[0], 0, 16)
          let negT10 = wmmaMmaNative(fT11, fMT, hippoWmmaZeroF32())
          let tr0 = 16 + int(cg); let tr1 = tr0 + 8
          let tc0 = int(ct2); let tc2 = tc0 + 8
          let tsw0 = ((tr0 shr 1) and 3) shl 3
          let tsw1 = ((tr1 shr 1) and 3) shl 3
          cast[ptr uint32](addr sT[tr0 * 32 + (tc0 xor tsw0)])[] =
            wmmaPackHalf2Dev(-hippoWmmaGetF32(negT10, 0), -hippoWmmaGetF32(negT10, 1))
          cast[ptr uint32](addr sT[tr0 * 32 + (tc2 xor tsw0)])[] =
            wmmaPackHalf2Dev(-hippoWmmaGetF32(negT10, 4), -hippoWmmaGetF32(negT10, 5))
          cast[ptr uint32](addr sT[tr1 * 32 + (tc0 xor tsw1)])[] =
            wmmaPackHalf2Dev(-hippoWmmaGetF32(negT10, 2), -hippoWmmaGetF32(negT10, 3))
          cast[ptr uint32](addr sT[tr1 * 32 + (tc2 xor tsw1)])[] =
            wmmaPackHalf2Dev(-hippoWmmaGetF32(negT10, 6), -hippoWmmaGetF32(negT10, 7))
          cast[ptr uint32](addr sT[mr0 * 32 + (mc0 xor msw0)])[] = 0'u32
          cast[ptr uint32](addr sT[mr0 * 32 + (mc2 xor msw0)])[] = 0'u32
          cast[ptr uint32](addr sT[mr1 * 32 + (mc0 xor msw1)])[] = 0'u32
          cast[ptr uint32](addr sT[mr1 * 32 + (mc2 xor msw1)])[] = 0'u32
        hippoSyncthreads()

        # Step 4: W_wy = T * sK and U0 = T * sV (each warp owns 32 columns, 0 shuffles, swizzled smem stage -> coalesced STG.128 NT).
        let wWyDst = cast[ptr UncheckedArray[uint16]](wWyOut)
        let u0Dst = cast[ptr UncheckedArray[uint16]](u0Out)
        var fT00 {.noinit.}: HippoWmmaTileFrag
        var fT10 {.noinit.}: HippoWmmaTileFrag
        var fT11 {.noinit.}: HippoWmmaTileFrag
        wmmaLoadTile16Swz32(fT00, addr sT[0], 0, 0)
        wmmaLoadTile16Swz32(fT10, addr sT[0], 16, 0)
        wmmaLoadTile16Swz32(fT11, addr sT[0], 16, 16)
        let colBase = int(warpId) * 32
        let flRow0 = tid shr 4'i32
        let flCol = (tid and 15'i32) * 8'i32

        template emitMatMulT(srcS: untyped, dstArr: ptr UncheckedArray[uint16]) =
          block:
            var fB00 {.noinit.}: HippoWmmaTileFrag; var fB10 {.noinit.}: HippoWmmaTileFrag
            var fB01 {.noinit.}: HippoWmmaTileFrag; var fB11 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16TransSwz128(fB00, addr srcS[0], 0, colBase)
            wmmaLoadTile16TransSwz128(fB10, addr srcS[0], 16, colBase)
            wmmaLoadTile16TransSwz128(fB01, addr srcS[0], 0, colBase + 16)
            wmmaLoadTile16TransSwz128(fB11, addr srcS[0], 16, colBase + 16)
            let c00 = wmmaMmaNative(fT00, fB00, hippoWmmaZeroF32())
            let c01 = wmmaMmaNative(fT00, fB01, hippoWmmaZeroF32())
            let c10 = wmmaMmaNative(fT11, fB10, wmmaMmaNative(fT10, fB00, hippoWmmaZeroF32()))
            let c11 = wmmaMmaNative(fT11, fB11, wmmaMmaNative(fT10, fB01, hippoWmmaZeroF32()))
            hippoSyncthreads()
            template stHalfSmem(rowBase: static int, a0, a1: HippoWmmaFloat8) =
              let r0 = rowBase + int(cg)
              let swzR = (r0 and 7) shl 3
              let r0Off = r0 * 128
              let r1Off = (r0 + 8) * 128
              let c0 = (colBase + int(ct2)) xor swzR
              let c1 = (colBase + int(ct2) + 8) xor swzR
              let c2 = (colBase + int(ct2) + 16) xor swzR
              let c3 = (colBase + int(ct2) + 24) xor swzR
              cast[ptr uint32](addr srcS[r0Off + c0])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a0, 0), hippoWmmaGetF32(a0, 1))
              cast[ptr uint32](addr srcS[r0Off + c1])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a0, 4), hippoWmmaGetF32(a0, 5))
              cast[ptr uint32](addr srcS[r0Off + c2])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a1, 0), hippoWmmaGetF32(a1, 1))
              cast[ptr uint32](addr srcS[r0Off + c3])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a1, 4), hippoWmmaGetF32(a1, 5))
              cast[ptr uint32](addr srcS[r1Off + c0])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a0, 2), hippoWmmaGetF32(a0, 3))
              cast[ptr uint32](addr srcS[r1Off + c1])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a0, 6), hippoWmmaGetF32(a0, 7))
              cast[ptr uint32](addr srcS[r1Off + c2])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a1, 2), hippoWmmaGetF32(a1, 3))
              cast[ptr uint32](addr srcS[r1Off + c3])[] = wmmaPackHalf2Dev(hippoWmmaGetF32(a1, 6), hippoWmmaGetF32(a1, 7))
            stHalfSmem(0, c00, c01)
            stHalfSmem(16, c10, c11)
            hippoSyncthreads()
            template flushRow(rOff: static int) =
              block:
                let ti = flRow0 + cint(rOff)
                let sOff = int(ti) * 128 + (int(flCol) xor ((int(ti) and 7) shl 3))
                wmmaStore16BNtDev(addr dstArr[chunkElemBase + int64(ti) * 128'i64 + int64(flCol)],
                                  cast[ptr uint64](addr srcS[sOff])[],
                                  cast[ptr uint64](addr srcS[sOff + 4])[])
            flushRow(0); flushRow(8); flushRow(16); flushRow(24)

        emitMatMulT(sK, wWyDst)
        emitMatMulT(sV, u0Dst)

      proc deltaNet128WyStage2V32C32CudaKernel(
          stateData, outRawData: ptr cfloat,
          wWyIn, u0In, kDecIn, qDecIn, lqkIn: ptr uint16,
          gDecIn: ptr cfloat,
          nVHeads, seqLen, nChunks: cint, qScale: cfloat, outRawFp16Flag: cint)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(128, 1) $# $#$#".} =
        ## Opt #196/#208C: Native CUDA C=32 V32 (128 blocks = 1 wave on 188 SMs, 4 barriers/chunk, sW/sKd aliasing, overlapped LDG.128, STG.128 NT, 0 idle warps).
        var sBuf {.hippoShared16.}: array[64 * 128, uint16]
        var sPart {.hippoShared.}: array[4 * 32 * 32, cfloat]
        var sLq {.hippoShared16.}: array[32 * 32, uint16]
        var sU {.hippoShared16.}: array[32 * 32, uint16]
        var sV {.hippoShared.}: array[32 * 32, cfloat]
        let sW = cast[ptr UncheckedArray[uint16]](addr sBuf[0])
        let sKd = cast[ptr UncheckedArray[uint16]](addr sBuf[0])
        let sQ = cast[ptr UncheckedArray[uint16]](addr sBuf[32 * 128])

        let vBlk = cint(blockIdx.x)
        let h = cint(blockIdx.y)
        if h >= nVHeads:
          return
        let vBase0 = vBlk * 32'i32
        let vBase1 = vBase0 + 16'i32
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        let kWarpBase = warpId * 32'i32

        let S = cast[ptr UncheckedArray[cfloat]](stateData)
        let o = cast[ptr UncheckedArray[cfloat]](outRawData)
        let o16 = cast[ptr UncheckedArray[uint16]](outRawData)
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
        template loadS8Cuda(vB, kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
          let v0 = int64(vB + cg)
          let v1 = int64(vB + cg + 8'i32)
          r0 = S[stateBase + int64(kOff + ct2) * 128'i64 + v0]
          r1 = S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v0]
          r2 = S[stateBase + int64(kOff + ct2) * 128'i64 + v1]
          r3 = S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v1]
          r4 = S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v0]
          r5 = S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v0]
          r6 = S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v1]
          r7 = S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v1]
        loadS8Cuda(vBase0, kWarpBase, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
        loadS8Cuda(vBase0, kWarpBase + 16'i32, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
        loadS8Cuda(vBase1, kWarpBase, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
        loadS8Cuda(vBase1, kWarpBase + 16'i32, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

        let ldRow0 = tid shr 4'i32
        let ldCol = (tid and 15'i32) * 8'i32
        let swz128 = int(ldCol) xor ((int(ldRow0) and 7) shl 3)
        let uRow = tid shr 2'i32
        let uCol = (tid and 3'i32) * 8'i32
        let swz32 = int(uCol) xor (((int(uRow) shr 1) and 3) shl 3)
        let wPartBase = int(warpId) * 1024

        template storeNative32(dstArr: untyped, baseOff, rOff, cOff: int, accV: HippoWmmaFloat8) =
          let p0 = baseOff + (rOff + int(cg)) * 32 + cOff + int(ct2)
          let p1 = p0 + 8 * 32
          dstArr[p0] = hippoWmmaGetF32(accV, 0);     dstArr[p0 + 1] = hippoWmmaGetF32(accV, 1)
          dstArr[p1] = hippoWmmaGetF32(accV, 2);     dstArr[p1 + 1] = hippoWmmaGetF32(accV, 3)
          dstArr[p0 + 8] = hippoWmmaGetF32(accV, 4); dstArr[p0 + 9] = hippoWmmaGetF32(accV, 5)
          dstArr[p1 + 8] = hippoWmmaGetF32(accV, 6); dstArr[p1 + 9] = hippoWmmaGetF32(accV, 7)

        var cIdx = 0'i32
        while cIdx < nChunks:
          let tBase = cIdx * 32'i32
          let cLen = min(32'i32, seqLen - tBase)
          let chunkBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 4096'i64
          let lqBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 1024'i64

          var xTmp0 {.noinit.}: WmmaX16Dev
          var xTmp1 {.noinit.}: WmmaX16Dev
          template ldWQ32x128(rOff: static int) =
            block:
              let ti = ldRow0 + cint(rOff)
              let dstOff = int(ti) * 128 + swz128
              let srcOff = chunkBase + int64(ti) * 128'i64 + int64(ldCol)
              wmmaLoad16BOutDev(addr xTmp0, addr wWy[srcOff], 1'i32)
              wmmaLoad16BOutDev(addr xTmp1, addr qDec[srcOff], 1'i32)
              wmmaStore16BToLdsDev(addr sW[dstOff], addr xTmp0)
              wmmaStore16BToLdsDev(addr sQ[dstOff], addr xTmp1)
          ldWQ32x128(0); ldWQ32x128(8); ldWQ32x128(16); ldWQ32x128(24)

          wmmaLoad16BOutDev(addr xTmp0, addr lqk[lqBase + int64(uRow) * 32'i64 + int64(uCol)], 1'i32)
          wmmaStore16BToLdsDev(addr sLq[int(uRow) * 32 + swz32], addr xTmp0)

          let uSrcOff = chunkBase + int64(uRow) * 128'i64 + int64(vBase0 + uCol)
          let pu0 = cast[ptr uint64](addr u0A[uSrcOff])[]
          let pu1 = cast[ptr uint64](addr u0A[uSrcOff + 4'i64])[]
          let svOff = int(uRow) * 32 + int(uCol)
          var u0v, u1v, u2v, u3v, u4v, u5v, u6v, u7v: cfloat
          wmmaUnpackHalf4F32Dev(pu0, addr u0v, addr u1v, addr u2v, addr u3v)
          wmmaUnpackHalf4F32Dev(pu1, addr u4v, addr u5v, addr u6v, addr u7v)
          sV[svOff] = u0v; sV[svOff + 1] = u1v; sV[svOff + 2] = u2v; sV[svOff + 3] = u3v
          sV[svOff + 4] = u4v; sV[svOff + 5] = u5v; sV[svOff + 6] = u6v; sV[svOff + 7] = u7v
          hippoSyncthreads()

          let fBS0L = cCudaPackFrag4FromNativeAcc(aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
          let fBS0H = cCudaPackFrag4FromNativeAcc(aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
          let fBS1L = cCudaPackFrag4FromNativeAcc(bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
          let fBS1H = cCudaPackFrag4FromNativeAcc(bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

          var fA0 {.noinit.}: HippoWmmaTileFrag
          var fA1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16Swz128(fA0, addr sW[0], 0, int(kWarpBase))
          wmmaLoadTile16Swz128(fA1, addr sW[0], 0, int(kWarpBase) + 16)
          let ws00 = wmmaMmaNative(fA1, fBS0H, wmmaMmaNative(fA0, fBS0L, hippoWmmaZeroF32()))
          let ws01 = wmmaMmaNative(fA1, fBS1H, wmmaMmaNative(fA0, fBS1L, hippoWmmaZeroF32()))
          wmmaLoadTile16Swz128(fA0, addr sW[0], 16, int(kWarpBase))
          wmmaLoadTile16Swz128(fA1, addr sW[0], 16, int(kWarpBase) + 16)
          let ws10 = wmmaMmaNative(fA1, fBS0H, wmmaMmaNative(fA0, fBS0L, hippoWmmaZeroF32()))
          let ws11 = wmmaMmaNative(fA1, fBS1H, wmmaMmaNative(fA0, fBS1L, hippoWmmaZeroF32()))

          wmmaLoadTile16Swz128(fA0, addr sQ[0], 0, int(kWarpBase))
          wmmaLoadTile16Swz128(fA1, addr sQ[0], 0, int(kWarpBase) + 16)
          let qs00 = wmmaMmaNative(fA1, fBS0H, wmmaMmaNative(fA0, fBS0L, hippoWmmaZeroF32()))
          let qs01 = wmmaMmaNative(fA1, fBS1H, wmmaMmaNative(fA0, fBS1L, hippoWmmaZeroF32()))
          wmmaLoadTile16Swz128(fA0, addr sQ[0], 16, int(kWarpBase))
          wmmaLoadTile16Swz128(fA1, addr sQ[0], 16, int(kWarpBase) + 16)
          let qs10 = wmmaMmaNative(fA1, fBS0H, wmmaMmaNative(fA0, fBS0L, hippoWmmaZeroF32()))
          let qs11 = wmmaMmaNative(fA1, fBS1H, wmmaMmaNative(fA0, fBS1L, hippoWmmaZeroF32()))

          storeNative32(sPart, wPartBase, 0, 0, ws00)
          storeNative32(sPart, wPartBase, 0, 16, ws01)
          storeNative32(sPart, wPartBase, 16, 0, ws10)
          storeNative32(sPart, wPartBase, 16, 16, ws11)
          hippoSyncthreads()

          template ldKd32x128(rOff: static int) =
            block:
              let ti = ldRow0 + cint(rOff)
              let dstOff = int(ti) * 128 + swz128
              let srcOff = chunkBase + int64(ti) * 128'i64 + int64(ldCol)
              wmmaLoad16BOutDev(addr xTmp0, addr kDec[srcOff], 1'i32)
              wmmaStore16BToLdsDev(addr sKd[dstOff], addr xTmp0)
          ldKd32x128(0); ldKd32x128(8); ldKd32x128(16); ldKd32x128(24)

          block:
            template uNewVal(k: static int): cfloat =
              sV[svOff + k] - ((sPart[svOff + k] + sPart[1024 + svOff + k]) +
                               (sPart[2048 + svOff + k] + sPart[3072 + svOff + k]))
            let uDstOff = int(uRow) * 32 + swz32
            cast[ptr uint64](addr sU[uDstOff])[] = wmmaPackHalf4Dev(uNewVal(0), uNewVal(1), uNewVal(2), uNewVal(3))
            cast[ptr uint64](addr sU[uDstOff + 4])[] = wmmaPackHalf4Dev(uNewVal(4), uNewVal(5), uNewVal(6), uNewVal(7))
          hippoSyncthreads()

          storeNative32(sPart, wPartBase, 0, 0, qs00)
          storeNative32(sPart, wPartBase, 0, 16, qs01)
          storeNative32(sPart, wPartBase, 16, 0, qs10)
          storeNative32(sPart, wPartBase, 16, 16, qs11)

          var fU0_0 {.noinit.}: HippoWmmaTileFrag; var fU0_1 {.noinit.}: HippoWmmaTileFrag
          var fU1_0 {.noinit.}: HippoWmmaTileFrag; var fU1_1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16TransSwz32(fU0_0, addr sU[0], 0, 0)
          wmmaLoadTile16TransSwz32(fU0_1, addr sU[0], 16, 0)
          wmmaLoadTile16TransSwz32(fU1_0, addr sU[0], 0, 16)
          wmmaLoadTile16TransSwz32(fU1_1, addr sU[0], 16, 16)

          var fKL0 {.noinit.}: HippoWmmaTileFrag; var fKL1 {.noinit.}: HippoWmmaTileFrag
          var fKH0 {.noinit.}: HippoWmmaTileFrag; var fKH1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16TransSwz128(fKL0, addr sKd[0], 0, int(kWarpBase))
          wmmaLoadTile16TransSwz128(fKL1, addr sKd[0], 16, int(kWarpBase))
          wmmaLoadTile16TransSwz128(fKH0, addr sKd[0], 0, int(kWarpBase) + 16)
          wmmaLoadTile16TransSwz128(fKH1, addr sKd[0], 16, int(kWarpBase) + 16)

          let gDecay = gDecA[h * nChunks + cIdx]
          template updSC32(fU0, fU1, fK0, fK1: HippoWmmaTileFrag, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
            let dS = wmmaMmaNative(fU1, fK1, wmmaMmaNative(fU0, fK0, hippoWmmaZeroF32()))
            r0 = hippoFmaf(r0, gDecay, hippoWmmaGetF32(dS, 0)); r1 = hippoFmaf(r1, gDecay, hippoWmmaGetF32(dS, 1))
            r2 = hippoFmaf(r2, gDecay, hippoWmmaGetF32(dS, 2)); r3 = hippoFmaf(r3, gDecay, hippoWmmaGetF32(dS, 3))
            r4 = hippoFmaf(r4, gDecay, hippoWmmaGetF32(dS, 4)); r5 = hippoFmaf(r5, gDecay, hippoWmmaGetF32(dS, 5))
            r6 = hippoFmaf(r6, gDecay, hippoWmmaGetF32(dS, 6)); r7 = hippoFmaf(r7, gDecay, hippoWmmaGetF32(dS, 7))
          updSC32(fU0_0, fU0_1, fKL0, fKL1, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
          updSC32(fU0_0, fU0_1, fKH0, fKH1, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
          updSC32(fU1_0, fU1_1, fKL0, fKL1, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
          updSC32(fU1_0, fU1_1, fKH0, fKH1, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

          # All 4 warps compute oIntra = Lqk * U_new in parallel reusing fU* already in registers.
          if warpId == 0'i32:
            var fL00 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz32(fL00, addr sLq[0], 0, 0)
            storeNative32(sV, 0, 0, 0, wmmaMmaNative(fL00, fU0_0, hippoWmmaZeroF32()))
          elif warpId == 1'i32:
            var fL00 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz32(fL00, addr sLq[0], 0, 0)
            storeNative32(sV, 0, 0, 16, wmmaMmaNative(fL00, fU1_0, hippoWmmaZeroF32()))
          elif warpId == 2'i32:
            var fL10 {.noinit.}: HippoWmmaTileFrag; var fL11 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz32(fL10, addr sLq[0], 16, 0)
            wmmaLoadTile16Swz32(fL11, addr sLq[0], 16, 16)
            storeNative32(sV, 0, 16, 0, wmmaMmaNative(fL11, fU0_1, wmmaMmaNative(fL10, fU0_0, hippoWmmaZeroF32())))
          else:
            var fL10 {.noinit.}: HippoWmmaTileFrag; var fL11 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz32(fL10, addr sLq[0], 16, 0)
            wmmaLoadTile16Swz32(fL11, addr sLq[0], 16, 16)
            storeNative32(sV, 0, 16, 16, wmmaMmaNative(fL11, fU1_1, wmmaMmaNative(fL10, fU1_0, hippoWmmaZeroF32())))
          hippoSyncthreads()

          if uRow < cLen:
            template outVal32(k: static int): cfloat =
              qScale * (((sPart[svOff + k] + sPart[1024 + svOff + k]) +
                         (sPart[2048 + svOff + k] + sPart[3072 + svOff + k])) + sV[svOff + k])
            let oIdx = (tBase + uRow) * vTokStride + h * 128'i32 + vBase0 + uCol
            if outRawFp16Flag != 0'i32:
              wmmaStore16BNtDev(addr o16[oIdx],
                                wmmaPackHalf4Dev(outVal32(0), outVal32(1), outVal32(2), outVal32(3)),
                                wmmaPackHalf4Dev(outVal32(4), outVal32(5), outVal32(6), outVal32(7)))
            else:
              wmmaStoreF32x4Dev(addr o[oIdx], outVal32(0), outVal32(1), outVal32(2), outVal32(3))
              wmmaStoreF32x4Dev(addr o[oIdx + 4'i32], outVal32(4), outVal32(5), outVal32(6), outVal32(7))
          # Barrier 5 eliminated (4 barriers/chunk): sW/sKd, sQ, sLq, sU are dead before Barrier 4;
          # sV[svOff..svOff+7] is intra-thread; sPart write in cIdx+1 occurs after Barrier 1 of cIdx+1.
          cIdx = cIdx + 1'i32

        template storeS8Cuda(vB, kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: cfloat) =
          let v0 = int64(vB + cg)
          let v1 = int64(vB + cg + 8'i32)
          S[stateBase + int64(kOff + ct2) * 128'i64 + v0] = r0
          S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v0] = r1
          S[stateBase + int64(kOff + ct2) * 128'i64 + v1] = r2
          S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v1] = r3
          S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v0] = r4
          S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v0] = r5
          S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v1] = r6
          S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v1] = r7
        storeS8Cuda(vBase0, kWarpBase, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
        storeS8Cuda(vBase0, kWarpBase + 16'i32, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
        storeS8Cuda(vBase1, kWarpBase, bL0, bL1, bL2, bL3, bL4, bL5, bL6, bL7)
        storeS8Cuda(vBase1, kWarpBase + 16'i32, bH0, bH1, bH2, bH3, bH4, bH5, bH6, bH7)

      proc deltaNet128WyStage2V16C32CudaKernel(
          stateData, outRawData: ptr cfloat,
          wWyIn, u0In, kDecIn, qDecIn, lqkIn: ptr uint16,
          gDecIn: ptr cfloat,
          nVHeads, seqLen, nChunks: cint, qScale: cfloat, outRawFp16Flag: cint)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(128, 2) $# $#$#".} =
        ## Opt #198/#204: Native CUDA C=32 V16 (256 blocks, 30KB smem, 5 barriers/chunk, overlapped LDG.128, 0 SHFL/STS.U16).
        var sBuf {.hippoShared16.}: array[64 * 128, uint16]
        var sPart {.hippoShared.}: array[4 * 32 * 16, cfloat]
        var sLq {.hippoShared16.}: array[32 * 32, uint16]
        var sU {.hippoShared16.}: array[32 * 32, uint16]
        var sV {.hippoShared.}: array[32 * 16, cfloat]
        let sW = cast[ptr UncheckedArray[uint16]](addr sBuf[0])
        let sKd = cast[ptr UncheckedArray[uint16]](addr sBuf[0])
        let sQ = cast[ptr UncheckedArray[uint16]](addr sBuf[32 * 128])

        let vBlk = cint(blockIdx.x)
        let h = cint(blockIdx.y)
        if h >= nVHeads:
          return
        let vBase = vBlk * 16'i32
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let cg = lane shr 2'i32
        let ct2 = (lane and 3'i32) shl 1'i32
        let kWarpBase = warpId * 32'i32

        let S = cast[ptr UncheckedArray[cfloat]](stateData)
        let o = cast[ptr UncheckedArray[cfloat]](outRawData)
        let o16 = cast[ptr UncheckedArray[uint16]](outRawData)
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
        template loadS8V16(kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
          let v0 = int64(vBase + cg)
          let v1 = int64(vBase + cg + 8'i32)
          r0 = S[stateBase + int64(kOff + ct2) * 128'i64 + v0]
          r1 = S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v0]
          r2 = S[stateBase + int64(kOff + ct2) * 128'i64 + v1]
          r3 = S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v1]
          r4 = S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v0]
          r5 = S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v0]
          r6 = S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v1]
          r7 = S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v1]
        loadS8V16(kWarpBase, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
        loadS8V16(kWarpBase + 16'i32, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)

        let ldRow0 = tid shr 4'i32
        let ldCol = (tid and 15'i32) * 8'i32
        let swz128 = int(ldCol) xor ((int(ldRow0) and 7) shl 3)
        let lqRow = tid shr 2'i32
        let lqCol = (tid and 3'i32) * 8'i32
        let swzLq32 = int(lqCol) xor (((int(lqRow) shr 1) and 3) shl 3)
        let uRow = tid shr 2'i32
        let uCol = (tid and 3'i32) * 4'i32
        let swzU32 = int(uCol) xor (((int(uRow) shr 1) and 3) shl 3)
        let wPartBase = int(warpId) * 512

        template storeNative16(dstArr: untyped, baseOff, rOff: int, accV: HippoWmmaFloat8) =
          let p0 = baseOff + (rOff + int(cg)) * 16 + int(ct2)
          let p1 = p0 + 8 * 16
          dstArr[p0] = hippoWmmaGetF32(accV, 0);     dstArr[p0 + 1] = hippoWmmaGetF32(accV, 1)
          dstArr[p1] = hippoWmmaGetF32(accV, 2);     dstArr[p1 + 1] = hippoWmmaGetF32(accV, 3)
          dstArr[p0 + 8] = hippoWmmaGetF32(accV, 4); dstArr[p0 + 9] = hippoWmmaGetF32(accV, 5)
          dstArr[p1 + 8] = hippoWmmaGetF32(accV, 6); dstArr[p1 + 9] = hippoWmmaGetF32(accV, 7)

        var cIdx = 0'i32
        while cIdx < nChunks:
          let tBase = cIdx * 32'i32
          let cLen = min(32'i32, seqLen - tBase)
          let chunkBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 4096'i64
          let lqBase = (int64(h) * int64(nChunks) + int64(cIdx)) * 1024'i64

          let uSrcOff = chunkBase + int64(uRow) * 128'i64 + int64(vBase + uCol)
          let pu0 = cast[ptr uint64](addr u0A[uSrcOff])[]
          let svOff = int(uRow) * 16 + int(uCol)
          var xTmp0 {.noinit.}: WmmaX16Dev
          var xTmp1 {.noinit.}: WmmaX16Dev
          template ldWQ32x128(rOff: static int) =
            block:
              let ti = ldRow0 + cint(rOff)
              let dstOff = int(ti) * 128 + swz128
              let srcOff = chunkBase + int64(ti) * 128'i64 + int64(ldCol)
              wmmaLoad16BOutDev(addr xTmp0, addr wWy[srcOff], 1'i32)
              wmmaLoad16BOutDev(addr xTmp1, addr qDec[srcOff], 1'i32)
              wmmaStore16BToLdsDev(addr sW[dstOff], addr xTmp0)
              wmmaStore16BToLdsDev(addr sQ[dstOff], addr xTmp1)
          ldWQ32x128(0); ldWQ32x128(8); ldWQ32x128(16)
          block:
            let ti = ldRow0 + 24'i32
            let dstOff = int(ti) * 128 + swz128
            let srcOff = chunkBase + int64(ti) * 128'i64 + int64(ldCol)
            wmmaLoad16BOutDev(addr xTmp0, addr wWy[srcOff], 1'i32)
            wmmaLoad16BOutDev(addr xTmp1, addr qDec[srcOff], 1'i32)
            var u0v, u1v, u2v, u3v: cfloat
            wmmaUnpackHalf4F32Dev(pu0, addr u0v, addr u1v, addr u2v, addr u3v)
            sV[svOff] = u0v; sV[svOff + 1] = u1v; sV[svOff + 2] = u2v; sV[svOff + 3] = u3v
            wmmaStore16BToLdsDev(addr sW[dstOff], addr xTmp0)
            wmmaStore16BToLdsDev(addr sQ[dstOff], addr xTmp1)

          wmmaLoad16BOutDev(addr xTmp0, addr lqk[lqBase + int64(lqRow) * 32'i64 + int64(lqCol)], 1'i32)
          wmmaStore16BToLdsDev(addr sLq[int(lqRow) * 32 + swzLq32], addr xTmp0)
          hippoSyncthreads()

          let fBS0L = cCudaPackFrag4FromNativeAcc(aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
          let fBS0H = cCudaPackFrag4FromNativeAcc(aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)

          var fA0 {.noinit.}: HippoWmmaTileFrag
          var fA1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16Swz128(fA0, addr sW[0], 0, int(kWarpBase))
          wmmaLoadTile16Swz128(fA1, addr sW[0], 0, int(kWarpBase) + 16)
          let ws0 = wmmaMmaNative(fA1, fBS0H, wmmaMmaNative(fA0, fBS0L, hippoWmmaZeroF32()))
          wmmaLoadTile16Swz128(fA0, addr sW[0], 16, int(kWarpBase))
          wmmaLoadTile16Swz128(fA1, addr sW[0], 16, int(kWarpBase) + 16)
          let ws1 = wmmaMmaNative(fA1, fBS0H, wmmaMmaNative(fA0, fBS0L, hippoWmmaZeroF32()))

          wmmaLoadTile16Swz128(fA0, addr sQ[0], 0, int(kWarpBase))
          wmmaLoadTile16Swz128(fA1, addr sQ[0], 0, int(kWarpBase) + 16)
          let qs0 = wmmaMmaNative(fA1, fBS0H, wmmaMmaNative(fA0, fBS0L, hippoWmmaZeroF32()))
          wmmaLoadTile16Swz128(fA0, addr sQ[0], 16, int(kWarpBase))
          wmmaLoadTile16Swz128(fA1, addr sQ[0], 16, int(kWarpBase) + 16)
          let qs1 = wmmaMmaNative(fA1, fBS0H, wmmaMmaNative(fA0, fBS0L, hippoWmmaZeroF32()))

          storeNative16(sPart, wPartBase, 0, ws0)
          storeNative16(sPart, wPartBase, 16, ws1)
          hippoSyncthreads()

          block:
            let ti0 = ldRow0
            let ti1 = ldRow0 + 8'i32
            let ti2 = ldRow0 + 16'i32
            let ti3 = ldRow0 + 24'i32
            wmmaLoad16BOutDev(addr xTmp0, addr kDec[chunkBase + int64(ti0) * 128'i64 + int64(ldCol)], 1'i32)
            wmmaLoad16BOutDev(addr xTmp1, addr kDec[chunkBase + int64(ti1) * 128'i64 + int64(ldCol)], 1'i32)
            template uNewVal(k: static int): cfloat =
              sV[svOff + k] - ((sPart[svOff + k] + sPart[512 + svOff + k]) +
                               (sPart[1024 + svOff + k] + sPart[1536 + svOff + k]))
            let uPacked = wmmaPackHalf4Dev(uNewVal(0), uNewVal(1), uNewVal(2), uNewVal(3))
            wmmaStore16BToLdsDev(addr sKd[int(ti0) * 128 + swz128], addr xTmp0)
            wmmaStore16BToLdsDev(addr sKd[int(ti1) * 128 + swz128], addr xTmp1)
            wmmaLoad16BOutDev(addr xTmp0, addr kDec[chunkBase + int64(ti2) * 128'i64 + int64(ldCol)], 1'i32)
            wmmaLoad16BOutDev(addr xTmp1, addr kDec[chunkBase + int64(ti3) * 128'i64 + int64(ldCol)], 1'i32)
            cast[ptr uint64](addr sU[int(uRow) * 32 + swzU32])[] = uPacked
            wmmaStore16BToLdsDev(addr sKd[int(ti2) * 128 + swz128], addr xTmp0)
            wmmaStore16BToLdsDev(addr sKd[int(ti3) * 128 + swz128], addr xTmp1)
          hippoSyncthreads()

          storeNative16(sPart, wPartBase, 0, qs0)
          storeNative16(sPart, wPartBase, 16, qs1)

          var fU0 {.noinit.}: HippoWmmaTileFrag; var fU1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16TransSwz32(fU0, addr sU[0], 0, 0)
          wmmaLoadTile16TransSwz32(fU1, addr sU[0], 16, 0)

          var fKL0 {.noinit.}: HippoWmmaTileFrag; var fKL1 {.noinit.}: HippoWmmaTileFrag
          var fKH0 {.noinit.}: HippoWmmaTileFrag; var fKH1 {.noinit.}: HippoWmmaTileFrag
          wmmaLoadTile16TransSwz128(fKL0, addr sKd[0], 0, int(kWarpBase))
          wmmaLoadTile16TransSwz128(fKL1, addr sKd[0], 16, int(kWarpBase))
          wmmaLoadTile16TransSwz128(fKH0, addr sKd[0], 0, int(kWarpBase) + 16)
          wmmaLoadTile16TransSwz128(fKH1, addr sKd[0], 16, int(kWarpBase) + 16)

          let gDecay = gDecA[h * nChunks + cIdx]
          template updSV16(fK0, fK1: HippoWmmaTileFrag, r0, r1, r2, r3, r4, r5, r6, r7: var cfloat) =
            let dS = wmmaMmaNative(fU1, fK1, wmmaMmaNative(fU0, fK0, hippoWmmaZeroF32()))
            r0 = hippoFmaf(r0, gDecay, hippoWmmaGetF32(dS, 0)); r1 = hippoFmaf(r1, gDecay, hippoWmmaGetF32(dS, 1))
            r2 = hippoFmaf(r2, gDecay, hippoWmmaGetF32(dS, 2)); r3 = hippoFmaf(r3, gDecay, hippoWmmaGetF32(dS, 3))
            r4 = hippoFmaf(r4, gDecay, hippoWmmaGetF32(dS, 4)); r5 = hippoFmaf(r5, gDecay, hippoWmmaGetF32(dS, 5))
            r6 = hippoFmaf(r6, gDecay, hippoWmmaGetF32(dS, 6)); r7 = hippoFmaf(r7, gDecay, hippoWmmaGetF32(dS, 7))
          updSV16(fKL0, fKL1, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
          updSV16(fKH0, fKH1, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)

          if warpId == 0'i32:
            var fL00 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz32(fL00, addr sLq[0], 0, 0)
            storeNative16(sV, 0, 0, wmmaMmaNative(fL00, fU0, hippoWmmaZeroF32()))
          elif warpId == 1'i32:
            var fL10 {.noinit.}: HippoWmmaTileFrag; var fL11 {.noinit.}: HippoWmmaTileFrag
            wmmaLoadTile16Swz32(fL10, addr sLq[0], 16, 0)
            wmmaLoadTile16Swz32(fL11, addr sLq[0], 16, 16)
            storeNative16(sV, 0, 16, wmmaMmaNative(fL11, fU1, wmmaMmaNative(fL10, fU0, hippoWmmaZeroF32())))
          hippoSyncthreads()

          if uRow < cLen:
            template outVal16(k: static int): cfloat =
              qScale * (((sPart[svOff + k] + sPart[512 + svOff + k]) +
                         (sPart[1024 + svOff + k] + sPart[1536 + svOff + k])) + sV[svOff + k])
            let oIdx = (tBase + uRow) * vTokStride + h * 128'i32 + vBase + uCol
            if outRawFp16Flag != 0'i32:
              cast[ptr uint64](addr o16[oIdx])[] =
                wmmaPackHalf4Dev(outVal16(0), outVal16(1), outVal16(2), outVal16(3))
            else:
              wmmaStoreF32x4Dev(addr o[oIdx], outVal16(0), outVal16(1), outVal16(2), outVal16(3))
          # Opt #205: Barrier 5 eliminated (4 barriers/chunk): sW/sKd, sQ, sLq, sU are dead before Barrier 4;
          # sV[svOff..svOff+3] is intra-thread; sPart write in cIdx+1 occurs after Barrier 1 of cIdx+1.
          cIdx = cIdx + 1'i32

        template storeS8V16(kOff: cint, r0, r1, r2, r3, r4, r5, r6, r7: cfloat) =
          let v0 = int64(vBase + cg)
          let v1 = int64(vBase + cg + 8'i32)
          S[stateBase + int64(kOff + ct2) * 128'i64 + v0] = r0
          S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v0] = r1
          S[stateBase + int64(kOff + ct2) * 128'i64 + v1] = r2
          S[stateBase + int64(kOff + ct2 + 1'i32) * 128'i64 + v1] = r3
          S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v0] = r4
          S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v0] = r5
          S[stateBase + int64(kOff + ct2 + 8'i32) * 128'i64 + v1] = r6
          S[stateBase + int64(kOff + ct2 + 9'i32) * 128'i64 + v1] = r7
        storeS8V16(kWarpBase, aL0, aL1, aL2, aL3, aL4, aL5, aL6, aL7)
        storeS8V16(kWarpBase + 16'i32, aH0, aH1, aH2, aH3, aH4, aH5, aH6, aH7)
    {.pop.}

    var gDeltaNetCuCount = -1
    proc getDeltaNetCuCount(): int =
      ## Return cached GPU CU/WGP count for DeltaNet prefill kernel selection.
      if gDeltaNetCuCount < 0:
        gDeltaNetCuCount = max(1, hippoDeviceInfo().cuCount)
      gDeltaNetCuCount

proc canDeltaNetWyPrefill*(headKDim, headVDim, nVHeads, seqLen, workBufBytes: int): bool =
  ## Return true when gpuDeltaNetStepGated dispatches the chunkwise WY WMMA prefill path supporting FP16 QKV/Z/outRaw.
  when HippoWarpSize >= 32 and HasWmma16:
    if not gpuSupportsWmma16():
      return false
    let minSeq = when HippoRuntime == "CUDA": (if gpuSupportsSmallWmma16(): 32 else: PrefillWmmaMinSeq) else: 64
    if headKDim != 128 or headVDim != 128 or seqLen < minSeq or nVHeads <= 0:
      return false
    when HippoRuntime == "CUDA":
      let nChunks32 = (seqLen + 31) div 32
      let needBytes32 = 4 * nVHeads * nChunks32 * 4096 * sizeof(uint16) +
                        nVHeads * nChunks32 * 1024 * sizeof(uint16) +
                        nVHeads * nChunks32 * sizeof(float32)
      if workBufBytes >= needBytes32:
        return true
      if seqLen < 64:
        return false
    let nChunks = (seqLen + 15) div 16
    let matBytes = nVHeads * nChunks * 2048 * sizeof(uint16)
    let lqkBytes = nVHeads * nChunks * 256 * sizeof(uint16)
    let gDecBytes = nVHeads * nChunks * sizeof(float32)
    workBufBytes >= 4 * matBytes + lqkBytes + gDecBytes
  else:
    discard headKDim; discard headVDim; discard nVHeads; discard seqLen; discard workBufBytes
    false

proc deltaNetReplayStepElems*(nKHeads, nVHeads: int): int =
  ## Return 4-float-aligned element count per replay step for 128x128 DeltaNet snap0 rollback.
  (nKHeads * 128 + nVHeads * 128 + 2 * nVHeads + 3) and (not 3)

proc gpuDeltaNetReplayFromSnap0*(state, snap0, replayBuf: pointer,
                                 nKHeads, nVHeads, nReplay: int,
                                 stream: HippoStream) =
  ## Restore 128x128 DeltaNet state from snap0 and replay nReplay steps in registers.
  when HippoWarpSize >= 32:
    var sPtr = state; var snPtr = snap0; var repPtr = replayBuf
    var nkh = nKHeads.cint; var nvh = nVHeads.cint; var nr = nReplay.cint
    hippoLaunchKernel(deltaNetReplay128FromSnap0Kernel, gridDim = newDim3(nVHeads.uint32),
                      blockDim = newDim3(512'u32), stream = stream,
                      args = hippoArgs(sPtr, snPtr, repPtr, nkh, nvh, nr))
  else:
    discard state; discard snap0; discard replayBuf
    discard nKHeads; discard nVHeads; discard nReplay; discard stream

proc gpuDeltaNetStepGated*(state, q, k, v, gate, beta, z, normW, output: pointer,
                           nKHeads, nVHeads, headKDim, headVDim, seqLen: int,
                           eps: float32, useSigmoid: bool, stream: HippoStream,
                           snapOut: pointer = nil,
                           workBuf: pointer = nil, workBufBytes: int = 0,
                           outFp16: pointer = nil,
                           qkvIsFp16 = false, zIsFp16 = false,
                           outRawIsFp16 = false,
                           replayBuf: pointer = nil): bool {.discardable.} =
  ## Run fused DeltaNet recurrence + per-head gated RMSNorm (optional FP16 QKV/Z/outRaw/output; returns true when outFp16 was written).
  let qScale = cfloat(1.0 / math.sqrt(float(headKDim)))
  let grid = newDim3(nVHeads.uint32)
  var sPtr = state; var qPtr = q; var kPtr = k; var vPtr = v
  var gPtr = gate; var bPtr = beta; var zPtr = z; var nwPtr = normW; var oPtr = output
  var o16Ptr = outFp16
  var snPtr = snapOut
  var repPtr = replayBuf
  var nkh = nKHeads.cint; var nvh = nVHeads.cint
  var sl = seqLen.cint; var qs = qScale; var e = eps.cfloat
  var sf = if useSigmoid: 1'i32 else: 0'i32
  when not (HippoWarpSize >= 32):
    discard qkvIsFp16; discard zIsFp16; discard outRawIsFp16; discard repPtr
  when HippoWarpSize >= 32:
    if headKDim == 128 and headVDim == 128:
      var z16Flag = if zIsFp16: 1'i32 else: 0'i32
      when HasWmma16:
        when HippoRuntime == "CUDA":
          let wyMinSeq = if gpuSupportsSmallWmma16(): 32 else: PrefillWmmaMinSeq
          if gpuSupportsWmma16() and seqLen >= wyMinSeq and snapOut == nil and workBuf != nil:
            let nChunks32 = (seqLen + 31) div 32
            let matBytes32 = nVHeads * nChunks32 * 4096 * sizeof(uint16)
            let lqkBytes32 = nVHeads * nChunks32 * 1024 * sizeof(uint16)
            let gDecBytes32 = nVHeads * nChunks32 * sizeof(float32)
            let needBytes32 = 4 * matBytes32 + lqkBytes32 + gDecBytes32
            if workBufBytes >= needBytes32:
              let baseAddr = cast[uint](workBuf)
              var wWyP = cast[pointer](baseAddr)
              var u0P = cast[pointer](baseAddr + uint(matBytes32))
              var kDecP = cast[pointer](baseAddr + uint(2 * matBytes32))
              var qDecP = cast[pointer](baseAddr + uint(3 * matBytes32))
              var lqkP = cast[pointer](baseAddr + uint(4 * matBytes32))
              var gDecP = cast[pointer](baseAddr + uint(4 * matBytes32 + lqkBytes32))
              var nc = nChunks32.cint
              var qkv16Flag = if qkvIsFp16: 1'i32 else: 0'i32
              var outRaw16Flag = if outRawIsFp16 and outFp16 != nil: 1'i32 else: 0'i32
              hippoLaunchKernel(deltaNet128WyStage1C32CudaKernel,
                                gridDim = newDim3(nVHeads.uint32, nChunks32.uint32),
                                blockDim = newDim3(128'u32), stream = stream,
                                args = hippoArgs(wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                 qPtr, kPtr, vPtr, gPtr, bPtr, nkh, nvh, sl, nc, qkv16Flag))
              if nVHeads >= 16 and nChunks32 <= 3:
                hippoLaunchKernel(deltaNet128WyStage2V32C32CudaKernel,
                                  gridDim = newDim3(4'u32, nVHeads.uint32),
                                  blockDim = newDim3(128'u32), stream = stream,
                                  args = hippoArgs(sPtr, oPtr, wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                   nvh, sl, nc, qs, outRaw16Flag))
              else:
                hippoLaunchKernel(deltaNet128WyStage2V16C32CudaKernel,
                                  gridDim = newDim3(8'u32, nVHeads.uint32),
                                  blockDim = newDim3(128'u32), stream = stream,
                                  args = hippoArgs(sPtr, oPtr, wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                   nvh, sl, nc, qs, outRaw16Flag))
              hippoLaunchKernel(deltaNetGatedRmsNorm128Kernel,
                                gridDim = newDim3(uint32((nVHeads * seqLen + 3) div 4)),
                                blockDim = newDim3(128'u32), stream = stream,
                                args = hippoArgs(oPtr, zPtr, nwPtr, o16Ptr, nvh, sl, e, sf,
                                                 outRaw16Flag, z16Flag))
              return outFp16 != nil
        if gpuSupportsWmma16() and seqLen >= 64 and snapOut == nil and workBuf != nil:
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
            var qkv16Flag = if qkvIsFp16: 1'i32 else: 0'i32
            var outRaw16Flag = if outRawIsFp16 and outFp16 != nil: 1'i32 else: 0'i32
            hippoLaunchKernel(deltaNet128WyStage1Kernel,
                              gridDim = newDim3(nVHeads.uint32, nChunks.uint32),
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                               qPtr, kPtr, vPtr, gPtr, bPtr, nkh, nvh, sl, nc, qkv16Flag))
            when HippoRuntime == "HIP":
              if getDeltaNetCuCount() < 32 and zIsFp16 and outFp16 != nil and
                  nVHeads * nChunks * 2048 < 1_000_000_000:
                if useSigmoid:
                  hippoLaunchKernel(deltaNet128WyStage2Fused512SigmoidKernel,
                                    gridDim = newDim3(nVHeads.uint32),
                                    blockDim = newDim3(512'u32), stream = stream,
                                    args = hippoArgs(sPtr, o16Ptr, wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                     zPtr, nwPtr, nvh, sl, nc, qs, e))
                else:
                  hippoLaunchKernel(deltaNet128WyStage2Fused512SiluKernel,
                                    gridDim = newDim3(nVHeads.uint32),
                                    blockDim = newDim3(512'u32), stream = stream,
                                    args = hippoArgs(sPtr, o16Ptr, wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                     zPtr, nwPtr, nvh, sl, nc, qs, e))
                return true
            if getDeltaNetCuCount() < 32:
              hippoLaunchKernel(deltaNet128WyStage2V32Kernel,
                                gridDim = newDim3(4'u32, nVHeads.uint32),
                                blockDim = newDim3(128'u32), stream = stream,
                                args = hippoArgs(sPtr, oPtr, wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                 nvh, sl, nc, qs, outRaw16Flag))
            else:
              hippoLaunchKernel(deltaNet128WyStage2V16Kernel,
                                gridDim = newDim3(8'u32, nVHeads.uint32),
                                blockDim = newDim3(128'u32), stream = stream,
                                args = hippoArgs(sPtr, oPtr, wWyP, u0P, kDecP, qDecP, lqkP, gDecP,
                                                 nvh, sl, nc, qs, outRaw16Flag))
            hippoLaunchKernel(deltaNetGatedRmsNorm128Kernel,
                              gridDim = newDim3(uint32((nVHeads * seqLen + 3) div 4)),
                              blockDim = newDim3(128'u32), stream = stream,
                              args = hippoArgs(oPtr, zPtr, nwPtr, o16Ptr, nvh, sl, e, sf,
                                               outRaw16Flag, z16Flag))
            return outFp16 != nil
      if seqLen >= 16 and snapOut == nil:
        var in16Zero = 0'i32
        let gridP = newDim3(nVHeads.uint32, 8'u32)
        hippoLaunchKernel(deltaNet128ZeroBarrierKernel, gridDim = gridP,
                          blockDim = newDim3(64'u32), stream = stream,
                          args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, oPtr,
                                           nkh, nvh, sl, qs))
        hippoLaunchKernel(deltaNetGatedRmsNorm128Kernel,
                          gridDim = newDim3(uint32((nVHeads * seqLen + 3) div 4)),
                          blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(oPtr, zPtr, nwPtr, o16Ptr, nvh, sl, e, sf,
                                           in16Zero, z16Flag))
        return outFp16 != nil
      elif seqLen == 1 and snapOut == nil:
        hippoLaunchKernel(deltaNetGated128F4SingleKernel, gridDim = grid,
                          blockDim = newDim3(512'u32), stream = stream,
                          args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                           nkh, nvh, qs, e, sf))
      else:
        hippoLaunchKernel(deltaNetGated128RegKernel, gridDim = grid,
                          blockDim = newDim3(512'u32), stream = stream,
                          args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr, snPtr, repPtr,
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
  template defineDeltaNetGated128RegBatchedKernel(kName: untyped, fp16Out: static bool) =
    proc kName(
      stateData, altStateData, qData, kData, vData, gateData, betaData, zData, normW, outData: ptr cfloat,
      slotArr, parityArr: ptr cint, recSlotElems: int64,
      nKHeads, nVHeads: cint,
      qScale, eps: cfloat, useSigmoidFlag: cint
    ) {.hippoGlobal.} =
      ## Batched 16-warp float4 Gated DeltaNet + fused in-warp RMSNorm (optional direct FP16 output).
      var sK {.hippoShared.}: array[512 * 4, cfloat]
      var sO {.hippoShared.}: array[512 * 4, cfloat]

      let h = cint(blockIdx.x)
      let t = cint(blockIdx.y)
      if h >= nVHeads:
        return
      let slot = cast[ptr UncheckedArray[cint]](slotArr)[t]
      let useAlt = altStateData != nil and parityArr != nil and cast[ptr UncheckedArray[cint]](parityArr)[t] != 0'i32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let kBase = warpId * 8'i32
      let vOff = lane * 4'i32
      let kh = h mod nKHeads

      let S = cast[ptr UncheckedArray[cfloat]](
        addr cast[ptr UncheckedArray[cfloat]](if useAlt: altStateData else: stateData)[int64(slot) * recSlotElems])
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
      dnLoad4Nt(S, colBase + 0'i64, r00, r01, r02, r03)
      dnLoad4Nt(S, colBase + 128'i64, r10, r11, r12, r13)
      dnLoad4Nt(S, colBase + 256'i64, r20, r21, r22, r23)
      dnLoad4Nt(S, colBase + 384'i64, r30, r31, r32, r33)
      dnLoad4Nt(S, colBase + 512'i64, r40, r41, r42, r43)
      dnLoad4Nt(S, colBase + 640'i64, r50, r51, r52, r53)
      dnLoad4Nt(S, colBase + 768'i64, r60, r61, r62, r63)
      dnLoad4Nt(S, colBase + 896'i64, r70, r71, r72, r73)

      dn128F4Step(sK, sO, S, q, k, v, gate, beta, z, nw, o,
                  r00, r01, r02, r03, r10, r11, r12, r13,
                  r20, r21, r22, r23, r30, r31, r32, r33,
                  r40, r41, r42, r43, r50, r51, r52, r53,
                  r60, r61, r62, r63, r70, r71, r72, r73,
                  colBase, qkBase, vBase, gIdx, warpId, lane, vOff,
                  qScale, eps, useSigmoidFlag, storeSInline = true,
                  cast[ptr UncheckedArray[cfloat]](nil), false, 0'i64,
                  outIsFp16 = fp16Out)

  defineDeltaNetGated128RegBatchedKernel(deltaNetGated128RegBatchedKernel, false)
  defineDeltaNetGated128RegBatchedKernel(deltaNetGated128RegBatchedFp16Kernel, true)

proc gpuDeltaNetStepGatedBatched*(state, q, k, v, gate, beta, z, normW, output, slotBuf: pointer,
                                  recSlotElems: int64,
                                  nKHeads, nVHeads, headKDim, headVDim, batchSize: int,
                                  eps: float32, useSigmoid: bool, stream: HippoStream,
                                  altState: pointer = nil, parityBuf: pointer = nil,
                                  outIsFp16 = false): bool {.discardable.} =
  ## Run batched multi-slot fused DeltaNet recurrence + gated RMSNorm in a single launch (optional direct FP16 output).
  result = false
  let qScale = cfloat(1.0 / math.sqrt(float(headKDim)))
  let grid = newDim3(nVHeads.uint32, batchSize.uint32)
  var sPtr = state; var altPtr = altState; var qPtr = q; var kPtr = k; var vPtr = v
  var gPtr = gate; var bPtr = beta; var zPtr = z; var nwPtr = normW; var oPtr = output
  var slPtr = slotBuf; var parPtr = parityBuf; var rse = recSlotElems
  var nkh = nKHeads.cint; var nvh = nVHeads.cint
  var qs = qScale; var e = eps.cfloat
  var sf = if useSigmoid: 1'i32 else: 0'i32
  when HippoWarpSize >= 32:
    if headKDim == 128 and headVDim == 128:
      if outIsFp16:
        hippoLaunchKernel(deltaNetGated128RegBatchedFp16Kernel, gridDim = grid,
                          blockDim = newDim3(512'u32), stream = stream,
                          args = hippoArgs(sPtr, altPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                           slPtr, parPtr, rse, nkh, nvh, qs, e, sf))
        return true
      hippoLaunchKernel(deltaNetGated128RegBatchedKernel, gridDim = grid,
                        blockDim = newDim3(512'u32), stream = stream,
                        args = hippoArgs(sPtr, altPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                         slPtr, parPtr, rse, nkh, nvh, qs, e, sf))
      return false
  else:
    discard altPtr; discard parPtr; discard outIsFp16
  var bSize = 32
  while bSize < headVDim and bSize < GpuBlockSize:
    bSize = bSize shl 1
  let blk = newDim3(bSize.uint32)
  var hkd = headKDim.cint; var hvd = headVDim.cint
  hippoLaunchKernel(deltaNetRecurrentGatedBatchedKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                     slPtr, rse, nkh, nvh, hkd, hvd, qs, e, sf))

# ---------------------------------------------------------------------------
# Multi-slot batched MTP verify kernels (verifyLen sequential tokens per slot)
# ---------------------------------------------------------------------------

proc conv1dSiluSplitL2NormBatchedMtpKernel(convState, qOut, kOut, vOut, zOut, input, convW,
                                           snapOut: ptr cfloat,
                                           slotArr: ptr cint, convSlotElems: int64,
                                           inStride, nKHeads, headDim, vDim, convK,
                                           verifyLen, snapMaxSteps, compactSnapFlag: cint,
                                           eps: cfloat) {.hippoGlobal.} =
  ## Batched MTP fused conv1d + SiLU + optional Z split + QKV split + L2 norm with per-slot snapshots.
  when HippoWarpSize >= 32:
    var sSq {.hippoShared.}: array[16, cfloat]
  else:
    var sSq {.hippoShared.}: array[256, cfloat]
  let blk = cint(blockIdx.x)
  let b = cint(blockIdx.y)
  let d = cint(threadIdx.x)
  let tid = int(d)
  let qDim = nKHeads * headDim
  let convDim = 2'i32 * qDim + vDim
  let convBlocks = 2'i32 * nKHeads + (vDim div headDim)
  let inp = cast[ptr UncheckedArray[cfloat]](input)
  let tokBase = b * verifyLen

  if blk >= convBlocks:
    if zOut != nil:
      let zArr = cast[ptr UncheckedArray[cfloat]](zOut)
      let zCh = (blk - convBlocks) * headDim + d
      var v = 0'i32
      while v < verifyLen:
        let t = tokBase + v
        zArr[t * vDim + zCh] = inp[t * inStride + convDim + zCh]
        v = v + 1'i32
    return

  let slot = cast[ptr UncheckedArray[cint]](slotArr)[b]
  let st = cast[ptr UncheckedArray[cfloat]](
    addr cast[ptr UncheckedArray[cfloat]](convState)[int64(slot) * convSlotElems])
  let snapBaseSlot = int64(slot) * int64(snapMaxSteps) * convSlotElems
  let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
  let ch = blk * headDim + d
  let isQK = blk < 2'i32 * nKHeads
  let w = cast[ptr UncheckedArray[cfloat]](convW)
  let qArr = cast[ptr UncheckedArray[cfloat]](qOut)
  let kArr = cast[ptr UncheckedArray[cfloat]](kOut)
  let vArr = cast[ptr UncheckedArray[cfloat]](vOut)
  let wBase = ch * convK
  let histLen = convK - 1'i32

  var h0 = 0.0'f32; var h1 = 0.0'f32; var h2 = 0.0'f32
  var w0 = 0.0'f32; var w1 = 0.0'f32; var w2 = 0.0'f32; var w3 = 0.0'f32
  if convK == 4'i32:
    h0 = st[ch]
    h1 = st[convDim + ch]
    h2 = st[2'i32 * convDim + ch]
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr w[wBase], w0, w1, w2, w3)
    else:
      w0 = w[wBase]; w1 = w[wBase + 1'i32]; w2 = w[wBase + 2'i32]; w3 = w[wBase + 3'i32]

  var v = 0'i32
  while v < verifyLen:
    let t = tokBase + v
    let xNew = inp[t * inStride + ch]
    var sum = 0.0'f32
    if convK == 4'i32:
      sum = hippoFmaf(h0, w0, hippoFmaf(h1, w1, hippoFmaf(h2, w2, xNew * w3)))
      h0 = h1
      h1 = h2
      h2 = xNew
      if snapOut != nil and v < verifyLen - 1'i32:
        if compactSnapFlag != 0'i32:
          if v == 0'i32:
            # Opt #134: Store only snap[0] = [H1, H2, x0] non-temporally (3x less traffic, 0 L2 pollution).
            let sb = snapBaseSlot + int64(ch)
            dnStoreNtF32(snap, sb, h0)
            dnStoreNtF32(snap, sb + int64(convDim), h1)
            dnStoreNtF32(snap, sb + int64(2'i32 * convDim), h2)
        else:
          let sb = snapBaseSlot + int64(v) * convSlotElems + int64(ch)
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
      if snapOut != nil and v < verifyLen - 1'i32:
        let sb = snapBaseSlot + int64(v) * convSlotElems
        k = 0'i32
        while k < histLen:
          snap[sb + int64(k) * int64(convDim) + int64(ch)] = st[k * convDim + ch]
          k = k + 1'i32

    let val = sum / (1.0'f32 + hippoExpf(-sum))
    if isQK:
      var totalSq = 0.0'f32
      when HippoWarpSize >= 32:
        let nWarps = int(headDim) shr 5
        let sqSlot = int(v and 1'i32) * 8
        let warpId = tid shr 5
        let lane = tid and 31
        let wSum = warpReduceSum(val * val)
        if lane == 0:
          sSq[sqSlot + warpId] = wSum
        hippoSyncthreads()
        var wi = 0
        while wi < nWarps:
          totalSq = totalSq + sSq[sqSlot + wi]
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

    v = v + 1'i32

  if convK == 4'i32:
    st[ch] = h0
    st[convDim + ch] = h1
    st[2'i32 * convDim + ch] = h2

proc gpuConv1dSiluSplitL2NormBatchedMtp*(convState, qOut, kOut, vOut, zOut, input, convW,
                                         slotIdBuf: pointer, convSlotElems: int64,
                                         inStride, nKHeads, headDim, vDim, convK,
                                         batchSlots, verifyLen, snapMaxSteps: int,
                                         eps: float32, stream: HippoStream,
                                         snapOut: pointer = nil,
                                         compactSnap = false) =
  ## Run batched MTP fused conv1d + SiLU + optional Z/QKV split + Q/K L2 norm with per-slot snapshots.
  let convBlocks = 2 * nKHeads + (vDim div headDim)
  let totalBlocks = if zOut != nil: convBlocks + (vDim div headDim) else: convBlocks
  let grid = newDim3(totalBlocks.uint32, batchSlots.uint32)
  let blk = newDim3(headDim.uint32)
  var stP = convState; var qP = qOut; var kP = kOut; var vP = vOut; var zP = zOut
  var iP = input; var wP = convW; var snP = snapOut; var slP = slotIdBuf; var cse = convSlotElems
  var ins = inStride.cint; var nkh = nKHeads.cint; var hd = headDim.cint
  var vd = vDim.cint; var ck = convK.cint; var vl = verifyLen.cint; var sms = snapMaxSteps.cint
  var csf = if compactSnap and convK == 4 and verifyLen >= 2 and verifyLen <= 4: 1'i32 else: 0'i32
  var e = eps.cfloat
  hippoLaunchKernel(conv1dSiluSplitL2NormBatchedMtpKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(stP, qP, kP, vP, zP, iP, wP, snP, slP, cse,
                                     ins, nkh, hd, vd, ck, vl, sms, csf, e))

proc deltaNetRecurrentGatedBatchedMtpKernel(
  stateData, qData, kData, vData, gateData, betaData, zData, normW, outData, snapOut: ptr cfloat,
  slotArr: ptr cint, recSlotElems: int64,
  nKHeads, nVHeads, headKDim, headVDim, verifyLen, snapMaxSteps: cint,
  qScale, eps: cfloat, useSigmoidFlag: cint
) {.hippoGlobal.} =
  ## Batched MTP fallback Gated DeltaNet recurrence + RMSNorm with per-slot full snapshots.
  var sQ {.hippoShared.}: array[256, cfloat]
  var sK {.hippoShared.}: array[256, cfloat]
  var sRed {.hippoShared.}: array[256, cfloat]
  let h = cint(blockIdx.x)
  let b = cint(blockIdx.y)
  let tid = cint(threadIdx.x)
  if h >= nVHeads:
    return
  let slot = cast[ptr UncheckedArray[cint]](slotArr)[b]
  let kh = h mod nKHeads
  let S = cast[ptr UncheckedArray[cfloat]](
    addr cast[ptr UncheckedArray[cfloat]](stateData)[int64(slot) * recSlotElems])
  let snapBaseSlot = int64(slot) * int64(snapMaxSteps) * recSlotElems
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
  let qTokStride = nKHeads * headKDim
  let vTokStride = nVHeads * headVDim
  let blkThreads = int(blockDim.x)
  let tokBase = b * verifyLen

  var step = 0'i32
  while step < verifyLen:
    let t = tokBase + step
    let qBase = t * qTokStride + kh * headKDim
    var loadIdx = tid
    while loadIdx < headKDim:
      sQ[loadIdx] = q[qBase + loadIdx]
      sK[loadIdx] = k[qBase + loadIdx]
      loadIdx = loadIdx + cint(blkThreads)
    hippoSyncthreads()

    let decay = hippoExpf(gate[t * nVHeads + h])
    let bv = beta[t * nVHeads + h]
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
      let delta = bv * (vVal - kvMem)
      var outVal = 0.0'f32
      let doSnap = snapOut != nil and step < verifyLen - 1'i32
      let snapStepOff = snapBaseSlot + int64(step) * recSlotElems
      kIdx = 0'i32
      while kIdx < headKDim:
        let off = stateBase + int64(kIdx) * int64(headVDim) + int64(tid)
        let newS = hippoFmaf(sK[kIdx], delta, decay * S[off])
        S[off] = newS
        if doSnap:
          snap[snapStepOff + off] = newS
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
    step = step + 1'i32

when HippoWarpSize >= 32:
  template defineDeltaNetGated128RegBatchedMtpKernel(kName: untyped, fp16Out: static bool) =
    proc kName(
      stateData, qData, kData, vData, gateData, betaData, zData, normW, outData,
      snapOut, replayOut: ptr cfloat,
      slotArr, parityArr: ptr cint, recSlotElems, replaySlotElems: int64,
      nKHeads, nVHeads, verifyLen, snapMaxSteps: cint,
      qScale, eps: cfloat, useSigmoidFlag: cint
    ) {.hippoGlobal.} =
      ## Batched MTP 16-warp float4 Gated DeltaNet + fused RMSNorm (optional direct FP16 output).
      var sK {.hippoShared.}: array[512 * 4, cfloat]
      var sO {.hippoShared.}: array[512 * 4, cfloat]

      let h = cint(blockIdx.x)
      let b = cint(blockIdx.y)
      if h >= nVHeads:
        return
      let slot = cast[ptr UncheckedArray[cint]](slotArr)[b]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let kBase = warpId * 8'i32
      let vOff = lane * 4'i32
      let kh = h mod nKHeads

      let deferPingPong = snapOut != nil and replayOut != nil
      let parity = if deferPingPong and parityArr != nil: cast[ptr UncheckedArray[cint]](parityArr)[b] else: 0'i32
      let slotOff = int64(slot) * recSlotElems
      let S = cast[ptr UncheckedArray[cfloat]](
        addr cast[ptr UncheckedArray[cfloat]](if parity != 0'i32: snapOut else: stateData)[slotOff])
      let dstS = cast[ptr UncheckedArray[cfloat]](
        addr cast[ptr UncheckedArray[cfloat]](
          if deferPingPong: (if parity != 0'i32: stateData else: snapOut) else: stateData)[slotOff])
      let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
      let rep = cast[ptr UncheckedArray[cfloat]](replayOut)
      let q = cast[ptr UncheckedArray[cfloat]](qData)
      let k = cast[ptr UncheckedArray[cfloat]](kData)
      let v = cast[ptr UncheckedArray[cfloat]](vData)
      let gate = cast[ptr UncheckedArray[cfloat]](gateData)
      let beta = cast[ptr UncheckedArray[cfloat]](betaData)
      let z = cast[ptr UncheckedArray[cfloat]](zData)
      let nw = cast[ptr UncheckedArray[cfloat]](normW)
      let o = cast[ptr UncheckedArray[cfloat]](outData)
      let qTokStride = nKHeads * 128'i32
      let vTokStride = nVHeads * 128'i32
      let replayStepStride = int64((qTokStride + vTokStride + 2'i32 * nVHeads + 3'i32) and (not 3'i32))
      let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vOff)
      let tokBase = b * verifyLen
      let repBaseSlot = int64(slot) * replaySlotElems
      let snapBaseSlot = int64(slot) * int64(snapMaxSteps) * recSlotElems

      var
        r00, r01, r02, r03, r10, r11, r12, r13: cfloat
        r20, r21, r22, r23, r30, r31, r32, r33: cfloat
        r40, r41, r42, r43, r50, r51, r52, r53: cfloat
        r60, r61, r62, r63, r70, r71, r72, r73: cfloat
      dnLoad4Nt(S, colBase + 0'i64, r00, r01, r02, r03)
      dnLoad4Nt(S, colBase + 128'i64, r10, r11, r12, r13)
      dnLoad4Nt(S, colBase + 256'i64, r20, r21, r22, r23)
      dnLoad4Nt(S, colBase + 384'i64, r30, r31, r32, r33)
      dnLoad4Nt(S, colBase + 512'i64, r40, r41, r42, r43)
      dnLoad4Nt(S, colBase + 640'i64, r50, r51, r52, r53)
      dnLoad4Nt(S, colBase + 768'i64, r60, r61, r62, r63)
      dnLoad4Nt(S, colBase + 896'i64, r70, r71, r72, r73)

      var step = 0'i32
      while step < verifyLen:
        let t = tokBase + step
        let qkBase = t * qTokStride + kh * 128'i32 + kBase
        let vBase = t * vTokStride + h * 128'i32 + vOff
        let gIdx = t * nVHeads + h
        let saveStepRep = deferPingPong and step < verifyLen - 1'i32
        let repStepBase = repBaseSlot + int64(step) * replayStepStride
        let doSnap = (snapOut != nil) and (not deferPingPong) and (step < verifyLen - 1'i32)
        let snapBase = snapBaseSlot + int64(step) * recSlotElems + colBase
        dn128F4Step(sK, sO, S, q, k, v, gate, beta, z, nw, o,
                    r00, r01, r02, r03, r10, r11, r12, r13,
                    r20, r21, r22, r23, r30, r31, r32, r33,
                    r40, r41, r42, r43, r50, r51, r52, r53,
                    r60, r61, r62, r63, r70, r71, r72, r73,
                    colBase, qkBase, vBase, gIdx, warpId, lane, vOff,
                    qScale, eps, useSigmoidFlag, storeSInline = false,
                    snap, doSnap, snapBase, outIsFp16 = fp16Out,
                    useTree4 = true, saveRep = saveStepRep, repPtr = rep,
                    repStepBase = repStepBase, repH = h, repNKHeads = nKHeads,
                    repNVHeads = nVHeads, repT = t,
                    repQTokStride = qTokStride, repVTokStride = vTokStride)
        step = step + 1'i32

      template wrFinal(a0, a1, a2, a3: cfloat, rowOff: static[int64]) =
        dnStore4Nt(dstS, colBase + rowOff, a0, a1, a2, a3)
      wrFinal(r00, r01, r02, r03, 0'i64);   wrFinal(r10, r11, r12, r13, 128'i64)
      wrFinal(r20, r21, r22, r23, 256'i64); wrFinal(r30, r31, r32, r33, 384'i64)
      wrFinal(r40, r41, r42, r43, 512'i64); wrFinal(r50, r51, r52, r53, 640'i64)
      wrFinal(r60, r61, r62, r63, 768'i64); wrFinal(r70, r71, r72, r73, 896'i64)

  defineDeltaNetGated128RegBatchedMtpKernel(deltaNetGated128RegBatchedMtpKernel, false)
  defineDeltaNetGated128RegBatchedMtpKernel(deltaNetGated128RegBatchedMtpFp16Kernel, true)

  template defineDeltaNetGated128RegBatchedMtpLazyKernel(kName: untyped, fp16Out: static bool) =
    proc kName(
      stateData, qData, kData, vData, gateData, betaData, zData, normW, outData,
      snapOut, replayOut: ptr cfloat,
      slotArr, parityArr, pendingArr: ptr cint, recSlotElems, replaySlotElems: int64,
      nKHeads, nVHeads, verifyLen, snapMaxSteps: cint,
      qScale, eps: cfloat, useSigmoidFlag: cint
    ) {.hippoGlobal.} =
      ## Opt #124/#130: Batched MTP 16-warp float4 Gated DeltaNet + lazy replay (optional direct FP16 output).
      var sK {.hippoShared.}: array[512 * 4, cfloat]
      var sO {.hippoShared.}: array[512 * 4, cfloat]

      let h = cint(blockIdx.x)
      let b = cint(blockIdx.y)
      if h >= nVHeads:
        return
      let slot = cast[ptr UncheckedArray[cint]](slotArr)[b]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let kBase = warpId * 8'i32
      let vOff = lane * 4'i32
      let kh = h mod nKHeads

      let deferPingPong = snapOut != nil and replayOut != nil
      let parity = if deferPingPong and parityArr != nil: cast[ptr UncheckedArray[cint]](parityArr)[b] else: 0'i32
      let pending = if deferPingPong and pendingArr != nil: cast[ptr UncheckedArray[cint]](pendingArr)[b] else: 0'i32
      let slotOff = int64(slot) * recSlotElems
      let S = cast[ptr UncheckedArray[cfloat]](
        addr cast[ptr UncheckedArray[cfloat]](if parity != 0'i32: snapOut else: stateData)[slotOff])
      let dstS = cast[ptr UncheckedArray[cfloat]](
        addr cast[ptr UncheckedArray[cfloat]](
          if deferPingPong: (if parity != 0'i32: stateData else: snapOut) else: stateData)[slotOff])
      let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
      let rep = cast[ptr UncheckedArray[cfloat]](replayOut)
      let q = cast[ptr UncheckedArray[cfloat]](qData)
      let k = cast[ptr UncheckedArray[cfloat]](kData)
      let v = cast[ptr UncheckedArray[cfloat]](vData)
      let gate = cast[ptr UncheckedArray[cfloat]](gateData)
      let beta = cast[ptr UncheckedArray[cfloat]](betaData)
      let z = cast[ptr UncheckedArray[cfloat]](zData)
      let nw = cast[ptr UncheckedArray[cfloat]](normW)
      let o = cast[ptr UncheckedArray[cfloat]](outData)
      let qTokStride = nKHeads * 128'i32
      let vTokStride = nVHeads * 128'i32
      let replayStepStride = int64((qTokStride + vTokStride + 2'i32 * nVHeads + 3'i32) and (not 3'i32))
      let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vOff)
      let tokBase = b * verifyLen
      let repBaseSlot = int64(slot) * replaySlotElems

      var
        r00, r01, r02, r03, r10, r11, r12, r13: cfloat
        r20, r21, r22, r23, r30, r31, r32, r33: cfloat
        r40, r41, r42, r43, r50, r51, r52, r53: cfloat
        r60, r61, r62, r63, r70, r71, r72, r73: cfloat
      dnLoad4Nt(S, colBase + 0'i64, r00, r01, r02, r03)
      dnLoad4Nt(S, colBase + 128'i64, r10, r11, r12, r13)
      dnLoad4Nt(S, colBase + 256'i64, r20, r21, r22, r23)
      dnLoad4Nt(S, colBase + 384'i64, r30, r31, r32, r33)
      dnLoad4Nt(S, colBase + 512'i64, r40, r41, r42, r43)
      dnLoad4Nt(S, colBase + 640'i64, r50, r51, r52, r53)
      dnLoad4Nt(S, colBase + 768'i64, r60, r61, r62, r63)
      dnLoad4Nt(S, colBase + 896'i64, r70, r71, r72, r73)

      if pending > 0'i32:
        var ps = 0'i32
        while ps < pending:
          let sBase = repBaseSlot + int64(ps) * replayStepStride
          let kIdx = sBase + int64(kh * 128'i32 + kBase)
          var rk0, rk1, rk2, rk3: cfloat
          dnLoad4(rep, kIdx + 4'i64, rk0, rk1, rk2, rk3)
          var kv0 = hippoFmaf(r40, rk0, hippoFmaf(r50, rk1, hippoFmaf(r60, rk2, r70 * rk3)))
          var kv1 = hippoFmaf(r41, rk0, hippoFmaf(r51, rk1, hippoFmaf(r61, rk2, r71 * rk3)))
          var kv2 = hippoFmaf(r42, rk0, hippoFmaf(r52, rk1, hippoFmaf(r62, rk2, r72 * rk3)))
          var kv3 = hippoFmaf(r43, rk0, hippoFmaf(r53, rk1, hippoFmaf(r63, rk2, r73 * rk3)))
          dnLoad4(rep, kIdx, rk0, rk1, rk2, rk3)
          kv0 = hippoFmaf(r00, rk0, hippoFmaf(r10, rk1, hippoFmaf(r20, rk2, hippoFmaf(r30, rk3, kv0))))
          kv1 = hippoFmaf(r01, rk0, hippoFmaf(r11, rk1, hippoFmaf(r21, rk2, hippoFmaf(r31, rk3, kv1))))
          kv2 = hippoFmaf(r02, rk0, hippoFmaf(r12, rk1, hippoFmaf(r22, rk2, hippoFmaf(r32, rk3, kv2))))
          kv3 = hippoFmaf(r03, rk0, hippoFmaf(r13, rk1, hippoFmaf(r23, rk2, hippoFmaf(r33, rk3, kv3))))
          let wSlotP4 = int(warpId * 32'i32 + lane) * 4
          dnLdsStore4(sK, wSlotP4, kv0, kv1, kv2, kv3)
          hippoSyncthreads()
          let decayP = hippoExpf(rep[sBase + int64(qTokStride + vTokStride + h)])
          let betaP = rep[sBase + int64(qTokStride + vTokStride + nVHeads + h)]
          var rv0, rv1, rv2, rv3: cfloat
          dnLoad4(rep, sBase + int64(qTokStride + h * 128'i32 + vOff), rv0, rv1, rv2, rv3)
          var sk0P, sk1P, sk2P, sk3P: cfloat
          dnTree4SumF4(sK, warpId, lane, sk0P, sk1P, sk2P, sk3P)
          let d0P = betaP * (rv0 - sk0P * decayP)
          let d1P = betaP * (rv1 - sk1P * decayP)
          let d2P = betaP * (rv2 - sk2P * decayP)
          let d3P = betaP * (rv3 - sk3P * decayP)
          template updRP(a0, a1, a2, a3: var cfloat, kv: cfloat) =
            a0 = hippoFmaf(kv, d0P, decayP * a0)
            a1 = hippoFmaf(kv, d1P, decayP * a1)
            a2 = hippoFmaf(kv, d2P, decayP * a2)
            a3 = hippoFmaf(kv, d3P, decayP * a3)
          updRP(r00, r01, r02, r03, rk0); updRP(r10, r11, r12, r13, rk1)
          updRP(r20, r21, r22, r23, rk2); updRP(r30, r31, r32, r33, rk3)
          dnLoad4(rep, kIdx + 4'i64, rk0, rk1, rk2, rk3)
          updRP(r40, r41, r42, r43, rk0); updRP(r50, r51, r52, r53, rk1)
          updRP(r60, r61, r62, r63, rk2); updRP(r70, r71, r72, r73, rk3)
          hippoSyncthreads()
          ps = ps + 1'i32

      var step = 0'i32
      while step < verifyLen:
        let t = tokBase + step
        let qkBase = t * qTokStride + kh * 128'i32 + kBase
        let vBase = t * vTokStride + h * 128'i32 + vOff
        let gIdx = t * nVHeads + h
        let saveStepRep = deferPingPong and step < verifyLen - 1'i32
        let repStepBase = repBaseSlot + int64(pending + step) * replayStepStride
        let doSnap = (snapOut != nil) and (not deferPingPong) and (step < verifyLen - 1'i32)
        let snapBase = if doSnap:
          int64(slot) * int64(snapMaxSteps) * recSlotElems + int64(step) * recSlotElems + colBase
        else:
          0'i64
        dn128F4Step(sK, sO, S, q, k, v, gate, beta, z, nw, o,
                    r00, r01, r02, r03, r10, r11, r12, r13,
                    r20, r21, r22, r23, r30, r31, r32, r33,
                    r40, r41, r42, r43, r50, r51, r52, r53,
                    r60, r61, r62, r63, r70, r71, r72, r73,
                    colBase, qkBase, vBase, gIdx, warpId, lane, vOff,
                    qScale, eps, useSigmoidFlag, storeSInline = false,
                    snap, doSnap, snapBase, outIsFp16 = fp16Out,
                    useTree4 = true, saveRep = saveStepRep, repPtr = rep,
                    repStepBase = repStepBase, repH = h, repNKHeads = nKHeads,
                    repNVHeads = nVHeads, repT = t,
                    repQTokStride = qTokStride, repVTokStride = vTokStride)
        step = step + 1'i32

      template wrFinal(a0, a1, a2, a3: cfloat, rowOff: static[int64]) =
        dnStore4Nt(dstS, colBase + rowOff, a0, a1, a2, a3)
      wrFinal(r00, r01, r02, r03, 0'i64);   wrFinal(r10, r11, r12, r13, 128'i64)
      wrFinal(r20, r21, r22, r23, 256'i64); wrFinal(r30, r31, r32, r33, 384'i64)
      wrFinal(r40, r41, r42, r43, 512'i64); wrFinal(r50, r51, r52, r53, 640'i64)
      wrFinal(r60, r61, r62, r63, 768'i64); wrFinal(r70, r71, r72, r73, 896'i64)

  defineDeltaNetGated128RegBatchedMtpLazyKernel(deltaNetGated128RegBatchedMtpLazyKernel, false)
  defineDeltaNetGated128RegBatchedMtpLazyKernel(deltaNetGated128RegBatchedMtpLazyFp16Kernel, true)

  proc deltaNet128V4BatchedMtpLazyKernel(
    stateData, qData, kData, vData, gateData, betaData, outData,
    snapOut, replayOut: ptr cfloat,
    slotArr, parityArr, pendingArr: ptr cint, recSlotElems, replaySlotElems: int64,
    nKHeads, nVHeads, verifyLen, snapMaxSteps: cint,
    qScale: cfloat
  ) {.hippoGlobal.} =
    ## Opt #160A: V-split 4-warp (128 blocks x 128T) float4 DeltaNet + lazy replay + 1 KB LDS + 2 barriers/tok.
    var sK {.hippoShared.}: array[4 * 8 * 4, cfloat]
    var sO {.hippoShared.}: array[4 * 8 * 4, cfloat]

    let bx = cint(blockIdx.x)
    let h = bx shr 2'i32
    let vt = bx and 3'i32
    let b = cint(blockIdx.y)
    if h >= nVHeads:
      return
    let slot = cast[ptr UncheckedArray[cint]](slotArr)[b]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let kSub = lane shr 3'i32
    let vLane = lane and 7'i32
    let kBase = (warpId * 4'i32 + kSub) * 8'i32
    let vOff = vt * 32'i32 + vLane * 4'i32
    let kh = h mod nKHeads

    let deferPingPong = snapOut != nil and replayOut != nil
    let parity = if deferPingPong and parityArr != nil: cast[ptr UncheckedArray[cint]](parityArr)[b] else: 0'i32
    let pending = if deferPingPong and pendingArr != nil: cast[ptr UncheckedArray[cint]](pendingArr)[b] else: 0'i32
    let slotOff = int64(slot) * recSlotElems
    let S = cast[ptr UncheckedArray[cfloat]](
      addr cast[ptr UncheckedArray[cfloat]](if parity != 0'i32: snapOut else: stateData)[slotOff])
    let dstS = cast[ptr UncheckedArray[cfloat]](
      addr cast[ptr UncheckedArray[cfloat]](
        if deferPingPong: (if parity != 0'i32: stateData else: snapOut) else: stateData)[slotOff])
    let snap = cast[ptr UncheckedArray[cfloat]](snapOut)
    let rep = cast[ptr UncheckedArray[cfloat]](replayOut)
    let q = cast[ptr UncheckedArray[cfloat]](qData)
    let k = cast[ptr UncheckedArray[cfloat]](kData)
    let v = cast[ptr UncheckedArray[cfloat]](vData)
    let gate = cast[ptr UncheckedArray[cfloat]](gateData)
    let beta = cast[ptr UncheckedArray[cfloat]](betaData)
    let o = cast[ptr UncheckedArray[cfloat]](outData)
    let qTokStride = nKHeads * 128'i32
    let vTokStride = nVHeads * 128'i32
    let replayStepStride = int64((qTokStride + vTokStride + 2'i32 * nVHeads + 3'i32) and (not 3'i32))
    let colBase = int64(h) * 16384'i64 + int64(kBase) * 128'i64 + int64(vOff)
    let tokBase = b * verifyLen
    let repBaseSlot = int64(slot) * replaySlotElems

    var
      r00, r01, r02, r03, r10, r11, r12, r13: cfloat
      r20, r21, r22, r23, r30, r31, r32, r33: cfloat
      r40, r41, r42, r43, r50, r51, r52, r53: cfloat
      r60, r61, r62, r63, r70, r71, r72, r73: cfloat
    dnLoad4Nt(S, colBase + 0'i64, r00, r01, r02, r03)
    dnLoad4Nt(S, colBase + 128'i64, r10, r11, r12, r13)
    dnLoad4Nt(S, colBase + 256'i64, r20, r21, r22, r23)
    dnLoad4Nt(S, colBase + 384'i64, r30, r31, r32, r33)
    dnLoad4Nt(S, colBase + 512'i64, r40, r41, r42, r43)
    dnLoad4Nt(S, colBase + 640'i64, r50, r51, r52, r53)
    dnLoad4Nt(S, colBase + 768'i64, r60, r61, r62, r63)
    dnLoad4Nt(S, colBase + 896'i64, r70, r71, r72, r73)

    if pending > 0'i32:
      var ps = 0'i32
      while ps < pending:
        let sBase = repBaseSlot + int64(ps) * replayStepStride
        let kIdx = sBase + int64(kh * 128'i32 + kBase)
        var rk0, rk1, rk2, rk3, rk4, rk5, rk6, rk7: cfloat
        dnLoad4(rep, kIdx, rk0, rk1, rk2, rk3)
        dnLoad4(rep, kIdx + 4'i64, rk4, rk5, rk6, rk7)
        var kv0 = hippoFmaf(r00, rk0, hippoFmaf(r10, rk1, hippoFmaf(r20, rk2, hippoFmaf(r30, rk3,
                  hippoFmaf(r40, rk4, hippoFmaf(r50, rk5, hippoFmaf(r60, rk6, r70 * rk7)))))))
        var kv1 = hippoFmaf(r01, rk0, hippoFmaf(r11, rk1, hippoFmaf(r21, rk2, hippoFmaf(r31, rk3,
                  hippoFmaf(r41, rk4, hippoFmaf(r51, rk5, hippoFmaf(r61, rk6, r71 * rk7)))))))
        var kv2 = hippoFmaf(r02, rk0, hippoFmaf(r12, rk1, hippoFmaf(r22, rk2, hippoFmaf(r32, rk3,
                  hippoFmaf(r42, rk4, hippoFmaf(r52, rk5, hippoFmaf(r62, rk6, r72 * rk7)))))))
        var kv3 = hippoFmaf(r03, rk0, hippoFmaf(r13, rk1, hippoFmaf(r23, rk2, hippoFmaf(r33, rk3,
                  hippoFmaf(r43, rk4, hippoFmaf(r53, rk5, hippoFmaf(r63, rk6, r73 * rk7)))))))
        kv0 = kv0 + shflXor(kv0, 8'i32); kv0 = kv0 + shflXor(kv0, 16'i32)
        kv1 = kv1 + shflXor(kv1, 8'i32); kv1 = kv1 + shflXor(kv1, 16'i32)
        kv2 = kv2 + shflXor(kv2, 8'i32); kv2 = kv2 + shflXor(kv2, 16'i32)
        kv3 = kv3 + shflXor(kv3, 8'i32); kv3 = kv3 + shflXor(kv3, 16'i32)
        if kSub == 0'i32:
          dnLdsStore4(sK, int((warpId * 8'i32 + vLane) * 4'i32), kv0, kv1, kv2, kv3)
        hippoSyncthreads()
        let decayP = hippoExpf(rep[sBase + int64(qTokStride + vTokStride + h)])
        let betaP = rep[sBase + int64(qTokStride + vTokStride + nVHeads + h)]
        var rv0, rv1, rv2, rv3: cfloat
        dnLoad4(rep, sBase + int64(qTokStride + h * 128'i32 + vOff), rv0, rv1, rv2, rv3)
        var a0, a1, a2, a3, b0, b1, b2, b3: cfloat
        dnLdsLoad4(sK, int((0'i32 * 8'i32 + vLane) * 4'i32), a0, a1, a2, a3)
        dnLdsLoad4(sK, int((1'i32 * 8'i32 + vLane) * 4'i32), b0, b1, b2, b3)
        let p01_0 = a0 + b0; let p01_1 = a1 + b1; let p01_2 = a2 + b2; let p01_3 = a3 + b3
        dnLdsLoad4(sK, int((2'i32 * 8'i32 + vLane) * 4'i32), a0, a1, a2, a3)
        dnLdsLoad4(sK, int((3'i32 * 8'i32 + vLane) * 4'i32), b0, b1, b2, b3)
        let sk0P = p01_0 + (a0 + b0); let sk1P = p01_1 + (a1 + b1)
        let sk2P = p01_2 + (a2 + b2); let sk3P = p01_3 + (a3 + b3)
        let d0P = betaP * (rv0 - sk0P * decayP)
        let d1P = betaP * (rv1 - sk1P * decayP)
        let d2P = betaP * (rv2 - sk2P * decayP)
        let d3P = betaP * (rv3 - sk3P * decayP)
        template updRP(a0, a1, a2, a3: var cfloat, kv: cfloat) =
          a0 = hippoFmaf(kv, d0P, decayP * a0)
          a1 = hippoFmaf(kv, d1P, decayP * a1)
          a2 = hippoFmaf(kv, d2P, decayP * a2)
          a3 = hippoFmaf(kv, d3P, decayP * a3)
        updRP(r00, r01, r02, r03, rk0); updRP(r10, r11, r12, r13, rk1)
        updRP(r20, r21, r22, r23, rk2); updRP(r30, r31, r32, r33, rk3)
        updRP(r40, r41, r42, r43, rk4); updRP(r50, r51, r52, r53, rk5)
        updRP(r60, r61, r62, r63, rk6); updRP(r70, r71, r72, r73, rk7)
        hippoSyncthreads()
        ps = ps + 1'i32

    var step = 0'i32
    while step < verifyLen:
      let t = tokBase + step
      let qkBase = t * qTokStride + kh * 128'i32 + kBase
      let vBase = t * vTokStride + h * 128'i32 + vOff
      let gIdx = t * nVHeads + h
      let saveStepRep = deferPingPong and step < verifyLen - 1'i32
      let repStepBase = repBaseSlot + int64(pending + step) * replayStepStride
      let doSnap = (snapOut != nil) and (not deferPingPong) and (step < verifyLen - 1'i32)

      var k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3: cfloat
      dnLoad4i(k, qkBase, k0, k1, k2, k3)
      dnLoad4i(k, qkBase + 4'i32, k4, k5, k6, k7)
      dnLoad4i(v, vBase, v0, v1, v2, v3)
      var kv0 = hippoFmaf(r00, k0, hippoFmaf(r10, k1, hippoFmaf(r20, k2, hippoFmaf(r30, k3,
                hippoFmaf(r40, k4, hippoFmaf(r50, k5, hippoFmaf(r60, k6, r70 * k7)))))))
      var kv1 = hippoFmaf(r01, k0, hippoFmaf(r11, k1, hippoFmaf(r21, k2, hippoFmaf(r31, k3,
                hippoFmaf(r41, k4, hippoFmaf(r51, k5, hippoFmaf(r61, k6, r71 * k7)))))))
      var kv2 = hippoFmaf(r02, k0, hippoFmaf(r12, k1, hippoFmaf(r22, k2, hippoFmaf(r32, k3,
                hippoFmaf(r42, k4, hippoFmaf(r52, k5, hippoFmaf(r62, k6, r72 * k7)))))))
      var kv3 = hippoFmaf(r03, k0, hippoFmaf(r13, k1, hippoFmaf(r23, k2, hippoFmaf(r33, k3,
                hippoFmaf(r43, k4, hippoFmaf(r53, k5, hippoFmaf(r63, k6, r73 * k7)))))))
      kv0 = kv0 + shflXor(kv0, 8'i32); kv0 = kv0 + shflXor(kv0, 16'i32)
      kv1 = kv1 + shflXor(kv1, 8'i32); kv1 = kv1 + shflXor(kv1, 16'i32)
      kv2 = kv2 + shflXor(kv2, 8'i32); kv2 = kv2 + shflXor(kv2, 16'i32)
      kv3 = kv3 + shflXor(kv3, 8'i32); kv3 = kv3 + shflXor(kv3, 16'i32)
      if kSub == 0'i32:
        dnLdsStore4(sK, int((warpId * 8'i32 + vLane) * 4'i32), kv0, kv1, kv2, kv3)
      hippoSyncthreads()

      let gRaw = gate[gIdx]
      let decay = hippoExpf(gRaw)
      let bv = beta[gIdx]
      var a0, a1, a2, a3, b0, b1, b2, b3: cfloat
      dnLdsLoad4(sK, int((0'i32 * 8'i32 + vLane) * 4'i32), a0, a1, a2, a3)
      dnLdsLoad4(sK, int((1'i32 * 8'i32 + vLane) * 4'i32), b0, b1, b2, b3)
      let k01_0 = a0 + b0; let k01_1 = a1 + b1; let k01_2 = a2 + b2; let k01_3 = a3 + b3
      dnLdsLoad4(sK, int((2'i32 * 8'i32 + vLane) * 4'i32), a0, a1, a2, a3)
      dnLdsLoad4(sK, int((3'i32 * 8'i32 + vLane) * 4'i32), b0, b1, b2, b3)
      let sk0 = k01_0 + (a0 + b0); let sk1 = k01_1 + (a1 + b1)
      let sk2 = k01_2 + (a2 + b2); let sk3 = k01_3 + (a3 + b3)
      let d0 = bv * (v0 - sk0 * decay)
      let d1 = bv * (v1 - sk1 * decay)
      let d2 = bv * (v2 - sk2 * decay)
      let d3 = bv * (v3 - sk3 * decay)

      var q0, q1, q2, q3, q4, q5, q6, q7: cfloat
      dnLoad4i(q, qkBase, q0, q1, q2, q3)
      dnLoad4i(q, qkBase + 4'i32, q4, q5, q6, q7)
      var o0 = 0.0'f32; var o1 = 0.0'f32; var o2 = 0.0'f32; var o3 = 0.0'f32
      template updR(a0, a1, a2, a3: var cfloat, kv, qv: cfloat) =
        a0 = hippoFmaf(kv, d0, decay * a0); o0 = hippoFmaf(qv, a0, o0)
        a1 = hippoFmaf(kv, d1, decay * a1); o1 = hippoFmaf(qv, a1, o1)
        a2 = hippoFmaf(kv, d2, decay * a2); o2 = hippoFmaf(qv, a2, o2)
        a3 = hippoFmaf(kv, d3, decay * a3); o3 = hippoFmaf(qv, a3, o3)
      updR(r00, r01, r02, r03, k0, q0); updR(r10, r11, r12, r13, k1, q1)
      updR(r20, r21, r22, r23, k2, q2); updR(r30, r31, r32, r33, k3, q3)
      updR(r40, r41, r42, r43, k4, q4); updR(r50, r51, r52, r53, k5, q5)
      updR(r60, r61, r62, r63, k6, q6); updR(r70, r71, r72, r73, k7, q7)

      if doSnap:
        let snapBase = int64(slot) * int64(snapMaxSteps) * recSlotElems + int64(step) * recSlotElems + colBase
        template wrSnap(a0, a1, a2, a3: cfloat, rowOff: static[int64]) =
          dnStore4Nt(snap, snapBase + rowOff, a0, a1, a2, a3)
        wrSnap(r00, r01, r02, r03, 0'i64);   wrSnap(r10, r11, r12, r13, 128'i64)
        wrSnap(r20, r21, r22, r23, 256'i64); wrSnap(r30, r31, r32, r33, 384'i64)
        wrSnap(r40, r41, r42, r43, 512'i64); wrSnap(r50, r51, r52, r53, 640'i64)
        wrSnap(r60, r61, r62, r63, 768'i64); wrSnap(r70, r71, r72, r73, 896'i64)

      o0 = o0 + shflXor(o0, 8'i32); o0 = o0 + shflXor(o0, 16'i32)
      o1 = o1 + shflXor(o1, 8'i32); o1 = o1 + shflXor(o1, 16'i32)
      o2 = o2 + shflXor(o2, 8'i32); o2 = o2 + shflXor(o2, 16'i32)
      o3 = o3 + shflXor(o3, 8'i32); o3 = o3 + shflXor(o3, 16'i32)
      if kSub == 0'i32:
        dnLdsStore4(sO, int((warpId * 8'i32 + vLane) * 4'i32), o0, o1, o2, o3)
      hippoSyncthreads()

      if warpId == 0'i32 and kSub == 0'i32:
        var c0, c1, c2, c3, e0, e1, e2, e3: cfloat
        dnLdsLoad4(sO, int((0'i32 * 8'i32 + vLane) * 4'i32), c0, c1, c2, c3)
        dnLdsLoad4(sO, int((1'i32 * 8'i32 + vLane) * 4'i32), e0, e1, e2, e3)
        let o01_0 = c0 + e0; let o01_1 = c1 + e1; let o01_2 = c2 + e2; let o01_3 = c3 + e3
        dnLdsLoad4(sO, int((2'i32 * 8'i32 + vLane) * 4'i32), c0, c1, c2, c3)
        dnLdsLoad4(sO, int((3'i32 * 8'i32 + vLane) * 4'i32), e0, e1, e2, e3)
        let so0 = o01_0 + (c0 + e0); let so1 = o01_1 + (c1 + e1)
        let so2 = o01_2 + (c2 + e2); let so3 = o01_3 + (c3 + e3)
        dnStore4i(o, vBase, qScale * so0, qScale * so1, qScale * so2, qScale * so3)
      elif saveStepRep:
        if warpId == 1'i32 and kSub == 0'i32:
          dnStore4Nt(rep, repStepBase + int64(qTokStride + h * 128'i32 + vOff), v0, v1, v2, v3)
          if vt == 0'i32 and vLane == 0'i32:
            dnStoreNtF32(rep, repStepBase + int64(qTokStride + vTokStride + h), gRaw)
            dnStoreNtF32(rep, repStepBase + int64(qTokStride + vTokStride + nVHeads + h), bv)
        elif warpId == 2'i32 and kSub == 0'i32 and h < nKHeads:
          var rk0, rk1, rk2, rk3: cfloat
          dnLoad4i(k, t * qTokStride + h * 128'i32 + vOff, rk0, rk1, rk2, rk3)
          dnStore4Nt(rep, repStepBase + int64(h * 128'i32 + vOff), rk0, rk1, rk2, rk3)
      step = step + 1'i32

    template wrFinal(a0, a1, a2, a3: cfloat, rowOff: static[int64]) =
      dnStore4Nt(dstS, colBase + rowOff, a0, a1, a2, a3)
    wrFinal(r00, r01, r02, r03, 0'i64);   wrFinal(r10, r11, r12, r13, 128'i64)
    wrFinal(r20, r21, r22, r23, 256'i64); wrFinal(r30, r31, r32, r33, 384'i64)
    wrFinal(r40, r41, r42, r43, 512'i64); wrFinal(r50, r51, r52, r53, 640'i64)
    wrFinal(r60, r61, r62, r63, 768'i64); wrFinal(r70, r71, r72, r73, 896'i64)

proc restoreSlotSnapsBatchedKernel(
  dstPtrs, srcPtrs: ptr uint64,
  slotIds, snapIdxs: ptr cint,
  slotElemsF4, maxSnapSteps: cint
) {.hippoGlobal.} =
  ## Opt #124: Restore float4-aligned per-slot conv/PLE snapshots across all layers and rejected slots in one launch.
  let vecIdx = cint(blockIdx.x) * GpuBlockSize.cint + cint(threadIdx.x)
  if vecIdx >= slotElemsF4:
    return
  let j = cint(blockIdx.y)
  let layer = cint(blockIdx.z)
  let slot = cast[ptr UncheckedArray[cint]](slotIds)[j]
  let snapIdx = cast[ptr UncheckedArray[cint]](snapIdxs)[j]
  let dstBase = cast[ptr UncheckedArray[cfloat]](cast[ptr UncheckedArray[uint64]](dstPtrs)[layer])
  let srcBase = cast[ptr UncheckedArray[cfloat]](cast[ptr UncheckedArray[uint64]](srcPtrs)[layer])
  let dOff = int64(slot) * int64(slotElemsF4) * 4'i64 + int64(vecIdx) * 4'i64
  let sOff = (int64(slot) * int64(maxSnapSteps) + int64(snapIdx)) * int64(slotElemsF4) * 4'i64 + int64(vecIdx) * 4'i64
  when HippoWarpSize >= 32:
    var v0, v1, v2, v3: cfloat
    dnLoad4(srcBase, sOff, v0, v1, v2, v3)
    dnStore4(dstBase, dOff, v0, v1, v2, v3)
  else:
    dstBase[dOff] = srcBase[sOff]
    dstBase[dOff + 1'i64] = srcBase[sOff + 1'i64]
    dstBase[dOff + 2'i64] = srcBase[sOff + 2'i64]
    dstBase[dOff + 3'i64] = srcBase[sOff + 3'i64]

proc gpuRestoreSlotSnapsBatched*(dstPtrTable, srcPtrTable, slotIdsBuf, snapIdxsBuf: pointer,
                                 nLayers, nRej, slotBytes, maxSnapSteps: int,
                                 stream: HippoStream) =
  ## Launch one coalesced float4 kernel to restore snapshots for all layers and rejected slots.
  if nLayers <= 0 or nRej <= 0 or slotBytes <= 0 or (slotBytes and 15) != 0:
    return
  let slotElemsF4 = slotBytes div 16
  let grid = newDim3(((slotElemsF4 + GpuBlockSize - 1) div GpuBlockSize).uint32,
                     nRej.uint32, nLayers.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dstPtrTable; var sp = srcPtrTable
  var slp = slotIdsBuf; var snp = snapIdxsBuf
  var se = slotElemsF4.cint; var ms = maxSnapSteps.cint
  hippoLaunchKernel(restoreSlotSnapsBatchedKernel, gridDim = grid, blockDim = blk, stream = stream,
                    args = hippoArgs(dp, sp, slp, snp, se, ms))

proc restoreConv4WindowBatchedKernel(
  dstPtrs, srcPtrs: ptr uint64,
  slotIds, snapIdxs: ptr cint,
  convDimF4, maxSnapSteps, verifyLen: cint
) {.hippoGlobal.} =
  ## Opt #134: Reconstruct convK=4 history [sn, sn+1, sn+2] from compact snap[0] and current convState in 1 launch.
  let vecIdx = cint(blockIdx.x) * GpuBlockSize.cint + cint(threadIdx.x)
  if vecIdx >= convDimF4:
    return
  let j = cint(blockIdx.y)
  let layer = cint(blockIdx.z)
  let slot = cast[ptr UncheckedArray[cint]](slotIds)[j]
  let sn = cast[ptr UncheckedArray[cint]](snapIdxs)[j]
  let dstBase = cast[ptr UncheckedArray[cfloat]](cast[ptr UncheckedArray[uint64]](dstPtrs)[layer])
  let srcBase = cast[ptr UncheckedArray[cfloat]](cast[ptr UncheckedArray[uint64]](srcPtrs)[layer])
  let rowElems = int64(convDimF4) * 4'i64
  let slotElems = 3'i64 * rowElems
  let stBase = int64(slot) * slotElems + int64(vecIdx) * 4'i64
  let sn0Base = int64(slot) * int64(maxSnapSteps) * slotElems + int64(vecIdx) * 4'i64
  let shift = verifyLen - 1'i32

  template ldRow(idx: cint, a0, a1, a2, a3: var cfloat) =
    if idx < 3'i32:
      let off = sn0Base + int64(idx) * rowElems
      when HippoWarpSize >= 32:
        dnLoad4(srcBase, off, a0, a1, a2, a3)
      else:
        a0 = srcBase[off]; a1 = srcBase[off + 1'i64]; a2 = srcBase[off + 2'i64]; a3 = srcBase[off + 3'i64]
    else:
      let off = stBase + int64(idx - shift) * rowElems
      when HippoWarpSize >= 32:
        dnLoad4(dstBase, off, a0, a1, a2, a3)
      else:
        a0 = dstBase[off]; a1 = dstBase[off + 1'i64]; a2 = dstBase[off + 2'i64]; a3 = dstBase[off + 3'i64]

  template stRow(r: static[int64], a0, a1, a2, a3: cfloat) =
    let off = stBase + r * rowElems
    when HippoWarpSize >= 32:
      dnStore4(dstBase, off, a0, a1, a2, a3)
    else:
      dstBase[off] = a0; dstBase[off + 1'i64] = a1; dstBase[off + 2'i64] = a2; dstBase[off + 3'i64] = a3

  var r00, r01, r02, r03: cfloat
  var r10, r11, r12, r13: cfloat
  var r20, r21, r22, r23: cfloat
  ldRow(sn, r00, r01, r02, r03)
  ldRow(sn + 1'i32, r10, r11, r12, r13)
  ldRow(sn + 2'i32, r20, r21, r22, r23)
  stRow(0'i64, r00, r01, r02, r03)
  stRow(1'i64, r10, r11, r12, r13)
  stRow(2'i64, r20, r21, r22, r23)

proc gpuRestoreConv4WindowBatched*(dstPtrTable, srcPtrTable, slotIdsBuf, snapIdxsBuf: pointer,
                                   nLayers, nRej, rowBytes, maxSnapSteps, verifyLen: int,
                                   stream: HippoStream) =
  ## Reconstruct convK=4 history across all layers and rejected slots from compact snap[0] and convState.
  if nLayers <= 0 or nRej <= 0 or rowBytes <= 0 or (rowBytes and 15) != 0:
    return
  let convDimF4 = rowBytes div 16
  let grid = newDim3(((convDimF4 + GpuBlockSize - 1) div GpuBlockSize).uint32,
                     nRej.uint32, nLayers.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dstPtrTable; var sp = srcPtrTable
  var slp = slotIdsBuf; var snp = snapIdxsBuf
  var cdf = convDimF4.cint; var ms = maxSnapSteps.cint; var vl = verifyLen.cint
  hippoLaunchKernel(restoreConv4WindowBatchedKernel, gridDim = grid, blockDim = blk, stream = stream,
                    args = hippoArgs(dp, sp, slp, snp, cdf, ms, vl))

proc gpuDeltaNetStepGatedBatchedMtp*(state, q, k, v, gate, beta, z, normW, output,
                                     slotIdBuf: pointer,
                                     recSlotElems, replaySlotElems: int64,
                                     nKHeads, nVHeads, headKDim, headVDim,
                                     batchSlots, verifyLen, snapMaxSteps: int,
                                     eps: float32, useSigmoid: bool, stream: HippoStream,
                                     snapOut: pointer = nil, replayBuf: pointer = nil,
                                     parityBuf: pointer = nil,
                                     pendingReplayBuf: pointer = nil,
                                     outIsFp16 = false,
                                     outFp16Buf: pointer = nil): bool {.discardable.} =
  ## Run batched MTP fused DeltaNet recurrence + gated RMSNorm with deferred-commit ping-pong and lazy in-register replay.
  ## Returns true when output was written directly in FP16 format (into outFp16Buf when non-nil, else output).
  result = false
  let qScale = cfloat(1.0 / math.sqrt(float(headKDim)))
  let grid = newDim3(nVHeads.uint32, batchSlots.uint32)
  var sPtr = state; var qPtr = q; var kPtr = k; var vPtr = v
  var gPtr = gate; var bPtr = beta; var zPtr = z; var nwPtr = normW; var oPtr = output
  var snPtr = snapOut; var repPtr = replayBuf; var slPtr = slotIdBuf
  var parPtr = parityBuf; var pendPtr = pendingReplayBuf
  var rse = recSlotElems; var repse = replaySlotElems
  var nkh = nKHeads.cint; var nvh = nVHeads.cint
  var vl = verifyLen.cint; var sms = snapMaxSteps.cint
  var qs = qScale; var e = eps.cfloat
  var sf = if useSigmoid: 1'i32 else: 0'i32
  when HippoWarpSize >= 32:
    if headKDim == 128 and headVDim == 128:
      if (not outIsFp16) or outFp16Buf != nil:
        let gridV4 = newDim3((nVHeads * 4).uint32, batchSlots.uint32)
        hippoLaunchKernel(deltaNet128V4BatchedMtpLazyKernel, gridDim = gridV4,
                          blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, oPtr,
                                           snPtr, repPtr, slPtr, parPtr, pendPtr, rse, repse,
                                           nkh, nvh, vl, sms, qs))
        let totalToks = batchSlots * verifyLen
        let normGrid = newDim3(((nVHeads * totalToks + 3) div 4).uint32)
        var out16Ptr: pointer = if outIsFp16: outFp16Buf else: nil
        var slTot = totalToks.cint
        var in16Flag = 0'i32
        var z16Flag = 0'i32
        hippoLaunchKernel(deltaNetGatedRmsNorm128Kernel, gridDim = normGrid,
                          blockDim = newDim3(128'u32), stream = stream,
                          args = hippoArgs(oPtr, zPtr, nwPtr, out16Ptr, nvh, slTot, e, sf, in16Flag, z16Flag))
        return outIsFp16
      if pendingReplayBuf != nil:
        if outIsFp16:
          hippoLaunchKernel(deltaNetGated128RegBatchedMtpLazyFp16Kernel, gridDim = grid,
                            blockDim = newDim3(512'u32), stream = stream,
                            args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                             snPtr, repPtr, slPtr, parPtr, pendPtr, rse, repse, nkh, nvh, vl, sms,
                                             qs, e, sf))
          return true
        hippoLaunchKernel(deltaNetGated128RegBatchedMtpLazyKernel, gridDim = grid,
                          blockDim = newDim3(512'u32), stream = stream,
                          args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                           snPtr, repPtr, slPtr, parPtr, pendPtr, rse, repse, nkh, nvh, vl, sms,
                                           qs, e, sf))
        return false
      else:
        if outIsFp16:
          hippoLaunchKernel(deltaNetGated128RegBatchedMtpFp16Kernel, gridDim = grid,
                            blockDim = newDim3(512'u32), stream = stream,
                            args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                             snPtr, repPtr, slPtr, parPtr, rse, repse, nkh, nvh, vl, sms,
                                             qs, e, sf))
          return true
        hippoLaunchKernel(deltaNetGated128RegBatchedMtpKernel, gridDim = grid,
                          blockDim = newDim3(512'u32), stream = stream,
                          args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                           snPtr, repPtr, slPtr, parPtr, rse, repse, nkh, nvh, vl, sms,
                                           qs, e, sf))
        return false
  else:
    discard parPtr; discard pendPtr; discard outIsFp16; discard outFp16Buf
  var bSize = 32
  while bSize < headVDim and bSize < GpuBlockSize:
    bSize = bSize shl 1
  let blk = newDim3(bSize.uint32)
  var hkd = headKDim.cint; var hvd = headVDim.cint
  hippoLaunchKernel(deltaNetRecurrentGatedBatchedMtpKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(sPtr, qPtr, kPtr, vPtr, gPtr, bPtr, zPtr, nwPtr, oPtr,
                                     snPtr, slPtr, rse, nkh, nvh, hkd, hvd, vl, sms, qs, e, sf))
