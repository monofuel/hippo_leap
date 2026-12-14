## Pure-Hippo Vision Transformer (Qwen3-VL / Qwen4 ViT) and Qwen4 Interleaved M-RoPE kernels.
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_vision requires Nim's C++ backend. Build with `nim cpp`.".}

import
  std/math,
  hippo,
  ./[types, kernels_norm]

const
  GeluSqrt2OverPi = 0.7978845608'f32
  GeluCubicCoeff = 0.044715'f32
  VisionAttnWarps = 4
  VisionAttnBlock = 128

# ---------------------------------------------------------------------------
# Standard LayerNorm: y = (x - mean) / sqrt(var + eps) * weight + bias
# Grid: (nTokens), Block: GpuBlockSize (256)
# ---------------------------------------------------------------------------

proc layerNormKernel(dst, x, weight, bias: ptr cfloat,
                     dim: cint, eps: cfloat) {.hippoGlobal.} =
  ## Compute two-pass LayerNorm over one token row of width dim.
  var sRed {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let xArr = cast[ptr UncheckedArray[cfloat]](x)
  let wArr = cast[ptr UncheckedArray[cfloat]](weight)
  let bArr = cast[ptr UncheckedArray[cfloat]](bias)
  let dArr = cast[ptr UncheckedArray[cfloat]](dst)
  let rowOff = int64(tok) * int64(dim)

  var sum = 0.0'f32
  var i = cint(tid)
  while i < dim:
    sum = sum + xArr[rowOff + int64(i)]
    i = i + GpuBlockSize.cint
  sRed[tid] = sum
  blockReduceSumShared(sRed, tid, GpuBlockSize)
  let mean = sRed[0] / cfloat(dim)
  hippoSyncthreads()

  var varSum = 0.0'f32
  i = cint(tid)
  while i < dim:
    let diff = xArr[rowOff + int64(i)] - mean
    varSum = varSum + diff * diff
    i = i + GpuBlockSize.cint
  sRed[tid] = varSum
  blockReduceSumShared(sRed, tid, GpuBlockSize)
  let invStd = hippoRsqrtf(sRed[0] / cfloat(dim) + eps)
  hippoSyncthreads()

  i = cint(tid)
  while i < dim:
    let normVal = (xArr[rowOff + int64(i)] - mean) * invStd
    let wv = if weight != nil: wArr[i] else: 1.0'f32
    let bv = if bias != nil: bArr[i] else: 0.0'f32
    dArr[rowOff + int64(i)] = normVal * wv + bv
    i = i + GpuBlockSize.cint

proc gpuLayerNorm*(dst, x, weight, bias: pointer,
                   nTokens, dim: int, eps: float32, stream: HippoStream) =
  ## Apply standard LayerNorm across [nTokens, dim] with optional weight and bias.
  if nTokens <= 0 or dim <= 0:
    return
  let grid = newDim3(nTokens.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dst; var xp = x; var wp = weight; var bp = bias
  var d = dim.cint; var e = eps.cfloat
  hippoLaunchKernel(layerNormKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, xp, wp, bp, d, e))

# ---------------------------------------------------------------------------
# Bias add, fused Bias+GELU (tanh approx matching ggml_gelu), and residual add
# ---------------------------------------------------------------------------

proc addBiasKernel(dst, bias: ptr cfloat, nTokens, dim: cint) {.hippoGlobal.} =
  ## Add 1D bias[dim] in-place across [nTokens, dim].
  let idx = int64(blockIdx.x) * int64(blockDim.x) + int64(threadIdx.x)
  let total = int64(nTokens) * int64(dim)
  if idx >= total:
    return
  let d = int(idx mod int64(dim))
  let dArr = cast[ptr UncheckedArray[cfloat]](dst)
  let bArr = cast[ptr UncheckedArray[cfloat]](bias)
  dArr[idx] = dArr[idx] + bArr[d]

proc gpuAddBias*(dst, bias: pointer, nTokens, dim: int, stream: HippoStream) =
  ## Add bias[dim] in-place to every row of dst[nTokens, dim].
  if bias == nil or nTokens <= 0 or dim <= 0:
    return
  let total = nTokens * dim
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dst; var bp = bias; var nt = nTokens.cint; var d = dim.cint
  hippoLaunchKernel(addBiasKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, bp, nt, d))

proc addBiasGeluKernel(dst, bias: ptr cfloat, nTokens, dim: cint) {.hippoGlobal.} =
  ## Add optional bias[dim] and apply tanh-approximation GELU in-place across [nTokens, dim].
  let idx = int64(blockIdx.x) * int64(blockDim.x) + int64(threadIdx.x)
  let total = int64(nTokens) * int64(dim)
  if idx >= total:
    return
  let dArr = cast[ptr UncheckedArray[cfloat]](dst)
  var x = dArr[idx]
  if bias != nil:
    let d = int(idx mod int64(dim))
    x = x + cast[ptr UncheckedArray[cfloat]](bias)[d]
  let u = GeluSqrt2OverPi * x * (1.0'f32 + GeluCubicCoeff * x * x)
  let absU = if u < 0.0'f32: -u else: u
  let e = hippoExpf(-2.0'f32 * absU)
  let t = (1.0'f32 - e) / (1.0'f32 + e)
  let tanhU = if u < 0.0'f32: -t else: t
  dArr[idx] = 0.5'f32 * x * (1.0'f32 + tanhU)

proc gpuAddBiasGelu*(dst, bias: pointer, nTokens, dim: int, stream: HippoStream) =
  ## Add optional bias[dim] and apply tanh-approximation GELU in-place across [nTokens, dim].
  if nTokens <= 0 or dim <= 0:
    return
  let total = nTokens * dim
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dst; var bp = bias; var nt = nTokens.cint; var d = dim.cint
  hippoLaunchKernel(addBiasGeluKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, bp, nt, d))

proc addResidualVecKernel(dst, a, b: ptr cfloat, nElems: cint) {.hippoGlobal.} =
  ## Compute dst[i] = a[i] + b[i] elementwise.
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if idx >= nElems:
    return
  let dArr = cast[ptr UncheckedArray[cfloat]](dst)
  let aArr = cast[ptr UncheckedArray[cfloat]](a)
  let bArr = cast[ptr UncheckedArray[cfloat]](b)
  dArr[idx] = aArr[idx] + bArr[idx]

proc gpuAddResidualVec*(dst, a, b: pointer, nElems: int, stream: HippoStream) =
  ## Add two float32 vectors dst = a + b (safe when dst == a or dst == b).
  if nElems <= 0:
    return
  let grid = newDim3(((nElems + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dst; var ap = a; var bp = b; var ne = nElems.cint
  hippoLaunchKernel(addResidualVecKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, ap, bp, ne))

# ---------------------------------------------------------------------------
# 2D Vision RoPE (GGML_ROPE_TYPE_VISION) on packed QKV [nTokens, 3 * nEmb]
# Rotates Q (offset 0) and K (offset nEmb) in-place with independent Y/X sections.
# ---------------------------------------------------------------------------

proc visionRope2dKernel(qkv: ptr cfloat, posY, posX: ptr cint,
                        nTokens, nHeads, headDim: cint,
                        freqBase: cfloat) {.hippoGlobal.} =
  ## Apply Qwen3-VL 2D vision RoPE to Q and K inside packed [nTokens, 3 * nHeads * headDim].
  let halfHead = headDim shr 1'i32
  let quarterHead = halfHead shr 1'i32
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nTokens * nHeads * halfHead
  if idx >= total:
    return
  let pair = idx mod halfHead
  let rem = idx div halfHead
  let h = rem mod nHeads
  let t = rem div nHeads
  let pY = cast[ptr UncheckedArray[cint]](posY)[t]
  let pX = cast[ptr UncheckedArray[cint]](posX)[t]
  let secIdx = if pair < quarterHead: pair else: pair - quarterHead
  let posVal = if pair < quarterHead: cfloat(pY) else: cfloat(pX)
  let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(secIdx) / cfloat(halfHead))
  let angle = posVal * invFreq
  let c = hippoCos(angle)
  let s = hippoSin(angle)

  let nEmb = nHeads * headDim
  let arr = cast[ptr UncheckedArray[cfloat]](qkv)
  let tokBase = int64(t) * int64(3'i32 * nEmb)
  # Rotate Q[t, h, pair] and Q[t, h, pair + halfHead].
  let qBase = tokBase + int64(h * headDim)
  let q0 = arr[qBase + int64(pair)]
  let q1 = arr[qBase + int64(pair + halfHead)]
  arr[qBase + int64(pair)] = q0 * c - q1 * s
  arr[qBase + int64(pair + halfHead)] = q0 * s + q1 * c
  # Rotate K[t, h, pair] and K[t, h, pair + halfHead].
  let kBase = tokBase + int64(nEmb + h * headDim)
  let k0 = arr[kBase + int64(pair)]
  let k1 = arr[kBase + int64(pair + halfHead)]
  arr[kBase + int64(pair)] = k0 * c - k1 * s
  arr[kBase + int64(pair + halfHead)] = k0 * s + k1 * c

proc gpuVisionRope2d*(qkv, posY, posX: pointer,
                      nTokens, nHeads, headDim: int,
                      freqBase: float32, stream: HippoStream) =
  ## Apply Qwen3-VL 2D vision RoPE in-place to Q and K inside packed QKV [nTokens, 3 * nEmb].
  let halfHead = headDim shr 1
  if nTokens <= 0 or nHeads <= 0 or halfHead <= 0:
    return
  let total = nTokens * nHeads * halfHead
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qp = qkv; var py = posY; var px = posX
  var nt = nTokens.cint; var nh = nHeads.cint; var hd = headDim.cint; var fb = freqBase.cfloat
  hippoLaunchKernel(visionRope2dKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(qp, py, px, nt, nh, hd, fb))

# ---------------------------------------------------------------------------
# Bidirectional FlashAttention-style MHA on packed QKV [nTokens, 3 * nEmb]
# Grid: (nHeads, nTokens), Block: 128 (4 warps x 32 lanes on GPU; supports headDim <= 128)
# ---------------------------------------------------------------------------

proc visionBidirectionalAttnKernel(dst, qkv: ptr cfloat,
                                   nTokens, nHeads, headDim: cint,
                                   scale: cfloat) {.hippoGlobal.} =
  ## Compute bidirectional multi-head self-attention with online softmax over packed QKV.
  let h = cint(blockIdx.x)
  let qTok = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let nEmb = nHeads * headDim
  let stride3 = int64(3'i32 * nEmb)
  let arr = cast[ptr UncheckedArray[cfloat]](qkv)
  let dArr = cast[ptr UncheckedArray[cfloat]](dst)
  let qBase = int64(qTok) * stride3 + int64(h * headDim)
  let outBase = int64(qTok) * int64(nEmb) + int64(h * headDim)

  when HippoWarpSize >= 32:
    var sWarpMax {.hippoShared.}: array[VisionAttnWarps, cfloat]
    var sWarpSum {.hippoShared.}: array[VisionAttnWarps, cfloat]
    var sWarpAcc {.hippoShared.}: array[VisionAttnWarps * 128, cfloat]
    let warpId = tid shr 5
    let lane = tid and 31
    let d0 = cint(lane)
    let d1 = cint(lane + 32)
    let d2 = cint(lane + 64)
    let d3 = cint(lane + 96)
    let q0 = if d0 < headDim: arr[qBase + int64(d0)] else: 0.0'f32
    let q1 = if d1 < headDim: arr[qBase + int64(d1)] else: 0.0'f32
    let q2 = if d2 < headDim: arr[qBase + int64(d2)] else: 0.0'f32
    let q3 = if d3 < headDim: arr[qBase + int64(d3)] else: 0.0'f32

    var mW = -1e30'f32
    var lW = 0.0'f32
    var a0 = 0.0'f32
    var a1 = 0.0'f32
    var a2 = 0.0'f32
    var a3 = 0.0'f32

    var kTok = cint(warpId)
    while kTok < nTokens:
      let kBase = int64(kTok) * stride3 + int64(nEmb + h * headDim)
      let vBase = int64(kTok) * stride3 + int64(2'i32 * nEmb + h * headDim)
      var dot = 0.0'f32
      if d0 < headDim: dot = dot + q0 * arr[kBase + int64(d0)]
      if d1 < headDim: dot = dot + q1 * arr[kBase + int64(d1)]
      if d2 < headDim: dot = dot + q2 * arr[kBase + int64(d2)]
      if d3 < headDim: dot = dot + q3 * arr[kBase + int64(d3)]
      dot = dot + hippoShflXor(dot, 16'i32)
      dot = dot + hippoShflXor(dot, 8'i32)
      dot = dot + hippoShflXor(dot, 4'i32)
      dot = dot + hippoShflXor(dot, 2'i32)
      dot = dot + hippoShflXor(dot, 1'i32)
      let score = dot * scale
      let newMax = if score > mW: score else: mW
      let alpha = if lW > 0.0'f32: hippoExpf(mW - newMax) else: 0.0'f32
      let p = hippoExpf(score - newMax)
      lW = lW * alpha + p
      mW = newMax
      if d0 < headDim: a0 = a0 * alpha + p * arr[vBase + int64(d0)]
      if d1 < headDim: a1 = a1 * alpha + p * arr[vBase + int64(d1)]
      if d2 < headDim: a2 = a2 * alpha + p * arr[vBase + int64(d2)]
      if d3 < headDim: a3 = a3 * alpha + p * arr[vBase + int64(d3)]
      kTok = kTok + VisionAttnWarps.cint

    if lane == 0:
      sWarpMax[warpId] = mW
      sWarpSum[warpId] = lW
    if d0 < headDim: sWarpAcc[warpId * 128 + int(d0)] = a0
    if d1 < headDim: sWarpAcc[warpId * 128 + int(d1)] = a1
    if d2 < headDim: sWarpAcc[warpId * 128 + int(d2)] = a2
    if d3 < headDim: sWarpAcc[warpId * 128 + int(d3)] = a3
    hippoSyncthreads()

    if tid < int(headDim):
      var gMax = -1e30'f32
      for w in 0 ..< VisionAttnWarps:
        if sWarpSum[w] > 0.0'f32 and sWarpMax[w] > gMax:
          gMax = sWarpMax[w]
      var gSum = 0.0'f32
      var gAcc = 0.0'f32
      for w in 0 ..< VisionAttnWarps:
        let sw = sWarpSum[w]
        if sw > 0.0'f32:
          let corr = hippoExpf(sWarpMax[w] - gMax)
          gSum = gSum + sw * corr
          gAcc = gAcc + sWarpAcc[w * 128 + tid] * corr
      dArr[outBase + int64(tid)] = if gSum > 0.0'f32: gAcc / gSum else: 0.0'f32
  else:
    var sRed {.hippoShared.}: array[VisionAttnBlock, cfloat]
    let d = cint(tid)
    let active = d < headDim
    let qVal = if active: arr[qBase + int64(d)] else: 0.0'f32
    var mVal = -1e30'f32
    var lVal = 0.0'f32
    var acc = 0.0'f32
    for kTok in 0'i32 ..< nTokens:
      let kBase = int64(kTok) * stride3 + int64(nEmb + h * headDim)
      let vBase = int64(kTok) * stride3 + int64(2'i32 * nEmb + h * headDim)
      sRed[tid] = if active: qVal * arr[kBase + int64(d)] else: 0.0'f32
      hippoSyncthreads()
      blockReduceSumShared(sRed, tid, VisionAttnBlock)
      let score = sRed[0] * scale
      hippoSyncthreads()
      let newMax = if score > mVal: score else: mVal
      let alpha = if lVal > 0.0'f32: hippoExpf(mVal - newMax) else: 0.0'f32
      let p = hippoExpf(score - newMax)
      lVal = lVal * alpha + p
      mVal = newMax
      if active:
        acc = acc * alpha + p * arr[vBase + int64(d)]
    if active:
      dArr[outBase + int64(d)] = if lVal > 0.0'f32: acc / lVal else: 0.0'f32

proc gpuVisionBidirectionalAttn*(dst, qkv: pointer,
                                 nTokens, nHeads, headDim: int,
                                 stream: HippoStream) =
  ## Run full bidirectional multi-head self-attention over packed QKV [nTokens, 3 * nHeads * headDim].
  if nTokens <= 0 or nHeads <= 0 or headDim <= 0:
    return
  if headDim > 128:
    raise newException(ValueError, "gpuVisionBidirectionalAttn requires headDim <= 128, got " & $headDim)
  let grid = newDim3(nHeads.uint32, nTokens.uint32)
  let blk = newDim3(VisionAttnBlock.uint32)
  var dp = dst; var qp = qkv
  var nt = nTokens.cint; var nh = nHeads.cint; var hd = headDim.cint
  var sc = (1.0'f32 / math.sqrt(float32(headDim))).cfloat
  hippoLaunchKernel(visionBidirectionalAttnKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, qp, nt, nh, hd, sc))

# ---------------------------------------------------------------------------
# Vision embedding splice into LLM token embedding buffer act0 [seqLen, nEmb]
# ---------------------------------------------------------------------------

proc spliceVisionEmbeddingsKernel(act0, visionEmbs: ptr cfloat,
                                  embMap: ptr cint,
                                  seqLen, nEmb: cint) {.hippoGlobal.} =
  ## Overwrite act0[t, :] with visionEmbs[embMap[t], :] whenever embMap[t] >= 0.
  let idx = int64(blockIdx.x) * int64(blockDim.x) + int64(threadIdx.x)
  let total = int64(seqLen) * int64(nEmb)
  if idx >= total:
    return
  let t = int(idx div int64(nEmb))
  let d = int(idx mod int64(nEmb))
  let vIdx = cast[ptr UncheckedArray[cint]](embMap)[t]
  if vIdx >= 0'i32:
    let srcOff = int64(vIdx) * int64(nEmb) + int64(d)
    cast[ptr UncheckedArray[cfloat]](act0)[idx] = cast[ptr UncheckedArray[cfloat]](visionEmbs)[srcOff]

proc gpuSpliceVisionEmbeddings*(act0, visionEmbs, embMap: pointer,
                                seqLen, nEmb: int, stream: HippoStream) =
  ## Splice encoded vision embeddings into act0 [seqLen, nEmb] at image-pad positions.
  if seqLen <= 0 or nEmb <= 0:
    return
  let total = seqLen * nEmb
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var aPtr = act0; var vPtr = visionEmbs; var mPtr = embMap
  var sl = seqLen.cint; var ne = nEmb.cint
  hippoLaunchKernel(spliceVisionEmbeddingsKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(aPtr, vPtr, mPtr, sl, ne))

# ---------------------------------------------------------------------------
# Qwen4 Interleaved 3D M-RoPE (LLAMA_ROPE_TYPE_IMROPE)
# mropePos layout: [3 * seqLen] int32 = [t_0..t_{S-1}, h_0..h_{S-1}, w_0..w_{S-1}]
# ---------------------------------------------------------------------------

proc imRopeKernel(data: ptr cfloat, mropePos: ptr cint,
                  nHeads, headDim, ropeDim, seqLen: cint,
                  sec0, sec1, sec2: cint, freqBase: cfloat) {.hippoGlobal.} =
  ## Apply Qwen4 interleaved 3D M-RoPE (NeoX half-split) in-place across [seqLen, nHeads, headDim].
  let halfRope = ropeDim shr 1'i32
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * nHeads * halfRope
  if idx >= total:
    return
  let pair = idx mod halfRope
  let rem = idx div halfRope
  let h = rem mod nHeads
  let t = rem div nHeads
  let posArr = cast[ptr UncheckedArray[cint]](mropePos)
  let pT = posArr[t]
  let pH = posArr[seqLen + t]
  let pW = posArr[2'i32 * seqLen + t]
  let posVal =
    if (pair mod 3'i32) == 1'i32 and pair < 3'i32 * sec1: cfloat(pH)
    elif (pair mod 3'i32) == 2'i32 and pair < 3'i32 * sec2: cfloat(pW)
    elif (pair mod 3'i32) == 0'i32 and pair < 3'i32 * sec0: cfloat(pT)
    else: cfloat(pT)
  let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
  let angle = posVal * invFreq
  let c = hippoCos(angle)
  let s = hippoSin(angle)
  let arr = cast[ptr UncheckedArray[cfloat]](data)
  let base = (int64(t) * int64(nHeads) + int64(h)) * int64(headDim)
  let x0 = arr[base + int64(pair)]
  let x1 = arr[base + int64(pair + halfRope)]
  arr[base + int64(pair)] = x0 * c - x1 * s
  arr[base + int64(pair + halfRope)] = x0 * s + x1 * c

proc gpuImRope*(data, mropePos: pointer,
                nHeads, headDim, ropeDim, seqLen: int,
                sec0, sec1, sec2: int, freqBase: float32,
                stream: HippoStream) =
  ## Apply Qwen4 interleaved 3D M-RoPE in-place over [seqLen, nHeads, headDim].
  let halfRope = ropeDim shr 1
  if seqLen <= 0 or nHeads <= 0 or halfRope <= 0:
    return
  let total = seqLen * nHeads * halfRope
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = data; var mp = mropePos
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint; var sl = seqLen.cint
  var s0 = sec0.cint; var s1 = sec1.cint; var s2 = sec2.cint; var fb = freqBase.cfloat
  hippoLaunchKernel(imRopeKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, mp, nh, hd, rd, sl, s0, s1, s2, fb))

# ---------------------------------------------------------------------------
# QSA Indexer Pool Keys with 3D IMROPE positions (poolMropePos: [3 * nPools])
# ---------------------------------------------------------------------------

proc qsaPoolKeysMropeKernel(poolOut, idxKRaw, idxKNormW: ptr cfloat,
                            poolMropePos: ptr cint,
                            idxDim, compressRatio, ropeDim, firstPool, nPools: cint,
                            sec0, sec1, sec2: cint,
                            eps, freqBase: cfloat) {.hippoGlobal.} =
  ## Mean-pool raw F32 indexer keys, RMSNorm, and apply 3D IMROPE at each pool's first-member position.
  var sVal {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sRed {.hippoShared.}: array[GpuBlockSize, cfloat]
  let pRel = cint(blockIdx.x)
  let poolIdx = firstPool + pRel
  let tid = int(threadIdx.x)
  let d = cint(tid)
  let active = d < idxDim
  let rawArr = cast[ptr UncheckedArray[cfloat]](idxKRaw)
  let outArr = cast[ptr UncheckedArray[cfloat]](poolOut)
  let wArr = cast[ptr UncheckedArray[cfloat]](idxKNormW)

  var meanVal = 0.0'f32
  if active:
    let cellBase = int64(poolIdx) * int64(compressRatio)
    var acc = 0.0'f32
    for j in 0'i32 ..< compressRatio:
      let rawOff = (cellBase + int64(j)) * int64(idxDim) + int64(d)
      acc = acc + rawArr[rawOff]
    meanVal = acc / cfloat(compressRatio)
  sRed[tid] = if active: meanVal * meanVal else: 0.0'f32
  blockReduceSumShared(sRed, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sRed[0] / cfloat(idxDim) + eps)
  let normed = if active: meanVal * invRms * wArr[d] else: 0.0'f32
  sVal[tid] = normed
  hippoSyncthreads()

  if active:
    let halfRope = ropeDim shr 1'i32
    var finalVal = normed
    if d < ropeDim:
      let posArr = cast[ptr UncheckedArray[cint]](poolMropePos)
      let pT = posArr[pRel]
      let pH = posArr[nPools + pRel]
      let pW = posArr[2'i32 * nPools + pRel]
      let pair = if d < halfRope: d else: d - halfRope
      let posVal =
        if (pair mod 3'i32) == 1'i32 and pair < 3'i32 * sec1: cfloat(pH)
        elif (pair mod 3'i32) == 2'i32 and pair < 3'i32 * sec2: cfloat(pW)
        elif (pair mod 3'i32) == 0'i32 and pair < 3'i32 * sec0: cfloat(pT)
        else: cfloat(pT)
      let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
      let angle = posVal * invFreq
      let c = hippoCos(angle)
      let s = hippoSin(angle)
      let x0 = sVal[int(pair)]
      let x1 = sVal[int(pair + halfRope)]
      finalVal = if d < halfRope: x0 * c - x1 * s else: x0 * s + x1 * c
    let dstOff = int64(poolIdx) * int64(idxDim) + int64(d)
    outArr[dstOff] = finalVal

proc gpuQsaPoolKeysMrope*(poolOut, idxKRaw, idxKNormW, poolMropePos: pointer,
                          idxDim, compressRatio, ropeDim, firstPool, nPools: int,
                          sec0, sec1, sec2: int, eps, freqBase: float32,
                          stream: HippoStream) =
  ## Pool and IMROPE-rotate QSA indexer keys for pools [firstPool ..< firstPool + nPools].
  if nPools <= 0 or idxDim <= 0:
    return
  let grid = newDim3(nPools.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var po = poolOut; var ir = idxKRaw; var nw = idxKNormW; var pm = poolMropePos
  var id = idxDim.cint; var cr = compressRatio.cint; var rd = ropeDim.cint
  var fp = firstPool.cint; var np = nPools.cint
  var s0 = sec0.cint; var s1 = sec1.cint; var s2 = sec2.cint
  var e = eps.cfloat; var fb = freqBase.cfloat
  hippoLaunchKernel(qsaPoolKeysMropeKernel, gridDim = grid, blockDim = blk,
                    stream = stream,
                    args = hippoArgs(po, ir, nw, pm, id, cr, rd, fp, np, s0, s1, s2, e, fb))

# ---------------------------------------------------------------------------
# Row-padding helpers so non-64-aligned ViT FFN down-proj (nCols=4304 -> 4352)
# hits the fast RDNA3 BF16 WMMA kernel (10x+ faster ViT encode).
# ---------------------------------------------------------------------------

proc convertF32ToF16PaddedKernel(dstF16: ptr uint16, srcF32: ptr cfloat,
                                 nRows, srcCols, dstCols: cint) {.hippoGlobal.} =
  ## Convert F32 [nRows, srcCols] to zero-padded FP16 [nRows, dstCols].
  let idx = int64(blockIdx.x) * int64(blockDim.x) + int64(threadIdx.x)
  let total = int64(nRows) * int64(dstCols)
  if idx >= total:
    return
  let r = int64(idx div int64(dstCols))
  let c = int64(idx mod int64(dstCols))
  let dArr = cast[ptr UncheckedArray[uint16]](dstF16)
  if c < int64(srcCols):
    let sArr = cast[ptr UncheckedArray[cfloat]](srcF32)
    dArr[idx] = hippoFloatToHalf(sArr[r * int64(srcCols) + c])
  else:
    dArr[idx] = 0'u16

proc gpuConvertF32ToF16Padded*(dstF16, srcF32: pointer,
                               nRows, srcCols, dstCols: int,
                               stream: HippoStream) =
  ## Convert F32 [nRows, srcCols] to zero-padded FP16 [nRows, dstCols].
  if nRows <= 0 or dstCols <= 0:
    return
  let total = nRows * dstCols
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dstF16; var sp = srcF32
  var nr = nRows.cint; var sc = srcCols.cint; var dc = dstCols.cint
  hippoLaunchKernel(convertF32ToF16PaddedKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, sp, nr, sc, dc))

proc padBf16RowsKernel(dstU16, srcU16: ptr uint16,
                       nRows, srcCols, dstCols: cint) {.hippoGlobal.} =
  ## Copy BF16 [nRows, srcCols] into zero-padded [nRows, dstCols].
  let idx = int64(blockIdx.x) * int64(blockDim.x) + int64(threadIdx.x)
  let total = int64(nRows) * int64(dstCols)
  if idx >= total:
    return
  let r = int64(idx div int64(dstCols))
  let c = int64(idx mod int64(dstCols))
  let dArr = cast[ptr UncheckedArray[uint16]](dstU16)
  if c < int64(srcCols):
    let sArr = cast[ptr UncheckedArray[uint16]](srcU16)
    dArr[idx] = sArr[r * int64(srcCols) + c]
  else:
    dArr[idx] = 0'u16

proc gpuPadBf16Rows*(dstU16, srcU16: pointer, nRows, srcCols, dstCols: int,
                     stream: HippoStream) =
  ## Copy BF16 [nRows, srcCols] into zero-padded [nRows, dstCols].
  if nRows <= 0 or dstCols <= 0:
    return
  let total = nRows * dstCols
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dstU16; var sp = srcU16
  var nr = nRows.cint; var sc = srcCols.cint; var dc = dstCols.cint
  hippoLaunchKernel(padBf16RowsKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, sp, nr, sc, dc))

proc padF32RowsKernel(dstF32, srcF32: ptr cfloat,
                      nRows, srcCols, dstCols: cint) {.hippoGlobal.} =
  ## Copy F32 [nRows, srcCols] into zero-padded [nRows, dstCols].
  let idx = int64(blockIdx.x) * int64(blockDim.x) + int64(threadIdx.x)
  let total = int64(nRows) * int64(dstCols)
  if idx >= total:
    return
  let r = int64(idx div int64(dstCols))
  let c = int64(idx mod int64(dstCols))
  let dArr = cast[ptr UncheckedArray[cfloat]](dstF32)
  if c < int64(srcCols):
    let sArr = cast[ptr UncheckedArray[cfloat]](srcF32)
    dArr[idx] = sArr[r * int64(srcCols) + c]
  else:
    dArr[idx] = 0.0'f32

proc gpuPadF32Rows*(dstF32, srcF32: pointer, nRows, srcCols, dstCols: int,
                    stream: HippoStream) =
  ## Copy F32 [nRows, srcCols] into zero-padded [nRows, dstCols].
  if nRows <= 0 or dstCols <= 0:
    return
  let total = nRows * dstCols
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dp = dstF32; var sp = srcF32
  var nr = nRows.cint; var sc = srcCols.cint; var dc = dstCols.cint
  hippoLaunchKernel(padF32RowsKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dp, sp, nr, sc, dc))
