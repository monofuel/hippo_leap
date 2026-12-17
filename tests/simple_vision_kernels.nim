## Unit tests for Vision Transformer kernels and Qwen4 Interleaved 3D M-RoPE on SIMPLE/HIP runtimes.

import
  std/[math, os, random],
  hippo,
  hippo_leap/[config, quant],
  hippo_leap/gpu/[types, kernels_vision, vision_encoder]

proc testLayerNormAndGelu() =
  ## Verify gpuLayerNorm and gpuAddBiasGelu match exact float32 reference formulas.
  const NTok = 3
  const Dim = 64
  const Eps = 1e-6'f32
  var rng = initRand(42)
  var x = newSeq[float32](NTok * Dim)
  var w = newSeq[float32](Dim)
  var b = newSeq[float32](Dim)
  for i in 0 ..< x.len: x[i] = float32(rng.rand(2.0) - 1.0)
  for i in 0 ..< Dim:
    w[i] = float32(rng.rand(1.0) + 0.5)
    b[i] = float32(rng.rand(0.4) - 0.2)

  var xBuf = allocGpuBuf(x.len * 4)
  var dBuf = allocGpuBuf(x.len * 4)
  var wBuf = allocGpuBuf(Dim * 4)
  var bBuf = allocGpuBuf(Dim * 4)
  hippoMemcpy(xBuf.devPtr, addr x[0], x.len * 4, HippoMemcpyHostToDevice)
  hippoMemcpy(wBuf.devPtr, addr w[0], Dim * 4, HippoMemcpyHostToDevice)
  hippoMemcpy(bBuf.devPtr, addr b[0], Dim * 4, HippoMemcpyHostToDevice)

  let stream = hippoStreamCreate()
  defer: hippoStreamDestroy(stream)
  gpuLayerNorm(dBuf.devPtr, xBuf.devPtr, wBuf.devPtr, bBuf.devPtr, NTok, Dim, Eps, stream)
  hippoStreamSynchronize(stream)

  var got = newSeq[float32](x.len)
  hippoMemcpy(addr got[0], dBuf.devPtr, x.len * 4, HippoMemcpyDeviceToHost)
  for t in 0 ..< NTok:
    var mean = 0.0'f64
    for d in 0 ..< Dim: mean += float64(x[t * Dim + d])
    mean /= float64(Dim)
    var v = 0.0'f64
    for d in 0 ..< Dim:
      let diff = float64(x[t * Dim + d]) - mean
      v += diff * diff
    let invStd = 1.0 / math.sqrt(v / float64(Dim) + float64(Eps))
    for d in 0 ..< Dim:
      let exp = float32((float64(x[t * Dim + d]) - mean) * invStd * float64(w[d]) + float64(b[d]))
      doAssert abs(got[t * Dim + d] - exp) < 1e-4'f32

  # Test fused bias + tanh GELU.
  gpuAddBiasGelu(xBuf.devPtr, bBuf.devPtr, NTok, Dim, stream)
  hippoStreamSynchronize(stream)
  hippoMemcpy(addr got[0], xBuf.devPtr, x.len * 4, HippoMemcpyDeviceToHost)
  for t in 0 ..< NTok:
    for d in 0 ..< Dim:
      let v = float64(x[t * Dim + d] + b[d])
      let exp = float32(0.5 * v * (1.0 + math.tanh(0.7978845608 * v * (1.0 + 0.044715 * v * v))))
      doAssert abs(got[t * Dim + d] - exp) < 1e-4'f32

proc testVisionRopeAndBidirectionalAttn() =
  ## Verify 2D vision RoPE and bidirectional multi-head self-attention against CPU reference.
  const NTok = 8
  const NHeads = 4
  const HeadDim = 72
  const NEmb = NHeads * HeadDim
  var rng = initRand(99)
  var qkv = newSeq[float32](NTok * 3 * NEmb)
  for i in 0 ..< qkv.len: qkv[i] = float32(rng.rand(1.0) - 0.5)
  var posY = @[0'i32, 0, 1, 1, 0, 0, 1, 1]
  var posX = @[0'i32, 1, 0, 1, 2, 3, 2, 3]

  # CPU reference for 2D vision RoPE.
  var refQkv = qkv
  let halfHead = HeadDim div 2
  let quarterHead = halfHead div 2
  for t in 0 ..< NTok:
    for h in 0 ..< NHeads:
      for pair in 0 ..< halfHead:
        let secIdx = if pair < quarterHead: pair else: pair - quarterHead
        let posVal = if pair < quarterHead: float64(posY[t]) else: float64(posX[t])
        let angle = posVal * math.pow(10000.0, -2.0 * float64(secIdx) / float64(halfHead))
        let c = float32(math.cos(angle))
        let s = float32(math.sin(angle))
        for qk in 0 .. 1:
          let base = t * 3 * NEmb + qk * NEmb + h * HeadDim
          let x0 = refQkv[base + pair]
          let x1 = refQkv[base + pair + halfHead]
          refQkv[base + pair] = x0 * c - x1 * s
          refQkv[base + pair + halfHead] = x0 * s + x1 * c

  var qkvBuf = allocGpuBuf(qkv.len * 4)
  var pyBuf = allocGpuBuf(NTok * 4)
  var pxBuf = allocGpuBuf(NTok * 4)
  var outBuf = allocGpuBuf(NTok * NEmb * 4)
  hippoMemcpy(qkvBuf.devPtr, addr qkv[0], qkv.len * 4, HippoMemcpyHostToDevice)
  hippoMemcpy(pyBuf.devPtr, addr posY[0], NTok * 4, HippoMemcpyHostToDevice)
  hippoMemcpy(pxBuf.devPtr, addr posX[0], NTok * 4, HippoMemcpyHostToDevice)

  let stream = hippoStreamCreate()
  defer: hippoStreamDestroy(stream)
  gpuVisionRope2d(qkvBuf.devPtr, pyBuf.devPtr, pxBuf.devPtr, NTok, NHeads, HeadDim, 10000.0'f32, stream)
  hippoStreamSynchronize(stream)

  var gotQkv = newSeq[float32](qkv.len)
  hippoMemcpy(addr gotQkv[0], qkvBuf.devPtr, qkv.len * 4, HippoMemcpyDeviceToHost)
  for i in 0 ..< qkv.len:
    doAssert abs(gotQkv[i] - refQkv[i]) < 1e-4'f32

  # Bidirectional attention check.
  gpuVisionBidirectionalAttn(outBuf.devPtr, qkvBuf.devPtr, NTok, NHeads, HeadDim, stream)
  hippoStreamSynchronize(stream)
  var gotOut = newSeq[float32](NTok * NEmb)
  hippoMemcpy(addr gotOut[0], outBuf.devPtr, gotOut.len * 4, HippoMemcpyDeviceToHost)

  let scale = 1.0 / math.sqrt(float64(HeadDim))
  for t in 0 ..< NTok:
    for h in 0 ..< NHeads:
      var scores: array[NTok, float64]
      var maxS = -1e30
      for k in 0 ..< NTok:
        var dot = 0.0
        for d in 0 ..< HeadDim:
          dot += float64(refQkv[t * 3 * NEmb + h * HeadDim + d]) *
                 float64(refQkv[k * 3 * NEmb + NEmb + h * HeadDim + d])
        scores[k] = dot * scale
        if scores[k] > maxS: maxS = scores[k]
      var sumE = 0.0
      for k in 0 ..< NTok:
        scores[k] = math.exp(scores[k] - maxS)
        sumE += scores[k]
      for d in 0 ..< HeadDim:
        var acc = 0.0
        for k in 0 ..< NTok:
          acc += (scores[k] / sumE) * float64(refQkv[k * 3 * NEmb + 2 * NEmb + h * HeadDim + d])
        let idx = t * NEmb + h * HeadDim + d
        doAssert abs(gotOut[idx] - float32(acc)) < 1e-4'f32

proc testImRope3D() =
  ## Verify Qwen4 interleaved 3D M-RoPE (sections 11, 11, 10) reduces to 1D RoPE when t==h==w
  ## and applies exact (t, h, w) interleaved rotations when distinct.
  const SeqLen = 4
  const NHeads = 2
  const HeadDim = 128
  const RopeDim = 64
  var rng = initRand(7)
  var data = newSeq[float32](SeqLen * NHeads * HeadDim)
  for i in 0 ..< data.len: data[i] = float32(rng.rand(2.0) - 1.0)
  # [t_0..3, h_0..3, w_0..3]
  var mpos = @[
    5'i32, 5, 5, 5, # t
    5'i32, 5, 6, 6, # h
    5'i32, 6, 5, 6, # w
  ]

  var dBuf = allocGpuBuf(data.len * 4)
  var pBuf = allocGpuBuf(mpos.len * 4)
  hippoMemcpy(dBuf.devPtr, addr data[0], data.len * 4, HippoMemcpyHostToDevice)
  hippoMemcpy(pBuf.devPtr, addr mpos[0], mpos.len * 4, HippoMemcpyHostToDevice)

  let stream = hippoStreamCreate()
  defer: hippoStreamDestroy(stream)
  gpuImRope(dBuf.devPtr, pBuf.devPtr, NHeads, HeadDim, RopeDim, SeqLen, 11, 11, 10, 10000000.0'f32, stream)
  hippoStreamSynchronize(stream)

  var got = newSeq[float32](data.len)
  hippoMemcpy(addr got[0], dBuf.devPtr, data.len * 4, HippoMemcpyDeviceToHost)

  let halfRope = RopeDim div 2
  for t in 0 ..< SeqLen:
    for h in 0 ..< NHeads:
      let base = (t * NHeads + h) * HeadDim
      for pair in 0 ..< halfRope:
        let pos = if (pair mod 3) == 1 and pair < 33: float64(mpos[SeqLen + t])
                  elif (pair mod 3) == 2 and pair < 30: float64(mpos[2 * SeqLen + t])
                  else: float64(mpos[t])
        let angle = pos * math.pow(10000000.0, -2.0 * float64(pair) / float64(RopeDim))
        let c = float32(math.cos(angle))
        let s = float32(math.sin(angle))
        let exp0 = data[base + pair] * c - data[base + pair + halfRope] * s
        let exp1 = data[base + pair] * s + data[base + pair + halfRope] * c
        doAssert abs(got[base + pair] - exp0) < 1e-4'f32
        doAssert abs(got[base + pair + halfRope] - exp1) < 1e-4'f32
      for d in RopeDim ..< HeadDim:
        doAssert got[base + d] == data[base + d]

proc testMmprojMetadataLoad() =
  ## Verify real Qwen4 mmproj-BF16.gguf metadata loads cleanly in host-streamed mode (0 VRAM).
  const MmprojPath = "/mnt/steel-chest/LLM/lmstudio/models/monofuel/racha-qwen4-35b-a3b-v11/mmproj-BF16.gguf"
  if not fileExists(MmprojPath):
    return
  var vm = loadVisionModel(MmprojPath, hostMode = hemOn)
  defer: closeVisionModel(vm)
  doAssert vm.loaded and vm.hostResident
  doAssert vm.cfg.projectorType == "qwen3vl_merger"
  doAssert vm.cfg.nLayer == 27 and vm.cfg.nEmb == 1152 and vm.cfg.nFfn == 4304
  doAssert vm.cfg.nHead == 16 and vm.cfg.headDim == 72 and vm.cfg.projDim == 2048
  doAssert vm.cfg.posGridSide == 48

proc testVisionWmmaAndFusedOps() =
  ## Verify Opt #140 direct-FP16 LayerNorm, fused Bias+GELU+F16-pad, fused Bias+Residual,
  ## and WMMA 64x32 bidirectional vision attention parity against scalar FP32 reference.
  let stream = hippoStreamCreate()
  defer: hippoStreamDestroy(stream)
  var rng = initRand(140)

  # 1. LayerNorm direct-FP16 output parity.
  block:
    const NTok = 5
    const Dim = 72
    const Eps = 1e-6'f32
    var x = newSeq[float32](NTok * Dim)
    var w = newSeq[float32](Dim)
    var b = newSeq[float32](Dim)
    for i in 0 ..< x.len: x[i] = float32(rng.rand(2.0) - 1.0)
    for i in 0 ..< Dim:
      w[i] = float32(rng.rand(1.0) + 0.5)
      b[i] = float32(rng.rand(0.4) - 0.2)
    var xBuf = allocGpuBuf(x.len * 4)
    var wBuf = allocGpuBuf(Dim * 4)
    var bBuf = allocGpuBuf(Dim * 4)
    var refBuf = allocGpuBuf(x.len * 4)
    var f16Buf = allocGpuBuf(x.len * 2)
    hippoMemcpy(xBuf.devPtr, addr x[0], x.len * 4, HippoMemcpyHostToDevice)
    hippoMemcpy(wBuf.devPtr, addr w[0], Dim * 4, HippoMemcpyHostToDevice)
    hippoMemcpy(bBuf.devPtr, addr b[0], Dim * 4, HippoMemcpyHostToDevice)
    gpuLayerNorm(refBuf.devPtr, xBuf.devPtr, wBuf.devPtr, bBuf.devPtr, NTok, Dim, Eps, stream, outIsFp16 = false)
    gpuLayerNorm(f16Buf.devPtr, xBuf.devPtr, wBuf.devPtr, bBuf.devPtr, NTok, Dim, Eps, stream, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    var refOut = newSeq[float32](x.len)
    var f16Out = newSeq[uint16](x.len)
    hippoMemcpy(addr refOut[0], refBuf.devPtr, x.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr f16Out[0], f16Buf.devPtr, x.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< x.len:
      doAssert abs(quant.halfToFloat(f16Out[i]) - refOut[i]) < 5e-3'f32

  # 2. Fused Bias + GELU + FP16 + zero-padding parity.
  block:
    const NTok = 4
    const SrcDim = 72
    const PadDim = 128
    var x = newSeq[float32](NTok * SrcDim)
    var b = newSeq[float32](SrcDim)
    for i in 0 ..< x.len: x[i] = float32(rng.rand(3.0) - 1.5)
    for i in 0 ..< SrcDim: b[i] = float32(rng.rand(0.5) - 0.25)
    var xBuf = allocGpuBuf(x.len * 4)
    var refBuf = allocGpuBuf(x.len * 4)
    var bBuf = allocGpuBuf(SrcDim * 4)
    var padF16Buf = allocGpuBuf(NTok * PadDim * 2)
    hippoMemcpy(xBuf.devPtr, addr x[0], x.len * 4, HippoMemcpyHostToDevice)
    hippoMemcpy(refBuf.devPtr, addr x[0], x.len * 4, HippoMemcpyHostToDevice)
    hippoMemcpy(bBuf.devPtr, addr b[0], SrcDim * 4, HippoMemcpyHostToDevice)
    gpuAddBiasGelu(refBuf.devPtr, bBuf.devPtr, NTok, SrcDim, stream)
    gpuAddBiasGeluToF16Padded(padF16Buf.devPtr, xBuf.devPtr, bBuf.devPtr, NTok, SrcDim, PadDim, stream)
    hippoStreamSynchronize(stream)
    var refOut = newSeq[float32](x.len)
    var padOut = newSeq[uint16](NTok * PadDim)
    hippoMemcpy(addr refOut[0], refBuf.devPtr, x.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr padOut[0], padF16Buf.devPtr, padOut.len * 2, HippoMemcpyDeviceToHost)
    for t in 0 ..< NTok:
      for c in 0 ..< PadDim:
        let v = padOut[t * PadDim + c]
        if c < SrcDim:
          doAssert abs(quant.halfToFloat(v) - refOut[t * SrcDim + c]) < 5e-3'f32
        else:
          doAssert v == 0'u16

  # 3. Fused Bias + Residual parity.
  block:
    const NTok = 6
    const Dim = 64
    var dst = newSeq[float32](NTok * Dim)
    var delta = newSeq[float32](NTok * Dim)
    var bias = newSeq[float32](Dim)
    for i in 0 ..< dst.len:
      dst[i] = float32(rng.rand(2.0) - 1.0)
      delta[i] = float32(rng.rand(2.0) - 1.0)
    for i in 0 ..< Dim: bias[i] = float32(rng.rand(1.0) - 0.5)
    var dBuf = allocGpuBuf(dst.len * 4)
    var delBuf = allocGpuBuf(delta.len * 4)
    var bBuf = allocGpuBuf(Dim * 4)
    hippoMemcpy(dBuf.devPtr, addr dst[0], dst.len * 4, HippoMemcpyHostToDevice)
    hippoMemcpy(delBuf.devPtr, addr delta[0], delta.len * 4, HippoMemcpyHostToDevice)
    hippoMemcpy(bBuf.devPtr, addr bias[0], Dim * 4, HippoMemcpyHostToDevice)
    gpuAddBiasResidual(dBuf.devPtr, delBuf.devPtr, bBuf.devPtr, NTok, Dim, stream)
    hippoStreamSynchronize(stream)
    var got = newSeq[float32](dst.len)
    hippoMemcpy(addr got[0], dBuf.devPtr, dst.len * 4, HippoMemcpyDeviceToHost)
    for t in 0 ..< NTok:
      for d in 0 ..< Dim:
        let idx = t * Dim + d
        doAssert abs(got[idx] - (dst[idx] + delta[idx] + bias[d])) < 1e-5'f32

  # 4. WMMA 64x32 Bidirectional Attention parity vs scalar reference for headDim=72 (Wmma80) and 96 (Wmma128),
  #    non-multiple token count (75), both FP32 and direct-FP16 output.
  for headDim in [72, 96]:
    const NTok = 75
    const NHeads = 4
    let nEmb = NHeads * headDim
    var qkv = newSeq[float32](NTok * 3 * nEmb)
    for i in 0 ..< qkv.len: qkv[i] = float32(rng.rand(1.6) - 0.8)
    var qkvBuf = allocGpuBuf(qkv.len * 4)
    var refBuf = allocGpuBuf(NTok * nEmb * 4)
    var wmmaF32Buf = allocGpuBuf(NTok * nEmb * 4)
    var wmmaF16Buf = allocGpuBuf(NTok * nEmb * 2)
    hippoMemcpy(qkvBuf.devPtr, addr qkv[0], qkv.len * 4, HippoMemcpyHostToDevice)
    gpuVisionBidirectionalAttn(refBuf.devPtr, qkvBuf.devPtr, NTok, NHeads, headDim, stream,
                               outIsFp16 = false, forceScalar = true)
    gpuVisionBidirectionalAttn(wmmaF32Buf.devPtr, qkvBuf.devPtr, NTok, NHeads, headDim, stream,
                               outIsFp16 = false, forceScalar = false)
    gpuVisionBidirectionalAttn(wmmaF16Buf.devPtr, qkvBuf.devPtr, NTok, NHeads, headDim, stream,
                               outIsFp16 = true, forceScalar = false)
    hippoStreamSynchronize(stream)
    var refOut = newSeq[float32](NTok * nEmb)
    var gotF32 = newSeq[float32](NTok * nEmb)
    var gotF16 = newSeq[uint16](NTok * nEmb)
    hippoMemcpy(addr refOut[0], refBuf.devPtr, refOut.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotF32[0], wmmaF32Buf.devPtr, gotF32.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotF16[0], wmmaF16Buf.devPtr, gotF16.len * 2, HippoMemcpyDeviceToHost)
    var maxDiffF32 = 0.0'f32
    var maxDiffF16 = 0.0'f32
    for i in 0 ..< refOut.len:
      let d32 = abs(gotF32[i] - refOut[i])
      let d16 = abs(quant.halfToFloat(gotF16[i]) - refOut[i])
      if d32 > maxDiffF32: maxDiffF32 = d32
      if d16 > maxDiffF16: maxDiffF16 = d16
    doAssert maxDiffF32 < 3e-3'f32, "WMMA F32 vision attn drift headDim=" & $headDim & " maxDiff=" & $maxDiffF32
    doAssert maxDiffF16 < 5e-3'f32, "WMMA F16 vision attn drift headDim=" & $headDim & " maxDiff=" & $maxDiffF16

when isMainModule:
  testLayerNormAndGelu()
  testVisionRopeAndBidirectionalAttn()
  testVisionWmmaAndFusedOps()
  testImRope3D()
  testMmprojMetadataLoad()
  echo "[OK] simple_vision_kernels passed"
