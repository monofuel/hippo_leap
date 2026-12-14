## Unit tests for Vision Transformer kernels and Qwen4 Interleaved 3D M-RoPE on SIMPLE/HIP runtimes.

import
  std/[math, os, random],
  hippo,
  hippo_leap/config,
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

when isMainModule:
  testLayerNormAndGelu()
  testVisionRopeAndBidirectionalAttn()
  testImRope3D()
  testMmprojMetadataLoad()
  echo "[OK] simple_vision_kernels passed"
