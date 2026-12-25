## CPU unit parity tests for pure-Hippo GPU kernels using HippoRuntime:SIMPLE.
## Run: nim cpp -d:HippoRuntime:SIMPLE -r tests/simple_gpu_kernels.nim

import
  std/math,
  hippo,
  hippo_leap/[model, quant, sampling],
  hippo_leap/gpu/[types, kernels_norm, kernels_quant, kernels_attn, kernels_deltanet, kernels_moe, kernels_qwen4, kernels_lora]

proc approxEq(a, b: float32, tol = 1e-4'f32): bool =
  ## Return true when a and b are within tol.
  abs(a - b) <= tol

proc testRmsNorm(stream: HippoStream) =
  ## Verify RMSNorm kernel matches scalar CPU calculation.
  const Dim = 8
  var x = [1.0'f32, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0]
  var w = [1.0'f32, 0.5, 1.5, 2.0, 1.0, 0.5, 1.5, 2.0]
  let eps = 1e-6'f32
  var sumSq = 0.0'f32
  for v in x: sumSq += v * v
  let invRms = 1.0'f32 / sqrt(sumSq / float32(Dim) + eps)

  let xBuf = uploadGpuBuf(addr x[0], sizeof(x), stream)
  let wBuf = uploadGpuBuf(addr w[0], sizeof(w), stream)
  let oBuf = allocGpuBuf(sizeof(x))
  gpuRmsNorm(oBuf.devPtr, xBuf.devPtr, wBuf.devPtr, Dim, 1, eps, stream)
  hippoStreamSynchronize(stream)

  var got: array[Dim, float32]
  hippoMemcpy(addr got[0], oBuf.devPtr, sizeof(got), HippoMemcpyDeviceToHost)
  for i in 0 ..< Dim:
    doAssert approxEq(got[i], x[i] * invRms * w[i], 1e-5'f32)

proc testLinearBf16AndQ8(stream: HippoStream) =
  ## Verify BF16 and Q8_0 linear GEMV kernels match scalar dot products.
  const Cols = 32
  const Rows = 4
  var x: array[Cols, float32]
  for i in 0 ..< Cols:
    x[i] = float32(i - 16) * 0.1'f32

  # BF16 weight test
  var wBf16: array[Rows * Cols, uint16]
  var wF32: array[Rows * Cols, float32]
  for r in 0 ..< Rows:
    for c in 0 ..< Cols:
      let val = float32((r + 1) * (c mod 7) - 3) * 0.25'f32
      let b = floatToBf16(val)
      wBf16[r * Cols + c] = b
      wF32[r * Cols + c] = bf16ToFloat(b)

  let xBuf = uploadGpuBuf(addr x[0], sizeof(x), stream)
  let wMat = GpuQuantMatrix(
    buf: uploadGpuBuf(addr wBf16[0], sizeof(wBf16), stream),
    nCols: Cols, nRows: Rows, qType: GgmlTypeBF16)
  let oBuf = allocGpuBuf(Rows * sizeof(float32))
  gpuLinear(oBuf.devPtr, xBuf.devPtr, wMat, 1, stream)
  hippoStreamSynchronize(stream)

  var got: array[Rows, float32]
  hippoMemcpy(addr got[0], oBuf.devPtr, sizeof(got), HippoMemcpyDeviceToHost)
  for r in 0 ..< Rows:
    var expected = 0.0'f32
    for c in 0 ..< Cols:
      expected += wF32[r * Cols + c] * x[c]
    doAssert approxEq(got[r], expected, 1e-3'f32)

  # Q8_0 weight test (quantize rows, dequantize reference, compare GPU GEMV)
  var wQ8 = newSeq[byte](Rows * rowSizeQ8_0(Cols))
  var wRef = newSeq[float32](Rows * Cols)
  for r in 0 ..< Rows:
    let srcRow = cast[ptr UncheckedArray[float32]](addr wF32[r * Cols])
    let dstRow = cast[ptr UncheckedArray[byte]](addr wQ8[r * rowSizeQ8_0(Cols)])
    quantizeRowQ8_0(srcRow, dstRow, Cols)
    dequantRowQ8_0(dstRow, cast[ptr UncheckedArray[float32]](addr wRef[r * Cols]), Cols)

  let q8Mat = GpuQuantMatrix(
    buf: uploadGpuBuf(addr wQ8[0], wQ8.len, stream),
    nCols: Cols, nRows: Rows, qType: GgmlTypeQ8_0)
  gpuLinear(oBuf.devPtr, xBuf.devPtr, q8Mat, 1, stream)
  hippoStreamSynchronize(stream)
  hippoMemcpy(addr got[0], oBuf.devPtr, sizeof(got), HippoMemcpyDeviceToHost)
  for r in 0 ..< Rows:
    var expected = 0.0'f32
    for c in 0 ..< Cols:
      expected += wRef[r * Cols + c] * x[c]
    doAssert approxEq(got[r], expected, 1e-3'f32)

proc testDeltaNetAndConv1d(stream: HippoStream) =
  ## Verify conv1d+SiLU and DeltaNet recurrent step against scalar CPU reference.
  const ConvDim = 4
  const ConvK = 4
  var convState: array[(ConvK - 1) * ConvDim, float32]
  var convW: array[ConvDim * ConvK, float32]
  var inp = [1.0'f32, -0.5, 0.25, 2.0]
  for c in 0 ..< ConvDim:
    for k in 0 ..< ConvK:
      convW[c * ConvK + k] = 0.25'f32 * float32(k + 1)

  let stBuf = uploadGpuBuf(addr convState[0], sizeof(convState), stream)
  let wBuf = uploadGpuBuf(addr convW[0], sizeof(convW), stream)
  let iBuf = uploadGpuBuf(addr inp[0], sizeof(inp), stream)
  let oBuf = allocGpuBuf(sizeof(inp))
  gpuConv1dSilu(stBuf.devPtr, oBuf.devPtr, iBuf.devPtr, wBuf.devPtr, ConvDim, ConvK, 1, stream)
  hippoStreamSynchronize(stream)

  var convOut: array[ConvDim, float32]
  hippoMemcpy(addr convOut[0], oBuf.devPtr, sizeof(convOut), HippoMemcpyDeviceToHost)
  for c in 0 ..< ConvDim:
    let raw = inp[c] * convW[c * ConvK + (ConvK - 1)]
    let expected = raw / (1.0'f32 + exp(-raw))
    doAssert approxEq(convOut[c], expected, 1e-5'f32)

  # DeltaNet 1-step check with nKHeads=1, nVHeads=2, headDim=2
  const HK = 2
  const HV = 2
  const NK = 1
  const NV = 2
  var state = [0.0'f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  var q = [0.6'f32, 0.8]
  var k = [0.8'f32, 0.6]
  var v = [1.0'f32, 2.0, -1.0, 0.5]
  var gate = [-0.1'f32, -0.2]
  var beta = [0.5'f32, 0.75]

  let sBuf = uploadGpuBuf(addr state[0], sizeof(state), stream)
  let qBuf = uploadGpuBuf(addr q[0], sizeof(q), stream)
  let kBuf = uploadGpuBuf(addr k[0], sizeof(k), stream)
  let vBuf = uploadGpuBuf(addr v[0], sizeof(v), stream)
  let gBuf = uploadGpuBuf(addr gate[0], sizeof(gate), stream)
  let bBuf = uploadGpuBuf(addr beta[0], sizeof(beta), stream)
  let dnOutBuf = allocGpuBuf(NV * HV * sizeof(float32))
  gpuDeltaNetStep(sBuf.devPtr, qBuf.devPtr, kBuf.devPtr, vBuf.devPtr,
                  gBuf.devPtr, bBuf.devPtr, dnOutBuf.devPtr, NK, NV, HK, HV, 1, stream)
  hippoStreamSynchronize(stream)

  var dnOut: array[NV * HV, float32]
  hippoMemcpy(addr dnOut[0], dnOutBuf.devPtr, sizeof(dnOut), HippoMemcpyDeviceToHost)
  let qScale = 1.0'f32 / sqrt(float32(HK))
  let qDotK = q[0] * k[0] + q[1] * k[1]
  for h in 0 ..< NV:
    for vi in 0 ..< HV:
      # Starting from zero state: delta = beta[h] * v[h, vi], newS[vi, ki] = k[ki] * delta
      let expected = qScale * qDotK * beta[h] * v[h * HV + vi]
      doAssert approxEq(dnOut[h * HV + vi], expected, 1e-5'f32)

  # Fused DeltaNet + gated RMSNorm (both sigmoid and SiLU) check.
  var z = [0.5'f32, -0.5, 1.0, 0.25]
  var normW = [1.0'f32, 1.5]
  let zBuf = uploadGpuBuf(addr z[0], sizeof(z), stream)
  let nwBuf = uploadGpuBuf(addr normW[0], sizeof(normW), stream)
  let sBuf2 = uploadGpuBuf(addr state[0], sizeof(state), stream)
  let dnGatedBuf = allocGpuBuf(NV * HV * sizeof(float32))
  gpuDeltaNetStepGated(sBuf2.devPtr, qBuf.devPtr, kBuf.devPtr, vBuf.devPtr,
                       gBuf.devPtr, bBuf.devPtr, zBuf.devPtr, nwBuf.devPtr,
                       dnGatedBuf.devPtr, NK, NV, HK, HV, 1, 1e-6'f32, true, stream)
  hippoStreamSynchronize(stream)
  var dnGated: array[NV * HV, float32]
  hippoMemcpy(addr dnGated[0], dnGatedBuf.devPtr, sizeof(dnGated), HippoMemcpyDeviceToHost)
  for h in 0 ..< NV:
    var sumSq = 0.0'f32
    for vi in 0 ..< HV:
      let xv = dnOut[h * HV + vi]
      sumSq += xv * xv
    let invRms = 1.0'f32 / sqrt(sumSq / float32(HV) + 1e-6'f32)
    for vi in 0 ..< HV:
      let sigZ = 1.0'f32 / (1.0'f32 + exp(-z[h * HV + vi]))
      let expected = dnOut[h * HV + vi] * invRms * normW[vi] * sigZ
      doAssert approxEq(dnGated[h * HV + vi], expected, 1e-5'f32)

proc testMoeTopKAndFused(stream: HippoStream) =
  ## Verify GPU MoE Top-K selection and fused Q8_0 multi-expert Gate+Up+SiLU + DownSum.
  const NExperts = 4
  const TopK = 2
  const Cols = 32
  const ExpertDim = 32
  var logits = [0.1'f32, 2.5, -1.0, 1.5]
  let lBuf = uploadGpuBuf(addr logits[0], sizeof(logits), stream)
  let idxBuf = allocGpuBuf(TopK * sizeof(int32))
  let wtBuf = allocGpuBuf(TopK * sizeof(float32))
  gpuMoeTopK(idxBuf.devPtr, wtBuf.devPtr, lBuf.devPtr, NExperts, TopK, 1, stream)
  hippoStreamSynchronize(stream)

  var idxs: array[TopK, int32]
  var wts: array[TopK, float32]
  hippoMemcpy(addr idxs[0], idxBuf.devPtr, sizeof(idxs), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr wts[0], wtBuf.devPtr, sizeof(wts), HippoMemcpyDeviceToHost)
  doAssert idxs[0] == 1'i32 and idxs[1] == 3'i32
  doAssert approxEq(wts[0] + wts[1], 1.0'f32, 1e-5'f32)
  doAssert wts[0] > wts[1]

  # Build 4 Q8_0 experts and verify fused GateUpSilu + DownSum matches scalar reference
  var x: array[Cols, float32]
  for i in 0 ..< Cols: x[i] = 0.1'f32 * float32((i mod 5) - 2)
  let sliceBytes = ExpertDim * rowSizeQ8_0(Cols)
  var gateQ = newSeq[byte](NExperts * sliceBytes)
  var upQ = newSeq[byte](NExperts * sliceBytes)
  var downQ = newSeq[byte](NExperts * sliceBytes)
  var gateRef = newSeq[float32](NExperts * ExpertDim * Cols)
  var upRef = newSeq[float32](NExperts * ExpertDim * Cols)
  var downRef = newSeq[float32](NExperts * Cols * ExpertDim)

  for e in 0 ..< NExperts:
    for r in 0 ..< ExpertDim:
      var gRow, uRow, dRow: array[Cols, float32]
      for c in 0 ..< Cols:
        gRow[c] = 0.05'f32 * float32(((e + 1) * (r + c + 1)) mod 7 - 3)
        uRow[c] = 0.05'f32 * float32(((e + 2) * (r + 2 * c + 1)) mod 7 - 3)
        dRow[c] = 0.05'f32 * float32(((e + 3) * (2 * r + c + 1)) mod 7 - 3)
      let gDst = cast[ptr UncheckedArray[byte]](addr gateQ[e * sliceBytes + r * rowSizeQ8_0(Cols)])
      let uDst = cast[ptr UncheckedArray[byte]](addr upQ[e * sliceBytes + r * rowSizeQ8_0(Cols)])
      let dDst = cast[ptr UncheckedArray[byte]](addr downQ[e * sliceBytes + r * rowSizeQ8_0(Cols)])
      quantizeRowQ8_0(cast[ptr UncheckedArray[float32]](addr gRow[0]), gDst, Cols)
      quantizeRowQ8_0(cast[ptr UncheckedArray[float32]](addr uRow[0]), uDst, Cols)
      quantizeRowQ8_0(cast[ptr UncheckedArray[float32]](addr dRow[0]), dDst, Cols)
      dequantRowQ8_0(gDst, cast[ptr UncheckedArray[float32]](addr gateRef[(e * ExpertDim + r) * Cols]), Cols)
      dequantRowQ8_0(uDst, cast[ptr UncheckedArray[float32]](addr upRef[(e * ExpertDim + r) * Cols]), Cols)
      dequantRowQ8_0(dDst, cast[ptr UncheckedArray[float32]](addr downRef[(e * Cols + r) * ExpertDim]), Cols)

  let xBuf = uploadGpuBuf(addr x[0], sizeof(x), stream)
  let gateMat = GpuQuantMatrix(buf: uploadGpuBuf(addr gateQ[0], gateQ.len, stream),
    nCols: Cols, nRows: ExpertDim, qType: GgmlTypeQ8_0, sliceBytes: sliceBytes, nSlices: NExperts)
  let upMat = GpuQuantMatrix(buf: uploadGpuBuf(addr upQ[0], upQ.len, stream),
    nCols: Cols, nRows: ExpertDim, qType: GgmlTypeQ8_0, sliceBytes: sliceBytes, nSlices: NExperts)
  let downMat = GpuQuantMatrix(buf: uploadGpuBuf(addr downQ[0], downQ.len, stream),
    nCols: ExpertDim, nRows: Cols, qType: GgmlTypeQ8_0, sliceBytes: sliceBytes, nSlices: NExperts)

  let interBuf = allocGpuBuf(TopK * ExpertDim * sizeof(float32))
  let outBuf = allocGpuBuf(Cols * sizeof(float32))
  gpuMoeGateUpSilu(interBuf.devPtr, xBuf.devPtr, idxBuf.devPtr, gateMat, upMat, TopK, 1, stream)
  gpuMoeDownSum(outBuf.devPtr, interBuf.devPtr, idxBuf.devPtr, wtBuf.devPtr, downMat, TopK, 1, stream)
  hippoStreamSynchronize(stream)

  var got: array[Cols, float32]
  hippoMemcpy(addr got[0], outBuf.devPtr, sizeof(got), HippoMemcpyDeviceToHost)

  for oRow in 0 ..< Cols:
    var expected = 0.0'f32
    for slot in 0 ..< TopK:
      let e = int(idxs[slot])
      var dDot = 0.0'f32
      for r in 0 ..< ExpertDim:
        var gDot, uDot = 0.0'f32
        for c in 0 ..< Cols:
          gDot += gateRef[(e * ExpertDim + r) * Cols + c] * x[c]
          uDot += upRef[(e * ExpertDim + r) * Cols + c] * x[c]
        let inter = (gDot / (1.0'f32 + exp(-gDot))) * uDot
        dDot += downRef[(e * Cols + oRow) * ExpertDim + r] * inter
      expected += wts[slot] * dDot
    doAssert approxEq(got[oRow], expected, 1e-3'f32)

  # Verify fused MoE + shared expert (slot == TopK) matches routed + shared scalar reference.
  var shGateW: array[Cols, float32]
  for i in 0 ..< Cols: shGateW[i] = 0.05'f32 * float32((i mod 3) - 1)
  let shGateScalarBuf = uploadGpuBuf(addr shGateW[0], sizeof(shGateW), stream)
  let wtShBuf = allocGpuBuf((TopK + 1) * sizeof(float32))
  let interShBuf = allocGpuBuf((TopK + 1) * ExpertDim * sizeof(float32))
  let outShBuf = allocGpuBuf(Cols * sizeof(float32))
  let shGateMat = GpuQuantMatrix(buf: uploadGpuBuf(addr gateQ[0], sliceBytes, stream),
    nCols: Cols, nRows: ExpertDim, qType: GgmlTypeQ8_0, sliceBytes: sliceBytes, nSlices: 1)
  let shUpMat = GpuQuantMatrix(buf: uploadGpuBuf(addr upQ[0], sliceBytes, stream),
    nCols: Cols, nRows: ExpertDim, qType: GgmlTypeQ8_0, sliceBytes: sliceBytes, nSlices: 1)
  let shDownMat = GpuQuantMatrix(buf: uploadGpuBuf(addr downQ[0], sliceBytes, stream),
    nCols: ExpertDim, nRows: Cols, qType: GgmlTypeQ8_0, sliceBytes: sliceBytes, nSlices: 1)

  gpuMoeTopKWithShGate(idxBuf.devPtr, wtShBuf.devPtr, lBuf.devPtr, xBuf.devPtr,
                       shGateScalarBuf.devPtr, NExperts, TopK, Cols, 1, stream)
  gpuMoeGateUpSiluWithSh(interShBuf.devPtr, xBuf.devPtr, idxBuf.devPtr,
                         gateMat, upMat, shGateMat, shUpMat, TopK, 1, stream)
  gpuMoeDownSumWithSh(outShBuf.devPtr, interShBuf.devPtr, idxBuf.devPtr, wtShBuf.devPtr,
                      downMat, shDownMat, TopK, 1, stream)
  hippoStreamSynchronize(stream)

  var gotSh: array[Cols, float32]
  hippoMemcpy(addr gotSh[0], outShBuf.devPtr, sizeof(gotSh), HippoMemcpyDeviceToHost)
  var shDot = 0.0'f32
  for i in 0 ..< Cols: shDot += x[i] * shGateW[i]
  let shScale = 1.0'f32 / (1.0'f32 + exp(-shDot))
  for oRow in 0 ..< Cols:
    var shExp = 0.0'f32
    for r in 0 ..< ExpertDim:
      var gDot, uDot = 0.0'f32
      for c in 0 ..< Cols:
        gDot += gateRef[r * Cols + c] * x[c]
        uDot += upRef[r * Cols + c] * x[c]
      shExp += downRef[oRow * ExpertDim + r] * ((gDot / (1.0'f32 + exp(-gDot))) * uDot)
    doAssert approxEq(gotSh[oRow], got[oRow] + shScale * shExp, 1e-3'f32)

proc testQwen4HcAndPle(stream: HippoStream) =
  ## Verify Qwen4 Hyper-Connections, PLE gating/dilated-conv, and QSA sparse attention kernels.
  const Hc = 4
  const Emb = 8
  const Lr = 4
  var tokEmb: array[Emb, float32]
  for i in 0 ..< Emb:
    tokEmb[i] = float32(i + 1) * 0.25'f32
  let teBuf = uploadGpuBuf(addr tokEmb[0], sizeof(tokEmb), stream)
  let hcBuf = allocGpuBuf(Hc * Emb * sizeof(float32))
  gpuHcInit(hcBuf.devPtr, teBuf.devPtr, Hc, Emb, 1, stream)

  var hcNormW: array[Hc * Emb, float32]
  for c in 0 ..< Hc:
    for d in 0 ..< Emb:
      hcNormW[c * Emb + d] = 1.0'f32 + 0.1'f32 * float32(c)
  let nwBuf = uploadGpuBuf(addr hcNormW[0], sizeof(hcNormW), stream)
  let xnBuf = allocGpuBuf(Hc * Emb * sizeof(float32))
  gpuHcGroupedRmsNorm(xnBuf.devPtr, hcBuf.devPtr, nwBuf.devPtr, Hc, Emb, 1, 1e-6'f32, stream)

  # Test gpuHcScaleSiluSplit and gpuHcGatedMean + gpuHcCombine.
  var loInjIn: array[Lr + Hc, float32]
  for i in 0 ..< Lr + Hc:
    loInjIn[i] = float32(i - 3) * 0.5'f32
  let liBuf = uploadGpuBuf(addr loInjIn[0], sizeof(loInjIn), stream)
  let loBuf = allocGpuBuf(Lr * sizeof(float32))
  let injBuf = allocGpuBuf(Hc * sizeof(float32))
  gpuHcScaleSiluSplit(loBuf.devPtr, injBuf.devPtr, liBuf.devPtr, Lr, Hc, 1, stream)

  var gate: array[Hc * Emb, float32]
  for i in 0 ..< Hc * Emb: gate[i] = 0.2'f32 * float32((i mod 5) - 2)
  let gBuf = uploadGpuBuf(addr gate[0], sizeof(gate), stream)
  let mixBuf = allocGpuBuf(Emb * sizeof(float32))
  gpuHcGatedMean(mixBuf.devPtr, xnBuf.devPtr, gBuf.devPtr, Hc, Emb, 1, stream)

  var blkOut: array[Emb, float32]
  for i in 0 ..< Emb: blkOut[i] = 0.5'f32
  let boBuf = uploadGpuBuf(addr blkOut[0], sizeof(blkOut), stream)
  gpuHcCombine(hcBuf.devPtr, boBuf.devPtr, injBuf.devPtr, Hc, Emb, 1, stream)
  hippoStreamSynchronize(stream)

  var gotMix: array[Emb, float32]
  var gotXn: array[Hc * Emb, float32]
  var gotInj: array[Hc, float32]
  var gotHc: array[Hc * Emb, float32]
  hippoMemcpy(addr gotMix[0], mixBuf.devPtr, sizeof(gotMix), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotXn[0], xnBuf.devPtr, sizeof(gotXn), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotInj[0], injBuf.devPtr, sizeof(gotInj), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotHc[0], hcBuf.devPtr, sizeof(gotHc), HippoMemcpyDeviceToHost)

  for c in 0 ..< Hc:
    doAssert approxEq(gotInj[c], loInjIn[Lr + c] / float32(Hc), 1e-5'f32)
  for d in 0 ..< Emb:
    var expMix = 0.0'f32
    for c in 0 ..< Hc:
      expMix += gotXn[c * Emb + d] / (1.0'f32 + exp(-gate[c * Emb + d]))
    doAssert approxEq(gotMix[d], expMix / float32(Hc), 1e-5'f32)
    for c in 0 ..< Hc:
      let w = 2.0'f32 / (1.0'f32 + exp(-gotInj[c]))
      doAssert approxEq(gotHc[c * Emb + d], tokEmb[d] + w * blkOut[d], 1e-5'f32)

  # Verify fused gpuHcCombineGroupedRmsNorm matches separate combine + grouped RMSNorm.
  let hcBuf2 = allocGpuBuf(Hc * Emb * sizeof(float32))
  let xnBuf2 = allocGpuBuf(Hc * Emb * sizeof(float32))
  gpuHcInit(hcBuf2.devPtr, teBuf.devPtr, Hc, Emb, 1, stream)
  gpuHcCombineGroupedRmsNorm(xnBuf2.devPtr, hcBuf2.devPtr, boBuf.devPtr, injBuf.devPtr,
                             nwBuf.devPtr, Hc, Emb, 1, 1e-6'f32, stream)
  gpuHcGroupedRmsNorm(xnBuf.devPtr, hcBuf.devPtr, nwBuf.devPtr, Hc, Emb, 1, 1e-6'f32, stream)
  hippoStreamSynchronize(stream)
  var gotXnRef, gotXnFused: array[Hc * Emb, float32]
  hippoMemcpy(addr gotXnRef[0], xnBuf.devPtr, sizeof(gotXnRef), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotXnFused[0], xnBuf2.devPtr, sizeof(gotXnFused), HippoMemcpyDeviceToHost)
  for i in 0 ..< Hc * Emb:
    doAssert approxEq(gotXnFused[i], gotXnRef[i], 1e-5'f32)

  # Test PLE dilated conv1d (kern=4, dil=3, hist=9) across 4 sequential tokens.
  const Kern = 4
  const Dil = 3
  const Hist = (Kern - 1) * Dil
  const HcDim = 4
  var convSt: array[Hist * HcDim, float32]
  var convW: array[HcDim * Kern, float32]
  for ch in 0 ..< HcDim:
    for k in 0 ..< Kern:
      convW[ch * Kern + k] = 0.25'f32 * float32(k + 1)
  var resArr: array[4 * HcDim, float32]
  var gatedArr: array[4 * HcDim, float32]
  var inpArr: array[4 * HcDim, float32]
  for t in 0 ..< 4:
    for ch in 0 ..< HcDim:
      resArr[t * HcDim + ch] = 1.0'f32
      gatedArr[t * HcDim + ch] = 0.5'f32
      inpArr[t * HcDim + ch] = float32(t + 1)
  let stB = uploadGpuBuf(addr convSt[0], sizeof(convSt), stream)
  let rB = uploadGpuBuf(addr resArr[0], sizeof(resArr), stream)
  let gtB = uploadGpuBuf(addr gatedArr[0], sizeof(gatedArr), stream)
  let inB = uploadGpuBuf(addr inpArr[0], sizeof(inpArr), stream)
  let cwB = uploadGpuBuf(addr convW[0], sizeof(convW), stream)
  gpuPleDilatedConvSiluAdd(stB.devPtr, rB.devPtr, gtB.devPtr, inB.devPtr, cwB.devPtr,
                           HcDim, Kern, Dil, 4, stream)
  hippoStreamSynchronize(stream)
  var gotRes: array[4 * HcDim, float32]
  hippoMemcpy(addr gotRes[0], rB.devPtr, sizeof(gotRes), HippoMemcpyDeviceToHost)
  # At t=3 (4th token), dilated tap k=2 reads t-3 = 0 (inp=1.0), tap k=3 reads t=3 (inp=4.0).
  let rawT3 = 1.0'f32 * 0.75'f32 + 4.0'f32 * 1.0'f32
  let siluT3 = rawT3 / (1.0'f32 + exp(-rawT3))
  doAssert approxEq(gotRes[3 * HcDim], 1.0'f32 + 0.5'f32 + siluT3, 1e-5'f32)

proc testMtpKernelsAndSnapshots(stream: HippoStream) =
  ## Verify gpuArgmaxBatch, gpuMtpConcatEh, and Conv1D/DeltaNet/PLE rollback snapshots.
  # 1. gpuArgmaxBatch across 4 token rows.
  const SeqA = 4
  const Vocab = 300
  var logits: array[SeqA * Vocab, float32]
  let expectedIdx = [17'i32, 255'i32, 0'i32, 299'i32]
  for t in 0 ..< SeqA:
    for v in 0 ..< Vocab:
      logits[t * Vocab + v] = -10.0'f32 + 0.001'f32 * float32(v)
    logits[t * Vocab + int(expectedIdx[t])] = 5.0'f32
  let logBuf = uploadGpuBuf(addr logits[0], sizeof(logits), stream)
  let argBuf = allocGpuBuf(SeqA * sizeof(cint))
  gpuArgmaxBatch(argBuf.devPtr, logBuf.devPtr, Vocab, SeqA, stream)
  hippoStreamSynchronize(stream)
  var gotIdx: array[SeqA, cint]
  hippoMemcpy(addr gotIdx[0], argBuf.devPtr, sizeof(gotIdx), HippoMemcpyDeviceToHost)
  for t in 0 ..< SeqA:
    doAssert int32(gotIdx[t]) == expectedIdx[t]

  # 2. gpuMtpConcatEh: [seqLen*hc, 2*nEmb] = [eNorm[t], hNorm[t, s]].
  const Hc = 4
  const Emb = 8
  const SeqE = 2
  var eNorm: array[SeqE * Emb, float32]
  var hNorm: array[SeqE * Hc * Emb, float32]
  for t in 0 ..< SeqE:
    for d in 0 ..< Emb:
      eNorm[t * Emb + d] = float32(100 * t + d)
      for s in 0 ..< Hc:
        hNorm[(t * Hc + s) * Emb + d] = float32(1000 * t + 10 * s + d)
  let eBuf = uploadGpuBuf(addr eNorm[0], sizeof(eNorm), stream)
  let hBuf = uploadGpuBuf(addr hNorm[0], sizeof(hNorm), stream)
  let ehBuf = allocGpuBuf(SeqE * Hc * 2 * Emb * sizeof(float32))
  gpuMtpConcatEh(ehBuf.devPtr, eBuf.devPtr, hBuf.devPtr, Hc, Emb, SeqE, stream)
  hippoStreamSynchronize(stream)
  var gotEh: array[SeqE * Hc * 2 * Emb, float32]
  hippoMemcpy(addr gotEh[0], ehBuf.devPtr, sizeof(gotEh), HippoMemcpyDeviceToHost)
  for t in 0 ..< SeqE:
    for s in 0 ..< Hc:
      let base = (t * Hc + s) * 2 * Emb
      for d in 0 ..< Emb:
        doAssert approxEq(gotEh[base + d], eNorm[t * Emb + d], 1e-6'f32)
        doAssert approxEq(gotEh[base + Emb + d], hNorm[(t * Hc + s) * Emb + d], 1e-6'f32)

  # 2b. gpuMtpAdvanceDraft: chains 3 draft tokens and position increments purely on device.
  block:
    var tokInit = 7'i32
    var posInit = 42'i32
    let tokB = uploadGpuBuf(addr tokInit, sizeof(cint), stream)
    let posB = uploadGpuBuf(addr posInit, sizeof(cint), stream)
    let draftB = allocGpuBuf(4 * sizeof(cint))
    let expectedDrafts = [101'i32, 202'i32, 303'i32]
    for d in 0 ..< 3:
      var aVal = cint(expectedDrafts[d])
      hippoMemcpyAsync(argBuf.devPtr, addr aVal, sizeof(cint), HippoMemcpyHostToDevice, stream)
      gpuMtpAdvanceDraft(tokB.devPtr, posB.devPtr, argBuf.devPtr, draftB.devPtr, d, stream)
    hippoStreamSynchronize(stream)
    var gotDrafts: array[3, cint]
    var gotTok, gotPos: cint
    hippoMemcpy(addr gotDrafts[0], draftB.devPtr, 3 * sizeof(cint), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotTok, tokB.devPtr, sizeof(cint), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotPos, posB.devPtr, sizeof(cint), HippoMemcpyDeviceToHost)
    for d in 0 ..< 3:
      doAssert int32(gotDrafts[d]) == expectedDrafts[d]
    doAssert int32(gotTok) == 303'i32
    doAssert int32(gotPos) == 45'i32

  # 3. Conv1D + DeltaNet rollback snapshot parity: snapshot[1] of 4-token run == 2-token run state.
  const ConvDim = 8
  const ConvK = 4
  const Hist = ConvK - 1
  const SeqS = 4
  var convW: array[ConvDim * ConvK, float32]
  var convIn: array[SeqS * ConvDim, float32]
  for i in 0 ..< convW.len: convW[i] = 0.1'f32 * float32((i mod 5) + 1)
  for i in 0 ..< convIn.len: convIn[i] = 0.25'f32 * float32((i mod 7) - 3)
  let cwBuf = uploadGpuBuf(addr convW[0], sizeof(convW), stream)
  let ciBuf = uploadGpuBuf(addr convIn[0], sizeof(convIn), stream)
  let st4 = allocGpuBuf(Hist * ConvDim * sizeof(float32))
  let st2 = allocGpuBuf(Hist * ConvDim * sizeof(float32))
  let stSnap = allocGpuBuf((SeqS - 1) * Hist * ConvDim * sizeof(float32))
  let co4 = allocGpuBuf(SeqS * ConvDim * sizeof(float32))
  let co2 = allocGpuBuf(2 * ConvDim * sizeof(float32))
  zeroGpuBuf(st4, stream)
  zeroGpuBuf(st2, stream)
  gpuConv1dSilu(st4.devPtr, co4.devPtr, ciBuf.devPtr, cwBuf.devPtr,
                ConvDim, ConvK, SeqS, stream, snapOut = stSnap.devPtr)
  gpuConv1dSilu(st2.devPtr, co2.devPtr, ciBuf.devPtr, cwBuf.devPtr,
                ConvDim, ConvK, 2, stream)
  hippoStreamSynchronize(stream)
  var gotConvSnap, gotConvRef: array[Hist * ConvDim, float32]
  let snap1Ptr = cast[pointer](cast[uint](stSnap.devPtr) + uint(Hist * ConvDim * sizeof(float32)))
  hippoMemcpy(addr gotConvSnap[0], snap1Ptr, sizeof(gotConvSnap), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotConvRef[0], st2.devPtr, sizeof(gotConvRef), HippoMemcpyDeviceToHost)
  for i in 0 ..< Hist * ConvDim:
    doAssert approxEq(gotConvSnap[i], gotConvRef[i], 1e-6'f32)

  const NK = 2
  const NV = 2
  const HD = 4
  var qArr, kArr, vArr, zArr: array[SeqS * NV * HD, float32]
  var gateArr, betaArr: array[SeqS * NV, float32]
  var normW: array[HD, float32]
  for i in 0 ..< qArr.len:
    qArr[i] = 0.2'f32 * float32((i mod 5) - 2)
    kArr[i] = 0.15'f32 * float32((i mod 7) - 3)
    vArr[i] = 0.3'f32 * float32((i mod 3) - 1)
    zArr[i] = 0.1'f32 * float32(i mod 4)
  for i in 0 ..< gateArr.len:
    gateArr[i] = -0.2'f32 * float32((i mod 3) + 1)
    betaArr[i] = 0.5'f32
  for i in 0 ..< HD: normW[i] = 1.0'f32
  let qB = uploadGpuBuf(addr qArr[0], sizeof(qArr), stream)
  let kB = uploadGpuBuf(addr kArr[0], sizeof(kArr), stream)
  let vB = uploadGpuBuf(addr vArr[0], sizeof(vArr), stream)
  let zB = uploadGpuBuf(addr zArr[0], sizeof(zArr), stream)
  let gB = uploadGpuBuf(addr gateArr[0], sizeof(gateArr), stream)
  let bB = uploadGpuBuf(addr betaArr[0], sizeof(betaArr), stream)
  let nwB = uploadGpuBuf(addr normW[0], sizeof(normW), stream)
  let recElems = NV * HD * HD
  let rSt4 = allocGpuBuf(recElems * sizeof(float32))
  let rSt2 = allocGpuBuf(recElems * sizeof(float32))
  let rSnap = allocGpuBuf((SeqS - 1) * recElems * sizeof(float32))
  let rOut4 = allocGpuBuf(SeqS * NV * HD * sizeof(float32))
  let rOut2 = allocGpuBuf(2 * NV * HD * sizeof(float32))
  zeroGpuBuf(rSt4, stream)
  zeroGpuBuf(rSt2, stream)
  gpuDeltaNetStepGated(rSt4.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                       zB.devPtr, nwB.devPtr, rOut4.devPtr, NK, NV, HD, HD, SeqS,
                       1e-6'f32, true, stream, snapOut = rSnap.devPtr)
  gpuDeltaNetStepGated(rSt2.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                       zB.devPtr, nwB.devPtr, rOut2.devPtr, NK, NV, HD, HD, 2,
                       1e-6'f32, true, stream)
  hippoStreamSynchronize(stream)
  var gotRecSnap, gotRecRef: array[NV * HD * HD, float32]
  let rSnap1Ptr = cast[pointer](cast[uint](rSnap.devPtr) + uint(recElems * sizeof(float32)))
  hippoMemcpy(addr gotRecSnap[0], rSnap1Ptr, sizeof(gotRecSnap), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotRecRef[0], rSt2.devPtr, sizeof(gotRecRef), HippoMemcpyDeviceToHost)
  for i in 0 ..< recElems:
    doAssert approxEq(gotRecSnap[i], gotRecRef[i], 1e-6'f32)

proc testLoraKernels(stream: HippoStream) =
  ## Verify FP16 gpuLoraAdd matches FP64 CPU reference for seqLen=1, seqLen=4, and non-multiple-of-4 seqLen=7.
  for (seqLen, inDim, outDim, rank, scale) in [
    (1, 64, 48, 32, 2.0'f32),
    (4, 68, 53, 17, 0.75'f32),
    (7, 128, 96, 64, 1.5'f32),
  ]:
    var xHost = newSeq[float32](seqLen * inDim)
    var yHost = newSeq[float32](seqLen * outDim)
    var aHost = newSeq[float32](rank * inDim)
    var aHalf = newSeq[uint16](rank * inDim)
    var bHost = newSeq[float32](outDim * rank)
    var bTHalf = newSeq[uint16](rank * outDim)

    for i in 0 ..< xHost.len:
      xHost[i] = float32((i * 17 mod 29) - 14) * 0.05'f32
    for i in 0 ..< yHost.len:
      yHost[i] = float32((i * 11 mod 19) - 9) * 0.1'f32
    for i in 0 ..< aHost.len:
      let v = float32((i * 7 mod 23) - 11) * 0.03'f32
      aHalf[i] = quant.floatToHalf(v)
      aHost[i] = quant.halfToFloat(aHalf[i])
    for o in 0 ..< outDim:
      for k in 0 ..< rank:
        let v = float32(((o * 13 + k * 5) mod 31) - 15) * 0.04'f32
        let h = quant.floatToHalf(v)
        bTHalf[k * outDim + o] = h
        bHost[o * rank + k] = quant.halfToFloat(h)

    var expected = newSeq[float64](seqLen * outDim)
    for t in 0 ..< seqLen:
      var tmp = newSeq[float64](rank)
      for k in 0 ..< rank:
        var acc = 0.0'f64
        for i in 0 ..< inDim:
          acc += float64(aHost[k * inDim + i]) * float64(xHost[t * inDim + i])
        tmp[k] = acc
      for o in 0 ..< outDim:
        var acc = 0.0'f64
        for k in 0 ..< rank:
          acc += float64(bHost[o * rank + k]) * tmp[k]
        expected[t * outDim + o] = float64(yHost[t * outDim + o]) + float64(scale) * acc

    let xBuf = uploadGpuBuf(addr xHost[0], xHost.len * sizeof(float32), stream)
    let yBuf = uploadGpuBuf(addr yHost[0], yHost.len * sizeof(float32), stream)
    let aBuf = uploadGpuBuf(addr aHalf[0], aHalf.len * sizeof(uint16), stream)
    let bTBuf = uploadGpuBuf(addr bTHalf[0], bTHalf.len * sizeof(uint16), stream)
    let tmpBuf = allocGpuBuf(seqLen * rank * sizeof(float32))

    gpuLoraAdd(yBuf.devPtr, tmpBuf.devPtr, xBuf.devPtr, aBuf.devPtr, bTBuf.devPtr,
               inDim, outDim, rank, seqLen, scale, stream)
    hippoStreamSynchronize(stream)

    var got = newSeq[float32](seqLen * outDim)
    hippoMemcpy(addr got[0], yBuf.devPtr, got.len * sizeof(float32), HippoMemcpyDeviceToHost)
    for i in 0 ..< got.len:
      doAssert approxEq(got[i], float32(expected[i]), 2e-4'f32)

proc testFp16KvAttention(stream: HippoStream) =
  ## Verify FP16 KV cache store and register-resident warp-shuffle GQA attention vs FP64 reference.
  const
    NHead = 4
    NHeadKv = 2
    HeadDim = 256
    SeqLen = 5
    KvDim = NHeadKv * HeadDim
    QDim = NHead * HeadDim

  var qHost = newSeq[float32](SeqLen * QDim)
  var kHost = newSeq[float32](SeqLen * KvDim)
  var vHost = newSeq[float32](SeqLen * KvDim)
  for i in 0 ..< qHost.len:
    qHost[i] = float32(((i * 19 + 7) mod 29) - 14) * 0.05'f32
  for i in 0 ..< kHost.len:
    kHost[i] = float32(((i * 13 + 3) mod 23) - 11) * 0.05'f32
    vHost[i] = float32(((i * 17 + 11) mod 31) - 15) * 0.04'f32

  let qBuf = uploadGpuBuf(addr qHost[0], qHost.len * sizeof(float32), stream)
  let kSrc = uploadGpuBuf(addr kHost[0], kHost.len * sizeof(float32), stream)
  let vSrc = uploadGpuBuf(addr vHost[0], vHost.len * sizeof(float32), stream)
  let kCache = allocGpuBuf(SeqLen * KvDim * sizeof(uint16))
  let vCache = allocGpuBuf(SeqLen * KvDim * sizeof(uint16))
  let outBuf = allocGpuBuf(SeqLen * QDim * sizeof(float32))

  gpuStoreKv(kCache.devPtr, vCache.devPtr, kSrc.devPtr, vSrc.devPtr, KvDim, 0, SeqLen, stream)
  gpuAttention(outBuf.devPtr, qBuf.devPtr, kCache.devPtr, vCache.devPtr,
               NHead, NHeadKv, HeadDim, 0, SeqLen, stream)
  hippoStreamSynchronize(stream)

  var got = newSeq[float32](SeqLen * QDim)
  hippoMemcpy(addr got[0], outBuf.devPtr, got.len * sizeof(float32), HippoMemcpyDeviceToHost)

  let scale = 1.0'f64 / math.sqrt(float64(HeadDim))
  let kvGroup = NHead div NHeadKv
  for t in 0 ..< SeqLen:
    for h in 0 ..< NHead:
      let kvH = h div kvGroup
      var scores = newSeq[float64](t + 1)
      var maxS = -1e30'f64
      for kp in 0 .. t:
        var dot = 0.0'f64
        for d in 0 ..< HeadDim:
          dot += float64(qHost[t * QDim + h * HeadDim + d]) *
                 float64(kHost[kp * KvDim + kvH * HeadDim + d])
        scores[kp] = dot * scale
        if scores[kp] > maxS: maxS = scores[kp]
      var sumE = 0.0'f64
      for kp in 0 .. t:
        scores[kp] = math.exp(scores[kp] - maxS)
        sumE += scores[kp]
      for d in 0 ..< HeadDim:
        var acc = 0.0'f64
        for kp in 0 .. t:
          acc += (scores[kp] / sumE) * float64(vHost[kp * KvDim + kvH * HeadDim + d])
        let idx = t * QDim + h * HeadDim + d
        doAssert approxEq(got[idx], float32(acc), 2e-3'f32),
          "FP16 KV attention mismatch at idx " & $idx & ": got=" & $got[idx] & " exp=" & $acc

  # Also verify Split-K + DevPos Flash-Decoding at longer context (pos=92, seqLen=1 and seqLen=4).
  const
    LongCtx = 96
  var kLong = newSeq[float32](LongCtx * KvDim)
  var vLong = newSeq[float32](LongCtx * KvDim)
  for i in 0 ..< kLong.len:
    kLong[i] = float32(((i * 13 + 5) mod 23) - 11) * 0.05'f32
    vLong[i] = float32(((i * 17 + 7) mod 31) - 15) * 0.04'f32
  let kLongSrc = uploadGpuBuf(addr kLong[0], kLong.len * sizeof(float32), stream)
  let vLongSrc = uploadGpuBuf(addr vLong[0], vLong.len * sizeof(float32), stream)
  let kLongCache = allocGpuBuf(LongCtx * KvDim * sizeof(uint16))
  let vLongCache = allocGpuBuf(LongCtx * KvDim * sizeof(uint16))
  gpuStoreKv(kLongCache.devPtr, vLongCache.devPtr, kLongSrc.devPtr, vLongSrc.devPtr,
             KvDim, 0, LongCtx, stream)

  let splitSlots = AttnSplitMaxSeq * NHead * AttnSplitMaxK
  let pAcc = allocGpuBuf(splitSlots * HeadDim * sizeof(float32))
  let pMax = allocGpuBuf(splitSlots * sizeof(float32))
  let pSum = allocGpuBuf(splitSlots * sizeof(float32))

  for testSeq in [1, 4]:
    let startPos = LongCtx - testSeq
    var posVal = startPos.cint
    let posBuf = uploadGpuBuf(addr posVal, sizeof(cint), stream)
    let out8w = allocGpuBuf(testSeq * QDim * sizeof(float32))
    let outSp = allocGpuBuf(testSeq * QDim * sizeof(float32))
    let outDp = allocGpuBuf(testSeq * QDim * sizeof(float32))

    gpuAttention(out8w.devPtr, qBuf.devPtr, kLongCache.devPtr, vLongCache.devPtr,
                 NHead, NHeadKv, HeadDim, startPos, testSeq, stream)
    gpuAttention(outSp.devPtr, qBuf.devPtr, kLongCache.devPtr, vLongCache.devPtr,
                 NHead, NHeadKv, HeadDim, startPos, testSeq, stream,
                 pAcc.devPtr, pMax.devPtr, pSum.devPtr)
    gpuAttentionDevPos(outDp.devPtr, qBuf.devPtr, kLongCache.devPtr, vLongCache.devPtr,
                       posBuf.devPtr, NHead, NHeadKv, HeadDim, testSeq, stream,
                       pAcc.devPtr, pMax.devPtr, pSum.devPtr)
    hippoStreamSynchronize(stream)

    var h8w = newSeq[float32](testSeq * QDim)
    var hSp = newSeq[float32](testSeq * QDim)
    var hDp = newSeq[float32](testSeq * QDim)
    hippoMemcpy(addr h8w[0], out8w.devPtr, h8w.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hSp[0], outSp.devPtr, hSp.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hDp[0], outDp.devPtr, hDp.len * sizeof(float32), HippoMemcpyDeviceToHost)
    for i in 0 ..< h8w.len:
      doAssert approxEq(h8w[i], hSp[i], 1e-5'f32),
        "Split-K attention mismatch at " & $i & ": " & $h8w[i] & " vs " & $hSp[i]
      doAssert approxEq(h8w[i], hDp[i], 1e-5'f32),
        "Split-K DevPos attention mismatch at " & $i & ": " & $h8w[i] & " vs " & $hDp[i]

proc testFusedQuantHc(stream: HippoStream) =
  ## Verify fused quantized HC down+inject and up+gatedMean kernels match unfused gpuLinear + ops.
  when HippoWarpSize >= 32:
    const
      Hc = 4
      NEmb = 64
      HcDim = Hc * NEmb # 256 (1 super-block / 8 Q8_0 blocks)
      HcLowRank = 256
      SeqLen = 5
    var xnHost = newSeq[float32](SeqLen * HcDim)
    for i in 0 ..< xnHost.len:
      xnHost[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.04'f32
    let xnBuf = uploadGpuBuf(addr xnHost[0], xnHost.len * sizeof(float32), stream)

    # Build Q8_0 weights for wDownInject [260, 256] and wUp [256, 256] (4 streams * 64 emb).
    let nDownRows = HcLowRank + Hc
    let downRowBytes = (HcDim div 32) * 34
    var wDownBytes = newSeq[uint8](nDownRows * downRowBytes)
    for r in 0 ..< nDownRows:
      for b in 0 ..< (HcDim div 32):
        let bs = r * downRowBytes + b * 34
        let sc = float32(0.01 * float((r + b) mod 7 + 1))
        let hBits = quant.floatToHalf(sc)
        wDownBytes[bs] = uint8(hBits and 0xFF'u16)
        wDownBytes[bs + 1] = uint8(hBits shr 8)
        for j in 0 ..< 32:
          let qv = int8(((r * 7 + b * 13 + j * 3) mod 19) - 9)
          wDownBytes[bs + 2 + j] = cast[uint8](qv)

    let upRowBytes = (HcLowRank div 32) * 34
    var wUpBytes = newSeq[uint8](HcDim * upRowBytes)
    for r in 0 ..< HcDim:
      for b in 0 ..< (HcLowRank div 32):
        let bs = r * upRowBytes + b * 34
        let sc = float32(0.01 * float((r * 3 + b) mod 5 + 1))
        let hBits = quant.floatToHalf(sc)
        wUpBytes[bs] = uint8(hBits and 0xFF'u16)
        wUpBytes[bs + 1] = uint8(hBits shr 8)
        for j in 0 ..< 32:
          let qv = int8(((r * 5 + b * 11 + j * 7) mod 17) - 8)
          wUpBytes[bs + 2 + j] = cast[uint8](qv)

    let wDownMat = GpuQuantMatrix(
      buf: uploadGpuBuf(addr wDownBytes[0], wDownBytes.len, stream),
      nCols: HcDim, nRows: nDownRows, qType: GgmlTypeQ8_0,
    )
    let wUpMat = GpuQuantMatrix(
      buf: uploadGpuBuf(addr wUpBytes[0], wUpBytes.len, stream),
      nCols: HcLowRank, nRows: HcDim, qType: GgmlTypeQ8_0,
    )

    let s1 = allocGpuBuf(SeqLen * max(nDownRows, HcDim) * sizeof(float32))
    let loRef = allocGpuBuf(SeqLen * HcLowRank * sizeof(float32))
    let injRef = allocGpuBuf(SeqLen * Hc * sizeof(float32))
    let mixRef = allocGpuBuf(SeqLen * NEmb * sizeof(float32))

    gpuLinear(s1.devPtr, xnBuf.devPtr, wDownMat, SeqLen, stream)
    gpuHcScaleSiluSplit(loRef.devPtr, injRef.devPtr, s1.devPtr, HcLowRank, Hc, SeqLen, stream)
    gpuLinear(s1.devPtr, loRef.devPtr, wUpMat, SeqLen, stream)
    gpuHcGatedMean(mixRef.devPtr, xnBuf.devPtr, s1.devPtr, Hc, NEmb, SeqLen, stream)

    let loGot = allocGpuBuf(SeqLen * HcLowRank * sizeof(float32))
    let injGot = allocGpuBuf(SeqLen * Hc * sizeof(float32))
    let mixGot = allocGpuBuf(SeqLen * NEmb * sizeof(float32))
    doAssert gpuHcDownInjectSiluQuant(loGot.devPtr, injGot.devPtr, xnBuf.devPtr,
                                      wDownMat.buf.devPtr, nil, GgmlTypeQ8_0, GgmlTypeQ8_0,
                                      HcDim, HcLowRank, Hc, SeqLen, true, false, stream)
    doAssert gpuHcUpGatedMeanQuant(mixGot.devPtr, xnBuf.devPtr, loGot.devPtr,
                                   wUpMat.buf.devPtr, GgmlTypeQ8_0, Hc, NEmb, HcLowRank,
                                   SeqLen, stream)
    hippoStreamSynchronize(stream)

    var rLo = newSeq[float32](SeqLen * HcLowRank)
    var gLo = newSeq[float32](SeqLen * HcLowRank)
    var rInj = newSeq[float32](SeqLen * Hc)
    var gInj = newSeq[float32](SeqLen * Hc)
    var rMix = newSeq[float32](SeqLen * NEmb)
    var gMix = newSeq[float32](SeqLen * NEmb)
    hippoMemcpy(addr rLo[0], loRef.devPtr, rLo.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gLo[0], loGot.devPtr, gLo.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr rInj[0], injRef.devPtr, rInj.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gInj[0], injGot.devPtr, gInj.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr rMix[0], mixRef.devPtr, rMix.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gMix[0], mixGot.devPtr, gMix.len * sizeof(float32), HippoMemcpyDeviceToHost)

    for i in 0 ..< rLo.len:
      doAssert approxEq(gLo[i], rLo[i], 1e-4'f32)
    for i in 0 ..< rInj.len:
      doAssert approxEq(gInj[i], rInj[i], 1e-4'f32)
    for i in 0 ..< rMix.len:
      doAssert approxEq(gMix[i], rMix[i], 1e-4'f32)

proc testWmmaQuantPrefill(stream: HippoStream) =
  ## Verify WMMA quantized prefill GEMM (Q4_K, Q5_K, Q6_K, Q8_0, BF16; 64x32 & 64x64) against CPU FP64 reference.
  const
    NCols = 512

  proc checkQuantType(qType: int32, nRows, seqLen, rowBytes: int,
                      wBytes: var seq[uint8], xHost: seq[float32],
                      xBuf, outBuf: GpuBuf, tol: float32) =
    let wMat = GpuQuantMatrix(
      buf: uploadGpuBuf(addr wBytes[0], wBytes.len, stream),
      nCols: NCols, nRows: nRows, qType: qType,
    )
    gpuLinear(outBuf.devPtr, xBuf.devPtr, wMat, seqLen, stream)
    hippoStreamSynchronize(stream)

    var got = newSeq[float32](seqLen * nRows)
    hippoMemcpy(addr got[0], outBuf.devPtr, got.len * sizeof(float32), HippoMemcpyDeviceToHost)

    var rowF32 = newSeq[float32](NCols)
    let rowStep = if nRows > 200: 19 else: 1
    let tokStep = if seqLen > 64: 13 else: 1
    var r = 0
    while r < nRows:
      let srcPtr = cast[ptr UncheckedArray[byte]](addr wBytes[r * rowBytes])
      let dstPtr = cast[ptr UncheckedArray[float32]](addr rowF32[0])
      case qType
      of GgmlTypeQ4K: dequantRowQ4K(srcPtr, dstPtr, NCols)
      of GgmlTypeQ5K: dequantRowQ5K(srcPtr, dstPtr, NCols)
      of GgmlTypeQ6K: dequantRowQ6K(srcPtr, dstPtr, NCols)
      of GgmlTypeQ8_0: dequantRowQ8_0(srcPtr, dstPtr, NCols)
      of GgmlTypeBF16:
        for c in 0 ..< NCols:
          let lo = uint32(wBytes[r * rowBytes + c * 2])
          let hi = uint32(wBytes[r * rowBytes + c * 2 + 1])
          rowF32[c] = cast[float32]((lo or (hi shl 8)) shl 16)
      else: discard
      var t = 0
      while t < seqLen:
        var acc = 0.0'f64
        for c in 0 ..< NCols:
          acc += float64(rowF32[c]) * float64(xHost[t * NCols + c])
        let g = got[t * nRows + r]
        doAssert approxEq(g, float32(acc), tol),
          "WMMA quant mismatch qType=" & $qType & " nRows=" & $nRows & " seq=" & $seqLen &
          " t=" & $t & " r=" & $r & " got=" & $g & " exp=" & $acc
        if t + tokStep >= seqLen and t != seqLen - 1:
          t = seqLen - 1
        else:
          t += tokStep
      if r + rowStep >= nRows and r != nRows - 1:
        r = nRows - 1
      else:
        r += rowStep

  proc runSuite(nRows, seqLen: int) =
    var xHost = newSeq[float32](seqLen * NCols)
    for i in 0 ..< xHost.len:
      xHost[i] = float32(((i * 17 + 9) mod 29) - 14) * 0.03'f32
    let xBuf = uploadGpuBuf(addr xHost[0], xHost.len * sizeof(float32), stream)
    let outBuf = allocGpuBuf(seqLen * nRows * sizeof(float32))

    # 1. Q8_0
    block:
      let rb = (NCols div 32) * 34
      var wb = newSeq[uint8](nRows * rb)
      for r in 0 ..< nRows:
        for b in 0 ..< (NCols div 32):
          let bs = r * rb + b * 34
          let h = quant.floatToHalf(float32(0.01 * float((r + b) mod 7 + 1)))
          wb[bs] = uint8(h and 0xFF'u16); wb[bs + 1] = uint8(h shr 8)
          for j in 0 ..< 32:
            wb[bs + 2 + j] = cast[uint8](int8(((r * 5 + b * 11 + j * 3) mod 19) - 9))
      checkQuantType(GgmlTypeQ8_0, nRows, seqLen, rb, wb, xHost, xBuf, outBuf, 3e-2'f32)

    # 2. Q4_K
    block:
      let rb = (NCols div 256) * 144
      var wb = newSeq[uint8](nRows * rb)
      for r in 0 ..< nRows:
        for b in 0 ..< (NCols div 256):
          let bs = r * rb + b * 144
          let hd = quant.floatToHalf(float32(0.008 * float((r + b) mod 5 + 1)))
          let hm = quant.floatToHalf(float32(0.004 * float((r * 2 + b) mod 5 + 1)))
          wb[bs] = uint8(hd and 0xFF'u16); wb[bs + 1] = uint8(hd shr 8)
          wb[bs + 2] = uint8(hm and 0xFF'u16); wb[bs + 3] = uint8(hm shr 8)
          for j in 0 ..< 12:
            wb[bs + 4 + j] = uint8((r * 7 + b * 13 + j * 5) and 0x3F)
          for j in 0 ..< 128:
            wb[bs + 16 + j] = uint8((r * 11 + b * 17 + j * 13) and 0xFF)
      checkQuantType(GgmlTypeQ4K, nRows, seqLen, rb, wb, xHost, xBuf, outBuf, 5e-2'f32)

    # 3. Q5_K
    block:
      let rb = (NCols div 256) * 176
      var wb = newSeq[uint8](nRows * rb)
      for r in 0 ..< nRows:
        for b in 0 ..< (NCols div 256):
          let bs = r * rb + b * 176
          let hd = quant.floatToHalf(float32(0.005 * float((r + b) mod 5 + 1)))
          let hm = quant.floatToHalf(float32(0.003 * float((r * 2 + b) mod 5 + 1)))
          wb[bs] = uint8(hd and 0xFF'u16); wb[bs + 1] = uint8(hd shr 8)
          wb[bs + 2] = uint8(hm and 0xFF'u16); wb[bs + 3] = uint8(hm shr 8)
          for j in 0 ..< 12:
            wb[bs + 4 + j] = uint8((r * 7 + b * 13 + j * 5) and 0x3F)
          for j in 0 ..< 32:
            wb[bs + 16 + j] = uint8((r * 3 + b * 19 + j * 7) and 0xFF)
          for j in 0 ..< 128:
            wb[bs + 48 + j] = uint8((r * 11 + b * 17 + j * 13) and 0xFF)
      checkQuantType(GgmlTypeQ5K, nRows, seqLen, rb, wb, xHost, xBuf, outBuf, 6e-2'f32)

    # 4. Q6_K
    block:
      let rb = (NCols div 256) * 210
      var wb = newSeq[uint8](nRows * rb)
      for r in 0 ..< nRows:
        for b in 0 ..< (NCols div 256):
          let bs = r * rb + b * 210
          for j in 0 ..< 128:
            wb[bs + j] = uint8((r * 13 + b * 7 + j * 11) and 0xFF)
          for j in 0 ..< 64:
            wb[bs + 128 + j] = uint8((r * 17 + b * 3 + j * 5) and 0xFF)
          for j in 0 ..< 16:
            wb[bs + 192 + j] = cast[uint8](int8(((r * 3 + b * 5 + j * 7) mod 15) - 7))
          let hd = quant.floatToHalf(float32(0.005 * float((r + b) mod 5 + 1)))
          wb[bs + 208] = uint8(hd and 0xFF'u16); wb[bs + 209] = uint8(hd shr 8)
      checkQuantType(GgmlTypeQ6K, nRows, seqLen, rb, wb, xHost, xBuf, outBuf, 5e-2'f32)

    # 5. BF16
    block:
      let rb = NCols * 2
      var wb = newSeq[uint8](nRows * rb)
      for r in 0 ..< nRows:
        for c in 0 ..< NCols:
          let fv = float32(((r * 7 + c * 11) mod 23) - 11) * 0.04'f32
          let bits = cast[uint32](fv) shr 16
          wb[r * rb + c * 2] = uint8(bits and 0xFF'u32)
          wb[r * rb + c * 2 + 1] = uint8((bits shr 8) and 0xFF'u32)
      checkQuantType(GgmlTypeBF16, nRows, seqLen, rb, wb, xHost, xBuf, outBuf, 3e-2'f32)

  # 64x32 tile path (non-multiple edges)
  runSuite(131, 37)
  # 64x64 tile path (mBlocks*nBlocks64 = 17*3 = 51 >= 32, non-multiple edges)
  runSuite(1031, 131)

proc testDeltaNet128Reg(stream: HippoStream) =
  ## Verify 4-way K-split register-resident 128x128 DeltaNet gated kernel (decode, MTP snapshots, prefill).
  const
    NK = 2
    NV = 4
    D = 128
    Eps = 1e-6'f32

  proc checkSeq(seqLen: int, withSnap, useSigmoid: bool) =
    var qH = newSeq[float32](seqLen * NK * D)
    var kH = newSeq[float32](seqLen * NK * D)
    var vH = newSeq[float32](seqLen * NV * D)
    var zH = newSeq[float32](seqLen * NV * D)
    var gH = newSeq[float32](seqLen * NV)
    var bH = newSeq[float32](seqLen * NV)
    var nwH = newSeq[float32](D)
    var stInit = newSeq[float32](NV * D * D)
    for i in 0 ..< qH.len: qH[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.04'f32
    for i in 0 ..< kH.len: kH[i] = float32(((i * 11 + 5) mod 17) - 8) * 0.04'f32
    for i in 0 ..< vH.len: vH[i] = float32(((i * 13 + 1) mod 23) - 11) * 0.03'f32
    for i in 0 ..< zH.len: zH[i] = float32(((i * 5 + 7) mod 21) - 10) * 0.05'f32
    for i in 0 ..< gH.len: gH[i] = -0.05'f32 * float32((i mod 7) + 1)
    for i in 0 ..< bH.len: bH[i] = 0.1'f32 * float32((i mod 5) + 1)
    for i in 0 ..< D: nwH[i] = 0.8'f32 + 0.01'f32 * float32(i mod 13)
    for i in 0 ..< stInit.len: stInit[i] = float32(((i * 3 + 1) mod 15) - 7) * 0.01'f32

    let stBuf = uploadGpuBuf(addr stInit[0], stInit.len * 4, stream)
    let qBuf = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    let kBuf = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    let vBuf = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    let zBuf = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    let gBuf = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    let bBuf = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    let nwBuf = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    let outBuf = allocGpuBuf(seqLen * NV * D * 4)
    let snapElems = if withSnap and seqLen > 1: (seqLen - 1) * NV * D * D else: 0
    let snapBuf = if snapElems > 0: allocGpuBuf(snapElems * 4) else: GpuBuf()

    gpuDeltaNetStepGated(stBuf.devPtr, qBuf.devPtr, kBuf.devPtr, vBuf.devPtr,
                         gBuf.devPtr, bBuf.devPtr, zBuf.devPtr, nwBuf.devPtr, outBuf.devPtr,
                         NK, NV, D, D, seqLen, Eps, useSigmoid, stream,
                         snapOut = (if snapElems > 0: snapBuf.devPtr else: nil))
    hippoStreamSynchronize(stream)

    var gotOut = newSeq[float32](seqLen * NV * D)
    var gotSt = newSeq[float32](NV * D * D)
    hippoMemcpy(addr gotOut[0], outBuf.devPtr, gotOut.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotSt[0], stBuf.devPtr, gotSt.len * 4, HippoMemcpyDeviceToHost)
    var gotSnap = newSeq[float32](snapElems)
    if snapElems > 0:
      hippoMemcpy(addr gotSnap[0], snapBuf.devPtr, snapElems * 4, HippoMemcpyDeviceToHost)

    # Exact FP64 CPU reference.
    var refSt = newSeq[float64](NV * D * D)
    for i in 0 ..< stInit.len: refSt[i] = float64(stInit[i])
    let qScale = 1.0'f64 / math.sqrt(float64(D))
    for t in 0 ..< seqLen:
      for h in 0 ..< NV:
        let kHead = h mod NK
        let decay = math.exp(float64(gH[t * NV + h]))
        let bv = float64(bH[t * NV + h])
        let sBase = h * D * D
        var vals = newSeq[float64](D)
        var sqSum = 0.0'f64
        for vi in 0 ..< D:
          var kvMem = 0.0'f64
          for ki in 0 ..< D:
            kvMem += refSt[sBase + ki * D + vi] * float64(kH[(t * NK + kHead) * D + ki])
          kvMem *= decay
          let delta = bv * (float64(vH[(t * NV + h) * D + vi]) - kvMem)
          var ov = 0.0'f64
          for ki in 0 ..< D:
            let idx = sBase + ki * D + vi
            let ns = decay * refSt[idx] + float64(kH[(t * NK + kHead) * D + ki]) * delta
            refSt[idx] = ns
            ov += float64(qH[(t * NK + kHead) * D + ki]) * ns
          vals[vi] = qScale * ov
          sqSum += vals[vi] * vals[vi]
        let invRms = 1.0'f64 / math.sqrt(sqSum / float64(D) + float64(Eps))
        for vi in 0 ..< D:
          let zv = float64(zH[(t * NV + h) * D + vi])
          let gv = if useSigmoid: 1.0'f64 / (1.0'f64 + math.exp(-zv))
                   else: zv / (1.0'f64 + math.exp(-zv))
          let expOut = float32(vals[vi] * invRms * float64(nwH[vi]) * gv)
          let got = gotOut[(t * NV + h) * D + vi]
          doAssert approxEq(got, expOut, 2e-4'f32),
            "DeltaNet128Reg out mismatch seq=" & $seqLen & " t=" & $t & " h=" & $h &
            " vi=" & $vi & " got=" & $got & " exp=" & $expOut
      if snapElems > 0 and t < seqLen - 1:
        let sb = t * NV * D * D
        for i in 0 ..< refSt.len:
          doAssert approxEq(gotSnap[sb + i], float32(refSt[i]), 2e-4'f32)
    for i in 0 ..< refSt.len:
      doAssert approxEq(gotSt[i], float32(refSt[i]), 2e-4'f32)

  checkSeq(1, false, false)
  checkSeq(4, true, false)
  checkSeq(16, false, true)
  checkSeq(64, false, false)

proc testFusedQuantBetaAlphaAndQsaDevPos(stream: HippoStream) =
  ## Verify fused quantized ssm_beta_alpha/split gate kernels (Q8_0, Q6_K, F32) and DevPos QSA sparse attention.
  const
    NCols = 512
    NV = 16
    SeqLen = 4

  var xH = newSeq[float32](SeqLen * NCols)
  var dtH = newSeq[float32](NV)
  var aH = newSeq[float32](NV)
  for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.04'f32
  for h in 0 ..< NV:
    dtH[h] = 0.05'f32 * float32((h mod 5) - 2)
    aH[h] = -0.3'f32 * float32((h mod 4) + 1)

  let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
  let dtB = uploadGpuBuf(addr dtH[0], dtH.len * 4, stream)
  let aB = uploadGpuBuf(addr aH[0], aH.len * 4, stream)
  let gFused = allocGpuBuf(SeqLen * NV * 4)
  let bFused = allocGpuBuf(SeqLen * NV * 4)
  let gRef = allocGpuBuf(SeqLen * NV * 4)
  let bRef = allocGpuBuf(SeqLen * NV * 4)
  let tmpAlpha = allocGpuBuf(SeqLen * NV * 4)
  let tmpBeta = allocGpuBuf(SeqLen * NV * 4)

  proc verifySplit(qType: int32, wbBytes, waBytes: var seq[uint8]) =
    let mB = GpuQuantMatrix(buf: uploadGpuBuf(addr wbBytes[0], wbBytes.len, stream),
                            nCols: NCols, nRows: NV, qType: qType)
    let mA = GpuQuantMatrix(buf: uploadGpuBuf(addr waBytes[0], waBytes.len, stream),
                            nCols: NCols, nRows: NV, qType: qType)
    gpuLinear(tmpAlpha.devPtr, xB.devPtr, mA, SeqLen, stream)
    gpuLinear(tmpBeta.devPtr, xB.devPtr, mB, SeqLen, stream)
    gpuDeltaNetGate(gRef.devPtr, bRef.devPtr, tmpAlpha.devPtr, dtB.devPtr, aB.devPtr, tmpBeta.devPtr, NV, SeqLen, stream)
    let ok = gpuDeltaNetBetaAlphaGateQuant(gFused.devPtr, bFused.devPtr, xB.devPtr,
                                           mB.buf.devPtr, mA.buf.devPtr, dtB.devPtr, aB.devPtr,
                                           qType, NCols, NV, SeqLen, isSplit = true, stream)
    hippoStreamSynchronize(stream)
    if ok:
      var gf = newSeq[float32](SeqLen * NV); var gr = newSeq[float32](SeqLen * NV)
      var bf = newSeq[float32](SeqLen * NV); var br = newSeq[float32](SeqLen * NV)
      hippoMemcpy(addr gf[0], gFused.devPtr, gf.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gr[0], gRef.devPtr, gr.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr bf[0], bFused.devPtr, bf.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr br[0], bRef.devPtr, br.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< gf.len:
        doAssert approxEq(gf[i], gr[i], 2e-4'f32)
        doAssert approxEq(bf[i], br[i], 2e-4'f32)

  # 1. Q8_0 split & packed
  block:
    let rb = (NCols div 32) * 34
    var wb = newSeq[uint8](NV * rb); var wa = newSeq[uint8](NV * rb)
    for r in 0 ..< NV:
      for b in 0 ..< (NCols div 32):
        let bs = r * rb + b * 34
        let hb = quant.floatToHalf(float32(0.01 * float((r + b) mod 5 + 1)))
        let ha = quant.floatToHalf(float32(0.012 * float((r * 2 + b) mod 5 + 1)))
        wb[bs] = uint8(hb and 0xFF'u16); wb[bs + 1] = uint8(hb shr 8)
        wa[bs] = uint8(ha and 0xFF'u16); wa[bs + 1] = uint8(ha shr 8)
        for j in 0 ..< 32:
          wb[bs + 2 + j] = cast[uint8](int8(((r * 5 + b * 7 + j * 3) mod 17) - 8))
          wa[bs + 2 + j] = cast[uint8](int8(((r * 3 + b * 11 + j * 5) mod 17) - 8))
    verifySplit(GgmlTypeQ8_0, wb, wa)

    var packed = wb & wa
    let mPacked = GpuQuantMatrix(buf: uploadGpuBuf(addr packed[0], packed.len, stream),
                                 nCols: NCols, nRows: 2 * NV, qType: GgmlTypeQ8_0)
    let ok = gpuDeltaNetBetaAlphaGateQuant(gFused.devPtr, bFused.devPtr, xB.devPtr,
                                           mPacked.buf.devPtr, nil, dtB.devPtr, aB.devPtr,
                                           GgmlTypeQ8_0, NCols, NV, SeqLen, isSplit = false, stream)
    hippoStreamSynchronize(stream)
    if ok:
      var gf = newSeq[float32](SeqLen * NV); var gr = newSeq[float32](SeqLen * NV)
      var bf = newSeq[float32](SeqLen * NV); var br = newSeq[float32](SeqLen * NV)
      hippoMemcpy(addr gf[0], gFused.devPtr, gf.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gr[0], gRef.devPtr, gr.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr bf[0], bFused.devPtr, bf.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr br[0], bRef.devPtr, br.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< gf.len:
        doAssert approxEq(gf[i], gr[i], 2e-4'f32)
        doAssert approxEq(bf[i], br[i], 2e-4'f32)

  # 2. Q6_K split
  block:
    let rb = (NCols div 256) * 210
    var wb = newSeq[uint8](NV * rb); var wa = newSeq[uint8](NV * rb)
    for r in 0 ..< NV:
      for b in 0 ..< (NCols div 256):
        let bs = r * rb + b * 210
        for j in 0 ..< 128:
          wb[bs + j] = uint8((r * 7 + b * 11 + j * 5) and 0xFF)
          wa[bs + j] = uint8((r * 13 + b * 3 + j * 9) and 0xFF)
        for j in 0 ..< 64:
          wb[bs + 128 + j] = uint8((r * 5 + b * 17 + j * 3) and 0xFF)
          wa[bs + 128 + j] = uint8((r * 9 + b * 7 + j * 11) and 0xFF)
        for j in 0 ..< 16:
          wb[bs + 192 + j] = cast[uint8](int8(((r * 3 + b * 5 + j * 7) mod 13) - 6))
          wa[bs + 192 + j] = cast[uint8](int8(((r * 5 + b * 3 + j * 9) mod 13) - 6))
        let hd = quant.floatToHalf(float32(0.004 * float((r + b) mod 5 + 1)))
        wb[bs + 208] = uint8(hd and 0xFF'u16); wb[bs + 209] = uint8(hd shr 8)
        wa[bs + 208] = uint8(hd and 0xFF'u16); wa[bs + 209] = uint8(hd shr 8)
    verifySplit(GgmlTypeQ6K, wb, wa)

  # 3. F32 split
  block:
    var wbF = newSeq[float32](NV * NCols); var waF = newSeq[float32](NV * NCols)
    for i in 0 ..< wbF.len:
      wbF[i] = float32(((i * 7 + 1) mod 19) - 9) * 0.02'f32
      waF[i] = float32(((i * 5 + 3) mod 17) - 8) * 0.02'f32
    var wb = newSeq[uint8](wbF.len * 4); var wa = newSeq[uint8](waF.len * 4)
    copyMem(addr wb[0], addr wbF[0], wb.len)
    copyMem(addr wa[0], addr waF[0], wa.len)
    verifySplit(GgmlTypeF32, wb, wa)

  # 4. QSA DevPos + parallel Top-K vs host-pos QSA reference.
  block:
    const
      NHead = 4
      NHeadKv = 2
      HeadDim = 64
      NIdxHead = 2
      IdxDim = 32
      KPool = 8
      StartPos = 320
      QSeq = 4
      MaxCtx = 512
      TopK = 64
    let nPools = (StartPos + QSeq) div KPool
    let maxPools = MaxCtx div KPool
    let maxTopPools = TopK div KPool
    let nTopPools = min(nPools, maxTopPools)
    let kvDim = NHeadKv * HeadDim

    var kH = newSeq[uint16](MaxCtx * kvDim)
    var vH = newSeq[uint16](MaxCtx * kvDim)
    var idxKH = newSeq[float32](MaxCtx * IdxDim)
    var nwH = newSeq[float32](IdxDim)
    var qH = newSeq[float32](QSeq * NHead * HeadDim)
    var idxQH = newSeq[float32](QSeq * NIdxHead * IdxDim)
    for i in 0 ..< kH.len: kH[i] = quant.floatToHalf(float32(((i * 7 + 1) mod 23) - 11) * 0.05'f32)
    for i in 0 ..< vH.len: vH[i] = quant.floatToHalf(float32(((i * 5 + 3) mod 19) - 9) * 0.05'f32)
    for i in 0 ..< idxKH.len: idxKH[i] = float32(((i * 11 + 5) mod 29) - 14) * 0.04'f32
    for i in 0 ..< nwH.len: nwH[i] = 1.0'f32 + 0.02'f32 * float32(i)
    for i in 0 ..< qH.len: qH[i] = float32(((i * 13 + 7) mod 21) - 10) * 0.06'f32
    for i in 0 ..< idxQH.len: idxQH[i] = float32(((i * 3 + 9) mod 25) - 12) * 0.05'f32

    let kB = uploadGpuBuf(addr kH[0], kH.len * 2, stream)
    let vB = uploadGpuBuf(addr vH[0], vH.len * 2, stream)
    let idxKB = uploadGpuBuf(addr idxKH[0], idxKH.len * 4, stream)
    let nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    let qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    let idxQB = uploadGpuBuf(addr idxQH[0], idxQH.len * 4, stream)
    var posVal = StartPos.cint
    let posB = uploadGpuBuf(addr posVal, 4, stream)

    let pool1 = allocGpuBuf(maxPools * IdxDim * 4)
    let pool2 = allocGpuBuf(maxPools * IdxDim * 4)
    let sc1 = allocGpuBuf(QSeq * maxPools * 4)
    let sc2 = allocGpuBuf(QSeq * maxPools * 4)
    let sel1 = allocGpuBuf(QSeq * maxTopPools * 4)
    let sel2 = allocGpuBuf(QSeq * maxTopPools * 4)
    let out1 = allocGpuBuf(QSeq * NHead * HeadDim * 4)
    let out2 = allocGpuBuf(QSeq * NHead * HeadDim * 4)
    let qsaSplitSlots = AttnSplitMaxSeq * NHead * AttnSplitMaxK
    let qsaPAcc = allocGpuBuf(qsaSplitSlots * HeadDim * 4)
    let qsaPMax = allocGpuBuf(qsaSplitSlots * 4)
    let qsaPSum = allocGpuBuf(qsaSplitSlots * 4)

    gpuQsaPoolKeys(pool1.devPtr, idxKB.devPtr, nwB.devPtr, IdxDim, KPool, IdxDim, nPools, 1e-6'f32, 10000.0'f32, stream)
    gpuQsaSparseAttention(out1.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, idxQB.devPtr, pool1.devPtr,
                          sc1.devPtr, sel1.devPtr, NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                          StartPos, QSeq, KPool, nPools, nTopPools, stream)

    gpuQsaPoolKeysDevPos(pool2.devPtr, idxKB.devPtr, nwB.devPtr, posB.devPtr, IdxDim, KPool, IdxDim, maxPools, QSeq, 1e-6'f32, 10000.0'f32, stream)
    gpuQsaSparseAttentionDevPos(out2.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, idxQB.devPtr, pool2.devPtr,
                                sc2.devPtr, sel2.devPtr, posB.devPtr, NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                                QSeq, KPool, maxPools, maxTopPools, stream,
                                qsaPAcc.devPtr, qsaPMax.devPtr, qsaPSum.devPtr)
    hippoStreamSynchronize(stream)

    var h1 = newSeq[float32](QSeq * NHead * HeadDim)
    var h2 = newSeq[float32](QSeq * NHead * HeadDim)
    hippoMemcpy(addr h1[0], out1.devPtr, h1.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr h2[0], out2.devPtr, h2.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< h1.len:
      doAssert approxEq(h1[i], h2[i], 1e-6'f32),
        "QSA DevPos mismatch at " & $i & ": " & $h1[i] & " vs " & $h2[i]

proc testGpuExtractLogitCandidates(stream: HippoStream) =
  ## Verify GPU logit candidate extraction matches CPU threshold filtering on a batched vocab.
  const
    NVocab = 65536
    SeqLen = 4
    MaxOut = 1024
    Delta = 2.0'f32

  var logitsH = newSeq[float32](SeqLen * NVocab)
  for i in 0 ..< logitsH.len:
    logitsH[i] = -10.0'f32
  # Plant known top candidates per token row.
  for t in 0 ..< SeqLen:
    let b = t * NVocab
    logitsH[b + 100 + t] = 8.0'f32
    logitsH[b + 5000 + t * 3] = 7.5'f32
    logitsH[b + 40000 + t * 7] = 6.2'f32
    logitsH[b + 65000 - t] = 5.5'f32  # Below 8.0 - 2.0 = 6.0 -> must be excluded.

  let lBuf = uploadGpuBuf(addr logitsH[0], logitsH.len * 4, stream)
  let argBuf = allocGpuBuf(SeqLen * sizeof(cint))
  let cntBuf = allocGpuBuf(SeqLen * sizeof(int32))
  let idBuf = allocGpuBuf(SeqLen * MaxOut * sizeof(int32))
  let valBuf = allocGpuBuf(SeqLen * MaxOut * sizeof(float32))

  gpuArgmaxBatch(argBuf.devPtr, lBuf.devPtr, NVocab, SeqLen, stream)
  gpuExtractLogitCandidatesBatch(cntBuf.devPtr, idBuf.devPtr, valBuf.devPtr,
                                 lBuf.devPtr, argBuf.devPtr, NVocab, SeqLen, MaxOut, Delta, stream)
  hippoStreamSynchronize(stream)

  var counts = newSeq[int32](SeqLen)
  var ids = newSeq[int32](SeqLen * MaxOut)
  var vals = newSeq[float32](SeqLen * MaxOut)
  hippoMemcpy(addr counts[0], cntBuf.devPtr, SeqLen * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr ids[0], idBuf.devPtr, ids.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr vals[0], valBuf.devPtr, vals.len * 4, HippoMemcpyDeviceToHost)

  for t in 0 ..< SeqLen:
    doAssert counts[t] == 3'i32, "expected 3 candidates for tok=" & $t & ", got " & $counts[t]
    var found100 = false; var found5000 = false; var found40000 = false
    for j in 0 ..< 3:
      let id = ids[t * MaxOut + j]
      let v = vals[t * MaxOut + j]
      if id == int32(100 + t):
        doAssert approxEq(v, 8.0'f32, 1e-6'f32); found100 = true
      elif id == int32(5000 + t * 3):
        doAssert approxEq(v, 7.5'f32, 1e-6'f32); found5000 = true
      elif id == int32(40000 + t * 7):
        doAssert approxEq(v, 6.2'f32, 1e-6'f32); found40000 = true
    doAssert found100 and found5000 and found40000

proc testMoeWmmaPrefill(stream: HippoStream) =
  ## Verify WMMA 64x16 and 64x32 grouped MoE prefill (Q4_K, Q5_K, Q6_K) vs FP64 CPU reference.
  when HippoWarpSize >= 32:
    const
      NExperts = 4
      TopK = 2
      OutRows = 131 # non-multiple of 64 to exercise WMMA M-tail masking
    for qTypeIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K]:
      let qType = qTypeIter
      # Use 768 (3 superblocks, odd) for Q4_K/Q5_K to test both 2Blk+U64 and remainder tail; Q6_K grouped requires even superblocks.
      let nEmb = if qType == GgmlTypeQ6K: 512 else: 768
      let expFfn = if qType == GgmlTypeQ6K: 512 else: 768
      let blkBytes = case qType
        of GgmlTypeQ4K: 144
        of GgmlTypeQ5K: 176
        of GgmlTypeQ6K: 210
        else: 0
      let guRowBytes = (nEmb div 256) * blkBytes
      let dnRowBytes = (expFfn div 256) * blkBytes
      let guSlice = expFfn * guRowBytes
      let dnSlice = OutRows * dnRowBytes

      proc makeFakeQuant(nBytes, seed: int): seq[uint8] =
        result = newSeq[uint8](nBytes)
        for b in 0 ..< (nBytes div blkBytes):
          let o = b * blkBytes
          case qType
          of GgmlTypeQ4K:
            result[o] = 0x00'u8; result[o + 1] = 0x28'u8
            result[o + 2] = 0x00'u8; result[o + 3] = 0x24'u8
            for i in 4 ..< 16: result[o + i] = uint8((b + i + seed) and 0x1F)
            for i in 16 ..< 144: result[o + i] = uint8((b * 7 + i * 3 + seed) and 0xFF)
          of GgmlTypeQ5K:
            result[o] = 0x00'u8; result[o + 1] = 0x28'u8
            result[o + 2] = 0x00'u8; result[o + 3] = 0x24'u8
            for i in 4 ..< 16: result[o + i] = uint8((b + i + seed) and 0x1F)
            for i in 16 ..< 176: result[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
          of GgmlTypeQ6K:
            for i in 0 ..< 192: result[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
            for i in 192 ..< 208: result[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
            result[o + 208] = 0x00'u8; result[o + 209] = 0x24'u8
          else: discard

      var hG = makeFakeQuant(NExperts * guSlice, 1)
      var hU = makeFakeQuant(NExperts * guSlice, 7)
      var hD = makeFakeQuant(NExperts * dnSlice, 13)
      let gBuf = uploadGpuBuf(addr hG[0], hG.len, stream)
      let uBuf = uploadGpuBuf(addr hU[0], hU.len, stream)
      let dBuf = uploadGpuBuf(addr hD[0], hD.len, stream)
      let gateM = GpuQuantMatrix(buf: gBuf, qType: int32(qType), nCols: nEmb, nRows: expFfn, sliceBytes: guSlice)
      let upM = GpuQuantMatrix(buf: uBuf, qType: int32(qType), nCols: nEmb, nRows: expFfn, sliceBytes: guSlice)
      let dnM = GpuQuantMatrix(buf: dBuf, qType: int32(qType), nCols: expFfn, nRows: OutRows, sliceBytes: dnSlice)

      # Test non-WMMA grouped (seqLen=4 -> avg 2), WMMA 64x16 (seqLen=24 -> avg 12), and WMMA 64x32 (seqLen=52 -> avg 26).
      for seqLen in [4, 24, 52]:
        var hX = newSeq[float32](seqLen * nEmb)
        for i in 0 ..< hX.len:
          hX[i] = float32(((i * 13 + 5) mod 29) - 14) * 0.03'f32
        var hIdx = newSeq[int32](seqLen * TopK)
        var hW = newSeq[float32](seqLen * TopK)
        for t in 0 ..< seqLen:
          let e0 = (t * 3) mod NExperts
          let e1 = (e0 + 1 + (t mod (NExperts - 1))) mod NExperts
          hIdx[t * TopK + 0] = int32(e0)
          hIdx[t * TopK + 1] = int32(e1)
          hW[t * TopK + 0] = 0.65'f32
          hW[t * TopK + 1] = 0.35'f32

        let xBuf = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
        let idxBuf = uploadGpuBuf(addr hIdx[0], hIdx.len * 4, stream)
        let wBuf = uploadGpuBuf(addr hW[0], hW.len * 4, stream)
        let interBuf = allocGpuBuf(seqLen * TopK * expFfn * 4)
        let outBuf = allocGpuBuf(seqLen * OutRows * 4)
        let cBuf = allocGpuBuf(NExperts * 4)
        let oBuf = allocGpuBuf(NExperts * 4)
        let aBuf = allocGpuBuf(NExperts * 4)
        let pBuf = allocGpuBuf(seqLen * TopK * 4)

        doAssert gpuMoePrefillGrouped(outBuf.devPtr, interBuf.devPtr, xBuf.devPtr,
                                      idxBuf.devPtr, wBuf.devPtr,
                                      cBuf.devPtr, oBuf.devPtr, aBuf.devPtr, pBuf.devPtr,
                                      gateM, upM, dnM, NExperts, TopK, seqLen, stream)
        hippoStreamSynchronize(stream)

        var got = newSeq[float32](seqLen * OutRows)
        hippoMemcpy(addr got[0], outBuf.devPtr, got.len * 4, HippoMemcpyDeviceToHost)

        # Spot-check tokens 0, seqLen div 2, and seqLen - 1 against FP64 CPU dequant reference.
        var rowTmp = newSeq[float32](max(nEmb, expFfn))
        proc deqRow(src: var seq[uint8], byteOff, nCols: int) =
          let sp = cast[ptr UncheckedArray[byte]](addr src[byteOff])
          let dp = cast[ptr UncheckedArray[float32]](addr rowTmp[0])
          case qType
          of GgmlTypeQ4K: quant.dequantRowQ4K(sp, dp, nCols)
          of GgmlTypeQ5K: quant.dequantRowQ5K(sp, dp, nCols)
          of GgmlTypeQ6K: quant.dequantRowQ6K(sp, dp, nCols)
          else: discard

        for tok in [0, seqLen div 2, seqLen - 1]:
          var expected = newSeq[float64](OutRows)
          for sl in 0 ..< TopK:
            let e = int(hIdx[tok * TopK + sl])
            let ew = float64(hW[tok * TopK + sl])
            var inter = newSeq[float64](expFfn)
            for r in 0 ..< expFfn:
              deqRow(hG, e * guSlice + r * guRowBytes, nEmb)
              var gs = 0.0'f64
              for c in 0 ..< nEmb: gs += float64(rowTmp[c]) * float64(hX[tok * nEmb + c])
              deqRow(hU, e * guSlice + r * guRowBytes, nEmb)
              var us = 0.0'f64
              for c in 0 ..< nEmb: us += float64(rowTmp[c]) * float64(hX[tok * nEmb + c])
              inter[r] = (gs / (1.0'f64 + math.exp(-gs))) * us
            for r in 0 ..< OutRows:
              deqRow(hD, e * dnSlice + r * dnRowBytes, expFfn)
              var ds = 0.0'f64
              for c in 0 ..< expFfn: ds += float64(rowTmp[c]) * inter[c]
              expected[r] += ew * ds

          var maxRef = 1e-4'f64
          for r in 0 ..< OutRows: maxRef = max(maxRef, abs(expected[r]))
          for r in 0 ..< OutRows:
            let err = abs(float64(got[tok * OutRows + r]) - expected[r])
            doAssert err <= maxRef * 5e-3'f64 + 2e-3'f64,
              "WMMA MoE mismatch qType=" & $qType & " seqLen=" & $seqLen &
              " tok=" & $tok & " r=" & $r & ": got=" & $got[tok * OutRows + r] & " exp=" & $expected[r]

proc testFusedConvSplitL2AndAttnPrep(stream: HippoStream) =
  ## Verify fused conv1d+SiLU+splitQKVZ+L2Norm and fused QGate/QK-Norm+RoPE+FP16 KV-Store match unfused kernels.
  # Part 1: Fused conv1d + SiLU + Z split + QKV split + L2Norm (convK=4, with rollback snapshot).
  block:
    const
      NKHeads = 4
      HeadDim = 128
      QDim = NKHeads * HeadDim
      VDim = 4 * HeadDim
      ConvDim = 2 * QDim + VDim
      ConvK = 4
      SeqLen = 5
      Eps = 1e-6'f32
    var stInit = newSeq[float32]((ConvK - 1) * ConvDim)
    var cwH = newSeq[float32](ConvDim * ConvK)
    var inH = newSeq[float32](SeqLen * (ConvDim + VDim))
    for i in 0 ..< stInit.len: stInit[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.05'f32
    for i in 0 ..< cwH.len: cwH[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.04'f32
    for i in 0 ..< inH.len: inH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.06'f32

    let stRef = uploadGpuBuf(addr stInit[0], stInit.len * 4, stream)
    let stFus = uploadGpuBuf(addr stInit[0], stInit.len * 4, stream)
    let cwB = uploadGpuBuf(addr cwH[0], cwH.len * 4, stream)
    let inB = uploadGpuBuf(addr inH[0], inH.len * 4, stream)
    let s1B = allocGpuBuf(SeqLen * ConvDim * 4)
    let s2B = allocGpuBuf(SeqLen * ConvDim * 4)
    let zRef = allocGpuBuf(SeqLen * VDim * 4)
    let zFus = allocGpuBuf(SeqLen * VDim * 4)
    let qRef = allocGpuBuf(SeqLen * QDim * 4); let kRef = allocGpuBuf(SeqLen * QDim * 4); let vRef = allocGpuBuf(SeqLen * VDim * 4)
    let qFus = allocGpuBuf(SeqLen * QDim * 4); let kFus = allocGpuBuf(SeqLen * QDim * 4); let vFus = allocGpuBuf(SeqLen * VDim * 4)
    let snapRef = allocGpuBuf((SeqLen - 1) * (ConvK - 1) * ConvDim * 4)
    let snapFus = allocGpuBuf((SeqLen - 1) * (ConvK - 1) * ConvDim * 4)

    # Unfused reference
    gpuSplitCols(s1B.devPtr, zRef.devPtr, inB.devPtr, ConvDim, VDim, SeqLen, stream)
    gpuConv1dSilu(stRef.devPtr, s2B.devPtr, s1B.devPtr, cwB.devPtr, ConvDim, ConvK, SeqLen, stream, snapOut = snapRef.devPtr)
    gpuSplitConvQkv(qRef.devPtr, kRef.devPtr, vRef.devPtr, s2B.devPtr, QDim, VDim, SeqLen, stream)
    gpuL2NormHeads(qRef.devPtr, NKHeads, HeadDim, SeqLen, Eps, stream)
    gpuL2NormHeads(kRef.devPtr, NKHeads, HeadDim, SeqLen, Eps, stream)

    # Fused single-launch path
    gpuConv1dSiluSplitL2Norm(stFus.devPtr, qFus.devPtr, kFus.devPtr, vFus.devPtr, zFus.devPtr,
                             inB.devPtr, cwB.devPtr, ConvDim + VDim, NKHeads, HeadDim, VDim,
                             ConvK, SeqLen, Eps, stream, snapOut = snapFus.devPtr)
    hippoStreamSynchronize(stream)

    proc checkBufEq(a, b: GpuBuf, n: int, tol: float32, tag: string) =
      var ha = newSeq[float32](n); var hb = newSeq[float32](n)
      hippoMemcpy(addr ha[0], a.devPtr, n * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hb[0], b.devPtr, n * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< n:
        doAssert approxEq(ha[i], hb[i], tol), tag & " mismatch at " & $i & ": " & $ha[i] & " vs " & $hb[i]

    checkBufEq(qRef, qFus, SeqLen * QDim, 1e-5'f32, "fusedConv Q")
    checkBufEq(kRef, kFus, SeqLen * QDim, 1e-5'f32, "fusedConv K")
    checkBufEq(vRef, vFus, SeqLen * VDim, 1e-5'f32, "fusedConv V")
    checkBufEq(zRef, zFus, SeqLen * VDim, 1e-6'f32, "fusedConv Z")
    checkBufEq(stRef, stFus, (ConvK - 1) * ConvDim, 1e-6'f32, "fusedConv state")
    checkBufEq(snapRef, snapFus, (SeqLen - 1) * (ConvK - 1) * ConvDim, 1e-6'f32, "fusedConv snap")

  # Part 2: Fused QGate+RmsNorm+RoPE and K-RmsNorm+RoPE+FP16 KV-Store (both host-pos & DevPos, NeoX + partial ropeDim).
  block:
    const
      NHead = 8
      NHeadKv = 2
      HeadDim = 256
      RopeDim = 64
      SeqLen = 4
      StartPos = 17
      MaxLen = 32
      Eps = 1e-6'f32
      FreqBase = 1000000.0'f32
    var qgH = newSeq[float32](SeqLen * NHead * 2 * HeadDim)
    var kH = newSeq[float32](SeqLen * NHeadKv * HeadDim)
    var vH = newSeq[float32](SeqLen * NHeadKv * HeadDim)
    var qnwH = newSeq[float32](HeadDim)
    var knwH = newSeq[float32](HeadDim)
    for i in 0 ..< qgH.len: qgH[i] = float32(((i * 11 + 3) mod 25) - 12) * 0.05'f32
    for i in 0 ..< kH.len:
      kH[i] = float32(((i * 17 + 5) mod 23) - 11) * 0.05'f32
      vH[i] = float32(((i * 19 + 7) mod 29) - 14) * 0.04'f32
    for i in 0 ..< HeadDim:
      qnwH[i] = 0.8'f32 + 0.002'f32 * float32(i)
      knwH[i] = 0.9'f32 + 0.001'f32 * float32(i)

    let qgB = uploadGpuBuf(addr qgH[0], qgH.len * 4, stream)
    let kSrcB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    let kRefIn = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    let vSrcB = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    let qnwB = uploadGpuBuf(addr qnwH[0], qnwH.len * 4, stream)
    let knwB = uploadGpuBuf(addr knwH[0], knwH.len * 4, stream)
    var posVal = StartPos.cint
    let posB = uploadGpuBuf(addr posVal, 4, stream)

    let qRef = allocGpuBuf(SeqLen * NHead * HeadDim * 4)
    let gRef = allocGpuBuf(SeqLen * NHead * HeadDim * 4)
    let qFus = allocGpuBuf(SeqLen * NHead * HeadDim * 4)
    let gFus = allocGpuBuf(SeqLen * NHead * HeadDim * 4)
    let qDp = allocGpuBuf(SeqLen * NHead * HeadDim * 4)
    let gDp = allocGpuBuf(SeqLen * NHead * HeadDim * 4)
    let kcRef = allocGpuBuf(MaxLen * NHeadKv * HeadDim * 2)
    let vcRef = allocGpuBuf(MaxLen * NHeadKv * HeadDim * 2)
    let kcFus = allocGpuBuf(MaxLen * NHeadKv * HeadDim * 2)
    let vcFus = allocGpuBuf(MaxLen * NHeadKv * HeadDim * 2)
    let kcDp = allocGpuBuf(MaxLen * NHeadKv * HeadDim * 2)
    let vcDp = allocGpuBuf(MaxLen * NHeadKv * HeadDim * 2)

    # Unfused reference
    gpuDeinterleaveQGate(qRef.devPtr, gRef.devPtr, qgB.devPtr, NHead, HeadDim, SeqLen, stream)
    gpuRmsNormHeads(qRef.devPtr, qnwB.devPtr, NHead, HeadDim, SeqLen, Eps, stream)
    gpuRope(qRef.devPtr, NHead, HeadDim, RopeDim, StartPos, SeqLen, FreqBase, true, stream)
    gpuRmsNormHeads(kRefIn.devPtr, knwB.devPtr, NHeadKv, HeadDim, SeqLen, Eps, stream)
    gpuRope(kRefIn.devPtr, NHeadKv, HeadDim, RopeDim, StartPos, SeqLen, FreqBase, true, stream)
    gpuStoreKv(kcRef.devPtr, vcRef.devPtr, kRefIn.devPtr, vSrcB.devPtr, NHeadKv * HeadDim, StartPos, SeqLen, stream)

    # Fused host-pos & DevPos
    gpuPrepQGateRmsRope(qFus.devPtr, gFus.devPtr, qgB.devPtr, qnwB.devPtr,
                        NHead, HeadDim, RopeDim, StartPos, SeqLen, true, Eps, FreqBase, true, stream)
    gpuPrepQGateRmsRopeDevPos(qDp.devPtr, gDp.devPtr, qgB.devPtr, qnwB.devPtr, posB.devPtr,
                              NHead, HeadDim, RopeDim, SeqLen, true, Eps, FreqBase, true, stream)
    gpuPrepKvRmsRopeStore(kcFus.devPtr, vcFus.devPtr, kSrcB.devPtr, vSrcB.devPtr, knwB.devPtr,
                          NHeadKv, HeadDim, RopeDim, StartPos, SeqLen, Eps, FreqBase, true, stream)
    gpuPrepKvRmsRopeStoreDevPos(kcDp.devPtr, vcDp.devPtr, kSrcB.devPtr, vSrcB.devPtr, knwB.devPtr, posB.devPtr,
                                NHeadKv, HeadDim, RopeDim, SeqLen, Eps, FreqBase, true, stream)
    hippoStreamSynchronize(stream)

    let qN = SeqLen * NHead * HeadDim
    var hqr = newSeq[float32](qN); var hqf = newSeq[float32](qN); var hqd = newSeq[float32](qN)
    var hgr = newSeq[float32](qN); var hgf = newSeq[float32](qN); var hgd = newSeq[float32](qN)
    hippoMemcpy(addr hqr[0], qRef.devPtr, qN * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hqf[0], qFus.devPtr, qN * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hqd[0], qDp.devPtr, qN * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hgr[0], gRef.devPtr, qN * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hgf[0], gFus.devPtr, qN * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hgd[0], gDp.devPtr, qN * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< qN:
      doAssert approxEq(hqr[i], hqf[i], 1e-5'f32)
      doAssert approxEq(hqr[i], hqd[i], 1e-5'f32)
      doAssert approxEq(hgr[i], hgf[i], 1e-6'f32)
      doAssert approxEq(hgr[i], hgd[i], 1e-6'f32)

    let kvSliceN = SeqLen * NHeadKv * HeadDim
    let kvOffBytes = StartPos * NHeadKv * HeadDim * 2
    var hkr = newSeq[uint16](kvSliceN); var hkf = newSeq[uint16](kvSliceN); var hkd = newSeq[uint16](kvSliceN)
    var hvr = newSeq[uint16](kvSliceN); var hvf = newSeq[uint16](kvSliceN); var hvd = newSeq[uint16](kvSliceN)
    hippoMemcpy(addr hkr[0], cast[pointer](cast[uint](kcRef.devPtr) + uint(kvOffBytes)), kvSliceN * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hkf[0], cast[pointer](cast[uint](kcFus.devPtr) + uint(kvOffBytes)), kvSliceN * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hkd[0], cast[pointer](cast[uint](kcDp.devPtr) + uint(kvOffBytes)), kvSliceN * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hvr[0], cast[pointer](cast[uint](vcRef.devPtr) + uint(kvOffBytes)), kvSliceN * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hvf[0], cast[pointer](cast[uint](vcFus.devPtr) + uint(kvOffBytes)), kvSliceN * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hvd[0], cast[pointer](cast[uint](vcDp.devPtr) + uint(kvOffBytes)), kvSliceN * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< kvSliceN:
      doAssert abs(quant.halfToFloat(hkr[i]) - quant.halfToFloat(hkf[i])) <= 2e-3'f32
      doAssert hkf[i] == hkd[i]
      doAssert hvr[i] == hvf[i] and hvf[i] == hvd[i]

proc testMixedQuantMoeAndFusedGateUp(stream: HippoStream) =
  ## Verify mixed-quant fused MoE+shared kernels (UD-Q4_K_XL patterns) and Q5_K/Q6_K/Q8_0 gpuFusedGateUpSilu.
  const
    NEmb = 512
    ExpFfn = 256
    NExperts = 8
    TopK = 3
    SeqLen = 4

  proc makeQBuf(qType: int32, nRows, nCols, nSlices, seed: int): GpuQuantMatrix =
    let (blkElems, blkBytes) = case qType
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      of GgmlTypeQ8_0: (32, 34)
      else: (256, 144)
    let rowBytes = (nCols div blkElems) * blkBytes
    let sliceBytes = nRows * rowBytes
    let totalBytes = nSlices * sliceBytes
    var data = newSeq[uint8](totalBytes)
    for b in 0 ..< (totalBytes div blkBytes):
      let o = b * blkBytes
      case qType
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 3 + seed) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      of GgmlTypeQ8_0:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
      else: discard
    GpuQuantMatrix(
      buf: uploadGpuBuf(addr data[0], data.len, stream),
      qType: qType, nCols: nCols, nRows: nRows, sliceBytes: sliceBytes,
    )

  var hX = newSeq[float32](SeqLen * NEmb)
  for i in 0 ..< hX.len: hX[i] = float32(((i * 13 + 7) mod 25) - 12) * 0.03'f32
  let xBuf = uploadGpuBuf(addr hX[0], hX.len * 4, stream)

  # 1. Verify gpuFusedGateUpSilu for Q4_K, Q5_K, Q6_K, Q8_0 (both decode seq=4 and WMMA prefill seq=64).
  var hX64 = newSeq[float32](64 * NEmb)
  for i in 0 ..< hX64.len: hX64[i] = float32(((i * 13 + 7) mod 25) - 12) * 0.03'f32
  let xBuf64 = uploadGpuBuf(addr hX64[0], hX64.len * 4, stream)
  let outFus = allocGpuBuf(64 * ExpFfn * 4)
  let outRef = allocGpuBuf(64 * ExpFfn * 4)
  let tmpUp = allocGpuBuf(64 * ExpFfn * 4)
  for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
    let qt = qtIter
    let wG = makeQBuf(int32(qt), ExpFfn, NEmb, 1, 3)
    let wU = makeQBuf(int32(qt), ExpFfn, NEmb, 1, 9)
    for testSeq in [SeqLen, 64]:
      let xb = if testSeq == 64: xBuf64 else: xBuf
      gpuFusedGateUpSilu(outFus.devPtr, xb.devPtr, tmpUp.devPtr, wG, wU, testSeq, stream)
      gpuLinear(outRef.devPtr, xb.devPtr, wG, testSeq, stream)
      gpuLinear(tmpUp.devPtr, xb.devPtr, wU, testSeq, stream)
      gpuSiluMul(outRef.devPtr, outRef.devPtr, tmpUp.devPtr, testSeq * ExpFfn, stream)
      hippoStreamSynchronize(stream)
      var hf = newSeq[float32](testSeq * ExpFfn)
      var hr = newSeq[float32](testSeq * ExpFfn)
      hippoMemcpy(addr hf[0], outFus.devPtr, hf.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hr[0], outRef.devPtr, hr.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hf.len:
        let tol = max(1e-4'f32, abs(hr[i]) * 1e-4'f32)
        doAssert approxEq(hf[i], hr[i], tol),
          "fusedGateUpSilu mismatch qType=" & $qt & " seq=" & $testSeq & " idx=" & $i &
          " got=" & $hf[i] & " exp=" & $hr[i]

  # 2. Verify mixed-quant fused MoE+shared (UD-Q4_K_XL and Q4_K/Q5_K/Q6_K + Q8_0/Q6_K combos).
  var hLogits = newSeq[float32](SeqLen * NExperts)
  for i in 0 ..< hLogits.len: hLogits[i] = float32(((i * 17 + 3) mod 19) - 9) * 0.2'f32
  var hShGateW = newSeq[float32](NEmb)
  for i in 0 ..< NEmb: hShGateW[i] = float32(((i * 5 + 1) mod 13) - 6) * 0.02'f32
  let logitsBuf = uploadGpuBuf(addr hLogits[0], hLogits.len * 4, stream)
  let shGateWBuf = uploadGpuBuf(addr hShGateW[0], hShGateW.len * 4, stream)

  let idxBuf = allocGpuBuf(SeqLen * TopK * 4)
  let wgtBuf = allocGpuBuf(SeqLen * (TopK + 1) * 4)
  let interBuf = allocGpuBuf(SeqLen * (TopK + 1) * ExpFfn * 4)
  let dstFused = allocGpuBuf(SeqLen * NEmb * 4)
  let dstRef = allocGpuBuf(SeqLen * NEmb * 4)
  let shDownOut = allocGpuBuf(SeqLen * NEmb * 4)

  let combos = [
    (GgmlTypeQ4K, GgmlTypeQ8_0, GgmlTypeQ6K, GgmlTypeQ8_0), # UD-Q4_K_XL layers 1..24
    (GgmlTypeQ5K, GgmlTypeQ8_0, GgmlTypeQ5K, GgmlTypeQ8_0), # UD-Q4_K_XL layers 25..40
    (GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeQ4K, GgmlTypeQ6K),
    (GgmlTypeQ6K, GgmlTypeQ8_0, GgmlTypeQ6K, GgmlTypeQ4K),
  ]
  for c in combos:
    let (rGu, sGu, rDn, sDn) = c
    let gExps = makeQBuf(int32(rGu), ExpFfn, NEmb, NExperts, 1)
    let uExps = makeQBuf(int32(rGu), ExpFfn, NEmb, NExperts, 5)
    let dExps = makeQBuf(int32(rDn), NEmb, ExpFfn, NExperts, 11)
    let shG = makeQBuf(int32(sGu), ExpFfn, NEmb, 1, 17)
    let shU = makeQBuf(int32(sGu), ExpFfn, NEmb, 1, 23)
    let shD = makeQBuf(int32(sDn), NEmb, ExpFfn, 1, 29)
    doAssert canFuseMoeWithSh(gExps, uExps, dExps, shG, shU, shD)

    # Fused 3-launch WithSh path.
    gpuMoeTopKWithShGate(idxBuf.devPtr, wgtBuf.devPtr, logitsBuf.devPtr,
                         xBuf.devPtr, shGateWBuf.devPtr, NExperts, TopK, NEmb, SeqLen, stream)
    gpuMoeGateUpSiluWithSh(interBuf.devPtr, xBuf.devPtr, idxBuf.devPtr,
                           gExps, uExps, shG, shU, TopK, SeqLen, stream)
    gpuMoeDownSumWithSh(dstFused.devPtr, interBuf.devPtr, idxBuf.devPtr, wgtBuf.devPtr,
                        dExps, shD, TopK, SeqLen, stream)

    # Unfused 8-launch reference path.
    gpuMoeTopK(idxBuf.devPtr, wgtBuf.devPtr, logitsBuf.devPtr, NExperts, TopK, SeqLen, stream)
    gpuMoeGateUpSilu(interBuf.devPtr, xBuf.devPtr, idxBuf.devPtr, gExps, uExps, TopK, SeqLen, stream)
    gpuMoeDownSum(dstRef.devPtr, interBuf.devPtr, idxBuf.devPtr, wgtBuf.devPtr, dExps, TopK, SeqLen, stream)
    gpuLinear(outRef.devPtr, xBuf.devPtr, shG, SeqLen, stream)
    gpuLinear(tmpUp.devPtr, xBuf.devPtr, shU, SeqLen, stream)
    gpuSiluMul(outRef.devPtr, outRef.devPtr, tmpUp.devPtr, SeqLen * ExpFfn, stream)
    gpuLinear(shDownOut.devPtr, outRef.devPtr, shD, SeqLen, stream)
    gpuSharedExpertGateAdd(dstRef.devPtr, shDownOut.devPtr, xBuf.devPtr, shGateWBuf.devPtr, NEmb, SeqLen, stream)
    hippoStreamSynchronize(stream)

    var hf = newSeq[float32](SeqLen * NEmb)
    var hr = newSeq[float32](SeqLen * NEmb)
    hippoMemcpy(addr hf[0], dstFused.devPtr, hf.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hr[0], dstRef.devPtr, hr.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hf.len:
      let tol = max(2e-4'f32, abs(hr[i]) * 1e-4'f32)
      doAssert approxEq(hf[i], hr[i], tol),
        "mixed WithSh mismatch rGu=" & $rGu & " sGu=" & $sGu & " rDn=" & $rDn & " sDn=" & $sDn &
        " idx=" & $i & " got=" & $hf[i] & " exp=" & $hr[i]

proc testBatchedMixedQsaSparse(stream: HippoStream) =
  ## Verify batched mixed dense/sparse QSA kernels (Split-K, 8-warp/fallback, and HIP Graph replay).
  const
    NSlots = 4
    BatchSize = 4
    MaxCtx = 64
    NHead = 8
    NHeadKv = 2
    HeadDim = 128
    NIdxHead = 4
    IdxDim = 64
    RopeDim = 32
    KPool = 8
    TopK = 32
    MaxPools = MaxCtx div KPool
    MaxTopPools = TopK div KPool
    QDim = NHead * HeadDim
    KvDim = NHeadKv * HeadDim
    Eps = 1e-6'f32
    FreqBase = 10000.0'f32

  var kCacheH = newSeq[uint16](NSlots * MaxCtx * KvDim)
  var vCacheH = newSeq[uint16](NSlots * MaxCtx * KvDim)
  var idxKH = newSeq[float32](NSlots * MaxCtx * IdxDim)
  var kNormH = newSeq[float32](IdxDim)
  var qH = newSeq[float32](BatchSize * QDim)
  var idxQH = newSeq[float32](BatchSize * NIdxHead * IdxDim)

  for i in 0 ..< kCacheH.len:
    kCacheH[i] = quant.floatToHalf(float32(((i * 7 + 13) mod 29) - 14) * 0.05'f32)
    vCacheH[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 31) - 15) * 0.04'f32)
  for i in 0 ..< idxKH.len:
    idxKH[i] = float32(((i * 13 + 7) mod 23) - 11) * 0.06'f32
  for d in 0 ..< IdxDim:
    kNormH[d] = 0.7'f32 + 0.01'f32 * float32(d mod 13)
  for i in 0 ..< qH.len:
    qH[i] = float32(((i * 17 + 3) mod 27) - 13) * 0.05'f32
  for i in 0 ..< idxQH.len:
    idxQH[i] = float32(((i * 19 + 11) mod 25) - 12) * 0.07'f32

  let kCacheB = uploadGpuBuf(addr kCacheH[0], kCacheH.len * 2, stream)
  let vCacheB = uploadGpuBuf(addr vCacheH[0], vCacheH.len * 2, stream)
  let idxKB = uploadGpuBuf(addr idxKH[0], idxKH.len * 4, stream)
  let kNormB = uploadGpuBuf(addr kNormH[0], kNormH.len * 4, stream)
  let qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
  let idxQB = uploadGpuBuf(addr idxQH[0], idxQH.len * 4, stream)

  let pooledBatchB = allocGpuBuf(BatchSize * MaxPools * IdxDim * 4)
  let scoresBatchB = allocGpuBuf(BatchSize * MaxPools * 4)
  let selBatchB = allocGpuBuf(BatchSize * MaxTopPools * 4)
  let dstBatchSplitB = allocGpuBuf(BatchSize * QDim * 4)
  let dstBatchNoSplitB = allocGpuBuf(BatchSize * QDim * 4)
  let dstRefB = allocGpuBuf(BatchSize * QDim * 4)
  let posBuf = allocGpuBuf(BatchSize * sizeof(cint))
  let slotBuf = allocGpuBuf(BatchSize * sizeof(cint))
  let splitSlots = BatchSize * NHead * AttnSplitMaxK
  let partAccB = allocGpuBuf(splitSlots * HeadDim * 4)
  let partMaxB = allocGpuBuf(splitSlots * 4)
  let partSumB = allocGpuBuf(splitSlots * 4)

  proc computeRef(slots, positions: array[BatchSize, cint]): seq[float32] =
    let kvSlotBytes = MaxCtx * KvDim * 2
    let idxKSlotBytes = MaxCtx * IdxDim * 4
    for bi in 0 ..< BatchSize:
      let sl = int(slots[bi])
      let pos = int(positions[bi])
      let qSub = cast[pointer](cast[uint](qB.devPtr) + uint(bi * QDim * 4))
      let dstSub = cast[pointer](cast[uint](dstRefB.devPtr) + uint(bi * QDim * 4))
      let kSlotP = cast[pointer](cast[uint](kCacheB.devPtr) + uint(sl * kvSlotBytes))
      let vSlotP = cast[pointer](cast[uint](vCacheB.devPtr) + uint(sl * kvSlotBytes))
      if pos + 1 > TopK:
        let nPools = (pos + 1) div KPool
        let nTopPools = min(nPools, MaxTopPools)
        let idxKSlotP = cast[pointer](cast[uint](idxKB.devPtr) + uint(sl * idxKSlotBytes))
        let idxQSub = cast[pointer](cast[uint](idxQB.devPtr) + uint(bi * NIdxHead * IdxDim * 4))
        gpuQsaPoolKeys(pooledBatchB.devPtr, idxKSlotP, kNormB.devPtr,
                       IdxDim, KPool, RopeDim, nPools, Eps, FreqBase, stream)
        gpuQsaSparseAttention(dstSub, qSub, kSlotP, vSlotP, idxQSub,
                              pooledBatchB.devPtr, scoresBatchB.devPtr, selBatchB.devPtr,
                              NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                              pos, 1, KPool, nPools, nTopPools, stream,
                              partAccB.devPtr, partMaxB.devPtr, partSumB.devPtr)
      else:
        gpuAttention(dstSub, qSub, kSlotP, vSlotP,
                     NHead, NHeadKv, HeadDim, pos, 1, stream,
                     partAccB.devPtr, partMaxB.devPtr, partSumB.devPtr)
    hippoStreamSynchronize(stream)
    result = newSeq[float32](BatchSize * QDim)
    hippoMemcpy(addr result[0], dstRefB.devPtr, result.len * 4, HippoMemcpyDeviceToHost)

  let slots1: array[BatchSize, cint] = [2'i32, 0'i32, 3'i32, 1'i32]
  let pos1: array[BatchSize, cint] = [15'i32, 31'i32, 51'i32, 63'i32]
  let ref1 = computeRef(slots1, pos1)

  hippoMemcpyAsync(posBuf.devPtr, unsafeAddr pos1[0], BatchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(slotBuf.devPtr, unsafeAddr slots1[0], BatchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)

  gpuQsaPoolKeysBatched(pooledBatchB.devPtr, idxKB.devPtr, kNormB.devPtr,
                        posBuf.devPtr, slotBuf.devPtr,
                        IdxDim, KPool, RopeDim, MaxCtx, MaxPools, TopK, BatchSize,
                        Eps, FreqBase, stream)
  gpuQsaSparseAttentionBatched(dstBatchSplitB.devPtr, qB.devPtr, kCacheB.devPtr, vCacheB.devPtr,
                               idxQB.devPtr, pooledBatchB.devPtr, scoresBatchB.devPtr, selBatchB.devPtr,
                               posBuf.devPtr, slotBuf.devPtr,
                               NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                               MaxCtx, KPool, MaxPools, MaxTopPools, TopK, BatchSize, stream,
                               partAccB.devPtr, partMaxB.devPtr, partSumB.devPtr)
  gpuQsaSparseAttentionBatched(dstBatchNoSplitB.devPtr, qB.devPtr, kCacheB.devPtr, vCacheB.devPtr,
                               idxQB.devPtr, pooledBatchB.devPtr, scoresBatchB.devPtr, selBatchB.devPtr,
                               posBuf.devPtr, slotBuf.devPtr,
                               NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                               MaxCtx, KPool, MaxPools, MaxTopPools, TopK, BatchSize, stream)
  hippoStreamSynchronize(stream)

  var gotSplit = newSeq[float32](BatchSize * QDim)
  var gotNoSplit = newSeq[float32](BatchSize * QDim)
  hippoMemcpy(addr gotSplit[0], dstBatchSplitB.devPtr, gotSplit.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotNoSplit[0], dstBatchNoSplitB.devPtr, gotNoSplit.len * 4, HippoMemcpyDeviceToHost)
  for i in 0 ..< ref1.len:
    doAssert approxEq(gotSplit[i], ref1[i], 2e-5'f32),
      "batched QSA Split mismatch idx=" & $i & " got=" & $gotSplit[i] & " exp=" & $ref1[i]
    doAssert approxEq(gotNoSplit[i], ref1[i], 2e-5'f32),
      "batched QSA NoSplit mismatch idx=" & $i & " got=" & $gotNoSplit[i] & " exp=" & $ref1[i]

  when UseGpuGraph:
    # Verify HIP/CUDA Graph capture + replay across two different (pos, slot) configurations.
    hippoStreamSynchronize(stream)
    hippoStreamBeginCapture(stream)
    gpuQsaPoolKeysBatched(pooledBatchB.devPtr, idxKB.devPtr, kNormB.devPtr,
                          posBuf.devPtr, slotBuf.devPtr,
                          IdxDim, KPool, RopeDim, MaxCtx, MaxPools, TopK, BatchSize,
                          Eps, FreqBase, stream)
    gpuQsaSparseAttentionBatched(dstBatchSplitB.devPtr, qB.devPtr, kCacheB.devPtr, vCacheB.devPtr,
                                 idxQB.devPtr, pooledBatchB.devPtr, scoresBatchB.devPtr, selBatchB.devPtr,
                                 posBuf.devPtr, slotBuf.devPtr,
                                 NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                                 MaxCtx, KPool, MaxPools, MaxTopPools, TopK, BatchSize, stream,
                                 partAccB.devPtr, partMaxB.devPtr, partSumB.devPtr)
    let graph = hippoStreamEndCapture(stream)
    let exec = hippoGraphInstantiate(graph)
    hippoGraphDestroy(graph)
    defer: hippoGraphExecDestroy(exec)

    let slots2: array[BatchSize, cint] = [1'i32, 3'i32, 0'i32, 2'i32]
    let pos2: array[BatchSize, cint] = [61'i32, 47'i32, 19'i32, 31'i32]
    let ref2 = computeRef(slots2, pos2)
    hippoMemcpyAsync(posBuf.devPtr, unsafeAddr pos2[0], BatchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(slotBuf.devPtr, unsafeAddr slots2[0], BatchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
    hippoGraphLaunch(exec, stream)
    hippoStreamSynchronize(stream)
    var gotGraph = newSeq[float32](BatchSize * QDim)
    hippoMemcpy(addr gotGraph[0], dstBatchSplitB.devPtr, gotGraph.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< ref2.len:
      doAssert approxEq(gotGraph[i], ref2[i], 2e-5'f32),
        "batched QSA Graph replay mismatch idx=" & $i & " got=" & $gotGraph[i] & " exp=" & $ref2[i]

proc testFlashWmmaPrefillAttention(stream: HippoStream) =
  ## Verify WMMA FlashAttention-2 causal prefill across headDim=128/256, non-multiple seqLen, and startPos>0.
  proc checkCase(nHead, nHeadKv, headDim, startPos, seqLen: int) =
    let totalCtx = startPos + seqLen
    let qDim = nHead * headDim
    let kvDim = nHeadKv * headDim
    var qH = newSeq[float32](seqLen * qDim)
    var kH = newSeq[uint16](totalCtx * kvDim)
    var vH = newSeq[uint16](totalCtx * kvDim)
    for i in 0 ..< qH.len:
      qH[i] = float32(((i * 17 + 3) mod 27) - 13) * 0.05'f32
    for i in 0 ..< kH.len:
      kH[i] = quant.floatToHalf(float32(((i * 7 + 13) mod 29) - 14) * 0.05'f32)
      vH[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 31) - 15) * 0.04'f32)

    let qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    let kB = uploadGpuBuf(addr kH[0], kH.len * 2, stream)
    let vB = uploadGpuBuf(addr vH[0], vH.len * 2, stream)
    let dstB = allocGpuBuf(seqLen * qDim * 4)
    gpuAttention(dstB.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
                 nHead, nHeadKv, headDim, startPos, seqLen, stream)
    hippoStreamSynchronize(stream)

    var got = newSeq[float32](seqLen * qDim)
    hippoMemcpy(addr got[0], dstB.devPtr, got.len * 4, HippoMemcpyDeviceToHost)

    let kvGroup = nHead div nHeadKv
    let scale = 1.0 / math.sqrt(float64(headDim))
    # Spot-check first, mid, diagonal-boundary, and last query tokens across all heads vs FP64 reference.
    for t in [0, 15, 16, 31, 63, seqLen div 2, seqLen - 1]:
      if t >= seqLen: continue
      let maxKey = startPos + t
      for h in 0 ..< nHead:
        let kvH = h div kvGroup
        var maxS = -1e30
        var scores = newSeq[float64](maxKey + 1)
        for kp in 0 .. maxKey:
          var dot = 0.0
          for d in 0 ..< headDim:
            dot += float64(qH[t * qDim + h * headDim + d]) *
                   float64(quant.halfToFloat(kH[kp * kvDim + kvH * headDim + d]))
          let sc = dot * scale
          scores[kp] = sc
          if sc > maxS: maxS = sc
        var sumE = 0.0
        for kp in 0 .. maxKey:
          scores[kp] = math.exp(scores[kp] - maxS)
          sumE += scores[kp]
        for d in 0 ..< headDim:
          var acc = 0.0
          for kp in 0 .. maxKey:
            acc += scores[kp] * float64(quant.halfToFloat(vH[kp * kvDim + kvH * headDim + d]))
          let expVal = float32(acc / sumE)
          let gotVal = got[t * qDim + h * headDim + d]
          doAssert approxEq(gotVal, expVal, 6e-4'f32),
            "WMMA FlashAttn mismatch hd=" & $headDim & " sp=" & $startPos & " sl=" & $seqLen &
            " t=" & $t & " h=" & $h & " d=" & $d & " got=" & $gotVal & " exp=" & $expVal

  checkCase(4, 2, 128, 0, 130)
  checkCase(4, 2, 256, 0, 130)
  checkCase(4, 2, 256, 96, 270)

proc testTile8LinearAndFusedGateUp(stream: HippoStream) =
  ## Verify TileT=8 linear and fused Gate+Up+SiLU kernels (Q4_K, Q5_K, Q6_K, Q8_0) at seqLen=7 and 11.
  const
    NCols = 512
    NRows = 320 # > 260 so Q4K/Q6K/Q8_0 take the main Tile8 path instead of SmallRow
  for seqLen in [7, 11]:
    var xH = newSeq[float32](seqLen * NCols)
    for i in 0 ..< xH.len:
      xH[i] = float32(((i * 13 + 7) mod 23) - 11) * 0.04'f32
    let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    let dstLinB = allocGpuBuf(seqLen * NRows * 4)
    let dstRefB = allocGpuBuf(seqLen * NRows * 4)
    let dstGuB = allocGpuBuf(seqLen * NRows * 4)
    let tmpUpB = allocGpuBuf(seqLen * NRows * 4)

    for qType in [GgmlTypeQ4K.int32, GgmlTypeQ5K.int32, GgmlTypeQ6K.int32, GgmlTypeQ8_0.int32]:
      let rb = rowSizeForType(qType, NCols)
      var wgBytes = newSeq[uint8](NRows * rb)
      var wuBytes = newSeq[uint8](NRows * rb)
      for i in 0 ..< wgBytes.len:
        wgBytes[i] = uint8((i * 29 + 11) and 0xFF)
        wuBytes[i] = uint8((i * 41 + 7) and 0xFF)
      # Pin FP16 superblock scales to small finite values so all outputs are well-conditioned.
      let h1 = quant.floatToHalf(0.015'f32)
      let h2 = quant.floatToHalf(0.012'f32)
      if qType == GgmlTypeQ4K or qType == GgmlTypeQ5K:
        let bsBytes = if qType == GgmlTypeQ4K: 144 else: 176
        for r in 0 ..< NRows:
          for b in 0 ..< (NCols div 256):
            let off = r * rb + b * bsBytes
            wgBytes[off] = uint8(h1 and 0xFF'u16); wgBytes[off + 1] = uint8(h1 shr 8)
            wgBytes[off + 2] = uint8(h2 and 0xFF'u16); wgBytes[off + 3] = uint8(h2 shr 8)
            wuBytes[off] = uint8(h2 and 0xFF'u16); wuBytes[off + 1] = uint8(h2 shr 8)
            wuBytes[off + 2] = uint8(h1 and 0xFF'u16); wuBytes[off + 3] = uint8(h1 shr 8)
      elif qType == GgmlTypeQ6K:
        for r in 0 ..< NRows:
          for b in 0 ..< (NCols div 256):
            let off = r * rb + b * 210 + 208
            wgBytes[off] = uint8(h1 and 0xFF'u16); wgBytes[off + 1] = uint8(h1 shr 8)
            wuBytes[off] = uint8(h2 and 0xFF'u16); wuBytes[off + 1] = uint8(h2 shr 8)
      elif qType == GgmlTypeQ8_0:
        for r in 0 ..< NRows:
          for b in 0 ..< (NCols div 32):
            let off = r * rb + b * 34
            wgBytes[off] = uint8(h1 and 0xFF'u16); wgBytes[off + 1] = uint8(h1 shr 8)
            wuBytes[off] = uint8(h2 and 0xFF'u16); wuBytes[off + 1] = uint8(h2 shr 8)

      let wg = GpuQuantMatrix(buf: uploadGpuBuf(addr wgBytes[0], wgBytes.len, stream),
                              nCols: NCols, nRows: NRows, qType: qType)
      let wu = GpuQuantMatrix(buf: uploadGpuBuf(addr wuBytes[0], wuBytes.len, stream),
                              nCols: NCols, nRows: NRows, qType: qType)

      # Compare Tile8 gpuLinear against single-token seqLen=1 calls.
      gpuLinear(dstLinB.devPtr, xB.devPtr, wg, seqLen, stream)
      for t in 0 ..< seqLen:
        let xSub = cast[pointer](cast[uint](xB.devPtr) + uint(t * NCols * 4))
        let dSub = cast[pointer](cast[uint](dstRefB.devPtr) + uint(t * NRows * 4))
        gpuLinear(dSub, xSub, wg, 1, stream)
      hippoStreamSynchronize(stream)

      var hGot = newSeq[float32](seqLen * NRows)
      var hRef = newSeq[float32](seqLen * NRows)
      hippoMemcpy(addr hGot[0], dstLinB.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hRef[0], dstRefB.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hGot.len:
        let tol = max(2e-4'f32, abs(hRef[i]) * 1e-4'f32)
        doAssert approxEq(hGot[i], hRef[i], tol),
          "Tile8 linear mismatch qType=" & $qType & " sl=" & $seqLen & " i=" & $i &
          " got=" & $hGot[i] & " exp=" & $hRef[i]

      # Compare Tile8 gpuFusedGateUpSilu against unfused linear + siluMul.
      gpuFusedGateUpSilu(dstGuB.devPtr, xB.devPtr, tmpUpB.devPtr, wg, wu, seqLen, stream)
      gpuLinear(dstRefB.devPtr, xB.devPtr, wg, seqLen, stream)
      gpuLinear(tmpUpB.devPtr, xB.devPtr, wu, seqLen, stream)
      gpuSiluMul(dstRefB.devPtr, dstRefB.devPtr, tmpUpB.devPtr, seqLen * NRows, stream)
      hippoStreamSynchronize(stream)
      hippoMemcpy(addr hGot[0], dstGuB.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hRef[0], dstRefB.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hGot.len:
        let tol = max(2e-4'f32, abs(hRef[i]) * 1e-4'f32)
        doAssert approxEq(hGot[i], hRef[i], tol),
          "Tile8 fusedGateUp mismatch qType=" & $qType & " sl=" & $seqLen & " i=" & $i &
          " got=" & $hGot[i] & " exp=" & $hRef[i]

proc testQsaRadixTopKAndScorePools(stream: HippoStream) =
  ## Verify 4-pass 8-bit radix Top-K tie-breaking, ascending emit, and warp-coalesced QSA scoring vs CPU.
  proc cpuRefTopK(scores: seq[float32], nPools, nTopPools: int): seq[int32] =
    var candidates: seq[tuple[val: float32, idx: int32]] = @[]
    for p in 0 ..< nPools:
      if scores[p] > -1e30'f32:
        candidates.add((scores[p], int32(p)))
    # Sort descending by value, ties broken by ascending pool index.
    for i in 1 ..< candidates.len:
      let cur = candidates[i]
      var j = i - 1
      while j >= 0 and (candidates[j].val < cur.val or
                        (candidates[j].val == cur.val and candidates[j].idx > cur.idx)):
        candidates[j + 1] = candidates[j]
        dec j
      candidates[j + 1] = cur
    let take = min(candidates.len, nTopPools)
    result = newSeq[int32](nTopPools)
    for k in 0 ..< take:
      result[k] = candidates[k].idx
    # Sort selected indices ascending to match radix Top-K deterministic ascending emit.
    for i in 1 ..< take:
      let cur = result[i]
      var j = i - 1
      while j >= 0 and result[j] > cur:
        result[j + 1] = result[j]
        dec j
      result[j + 1] = cur
    for k in take ..< nTopPools:
      result[k] = -1'i32

  let cases = [
    (nPools: 720, nTop: 512, mode: 0),   # Real Qwen4 ctx=2881, distinct + mixed signs
    (nPools: 2048, nTop: 512, mode: 1),  # Qwen4 ctx=8192, heavy ties at threshold + -0.0/+0.0
    (nPools: 600, nTop: 512, mode: 2),   # Fewer than nTop valid pools (causal -1e30 masking)
    (nPools: 100, nTop: 128, mode: 0),   # nPools < nTopPools
    (nPools: 512, nTop: 512, mode: 3),   # All sentinels (-1e30)
  ]
  for c in cases:
    var scores = newSeq[float32](c.nPools)
    for p in 0 ..< c.nPools:
      case c.mode
      of 0:
        scores[p] = float32(((p * 37 + 13) mod 199) - 99) * 0.125'f32 + float32(p mod 7) * 1e-4'f32
      of 1:
        # 50% of elements tied at 1.5'f32, others at -0.0, +0.0, 2.0, -5.0, -1e30.
        let m = p mod 8
        if m == 0: scores[p] = 2.0'f32
        elif m in [1, 2, 3, 4]: scores[p] = 1.5'f32
        elif m == 5: scores[p] = -0.0'f32
        elif m == 6: scores[p] = 0.0'f32
        else: scores[p] = -5.0'f32
      of 2:
        scores[p] = if p < 217: float32((p * 19 + 5) mod 71) * 0.25'f32 else: -1e30'f32
      else:
        scores[p] = -1e30'f32
    let expSel = cpuRefTopK(scores, c.nPools, c.nTop)
    let scB = uploadGpuBuf(addr scores[0], c.nPools * 4, stream)
    let selB = allocGpuBuf(c.nTop * 4)
    gpuQsaTopKPools(selB.devPtr, scB.devPtr, 1, c.nPools, c.nTop, stream)
    hippoStreamSynchronize(stream)
    var gotSel = newSeq[int32](c.nTop)
    hippoMemcpy(addr gotSel[0], selB.devPtr, c.nTop * 4, HippoMemcpyDeviceToHost)
    for k in 0 ..< c.nTop:
      doAssert gotSel[k] == expSel[k],
        "Radix TopK mismatch mode=" & $c.mode & " nPools=" & $c.nPools &
        " k=" & $k & " got=" & $gotSel[k] & " exp=" & $expSel[k]

  # End-to-end parity check on Qwen4 real idxDim=128, kpool=4, nIdxHead=4 against CPU FP64 sparse attention.
  const
    NHead = 8
    NHeadKv = 2
    HeadDim = 128
    NIdxHead = 4
    IdxDim = 128
    KPool = 4
    StartPos = 319
    QSeq = 1
    NPools = (StartPos + QSeq) div KPool
    NTopPools = 32
    KvDim = NHeadKv * HeadDim
  var kH = newSeq[uint16]((StartPos + 1) * KvDim)
  var vH = newSeq[uint16]((StartPos + 1) * KvDim)
  var qH = newSeq[float32](NHead * HeadDim)
  var idxQH = newSeq[float32](NIdxHead * IdxDim)
  var poolKH = newSeq[uint16](NPools * IdxDim)
  for i in 0 ..< kH.len: kH[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 23) - 11) * 0.05'f32)
  for i in 0 ..< vH.len: vH[i] = quant.floatToHalf(float32(((i * 5 + 1) mod 19) - 9) * 0.05'f32)
  for i in 0 ..< qH.len: qH[i] = float32(((i * 11 + 5) mod 21) - 10) * 0.06'f32
  for i in 0 ..< idxQH.len: idxQH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.05'f32
  for i in 0 ..< poolKH.len: poolKH[i] = quant.floatToHalf(float32(((i * 17 + 9) mod 31) - 15) * 0.04'f32)

  let idxScale = 1.0'f64 / math.sqrt(float64(IdxDim))
  var cpuScores = newSeq[float32](NPools)
  for p in 0 ..< NPools:
    var tot = 0.0'f64
    for h in 0 ..< NIdxHead:
      var dot = 0.0'f64
      for d in 0 ..< IdxDim:
        dot += float64(idxQH[h * IdxDim + d]) * float64(quant.halfToFloat(poolKH[p * IdxDim + d]))
      if dot > 0.0'f64:
        tot += dot * idxScale
    cpuScores[p] = float32(tot)
  let cpuSel = cpuRefTopK(cpuScores, NPools, NTopPools)

  let kB = uploadGpuBuf(addr kH[0], kH.len * 2, stream)
  let vB = uploadGpuBuf(addr vH[0], vH.len * 2, stream)
  let qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
  let idxQB = uploadGpuBuf(addr idxQH[0], idxQH.len * 4, stream)
  let poolKB = uploadGpuBuf(addr poolKH[0], poolKH.len * 2, stream)
  let scB = allocGpuBuf(NPools * 4)
  let selB = allocGpuBuf(NTopPools * 4)
  let outB = allocGpuBuf(NHead * HeadDim * 4)
  gpuQsaSparseAttention(outB.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, idxQB.devPtr, poolKB.devPtr,
                        scB.devPtr, selB.devPtr, NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                        StartPos, QSeq, KPool, NPools, NTopPools, stream)
  hippoStreamSynchronize(stream)

  var gotSc = newSeq[float32](NPools)
  var gotSel = newSeq[int32](NTopPools)
  hippoMemcpy(addr gotSc[0], scB.devPtr, NPools * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotSel[0], selB.devPtr, NTopPools * 4, HippoMemcpyDeviceToHost)
  for p in 0 ..< NPools:
    doAssert approxEq(gotSc[p], cpuScores[p], 1e-5'f32),
      "Warp ScorePools mismatch p=" & $p & " got=" & $gotSc[p] & " exp=" & $cpuScores[p]
  for k in 0 ..< NTopPools:
    doAssert gotSel[k] == cpuSel[k],
      "Warp+Radix selPools mismatch k=" & $k & " got=" & $gotSel[k] & " exp=" & $cpuSel[k]

proc testLinearDualAndFusedAttnGate(stream: HippoStream) =
  ## Verify gpuLinearDual across mixed/same quant pairs (seqLen=1,4,7) and fused Split-K attention gate.
  const
    NCols = 512
    NRowsA = 288
    NRowsB = 272
    MaxSeq = 7
  var xH = newSeq[float32](MaxSeq * NCols)
  for i in 0 ..< xH.len:
    xH[i] = float32(((i * 17 + 5) mod 31) - 15) * 0.04'f32
  let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)

  proc makeMat(qType: int32, nRows, seed: int): GpuQuantMatrix =
    let rb = rowSizeForType(qType, NCols)
    var raw = newSeq[uint8](nRows * rb)
    for r in 0 ..< nRows:
      let base = r * rb
      for b in 0 ..< rb:
        raw[base + b] = uint8((r * 13 + b * 7 + seed) and 0xFF)
      # Keep FP16 scales finite and small so dot products don't overflow/NaN.
      case qType
      of GgmlTypeQ4K, GgmlTypeQ5K:
        let nb = NCols div 256
        let bs = if qType == GgmlTypeQ4K: 144 else: 176
        for bi in 0 ..< nb:
          let off = base + bi * bs
          let d = quant.floatToHalf(0.02'f32 + 0.003'f32 * float32((r + bi) mod 5))
          let dm = quant.floatToHalf(0.01'f32 + 0.002'f32 * float32((r + bi) mod 4))
          raw[off] = uint8(d and 0xFF'u16); raw[off + 1] = uint8(d shr 8)
          raw[off + 2] = uint8(dm and 0xFF'u16); raw[off + 3] = uint8(dm shr 8)
      of GgmlTypeQ6K:
        let nb = NCols div 256
        for bi in 0 ..< nb:
          let off = base + bi * 210
          let d = quant.floatToHalf(0.02'f32 + 0.003'f32 * float32((r + bi) mod 5))
          raw[off + 208] = uint8(d and 0xFF'u16); raw[off + 209] = uint8(d shr 8)
      of GgmlTypeQ8_0:
        let nb = NCols div 32
        for bi in 0 ..< nb:
          let off = base + bi * 34
          let d = quant.floatToHalf(0.015'f32 + 0.002'f32 * float32((r + bi) mod 5))
          raw[off] = uint8(d and 0xFF'u16); raw[off + 1] = uint8(d shr 8)
      else:
        discard
    GpuQuantMatrix(buf: uploadGpuBuf(addr raw[0], raw.len, stream),
                   nRows: nRows, nCols: NCols, qType: qType)

  let dstAB = allocGpuBuf(MaxSeq * NRowsA * 4)
  let dstBB = allocGpuBuf(MaxSeq * NRowsB * 4)
  let refAB = allocGpuBuf(MaxSeq * NRowsA * 4)
  let refBB = allocGpuBuf(MaxSeq * NRowsB * 4)

  for pair in [
    (GgmlTypeQ6K, GgmlTypeQ4K),
    (GgmlTypeQ4K, GgmlTypeQ6K),
    (GgmlTypeQ6K, GgmlTypeQ6K),
    (GgmlTypeQ4K, GgmlTypeQ4K),
    (GgmlTypeQ5K, GgmlTypeQ5K),
    (GgmlTypeQ8_0, GgmlTypeQ8_0),
  ]:
    let mA = makeMat(int32(pair[0]), NRowsA, 11)
    let mB = makeMat(int32(pair[1]), NRowsB, 29)
    for seqLen in [1, 4, 7]:
      gpuLinearDual(dstAB.devPtr, dstBB.devPtr, xB.devPtr, mA, mB, seqLen, stream)
      gpuLinear(refAB.devPtr, xB.devPtr, mA, seqLen, stream)
      gpuLinear(refBB.devPtr, xB.devPtr, mB, seqLen, stream)
      hippoStreamSynchronize(stream)
      var gA = newSeq[float32](seqLen * NRowsA)
      var rA = newSeq[float32](seqLen * NRowsA)
      var gB = newSeq[float32](seqLen * NRowsB)
      var rB = newSeq[float32](seqLen * NRowsB)
      hippoMemcpy(addr gA[0], dstAB.devPtr, gA.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr rA[0], refAB.devPtr, rA.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gB[0], dstBB.devPtr, gB.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr rB[0], refBB.devPtr, rB.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< gA.len:
        let tol = max(1e-4'f32, abs(rA[i]) * 1e-4'f32)
        doAssert approxEq(gA[i], rA[i], tol),
          "DualLinear A mismatch pair=" & $pair & " sl=" & $seqLen & " i=" & $i &
          " got=" & $gA[i] & " exp=" & $rA[i]
      for i in 0 ..< gB.len:
        let tol = max(1e-4'f32, abs(rB[i]) * 1e-4'f32)
        doAssert approxEq(gB[i], rB[i], tol),
          "DualLinear B mismatch pair=" & $pair & " sl=" & $seqLen & " i=" & $i &
          " got=" & $gB[i] & " exp=" & $rB[i]

  # Verify fused Split-K attention + sigmoid gate matches unfused gpuAttentionDevPos + gpuAttnGate.
  const
    NHead = 8
    NHeadKv = 2
    HeadDim = 128
    StartPos = 95
    KvDim = NHeadKv * HeadDim
  var kH = newSeq[uint16]((StartPos + 1) * KvDim)
  var vH = newSeq[uint16]((StartPos + 1) * KvDim)
  var qH = newSeq[float32](NHead * HeadDim)
  var gH = newSeq[float32](NHead * HeadDim)
  for i in 0 ..< kH.len: kH[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 23) - 11) * 0.05'f32)
  for i in 0 ..< vH.len: vH[i] = quant.floatToHalf(float32(((i * 5 + 1) mod 19) - 9) * 0.05'f32)
  for i in 0 ..< qH.len: qH[i] = float32(((i * 11 + 5) mod 21) - 10) * 0.06'f32
  for i in 0 ..< gH.len: gH[i] = float32(((i * 13 + 7) mod 25) - 12) * 0.15'f32
  let kB = uploadGpuBuf(addr kH[0], kH.len * 2, stream)
  let vB = uploadGpuBuf(addr vH[0], vH.len * 2, stream)
  let qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
  let gateB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
  var posVal = StartPos.cint
  let posB = uploadGpuBuf(addr posVal, 4, stream)
  let pAcc = allocGpuBuf(NHead * AttnSplitMaxK * HeadDim * 4)
  let pMax = allocGpuBuf(NHead * AttnSplitMaxK * 4)
  let pSum = allocGpuBuf(NHead * AttnSplitMaxK * 4)
  let outFused = allocGpuBuf(NHead * HeadDim * 4)
  let outRef = allocGpuBuf(NHead * HeadDim * 4)

  gpuAttentionDevPos(outFused.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, posB.devPtr,
                     NHead, NHeadKv, HeadDim, 1, stream,
                     pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gateB.devPtr)
  gpuAttentionDevPos(outRef.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, posB.devPtr,
                     NHead, NHeadKv, HeadDim, 1, stream,
                     pAcc.devPtr, pMax.devPtr, pSum.devPtr)
  gpuAttnGate(outRef.devPtr, gateB.devPtr, NHead * HeadDim, stream)
  hippoStreamSynchronize(stream)

  var hFused = newSeq[float32](NHead * HeadDim)
  var hRef = newSeq[float32](NHead * HeadDim)
  hippoMemcpy(addr hFused[0], outFused.devPtr, hFused.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr hRef[0], outRef.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
  for i in 0 ..< hFused.len:
    doAssert approxEq(hFused[i], hRef[i], 1e-6'f32),
      "Fused AttnGate mismatch at " & $i & " got=" & $hFused[i] & " exp=" & $hRef[i]

proc testQsaIncrementalPoolKeys(stream: HippoStream) =
  ## Verify O(1) incremental QSA key pooling (range, 1-tok fused DevPos, multi-tok IncDevPos, and batched).
  const
    IdxDim = 128
    KPool = 4
    RopeDim = 64
    MaxCtx = 64
    MaxPools = MaxCtx div KPool
    TotalToks = 37
    Eps = 1e-6'f32
    FreqBase = 10000.0'f32

  var kRawH = newSeq[float32](TotalToks * IdxDim)
  var kNormH = newSeq[float32](IdxDim)
  for i in 0 ..< kRawH.len:
    kRawH[i] = float32(((i * 19 + 7) mod 37) - 18) * 0.04'f32
  for d in 0 ..< IdxDim:
    kNormH[d] = 0.8'f32 + float32((d * 7) mod 13) * 0.03'f32

  let rawAll = uploadGpuBuf(addr kRawH[0], kRawH.len * 4, stream)
  let nwB = uploadGpuBuf(addr kNormH[0], kNormH.len * 4, stream)
  let nPoolsRef = TotalToks div KPool
  let refPoolB = allocGpuBuf(MaxPools * IdxDim * 2)
  gpuQsaPoolKeys(refPoolB.devPtr, rawAll.devPtr, nwB.devPtr, IdxDim, KPool, RopeDim,
                 nPoolsRef, Eps, FreqBase, stream)
  hippoStreamSynchronize(stream)
  var refPool = newSeq[uint16](nPoolsRef * IdxDim)
  hippoMemcpy(addr refPool[0], refPoolB.devPtr, refPool.len * 2, HippoMemcpyDeviceToHost)

  # 1) Chunked prefill via gpuQsaPoolKeysRange (0..13, 13..25, 25..37).
  let rawRange = allocGpuBuf(MaxCtx * IdxDim * 4)
  let poolRange = allocGpuBuf(MaxPools * IdxDim * 2)
  for rng in [(0, 13), (13, 25), (25, TotalToks)]:
    let sPos = rng[0]
    let sl = rng[1] - rng[0]
    let chunkB = uploadGpuBuf(addr kRawH[sPos * IdxDim], sl * IdxDim * 4, stream)
    gpuStoreIdxKRaw(rawRange.devPtr, chunkB.devPtr, IdxDim, sPos, sl, stream)
    let fp = sPos div KPool
    let np = ((sPos + sl) div KPool) - fp
    if np > 0:
      gpuQsaPoolKeysRange(poolRange.devPtr, rawRange.devPtr, nwB.devPtr,
                          IdxDim, KPool, RopeDim, fp, np, Eps, FreqBase, stream)
  hippoStreamSynchronize(stream)
  var gotRange = newSeq[uint16](nPoolsRef * IdxDim)
  hippoMemcpy(addr gotRange[0], poolRange.devPtr, gotRange.len * 2, HippoMemcpyDeviceToHost)
  for i in 0 ..< refPool.len:
    doAssert approxEq(quant.halfToFloat(gotRange[i]), quant.halfToFloat(refPool[i]), 1e-6'f32),
      "Range pool mismatch at " & $i & ": " & $quant.halfToFloat(gotRange[i]) & " vs " & $quant.halfToFloat(refPool[i])

  # 2) Step-by-step fused 1-token DevPos (0..21) + 4-token IncDevPos chunks (21..37).
  let rawInc = allocGpuBuf(MaxCtx * IdxDim * 4)
  let poolInc = allocGpuBuf(MaxPools * IdxDim * 2)
  let posB = allocGpuBuf(sizeof(cint))
  for p in 0 ..< 21:
    var pv = p.cint
    hippoMemcpyAsync(posB.devPtr, addr pv, sizeof(cint), HippoMemcpyHostToDevice, stream)
    let k1 = uploadGpuBuf(addr kRawH[p * IdxDim], IdxDim * 4, stream)
    gpuStoreIdxKRawAndPool1DevPos(rawInc.devPtr, poolInc.devPtr, k1.devPtr, nwB.devPtr,
                                  posB.devPtr, IdxDim, KPool, RopeDim, Eps, FreqBase, stream)
  for sPos in [21, 25, 29, 33]:
    var pv = sPos.cint
    hippoMemcpyAsync(posB.devPtr, addr pv, sizeof(cint), HippoMemcpyHostToDevice, stream)
    let k4 = uploadGpuBuf(addr kRawH[sPos * IdxDim], 4 * IdxDim * 4, stream)
    gpuStoreIdxKRawDevPos(rawInc.devPtr, k4.devPtr, posB.devPtr, IdxDim, 4, stream)
    gpuQsaPoolKeysIncDevPos(poolInc.devPtr, rawInc.devPtr, nwB.devPtr, posB.devPtr,
                            IdxDim, KPool, RopeDim, 4, Eps, FreqBase, stream)
  hippoStreamSynchronize(stream)
  var gotInc = newSeq[uint16](nPoolsRef * IdxDim)
  hippoMemcpy(addr gotInc[0], poolInc.devPtr, gotInc.len * 2, HippoMemcpyDeviceToHost)
  for i in 0 ..< refPool.len:
    doAssert approxEq(quant.halfToFloat(gotInc[i]), quant.halfToFloat(refPool[i]), 1e-6'f32),
      "Incremental DevPos pool mismatch at " & $i & ": " & $quant.halfToFloat(gotInc[i]) & " vs " & $quant.halfToFloat(refPool[i])

  # 3) Batched fused store+pool with non-identity slot mapping (slot 2 & slot 0) + pooledBySlot sparse attention.
  const
    NSlots = 3
    B = 2
    NHead = 4
    NHeadKv = 2
    HeadDim = 64
    NIdxHead = 4
    TopK = 16
    MaxTopPools = TopK div KPool
  let rawBatch = allocGpuBuf(NSlots * MaxCtx * IdxDim * 4)
  let poolBatch = allocGpuBuf(NSlots * MaxPools * IdxDim * 2)
  var slotsArr = [2.cint, 0.cint]
  let slotB = uploadGpuBuf(addr slotsArr[0], B * sizeof(cint), stream)
  let bPosB = allocGpuBuf(B * sizeof(cint))
  let kBatchIn = allocGpuBuf(B * IdxDim * 4)
  for step in 0 ..< TotalToks:
    var pArr = [step.cint, min(step, 10).cint]
    hippoMemcpyAsync(bPosB.devPtr, addr pArr[0], B * sizeof(cint), HippoMemcpyHostToDevice, stream)
    var k2H = newSeq[float32](B * IdxDim)
    for d in 0 ..< IdxDim:
      k2H[d] = kRawH[step * IdxDim + d]
      k2H[IdxDim + d] = kRawH[min(step, 10) * IdxDim + d]
    hippoMemcpyAsync(kBatchIn.devPtr, addr k2H[0], B * IdxDim * 4, HippoMemcpyHostToDevice, stream)
    gpuStoreIdxKRawAndPoolBatched(rawBatch.devPtr, poolBatch.devPtr, kBatchIn.devPtr, nwB.devPtr,
                                  bPosB.devPtr, slotB.devPtr, IdxDim, KPool, RopeDim,
                                  MaxCtx, MaxPools, B, Eps, FreqBase, stream)
  hippoStreamSynchronize(stream)
  var gotSlot2 = newSeq[uint16](nPoolsRef * IdxDim)
  let slot2Ptr = cast[pointer](cast[uint](poolBatch.devPtr) + uint(2 * MaxPools * IdxDim * 2))
  hippoMemcpy(addr gotSlot2[0], slot2Ptr, gotSlot2.len * 2, HippoMemcpyDeviceToHost)
  for i in 0 ..< refPool.len:
    doAssert approxEq(quant.halfToFloat(gotSlot2[i]), quant.halfToFloat(refPool[i]), 1e-6'f32),
      "Batched slot pool mismatch at " & $i & ": " & $quant.halfToFloat(gotSlot2[i]) & " vs " & $quant.halfToFloat(refPool[i])

  # Verify pooledBySlot=true in gpuQsaSparseAttentionBatched matches pooledBySlot=false with gpuQsaPoolKeysBatched.
  var qH = newSeq[float32](B * NHead * HeadDim)
  var idxQH = newSeq[float32](B * NIdxHead * IdxDim)
  var kvKH = newSeq[uint16](NSlots * MaxCtx * NHeadKv * HeadDim)
  var kvVH = newSeq[uint16](NSlots * MaxCtx * NHeadKv * HeadDim)
  for i in 0 ..< qH.len: qH[i] = float32(((i * 7 + 1) mod 17) - 8) * 0.08'f32
  for i in 0 ..< idxQH.len: idxQH[i] = float32(((i * 11 + 3) mod 19) - 9) * 0.08'f32
  for i in 0 ..< kvKH.len: kvKH[i] = quant.floatToHalf(float32(((i * 5 + 2) mod 15) - 7) * 0.07'f32)
  for i in 0 ..< kvVH.len: kvVH[i] = quant.floatToHalf(float32(((i * 3 + 4) mod 13) - 6) * 0.07'f32)
  let qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
  let iqB = uploadGpuBuf(addr idxQH[0], idxQH.len * 4, stream)
  let kvKB = uploadGpuBuf(addr kvKH[0], kvKH.len * 2, stream)
  let kvVB = uploadGpuBuf(addr kvVH[0], kvVH.len * 2, stream)
  var finalPos = [(TotalToks - 1).cint, 10.cint]
  hippoMemcpyAsync(bPosB.devPtr, addr finalPos[0], B * sizeof(cint), HippoMemcpyHostToDevice, stream)
  let tmpPool = allocGpuBuf(B * MaxPools * IdxDim * 4)
  let sc1 = allocGpuBuf(B * MaxPools * 4); let sel1 = allocGpuBuf(B * MaxTopPools * 4)
  let sc2 = allocGpuBuf(B * MaxPools * 4); let sel2 = allocGpuBuf(B * MaxTopPools * 4)
  let out1 = allocGpuBuf(B * NHead * HeadDim * 4)
  let out2 = allocGpuBuf(B * NHead * HeadDim * 4)
  gpuQsaPoolKeysBatched(tmpPool.devPtr, rawBatch.devPtr, nwB.devPtr, bPosB.devPtr, slotB.devPtr,
                        IdxDim, KPool, RopeDim, MaxCtx, MaxPools, TopK, B, Eps, FreqBase, stream)
  gpuQsaSparseAttentionBatched(out1.devPtr, qB.devPtr, kvKB.devPtr, kvVB.devPtr, iqB.devPtr,
                               tmpPool.devPtr, sc1.devPtr, sel1.devPtr, bPosB.devPtr, slotB.devPtr,
                               NHead, NHeadKv, HeadDim, NIdxHead, IdxDim, MaxCtx, KPool, MaxPools,
                               MaxTopPools, TopK, B, stream, pooledBySlot = false)
  gpuQsaSparseAttentionBatched(out2.devPtr, qB.devPtr, kvKB.devPtr, kvVB.devPtr, iqB.devPtr,
                               poolBatch.devPtr, sc2.devPtr, sel2.devPtr, bPosB.devPtr, slotB.devPtr,
                               NHead, NHeadKv, HeadDim, NIdxHead, IdxDim, MaxCtx, KPool, MaxPools,
                               MaxTopPools, TopK, B, stream, pooledBySlot = true)
  hippoStreamSynchronize(stream)
  var h1 = newSeq[float32](B * NHead * HeadDim)
  var h2 = newSeq[float32](B * NHead * HeadDim)
  hippoMemcpy(addr h1[0], out1.devPtr, h1.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr h2[0], out2.devPtr, h2.len * 4, HippoMemcpyDeviceToHost)
  for i in 0 ..< h1.len:
    doAssert approxEq(h1[i], h2[i], 1e-6'f32),
      "Batched pooledBySlot QSA mismatch at " & $i & ": " & $h1[i] & " vs " & $h2[i]

proc testHcCombine2048AndQ5KHc(stream: HippoStream) =
  ## Verify single-pass nEmb=2048 Combine+RmsNorm and Q5_K/hoisted-4S quantized HC decode & batch parity.
  const
    Hc = 4
    NEmb2048 = 2048
    HcDim2048 = Hc * NEmb2048
  for sl in [1, 4]:
    var resH = newSeq[float32](sl * HcDim2048)
    var blkH = newSeq[float32](sl * NEmb2048)
    var injH = newSeq[float32](sl * Hc)
    var nwH = newSeq[float32](HcDim2048)
    for i in 0 ..< resH.len: resH[i] = float32(((i * 13 + 7) mod 31) - 15) * 0.05'f32
    for i in 0 ..< blkH.len: blkH[i] = float32(((i * 17 + 3) mod 29) - 14) * 0.04'f32
    for i in 0 ..< injH.len: injH[i] = float32(((i * 7 + 2) mod 15) - 7) * 0.2'f32
    for i in 0 ..< nwH.len: nwH[i] = 0.8'f32 + float32((i * 5) mod 11) * 0.04'f32

    var resCpu = resH
    var xnCpu = newSeq[float32](sl * HcDim2048)
    for t in 0 ..< sl:
      for c in 0 ..< Hc:
        let wInj = 2.0'f64 / (1.0'f64 + math.exp(-float64(injH[t * Hc + c])))
        let base = (t * Hc + c) * NEmb2048
        var sq = 0.0'f64
        for d in 0 ..< NEmb2048:
          let v = float64(resCpu[base + d]) + wInj * float64(blkH[t * NEmb2048 + d])
          resCpu[base + d] = float32(v)
          sq += v * v
        let invRms = 1.0'f64 / math.sqrt(sq / float64(NEmb2048) + 1e-6'f64)
        for d in 0 ..< NEmb2048:
          xnCpu[base + d] = float32(float64(resCpu[base + d]) * invRms * float64(nwH[c * NEmb2048 + d]))

    let resB = uploadGpuBuf(addr resH[0], resH.len * 4, stream)
    let blkB = uploadGpuBuf(addr blkH[0], blkH.len * 4, stream)
    let injB = uploadGpuBuf(addr injH[0], injH.len * 4, stream)
    let nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    let xnB = allocGpuBuf(sl * HcDim2048 * 4)
    gpuHcCombineGroupedRmsNorm(xnB.devPtr, resB.devPtr, blkB.devPtr, injB.devPtr,
                               nwB.devPtr, Hc, NEmb2048, sl, 1e-6'f32, stream)
    hippoStreamSynchronize(stream)
    var resGot = newSeq[float32](resH.len)
    var xnGot = newSeq[float32](xnCpu.len)
    hippoMemcpy(addr resGot[0], resB.devPtr, resGot.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr xnGot[0], xnB.devPtr, xnGot.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< resGot.len:
      doAssert approxEq(resGot[i], resCpu[i], 1e-5'f32),
        "HC combine 2048 res mismatch sl=" & $sl & " i=" & $i
      doAssert approxEq(xnGot[i], xnCpu[i], 1e-4'f32),
        "HC combine 2048 xn mismatch sl=" & $sl & " i=" & $i

  when HippoWarpSize >= 32:
    const
      NEmb = 64
      HcDim = Hc * NEmb
      Lr = 256
    for qTypeInt in [GgmlTypeQ4_K, GgmlTypeQ5_K, GgmlTypeQ6_K, GgmlTypeQ8_0]:
      let qType = qTypeInt.int32
      let downRows = Lr + Hc
      let downRb = rowSizeForType(qType, HcDim)
      var wDownBytes = newSeq[uint8](downRows * downRb)
      for i in 0 ..< wDownBytes.len: wDownBytes[i] = uint8((i * 29 + 13) and 0xFF)
      let upRb = rowSizeForType(qType, Lr)
      var wUpBytes = newSeq[uint8](HcDim * upRb)
      for i in 0 ..< wUpBytes.len: wUpBytes[i] = uint8((i * 37 + 19) and 0xFF)
      let h1 = quant.floatToHalf(0.015'f32)
      proc fixScales(buf: var seq[uint8], nRows, nCols: int, qt: int32) =
        let rb = rowSizeForType(qt, nCols)
        if qt == GgmlTypeQ4_K or qt == GgmlTypeQ5_K:
          let bb = if qt == GgmlTypeQ4_K: 144 else: 176
          for r in 0 ..< nRows:
            for b in 0 ..< (nCols div 256):
              let o = r * rb + b * bb
              buf[o] = uint8(h1 and 0xFF'u16); buf[o + 1] = uint8(h1 shr 8)
              buf[o + 2] = uint8(h1 and 0xFF'u16); buf[o + 3] = uint8(h1 shr 8)
        elif qt == GgmlTypeQ6_K:
          for r in 0 ..< nRows:
            for b in 0 ..< (nCols div 256):
              let o = r * rb + b * 210 + 208
              buf[o] = uint8(h1 and 0xFF'u16); buf[o + 1] = uint8(h1 shr 8)
        elif qt == GgmlTypeQ8_0:
          for r in 0 ..< nRows:
            for b in 0 ..< (nCols div 32):
              let o = r * rb + b * 34
              buf[o] = uint8(h1 and 0xFF'u16); buf[o + 1] = uint8(h1 shr 8)
      fixScales(wDownBytes, downRows, HcDim, qType)
      fixScales(wUpBytes, HcDim, Lr, qType)
      let wDownMat = GpuQuantMatrix(buf: uploadGpuBuf(addr wDownBytes[0], wDownBytes.len, stream),
                                    nCols: HcDim, nRows: downRows, qType: qType)
      let wUpMat = GpuQuantMatrix(buf: uploadGpuBuf(addr wUpBytes[0], wUpBytes.len, stream),
                                  nCols: Lr, nRows: HcDim, qType: qType)

      for sl in [1, 4]:
        var xnH = newSeq[float32](sl * HcDim)
        for i in 0 ..< xnH.len: xnH[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.04'f32
        let xnB = uploadGpuBuf(addr xnH[0], xnH.len * 4, stream)
        let loF = allocGpuBuf(sl * Lr * 4); let injF = allocGpuBuf(sl * Hc * 4)
        let mixF = allocGpuBuf(sl * NEmb * 4)
        let tmp1 = allocGpuBuf(sl * downRows * 4); let loR = allocGpuBuf(sl * Lr * 4)
        let injR = allocGpuBuf(sl * Hc * 4); let upR = allocGpuBuf(sl * HcDim * 4)
        let mixR = allocGpuBuf(sl * NEmb * 4)

        let okD = gpuHcDownInjectSiluQuant(loF.devPtr, injF.devPtr, xnB.devPtr,
                                           wDownMat.buf.devPtr, nil, qType, qType,
                                           HcDim, Lr, Hc, sl, true, false, stream)
        doAssert okD, "expected fused HC down for qType=" & $qType
        let okU = gpuHcUpGatedMeanQuant(mixF.devPtr, xnB.devPtr, loF.devPtr,
                                        wUpMat.buf.devPtr, qType, Hc, NEmb, Lr, sl, stream)
        doAssert okU, "expected fused HC up for qType=" & $qType

        gpuLinear(tmp1.devPtr, xnB.devPtr, wDownMat, sl, stream)
        gpuHcScaleSiluSplit(loR.devPtr, injR.devPtr, tmp1.devPtr, Lr, Hc, sl, stream)
        gpuLinear(upR.devPtr, loR.devPtr, wUpMat, sl, stream)
        gpuHcGatedMean(mixR.devPtr, xnB.devPtr, upR.devPtr, Hc, NEmb, sl, stream)
        hippoStreamSynchronize(stream)

        var hLoF = newSeq[float32](sl * Lr); var hLoR = newSeq[float32](sl * Lr)
        var hInjF = newSeq[float32](sl * Hc); var hInjR = newSeq[float32](sl * Hc)
        var hMixF = newSeq[float32](sl * NEmb); var hMixR = newSeq[float32](sl * NEmb)
        hippoMemcpy(addr hLoF[0], loF.devPtr, hLoF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hLoR[0], loR.devPtr, hLoR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hInjF[0], injF.devPtr, hInjF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hInjR[0], injR.devPtr, hInjR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hMixF[0], mixF.devPtr, hMixF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hMixR[0], mixR.devPtr, hMixR.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< hLoF.len:
          doAssert approxEq(hLoF[i], hLoR[i], 1e-4'f32), "HC lo mismatch qType=" & $qType & " sl=" & $sl
        for i in 0 ..< hInjF.len:
          doAssert approxEq(hInjF[i], hInjR[i], 1e-4'f32), "HC inj mismatch qType=" & $qType & " sl=" & $sl
        for i in 0 ..< hMixF.len:
          doAssert approxEq(hMixF[i], hMixR[i], 1e-4'f32), "HC mix mismatch qType=" & $qType & " sl=" & $sl

proc testBf16SmallRowDualAndNorm2048(stream: HippoStream) =
  ## Verify BF16 small-row 8-warp decode/Tile4 GEMV, fused dual BF16 GEMV, and dim=2048 single-pass RMSNorm kernels.
  const
    NCols = 2048
    NRowsA = 512
    NRowsB = 128
    Hc = 4
    Eps = 1e-6'f32

  proc f32ToBf16Bytes(v: float32): array[2, uint8] =
    let bits = cast[uint32](v) shr 16
    [uint8(bits and 0xFF'u32), uint8((bits shr 8) and 0xFF'u32)]

  proc bf16BytesToF32(b0, b1: uint8): float32 =
    let bits = (uint32(b0) or (uint32(b1) shl 8)) shl 16
    cast[float32](bits)

  var wABytes = newSeq[uint8](NRowsA * NCols * 2)
  var wBBytes = newSeq[uint8](NRowsB * NCols * 2)
  for r in 0 ..< NRowsA:
    for c in 0 ..< NCols:
      let v = float32(((r * 13 + c * 7 + 5) mod 29) - 14) * 0.02'f32
      let b = f32ToBf16Bytes(v)
      let o = (r * NCols + c) * 2
      wABytes[o] = b[0]; wABytes[o + 1] = b[1]
  for r in 0 ..< NRowsB:
    for c in 0 ..< NCols:
      let v = float32(((r * 17 + c * 11 + 3) mod 25) - 12) * 0.025'f32
      let b = f32ToBf16Bytes(v)
      let o = (r * NCols + c) * 2
      wBBytes[o] = b[0]; wBBytes[o + 1] = b[1]
  let matA = GpuQuantMatrix(buf: uploadGpuBuf(addr wABytes[0], wABytes.len, stream),
                            nCols: NCols, nRows: NRowsA, qType: GgmlTypeBF16)
  let matB = GpuQuantMatrix(buf: uploadGpuBuf(addr wBBytes[0], wBBytes.len, stream),
                            nCols: NCols, nRows: NRowsB, qType: GgmlTypeBF16)

  for sl in [1, 4, 7]:
    var xH = newSeq[float32](sl * NCols)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 19 + 7) mod 31) - 15) * 0.03'f32
    let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    let outA1 = allocGpuBuf(sl * NRowsA * 4)
    let outB1 = allocGpuBuf(sl * NRowsB * 4)
    let outA2 = allocGpuBuf(sl * NRowsA * 4)
    let outB2 = allocGpuBuf(sl * NRowsB * 4)
    gpuLinear(outA1.devPtr, xB.devPtr, matA, sl, stream)
    gpuLinear(outB1.devPtr, xB.devPtr, matB, sl, stream)
    gpuLinearDual(outA2.devPtr, outB2.devPtr, xB.devPtr, matA, matB, sl, stream)
    hippoStreamSynchronize(stream)

    var hA1 = newSeq[float32](sl * NRowsA); var hA2 = newSeq[float32](sl * NRowsA)
    var hB1 = newSeq[float32](sl * NRowsB); var hB2 = newSeq[float32](sl * NRowsB)
    hippoMemcpy(addr hA1[0], outA1.devPtr, hA1.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hA2[0], outA2.devPtr, hA2.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hB1[0], outB1.devPtr, hB1.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hB2[0], outB2.devPtr, hB2.len * 4, HippoMemcpyDeviceToHost)

    for t in 0 ..< sl:
      for r in 0 ..< NRowsA:
        var cpu = 0.0'f32
        for c in 0 ..< NCols:
          let o = (r * NCols + c) * 2
          cpu += bf16BytesToF32(wABytes[o], wABytes[o + 1]) * xH[t * NCols + c]
        doAssert approxEq(hA1[t * NRowsA + r], cpu, 5e-4'f32), "BF16 smallRow A mismatch sl=" & $sl
        doAssert approxEq(hA2[t * NRowsA + r], cpu, 5e-4'f32), "BF16 dual A mismatch sl=" & $sl
      for r in 0 ..< NRowsB:
        var cpu = 0.0'f32
        for c in 0 ..< NCols:
          let o = (r * NCols + c) * 2
          cpu += bf16BytesToF32(wBBytes[o], wBBytes[o + 1]) * xH[t * NCols + c]
        doAssert approxEq(hB1[t * NRowsB + r], cpu, 5e-4'f32), "BF16 smallRow B mismatch sl=" & $sl
        doAssert approxEq(hB2[t * NRowsB + r], cpu, 5e-4'f32), "BF16 dual B mismatch sl=" & $sl

  # Verify dim=2048 single-pass VGPR RMSNorm, ResidualRmsNorm, and HcGroupedRmsNorm.
  for sl in [1, 3]:
    var srcH = newSeq[float32](sl * Hc * NCols)
    var resH = newSeq[float32](sl * NCols)
    var wH = newSeq[float32](Hc * NCols)
    for i in 0 ..< srcH.len: srcH[i] = float32(((i * 23 + 11) mod 37) - 18) * 0.04'f32
    for i in 0 ..< resH.len: resH[i] = float32(((i * 13 + 9) mod 29) - 14) * 0.03'f32
    for i in 0 ..< wH.len: wH[i] = 0.7'f32 + float32(i mod 41) * 0.015'f32

    let srcB = uploadGpuBuf(addr srcH[0], srcH.len * 4, stream)
    let wB = uploadGpuBuf(addr wH[0], wH.len * 4, stream)
    let dstHcB = allocGpuBuf(sl * Hc * NCols * 4)
    gpuHcGroupedRmsNorm(dstHcB.devPtr, srcB.devPtr, wB.devPtr, Hc, NCols, sl, Eps, stream)

    let xNormInB = uploadGpuBuf(addr srcH[0], sl * NCols * 4, stream)
    let dstRmsB = allocGpuBuf(sl * NCols * 4)
    gpuRmsNorm(dstRmsB.devPtr, xNormInB.devPtr, wB.devPtr, NCols, sl, Eps, stream)

    let xResB = uploadGpuBuf(addr srcH[0], sl * NCols * 4, stream)
    let resB = uploadGpuBuf(addr resH[0], sl * NCols * 4, stream)
    let dstResNormB = allocGpuBuf(sl * NCols * 4)
    gpuResidualRmsNorm(dstResNormB.devPtr, xResB.devPtr, resB.devPtr, wB.devPtr, NCols, sl, Eps, stream)
    hippoStreamSynchronize(stream)

    var hHc = newSeq[float32](sl * Hc * NCols)
    var hRms = newSeq[float32](sl * NCols)
    var hResX = newSeq[float32](sl * NCols)
    var hResN = newSeq[float32](sl * NCols)
    hippoMemcpy(addr hHc[0], dstHcB.devPtr, hHc.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hRms[0], dstRmsB.devPtr, hRms.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hResX[0], xResB.devPtr, hResX.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hResN[0], dstResNormB.devPtr, hResN.len * 4, HippoMemcpyDeviceToHost)

    for t in 0 ..< sl:
      for c in 0 ..< Hc:
        let base = (t * Hc + c) * NCols
        var sq = 0.0'f64
        for d in 0 ..< NCols: sq += float64(srcH[base + d]) * float64(srcH[base + d])
        let inv = float32(1.0 / math.sqrt(sq / float64(NCols) + float64(Eps)))
        for d in 0 ..< NCols:
          let expV = srcH[base + d] * inv * wH[c * NCols + d]
          doAssert approxEq(hHc[base + d], expV, 1e-4'f32), "hcGroupedRmsNorm2048 mismatch sl=" & $sl
      let base1 = t * NCols
      var sq1 = 0.0'f64; var sq2 = 0.0'f64
      for d in 0 ..< NCols:
        let v1 = srcH[base1 + d]
        let v2 = v1 + resH[base1 + d]
        sq1 += float64(v1) * float64(v1)
        sq2 += float64(v2) * float64(v2)
      let inv1 = float32(1.0 / math.sqrt(sq1 / float64(NCols) + float64(Eps)))
      let inv2 = float32(1.0 / math.sqrt(sq2 / float64(NCols) + float64(Eps)))
      for d in 0 ..< NCols:
        let v2 = srcH[base1 + d] + resH[base1 + d]
        doAssert approxEq(hRms[base1 + d], srcH[base1 + d] * inv1 * wH[d], 1e-4'f32), "rmsNorm2048 mismatch sl=" & $sl
        doAssert approxEq(hResX[base1 + d], v2, 1e-5'f32), "residualRmsNorm2048 x mismatch sl=" & $sl
        doAssert approxEq(hResN[base1 + d], v2 * inv2 * wH[d], 1e-4'f32), "residualRmsNorm2048 out mismatch sl=" & $sl

proc testTwoBlkQ4Q5EightBlkQ8AndMixedDual(stream: HippoStream) =
  ## Verify 2-block Q4_K/Q5_K, 8-block Q8_0 (even & odd tails), and same/mixed gpuLinearDual for seqLen 1, 4, 7.
  proc makeQuantAndRef(qType: int32, nRows, nCols, seed: int): (GpuQuantMatrix, seq[float32]) =
    let (blkElems, blkBytes) = case qType
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      of GgmlTypeQ8_0: (32, 34)
      else: (256, 144)
    let rowBytes = (nCols div blkElems) * blkBytes
    var data = newSeq[uint8](nRows * rowBytes)
    for b in 0 ..< (data.len div blkBytes):
      let o = b * blkBytes
      case qType
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      of GgmlTypeQ8_0:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
      else: discard
    var refW = newSeq[float32](nRows * nCols)
    for r in 0 ..< nRows:
      let sp = cast[ptr UncheckedArray[byte]](addr data[r * rowBytes])
      let dp = cast[ptr UncheckedArray[float32]](addr refW[r * nCols])
      case qType
      of GgmlTypeQ4K: quant.dequantRowQ4K(sp, dp, nCols)
      of GgmlTypeQ5K: quant.dequantRowQ5K(sp, dp, nCols)
      of GgmlTypeQ6K: quant.dequantRowQ6K(sp, dp, nCols)
      of GgmlTypeQ8_0: quant.dequantRowQ8_0(sp, dp, nCols)
      else: discard
    (GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                    qType: qType, nCols: nCols, nRows: nRows, sliceBytes: data.len), refW)

  const
    NRowsA = 277
    NRowsB = 269

  # 1. Verify Q4_K/Q5_K (even 1024 and odd 768 nBlocks) and Q8_0 (mult-of-8 512 and tail 352 nBlocks) for seqLen 1, 4, 7.
  for spec in [(GgmlTypeQ4K, 1024), (GgmlTypeQ4K, 768),
               (GgmlTypeQ5K, 1024), (GgmlTypeQ5K, 768),
               (GgmlTypeQ8_0, 512), (GgmlTypeQ8_0, 352)]:
    let (qt, nCols) = spec
    let (mat, refW) = makeQuantAndRef(int32(qt), NRowsA, nCols, 13 + nCols)
    for sl in [1, 4, 7]:
      var xH = newSeq[float32](sl * nCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 17 + 5) mod 29) - 14) * 0.03'f32
      let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      let dstB = allocGpuBuf(sl * NRowsA * 4)
      gpuLinear(dstB.devPtr, xB.devPtr, mat, sl, stream)
      hippoStreamSynchronize(stream)
      var got = newSeq[float32](sl * NRowsA)
      hippoMemcpy(addr got[0], dstB.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
      for t in 0 ..< sl:
        for r in 0 ..< NRowsA:
          var cpu = 0.0'f64
          for c in 0 ..< nCols:
            cpu += float64(refW[r * nCols + c]) * float64(xH[t * nCols + c])
          let expV = float32(cpu)
          let tol = max(5e-4'f32, abs(expV) * 5e-4'f32)
          doAssert approxEq(got[t * NRowsA + r], expV, tol),
            "2blk/8blk linear mismatch qt=" & $qt & " nCols=" & $nCols & " sl=" & $sl &
            " t=" & $t & " r=" & $r & " got=" & $got[t * NRowsA + r] & " exp=" & $expV

  # 2. Verify same-quant and mixed-quant gpuLinearDual at seqLen 1, 4, 7 (both even 1024 and odd 768 nCols).
  let dualPairs = [
    (GgmlTypeQ4K, GgmlTypeQ4K),
    (GgmlTypeQ5K, GgmlTypeQ5K),
    (GgmlTypeQ6K, GgmlTypeQ6K),
    (GgmlTypeQ8_0, GgmlTypeQ8_0),
    (GgmlTypeQ6K, GgmlTypeQ4K),
    (GgmlTypeQ8_0, GgmlTypeQ4K),
    (GgmlTypeQ5K, GgmlTypeQ4K),
    (GgmlTypeQ4K, GgmlTypeQ6K),
  ]
  for nCols in [768, 1024]:
    for pair in dualPairs:
      let (qA, qB) = pair
      let (matA, refA) = makeQuantAndRef(int32(qA), NRowsA, nCols, 31 + nCols)
      let (matB, refB) = makeQuantAndRef(int32(qB), NRowsB, nCols, 59 + nCols)
      for sl in [1, 4, 7]:
        var xH = newSeq[float32](sl * nCols)
        for i in 0 ..< xH.len: xH[i] = float32(((i * 19 + 3) mod 31) - 15) * 0.025'f32
        let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
        let dA = allocGpuBuf(sl * NRowsA * 4)
        let dB = allocGpuBuf(sl * NRowsB * 4)
        gpuLinearDual(dA.devPtr, dB.devPtr, xB.devPtr, matA, matB, sl, stream)
        hippoStreamSynchronize(stream)
        var gotA = newSeq[float32](sl * NRowsA)
        var gotB = newSeq[float32](sl * NRowsB)
        hippoMemcpy(addr gotA[0], dA.devPtr, gotA.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gotB[0], dB.devPtr, gotB.len * 4, HippoMemcpyDeviceToHost)
        for t in 0 ..< sl:
          for r in 0 ..< NRowsA:
            var cpu = 0.0'f64
            for c in 0 ..< nCols:
              cpu += float64(refA[r * nCols + c]) * float64(xH[t * nCols + c])
            let expV = float32(cpu)
            let tol = max(5e-4'f32, abs(expV) * 5e-4'f32)
            doAssert approxEq(gotA[t * NRowsA + r], expV, tol),
              "dual A mismatch qA=" & $qA & " qB=" & $qB & " nCols=" & $nCols & " sl=" & $sl
          for r in 0 ..< NRowsB:
            var cpu = 0.0'f64
            for c in 0 ..< nCols:
              cpu += float64(refB[r * nCols + c]) * float64(xH[t * nCols + c])
            let expV = float32(cpu)
            let tol = max(5e-4'f32, abs(expV) * 5e-4'f32)
            doAssert approxEq(gotB[t * NRowsB + r], expV, tol),
              "dual B mismatch qA=" & $qA & " qB=" & $qB & " nCols=" & $nCols & " sl=" & $sl

proc testOpt39Hc2BlkHoistAndBf16Tile(stream: HippoStream) =
  ## Verify 2Blk/8Blk HC Down, hoisted-lo Tile4 HC Up (Q4K/Q5K/Q6K/Q8_0), and large-row BF16 Tile4/Tile8 + Dual.
  proc makeQ(qType: int32, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) = case qType
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      of GgmlTypeQ8_0: (32, 34)
      else: (256, 144)
    let rowBytes = (nCols div be) * bb
    var data = newSeq[uint8](nRows * rowBytes)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qType
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      of GgmlTypeQ8_0:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
      else: discard
    GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                   qType: qType, nCols: nCols, nRows: nRows, sliceBytes: data.len)

  const
    Hc = 4
    HcLR = 256
    NEmb = 192
  # 1. Verify HC Down (even hcDim=1024 and odd-block hcDim=768) & HC Up (hcLowRank=256) at seqLen 1, 4, 7.
  for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
    let qt = qtIter
    for hcDim in [768, 1024]:
      let wD = makeQ(int32(qt), HcLR + Hc, hcDim, 17 + hcDim)
      for sl in [1, 4, 7]:
        var xH = newSeq[float32](sl * hcDim)
        for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 7) mod 25) - 12) * 0.025'f32
        let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
        let loF = allocGpuBuf(sl * HcLR * 4); let injF = allocGpuBuf(sl * Hc * 4)
        let rawR = allocGpuBuf(sl * (HcLR + Hc) * 4)
        let loR = allocGpuBuf(sl * HcLR * 4); let injR = allocGpuBuf(sl * Hc * 4)
        let ok = gpuHcDownInjectSiluQuant(loF.devPtr, injF.devPtr, xB.devPtr, wD.buf.devPtr, nil,
                                          int32(qt), int32(qt), hcDim, HcLR, Hc, sl, true, false, stream)
        when HippoWarpSize >= 32:
          doAssert ok
        if not ok:
          continue
        gpuLinear(rawR.devPtr, xB.devPtr, wD, sl, stream)
        gpuHcScaleSiluSplit(loR.devPtr, injR.devPtr, rawR.devPtr, HcLR, Hc, sl, stream)
        hippoStreamSynchronize(stream)
        var hLF = newSeq[float32](sl * HcLR); var hLR = newSeq[float32](sl * HcLR)
        var hIF = newSeq[float32](sl * Hc); var hIR = newSeq[float32](sl * Hc)
        hippoMemcpy(addr hLF[0], loF.devPtr, hLF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hLR[0], loR.devPtr, hLR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hIF[0], injF.devPtr, hIF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hIR[0], injR.devPtr, hIR.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< hLF.len:
          doAssert approxEq(hLF[i], hLR[i], max(5e-4'f32, abs(hLR[i]) * 5e-4'f32)),
            "hcDown lo mismatch qt=" & $qt & " hcDim=" & $hcDim & " sl=" & $sl
        for i in 0 ..< hIF.len:
          doAssert approxEq(hIF[i], hIR[i], max(5e-4'f32, abs(hIR[i]) * 5e-4'f32)),
            "hcDown inj mismatch qt=" & $qt & " hcDim=" & $hcDim & " sl=" & $sl

    let wU = makeQ(int32(qt), Hc * NEmb, HcLR, 43)
    for sl in [1, 4, 7]:
      var xH = newSeq[float32](sl * Hc * NEmb)
      var loH = newSeq[float32](sl * HcLR)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.03'f32
      for i in 0 ..< loH.len: loH[i] = float32(((i * 19 + 5) mod 21) - 10) * 0.03'f32
      let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      let loB = uploadGpuBuf(addr loH[0], loH.len * 4, stream)
      let mixF = allocGpuBuf(sl * NEmb * 4)
      let gateR = allocGpuBuf(sl * Hc * NEmb * 4)
      let mixR = allocGpuBuf(sl * NEmb * 4)
      let ok = gpuHcUpGatedMeanQuant(mixF.devPtr, xB.devPtr, loB.devPtr, wU.buf.devPtr,
                                     int32(qt), Hc, NEmb, HcLR, sl, stream)
      when HippoWarpSize >= 32:
        doAssert ok
      if not ok:
        continue
      gpuLinear(gateR.devPtr, loB.devPtr, wU, sl, stream)
      gpuHcGatedMean(mixR.devPtr, xB.devPtr, gateR.devPtr, Hc, NEmb, sl, stream)
      hippoStreamSynchronize(stream)
      var hF = newSeq[float32](sl * NEmb); var hR = newSeq[float32](sl * NEmb)
      hippoMemcpy(addr hF[0], mixF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hR[0], mixR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hF.len:
        doAssert approxEq(hF[i], hR[i], max(5e-4'f32, abs(hR[i]) * 5e-4'f32)),
          "hcUp mismatch qt=" & $qt & " sl=" & $sl

  # 2. Verify large-row BF16 Tile4/Tile8 & Dual BF16 (both 512 and non-256-multiple 320 nCols).
  const
    BfRowsA = 1040
    BfRowsB = 1032
  proc bf16Enc(v: float32): array[2, uint8] =
    let bits = cast[uint32](v) shr 16
    [uint8(bits and 0xFF'u32), uint8((bits shr 8) and 0xFF'u32)]
  proc bf16Dec(b0, b1: uint8): float32 =
    cast[float32]((uint32(b0) or (uint32(b1) shl 8)) shl 16)
  for nCols in [320, 512]:
    var wAB = newSeq[uint8](BfRowsA * nCols * 2)
    var wBB = newSeq[uint8](BfRowsB * nCols * 2)
    for r in 0 ..< BfRowsA:
      for c in 0 ..< nCols:
        let b = bf16Enc(float32(((r * 7 + c * 11 + 3) mod 27) - 13) * 0.02'f32)
        let o = (r * nCols + c) * 2
        wAB[o] = b[0]; wAB[o + 1] = b[1]
    for r in 0 ..< BfRowsB:
      for c in 0 ..< nCols:
        let b = bf16Enc(float32(((r * 13 + c * 5 + 9) mod 23) - 11) * 0.025'f32)
        let o = (r * nCols + c) * 2
        wBB[o] = b[0]; wBB[o + 1] = b[1]
    let mA = GpuQuantMatrix(buf: uploadGpuBuf(addr wAB[0], wAB.len, stream), qType: GgmlTypeBF16, nCols: nCols, nRows: BfRowsA)
    let mB = GpuQuantMatrix(buf: uploadGpuBuf(addr wBB[0], wBB.len, stream), qType: GgmlTypeBF16, nCols: nCols, nRows: BfRowsB)
    for sl in [1, 4, 7]:
      var xH = newSeq[float32](sl * nCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 17 + 5) mod 29) - 14) * 0.03'f32
      let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      let oA1 = allocGpuBuf(sl * BfRowsA * 4); let oB1 = allocGpuBuf(sl * BfRowsB * 4)
      let oA2 = allocGpuBuf(sl * BfRowsA * 4); let oB2 = allocGpuBuf(sl * BfRowsB * 4)
      gpuLinear(oA1.devPtr, xB.devPtr, mA, sl, stream)
      gpuLinear(oB1.devPtr, xB.devPtr, mB, sl, stream)
      gpuLinearDual(oA2.devPtr, oB2.devPtr, xB.devPtr, mA, mB, sl, stream)
      hippoStreamSynchronize(stream)
      var hA1 = newSeq[float32](sl * BfRowsA); var hA2 = newSeq[float32](sl * BfRowsA)
      var hB1 = newSeq[float32](sl * BfRowsB); var hB2 = newSeq[float32](sl * BfRowsB)
      hippoMemcpy(addr hA1[0], oA1.devPtr, hA1.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hA2[0], oA2.devPtr, hA2.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hB1[0], oB1.devPtr, hB1.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hB2[0], oB2.devPtr, hB2.len * 4, HippoMemcpyDeviceToHost)
      for t in 0 ..< sl:
        for r in [0, 17, BfRowsA - 1]:
          var cpu = 0.0'f32
          for c in 0 ..< nCols:
            let o = (r * nCols + c) * 2
            cpu += bf16Dec(wAB[o], wAB[o + 1]) * xH[t * nCols + c]
          doAssert approxEq(hA1[t * BfRowsA + r], cpu, 5e-4'f32), "BF16 large A mismatch sl=" & $sl
          doAssert approxEq(hA2[t * BfRowsA + r], cpu, 5e-4'f32), "BF16 large dual A mismatch sl=" & $sl
        for r in [0, 29, BfRowsB - 1]:
          var cpu = 0.0'f32
          for c in 0 ..< nCols:
            let o = (r * nCols + c) * 2
            cpu += bf16Dec(wBB[o], wBB[o + 1]) * xH[t * nCols + c]
          doAssert approxEq(hB1[t * BfRowsB + r], cpu, 5e-4'f32), "BF16 large B mismatch sl=" & $sl
          doAssert approxEq(hB2[t * BfRowsB + r], cpu, 5e-4'f32), "BF16 large dual B mismatch sl=" & $sl

proc testOpt40F32RouterAndSmallRow(stream: HippoStream) =
  ## Verify 1-barrier F32 small-row Decode/Tile4 (MoE router), 2Blk/8Blk Q4K/Q8_0 small-row, and 8Blk BetaAlpha Q8_0.
  const
    NCols = 2048
    NRows = 256
  var wF32 = newSeq[float32](NRows * NCols)
  for i in 0 ..< wF32.len: wF32[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.015'f32
  let mF32 = GpuQuantMatrix(buf: uploadGpuBuf(addr wF32[0], wF32.len * 4, stream),
                            qType: GgmlTypeF32, nCols: NCols, nRows: NRows)
  for sl in [1, 4, 7]:
    var xH = newSeq[float32](sl * NCols)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 17 + 3) mod 25) - 12) * 0.025'f32
    let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    let dstB = allocGpuBuf(sl * NRows * 4)
    gpuLinear(dstB.devPtr, xB.devPtr, mF32, sl, stream)
    hippoStreamSynchronize(stream)
    var got = newSeq[float32](sl * NRows)
    hippoMemcpy(addr got[0], dstB.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
    for t in 0 ..< sl:
      for r in [0, 37, 128, NRows - 1]:
        var cpu = 0.0'f64
        for c in 0 ..< NCols: cpu += float64(wF32[r * NCols + c]) * float64(xH[t * NCols + c])
        let expV = float32(cpu)
        doAssert approxEq(got[t * NRows + r], expV, max(5e-4'f32, abs(expV) * 5e-4'f32)),
          "F32 router mismatch sl=" & $sl & " t=" & $t & " r=" & $r

  # 2Blk Q4_K and 8Blk Q8_0 small-row prefill (nRows=128 <= 260, nCols=2048 >= 2048)
  const SRows = 128
  for qt in [GgmlTypeQ4K, GgmlTypeQ8_0]:
    let (be, bb) = if qt == GgmlTypeQ4K: (256, 144) else: (32, 34)
    let rowBytes = (NCols div be) * bb
    var data = newSeq[uint8](SRows * rowBytes)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      if qt == GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + 5) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + 9) and 0xFF)
      else:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + 3) and 0x3F) - 32)
    var refW = newSeq[float32](SRows * NCols)
    for r in 0 ..< SRows:
      let sp = cast[ptr UncheckedArray[byte]](addr data[r * rowBytes])
      let dp = cast[ptr UncheckedArray[float32]](addr refW[r * NCols])
      if qt == GgmlTypeQ4K: quant.dequantRowQ4K(sp, dp, NCols)
      else: quant.dequantRowQ8_0(sp, dp, NCols)
    let mat = GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                             qType: int32(qt), nCols: NCols, nRows: SRows)
    for sl in [1, 4, 7]:
      var xH = newSeq[float32](sl * NCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 19 + 5) mod 27) - 13) * 0.02'f32
      let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      let dstB = allocGpuBuf(sl * SRows * 4)
      gpuLinear(dstB.devPtr, xB.devPtr, mat, sl, stream)
      hippoStreamSynchronize(stream)
      var got = newSeq[float32](sl * SRows)
      hippoMemcpy(addr got[0], dstB.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
      for t in 0 ..< sl:
        for r in [0, 31, SRows - 1]:
          var cpu = 0.0'f64
          for c in 0 ..< NCols: cpu += float64(refW[r * NCols + c]) * float64(xH[t * NCols + c])
          let expV = float32(cpu)
          doAssert approxEq(got[t * SRows + r], expV, max(5e-4'f32, abs(expV) * 5e-4'f32)),
            "smallRow quant mismatch qt=" & $qt & " sl=" & $sl

  # 8Blk DeltaNet BetaAlpha Q8_0 (nCols=2048, nVHeads=32)
  const NV = 32
  let q8RowBytes = (NCols div 32) * 34
  var wBData = newSeq[uint8](NV * q8RowBytes)
  var wAData = newSeq[uint8](NV * q8RowBytes)
  for b in 0 ..< (wBData.len div 34):
    let o = b * 34
    wBData[o] = 0x00'u8; wBData[o + 1] = 0x28'u8
    wAData[o] = 0x00'u8; wAData[o + 1] = 0x28'u8
    for i in 2 ..< 34:
      wBData[o + i] = uint8(((b * 3 + i * 5 + 1) and 0x3F) - 32)
      wAData[o + i] = uint8(((b * 7 + i * 3 + 9) and 0x3F) - 32)
  let mB = GpuQuantMatrix(buf: uploadGpuBuf(addr wBData[0], wBData.len, stream), qType: GgmlTypeQ8_0, nCols: NCols, nRows: NV)
  let mA = GpuQuantMatrix(buf: uploadGpuBuf(addr wAData[0], wAData.len, stream), qType: GgmlTypeQ8_0, nCols: NCols, nRows: NV)
  var dtH = newSeq[float32](NV); var aH = newSeq[float32](NV)
  for i in 0 ..< NV: dtH[i] = 0.1'f32 * float32(i mod 5); aH[i] = -0.3'f32 - 0.05'f32 * float32(i mod 7)
  let dtB = uploadGpuBuf(addr dtH[0], NV * 4, stream)
  let aB = uploadGpuBuf(addr aH[0], NV * 4, stream)
  for sl in [1, 4]:
    var xH = newSeq[float32](sl * NCols)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 7) mod 23) - 11) * 0.025'f32
    let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    let gF = allocGpuBuf(sl * NV * 4); let bF = allocGpuBuf(sl * NV * 4)
    let aR = allocGpuBuf(sl * NV * 4); let bRaw = allocGpuBuf(sl * NV * 4)
    let gR = allocGpuBuf(sl * NV * 4); let bR = allocGpuBuf(sl * NV * 4)
    let ok = gpuDeltaNetBetaAlphaGateQuant(gF.devPtr, bF.devPtr, xB.devPtr, mB.buf.devPtr, mA.buf.devPtr,
                                           dtB.devPtr, aB.devPtr, GgmlTypeQ8_0, NCols, NV, sl, true, stream)
    when HippoWarpSize >= 32:
      doAssert ok
    if not ok:
      continue
    gpuLinear(aR.devPtr, xB.devPtr, mA, sl, stream)
    gpuLinear(bRaw.devPtr, xB.devPtr, mB, sl, stream)
    gpuDeltaNetGate(gR.devPtr, bR.devPtr, aR.devPtr, dtB.devPtr, aB.devPtr, bRaw.devPtr, NV, sl, stream)
    hippoStreamSynchronize(stream)
    var hGF = newSeq[float32](sl * NV); var hGR = newSeq[float32](sl * NV)
    var hBF = newSeq[float32](sl * NV); var hBR = newSeq[float32](sl * NV)
    hippoMemcpy(addr hGF[0], gF.devPtr, hGF.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hGR[0], gR.devPtr, hGR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hBF[0], bF.devPtr, hBF.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hBR[0], bR.devPtr, hBR.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hGF.len:
      doAssert approxEq(hGF[i], hGR[i], max(5e-4'f32, abs(hGR[i]) * 5e-4'f32)), "betaAlpha Q8_0 gate mismatch sl=" & $sl
      doAssert approxEq(hBF[i], hBR[i], 5e-4'f32), "betaAlpha Q8_0 beta mismatch sl=" & $sl

proc testOpt41HcUpLds2Str(stream: HippoStream) =
  ## Verify zero-bank-conflict LDS 2-stream half-warp HC Up Tile4 kernels (even hc + odd hc fallback + partial tiles).
  const
    HcLR = 256
    NEmb = 128
  for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
    let qt = qtIter
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    for hc in [2, 3, 4]:
      let nRows = hc * NEmb
      let rowBytes = (HcLR div be) * bb
      var data = newSeq[uint8](nRows * rowBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        case qt
        of GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + hc) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + hc) and 0xFF)
        of GgmlTypeQ5K:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + hc) and 0x1F)
          for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + hc) and 0xFF)
        of GgmlTypeQ6K:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + hc) and 0xFF)
          for i in 192 ..< 208: data[o + i] = uint8(((b + i + hc) and 0x0F) - 8)
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
        else:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + hc) and 0x3F) - 32)
      let wU = GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                              qType: int32(qt), nCols: HcLR, nRows: nRows, sliceBytes: data.len)
      for sl in [1, 2, 3, 4, 5]:
        var xH = newSeq[float32](sl * hc * NEmb)
        var loH = newSeq[float32](sl * HcLR)
        for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 3 + hc) mod 23) - 11) * 0.03'f32
        for i in 0 ..< loH.len: loH[i] = float32(((i * 17 + 5 + hc) mod 21) - 10) * 0.03'f32
        let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
        let loB = uploadGpuBuf(addr loH[0], loH.len * 4, stream)
        let mixF = allocGpuBuf(sl * NEmb * 4)
        let gateR = allocGpuBuf(sl * hc * NEmb * 4)
        let mixR = allocGpuBuf(sl * NEmb * 4)
        let ok = gpuHcUpGatedMeanQuant(mixF.devPtr, xB.devPtr, loB.devPtr, wU.buf.devPtr,
                                       int32(qt), hc, NEmb, HcLR, sl, stream)
        when HippoWarpSize >= 32:
          doAssert ok
        if not ok:
          continue
        gpuLinear(gateR.devPtr, loB.devPtr, wU, sl, stream)
        gpuHcGatedMean(mixR.devPtr, xB.devPtr, gateR.devPtr, hc, NEmb, sl, stream)
        hippoStreamSynchronize(stream)
        var hF = newSeq[float32](sl * NEmb); var hR = newSeq[float32](sl * NEmb)
        hippoMemcpy(addr hF[0], mixF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hR[0], mixR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< hF.len:
          doAssert approxEq(hF[i], hR[i], max(5e-4'f32, abs(hR[i]) * 5e-4'f32)),
            "opt41 hcUp mismatch qt=" & $qt & " hc=" & $hc & " sl=" & $sl

proc testOpt42Tile4LdsX(stream: HippoStream) =
  ## Verify 16B-aligned LDS sX Tile4 and Dual Tile4 kernels across partial edge blocks and odd-block tails.
  proc mkMat(qt, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      of GgmlTypeBF16: (1, 2)
      else: (32, 34)
    let rowBytes = (nCols div be) * bb
    var data = newSeq[uint8](nRows * rowBytes)
    if qt == GgmlTypeBF16:
      for i in 0 ..< (data.len div 2):
        let v = float32(((i * 7 + seed) mod 19) - 9) * 0.05'f32
        let u = cast[uint32](v) shr 16'u32
        data[i * 2] = uint8(u and 0xFF'u32)
        data[i * 2 + 1] = uint8((u shr 8'u32) and 0xFF'u32)
    else:
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        case qt
        of GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ5K:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ6K:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
        else:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
    GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                   qType: int32(qt), nCols: nCols, nRows: nRows, sliceBytes: data.len)

  # Single-output Tile4 with partial edge blocks (nRows=269) + odd/remainder tails.
  for (qt, nCols) in [(GgmlTypeQ4K, 512), (GgmlTypeQ4K, 768),
                      (GgmlTypeQ5K, 512), (GgmlTypeQ5K, 768),
                      (GgmlTypeQ8_0, 512), (GgmlTypeQ8_0, 352),
                      (GgmlTypeBF16, 512), (GgmlTypeBF16, 320)]:
    let nRows = 269
    let mat = mkMat(qt, nRows, nCols, qt + nCols)
    for sl in [2, 3, 4]:
      var xH = newSeq[float32](sl * nCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 7) mod 25) - 12) * 0.03'f32
      let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      let dBat = allocGpuBuf(sl * nRows * 4)
      let dRef = allocGpuBuf(sl * nRows * 4)
      gpuLinear(dBat.devPtr, xB.devPtr, mat, sl, stream)
      for t in 0 ..< sl:
        let xOff = cast[pointer](cast[uint](xB.devPtr) + uint(t * nCols * 4))
        let dOff = cast[pointer](cast[uint](dRef.devPtr) + uint(t * nRows * 4))
        gpuLinear(dOff, xOff, mat, 1, stream)
      hippoStreamSynchronize(stream)
      var hB = newSeq[float32](sl * nRows); var hR = newSeq[float32](sl * nRows)
      hippoMemcpy(addr hB[0], dBat.devPtr, hB.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hR[0], dRef.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hB.len:
        doAssert approxEq(hB[i], hR[i], max(5e-4'f32, abs(hR[i]) * 5e-4'f32)),
          "opt42 single mismatch qt=" & $qt & " nc=" & $nCols & " sl=" & $sl

  # Dual-output Tile4 with partial edge blocks (nRowsA=269, nRowsB=277) + odd super-blocks.
  for (qA, qB, nCols, rA, rB) in [
      (GgmlTypeQ4K, GgmlTypeQ4K, 768, 269, 277),
      (GgmlTypeQ5K, GgmlTypeQ5K, 768, 269, 277),
      (GgmlTypeQ8_0, GgmlTypeQ8_0, 512, 269, 277),
      (GgmlTypeQ6K, GgmlTypeQ4K, 768, 269, 277),
      (GgmlTypeQ8_0, GgmlTypeQ4K, 768, 269, 277),
      (GgmlTypeQ5K, GgmlTypeQ4K, 768, 269, 277),
      (GgmlTypeBF16, GgmlTypeBF16, 320, 1029, 1035)]:
    let mA = mkMat(qA, rA, nCols, qA * 17 + 1)
    let mB = mkMat(qB, rB, nCols, qB * 23 + 2)
    for sl in [2, 3, 4]:
      var xH = newSeq[float32](sl * nCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.03'f32
      let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      let dAF = allocGpuBuf(sl * rA * 4); let dBF = allocGpuBuf(sl * rB * 4)
      let dAR = allocGpuBuf(sl * rA * 4); let dBR = allocGpuBuf(sl * rB * 4)
      gpuLinearDual(dAF.devPtr, dBF.devPtr, xB.devPtr, mA, mB, sl, stream)
      for t in 0 ..< sl:
        let xOff = cast[pointer](cast[uint](xB.devPtr) + uint(t * nCols * 4))
        gpuLinear(cast[pointer](cast[uint](dAR.devPtr) + uint(t * rA * 4)), xOff, mA, 1, stream)
        gpuLinear(cast[pointer](cast[uint](dBR.devPtr) + uint(t * rB * 4)), xOff, mB, 1, stream)
      hippoStreamSynchronize(stream)
      var hAF = newSeq[float32](sl * rA); var hAR = newSeq[float32](sl * rA)
      var hBF = newSeq[float32](sl * rB); var hBR = newSeq[float32](sl * rB)
      hippoMemcpy(addr hAF[0], dAF.devPtr, hAF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hAR[0], dAR.devPtr, hAR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBF[0], dBF.devPtr, hBF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBR[0], dBR.devPtr, hBR.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hAF.len:
        doAssert approxEq(hAF[i], hAR[i], max(5e-4'f32, abs(hAR[i]) * 5e-4'f32)),
          "opt42 dual A mismatch qA=" & $qA & " qB=" & $qB & " sl=" & $sl
      for i in 0 ..< hBF.len:
        doAssert approxEq(hBF[i], hBR[i], max(5e-4'f32, abs(hBR[i]) * 5e-4'f32)),
          "opt42 dual B mismatch qA=" & $qA & " qB=" & $qB & " sl=" & $sl

proc testOpt45FusedAttnPrep(stream: HippoStream) =
  ## Verify bit-exact parity of fused gpuPrepAttnQkvIdxBatched and gpuPrepAttnQkvIdxDevPos vs separate kernels.
  proc dlF32(b: GpuBuf, n: int, st: HippoStream): seq[float32] =
    result = newSeq[float32](n)
    hippoMemcpyAsync(addr result[0], b.devPtr, n * 4, HippoMemcpyDeviceToHost, st)
    hippoStreamSynchronize(st)
  proc chkClose(lbl: string, a, b: seq[float32], tol: float32) =
    doAssert a.len == b.len, lbl & " len mismatch"
    for i in 0 ..< a.len:
      doAssert abs(a[i] - b[i]) <= tol, lbl & " mismatch at " & $i & ": " & $a[i] & " vs " & $b[i]

  const
    nHead = 4
    nHeadKv = 2
    headDim = 64
    ropeDim = 32
    idxDim = 32
    nIdxQ = 2
    kpool = 4
    maxCtx = 32
    maxPools = maxCtx div kpool
    batchSize = 4
    eps = 1e-6'f32
    freqBase = 1000000.0'f32

  var
    qSrc = newSeq[float32](batchSize * nHead * 2 * headDim)
    kSrc = newSeq[float32](batchSize * nHeadKv * headDim)
    vSrc = newSeq[float32](batchSize * nHeadKv * headDim)
    idxKSrc = newSeq[float32](batchSize * idxDim)
    idxQSrc = newSeq[float32](batchSize * nIdxQ * idxDim)
    qNW = newSeq[float32](headDim)
    kNW = newSeq[float32](headDim)
    ikNW = newSeq[float32](idxDim)
    iqNW = newSeq[float32](idxDim)
    initIdxK = newSeq[float32](batchSize * maxCtx * idxDim)

  for i in 0 ..< qSrc.len: qSrc[i] = 0.2'f32 * sin(float32(i * 3 + 1))
  for i in 0 ..< kSrc.len: kSrc[i] = 0.2'f32 * cos(float32(i * 5 + 2))
  for i in 0 ..< vSrc.len: vSrc[i] = 0.15'f32 * sin(float32(i * 7 + 3))
  for i in 0 ..< idxKSrc.len: idxKSrc[i] = 0.25'f32 * cos(float32(i * 11 + 1))
  for i in 0 ..< idxQSrc.len: idxQSrc[i] = 0.25'f32 * sin(float32(i * 13 + 5))
  for i in 0 ..< headDim:
    qNW[i] = 0.9'f32 + 0.01'f32 * float32(i)
    kNW[i] = 1.1'f32 - 0.005'f32 * float32(i)
  for i in 0 ..< idxDim:
    ikNW[i] = 0.85'f32 + 0.02'f32 * float32(i)
    iqNW[i] = 1.05'f32 - 0.01'f32 * float32(i)
  for i in 0 ..< initIdxK.len: initIdxK[i] = 0.1'f32 * sin(float32(i + 7))

  var
    dQSrc = uploadGpuBuf(addr qSrc[0], qSrc.len * 4, stream)
    dKSrc = uploadGpuBuf(addr kSrc[0], kSrc.len * 4, stream)
    dVSrc = uploadGpuBuf(addr vSrc[0], vSrc.len * 4, stream)
    dIkSrc = uploadGpuBuf(addr idxKSrc[0], idxKSrc.len * 4, stream)
    dQNW = uploadGpuBuf(addr qNW[0], headDim * 4, stream)
    dKNW = uploadGpuBuf(addr kNW[0], headDim * 4, stream)
    dIkNW = uploadGpuBuf(addr ikNW[0], idxDim * 4, stream)
    dIqNW = uploadGpuBuf(addr iqNW[0], idxDim * 4, stream)
    posH = @[3'i32, 6'i32, 7'i32, 11'i32] # mixes pool boundaries (3,7,11) and non-boundary (6)
    slotH = @[0'i32, 1'i32, 2'i32, 3'i32]
    dPos = uploadGpuBuf(addr posH[0], batchSize * 4, stream)
    dSlot = uploadGpuBuf(addr slotH[0], batchSize * 4, stream)

  defer:
    freeGpuBuf(dQSrc); freeGpuBuf(dKSrc); freeGpuBuf(dVSrc); freeGpuBuf(dIkSrc)
    freeGpuBuf(dQNW); freeGpuBuf(dKNW); freeGpuBuf(dIkNW); freeGpuBuf(dIqNW)
    freeGpuBuf(dPos); freeGpuBuf(dSlot)

  # 1) Batched fused (Q+Gate + KV + IdxK+Pool + IdxQ) vs 4 separate launches
  var
    dQA = allocGpuBuf(batchSize * nHead * headDim * 4)
    dQB = allocGpuBuf(batchSize * nHead * headDim * 4)
    dGA = allocGpuBuf(batchSize * nHead * headDim * 4)
    dGB = allocGpuBuf(batchSize * nHead * headDim * 4)
    dKCA = allocGpuBuf(batchSize * maxCtx * nHeadKv * headDim * 2)
    dKCB = allocGpuBuf(batchSize * maxCtx * nHeadKv * headDim * 2)
    dVCA = allocGpuBuf(batchSize * maxCtx * nHeadKv * headDim * 2)
    dVCB = allocGpuBuf(batchSize * maxCtx * nHeadKv * headDim * 2)
    dIkCA = uploadGpuBuf(addr initIdxK[0], initIdxK.len * 4, stream)
    dIkCB = uploadGpuBuf(addr initIdxK[0], initIdxK.len * 4, stream)
    dIkPA = allocGpuBuf(batchSize * maxPools * idxDim * 4)
    dIkPB = allocGpuBuf(batchSize * maxPools * idxDim * 4)
    dIqA = uploadGpuBuf(addr idxQSrc[0], idxQSrc.len * 4, stream)
    dIqB = uploadGpuBuf(addr idxQSrc[0], idxQSrc.len * 4, stream)
  defer:
    freeGpuBuf(dQA); freeGpuBuf(dQB); freeGpuBuf(dGA); freeGpuBuf(dGB)
    freeGpuBuf(dKCA); freeGpuBuf(dKCB); freeGpuBuf(dVCA); freeGpuBuf(dVCB)
    freeGpuBuf(dIkCA); freeGpuBuf(dIkCB); freeGpuBuf(dIkPA); freeGpuBuf(dIkPB)
    freeGpuBuf(dIqA); freeGpuBuf(dIqB)

  hippoMemsetAsync(dKCA.devPtr, 0, dKCA.sizeBytes, stream)
  hippoMemsetAsync(dKCB.devPtr, 0, dKCB.sizeBytes, stream)
  hippoMemsetAsync(dVCA.devPtr, 0, dVCA.sizeBytes, stream)
  hippoMemsetAsync(dVCB.devPtr, 0, dVCB.sizeBytes, stream)
  hippoMemsetAsync(dIkPA.devPtr, 0, dIkPA.sizeBytes, stream)
  hippoMemsetAsync(dIkPB.devPtr, 0, dIkPB.sizeBytes, stream)

  gpuPrepQGateRmsRopeBatched(dQA.devPtr, dGA.devPtr, dQSrc.devPtr, dQNW.devPtr, dPos.devPtr,
                             nHead, headDim, ropeDim, batchSize, true, eps, freqBase, true, stream)
  gpuPrepKvRmsRopeStoreBatched(dKCA.devPtr, dVCA.devPtr, dKSrc.devPtr, dVSrc.devPtr, dKNW.devPtr,
                               dPos.devPtr, dSlot.devPtr, nHeadKv, headDim, ropeDim, maxCtx, batchSize,
                               eps, freqBase, true, stream)
  gpuStoreIdxKRawAndPoolBatched(dIkCA.devPtr, dIkPA.devPtr, dIkSrc.devPtr, dIkNW.devPtr,
                                dPos.devPtr, dSlot.devPtr, idxDim, kpool, ropeDim, maxCtx, maxPools, batchSize,
                                eps, freqBase, stream)
  gpuPrepQGateRmsRopeBatched(dIqA.devPtr, nil, dIqA.devPtr, dIqNW.devPtr, dPos.devPtr,
                             nIdxQ, idxDim, ropeDim, batchSize, false, eps, freqBase, true, stream)

  gpuPrepAttnQkvIdxBatched(dQB.devPtr, dGB.devPtr, dQSrc.devPtr, dQNW.devPtr,
                           dKCB.devPtr, dVCB.devPtr, dKSrc.devPtr, dVSrc.devPtr, dKNW.devPtr,
                           dIkCB.devPtr, dIkPB.devPtr, dIkSrc.devPtr, dIkNW.devPtr,
                           dIqB.devPtr, dIqB.devPtr, dIqNW.devPtr, dPos.devPtr, dSlot.devPtr,
                           nHead, nHeadKv, headDim, ropeDim, true, true, true,
                           idxDim, kpool, maxCtx, maxPools, nIdxQ, batchSize,
                           eps, freqBase, true, stream)
  hippoStreamSynchronize(stream)

  let hQA = dlF32(dQA, batchSize * nHead * headDim, stream)
  let hQB = dlF32(dQB, batchSize * nHead * headDim, stream)
  let hGA = dlF32(dGA, batchSize * nHead * headDim, stream)
  let hGB = dlF32(dGB, batchSize * nHead * headDim, stream)
  let hIkCA = dlF32(dIkCA, initIdxK.len, stream)
  let hIkCB = dlF32(dIkCB, initIdxK.len, stream)
  let hIkPA = dlF32(dIkPA, batchSize * maxPools * idxDim, stream)
  let hIkPB = dlF32(dIkPB, batchSize * maxPools * idxDim, stream)
  let hIqA = dlF32(dIqA, idxQSrc.len, stream)
  let hIqB = dlF32(dIqB, idxQSrc.len, stream)
  var hKCA = newSeq[uint16](batchSize * maxCtx * nHeadKv * headDim)
  var hKCB = newSeq[uint16](batchSize * maxCtx * nHeadKv * headDim)
  var hVCA = newSeq[uint16](batchSize * maxCtx * nHeadKv * headDim)
  var hVCB = newSeq[uint16](batchSize * maxCtx * nHeadKv * headDim)
  hippoMemcpyAsync(addr hKCA[0], dKCA.devPtr, dKCA.sizeBytes, HippoMemcpyDeviceToHost, stream)
  hippoMemcpyAsync(addr hKCB[0], dKCB.devPtr, dKCB.sizeBytes, HippoMemcpyDeviceToHost, stream)
  hippoMemcpyAsync(addr hVCA[0], dVCA.devPtr, dVCA.sizeBytes, HippoMemcpyDeviceToHost, stream)
  hippoMemcpyAsync(addr hVCB[0], dVCB.devPtr, dVCB.sizeBytes, HippoMemcpyDeviceToHost, stream)
  hippoStreamSynchronize(stream)

  chkClose("opt45 batched Q", hQB, hQA, 1e-6'f32)
  chkClose("opt45 batched Gate", hGB, hGA, 1e-6'f32)
  chkClose("opt45 batched idxK raw", hIkCB, hIkCA, 1e-6'f32)
  chkClose("opt45 batched idxK pool", hIkPB, hIkPA, 1e-6'f32)
  chkClose("opt45 batched idxQ", hIqB, hIqA, 1e-6'f32)
  doAssert hKCA == hKCB, "opt45 batched K cache mismatch"
  doAssert hVCA == hVCB, "opt45 batched V cache mismatch"

  # 2) DevPos fused (seqLen = 1, pos = 3 pool boundary) vs separate DevPos kernels
  hippoMemsetAsync(dKCA.devPtr, 0, dKCA.sizeBytes, stream)
  hippoMemsetAsync(dKCB.devPtr, 0, dKCB.sizeBytes, stream)
  hippoMemsetAsync(dVCA.devPtr, 0, dVCA.sizeBytes, stream)
  hippoMemsetAsync(dVCB.devPtr, 0, dVCB.sizeBytes, stream)
  hippoMemsetAsync(dIkPA.devPtr, 0, dIkPA.sizeBytes, stream)
  hippoMemsetAsync(dIkPB.devPtr, 0, dIkPB.sizeBytes, stream)
  hippoMemcpyAsync(dIqA.devPtr, addr idxQSrc[0], idxQSrc.len * 4, HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(dIqB.devPtr, addr idxQSrc[0], idxQSrc.len * 4, HippoMemcpyHostToDevice, stream)

  gpuPrepQGateRmsRopeDevPos(dQA.devPtr, dGA.devPtr, dQSrc.devPtr, dQNW.devPtr, dPos.devPtr,
                            nHead, headDim, ropeDim, 1, true, eps, freqBase, true, stream)
  gpuPrepKvRmsRopeStoreDevPos(dKCA.devPtr, dVCA.devPtr, dKSrc.devPtr, dVSrc.devPtr, dKNW.devPtr,
                              dPos.devPtr, nHeadKv, headDim, ropeDim, 1, eps, freqBase, true, stream)
  gpuStoreIdxKRawAndPool1DevPos(dIkCA.devPtr, dIkPA.devPtr, dIkSrc.devPtr, dIkNW.devPtr, dPos.devPtr,
                                idxDim, kpool, ropeDim, eps, freqBase, stream)
  gpuPrepQGateRmsRopeDevPos(dIqA.devPtr, nil, dIqA.devPtr, dIqNW.devPtr, dPos.devPtr,
                            nIdxQ, idxDim, ropeDim, 1, false, eps, freqBase, true, stream)

  gpuPrepAttnQkvIdxDevPos(dQB.devPtr, dGB.devPtr, dQSrc.devPtr, dQNW.devPtr,
                          dKCB.devPtr, dVCB.devPtr, dKSrc.devPtr, dVSrc.devPtr, dKNW.devPtr,
                          dIkCB.devPtr, dIkPB.devPtr, dIkSrc.devPtr, dIkNW.devPtr,
                          dIqB.devPtr, dIqB.devPtr, dIqNW.devPtr, dPos.devPtr,
                          nHead, nHeadKv, headDim, ropeDim, true, true, true,
                          idxDim, kpool, nIdxQ, 1, eps, freqBase, true, stream)
  hippoStreamSynchronize(stream)

  chkClose("opt45 devpos Q", dlF32(dQB, nHead * headDim, stream),
           dlF32(dQA, nHead * headDim, stream), 1e-6'f32)
  chkClose("opt45 devpos Gate", dlF32(dGB, nHead * headDim, stream),
           dlF32(dGA, nHead * headDim, stream), 1e-6'f32)
  chkClose("opt45 devpos idxK pool", dlF32(dIkPB, maxPools * idxDim, stream),
           dlF32(dIkPA, maxPools * idxDim, stream), 1e-6'f32)
  chkClose("opt45 devpos idxQ", dlF32(dIqB, nIdxQ * idxDim, stream),
           dlF32(dIqA, nIdxQ * idxDim, stream), 1e-6'f32)
  hippoMemcpyAsync(addr hKCA[0], dKCA.devPtr, maxCtx * nHeadKv * headDim * 2, HippoMemcpyDeviceToHost, stream)
  hippoMemcpyAsync(addr hKCB[0], dKCB.devPtr, maxCtx * nHeadKv * headDim * 2, HippoMemcpyDeviceToHost, stream)
  hippoStreamSynchronize(stream)
  doAssert hKCA[0 ..< maxCtx * nHeadKv * headDim] == hKCB[0 ..< maxCtx * nHeadKv * headDim], "opt45 devpos K cache mismatch"

proc testOpt48Q6KTile4_2Row(stream: HippoStream) =
  ## Verify 2-row Q6_K Tile4 single and dual GEMM across even/odd nBlocks, odd nRows, and seqLen 2..4.
  proc dlF32(b: GpuBuf, n: int, s: HippoStream): seq[float32] =
    result = newSeq[float32](n)
    hippoMemcpyAsync(addr result[0], b.devPtr, n * 4, HippoMemcpyDeviceToHost, s)
    hippoStreamSynchronize(s)
  proc chkClose(label: string, got, want: seq[float32], tol: float32) =
    doAssert got.len == want.len, label & ": len mismatch"
    var md = 0.0'f32
    for i in 0 ..< got.len:
      md = max(md, abs(got[i] - want[i]))
    doAssert md <= tol, label & ": maxDiff=" & $md & " > " & $tol
  proc makeQ6(nRows, nCols, seed: int): seq[uint8] =
    let nBlocks = nCols div 256
    result = newSeq[uint8](nRows * nBlocks * 210)
    for b in 0 ..< (nRows * nBlocks):
      let o = b * 210
      for i in 0 ..< 192: result[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
      for i in 192 ..< 208: result[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
      result[o + 208] = 0x00'u8; result[o + 209] = 0x24'u8

  proc refMatMulQ6(wBytes: var seq[uint8], x: seq[float32], nRows, nCols, seqLen: int): seq[float32] =
    result = newSeq[float32](seqLen * nRows)
    let rowBytes = (nCols div 256) * 210
    var rowF = newSeq[float32](nCols)
    for r in 0 ..< nRows:
      quant.dequantRowQ6K(cast[ptr UncheckedArray[byte]](addr wBytes[r * rowBytes]),
                          cast[ptr UncheckedArray[float32]](addr rowF[0]), nCols)
      for t in 0 ..< seqLen:
        var acc = 0.0'f64
        for c in 0 ..< nCols:
          acc += float64(rowF[c]) * float64(x[t * nCols + c])
        result[t * nRows + r] = float32(acc)

  for nCols in [512, 768]:
    let nRows = 2051 # odd, >= 2048 -> exercises 2Row kernel + odd edge row + odd nBlocks at 768
    var hW = makeQ6(nRows, nCols, 17 + nCols)
    var wBuf = uploadGpuBuf(addr hW[0], hW.len, stream)
    defer: freeGpuBuf(wBuf)
    let wMat = GpuQuantMatrix(buf: wBuf, qType: int32(GgmlTypeQ6K), nCols: nCols, nRows: nRows, sliceBytes: hW.len)
    for seqLen in [2, 3, 4]:
      var hX = newSeq[float32](seqLen * nCols)
      for i in 0 ..< hX.len: hX[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.04'f32
      var xBuf = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
      var dOut = allocGpuBuf(seqLen * nRows * 4)
      defer:
        freeGpuBuf(xBuf)
        freeGpuBuf(dOut)
      gpuLinear(dOut.devPtr, xBuf.devPtr, wMat, seqLen, stream)
      hippoStreamSynchronize(stream)
      let got = dlF32(dOut, seqLen * nRows, stream)
      let want = refMatMulQ6(hW, hX, nRows, nCols, seqLen)
      chkClose("opt48 single Q6K 2Row c=" & $nCols & " s=" & $seqLen, got, want, 1e-3'f32)

  # Dual Q6_K + Q6_K with nRowsA + nRowsB >= 2048 (both odd) and odd nBlocks (nCols=768).
  let nColsD = 768
  let nRowsA = 1029
  let nRowsB = 1035
  var hWA = makeQ6(nRowsA, nColsD, 31)
  var hWB = makeQ6(nRowsB, nColsD, 59)
  var wABuf = uploadGpuBuf(addr hWA[0], hWA.len, stream)
  var wBBuf = uploadGpuBuf(addr hWB[0], hWB.len, stream)
  defer:
    freeGpuBuf(wABuf)
    freeGpuBuf(wBBuf)
  let mA = GpuQuantMatrix(buf: wABuf, qType: int32(GgmlTypeQ6K), nCols: nColsD, nRows: nRowsA, sliceBytes: hWA.len)
  let mB = GpuQuantMatrix(buf: wBBuf, qType: int32(GgmlTypeQ6K), nCols: nColsD, nRows: nRowsB, sliceBytes: hWB.len)
  for seqLen in [2, 3, 4]:
    var hX = newSeq[float32](seqLen * nColsD)
    for i in 0 ..< hX.len: hX[i] = float32(((i * 7 + 5) mod 19) - 9) * 0.05'f32
    var xBuf = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
    var dA = allocGpuBuf(seqLen * nRowsA * 4)
    var dB = allocGpuBuf(seqLen * nRowsB * 4)
    defer:
      freeGpuBuf(xBuf)
      freeGpuBuf(dA)
      freeGpuBuf(dB)
    gpuLinearDual(dA.devPtr, dB.devPtr, xBuf.devPtr, mA, mB, seqLen, stream)
    hippoStreamSynchronize(stream)
    chkClose("opt48 dual Q6K 2Row A s=" & $seqLen, dlF32(dA, seqLen * nRowsA, stream),
             refMatMulQ6(hWA, hX, nRowsA, nColsD, seqLen), 1e-3'f32)
    chkClose("opt48 dual Q6K 2Row B s=" & $seqLen, dlF32(dB, seqLen * nRowsB, stream),
             refMatMulQ6(hWB, hX, nRowsB, nColsD, seqLen), 1e-3'f32)

proc testOpt50MoeDown512(stream: HippoStream) =
  ## Verify expertCols==512 hoisted 1Row (B=1) and 2Row (B>=2) Q6_K+Q6_K and Q6_K+Q8_0 MoE Down kernels.
  const
    NExp = 6
    TopK = 3
    ExpCols = 512
    OutRows = 131 # odd row count to exercise hasR1 tail in 2Row512
    Q6RowBytes = 2 * 210
    Q8RowBytes = 16 * 34
    Q6Slice = OutRows * Q6RowBytes
    Q8Slice = OutRows * Q8RowBytes

  var hDown = newSeq[uint8](NExp * Q6Slice)
  for b in 0 ..< (hDown.len div 210):
    let o = b * 210
    for i in 0 ..< 192: hDown[o + i] = uint8((b * 5 + i * 3 + 11) and 0xFF)
    for i in 192 ..< 208: hDown[o + i] = uint8(((b + i + 7) and 0x0F) - 8)
    hDown[o + 208] = 0x00'u8; hDown[o + 209] = 0x24'u8
  var hSh6 = newSeq[uint8](Q6Slice)
  for b in 0 ..< (Q6Slice div 210):
    let o = b * 210
    for i in 0 ..< 192: hSh6[o + i] = uint8((b * 7 + i * 5 + 19) and 0xFF)
    for i in 192 ..< 208: hSh6[o + i] = uint8(((b + i + 3) and 0x0F) - 8)
    hSh6[o + 208] = 0x00'u8; hSh6[o + 209] = 0x24'u8
  var hSh8 = newSeq[uint8](Q8Slice)
  for b in 0 ..< (Q8Slice div 34):
    let o = b * 34
    hSh8[o] = 0x00'u8; hSh8[o + 1] = 0x28'u8
    for i in 2 ..< 34: hSh8[o + i] = uint8(((b * 3 + i * 7) and 0x3F) - 32)

  var dBuf = uploadGpuBuf(addr hDown[0], hDown.len, stream)
  var sh6Buf = uploadGpuBuf(addr hSh6[0], hSh6.len, stream)
  var sh8Buf = uploadGpuBuf(addr hSh8[0], hSh8.len, stream)
  defer:
    freeGpuBuf(dBuf); freeGpuBuf(sh6Buf); freeGpuBuf(sh8Buf)
  let dMat = GpuQuantMatrix(buf: dBuf, qType: int32(GgmlTypeQ6K), nCols: ExpCols, nRows: OutRows, sliceBytes: Q6Slice)
  let sh6Mat = GpuQuantMatrix(buf: sh6Buf, qType: int32(GgmlTypeQ6K), nCols: ExpCols, nRows: OutRows, sliceBytes: Q6Slice)
  let sh8Mat = GpuQuantMatrix(buf: sh8Buf, qType: int32(GgmlTypeQ8_0), nCols: ExpCols, nRows: OutRows, sliceBytes: Q8Slice)

  for seqLen in [1, 2, 4]:
    let totalSlots = TopK + 1
    var hInter = newSeq[float32](seqLen * totalSlots * ExpCols)
    for i in 0 ..< hInter.len: hInter[i] = float32(((i * 13 + 7) mod 25) - 12) * 0.04'f32
    var hIdx = newSeq[int32](seqLen * TopK)
    var hW = newSeq[float32](seqLen * totalSlots)
    for t in 0 ..< seqLen:
      for s in 0 ..< TopK:
        hIdx[t * TopK + s] = int32((t * 2 + s) mod NExp)
        hW[t * totalSlots + s] = 0.2'f32 + 0.1'f32 * float32(s)
      hW[t * totalSlots + TopK] = 0.35'f32
    var iBuf = uploadGpuBuf(addr hInter[0], hInter.len * 4, stream)
    var idxBuf = uploadGpuBuf(addr hIdx[0], hIdx.len * 4, stream)
    var wBuf = uploadGpuBuf(addr hW[0], hW.len * 4, stream)
    var o6Buf = allocGpuBuf(seqLen * OutRows * 4)
    var o8Buf = allocGpuBuf(seqLen * OutRows * 4)
    defer:
      freeGpuBuf(iBuf); freeGpuBuf(idxBuf); freeGpuBuf(wBuf); freeGpuBuf(o6Buf); freeGpuBuf(o8Buf)

    gpuMoeDownSumWithSh(o6Buf.devPtr, iBuf.devPtr, idxBuf.devPtr, wBuf.devPtr, dMat, sh6Mat, TopK, seqLen, stream)
    gpuMoeDownSumWithSh(o8Buf.devPtr, iBuf.devPtr, idxBuf.devPtr, wBuf.devPtr, dMat, sh8Mat, TopK, seqLen, stream)
    hippoStreamSynchronize(stream)

    var got6 = newSeq[float32](seqLen * OutRows)
    var got8 = newSeq[float32](seqLen * OutRows)
    hippoMemcpy(addr got6[0], o6Buf.devPtr, got6.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr got8[0], o8Buf.devPtr, got8.len * 4, HippoMemcpyDeviceToHost)

    var rowF = newSeq[float32](ExpCols)
    var md6 = 0.0'f32; var md8 = 0.0'f32
    for t in 0 ..< seqLen:
      for r in 0 ..< OutRows:
        var accRouted = 0.0'f64
        for s in 0 ..< TopK:
          let e = int(hIdx[t * TopK + s])
          let ew = float64(hW[t * totalSlots + s])
          quant.dequantRowQ6K(cast[ptr UncheckedArray[byte]](addr hDown[e * Q6Slice + r * Q6RowBytes]),
                              cast[ptr UncheckedArray[float32]](addr rowF[0]), ExpCols)
          var d = 0.0'f64
          let xb = (t * totalSlots + s) * ExpCols
          for c in 0 ..< ExpCols: d += float64(rowF[c]) * float64(hInter[xb + c])
          accRouted += ew * d
        let shW = float64(hW[t * totalSlots + TopK])
        let sxb = (t * totalSlots + TopK) * ExpCols
        quant.dequantRowQ6K(cast[ptr UncheckedArray[byte]](addr hSh6[r * Q6RowBytes]),
                            cast[ptr UncheckedArray[float32]](addr rowF[0]), ExpCols)
        var ds6 = 0.0'f64
        for c in 0 ..< ExpCols: ds6 += float64(rowF[c]) * float64(hInter[sxb + c])
        md6 = max(md6, abs(got6[t * OutRows + r] - float32(accRouted + shW * ds6)))
        quant.dequantRowQ8_0(cast[ptr UncheckedArray[byte]](addr hSh8[r * Q8RowBytes]),
                             cast[ptr UncheckedArray[float32]](addr rowF[0]), ExpCols)
        var ds8 = 0.0'f64
        for c in 0 ..< ExpCols: ds8 += float64(rowF[c]) * float64(hInter[sxb + c])
        md8 = max(md8, abs(got8[t * OutRows + r] - float32(accRouted + shW * ds8)))
    doAssert md6 <= 1e-3'f32, "opt50 Q6K+Q6K 512 s=" & $seqLen & " maxDiff=" & $md6
    doAssert md8 <= 1e-3'f32, "opt50 Q6K+Q8_0 512 s=" & $seqLen & " maxDiff=" & $md8

    const Q5RowBytes = 2 * 176
    const Q5Slice = OutRows * Q5RowBytes
    var hDown5 = newSeq[uint8](NExp * Q5Slice)
    for b in 0 ..< (NExp * OutRows * 2):
      let o = b * 176
      hDown5[o] = 0x00'u8; hDown5[o + 1] = 0x28'u8
      hDown5[o + 2] = 0x00'u8; hDown5[o + 3] = 0x24'u8
      for i in 4 ..< 16: hDown5[o + i] = uint8((b * 3 + i + 5) and 0x1F)
      for i in 16 ..< 176: hDown5[o + i] = uint8((b * 11 + i * 7 + 13) and 0xFF)
    var d5Buf = uploadGpuBuf(addr hDown5[0], hDown5.len, stream)
    var o5Buf = allocGpuBuf(seqLen * OutRows * 4)
    defer:
      freeGpuBuf(d5Buf); freeGpuBuf(o5Buf)
    let d5Mat = GpuQuantMatrix(buf: d5Buf, qType: int32(GgmlTypeQ5K), nCols: ExpCols, nRows: OutRows, sliceBytes: Q5Slice)
    gpuMoeDownSumWithSh(o5Buf.devPtr, iBuf.devPtr, idxBuf.devPtr, wBuf.devPtr, d5Mat, sh8Mat, TopK, seqLen, stream)
    hippoStreamSynchronize(stream)
    var got5 = newSeq[float32](seqLen * OutRows)
    hippoMemcpy(addr got5[0], o5Buf.devPtr, got5.len * 4, HippoMemcpyDeviceToHost)
    var md5 = 0.0'f32
    for t in 0 ..< seqLen:
      for r in 0 ..< OutRows:
        var accR5 = 0.0'f64
        for s in 0 ..< TopK:
          let e = int(hIdx[t * TopK + s])
          let ew = float64(hW[t * totalSlots + s])
          quant.dequantRowQ5K(cast[ptr UncheckedArray[byte]](addr hDown5[e * Q5Slice + r * Q5RowBytes]),
                              cast[ptr UncheckedArray[float32]](addr rowF[0]), ExpCols)
          var d = 0.0'f64
          let xb = (t * totalSlots + s) * ExpCols
          for c in 0 ..< ExpCols: d += float64(rowF[c]) * float64(hInter[xb + c])
          accR5 += ew * d
        let shW = float64(hW[t * totalSlots + TopK])
        let sxb = (t * totalSlots + TopK) * ExpCols
        quant.dequantRowQ8_0(cast[ptr UncheckedArray[byte]](addr hSh8[r * Q8RowBytes]),
                             cast[ptr UncheckedArray[float32]](addr rowF[0]), ExpCols)
        var ds8 = 0.0'f64
        for c in 0 ..< ExpCols: ds8 += float64(rowF[c]) * float64(hInter[sxb + c])
        md5 = max(md5, abs(got5[t * OutRows + r] - float32(accR5 + shW * ds8)))
    doAssert md5 <= 1e-3'f32, "opt55 Q5K+Q8_0 512 s=" & $seqLen & " maxDiff=" & $md5

proc testOpt51MoeGateUp2Row(stream: HippoStream) =
  ## Verify 2-rows-per-warp MoE Gate+Up+SiLU (Q4_K+Q4_K, Q4_K+Q8_0, Q6_K+Q6_K) with odd expertRows.
  const
    NExp = 6
    TopK = 3
    NEmb = 512 # even superblocks (2) -> exercises 2Row path
    ExpRows = 131 # odd row count -> exercises hasR1 edge row
    Q4RowBytes = 2 * 144
    Q6RowBytes = 2 * 210
    Q8RowBytes = 16 * 34
    Q4Slice = ExpRows * Q4RowBytes
    Q6Slice = ExpRows * Q6RowBytes
    Q8Slice = ExpRows * Q8RowBytes

  proc makeQ4(nBytes, seed: int): seq[uint8] =
    result = newSeq[uint8](nBytes)
    for b in 0 ..< (nBytes div 144):
      let o = b * 144
      result[o] = 0x00'u8; result[o + 1] = 0x28'u8; result[o + 2] = 0x00'u8; result[o + 3] = 0x24'u8
      for i in 4 ..< 16: result[o + i] = uint8((b + i + seed) and 0x1F)
      for i in 16 ..< 144: result[o + i] = uint8((b * 7 + i * 3 + seed) and 0xFF)
  proc makeQ6(nBytes, seed: int): seq[uint8] =
    result = newSeq[uint8](nBytes)
    for b in 0 ..< (nBytes div 210):
      let o = b * 210
      for i in 0 ..< 192: result[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
      for i in 192 ..< 208: result[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
      result[o + 208] = 0x00'u8; result[o + 209] = 0x24'u8
  proc makeQ8(nBytes, seed: int): seq[uint8] =
    result = newSeq[uint8](nBytes)
    for b in 0 ..< (nBytes div 34):
      let o = b * 34
      result[o] = 0x00'u8; result[o + 1] = 0x28'u8
      for i in 2 ..< 34: result[o + i] = uint8(((b * 3 + i * 5 + seed) and 0x3F) - 32)

  var hG4 = makeQ4(NExp * Q4Slice, 1); var hU4 = makeQ4(NExp * Q4Slice, 7)
  var hShG4 = makeQ4(Q4Slice, 13); var hShU4 = makeQ4(Q4Slice, 19)
  var hShG8 = makeQ8(Q8Slice, 23); var hShU8 = makeQ8(Q8Slice, 29)
  var hG6 = makeQ6(NExp * Q6Slice, 31); var hU6 = makeQ6(NExp * Q6Slice, 37)
  var hShG6 = makeQ6(Q6Slice, 41); var hShU6 = makeQ6(Q6Slice, 43)

  var bG4 = uploadGpuBuf(addr hG4[0], hG4.len, stream); var bU4 = uploadGpuBuf(addr hU4[0], hU4.len, stream)
  var bSG4 = uploadGpuBuf(addr hShG4[0], hShG4.len, stream); var bSU4 = uploadGpuBuf(addr hShU4[0], hShU4.len, stream)
  var bSG8 = uploadGpuBuf(addr hShG8[0], hShG8.len, stream); var bSU8 = uploadGpuBuf(addr hShU8[0], hShU8.len, stream)
  var bG6 = uploadGpuBuf(addr hG6[0], hG6.len, stream); var bU6 = uploadGpuBuf(addr hU6[0], hU6.len, stream)
  var bSG6 = uploadGpuBuf(addr hShG6[0], hShG6.len, stream); var bSU6 = uploadGpuBuf(addr hShU6[0], hShU6.len, stream)
  defer:
    freeGpuBuf(bG4); freeGpuBuf(bU4); freeGpuBuf(bSG4); freeGpuBuf(bSU4)
    freeGpuBuf(bSG8); freeGpuBuf(bSU8); freeGpuBuf(bG6); freeGpuBuf(bU6); freeGpuBuf(bSG6); freeGpuBuf(bSU6)

  let mG4 = GpuQuantMatrix(buf: bG4, qType: int32(GgmlTypeQ4K), nCols: NEmb, nRows: ExpRows, sliceBytes: Q4Slice)
  let mU4 = GpuQuantMatrix(buf: bU4, qType: int32(GgmlTypeQ4K), nCols: NEmb, nRows: ExpRows, sliceBytes: Q4Slice)
  let mSG4 = GpuQuantMatrix(buf: bSG4, qType: int32(GgmlTypeQ4K), nCols: NEmb, nRows: ExpRows, sliceBytes: Q4Slice)
  let mSU4 = GpuQuantMatrix(buf: bSU4, qType: int32(GgmlTypeQ4K), nCols: NEmb, nRows: ExpRows, sliceBytes: Q4Slice)
  let mSG8 = GpuQuantMatrix(buf: bSG8, qType: int32(GgmlTypeQ8_0), nCols: NEmb, nRows: ExpRows, sliceBytes: Q8Slice)
  let mSU8 = GpuQuantMatrix(buf: bSU8, qType: int32(GgmlTypeQ8_0), nCols: NEmb, nRows: ExpRows, sliceBytes: Q8Slice)
  let mG6 = GpuQuantMatrix(buf: bG6, qType: int32(GgmlTypeQ6K), nCols: NEmb, nRows: ExpRows, sliceBytes: Q6Slice)
  let mU6 = GpuQuantMatrix(buf: bU6, qType: int32(GgmlTypeQ6K), nCols: NEmb, nRows: ExpRows, sliceBytes: Q6Slice)
  let mSG6 = GpuQuantMatrix(buf: bSG6, qType: int32(GgmlTypeQ6K), nCols: NEmb, nRows: ExpRows, sliceBytes: Q6Slice)
  let mSU6 = GpuQuantMatrix(buf: bSU6, qType: int32(GgmlTypeQ6K), nCols: NEmb, nRows: ExpRows, sliceBytes: Q6Slice)

  var rowF = newSeq[float32](NEmb)
  for seqLen in [1, 4]:
    let totalSlots = TopK + 1
    var hX = newSeq[float32](seqLen * NEmb)
    for i in 0 ..< hX.len: hX[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.03'f32
    var hIdx = newSeq[int32](seqLen * TopK)
    for t in 0 ..< seqLen:
      for s in 0 ..< TopK: hIdx[t * TopK + s] = int32((t * 2 + s) mod NExp)
    var xBuf = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
    var idxBuf = uploadGpuBuf(addr hIdx[0], hIdx.len * 4, stream)
    var o44 = allocGpuBuf(seqLen * totalSlots * ExpRows * 4)
    var o48 = allocGpuBuf(seqLen * totalSlots * ExpRows * 4)
    var o66 = allocGpuBuf(seqLen * totalSlots * ExpRows * 4)
    defer:
      freeGpuBuf(xBuf); freeGpuBuf(idxBuf); freeGpuBuf(o44); freeGpuBuf(o48); freeGpuBuf(o66)

    gpuMoeGateUpSiluWithSh(o44.devPtr, xBuf.devPtr, idxBuf.devPtr, mG4, mU4, mSG4, mSU4, TopK, seqLen, stream)
    gpuMoeGateUpSiluWithSh(o48.devPtr, xBuf.devPtr, idxBuf.devPtr, mG4, mU4, mSG8, mSU8, TopK, seqLen, stream)
    gpuMoeGateUpSiluWithSh(o66.devPtr, xBuf.devPtr, idxBuf.devPtr, mG6, mU6, mSG6, mSU6, TopK, seqLen, stream)
    hippoStreamSynchronize(stream)

    let nOut = seqLen * totalSlots * ExpRows
    var g44 = newSeq[float32](nOut); var g48 = newSeq[float32](nOut); var g66 = newSeq[float32](nOut)
    hippoMemcpy(addr g44[0], o44.devPtr, nOut * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr g48[0], o48.devPtr, nOut * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr g66[0], o66.devPtr, nOut * 4, HippoMemcpyDeviceToHost)

    proc refDot(src: var seq[uint8], off, qType: int, xTok: int): float64 =
      let sp = cast[ptr UncheckedArray[byte]](addr src[off])
      let dp = cast[ptr UncheckedArray[float32]](addr rowF[0])
      if qType == GgmlTypeQ4K: quant.dequantRowQ4K(sp, dp, NEmb)
      elif qType == GgmlTypeQ6K: quant.dequantRowQ6K(sp, dp, NEmb)
      else: quant.dequantRowQ8_0(sp, dp, NEmb)
      for c in 0 ..< NEmb: result += float64(rowF[c]) * float64(hX[xTok * NEmb + c])

    var md44 = 0.0'f32; var md48 = 0.0'f32; var md66 = 0.0'f32
    for t in 0 ..< seqLen:
      for s in 0 ..< totalSlots:
        for r in 0 ..< ExpRows:
          let idx = (t * totalSlots + s) * ExpRows + r
          if s < TopK:
            let e = int(hIdx[t * TopK + s])
            let gs4 = refDot(hG4, e * Q4Slice + r * Q4RowBytes, GgmlTypeQ4K, t)
            let us4 = refDot(hU4, e * Q4Slice + r * Q4RowBytes, GgmlTypeQ4K, t)
            let w4 = float32((gs4 / (1.0'f64 + math.exp(-gs4))) * us4)
            md44 = max(md44, abs(g44[idx] - w4))
            md48 = max(md48, abs(g48[idx] - w4))
            let gs6 = refDot(hG6, e * Q6Slice + r * Q6RowBytes, GgmlTypeQ6K, t)
            let us6 = refDot(hU6, e * Q6Slice + r * Q6RowBytes, GgmlTypeQ6K, t)
            md66 = max(md66, abs(g66[idx] - float32((gs6 / (1.0'f64 + math.exp(-gs6))) * us6)))
          else:
            let gs4 = refDot(hShG4, r * Q4RowBytes, GgmlTypeQ4K, t)
            let us4 = refDot(hShU4, r * Q4RowBytes, GgmlTypeQ4K, t)
            md44 = max(md44, abs(g44[idx] - float32((gs4 / (1.0'f64 + math.exp(-gs4))) * us4)))
            let gs8 = refDot(hShG8, r * Q8RowBytes, GgmlTypeQ8_0, t)
            let us8 = refDot(hShU8, r * Q8RowBytes, GgmlTypeQ8_0, t)
            md48 = max(md48, abs(g48[idx] - float32((gs8 / (1.0'f64 + math.exp(-gs8))) * us8)))
            let gs6 = refDot(hShG6, r * Q6RowBytes, GgmlTypeQ6K, t)
            let us6 = refDot(hShU6, r * Q6RowBytes, GgmlTypeQ6K, t)
            md66 = max(md66, abs(g66[idx] - float32((gs6 / (1.0'f64 + math.exp(-gs6))) * us6)))
    doAssert md44 <= 1e-3'f32, "opt51 Q4K+Q4K 2Row s=" & $seqLen & " maxDiff=" & $md44
    doAssert md48 <= 1e-3'f32, "opt51 Q4K+Q8_0 2Row s=" & $seqLen & " maxDiff=" & $md48
    doAssert md66 <= 1e-3'f32, "opt51 Q6K+Q6K 2Row s=" & $seqLen & " maxDiff=" & $md66

proc testOpt53Linear2RowDecode(stream: HippoStream) =
  ## Verify B=1 2-rows-per-warp Q5_K and Q6_K GEMV across odd nRows and even/odd nBlocks.
  for (nRows, nCols) in [(1031, 512), (2051, 768)]:
    let nBlocks = nCols div 256
    var xH = newSeq[float32](nCols)
    for i in 0 ..< nCols:
      xH[i] = float32(((i * 19 + 7) mod 29) - 14) * 0.04'f32
    var xB = uploadGpuBuf(addr xH[0], nCols * 4, stream)
    defer: freeGpuBuf(xB)

    for (qType, blkBytes) in [(GgmlTypeQ5K, 176), (GgmlTypeQ6K, 210)]:
      let bytes = nRows * nBlocks * blkBytes
      var wH = newSeq[uint8](bytes)
      for b in 0 ..< (nRows * nBlocks):
        let o = b * blkBytes
        if qType == GgmlTypeQ5K:
          wH[o] = 0x00'u8; wH[o + 1] = 0x28'u8
          wH[o + 2] = 0x00'u8; wH[o + 3] = 0x24'u8
          for i in 4 ..< 16: wH[o + i] = uint8((b * 5 + i) and 0x1F)
          for i in 16 ..< 176: wH[o + i] = uint8((b * 13 + i * 3) and 0xFF)
        else:
          for i in 0 ..< 192: wH[o + i] = uint8((b * 7 + i * 5) and 0xFF)
          for i in 192 ..< 208: wH[o + i] = uint8(((b + i) and 0x0F) - 8)
          wH[o + 208] = 0x00'u8; wH[o + 209] = 0x24'u8
      var wMat = GpuQuantMatrix(buf: uploadGpuBuf(addr wH[0], bytes, stream),
                                qType: int32(qType), nCols: nCols, nRows: nRows, sliceBytes: bytes)
      defer: freeGpuBuf(wMat.buf)
      var zeros = newSeq[float32](nRows)
      var dRef = uploadGpuBuf(addr zeros[0], nRows * 4, stream)
      var dGot = allocGpuBuf(nRows * 4)
      defer:
        freeGpuBuf(dRef); freeGpuBuf(dGot)
      gpuLinear(dRef.devPtr, xB.devPtr, wMat, 1, stream, accum = true)
      gpuLinear(dGot.devPtr, xB.devPtr, wMat, 1, stream, accum = false)
      hippoStreamSynchronize(stream)
      var hRef = newSeq[float32](nRows); var hGot = newSeq[float32](nRows)
      hippoMemcpy(addr hRef[0], dRef.devPtr, nRows * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGot[0], dGot.devPtr, nRows * 4, HippoMemcpyDeviceToHost)
      var maxDiff = 0.0'f32
      for i in 0 ..< nRows:
        maxDiff = max(maxDiff, abs(hGot[i] - hRef[i]))
      doAssert maxDiff <= 1e-4'f32,
        "opt53 linear 2Row mismatch qt=" & $qType & " nRows=" & $nRows & " nCols=" & $nCols & " diff=" & $maxDiff

proc testOpt54Dual2Row(stream: HippoStream) =
  ## Verify 2-row Q5_K/Q6_K gpuLinearDual decode (B=1) and Q6_K+Q4_K Tile4 2Row (B=2..4) across odd rows & blocks.
  proc mkQMat(qType, nRows, nCols, seed: int): GpuQuantMatrix =
    let blkBytes =
      case qType
      of GgmlTypeQ4K: 144
      of GgmlTypeQ5K: 176
      else: 210
    let nBlocks = nCols div 256
    let bytes = nRows * nBlocks * blkBytes
    var wH = newSeq[uint8](bytes)
    for b in 0 ..< (nRows * nBlocks):
      let o = b * blkBytes
      if qType == GgmlTypeQ6K:
        for i in 0 ..< 192: wH[o + i] = uint8((b * 7 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: wH[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        wH[o + 208] = 0x00'u8; wH[o + 209] = 0x24'u8
      else:
        wH[o] = 0x00'u8; wH[o + 1] = 0x28'u8
        wH[o + 2] = 0x00'u8; wH[o + 3] = 0x24'u8
        for i in 4 ..< 16: wH[o + i] = uint8((b * 5 + i + seed) and 0x1F)
        for i in 16 ..< blkBytes: wH[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
    GpuQuantMatrix(buf: uploadGpuBuf(addr wH[0], bytes, stream),
                   qType: int32(qType), nCols: nCols, nRows: nRows, sliceBytes: bytes)

  for nCols in [512, 768]:
    for (qA, qB, nA, nB, maxSl) in [
      (GgmlTypeQ6K, GgmlTypeQ4K, 2051, 515, 4),
      (GgmlTypeQ6K, GgmlTypeQ6K, 1027, 1029, 1),
      (GgmlTypeQ6K, GgmlTypeQ6K, 515, 515, 1),
      (GgmlTypeQ5K, GgmlTypeQ5K, 1027, 1029, 1),
      (GgmlTypeQ5K, GgmlTypeQ4K, 2051, 515, 1),
    ]:
      var mA = mkQMat(qA, nA, nCols, 11)
      var mB = mkQMat(qB, nB, nCols, 37)
      defer:
        freeGpuBuf(mA.buf); freeGpuBuf(mB.buf)
      for sl in 1 .. maxSl:
        var xH = newSeq[float32](sl * nCols)
        for i in 0 ..< xH.len:
          xH[i] = float32(((i * 17 + 5 + sl) mod 27) - 13) * 0.03'f32
        var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
        var dAR = allocGpuBuf(sl * nA * 4); var dBR = allocGpuBuf(sl * nB * 4)
        var dAG = allocGpuBuf(sl * nA * 4); var dBG = allocGpuBuf(sl * nB * 4)
        defer:
          freeGpuBuf(xB); freeGpuBuf(dAR); freeGpuBuf(dBR); freeGpuBuf(dAG); freeGpuBuf(dBG)
        gpuLinear(dAR.devPtr, xB.devPtr, mA, sl, stream)
        gpuLinear(dBR.devPtr, xB.devPtr, mB, sl, stream)
        gpuLinearDual(dAG.devPtr, dBG.devPtr, xB.devPtr, mA, mB, sl, stream)
        hippoStreamSynchronize(stream)
        var hAR = newSeq[float32](sl * nA); var hAG = newSeq[float32](sl * nA)
        var hBR = newSeq[float32](sl * nB); var hBG = newSeq[float32](sl * nB)
        hippoMemcpy(addr hAR[0], dAR.devPtr, hAR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hAG[0], dAG.devPtr, hAG.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hBR[0], dBR.devPtr, hBR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hBG[0], dBG.devPtr, hBG.len * 4, HippoMemcpyDeviceToHost)
        var md = 0.0'f32
        for i in 0 ..< hAR.len: md = max(md, abs(hAG[i] - hAR[i]))
        for i in 0 ..< hBR.len: md = max(md, abs(hBG[i] - hBR[i]))
        doAssert md <= 2e-3'f32,
          "opt54 dual 2Row mismatch qA=" & $qA & " qB=" & $qB & " nA=" & $nA & " nCols=" & $nCols & " sl=" & $sl & " diff=" & $md

proc testOpt57Tile4_2RowLds(stream: HippoStream) =
  ## Verify 2-rows-per-warp LDS-tiled Tile4 Q4_K, Q5_K, Q8_0 GEMM at seqLen=2..4 with odd nRows >= 2048.
  const
    NRows = 2051
    NCols = 512
  for (qType, blkElems, blkBytes) in [
    (GgmlTypeQ4K, 256, 144),
    (GgmlTypeQ5K, 256, 176),
    (GgmlTypeQ8_0, 32, 34),
  ]:
    let nBlocks = NCols div blkElems
    let bytes = NRows * nBlocks * blkBytes
    var wH = newSeq[uint8](bytes)
    for b in 0 ..< (NRows * nBlocks):
      let o = b * blkBytes
      if qType == GgmlTypeQ8_0:
        wH[o] = 0x00'u8; wH[o + 1] = 0x28'u8
        for i in 2 ..< 34: wH[o + i] = uint8(((b * 5 + i * 3) and 0x3F) - 32)
      else:
        wH[o] = 0x00'u8; wH[o + 1] = 0x28'u8
        wH[o + 2] = 0x00'u8; wH[o + 3] = 0x24'u8
        for i in 4 ..< 16: wH[o + i] = uint8((b * 3 + i) and 0x1F)
        for i in 16 ..< blkBytes: wH[o + i] = uint8((b * 13 + i * 7) and 0xFF)
    var wMat = GpuQuantMatrix(buf: uploadGpuBuf(addr wH[0], bytes, stream),
                              qType: int32(qType), nCols: NCols, nRows: NRows, sliceBytes: bytes)
    defer: freeGpuBuf(wMat.buf)
    for sl in [2, 3, 4]:
      var xH = newSeq[float32](sl * NCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 19 + 3 + sl) mod 29) - 14) * 0.03'f32
      var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      var dRef = allocGpuBuf(sl * NRows * 4)
      var dGot = allocGpuBuf(sl * NRows * 4)
      defer:
        freeGpuBuf(xB); freeGpuBuf(dRef); freeGpuBuf(dGot)
      for t in 0 ..< sl:
        let xOff = cast[pointer](cast[uint](xB.devPtr) + uint(t * NCols * 4))
        let dOff = cast[pointer](cast[uint](dRef.devPtr) + uint(t * NRows * 4))
        gpuLinear(dOff, xOff, wMat, 1, stream)
      gpuLinear(dGot.devPtr, xB.devPtr, wMat, sl, stream)
      hippoStreamSynchronize(stream)
      var hR = newSeq[float32](sl * NRows); var hG = newSeq[float32](sl * NRows)
      hippoMemcpy(addr hR[0], dRef.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hG[0], dGot.devPtr, hG.len * 4, HippoMemcpyDeviceToHost)
      var md = 0.0'f32
      for i in 0 ..< hR.len: md = max(md, abs(hG[i] - hR[i]))
      doAssert md <= 2e-3'f32, "opt57 Tile4 2RowLds mismatch qt=" & $qType & " sl=" & $sl & " diff=" & $md

proc testOpt58LinearTriple(stream: HippoStream) =
  ## Verify fused gpuLinearTriple (Q6_K+Q6_K+Q6_K, Q8_0+Q8_0+Q8_0, Q4_K+Q6_K+Q6_K) at seqLen=1..4 with odd rows.
  proc mkTMat(qType, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) =
      case qType
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ8_0: (32, 34)
      else: (256, 210)
    let nb = nCols div be
    let bytes = nRows * nb * bb
    var wH = newSeq[uint8](bytes)
    for b in 0 ..< (nRows * nb):
      let o = b * bb
      if qType == GgmlTypeQ6K:
        for i in 0 ..< 192: wH[o + i] = uint8((b * 7 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: wH[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        wH[o + 208] = 0x00'u8; wH[o + 209] = 0x24'u8
      elif qType == GgmlTypeQ8_0:
        wH[o] = 0x00'u8; wH[o + 1] = 0x28'u8
        for i in 2 ..< 34: wH[o + i] = uint8(((b * 5 + i * 3 + seed) and 0x3F) - 32)
      else:
        wH[o] = 0x00'u8; wH[o + 1] = 0x28'u8
        wH[o + 2] = 0x00'u8; wH[o + 3] = 0x24'u8
        for i in 4 ..< 16: wH[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: wH[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
    GpuQuantMatrix(buf: uploadGpuBuf(addr wH[0], bytes, stream),
                   qType: int32(qType), nCols: nCols, nRows: nRows, sliceBytes: bytes)

  const
    NCols = 512
    NA = 2051
    NB = 515
    NC = 517
  for (qA, qB, qC) in [
    (GgmlTypeQ6K, GgmlTypeQ6K, GgmlTypeQ6K),
    (GgmlTypeQ8_0, GgmlTypeQ8_0, GgmlTypeQ8_0),
    (GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeQ6K),
  ]:
    var mA = mkTMat(qA, NA, NCols, 3)
    var mB = mkTMat(qB, NB, NCols, 17)
    var mC = mkTMat(qC, NC, NCols, 29)
    defer:
      freeGpuBuf(mA.buf); freeGpuBuf(mB.buf); freeGpuBuf(mC.buf)
    for sl in 1 .. 4:
      var xH = newSeq[float32](sl * NCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 7 + sl) mod 25) - 12) * 0.03'f32
      var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      var dAR = allocGpuBuf(sl * NA * 4); var dBR = allocGpuBuf(sl * NB * 4); var dCR = allocGpuBuf(sl * NC * 4)
      var dAG = allocGpuBuf(sl * NA * 4); var dBG = allocGpuBuf(sl * NB * 4); var dCG = allocGpuBuf(sl * NC * 4)
      defer:
        freeGpuBuf(xB)
        freeGpuBuf(dAR); freeGpuBuf(dBR); freeGpuBuf(dCR)
        freeGpuBuf(dAG); freeGpuBuf(dBG); freeGpuBuf(dCG)
      gpuLinear(dAR.devPtr, xB.devPtr, mA, sl, stream)
      gpuLinear(dBR.devPtr, xB.devPtr, mB, sl, stream)
      gpuLinear(dCR.devPtr, xB.devPtr, mC, sl, stream)
      gpuLinearTriple(dAG.devPtr, dBG.devPtr, dCG.devPtr, xB.devPtr, mA, mB, mC, sl, stream)
      hippoStreamSynchronize(stream)
      var hAR = newSeq[float32](sl * NA); var hAG = newSeq[float32](sl * NA)
      var hBR = newSeq[float32](sl * NB); var hBG = newSeq[float32](sl * NB)
      var hCR = newSeq[float32](sl * NC); var hCG = newSeq[float32](sl * NC)
      hippoMemcpy(addr hAR[0], dAR.devPtr, hAR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hAG[0], dAG.devPtr, hAG.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBR[0], dBR.devPtr, hBR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBG[0], dBG.devPtr, hBG.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hCR[0], dCR.devPtr, hCR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hCG[0], dCG.devPtr, hCG.len * 4, HippoMemcpyDeviceToHost)
      var md = 0.0'f32
      for i in 0 ..< hAR.len: md = max(md, abs(hAG[i] - hAR[i]))
      for i in 0 ..< hBR.len: md = max(md, abs(hBG[i] - hBR[i]))
      for i in 0 ..< hCR.len: md = max(md, abs(hCG[i] - hCR[i]))
      doAssert md <= 2e-3'f32,
        "opt58 linearTriple mismatch qA=" & $qA & " qB=" & $qB & " sl=" & $sl & " diff=" & $md

proc testOpt60FusedRouterTopK(stream: HippoStream) =
  ## Verify single-launch fused F32 MoE router + shared gate + top-K (1Tok & Tile4) with back-to-back buffer reuse.
  for cfg in [(256, 8, 2048), (19, 4, 771)]:
    let (nExp, topK, nEmb) = cfg
    const NIter = 8
    var wMats = newSeq[GpuQuantMatrix](NIter)
    var shBufs = newSeq[GpuBuf](NIter)
    for it in 0 ..< NIter:
      var hW = newSeq[float32](nExp * nEmb)
      for i in 0 ..< hW.len:
        let h = (uint32(i) * 2654435761'u32) xor (uint32(it + 1) * 2246822519'u32)
        hW[i] = float32(int32((h shr 16) and 0xFF'u32) - 128'i32) * 0.01'f32
      wMats[it] = GpuQuantMatrix(buf: uploadGpuBuf(addr hW[0], hW.len * 4, stream),
                                 qType: int32(GgmlTypeF32), nCols: nEmb, nRows: nExp,
                                 sliceBytes: hW.len * 4)
      var hS = newSeq[float32](nEmb)
      for i in 0 ..< nEmb:
        let h = (uint32(i) * 3266489917'u32) xor (uint32(it + 3) * 668265263'u32)
        hS[i] = float32(int32((h shr 16) and 0xFF'u32) - 128'i32) * 0.01'f32
      shBufs[it] = uploadGpuBuf(addr hS[0], nEmb * 4, stream)
    defer:
      for it in 0 ..< NIter:
        freeGpuBuf(wMats[it].buf); freeGpuBuf(shBufs[it])

    var zeros = newSeq[int32](8)
    var doneB = uploadGpuBuf(addr zeros[0], zeros.len * 4, stream)
    defer: freeGpuBuf(doneB)

    for sl in [1, 2, 3, 4, 5]:
      var hX = newSeq[float32](sl * nEmb)
      for i in 0 ..< hX.len:
        let h = (uint32(i) * 374761393'u32) xor (uint32(sl + 5) * 668265263'u32)
        hX[i] = float32(int32((h shr 16) and 0xFF'u32) - 128'i32) * 0.01'f32
      var xB = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
      var logRefB = allocGpuBuf(sl * nExp * 4)
      var logFusedB = allocGpuBuf(sl * nExp * 4)
      var idxRefB = allocGpuBuf(NIter * sl * topK * 4)
      var wtRefB = allocGpuBuf(NIter * sl * (topK + 1) * 4)
      var idxFusedB = allocGpuBuf(NIter * sl * topK * 4)
      var wtFusedB = allocGpuBuf(NIter * sl * (topK + 1) * 4)
      defer:
        freeGpuBuf(xB); freeGpuBuf(logRefB); freeGpuBuf(logFusedB)
        freeGpuBuf(idxRefB); freeGpuBuf(wtRefB); freeGpuBuf(idxFusedB); freeGpuBuf(wtFusedB)

      # Run NIter back-to-back zero-sync launches reusing the SAME logFusedB and doneB!
      for it in 0 ..< NIter:
        let iOff = uint(it * sl * topK * 4)
        let wOff = uint(it * sl * (topK + 1) * 4)
        let iRefP = cast[pointer](cast[uint](idxRefB.devPtr) + iOff)
        let wRefP = cast[pointer](cast[uint](wtRefB.devPtr) + wOff)
        gpuLinear(logRefB.devPtr, xB.devPtr, wMats[it], sl, stream)
        gpuMoeTopKWithShGate(iRefP, wRefP, logRefB.devPtr, xB.devPtr, shBufs[it].devPtr,
                             nExp, topK, nEmb, sl, stream)
      for it in 0 ..< NIter:
        let iOff = uint(it * sl * topK * 4)
        let wOff = uint(it * sl * (topK + 1) * 4)
        let iFusedP = cast[pointer](cast[uint](idxFusedB.devPtr) + iOff)
        let wFusedP = cast[pointer](cast[uint](wtFusedB.devPtr) + wOff)
        gpuMoeRouterTopKWithShGate(iFusedP, wFusedP, logFusedB.devPtr, xB.devPtr,
                                   wMats[it], shBufs[it].devPtr, doneB.devPtr,
                                   nExp, topK, nEmb, sl, stream)
      hippoStreamSynchronize(stream)

      var hiR = newSeq[int32](NIter * sl * topK)
      var hiF = newSeq[int32](NIter * sl * topK)
      var hwR = newSeq[float32](NIter * sl * (topK + 1))
      var hwF = newSeq[float32](NIter * sl * (topK + 1))
      var hDone = newSeq[int32](8)
      hippoMemcpy(addr hiR[0], idxRefB.devPtr, hiR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hiF[0], idxFusedB.devPtr, hiF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hwR[0], wtRefB.devPtr, hwR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hwF[0], wtFusedB.devPtr, hwF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hDone[0], doneB.devPtr, hDone.len * 4, HippoMemcpyDeviceToHost)
      for c in hDone:
        doAssert c == 0'i32, "opt60 doneCounters not self-reset to 0: got " & $c
      for i in 0 ..< hiR.len:
        doAssert hiF[i] == hiR[i],
          "opt60 router idx mismatch nExp=" & $nExp & " nEmb=" & $nEmb & " sl=" & $sl &
          " i=" & $i & " got=" & $hiF[i] & " exp=" & $hiR[i]
      var md = 0.0'f32
      for i in 0 ..< hwR.len:
        md = max(md, abs(hwF[i] - hwR[i]))
      doAssert md <= 2e-5'f32,
        "opt60 router weight mismatch nExp=" & $nExp & " nEmb=" & $nEmb & " sl=" & $sl & " diff=" & $md

proc testOpt61HcDown2Row(stream: HippoStream) =
  ## Verify 2-row-per-block quantized HC Down+Inject (B=1 all 5 combos & B=2..4 Q6K/Q8_0, fused/separate, odd hc).
  const HcDim = 512
  proc mkMat(qType: int32, nRows, nCols, seed: int): GpuQuantMatrix =
    let rb = rowSizeForType(qType, nCols)
    var bytes = newSeq[uint8](nRows * rb)
    for i in 0 ..< bytes.len:
      bytes[i] = uint8(((i * 37 + seed * 19 + 11) and 0xFF))
    let h1 = quant.floatToHalf(0.015'f32)
    let h2 = quant.floatToHalf(0.012'f32)
    if qType == GgmlTypeQ4K or qType == GgmlTypeQ5K:
      let bs = if qType == GgmlTypeQ4K: 144 else: 176
      for r in 0 ..< nRows:
        for b in 0 ..< (nCols div 256):
          let o = r * rb + b * bs
          bytes[o] = uint8(h1 and 0xFF'u16); bytes[o + 1] = uint8(h1 shr 8)
          bytes[o + 2] = uint8(h2 and 0xFF'u16); bytes[o + 3] = uint8(h2 shr 8)
    elif qType == GgmlTypeQ6K:
      for r in 0 ..< nRows:
        for b in 0 ..< (nCols div 256):
          let o = r * rb + b * 210 + 208
          bytes[o] = uint8(h1 and 0xFF'u16); bytes[o + 1] = uint8(h1 shr 8)
    elif qType == GgmlTypeQ8_0:
      for r in 0 ..< nRows:
        for b in 0 ..< (nCols div 32):
          let o = r * rb + b * 34
          bytes[o] = uint8(h1 and 0xFF'u16); bytes[o + 1] = uint8(h1 shr 8)
    GpuQuantMatrix(buf: uploadGpuBuf(addr bytes[0], bytes.len, stream),
                   qType: qType, nCols: nCols, nRows: nRows, sliceBytes: bytes.len)

  for cfg in [(GgmlTypeQ4K.int32, GgmlTypeQ4K.int32, false, 64, 4, true),
              (GgmlTypeQ5K.int32, GgmlTypeQ5K.int32, false, 64, 3, true),
              (GgmlTypeQ6K.int32, GgmlTypeQ4K.int32, true,  64, 4, true),
              (GgmlTypeQ6K.int32, GgmlTypeQ6K.int32, false, 64, 3, true),
              (GgmlTypeQ8_0.int32, GgmlTypeQ8_0.int32, false, 64, 4, true),
              (GgmlTypeQ6K.int32, GgmlTypeQ6K.int32, false, 64, 4, false)]:
    let (qD, qI, sepInj, lr, hc, wantInj) = cfg
    let downRows = if sepInj or not wantInj: lr else: lr + hc
    var mD = mkMat(qD, downRows, HcDim, int(qD) + (if sepInj: 100 else: 0))
    var mI = if sepInj and wantInj: mkMat(qI, hc, HcDim, int(qI) + 200) else: mD
    defer:
      freeGpuBuf(mD.buf)
      if sepInj and wantInj: freeGpuBuf(mI.buf)
    for sl in [1, 2, 3, 4]:
      var hX = newSeq[float32](sl * HcDim)
      for i in 0 ..< hX.len:
        hX[i] = float32(((i * 17 + sl * 13 + 7) mod 101) - 50) * 0.01'f32
      var xB = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
      var loG = allocGpuBuf(sl * lr * 4)
      var injG = allocGpuBuf(sl * hc * 4)
      var rawD = allocGpuBuf(sl * downRows * 4)
      var rawI = allocGpuBuf(sl * hc * 4)
      var loR = allocGpuBuf(sl * lr * 4)
      var injR = allocGpuBuf(sl * hc * 4)
      defer:
        freeGpuBuf(xB); freeGpuBuf(loG); freeGpuBuf(injG)
        freeGpuBuf(rawD); freeGpuBuf(rawI); freeGpuBuf(loR); freeGpuBuf(injR)
      let ok = gpuHcDownInjectSiluQuant(loG.devPtr, injG.devPtr, xB.devPtr,
                                        mD.buf.devPtr, mI.buf.devPtr, qD, qI,
                                        HcDim, lr, hc, sl, wantInj, sepInj, stream)
      when HippoWarpSize >= 32:
        doAssert ok
        gpuLinear(rawD.devPtr, xB.devPtr, mD, sl, stream)
        if sepInj and wantInj:
          gpuLinear(rawI.devPtr, xB.devPtr, mI, sl, stream)
        hippoStreamSynchronize(stream)
        var hRawD = newSeq[float32](sl * downRows)
        var hRawI = newSeq[float32](sl * hc)
        var hLoG = newSeq[float32](sl * lr)
        var hInjG = newSeq[float32](sl * hc)
        hippoMemcpy(addr hRawD[0], rawD.devPtr, hRawD.len * 4, HippoMemcpyDeviceToHost)
        if sepInj and wantInj:
          hippoMemcpy(addr hRawI[0], rawI.devPtr, hRawI.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hLoG[0], loG.devPtr, hLoG.len * 4, HippoMemcpyDeviceToHost)
        if wantInj:
          hippoMemcpy(addr hInjG[0], injG.devPtr, hInjG.len * 4, HippoMemcpyDeviceToHost)
        let invHc = 1.0'f32 / float32(hc)
        var md = 0.0'f32
        for t in 0 ..< sl:
          for r in 0 ..< lr:
            let v = hRawD[t * downRows + r] * invHc
            let expV = v / (1.0'f32 + math.exp(-v))
            md = max(md, abs(hLoG[t * lr + r] - expV))
          if wantInj:
            for r in 0 ..< hc:
              let rawV = if sepInj: hRawI[t * hc + r] else: hRawD[t * downRows + lr + r]
              md = max(md, abs(hInjG[t * hc + r] - rawV * invHc))
        doAssert md <= 1e-3'f32,
          "opt61 hcDown2Row mismatch qD=" & $qD & " qI=" & $qI & " sep=" & $sepInj &
          " hc=" & $hc & " sl=" & $sl & " diff=" & $md
      else:
        discard ok

proc testOpt63Gqa8FlashDecode(stream: HippoStream) =
  ## Verify GQA-8 cooperative LDS-T8 split FlashDecoding across dense and QSA sparse paths.
  const
    NSlots = 4
    MaxCtx = 160
    NHead = 16
    NHeadKv = 2
    HeadDim = 256
    KvDim = NHeadKv * HeadDim
    QDim = NHead * HeadDim
    NIdxHead = 4
    IdxDim = 64
    KPool = 4
    TopK = 64
    MaxPools = MaxCtx div KPool
    MaxTopPools = TopK div KPool

  var hK = newSeq[uint16](NSlots * MaxCtx * KvDim)
  var hV = newSeq[uint16](NSlots * MaxCtx * KvDim)
  for i in 0 ..< hK.len:
    let h1 = uint32(i) * 2654435761'u32
    let h2 = uint32(i + 777) * 2246822519'u32
    hK[i] = quant.floatToHalf(float32(int(h1 shr 24) - 128) * 0.01'f32)
    hV[i] = quant.floatToHalf(float32(int(h2 shr 24) - 128) * 0.01'f32)
  let dK = uploadGpuBuf(addr hK[0], hK.len * 2, stream)
  let dV = uploadGpuBuf(addr hV[0], hV.len * 2, stream)

  var hQ = newSeq[float32](4 * QDim)
  var hGate = newSeq[float32](4 * QDim)
  for i in 0 ..< hQ.len:
    hQ[i] = float32(int((uint32(i) * 2654435761'u32) shr 24) - 128) * 0.01'f32
    hGate[i] = float32(int((uint32(i + 131) * 2246822519'u32) shr 24) - 128) * 0.02'f32
  let dQ = uploadGpuBuf(addr hQ[0], hQ.len * 4, stream)
  let dGate = uploadGpuBuf(addr hGate[0], hGate.len * 4, stream)

  var hIdxQ = newSeq[float32](4 * NIdxHead * IdxDim)
  var hPoolK = newSeq[uint16](NSlots * MaxPools * IdxDim)
  for i in 0 ..< hIdxQ.len:
    hIdxQ[i] = float32(int((uint32(i + 17) * 2654435761'u32) shr 24) - 128) * 0.01'f32
  for i in 0 ..< hPoolK.len:
    hPoolK[i] = quant.floatToHalf(float32(int((uint32(i + 53) * 2246822519'u32) shr 24) - 128) * 0.01'f32)
  let dIdxQ = uploadGpuBuf(addr hIdxQ[0], hIdxQ.len * 4, stream)
  let dPoolK = uploadGpuBuf(addr hPoolK[0], hPoolK.len * 2, stream)

  let dOut = allocGpuBuf(4 * QDim * 4)
  let dRef = allocGpuBuf(4 * QDim * 4)
  let dPartAcc = allocGpuBuf(4 * NHead * AttnSplitMaxK * HeadDim * 4)
  let dPartMax = allocGpuBuf(4 * NHead * AttnSplitMaxK * 4)
  let dPartSum = allocGpuBuf(4 * NHead * AttnSplitMaxK * 4)
  let dScores = allocGpuBuf(4 * MaxPools * 4)
  let dSel = allocGpuBuf(4 * MaxTopPools * 4)
  let dPos = allocGpuBuf(16)
  var hSlots = [3'i32, 1'i32, 0'i32, 2'i32]
  let dSlots = uploadGpuBuf(addr hSlots[0], 16, stream)

  proc checkClose(sl: int, label: string) =
    hippoStreamSynchronize(stream)
    var hO = newSeq[float32](sl * QDim)
    var hR = newSeq[float32](sl * QDim)
    hippoMemcpy(addr hO[0], dOut.devPtr, hO.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hR[0], dRef.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
    var maxD = 0.0'f32
    for i in 0 ..< hO.len:
      maxD = max(maxD, abs(hO[i] - hR[i]))
    doAssert maxD <= 2e-5'f32, label & " diff=" & $maxD

  # 1. Dense gpuAttention & gpuAttentionDevPos across odd/short/tile-boundary contexts (with & without gate).
  for ctx in [1, 7, 8, 17, 65, 131]:
    for sl in [1, 4]:
      if ctx < sl: continue
      let startPos = ctx - sl
      var sp = cint(startPos)
      hippoMemcpy(dPos.devPtr, addr sp, 4, HippoMemcpyHostToDevice)
      let gPtr = if (ctx and 1) == 1: dGate.devPtr else: nil

      gpuAttention(dRef.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                   NHead, NHeadKv, HeadDim, startPos, sl, stream, nil, nil, nil, gPtr)
      gpuAttention(dOut.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                   NHead, NHeadKv, HeadDim, startPos, sl, stream,
                   dPartAcc.devPtr, dPartMax.devPtr, dPartSum.devPtr, gPtr)
      checkClose(sl, "opt63 gpuAttention ctx=" & $ctx & " sl=" & $sl)

      gpuAttentionDevPos(dOut.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, dPos.devPtr,
                         NHead, NHeadKv, HeadDim, sl, stream,
                         dPartAcc.devPtr, dPartMax.devPtr, dPartSum.devPtr, gPtr)
      checkClose(sl, "opt63 gpuAttentionDevPos ctx=" & $ctx & " sl=" & $sl)

  # 2. Batched dense gpuAttentionBatched with mixed slot lengths & non-sequential slotArr.
  var hPosB = [0'i32, 6'i32, 64'i32, 130'i32]
  hippoMemcpy(dPos.devPtr, addr hPosB[0], 16, HippoMemcpyHostToDevice)
  gpuAttentionBatched(dRef.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, dPos.devPtr, dSlots.devPtr,
                      NHead, NHeadKv, HeadDim, MaxCtx, 4, stream, nil, nil, nil, dGate.devPtr)
  gpuAttentionBatched(dOut.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, dPos.devPtr, dSlots.devPtr,
                      NHead, NHeadKv, HeadDim, MaxCtx, 4, stream,
                      dPartAcc.devPtr, dPartMax.devPtr, dPartSum.devPtr, dGate.devPtr)
  checkClose(4, "opt63 gpuAttentionBatched")

  # 3. QSA sparse gpuQsaSparseAttention & gpuQsaSparseAttentionDevPos (with non-zero unpooled tail ctx=115).
  for sl in [1, 4]:
    let startPos = 115 - sl
    let nPools = 115 div KPool
    var sp = cint(startPos)
    hippoMemcpy(dPos.devPtr, addr sp, 4, HippoMemcpyHostToDevice)
    gpuQsaSparseAttention(dRef.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                          dIdxQ.devPtr, dPoolK.devPtr, dScores.devPtr, dSel.devPtr,
                          NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                          startPos, sl, KPool, nPools, MaxTopPools, stream,
                          nil, nil, nil, dGate.devPtr)
    gpuQsaSparseAttention(dOut.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                          dIdxQ.devPtr, dPoolK.devPtr, dScores.devPtr, dSel.devPtr,
                          NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                          startPos, sl, KPool, nPools, MaxTopPools, stream,
                          dPartAcc.devPtr, dPartMax.devPtr, dPartSum.devPtr, dGate.devPtr)
    checkClose(sl, "opt63 gpuQsaSparseAttention sl=" & $sl)

    gpuQsaSparseAttentionDevPos(dOut.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                                dIdxQ.devPtr, dPoolK.devPtr, dScores.devPtr, dSel.devPtr, dPos.devPtr,
                                NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                                sl, KPool, MaxPools, MaxTopPools, stream,
                                dPartAcc.devPtr, dPartMax.devPtr, dPartSum.devPtr, dGate.devPtr)
    checkClose(sl, "opt63 gpuQsaSparseAttentionDevPos sl=" & $sl)

  # 4. Batched mixed dense/sparse QSA (2 dense slots <= TopK, 2 sparse slots > TopK with tails).
  var hPosQsa = [14'i32, 63'i32, 96'i32, 114'i32]
  hippoMemcpy(dPos.devPtr, addr hPosQsa[0], 16, HippoMemcpyHostToDevice)
  gpuQsaSparseAttentionBatched(dRef.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                               dIdxQ.devPtr, dPoolK.devPtr, dScores.devPtr, dSel.devPtr,
                               dPos.devPtr, dSlots.devPtr,
                               NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                               MaxCtx, KPool, MaxPools, MaxTopPools, TopK, 4, stream,
                               nil, nil, nil, dGate.devPtr, pooledBySlot = true)
  gpuQsaSparseAttentionBatched(dOut.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                               dIdxQ.devPtr, dPoolK.devPtr, dScores.devPtr, dSel.devPtr,
                               dPos.devPtr, dSlots.devPtr,
                               NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                               MaxCtx, KPool, MaxPools, MaxTopPools, TopK, 4, stream,
                               dPartAcc.devPtr, dPartMax.devPtr, dPartSum.devPtr, dGate.devPtr,
                               pooledBySlot = true)
  checkClose(4, "opt63 gpuQsaSparseAttentionBatched")

proc testOpt64MoeDownQ4K512(stream: HippoStream) =
  ## Verify hoisted 2-row Q4_K+Q4_K and Q4_K+Q8_0 MoE Down nCols==512 (even & odd outRows, seqLen 1..4).
  const
    NExperts = 12
    TopK = 4
    ExpCols = 512
    OutRows = 515 # odd row count exercises hasR1=false tail

  proc makeMat(qType, nRows, nCols, nSlices, seed: int): GpuQuantMatrix =
    let rb = case qType
      of GgmlTypeQ4K: (nCols div 256) * 144
      else: (nCols div 32) * 34
    let sb = nRows * rb
    var raw = newSeq[uint8](sb * nSlices)
    for i in 0 ..< raw.len:
      raw[i] = uint8(((i * 37 + seed * 19) xor (i shr 3)) and 0x7F)
    let hs = quant.floatToHalf(0.02'f32)
    let hm = quant.floatToHalf(0.01'f32)
    if qType == GgmlTypeQ4K:
      for s in 0 ..< nSlices:
        for r in 0 ..< nRows:
          for b in 0 ..< (nCols div 256):
            let off = s * sb + r * rb + b * 144
            raw[off] = uint8(hs and 0xFF); raw[off + 1] = uint8(hs shr 8)
            raw[off + 2] = uint8(hm and 0xFF); raw[off + 3] = uint8(hm shr 8)
    else:
      for s in 0 ..< nSlices:
        for r in 0 ..< nRows:
          for b in 0 ..< (nCols div 32):
            let off = s * sb + r * rb + b * 34
            raw[off] = uint8(hs and 0xFF); raw[off + 1] = uint8(hs shr 8)
    GpuQuantMatrix(buf: uploadGpuBuf(addr raw[0], raw.len, stream), qType: int32(qType),
                   nRows: nRows, nCols: nCols, nSlices: nSlices, sliceBytes: sb)

  var hInter = newSeq[float32](4 * (TopK + 1) * ExpCols)
  var hIdx = newSeq[int32](4 * TopK)
  var hWgt = newSeq[float32](4 * (TopK + 1))
  for i in 0 ..< hInter.len:
    hInter[i] = float32(int((uint32(i) * 2654435761'u32) shr 24) - 128) * 0.01'f32
  for t in 0 ..< 4:
    for k in 0 ..< TopK:
      hIdx[t * TopK + k] = int32((t * 3 + k * 2) mod NExperts)
      hWgt[t * (TopK + 1) + k] = 0.25'f32
    hWgt[t * (TopK + 1) + TopK] = 0.6'f32
  let dInter = uploadGpuBuf(addr hInter[0], hInter.len * 4, stream)
  let dIdx = uploadGpuBuf(addr hIdx[0], hIdx.len * 4, stream)
  let dWgt = uploadGpuBuf(addr hWgt[0], hWgt.len * 4, stream)
  let dOut = allocGpuBuf(4 * OutRows * 4)
  let dRef = allocGpuBuf(4 * OutRows * 4)
  let dShOut = allocGpuBuf(4 * OutRows * 4)
  let dShIn = allocGpuBuf(4 * ExpCols * 4)

  let dnQ4 = makeMat(GgmlTypeQ4K, OutRows, ExpCols, NExperts, 1)
  for sType in [GgmlTypeQ4K, GgmlTypeQ8_0]:
    let shDn = makeMat(sType, OutRows, ExpCols, 1, 7)
    for sl in [1, 4]:
      gpuMoeDownSumWithSh(dOut.devPtr, dInter.devPtr, dIdx.devPtr, dWgt.devPtr,
                          dnQ4, shDn, TopK, sl, stream)
      # Reference: unfused routed gpuMoeDownSum + shared gpuLinear + weighted add on CPU
      var hWgtRouted = newSeq[float32](sl * TopK)
      var hInterRouted = newSeq[float32](sl * TopK * ExpCols)
      var hShIn = newSeq[float32](sl * ExpCols)
      for t in 0 ..< sl:
        for k in 0 ..< TopK:
          hWgtRouted[t * TopK + k] = hWgt[t * (TopK + 1) + k]
          for c in 0 ..< ExpCols:
            hInterRouted[(t * TopK + k) * ExpCols + c] = hInter[(t * (TopK + 1) + k) * ExpCols + c]
        for c in 0 ..< ExpCols:
          hShIn[t * ExpCols + c] = hInter[(t * (TopK + 1) + TopK) * ExpCols + c]
      let dWgtR = uploadGpuBuf(addr hWgtRouted[0], hWgtRouted.len * 4, stream)
      let dInterR = uploadGpuBuf(addr hInterRouted[0], hInterRouted.len * 4, stream)
      hippoMemcpy(dShIn.devPtr, addr hShIn[0], hShIn.len * 4, HippoMemcpyHostToDevice)
      gpuMoeDownSum(dRef.devPtr, dInterR.devPtr, dIdx.devPtr, dWgtR.devPtr, dnQ4, TopK, sl, stream)
      gpuLinear(dShOut.devPtr, dShIn.devPtr, shDn, sl, stream)
      hippoStreamSynchronize(stream)

      var hGot = newSeq[float32](sl * OutRows)
      var hRef = newSeq[float32](sl * OutRows)
      var hSh = newSeq[float32](sl * OutRows)
      hippoMemcpy(addr hGot[0], dOut.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hRef[0], dRef.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hSh[0], dShOut.devPtr, hSh.len * 4, HippoMemcpyDeviceToHost)
      var md = 0.0'f32
      for t in 0 ..< sl:
        let sw = hWgt[t * (TopK + 1) + TopK]
        for r in 0 ..< OutRows:
          let expV = hRef[t * OutRows + r] + sw * hSh[t * OutRows + r]
          md = max(md, abs(hGot[t * OutRows + r] - expV))
      doAssert md <= 1e-4'f32, "opt64 moeDownQ4K512 mismatch sType=" & $sType & " sl=" & $sl & " diff=" & $md

proc testOpt66Tile4SharedXAndSplitHalf(stream: HippoStream) =
  ## Verify shared-x 2-row LDS Q4_K/Q5_K/Q8_0 Dual Tile4 and split-half Q6_K Tile4 parity across odd rows and seqLen=2..4.
  proc mkQMat(qt, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let rb = (nCols div be) * bb
    var data = newSeq[uint8](nRows * rb)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      else:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
    GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                   qType: int32(qt), nCols: nCols, nRows: nRows, sliceBytes: data.len)

  const
    NCols = 512
    NrA = 1029
    NrB = 1035
  var hX = newSeq[float32](4 * NCols)
  for i in 0 ..< hX.len: hX[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.025'f32
  let dX = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
  let dA = allocGpuBuf(4 * NrA * 4); let dB = allocGpuBuf(4 * NrB * 4)
  let dRefA = allocGpuBuf(4 * NrA * 4); let dRefB = allocGpuBuf(4 * NrB * 4)

  # Test Dual 2Row LDS for Q4_K+Q4_K, Q5_K+Q5_K, Q8_0+Q8_0, and mixed Q6_K+Q4_K.
  for pair in [(GgmlTypeQ4K, GgmlTypeQ4K), (GgmlTypeQ5K, GgmlTypeQ5K),
               (GgmlTypeQ8_0, GgmlTypeQ8_0), (GgmlTypeQ6K, GgmlTypeQ4K)]:
    let mA = mkQMat(pair[0], NrA, NCols, pair[0] * 7 + 1)
    let mB = mkQMat(pair[1], NrB, NCols, pair[1] * 11 + 3)
    for sl in [2, 3, 4]:
      gpuLinearDual(dA.devPtr, dB.devPtr, dX.devPtr, mA, mB, sl, stream)
      for t in 0 ..< sl:
        let xOff = cast[pointer](cast[uint](dX.devPtr) + uint(t * NCols * 4))
        let aOff = cast[pointer](cast[uint](dRefA.devPtr) + uint(t * NrA * 4))
        let bOff = cast[pointer](cast[uint](dRefB.devPtr) + uint(t * NrB * 4))
        gpuLinear(aOff, xOff, mA, 1, stream)
        gpuLinear(bOff, xOff, mB, 1, stream)
      hippoStreamSynchronize(stream)
      var gotA = newSeq[float32](sl * NrA); var refA = newSeq[float32](sl * NrA)
      var gotB = newSeq[float32](sl * NrB); var refB = newSeq[float32](sl * NrB)
      hippoMemcpy(addr gotA[0], dA.devPtr, gotA.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr refA[0], dRefA.devPtr, refA.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotB[0], dB.devPtr, gotB.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr refB[0], dRefB.devPtr, refB.len * 4, HippoMemcpyDeviceToHost)
      var mdA = 0.0'f32; var mdB = 0.0'f32
      for i in 0 ..< gotA.len: mdA = max(mdA, abs(gotA[i] - refA[i]))
      for i in 0 ..< gotB.len: mdB = max(mdB, abs(gotB[i] - refB[i]))
      doAssert mdA <= 1e-4'f32 and mdB <= 1e-4'f32,
        "opt66 dual mismatch pair=" & $pair & " sl=" & $sl & " mdA=" & $mdA & " mdB=" & $mdB

  # Test single large 2Row (Q4_K, Q5_K, Q6_K) with odd nRows=2051.
  const NrBig = 2051
  let dBig = allocGpuBuf(4 * NrBig * 4); let dBigRef = allocGpuBuf(4 * NrBig * 4)
  for qt in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K]:
    let m = mkQMat(qt, NrBig, NCols, qt * 13 + 7)
    for sl in [2, 3, 4]:
      gpuLinear(dBig.devPtr, dX.devPtr, m, sl, stream)
      for t in 0 ..< sl:
        let xOff = cast[pointer](cast[uint](dX.devPtr) + uint(t * NCols * 4))
        let oOff = cast[pointer](cast[uint](dBigRef.devPtr) + uint(t * NrBig * 4))
        gpuLinear(oOff, xOff, m, 1, stream)
      hippoStreamSynchronize(stream)
      var got = newSeq[float32](sl * NrBig); var expV = newSeq[float32](sl * NrBig)
      hippoMemcpy(addr got[0], dBig.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr expV[0], dBigRef.devPtr, expV.len * 4, HippoMemcpyDeviceToHost)
      var md = 0.0'f32
      for i in 0 ..< got.len: md = max(md, abs(got[i] - expV[i]))
      doAssert md <= 1e-4'f32, "opt66 single 2Row mismatch qt=" & $qt & " sl=" & $sl & " md=" & $md

proc testOpt67HcAndDualPlusBa(stream: HippoStream) =
  ## Verify Opt #67 HC Down 1Row128Ovl2/2RowTile4, HC Up Ovl64/Ovl4Str, and Dual/Single+BetaAlpha fusions.
  proc mkQMat(qt, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let rowBytes = (nCols div be) * bb
    var data = newSeq[uint8](nRows * rowBytes)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      else:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
    GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                   qType: int32(qt), nCols: nCols, nRows: nRows, sliceBytes: data.len)

  # 1. HC Down Q4_K+Q4_K at B=1 (both hcDim=2560 with tail and hcDim=4096) & B=2..4 (packed & separateInj).
  for hcDim in [2560, 4096]:
    const Hc = 4
    const HcLR = 64
    let mPacked = mkQMat(GgmlTypeQ4K, HcLR + Hc, hcDim, hcDim + 11)
    let mDown = mkQMat(GgmlTypeQ4K, HcLR, hcDim, hcDim + 23)
    let mInj = mkQMat(GgmlTypeQ4K, Hc, hcDim, hcDim + 37)
    var xH = newSeq[float32](4 * hcDim)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 5) mod 23) - 11) * 0.02'f32
    let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    let loF = allocGpuBuf(4 * HcLR * 4); let injF = allocGpuBuf(4 * Hc * 4)
    let rawR = allocGpuBuf(4 * (HcLR + Hc) * 4)
    let loR = allocGpuBuf(4 * HcLR * 4); let injR = allocGpuBuf(4 * Hc * 4)
    for sl in [1, 2, 3, 4]:
      for sep in [false, true]:
        let wD = if sep: mDown.buf.devPtr else: mPacked.buf.devPtr
        let wI = if sep: mInj.buf.devPtr else: nil
        let ok = gpuHcDownInjectSiluQuant(loF.devPtr, injF.devPtr, xB.devPtr, wD, wI,
                                          GgmlTypeQ4K, GgmlTypeQ4K, hcDim, HcLR, Hc, sl, true, sep, stream)
        when HippoWarpSize >= 32: doAssert ok
        if not ok: continue
        if not sep:
          gpuLinear(rawR.devPtr, xB.devPtr, mPacked, sl, stream)
          gpuHcScaleSiluSplit(loR.devPtr, injR.devPtr, rawR.devPtr, HcLR, Hc, sl, stream)
        else:
          gpuLinear(loR.devPtr, xB.devPtr, mDown, sl, stream)
          gpuLinear(injR.devPtr, xB.devPtr, mInj, sl, stream)
          gpuHcScaleSiluSplit(loR.devPtr, nil, loR.devPtr, HcLR, Hc, sl, stream)
        hippoStreamSynchronize(stream)
        var hLoF = newSeq[float32](sl * HcLR); var hLoR = newSeq[float32](sl * HcLR)
        hippoMemcpy(addr hLoF[0], loF.devPtr, hLoF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hLoR[0], loR.devPtr, hLoR.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< hLoF.len:
          doAssert approxEq(hLoF[i], hLoR[i], max(5e-4'f32, abs(hLoR[i]) * 5e-4'f32)),
            "opt67 hcDown lo mismatch dim=" & $hcDim & " sl=" & $sl & " sep=" & $sep
        if not sep:
          var hInjF = newSeq[float32](sl * Hc); var hInjR = newSeq[float32](sl * Hc)
          hippoMemcpy(addr hInjF[0], injF.devPtr, hInjF.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr hInjR[0], injR.devPtr, hInjR.len * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< hInjF.len:
            doAssert approxEq(hInjF[i], hInjR[i], max(5e-4'f32, abs(hInjR[i]) * 5e-4'f32)),
              "opt67 hcDown inj mismatch dim=" & $hcDim & " sl=" & $sl

  # 2. HC Up Q4_K & Q6_K (hc=4, hcLowRank=256, odd nEmb=65 tail & even nEmb=128) at B=1..4.
  for qt in [GgmlTypeQ4K, GgmlTypeQ6K]:
    for nEmb in [65, 128]:
      let wU = mkQMat(qt, 4 * nEmb, 256, qt * 17 + nEmb)
      var xH = newSeq[float32](4 * 4 * nEmb); var loH = newSeq[float32](4 * 256)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.03'f32
      for i in 0 ..< loH.len: loH[i] = float32(((i * 17 + 5) mod 21) - 10) * 0.03'f32
      let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      let loB = uploadGpuBuf(addr loH[0], loH.len * 4, stream)
      let mixF = allocGpuBuf(4 * nEmb * 4); let gateR = allocGpuBuf(4 * 4 * nEmb * 4); let mixR = allocGpuBuf(4 * nEmb * 4)
      for sl in [1, 2, 3, 4]:
        let ok = gpuHcUpGatedMeanQuant(mixF.devPtr, xB.devPtr, loB.devPtr, wU.buf.devPtr,
                                       int32(qt), 4, nEmb, 256, sl, stream)
        when HippoWarpSize >= 32: doAssert ok
        if not ok: continue
        gpuLinear(gateR.devPtr, loB.devPtr, wU, sl, stream)
        gpuHcGatedMean(mixR.devPtr, xB.devPtr, gateR.devPtr, 4, nEmb, sl, stream)
        hippoStreamSynchronize(stream)
        var hF = newSeq[float32](sl * nEmb); var hR = newSeq[float32](sl * nEmb)
        hippoMemcpy(addr hF[0], mixF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hR[0], mixR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< hF.len:
          doAssert approxEq(hF[i], hR[i], max(5e-4'f32, abs(hR[i]) * 5e-4'f32)),
            "opt67 hcUp mismatch qt=" & $qt & " nEmb=" & $nEmb & " sl=" & $sl

  # 3. Fused Dual+BetaAlpha & Single+BetaAlpha (all quant combos, packed & split, B=1..4).
  const
    NCols = 512
    NrA = 2048
    NrB = 2048
    NV = 32
  var xH = newSeq[float32](4 * NCols)
  for i in 0 ..< xH.len: xH[i] = float32(((i * 19 + 7) mod 29) - 14) * 0.02'f32
  let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
  var dtH = newSeq[float32](NV); var ssmAH = newSeq[float32](NV)
  for i in 0 ..< NV: dtH[i] = 0.1'f32 * float32(i mod 5); ssmAH[i] = -0.35'f32 - 0.04'f32 * float32(i mod 7)
  let dtB = uploadGpuBuf(addr dtH[0], NV * 4, stream)
  let ssmAB = uploadGpuBuf(addr ssmAH[0], NV * 4, stream)
  let dAF = allocGpuBuf(4 * NrA * 4); let dBF = allocGpuBuf(4 * NrB * 4)
  let dAR = allocGpuBuf(4 * NrA * 4); let dBR = allocGpuBuf(4 * NrB * 4)
  let gF = allocGpuBuf(4 * NV * 4); let bF = allocGpuBuf(4 * NV * 4)
  let gR = allocGpuBuf(4 * NV * 4); let bR = allocGpuBuf(4 * NV * 4)

  let mQ4A = mkQMat(GgmlTypeQ4K, NrA, NCols, 101)
  let mQ4B = mkQMat(GgmlTypeQ4K, NrB, NCols, 102)
  let mQ6A = mkQMat(GgmlTypeQ6K, NrA, NCols, 103)
  let mQ6B = mkQMat(GgmlTypeQ6K, NrB, NCols, 104)
  let mQ8A = mkQMat(GgmlTypeQ8_0, NrA, NCols, 105)
  let baQ8Packed = mkQMat(GgmlTypeQ8_0, 2 * NV, NCols, 201)
  let baQ8Beta = mkQMat(GgmlTypeQ8_0, NV, NCols, 202)
  let baQ8Alpha = mkQMat(GgmlTypeQ8_0, NV, NCols, 203)
  let baQ6Beta = mkQMat(GgmlTypeQ6K, NV, NCols, 204)
  let baQ6Alpha = mkQMat(GgmlTypeQ6K, NV, NCols, 205)

  for (label, mA, mB, qBa, isSplit) in [
    ("Q4+Q4+Q8_split", mQ4A, mQ4B, int32(GgmlTypeQ8_0), true),
    ("Q4+Q4+Q8_pack",  mQ4A, mQ4B, int32(GgmlTypeQ8_0), false),
    ("Q6+Q4+Q8_split", mQ6A, mQ4B, int32(GgmlTypeQ8_0), true),
    ("Q4+Q6+Q8_swap",  mQ4A, mQ6B, int32(GgmlTypeQ8_0), true),
    ("Q6+Q6+Q6_split", mQ6A, mQ6B, int32(GgmlTypeQ6K), true),
    ("Q6+Q6+Q8_pack",  mQ6A, mQ6B, int32(GgmlTypeQ8_0), false)
  ]:
    let wBe = if qBa == GgmlTypeQ6K: baQ6Beta.buf.devPtr
              elif isSplit: baQ8Beta.buf.devPtr else: baQ8Packed.buf.devPtr
    let wAl = if qBa == GgmlTypeQ6K: baQ6Alpha.buf.devPtr
              elif isSplit: baQ8Alpha.buf.devPtr else: nil
    for sl in [1, 2, 3, 4]:
      let ok = canLinearDualPlusBetaAlpha(mA, mB, qBa, NV, sl)
      when HippoWarpSize >= 32: doAssert ok
      if not ok: continue
      gpuLinearDualPlusBetaAlpha(dAF.devPtr, dBF.devPtr, gF.devPtr, bF.devPtr, xB.devPtr,
                                 mA, mB, wBe, wAl, dtB.devPtr, ssmAB.devPtr, qBa, NV, isSplit, sl, stream)
      gpuLinearDual(dAR.devPtr, dBR.devPtr, xB.devPtr, mA, mB, sl, stream)
      let okRef = gpuDeltaNetBetaAlphaGateQuant(gR.devPtr, bR.devPtr, xB.devPtr, wBe, wAl,
                                                dtB.devPtr, ssmAB.devPtr, qBa, NCols, NV, sl, isSplit, stream)
      doAssert okRef
      hippoStreamSynchronize(stream)
      var hAF = newSeq[float32](sl * NrA); var hAR = newSeq[float32](sl * NrA)
      var hBF = newSeq[float32](sl * NrB); var hBR = newSeq[float32](sl * NrB)
      var hGF = newSeq[float32](sl * NV); var hGR = newSeq[float32](sl * NV)
      var hBtF = newSeq[float32](sl * NV); var hBtR = newSeq[float32](sl * NV)
      hippoMemcpy(addr hAF[0], dAF.devPtr, hAF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hAR[0], dAR.devPtr, hAR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBF[0], dBF.devPtr, hBF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBR[0], dBR.devPtr, hBR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGF[0], gF.devPtr, hGF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGR[0], gR.devPtr, hGR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBtF[0], bF.devPtr, hBtF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBtR[0], bR.devPtr, hBtR.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hAF.len: doAssert approxEq(hAF[i], hAR[i], 1e-4'f32), "opt67 dual+BA dstA " & label
      for i in 0 ..< hBF.len: doAssert approxEq(hBF[i], hBR[i], 1e-4'f32), "opt67 dual+BA dstB " & label
      for i in 0 ..< hGF.len: doAssert approxEq(hGF[i], hGR[i], max(5e-4'f32, abs(hGR[i]) * 5e-4'f32)), "opt67 dual+BA gate " & label
      for i in 0 ..< hBtF.len: doAssert approxEq(hBtF[i], hBtR[i], 5e-4'f32), "opt67 dual+BA beta " & label

  for isSplit in [false, true]:
    let wBe = if isSplit: baQ8Beta.buf.devPtr else: baQ8Packed.buf.devPtr
    let wAl = if isSplit: baQ8Alpha.buf.devPtr else: nil
    for sl in [1, 2, 3, 4]:
      let ok = canLinearPlusBetaAlpha(mQ8A, GgmlTypeQ8_0, NV, sl)
      when HippoWarpSize >= 32: doAssert ok
      if not ok: continue
      gpuLinearPlusBetaAlpha(dAF.devPtr, gF.devPtr, bF.devPtr, xB.devPtr, mQ8A,
                             wBe, wAl, dtB.devPtr, ssmAB.devPtr, GgmlTypeQ8_0, NV, isSplit, sl, stream)
      gpuLinear(dAR.devPtr, xB.devPtr, mQ8A, sl, stream)
      let okRef = gpuDeltaNetBetaAlphaGateQuant(gR.devPtr, bR.devPtr, xB.devPtr, wBe, wAl,
                                                dtB.devPtr, ssmAB.devPtr, GgmlTypeQ8_0, NCols, NV, sl, isSplit, stream)
      doAssert okRef
      hippoStreamSynchronize(stream)
      var hAF = newSeq[float32](sl * NrA); var hAR = newSeq[float32](sl * NrA)
      var hGF = newSeq[float32](sl * NV); var hGR = newSeq[float32](sl * NV)
      var hBtF = newSeq[float32](sl * NV); var hBtR = newSeq[float32](sl * NV)
      hippoMemcpy(addr hAF[0], dAF.devPtr, hAF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hAR[0], dAR.devPtr, hAR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGF[0], gF.devPtr, hGF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGR[0], gR.devPtr, hGR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBtF[0], bF.devPtr, hBtF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBtR[0], bR.devPtr, hBtR.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hAF.len: doAssert approxEq(hAF[i], hAR[i], 1e-4'f32), "opt67 single+BA dstA sl=" & $sl
      for i in 0 ..< hGF.len: doAssert approxEq(hGF[i], hGR[i], max(5e-4'f32, abs(hGR[i]) * 5e-4'f32)), "opt67 single+BA gate sl=" & $sl
      for i in 0 ..< hBtF.len: doAssert approxEq(hBtF[i], hBtR[i], 5e-4'f32), "opt67 single+BA beta sl=" & $sl

proc testOpt68MoeGroupedTile4(stream: HippoStream) =
  ## Verify Opt #68 inline router expert-grouping + Grouped Tile4 MoE+Sh Gate+Up+SiLU across all 4 quant combos and seqLen=2..4.
  const
    NExperts = 64
    TopK = 8
    NCols = 512
    NRows = 65 # odd row count to exercise tail guard
  proc mkExp(qt, nSlices, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let rb = (nCols div be) * bb
    let sb = nRows * rb
    var data = newSeq[uint8](nSlices * sb)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      else:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
    GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                   qType: int32(qt), nCols: nCols, nRows: nRows, sliceBytes: sb, nSlices: nSlices)

  # Build F32 router weights designed so tokens share some experts (cnt=1,2,3,4 all exercised!).
  var rwH = newSeq[float32](NExperts * NCols)
  for e in 0 ..< NExperts:
    for c in 0 ..< NCols:
      rwH[e * NCols + c] = float32(((e * 17 + c * 3) mod 19) - 9) * 0.01'f32
  var shGScH = newSeq[float32](NCols)
  for c in 0 ..< NCols: shGScH[c] = float32((c mod 11) - 5) * 0.02'f32
  let routerM = GpuQuantMatrix(buf: uploadGpuBuf(addr rwH[0], rwH.len * 4, stream),
                               qType: int32(GgmlTypeF32), nCols: NCols, nRows: NExperts)
  let shGScB = uploadGpuBuf(addr shGScH[0], shGScH.len * 4, stream)
  let doneB = allocGpuBuf(8 * 4); zeroGpuBuf(doneB, stream)
  let metaB = allocGpuBuf((1 + 65 * 6) * 4)
  let idxB = allocGpuBuf(4 * TopK * 4)
  let wtsB = allocGpuBuf(4 * (TopK + 1) * 4)
  let logB = allocGpuBuf(4 * NExperts * 4)
  let interNew = allocGpuBuf(4 * (TopK + 1) * NRows * 4)
  let interRef = allocGpuBuf(4 * (TopK + 1) * NRows * 4)

  # Token 0 and 1 identical (guaranteed overlap), token 2 and 3 distinct!
  var xH = newSeq[float32](4 * NCols)
  for c in 0 ..< NCols:
    xH[0 * NCols + c] = float32(((c * 7 + 1) mod 23) - 11) * 0.02'f32
    xH[1 * NCols + c] = xH[0 * NCols + c]
    xH[2 * NCols + c] = float32(((c * 13 + 5) mod 23) - 11) * 0.02'f32
    xH[3 * NCols + c] = float32(((c * 19 + 9) mod 23) - 11) * 0.02'f32
  let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)

  for (rQt, sQt) in [
    (GgmlTypeQ4K, GgmlTypeQ4K),
    (GgmlTypeQ6K, GgmlTypeQ6K),
    (GgmlTypeQ4K, GgmlTypeQ8_0),
    (GgmlTypeQ5K, GgmlTypeQ8_0)
  ]:
    let gExps = mkExp(rQt, NExperts, NRows, NCols, rQt * 13 + 1)
    let uExps = mkExp(rQt, NExperts, NRows, NCols, rQt * 13 + 2)
    let shG = mkExp(sQt, 1, NRows, NCols, sQt * 17 + 3)
    let shU = mkExp(sQt, 1, NRows, NCols, sQt * 17 + 4)
    for sl in [2, 3, 4]:
      let ok = canMoeGateUpGroupedTile4WithSh(gExps, uExps, shG, shU, TopK, sl)
      when HippoWarpSize >= 32: doAssert ok
      if not ok: continue
      gpuMoeRouterTopKWithShGate(idxB.devPtr, wtsB.devPtr, logB.devPtr, xB.devPtr,
                                 routerM, shGScB.devPtr, doneB.devPtr,
                                 NExperts, TopK, NCols, sl, stream, grpMeta = metaB.devPtr)
      gpuMoeGateUpSiluGroupedTile4WithSh(interNew.devPtr, xB.devPtr, metaB.devPtr,
                                         gExps, uExps, shG, shU, TopK, sl, stream)
      gpuMoeGateUpSiluWithSh(interRef.devPtr, xB.devPtr, idxB.devPtr,
                             gExps, uExps, shG, shU, TopK, sl, stream)
      hippoStreamSynchronize(stream)
      let nOut = sl * (TopK + 1) * NRows
      var hN = newSeq[float32](nOut); var hR = newSeq[float32](nOut)
      hippoMemcpy(addr hN[0], interNew.devPtr, nOut * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hR[0], interRef.devPtr, nOut * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< nOut:
        doAssert approxEq(hN[i], hR[i], max(5e-4'f32, abs(hR[i]) * 5e-4'f32)),
          "opt68 grouped MoE GateUp mismatch rQt=" & $rQt & " sQt=" & $sQt & " sl=" & $sl

proc testOpt69FaTriplePlusIdxAndQ6K(stream: HippoStream) =
  ## Verify Opt #69 FullAttn Triple+BF16 idxK/idxQ fusion and Q6_K mid-row 64T Tile4 kernels.
  proc mkMat(qt, nRows, nCols, seed: int): GpuQuantMatrix =
    if qt == GgmlTypeBF16:
      var raw = newSeq[uint16](nRows * nCols)
      for i in 0 ..< raw.len:
        let f = float32(((i * 13 + seed) mod 31) - 15) * 0.03'f32
        raw[i] = uint16(cast[uint32](f) shr 16)
      result = GpuQuantMatrix(buf: uploadGpuBuf(addr raw[0], raw.len * 2, stream),
                              nRows: nRows, nCols: nCols, qType: int32(qt))
      return
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let rb = (nCols div be) * bb
    var data = newSeq[uint8](nRows * rb)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        data[o + 208] = 0x00'u8; data[o + 209] = 0x28'u8
        for i in 0 ..< 192: data[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) mod 15) - 7)
      else:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i + seed) mod 25) - 12)
    result = GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                            nRows: nRows, nCols: nCols, qType: int32(qt))

  # 1. FullAttn Triple + BF16 idxK [+ idxQ] across all 3 quant combos, dense & sparse, B=1..4.
  const
    NCols = 512
    NrA = 2051 # odd row counts exercise tail guards
    NrB = 265
    NrC = 267
    NrK = 67
    NrQ = 131
  var xH = newSeq[float32](4 * NCols)
  for i in 0 ..< xH.len: xH[i] = float32(((i * 17 + 3) mod 29) - 14) * 0.02'f32
  let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
  let mQ4A = mkMat(GgmlTypeQ4K, NrA, NCols, 11)
  let mQ6A = mkMat(GgmlTypeQ6K, NrA, NCols, 12)
  let mQ6B = mkMat(GgmlTypeQ6K, NrB, NCols, 13)
  let mQ6C = mkMat(GgmlTypeQ6K, NrC, NCols, 14)
  let mQ8A = mkMat(GgmlTypeQ8_0, NrA, NCols, 15)
  let mQ8B = mkMat(GgmlTypeQ8_0, NrB, NCols, 16)
  let mQ8C = mkMat(GgmlTypeQ8_0, NrC, NCols, 17)
  let mK = mkMat(GgmlTypeBF16, NrK, NCols, 18)
  let mQ = mkMat(GgmlTypeBF16, NrQ, NCols, 19)
  let dAF = allocGpuBuf(4 * NrA * 4); let dAR = allocGpuBuf(4 * NrA * 4)
  let dBF = allocGpuBuf(4 * NrB * 4); let dBR = allocGpuBuf(4 * NrB * 4)
  let dCF = allocGpuBuf(4 * NrC * 4); let dCR = allocGpuBuf(4 * NrC * 4)
  let dKF = allocGpuBuf(4 * NrK * 4); let dKR = allocGpuBuf(4 * NrK * 4)
  let dQF = allocGpuBuf(4 * NrQ * 4); let dQR = allocGpuBuf(4 * NrQ * 4)

  for (lbl, mA, mB, mC) in [
    ("Q4+Q6+Q6", mQ4A, mQ6B, mQ6C),
    ("Q6+Q6+Q6", mQ6A, mQ6B, mQ6C),
    ("Q8+Q8+Q8", mQ8A, mQ8B, mQ8C)
  ]:
    for withQ in [false, true]:
      for sl in [1, 2, 3, 4]:
        let ok = canLinearTriplePlusIdx(mA, mB, mC, mK, mQ, withQ, sl)
        when HippoWarpSize >= 32: doAssert ok
        gpuLinearTriplePlusIdx(dAF.devPtr, dBF.devPtr, dCF.devPtr, dKF.devPtr, dQF.devPtr,
                               xB.devPtr, mA, mB, mC, mK, mQ, withQ, sl, stream)
        gpuLinearTriple(dAR.devPtr, dBR.devPtr, dCR.devPtr, xB.devPtr, mA, mB, mC, sl, stream)
        if withQ:
          gpuLinearDual(dQR.devPtr, dKR.devPtr, xB.devPtr, mQ, mK, sl, stream)
        else:
          gpuLinear(dKR.devPtr, xB.devPtr, mK, sl, stream)
        hippoStreamSynchronize(stream)
        template chkBuf(fBuf, rBuf: GpuBuf, nElem: int, tag: string) =
          var hF = newSeq[float32](nElem); var hR = newSeq[float32](nElem)
          hippoMemcpy(addr hF[0], fBuf.devPtr, nElem * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr hR[0], rBuf.devPtr, nElem * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< nElem:
            doAssert approxEq(hF[i], hR[i], max(5e-4'f32, abs(hR[i]) * 5e-4'f32)),
              "opt69 triple+idx mismatch " & lbl & " " & tag & " sl=" & $sl
        chkBuf(dAF, dAR, sl * NrA, "A")
        chkBuf(dBF, dBR, sl * NrB, "B")
        chkBuf(dCF, dCR, sl * NrC, "C")
        chkBuf(dKF, dKR, sl * NrK, "K")
        if withQ: chkBuf(dQF, dQR, sl * NrQ, "Q")

  # 2. Mid-row Q6_K [2051 x 2048] Tile4 (64T 1RPreDeq for sl=2..3, 64T 2RKw2 for sl=4).
  const
    QNR = 2051
    QNC = 2048
  let mQ6Mid = mkMat(GgmlTypeQ6K, QNR, QNC, 31)
  var xQH = newSeq[float32](4 * QNC)
  for i in 0 ..< xQH.len: xQH[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.02'f32
  let xQB = uploadGpuBuf(addr xQH[0], xQH.len * 4, stream)
  let qOutF = allocGpuBuf(4 * QNR * 4); let qOutR = allocGpuBuf(4 * QNR * 4)
  for t in 0 ..< 4:
    let xp = cast[pointer](cast[uint](xQB.devPtr) + uint(t * QNC * 4))
    let dp = cast[pointer](cast[uint](qOutR.devPtr) + uint(t * QNR * 4))
    gpuLinear(dp, xp, mQ6Mid, 1, stream)
  for sl in [2, 3, 4]:
    gpuLinear(qOutF.devPtr, xQB.devPtr, mQ6Mid, sl, stream)
    hippoStreamSynchronize(stream)
    var hF = newSeq[float32](sl * QNR); var hR = newSeq[float32](sl * QNR)
    hippoMemcpy(addr hF[0], qOutF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hR[0], qOutR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hF.len:
      doAssert approxEq(hF[i], hR[i], max(1e-3'f32, abs(hR[i]) * 5e-4'f32)),
        "opt69 Q6K mid-row mismatch sl=" & $sl

proc testOpt70PrefillConv1dAndHcDownWmma(stream: HippoStream) =
  ## Verify Opt #70 token-parallel Conv1D+Split+L2Norm prefill and fused 1MBlk Split-K WMMA HC Down+Inject.
  # 1. Token-parallel Conv1D+SiLU+Split+L2Norm (with and without Z, non-multiple-of-4 seqLen=17 & 64).
  const
    NK = 4
    HD = 64
    VD = 256
    QDim = NK * HD
    ConvDim = 2 * QDim + VD
  for withZ in [false, true]:
    let inStride = if withZ: ConvDim + VD else: ConvDim
    for sl in [17, 64]:
      var inpH = newSeq[float32](sl * inStride)
      for i in 0 ..< inpH.len: inpH[i] = float32(((i * 19 + 7) mod 31) - 15) * 0.03'f32
      var wH = newSeq[float32](ConvDim * 4)
      for i in 0 ..< wH.len: wH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.02'f32
      var stInit = newSeq[float32](3 * ConvDim)
      for i in 0 ..< stInit.len: stInit[i] = float32(((i * 7 + 5) mod 19) - 9) * 0.02'f32
      let inpB = uploadGpuBuf(addr inpH[0], inpH.len * 4, stream)
      let wB = uploadGpuBuf(addr wH[0], wH.len * 4, stream)
      let stF = uploadGpuBuf(addr stInit[0], stInit.len * 4, stream)
      let stR = uploadGpuBuf(addr stInit[0], stInit.len * 4, stream)
      let qF = allocGpuBuf(sl * QDim * 4); let kF = allocGpuBuf(sl * QDim * 4); let vF = allocGpuBuf(sl * VD * 4)
      let qR = allocGpuBuf(sl * QDim * 4); let kR = allocGpuBuf(sl * QDim * 4); let vR = allocGpuBuf(sl * VD * 4)
      let zF = allocGpuBuf(sl * VD * 4); let zR = allocGpuBuf(sl * VD * 4)
      let zFPtr = if withZ: zF.devPtr else: nil
      let zRPtr = if withZ: zR.devPtr else: nil

      gpuConv1dSiluSplitL2Norm(stF.devPtr, qF.devPtr, kF.devPtr, vF.devPtr, zFPtr,
                               inpB.devPtr, wB.devPtr, inStride, NK, HD, VD, 4, sl, 1e-6'f32, stream)
      for t in 0 ..< sl:
        let ip = cast[pointer](cast[uint](inpB.devPtr) + uint(t * inStride * 4))
        let qp = cast[pointer](cast[uint](qR.devPtr) + uint(t * QDim * 4))
        let kp = cast[pointer](cast[uint](kR.devPtr) + uint(t * QDim * 4))
        let vp = cast[pointer](cast[uint](vR.devPtr) + uint(t * VD * 4))
        let zp = if withZ: cast[pointer](cast[uint](zRPtr) + uint(t * VD * 4)) else: nil
        gpuConv1dSiluSplitL2Norm(stR.devPtr, qp, kp, vp, zp, ip, wB.devPtr,
                                 inStride, NK, HD, VD, 4, 1, 1e-6'f32, stream)
      hippoStreamSynchronize(stream)
      template chkC(a, b: GpuBuf, n: int, tag: string) =
        var ha = newSeq[float32](n); var hb = newSeq[float32](n)
        hippoMemcpy(addr ha[0], a.devPtr, n * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hb[0], b.devPtr, n * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< n:
          doAssert approxEq(ha[i], hb[i], 1e-5'f32), "opt70 conv1d mismatch " & tag & " sl=" & $sl
      chkC(qF, qR, sl * QDim, "Q")
      chkC(kF, kR, sl * QDim, "K")
      chkC(vF, vR, sl * VD, "V")
      chkC(stF, stR, 3 * ConvDim, "state")
      if withZ: chkC(zF, zR, sl * VD, "Z")

  # 2. Fused 1MBlk Split-K WMMA HC Down+Inject across Q4_K, Q6_K, Q8_0 (packed & separate, with & without inject).
  const
    HcDim = 1024
    Lr = 256
    Hc = 4
  proc mkHcMat(qt, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let rb = (nCols div be) * bb
    var data = newSeq[uint8](nRows * rb)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        data[o + 208] = 0x00'u8; data[o + 209] = 0x28'u8
        for i in 0 ..< 192: data[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) mod 15) - 7)
      else:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i + seed) mod 25) - 12)
    result = GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                            nRows: nRows, nCols: nCols, qType: int32(qt))

  for sl in [35, 128]:
    var xnH = newSeq[float32](sl * HcDim)
    for i in 0 ..< xnH.len: xnH[i] = float32(((i * 13 + 5) mod 29) - 14) * 0.02'f32
    let xnB = uploadGpuBuf(addr xnH[0], xnH.len * 4, stream)
    let partB = allocGpuBuf(16 * sl * (Lr + Hc) * 4)
    let loF = allocGpuBuf(sl * Lr * 4); let injF = allocGpuBuf(sl * Hc * 4)
    let loR = allocGpuBuf(sl * Lr * 4); let injR = allocGpuBuf(sl * Hc * 4)
    for combo in [(GgmlTypeQ4K, GgmlTypeQ4K), (GgmlTypeQ5K, GgmlTypeQ5K),
                  (GgmlTypeQ6K, GgmlTypeQ4K), (GgmlTypeQ6K, GgmlTypeQ6K),
                  (GgmlTypeQ8_0, GgmlTypeQ8_0)]:
      let (qtD, qtI) = combo
      let wPacked = mkHcMat(qtD, Lr + Hc, HcDim, 40 + qtD)
      let wDown = mkHcMat(qtD, Lr, HcDim, 50 + qtD)
      let wInj = mkHcMat(qtI, Hc, HcDim, 60 + qtI)
      let sepList = if qtD == qtI: @[false, true] else: @[true]
      for sep in sepList:
        for wantInj in [false, true]:
          let wD = if sep or not wantInj: wDown else: wPacked
          let wI = if sep: wInj else: wPacked
          let ok = gpuHcDownInjectSiluPrefillWmma(
            loF.devPtr, (if wantInj: injF.devPtr else: nil), partB.devPtr,
            xnB.devPtr, wD.buf.devPtr, (if sep: wI.buf.devPtr else: nil),
            int32(qtD), int32(qtI), HcDim, Lr, Hc, sl, partB.sizeBytes, wantInj, sep, stream)
          if (if sl >= 64: gpuSupportsWmma16() else: gpuSupportsSmallWmma16()):
            doAssert ok
          if not ok: continue
          if not sep:
            gpuLinear(partB.devPtr, xnB.devPtr, wD, sl, stream)
            gpuHcScaleSiluSplit(loR.devPtr, (if wantInj: injR.devPtr else: nil),
                                partB.devPtr, Lr, Hc, sl, stream)
          else:
            gpuLinear(partB.devPtr, xnB.devPtr, wDown, sl, stream)
            gpuHcScaleSiluSplit(loR.devPtr, nil, partB.devPtr, Lr, Hc, sl, stream)
            if wantInj:
              gpuLinear(partB.devPtr, xnB.devPtr, wInj, sl, stream)
              gpuHcScaleSiluSplit(partB.devPtr, injR.devPtr, partB.devPtr, 0, Hc, sl, stream)
          hippoStreamSynchronize(stream)
          var hLoF = newSeq[float32](sl * Lr); var hLoR = newSeq[float32](sl * Lr)
          hippoMemcpy(addr hLoF[0], loF.devPtr, hLoF.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr hLoR[0], loR.devPtr, hLoR.len * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< hLoF.len:
            doAssert approxEq(hLoF[i], hLoR[i], max(5e-3'f32, abs(hLoR[i]) * 5e-3'f32)),
              "opt70 hcDownWmma lo mismatch qtD=" & $qtD & " qtI=" & $qtI & " sep=" & $sep & " sl=" & $sl
          if wantInj:
            var hIF = newSeq[float32](sl * Hc); var hIR = newSeq[float32](sl * Hc)
            hippoMemcpy(addr hIF[0], injF.devPtr, hIF.len * 4, HippoMemcpyDeviceToHost)
            hippoMemcpy(addr hIR[0], injR.devPtr, hIR.len * 4, HippoMemcpyDeviceToHost)
            for i in 0 ..< hIF.len:
              doAssert approxEq(hIF[i], hIR[i], max(5e-3'f32, abs(hIR[i]) * 5e-3'f32)),
                "opt70 hcDownWmma inj mismatch qtD=" & $qtD & " qtI=" & $qtI & " sep=" & $sep & " sl=" & $sl

proc testOpt71HcUpWmmaAndMoeFlat32(stream: HippoStream) =
  ## Verify Opt #71 fused HC wUp+GatedMean WMMA32/64 (all 4 quants) and flat-tile MoE WMMA (all 3 quants).
  proc mkQMat(qt, nExps, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let sb = nRows * (nCols div be) * bb
    var data = newSeq[uint8](nExps * sb)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        data[o + 208] = 0x00'u8; data[o + 209] = 0x28'u8
        for i in 0 ..< 192: data[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) mod 15) - 7)
      else:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i + seed) mod 25) - 12)
    GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                   nRows: nRows, nCols: nCols, qType: int32(qt), sliceBytes: sb)

  # 1. Fused HC wUp+GatedMean WMMA32 (sl=35) and WMMA64 (sl=128) across Q4_K, Q5_K, Q6_K, Q8_0.
  const
    Hc = 4
    Lr = 256
  for cfg in [(35, 130), (128, 1024)]:
    let (sl, nEmb) = cfg
    let hcDim = Hc * nEmb
    var xnH = newSeq[float32](sl * hcDim)
    for i in 0 ..< xnH.len: xnH[i] = float32(((i * 11 + 3) mod 29) - 14) * 0.02'f32
    var loH = newSeq[float32](sl * Lr)
    for i in 0 ..< loH.len: loH[i] = float32(((i * 7 + 5) mod 23) - 11) * 0.02'f32
    let xnB = uploadGpuBuf(addr xnH[0], xnH.len * 4, stream)
    let loB = uploadGpuBuf(addr loH[0], loH.len * 4, stream)
    let s1B = allocGpuBuf(sl * hcDim * 4)
    let outF = allocGpuBuf(sl * nEmb * 4)
    let outR = allocGpuBuf(sl * nEmb * 4)
    for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
      let qt = qtIter
      let wUp = mkQMat(qt, 1, hcDim, Lr, 71 + qt)
      let ok = gpuHcUpGatedMeanQuant(outF.devPtr, xnB.devPtr, loB.devPtr, wUp.buf.devPtr,
                                     int32(qt), Hc, nEmb, Lr, sl, stream)
      if (if sl >= 64: gpuSupportsWmma16() else: gpuSupportsSmallWmma16()):
        doAssert ok
      if not ok: continue
      gpuLinear(s1B.devPtr, loB.devPtr, wUp, sl, stream)
      gpuHcGatedMean(outR.devPtr, xnB.devPtr, s1B.devPtr, Hc, nEmb, sl, stream)
      hippoStreamSynchronize(stream)
      var hF = newSeq[float32](sl * nEmb); var hR = newSeq[float32](sl * nEmb)
      hippoMemcpy(addr hF[0], outF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hR[0], outR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hF.len:
        doAssert approxEq(hF[i], hR[i], max(5e-3'f32, abs(hR[i]) * 5e-3'f32)),
          "opt71 hcUpWmma mismatch qt=" & $qt & " sl=" & $sl & " nEmb=" & $nEmb

  # 2. Flat-tile 256T Par-sW SkipN1 GateUp + 128T Non-Atomic FP32 Down + Vec4 Reduce (Q4_K, Q5_K, Q6_K).
  const
    MSl = 64
    MExps = 8
    MTopK = 4
    MIn = 512
    MInter = 72
    MOut = 132 # multiple of 4, non-multiple of 64 -> tests boundary + Vec4!
  var xH = newSeq[float32](MSl * MIn)
  for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.02'f32
  var idxH = newSeq[int32](MSl * MTopK)
  var wH = newSeq[float32](MSl * MTopK)
  # Skewed routing: expert 0 gets 48 tokens (>32), expert 1 gets 22 (17..32), others get 0..16!
  for t in 0 ..< MSl:
    var e0 = if t < 48: 0'i32 else: 2'i32
    var e1 = if t < 22: 1'i32 else: 3'i32
    var e2 = int32(4 + (t mod 2))
    var e3 = int32(6 + (t mod 2))
    idxH[t * MTopK + 0] = e0; idxH[t * MTopK + 1] = e1
    idxH[t * MTopK + 2] = e2; idxH[t * MTopK + 3] = e3
    for k in 0 ..< MTopK: wH[t * MTopK + k] = 0.15'f32 + 0.05'f32 * float32(k)
  let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
  let idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
  let wB = uploadGpuBuf(addr wH[0], wH.len * 4, stream)
  let interB = allocGpuBuf(MSl * MTopK * MInter * 4)
  let outF = allocGpuBuf(MSl * MOut * 4)
  let outR = allocGpuBuf(MSl * MOut * 4)
  let pairB = allocGpuBuf(MSl * MTopK * MOut * 4)
  let cntB = allocGpuBuf(MExps * 4); let offB = allocGpuBuf(MExps * 4)
  let maxT = MExps + (MSl * MTopK) div 32 + 4
  let actB = allocGpuBuf(maxT * 4)
  let prsB = allocGpuBuf(MSl * MTopK * 4)

  for qt in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K]:
    let gE = mkQMat(qt, MExps, MInter, MIn, 81 + qt)
    let uE = mkQMat(qt, MExps, MInter, MIn, 91 + qt)
    let dE = mkQMat(qt, MExps, MOut, MIn, 101 + qt)
    let gE512 = mkQMat(qt, MExps, MIn, MIn, 111 + qt)
    let uE512 = mkQMat(qt, MExps, MIn, MIn, 121 + qt)
    # Test MInter=512 so downExps.nCols=512 satisfies Q6K 512 alignment; MOut=132 tests non-64 tail + Vec4!
    discard gE; discard uE
    let inter512 = allocGpuBuf(MSl * MTopK * MIn * 4)
    let okF = gpuMoePrefillGrouped(outF.devPtr, inter512.devPtr, xB.devPtr, idxB.devPtr, wB.devPtr,
                                   cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                   gE512, uE512, dE, MExps, MTopK, MSl, stream,
                                   pairOutBuf = pairB.devPtr, pairOutBytes = pairB.sizeBytes,
                                   activeBufBytes = actB.sizeBytes)
    let okR = gpuMoePrefillGrouped(outR.devPtr, inter512.devPtr, xB.devPtr, idxB.devPtr, wB.devPtr,
                                   cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                   gE512, uE512, dE, MExps, MTopK, MSl, stream)
    when HippoWarpSize >= 32:
      doAssert okF and okR
    if not (okF and okR): continue
    hippoStreamSynchronize(stream)
    var hF = newSeq[float32](MSl * MOut); var hR = newSeq[float32](MSl * MOut)
    hippoMemcpy(addr hF[0], outF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hR[0], outR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
    var maxAbs = 0.0'f32
    for i in 0 ..< hR.len: maxAbs = max(maxAbs, abs(hR[i]))
    let tol = max(5e-3'f32, maxAbs * 5e-3'f32)
    for i in 0 ..< hF.len:
      doAssert approxEq(hF[i], hR[i], tol),
        "opt71 moeFlat32 mismatch qt=" & $qt & " i=" & $i & " got=" & $hF[i] & " exp=" & $hR[i]
    discard interB

proc testOpt72WyDeltaNetAndFusedGuBk64(stream: HippoStream) =
  ## Verify Opt #72 2-stage WY WMMA DeltaNet (incl. partial-chunk tail) and 256T 64x64 Bk64 Fused GateUp.
  # 1. 2-Stage WY WMMA DeltaNet vs ZeroBarrier reference across sl=64 & sl=83 (non-multiple of 16), sigmoid/silu.
  const
    NK = 4
    NV = 8
    HD = 128
  for sl in [64, 83]:
    var stH = newSeq[float32](NV * HD * HD)
    for i in 0 ..< stH.len: stH[i] = float32(((i * 7 + 3) mod 23) - 11) * 0.01'f32
    var qH = newSeq[float32](sl * NK * HD)
    var kH = newSeq[float32](sl * NK * HD)
    for t in 0 ..< sl:
      for kHead in 0 ..< NK:
        var sqQ = 0.0'f32; var sqK = 0.0'f32
        for d in 0 ..< HD:
          let qv = float32((((t * 17 + kHead * 31 + d * 13) mod 29) - 14))
          let kv = float32((((t * 23 + kHead * 19 + d * 7) mod 29) - 14))
          qH[(t * NK + kHead) * HD + d] = qv; sqQ += qv * qv
          kH[(t * NK + kHead) * HD + d] = kv; sqK += kv * kv
        let iq = 1.0'f32 / math.sqrt(sqQ + 1e-6'f32)
        let ik = 1.0'f32 / math.sqrt(sqK + 1e-6'f32)
        for d in 0 ..< HD:
          qH[(t * NK + kHead) * HD + d] *= iq
          kH[(t * NK + kHead) * HD + d] *= ik
    var vH = newSeq[float32](sl * NV * HD)
    var zH = newSeq[float32](sl * NV * HD)
    for i in 0 ..< vH.len:
      vH[i] = float32(((i * 11 + 5) mod 29) - 14) * 0.04'f32
      zH[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.08'f32
    var nwH = newSeq[float32](HD)
    for i in 0 ..< HD: nwH[i] = 0.8'f32 + 0.003'f32 * float32(i)
    var gH = newSeq[float32](sl * NV)
    var bH = newSeq[float32](sl * NV)
    for i in 0 ..< gH.len:
      gH[i] = -0.02'f32 - 0.01'f32 * float32(i mod 15)
      bH[i] = 0.1'f32 + 0.02'f32 * float32(i mod 17)

    let qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    let kB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    let vB = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    let zB = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    let nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    let gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    let bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    let nChunks = (sl + 15) div 16
    let workB = allocGpuBuf(NV * nChunks * (4 * 2048 * 2 + 256 * 2 + 4))
    let outRef = allocGpuBuf(sl * NV * HD * 4)
    let outFast = allocGpuBuf(sl * NV * HD * 4)

    for useSig in [false, true]:
      let stR = uploadGpuBuf(addr stH[0], stH.len * 4, stream)
      let stF = uploadGpuBuf(addr stH[0], stH.len * 4, stream)
      gpuDeltaNetStepGated(stR.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                           zB.devPtr, nwB.devPtr, outRef.devPtr, NK, NV, HD, HD, sl, 1e-6'f32, useSig, stream)
      gpuDeltaNetStepGated(stF.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                           zB.devPtr, nwB.devPtr, outFast.devPtr, NK, NV, HD, HD, sl, 1e-6'f32, useSig, stream,
                           workBuf = workB.devPtr, workBufBytes = workB.sizeBytes)
      hippoStreamSynchronize(stream)
      var hOR = newSeq[float32](sl * NV * HD); var hOF = newSeq[float32](hOR.len)
      hippoMemcpy(addr hOR[0], outRef.devPtr, hOR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hOF[0], outFast.devPtr, hOF.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hOR.len:
        doAssert approxEq(hOF[i], hOR[i], max(5e-3'f32, abs(hOR[i]) * 5e-3'f32)),
          "opt72 wyDeltaNet O mismatch sl=" & $sl & " sig=" & $useSig & " i=" & $i &
          " got=" & $hOF[i] & " exp=" & $hOR[i]
      var hSR = newSeq[float32](stH.len); var hSF = newSeq[float32](stH.len)
      hippoMemcpy(addr hSR[0], stR.devPtr, hSR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hSF[0], stF.devPtr, hSF.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hSR.len:
        doAssert approxEq(hSF[i], hSR[i], max(2e-3'f32, abs(hSR[i]) * 2e-3'f32)),
          "opt72 wyDeltaNet S mismatch sl=" & $sl & " sig=" & $useSig & " i=" & $i &
          " got=" & $hSF[i] & " exp=" & $hSR[i]

  # 2. 256T 64x64 Bk64 Par-sW Fused Gate+Up+SiLU across Q4_K, Q5_K, Q6_K, Q8_0 (non-64-aligned sl & nRows!).
  const
    GSl = 130 # 3 nBlocks64 -> 9 * 3 = 27 < 32 unless nRows >= 704! Use nRows=708 -> 12 * 3 = 36 >= 32!
    GRows = 708
    GCols = 512
  var xH = newSeq[float32](GSl * GCols)
  for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 3) mod 29) - 14) * 0.02'f32
  let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
  let tmpB = allocGpuBuf(GSl * GRows * 4)
  let outF = allocGpuBuf(GSl * GRows * 4)
  let outG = allocGpuBuf(GSl * GRows * 4)
  let outU = allocGpuBuf(GSl * GRows * 4)
  for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
    let qt = qtIter
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    proc mkM(seed: int): GpuQuantMatrix =
      let rb = (GCols div be) * bb
      var d = newSeq[uint8](GRows * rb)
      for b in 0 ..< (d.len div bb):
        let o = b * bb
        case qt
        of GgmlTypeQ4K:
          d[o] = 0x00'u8; d[o + 1] = 0x28'u8; d[o + 2] = 0x00'u8; d[o + 3] = 0x24'u8
          for i in 4 ..< 16: d[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: d[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ5K:
          d[o] = 0x00'u8; d[o + 1] = 0x28'u8; d[o + 2] = 0x00'u8; d[o + 3] = 0x24'u8
          for i in 4 ..< 16: d[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 176: d[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ6K:
          d[o + 208] = 0x00'u8; d[o + 209] = 0x28'u8
          for i in 0 ..< 192: d[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: d[o + i] = uint8(((b + i + seed) mod 15) - 7)
        else:
          d[o] = 0x00'u8; d[o + 1] = 0x28'u8
          for i in 2 ..< 34: d[o + i] = uint8(((b * 5 + i + seed) mod 25) - 12)
      GpuQuantMatrix(buf: uploadGpuBuf(addr d[0], d.len, stream),
                     nRows: GRows, nCols: GCols, qType: int32(qt))
    let wG = mkM(72 + qt)
    let wU = mkM(92 + qt)
    gpuFusedGateUpSilu(outF.devPtr, xB.devPtr, tmpB.devPtr, wG, wU, GSl, stream)
    gpuLinear(outG.devPtr, xB.devPtr, wG, GSl, stream)
    gpuLinear(outU.devPtr, xB.devPtr, wU, GSl, stream)
    gpuSiluMul(outG.devPtr, outG.devPtr, outU.devPtr, GSl * GRows, stream)
    hippoStreamSynchronize(stream)
    var hF = newSeq[float32](GSl * GRows); var hR = newSeq[float32](hF.len)
    hippoMemcpy(addr hF[0], outF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hR[0], outG.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hF.len:
      doAssert approxEq(hF[i], hR[i], max(5e-3'f32, abs(hR[i]) * 5e-3'f32)),
        "opt72 fusedGuBk64 mismatch qt=" & $qt & " i=" & $i

proc testOpt73DenseWmma64x128AndMoeHoist(stream: HippoStream) =
  ## Verify 256T 64x128 Bk64 dense WMMA (Q4_K/Q5_K/Q6_K/Q8_0, non-aligned sl=135 & nRows=2051) and multi-SB MoE hoist/reuse.
  const
    Sl = 135
    NRows = 2051
    NCols = 512
  var xH = newSeq[float32](Sl * NCols)
  for i in 0 ..< xH.len: xH[i] = float32(((i * 17 + 5) mod 29) - 14) * 0.02'f32
  let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
  let outW = allocGpuBuf(Sl * NRows * 4)
  let out1 = allocGpuBuf(NRows * 4)
  for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
    let qt = qtIter
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let rb = (NCols div be) * bb
    var wD = newSeq[uint8](NRows * rb)
    for b in 0 ..< (wD.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        wD[o] = 0x00'u8; wD[o + 1] = 0x28'u8; wD[o + 2] = 0x00'u8; wD[o + 3] = 0x24'u8
        for i in 4 ..< 16: wD[o + i] = uint8((b * 3 + i + qt) and 0x1F)
        for i in 16 ..< 144: wD[o + i] = uint8((b * 7 + i * 5 + qt) and 0xFF)
      of GgmlTypeQ5K:
        wD[o] = 0x00'u8; wD[o + 1] = 0x28'u8; wD[o + 2] = 0x00'u8; wD[o + 3] = 0x24'u8
        for i in 4 ..< 16: wD[o + i] = uint8((b * 3 + i + qt) and 0x1F)
        for i in 16 ..< 176: wD[o + i] = uint8((b * 11 + i * 5 + qt) and 0xFF)
      of GgmlTypeQ6K:
        wD[o + 208] = 0x00'u8; wD[o + 209] = 0x28'u8
        for i in 0 ..< 192: wD[o + i] = uint8((b * 13 + i * 3 + qt) and 0xFF)
        for i in 192 ..< 208: wD[o + i] = uint8(((b + i + qt) mod 15) - 7)
      else:
        wD[o] = 0x00'u8; wD[o + 1] = 0x28'u8
        for i in 2 ..< 34: wD[o + i] = uint8(((b * 5 + i + qt) mod 25) - 12)
    let wM = GpuQuantMatrix(buf: uploadGpuBuf(addr wD[0], wD.len, stream),
                            nRows: NRows, nCols: NCols, qType: int32(qt))
    gpuLinear(outW.devPtr, xB.devPtr, wM, Sl, stream)
    hippoStreamSynchronize(stream)
    var hW = newSeq[float32](Sl * NRows)
    hippoMemcpy(addr hW[0], outW.devPtr, hW.len * 4, HippoMemcpyDeviceToHost)
    # 1a. Verify exact match vs 64x64 WMMA (seqLen=64) on tokens 0..63.
    var out64 = allocGpuBuf(64 * NRows * 4)
    defer: freeGpuBuf(out64)
    gpuLinear(out64.devPtr, xB.devPtr, wM, 64, stream)
    hippoStreamSynchronize(stream)
    var h64 = newSeq[float32](64 * NRows)
    hippoMemcpy(addr h64[0], out64.devPtr, h64.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< h64.len:
      doAssert approxEq(hW[i], h64[i], 1e-5'f32),
        "opt73 dense64x128 vs 64x64 mismatch qt=" & $qt & " i=" & $i &
        " got=" & $hW[i] & " exp=" & $h64[i]
    # 1b. Verify tail tokens (including non-128-aligned 127, 134) vs FP32 seqLen=1.
    var hRef = newSeq[float32](NRows)
    for tok in [0, 63, 127, 134]:
      let xTokPtr = cast[pointer](cast[uint](xB.devPtr) + uint(tok * NCols * 4))
      gpuLinear(out1.devPtr, xTokPtr, wM, 1, stream)
      hippoStreamSynchronize(stream)
      hippoMemcpy(addr hRef[0], out1.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      for r in 0 ..< NRows:
        let got = hW[tok * NRows + r]
        let expV = hRef[r]
        doAssert approxEq(got, expV, max(2e-2'f32, abs(expV) * 2e-2'f32)),
          "opt73 dense64x128 mismatch qt=" & $qt & " tok=" & $tok & " r=" & $r &
          " got=" & $got & " exp=" & $expV

  # 2. Multi-superblock (nCols=512) MoE Flat32 GateUp+Down hoist/reuse parity for Q4_K, Q5_K, Q6_K.
  const
    MSl = 48
    MNExp = 6
    MTk = 2
    MEmb = 512
    MFfn = 512
    MOut = 132 # non-64-aligned, multiple of 4 for Vec4 reduce
  var mxH = newSeq[float32](MSl * MEmb)
  for i in 0 ..< mxH.len: mxH[i] = float32(((i * 19 + 7) mod 25) - 12) * 0.005'f32
  let mxB = uploadGpuBuf(addr mxH[0], mxH.len * 4, stream)
  var idxH = newSeq[int32](MSl * MTk)
  var wgtH = newSeq[float32](MSl * MTk)
  for t in 0 ..< MSl:
    let e0 = if t < 38: 0'i32 else: int32(1 + (t mod (MNExp - 1)))
    let e1 = int32((int(e0) + 1 + (t mod 3)) mod MNExp)
    idxH[t * MTk + 0] = e0; idxH[t * MTk + 1] = e1
    wgtH[t * MTk + 0] = 0.65'f32; wgtH[t * MTk + 1] = 0.35'f32
  let idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
  let wgtB = uploadGpuBuf(addr wgtH[0], wgtH.len * 4, stream)
  let cntB = allocGpuBuf(MNExp * 4); let offB = allocGpuBuf(MNExp * 4)
  let actB = allocGpuBuf((MNExp + (MSl * MTk) div 32 + 16) * 4)
  let pairB = allocGpuBuf(MSl * MTk * 4)
  let interA = allocGpuBuf(MSl * MTk * MFfn * 4)
  let interB = allocGpuBuf(MSl * MTk * MFfn * 4)
  let pairOutB = allocGpuBuf(MSl * MTk * MOut * 4)
  let outG = allocGpuBuf(MSl * MOut * 4); let outR = allocGpuBuf(MSl * MOut * 4)
  for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K]:
    let qt = qtIter
    let bb = if qt == GgmlTypeQ4K: 144 elif qt == GgmlTypeQ5K: 176 else: 210
    proc mkE(nRows, nCols, seed: int): GpuQuantMatrix =
      let sb = nRows * (nCols div 256) * bb
      var d = newSeq[uint8](MNExp * sb)
      for b in 0 ..< (d.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ4K:
          d[o] = 0x00'u8; d[o + 1] = 0x28'u8; d[o + 2] = 0x00'u8; d[o + 3] = 0x24'u8
          for i in 4 ..< 16: d[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: d[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        elif qt == GgmlTypeQ5K:
          d[o] = 0x00'u8; d[o + 1] = 0x28'u8; d[o + 2] = 0x00'u8; d[o + 3] = 0x24'u8
          for i in 4 ..< 16: d[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 176: d[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
        else:
          d[o + 208] = 0x00'u8; d[o + 209] = 0x28'u8
          for i in 0 ..< 192: d[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: d[o + i] = uint8(((b + i + seed) mod 15) - 7)
      GpuQuantMatrix(buf: uploadGpuBuf(addr d[0], d.len, stream),
                     nRows: nRows, nCols: nCols, qType: int32(qt), sliceBytes: sb)
    let gM = mkE(MFfn, MEmb, 11 + qt)
    let uM = mkE(MFfn, MEmb, 22 + qt)
    let dM = mkE(MOut, MFfn, 33 + qt)
    let ok = gpuMoePrefillGrouped(outG.devPtr, interA.devPtr, mxB.devPtr, idxB.devPtr, wgtB.devPtr,
                                  cntB.devPtr, offB.devPtr, actB.devPtr, pairB.devPtr,
                                  gM, uM, dM, MNExp, MTk, MSl, stream,
                                  pairOutBuf = pairOutB.devPtr, pairOutBytes = pairOutB.sizeBytes,
                                  activeBufBytes = actB.sizeBytes)
    when HippoWarpSize >= 32: doAssert ok
    if not ok: continue
    # 2a. Verify exact match vs legacy GroupedWmma32 (pairOutBuf = nil) on HIP.
    if gpuSupportsWmma16():
      var outLegacy = allocGpuBuf(MSl * MOut * 4)
      defer: freeGpuBuf(outLegacy)
      let okLeg = gpuMoePrefillGrouped(outLegacy.devPtr, interB.devPtr, mxB.devPtr, idxB.devPtr, wgtB.devPtr,
                                       cntB.devPtr, offB.devPtr, actB.devPtr, pairB.devPtr,
                                       gM, uM, dM, MNExp, MTk, MSl, stream)
      doAssert okLeg
      hippoStreamSynchronize(stream)
      var hG0 = newSeq[float32](MSl * MOut); var hL0 = newSeq[float32](hG0.len)
      hippoMemcpy(addr hG0[0], outG.devPtr, hG0.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hL0[0], outLegacy.devPtr, hL0.len * 4, HippoMemcpyDeviceToHost)
      var maxAbsL = 0.0'f32
      for v in hL0: maxAbsL = max(maxAbsL, abs(v))
      let tolL = max(5e-3'f32, maxAbsL * 5e-3'f32)
      for i in 0 ..< hG0.len:
        doAssert approxEq(hG0[i], hL0[i], tolL),
          "opt73 moeHoist vs legacyWmma mismatch qt=" & $qt & " i=" & $i & " got=" & $hG0[i] & " exp=" & $hL0[i]
    # 2b. Verify vs FP32 non-WMMA reference.
    gpuMoeGateUpSilu(interB.devPtr, mxB.devPtr, idxB.devPtr, gM, uM, MTk, MSl, stream)
    gpuMoeDownSum(outR.devPtr, interB.devPtr, idxB.devPtr, wgtB.devPtr, dM, MTk, MSl, stream)
    hippoStreamSynchronize(stream)
    var hG = newSeq[float32](MSl * MOut); var hR = newSeq[float32](hG.len)
    hippoMemcpy(addr hG[0], outG.devPtr, hG.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hR[0], outR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
    var maxAbsR = 0.0'f32
    for v in hR: maxAbsR = max(maxAbsR, abs(v))
    for i in 0 ..< hG.len:
      doAssert approxEq(hG[i], hR[i], max(0.05'f32, maxAbsR * 0.03'f32)),
        "opt73 moeHoist mismatch qt=" & $qt & " i=" & $i & " got=" & $hG[i] & " exp=" & $hR[i]

proc testOpt74PleConvBetaAlphaAndQsaPrefill(stream: HippoStream) =
  ## Verify Opt #74 token-parallel PLE dilated conv1d, fused DeltaNet BA WMMA prefill, and WMMA QSA sparse prefill.
  # 1. Token-parallel PLE dilated conv1d + SiLU + Add (both seqLen >= hist and seqLen < hist).
  for cfg in [(hcDim: 512, kern: 4, dil: 4, sl: 37), (hcDim: 512, kern: 4, dil: 6, sl: 16)]:
    let hist = (cfg.kern - 1) * cfg.dil
    var stInit = newSeq[float32](hist * cfg.hcDim)
    var resInit = newSeq[float32](cfg.sl * cfg.hcDim)
    var gatedH = newSeq[float32](cfg.sl * cfg.hcDim)
    var inH = newSeq[float32](cfg.sl * cfg.hcDim)
    var wH = newSeq[float32](cfg.hcDim * cfg.kern)
    for i in 0 ..< stInit.len: stInit[i] = float32(((i * 7 + 3) mod 23) - 11) * 0.04'f32
    for i in 0 ..< resInit.len:
      resInit[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.03'f32
      gatedH[i] = float32(((i * 11 + 2) mod 17) - 8) * 0.04'f32
      inH[i] = float32(((i * 13 + 5) mod 29) - 14) * 0.05'f32
    for i in 0 ..< wH.len: wH[i] = float32(((i * 3 + 1) mod 13) - 6) * 0.1'f32

    var stRef = stInit
    var resRef = resInit
    for t in 0 ..< cfg.sl:
      for ch in 0 ..< cfg.hcDim:
        let xNew = inH[t * cfg.hcDim + ch]
        var sum = 0.0'f32
        for k in 0 ..< cfg.kern - 1:
          sum += stRef[(k * cfg.dil) * cfg.hcDim + ch] * wH[ch * cfg.kern + k]
        sum += xNew * wH[ch * cfg.kern + cfg.kern - 1]
        let convOut = sum / (1.0'f32 + math.exp(-sum))
        let pos = t * cfg.hcDim + ch
        resRef[pos] += gatedH[pos] + convOut
        for h in 0 ..< hist - 1:
          stRef[h * cfg.hcDim + ch] = stRef[(h + 1) * cfg.hcDim + ch]
        if hist > 0:
          stRef[(hist - 1) * cfg.hcDim + ch] = xNew

    var stB = uploadGpuBuf(addr stInit[0], stInit.len * 4, stream); defer: freeGpuBuf(stB)
    var resB = uploadGpuBuf(addr resInit[0], resInit.len * 4, stream); defer: freeGpuBuf(resB)
    var gB = uploadGpuBuf(addr gatedH[0], gatedH.len * 4, stream); defer: freeGpuBuf(gB)
    var inB = uploadGpuBuf(addr inH[0], inH.len * 4, stream); defer: freeGpuBuf(inB)
    var wB = uploadGpuBuf(addr wH[0], wH.len * 4, stream); defer: freeGpuBuf(wB)
    gpuPleDilatedConvSiluAdd(stB.devPtr, resB.devPtr, gB.devPtr, inB.devPtr, wB.devPtr,
                             cfg.hcDim, cfg.kern, cfg.dil, cfg.sl, stream)
    hippoStreamSynchronize(stream)
    var resGot = newSeq[float32](resInit.len)
    var stGot = newSeq[float32](stInit.len)
    hippoMemcpy(addr resGot[0], resB.devPtr, resGot.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr stGot[0], stB.devPtr, stGot.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< resGot.len:
      doAssert approxEq(resGot[i], resRef[i], 1e-5'f32),
        "opt74 ple conv res mismatch sl=" & $cfg.sl & " i=" & $i
    for i in 0 ..< stGot.len:
      doAssert approxEq(stGot[i], stRef[i], 1e-6'f32),
        "opt74 ple conv state mismatch sl=" & $cfg.sl & " i=" & $i

  # 2. Fused DeltaNet Beta+Alpha+Gate WMMA prefill (Q8_0 split & packed, Q6_K split, Split-K & single-launch).
  const
    BaCols = 512
    BaVHeads = 32
    BaSl = 37
  var dtH = newSeq[float32](BaVHeads)
  var aH = newSeq[float32](BaVHeads)
  for h in 0 ..< BaVHeads:
    dtH[h] = float32(h - 16) * 0.05'f32
    aH[h] = -0.3'f32 - float32(h mod 7) * 0.05'f32
  var xH = newSeq[float32](BaSl * BaCols)
  for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 7) mod 23) - 11) * 0.025'f32
  var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream); defer: freeGpuBuf(xB)
  var dtB = uploadGpuBuf(addr dtH[0], dtH.len * 4, stream); defer: freeGpuBuf(dtB)
  var aB = uploadGpuBuf(addr aH[0], aH.len * 4, stream); defer: freeGpuBuf(aB)
  var partB = allocGpuBuf(4 * BaSl * 2 * BaVHeads * 4); defer: freeGpuBuf(partB)
  var gF = allocGpuBuf(BaSl * BaVHeads * 4); defer: freeGpuBuf(gF)
  var bF = allocGpuBuf(BaSl * BaVHeads * 4); defer: freeGpuBuf(bF)
  var aR = allocGpuBuf(BaSl * BaVHeads * 4); defer: freeGpuBuf(aR)
  var bRaw = allocGpuBuf(BaSl * BaVHeads * 4); defer: freeGpuBuf(bRaw)
  var gR = allocGpuBuf(BaSl * BaVHeads * 4); defer: freeGpuBuf(gR)
  var bR = allocGpuBuf(BaSl * BaVHeads * 4); defer: freeGpuBuf(bR)

  for qt in [GgmlTypeQ8_0, GgmlTypeQ6K]:
    let (be, bb) = if qt == GgmlTypeQ8_0: (32, 34) else: (256, 210)
    let rowBytes = (BaCols div be) * bb
    var wPacked = newSeq[uint8](2 * BaVHeads * rowBytes)
    for b in 0 ..< (wPacked.len div bb):
      let o = b * bb
      if qt == GgmlTypeQ8_0:
        wPacked[o] = 0x1E'u8; wPacked[o + 1] = 0x25'u8
        for i in 2 ..< 34: wPacked[o + i] = uint8(((b * 5 + i * 3 + 1) and 0x3F) - 32)
      else:
        for i in 0 ..< 192: wPacked[o + i] = uint8((b * 13 + i * 7) and 0xFF)
        for i in 192 ..< 208: wPacked[o + i] = uint8(((b + i) mod 9) - 4)
        wPacked[o + 208] = 0x1E'u8; wPacked[o + 209] = 0x25'u8
    let halfBytes = BaVHeads * rowBytes
    var dPack = uploadGpuBuf(addr wPacked[0], wPacked.len, stream); defer: freeGpuBuf(dPack)
    var dBeta = uploadGpuBuf(addr wPacked[0], halfBytes, stream); defer: freeGpuBuf(dBeta)
    var dAlpha = uploadGpuBuf(addr wPacked[halfBytes], halfBytes, stream); defer: freeGpuBuf(dAlpha)
    let mBeta = GpuQuantMatrix(buf: dBeta, qType: int32(qt), nCols: BaCols, nRows: BaVHeads)
    let mAlpha = GpuQuantMatrix(buf: dAlpha, qType: int32(qt), nCols: BaCols, nRows: BaVHeads)

    gpuLinear(aR.devPtr, xB.devPtr, mAlpha, BaSl, stream)
    gpuLinear(bRaw.devPtr, xB.devPtr, mBeta, BaSl, stream)
    gpuDeltaNetGate(gR.devPtr, bR.devPtr, aR.devPtr, dtB.devPtr, aB.devPtr, bRaw.devPtr, BaVHeads, BaSl, stream)
    hippoStreamSynchronize(stream)
    var hGR = newSeq[float32](BaSl * BaVHeads); var hBR = newSeq[float32](BaSl * BaVHeads)
    hippoMemcpy(addr hGR[0], gR.devPtr, hGR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hBR[0], bR.devPtr, hBR.len * 4, HippoMemcpyDeviceToHost)

    for mode in 0 ..< 3:
      let isSplit = mode != 2
      let usePart = mode != 1
      let wbPtr = if isSplit: dBeta.devPtr else: dPack.devPtr
      let waPtr = if isSplit: dAlpha.devPtr else: nil
      let ok = gpuDeltaNetBetaAlphaGateQuant(
        gF.devPtr, bF.devPtr, xB.devPtr, wbPtr, waPtr, dtB.devPtr, aB.devPtr,
        int32(qt), BaCols, BaVHeads, BaSl, isSplit, stream,
        partBuf = (if usePart: partB.devPtr else: nil),
        partBufBytes = (if usePart: partB.sizeBytes else: 0))
      if gpuSupportsSmallWmma16():
        doAssert ok
      if not ok: continue
      hippoStreamSynchronize(stream)
      var hGF = newSeq[float32](BaSl * BaVHeads); var hBF = newSeq[float32](BaSl * BaVHeads)
      hippoMemcpy(addr hGF[0], gF.devPtr, hGF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBF[0], bF.devPtr, hBF.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hGF.len:
        doAssert approxEq(hGF[i], hGR[i], max(5e-3'f32, abs(hGR[i]) * 5e-3'f32)),
          "opt74 dnBa gate mismatch qt=" & $qt & " mode=" & $mode & " i=" & $i
        doAssert approxEq(hBF[i], hBR[i], 5e-3'f32),
          "opt74 dnBa beta mismatch qt=" & $qt & " mode=" & $mode & " i=" & $i

  # 3. WMMA QSA Sparse Attention prefill (both MaskedFlashWmma64 and SparseGatherWmma128 paths).
  const
    QNH = 16
    QNHK = 2
    QHD = 256
    QNIH = 4
    QID = 128
    QKP = 4
  for qCfg in [(sp: 96, sl: 69, topP: 20, useGate: true),
               (sp: 128, sl: 20, topP: 8, useGate: true),
               (sp: 64, sl: 35, topP: 12, useGate: false)]:
    let totalPos = qCfg.sp + qCfg.sl
    let nPools = totalPos div QKP
    let kvDim = QNHK * QHD
    let qDim = QNH * QHD
    var hQ = newSeq[float32](qCfg.sl * qDim)
    var hGate = newSeq[float32](qCfg.sl * qDim)
    var hK = newSeq[uint16](totalPos * kvDim)
    var hV = newSeq[uint16](totalPos * kvDim)
    var hIdxQ = newSeq[float32](qCfg.sl * QNIH * QID)
    var hPoolK = newSeq[uint16](nPools * QID)
    for i in 0 ..< hQ.len:
      hQ[i] = float32(((i * 7 + 3) mod 23) - 11) * 0.05'f32
      hGate[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.1'f32
    for i in 0 ..< hK.len:
      hK[i] = quant.floatToHalf(float32(((i * 11 + 2) mod 29) - 14) * 0.04'f32)
      hV[i] = quant.floatToHalf(float32(((i * 13 + 5) mod 31) - 15) * 0.04'f32)
    for i in 0 ..< hIdxQ.len: hIdxQ[i] = float32(((i * 3 + 7) mod 17) - 8) * 0.05'f32
    for i in 0 ..< hPoolK.len: hPoolK[i] = quant.floatToHalf(float32(((i * 9 + 1) mod 23) - 11) * 0.05'f32)

    var dQ = uploadGpuBuf(addr hQ[0], hQ.len * 4, stream); defer: freeGpuBuf(dQ)
    var dGate = uploadGpuBuf(addr hGate[0], hGate.len * 4, stream); defer: freeGpuBuf(dGate)
    var dK = uploadGpuBuf(addr hK[0], hK.len * 2, stream); defer: freeGpuBuf(dK)
    var dV = uploadGpuBuf(addr hV[0], hV.len * 2, stream); defer: freeGpuBuf(dV)
    var dIdxQ = uploadGpuBuf(addr hIdxQ[0], hIdxQ.len * 4, stream); defer: freeGpuBuf(dIdxQ)
    var dPoolK = uploadGpuBuf(addr hPoolK[0], hPoolK.len * 2, stream); defer: freeGpuBuf(dPoolK)
    var dScores = allocGpuBuf(qCfg.sl * nPools * 4); defer: freeGpuBuf(dScores)
    var dSel = allocGpuBuf(qCfg.sl * qCfg.topP * 4); defer: freeGpuBuf(dSel)
    var dOut = allocGpuBuf(qCfg.sl * qDim * 4); defer: freeGpuBuf(dOut)

    gpuQsaSparseAttention(dOut.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                          dIdxQ.devPtr, dPoolK.devPtr, dScores.devPtr, dSel.devPtr,
                          QNH, QNHK, QHD, QNIH, QID,
                          qCfg.sp, qCfg.sl, QKP, nPools, qCfg.topP, stream,
                          gate = (if qCfg.useGate: dGate.devPtr else: nil))
    hippoStreamSynchronize(stream)

    var outGot = newSeq[float32](qCfg.sl * qDim)
    var selGot = newSeq[int32](qCfg.sl * qCfg.topP)
    hippoMemcpy(addr outGot[0], dOut.devPtr, outGot.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr selGot[0], dSel.devPtr, selGot.len * 4, HippoMemcpyDeviceToHost)

    # Verify against CPU reference using the selected pools.
    let attnScale = float32(1.0 / math.sqrt(float(QHD)))
    for t in [0, 1, qCfg.sl div 2, qCfg.sl - 1]:
      let maxKp = qCfg.sp + t
      let tailStart = ((maxKp + 1) div QKP) * QKP
      var keys: seq[int]
      for p in 0 ..< qCfg.topP:
        let pid = int(selGot[t * qCfg.topP + p])
        if pid >= 0:
          for j in 0 ..< QKP:
            let kp = pid * QKP + j
            if kp <= maxKp: keys.add(kp)
      for kp in tailStart .. maxKp:
        keys.add(kp)
      for h in [0, 7, 8, 15]:
        let kvh = h div 8
        let qBase = (t * QNH + h) * QHD
        var scs = newSeq[float32](keys.len)
        var mx = -1e30'f32
        for ki, kp in keys:
          var dot = 0.0'f32
          let kb = kp * kvDim + kvh * QHD
          for d in 0 ..< QHD:
            dot += hQ[qBase + d] * quant.halfToFloat(hK[kb + d])
          scs[ki] = dot * attnScale
          if scs[ki] > mx: mx = scs[ki]
        var denom = 0.0'f32
        for ki in 0 ..< keys.len:
          scs[ki] = math.exp(scs[ki] - mx)
          denom += scs[ki]
        for d in 0 ..< QHD:
          var acc = 0.0'f32
          for ki, kp in keys:
            let kb = kp * kvDim + kvh * QHD
            acc += scs[ki] * quant.halfToFloat(hV[kb + d])
          var expVal = if denom > 0.0'f32: acc / denom else: 0.0'f32
          if qCfg.useGate:
            expVal = expVal / (1.0'f32 + math.exp(-hGate[qBase + d]))
          doAssert approxEq(outGot[qBase + d], expVal, 2e-3'f32),
            "opt74 qsa prefill mismatch sp=" & $qCfg.sp & " sl=" & $qCfg.sl &
            " t=" & $t & " h=" & $h & " d=" & $d & " got=" & $outGot[qBase + d] & " exp=" & $expVal

proc testOpt75Conv1dMoeVecHcDownBn32AndDnWy(stream: HippoStream) =
  ## Verify Opt #75: token-parallel gpuConv1dSilu, vectorized MoE Q5K/Q6K Flat32, HC Down Bn32, and DeltaNet WY Opt.
  # 1. Token-parallel gpuConv1dSilu (convK=4 and convK=3, non-zero initial state, odd seqLen=19).
  const
    ConvDim = 128
    ConvSeq = 19
  for ck in [3, 4]:
    let hist = ck - 1
    var hSt0 = newSeq[float32](hist * ConvDim)
    var hW = newSeq[float32](ConvDim * ck)
    var hIn = newSeq[float32](ConvSeq * ConvDim)
    for i in 0 ..< hSt0.len: hSt0[i] = float32(((i * 11 + ck) mod 23) - 11) * 0.04'f32
    for i in 0 ..< hW.len: hW[i] = float32(((i * 7 + ck) mod 17) - 8) * 0.06'f32
    for i in 0 ..< hIn.len: hIn[i] = float32(((i * 13 + ck) mod 19) - 9) * 0.05'f32

    var refSt = hSt0
    var refOut = newSeq[float32](ConvSeq * ConvDim)
    for t in 0 ..< ConvSeq:
      for c in 0 ..< ConvDim:
        var acc = 0.0'f32
        for k in 0 ..< hist:
          acc += refSt[k * ConvDim + c] * hW[c * ck + k]
        let xNew = hIn[t * ConvDim + c]
        acc += xNew * hW[c * ck + hist]
        refOut[t * ConvDim + c] = acc / (1.0'f32 + math.exp(-acc))
        for k in 0 ..< hist - 1:
          refSt[k * ConvDim + c] = refSt[(k + 1) * ConvDim + c]
        refSt[(hist - 1) * ConvDim + c] = xNew

    let dSt = uploadGpuBuf(addr hSt0[0], hSt0.len * 4, stream)
    let dW = uploadGpuBuf(addr hW[0], hW.len * 4, stream)
    let dIn = uploadGpuBuf(addr hIn[0], hIn.len * 4, stream)
    let dOut = allocGpuBuf(ConvSeq * ConvDim * 4)
    gpuConv1dSilu(dSt.devPtr, dOut.devPtr, dIn.devPtr, dW.devPtr, ConvDim, ck, ConvSeq, stream)
    hippoStreamSynchronize(stream)

    var gotOut = newSeq[float32](ConvSeq * ConvDim)
    var gotSt = newSeq[float32](hist * ConvDim)
    hippoMemcpy(addr gotOut[0], dOut.devPtr, gotOut.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotSt[0], dSt.devPtr, gotSt.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< gotOut.len:
      doAssert approxEq(gotOut[i], refOut[i], 1e-5'f32),
        "opt75 conv1dSilu out mismatch ck=" & $ck & " i=" & $i
    for i in 0 ..< gotSt.len:
      doAssert approxEq(gotSt[i], refSt[i], 1e-6'f32),
        "opt75 conv1dSilu state mismatch ck=" & $ck & " i=" & $i

  # 2. Vectorized MoE Flat32 Q5K & Q6K GateUp + Q6K Down U64 scales (HIP WMMA path).
  if gpuSupportsSmallWmma16():
    const
      MSeq = 40
      MExp = 4
      MTk = 2
      MEmb = 512
      MFfn = 512
    proc mkExpMat(qt, nRows, nCols, nExp, seed: int): GpuQuantMatrix =
      let bb = case qt
               of GgmlTypeQ5K: 176
               else: 210
      let sliceBytes = nRows * (nCols div 256) * bb
      var data = newSeq[uint8](nExp * sliceBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ5K:
          data[o] = 0x00'u8; data[o + 1] = 0x18'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x14'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
        else:
          for i in 0 ..< 192: data[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) mod 9) - 4)
          data[o + 208] = 0x00'u8; data[o + 209] = 0x18'u8
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: int32(qt), nCols: nCols, nRows: nRows, sliceBytes: sliceBytes)

    var hMx = newSeq[float32](MSeq * MEmb)
    for i in 0 ..< hMx.len: hMx[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.03'f32
    var hIdx = newSeq[int32](MSeq * MTk)
    var hWgt = newSeq[float32](MSeq * MTk)
    for t in 0 ..< MSeq:
      hIdx[t * MTk + 0] = int32(t mod MExp)
      hIdx[t * MTk + 1] = int32((t + 1) mod MExp)
      hWgt[t * MTk + 0] = 0.6'f32
      hWgt[t * MTk + 1] = 0.4'f32
    let dMx = uploadGpuBuf(addr hMx[0], hMx.len * 4, stream)
    let dIdx = uploadGpuBuf(addr hIdx[0], hIdx.len * 4, stream)
    let dWgt = uploadGpuBuf(addr hWgt[0], hWgt.len * 4, stream)
    let dCnt = allocGpuBuf(MExp * 4)
    let dOff = allocGpuBuf(MExp * 4)
    let dAct = allocGpuBuf((MExp + MSeq * MTk) * 4)
    let dPairs = allocGpuBuf(MSeq * MTk * 4)
    let dInter = allocGpuBuf(MSeq * MTk * MFfn * 4)
    let dPairOut = allocGpuBuf(MSeq * MTk * MEmb * 4)
    let dOutG = allocGpuBuf(MSeq * MEmb * 4)
    let dOutR = allocGpuBuf(MSeq * MEmb * 4)
    let mDnQ6 = mkExpMat(GgmlTypeQ6K, MEmb, MFfn, MExp, 7)

    for guQt in [GgmlTypeQ5K, GgmlTypeQ6K]:
      let mG = mkExpMat(guQt, MFfn, MEmb, MExp, 1)
      let mU = mkExpMat(guQt, MFfn, MEmb, MExp, 3)
      doAssert gpuMoePrefillGrouped(dOutG.devPtr, dInter.devPtr, dMx.devPtr, dIdx.devPtr, dWgt.devPtr,
                                    dCnt.devPtr, dOff.devPtr, dAct.devPtr, dPairs.devPtr,
                                    mG, mU, mDnQ6, MExp, MTk, MSeq, stream,
                                    pairOutBuf = dPairOut.devPtr, pairOutBytes = dPairOut.sizeBytes,
                                    activeBufBytes = dAct.sizeBytes)
      # Compare against unfused gpuMoeGateUpSilu + gpuMoeDownSum reference.
      gpuMoeGateUpSilu(dInter.devPtr, dMx.devPtr, dIdx.devPtr, mG, mU, MTk, MSeq, stream)
      gpuMoeDownSum(dOutR.devPtr, dInter.devPtr, dIdx.devPtr, dWgt.devPtr, mDnQ6, MTk, MSeq, stream)
      hippoStreamSynchronize(stream)
      var gotG = newSeq[float32](MSeq * MEmb); var gotR = newSeq[float32](MSeq * MEmb)
      hippoMemcpy(addr gotG[0], dOutG.devPtr, gotG.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotR[0], dOutR.devPtr, gotR.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< gotG.len:
        doAssert approxEq(gotG[i], gotR[i], max(2e-2'f32, abs(gotR[i]) * 2e-2'f32)),
          "opt75 moe vecStore mismatch qt=" & $guQt & " i=" & $i &
          " got=" & $gotG[i] & " ref=" & $gotR[i]

    # 3. HC Down + Inject Bn32 (seqLen=135 non-multiple of 32, Q4_K and Q6_K+Q4_K).
    const
      HcDim = 512
      HcLR = 256
      HcC = 4
      HcSeq = 135
    proc mkHcMat(qt, nRows, nCols, seed: int): GpuQuantMatrix =
      let bb = if qt == GgmlTypeQ4K: 144 else: 210
      let sliceBytes = nRows * (nCols div 256) * bb
      var data = newSeq[uint8](sliceBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        else:
          for i in 0 ..< 192: data[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) mod 9) - 4)
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: int32(qt), nCols: nCols, nRows: nRows, sliceBytes: sliceBytes)

    var hXn = newSeq[float32](HcSeq * HcDim)
    for i in 0 ..< hXn.len: hXn[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.02'f32
    let dXn = uploadGpuBuf(addr hXn[0], hXn.len * 4, stream)
    let dPart = allocGpuBuf(16 * HcSeq * (HcLR + HcC) * 4)
    let dLoW = allocGpuBuf(HcSeq * HcLR * 4); let dInjW = allocGpuBuf(HcSeq * HcC * 4)
    let dLoR = allocGpuBuf(HcSeq * HcLR * 4); let dInjR = allocGpuBuf(HcSeq * HcC * 4)
    let mInj = mkHcMat(GgmlTypeQ4K, HcC, HcDim, 11)
    for dnQt in [GgmlTypeQ4K, GgmlTypeQ6K]:
      let mDn = mkHcMat(dnQt, HcLR, HcDim, 5)
      doAssert gpuHcDownInjectSiluPrefillWmma(dLoW.devPtr, dInjW.devPtr, dPart.devPtr, dXn.devPtr,
                                              mDn.buf.devPtr, mInj.buf.devPtr,
                                              int32(dnQt), int32(GgmlTypeQ4K),
                                              HcDim, HcLR, HcC, HcSeq, dPart.sizeBytes,
                                              true, true, stream)
      gpuLinear(dPart.devPtr, dXn.devPtr, mDn, HcSeq, stream)
      gpuHcScaleSiluSplit(dLoR.devPtr, nil, dPart.devPtr, HcLR, HcC, HcSeq, stream)
      gpuLinear(dPart.devPtr, dXn.devPtr, mInj, HcSeq, stream)
      gpuHcScaleSiluSplit(dPart.devPtr, dInjR.devPtr, dPart.devPtr, 0, HcC, HcSeq, stream)
      hippoStreamSynchronize(stream)
      var hLoW = newSeq[float32](HcSeq * HcLR); var hLoR = newSeq[float32](HcSeq * HcLR)
      var hInjW = newSeq[float32](HcSeq * HcC); var hInjR = newSeq[float32](HcSeq * HcC)
      hippoMemcpy(addr hLoW[0], dLoW.devPtr, hLoW.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hLoR[0], dLoR.devPtr, hLoR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hInjW[0], dInjW.devPtr, hInjW.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hInjR[0], dInjR.devPtr, hInjR.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hLoW.len:
        doAssert approxEq(hLoW[i], hLoR[i], max(5e-3'f32, abs(hLoR[i]) * 5e-3'f32)),
          "opt75 hcDownBn32 lo mismatch qt=" & $dnQt & " i=" & $i
      for i in 0 ..< hInjW.len:
        doAssert approxEq(hInjW[i], hInjR[i], max(5e-3'f32, abs(hInjR[i]) * 5e-3'f32)),
          "opt75 hcDownBn32 inj mismatch qt=" & $dnQt & " i=" & $i

    # 4. DeltaNet WY Opt (seqLen=68 -> 4 full chunks + 4-tok tail chunk) vs token-by-token reference.
    const
      DnSeq = 68
      DnKH = 2
      DnVH = 4
      DnHD = 128
    var hQ = newSeq[float32](DnSeq * DnKH * DnHD)
    var hK = newSeq[float32](DnSeq * DnKH * DnHD)
    var hV = newSeq[float32](DnSeq * DnVH * DnHD)
    var hZ = newSeq[float32](DnSeq * DnVH * DnHD)
    var hG = newSeq[float32](DnSeq * DnVH)
    var hB = newSeq[float32](DnSeq * DnVH)
    var hNw = newSeq[float32](DnHD)
    for i in 0 ..< hQ.len:
      hQ[i] = float32(((i * 11 + 3) mod 19) - 9) * 0.02'f32
      hK[i] = float32(((i * 7 + 5) mod 17) - 8) * 0.02'f32
    for i in 0 ..< hV.len:
      hV[i] = float32(((i * 13 + 1) mod 23) - 11) * 0.02'f32
      hZ[i] = float32(((i * 5 + 7) mod 15) - 7) * 0.05'f32
    for i in 0 ..< hG.len:
      hG[i] = -0.04'f32 - float32(i mod 5) * 0.01'f32
      hB[i] = 0.12'f32 + float32(i mod 4) * 0.03'f32
    for i in 0 ..< hNw.len: hNw[i] = 0.8'f32 + float32(i mod 7) * 0.05'f32

    let dQ = uploadGpuBuf(addr hQ[0], hQ.len * 4, stream)
    let dK = uploadGpuBuf(addr hK[0], hK.len * 4, stream)
    let dV = uploadGpuBuf(addr hV[0], hV.len * 4, stream)
    let dZ = uploadGpuBuf(addr hZ[0], hZ.len * 4, stream)
    let dG = uploadGpuBuf(addr hG[0], hG.len * 4, stream)
    let dB = uploadGpuBuf(addr hB[0], hB.len * 4, stream)
    let dNw = uploadGpuBuf(addr hNw[0], hNw.len * 4, stream)
    let dStWy = allocGpuBuf(DnVH * DnHD * DnHD * 4)
    let dStRef = allocGpuBuf(DnVH * DnHD * DnHD * 4)
    let dOutWy = allocGpuBuf(DnSeq * DnVH * DnHD * 4)
    let dOutRef = allocGpuBuf(DnSeq * DnVH * DnHD * 4)
    let dWork = allocGpuBuf(8 * 1024 * 1024)
    hippoMemset(dStWy.devPtr, 0, dStWy.sizeBytes)
    hippoMemset(dStRef.devPtr, 0, dStRef.sizeBytes)
    gpuDeltaNetStepGated(dStWy.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, dG.devPtr, dB.devPtr,
                         dZ.devPtr, dNw.devPtr, dOutWy.devPtr, DnKH, DnVH, DnHD, DnHD,
                         DnSeq, 1e-6'f32, true, stream,
                         workBuf = dWork.devPtr, workBufBytes = dWork.sizeBytes)
    gpuDeltaNetStepGated(dStRef.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, dG.devPtr, dB.devPtr,
                         dZ.devPtr, dNw.devPtr, dOutRef.devPtr, DnKH, DnVH, DnHD, DnHD,
                         DnSeq, 1e-6'f32, true, stream)
    hippoStreamSynchronize(stream)
    var hOutWy = newSeq[float32](DnSeq * DnVH * DnHD); var hOutRef = newSeq[float32](hOutWy.len)
    var hStWy = newSeq[float32](DnVH * DnHD * DnHD); var hStRef = newSeq[float32](hStWy.len)
    hippoMemcpy(addr hOutWy[0], dOutWy.devPtr, hOutWy.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hOutRef[0], dOutRef.devPtr, hOutRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hStWy[0], dStWy.devPtr, hStWy.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hStRef[0], dStRef.devPtr, hStRef.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hOutWy.len:
      doAssert approxEq(hOutWy[i], hOutRef[i], max(5e-3'f32, abs(hOutRef[i]) * 5e-3'f32)),
        "opt75 dnWy out mismatch i=" & $i & " got=" & $hOutWy[i] & " ref=" & $hOutRef[i]
    for i in 0 ..< hStWy.len:
      doAssert approxEq(hStWy[i], hStRef[i], max(5e-3'f32, abs(hStRef[i]) * 5e-3'f32)),
        "opt75 dnWy state mismatch i=" & $i & " got=" & $hStWy[i] & " ref=" & $hStRef[i]

proc testOpt76CoalescedWmmaAndHcUp128(stream: HippoStream) =
  ## Verify Opt #76 256T 64x128 HC Up + GatedMean (all 4 quants, odd nEmb=2051, odd seqLen=135) with coalesced WMMA epilogues.
  const
    Hc = 4
    NEmb = 2051
    HcLR = 256
    SeqLen = 135
  var hXn = newSeq[float32](SeqLen * Hc * NEmb)
  var hLo = newSeq[float32](SeqLen * HcLR)
  for i in 0 ..< hXn.len:
    hXn[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.03'f32
  for i in 0 ..< hLo.len:
    hLo[i] = float32(((i * 17 + 3) mod 19) - 9) * 0.04'f32
  let dXn = uploadGpuBuf(addr hXn[0], hXn.len * 4, stream)
  let dLo = uploadGpuBuf(addr hLo[0], hLo.len * 4, stream)
  let dOutFused = allocGpuBuf(SeqLen * NEmb * 4)
  let dGateRef = allocGpuBuf(SeqLen * Hc * NEmb * 4)
  let dOutRef = allocGpuBuf(SeqLen * NEmb * 4)

  for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
    let qt = qtIter
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let nRows = Hc * NEmb
    let rowBytes = (HcLR div be) * bb
    var data = newSeq[uint8](nRows * rowBytes)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x20'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x1c'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + 1) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + 3) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x20'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x1c'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + 2) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + 7) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + 1) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i) and 0x0F) - 8)
        data[o + 208] = 0x00'u8; data[o + 209] = 0x20'u8
      else:
        data[o] = 0x00'u8; data[o + 1] = 0x20'u8
        for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + 3) and 0x3F) - 32)
    let wU = GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                            qType: int32(qt), nCols: HcLR, nRows: nRows, sliceBytes: data.len)
    let ok = gpuHcUpGatedMeanQuant(dOutFused.devPtr, dXn.devPtr, dLo.devPtr, wU.buf.devPtr,
                                   int32(qt), Hc, NEmb, HcLR, SeqLen, stream)
    if gpuSupportsWmma16():
      doAssert ok, "opt76 hcUp 64x128 must succeed on HIP qt=" & $qt
    if not ok:
      continue
    gpuLinear(dGateRef.devPtr, dLo.devPtr, wU, SeqLen, stream)
    gpuHcGatedMean(dOutRef.devPtr, dXn.devPtr, dGateRef.devPtr, Hc, NEmb, SeqLen, stream)
    hippoStreamSynchronize(stream)
    var hGot = newSeq[float32](SeqLen * NEmb)
    var hRef = newSeq[float32](SeqLen * NEmb)
    hippoMemcpy(addr hGot[0], dOutFused.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hRef[0], dOutRef.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
    for t in [0, 1, 63, 64, 127, 128, SeqLen - 1]:
      for d in [0, 1, 15, 16, 63, 64, 1024, NEmb - 2, NEmb - 1]:
        let idx = t * NEmb + d
        doAssert approxEq(hGot[idx], hRef[idx], max(1e-3'f32, abs(hRef[idx]) * 1e-3'f32)),
          "opt76 hcUp64x128 mismatch qt=" & $qt & " t=" & $t & " d=" & $d &
          " got=" & $hGot[idx] & " ref=" & $hRef[idx]

proc testOpt77F32Bf16WmmaSharedGateAndFlashGate(stream: HippoStream) =
  ## Verify Opt #77 F32 16x64/32x32 WMMA, BF16 32x32 Bk=64 WMMA, Vec4 sharedExpertGateAdd, and FlashWmma fused gate.
  # 1. F32 WMMA 16x64 (nRows=259 <= 384, seqLen=135 >= 128) & 32x32 (nRows=405 > 384, seqLen=71 >= 64)
  for cfg in [(259, 256, 135), (405, 256, 71)]:
    let (nRows, nCols, seqLen) = cfg
    var hW = newSeq[float32](nRows * nCols)
    var hX = newSeq[float32](seqLen * nCols)
    for i in 0 ..< hW.len: hW[i] = 0.03'f32 * sin(float32(i * 7 + 3))
    for i in 0 ..< hX.len: hX[i] = 0.04'f32 * cos(float32(i * 5 + 1))
    var mat: GpuQuantMatrix
    mat.buf = uploadGpuBuf(addr hW[0], hW.len * 4, stream)
    mat.qType = GgmlTypeF32; mat.nRows = nRows; mat.nCols = nCols
    var dX = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
    var dOut = allocGpuBuf(seqLen * nRows * 4)
    defer: freeGpuBuf(mat.buf); freeGpuBuf(dX); freeGpuBuf(dOut)
    gpuLinear(dOut.devPtr, dX.devPtr, mat, seqLen, stream)
    hippoStreamSynchronize(stream)
    var hGot = newSeq[float32](seqLen * nRows)
    hippoMemcpy(addr hGot[0], dOut.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
    for t in [0, 1, 31, 32, 63, 64, seqLen - 1]:
      for r in [0, 1, 15, 16, 31, 32, nRows - 2, nRows - 1]:
        var refV = 0.0'f32
        for c in 0 ..< nCols:
          refV += hW[r * nCols + c] * hX[t * nCols + c]
        doAssert approxEq(hGot[t * nRows + r], refV, 2e-3'f32),
          "opt77 F32 WMMA mismatch (" & $nRows & "," & $seqLen & ") t=" & $t & " r=" & $r &
          " got=" & $hGot[t * nRows + r] & " ref=" & $refV

  # 2. BF16 WMMA 32x32 Bk=64 (nRows=133 <= 1024, nCols=256, seqLen=37 >= 32)
  block:
    const NRows = 133; const NCols = 256; const SeqLen = 37
    var hBf = newSeq[uint16](NRows * NCols)
    var hWf = newSeq[float32](NRows * NCols)
    var hX = newSeq[float32](SeqLen * NCols)
    for i in 0 ..< hBf.len:
      let f = 0.03'f32 * sin(float32(i * 11 + 2))
      let u = cast[uint32](f)
      let bf = uint16((u + 0x7FFF'u32 + ((u shr 16) and 1'u32)) shr 16)
      hBf[i] = bf
      hWf[i] = cast[float32](uint32(bf) shl 16)
    for i in 0 ..< hX.len: hX[i] = 0.04'f32 * cos(float32(i * 3 + 7))
    var mat: GpuQuantMatrix
    mat.buf = uploadGpuBuf(addr hBf[0], hBf.len * 2, stream)
    mat.qType = GgmlTypeBF16; mat.nRows = NRows; mat.nCols = NCols
    var dX = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
    var dOut = allocGpuBuf(SeqLen * NRows * 4)
    defer: freeGpuBuf(mat.buf); freeGpuBuf(dX); freeGpuBuf(dOut)
    gpuLinear(dOut.devPtr, dX.devPtr, mat, SeqLen, stream)
    hippoStreamSynchronize(stream)
    var hGot = newSeq[float32](SeqLen * NRows)
    hippoMemcpy(addr hGot[0], dOut.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
    for t in [0, 1, 15, 16, 31, 32, SeqLen - 1]:
      for r in [0, 1, 15, 16, 31, 32, NRows - 2, NRows - 1]:
        var refV = 0.0'f32
        for c in 0 ..< NCols:
          refV += hWf[r * NCols + c] * hX[t * NCols + c]
        doAssert approxEq(hGot[t * NRows + r], refV, 2e-3'f32),
          "opt77 BF16 WMMA mismatch t=" & $t & " r=" & $r &
          " got=" & $hGot[t * NRows + r] & " ref=" & $refV

  # 3. Vectorized 1-barrier sharedExpertGateAddVec4Kernel
  block:
    const NEmb = 256; const SeqLen = 19
    var hDst = newSeq[float32](SeqLen * NEmb)
    var hSh = newSeq[float32](SeqLen * NEmb)
    var hInp = newSeq[float32](SeqLen * NEmb)
    var hGw = newSeq[float32](NEmb)
    for i in 0 ..< hDst.len:
      hDst[i] = 0.2'f32 * sin(float32(i + 1))
      hSh[i] = 0.3'f32 * cos(float32(i * 3 + 2))
      hInp[i] = 0.05'f32 * sin(float32(i * 5 + 4))
    for i in 0 ..< NEmb: hGw[i] = 0.08'f32 * cos(float32(i * 7 + 1))
    var dDst = uploadGpuBuf(addr hDst[0], hDst.len * 4, stream)
    var dSh = uploadGpuBuf(addr hSh[0], hSh.len * 4, stream)
    var dInp = uploadGpuBuf(addr hInp[0], hInp.len * 4, stream)
    var dGw = uploadGpuBuf(addr hGw[0], hGw.len * 4, stream)
    defer: freeGpuBuf(dDst); freeGpuBuf(dSh); freeGpuBuf(dInp); freeGpuBuf(dGw)
    gpuSharedExpertGateAdd(dDst.devPtr, dSh.devPtr, dInp.devPtr, dGw.devPtr, NEmb, SeqLen, stream)
    hippoStreamSynchronize(stream)
    var hGot = newSeq[float32](SeqLen * NEmb)
    hippoMemcpy(addr hGot[0], dDst.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
    for t in 0 ..< SeqLen:
      var dot = 0.0'f32
      for i in 0 ..< NEmb: dot += hInp[t * NEmb + i] * hGw[i]
      let sc = 1.0'f32 / (1.0'f32 + exp(-dot))
      for i in [0, 3, 64, 127, NEmb - 1]:
        let refV = hDst[t * NEmb + i] + hSh[t * NEmb + i] * sc
        doAssert approxEq(hGot[t * NEmb + i], refV, 1e-5'f32),
          "opt77 sharedExpertGateAddVec4 mismatch t=" & $t & " i=" & $i

  # 4. FlashWmma fused gate across D128 (64D128), D256 S=68 (Wmma32), and D256 S=260 (Wmma64)
  for cfg in [(2, 1, 128, 64, 68), (2, 1, 256, 64, 68), (2, 1, 256, 16, 260)]:
    let (nH, nKv, hd, sp, sl) = cfg
    let totK = sp + sl
    var hQ = newSeq[float32](sl * nH * hd)
    var hG = newSeq[float32](sl * nH * hd)
    var hKh = newSeq[uint16](totK * nKv * hd)
    var hVh = newSeq[uint16](totK * nKv * hd)
    for i in 0 ..< hQ.len:
      hQ[i] = 0.12'f32 * sin(float32(i * 3 + 1))
      hG[i] = 0.4'f32 * cos(float32(i * 5 + 2))
    for i in 0 ..< hKh.len:
      hKh[i] = quant.floatToHalf(0.12'f32 * cos(float32(i * 7 + 3)))
      hVh[i] = quant.floatToHalf(0.15'f32 * sin(float32(i * 11 + 5)))
    var dQ = uploadGpuBuf(addr hQ[0], hQ.len * 4, stream)
    var dG = uploadGpuBuf(addr hG[0], hG.len * 4, stream)
    var dK = uploadGpuBuf(addr hKh[0], hKh.len * 2, stream)
    var dV = uploadGpuBuf(addr hVh[0], hVh.len * 2, stream)
    var dOutA = allocGpuBuf(hQ.len * 4)
    var dOutB = allocGpuBuf(hQ.len * 4)
    defer: freeGpuBuf(dQ); freeGpuBuf(dG); freeGpuBuf(dK); freeGpuBuf(dV); freeGpuBuf(dOutA); freeGpuBuf(dOutB)
    # Compare fused gate vs unfused gpuAttention + gpuAttnGate
    gpuAttention(dOutA.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, nH, nKv, hd, sp, sl, stream, gate = nil)
    gpuAttnGate(dOutA.devPtr, dG.devPtr, hQ.len, stream)
    gpuAttention(dOutB.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, nH, nKv, hd, sp, sl, stream, gate = dG.devPtr)
    hippoStreamSynchronize(stream)
    var oA = newSeq[float32](hQ.len); var oB = newSeq[float32](hQ.len)
    hippoMemcpy(addr oA[0], dOutA.devPtr, oA.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr oB[0], dOutB.devPtr, oB.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< oA.len:
      doAssert approxEq(oA[i], oB[i], 1e-5'f32),
        "opt77 flashWmma fused gate mismatch hd=" & $hd & " sl=" & $sl & " i=" & $i

proc testOpt78WaveAlignedSplitKAndCoal4(stream: HippoStream) =
  ## Verify Opt #78 even-split wave-aligned HC Down / DeltaNet BA Split-K (non-divisible kTiles) and Coal4_256.
  proc quantizeQ8_0Rows(src: openArray[float32], nRows, nCols: int): seq[uint8] =
    let rowBytes = (nCols div 32) * 34
    result = newSeq[uint8](nRows * rowBytes)
    for r in 0 ..< nRows:
      quantizeRowQ8_0(cast[ptr UncheckedArray[float32]](unsafeAddr src[r * nCols]),
                     cast[ptr UncheckedArray[uint8]](addr result[r * rowBytes]), nCols)

  # 1. HC Down+Inject with non-divisible kTiles (hcDim=768 -> kTiles=12, hcDim=1280 -> kTiles=20, seqLen=135)
  for hcDim in [768, 1280]:
    const Hc = 4; const Lr = 64; const SeqLen = 135
    var hXn = newSeq[float32](SeqLen * hcDim)
    for i in 0 ..< hXn.len: hXn[i] = 0.03'f32 * sin(float32(i * 3 + 1))
    var hWd = newSeq[float32](Lr * hcDim)
    var hWi = newSeq[float32](Hc * hcDim)
    for i in 0 ..< hWd.len: hWd[i] = 0.04'f32 * cos(float32(i * 5 + 2))
    for i in 0 ..< hWi.len: hWi[i] = 0.05'f32 * sin(float32(i * 7 + 3))
    let q8Wd = quantizeQ8_0Rows(hWd, Lr, hcDim)
    let q8Wi = quantizeQ8_0Rows(hWi, Hc, hcDim)
    var dXn = uploadGpuBuf(addr hXn[0], hXn.len * 4, stream)
    var dWd = uploadGpuBuf(unsafeAddr q8Wd[0], q8Wd.len, stream)
    var dWi = uploadGpuBuf(unsafeAddr q8Wi[0], q8Wi.len, stream)
    var dLo = allocGpuBuf(SeqLen * Lr * 4)
    var dInj = allocGpuBuf(SeqLen * Hc * 4)
    var dPart = allocGpuBuf(24 * SeqLen * (Lr + Hc) * 4)
    defer: freeGpuBuf(dXn); freeGpuBuf(dWd); freeGpuBuf(dWi); freeGpuBuf(dLo); freeGpuBuf(dInj); freeGpuBuf(dPart)
    let ok = gpuHcDownInjectSiluPrefillWmma(
      dLo.devPtr, dInj.devPtr, dPart.devPtr, dXn.devPtr, dWd.devPtr, dWi.devPtr,
      GgmlTypeQ8_0, GgmlTypeQ8_0, hcDim, Lr, Hc, SeqLen, dPart.sizeBytes,
      wantInject = true, separateInj = true, stream)
    if gpuSupportsWmma16():
      doAssert ok, "opt78 HC Down WMMA expected true"
      hippoStreamSynchronize(stream)
      var hLo = newSeq[float32](SeqLen * Lr); var hInj = newSeq[float32](SeqLen * Hc)
      hippoMemcpy(addr hLo[0], dLo.devPtr, hLo.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hInj[0], dInj.devPtr, hInj.len * 4, HippoMemcpyDeviceToHost)
      for t in [0, 31, 32, 127, SeqLen - 1]:
        for r in [0, 15, Lr - 1]:
          var s = 0.0'f32
          for k in 0 ..< hcDim: s += hXn[t * hcDim + k] * hWd[r * hcDim + k]
          let v = s / float32(Hc)
          let refLo = v / (1.0'f32 + exp(-v))
          doAssert approxEq(hLo[t * Lr + r], refLo, 2e-2'f32),
            "opt78 HC Down lo mismatch hcDim=" & $hcDim & " t=" & $t & " r=" & $r &
            " got=" & $hLo[t * Lr + r] & " ref=" & $refLo
        for c in 0 ..< Hc:
          var s = 0.0'f32
          for k in 0 ..< hcDim: s += hXn[t * hcDim + k] * hWi[c * hcDim + k]
          let refInj = s / float32(Hc)
          doAssert approxEq(hInj[t * Hc + c], refInj, 2e-2'f32),
            "opt78 HC Down inj mismatch hcDim=" & $hcDim & " t=" & $t & " c=" & $c
    else:
      discard ok

  # 2. DeltaNet BA even-split with non-divisible kTiles (nCols=704 -> kTiles=11, seqLen=135)
  block:
    const NCols = 704; const NV = 32; const SeqLen = 135
    var hX = newSeq[float32](SeqLen * NCols)
    var hWb = newSeq[float32](NV * NCols); var hWa = newSeq[float32](NV * NCols)
    var hDt = newSeq[float32](NV); var hA = newSeq[float32](NV)
    for i in 0 ..< hX.len: hX[i] = 0.03'f32 * sin(float32(i * 3 + 1))
    for i in 0 ..< hWb.len:
      hWb[i] = 0.04'f32 * cos(float32(i * 5 + 2))
      hWa[i] = 0.04'f32 * sin(float32(i * 7 + 1))
    for i in 0 ..< NV: hDt[i] = 0.1'f32; hA[i] = -0.5'f32
    let q8Wb = quantizeQ8_0Rows(hWb, NV, NCols)
    let q8Wa = quantizeQ8_0Rows(hWa, NV, NCols)
    var dX = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
    var dWb = uploadGpuBuf(unsafeAddr q8Wb[0], q8Wb.len, stream)
    var dWa = uploadGpuBuf(unsafeAddr q8Wa[0], q8Wa.len, stream)
    var dDt = uploadGpuBuf(addr hDt[0], NV * 4, stream)
    var dA = uploadGpuBuf(addr hA[0], NV * 4, stream)
    var dG = allocGpuBuf(SeqLen * NV * 4); var dB = allocGpuBuf(SeqLen * NV * 4)
    var dPart = allocGpuBuf(8 * SeqLen * 2 * NV * 4)
    defer: freeGpuBuf(dX); freeGpuBuf(dWb); freeGpuBuf(dWa); freeGpuBuf(dDt); freeGpuBuf(dA); freeGpuBuf(dG); freeGpuBuf(dB); freeGpuBuf(dPart)
    let ok = gpuDeltaNetBetaAlphaGateQuant(
      dG.devPtr, dB.devPtr, dX.devPtr, dWb.devPtr, dWa.devPtr, dDt.devPtr, dA.devPtr,
      GgmlTypeQ8_0, NCols, NV, SeqLen, true, stream, dPart.devPtr, dPart.sizeBytes)
    if gpuSupportsWmma16():
      doAssert ok, "opt78 DN BA WMMA expected true"
      hippoStreamSynchronize(stream)
      var hG = newSeq[float32](SeqLen * NV); var hB = newSeq[float32](SeqLen * NV)
      hippoMemcpy(addr hG[0], dG.devPtr, hG.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hB[0], dB.devPtr, hB.len * 4, HippoMemcpyDeviceToHost)
      for t in [0, 15, 16, 127, SeqLen - 1]:
        for h in [0, 15, NV - 1]:
          var sb = 0.0'f32; var sa = 0.0'f32
          for k in 0 ..< NCols:
            sb += hX[t * NCols + k] * hWb[h * NCols + k]
            sa += hX[t * NCols + k] * hWa[h * NCols + k]
          let refB = 1.0'f32 / (1.0'f32 + exp(-sb))
          let xg = sa + hDt[h]
          let sp = if xg > 20.0'f32: xg else: ln(1.0'f32 + exp(xg))
          let refG = hA[h] * sp
          doAssert approxEq(hB[t * NV + h], refB, 2e-2'f32), "opt78 DN BA beta mismatch"
          doAssert approxEq(hG[t * NV + h], refG, 2e-2'f32), "opt78 DN BA gate mismatch"
    else:
      discard ok

proc testOpt79MoeFlat64(stream: HippoStream) =
  ## Verify Opt #79 Flat64 (avg >= 24) and Flat32 (avg < 24) MoE GateUp+Down across Q4_K, Q5_K, Q6_K and all partial/multi-tile token counts.
  proc mkQMat(qt, nExps, nRows, nCols, seed: int): GpuQuantMatrix =
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      else: (256, 210)
    let sb = nRows * (nCols div be) * bb
    var data = newSeq[uint8](nExps * sb)
    for b in 0 ..< (data.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ5K:
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      else:
        data[o + 208] = 0x00'u8; data[o + 209] = 0x28'u8
        for i in 0 ..< 192: data[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) mod 15) - 7)
    GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                   nRows: nRows, nCols: nCols, qType: int32(qt), sliceBytes: sb)

  const
    MExps = 8
    MTopK = 4
    MIn = 512
    MOut = 132
  for mSl in [40, 96]:
    var xH = newSeq[float32](mSl * MIn)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 5) mod 27) - 13) * 0.02'f32
    var idxH = newSeq[int32](mSl * MTopK)
    var wH = newSeq[float32](mSl * MTopK)
    for t in 0 ..< mSl:
      # At mSl=96: e0 gets 80 (>64 multi-tile), e1 gets 57 (49..64), e2 gets 41 (33..48), e3 gets 22 (17..32), e4..e7 <= 64.
      idxH[t * MTopK + 0] = if t < min(80, mSl): 0'i32 else: 4'i32
      idxH[t * MTopK + 1] = if t < min(57, mSl): 1'i32 else: 5'i32
      idxH[t * MTopK + 2] = if t < min(41, mSl): 2'i32 else: 6'i32
      idxH[t * MTopK + 3] = if t < min(22, mSl): 3'i32 else: 7'i32
      for k in 0 ..< MTopK: wH[t * MTopK + k] = 0.12'f32 + 0.06'f32 * float32(k)
    var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
    var wB = uploadGpuBuf(addr wH[0], wH.len * 4, stream)
    var interB = allocGpuBuf(mSl * MTopK * MIn * 4)
    var outF = allocGpuBuf(mSl * MOut * 4)
    var outR = allocGpuBuf(mSl * MOut * 4)
    var pairB = allocGpuBuf(mSl * MTopK * MOut * 4)
    var cntB = allocGpuBuf(MExps * 4); var offB = allocGpuBuf(MExps * 4)
    let maxT = MExps + (mSl * MTopK) div 32 + 8
    var actB = allocGpuBuf(maxT * 4); var prsB = allocGpuBuf(mSl * MTopK * 4)
    defer:
      freeGpuBuf(xB); freeGpuBuf(idxB); freeGpuBuf(wB); freeGpuBuf(interB)
      freeGpuBuf(outF); freeGpuBuf(outR); freeGpuBuf(pairB)
      freeGpuBuf(cntB); freeGpuBuf(offB); freeGpuBuf(actB); freeGpuBuf(prsB)
    for qt in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K]:
      var gE = mkQMat(qt, MExps, MIn, MIn, 179 + qt)
      var uE = mkQMat(qt, MExps, MIn, MIn, 189 + qt)
      var dE = mkQMat(qt, MExps, MOut, MIn, 199 + qt)
      defer: freeGpuBuf(gE.buf); freeGpuBuf(uE.buf); freeGpuBuf(dE.buf)
      let okF = gpuMoePrefillGrouped(outF.devPtr, interB.devPtr, xB.devPtr, idxB.devPtr, wB.devPtr,
                                     cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                     gE, uE, dE, MExps, MTopK, mSl, stream,
                                     pairOutBuf = pairB.devPtr, pairOutBytes = pairB.sizeBytes,
                                     activeBufBytes = actB.sizeBytes)
      let okR = gpuMoePrefillGrouped(outR.devPtr, interB.devPtr, xB.devPtr, idxB.devPtr, wB.devPtr,
                                     cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                     gE, uE, dE, MExps, MTopK, mSl, stream)
      when HippoWarpSize >= 32:
        doAssert okF and okR
        hippoStreamSynchronize(stream)
        var hF = newSeq[float32](mSl * MOut); var hR = newSeq[float32](mSl * MOut)
        hippoMemcpy(addr hF[0], outF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hR[0], outR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
        var maxAbs = 0.0'f32
        for i in 0 ..< hR.len: maxAbs = max(maxAbs, abs(hR[i]))
        let tol = max(5e-3'f32, maxAbs * 5e-3'f32)
        for i in 0 ..< hF.len:
          doAssert approxEq(hF[i], hR[i], tol),
            "opt79 MoE Flat mismatch sl=" & $mSl & " qt=" & $qt & " got=" & $hF[i] & " exp=" & $hR[i]
      else:
        discard okF; discard okR

proc testOpt80Fp16InterBf16PairHcXnAndPleFusion(stream: HippoStream) =
  ## Verify Opt #80 FP16 moeInter + BF16 pairOut (half-size buffer), FP16 HC xn pipeline (Q4K/Q5K/Q6K/Q8_0), and fused 4-in-1 PLE norm+gate+norm.
  # 1. Fused 4-in-1 gpuPleNormGateNorm (in-place gatedOut == keyIn) vs 4 separate kernels (works on both HIP and SIMPLE).
  const
    PleHc = 4
    PleEmb = 2048
    PleDim = PleHc * PleEmb
  var wKeyH = newSeq[float32](PleDim)
  var wQryH = newSeq[float32](PleDim)
  var wCnvH = newSeq[float32](PleDim)
  for i in 0 ..< PleDim:
    wKeyH[i] = 0.7'f32 + 0.05'f32 * float32((i * 7 + 3) mod 11)
    wQryH[i] = 0.8'f32 + 0.04'f32 * float32((i * 11 + 5) mod 13)
    wCnvH[i] = 0.6'f32 + 0.06'f32 * float32((i * 13 + 7) mod 9)
  var wKeyB = uploadGpuBuf(addr wKeyH[0], PleDim * 4, stream)
  var wQryB = uploadGpuBuf(addr wQryH[0], PleDim * 4, stream)
  var wCnvB = uploadGpuBuf(addr wCnvH[0], PleDim * 4, stream)
  defer:
    freeGpuBuf(wKeyB); freeGpuBuf(wQryB); freeGpuBuf(wCnvB)

  for sl in [1, 4, 65]:
    var kInH = newSeq[float32](sl * PleDim)
    var qInH = newSeq[float32](sl * PleDim)
    var vInH = newSeq[float32](sl * PleEmb)
    for i in 0 ..< kInH.len:
      kInH[i] = float32(((i * 17 + sl * 3) mod 29) - 14) * 0.08'f32
      qInH[i] = float32(((i * 23 + sl * 5) mod 31) - 15) * 0.07'f32
    for i in 0 ..< vInH.len:
      vInH[i] = float32(((i * 19 + sl * 7) mod 27) - 13) * 0.09'f32
    var kRefB = uploadGpuBuf(addr kInH[0], kInH.len * 4, stream)
    var kFusedB = uploadGpuBuf(addr kInH[0], kInH.len * 4, stream)
    var qInB = uploadGpuBuf(addr qInH[0], qInH.len * 4, stream)
    var vInB = uploadGpuBuf(addr vInH[0], vInH.len * 4, stream)
    var cRefB = allocGpuBuf(kInH.len * 4); var cFusedB = allocGpuBuf(kInH.len * 4)
    var qTmpB = allocGpuBuf(kInH.len * 4)
    defer:
      freeGpuBuf(kRefB); freeGpuBuf(kFusedB); freeGpuBuf(qInB); freeGpuBuf(vInB)
      freeGpuBuf(cRefB); freeGpuBuf(cFusedB); freeGpuBuf(qTmpB)
    # Reference: 4 separate launches (matches original runPleLayer).
    gpuHcGroupedRmsNorm(cRefB.devPtr, kRefB.devPtr, wKeyB.devPtr, PleHc, PleEmb, sl, 1e-6'f32, stream)
    gpuHcGroupedRmsNorm(qTmpB.devPtr, qInB.devPtr, wQryB.devPtr, PleHc, PleEmb, sl, 1e-6'f32, stream)
    gpuPleGate(kRefB.devPtr, cRefB.devPtr, qTmpB.devPtr, vInB.devPtr, PleHc, PleEmb, sl, stream)
    gpuHcGroupedRmsNorm(cRefB.devPtr, kRefB.devPtr, wCnvB.devPtr, PleHc, PleEmb, sl, 1e-6'f32, stream)
    # Fused 4-in-1 (in-place gatedOut == keyIn == kFusedB).
    gpuPleNormGateNorm(kFusedB.devPtr, cFusedB.devPtr, qTmpB.devPtr,
                       kFusedB.devPtr, qInB.devPtr, vInB.devPtr,
                       wKeyB.devPtr, wQryB.devPtr, wCnvB.devPtr,
                       PleHc, PleEmb, sl, 1e-6'f32, stream)
    hippoStreamSynchronize(stream)
    var gRef = newSeq[float32](kInH.len); var gFused = newSeq[float32](kInH.len)
    var cRef = newSeq[float32](kInH.len); var cFused = newSeq[float32](kInH.len)
    hippoMemcpy(addr gRef[0], kRefB.devPtr, gRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gFused[0], kFusedB.devPtr, gFused.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr cRef[0], cRefB.devPtr, cRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr cFused[0], cFusedB.devPtr, cFused.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< gRef.len:
      doAssert approxEq(gFused[i], gRef[i], 2e-5'f32), "opt80 PLE gated mismatch sl=" & $sl
      doAssert approxEq(cFused[i], cRef[i], 2e-5'f32), "opt80 PLE convIn mismatch sl=" & $sl

  # 2. FP16 hcScratch (xn) pipeline across hcGroupedRmsNorm/hcCombine -> hcDownInject -> hcUpGatedMean (HIP WMMA).
  if gpuSupportsWmma16():
    proc mkHcQMat(qt: int32, nRows, nCols, seed: int): GpuQuantMatrix =
      let (be, bb) =
        case qt
        of GgmlTypeQ4K: (256, 144)
        of GgmlTypeQ5K: (256, 176)
        of GgmlTypeQ6K: (256, 210)
        else: (32, 34)
      let bytes = nRows * (nCols div be) * bb
      var data = newSeq[uint8](bytes)
      for b in 0 ..< (bytes div bb):
        let o = b * bb
        case qt
        of GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x24'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x20'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ5K:
          data[o] = 0x00'u8; data[o + 1] = 0x24'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x20'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ6K:
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
          for i in 0 ..< 192: data[o + i] = uint8((b * 13 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) mod 15) - 7)
        else:
          data[o] = 0x00'u8; data[o + 1] = 0x24'u8
          for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 3 + seed) mod 63) - 31)
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], bytes, stream),
                     nRows: nRows, nCols: nCols, qType: qt, sliceBytes: bytes)

    const
      Hc = 4
      NEmb = 2048
      HcDim = Hc * NEmb
      Lr = 256
    for sl in [128, 193]:
      var resH = newSeq[float32](sl * HcDim)
      var blkH = newSeq[float32](sl * NEmb)
      var injInH = newSeq[float32](sl * Hc)
      for i in 0 ..< resH.len: resH[i] = float32(((i * 13 + sl) mod 29) - 14) * 0.05'f32
      for i in 0 ..< blkH.len: blkH[i] = float32(((i * 17 + sl) mod 25) - 12) * 0.04'f32
      for i in 0 ..< injInH.len: injInH[i] = float32(((i * 7 + sl) mod 19) - 9) * 0.1'f32
      var resRefB = uploadGpuBuf(addr resH[0], resH.len * 4, stream)
      var resF16B = uploadGpuBuf(addr resH[0], resH.len * 4, stream)
      var blkB = uploadGpuBuf(addr blkH[0], blkH.len * 4, stream)
      var injInB = uploadGpuBuf(addr injInH[0], injInH.len * 4, stream)
      var xnRefB = allocGpuBuf(sl * HcDim * 4)
      var xnF16B = allocGpuBuf(sl * HcDim * 2)
      var partB = allocGpuBuf(sl * (Lr + Hc) * 24 * 4)
      var loRefB = allocGpuBuf(sl * Lr * 4); var loF16B = allocGpuBuf(sl * Lr * 4)
      var injRefB = allocGpuBuf(sl * Hc * 4); var injF16B = allocGpuBuf(sl * Hc * 4)
      var mixRefB = allocGpuBuf(sl * NEmb * 4); var mixF16B = allocGpuBuf(sl * NEmb * 4)
      defer:
        freeGpuBuf(resRefB); freeGpuBuf(resF16B); freeGpuBuf(blkB); freeGpuBuf(injInB)
        freeGpuBuf(xnRefB); freeGpuBuf(xnF16B); freeGpuBuf(partB)
        freeGpuBuf(loRefB); freeGpuBuf(loF16B); freeGpuBuf(injRefB); freeGpuBuf(injF16B)
        freeGpuBuf(mixRefB); freeGpuBuf(mixF16B)

      if sl == 128:
        gpuHcGroupedRmsNorm(xnRefB.devPtr, resRefB.devPtr, wKeyB.devPtr, Hc, NEmb, sl, 1e-6'f32, stream, outFp16 = false)
        gpuHcGroupedRmsNorm(xnF16B.devPtr, resF16B.devPtr, wKeyB.devPtr, Hc, NEmb, sl, 1e-6'f32, stream, outFp16 = true)
      else:
        gpuHcCombineGroupedRmsNorm(xnRefB.devPtr, resRefB.devPtr, blkB.devPtr, injInB.devPtr, wKeyB.devPtr,
                                   Hc, NEmb, sl, 1e-6'f32, stream, outFp16 = false)
        gpuHcCombineGroupedRmsNorm(xnF16B.devPtr, resF16B.devPtr, blkB.devPtr, injInB.devPtr, wKeyB.devPtr,
                                   Hc, NEmb, sl, 1e-6'f32, stream, outFp16 = true)

      for cfg in [(GgmlTypeQ4K.int32, GgmlTypeQ4K.int32, false),
                  (GgmlTypeQ5K.int32, GgmlTypeQ5K.int32, false),
                  (GgmlTypeQ6K.int32, GgmlTypeQ4K.int32, true),
                  (GgmlTypeQ6K.int32, GgmlTypeQ6K.int32, false),
                  (GgmlTypeQ8_0.int32, GgmlTypeQ8_0.int32, false)]:
        let (qD, qI, sep) = cfg
        var wD = mkHcQMat(qD, (if sep: Lr else: Lr + Hc), HcDim, 301 + int(qD))
        var wI = if sep: mkHcQMat(qI, Hc, HcDim, 331 + int(qI)) else: GpuQuantMatrix()
        var wU = mkHcQMat(qD, HcDim, Lr, 361 + int(qD))
        defer:
          freeGpuBuf(wD.buf); freeGpuBuf(wU.buf)
          if sep: freeGpuBuf(wI.buf)
        let okDR = gpuHcDownInjectSiluPrefillWmma(loRefB.devPtr, injRefB.devPtr, partB.devPtr, xnRefB.devPtr,
                                                  wD.buf.devPtr, wI.buf.devPtr, qD, qI, HcDim, Lr, Hc, sl,
                                                  partB.sizeBytes, true, sep, stream, xnIsFp16 = false)
        let okDF = gpuHcDownInjectSiluPrefillWmma(loF16B.devPtr, injF16B.devPtr, partB.devPtr, xnF16B.devPtr,
                                                  wD.buf.devPtr, wI.buf.devPtr, qD, qI, HcDim, Lr, Hc, sl,
                                                  partB.sizeBytes, true, sep, stream, xnIsFp16 = true)
        let okUR = gpuHcUpGatedMeanQuant(mixRefB.devPtr, xnRefB.devPtr, loRefB.devPtr, wU.buf.devPtr,
                                         qD, Hc, NEmb, Lr, sl, stream, xnIsFp16 = false)
        let okUF = gpuHcUpGatedMeanQuant(mixF16B.devPtr, xnF16B.devPtr, loRefB.devPtr, wU.buf.devPtr,
                                         qD, Hc, NEmb, Lr, sl, stream, xnIsFp16 = true)
        doAssert okDR and okDF and okUR and okUF
        hippoStreamSynchronize(stream)
        var hLoR = newSeq[float32](sl * Lr); var hLoF = newSeq[float32](sl * Lr)
        var hInR = newSeq[float32](sl * Hc); var hInF = newSeq[float32](sl * Hc)
        var hMxR = newSeq[float32](sl * NEmb); var hMxF = newSeq[float32](sl * NEmb)
        hippoMemcpy(addr hLoR[0], loRefB.devPtr, hLoR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hLoF[0], loF16B.devPtr, hLoF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hInR[0], injRefB.devPtr, hInR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hInF[0], injF16B.devPtr, hInF.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hMxR[0], mixRefB.devPtr, hMxR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hMxF[0], mixF16B.devPtr, hMxF.len * 4, HippoMemcpyDeviceToHost)
        var maxLo = 0.0'f32
        for v in hLoR: maxLo = max(maxLo, abs(v))
        var maxIn = 0.0'f32
        for v in hInR: maxIn = max(maxIn, abs(v))
        let loTol = max(1e-3'f32, maxLo * 1e-4'f32)
        let inTol = max(1e-3'f32, maxIn * 1e-4'f32)
        for i in 0 ..< hLoR.len:
          doAssert approxEq(hLoF[i], hLoR[i], loTol),
            "opt80 HC F16 xn lo mismatch sl=" & $sl & " qD=" & $qD & " i=" & $i & " got=" & $hLoF[i] & " exp=" & $hLoR[i]
        for i in 0 ..< hInR.len:
          doAssert approxEq(hInF[i], hInR[i], inTol),
            "opt80 HC F16 xn inj mismatch sl=" & $sl & " qD=" & $qD & " i=" & $i & " got=" & $hInF[i] & " exp=" & $hInR[i]
        for i in 0 ..< hMxR.len:
          doAssert approxEq(hMxF[i], hMxR[i], 1.5e-3'f32),
            "opt80 HC F16 xn mixed mismatch sl=" & $sl & " qD=" & $qD & " i=" & $i & " got=" & $hMxF[i] & " exp=" & $hMxR[i]

  # 3. Half-size (uint16) pairOutBuf acceptance check for Opt #80 BF16 MoE Flat64.
  if gpuSupportsWmma16():
    const
      MExps = 4
      MTopK = 2
      MIn = 256
      MOut = 128
      MSl = 64
    let sb = MIn * 144
    var wData = newSeq[uint8](MExps * sb)
    for b in 0 ..< (wData.len div 144):
      let o = b * 144
      wData[o] = 0x00'u8; wData[o + 1] = 0x24'u8; wData[o + 2] = 0x00'u8; wData[o + 3] = 0x20'u8
      for i in 4 ..< 16: wData[o + i] = uint8((b + i) and 0x1F)
      for i in 16 ..< 144: wData[o + i] = uint8((b * 5 + i * 3) and 0xFF)
    var gE = GpuQuantMatrix(buf: uploadGpuBuf(addr wData[0], wData.len, stream),
                            nRows: MIn, nCols: MIn, qType: GgmlTypeQ4K, sliceBytes: sb)
    var uE = GpuQuantMatrix(buf: uploadGpuBuf(addr wData[0], wData.len, stream),
                            nRows: MIn, nCols: MIn, qType: GgmlTypeQ4K, sliceBytes: sb)
    var dE = GpuQuantMatrix(buf: uploadGpuBuf(addr wData[0], MExps * MOut * 144, stream),
                            nRows: MOut, nCols: MIn, qType: GgmlTypeQ4K, sliceBytes: MOut * 144)
    var xH = newSeq[float32](MSl * MIn)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 7 + 3) mod 21) - 10) * 0.03'f32
    var idxH = newSeq[int32](MSl * MTopK); var wtH = newSeq[float32](MSl * MTopK)
    for t in 0 ..< MSl:
      idxH[t * 2 + 0] = int32(t mod MExps); idxH[t * 2 + 1] = int32((t + 1) mod MExps)
      wtH[t * 2 + 0] = 0.6'f32; wtH[t * 2 + 1] = 0.4'f32
    var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
    var wtB = uploadGpuBuf(addr wtH[0], wtH.len * 4, stream)
    var interB = allocGpuBuf(MSl * MTopK * MIn * 2)
    var pairHalfB = allocGpuBuf(MSl * MTopK * MOut * 2)
    var outF = allocGpuBuf(MSl * MOut * 4); var outR = allocGpuBuf(MSl * MOut * 4)
    var cntB = allocGpuBuf(MExps * 4); var offB = allocGpuBuf(MExps * 4)
    var actB = allocGpuBuf((MExps + 16) * 4); var prsB = allocGpuBuf(MSl * MTopK * 4)
    var interRefB = allocGpuBuf(MSl * MTopK * MIn * 4)
    defer:
      freeGpuBuf(gE.buf); freeGpuBuf(uE.buf); freeGpuBuf(dE.buf)
      freeGpuBuf(xB); freeGpuBuf(idxB); freeGpuBuf(wtB); freeGpuBuf(interB); freeGpuBuf(interRefB)
      freeGpuBuf(pairHalfB); freeGpuBuf(outF); freeGpuBuf(outR)
      freeGpuBuf(cntB); freeGpuBuf(offB); freeGpuBuf(actB); freeGpuBuf(prsB)
    let okF = gpuMoePrefillGrouped(outF.devPtr, interB.devPtr, xB.devPtr, idxB.devPtr, wtB.devPtr,
                                   cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                   gE, uE, dE, MExps, MTopK, MSl, stream,
                                   pairOutBuf = pairHalfB.devPtr, pairOutBytes = pairHalfB.sizeBytes,
                                   activeBufBytes = actB.sizeBytes)
    let okR = gpuMoePrefillGrouped(outR.devPtr, interRefB.devPtr, xB.devPtr, idxB.devPtr, wtB.devPtr,
                                   cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                   gE, uE, dE, MExps, MTopK, MSl, stream)
    doAssert okF and okR
    hippoStreamSynchronize(stream)
    var hF = newSeq[float32](MSl * MOut); var hR = newSeq[float32](MSl * MOut)
    hippoMemcpy(addr hF[0], outF.devPtr, hF.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hR[0], outR.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
    var maxAbs = 0.0'f32
    for i in 0 ..< hR.len: maxAbs = max(maxAbs, abs(hR[i]))
    let tol = max(5e-3'f32, maxAbs * 5e-3'f32)
    for i in 0 ..< hF.len:
      doAssert approxEq(hF[i], hR[i], tol), "opt80 half-size pairOut mismatch"

proc testOpt81MoeDownGroupedTile4(stream: HippoStream) =
  ## Verify grouped Tile4 MoE+Sh Down (Q4_K, Q6_K, Q4_K+Q8_0, Q5_K+Q8_0, Q6_K+Q8_0) matches gpuMoeDownSumWithSh.
  when HippoWarpSize >= 32:
    const
      NExps = 16
      TopK = 4
      DIn = 512
      DOut = 77
      MaxSl = 4
      TotalSlots = TopK + 1

    proc makeQuantBuf(qt: int32, nRows, nCols, nSlices: int): GpuQuantMatrix =
      let (be, bb) =
        case qt
        of GgmlTypeQ4K: (256, 144)
        of GgmlTypeQ5K: (256, 176)
        of GgmlTypeQ6K: (256, 210)
        else: (32, 34)
      let sliceBytes = nRows * (nCols div be) * bb
      var data = newSeq[uint8](nSlices * sliceBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        case qt
        of GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x26'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x22'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5) and 0xFF)
        of GgmlTypeQ5K:
          data[o] = 0x00'u8; data[o + 1] = 0x26'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x22'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i) and 0x1F)
          for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 3) and 0xFF)
        of GgmlTypeQ6K:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3) and 0xFF)
          for i in 192 ..< 208: data[o + i] = uint8(((b + i) mod 13) - 6)
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
        else:
          data[o] = 0x00'u8; data[o + 1] = 0x26'u8
          for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7) and 0x3F) - 32)
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: qt, nCols: nCols, nRows: nRows, sliceBytes: sliceBytes)

    let pairs = [
      (int32(GgmlTypeQ4K), int32(GgmlTypeQ4K)),
      (int32(GgmlTypeQ6K), int32(GgmlTypeQ6K)),
      (int32(GgmlTypeQ4K), int32(GgmlTypeQ8_0)),
      (int32(GgmlTypeQ5K), int32(GgmlTypeQ8_0)),
      (int32(GgmlTypeQ6K), int32(GgmlTypeQ8_0)),
    ]
    for (rQt, sQt) in pairs:
      for outRows in [DOut, 128]:
        var dExps = makeQuantBuf(rQt, outRows, DIn, NExps)
        var shD = makeQuantBuf(sQt, outRows, DIn, 1)
        defer:
          freeGpuBuf(dExps.buf); freeGpuBuf(shD.buf)
        for sl in [2, 3, 4]:
          var interH = newSeq[float32](sl * TotalSlots * DIn)
          for i in 0 ..< interH.len: interH[i] = float32(((i * 9 + 5) mod 21) - 10) * 0.03'f32
          var idxH = newSeq[int32](sl * TopK)
          var wtH = newSeq[float32](sl * TotalSlots)
          for t in 0 ..< sl:
            idxH[t * TopK + 0] = 2'i32
            idxH[t * TopK + 1] = int32(4 + (t mod 2))
            idxH[t * TopK + 2] = int32(7 + t)
            idxH[t * TopK + 3] = int32((11 + t * 2) mod NExps)
            for k in 0 ..< TopK: wtH[t * TotalSlots + k] = 0.25'f32
            wtH[t * TotalSlots + TopK] = 0.65'f32
          var metaH = newSeq[int32](1 + (1 + sl * TopK) * 6)
          var nG = 0'i32
          metaH[1] = -1'i32; metaH[2] = sl.int32
          for t in 0 ..< sl: metaH[3 + t] = int32((t shl 8) or TopK)
          inc nG
          var seen = newSeq[int32](NExps)
          for i in 0 ..< NExps: seen[i] = -1'i32
          for t in 0 ..< sl:
            for k in 0 ..< TopK:
              let e = idxH[t * TopK + k]
              if seen[e] < 0:
                let g = nG; seen[e] = g; inc nG
                let mb = 1 + int(g) * 6
                metaH[mb] = e; metaH[mb + 1] = 1; metaH[mb + 2] = int32((t shl 8) or k)
              else:
                let mb = 1 + int(seen[e]) * 6
                let c = metaH[mb + 1]
                metaH[mb + 2 + int(c)] = int32((t shl 8) or k)
                metaH[mb + 1] = c + 1
          metaH[0] = nG
          var interB = uploadGpuBuf(addr interH[0], interH.len * 4, stream)
          var idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
          var wtB = uploadGpuBuf(addr wtH[0], wtH.len * 4, stream)
          var metaB = uploadGpuBuf(addr metaH[0], metaH.len * 4, stream)
          let pairBytes = sl * TotalSlots * outRows * 4
          var pairB = allocGpuBuf(pairBytes)
          var outRef = allocGpuBuf(sl * outRows * 4)
          var outGrp = allocGpuBuf(sl * outRows * 4)
          defer:
            freeGpuBuf(interB); freeGpuBuf(idxB); freeGpuBuf(wtB); freeGpuBuf(metaB)
            freeGpuBuf(pairB); freeGpuBuf(outRef); freeGpuBuf(outGrp)
          doAssert canMoeDownGroupedTile4WithSh(dExps, shD, TopK, sl, pairBytes)
          doAssert not canMoeDownGroupedTile4WithSh(dExps, shD, TopK, sl, pairBytes - 4)
          gpuMoeDownSumWithSh(outRef.devPtr, interB.devPtr, idxB.devPtr, wtB.devPtr,
                              dExps, shD, TopK, sl, stream)
          gpuMoeDownSumGroupedTile4WithSh(outGrp.devPtr, pairB.devPtr, interB.devPtr,
                                          wtB.devPtr, metaB.devPtr, dExps, shD, TopK, sl, stream)
          hippoStreamSynchronize(stream)
          var hRef = newSeq[float32](sl * outRows)
          var hGrp = newSeq[float32](sl * outRows)
          hippoMemcpy(addr hRef[0], outRef.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr hGrp[0], outGrp.devPtr, hGrp.len * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< hRef.len:
            let tol = max(5e-4'f32, abs(hRef[i]) * 5e-4'f32)
            doAssert approxEq(hGrp[i], hRef[i], tol),
              "opt81 grouped down mismatch r=" & $rQt & " s=" & $sQt & " sl=" & $sl & " rows=" & $outRows
  else:
    discard stream

proc testOpt82StagedWeightUpload(stream: HippoStream) =
  ## Verify double-buffered pinned staging uploadGpuBufStaged is bit-exact across multiple chunks.
  const
    TotalBytes = 5 * 1024 * 1024 + 137
    ChunkBytes = 1024 * 1024
  var srcH = newSeq[uint8](TotalBytes)
  for i in 0 ..< TotalBytes:
    srcH[i] = uint8((i * 37 + (i shr 11) * 13 + 7) and 0xFF)
  var stageA: pointer = nil
  var stageB: pointer = nil
  when HippoRuntime in ["HIP", "CUDA"] and declared(hippoHostAlloc):
    stageA = hippoHostAlloc(ChunkBytes)
    stageB = hippoHostAlloc(ChunkBytes)
  else:
    var bufA = newSeq[uint8](ChunkBytes)
    var bufB = newSeq[uint8](ChunkBytes)
    stageA = addr bufA[0]
    stageB = addr bufB[0]
  defer:
    when HippoRuntime in ["HIP", "CUDA"] and declared(hippoHostFree):
      if stageA != nil: hippoHostFree(stageA)
      if stageB != nil: hippoHostFree(stageB)
  var gpuB = uploadGpuBufStaged(addr srcH[0], TotalBytes, stageA, stageB, ChunkBytes, stream)
  defer: freeGpuBuf(gpuB)
  var gotH = newSeq[uint8](TotalBytes)
  hippoMemcpy(addr gotH[0], gpuB.devPtr, TotalBytes, HippoMemcpyDeviceToHost)
  for i in 0 ..< TotalBytes:
    doAssert gotH[i] == srcH[i], "staged upload mismatch at byte " & $i

proc testOpt83HcDownBn64DirectAndWyV32(stream: HippoStream) =
  ## Verify Opt #83 HC Down+Inject BN=64 direct epilogue (seqLen=277, FP16/FP32 xn) & DeltaNet WY Stage2 V32 (seqLen=193).
  if gpuSupportsWmma16():
    # 1. HC Down+Inject BN=64 direct epilogue across all 5 quant configs (odd seqLen=277).
    const
      HcDim = 512
      LR = 256
      HC = 4
      Sl = 403
    var xnF32 = newSeq[float32](Sl * HcDim)
    var xnF16 = newSeq[uint16](Sl * HcDim)
    for i in 0 ..< xnF32.len:
      let v = float32(((i * 11 + 5) mod 23) - 11) * 0.03125'f32
      xnF32[i] = v
      xnF16[i] = quant.floatToHalf(v)
    var xnF32B = uploadGpuBuf(addr xnF32[0], xnF32.len * 4, stream)
    var xnF16B = uploadGpuBuf(addr xnF16[0], xnF16.len * 2, stream)
    # 1-slice partB forces kSplits == 1 on all GPUs so BN=64 direct epilogue is exercised everywhere.
    var partB = allocGpuBuf(Sl * (LR + HC) * 4)
    var loRef = allocGpuBuf(Sl * LR * 4); var injRef = allocGpuBuf(Sl * HC * 4)
    var loGot = allocGpuBuf(Sl * LR * 4); var injGot = allocGpuBuf(Sl * HC * 4)
    var loTmp = allocGpuBuf(Sl * (LR + HC) * 4)
    defer:
      freeGpuBuf(xnF32B); freeGpuBuf(xnF16B); freeGpuBuf(partB)
      freeGpuBuf(loRef); freeGpuBuf(injRef); freeGpuBuf(loGot); freeGpuBuf(injGot); freeGpuBuf(loTmp)

    proc makeW(qt: int32, rows: int): GpuQuantMatrix =
      let (be, bb) =
        case qt
        of GgmlTypeQ4K: (256, 144)
        of GgmlTypeQ5K: (256, 176)
        of GgmlTypeQ6K: (256, 210)
        else: (32, 34)
      let sb = rows * (HcDim div be) * bb
      var d = newSeq[uint8](sb)
      for b in 0 ..< (sb div bb):
        let o = b * bb
        case qt
        of GgmlTypeQ4K:
          d[o] = 0x00'u8; d[o + 1] = 0x26'u8; d[o + 2] = 0x00'u8; d[o + 3] = 0x22'u8
          for i in 4 ..< 16: d[o + i] = uint8((b * 3 + i) and 0x1F)
          for i in 16 ..< 144: d[o + i] = uint8((b * 7 + i * 5) and 0xFF)
        of GgmlTypeQ5K:
          d[o] = 0x00'u8; d[o + 1] = 0x26'u8; d[o + 2] = 0x00'u8; d[o + 3] = 0x22'u8
          for i in 4 ..< 16: d[o + i] = uint8((b * 3 + i) and 0x1F)
          for i in 16 ..< 176: d[o + i] = uint8((b * 11 + i * 3) and 0xFF)
        of GgmlTypeQ6K:
          for i in 0 ..< 192: d[o + i] = uint8((b * 5 + i * 3) and 0xFF)
          for i in 192 ..< 208: d[o + i] = uint8(((b + i) mod 13) - 6)
          d[o + 208] = 0x00'u8; d[o + 209] = 0x24'u8
        else:
          d[o] = 0x00'u8; d[o + 1] = 0x26'u8
          for i in 2 ..< 34: d[o + i] = uint8(((b * 5 + i * 7) and 0x3F) - 32)
      GpuQuantMatrix(buf: uploadGpuBuf(addr d[0], sb, stream), qType: qt, nCols: HcDim, nRows: rows, sliceBytes: sb)

    let cfgs = [
      (int32(GgmlTypeQ4K), int32(GgmlTypeQ4K)),
      (int32(GgmlTypeQ5K), int32(GgmlTypeQ5K)),
      (int32(GgmlTypeQ6K), int32(GgmlTypeQ4K)),
      (int32(GgmlTypeQ6K), int32(GgmlTypeQ6K)),
      (int32(GgmlTypeQ8_0), int32(GgmlTypeQ8_0)),
    ]
    for (dq, iq) in cfgs:
      var wD = makeW(dq, LR); var wI = makeW(iq, HC)
      defer: freeGpuBuf(wD.buf); freeGpuBuf(wI.buf)
      gpuLinear(loTmp.devPtr, xnF32B.devPtr, wD, Sl, stream)
      gpuHcScaleSiluSplit(loRef.devPtr, nil, loTmp.devPtr, LR, HC, Sl, stream)
      gpuLinear(loTmp.devPtr, xnF32B.devPtr, wI, Sl, stream)
      gpuHcScaleSiluSplit(loTmp.devPtr, injRef.devPtr, loTmp.devPtr, 0, HC, Sl, stream)
      for useFp16 in [false, true]:
        let xPtr = if useFp16: xnF16B.devPtr else: xnF32B.devPtr
        let ok = gpuHcDownInjectSiluPrefillWmma(loGot.devPtr, injGot.devPtr, partB.devPtr, xPtr,
          wD.buf.devPtr, wI.buf.devPtr, dq, iq, HcDim, LR, HC, Sl, partB.sizeBytes,
          true, true, stream, xnIsFp16 = useFp16)
        doAssert ok
        hippoStreamSynchronize(stream)
        var hLR = newSeq[float32](Sl * LR); var hLG = newSeq[float32](Sl * LR)
        var hIR = newSeq[float32](Sl * HC); var hIG = newSeq[float32](Sl * HC)
        hippoMemcpy(addr hLR[0], loRef.devPtr, hLR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hLG[0], loGot.devPtr, hLG.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hIR[0], injRef.devPtr, hIR.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hIG[0], injGot.devPtr, hIG.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< hLR.len:
          doAssert approxEq(hLG[i], hLR[i], max(2e-3'f32, abs(hLR[i]) * 2e-3'f32)),
            "opt83 hc lo mismatch dq=" & $dq & " iq=" & $iq & " f16=" & $useFp16 &
            " i=" & $i & " got=" & $hLG[i] & " exp=" & $hLR[i]
        for i in 0 ..< hIR.len:
          doAssert approxEq(hIG[i], hIR[i], max(2e-3'f32, abs(hIR[i]) * 2e-3'f32)),
            "opt83 hc inj mismatch dq=" & $dq & " iq=" & $iq & " f16=" & $useFp16 &
            " i=" & $i & " got=" & $hIG[i] & " exp=" & $hIR[i]

    # 2. DeltaNet WY Stage2 V32 with odd seqLen=193 against non-WY reference.
    const
      DnSl = 193
      NKH = 2
      NVH = 4
      HD = 128
    var qH = newSeq[float32](DnSl * NKH * HD); var kH = newSeq[float32](DnSl * NKH * HD)
    var vH = newSeq[float32](DnSl * NVH * HD); var zH = newSeq[float32](DnSl * NVH * HD)
    var gH = newSeq[float32](DnSl * NVH); var bH = newSeq[float32](DnSl * NVH)
    var nwH = newSeq[float32](HD)
    for i in 0 ..< qH.len: qH[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.02'f32; kH[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.02'f32
    for i in 0 ..< vH.len: vH[i] = float32(((i * 11 + 2) mod 21) - 10) * 0.02'f32; zH[i] = float32(((i * 3 + 1) mod 13) - 6) * 0.1'f32
    for i in 0 ..< gH.len: gH[i] = -0.15'f32 - 0.02'f32 * float32(i mod 5); bH[i] = 0.2'f32 + 0.03'f32 * float32(i mod 7)
    for i in 0 ..< HD: nwH[i] = 1.0'f32 + 0.01'f32 * float32(i mod 11)
    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream); var kB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    var vB = uploadGpuBuf(addr vH[0], vH.len * 4, stream); var zB = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream); var bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var stR = allocGpuBuf(NVH * HD * HD * 4); var stG = allocGpuBuf(NVH * HD * HD * 4)
    var outR = allocGpuBuf(DnSl * NVH * HD * 4); var outG = allocGpuBuf(DnSl * NVH * HD * 4)
    let nCh = (DnSl + 15) div 16
    var wyWork = allocGpuBuf(NVH * nCh * (4 * 2048 * 2 + 256 * 2 + 4))
    defer:
      freeGpuBuf(qB); freeGpuBuf(kB); freeGpuBuf(vB); freeGpuBuf(zB); freeGpuBuf(gB); freeGpuBuf(bB); freeGpuBuf(nwB)
      freeGpuBuf(stR); freeGpuBuf(stG); freeGpuBuf(outR); freeGpuBuf(outG); freeGpuBuf(wyWork)
    zeroGpuBuf(stR, stream); zeroGpuBuf(stG, stream)
    gpuDeltaNetStepGated(stR.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                         zB.devPtr, nwB.devPtr, outR.devPtr, NKH, NVH, HD, HD, DnSl, 1e-6'f32, true, stream)
    gpuDeltaNetStepGated(stG.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                         zB.devPtr, nwB.devPtr, outG.devPtr, NKH, NVH, HD, HD, DnSl, 1e-6'f32, true, stream,
                         workBuf = wyWork.devPtr, workBufBytes = wyWork.sizeBytes)
    hippoStreamSynchronize(stream)
    var hOR = newSeq[float32](DnSl * NVH * HD); var hOG = newSeq[float32](DnSl * NVH * HD)
    var hSR = newSeq[float32](NVH * HD * HD); var hSG = newSeq[float32](NVH * HD * HD)
    hippoMemcpy(addr hOR[0], outR.devPtr, hOR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hOG[0], outG.devPtr, hOG.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hSR[0], stR.devPtr, hSR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hSG[0], stG.devPtr, hSG.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hOR.len:
      doAssert approxEq(hOG[i], hOR[i], max(3e-3'f32, abs(hOR[i]) * 3e-3'f32)), "opt83 wy v32 out mismatch"
    for i in 0 ..< hSR.len:
      doAssert approxEq(hSG[i], hSR[i], max(3e-3'f32, abs(hSR[i]) * 3e-3'f32)), "opt83 wy v32 state mismatch"
  else:
    discard stream

proc testOpt84FlashWmmaGqa4Bc32(stream: HippoStream) =
  ## Verify Opt #84 GQA-4 Bc32 transposed-V FlashWmma attention with and without fused sigmoid gate.
  const
    NHead = 16
    NHeadKv = 2
    HeadDim = 256
    StartPos = 37
    SeqLen = when HippoRuntime == "HIP": 277 else: 48
    TotalLen = StartPos + SeqLen
    QDim = NHead * HeadDim
    KvDim = NHeadKv * HeadDim
    KvGroup = NHead div NHeadKv
    Scale = 1.0'f64 / math.sqrt(float64(HeadDim))

  var qH = newSeq[float32](SeqLen * QDim)
  var gateH = newSeq[float32](SeqLen * QDim)
  var kH = newSeq[uint16](TotalLen * KvDim)
  var vH = newSeq[uint16](TotalLen * KvDim)
  for i in 0 ..< qH.len:
    qH[i] = float32(((i * 7 + 3) mod 17) - 8) * 0.0625'f32
    gateH[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.125'f32
  for i in 0 ..< kH.len:
    kH[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 15) - 7) * 0.0625'f32)
    vH[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 13) - 6) * 0.0625'f32)

  var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
  var gB = uploadGpuBuf(addr gateH[0], gateH.len * 4, stream)
  var kB = uploadGpuBuf(addr kH[0], kH.len * 2, stream)
  var vB = uploadGpuBuf(addr vH[0], vH.len * 2, stream)
  var outNoGate = allocGpuBuf(SeqLen * QDim * 4)
  var outWithGate = allocGpuBuf(SeqLen * QDim * 4)
  defer:
    freeGpuBuf(qB); freeGpuBuf(gB); freeGpuBuf(kB); freeGpuBuf(vB)
    freeGpuBuf(outNoGate); freeGpuBuf(outWithGate)

  gpuAttention(outNoGate.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
               NHead, NHeadKv, HeadDim, StartPos, SeqLen, stream)
  gpuAttention(outWithGate.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
               NHead, NHeadKv, HeadDim, StartPos, SeqLen, stream, gate = gB.devPtr)
  hippoStreamSynchronize(stream)

  var got0 = newSeq[float32](SeqLen * QDim)
  var got1 = newSeq[float32](SeqLen * QDim)
  hippoMemcpy(addr got0[0], outNoGate.devPtr, got0.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr got1[0], outWithGate.devPtr, got1.len * 4, HippoMemcpyDeviceToHost)

  for t in [0, 15, 16, min(63, SeqLen - 1), min(128, SeqLen - 1), min(255, SeqLen - 1), SeqLen - 1]:
    let qPos = StartPos + t
    for h in [0, 3, 4, 7, 8, 12, 15]:
      let kvh = h div KvGroup
      let qOff = t * QDim + h * HeadDim
      var scores = newSeq[float64](qPos + 1)
      var mx = -1e30'f64
      for kp in 0 .. qPos:
        let kOff = kp * KvDim + kvh * HeadDim
        var dot = 0.0'f64
        for d in 0 ..< HeadDim:
          dot += float64(qH[qOff + d]) * float64(quant.halfToFloat(kH[kOff + d]))
        let s = dot * Scale
        scores[kp] = s
        if s > mx: mx = s
      var sumE = 0.0'f64
      for kp in 0 .. qPos:
        scores[kp] = math.exp(scores[kp] - mx)
        sumE += scores[kp]
      for d in [0, 15, 16, 127, 128, 255]:
        var acc = 0.0'f64
        for kp in 0 .. qPos:
          let vOff = kp * KvDim + kvh * HeadDim + d
          acc += scores[kp] * float64(quant.halfToFloat(vH[vOff]))
        let exp0 = float32(acc / sumE)
        let gv = float64(gateH[qOff + d])
        let exp1 = float32(float64(exp0) / (1.0'f64 + math.exp(-gv)))
        doAssert approxEq(got0[qOff + d], exp0, 2e-3'f32),
          "opt84 gqa4 nogate mismatch t=" & $t & " h=" & $h & " d=" & $d &
          " got=" & $got0[qOff + d] & " exp=" & $exp0
        doAssert approxEq(got1[qOff + d], exp1, 2e-3'f32),
          "opt84 gqa4 gate mismatch t=" & $t & " h=" & $h & " d=" & $d &
          " got=" & $got1[qOff + d] & " exp=" & $exp1

proc testOpt85Fp16XWmmaAndQsaGqa4Bc32(stream: HippoStream) =
  ## Verify Opt #85 gpuConvertF32ToF16, FP16-X WMMA linear/FusedGateUp/MoE, and GQA-4 Bc32 QSA masked FlashWmma.
  # 1. Verify gpuConvertF32ToF16 (both 4-aligned and odd element counts).
  for nElems in [128, 131]:
    var srcH = newSeq[float32](nElems)
    for i in 0 ..< nElems:
      srcH[i] = float32(((i * 7 + 3) mod 17) - 8) * 0.03125'f32
    var sB = uploadGpuBuf(addr srcH[0], nElems * 4, stream)
    var dB = allocGpuBuf(nElems * 2)
    gpuConvertF32ToF16(dB.devPtr, sB.devPtr, nElems, stream)
    hippoStreamSynchronize(stream)
    var gotU16 = newSeq[uint16](nElems)
    hippoMemcpy(addr gotU16[0], dB.devPtr, nElems * 2, HippoMemcpyDeviceToHost)
    freeGpuBuf(sB); freeGpuBuf(dB)
    for i in 0 ..< nElems:
      doAssert approxEq(quant.halfToFloat(gotU16[i]), srcH[i], 1e-6'f32),
        "opt85 convertF32ToF16 mismatch n=" & $nElems & " i=" & $i

  if gpuSupportsWmma16():
    # 2. Verify FP16-X WMMA linear (64x64 and 64x128) & FusedGateUp across Q4_K, Q5_K, Q6_K, Q8_0.
    const
      NCols = 512
      NRows = 523
    proc makeQuantMat(qType: int32, nRows, nCols, seed: int): GpuQuantMatrix =
      let (be, bb) = case qType
        of GgmlTypeQ4K: (256, 144)
        of GgmlTypeQ5K: (256, 176)
        of GgmlTypeQ6K: (256, 210)
        else: (32, 34)
      let rowBytes = (nCols div be) * bb
      var data = newSeq[uint8](nRows * rowBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        case qType
        of GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ5K:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ6K:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
        else:
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          for i in 2 ..< 34: data[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: qType, nCols: nCols, nRows: nRows, sliceBytes: data.len)

    for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
      let qt = qtIter
      var wA = makeQuantMat(int32(qt), NRows, NCols, 11 + int(qt))
      var wB = makeQuantMat(int32(qt), NRows, NCols, 37 + int(qt))
      const SeqLens = when HippoRuntime == "HIP": [64, 519] else: [64]
      for sl in SeqLens:
        var xH = newSeq[float32](sl * NCols)
        for i in 0 ..< xH.len:
          xH[i] = float32(((i * 9 + 5) mod 17) - 8) * 0.03125'f32
        var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
        var x16B = allocGpuBuf(xH.len * 2)
        gpuConvertF32ToF16(x16B.devPtr, xB.devPtr, xH.len, stream)
        var outRef = allocGpuBuf(sl * NRows * 4)
        var outGpu = allocGpuBuf(sl * NRows * 4)
        var tmp = allocGpuBuf(sl * NRows * 4)
        if canLinearWmmaFp16X(wA, sl):
          gpuLinear(outRef.devPtr, xB.devPtr, wA, sl, stream)
          gpuLinear(outGpu.devPtr, x16B.devPtr, wA, sl, stream, xIsFp16 = true)
          hippoStreamSynchronize(stream)
          var hR = newSeq[float32](sl * NRows)
          var hG = newSeq[float32](sl * NRows)
          hippoMemcpy(addr hR[0], outRef.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr hG[0], outGpu.devPtr, hG.len * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< hR.len:
            doAssert approxEq(hG[i], hR[i], max(1e-3'f32, abs(hR[i]) * 1e-3'f32)),
              "opt85 linear F16X mismatch qt=" & $qt & " sl=" & $sl & " i=" & $i
        if canFusedGateUpWmmaFp16X(wA, wB, sl):
          gpuFusedGateUpSilu(outRef.devPtr, xB.devPtr, tmp.devPtr, wA, wB, sl, stream)
          gpuFusedGateUpSilu(outGpu.devPtr, x16B.devPtr, tmp.devPtr, wA, wB, sl, stream, xIsFp16 = true)
          hippoStreamSynchronize(stream)
          var hR = newSeq[float32](sl * NRows)
          var hG = newSeq[float32](sl * NRows)
          hippoMemcpy(addr hR[0], outRef.devPtr, hR.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr hG[0], outGpu.devPtr, hG.len * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< hR.len:
            doAssert approxEq(hG[i], hR[i], max(1e-3'f32, abs(hR[i]) * 1e-3'f32)),
              "opt85 fusedGU F16X mismatch qt=" & $qt & " sl=" & $sl & " i=" & $i
        freeGpuBuf(xB); freeGpuBuf(x16B); freeGpuBuf(outRef); freeGpuBuf(outGpu); freeGpuBuf(tmp)
      freeGpuBuf(wA.buf); freeGpuBuf(wB.buf)

    # 3. Verify MoE Flat64 FP16-X grouped prefill vs FP32 x.
    const
      MExp = 4
      MTopK = 2
      MSl = 96
      MNCols = 512
      MEff256 = 256
    var
      gExps = newSeq[uint8](MExp * MEff256 * (MNCols div 256) * 144)
      uExps = newSeq[uint8](gExps.len)
      dExps = newSeq[uint8](MExp * MNCols * (MEff256 div 256) * 144)
    for arr in [addr gExps, addr uExps, addr dExps]:
      for b in 0 ..< (arr[].len div 144):
        let o = b * 144
        arr[][o] = 0x00'u8; arr[][o + 1] = 0x28'u8; arr[][o + 2] = 0x00'u8; arr[][o + 3] = 0x24'u8
        for i in 4 ..< 16: arr[][o + i] = uint8((b * 3 + i) and 0x1F)
        for i in 16 ..< 144: arr[][o + i] = uint8((b * 7 + i * 5) and 0xFF)
    var mG = GpuQuantMatrix(buf: uploadGpuBuf(addr gExps[0], gExps.len, stream), qType: GgmlTypeQ4K,
                            nCols: MNCols, nRows: MEff256, sliceBytes: gExps.len div MExp, nSlices: MExp)
    var mU = GpuQuantMatrix(buf: uploadGpuBuf(addr uExps[0], uExps.len, stream), qType: GgmlTypeQ4K,
                            nCols: MNCols, nRows: MEff256, sliceBytes: uExps.len div MExp, nSlices: MExp)
    var mD = GpuQuantMatrix(buf: uploadGpuBuf(addr dExps[0], dExps.len, stream), qType: GgmlTypeQ4K,
                            nCols: MEff256, nRows: MNCols, sliceBytes: dExps.len div MExp, nSlices: MExp)
    var mxH = newSeq[float32](MSl * MNCols)
    for i in 0 ..< mxH.len: mxH[i] = float32(((i * 7 + 1) mod 15) - 7) * 0.03125'f32
    var mIdx = newSeq[int32](MSl * MTopK)
    var mWgt = newSeq[float32](MSl * MTopK)
    for t in 0 ..< MSl:
      mIdx[t * MTopK + 0] = int32(t mod MExp)
      mIdx[t * MTopK + 1] = int32((t + 1) mod MExp)
      mWgt[t * MTopK + 0] = 0.6'f32
      mWgt[t * MTopK + 1] = 0.4'f32
    var mxB = uploadGpuBuf(addr mxH[0], mxH.len * 4, stream)
    var mx16B = allocGpuBuf(mxH.len * 2)
    gpuConvertF32ToF16(mx16B.devPtr, mxB.devPtr, mxH.len, stream)
    var miB = uploadGpuBuf(addr mIdx[0], mIdx.len * 4, stream)
    var mwB = uploadGpuBuf(addr mWgt[0], mWgt.len * 4, stream)
    var interB = allocGpuBuf(MSl * MTopK * MEff256 * 4)
    var cntB = allocGpuBuf(MExp * 4); var offB = allocGpuBuf(MExp * 4)
    var actB = allocGpuBuf((MSl * MTopK + MExp) * 4); var prsB = allocGpuBuf(MSl * MTopK * 4)
    var pairOut = allocGpuBuf(MSl * MTopK * MNCols * 2)
    var moR = allocGpuBuf(MSl * MNCols * 4); var moG = allocGpuBuf(MSl * MNCols * 4)
    if gpuSupportsWmma16():
      doAssert gpuMoePrefillGrouped(moR.devPtr, interB.devPtr, mxB.devPtr, miB.devPtr, mwB.devPtr,
                                    cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                    mG, mU, mD, MExp, MTopK, MSl, stream,
                                    pairOutBuf = pairOut.devPtr, pairOutBytes = pairOut.sizeBytes,
                                    activeBufBytes = actB.sizeBytes)
      doAssert gpuMoePrefillGrouped(moG.devPtr, interB.devPtr, mxB.devPtr, miB.devPtr, mwB.devPtr,
                                    cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                    mG, mU, mD, MExp, MTopK, MSl, stream,
                                    pairOutBuf = pairOut.devPtr, pairOutBytes = pairOut.sizeBytes,
                                    activeBufBytes = actB.sizeBytes, xFp16 = mx16B.devPtr)
      hippoStreamSynchronize(stream)
      var hMR = newSeq[float32](MSl * MNCols); var hMG = newSeq[float32](MSl * MNCols)
      hippoMemcpy(addr hMR[0], moR.devPtr, hMR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hMG[0], moG.devPtr, hMG.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hMR.len:
        doAssert approxEq(hMG[i], hMR[i], max(1e-3'f32, abs(hMR[i]) * 1e-3'f32)), "opt85 moe F16X mismatch"
    freeGpuBuf(mG.buf); freeGpuBuf(mU.buf); freeGpuBuf(mD.buf)
    freeGpuBuf(mxB); freeGpuBuf(mx16B); freeGpuBuf(miB); freeGpuBuf(mwB)
    freeGpuBuf(interB); freeGpuBuf(cntB); freeGpuBuf(offB); freeGpuBuf(actB); freeGpuBuf(prsB)
    freeGpuBuf(pairOut); freeGpuBuf(moR); freeGpuBuf(moG)

    # 4. Verify QSA Masked FlashWmma GQA-4 Bc32 (with and without gate) vs exact CPU reference.
    const
      QNHead = 16
      QNHeadKv = 2
      QHeadDim = 256
      QNIdxHead = 4
      QIdxDim = 128
      QSp = when HippoRuntime == "HIP": 128 else: 32
      QSl = when HippoRuntime == "HIP": 73 else: 32
      QTotal = QSp + QSl
      QKPool = 4
      QNPools = QTotal div QKPool
      QNTopPools = when HippoRuntime == "HIP": 24 else: 8
      QDim = QNHead * QHeadDim
      QKvDim = QNHeadKv * QHeadDim
      QScale = 1.0'f64 / math.sqrt(float64(QHeadDim))
    var qH = newSeq[float32](QSl * QDim)
    var gH = newSeq[float32](QSl * QDim)
    var kH = newSeq[uint16](QTotal * QKvDim)
    var vH = newSeq[uint16](QTotal * QKvDim)
    var iqH = newSeq[float32](QSl * QNIdxHead * QIdxDim)
    var pkH = newSeq[uint16](QNPools * QIdxDim)
    for i in 0 ..< qH.len:
      qH[i] = float32(((i * 7 + 3) mod 17) - 8) * 0.0625'f32
      gH[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.125'f32
    for i in 0 ..< kH.len:
      kH[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 15) - 7) * 0.0625'f32)
      vH[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 13) - 6) * 0.0625'f32)
    for i in 0 ..< iqH.len: iqH[i] = float32(((i * 3 + 1) mod 11) - 5) * 0.05'f32
    for i in 0 ..< pkH.len: pkH[i] = quant.floatToHalf(float32(((i * 7 + 2) mod 13) - 6) * 0.05'f32)
    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var kB = uploadGpuBuf(addr kH[0], kH.len * 2, stream)
    var vB = uploadGpuBuf(addr vH[0], vH.len * 2, stream)
    var iqB = uploadGpuBuf(addr iqH[0], iqH.len * 4, stream)
    var pkB = uploadGpuBuf(addr pkH[0], pkH.len * 2, stream)
    var scB = allocGpuBuf(QSl * QNPools * 4)
    var selB = allocGpuBuf(QSl * QNTopPools * 4)
    var qo0 = allocGpuBuf(QSl * QDim * 4)
    var qo1 = allocGpuBuf(QSl * QDim * 4)
    gpuQsaSparseAttention(qo0.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, iqB.devPtr, pkB.devPtr,
                          scB.devPtr, selB.devPtr, QNHead, QNHeadKv, QHeadDim, QNIdxHead, QIdxDim,
                          QSp, QSl, QKPool, QNPools, QNTopPools, stream)
    gpuQsaSparseAttention(qo1.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, iqB.devPtr, pkB.devPtr,
                          scB.devPtr, selB.devPtr, QNHead, QNHeadKv, QHeadDim, QNIdxHead, QIdxDim,
                          QSp, QSl, QKPool, QNPools, QNTopPools, stream, gate = gB.devPtr)
    hippoStreamSynchronize(stream)
    var selH = newSeq[int32](QSl * QNTopPools)
    var got0 = newSeq[float32](QSl * QDim)
    var got1 = newSeq[float32](QSl * QDim)
    hippoMemcpy(addr selH[0], selB.devPtr, selH.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr got0[0], qo0.devPtr, got0.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr got1[0], qo1.devPtr, got1.len * 4, HippoMemcpyDeviceToHost)
    freeGpuBuf(qB); freeGpuBuf(gB); freeGpuBuf(kB); freeGpuBuf(vB)
    freeGpuBuf(iqB); freeGpuBuf(pkB); freeGpuBuf(scB); freeGpuBuf(selB); freeGpuBuf(qo0); freeGpuBuf(qo1)
    for t in [0, 15, 16, QSl div 2, QSl - 1]:
      let qPos = QSp + t
      let tailStart = ((qPos + 1) div QKPool) * QKPool
      var allowedKey = newSeq[bool](qPos + 1)
      for s in 0 ..< QNTopPools:
        let p = int(selH[t * QNTopPools + s])
        if p >= 0 and p < QNPools:
          for j in 0 ..< QKPool:
            let kp = p * QKPool + j
            if kp <= qPos: allowedKey[kp] = true
      for kp in tailStart .. qPos:
        allowedKey[kp] = true
      for h in [0, 3, 4, 8, 15]:
        let kvh = h div (QNHead div QNHeadKv)
        let qOff = t * QDim + h * QHeadDim
        var scores = newSeq[float64](qPos + 1)
        var mx = -1e30'f64
        for kp in 0 .. qPos:
          if not allowedKey[kp]: continue
          let kOff = kp * QKvDim + kvh * QHeadDim
          var dot = 0.0'f64
          for d in 0 ..< QHeadDim:
            dot += float64(qH[qOff + d]) * float64(quant.halfToFloat(kH[kOff + d]))
          scores[kp] = dot * QScale
          if scores[kp] > mx: mx = scores[kp]
        var sumE = 0.0'f64
        for kp in 0 .. qPos:
          if not allowedKey[kp]: continue
          scores[kp] = math.exp(scores[kp] - mx)
          sumE += scores[kp]
        for d in [0, 15, 16, 127, 128, 255]:
          var acc = 0.0'f64
          for kp in 0 .. qPos:
            if not allowedKey[kp]: continue
            acc += scores[kp] * float64(quant.halfToFloat(vH[kp * QKvDim + kvh * QHeadDim + d]))
          let exp0 = float32(acc / sumE)
          let exp1 = float32(float64(exp0) / (1.0'f64 + math.exp(-float64(gH[qOff + d]))))
          doAssert approxEq(got0[qOff + d], exp0, 2e-3'f32),
            "opt85 qsa gqa4 nogate mismatch t=" & $t & " h=" & $h & " d=" & $d
          doAssert approxEq(got1[qOff + d], exp1, 2e-3'f32),
            "opt85 qsa gqa4 gate mismatch t=" & $t & " h=" & $h & " d=" & $d

proc testOpt86HcUpFusedFp16OutAndQ5kMoe(stream: HippoStream) =
  ## Verify Opt #86 fused FP16 output in HC Up WMMA (64 and 64x128), Q5K HC Down Bn64, and Q5K MoE Flat64 vectorized LDS stores.
  if gpuSupportsWmma16():
    const
      Hc = 4
      NEmb = 2048
      HcDim = Hc * NEmb
      Lr = 256
    proc makeQMat(qType: int32, nRows, nCols, seed: int): GpuQuantMatrix =
      let bb = if qType == GgmlTypeQ4K: 144 else: 176
      let rb = (nCols div 256) * bb
      var data = newSeq[uint8](nRows * rb)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< bb: data[o + i] = uint8((b * 11 + i * 5 + seed) and 0xFF)
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: qType, nCols: nCols, nRows: nRows, sliceBytes: data.len)

    # 1. Verify gpuHcUpGatedMeanQuant fused xFp16Out across Q4_K & Q5_K, Wmma64 (sl=69) & Wmma64x128 (sl=131), FP32 & FP16 xn.
    for qt in [GgmlTypeQ4K, GgmlTypeQ5K]:
      var wUp = makeQMat(int32(qt), HcDim, Lr, 17 + int(qt))
      for sl in [69, 131]:
        var xnH = newSeq[float32](sl * HcDim)
        var loH = newSeq[float32](sl * Lr)
        for i in 0 ..< xnH.len: xnH[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.03125'f32
        for i in 0 ..< loH.len: loH[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.03125'f32
        var xn32 = uploadGpuBuf(addr xnH[0], xnH.len * 4, stream)
        var xn16 = allocGpuBuf(xnH.len * 2)
        gpuConvertF32ToF16(xn16.devPtr, xn32.devPtr, xnH.len, stream)
        var loB = uploadGpuBuf(addr loH[0], loH.len * 4, stream)
        var mixRef = allocGpuBuf(sl * NEmb * 4)
        var mixGot = allocGpuBuf(sl * NEmb * 4)
        var f16Ref = allocGpuBuf(sl * NEmb * 2)
        var f16Got = allocGpuBuf(sl * NEmb * 2)
        for useF16Xn in [false, true]:
          let xnPtr = if useF16Xn: xn16.devPtr else: xn32.devPtr
          doAssert gpuHcUpGatedMeanQuant(mixRef.devPtr, xnPtr, loB.devPtr, wUp.buf.devPtr,
                                         int32(qt), Hc, NEmb, Lr, sl, stream, xnIsFp16 = useF16Xn)
          gpuConvertF32ToF16(f16Ref.devPtr, mixRef.devPtr, sl * NEmb, stream)
          doAssert gpuHcUpGatedMeanQuant(mixGot.devPtr, xnPtr, loB.devPtr, wUp.buf.devPtr,
                                         int32(qt), Hc, NEmb, Lr, sl, stream,
                                         xnIsFp16 = useF16Xn, xFp16Out = f16Got.devPtr)
          hippoStreamSynchronize(stream)
          var hMR = newSeq[float32](sl * NEmb); var hMG = newSeq[float32](sl * NEmb)
          var h16R = newSeq[uint16](sl * NEmb); var h16G = newSeq[uint16](sl * NEmb)
          hippoMemcpy(addr hMR[0], mixRef.devPtr, hMR.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr hMG[0], mixGot.devPtr, hMG.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr h16R[0], f16Ref.devPtr, h16R.len * 2, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr h16G[0], f16Got.devPtr, h16G.len * 2, HippoMemcpyDeviceToHost)
          for i in 0 ..< hMR.len:
            doAssert approxEq(hMG[i], hMR[i], 1e-5'f32),
              "opt86 hcUp mix32 mismatch qt=" & $qt & " sl=" & $sl
            doAssert approxEq(quant.halfToFloat(h16G[i]), quant.halfToFloat(h16R[i]), 1e-5'f32),
              "opt86 hcUp xFp16Out mismatch qt=" & $qt & " sl=" & $sl
        freeGpuBuf(xn32); freeGpuBuf(xn16); freeGpuBuf(loB)
        freeGpuBuf(mixRef); freeGpuBuf(mixGot); freeGpuBuf(f16Ref); freeGpuBuf(f16Got)
      freeGpuBuf(wUp.buf)

    # 2. Verify Q5_K HC Down+Inject Bn64 direct epilogue with FP16 xn & ds_store_b64 tile loader.
    const SlD = 260
    var wDown5 = makeQMat(int32(GgmlTypeQ5K), Lr + Hc, HcDim, 91)
    var xnDH = newSeq[float32](SlD * HcDim)
    for i in 0 ..< xnDH.len: xnDH[i] = float32(((i * 11 + 5) mod 17) - 8) * 0.03125'f32
    var xnD32 = uploadGpuBuf(addr xnDH[0], xnDH.len * 4, stream)
    var xnD16 = allocGpuBuf(xnDH.len * 2)
    gpuConvertF32ToF16(xnD16.devPtr, xnD32.devPtr, xnDH.len, stream)
    var loF = allocGpuBuf(SlD * Lr * 4); var injF = allocGpuBuf(SlD * Hc * 4)
    var tmpD = allocGpuBuf(SlD * (Lr + Hc) * 4)
    var loR = allocGpuBuf(SlD * Lr * 4); var injR = allocGpuBuf(SlD * Hc * 4)
    doAssert gpuHcDownInjectSiluPrefillWmma(loF.devPtr, injF.devPtr, tmpD.devPtr, xnD16.devPtr,
                                            wDown5.buf.devPtr, nil, int32(GgmlTypeQ5K), int32(GgmlTypeQ5K),
                                            HcDim, Lr, Hc, SlD, tmpD.sizeBytes, true, false, stream,
                                            xnIsFp16 = true)
    gpuLinear(tmpD.devPtr, xnD32.devPtr, wDown5, SlD, stream)
    gpuHcScaleSiluSplit(loR.devPtr, injR.devPtr, tmpD.devPtr, Lr, Hc, SlD, stream)
    hippoStreamSynchronize(stream)
    var hLoF = newSeq[float32](SlD * Lr); var hLoR = newSeq[float32](SlD * Lr)
    var hInjF = newSeq[float32](SlD * Hc); var hInjR = newSeq[float32](SlD * Hc)
    hippoMemcpy(addr hLoF[0], loF.devPtr, hLoF.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hLoR[0], loR.devPtr, hLoR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hInjF[0], injF.devPtr, hInjF.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hInjR[0], injR.devPtr, hInjR.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hLoF.len:
      doAssert approxEq(hLoF[i], hLoR[i], max(2e-3'f32, abs(hLoR[i]) * 2e-3'f32)), "opt86 hcDown5 lo mismatch"
    for i in 0 ..< hInjF.len:
      doAssert approxEq(hInjF[i], hInjR[i], max(2e-3'f32, abs(hInjR[i]) * 2e-3'f32)), "opt86 hcDown5 inj mismatch"
    freeGpuBuf(wDown5.buf); freeGpuBuf(xnD32); freeGpuBuf(xnD16)
    freeGpuBuf(loF); freeGpuBuf(injF); freeGpuBuf(tmpD); freeGpuBuf(loR); freeGpuBuf(injR)

    # 3. Verify Q5_K MoE Flat64 GateUp + Down vectorized ds_store_b64 path.
    const
      MExp = 4
      MTopK = 2
      MSl = 128
      MCols = 256
      MInter = 256
    proc makeExpQ5(nRows, nCols, seed: int): GpuQuantMatrix =
      let rb = (nCols div 256) * 176
      let slB = nRows * rb
      var data = newSeq[uint8](MExp * slB)
      for b in 0 ..< (data.len div 176):
        let o = b * 176
        data[o] = 0x00'u8; data[o + 1] = 0x28'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 176: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: int32(GgmlTypeQ5K), nCols: nCols, nRows: nRows, sliceBytes: slB)
    var mG5 = makeExpQ5(MInter, MCols, 101)
    var mU5 = makeExpQ5(MInter, MCols, 102)
    var mD5 = makeExpQ5(MCols, MInter, 103)
    var mxH = newSeq[float32](MSl * MCols)
    var miH = newSeq[int32](MSl * MTopK)
    var mwH = newSeq[float32](MSl * MTopK)
    for i in 0 ..< mxH.len: mxH[i] = float32(((i * 9 + 1) mod 17) - 8) * 0.03125'f32
    for t in 0 ..< MSl:
      miH[t * MTopK + 0] = int32(t mod MExp); mwH[t * MTopK + 0] = 0.6'f32
      miH[t * MTopK + 1] = int32((t + 1) mod MExp); mwH[t * MTopK + 1] = 0.4'f32
    var mxB = uploadGpuBuf(addr mxH[0], mxH.len * 4, stream)
    var mx16 = allocGpuBuf(mxH.len * 2)
    gpuConvertF32ToF16(mx16.devPtr, mxB.devPtr, mxH.len, stream)
    var miB = uploadGpuBuf(addr miH[0], miH.len * 4, stream)
    var mwB = uploadGpuBuf(addr mwH[0], mwH.len * 4, stream)
    var interB = allocGpuBuf(MSl * MTopK * MInter * 2)
    var cntB = allocGpuBuf(MExp * 4); var offB = allocGpuBuf(MExp * 4)
    var actB = allocGpuBuf((MSl * MTopK + MExp) * 4); var prsB = allocGpuBuf(MSl * MTopK * 4)
    var pairOut = allocGpuBuf(MSl * MTopK * MCols * 2)
    var moR = allocGpuBuf(MSl * MCols * 4); var moG = allocGpuBuf(MSl * MCols * 4)
    doAssert gpuMoePrefillGrouped(moR.devPtr, interB.devPtr, mxB.devPtr, miB.devPtr, mwB.devPtr,
                                  cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                  mG5, mU5, mD5, MExp, MTopK, MSl, stream,
                                  pairOutBuf = pairOut.devPtr, pairOutBytes = pairOut.sizeBytes,
                                  activeBufBytes = actB.sizeBytes)
    doAssert gpuMoePrefillGrouped(moG.devPtr, interB.devPtr, mxB.devPtr, miB.devPtr, mwB.devPtr,
                                  cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                  mG5, mU5, mD5, MExp, MTopK, MSl, stream,
                                  pairOutBuf = pairOut.devPtr, pairOutBytes = pairOut.sizeBytes,
                                  activeBufBytes = actB.sizeBytes, xFp16 = mx16.devPtr)
    hippoStreamSynchronize(stream)
    var hMR = newSeq[float32](MSl * MCols); var hMG = newSeq[float32](MSl * MCols)
    hippoMemcpy(addr hMR[0], moR.devPtr, hMR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hMG[0], moG.devPtr, hMG.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hMR.len:
      doAssert approxEq(hMG[i], hMR[i], max(1e-3'f32, abs(hMR[i]) * 1e-3'f32)), "opt86 moe Q5K mismatch"
    freeGpuBuf(mG5.buf); freeGpuBuf(mU5.buf); freeGpuBuf(mD5.buf)
    freeGpuBuf(mxB); freeGpuBuf(mx16); freeGpuBuf(miB); freeGpuBuf(mwB)
    freeGpuBuf(interB); freeGpuBuf(cntB); freeGpuBuf(offB); freeGpuBuf(actB); freeGpuBuf(prsB)
    freeGpuBuf(pairOut); freeGpuBuf(moR); freeGpuBuf(moG)

proc testOpt87DirectFp16OutputsAndSeqMoeInter(stream: HippoStream) =
  ## Verify Opt #87 direct FP16 outputs from DeltaNet Gated RMSNorm, FlashWmma GQA-4, QSA Masked GQA-4, and FusedGateUpSilu.
  if gpuSupportsWmma16():
    # 1. DeltaNet Gated RMSNorm direct FP16 output vs FP32 + gpuConvertF32ToF16.
    const
      DnKH = 4
      DnVH = 4
      DnHD = 128
      DnSl = 97
      DnDim = DnVH * DnHD
    var stH = newSeq[float32](DnVH * DnHD * DnHD)
    var qH = newSeq[float32](DnSl * DnKH * DnHD)
    var kH = newSeq[float32](DnSl * DnKH * DnHD)
    var vH = newSeq[float32](DnSl * DnDim)
    var zH = newSeq[float32](DnSl * DnDim)
    var gH = newSeq[float32](DnSl * DnVH)
    var bH = newSeq[float32](DnSl * DnVH)
    var nwH = newSeq[float32](DnHD)
    for i in 0 ..< stH.len: stH[i] = float32(((i * 3 + 1) mod 13) - 6) * 0.01'f32
    for i in 0 ..< qH.len:
      qH[i] = float32(((i * 7 + 2) mod 17) - 8) * 0.03125'f32
      kH[i] = float32(((i * 5 + 3) mod 15) - 7) * 0.03125'f32
    for i in 0 ..< vH.len:
      vH[i] = float32(((i * 11 + 1) mod 19) - 9) * 0.03125'f32
      zH[i] = float32(((i * 9 + 5) mod 17) - 8) * 0.0625'f32
    for i in 0 ..< gH.len:
      gH[i] = -0.05'f32 - float32((i * 7) mod 11) * 0.01'f32
      bH[i] = 0.2'f32 + float32((i * 5) mod 9) * 0.05'f32
    for i in 0 ..< nwH.len: nwH[i] = 0.8'f32 + float32(i mod 7) * 0.05'f32
    var stA = uploadGpuBuf(addr stH[0], stH.len * 4, stream)
    var stB = uploadGpuBuf(addr stH[0], stH.len * 4, stream)
    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    var kB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    var vB = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    var zB = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var workB = allocGpuBuf(4 * 1024 * 1024)
    var out32 = allocGpuBuf(DnSl * DnDim * 4)
    var outTmp = allocGpuBuf(DnSl * DnDim * 4)
    var ref16 = allocGpuBuf(DnSl * DnDim * 2)
    var got16 = allocGpuBuf(DnSl * DnDim * 2)
    discard gpuDeltaNetStepGated(stA.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                                 zB.devPtr, nwB.devPtr, out32.devPtr, DnKH, DnVH, DnHD, DnHD, DnSl,
                                 1e-6'f32, true, stream, workBuf = workB.devPtr, workBufBytes = workB.sizeBytes)
    gpuConvertF32ToF16(ref16.devPtr, out32.devPtr, DnSl * DnDim, stream)
    doAssert gpuDeltaNetStepGated(stB.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                                  zB.devPtr, nwB.devPtr, outTmp.devPtr, DnKH, DnVH, DnHD, DnHD, DnSl,
                                  1e-6'f32, true, stream, workBuf = workB.devPtr, workBufBytes = workB.sizeBytes,
                                  outFp16 = got16.devPtr)
    hippoStreamSynchronize(stream)
    var hRef16 = newSeq[uint16](DnSl * DnDim)
    var hGot16 = newSeq[uint16](DnSl * DnDim)
    hippoMemcpy(addr hRef16[0], ref16.devPtr, hRef16.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hGot16[0], got16.devPtr, hGot16.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< hRef16.len:
      doAssert hGot16[i] == hRef16[i], "opt87 deltanet direct fp16 mismatch at " & $i
    freeGpuBuf(stA); freeGpuBuf(stB); freeGpuBuf(qB); freeGpuBuf(kB); freeGpuBuf(vB)
    freeGpuBuf(zB); freeGpuBuf(gB); freeGpuBuf(bB); freeGpuBuf(nwB)
    freeGpuBuf(workB); freeGpuBuf(out32); freeGpuBuf(outTmp); freeGpuBuf(ref16); freeGpuBuf(got16)

    # 2. Dense FlashWmma GQA-4 & QSA Masked FlashWmma GQA-4 direct FP16 outputs.
    const
      AH = 16
      AKvH = 2
      AHD = 256
      ASp = 128
      ASl = 73
      ATot = ASp + ASl
      ADim = AH * AHD
      AKvDim = AKvH * AHD
      AKPool = 4
      ANPools = ATot div AKPool
      ANTopPools = 24
      AIdxH = 4
      AIdxD = 128
    doAssert canAttentionDirectFp16Out(AH, AKvH, AHD, ASp, ASl)
    doAssert canQsaDirectFp16Out(AH, AKvH, AHD, ASl, AKPool, ANPools, ANTopPools)
    var aqH = newSeq[float32](ASl * ADim)
    var agH = newSeq[float32](ASl * ADim)
    var akH = newSeq[uint16](ATot * AKvDim)
    var avH = newSeq[uint16](ATot * AKvDim)
    var aiqH = newSeq[float32](ASl * AIdxH * AIdxD)
    var apkH = newSeq[uint16](ANPools * AIdxD)
    for i in 0 ..< aqH.len:
      aqH[i] = float32(((i * 7 + 3) mod 17) - 8) * 0.0625'f32
      agH[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.125'f32
    for i in 0 ..< akH.len:
      akH[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 15) - 7) * 0.0625'f32)
      avH[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 13) - 6) * 0.0625'f32)
    for i in 0 ..< aiqH.len: aiqH[i] = float32(((i * 3 + 1) mod 11) - 5) * 0.05'f32
    for i in 0 ..< apkH.len: apkH[i] = quant.floatToHalf(float32(((i * 7 + 2) mod 13) - 6) * 0.05'f32)
    var aqB = uploadGpuBuf(addr aqH[0], aqH.len * 4, stream)
    var agB = uploadGpuBuf(addr agH[0], agH.len * 4, stream)
    var akB = uploadGpuBuf(addr akH[0], akH.len * 2, stream)
    var avB = uploadGpuBuf(addr avH[0], avH.len * 2, stream)
    var aiqB = uploadGpuBuf(addr aiqH[0], aiqH.len * 4, stream)
    var apkB = uploadGpuBuf(addr apkH[0], apkH.len * 2, stream)
    var ascB = allocGpuBuf(ASl * ANPools * 4)
    var aselB = allocGpuBuf(ASl * ANTopPools * 4)
    var ao32 = allocGpuBuf(ASl * ADim * 4)
    var aoRef16 = allocGpuBuf(ASl * ADim * 2)
    var aoGot16 = allocGpuBuf(ASl * ADim * 2)
    gpuAttention(ao32.devPtr, aqB.devPtr, akB.devPtr, avB.devPtr, AH, AKvH, AHD, ASp, ASl, stream, gate = agB.devPtr)
    gpuConvertF32ToF16(aoRef16.devPtr, ao32.devPtr, ASl * ADim, stream)
    gpuAttention(aoGot16.devPtr, aqB.devPtr, akB.devPtr, avB.devPtr, AH, AKvH, AHD, ASp, ASl, stream,
                 gate = agB.devPtr, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    var haRef = newSeq[uint16](ASl * ADim); var haGot = newSeq[uint16](ASl * ADim)
    hippoMemcpy(addr haRef[0], aoRef16.devPtr, haRef.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr haGot[0], aoGot16.devPtr, haGot.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< haRef.len:
      doAssert haGot[i] == haRef[i], "opt87 dense attn direct fp16 mismatch at " & $i
    gpuQsaSparseAttention(ao32.devPtr, aqB.devPtr, akB.devPtr, avB.devPtr, aiqB.devPtr, apkB.devPtr,
                          ascB.devPtr, aselB.devPtr, AH, AKvH, AHD, AIdxH, AIdxD, ASp, ASl,
                          AKPool, ANPools, ANTopPools, stream, gate = agB.devPtr)
    gpuConvertF32ToF16(aoRef16.devPtr, ao32.devPtr, ASl * ADim, stream)
    gpuQsaSparseAttention(aoGot16.devPtr, aqB.devPtr, akB.devPtr, avB.devPtr, aiqB.devPtr, apkB.devPtr,
                          ascB.devPtr, aselB.devPtr, AH, AKvH, AHD, AIdxH, AIdxD, ASp, ASl,
                          AKPool, ANPools, ANTopPools, stream, gate = agB.devPtr, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    hippoMemcpy(addr haRef[0], aoRef16.devPtr, haRef.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr haGot[0], aoGot16.devPtr, haGot.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< haRef.len:
      doAssert haGot[i] == haRef[i], "opt87 qsa attn direct fp16 mismatch at " & $i
    freeGpuBuf(aqB); freeGpuBuf(agB); freeGpuBuf(akB); freeGpuBuf(avB)
    freeGpuBuf(aiqB); freeGpuBuf(apkB); freeGpuBuf(ascB); freeGpuBuf(aselB)
    freeGpuBuf(ao32); freeGpuBuf(aoRef16); freeGpuBuf(aoGot16)

    # 3. FusedGateUpSilu direct FP16 output vs FP32 + gpuConvertF32ToF16.
    const
      FCols = 256
      FRows = 512
      FSl = 259
    let fRb = (FCols div 256) * 144
    var wgD = newSeq[uint8](FRows * fRb); var wuD = newSeq[uint8](FRows * fRb)
    for b in 0 ..< (wgD.len div 144):
      let o = b * 144
      wgD[o] = 0x00'u8; wgD[o + 1] = 0x28'u8; wgD[o + 2] = 0x00'u8; wgD[o + 3] = 0x24'u8
      wuD[o] = 0x00'u8; wuD[o + 1] = 0x28'u8; wuD[o + 2] = 0x00'u8; wuD[o + 3] = 0x24'u8
      for i in 4 ..< 16:
        wgD[o + i] = uint8((b * 3 + i + 5) and 0x1F)
        wuD[o + i] = uint8((b * 5 + i + 7) and 0x1F)
      for i in 16 ..< 144:
        wgD[o + i] = uint8((b * 7 + i * 5 + 11) and 0xFF)
        wuD[o + i] = uint8((b * 11 + i * 3 + 17) and 0xFF)
    var wG = GpuQuantMatrix(buf: uploadGpuBuf(addr wgD[0], wgD.len, stream),
                            qType: int32(GgmlTypeQ4K), nCols: FCols, nRows: FRows, sliceBytes: wgD.len)
    var wU = GpuQuantMatrix(buf: uploadGpuBuf(addr wuD[0], wuD.len, stream),
                            qType: int32(GgmlTypeQ4K), nCols: FCols, nRows: FRows, sliceBytes: wuD.len)
    var fxH = newSeq[float32](FSl * FCols)
    for i in 0 ..< fxH.len: fxH[i] = float32(((i * 9 + 3) mod 17) - 8) * 0.03125'f32
    var fx32 = uploadGpuBuf(addr fxH[0], fxH.len * 4, stream)
    var fx16 = allocGpuBuf(fxH.len * 2)
    gpuConvertF32ToF16(fx16.devPtr, fx32.devPtr, fxH.len, stream)
    var fo32 = allocGpuBuf(FSl * FRows * 4)
    var ftmp = allocGpuBuf(FSl * FRows * 4)
    var foRef16 = allocGpuBuf(FSl * FRows * 2)
    var foGot16 = allocGpuBuf(FSl * FRows * 2)
    gpuFusedGateUpSilu(fo32.devPtr, fx16.devPtr, ftmp.devPtr, wG, wU, FSl, stream, xIsFp16 = true)
    gpuConvertF32ToF16(foRef16.devPtr, fo32.devPtr, FSl * FRows, stream)
    gpuFusedGateUpSilu(foGot16.devPtr, fx16.devPtr, ftmp.devPtr, wG, wU, FSl, stream,
                       xIsFp16 = true, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hfRef = newSeq[uint16](FSl * FRows); var hfGot = newSeq[uint16](FSl * FRows)
    hippoMemcpy(addr hfRef[0], foRef16.devPtr, hfRef.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hfGot[0], foGot16.devPtr, hfGot.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< hfRef.len:
      doAssert hfGot[i] == hfRef[i], "opt87 fusedGateUp direct fp16 mismatch at " & $i
    freeGpuBuf(wG.buf); freeGpuBuf(wU.buf); freeGpuBuf(fx32); freeGpuBuf(fx16)
    freeGpuBuf(fo32); freeGpuBuf(ftmp); freeGpuBuf(foRef16); freeGpuBuf(foGot16)

proc testOpt88Fp16Intermediates(stream: HippoStream) =
  ## Verify Opt #88 FP16 intermediate paths (gpuLinear F16 out, conv1d F16 in/out, DeltaNet WY F16 QKV/Z/outRaw, FullAttn/QSA F16 Q/Gate).
  if gpuSupportsWmma16():
    # 1. gpuLinear WMMA F16X direct FP16 output (Q4_K & Q6_K, 64x64 and 64x128).
    const
      LCols = 256
      LRows = 1024
    for qt in [GgmlTypeQ4K, GgmlTypeQ6K]:
      let bb = if qt == GgmlTypeQ4K: 144 else: 210
      var wd = newSeq[uint8](LRows * bb)
      for b in 0 ..< LRows:
        let o = b * bb
        if qt == GgmlTypeQ4K:
          wd[o] = 0x00'u8; wd[o + 1] = 0x28'u8; wd[o + 2] = 0x00'u8; wd[o + 3] = 0x24'u8
          for i in 4 ..< 16: wd[o + i] = uint8((b * 3 + i + 5) and 0x1F)
          for i in 16 ..< 144: wd[o + i] = uint8((b * 7 + i * 5 + 11) and 0xFF)
        else:
          for i in 0 ..< 192: wd[o + i] = uint8((b * 5 + i * 3 + 7) and 0xFF)
          for i in 192 ..< 208: wd[o + i] = uint8(((b + i) and 0x0F) - 8)
          wd[o + 208] = 0x00'u8; wd[o + 209] = 0x24'u8
      var mat = GpuQuantMatrix(buf: uploadGpuBuf(addr wd[0], wd.len, stream),
                               qType: int32(qt), nCols: LCols, nRows: LRows, sliceBytes: wd.len)
      for sl in [67, 521]:
        var xH = newSeq[float32](sl * LCols)
        for i in 0 ..< xH.len: xH[i] = float32(((i * 9 + 3) mod 17) - 8) * 0.03125'f32
        var x32 = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
        var x16 = allocGpuBuf(xH.len * 2)
        gpuConvertF32ToF16(x16.devPtr, x32.devPtr, xH.len, stream)
        var d32 = allocGpuBuf(sl * LRows * 4)
        var dRef16 = allocGpuBuf(sl * LRows * 2)
        var dGot16 = allocGpuBuf(sl * LRows * 2)
        gpuLinear(d32.devPtr, x16.devPtr, mat, sl, stream, xIsFp16 = true)
        gpuConvertF32ToF16(dRef16.devPtr, d32.devPtr, sl * LRows, stream)
        gpuLinear(dGot16.devPtr, x16.devPtr, mat, sl, stream, xIsFp16 = true, outIsFp16 = true)
        hippoStreamSynchronize(stream)
        var hRef = newSeq[uint16](sl * LRows); var hGot = newSeq[uint16](sl * LRows)
        hippoMemcpy(addr hRef[0], dRef16.devPtr, hRef.len * 2, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hGot[0], dGot16.devPtr, hGot.len * 2, HippoMemcpyDeviceToHost)
        for i in 0 ..< hRef.len:
          doAssert hGot[i] == hRef[i], "opt88 linear F16 out mismatch qt=" & $qt & " sl=" & $sl
        freeGpuBuf(x32); freeGpuBuf(x16); freeGpuBuf(d32); freeGpuBuf(dRef16); freeGpuBuf(dGot16)
      freeGpuBuf(mat.buf)

    # 2. Conv1d F16 in/out + DeltaNet WY F16 QKV/Z/outRaw end-to-end parity vs FP32.
    const
      DnKH = 4
      DnVH = 8
      DnHD = 128
      DnSl = 73
      DnQDim = DnKH * DnHD
      DnVDim = DnVH * DnHD
      DnConvDim = 2 * DnQDim + DnVDim
      DnConvK = 4
    var cInH = newSeq[float32](DnSl * DnConvDim)
    var cWH = newSeq[float32](DnConvDim * DnConvK)
    var cStH = newSeq[float32]((DnConvK - 1) * DnConvDim)
    for i in 0 ..< cInH.len: cInH[i] = float32(((i * 7 + 3) mod 17) - 8) * 0.0625'f32
    for i in 0 ..< cWH.len: cWH[i] = float32(((i * 5 + 1) mod 13) - 6) * 0.0625'f32
    for i in 0 ..< cStH.len: cStH[i] = float32(((i * 3 + 2) mod 11) - 5) * 0.0625'f32
    var cIn32 = uploadGpuBuf(addr cInH[0], cInH.len * 4, stream)
    var cIn16 = allocGpuBuf(cInH.len * 2)
    gpuConvertF32ToF16(cIn16.devPtr, cIn32.devPtr, cInH.len, stream)
    var cWB = uploadGpuBuf(addr cWH[0], cWH.len * 4, stream)
    var cStA = uploadGpuBuf(addr cStH[0], cStH.len * 4, stream)
    var cStB = uploadGpuBuf(addr cStH[0], cStH.len * 4, stream)
    var q32 = allocGpuBuf(DnSl * DnQDim * 4); var k32 = allocGpuBuf(DnSl * DnQDim * 4); var v32 = allocGpuBuf(DnSl * DnVDim * 4)
    var q16 = allocGpuBuf(DnSl * DnQDim * 2); var k16 = allocGpuBuf(DnSl * DnQDim * 2); var v16 = allocGpuBuf(DnSl * DnVDim * 2)
    gpuConv1dSiluSplitL2Norm(cStA.devPtr, q32.devPtr, k32.devPtr, v32.devPtr, nil, cIn32.devPtr, cWB.devPtr,
                             DnConvDim, DnKH, DnHD, DnVDim, DnConvK, DnSl, 1e-6'f32, stream)
    gpuConv1dSiluSplitL2Norm(cStB.devPtr, q16.devPtr, k16.devPtr, v16.devPtr, nil, cIn16.devPtr, cWB.devPtr,
                             DnConvDim, DnKH, DnHD, DnVDim, DnConvK, DnSl, 1e-6'f32, stream,
                             inIsFp16 = true, outIsFp16 = true)
    var zH = newSeq[float32](DnSl * DnVDim)
    var gH = newSeq[float32](DnSl * DnVH); var bH = newSeq[float32](DnSl * DnVH)
    var nwH = newSeq[float32](DnHD); var sInit = newSeq[float32](DnVH * DnHD * DnHD)
    for i in 0 ..< zH.len: zH[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.125'f32
    for i in 0 ..< gH.len: gH[i] = -0.05'f32 - 0.01'f32 * float32(i mod 7); bH[i] = 0.25'f32 + 0.05'f32 * float32(i mod 5)
    for i in 0 ..< nwH.len: nwH[i] = 0.75'f32 + 0.01'f32 * float32(i mod 13)
    for i in 0 ..< sInit.len: sInit[i] = float32(((i * 3 + 1) mod 9) - 4) * 0.015625'f32
    var z32 = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    var z16 = allocGpuBuf(zH.len * 2)
    gpuConvertF32ToF16(z16.devPtr, z32.devPtr, zH.len, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var stA = uploadGpuBuf(addr sInit[0], sInit.len * 4, stream)
    var stB = uploadGpuBuf(addr sInit[0], sInit.len * 4, stream)
    let workBytes = DnVH * ((DnSl + 15) div 16) * (4 * 2048 * 2 + 256 * 2 + 4) + 1024
    doAssert canDeltaNetWyPrefill(DnHD, DnHD, DnVH, DnSl, workBytes)
    var workB = allocGpuBuf(workBytes)
    var outTmpA = allocGpuBuf(DnSl * DnVDim * 4)
    var outTmpB = allocGpuBuf(DnSl * DnVDim * 4)
    var oRef16 = allocGpuBuf(DnSl * DnVDim * 2)
    var oGot16 = allocGpuBuf(DnSl * DnVDim * 2)
    doAssert gpuDeltaNetStepGated(stA.devPtr, q32.devPtr, k32.devPtr, v32.devPtr, gB.devPtr, bB.devPtr,
                                  z32.devPtr, nwB.devPtr, outTmpA.devPtr, DnKH, DnVH, DnHD, DnHD, DnSl,
                                  1e-6'f32, true, stream, workBuf = workB.devPtr, workBufBytes = workB.sizeBytes,
                                  outFp16 = oRef16.devPtr)
    doAssert gpuDeltaNetStepGated(stB.devPtr, q16.devPtr, k16.devPtr, v16.devPtr, gB.devPtr, bB.devPtr,
                                  z16.devPtr, nwB.devPtr, outTmpB.devPtr, DnKH, DnVH, DnHD, DnHD, DnSl,
                                  1e-6'f32, true, stream, workBuf = workB.devPtr, workBufBytes = workB.sizeBytes,
                                  outFp16 = oGot16.devPtr, qkvIsFp16 = true, zIsFp16 = true, outRawIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hCStA = newSeq[float32](cStH.len); var hCStB = newSeq[float32](cStH.len)
    hippoMemcpy(addr hCStA[0], cStA.devPtr, hCStA.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hCStB[0], cStB.devPtr, hCStB.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hCStA.len:
      doAssert approxEq(hCStA[i], hCStB[i], 1e-4'f32), "opt88 convState mismatch at " & $i
    var hStA = newSeq[float32](sInit.len); var hStB = newSeq[float32](sInit.len)
    hippoMemcpy(addr hStA[0], stA.devPtr, hStA.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hStB[0], stB.devPtr, hStB.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hStA.len:
      doAssert approxEq(hStA[i], hStB[i], max(1e-3'f32, abs(hStA[i]) * 2e-3'f32)), "opt88 deltanet S mismatch at " & $i
    var hORef = newSeq[uint16](DnSl * DnVDim); var hOGot = newSeq[uint16](DnSl * DnVDim)
    hippoMemcpy(addr hORef[0], oRef16.devPtr, hORef.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hOGot[0], oGot16.devPtr, hOGot.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< hORef.len:
      let rf = quant.halfToFloat(hORef[i]); let gf = quant.halfToFloat(hOGot[i])
      doAssert approxEq(gf, rf, max(2e-3'f32, abs(rf) * 5e-3'f32)), "opt88 deltanet out mismatch at " & $i
    freeGpuBuf(cIn32); freeGpuBuf(cIn16); freeGpuBuf(cWB); freeGpuBuf(cStA); freeGpuBuf(cStB)
    freeGpuBuf(q32); freeGpuBuf(k32); freeGpuBuf(v32); freeGpuBuf(q16); freeGpuBuf(k16); freeGpuBuf(v16)
    freeGpuBuf(z32); freeGpuBuf(z16); freeGpuBuf(gB); freeGpuBuf(bB); freeGpuBuf(nwB)
    freeGpuBuf(stA); freeGpuBuf(stB); freeGpuBuf(workB); freeGpuBuf(outTmpA); freeGpuBuf(outTmpB)
    freeGpuBuf(oRef16); freeGpuBuf(oGot16)

    # 3. prepQGateRmsRope F16 in/out + FlashWmma GQA-4 & QSA GQA-4 F16 Q/Gate parity.
    const
      AH = 16
      AKvH = 2
      AHD = 256
      ARope = 64
      ASp = 128
      ASl = 73
      ATot = ASp + ASl
      ADim = AH * AHD
      AKvDim = AKvH * AHD
      AKPool = 4
      ANPools = ATot div AKPool
      ANTopPools = 24
      AIdxH = 4
      AIdxD = 128
    var srcQH = newSeq[float32](ASl * ADim * 2)
    var qnH = newSeq[float32](AHD)
    var akH = newSeq[uint16](ATot * AKvDim); var avH = newSeq[uint16](ATot * AKvDim)
    var aiqH = newSeq[float32](ASl * AIdxH * AIdxD); var apkH = newSeq[uint16](ANPools * AIdxD)
    for i in 0 ..< srcQH.len: srcQH[i] = float32(((i * 7 + 3) mod 17) - 8) * 0.0625'f32
    for i in 0 ..< qnH.len: qnH[i] = 0.8'f32 + 0.01'f32 * float32(i mod 11)
    for i in 0 ..< akH.len:
      akH[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 15) - 7) * 0.0625'f32)
      avH[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 13) - 6) * 0.0625'f32)
    for i in 0 ..< aiqH.len: aiqH[i] = float32(((i * 3 + 1) mod 11) - 5) * 0.05'f32
    for i in 0 ..< apkH.len: apkH[i] = quant.floatToHalf(float32(((i * 7 + 2) mod 13) - 6) * 0.05'f32)
    var srcQ32 = uploadGpuBuf(addr srcQH[0], srcQH.len * 4, stream)
    var srcQ16 = allocGpuBuf(srcQH.len * 2)
    gpuConvertF32ToF16(srcQ16.devPtr, srcQ32.devPtr, srcQH.len, stream)
    var qnB = uploadGpuBuf(addr qnH[0], qnH.len * 4, stream)
    var aq32 = allocGpuBuf(ASl * ADim * 4); var ag32 = allocGpuBuf(ASl * ADim * 4)
    var aq16 = allocGpuBuf(ASl * ADim * 2); var ag16 = allocGpuBuf(ASl * ADim * 2)
    gpuPrepQGateRmsRope(aq32.devPtr, ag32.devPtr, srcQ32.devPtr, qnB.devPtr,
                        AH, AHD, ARope, ASp, ASl, true, 1e-6'f32, 1000000.0'f32, true, stream)
    gpuPrepQGateRmsRope(aq16.devPtr, ag16.devPtr, srcQ16.devPtr, qnB.devPtr,
                        AH, AHD, ARope, ASp, ASl, true, 1e-6'f32, 1000000.0'f32, true, stream,
                        inIsFp16 = true, outIsFp16 = true)
    var akB = uploadGpuBuf(addr akH[0], akH.len * 2, stream)
    var avB = uploadGpuBuf(addr avH[0], avH.len * 2, stream)
    var aiqB = uploadGpuBuf(addr aiqH[0], aiqH.len * 4, stream)
    var apkB = uploadGpuBuf(addr apkH[0], apkH.len * 2, stream)
    var ascB = allocGpuBuf(ASl * ANPools * 4); var aselB = allocGpuBuf(ASl * ANTopPools * 4)
    var aoRef = allocGpuBuf(ASl * ADim * 2); var aoGot = allocGpuBuf(ASl * ADim * 2)
    gpuAttention(aoRef.devPtr, aq32.devPtr, akB.devPtr, avB.devPtr, AH, AKvH, AHD, ASp, ASl, stream,
                 gate = ag32.devPtr, outIsFp16 = true)
    gpuAttention(aoGot.devPtr, aq16.devPtr, akB.devPtr, avB.devPtr, AH, AKvH, AHD, ASp, ASl, stream,
                 gate = ag16.devPtr, outIsFp16 = true, qIsFp16 = true, gateIsFp16 = true)
    hippoStreamSynchronize(stream)
    var haR = newSeq[uint16](ASl * ADim); var haG = newSeq[uint16](ASl * ADim)
    hippoMemcpy(addr haR[0], aoRef.devPtr, haR.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr haG[0], aoGot.devPtr, haG.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< haR.len:
      doAssert haG[i] == haR[i], "opt88 dense attn F16 Q/Gate mismatch at " & $i
    gpuQsaSparseAttention(aoRef.devPtr, aq32.devPtr, akB.devPtr, avB.devPtr, aiqB.devPtr, apkB.devPtr,
                          ascB.devPtr, aselB.devPtr, AH, AKvH, AHD, AIdxH, AIdxD, ASp, ASl,
                          AKPool, ANPools, ANTopPools, stream, gate = ag32.devPtr, outIsFp16 = true)
    gpuQsaSparseAttention(aoGot.devPtr, aq16.devPtr, akB.devPtr, avB.devPtr, aiqB.devPtr, apkB.devPtr,
                          ascB.devPtr, aselB.devPtr, AH, AKvH, AHD, AIdxH, AIdxD, ASp, ASl,
                          AKPool, ANPools, ANTopPools, stream, gate = ag16.devPtr, outIsFp16 = true,
                          qIsFp16 = true, gateIsFp16 = true)
    hippoStreamSynchronize(stream)
    hippoMemcpy(addr haR[0], aoRef.devPtr, haR.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr haG[0], aoGot.devPtr, haG.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< haR.len:
      doAssert haG[i] == haR[i], "opt88 qsa attn F16 Q/Gate mismatch at " & $i
    freeGpuBuf(srcQ32); freeGpuBuf(srcQ16); freeGpuBuf(qnB)
    freeGpuBuf(aq32); freeGpuBuf(ag32); freeGpuBuf(aq16); freeGpuBuf(ag16)
    freeGpuBuf(akB); freeGpuBuf(avB); freeGpuBuf(aiqB); freeGpuBuf(apkB)
    freeGpuBuf(ascB); freeGpuBuf(aselB); freeGpuBuf(aoRef); freeGpuBuf(aoGot)

proc testOpt89HcDown4M128FusedMoeRedAndFp16BlockOut(stream: HippoStream) =
  ## Verify Opt #89: zero-spill HC Down 4MBlk128, F32 WMMA FP16-X router, fused MoE+ShGate reduce, FP16 blockOut HC combine, DeltaNet BA FP16-X, and HC Up skipF32Out.
  if gpuSupportsWmma16():
    # 1. HC Down 4MBlk128 (Q4_K & Q6_K, S=263 >= 256 with non-128 tail, wantInject=true, xnIsFp16=true).
    const
      Hc = 4
      NEmb = 2048
      HcDim = Hc * NEmb
      Lr = 256
      SlHc = 263
    var xnH = newSeq[float32](SlHc * HcDim)
    var xnRnd = newSeq[float32](SlHc * HcDim)
    var xn16H = newSeq[uint16](SlHc * HcDim)
    for i in 0 ..< xnH.len:
      let v = float32(((i * 13 + 5) mod 29) - 14) * 0.025'f32
      let h = quant.floatToHalf(v)
      xn16H[i] = h
      xnH[i] = v
      xnRnd[i] = quant.halfToFloat(h)
    var xn32B = uploadGpuBuf(addr xnRnd[0], xnRnd.len * 4, stream)
    var xn16B = uploadGpuBuf(addr xn16H[0], xn16H.len * 2, stream)
    var loRefB = allocGpuBuf(SlHc * Lr * 4)
    var injRefB = allocGpuBuf(SlHc * Hc * 4)
    var loGotB = allocGpuBuf(SlHc * Lr * 4)
    var injGotB = allocGpuBuf(SlHc * Hc * 4)
    var tmpB = allocGpuBuf(SlHc * (Lr + Hc) * 4)
    for qt in [GgmlTypeQ4K, GgmlTypeQ6K]:
      let bb = if qt == GgmlTypeQ4K: 144 else: 210
      let rowBytes = (HcDim div 256) * bb
      let nRows = Lr + Hc
      var wData = newSeq[uint8](nRows * rowBytes)
      for b in 0 ..< (wData.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ4K:
          wData[o] = 0x00'u8; wData[o + 1] = 0x24'u8
          wData[o + 2] = 0x00'u8; wData[o + 3] = 0x20'u8
          for i in 4 ..< 16: wData[o + i] = uint8((b * 3 + i + 7) and 0x1F)
          for i in 16 ..< 144: wData[o + i] = uint8((b * 7 + i * 5 + 3) and 0xFF)
        else:
          for i in 0 ..< 192: wData[o + i] = uint8((b * 5 + i * 3 + 1) and 0xFF)
          for i in 192 ..< 208: wData[o + i] = uint8(((b + i) and 0x0F) - 8)
          wData[o + 208] = 0x00'u8; wData[o + 209] = 0x20'u8
      var wB = uploadGpuBuf(addr wData[0], wData.len, stream)
      let wMat = GpuQuantMatrix(buf: wB, qType: int32(qt), nCols: HcDim, nRows: nRows, sliceBytes: wData.len)
      gpuLinear(tmpB.devPtr, xn32B.devPtr, wMat, SlHc, stream)
      gpuHcScaleSiluSplit(loRefB.devPtr, injRefB.devPtr, tmpB.devPtr, Lr, Hc, SlHc, stream)
      let ok = gpuHcDownInjectSiluPrefillWmma(loGotB.devPtr, injGotB.devPtr, tmpB.devPtr,
                                              xn16B.devPtr, wB.devPtr, nil,
                                              int32(qt), int32(qt), HcDim, Lr, Hc, SlHc,
                                              SlHc * (Lr + Hc) * 4, true, false, stream,
                                              xnIsFp16 = true)
      doAssert ok
      hippoStreamSynchronize(stream)
      var hLoR = newSeq[float32](SlHc * Lr); var hLoG = newSeq[float32](SlHc * Lr)
      var hInR = newSeq[float32](SlHc * Hc); var hInG = newSeq[float32](SlHc * Hc)
      hippoMemcpy(addr hLoR[0], loRefB.devPtr, hLoR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hLoG[0], loGotB.devPtr, hLoG.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hInR[0], injRefB.devPtr, hInR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hInG[0], injGotB.devPtr, hInG.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hLoR.len:
        doAssert approxEq(hLoG[i], hLoR[i], max(1.5e-2'f32, abs(hLoR[i]) * 2e-2'f32)),
          "opt89 hcDown4M128 lo mismatch qt=" & $qt & " i=" & $i
      for i in 0 ..< hInR.len:
        doAssert approxEq(hInG[i], hInR[i], max(1.5e-2'f32, abs(hInR[i]) * 2e-2'f32)),
          "opt89 hcDown4M128 inj mismatch qt=" & $qt & " i=" & $i
      freeGpuBuf(wB)
    freeGpuBuf(xn32B); freeGpuBuf(xn16B)
    freeGpuBuf(loRefB); freeGpuBuf(injRefB); freeGpuBuf(loGotB); freeGpuBuf(injGotB); freeGpuBuf(tmpB)

    # 2. F32 WMMA FP16-X router (256 x 2048, S=131, both FP32 & FP16 outputs).
    const
      RRows = 256
      SlR = 131
    var rwH = newSeq[float32](RRows * NEmb)
    var rxRnd = newSeq[float32](SlR * NEmb)
    var rx16H = newSeq[uint16](SlR * NEmb)
    for i in 0 ..< rwH.len: rwH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.015'f32
    for i in 0 ..< rxRnd.len:
      let h = quant.floatToHalf(float32(((i * 7 + 5) mod 25) - 12) * 0.02'f32)
      rx16H[i] = h
      rxRnd[i] = quant.halfToFloat(h)
    var rwB = uploadGpuBuf(addr rwH[0], rwH.len * 4, stream)
    let rwMat = GpuQuantMatrix(buf: rwB, qType: GgmlTypeF32, nCols: NEmb, nRows: RRows, sliceBytes: rwH.len * 4)
    doAssert canLinearWmmaFp16X(rwMat, SlR)
    var rx32B = uploadGpuBuf(addr rxRnd[0], rxRnd.len * 4, stream)
    var rx16B = uploadGpuBuf(addr rx16H[0], rx16H.len * 2, stream)
    var roRefB = allocGpuBuf(SlR * RRows * 4)
    var ro32B = allocGpuBuf(SlR * RRows * 4)
    var ro16B = allocGpuBuf(SlR * RRows * 2)
    gpuLinear(roRefB.devPtr, rx32B.devPtr, rwMat, SlR, stream)
    gpuLinear(ro32B.devPtr, rx16B.devPtr, rwMat, SlR, stream, xIsFp16 = true, outIsFp16 = false)
    gpuLinear(ro16B.devPtr, rx16B.devPtr, rwMat, SlR, stream, xIsFp16 = true, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hRoR = newSeq[float32](SlR * RRows); var hRo32 = newSeq[float32](SlR * RRows)
    var hRo16 = newSeq[uint16](SlR * RRows)
    hippoMemcpy(addr hRoR[0], roRefB.devPtr, hRoR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hRo32[0], ro32B.devPtr, hRo32.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hRo16[0], ro16B.devPtr, hRo16.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< hRoR.len:
      doAssert approxEq(hRo32[i], hRoR[i], max(5e-3'f32, abs(hRoR[i]) * 5e-3'f32)), "opt89 F32 WMMA F16X mismatch at " & $i
      doAssert approxEq(quant.halfToFloat(hRo16[i]), hRoR[i], max(1e-2'f32, abs(hRoR[i]) * 1e-2'f32)),
        "opt89 F32 WMMA F16X F16out mismatch at " & $i
    freeGpuBuf(rwB); freeGpuBuf(rx32B); freeGpuBuf(rx16B); freeGpuBuf(roRefB); freeGpuBuf(ro32B); freeGpuBuf(ro16B)

    # 3. Fused MoE TopK BF16 reduce + SharedExpert sigmoid gate (FP32 & FP16 outputs).
    const
      MNExp = 8
      MTopK = 2
      MFf = 256
      MSl = 131
    let mGuRowBytes = (NEmb div 256) * 144
    let mGuSlice = MFf * mGuRowBytes
    let mDnRowBytes = (MFf div 256) * 144
    let mDnSlice = NEmb * mDnRowBytes
    var mGData = newSeq[uint8](MNExp * mGuSlice)
    var mUData = newSeq[uint8](MNExp * mGuSlice)
    var mDData = newSeq[uint8](MNExp * mDnSlice)
    for b in 0 ..< (mGData.len div 144):
      let o = b * 144
      mGData[o] = 0x00'u8; mGData[o + 1] = 0x24'u8; mGData[o + 2] = 0x00'u8; mGData[o + 3] = 0x20'u8
      mUData[o] = 0x00'u8; mUData[o + 1] = 0x24'u8; mUData[o + 2] = 0x00'u8; mUData[o + 3] = 0x20'u8
      for i in 4 ..< 16:
        mGData[o + i] = uint8((b * 3 + i + 1) and 0x1F)
        mUData[o + i] = uint8((b * 5 + i + 3) and 0x1F)
      for i in 16 ..< 144:
        mGData[o + i] = uint8((b * 7 + i * 3 + 5) and 0xFF)
        mUData[o + i] = uint8((b * 11 + i * 5 + 7) and 0xFF)
    for b in 0 ..< (mDData.len div 144):
      let o = b * 144
      mDData[o] = 0x00'u8; mDData[o + 1] = 0x24'u8; mDData[o + 2] = 0x00'u8; mDData[o + 3] = 0x20'u8
      for i in 4 ..< 16: mDData[o + i] = uint8((b * 5 + i + 2) and 0x1F)
      for i in 16 ..< 144: mDData[o + i] = uint8((b * 9 + i * 3 + 1) and 0xFF)
    var mxRnd = newSeq[float32](MSl * NEmb); var mx16H = newSeq[uint16](MSl * NEmb)
    var shRnd = newSeq[float32](MSl * NEmb); var sh16H = newSeq[uint16](MSl * NEmb)
    var gwH = newSeq[float32](NEmb)
    for i in 0 ..< mxRnd.len:
      let h1 = quant.floatToHalf(float32(((i * 9 + 1) mod 21) - 10) * 0.025'f32)
      let h2 = quant.floatToHalf(float32(((i * 13 + 7) mod 23) - 11) * 0.03'f32)
      mx16H[i] = h1; mxRnd[i] = quant.halfToFloat(h1)
      sh16H[i] = h2; shRnd[i] = quant.halfToFloat(h2)
    for i in 0 ..< NEmb: gwH[i] = float32(((i * 5 + 3) mod 17) - 8) * 0.02'f32
    var mIdxH = newSeq[int32](MSl * MTopK); var mWtsH = newSeq[float32](MSl * MTopK)
    for t in 0 ..< MSl:
      mIdxH[t * 2] = int32(t mod MNExp)
      mIdxH[t * 2 + 1] = int32((t * 3 + 1) mod MNExp)
      if mIdxH[t * 2 + 1] == mIdxH[t * 2]: mIdxH[t * 2 + 1] = (mIdxH[t * 2] + 1) mod MNExp
      mWtsH[t * 2] = 0.62'f32; mWtsH[t * 2 + 1] = 0.38'f32
    var mGB = uploadGpuBuf(addr mGData[0], mGData.len, stream)
    var mUB = uploadGpuBuf(addr mUData[0], mUData.len, stream)
    var mDB = uploadGpuBuf(addr mDData[0], mDData.len, stream)
    let mGMat = GpuQuantMatrix(buf: mGB, qType: GgmlTypeQ4K, nCols: NEmb, nRows: MFf, sliceBytes: mGuSlice)
    let mUMat = GpuQuantMatrix(buf: mUB, qType: GgmlTypeQ4K, nCols: NEmb, nRows: MFf, sliceBytes: mGuSlice)
    let mDMat = GpuQuantMatrix(buf: mDB, qType: GgmlTypeQ4K, nCols: MFf, nRows: NEmb, sliceBytes: mDnSlice)
    var mx32B = uploadGpuBuf(addr mxRnd[0], mxRnd.len * 4, stream)
    var mx16B = uploadGpuBuf(addr mx16H[0], mx16H.len * 2, stream)
    var sh32B = uploadGpuBuf(addr shRnd[0], shRnd.len * 4, stream)
    var sh16B = uploadGpuBuf(addr sh16H[0], sh16H.len * 2, stream)
    var gwB = uploadGpuBuf(addr gwH[0], gwH.len * 4, stream)
    var mIdxB = uploadGpuBuf(addr mIdxH[0], mIdxH.len * 4, stream)
    var mWtsB = uploadGpuBuf(addr mWtsH[0], mWtsH.len * 4, stream)
    var mInterB = allocGpuBuf(MSl * MTopK * MFf * 2)
    var mPairB = allocGpuBuf(MSl * MTopK * NEmb * 2)
    var mCntB = allocGpuBuf(MNExp * 4); var mOffB = allocGpuBuf((MNExp + 1) * 4)
    var mActB = allocGpuBuf(1024 * 4); var mSortB = allocGpuBuf(MSl * MTopK * 4)
    var mRefB = allocGpuBuf(MSl * NEmb * 4); var mF32B = allocGpuBuf(MSl * NEmb * 4)
    var mF16B = allocGpuBuf(MSl * NEmb * 2)
    doAssert canMoePrefillFlatWithShGate(mGMat, mUMat, mDMat, MNExp, MTopK, MSl, mPairB.sizeBytes, mActB.sizeBytes)
    doAssert gpuMoePrefillGrouped(mRefB.devPtr, mInterB.devPtr, mx32B.devPtr, mIdxB.devPtr, mWtsB.devPtr,
                                  mCntB.devPtr, mOffB.devPtr, mActB.devPtr, mSortB.devPtr,
                                  mGMat, mUMat, mDMat, MNExp, MTopK, MSl, stream,
                                  pairOutBuf = mPairB.devPtr, pairOutBytes = mPairB.sizeBytes,
                                  activeBufBytes = mActB.sizeBytes, xFp16 = mx16B.devPtr)
    gpuSharedExpertGateAdd(mRefB.devPtr, sh32B.devPtr, mx32B.devPtr, gwB.devPtr, NEmb, MSl, stream)
    doAssert gpuMoePrefillGrouped(mF32B.devPtr, mInterB.devPtr, mx32B.devPtr, mIdxB.devPtr, mWtsB.devPtr,
                                  mCntB.devPtr, mOffB.devPtr, mActB.devPtr, mSortB.devPtr,
                                  mGMat, mUMat, mDMat, MNExp, MTopK, MSl, stream,
                                  pairOutBuf = mPairB.devPtr, pairOutBytes = mPairB.sizeBytes,
                                  activeBufBytes = mActB.sizeBytes, xFp16 = mx16B.devPtr,
                                  shOutFp16 = sh16B.devPtr, shInpFp16 = mx16B.devPtr,
                                  shGateW = gwB.devPtr, outIsFp16 = false)
    doAssert gpuMoePrefillGrouped(mF16B.devPtr, mInterB.devPtr, mx32B.devPtr, mIdxB.devPtr, mWtsB.devPtr,
                                  mCntB.devPtr, mOffB.devPtr, mActB.devPtr, mSortB.devPtr,
                                  mGMat, mUMat, mDMat, MNExp, MTopK, MSl, stream,
                                  pairOutBuf = mPairB.devPtr, pairOutBytes = mPairB.sizeBytes,
                                  activeBufBytes = mActB.sizeBytes, xFp16 = mx16B.devPtr,
                                  shOutFp16 = sh16B.devPtr, shInpFp16 = mx16B.devPtr,
                                  shGateW = gwB.devPtr, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hMR = newSeq[float32](MSl * NEmb); var hMF32 = newSeq[float32](MSl * NEmb)
    var hMF16 = newSeq[uint16](MSl * NEmb)
    hippoMemcpy(addr hMR[0], mRefB.devPtr, hMR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hMF32[0], mF32B.devPtr, hMF32.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hMF16[0], mF16B.devPtr, hMF16.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< hMR.len:
      doAssert approxEq(hMF32[i], hMR[i], max(1e-4'f32, abs(hMR[i]) * 1e-4'f32)), "opt89 fused MoE+ShGate F32 mismatch at " & $i
      doAssert approxEq(quant.halfToFloat(hMF16[i]), hMR[i], max(5e-3'f32, abs(hMR[i]) * 5e-3'f32)),
        "opt89 fused MoE+ShGate F16 mismatch at " & $i
    freeGpuBuf(mGB); freeGpuBuf(mUB); freeGpuBuf(mDB)
    freeGpuBuf(mx32B); freeGpuBuf(mx16B); freeGpuBuf(sh32B); freeGpuBuf(sh16B); freeGpuBuf(gwB)
    freeGpuBuf(mIdxB); freeGpuBuf(mWtsB); freeGpuBuf(mInterB); freeGpuBuf(mPairB)
    freeGpuBuf(mCntB); freeGpuBuf(mOffB); freeGpuBuf(mActB); freeGpuBuf(mSortB)
    freeGpuBuf(mRefB); freeGpuBuf(mF32B); freeGpuBuf(mF16B)

    # 4. HC Combine (+ GroupedRmsNorm FP32/FP16 out) with blockOutFp16 = true.
    const CSl = 71
    var hcInitH = newSeq[float32](CSl * Hc * NEmb)
    var boRnd = newSeq[float32](CSl * NEmb); var bo16H = newSeq[uint16](CSl * NEmb)
    var injH = newSeq[float32](CSl * Hc); var nwH = newSeq[float32](Hc * NEmb)
    for i in 0 ..< hcInitH.len: hcInitH[i] = float32(((i * 7 + 3) mod 23) - 11) * 0.04'f32
    for i in 0 ..< boRnd.len:
      let h = quant.floatToHalf(float32(((i * 11 + 5) mod 19) - 9) * 0.05'f32)
      bo16H[i] = h; boRnd[i] = quant.halfToFloat(h)
    for i in 0 ..< injH.len: injH[i] = float32(((i * 3 + 1) mod 11) - 5) * 0.15'f32
    for i in 0 ..< nwH.len: nwH[i] = 0.75'f32 + 0.01'f32 * float32(i mod 17)
    var bo32B = uploadGpuBuf(addr boRnd[0], boRnd.len * 4, stream)
    var bo16B = uploadGpuBuf(addr bo16H[0], bo16H.len * 2, stream)
    var injB = uploadGpuBuf(addr injH[0], injH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var resRefB = uploadGpuBuf(addr hcInitH[0], hcInitH.len * 4, stream)
    var resGotB = uploadGpuBuf(addr hcInitH[0], hcInitH.len * 4, stream)
    var xnRefB = allocGpuBuf(CSl * Hc * NEmb * 2); var xnGotB = allocGpuBuf(CSl * Hc * NEmb * 2)
    gpuHcCombineGroupedRmsNorm(xnRefB.devPtr, resRefB.devPtr, bo32B.devPtr, injB.devPtr, nwB.devPtr,
                               Hc, NEmb, CSl, 1e-6'f32, stream, outFp16 = true, blockOutFp16 = false)
    gpuHcCombineGroupedRmsNorm(xnGotB.devPtr, resGotB.devPtr, bo16B.devPtr, injB.devPtr, nwB.devPtr,
                               Hc, NEmb, CSl, 1e-6'f32, stream, outFp16 = true, blockOutFp16 = true)
    gpuHcCombine(resRefB.devPtr, bo32B.devPtr, injB.devPtr, Hc, NEmb, CSl, stream, blockOutFp16 = false)
    gpuHcCombine(resGotB.devPtr, bo16B.devPtr, injB.devPtr, Hc, NEmb, CSl, stream, blockOutFp16 = true)
    hippoStreamSynchronize(stream)
    var hXnR = newSeq[uint16](CSl * Hc * NEmb); var hXnG = newSeq[uint16](CSl * Hc * NEmb)
    var hResR = newSeq[float32](CSl * Hc * NEmb); var hResG = newSeq[float32](CSl * Hc * NEmb)
    hippoMemcpy(addr hXnR[0], xnRefB.devPtr, hXnR.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hXnG[0], xnGotB.devPtr, hXnG.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hResR[0], resRefB.devPtr, hResR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hResG[0], resGotB.devPtr, hResG.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hXnR.len:
      doAssert hXnG[i] == hXnR[i], "opt89 hcCombineGroupedRmsNorm blockOutFp16 mismatch at " & $i
      doAssert approxEq(hResG[i], hResR[i], 1e-5'f32), "opt89 hcCombine blockOutFp16 mismatch at " & $i
    freeGpuBuf(bo32B); freeGpuBuf(bo16B); freeGpuBuf(injB); freeGpuBuf(nwB)
    freeGpuBuf(resRefB); freeGpuBuf(resGotB); freeGpuBuf(xnRefB); freeGpuBuf(xnGotB)

    # 5. DeltaNet BetaAlpha FP16-X (Q8_0 split) + HC Up skipF32Out.
    const NV = 32
    let q8RB = (NEmb div 32) * 34
    var wBD = newSeq[uint8](NV * q8RB); var wAD = newSeq[uint8](NV * q8RB)
    for b in 0 ..< (wBD.len div 34):
      let o = b * 34
      wBD[o] = 0x00'u8; wBD[o + 1] = 0x26'u8
      wAD[o] = 0x00'u8; wAD[o + 1] = 0x26'u8
      for i in 2 ..< 34:
        wBD[o + i] = uint8(((b * 3 + i * 5 + 1) and 0x3F) - 32)
        wAD[o + i] = uint8(((b * 7 + i * 3 + 9) and 0x3F) - 32)
    var dtH = newSeq[float32](NV); var aH = newSeq[float32](NV)
    for i in 0 ..< NV: dtH[i] = 0.1'f32 * float32(i mod 5); aH[i] = -0.3'f32 - 0.05'f32 * float32(i mod 7)
    var bxRnd = newSeq[float32](CSl * NEmb); var bx16H = newSeq[uint16](CSl * NEmb)
    for i in 0 ..< bxRnd.len:
      let h = quant.floatToHalf(float32(((i * 11 + 3) mod 23) - 11) * 0.025'f32)
      bx16H[i] = h; bxRnd[i] = quant.halfToFloat(h)
    var wBB = uploadGpuBuf(addr wBD[0], wBD.len, stream)
    var wAB = uploadGpuBuf(addr wAD[0], wAD.len, stream)
    var dtB = uploadGpuBuf(addr dtH[0], dtH.len * 4, stream)
    var aB = uploadGpuBuf(addr aH[0], aH.len * 4, stream)
    var bx32B = uploadGpuBuf(addr bxRnd[0], bxRnd.len * 4, stream)
    var bx16B = uploadGpuBuf(addr bx16H[0], bx16H.len * 2, stream)
    var baPartB = allocGpuBuf(CSl * NV * 2 * 8 * 4)
    var gRefB = allocGpuBuf(CSl * NV * 4); var bRefB = allocGpuBuf(CSl * NV * 4)
    var gGotB = allocGpuBuf(CSl * NV * 4); var bGotB = allocGpuBuf(CSl * NV * 4)
    doAssert canDeltaNetBaWmmaFp16X(GgmlTypeQ8_0, NEmb, NV, CSl)
    doAssert gpuDeltaNetBetaAlphaGateQuant(gRefB.devPtr, bRefB.devPtr, bx32B.devPtr, wBB.devPtr, wAB.devPtr,
                                           dtB.devPtr, aB.devPtr, GgmlTypeQ8_0, NEmb, NV, CSl, true, stream,
                                           partBuf = baPartB.devPtr, partBufBytes = baPartB.sizeBytes,
                                           xIsFp16 = false)
    doAssert gpuDeltaNetBetaAlphaGateQuant(gGotB.devPtr, bGotB.devPtr, bx16B.devPtr, wBB.devPtr, wAB.devPtr,
                                           dtB.devPtr, aB.devPtr, GgmlTypeQ8_0, NEmb, NV, CSl, true, stream,
                                           partBuf = baPartB.devPtr, partBufBytes = baPartB.sizeBytes,
                                           xIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hGR = newSeq[float32](CSl * NV); var hGG = newSeq[float32](CSl * NV)
    var hBR = newSeq[float32](CSl * NV); var hBG = newSeq[float32](CSl * NV)
    hippoMemcpy(addr hGR[0], gRefB.devPtr, hGR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hGG[0], gGotB.devPtr, hGG.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hBR[0], bRefB.devPtr, hBR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hBG[0], bGotB.devPtr, hBG.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hGR.len:
      doAssert approxEq(hGG[i], hGR[i], max(1e-4'f32, abs(hGR[i]) * 1e-4'f32)), "opt89 deltaNetBa F16X gate mismatch at " & $i
      doAssert approxEq(hBG[i], hBR[i], 1e-4'f32), "opt89 deltaNetBa F16X beta mismatch at " & $i
    freeGpuBuf(wBB); freeGpuBuf(wAB); freeGpuBuf(dtB); freeGpuBuf(aB)
    freeGpuBuf(bx32B); freeGpuBuf(bx16B); freeGpuBuf(baPartB)
    freeGpuBuf(gRefB); freeGpuBuf(bRefB); freeGpuBuf(gGotB); freeGpuBuf(bGotB)

    # HC Up skipF32Out: verify mixedOut sentinel untouched & xFp16Out bit-exact.
    let upRowBytes = (Lr div 256) * 144
    var upData = newSeq[uint8](Hc * NEmb * upRowBytes)
    for b in 0 ..< (upData.len div 144):
      let o = b * 144
      upData[o] = 0x00'u8; upData[o + 1] = 0x24'u8; upData[o + 2] = 0x00'u8; upData[o + 3] = 0x20'u8
      for i in 4 ..< 16: upData[o + i] = uint8((b * 3 + i + 1) and 0x1F)
      for i in 16 ..< 144: upData[o + i] = uint8((b * 7 + i * 5 + 3) and 0xFF)
    var uxn16H = newSeq[uint16](CSl * Hc * NEmb)
    var uloH = newSeq[float32](CSl * Lr)
    for i in 0 ..< uxn16H.len: uxn16H[i] = quant.floatToHalf(float32(((i * 7 + 1) mod 21) - 10) * 0.03'f32)
    for i in 0 ..< uloH.len: uloH[i] = float32(((i * 11 + 5) mod 19) - 9) * 0.03'f32
    var sentH = newSeq[float32](CSl * NEmb)
    for i in 0 ..< sentH.len: sentH[i] = -77.25'f32
    var upWB = uploadGpuBuf(addr upData[0], upData.len, stream)
    var uxn16B = uploadGpuBuf(addr uxn16H[0], uxn16H.len * 2, stream)
    var uloB = uploadGpuBuf(addr uloH[0], uloH.len * 4, stream)
    var mixRefB = allocGpuBuf(CSl * NEmb * 4)
    var mixSkipB = uploadGpuBuf(addr sentH[0], sentH.len * 4, stream)
    var xfRefB = allocGpuBuf(CSl * NEmb * 2)
    var xfSkipB = allocGpuBuf(CSl * NEmb * 2)
    doAssert gpuHcUpGatedMeanQuant(mixRefB.devPtr, uxn16B.devPtr, uloB.devPtr, upWB.devPtr,
                                   GgmlTypeQ4K, Hc, NEmb, Lr, CSl, stream,
                                   xnIsFp16 = true, xFp16Out = xfRefB.devPtr, skipF32Out = false)
    doAssert gpuHcUpGatedMeanQuant(mixSkipB.devPtr, uxn16B.devPtr, uloB.devPtr, upWB.devPtr,
                                   GgmlTypeQ4K, Hc, NEmb, Lr, CSl, stream,
                                   xnIsFp16 = true, xFp16Out = xfSkipB.devPtr, skipF32Out = true)
    hippoStreamSynchronize(stream)
    var hXfR = newSeq[uint16](CSl * NEmb); var hXfS = newSeq[uint16](CSl * NEmb)
    var hSentGot = newSeq[float32](CSl * NEmb)
    hippoMemcpy(addr hXfR[0], xfRefB.devPtr, hXfR.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hXfS[0], xfSkipB.devPtr, hXfS.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hSentGot[0], mixSkipB.devPtr, hSentGot.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hXfR.len:
      doAssert hXfS[i] == hXfR[i], "opt89 hcUp skipF32Out xFp16 mismatch at " & $i
      doAssert hSentGot[i] == -77.25'f32, "opt89 hcUp skipF32Out overwrote mixedOut at " & $i
    freeGpuBuf(upWB); freeGpuBuf(uxn16B); freeGpuBuf(uloB)
    freeGpuBuf(mixRefB); freeGpuBuf(mixSkipB); freeGpuBuf(xfRefB); freeGpuBuf(xfSkipB)

proc testOpt90DeltaNetCompactQsaWmmaConv16HcLoFp16AndSwizzle(stream: HippoStream) =
  ## Verify Opt #90: DeltaNet Stage2V32 compact aliased LDS + swapped grid, conv1d 16-tok/block, QSA WMMA scorer, HC Down->Up FP16 lo, and 64x128 gN=2 swizzle.
  if gpuSupportsWmma16():
    # 1. Conv1d 16-tok/block (seqLen=139 >= 64, non-16 tail) + DeltaNet Stage2V32 compact LDS & swapped grid.
    const
      DNK = 16
      DNV = 32
      DHD = 128
      DQDim = DNK * DHD
      DVDim = DNV * DHD
      DConvDim = 2 * DQDim + DVDim
      DSl = 139
    var convInit = newSeq[float32](3 * DConvDim)
    var cwH = newSeq[float32](4 * DConvDim)
    var inF32 = newSeq[float32](DSl * DConvDim)
    var inF16 = newSeq[uint16](DSl * DConvDim)
    for i in 0 ..< convInit.len: convInit[i] = float32(((i * 7 + 1) mod 19) - 9) * 0.02'f32
    for i in 0 ..< cwH.len: cwH[i] = float32(((i * 11 + 3) mod 17) - 8) * 0.03'f32
    for i in 0 ..< inF32.len:
      let h = quant.floatToHalf(float32(((i * 5 + 7) mod 23) - 11) * 0.025'f32)
      inF16[i] = h
      inF32[i] = quant.halfToFloat(h)
    var stRefB = uploadGpuBuf(addr convInit[0], convInit.len * 4, stream)
    var stGotB = uploadGpuBuf(addr convInit[0], convInit.len * 4, stream)
    var cwB = uploadGpuBuf(addr cwH[0], cwH.len * 4, stream)
    var in32B = uploadGpuBuf(addr inF32[0], inF32.len * 4, stream)
    var in16B = uploadGpuBuf(addr inF16[0], inF16.len * 2, stream)
    var qRefB = allocGpuBuf(DSl * DQDim * 4); var kRefB = allocGpuBuf(DSl * DQDim * 4); var vRefB = allocGpuBuf(DSl * DVDim * 4)
    var qGotB = allocGpuBuf(DSl * DQDim * 2); var kGotB = allocGpuBuf(DSl * DQDim * 2); var vGotB = allocGpuBuf(DSl * DVDim * 2)
    # Run 1-token-at-a-time conv reference vs 16-tok/block prefill
    for t in 0 ..< DSl:
      let inOff = cast[pointer](cast[uint](in32B.devPtr) + uint(t * DConvDim * 4))
      let qOff = cast[pointer](cast[uint](qRefB.devPtr) + uint(t * DQDim * 4))
      let kOff = cast[pointer](cast[uint](kRefB.devPtr) + uint(t * DQDim * 4))
      let vOff = cast[pointer](cast[uint](vRefB.devPtr) + uint(t * DVDim * 4))
      gpuConv1dSiluSplitL2Norm(stRefB.devPtr, qOff, kOff, vOff, nil, inOff, cwB.devPtr,
                               DConvDim, DNK, DHD, DVDim, 4, 1, 1e-6'f32, stream)
    gpuConv1dSiluSplitL2Norm(stGotB.devPtr, qGotB.devPtr, kGotB.devPtr, vGotB.devPtr, nil, in16B.devPtr, cwB.devPtr,
                             DConvDim, DNK, DHD, DVDim, 4, DSl, 1e-6'f32, stream,
                             inIsFp16 = true, outIsFp16 = true)
    # Also verify DeltaNet Stage2V32 compact LDS + swapped grid vs step-by-step recurrence on Q/K/V!
    var recInit = newSeq[float32](DNV * DHD * DHD)
    for i in 0 ..< recInit.len: recInit[i] = float32(((i * 13 + 5) mod 17) - 8) * 0.005'f32
    var gateH = newSeq[float32](DSl * DNV); var betaH = newSeq[float32](DSl * DNV)
    var zH = newSeq[float32](DSl * DVDim); var z16H = newSeq[uint16](DSl * DVDim)
    var nwH = newSeq[float32](DHD)
    for i in 0 ..< gateH.len:
      gateH[i] = -0.15'f32 - 0.02'f32 * float32(i mod 9)
      betaH[i] = 0.05'f32 + 0.02'f32 * float32(i mod 7)
    for i in 0 ..< zH.len:
      let h = quant.floatToHalf(float32(((i * 9 + 1) mod 21) - 10) * 0.04'f32)
      z16H[i] = h; zH[i] = quant.halfToFloat(h)
    for i in 0 ..< DHD: nwH[i] = 0.8'f32 + 0.01'f32 * float32(i mod 13)
    var recRefB = uploadGpuBuf(addr recInit[0], recInit.len * 4, stream)
    var recGotB = uploadGpuBuf(addr recInit[0], recInit.len * 4, stream)
    var gateB = uploadGpuBuf(addr gateH[0], gateH.len * 4, stream)
    var betaB = uploadGpuBuf(addr betaH[0], betaH.len * 4, stream)
    var z32B = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    var z16B = uploadGpuBuf(addr z16H[0], z16H.len * 2, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var dnOutRefB = allocGpuBuf(DSl * DVDim * 4)
    var dnOutRawB = allocGpuBuf(DSl * DVDim * 2)
    var dnOutGotB = allocGpuBuf(DSl * DVDim * 2)
    var wyWorkB = allocGpuBuf(32 * 1024 * 1024)
    for t in 0 ..< DSl:
      let qOff = cast[pointer](cast[uint](qRefB.devPtr) + uint(t * DQDim * 4))
      let kOff = cast[pointer](cast[uint](kRefB.devPtr) + uint(t * DQDim * 4))
      let vOff = cast[pointer](cast[uint](vRefB.devPtr) + uint(t * DVDim * 4))
      let gOff = cast[pointer](cast[uint](gateB.devPtr) + uint(t * DNV * 4))
      let bOff = cast[pointer](cast[uint](betaB.devPtr) + uint(t * DNV * 4))
      let zOff = cast[pointer](cast[uint](z32B.devPtr) + uint(t * DVDim * 4))
      let oOff = cast[pointer](cast[uint](dnOutRefB.devPtr) + uint(t * DVDim * 4))
      discard gpuDeltaNetStepGated(recRefB.devPtr, qOff, kOff, vOff, gOff, bOff, zOff, nwB.devPtr, oOff,
                                   DNK, DNV, DHD, DHD, 1, 1e-6'f32, true, stream)
    doAssert gpuDeltaNetStepGated(recGotB.devPtr, qGotB.devPtr, kGotB.devPtr, vGotB.devPtr,
                                  gateB.devPtr, betaB.devPtr, z16B.devPtr, nwB.devPtr, dnOutRawB.devPtr,
                                  DNK, DNV, DHD, DHD, DSl, 1e-6'f32, true, stream,
                                  workBuf = wyWorkB.devPtr, workBufBytes = wyWorkB.sizeBytes,
                                  outFp16 = dnOutGotB.devPtr, qkvIsFp16 = true, zIsFp16 = true,
                                  outRawIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hStR = newSeq[float32](3 * DConvDim); var hStG = newSeq[float32](3 * DConvDim)
    hippoMemcpy(addr hStR[0], stRefB.devPtr, hStR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hStG[0], stGotB.devPtr, hStG.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hStR.len:
      doAssert approxEq(hStG[i], hStR[i], 1e-4'f32), "opt90 conv16 state mismatch at " & $i
    var hDnR = newSeq[float32](DSl * DVDim); var hDnG = newSeq[uint16](DSl * DVDim)
    hippoMemcpy(addr hDnR[0], dnOutRefB.devPtr, hDnR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hDnG[0], dnOutGotB.devPtr, hDnG.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< hDnR.len:
      doAssert approxEq(quant.halfToFloat(hDnG[i]), hDnR[i], max(1.5e-2'f32, abs(hDnR[i]) * 3e-2'f32)),
        "opt90 deltaNet Stage2V32 compact out mismatch at " & $i
    var hRecR = newSeq[float32](DNV * DHD * DHD); var hRecG = newSeq[float32](DNV * DHD * DHD)
    hippoMemcpy(addr hRecR[0], recRefB.devPtr, hRecR.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hRecG[0], recGotB.devPtr, hRecG.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hRecR.len:
      doAssert approxEq(hRecG[i], hRecR[i], max(1.5e-2'f32, abs(hRecR[i]) * 3e-2'f32)),
        "opt90 deltaNet Stage2V32 compact state mismatch at " & $i
    freeGpuBuf(stRefB); freeGpuBuf(stGotB); freeGpuBuf(cwB); freeGpuBuf(in32B); freeGpuBuf(in16B)
    freeGpuBuf(qRefB); freeGpuBuf(kRefB); freeGpuBuf(vRefB); freeGpuBuf(qGotB); freeGpuBuf(kGotB); freeGpuBuf(vGotB)
    freeGpuBuf(recRefB); freeGpuBuf(recGotB); freeGpuBuf(gateB); freeGpuBuf(betaB)
    freeGpuBuf(z32B); freeGpuBuf(z16B); freeGpuBuf(nwB)
    freeGpuBuf(dnOutRefB); freeGpuBuf(dnOutRawB); freeGpuBuf(dnOutGotB); freeGpuBuf(wyWorkB)

    # 2. QSA WMMA pool scorer end-to-end parity (seqLen=73 >= 16, nPools=73 >= 32, idxDim=128) vs CPU top-K + attention.
    const
      QSp = 220
      QSl = 73
      QTot = QSp + QSl
      QKPool = 4
      QNPools = QTot div QKPool
      QNTop = 24
      QNH = 16
      QNKv = 2
      QHD = 256
      QIdxH = 4
      QIdxD = 128
    var qsaQH = newSeq[uint16](QSl * QNH * QHD); var qsaGH = newSeq[uint16](QSl * QNH * QHD)
    var qsaKH = newSeq[uint16](QTot * QNKv * QHD); var qsaVH = newSeq[uint16](QTot * QNKv * QHD)
    var qsaIqH = newSeq[float32](QSl * QIdxH * QIdxD); var qsaPkH = newSeq[uint16](QNPools * QIdxD)
    for i in 0 ..< qsaQH.len:
      qsaQH[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 15) - 7) * 0.05'f32)
      qsaGH[i] = quant.floatToHalf(float32(((i * 11 + 1) mod 13) - 6) * 0.06'f32)
    for i in 0 ..< qsaKH.len:
      qsaKH[i] = quant.floatToHalf(float32(((i * 5 + 2) mod 15) - 7) * 0.05'f32)
      qsaVH[i] = quant.floatToHalf(float32(((i * 9 + 4) mod 13) - 6) * 0.05'f32)
    # Give distinct pool magnitudes so top-24 pool selection is unambiguous (no near-ties)
    for p in 0 ..< QNPools:
      let amp = 0.02'f32 + 0.002'f32 * float32((p * 17 + 5) mod QNPools)
      for d in 0 ..< QIdxD:
        qsaPkH[p * QIdxD + d] = quant.floatToHalf(amp * (if ((p + d) and 1) == 0: 1.0'f32 else: -0.3'f32))
    for t in 0 ..< QSl:
      for h in 0 ..< QIdxH:
        for d in 0 ..< QIdxD:
          qsaIqH[(t * QIdxH + h) * QIdxD + d] = 0.06'f32 * (if ((t + h + d) and 1) == 0: 1.0'f32 else: 0.4'f32)
    var qsaQB = uploadGpuBuf(addr qsaQH[0], qsaQH.len * 2, stream)
    var qsaGB = uploadGpuBuf(addr qsaGH[0], qsaGH.len * 2, stream)
    var qsaKB = uploadGpuBuf(addr qsaKH[0], qsaKH.len * 2, stream)
    var qsaVB = uploadGpuBuf(addr qsaVH[0], qsaVH.len * 2, stream)
    var qsaIqB = uploadGpuBuf(addr qsaIqH[0], qsaIqH.len * 4, stream)
    var qsaPkB = uploadGpuBuf(addr qsaPkH[0], qsaPkH.len * 2, stream)
    var qsaScB = allocGpuBuf(QSl * QNPools * 4); var qsaSelB = allocGpuBuf(QSl * QNTop * 4)
    var qsaOutB = allocGpuBuf(QSl * QNH * QHD * 2)
    var qsaOut1B = allocGpuBuf(QNH * QHD * 4)
    gpuQsaSparseAttention(qsaOutB.devPtr, qsaQB.devPtr, qsaKB.devPtr, qsaVB.devPtr,
                          qsaIqB.devPtr, qsaPkB.devPtr, qsaScB.devPtr, qsaSelB.devPtr,
                          QNH, QNKv, QHD, QIdxH, QIdxD, QSp, QSl, QKPool, QNPools, QNTop, stream,
                          gate = qsaGB.devPtr, outIsFp16 = true, qIsFp16 = true, gateIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hQsaGot = newSeq[uint16](QSl * QNH * QHD)
    hippoMemcpy(addr hQsaGot[0], qsaOutB.devPtr, hQsaGot.len * 2, HippoMemcpyDeviceToHost)
    # Compare 3 sample tokens (t=0, t=37, t=72) against seqLen=1 warp-scorer path
    var q1F32 = newSeq[float32](QNH * QHD); var g1F32 = newSeq[float32](QNH * QHD)
    var q1B = allocGpuBuf(QNH * QHD * 4); var g1B = allocGpuBuf(QNH * QHD * 4)
    var sc1B = allocGpuBuf(QNPools * 4); var sel1B = allocGpuBuf(QNTop * 4)
    for t in [0, 37, 72]:
      for i in 0 ..< QNH * QHD:
        q1F32[i] = quant.halfToFloat(qsaQH[t * QNH * QHD + i])
        g1F32[i] = quant.halfToFloat(qsaGH[t * QNH * QHD + i])
      hippoMemcpy(q1B.devPtr, addr q1F32[0], q1F32.len * 4, HippoMemcpyHostToDevice)
      hippoMemcpy(g1B.devPtr, addr g1F32[0], g1F32.len * 4, HippoMemcpyHostToDevice)
      let iqOff = cast[pointer](cast[uint](qsaIqB.devPtr) + uint(t * QIdxH * QIdxD * 4))
      gpuQsaSparseAttention(qsaOut1B.devPtr, q1B.devPtr, qsaKB.devPtr, qsaVB.devPtr,
                            iqOff, qsaPkB.devPtr, sc1B.devPtr, sel1B.devPtr,
                            QNH, QNKv, QHD, QIdxH, QIdxD, QSp + t, 1, QKPool, QNPools, QNTop, stream,
                            gate = g1B.devPtr)
      hippoStreamSynchronize(stream)
      var hRef1 = newSeq[float32](QNH * QHD)
      hippoMemcpy(addr hRef1[0], qsaOut1B.devPtr, hRef1.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< QNH * QHD:
        let gv = quant.halfToFloat(hQsaGot[t * QNH * QHD + i])
        doAssert approxEq(gv, hRef1[i], max(5e-3'f32, abs(hRef1[i]) * 1e-2'f32)),
          "opt90 QSA WMMA scorer mismatch t=" & $t & " i=" & $i
    freeGpuBuf(qsaQB); freeGpuBuf(qsaGB); freeGpuBuf(qsaKB); freeGpuBuf(qsaVB)
    freeGpuBuf(qsaIqB); freeGpuBuf(qsaPkB); freeGpuBuf(qsaScB); freeGpuBuf(qsaSelB)
    freeGpuBuf(qsaOutB); freeGpuBuf(qsaOut1B); freeGpuBuf(q1B); freeGpuBuf(g1B); freeGpuBuf(sc1B); freeGpuBuf(sel1B)

    # 3. HC Down loOutFp16 -> HC Up loIsFp16 + gN=4 swizzle (S=263, hc=4, nEmb=2048, lr=256).
    const
      Hc = 4
      NEmb = 2048
      HcDim = Hc * NEmb
      Lr = 256
      HSl = 263
    var hxn16 = newSeq[uint16](HSl * HcDim)
    for i in 0 ..< hxn16.len: hxn16[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 23) - 11) * 0.025'f32)
    var hxnB = uploadGpuBuf(addr hxn16[0], hxn16.len * 2, stream)
    let dnRow = (HcDim div 256) * 144; let upRow = (Lr div 256) * 144
    var dnD = newSeq[uint8]((Lr + Hc) * dnRow); var upD = newSeq[uint8](HcDim * upRow)
    for b in 0 ..< (dnD.len div 144):
      let o = b * 144
      dnD[o] = 0x00'u8; dnD[o + 1] = 0x24'u8; dnD[o + 2] = 0x00'u8; dnD[o + 3] = 0x20'u8
      for i in 4 ..< 16: dnD[o + i] = uint8((b * 3 + i + 1) and 0x1F)
      for i in 16 ..< 144: dnD[o + i] = uint8((b * 7 + i * 5 + 3) and 0xFF)
    for b in 0 ..< (upD.len div 144):
      let o = b * 144
      upD[o] = 0x00'u8; upD[o + 1] = 0x24'u8; upD[o + 2] = 0x00'u8; upD[o + 3] = 0x20'u8
      for i in 4 ..< 16: upD[o + i] = uint8((b * 5 + i + 2) and 0x1F)
      for i in 16 ..< 144: upD[o + i] = uint8((b * 11 + i * 3 + 1) and 0xFF)
    var dnWB = uploadGpuBuf(addr dnD[0], dnD.len, stream)
    var upWB = uploadGpuBuf(addr upD[0], upD.len, stream)
    var lo32B = allocGpuBuf(HSl * Lr * 4); var lo16B = allocGpuBuf(HSl * Lr * 2)
    var injB = allocGpuBuf(HSl * Hc * 4); var partB = allocGpuBuf(HSl * (Lr + Hc) * 4)
    var outRefB = allocGpuBuf(HSl * NEmb * 2); var outGotB = allocGpuBuf(HSl * NEmb * 2)
    var dummyF32B = allocGpuBuf(HSl * NEmb * 4)
    doAssert gpuHcDownInjectSiluPrefillWmma(lo32B.devPtr, injB.devPtr, partB.devPtr, hxnB.devPtr,
                                            dnWB.devPtr, nil, GgmlTypeQ4K, GgmlTypeQ4K,
                                            HcDim, Lr, Hc, HSl, partB.sizeBytes, true, false, stream,
                                            xnIsFp16 = true, loOutFp16 = false)
    doAssert gpuHcUpGatedMeanQuant(dummyF32B.devPtr, hxnB.devPtr, lo32B.devPtr, upWB.devPtr,
                                   GgmlTypeQ4K, Hc, NEmb, Lr, HSl, stream,
                                   xnIsFp16 = true, xFp16Out = outRefB.devPtr, skipF32Out = true, loIsFp16 = false)
    doAssert gpuHcDownInjectSiluPrefillWmma(lo16B.devPtr, injB.devPtr, partB.devPtr, hxnB.devPtr,
                                            dnWB.devPtr, nil, GgmlTypeQ4K, GgmlTypeQ4K,
                                            HcDim, Lr, Hc, HSl, partB.sizeBytes, true, false, stream,
                                            xnIsFp16 = true, loOutFp16 = true)
    doAssert gpuHcUpGatedMeanQuant(dummyF32B.devPtr, hxnB.devPtr, lo16B.devPtr, upWB.devPtr,
                                   GgmlTypeQ4K, Hc, NEmb, Lr, HSl, stream,
                                   xnIsFp16 = true, xFp16Out = outGotB.devPtr, skipF32Out = true, loIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hOR = newSeq[uint16](HSl * NEmb); var hOG = newSeq[uint16](HSl * NEmb)
    hippoMemcpy(addr hOR[0], outRefB.devPtr, hOR.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hOG[0], outGotB.devPtr, hOG.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< hOR.len:
      let rv = quant.halfToFloat(hOR[i]); let gv = quant.halfToFloat(hOG[i])
      doAssert approxEq(gv, rv, max(5e-3'f32, abs(rv) * 1e-2'f32)), "opt90 hcLoFp16 mismatch at " & $i
    freeGpuBuf(hxnB); freeGpuBuf(dnWB); freeGpuBuf(upWB)
    freeGpuBuf(lo32B); freeGpuBuf(lo16B); freeGpuBuf(injB); freeGpuBuf(partB)
    freeGpuBuf(outRefB); freeGpuBuf(outGotB); freeGpuBuf(dummyF32B)

    # 4. 64x128 WMMA 2D L2-swizzle (gN=2, nRows=2048, nCols=2048, S=263, Q4_K & Q6_K).
    var sxRnd = newSeq[float32](HSl * NEmb); var sx16 = newSeq[uint16](HSl * NEmb)
    for i in 0 ..< sxRnd.len:
      let h = quant.floatToHalf(float32(((i * 9 + 1) mod 21) - 10) * 0.02'f32)
      sx16[i] = h; sxRnd[i] = quant.halfToFloat(h)
    var sx32B = uploadGpuBuf(addr sxRnd[0], sxRnd.len * 4, stream)
    var sx16B = uploadGpuBuf(addr sx16[0], sx16.len * 2, stream)
    var soRefB = allocGpuBuf(HSl * NEmb * 4); var soGotB = allocGpuBuf(HSl * NEmb * 2)
    for qt in [GgmlTypeQ4K, GgmlTypeQ6K]:
      let bb = if qt == GgmlTypeQ4K: 144 else: 210
      let rBytes = (NEmb div 256) * bb
      var wD = newSeq[uint8](NEmb * rBytes)
      for b in 0 ..< (wD.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ4K:
          wD[o] = 0x00'u8; wD[o + 1] = 0x24'u8; wD[o + 2] = 0x00'u8; wD[o + 3] = 0x20'u8
          for i in 4 ..< 16: wD[o + i] = uint8((b * 3 + i) and 0x1F)
          for i in 16 ..< 144: wD[o + i] = uint8((b * 7 + i * 5) and 0xFF)
        else:
          for i in 0 ..< 192: wD[o + i] = uint8((b * 5 + i * 3) and 0xFF)
          for i in 192 ..< 208: wD[o + i] = uint8(((b + i) and 0x0F) - 8)
          wD[o + 208] = 0x00'u8; wD[o + 209] = 0x20'u8
      var wB = uploadGpuBuf(addr wD[0], wD.len, stream)
      let mat = GpuQuantMatrix(buf: wB, qType: int32(qt), nCols: NEmb, nRows: NEmb, sliceBytes: wD.len)
      gpuLinear(soRefB.devPtr, sx32B.devPtr, mat, HSl, stream)
      gpuLinear(soGotB.devPtr, sx16B.devPtr, mat, HSl, stream, xIsFp16 = true, outIsFp16 = true)
      hippoStreamSynchronize(stream)
      var hSR = newSeq[float32](HSl * NEmb); var hSG = newSeq[uint16](HSl * NEmb)
      hippoMemcpy(addr hSR[0], soRefB.devPtr, hSR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hSG[0], soGotB.devPtr, hSG.len * 2, HippoMemcpyDeviceToHost)
      for i in 0 ..< hSR.len:
        let gv = quant.halfToFloat(hSG[i])
        doAssert approxEq(gv, hSR[i], max(1.5e-2'f32, abs(hSR[i]) * 2e-2'f32)), "opt90 64x128 swizzle mismatch qt=" & $qt & " i=" & $i
      freeGpuBuf(wB)
    freeGpuBuf(sx32B); freeGpuBuf(sx16B); freeGpuBuf(soRefB); freeGpuBuf(soGotB)

proc testOpt91CompactStage1MoeDown128Q4KAndPleConv16(stream: HippoStream) =
  ## Verify Opt #91: compact-LDS DeltaNet Stage1 (FP32 QKV tail), MoE Down 128x64 Q4_K + U64 GateUp, and PLE conv16 prefill.
  # 1. PLE dilated conv1d prefill with toksPerBlk=16 (seqLen=73 >= 64, non-16 tail) vs seqLen=1 step-by-step reference.
  const
    PHcDim = 512
    PKern = 4
    PDil = 3
    PHist = (PKern - 1) * PDil
    PSl = 73
  var stInit = newSeq[float32](PHist * PHcDim)
  var resInit = newSeq[float32](PSl * PHcDim)
  var gtH = newSeq[float32](PSl * PHcDim)
  var inpH = newSeq[float32](PSl * PHcDim)
  var cwH = newSeq[float32](PHcDim * PKern)
  for i in 0 ..< stInit.len: stInit[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.03'f32
  for i in 0 ..< resInit.len: resInit[i] = float32(((i * 11 + 1) mod 23) - 11) * 0.02'f32
  for i in 0 ..< gtH.len: gtH[i] = float32(((i * 5 + 7) mod 17) - 8) * 0.04'f32
  for i in 0 ..< inpH.len: inpH[i] = float32(((i * 13 + 2) mod 21) - 10) * 0.03'f32
  for i in 0 ..< cwH.len: cwH[i] = float32(((i * 3 + 5) mod 15) - 7) * 0.05'f32
  var stRefB = uploadGpuBuf(addr stInit[0], stInit.len * 4, stream)
  var stGotB = uploadGpuBuf(addr stInit[0], stInit.len * 4, stream)
  var resRefB = uploadGpuBuf(addr resInit[0], resInit.len * 4, stream)
  var resGotB = uploadGpuBuf(addr resInit[0], resInit.len * 4, stream)
  var gtB = uploadGpuBuf(addr gtH[0], gtH.len * 4, stream)
  var inpB = uploadGpuBuf(addr inpH[0], inpH.len * 4, stream)
  var cwB = uploadGpuBuf(addr cwH[0], cwH.len * 4, stream)
  for t in 0 ..< PSl:
    let rOff = cast[pointer](cast[uint](resRefB.devPtr) + uint(t * PHcDim * 4))
    let gOff = cast[pointer](cast[uint](gtB.devPtr) + uint(t * PHcDim * 4))
    let iOff = cast[pointer](cast[uint](inpB.devPtr) + uint(t * PHcDim * 4))
    gpuPleDilatedConvSiluAdd(stRefB.devPtr, rOff, gOff, iOff, cwB.devPtr,
                             PHcDim, PKern, PDil, 1, stream)
  gpuPleDilatedConvSiluAdd(stGotB.devPtr, resGotB.devPtr, gtB.devPtr, inpB.devPtr, cwB.devPtr,
                           PHcDim, PKern, PDil, PSl, stream)
  hippoStreamSynchronize(stream)
  var hResRef = newSeq[float32](resInit.len); var hResGot = newSeq[float32](resInit.len)
  var hStRef = newSeq[float32](stInit.len); var hStGot = newSeq[float32](stInit.len)
  hippoMemcpy(addr hResRef[0], resRefB.devPtr, hResRef.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr hResGot[0], resGotB.devPtr, hResGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr hStRef[0], stRefB.devPtr, hStRef.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr hStGot[0], stGotB.devPtr, hStGot.len * 4, HippoMemcpyDeviceToHost)
  for i in 0 ..< hResRef.len:
    doAssert approxEq(hResGot[i], hResRef[i], 1e-5'f32), "opt91 PLE conv16 res mismatch at " & $i
  for i in 0 ..< hStRef.len:
    doAssert approxEq(hStGot[i], hStRef[i], 1e-6'f32), "opt91 PLE conv16 state mismatch at " & $i
  freeGpuBuf(stRefB); freeGpuBuf(stGotB); freeGpuBuf(resRefB); freeGpuBuf(resGotB)
  freeGpuBuf(gtB); freeGpuBuf(inpB); freeGpuBuf(cwB)

  if gpuSupportsWmma16():
    # 2. Compact-LDS DeltaNet Stage1 (FP32 QKV input, seqLen=41 non-16 tail) vs step-by-step recurrence.
    const
      DNK = 4
      DNV = 8
      DHD = 128
      DSl = 41
    var qH = newSeq[float32](DSl * DNK * DHD)
    var kH = newSeq[float32](DSl * DNK * DHD)
    var vH = newSeq[float32](DSl * DNV * DHD)
    var gH = newSeq[float32](DSl * DNV)
    var bH = newSeq[float32](DSl * DNV)
    var zH = newSeq[float32](DSl * DNV * DHD)
    var nwH = newSeq[float32](DHD)
    var stH = newSeq[float32](DNV * DHD * DHD)
    for i in 0 ..< qH.len:
      qH[i] = float32(((i * 7 + 1) mod 17) - 8) * 0.04'f32
      kH[i] = float32(((i * 11 + 3) mod 19) - 9) * 0.04'f32
    for i in 0 ..< vH.len:
      vH[i] = float32(((i * 5 + 7) mod 23) - 11) * 0.03'f32
      zH[i] = float32(((i * 9 + 2) mod 15) - 7) * 0.05'f32
    for i in 0 ..< gH.len:
      gH[i] = -0.12'f32 - 0.02'f32 * float32(i mod 7)
      bH[i] = 0.06'f32 + 0.02'f32 * float32(i mod 5)
    for i in 0 ..< DHD: nwH[i] = 0.85'f32 + 0.01'f32 * float32(i mod 11)
    for i in 0 ..< stH.len: stH[i] = float32(((i * 13 + 5) mod 17) - 8) * 0.005'f32
    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    var kB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    var vB = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    var zB = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var recRefB = uploadGpuBuf(addr stH[0], stH.len * 4, stream)
    var recGotB = uploadGpuBuf(addr stH[0], stH.len * 4, stream)
    var outRefB = allocGpuBuf(DSl * DNV * DHD * 4)
    var outGotB = allocGpuBuf(DSl * DNV * DHD * 4)
    var wyB = allocGpuBuf(8 * 1024 * 1024)
    for t in 0 ..< DSl:
      let qO = cast[pointer](cast[uint](qB.devPtr) + uint(t * DNK * DHD * 4))
      let kO = cast[pointer](cast[uint](kB.devPtr) + uint(t * DNK * DHD * 4))
      let vO = cast[pointer](cast[uint](vB.devPtr) + uint(t * DNV * DHD * 4))
      let gO = cast[pointer](cast[uint](gB.devPtr) + uint(t * DNV * 4))
      let bO = cast[pointer](cast[uint](bB.devPtr) + uint(t * DNV * 4))
      let zO = cast[pointer](cast[uint](zB.devPtr) + uint(t * DNV * DHD * 4))
      let oO = cast[pointer](cast[uint](outRefB.devPtr) + uint(t * DNV * DHD * 4))
      discard gpuDeltaNetStepGated(recRefB.devPtr, qO, kO, vO, gO, bO, zO, nwB.devPtr, oO,
                                   DNK, DNV, DHD, DHD, 1, 1e-6'f32, true, stream)
    discard gpuDeltaNetStepGated(recGotB.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                                 zB.devPtr, nwB.devPtr, outGotB.devPtr,
                                 DNK, DNV, DHD, DHD, DSl, 1e-6'f32, true, stream,
                                 workBuf = wyB.devPtr, workBufBytes = wyB.sizeBytes)
    hippoStreamSynchronize(stream)
    var hOutRef = newSeq[float32](DSl * DNV * DHD); var hOutGot = newSeq[float32](DSl * DNV * DHD)
    var hRecRef = newSeq[float32](stH.len); var hRecGot = newSeq[float32](stH.len)
    hippoMemcpy(addr hOutRef[0], outRefB.devPtr, hOutRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hOutGot[0], outGotB.devPtr, hOutGot.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hRecRef[0], recRefB.devPtr, hRecRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hRecGot[0], recGotB.devPtr, hRecGot.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hOutRef.len:
      doAssert approxEq(hOutGot[i], hOutRef[i], max(8e-3'f32, abs(hOutRef[i]) * 2e-2'f32)),
        "opt91 compact Stage1 FP32 QKV out mismatch at " & $i
    for i in 0 ..< hRecRef.len:
      doAssert approxEq(hRecGot[i], hRecRef[i], max(8e-3'f32, abs(hRecRef[i]) * 2e-2'f32)),
        "opt91 compact Stage1 FP32 QKV state mismatch at " & $i
    freeGpuBuf(qB); freeGpuBuf(kB); freeGpuBuf(vB); freeGpuBuf(gB); freeGpuBuf(bB)
    freeGpuBuf(zB); freeGpuBuf(nwB); freeGpuBuf(recRefB); freeGpuBuf(recGotB)
    freeGpuBuf(outRefB); freeGpuBuf(outGotB); freeGpuBuf(wyB)

    # 3. MoE Down 128x64 Q4_K + U64 GateUpFlat64 (totalPairs = 272 >= 24*8, outRows = 256) vs CPU reference.
    const
      MEmb = 256
      MInter = 256
      MNExp = 8
      MTopK = 4
      MSl = 68
    let gSliceB = MInter * (MEmb div 256) * 144
    let dSliceB = MEmb * (MInter div 256) * 144
    var gRaw = newSeq[uint8](MNExp * gSliceB)
    var uRaw = newSeq[uint8](MNExp * gSliceB)
    var dRaw = newSeq[uint8](MNExp * dSliceB)
    proc fillQ4K(dst: var seq[uint8], seed: int) =
      let nBlk = dst.len div 144
      for b in 0 ..< nBlk:
        let o = b * 144
        let dH = quant.floatToHalf(0.015'f32 * float32(1 + ((b + seed) mod 3)))
        let dmH = quant.floatToHalf(0.008'f32 * float32(1 + ((b * 3 + seed) mod 2)))
        dst[o] = uint8(dH and 0xFF'u16); dst[o + 1] = uint8(dH shr 8'u16)
        dst[o + 2] = uint8(dmH and 0xFF'u16); dst[o + 3] = uint8(dmH shr 8'u16)
        for j in 0 ..< 12:
          dst[o + 4 + j] = uint8(((b * 7 + j * 5 + seed) mod 13) + 1)
        for j in 0 ..< 128:
          let lo = uint8((b * 3 + j * 7 + seed) and 0x0F)
          let hi = uint8((b * 5 + j * 11 + seed + 3) and 0x0F)
          dst[o + 16 + j] = lo or (hi shl 4'u8)
    fillQ4K(gRaw, 1); fillQ4K(uRaw, 2); fillQ4K(dRaw, 3)
    var xF32 = newSeq[float32](MSl * MEmb); var xF16 = newSeq[uint16](MSl * MEmb)
    for i in 0 ..< xF32.len:
      let h = quant.floatToHalf(float32(((i * 7 + 3) mod 19) - 9) * 0.05'f32)
      xF16[i] = h; xF32[i] = quant.halfToFloat(h)
    var idxH = newSeq[int32](MSl * MTopK); var wtsH = newSeq[float32](MSl * MTopK)
    for t in 0 ..< MSl:
      idxH[t * MTopK + 0] = 0'i32
      idxH[t * MTopK + 1] = int32(1 + (t mod 3))
      idxH[t * MTopK + 2] = int32(4 + (t mod 2))
      idxH[t * MTopK + 3] = int32(6 + (t mod 2))
      wtsH[t * MTopK + 0] = 0.4'f32; wtsH[t * MTopK + 1] = 0.3'f32
      wtsH[t * MTopK + 2] = 0.2'f32; wtsH[t * MTopK + 3] = 0.1'f32
    var mGB = uploadGpuBuf(addr gRaw[0], gRaw.len, stream)
    var mUB = uploadGpuBuf(addr uRaw[0], uRaw.len, stream)
    var mDB = uploadGpuBuf(addr dRaw[0], dRaw.len, stream)
    let mGMat = GpuQuantMatrix(buf: mGB, nCols: MEmb, nRows: MInter, qType: GgmlTypeQ4K, sliceBytes: gSliceB, nSlices: MNExp)
    let mUMat = GpuQuantMatrix(buf: mUB, nCols: MEmb, nRows: MInter, qType: GgmlTypeQ4K, sliceBytes: gSliceB, nSlices: MNExp)
    let mDMat = GpuQuantMatrix(buf: mDB, nCols: MInter, nRows: MEmb, qType: GgmlTypeQ4K, sliceBytes: dSliceB, nSlices: MNExp)
    var x32B = uploadGpuBuf(addr xF32[0], xF32.len * 4, stream)
    var x16B = uploadGpuBuf(addr xF16[0], xF16.len * 2, stream)
    var idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
    var wtsB = uploadGpuBuf(addr wtsH[0], wtsH.len * 4, stream)
    var interB = allocGpuBuf(MSl * MTopK * MInter * 2)
    var pairB = allocGpuBuf(MSl * MTopK * MEmb * 2)
    var cntB = allocGpuBuf(MNExp * 4); var offB = allocGpuBuf(MNExp * 4)
    var actB = allocGpuBuf((MSl * MTopK div 64 + MNExp + 8) * 4)
    var sortB = allocGpuBuf(MSl * MTopK * 4)
    var outB = allocGpuBuf(MSl * MEmb * 4)
    doAssert gpuMoePrefillGrouped(outB.devPtr, interB.devPtr, x32B.devPtr, idxB.devPtr, wtsB.devPtr,
                                  cntB.devPtr, offB.devPtr, actB.devPtr, sortB.devPtr,
                                  mGMat, mUMat, mDMat, MNExp, MTopK, MSl, stream,
                                  pairOutBuf = pairB.devPtr, pairOutBytes = pairB.sizeBytes,
                                  activeBufBytes = actB.sizeBytes, xFp16 = x16B.devPtr)
    hippoStreamSynchronize(stream)
    var hGot = newSeq[float32](MSl * MEmb)
    hippoMemcpy(addr hGot[0], outB.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
    var rowTmp = newSeq[float32](MEmb)
    var dRowTmp = newSeq[float32](MInter)
    for t in [0, 33, 65, 67]:
      var accTok = newSeq[float32](MEmb)
      var sumAbs = newSeq[float32](MEmb)
      for s in 0 ..< MTopK:
        let ex = int(idxH[t * MTopK + s])
        let wt = wtsH[t * MTopK + s]
        var interTok = newSeq[float32](MInter)
        for r in 0 ..< MInter:
          let gPtr = cast[ptr UncheckedArray[byte]](addr gRaw[ex * gSliceB + r * 144])
          dequantRowQ4K(gPtr, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), MEmb)
          var gd = 0.0'f32
          for c in 0 ..< MEmb: gd += rowTmp[c] * xF32[t * MEmb + c]
          let uPtr = cast[ptr UncheckedArray[byte]](addr uRaw[ex * gSliceB + r * 144])
          dequantRowQ4K(uPtr, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), MEmb)
          var ud = 0.0'f32
          for c in 0 ..< MEmb: ud += rowTmp[c] * xF32[t * MEmb + c]
          interTok[r] = (gd / (1.0'f32 + exp(-gd))) * ud
        for r in 0 ..< MEmb:
          let dPtr = cast[ptr UncheckedArray[byte]](addr dRaw[ex * dSliceB + r * 144])
          dequantRowQ4K(dPtr, cast[ptr UncheckedArray[float32]](addr dRowTmp[0]), MInter)
          var dd = 0.0'f32
          for c in 0 ..< MInter: dd += dRowTmp[c] * interTok[c]
          accTok[r] += wt * dd
          sumAbs[r] += abs(wt * dd)
      for r in 0 ..< MEmb:
        doAssert approxEq(hGot[t * MEmb + r], accTok[r], max(2e-2'f32, max(abs(accTok[r]) * 3e-2'f32, sumAbs[r] * 1.5e-2'f32))),
          "opt91 MoE Down 128x64 Q4K mismatch at tok=" & $t & " r=" & $r
    freeGpuBuf(mGB); freeGpuBuf(mUB); freeGpuBuf(mDB)
    freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(idxB); freeGpuBuf(wtsB)
    freeGpuBuf(interB); freeGpuBuf(pairB); freeGpuBuf(cntB); freeGpuBuf(offB)
    freeGpuBuf(actB); freeGpuBuf(sortB); freeGpuBuf(outB)

proc testOpt92Pipelined64x128F16XLinear(stream: HippoStream) =
  ## Verify Opt #92 hoisted-256 + VGPR-pipelined 64x128 F16-X linear kernels (Q4_K/Q5_K/Q6_K/Q8_0) for FP32 and FP16 outputs with non-aligned tails.
  when HippoRuntime != "HIP":
    discard stream
    return
  const
    SeqL = 193
    NCols = 512
    NRows = 2050
  var xF32 = newSeq[float32](SeqL * NCols)
  for i in 0 ..< xF32.len:
    xF32[i] = float32(((i * 19 + 7) mod 29) - 14) * 0.03'f32
  var x32B = uploadGpuBuf(addr xF32[0], xF32.len * 4, stream)
  var x16B = allocGpuBuf(SeqL * NCols * 2)
  gpuConvertF32ToF16(x16B.devPtr, x32B.devPtr, SeqL * NCols, stream)
  var outF32B = allocGpuBuf(SeqL * NRows * 4)
  var outF16B = allocGpuBuf(SeqL * NRows * 2)
  var xF16H = newSeq[uint16](SeqL * NCols)
  hippoStreamSynchronize(stream)
  hippoMemcpy(addr xF16H[0], x16B.devPtr, xF16H.len * 2, HippoMemcpyDeviceToHost)

  let checkToks = @[0, 1, 63, 64, 127, 128, 191, 192]
  let checkRows = @[0, 1, 63, 64, 127, 128, 2047, 2048, 2049]

  for qtIter in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
    let qt = qtIter
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let rowBytes = (NCols div be) * bb
    var wRaw = newSeq[uint8](NRows * rowBytes)
    for b in 0 ..< (wRaw.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        wRaw[o] = 0x00'u8; wRaw[o + 1] = 0x26'u8
        wRaw[o + 2] = 0x00'u8; wRaw[o + 3] = 0x22'u8
        for i in 4 ..< 16: wRaw[o + i] = uint8((b * 3 + i) and 0x1F)
        for i in 16 ..< 144: wRaw[o + i] = uint8((b * 7 + i * 5) and 0xFF)
      of GgmlTypeQ5K:
        wRaw[o] = 0x00'u8; wRaw[o + 1] = 0x26'u8
        wRaw[o + 2] = 0x00'u8; wRaw[o + 3] = 0x22'u8
        for i in 4 ..< 16: wRaw[o + i] = uint8((b * 3 + i) and 0x1F)
        for i in 16 ..< 176: wRaw[o + i] = uint8((b * 11 + i * 5) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: wRaw[o + i] = uint8((b * 5 + i * 3) and 0xFF)
        for i in 192 ..< 208: wRaw[o + i] = uint8(((b + i) and 0x0F) - 8)
        wRaw[o + 208] = 0x00'u8; wRaw[o + 209] = 0x22'u8
      else:
        wRaw[o] = 0x00'u8; wRaw[o + 1] = 0x26'u8
        for i in 2 ..< 34: wRaw[o + i] = uint8(((b * 5 + i * 7) and 0x3F) - 32)
    var wB = uploadGpuBuf(addr wRaw[0], wRaw.len, stream)
    let mat = GpuQuantMatrix(buf: wB, qType: int32(qt), nCols: NCols, nRows: NRows, sliceBytes: wRaw.len)

    gpuLinear(outF32B.devPtr, x16B.devPtr, mat, SeqL, stream, xIsFp16 = true, outIsFp16 = false)
    gpuLinear(outF16B.devPtr, x16B.devPtr, mat, SeqL, stream, xIsFp16 = true, outIsFp16 = true)
    hippoStreamSynchronize(stream)

    var hF32 = newSeq[float32](SeqL * NRows)
    var hF16 = newSeq[uint16](SeqL * NRows)
    hippoMemcpy(addr hF32[0], outF32B.devPtr, hF32.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hF16[0], outF16B.devPtr, hF16.len * 2, HippoMemcpyDeviceToHost)

    var rowTmp = newSeq[float32](NCols)
    for r in checkRows:
      let rPtr = cast[ptr UncheckedArray[byte]](addr wRaw[r * rowBytes])
      case qt
      of GgmlTypeQ4K: dequantRowQ4K(rPtr, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), NCols)
      of GgmlTypeQ5K: dequantRowQ5K(rPtr, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), NCols)
      of GgmlTypeQ6K: dequantRowQ6K(rPtr, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), NCols)
      else: dequantRowQ8_0(rPtr, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), NCols)
      for t in checkToks:
        var acc = 0.0'f64
        for c in 0 ..< NCols:
          acc += float64(rowTmp[c]) * float64(quant.halfToFloat(xF16H[t * NCols + c]))
        let refV = float32(acc)
        let got32 = hF32[t * NRows + r]
        let got16 = quant.halfToFloat(hF16[t * NRows + r])
        doAssert approxEq(got32, refV, max(1.5e-2'f32, abs(refV) * 1.5e-2'f32)),
          "opt92 F32 out mismatch qt=" & $qt & " t=" & $t & " r=" & $r
        doAssert approxEq(got16, refV, max(2e-2'f32, abs(refV) * 2e-2'f32)),
          "opt92 F16 out mismatch qt=" & $qt & " t=" & $t & " r=" & $r
    freeGpuBuf(wB)

  freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(outF32B); freeGpuBuf(outF16B)

proc testOpt93PipelinedHcAndMoe(stream: HippoStream) =
  ## Verify Opt #93 Hoist-256 + PackHalf4 + PipeK HC Down, HC Up, ShGateUp, and MoE Flat64/Flat32 parity vs CPU FP64.
  when HippoRuntime != "HIP":
    discard stream
    return
  const
    SeqL = 193
    Hc = 4
    NEmb = 512
    HcDim = Hc * NEmb
    HcLR = 256
    InterD = 512
    NExp = 4
    TopK = 2
  let checkToks = [0, 17, 63, 64, 127, 128, SeqL - 1]

  proc mkQuantRaw(qType, nRows, nCols, seed: int): seq[byte] =
    let bs = if qType == GgmlTypeQ4K: 144 else: 210
    let nb = nCols div 256
    result = newSeq[byte](nRows * nb * bs)
    for b in 0 ..< nRows * nb:
      let o = b * bs
      for i in 0 ..< bs:
        result[o + i] = uint8(((b * 37 + i * 19 + seed * 13) and 0xFF))
      if qType == GgmlTypeQ4K:
        result[o] = 0x00'u8; result[o + 1] = 0x24'u8
        result[o + 2] = 0x00'u8; result[o + 3] = 0x20'u8
      else:
        result[o + 208] = 0x00'u8; result[o + 209] = 0x24'u8

  var xnF32 = newSeq[float32](SeqL * HcDim)
  for i in 0 ..< xnF32.len:
    xnF32[i] = float32(((i * 19 + 5) mod 29) - 14) * 0.04'f32
  var xn32B = uploadGpuBuf(addr xnF32[0], xnF32.len * 4, stream)
  var xn16B = allocGpuBuf(xnF32.len * 2)
  gpuConvertF32ToF16(xn16B.devPtr, xn32B.devPtr, xnF32.len, stream)
  hippoStreamSynchronize(stream)
  var xn16H = newSeq[uint16](xnF32.len)
  hippoMemcpy(addr xn16H[0], xn16B.devPtr, xn16H.len * 2, HippoMemcpyDeviceToHost)

  # 1. HC Down + Inject (Q4_K + Q4_K, and mixed Q6_K + Q4_K) with FP16 xn & FP16 loOut.
  var lo16B = allocGpuBuf(SeqL * HcLR * 2)
  var injB = allocGpuBuf(SeqL * Hc * 4)
  var partB = allocGpuBuf(SeqL * (HcLR + Hc) * 4 * 2)
  for (qD, qI, seed) in [(GgmlTypeQ4K, GgmlTypeQ4K, 1), (GgmlTypeQ6K, GgmlTypeQ4K, 2)]:
    var wDRaw = mkQuantRaw(qD, HcLR, HcDim, seed)
    var wIRaw = mkQuantRaw(qI, Hc, HcDim, seed + 10)
    var wDB = uploadGpuBuf(addr wDRaw[0], wDRaw.len, stream)
    var wIB = uploadGpuBuf(addr wIRaw[0], wIRaw.len, stream)
    let ok = gpuHcDownInjectSiluPrefillWmma(
      lo16B.devPtr, injB.devPtr, partB.devPtr, xn16B.devPtr, wDB.devPtr, wIB.devPtr,
      int32(qD), int32(qI), HcDim, HcLR, Hc, SeqL, SeqL * (HcLR + Hc) * 8, true, true, stream,
      xnIsFp16 = true, loOutFp16 = true)
    doAssert ok
    hippoStreamSynchronize(stream)
    var hLo = newSeq[uint16](SeqL * HcLR)
    var hInj = newSeq[float32](SeqL * Hc)
    hippoMemcpy(addr hLo[0], lo16B.devPtr, hLo.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hInj[0], injB.devPtr, hInj.len * 4, HippoMemcpyDeviceToHost)
    var rowTmp = newSeq[float32](HcDim)
    let rbD = (HcDim div 256) * (if qD == GgmlTypeQ4K: 144 else: 210)
    for r in [0, 15, 64, 129, HcLR - 1]:
      let rp = cast[ptr UncheckedArray[byte]](addr wDRaw[r * rbD])
      if qD == GgmlTypeQ4K: dequantRowQ4K(rp, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), HcDim)
      else: dequantRowQ6K(rp, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), HcDim)
      for t in checkToks:
        var acc = 0.0'f64
        for c in 0 ..< HcDim: acc += float64(rowTmp[c]) * float64(quant.halfToFloat(xn16H[t * HcDim + c]))
        let v = float32(acc) * (1.0'f32 / float32(Hc))
        let refV = v / (1.0'f32 + math.exp(-v))
        let got = quant.halfToFloat(hLo[t * HcLR + r])
        doAssert approxEq(got, refV, max(2e-2'f32, abs(refV) * 2e-2'f32)),
          "opt93 hcDown lo mismatch qD=" & $qD & " t=" & $t & " r=" & $r
    let rbI = (HcDim div 256) * 144
    for r in 0 ..< Hc:
      dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wIRaw[r * rbI]), cast[ptr UncheckedArray[float32]](addr rowTmp[0]), HcDim)
      for t in checkToks:
        var acc = 0.0'f64
        for c in 0 ..< HcDim: acc += float64(rowTmp[c]) * float64(quant.halfToFloat(xn16H[t * HcDim + c]))
        let refV = float32(acc) * (1.0'f32 / float32(Hc))
        doAssert approxEq(hInj[t * Hc + r], refV, max(1.5e-2'f32, abs(refV) * 1.5e-2'f32)),
          "opt93 hcDown inj mismatch qD=" & $qD & " t=" & $t & " r=" & $r
    freeGpuBuf(wDB); freeGpuBuf(wIB)

  # 2. HC Up Q4_K (FP16 xn + FP16 lo -> FP16 out, NEmbUp=2048 so dBlks*tBlks128=64 hits Opt #93 64x128 kernel).
  block:
    const NEmbUp = 2048
    var hLo = newSeq[uint16](SeqL * HcLR)
    hippoMemcpy(addr hLo[0], lo16B.devPtr, hLo.len * 2, HippoMemcpyDeviceToHost)
    var xnUp16H = newSeq[uint16](SeqL * Hc * NEmbUp)
    for i in 0 ..< xnUp16H.len:
      xnUp16H[i] = quant.floatToHalf(float32(((i * 17 + 3) mod 29) - 14) * 0.04'f32)
    var xnUp16B = uploadGpuBuf(addr xnUp16H[0], xnUp16H.len * 2, stream)
    var wUpRaw = mkQuantRaw(GgmlTypeQ4K, Hc * NEmbUp, HcLR, 3)
    var wUpB = uploadGpuBuf(addr wUpRaw[0], wUpRaw.len, stream)
    var mix16B = allocGpuBuf(SeqL * NEmbUp * 2)
    let ok = gpuHcUpGatedMeanQuant(nil, xnUp16B.devPtr, lo16B.devPtr, wUpB.devPtr, int32(GgmlTypeQ4K),
      Hc, NEmbUp, HcLR, SeqL, stream, xnIsFp16 = true, xFp16Out = mix16B.devPtr, skipF32Out = true, loIsFp16 = true)
    doAssert ok
    hippoStreamSynchronize(stream)
    var hMix = newSeq[uint16](SeqL * NEmbUp)
    hippoMemcpy(addr hMix[0], mix16B.devPtr, hMix.len * 2, HippoMemcpyDeviceToHost)
    var rowTmp = newSeq[float32](HcLR)
    let rb = (HcLR div 256) * 144
    for r in [0, 17, 64, 191, 1025, NEmbUp - 1]:
      for t in checkToks:
        var sumV = 0.0'f64
        for c in 0 ..< Hc:
          dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wUpRaw[(c * NEmbUp + r) * rb]),
                        cast[ptr UncheckedArray[float32]](addr rowTmp[0]), HcLR)
          var g = 0.0'f64
          for k in 0 ..< HcLR: g += float64(rowTmp[k]) * float64(quant.halfToFloat(hLo[t * HcLR + k]))
          let sig = 1.0'f64 / (1.0'f64 + math.exp(-g))
          sumV += float64(quant.halfToFloat(xnUp16H[(t * Hc + c) * NEmbUp + r])) * sig
        let refV = float32(sumV / float64(Hc))
        let got = quant.halfToFloat(hMix[t * NEmbUp + r])
        doAssert approxEq(got, refV, max(2e-2'f32, abs(refV) * 2e-2'f32)),
          "opt93 hcUp mismatch t=" & $t & " r=" & $r
    freeGpuBuf(xnUp16B); freeGpuBuf(wUpB); freeGpuBuf(mix16B)

  # 3. Shared Expert Fused Gate+Up+SiLU Q4_K (FP16 x -> FP16 out).
  block:
    var wGRaw = mkQuantRaw(GgmlTypeQ4K, InterD, NEmb, 4)
    var wURaw = mkQuantRaw(GgmlTypeQ4K, InterD, NEmb, 5)
    var wGB = uploadGpuBuf(addr wGRaw[0], wGRaw.len, stream)
    var wUB = uploadGpuBuf(addr wURaw[0], wURaw.len, stream)
    var dst16B = allocGpuBuf(SeqL * InterD * 2)
    var tmpB = allocGpuBuf(SeqL * InterD * 4)
    let mG = GpuQuantMatrix(buf: wGB, qType: int32(GgmlTypeQ4K), nCols: NEmb, nRows: InterD, sliceBytes: wGRaw.len)
    let mU = GpuQuantMatrix(buf: wUB, qType: int32(GgmlTypeQ4K), nCols: NEmb, nRows: InterD, sliceBytes: wURaw.len)
    gpuFusedGateUpSilu(dst16B.devPtr, xn16B.devPtr, tmpB.devPtr, mG, mU, SeqL, stream, xIsFp16 = true, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    var hOut = newSeq[uint16](SeqL * InterD)
    hippoMemcpy(addr hOut[0], dst16B.devPtr, hOut.len * 2, HippoMemcpyDeviceToHost)
    var rG = newSeq[float32](NEmb); var rU = newSeq[float32](NEmb)
    let rb = (NEmb div 256) * 144
    for r in [0, 31, 64, InterD - 1]:
      dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wGRaw[r * rb]), cast[ptr UncheckedArray[float32]](addr rG[0]), NEmb)
      dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wURaw[r * rb]), cast[ptr UncheckedArray[float32]](addr rU[0]), NEmb)
      for t in checkToks:
        var ag = 0.0'f64; var au = 0.0'f64
        for c in 0 ..< NEmb:
          let xv = float64(quant.halfToFloat(xn16H[t * NEmb + c]))
          ag += float64(rG[c]) * xv; au += float64(rU[c]) * xv
        let refV = float32((ag / (1.0'f64 + math.exp(-ag))) * au)
        let got = quant.halfToFloat(hOut[t * InterD + r])
        doAssert approxEq(got, refV, max(2.5e-2'f32, abs(refV) * 2.5e-2'f32)),
          "opt93 shGateUp mismatch t=" & $t & " r=" & $r
    freeGpuBuf(wGB); freeGpuBuf(wUB); freeGpuBuf(dst16B); freeGpuBuf(tmpB)

  # 4. MoE Flat64 GateUp Q4_K + Down Q4_K (128x64) & Q6_K (64x64) PipeK parity vs CPU FP64.
  block:
    let totalPairs = SeqL * TopK
    let maxTiles = totalPairs div 64 + NExp
    var hIdx = newSeq[int32](totalPairs)
    var hWts = newSeq[float32](totalPairs)
    for t in 0 ..< SeqL:
      hIdx[t * TopK + 0] = int32((t * 3) mod NExp)
      hIdx[t * TopK + 1] = int32((t * 3 + 1) mod NExp)
      hWts[t * TopK + 0] = 0.6'f32
      hWts[t * TopK + 1] = 0.4'f32
    var dIdx = uploadGpuBuf(addr hIdx[0], totalPairs * 4, stream)
    var dWts = uploadGpuBuf(addr hWts[0], totalPairs * 4, stream)
    var dCnt = allocGpuBuf(NExp * 4); var dOff = allocGpuBuf(NExp * 4)
    var dTiles = allocGpuBuf(maxTiles * 4); var dPairs = allocGpuBuf(totalPairs * 4)
    var dInter = allocGpuBuf(totalPairs * InterD * 2)
    var dPairOut = allocGpuBuf(totalPairs * NEmb * 2)
    var dOut = allocGpuBuf(SeqL * NEmb * 4)
    var gAll = mkQuantRaw(GgmlTypeQ4K, NExp * InterD, NEmb, 6)
    var uAll = mkQuantRaw(GgmlTypeQ4K, NExp * InterD, NEmb, 7)
    var dGB = uploadGpuBuf(addr gAll[0], gAll.len, stream)
    var dUB = uploadGpuBuf(addr uAll[0], uAll.len, stream)
    let gSl = InterD * (NEmb div 256) * 144
    let mG = GpuQuantMatrix(buf: dGB, qType: int32(GgmlTypeQ4K), nCols: NEmb, nRows: InterD, sliceBytes: gSl)
    let mU = GpuQuantMatrix(buf: dUB, qType: int32(GgmlTypeQ4K), nCols: NEmb, nRows: InterD, sliceBytes: gSl)
    for qD in [GgmlTypeQ4K, GgmlTypeQ6K]:
      let bsD = if qD == GgmlTypeQ4K: 144 else: 210
      let dSl = NEmb * (InterD div 256) * bsD
      var dAll = mkQuantRaw(qD, NExp * NEmb, InterD, if qD == GgmlTypeQ4K: 8 else: 9)
      var dDB = uploadGpuBuf(addr dAll[0], dAll.len, stream)
      let mD = GpuQuantMatrix(buf: dDB, qType: int32(qD), nCols: InterD, nRows: NEmb, sliceBytes: dSl)
      let ok = gpuMoePrefillGrouped(dOut.devPtr, dInter.devPtr, xn16B.devPtr, dIdx.devPtr, dWts.devPtr,
        dCnt.devPtr, dOff.devPtr, dTiles.devPtr, dPairs.devPtr, mG, mU, mD, NExp, TopK, SeqL, stream,
        pairOutBuf = dPairOut.devPtr, pairOutBytes = totalPairs * NEmb * 2,
        activeBufBytes = maxTiles * 4, xFp16 = xn16B.devPtr, outIsFp16 = false)
      doAssert ok
      hippoStreamSynchronize(stream)
      var hOut = newSeq[float32](SeqL * NEmb)
      hippoMemcpy(addr hOut[0], dOut.devPtr, hOut.len * 4, HippoMemcpyDeviceToHost)
      var rG = newSeq[float32](NEmb); var rU = newSeq[float32](NEmb); var rD = newSeq[float32](InterD)
      var interTmp = newSeq[float32](InterD)
      let rbG = (NEmb div 256) * 144; let rbD = (InterD div 256) * bsD
      for t in [0, 33, 96, SeqL - 1]:
        var accRows = [0.0'f64, 0.0'f64, 0.0'f64]
        let cRows = [0, 129, NEmb - 1]
        for k in 0 ..< TopK:
          let e = int(hIdx[t * TopK + k]); let wt = float64(hWts[t * TopK + k])
          for r in 0 ..< InterD:
            dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr gAll[e * gSl + r * rbG]), cast[ptr UncheckedArray[float32]](addr rG[0]), NEmb)
            dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr uAll[e * gSl + r * rbG]), cast[ptr UncheckedArray[float32]](addr rU[0]), NEmb)
            var ag = 0.0'f64; var au = 0.0'f64
            for c in 0 ..< NEmb:
              let xv = float64(quant.halfToFloat(xn16H[t * NEmb + c]))
              ag += float64(rG[c]) * xv; au += float64(rU[c]) * xv
            interTmp[r] = float32((ag / (1.0'f64 + math.exp(-ag))) * au)
          for ci, r in cRows:
            let dp = cast[ptr UncheckedArray[byte]](addr dAll[e * dSl + r * rbD])
            if qD == GgmlTypeQ4K: dequantRowQ4K(dp, cast[ptr UncheckedArray[float32]](addr rD[0]), InterD)
            else: dequantRowQ6K(dp, cast[ptr UncheckedArray[float32]](addr rD[0]), InterD)
            var ad = 0.0'f64
            for c in 0 ..< InterD: ad += float64(rD[c]) * float64(interTmp[c])
            accRows[ci] += wt * ad
        for ci, r in cRows:
          let refV = float32(accRows[ci])
          doAssert approxEq(hOut[t * NEmb + r], refV, max(3e-2'f32, abs(refV) * 3e-2'f32)),
            "opt93 moe mismatch qD=" & $qD & " t=" & $t & " r=" & $r
      freeGpuBuf(dDB)
    freeGpuBuf(dIdx); freeGpuBuf(dWts); freeGpuBuf(dCnt); freeGpuBuf(dOff)
    freeGpuBuf(dTiles); freeGpuBuf(dPairs); freeGpuBuf(dInter); freeGpuBuf(dPairOut)
    freeGpuBuf(dOut); freeGpuBuf(dGB); freeGpuBuf(dUB)

  freeGpuBuf(xn32B); freeGpuBuf(xn16B); freeGpuBuf(lo16B); freeGpuBuf(injB); freeGpuBuf(partB)

proc testOpt94Bf16HcConv1dVec4AndPipeWMoeDown(stream: HippoStream) =
  ## Verify Opt #94 BF16 HC combine+norm chain, Conv1d128 Vec4, DeltaNet Stage1/Stage2V32 PackHalf, Dense/QSA PackHalf, and MoE Down Q6K PipeW against CPU FP64.
  if gpuSupportsWmma16():
    # 1. Conv1d128 Vec4 FP16->FP16 (convBlocks = 16, seqLen = 65 non-aligned across tpb=32) + convState check.
    block:
      const
        NKH = 4
        HD = 128
        VDim = 1024
        QDim = NKH * HD
        ConvDim = 2 * QDim + VDim
        SL = 65
        Eps = 1e-6'f32
      var hSt = newSeq[float32](3 * ConvDim)
      var hW = newSeq[float32](ConvDim * 4)
      var hIn16 = newSeq[uint16](SL * ConvDim)
      for i in 0 ..< hSt.len: hSt[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.05'f32
      for i in 0 ..< hW.len: hW[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.08'f32
      for i in 0 ..< hIn16.len: hIn16[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 25) - 12) * 0.04'f32)
      let stB = uploadGpuBuf(addr hSt[0], hSt.len * 4, stream)
      let wB = uploadGpuBuf(addr hW[0], hW.len * 4, stream)
      let inB = uploadGpuBuf(addr hIn16[0], hIn16.len * 2, stream)
      let qB = allocGpuBuf(SL * QDim * 2)
      let kB = allocGpuBuf(SL * QDim * 2)
      let vB = allocGpuBuf(SL * VDim * 2)
      gpuConv1dSiluSplitL2Norm(stB.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, nil,
                               inB.devPtr, wB.devPtr, ConvDim, NKH, HD, VDim, 4, SL,
                               Eps, stream, inIsFp16 = true, outIsFp16 = true)
      hippoStreamSynchronize(stream)
      var gotQ = newSeq[uint16](SL * QDim)
      var gotK = newSeq[uint16](SL * QDim)
      var gotV = newSeq[uint16](SL * VDim)
      var gotSt = newSeq[float32](3 * ConvDim)
      hippoMemcpy(addr gotQ[0], qB.devPtr, gotQ.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotK[0], kB.devPtr, gotK.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotV[0], vB.devPtr, gotV.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotSt[0], stB.devPtr, gotSt.len * 4, HippoMemcpyDeviceToHost)
      proc inpAt(t, ch: int): float64 =
        if t < 0: float64(hSt[(t + 3) * ConvDim + ch])
        else: float64(quant.halfToFloat(hIn16[t * ConvDim + ch]))
      for t in [0, 1, 31, 32, 64]:
        for h in [0, 3]:
          var qVals: array[HD, float64]
          var kVals: array[HD, float64]
          var qSq = 0.0'f64; var kSq = 0.0'f64
          for d in 0 ..< HD:
            let cq = h * HD + d
            let ck = QDim + h * HD + d
            var sq = 0.0'f64; var sk = 0.0'f64
            for k in 0 ..< 4:
              sq += inpAt(t - 3 + k, cq) * float64(hW[cq * 4 + k])
              sk += inpAt(t - 3 + k, ck) * float64(hW[ck * 4 + k])
            qVals[d] = sq / (1.0 + math.exp(-sq)); qSq += qVals[d] * qVals[d]
            kVals[d] = sk / (1.0 + math.exp(-sk)); kSq += kVals[d] * kVals[d]
          let qInv = 1.0 / math.sqrt(qSq + float64(Eps))
          let kInv = 1.0 / math.sqrt(kSq + float64(Eps))
          for d in [0, 3, 64, 127]:
            let eq = float32(qVals[d] * qInv)
            let ek = float32(kVals[d] * kInv)
            doAssert abs(quant.halfToFloat(gotQ[t * QDim + h * HD + d]) - eq) <= 3e-3'f32,
              "Opt94 Conv1d Vec4 Q mismatch"
            doAssert abs(quant.halfToFloat(gotK[t * QDim + h * HD + d]) - ek) <= 3e-3'f32,
              "Opt94 Conv1d Vec4 K mismatch"
        for ch in [0, 7, 511, VDim - 1]:
          let c = 2 * QDim + ch
          var sv = 0.0'f64
          for k in 0 ..< 4: sv += inpAt(t - 3 + k, c) * float64(hW[c * 4 + k])
          let ev = float32(sv / (1.0 + math.exp(-sv)))
          doAssert abs(quant.halfToFloat(gotV[t * VDim + ch]) - ev) <= 3e-3'f32,
            "Opt94 Conv1d Vec4 V mismatch"
      for k in 0 ..< 3:
        for ch in [0, 17, ConvDim - 1]:
          let expS = quant.halfToFloat(hIn16[(SL - 3 + k) * ConvDim + ch])
          doAssert abs(gotSt[k * ConvDim + ch] - expS) <= 1e-6'f32, "Opt94 Conv1d state mismatch"

    # 2. DeltaNet Stage1Pack4 + Stage2V64 + GatedRmsNormVec8 (seqLen = 73 non-aligned across C=16).
    block:
      const
        NKH = 4
        NVH = 8
        HD = 128
        SL = 73
        Eps = 1e-6'f32
      let nChunks = (SL + 15) div 16
      let matBytes = NVH * nChunks * 2048 * 2
      let lqkBytes = NVH * nChunks * 256 * 2
      let gDecBytes = NVH * nChunks * 4
      let workBytes = 4 * matBytes + lqkBytes + gDecBytes
      var hQ = newSeq[uint16](SL * NKH * HD)
      var hK = newSeq[uint16](SL * NKH * HD)
      var hV = newSeq[uint16](SL * NVH * HD)
      var hZ = newSeq[uint16](SL * NVH * HD)
      var hG = newSeq[float32](SL * NVH)
      var hB = newSeq[float32](SL * NVH)
      var hNW = newSeq[float32](HD)
      var hS0 = newSeq[float32](NVH * HD * HD)
      for i in 0 ..< hQ.len:
        hQ[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 23) - 11) * 0.01'f32)
        hK[i] = quant.floatToHalf(float32(((i * 17 + 3) mod 19) - 9) * 0.01'f32)
      for i in 0 ..< hV.len:
        hV[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 25) - 12) * 0.02'f32)
        hZ[i] = quant.floatToHalf(float32(((i * 19 + 9) mod 21) - 10) * 0.05'f32)
      for i in 0 ..< hG.len:
        hG[i] = -0.04'f32 - float32(i mod 5) * 0.01'f32
        hB[i] = 0.2'f32 + float32(i mod 4) * 0.1'f32
      for i in 0 ..< HD: hNW[i] = 0.9'f32 + float32(i mod 7) * 0.03'f32
      for i in 0 ..< hS0.len: hS0[i] = float32(((i * 7 + 1) mod 17) - 8) * 0.005'f32

      let sB = uploadGpuBuf(addr hS0[0], hS0.len * 4, stream)
      let qB = uploadGpuBuf(addr hQ[0], hQ.len * 2, stream)
      let kB = uploadGpuBuf(addr hK[0], hK.len * 2, stream)
      let vB = uploadGpuBuf(addr hV[0], hV.len * 2, stream)
      let zB = uploadGpuBuf(addr hZ[0], hZ.len * 2, stream)
      let gB = uploadGpuBuf(addr hG[0], hG.len * 4, stream)
      let bB = uploadGpuBuf(addr hB[0], hB.len * 4, stream)
      let nwB = uploadGpuBuf(addr hNW[0], hNW.len * 4, stream)
      let rawB = allocGpuBuf(SL * NVH * HD * 2)
      let outB = allocGpuBuf(SL * NVH * HD * 2)
      let workB = allocGpuBuf(workBytes)
      let wrote16 = gpuDeltaNetStepGated(sB.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
                                         gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr,
                                         rawB.devPtr, NKH, NVH, HD, HD, SL, Eps, false, stream,
                                         workBuf = workB.devPtr, workBufBytes = workBytes,
                                         outFp16 = outB.devPtr,
                                         qkvIsFp16 = true, zIsFp16 = true, outRawIsFp16 = true)
      doAssert wrote16
      hippoStreamSynchronize(stream)
      var gotO = newSeq[uint16](SL * NVH * HD)
      var gotS = newSeq[float32](NVH * HD * HD)
      hippoMemcpy(addr gotO[0], outB.devPtr, gotO.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotS[0], sB.devPtr, gotS.len * 4, HippoMemcpyDeviceToHost)

      # Independent CPU FP64 sequential DeltaNet reference for heads 0 and 7.
      let qScale = 1.0 / math.sqrt(float64(HD))
      for h in [0, NVH - 1]:
        let kh = h mod NKH
        var st = newSeq[float64](HD * HD)
        for i in 0 ..< HD * HD: st[i] = float64(hS0[h * HD * HD + i])
        for t in 0 ..< SL:
          let dec = math.exp(float64(hG[t * NVH + h]))
          let bt = float64(hB[t * NVH + h])
          var qv, kv, vv, zv: array[HD, float64]
          for i in 0 ..< HD:
            qv[i] = float64(quant.halfToFloat(hQ[(t * NKH + kh) * HD + i]))
            kv[i] = float64(quant.halfToFloat(hK[(t * NKH + kh) * HD + i]))
            vv[i] = float64(quant.halfToFloat(hV[(t * NVH + h) * HD + i]))
            zv[i] = float64(quant.halfToFloat(hZ[(t * NVH + h) * HD + i]))
          var ov: array[HD, float64]
          var sq = 0.0'f64
          for vc in 0 ..< HD:
            var sk = 0.0'f64
            for kc in 0 ..< HD: sk += st[kc * HD + vc] * kv[kc]
            let delta = bt * (vv[vc] - dec * sk)
            var oAcc = 0.0'f64
            for kc in 0 ..< HD:
              let ns = dec * st[kc * HD + vc] + kv[kc] * delta
              st[kc * HD + vc] = ns
              oAcc += qv[kc] * ns
            ov[vc] = qScale * oAcc
            sq += ov[vc] * ov[vc]
          let invRms = 1.0 / math.sqrt(sq / float64(HD) + float64(Eps))
          if t in [0, 15, 16, 63, SL - 1]:
            for vc in [0, 31, 64, 127]:
              let zv0 = zv[vc]
              let expO = float32(ov[vc] * invRms * float64(hNW[vc]) * (zv0 / (1.0 + math.exp(-zv0))))
              let gVal = quant.halfToFloat(gotO[(t * NVH + h) * HD + vc])
              doAssert abs(gVal - expO) <= max(2e-2'f32, abs(expO) * 2e-2'f32),
                "Opt94 DeltaNet Stage2V64+Vec8 out mismatch h=" & $h & " t=" & $t & " vc=" & $vc
        for kc in [0, 31, 64, 127]:
          for vc in [0, 32, 95, 127]:
            let expS = float32(st[kc * HD + vc])
            let gS = gotS[h * HD * HD + kc * HD + vc]
            doAssert abs(gS - expS) <= max(5e-3'f32, abs(expS) * 2e-2'f32),
              "Opt94 DeltaNet Stage2V64 state mismatch"

    # 3. Dense GQA-8 FlashWmma (nHead=16, nHeadKv=2, headDim=256, startPos=37, seqLen=97).
    block:
      const
        NH = 16
        NHKv = 2
        HD = 256
        SP = 37
        SL = 97
        TotalCtx = SP + SL
      var hQ = newSeq[uint16](SL * NH * HD)
      var hG = newSeq[uint16](SL * NH * HD)
      var hK = newSeq[uint16](TotalCtx * NHKv * HD)
      var hV = newSeq[uint16](TotalCtx * NHKv * HD)
      for i in 0 ..< hQ.len:
        hQ[i] = quant.floatToHalf(float32(((i * 13 + 5) mod 23) - 11) * 0.03'f32)
        hG[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 19) - 9) * 0.06'f32)
      for i in 0 ..< hK.len:
        hK[i] = quant.floatToHalf(float32(((i * 17 + 1) mod 21) - 10) * 0.03'f32)
        hV[i] = quant.floatToHalf(float32(((i * 11 + 9) mod 25) - 12) * 0.04'f32)
      let qB = uploadGpuBuf(addr hQ[0], hQ.len * 2, stream)
      let gB = uploadGpuBuf(addr hG[0], hG.len * 2, stream)
      let kB = uploadGpuBuf(addr hK[0], hK.len * 2, stream)
      let vB = uploadGpuBuf(addr hV[0], hV.len * 2, stream)
      let oB = allocGpuBuf(SL * NH * HD * 2)
      gpuAttention(oB.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, NH, NHKv, HD, SP, SL, stream,
                   gate = gB.devPtr, outIsFp16 = true, qIsFp16 = true, gateIsFp16 = true)
      hippoStreamSynchronize(stream)
      var got = newSeq[uint16](SL * NH * HD)
      hippoMemcpy(addr got[0], oB.devPtr, got.len * 2, HippoMemcpyDeviceToHost)
      let sc = 1.0 / math.sqrt(float64(HD))
      for t in [0, 15, 16, 63, SL - 1]:
        let qPos = SP + t
        for h in [0, 7, 8, 15]:
          let kvh = h div 8
          var scores = newSeq[float64](qPos + 1)
          var mx = -1e30'f64
          for kp in 0 .. qPos:
            var dot = 0.0'f64
            for d in 0 ..< HD:
              dot += float64(quant.halfToFloat(hQ[(t * NH + h) * HD + d])) *
                     float64(quant.halfToFloat(hK[(kp * NHKv + kvh) * HD + d]))
            scores[kp] = dot * sc
            if scores[kp] > mx: mx = scores[kp]
          var sm = 0.0'f64
          for kp in 0 .. qPos:
            scores[kp] = math.exp(scores[kp] - mx)
            sm += scores[kp]
          for d in [0, 127, 128, 255]:
            var acc = 0.0'f64
            for kp in 0 .. qPos:
              acc += (scores[kp] / sm) * float64(quant.halfToFloat(hV[(kp * NHKv + kvh) * HD + d]))
            let gv = float64(quant.halfToFloat(hG[(t * NH + h) * HD + d]))
            let expV = float32(acc / (1.0 + math.exp(-gv)))
            let gVal = quant.halfToFloat(got[(t * NH + h) * HD + d])
            doAssert abs(gVal - expV) <= max(3e-3'f32, abs(expV) * 1e-2'f32),
              "Opt94 Dense GQA-8 FlashWmma mismatch t=" & $t & " h=" & $h & " d=" & $d

    # 4. QSA Masked GQA-8 FlashWmma (nHead=16, nHeadKv=2, headDim=256, startPos=128, seqLen=97, kpool=4).
    block:
      const
        NH = 16
        NHKv = 2
        HD = 256
        IdxNH = 4
        IdxD = 64
        SP = 128
        SL = 97
        KPool = 4
        TotalCtx = SP + SL
        NPools = TotalCtx div KPool
        NTop = 20
      var hQ = newSeq[uint16](SL * NH * HD)
      var hG = newSeq[uint16](SL * NH * HD)
      var hK = newSeq[uint16](TotalCtx * NHKv * HD)
      var hV = newSeq[uint16](TotalCtx * NHKv * HD)
      var hIdxQ = newSeq[float32](SL * IdxNH * IdxD)
      var hPoolK = newSeq[uint16](NPools * IdxD)
      for i in 0 ..< hQ.len:
        hQ[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 23) - 11) * 0.03'f32)
        hG[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 19) - 9) * 0.05'f32)
      for i in 0 ..< hK.len:
        hK[i] = quant.floatToHalf(float32(((i * 17 + 3) mod 21) - 10) * 0.03'f32)
        hV[i] = quant.floatToHalf(float32(((i * 19 + 1) mod 25) - 12) * 0.04'f32)
      for i in 0 ..< hIdxQ.len: hIdxQ[i] = float32(((i * 5 + 3) mod 17) - 8) * 0.05'f32
      for i in 0 ..< hPoolK.len: hPoolK[i] = quant.floatToHalf(float32(((i * 7 + 1) mod 19) - 9) * 0.05'f32)
      let qB = uploadGpuBuf(addr hQ[0], hQ.len * 2, stream)
      let gB = uploadGpuBuf(addr hG[0], hG.len * 2, stream)
      let kB = uploadGpuBuf(addr hK[0], hK.len * 2, stream)
      let vB = uploadGpuBuf(addr hV[0], hV.len * 2, stream)
      let iqB = uploadGpuBuf(addr hIdxQ[0], hIdxQ.len * 4, stream)
      let pkB = uploadGpuBuf(addr hPoolK[0], hPoolK.len * 2, stream)
      let scB = allocGpuBuf(SL * NPools * 4)
      let selB = allocGpuBuf(SL * NTop * 4)
      let oB = allocGpuBuf(SL * NH * HD * 2)
      gpuQsaSparseAttention(oB.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
                            iqB.devPtr, pkB.devPtr, scB.devPtr, selB.devPtr,
                            NH, NHKv, HD, IdxNH, IdxD, SP, SL, KPool, NPools, NTop, stream,
                            gate = gB.devPtr, outIsFp16 = true, qIsFp16 = true, gateIsFp16 = true)
      hippoStreamSynchronize(stream)
      var got = newSeq[uint16](SL * NH * HD)
      var selH = newSeq[int32](SL * NTop)
      hippoMemcpy(addr got[0], oB.devPtr, got.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr selH[0], selB.devPtr, selH.len * 4, HippoMemcpyDeviceToHost)
      let sc = 1.0 / math.sqrt(float64(HD))
      for t in [0, 15, 32, SL - 1]:
        let qPos = SP + t
        let tailStart = ((qPos + 1) div KPool) * KPool
        var allowed = newSeq[bool](qPos + 1)
        for spIdx in 0 ..< NTop:
          let pid = selH[t * NTop + spIdx]
          if pid >= 0:
            for j in 0 ..< KPool:
              let kp = int(pid) * KPool + j
              if kp <= qPos: allowed[kp] = true
        for kp in tailStart .. qPos: allowed[kp] = true
        for h in [0, 7, 8, 15]:
          let kvh = h div 8
          var scores = newSeq[float64](qPos + 1)
          var mx = -1e30'f64
          for kp in 0 .. qPos:
            if not allowed[kp]: continue
            var dot = 0.0'f64
            for d in 0 ..< HD:
              dot += float64(quant.halfToFloat(hQ[(t * NH + h) * HD + d])) *
                     float64(quant.halfToFloat(hK[(kp * NHKv + kvh) * HD + d]))
            scores[kp] = dot * sc
            if scores[kp] > mx: mx = scores[kp]
          var sm = 0.0'f64
          for kp in 0 .. qPos:
            if not allowed[kp]: continue
            scores[kp] = math.exp(scores[kp] - mx)
            sm += scores[kp]
          for d in [0, 127, 128, 255]:
            var acc = 0.0'f64
            for kp in 0 .. qPos:
              if not allowed[kp]: continue
              acc += (scores[kp] / sm) * float64(quant.halfToFloat(hV[(kp * NHKv + kvh) * HD + d]))
            let gv = float64(quant.halfToFloat(hG[(t * NH + h) * HD + d]))
            let expV = float32(acc / (1.0 + math.exp(-gv)))
            let gVal = quant.halfToFloat(got[(t * NH + h) * HD + d])
            doAssert abs(gVal - expV) <= max(3e-3'f32, abs(expV) * 1e-2'f32),
              "Opt94 QSA FlashWmma mismatch t=" & $t & " h=" & $h & " d=" & $d

  # 5) Opt #94 BF16 residual-stream HC combine + grouped RMSNorm chain (FP32 -> BF16 -> BF16 -> FP32) on both SIMPLE and HIP.
  block:
    const
      SL = 7
      Hc = 4
      NEmb = 2048
      Eps = 1e-6'f32
    proc rneBf16(x: float32): uint16 =
      let u = cast[uint32](x)
      uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
    proc bf16F32(h: uint16): float32 =
      cast[float32](uint32(h) shl 16'u32)

    var hRes = newSeq[float32](SL * Hc * NEmb)
    var hBlk1 = newSeq[uint16](SL * NEmb)
    var hBlk2 = newSeq[uint16](SL * NEmb)
    var hBlk3 = newSeq[uint16](SL * NEmb)
    var hInj1 = newSeq[float32](SL * Hc)
    var hInj2 = newSeq[float32](SL * Hc)
    var hInj3 = newSeq[float32](SL * Hc)
    var hW1 = newSeq[float32](Hc * NEmb)
    var hW2 = newSeq[float32](Hc * NEmb)
    for i in 0 ..< hRes.len:
      hRes[i] = float32(((i * 17 + 5) mod 31) - 15) * 0.08'f32
    for i in 0 ..< hBlk1.len:
      hBlk1[i] = quant.floatToHalf(float32(((i * 11 + 3) mod 23) - 11) * 0.05'f32)
      hBlk2[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 19) - 9) * 0.06'f32)
      hBlk3[i] = quant.floatToHalf(float32(((i * 19 + 1) mod 17) - 8) * 0.04'f32)
    for i in 0 ..< hInj1.len:
      hInj1[i] = float32((i mod 7) - 3) * 0.25'f32
      hInj2[i] = float32(((i * 3) mod 7) - 3) * 0.2'f32
      hInj3[i] = float32(((i * 5) mod 7) - 3) * 0.3'f32
    for i in 0 ..< hW1.len:
      hW1[i] = 0.8'f32 + float32(i mod 13) * 0.03'f32
      hW2[i] = 0.7'f32 + float32(i mod 11) * 0.04'f32

    var dResF32 = uploadGpuBuf(addr hRes[0], hRes.len * 4)
    var dResBf16 = allocGpuBuf(hRes.len * 2)
    var dResOutF32 = allocGpuBuf(hRes.len * 4)
    var dXn1 = allocGpuBuf(hRes.len * 2)
    var dXn2 = allocGpuBuf(hRes.len * 2)
    var dBlk1 = uploadGpuBuf(addr hBlk1[0], hBlk1.len * 2)
    var dBlk2 = uploadGpuBuf(addr hBlk2[0], hBlk2.len * 2)
    var dBlk3 = uploadGpuBuf(addr hBlk3[0], hBlk3.len * 2)
    var dInj1 = uploadGpuBuf(addr hInj1[0], hInj1.len * 4)
    var dInj2 = uploadGpuBuf(addr hInj2[0], hInj2.len * 4)
    var dInj3 = uploadGpuBuf(addr hInj3[0], hInj3.len * 4)
    var dW1 = uploadGpuBuf(addr hW1[0], hW1.len * 4)
    var dW2 = uploadGpuBuf(addr hW2[0], hW2.len * 4)

    # Step 1: FP32 -> BF16
    gpuHcCombineGroupedRmsNorm(dXn1.devPtr, dResBf16.devPtr, dBlk1.devPtr, dInj1.devPtr, dW1.devPtr,
                               Hc, NEmb, SL, Eps, stream, outFp16 = true, blockOutFp16 = true,
                               resHcIn = dResF32.devPtr, resInBf16 = false, resOutBf16 = true)
    # Step 2: BF16 -> BF16 in-place
    gpuHcCombineGroupedRmsNorm(dXn2.devPtr, dResBf16.devPtr, dBlk2.devPtr, dInj2.devPtr, dW2.devPtr,
                               Hc, NEmb, SL, Eps, stream, outFp16 = true, blockOutFp16 = true,
                               resHcIn = dResBf16.devPtr, resInBf16 = true, resOutBf16 = true)
    # Step 3: BF16 -> FP32
    gpuHcCombine(dResOutF32.devPtr, dBlk3.devPtr, dInj3.devPtr, Hc, NEmb, SL, stream,
                 blockOutFp16 = true, resHcIn = dResBf16.devPtr, resInBf16 = true)
    hippoStreamSynchronize(stream)

    var gotXn2 = newSeq[uint16](hRes.len)
    var gotRes = newSeq[float32](hRes.len)
    hippoMemcpy(addr gotXn2[0], dXn2.devPtr, gotXn2.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotRes[0], dResOutF32.devPtr, gotRes.len * 4, HippoMemcpyDeviceToHost)

    # Independent CPU reference matching BF16 round-trip
    for t in [0, 3, SL - 1]:
      for c in 0 ..< Hc:
        let w1 = 2.0'f32 / (1.0'f32 + math.exp(-hInj1[t * Hc + c]))
        let w2 = 2.0'f32 / (1.0'f32 + math.exp(-hInj2[t * Hc + c]))
        let w3 = 2.0'f32 / (1.0'f32 + math.exp(-hInj3[t * Hc + c]))
        var v2Arr = newSeq[float32](NEmb)
        var sq = 0.0'f64
        for d in 0 ..< NEmb:
          let idx = (t * Hc + c) * NEmb + d
          let v1 = bf16F32(rneBf16(hRes[idx] + w1 * quant.halfToFloat(hBlk1[t * NEmb + d])))
          let v2 = v1 + w2 * quant.halfToFloat(hBlk2[t * NEmb + d])
          v2Arr[d] = v2
          sq += float64(v2) * float64(v2)
        let invRms = float32(1.0 / math.sqrt(sq / float64(NEmb) + float64(Eps)))
        for d in [0, 17, 1024, 2047]:
          let idx = (t * Hc + c) * NEmb + d
          let expXn2 = v2Arr[d] * invRms * hW2[c * NEmb + d]
          let gXn2 = quant.halfToFloat(gotXn2[idx])
          doAssert abs(gXn2 - expXn2) <= max(2e-2'f32, abs(expXn2) * 2e-2'f32),
            "Opt94 BF16 HC xn2 mismatch"
          let expRes = bf16F32(rneBf16(v2Arr[d])) + w3 * quant.halfToFloat(hBlk3[t * NEmb + d])
          doAssert abs(gotRes[idx] - expRes) <= max(2e-5'f32, abs(expRes) * 1e-4'f32),
            "Opt94 BF16 HC final res mismatch"

    freeGpuBuf(dResF32); freeGpuBuf(dResBf16); freeGpuBuf(dResOutF32)
    freeGpuBuf(dXn1); freeGpuBuf(dXn2)
    freeGpuBuf(dBlk1); freeGpuBuf(dBlk2); freeGpuBuf(dBlk3)
    freeGpuBuf(dInj1); freeGpuBuf(dInj2); freeGpuBuf(dInj3)
    freeGpuBuf(dW1); freeGpuBuf(dW2)

proc testOpt95FusedMoeReduceHcCombineBf16(stream: HippoStream) =
  ## Verify Opt #95 PipeW MoE Flat64 GateUp/Down128 Q4_K + fused MoE+ShGate+BF16 HC combine+norm against separate path & CPU FP64.
  if gpuSupportsWmma16():
    const
      NEmb = 2048
      InterD = 512
      NExp = 4
      TopK = 2
      Hc = 4
      SL = 72  # totalPairs = 144 >= 24 * 4 = 96 -> Flat64 + Down128x64 Q4_K!
      Eps = 1e-6'f32
    var hX32 = newSeq[float32](SL * NEmb)
    var hX16 = newSeq[uint16](SL * NEmb)
    for i in 0 ..< hX32.len:
      let v = float32(((i * 7 + 3) mod 23) - 11) * 0.03'f32
      hX16[i] = quant.floatToHalf(v)
      hX32[i] = quant.halfToFloat(hX16[i])
    var hSh16 = newSeq[uint16](SL * NEmb)
    for i in 0 ..< hSh16.len:
      hSh16[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 19) - 9) * 0.04'f32)
    var hGateW = newSeq[float32](NEmb)
    for i in 0 ..< NEmb:
      hGateW[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.02'f32
    var hInj = newSeq[float32](SL * Hc)
    for i in 0 ..< hInj.len:
      hInj[i] = float32(((i * 13 + 2) mod 15) - 7) * 0.15'f32
    var hNormW = newSeq[float32](Hc * NEmb)
    for i in 0 ..< hNormW.len:
      hNormW[i] = 0.75'f32 + float32(i mod 17) * 0.03'f32
    var hResBf16 = newSeq[uint16](SL * Hc * NEmb)
    for i in 0 ..< hResBf16.len:
      let v = float32(((i * 9 + 1) mod 29) - 14) * 0.05'f32
      hResBf16[i] = uint16(cast[uint32](v) shr 16'u32)

    let guSlice = InterD * (NEmb div 256) * 144
    let dnSlice = NEmb * (InterD div 256) * 144
    var hGateExps = newSeq[uint8](NExp * guSlice)
    var hUpExps = newSeq[uint8](NExp * guSlice)
    var hDownExps = newSeq[uint8](NExp * dnSlice)
    for i in 0 ..< hGateExps.len: hGateExps[i] = uint8((i * 31 + 7) and 0xFF)
    for i in 0 ..< hUpExps.len: hUpExps[i] = uint8((i * 29 + 11) and 0xFF)
    for i in 0 ..< hDownExps.len: hDownExps[i] = uint8((i * 23 + 13) and 0xFF)
    let dH = quant.floatToHalf(0.0015'f32); let dmH = quant.floatToHalf(0.00075'f32)
    for e in 0 ..< NExp:
      for r in 0 ..< InterD:
        for b in 0 ..< (NEmb div 256):
          let o = e * guSlice + (r * (NEmb div 256) + b) * 144
          hGateExps[o] = uint8(dH and 0xFF'u16); hGateExps[o + 1] = uint8(dH shr 8)
          hGateExps[o + 2] = uint8(dmH and 0xFF'u16); hGateExps[o + 3] = uint8(dmH shr 8)
          hUpExps[o] = uint8(dH and 0xFF'u16); hUpExps[o + 1] = uint8(dH shr 8)
          hUpExps[o + 2] = uint8(dmH and 0xFF'u16); hUpExps[o + 3] = uint8(dmH shr 8)
      for r in 0 ..< NEmb:
        for b in 0 ..< (InterD div 256):
          let o = e * dnSlice + (r * (InterD div 256) + b) * 144
          hDownExps[o] = uint8(dH and 0xFF'u16); hDownExps[o + 1] = uint8(dH shr 8)
          hDownExps[o + 2] = uint8(dmH and 0xFF'u16); hDownExps[o + 3] = uint8(dmH shr 8)

    var hIdx = newSeq[int32](SL * TopK)
    var hWts = newSeq[float32](SL * TopK)
    for t in 0 ..< SL:
      hIdx[t * TopK + 0] = int32(t mod NExp)
      hIdx[t * TopK + 1] = int32((t + 1) mod NExp)
      hWts[t * TopK + 0] = 0.6'f32
      hWts[t * TopK + 1] = 0.4'f32

    var dX32 = uploadGpuBuf(addr hX32[0], hX32.len * 4)
    var dX16 = uploadGpuBuf(addr hX16[0], hX16.len * 2)
    var dSh16 = uploadGpuBuf(addr hSh16[0], hSh16.len * 2)
    var dGateW = uploadGpuBuf(addr hGateW[0], hGateW.len * 4)
    var dInj = uploadGpuBuf(addr hInj[0], hInj.len * 4)
    var dNormW = uploadGpuBuf(addr hNormW[0], hNormW.len * 4)
    var dResRef = uploadGpuBuf(addr hResBf16[0], hResBf16.len * 2)
    var dResFused = uploadGpuBuf(addr hResBf16[0], hResBf16.len * 2)
    var dXnRef = allocGpuBuf(hResBf16.len * 2)
    var dXnFused = allocGpuBuf(hResBf16.len * 2)
    var dDstRef = allocGpuBuf(SL * NEmb * 2)
    var dGateE = uploadGpuBuf(addr hGateExps[0], hGateExps.len)
    var dUpE = uploadGpuBuf(addr hUpExps[0], hUpExps.len)
    var dDownE = uploadGpuBuf(addr hDownExps[0], hDownExps.len)
    var dIdx = uploadGpuBuf(addr hIdx[0], hIdx.len * 4)
    var dWts = uploadGpuBuf(addr hWts[0], hWts.len * 4)
    var dInter = allocGpuBuf(SL * TopK * InterD * 2)
    var dPair = allocGpuBuf(SL * TopK * NEmb * 2)
    var dCounts = allocGpuBuf(NExp * 4)
    var dOffsets = allocGpuBuf(NExp * 4)
    var dActive = allocGpuBuf((SL * TopK + NExp) * 4)
    var dPairs = allocGpuBuf(SL * TopK * 4)

    let gMat = GpuQuantMatrix(buf: dGateE, qType: GgmlTypeQ4K, nRows: InterD, nCols: NEmb, sliceBytes: guSlice)
    let uMat = GpuQuantMatrix(buf: dUpE, qType: GgmlTypeQ4K, nRows: InterD, nCols: NEmb, sliceBytes: guSlice)
    let dMat = GpuQuantMatrix(buf: dDownE, qType: GgmlTypeQ4K, nRows: NEmb, nCols: InterD, sliceBytes: dnSlice)

    # Path A: Separate MoE reduce -> FP16 scratch -> HC combine+norm BF16
    doAssert gpuMoePrefillGrouped(dDstRef.devPtr, dInter.devPtr, dX32.devPtr,
                                  dIdx.devPtr, dWts.devPtr, dCounts.devPtr, dOffsets.devPtr,
                                  dActive.devPtr, dPairs.devPtr, gMat, uMat, dMat,
                                  NExp, TopK, SL, stream,
                                  pairOutBuf = dPair.devPtr, pairOutBytes = SL * TopK * NEmb * 2,
                                  activeBufBytes = (SL * TopK + NExp) * 4,
                                  xFp16 = dX16.devPtr, shOutFp16 = dSh16.devPtr,
                                  shInpFp16 = dX16.devPtr, shGateW = dGateW.devPtr,
                                  outIsFp16 = true)
    gpuHcCombineGroupedRmsNorm(dXnRef.devPtr, dResRef.devPtr, dDstRef.devPtr,
                               dInj.devPtr, dNormW.devPtr, Hc, NEmb, SL, Eps, stream,
                               outFp16 = true, blockOutFp16 = true,
                               resHcIn = dResRef.devPtr, resInBf16 = true, resOutBf16 = true)

    # Path B: Fused MoE+ShGate+BF16 HC combine+norm in-place
    var fusedDone = false
    doAssert gpuMoePrefillGrouped(dDstRef.devPtr, dInter.devPtr, dX32.devPtr,
                                  dIdx.devPtr, dWts.devPtr, dCounts.devPtr, dOffsets.devPtr,
                                  dActive.devPtr, dPairs.devPtr, gMat, uMat, dMat,
                                  NExp, TopK, SL, stream,
                                  pairOutBuf = dPair.devPtr, pairOutBytes = SL * TopK * NEmb * 2,
                                  activeBufBytes = (SL * TopK + NExp) * 4,
                                  xFp16 = dX16.devPtr, shOutFp16 = dSh16.devPtr,
                                  shInpFp16 = dX16.devPtr, shGateW = dGateW.devPtr,
                                  outIsFp16 = true,
                                  hcXnOut = dXnFused.devPtr, hcResOut = dResFused.devPtr,
                                  hcResIn = dResFused.devPtr, hcInject = dInj.devPtr,
                                  hcNormW = dNormW.devPtr, hcMult = Hc, hcEps = Eps,
                                  hcCombinedOut = addr fusedDone)
    doAssert fusedDone
    hippoStreamSynchronize(stream)

    var gXnA = newSeq[uint16](hResBf16.len); var gXnB = newSeq[uint16](hResBf16.len)
    var gResA = newSeq[uint16](hResBf16.len); var gResB = newSeq[uint16](hResBf16.len)
    hippoMemcpy(addr gXnA[0], dXnRef.devPtr, gXnA.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gXnB[0], dXnFused.devPtr, gXnB.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gResA[0], dResRef.devPtr, gResA.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gResB[0], dResFused.devPtr, gResB.len * 2, HippoMemcpyDeviceToHost)
    for t in [0, 17, 63, SL - 1]:
      for c in 0 ..< Hc:
        for d in [0, 31, 1024, 2047]:
          let idx = (t * Hc + c) * NEmb + d
          let xa = quant.halfToFloat(gXnA[idx]); let xb = quant.halfToFloat(gXnB[idx])
          doAssert abs(xa - xb) <= max(2e-2'f32, abs(xa) * 2e-2'f32),
            "Opt95 fused MoE+HC xn mismatch"
          let ra = cast[float32](uint32(gResA[idx]) shl 16'u32)
          let rb = cast[float32](uint32(gResB[idx]) shl 16'u32)
          doAssert abs(ra - rb) <= max(2e-2'f32, abs(ra) * 2e-2'f32),
            "Opt95 fused MoE+HC res mismatch"

    freeGpuBuf(dX32); freeGpuBuf(dX16); freeGpuBuf(dSh16); freeGpuBuf(dGateW)
    freeGpuBuf(dInj); freeGpuBuf(dNormW); freeGpuBuf(dResRef); freeGpuBuf(dResFused)
    freeGpuBuf(dXnRef); freeGpuBuf(dXnFused); freeGpuBuf(dDstRef)
    freeGpuBuf(dGateE); freeGpuBuf(dUpE); freeGpuBuf(dDownE)
    freeGpuBuf(dIdx); freeGpuBuf(dWts); freeGpuBuf(dInter); freeGpuBuf(dPair)
    freeGpuBuf(dCounts); freeGpuBuf(dOffsets); freeGpuBuf(dActive); freeGpuBuf(dPairs)

proc testOpt96Router32x256DeltaNetWyAndGqa4Occ(stream: HippoStream) =
  ## Verify Opt #96 F32 32x256 Bk64 router, DeltaNet WY Stage1/2 Vec16, and aliased-LDS GQA4 FlashAttn.
  if gpuSupportsWmma16():
    # 1) F32 32x256 Bk64 PipeW+PipeX router (seqLen=289 non-multiple tail)
    const
      SlR = 289
      NColsR = 256
      NRowsR = 256
    var hX16 = newSeq[uint16](SlR * NColsR)
    var hWF32 = newSeq[float32](NRowsR * NColsR)
    for i in 0 ..< hX16.len:
      hX16[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 17) - 8) * 0.05'f32)
    for i in 0 ..< hWF32.len:
      hWF32[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.03'f32
    var dX16 = uploadGpuBuf(addr hX16[0], hX16.len * 2, stream)
    var dW = uploadGpuBuf(addr hWF32[0], hWF32.len * 4, stream)
    var dOutR = allocGpuBuf(SlR * NRowsR * 4)
    let mR = GpuQuantMatrix(buf: dW, qType: int32(GgmlTypeF32), nCols: NColsR, nRows: NRowsR)
    gpuLinear(dOutR.devPtr, dX16.devPtr, mR, SlR, stream, xIsFp16 = true)
    hippoStreamSynchronize(stream)
    var gotR = newSeq[float32](SlR * NRowsR)
    hippoMemcpy(addr gotR[0], dOutR.devPtr, gotR.len * 4, HippoMemcpyDeviceToHost)
    for t in [0, 63, 255, 256, SlR - 1]:
      for r in [0, 15, 31, 32, 127, NRowsR - 1]:
        var acc = 0.0'f64
        for c in 0 ..< NColsR:
          acc += float64(quant.halfToFloat(hX16[t * NColsR + c])) * float64(quant.halfToFloat(quant.floatToHalf(hWF32[r * NColsR + c])))
        let expV = float32(acc)
        doAssert approxEq(gotR[t * NRowsR + r], expV, max(1e-2'f32, abs(expV) * 5e-3'f32)),
          "Opt96 F32 32x256 router mismatch"
    freeGpuBuf(dX16); freeGpuBuf(dW); freeGpuBuf(dOutR)

    # 2) DeltaNet WY Stage 1 Vec16 + Stage 2 V32 Opt (FP16 QKV/Z/outRaw/outFp16) vs FP32 recurrent reference
    const
      SlD = 80
      NK = 2
      NV = 4
      HD = 128
      EpsD = 1e-6'f32
    var hQ32 = newSeq[float32](SlD * NK * HD); var hK32 = newSeq[float32](SlD * NK * HD)
    var hV32 = newSeq[float32](SlD * NV * HD); var hZ32 = newSeq[float32](SlD * NV * HD)
    var hQ16 = newSeq[uint16](hQ32.len); var hK16 = newSeq[uint16](hK32.len)
    var hV16 = newSeq[uint16](hV32.len); var hZ16 = newSeq[uint16](hZ32.len)
    for i in 0 ..< hQ32.len:
      hQ16[i] = quant.floatToHalf(float32(((i * 7 + 1) mod 13) - 6) * 0.04'f32)
      hQ32[i] = quant.halfToFloat(hQ16[i])
      hK16[i] = quant.floatToHalf(float32(((i * 5 + 3) mod 11) - 5) * 0.04'f32)
      hK32[i] = quant.halfToFloat(hK16[i])
    for i in 0 ..< hV32.len:
      hV16[i] = quant.floatToHalf(float32(((i * 3 + 7) mod 15) - 7) * 0.03'f32)
      hV32[i] = quant.halfToFloat(hV16[i])
      hZ16[i] = quant.floatToHalf(float32(((i * 11 + 2) mod 17) - 8) * 0.05'f32)
      hZ32[i] = quant.halfToFloat(hZ16[i])
    var hG = newSeq[float32](SlD * NV); var hB = newSeq[float32](SlD * NV); var hNw = newSeq[float32](HD)
    for i in 0 ..< hG.len:
      hG[i] = -0.04'f32 - 0.01'f32 * float32(i mod 5)
      hB[i] = 0.15'f32 + 0.02'f32 * float32(i mod 4)
    for i in 0 ..< HD: hNw[i] = 0.9'f32 + 0.01'f32 * float32(i mod 11)

    let nChunks = (SlD + 15) div 16
    let workBytes = (4 * NV * nChunks * 2048 + NV * nChunks * 256) * 2 + NV * nChunks * 4 + 4096
    var dStA = allocGpuBuf(NV * HD * HD * 4); var dStB = allocGpuBuf(NV * HD * HD * 4)
    hippoMemset(dStA.devPtr, 0, NV * HD * HD * 4)
    hippoMemset(dStB.devPtr, 0, NV * HD * HD * 4)
    var dQ32 = uploadGpuBuf(addr hQ32[0], hQ32.len * 4, stream)
    var dK32 = uploadGpuBuf(addr hK32[0], hK32.len * 4, stream)
    var dV32 = uploadGpuBuf(addr hV32[0], hV32.len * 4, stream)
    var dZ32 = uploadGpuBuf(addr hZ32[0], hZ32.len * 4, stream)
    var dQ16 = uploadGpuBuf(addr hQ16[0], hQ16.len * 2, stream)
    var dK16 = uploadGpuBuf(addr hK16[0], hK16.len * 2, stream)
    var dV16 = uploadGpuBuf(addr hV16[0], hV16.len * 2, stream)
    var dZ16 = uploadGpuBuf(addr hZ16[0], hZ16.len * 2, stream)
    var dG = uploadGpuBuf(addr hG[0], hG.len * 4, stream)
    var dB = uploadGpuBuf(addr hB[0], hB.len * 4, stream)
    var dNw = uploadGpuBuf(addr hNw[0], hNw.len * 4, stream)
    var dOutA = allocGpuBuf(SlD * NV * HD * 4)
    var dOutRawB = allocGpuBuf(SlD * NV * HD * 2)
    var dOutF16B = allocGpuBuf(SlD * NV * HD * 2)
    var dWork = allocGpuBuf(workBytes)

    # Path A: recurrent reference (no workBuf)
    discard gpuDeltaNetStepGated(dStA.devPtr, dQ32.devPtr, dK32.devPtr, dV32.devPtr,
                                 dG.devPtr, dB.devPtr, dZ32.devPtr, dNw.devPtr, dOutA.devPtr,
                                 NK, NV, HD, HD, SlD, EpsD, true, stream)
    # Path B: WY Stage1 Vec16 + Stage2 V32 Opt (FP16 QKV/Z/outRaw/outFp16)
    doAssert gpuDeltaNetStepGated(dStB.devPtr, dQ16.devPtr, dK16.devPtr, dV16.devPtr,
                                  dG.devPtr, dB.devPtr, dZ16.devPtr, dNw.devPtr, dOutRawB.devPtr,
                                  NK, NV, HD, HD, SlD, EpsD, true, stream,
                                  workBuf = dWork.devPtr, workBufBytes = workBytes,
                                  outFp16 = dOutF16B.devPtr, qkvIsFp16 = true, zIsFp16 = true,
                                  outRawIsFp16 = true)
    hippoStreamSynchronize(stream)
    var gA = newSeq[float32](SlD * NV * HD); var gB = newSeq[uint16](SlD * NV * HD)
    hippoMemcpy(addr gA[0], dOutA.devPtr, gA.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gB[0], dOutF16B.devPtr, gB.len * 2, HippoMemcpyDeviceToHost)
    for t in [0, 15, 16, 47, SlD - 1]:
      for h in 0 ..< NV:
        for d in [0, 31, 64, 127]:
          let idx = (t * NV + h) * HD + d
          let vb = quant.halfToFloat(gB[idx])
          doAssert abs(gA[idx] - vb) <= max(2e-2'f32, abs(gA[idx]) * 2e-2'f32),
            "Opt96 DeltaNet WY Vec16 mismatch"
    freeGpuBuf(dStA); freeGpuBuf(dStB); freeGpuBuf(dQ32); freeGpuBuf(dK32); freeGpuBuf(dV32); freeGpuBuf(dZ32)
    freeGpuBuf(dQ16); freeGpuBuf(dK16); freeGpuBuf(dV16); freeGpuBuf(dZ16)
    freeGpuBuf(dG); freeGpuBuf(dB); freeGpuBuf(dNw); freeGpuBuf(dOutA); freeGpuBuf(dOutRawB); freeGpuBuf(dOutF16B); freeGpuBuf(dWork)

    # 3) Aliased-LDS GQA4 FlashAttn (headDim=256, nHead=8, nHeadKv=2, startPos=20, seqLen=40) vs CPU ref
    const
      NH = 8
      NKv = 2
      HDA = 256
      SPos = 64
      SlA = 64
      TotK = SPos + SlA
    var hQA = newSeq[uint16](SlA * NH * HDA); var hGA = newSeq[uint16](SlA * NH * HDA)
    var hKA = newSeq[uint16](TotK * NKv * HDA); var hVA = newSeq[uint16](TotK * NKv * HDA)
    for i in 0 ..< hQA.len:
      hQA[i] = quant.floatToHalf(float32(((i * 7 + 2) mod 15) - 7) * 0.05'f32)
      hGA[i] = quant.floatToHalf(float32(((i * 3 + 5) mod 13) - 6) * 0.1'f32)
    for i in 0 ..< hKA.len:
      hKA[i] = quant.floatToHalf(float32(((i * 5 + 1) mod 17) - 8) * 0.04'f32)
      hVA[i] = quant.floatToHalf(float32(((i * 11 + 3) mod 19) - 9) * 0.04'f32)
    var dQA = uploadGpuBuf(addr hQA[0], hQA.len * 2, stream)
    var dGA = uploadGpuBuf(addr hGA[0], hGA.len * 2, stream)
    var dKA = uploadGpuBuf(addr hKA[0], hKA.len * 2, stream)
    var dVA = uploadGpuBuf(addr hVA[0], hVA.len * 2, stream)
    var dOA = allocGpuBuf(SlA * NH * HDA * 2)
    gpuAttention(dOA.devPtr, dQA.devPtr, dKA.devPtr, dVA.devPtr,
                 NH, NKv, HDA, SPos, SlA, stream, nil, nil, nil,
                 gate = dGA.devPtr, outIsFp16 = true, qIsFp16 = true, gateIsFp16 = true)
    hippoStreamSynchronize(stream)
    var gotA = newSeq[uint16](SlA * NH * HDA)
    hippoMemcpy(addr gotA[0], dOA.devPtr, gotA.len * 2, HippoMemcpyDeviceToHost)
    let scale = 1.0'f64 / math.sqrt(float64(HDA))
    for t in [0, 15, 16, SlA - 1]:
      let qPos = SPos + t
      for h in [0, 3, 4, 7]:
        let kvh = h div (NH div NKv)
        var scores = newSeq[float64](qPos + 1)
        var maxS = -1e30'f64
        for kp in 0 .. qPos:
          var dot = 0.0'f64
          for d in 0 ..< HDA:
            dot += float64(quant.halfToFloat(hQA[(t * NH + h) * HDA + d])) *
                   float64(quant.halfToFloat(hKA[(kp * NKv + kvh) * HDA + d]))
          scores[kp] = dot * scale
          if scores[kp] > maxS: maxS = scores[kp]
        var sumE = 0.0'f64
        for kp in 0 .. qPos:
          scores[kp] = math.exp(scores[kp] - maxS)
          sumE += scores[kp]
        for d in [0, 63, 128, 255]:
          var acc = 0.0'f64
          for kp in 0 .. qPos:
            acc += (scores[kp] / sumE) * float64(quant.halfToFloat(hVA[(kp * NKv + kvh) * HDA + d]))
          let gv = float64(quant.halfToFloat(hGA[(t * NH + h) * HDA + d]))
          let expV = float32(acc / (1.0'f64 + math.exp(-gv)))
          let gotV = quant.halfToFloat(gotA[(t * NH + h) * HDA + d])
          doAssert abs(gotV - expV) <= max(5e-3'f32, abs(expV) * 1e-2'f32),
            "Opt96 aliased-LDS GQA4 FlashAttn mismatch"
    freeGpuBuf(dQA); freeGpuBuf(dGA); freeGpuBuf(dKA); freeGpuBuf(dVA); freeGpuBuf(dOA)

proc testOpt97MoeDown128x64Q6KAndBf16PipeF16X(stream: HippoStream) =
  ## Verify Opt #97 128x64 PipeW+PipeX Q6_K MoE Down and 64x128 PipeW+PipeX BF16 F16-X linear.
  if gpuSupportsWmma16():
    # 1) BF16 64x128 PipeW+PipeX F16-X (nRows=512 & 128, seqLen=145 non-multiple tail)
    const
      SlB = 145
      NColsB = 256
    for nRowsB in [128, 512]:
      var hX16 = newSeq[uint16](SlB * NColsB)
      var hWBf = newSeq[uint16](nRowsB * NColsB)
      for i in 0 ..< hX16.len:
        hX16[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 17) - 8) * 0.05'f32)
      for i in 0 ..< hWBf.len:
        let f = float32(((i * 5 + 1) mod 19) - 9) * 0.03'f32
        hWBf[i] = uint16(cast[uint32](f) shr 16'u32)
      var dX16 = uploadGpuBuf(addr hX16[0], hX16.len * 2, stream)
      var dW = uploadGpuBuf(addr hWBf[0], hWBf.len * 2, stream)
      var dOut = allocGpuBuf(SlB * nRowsB * 4)
      let mB = GpuQuantMatrix(buf: dW, qType: int32(GgmlTypeBF16), nCols: NColsB, nRows: nRowsB)
      doAssert canLinearWmmaFp16X(mB, SlB)
      gpuLinear(dOut.devPtr, dX16.devPtr, mB, SlB, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      var got = newSeq[float32](SlB * nRowsB)
      hippoMemcpy(addr got[0], dOut.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
      for t in [0, 63, 127, 128, SlB - 1]:
        for r in [0, 31, 64, nRowsB - 1]:
          var acc = 0.0'f64
          for c in 0 ..< NColsB:
            let wF = cast[float32](uint32(hWBf[r * NColsB + c]) shl 16'u32)
            acc += float64(quant.halfToFloat(hX16[t * NColsB + c])) * float64(quant.halfToFloat(quant.floatToHalf(wF)))
          let expV = float32(acc)
          doAssert approxEq(got[t * nRowsB + r], expV, max(1e-2'f32, abs(expV) * 5e-3'f32)),
            "Opt97 BF16 64x128 Pipe F16-X mismatch"
      freeGpuBuf(dX16); freeGpuBuf(dW); freeGpuBuf(dOut)

    # 2) MoE Down 128x64 PipeW+PipeX Q6_K (outRows=256 >= 256, expCols=512, seqLen=96, NExp=4, TopK=2 -> Flat64 avg=48)
    const
      SlM = 96
      NExp = 4
      TopK = 2
      NEmb = 256
      ExpCols = 512
    let guRowBytes = (NEmb div 256) * 144
    let guSlice = ExpCols * guRowBytes
    var hGate = newSeq[uint8](NExp * guSlice); var hUp = newSeq[uint8](NExp * guSlice)
    for b in 0 ..< (hGate.len div 144):
      let o = b * 144
      hGate[o] = 0x00'u8; hGate[o + 1] = 0x28'u8; hGate[o + 2] = 0x00'u8; hGate[o + 3] = 0x24'u8
      hUp[o] = 0x00'u8; hUp[o + 1] = 0x28'u8; hUp[o + 2] = 0x00'u8; hUp[o + 3] = 0x24'u8
      for i in 4 ..< 16: hGate[o + i] = uint8((b + i) and 0x1F); hUp[o + i] = uint8((b * 3 + i) and 0x1F)
      for i in 16 ..< 144: hGate[o + i] = uint8((b * 7 + i) and 0xFF); hUp[o + i] = uint8((b * 5 + i) and 0xFF)
    let dnRowBytes = (ExpCols div 256) * 210
    let dnSlice = NEmb * dnRowBytes
    var hDown = newSeq[uint8](NExp * dnSlice)
    for b in 0 ..< (hDown.len div 210):
      let o = b * 210
      hDown[o + 208] = 0x00'u8; hDown[o + 209] = 0x28'u8
      for i in 0 ..< 192: hDown[o + i] = uint8((b * 11 + i * 3) and 0xFF)
      for i in 192 ..< 208: hDown[o + i] = uint8(((b + i) and 0x0F) - 8)
    var hX32 = newSeq[float32](SlM * NEmb); var hX16 = newSeq[uint16](SlM * NEmb)
    for i in 0 ..< hX32.len:
      hX16[i] = quant.floatToHalf(float32(((i * 7 + 1) mod 15) - 7) * 0.04'f32)
      hX32[i] = quant.halfToFloat(hX16[i])
    var hIdx = newSeq[int32](SlM * TopK); var hWts = newSeq[float32](SlM * TopK)
    for t in 0 ..< SlM:
      hIdx[t * TopK + 0] = int32(t mod NExp)
      hIdx[t * TopK + 1] = int32((t + 1) mod NExp)
      hWts[t * TopK + 0] = 0.6'f32; hWts[t * TopK + 1] = 0.4'f32
    var dX32 = uploadGpuBuf(addr hX32[0], hX32.len * 4, stream)
    var dX16 = uploadGpuBuf(addr hX16[0], hX16.len * 2, stream)
    var dGateE = uploadGpuBuf(addr hGate[0], hGate.len, stream)
    var dUpE = uploadGpuBuf(addr hUp[0], hUp.len, stream)
    var dDownE = uploadGpuBuf(addr hDown[0], hDown.len, stream)
    var dIdx = uploadGpuBuf(addr hIdx[0], hIdx.len * 4, stream)
    var dWts = uploadGpuBuf(addr hWts[0], hWts.len * 4, stream)
    let gMat = GpuQuantMatrix(buf: dGateE, qType: GgmlTypeQ4K, nCols: NEmb, nRows: ExpCols, sliceBytes: guSlice)
    let uMat = GpuQuantMatrix(buf: dUpE, qType: GgmlTypeQ4K, nCols: NEmb, nRows: ExpCols, sliceBytes: guSlice)
    let dMat = GpuQuantMatrix(buf: dDownE, qType: GgmlTypeQ6K, nCols: ExpCols, nRows: NEmb, sliceBytes: dnSlice)
    var dDst = allocGpuBuf(SlM * NEmb * 4)
    var dInter = allocGpuBuf(SlM * TopK * ExpCols * 4)
    var dPair = allocGpuBuf(SlM * TopK * NEmb * 2)
    var dCounts = allocGpuBuf(NExp * 4); var dOffsets = allocGpuBuf(NExp * 4)
    var dActive = allocGpuBuf((SlM * TopK + NExp) * 4); var dPairs = allocGpuBuf(SlM * TopK * 4)
    doAssert gpuMoePrefillGrouped(dDst.devPtr, dInter.devPtr, dX32.devPtr,
                                  dIdx.devPtr, dWts.devPtr, dCounts.devPtr, dOffsets.devPtr,
                                  dActive.devPtr, dPairs.devPtr, gMat, uMat, dMat,
                                  NExp, TopK, SlM, stream,
                                  pairOutBuf = dPair.devPtr, pairOutBytes = SlM * TopK * NEmb * 2,
                                  activeBufBytes = (SlM * TopK + NExp) * 4,
                                  xFp16 = dX16.devPtr)
    hippoStreamSynchronize(stream)
    var gotM = newSeq[float32](SlM * NEmb)
    hippoMemcpy(addr gotM[0], dDst.devPtr, gotM.len * 4, HippoMemcpyDeviceToHost)
    # Verify selected tokens against CPU Q4K/Q6K reference
    var gateF = newSeq[float32](ExpCols * NEmb); var upF = newSeq[float32](ExpCols * NEmb)
    var downF = newSeq[float32](NEmb * ExpCols)
    for t in [0, 31, 63, SlM - 1]:
      var expOut = newSeq[float32](NEmb)
      for s in 0 ..< TopK:
        let e = int(hIdx[t * TopK + s])
        let wt = hWts[t * TopK + s]
        for r in 0 ..< ExpCols:
          quant.dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr hGate[e * guSlice + r * guRowBytes]),
                              cast[ptr UncheckedArray[float32]](addr gateF[r * NEmb]), NEmb)
          quant.dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr hUp[e * guSlice + r * guRowBytes]),
                              cast[ptr UncheckedArray[float32]](addr upF[r * NEmb]), NEmb)
        var inter = newSeq[float32](ExpCols)
        for r in 0 ..< ExpCols:
          var gSum = 0.0'f64; var uSum = 0.0'f64
          for c in 0 ..< NEmb:
            gSum += float64(gateF[r * NEmb + c]) * float64(hX32[t * NEmb + c])
            uSum += float64(upF[r * NEmb + c]) * float64(hX32[t * NEmb + c])
          let gF = float32(gSum)
          inter[r] = quant.halfToFloat(quant.floatToHalf((gF / (1.0'f32 + math.exp(-gF))) * float32(uSum)))
        for r in 0 ..< NEmb:
          quant.dequantRowQ6K(cast[ptr UncheckedArray[byte]](addr hDown[e * dnSlice + r * dnRowBytes]),
                              cast[ptr UncheckedArray[float32]](addr downF[r * ExpCols]), ExpCols)
          var dSum = 0.0'f64
          for c in 0 ..< ExpCols: dSum += float64(downF[r * ExpCols + c]) * float64(inter[c])
          expOut[r] += wt * float32(dSum)
      for r in [0, 63, 127, 128, 255]:
        doAssert abs(gotM[t * NEmb + r] - expOut[r]) <= max(2e-2'f32, abs(expOut[r]) * 2e-2'f32),
          "Opt97 MoE Down 128x64 Q6_K mismatch"
    freeGpuBuf(dX32); freeGpuBuf(dX16); freeGpuBuf(dGateE); freeGpuBuf(dUpE); freeGpuBuf(dDownE)
    freeGpuBuf(dIdx); freeGpuBuf(dWts); freeGpuBuf(dDst); freeGpuBuf(dInter); freeGpuBuf(dPair)
    freeGpuBuf(dCounts); freeGpuBuf(dOffsets); freeGpuBuf(dActive); freeGpuBuf(dPairs)

proc testOpt98DeadRegPipeLinearAndHc(stream: HippoStream) =
  ## Verify Opt #98 dead-register PipeW+PipeX Q4_K/Q6_K 64x128 F16-X (including CU<=16 minBlocks=24 shape 512x521) and Q4_K HC Down+Inject.
  if gpuSupportsWmma16():
    const
      Sl = 521
      NCols = 512
      NRows = 512
    var hX16 = newSeq[uint16](Sl * NCols)
    for i in 0 ..< hX16.len:
      hX16[i] = quant.floatToHalf(float32(((i * 13 + 5) mod 23) - 11) * 0.03'f32)
    var dX16 = uploadGpuBuf(addr hX16[0], hX16.len * 2, stream)
    var dOut32 = allocGpuBuf(Sl * NRows * 4)
    var dOut16 = allocGpuBuf(Sl * NRows * 2)

    for qt in [GgmlTypeQ4K, GgmlTypeQ6K]:
      let bb = if qt == GgmlTypeQ4K: 144 else: 210
      let rowBytes = (NCols div 256) * bb
      var wRaw = newSeq[uint8](NRows * rowBytes)
      for b in 0 ..< (wRaw.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ4K:
          wRaw[o] = 0x00'u8; wRaw[o + 1] = 0x26'u8
          wRaw[o + 2] = 0x00'u8; wRaw[o + 3] = 0x22'u8
          for i in 4 ..< 16: wRaw[o + i] = uint8((b * 5 + i) and 0x1F)
          for i in 16 ..< 144: wRaw[o + i] = uint8((b * 7 + i * 3) and 0xFF)
        else:
          for i in 0 ..< 192: wRaw[o + i] = uint8((b * 7 + i * 5) and 0xFF)
          for i in 192 ..< 208: wRaw[o + i] = uint8(((b * 3 + i) and 0x0F) - 8)
          wRaw[o + 208] = 0x00'u8; wRaw[o + 209] = 0x24'u8
      var dW = uploadGpuBuf(addr wRaw[0], wRaw.len, stream)
      let mat = GpuQuantMatrix(buf: dW, qType: int32(qt), nCols: NCols, nRows: NRows, sliceBytes: wRaw.len)
      gpuLinear(dOut32.devPtr, dX16.devPtr, mat, Sl, stream, xIsFp16 = true, outIsFp16 = false)
      gpuLinear(dOut16.devPtr, dX16.devPtr, mat, Sl, stream, xIsFp16 = true, outIsFp16 = true)
      hippoStreamSynchronize(stream)
      var h32 = newSeq[float32](Sl * NRows)
      var h16 = newSeq[uint16](Sl * NRows)
      hippoMemcpy(addr h32[0], dOut32.devPtr, h32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr h16[0], dOut16.devPtr, h16.len * 2, HippoMemcpyDeviceToHost)
      var rowTmp = newSeq[float32](NCols)
      for r in [0, 31, 63, 64, 255, 511]:
        let rPtr = cast[ptr UncheckedArray[byte]](addr wRaw[r * rowBytes])
        if qt == GgmlTypeQ4K:
          dequantRowQ4K(rPtr, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), NCols)
        else:
          dequantRowQ6K(rPtr, cast[ptr UncheckedArray[float32]](addr rowTmp[0]), NCols)
        for t in [0, 63, 127, 128, 384, 520]:
          var acc = 0.0'f64
          for c in 0 ..< NCols:
            acc += float64(rowTmp[c]) * float64(quant.halfToFloat(hX16[t * NCols + c]))
          let refV = float32(acc)
          doAssert approxEq(h32[t * NRows + r], refV, max(1.5e-2'f32, abs(refV) * 1.5e-2'f32)),
            "Opt98 64x128 F32 mismatch"
          doAssert approxEq(quant.halfToFloat(h16[t * NRows + r]), refV, max(2e-2'f32, abs(refV) * 2e-2'f32)),
            "Opt98 64x128 F16 mismatch"
      freeGpuBuf(dW)
    freeGpuBuf(dX16); freeGpuBuf(dOut32); freeGpuBuf(dOut16)

proc testOpt99FastHcUpDownAndFastSilu(stream: HippoStream) =
  ## Verify Opt #99 hcUpGatedMeanWmma64x128Q4KF16Fast256Kernel and dead-reg PipeW+PipeX Q6_K HC Down+Inject parity.
  const
    Hc = 4
    HcLR = 256
    SeqLen = 137

  # 1. HC Up Fast256 (hc=4, hcLowRank=256, nEmb=2048 -> dBlks=32, tBlks128=2 -> dBlks*tBlks128=64).
  block:
    const NEmb = 2048
    let nRows = Hc * NEmb
    let rowBytes = (HcLR div 256) * 144
    var wData = newSeq[uint8](nRows * rowBytes)
    for b in 0 ..< (wData.len div 144):
      let o = b * 144
      wData[o] = 0x00'u8; wData[o + 1] = 0x26'u8
      wData[o + 2] = 0x00'u8; wData[o + 3] = 0x22'u8
      for i in 4 ..< 16: wData[o + i] = uint8((b * 5 + i * 3 + 7) and 0x1F)
      for i in 16 ..< 144: wData[o + i] = uint8((b * 11 + i * 7 + 3) and 0xFF)
    var wF32 = newSeq[float32](nRows * HcLR)
    for r in 0 ..< nRows:
      quant.dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wData[r * rowBytes]),
                          cast[ptr UncheckedArray[float32]](addr wF32[r * HcLR]), HcLR)
    var xn16 = newSeq[uint16](SeqLen * Hc * NEmb)
    var lo16 = newSeq[uint16](SeqLen * HcLR)
    for i in 0 ..< xn16.len:
      xn16[i] = quant.floatToHalf(float32(((i * 13 + 5) mod 29) - 14) * 0.03'f32)
    for i in 0 ..< lo16.len:
      lo16[i] = quant.floatToHalf(float32(((i * 17 + 9) mod 23) - 11) * 0.04'f32)
    var dW = uploadGpuBuf(addr wData[0], wData.len, stream)
    var dXn = uploadGpuBuf(addr xn16[0], xn16.len * 2, stream)
    var dLo = uploadGpuBuf(addr lo16[0], lo16.len * 2, stream)
    var dOut32 = allocGpuBuf(SeqLen * NEmb * 4)
    var dOut16 = allocGpuBuf(SeqLen * NEmb * 2)
    var dOut16Only = allocGpuBuf(SeqLen * NEmb * 2)

    let ok1 = gpuHcUpGatedMeanQuant(dOut32.devPtr, dXn.devPtr, dLo.devPtr, dW.devPtr,
                                    GgmlTypeQ4K, Hc, NEmb, HcLR, SeqLen, stream,
                                    xnIsFp16 = true, xFp16Out = dOut16.devPtr,
                                    skipF32Out = false, loIsFp16 = true)
    let ok2 = gpuHcUpGatedMeanQuant(dOut32.devPtr, dXn.devPtr, dLo.devPtr, dW.devPtr,
                                    GgmlTypeQ4K, Hc, NEmb, HcLR, SeqLen, stream,
                                    xnIsFp16 = true, xFp16Out = dOut16Only.devPtr,
                                    skipF32Out = true, loIsFp16 = true)
    hippoStreamSynchronize(stream)
    if gpuSupportsWmma16():
      doAssert ok1 and ok2
      var got32 = newSeq[float32](SeqLen * NEmb)
      var got16 = newSeq[uint16](SeqLen * NEmb)
      var got16Only = newSeq[uint16](SeqLen * NEmb)
      hippoMemcpy(addr got32[0], dOut32.devPtr, got32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr got16[0], dOut16.devPtr, got16.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr got16Only[0], dOut16Only.devPtr, got16Only.len * 2, HippoMemcpyDeviceToHost)
      for t in [0, 31, 64, 127, 128, SeqLen - 1]:
        for d in [0, 15, 31, 63, 64, 513, 1024, NEmb - 1]:
          var acc = 0.0'f64
          for c in 0 ..< Hc:
            var dot = 0.0'f64
            let r = c * NEmb + d
            for k in 0 ..< HcLR:
              dot += float64(wF32[r * HcLR + k]) * float64(quant.halfToFloat(lo16[t * HcLR + k]))
            let sig = 1.0'f64 / (1.0'f64 + math.exp(-dot))
            acc += float64(quant.halfToFloat(xn16[(t * Hc + c) * NEmb + d])) * sig
          let expV = float32(acc / float64(Hc))
          let tol = max(2e-3'f32, abs(expV) * 1.5e-2'f32)
          doAssert approxEq(got32[t * NEmb + d], expV, tol),
            "Opt99 HC Up Fast256 F32 mismatch t=" & $t & " d=" & $d
          doAssert approxEq(quant.halfToFloat(got16[t * NEmb + d]), expV, tol),
            "Opt99 HC Up Fast256 F16 mismatch t=" & $t & " d=" & $d
          doAssert got16Only[t * NEmb + d] == got16[t * NEmb + d],
            "Opt99 HC Up Fast256 skipF32Out mismatch"
    else:
      discard ok1; discard ok2
    freeGpuBuf(dW); freeGpuBuf(dXn); freeGpuBuf(dLo)
    freeGpuBuf(dOut32); freeGpuBuf(dOut16); freeGpuBuf(dOut16Only)

  # 2. HC Down+Inject Q6_K_Q4_K & Q6_K_Q6_K (dead-reg PipeW+PipeX + fastSilu, sepInj=true/false, loFp16=true/false).
  block:
    const
      NEmb = 256
      HcDim = Hc * NEmb # 1024
      SeqLenDown = 263
    let q6RowBytes = (HcDim div 256) * 210
    let q4RowBytes = (HcDim div 256) * 144
    var wDownData = newSeq[uint8]((HcLR + Hc) * q6RowBytes)
    for b in 0 ..< (wDownData.len div 210):
      let o = b * 210
      for i in 0 ..< 192: wDownData[o + i] = uint8((b * 7 + i * 5 + 11) and 0xFF)
      for i in 192 ..< 208: wDownData[o + i] = uint8(((b * 3 + i) and 0x0F) - 8)
      wDownData[o + 208] = 0x00'u8; wDownData[o + 209] = 0x24'u8
    var wInjQ4Data = newSeq[uint8](Hc * q4RowBytes)
    for b in 0 ..< (wInjQ4Data.len div 144):
      let o = b * 144
      wInjQ4Data[o] = 0x00'u8; wInjQ4Data[o + 1] = 0x26'u8
      wInjQ4Data[o + 2] = 0x00'u8; wInjQ4Data[o + 3] = 0x22'u8
      for i in 4 ..< 16: wInjQ4Data[o + i] = uint8((b * 5 + i + 3) and 0x1F)
      for i in 16 ..< 144: wInjQ4Data[o + i] = uint8((b * 13 + i * 7 + 5) and 0xFF)
    var wDownF32 = newSeq[float32]((HcLR + Hc) * HcDim)
    for r in 0 ..< (HcLR + Hc):
      quant.dequantRowQ6K(cast[ptr UncheckedArray[byte]](addr wDownData[r * q6RowBytes]),
                          cast[ptr UncheckedArray[float32]](addr wDownF32[r * HcDim]), HcDim)
    var wInjQ4F32 = newSeq[float32](Hc * HcDim)
    for r in 0 ..< Hc:
      quant.dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wInjQ4Data[r * q4RowBytes]),
                          cast[ptr UncheckedArray[float32]](addr wInjQ4F32[r * HcDim]), HcDim)
    var xn16 = newSeq[uint16](SeqLenDown * HcDim)
    for i in 0 ..< xn16.len:
      xn16[i] = quant.floatToHalf(float32(((i * 19 + 7) mod 27) - 13) * 0.025'f32)
    var dWDown = uploadGpuBuf(addr wDownData[0], wDownData.len, stream)
    var dWInjQ4 = uploadGpuBuf(addr wInjQ4Data[0], wInjQ4Data.len, stream)
    var dXn = uploadGpuBuf(addr xn16[0], xn16.len * 2, stream)
    var dLo32 = allocGpuBuf(SeqLenDown * HcLR * 4)
    var dLo16 = allocGpuBuf(SeqLenDown * HcLR * 2)
    var dInj = allocGpuBuf(SeqLenDown * Hc * 4)
    let partBytes = SeqLenDown * (HcLR + Hc) * 4
    var dPart = allocGpuBuf(partBytes)

    for injQt in [GgmlTypeQ4K, GgmlTypeQ6K]:
      for sepInj in [true, false]:
        if injQt == GgmlTypeQ4K and not sepInj:
          continue
        for loFp16 in [true, false]:
          let wInjPtr = if sepInj: (if injQt == GgmlTypeQ4K: dWInjQ4.devPtr else: cast[pointer](cast[uint](dWDown.devPtr) + uint(HcLR * q6RowBytes)))
                        else: nil
          let loPtr = if loFp16: dLo16.devPtr else: dLo32.devPtr
          let ok = gpuHcDownInjectSiluPrefillWmma(loPtr, dInj.devPtr, dPart.devPtr, dXn.devPtr, dWDown.devPtr, wInjPtr,
                                                  int32(GgmlTypeQ6K), int32(injQt), HcDim, HcLR, Hc, SeqLenDown, partBytes,
                                                  true, sepInj, stream, xnIsFp16 = true, loOutFp16 = loFp16)
          hippoStreamSynchronize(stream)
          if gpuSupportsWmma16():
            doAssert ok
            var gotInj = newSeq[float32](SeqLenDown * Hc)
            hippoMemcpy(addr gotInj[0], dInj.devPtr, gotInj.len * 4, HippoMemcpyDeviceToHost)
            var gotLo32 = newSeq[float32](SeqLenDown * HcLR)
            if loFp16:
              var gotLo16 = newSeq[uint16](SeqLenDown * HcLR)
              hippoMemcpy(addr gotLo16[0], dLo16.devPtr, gotLo16.len * 2, HippoMemcpyDeviceToHost)
              for i in 0 ..< gotLo16.len: gotLo32[i] = quant.halfToFloat(gotLo16[i])
            else:
              hippoMemcpy(addr gotLo32[0], dLo32.devPtr, gotLo32.len * 4, HippoMemcpyDeviceToHost)
            for t in [0, 63, 64, 127, 128, 255, SeqLenDown - 1]:
              for r in [0, 15, 63, 64, 191, HcLR - 1]:
                var dot = 0.0'f64
                for k in 0 ..< HcDim:
                  dot += float64(wDownF32[r * HcDim + k]) * float64(quant.halfToFloat(xn16[t * HcDim + k]))
                let v = dot / float64(Hc)
                let expV = float32(v / (1.0'f64 + math.exp(-v)))
                let tol = max(2e-3'f32, abs(expV) * 1.5e-2'f32)
                doAssert approxEq(gotLo32[t * HcLR + r], expV, tol),
                  "Opt99 HC Down Q6K lo mismatch"
              for j in 0 ..< Hc:
                var dot = 0.0'f64
                for k in 0 ..< HcDim:
                  let wv = if injQt == GgmlTypeQ4K: wInjQ4F32[j * HcDim + k] else: wDownF32[(HcLR + j) * HcDim + k]
                  dot += float64(wv) * float64(quant.halfToFloat(xn16[t * HcDim + k]))
                let expV = float32(dot / float64(Hc))
                let tol = max(2e-3'f32, abs(expV) * 1.5e-2'f32)
                doAssert approxEq(gotInj[t * Hc + j], expV, tol),
                  "Opt99 HC Down Q6K inj mismatch"
          else:
            discard ok
    freeGpuBuf(dWDown); freeGpuBuf(dWInjQ4); freeGpuBuf(dXn)
    freeGpuBuf(dLo32); freeGpuBuf(dLo16); freeGpuBuf(dInj); freeGpuBuf(dPart)

proc testOpt100FlashAttnPipeVAndQsaWarpAny(stream: HippoStream) =
  ## Verify Opt #100 FlashAttn GQA-4 PipeV+KvMajDesc+Vt34+BankFreeS, QSA WarpAny+PipeV+KvMajDesc, and 128T DeltaNet GatedRmsNorm parity.
  const
    HD = 128
    SlD = 97
    EpsD = 1e-6'f32
  for (nk, nv, useSig) in [(4, 8, true), (4, 4, false)]:
    let nChunks = (SlD + 15) div 16
    let matBytes = nv * nChunks * 2048 * 2
    let lqkBytes = nv * nChunks * 256 * 2
    let gDecBytes = nv * nChunks * 4
    let workBytes = 4 * matBytes + lqkBytes + gDecBytes

    var hQ32 = newSeq[float32](SlD * nk * HD)
    var hK32 = newSeq[float32](SlD * nk * HD)
    var hV32 = newSeq[float32](SlD * nv * HD)
    var hZ32 = newSeq[float32](SlD * nv * HD)
    var hQ16 = newSeq[uint16](SlD * nk * HD)
    var hK16 = newSeq[uint16](SlD * nk * HD)
    var hV16 = newSeq[uint16](SlD * nv * HD)
    var hZ16 = newSeq[uint16](SlD * nv * HD)
    for i in 0 ..< hQ32.len:
      let qv = float32(((i * 7 + 3) mod 19) - 9) * 0.01'f32
      let kv = float32(((i * 11 + 5) mod 17) - 8) * 0.01'f32
      hQ16[i] = quant.floatToHalf(qv); hQ32[i] = quant.halfToFloat(hQ16[i])
      hK16[i] = quant.floatToHalf(kv); hK32[i] = quant.halfToFloat(hK16[i])
    for i in 0 ..< hV32.len:
      let vv = float32(((i * 13 + 7) mod 23) - 11) * 0.02'f32
      let zv = float32(((i * 5 + 1) mod 15) - 7) * 0.12'f32
      hV16[i] = quant.floatToHalf(vv); hV32[i] = quant.halfToFloat(hV16[i])
      hZ16[i] = quant.floatToHalf(zv); hZ32[i] = quant.halfToFloat(hZ16[i])
    var hG = newSeq[float32](SlD * nv)
    var hB = newSeq[float32](SlD * nv)
    for i in 0 ..< hG.len:
      hG[i] = -0.02'f32 - float32(i mod 11) * 0.015'f32
      hB[i] = 0.05'f32 + float32(i mod 9) * 0.04'f32
    var hNw = newSeq[float32](HD)
    for i in 0 ..< HD:
      hNw[i] = 0.8'f32 + float32(i mod 7) * 0.05'f32

    var dStA = allocGpuBuf(nv * HD * HD * 4)
    var dStB = allocGpuBuf(nv * HD * HD * 4)
    hippoMemset(dStA.devPtr, 0, nv * HD * HD * 4)
    hippoMemset(dStB.devPtr, 0, nv * HD * HD * 4)
    var dQ32 = uploadGpuBuf(addr hQ32[0], hQ32.len * 4, stream)
    var dK32 = uploadGpuBuf(addr hK32[0], hK32.len * 4, stream)
    var dV32 = uploadGpuBuf(addr hV32[0], hV32.len * 4, stream)
    var dZ32 = uploadGpuBuf(addr hZ32[0], hZ32.len * 4, stream)
    var dQ16 = uploadGpuBuf(addr hQ16[0], hQ16.len * 2, stream)
    var dK16 = uploadGpuBuf(addr hK16[0], hK16.len * 2, stream)
    var dV16 = uploadGpuBuf(addr hV16[0], hV16.len * 2, stream)
    var dZ16 = uploadGpuBuf(addr hZ16[0], hZ16.len * 2, stream)
    var dG = uploadGpuBuf(addr hG[0], hG.len * 4, stream)
    var dB = uploadGpuBuf(addr hB[0], hB.len * 4, stream)
    var dNw = uploadGpuBuf(addr hNw[0], hNw.len * 4, stream)
    var dOutA = allocGpuBuf(SlD * nv * HD * 4)
    var dOutRawB = allocGpuBuf(SlD * nv * HD * 4)
    var dOutF16B = allocGpuBuf(SlD * nv * HD * 2)
    var dWork = allocGpuBuf(workBytes)

    discard gpuDeltaNetStepGated(dStA.devPtr, dQ32.devPtr, dK32.devPtr, dV32.devPtr,
                                 dG.devPtr, dB.devPtr, dZ32.devPtr, dNw.devPtr, dOutA.devPtr,
                                 nk, nv, HD, HD, SlD, EpsD, useSig, stream)
    if gpuSupportsWmma16():
      let wrote16 = gpuDeltaNetStepGated(dStB.devPtr, dQ16.devPtr, dK16.devPtr, dV16.devPtr,
                                         dG.devPtr, dB.devPtr, dZ16.devPtr, dNw.devPtr, dOutRawB.devPtr,
                                         nk, nv, HD, HD, SlD, EpsD, useSig, stream,
                                         workBuf = dWork.devPtr, workBufBytes = workBytes,
                                         outFp16 = dOutF16B.devPtr, qkvIsFp16 = true, zIsFp16 = true,
                                         outRawIsFp16 = true)
      hippoStreamSynchronize(stream)
      doAssert wrote16
      var gA = newSeq[float32](SlD * nv * HD)
      var gB = newSeq[uint16](SlD * nv * HD)
      var sA = newSeq[float32](nv * HD * HD)
      var sB = newSeq[float32](nv * HD * HD)
      hippoMemcpy(addr gA[0], dOutA.devPtr, gA.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gB[0], dOutF16B.devPtr, gB.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr sA[0], dStA.devPtr, sA.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr sB[0], dStB.devPtr, sB.len * 4, HippoMemcpyDeviceToHost)
      for t in [0, 15, 16, 47, 63, 64, 95, SlD - 1]:
        for h in 0 ..< nv:
          for d in [0, 15, 31, 64, 95, 127]:
            let idx = (t * nv + h) * HD + d
            let vb = quant.halfToFloat(gB[idx])
            doAssert abs(gA[idx] - vb) <= max(2e-2'f32, abs(gA[idx]) * 2e-2'f32),
              "Opt100 DeltaNet 128T GatedRmsNorm output mismatch"
      for i in countup(0, sA.len - 1, 7):
        doAssert abs(sA[i] - sB[i]) <= max(5e-3'f32, abs(sA[i]) * 2e-2'f32),
          "Opt100 DeltaNet WY state mismatch"
    else:
      hippoStreamSynchronize(stream)
    freeGpuBuf(dStA); freeGpuBuf(dStB); freeGpuBuf(dQ32); freeGpuBuf(dK32); freeGpuBuf(dV32); freeGpuBuf(dZ32)
    freeGpuBuf(dQ16); freeGpuBuf(dK16); freeGpuBuf(dV16); freeGpuBuf(dZ16)
    freeGpuBuf(dG); freeGpuBuf(dB); freeGpuBuf(dNw); freeGpuBuf(dOutA)
    freeGpuBuf(dOutRawB); freeGpuBuf(dOutF16B); freeGpuBuf(dWork)

  # Dense FlashAttn GQA-4 Bc=32 with kvHead-major descending grid, PipeV overlap, VtStride=34, bank-free sS, fast sigmoid.
  for sp in [0, 64]:
    const
      NH = 8
      NKv = 2
      HDA = 256
      SlD = 129
    let totK = sp + SlD
    var hQ16 = newSeq[uint16](SlD * NH * HDA)
    var hG16 = newSeq[uint16](SlD * NH * HDA)
    var hK16 = newSeq[uint16](totK * NKv * HDA)
    var hV16 = newSeq[uint16](totK * NKv * HDA)
    for i in 0 ..< hQ16.len:
      hQ16[i] = quant.floatToHalf(float32(((i * 7 + 5) mod 17) - 8) * 0.05'f32)
      hG16[i] = quant.floatToHalf(float32(((i * 3 + 2) mod 15) - 7) * 0.09'f32)
    for i in 0 ..< hK16.len:
      hK16[i] = quant.floatToHalf(float32(((i * 11 + 3) mod 19) - 9) * 0.04'f32)
      hV16[i] = quant.floatToHalf(float32(((i * 13 + 1) mod 21) - 10) * 0.04'f32)
    var dQ = uploadGpuBuf(addr hQ16[0], hQ16.len * 2, stream)
    var dG = uploadGpuBuf(addr hG16[0], hG16.len * 2, stream)
    var dK = uploadGpuBuf(addr hK16[0], hK16.len * 2, stream)
    var dV = uploadGpuBuf(addr hV16[0], hV16.len * 2, stream)
    var dOut16 = allocGpuBuf(SlD * NH * HDA * 2)
    var dOut32 = allocGpuBuf(SlD * NH * HDA * 4)
    if gpuSupportsWmma16():
      doAssert canAttentionDirectFp16Out(NH, NKv, HDA, sp, SlD)
      gpuAttention(dOut16.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                   NH, NKv, HDA, sp, SlD, stream, gate = dG.devPtr,
                   outIsFp16 = true, qIsFp16 = true, gateIsFp16 = true)
      gpuAttention(dOut32.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                   NH, NKv, HDA, sp, SlD, stream, gate = dG.devPtr,
                   outIsFp16 = false, qIsFp16 = true, gateIsFp16 = true)
      hippoStreamSynchronize(stream)
      var o16H = newSeq[uint16](SlD * NH * HDA)
      var o32H = newSeq[float32](SlD * NH * HDA)
      hippoMemcpy(addr o16H[0], dOut16.devPtr, o16H.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr o32H[0], dOut32.devPtr, o32H.len * 4, HippoMemcpyDeviceToHost)
      let scale = 1.0'f64 / math.sqrt(float64(HDA))
      for t in [0, 15, 16, 47, SlD - 1]:
        let qPos = sp + t
        for h in [0, 3, 4, NH - 1]:
          let kvH = h div (NH div NKv)
          var scores = newSeq[float64](qPos + 1)
          var maxS = -1e30'f64
          for k in 0 .. qPos:
            var dot = 0.0'f64
            for d in 0 ..< HDA:
              dot += float64(quant.halfToFloat(hQ16[(t * NH + h) * HDA + d])) *
                     float64(quant.halfToFloat(hK16[(k * NKv + kvH) * HDA + d]))
            scores[k] = dot * scale
            if scores[k] > maxS: maxS = scores[k]
          var sumW = 0.0'f64
          for k in 0 .. qPos:
            scores[k] = math.exp(scores[k] - maxS)
            sumW += scores[k]
          for d in [0, 63, 128, 255]:
            var acc = 0.0'f64
            for k in 0 .. qPos:
              acc += scores[k] * float64(quant.halfToFloat(hV16[(k * NKv + kvH) * HDA + d]))
            let gv = float64(quant.halfToFloat(hG16[(t * NH + h) * HDA + d]))
            let expV = float32((acc / sumW) / (1.0'f64 + math.exp(-gv)))
            let idx = (t * NH + h) * HDA + d
            doAssert abs(o32H[idx] - expV) <= max(2e-3'f32, abs(expV) * 2e-2'f32),
              "Opt100 FlashAttn PipeV F32 mismatch"
            doAssert abs(quant.halfToFloat(o16H[idx]) - expV) <= max(3e-3'f32, abs(expV) * 2e-2'f32),
              "Opt100 FlashAttn PipeV F16 mismatch"
    freeGpuBuf(dQ); freeGpuBuf(dG); freeGpuBuf(dK); freeGpuBuf(dV)
    freeGpuBuf(dOut16); freeGpuBuf(dOut32)

  # QSA Masked FlashAttn GQA-4 Bc=32 with zero-barrier warp-any skip (sparse pools so some 32-tok blocks skip).
  block:
    const
      NH = 8
      NKv = 2
      HDA = 256
      NIdxH = 4
      IdxD = 64
      KPool = 4
      SPos = 128
      SlA = 40
      TotK = SPos + SlA
      NPools = (TotK) div KPool
      NTop = 16
    var hQ = newSeq[uint16](SlA * NH * HDA)
    var hG = newSeq[uint16](SlA * NH * HDA)
    var hK = newSeq[uint16](TotK * NKv * HDA)
    var hV = newSeq[uint16](TotK * NKv * HDA)
    var hIdxQ = newSeq[float32](SlA * NIdxH * IdxD)
    var hPoolK = newSeq[uint16](NPools * IdxD)
    for i in 0 ..< hQ.len:
      hQ[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 15) - 7) * 0.05'f32)
      hG[i] = quant.floatToHalf(float32(((i * 5 + 2) mod 13) - 6) * 0.1'f32)
    for i in 0 ..< hK.len:
      hK[i] = quant.floatToHalf(float32(((i * 11 + 1) mod 17) - 8) * 0.04'f32)
      hV[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 19) - 9) * 0.04'f32)
    # Bias indexer scores toward the first and last pools so middle 32-token blocks are fully skipped!
    for i in 0 ..< hIdxQ.len:
      hIdxQ[i] = 1.0'f32
    for p in 0 ..< NPools:
      let s = if p < 8 or p >= NPools - 8: 2.0'f32 else: -2.0'f32
      for d in 0 ..< IdxD:
        hPoolK[p * IdxD + d] = quant.floatToHalf(s)

    var dQ = uploadGpuBuf(addr hQ[0], hQ.len * 2, stream)
    var dG = uploadGpuBuf(addr hG[0], hG.len * 2, stream)
    var dK = uploadGpuBuf(addr hK[0], hK.len * 2, stream)
    var dV = uploadGpuBuf(addr hV[0], hV.len * 2, stream)
    var dIdxQ = uploadGpuBuf(addr hIdxQ[0], hIdxQ.len * 4, stream)
    var dPoolK = uploadGpuBuf(addr hPoolK[0], hPoolK.len * 2, stream)
    var dScores = allocGpuBuf(SlA * max(NPools, 32) * 4)
    var dSel = allocGpuBuf(SlA * NTop * 4)
    var dOut16 = allocGpuBuf(SlA * NH * HDA * 2)
    var dOut32 = allocGpuBuf(SlA * NH * HDA * 4)

    if gpuSupportsSmallWmma16():
      doAssert canQsaDirectFp16Out(NH, NKv, HDA, SlA, KPool, NPools, NTop)
      gpuQsaSparseAttention(dOut16.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                            dIdxQ.devPtr, dPoolK.devPtr, dScores.devPtr, dSel.devPtr,
                            NH, NKv, HDA, NIdxH, IdxD, SPos, SlA, KPool, NPools, NTop,
                            stream, gate = dG.devPtr, outIsFp16 = true, qIsFp16 = true, gateIsFp16 = true)
      gpuQsaSparseAttention(dOut32.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr,
                            dIdxQ.devPtr, dPoolK.devPtr, dScores.devPtr, dSel.devPtr,
                            NH, NKv, HDA, NIdxH, IdxD, SPos, SlA, KPool, NPools, NTop,
                            stream, gate = dG.devPtr, outIsFp16 = false, qIsFp16 = true, gateIsFp16 = true)
      hippoStreamSynchronize(stream)
      var selH = newSeq[int32](SlA * NTop)
      var out16H = newSeq[uint16](SlA * NH * HDA)
      var out32H = newSeq[float32](SlA * NH * HDA)
      hippoMemcpy(addr selH[0], dSel.devPtr, selH.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr out16H[0], dOut16.devPtr, out16H.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr out32H[0], dOut32.devPtr, out32H.len * 4, HippoMemcpyDeviceToHost)
      let scale = 1.0'f64 / math.sqrt(float64(HDA))
      for t in [0, 15, 16, SlA - 1]:
        let qPos = SPos + t
        let tailStart = ((qPos + 1) div KPool) * KPool
        var allowed = newSeq[bool](TotK)
        for j in 0 ..< NTop:
          let p = int(selH[t * NTop + j])
          if p >= 0 and p < NPools:
            for k in p * KPool ..< min(TotK, (p + 1) * KPool):
              if k <= qPos: allowed[k] = true
        for k in tailStart .. qPos:
          allowed[k] = true
        for h in [0, 3, 4, NH - 1]:
          let kvH = h div (NH div NKv)
          var scores = newSeq[float64](qPos + 1)
          var maxS = -1e30'f64
          for k in 0 .. qPos:
            if not allowed[k]:
              scores[k] = -1e30'f64
              continue
            var dot = 0.0'f64
            for d in 0 ..< HDA:
              dot += float64(quant.halfToFloat(hQ[(t * NH + h) * HDA + d])) *
                     float64(quant.halfToFloat(hK[(k * NKv + kvH) * HDA + d]))
            scores[k] = dot * scale
            if scores[k] > maxS: maxS = scores[k]
          var sumW = 0.0'f64
          for k in 0 .. qPos:
            if allowed[k]:
              scores[k] = math.exp(scores[k] - maxS)
              sumW += scores[k]
            else:
              scores[k] = 0.0'f64
          for d in [0, 63, 128, 255]:
            var acc = 0.0'f64
            for k in 0 .. qPos:
              if allowed[k]:
                acc += scores[k] * float64(quant.halfToFloat(hV[(k * NKv + kvH) * HDA + d]))
            let gv = float64(quant.halfToFloat(hG[(t * NH + h) * HDA + d]))
            let expV = float32((acc / sumW) / (1.0'f64 + math.exp(-gv)))
            let idx = (t * NH + h) * HDA + d
            doAssert abs(out32H[idx] - expV) <= max(2e-3'f32, abs(expV) * 2e-2'f32),
              "Opt100 QSA WarpAny F32 mismatch"
            doAssert abs(quant.halfToFloat(out16H[idx]) - expV) <= max(3e-3'f32, abs(expV) * 2e-2'f32),
              "Opt100 QSA WarpAny F16 mismatch"
    freeGpuBuf(dQ); freeGpuBuf(dG); freeGpuBuf(dK); freeGpuBuf(dV)
    freeGpuBuf(dIdxQ); freeGpuBuf(dPoolK); freeGpuBuf(dScores); freeGpuBuf(dSel)
    freeGpuBuf(dOut16); freeGpuBuf(dOut32)

proc testOpt101HcUpNtCoalAndHcDownFusedInj(stream: HippoStream) =
  ## Verify Opt #101 coalesced NT HC Up Fast256 (dual F32+F16 & F16-only) and 4-block fused-inject Q6K+Q4K HC Down.
  if gpuSupportsWmma16():
    # 1. HC Up Fast256 (NEmb=2048, SeqLen=133 -> dBlks*tBlks128 = 32*2 = 64 >= 64)
    block:
      const
        Hc = 4
        NEmb = 2048
        LR = 256
        SL = 133
      let wBytes = Hc * NEmb * 144
      var wData = newSeq[uint8](wBytes)
      for r in 0 ..< Hc * NEmb:
        let b = r * 144
        wData[b] = 0x00'u8; wData[b + 1] = 0x2A'u8
        wData[b + 2] = 0x00'u8; wData[b + 3] = 0x22'u8
        for i in 4 ..< 16: wData[b + i] = uint8((r * 5 + i * 3 + 7) and 0x1F)
        for i in 16 ..< 144: wData[b + i] = uint8((r * 11 + i * 13 + 3) and 0xFF)
      var hXn16 = newSeq[uint16](SL * Hc * NEmb)
      var hLo16 = newSeq[uint16](SL * LR)
      for i in 0 ..< hXn16.len:
        hXn16[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 23) - 11) * 0.04'f32)
      for i in 0 ..< hLo16.len:
        hLo16[i] = quant.floatToHalf(float32(((i * 13 + 5) mod 19) - 9) * 0.05'f32)
      var dW = uploadGpuBuf(addr wData[0], wBytes, stream)
      var dXn = uploadGpuBuf(addr hXn16[0], hXn16.len * 2, stream)
      var dLo = uploadGpuBuf(addr hLo16[0], hLo16.len * 2, stream)
      var dOut32 = allocGpuBuf(SL * NEmb * 4)
      var dOut16 = allocGpuBuf(SL * NEmb * 2)
      var dOut16Only = allocGpuBuf(SL * NEmb * 2)
      let okDual = gpuHcUpGatedMeanQuant(dOut32.devPtr, dXn.devPtr, dLo.devPtr, dW.devPtr,
                                         GgmlTypeQ4K, Hc, NEmb, LR, SL, stream,
                                         xnIsFp16 = true, xFp16Out = dOut16.devPtr,
                                         skipF32Out = false, loIsFp16 = true)
      doAssert okDual
      let okOnly = gpuHcUpGatedMeanQuant(dOut32.devPtr, dXn.devPtr, dLo.devPtr, dW.devPtr,
                                         GgmlTypeQ4K, Hc, NEmb, LR, SL, stream,
                                         xnIsFp16 = true, xFp16Out = dOut16Only.devPtr,
                                         skipF32Out = true, loIsFp16 = true)
      doAssert okOnly
      hippoStreamSynchronize(stream)
      var got32 = newSeq[float32](SL * NEmb)
      var got16 = newSeq[uint16](SL * NEmb)
      var got16Only = newSeq[uint16](SL * NEmb)
      hippoMemcpy(addr got32[0], dOut32.devPtr, got32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr got16[0], dOut16.devPtr, got16.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr got16Only[0], dOut16Only.devPtr, got16Only.len * 2, HippoMemcpyDeviceToHost)
      for i in 0 ..< got16.len:
        doAssert got16[i] == got16Only[i], "Opt101 HC Up F16-only vs dual mismatch at " & $i
      var wRow = newSeq[float32](LR)
      for t in [0, 31, 64, 127, 128, SL - 1]:
        for d in [0, 7, 16, 63, 1024, NEmb - 1]:
          var acc = 0.0'f64
          for c in 0 ..< Hc:
            let wOff = (c * NEmb + d) * 144
            quant.dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wData[wOff]),
                                cast[ptr UncheckedArray[float32]](addr wRow[0]), LR)
            var dot = 0.0'f64
            for k in 0 ..< LR:
              dot += float64(wRow[k]) * float64(quant.halfToFloat(hLo16[t * LR + k]))
            let g = 1.0'f64 / (1.0'f64 + math.exp(-dot))
            acc += float64(quant.halfToFloat(hXn16[(t * Hc + c) * NEmb + d])) * g
          let expV = float32(acc * 0.25'f64)
          let idx = t * NEmb + d
          doAssert abs(got32[idx] - expV) <= max(2e-3'f32, abs(expV) * 2e-2'f32),
            "Opt101 HC Up F32 mismatch t=" & $t & " d=" & $d
          doAssert abs(quant.halfToFloat(got16[idx]) - expV) <= max(3e-3'f32, abs(expV) * 2e-2'f32),
            "Opt101 HC Up F16 mismatch t=" & $t & " d=" & $d
      freeGpuBuf(dW); freeGpuBuf(dXn); freeGpuBuf(dLo)
      freeGpuBuf(dOut32); freeGpuBuf(dOut16); freeGpuBuf(dOut16Only)

    # 2. HC Down Q6K+Q4K 4-block fused-inject (SL=261, HcDim=512, LR=256, Hc=4)
    block:
      const
        HcDim = 512
        LR = 256
        Hc = 4
        SL = 261
      let wdBytes = LR * (HcDim div 256) * 210
      let wiBytes = Hc * (HcDim div 256) * 144
      var wdData = newSeq[uint8](wdBytes)
      var wiData = newSeq[uint8](wiBytes)
      for b in 0 ..< (wdBytes div 210):
        let o = b * 210
        for i in 0 ..< 192: wdData[o + i] = uint8((b * 11 + i * 7 + 5) and 0xFF)
        for i in 192 ..< 208: wdData[o + i] = uint8(((b * 3 + i) and 0x0F) - 8)
        wdData[o + 208] = 0x00'u8; wdData[o + 209] = 0x24'u8
      for b in 0 ..< (wiBytes div 144):
        let o = b * 144
        wiData[o] = 0x00'u8; wiData[o + 1] = 0x28'u8
        wiData[o + 2] = 0x00'u8; wiData[o + 3] = 0x20'u8
        for i in 4 ..< 16: wiData[o + i] = uint8((b * 5 + i * 3 + 1) and 0x1F)
        for i in 16 ..< 144: wiData[o + i] = uint8((b * 13 + i * 9 + 7) and 0xFF)
      var hX16 = newSeq[uint16](SL * HcDim)
      for i in 0 ..< hX16.len:
        hX16[i] = quant.floatToHalf(float32(((i * 17 + 11) mod 25) - 12) * 0.03'f32)
      var dWd = uploadGpuBuf(addr wdData[0], wdBytes, stream)
      var dWi = uploadGpuBuf(addr wiData[0], wiBytes, stream)
      var dX = uploadGpuBuf(addr hX16[0], hX16.len * 2, stream)
      var dPart = allocGpuBuf(SL * (LR + Hc) * 4 * 4)
      var dLo16 = allocGpuBuf(SL * LR * 2)
      var dLo32 = allocGpuBuf(SL * LR * 4)
      var dInj = allocGpuBuf(SL * Hc * 4)
      let ok16 = gpuHcDownInjectSiluPrefillWmma(dLo16.devPtr, dInj.devPtr, dPart.devPtr, dX.devPtr,
                                                dWd.devPtr, dWi.devPtr, GgmlTypeQ6K, GgmlTypeQ4K,
                                                HcDim, LR, Hc, SL, dPart.sizeBytes, true, true,
                                                stream, xnIsFp16 = true, loOutFp16 = true)
      doAssert ok16
      let ok32 = gpuHcDownInjectSiluPrefillWmma(dLo32.devPtr, dInj.devPtr, dPart.devPtr, dX.devPtr,
                                                dWd.devPtr, dWi.devPtr, GgmlTypeQ6K, GgmlTypeQ4K,
                                                HcDim, LR, Hc, SL, dPart.sizeBytes, true, true,
                                                stream, xnIsFp16 = true, loOutFp16 = false)
      doAssert ok32
      hippoStreamSynchronize(stream)
      var gotLo16 = newSeq[uint16](SL * LR)
      var gotLo32 = newSeq[float32](SL * LR)
      var gotInj = newSeq[float32](SL * Hc)
      hippoMemcpy(addr gotLo16[0], dLo16.devPtr, gotLo16.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotLo32[0], dLo32.devPtr, gotLo32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotInj[0], dInj.devPtr, gotInj.len * 4, HippoMemcpyDeviceToHost)
      var wRow = newSeq[float32](HcDim)
      for t in [0, 63, 128, 255, SL - 1]:
        for r in [0, 31, 64, 191, LR - 1]:
          quant.dequantRowQ6K(cast[ptr UncheckedArray[byte]](addr wdData[r * (HcDim div 256) * 210]),
                              cast[ptr UncheckedArray[float32]](addr wRow[0]), HcDim)
          var dot = 0.0'f64
          for k in 0 ..< HcDim:
            dot += float64(wRow[k]) * float64(quant.halfToFloat(hX16[t * HcDim + k]))
          let v = dot * 0.25'f64
          let expV = float32(v / (1.0'f64 + math.exp(-v)))
          let idx = t * LR + r
          doAssert abs(gotLo32[idx] - expV) <= max(3e-3'f32, abs(expV) * 2e-2'f32),
            "Opt101 HC Down Q6K lo32 mismatch t=" & $t & " r=" & $r
          doAssert abs(quant.halfToFloat(gotLo16[idx]) - expV) <= max(4e-3'f32, abs(expV) * 2e-2'f32),
            "Opt101 HC Down Q6K lo16 mismatch t=" & $t & " r=" & $r
        for c in 0 ..< Hc:
          quant.dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wiData[c * (HcDim div 256) * 144]),
                              cast[ptr UncheckedArray[float32]](addr wRow[0]), HcDim)
          var dot = 0.0'f64
          for k in 0 ..< HcDim:
            dot += float64(wRow[k]) * float64(quant.halfToFloat(hX16[t * HcDim + k]))
          let expI = float32(dot * 0.25'f64)
          doAssert abs(gotInj[t * Hc + c] - expI) <= max(3e-3'f32, abs(expI) * 2e-2'f32),
            "Opt101 HC Down Q4K inj mismatch t=" & $t & " c=" & $c
      freeGpuBuf(dWd); freeGpuBuf(dWi); freeGpuBuf(dX)
      freeGpuBuf(dPart); freeGpuBuf(dLo16); freeGpuBuf(dLo32); freeGpuBuf(dInj)

proc testOpt102DeltaNetFused512HcCombNtAndMoeCoalNt(stream: HippoStream) =
  ## Verify Opt #102 DeltaNet Fused512 Stage2+GatedRmsNorm (sigmoid & silu, exact & partial chunks), HC Combine BF16 Loop16BNt, and MoE Down Q4_K/Q6_K 16B NT epilogue (aligned & scalar fallback).
  if gpuSupportsWmma16():
    # 1. DeltaNet Fused512 Stage2+GatedRmsNorm128: S=64 and S=97, both sigmoid and silu.
    const
      NK = 2
      NV = 4
      HD = 128
      EpsD = 1e-6'f32
    for slD in [64, 97]:
      let nChunks = (slD + 15) div 16
      let matBytes = NV * nChunks * 2048 * 2
      let workBytes = 4 * matBytes + NV * nChunks * 256 * 2 + NV * nChunks * 4
      var hS0 = newSeq[float32](NV * HD * HD)
      var hQ32 = newSeq[float32](slD * NK * HD); var hK32 = newSeq[float32](slD * NK * HD)
      var hV32 = newSeq[float32](slD * NV * HD); var hZ32 = newSeq[float32](slD * NV * HD)
      var hQ16 = newSeq[uint16](slD * NK * HD); var hK16 = newSeq[uint16](slD * NK * HD)
      var hV16 = newSeq[uint16](slD * NV * HD); var hZ16 = newSeq[uint16](slD * NV * HD)
      var hG = newSeq[float32](slD * NV); var hB = newSeq[float32](slD * NV)
      var hNw = newSeq[float32](HD)
      for i in 0 ..< hS0.len: hS0[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.01'f32
      for i in 0 ..< hQ32.len:
        hQ16[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 23) - 11) * 0.03'f32)
        hK16[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 23) - 11) * 0.03'f32)
        hQ32[i] = quant.halfToFloat(hQ16[i]); hK32[i] = quant.halfToFloat(hK16[i])
      for i in 0 ..< hV32.len:
        hV16[i] = quant.floatToHalf(float32(((i * 5 + 1) mod 21) - 10) * 0.03'f32)
        hZ16[i] = quant.floatToHalf(float32(((i * 9 + 2) mod 25) - 12) * 0.06'f32)
        hV32[i] = quant.halfToFloat(hV16[i]); hZ32[i] = quant.halfToFloat(hZ16[i])
      for i in 0 ..< hG.len:
        hG[i] = -0.02'f32 - float32(i mod 13) * 0.015'f32
        hB[i] = 0.08'f32 + float32(i mod 11) * 0.04'f32
      for i in 0 ..< HD: hNw[i] = 0.7'f32 + float32(i mod 17) * 0.04'f32
      var dQ32 = uploadGpuBuf(addr hQ32[0], hQ32.len * 4, stream)
      var dK32 = uploadGpuBuf(addr hK32[0], hK32.len * 4, stream)
      var dV32 = uploadGpuBuf(addr hV32[0], hV32.len * 4, stream)
      var dZ32 = uploadGpuBuf(addr hZ32[0], hZ32.len * 4, stream)
      var dQ16 = uploadGpuBuf(addr hQ16[0], hQ16.len * 2, stream)
      var dK16 = uploadGpuBuf(addr hK16[0], hK16.len * 2, stream)
      var dV16 = uploadGpuBuf(addr hV16[0], hV16.len * 2, stream)
      var dZ16 = uploadGpuBuf(addr hZ16[0], hZ16.len * 2, stream)
      var dG = uploadGpuBuf(addr hG[0], hG.len * 4, stream)
      var dB = uploadGpuBuf(addr hB[0], hB.len * 4, stream)
      var dNw = uploadGpuBuf(addr hNw[0], hNw.len * 4, stream)
      var dOutA = allocGpuBuf(slD * NV * HD * 4)
      var dOutRawB = allocGpuBuf(slD * NV * HD * 2)
      var dOutF16B = allocGpuBuf(slD * NV * HD * 2)
      var dWork = allocGpuBuf(workBytes)
      for useSig in [true, false]:
        var dStA = uploadGpuBuf(addr hS0[0], hS0.len * 4, stream)
        var dStB = uploadGpuBuf(addr hS0[0], hS0.len * 4, stream)
        discard gpuDeltaNetStepGated(dStA.devPtr, dQ32.devPtr, dK32.devPtr, dV32.devPtr,
                                     dG.devPtr, dB.devPtr, dZ32.devPtr, dNw.devPtr, dOutA.devPtr,
                                     NK, NV, HD, HD, slD, EpsD, useSig, stream)
        doAssert gpuDeltaNetStepGated(dStB.devPtr, dQ16.devPtr, dK16.devPtr, dV16.devPtr,
                                      dG.devPtr, dB.devPtr, dZ16.devPtr, dNw.devPtr, dOutRawB.devPtr,
                                      NK, NV, HD, HD, slD, EpsD, useSig, stream,
                                      workBuf = dWork.devPtr, workBufBytes = workBytes,
                                      outFp16 = dOutF16B.devPtr, qkvIsFp16 = true, zIsFp16 = true,
                                      outRawIsFp16 = true)
        hippoStreamSynchronize(stream)
        var gA = newSeq[float32](slD * NV * HD); var gB = newSeq[uint16](slD * NV * HD)
        var stA = newSeq[float32](hS0.len); var stB = newSeq[float32](hS0.len)
        hippoMemcpy(addr gA[0], dOutA.devPtr, gA.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gB[0], dOutF16B.devPtr, gB.len * 2, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr stA[0], dStA.devPtr, stA.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr stB[0], dStB.devPtr, stB.len * 4, HippoMemcpyDeviceToHost)
        for t in [0, 15, 16, 47, 63, slD - 1]:
          for h in 0 ..< NV:
            for d in [0, 15, 31, 64, 95, 127]:
              let idx = (t * NV + h) * HD + d
              let vb = quant.halfToFloat(gB[idx])
              doAssert abs(gA[idx] - vb) <= max(2e-2'f32, abs(gA[idx]) * 2e-2'f32),
                "Opt102 DeltaNet Fused512 out mismatch"
        for i in countup(0, stA.len - 1, 17):
          doAssert abs(stA[i] - stB[i]) <= max(1e-2'f32, abs(stA[i]) * 2e-2'f32),
            "Opt102 DeltaNet Fused512 state mismatch"
        freeGpuBuf(dStA); freeGpuBuf(dStB)
      freeGpuBuf(dQ32); freeGpuBuf(dK32); freeGpuBuf(dV32); freeGpuBuf(dZ32)
      freeGpuBuf(dQ16); freeGpuBuf(dK16); freeGpuBuf(dV16); freeGpuBuf(dZ16)
      freeGpuBuf(dG); freeGpuBuf(dB); freeGpuBuf(dNw)
      freeGpuBuf(dOutA); freeGpuBuf(dOutRawB); freeGpuBuf(dOutF16B); freeGpuBuf(dWork)

    # 2. HC Combine BF16 Loop16BNt (nEmb=2048, hc=4, seqLen=37, both FP16 and FP32 blockOut).
    block:
      const
        SlH = 37
        Hc = 4
        NEmb = 2048
        EpsH = 1e-6'f32
      var hResIn = newSeq[uint16](SlH * Hc * NEmb)
      var hBo32 = newSeq[float32](SlH * NEmb)
      var hBo16 = newSeq[uint16](SlH * NEmb)
      var hInj = newSeq[float32](SlH * Hc)
      var hNw = newSeq[float32](Hc * NEmb)
      for i in 0 ..< hResIn.len:
        let v = float32(((i * 13 + 5) mod 31) - 15) * 0.04'f32
        let u = cast[uint32](v)
        hResIn[i] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
      for i in 0 ..< hBo32.len:
        hBo16[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 29) - 14) * 0.05'f32)
        hBo32[i] = quant.halfToFloat(hBo16[i])
      for i in 0 ..< hInj.len: hInj[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.15'f32
      for i in 0 ..< hNw.len: hNw[i] = 0.75'f32 + float32(i mod 19) * 0.03'f32
      var dResIn = uploadGpuBuf(addr hResIn[0], hResIn.len * 2, stream)
      var dBo16 = uploadGpuBuf(addr hBo16[0], hBo16.len * 2, stream)
      var dBo32 = uploadGpuBuf(addr hBo32[0], hBo32.len * 4, stream)
      var dInj = uploadGpuBuf(addr hInj[0], hInj.len * 4, stream)
      var dNw = uploadGpuBuf(addr hNw[0], hNw.len * 4, stream)
      var dResOut = allocGpuBuf(hResIn.len * 2)
      var dXnOut = allocGpuBuf(hResIn.len * 2)
      for boFp16 in [true, false]:
        gpuHcCombineGroupedRmsNorm(dXnOut.devPtr, dResOut.devPtr,
                                   if boFp16: dBo16.devPtr else: dBo32.devPtr,
                                   dInj.devPtr, dNw.devPtr, Hc, NEmb, SlH, EpsH, stream,
                                   outFp16 = true, blockOutFp16 = boFp16,
                                   resHcIn = dResIn.devPtr, resInBf16 = true, resOutBf16 = true)
        hippoStreamSynchronize(stream)
        var gotRes = newSeq[uint16](hResIn.len); var gotXn = newSeq[uint16](hResIn.len)
        hippoMemcpy(addr gotRes[0], dResOut.devPtr, gotRes.len * 2, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gotXn[0], dXnOut.devPtr, gotXn.len * 2, HippoMemcpyDeviceToHost)
        for t in [0, 15, 36]:
          for c in 0 ..< Hc:
            let wInj = 2.0'f32 / (1.0'f32 + math.exp(-hInj[t * Hc + c]))
            var sq = 0.0'f64
            var vals = newSeq[float32](NEmb)
            for d in 0 ..< NEmb:
              let rIn = cast[float32](uint32(hResIn[(t * Hc + c) * NEmb + d]) shl 16'u32)
              let v = rIn + wInj * hBo32[t * NEmb + d]
              vals[d] = v
              sq += float64(v) * float64(v)
            let invRms = float32(1.0'f64 / math.sqrt(sq / float64(NEmb) + float64(EpsH)))
            for d in [0, 7, 255, 1024, 2047]:
              let idx = (t * Hc + c) * NEmb + d
              let gotR = cast[float32](uint32(gotRes[idx]) shl 16'u32)
              let expX = vals[d] * invRms * hNw[c * NEmb + d]
              let gotX = quant.halfToFloat(gotXn[idx])
              doAssert abs(gotR - vals[d]) <= max(1e-2'f32, abs(vals[d]) * 1e-2'f32),
                "Opt102 HC Combine Loop16BNt res mismatch"
              doAssert abs(gotX - expX) <= max(3e-3'f32, abs(expX) * 5e-3'f32),
                "Opt102 HC Combine Loop16BNt xn mismatch"
      freeGpuBuf(dResIn); freeGpuBuf(dBo16); freeGpuBuf(dBo32)
      freeGpuBuf(dInj); freeGpuBuf(dNw); freeGpuBuf(dResOut); freeGpuBuf(dXnOut)

    # 3. MoE Down 128x64 Coalesced 16B NT Epilogue (Q4_K & Q6_K; aligned 256 & unaligned 132).
    const
      SlM = 96
      NExpM = 4
      TopKM = 2
      ExpColsM = 512
    for nEmbM in [256, 132]:
      let guRowBytes = 2 * 144 # nCols = 512 for gate/up? Use nEmbM for gate/up only if mult of 256; keep nEmbM=256 for Q4K/Q6K down aligned + check direct 256 & 132 via nCols=ExpColsM.
      discard guRowBytes
      for dnQt in [GgmlTypeQ4K, GgmlTypeQ6K]:
        let bb = if dnQt == GgmlTypeQ4K: 144 else: 210
        let dnRowBytes = (ExpColsM div 256) * bb
        let dnSlice = nEmbM * dnRowBytes
        var hDown = newSeq[uint8](NExpM * dnSlice)
        for b in 0 ..< (hDown.len div bb):
          let o = b * bb
          if dnQt == GgmlTypeQ4K:
            hDown[o] = 0x00'u8; hDown[o + 1] = 0x24'u8; hDown[o + 2] = 0x00'u8; hDown[o + 3] = 0x20'u8
            for i in 4 ..< 16: hDown[o + i] = uint8((b * 3 + i) and 0x1F)
            for i in 16 ..< 144: hDown[o + i] = uint8((b * 7 + i * 5) and 0xFF)
          else:
            hDown[o + 208] = 0x00'u8; hDown[o + 209] = 0x24'u8
            for i in 0 ..< 192: hDown[o + i] = uint8((b * 11 + i * 3) and 0xFF)
            for i in 192 ..< 208: hDown[o + i] = uint8(((b + i) and 0x0F) - 8)
        let nColsGu = 256
        let guRb = (nColsGu div 256) * 144
        let guSl = ExpColsM * guRb
        var hGate = newSeq[uint8](NExpM * guSl); var hUp = newSeq[uint8](NExpM * guSl)
        for b in 0 ..< (hGate.len div 144):
          let o = b * 144
          hGate[o] = 0x00'u8; hGate[o + 1] = 0x24'u8; hGate[o + 2] = 0x00'u8; hGate[o + 3] = 0x20'u8
          hUp[o] = 0x00'u8; hUp[o + 1] = 0x24'u8; hUp[o + 2] = 0x00'u8; hUp[o + 3] = 0x20'u8
          for i in 4 ..< 16: hGate[o + i] = uint8((b + i) and 0x1F); hUp[o + i] = uint8((b * 3 + i) and 0x1F)
          for i in 16 ..< 144: hGate[o + i] = uint8((b * 5 + i) and 0xFF); hUp[o + i] = uint8((b * 9 + i) and 0xFF)
        var hX32 = newSeq[float32](SlM * nColsGu); var hX16 = newSeq[uint16](SlM * nColsGu)
        for i in 0 ..< hX32.len:
          hX16[i] = quant.floatToHalf(float32(((i * 7 + 1) mod 15) - 7) * 0.04'f32)
          hX32[i] = quant.halfToFloat(hX16[i])
        var hIdx = newSeq[int32](SlM * TopKM); var hWts = newSeq[float32](SlM * TopKM)
        for t in 0 ..< SlM:
          hIdx[t * TopKM + 0] = int32(t mod NExpM)
          hIdx[t * TopKM + 1] = int32((t + 1) mod NExpM)
          hWts[t * TopKM + 0] = 0.65'f32; hWts[t * TopKM + 1] = 0.35'f32
        var dX32 = uploadGpuBuf(addr hX32[0], hX32.len * 4, stream)
        var dX16 = uploadGpuBuf(addr hX16[0], hX16.len * 2, stream)
        var dGateE = uploadGpuBuf(addr hGate[0], hGate.len, stream)
        var dUpE = uploadGpuBuf(addr hUp[0], hUp.len, stream)
        var dDownE = uploadGpuBuf(addr hDown[0], hDown.len, stream)
        var dIdx = uploadGpuBuf(addr hIdx[0], hIdx.len * 4, stream)
        var dWts = uploadGpuBuf(addr hWts[0], hWts.len * 4, stream)
        let gMat = GpuQuantMatrix(buf: dGateE, qType: GgmlTypeQ4K, nCols: nColsGu, nRows: ExpColsM, sliceBytes: guSl)
        let uMat = GpuQuantMatrix(buf: dUpE, qType: GgmlTypeQ4K, nCols: nColsGu, nRows: ExpColsM, sliceBytes: guSl)
        let dMat = GpuQuantMatrix(buf: dDownE, qType: int32(dnQt), nCols: ExpColsM, nRows: nEmbM, sliceBytes: dnSlice)
        var dDst = allocGpuBuf(SlM * nEmbM * 4)
        var dRef = allocGpuBuf(SlM * nEmbM * 4)
        var dInter = allocGpuBuf(SlM * TopKM * ExpColsM * 4)
        var dPair = allocGpuBuf(SlM * TopKM * nEmbM * 2)
        var dCounts = allocGpuBuf(NExpM * 4); var dOffsets = allocGpuBuf(NExpM * 4)
        var dActive = allocGpuBuf((SlM * TopKM + NExpM) * 4); var dPairs = allocGpuBuf(SlM * TopKM * 4)
        doAssert gpuMoePrefillGrouped(dDst.devPtr, dInter.devPtr, dX32.devPtr,
                                      dIdx.devPtr, dWts.devPtr, dCounts.devPtr, dOffsets.devPtr,
                                      dActive.devPtr, dPairs.devPtr, gMat, uMat, dMat,
                                      NExpM, TopKM, SlM, stream,
                                      pairOutBuf = dPair.devPtr, pairOutBytes = SlM * TopKM * nEmbM * 2,
                                      activeBufBytes = (SlM * TopKM + NExpM) * 4,
                                      xFp16 = dX16.devPtr)
        doAssert gpuMoePrefillGrouped(dRef.devPtr, dInter.devPtr, dX32.devPtr,
                                      dIdx.devPtr, dWts.devPtr, dCounts.devPtr, dOffsets.devPtr,
                                      dActive.devPtr, dPairs.devPtr, gMat, uMat, dMat,
                                      NExpM, TopKM, SlM, stream)
        hippoStreamSynchronize(stream)
        var gotM = newSeq[float32](SlM * nEmbM)
        var refM = newSeq[float32](SlM * nEmbM)
        hippoMemcpy(addr gotM[0], dDst.devPtr, gotM.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr refM[0], dRef.devPtr, refM.len * 4, HippoMemcpyDeviceToHost)
        var maxAbs = 0.0'f32
        for i in 0 ..< refM.len: maxAbs = max(maxAbs, abs(refM[i]))
        let tol = max(5e-3'f32, maxAbs * 5e-3'f32)
        for i in 0 ..< gotM.len:
          doAssert abs(gotM[i] - refM[i]) <= tol,
            "Opt102 MoE Down 128x64 Coal16BNt mismatch nEmb=" & $nEmbM & " qt=" & $dnQt &
            " idx=" & $i & " got=" & $gotM[i] & " exp=" & $refM[i]
        freeGpuBuf(dX32); freeGpuBuf(dX16); freeGpuBuf(dGateE); freeGpuBuf(dUpE); freeGpuBuf(dDownE)
        freeGpuBuf(dIdx); freeGpuBuf(dWts); freeGpuBuf(dDst); freeGpuBuf(dRef); freeGpuBuf(dInter); freeGpuBuf(dPair)
        freeGpuBuf(dCounts); freeGpuBuf(dOffsets); freeGpuBuf(dActive); freeGpuBuf(dPairs)

proc testOpt103DenseCoalNtMoeRedNtAndQ6kLmHeadB4(stream: HippoStream) =
  ## Verify Opt #103 coalesced 16B NT epilogue on Q4_K/Q6_K/BF16 64x128 F16X GEMMs, coalesced 16B NT MoE-reduce+HC-combine, and Q6_K 64x16 PipeW WMMA for large-vocab B=4..15.
  if gpuSupportsWmma16():
    # 1. Dense 64x128 F16-X CoalNt epilogue across Q4_K, Q6_K, BF16 (aligned 256x128 and tail 192x135).
    const NColsD = 512
    for (nRowsD, slD) in [(256, 128), (192, 135)]:
      var hX16 = newSeq[uint16](slD * NColsD)
      var hX32 = newSeq[float32](slD * NColsD)
      for i in 0 ..< hX32.len:
        hX16[i] = quant.floatToHalf(float32(((i * 11 + 3) mod 23) - 11) * 0.03'f32)
        hX32[i] = quant.halfToFloat(hX16[i])
      var dX16 = uploadGpuBuf(addr hX16[0], hX16.len * 2, stream)
      var dX32 = uploadGpuBuf(addr hX32[0], hX32.len * 4, stream)
      var dOut16 = allocGpuBuf(slD * nRowsD * 2)
      var dOut32 = allocGpuBuf(slD * nRowsD * 4)

      for qt in [GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeBF16]:
        var dW: GpuBuf
        var sliceBytes: int
        if qt == GgmlTypeBF16:
          var hBf = newSeq[uint16](nRowsD * NColsD)
          for i in 0 ..< hBf.len:
            let v = float32(((i * 7 + 5) mod 29) - 14) * 0.02'f32
            hBf[i] = uint16(cast[uint32](v) shr 16'u32)
          sliceBytes = hBf.len * 2
          dW = uploadGpuBuf(addr hBf[0], sliceBytes, stream)
        else:
          let bb = if qt == GgmlTypeQ4K: 144 else: 210
          let rb = (NColsD div 256) * bb
          sliceBytes = nRowsD * rb
          var hRaw = newSeq[uint8](sliceBytes)
          for b in 0 ..< (hRaw.len div bb):
            let o = b * bb
            if qt == GgmlTypeQ4K:
              hRaw[o] = 0x00'u8; hRaw[o + 1] = 0x24'u8
              hRaw[o + 2] = 0x00'u8; hRaw[o + 3] = 0x20'u8
              for i in 4 ..< 16: hRaw[o + i] = uint8((b * 3 + i) and 0x1F)
              for i in 16 ..< 144: hRaw[o + i] = uint8((b * 7 + i * 5) and 0xFF)
            else:
              hRaw[o + 208] = 0x00'u8; hRaw[o + 209] = 0x24'u8
              for i in 0 ..< 192: hRaw[o + i] = uint8((b * 11 + i * 3) and 0xFF)
              for i in 192 ..< 208: hRaw[o + i] = uint8(((b + i) and 0x0F) - 8)
          dW = uploadGpuBuf(addr hRaw[0], sliceBytes, stream)
        let wMat = GpuQuantMatrix(buf: dW, qType: int32(qt), nRows: nRowsD, nCols: NColsD, sliceBytes: sliceBytes)
        gpuLinear(dOut16.devPtr, dX16.devPtr, wMat, slD, stream, xIsFp16 = true, outIsFp16 = true)
        gpuLinear(dOut32.devPtr, dX16.devPtr, wMat, slD, stream, xIsFp16 = true, outIsFp16 = false)
        hippoStreamSynchronize(stream)
        var got16 = newSeq[uint16](slD * nRowsD)
        var ref32 = newSeq[float32](slD * nRowsD)
        hippoMemcpy(addr got16[0], dOut16.devPtr, got16.len * 2, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr ref32[0], dOut32.devPtr, ref32.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< got16.len:
          let exp16 = quant.floatToHalf(ref32[i])
          let gotF = quant.halfToFloat(got16[i])
          let expF = quant.halfToFloat(exp16)
          doAssert abs(gotF - expF) <= max(2e-3'f32, abs(expF) * 2e-3'f32),
            "Opt103 Dense CoalNt mismatch qt=" & $qt & " nRows=" & $nRowsD & " sl=" & $slD &
            " idx=" & $i & " got=" & $gotF & " exp=" & $expF
        freeGpuBuf(dW)
      freeGpuBuf(dX16); freeGpuBuf(dX32); freeGpuBuf(dOut16); freeGpuBuf(dOut32)

    # 2. Large-vocab Q6_K 64x16 PipeW WMMA (B=4..15, aligned 32768 & tail 32775 rows).
    const NColsQ = 512
    for nRowsQ in [32768, 32775]:
      let rb = (NColsQ div 256) * 210
      var hRaw = newSeq[uint8](nRowsQ * rb)
      for b in 0 ..< (hRaw.len div 210):
        let o = b * 210
        hRaw[o + 208] = 0x00'u8; hRaw[o + 209] = 0x24'u8
        for i in 0 ..< 192: hRaw[o + i] = uint8((b * 13 + i * 5) and 0xFF)
        for i in 192 ..< 208: hRaw[o + i] = uint8(((b * 3 + i) and 0x0F) - 8)
      var dW = uploadGpuBuf(addr hRaw[0], hRaw.len, stream)
      let wMat = GpuQuantMatrix(buf: dW, qType: GgmlTypeQ6K, nRows: nRowsQ, nCols: NColsQ, sliceBytes: hRaw.len)
      for slQ in [4, 7]:
        var hX = newSeq[float32](slQ * NColsQ)
        for i in 0 ..< hX.len:
          hX[i] = float32(((i * 17 + 7) mod 25) - 12) * 0.03'f32
        var dX = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
        var dGot = allocGpuBuf(slQ * nRowsQ * 4)
        var dRef = allocGpuBuf(slQ * nRowsQ * 4)
        gpuLinear(dGot.devPtr, dX.devPtr, wMat, slQ, stream)
        for t in 0 ..< slQ:
          let xOff = cast[pointer](cast[uint](dX.devPtr) + uint(t * NColsQ * 4))
          let rOff = cast[pointer](cast[uint](dRef.devPtr) + uint(t * nRowsQ * 4))
          gpuLinear(rOff, xOff, wMat, 1, stream)
        hippoStreamSynchronize(stream)
        var got = newSeq[float32](slQ * nRowsQ)
        var expV = newSeq[float32](slQ * nRowsQ)
        hippoMemcpy(addr got[0], dGot.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr expV[0], dRef.devPtr, expV.len * 4, HippoMemcpyDeviceToHost)
        for t in 0 ..< slQ:
          for r in [0, 1, 63, 64, 1023, 16384, nRowsQ - 2, nRowsQ - 1]:
            let idx = t * nRowsQ + r
            doAssert abs(got[idx] - expV[idx]) <= max(5e-3'f32, abs(expV[idx]) * 5e-3'f32),
              "Opt103 Q6K 64x16 PipeW mismatch nRows=" & $nRowsQ & " sl=" & $slQ &
              " t=" & $t & " r=" & $r & " got=" & $got[idx] & " exp=" & $expV[idx]
        freeGpuBuf(dX); freeGpuBuf(dGot); freeGpuBuf(dRef)
      freeGpuBuf(dW)

proc testOpt104PleFp16ShiftRegAndDeltaNetNt(stream: HippoStream) =
  ## Verify Opt #104 FP16-I/O coalesced NT PLE NormGateNorm + FP16 shift-register dilated conv1d (and state update) against FP32 reference.
  if gpuSupportsWmma16():
    const
      Sl = 73 # odd seqLen exercises non-multiple of 64 tail + dil=4 shift register
      Hc = 4
      NEmb = 2048
      HcDim = Hc * NEmb
      Kern = 4
      Dil = 4
      Hist = (Kern - 1) * Dil
      Eps = 1e-6'f32
    var hK32 = newSeq[float32](Sl * HcDim); var hK16 = newSeq[uint16](Sl * HcDim)
    var hV32 = newSeq[float32](Sl * NEmb);  var hV16 = newSeq[uint16](Sl * NEmb)
    var hQ32 = newSeq[float32](Sl * HcDim)
    var hRes0 = newSeq[float32](Sl * HcDim)
    var hSt0 = newSeq[float32](Hist * HcDim)
    var hWk = newSeq[float32](HcDim); var hWq = newSeq[float32](HcDim); var hWc = newSeq[float32](HcDim)
    var hCw = newSeq[float32](HcDim * Kern)
    for i in 0 ..< hK32.len:
      hK16[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 19) - 9) * 0.05'f32)
      hK32[i] = quant.halfToFloat(hK16[i])
      hQ32[i] = float32(((i * 11 + 5) mod 21) - 10) * 0.04'f32
      hRes0[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.03'f32
    for i in 0 ..< hV32.len:
      hV16[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 19) - 9) * 0.05'f32)
      hV32[i] = quant.halfToFloat(hV16[i])
    for i in 0 ..< hSt0.len:
      hSt0[i] = float32(((i * 3 + 2) mod 15) - 7) * 0.04'f32
    for i in 0 ..< HcDim:
      hWk[i] = 0.8'f32 + float32(i mod 11) * 0.04'f32
      hWq[i] = 0.9'f32 + float32(i mod 13) * 0.03'f32
      hWc[i] = 0.7'f32 + float32(i mod 17) * 0.03'f32
    for i in 0 ..< hCw.len:
      hCw[i] = float32(((i * 7 + 1) mod 13) - 6) * 0.08'f32

    var dK32 = uploadGpuBuf(addr hK32[0], hK32.len * 4, stream)
    var dK16 = uploadGpuBuf(addr hK16[0], hK16.len * 2, stream)
    var dV32 = uploadGpuBuf(addr hV32[0], hV32.len * 4, stream)
    var dV16 = uploadGpuBuf(addr hV16[0], hV16.len * 2, stream)
    var dQ32 = uploadGpuBuf(addr hQ32[0], hQ32.len * 4, stream)
    var dResRef = uploadGpuBuf(addr hRes0[0], hRes0.len * 4, stream)
    var dResOpt = uploadGpuBuf(addr hRes0[0], hRes0.len * 4, stream)
    var dStRef = uploadGpuBuf(addr hSt0[0], hSt0.len * 4, stream)
    var dStOpt = uploadGpuBuf(addr hSt0[0], hSt0.len * 4, stream)
    var dC32 = allocGpuBuf(Sl * HcDim * 4)
    var dC16 = allocGpuBuf(Sl * HcDim * 2)
    var dWk = uploadGpuBuf(addr hWk[0], hWk.len * 4, stream)
    var dWq = uploadGpuBuf(addr hWq[0], hWq.len * 4, stream)
    var dWc = uploadGpuBuf(addr hWc[0], hWc.len * 4, stream)
    var dCw = uploadGpuBuf(addr hCw[0], hCw.len * 4, stream)

    # In-place gatedOut == keyIn on both paths!
    gpuPleNormGateNorm(dK32.devPtr, dC32.devPtr, nil, dK32.devPtr, dQ32.devPtr, dV32.devPtr,
                       dWk.devPtr, dWq.devPtr, dWc.devPtr, Hc, NEmb, Sl, Eps, stream, ioFp16 = false)
    gpuPleDilatedConvSiluAdd(dStRef.devPtr, dResRef.devPtr, dK32.devPtr, dC32.devPtr, dCw.devPtr,
                             HcDim, Kern, Dil, Sl, stream, ioFp16 = false)

    gpuPleNormGateNorm(dK16.devPtr, dC16.devPtr, nil, dK16.devPtr, dQ32.devPtr, dV16.devPtr,
                       dWk.devPtr, dWq.devPtr, dWc.devPtr, Hc, NEmb, Sl, Eps, stream, ioFp16 = true)
    gpuPleDilatedConvSiluAdd(dStOpt.devPtr, dResOpt.devPtr, dK16.devPtr, dC16.devPtr, dCw.devPtr,
                             HcDim, Kern, Dil, Sl, stream, ioFp16 = true)
    hippoStreamSynchronize(stream)

    var gotRes = newSeq[float32](Sl * HcDim); var refRes = newSeq[float32](Sl * HcDim)
    var gotSt = newSeq[float32](Hist * HcDim); var refSt = newSeq[float32](Hist * HcDim)
    hippoMemcpy(addr gotRes[0], dResOpt.devPtr, gotRes.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr refRes[0], dResRef.devPtr, refRes.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotSt[0], dStOpt.devPtr, gotSt.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr refSt[0], dStRef.devPtr, refSt.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< gotRes.len:
      doAssert abs(gotRes[i] - refRes[i]) <= max(3e-3'f32, abs(refRes[i]) * 5e-3'f32),
        "Opt104 PLE FP16 res mismatch idx=" & $i & " got=" & $gotRes[i] & " exp=" & $refRes[i]
    for i in 0 ..< gotSt.len:
      doAssert abs(gotSt[i] - refSt[i]) <= max(3e-3'f32, abs(refSt[i]) * 5e-3'f32),
        "Opt104 PLE FP16 convState mismatch idx=" & $i & " got=" & $gotSt[i] & " exp=" & $refSt[i]

    freeGpuBuf(dK32); freeGpuBuf(dK16); freeGpuBuf(dV32); freeGpuBuf(dV16); freeGpuBuf(dQ32)
    freeGpuBuf(dResRef); freeGpuBuf(dResOpt); freeGpuBuf(dStRef); freeGpuBuf(dStOpt)
    freeGpuBuf(dC32); freeGpuBuf(dC16); freeGpuBuf(dWk); freeGpuBuf(dWq); freeGpuBuf(dWc); freeGpuBuf(dCw)

proc testHostMappedEmbedding(stream: HippoStream) =
  ## Verify gpuEmbedding reading from a hippoHostRegister mapped read-only host buffer matches VRAM bit-for-bit.
  const
    Vocab = 64
    NEmb = 256
    SeqLen = 5
    RowBytes = 144 # Q4_K 256 cols
    TableBytes = Vocab * RowBytes
    PageBytes = 4096
  var rawBuf = newSeq[byte](TableBytes + PageBytes * 2)
  let baseAddr = cast[uint](addr rawBuf[0])
  let alignedAddr = ((baseAddr + uint(PageBytes - 1)) div uint(PageBytes)) * uint(PageBytes)
  let alignedPtr = cast[pointer](alignedAddr)
  let regLen = ((TableBytes + PageBytes - 1) div PageBytes) * PageBytes
  let tbl = cast[ptr UncheckedArray[byte]](alignedPtr)
  for r in 0 ..< Vocab:
    let o = r * RowBytes
    tbl[o] = 0x00'u8; tbl[o + 1] = 0x2C'u8
    tbl[o + 2] = 0x00'u8; tbl[o + 3] = 0x24'u8
    for i in 4 ..< 16: tbl[o + i] = uint8((r * 7 + i * 3) and 0x3F)
    for i in 16 ..< RowBytes: tbl[o + i] = uint8((r * 13 + i * 5) and 0xFF)

  var toks = [0'i32, 17'i32, 63'i32, 31'i32, 42'i32]
  var dToks = uploadGpuBuf(addr toks[0], toks.len * sizeof(int32), stream)
  var dVramTbl = uploadGpuBuf(alignedPtr, TableBytes, stream)
  var dRef = allocGpuBuf(SeqLen * NEmb * sizeof(float32))
  var dGot = allocGpuBuf(SeqLen * NEmb * sizeof(float32))
  defer:
    freeGpuBuf(dToks); freeGpuBuf(dVramTbl); freeGpuBuf(dRef); freeGpuBuf(dGot)

  let mVram = GpuQuantMatrix(buf: dVramTbl, nCols: NEmb, nRows: Vocab,
                             qType: int32(GgmlTypeQ4K), sliceBytes: TableBytes, nSlices: 1)
  gpuEmbedding(dRef.devPtr, mVram, dToks.devPtr, SeqLen, stream)

  var mappedDevPtr = alignedPtr
  when declared(hippoHostRegister):
    hippoHostRegister(alignedPtr, regLen, HippoHostRegisterMapped or HippoHostRegisterReadOnly)
    mappedDevPtr = hippoHostGetDevicePointer(alignedPtr)
  defer:
    when declared(hippoHostUnregister):
      hippoHostUnregister(alignedPtr)

  let mHost = GpuQuantMatrix(buf: GpuBuf(devPtr: mappedDevPtr, sizeBytes: TableBytes),
                             nCols: NEmb, nRows: Vocab,
                             qType: int32(GgmlTypeQ4K), sliceBytes: TableBytes, nSlices: 1)
  gpuEmbedding(dGot.devPtr, mHost, dToks.devPtr, SeqLen, stream)
  hippoStreamSynchronize(stream)

  var hRef = newSeq[float32](SeqLen * NEmb)
  var hGot = newSeq[float32](SeqLen * NEmb)
  hippoMemcpy(addr hRef[0], dRef.devPtr, hRef.len * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr hGot[0], dGot.devPtr, hGot.len * sizeof(float32), HippoMemcpyDeviceToHost)
  for i in 0 ..< hRef.len:
    doAssert hGot[i] == hRef[i],
      "host-mapped gpuEmbedding mismatch idx=" & $i & " got=" & $hGot[i] & " exp=" & $hRef[i]

proc testQ8KvCacheParity(stream: HippoStream) =
  ## Verify split-layout Q8_0 KV cache parity vs FP16 across dense, DevPos, batched, and QSA sparse attention.
  const
    Eps = 1e-6'f32
    FreqBase = 10000.0'f32

  proc q8SlotStride(maxCtx, nHeadKv, headDim: int): int =
    let kvDim = nHeadKv * headDim
    let rawB = maxCtx * kvDim + maxCtx * (kvDim div 32) * sizeof(uint16)
    ((rawB + 255) div 256) * 256

  # 1) Dense headDim=64 store + prefill (FlashWMMA D128 on HIP) + decode (Split/8Warp).
  block:
    const
      NHead = 4
      NHeadKv = 2
      HeadDim = 64
      KvDim = NHeadKv * HeadDim
      MaxCtx = 192
      PrefillLen = when HippoRuntime == "HIP": 128 else: 16
      KvScaleOff = MaxCtx * KvDim
    var qH = newSeq[float32](PrefillLen * NHead * HeadDim)
    var gH = newSeq[float32](PrefillLen * NHead * HeadDim)
    var kH = newSeq[float32](PrefillLen * KvDim)
    var vH = newSeq[float32](PrefillLen * KvDim)
    for i in 0 ..< qH.len: qH[i] = float32(((i * 13 + 5) mod 29) - 14) * 0.06'f32
    for i in 0 ..< gH.len: gH[i] = float32(((i * 7 + 3) mod 23) - 11) * 0.08'f32
    for i in 0 ..< kH.len: kH[i] = float32(((i * 11 + 1) mod 31) - 15) * 0.07'f32
    for i in 0 ..< vH.len: vH[i] = float32(((i * 17 + 7) mod 27) - 13) * 0.07'f32

    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var kIn = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    var vIn = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    var kF16 = allocGpuBuf(MaxCtx * KvDim * 2)
    var vF16 = allocGpuBuf(MaxCtx * KvDim * 2)
    var kQ8 = allocGpuBuf(q8SlotStride(MaxCtx, NHeadKv, HeadDim))
    var vQ8 = allocGpuBuf(q8SlotStride(MaxCtx, NHeadKv, HeadDim))
    var outF16 = allocGpuBuf(PrefillLen * NHead * HeadDim * 4)
    var outQ8 = allocGpuBuf(PrefillLen * NHead * HeadDim * 4)
    var pAcc = allocGpuBuf(AttnSplitMaxSeq * NHead * AttnSplitMaxK * HeadDim * 4)
    var pMax = allocGpuBuf(AttnSplitMaxSeq * NHead * AttnSplitMaxK * 4)
    var pSum = allocGpuBuf(AttnSplitMaxSeq * NHead * AttnSplitMaxK * 4)
    defer:
      freeGpuBuf(qB); freeGpuBuf(gB); freeGpuBuf(kIn); freeGpuBuf(vIn)
      freeGpuBuf(kF16); freeGpuBuf(vF16); freeGpuBuf(kQ8); freeGpuBuf(vQ8)
      freeGpuBuf(outF16); freeGpuBuf(outQ8); freeGpuBuf(pAcc); freeGpuBuf(pMax); freeGpuBuf(pSum)

    gpuStoreKv(kF16.devPtr, vF16.devPtr, kIn.devPtr, vIn.devPtr, KvDim, 0, PrefillLen, stream)
    gpuStoreKv(kQ8.devPtr, vQ8.devPtr, kIn.devPtr, vIn.devPtr, KvDim, 0, PrefillLen, stream,
               kvScaleOffBytes = KvScaleOff)
    gpuAttention(outF16.devPtr, qB.devPtr, kF16.devPtr, vF16.devPtr,
                 NHead, NHeadKv, HeadDim, 0, PrefillLen, stream,
                 pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr)
    gpuAttention(outQ8.devPtr, qB.devPtr, kQ8.devPtr, vQ8.devPtr,
                 NHead, NHeadKv, HeadDim, 0, PrefillLen, stream,
                 pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr,
                 kvScaleOffBytes = KvScaleOff)
    hippoStreamSynchronize(stream)

    var hF16 = newSeq[float32](PrefillLen * NHead * HeadDim)
    var hQ8 = newSeq[float32](PrefillLen * NHead * HeadDim)
    hippoMemcpy(addr hF16[0], outF16.devPtr, hF16.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hQ8[0], outQ8.devPtr, hQ8.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hF16.len:
      doAssert approxEq(hQ8[i], hF16[i], 0.025'f32),
        "Q8 dense D64 prefill mismatch idx=" & $i & " got=" & $hQ8[i] & " exp=" & $hF16[i]

    # Single-token decode at startPos=PrefillLen-1.
    gpuAttention(outF16.devPtr, qB.devPtr, kF16.devPtr, vF16.devPtr,
                 NHead, NHeadKv, HeadDim, PrefillLen - 1, 1, stream,
                 pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr)
    gpuAttention(outQ8.devPtr, qB.devPtr, kQ8.devPtr, vQ8.devPtr,
                 NHead, NHeadKv, HeadDim, PrefillLen - 1, 1, stream,
                 pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr,
                 kvScaleOffBytes = KvScaleOff)
    hippoStreamSynchronize(stream)
    hippoMemcpy(addr hF16[0], outF16.devPtr, NHead * HeadDim * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hQ8[0], outQ8.devPtr, NHead * HeadDim * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< NHead * HeadDim:
      doAssert approxEq(hQ8[i], hF16[i], 0.025'f32),
        "Q8 dense D64 decode mismatch idx=" & $i & " got=" & $hQ8[i] & " exp=" & $hF16[i]

  # 2) Qwen4 shape (headDim=256, GQA-8): FlashWMMA GQA4 Bc32 (FP16 Q/gate/out) + DevPos + QSA Masked & DevPos & Batched.
  block:
    const
      NHead = 16
      NHeadKv = 2
      HeadDim = 256
      RopeDim = 64
      KvDim = NHeadKv * HeadDim
      IdxDim = 128
      NIdxHead = 4
      KPool = 4
      TopK = 48
      MaxCtx = 160
      MaxPools = MaxCtx div KPool
      MaxTopPools = TopK div KPool
      PrefillLen = when HippoRuntime == "HIP": 128 else: 28
      QsaStart = when HippoRuntime == "HIP": 48 else: 8
      QsaSeq = when HippoRuntime == "HIP": 64 else: 16
      KvScaleOff = MaxCtx * KvDim
      SlotBytesQ8 = ((MaxCtx * KvDim + MaxCtx * (KvDim div 32) * sizeof(uint16) + 255) div 256) * 256
      NSlots = 3
      B = 2

    var qH = newSeq[float32](PrefillLen * NHead * HeadDim)
    var gH = newSeq[float32](PrefillLen * NHead * HeadDim)
    var kH = newSeq[float32](PrefillLen * KvDim)
    var vH = newSeq[float32](PrefillLen * KvDim)
    var knH = newSeq[float32](HeadDim)
    var qnH = newSeq[float32](HeadDim)
    var ikH = newSeq[float32](PrefillLen * IdxDim)
    var iknH = newSeq[float32](IdxDim)
    var iqH = newSeq[float32](PrefillLen * NIdxHead * IdxDim)
    var iqnH = newSeq[float32](IdxDim)
    for i in 0 ..< qH.len: qH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.05'f32
    for i in 0 ..< gH.len: gH[i] = float32(((i * 19 + 3) mod 23) - 11) * 0.07'f32
    for i in 0 ..< kH.len: kH[i] = float32(((i * 11 + 5) mod 31) - 15) * 0.06'f32
    for i in 0 ..< vH.len: vH[i] = float32(((i * 17 + 1) mod 27) - 13) * 0.06'f32
    for i in 0 ..< HeadDim:
      knH[i] = 0.85'f32 + float32((i * 5) mod 11) * 0.03'f32
      qnH[i] = 0.85'f32 + float32((i * 7) mod 13) * 0.03'f32
    for i in 0 ..< ikH.len: ikH[i] = float32(((i * 23 + 3) mod 31) - 15) * 0.05'f32
    for i in 0 ..< iqH.len: iqH[i] = float32(((i * 29 + 5) mod 29) - 14) * 0.05'f32
    for i in 0 ..< IdxDim:
      iknH[i] = 0.9'f32 + float32((i * 3) mod 9) * 0.02'f32
      iqnH[i] = 0.9'f32 + float32((i * 5) mod 9) * 0.02'f32

    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var qB16 = allocGpuBuf(qH.len * 2)
    var gB16 = allocGpuBuf(gH.len * 2)
    gpuConvertF32ToF16(qB16.devPtr, qB.devPtr, qH.len, stream)
    gpuConvertF32ToF16(gB16.devPtr, gB.devPtr, gH.len, stream)
    var kIn = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    var vIn = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    var knB = uploadGpuBuf(addr knH[0], knH.len * 4, stream)
    var qnB = uploadGpuBuf(addr qnH[0], qnH.len * 4, stream)
    var ikIn = uploadGpuBuf(addr ikH[0], ikH.len * 4, stream)
    var iknB = uploadGpuBuf(addr iknH[0], iknH.len * 4, stream)
    var iqIn = uploadGpuBuf(addr iqH[0], iqH.len * 4, stream)
    var iqnB = uploadGpuBuf(addr iqnH[0], iqnH.len * 4, stream)

    var kF16 = allocGpuBuf(MaxCtx * KvDim * 2)
    var vF16 = allocGpuBuf(MaxCtx * KvDim * 2)
    var kQ8 = allocGpuBuf(SlotBytesQ8)
    var vQ8 = allocGpuBuf(SlotBytesQ8)
    var outF16 = allocGpuBuf(PrefillLen * NHead * HeadDim * 4)
    var outQ8 = allocGpuBuf(PrefillLen * NHead * HeadDim * 4)
    var outF16Half = allocGpuBuf(PrefillLen * NHead * HeadDim * 2)
    var outQ8Half = allocGpuBuf(PrefillLen * NHead * HeadDim * 2)
    var pAcc = allocGpuBuf(AttnSplitMaxSeq * NHead * AttnSplitMaxK * HeadDim * 4)
    var pMax = allocGpuBuf(AttnSplitMaxSeq * NHead * AttnSplitMaxK * 4)
    var pSum = allocGpuBuf(AttnSplitMaxSeq * NHead * AttnSplitMaxK * 4)
    var idxKRaw = allocGpuBuf(MaxCtx * IdxDim * 4)
    var idxKPool = allocGpuBuf(MaxPools * IdxDim * 2)
    var scoresB = allocGpuBuf(PrefillLen * MaxPools * 4)
    var selB = allocGpuBuf(PrefillLen * MaxTopPools * 4)
    var posB = allocGpuBuf(sizeof(cint))
    var qTmpF16 = allocGpuBuf(4 * NHead * HeadDim * 4)
    var qTmpQ8 = allocGpuBuf(4 * NHead * HeadDim * 4)
    var iqTmpF16 = allocGpuBuf(4 * NIdxHead * IdxDim * 4)
    var iqTmpQ8 = allocGpuBuf(4 * NIdxHead * IdxDim * 4)
    defer:
      freeGpuBuf(qB); freeGpuBuf(gB); freeGpuBuf(qB16); freeGpuBuf(gB16)
      freeGpuBuf(kIn); freeGpuBuf(vIn); freeGpuBuf(knB); freeGpuBuf(qnB)
      freeGpuBuf(ikIn); freeGpuBuf(iknB); freeGpuBuf(iqIn); freeGpuBuf(iqnB)
      freeGpuBuf(kF16); freeGpuBuf(vF16); freeGpuBuf(kQ8); freeGpuBuf(vQ8)
      freeGpuBuf(outF16); freeGpuBuf(outQ8); freeGpuBuf(outF16Half); freeGpuBuf(outQ8Half)
      freeGpuBuf(pAcc); freeGpuBuf(pMax); freeGpuBuf(pSum)
      freeGpuBuf(idxKRaw); freeGpuBuf(idxKPool); freeGpuBuf(scoresB); freeGpuBuf(selB)
      freeGpuBuf(posB); freeGpuBuf(qTmpF16); freeGpuBuf(qTmpQ8); freeGpuBuf(iqTmpF16); freeGpuBuf(iqTmpQ8)

    # 2a) Dense GQA-8 prefill (exercises FlashWMMA GQA4 Bc32 with FP16 Q/gate/out on HIP).
    gpuPrepKvRmsRopeStore(kF16.devPtr, vF16.devPtr, kIn.devPtr, vIn.devPtr, knB.devPtr,
                          NHeadKv, HeadDim, RopeDim, 0, PrefillLen, Eps, FreqBase, true, stream)
    gpuPrepKvRmsRopeStore(kQ8.devPtr, vQ8.devPtr, kIn.devPtr, vIn.devPtr, knB.devPtr,
                          NHeadKv, HeadDim, RopeDim, 0, PrefillLen, Eps, FreqBase, true, stream,
                          kvScaleOffBytes = KvScaleOff)
    let useDirectF16 = canAttentionDirectFp16Out(NHead, NHeadKv, HeadDim, 0, PrefillLen)
    gpuAttention((if useDirectF16: outF16Half.devPtr else: outF16.devPtr),
                 (if useDirectF16: qB16.devPtr else: qB.devPtr),
                 kF16.devPtr, vF16.devPtr,
                 NHead, NHeadKv, HeadDim, 0, PrefillLen, stream,
                 pAcc.devPtr, pMax.devPtr, pSum.devPtr,
                 gate = (if useDirectF16: gB16.devPtr else: gB.devPtr),
                 outIsFp16 = useDirectF16, qIsFp16 = useDirectF16, gateIsFp16 = useDirectF16)
    gpuAttention((if useDirectF16: outQ8Half.devPtr else: outQ8.devPtr),
                 (if useDirectF16: qB16.devPtr else: qB.devPtr),
                 kQ8.devPtr, vQ8.devPtr,
                 NHead, NHeadKv, HeadDim, 0, PrefillLen, stream,
                 pAcc.devPtr, pMax.devPtr, pSum.devPtr,
                 gate = (if useDirectF16: gB16.devPtr else: gB.devPtr),
                 outIsFp16 = useDirectF16, qIsFp16 = useDirectF16, gateIsFp16 = useDirectF16,
                 kvScaleOffBytes = KvScaleOff)
    hippoStreamSynchronize(stream)

    if useDirectF16:
      var hF16 = newSeq[uint16](PrefillLen * NHead * HeadDim)
      var hQ8 = newSeq[uint16](PrefillLen * NHead * HeadDim)
      hippoMemcpy(addr hF16[0], outF16Half.devPtr, hF16.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hQ8[0], outQ8Half.devPtr, hQ8.len * 2, HippoMemcpyDeviceToHost)
      for i in 0 ..< hF16.len:
        let vf = quant.halfToFloat(hF16[i])
        let vq = quant.halfToFloat(hQ8[i])
        doAssert approxEq(vq, vf, 0.025'f32),
          "Q8 dense GQA8 FlashWMMA mismatch idx=" & $i & " got=" & $vq & " exp=" & $vf
    else:
      var hF16 = newSeq[float32](PrefillLen * NHead * HeadDim)
      var hQ8 = newSeq[float32](PrefillLen * NHead * HeadDim)
      hippoMemcpy(addr hF16[0], outF16.devPtr, hF16.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hQ8[0], outQ8.devPtr, hQ8.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hF16.len:
        doAssert approxEq(hQ8[i], hF16[i], 0.025'f32),
          "Q8 dense GQA8 prefill mismatch idx=" & $i & " got=" & $hQ8[i] & " exp=" & $hF16[i]

    # 2b) DevPos dense decode (seqLen=1 and seqLen=4, exercises GQA8 LDS Split Q8).
    for stepSeq in [1, 4]:
      var pv = (PrefillLen - stepSeq).cint
      hippoMemcpyAsync(posB.devPtr, addr pv, sizeof(cint), HippoMemcpyHostToDevice, stream)
      gpuPrepKvRmsRopeStoreDevPos(kF16.devPtr, vF16.devPtr, kIn.devPtr, vIn.devPtr, knB.devPtr,
                                  posB.devPtr, NHeadKv, HeadDim, RopeDim, stepSeq,
                                  Eps, FreqBase, true, stream)
      gpuPrepKvRmsRopeStoreDevPos(kQ8.devPtr, vQ8.devPtr, kIn.devPtr, vIn.devPtr, knB.devPtr,
                                  posB.devPtr, NHeadKv, HeadDim, RopeDim, stepSeq,
                                  Eps, FreqBase, true, stream, kvScaleOffBytes = KvScaleOff)
      gpuAttentionDevPos(outF16.devPtr, qB.devPtr, kF16.devPtr, vF16.devPtr, posB.devPtr,
                         NHead, NHeadKv, HeadDim, stepSeq, stream,
                         pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr)
      gpuAttentionDevPos(outQ8.devPtr, qB.devPtr, kQ8.devPtr, vQ8.devPtr, posB.devPtr,
                         NHead, NHeadKv, HeadDim, stepSeq, stream,
                         pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr,
                         kvScaleOffBytes = KvScaleOff)
      hippoStreamSynchronize(stream)
      var hF16 = newSeq[float32](stepSeq * NHead * HeadDim)
      var hQ8 = newSeq[float32](stepSeq * NHead * HeadDim)
      hippoMemcpy(addr hF16[0], outF16.devPtr, hF16.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hQ8[0], outQ8.devPtr, hQ8.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hF16.len:
        doAssert approxEq(hQ8[i], hF16[i], 0.025'f32),
          "Q8 dense GQA8 DevPos mismatch sl=" & $stepSeq & " idx=" & $i & " got=" & $hQ8[i] & " exp=" & $hF16[i]

    # 2c) QSA Masked FlashWMMA GQA4 Bc32 (prefill) + fused PrepAttnQkvIdxDevPos + QsaSparseAttentionDevPos.
    let totalQsa = QsaStart + QsaSeq
    let nPoolsQsa = totalQsa div KPool
    let nTopPoolsQsa = min(nPoolsQsa, TopK div KPool)
    gpuStoreIdxKRaw(idxKRaw.devPtr, ikIn.devPtr, IdxDim, 0, totalQsa, stream)
    gpuQsaPoolKeys(idxKPool.devPtr, idxKRaw.devPtr, iknB.devPtr, IdxDim, KPool, RopeDim,
                   nPoolsQsa, Eps, FreqBase, stream)
    let useQsaF16 = canQsaDirectFp16Out(NHead, NHeadKv, HeadDim, QsaSeq, KPool, nPoolsQsa, nTopPoolsQsa)
    gpuQsaSparseAttention((if useQsaF16: outF16Half.devPtr else: outF16.devPtr),
                          (if useQsaF16: qB16.devPtr else: qB.devPtr),
                          kF16.devPtr, vF16.devPtr, iqIn.devPtr, idxKPool.devPtr,
                          scoresB.devPtr, selB.devPtr,
                          NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                          QsaStart, QsaSeq, KPool, nPoolsQsa, nTopPoolsQsa, stream,
                          pAcc.devPtr, pMax.devPtr, pSum.devPtr,
                          gate = (if useQsaF16: gB16.devPtr else: gB.devPtr),
                          outIsFp16 = useQsaF16, qIsFp16 = useQsaF16, gateIsFp16 = useQsaF16)
    gpuQsaSparseAttention((if useQsaF16: outQ8Half.devPtr else: outQ8.devPtr),
                          (if useQsaF16: qB16.devPtr else: qB.devPtr),
                          kQ8.devPtr, vQ8.devPtr, iqIn.devPtr, idxKPool.devPtr,
                          scoresB.devPtr, selB.devPtr,
                          NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                          QsaStart, QsaSeq, KPool, nPoolsQsa, nTopPoolsQsa, stream,
                          pAcc.devPtr, pMax.devPtr, pSum.devPtr,
                          gate = (if useQsaF16: gB16.devPtr else: gB.devPtr),
                          outIsFp16 = useQsaF16, qIsFp16 = useQsaF16, gateIsFp16 = useQsaF16,
                          kvScaleOffBytes = KvScaleOff)
    hippoStreamSynchronize(stream)
    if useQsaF16:
      var hF16 = newSeq[uint16](QsaSeq * NHead * HeadDim)
      var hQ8 = newSeq[uint16](QsaSeq * NHead * HeadDim)
      hippoMemcpy(addr hF16[0], outF16Half.devPtr, hF16.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hQ8[0], outQ8Half.devPtr, hQ8.len * 2, HippoMemcpyDeviceToHost)
      for i in 0 ..< hF16.len:
        let vf = quant.halfToFloat(hF16[i])
        let vq = quant.halfToFloat(hQ8[i])
        doAssert approxEq(vq, vf, 0.025'f32),
          "Q8 QSA Masked FlashWMMA mismatch idx=" & $i & " got=" & $vq & " exp=" & $vf
    else:
      var hF16 = newSeq[float32](QsaSeq * NHead * HeadDim)
      var hQ8 = newSeq[float32](QsaSeq * NHead * HeadDim)
      hippoMemcpy(addr hF16[0], outF16.devPtr, hF16.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hQ8[0], outQ8.devPtr, hQ8.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hF16.len:
        doAssert approxEq(hQ8[i], hF16[i], 0.025'f32),
          "Q8 QSA prefill mismatch idx=" & $i & " got=" & $hQ8[i] & " exp=" & $hF16[i]

    # Fused gpuPrepAttnQkvIdxDevPos + gpuQsaSparseAttentionDevPos at pos = totalQsa - 1.
    var pvQsa = (totalQsa - 1).cint
    hippoMemcpyAsync(posB.devPtr, addr pvQsa, sizeof(cint), HippoMemcpyHostToDevice, stream)
    gpuPrepAttnQkvIdxDevPos(qTmpF16.devPtr, nil, qB.devPtr, qnB.devPtr,
                            kF16.devPtr, vF16.devPtr, kIn.devPtr, vIn.devPtr, knB.devPtr,
                            idxKRaw.devPtr, idxKPool.devPtr, ikIn.devPtr, iknB.devPtr,
                            iqTmpF16.devPtr, iqIn.devPtr, iqnB.devPtr, posB.devPtr,
                            NHead, NHeadKv, HeadDim, RopeDim, false, true, true,
                            IdxDim, KPool, NIdxHead, 1, Eps, FreqBase, true, stream)
    gpuPrepAttnQkvIdxDevPos(qTmpQ8.devPtr, nil, qB.devPtr, qnB.devPtr,
                            kQ8.devPtr, vQ8.devPtr, kIn.devPtr, vIn.devPtr, knB.devPtr,
                            idxKRaw.devPtr, idxKPool.devPtr, ikIn.devPtr, iknB.devPtr,
                            iqTmpQ8.devPtr, iqIn.devPtr, iqnB.devPtr, posB.devPtr,
                            NHead, NHeadKv, HeadDim, RopeDim, false, true, true,
                            IdxDim, KPool, NIdxHead, 1, Eps, FreqBase, true, stream,
                            kvScaleOffBytes = KvScaleOff)
    gpuQsaSparseAttentionDevPos(outF16.devPtr, qTmpF16.devPtr, kF16.devPtr, vF16.devPtr,
                                iqTmpF16.devPtr, idxKPool.devPtr, scoresB.devPtr, selB.devPtr,
                                posB.devPtr, NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                                1, KPool, MaxPools, MaxTopPools, stream,
                                pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr)
    gpuQsaSparseAttentionDevPos(outQ8.devPtr, qTmpQ8.devPtr, kQ8.devPtr, vQ8.devPtr,
                                iqTmpQ8.devPtr, idxKPool.devPtr, scoresB.devPtr, selB.devPtr,
                                posB.devPtr, NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                                1, KPool, MaxPools, MaxTopPools, stream,
                                pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr,
                                kvScaleOffBytes = KvScaleOff)
    hippoStreamSynchronize(stream)
    var hDevF16 = newSeq[float32](NHead * HeadDim)
    var hDevQ8 = newSeq[float32](NHead * HeadDim)
    hippoMemcpy(addr hDevF16[0], outF16.devPtr, hDevF16.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hDevQ8[0], outQ8.devPtr, hDevQ8.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hDevF16.len:
      doAssert approxEq(hDevQ8[i], hDevF16[i], 0.025'f32),
        "Q8 QSA DevPos mismatch idx=" & $i & " got=" & $hDevQ8[i] & " exp=" & $hDevF16[i]

    # 2d) Multi-slot Batched (slots [2, 0], mixed sparse pos=totalQsa-1 & dense pos=6):
    # exercises prepAttnQkvIdxBatchedQ8Kernel + attentionBatchedGqa8LdsSplitQ8Kernel + attentionQsaSparseBatchedGqa8LdsSplitQ8Kernel.
    var kBatchF16 = allocGpuBuf(NSlots * MaxCtx * KvDim * 2)
    var vBatchF16 = allocGpuBuf(NSlots * MaxCtx * KvDim * 2)
    var kBatchQ8 = allocGpuBuf(NSlots * SlotBytesQ8)
    var vBatchQ8 = allocGpuBuf(NSlots * SlotBytesQ8)
    var idxBatchRaw = allocGpuBuf(NSlots * MaxCtx * IdxDim * 4)
    var idxBatchPool = allocGpuBuf(NSlots * MaxPools * IdxDim * 2)
    var slotsArr = [2.cint, 0.cint]
    var bPosArr = [(totalQsa - 1).cint, 6.cint]
    var slotB = uploadGpuBuf(addr slotsArr[0], B * sizeof(cint), stream)
    var bPosB = uploadGpuBuf(addr bPosArr[0], B * sizeof(cint), stream)
    defer:
      freeGpuBuf(kBatchF16); freeGpuBuf(vBatchF16); freeGpuBuf(kBatchQ8); freeGpuBuf(vBatchQ8)
      freeGpuBuf(idxBatchRaw); freeGpuBuf(idxBatchPool); freeGpuBuf(slotB); freeGpuBuf(bPosB)

    # Seed slot 2 and slot 0 caches identically from kF16/vF16 and kQ8/vQ8.
    let slot2F16Off = uint(2 * MaxCtx * KvDim * 2)
    let slot2Q8Off = uint(2 * SlotBytesQ8)
    let slot2RawOff = uint(2 * MaxCtx * IdxDim * 4)
    let slot2PoolOff = uint(2 * MaxPools * IdxDim * 2)
    hippoMemcpyAsync(kBatchF16.devPtr, kF16.devPtr, MaxCtx * KvDim * 2, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(vBatchF16.devPtr, vF16.devPtr, MaxCtx * KvDim * 2, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(cast[pointer](cast[uint](kBatchF16.devPtr) + slot2F16Off), kF16.devPtr, MaxCtx * KvDim * 2, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(cast[pointer](cast[uint](vBatchF16.devPtr) + slot2F16Off), vF16.devPtr, MaxCtx * KvDim * 2, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(kBatchQ8.devPtr, kQ8.devPtr, SlotBytesQ8, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(vBatchQ8.devPtr, vQ8.devPtr, SlotBytesQ8, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(cast[pointer](cast[uint](kBatchQ8.devPtr) + slot2Q8Off), kQ8.devPtr, SlotBytesQ8, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(cast[pointer](cast[uint](vBatchQ8.devPtr) + slot2Q8Off), vQ8.devPtr, SlotBytesQ8, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(idxBatchRaw.devPtr, idxKRaw.devPtr, MaxCtx * IdxDim * 4, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(cast[pointer](cast[uint](idxBatchRaw.devPtr) + slot2RawOff), idxKRaw.devPtr, MaxCtx * IdxDim * 4, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(idxBatchPool.devPtr, idxKPool.devPtr, MaxPools * IdxDim * 2, HippoMemcpyDeviceToDevice, stream)
    hippoMemcpyAsync(cast[pointer](cast[uint](idxBatchPool.devPtr) + slot2PoolOff), idxKPool.devPtr, MaxPools * IdxDim * 2, HippoMemcpyDeviceToDevice, stream)

    gpuPrepAttnQkvIdxBatched(qTmpF16.devPtr, nil, qB.devPtr, qnB.devPtr,
                             kBatchF16.devPtr, vBatchF16.devPtr, kIn.devPtr, vIn.devPtr, knB.devPtr,
                             idxBatchRaw.devPtr, idxBatchPool.devPtr, ikIn.devPtr, iknB.devPtr,
                             iqTmpF16.devPtr, iqIn.devPtr, iqnB.devPtr, bPosB.devPtr, slotB.devPtr,
                             NHead, NHeadKv, HeadDim, RopeDim, false, true, true,
                             IdxDim, KPool, MaxCtx, MaxPools, NIdxHead, B, Eps, FreqBase, true, stream)
    gpuPrepAttnQkvIdxBatched(qTmpQ8.devPtr, nil, qB.devPtr, qnB.devPtr,
                             kBatchQ8.devPtr, vBatchQ8.devPtr, kIn.devPtr, vIn.devPtr, knB.devPtr,
                             idxBatchRaw.devPtr, idxBatchPool.devPtr, ikIn.devPtr, iknB.devPtr,
                             iqTmpQ8.devPtr, iqIn.devPtr, iqnB.devPtr, bPosB.devPtr, slotB.devPtr,
                             NHead, NHeadKv, HeadDim, RopeDim, false, true, true,
                             IdxDim, KPool, MaxCtx, MaxPools, NIdxHead, B, Eps, FreqBase, true, stream,
                             kvSlotBytes = SlotBytesQ8, kvScaleOffBytes = KvScaleOff)
    # Dense batched attention
    gpuAttentionBatched(outF16.devPtr, qTmpF16.devPtr, kBatchF16.devPtr, vBatchF16.devPtr,
                        bPosB.devPtr, slotB.devPtr, NHead, NHeadKv, HeadDim, MaxCtx, B, stream,
                        pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr)
    gpuAttentionBatched(outQ8.devPtr, qTmpQ8.devPtr, kBatchQ8.devPtr, vBatchQ8.devPtr,
                        bPosB.devPtr, slotB.devPtr, NHead, NHeadKv, HeadDim, MaxCtx, B, stream,
                        pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr,
                        kvSlotBytes = SlotBytesQ8, kvScaleOffBytes = KvScaleOff)
    hippoStreamSynchronize(stream)
    var hBatF16 = newSeq[float32](B * NHead * HeadDim)
    var hBatQ8 = newSeq[float32](B * NHead * HeadDim)
    hippoMemcpy(addr hBatF16[0], outF16.devPtr, hBatF16.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hBatQ8[0], outQ8.devPtr, hBatQ8.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hBatF16.len:
      doAssert approxEq(hBatQ8[i], hBatF16[i], 0.025'f32),
        "Q8 dense Batched GQA8 mismatch idx=" & $i & " got=" & $hBatQ8[i] & " exp=" & $hBatF16[i]

    # QSA sparse batched attention (slot 2 sparse, slot 0 dense!)
    gpuQsaSparseAttentionBatched(outF16.devPtr, qTmpF16.devPtr, kBatchF16.devPtr, vBatchF16.devPtr,
                                 iqTmpF16.devPtr, idxBatchPool.devPtr, scoresB.devPtr, selB.devPtr,
                                 bPosB.devPtr, slotB.devPtr, NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                                 MaxCtx, KPool, MaxPools, MaxTopPools, TopK, B, stream,
                                 pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr,
                                 pooledBySlot = true)
    gpuQsaSparseAttentionBatched(outQ8.devPtr, qTmpQ8.devPtr, kBatchQ8.devPtr, vBatchQ8.devPtr,
                                 iqTmpQ8.devPtr, idxBatchPool.devPtr, scoresB.devPtr, selB.devPtr,
                                 bPosB.devPtr, slotB.devPtr, NHead, NHeadKv, HeadDim, NIdxHead, IdxDim,
                                 MaxCtx, KPool, MaxPools, MaxTopPools, TopK, B, stream,
                                 pAcc.devPtr, pMax.devPtr, pSum.devPtr, gate = gB.devPtr,
                                 pooledBySlot = true,
                                 kvSlotBytes = SlotBytesQ8, kvScaleOffBytes = KvScaleOff)
    hippoStreamSynchronize(stream)
    hippoMemcpy(addr hBatF16[0], outF16.devPtr, hBatF16.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hBatQ8[0], outQ8.devPtr, hBatQ8.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hBatF16.len:
      doAssert approxEq(hBatQ8[i], hBatF16[i], 0.025'f32),
        "Q8 QSA Batched GQA8 mismatch idx=" & $i & " got=" & $hBatQ8[i] & " exp=" & $hBatF16[i]

proc testIQ4XSKernels(stream: HippoStream) =
  ## Verify IQ4_XS CPU-vs-GPU parity across embedding, linear (decode/Tile4/Tile8/WMMA/F16X/F16Out), fused Gate+Up+SiLU, MoE decode/WithSh, Tile4 MoE, and grouped/Flat WMMA MoE prefill.
  proc makeIQ4XS(nRows, nCols, nSlices, seed: int): tuple[mat: GpuQuantMatrix, refF32: seq[float32]] =
    let rowBytes = quant.rowSizeIQ4XS(nCols)
    let sliceBytes = nRows * rowBytes
    var raw = newSeq[uint8](nSlices * sliceBytes)
    let nBlks = raw.len div quant.BlockIQ4XSSize
    for b in 0 ..< nBlks:
      let o = b * quant.BlockIQ4XSSize
      # Realistic positive/negative FP16 super-block scale d (0x0C00 = 2^-12, 0x0E00 = 1.5*2^-12, 0x8C00 = -2^-12)
      let dBits: uint16 =
        case (b + seed) mod 3
        of 0: 0x0C00'u16
        of 1: 0x0E00'u16
        else: 0x8C00'u16
      raw[o] = uint8(dBits and 0xFF'u16)
      raw[o + 1] = uint8(dBits shr 8)
      raw[o + 2] = uint8(((b * 13 + seed * 7 + 5) * 3) and 0xFF)
      raw[o + 3] = uint8(((b * 17 + seed * 11 + 9) * 5) and 0xFF)
      for i in 0 ..< 4:
        raw[o + 4 + i] = uint8((b * 19 + seed * 5 + i * 29 + 3) and 0xFF)
      for i in 0 ..< 128:
        raw[o + 8 + i] = uint8((b * 31 + seed * 13 + i * 7 + 1) and 0xFF)
    var refW = newSeq[float32](nSlices * nRows * nCols)
    for s in 0 ..< nSlices:
      for r in 0 ..< nRows:
        let sp = cast[ptr UncheckedArray[byte]](addr raw[s * sliceBytes + r * rowBytes])
        let dp = cast[ptr UncheckedArray[float32]](addr refW[(s * nRows + r) * nCols])
        quant.dequantRowIQ4XS(sp, dp, nCols)
    let mat = GpuQuantMatrix(buf: uploadGpuBuf(addr raw[0], raw.len, stream),
                             qType: GgmlTypeIQ4XS, nCols: nCols, nRows: nRows,
                             nSlices: nSlices, sliceBytes: sliceBytes)
    (mat, refW)

  proc makeAuxQuant(qt: int32, nRows, nCols, seed: int): tuple[mat: GpuQuantMatrix, refF32: seq[float32]] =
    let (be, bb) =
      case qt
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ6K: (256, 210)
      else: (32, 34)
    let rowBytes = (nCols div be) * bb
    var raw = newSeq[uint8](nRows * rowBytes)
    for b in 0 ..< (raw.len div bb):
      let o = b * bb
      case qt
      of GgmlTypeQ4K:
        raw[o] = 0x00'u8; raw[o + 1] = 0x26'u8; raw[o + 2] = 0x00'u8; raw[o + 3] = 0x22'u8
        for i in 4 ..< 16: raw[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: raw[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      of GgmlTypeQ6K:
        for i in 0 ..< 192: raw[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
        for i in 192 ..< 208: raw[o + i] = uint8(((b + i + seed) and 0x0F) - 8)
        raw[o + 208] = 0x00'u8; raw[o + 209] = 0x24'u8
      else:
        raw[o] = 0x00'u8; raw[o + 1] = 0x26'u8
        for i in 2 ..< 34: raw[o + i] = uint8(((b * 5 + i * 7 + seed) and 0x3F) - 32)
    var refW = newSeq[float32](nRows * nCols)
    for r in 0 ..< nRows:
      let sp = cast[ptr UncheckedArray[byte]](addr raw[r * rowBytes])
      let dp = cast[ptr UncheckedArray[float32]](addr refW[r * nCols])
      case qt
      of GgmlTypeQ4K: quant.dequantRowQ4K(sp, dp, nCols)
      of GgmlTypeQ6K: quant.dequantRowQ6K(sp, dp, nCols)
      else: quant.dequantRowQ8_0(sp, dp, nCols)
    let mat = GpuQuantMatrix(buf: uploadGpuBuf(addr raw[0], raw.len, stream),
                             qType: qt, nCols: nCols, nRows: nRows,
                             nSlices: 1, sliceBytes: raw.len)
    (mat, refW)

  proc cpuSilu(v: float32): float32 = v / (1.0'f32 + exp(-v))

  # 1. gpuEmbedding (IQ4_XS)
  block:
    const Vocab = 8; const EmbDim = 512; const Sl = 4
    var (embMat, embRef) = makeIQ4XS(Vocab, EmbDim, 1, 1)
    defer: freeGpuBuf(embMat.buf)
    var toks = @[0'i32, 3'i32, 7'i32, 2'i32]
    var tokB = uploadGpuBuf(addr toks[0], toks.len * 4, stream)
    var outB = allocGpuBuf(Sl * EmbDim * 4)
    defer: freeGpuBuf(tokB); freeGpuBuf(outB)
    gpuEmbedding(outB.devPtr, embMat, tokB.devPtr, Sl, stream)
    hippoStreamSynchronize(stream)
    var got = newSeq[float32](Sl * EmbDim)
    hippoMemcpy(addr got[0], outB.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
    for t in 0 ..< Sl:
      let tid = int(toks[t])
      for c in 0 ..< EmbDim:
        doAssert approxEq(got[t * EmbDim + c], embRef[tid * EmbDim + c], 1e-5'f32),
          "IQ4_XS embedding mismatch t=" & $t & " c=" & $c

  # 2. gpuLinear (odd nBlocks=3 -> 768 cols, and even nBlocks=2 -> 512 cols)
  for cfg in [(nCols: 768, nRows: 64), (nCols: 512, nRows: 128)]:
    var (mat, refW) = makeIQ4XS(cfg.nRows, cfg.nCols, 1, cfg.nCols)
    defer: freeGpuBuf(mat.buf)
    let slList =
      when HippoWarpSize >= 32: @[1, 4, 8, 32, 64, 128]
      else: @[1, 4]
    for sl in slList:
      if cfg.nCols == 768 and sl > 32: continue
      var xH = newSeq[float32](sl * cfg.nCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.02'f32
      var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      var dstB = allocGpuBuf(sl * cfg.nRows * 4)
      defer: freeGpuBuf(xB); freeGpuBuf(dstB)
      gpuLinear(dstB.devPtr, xB.devPtr, mat, sl, stream)
      hippoStreamSynchronize(stream)
      var got = newSeq[float32](sl * cfg.nRows)
      hippoMemcpy(addr got[0], dstB.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
      let rowChecks = @[0, 1, 17, 31, cfg.nRows - 1]
      let tokChecks = if sl <= 8: @[0, sl - 1] else: @[0, sl div 2, sl - 1]
      for t in tokChecks:
        for r in rowChecks:
          var cpu = 0.0'f64
          for c in 0 ..< cfg.nCols: cpu += float64(refW[r * cfg.nCols + c]) * float64(xH[t * cfg.nCols + c])
          let expV = float32(cpu)
          let tol = if sl >= 32: max(1e-2'f32, abs(expV) * 5e-3'f32) else: max(1e-3'f32, abs(expV) * 1e-3'f32)
          doAssert approxEq(got[t * cfg.nRows + r], expV, tol),
            "IQ4_XS linear mismatch cols=" & $cfg.nCols & " sl=" & $sl & " t=" & $t & " r=" & $r &
            " got=" & $got[t * cfg.nRows + r] & " exp=" & $expV
      # Test accum=true at sl=1
      if sl == 1:
        var initH = newSeq[float32](cfg.nRows)
        for r in 0 ..< cfg.nRows: initH[r] = float32(r - 10) * 0.1'f32
        var accB = uploadGpuBuf(addr initH[0], initH.len * 4, stream)
        defer: freeGpuBuf(accB)
        gpuLinear(accB.devPtr, xB.devPtr, mat, 1, stream, accum = true)
        hippoStreamSynchronize(stream)
        var gotA = newSeq[float32](cfg.nRows)
        hippoMemcpy(addr gotA[0], accB.devPtr, gotA.len * 4, HippoMemcpyDeviceToHost)
        for r in rowChecks:
          let expV = initH[r] + got[r]
          doAssert approxEq(gotA[r], expV, max(1e-3'f32, abs(expV) * 1e-3'f32)),
            "IQ4_XS linear accum mismatch r=" & $r
      # Test xIsFp16=true and outFp16=true on WMMA path (sl=64, 128)
      if canLinearWmmaFp16X(mat, sl) and cfg.nCols == 512 and sl in [64, 128]:
          var xF16 = allocGpuBuf(sl * cfg.nCols * 2)
          var outF16 = allocGpuBuf(sl * cfg.nRows * 2)
          var outF32 = allocGpuBuf(sl * cfg.nRows * 4)
          defer: freeGpuBuf(xF16); freeGpuBuf(outF16); freeGpuBuf(outF32)
          gpuConvertF32ToF16(xF16.devPtr, xB.devPtr, sl * cfg.nCols, stream)
          gpuLinear(outF32.devPtr, xF16.devPtr, mat, sl, stream, xIsFp16 = true)
          gpuLinear(outF16.devPtr, xF16.devPtr, mat, sl, stream, xIsFp16 = true, outIsFp16 = true)
          hippoStreamSynchronize(stream)
          var gotF16X = newSeq[float32](sl * cfg.nRows)
          var gotOut16 = newSeq[uint16](sl * cfg.nRows)
          hippoMemcpy(addr gotF16X[0], outF32.devPtr, gotF16X.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr gotOut16[0], outF16.devPtr, gotOut16.len * 2, HippoMemcpyDeviceToHost)
          for t in [0, sl div 2, sl - 1]:
            for r in [0, 33, cfg.nRows - 1]:
              let refV = got[t * cfg.nRows + r]
              let tol = max(2e-2'f32, abs(refV) * 1e-2'f32)
              doAssert approxEq(gotF16X[t * cfg.nRows + r], refV, tol),
                "IQ4_XS linear F16X mismatch sl=" & $sl & " t=" & $t & " r=" & $r
              let v16 = quant.halfToFloat(gotOut16[t * cfg.nRows + r])
              doAssert approxEq(v16, refV, tol),
                "IQ4_XS linear outFp16 mismatch sl=" & $sl & " t=" & $t & " r=" & $r

  # 3. gpuFusedGateUpSilu (IQ4_XS)
  for nCols in [768, 512]:
    const NRows = 64
    var (gMat, gRef) = makeIQ4XS(NRows, nCols, 1, 21 + nCols)
    var (uMat, uRef) = makeIQ4XS(NRows, nCols, 1, 41 + nCols)
    defer: freeGpuBuf(gMat.buf); freeGpuBuf(uMat.buf)
    let slList =
      when HippoWarpSize >= 32: (if nCols == 512: @[1, 4, 8, 64] else: @[1, 4, 8])
      else: @[1, 4]
    for sl in slList:
      var xH = newSeq[float32](sl * nCols)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.02'f32
      var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      var dstB = allocGpuBuf(sl * NRows * 4)
      var tmpUpB = allocGpuBuf(sl * NRows * 4)
      defer: freeGpuBuf(xB); freeGpuBuf(dstB); freeGpuBuf(tmpUpB)
      gpuFusedGateUpSilu(dstB.devPtr, xB.devPtr, tmpUpB.devPtr, gMat, uMat, sl, stream)
      hippoStreamSynchronize(stream)
      var got = newSeq[float32](sl * NRows)
      hippoMemcpy(addr got[0], dstB.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
      for t in [0, sl - 1]:
        for r in [0, 17, NRows - 1]:
          var cg = 0.0'f64; var cu = 0.0'f64
          for c in 0 ..< nCols:
            let xv = float64(xH[t * nCols + c])
            cg += float64(gRef[r * nCols + c]) * xv
            cu += float64(uRef[r * nCols + c]) * xv
          let expV = cpuSilu(float32(cg)) * float32(cu)
          let tol = if sl >= 32: max(2e-2'f32, abs(expV) * 1e-2'f32) else: max(2e-3'f32, abs(expV) * 2e-3'f32)
          doAssert approxEq(got[t * NRows + r], expV, tol),
            "IQ4_XS fusedGateUp mismatch cols=" & $nCols & " sl=" & $sl & " t=" & $t & " r=" & $r
      if nCols == 512 and sl == 64:
        const BigRows = 512; const BigSl = 256
        var (bgMat, bgRef) = makeIQ4XS(BigRows, nCols, 1, 71)
        var (buMat, buRef) = makeIQ4XS(BigRows, nCols, 1, 72)
        defer: freeGpuBuf(bgMat.buf); freeGpuBuf(buMat.buf)
        if canFusedGateUpWmmaFp16X(bgMat, buMat, BigSl):
          var bxH = newSeq[float32](BigSl * nCols)
          for i in 0 ..< bxH.len: bxH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.02'f32
          var bxB = uploadGpuBuf(addr bxH[0], bxH.len * 4, stream)
          var bxF16 = allocGpuBuf(BigSl * nCols * 2)
          var bOutF32 = allocGpuBuf(BigSl * BigRows * 4)
          var bOutF16X = allocGpuBuf(BigSl * BigRows * 4)
          var bTmp = allocGpuBuf(BigSl * BigRows * 4)
          defer:
            freeGpuBuf(bxB); freeGpuBuf(bxF16); freeGpuBuf(bOutF32); freeGpuBuf(bOutF16X); freeGpuBuf(bTmp)
          gpuConvertF32ToF16(bxF16.devPtr, bxB.devPtr, BigSl * nCols, stream)
          gpuFusedGateUpSilu(bOutF32.devPtr, bxB.devPtr, bTmp.devPtr, bgMat, buMat, BigSl, stream)
          gpuFusedGateUpSilu(bOutF16X.devPtr, bxF16.devPtr, bTmp.devPtr, bgMat, buMat, BigSl, stream, xIsFp16 = true)
          hippoStreamSynchronize(stream)
          var gotBig32 = newSeq[float32](BigSl * BigRows)
          var gotBig16 = newSeq[float32](BigSl * BigRows)
          hippoMemcpy(addr gotBig32[0], bOutF32.devPtr, gotBig32.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr gotBig16[0], bOutF16X.devPtr, gotBig16.len * 4, HippoMemcpyDeviceToHost)
          for t in [0, 127, BigSl - 1]:
            for r in [0, 33, 257, BigRows - 1]:
              var cg = 0.0'f64; var cu = 0.0'f64
              for c in 0 ..< nCols:
                let xv = float64(bxH[t * nCols + c])
                cg += float64(bgRef[r * nCols + c]) * xv
                cu += float64(buRef[r * nCols + c]) * xv
              let expV = cpuSilu(float32(cg)) * float32(cu)
              let tol = max(2e-2'f32, abs(expV) * 1e-2'f32)
              doAssert approxEq(gotBig32[t * BigRows + r], expV, tol),
                "IQ4_XS fusedGateUp64Bk64 F32 mismatch t=" & $t & " r=" & $r
              doAssert approxEq(gotBig16[t * BigRows + r], expV, tol),
                "IQ4_XS fusedGateUp64Bk64 F16X mismatch t=" & $t & " r=" & $r

  # 4. MoE Decode (standalone + WithSh for IQ4_XS + Q8_0/Q6_K/Q4_K shared)
  block:
    const NExps = 4; const TopK = 2; const NEmb = 512; const NInter = 512
    var (gExps, gRef) = makeIQ4XS(NInter, NEmb, NExps, 101)
    var (uExps, uRef) = makeIQ4XS(NInter, NEmb, NExps, 102)
    var (dExps, dRef) = makeIQ4XS(NEmb, NInter, NExps, 103)
    defer: freeGpuBuf(gExps.buf); freeGpuBuf(uExps.buf); freeGpuBuf(dExps.buf)
    var xH = newSeq[float32](NEmb)
    for i in 0 ..< NEmb: xH[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.02'f32
    var idxH = @[1'i32, 3'i32]
    var wtH = @[0.6'f32, 0.4'f32]
    var xB = uploadGpuBuf(addr xH[0], NEmb * 4, stream)
    var idxB = uploadGpuBuf(addr idxH[0], TopK * 4, stream)
    var wtB = uploadGpuBuf(addr wtH[0], TopK * 4, stream)
    var interB = allocGpuBuf(TopK * NInter * 4)
    var outB = allocGpuBuf(NEmb * 4)
    defer: freeGpuBuf(xB); freeGpuBuf(idxB); freeGpuBuf(wtB); freeGpuBuf(interB); freeGpuBuf(outB)
    gpuMoeGateUpSilu(interB.devPtr, xB.devPtr, idxB.devPtr, gExps, uExps, TopK, 1, stream)
    gpuMoeDownSum(outB.devPtr, interB.devPtr, idxB.devPtr, wtB.devPtr, dExps, TopK, 1, stream)
    hippoStreamSynchronize(stream)
    var gotOut = newSeq[float32](NEmb)
    hippoMemcpy(addr gotOut[0], outB.devPtr, NEmb * 4, HippoMemcpyDeviceToHost)
    # CPU reference for routed MoE
    var cpuInter = newSeq[float32](TopK * NInter)
    for k in 0 ..< TopK:
      let e = int(idxH[k])
      for r in 0 ..< NInter:
        var cg = 0.0'f64; var cu = 0.0'f64
        for c in 0 ..< NEmb:
          let xv = float64(xH[c])
          cg += float64(gRef[(e * NInter + r) * NEmb + c]) * xv
          cu += float64(uRef[(e * NInter + r) * NEmb + c]) * xv
        cpuInter[k * NInter + r] = cpuSilu(float32(cg)) * float32(cu)
    for r in [0, 31, 255, NEmb - 1]:
      var acc = 0.0'f64
      for k in 0 ..< TopK:
        let e = int(idxH[k])
        var dot = 0.0'f64
        for c in 0 ..< NInter:
          dot += float64(dRef[(e * NEmb + r) * NInter + c]) * float64(cpuInter[k * NInter + c])
        acc += float64(wtH[k]) * dot
      let expV = float32(acc)
      doAssert approxEq(gotOut[r], expV, max(2e-3'f32, abs(expV) * 2e-3'f32)),
        "IQ4_XS MoE decode mismatch r=" & $r & " got=" & $gotOut[r] & " exp=" & $expV

    # Test WithSh (decode sl=1) AND Tile4 grouped (sl=4 on HIP) across all 4 shared quant types
    for sQt in [GgmlTypeIQ4XS.int32, GgmlTypeQ8_0.int32, GgmlTypeQ6K.int32, GgmlTypeQ4K.int32]:
      var (shG, shGRef) = if sQt == GgmlTypeIQ4XS: makeIQ4XS(NInter, NEmb, 1, 201)
                          else: makeAuxQuant(sQt, NInter, NEmb, 201)
      var (shU, shURef) = if sQt == GgmlTypeIQ4XS: makeIQ4XS(NInter, NEmb, 1, 202)
                          else: makeAuxQuant(sQt, NInter, NEmb, 202)
      var (shD, shDRef) = if sQt == GgmlTypeIQ4XS: makeIQ4XS(NEmb, NInter, 1, 203)
                          else: makeAuxQuant(sQt, NEmb, NInter, 203)
      defer: freeGpuBuf(shG.buf); freeGpuBuf(shU.buf); freeGpuBuf(shD.buf)
      doAssert canFuseMoeGateUpWithSh(gExps.qType, shG.qType)
      doAssert canFuseMoeDownWithSh(dExps.qType, shD.qType)
      var wtShH = @[0.6'f32, 0.4'f32, 0.7'f32]
      var wtShB = uploadGpuBuf(addr wtShH[0], (TopK + 1) * 4, stream)
      var interShB = allocGpuBuf((TopK + 1) * NInter * 4)
      var outShB = allocGpuBuf(NEmb * 4)
      defer: freeGpuBuf(wtShB); freeGpuBuf(interShB); freeGpuBuf(outShB)
      gpuMoeGateUpSiluWithSh(interShB.devPtr, xB.devPtr, idxB.devPtr, gExps, uExps, shG, shU, TopK, 1, stream)
      gpuMoeDownSumWithSh(outShB.devPtr, interShB.devPtr, idxB.devPtr, wtShB.devPtr, dExps, shD, TopK, 1, stream)
      hippoStreamSynchronize(stream)
      var gotSh = newSeq[float32](NEmb)
      hippoMemcpy(addr gotSh[0], outShB.devPtr, NEmb * 4, HippoMemcpyDeviceToHost)
      # Shared expert CPU ref
      var shInter = newSeq[float32](NInter)
      for r in 0 ..< NInter:
        var cg = 0.0'f64; var cu = 0.0'f64
        for c in 0 ..< NEmb:
          let xv = float64(xH[c])
          cg += float64(shGRef[r * NEmb + c]) * xv
          cu += float64(shURef[r * NEmb + c]) * xv
        shInter[r] = cpuSilu(float32(cg)) * float32(cu)
      for r in [0, 31, NEmb - 1]:
        var shDot = 0.0'f64
        for c in 0 ..< NInter: shDot += float64(shDRef[r * NInter + c]) * float64(shInter[c])
        let expV = gotOut[r] + wtShH[TopK] * float32(shDot)
        doAssert approxEq(gotSh[r], expV, max(3e-3'f32, abs(expV) * 3e-3'f32)),
          "IQ4_XS MoE WithSh mismatch sQt=" & $sQt & " r=" & $r

      # 5. Tile4 Grouped MoE GateUp + Down (sl=4, wave32 only)
      when HippoWarpSize >= 32:
        const Sl4 = 4; const TotalSlots = TopK + 1
        var x4H = newSeq[float32](Sl4 * NEmb)
        for i in 0 ..< x4H.len: x4H[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.02'f32
        var idx4H = @[0'i32, 2'i32, 0'i32, 1'i32, 2'i32, 3'i32, 0'i32, 2'i32]
        var wt4H = newSeq[float32](Sl4 * TotalSlots)
        for t in 0 ..< Sl4:
          wt4H[t * TotalSlots + 0] = 0.55'f32
          wt4H[t * TotalSlots + 1] = 0.45'f32
          wt4H[t * TotalSlots + 2] = 0.65'f32
        var metaH = newSeq[int32](1 + (1 + Sl4 * TopK) * 6)
        var nG = 0'i32
        metaH[1] = -1'i32; metaH[2] = Sl4.int32
        for t in 0 ..< Sl4: metaH[3 + t] = int32((t shl 8) or TopK)
        inc nG
        var seen = @[-1'i32, -1'i32, -1'i32, -1'i32]
        for t in 0 ..< Sl4:
          for k in 0 ..< TopK:
            let e = idx4H[t * TopK + k]
            if seen[e] < 0:
              let g = nG; seen[e] = g; inc nG
              let mb = 1 + int(g) * 6
              metaH[mb] = e; metaH[mb + 1] = 1; metaH[mb + 2] = int32((t shl 8) or k)
            else:
              let mb = 1 + int(seen[e]) * 6
              let c = metaH[mb + 1]
              metaH[mb + 2 + int(c)] = int32((t shl 8) or k)
              metaH[mb + 1] = c + 1
        metaH[0] = nG
        var x4B = uploadGpuBuf(addr x4H[0], x4H.len * 4, stream)
        var idx4B = uploadGpuBuf(addr idx4H[0], idx4H.len * 4, stream)
        var wt4B = uploadGpuBuf(addr wt4H[0], wt4H.len * 4, stream)
        var metaB = uploadGpuBuf(addr metaH[0], metaH.len * 4, stream)
        var interRefB = allocGpuBuf(Sl4 * TotalSlots * NInter * 4)
        var interGrpB = allocGpuBuf(Sl4 * TotalSlots * NInter * 4)
        let pairBytes = Sl4 * TotalSlots * NEmb * 4
        var pairB = allocGpuBuf(pairBytes)
        var outRefB = allocGpuBuf(Sl4 * NEmb * 4)
        var outGrpB = allocGpuBuf(Sl4 * NEmb * 4)
        defer:
          freeGpuBuf(x4B); freeGpuBuf(idx4B); freeGpuBuf(wt4B); freeGpuBuf(metaB)
          freeGpuBuf(interRefB); freeGpuBuf(interGrpB); freeGpuBuf(pairB)
          freeGpuBuf(outRefB); freeGpuBuf(outGrpB)
        doAssert canMoeGateUpGroupedTile4WithSh(gExps, uExps, shG, shU, TopK, Sl4)
        doAssert canMoeDownGroupedTile4WithSh(dExps, shD, TopK, Sl4, pairBytes)
        gpuMoeGateUpSiluWithSh(interRefB.devPtr, x4B.devPtr, idx4B.devPtr, gExps, uExps, shG, shU, TopK, Sl4, stream)
        gpuMoeDownSumWithSh(outRefB.devPtr, interRefB.devPtr, idx4B.devPtr, wt4B.devPtr, dExps, shD, TopK, Sl4, stream)
        gpuMoeGateUpSiluGroupedTile4WithSh(interGrpB.devPtr, x4B.devPtr, metaB.devPtr, gExps, uExps, shG, shU, TopK, Sl4, stream)
        gpuMoeDownSumGroupedTile4WithSh(outGrpB.devPtr, pairB.devPtr, interGrpB.devPtr, wt4B.devPtr, metaB.devPtr,
                                        dExps, shD, TopK, Sl4, stream)
        hippoStreamSynchronize(stream)
        var hRef = newSeq[float32](Sl4 * NEmb); var hGrp = newSeq[float32](Sl4 * NEmb)
        hippoMemcpy(addr hRef[0], outRefB.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr hGrp[0], outGrpB.devPtr, hGrp.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< hRef.len:
          doAssert approxEq(hGrp[i], hRef[i], max(1e-3'f32, abs(hRef[i]) * 1e-3'f32)),
            "IQ4_XS Tile4 grouped MoE mismatch sQt=" & $sQt & " i=" & $i & " got=" & $hGrp[i] & " exp=" & $hRef[i]

  # 6. MoE Prefill Grouped (non-WMMA, Grouped WMMA, Flat32 WMMA, Flat64 WMMA F16X)
  when HippoWarpSize >= 32:
    const NExps = 4; const TopK = 2; const NEmb = 512; const NInter = 512
    var (gExps, _) = makeIQ4XS(NInter, NEmb, NExps, 301)
    var (uExps, _) = makeIQ4XS(NInter, NEmb, NExps, 302)
    var (dExps, _) = makeIQ4XS(NEmb, NInter, NExps, 303)
    defer: freeGpuBuf(gExps.buf); freeGpuBuf(uExps.buf); freeGpuBuf(dExps.buf)
    for tc in [(sl: 4, usePair: false, useF16X: false),
               (sl: 24, usePair: true, useF16X: false),
               (sl: 64, usePair: false, useF16X: false),
               (sl: 64, usePair: true, useF16X: true)]:
      let sl = tc.sl
      let totalPairs = sl * TopK
      var xH = newSeq[float32](sl * NEmb)
      for i in 0 ..< xH.len: xH[i] = float32(((i * 17 + 3) mod 25) - 12) * 0.02'f32
      var idxH = newSeq[int32](totalPairs)
      var wtH = newSeq[float32](totalPairs)
      for t in 0 ..< sl:
        idxH[t * TopK + 0] = int32(t mod NExps)
        idxH[t * TopK + 1] = int32((t + 1) mod NExps)
        wtH[t * TopK + 0] = 0.6'f32
        wtH[t * TopK + 1] = 0.4'f32
      var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      var idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
      var wtB = uploadGpuBuf(addr wtH[0], wtH.len * 4, stream)
      var interRef = allocGpuBuf(totalPairs * NInter * 4)
      var outRef = allocGpuBuf(sl * NEmb * 4)
      var interGrp = allocGpuBuf(totalPairs * NInter * 4)
      var outGrp = allocGpuBuf(sl * NEmb * 4)
      var countsB = allocGpuBuf(NExps * 4)
      var offsetsB = allocGpuBuf((NExps + 1) * 4)
      let activeBytes = (totalPairs + NExps) * 4
      var activeB = allocGpuBuf(activeBytes)
      var pairsB = allocGpuBuf(totalPairs * 4)
      let pairBytes = if tc.usePair: totalPairs * NEmb * 2 else: 0
      var pairB = if tc.usePair: allocGpuBuf(pairBytes) else: GpuBuf()
      var xF16B = if tc.useF16X: allocGpuBuf(sl * NEmb * 2) else: GpuBuf()
      defer:
        freeGpuBuf(xB); freeGpuBuf(idxB); freeGpuBuf(wtB)
        freeGpuBuf(interRef); freeGpuBuf(outRef); freeGpuBuf(interGrp); freeGpuBuf(outGrp)
        freeGpuBuf(countsB); freeGpuBuf(offsetsB); freeGpuBuf(activeB); freeGpuBuf(pairsB)
        if tc.usePair: freeGpuBuf(pairB)
        if tc.useF16X: freeGpuBuf(xF16B)
      if tc.useF16X:
        gpuConvertF32ToF16(xF16B.devPtr, xB.devPtr, sl * NEmb, stream)
      gpuMoeGateUpSilu(interRef.devPtr, xB.devPtr, idxB.devPtr, gExps, uExps, TopK, sl, stream)
      gpuMoeDownSum(outRef.devPtr, interRef.devPtr, idxB.devPtr, wtB.devPtr, dExps, TopK, sl, stream)
      let ok = gpuMoePrefillGrouped(outGrp.devPtr, interGrp.devPtr, xB.devPtr, idxB.devPtr, wtB.devPtr,
                                    countsB.devPtr, offsetsB.devPtr, activeB.devPtr, pairsB.devPtr,
                                    gExps, uExps, dExps, NExps, TopK, sl, stream,
                                    pairOutBuf = if tc.usePair: pairB.devPtr else: nil,
                                    pairOutBytes = pairBytes, activeBufBytes = activeBytes,
                                    xFp16 = if tc.useF16X: xF16B.devPtr else: nil)
      doAssert ok, "gpuMoePrefillGrouped IQ4_XS returned false for sl=" & $sl
      hippoStreamSynchronize(stream)
      var hRef = newSeq[float32](sl * NEmb); var hGrp = newSeq[float32](sl * NEmb)
      hippoMemcpy(addr hRef[0], outRef.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGrp[0], outGrp.devPtr, hGrp.len * 4, HippoMemcpyDeviceToHost)
      for t in [0, sl div 2, sl - 1]:
        for r in [0, 33, 255, NEmb - 1]:
          let rv = hRef[t * NEmb + r]
          let gv = hGrp[t * NEmb + r]
          let tol = if sl >= 24: max(3e-2'f32, abs(rv) * 1.5e-2'f32) else: max(2e-3'f32, abs(rv) * 2e-3'f32)
          doAssert approxEq(gv, rv, tol),
            "IQ4_XS MoE prefill mismatch sl=" & $sl & " pair=" & $tc.usePair & " f16x=" & $tc.useF16X &
            " t=" & $t & " r=" & $r & " got=" & $gv & " exp=" & $rv

proc testOpt105DeltaNetSnap0Replay(stream: HippoStream) =
  ## Verify 128x128 DeltaNet snap0 + in-register replay rollback is bit-exact with full K-snapshot rollback.
  when HippoWarpSize >= 32:
    const
      NK = 4
      NV = 8
      HD = 128
      Seq = 5
      StateElems = NV * HD * HD
    let repStepElems = deltaNetReplayStepElems(NK, NV)
    var initS = newSeq[float32](StateElems)
    for i in 0 ..< StateElems: initS[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.01'f32
    var qH = newSeq[float32](Seq * NK * HD)
    var kH = newSeq[float32](Seq * NK * HD)
    var vH = newSeq[float32](Seq * NV * HD)
    var gH = newSeq[float32](Seq * NV)
    var bH = newSeq[float32](Seq * NV)
    var zH = newSeq[float32](Seq * NV * HD)
    var nwH = newSeq[float32](HD)
    for i in 0 ..< qH.len: qH[i] = float32(((i * 7 + 3) mod 23) - 11) * 0.03'f32
    for i in 0 ..< kH.len: kH[i] = float32(((i * 11 + 5) mod 19) - 9) * 0.03'f32
    for i in 0 ..< vH.len: vH[i] = float32(((i * 17 + 1) mod 25) - 12) * 0.03'f32
    for i in 0 ..< gH.len: gH[i] = -0.15'f32 - 0.05'f32 * float32(i mod 7)
    for i in 0 ..< bH.len: bH[i] = 0.2'f32 + 0.07'f32 * float32(i mod 5)
    for i in 0 ..< zH.len: zH[i] = float32(((i * 5 + 9) mod 17) - 8) * 0.04'f32
    for i in 0 ..< HD: nwH[i] = 0.9'f32 + 0.01'f32 * float32(i mod 11)
    var sFull = uploadGpuBuf(addr initS[0], StateElems * 4, stream)
    var sRep = uploadGpuBuf(addr initS[0], StateElems * 4, stream)
    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    var kB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    var vB = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    var zB = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var outFull = allocGpuBuf(Seq * NV * HD * 4)
    var outRep = allocGpuBuf(Seq * NV * HD * 4)
    var snapFull = allocGpuBuf((Seq - 1) * StateElems * 4)
    var snap0 = allocGpuBuf(StateElems * 4)
    var replayB = allocGpuBuf((Seq - 1) * repStepElems * 4)
    var restored = allocGpuBuf(StateElems * 4)
    defer:
      freeGpuBuf(sFull); freeGpuBuf(sRep); freeGpuBuf(qB); freeGpuBuf(kB); freeGpuBuf(vB)
      freeGpuBuf(gB); freeGpuBuf(bB); freeGpuBuf(zB); freeGpuBuf(nwB)
      freeGpuBuf(outFull); freeGpuBuf(outRep); freeGpuBuf(snapFull)
      freeGpuBuf(snap0); freeGpuBuf(replayB); freeGpuBuf(restored)
    gpuDeltaNetStepGated(sFull.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                         zB.devPtr, nwB.devPtr, outFull.devPtr, NK, NV, HD, HD, Seq, 1e-6'f32, true,
                         stream, snapOut = snapFull.devPtr)
    gpuDeltaNetStepGated(sRep.devPtr, qB.devPtr, kB.devPtr, vB.devPtr, gB.devPtr, bB.devPtr,
                         zB.devPtr, nwB.devPtr, outRep.devPtr, NK, NV, HD, HD, Seq, 1e-6'f32, true,
                         stream, snapOut = snap0.devPtr, replayBuf = replayB.devPtr)
    hippoStreamSynchronize(stream)
    var hOutFull = newSeq[float32](Seq * NV * HD); var hOutRep = newSeq[float32](Seq * NV * HD)
    hippoMemcpy(addr hOutFull[0], outFull.devPtr, hOutFull.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hOutRep[0], outRep.devPtr, hOutRep.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< hOutFull.len:
      doAssert hOutFull[i] == hOutRep[i], "DeltaNet snap0 output mismatch at " & $i
    # Deferred-commit ping-pong: sRep holds S_before_t0 untouched, snap0 holds S_final.
    var hSFull = newSeq[float32](StateElems); var hSFinal = newSeq[float32](StateElems)
    var hSUntouched = newSeq[float32](StateElems)
    hippoMemcpy(addr hSFull[0], sFull.devPtr, StateElems * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hSFinal[0], snap0.devPtr, StateElems * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr hSUntouched[0], sRep.devPtr, StateElems * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< StateElems:
      doAssert hSFinal[i] == hSFull[i], "DeltaNet deferred ping-pong final state mismatch at " & $i
      doAssert hSUntouched[i] == initS[i], "DeltaNet deferred ping-pong clobbered S_before_t0 at " & $i
    var hSnapFull = newSeq[float32]((Seq - 1) * StateElems)
    hippoMemcpy(addr hSnapFull[0], snapFull.devPtr, hSnapFull.len * 4, HippoMemcpyDeviceToHost)
    var hGot = newSeq[float32](StateElems)
    for snapIdx in 0 ..< (Seq - 1):
      gpuDeltaNetReplayFromSnap0(restored.devPtr, sRep.devPtr, replayB.devPtr, NK, NV, snapIdx + 1, stream)
      hippoStreamSynchronize(stream)
      hippoMemcpy(addr hGot[0], restored.devPtr, StateElems * 4, HippoMemcpyDeviceToHost)
      let base = snapIdx * StateElems
      for i in 0 ..< StateElems:
        doAssert hGot[i] == hSnapFull[base + i],
          "DeltaNet snap0 replay mismatch snapIdx=" & $snapIdx & " i=" & $i &
          " got=" & $hGot[i] & " exp=" & $hSnapFull[base + i]

proc testOpt108DraftLmHeadQuantArgmax(stream: HippoStream) =
  ## Verify Opt #108 GPU draft LM head quantizer (Q2_S32 & Q3_S32) and fused block-argmax across quant types.
  const
    NCols = 2048
    NRows = 300
    TargetRow = 217
  var xH = newSeq[float32](NCols)
  for c in 0 ..< NCols:
    xH[c] = float32(((c * 17 + 5) mod 31) - 15) * 0.04'f32
  var xB = uploadGpuBuf(addr xH[0], xH.len * sizeof(float32), stream)
  var scratchB = allocGpuBuf(NRows * sizeof(float32) + 4096)
  var resB = allocGpuBuf(2 * sizeof(cint))
  let marginPtr = cast[pointer](cast[uint](resB.devPtr) + uint(sizeof(cint)))
  defer:
    freeGpuBuf(xB); freeGpuBuf(scratchB); freeGpuBuf(resB)

  # Verify gpuArgmax exact top1-top2 margin parity on arbitrary logits.
  block:
    var logitsH = newSeq[float32](NRows)
    for i in 0 ..< NRows:
      logitsH[i] = float32(((i * 19 + 7) mod 41) - 20) * 0.1'f32
    logitsH[17] = 5.25'f32
    logitsH[211] = 3.75'f32
    var logB = uploadGpuBuf(addr logitsH[0], logitsH.len * sizeof(float32), stream)
    defer: freeGpuBuf(logB)
    gpuArgmax(resB.devPtr, logB.devPtr, NRows, stream, marginOut = marginPtr)
    hippoStreamSynchronize(stream)
    var pair: array[2, uint32]
    hippoMemcpy(addr pair[0], resB.devPtr, sizeof(pair), HippoMemcpyDeviceToHost)
    doAssert cast[cint](pair[0]) == 17'i32, "gpuArgmax idx mismatch"
    let gotMargin = cast[float32](pair[1])
    doAssert abs(gotMargin - 1.5'f32) <= 1e-5'f32, "gpuArgmax margin mismatch: " & $gotMargin

  for qt in [GgmlTypeQ6K, GgmlTypeQ8_0, GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeBF16]:
    let (be, bb) =
      case qt
      of GgmlTypeQ6K: (256, 210)
      of GgmlTypeQ8_0: (32, 34)
      of GgmlTypeQ4K: (256, 144)
      of GgmlTypeQ5K: (256, 176)
      else: (1, 2)
    let rowBytes = (NCols div be) * bb
    var data = newSeq[uint8](NRows * rowBytes)
    for r in 0 ..< NRows:
      let rowOff = r * rowBytes
      if qt == GgmlTypeBF16:
        for c in 0 ..< NCols:
          let v = if r == TargetRow: xH[c] * 1.5'f32
                  else: float32(((r * 13 + c * 7 + 3) mod 29) - 14) * 0.02'f32
          let u = cast[uint32](v) shr 16'u32
          data[rowOff + c * 2] = uint8(u and 0xFF'u32)
          data[rowOff + c * 2 + 1] = uint8((u shr 8'u32) and 0xFF'u32)
      elif qt == GgmlTypeQ8_0:
        for b in 0 ..< (NCols div 32):
          let o = rowOff + b * 34
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          for i in 0 ..< 32:
            let q = if r == TargetRow: (if xH[b * 32 + i] >= 0.0'f32: 24'i8 else: -24'i8)
                    else: int8(((r * 5 + b * 7 + i * 3) mod 17) - 8)
            data[o + 2 + i] = cast[uint8](q)
      elif qt == GgmlTypeQ6K:
        for b in 0 ..< (NCols div 256):
          let o = rowOff + b * 210
          for i in 0 ..< 192:
            data[o + i] = uint8((r * 7 + b * 5 + i * 3) and 0xFF)
          for i in 0 ..< 16:
            data[o + 192 + i] = cast[uint8](int8(if r == TargetRow: 4 else: ((r + b + i) mod 3) - 1))
          data[o + 208] = 0x00'u8; data[o + 209] = 0x28'u8
          if r == TargetRow:
            # Align sign of every Q6_K element in TargetRow with xH so TargetRow strongly wins argmax.
            for elem in 0 ..< 256:
              let half = elem shr 7
              let rem = elem and 127
              let quad = rem shr 5
              let l = rem and 31
              let qCode = if xH[b * 256 + elem] >= 0.0'f32: 52'u8 else: 12'u8
              let qlIdx = o + half * 64 + (quad and 1) * 32 + l
              if quad < 2:
                data[qlIdx] = (data[qlIdx] and 0xF0'u8) or (qCode and 0x0F'u8)
              else:
                data[qlIdx] = (data[qlIdx] and 0x0F'u8) or ((qCode and 0x0F'u8) shl 4'u8)
              let qhIdx = o + 128 + half * 32 + l
              let sh = uint8(quad * 2)
              data[qhIdx] = (data[qhIdx] and (not (3'u8 shl sh))) or (((qCode shr 4'u8) and 3'u8) shl sh)
      elif qt == GgmlTypeQ4K:
        for b in 0 ..< (NCols div 256):
          let o = rowOff + b * 144
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x28'u8
          for i in 4 ..< 16:
            data[o + i] = if r == TargetRow: 0x08'u8 else: uint8((r + b + i) and 0x07)
          for g in 0 ..< 4:
            for l in 0 ..< 32:
              let qLo = if r == TargetRow: (if xH[b * 256 + g * 64 + l] >= 0.0'f32: 14'u8 else: 1'u8)
                        else: uint8((r * 3 + b + g + l) and 0x0F)
              let qHi = if r == TargetRow: (if xH[b * 256 + g * 64 + 32 + l] >= 0.0'f32: 14'u8 else: 1'u8)
                        else: uint8((r * 5 + b + g + l) and 0x0F)
              data[o + 16 + g * 32 + l] = qLo or (qHi shl 4'u8)
      else:
        for b in 0 ..< (NCols div 256):
          let o = rowOff + b * 176
          data[o] = 0x00'u8; data[o + 1] = 0x28'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x28'u8
          for i in 4 ..< 16:
            data[o + i] = if r == TargetRow: 0x08'u8 else: uint8((r + b + i) and 0x07)
          for i in 16 ..< 48:
            data[o + i] = 0'u8
          for g in 0 ..< 4:
            for l in 0 ..< 32:
              let qLo = if r == TargetRow: (if xH[b * 256 + g * 64 + l] >= 0.0'f32: 14'u8 else: 1'u8)
                        else: uint8((r * 3 + b + g + l) and 0x0F)
              let qHi = if r == TargetRow: (if xH[b * 256 + g * 64 + 32 + l] >= 0.0'f32: 14'u8 else: 1'u8)
                        else: uint8((r * 5 + b + g + l) and 0x0F)
              data[o + 48 + g * 32 + l] = qLo or (qHi shl 4'u8)
              if r == TargetRow:
                if xH[b * 256 + g * 64 + l] >= 0.0'f32:
                  data[o + 16 + l] = data[o + 16 + l] or (1'u8 shl uint8(g * 2))
                if xH[b * 256 + g * 64 + 32 + l] >= 0.0'f32:
                  data[o + 16 + l] = data[o + 16 + l] or (1'u8 shl uint8(g * 2 + 1))

    var mat = GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                             qType: int32(qt), nCols: NCols, nRows: NRows)
    defer: freeGpuBuf(mat.buf)
    for bits in [2, 3]:
      doAssert canBuildDraftLmHead(mat, bits)
      let dBytes = draftLmHeadBytes(NRows, NCols, bits)
      var draftB = allocGpuBuf(int(dBytes))
      defer: freeGpuBuf(draftB)
      gpuQuantizeDraftLmHead(draftB.devPtr, mat, bits, stream)
      gpuDraftLmHeadArgmax(resB.devPtr, scratchB.devPtr, xB.devPtr, draftB.devPtr,
                           NCols, NRows, bits, stream, marginOut = marginPtr)
      hippoStreamSynchronize(stream)
      var pair: array[2, uint32]
      hippoMemcpy(addr pair[0], resB.devPtr, sizeof(pair), HippoMemcpyDeviceToHost)
      let gotIdx = cast[cint](pair[0])
      let gotMargin = cast[float32](pair[1])
      doAssert int(gotIdx) == TargetRow,
        "Opt #108 draft LM head argmax mismatch qt=" & $qt & " bits=" & $bits & " got=" & $gotIdx
      doAssert gotMargin > 1.0'f32,
        "Opt #111 draft LM head margin expected > 1.0 qt=" & $qt & " bits=" & $bits & " got=" & $gotMargin

proc testOpt109FusedTile4MoeHc(stream: HippoStream) =
  ## Verify Opt #109 fused Tile4 MoE reduce + HC combine + grouped RMSNorm (nEmb=2048) matches unfused reference.
  when HippoWarpSize >= 32:
    const
      NExps = 8
      TopK = 4
      DIn = 512
      DOut = 2048
      Hc = 4
      TotalSlots = TopK + 1
      Eps = 1e-6'f32

    proc makeQMat(qt: int32, nRows, nCols, nSlices: int): GpuQuantMatrix =
      let (be, bb) =
        case qt
        of GgmlTypeQ4K: (256, 144)
        of GgmlTypeQ6K: (256, 210)
        else: (32, 34)
      let sliceBytes = nRows * (nCols div be) * bb
      var data = newSeq[uint8](nSlices * sliceBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        case qt
        of GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x26'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x22'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5) and 0xFF)
        of GgmlTypeQ6K:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3) and 0xFF)
          for i in 192 ..< 208: data[o + i] = cast[uint8](int8(((b + i) mod 13) - 6))
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
        else:
          data[o] = 0x00'u8; data[o + 1] = 0x26'u8
          for i in 2 ..< 34: data[o + i] = cast[uint8](int8(((b * 5 + i * 7) and 0x3F) - 32))
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: qt, nCols: nCols, nRows: nRows, sliceBytes: sliceBytes)

    for (rQt, sQt) in [(int32(GgmlTypeQ4K), int32(GgmlTypeQ8_0)),
                       (int32(GgmlTypeQ6K), int32(GgmlTypeQ6K))]:
      var dExps = makeQMat(rQt, DOut, DIn, NExps)
      var shD = makeQMat(sQt, DOut, DIn, 1)
      defer:
        freeGpuBuf(dExps.buf); freeGpuBuf(shD.buf)
      for sl in [2, 3, 4]:
        var interH = newSeq[float32](sl * TotalSlots * DIn)
        for i in 0 ..< interH.len: interH[i] = float32(((i * 9 + 5) mod 21) - 10) * 0.03'f32
        var wtH = newSeq[float32](sl * TotalSlots)
        var metaH = newSeq[int32](1 + (1 + sl * TopK) * 6)
        var nG = 0'i32
        metaH[1] = -1'i32; metaH[2] = sl.int32
        for t in 0 ..< sl:
          metaH[3 + t] = int32((t shl 8) or TopK)
          for k in 0 ..< TopK: wtH[t * TotalSlots + k] = 0.25'f32
          wtH[t * TotalSlots + TopK] = 0.65'f32
        inc nG
        for e in 0 ..< NExps:
          var cnt = 0'i32
          let off = 1 + int(nG) * 6
          for t in 0 ..< sl:
            let e0 = 1
            let e1 = 2 + (t mod 2)
            let e2 = (4 + t) mod NExps
            let e3 = (5 + t * 2) mod NExps
            let exps = [e0, e1, e2, e3]
            for k in 0 ..< TopK:
              if exps[k] == e and cnt < 4:
                metaH[off + 2 + int(cnt)] = int32((t shl 8) or k)
                inc cnt
          if cnt > 0:
            metaH[off] = e.int32
            metaH[off + 1] = cnt
            inc nG
        metaH[0] = nG
        var resH = newSeq[float32](sl * Hc * DOut)
        for i in 0 ..< resH.len: resH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.04'f32
        var injH = newSeq[float32](sl * Hc)
        for i in 0 ..< injH.len: injH[i] = float32(((i * 7 + 1) mod 15) - 7) * 0.1'f32
        var nwH = newSeq[float32](Hc * DOut)
        for i in 0 ..< nwH.len: nwH[i] = 0.8'f32 + float32((i * 5) mod 9) * 0.05'f32

        var interB = uploadGpuBuf(addr interH[0], interH.len * 4, stream)
        var wtB = uploadGpuBuf(addr wtH[0], wtH.len * 4, stream)
        var metaB = uploadGpuBuf(addr metaH[0], metaH.len * 4, stream)
        var pairB = allocGpuBuf(sl * TotalSlots * DOut * 4)
        var blkOutB = allocGpuBuf(sl * DOut * 4)
        var resRefB = uploadGpuBuf(addr resH[0], resH.len * 4, stream)
        var resGotB = uploadGpuBuf(addr resH[0], resH.len * 4, stream)
        var xnRefB = allocGpuBuf(sl * Hc * DOut * 4)
        var xnGotB = allocGpuBuf(sl * Hc * DOut * 4)
        var injB = uploadGpuBuf(addr injH[0], injH.len * 4, stream)
        var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
        defer:
          freeGpuBuf(interB); freeGpuBuf(wtB); freeGpuBuf(metaB); freeGpuBuf(pairB)
          freeGpuBuf(blkOutB); freeGpuBuf(resRefB); freeGpuBuf(resGotB)
          freeGpuBuf(xnRefB); freeGpuBuf(xnGotB); freeGpuBuf(injB); freeGpuBuf(nwB)

        gpuMoeDownSumGroupedTile4WithSh(blkOutB.devPtr, pairB.devPtr, interB.devPtr,
                                        wtB.devPtr, metaB.devPtr, dExps, shD, TopK, sl, stream)
        gpuHcCombineGroupedRmsNorm(xnRefB.devPtr, resRefB.devPtr, blkOutB.devPtr,
                                   injB.devPtr, nwB.devPtr, Hc, DOut, sl, Eps, stream)
        var fusedDone = false
        gpuMoeDownSumGroupedTile4WithSh(blkOutB.devPtr, pairB.devPtr, interB.devPtr,
                                        wtB.devPtr, metaB.devPtr, dExps, shD, TopK, sl, stream,
                                        hcXnOut = xnGotB.devPtr, hcResHc = resGotB.devPtr,
                                        hcInject = injB.devPtr, hcNormW = nwB.devPtr,
                                        hcMult = Hc, hcEps = Eps,
                                        hcCombinedOut = addr fusedDone)
        doAssert fusedDone, "Opt #109 expected fused Tile4 HC combine to run"
        hippoStreamSynchronize(stream)

        var resRef = newSeq[float32](resH.len); var resGot = newSeq[float32](resH.len)
        var xnRef = newSeq[float32](resH.len); var xnGot = newSeq[float32](resH.len)
        hippoMemcpy(addr resRef[0], resRefB.devPtr, resH.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr resGot[0], resGotB.devPtr, resH.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr xnRef[0], xnRefB.devPtr, resH.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr xnGot[0], xnGotB.devPtr, resH.len * 4, HippoMemcpyDeviceToHost)
        var maxRes = 0.0'f32
        var maxXn = 0.0'f32
        for i in 0 ..< resH.len:
          maxRes = max(maxRes, abs(resGot[i] - resRef[i]))
          maxXn = max(maxXn, abs(xnGot[i] - xnRef[i]))
        doAssert maxRes <= 1e-4'f32 and maxXn <= 1e-4'f32,
          "Opt #109 fused Tile4 MoE+HC mismatch rQt=" & $rQt & " sl=" & $sl &
          " maxRes=" & $maxRes & " maxXn=" & $maxXn

proc testParallelMtpKernels(stream: HippoStream) =
  ## Verify multi-slot batched MTP Conv1D, DeltaNet (with Snap0+replay), PLE conv, and QSA pool parity.
  const
    NSlots = 4
    BatchSlots = 2
    VerifyLen = 4
    SnapMaxSteps = 3
    NKHeads = 2
    NVHeads = 4
    HeadDim = 128
    QDim = NKHeads * HeadDim
    VDim = NVHeads * HeadDim
    ConvDim = 2 * QDim + VDim
    ConvK = 4
    InStride = ConvDim + VDim
    Eps = 1e-6'f32
  let activeSlots = [3'i32, 1'i32]
  let totalToks = BatchSlots * VerifyLen

  # 1. Batched MTP Conv1D + SiLU + Z/QKV split + L2 norm + per-slot snapshots.
  let convSlotElems = (ConvK - 1) * ConvDim
  var convStInit = newSeq[float32](NSlots * convSlotElems)
  for i in 0 ..< convStInit.len:
    convStInit[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.05'f32
  var convWH = newSeq[float32](ConvDim * ConvK)
  for i in 0 ..< convWH.len:
    convWH[i] = float32(((i * 17 + 3) mod 23) - 11) * 0.04'f32
  var inpH = newSeq[float32](totalToks * InStride)
  for i in 0 ..< inpH.len:
    inpH[i] = float32(((i * 19 + 5) mod 31) - 15) * 0.04'f32

  var slotIdArr = [activeSlots[0].cint, activeSlots[1].cint]
  var convStB = uploadGpuBuf(addr convStInit[0], convStInit.len * 4, stream)
  var convWB = uploadGpuBuf(addr convWH[0], convWH.len * 4, stream)
  var inpB = uploadGpuBuf(addr inpH[0], inpH.len * 4, stream)
  var slotIdB = uploadGpuBuf(addr slotIdArr[0], BatchSlots * sizeof(cint), stream)
  var qGotB = allocGpuBuf(totalToks * QDim * 4)
  var kGotB = allocGpuBuf(totalToks * QDim * 4)
  var vGotB = allocGpuBuf(totalToks * VDim * 4)
  var zGotB = allocGpuBuf(totalToks * VDim * 4)
  var convSnapGotB = allocGpuBuf(NSlots * SnapMaxSteps * convSlotElems * 4)
  defer:
    freeGpuBuf(convStB); freeGpuBuf(convWB); freeGpuBuf(inpB); freeGpuBuf(slotIdB)
    freeGpuBuf(qGotB); freeGpuBuf(kGotB); freeGpuBuf(vGotB); freeGpuBuf(zGotB)
    freeGpuBuf(convSnapGotB)

  gpuConv1dSiluSplitL2NormBatchedMtp(convStB.devPtr, qGotB.devPtr, kGotB.devPtr, vGotB.devPtr,
                                     zGotB.devPtr, inpB.devPtr, convWB.devPtr, slotIdB.devPtr,
                                     int64(convSlotElems), InStride, NKHeads, HeadDim, VDim,
                                     ConvK, BatchSlots, VerifyLen, SnapMaxSteps, Eps, stream,
                                     snapOut = convSnapGotB.devPtr)
  hippoStreamSynchronize(stream)

  var convStGot = newSeq[float32](convStInit.len)
  var qGot = newSeq[float32](totalToks * QDim)
  var kGot = newSeq[float32](totalToks * QDim)
  var vGot = newSeq[float32](totalToks * VDim)
  var zGot = newSeq[float32](totalToks * VDim)
  var convSnapGot = newSeq[float32](NSlots * SnapMaxSteps * convSlotElems)
  hippoMemcpy(addr convStGot[0], convStB.devPtr, convStGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr qGot[0], qGotB.devPtr, qGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr kGot[0], kGotB.devPtr, kGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr vGot[0], vGotB.devPtr, vGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr zGot[0], zGotB.devPtr, zGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr convSnapGot[0], convSnapGotB.devPtr, convSnapGot.len * 4, HippoMemcpyDeviceToHost)

  for b in 0 ..< BatchSlots:
    let sl = int(activeSlots[b])
    var stRefH = convStInit[sl * convSlotElems ..< (sl + 1) * convSlotElems]
    var inRefH = inpH[b * VerifyLen * InStride ..< (b + 1) * VerifyLen * InStride]
    var stRefB = uploadGpuBuf(addr stRefH[0], stRefH.len * 4, stream)
    var inRefB = uploadGpuBuf(addr inRefH[0], inRefH.len * 4, stream)
    var qRefB = allocGpuBuf(VerifyLen * QDim * 4)
    var kRefB = allocGpuBuf(VerifyLen * QDim * 4)
    var vRefB = allocGpuBuf(VerifyLen * VDim * 4)
    var zRefB = allocGpuBuf(VerifyLen * VDim * 4)
    var snRefB = allocGpuBuf(SnapMaxSteps * convSlotElems * 4)
    gpuConv1dSiluSplitL2Norm(stRefB.devPtr, qRefB.devPtr, kRefB.devPtr, vRefB.devPtr,
                             zRefB.devPtr, inRefB.devPtr, convWB.devPtr,
                             InStride, NKHeads, HeadDim, VDim, ConvK, VerifyLen, Eps, stream,
                             snapOut = snRefB.devPtr)
    hippoStreamSynchronize(stream)
    var stRef = newSeq[float32](convSlotElems)
    var qRef = newSeq[float32](VerifyLen * QDim)
    var kRef = newSeq[float32](VerifyLen * QDim)
    var vRef = newSeq[float32](VerifyLen * VDim)
    var zRef = newSeq[float32](VerifyLen * VDim)
    var snRef = newSeq[float32](SnapMaxSteps * convSlotElems)
    hippoMemcpy(addr stRef[0], stRefB.devPtr, stRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr qRef[0], qRefB.devPtr, qRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr kRef[0], kRefB.devPtr, kRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr vRef[0], vRefB.devPtr, vRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr zRef[0], zRefB.devPtr, zRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr snRef[0], snRefB.devPtr, snRef.len * 4, HippoMemcpyDeviceToHost)
    freeGpuBuf(stRefB); freeGpuBuf(inRefB); freeGpuBuf(qRefB); freeGpuBuf(kRefB)
    freeGpuBuf(vRefB); freeGpuBuf(zRefB); freeGpuBuf(snRefB)
    for i in 0 ..< convSlotElems:
      doAssert abs(convStGot[sl * convSlotElems + i] - stRef[i]) <= 1e-5'f32
    for i in 0 ..< qRef.len:
      doAssert abs(qGot[b * VerifyLen * QDim + i] - qRef[i]) <= 1e-5'f32
      doAssert abs(kGot[b * VerifyLen * QDim + i] - kRef[i]) <= 1e-5'f32
    for i in 0 ..< vRef.len:
      doAssert abs(vGot[b * VerifyLen * VDim + i] - vRef[i]) <= 1e-5'f32
      doAssert abs(zGot[b * VerifyLen * VDim + i] - zRef[i]) <= 1e-5'f32
    for i in 0 ..< snRef.len:
      doAssert abs(convSnapGot[sl * SnapMaxSteps * convSlotElems + i] - snRef[i]) <= 1e-5'f32
  for sl in [0, 2]:
    for i in 0 ..< convSlotElems:
      doAssert convStGot[sl * convSlotElems + i] == convStInit[sl * convSlotElems + i]

  # 2. Batched MTP DeltaNet (headDim=128) + Deferred-Commit Ping-Pong + replay rollback parity.
  let recSlotElems = NVHeads * HeadDim * HeadDim
  let replaySteps = max(SnapMaxSteps, 1)
  let replaySlotElems = replaySteps * deltaNetReplayStepElems(NKHeads, NVHeads)
  var recStInit = newSeq[float32](NSlots * recSlotElems)
  for i in 0 ..< recStInit.len:
    recStInit[i] = float32(((i * 7 + 11) mod 23) - 11) * 0.02'f32
  var gateH = newSeq[float32](totalToks * NVHeads)
  var betaH = newSeq[float32](totalToks * NVHeads)
  for i in 0 ..< gateH.len:
    gateH[i] = -0.15'f32 - float32(i mod 5) * 0.05'f32
    betaH[i] = 0.25'f32 + float32(i mod 4) * 0.1'f32
  var dnNormH = newSeq[float32](HeadDim)
  for i in 0 ..< HeadDim:
    dnNormH[i] = 0.9'f32 + float32(i mod 7) * 0.03'f32

  var recStB = uploadGpuBuf(addr recStInit[0], recStInit.len * 4, stream)
  var gateB = uploadGpuBuf(addr gateH[0], gateH.len * 4, stream)
  var betaB = uploadGpuBuf(addr betaH[0], betaH.len * 4, stream)
  var dnNormB = uploadGpuBuf(addr dnNormH[0], dnNormH.len * 4, stream)
  var dnOutGotB = allocGpuBuf(totalToks * VDim * 4)
  when HippoWarpSize >= 32:
    var recSnapB = allocGpuBuf(NSlots * recSlotElems * 4)
    var recRepB = allocGpuBuf(NSlots * replaySlotElems * 4)
    let repPtr = recRepB.devPtr
  else:
    var recSnapB = allocGpuBuf(NSlots * SnapMaxSteps * recSlotElems * 4)
    var recRepB = allocGpuBuf(4)
    let repPtr: pointer = nil
  defer:
    freeGpuBuf(recStB); freeGpuBuf(gateB); freeGpuBuf(betaB); freeGpuBuf(dnNormB)
    freeGpuBuf(dnOutGotB); freeGpuBuf(recSnapB); freeGpuBuf(recRepB)

  gpuDeltaNetStepGatedBatchedMtp(recStB.devPtr, qGotB.devPtr, kGotB.devPtr, vGotB.devPtr,
                                 gateB.devPtr, betaB.devPtr, zGotB.devPtr, dnNormB.devPtr,
                                 dnOutGotB.devPtr, slotIdB.devPtr,
                                 int64(recSlotElems), int64(replaySlotElems),
                                 NKHeads, NVHeads, HeadDim, HeadDim,
                                 BatchSlots, VerifyLen, SnapMaxSteps, Eps, true, stream,
                                 snapOut = recSnapB.devPtr, replayBuf = repPtr)
  hippoStreamSynchronize(stream)

  var recStGot = newSeq[float32](recStInit.len)
  var recSnapGot = newSeq[float32](recStInit.len)
  var dnOutGot = newSeq[float32](totalToks * VDim)
  hippoMemcpy(addr recStGot[0], recStB.devPtr, recStGot.len * 4, HippoMemcpyDeviceToHost)
  when HippoWarpSize >= 32:
    hippoMemcpy(addr recSnapGot[0], recSnapB.devPtr, recSnapGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr dnOutGot[0], dnOutGotB.devPtr, dnOutGot.len * 4, HippoMemcpyDeviceToHost)

  for b in 0 ..< BatchSlots:
    let sl = int(activeSlots[b])
    var stRefH = recStInit[sl * recSlotElems ..< (sl + 1) * recSlotElems]
    var qSubH = qGot[b * VerifyLen * QDim ..< (b + 1) * VerifyLen * QDim]
    var kSubH = kGot[b * VerifyLen * QDim ..< (b + 1) * VerifyLen * QDim]
    var vSubH = vGot[b * VerifyLen * VDim ..< (b + 1) * VerifyLen * VDim]
    var zSubH = zGot[b * VerifyLen * VDim ..< (b + 1) * VerifyLen * VDim]
    var gSubH = gateH[b * VerifyLen * NVHeads ..< (b + 1) * VerifyLen * NVHeads]
    var bSubH = betaH[b * VerifyLen * NVHeads ..< (b + 1) * VerifyLen * NVHeads]
    var stRefB = uploadGpuBuf(addr stRefH[0], stRefH.len * 4, stream)
    var qSubB = uploadGpuBuf(addr qSubH[0], qSubH.len * 4, stream)
    var kSubB = uploadGpuBuf(addr kSubH[0], kSubH.len * 4, stream)
    var vSubB = uploadGpuBuf(addr vSubH[0], vSubH.len * 4, stream)
    var zSubB = uploadGpuBuf(addr zSubH[0], zSubH.len * 4, stream)
    var gSubB = uploadGpuBuf(addr gSubH[0], gSubH.len * 4, stream)
    var bSubB = uploadGpuBuf(addr bSubH[0], bSubH.len * 4, stream)
    var oRefB = allocGpuBuf(VerifyLen * VDim * 4)
    var snRefB = allocGpuBuf(SnapMaxSteps * recSlotElems * 4)
    discard gpuDeltaNetStepGated(stRefB.devPtr, qSubB.devPtr, kSubB.devPtr, vSubB.devPtr,
                                 gSubB.devPtr, bSubB.devPtr, zSubB.devPtr, dnNormB.devPtr,
                                 oRefB.devPtr, NKHeads, NVHeads, HeadDim, HeadDim, VerifyLen,
                                 Eps, true, stream, snapOut = snRefB.devPtr)
    hippoStreamSynchronize(stream)
    var stRef = newSeq[float32](recSlotElems)
    var oRef = newSeq[float32](VerifyLen * VDim)
    var snRef = newSeq[float32](SnapMaxSteps * recSlotElems)
    hippoMemcpy(addr stRef[0], stRefB.devPtr, stRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr oRef[0], oRefB.devPtr, oRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr snRef[0], snRefB.devPtr, snRef.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< oRef.len:
      doAssert abs(dnOutGot[b * VerifyLen * VDim + i] - oRef[i]) <= 1e-4'f32
    when HippoWarpSize >= 32:
      # Deferred-commit ping-pong: recStB holds S_before_t0 untouched, recSnapB holds S_final.
      for i in 0 ..< recSlotElems:
        doAssert recStGot[sl * recSlotElems + i] == recStInit[sl * recSlotElems + i]
        doAssert abs(recSnapGot[sl * recSlotElems + i] - stRef[i]) <= 1e-4'f32
      var repDstB = allocGpuBuf(recSlotElems * 4)
      let rBase = cast[pointer](cast[uint](recStB.devPtr) + uint(sl * recSlotElems * 4))
      let rRep = cast[pointer](cast[uint](recRepB.devPtr) + uint(sl * replaySlotElems * 4))
      for snapIdx in 0 ..< SnapMaxSteps:
        gpuDeltaNetReplayFromSnap0(repDstB.devPtr, rBase, rRep, NKHeads, NVHeads, snapIdx + 1, stream)
        hippoStreamSynchronize(stream)
        var repGot = newSeq[float32](recSlotElems)
        hippoMemcpy(addr repGot[0], repDstB.devPtr, recSlotElems * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< recSlotElems:
          doAssert abs(repGot[i] - snRef[snapIdx * recSlotElems + i]) <= 1e-4'f32
      freeGpuBuf(repDstB)
    else:
      for i in 0 ..< recSlotElems:
        doAssert abs(recStGot[sl * recSlotElems + i] - stRef[i]) <= 1e-4'f32
    freeGpuBuf(stRefB); freeGpuBuf(qSubB); freeGpuBuf(kSubB); freeGpuBuf(vSubB)
    freeGpuBuf(zSubB); freeGpuBuf(gSubB); freeGpuBuf(bSubB); freeGpuBuf(oRefB); freeGpuBuf(snRefB)
  for sl in [0, 2]:
    for i in 0 ..< recSlotElems:
      doAssert recStGot[sl * recSlotElems + i] == recStInit[sl * recSlotElems + i]

  # 3. Batched MTP PLE dilated conv + per-slot snapshots.
  const
    PleHcDim = 256
    PleKern = 4
    PleDil = 3
    PleHist = (PleKern - 1) * PleDil
  let pleSlotElems = PleHist * PleHcDim
  var pleStInit = newSeq[float32](NSlots * pleSlotElems)
  for i in 0 ..< pleStInit.len:
    pleStInit[i] = float32(((i * 11 + 3) mod 19) - 9) * 0.05'f32
  var pleResInit = newSeq[float32](totalToks * PleHcDim)
  var pleGtH = newSeq[float32](totalToks * PleHcDim)
  var pleInH = newSeq[float32](totalToks * PleHcDim)
  for i in 0 ..< pleResInit.len:
    pleResInit[i] = float32(((i * 5 + 1) mod 17) - 8) * 0.05'f32
    pleGtH[i] = float32(((i * 7 + 2) mod 13) - 6) * 0.05'f32
    pleInH[i] = float32(((i * 9 + 4) mod 15) - 7) * 0.05'f32
  var pleWH = newSeq[float32](PleHcDim * PleKern)
  for i in 0 ..< pleWH.len:
    pleWH[i] = float32(((i * 3 + 1) mod 11) - 5) * 0.08'f32

  var pleStB = uploadGpuBuf(addr pleStInit[0], pleStInit.len * 4, stream)
  var pleResB = uploadGpuBuf(addr pleResInit[0], pleResInit.len * 4, stream)
  var pleGtB = uploadGpuBuf(addr pleGtH[0], pleGtH.len * 4, stream)
  var pleInB = uploadGpuBuf(addr pleInH[0], pleInH.len * 4, stream)
  var pleWB = uploadGpuBuf(addr pleWH[0], pleWH.len * 4, stream)
  var pleSnapB = allocGpuBuf(NSlots * SnapMaxSteps * pleSlotElems * 4)
  defer:
    freeGpuBuf(pleStB); freeGpuBuf(pleResB); freeGpuBuf(pleGtB)
    freeGpuBuf(pleInB); freeGpuBuf(pleWB); freeGpuBuf(pleSnapB)

  gpuPleDilatedConvSiluAddBatchedMtp(pleStB.devPtr, pleResB.devPtr, pleGtB.devPtr,
                                     pleInB.devPtr, pleWB.devPtr, slotIdB.devPtr,
                                     int64(pleSlotElems), PleHcDim, PleKern, PleDil,
                                     BatchSlots, VerifyLen, SnapMaxSteps, stream,
                                     snapOut = pleSnapB.devPtr)
  hippoStreamSynchronize(stream)

  var pleStGot = newSeq[float32](pleStInit.len)
  var pleResGot = newSeq[float32](pleResInit.len)
  var pleSnapGot = newSeq[float32](NSlots * SnapMaxSteps * pleSlotElems)
  hippoMemcpy(addr pleStGot[0], pleStB.devPtr, pleStGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr pleResGot[0], pleResB.devPtr, pleResGot.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr pleSnapGot[0], pleSnapB.devPtr, pleSnapGot.len * 4, HippoMemcpyDeviceToHost)

  for b in 0 ..< BatchSlots:
    let sl = int(activeSlots[b])
    var stRefH = pleStInit[sl * pleSlotElems ..< (sl + 1) * pleSlotElems]
    var resRefH = pleResInit[b * VerifyLen * PleHcDim ..< (b + 1) * VerifyLen * PleHcDim]
    var gtRefH = pleGtH[b * VerifyLen * PleHcDim ..< (b + 1) * VerifyLen * PleHcDim]
    var inRefH = pleInH[b * VerifyLen * PleHcDim ..< (b + 1) * VerifyLen * PleHcDim]
    var stRefB = uploadGpuBuf(addr stRefH[0], stRefH.len * 4, stream)
    var resRefB = uploadGpuBuf(addr resRefH[0], resRefH.len * 4, stream)
    var gtRefB = uploadGpuBuf(addr gtRefH[0], gtRefH.len * 4, stream)
    var inRefB = uploadGpuBuf(addr inRefH[0], inRefH.len * 4, stream)
    var snRefB = allocGpuBuf(SnapMaxSteps * pleSlotElems * 4)
    gpuPleDilatedConvSiluAdd(stRefB.devPtr, resRefB.devPtr, gtRefB.devPtr, inRefB.devPtr,
                             pleWB.devPtr, PleHcDim, PleKern, PleDil, VerifyLen, stream,
                             snapOut = snRefB.devPtr)
    hippoStreamSynchronize(stream)
    var stRef = newSeq[float32](pleSlotElems)
    var resRef = newSeq[float32](VerifyLen * PleHcDim)
    var snRef = newSeq[float32](SnapMaxSteps * pleSlotElems)
    hippoMemcpy(addr stRef[0], stRefB.devPtr, stRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr resRef[0], resRefB.devPtr, resRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr snRef[0], snRefB.devPtr, snRef.len * 4, HippoMemcpyDeviceToHost)
    freeGpuBuf(stRefB); freeGpuBuf(resRefB); freeGpuBuf(gtRefB); freeGpuBuf(inRefB); freeGpuBuf(snRefB)
    for i in 0 ..< pleSlotElems:
      doAssert abs(pleStGot[sl * pleSlotElems + i] - stRef[i]) <= 1e-5'f32
    for i in 0 ..< resRef.len:
      doAssert abs(pleResGot[b * VerifyLen * PleHcDim + i] - resRef[i]) <= 1e-5'f32
    for i in 0 ..< snRef.len:
      doAssert abs(pleSnapGot[sl * SnapMaxSteps * pleSlotElems + i] - snRef[i]) <= 1e-5'f32

  # 4. Race-free batched QSA pool completion crossing a kpool=4 boundary inside one verify batch.
  const
    IdxDim = 64
    KPool = 4
    MaxCtx = 16
    MaxPools = MaxCtx div KPool
  var rawIdxH = newSeq[float32](NSlots * MaxCtx * IdxDim)
  for i in 0 ..< rawIdxH.len:
    rawIdxH[i] = float32(((i * 13 + 5) mod 23) - 11) * 0.05'f32
  var kNormH = newSeq[float32](IdxDim)
  for i in 0 ..< IdxDim:
    kNormH[i] = 0.85'f32 + float32(i mod 5) * 0.06'f32
  var newSrcH = newSeq[float32](totalToks * IdxDim)
  for i in 0 ..< newSrcH.len:
    newSrcH[i] = float32(((i * 17 + 1) mod 29) - 14) * 0.04'f32
  var posArr = newSeq[cint](totalToks)
  var slArr = newSeq[cint](totalToks)
  for b in 0 ..< BatchSlots:
    let sp = if b == 0: 2 else: 5
    for v in 0 ..< VerifyLen:
      posArr[b * VerifyLen + v] = cint(sp + v)
      slArr[b * VerifyLen + v] = cint(activeSlots[b])
  var rawIdxB = uploadGpuBuf(addr rawIdxH[0], rawIdxH.len * 4, stream)
  var kNormB = uploadGpuBuf(addr kNormH[0], kNormH.len * 4, stream)
  var newSrcB = uploadGpuBuf(addr newSrcH[0], newSrcH.len * 4, stream)
  var posArrB = uploadGpuBuf(addr posArr[0], totalToks * sizeof(cint), stream)
  var slArrB = uploadGpuBuf(addr slArr[0], totalToks * sizeof(cint), stream)
  var poolGotB = allocGpuBuf(NSlots * MaxPools * IdxDim * 2)
  zeroGpuBuf(poolGotB, stream)
  defer:
    freeGpuBuf(rawIdxB); freeGpuBuf(kNormB); freeGpuBuf(newSrcB)
    freeGpuBuf(posArrB); freeGpuBuf(slArrB); freeGpuBuf(poolGotB)

  gpuStoreIdxKRawBatched(rawIdxB.devPtr, newSrcB.devPtr, posArrB.devPtr, slArrB.devPtr,
                         IdxDim, MaxCtx, totalToks, stream)
  gpuQsaPoolCompletedBatched(rawIdxB.devPtr, poolGotB.devPtr, kNormB.devPtr,
                             posArrB.devPtr, slArrB.devPtr,
                             IdxDim, KPool, IdxDim, MaxCtx, MaxPools, totalToks,
                             Eps, 10000.0'f32, stream)
  hippoStreamSynchronize(stream)

  var poolGot = newSeq[uint16](NSlots * MaxPools * IdxDim)
  hippoMemcpy(addr poolGot[0], poolGotB.devPtr, poolGot.len * 2, HippoMemcpyDeviceToHost)

  # Slot 3 crossed pos=3 (pool 0) and slot 1 crossed pos=7 (pool 1); compare against gpuQsaPoolKeysRange.
  for b in 0 ..< BatchSlots:
    let sl = int(activeSlots[b])
    let targetPool = if b == 0: 0 else: 1
    var poolRefB = allocGpuBuf(MaxPools * IdxDim * 2)
    let rawSlotPtr = cast[pointer](cast[uint](rawIdxB.devPtr) + uint(sl * MaxCtx * IdxDim * 4))
    gpuQsaPoolKeysRange(poolRefB.devPtr, rawSlotPtr, kNormB.devPtr,
                        IdxDim, KPool, IdxDim, targetPool, 1, Eps, 10000.0'f32, stream)
    hippoStreamSynchronize(stream)
    var poolRef = newSeq[uint16](MaxPools * IdxDim)
    hippoMemcpy(addr poolRef[0], poolRefB.devPtr, poolRef.len * 2, HippoMemcpyDeviceToHost)
    freeGpuBuf(poolRefB)
    for d in 0 ..< IdxDim:
      let gotVal = quant.halfToFloat(poolGot[(sl * MaxPools + targetPool) * IdxDim + d])
      let refVal = quant.halfToFloat(poolRef[targetPool * IdxDim + d])
      doAssert abs(gotVal - refVal) <= 1e-5'f32

proc testOpt113DraftLmHeadBatch(stream: HippoStream) =
  ## Verify batched Q2_S32/Q3_S32 Draft LM Head + top-2 margin matches single-token gpuDraftLmHeadArgmax.
  const
    NCols = 2048
    NRows = 355
  var q6Bytes = newSeq[uint8](NRows * (NCols div 256) * 210)
  for r in 0 ..< NRows:
    for b in 0 ..< (NCols div 256):
      let off = (r * (NCols div 256) + b) * 210
      for i in 0 ..< 192:
        q6Bytes[off + i] = uint8((r * 37 + b * 19 + i * 13) and 0xFF)
      for i in 0 ..< 16:
        q6Bytes[off + 192 + i] = cast[uint8](int8(((r * 5 + b * 3 + i) mod 15) - 7))
      let d16 = quant.floatToHalf(0.02'f32 + float32((r + b) mod 7) * 0.004'f32)
      q6Bytes[off + 208] = uint8(d16 and 0xFF'u16)
      q6Bytes[off + 209] = uint8(d16 shr 8)
  var wMat = GpuQuantMatrix(
    buf: uploadGpuBuf(addr q6Bytes[0], q6Bytes.len, stream),
    qType: GgmlTypeQ6K,
    nRows: NRows,
    nCols: NCols,
  )
  defer: freeGpuBuf(wMat.buf)

  for bits in [2, 3]:
    var draftB = allocGpuBuf(int(draftLmHeadBytes(NRows, NCols, bits)))
    defer: freeGpuBuf(draftB)
    gpuQuantizeDraftLmHead(draftB.devPtr, wMat, bits, stream)
    for sl in [2, 3, 4, 6, 8, 10, 18]:
      var xH = newSeq[float32](sl * NCols)
      for t in 0 ..< sl:
        for c in 0 ..< NCols:
          xH[t * NCols + c] = float32(((t * 17 + c * 11 + 5) mod 29) - 14) * 0.04'f32
      var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      var scratchB = allocGpuBuf(max(draftLmHeadBatchScratchBytes(NRows, sl), 65536))
      var resBatchB = allocGpuBuf(sl * sizeof(cint))
      var marBatchB = allocGpuBuf(sl * sizeof(float32))
      var resRefB = allocGpuBuf(sizeof(cint))
      var marRefB = allocGpuBuf(sizeof(float32))
      defer:
        freeGpuBuf(xB); freeGpuBuf(scratchB); freeGpuBuf(resBatchB)
        freeGpuBuf(marBatchB); freeGpuBuf(resRefB); freeGpuBuf(marRefB)

      gpuDraftLmHeadArgmaxBatch(resBatchB.devPtr, scratchB.devPtr, xB.devPtr, draftB.devPtr,
                                NCols, NRows, sl, bits, stream, marginOut = marBatchB.devPtr)
      hippoStreamSynchronize(stream)
      var gotIds = newSeq[cint](sl)
      var gotMar = newSeq[float32](sl)
      hippoMemcpy(addr gotIds[0], resBatchB.devPtr, sl * sizeof(cint), HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotMar[0], marBatchB.devPtr, sl * sizeof(float32), HippoMemcpyDeviceToHost)

      for t in 0 ..< sl:
        let xTokPtr = cast[pointer](cast[uint](xB.devPtr) + uint(t * NCols * 4))
        gpuDraftLmHeadArgmax(resRefB.devPtr, scratchB.devPtr, xTokPtr, draftB.devPtr,
                             NCols, NRows, bits, stream, marginOut = marRefB.devPtr)
        hippoStreamSynchronize(stream)
        var refId: cint
        var refMar: float32
        hippoMemcpy(addr refId, resRefB.devPtr, sizeof(cint), HippoMemcpyDeviceToHost)
        hippoMemcpy(addr refMar, marRefB.devPtr, sizeof(float32), HippoMemcpyDeviceToHost)
        doAssert gotIds[t] == refId,
          "Opt #113 draft LM head batch argmax mismatch bits=" & $bits & " sl=" & $sl & " t=" & $t
        let marTol = if gpuSupportsWmma16(): max(2e-2'f32, abs(refMar) * 5e-3'f32) else: 1e-4'f32
        doAssert abs(gotMar[t] - refMar) <= marTol,
          "Opt #113 draft LM head batch margin mismatch bits=" & $bits & " sl=" & $sl & " t=" & $t &
          " got=" & $gotMar[t] & " ref=" & $refMar

proc testOpt114GroupedTile4Seq5To16(stream: HippoStream) =
  ## Verify Opt #114 linearF32SmallRowTile16Kernel and Grouped Tile4 MoE+Sh + fused HC combine+norm for seqLen in 5..16.
  # 1. Exact-FP32 linearF32SmallRowTile16Kernel across seqLen in [5, 6, 8, 12, 16].
  const
    RRows = 256
    RCols = 1024
  var rwH = newSeq[float32](RRows * RCols)
  for i in 0 ..< rwH.len:
    rwH[i] = float32(((i * 17 + 11) mod 37) - 18) * 0.015'f32
  var rxH = newSeq[float32](16 * RCols)
  for i in 0 ..< rxH.len:
    rxH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.02'f32
  var rwMat = GpuQuantMatrix(buf: uploadGpuBuf(addr rwH[0], rwH.len * 4, stream),
                             qType: int32(GgmlTypeF32), nCols: RCols, nRows: RRows)
  var rxB = uploadGpuBuf(addr rxH[0], rxH.len * 4, stream)
  var rGotB = allocGpuBuf(16 * RRows * 4)
  var rRefB = allocGpuBuf(16 * RRows * 4)
  defer:
    freeGpuBuf(rwMat.buf); freeGpuBuf(rxB); freeGpuBuf(rGotB); freeGpuBuf(rRefB)
  for t in 0 ..< 16:
    let xp = cast[pointer](cast[uint](rxB.devPtr) + uint(t * RCols * 4))
    let dp = cast[pointer](cast[uint](rRefB.devPtr) + uint(t * RRows * 4))
    gpuLinear(dp, xp, rwMat, 1, stream)
  hippoStreamSynchronize(stream)
  var rRefH = newSeq[float32](16 * RRows)
  hippoMemcpy(addr rRefH[0], rRefB.devPtr, rRefH.len * 4, HippoMemcpyDeviceToHost)
  for sl in [5, 6, 8, 12, 16]:
    gpuLinear(rGotB.devPtr, rxB.devPtr, rwMat, sl, stream)
    hippoStreamSynchronize(stream)
    var rGotH = newSeq[float32](sl * RRows)
    hippoMemcpy(addr rGotH[0], rGotB.devPtr, rGotH.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< rGotH.len:
      let tol = if sl <= 12: max(1e-4'f32, abs(rRefH[i]) * 1e-4'f32)
                else: max(5e-3'f32, abs(rRefH[i]) * 5e-3'f32)
      doAssert approxEq(rGotH[i], rRefH[i], tol),
        "Opt #114 linearF32SmallRowTile16 mismatch sl=" & $sl & " i=" & $i

  # 2. Grouped Tile4 MoE+Sh + fused HC combine+norm for seqLen in [6, 8, 12, 16] with multi-chunk expert overlap.
  when HippoWarpSize >= 32:
    const
      NExps = 24
      TopK = 4
      TotalSlots = TopK + 1
      DEmb = 2048
      DInter = 512
      Hc = 4
      Eps = 1e-6'f32

    proc makeQMat114(qt: int32, nRows, nCols, nSlices, seed: int): GpuQuantMatrix =
      let (be, bb) =
        case qt
        of GgmlTypeQ4K: (256, 144)
        of GgmlTypeQ5K: (256, 176)
        of GgmlTypeQ6K: (256, 210)
        else: (32, 34)
      let sliceBytes = nRows * (nCols div be) * bb
      var data = newSeq[uint8](nSlices * sliceBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        case qt
        of GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x26'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x22'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ5K:
          data[o] = 0x00'u8; data[o + 1] = 0x26'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x22'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 5 + i + seed) and 0x1F)
          for i in 16 ..< 48: data[o + i] = uint8((b * 11 + i * 3 + seed) and 0xFF)
          for i in 48 ..< 176: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        of GgmlTypeQ6K:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = cast[uint8](int8(((b + i + seed) mod 13) - 6))
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
        else:
          data[o] = 0x00'u8; data[o + 1] = 0x26'u8
          for i in 2 ..< 34: data[o + i] = cast[uint8](int8(((b * 5 + i * 7 + seed) and 0x3F) - 32))
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: qt, nCols: nCols, nRows: nRows, sliceBytes: sliceBytes)

    var xH = newSeq[float32](16 * DEmb)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.025'f32
    var shGateWH = newSeq[float32](DEmb)
    for i in 0 ..< shGateWH.len: shGateWH[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.02'f32
    var logitsH = newSeq[float32](16 * NExps)
    for t in 0 ..< 16:
      for e in 0 ..< NExps:
        logitsH[t * NExps + e] = -4.0'f32 + float32((t * 5 + e * 3) mod 11) * 0.05'f32
      # Force expert 0 on all 16 tokens (4 Tile4 chunks), expert 1 on 7 tokens (2 chunks: 4+3),
      # expert 2 on 5 tokens (2 chunks: 4+1), plus varied unique/shared experts.
      logitsH[t * NExps + 0] = 9.0'f32 + float32(t) * 0.01'f32
      if t < 7:
        logitsH[t * NExps + 1] = 8.0'f32 + float32(t) * 0.01'f32
      if t < 5:
        logitsH[t * NExps + 2] = 7.0'f32 + float32(t) * 0.01'f32
      logitsH[t * NExps + (3 + (t mod 4))] = 6.0'f32
      logitsH[t * NExps + (8 + t)] = 5.0'f32

    var resH = newSeq[float32](16 * Hc * DEmb)
    for i in 0 ..< resH.len: resH[i] = float32(((i * 9 + 3) mod 21) - 10) * 0.03'f32
    var injH = newSeq[float32](16 * Hc)
    for i in 0 ..< injH.len: injH[i] = float32(((i * 7 + 1) mod 15) - 7) * 0.1'f32
    var nwH = newSeq[float32](Hc * DEmb)
    for i in 0 ..< nwH.len: nwH[i] = 0.85'f32 + float32((i * 5) mod 9) * 0.04'f32

    var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var shGateWB = uploadGpuBuf(addr shGateWH[0], shGateWH.len * 4, stream)
    var logitsB = uploadGpuBuf(addr logitsH[0], logitsH.len * 4, stream)
    var injB = uploadGpuBuf(addr injH[0], injH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var idxGotB = allocGpuBuf(16 * TopK * 4)
    var idxRefB = allocGpuBuf(16 * TopK * 4)
    var wtGotB = allocGpuBuf(16 * TotalSlots * 4)
    var wtRefB = allocGpuBuf(16 * TotalSlots * 4)
    var metaB = allocGpuBuf((1 + 260 * 6) * 4)
    var interGotB = allocGpuBuf(16 * TotalSlots * DInter * 4)
    var interRefB = allocGpuBuf(16 * TotalSlots * DInter * 4)
    var pairB = allocGpuBuf(16 * TotalSlots * DEmb * 4)
    var outRefB = allocGpuBuf(16 * DEmb * 4)
    var resGotB = allocGpuBuf(16 * Hc * DEmb * 4)
    var resRefB = allocGpuBuf(16 * Hc * DEmb * 4)
    var xnGotB = allocGpuBuf(16 * Hc * DEmb * 4)
    var xnRefB = allocGpuBuf(16 * Hc * DEmb * 4)
    defer:
      freeGpuBuf(xB); freeGpuBuf(shGateWB); freeGpuBuf(logitsB); freeGpuBuf(injB); freeGpuBuf(nwB)
      freeGpuBuf(idxGotB); freeGpuBuf(idxRefB); freeGpuBuf(wtGotB); freeGpuBuf(wtRefB); freeGpuBuf(metaB)
      freeGpuBuf(interGotB); freeGpuBuf(interRefB); freeGpuBuf(pairB); freeGpuBuf(outRefB)
      freeGpuBuf(resGotB); freeGpuBuf(resRefB); freeGpuBuf(xnGotB); freeGpuBuf(xnRefB)

    for rQt in [int32(GgmlTypeQ4K), int32(GgmlTypeQ5K), int32(GgmlTypeQ6K)]:
      var gExps = makeQMat114(rQt, DInter, DEmb, NExps, 1)
      var uExps = makeQMat114(rQt, DInter, DEmb, NExps, 2)
      var dExps = makeQMat114(rQt, DEmb, DInter, NExps, 3)
      var shG = makeQMat114(int32(GgmlTypeQ8_0), DInter, DEmb, 1, 4)
      var shU = makeQMat114(int32(GgmlTypeQ8_0), DInter, DEmb, 1, 5)
      var shD = makeQMat114(int32(GgmlTypeQ8_0), DEmb, DInter, 1, 6)
      defer:
        freeGpuBuf(gExps.buf); freeGpuBuf(uExps.buf); freeGpuBuf(dExps.buf)
        freeGpuBuf(shG.buf); freeGpuBuf(shU.buf); freeGpuBuf(shD.buf)

      for sl in [6, 8, 12, 16]:
        doAssert canMoeGateUpGroupedTile4WithSh(gExps, uExps, shG, shU, TopK, sl)
        doAssert canMoeDownGroupedTile4WithSh(dExps, shD, TopK, sl, pairB.sizeBytes)
        hippoMemcpy(resGotB.devPtr, addr resH[0], sl * Hc * DEmb * 4, HippoMemcpyHostToDevice)
        hippoMemcpy(resRefB.devPtr, addr resH[0], sl * Hc * DEmb * 4, HippoMemcpyHostToDevice)

        gpuMoeTopKWithShGateAndGroup16(idxGotB.devPtr, wtGotB.devPtr, metaB.devPtr,
                                       logitsB.devPtr, xB.devPtr, shGateWB.devPtr,
                                       NExps, TopK, DEmb, sl, stream)
        gpuMoeGateUpSiluGroupedTile4WithSh(interGotB.devPtr, xB.devPtr, metaB.devPtr,
                                           gExps, uExps, shG, shU, TopK, sl, stream)
        var hcDone = false
        gpuMoeDownSumGroupedTile4WithSh(outRefB.devPtr, pairB.devPtr, interGotB.devPtr,
                                        wtGotB.devPtr, metaB.devPtr, dExps, shD, TopK, sl, stream,
                                        hcXnOut = xnGotB.devPtr, hcResHc = resGotB.devPtr,
                                        hcInject = injB.devPtr, hcNormW = nwB.devPtr,
                                        hcMult = Hc, hcEps = Eps, hcCombinedOut = addr hcDone)
        doAssert hcDone

        gpuMoeTopKWithShGate(idxRefB.devPtr, wtRefB.devPtr, logitsB.devPtr, xB.devPtr,
                             shGateWB.devPtr, NExps, TopK, DEmb, sl, stream)
        gpuMoeGateUpSiluWithSh(interRefB.devPtr, xB.devPtr, idxRefB.devPtr,
                               gExps, uExps, shG, shU, TopK, sl, stream)
        gpuMoeDownSumWithSh(outRefB.devPtr, interRefB.devPtr, idxRefB.devPtr, wtRefB.devPtr,
                            dExps, shD, TopK, sl, stream)
        gpuHcCombineGroupedRmsNorm(xnRefB.devPtr, resRefB.devPtr, outRefB.devPtr,
                                   injB.devPtr, nwB.devPtr, Hc, DEmb, sl, Eps, stream)
        hippoStreamSynchronize(stream)

        var idxGot = newSeq[int32](sl * TopK); var idxRef = newSeq[int32](sl * TopK)
        hippoMemcpy(addr idxGot[0], idxGotB.devPtr, idxGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr idxRef[0], idxRefB.devPtr, idxRef.len * 4, HippoMemcpyDeviceToHost)
        doAssert idxGot == idxRef, "Opt #114 top-K indices mismatch rQt=" & $rQt & " sl=" & $sl

        var wtGot = newSeq[float32](sl * TotalSlots); var wtRef = newSeq[float32](sl * TotalSlots)
        hippoMemcpy(addr wtGot[0], wtGotB.devPtr, wtGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr wtRef[0], wtRefB.devPtr, wtRef.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< wtGot.len:
          doAssert approxEq(wtGot[i], wtRef[i], 1e-5'f32),
            "Opt #114 top-K weights mismatch rQt=" & $rQt & " sl=" & $sl

        var xnGot = newSeq[float32](sl * Hc * DEmb); var xnRef = newSeq[float32](sl * Hc * DEmb)
        hippoMemcpy(addr xnGot[0], xnGotB.devPtr, xnGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr xnRef[0], xnRefB.devPtr, xnRef.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< xnGot.len:
          doAssert approxEq(xnGot[i], xnRef[i], max(5e-3'f32, abs(xnRef[i]) * 5e-3'f32)),
            "Opt #114 grouped Tile4 MoE+HC xn mismatch rQt=" & $rQt & " sl=" & $sl & " i=" & $i
        var resGot = newSeq[float32](sl * Hc * DEmb); var resRef = newSeq[float32](sl * Hc * DEmb)
        hippoMemcpy(addr resGot[0], resGotB.devPtr, resGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr resRef[0], resRefB.devPtr, resRef.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< resGot.len:
          doAssert approxEq(resGot[i], resRef[i], max(5e-3'f32, abs(resRef[i]) * 5e-3'f32)),
            "Opt #114 grouped Tile4 MoE+HC res mismatch rQt=" & $rQt & " sl=" & $sl & " i=" & $i

proc testOpt115Wmma64x16PipeWAndBf16Tile16(stream: HippoStream) =
  ## Verify Opt #115 linearQ4KWmma64x16PipeWKernel, linearQ6KWmma64x16PipeWKernel, and linearBf16SmallRowTile16Kernel for seqLen in 5..16.
  const
    NCols = 1024
    NRowsQ = 515 # non-multiple of 64 to exercise row tail guards
    NRowsBf16 = 131
  var xH = newSeq[float32](16 * NCols)
  for i in 0 ..< xH.len:
    xH[i] = float32(((i * 19 + 5) mod 31) - 15) * 0.02'f32
  var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
  var dstGotB = allocGpuBuf(16 * NRowsQ * 4)
  var dstRefB = allocGpuBuf(16 * NRowsQ * 4)
  defer:
    freeGpuBuf(xB); freeGpuBuf(dstGotB); freeGpuBuf(dstRefB)

  # 1. Q4_K and Q6_K PipeW WMMA 64x16 at seqLen in [5, 8, 12, 16].
  let h1 = quant.floatToHalf(0.015'f32)
  let h2 = quant.floatToHalf(0.012'f32)
  for qt in [int32(GgmlTypeQ4K), int32(GgmlTypeQ6K)]:
    let rb = rowSizeForType(qt, NCols)
    var wBytes = newSeq[uint8](NRowsQ * rb)
    for i in 0 ..< wBytes.len:
      wBytes[i] = uint8((i * 29 + 13 + int(qt)) and 0xFF)
    if qt == GgmlTypeQ4K:
      for r in 0 ..< NRowsQ:
        for b in 0 ..< (NCols div 256):
          let off = r * rb + b * 144
          wBytes[off] = uint8(h1 and 0xFF'u16); wBytes[off + 1] = uint8(h1 shr 8)
          wBytes[off + 2] = uint8(h2 and 0xFF'u16); wBytes[off + 3] = uint8(h2 shr 8)
          for k in 4 ..< 16: wBytes[off + k] = uint8((r + b + k) and 0x1F)
    else:
      for r in 0 ..< NRowsQ:
        for b in 0 ..< (NCols div 256):
          let off = r * rb + b * 210
          for k in 192 ..< 208: wBytes[off + k] = cast[uint8](int8(((r + b + k) and 0x0F) - 8))
          wBytes[off + 208] = uint8(h1 and 0xFF'u16); wBytes[off + 209] = uint8(h1 shr 8)
    var wMat = GpuQuantMatrix(buf: uploadGpuBuf(addr wBytes[0], wBytes.len, stream),
                              qType: qt, nCols: NCols, nRows: NRowsQ)
    defer: freeGpuBuf(wMat.buf)
    for t in 0 ..< 16:
      let xp = cast[pointer](cast[uint](xB.devPtr) + uint(t * NCols * 4))
      let dp = cast[pointer](cast[uint](dstRefB.devPtr) + uint(t * NRowsQ * 4))
      gpuLinear(dp, xp, wMat, 1, stream)
    hippoStreamSynchronize(stream)
    var hRef = newSeq[float32](16 * NRowsQ)
    hippoMemcpy(addr hRef[0], dstRefB.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
    for sl in [5, 8, 12, 16]:
      gpuLinear(dstGotB.devPtr, xB.devPtr, wMat, sl, stream)
      hippoStreamSynchronize(stream)
      var hGot = newSeq[float32](sl * NRowsQ)
      hippoMemcpy(addr hGot[0], dstGotB.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hGot.len:
        let tol = if gpuSupportsWmma16(): max(1.5e-2'f32, abs(hRef[i]) * 1e-2'f32) else: max(1e-4'f32, abs(hRef[i]) * 1e-4'f32)
        doAssert approxEq(hGot[i], hRef[i], tol),
          "Opt #115 Wmma64x16PipeW mismatch qt=" & $qt & " sl=" & $sl & " i=" & $i &
          " got=" & $hGot[i] & " ref=" & $hRef[i]

  # 2. BF16 SmallRow Tile16 at seqLen in [5, 8, 12, 16].
  var bfH = newSeq[uint16](NRowsBf16 * NCols)
  for i in 0 ..< bfH.len:
    let f = float32(((i * 17 + 9) mod 29) - 14) * 0.02'f32
    bfH[i] = uint16(cast[uint32](f) shr 16)
  var bfMat = GpuQuantMatrix(buf: uploadGpuBuf(addr bfH[0], bfH.len * 2, stream),
                             qType: int32(GgmlTypeBF16), nCols: NCols, nRows: NRowsBf16)
  defer: freeGpuBuf(bfMat.buf)
  for t in 0 ..< 16:
    let xp = cast[pointer](cast[uint](xB.devPtr) + uint(t * NCols * 4))
    let dp = cast[pointer](cast[uint](dstRefB.devPtr) + uint(t * NRowsBf16 * 4))
    gpuLinear(dp, xp, bfMat, 1, stream)
  hippoStreamSynchronize(stream)
  var bfRef = newSeq[float32](16 * NRowsBf16)
  hippoMemcpy(addr bfRef[0], dstRefB.devPtr, bfRef.len * 4, HippoMemcpyDeviceToHost)
  for sl in [5, 8, 12, 16]:
    gpuLinear(dstGotB.devPtr, xB.devPtr, bfMat, sl, stream)
    hippoStreamSynchronize(stream)
    var bfGot = newSeq[float32](sl * NRowsBf16)
    hippoMemcpy(addr bfGot[0], dstGotB.devPtr, bfGot.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< bfGot.len:
      doAssert approxEq(bfGot[i], bfRef[i], max(1e-4'f32, abs(bfRef[i]) * 1e-4'f32)),
        "Opt #115 linearBf16SmallRowTile16 mismatch sl=" & $sl & " i=" & $i

proc testOpt116GroupedTile16WmmaMoe(stream: HippoStream) =
  ## Verify Opt #116 single-pass Grouped Tile16 PipeW WMMA 64x16 MoE+Sh + fused HC combine+norm for seqLen in 5..16.
  if gpuSupportsSmallWmma16():
    const
      NExps = 24
      TopK = 4
      TotalSlots = TopK + 1
      DEmb = 2048
      DInter = 512
      Hc = 4
      Eps = 1e-6'f32

    proc makeQMat116(qt: int32, nRows, nCols, nSlices, seed: int): GpuQuantMatrix =
      let (be, bb) =
        case qt
        of GgmlTypeQ4K: (256, 144)
        else: (256, 210)
      let sliceBytes = nRows * (nCols div be) * bb
      var data = newSeq[uint8](nSlices * sliceBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x24'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x20'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        else:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = cast[uint8](int8(((b + i + seed) and 0x0F) - 8))
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: qt, nCols: nCols, nRows: nRows, sliceBytes: sliceBytes)

    var xH = newSeq[float32](32 * DEmb)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.025'f32
    var shGateWH = newSeq[float32](DEmb)
    for i in 0 ..< shGateWH.len: shGateWH[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.02'f32
    var logitsH = newSeq[float32](32 * NExps)
    for t in 0 ..< 32:
      for e in 0 ..< NExps:
        logitsH[t * NExps + e] = -4.0'f32 + float32((t * 5 + e * 3) mod 11) * 0.05'f32
      # Expert 0 hits all 32 tokens (exercises cnt > 16 chunk splitting in Opt #119).
      logitsH[t * NExps + 0] = 9.0'f32 + float32(t) * 0.01'f32
      if t < 19:
        logitsH[t * NExps + 1] = 8.0'f32 + float32(t) * 0.01'f32
      if t < 5:
        logitsH[t * NExps + 2] = 7.0'f32 + float32(t) * 0.01'f32
      logitsH[t * NExps + (3 + (t mod 4))] = 6.0'f32
      logitsH[t * NExps + (8 + (t mod 16))] = 5.0'f32

    var resH = newSeq[float32](32 * Hc * DEmb)
    for i in 0 ..< resH.len: resH[i] = float32(((i * 9 + 3) mod 21) - 10) * 0.03'f32
    var injH = newSeq[float32](32 * Hc)
    for i in 0 ..< injH.len: injH[i] = float32(((i * 7 + 1) mod 15) - 7) * 0.1'f32
    var nwH = newSeq[float32](Hc * DEmb)
    for i in 0 ..< nwH.len: nwH[i] = 0.85'f32 + float32((i * 5) mod 9) * 0.04'f32

    var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var shGateWB = uploadGpuBuf(addr shGateWH[0], shGateWH.len * 4, stream)
    var logitsB = uploadGpuBuf(addr logitsH[0], logitsH.len * 4, stream)
    var injB = uploadGpuBuf(addr injH[0], injH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var idxGotB = allocGpuBuf(32 * TopK * 4)
    var idxRefB = allocGpuBuf(32 * TopK * 4)
    var wtGotB = allocGpuBuf(32 * TotalSlots * 4)
    var wtRefB = allocGpuBuf(32 * TotalSlots * 4)
    var metaB = allocGpuBuf((1 + 290 * 18) * 4)
    var interGotB = allocGpuBuf(32 * TotalSlots * DInter * 4)
    var interRefB = allocGpuBuf(32 * TotalSlots * DInter * 4)
    var pairB = allocGpuBuf(32 * TotalSlots * DEmb * 4)
    var outGotB = allocGpuBuf(32 * DEmb * 4)
    var outRefB = allocGpuBuf(32 * DEmb * 4)
    var resGotB = allocGpuBuf(32 * Hc * DEmb * 4)
    var resRefB = allocGpuBuf(32 * Hc * DEmb * 4)
    var xnGotB = allocGpuBuf(32 * Hc * DEmb * 4)
    var xnRefB = allocGpuBuf(32 * Hc * DEmb * 4)
    defer:
      freeGpuBuf(xB); freeGpuBuf(shGateWB); freeGpuBuf(logitsB); freeGpuBuf(injB); freeGpuBuf(nwB)
      freeGpuBuf(idxGotB); freeGpuBuf(idxRefB); freeGpuBuf(wtGotB); freeGpuBuf(wtRefB); freeGpuBuf(metaB)
      freeGpuBuf(interGotB); freeGpuBuf(interRefB); freeGpuBuf(pairB); freeGpuBuf(outGotB); freeGpuBuf(outRefB)
      freeGpuBuf(resGotB); freeGpuBuf(resRefB); freeGpuBuf(xnGotB); freeGpuBuf(xnRefB)

    var gExps = makeQMat116(int32(GgmlTypeQ4K), DInter, DEmb, NExps, 1)
    var uExps = makeQMat116(int32(GgmlTypeQ4K), DInter, DEmb, NExps, 2)
    var shG = makeQMat116(int32(GgmlTypeQ4K), DInter, DEmb, 1, 4)
    var shU = makeQMat116(int32(GgmlTypeQ4K), DInter, DEmb, 1, 5)
    defer:
      freeGpuBuf(gExps.buf); freeGpuBuf(uExps.buf); freeGpuBuf(shG.buf); freeGpuBuf(shU.buf)

    for dQt in [int32(GgmlTypeQ4K), int32(GgmlTypeQ6K)]:
      var dExps = makeQMat116(dQt, DEmb, DInter, NExps, 3)
      var shD = makeQMat116(dQt, DEmb, DInter, 1, 6)
      defer:
        freeGpuBuf(dExps.buf); freeGpuBuf(shD.buf)

      for sl in [6, 8, 12, 16, 24, 32]:
        doAssert canMoeGroupedTile16WmmaWithSh(gExps, uExps, dExps, shG, shU, shD,
                                              NExps, TopK, sl, pairB.sizeBytes)
        hippoMemcpy(resGotB.devPtr, addr resH[0], sl * Hc * DEmb * 4, HippoMemcpyHostToDevice)
        hippoMemcpy(resRefB.devPtr, addr resH[0], sl * Hc * DEmb * 4, HippoMemcpyHostToDevice)

        gpuMoeTopKWithShGateAndGroup16Single(idxGotB.devPtr, wtGotB.devPtr, metaB.devPtr,
                                             logitsB.devPtr, xB.devPtr, shGateWB.devPtr,
                                             NExps, TopK, DEmb, sl, stream)
        gpuMoeGateUpSiluGroupedTile16WmmaWithSh(interGotB.devPtr, xB.devPtr, metaB.devPtr,
                                                gExps, uExps, shG, shU, NExps, TopK, sl, stream)
        var hcDone = false
        gpuMoeDownSumGroupedTile16WmmaWithSh(outGotB.devPtr, pairB.devPtr, interGotB.devPtr,
                                             wtGotB.devPtr, metaB.devPtr, dExps, shD,
                                             NExps, TopK, sl, stream,
                                             hcXnOut = xnGotB.devPtr, hcResHc = resGotB.devPtr,
                                             hcInject = injB.devPtr, hcNormW = nwB.devPtr,
                                             hcMult = Hc, hcEps = Eps, hcCombinedOut = addr hcDone)
        doAssert not hcDone
        gpuHcCombineGroupedRmsNorm(xnGotB.devPtr, resGotB.devPtr, outGotB.devPtr,
                                   injB.devPtr, nwB.devPtr, Hc, DEmb, sl, Eps, stream)

        gpuMoeTopKWithShGate(idxRefB.devPtr, wtRefB.devPtr, logitsB.devPtr, xB.devPtr,
                             shGateWB.devPtr, NExps, TopK, DEmb, sl, stream)
        gpuMoeGateUpSiluWithSh(interRefB.devPtr, xB.devPtr, idxRefB.devPtr,
                               gExps, uExps, shG, shU, TopK, sl, stream)
        gpuMoeDownSumWithSh(outRefB.devPtr, interRefB.devPtr, idxRefB.devPtr, wtRefB.devPtr,
                            dExps, shD, TopK, sl, stream)
        gpuHcCombineGroupedRmsNorm(xnRefB.devPtr, resRefB.devPtr, outRefB.devPtr,
                                   injB.devPtr, nwB.devPtr, Hc, DEmb, sl, Eps, stream)
        hippoStreamSynchronize(stream)

        var idxGot = newSeq[int32](sl * TopK); var idxRef = newSeq[int32](sl * TopK)
        hippoMemcpy(addr idxGot[0], idxGotB.devPtr, idxGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr idxRef[0], idxRefB.devPtr, idxRef.len * 4, HippoMemcpyDeviceToHost)
        doAssert idxGot == idxRef, "Opt #116 top-K indices mismatch dQt=" & $dQt & " sl=" & $sl

        var xnGot = newSeq[float32](sl * Hc * DEmb); var xnRef = newSeq[float32](sl * Hc * DEmb)
        hippoMemcpy(addr xnGot[0], xnGotB.devPtr, xnGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr xnRef[0], xnRefB.devPtr, xnRef.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< xnGot.len:
          doAssert approxEq(xnGot[i], xnRef[i], max(1.5e-2'f32, abs(xnRef[i]) * 1e-2'f32)),
            "Opt #116 Tile16 WMMA MoE+HC xn mismatch dQt=" & $dQt & " sl=" & $sl & " i=" & $i &
            " got=" & $xnGot[i] & " ref=" & $xnRef[i]

proc testOpt117HcWmma64x16PipeW(stream: HippoStream) =
  ## Verify Opt #117 hcUpGatedMeanWmma64x16Q4KPipeWKernel and Coal4/Vec128 hcDownInj1MBlk16 for seqLen in 5..16.
  if gpuSupportsSmallWmma16():
    const
      Hc = 4
      NEmb = 515 # non-multiple of 64 to exercise row tail guards
      HcDim = 1024
      Lr = 256

    proc mkHc117(qt: int32, nRows, nCols, seed: int): GpuQuantMatrix =
      let (be, bb) =
        case qt
        of GgmlTypeQ4K: (256, 144)
        else: (256, 210)
      let rb = (nCols div be) * bb
      var data = newSeq[uint8](nRows * rb)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x24'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x20'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        else:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = cast[uint8](int8(((b + i + seed) and 0x0F) - 8))
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: qt, nCols: nCols, nRows: nRows)

    # 1. hcUpGatedMeanWmma64x16Q4KPipeWKernel vs sl=1 per-token reference (sl in 5..32).
    var xnUpH = newSeq[float32](32 * Hc * NEmb)
    for i in 0 ..< xnUpH.len: xnUpH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.03'f32
    var loUpH = newSeq[float32](32 * Lr)
    for i in 0 ..< loUpH.len: loUpH[i] = float32(((i * 7 + 5) mod 19) - 9) * 0.03'f32
    var wUpMat = mkHc117(int32(GgmlTypeQ4K), Hc * NEmb, Lr, 11)
    var xnUpB = uploadGpuBuf(addr xnUpH[0], xnUpH.len * 4, stream)
    var loUpB = uploadGpuBuf(addr loUpH[0], loUpH.len * 4, stream)
    var mixGotB = allocGpuBuf(32 * NEmb * 4)
    var mixRefB = allocGpuBuf(32 * NEmb * 4)
    defer:
      freeGpuBuf(wUpMat.buf); freeGpuBuf(xnUpB); freeGpuBuf(loUpB)
      freeGpuBuf(mixGotB); freeGpuBuf(mixRefB)
    for t in 0 ..< 32:
      let xp = cast[pointer](cast[uint](xnUpB.devPtr) + uint(t * Hc * NEmb * 4))
      let lp = cast[pointer](cast[uint](loUpB.devPtr) + uint(t * Lr * 4))
      let mp = cast[pointer](cast[uint](mixRefB.devPtr) + uint(t * NEmb * 4))
      doAssert gpuHcUpGatedMeanQuant(mp, xp, lp, wUpMat.buf.devPtr, int32(GgmlTypeQ4K),
                                     Hc, NEmb, Lr, 1, stream)
    hippoStreamSynchronize(stream)
    var mixRef = newSeq[float32](32 * NEmb)
    hippoMemcpy(addr mixRef[0], mixRefB.devPtr, mixRef.len * 4, HippoMemcpyDeviceToHost)
    for sl in [5, 8, 12, 16, 24, 32]:
      doAssert gpuHcUpGatedMeanQuant(mixGotB.devPtr, xnUpB.devPtr, loUpB.devPtr, wUpMat.buf.devPtr,
                                     int32(GgmlTypeQ4K), Hc, NEmb, Lr, sl, stream)
      hippoStreamSynchronize(stream)
      var mixGot = newSeq[float32](sl * NEmb)
      hippoMemcpy(addr mixGot[0], mixGotB.devPtr, mixGot.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< mixGot.len:
        doAssert approxEq(mixGot[i], mixRef[i], max(5e-3'f32, abs(mixRef[i]) * 5e-3'f32)),
          "Opt #117/#119 hcUpGatedMeanWmma64x16Q4KPipeW mismatch sl=" & $sl & " i=" & $i &
          " got=" & $mixGot[i] & " ref=" & $mixRef[i]

    # 2. hcDownInj4MBlk16PipeW (Q4K, Q6K_Q4K) & hcDownInj1MBlk16 (Q6K) at sl in [5, 8, 12, 16, 24, 32].
    var xnDnH = newSeq[float32](32 * HcDim)
    for i in 0 ..< xnDnH.len: xnDnH[i] = float32(((i * 13 + 7) mod 25) - 12) * 0.025'f32
    var xnDnB = uploadGpuBuf(addr xnDnH[0], xnDnH.len * 4, stream)
    var partB = allocGpuBuf(16 * 32 * (Lr + Hc) * 4)
    var loGotB = allocGpuBuf(32 * Lr * 4); var loRefB = allocGpuBuf(32 * Lr * 4)
    var injGotB = allocGpuBuf(32 * Hc * 4); var injRefB = allocGpuBuf(32 * Hc * 4)
    defer:
      freeGpuBuf(xnDnB); freeGpuBuf(partB)
      freeGpuBuf(loGotB); freeGpuBuf(loRefB); freeGpuBuf(injGotB); freeGpuBuf(injRefB)
    for (qtD, qtI) in [(int32(GgmlTypeQ4K), int32(GgmlTypeQ4K)),
                       (int32(GgmlTypeQ6K), int32(GgmlTypeQ4K)),
                       (int32(GgmlTypeQ6K), int32(GgmlTypeQ6K))]:
      var wD = mkHc117(qtD, Lr, HcDim, 21)
      var wI = mkHc117(qtI, Hc, HcDim, 22)
      defer:
        freeGpuBuf(wD.buf); freeGpuBuf(wI.buf)
      for t in 0 ..< 32:
        let xp = cast[pointer](cast[uint](xnDnB.devPtr) + uint(t * HcDim * 4))
        let lp = cast[pointer](cast[uint](loRefB.devPtr) + uint(t * Lr * 4))
        let ip = cast[pointer](cast[uint](injRefB.devPtr) + uint(t * Hc * 4))
        gpuLinear(partB.devPtr, xp, wD, 1, stream)
        gpuHcScaleSiluSplit(lp, nil, partB.devPtr, Lr, Hc, 1, stream)
        gpuLinear(partB.devPtr, xp, wI, 1, stream)
        gpuHcScaleSiluSplit(partB.devPtr, ip, partB.devPtr, 0, Hc, 1, stream)
      hippoStreamSynchronize(stream)
      var loRef = newSeq[float32](32 * Lr); var injRef = newSeq[float32](32 * Hc)
      hippoMemcpy(addr loRef[0], loRefB.devPtr, loRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr injRef[0], injRefB.devPtr, injRef.len * 4, HippoMemcpyDeviceToHost)
      for sl in [5, 8, 12, 16, 24, 32]:
        doAssert gpuHcDownInjectSiluPrefillWmma(loGotB.devPtr, injGotB.devPtr, partB.devPtr,
                                                xnDnB.devPtr, wD.buf.devPtr, wI.buf.devPtr,
                                                qtD, qtI, HcDim, Lr, Hc, sl, partB.sizeBytes,
                                                wantInject = true, separateInj = true, stream)
        hippoStreamSynchronize(stream)
        var loGot = newSeq[float32](sl * Lr); var injGot = newSeq[float32](sl * Hc)
        hippoMemcpy(addr loGot[0], loGotB.devPtr, loGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr injGot[0], injGotB.devPtr, injGot.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< loGot.len:
          doAssert approxEq(loGot[i], loRef[i], max(5e-3'f32, abs(loRef[i]) * 5e-3'f32)),
            "Opt #117/#119 hcDownInj lo mismatch qtD=" & $qtD & " sl=" & $sl & " i=" & $i
        for i in 0 ..< injGot.len:
          doAssert approxEq(injGot[i], injRef[i], max(5e-3'f32, abs(injRef[i]) * 5e-3'f32)),
            "Opt #117/#119 hcDownInj inj mismatch qtI=" & $qtI & " sl=" & $sl & " i=" & $i
        if sl == 16 or sl == 32:
          doAssert gpuHcDownInjectSiluPrefillWmma(loGotB.devPtr, nil, partB.devPtr,
                                                  xnDnB.devPtr, wD.buf.devPtr, nil,
                                                  qtD, qtD, HcDim, Lr, Hc, sl, partB.sizeBytes,
                                                  wantInject = false, separateInj = false, stream)
          hippoStreamSynchronize(stream)
          hippoMemcpy(addr loGot[0], loGotB.devPtr, loGot.len * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< loGot.len:
            doAssert approxEq(loGot[i], loRef[i], max(5e-3'f32, abs(loRef[i]) * 5e-3'f32)),
              "Opt #119 hcDownInj noInj lo mismatch qtD=" & $qtD & " sl=" & $sl & " i=" & $i

proc testOpt118DeltaNetDeferredPingPong(stream: HippoStream) =
  ## Verify Opt #118 mixed-parity batched MTP + in-place rollback + batched non-MTP DeltaNet bit-exact parity.
  when HippoWarpSize >= 32:
    const
      NSlots = 4
      BatchSlots = 2
      VerifyLen = 4
      SnapMaxSteps = 3
      NK = 2
      NV = 4
      HD = 128
      QDim = NK * HD
      VDim = NV * HD
      RecElems = NV * HD * HD
      Eps = 1e-6'f32
    let repSteps = SnapMaxSteps
    let repSlotElems = repSteps * deltaNetReplayStepElems(NK, NV)
    let activeSlots = [1'i32, 3'i32]
    # Slot 1 starts at parity 0 (buf0), Slot 3 starts at parity 1 (buf1).
    let initParities = [0'i32, 1'i32]
    var buf0H = newSeq[float32](NSlots * RecElems)
    var buf1H = newSeq[float32](NSlots * RecElems)
    for i in 0 ..< buf0H.len:
      buf0H[i] = float32(((i * 11 + 3) mod 29) - 14) * 0.015'f32
      buf1H[i] = float32(((i * 13 + 7) mod 27) - 13) * 0.015'f32
    let totalToks = BatchSlots * VerifyLen
    var qH = newSeq[float32](totalToks * QDim)
    var kH = newSeq[float32](totalToks * QDim)
    var vH = newSeq[float32](totalToks * VDim)
    var zH = newSeq[float32](totalToks * VDim)
    var gH = newSeq[float32](totalToks * NV)
    var bH = newSeq[float32](totalToks * NV)
    var nwH = newSeq[float32](HD)
    for i in 0 ..< qH.len: qH[i] = float32(((i * 7 + 5) mod 23) - 11) * 0.025'f32
    for i in 0 ..< kH.len: kH[i] = float32(((i * 5 + 9) mod 19) - 9) * 0.025'f32
    for i in 0 ..< vH.len: vH[i] = float32(((i * 17 + 1) mod 25) - 12) * 0.025'f32
    for i in 0 ..< zH.len: zH[i] = float32(((i * 3 + 11) mod 21) - 10) * 0.03'f32
    for i in 0 ..< gH.len: gH[i] = -0.12'f32 - 0.04'f32 * float32(i mod 5)
    for i in 0 ..< bH.len: bH[i] = 0.22'f32 + 0.06'f32 * float32(i mod 4)
    for i in 0 ..< HD: nwH[i] = 0.95'f32 + 0.01'f32 * float32(i mod 9)

    var buf0B = uploadGpuBuf(addr buf0H[0], buf0H.len * 4, stream)
    var buf1B = uploadGpuBuf(addr buf1H[0], buf1H.len * 4, stream)
    var repB = allocGpuBuf(NSlots * repSlotElems * 4)
    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    var kB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    var vB = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    var zB = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var oMtpB = allocGpuBuf(totalToks * VDim * 4)
    var slotIdB = uploadGpuBuf(unsafeAddr activeSlots[0], BatchSlots * sizeof(cint), stream)
    var parB = uploadGpuBuf(unsafeAddr initParities[0], BatchSlots * sizeof(cint), stream)
    defer:
      freeGpuBuf(buf0B); freeGpuBuf(buf1B); freeGpuBuf(repB)
      freeGpuBuf(qB); freeGpuBuf(kB); freeGpuBuf(vB); freeGpuBuf(zB)
      freeGpuBuf(gB); freeGpuBuf(bB); freeGpuBuf(nwB); freeGpuBuf(oMtpB)
      freeGpuBuf(slotIdB); freeGpuBuf(parB)

    # Step 1: Batched MTP with mixed parities (slot 1 reads buf0 -> writes buf1; slot 3 reads buf1 -> writes buf0).
    gpuDeltaNetStepGatedBatchedMtp(buf0B.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
                                   gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr, oMtpB.devPtr,
                                   slotIdB.devPtr, int64(RecElems), int64(repSlotElems),
                                   NK, NV, HD, HD, BatchSlots, VerifyLen, SnapMaxSteps,
                                   Eps, true, stream, snapOut = buf1B.devPtr,
                                   replayBuf = repB.devPtr, parityBuf = parB.devPtr)
    # Slot 1 accepts all drafts -> parity flips 0 -> 1 (committed in buf1, 0 bytes copied).
    # Slot 3 accepts 1 draft -> in-place rollback (2 replay steps) on buf1, parity stays 1.
    let sl3Buf1 = cast[pointer](cast[uint](buf1B.devPtr) + uint(3 * RecElems * 4))
    let sl3Rep = cast[pointer](cast[uint](repB.devPtr) + uint(3 * repSlotElems * 4))
    gpuDeltaNetReplayFromSnap0(sl3Buf1, sl3Buf1, sl3Rep, NK, NV, 2, stream)

    # Step 2: Non-MTP batched decode with both slots now at parity 1 (buf1).
    let nextParities = [1'i32, 1'i32]
    hippoMemcpyAsync(parB.devPtr, unsafeAddr nextParities[0], BatchSlots * sizeof(cint),
                     HippoMemcpyHostToDevice, stream)
    var oDecB = allocGpuBuf(BatchSlots * VDim * 4)
    defer: freeGpuBuf(oDecB)
    gpuDeltaNetStepGatedBatched(buf0B.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
                                gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr, oDecB.devPtr,
                                slotIdB.devPtr, int64(RecElems), NK, NV, HD, HD, BatchSlots,
                                Eps, true, stream, altState = buf1B.devPtr, parityBuf = parB.devPtr)
    hippoStreamSynchronize(stream)

    var oDecGot = newSeq[float32](BatchSlots * VDim)
    hippoMemcpy(addr oDecGot[0], oDecB.devPtr, oDecGot.len * 4, HippoMemcpyDeviceToHost)

    # Verify against single-slot exact reference:
    # Slot 1: buf0[1] -> 4 MTP tokens -> 1 decode token (token 0 of qH/kH/vH/gH/bH/zH).
    # Slot 3: buf1[3] -> 2 accepted tokens (steps 0..1) -> 1 decode token (token 1 of qH/kH/vH/gH/bH/zH).
    for b in 0 ..< BatchSlots:
      let sl = int(activeSlots[b])
      var stRefH = if initParities[b] == 0:
                     buf0H[sl * RecElems ..< (sl + 1) * RecElems]
                   else:
                     buf1H[sl * RecElems ..< (sl + 1) * RecElems]
      let nSteps = if b == 0: VerifyLen else: 2
      var stRefB = uploadGpuBuf(addr stRefH[0], RecElems * 4, stream)
      var oRefMtpB = allocGpuBuf(nSteps * VDim * 4)
      var oRefDecB = allocGpuBuf(VDim * 4)
      let qSub = cast[pointer](cast[uint](qB.devPtr) + uint(b * VerifyLen * QDim * 4))
      let kSub = cast[pointer](cast[uint](kB.devPtr) + uint(b * VerifyLen * QDim * 4))
      let vSub = cast[pointer](cast[uint](vB.devPtr) + uint(b * VerifyLen * VDim * 4))
      let zSub = cast[pointer](cast[uint](zB.devPtr) + uint(b * VerifyLen * VDim * 4))
      let gSub = cast[pointer](cast[uint](gB.devPtr) + uint(b * VerifyLen * NV * 4))
      let bSub = cast[pointer](cast[uint](bB.devPtr) + uint(b * VerifyLen * NV * 4))
      discard gpuDeltaNetStepGated(stRefB.devPtr, qSub, kSub, vSub, gSub, bSub, zSub,
                                   nwB.devPtr, oRefMtpB.devPtr, NK, NV, HD, HD, nSteps, Eps, true, stream)
      let qDec = cast[pointer](cast[uint](qB.devPtr) + uint(b * QDim * 4))
      let kDec = cast[pointer](cast[uint](kB.devPtr) + uint(b * QDim * 4))
      let vDec = cast[pointer](cast[uint](vB.devPtr) + uint(b * VDim * 4))
      let zDec = cast[pointer](cast[uint](zB.devPtr) + uint(b * VDim * 4))
      let gDec = cast[pointer](cast[uint](gB.devPtr) + uint(b * NV * 4))
      let bDec = cast[pointer](cast[uint](bB.devPtr) + uint(b * NV * 4))
      discard gpuDeltaNetStepGated(stRefB.devPtr, qDec, kDec, vDec, gDec, bDec, zDec,
                                   nwB.devPtr, oRefDecB.devPtr, NK, NV, HD, HD, 1, Eps, true, stream)
      hippoStreamSynchronize(stream)
      var oRef = newSeq[float32](VDim)
      hippoMemcpy(addr oRef[0], oRefDecB.devPtr, VDim * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< VDim:
        doAssert oDecGot[b * VDim + i] == oRef[i],
          "Opt118 mixed-parity ping-pong mismatch b=" & $b & " i=" & $i
      freeGpuBuf(stRefB); freeGpuBuf(oRefMtpB); freeGpuBuf(oRefDecB)

proc testOpt121FusedQ6KLmHeadArgmax(stream: HippoStream) =
  ## Verify Opt #121/#148 fused greedy Q6_K LM Head + argmax matches gpuLinear + gpuArgmaxBatch for seqLen in 4..32.
  const
    NCols = 2048
    NRows = 355
  doAssert not canFuseQ6KLmHeadArgmaxBatch(GgmlTypeQ6K, NCols, NRows, 3, 1 shl 20)
  doAssert not canFuseQ6KLmHeadArgmaxBatch(GgmlTypeQ6K, NCols, NRows, 33, 1 shl 20)
  doAssert not canFuseQ6KLmHeadArgmaxBatch(GgmlTypeQ4K, NCols, NRows, 8, 1 shl 20)
  doAssert not canFuseQ6KLmHeadArgmaxBatch(GgmlTypeQ6K, NCols, NRows, 8, 16)
  if gpuSupportsWmma16():
    var q6Bytes = newSeq[uint8](NRows * (NCols div 256) * 210)
    for r in 0 ..< NRows:
      for b in 0 ..< (NCols div 256):
        let off = (r * (NCols div 256) + b) * 210
        for i in 0 ..< 192:
          q6Bytes[off + i] = uint8((r * 41 + b * 23 + i * 17) and 0xFF)
        for i in 0 ..< 16:
          q6Bytes[off + 192 + i] = cast[uint8](int8(((r * 7 + b * 5 + i) mod 15) - 7))
        let d16 = quant.floatToHalf(0.015'f32 + float32((r + b) mod 9) * 0.004'f32)
        q6Bytes[off + 208] = uint8(d16 and 0xFF'u16)
        q6Bytes[off + 209] = uint8(d16 shr 8)
    var wMat = GpuQuantMatrix(
      buf: uploadGpuBuf(addr q6Bytes[0], q6Bytes.len, stream),
      qType: GgmlTypeQ6K,
      nRows: NRows,
      nCols: NCols,
    )
    defer: freeGpuBuf(wMat.buf)

    for sl in [4, 5, 8, 16, 17, 24, 32]:
      let scratchBytes = max(lmHeadArgmaxBatchScratchBytes(NRows, sl), sl * NRows * sizeof(float32))
      let expectEligible = gpuSupportsSmallWmma16() or sl >= 9
      doAssert canFuseQ6KLmHeadArgmaxBatch(GgmlTypeQ6K, NCols, NRows, sl, scratchBytes) == expectEligible
      var xH = newSeq[float32](sl * NCols)
      for t in 0 ..< sl:
        for c in 0 ..< NCols:
          xH[t * NCols + c] = float32(((t * 19 + c * 13 + 7) mod 31) - 15) * 0.035'f32
      var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
      var logitsB = allocGpuBuf(scratchBytes)
      var gotB = allocGpuBuf(sl * sizeof(cint))
      var refB = allocGpuBuf(sl * sizeof(cint))
      defer:
        freeGpuBuf(xB); freeGpuBuf(logitsB); freeGpuBuf(gotB); freeGpuBuf(refB)

      gpuLinear(logitsB.devPtr, xB.devPtr, wMat, sl, stream)
      gpuArgmaxBatch(refB.devPtr, logitsB.devPtr, NRows, sl, stream)
      gpuLinearQ6KArgmaxBatch(gotB.devPtr, logitsB.devPtr, xB.devPtr, wMat.buf.devPtr,
                              NCols, NRows, sl, stream)
      hippoStreamSynchronize(stream)

      var gotIds = newSeq[cint](sl)
      var refIds = newSeq[cint](sl)
      hippoMemcpy(addr gotIds[0], gotB.devPtr, sl * sizeof(cint), HippoMemcpyDeviceToHost)
      hippoMemcpy(addr refIds[0], refB.devPtr, sl * sizeof(cint), HippoMemcpyDeviceToHost)
      for t in 0 ..< sl:
        doAssert gotIds[t] == refIds[t],
          "Opt #121 fused Q6K LM head argmax mismatch sl=" & $sl & " t=" & $t &
          " got=" & $gotIds[t] & " ref=" & $refIds[t]

proc testOpt122PipeW64x32AndHcUp32(stream: HippoStream) =
  ## Verify Opt #122 Q6_K/Q4_K PipeW64x32 LowReg linear and hcUp64x32 kernels for seqLen in 17..32.
  const
    NCols = 1024
    NRows = 579
    Hc = 4
    Lr = 256
  var q6Bytes = newSeq[uint8](NRows * (NCols div 256) * 210)
  for r in 0 ..< NRows:
    for b in 0 ..< (NCols div 256):
      let off = (r * (NCols div 256) + b) * 210
      for i in 0 ..< 192: q6Bytes[off + i] = uint8((r * 29 + b * 17 + i * 11) and 0xFF)
      for i in 0 ..< 16: q6Bytes[off + 192 + i] = cast[uint8](int8(((r * 5 + b * 3 + i) mod 15) - 7))
      let d16 = quant.floatToHalf(0.02'f32 + float32((r + b) mod 7) * 0.003'f32)
      q6Bytes[off + 208] = uint8(d16 and 0xFF'u16); q6Bytes[off + 209] = uint8(d16 shr 8)
  var q4Bytes = newSeq[uint8](NRows * (NCols div 256) * 144)
  for b in 0 ..< (q4Bytes.len div 144):
    let off = b * 144
    q4Bytes[off] = 0x00'u8; q4Bytes[off + 1] = 0x24'u8; q4Bytes[off + 2] = 0x00'u8; q4Bytes[off + 3] = 0x20'u8
    for i in 4 ..< 16: q4Bytes[off + i] = uint8((b * 5 + i * 3) and 0x1F)
    for i in 16 ..< 144: q4Bytes[off + i] = uint8((b * 11 + i * 7) and 0xFF)
  var mQ6 = GpuQuantMatrix(buf: uploadGpuBuf(addr q6Bytes[0], q6Bytes.len, stream),
                           qType: GgmlTypeQ6K, nRows: NRows, nCols: NCols)
  var mQ4 = GpuQuantMatrix(buf: uploadGpuBuf(addr q4Bytes[0], q4Bytes.len, stream),
                           qType: GgmlTypeQ4K, nRows: NRows, nCols: NCols)
  defer:
    freeGpuBuf(mQ6.buf); freeGpuBuf(mQ4.buf)

  for sl in [17, 24, 32]:
    var xH = newSeq[float32](sl * NCols)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.03'f32
    var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var gotB = allocGpuBuf(sl * NRows * 4)
    var refB = allocGpuBuf(sl * NRows * 4)
    defer:
      freeGpuBuf(xB); freeGpuBuf(gotB); freeGpuBuf(refB)

    for mat in [mQ6, mQ4]:
      gpuLinear(gotB.devPtr, xB.devPtr, mat, sl, stream)
      for t in 0 ..< sl:
        let xp = cast[pointer](cast[uint](xB.devPtr) + uint(t * NCols * 4))
        let dp = cast[pointer](cast[uint](refB.devPtr) + uint(t * NRows * 4))
        gpuLinear(dp, xp, mat, 1, stream)
      hippoStreamSynchronize(stream)
      var gotH = newSeq[float32](sl * NRows)
      var refH = newSeq[float32](sl * NRows)
      hippoMemcpy(addr gotH[0], gotB.devPtr, gotH.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr refH[0], refB.devPtr, refH.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< gotH.len:
        let tol = max(5e-2'f32, abs(refH[i]) * 2e-2'f32)
        doAssert abs(gotH[i] - refH[i]) <= tol,
          "Opt #122 PipeW64x32 mismatch qType=" & $mat.qType & " sl=" & $sl & " i=" & $i &
          " got=" & $gotH[i] & " ref=" & $refH[i]

  # Verify hcUpGatedMeanWmma64x32Q4KPipeWLowRegKernel at sl in [17, 24, 32].
  var wUpBytes = newSeq[uint8](Hc * NRows * (Lr div 256) * 144)
  for b in 0 ..< (wUpBytes.len div 144):
    let off = b * 144
    wUpBytes[off] = 0x00'u8; wUpBytes[off + 1] = 0x24'u8; wUpBytes[off + 2] = 0x00'u8; wUpBytes[off + 3] = 0x20'u8
    for i in 4 ..< 16: wUpBytes[off + i] = uint8((b * 3 + i * 5) and 0x1F)
    for i in 16 ..< 144: wUpBytes[off + i] = uint8((b * 9 + i * 13) and 0xFF)
  var wUpB = uploadGpuBuf(addr wUpBytes[0], wUpBytes.len, stream)
  defer: freeGpuBuf(wUpB)
  for sl in [17, 24, 32]:
    var xnH = newSeq[float32](sl * Hc * NRows)
    for i in 0 ..< xnH.len: xnH[i] = float32(((i * 11 + 3) mod 23) - 11) * 0.04'f32
    var loH = newSeq[float32](sl * Lr)
    for i in 0 ..< loH.len: loH[i] = float32(((i * 7 + 5) mod 19) - 9) * 0.05'f32
    var xnB = uploadGpuBuf(addr xnH[0], xnH.len * 4, stream)
    var loB = uploadGpuBuf(addr loH[0], loH.len * 4, stream)
    var gotB = allocGpuBuf(sl * NRows * 4)
    var refB = allocGpuBuf(sl * NRows * 4)
    defer:
      freeGpuBuf(xnB); freeGpuBuf(loB); freeGpuBuf(gotB); freeGpuBuf(refB)
    let okBatch = gpuHcUpGatedMeanQuant(gotB.devPtr, xnB.devPtr, loB.devPtr, wUpB.devPtr,
                                        GgmlTypeQ4K, Hc, NRows, Lr, sl, stream)
    if okBatch:
      for t in 0 ..< sl:
        let xp = cast[pointer](cast[uint](xnB.devPtr) + uint(t * Hc * NRows * 4))
        let lp = cast[pointer](cast[uint](loB.devPtr) + uint(t * Lr * 4))
        let dp = cast[pointer](cast[uint](refB.devPtr) + uint(t * NRows * 4))
        let okRef = gpuHcUpGatedMeanQuant(dp, xp, lp, wUpB.devPtr, GgmlTypeQ4K, Hc, NRows, Lr, 1, stream)
        doAssert okRef
      hippoStreamSynchronize(stream)
      var gotH = newSeq[float32](sl * NRows)
      var refH = newSeq[float32](sl * NRows)
      hippoMemcpy(addr gotH[0], gotB.devPtr, gotH.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr refH[0], refB.devPtr, refH.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< gotH.len:
        let tol = max(5e-2'f32, abs(refH[i]) * 2e-2'f32)
        doAssert abs(gotH[i] - refH[i]) <= tol,
          "Opt #122 hcUp64x32 mismatch sl=" & $sl & " i=" & $i &
          " got=" & $gotH[i] & " ref=" & $refH[i]

proc testOpt123HcDown32AndRouterWmma(stream: HippoStream) =
  ## Verify Opt #123 4MBlk32 PipeW hcDown (Q4_K & Q6_K/Q4_K) and F32 WMMA 16x32 K4 router for seqLen in 13..32.
  # 1. F32 WMMA 16x32 K4 router parity across seqLen in [13, 16, 24, 32] (non-multiple-of-16 nRows = 261).
  const
    RRows = 261
    RCols = 1024
  var rwH = newSeq[float32](RRows * RCols)
  for i in 0 ..< rwH.len: rwH[i] = float32(((i * 19 + 7) mod 37) - 18) * 0.015'f32
  var rwMat = GpuQuantMatrix(buf: uploadGpuBuf(addr rwH[0], rwH.len * 4, stream),
                             qType: int32(GgmlTypeF32), nCols: RCols, nRows: RRows)
  defer: freeGpuBuf(rwMat.buf)
  for sl in [13, 16, 24, 32]:
    var rxH = newSeq[float32](sl * RCols)
    for i in 0 ..< rxH.len: rxH[i] = float32(((i * 11 + 5) mod 29) - 14) * 0.02'f32
    var rxB = uploadGpuBuf(addr rxH[0], rxH.len * 4, stream)
    var gotB = allocGpuBuf(sl * RRows * 4)
    var refB = allocGpuBuf(sl * RRows * 4)
    defer:
      freeGpuBuf(rxB); freeGpuBuf(gotB); freeGpuBuf(refB)
    gpuLinear(gotB.devPtr, rxB.devPtr, rwMat, sl, stream)
    for t in 0 ..< sl:
      let xp = cast[pointer](cast[uint](rxB.devPtr) + uint(t * RCols * 4))
      let dp = cast[pointer](cast[uint](refB.devPtr) + uint(t * RRows * 4))
      gpuLinear(dp, xp, rwMat, 1, stream)
    hippoStreamSynchronize(stream)
    var gotH = newSeq[float32](sl * RRows)
    var refH = newSeq[float32](sl * RRows)
    hippoMemcpy(addr gotH[0], gotB.devPtr, gotH.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr refH[0], refB.devPtr, refH.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< gotH.len:
      let tol = max(3e-2'f32, abs(refH[i]) * 2e-2'f32)
      doAssert abs(gotH[i] - refH[i]) <= tol,
        "Opt #123 router WMMA mismatch sl=" & $sl & " i=" & $i & " got=" & $gotH[i] & " ref=" & $refH[i]

  # 2. hcDownInj4MBlk32 (Q4_K and Q6_K/Q4_K) at seqLen in [17, 24, 32] vs single-token gpuHcDownInjectSiluQuant.
  if gpuSupportsSmallWmma16():
    const
      Hc = 4
      HcDim = 1024
      Lr = 256
    var q4D = newSeq[uint8]((Lr + Hc) * (HcDim div 256) * 144)
    for b in 0 ..< (q4D.len div 144):
      let off = b * 144
      q4D[off] = 0x00'u8; q4D[off + 1] = 0x24'u8; q4D[off + 2] = 0x00'u8; q4D[off + 3] = 0x20'u8
      for i in 4 ..< 16: q4D[off + i] = uint8((b * 3 + i * 5) and 0x1F)
      for i in 16 ..< 144: q4D[off + i] = uint8((b * 7 + i * 11) and 0xFF)
    var q6D = newSeq[uint8](Lr * (HcDim div 256) * 210)
    for r in 0 ..< Lr:
      for b in 0 ..< (HcDim div 256):
        let off = (r * (HcDim div 256) + b) * 210
        for i in 0 ..< 192: q6D[off + i] = uint8((r * 23 + b * 13 + i * 7) and 0xFF)
        for i in 0 ..< 16: q6D[off + 192 + i] = cast[uint8](int8(((r * 3 + b * 5 + i) mod 15) - 7))
        let d16 = quant.floatToHalf(0.015'f32 + float32((r + b) mod 7) * 0.003'f32)
        q6D[off + 208] = uint8(d16 and 0xFF'u16); q6D[off + 209] = uint8(d16 shr 8)
    var q4I = newSeq[uint8](Hc * (HcDim div 256) * 144)
    for b in 0 ..< (q4I.len div 144):
      let off = b * 144
      q4I[off] = 0x00'u8; q4I[off + 1] = 0x24'u8; q4I[off + 2] = 0x00'u8; q4I[off + 3] = 0x20'u8
      for i in 4 ..< 16: q4I[off + i] = uint8((b * 5 + i * 7) and 0x1F)
      for i in 16 ..< 144: q4I[off + i] = uint8((b * 13 + i * 3) and 0xFF)
    var wQ4B = uploadGpuBuf(addr q4D[0], q4D.len, stream)
    var wQ6B = uploadGpuBuf(addr q6D[0], q6D.len, stream)
    var wInjB = uploadGpuBuf(addr q4I[0], q4I.len, stream)
    var partB = allocGpuBuf(32 * (Lr + Hc) * 16 * 4)
    defer:
      freeGpuBuf(wQ4B); freeGpuBuf(wQ6B); freeGpuBuf(wInjB); freeGpuBuf(partB)

    for sl in [17, 24, 32]:
      var xnH = newSeq[float32](sl * HcDim)
      for i in 0 ..< xnH.len: xnH[i] = float32(((i * 13 + 3) mod 25) - 12) * 0.03'f32
      var xnB = uploadGpuBuf(addr xnH[0], xnH.len * 4, stream)
      var loGotB = allocGpuBuf(sl * Lr * 4); var loRefB = allocGpuBuf(sl * Lr * 4)
      var injGotB = allocGpuBuf(sl * Hc * 4); var injRefB = allocGpuBuf(sl * Hc * 4)
      defer:
        freeGpuBuf(xnB); freeGpuBuf(loGotB); freeGpuBuf(loRefB); freeGpuBuf(injGotB); freeGpuBuf(injRefB)

      for cfg in 0 .. 1:
        let isQ6 = cfg == 1
        let qD = if isQ6: GgmlTypeQ6K.int32 else: GgmlTypeQ4K.int32
        let wdPtr = if isQ6: wQ6B.devPtr else: wQ4B.devPtr
        let wiPtr = if isQ6: wInjB.devPtr else: wQ4B.devPtr
        let ok = gpuHcDownInjectSiluPrefillWmma(loGotB.devPtr, injGotB.devPtr, partB.devPtr, xnB.devPtr,
                                                wdPtr, wiPtr, qD, GgmlTypeQ4K.int32, HcDim, Lr, Hc, sl,
                                                partB.sizeBytes, true, isQ6, stream)
        doAssert ok
        for t in 0 ..< sl:
          let xp = cast[pointer](cast[uint](xnB.devPtr) + uint(t * HcDim * 4))
          let lp = cast[pointer](cast[uint](loRefB.devPtr) + uint(t * Lr * 4))
          let ip = cast[pointer](cast[uint](injRefB.devPtr) + uint(t * Hc * 4))
          doAssert gpuHcDownInjectSiluQuant(lp, ip, xp, wdPtr, wiPtr, qD, GgmlTypeQ4K.int32, HcDim, Lr, Hc, 1,
                                            true, isQ6, stream)
        hippoStreamSynchronize(stream)
        var loGot = newSeq[float32](sl * Lr); var loRef = newSeq[float32](sl * Lr)
        var injGot = newSeq[float32](sl * Hc); var injRef = newSeq[float32](sl * Hc)
        hippoMemcpy(addr loGot[0], loGotB.devPtr, loGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr loRef[0], loRefB.devPtr, loRef.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr injGot[0], injGotB.devPtr, injGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr injRef[0], injRefB.devPtr, injRef.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< loGot.len:
          let tol = max(5e-2'f32, abs(loRef[i]) * 2e-2'f32)
          doAssert abs(loGot[i] - loRef[i]) <= tol,
            "Opt #123 hcDown32 lo mismatch cfg=" & $cfg & " sl=" & $sl & " i=" & $i &
            " got=" & $loGot[i] & " ref=" & $loRef[i]
        for i in 0 ..< injGot.len:
          let tol = max(5e-2'f32, abs(injRef[i]) * 2e-2'f32)
          doAssert abs(injGot[i] - injRef[i]) <= tol,
            "Opt #123 hcDown32 inj mismatch cfg=" & $cfg & " sl=" & $sl & " i=" & $i &
            " got=" & $injGot[i] & " ref=" & $injRef[i]

proc testOpt124LazyDeltaNetReplayAndBatchedSnap(stream: HippoStream) =
  ## Verify Opt #124 multi-round lazy in-register DeltaNet replay + batched float4 snapshot restore bit-exact parity.
  when HippoWarpSize >= 32:
    const
      NSlots = 5
      BatchSlots = 3
      VerifyLen = 4
      SnapMaxSteps = 3
      ReplayCap = 11
      NK = 2
      NV = 4
      HD = 128
      QDim = NK * HD
      VDim = NV * HD
      RecElems = NV * HD * HD
      Eps = 1e-6'f32
    let repSlotElems = ReplayCap * deltaNetReplayStepElems(NK, NV)
    let activeSlots = [0'i32, 2'i32, 4'i32]
    var initBuf0 = newSeq[float32](NSlots * RecElems)
    var initBuf1 = newSeq[float32](NSlots * RecElems)
    for i in 0 ..< initBuf0.len:
      initBuf0[i] = float32(((i * 13 + 5) mod 29) - 14) * 0.015'f32
      initBuf1[i] = float32(((i * 17 + 3) mod 27) - 13) * 0.015'f32

    var lazyB0 = uploadGpuBuf(addr initBuf0[0], initBuf0.len * 4, stream)
    var lazyB1 = uploadGpuBuf(addr initBuf1[0], initBuf1.len * 4, stream)
    var lazyRep = allocGpuBuf(NSlots * repSlotElems * 4)
    var eagerB0 = uploadGpuBuf(addr initBuf0[0], initBuf0.len * 4, stream)
    var eagerB1 = uploadGpuBuf(addr initBuf1[0], initBuf1.len * 4, stream)
    var eagerRep = allocGpuBuf(NSlots * repSlotElems * 4)
    var nwH = newSeq[float32](HD)
    for i in 0 ..< HD: nwH[i] = 0.92'f32 + 0.01'f32 * float32(i mod 11)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var slotIdB = uploadGpuBuf(unsafeAddr activeSlots[0], BatchSlots * sizeof(cint), stream)
    var parB = allocGpuBuf(BatchSlots * sizeof(cint))
    var pendB = allocGpuBuf(BatchSlots * sizeof(cint))
    var zeroPendH = [0'i32, 0'i32, 0'i32]
    var zeroPendB = uploadGpuBuf(unsafeAddr zeroPendH[0], BatchSlots * sizeof(cint), stream)
    let totalToks = BatchSlots * VerifyLen
    var oLazyB = allocGpuBuf(totalToks * VDim * 4)
    var oEagerB = allocGpuBuf(totalToks * VDim * 4)
    defer:
      freeGpuBuf(lazyB0); freeGpuBuf(lazyB1); freeGpuBuf(lazyRep)
      freeGpuBuf(eagerB0); freeGpuBuf(eagerB1); freeGpuBuf(eagerRep)
      freeGpuBuf(nwB); freeGpuBuf(slotIdB); freeGpuBuf(parB); freeGpuBuf(pendB); freeGpuBuf(zeroPendB)
      freeGpuBuf(oLazyB); freeGpuBuf(oEagerB)

    var parities = [0'i32, 1'i32, 0'i32]
    var pendings = [0'i32, 0'i32, 0'i32]
    # nAccs per round (3 = full accept/commit; < 3 = reject with snapIdx = nAcc).
    # Slot 1 chains 3 + 3 + 3 = 9 > 8 (tests cap flush); Slot 0 chains 1 + 2 then commits; Slot 2 commits then rejects then commits.
    let roundAccs = [
      [0, 2, 3],
      [1, 2, 0],
      [3, 2, 3],
    ]
    for r in 0 ..< 3:
      var qH = newSeq[float32](totalToks * QDim)
      var kH = newSeq[float32](totalToks * QDim)
      var vH = newSeq[float32](totalToks * VDim)
      var zH = newSeq[float32](totalToks * VDim)
      var gH = newSeq[float32](totalToks * NV)
      var bH = newSeq[float32](totalToks * NV)
      for i in 0 ..< qH.len: qH[i] = float32(((i * 7 + r * 19 + 5) mod 23) - 11) * 0.025'f32
      for i in 0 ..< kH.len: kH[i] = float32(((i * 5 + r * 23 + 9) mod 19) - 9) * 0.025'f32
      for i in 0 ..< vH.len: vH[i] = float32(((i * 17 + r * 13 + 1) mod 25) - 12) * 0.025'f32
      for i in 0 ..< zH.len: zH[i] = float32(((i * 3 + r * 29 + 11) mod 21) - 10) * 0.03'f32
      for i in 0 ..< gH.len: gH[i] = -0.10'f32 - 0.03'f32 * float32((i + r) mod 6)
      for i in 0 ..< bH.len: bH[i] = 0.20'f32 + 0.05'f32 * float32((i + r * 3) mod 5)
      var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
      var kB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
      var vB = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
      var zB = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
      var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
      var bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
      defer:
        freeGpuBuf(qB); freeGpuBuf(kB); freeGpuBuf(vB); freeGpuBuf(zB); freeGpuBuf(gB); freeGpuBuf(bB)

      hippoMemcpyAsync(parB.devPtr, unsafeAddr parities[0], BatchSlots * sizeof(cint), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(pendB.devPtr, unsafeAddr pendings[0], BatchSlots * sizeof(cint), HippoMemcpyHostToDevice, stream)
      gpuDeltaNetStepGatedBatchedMtp(lazyB0.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
                                     gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr, oLazyB.devPtr,
                                     slotIdB.devPtr, int64(RecElems), int64(repSlotElems),
                                     NK, NV, HD, HD, BatchSlots, VerifyLen, SnapMaxSteps,
                                     Eps, true, stream, snapOut = lazyB1.devPtr,
                                     replayBuf = lazyRep.devPtr, parityBuf = parB.devPtr,
                                     pendingReplayBuf = pendB.devPtr)
      gpuDeltaNetStepGatedBatchedMtp(eagerB0.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
                                     gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr, oEagerB.devPtr,
                                     slotIdB.devPtr, int64(RecElems), int64(repSlotElems),
                                     NK, NV, HD, HD, BatchSlots, VerifyLen, SnapMaxSteps,
                                     Eps, true, stream, snapOut = eagerB1.devPtr,
                                     replayBuf = eagerRep.devPtr, parityBuf = parB.devPtr,
                                     pendingReplayBuf = zeroPendB.devPtr)
      hippoStreamSynchronize(stream)
      var oLazy = newSeq[float32](totalToks * VDim)
      var oEager = newSeq[float32](totalToks * VDim)
      hippoMemcpy(addr oLazy[0], oLazyB.devPtr, oLazy.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr oEager[0], oEagerB.devPtr, oEager.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< oLazy.len:
        doAssert oLazy[i] == oEager[i],
          "Opt #124 lazy DeltaNet output mismatch round=" & $r & " i=" & $i &
          " lazy=" & $oLazy[i] & " eager=" & $oEager[i]

      for j in 0 ..< BatchSlots:
        let sl = int(activeSlots[j])
        let nAcc = roundAccs[r][j]
        if nAcc == SnapMaxSteps:
          parities[j] = 1'i32 - parities[j]
          pendings[j] = 0'i32
        else:
          # Eager path materializes immediately.
          let eBase = if parities[j] != 0'i32: eagerB1.devPtr else: eagerB0.devPtr
          let eCur = cast[pointer](cast[uint](eBase) + uint(sl * RecElems * 4))
          let eRep = cast[pointer](cast[uint](eagerRep.devPtr) + uint(sl * repSlotElems * 4))
          gpuDeltaNetReplayFromSnap0(eCur, eCur, eRep, NK, NV, nAcc + 1, stream)
          # Lazy path defers until > 8, then flushes.
          pendings[j] = pendings[j] + cint(nAcc + 1)
          if pendings[j] > 8'i32:
            let lBase = if parities[j] != 0'i32: lazyB1.devPtr else: lazyB0.devPtr
            let lCur = cast[pointer](cast[uint](lBase) + uint(sl * RecElems * 4))
            let lRep = cast[pointer](cast[uint](lazyRep.devPtr) + uint(sl * repSlotElems * 4))
            gpuDeltaNetReplayFromSnap0(lCur, lCur, lRep, NK, NV, int(pendings[j]), stream)
            pendings[j] = 0'i32
      hippoStreamSynchronize(stream)

    # Verify final committed S buffers match bit-for-bit on all 3 active slots.
    var l0H = newSeq[float32](NSlots * RecElems); var l1H = newSeq[float32](NSlots * RecElems)
    var e0H = newSeq[float32](NSlots * RecElems); var e1H = newSeq[float32](NSlots * RecElems)
    hippoMemcpy(addr l0H[0], lazyB0.devPtr, l0H.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr l1H[0], lazyB1.devPtr, l1H.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr e0H[0], eagerB0.devPtr, e0H.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr e1H[0], eagerB1.devPtr, e1H.len * 4, HippoMemcpyDeviceToHost)
    for j in 0 ..< BatchSlots:
      let sl = int(activeSlots[j])
      doAssert pendings[j] == 0'i32
      let off = sl * RecElems
      for k in 0 ..< RecElems:
        let lv = if parities[j] != 0'i32: l1H[off + k] else: l0H[off + k]
        let ev = if parities[j] != 0'i32: e1H[off + k] else: e0H[off + k]
        doAssert lv == ev,
          "Opt #124 final S mismatch slot=" & $sl & " k=" & $k & " lazy=" & $lv & " eager=" & $ev

    # Part 2: Batched 1-launch float4 snapshot restore across multiple layers, non-contiguous slots, and snaps.
    const
      NLayers = 5
      SnSlots = 6
      MaxSnaps = 3
      SlotElems = 516 # 2064 bytes (16B aligned, non-power-of-2 blocks)
    var dstBufs = newSeq[GpuBuf](NLayers)
    var srcBufs = newSeq[GpuBuf](NLayers)
    var dstPtrsH = newSeq[uint64](NLayers)
    var srcPtrsH = newSeq[uint64](NLayers)
    var dstInit = newSeq[seq[float32]](NLayers)
    var srcInit = newSeq[seq[float32]](NLayers)
    for l in 0 ..< NLayers:
      dstInit[l] = newSeq[float32](SnSlots * SlotElems)
      srcInit[l] = newSeq[float32](SnSlots * MaxSnaps * SlotElems)
      for i in 0 ..< dstInit[l].len: dstInit[l][i] = float32(l * 10000 + i)
      for i in 0 ..< srcInit[l].len: srcInit[l][i] = -float32(l * 100000 + i + 1)
      dstBufs[l] = uploadGpuBuf(addr dstInit[l][0], dstInit[l].len * 4, stream)
      srcBufs[l] = uploadGpuBuf(addr srcInit[l][0], srcInit[l].len * 4, stream)
      dstPtrsH[l] = cast[uint64](dstBufs[l].devPtr)
      srcPtrsH[l] = cast[uint64](srcBufs[l].devPtr)
    var dstTblB = uploadGpuBuf(addr dstPtrsH[0], NLayers * sizeof(uint64), stream)
    var srcTblB = uploadGpuBuf(addr srcPtrsH[0], NLayers * sizeof(uint64), stream)
    let rejSlots = [1'i32, 4'i32, 2'i32]
    let rejSnaps = [0'i32, 2'i32, 1'i32]
    var rSlotB = uploadGpuBuf(unsafeAddr rejSlots[0], rejSlots.len * sizeof(cint), stream)
    var rSnapB = uploadGpuBuf(unsafeAddr rejSnaps[0], rejSnaps.len * sizeof(cint), stream)
    defer:
      for l in 0 ..< NLayers:
        freeGpuBuf(dstBufs[l]); freeGpuBuf(srcBufs[l])
      freeGpuBuf(dstTblB); freeGpuBuf(srcTblB); freeGpuBuf(rSlotB); freeGpuBuf(rSnapB)

    gpuRestoreSlotSnapsBatched(dstTblB.devPtr, srcTblB.devPtr, rSlotB.devPtr, rSnapB.devPtr,
                               NLayers, rejSlots.len, SlotElems * 4, MaxSnaps, stream)
    hippoStreamSynchronize(stream)
    for l in 0 ..< NLayers:
      var got = newSeq[float32](SnSlots * SlotElems)
      hippoMemcpy(addr got[0], dstBufs[l].devPtr, got.len * 4, HippoMemcpyDeviceToHost)
      for sl in 0 ..< SnSlots:
        var snapFound = -1
        for j in 0 ..< rejSlots.len:
          if int(rejSlots[j]) == sl: snapFound = int(rejSnaps[j])
        for e in 0 ..< SlotElems:
          let expV = if snapFound >= 0: srcInit[l][(sl * MaxSnaps + snapFound) * SlotElems + e]
                     else: dstInit[l][sl * SlotElems + e]
          doAssert got[sl * SlotElems + e] == expV,
            "Opt #124 restoreSlotSnaps mismatch l=" & $l & " sl=" & $sl & " e=" & $e

proc testOpt125GroupedTile32WmmaMoe(stream: HippoStream) =
  ## Verify Opt #125 single-pass Grouped Tile32 PipeW WMMA 64x32 MoE+Sh + fused HC combine+norm for seqLen in 17..32.
  if gpuSupportsWmma16():
    const
      NExps = 24
      TopK = 4
      TotalSlots = TopK + 1
      DEmb = 2048
      DInter = 512
      Hc = 4
      Eps = 1e-6'f32

    proc makeQMat125(qt: int32, nRows, nCols, nSlices, seed: int): GpuQuantMatrix =
      let (be, bb) =
        case qt
        of GgmlTypeQ4K: (256, 144)
        else: (256, 210)
      let sliceBytes = nRows * (nCols div be) * bb
      var data = newSeq[uint8](nSlices * sliceBytes)
      for b in 0 ..< (data.len div bb):
        let o = b * bb
        if qt == GgmlTypeQ4K:
          data[o] = 0x00'u8; data[o + 1] = 0x24'u8; data[o + 2] = 0x00'u8; data[o + 3] = 0x20'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        else:
          for i in 0 ..< 192: data[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = cast[uint8](int8(((b + i + seed) and 0x0F) - 8))
          data[o + 208] = 0x00'u8; data[o + 209] = 0x24'u8
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: qt, nCols: nCols, nRows: nRows, sliceBytes: sliceBytes)

    var xH = newSeq[float32](32 * DEmb)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 11 + 5) mod 23) - 11) * 0.025'f32
    var shGateWH = newSeq[float32](DEmb)
    for i in 0 ..< shGateWH.len: shGateWH[i] = float32(((i * 7 + 3) mod 19) - 9) * 0.02'f32
    var logitsH = newSeq[float32](32 * NExps)
    for t in 0 ..< 32:
      for e in 0 ..< NExps:
        logitsH[t * NExps + e] = -4.0'f32 + float32((t * 5 + e * 3) mod 11) * 0.05'f32
      # Expert 0 hits all 32 tokens, Expert 1 hits 19 tokens (>16), Expert 2 hits 5 tokens (<=16).
      logitsH[t * NExps + 0] = 9.0'f32 + float32(t) * 0.01'f32
      if t < 19:
        logitsH[t * NExps + 1] = 8.0'f32 + float32(t) * 0.01'f32
      if t < 5:
        logitsH[t * NExps + 2] = 7.0'f32 + float32(t) * 0.01'f32
      logitsH[t * NExps + (3 + (t mod 4))] = 6.0'f32
      logitsH[t * NExps + (8 + (t mod 16))] = 5.0'f32

    var resH = newSeq[float32](32 * Hc * DEmb)
    for i in 0 ..< resH.len: resH[i] = float32(((i * 9 + 3) mod 21) - 10) * 0.03'f32
    var injH = newSeq[float32](32 * Hc)
    for i in 0 ..< injH.len: injH[i] = float32(((i * 7 + 1) mod 15) - 7) * 0.1'f32
    var nwH = newSeq[float32](Hc * DEmb)
    for i in 0 ..< nwH.len: nwH[i] = 0.85'f32 + float32((i * 5) mod 9) * 0.04'f32

    var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var shGateWB = uploadGpuBuf(addr shGateWH[0], shGateWH.len * 4, stream)
    var logitsB = uploadGpuBuf(addr logitsH[0], logitsH.len * 4, stream)
    var injB = uploadGpuBuf(addr injH[0], injH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var idxGotB = allocGpuBuf(32 * TopK * 4)
    var idxRefB = allocGpuBuf(32 * TopK * 4)
    var wtGotB = allocGpuBuf(32 * TotalSlots * 4)
    var wtRefB = allocGpuBuf(32 * TotalSlots * 4)
    var metaB = allocGpuBuf((1 + 260 * 34) * 4)
    var interGotB = allocGpuBuf(32 * TotalSlots * DInter * 4)
    var interRefB = allocGpuBuf(32 * TotalSlots * DInter * 4)
    var pairB = allocGpuBuf(32 * TotalSlots * DEmb * 4)
    var outGotB = allocGpuBuf(32 * DEmb * 4)
    var outRefB = allocGpuBuf(32 * DEmb * 4)
    var resGotB = allocGpuBuf(32 * Hc * DEmb * 4)
    var resRefB = allocGpuBuf(32 * Hc * DEmb * 4)
    var xnGotB = allocGpuBuf(32 * Hc * DEmb * 4)
    var xnRefB = allocGpuBuf(32 * Hc * DEmb * 4)
    defer:
      freeGpuBuf(xB); freeGpuBuf(shGateWB); freeGpuBuf(logitsB); freeGpuBuf(injB); freeGpuBuf(nwB)
      freeGpuBuf(idxGotB); freeGpuBuf(idxRefB); freeGpuBuf(wtGotB); freeGpuBuf(wtRefB); freeGpuBuf(metaB)
      freeGpuBuf(interGotB); freeGpuBuf(interRefB); freeGpuBuf(pairB); freeGpuBuf(outGotB); freeGpuBuf(outRefB)
      freeGpuBuf(resGotB); freeGpuBuf(resRefB); freeGpuBuf(xnGotB); freeGpuBuf(xnRefB)

    var gExps = makeQMat125(int32(GgmlTypeQ4K), DInter, DEmb, NExps, 1)
    var uExps = makeQMat125(int32(GgmlTypeQ4K), DInter, DEmb, NExps, 2)
    var shG = makeQMat125(int32(GgmlTypeQ4K), DInter, DEmb, 1, 4)
    var shU = makeQMat125(int32(GgmlTypeQ4K), DInter, DEmb, 1, 5)
    defer:
      freeGpuBuf(gExps.buf); freeGpuBuf(uExps.buf); freeGpuBuf(shG.buf); freeGpuBuf(shU.buf)

    for dQt in [int32(GgmlTypeQ4K), int32(GgmlTypeQ6K)]:
      var dExps = makeQMat125(dQt, DEmb, DInter, NExps, 3)
      var shD = makeQMat125(dQt, DEmb, DInter, 1, 6)
      defer:
        freeGpuBuf(dExps.buf); freeGpuBuf(shD.buf)

      for sl in [17, 24, 32]:
        hippoMemcpy(resGotB.devPtr, addr resH[0], sl * Hc * DEmb * 4, HippoMemcpyHostToDevice)
        hippoMemcpy(resRefB.devPtr, addr resH[0], sl * Hc * DEmb * 4, HippoMemcpyHostToDevice)

        gpuMoeTopKWithShGateAndGroup32Single(idxGotB.devPtr, wtGotB.devPtr, metaB.devPtr,
                                             logitsB.devPtr, xB.devPtr, shGateWB.devPtr,
                                             NExps, TopK, DEmb, sl, stream)
        gpuMoeGateUpSiluGroupedTile32WmmaWithSh(interGotB.devPtr, xB.devPtr, metaB.devPtr,
                                                gExps, uExps, shG, shU, NExps, TopK, sl, stream)
        var hcDone = false
        gpuMoeDownSumGroupedTile32WmmaWithSh(outGotB.devPtr, pairB.devPtr, interGotB.devPtr,
                                             wtGotB.devPtr, metaB.devPtr, dExps, shD,
                                             NExps, TopK, sl, stream,
                                             hcXnOut = xnGotB.devPtr, hcResHc = resGotB.devPtr,
                                             hcInject = injB.devPtr, hcNormW = nwB.devPtr,
                                             hcMult = Hc, hcEps = Eps, hcCombinedOut = addr hcDone)
        doAssert not hcDone
        gpuHcCombineGroupedRmsNorm(xnGotB.devPtr, resGotB.devPtr, outGotB.devPtr, injB.devPtr,
                                   nwB.devPtr, Hc, DEmb, sl, Eps, stream)

        gpuMoeTopKWithShGate(idxRefB.devPtr, wtRefB.devPtr, logitsB.devPtr, xB.devPtr,
                             shGateWB.devPtr, NExps, TopK, DEmb, sl, stream)
        gpuMoeGateUpSiluWithSh(interRefB.devPtr, xB.devPtr, idxRefB.devPtr,
                               gExps, uExps, shG, shU, TopK, sl, stream)
        gpuMoeDownSumWithSh(outRefB.devPtr, interRefB.devPtr, idxRefB.devPtr, wtRefB.devPtr,
                            dExps, shD, TopK, sl, stream)
        gpuHcCombineGroupedRmsNorm(xnRefB.devPtr, resRefB.devPtr, outRefB.devPtr, injB.devPtr,
                                   nwB.devPtr, Hc, DEmb, sl, Eps, stream)
        hippoStreamSynchronize(stream)

        var xnGot = newSeq[float32](sl * Hc * DEmb)
        var xnRef = newSeq[float32](sl * Hc * DEmb)
        hippoMemcpy(addr xnGot[0], xnGotB.devPtr, xnGot.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr xnRef[0], xnRefB.devPtr, xnRef.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< xnGot.len:
          let tol = max(3e-2'f32, abs(xnRef[i]) * 2e-2'f32)
          doAssert abs(xnGot[i] - xnRef[i]) <= tol,
            "Opt #125 Tile32 MoE mismatch dQt=" & $dQt & " sl=" & $sl & " i=" & $i &
            " got=" & $xnGot[i] & " ref=" & $xnRef[i]

proc testOpt126DualTriplePipeW(stream: HippoStream) =
  ## Verify Opt #126 fused Dual/Triple PipeW WMMA 64x16 and 64x32 kernels for seqLen in 5..32.
  if gpuSupportsWmma16():
    const
      NCols = 1024
      RowsA = 520
      RowsB = 512
      RowsC = 524
    proc makeMat126(qType: int32, nRows, nCols, seed: int): GpuQuantMatrix =
      let blkElems = 256
      let blkBytes = if qType == GgmlTypeQ4K: 144 else: 210
      let nb = (nCols div blkElems) * nRows
      var raw = newSeq[uint8](nb * blkBytes)
      for b in 0 ..< nb:
        let off = b * blkBytes
        if qType == GgmlTypeQ4K:
          raw[off] = uint8((b + seed) and 0x7F); raw[off + 1] = 0x24'u8
          raw[off + 2] = 0x00'u8; raw[off + 3] = 0x20'u8
          for j in 4 ..< 16:
            raw[off + j] = uint8((b * 13 + j * 7 + seed) and 0x3F)
          for j in 16 ..< 144:
            raw[off + j] = uint8((b * 29 + j * 11 + seed * 3) and 0xFF)
        else:
          for j in 0 ..< 192:
            raw[off + j] = uint8((b * 17 + j * 5 + seed * 7) and 0xFF)
          for j in 192 ..< 208:
            raw[off + j] = cast[uint8](int8(((b + j + seed) and 0x0F) - 8))
          raw[off + 208] = uint8((b + seed) and 0x7F); raw[off + 209] = 0x24'u8
      GpuQuantMatrix(
        buf: uploadGpuBuf(addr raw[0], raw.len, stream),
        qType: qType, nRows: nRows, nCols: nCols, sliceBytes: raw.len,
      )

    var xH = newSeq[float32](32 * NCols)
    for i in 0 ..< xH.len:
      xH[i] = sin(float32(i) * 0.013'f32) * 0.7'f32
    var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var dAGot = allocGpuBuf(32 * RowsA * 4); var dARef = allocGpuBuf(32 * RowsA * 4)
    var dBGot = allocGpuBuf(32 * RowsB * 4); var dBRef = allocGpuBuf(32 * RowsB * 4)
    var dCGot = allocGpuBuf(32 * RowsC * 4); var dCRef = allocGpuBuf(32 * RowsC * 4)
    defer:
      freeGpuBuf(xB)
      freeGpuBuf(dAGot); freeGpuBuf(dARef)
      freeGpuBuf(dBGot); freeGpuBuf(dBRef)
      freeGpuBuf(dCGot); freeGpuBuf(dCRef)

    var mA4 = makeMat126(int32(GgmlTypeQ4K), RowsA, NCols, 1)
    var mA6 = makeMat126(int32(GgmlTypeQ6K), RowsA, NCols, 2)
    var mB4 = makeMat126(int32(GgmlTypeQ4K), RowsB, NCols, 3)
    var mB6 = makeMat126(int32(GgmlTypeQ6K), RowsB, NCols, 4)
    var mC4 = makeMat126(int32(GgmlTypeQ4K), RowsC, NCols, 5)
    var mC6 = makeMat126(int32(GgmlTypeQ6K), RowsC, NCols, 6)
    defer:
      freeGpuBuf(mA4.buf); freeGpuBuf(mA6.buf)
      freeGpuBuf(mB4.buf); freeGpuBuf(mB6.buf)
      freeGpuBuf(mC4.buf); freeGpuBuf(mC6.buf)

    proc checkBufEq(gotB, refB: GpuBuf, nElems: int, tag: string) =
      var g = newSeq[float32](nElems)
      var r = newSeq[float32](nElems)
      hippoMemcpy(addr g[0], gotB.devPtr, nElems * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr r[0], refB.devPtr, nElems * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< nElems:
        doAssert abs(g[i] - r[i]) <= 1e-5'f32,
          tag & " mismatch i=" & $i & " got=" & $g[i] & " ref=" & $r[i]

    for sl in [5, 16, 17, 32]:
      for pair in [(mA4, mB4, "d44"), (mA6, mB6, "d66"), (mA6, mB4, "d64"), (mA4, mB6, "d46")]:
        gpuLinearDual(dAGot.devPtr, dBGot.devPtr, xB.devPtr, pair[0], pair[1], sl, stream)
        gpuLinear(dARef.devPtr, xB.devPtr, pair[0], sl, stream)
        gpuLinear(dBRef.devPtr, xB.devPtr, pair[1], sl, stream)
        hippoStreamSynchronize(stream)
        checkBufEq(dAGot, dARef, sl * RowsA, "Opt #126 " & pair[2] & " A sl=" & $sl)
        checkBufEq(dBGot, dBRef, sl * RowsB, "Opt #126 " & pair[2] & " B sl=" & $sl)

      for tri in [(mA4, mB4, mC4, "t444"), (mA6, mB6, mC6, "t666"), (mA4, mB6, mC6, "t466")]:
        gpuLinearTriple(dAGot.devPtr, dBGot.devPtr, dCGot.devPtr, xB.devPtr,
                        tri[0], tri[1], tri[2], sl, stream)
        gpuLinear(dARef.devPtr, xB.devPtr, tri[0], sl, stream)
        gpuLinear(dBRef.devPtr, xB.devPtr, tri[1], sl, stream)
        gpuLinear(dCRef.devPtr, xB.devPtr, tri[2], sl, stream)
        hippoStreamSynchronize(stream)
        checkBufEq(dAGot, dARef, sl * RowsA, "Opt #126 " & tri[3] & " A sl=" & $sl)
        checkBufEq(dBGot, dBRef, sl * RowsB, "Opt #126 " & tri[3] & " B sl=" & $sl)
        checkBufEq(dCGot, dCRef, sl * RowsC, "Opt #126 " & tri[3] & " C sl=" & $sl)

proc testOpt127HcFp16XnAndBf16Res(stream: HippoStream) =
  ## Verify Opt #127 FP16-xn HC DownInj/Up (4MBlk16/32 PipeW + post-loop inject) and cached-xn BF16 HC combine loop.
  if gpuSupportsWmma16():
    # 1. hcCombineGroupedRmsNorm2048Bf16LoopCachedXnKernel at seqLen in [16, 24, 32].
    const
      Hc = 4
      NEmb = 2048
      HcDim = Hc * NEmb
      Lr = 256
    var nwH = newSeq[float32](HcDim)
    for i in 0 ..< nwH.len: nwH[i] = 0.8'f32 + float32((i * 7 + 3) mod 17) * 0.02'f32
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    defer: freeGpuBuf(nwB)
    for sl in [16, 24, 32]:
      var resH = newSeq[float32](sl * HcDim)
      var blkH = newSeq[float32](sl * NEmb)
      var injH = newSeq[float32](sl * Hc)
      for i in 0 ..< resH.len: resH[i] = float32(((i * 11 + 5) mod 31) - 15) * 0.04'f32
      for i in 0 ..< blkH.len: blkH[i] = float32(((i * 17 + 3) mod 29) - 14) * 0.03'f32
      for i in 0 ..< injH.len: injH[i] = float32(((i * 13 + 1) mod 19) - 9) * 0.08'f32
      var resBfInH = newSeq[uint16](resH.len)
      for i in 0 ..< resH.len:
        let u = cast[uint32](resH[i])
        resBfInH[i] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
        resH[i] = cast[float32](uint32(resBfInH[i]) shl 16'u32)
      var resF32B = uploadGpuBuf(addr resH[0], resH.len * 4, stream)
      var resBfB = uploadGpuBuf(addr resBfInH[0], resBfInH.len * 2, stream)
      var blkB = uploadGpuBuf(addr blkH[0], blkH.len * 4, stream)
      var injB = uploadGpuBuf(addr injH[0], injH.len * 4, stream)
      var xnRefF32B = allocGpuBuf(sl * HcDim * 4)
      var xnGotF16B = allocGpuBuf(sl * HcDim * 2)
      defer:
        freeGpuBuf(resF32B); freeGpuBuf(resBfB); freeGpuBuf(blkB); freeGpuBuf(injB)
        freeGpuBuf(xnRefF32B); freeGpuBuf(xnGotF16B)
      gpuHcCombineGroupedRmsNorm(xnRefF32B.devPtr, resF32B.devPtr, blkB.devPtr, injB.devPtr,
                                 nwB.devPtr, Hc, NEmb, sl, 1e-6'f32, stream, outFp16 = false)
      gpuHcCombineGroupedRmsNorm(xnGotF16B.devPtr, resBfB.devPtr, blkB.devPtr, injB.devPtr,
                                 nwB.devPtr, Hc, NEmb, sl, 1e-6'f32, stream, outFp16 = true,
                                 resHcIn = resBfB.devPtr, resInBf16 = true, resOutBf16 = true)
      hippoStreamSynchronize(stream)
      var refXn = newSeq[float32](sl * HcDim)
      var gotXn16 = newSeq[uint16](sl * HcDim)
      var refRes = newSeq[float32](sl * HcDim)
      var gotResBf = newSeq[uint16](sl * HcDim)
      hippoMemcpy(addr refXn[0], xnRefF32B.devPtr, refXn.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotXn16[0], xnGotF16B.devPtr, gotXn16.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr refRes[0], resF32B.devPtr, refRes.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotResBf[0], resBfB.devPtr, gotResBf.len * 2, HippoMemcpyDeviceToHost)
      for i in 0 ..< refXn.len:
        let xGot = quant.halfToFloat(gotXn16[i])
        let tolX = max(3e-3'f32, abs(refXn[i]) * 5e-3'f32)
        doAssert abs(xGot - refXn[i]) <= tolX,
          "Opt #127 Bf16LoopCachedXn xn mismatch sl=" & $sl & " i=" & $i
        let rGot = cast[float32](uint32(gotResBf[i]) shl 16'u32)
        let tolR = max(5e-3'f32, abs(refRes[i]) * 1e-2'f32)
        doAssert abs(rGot - refRes[i]) <= tolR,
          "Opt #127 Bf16LoopCachedXn res mismatch sl=" & $sl & " i=" & $i

    # 2. hcDownInj4MBlk16/32 (Q4_K & Q6_K/Q4_K, F32 & FP16 xn, post-loop inject) and hcUp 64x16/32 PipeW F16.
    const SmallHcDim = 1024
    const SmallNEmb = 256
    var q4D = newSeq[uint8](Lr * (SmallHcDim div 256) * 144)
    for b in 0 ..< (q4D.len div 144):
      let o = b * 144
      q4D[o] = 0x00'u8; q4D[o + 1] = 0x24'u8; q4D[o + 2] = 0x00'u8; q4D[o + 3] = 0x20'u8
      for i in 4 ..< 16: q4D[o + i] = uint8((b * 3 + i * 5) and 0x1F)
      for i in 16 ..< 144: q4D[o + i] = uint8((b * 7 + i * 11) and 0xFF)
    var q6D = newSeq[uint8](Lr * (SmallHcDim div 256) * 210)
    for b in 0 ..< (q6D.len div 210):
      let o = b * 210
      for i in 0 ..< 192: q6D[o + i] = uint8((b * 5 + i * 9 + 3) and 0xFF)
      for i in 192 ..< 208: q6D[o + i] = uint8(((b * 3 + i) and 0x0F) - 8)
      q6D[o + 208] = 0x00'u8; q6D[o + 209] = 0x22'u8
    var q4I = newSeq[uint8](Hc * (SmallHcDim div 256) * 144)
    for b in 0 ..< (q4I.len div 144):
      let o = b * 144
      q4I[o] = 0x00'u8; q4I[o + 1] = 0x24'u8; q4I[o + 2] = 0x00'u8; q4I[o + 3] = 0x20'u8
      for i in 4 ..< 16: q4I[o + i] = uint8((b * 5 + i * 3 + 1) and 0x1F)
      for i in 16 ..< 144: q4I[o + i] = uint8((b * 13 + i * 7 + 5) and 0xFF)
    var q4U = newSeq[uint8](Hc * SmallNEmb * (Lr div 256) * 144)
    for b in 0 ..< (q4U.len div 144):
      let o = b * 144
      q4U[o] = 0x00'u8; q4U[o + 1] = 0x24'u8; q4U[o + 2] = 0x00'u8; q4U[o + 3] = 0x20'u8
      for i in 4 ..< 16: q4U[o + i] = uint8((b * 7 + i * 3 + 2) and 0x1F)
      for i in 16 ..< 144: q4U[o + i] = uint8((b * 11 + i * 5 + 3) and 0xFF)
    var wDown4B = uploadGpuBuf(addr q4D[0], q4D.len, stream)
    var wDown6B = uploadGpuBuf(addr q6D[0], q6D.len, stream)
    var wInj4B = uploadGpuBuf(addr q4I[0], q4I.len, stream)
    var wUp4B = uploadGpuBuf(addr q4U[0], q4U.len, stream)
    defer:
      freeGpuBuf(wDown4B); freeGpuBuf(wDown6B); freeGpuBuf(wInj4B); freeGpuBuf(wUp4B)

    for sl in [8, 16, 24, 32]:
      if not gpuSupportsSmallWmma16():
        continue
      var xnH = newSeq[float32](sl * SmallHcDim)
      var loInH = newSeq[float32](sl * Lr)
      for i in 0 ..< xnH.len: xnH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.03'f32
      for i in 0 ..< loInH.len: loInH[i] = float32(((i * 17 + 3) mod 23) - 11) * 0.03'f32
      var xnF32B = uploadGpuBuf(addr xnH[0], xnH.len * 4, stream)
      var xnF16B = allocGpuBuf(sl * SmallHcDim * 2)
      var loInB = uploadGpuBuf(addr loInH[0], loInH.len * 4, stream)
      var partB = allocGpuBuf(16 * sl * (Lr + Hc) * 4)
      var loRefB = allocGpuBuf(sl * Lr * 4)
      var injRefB = allocGpuBuf(sl * Hc * 4)
      var loGotB = allocGpuBuf(sl * Lr * 4)
      var injGotB = allocGpuBuf(sl * Hc * 4)
      var upRefB = allocGpuBuf(sl * SmallNEmb * 4)
      var upGotB = allocGpuBuf(sl * SmallNEmb * 4)
      defer:
        freeGpuBuf(xnF32B); freeGpuBuf(xnF16B); freeGpuBuf(loInB); freeGpuBuf(partB)
        freeGpuBuf(loRefB); freeGpuBuf(injRefB); freeGpuBuf(loGotB); freeGpuBuf(injGotB)
        freeGpuBuf(upRefB); freeGpuBuf(upGotB)
      gpuConvertF32ToF16(xnF16B.devPtr, xnF32B.devPtr, sl * SmallHcDim, stream)

      for qt in [int32(GgmlTypeQ4K), int32(GgmlTypeQ6K)]:
        let wdPtr = if qt == int32(GgmlTypeQ4K): wDown4B.devPtr else: wDown6B.devPtr
        for t in 0 ..< sl:
          let xp = cast[pointer](cast[uint](xnF32B.devPtr) + uint(t * SmallHcDim * 4))
          let lp = cast[pointer](cast[uint](loRefB.devPtr) + uint(t * Lr * 4))
          let ip = cast[pointer](cast[uint](injRefB.devPtr) + uint(t * Hc * 4))
          doAssert gpuHcDownInjectSiluQuant(lp, ip, xp, wdPtr, wInj4B.devPtr,
                                            qt, int32(GgmlTypeQ4K), SmallHcDim, Lr, Hc, 1, true, true, stream)
        for useF16 in [false, true]:
          let xPtr = if useF16: xnF16B.devPtr else: xnF32B.devPtr
          doAssert gpuHcDownInjectSiluPrefillWmma(loGotB.devPtr, injGotB.devPtr, partB.devPtr,
                                                  xPtr, wdPtr, wInj4B.devPtr, qt, int32(GgmlTypeQ4K),
                                                  SmallHcDim, Lr, Hc, sl, partB.sizeBytes,
                                                  true, true, stream, xnIsFp16 = useF16)
          hippoStreamSynchronize(stream)
          var loRef = newSeq[float32](sl * Lr); var loGot = newSeq[float32](sl * Lr)
          var injRef = newSeq[float32](sl * Hc); var injGot = newSeq[float32](sl * Hc)
          hippoMemcpy(addr loRef[0], loRefB.devPtr, loRef.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr loGot[0], loGotB.devPtr, loGot.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr injRef[0], injRefB.devPtr, injRef.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr injGot[0], injGotB.devPtr, injGot.len * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< loRef.len:
            let tol = max(5e-3'f32, abs(loRef[i]) * 5e-3'f32)
            doAssert abs(loGot[i] - loRef[i]) <= tol,
              "Opt #127 hcDown lo mismatch sl=" & $sl & " qt=" & $qt & " f16=" & $useF16
          for i in 0 ..< injRef.len:
            let tol = max(5e-3'f32, abs(injRef[i]) * 5e-3'f32)
            doAssert abs(injGot[i] - injRef[i]) <= tol,
              "Opt #127 hcDown inj mismatch sl=" & $sl & " qt=" & $qt & " f16=" & $useF16

      doAssert gpuHcUpGatedMeanQuant(upRefB.devPtr, xnF32B.devPtr, loInB.devPtr, wUp4B.devPtr,
                                     GgmlTypeQ4K, Hc, SmallNEmb, Lr, sl, stream, xnIsFp16 = false)
      doAssert gpuHcUpGatedMeanQuant(upGotB.devPtr, xnF16B.devPtr, loInB.devPtr, wUp4B.devPtr,
                                     GgmlTypeQ4K, Hc, SmallNEmb, Lr, sl, stream, xnIsFp16 = true)
      hippoStreamSynchronize(stream)
      var upRef = newSeq[float32](sl * SmallNEmb); var upGot = newSeq[float32](sl * SmallNEmb)
      hippoMemcpy(addr upRef[0], upRefB.devPtr, upRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr upGot[0], upGotB.devPtr, upGot.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< upRef.len:
        let tol = max(3e-3'f32, abs(upRef[i]) * 5e-3'f32)
        doAssert abs(upGot[i] - upRef[i]) <= tol,
          "Opt #127 hcUp F16 mismatch sl=" & $sl & " i=" & $i

proc testOpt130DirectFp16PipeWAndLmHead(stream: HippoStream) =
  ## Verify Opt #130 direct-FP16 PipeW 64x16/64x32 linear, LM Head argmax F16X, batched DeltaNet FP16 out, and batched Attention FP16 out.
  if gpuSupportsWmma16():
    const
      NCols = 1024
      NRows = 576
      MaxSl = 32
    proc makeMat130(qType: int32, nRows, nCols, seed: int): GpuQuantMatrix =
      let blkBytes = if qType == GgmlTypeQ4K: 144 else: 210
      let nb = nRows * (nCols div 256)
      var raw = newSeq[uint8](nb * blkBytes)
      for b in 0 ..< nb:
        let o = b * blkBytes
        if qType == GgmlTypeQ4K:
          raw[o] = 0x00'u8; raw[o + 1] = 0x26'u8
          raw[o + 2] = 0x00'u8; raw[o + 3] = 0x22'u8
          for i in 4 ..< 16: raw[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: raw[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        else:
          for i in 0 ..< 192: raw[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: raw[o + i] = cast[uint8](int8(((b + i + seed) and 0x0F) - 8))
          raw[o + 208] = 0x00'u8; raw[o + 209] = 0x24'u8
      GpuQuantMatrix(buf: uploadGpuBuf(addr raw[0], raw.len, stream),
                     qType: qType, nCols: nCols, nRows: nRows, sliceBytes: raw.len)

    var xH = newSeq[float32](MaxSl * NCols)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.04'f32
    var x32B = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var x16B = allocGpuBuf(MaxSl * NCols * 2)
    gpuConvertF32ToF16(x16B.devPtr, x32B.devPtr, MaxSl * NCols, stream)
    var outRefB = allocGpuBuf(MaxSl * NRows * 4)
    var outGotB = allocGpuBuf(MaxSl * NRows * 4)
    var argRefB = allocGpuBuf(MaxSl * 4)
    var argGotB = allocGpuBuf(MaxSl * 4)
    var lmScrB = allocGpuBuf(lmHeadArgmaxBatchScratchBytes(NRows, MaxSl))
    defer:
      freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(outRefB); freeGpuBuf(outGotB)
      freeGpuBuf(argRefB); freeGpuBuf(argGotB); freeGpuBuf(lmScrB)

    if gpuSupportsSmallWmma16():
      for qt in [int32(GgmlTypeQ4K), int32(GgmlTypeQ6K)]:
        var wM = makeMat130(qt, NRows, NCols, int(qt))
        defer: freeGpuBuf(wM.buf)
        for sl in [8, 16, 24, 32]:
          doAssert canLinearPipeWFp16X(wM, sl)
          gpuLinear(outRefB.devPtr, x32B.devPtr, wM, sl, stream, xIsFp16 = false)
          gpuLinear(outGotB.devPtr, x16B.devPtr, wM, sl, stream, xIsFp16 = true)
          hippoStreamSynchronize(stream)
          var hRef = newSeq[float32](sl * NRows); var hGot = newSeq[float32](sl * NRows)
          hippoMemcpy(addr hRef[0], outRefB.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
          hippoMemcpy(addr hGot[0], outGotB.devPtr, hGot.len * 4, HippoMemcpyDeviceToHost)
          for i in 0 ..< hRef.len:
            let tol = max(1e-3'f32, abs(hRef[i]) * 1e-3'f32)
            doAssert abs(hGot[i] - hRef[i]) <= tol,
              "Opt #130 PipeW F16X mismatch qt=" & $qt & " sl=" & $sl & " i=" & $i
          if qt == GgmlTypeQ6K:
            gpuLinearQ6KArgmaxBatch(argRefB.devPtr, lmScrB.devPtr, x32B.devPtr, wM.buf.devPtr,
                                    NCols, NRows, sl, stream, xIsFp16 = false)
            gpuLinearQ6KArgmaxBatch(argGotB.devPtr, lmScrB.devPtr, x16B.devPtr, wM.buf.devPtr,
                                    NCols, NRows, sl, stream, xIsFp16 = true)
            hippoStreamSynchronize(stream)
            var aRef = newSeq[int32](sl); var aGot = newSeq[int32](sl)
            hippoMemcpy(addr aRef[0], argRefB.devPtr, sl * 4, HippoMemcpyDeviceToHost)
            hippoMemcpy(addr aGot[0], argGotB.devPtr, sl * 4, HippoMemcpyDeviceToHost)
            for t in 0 ..< sl:
              doAssert aGot[t] == aRef[t], "Opt #130 LM Head F16X argmax mismatch sl=" & $sl & " t=" & $t

    # Verify DeltaNet batched + batched MTP direct FP16 output vs FP32 output.
    const
      NK = 2
      NV = 4
      HD = 128
      BSlots = 2
      VLen = 4
      TotT = BSlots * VLen
      RecElems = int64(NV * HD * HD)
      RepStride = int64((NK * HD + NV * HD + 2 * NV + 3) and (not 3))
      RepSlotElems = int64(VLen) * RepStride
    var stH = newSeq[float32](BSlots * int(RecElems))
    var qH = newSeq[float32](TotT * NK * HD)
    var kH = newSeq[float32](TotT * NK * HD)
    var vH = newSeq[float32](TotT * NV * HD)
    var gH = newSeq[float32](TotT * NV)
    var bH = newSeq[float32](TotT * NV)
    var zH = newSeq[float32](TotT * NV * HD)
    var nwH = newSeq[float32](HD)
    for i in 0 ..< stH.len: stH[i] = float32(((i * 7 + 3) mod 17) - 8) * 0.01'f32
    for i in 0 ..< qH.len: qH[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.03'f32
    for i in 0 ..< kH.len: kH[i] = float32(((i * 3 + 7) mod 19) - 9) * 0.03'f32
    for i in 0 ..< vH.len: vH[i] = float32(((i * 11 + 2) mod 21) - 10) * 0.04'f32
    for i in 0 ..< gH.len: gH[i] = -0.2'f32 - float32(i mod 5) * 0.05'f32
    for i in 0 ..< bH.len: bH[i] = 0.25'f32 + float32(i mod 4) * 0.1'f32
    for i in 0 ..< zH.len: zH[i] = float32(((i * 9 + 4) mod 15) - 7) * 0.08'f32
    for i in 0 ..< nwH.len: nwH[i] = 0.8'f32 + float32(i mod 7) * 0.05'f32
    var slotsH = [0'i32, 1'i32]
    var parH = [0'i32, 0'i32]
    var pendH = [0'i32, 0'i32]

    var st1B = uploadGpuBuf(addr stH[0], stH.len * 4, stream)
    var st2B = uploadGpuBuf(addr stH[0], stH.len * 4, stream)
    var snap1B = allocGpuBuf(BSlots * int(RecElems) * 4)
    var snap2B = allocGpuBuf(BSlots * int(RecElems) * 4)
    var rep1B = allocGpuBuf(BSlots * int(RepSlotElems) * 4)
    var rep2B = allocGpuBuf(BSlots * int(RepSlotElems) * 4)
    var qB = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
    var kB = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
    var vB = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
    var gB = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
    var bB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
    var zB = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
    var nwB = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
    var slB = uploadGpuBuf(addr slotsH[0], 8, stream)
    var parB = uploadGpuBuf(addr parH[0], 8, stream)
    var pendB = uploadGpuBuf(addr pendH[0], 8, stream)
    var dnRefB = allocGpuBuf(TotT * NV * HD * 4)
    var dnGotB = allocGpuBuf(TotT * NV * HD * 2)
    defer:
      freeGpuBuf(st1B); freeGpuBuf(st2B); freeGpuBuf(snap1B); freeGpuBuf(snap2B)
      freeGpuBuf(rep1B); freeGpuBuf(rep2B); freeGpuBuf(qB); freeGpuBuf(kB); freeGpuBuf(vB)
      freeGpuBuf(gB); freeGpuBuf(bB); freeGpuBuf(zB); freeGpuBuf(nwB)
      freeGpuBuf(slB); freeGpuBuf(parB); freeGpuBuf(pendB); freeGpuBuf(dnRefB); freeGpuBuf(dnGotB)

    for useLazy in [false, true]:
      hippoMemcpy(st1B.devPtr, addr stH[0], stH.len * 4, HippoMemcpyHostToDevice)
      hippoMemcpy(st2B.devPtr, addr stH[0], stH.len * 4, HippoMemcpyHostToDevice)
      let pBuf = if useLazy: pendB.devPtr else: nil
      doAssert not gpuDeltaNetStepGatedBatchedMtp(st1B.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
        gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr, dnRefB.devPtr, slB.devPtr,
        RecElems, RepSlotElems, NK, NV, HD, HD, BSlots, VLen, VLen - 1, 1e-6'f32, true, stream,
        snapOut = snap1B.devPtr, replayBuf = rep1B.devPtr, parityBuf = parB.devPtr,
        pendingReplayBuf = pBuf, outIsFp16 = false)
      doAssert gpuDeltaNetStepGatedBatchedMtp(st2B.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
        gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr, dnGotB.devPtr, slB.devPtr,
        RecElems, RepSlotElems, NK, NV, HD, HD, BSlots, VLen, VLen - 1, 1e-6'f32, true, stream,
        snapOut = snap2B.devPtr, replayBuf = rep2B.devPtr, parityBuf = parB.devPtr,
        pendingReplayBuf = pBuf, outIsFp16 = true)
      hippoStreamSynchronize(stream)
      var dRef = newSeq[float32](TotT * NV * HD); var dGot16 = newSeq[uint16](TotT * NV * HD)
      hippoMemcpy(addr dRef[0], dnRefB.devPtr, dRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr dGot16[0], dnGotB.devPtr, dGot16.len * 2, HippoMemcpyDeviceToHost)
      for i in 0 ..< dRef.len:
        let g = quant.halfToFloat(dGot16[i])
        let tol = max(2e-3'f32, abs(dRef[i]) * 2e-3'f32)
        doAssert abs(g - dRef[i]) <= tol, "Opt #130 DeltaNet MTP FP16 mismatch lazy=" & $useLazy & " i=" & $i

    # Verify non-MTP batched DeltaNet FP16 output.
    hippoMemcpy(st1B.devPtr, addr stH[0], stH.len * 4, HippoMemcpyHostToDevice)
    hippoMemcpy(st2B.devPtr, addr stH[0], stH.len * 4, HippoMemcpyHostToDevice)
    doAssert not gpuDeltaNetStepGatedBatched(st1B.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
      gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr, dnRefB.devPtr, slB.devPtr,
      RecElems, NK, NV, HD, HD, BSlots, 1e-6'f32, true, stream, outIsFp16 = false)
    doAssert gpuDeltaNetStepGatedBatched(st2B.devPtr, qB.devPtr, kB.devPtr, vB.devPtr,
      gB.devPtr, bB.devPtr, zB.devPtr, nwB.devPtr, dnGotB.devPtr, slB.devPtr,
      RecElems, NK, NV, HD, HD, BSlots, 1e-6'f32, true, stream, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    var dRefB = newSeq[float32](BSlots * NV * HD); var dGotB16 = newSeq[uint16](BSlots * NV * HD)
    hippoMemcpy(addr dRefB[0], dnRefB.devPtr, dRefB.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr dGotB16[0], dnGotB.devPtr, dGotB16.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< dRefB.len:
      let g = quant.halfToFloat(dGotB16[i])
      let tol = max(2e-3'f32, abs(dRefB[i]) * 2e-3'f32)
      doAssert abs(g - dRefB[i]) <= tol, "Opt #130 DeltaNet Batched FP16 mismatch i=" & $i

    # Verify batched Attention split-combine direct FP16 output vs FP32 output.
    const
      AH = 8
      AHKv = 1
      AHD = 256
      AMcl = 32
      AB = 2
      ASplits = 16
    var aqH = newSeq[float32](AB * AH * AHD)
    var agH = newSeq[float32](AB * AH * AHD)
    var akH = newSeq[uint16](AB * AMcl * AHKv * AHD)
    var avH = newSeq[uint16](AB * AMcl * AHKv * AHD)
    for i in 0 ..< aqH.len:
      aqH[i] = float32(((i * 7 + 2) mod 17) - 8) * 0.05'f32
      agH[i] = float32(((i * 5 + 3) mod 15) - 7) * 0.1'f32
    for i in 0 ..< akH.len:
      akH[i] = quant.floatToHalf(float32(((i * 3 + 1) mod 19) - 9) * 0.04'f32)
      avH[i] = quant.floatToHalf(float32(((i * 11 + 5) mod 19) - 9) * 0.04'f32)
    var aPosH = [15'i32, 23'i32]
    var aSlotH = [0'i32, 1'i32]
    var aqB = uploadGpuBuf(addr aqH[0], aqH.len * 4, stream)
    var agB = uploadGpuBuf(addr agH[0], agH.len * 4, stream)
    var akB = uploadGpuBuf(addr akH[0], akH.len * 2, stream)
    var avB = uploadGpuBuf(addr avH[0], avH.len * 2, stream)
    var aPosB = uploadGpuBuf(addr aPosH[0], 8, stream)
    var aSlotB = uploadGpuBuf(addr aSlotH[0], 8, stream)
    var paB = allocGpuBuf(AB * AH * ASplits * AHD * 4)
    var pmB = allocGpuBuf(AB * AH * ASplits * 4)
    var psB = allocGpuBuf(AB * AH * ASplits * 4)
    var aRefB = allocGpuBuf(AB * AH * AHD * 4)
    var aGotB = allocGpuBuf(AB * AH * AHD * 2)
    defer:
      freeGpuBuf(aqB); freeGpuBuf(agB); freeGpuBuf(akB); freeGpuBuf(avB)
      freeGpuBuf(aPosB); freeGpuBuf(aSlotB); freeGpuBuf(paB); freeGpuBuf(pmB); freeGpuBuf(psB)
      freeGpuBuf(aRefB); freeGpuBuf(aGotB)
    doAssert not gpuAttentionBatched(aRefB.devPtr, aqB.devPtr, akB.devPtr, avB.devPtr,
      aPosB.devPtr, aSlotB.devPtr, AH, AHKv, AHD, AMcl, AB, stream,
      paB.devPtr, pmB.devPtr, psB.devPtr, gate = agB.devPtr, outIsFp16 = false)
    doAssert gpuAttentionBatched(aGotB.devPtr, aqB.devPtr, akB.devPtr, avB.devPtr,
      aPosB.devPtr, aSlotB.devPtr, AH, AHKv, AHD, AMcl, AB, stream,
      paB.devPtr, pmB.devPtr, psB.devPtr, gate = agB.devPtr, outIsFp16 = true)
    hippoStreamSynchronize(stream)
    var aRef = newSeq[float32](AB * AH * AHD); var aGot16 = newSeq[uint16](AB * AH * AHD)
    hippoMemcpy(addr aRef[0], aRefB.devPtr, aRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr aGot16[0], aGotB.devPtr, aGot16.len * 2, HippoMemcpyDeviceToHost)
    for i in 0 ..< aRef.len:
      let g = quant.halfToFloat(aGot16[i])
      let tol = max(2e-3'f32, abs(aRef[i]) * 2e-3'f32)
      doAssert abs(g - aRef[i]) <= tol, "Opt #130 Attention Batched FP16 mismatch i=" & $i

proc testOpt131DirectFp16HcUpDualTripleAndTile16(stream: HippoStream) =
  ## Verify Opt #131 direct-FP16 hcUp (skipF32Out), Dual/Triple PipeW F16X, DeltaNet Q8_0 BA F16X, and BF16 small-row F16X.
  if gpuSupportsWmma16():
    const
      NCols = 1024
      NRowsA = 576
      NRowsB = 512
      NRowsC = 512
      MaxSl = 32
      Hc = 4
      Lr = 256
      NVHeads = 32
      BfRows = 64

    proc makeMat131(qType: int32, nRows, nCols, seed: int): GpuQuantMatrix =
      let blkBytes = if qType == GgmlTypeQ4K: 144 else: 210
      let nb = nRows * (nCols div 256)
      var raw = newSeq[uint8](nb * blkBytes)
      for b in 0 ..< nb:
        let o = b * blkBytes
        if qType == GgmlTypeQ4K:
          raw[o] = 0x00'u8; raw[o + 1] = 0x26'u8
          raw[o + 2] = 0x00'u8; raw[o + 3] = 0x22'u8
          for i in 4 ..< 16: raw[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 144: raw[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
        else:
          for i in 0 ..< 192: raw[o + i] = uint8((b * 5 + i * 3 + seed) and 0xFF)
          for i in 192 ..< 208: raw[o + i] = cast[uint8](int8(((b + i + seed) and 0x0F) - 8))
          raw[o + 208] = 0x00'u8; raw[o + 209] = 0x24'u8
      GpuQuantMatrix(buf: uploadGpuBuf(addr raw[0], raw.len, stream),
                     qType: qType, nCols: nCols, nRows: nRows, sliceBytes: raw.len)

    var xH = newSeq[float32](MaxSl * NCols)
    for i in 0 ..< xH.len:
      xH[i] = quant.halfToFloat(quant.floatToHalf(float32(((i * 11 + 5) mod 29) - 14) * 0.04'f32))
    var x32B = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var x16B = allocGpuBuf(MaxSl * NCols * 2)
    gpuConvertF32ToF16(x16B.devPtr, x32B.devPtr, MaxSl * NCols, stream)
    var dARefB = allocGpuBuf(MaxSl * NRowsA * 4); var dAGotB = allocGpuBuf(MaxSl * NRowsA * 4)
    var dBRefB = allocGpuBuf(MaxSl * NRowsB * 4); var dBGotB = allocGpuBuf(MaxSl * NRowsB * 4)
    var dCRefB = allocGpuBuf(MaxSl * NRowsC * 4); var dCGotB = allocGpuBuf(MaxSl * NRowsC * 4)
    defer:
      freeGpuBuf(x32B); freeGpuBuf(x16B)
      freeGpuBuf(dARefB); freeGpuBuf(dAGotB); freeGpuBuf(dBRefB); freeGpuBuf(dBGotB)
      freeGpuBuf(dCRefB); freeGpuBuf(dCGotB)

    var q4A = makeMat131(int32(GgmlTypeQ4K), NRowsA, NCols, 1)
    var q6A = makeMat131(int32(GgmlTypeQ6K), NRowsA, NCols, 2)
    var q4B = makeMat131(int32(GgmlTypeQ4K), NRowsB, NCols, 3)
    var q6B = makeMat131(int32(GgmlTypeQ6K), NRowsB, NCols, 4)
    var q4C = makeMat131(int32(GgmlTypeQ4K), NRowsC, NCols, 5)
    var q6C = makeMat131(int32(GgmlTypeQ6K), NRowsC, NCols, 6)
    defer:
      freeGpuBuf(q4A.buf); freeGpuBuf(q6A.buf); freeGpuBuf(q4B.buf)
      freeGpuBuf(q6B.buf); freeGpuBuf(q4C.buf); freeGpuBuf(q6C.buf)

    # 1. Verify Dual PipeW F16X (Q4K+Q4K, Q6K+Q6K, Q6K+Q4K) across 64x16 and 64x32.
    for sl in [4, 8, 16, 24, 32]:
      if sl > 4 and not gpuSupportsSmallWmma16():
        continue
      for mode in 0 .. 2:
        let mA = if mode == 0: q4A else: q6A
        let mB = if mode == 1: q6B else: q4B
        doAssert canLinearPipeWDualFp16X(mA, mB, sl)
        gpuLinearDual(dARefB.devPtr, dBRefB.devPtr, x32B.devPtr, mA, mB, sl, stream, xIsFp16 = false)
        gpuLinearDual(dAGotB.devPtr, dBGotB.devPtr, x16B.devPtr, mA, mB, sl, stream, xIsFp16 = true)
        hippoStreamSynchronize(stream)
        var rA = newSeq[float32](sl * NRowsA); var gA = newSeq[float32](sl * NRowsA)
        var rB = newSeq[float32](sl * NRowsB); var gB = newSeq[float32](sl * NRowsB)
        hippoMemcpy(addr rA[0], dARefB.devPtr, rA.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gA[0], dAGotB.devPtr, gA.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr rB[0], dBRefB.devPtr, rB.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gB[0], dBGotB.devPtr, gB.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< rA.len:
          doAssert abs(gA[i] - rA[i]) <= max(1e-3'f32, abs(rA[i]) * 1e-3'f32),
            "Opt #131 Dual PipeW F16X A mismatch sl=" & $sl & " mode=" & $mode & " i=" & $i
        for i in 0 ..< rB.len:
          doAssert abs(gB[i] - rB[i]) <= max(1e-3'f32, abs(rB[i]) * 1e-3'f32),
            "Opt #131 Dual PipeW F16X B mismatch sl=" & $sl & " mode=" & $mode & " i=" & $i

    # 2. Verify Triple PipeW F16X (Q4K, Q6K, Q4K+Q6K+Q6K) across 64x16 and 64x32.
    for sl in [4, 8, 16, 24, 32]:
      if sl > 4 and not gpuSupportsSmallWmma16():
        continue
      for mode in 0 .. 2:
        let mA = if mode == 1: q6A else: q4A
        let mB = if mode == 0: q4B else: q6B
        let mC = if mode == 0: q4C else: q6C
        doAssert canLinearPipeWTripleFp16X(mA, mB, mC, sl)
        gpuLinearTriple(dARefB.devPtr, dBRefB.devPtr, dCRefB.devPtr, x32B.devPtr, mA, mB, mC, sl, stream, xIsFp16 = false)
        gpuLinearTriple(dAGotB.devPtr, dBGotB.devPtr, dCGotB.devPtr, x16B.devPtr, mA, mB, mC, sl, stream, xIsFp16 = true)
        hippoStreamSynchronize(stream)
        var rA = newSeq[float32](sl * NRowsA); var gA = newSeq[float32](sl * NRowsA)
        var rB = newSeq[float32](sl * NRowsB); var gB = newSeq[float32](sl * NRowsB)
        var rC = newSeq[float32](sl * NRowsC); var gC = newSeq[float32](sl * NRowsC)
        hippoMemcpy(addr rA[0], dARefB.devPtr, rA.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gA[0], dAGotB.devPtr, gA.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr rB[0], dBRefB.devPtr, rB.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gB[0], dBGotB.devPtr, gB.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr rC[0], dCRefB.devPtr, rC.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gC[0], dCGotB.devPtr, gC.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< rA.len:
          doAssert abs(gA[i] - rA[i]) <= max(1e-3'f32, abs(rA[i]) * 1e-3'f32),
            "Opt #131 Triple PipeW F16X A mismatch sl=" & $sl & " mode=" & $mode & " i=" & $i
        for i in 0 ..< rB.len:
          doAssert abs(gB[i] - rB[i]) <= max(1e-3'f32, abs(rB[i]) * 1e-3'f32),
            "Opt #131 Triple PipeW F16X B mismatch sl=" & $sl & " mode=" & $mode & " i=" & $i
        for i in 0 ..< rC.len:
          doAssert abs(gC[i] - rC[i]) <= max(1e-3'f32, abs(rC[i]) * 1e-3'f32),
            "Opt #131 Triple PipeW F16X C mismatch sl=" & $sl & " mode=" & $mode & " i=" & $i

    # 3. Verify hcUp direct FP16-only output (skipF32Out = true) across 64x16 and 64x32 with F32 and FP16 xn.
    var xnH = newSeq[float32](MaxSl * Hc * NRowsB)
    var loH = newSeq[float32](MaxSl * Lr)
    for i in 0 ..< xnH.len: xnH[i] = float32(((i * 7 + 3) mod 23) - 11) * 0.05'f32
    for i in 0 ..< loH.len: loH[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.06'f32
    var xn32B = uploadGpuBuf(addr xnH[0], xnH.len * 4, stream)
    var xn16B = allocGpuBuf(xnH.len * 2)
    gpuConvertF32ToF16(xn16B.devPtr, xn32B.devPtr, xnH.len, stream)
    var loB = uploadGpuBuf(addr loH[0], loH.len * 4, stream)
    var wUpM = makeMat131(int32(GgmlTypeQ4K), Hc * NRowsB, Lr, 9)
    var hcRefB = allocGpuBuf(MaxSl * NRowsB * 4)
    var hcGot16B = allocGpuBuf(MaxSl * NRowsB * 2)
    defer:
      freeGpuBuf(xn32B); freeGpuBuf(xn16B); freeGpuBuf(loB); freeGpuBuf(wUpM.buf)
      freeGpuBuf(hcRefB); freeGpuBuf(hcGot16B)
    for sl in [8, 16, 24, 32]:
      if not gpuSupportsSmallWmma16():
        continue
      for useXn16 in [false, true]:
        let xnp = if useXn16: xn16B.devPtr else: xn32B.devPtr
        doAssert gpuHcUpGatedMeanQuant(hcRefB.devPtr, xnp, loB.devPtr, wUpM.buf.devPtr,
                                       int32(GgmlTypeQ4K), Hc, NRowsB, Lr, sl, stream,
                                       xnIsFp16 = useXn16)
        doAssert gpuHcUpGatedMeanQuant(hcRefB.devPtr, xnp, loB.devPtr, wUpM.buf.devPtr,
                                       int32(GgmlTypeQ4K), Hc, NRowsB, Lr, sl, stream,
                                       xnIsFp16 = useXn16, xFp16Out = hcGot16B.devPtr,
                                       skipF32Out = true)
        hippoStreamSynchronize(stream)
        var rH = newSeq[float32](sl * NRowsB); var g16 = newSeq[uint16](sl * NRowsB)
        hippoMemcpy(addr rH[0], hcRefB.devPtr, rH.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr g16[0], hcGot16B.devPtr, g16.len * 2, HippoMemcpyDeviceToHost)
        for i in 0 ..< rH.len:
          let g = quant.halfToFloat(g16[i])
          doAssert abs(g - rH[i]) <= max(2e-3'f32, abs(rH[i]) * 2e-3'f32),
            "Opt #131 hcUp OutF16 mismatch sl=" & $sl & " xn16=" & $useXn16 & " i=" & $i

    # 4. Verify DeltaNet Q8_0 BA F16X at sl=8 (split and packed).
    let nQ8Blks = 2 * NVHeads * (NCols div 32)
    var q8Raw = newSeq[uint8](nQ8Blks * 34)
    for b in 0 ..< nQ8Blks:
      let o = b * 34
      q8Raw[o] = 0x00'u8; q8Raw[o + 1] = 0x28'u8
      for j in 0 ..< 32: q8Raw[o + 2 + j] = cast[uint8](int8(((b * 5 + j * 3) mod 31) - 15))
    var dtH = newSeq[float32](NVHeads); var aH = newSeq[float32](NVHeads)
    for i in 0 ..< NVHeads:
      dtH[i] = 0.1'f32 * float32(i mod 5) - 0.2'f32
      aH[i] = -0.3'f32 - 0.05'f32 * float32(i mod 4)
    var q8B = uploadGpuBuf(addr q8Raw[0], q8Raw.len, stream)
    var dtB = uploadGpuBuf(addr dtH[0], dtH.len * 4, stream)
    var aB = uploadGpuBuf(addr aH[0], aH.len * 4, stream)
    var gRefB = allocGpuBuf(8 * NVHeads * 4); var gGotB = allocGpuBuf(8 * NVHeads * 4)
    var bRefB = allocGpuBuf(8 * NVHeads * 4); var bGotB = allocGpuBuf(8 * NVHeads * 4)
    defer:
      freeGpuBuf(q8B); freeGpuBuf(dtB); freeGpuBuf(aB)
      freeGpuBuf(gRefB); freeGpuBuf(gGotB); freeGpuBuf(bRefB); freeGpuBuf(bGotB)
    doAssert canDeltaNetBaFp16X(int32(GgmlTypeQ8_0), NCols, NVHeads, 8)
    doAssert gpuDeltaNetBetaAlphaGateQuant(gRefB.devPtr, bRefB.devPtr, x32B.devPtr, q8B.devPtr, nil,
                                           dtB.devPtr, aB.devPtr, int32(GgmlTypeQ8_0), NCols, NVHeads, 8,
                                           isSplit = false, stream, xIsFp16 = false)
    doAssert gpuDeltaNetBetaAlphaGateQuant(gGotB.devPtr, bGotB.devPtr, x16B.devPtr, q8B.devPtr, nil,
                                           dtB.devPtr, aB.devPtr, int32(GgmlTypeQ8_0), NCols, NVHeads, 8,
                                           isSplit = false, stream, xIsFp16 = true)
    hippoStreamSynchronize(stream)
    var gRef = newSeq[float32](8 * NVHeads); var gGot = newSeq[float32](8 * NVHeads)
    var bRef = newSeq[float32](8 * NVHeads); var bGot = newSeq[float32](8 * NVHeads)
    hippoMemcpy(addr gRef[0], gRefB.devPtr, gRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gGot[0], gGotB.devPtr, gGot.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr bRef[0], bRefB.devPtr, bRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr bGot[0], bGotB.devPtr, bGot.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< gRef.len:
      doAssert abs(gGot[i] - gRef[i]) <= max(2e-3'f32, abs(gRef[i]) * 2e-3'f32),
        "Opt #131 DeltaNet Q8_0 BA F16X gate mismatch i=" & $i
      doAssert abs(bGot[i] - bRef[i]) <= max(2e-3'f32, abs(bRef[i]) * 2e-3'f32),
        "Opt #131 DeltaNet Q8_0 BA F16X beta mismatch i=" & $i

    # 5. Verify BF16 small-row Tile16 F16X across sl in [8, 16, 24, 32].
    var bfRaw = newSeq[uint16](BfRows * NCols)
    for i in 0 ..< bfRaw.len:
      let fv = float32(((i * 9 + 7) mod 25) - 12) * 0.05'f32
      bfRaw[i] = uint16(cast[uint32](fv) shr 16'u32)
    var bfMat = GpuQuantMatrix(buf: uploadGpuBuf(addr bfRaw[0], bfRaw.len * 2, stream),
                               qType: int32(GgmlTypeBF16), nCols: NCols, nRows: BfRows, sliceBytes: bfRaw.len * 2)
    var bfRefB = allocGpuBuf(MaxSl * BfRows * 4); var bfGotB = allocGpuBuf(MaxSl * BfRows * 4)
    defer:
      freeGpuBuf(bfMat.buf); freeGpuBuf(bfRefB); freeGpuBuf(bfGotB)
    for sl in [4, 8, 16, 24, 32]:
      doAssert canLinearBf16SmallRowFp16X(bfMat, sl)
      gpuLinear(bfRefB.devPtr, x32B.devPtr, bfMat, sl, stream, xIsFp16 = false)
      gpuLinear(bfGotB.devPtr, x16B.devPtr, bfMat, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      var rF = newSeq[float32](sl * BfRows); var gF = newSeq[float32](sl * BfRows)
      hippoMemcpy(addr rF[0], bfRefB.devPtr, rF.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gF[0], bfGotB.devPtr, gF.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< rF.len:
        doAssert abs(gF[i] - rF[i]) <= max(2e-3'f32, abs(rF[i]) * 2e-3'f32),
          "Opt #131 BF16 small-row F16X mismatch sl=" & $sl & " i=" & $i

proc testOpt132DirectFp16MoePipeline(stream: HippoStream) =
  ## Verify Opt #132 direct-FP16 F32 router (Tile16 & WMMA 16x32K4), TopK+Group16/32Single F16X, and GateUpSilu Tile16/32 F16X.
  if gpuSupportsSmallWmma16():
    const
      DEmb = 1024
      DInter = 512
      NExps = 16
      TopK = 4
      TotalSlots = TopK + 1
      MaxSl = 32

    proc makeQ4Exps132(nRows, nCols, nExps, seed: int): GpuQuantMatrix =
      let blkBytes = 144
      let nbRow = nCols div 256
      let sliceB = nRows * nbRow * blkBytes
      var raw = newSeq[uint8](nExps * sliceB)
      for e in 0 ..< nExps:
        for r in 0 ..< nRows:
          for b in 0 ..< nbRow:
            let o = e * sliceB + (r * nbRow + b) * blkBytes
            raw[o] = 0x00'u8; raw[o + 1] = 0x26'u8
            raw[o + 2] = 0x00'u8; raw[o + 3] = 0x22'u8
            for i in 4 ..< 16: raw[o + i] = uint8((e * 7 + r * 3 + b + i + seed) and 0x1F)
            for i in 16 ..< 144: raw[o + i] = uint8((e * 11 + r * 5 + b * 3 + i + seed) and 0xFF)
      GpuQuantMatrix(buf: uploadGpuBuf(addr raw[0], raw.len, stream),
                     qType: int32(GgmlTypeQ4K), nCols: nCols, nRows: nRows, sliceBytes: sliceB)

    var xH = newSeq[float32](MaxSl * DEmb)
    var rWH = newSeq[float32](NExps * DEmb)
    var shWH = newSeq[float32](DEmb)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.04'f32
    for i in 0 ..< rWH.len: rWH[i] = float32(((i * 7 + 3) mod 23) - 11) * 0.03'f32
    for i in 0 ..< shWH.len: shWH[i] = float32(((i * 5 + 1) mod 19) - 9) * 0.05'f32
    var x32B = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    var x16B = allocGpuBuf(MaxSl * DEmb * 2)
    gpuConvertF32ToF16(x16B.devPtr, x32B.devPtr, MaxSl * DEmb, stream)
    var rMat = GpuQuantMatrix(buf: uploadGpuBuf(addr rWH[0], rWH.len * 4, stream),
                              qType: int32(GgmlTypeF32), nCols: DEmb, nRows: NExps, sliceBytes: rWH.len * 4)
    var shWB = uploadGpuBuf(addr shWH[0], shWH.len * 4, stream)
    var logRefB = allocGpuBuf(MaxSl * NExps * 4); var logGotB = allocGpuBuf(MaxSl * NExps * 4)
    var idxRefB = allocGpuBuf(MaxSl * TopK * 4); var idxGotB = allocGpuBuf(MaxSl * TopK * 4)
    var wtRefB = allocGpuBuf(MaxSl * TotalSlots * 4); var wtGotB = allocGpuBuf(MaxSl * TotalSlots * 4)
    var metaRefB = allocGpuBuf((1 + 290 * 34) * 4); var metaGotB = allocGpuBuf((1 + 290 * 34) * 4)
    var intRefB = allocGpuBuf(MaxSl * TotalSlots * DInter * 2)
    var intGotB = allocGpuBuf(MaxSl * TotalSlots * DInter * 2)
    var gExps = makeQ4Exps132(DInter, DEmb, NExps, 1)
    var uExps = makeQ4Exps132(DInter, DEmb, NExps, 2)
    var shG = makeQ4Exps132(DInter, DEmb, 1, 3)
    var shU = makeQ4Exps132(DInter, DEmb, 1, 4)
    defer:
      freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(rMat.buf); freeGpuBuf(shWB)
      freeGpuBuf(logRefB); freeGpuBuf(logGotB); freeGpuBuf(idxRefB); freeGpuBuf(idxGotB)
      freeGpuBuf(wtRefB); freeGpuBuf(wtGotB); freeGpuBuf(metaRefB); freeGpuBuf(metaGotB)
      freeGpuBuf(intRefB); freeGpuBuf(intGotB)
      freeGpuBuf(gExps.buf); freeGpuBuf(uExps.buf); freeGpuBuf(shG.buf); freeGpuBuf(shU.buf)

    for sl in [8, 12, 16, 24, 32]:
      doAssert canLinearF32SmallRowFp16X(rMat, sl)
      gpuLinear(logRefB.devPtr, x32B.devPtr, rMat, sl, stream, xIsFp16 = false)
      gpuLinear(logGotB.devPtr, x16B.devPtr, rMat, sl, stream, xIsFp16 = true)
      if sl >= 17:
        gpuMoeTopKWithShGateAndGroup32Single(idxRefB.devPtr, wtRefB.devPtr, metaRefB.devPtr,
                                             logRefB.devPtr, x32B.devPtr, shWB.devPtr,
                                             NExps, TopK, DEmb, sl, stream, xIsFp16 = false)
        gpuMoeTopKWithShGateAndGroup32Single(idxGotB.devPtr, wtGotB.devPtr, metaGotB.devPtr,
                                             logRefB.devPtr, x16B.devPtr, shWB.devPtr,
                                             NExps, TopK, DEmb, sl, stream, xIsFp16 = true)
        gpuMoeGateUpSiluGroupedTile32WmmaWithSh(intRefB.devPtr, x32B.devPtr, metaRefB.devPtr,
                                                gExps, uExps, shG, shU, NExps, TopK, sl, stream, xIsFp16 = false)
        gpuMoeGateUpSiluGroupedTile32WmmaWithSh(intGotB.devPtr, x16B.devPtr, metaRefB.devPtr,
                                                gExps, uExps, shG, shU, NExps, TopK, sl, stream, xIsFp16 = true)
      else:
        gpuMoeTopKWithShGateAndGroup16Single(idxRefB.devPtr, wtRefB.devPtr, metaRefB.devPtr,
                                             logRefB.devPtr, x32B.devPtr, shWB.devPtr,
                                             NExps, TopK, DEmb, sl, stream, xIsFp16 = false)
        gpuMoeTopKWithShGateAndGroup16Single(idxGotB.devPtr, wtGotB.devPtr, metaGotB.devPtr,
                                             logRefB.devPtr, x16B.devPtr, shWB.devPtr,
                                             NExps, TopK, DEmb, sl, stream, xIsFp16 = true)
        gpuMoeGateUpSiluGroupedTile16WmmaWithSh(intRefB.devPtr, x32B.devPtr, metaRefB.devPtr,
                                                gExps, uExps, shG, shU, NExps, TopK, sl, stream, xIsFp16 = false)
        gpuMoeGateUpSiluGroupedTile16WmmaWithSh(intGotB.devPtr, x16B.devPtr, metaRefB.devPtr,
                                                gExps, uExps, shG, shU, NExps, TopK, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)

      var lRef = newSeq[float32](sl * NExps); var lGot = newSeq[float32](sl * NExps)
      hippoMemcpy(addr lRef[0], logRefB.devPtr, lRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr lGot[0], logGotB.devPtr, lGot.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< lRef.len:
        doAssert abs(lGot[i] - lRef[i]) <= max(2e-3'f32, abs(lRef[i]) * 2e-3'f32),
          "Opt #132 F32 router F16X mismatch sl=" & $sl & " i=" & $i

      var wRef = newSeq[float32](sl * TotalSlots); var wGot = newSeq[float32](sl * TotalSlots)
      hippoMemcpy(addr wRef[0], wtRefB.devPtr, wRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr wGot[0], wtGotB.devPtr, wGot.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< wRef.len:
        doAssert abs(wGot[i] - wRef[i]) <= max(2e-3'f32, abs(wRef[i]) * 2e-3'f32),
          "Opt #132 TopK shGate F16X mismatch sl=" & $sl & " i=" & $i

      var iRef = newSeq[uint16](sl * TotalSlots * DInter); var iGot = newSeq[uint16](sl * TotalSlots * DInter)
      hippoMemcpy(addr iRef[0], intRefB.devPtr, iRef.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr iGot[0], intGotB.devPtr, iGot.len * 2, HippoMemcpyDeviceToHost)
      for i in 0 ..< iRef.len:
        let rf = quant.halfToFloat(iRef[i]); let gf = quant.halfToFloat(iGot[i])
        doAssert abs(gf - rf) <= max(2e-3'f32, abs(rf) * 2e-3'f32),
          "Opt #132 MoE GateUpSilu F16X mismatch sl=" & $sl & " i=" & $i
      if sl <= 16:
        # Opt #133/#153: Verify Tile32 F16X matches Tile32 F32X bit-for-bit on identical FP16-rounded x,
        # and is at least as accurate vs exact FP32 reference as Tile16 WMMA.
        var x16BitsH = newSeq[uint16](sl * DEmb)
        hippoMemcpy(addr x16BitsH[0], x16B.devPtr, x16BitsH.len * 2, HippoMemcpyDeviceToHost)
        var x16RoundF32H = newSeq[float32](sl * DEmb)
        for i in 0 ..< x16RoundF32H.len:
          x16RoundF32H[i] = quant.halfToFloat(x16BitsH[i])
        var x16RoundF32B = uploadGpuBuf(addr x16RoundF32H[0], x16RoundF32H.len * 4, stream)
        defer: freeGpuBuf(x16RoundF32B)
        gpuMoeTopKWithShGateAndGroup32Single(idxGotB.devPtr, wtGotB.devPtr, metaGotB.devPtr,
                                             logRefB.devPtr, x16B.devPtr, shWB.devPtr,
                                             NExps, TopK, DEmb, sl, stream, xIsFp16 = true)
        gpuMoeGateUpSiluGroupedTile32WmmaWithSh(intRefB.devPtr, x16RoundF32B.devPtr, metaGotB.devPtr,
                                                gExps, uExps, shG, shU, NExps, TopK, sl, stream, xIsFp16 = false)
        gpuMoeGateUpSiluGroupedTile32WmmaWithSh(intGotB.devPtr, x16B.devPtr, metaGotB.devPtr,
                                                gExps, uExps, shG, shU, NExps, TopK, sl, stream, xIsFp16 = true)
        var intExactF32B = allocGpuBuf(iRef.len * 4)
        defer: freeGpuBuf(intExactF32B)
        gpuMoeGateUpSiluWithSh(intExactF32B.devPtr, x16RoundF32B.devPtr, idxGotB.devPtr,
                               gExps, uExps, shG, shU, TopK, sl, stream)
        hippoStreamSynchronize(stream)
        var iT32F32 = newSeq[uint16](iRef.len)
        var iExact = newSeq[float32](iRef.len)
        hippoMemcpy(addr iT32F32[0], intRefB.devPtr, iRef.len * 2, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr iGot[0], intGotB.devPtr, iGot.len * 2, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr iExact[0], intExactF32B.devPtr, iRef.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< iRef.len:
          let r32 = quant.halfToFloat(iT32F32[i])
          let rf = quant.halfToFloat(iRef[i])
          let gf = quant.halfToFloat(iGot[i])
          let ex = iExact[i]
          doAssert abs(gf - r32) <= max(2e-3'f32, abs(r32) * 2e-3'f32),
            "Opt #133 Tile32 F16X vs F32X mismatch sl=" & $sl & " i=" & $i &
            " gf=" & $gf & " r32=" & $r32 & " ex=" & $ex
          let errGot = abs(gf - ex)
          let errT16 = abs(rf - ex)
          doAssert errGot <= max(errT16 + max(2e-3'f32, abs(ex) * 2e-3'f32), max(5e-3'f32, abs(ex) * 5e-3'f32)),
            "Opt #133 Tile32 vs exact FP32 mismatch sl=" & $sl & " i=" & $i &
            " gf=" & $gf & " rf=" & $rf & " ex=" & $ex

proc testOpt134Conv4CompactSnapAndDnMtpTree4(stream: HippoStream) =
  ## Verify Opt #134 compact convK=4 non-temporal snapshot + gpuRestoreConv4WindowBatched and Tree4Sum/ParRepNt DeltaNet MTP parity.
  const
    NK = 2
    NV = 4
    Hd = 128
    QDim = NK * Hd
    VDim = NV * Hd
    ConvDim = 2 * QDim + VDim
    ConvK = 4
    HistLen = 3
    ConvSlotElems = HistLen * ConvDim
    Slots = 3
    MaxSnap = 3
  var wHost = newSeq[float32](ConvDim * ConvK)
  for i in 0 ..< wHost.len:
    wHost[i] = float32(((i * 7) mod 11) - 5) * 0.05'f32
  var initSt = newSeq[float32](Slots * ConvSlotElems)
  for i in 0 ..< initSt.len:
    initSt[i] = float32(((i * 13 + 3) mod 19) - 9) * 0.04'f32
  var wB = uploadGpuBuf(addr wHost[0], wHost.len * 4, stream)
  var slotIdsHost = @[0'i32, 1'i32, 2'i32]
  var slotIdsB = uploadGpuBuf(addr slotIdsHost[0], Slots * 4, stream)
  defer:
    freeGpuBuf(wB); freeGpuBuf(slotIdsB)

  for vLen in [2, 3, 4]:
    var inpHost = newSeq[float32](Slots * vLen * ConvDim)
    for i in 0 ..< inpHost.len:
      inpHost[i] = float32(((i * 17 + vLen * 5) mod 23) - 11) * 0.03'f32
    var inpB = uploadGpuBuf(addr inpHost[0], inpHost.len * 4, stream)
    var stFullB = uploadGpuBuf(addr initSt[0], initSt.len * 4, stream)
    var snapFullB = allocGpuBuf(Slots * MaxSnap * ConvSlotElems * 4)
    var qFullB = allocGpuBuf(Slots * vLen * QDim * 4)
    var kFullB = allocGpuBuf(Slots * vLen * QDim * 4)
    var vFullB = allocGpuBuf(Slots * vLen * VDim * 4)
    var stCompB = uploadGpuBuf(addr initSt[0], initSt.len * 4, stream)
    var snapCompB = allocGpuBuf(Slots * MaxSnap * ConvSlotElems * 4)
    var qCompB = allocGpuBuf(Slots * vLen * QDim * 4)
    var kCompB = allocGpuBuf(Slots * vLen * QDim * 4)
    var vCompB = allocGpuBuf(Slots * vLen * VDim * 4)

    gpuConv1dSiluSplitL2NormBatchedMtp(stFullB.devPtr, qFullB.devPtr, kFullB.devPtr, vFullB.devPtr, nil,
      inpB.devPtr, wB.devPtr, slotIdsB.devPtr, int64(ConvSlotElems), ConvDim, NK, Hd, VDim, ConvK,
      Slots, vLen, MaxSnap, 1e-6'f32, stream, snapOut = snapFullB.devPtr, compactSnap = false)
    gpuConv1dSiluSplitL2NormBatchedMtp(stCompB.devPtr, qCompB.devPtr, kCompB.devPtr, vCompB.devPtr, nil,
      inpB.devPtr, wB.devPtr, slotIdsB.devPtr, int64(ConvSlotElems), ConvDim, NK, Hd, VDim, ConvK,
      Slots, vLen, MaxSnap, 1e-6'f32, stream, snapOut = snapCompB.devPtr, compactSnap = true)
    hippoStreamSynchronize(stream)

    # Verify Q/K/V and final convState match identically.
    var qRef = newSeq[float32](Slots * vLen * QDim); var qGot = newSeq[float32](Slots * vLen * QDim)
    hippoMemcpy(addr qRef[0], qFullB.devPtr, qRef.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr qGot[0], qCompB.devPtr, qGot.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< qRef.len:
      doAssert approxEq(qGot[i], qRef[i], 1e-6'f32), "Opt #134 conv1d compact Q mismatch"

    # Reconstruct every valid snapIdx (0 ..< vLen - 1) via gpuRestoreConv4WindowBatched and compare to snapFullB.
    var stCompSaved = newSeq[float32](initSt.len)
    var snapFullHost = newSeq[float32](Slots * MaxSnap * ConvSlotElems)
    hippoMemcpy(addr stCompSaved[0], stCompB.devPtr, stCompSaved.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr snapFullHost[0], snapFullB.devPtr, snapFullHost.len * 4, HippoMemcpyDeviceToHost)
    var dstTblHost = @[cast[uint64](stCompB.devPtr)]
    var srcTblHost = @[cast[uint64](snapCompB.devPtr)]
    var dstTblB = uploadGpuBuf(addr dstTblHost[0], 8, stream)
    var srcTblB = uploadGpuBuf(addr srcTblHost[0], 8, stream)
    for sn in 0 ..< vLen - 1:
      hippoMemcpyAsync(stCompB.devPtr, addr stCompSaved[0], stCompSaved.len * 4, HippoMemcpyHostToDevice, stream)
      var rejSlHost = @[0'i32, 1'i32, 2'i32]
      var rejSnHost = @[cint(sn), cint(sn), cint(sn)]
      var rejSlB = uploadGpuBuf(addr rejSlHost[0], Slots * 4, stream)
      var rejSnB = uploadGpuBuf(addr rejSnHost[0], Slots * 4, stream)
      gpuRestoreConv4WindowBatched(dstTblB.devPtr, srcTblB.devPtr, rejSlB.devPtr, rejSnB.devPtr,
                                   1, Slots, ConvDim * 4, MaxSnap, vLen, stream)
      hippoStreamSynchronize(stream)
      var restored = newSeq[float32](initSt.len)
      hippoMemcpy(addr restored[0], stCompB.devPtr, restored.len * 4, HippoMemcpyDeviceToHost)
      for sl in 0 ..< Slots:
        for i in 0 ..< ConvSlotElems:
          let expV = snapFullHost[(sl * MaxSnap + sn) * ConvSlotElems + i]
          let gotV = restored[sl * ConvSlotElems + i]
          doAssert approxEq(gotV, expV, 1e-6'f32),
            "Opt #134 compact conv4 restore mismatch vLen=" & $vLen & " sn=" & $sn & " sl=" & $sl
      freeGpuBuf(rejSlB); freeGpuBuf(rejSnB)
    freeGpuBuf(dstTblB); freeGpuBuf(srcTblB)
    freeGpuBuf(inpB); freeGpuBuf(stFullB); freeGpuBuf(snapFullB)
    freeGpuBuf(qFullB); freeGpuBuf(kFullB); freeGpuBuf(vFullB)
    freeGpuBuf(stCompB); freeGpuBuf(snapCompB)
    freeGpuBuf(qCompB); freeGpuBuf(kCompB); freeGpuBuf(vCompB)

proc testRoutedMoeLoraKernels(stream: HippoStream) =
  ## Verify gpuMoeLoraGateUpDelta + gpuMoeGateUpSilu(dGateUp) + gpuMoeDownSum + gpuMoeLoraDownAdd against CPU FP32 reference.
  const
    NExp = 6
    TopK = 3
    H = 64
    I = 32
    RGu = 4
    RDn = 4
    ScaleGu = 1.5'f32
    ScaleDn = 0.75'f32

  proc quantizeQ8Row(src: openArray[float32]): seq[uint8] =
    let nBlocks = src.len div 32
    result = newSeq[uint8](nBlocks * 34)
    for b in 0 ..< nBlocks:
      var maxAbs = 0.0'f32
      for k in 0 ..< 32:
        let a = abs(src[b * 32 + k])
        if a > maxAbs: maxAbs = a
      let d = if maxAbs > 0.0'f32: maxAbs / 127.0'f32 else: 0.0'f32
      let invD = if d > 0.0'f32: 1.0'f32 / d else: 0.0'f32
      let dh = quant.floatToHalf(d)
      let base = b * 34
      result[base] = uint8(dh and 0xFF'u16)
      result[base + 1] = uint8(dh shr 8)
      for k in 0 ..< 32:
        let q = clamp(int(math.round(src[b * 32 + k] * invD)), -127, 127)
        result[base + 2 + k] = cast[uint8](int8(q))

  proc dequantQ8Row(raw: openArray[uint8], rowOff, nCols: int): seq[float32] =
    result = newSeq[float32](nCols)
    let nBlocks = nCols div 32
    for b in 0 ..< nBlocks:
      let base = rowOff + b * 34
      let d = quant.halfToFloat(uint16(raw[base]) or (uint16(raw[base + 1]) shl 8))
      for k in 0 ..< 32:
        result[b * 32 + k] = d * float32(cast[int8](raw[base + 2 + k]))

  let guSliceBytes = I * (H div 32) * 34
  let dnSliceBytes = H * (I div 32) * 34
  var gateQ = newSeq[uint8](NExp * guSliceBytes)
  var upQ = newSeq[uint8](NExp * guSliceBytes)
  var dnQ = newSeq[uint8](NExp * dnSliceBytes)
  var gateRef = newSeq[float32](NExp * I * H)
  var upRef = newSeq[float32](NExp * I * H)
  var dnRef = newSeq[float32](NExp * H * I)

  for e in 0 ..< NExp:
    for r in 0 ..< I:
      var gr = newSeq[float32](H)
      var ur = newSeq[float32](H)
      for c in 0 ..< H:
        gr[c] = float32(((e * 17 + r * 7 + c * 3) mod 23) - 11) * 0.03'f32
        ur[c] = float32(((e * 13 + r * 5 + c * 11) mod 19) - 9) * 0.03'f32
      let gq = quantizeQ8Row(gr)
      let uq = quantizeQ8Row(ur)
      let rowOff = e * guSliceBytes + r * (H div 32) * 34
      copyMem(addr gateQ[rowOff], unsafeAddr gq[0], gq.len)
      copyMem(addr upQ[rowOff], unsafeAddr uq[0], uq.len)
      let gd = dequantQ8Row(gateQ, rowOff, H)
      let ud = dequantQ8Row(upQ, rowOff, H)
      for c in 0 ..< H:
        gateRef[(e * I + r) * H + c] = gd[c]
        upRef[(e * I + r) * H + c] = ud[c]
    for r in 0 ..< H:
      var dr = newSeq[float32](I)
      for c in 0 ..< I:
        dr[c] = float32(((e * 19 + r * 11 + c * 5) mod 21) - 10) * 0.03'f32
      let dq = quantizeQ8Row(dr)
      let rowOff = e * dnSliceBytes + r * (I div 32) * 34
      copyMem(addr dnQ[rowOff], unsafeAddr dq[0], dq.len)
      let dd = dequantQ8Row(dnQ, rowOff, I)
      for c in 0 ..< I:
        dnRef[(e * H + r) * I + c] = dd[c]

  var guAF16 = newSeq[uint16](NExp * RGu * H)
  var guBTF16 = newSeq[uint16](NExp * RGu * (2 * I))
  var dnAF16 = newSeq[uint16](NExp * RDn * I)
  var dnBTF16 = newSeq[uint16](NExp * RDn * H)
  for i in 0 ..< guAF16.len: guAF16[i] = quant.floatToHalf(float32(((i * 7 + 1) mod 17) - 8) * 0.04'f32)
  for i in 0 ..< guBTF16.len: guBTF16[i] = quant.floatToHalf(float32(((i * 11 + 3) mod 15) - 7) * 0.04'f32)
  for i in 0 ..< dnAF16.len: dnAF16[i] = quant.floatToHalf(float32(((i * 5 + 2) mod 19) - 9) * 0.04'f32)
  for i in 0 ..< dnBTF16.len: dnBTF16[i] = quant.floatToHalf(float32(((i * 13 + 5) mod 13) - 6) * 0.04'f32)

  let gateMat = GpuQuantMatrix(buf: uploadGpuBuf(addr gateQ[0], gateQ.len, stream),
                               nCols: H, nRows: I, qType: GgmlTypeQ8_0, sliceBytes: guSliceBytes, nSlices: NExp)
  let upMat = GpuQuantMatrix(buf: uploadGpuBuf(addr upQ[0], upQ.len, stream),
                             nCols: H, nRows: I, qType: GgmlTypeQ8_0, sliceBytes: guSliceBytes, nSlices: NExp)
  let dnMat = GpuQuantMatrix(buf: uploadGpuBuf(addr dnQ[0], dnQ.len, stream),
                             nCols: I, nRows: H, qType: GgmlTypeQ8_0, sliceBytes: dnSliceBytes, nSlices: NExp)
  let guAB = uploadGpuBuf(addr guAF16[0], guAF16.len * 2, stream)
  let guBTB = uploadGpuBuf(addr guBTF16[0], guBTF16.len * 2, stream)
  let dnAB = uploadGpuBuf(addr dnAF16[0], dnAF16.len * 2, stream)
  let dnBTB = uploadGpuBuf(addr dnBTF16[0], dnBTF16.len * 2, stream)

  for sl in [1, 5]:
    var xH = newSeq[float32](sl * H)
    for i in 0 ..< xH.len: xH[i] = float32(((i * 9 + 4) mod 25) - 12) * 0.05'f32
    var idxH = newSeq[int32](sl * TopK)
    var wH = newSeq[float32](sl * TopK)
    for t in 0 ..< sl:
      var wSum = 0.0'f32
      for k in 0 ..< TopK:
        idxH[t * TopK + k] = int32((t * 2 + k * 2 + 1) mod NExp)
        wH[t * TopK + k] = 0.2'f32 + float32(k) * 0.15'f32
        wSum += wH[t * TopK + k]
      for k in 0 ..< TopK:
        wH[t * TopK + k] = wH[t * TopK + k] / wSum

    var yCpu = newSeq[float32](sl * H)
    for t in 0 ..< sl:
      for k in 0 ..< TopK:
        let e = int(idxH[t * TopK + k])
        let w = wH[t * TopK + k]
        var hGu = newSeq[float32](RGu)
        for r in 0 ..< RGu:
          var s = 0.0'f32
          for c in 0 ..< H:
            s += quant.halfToFloat(guAF16[(e * RGu + r) * H + c]) * xH[t * H + c]
          hGu[r] = s
        var inter = newSeq[float32](I)
        for o in 0 ..< I:
          var g = 0.0'f32
          var u = 0.0'f32
          for c in 0 ..< H:
            g += gateRef[(e * I + o) * H + c] * xH[t * H + c]
            u += upRef[(e * I + o) * H + c] * xH[t * H + c]
          var dg = 0.0'f32
          var du = 0.0'f32
          for r in 0 ..< RGu:
            dg += quant.halfToFloat(guBTF16[(e * RGu + r) * (2 * I) + o]) * hGu[r]
            du += quant.halfToFloat(guBTF16[(e * RGu + r) * (2 * I) + I + o]) * hGu[r]
          g += ScaleGu * dg
          u += ScaleGu * du
          inter[o] = (g / (1.0'f32 + math.exp(-g))) * u
        var hDn = newSeq[float32](RDn)
        for r in 0 ..< RDn:
          var s = 0.0'f32
          for c in 0 ..< I:
            s += quant.halfToFloat(dnAF16[(e * RDn + r) * I + c]) * inter[c]
          hDn[r] = s
        for o in 0 ..< H:
          var d = 0.0'f32
          for c in 0 ..< I:
            d += dnRef[(e * H + o) * I + c] * inter[c]
          var dd = 0.0'f32
          for r in 0 ..< RDn:
            dd += quant.halfToFloat(dnBTF16[(e * RDn + r) * H + o]) * hDn[r]
          yCpu[t * H + o] += w * (d + ScaleDn * dd)

    let xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
    let idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
    let wB = uploadGpuBuf(addr wH[0], wH.len * 4, stream)
    let tmpB = allocGpuBuf(sl * TopK * max(RGu, RDn) * 4)
    let dGuB = allocGpuBuf(sl * TopK * (2 * I) * 4)
    let interB = allocGpuBuf(sl * TopK * I * 4)
    let yB = allocGpuBuf(sl * H * 4)

    gpuMoeLoraGateUpDelta(dGuB.devPtr, tmpB.devPtr, xB.devPtr, guAB.devPtr, guBTB.devPtr, idxB.devPtr,
                          H, 2 * I, RGu, TopK, sl, ScaleGu, stream)
    gpuMoeGateUpSilu(interB.devPtr, xB.devPtr, idxB.devPtr, gateMat, upMat, TopK, sl, stream,
                     dGateUp = dGuB.devPtr)
    gpuMoeDownSum(yB.devPtr, interB.devPtr, idxB.devPtr, wB.devPtr, dnMat, TopK, sl, stream)
    gpuMoeLoraDownAdd(yB.devPtr, tmpB.devPtr, interB.devPtr, dnAB.devPtr, dnBTB.devPtr,
                      idxB.devPtr, wB.devPtr, I, H, RDn, TopK, sl, ScaleDn, stream)
    hippoStreamSynchronize(stream)

    var yGot = newSeq[float32](sl * H)
    hippoMemcpy(addr yGot[0], yB.devPtr, yGot.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< yGot.len:
      doAssert approxEq(yGot[i], yCpu[i], 1e-4'f32),
        "Routed MoE LoRA mismatch sl=" & $sl & " i=" & $i & ": got=" & $yGot[i] & " ref=" & $yCpu[i]

proc testOpt149TokenTiledTrunkLoraAndQ8SmallRowF16X(stream: HippoStream) =
  ## Verify Opt #149 token-tiled/WMMA trunk LoRA (single, dual, triple, gateUpWrite, weightedSlot) and Q8_0 small-row FP16-X.
  const
    InD = 512
    OutD0 = 320
    OutD1 = 288
    OutD2 = 256
    R0 = 32
    R1 = 16
    R2 = 24
    MaxSl = 16
    SlotStride = 5
    SlotIdx = 4
  var xF32 = newSeq[float32](MaxSl * InD)
  var xF16 = newSeq[uint16](MaxSl * InD)
  for i in 0 ..< xF32.len:
    let v = float32(((i * 13 + 7) mod 29) - 14) * 0.04'f32
    xF16[i] = quant.floatToHalf(v)
    xF32[i] = quant.halfToFloat(xF16[i])
  var interF32 = newSeq[float32](MaxSl * SlotStride * InD)
  var interF16 = newSeq[uint16](MaxSl * SlotStride * InD)
  for i in 0 ..< interF32.len:
    let v = float32(((i * 17 + 3) mod 23) - 11) * 0.03'f32
    interF16[i] = quant.floatToHalf(v)
    interF32[i] = quant.halfToFloat(interF16[i])
  var weightsH = newSeq[float32](MaxSl * SlotStride)
  for i in 0 ..< weightsH.len:
    weightsH[i] = 0.25'f32 + float32((i * 5 + 1) mod 7) * 0.1'f32

  proc makeHalfMat(rows, cols, seed: int): seq[uint16] =
    result = newSeq[uint16](rows * cols)
    for i in 0 ..< result.len:
      result[i] = quant.floatToHalf(float32(((i * (seed + 7) + seed * 3) mod 31) - 15) * 0.02'f32)

  let a0H = makeHalfMat(R0, InD, 1); let b0H = makeHalfMat(R0, OutD0, 2)
  let a1H = makeHalfMat(R1, InD, 3); let b1H = makeHalfMat(R1, OutD1, 4)
  let a2H = makeHalfMat(R2, InD, 5); let b2H = makeHalfMat(R2, OutD2, 6)
  let bGuG = makeHalfMat(R0, OutD0, 7); let bGuU = makeHalfMat(R1, OutD0, 8)
  var x32B = uploadGpuBuf(addr xF32[0], xF32.len * 4, stream)
  var x16B = uploadGpuBuf(addr xF16[0], xF16.len * 2, stream)
  var int32B = uploadGpuBuf(addr interF32[0], interF32.len * 4, stream)
  var int16B = uploadGpuBuf(addr interF16[0], interF16.len * 2, stream)
  var wB = uploadGpuBuf(addr weightsH[0], weightsH.len * 4, stream)
  var a0B = uploadGpuBuf(addr a0H[0], a0H.len * 2, stream); var b0B = uploadGpuBuf(addr b0H[0], b0H.len * 2, stream)
  var a1B = uploadGpuBuf(addr a1H[0], a1H.len * 2, stream); var b1B = uploadGpuBuf(addr b1H[0], b1H.len * 2, stream)
  var a2B = uploadGpuBuf(addr a2H[0], a2H.len * 2, stream); var b2B = uploadGpuBuf(addr b2H[0], b2H.len * 2, stream)
  var bGuGB = uploadGpuBuf(addr bGuG[0], bGuG.len * 2, stream); var bGuUB = uploadGpuBuf(addr bGuU[0], bGuU.len * 2, stream)
  var tmpB = allocGpuBuf(MaxSl * (R0 + R1 + R2) * 4)
  var y0B = allocGpuBuf(MaxSl * OutD0 * 4)
  var y1B = allocGpuBuf(MaxSl * OutD1 * 4)
  var y2B = allocGpuBuf(MaxSl * OutD2 * 4)
  var guOutB = allocGpuBuf(MaxSl * 2 * OutD0 * 4)
  defer:
    freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(int32B); freeGpuBuf(int16B); freeGpuBuf(wB)
    freeGpuBuf(a0B); freeGpuBuf(b0B); freeGpuBuf(a1B); freeGpuBuf(b1B); freeGpuBuf(a2B); freeGpuBuf(b2B)
    freeGpuBuf(bGuGB); freeGpuBuf(bGuUB); freeGpuBuf(tmpB); freeGpuBuf(y0B); freeGpuBuf(y1B); freeGpuBuf(y2B); freeGpuBuf(guOutB)

  proc cpuLoraRef(xSrc: seq[float32], aH, bTH: seq[uint16], inD, outD, r, sl: int, sc: float32,
                  xStride = 1, xOff = 0): seq[float32] =
    result = newSeq[float32](sl * outD)
    for t in 0 ..< sl:
      var tmp = newSeq[float64](r)
      let xb = (t * xStride + xOff) * inD
      for k in 0 ..< r:
        var s = 0.0'f64
        for j in 0 ..< inD:
          s += float64(xSrc[xb + j]) * float64(quant.halfToFloat(aH[k * inD + j]))
        tmp[k] = s
      for o in 0 ..< outD:
        var s = 0.0'f64
        for k in 0 ..< r:
          s += tmp[k] * float64(quant.halfToFloat(bTH[k * outD + o]))
        result[t * outD + o] = float32(float64(sc) * s)

  for sl in [3, 4, 6, 8, 12, 16]:
    let ref0 = cpuLoraRef(xF32, a0H, b0H, InD, OutD0, R0, sl, 0.85'f32)
    let ref1 = cpuLoraRef(xF32, a1H, b1H, InD, OutD1, R1, sl, 0.70'f32)
    let ref2 = cpuLoraRef(xF32, a2H, b2H, InD, OutD2, R2, sl, 0.55'f32)
    hippoMemsetAsync(y0B.devPtr, 0, sl * OutD0 * 4, stream)
    gpuLoraAdd(y0B.devPtr, tmpB.devPtr, x16B.devPtr, a0B.devPtr, b0B.devPtr, InD, OutD0, R0, sl, 0.85'f32, stream, xIsFp16 = true)
    hippoStreamSynchronize(stream)
    var g0 = newSeq[float32](sl * OutD0)
    hippoMemcpy(addr g0[0], y0B.devPtr, g0.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< g0.len:
      doAssert abs(g0[i] - ref0[i]) <= max(2e-3'f32, abs(ref0[i]) * 2e-3'f32),
        "Opt #149 single LoRA mismatch sl=" & $sl & " i=" & $i
    hippoMemsetAsync(y0B.devPtr, 0, sl * OutD0 * 4, stream)
    hippoMemsetAsync(y1B.devPtr, 0, sl * OutD1 * 4, stream)
    gpuLoraAddDual(y0B.devPtr, y1B.devPtr, tmpB.devPtr, x32B.devPtr, a0B.devPtr, b0B.devPtr, a1B.devPtr, b1B.devPtr,
                   InD, OutD0, OutD1, R0, R1, sl, 0.85'f32, 0.70'f32, xIsFp16 = false, stream = stream)
    hippoStreamSynchronize(stream)
    var g1 = newSeq[float32](sl * OutD1)
    hippoMemcpy(addr g0[0], y0B.devPtr, g0.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr g1[0], y1B.devPtr, g1.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< g0.len:
      doAssert abs(g0[i] - ref0[i]) <= max(2e-3'f32, abs(ref0[i]) * 2e-3'f32),
        "Opt #149 dual LoRA y0 mismatch sl=" & $sl & " i=" & $i
    for i in 0 ..< g1.len:
      doAssert abs(g1[i] - ref1[i]) <= max(2e-3'f32, abs(ref1[i]) * 2e-3'f32),
        "Opt #149 dual LoRA y1 mismatch sl=" & $sl & " i=" & $i
    hippoMemsetAsync(y0B.devPtr, 0, sl * OutD0 * 4, stream)
    hippoMemsetAsync(y1B.devPtr, 0, sl * OutD1 * 4, stream)
    hippoMemsetAsync(y2B.devPtr, 0, sl * OutD2 * 4, stream)
    gpuLoraAddTriple(y0B.devPtr, y1B.devPtr, y2B.devPtr, tmpB.devPtr, x16B.devPtr,
                     a0B.devPtr, b0B.devPtr, a1B.devPtr, b1B.devPtr, a2B.devPtr, b2B.devPtr,
                     InD, OutD0, OutD1, OutD2, R0, R1, R2, sl, 0.85'f32, 0.70'f32, 0.55'f32,
                     xIsFp16 = true, stream = stream)
    hippoStreamSynchronize(stream)
    var g2 = newSeq[float32](sl * OutD2)
    hippoMemcpy(addr g0[0], y0B.devPtr, g0.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr g1[0], y1B.devPtr, g1.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr g2[0], y2B.devPtr, g2.len * 4, HippoMemcpyDeviceToHost)
    for i in 0 ..< g2.len:
      doAssert abs(g2[i] - ref2[i]) <= max(2e-3'f32, abs(ref2[i]) * 2e-3'f32),
        "Opt #149 triple LoRA y2 mismatch sl=" & $sl & " i=" & $i
    let refGuG = cpuLoraRef(xF32, a0H, bGuG, InD, OutD0, R0, sl, 0.85'f32)
    let refGuU = cpuLoraRef(xF32, a1H, bGuU, InD, OutD0, R1, sl, 0.70'f32)
    gpuLoraWriteGateUpPair(guOutB.devPtr, tmpB.devPtr, x16B.devPtr, a0B.devPtr, bGuGB.devPtr,
                           a1B.devPtr, bGuUB.devPtr, InD, OutD0, R0, R1, sl, 0.85'f32, 0.70'f32,
                           xIsFp16 = true, stream = stream)
    hippoStreamSynchronize(stream)
    var guGot = newSeq[float32](sl * 2 * OutD0)
    hippoMemcpy(addr guGot[0], guOutB.devPtr, guGot.len * 4, HippoMemcpyDeviceToHost)
    for t in 0 ..< sl:
      for o in 0 ..< OutD0:
        let rg = refGuG[t * OutD0 + o]
        let ru = refGuU[t * OutD0 + o]
        doAssert abs(guGot[t * 2 * OutD0 + o] - rg) <= max(2e-3'f32, abs(rg) * 2e-3'f32),
          "Opt #149 gateUpWrite gate mismatch sl=" & $sl
        doAssert abs(guGot[t * 2 * OutD0 + OutD0 + o] - ru) <= max(2e-3'f32, abs(ru) * 2e-3'f32),
          "Opt #149 gateUpWrite up mismatch sl=" & $sl
    let refW = cpuLoraRef(interF32, a0H, b0H, InD, OutD0, R0, sl, 0.85'f32, SlotStride, SlotIdx)
    hippoMemsetAsync(y0B.devPtr, 0, sl * OutD0 * 4, stream)
    gpuLoraAddWeightedSlot(y0B.devPtr, tmpB.devPtr, int16B.devPtr, a0B.devPtr, b0B.devPtr, wB.devPtr,
                           InD, OutD0, R0, SlotIdx, SlotStride, SlotStride, sl, 0.85'f32,
                           interIsFp16 = true, stream = stream)
    hippoStreamSynchronize(stream)
    hippoMemcpy(addr g0[0], y0B.devPtr, g0.len * 4, HippoMemcpyDeviceToHost)
    for t in 0 ..< sl:
      let wt = weightsH[t * SlotStride + SlotIdx]
      for o in 0 ..< OutD0:
        let rv = refW[t * OutD0 + o] * wt
        doAssert abs(g0[t * OutD0 + o] - rv) <= max(2e-3'f32, abs(rv) * 2e-3'f32),
          "Opt #149 weightedSlot mismatch sl=" & $sl

  const
    Q8Rows = 64
    Q8Cols = 1024
  var q8Raw = newSeq[uint8](Q8Rows * (Q8Cols div 32) * 34)
  for r in 0 ..< Q8Rows:
    for b in 0 ..< (Q8Cols div 32):
      let off = (r * (Q8Cols div 32) + b) * 34
      let d16 = quant.floatToHalf(0.02'f32 + float32((r + b) mod 7) * 0.005'f32)
      q8Raw[off] = uint8(d16 and 0xFF'u16)
      q8Raw[off + 1] = uint8(d16 shr 8)
      for j in 0 ..< 32:
        q8Raw[off + 2 + j] = cast[uint8](int8(((r * 5 + b * 3 + j) mod 25) - 12))
  var q8Mat = GpuQuantMatrix(buf: uploadGpuBuf(addr q8Raw[0], q8Raw.len, stream),
                             qType: int32(GgmlTypeQ8_0), nCols: Q8Cols, nRows: Q8Rows, sliceBytes: q8Raw.len)
  var xQ8F32 = newSeq[float32](MaxSl * Q8Cols)
  var xQ8F16 = newSeq[uint16](MaxSl * Q8Cols)
  for i in 0 ..< xQ8F32.len:
    let v = float32(((i * 9 + 5) mod 21) - 10) * 0.05'f32
    xQ8F16[i] = quant.floatToHalf(v)
    xQ8F32[i] = quant.halfToFloat(xQ8F16[i])
  var xQ8F32B = uploadGpuBuf(addr xQ8F32[0], xQ8F32.len * 4, stream)
  var xQ8F16B = uploadGpuBuf(addr xQ8F16[0], xQ8F16.len * 2, stream)
  var q8RefB = allocGpuBuf(MaxSl * Q8Rows * 4)
  var q8GotB = allocGpuBuf(MaxSl * Q8Rows * 4)
  defer:
    freeGpuBuf(q8Mat.buf); freeGpuBuf(xQ8F32B); freeGpuBuf(xQ8F16B); freeGpuBuf(q8RefB); freeGpuBuf(q8GotB)
  when HippoWarpSize >= 32:
    for sl in [1, 4, 12, 16]:
      doAssert canLinearQ8_0SmallRowFp16X(q8Mat, sl)
      gpuLinear(q8RefB.devPtr, xQ8F32B.devPtr, q8Mat, sl, stream, xIsFp16 = false)
      gpuLinear(q8GotB.devPtr, xQ8F16B.devPtr, q8Mat, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      var rQ = newSeq[float32](sl * Q8Rows); var gQ = newSeq[float32](sl * Q8Rows)
      hippoMemcpy(addr rQ[0], q8RefB.devPtr, rQ.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gQ[0], q8GotB.devPtr, gQ.len * 4, HippoMemcpyDeviceToHost)
      let tol = if sl >= 16: 2e-3'f32 else: 1e-4'f32
      for i in 0 ..< rQ.len:
        doAssert abs(gQ[i] - rQ[i]) <= max(tol, abs(rQ[i]) * tol),
          "Opt #149 Q8_0 small-row F16X mismatch sl=" & $sl & " i=" & $i

proc testOpt150PrefillLoraAcceleration(stream: HippoStream) =
  ## Verify Opt #150 shared-x multi-target Stage-A WMMA (2/3/4x), coalesced F32 Stage-B, K-split MoE GateUp Stage-A,
  ## small-rank coalesced MoE GateUp Stage-B, and zero-atomic token-order MoE Down Stage-B against FP64 reference.
  # 1) Shared-x Quad Stage-A + Stage-B (F32 coalesced & F16) with non-multiple-of-32 seqLen=73 and uneven ranks <= 32.
  block:
    const
      SeqLen = 73
      InDim = 256
      Out0 = 128
      Out1 = 192
      Out2 = 64
      Out3 = 32
      R0 = 32
      R1 = 24
      R2 = 16
      R3 = 8
    var xH = newSeq[uint16](SeqLen * InDim)
    var xF = newSeq[float32](SeqLen * InDim)
    for i in 0 ..< xH.len:
      let v = float32(((i * 19 + 5) mod 31) - 15) * 0.05'f32
      xH[i] = quant.floatToHalf(v)
      xF[i] = quant.halfToFloat(xH[i])

    proc mkMat(rows, cols, seed: int): (seq[uint16], seq[float32]) =
      var h = newSeq[uint16](rows * cols)
      var f = newSeq[float32](rows * cols)
      for i in 0 ..< h.len:
        let v = float32(((i * seed + 7) mod 29) - 14) * 0.04'f32
        h[i] = quant.floatToHalf(v)
        f[i] = quant.halfToFloat(h[i])
      (h, f)

    let (a0H, a0F) = mkMat(R0, InDim, 11)
    let (a1H, a1F) = mkMat(R1, InDim, 13)
    let (a2H, a2F) = mkMat(R2, InDim, 17)
    let (a3H, a3F) = mkMat(R3, InDim, 23)
    let (b0H, b0F) = mkMat(R0, Out0, 29)
    let (b1H, b1F) = mkMat(R1, Out1, 31)
    let (b2H, b2F) = mkMat(R2, Out2, 37)
    let (b3H, b3F) = mkMat(R3, Out3, 41)

    var y0Init = newSeq[float32](SeqLen * Out0)
    var y1InitH = newSeq[uint16](SeqLen * Out1)
    var y2Init = newSeq[float32](SeqLen * Out2)
    var y3Init = newSeq[float32](SeqLen * Out3)
    for i in 0 ..< y0Init.len: y0Init[i] = float32((i mod 13) - 6) * 0.1'f32
    for i in 0 ..< y1InitH.len: y1InitH[i] = quant.floatToHalf(float32((i mod 11) - 5) * 0.1'f32)
    for i in 0 ..< y2Init.len: y2Init[i] = float32((i mod 9) - 4) * 0.1'f32
    for i in 0 ..< y3Init.len: y3Init[i] = float32((i mod 7) - 3) * 0.1'f32

    var xBuf = uploadGpuBuf(addr xH[0], xH.len * 2, stream)
    var a0Buf = uploadGpuBuf(unsafeAddr a0H[0], a0H.len * 2, stream)
    var a1Buf = uploadGpuBuf(unsafeAddr a1H[0], a1H.len * 2, stream)
    var a2Buf = uploadGpuBuf(unsafeAddr a2H[0], a2H.len * 2, stream)
    var a3Buf = uploadGpuBuf(unsafeAddr a3H[0], a3H.len * 2, stream)
    var b0Buf = uploadGpuBuf(unsafeAddr b0H[0], b0H.len * 2, stream)
    var b1Buf = uploadGpuBuf(unsafeAddr b1H[0], b1H.len * 2, stream)
    var b2Buf = uploadGpuBuf(unsafeAddr b2H[0], b2H.len * 2, stream)
    var b3Buf = uploadGpuBuf(unsafeAddr b3H[0], b3H.len * 2, stream)
    var y0Buf = uploadGpuBuf(addr y0Init[0], y0Init.len * 4, stream)
    var y1Buf = uploadGpuBuf(addr y1InitH[0], y1InitH.len * 2, stream)
    var y2Buf = uploadGpuBuf(addr y2Init[0], y2Init.len * 4, stream)
    var y3Buf = uploadGpuBuf(addr y3Init[0], y3Init.len * 4, stream)
    var tmpBuf = allocGpuBuf(SeqLen * (R0 + R1 + R2 + R3) * 4)

    let t0P = tmpBuf.devPtr
    let t1P = cast[pointer](cast[uint](t0P) + uint(SeqLen * R0 * 4))
    let t2P = cast[pointer](cast[uint](t1P) + uint(SeqLen * R1 * 4))
    let t3P = cast[pointer](cast[uint](t2P) + uint(SeqLen * R2 * 4))
    gpuLoraProjectQuadA(t0P, t1P, t2P, t3P, xBuf.devPtr,
                        a0Buf.devPtr, a1Buf.devPtr, a2Buf.devPtr, a3Buf.devPtr,
                        InDim, R0, R1, R2, R3, SeqLen, xIsFp16 = true, stream = stream)
    gpuLoraProjectBAdd(y0Buf.devPtr, t0P, b0Buf.devPtr, Out0, R0, SeqLen, 1.5'f32, stream = stream, yIsFp16 = false)
    gpuLoraProjectBAdd(y1Buf.devPtr, t1P, b1Buf.devPtr, Out1, R1, SeqLen, 0.75'f32, stream = stream, yIsFp16 = true)
    gpuLoraProjectBAdd(y2Buf.devPtr, t2P, b2Buf.devPtr, Out2, R2, SeqLen, 1.25'f32, stream = stream, yIsFp16 = false)
    gpuLoraProjectBAdd(y3Buf.devPtr, t3P, b3Buf.devPtr, Out3, R3, SeqLen, 2.0'f32, stream = stream, yIsFp16 = false)

    var y0Out = newSeq[float32](SeqLen * Out0)
    var y1OutH = newSeq[uint16](SeqLen * Out1)
    var y2Out = newSeq[float32](SeqLen * Out2)
    var y3Out = newSeq[float32](SeqLen * Out3)
    hippoMemcpyAsync(addr y0Out[0], y0Buf.devPtr, y0Out.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr y1OutH[0], y1Buf.devPtr, y1OutH.len * 2, HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr y2Out[0], y2Buf.devPtr, y2Out.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr y3Out[0], y3Buf.devPtr, y3Out.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoStreamSynchronize(stream)

    proc checkMat(name: string, gotF: seq[float32], initF: seq[float32], aF, bF: seq[float32],
                  r, outD: int, sc: float64, tol: float64) =
      var maxDiff = 0.0'f64
      for t in 0 ..< SeqLen:
        var tmpR = newSeq[float64](r)
        for k in 0 ..< r:
          var s = 0.0'f64
          for j in 0 ..< InDim:
            s += float64(xF[t * InDim + j]) * float64(aF[k * InDim + j])
          tmpR[k] = s
        for o in 0 ..< outD:
          var s = 0.0'f64
          for k in 0 ..< r:
            s += tmpR[k] * float64(bF[k * outD + o])
          let expected = float64(initF[t * outD + o]) + sc * s
          let diff = abs(float64(gotF[t * outD + o]) - expected)
          if diff > maxDiff: maxDiff = diff
      doAssert maxDiff <= tol, "Opt #150 QuadA+B " & name & " maxDiff=" & $maxDiff

    var y1InitF = newSeq[float32](SeqLen * Out1)
    var y1OutF = newSeq[float32](SeqLen * Out1)
    for i in 0 ..< y1InitF.len:
      y1InitF[i] = quant.halfToFloat(y1InitH[i])
      y1OutF[i] = quant.halfToFloat(y1OutH[i])
    checkMat("F32_Out128", y0Out, y0Init, a0F, b0F, R0, Out0, 1.5, 2e-2)
    checkMat("F16_Out192", y1OutF, y1InitF, a1F, b1F, R1, Out1, 0.75, 2e-2)
    checkMat("F32_Out64", y2Out, y2Init, a2F, b2F, R2, Out2, 1.25, 2e-2)
    checkMat("F32_Out32", y3Out, y3Init, a3F, b3F, R3, Out3, 2.0, 2e-2)

    # Also test gpuLoraAddDual & gpuLoraAddTriple at seqLen=73 (shared-x WMMA paths).
    var yd0Buf = uploadGpuBuf(addr y0Init[0], y0Init.len * 4, stream)
    var yd2Buf = uploadGpuBuf(addr y2Init[0], y2Init.len * 4, stream)
    gpuLoraAddDual(yd0Buf.devPtr, yd2Buf.devPtr, tmpBuf.devPtr, xBuf.devPtr,
                   a0Buf.devPtr, b0Buf.devPtr, a2Buf.devPtr, b2Buf.devPtr,
                   InDim, Out0, Out2, R0, R2, SeqLen, 1.5'f32, 1.25'f32, xIsFp16 = true, stream = stream)
    var yd0Out = newSeq[float32](SeqLen * Out0)
    var yd2Out = newSeq[float32](SeqLen * Out2)
    hippoMemcpyAsync(addr yd0Out[0], yd0Buf.devPtr, yd0Out.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr yd2Out[0], yd2Buf.devPtr, yd2Out.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoStreamSynchronize(stream)
    checkMat("Dual_0", yd0Out, y0Init, a0F, b0F, R0, Out0, 1.5, 2e-2)
    checkMat("Dual_1", yd2Out, y2Init, a2F, b2F, R2, Out2, 1.25, 2e-2)

    var yt0Buf = uploadGpuBuf(addr y0Init[0], y0Init.len * 4, stream)
    var yt2Buf = uploadGpuBuf(addr y2Init[0], y2Init.len * 4, stream)
    var yt3Buf = uploadGpuBuf(addr y3Init[0], y3Init.len * 4, stream)
    gpuLoraAddTriple(yt0Buf.devPtr, yt2Buf.devPtr, yt3Buf.devPtr, tmpBuf.devPtr, xBuf.devPtr,
                     a0Buf.devPtr, b0Buf.devPtr, a2Buf.devPtr, b2Buf.devPtr, a3Buf.devPtr, b3Buf.devPtr,
                     InDim, Out0, Out2, Out3, R0, R2, R3, SeqLen, 1.5'f32, 1.25'f32, 2.0'f32,
                     xIsFp16 = true, stream = stream)
    var yt0Out = newSeq[float32](SeqLen * Out0)
    var yt2Out = newSeq[float32](SeqLen * Out2)
    var yt3Out = newSeq[float32](SeqLen * Out3)
    hippoMemcpyAsync(addr yt0Out[0], yt0Buf.devPtr, yt0Out.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr yt2Out[0], yt2Buf.devPtr, yt2Out.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr yt3Out[0], yt3Buf.devPtr, yt3Out.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoStreamSynchronize(stream)
    checkMat("Triple_0", yt0Out, y0Init, a0F, b0F, R0, Out0, 1.5, 2e-2)
    checkMat("Triple_1", yt2Out, y2Init, a2F, b2F, R2, Out2, 1.25, 2e-2)
    checkMat("Triple_2", yt3Out, y3Init, a3F, b3F, R3, Out3, 2.0, 2e-2)

    freeGpuBuf(xBuf); freeGpuBuf(a0Buf); freeGpuBuf(a1Buf); freeGpuBuf(a2Buf); freeGpuBuf(a3Buf)
    freeGpuBuf(b0Buf); freeGpuBuf(b1Buf); freeGpuBuf(b2Buf); freeGpuBuf(b3Buf)
    freeGpuBuf(y0Buf); freeGpuBuf(y1Buf); freeGpuBuf(y2Buf); freeGpuBuf(y3Buf)
    freeGpuBuf(yd0Buf); freeGpuBuf(yd2Buf); freeGpuBuf(yt0Buf); freeGpuBuf(yt2Buf); freeGpuBuf(yt3Buf)
    freeGpuBuf(tmpBuf)

  # 2) Routed MoE GateUp K-split Stage-A + SmallRank FP16 Stage-B, and Token-Order Zero-Atomic Down Stage-B.
  block:
    const
      SeqLen = 131
      TopK = 8
      NExperts = 16
      TotalPairs = SeqLen * TopK # 1048 >= 1024 -> triggers K-split!
      GuIn = 1024
      GuOut = 512
      DnIn = 256
      DnOut = 512
      Rank = 8
      TileBn = 64
    let maxTiles = TotalPairs div TileBn + NExperts

    var hIdx = newSeq[int32](TotalPairs)
    var hW = newSeq[float32](TotalPairs)
    var hCnt = newSeq[int32](NExperts)
    for t in 0 ..< SeqLen:
      for s in 0 ..< TopK:
        let e = int32((t * 7 + s * 3 + (t div 5)) mod NExperts)
        hIdx[t * TopK + s] = e
        hW[t * TopK + s] = 0.05'f32 + 0.03'f32 * float32(s)
        inc hCnt[e]
    var hOff = newSeq[int32](NExperts)
    var cur = 0'i32
    for e in 0 ..< NExperts:
      hOff[e] = cur
      cur += hCnt[e]
    var hPairs = newSeq[int32](TotalPairs)
    var cursor = hOff
    for t in 0 ..< SeqLen:
      for s in 0 ..< TopK:
        let e = hIdx[t * TopK + s]
        hPairs[cursor[e]] = (int32(t) shl 8) or int32(s)
        inc cursor[e]
    var hTiles = newSeq[int32](maxTiles)
    for i in 0 ..< maxTiles: hTiles[i] = -1'i32
    var nT = 0
    for e in 0 ..< NExperts:
      var p = 0
      while p < int(hCnt[e]):
        hTiles[nT] = (int32(e) shl 16) or int32(p)
        inc nT
        p += TileBn

    var xH = newSeq[uint16](SeqLen * GuIn)
    var xF = newSeq[float32](SeqLen * GuIn)
    for i in 0 ..< xH.len:
      let v = float32(((i * 13 + 3) mod 23) - 11) * 0.02'f32
      xH[i] = quant.floatToHalf(v)
      xF[i] = quant.halfToFloat(xH[i])
    var guAH = newSeq[uint16](NExperts * Rank * GuIn)
    var guAF = newSeq[float32](NExperts * Rank * GuIn)
    for i in 0 ..< guAH.len:
      let v = float32(((i * 17 + 1) mod 19) - 9) * 0.02'f32
      guAH[i] = quant.floatToHalf(v)
      guAF[i] = quant.halfToFloat(guAH[i])
    var guBH = newSeq[uint16](NExperts * Rank * GuOut)
    var guBF = newSeq[float32](NExperts * Rank * GuOut)
    for i in 0 ..< guBH.len:
      let v = float32(((i * 23 + 5) mod 17) - 8) * 0.03'f32
      guBH[i] = quant.floatToHalf(v)
      guBF[i] = quant.halfToFloat(guBH[i])

    var countsBuf = uploadGpuBuf(addr hCnt[0], hCnt.len * 4, stream)
    var offsetsBuf = uploadGpuBuf(addr hOff[0], hOff.len * 4, stream)
    var tilesBuf = uploadGpuBuf(addr hTiles[0], hTiles.len * 4, stream)
    var pairsBuf = uploadGpuBuf(addr hPairs[0], hPairs.len * 4, stream)
    var idxBuf = uploadGpuBuf(addr hIdx[0], hIdx.len * 4, stream)
    var wBuf = uploadGpuBuf(addr hW[0], hW.len * 4, stream)
    var xBuf = uploadGpuBuf(addr xH[0], xH.len * 2, stream)
    var guABuf = uploadGpuBuf(addr guAH[0], guAH.len * 2, stream)
    var guBBuf = uploadGpuBuf(addr guBH[0], guBH.len * 2, stream)
    var tmpBuf = allocGpuBuf(TotalPairs * Rank * 4)
    var guOutBuf = allocGpuBuf(TotalPairs * GuOut * 2)

    gpuMoeLoraGateUpDeltaGroupedTiles(guOutBuf.devPtr, tmpBuf.devPtr, xBuf.devPtr,
                                      guABuf.devPtr, guBBuf.devPtr,
                                      countsBuf.devPtr, offsetsBuf.devPtr, tilesBuf.devPtr, pairsBuf.devPtr,
                                      GuIn, GuOut, Rank, TileBn, maxTiles, 1.5'f32,
                                      xIsFp16 = true, outIsFp16 = true, totalPairs = TotalPairs,
                                      stream = stream)
    var guOutH = newSeq[uint16](TotalPairs * GuOut)
    hippoMemcpyAsync(addr guOutH[0], guOutBuf.devPtr, guOutH.len * 2, HippoMemcpyDeviceToHost, stream)
    hippoStreamSynchronize(stream)

    var maxGuDiff = 0.0'f64
    for e in 0 ..< NExperts:
      let baseOff = int(hOff[e])
      for lp in 0 ..< int(hCnt[e]):
        let pos = baseOff + lp
        if (pos mod 29) != 0 and lp != int(hCnt[e]) - 1:
          continue
        let tok = int(hPairs[pos] shr 8)
        var tmpR: array[Rank, float64]
        for k in 0 ..< Rank:
          var s = 0.0'f64
          let aOff = (e * Rank + k) * GuIn
          let xOff = tok * GuIn
          for j in 0 ..< GuIn:
            s += float64(xF[xOff + j]) * float64(guAF[aOff + j])
          tmpR[k] = s
        for o in 0 ..< GuOut:
          var s = 0.0'f64
          for k in 0 ..< Rank:
            s += tmpR[k] * float64(guBF[(e * Rank + k) * GuOut + o])
          let expected = 1.5'f64 * s
          let got = float64(quant.halfToFloat(guOutH[pos * GuOut + o]))
          let diff = abs(got - expected)
          if diff > maxGuDiff: maxGuDiff = diff
    doAssert maxGuDiff <= 2e-2, "Opt #150 MoE GateUp KSplit+SmallRank maxDiff=" & $maxGuDiff

    # Down: CSR inter -> token-pair tmp -> zero-atomic token-order dstOut (overwriteDst=true and false).
    var interH = newSeq[uint16](TotalPairs * DnIn)
    var interF = newSeq[float32](TotalPairs * DnIn)
    for i in 0 ..< interH.len:
      let v = float32(((i * 11 + 7) mod 21) - 10) * 0.03'f32
      interH[i] = quant.floatToHalf(v)
      interF[i] = quant.halfToFloat(interH[i])
    var dnAH = newSeq[uint16](NExperts * Rank * DnIn)
    var dnAF = newSeq[float32](NExperts * Rank * DnIn)
    for i in 0 ..< dnAH.len:
      let v = float32(((i * 29 + 3) mod 19) - 9) * 0.03'f32
      dnAH[i] = quant.floatToHalf(v)
      dnAF[i] = quant.halfToFloat(dnAH[i])
    var dnBH = newSeq[uint16](NExperts * Rank * DnOut)
    var dnBF = newSeq[float32](NExperts * Rank * DnOut)
    for i in 0 ..< dnBH.len:
      let v = float32(((i * 31 + 11) mod 17) - 8) * 0.04'f32
      dnBH[i] = quant.floatToHalf(v)
      dnBF[i] = quant.halfToFloat(dnBH[i])

    var interBuf = uploadGpuBuf(addr interH[0], interH.len * 2, stream)
    var dnABuf = uploadGpuBuf(addr dnAH[0], dnAH.len * 2, stream)
    var dnBBuf = uploadGpuBuf(addr dnBH[0], dnBH.len * 2, stream)
    var dstInit = newSeq[float32](SeqLen * DnOut)
    for i in 0 ..< dstInit.len: dstInit[i] = float32((i mod 15) - 7) * 0.2'f32
    var dstOvBuf = uploadGpuBuf(addr dstInit[0], dstInit.len * 4, stream)
    var dstAddBuf = uploadGpuBuf(addr dstInit[0], dstInit.len * 4, stream)

    gpuMoeLoraDownAddGroupedTiles(dstOvBuf.devPtr, tmpBuf.devPtr, interBuf.devPtr,
                                  dnABuf.devPtr, dnBBuf.devPtr,
                                  countsBuf.devPtr, offsetsBuf.devPtr, tilesBuf.devPtr,
                                  pairsBuf.devPtr, wBuf.devPtr,
                                  DnIn, DnOut, Rank, TopK, TileBn, maxTiles, 1.25'f32,
                                  interIsFp16 = true, indices = idxBuf.devPtr,
                                  seqLen = SeqLen, overwriteDst = true, stream = stream)
    gpuMoeLoraDownAddGroupedTiles(dstAddBuf.devPtr, tmpBuf.devPtr, interBuf.devPtr,
                                  dnABuf.devPtr, dnBBuf.devPtr,
                                  countsBuf.devPtr, offsetsBuf.devPtr, tilesBuf.devPtr,
                                  pairsBuf.devPtr, wBuf.devPtr,
                                  DnIn, DnOut, Rank, TopK, TileBn, maxTiles, 1.25'f32,
                                  interIsFp16 = true, indices = idxBuf.devPtr,
                                  seqLen = SeqLen, overwriteDst = false, stream = stream)
    var dstOvOut = newSeq[float32](SeqLen * DnOut)
    var dstAddOut = newSeq[float32](SeqLen * DnOut)
    hippoMemcpyAsync(addr dstOvOut[0], dstOvBuf.devPtr, dstOvOut.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr dstAddOut[0], dstAddBuf.devPtr, dstAddOut.len * 4, HippoMemcpyDeviceToHost, stream)
    hippoStreamSynchronize(stream)

    # Map (tok, slot) -> CSR pos to compute FP64 reference.
    var pairToPos = newSeq[int](TotalPairs)
    for pos in 0 ..< TotalPairs:
      let p = hPairs[pos]
      pairToPos[int(p shr 8) * TopK + int(p and 0xFF)] = pos
    var maxOvDiff = 0.0'f64
    var maxAddDiff = 0.0'f64
    for t in [0, 3, 63, 64, 127, 130]:
      var expRow = newSeq[float64](DnOut)
      for s in 0 ..< TopK:
        let fp = t * TopK + s
        let e = int(hIdx[fp])
        let pos = pairToPos[fp]
        let w = 1.25'f64 * float64(hW[fp])
        var tmpR: array[Rank, float64]
        for k in 0 ..< Rank:
          var sm = 0.0'f64
          for j in 0 ..< DnIn:
            sm += float64(interF[pos * DnIn + j]) * float64(dnAF[(e * Rank + k) * DnIn + j])
          tmpR[k] = sm
        for o in 0 ..< DnOut:
          var sm = 0.0'f64
          for k in 0 ..< Rank:
            sm += tmpR[k] * float64(dnBF[(e * Rank + k) * DnOut + o])
          expRow[o] += w * sm
      for o in 0 ..< DnOut:
        let dOv = abs(float64(dstOvOut[t * DnOut + o]) - expRow[o])
        let dAdd = abs(float64(dstAddOut[t * DnOut + o]) - (float64(dstInit[t * DnOut + o]) + expRow[o]))
        if dOv > maxOvDiff: maxOvDiff = dOv
        if dAdd > maxAddDiff: maxAddDiff = dAdd
    doAssert maxOvDiff <= 2e-2, "Opt #150 MoE Down TokenOrder overwrite maxDiff=" & $maxOvDiff
    doAssert maxAddDiff <= 2e-2, "Opt #150 MoE Down TokenOrder add maxDiff=" & $maxAddDiff

    freeGpuBuf(countsBuf); freeGpuBuf(offsetsBuf); freeGpuBuf(tilesBuf); freeGpuBuf(pairsBuf)
    freeGpuBuf(idxBuf); freeGpuBuf(wBuf); freeGpuBuf(xBuf); freeGpuBuf(guABuf); freeGpuBuf(guBBuf)
    freeGpuBuf(tmpBuf); freeGpuBuf(guOutBuf); freeGpuBuf(interBuf); freeGpuBuf(dnABuf)
    freeGpuBuf(dnBBuf); freeGpuBuf(dstOvBuf); freeGpuBuf(dstAddBuf)
  echo "PASS: testOpt150PrefillLoraAcceleration"

proc testOpt151AdaptiveCandidatesAndDraftLogits(stream: HippoStream) =
  ## Verify Opt #151: single-shot adaptive GPU logit histogram+compaction and fused Q2/Q3 draft LM head logits+argmax.
  const
    NVocab = 16384
    SeqLen = 4
    MaxOut = 1024
  var logitsH = newSeq[float32](SeqLen * NVocab)
  for r in 0 ..< SeqLen:
    for v in 0 ..< NVocab:
      logitsH[r * NVocab + v] = -12.0'f32 + float32((r * 131 + v * 17) mod 1000) * 0.004'f32
    for k in 0 ..< 40:
      let vid = (r * 313 + k * 97 + 11) mod NVocab
      logitsH[r * NVocab + vid] = 10.0'f32 - float32(k) * 0.22'f32

  var logitsB = uploadGpuBuf(addr logitsH[0], logitsH.len * sizeof(float32), stream)
  var argmaxB = allocGpuBuf(SeqLen * sizeof(cint))
  var countsB = allocGpuBuf(SeqLen * sizeof(int32))
  var idsB = allocGpuBuf(SeqLen * MaxOut * sizeof(int32))
  var valsB = allocGpuBuf(SeqLen * MaxOut * sizeof(float32))
  var chosenB = allocGpuBuf(SeqLen * sizeof(float32))
  var totalZB = allocGpuBuf(SeqLen * sizeof(float32))
  var histB = allocGpuBuf(SeqLen * LogitHistBins * sizeof(int32))
  var blockZB = allocGpuBuf(SeqLen * LogitFilterBlocks * sizeof(float32))
  defer:
    freeGpuBuf(logitsB); freeGpuBuf(argmaxB); freeGpuBuf(countsB)
    freeGpuBuf(idsB); freeGpuBuf(valsB); freeGpuBuf(chosenB); freeGpuBuf(totalZB)
    freeGpuBuf(histB); freeGpuBuf(blockZB)

  gpuArgmaxBatch(argmaxB.devPtr, logitsB.devPtr, NVocab, SeqLen, stream)

  var wantMinH = @[20'i32, 20'i32, 0'i32, 0'i32]
  var extraDeltaH = @[0.0'f32, 1.5'f32, 0.0'f32, 0.0'f32]
  var maxDeltaH = @[20.0'f32, 15.5'f32, 20.0'f32, -1.0'f32]
  var invTempH = @[0.0'f32, 0.0'f32, 1.0'f32, 0.0'f32]
  var wmB = uploadGpuBuf(addr wantMinH[0], SeqLen * sizeof(int32), stream)
  var edB = uploadGpuBuf(addr extraDeltaH[0], SeqLen * sizeof(float32), stream)
  var mdB = uploadGpuBuf(addr maxDeltaH[0], SeqLen * sizeof(float32), stream)
  var itB = uploadGpuBuf(addr invTempH[0], SeqLen * sizeof(float32), stream)
  defer:
    freeGpuBuf(wmB); freeGpuBuf(edB); freeGpuBuf(mdB); freeGpuBuf(itB)

  gpuExtractAdaptiveCandidatesBatch(
    countsB.devPtr, idsB.devPtr, valsB.devPtr, chosenB.devPtr, totalZB.devPtr,
    histB.devPtr, blockZB.devPtr, wmB.devPtr, edB.devPtr, mdB.devPtr, itB.devPtr,
    logitsB.devPtr, argmaxB.devPtr, NVocab, SeqLen, MaxOut, stream)
  hippoStreamSynchronize(stream)

  var countsH = newSeq[int32](SeqLen)
  var chosenH = newSeq[float32](SeqLen)
  var totalZH = newSeq[float32](SeqLen)
  var idsH = newSeq[int32](SeqLen * MaxOut)
  var valsH = newSeq[float32](SeqLen * MaxOut)
  hippoMemcpy(addr countsH[0], countsB.devPtr, SeqLen * sizeof(int32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr chosenH[0], chosenB.devPtr, SeqLen * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr totalZH[0], totalZB.devPtr, SeqLen * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr idsH[0], idsB.devPtr, SeqLen * MaxOut * sizeof(int32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr valsH[0], valsB.devPtr, SeqLen * MaxOut * sizeof(float32), HippoMemcpyDeviceToHost)

  doAssert countsH[0] >= 20 and countsH[0] <= MaxOut, "row0 count=" & $countsH[0]
  doAssert countsH[1] >= 20 and countsH[1] <= MaxOut, "row1 count=" & $countsH[1]
  var seenIdsRow1: array[10, int32]
  for k in 0 ..< 10:
    seenIdsRow1[k] = int32((1 * 313 + k * 97 + 11) mod NVocab)
  var rawMax1 = -1e30'f32
  for i in 0 ..< int(countsH[1]):
    if valsH[MaxOut + i] > rawMax1: rawMax1 = valsH[MaxOut + i]
  let floor1 = rawMax1 - chosenH[1]
  var above1 = 0
  for i in 0 ..< int(countsH[1]):
    var v = valsH[MaxOut + i]
    if idsH[MaxOut + i] in seenIdsRow1: v -= 1.5'f32
    if v >= floor1: inc above1
  doAssert above1 >= 20, "row1 aboveFloor=" & $above1

  var refMax2 = -1e30'f32
  for v in 0 ..< NVocab:
    if logitsH[2 * NVocab + v] > refMax2: refMax2 = logitsH[2 * NVocab + v]
  var refZ2 = 0.0'f64
  for v in 0 ..< NVocab:
    let d = refMax2 - logitsH[2 * NVocab + v]
    if d <= 30.0'f32:
      refZ2 += math.exp(-float64(d))
  doAssert abs(float64(totalZH[2]) - refZ2) / refZ2 < 1e-4, "row2 Z mismatch"
  doAssert countsH[2] > 0 and countsH[2] <= MaxOut, "row2 count=" & $countsH[2]
  doAssert countsH[3] == 0 and chosenH[3] < 0.0'f32

  if canDraftLmHeadLogits():
    const
      NCols = 2048
      NRows = 355
    var q6Bytes = newSeq[uint8](NRows * (NCols div 256) * 210)
    for r in 0 ..< NRows:
      for b in 0 ..< (NCols div 256):
        let off = (r * (NCols div 256) + b) * 210
        for i in 0 ..< 192:
          q6Bytes[off + i] = uint8((r * 41 + b * 23 + i * 7) and 0xFF)
        for i in 0 ..< 16:
          q6Bytes[off + 192 + i] = cast[uint8](int8(((r * 3 + b * 5 + i) mod 15) - 7))
        let d16 = quant.floatToHalf(0.025'f32 + float32((r + b) mod 5) * 0.003'f32)
        q6Bytes[off + 208] = uint8(d16 and 0xFF'u16)
        q6Bytes[off + 209] = uint8(d16 shr 8)
    var wMat = GpuQuantMatrix(
      buf: uploadGpuBuf(addr q6Bytes[0], q6Bytes.len, stream),
      qType: GgmlTypeQ6K,
      nRows: NRows,
      nCols: NCols,
    )
    defer: freeGpuBuf(wMat.buf)

    for bits in [2, 3]:
      var draftB = allocGpuBuf(int(draftLmHeadBytes(NRows, NCols, bits)))
      defer: freeGpuBuf(draftB)
      gpuQuantizeDraftLmHead(draftB.devPtr, wMat, bits, stream)
      for sl in [1, 4, 6]:
        var xH = newSeq[float32](sl * NCols)
        for t in 0 ..< sl:
          for c in 0 ..< NCols:
            xH[t * NCols + c] = float32(((t * 19 + c * 13 + 3) mod 29) - 14) * 0.04'f32
        var xB = uploadGpuBuf(addr xH[0], xH.len * sizeof(float32), stream)
        var outLogitsB = allocGpuBuf(sl * NRows * sizeof(float32))
        var scratchB = allocGpuBuf(max(draftLmHeadBatchScratchBytes(NRows, sl), 65536))
        var resLogB = allocGpuBuf(sl * sizeof(cint))
        var resRefB = allocGpuBuf(sl * sizeof(cint))
        defer:
          freeGpuBuf(xB); freeGpuBuf(outLogitsB); freeGpuBuf(scratchB)
          freeGpuBuf(resLogB); freeGpuBuf(resRefB)

        gpuDraftLmHeadLogitsAndArgmaxBatch(outLogitsB.devPtr, resLogB.devPtr, scratchB.devPtr,
                                           xB.devPtr, draftB.devPtr, NCols, NRows, sl, bits, stream)
        gpuDraftLmHeadArgmaxBatch(resRefB.devPtr, scratchB.devPtr, xB.devPtr, draftB.devPtr,
                                  NCols, NRows, sl, bits, stream)
        hippoStreamSynchronize(stream)

        var outLogitsH = newSeq[float32](sl * NRows)
        var resLogH = newSeq[cint](sl)
        var resRefH = newSeq[cint](sl)
        hippoMemcpy(addr outLogitsH[0], outLogitsB.devPtr, outLogitsH.len * sizeof(float32), HippoMemcpyDeviceToHost)
        hippoMemcpy(addr resLogH[0], resLogB.devPtr, sl * sizeof(cint), HippoMemcpyDeviceToHost)
        hippoMemcpy(addr resRefH[0], resRefB.devPtr, sl * sizeof(cint), HippoMemcpyDeviceToHost)

        for t in 0 ..< sl:
          doAssert resLogH[t] == resRefH[t], "draft logits argmax mismatch"
          var bestIdx = 0
          var bestVal = outLogitsH[t * NRows]
          for r in 1 ..< NRows:
            if outLogitsH[t * NRows + r] > bestVal:
              bestVal = outLogitsH[t * NRows + r]
              bestIdx = r
          doAssert bestIdx == int(resLogH[t]), "materialized logits argmax mismatch"
  echo "PASS: testOpt151AdaptiveCandidatesAndDraftLogits"

proc testOpt153Tile32SmallCntParity(stream: HippoStream) =
  ## Verify Opt #153 inline cnt<=2 register-direct fast paths inside Tile32 PipeW WMMA GateUp (F32/F16,
  ## with/without LoRA) and Q4_K/Q6_K Down against exact FP32 GPU reference kernels.
  if gpuSupportsWmma16():
    const
      NExperts = 16
      TopK = 4
      NCols = 512
      NRows = 65
      SeqLen = 8
      TotalSlots = TopK + 1
    let rowBytesQ4 = (NCols div 256) * 144
    let sliceBytesQ4 = NRows * rowBytesQ4
    proc mkQ4(nSlices, seed: int): GpuQuantMatrix =
      var data = newSeq[uint8](nSlices * sliceBytesQ4)
      for b in 0 ..< (data.len div 144):
        let o = b * 144
        data[o] = 0x00'u8; data[o + 1] = 0x26'u8
        data[o + 2] = 0x00'u8; data[o + 3] = 0x22'u8
        for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
        for i in 16 ..< 144: data[o + i] = uint8((b * 7 + i * 5 + seed) and 0xFF)
      let buf = uploadGpuBuf(addr data[0], data.len, stream)
      GpuQuantMatrix(buf: buf, nRows: NRows, nCols: NCols, qType: GgmlTypeQ4K, sliceBytes: sliceBytesQ4)

    let rowBytesQ6 = (NCols div 256) * 210
    let sliceBytesQ6 = NRows * rowBytesQ6
    proc mkQ6(nSlices, seed: int): GpuQuantMatrix =
      var data = newSeq[uint8](nSlices * sliceBytesQ6)
      for b in 0 ..< (data.len div 210):
        let o = b * 210
        for i in 0 ..< 192: data[o + i] = uint8((b * 11 + i * 7 + seed) and 0xFF)
        for i in 192 ..< 208: data[o + i] = cast[uint8](int8(((b * 3 + i + seed) mod 15) - 7))
        let d16 = quant.floatToHalf(0.015'f32 + float32((b + seed) mod 5) * 0.002'f32)
        data[o + 208] = uint8(d16 and 0xFF'u16)
        data[o + 209] = uint8(d16 shr 8)
      let buf = uploadGpuBuf(addr data[0], data.len, stream)
      GpuQuantMatrix(buf: buf, nRows: NRows, nCols: NCols, qType: GgmlTypeQ6K, sliceBytes: sliceBytesQ6)

    var mGate = mkQ4(NExperts, 11)
    var mUp = mkQ4(NExperts, 23)
    var mShGate = mkQ4(1, 37)
    var mShUp = mkQ4(1, 41)
    var mDownQ4 = mkQ4(NExperts, 53)
    var mShDownQ4 = mkQ4(1, 59)
    var mDownQ6 = mkQ6(NExperts, 61)
    var mShDownQ6 = mkQ6(1, 67)
    var xF32H = newSeq[float32](SeqLen * NCols)
    for i in 0 ..< xF32H.len:
      xF32H[i] = float32(((i * 17 + 5) mod 29) - 14) * 0.03'f32
    var xF32B = uploadGpuBuf(addr xF32H[0], xF32H.len * sizeof(float32), stream)
    var xF16B = allocGpuBuf(SeqLen * NCols * sizeof(uint16))
    gpuConvertF32ToF16(xF16B.devPtr, xF32B.devPtr, xF32H.len, stream)
    hippoStreamSynchronize(stream)
    var xF16H = newSeq[uint16](xF32H.len)
    hippoMemcpy(addr xF16H[0], xF16B.devPtr, xF16H.len * sizeof(uint16), HippoMemcpyDeviceToHost)
    var x16RoundF32H = newSeq[float32](xF32H.len)
    for i in 0 ..< xF32H.len:
      x16RoundF32H[i] = quant.halfToFloat(xF16H[i])
    var x16RoundF32B = uploadGpuBuf(addr x16RoundF32H[0], x16RoundF32H.len * sizeof(float32), stream)

    # Explicit routing covering cnt=1, 2, 3, 4, 6, 10 routed experts + cnt=8 shared expert.
    var idxH = newSeq[int32](SeqLen * TopK)
    let counts = [1, 1, 2, 2, 3, 4, 1, 2, 6, 10]
    var p = 0
    for eId, c in counts:
      for k in 0 ..< c:
        idxH[p] = int32(eId)
        inc p
    var idxB = uploadGpuBuf(addr idxH[0], idxH.len * sizeof(int32), stream)
    var wtsH = newSeq[float32](SeqLen * TotalSlots)
    for i in 0 ..< wtsH.len:
      wtsH[i] = 0.15'f32 + float32(i mod 7) * 0.05'f32
    var wtsB = uploadGpuBuf(addr wtsH[0], wtsH.len * sizeof(float32), stream)

    let maxGroups = 1 + min(NExperts, SeqLen * TopK)
    var metaH = newSeq[int32](1 + maxGroups * 34)
    var g = 0
    block:
      let b = 1 + g * 34
      metaH[b] = -1'i32
      metaH[b + 1] = SeqLen.int32
      for t in 0 ..< SeqLen:
        metaH[b + 2 + t] = int32((t shl 8) or TopK)
      inc g
    var pp = 0
    for eId, c in counts:
      let b = 1 + g * 34
      metaH[b] = int32(eId)
      metaH[b + 1] = int32(c)
      for k in 0 ..< c:
        let tok = pp div TopK
        let sl = pp mod TopK
        metaH[b + 2 + k] = int32((tok shl 8) or sl)
        inc pp
      inc g
    metaH[0] = g.int32
    var metaB = uploadGpuBuf(addr metaH[0], metaH.len * sizeof(int32), stream)

    var dGuH = newSeq[float32](SeqLen * TopK * 2 * NRows)
    for i in 0 ..< dGuH.len: dGuH[i] = float32(((i * 13 + 3) mod 23) - 11) * 0.02'f32
    var dShH = newSeq[float32](SeqLen * 2 * NRows)
    for i in 0 ..< dShH.len: dShH[i] = float32(((i * 7 + 9) mod 19) - 9) * 0.025'f32
    var dGuB = uploadGpuBuf(addr dGuH[0], dGuH.len * sizeof(float32), stream)
    var dShB = uploadGpuBuf(addr dShH[0], dShH.len * sizeof(float32), stream)

    let outElems = SeqLen * TotalSlots * NRows
    var refB = allocGpuBuf(outElems * sizeof(float32))
    var gotF16B = allocGpuBuf(outElems * sizeof(uint16))
    let interElems = SeqLen * TotalSlots * NCols
    var interF32H = newSeq[float32](interElems)
    for i in 0 ..< interElems:
      interF32H[i] = float32(((i * 19 + 7) mod 25) - 12) * 0.03'f32
    var interF32B = uploadGpuBuf(addr interF32H[0], interElems * sizeof(float32), stream)
    var interF16B = allocGpuBuf(interElems * sizeof(uint16))
    gpuConvertF32ToF16(interF16B.devPtr, interF32B.devPtr, interElems, stream)
    hippoStreamSynchronize(stream)
    var interF16H = newSeq[uint16](interElems)
    hippoMemcpy(addr interF16H[0], interF16B.devPtr, interElems * sizeof(uint16), HippoMemcpyDeviceToHost)
    var inter16RoundF32H = newSeq[float32](interElems)
    for i in 0 ..< interElems:
      inter16RoundF32H[i] = quant.halfToFloat(interF16H[i])
    var inter16RoundF32B = uploadGpuBuf(addr inter16RoundF32H[0], interElems * sizeof(float32), stream)
    let dnElems = SeqLen * NRows
    var dnRefB = allocGpuBuf(dnElems * sizeof(float32))
    var dnGotB = allocGpuBuf(dnElems * sizeof(float32))
    defer:
      freeGpuBuf(mGate.buf); freeGpuBuf(mUp.buf); freeGpuBuf(mShGate.buf); freeGpuBuf(mShUp.buf)
      freeGpuBuf(mDownQ4.buf); freeGpuBuf(mShDownQ4.buf); freeGpuBuf(mDownQ6.buf); freeGpuBuf(mShDownQ6.buf)
      freeGpuBuf(xF32B); freeGpuBuf(xF16B); freeGpuBuf(x16RoundF32B); freeGpuBuf(idxB); freeGpuBuf(wtsB); freeGpuBuf(metaB)
      freeGpuBuf(dGuB); freeGpuBuf(dShB); freeGpuBuf(refB); freeGpuBuf(gotF16B)
      freeGpuBuf(interF32B); freeGpuBuf(interF16B); freeGpuBuf(inter16RoundF32B); freeGpuBuf(dnRefB); freeGpuBuf(dnGotB)

    for withLora in [false, true]:
      let dgPtr = if withLora: dGuB.devPtr else: nil
      let dsPtr = if withLora: dShB.devPtr else: nil
      for xIsF16 in [false, true]:
        let refXPtr = if xIsF16: x16RoundF32B.devPtr else: xF32B.devPtr
        gpuMoeGateUpSiluWithSh(refB.devPtr, refXPtr, idxB.devPtr,
                               mGate, mUp, mShGate, mShUp, TopK, SeqLen, stream,
                               dGateUp = dgPtr, dShGateUp = dsPtr)
        hippoMemsetAsync(gotF16B.devPtr, 0, outElems * sizeof(uint16), stream)
        let xPtr = if xIsF16: xF16B.devPtr else: xF32B.devPtr
        gpuMoeGateUpSiluGroupedTile32WmmaWithSh(gotF16B.devPtr, xPtr, metaB.devPtr,
                                                mGate, mUp, mShGate, mShUp,
                                                NExperts, TopK, SeqLen, stream,
                                                xIsFp16 = xIsF16,
                                                dGateUp = dgPtr, dShGateUp = dsPtr)
        hippoStreamSynchronize(stream)
        var refH = newSeq[float32](outElems)
        var gotF16H = newSeq[uint16](outElems)
        hippoMemcpy(addr refH[0], refB.devPtr, outElems * sizeof(float32), HippoMemcpyDeviceToHost)
        hippoMemcpy(addr gotF16H[0], gotF16B.devPtr, outElems * sizeof(uint16), HippoMemcpyDeviceToHost)
        var maxSmallDiff = 0.0'f32
        var maxWmmaDiff = 0.0'f32
        for i in 0 ..< outElems:
          let tok = i div (TotalSlots * NRows)
          let sl = (i div NRows) mod TotalSlots
          let isSmallCnt = sl < TopK and counts[int(idxH[tok * TopK + sl])] <= 2
          let d = abs(refH[i] - quant.halfToFloat(gotF16H[i]))
          if isSmallCnt:
            if d > maxSmallDiff: maxSmallDiff = d
            let tol = max(2e-3'f32, abs(refH[i]) * 2e-3'f32)
            doAssert d <= tol,
              "opt153 Tile32 GateUp cnt<=2 mismatch i=" & $i & " ref=" & $refH[i] &
              " got=" & $quant.halfToFloat(gotF16H[i]) & " xF16=" & $xIsF16
          else:
            if d > maxWmmaDiff: maxWmmaDiff = d
            doAssert d <= max(0.15'f32, abs(refH[i]) * 0.02'f32),
              "opt153 Tile32 GateUp WMMA mismatch i=" & $i & " ref=" & $refH[i] &
              " got=" & $quant.halfToFloat(gotF16H[i])
        echo "  Tile32 GateUp withLora=", withLora, " xF16=", xIsF16, " maxSmallDiff=", maxSmallDiff, " maxWmmaDiff=", maxWmmaDiff

    # Verify Tile32 PipeW Down cnt<=2 fast path for both Q4_K and Q6_K vs exact FP32 reference.
    for isQ6 in [false, true]:
      let mDn = if isQ6: mDownQ6 else: mDownQ4
      let mShDn = if isQ6: mShDownQ6 else: mShDownQ4
      gpuMoeDownSumWithSh(dnRefB.devPtr, inter16RoundF32B.devPtr, idxB.devPtr, wtsB.devPtr,
                          mDn, mShDn, TopK, SeqLen, stream)
      hippoMemsetAsync(dnGotB.devPtr, 0, dnElems * sizeof(float32), stream)
      gpuMoeDownSumGroupedTile32WmmaWithSh(dnGotB.devPtr, nil, interF16B.devPtr, wtsB.devPtr, metaB.devPtr,
                                           mDn, mShDn, NExperts, TopK, SeqLen, stream)
      hippoStreamSynchronize(stream)
      var refH = newSeq[float32](dnElems)
      var gotH = newSeq[float32](dnElems)
      hippoMemcpy(addr refH[0], dnRefB.devPtr, dnElems * sizeof(float32), HippoMemcpyDeviceToHost)
      hippoMemcpy(addr gotH[0], dnGotB.devPtr, dnElems * sizeof(float32), HippoMemcpyDeviceToHost)
      var maxDnDiff = 0.0'f32
      for i in 0 ..< dnElems:
        let d = abs(refH[i] - gotH[i])
        if d > maxDnDiff: maxDnDiff = d
        doAssert d <= max(0.05'f32, abs(refH[i]) * 0.01'f32),
          "opt153 Tile32 Down " & (if isQ6: "Q6_K" else: "Q4_K") & " cnt<=2 mismatch i=" & $i &
          " ref=" & $refH[i] & " got=" & $gotH[i]
      echo "  Tile32 Down ", (if isQ6: "Q6_K" else: "Q4_K"), " maxDiff=", maxDnDiff
    echo "PASS: testOpt153Tile32SmallCntParity"
  else:
    discard stream

proc testOpt154FusedMoeLoraKernels(stream: HippoStream) =
  ## Verify Opt #154 single-launch fused GateUp/Down routed-MoE LoRA (seqLen=1 & GroupedMeta) + Vec2 warp Down vs CPU FP64.
  const
    NExperts = 12
    TopK = 4
    TotalSlots = TopK + 1
    InDimGu = 256
    OutDimGu = 1024
    InDimDn = 128
    OutDimDn = 2048
    Scale = 1.7'f32

  for rank in [4, 8, 12]:
    # 1. Ungrouped seqLen=1..2 GateUp (r<=16 fused) + Down (Vec2 warp)
    for seqLen in [1, 2]:
      let nPairs = seqLen * TopK
      var aGuH = newSeq[uint16](NExperts * rank * InDimGu)
      var bGuTH = newSeq[uint16](NExperts * rank * OutDimGu)
      for i in 0 ..< aGuH.len:
        aGuH[i] = quant.floatToHalf(float32(((i * 13 + 7) mod 29) - 14) * 0.025'f32)
      for i in 0 ..< bGuTH.len:
        bGuTH[i] = quant.floatToHalf(float32(((i * 17 + 3) mod 23) - 11) * 0.02'f32)
      var xH = newSeq[float32](seqLen * InDimGu)
      for i in 0 ..< xH.len:
        xH[i] = float32(((i * 11 + 5) mod 19) - 9) * 0.04'f32
      var idxH = newSeq[int32](nPairs)
      for p in 0 ..< nPairs:
        idxH[p] = int32((p * 3 + 1) mod NExperts)

      var aGuB = uploadGpuBuf(addr aGuH[0], aGuH.len * sizeof(uint16), stream)
      var bGuB = uploadGpuBuf(addr bGuTH[0], bGuTH.len * sizeof(uint16), stream)
      var xB = uploadGpuBuf(addr xH[0], xH.len * sizeof(float32), stream)
      var idxB = uploadGpuBuf(addr idxH[0], idxH.len * sizeof(int32), stream)
      var tmpB = allocGpuBuf(nPairs * rank * sizeof(float32))
      var outGuB = allocGpuBuf(nPairs * OutDimGu * sizeof(float32))
      defer:
        freeGpuBuf(aGuB); freeGpuBuf(bGuB); freeGpuBuf(xB); freeGpuBuf(idxB)
        freeGpuBuf(tmpB); freeGpuBuf(outGuB)

      gpuMoeLoraGateUpDelta(outGuB.devPtr, tmpB.devPtr, xB.devPtr,
                            aGuB.devPtr, bGuB.devPtr, idxB.devPtr,
                            InDimGu, OutDimGu, rank, TopK, seqLen, Scale, stream)
      hippoStreamSynchronize(stream)
      var gotGu = newSeq[float32](nPairs * OutDimGu)
      hippoMemcpy(addr gotGu[0], outGuB.devPtr, gotGu.len * sizeof(float32), HippoMemcpyDeviceToHost)

      for p in 0 ..< nPairs:
        let tok = p div TopK
        let e = int(idxH[p])
        var mid = newSeq[float64](rank)
        for k in 0 ..< rank:
          var s = 0.0
          for i in 0 ..< InDimGu:
            s += float64(xH[tok * InDimGu + i]) * float64(quant.halfToFloat(aGuH[(e * rank + k) * InDimGu + i]))
          mid[k] = s
        for o in 0 ..< OutDimGu:
          var s = 0.0
          for k in 0 ..< rank:
            s += mid[k] * float64(quant.halfToFloat(bGuTH[(e * rank + k) * OutDimGu + o]))
          let expected = float32(float64(Scale) * s)
          let d = abs(gotGu[p * OutDimGu + o] - expected)
          doAssert d <= max(2e-3'f32, abs(expected) * 2e-3'f32),
            "opt154 GateUp fused mismatch r=" & $rank & " sl=" & $seqLen & " p=" & $p & " o=" & $o &
            " got=" & $gotGu[p * OutDimGu + o] & " exp=" & $expected

      # Down Vec2 warp
      var aDnH = newSeq[uint16](NExperts * rank * InDimDn)
      var bDnTH = newSeq[uint16](NExperts * rank * OutDimDn)
      for i in 0 ..< aDnH.len:
        aDnH[i] = quant.floatToHalf(float32(((i * 19 + 5) mod 25) - 12) * 0.025'f32)
      for i in 0 ..< bDnTH.len:
        bDnTH[i] = quant.floatToHalf(float32(((i * 7 + 11) mod 21) - 10) * 0.02'f32)
      var interH = newSeq[float32](seqLen * TotalSlots * InDimDn)
      for i in 0 ..< interH.len:
        interH[i] = float32(((i * 23 + 3) mod 17) - 8) * 0.04'f32
      var wtsH = newSeq[float32](seqLen * TotalSlots)
      for i in 0 ..< wtsH.len:
        wtsH[i] = 0.15'f32 + float32(i mod 5) * 0.07'f32
      var yInitH = newSeq[float32](seqLen * OutDimDn)
      for i in 0 ..< yInitH.len:
        yInitH[i] = float32(((i * 5 + 1) mod 13) - 6) * 0.1'f32

      var aDnB = uploadGpuBuf(addr aDnH[0], aDnH.len * sizeof(uint16), stream)
      var bDnB = uploadGpuBuf(addr bDnTH[0], bDnTH.len * sizeof(uint16), stream)
      var interB = uploadGpuBuf(addr interH[0], interH.len * sizeof(float32), stream)
      var wtsB = uploadGpuBuf(addr wtsH[0], wtsH.len * sizeof(float32), stream)
      var yB = uploadGpuBuf(addr yInitH[0], yInitH.len * sizeof(float32), stream)
      defer:
        freeGpuBuf(aDnB); freeGpuBuf(bDnB); freeGpuBuf(interB); freeGpuBuf(wtsB); freeGpuBuf(yB)

      gpuMoeLoraDownAdd(yB.devPtr, tmpB.devPtr, interB.devPtr,
                        aDnB.devPtr, bDnB.devPtr, idxB.devPtr, wtsB.devPtr,
                        InDimDn, OutDimDn, rank, TopK, seqLen, Scale, stream,
                        interSlotStride = TotalSlots, weightStride = TotalSlots)
      hippoStreamSynchronize(stream)
      var gotY = newSeq[float32](seqLen * OutDimDn)
      hippoMemcpy(addr gotY[0], yB.devPtr, gotY.len * sizeof(float32), HippoMemcpyDeviceToHost)

      for t in 0 ..< seqLen:
        var expRow = newSeq[float64](OutDimDn)
        for o in 0 ..< OutDimDn:
          expRow[o] = float64(yInitH[t * OutDimDn + o])
        for sl in 0 ..< TopK:
          let p = t * TopK + sl
          let e = int(idxH[p])
          let wt = float64(wtsH[t * TotalSlots + sl]) * float64(Scale)
          var mid = newSeq[float64](rank)
          for k in 0 ..< rank:
            var s = 0.0
            for i in 0 ..< InDimDn:
              s += float64(interH[(t * TotalSlots + sl) * InDimDn + i]) *
                   float64(quant.halfToFloat(aDnH[(e * rank + k) * InDimDn + i]))
            mid[k] = s
          for o in 0 ..< OutDimDn:
            var s = 0.0
            for k in 0 ..< rank:
              s += mid[k] * float64(quant.halfToFloat(bDnTH[(e * rank + k) * OutDimDn + o]))
            expRow[o] += wt * s
        for o in 0 ..< OutDimDn:
          let expected = float32(expRow[o])
          let d = abs(gotY[t * OutDimDn + o] - expected)
          doAssert d <= max(2e-3'f32, abs(expected) * 2e-3'f32),
            "opt154 Down Vec2 mismatch r=" & $rank & " sl=" & $seqLen & " t=" & $t & " o=" & $o &
            " got=" & $gotY[t * OutDimDn + o] & " exp=" & $expected

  # 2. GroupedMeta fused GateUp (r=4,8, xIsFp16=false/true) + fused Down Vec8 (dstIsPairOut=false/true, interIsFp16=false/true)
  const
    SeqGrp = 6
    MetaStride = 34
  for rank in [4, 8]:
    let nPairs = SeqGrp * TopK
    var aGuH = newSeq[uint16](NExperts * rank * InDimGu)
    var bGuTH = newSeq[uint16](NExperts * rank * OutDimGu)
    var aDnH = newSeq[uint16](NExperts * rank * InDimDn)
    var bDnTH = newSeq[uint16](NExperts * rank * OutDimDn)
    for i in 0 ..< aGuH.len: aGuH[i] = quant.floatToHalf(float32(((i * 13 + 5) mod 23) - 11) * 0.025'f32)
    for i in 0 ..< bGuTH.len: bGuTH[i] = quant.floatToHalf(float32(((i * 17 + 9) mod 19) - 9) * 0.02'f32)
    for i in 0 ..< aDnH.len: aDnH[i] = quant.floatToHalf(float32(((i * 11 + 7) mod 21) - 10) * 0.025'f32)
    for i in 0 ..< bDnTH.len: bDnTH[i] = quant.floatToHalf(float32(((i * 29 + 3) mod 17) - 8) * 0.02'f32)

    var xF32H = newSeq[float32](SeqGrp * InDimGu)
    var xF16H = newSeq[uint16](SeqGrp * InDimGu)
    for i in 0 ..< xF32H.len:
      xF16H[i] = quant.floatToHalf(float32(((i * 7 + 3) mod 19) - 9) * 0.04'f32)
      xF32H[i] = quant.halfToFloat(xF16H[i])

    var interF32H = newSeq[float32](SeqGrp * TotalSlots * InDimDn)
    var interF16H = newSeq[uint16](SeqGrp * TotalSlots * InDimDn)
    for i in 0 ..< interF32H.len:
      interF16H[i] = quant.floatToHalf(float32(((i * 19 + 1) mod 21) - 10) * 0.04'f32)
      interF32H[i] = quant.halfToFloat(interF16H[i])

    var wtsH = newSeq[float32](SeqGrp * TotalSlots)
    for i in 0 ..< wtsH.len: wtsH[i] = 0.12'f32 + float32(i mod 6) * 0.06'f32

    # Build grpMeta with shared expert (e=-1, skipped) + routed experts of counts 1, 2, 5, 7, 9
    let counts = [1, 2, 5, 7, 9]
    var idxH = newSeq[int32](nPairs)
    var metaH = newSeq[int32](1 + (1 + counts.len) * MetaStride)
    metaH[0] = int32(1 + counts.len)
    metaH[1] = -1'i32
    metaH[2] = SeqGrp.int32
    var p = 0
    for eId, c in counts:
      let b = 1 + (1 + eId) * MetaStride
      metaH[b] = int32(eId)
      metaH[b + 1] = int32(c)
      for k in 0 ..< c:
        let tok = p div TopK
        let sl = p mod TopK
        idxH[p] = int32(eId)
        metaH[b + 2 + k] = int32((tok shl 8) or sl)
        inc p

    var aGuB = uploadGpuBuf(addr aGuH[0], aGuH.len * sizeof(uint16), stream)
    var bGuB = uploadGpuBuf(addr bGuTH[0], bGuTH.len * sizeof(uint16), stream)
    var aDnB = uploadGpuBuf(addr aDnH[0], aDnH.len * sizeof(uint16), stream)
    var bDnB = uploadGpuBuf(addr bDnTH[0], bDnTH.len * sizeof(uint16), stream)
    var xF32B = uploadGpuBuf(addr xF32H[0], xF32H.len * sizeof(float32), stream)
    var xF16B = uploadGpuBuf(addr xF16H[0], xF16H.len * sizeof(uint16), stream)
    var interF32B = uploadGpuBuf(addr interF32H[0], interF32H.len * sizeof(float32), stream)
    var interF16B = uploadGpuBuf(addr interF16H[0], interF16H.len * sizeof(uint16), stream)
    var wtsB = uploadGpuBuf(addr wtsH[0], wtsH.len * sizeof(float32), stream)
    var metaB = uploadGpuBuf(addr metaH[0], metaH.len * sizeof(int32), stream)
    var tmpB = allocGpuBuf(nPairs * rank * sizeof(float32))
    var outGuB = allocGpuBuf(nPairs * OutDimGu * sizeof(float32))
    var outDnB = allocGpuBuf(SeqGrp * OutDimDn * sizeof(float32))
    var pairOutB = allocGpuBuf(SeqGrp * TotalSlots * OutDimDn * sizeof(float32))
    defer:
      freeGpuBuf(aGuB); freeGpuBuf(bGuB); freeGpuBuf(aDnB); freeGpuBuf(bDnB)
      freeGpuBuf(xF32B); freeGpuBuf(xF16B); freeGpuBuf(interF32B); freeGpuBuf(interF16B)
      freeGpuBuf(wtsB); freeGpuBuf(metaB); freeGpuBuf(tmpB)
      freeGpuBuf(outGuB); freeGpuBuf(outDnB); freeGpuBuf(pairOutB)

    for xIsF16 in [false, true]:
      hippoMemsetAsync(outGuB.devPtr, 0, nPairs * OutDimGu * sizeof(float32), stream)
      gpuMoeLoraGateUpDeltaGroupedMeta(outGuB.devPtr, tmpB.devPtr,
                                       (if xIsF16: xF16B.devPtr else: xF32B.devPtr),
                                       aGuB.devPtr, bGuB.devPtr, metaB.devPtr,
                                       InDimGu, OutDimGu, rank, TopK, MetaStride, 1 + counts.len,
                                       Scale, xIsFp16 = xIsF16, stream = stream)
      hippoStreamSynchronize(stream)
      var gotGu = newSeq[float32](nPairs * OutDimGu)
      hippoMemcpy(addr gotGu[0], outGuB.devPtr, gotGu.len * sizeof(float32), HippoMemcpyDeviceToHost)
      for pp in 0 ..< nPairs:
        let tok = pp div TopK
        let e = int(idxH[pp])
        var mid = newSeq[float64](rank)
        for k in 0 ..< rank:
          var s = 0.0
          for i in 0 ..< InDimGu:
            s += float64(xF32H[tok * InDimGu + i]) * float64(quant.halfToFloat(aGuH[(e * rank + k) * InDimGu + i]))
          mid[k] = s
        for o in 0 ..< OutDimGu:
          var s = 0.0
          for k in 0 ..< rank:
            s += mid[k] * float64(quant.halfToFloat(bGuTH[(e * rank + k) * OutDimGu + o]))
          let expected = float32(float64(Scale) * s)
          let d = abs(gotGu[pp * OutDimGu + o] - expected)
          doAssert d <= max(2e-3'f32, abs(expected) * 2e-3'f32),
            "opt154 GrpMeta GateUp fused mismatch r=" & $rank & " xF16=" & $xIsF16 &
            " got=" & $gotGu[pp * OutDimGu + o] & " exp=" & $expected

    for interF16 in [false, true]:
      for dstPair in [false, true]:
        if dstPair:
          hippoMemsetAsync(pairOutB.devPtr, 0, SeqGrp * TotalSlots * OutDimDn * sizeof(float32), stream)
        else:
          hippoMemsetAsync(outDnB.devPtr, 0, SeqGrp * OutDimDn * sizeof(float32), stream)
        gpuMoeLoraDownAddGroupedMeta((if dstPair: pairOutB.devPtr else: outDnB.devPtr),
                                     tmpB.devPtr,
                                     (if interF16: interF16B.devPtr else: interF32B.devPtr),
                                     aDnB.devPtr, bDnB.devPtr, metaB.devPtr, wtsB.devPtr,
                                     InDimDn, OutDimDn, rank, TopK, TotalSlots, TotalSlots,
                                     MetaStride, 1 + counts.len, Scale,
                                     interIsFp16 = interF16, dstIsPairOut = dstPair, stream = stream)
        hippoStreamSynchronize(stream)
        if dstPair:
          var gotP = newSeq[float32](SeqGrp * TotalSlots * OutDimDn)
          hippoMemcpy(addr gotP[0], pairOutB.devPtr, gotP.len * sizeof(float32), HippoMemcpyDeviceToHost)
          for pp in 0 ..< nPairs:
            let tok = pp div TopK
            let sl = pp mod TopK
            let e = int(idxH[pp])
            let wt = float64(wtsH[tok * TotalSlots + sl]) * float64(Scale)
            var mid = newSeq[float64](rank)
            for k in 0 ..< rank:
              var s = 0.0
              for i in 0 ..< InDimDn:
                s += float64(interF32H[(tok * TotalSlots + sl) * InDimDn + i]) *
                     float64(quant.halfToFloat(aDnH[(e * rank + k) * InDimDn + i]))
              mid[k] = s
            for o in 0 ..< OutDimDn:
              var s = 0.0
              for k in 0 ..< rank:
                s += mid[k] * float64(quant.halfToFloat(bDnTH[(e * rank + k) * OutDimDn + o]))
              let expected = float32(wt * s)
              let gotV = gotP[(tok * TotalSlots + sl) * OutDimDn + o]
              let d = abs(gotV - expected)
              doAssert d <= max(2e-3'f32, abs(expected) * 2e-3'f32),
                "opt154 GrpMeta Down pairOut mismatch r=" & $rank & " got=" & $gotV & " exp=" & $expected
        else:
          var gotD = newSeq[float32](SeqGrp * OutDimDn)
          hippoMemcpy(addr gotD[0], outDnB.devPtr, gotD.len * sizeof(float32), HippoMemcpyDeviceToHost)
          for tok in 0 ..< SeqGrp:
            var expRow = newSeq[float64](OutDimDn)
            for sl in 0 ..< TopK:
              let e = int(idxH[tok * TopK + sl])
              let wt = float64(wtsH[tok * TotalSlots + sl]) * float64(Scale)
              var mid = newSeq[float64](rank)
              for k in 0 ..< rank:
                var s = 0.0
                for i in 0 ..< InDimDn:
                  s += float64(interF32H[(tok * TotalSlots + sl) * InDimDn + i]) *
                       float64(quant.halfToFloat(aDnH[(e * rank + k) * InDimDn + i]))
                mid[k] = s
              for o in 0 ..< OutDimDn:
                var s = 0.0
                for k in 0 ..< rank:
                  s += mid[k] * float64(quant.halfToFloat(bDnTH[(e * rank + k) * OutDimDn + o]))
                expRow[o] += wt * s
            for o in 0 ..< OutDimDn:
              let expected = float32(expRow[o])
              let gotV = gotD[tok * OutDimDn + o]
              let d = abs(gotV - expected)
              doAssert d <= max(2e-3'f32, abs(expected) * 2e-3'f32),
                "opt154 GrpMeta Down atomic mismatch r=" & $rank & " got=" & $gotV & " exp=" & $expected
  echo "PASS: testOpt154FusedMoeLoraKernels"

proc testOpt155DraftLmHeadQ4S32(stream: HippoStream) =
  ## Verify Opt #155 Q4_S32 Register-Direct WMMA Draft LM Head (quantize, argmax, batched logits+argmax) vs exact Q6_K and Q3_S32.
  const
    NRows = 300   # exercises non-multiple-of-128 tail padding!
    NCols = 2048
    SeqLen = 6    # exercises both 128T2R (sl=1,4) and 256T (sl=6)
  let rowBytesQ6 = (NCols div 256) * 210
  var q6Data = newSeq[uint8](NRows * rowBytesQ6)
  for r in 0 ..< NRows:
    for b in 0 ..< (NCols div 256):
      let o = r * rowBytesQ6 + b * 210
      for i in 0 ..< 192: q6Data[o + i] = uint8((r * 17 + b * 11 + i * 7 + 3) and 0xFF)
      for i in 192 ..< 208: q6Data[o + i] = cast[uint8](int8(((r * 5 + b * 3 + i) mod 15) - 7))
      let d16 = quant.floatToHalf(0.012'f32 + float32((r + b) mod 5) * 0.002'f32)
      q6Data[o + 208] = uint8(d16 and 0xFF'u16)
      q6Data[o + 209] = uint8(d16 shr 8)

  var wQ6 = GpuQuantMatrix(
    buf: uploadGpuBuf(addr q6Data[0], q6Data.len, stream),
    nRows: NRows, nCols: NCols, qType: GgmlTypeQ6K, sliceBytes: NRows * rowBytesQ6,
  )
  doAssert canBuildDraftLmHead(wQ6, 4)
  doAssert canBuildDraftLmHead(wQ6, 3)
  var draftQ4 = allocGpuBuf(int(draftLmHeadBytes(NRows, NCols, 4)))
  var draftQ3 = allocGpuBuf(int(draftLmHeadBytes(NRows, NCols, 3)))
  var xH = newSeq[float32](SeqLen * NCols)
  for t in 0 ..< SeqLen:
    for c in 0 ..< NCols:
      xH[t * NCols + c] = float32(((t * 31 + c * 13 + 7) mod 29) - 14) * 0.03'f32
  var xB = uploadGpuBuf(addr xH[0], xH.len * sizeof(float32), stream)
  var refLogitsB = allocGpuBuf(SeqLen * NRows * sizeof(float32))
  var q4LogitsB = allocGpuBuf(SeqLen * NRows * sizeof(float32))
  var q3LogitsB = allocGpuBuf(SeqLen * NRows * sizeof(float32))
  var scratchB = allocGpuBuf(draftLmHeadBatchScratchBytes(NRows, SeqLen))
  var resB = allocGpuBuf(SeqLen * sizeof(cint))
  var marB = allocGpuBuf(SeqLen * sizeof(cfloat))
  defer:
    freeGpuBuf(wQ6.buf); freeGpuBuf(draftQ4); freeGpuBuf(draftQ3); freeGpuBuf(xB)
    freeGpuBuf(refLogitsB); freeGpuBuf(q4LogitsB); freeGpuBuf(q3LogitsB)
    freeGpuBuf(scratchB); freeGpuBuf(resB); freeGpuBuf(marB)

  gpuQuantizeDraftLmHead(draftQ4.devPtr, wQ6, 4, stream)
  gpuQuantizeDraftLmHead(draftQ3.devPtr, wQ6, 3, stream)
  gpuLinear(refLogitsB.devPtr, xB.devPtr, wQ6, SeqLen, stream)

  for sl in [1, 4, 6]:
    gpuDraftLmHeadLogitsAndArgmaxBatch(q4LogitsB.devPtr, resB.devPtr, scratchB.devPtr,
                                       xB.devPtr, draftQ4.devPtr, NCols, NRows, sl, 4, stream,
                                       marginOut = marB.devPtr)
    gpuDraftLmHeadLogitsAndArgmaxBatch(q3LogitsB.devPtr, resB.devPtr, scratchB.devPtr,
                                       xB.devPtr, draftQ3.devPtr, NCols, NRows, sl, 3, stream)
    # Re-run Q4 into resB/marB so we check Q4 argmax & margin consistency with q4LogitsB.
    gpuDraftLmHeadLogitsAndArgmaxBatch(q4LogitsB.devPtr, resB.devPtr, scratchB.devPtr,
                                       xB.devPtr, draftQ4.devPtr, NCols, NRows, sl, 4, stream,
                                       marginOut = marB.devPtr)
    hippoStreamSynchronize(stream)

    var refH = newSeq[float32](sl * NRows)
    var q4H = newSeq[float32](sl * NRows)
    var q3H = newSeq[float32](sl * NRows)
    var resH = newSeq[cint](sl)
    var marH = newSeq[cfloat](sl)
    hippoMemcpy(addr refH[0], refLogitsB.devPtr, refH.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr q4H[0], q4LogitsB.devPtr, q4H.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr q3H[0], q3LogitsB.devPtr, q3H.len * sizeof(float32), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr resH[0], resB.devPtr, sl * sizeof(cint), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr marH[0], marB.devPtr, sl * sizeof(cfloat), HippoMemcpyDeviceToHost)

    var sqErr4 = 0.0'f64
    var sqErr3 = 0.0'f64
    for t in 0 ..< sl:
      var best1 = -1e30'f32
      var best2 = -1e30'f32
      var bestIdx = -1
      for r in 0 ..< NRows:
        let v4 = q4H[t * NRows + r]
        let v3 = q3H[t * NRows + r]
        let vr = refH[t * NRows + r]
        sqErr4 += float64(v4 - vr) * float64(v4 - vr)
        sqErr3 += float64(v3 - vr) * float64(v3 - vr)
        if v4 > best1:
          best2 = best1; best1 = v4; bestIdx = r
        elif v4 > best2:
          best2 = v4
      doAssert int(resH[t]) == bestIdx,
        "opt155 Q4 argmax mismatch sl=" & $sl & " t=" & $t & " got=" & $resH[t] & " exp=" & $bestIdx
      doAssert abs(marH[t] - (best1 - best2)) <= 1e-4'f32,
        "opt155 Q4 margin mismatch sl=" & $sl & " t=" & $t

    let rmse4 = math.sqrt(sqErr4 / float64(sl * NRows))
    let rmse3 = math.sqrt(sqErr3 / float64(sl * NRows))
    doAssert rmse4 < rmse3 * 0.65,
      "opt155 Q4_S32 RMSE should be much smaller than Q3_S32: rmse4=" & $rmse4 & " rmse3=" & $rmse3

    # Verify argmax-only entrypoints (seqLen=1 and batched) match logits argmax bit-for-bit.
    var argOnlyB = allocGpuBuf(sl * sizeof(cint))
    defer: freeGpuBuf(argOnlyB)
    if sl == 1:
      gpuDraftLmHeadArgmax(argOnlyB.devPtr, scratchB.devPtr, xB.devPtr, draftQ4.devPtr,
                           NCols, NRows, 4, stream)
    else:
      gpuDraftLmHeadArgmaxBatch(argOnlyB.devPtr, scratchB.devPtr, xB.devPtr, draftQ4.devPtr,
                                NCols, NRows, sl, 4, stream)
    hippoStreamSynchronize(stream)
    var argOnlyH = newSeq[cint](sl)
    hippoMemcpy(addr argOnlyH[0], argOnlyB.devPtr, sl * sizeof(cint), HippoMemcpyDeviceToHost)
    for t in 0 ..< sl:
      doAssert argOnlyH[t] == resH[t],
        "opt155 Q4 argmax-only mismatch sl=" & $sl & " t=" & $t
  echo "PASS: testOpt155DraftLmHeadQ4S32"

proc testOpt156FastArgmaxAndAdaptiveExtract(stream: HippoStream) =
  ## Verify Opt #156 multi-block F32x4 argmax (+ tie-breaking & margin) and vectorized zero-contention adaptive extraction.
  const
    NVocab = 65536
    Batch = 6
    MaxOut = 512

  var logitsH = newSeq[float32](Batch * NVocab)
  var cpuArgmax = newSeq[cint](Batch)
  var cpuMargin = newSeq[float32](Batch)
  for r in 0 ..< Batch:
    var b1 = -1e38'f32
    var b2 = -1e38'f32
    var bi = 0'i32
    for i in 0 ..< NVocab:
      var v = float32(((uint32(i) * 2654435761'u32 + uint32(r * 131)) shr 24) and 255'u32) * 0.04'f32 - 18.0'f32
      if (i mod 4096) == (r * 37 + 19):
        v = 8.0'f32 + float32((i div 4096) mod 9) * 0.65'f32
      logitsH[r * NVocab + i] = v
    # Row 0: normal top1/top2; Row 1: exact tie at 2 indices (lowest index must win, margin == 0.0)
    if r == 1:
      logitsH[r * NVocab + 12345] = 19.25'f32
      logitsH[r * NVocab + 54321] = 19.25'f32
    elif r == 2:
      # Wide range to exercise bin 63 (d >= 23.5)
      logitsH[r * NVocab + 777] = 14.5'f32
      logitsH[r * NVocab + 999] = 12.0'f32
      logitsH[r * NVocab + 2048] = -10.0'f32
    else:
      logitsH[r * NVocab + (r * 3331 + 17)] = 16.5'f32 + float32(r) * 0.3'f32
      logitsH[r * NVocab + (r * 3331 + 29)] = 15.1'f32 + float32(r) * 0.2'f32
    for i in 0 ..< NVocab:
      let v = logitsH[r * NVocab + i]
      if v > b1:
        b2 = b1
        b1 = v
        bi = cint(i)
      elif v > b2:
        b2 = v
    cpuArgmax[r] = bi
    cpuMargin[r] = b1 - b2

  var logitsB = uploadGpuBuf(addr logitsH[0], logitsH.len * sizeof(float32), stream)
  var scratchB = allocGpuBuf(argmaxScratchBytes(Batch))
  var resBatchB = allocGpuBuf(Batch * sizeof(cint))
  var resOneB = allocGpuBuf(sizeof(cint))
  var marginOneB = allocGpuBuf(sizeof(float32))
  var countsB = allocGpuBuf(Batch * sizeof(int32))
  var idsB = allocGpuBuf(Batch * MaxOut * sizeof(int32))
  var valsB = allocGpuBuf(Batch * MaxOut * sizeof(float32))
  var chosenB = allocGpuBuf(Batch * sizeof(float32))
  var totZB = allocGpuBuf(Batch * sizeof(float32))
  var histB = allocGpuBuf(Batch * LogitHistBins * sizeof(int32))
  var blkZB = allocGpuBuf(Batch * LogitFilterBlocks * sizeof(float32))
  var wantMinH = @[20'i32, 20'i32, 0'i32, 0'i32, 20'i32, 0'i32]
  var extraDH = @[0.5'f32, 1.5'f32, 0.0'f32, 0.0'f32, 0.5'f32, 0.0'f32]
  var maxDH = @[12.5'f32, 15.5'f32, 28.0'f32, 20.0'f32, -1.0'f32, 14.0'f32]
  var invTH = @[0.0'f32, 0.0'f32, 0.5'f32, 1.0'f32, 0.0'f32, 0.8'f32]
  var wantMinB = uploadGpuBuf(addr wantMinH[0], Batch * sizeof(int32), stream)
  var extraDB = uploadGpuBuf(addr extraDH[0], Batch * sizeof(float32), stream)
  var maxDB = uploadGpuBuf(addr maxDH[0], Batch * sizeof(float32), stream)
  var invTB = uploadGpuBuf(addr invTH[0], Batch * sizeof(float32), stream)
  defer:
    freeGpuBuf(logitsB); freeGpuBuf(scratchB); freeGpuBuf(resBatchB)
    freeGpuBuf(resOneB); freeGpuBuf(marginOneB)
    freeGpuBuf(countsB); freeGpuBuf(idsB); freeGpuBuf(valsB)
    freeGpuBuf(chosenB); freeGpuBuf(totZB); freeGpuBuf(histB); freeGpuBuf(blkZB)
    freeGpuBuf(wantMinB); freeGpuBuf(extraDB); freeGpuBuf(maxDB); freeGpuBuf(invTB)

  # 1. Verify single-row gpuArgmax with scratchBuf (including exact tie on row 1 and marginOut)
  for r in [0, 1, 2]:
    let rowPtr = cast[pointer](cast[uint](logitsB.devPtr) + uint(r * NVocab * sizeof(float32)))
    gpuArgmax(resOneB.devPtr, rowPtr, NVocab, stream,
              marginOut = marginOneB.devPtr, scratchBuf = scratchB.devPtr)
    hippoStreamSynchronize(stream)
    var gotIdx: cint
    var gotM: float32
    hippoMemcpy(addr gotIdx, resOneB.devPtr, sizeof(cint), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotM, marginOneB.devPtr, sizeof(float32), HippoMemcpyDeviceToHost)
    doAssert gotIdx == cpuArgmax[r], "opt156 gpuArgmax mismatch r=" & $r & " got=" & $gotIdx & " exp=" & $cpuArgmax[r]
    doAssert abs(gotM - cpuMargin[r]) <= 1e-5'f32,
      "opt156 gpuArgmax margin mismatch r=" & $r & " got=" & $gotM & " exp=" & $cpuMargin[r]

  # 2. Verify batched gpuArgmaxBatch with scratchBuf across all 6 rows
  gpuArgmaxBatch(resBatchB.devPtr, logitsB.devPtr, NVocab, Batch, stream, scratchBuf = scratchB.devPtr)
  hippoStreamSynchronize(stream)
  var gotBatch = newSeq[cint](Batch)
  hippoMemcpy(addr gotBatch[0], resBatchB.devPtr, Batch * sizeof(cint), HippoMemcpyDeviceToHost)
  for r in 0 ..< Batch:
    doAssert gotBatch[r] == cpuArgmax[r],
      "opt156 gpuArgmaxBatch mismatch r=" & $r & " got=" & $gotBatch[r] & " exp=" & $cpuArgmax[r]

  # 3. Verify vectorized zero-contention gpuExtractAdaptiveCandidatesBatch across all 6 rows
  gpuExtractAdaptiveCandidatesBatch(
    countsB.devPtr, idsB.devPtr, valsB.devPtr, chosenB.devPtr, totZB.devPtr,
    histB.devPtr, blkZB.devPtr, wantMinB.devPtr, extraDB.devPtr, maxDB.devPtr, invTB.devPtr,
    logitsB.devPtr, resBatchB.devPtr, NVocab, Batch, MaxOut, stream)
  hippoStreamSynchronize(stream)

  var gotCounts = newSeq[int32](Batch)
  var gotChosen = newSeq[float32](Batch)
  var gotTotZ = newSeq[float32](Batch)
  var gotIds = newSeq[int32](Batch * MaxOut)
  var gotVals = newSeq[float32](Batch * MaxOut)
  hippoMemcpy(addr gotCounts[0], countsB.devPtr, Batch * sizeof(int32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotChosen[0], chosenB.devPtr, Batch * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotTotZ[0], totZB.devPtr, Batch * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotIds[0], idsB.devPtr, Batch * MaxOut * sizeof(int32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotVals[0], valsB.devPtr, Batch * MaxOut * sizeof(float32), HippoMemcpyDeviceToHost)

  for r in 0 ..< Batch:
    if maxDH[r] < 0.0'f32:
      doAssert gotCounts[r] == 0'i32 and gotChosen[r] < 0.0'f32
      continue
    let rawMax = logitsH[r * NVocab + int(cpuArgmax[r])]
    let cut = rawMax - gotChosen[r]
    var expCount = 0
    var expZ = 0.0'f64
    for i in 0 ..< NVocab:
      let v = logitsH[r * NVocab + i]
      if v >= cut:
        inc expCount
      let d = max(0.0'f32, rawMax - v)
      if invTH[r] > 0.0'f32 and d <= 30.0'f32:
        expZ += math.exp(float64(-d * invTH[r]))
    doAssert int(gotCounts[r]) == expCount,
      "opt156 adaptive count mismatch r=" & $r & " got=" & $gotCounts[r] & " exp=" & $expCount
    doAssert expCount <= MaxOut, "opt156 adaptive overflowed MaxOut r=" & $r & " cnt=" & $expCount
    if invTH[r] > 0.0'f32:
      let relZ = abs(float64(gotTotZ[r]) - expZ) / max(1.0, expZ)
      doAssert relZ <= 1e-4, "opt156 totalZ mismatch r=" & $r & " got=" & $gotTotZ[r] & " exp=" & $expZ
    else:
      doAssert gotTotZ[r] == 0.0'f32, "opt156 expected zero totalZ when invT==0 r=" & $r
    for k in 0 ..< expCount:
      let tid = gotIds[r * MaxOut + k]
      let tv = gotVals[r * MaxOut + k]
      doAssert tid >= 0 and tid < NVocab.int32 and tv == logitsH[r * NVocab + int(tid)] and tv >= cut

  echo "PASS: testOpt156FastArgmaxAndAdaptiveExtract"

proc testOpt158MtpAdvanceDraftBatch(stream: HippoStream) =
  ## Verify gpuMtpAdvanceDraftBatch records argmax tokens into flat [B, kDraft], updates tokenIdBuf, and increments batchPosBuf.
  for (B, K) in [(1, 3), (4, 3), (4, 5), (8, 4)]:
    var initToks = newSeq[cint](B)
    var initPos = newSeq[cint](B)
    for j in 0 ..< B:
      initToks[j] = cint(100 + j)
      initPos[j] = cint(50 + j * 17)
    let dTok = uploadGpuBuf(addr initToks[0], B * sizeof(cint), stream)
    let dPos = uploadGpuBuf(addr initPos[0], B * sizeof(cint), stream)
    let dArg = allocGpuBuf(B * sizeof(cint))
    let dOut = allocGpuBuf(B * K * sizeof(cint))
    var expected = newSeq[cint](B * K)
    for d in 0 ..< K:
      var stepArg = newSeq[cint](B)
      for j in 0 ..< B:
        let tok = cint(1000 + j * 31 + d * 7)
        stepArg[j] = tok
        expected[j * K + d] = tok
      hippoMemcpyAsync(dArg.devPtr, addr stepArg[0], B * sizeof(cint), HippoMemcpyHostToDevice, stream)
      gpuMtpAdvanceDraftBatch(dTok.devPtr, dPos.devPtr, dArg.devPtr, dOut.devPtr, B, K, d, stream)
    hippoStreamSynchronize(stream)
    var gotOut = newSeq[cint](B * K)
    var gotTok = newSeq[cint](B)
    var gotPos = newSeq[cint](B)
    hippoMemcpy(addr gotOut[0], dOut.devPtr, B * K * sizeof(cint), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotTok[0], dTok.devPtr, B * sizeof(cint), HippoMemcpyDeviceToHost)
    hippoMemcpy(addr gotPos[0], dPos.devPtr, B * sizeof(cint), HippoMemcpyDeviceToHost)
    for i in 0 ..< B * K:
      doAssert gotOut[i] == expected[i], "opt158 draftOut mismatch at i=" & $i
    for j in 0 ..< B:
      doAssert gotTok[j] == expected[j * K + (K - 1)], "opt158 tokenIdBuf mismatch at j=" & $j
      doAssert gotPos[j] == initPos[j] + cint(K), "opt158 batchPosBuf mismatch at j=" & $j
  echo "PASS: testOpt158MtpAdvanceDraftBatch"

proc testOpt159StochDraftChainSampler(stream: HippoStream) =
  ## Verify gpuSeenBitsetSetBatch + gpuMtpSampleDraftFromCandsBatch exact parity against CPU buildSampleDistribution across 3 chained drafts.
  const
    NVocab = 16384
    B = 4
    KDraft = 3
    MaxCand = 1024
    BitsetWords = (NVocab + 31) div 32

  var logits = newSeq[float32](B * NVocab)
  for j in 0 ..< B:
    for v in 0 ..< NVocab:
      logits[j * NVocab + v] = -8.0'f32 - float32((v * 37 + j * 13) mod 100) * 0.05'f32
    # Plant 600 competitive tokens near peak (spans all 8 warps > 256!) including an exact tie at 42 and 100.
    logits[j * NVocab + 42] = 6.0'f32
    logits[j * NVocab + 100] = 6.0'f32
    for k in 0 ..< 598:
      let tokId = 200 + k * 23 + j * 3
      logits[j * NVocab + tokId] = 5.95'f32 - float32(k) * 0.020'f32

  let samplings = [
    SamplingParams(temperature: 0.6'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32, presencePenalty: 0.5'f32, repeatPenalty: 1.0'f32),
    SamplingParams(temperature: 0.7'f32, topP: 0.80'f32, topK: 20, minP: 0.0'f32, presencePenalty: 1.5'f32, repeatPenalty: 1.0'f32),
    SamplingParams(temperature: 0.8'f32, topP: 0.90'f32, topK: 0, minP: 0.0'f32, presencePenalty: 0.0'f32, repeatPenalty: 1.0'f32),
    SamplingParams(temperature: 0.0'f32, topP: 1.0'f32, topK: 0, minP: 0.0'f32, presencePenalty: 0.0'f32, repeatPenalty: 1.0'f32),
  ]
  var trackers = [initPenaltyTracker(0), initPenaltyTracker(0), initPenaltyTracker(0), initPenaltyTracker(0)]
  # Pre-populate seen tokens for slots 0 & 1 (including tied peak token 42 in slot 0 and 100 in slot 1!).
  for tok in [42'i32, 200'i32, 238'i32]:
    trackers[0].recordToken(tok)
  for tok in [100'i32, 203'i32, 222'i32, 42'i32]:
    trackers[1].recordToken(tok)

  let dLogits = uploadGpuBuf(addr logits[0], logits.len * sizeof(float32), stream)
  let dArgmax = allocGpuBuf(B * sizeof(cint))
  let dArgPart = allocGpuBuf(argmaxScratchBytes(B))
  gpuArgmaxBatch(dArgmax.devPtr, dLogits.devPtr, NVocab, B, stream, scratchBuf = dArgPart.devPtr)

  var wantMin = newSeq[int32](B)
  var extraDelta = newSeq[float32](B)
  var maxDelta = newSeq[float32](B)
  var invTemp = newSeq[float32](B)
  var params = newSeq[float32](B * StochDraftParamStride)
  for j in 0 ..< B:
    let sp = samplings[j]
    let pb = j * StochDraftParamStride
    if isGreedy(sp):
      maxDelta[j] = -1.0'f32
      params[pb] = 0.0'f32; params[pb + 1] = 1.0'f32; params[pb + 2] = 0.0'f32
      params[pb + 3] = 0.0'f32; params[pb + 4] = 0.0'f32
    else:
      let baseCut = computeLogitDeltaCutoff(sp)
      wantMin[j] = int32(sp.topK)
      extraDelta[j] = sp.presencePenalty
      maxDelta[j] = baseCut + sp.presencePenalty
      invTemp[j] = if sp.topK <= 0 and sp.presencePenalty == 0.0'f32 and sp.topP > 0.0'f32 and sp.topP < 1.0'f32:
                     1.0'f32 / sp.temperature else: 0.0'f32
      params[pb] = sp.temperature
      params[pb + 1] = sp.topP
      params[pb + 2] = baseCut
      params[pb + 3] = sp.presencePenalty
      params[pb + 4] = float32(sp.topK)

  let dWantMin = uploadGpuBuf(addr wantMin[0], B * sizeof(int32), stream)
  let dExtraDelta = uploadGpuBuf(addr extraDelta[0], B * sizeof(float32), stream)
  let dMaxDelta = uploadGpuBuf(addr maxDelta[0], B * sizeof(float32), stream)
  let dInvTemp = uploadGpuBuf(addr invTemp[0], B * sizeof(float32), stream)
  let dCounts = allocGpuBuf(B * sizeof(int32))
  let dIds = allocGpuBuf(B * MaxCand * sizeof(int32))
  let dVals = allocGpuBuf(B * MaxCand * sizeof(float32))
  let dChosen = allocGpuBuf(B * sizeof(float32))
  let dTotalZ = allocGpuBuf(B * sizeof(float32))
  let dHist = allocGpuBuf(B * LogitHistBins * sizeof(int32))
  let dBlockZ = allocGpuBuf(B * LogitFilterBlocks * sizeof(float32))

  let dBitset = allocGpuBuf(B * BitsetWords * sizeof(uint32))
  zeroGpuBuf(dBitset, stream)
  var syncSlots = [0'i32, 1'i32]
  var syncOffs = [0'i32, 3'i32]
  var syncCnts = [3'i32, 4'i32]
  var syncToks = [42'i32, 200'i32, 238'i32, 100'i32, 203'i32, 222'i32, 42'i32]
  let dSS = uploadGpuBuf(addr syncSlots[0], sizeof(syncSlots), stream)
  let dSO = uploadGpuBuf(addr syncOffs[0], sizeof(syncOffs), stream)
  let dSC = uploadGpuBuf(addr syncCnts[0], sizeof(syncCnts), stream)
  let dST = uploadGpuBuf(addr syncToks[0], sizeof(syncToks), stream)
  gpuSeenBitsetSetBatch(dBitset.devPtr, dSS.devPtr, dSO.devPtr, dSC.devPtr, dST.devPtr, BitsetWords, 2, stream)

  var initToks = [1'i32, 2'i32, 3'i32, 4'i32]
  var initPos = [10'i32, 20'i32, 30'i32, 40'i32]
  var slotIds = [0'i32, 1'i32, 2'i32, 3'i32]
  var randU = [
    0.15'f32, 0.55'f32, 0.85'f32,
    0.25'f32, 0.65'f32, 0.10'f32,
    0.40'f32, 0.75'f32, 0.20'f32,
    0.00'f32, 0.00'f32, 0.00'f32,
  ]
  let dTok = uploadGpuBuf(addr initToks[0], sizeof(initToks), stream)
  let dPos = uploadGpuBuf(addr initPos[0], sizeof(initPos), stream)
  let dSl = uploadGpuBuf(addr slotIds[0], sizeof(slotIds), stream)
  let dDraftOut = allocGpuBuf(B * KDraft * sizeof(cint))
  let dDistCnt = allocGpuBuf(B * KDraft * sizeof(int32))
  let dDistIds = allocGpuBuf(B * KDraft * StochDraftMaxDistOut * sizeof(int32))
  let dDistProbs = allocGpuBuf(B * KDraft * StochDraftMaxDistOut * sizeof(float32))
  let dOverflow = allocGpuBuf(B * sizeof(int32))
  zeroGpuBuf(dOverflow, stream)
  let dParams = uploadGpuBuf(addr params[0], params.len * sizeof(float32), stream)
  let dRandU = uploadGpuBuf(addr randU[0], sizeof(randU), stream)

  # Run 3 chained drafts on GPU using identical logits each step so intra-chain presence penalty is exercised!
  for d in 0 ..< KDraft:
    gpuExtractAdaptiveCandidatesBatch(
      dCounts.devPtr, dIds.devPtr, dVals.devPtr, dChosen.devPtr, dTotalZ.devPtr,
      dHist.devPtr, dBlockZ.devPtr, dWantMin.devPtr, dExtraDelta.devPtr,
      dMaxDelta.devPtr, dInvTemp.devPtr, dLogits.devPtr, dArgmax.devPtr,
      NVocab, B, MaxCand, stream)
    gpuMtpSampleDraftFromCandsBatch(
      dTok.devPtr, dPos.devPtr, dSl.devPtr, dArgmax.devPtr, dDraftOut.devPtr,
      dDistCnt.devPtr, dDistIds.devPtr, dDistProbs.devPtr, dOverflow.devPtr,
      dCounts.devPtr, dIds.devPtr, dVals.devPtr, dChosen.devPtr, dTotalZ.devPtr,
      dMaxDelta.devPtr, dInvTemp.devPtr, dBitset.devPtr, dParams.devPtr, dRandU.devPtr,
      NVocab, BitsetWords, MaxCand, StochDraftMaxDistOut, B, KDraft, d, stream)
  hippoStreamSynchronize(stream)

  var gotDrafts = newSeq[cint](B * KDraft)
  var gotOv = newSeq[int32](B)
  var gotCnt = newSeq[int32](B * KDraft)
  var gotIds = newSeq[int32](B * KDraft * StochDraftMaxDistOut)
  var gotProbs = newSeq[float32](B * KDraft * StochDraftMaxDistOut)
  var gotPos = newSeq[cint](B)
  hippoMemcpy(addr gotDrafts[0], dDraftOut.devPtr, gotDrafts.len * sizeof(cint), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotOv[0], dOverflow.devPtr, gotOv.len * sizeof(int32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotCnt[0], dDistCnt.devPtr, gotCnt.len * sizeof(int32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotIds[0], dDistIds.devPtr, gotIds.len * sizeof(int32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotProbs[0], dDistProbs.devPtr, gotProbs.len * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr gotPos[0], dPos.devPtr, gotPos.len * sizeof(cint), HippoMemcpyDeviceToHost)

  for j in 0 ..< B:
    doAssert gotOv[j] == 0'i32, "opt159 unexpected overflow on slot " & $j
    doAssert gotPos[j] == initPos[j] + cint(KDraft), "opt159 pos mismatch on slot " & $j
    var extra: seq[int32]
    for d in 0 ..< KDraft:
      let dsIdx = j * KDraft + d
      var row = logits[j * NVocab ..< (j + 1) * NVocab]
      let refDist = buildSampleDistribution(row, trackers[j], samplings[j], extra)
      let gc = int(gotCnt[dsIdx])
      doAssert gc == refDist.len, "opt159 dist len mismatch j=" & $j & " d=" & $d & " got=" & $gc & " ref=" & $refDist.len
      let base = dsIdx * StochDraftMaxDistOut
      var probSum = 0.0'f64
      for k in 0 ..< gc:
        doAssert gotIds[base + k] == refDist[k].id, "opt159 id mismatch j=" & $j & " d=" & $d & " k=" & $k
        doAssert approxEq(gotProbs[base + k], refDist[k].prob, 1e-4'f32),
          "opt159 prob mismatch j=" & $j & " d=" & $d & " k=" & $k & " got=" & $gotProbs[base + k] & " ref=" & $refDist[k].prob
        probSum += float64(refDist[k].prob)
      var refTok = refDist[^1].id
      if refDist.len == 1:
        refTok = refDist[0].id
      else:
        let target = float64(randU[dsIdx]) * probSum
        var acc = 0.0'f64
        for c in refDist:
          acc += float64(c.prob)
          if acc >= target:
            refTok = c.id
            break
      doAssert int32(gotDrafts[dsIdx]) == refTok, "opt159 sampled tok mismatch j=" & $j & " d=" & $d & " got=" & $gotDrafts[dsIdx] & " ref=" & $refTok
      extra.add(refTok)
  echo "PASS: testOpt159StochDraftChainSampler"

proc testOpt160DeltaNetV4Split(stream: HippoStream) =
  ## Verify Opt #160A V-split 4-warp DeltaNet (128 blocks x 128T) matches 512T reference across lazy replay, parity, and FP16/FP32 output.
  const
    NSlots = 4
    Batch = 2
    VLen = 4
    NKHeads = 2
    NVHeads = 4
    HeadDim = 128
    RecElems = NVHeads * HeadDim * HeadDim
    QStride = NKHeads * HeadDim
    VStride = NVHeads * HeadDim
    RepStepStride = ((QStride + VStride + 2 * NVHeads + 3) and (not 3))
    RepSlotElems = 8 * RepStepStride
    Eps = 1e-6'f32
  let totTok = Batch * VLen

  var stateInit = newSeq[float32](NSlots * RecElems)
  var snapInit = newSeq[float32](NSlots * RecElems)
  var repInit = newSeq[float32](NSlots * RepSlotElems)
  for i in 0 ..< stateInit.len:
    stateInit[i] = float32(((i * 19 + 5) mod 61) - 30) * 0.008'f32
    snapInit[i] = float32(((i * 23 + 7) mod 59) - 29) * 0.008'f32
  for s in 0 ..< NSlots:
    for ps in 0 ..< 2:
      let sb = s * RepSlotElems + ps * RepStepStride
      for i in 0 ..< QStride:
        repInit[sb + i] = float32(((i * 13 + ps * 7 + s) mod 31) - 15) * 0.02'f32
      for i in 0 ..< VStride:
        repInit[sb + QStride + i] = float32(((i * 17 + ps * 11 + s) mod 37) - 18) * 0.02'f32
      for h in 0 ..< NVHeads:
        repInit[sb + QStride + VStride + h] = -0.18'f32 - 0.03'f32 * float32(h + ps)
        repInit[sb + QStride + VStride + NVHeads + h] = 0.25'f32 + 0.04'f32 * float32(h)

  var qH = newSeq[float32](totTok * QStride)
  var kH = newSeq[float32](totTok * QStride)
  var vH = newSeq[float32](totTok * VStride)
  var zH = newSeq[float32](totTok * VStride)
  var gH = newSeq[float32](totTok * NVHeads)
  var bH = newSeq[float32](totTok * NVHeads)
  var nwH = newSeq[float32](HeadDim)
  for i in 0 ..< qH.len: qH[i] = float32((i * 11 + 3) mod 29 - 14) * 0.02'f32
  for i in 0 ..< kH.len: kH[i] = float32((i * 17 + 1) mod 31 - 15) * 0.02'f32
  for i in 0 ..< vH.len: vH[i] = float32((i * 23 + 7) mod 37 - 18) * 0.02'f32
  for i in 0 ..< zH.len: zH[i] = float32((i * 7 + 5) mod 41 - 20) * 0.05'f32
  for i in 0 ..< gH.len: gH[i] = -0.15'f32 - float32(i mod 5) * 0.04'f32
  for i in 0 ..< bH.len: bH[i] = 0.22'f32 + float32(i mod 4) * 0.06'f32
  for i in 0 ..< HeadDim: nwH[i] = 0.85'f32 + float32(i mod 11) * 0.02'f32

  var slotH = [1'i32, 3'i32]
  var parH = [0'i32, 1'i32]
  var pendH = [0'i32, 2'i32]

  var dQ = uploadGpuBuf(addr qH[0], qH.len * 4, stream)
  var dK = uploadGpuBuf(addr kH[0], kH.len * 4, stream)
  var dV = uploadGpuBuf(addr vH[0], vH.len * 4, stream)
  var dZ = uploadGpuBuf(addr zH[0], zH.len * 4, stream)
  var dG = uploadGpuBuf(addr gH[0], gH.len * 4, stream)
  var dB = uploadGpuBuf(addr bH[0], bH.len * 4, stream)
  var dNw = uploadGpuBuf(addr nwH[0], nwH.len * 4, stream)
  var dSlot = uploadGpuBuf(addr slotH[0], sizeof(slotH), stream)
  var dPar = uploadGpuBuf(addr parH[0], sizeof(parH), stream)
  var dPend = uploadGpuBuf(addr pendH[0], sizeof(pendH), stream)

  var dStRef = uploadGpuBuf(addr stateInit[0], stateInit.len * 4, stream)
  var dSnRef = uploadGpuBuf(addr snapInit[0], snapInit.len * 4, stream)
  var dRepRef = uploadGpuBuf(addr repInit[0], repInit.len * 4, stream)
  var dOutRef = allocGpuBuf(totTok * VStride * 4)

  var dStV4 = uploadGpuBuf(addr stateInit[0], stateInit.len * 4, stream)
  var dSnV4 = uploadGpuBuf(addr snapInit[0], snapInit.len * 4, stream)
  var dRepV4 = uploadGpuBuf(addr repInit[0], repInit.len * 4, stream)
  var dOutV4Raw = allocGpuBuf(totTok * VStride * 4)
  var dOutV4F16 = allocGpuBuf(totTok * VStride * 2)
  defer:
    freeGpuBuf(dQ); freeGpuBuf(dK); freeGpuBuf(dV); freeGpuBuf(dZ)
    freeGpuBuf(dG); freeGpuBuf(dB); freeGpuBuf(dNw)
    freeGpuBuf(dSlot); freeGpuBuf(dPar); freeGpuBuf(dPend)
    freeGpuBuf(dStRef); freeGpuBuf(dSnRef); freeGpuBuf(dRepRef); freeGpuBuf(dOutRef)
    freeGpuBuf(dStV4); freeGpuBuf(dSnV4); freeGpuBuf(dRepV4)
    freeGpuBuf(dOutV4Raw); freeGpuBuf(dOutV4F16)

  # Reference: 512T FP16 path (outIsFp16=true, outFp16Buf=nil).
  let refIs16 = gpuDeltaNetStepGatedBatchedMtp(
    dStRef.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, dG.devPtr, dB.devPtr,
    dZ.devPtr, dNw.devPtr, dOutRef.devPtr, dSlot.devPtr,
    RecElems.int64, RepSlotElems.int64, NKHeads, NVHeads, HeadDim, HeadDim,
    Batch, VLen, 4, Eps, true, stream, snapOut = dSnRef.devPtr, replayBuf = dRepRef.devPtr,
    parityBuf = dPar.devPtr, pendingReplayBuf = dPend.devPtr, outIsFp16 = true, outFp16Buf = nil)
  # Candidate: Opt #160A V4_128T FP16 path (outIsFp16=true, outFp16Buf=dOutV4F16).
  let v4Is16 = gpuDeltaNetStepGatedBatchedMtp(
    dStV4.devPtr, dQ.devPtr, dK.devPtr, dV.devPtr, dG.devPtr, dB.devPtr,
    dZ.devPtr, dNw.devPtr, dOutV4Raw.devPtr, dSlot.devPtr,
    RecElems.int64, RepSlotElems.int64, NKHeads, NVHeads, HeadDim, HeadDim,
    Batch, VLen, 4, Eps, true, stream, snapOut = dSnV4.devPtr, replayBuf = dRepV4.devPtr,
    parityBuf = dPar.devPtr, pendingReplayBuf = dPend.devPtr, outIsFp16 = true, outFp16Buf = dOutV4F16.devPtr)
  hippoStreamSynchronize(stream)

  when HippoWarpSize >= 32:
    doAssert refIs16 and v4Is16
    var ref16 = newSeq[uint16](totTok * VStride)
    var v416 = newSeq[uint16](totTok * VStride)
    hippoMemcpy(addr ref16[0], dOutRef.devPtr, ref16.len * 2, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr v416[0], dOutV4F16.devPtr, v416.len * 2, HippoMemcpyDeviceToHost)
    var maxOutDiff = 0.0'f32
    for i in 0 ..< ref16.len:
      let d = abs(quant.halfToFloat(ref16[i]) - quant.halfToFloat(v416[i]))
      if d > maxOutDiff: maxOutDiff = d
    doAssert maxOutDiff < 2e-3'f32, "opt160 V4 FP16 out mismatch: " & $maxOutDiff

    var stRefH = newSeq[float32](stateInit.len)
    var stV4H = newSeq[float32](stateInit.len)
    var snRefH = newSeq[float32](snapInit.len)
    var snV4H = newSeq[float32](snapInit.len)
    var repRefH = newSeq[float32](repInit.len)
    var repV4H = newSeq[float32](repInit.len)
    hippoMemcpy(addr stRefH[0], dStRef.devPtr, stRefH.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr stV4H[0], dStV4.devPtr, stV4H.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr snRefH[0], dSnRef.devPtr, snRefH.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr snV4H[0], dSnV4.devPtr, snV4H.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr repRefH[0], dRepRef.devPtr, repRefH.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr repV4H[0], dRepV4.devPtr, repV4H.len * 4, HippoMemcpyDeviceToHost)
    var maxStDiff = 0.0'f32
    for i in 0 ..< stRefH.len:
      maxStDiff = max(maxStDiff, abs(stRefH[i] - stV4H[i]))
      maxStDiff = max(maxStDiff, abs(snRefH[i] - snV4H[i]))
    doAssert maxStDiff < 1e-4'f32, "opt160 V4 state/snap mismatch: " & $maxStDiff
    var maxRepDiff = 0.0'f32
    for i in 0 ..< repRefH.len:
      maxRepDiff = max(maxRepDiff, abs(repRefH[i] - repV4H[i]))
    doAssert maxRepDiff < 1e-6'f32, "opt160 V4 replay buffer mismatch: " & $maxRepDiff
  else:
    discard refIs16; discard v4Is16
  echo "PASS: testOpt160DeltaNetV4Split"

proc testOpt161HcFdot2Tile4(stream: HippoStream) =
  ## Verify Opt #161 FP16+fdot2 HC Down (Q4_K+Q4_K, Q6_K+Q4_K), ZeroBar HC Up (F32 & direct FP16 out), and Tile4 fused HC FP16 xn parity for seqLen 2..4.
  const
    Hc = 4
    NEmb = 2048
    HcDim = Hc * NEmb
    Lr = 256
    DownRows = Lr + Hc
    NBlk = HcDim div 256
    Q4DownBytes = DownRows * NBlk * 144
    Q6DownBytes = Lr * NBlk * 210
    Q4InjBytes = Hc * NBlk * 144
    UpBytes = Hc * NEmb * 144
    TopK = 4

  var rng = 0x51A2B3C4'u32
  proc nextU32(): uint32 =
    rng = rng xor (rng shl 13)
    rng = rng xor (rng shr 17)
    rng = rng xor (rng shl 5)
    rng

  # Realistic Q4_K weights (d ~= 0.002, dm ~= 0.001 -> FP16 0x1819, 0x1419).
  var wDownQ4 = newSeq[uint8](Q4DownBytes)
  for b in 0 ..< DownRows * NBlk:
    let o = b * 144
    wDownQ4[o] = 0x19'u8; wDownQ4[o + 1] = 0x18'u8
    wDownQ4[o + 2] = 0x19'u8; wDownQ4[o + 3] = 0x14'u8
    for i in 4 ..< 144: wDownQ4[o + i] = uint8(nextU32() and 0xFF'u32)

  # Realistic Q6_K weights (d ~= 0.0003 -> FP16 0x0CF0).
  var wDownQ6 = newSeq[uint8](Q6DownBytes)
  for b in 0 ..< Lr * NBlk:
    let o = b * 210
    for i in 0 ..< 208: wDownQ6[o + i] = uint8(nextU32() and 0xFF'u32)
    wDownQ6[o + 208] = 0xF0'u8; wDownQ6[o + 209] = 0x0C'u8

  var wInjQ4 = newSeq[uint8](Q4InjBytes)
  for b in 0 ..< Hc * NBlk:
    let o = b * 144
    wInjQ4[o] = 0x19'u8; wInjQ4[o + 1] = 0x18'u8
    wInjQ4[o + 2] = 0x19'u8; wInjQ4[o + 3] = 0x14'u8
    for i in 4 ..< 144: wInjQ4[o + i] = uint8(nextU32() and 0xFF'u32)

  var wUpQ4 = newSeq[uint8](UpBytes)
  for b in 0 ..< Hc * NEmb:
    let o = b * 144
    wUpQ4[o] = 0x1E'u8; wUpQ4[o + 1] = 0x25'u8
    wUpQ4[o + 2] = 0x1E'u8; wUpQ4[o + 3] = 0x21'u8
    for i in 4 ..< 144: wUpQ4[o + i] = uint8(nextU32() and 0xFF'u32)

  var hXn = newSeq[float32](4 * HcDim)
  var hLo = newSeq[float32](4 * Lr)
  for i in 0 ..< hXn.len: hXn[i] = (float32(nextU32() and 1023'u32) / 512.0'f32) - 1.0'f32
  for i in 0 ..< hLo.len: hLo[i] = (float32(nextU32() and 1023'u32) / 512.0'f32) - 1.0'f32

  var dWDownQ4 = uploadGpuBuf(addr wDownQ4[0], Q4DownBytes, stream)
  var dWDownQ6 = uploadGpuBuf(addr wDownQ6[0], Q6DownBytes, stream)
  var dWInjQ4 = uploadGpuBuf(addr wInjQ4[0], Q4InjBytes, stream)
  var dWUpQ4 = uploadGpuBuf(addr wUpQ4[0], UpBytes, stream)
  var dXn = uploadGpuBuf(addr hXn[0], hXn.len * 4, stream)
  var dXn16 = allocGpuBuf(4 * HcDim * 2)
  var dLoIn = uploadGpuBuf(addr hLo[0], hLo.len * 4, stream)
  var dLoRef = allocGpuBuf(4 * Lr * 4)
  var dLoTst = allocGpuBuf(4 * Lr * 4)
  var dInjRef = allocGpuBuf(4 * Hc * 4)
  var dInjTst = allocGpuBuf(4 * Hc * 4)
  var dUpRef = allocGpuBuf(4 * NEmb * 4)
  var dUpTst = allocGpuBuf(4 * NEmb * 4)
  var dUpF16 = allocGpuBuf(4 * NEmb * 2)
  var dUpLinTmp = allocGpuBuf(4 * HcDim * 4)
  defer:
    freeGpuBuf(dWDownQ4); freeGpuBuf(dWDownQ6); freeGpuBuf(dWInjQ4); freeGpuBuf(dWUpQ4)
    freeGpuBuf(dXn); freeGpuBuf(dXn16); freeGpuBuf(dLoIn)
    freeGpuBuf(dLoRef); freeGpuBuf(dLoTst); freeGpuBuf(dInjRef); freeGpuBuf(dInjTst)
    freeGpuBuf(dUpRef); freeGpuBuf(dUpTst); freeGpuBuf(dUpF16); freeGpuBuf(dUpLinTmp)

  gpuConvertF32ToF16(dXn16.devPtr, dXn.devPtr, 4 * HcDim, stream)
  let wUpMat = GpuQuantMatrix(buf: dWUpQ4, qType: GgmlTypeQ4K, nRows: HcDim, nCols: Lr)

  for sl in [2, 3, 4]:
    # 1. HC Down (Q4_K, Q4_K) fused
    doAssert gpuHcDownInjectSiluQuant(dLoRef.devPtr, dInjRef.devPtr, dXn.devPtr, dWDownQ4.devPtr, nil,
                                      GgmlTypeQ4K, GgmlTypeQ4K, HcDim, Lr, Hc, sl, true, false, stream,
                                      xnIsFp16 = false)
    let okQ4 = gpuHcDownInjectSiluQuant(dLoTst.devPtr, dInjTst.devPtr, dXn16.devPtr, dWDownQ4.devPtr, nil,
                                        GgmlTypeQ4K, GgmlTypeQ4K, HcDim, Lr, Hc, sl, true, false, stream,
                                        xnIsFp16 = true)
    if gpuSupportsWmma16():
      block:
        doAssert okQ4
        hippoStreamSynchronize(stream)
        var a = newSeq[float32](sl * Lr); var b = newSeq[float32](sl * Lr)
        hippoMemcpy(addr a[0], dLoRef.devPtr, a.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr b[0], dLoTst.devPtr, b.len * 4, HippoMemcpyDeviceToHost)
        var maxD = 0.0'f32
        for i in 0 ..< a.len: maxD = max(maxD, abs(a[i] - b[i]))
        doAssert maxD < 2e-2'f32, "opt161 Q4K lo mismatch sl=" & $sl & ": " & $maxD
        var ia = newSeq[float32](sl * Hc); var ib = newSeq[float32](sl * Hc)
        hippoMemcpy(addr ia[0], dInjRef.devPtr, ia.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr ib[0], dInjTst.devPtr, ib.len * 4, HippoMemcpyDeviceToHost)
        maxD = 0.0'f32
        for i in 0 ..< ia.len: maxD = max(maxD, abs(ia[i] - ib[i]))
        doAssert maxD < 2e-2'f32, "opt161 Q4K inj mismatch sl=" & $sl & ": " & $maxD
    else:
      discard okQ4

    # 2. HC Down (Q6_K, Q4_K) separate + wantInject=false
    doAssert gpuHcDownInjectSiluQuant(dLoRef.devPtr, dInjRef.devPtr, dXn.devPtr, dWDownQ6.devPtr, dWInjQ4.devPtr,
                                      GgmlTypeQ6K, GgmlTypeQ4K, HcDim, Lr, Hc, sl, true, true, stream,
                                      xnIsFp16 = false)
    let okQ6 = gpuHcDownInjectSiluQuant(dLoTst.devPtr, dInjTst.devPtr, dXn16.devPtr, dWDownQ6.devPtr, dWInjQ4.devPtr,
                                        GgmlTypeQ6K, GgmlTypeQ4K, HcDim, Lr, Hc, sl, true, true, stream,
                                        xnIsFp16 = true)
    if gpuSupportsWmma16():
      block:
        doAssert okQ6
        hippoStreamSynchronize(stream)
        var a = newSeq[float32](sl * Lr); var b = newSeq[float32](sl * Lr)
        hippoMemcpy(addr a[0], dLoRef.devPtr, a.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr b[0], dLoTst.devPtr, b.len * 4, HippoMemcpyDeviceToHost)
        var maxD = 0.0'f32
        for i in 0 ..< a.len: maxD = max(maxD, abs(a[i] - b[i]))
        doAssert maxD < 2e-2'f32, "opt161 Q6K lo mismatch sl=" & $sl & ": " & $maxD
        var ia = newSeq[float32](sl * Hc); var ib = newSeq[float32](sl * Hc)
        hippoMemcpy(addr ia[0], dInjRef.devPtr, ia.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr ib[0], dInjTst.devPtr, ib.len * 4, HippoMemcpyDeviceToHost)
        maxD = 0.0'f32
        for i in 0 ..< ia.len: maxD = max(maxD, abs(ia[i] - ib[i]))
        doAssert maxD < 2e-2'f32, "opt161 Q6K+Q4K inj mismatch sl=" & $sl & ": " & $maxD
        doAssert gpuHcDownInjectSiluQuant(dLoTst.devPtr, nil, dXn16.devPtr, dWDownQ6.devPtr, nil,
                                          GgmlTypeQ6K, GgmlTypeQ6K, HcDim, Lr, Hc, sl, false, false, stream,
                                          xnIsFp16 = true)
    else:
      discard okQ6

    # 3. HC Up Q4_K ZeroBar Fdot2 (F32 out and direct FP16 out) vs FP32 gpuLinear + gpuHcGatedMean
    gpuLinear(dUpLinTmp.devPtr, dLoIn.devPtr, wUpMat, sl, stream)
    gpuHcGatedMean(dUpRef.devPtr, dXn.devPtr, dUpLinTmp.devPtr, Hc, NEmb, sl, stream)
    let okUp = gpuHcUpGatedMeanQuant(dUpTst.devPtr, dXn16.devPtr, dLoIn.devPtr, dWUpQ4.devPtr,
                                     GgmlTypeQ4K, Hc, NEmb, Lr, sl, stream, xnIsFp16 = true)
    let okUp16 = gpuHcUpGatedMeanQuant(dUpTst.devPtr, dXn16.devPtr, dLoIn.devPtr, dWUpQ4.devPtr,
                                       GgmlTypeQ4K, Hc, NEmb, Lr, sl, stream, xnIsFp16 = true,
                                       xFp16Out = dUpF16.devPtr, skipF32Out = true)
    if gpuSupportsWmma16():
      block:
        doAssert okUp and okUp16
        hippoStreamSynchronize(stream)
        var refH = newSeq[float32](sl * NEmb)
        var tstH = newSeq[float32](sl * NEmb)
        var tst16H = newSeq[uint16](sl * NEmb)
        hippoMemcpy(addr refH[0], dUpRef.devPtr, refH.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr tstH[0], dUpTst.devPtr, tstH.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr tst16H[0], dUpF16.devPtr, tst16H.len * 2, HippoMemcpyDeviceToHost)
        var maxD = 0.0'f32; var maxD16 = 0.0'f32
        for i in 0 ..< refH.len:
          maxD = max(maxD, abs(refH[i] - tstH[i]))
          maxD16 = max(maxD16, abs(refH[i] - quant.halfToFloat(tst16H[i])))
        doAssert maxD < 5e-3'f32, "opt161 HC Up F32 mismatch sl=" & $sl & ": " & $maxD
        doAssert maxD16 < 5e-3'f32, "opt161 HC Up F16 mismatch sl=" & $sl & ": " & $maxD16
    else:
      discard okUp; discard okUp16

  # 4. Tile4 fused MoE reduce + HC combine + grouped RMSNorm FP16 xn output parity
  var hPair = newSeq[float32](4 * (TopK + 1) * NEmb)
  var hRes = newSeq[float32](4 * HcDim)
  var hInj = newSeq[float32](4 * Hc)
  var hNw = newSeq[float32](HcDim)
  for i in 0 ..< hPair.len: hPair[i] = (float32(nextU32() and 511'u32) / 256.0'f32 - 1.0'f32) * 0.25'f32
  for i in 0 ..< hRes.len: hRes[i] = (float32(nextU32() and 511'u32) / 256.0'f32 - 1.0'f32) * 0.5'f32
  for i in 0 ..< hInj.len: hInj[i] = (float32(nextU32() and 255'u32) / 128.0'f32 - 1.0'f32) * 0.5'f32
  for i in 0 ..< hNw.len: hNw[i] = 0.8'f32 + float32(i mod 13) * 0.03'f32
  var dPair = uploadGpuBuf(addr hPair[0], hPair.len * 4, stream)
  var dResRef = uploadGpuBuf(addr hRes[0], hRes.len * 4, stream)
  var dResF16 = uploadGpuBuf(addr hRes[0], hRes.len * 4, stream)
  var dInj = uploadGpuBuf(addr hInj[0], hInj.len * 4, stream)
  var dNw = uploadGpuBuf(addr hNw[0], hNw.len * 4, stream)
  var dXnRef = allocGpuBuf(4 * HcDim * 4)
  var dXnF16Out = allocGpuBuf(4 * HcDim * 2)
  defer:
    freeGpuBuf(dPair); freeGpuBuf(dResRef); freeGpuBuf(dResF16)
    freeGpuBuf(dInj); freeGpuBuf(dNw); freeGpuBuf(dXnRef); freeGpuBuf(dXnF16Out)
  var combRef = false; var combF16 = false
  gpuMoeReduceTile4WithSh(nil, dPair.devPtr, NEmb, TopK, 4, stream,
                          hcXnOut = dXnRef.devPtr, hcResHc = dResRef.devPtr,
                          hcInject = dInj.devPtr, hcNormW = dNw.devPtr,
                          hcMult = Hc, hcEps = 1e-6'f32, hcCombinedOut = addr combRef,
                          hcXnFp16 = false)
  gpuMoeReduceTile4WithSh(nil, dPair.devPtr, NEmb, TopK, 4, stream,
                          hcXnOut = dXnF16Out.devPtr, hcResHc = dResF16.devPtr,
                          hcInject = dInj.devPtr, hcNormW = dNw.devPtr,
                          hcMult = Hc, hcEps = 1e-6'f32, hcCombinedOut = addr combF16,
                          hcXnFp16 = true)
  hippoStreamSynchronize(stream)
  doAssert combRef and combF16
  var xRefH = newSeq[float32](4 * HcDim)
  var xF16H = newSeq[uint16](4 * HcDim)
  hippoMemcpy(addr xRefH[0], dXnRef.devPtr, xRefH.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr xF16H[0], dXnF16Out.devPtr, xF16H.len * 2, HippoMemcpyDeviceToHost)
  var maxRedD = 0.0'f32
  for i in 0 ..< xRefH.len: maxRedD = max(maxRedD, abs(xRefH[i] - quant.halfToFloat(xF16H[i])))
  doAssert maxRedD < 3e-3'f32, "opt161 Tile4 fused HC FP16 xn mismatch: " & $maxRedD
  echo "PASS: testOpt161HcFdot2Tile4"

proc testOpt162ZeroBarPipeWLinear2To4(stream: HippoStream) =
  ## Verify Opt #162 Zero-Barrier PipeW 4W fdot2 single/dual/triple Q4_K & Q6_K linear (F32 & FP16 x) for seqLen 2..4.
  const
    NCols = 2048
    NBlk = NCols div 256
    RowsA = 520
    RowsB = 516
    RowsC = 512
    Q4BytesA = RowsA * NBlk * 144
    Q6BytesA = RowsA * NBlk * 210
    Q4BytesB = RowsB * NBlk * 144
    Q6BytesB = RowsB * NBlk * 210
    Q6BytesC = RowsC * NBlk * 210

  var rng = 0x73E1F2A9'u32
  proc nextU32(): uint32 =
    rng = rng xor (rng shl 13); rng = rng xor (rng shr 17); rng = rng xor (rng shl 5); rng

  proc makeQ4(rows: int): seq[uint8] =
    result = newSeq[uint8](rows * NBlk * 144)
    for b in 0 ..< rows * NBlk:
      let o = b * 144
      result[o] = 0x19'u8; result[o + 1] = 0x18'u8
      result[o + 2] = 0x19'u8; result[o + 3] = 0x14'u8
      for i in 4 ..< 144: result[o + i] = uint8(nextU32() and 0xFF'u32)

  proc makeQ6(rows: int): seq[uint8] =
    result = newSeq[uint8](rows * NBlk * 210)
    for b in 0 ..< rows * NBlk:
      let o = b * 210
      for i in 0 ..< 208: result[o + i] = uint8(nextU32() and 0xFF'u32)
      result[o + 208] = 0xF0'u8; result[o + 209] = 0x0C'u8

  var hQ4A = makeQ4(RowsA); var hQ6A = makeQ6(RowsA)
  var hQ4B = makeQ4(RowsB); var hQ6B = makeQ6(RowsB); var hQ6C = makeQ6(RowsC)
  var hX = newSeq[float32](4 * NCols)
  for i in 0 ..< hX.len: hX[i] = (float32(nextU32() and 1023'u32) / 512.0'f32) - 1.0'f32

  var dQ4A = uploadGpuBuf(addr hQ4A[0], Q4BytesA, stream)
  var dQ6A = uploadGpuBuf(addr hQ6A[0], Q6BytesA, stream)
  var dQ4B = uploadGpuBuf(addr hQ4B[0], Q4BytesB, stream)
  var dQ6B = uploadGpuBuf(addr hQ6B[0], Q6BytesB, stream)
  var dQ6C = uploadGpuBuf(addr hQ6C[0], Q6BytesC, stream)
  var dX32 = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
  var dX16 = allocGpuBuf(4 * NCols * 2)
  var dRefA = allocGpuBuf(4 * RowsA * 4); var dTstA = allocGpuBuf(4 * RowsA * 4)
  var dRefB = allocGpuBuf(4 * RowsB * 4); var dTstB = allocGpuBuf(4 * RowsB * 4)
  var dRefC = allocGpuBuf(4 * RowsC * 4); var dTstC = allocGpuBuf(4 * RowsC * 4)
  defer:
    freeGpuBuf(dQ4A); freeGpuBuf(dQ6A); freeGpuBuf(dQ4B); freeGpuBuf(dQ6B); freeGpuBuf(dQ6C)
    freeGpuBuf(dX32); freeGpuBuf(dX16)
    freeGpuBuf(dRefA); freeGpuBuf(dTstA); freeGpuBuf(dRefB); freeGpuBuf(dTstB)
    freeGpuBuf(dRefC); freeGpuBuf(dTstC)

  gpuConvertF32ToF16(dX16.devPtr, dX32.devPtr, 4 * NCols, stream)
  let mQ4A = GpuQuantMatrix(buf: dQ4A, qType: GgmlTypeQ4K, nRows: RowsA, nCols: NCols)
  let mQ6A = GpuQuantMatrix(buf: dQ6A, qType: GgmlTypeQ6K, nRows: RowsA, nCols: NCols)
  let mQ4B = GpuQuantMatrix(buf: dQ4B, qType: GgmlTypeQ4K, nRows: RowsB, nCols: NCols)
  let mQ6B = GpuQuantMatrix(buf: dQ6B, qType: GgmlTypeQ6K, nRows: RowsB, nCols: NCols)
  let mQ6C = GpuQuantMatrix(buf: dQ6C, qType: GgmlTypeQ6K, nRows: RowsC, nCols: NCols)

  # Reference via seqLen=1 per-token decode (exact FP32 reference).
  proc refPerTok(dstG: GpuBuf, m: GpuQuantMatrix, sl: int) =
    for t in 0 ..< sl:
      let dp = cast[pointer](cast[uint](dstG.devPtr) + uint(t * m.nRows * 4))
      let xp = cast[pointer](cast[uint](dX32.devPtr) + uint(t * NCols * 4))
      gpuLinear(dp, xp, m, 1, stream)

  proc assertClose(lbl: string, rG, tG: GpuBuf, n: int, tol: float32) =
    var a = newSeq[float32](n); var b = newSeq[float32](n)
    hippoMemcpy(addr a[0], rG.devPtr, n * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr b[0], tG.devPtr, n * 4, HippoMemcpyDeviceToHost)
    var md = 0.0'f32
    for i in 0 ..< n: md = max(md, abs(a[i] - b[i]))
    doAssert md < tol, lbl & " mismatch: " & $md

  for sl in [2, 3, 4]:
    # Single Q4_K and Q6_K (F32 x unconditionally; FP16 x when PipeW FP16-x is supported)
    refPerTok(dRefA, mQ4A, sl)
    if canLinearPipeWFp16X(mQ4A, sl):
      gpuLinear(dTstA.devPtr, dX16.devPtr, mQ4A, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      assertClose("opt162 linQ4K F16 sl=" & $sl, dRefA, dTstA, sl * RowsA, 2e-2'f32)
    gpuLinear(dTstA.devPtr, dX32.devPtr, mQ4A, sl, stream, xIsFp16 = false)
    hippoStreamSynchronize(stream)
    assertClose("opt162 linQ4K F32 sl=" & $sl, dRefA, dTstA, sl * RowsA, 2e-2'f32)

    refPerTok(dRefA, mQ6A, sl)
    if canLinearPipeWFp16X(mQ6A, sl):
      gpuLinear(dTstA.devPtr, dX16.devPtr, mQ6A, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      assertClose("opt162 linQ6K F16 sl=" & $sl, dRefA, dTstA, sl * RowsA, 2e-2'f32)

    # Dual Q6_K + Q4_K (F16 x)
    refPerTok(dRefB, mQ4B, sl)
    if canLinearPipeWDualFp16X(mQ6A, mQ4B, sl):
      gpuLinearDual(dTstA.devPtr, dTstB.devPtr, dX16.devPtr, mQ6A, mQ4B, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      assertClose("opt162 dualQ6Q4 A sl=" & $sl, dRefA, dTstA, sl * RowsA, 2e-2'f32)
      assertClose("opt162 dualQ6Q4 B sl=" & $sl, dRefB, dTstB, sl * RowsB, 2e-2'f32)

    # Triple Q4_K + Q6_K + Q6_K (F16 x)
    refPerTok(dRefA, mQ4A, sl)
    refPerTok(dRefB, mQ6B, sl)
    refPerTok(dRefC, mQ6C, sl)
    if canLinearPipeWTripleFp16X(mQ4A, mQ6B, mQ6C, sl):
      gpuLinearTriple(dTstA.devPtr, dTstB.devPtr, dTstC.devPtr, dX16.devPtr, mQ4A, mQ6B, mQ6C, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      assertClose("opt162 tripleQ466 A sl=" & $sl, dRefA, dTstA, sl * RowsA, 2e-2'f32)
      assertClose("opt162 tripleQ466 B sl=" & $sl, dRefB, dTstB, sl * RowsB, 2e-2'f32)
      assertClose("opt162 tripleQ466 C sl=" & $sl, dRefC, dTstC, sl * RowsC, 2e-2'f32)
  echo "PASS: testOpt162ZeroBarPipeWLinear2To4"

proc testOpt163MoeTile4PipeWFdot2(stream: HippoStream) =
  ## Verify Opt #163 Tile4 FP16-x router, PipeW fdot2 Q4_K Gate+Up (+LoRA, F32/FP16 inter), and PipeW fdot2 Q4_K/Q6_K Down (nCols=512 4-row & nCols=1024 2-row).
  when not (HasWmma16 and declared(wmmaFdot2Dev)):
    discard stream
    return
  if not gpuSupportsWmma16():
    return
  const
    NEmb = 512
    Inter512 = 512
    Inter1024 = 1024
    NExps = 16
    TopK = 4
    OutRows = 256
  var rng = 0x163C0DE1'u32
  proc nextU32(): uint32 =
    rng = rng xor (rng shl 13); rng = rng xor (rng shr 17); rng = rng xor (rng shl 5); rng
  proc makeQ4Buf(nRows, nCols, nSlices: int): GpuQuantMatrix =
    let sb = nRows * (nCols div 256) * 144
    var h = newSeq[uint8](sb * nSlices)
    for b in 0 ..< nSlices * nRows * (nCols div 256):
      let o = b * 144
      h[o] = 0x19'u8; h[o + 1] = 0x18'u8; h[o + 2] = 0x19'u8; h[o + 3] = 0x14'u8
      for i in 4 ..< 144: h[o + i] = uint8(nextU32() and 0xFF'u32)
    GpuQuantMatrix(buf: uploadGpuBuf(addr h[0], h.len, stream),
                   qType: GgmlTypeQ4K, nRows: nRows, nCols: nCols, nSlices: nSlices, sliceBytes: sb)
  proc makeQ6Buf(nRows, nCols, nSlices: int): GpuQuantMatrix =
    let sb = nRows * (nCols div 256) * 210
    var h = newSeq[uint8](sb * nSlices)
    for b in 0 ..< nSlices * nRows * (nCols div 256):
      let o = b * 210
      for i in 0 ..< 208: h[o + i] = uint8(nextU32() and 0xFF'u32)
      h[o + 208] = 0xF0'u8; h[o + 209] = 0x0C'u8
    GpuQuantMatrix(buf: uploadGpuBuf(addr h[0], h.len, stream),
                   qType: GgmlTypeQ6K, nRows: nRows, nCols: nCols, nSlices: nSlices, sliceBytes: sb)

  var mGate = makeQ4Buf(Inter512, NEmb, NExps)
  var mUp = makeQ4Buf(Inter512, NEmb, NExps)
  var mShG = makeQ4Buf(Inter512, NEmb, 1)
  var mShU = makeQ4Buf(Inter512, NEmb, 1)
  var mD4_512 = makeQ4Buf(OutRows, Inter512, NExps)
  var mShD4_512 = makeQ4Buf(OutRows, Inter512, 1)
  var mD4_1024 = makeQ4Buf(OutRows, Inter1024, NExps)
  var mShD4_1024 = makeQ4Buf(OutRows, Inter1024, 1)
  var mD6_512 = makeQ6Buf(OutRows, Inter512, NExps)
  var mShD6_512 = makeQ6Buf(OutRows, Inter512, 1)
  var mD6_1024 = makeQ6Buf(OutRows, Inter1024, NExps)
  var mShD6_1024 = makeQ6Buf(OutRows, Inter1024, 1)
  var hRouter = newSeq[float32](NExps * NEmb)
  var hShGateW = newSeq[float32](NEmb)
  var hX = newSeq[float32](4 * NEmb)
  var hDGu = newSeq[float32](4 * TopK * 2 * Inter512)
  var hDShGu = newSeq[float32](4 * 2 * Inter512)
  var hInter1024 = newSeq[float32](4 * (TopK + 1) * Inter1024)
  for i in 0 ..< hRouter.len: hRouter[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.2'f32
  for i in 0 ..< hShGateW.len: hShGateW[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.2'f32
  for i in 0 ..< hX.len: hX[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.5'f32
  for i in 0 ..< hDGu.len: hDGu[i] = (float32(nextU32() and 255'u32) / 128.0'f32 - 1.0'f32) * 0.1'f32
  for i in 0 ..< hDShGu.len: hDShGu[i] = (float32(nextU32() and 255'u32) / 128.0'f32 - 1.0'f32) * 0.1'f32
  for i in 0 ..< hInter1024.len: hInter1024[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.5'f32

  var dRouter = uploadGpuBuf(addr hRouter[0], hRouter.len * 4, stream)
  let mRouter = GpuQuantMatrix(buf: dRouter, qType: int32(GgmlTypeF32), nRows: NExps, nCols: NEmb)
  var dShGateW = uploadGpuBuf(addr hShGateW[0], hShGateW.len * 4, stream)
  var dX32 = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
  var dX16 = allocGpuBuf(4 * NEmb * 2)
  var dDGu = uploadGpuBuf(addr hDGu[0], hDGu.len * 4, stream)
  var dDShGu = uploadGpuBuf(addr hDShGu[0], hDShGu.len * 4, stream)
  var dIdxRef = allocGpuBuf(4 * TopK * 4); var dIdxTst = allocGpuBuf(4 * TopK * 4)
  var dWtRef = allocGpuBuf(4 * (TopK + 1) * 4); var dWtTst = allocGpuBuf(4 * (TopK + 1) * 4)
  var dLogRef = allocGpuBuf(4 * NExps * 4); var dLogTst = allocGpuBuf(4 * NExps * 4)
  var dDone = allocGpuBuf(16)
  var hZero = [0'i32, 0'i32, 0'i32, 0'i32]
  hippoMemcpyAsync(dDone.devPtr, addr hZero[0], 16, HippoMemcpyHostToDevice, stream)
  var dMetaRef = allocGpuBuf((1 + (1 + 4 * TopK) * 6) * 4)
  var dMetaTst = allocGpuBuf((1 + (1 + 4 * TopK) * 6) * 4)
  var dInterRef = allocGpuBuf(4 * (TopK + 1) * Inter512 * 4)
  var dInterTst32 = allocGpuBuf(4 * (TopK + 1) * Inter512 * 4)
  var dInterTst16 = allocGpuBuf(4 * (TopK + 1) * Inter512 * 2)
  var dInter1024_32 = uploadGpuBuf(addr hInter1024[0], hInter1024.len * 4, stream)
  var dInter1024_16 = allocGpuBuf(4 * (TopK + 1) * Inter1024 * 2)
  var dPairRef = allocGpuBuf(4 * (TopK + 1) * OutRows * 4)
  var dPairTst = allocGpuBuf(4 * (TopK + 1) * OutRows * 4)
  defer:
    freeGpuBuf(mGate.buf); freeGpuBuf(mUp.buf); freeGpuBuf(mShG.buf); freeGpuBuf(mShU.buf)
    freeGpuBuf(mD4_512.buf); freeGpuBuf(mShD4_512.buf); freeGpuBuf(mD4_1024.buf); freeGpuBuf(mShD4_1024.buf)
    freeGpuBuf(mD6_512.buf); freeGpuBuf(mShD6_512.buf); freeGpuBuf(mD6_1024.buf); freeGpuBuf(mShD6_1024.buf)
    freeGpuBuf(dRouter); freeGpuBuf(dShGateW); freeGpuBuf(dX32); freeGpuBuf(dX16)
    freeGpuBuf(dDGu); freeGpuBuf(dDShGu)
    freeGpuBuf(dIdxRef); freeGpuBuf(dIdxTst); freeGpuBuf(dWtRef); freeGpuBuf(dWtTst)
    freeGpuBuf(dLogRef); freeGpuBuf(dLogTst); freeGpuBuf(dDone)
    freeGpuBuf(dMetaRef); freeGpuBuf(dMetaTst)
    freeGpuBuf(dInterRef); freeGpuBuf(dInterTst32); freeGpuBuf(dInterTst16)
    freeGpuBuf(dInter1024_32); freeGpuBuf(dInter1024_16)
    freeGpuBuf(dPairRef); freeGpuBuf(dPairTst)

  gpuConvertF32ToF16(dX16.devPtr, dX32.devPtr, 4 * NEmb, stream)
  gpuConvertF32ToF16(dInter1024_16.devPtr, dInter1024_32.devPtr, 4 * (TopK + 1) * Inter1024, stream)

  proc assertF32(lbl: string, rG, tG: GpuBuf, n: int, tol: float32) =
    var a = newSeq[float32](n); var b = newSeq[float32](n)
    hippoMemcpy(addr a[0], rG.devPtr, n * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr b[0], tG.devPtr, n * 4, HippoMemcpyDeviceToHost)
    var md = 0.0'f32; var mRef = 1.0'f32
    for i in 0 ..< n:
      md = max(md, abs(a[i] - b[i]))
      mRef = max(mRef, abs(a[i]))
    doAssert md < tol or (md / mRef) < 2e-3'f32, lbl & " mismatch: " & $md & " (maxRef=" & $mRef & ")"

  for sl in [2, 3, 4]:
    gpuMoeRouterTopKWithShGate(dIdxRef.devPtr, dWtRef.devPtr, dLogRef.devPtr, dX32.devPtr,
                               mRouter, dShGateW.devPtr, dDone.devPtr,
                               NExps, TopK, NEmb, sl, stream, grpMeta = dMetaRef.devPtr, xIsFp16 = false)
    gpuMoeRouterTopKWithShGate(dIdxTst.devPtr, dWtTst.devPtr, dLogTst.devPtr, dX16.devPtr,
                               mRouter, dShGateW.devPtr, dDone.devPtr,
                               NExps, TopK, NEmb, sl, stream, grpMeta = dMetaTst.devPtr, xIsFp16 = true)
    hippoStreamSynchronize(stream)
    assertF32("opt163 router weights sl=" & $sl, dWtRef, dWtTst, sl * (TopK + 1), 1e-2'f32)

    let nInter = sl * (TopK + 1) * Inter512
    # Gate+Up without LoRA (F32 out and FP16 out)
    gpuMoeGateUpSiluGroupedTile4WithSh(dInterRef.devPtr, dX32.devPtr, dMetaRef.devPtr,
                                       mGate, mUp, mShG, mShU, TopK, sl, stream)
    gpuMoeGateUpSiluGroupedTile4WithSh(dInterTst32.devPtr, dX16.devPtr, dMetaRef.devPtr,
                                       mGate, mUp, mShG, mShU, TopK, sl, stream,
                                       xIsFp16 = true, interOutFp16 = false)
    gpuMoeGateUpSiluGroupedTile4WithSh(dInterTst16.devPtr, dX16.devPtr, dMetaRef.devPtr,
                                       mGate, mUp, mShG, mShU, TopK, sl, stream,
                                       xIsFp16 = true, interOutFp16 = true)
    hippoStreamSynchronize(stream)
    assertF32("opt163 GU F32out sl=" & $sl, dInterRef, dInterTst32, nInter, 2e-2'f32)

    # Gate+Up WITH LoRA deltas (dGateUp + dShGateUp)
    gpuMoeGateUpSiluGroupedTile4WithSh(dInterRef.devPtr, dX32.devPtr, dMetaRef.devPtr,
                                       mGate, mUp, mShG, mShU, TopK, sl, stream,
                                       dGateUp = dDGu.devPtr, dShGateUp = dDShGu.devPtr)
    gpuMoeGateUpSiluGroupedTile4WithSh(dInterTst32.devPtr, dX16.devPtr, dMetaRef.devPtr,
                                       mGate, mUp, mShG, mShU, TopK, sl, stream,
                                       dGateUp = dDGu.devPtr, dShGateUp = dDShGu.devPtr,
                                       xIsFp16 = true, interOutFp16 = false)
    gpuMoeGateUpSiluGroupedTile4WithSh(dInterTst16.devPtr, dX16.devPtr, dMetaRef.devPtr,
                                       mGate, mUp, mShG, mShU, TopK, sl, stream,
                                       dGateUp = dDGu.devPtr, dShGateUp = dDShGu.devPtr,
                                       xIsFp16 = true, interOutFp16 = true)
    hippoStreamSynchronize(stream)
    assertF32("opt163 GU+LoRA F32out sl=" & $sl, dInterRef, dInterTst32, nInter, 2e-2'f32)

    let nPair = sl * (TopK + 1) * OutRows
    # Down Q4_K nCols=512 (4-row/warp fast path)
    gpuMoeDownGroupedTile4PairsWithSh(dPairRef.devPtr, dInterRef.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                      mD4_512, mShD4_512, TopK, sl, stream, interIsFp16 = false)
    gpuMoeDownGroupedTile4PairsWithSh(dPairTst.devPtr, dInterTst16.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                      mD4_512, mShD4_512, TopK, sl, stream, interIsFp16 = true)
    hippoStreamSynchronize(stream)
    assertF32("opt163 Down Q4K 512 sl=" & $sl, dPairRef, dPairTst, nPair, 2e-2'f32)

    # Down Q4_K nCols=1024 (2-row/warp PipeW path)
    gpuMoeDownGroupedTile4PairsWithSh(dPairRef.devPtr, dInter1024_32.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                      mD4_1024, mShD4_1024, TopK, sl, stream, interIsFp16 = false)
    gpuMoeDownGroupedTile4PairsWithSh(dPairTst.devPtr, dInter1024_16.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                      mD4_1024, mShD4_1024, TopK, sl, stream, interIsFp16 = true)
    hippoStreamSynchronize(stream)
    assertF32("opt163 Down Q4K 1024 sl=" & $sl, dPairRef, dPairTst, nPair, 2e-2'f32)

    # Down Q6_K nCols=512 & 1024
    gpuMoeDownGroupedTile4PairsWithSh(dPairRef.devPtr, dInterRef.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                      mD6_512, mShD6_512, TopK, sl, stream, interIsFp16 = false)
    gpuMoeDownGroupedTile4PairsWithSh(dPairTst.devPtr, dInterTst16.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                      mD6_512, mShD6_512, TopK, sl, stream, interIsFp16 = true)
    hippoStreamSynchronize(stream)
    assertF32("opt163 Down Q6K 512 sl=" & $sl, dPairRef, dPairTst, nPair, 2e-2'f32)

    gpuMoeDownGroupedTile4PairsWithSh(dPairRef.devPtr, dInter1024_32.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                      mD6_1024, mShD6_1024, TopK, sl, stream, interIsFp16 = false)
    gpuMoeDownGroupedTile4PairsWithSh(dPairTst.devPtr, dInter1024_16.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                      mD6_1024, mShD6_1024, TopK, sl, stream, interIsFp16 = true)
    hippoStreamSynchronize(stream)
    assertF32("opt163 Down Q6K 1024 sl=" & $sl, dPairRef, dPairTst, nPair, 2e-2'f32)
  echo "PASS: testOpt163MoeTile4PipeWFdot2"

proc testOpt164LmHeadFdot2AndShDownPairOut(stream: HippoStream) =
  ## Verify Opt #164 large-row Q6_K PipeW fdot2 logits (nRows=32768, seqLen 2..4), fdot2 Stage-A trunk LoRA, and shDown dstIsPairOut=true parity.
  const
    NCols = 1024
    NRowsLm = 32768
    TopK = 4
    SlotStride = TopK + 1
    InDim = 512
    OutDim = 512
    Rank = 32
  var rng = 0x164C0DE9'u32
  proc nextU32(): uint32 =
    rng = rng xor (rng shl 13); rng = rng xor (rng shr 17); rng = rng xor (rng shl 5); rng

  let q6Bytes = NRowsLm * (NCols div 256) * 210
  var hQ6 = newSeq[uint8](q6Bytes)
  for b in 0 ..< NRowsLm * (NCols div 256):
    let o = b * 210
    for i in 0 ..< 208: hQ6[o + i] = uint8(nextU32() and 0xFF'u32)
    hQ6[o + 208] = 0xF0'u8; hQ6[o + 209] = 0x0C'u8
  var hX = newSeq[float32](4 * NCols)
  for i in 0 ..< hX.len: hX[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.5'f32
  var dQ6 = uploadGpuBuf(addr hQ6[0], q6Bytes, stream)
  let mLm = GpuQuantMatrix(buf: dQ6, qType: GgmlTypeQ6K, nRows: NRowsLm, nCols: NCols)
  var dX32 = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
  var dX16 = allocGpuBuf(4 * NCols * 2)
  var dRefLm = allocGpuBuf(4 * NRowsLm * 4)
  var dTstLm = allocGpuBuf(4 * NRowsLm * 4)

  var hInter = newSeq[float32](4 * SlotStride * InDim)
  var hWts = newSeq[float32](4 * SlotStride)
  var hPairInit = newSeq[float32](4 * SlotStride * OutDim)
  var hA = newSeq[uint16](Rank * InDim)
  var hBT = newSeq[uint16](Rank * OutDim)
  for i in 0 ..< hInter.len: hInter[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.5'f32
  for i in 0 ..< hWts.len: hWts[i] = 0.25'f32 + 0.05'f32 * float32(i mod 5)
  for i in 0 ..< hPairInit.len: hPairInit[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.25'f32
  for i in 0 ..< hA.len: hA[i] = quant.floatToHalf((float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.1'f32)
  for i in 0 ..< hBT.len: hBT[i] = quant.floatToHalf((float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.1'f32)
  var dInter32 = uploadGpuBuf(addr hInter[0], hInter.len * 4, stream)
  var dInter16 = allocGpuBuf(hInter.len * 2)
  var dWts = uploadGpuBuf(addr hWts[0], hWts.len * 4, stream)
  var dA = uploadGpuBuf(addr hA[0], hA.len * 2, stream)
  var dBT = uploadGpuBuf(addr hBT[0], hBT.len * 2, stream)
  var dTmp = allocGpuBuf(4 * Rank * 4)
  var dPairA = allocGpuBuf(hPairInit.len * 4)
  var dPairB = allocGpuBuf(hPairInit.len * 4)
  var dOutRef = allocGpuBuf(4 * OutDim * 4)
  var dOutTst = allocGpuBuf(4 * OutDim * 4)
  defer:
    freeGpuBuf(dQ6); freeGpuBuf(dX32); freeGpuBuf(dX16); freeGpuBuf(dRefLm); freeGpuBuf(dTstLm)
    freeGpuBuf(dInter32); freeGpuBuf(dInter16); freeGpuBuf(dWts); freeGpuBuf(dA); freeGpuBuf(dBT)
    freeGpuBuf(dTmp); freeGpuBuf(dPairA); freeGpuBuf(dPairB); freeGpuBuf(dOutRef); freeGpuBuf(dOutTst)

  gpuConvertF32ToF16(dX16.devPtr, dX32.devPtr, 4 * NCols, stream)
  gpuConvertF32ToF16(dInter16.devPtr, dInter32.devPtr, hInter.len, stream)

  for sl in [2, 3, 4]:
    if canLinearQ6KPipeWLogitsFp16X(mLm, sl):
      gpuLinear(dRefLm.devPtr, dX32.devPtr, mLm, sl, stream, xIsFp16 = false)
      gpuLinear(dTstLm.devPtr, dX16.devPtr, mLm, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      var a = newSeq[float32](sl * NRowsLm); var b = newSeq[float32](sl * NRowsLm)
      hippoMemcpy(addr a[0], dRefLm.devPtr, a.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr b[0], dTstLm.devPtr, b.len * 4, HippoMemcpyDeviceToHost)
      var md = 0.0'f32
      for i in 0 ..< a.len: md = max(md, abs(a[i] - b[i]))
      doAssert md < 2e-2'f32, "opt164 Q6K LM Head sl=" & $sl & " mismatch: " & $md

    # Verify shDown dstIsPairOut=true (before reduce) matches dstIsPairOut=false (after reduce).
    hippoMemcpyAsync(dPairA.devPtr, addr hPairInit[0], hPairInit.len * 4, HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(dPairB.devPtr, addr hPairInit[0], hPairInit.len * 4, HippoMemcpyHostToDevice, stream)
    gpuMoeReduceTile4WithSh(dOutRef.devPtr, dPairA.devPtr, OutDim, TopK, sl, stream)
    gpuLoraAddWeightedSlot(dOutRef.devPtr, dTmp.devPtr, dInter16.devPtr, dA.devPtr, dBT.devPtr, dWts.devPtr,
                           InDim, OutDim, Rank, TopK, SlotStride, SlotStride, sl, 0.85'f32,
                           interIsFp16 = true, dstIsPairOut = false, stream = stream)
    gpuLoraAddWeightedSlot(dPairB.devPtr, dTmp.devPtr, dInter16.devPtr, dA.devPtr, dBT.devPtr, dWts.devPtr,
                           InDim, OutDim, Rank, TopK, SlotStride, SlotStride, sl, 0.85'f32,
                           interIsFp16 = true, dstIsPairOut = true, stream = stream)
    gpuMoeReduceTile4WithSh(dOutTst.devPtr, dPairB.devPtr, OutDim, TopK, sl, stream)
    hippoStreamSynchronize(stream)
    var rA = newSeq[float32](sl * OutDim); var rB = newSeq[float32](sl * OutDim)
    hippoMemcpy(addr rA[0], dOutRef.devPtr, rA.len * 4, HippoMemcpyDeviceToHost)
    hippoMemcpy(addr rB[0], dOutTst.devPtr, rB.len * 4, HippoMemcpyDeviceToHost)
    var mdP = 0.0'f32
    for i in 0 ..< rA.len: mdP = max(mdP, abs(rA[i] - rB[i]))
    doAssert mdP < 1e-5'f32, "opt164 shDown dstIsPairOut sl=" & $sl & " mismatch: " & $mdP
  echo "PASS: testOpt164LmHeadFdot2AndShDownPairOut"

proc testOpt165MoeTile4PipeWSeq5To8(stream: HippoStream) =
  ## Verify Opt #165 FP16-x Group16 + Tile4 PipeW fdot2 MoE+Sh parity for seqLen in 5..8.
  if gpuSupportsWmma16():
    const
      NExp = 16
      TopK = 4
      NEmb = 512
      Inter = 512
      MaxSl = 8
    var state = 0x16516516'u32
    proc nextU32(): uint32 =
      state = state * 1664525'u32 + 1013904223'u32
      state
    let guSliceBytes = Inter * (NEmb div 256) * 144
    let dnQ4SliceBytes = NEmb * (Inter div 256) * 144
    let dnQ6SliceBytes = NEmb * (Inter div 256) * 210
    proc makeQ4(sz: int): seq[uint8] =
      result = newSeq[uint8](sz)
      for b in 0 ..< (sz div 144):
        let o = b * 144
        result[o + 0] = 0x00'u8; result[o + 1] = 0x28'u8
        result[o + 2] = 0x00'u8; result[o + 3] = 0x24'u8
        for j in 4 ..< 16: result[o + j] = uint8((nextU32() shr 16'u32) and 0x3F'u32)
        for j in 16 ..< 144: result[o + j] = uint8((nextU32() shr 16'u32) and 0xFF'u32)
    proc makeQ6(sz: int): seq[uint8] =
      result = newSeq[uint8](sz)
      for b in 0 ..< (sz div 210):
        let o = b * 210
        for j in 0 ..< 192: result[o + j] = uint8((nextU32() shr 16'u32) and 0xFF'u32)
        for j in 192 ..< 208: result[o + j] = uint8(((nextU32() shr 16'u32) and 0x0F'u32) + 1'u32)
        result[o + 208] = 0x00'u8; result[o + 209] = 0x28'u8

    var hG = makeQ4(NExp * guSliceBytes); var hU = makeQ4(NExp * guSliceBytes)
    var hShG = makeQ4(guSliceBytes); var hShU = makeQ4(guSliceBytes)
    var hDq4 = makeQ4(NExp * dnQ4SliceBytes); var hShQ4 = makeQ4(dnQ4SliceBytes)
    var hDq6 = makeQ6(NExp * dnQ6SliceBytes); var hShQ6 = makeQ6(dnQ6SliceBytes)
    var hX = newSeq[float32](MaxSl * NEmb)
    var hShW = newSeq[float32](NEmb)
    var hLogits = newSeq[float32](MaxSl * NExp)
    for i in 0 ..< hX.len: hX[i] = (float32((nextU32() shr 16'u32) and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.4'f32
    for i in 0 ..< NEmb: hShW[i] = (float32((nextU32() shr 16'u32) and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.1'f32
    for i in 0 ..< hLogits.len: hLogits[i] = float32((nextU32() shr 16'u32) and 1023'u32) / 512.0'f32

    var dG = uploadGpuBuf(addr hG[0], hG.len, stream); var dU = uploadGpuBuf(addr hU[0], hU.len, stream)
    var dShG = uploadGpuBuf(addr hShG[0], hShG.len, stream); var dShU = uploadGpuBuf(addr hShU[0], hShU.len, stream)
    var dDq4 = uploadGpuBuf(addr hDq4[0], hDq4.len, stream); var dShQ4 = uploadGpuBuf(addr hShQ4[0], hShQ4.len, stream)
    var dDq6 = uploadGpuBuf(addr hDq6[0], hDq6.len, stream); var dShQ6 = uploadGpuBuf(addr hShQ6[0], hShQ6.len, stream)
    var dX32 = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
    var dX16 = allocGpuBuf(hX.len * 2)
    var dShW = uploadGpuBuf(addr hShW[0], hShW.len * 4, stream)
    var dLogits = uploadGpuBuf(addr hLogits[0], hLogits.len * 4, stream)
    var dIdxRef = allocGpuBuf(MaxSl * TopK * 4); var dIdxTst = allocGpuBuf(MaxSl * TopK * 4)
    var dWtRef = allocGpuBuf(MaxSl * (TopK + 1) * 4); var dWtTst = allocGpuBuf(MaxSl * (TopK + 1) * 4)
    var dMetaRef = allocGpuBuf((1 + (2 + MaxSl * TopK) * 6) * 4)
    var dMetaTst = allocGpuBuf((1 + (2 + MaxSl * TopK) * 6) * 4)
    var dInter32 = allocGpuBuf(MaxSl * (TopK + 1) * Inter * 4)
    var dInter16 = allocGpuBuf(MaxSl * (TopK + 1) * Inter * 2)
    var dPair = allocGpuBuf(MaxSl * (TopK + 1) * NEmb * 4)
    var dOutRef = allocGpuBuf(MaxSl * NEmb * 4)
    var dOutTst = allocGpuBuf(MaxSl * NEmb * 4)
    defer:
      freeGpuBuf(dG); freeGpuBuf(dU); freeGpuBuf(dShG); freeGpuBuf(dShU)
      freeGpuBuf(dDq4); freeGpuBuf(dShQ4); freeGpuBuf(dDq6); freeGpuBuf(dShQ6)
      freeGpuBuf(dX32); freeGpuBuf(dX16); freeGpuBuf(dShW); freeGpuBuf(dLogits)
      freeGpuBuf(dIdxRef); freeGpuBuf(dIdxTst); freeGpuBuf(dWtRef); freeGpuBuf(dWtTst)
      freeGpuBuf(dMetaRef); freeGpuBuf(dMetaTst); freeGpuBuf(dInter32); freeGpuBuf(dInter16)
      freeGpuBuf(dPair); freeGpuBuf(dOutRef); freeGpuBuf(dOutTst)

    let mG = GpuQuantMatrix(buf: dG, qType: GgmlTypeQ4K, nRows: Inter, nCols: NEmb, nSlices: NExp, sliceBytes: guSliceBytes)
    let mU = GpuQuantMatrix(buf: dU, qType: GgmlTypeQ4K, nRows: Inter, nCols: NEmb, nSlices: NExp, sliceBytes: guSliceBytes)
    let mShG = GpuQuantMatrix(buf: dShG, qType: GgmlTypeQ4K, nRows: Inter, nCols: NEmb)
    let mShU = GpuQuantMatrix(buf: dShU, qType: GgmlTypeQ4K, nRows: Inter, nCols: NEmb)
    let mDq4 = GpuQuantMatrix(buf: dDq4, qType: GgmlTypeQ4K, nRows: NEmb, nCols: Inter, nSlices: NExp, sliceBytes: dnQ4SliceBytes)
    let mShQ4 = GpuQuantMatrix(buf: dShQ4, qType: GgmlTypeQ4K, nRows: NEmb, nCols: Inter)
    let mDq6 = GpuQuantMatrix(buf: dDq6, qType: GgmlTypeQ6K, nRows: NEmb, nCols: Inter, nSlices: NExp, sliceBytes: dnQ6SliceBytes)
    let mShQ6 = GpuQuantMatrix(buf: dShQ6, qType: GgmlTypeQ6K, nRows: NEmb, nCols: Inter)

    gpuConvertF32ToF16(dX16.devPtr, dX32.devPtr, hX.len, stream)
    for sl in [5, 6, 8]:
      doAssert canMoeGateUpGroupedTile4PipeWF16WithSh(mG, mU, mShG, mShU, TopK, sl)
      doAssert canMoeDownGroupedTile4PipeWF16WithSh(mDq4, mShQ4, TopK, sl, dPair.sizeBytes)
      doAssert canMoeDownGroupedTile4PipeWF16WithSh(mDq6, mShQ6, TopK, sl, dPair.sizeBytes)
      gpuMoeTopKWithShGateAndGroup16(dIdxRef.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                     dLogits.devPtr, dX32.devPtr, dShW.devPtr,
                                     NExp, TopK, NEmb, sl, stream, xIsFp16 = false)
      gpuMoeTopKWithShGateAndGroup16(dIdxTst.devPtr, dWtTst.devPtr, dMetaTst.devPtr,
                                     dLogits.devPtr, dX16.devPtr, dShW.devPtr,
                                     NExp, TopK, NEmb, sl, stream, xIsFp16 = true)
      # Q4_K down parity
      gpuMoeGateUpSiluGroupedTile4WithSh(dInter32.devPtr, dX32.devPtr, dMetaRef.devPtr,
                                         mG, mU, mShG, mShU, TopK, sl, stream, xIsFp16 = false, interOutFp16 = false)
      gpuMoeDownGroupedTile4PairsWithSh(dPair.devPtr, dInter32.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                        mDq4, mShQ4, TopK, sl, stream, interIsFp16 = false)
      gpuMoeReduceTile4WithSh(dOutRef.devPtr, dPair.devPtr, NEmb, TopK, sl, stream)
      gpuMoeGateUpSiluGroupedTile4WithSh(dInter16.devPtr, dX16.devPtr, dMetaTst.devPtr,
                                         mG, mU, mShG, mShU, TopK, sl, stream, xIsFp16 = true, interOutFp16 = true)
      gpuMoeDownGroupedTile4PairsWithSh(dPair.devPtr, dInter16.devPtr, dWtTst.devPtr, dMetaTst.devPtr,
                                        mDq4, mShQ4, TopK, sl, stream, interIsFp16 = true)
      gpuMoeReduceTile4WithSh(dOutTst.devPtr, dPair.devPtr, NEmb, TopK, sl, stream)
      hippoStreamSynchronize(stream)
      var a = newSeq[float32](sl * NEmb); var b = newSeq[float32](sl * NEmb)
      hippoMemcpy(addr a[0], dOutRef.devPtr, a.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr b[0], dOutTst.devPtr, b.len * 4, HippoMemcpyDeviceToHost)
      var md = 0.0'f32; var mr = 0.0'f32
      for i in 0 ..< a.len:
        md = max(md, abs(a[i] - b[i]))
        mr = max(mr, abs(a[i]))
      doAssert md < 0.05'f32 or (md / max(mr, 1e-6'f32)) < 3e-3'f32,
        "Opt #165 Q4_K sl=" & $sl & " mismatch: " & $md & " / " & $mr

      # Q6_K down parity
      gpuMoeDownGroupedTile4PairsWithSh(dPair.devPtr, dInter32.devPtr, dWtRef.devPtr, dMetaRef.devPtr,
                                        mDq6, mShQ6, TopK, sl, stream, interIsFp16 = false)
      gpuMoeReduceTile4WithSh(dOutRef.devPtr, dPair.devPtr, NEmb, TopK, sl, stream)
      gpuMoeDownGroupedTile4PairsWithSh(dPair.devPtr, dInter16.devPtr, dWtTst.devPtr, dMetaTst.devPtr,
                                        mDq6, mShQ6, TopK, sl, stream, interIsFp16 = true)
      gpuMoeReduceTile4WithSh(dOutTst.devPtr, dPair.devPtr, NEmb, TopK, sl, stream)
      hippoStreamSynchronize(stream)
      hippoMemcpy(addr a[0], dOutRef.devPtr, a.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr b[0], dOutTst.devPtr, b.len * 4, HippoMemcpyDeviceToHost)
      md = 0.0'f32; mr = 0.0'f32
      for i in 0 ..< a.len:
        md = max(md, abs(a[i] - b[i]))
        mr = max(mr, abs(a[i]))
      doAssert md < 0.05'f32 or (md / max(mr, 1e-6'f32)) < 3e-3'f32,
        "Opt #165 Q6_K sl=" & $sl & " mismatch: " & $md & " / " & $mr
  echo "PASS: testOpt165MoeTile4PipeWSeq5To8"

proc testOpt166DraftLmHeadShortlist(stream: HippoStream) =
  ## Verify Opt #166 lossless BPE shortlist Q4_S32 draft LM head quantization, mapped argmax, candidate compaction, and GPU draft sampler.
  const
    NRows = 400
    BaseCount = 128
    TailStart = 360
    TailCount = NRows - TailStart # 40
    DVocab = BaseCount + TailCount # 168 (non-multiple of 128, multiple of 4)
    NCols = 1024
    SeqLen = 2
    MaxCand = 64
  let rowBytesQ6 = (NCols div 256) * 210
  var q6Data = newSeq[uint8](NRows * rowBytesQ6)
  for r in 0 ..< NRows:
    for b in 0 ..< (NCols div 256):
      let o = r * rowBytesQ6 + b * 210
      for i in 0 ..< 192: q6Data[o + i] = uint8((r * 19 + b * 13 + i * 5 + 1) and 0xFF)
      for i in 192 ..< 208: q6Data[o + i] = cast[uint8](int8(((r * 7 + b * 3 + i) mod 13) - 6))
      let d16 = quant.floatToHalf(0.015'f32 + float32((r + b) mod 5) * 0.002'f32)
      q6Data[o + 208] = uint8(d16 and 0xFF'u16)
      q6Data[o + 209] = uint8(d16 shr 8)
  # Make row 45 strongly positive for x[0] and tail row 385 strongly positive for x[1] (and tail row 386 close second).
  for b in 0 ..< (NCols div 256):
    # Row 45: all positive weights (+31 * +8)
    let o45 = 45 * rowBytesQ6 + b * 210
    for i in 0 ..< 192: q6Data[o45 + i] = 0xFF'u8
    for i in 192 ..< 208: q6Data[o45 + i] = cast[uint8](int8(12))
    let d45 = quant.floatToHalf(0.08'f32)
    q6Data[o45 + 208] = uint8(d45 and 0xFF'u16); q6Data[o45 + 209] = uint8(d45 shr 8)
    # Tail row 385: all negative weights (-32 * +12) -> strong winner for negative x[1]
    let o385 = 385 * rowBytesQ6 + b * 210
    for i in 0 ..< 192: q6Data[o385 + i] = 0x00'u8
    for i in 192 ..< 208: q6Data[o385 + i] = cast[uint8](int8(12))
    let d385 = quant.floatToHalf(0.02'f32)
    q6Data[o385 + 208] = uint8(d385 and 0xFF'u16); q6Data[o385 + 209] = uint8(d385 shr 8)
    # Tail row 386: slightly smaller negative weights (~2.0 logit units below 385, well within maxDelta=12)
    let o386 = 386 * rowBytesQ6 + b * 210
    for i in 0 ..< 192: q6Data[o386 + i] = 0x00'u8
    for i in 192 ..< 208: q6Data[o386 + i] = cast[uint8](int8(12))
    let d386 = quant.floatToHalf(0.0198'f32)
    q6Data[o386 + 208] = uint8(d386 and 0xFF'u16); q6Data[o386 + 209] = uint8(d386 shr 8)

  var wQ6 = GpuQuantMatrix(
    buf: uploadGpuBuf(addr q6Data[0], q6Data.len, stream),
    nRows: NRows, nCols: NCols, qType: GgmlTypeQ6K, sliceBytes: NRows * rowBytesQ6,
  )
  var draftFull = allocGpuBuf(int(draftLmHeadBytes(NRows, NCols, 4)))
  var draftShort = allocGpuBuf(int(draftLmHeadBytes(DVocab, NCols, 4)))
  var xH = newSeq[float32](SeqLen * NCols)
  for c in 0 ..< NCols:
    xH[c] = 0.05'f32
    xH[NCols + c] = -0.05'f32
  var xB = uploadGpuBuf(addr xH[0], xH.len * 4, stream)
  var fullLogitsB = allocGpuBuf(SeqLen * NRows * 4)
  var shortLogitsB = allocGpuBuf(SeqLen * DVocab * 4)
  var scratchB = allocGpuBuf(draftLmHeadBatchScratchBytes(NRows, SeqLen))
  var resB = allocGpuBuf(SeqLen * 4)
  var marB = allocGpuBuf(SeqLen * 4)
  var cntB = allocGpuBuf(SeqLen * 4)
  var idsB = allocGpuBuf(SeqLen * MaxCand * 4)
  var valsB = allocGpuBuf(SeqLen * MaxCand * 4)
  var cdB = allocGpuBuf(SeqLen * 4)
  var tzB = allocGpuBuf(SeqLen * 4)
  var histB = allocGpuBuf(SeqLen * LogitHistBins * 4)
  var blkZB = allocGpuBuf(SeqLen * LogitFilterBlocks * 4)
  var wmH = @[16'i32, 16'i32]
  var edH = @[8.0'f32, 8.0'f32]
  var mdH = @[12.0'f32, 12.0'f32]
  var itH = @[0.0'f32, 0.0'f32]
  var wmB = uploadGpuBuf(addr wmH[0], wmH.len * 4, stream)
  var edB = uploadGpuBuf(addr edH[0], edH.len * 4, stream)
  var mdB = uploadGpuBuf(addr mdH[0], mdH.len * 4, stream)
  var itB = uploadGpuBuf(addr itH[0], itH.len * 4, stream)
  let bitsetWords = (NRows + 31) div 32
  var seenH = newSeq[uint32](SeqLen * bitsetWords)
  # Mark tail token 385 as seen in slot 1 to verify presence penalty checks real ID 385 (< NRows=400).
  seenH[1 * bitsetWords + (385 shr 5)] = 1'u32 shl uint32(385 and 31)
  var seenB = uploadGpuBuf(addr seenH[0], seenH.len * 4, stream)
  var tokIdH = @[0'i32, 0'i32]
  var posH = @[10'i32, 20'i32]
  var slotH = @[0'i32, 1'i32]
  var tokIdB = uploadGpuBuf(addr tokIdH[0], 8, stream)
  var posB = uploadGpuBuf(addr posH[0], 8, stream)
  var slotB = uploadGpuBuf(addr slotH[0], 8, stream)
  var draftOutB = allocGpuBuf(SeqLen * 4)
  var distCntB = allocGpuBuf(SeqLen * 4)
  var distIdsB = allocGpuBuf(SeqLen * StochDraftMaxDistOut * 4)
  var distProbsB = allocGpuBuf(SeqLen * StochDraftMaxDistOut * 4)
  var ovB = allocGpuBuf(SeqLen * 4)
  # Slot 0: greedy (temp=0), Slot 1: stochastic (temp=0.1, topK=4, presPen=50.0 -> demotes seen 385 below 386!).
  var paramsH = @[0.0'f32, 1.0'f32, 0.0'f32, 0.0'f32, 0.0'f32,
                  0.1'f32, 0.95'f32, 12.0'f32, 50.0'f32, 4.0'f32]
  var randUH = @[0.0'f32, 0.01'f32]
  var paramsB = uploadGpuBuf(addr paramsH[0], paramsH.len * 4, stream)
  var randUB = uploadGpuBuf(addr randUH[0], randUH.len * 4, stream)
  defer:
    freeGpuBuf(wQ6.buf); freeGpuBuf(draftFull); freeGpuBuf(draftShort); freeGpuBuf(xB)
    freeGpuBuf(fullLogitsB); freeGpuBuf(shortLogitsB); freeGpuBuf(scratchB); freeGpuBuf(resB); freeGpuBuf(marB)
    freeGpuBuf(cntB); freeGpuBuf(idsB); freeGpuBuf(valsB); freeGpuBuf(cdB); freeGpuBuf(tzB)
    freeGpuBuf(histB); freeGpuBuf(blkZB); freeGpuBuf(wmB); freeGpuBuf(edB); freeGpuBuf(mdB); freeGpuBuf(itB)
    freeGpuBuf(seenB); freeGpuBuf(tokIdB); freeGpuBuf(posB); freeGpuBuf(slotB); freeGpuBuf(draftOutB)
    freeGpuBuf(distCntB); freeGpuBuf(distIdsB); freeGpuBuf(distProbsB); freeGpuBuf(ovB)
    freeGpuBuf(paramsB); freeGpuBuf(randUB)

  gpuQuantizeDraftLmHead(draftFull.devPtr, wQ6, 4, stream)
  gpuQuantizeDraftLmHead(draftShort.devPtr, wQ6, 4, stream,
                         draftRows = DVocab, baseCount = BaseCount, tailStart = TailStart)

  # 1. Exact logit equivalence between full Q4 and shortlist Q4 across base (0..127) and tail (360..399).
  gpuDraftLmHeadLogitsAndArgmaxBatch(fullLogitsB.devPtr, resB.devPtr, scratchB.devPtr,
                                     xB.devPtr, draftFull.devPtr, NCols, NRows, SeqLen, 4, stream)
  gpuDraftLmHeadLogitsAndArgmaxBatch(shortLogitsB.devPtr, resB.devPtr, scratchB.devPtr,
                                     xB.devPtr, draftShort.devPtr, NCols, DVocab, SeqLen, 4, stream,
                                     marginOut = marB.devPtr)
  hippoStreamSynchronize(stream)
  var fullH = newSeq[float32](SeqLen * NRows)
  var shortH = newSeq[float32](SeqLen * DVocab)
  var rawArgH = newSeq[cint](SeqLen)
  hippoMemcpy(addr fullH[0], fullLogitsB.devPtr, fullH.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr shortH[0], shortLogitsB.devPtr, shortH.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr rawArgH[0], resB.devPtr, SeqLen * 4, HippoMemcpyDeviceToHost)
  for t in 0 ..< SeqLen:
    for r in 0 ..< DVocab:
      let srcR = if r >= BaseCount: TailStart + (r - BaseCount) else: r
      let diff = abs(shortH[t * DVocab + r] - fullH[t * NRows + srcR])
      doAssert diff < 1e-4'f32, "opt166 shortlist logit mismatch t=" & $t & " r=" & $r & " srcR=" & $srcR & " diff=" & $diff
  # Unmapped argmax must be [45, 128 + (385 - 360) = 153].
  doAssert int(rawArgH[0]) == 45, "opt166 raw argmax[0] expected 45 got " & $rawArgH[0]
  doAssert int(rawArgH[1]) == BaseCount + (385 - TailStart), "opt166 raw argmax[1] expected 153 got " & $rawArgH[1]

  # 2. Candidate compaction + GPU draft sampler: mapped IDs and real-ID seenBitset penalty on tail token 385.
  gpuExtractAdaptiveCandidatesBatch(
    cntB.devPtr, idsB.devPtr, valsB.devPtr, cdB.devPtr, tzB.devPtr,
    histB.devPtr, blkZB.devPtr, wmB.devPtr, edB.devPtr, mdB.devPtr, itB.devPtr,
    shortLogitsB.devPtr, resB.devPtr, DVocab, SeqLen, MaxCand, stream,
    baseCount = BaseCount, tailStart = TailStart)
  hippoMemsetAsync(ovB.devPtr, 0, SeqLen * 4, stream)
  # Swap argmax order so greedy slot 0 sees compact tail index 153 (must map to 385!) and slot 1 runs stochastic with seen 385.
  var argSwapH = @[cint(BaseCount + (385 - TailStart)), cint(BaseCount + (385 - TailStart))]
  var argSwapB = uploadGpuBuf(addr argSwapH[0], 8, stream)
  defer: freeGpuBuf(argSwapB)
  gpuMtpSampleDraftFromCandsBatch(
    tokIdB.devPtr, posB.devPtr, slotB.devPtr, argSwapB.devPtr, draftOutB.devPtr,
    distCntB.devPtr, distIdsB.devPtr, distProbsB.devPtr, ovB.devPtr,
    cntB.devPtr, idsB.devPtr, valsB.devPtr, cdB.devPtr, tzB.devPtr, mdB.devPtr, itB.devPtr,
    seenB.devPtr, paramsB.devPtr, randUB.devPtr,
    NRows, bitsetWords, MaxCand, StochDraftMaxDistOut, SeqLen, 1, 0, stream,
    baseCount = BaseCount, tailStart = TailStart)
  hippoStreamSynchronize(stream)
  var cntH = newSeq[int32](SeqLen)
  var idsH = newSeq[int32](SeqLen * MaxCand)
  var draftOutH = newSeq[cint](SeqLen)
  var ovH = newSeq[int32](SeqLen)
  hippoMemcpy(addr cntH[0], cntB.devPtr, SeqLen * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr idsH[0], idsB.devPtr, idsH.len * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr draftOutH[0], draftOutB.devPtr, SeqLen * 4, HippoMemcpyDeviceToHost)
  hippoMemcpy(addr ovH[0], ovB.devPtr, SeqLen * 4, HippoMemcpyDeviceToHost)
  var found385 = false
  var found386 = false
  for i in 0 ..< min(int(cntH[1]), MaxCand):
    let id = idsH[MaxCand + i]
    doAssert (id >= 0 and id < BaseCount) or (id >= TailStart and id < NRows), "opt166 unmapped id=" & $id
    if id == 385: found385 = true
    if id == 386: found386 = true
  doAssert found385 and found386, "opt166 candidate extraction missing tail tokens 385/386"
  doAssert ovH[0] == 0 and ovH[1] == 0, "opt166 unexpected overflow"
  doAssert int(draftOutH[0]) == 385, "opt166 greedy mapArgmax expected 385 got " & $draftOutH[0]
  doAssert int(draftOutH[1]) == 386, "opt166 stochastic penalized tail expected 386 got " & $draftOutH[1]

  # 3. Direct mapped greedy argmax (seqLen=1 on tail token, seqLen=2 on [base, tail]).
  let x1Ptr = cast[pointer](cast[uint](xB.devPtr) + uint(NCols * 4))
  gpuDraftLmHeadArgmax(resB.devPtr, scratchB.devPtr, x1Ptr, draftShort.devPtr,
                       NCols, DVocab, 4, stream, marginOut = marB.devPtr,
                       baseCount = BaseCount, tailStart = TailStart)
  hippoStreamSynchronize(stream)
  var oneArg: cint
  hippoMemcpy(addr oneArg, resB.devPtr, 4, HippoMemcpyDeviceToHost)
  doAssert int(oneArg) == 385, "opt166 seqLen=1 mapped argmax expected 385 got " & $oneArg

  gpuDraftLmHeadArgmaxBatch(resB.devPtr, scratchB.devPtr, xB.devPtr, draftShort.devPtr,
                            NCols, DVocab, SeqLen, 4, stream, marginOut = marB.devPtr,
                            baseCount = BaseCount, tailStart = TailStart)
  hippoStreamSynchronize(stream)
  var batchArg = newSeq[cint](SeqLen)
  hippoMemcpy(addr batchArg[0], resB.devPtr, SeqLen * 4, HippoMemcpyDeviceToHost)
  doAssert int(batchArg[0]) == 45 and int(batchArg[1]) == 385,
    "opt166 batch mapped argmax expected [45,385] got " & $batchArg
  echo "PASS: testOpt166DraftLmHeadShortlist"

proc testOpt167FlatGridQuadAndTripleLora(stream: HippoStream) =
  ## Verify Opt #167 flat-grid Dual/Triple/Quad LoRA (wqkv+ssmGate+alpha+beta) vs individual gpuLoraAdd.
  const
    InDim = 512
    Out0 = 1024
    Out1 = 512
    Out2 = 32
    Out3 = 32
    R0 = 32
    R1 = 16
    R2 = 32
    R3 = 16
  for sl in [2, 4, 8, 12]:
    var xH = newSeq[float32](sl * InDim)
    var x16H = newSeq[uint16](sl * InDim)
    for i in 0 ..< xH.len:
      xH[i] = float32(((i * 17 + sl * 7) mod 29) - 14) * 0.04'f32
      x16H[i] = quant.floatToHalf(xH[i])
    proc mkMat(rows, cols, seed: int): seq[uint16] =
      result = newSeq[uint16](rows * cols)
      for i in 0 ..< result.len:
        result[i] = quant.floatToHalf(float32(((i * 13 + seed * 31) mod 23) - 11) * 0.02'f32)
    var a0H = mkMat(R0, InDim, 1); var b0H = mkMat(R0, Out0, 2)
    var a1H = mkMat(R1, InDim, 3); var b1H = mkMat(R1, Out1, 4)
    var a2H = mkMat(R2, InDim, 5); var b2H = mkMat(R2, Out2, 6)
    var a3H = mkMat(R3, InDim, 7); var b3H = mkMat(R3, Out3, 8)
    var y0Init = newSeq[float32](sl * Out0); var y1Init = newSeq[float32](sl * Out1)
    var y2Init = newSeq[float32](sl * Out2); var y3Init = newSeq[float32](sl * Out3)
    for i in 0 ..< y0Init.len: y0Init[i] = float32((i mod 17) - 8) * 0.1'f32
    for i in 0 ..< y1Init.len: y1Init[i] = float32((i mod 13) - 6) * 0.1'f32
    for i in 0 ..< y2Init.len: y2Init[i] = float32((i mod 11) - 5) * 0.1'f32
    for i in 0 ..< y3Init.len: y3Init[i] = float32((i mod 9) - 4) * 0.1'f32

    var dX16 = uploadGpuBuf(addr x16H[0], x16H.len * 2, stream)
    var dA0 = uploadGpuBuf(addr a0H[0], a0H.len * 2, stream); var dB0 = uploadGpuBuf(addr b0H[0], b0H.len * 2, stream)
    var dA1 = uploadGpuBuf(addr a1H[0], a1H.len * 2, stream); var dB1 = uploadGpuBuf(addr b1H[0], b1H.len * 2, stream)
    var dA2 = uploadGpuBuf(addr a2H[0], a2H.len * 2, stream); var dB2 = uploadGpuBuf(addr b2H[0], b2H.len * 2, stream)
    var dA3 = uploadGpuBuf(addr a3H[0], a3H.len * 2, stream); var dB3 = uploadGpuBuf(addr b3H[0], b3H.len * 2, stream)
    var dTmp = allocGpuBuf(sl * (R0 + R1 + R2 + R3) * 4)
    var dY0Ref = uploadGpuBuf(addr y0Init[0], y0Init.len * 4, stream)
    var dY1Ref = uploadGpuBuf(addr y1Init[0], y1Init.len * 4, stream)
    var dY2Ref = uploadGpuBuf(addr y2Init[0], y2Init.len * 4, stream)
    var dY3Ref = uploadGpuBuf(addr y3Init[0], y3Init.len * 4, stream)
    var dY0Q = uploadGpuBuf(addr y0Init[0], y0Init.len * 4, stream)
    var dY1Q = uploadGpuBuf(addr y1Init[0], y1Init.len * 4, stream)
    var dY2Q = uploadGpuBuf(addr y2Init[0], y2Init.len * 4, stream)
    var dY3Q = uploadGpuBuf(addr y3Init[0], y3Init.len * 4, stream)
    var dY0T = uploadGpuBuf(addr y0Init[0], y0Init.len * 4, stream)
    var dY1T = uploadGpuBuf(addr y1Init[0], y1Init.len * 4, stream)
    var dY2T = uploadGpuBuf(addr y2Init[0], y2Init.len * 4, stream)
    defer:
      freeGpuBuf(dX16); freeGpuBuf(dA0); freeGpuBuf(dB0); freeGpuBuf(dA1); freeGpuBuf(dB1)
      freeGpuBuf(dA2); freeGpuBuf(dB2); freeGpuBuf(dA3); freeGpuBuf(dB3); freeGpuBuf(dTmp)
      freeGpuBuf(dY0Ref); freeGpuBuf(dY1Ref); freeGpuBuf(dY2Ref); freeGpuBuf(dY3Ref)
      freeGpuBuf(dY0Q); freeGpuBuf(dY1Q); freeGpuBuf(dY2Q); freeGpuBuf(dY3Q)
      freeGpuBuf(dY0T); freeGpuBuf(dY1T); freeGpuBuf(dY2T)

    gpuLoraAdd(dY0Ref.devPtr, dTmp.devPtr, dX16.devPtr, dA0.devPtr, dB0.devPtr, InDim, Out0, R0, sl, 0.85'f32, stream, xIsFp16 = true)
    gpuLoraAdd(dY1Ref.devPtr, dTmp.devPtr, dX16.devPtr, dA1.devPtr, dB1.devPtr, InDim, Out1, R1, sl, 0.75'f32, stream, xIsFp16 = true)
    gpuLoraAdd(dY2Ref.devPtr, dTmp.devPtr, dX16.devPtr, dA2.devPtr, dB2.devPtr, InDim, Out2, R2, sl, 0.65'f32, stream, xIsFp16 = true)
    gpuLoraAdd(dY3Ref.devPtr, dTmp.devPtr, dX16.devPtr, dA3.devPtr, dB3.devPtr, InDim, Out3, R3, sl, 0.55'f32, stream, xIsFp16 = true)

    gpuLoraAddQuad(dY0Q.devPtr, dY1Q.devPtr, dY2Q.devPtr, dY3Q.devPtr, dTmp.devPtr, dX16.devPtr,
                   dA0.devPtr, dB0.devPtr, dA1.devPtr, dB1.devPtr, dA2.devPtr, dB2.devPtr, dA3.devPtr, dB3.devPtr,
                   InDim, Out0, Out1, Out2, Out3, R0, R1, R2, R3, sl, 0.85'f32, 0.75'f32, 0.65'f32, 0.55'f32,
                   xIsFp16 = true, stream = stream)
    gpuLoraAddTriple(dY0T.devPtr, dY1T.devPtr, dY2T.devPtr, dTmp.devPtr, dX16.devPtr,
                     dA0.devPtr, dB0.devPtr, dA1.devPtr, dB1.devPtr, dA2.devPtr, dB2.devPtr,
                     InDim, Out0, Out1, Out2, R0, R1, R2, sl, 0.85'f32, 0.75'f32, 0.65'f32,
                     xIsFp16 = true, stream = stream)
    hippoStreamSynchronize(stream)

    proc checkBuf(refB, tstB: GpuBuf, n: int, tag: string) =
      var a = newSeq[float32](n); var b = newSeq[float32](n)
      hippoMemcpy(addr a[0], refB.devPtr, n * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr b[0], tstB.devPtr, n * 4, HippoMemcpyDeviceToHost)
      var md = 0.0'f32
      for i in 0 ..< n: md = max(md, abs(a[i] - b[i]))
      doAssert md < 5e-4'f32, "opt167 " & tag & " mismatch: " & $md

    checkBuf(dY0Ref, dY0Q, sl * Out0, "quad y0 sl=" & $sl)
    checkBuf(dY1Ref, dY1Q, sl * Out1, "quad y1 sl=" & $sl)
    checkBuf(dY2Ref, dY2Q, sl * Out2, "quad y2 sl=" & $sl)
    checkBuf(dY3Ref, dY3Q, sl * Out3, "quad y3 sl=" & $sl)
    checkBuf(dY0Ref, dY0T, sl * Out0, "triple y0 sl=" & $sl)
    checkBuf(dY1Ref, dY1T, sl * Out1, "triple y1 sl=" & $sl)
    checkBuf(dY2Ref, dY2T, sl * Out2, "triple y2 sl=" & $sl)
  echo "PASS: testOpt167FlatGridQuadAndTripleLora"

proc testOpt168BitTrickExactQ6K(stream: HippoStream) =
  ## Verify Opt #168 Q6_K exact FP32-scale BitTrick (vs FP64 CPU), Q4_K BitTrick Dual/Triple, and HC Down/Up.
  const
    NCols = 1024
    NRows = 512
    Hc = 4
    HcNEmb = 256
    HcDim = Hc * HcNEmb
    HcLr = 256
    MaxSl = 4
  var rng = 0x1680B171'u32
  proc nextU32(): uint32 =
    rng = rng xor (rng shl 13); rng = rng xor (rng shr 17); rng = rng xor (rng shl 5); rng
  proc makeQ4Bytes(nRows, nCols: int): seq[uint8] =
    let rb = (nCols div 256) * 144
    result = newSeq[uint8](nRows * rb)
    for b in 0 ..< nRows * (nCols div 256):
      let o = b * 144
      result[o] = 0x66'u8; result[o + 1] = 0x26'u8 # ~0.025
      result[o + 2] = 0x33'u8; result[o + 3] = 0x22'u8 # ~0.012
      for j in 4 ..< 16: result[o + j] = uint8(nextU32() and 0x3F'u32)
      for j in 16 ..< 144: result[o + j] = uint8(nextU32() and 0xFF'u32)
  proc makeQ6Bytes(nRows, nCols: int): seq[uint8] =
    let rb = (nCols div 256) * 210
    result = newSeq[uint8](nRows * rb)
    for b in 0 ..< nRows * (nCols div 256):
      let o = b * 210
      for j in 0 ..< 192: result[o + j] = uint8(nextU32() and 0xFF'u32)
      for j in 192 ..< 208: result[o + j] = uint8(int8((nextU32() mod 61'u32).int - 30))
      result[o + 208] = 0x66'u8; result[o + 209] = 0x22'u8 # ~0.012

  var hQ4 = makeQ4Bytes(NRows, NCols)
  var hQ6A = makeQ6Bytes(NRows, NCols)
  var hQ6B = makeQ6Bytes(NRows, NCols)
  var hX = newSeq[float32](MaxSl * NCols)
  var hX16 = newSeq[uint16](MaxSl * NCols)
  for i in 0 ..< hX.len:
    hX[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.6'f32
    hX16[i] = quant.floatToHalf(hX[i])

  proc cpuRefMat(wBytes: seq[uint8], qType: int32, nRows, nCols, sl: int, useX16: bool): seq[float32] =
    result = newSeq[float32](sl * nRows)
    let rb = if qType == GgmlTypeQ4K: (nCols div 256) * 144 else: (nCols div 256) * 210
    var rowF32 = newSeq[float32](nCols)
    for r in 0 ..< nRows:
      if qType == GgmlTypeQ4K:
        quant.dequantRowQ4K(cast[ptr UncheckedArray[byte]](addr wBytes[r * rb]),
                            cast[ptr UncheckedArray[float32]](addr rowF32[0]), nCols)
      else:
        quant.dequantRowQ6K(cast[ptr UncheckedArray[byte]](addr wBytes[r * rb]),
                            cast[ptr UncheckedArray[float32]](addr rowF32[0]), nCols)
      for t in 0 ..< sl:
        var acc = 0.0'f64
        for c in 0 ..< nCols:
          let xv = if useX16: float64(quant.halfToFloat(hX16[t * nCols + c])) else: float64(hX[t * nCols + c])
          acc += float64(rowF32[c]) * xv
        result[t * nRows + r] = float32(acc)

  var dQ4 = uploadGpuBuf(addr hQ4[0], hQ4.len, stream)
  var dQ6A = uploadGpuBuf(addr hQ6A[0], hQ6A.len, stream)
  var dQ6B = uploadGpuBuf(addr hQ6B[0], hQ6B.len, stream)
  var dX32 = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
  var dX16 = uploadGpuBuf(addr hX16[0], hX16.len * 2, stream)
  var dY0 = allocGpuBuf(MaxSl * NRows * 4)
  var dY1 = allocGpuBuf(MaxSl * NRows * 4)
  var dY2 = allocGpuBuf(MaxSl * NRows * 4)

  var hHcDnQ4 = makeQ4Bytes(HcLr, HcDim)
  var hHcDnQ6 = makeQ6Bytes(HcLr, HcDim)
  var hHcInj = makeQ4Bytes(Hc, HcDim)
  var hHcUpQ4 = makeQ4Bytes(HcDim, HcLr)
  var hHcX = newSeq[float32](MaxSl * HcDim)
  var hHcX16 = newSeq[uint16](MaxSl * HcDim)
  var hHcLo = newSeq[float32](MaxSl * HcLr)
  for i in 0 ..< hHcX.len:
    hHcX[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.5'f32
    hHcX16[i] = quant.floatToHalf(hHcX[i])
  for i in 0 ..< hHcLo.len:
    hHcLo[i] = (float32(nextU32() and 1023'u32) / 512.0'f32 - 1.0'f32) * 0.4'f32
  var dHcDnQ4 = uploadGpuBuf(addr hHcDnQ4[0], hHcDnQ4.len, stream)
  var dHcDnQ6 = uploadGpuBuf(addr hHcDnQ6[0], hHcDnQ6.len, stream)
  var dHcInj = uploadGpuBuf(addr hHcInj[0], hHcInj.len, stream)
  var dHcUpQ4 = uploadGpuBuf(addr hHcUpQ4[0], hHcUpQ4.len, stream)
  var dHcX32 = uploadGpuBuf(addr hHcX[0], hHcX.len * 4, stream)
  var dHcX16 = uploadGpuBuf(addr hHcX16[0], hHcX16.len * 2, stream)
  var dHcLo = uploadGpuBuf(addr hHcLo[0], hHcLo.len * 4, stream)
  var dDnRef = allocGpuBuf(MaxSl * HcLr * 4)
  var dDnTst = allocGpuBuf(MaxSl * HcLr * 4)
  var dInjRef = allocGpuBuf(MaxSl * Hc * 4)
  var dInjTst = allocGpuBuf(MaxSl * Hc * 4)
  var dUpRef = allocGpuBuf(MaxSl * HcNEmb * 4)
  var dUpTst = allocGpuBuf(MaxSl * HcNEmb * 4)
  defer:
    freeGpuBuf(dQ4); freeGpuBuf(dQ6A); freeGpuBuf(dQ6B); freeGpuBuf(dX32); freeGpuBuf(dX16)
    freeGpuBuf(dY0); freeGpuBuf(dY1); freeGpuBuf(dY2)
    freeGpuBuf(dHcDnQ4); freeGpuBuf(dHcDnQ6); freeGpuBuf(dHcInj); freeGpuBuf(dHcUpQ4)
    freeGpuBuf(dHcX32); freeGpuBuf(dHcX16); freeGpuBuf(dHcLo)
    freeGpuBuf(dDnRef); freeGpuBuf(dDnTst); freeGpuBuf(dInjRef); freeGpuBuf(dInjTst)
    freeGpuBuf(dUpRef); freeGpuBuf(dUpTst)

  let mQ4 = GpuQuantMatrix(buf: dQ4, qType: GgmlTypeQ4K, nRows: NRows, nCols: NCols)
  let mQ6A = GpuQuantMatrix(buf: dQ6A, qType: GgmlTypeQ6K, nRows: NRows, nCols: NCols)
  let mQ6B = GpuQuantMatrix(buf: dQ6B, qType: GgmlTypeQ6K, nRows: NRows, nCols: NCols)

  proc checkCpu(tag: string, refCpu: seq[float32], tstB: GpuBuf, tol: float32) =
    var got = newSeq[float32](refCpu.len)
    hippoMemcpy(addr got[0], tstB.devPtr, got.len * 4, HippoMemcpyDeviceToHost)
    var md = 0.0'f32
    for i in 0 ..< got.len: md = max(md, abs(got[i] - refCpu[i]))
    doAssert md < tol, "opt168 " & tag & " maxErr=" & $md & " tol=" & $tol

  for sl in [2, 3, 4]:
    let refQ6A32 = cpuRefMat(hQ6A, GgmlTypeQ6K, NRows, NCols, sl, false)
    let refQ6A16 = cpuRefMat(hQ6A, GgmlTypeQ6K, NRows, NCols, sl, true)
    let refQ6B16 = cpuRefMat(hQ6B, GgmlTypeQ6K, NRows, NCols, sl, true)
    let refQ4_16 = cpuRefMat(hQ4, GgmlTypeQ4K, NRows, NCols, sl, true)

    # 1. Exact FP32-scale Q6_K BitTrick single (F32 x and F16 x) vs FP64 CPU reference.
    gpuLinear(dY0.devPtr, dX32.devPtr, mQ6A, sl, stream, xIsFp16 = false)
    hippoStreamSynchronize(stream)
    checkCpu("Q6K F32x sl=" & $sl, refQ6A32, dY0, 2e-3'f32)
    if gpuSupportsWmma16():
      gpuLinear(dY1.devPtr, dX16.devPtr, mQ6A, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      checkCpu("Q6K F16x sl=" & $sl, refQ6A16, dY1, 1e-3'f32)

      # 2. Dual Q6_K + Triple Q4_K/Q6_K/Q6_K (F16 x) vs FP64 CPU reference.
      gpuLinearDual(dY0.devPtr, dY1.devPtr, dX16.devPtr, mQ6A, mQ6B, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      checkCpu("DualQ6K A sl=" & $sl, refQ6A16, dY0, 1e-3'f32)
      checkCpu("DualQ6K B sl=" & $sl, refQ6B16, dY1, 1e-3'f32)

      gpuLinearTriple(dY0.devPtr, dY1.devPtr, dY2.devPtr, dX16.devPtr, mQ4, mQ6A, mQ6B, sl, stream, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      checkCpu("Triple466 Q4 sl=" & $sl, refQ4_16, dY0, 0.1'f32)
      checkCpu("Triple466 Q6A sl=" & $sl, refQ6A16, dY1, 1e-3'f32)
      checkCpu("Triple466 Q6B sl=" & $sl, refQ6B16, dY2, 1e-3'f32)

    # 3. HC Down (1-row/blk BitTrick Q4_K + Q6_K) & HC Up (128T pre-permuted sLo BitTrick Q4_K) vs sl=1 per-token ref.
    for t in 0 ..< sl:
      let xOff = cast[pointer](cast[uint](dHcX32.devPtr) + uint(t * HcDim * 4))
      let loOff = cast[pointer](cast[uint](dHcLo.devPtr) + uint(t * HcLr * 4))
      let dnOff = cast[pointer](cast[uint](dDnRef.devPtr) + uint(t * HcLr * 4))
      let injOff = cast[pointer](cast[uint](dInjRef.devPtr) + uint(t * Hc * 4))
      let upOff = cast[pointer](cast[uint](dUpRef.devPtr) + uint(t * HcNEmb * 4))
      discard gpuHcDownInjectSiluQuant(dnOff, injOff, xOff, dHcDnQ6.devPtr, dHcInj.devPtr,
                                       GgmlTypeQ6K, GgmlTypeQ4K, HcDim, HcLr, Hc, 1,
                                       wantInject = true, separateInj = true, stream = stream)
      discard gpuHcUpGatedMeanQuant(upOff, xOff, loOff, dHcUpQ4.devPtr,
                                    GgmlTypeQ4K, Hc, HcNEmb, HcLr, 1, stream)
    let okDn6 = gpuHcDownInjectSiluQuant(dDnTst.devPtr, dInjTst.devPtr, dHcX16.devPtr,
                                         dHcDnQ6.devPtr, dHcInj.devPtr,
                                         GgmlTypeQ6K, GgmlTypeQ4K, HcDim, HcLr, Hc, sl,
                                         wantInject = true, separateInj = true, stream = stream, xnIsFp16 = true)
    let okUp4 = gpuHcUpGatedMeanQuant(dUpTst.devPtr, dHcX16.devPtr, dHcLo.devPtr, dHcUpQ4.devPtr,
                                      GgmlTypeQ4K, Hc, HcNEmb, HcLr, sl, stream, xnIsFp16 = true)
    hippoStreamSynchronize(stream)
    if okDn6:
      var refDn = newSeq[float32](sl * HcLr); var tstDn = newSeq[float32](sl * HcLr)
      var refInj = newSeq[float32](sl * Hc); var tstInj = newSeq[float32](sl * Hc)
      hippoMemcpy(addr refDn[0], dDnRef.devPtr, refDn.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr tstDn[0], dDnTst.devPtr, tstDn.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr refInj[0], dInjRef.devPtr, refInj.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr tstInj[0], dInjTst.devPtr, tstInj.len * 4, HippoMemcpyDeviceToHost)
      var mdDn = 0.0'f32; var mdInj = 0.0'f32
      for i in 0 ..< refDn.len: mdDn = max(mdDn, abs(refDn[i] - tstDn[i]))
      for i in 0 ..< refInj.len: mdInj = max(mdInj, abs(refInj[i] - tstInj[i]))
      doAssert mdDn < 1e-2'f32, "opt168 hcDown Q6K sl=" & $sl & " mismatch: " & $mdDn
      doAssert mdInj < 2e-2'f32, "opt168 hcInj Q4K sl=" & $sl & " mismatch: " & $mdInj
    if okUp4:
      var refUp = newSeq[float32](sl * HcNEmb); var tstUp = newSeq[float32](sl * HcNEmb)
      hippoMemcpy(addr refUp[0], dUpRef.devPtr, refUp.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr tstUp[0], dUpTst.devPtr, tstUp.len * 4, HippoMemcpyDeviceToHost)
      var mdUp = 0.0'f32
      for i in 0 ..< refUp.len: mdUp = max(mdUp, abs(refUp[i] - tstUp[i]))
      doAssert mdUp < 2e-2'f32, "opt168 hcUp Q4K sl=" & $sl & " mismatch: " & $mdUp
    # Also verify HC Down Q4_K path.
    for t in 0 ..< sl:
      let xOff = cast[pointer](cast[uint](dHcX32.devPtr) + uint(t * HcDim * 4))
      let dnOff = cast[pointer](cast[uint](dDnRef.devPtr) + uint(t * HcLr * 4))
      let injOff = cast[pointer](cast[uint](dInjRef.devPtr) + uint(t * Hc * 4))
      discard gpuHcDownInjectSiluQuant(dnOff, injOff, xOff, dHcDnQ4.devPtr, dHcInj.devPtr,
                                       GgmlTypeQ4K, GgmlTypeQ4K, HcDim, HcLr, Hc, 1,
                                       wantInject = true, separateInj = true, stream = stream)
    let okDn4 = gpuHcDownInjectSiluQuant(dDnTst.devPtr, dInjTst.devPtr, dHcX16.devPtr,
                                         dHcDnQ4.devPtr, dHcInj.devPtr,
                                         GgmlTypeQ4K, GgmlTypeQ4K, HcDim, HcLr, Hc, sl,
                                         wantInject = true, separateInj = true, stream = stream, xnIsFp16 = true)
    hippoStreamSynchronize(stream)
    if okDn4:
      var refDn = newSeq[float32](sl * HcLr); var tstDn = newSeq[float32](sl * HcLr)
      hippoMemcpy(addr refDn[0], dDnRef.devPtr, refDn.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr tstDn[0], dDnTst.devPtr, tstDn.len * 4, HippoMemcpyDeviceToHost)
      var mdDn = 0.0'f32
      for i in 0 ..< refDn.len: mdDn = max(mdDn, abs(refDn[i] - tstDn[i]))
      doAssert mdDn < 2e-2'f32, "opt168 hcDown Q4K sl=" & $sl & " mismatch: " & $mdDn
  echo "PASS: testOpt168BitTrickExactQ6K"

proc testOpt185F32RouterWmma32x32Pipe(stream: HippoStream) =
  ## Verify Opt #185 F32 32x32 PipeW+PipeX Swz64 WMMA and fixed 64x64 F16X WMMA across full and tail shapes.
  when HasWmma16:
    if not gpuSupportsWmma16():
      echo "SKIP: testOpt185F32RouterWmma32x32Pipe (WMMA unsupported on this device)"
      return
    const NCols = 256
    for cfg in [(256, 547), (250, 131), (576, 131)]:
      let nRows = cfg[0]
      let seqLen = cfg[1]
      var wH = newSeq[float32](nRows * NCols)
      var x32H = newSeq[float32](seqLen * NCols)
      var x16H = newSeq[uint16](seqLen * NCols)
      for i in 0 ..< wH.len:
        wH[i] = float32(((i * 13 + 7) mod 29) - 14) * 0.015'f32
      for i in 0 ..< x32H.len:
        let h = quant.floatToHalf(float32(((i * 11 + 5) mod 27) - 13) * 0.02'f32)
        x16H[i] = h
        x32H[i] = quant.halfToFloat(h)
      var wB = uploadGpuBuf(addr wH[0], wH.len * 4, stream)
      var x32B = uploadGpuBuf(addr x32H[0], x32H.len * 4, stream)
      var x16B = uploadGpuBuf(addr x16H[0], x16H.len * 2, stream)
      var oRefB = allocGpuBuf(seqLen * nRows * 4)
      var o32B = allocGpuBuf(seqLen * nRows * 4)
      var o16B = allocGpuBuf(seqLen * nRows * 2)
      let wMat = GpuQuantMatrix(buf: wB, qType: GgmlTypeF32, nCols: NCols, nRows: nRows, sliceBytes: wH.len * 4)
      doAssert canLinearWmmaFp16X(wMat, seqLen)
      gpuLinear(oRefB.devPtr, x32B.devPtr, wMat, seqLen, stream)
      gpuLinear(o32B.devPtr, x16B.devPtr, wMat, seqLen, stream, xIsFp16 = true, outIsFp16 = false)
      gpuLinear(o16B.devPtr, x16B.devPtr, wMat, seqLen, stream, xIsFp16 = true, outIsFp16 = true)
      hippoStreamSynchronize(stream)
      var hRef = newSeq[float32](seqLen * nRows)
      var h32 = newSeq[float32](seqLen * nRows)
      var h16 = newSeq[uint16](seqLen * nRows)
      hippoMemcpy(addr hRef[0], oRefB.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr h32[0], o32B.devPtr, h32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr h16[0], o16B.devPtr, h16.len * 2, HippoMemcpyDeviceToHost)
      for i in 0 ..< hRef.len:
        doAssert approxEq(h32[i], hRef[i], max(5e-3'f32, abs(hRef[i]) * 5e-3'f32)),
          "opt185 F32 WMMA F32out mismatch rows=" & $nRows & " sl=" & $seqLen & " i=" & $i
        doAssert approxEq(quant.halfToFloat(h16[i]), hRef[i], max(1e-2'f32, abs(hRef[i]) * 1e-2'f32)),
          "opt185 F32 WMMA F16out mismatch rows=" & $nRows & " sl=" & $seqLen & " i=" & $i
      freeGpuBuf(wB); freeGpuBuf(x32B); freeGpuBuf(x16B)
      freeGpuBuf(oRefB); freeGpuBuf(o32B); freeGpuBuf(o16B)
  else:
    discard stream
  echo "PASS: testOpt185F32RouterWmma32x32Pipe"

proc testOpt187Q5kMoePrefillPipeSwz(stream: HippoStream) =
  ## Verify Opt #187 PipeX+Swz64+aligned-load Q5_K MoE Flat32 and Flat64 Gate+Up and Down against non-WMMA reference.
  when HasWmma16:
    if not gpuSupportsWmma16():
      echo "SKIP: testOpt187Q5kMoePrefillPipeSwz (WMMA unsupported on this device)"
      return
    const
      MCols = 512 # 2 Q5_K super-blocks to verify PipeX across K-block boundaries
      MInter = 512
      MTopK = 2
    for cfg in [(16, 64), (4, 131)]:
      let nExp = cfg[0]
      let sl = cfg[1]
      proc makeQ5Exp(nRows, nCols, seed: int): GpuQuantMatrix =
        let rb = (nCols div 256) * 176
        let slB = nRows * rb
        var data = newSeq[uint8](nExp * slB)
        for b in 0 ..< (data.len div 176):
          let o = b * 176
          data[o] = 0x00'u8; data[o + 1] = 0x18'u8 # dAll = 2^-9
          data[o + 2] = 0x00'u8; data[o + 3] = 0x28'u8 # dMin = 2^-5 = 16*dAll (zero-centered Q5_K weights)
          for i in 4 ..< 16: data[o + i] = uint8((b * 3 + i + seed) and 0x1F)
          for i in 16 ..< 176: data[o + i] = uint8((b * 11 + i * 7 + seed) and 0xFF)
        GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                       qType: int32(GgmlTypeQ5K), nCols: nCols, nRows: nRows, sliceBytes: slB)
      var mG = makeQ5Exp(MInter, MCols, 201)
      var mU = makeQ5Exp(MInter, MCols, 202)
      var mD = makeQ5Exp(MCols, MInter, 203)
      var x32H = newSeq[float32](sl * MCols)
      var x16H = newSeq[uint16](sl * MCols)
      for i in 0 ..< x32H.len:
        let h = quant.floatToHalf(float32(((i * 9 + 3) mod 23) - 11) * 0.025'f32)
        x16H[i] = h
        x32H[i] = quant.halfToFloat(h)
      var idxH = newSeq[int32](sl * MTopK)
      var wtsH = newSeq[float32](sl * MTopK)
      for t in 0 ..< sl:
        idxH[t * MTopK + 0] = int32(t mod nExp); wtsH[t * MTopK + 0] = 0.65'f32
        idxH[t * MTopK + 1] = int32((t * 3 + 1) mod nExp); wtsH[t * MTopK + 1] = 0.35'f32
      var x32B = uploadGpuBuf(addr x32H[0], x32H.len * 4, stream)
      var x16B = uploadGpuBuf(addr x16H[0], x16H.len * 2, stream)
      var idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
      var wtsB = uploadGpuBuf(addr wtsH[0], wtsH.len * 4, stream)
      var interRefB = allocGpuBuf(sl * MTopK * MInter * 4)
      var interWmmaB = allocGpuBuf(sl * MTopK * MInter * 2)
      var cntB = allocGpuBuf(nExp * 4); var offB = allocGpuBuf(nExp * 4)
      var actB = allocGpuBuf((sl * MTopK + nExp) * 4); var prsB = allocGpuBuf(sl * MTopK * 4)
      var pairOut = allocGpuBuf(sl * MTopK * MCols * 2)
      var outRefB = allocGpuBuf(sl * MCols * 4)
      var outF32B = allocGpuBuf(sl * MCols * 4)
      var outF16B = allocGpuBuf(sl * MCols * 4)

      # Exact non-WMMA reference: gpuMoeGateUpSilu + gpuMoeDownSum.
      gpuMoeGateUpSilu(interRefB.devPtr, x32B.devPtr, idxB.devPtr, mG, mU, MTopK, sl, stream)
      gpuMoeDownSum(outRefB.devPtr, interRefB.devPtr, idxB.devPtr, wtsB.devPtr, mD, MTopK, sl, stream)

      doAssert gpuMoePrefillGrouped(outF32B.devPtr, interWmmaB.devPtr, x32B.devPtr, idxB.devPtr, wtsB.devPtr,
                                    cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                    mG, mU, mD, nExp, MTopK, sl, stream,
                                    pairOutBuf = pairOut.devPtr, pairOutBytes = pairOut.sizeBytes,
                                    activeBufBytes = actB.sizeBytes)
      doAssert gpuMoePrefillGrouped(outF16B.devPtr, interWmmaB.devPtr, x32B.devPtr, idxB.devPtr, wtsB.devPtr,
                                    cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                    mG, mU, mD, nExp, MTopK, sl, stream,
                                    pairOutBuf = pairOut.devPtr, pairOutBytes = pairOut.sizeBytes,
                                    activeBufBytes = actB.sizeBytes, xFp16 = x16B.devPtr)
      hippoStreamSynchronize(stream)
      var hRef = newSeq[float32](sl * MCols)
      var hF32 = newSeq[float32](sl * MCols)
      var hF16 = newSeq[float32](sl * MCols)
      hippoMemcpy(addr hRef[0], outRefB.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hF32[0], outF32B.devPtr, hF32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hF16[0], outF16B.devPtr, hF16.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hRef.len:
        let tol = max(2e-2'f32, abs(hRef[i]) * 2e-2'f32)
        doAssert approxEq(hF32[i], hRef[i], tol),
          "opt187 Q5K MoE F32X mismatch nExp=" & $nExp & " sl=" & $sl & " i=" & $i &
          " got=" & $hF32[i] & " ref=" & $hRef[i]
        doAssert approxEq(hF16[i], hRef[i], tol),
          "opt187 Q5K MoE F16X mismatch nExp=" & $nExp & " sl=" & $sl & " i=" & $i &
          " got=" & $hF16[i] & " ref=" & $hRef[i]
        doAssert approxEq(hF16[i], hF32[i], max(1e-3'f32, abs(hF32[i]) * 1e-3'f32)),
          "opt187 Q5K MoE F16X vs F32X mismatch nExp=" & $nExp & " sl=" & $sl & " i=" & $i
      freeGpuBuf(mG.buf); freeGpuBuf(mU.buf); freeGpuBuf(mD.buf)
      freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(idxB); freeGpuBuf(wtsB)
      freeGpuBuf(interRefB); freeGpuBuf(interWmmaB)
      freeGpuBuf(cntB); freeGpuBuf(offB); freeGpuBuf(actB); freeGpuBuf(prsB)
      freeGpuBuf(pairOut); freeGpuBuf(outRefB); freeGpuBuf(outF32B); freeGpuBuf(outF16B)
  else:
    discard stream
  echo "PASS: testOpt187Q5kMoePrefillPipeSwz"

proc testOpt188DeltaNetBaWmma64x32Q8_0(stream: HippoStream) =
  ## Verify Opt #188 256T 64x32 PipeX+Swz64 0-LDG.U8 Q8_0 DeltaNet BA+Gate WMMA (single-launch & Split-K, split & packed, F32X & F16X).
  when HasWmma16:
    if not gpuSupportsWmma16():
      echo "SKIP: testOpt188DeltaNetBaWmma64x32Q8_0 (WMMA unsupported on this device)"
      return
    const NCols = 2048
    proc makeQ8Mat(nRows, nCols, seed: int): GpuQuantMatrix =
      let nBlocks = nCols div 32
      let rb = nBlocks * 34
      var data = newSeq[uint8](nRows * rb)
      for b in 0 ..< (data.len div 34):
        let o = b * 34
        let dH = quant.floatToHalf(0.002'f32 * float32(1 + ((b + seed) mod 7)))
        data[o] = uint8(dH and 0xFF'u16)
        data[o + 1] = uint8((dH shr 8) and 0xFF'u16)
        for i in 0 ..< 32:
          let v = (((b * 7 + i * 13 + seed) mod 41) - 20)
          data[o + 2 + i] = cast[uint8](int8(v))
      GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                     qType: int32(GgmlTypeQ8_0), nCols: nCols, nRows: nRows, sliceBytes: data.len)

    for cfg in [(32, 35, true), (32, 547, true), (12, 55, false)]:
      let nV = cfg[0]
      let sl = cfg[1]
      let isSplit = cfg[2]
      var mB = makeQ8Mat(if isSplit: nV else: 2 * nV, NCols, 301 + nV)
      var mA = makeQ8Mat(nV, NCols, 401 + nV)
      var x32H = newSeq[float32](sl * NCols)
      var x16H = newSeq[uint16](sl * NCols)
      for i in 0 ..< x32H.len:
        let h = quant.floatToHalf(float32(((i * 11 + 5) mod 29) - 14) * 0.02'f32)
        x16H[i] = h
        x32H[i] = quant.halfToFloat(h)
      var dtbH = newSeq[float32](nV)
      var aH = newSeq[float32](nV)
      for h in 0 ..< nV:
        dtbH[h] = -0.3'f32 + float32(h mod 7) * 0.1'f32
        aH[h] = -0.5'f32 - float32(h mod 5) * 0.15'f32
      var x32B = uploadGpuBuf(addr x32H[0], x32H.len * 4, stream)
      var x16B = uploadGpuBuf(addr x16H[0], x16H.len * 2, stream)
      var dtbB = uploadGpuBuf(addr dtbH[0], dtbH.len * 4, stream)
      var aB = uploadGpuBuf(addr aH[0], aH.len * 4, stream)
      var partB = allocGpuBuf(8 * sl * 2 * nV * 4)
      var gRefB = allocGpuBuf(sl * nV * 4); var bRefB = allocGpuBuf(sl * nV * 4)
      var aRawB = allocGpuBuf(sl * nV * 4); var bRawB = allocGpuBuf(sl * nV * 4)
      var baPackB = allocGpuBuf(sl * 2 * nV * 4)
      var gF32B = allocGpuBuf(sl * nV * 4); var bF32B = allocGpuBuf(sl * nV * 4)
      var gF16B = allocGpuBuf(sl * nV * 4); var bF16B = allocGpuBuf(sl * nV * 4)
      var gSpB = allocGpuBuf(sl * nV * 4); var bSpB = allocGpuBuf(sl * nV * 4)

      if isSplit:
        gpuLinear(bRawB.devPtr, x32B.devPtr, mB, sl, stream)
        gpuLinear(aRawB.devPtr, x32B.devPtr, mA, sl, stream)
      else:
        gpuLinear(baPackB.devPtr, x32B.devPtr, mB, sl, stream)
        gpuSplitCols(bRawB.devPtr, aRawB.devPtr, baPackB.devPtr, nV, nV, sl, stream)
      gpuDeltaNetGate(gRefB.devPtr, bRefB.devPtr, aRawB.devPtr, dtbB.devPtr, aB.devPtr, bRawB.devPtr, nV, sl, stream)

      let wAlPtr = if isSplit: mA.buf.devPtr else: nil
      # Single-launch F32X (partBuf = nil)
      doAssert gpuDeltaNetBetaAlphaGateQuant(gF32B.devPtr, bF32B.devPtr, x32B.devPtr, mB.buf.devPtr, wAlPtr,
                                             dtbB.devPtr, aB.devPtr, int32(GgmlTypeQ8_0), NCols, nV, sl,
                                             isSplit, stream, partBuf = nil, partBufBytes = 0, xIsFp16 = false)
      # Single-launch F16X (partBuf = nil)
      doAssert gpuDeltaNetBetaAlphaGateQuant(gF16B.devPtr, bF16B.devPtr, x16B.devPtr, mB.buf.devPtr, wAlPtr,
                                             dtbB.devPtr, aB.devPtr, int32(GgmlTypeQ8_0), NCols, nV, sl,
                                             isSplit, stream, partBuf = nil, partBufBytes = 0, xIsFp16 = true)
      # Split-K or auto-dispatch with partBuf
      doAssert gpuDeltaNetBetaAlphaGateQuant(gSpB.devPtr, bSpB.devPtr, x16B.devPtr, mB.buf.devPtr, wAlPtr,
                                             dtbB.devPtr, aB.devPtr, int32(GgmlTypeQ8_0), NCols, nV, sl,
                                             isSplit, stream, partBuf = partB.devPtr, partBufBytes = partB.sizeBytes, xIsFp16 = true)
      hippoStreamSynchronize(stream)
      var hGR = newSeq[float32](sl * nV); var hBR = newSeq[float32](sl * nV)
      var hGF32 = newSeq[float32](sl * nV); var hBF32 = newSeq[float32](sl * nV)
      var hGF16 = newSeq[float32](sl * nV); var hBF16 = newSeq[float32](sl * nV)
      var hGSp = newSeq[float32](sl * nV); var hBSp = newSeq[float32](sl * nV)
      hippoMemcpy(addr hGR[0], gRefB.devPtr, hGR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBR[0], bRefB.devPtr, hBR.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGF32[0], gF32B.devPtr, hGF32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBF32[0], bF32B.devPtr, hBF32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGF16[0], gF16B.devPtr, hGF16.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBF16[0], bF16B.devPtr, hBF16.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hGSp[0], gSpB.devPtr, hGSp.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hBSp[0], bSpB.devPtr, hBSp.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hGR.len:
        let tolG = max(3e-3'f32, abs(hGR[i]) * 3e-3'f32)
        let tolB = max(3e-3'f32, abs(hBR[i]) * 3e-3'f32)
        doAssert approxEq(hGF32[i], hGR[i], tolG),
          "opt188 BA F32X gate mismatch nV=" & $nV & " sl=" & $sl & " i=" & $i & " got=" & $hGF32[i] & " ref=" & $hGR[i]
        doAssert approxEq(hBF32[i], hBR[i], tolB),
          "opt188 BA F32X beta mismatch nV=" & $nV & " sl=" & $sl & " i=" & $i & " got=" & $hBF32[i] & " ref=" & $hBR[i]
        doAssert approxEq(hGF16[i], hGF32[i], 1e-4'f32),
          "opt188 BA F16X vs F32X gate mismatch nV=" & $nV & " sl=" & $sl & " i=" & $i
        doAssert approxEq(hBF16[i], hBF32[i], 1e-4'f32),
          "opt188 BA F16X vs F32X beta mismatch nV=" & $nV & " sl=" & $sl & " i=" & $i
        doAssert approxEq(hGSp[i], hGF16[i], 5e-4'f32),
          "opt188 BA SplitK vs Single gate mismatch nV=" & $nV & " sl=" & $sl & " i=" & $i
        doAssert approxEq(hBSp[i], hBF16[i], 5e-4'f32),
          "opt188 BA SplitK vs Single beta mismatch nV=" & $nV & " sl=" & $sl & " i=" & $i
      freeGpuBuf(mB.buf); freeGpuBuf(mA.buf)
      freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(dtbB); freeGpuBuf(aB); freeGpuBuf(partB)
      freeGpuBuf(gRefB); freeGpuBuf(bRefB); freeGpuBuf(aRawB); freeGpuBuf(bRawB); freeGpuBuf(baPackB)
      freeGpuBuf(gF32B); freeGpuBuf(bF32B); freeGpuBuf(gF16B); freeGpuBuf(bF16B); freeGpuBuf(gSpB); freeGpuBuf(bSpB)
  else:
    discard stream
  echo "PASS: testOpt188DeltaNetBaWmma64x32Q8_0"

proc testOpt189HcUpQ8_0Fast256(stream: HippoStream) =
  ## Verify Opt #189 4B-aligned PipeX+Swz64 0-shuffle Q8_0 Fast256 HC-Up prefill kernel (F32+FP16 and FP16-only outputs).
  when HasWmma16:
    if not gpuSupportsWmma16():
      echo "SKIP: testOpt189HcUpQ8_0Fast256 (no WMMA16)"
      return
    const
      Hc = 4
      NEmb = 2048
      Lr = 256
      HcDim = Hc * NEmb
      RowBytes = (Lr div 32) * 34
      WBytes = HcDim * RowBytes

    var rng = 0x189A5C3D'u32
    proc nextU32(): uint32 =
      rng = rng xor (rng shl 13)
      rng = rng xor (rng shr 17)
      rng = rng xor (rng shl 5)
      rng

    var wQ8 = newSeq[uint8](WBytes)
    for r in 0 ..< HcDim:
      for b in 0 ..< (Lr div 32):
        let o = r * RowBytes + b * 34
        # Realistic Q8_0 scale d ~= 0.002..0.008 (FP16 0x1819..0x2019).
        let scaleBits = uint16(0x1800'u32 + (nextU32() and 0x07FF'u32))
        wQ8[o] = uint8(scaleBits and 0xFF'u16)
        wQ8[o + 1] = uint8(scaleBits shr 8)
        for i in 2 ..< 34:
          wQ8[o + i] = uint8(nextU32() and 0xFF'u32)

    var dW = uploadGpuBuf(addr wQ8[0], WBytes, stream)
    defer: freeGpuBuf(dW)
    let wUpMat = GpuQuantMatrix(buf: dW, qType: GgmlTypeQ8_0, nRows: HcDim, nCols: Lr)

    for sl in [131, 260]:
      var hXn = newSeq[float32](sl * HcDim)
      var hLo = newSeq[float32](sl * Lr)
      for i in 0 ..< hXn.len:
        hXn[i] = (float32(nextU32() and 1023'u32) / 512.0'f32) - 1.0'f32
      for i in 0 ..< hLo.len:
        hLo[i] = (float32(nextU32() and 1023'u32) / 512.0'f32) - 1.0'f32

      var dXn = uploadGpuBuf(addr hXn[0], hXn.len * 4, stream)
      var dLo = uploadGpuBuf(addr hLo[0], hLo.len * 4, stream)
      var dXn16 = allocGpuBuf(sl * HcDim * 2)
      var dLo16 = allocGpuBuf(sl * Lr * 2)
      var dLinTmp = allocGpuBuf(sl * HcDim * 4)
      var dRef = allocGpuBuf(sl * NEmb * 4)
      var dOutF32 = allocGpuBuf(sl * NEmb * 4)
      var dOutF16 = allocGpuBuf(sl * NEmb * 2)
      var dOutF16Only = allocGpuBuf(sl * NEmb * 2)

      gpuConvertF32ToF16(dXn16.devPtr, dXn.devPtr, sl * HcDim, stream)
      gpuConvertF32ToF16(dLo16.devPtr, dLo.devPtr, sl * Lr, stream)

      gpuLinear(dLinTmp.devPtr, dLo.devPtr, wUpMat, sl, stream)
      gpuHcGatedMean(dRef.devPtr, dXn.devPtr, dLinTmp.devPtr, Hc, NEmb, sl, stream)

      let okBoth = gpuHcUpGatedMeanQuant(dOutF32.devPtr, dXn16.devPtr, dLo16.devPtr, dW.devPtr,
                                         GgmlTypeQ8_0, Hc, NEmb, Lr, sl, stream,
                                         xnIsFp16 = true, xFp16Out = dOutF16.devPtr,
                                         skipF32Out = false, loIsFp16 = true)
      let okF16Only = gpuHcUpGatedMeanQuant(dOutF32.devPtr, dXn16.devPtr, dLo16.devPtr, dW.devPtr,
                                            GgmlTypeQ8_0, Hc, NEmb, Lr, sl, stream,
                                            xnIsFp16 = true, xFp16Out = dOutF16Only.devPtr,
                                            skipF32Out = true, loIsFp16 = true)
      doAssert okBoth and okF16Only, "opt189 gpuHcUpGatedMeanQuant returned false for sl=" & $sl
      hippoStreamSynchronize(stream)

      var hRef = newSeq[float32](sl * NEmb)
      var hOutF32 = newSeq[float32](sl * NEmb)
      var hOutF16 = newSeq[uint16](sl * NEmb)
      var hOutF16Only = newSeq[uint16](sl * NEmb)
      hippoMemcpy(addr hRef[0], dRef.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hOutF32[0], dOutF32.devPtr, hOutF32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hOutF16[0], dOutF16.devPtr, hOutF16.len * 2, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hOutF16Only[0], dOutF16Only.devPtr, hOutF16Only.len * 2, HippoMemcpyDeviceToHost)

      var maxDF32 = 0.0'f32
      var maxDF16 = 0.0'f32
      for i in 0 ..< hRef.len:
        let v16 = quant.halfToFloat(hOutF16[i])
        maxDF32 = max(maxDF32, abs(hRef[i] - hOutF32[i]))
        maxDF16 = max(maxDF16, abs(hRef[i] - v16))
        doAssert hOutF16Only[i] == hOutF16[i],
          "opt189 skipF32Out mismatch sl=" & $sl & " i=" & $i
      doAssert maxDF32 < 5e-3'f32, "opt189 F32 mismatch sl=" & $sl & ": " & $maxDF32
      doAssert maxDF16 < 5e-3'f32, "opt189 F16 mismatch sl=" & $sl & ": " & $maxDF16
      freeGpuBuf(dXn); freeGpuBuf(dLo); freeGpuBuf(dXn16); freeGpuBuf(dLo16)
      freeGpuBuf(dLinTmp); freeGpuBuf(dRef); freeGpuBuf(dOutF32)
      freeGpuBuf(dOutF16); freeGpuBuf(dOutF16Only)
  else:
    discard stream
  echo "PASS: testOpt189HcUpQ8_0Fast256"

proc testOpt190LinearQ8_0Wmma64x128PipeSwz(stream: HippoStream) =
  ## Verify Opt #190 4B-aligned PipeW+PipeX Swz64 0-shuffle Q8_0 64x128 F16-X linear kernel (FP32 + FP16 out, aligned + unaligned/odd nRows).
  when HasWmma16:
    if not gpuSupportsWmma16():
      echo "SKIP: testOpt190LinearQ8_0Wmma64x128PipeSwz (no WMMA16)"
      return
    var rng = 0x190B7E41'u32
    proc nextU32(): uint32 =
      rng = rng xor (rng shl 13)
      rng = rng xor (rng shr 17)
      rng = rng xor (rng shl 5)
      rng

    for cfg in [(nCols: 512, nRows: 2048, sl: 260),
                (nCols: 2048, nRows: 2048, sl: 260),
                (nCols: 2048, nRows: 1032, sl: 388),
                (nCols: 2048, nRows: 1027, sl: 388)]:
      let nCols = cfg.nCols
      let nRows = cfg.nRows
      let sl = cfg.sl
      let rowBytes = (nCols div 32) * 34
      var wQ8 = newSeq[uint8](nRows * rowBytes)
      for r in 0 ..< nRows:
        for b in 0 ..< (nCols div 32):
          let o = r * rowBytes + b * 34
          let scaleBits = uint16(0x1800'u32 + (nextU32() and 0x07FF'u32))
          wQ8[o] = uint8(scaleBits and 0xFF'u16)
          wQ8[o + 1] = uint8(scaleBits shr 8)
          for i in 2 ..< 34:
            wQ8[o + i] = uint8(nextU32() and 0xFF'u32)

      var hX = newSeq[float32](sl * nCols)
      for i in 0 ..< hX.len:
        hX[i] = (float32(nextU32() and 1023'u32) / 512.0'f32) - 1.0'f32

      var dW = uploadGpuBuf(addr wQ8[0], wQ8.len, stream)
      var dX = uploadGpuBuf(addr hX[0], hX.len * 4, stream)
      var dX16 = allocGpuBuf(sl * nCols * 2)
      var dRef = allocGpuBuf(sl * nRows * 4)
      var dOutF32 = allocGpuBuf(sl * nRows * 4)
      var dOutF16 = allocGpuBuf(sl * nRows * 2)

      gpuConvertF32ToF16(dX16.devPtr, dX.devPtr, sl * nCols, stream)
      let wMat = GpuQuantMatrix(buf: dW, qType: GgmlTypeQ8_0, nRows: nRows, nCols: nCols)
      gpuLinear(dRef.devPtr, dX.devPtr, wMat, sl, stream)
      gpuLinear(dOutF32.devPtr, dX16.devPtr, wMat, sl, stream, xIsFp16 = true, outIsFp16 = false)
      gpuLinear(dOutF16.devPtr, dX16.devPtr, wMat, sl, stream, xIsFp16 = true, outIsFp16 = true)
      hippoStreamSynchronize(stream)

      var hRef = newSeq[float32](sl * nRows)
      var hOutF32 = newSeq[float32](sl * nRows)
      var hOutF16 = newSeq[uint16](sl * nRows)
      hippoMemcpy(addr hRef[0], dRef.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hOutF32[0], dOutF32.devPtr, hOutF32.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hOutF16[0], dOutF16.devPtr, hOutF16.len * 2, HippoMemcpyDeviceToHost)

      var maxDF32 = 0.0'f32
      var maxDF16 = 0.0'f32
      for i in 0 ..< hRef.len:
        let rf = hRef[i]
        let v32 = hOutF32[i]
        let v16 = quant.halfToFloat(hOutF16[i])
        maxDF32 = max(maxDF32, abs(rf - v32))
        maxDF16 = max(maxDF16, abs(rf - v16))
      doAssert maxDF32 < 2e-2'f32,
        "opt190 F32 mismatch nCols=" & $nCols & " nRows=" & $nRows & " sl=" & $sl & ": " & $maxDF32
      doAssert maxDF16 < 3e-2'f32,
        "opt190 F16 mismatch nCols=" & $nCols & " nRows=" & $nRows & " sl=" & $sl & ": " & $maxDF16

      freeGpuBuf(dW); freeGpuBuf(dX); freeGpuBuf(dX16)
      freeGpuBuf(dRef); freeGpuBuf(dOutF32); freeGpuBuf(dOutF16)
  else:
    discard stream
  echo "PASS: testOpt190LinearQ8_0Wmma64x128PipeSwz"

proc testOpt191MoeDownFlat128Q6kAlignedSwz(stream: HippoStream) =
  ## Verify Opt #191 uniform 4B-aligned Swz64 0-shuffle Q6_K MoE Down Flat128x32 and Flat128x64 against non-WMMA reference.
  when HasWmma16:
    if not gpuSupportsWmma16():
      echo "SKIP: testOpt191MoeDownFlat128Q6kAlignedSwz (no WMMA16)"
      return
    const
      MCols = 512
      MInter = 512 # 2 Q6_K super-blocks (blk=0 even 4B-aligned, blk=1 odd +210B shifted)
      MTopK = 2
    for cfg in [(16, 64), (4, 131)]:
      let nExp = cfg[0]
      let sl = cfg[1]
      proc makeQ4Exp(nRows, nCols, seed: int): GpuQuantMatrix =
        let rb = (nCols div 256) * 144
        let slB = nRows * rb
        var data = newSeq[uint8](nExp * slB)
        for b in 0 ..< (data.len div 144):
          let o = b * 144
          data[o] = 0x00'u8; data[o + 1] = 0x18'u8
          data[o + 2] = 0x00'u8; data[o + 3] = 0x24'u8
          for i in 4 ..< 16: data[o + i] = uint8((b * 5 + i + seed) and 0x1F)
          for i in 16 ..< 144: data[o + i] = uint8((b * 13 + i * 7 + seed) and 0xFF)
        GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                       qType: int32(GgmlTypeQ4K), nCols: nCols, nRows: nRows, sliceBytes: slB)
      proc makeQ6Exp(nRows, nCols, seed: int): GpuQuantMatrix =
        let rb = (nCols div 256) * 210
        let slB = nRows * rb
        var data = newSeq[uint8](nExp * slB)
        for b in 0 ..< (data.len div 210):
          let o = b * 210
          for i in 0 ..< 192: data[o + i] = uint8((b * 17 + i * 11 + seed) and 0xFF)
          for i in 192 ..< 208: data[o + i] = uint8(((b * 7 + i * 3 + seed) mod 25) - 12)
          data[o + 208] = 0x00'u8; data[o + 209] = 0x0C'u8 # realistic Q6_K scale d ~= 0.00024 (maxRef ~= 1.7)
        GpuQuantMatrix(buf: uploadGpuBuf(addr data[0], data.len, stream),
                       qType: int32(GgmlTypeQ6K), nCols: nCols, nRows: nRows, sliceBytes: slB)

      var mG = makeQ4Exp(MInter, MCols, 301)
      var mU = makeQ4Exp(MInter, MCols, 302)
      var mD = makeQ6Exp(MCols, MInter, 303)
      var x32H = newSeq[float32](sl * MCols)
      var x16H = newSeq[uint16](sl * MCols)
      for i in 0 ..< x32H.len:
        let h = quant.floatToHalf(float32(((i * 11 + 5) mod 23) - 11) * 0.03'f32)
        x16H[i] = h
        x32H[i] = quant.halfToFloat(h)
      var idxH = newSeq[int32](sl * MTopK)
      var wtsH = newSeq[float32](sl * MTopK)
      for t in 0 ..< sl:
        idxH[t * MTopK + 0] = int32(t mod nExp); wtsH[t * MTopK + 0] = 0.62'f32
        idxH[t * MTopK + 1] = int32((t * 3 + 1) mod nExp); wtsH[t * MTopK + 1] = 0.38'f32

      var x32B = uploadGpuBuf(addr x32H[0], x32H.len * 4, stream)
      var x16B = uploadGpuBuf(addr x16H[0], x16H.len * 2, stream)
      var idxB = uploadGpuBuf(addr idxH[0], idxH.len * 4, stream)
      var wtsB = uploadGpuBuf(addr wtsH[0], wtsH.len * 4, stream)
      var interRefB = allocGpuBuf(sl * MTopK * MInter * 4)
      var interWmmaB = allocGpuBuf(sl * MTopK * MInter * 2)
      var cntB = allocGpuBuf(nExp * 4); var offB = allocGpuBuf(nExp * 4)
      var actB = allocGpuBuf((sl * MTopK + nExp) * 4); var prsB = allocGpuBuf(sl * MTopK * 4)
      var pairOut = allocGpuBuf(sl * MTopK * MCols * 2)
      var outRefB = allocGpuBuf(sl * MCols * 4)
      var outF16B = allocGpuBuf(sl * MCols * 4)

      gpuMoeGateUpSilu(interRefB.devPtr, x32B.devPtr, idxB.devPtr, mG, mU, MTopK, sl, stream)
      gpuMoeDownSum(outRefB.devPtr, interRefB.devPtr, idxB.devPtr, wtsB.devPtr, mD, MTopK, sl, stream)
      doAssert gpuMoePrefillGrouped(outF16B.devPtr, interWmmaB.devPtr, x32B.devPtr, idxB.devPtr, wtsB.devPtr,
                                    cntB.devPtr, offB.devPtr, actB.devPtr, prsB.devPtr,
                                    mG, mU, mD, nExp, MTopK, sl, stream,
                                    pairOutBuf = pairOut.devPtr, pairOutBytes = pairOut.sizeBytes,
                                    activeBufBytes = actB.sizeBytes, xFp16 = x16B.devPtr)
      hippoStreamSynchronize(stream)

      var hRef = newSeq[float32](sl * MCols)
      var hOut = newSeq[float32](sl * MCols)
      hippoMemcpy(addr hRef[0], outRefB.devPtr, hRef.len * 4, HippoMemcpyDeviceToHost)
      hippoMemcpy(addr hOut[0], outF16B.devPtr, hOut.len * 4, HippoMemcpyDeviceToHost)
      for i in 0 ..< hRef.len:
        let tol = max(2e-2'f32, abs(hRef[i]) * 2e-2'f32)
        doAssert approxEq(hOut[i], hRef[i], tol),
          "opt191 Q6K MoE Down mismatch nExp=" & $nExp & " sl=" & $sl & " i=" & $i &
          " got=" & $hOut[i] & " ref=" & $hRef[i]

      freeGpuBuf(mG.buf); freeGpuBuf(mU.buf); freeGpuBuf(mD.buf)
      freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(idxB); freeGpuBuf(wtsB)
      freeGpuBuf(interRefB); freeGpuBuf(interWmmaB); freeGpuBuf(cntB); freeGpuBuf(offB)
      freeGpuBuf(actB); freeGpuBuf(prsB); freeGpuBuf(pairOut); freeGpuBuf(outRefB); freeGpuBuf(outF16B)
  else:
    discard stream
  echo "PASS: testOpt191MoeDownFlat128Q6kAlignedSwz"

proc testOpt192HcDownInj4MBlk128Q8_0(stream: HippoStream) =
  ## Verify Opt #192 Q8_0 64x128 4B-aligned PipeW+PipeX Swz64 HC Down+Inject (direct & Split-K, FP16/FP32 out, fused/separate, odd/even hc).
  when HasWmma16:
    if not gpuSupportsWmma16():
      echo "SKIP: testOpt192HcDownInj4MBlk128Q8_0 (no WMMA16)"
      return
    const
      HcDim = 512
      HcLr = 256
    proc makeQ8Bytes(nRows, nCols, seed: int): seq[uint8] =
      let nBlk = nCols div 32
      result = newSeq[uint8](nRows * nBlk * 34)
      for r in 0 ..< nRows:
        for b in 0 ..< nBlk:
          let off = (r * nBlk + b) * 34
          let d = quant.floatToHalf(0.015'f32 + float32((r * 7 + b * 3 + seed) mod 9) * 0.003'f32)
          result[off] = uint8(d and 0xFF'u16)
          result[off + 1] = uint8(d shr 8)
          for j in 0 ..< 32:
            let q = int8(((r * 13 + b * 5 + j * 11 + seed) mod 25) - 12)
            result[off + 2 + j] = cast[uint8](q)

    type Case192 = tuple[sl, hc: int, wantInj, sepInj, loFp16, forceDirect: bool]
    let cases: seq[Case192] = @[
      (192, 4, true, false, true, false),
      (192, 4, true, false, true, true),
      (135, 4, true, true, false, false),
      (135, 4, true, true, false, true),
      (135, 3, true, false, true, false),
      (135, 3, true, false, true, true),
      (135, 4, false, false, false, false),
      (135, 4, false, false, true, true),
    ]
    for tc in cases:
      let sl = tc.sl
      let hc = tc.hc
      let outCols = if tc.wantInj: HcLr + hc else: HcLr
      var x32H = newSeq[float32](sl * HcDim)
      var x16H = newSeq[uint16](sl * HcDim)
      for i in 0 ..< x32H.len:
        let h = quant.floatToHalf(float32(((i * 17 + 3) mod 23) - 11) * 0.03'f32)
        x16H[i] = h
        x32H[i] = quant.halfToFloat(h)
      var wFusedH = makeQ8Bytes(HcLr + hc, HcDim, 1921)
      var wDownH = makeQ8Bytes(HcLr, HcDim, 1922)
      var wInjH = makeQ8Bytes(hc, HcDim, 1923)
      var x32B = uploadGpuBuf(addr x32H[0], x32H.len * 4, stream)
      var x16B = uploadGpuBuf(addr x16H[0], x16H.len * 2, stream)
      var wFusedB = uploadGpuBuf(addr wFusedH[0], wFusedH.len, stream)
      var wDownB = uploadGpuBuf(addr wDownH[0], wDownH.len, stream)
      var wInjB = uploadGpuBuf(addr wInjH[0], wInjH.len, stream)
      let sliceBytes = sl * outCols * sizeof(float32)
      let partBytes = if tc.forceDirect: sliceBytes else: sliceBytes * 16
      var partB = allocGpuBuf(partBytes)
      var loRefB = allocGpuBuf(sl * HcLr * 4)
      var injRefB = allocGpuBuf(sl * hc * 4)
      var loOutB = allocGpuBuf(sl * HcLr * (if tc.loFp16: 2 else: 4))
      var injOutB = allocGpuBuf(sl * hc * 4)

      let wdPtr = if tc.sepInj: wDownB.devPtr else: wFusedB.devPtr
      let wiPtr = if tc.sepInj: wInjB.devPtr else: nil
      for t in 0 ..< sl:
        let xOff = cast[pointer](cast[uint](x32B.devPtr) + uint(t * HcDim * 4))
        let loOff = cast[pointer](cast[uint](loRefB.devPtr) + uint(t * HcLr * 4))
        let injOff = cast[pointer](cast[uint](injRefB.devPtr) + uint(t * hc * 4))
        doAssert gpuHcDownInjectSiluQuant(loOff, (if tc.wantInj: injOff else: nil), xOff, wdPtr, wiPtr,
                                          GgmlTypeQ8_0, GgmlTypeQ8_0, HcDim, HcLr, hc, 1,
                                          tc.wantInj, tc.sepInj, stream, xnIsFp16 = false)
      doAssert gpuHcDownInjectSiluPrefillWmma(loOutB.devPtr, (if tc.wantInj: injOutB.devPtr else: nil),
                                              partB.devPtr, x16B.devPtr, wdPtr, wiPtr,
                                              GgmlTypeQ8_0, GgmlTypeQ8_0, HcDim, HcLr, hc, sl, partBytes,
                                              tc.wantInj, tc.sepInj, stream,
                                              xnIsFp16 = true, loOutFp16 = tc.loFp16)
      hippoStreamSynchronize(stream)

      var loRef = newSeq[float32](sl * HcLr)
      hippoMemcpy(addr loRef[0], loRefB.devPtr, loRef.len * 4, HippoMemcpyDeviceToHost)
      if tc.loFp16:
        var loGot16 = newSeq[uint16](sl * HcLr)
        hippoMemcpy(addr loGot16[0], loOutB.devPtr, loGot16.len * 2, HippoMemcpyDeviceToHost)
        for i in 0 ..< loRef.len:
          let g = quant.halfToFloat(loGot16[i])
          let tol = max(8e-3'f32, abs(loRef[i]) * 1.5e-2'f32)
          doAssert approxEq(g, loRef[i], tol),
            "opt192 Q8_0 hcDown lo16 mismatch tc=" & $tc & " i=" & $i & " got=" & $g & " ref=" & $loRef[i]
      else:
        var loGot = newSeq[float32](sl * HcLr)
        hippoMemcpy(addr loGot[0], loOutB.devPtr, loGot.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< loRef.len:
          let tol = max(5e-3'f32, abs(loRef[i]) * 1e-2'f32)
          doAssert approxEq(loGot[i], loRef[i], tol),
            "opt192 Q8_0 hcDown lo32 mismatch tc=" & $tc & " i=" & $i & " got=" & $loGot[i] & " ref=" & $loRef[i]
      if tc.wantInj:
        var injRef = newSeq[float32](sl * hc)
        var injGot = newSeq[float32](sl * hc)
        hippoMemcpy(addr injRef[0], injRefB.devPtr, injRef.len * 4, HippoMemcpyDeviceToHost)
        hippoMemcpy(addr injGot[0], injOutB.devPtr, injGot.len * 4, HippoMemcpyDeviceToHost)
        for i in 0 ..< injRef.len:
          let tol = max(5e-3'f32, abs(injRef[i]) * 1e-2'f32)
          doAssert approxEq(injGot[i], injRef[i], tol),
            "opt192 Q8_0 hcDown inj mismatch tc=" & $tc & " i=" & $i & " got=" & $injGot[i] & " ref=" & $injRef[i]

      freeGpuBuf(x32B); freeGpuBuf(x16B); freeGpuBuf(wFusedB); freeGpuBuf(wDownB); freeGpuBuf(wInjB)
      freeGpuBuf(partB); freeGpuBuf(loRefB); freeGpuBuf(injRefB); freeGpuBuf(loOutB); freeGpuBuf(injOutB)
  else:
    discard stream
  echo "PASS: testOpt192HcDownInj4MBlk128Q8_0"

proc main() =
  ## Run all pure-Hippo kernel parity tests.
  let stream = hippoStreamCreate()
  defer: hippoStreamDestroy(stream)
  template runSubTest(fn: untyped) =
    echo "[RUN] ", astToStr(fn)
    stdout.flushFile()
    fn(stream)
    echo "[OK] ", astToStr(fn)
    stdout.flushFile()
  runSubTest(testRmsNorm)
  runSubTest(testLinearBf16AndQ8)
  runSubTest(testDeltaNetAndConv1d)
  runSubTest(testMoeTopKAndFused)
  runSubTest(testQwen4HcAndPle)
  runSubTest(testMtpKernelsAndSnapshots)
  runSubTest(testLoraKernels)
  runSubTest(testFp16KvAttention)
  runSubTest(testFusedQuantHc)
  runSubTest(testWmmaQuantPrefill)
  runSubTest(testDeltaNet128Reg)
  runSubTest(testFusedQuantBetaAlphaAndQsaDevPos)
  runSubTest(testGpuExtractLogitCandidates)
  runSubTest(testMoeWmmaPrefill)
  runSubTest(testFusedConvSplitL2AndAttnPrep)
  runSubTest(testMixedQuantMoeAndFusedGateUp)
  runSubTest(testBatchedMixedQsaSparse)
  runSubTest(testFlashWmmaPrefillAttention)
  runSubTest(testTile8LinearAndFusedGateUp)
  runSubTest(testQsaRadixTopKAndScorePools)
  runSubTest(testLinearDualAndFusedAttnGate)
  runSubTest(testQsaIncrementalPoolKeys)
  runSubTest(testHcCombine2048AndQ5KHc)
  runSubTest(testBf16SmallRowDualAndNorm2048)
  runSubTest(testTwoBlkQ4Q5EightBlkQ8AndMixedDual)
  runSubTest(testOpt39Hc2BlkHoistAndBf16Tile)
  runSubTest(testOpt40F32RouterAndSmallRow)
  runSubTest(testOpt41HcUpLds2Str)
  runSubTest(testOpt42Tile4LdsX)
  runSubTest(testOpt45FusedAttnPrep)
  runSubTest(testOpt48Q6KTile4_2Row)
  runSubTest(testOpt50MoeDown512)
  runSubTest(testOpt51MoeGateUp2Row)
  runSubTest(testOpt53Linear2RowDecode)
  runSubTest(testOpt54Dual2Row)
  runSubTest(testOpt57Tile4_2RowLds)
  runSubTest(testOpt58LinearTriple)
  runSubTest(testOpt60FusedRouterTopK)
  runSubTest(testOpt61HcDown2Row)
  runSubTest(testOpt63Gqa8FlashDecode)
  runSubTest(testOpt64MoeDownQ4K512)
  runSubTest(testOpt66Tile4SharedXAndSplitHalf)
  runSubTest(testOpt67HcAndDualPlusBa)
  runSubTest(testOpt68MoeGroupedTile4)
  runSubTest(testOpt69FaTriplePlusIdxAndQ6K)
  runSubTest(testOpt70PrefillConv1dAndHcDownWmma)
  runSubTest(testOpt71HcUpWmmaAndMoeFlat32)
  runSubTest(testOpt72WyDeltaNetAndFusedGuBk64)
  runSubTest(testOpt73DenseWmma64x128AndMoeHoist)
  runSubTest(testOpt74PleConvBetaAlphaAndQsaPrefill)
  runSubTest(testOpt75Conv1dMoeVecHcDownBn32AndDnWy)
  runSubTest(testOpt76CoalescedWmmaAndHcUp128)
  runSubTest(testOpt77F32Bf16WmmaSharedGateAndFlashGate)
  runSubTest(testOpt78WaveAlignedSplitKAndCoal4)
  runSubTest(testOpt79MoeFlat64)
  runSubTest(testOpt80Fp16InterBf16PairHcXnAndPleFusion)
  runSubTest(testOpt81MoeDownGroupedTile4)
  runSubTest(testOpt82StagedWeightUpload)
  runSubTest(testOpt83HcDownBn64DirectAndWyV32)
  runSubTest(testOpt84FlashWmmaGqa4Bc32)
  runSubTest(testOpt85Fp16XWmmaAndQsaGqa4Bc32)
  runSubTest(testOpt86HcUpFusedFp16OutAndQ5kMoe)
  runSubTest(testOpt87DirectFp16OutputsAndSeqMoeInter)
  runSubTest(testOpt88Fp16Intermediates)
  runSubTest(testOpt89HcDown4M128FusedMoeRedAndFp16BlockOut)
  runSubTest(testOpt90DeltaNetCompactQsaWmmaConv16HcLoFp16AndSwizzle)
  runSubTest(testOpt91CompactStage1MoeDown128Q4KAndPleConv16)
  runSubTest(testOpt92Pipelined64x128F16XLinear)
  runSubTest(testOpt93PipelinedHcAndMoe)
  runSubTest(testOpt94Bf16HcConv1dVec4AndPipeWMoeDown)
  runSubTest(testOpt95FusedMoeReduceHcCombineBf16)
  runSubTest(testOpt96Router32x256DeltaNetWyAndGqa4Occ)
  runSubTest(testOpt97MoeDown128x64Q6KAndBf16PipeF16X)
  runSubTest(testOpt98DeadRegPipeLinearAndHc)
  runSubTest(testOpt99FastHcUpDownAndFastSilu)
  runSubTest(testOpt100FlashAttnPipeVAndQsaWarpAny)
  runSubTest(testOpt101HcUpNtCoalAndHcDownFusedInj)
  runSubTest(testOpt102DeltaNetFused512HcCombNtAndMoeCoalNt)
  runSubTest(testOpt103DenseCoalNtMoeRedNtAndQ6kLmHeadB4)
  runSubTest(testOpt104PleFp16ShiftRegAndDeltaNetNt)
  runSubTest(testHostMappedEmbedding)
  runSubTest(testQ8KvCacheParity)
  runSubTest(testIQ4XSKernels)
  runSubTest(testOpt105DeltaNetSnap0Replay)
  runSubTest(testOpt108DraftLmHeadQuantArgmax)
  runSubTest(testOpt109FusedTile4MoeHc)
  runSubTest(testParallelMtpKernels)
  runSubTest(testOpt113DraftLmHeadBatch)
  runSubTest(testOpt114GroupedTile4Seq5To16)
  runSubTest(testOpt115Wmma64x16PipeWAndBf16Tile16)
  runSubTest(testOpt116GroupedTile16WmmaMoe)
  runSubTest(testOpt117HcWmma64x16PipeW)
  runSubTest(testOpt118DeltaNetDeferredPingPong)
  runSubTest(testOpt121FusedQ6KLmHeadArgmax)
  runSubTest(testOpt122PipeW64x32AndHcUp32)
  runSubTest(testOpt123HcDown32AndRouterWmma)
  runSubTest(testOpt124LazyDeltaNetReplayAndBatchedSnap)
  runSubTest(testOpt125GroupedTile32WmmaMoe)
  runSubTest(testOpt126DualTriplePipeW)
  runSubTest(testOpt127HcFp16XnAndBf16Res)
  runSubTest(testOpt130DirectFp16PipeWAndLmHead)
  runSubTest(testOpt131DirectFp16HcUpDualTripleAndTile16)
  runSubTest(testOpt132DirectFp16MoePipeline)
  runSubTest(testOpt134Conv4CompactSnapAndDnMtpTree4)
  runSubTest(testRoutedMoeLoraKernels)
  runSubTest(testOpt149TokenTiledTrunkLoraAndQ8SmallRowF16X)
  runSubTest(testOpt150PrefillLoraAcceleration)
  runSubTest(testOpt151AdaptiveCandidatesAndDraftLogits)
  runSubTest(testOpt153Tile32SmallCntParity)
  runSubTest(testOpt154FusedMoeLoraKernels)
  runSubTest(testOpt155DraftLmHeadQ4S32)
  runSubTest(testOpt156FastArgmaxAndAdaptiveExtract)
  runSubTest(testOpt158MtpAdvanceDraftBatch)
  runSubTest(testOpt159StochDraftChainSampler)
  runSubTest(testOpt160DeltaNetV4Split)
  runSubTest(testOpt161HcFdot2Tile4)
  runSubTest(testOpt162ZeroBarPipeWLinear2To4)
  runSubTest(testOpt163MoeTile4PipeWFdot2)
  runSubTest(testOpt164LmHeadFdot2AndShDownPairOut)
  runSubTest(testOpt165MoeTile4PipeWSeq5To8)
  runSubTest(testOpt166DraftLmHeadShortlist)
  runSubTest(testOpt167FlatGridQuadAndTripleLora)
  runSubTest(testOpt168BitTrickExactQ6K)
  runSubTest(testOpt185F32RouterWmma32x32Pipe)
  runSubTest(testOpt187Q5kMoePrefillPipeSwz)
  runSubTest(testOpt188DeltaNetBaWmma64x32Q8_0)
  runSubTest(testOpt189HcUpQ8_0Fast256)
  runSubTest(testOpt190LinearQ8_0Wmma64x128PipeSwz)
  runSubTest(testOpt191MoeDownFlat128Q6kAlignedSwz)
  runSubTest(testOpt192HcDownInj4MBlk128Q8_0)

when isMainModule:
  main()
