## Pure-Hippo fused multi-expert MoE kernels (Qwen3.6 and Qwen4).
## Eliminates per-layer CPU-GPU syncs and reduces 40 per-expert launches/layer
## to 3 device-driven launches (TopK -> Fused Gate+Up+SiLU -> Fused Down+Reduce).
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_moe requires Nim's C++ backend. Build with `nim cpp`.".}

import
  hippo,
  ../model,
  ./[types, kernels_norm, kernels_quant]

# ---------------------------------------------------------------------------
# Top-K MoE router (softmax -> top-K -> renormalize) on GPU, zero host sync!
# Grid: (seqLen), Block: (GpuBlockSize)
# ---------------------------------------------------------------------------

proc moeTopKKernel(logitsData: ptr cfloat,
                   indicesOut: ptr int32,
                   weightsOut: ptr cfloat,
                   nExperts, topK: cint) {.hippoGlobal.} =
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sProb {.hippoShared.}: array[512, cfloat] # supports up to 512 experts
  let tok = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let logits = cast[ptr UncheckedArray[cfloat]](logitsData)
  let indices = cast[ptr UncheckedArray[int32]](indicesOut)
  let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
  let base = tok * nExperts

  # Parallel max across experts
  var localMax = -1e30'f32
  var e = cint(tid)
  while e < nExperts:
    localMax = hippoFmaxf(localMax, logits[base + e])
    e = e + GpuBlockSize.cint
  sdata[tid] = localMax
  hippoSyncthreads()
  blockReduceMaxShared(sdata, tid, GpuBlockSize)
  let maxVal = sdata[0]
  hippoSyncthreads()

  # Parallel exp + sum
  var localSum = 0.0'f32
  e = cint(tid)
  while e < nExperts:
    let ev = hippoExpf(logits[base + e] - maxVal)
    sProb[e] = ev
    localSum = localSum + ev
    e = e + GpuBlockSize.cint
  sdata[tid] = localSum
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invSum = 1.0'f32 / sdata[0]

  e = cint(tid)
  while e < nExperts:
    sProb[e] = sProb[e] * invSum
    e = e + GpuBlockSize.cint
  hippoSyncthreads()

  # Select top-K in thread 0 (K <= 16, nExperts <= 512 -> ~4 us in shared mem)
  if tid == 0:
    let outBase = tok * topK
    var topSum = 0.0'f32
    var k = 0'i32
    while k < topK:
      var bestVal = -1e30'f32
      var bestIdx = 0'i32
      var j = 0'i32
      while j < nExperts:
        let v = sProb[j]
        if v > bestVal:
          bestVal = v
          bestIdx = j
        j = j + 1'i32
      indices[outBase + k] = bestIdx
      weights[outBase + k] = bestVal
      sProb[bestIdx] = -1e30'f32
      topSum = topSum + bestVal
      k = k + 1'i32
    let invTop = 1.0'f32 / topSum
    k = 0'i32
    while k < topK:
      weights[outBase + k] = weights[outBase + k] * invTop
      k = k + 1'i32

proc gpuMoeTopK*(indicesOut, weightsOut, logits: pointer,
                 nExperts, topK, seqLen: int, stream: HippoStream) =
  ## Compute softmax + top-K expert indices and normalized weights entirely on GPU.
  let grid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var lPtr = logits; var iPtr = indicesOut; var wPtr = weightsOut
  var ne = nExperts.cint; var tk = topK.cint
  hippoLaunchKernel(moeTopKKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(lPtr, iPtr, wPtr, ne, tk))

proc moeTopKWithShGateKernel(logitsData, xData, shGateW: ptr cfloat,
                             indicesOut: ptr int32,
                             weightsOut: ptr cfloat,
                             nExperts, topK, nEmb: cint) {.hippoGlobal.} =
  ## Fused MoE softmax + parallel top-K selection + shared expert sigmoid gate scalar into slot topK.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sIdx {.hippoShared.}: array[GpuBlockSize, int32]
  var sProb {.hippoShared.}: array[512, cfloat]
  let tok = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let logits = cast[ptr UncheckedArray[cfloat]](logitsData)
  let indices = cast[ptr UncheckedArray[int32]](indicesOut)
  let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
  let base = tok * nExperts

  # Compute shared expert sigmoid gate dot product in parallel across all 256 threads.
  let xArr = cast[ptr UncheckedArray[cfloat]](xData)
  let gw = cast[ptr UncheckedArray[cfloat]](shGateW)
  let xBase = tok * nEmb
  var shDot = 0.0'f32
  let nVec = nEmb and (not 3'i32)
  var i = cint(tid) * 4'i32
  while i < nVec:
    var x0, x1, x2, x3, g0, g1, g2, g3: cfloat
    loadX4(xArr, xBase + i, x0, x1, x2, x3)
    loadX4(gw, i, g0, g1, g2, g3)
    shDot = hippoFmaf(x0, g0, hippoFmaf(x1, g1, hippoFmaf(x2, g2, hippoFmaf(x3, g3, shDot))))
    i = i + GpuBlockSize.cint * 4'i32
  var rem = nVec + cint(tid)
  while rem < nEmb:
    shDot = hippoFmaf(xArr[xBase + rem], gw[rem], shDot)
    rem = rem + GpuBlockSize.cint
  sdata[tid] = shDot
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let shScale = 1.0'f32 / (1.0'f32 + hippoExpf(-sdata[0]))
  hippoSyncthreads()

  # Parallel max across experts.
  var localMax = -1e30'f32
  var e = cint(tid)
  while e < nExperts:
    localMax = hippoFmaxf(localMax, logits[base + e])
    e = e + GpuBlockSize.cint
  sdata[tid] = localMax
  hippoSyncthreads()
  blockReduceMaxShared(sdata, tid, GpuBlockSize)
  let maxVal = sdata[0]
  hippoSyncthreads()

  # Parallel exp + sum.
  var localSum = 0.0'f32
  e = cint(tid)
  while e < nExperts:
    let ev = hippoExpf(logits[base + e] - maxVal)
    sProb[e] = ev
    localSum = localSum + ev
    e = e + GpuBlockSize.cint
  sdata[tid] = localSum
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invSum = 1.0'f32 / sdata[0]

  e = cint(tid)
  while e < nExperts:
    sProb[e] = sProb[e] * invSum
    e = e + GpuBlockSize.cint
  hippoSyncthreads()

  # Parallel block-wide argmax across all 256 threads for each of the topK picks.
  let idxBase = tok * topK
  let wBase = tok * (topK + 1'i32)
  var topSum = 0.0'f32
  var k = 0'i32
  while k < topK:
    var bestV = -1e30'f32
    var bestI = 0'i32
    e = cint(tid)
    while e < nExperts:
      let pv = sProb[e]
      if pv > bestV:
        bestV = pv
        bestI = e
      e = e + GpuBlockSize.cint
    sdata[tid] = bestV
    sIdx[tid] = bestI
    hippoSyncthreads()
    var stride = GpuBlockSize shr 1
    while stride > 0:
      if tid < stride:
        let rv = sdata[tid + stride]
        let ri = sIdx[tid + stride]
        if rv > sdata[tid] or (rv == sdata[tid] and ri < sIdx[tid]):
          sdata[tid] = rv
          sIdx[tid] = ri
      hippoSyncthreads()
      stride = stride shr 1
    if tid == 0:
      let winIdx = sIdx[0]
      let winVal = sdata[0]
      indices[idxBase + k] = winIdx
      weights[wBase + k] = winVal
      sProb[winIdx] = -1e30'f32
      topSum = topSum + winVal
    hippoSyncthreads()
    k = k + 1'i32

  if tid == 0:
    let invTop = 1.0'f32 / topSum
    k = 0'i32
    while k < topK:
      weights[wBase + k] = weights[wBase + k] * invTop
      k = k + 1'i32
    weights[wBase + topK] = shScale

proc gpuMoeTopKWithShGate*(indicesOut, weightsOut, logits, xData, shGateW: pointer,
                           nExperts, topK, nEmb, seqLen: int, stream: HippoStream) =
  ## Compute MoE top-K routing and shared expert sigmoid gate (stored at weight slot topK).
  let grid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var lPtr = logits; var xPtr = xData; var gPtr = shGateW
  var iPtr = indicesOut; var wPtr = weightsOut
  var ne = nExperts.cint; var tk = topK.cint; var emb = nEmb.cint
  hippoLaunchKernel(moeTopKWithShGateKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, ne, tk, emb))

# ---------------------------------------------------------------------------
# Fused multi-expert Gate + Up + SiLU (reads expertIndices[tok, slot] on GPU!)
# Grid: (ceil(expertFfnDim / RowsPerBlock), topK * seqLen)
# Output interBuf: [seqLen, topK, expertFfnDim]
# ---------------------------------------------------------------------------

template defineMoeGateUpKernel(procName: untyped, blockElems: static int,
                               blockBytes: static int, dotExpr: untyped) =
  proc procName(interOut, xData: ptr cfloat,
                gateExps, upExps: ptr uint8,
                indicesData: ptr int32,
                nCols, expertRows, topK: cint,
                gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
    let tid = cint(threadIdx.x)
    when HippoWarpSize >= 32:
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let laneStride = 32'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    else:
      let lane = 0'i32
      let laneStride = 1'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
      if tid >= RowsPerBlock.cint:
        return
    if row >= expertRows:
      return
    let slotTok = cint(blockIdx.y)
    let tok = slotTok div topK
    let slot = slotTok mod topK
    let eidx = cast[ptr UncheckedArray[int32]](indicesData)[tok * topK + slot]
    let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
    let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let nBlocks = nCols div blockElems.cint
    let rowBase = int64(row) * int64(nBlocks) * int64(blockBytes)
    var gAcc = dotExpr(gw, xRow, rowBase, nBlocks, lane, laneStride)
    var uAcc = dotExpr(uw, xRow, rowBase, nBlocks, lane, laneStride)
    when HippoWarpSize >= 32:
      gAcc = warpReduceSum(gAcc)
      uAcc = warpReduceSum(uAcc)
    if lane == 0'i32:
      let outIdx = (tok * topK + slot) * expertRows + row
      cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
        (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc moeGateUpSiluQ4KKernel(interOut, xData: ptr cfloat,
                            gateExps, upExps: ptr uint8,
                            indicesData: ptr int32,
                            nCols, expertRows, topK: cint,
                            gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
  ## Fused Q4_K multi-expert Gate+Up+SiLU reading xRow once for both gate and up weights.
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let laneStride = 32'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
  else:
    let lane = 0'i32
    let laneStride = 1'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
    if tid >= RowsPerBlock.cint:
      return
  if row >= expertRows:
    return
  let slotTok = cint(blockIdx.y)
  let tok = slotTok div topK
  let slot = slotTok mod topK
  let eidx = cast[ptr UncheckedArray[int32]](indicesData)[tok * topK + slot]
  let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
  let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
  let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
  let nBlocks = nCols div 256'i32
  let rowBase = int64(row) * int64(nBlocks) * 144'i64
  var gAcc = 0.0'f32
  var uAcc = 0.0'f32
  q4kDualRowDot(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    let outIdx = (tok * topK + slot) * expertRows + row
    cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
      (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

defineMoeGateUpKernel(moeGateUpSiluQ5KKernel, 256, 176, q5kRowDot)
defineMoeGateUpKernel(moeGateUpSiluQ6KKernel, 256, 210, q6kRowDot)
defineMoeGateUpKernel(moeGateUpSiluQ8_0Kernel, 32, 34, q8_0RowDot)
defineMoeGateUpKernel(moeGateUpSiluIQ4NLKernel, 32, 18, iq4nlRowDot)

template defineMoeGateUpWithShKernel(procName: untyped, blockElems: static int,
                                     blockBytes: static int, dotExpr: untyped) =
  proc procName(interOut, xData: ptr cfloat,
                gateExps, upExps, shGate, shUp: ptr uint8,
                indicesData: ptr int32,
                nCols, expertRows, topK: cint,
                gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
    ## Fused MoE + shared expert (slot == topK) Gate+Up+SiLU.
    let tid = cint(threadIdx.x)
    when HippoWarpSize >= 32:
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let laneStride = 32'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    else:
      let lane = 0'i32
      let laneStride = 1'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
      if tid >= RowsPerBlock.cint:
        return
    if row >= expertRows:
      return
    let totalSlots = topK + 1'i32
    let slotTok = cint(blockIdx.y)
    let tok = slotTok div totalSlots
    let slot = slotTok mod totalSlots
    var gw: ptr UncheckedArray[uint8]
    var uw: ptr UncheckedArray[uint8]
    if slot < topK:
      let eidx = cast[ptr UncheckedArray[int32]](indicesData)[tok * topK + slot]
      gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
      uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
    else:
      gw = cast[ptr UncheckedArray[uint8]](shGate)
      uw = cast[ptr UncheckedArray[uint8]](shUp)
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let nBlocks = nCols div blockElems.cint
    let rowBase = int64(row) * int64(nBlocks) * int64(blockBytes)
    var gAcc = dotExpr(gw, xRow, rowBase, nBlocks, lane, laneStride)
    var uAcc = dotExpr(uw, xRow, rowBase, nBlocks, lane, laneStride)
    when HippoWarpSize >= 32:
      gAcc = warpReduceSum(gAcc)
      uAcc = warpReduceSum(uAcc)
    if lane == 0'i32:
      let outIdx = (tok * totalSlots + slot) * expertRows + row
      cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
        (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc moeGateUpSiluWithShQ4KKernel(interOut, xData: ptr cfloat,
                                  gateExps, upExps, shGate, shUp: ptr uint8,
                                  indicesData: ptr int32,
                                  nCols, expertRows, topK: cint,
                                  gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
  ## Fused Q4_K MoE + shared expert (slot == topK) Gate+Up+SiLU reading xRow once.
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let laneStride = 32'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
  else:
    let lane = 0'i32
    let laneStride = 1'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
    if tid >= RowsPerBlock.cint:
      return
  if row >= expertRows:
    return
  let totalSlots = topK + 1'i32
  let slotTok = cint(blockIdx.y)
  let tok = slotTok div totalSlots
  let slot = slotTok mod totalSlots
  var gw: ptr UncheckedArray[uint8]
  var uw: ptr UncheckedArray[uint8]
  if slot < topK:
    let eidx = cast[ptr UncheckedArray[int32]](indicesData)[tok * topK + slot]
    gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
    uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
  else:
    gw = cast[ptr UncheckedArray[uint8]](shGate)
    uw = cast[ptr UncheckedArray[uint8]](shUp)
  let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
  let nBlocks = nCols div 256'i32
  let rowBase = int64(row) * int64(nBlocks) * 144'i64
  var gAcc = 0.0'f32
  var uAcc = 0.0'f32
  q4kDualRowDot(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    let outIdx = (tok * totalSlots + slot) * expertRows + row
    cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
      (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

defineMoeGateUpWithShKernel(moeGateUpSiluWithShQ5KKernel, 256, 176, q5kRowDot)

proc moeGateUpSiluWithShQ6KKernel(interOut, xData: ptr cfloat,
                                  gateExps, upExps, shGate, shUp: ptr uint8,
                                  indicesData: ptr int32,
                                  nCols, expertRows, topK: cint,
                                  gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
  ## Fused Q6_K MoE + shared expert (slot == topK) Gate+Up+SiLU reading xRow once.
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let laneStride = 32'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
  else:
    let lane = 0'i32
    let laneStride = 1'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
    if tid >= RowsPerBlock.cint:
      return
  if row >= expertRows:
    return
  let totalSlots = topK + 1'i32
  let slotTok = cint(blockIdx.y)
  let tok = slotTok div totalSlots
  let slot = slotTok mod totalSlots
  var gw: ptr UncheckedArray[uint8]
  var uw: ptr UncheckedArray[uint8]
  if slot < topK:
    let eidx = cast[ptr UncheckedArray[int32]](indicesData)[tok * topK + slot]
    gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
    uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
  else:
    gw = cast[ptr UncheckedArray[uint8]](shGate)
    uw = cast[ptr UncheckedArray[uint8]](shUp)
  let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
  let nBlocks = nCols div 256'i32
  let rowBase = int64(row) * int64(nBlocks) * 210'i64
  var gAcc = 0.0'f32
  var uAcc = 0.0'f32
  q6kDualRowDot(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    let outIdx = (tok * totalSlots + slot) * expertRows + row
    cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
      (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

defineMoeGateUpWithShKernel(moeGateUpSiluWithShQ8_0Kernel, 32, 34, q8_0RowDot)
defineMoeGateUpWithShKernel(moeGateUpSiluWithShIQ4NLKernel, 32, 18, iq4nlRowDot)

# ---------------------------------------------------------------------------
# Fused multi-expert Down projection + weighted sum across all K experts!
# Grid: (ceil(nEmb / RowsPerBlock), seqLen)
# Each warp computes one output row `row` summed across all `slot in 0..<topK`
# in registers — ZERO atomic adds, ZERO intermediate down buffers, ONE launch!
# ---------------------------------------------------------------------------

template defineMoeDownSumKernel(procName: untyped, blockElems: static int,
                                blockBytes: static int, dotExpr: untyped) =
  proc procName(dstOut, interData: ptr cfloat,
                downExps: ptr uint8,
                indicesData: ptr int32,
                weightsData: ptr cfloat,
                expertCols, outRows, topK: cint,
                downSliceBytes: int64) {.hippoGlobal.} =
    let tid = cint(threadIdx.x)
    when HippoWarpSize >= 32:
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let laneStride = 32'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    else:
      let lane = 0'i32
      let laneStride = 1'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
      if tid >= RowsPerBlock.cint:
        return
    if row >= outRows:
      return
    let tok = cint(blockIdx.y)
    let indices = cast[ptr UncheckedArray[int32]](indicesData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let downBase = cast[ptr UncheckedArray[uint8]](downExps)
    let interArr = cast[ptr UncheckedArray[cfloat]](interData)
    let nBlocks = expertCols div blockElems.cint
    let rowBase = int64(row) * int64(nBlocks) * int64(blockBytes)

    var totalAcc = 0.0'f32
    var slot = 0'i32
    while slot < topK:
      let eidx = indices[tok * topK + slot]
      let ew = weights[tok * topK + slot]
      let dw = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
      let xRow = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * topK + slot) * expertCols])
      let dot = dotExpr(dw, xRow, rowBase, nBlocks, lane, laneStride)
      totalAcc = hippoFmaf(ew, dot, totalAcc)
      slot = slot + 1'i32

    when HippoWarpSize >= 32:
      totalAcc = warpReduceSum(totalAcc)
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](dstOut)[tok * outRows + row] = totalAcc

defineMoeDownSumKernel(moeDownSumQ4KKernel, 256, 144, q4kRowDot)
defineMoeDownSumKernel(moeDownSumQ5KKernel, 256, 176, q5kRowDot)
defineMoeDownSumKernel(moeDownSumQ6KKernel, 256, 210, q6kRowDot)
defineMoeDownSumKernel(moeDownSumQ8_0Kernel, 32, 34, q8_0RowDot)
defineMoeDownSumKernel(moeDownSumIQ4NLKernel, 32, 18, iq4nlRowDot)

template defineMoeDownSumWithShKernel(procName: untyped, blockElems: static int,
                                      blockBytes: static int, dotExpr: untyped) =
  proc procName(dstOut, interData: ptr cfloat,
                downExps, shDown: ptr uint8,
                indicesData: ptr int32,
                weightsData: ptr cfloat,
                expertCols, outRows, topK: cint,
                downSliceBytes: int64) {.hippoGlobal.} =
    ## Fused MoE + shared expert (slot == topK) Down projection + weighted accumulation.
    let tid = cint(threadIdx.x)
    when HippoWarpSize >= 32:
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let laneStride = 32'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    else:
      let lane = 0'i32
      let laneStride = 1'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + tid
      if tid >= RowsPerBlock.cint:
        return
    if row >= outRows:
      return
    let tok = cint(blockIdx.y)
    let totalSlots = topK + 1'i32
    let indices = cast[ptr UncheckedArray[int32]](indicesData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let downBase = cast[ptr UncheckedArray[uint8]](downExps)
    let interArr = cast[ptr UncheckedArray[cfloat]](interData)
    let nBlocks = expertCols div blockElems.cint
    let rowBase = int64(row) * int64(nBlocks) * int64(blockBytes)

    var totalAcc = 0.0'f32
    var slot = 0'i32
    while slot < topK:
      let eidx = indices[tok * topK + slot]
      let ew = weights[tok * totalSlots + slot]
      let dw = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
      let xRow = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + slot) * expertCols])
      let dot = dotExpr(dw, xRow, rowBase, nBlocks, lane, laneStride)
      totalAcc = hippoFmaf(ew, dot, totalAcc)
      slot = slot + 1'i32

    let shW = weights[tok * totalSlots + topK]
    let shDw = cast[ptr UncheckedArray[uint8]](shDown)
    let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * expertCols])
    let shDot = dotExpr(shDw, shX, rowBase, nBlocks, lane, laneStride)
    totalAcc = hippoFmaf(shW, shDot, totalAcc)

    when HippoWarpSize >= 32:
      totalAcc = warpReduceSum(totalAcc)
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](dstOut)[tok * outRows + row] = totalAcc

defineMoeDownSumWithShKernel(moeDownSumWithShQ4KKernel, 256, 144, q4kRowDot)
defineMoeDownSumWithShKernel(moeDownSumWithShQ5KKernel, 256, 176, q5kRowDot)

proc moeDownSumWithShQ6K2RowKernel(dstOut, interData: ptr cfloat,
                                   downExps, shDown: ptr uint8,
                                   indicesData: ptr int32,
                                   weightsData: ptr cfloat,
                                   expertCols, outRows, topK: cint,
                                   downSliceBytes: int64) {.hippoGlobal.} =
  ## 2-rows-per-warp fused Q6_K MoE + shared expert Down sum, sharing interData reads across 2 rows.
  let tid = cint(threadIdx.x)
  when HippoWarpSize >= 32:
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let laneStride = 32'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
  else:
    let lane = 0'i32
    let laneStride = 1'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + tid) * 2'i32
    if tid >= RowsPerBlock.cint:
      return
  if row0 >= outRows:
    return
  let row1 = row0 + 1'i32
  let hasRow1 = row1 < outRows
  let tok = cint(blockIdx.y)
  let totalSlots = topK + 1'i32
  let indices = cast[ptr UncheckedArray[int32]](indicesData)
  let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
  let downBase = cast[ptr UncheckedArray[uint8]](downExps)
  let interArr = cast[ptr UncheckedArray[cfloat]](interData)
  let nBlocks = expertCols div 256'i32
  let rowStride = int64(nBlocks) * 210'i64
  let rowBase0 = int64(row0) * rowStride
  let rowBase1 = rowBase0 + rowStride

  var totalAcc0 = 0.0'f32
  var totalAcc1 = 0.0'f32
  var slot = 0'i32
  while slot < topK:
    let eidx = indices[tok * topK + slot]
    let ew = weights[tok * totalSlots + slot]
    let dw = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
    let xRow = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + slot) * expertCols])
    if hasRow1:
      var d0 = 0.0'f32
      var d1 = 0.0'f32
      q6kDualRowDot(dw, dw, xRow, rowBase0, rowBase1, nBlocks, lane, laneStride, d0, d1)
      totalAcc0 = hippoFmaf(ew, d0, totalAcc0)
      totalAcc1 = hippoFmaf(ew, d1, totalAcc1)
    else:
      let d0 = q6kRowDot(dw, xRow, rowBase0, nBlocks, lane, laneStride)
      totalAcc0 = hippoFmaf(ew, d0, totalAcc0)
    slot = slot + 1'i32

  let shW = weights[tok * totalSlots + topK]
  let shDw = cast[ptr UncheckedArray[uint8]](shDown)
  let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * expertCols])
  if hasRow1:
    var sd0 = 0.0'f32
    var sd1 = 0.0'f32
    q6kDualRowDot(shDw, shDw, shX, rowBase0, rowBase1, nBlocks, lane, laneStride, sd0, sd1)
    totalAcc0 = hippoFmaf(shW, sd0, totalAcc0)
    totalAcc1 = hippoFmaf(shW, sd1, totalAcc1)
  else:
    let sd0 = q6kRowDot(shDw, shX, rowBase0, nBlocks, lane, laneStride)
    totalAcc0 = hippoFmaf(shW, sd0, totalAcc0)

  when HippoWarpSize >= 32:
    totalAcc0 = warpReduceSum(totalAcc0)
    if hasRow1:
      totalAcc1 = warpReduceSum(totalAcc1)
  if lane == 0'i32:
    let dst = cast[ptr UncheckedArray[cfloat]](dstOut)
    dst[tok * outRows + row0] = totalAcc0
    if hasRow1:
      dst[tok * outRows + row1] = totalAcc1

defineMoeDownSumWithShKernel(moeDownSumWithShQ8_0Kernel, 32, 34, q8_0RowDot)
defineMoeDownSumWithShKernel(moeDownSumWithShIQ4NLKernel, 32, 18, iq4nlRowDot)

# ---------------------------------------------------------------------------
# Shared expert scalar gate: out[t, i] *= sigmoid(dot(input[t], gateWeight))
# ---------------------------------------------------------------------------

proc sharedExpertGateAddKernel(dstData, shOutData, inpData, gateW: ptr cfloat,
                               nEmb: cint) {.hippoGlobal.} =
  ## Fused dst[t, i] += shOut[t, i] * sigmoid(dot(inp[t], gateW)).
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let dst = cast[ptr UncheckedArray[cfloat]](dstData)
  let sh = cast[ptr UncheckedArray[cfloat]](shOutData)
  let inp = cast[ptr UncheckedArray[cfloat]](inpData)
  let gw = cast[ptr UncheckedArray[cfloat]](gateW)
  let base = tok * nEmb
  var dot = 0.0'f32
  var i = cint(tid)
  while i < nEmb:
    dot = hippoFmaf(inp[base + i], gw[i], dot)
    i = i + GpuBlockSize.cint
  sdata[tid] = dot
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let scale = 1.0'f32 / (1.0'f32 + hippoExpf(-sdata[0]))
  i = cint(tid)
  while i < nEmb:
    dst[base + i] = hippoFmaf(sh[base + i], scale, dst[base + i])
    i = i + GpuBlockSize.cint

proc gpuSharedExpertGateAdd*(dstData, shOutData, inpData, gateW: pointer,
                             nEmb, seqLen: int, stream: HippoStream) =
  ## Fuse shared expert sigmoid gating and accumulation into routed MoE output.
  let grid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dstData; var sPtr = shOutData; var iPtr = inpData; var gPtr = gateW
  var ne = nEmb.cint
  hippoLaunchKernel(sharedExpertGateAddKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, sPtr, iPtr, gPtr, ne))

proc sharedExpertGateKernel(outData, inpData, gateW: ptr cfloat, nEmb: cint) {.hippoGlobal.} =
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let o = cast[ptr UncheckedArray[cfloat]](outData)
  let inp = cast[ptr UncheckedArray[cfloat]](inpData)
  let gw = cast[ptr UncheckedArray[cfloat]](gateW)
  let base = tok * nEmb
  var dot = 0.0'f32
  var i = cint(tid)
  while i < nEmb:
    dot = hippoFmaf(inp[base + i], gw[i], dot)
    i = i + GpuBlockSize.cint
  sdata[tid] = dot
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let scale = 1.0'f32 / (1.0'f32 + hippoExpf(-sdata[0]))
  i = cint(tid)
  while i < nEmb:
    o[base + i] = o[base + i] * scale
    i = i + GpuBlockSize.cint

proc gpuSharedExpertGate*(outData, inpData, gateW: pointer,
                          nEmb, seqLen: int, stream: HippoStream) =
  ## Scale shared expert output by sigmoid(dot(inpData, gateW)) per token.
  let grid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var oPtr = outData; var iPtr = inpData; var gPtr = gateW; var ne = nEmb.cint
  hippoLaunchKernel(sharedExpertGateKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(oPtr, iPtr, gPtr, ne))

# ---------------------------------------------------------------------------
# Public fused MoE launch helpers
# ---------------------------------------------------------------------------

proc gpuMoeGateUpSilu*(interOut, x, indices: pointer,
                       gateExps, upExps: GpuQuantMatrix,
                       topK, seqLen: int, stream: HippoStream) =
  ## Launch one fused kernel computing silu(gate_e * x) * (up_e * x) for all topK experts.
  if gateExps.qType != upExps.qType:
    raise newException(ValueError, "MoE gate/up expert quant mismatch: " &
      $gateExps.qType & " vs " & $upExps.qType)
  let grid = newDim3(((gateExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                     (topK * seqLen).uint32)
  let blk = when HippoWarpSize >= 32: newDim3(GpuBlockSize.uint32) else: newDim3(RowsPerBlock.uint32)
  var oPtr = interOut; var xPtr = x
  var gPtr = gateExps.buf.devPtr; var uPtr = upExps.buf.devPtr
  var idxPtr = indices
  var nc = gateExps.nCols.cint; var nr = gateExps.nRows.cint; var tk = topK.cint
  var gsb = gateExps.sliceBytes.int64; var usb = upExps.sliceBytes.int64
  case gateExps.qType
  of GgmlTypeQ4K:
    hippoLaunchKernel(moeGateUpSiluQ4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ5K:
    hippoLaunchKernel(moeGateUpSiluQ5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ6K:
    hippoLaunchKernel(moeGateUpSiluQ6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ8_0:
    hippoLaunchKernel(moeGateUpSiluQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeIQ4NL:
    hippoLaunchKernel(moeGateUpSiluIQ4NLKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, nc, nr, tk, gsb, usb))
  else:
    raise newException(ValueError, "unsupported MoE gate/up quant type: " & $gateExps.qType)

proc gpuMoeDownSum*(dstOut, interBuf, indices, weights: pointer,
                    downExps: GpuQuantMatrix,
                    topK, seqLen: int, stream: HippoStream) =
  ## Launch one fused kernel computing sum_k(weight_k * down_{e_k} * inter_k) across all topK experts.
  let grid = newDim3(((downExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                     seqLen.uint32)
  let blk = when HippoWarpSize >= 32: newDim3(GpuBlockSize.uint32) else: newDim3(RowsPerBlock.uint32)
  var oPtr = dstOut; var iPtr = interBuf; var dPtr = downExps.buf.devPtr
  var idxPtr = indices; var wPtr = weights
  var nc = downExps.nCols.cint; var nr = downExps.nRows.cint; var tk = topK.cint
  var dsb = downExps.sliceBytes.int64
  case downExps.qType
  of GgmlTypeQ4K:
    hippoLaunchKernel(moeDownSumQ4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeQ5K:
    hippoLaunchKernel(moeDownSumQ5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeQ6K:
    hippoLaunchKernel(moeDownSumQ6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeQ8_0:
    hippoLaunchKernel(moeDownSumQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeIQ4NL:
    hippoLaunchKernel(moeDownSumIQ4NLKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  else:
    raise newException(ValueError, "unsupported MoE down quant type: " & $downExps.qType)

proc gpuMoeGateUpSiluWithSh*(interOut, x, indices: pointer,
                             gateExps, upExps, shGate, shUp: GpuQuantMatrix,
                             topK, seqLen: int, stream: HippoStream) =
  ## Launch one fused kernel for routed topK experts plus shared expert (slot topK) Gate+Up+SiLU.
  if gateExps.qType != upExps.qType or shGate.qType != gateExps.qType or shUp.qType != gateExps.qType:
    raise newException(ValueError, "MoE+shared gate/up quant mismatch")
  let grid = newDim3(((gateExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                     ((topK + 1) * seqLen).uint32)
  let blk = when HippoWarpSize >= 32: newDim3(GpuBlockSize.uint32) else: newDim3(RowsPerBlock.uint32)
  var oPtr = interOut; var xPtr = x
  var gPtr = gateExps.buf.devPtr; var uPtr = upExps.buf.devPtr
  var sgPtr = shGate.buf.devPtr; var suPtr = shUp.buf.devPtr
  var idxPtr = indices
  var nc = gateExps.nCols.cint; var nr = gateExps.nRows.cint; var tk = topK.cint
  var gsb = gateExps.sliceBytes.int64; var usb = upExps.sliceBytes.int64
  case gateExps.qType
  of GgmlTypeQ4K:
    hippoLaunchKernel(moeGateUpSiluWithShQ4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ5K:
    hippoLaunchKernel(moeGateUpSiluWithShQ5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ6K:
    hippoLaunchKernel(moeGateUpSiluWithShQ6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ8_0:
    hippoLaunchKernel(moeGateUpSiluWithShQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeIQ4NL:
    hippoLaunchKernel(moeGateUpSiluWithShIQ4NLKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb))
  else:
    raise newException(ValueError, "unsupported MoE+shared gate/up quant type: " & $gateExps.qType)

proc gpuMoeDownSumWithSh*(dstOut, interBuf, indices, weights: pointer,
                          downExps, shDown: GpuQuantMatrix,
                          topK, seqLen: int, stream: HippoStream) =
  ## Launch one fused kernel computing routed experts plus shared expert (slot topK) weighted down sum.
  if shDown.qType != downExps.qType:
    raise newException(ValueError, "MoE+shared down quant mismatch")
  let grid = newDim3(((downExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                     seqLen.uint32)
  let blk = when HippoWarpSize >= 32: newDim3(GpuBlockSize.uint32) else: newDim3(RowsPerBlock.uint32)
  var oPtr = dstOut; var iPtr = interBuf
  var dPtr = downExps.buf.devPtr; var sdPtr = shDown.buf.devPtr
  var idxPtr = indices; var wPtr = weights
  var nc = downExps.nCols.cint; var nr = downExps.nRows.cint; var tk = topK.cint
  var dsb = downExps.sliceBytes.int64
  case downExps.qType
  of GgmlTypeQ4K:
    hippoLaunchKernel(moeDownSumWithShQ4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeQ5K:
    hippoLaunchKernel(moeDownSumWithShQ5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeQ6K:
    let grid2 = newDim3(((downExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                        seqLen.uint32)
    hippoLaunchKernel(moeDownSumWithShQ6K2RowKernel, gridDim = grid2, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeQ8_0:
    hippoLaunchKernel(moeDownSumWithShQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeIQ4NL:
    hippoLaunchKernel(moeDownSumWithShIQ4NLKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  else:
    raise newException(ValueError, "unsupported MoE+shared down quant type: " & $downExps.qType)

# ---------------------------------------------------------------------------
# Expert-grouped MoE prefill kernels (each active expert's weights loaded ONCE
# across all tokens that selected it, instead of once per token!)
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  const MoePrefillTileT = 8

  proc moeGroupByExpertKernel(countsOut, offsetsOut, pairsOut, indicesData: ptr int32,
                              nExperts, topK, seqLen: cint) {.hippoGlobal.} =
    ## Build CSR mapping expert -> list of packed (tok << 8 | slot) pairs entirely on GPU.
    var sCount {.hippoShared.}: array[512, int32]
    var sOff {.hippoShared.}: array[512, int32]
    let tid = cint(threadIdx.x)
    let total = seqLen * topK
    let indices = cast[ptr UncheckedArray[int32]](indicesData)
    let counts = cast[ptr UncheckedArray[int32]](countsOut)
    let offsets = cast[ptr UncheckedArray[int32]](offsetsOut)
    let pairs = cast[ptr UncheckedArray[int32]](pairsOut)

    var e = tid
    while e < nExperts:
      var cnt = 0'i32
      var i = 0'i32
      while i < total:
        if indices[i] == e:
          cnt = cnt + 1'i32
        i = i + 1'i32
      sCount[e] = cnt
      counts[e] = cnt
      e = e + GpuBlockSize.cint
    hippoSyncthreads()

    if tid == 0'i32:
      var running = 0'i32
      var ex = 0'i32
      while ex < nExperts:
        sOff[ex] = running
        offsets[ex] = running
        running = running + sCount[ex]
        ex = ex + 1'i32
    hippoSyncthreads()

    e = tid
    while e < nExperts:
      var pos = sOff[e]
      var i = 0'i32
      while i < total:
        if indices[i] == e:
          let tok = i div topK
          let slot = i mod topK
          pairs[pos] = (tok shl 8'i32) or slot
          pos = pos + 1'i32
        i = i + 1'i32
      e = e + GpuBlockSize.cint

  proc moeGateUpGroupedQ4KKernel(interOut, xData: ptr cfloat,
                                 gateExps, upExps: ptr uint8,
                                 countsData, offsetsData, pairsData: ptr int32,
                                 nCols, expertRows, topK: cint,
                                 gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped Q4_K MoE Gate+Up+SiLU: loads expert e's weights once per tile of up to 8 tokens.
    let eidx = cint(blockIdx.y)
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    if cnt <= 0'i32:
      return
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    if row >= expertRows:
      return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
    let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](interOut)
    let nBlocks = nCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 144'i64
    let sub = lane shr 3'i32
    let subLane = lane and 7'i32
    let qOff = sub * 32'i32 + subLane * 4'i32
    let xOff = sub * 64'i32 + subLane * 4'i32

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      var toks {.noinit.}: array[MoePrefillTileT, int32]
      var slots {.noinit.}: array[MoePrefillTileT, int32]
      var gAcc {.noinit.}: array[MoePrefillTileT, cfloat]
      var uAcc {.noinit.}: array[MoePrefillTileT, cfloat]
      var t = 0'i32
      while t < nTok:
        let pk = pairs[baseOff + pStart + t]
        toks[t] = pk shr 8'i32
        slots[t] = pk and 0xFF'i32
        gAcc[t] = 0.0'f32
        uAcc[t] = 0.0'f32
        t = t + 1'i32

      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let blkOff = int64(blkIdx) * 144'i64
        let xb = blkIdx * 256'i32 + xOff

        let bsG = rowBase + blkOff
        let ddmG = hippoLoadU32(addr gw[bsG])
        let dAllG = hippoHalfToFloat(uint16(ddmG and 0xFFFF'u32))
        let dMinG = hippoHalfToFloat(uint16(ddmG shr 16))
        var sc0G, mn0G, sc1G, mn1G: uint32
        getScaleMinK4PairWords(sub, hippoLoadU32(addr gw[bsG + 4'i64]),
                               hippoLoadU32(addr gw[bsG + 8'i64]),
                               hippoLoadU32(addr gw[bsG + 12'i64]), sc0G, mn0G, sc1G, mn1G)
        let d0G = dAllG * cfloat(sc0G); let m0G = dMinG * cfloat(mn0G)
        let d1G = dAllG * cfloat(sc1G); let m1G = dMinG * cfloat(mn1G)
        let q4G = hippoLoadU32(addr gw[bsG + 16'i64 + int64(qOff)])
        let gw0 = hippoFmaf(d0G, cfloat(q4G and 0x0F'u32), -m0G)
        let gw1 = hippoFmaf(d0G, cfloat((q4G shr 8'u32) and 0x0F'u32), -m0G)
        let gw2 = hippoFmaf(d0G, cfloat((q4G shr 16'u32) and 0x0F'u32), -m0G)
        let gw3 = hippoFmaf(d0G, cfloat((q4G shr 24'u32) and 0x0F'u32), -m0G)
        let gw4 = hippoFmaf(d1G, cfloat((q4G shr 4'u32) and 0x0F'u32), -m1G)
        let gw5 = hippoFmaf(d1G, cfloat((q4G shr 12'u32) and 0x0F'u32), -m1G)
        let gw6 = hippoFmaf(d1G, cfloat((q4G shr 20'u32) and 0x0F'u32), -m1G)
        let gw7 = hippoFmaf(d1G, cfloat(q4G shr 28'u32), -m1G)

        let bsU = rowBase + blkOff
        let ddmU = hippoLoadU32(addr uw[bsU])
        let dAllU = hippoHalfToFloat(uint16(ddmU and 0xFFFF'u32))
        let dMinU = hippoHalfToFloat(uint16(ddmU shr 16))
        var sc0U, mn0U, sc1U, mn1U: uint32
        getScaleMinK4PairWords(sub, hippoLoadU32(addr uw[bsU + 4'i64]),
                               hippoLoadU32(addr uw[bsU + 8'i64]),
                               hippoLoadU32(addr uw[bsU + 12'i64]), sc0U, mn0U, sc1U, mn1U)
        let d0U = dAllU * cfloat(sc0U); let m0U = dMinU * cfloat(mn0U)
        let d1U = dAllU * cfloat(sc1U); let m1U = dMinU * cfloat(mn1U)
        let q4U = hippoLoadU32(addr uw[bsU + 16'i64 + int64(qOff)])
        let uw0 = hippoFmaf(d0U, cfloat(q4U and 0x0F'u32), -m0U)
        let uw1 = hippoFmaf(d0U, cfloat((q4U shr 8'u32) and 0x0F'u32), -m0U)
        let uw2 = hippoFmaf(d0U, cfloat((q4U shr 16'u32) and 0x0F'u32), -m0U)
        let uw3 = hippoFmaf(d0U, cfloat((q4U shr 24'u32) and 0x0F'u32), -m0U)
        let uw4 = hippoFmaf(d1U, cfloat((q4U shr 4'u32) and 0x0F'u32), -m1U)
        let uw5 = hippoFmaf(d1U, cfloat((q4U shr 12'u32) and 0x0F'u32), -m1U)
        let uw6 = hippoFmaf(d1U, cfloat((q4U shr 20'u32) and 0x0F'u32), -m1U)
        let uw7 = hippoFmaf(d1U, cfloat(q4U shr 28'u32), -m1U)

        t = 0'i32
        while t < nTok:
          let tb = toks[t] * nCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(x, tb, x0, x1, x2, x3)
          loadX4(x, tb + 32'i32, x4, x5, x6, x7)
          gAcc[t] = hippoFmaf(gw0, x0, hippoFmaf(gw1, x1, hippoFmaf(gw2, x2, hippoFmaf(gw3, x3,
                    hippoFmaf(gw4, x4, hippoFmaf(gw5, x5, hippoFmaf(gw6, x6, hippoFmaf(gw7, x7, gAcc[t]))))))))
          uAcc[t] = hippoFmaf(uw0, x0, hippoFmaf(uw1, x1, hippoFmaf(uw2, x2, hippoFmaf(uw3, x3,
                    hippoFmaf(uw4, x4, hippoFmaf(uw5, x5, hippoFmaf(uw6, x6, hippoFmaf(uw7, x7, uAcc[t]))))))))
          t = t + 1'i32
        blkIdx = blkIdx + 1'i32

      t = 0'i32
      while t < nTok:
        let g = warpReduceSum(gAcc[t])
        let u = warpReduceSum(uAcc[t])
        if lane == 0'i32:
          dst[(toks[t] * topK + slots[t]) * expertRows + row] =
            (g / (1.0'f32 + hippoExpf(-g))) * u
        t = t + 1'i32
      pStart = pStart + MoePrefillTileT.cint

  proc moeDownGroupedQ6KKernel(dstOut, interData: ptr cfloat,
                               downExps: ptr uint8,
                               weightsData: ptr cfloat,
                               countsData, offsetsData, pairsData: ptr int32,
                               expertCols, outRows, topK: cint,
                               downSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped Q6_K MoE Down+Reduce: loads expert e's weights once per tile of up to 8 tokens.
    let eidx = cint(blockIdx.y)
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    if cnt <= 0'i32:
      return
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    if row >= outRows:
      return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
    let interArr = cast[ptr UncheckedArray[cfloat]](interData)
    let dst = cast[ptr UncheckedArray[float32]](dstOut)
    let nBlocks = expertCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 210'i64
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let nPairs = nBlocks and (not 1'i32)

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      var toks {.noinit.}: array[MoePrefillTileT, int32]
      var slots {.noinit.}: array[MoePrefillTileT, int32]
      var acc {.noinit.}: array[MoePrefillTileT, cfloat]
      var t = 0'i32
      while t < nTok:
        let pk = pairs[baseOff + pStart + t]
        toks[t] = pk shr 8'i32
        slots[t] = pk and 0xFF'i32
        acc[t] = 0.0'f32
        t = t + 1'i32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        let ql0w = hippoLoadU32(addr dw[bs + int64(half * 64'i32 + lOff)])
        let ql1w = hippoLoadU32(addr dw[bs + int64(half * 64'i32 + 32'i32 + lOff)])
        let qhw = hippoLoadU32(addr dw[bs + 128'i64 + int64(half * 32'i32 + lOff)])
        let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
        let dScale = hippoHalfToFloat(uint16(dw[bs + 208]) or (uint16(dw[bs + 209]) shl 8))
        let s0 = dScale * cfloat(cast[int8](dw[scBase]))
        let s1 = dScale * cfloat(cast[int8](dw[scBase + 2]))
        let s2 = dScale * cfloat(cast[int8](dw[scBase + 4]))
        let s3 = dScale * cfloat(cast[int8](dw[scBase + 6]))
        var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
        template decQ6M(shExpr: uint32, o0, o1, o2, o3: var cfloat) =
          let a0 = (ql0w shr shExpr) and 0xFF'u32
          let a1 = (ql1w shr shExpr) and 0xFF'u32
          let ah = (qhw shr shExpr) and 0xFF'u32
          o0 = s0 * cfloat(cint((a0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
          o1 = s1 * cfloat(cint((a1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o2 = s2 * cfloat(cint((a0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o3 = s3 * cfloat(cint((a1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
        decQ6M(0'u32, w0, w4, w8, w12)
        decQ6M(8'u32, w1, w5, w9, w13)
        decQ6M(16'u32, w2, w6, w10, w14)
        decQ6M(24'u32, w3, w7, w11, w15)

        t = 0'i32
        while t < nTok:
          let tb = (toks[t] * topK + slots[t]) * expertCols + xb
          var x0, x1, x2, x3: cfloat
          var tmp = acc[t]
          loadX4(interArr, tb, x0, x1, x2, x3)
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          loadX4(interArr, tb + 32'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
          loadX4(interArr, tb + 64'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
          loadX4(interArr, tb + 96'i32, x0, x1, x2, x3)
          acc[t] = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
          t = t + 1'i32
        blkIdx = blkIdx + 2'i32

      t = 0'i32
      while t < nTok:
        let s = warpReduceSum(acc[t])
        if lane == 0'i32:
          let ew = weights[toks[t] * topK + slots[t]]
          discard hippoAtomicAdd(addr dst[toks[t] * outRows + row], float32(ew * s))
        t = t + 1'i32
      pStart = pStart + MoePrefillTileT.cint

proc gpuMoePrefillGrouped*(dstOut, interBuf, x, indices, weights: pointer,
                           countsBuf, offsetsBuf, pairsBuf: pointer,
                           gateExps, upExps, downExps: GpuQuantMatrix,
                           nExperts, topK, seqLen: int, stream: HippoStream): bool =
  ## Run expert-grouped MoE prefill (Q4_K gate/up + Q6_K down); returns false if unsupported quant.
  when HippoWarpSize >= 32:
    if gateExps.qType != GgmlTypeQ4K or upExps.qType != GgmlTypeQ4K or
       downExps.qType != GgmlTypeQ6K or nExperts > 512 or ((downExps.nCols div 256) and 1) != 0:
      return false
    var cPtr = countsBuf; var oPtr = offsetsBuf; var pPtr = pairsBuf; var iPtr = indices
    var ne = nExperts.cint; var tk = topK.cint; var sl = seqLen.cint
    hippoLaunchKernel(moeGroupByExpertKernel, gridDim = newDim3(1),
                      blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                      args = hippoArgs(cPtr, oPtr, pPtr, iPtr, ne, tk, sl))

    let guGrid = newDim3(((gateExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                         nExperts.uint32)
    let blk = newDim3(GpuBlockSize.uint32)
    var interPtr = interBuf; var xPtr = x
    var gPtr = gateExps.buf.devPtr; var uPtr = upExps.buf.devPtr
    var nc = gateExps.nCols.cint; var nr = gateExps.nRows.cint
    var gsb = gateExps.sliceBytes.int64; var usb = upExps.sliceBytes.int64
    hippoLaunchKernel(moeGateUpGroupedQ4KKernel, gridDim = guGrid, blockDim = blk, stream = stream,
                      args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, pPtr,
                                       nc, nr, tk, gsb, usb))

    hippoMemsetAsync(dstOut, 0, seqLen * downExps.nRows * sizeof(float32), stream)
    let dnGrid = newDim3(((downExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                         nExperts.uint32)
    var dOutPtr = dstOut; var dPtr = downExps.buf.devPtr; var wPtr = weights
    var dnc = downExps.nCols.cint; var dnr = downExps.nRows.cint
    var dsb = downExps.sliceBytes.int64
    hippoLaunchKernel(moeDownGroupedQ6KKernel, gridDim = dnGrid, blockDim = blk, stream = stream,
                      args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, pPtr,
                                       dnc, dnr, tk, dsb))
    return true
  else:
    discard dstOut; discard interBuf; discard x; discard indices; discard weights
    discard countsBuf; discard offsetsBuf; discard pairsBuf
    discard gateExps; discard upExps; discard downExps
    discard nExperts; discard topK; discard seqLen; discard stream
    false
