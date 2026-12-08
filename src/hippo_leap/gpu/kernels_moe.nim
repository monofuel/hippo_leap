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
  ## Fused MoE softmax + top-K selection + shared expert sigmoid gate scalar into slot topK.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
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
  var i = cint(tid)
  while i < nEmb:
    shDot = hippoFmaf(xArr[xBase + i], gw[i], shDot)
    i = i + GpuBlockSize.cint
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

  if tid == 0:
    let idxBase = tok * topK
    let wBase = tok * (topK + 1'i32)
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
      indices[idxBase + k] = bestIdx
      weights[wBase + k] = bestVal
      sProb[bestIdx] = -1e30'f32
      topSum = topSum + bestVal
      k = k + 1'i32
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
defineMoeGateUpWithShKernel(moeGateUpSiluWithShQ6KKernel, 256, 210, q6kRowDot)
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
defineMoeDownSumWithShKernel(moeDownSumWithShQ6KKernel, 256, 210, q6kRowDot)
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
    hippoLaunchKernel(moeDownSumWithShQ6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeQ8_0:
    hippoLaunchKernel(moeDownSumWithShQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  of GgmlTypeIQ4NL:
    hippoLaunchKernel(moeDownSumWithShIQ4NLKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  else:
    raise newException(ValueError, "unsupported MoE+shared down quant type: " & $downExps.qType)
