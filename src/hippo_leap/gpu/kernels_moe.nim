## Pure-Hippo fused multi-expert MoE kernels (Qwen3.6 and Qwen4).
## Eliminates per-layer CPU-GPU syncs and reduces 40 per-expert launches/layer
## to 3 device-driven launches (TopK -> Fused Gate+Up+SiLU -> Fused Down+Reduce).
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_moe requires Nim's C++ backend. Build with `nim cpp`.".}

import hippo except hippoLoadU32, hippoLoadU64, hippoLoadF32x4
import
  ../model,
  ./[types, stage_profile, kernels_norm, kernels_quant, kernels_lora]

# ---------------------------------------------------------------------------
# Top-K MoE router (softmax -> top-K -> renormalize) on GPU, zero host sync!
# Grid: (seqLen), Block: (GpuBlockSize)
# ---------------------------------------------------------------------------

proc moeTopKKernel(logitsData: ptr cfloat,
                   indicesOut: ptr int32,
                   weightsOut: ptr cfloat,
                   nExperts, topK: cint) {.hippoGlobal.} =
  ## Parallel 256-thread MoE softmax + top-K expert selection with exact tie-breaking.
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sIdx {.hippoShared.}: array[GpuBlockSize, int32]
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

  # Parallel 256-thread top-K selection (exact lowest-index tie-breaking)
  let outBase = tok * topK
  var topSum = 0.0'f32
  var k = 0'i32
  while k < topK:
    var bestVal = -1e30'f32
    var bestIdx = -1'i32
    e = cint(tid)
    while e < nExperts:
      let v = sProb[e]
      if v > bestVal:
        bestVal = v
        bestIdx = e
      e = e + GpuBlockSize.cint
    sdata[tid] = bestVal
    sIdx[tid] = bestIdx
    hippoSyncthreads()

    var stride = GpuBlockSize shr 1
    while stride > 0:
      if tid < stride:
        let ov = sdata[tid + stride]
        let oi = sIdx[tid + stride]
        if ov > sdata[tid] or (ov == sdata[tid] and oi >= 0'i32 and (sIdx[tid] < 0'i32 or oi < sIdx[tid])):
          sdata[tid] = ov
          sIdx[tid] = oi
      hippoSyncthreads()
      stride = stride shr 1

    if tid == 0:
      let win = sIdx[0]
      let winVal = sdata[0]
      indices[outBase + k] = win
      weights[outBase + k] = winVal
      sProb[win] = -1e30'f32
      topSum = topSum + winVal
    hippoSyncthreads()
    k = k + 1'i32

  if tid == 0:
    let invTop = 1.0'f32 / topSum
    k = 0'i32
    while k < topK:
      weights[outBase + k] = weights[outBase + k] * invTop
      k = k + 1'i32

when HippoWarpSize >= 32:
  template moeTopKWarp256FromVals(v0, v1, v2, v3, v4, v5, v6, v7: var cfloat,
                                  indices, weights: untyped,
                                  idxBaseExpr, wBaseExpr, topKExpr, laneExpr: cint,
                                  hasShGate: static bool, shScaleExpr: cfloat) =
    ## Zero-barrier, zero-LDS 1-warp VGPR top-K selection + exact softmax renormalization from loaded v0..v7.
    let e0 = laneExpr
    let e1 = laneExpr + 32'i32
    let e2 = laneExpr + 64'i32
    let e3 = laneExpr + 96'i32
    let e4 = laneExpr + 128'i32
    let e5 = laneExpr + 160'i32
    let e6 = laneExpr + 192'i32
    let e7 = laneExpr + 224'i32
    var myPickI = 0'i32
    var myPickV = -1e30'f32
    var topMax = -1e30'f32
    var k = 0'i32
    while k < topKExpr:
      var bv = v0; var bi = e0
      if v1 > bv: bv = v1; bi = e1
      if v2 > bv: bv = v2; bi = e2
      if v3 > bv: bv = v3; bi = e3
      if v4 > bv: bv = v4; bi = e4
      if v5 > bv: bv = v5; bi = e5
      if v6 > bv: bv = v6; bi = e6
      if v7 > bv: bv = v7; bi = e7
      var delta = 16
      while delta > 0:
        let ov = hippoShflDown(bv, delta, 32)
        let oi = int32(hippoShflDown(cint(bi), delta, 32))
        if ov > bv or (ov == bv and oi < bi):
          bv = ov
          bi = oi
        delta = delta shr 1
      let winV = hippoShfl(bv, 0)
      let winI = int32(hippoShfl(cint(bi), 0))
      if k == 0'i32:
        topMax = winV
      if laneExpr == k:
        myPickI = winI
        myPickV = winV
      if (winI and 31'i32) == laneExpr:
        let grp = winI shr 5'i32
        if grp == 0'i32: v0 = -1e30'f32
        elif grp == 1'i32: v1 = -1e30'f32
        elif grp == 2'i32: v2 = -1e30'f32
        elif grp == 3'i32: v3 = -1e30'f32
        elif grp == 4'i32: v4 = -1e30'f32
        elif grp == 5'i32: v5 = -1e30'f32
        elif grp == 6'i32: v6 = -1e30'f32
        else: v7 = -1e30'f32
      k = k + 1'i32

    let myExp = if laneExpr < topKExpr: hippoExpf(myPickV - topMax) else: 0.0'f32
    let topSum = hippoShfl(warpReduceSum(myExp), 0)
    let invTop = if topSum > 0.0'f32: 1.0'f32 / topSum else: 1.0'f32
    if laneExpr < topKExpr:
      indices[idxBaseExpr + laneExpr] = myPickI
      weights[wBaseExpr + laneExpr] = myExp * invTop
    when hasShGate:
      if laneExpr == 0'i32:
        weights[wBaseExpr + topKExpr] = shScaleExpr

  template moeTopKWarp256Body(logits, indices, weights: untyped,
                              baseExpr, idxBaseExpr, wBaseExpr, nExpertsExpr, topKExpr, laneExpr: cint,
                              hasShGate: static bool, shScaleExpr: cfloat) =
    ## Zero-barrier, zero-LDS 1-warp VGPR top-K selection + exact softmax renormalization (nExperts <= 256).
    var v0 = if laneExpr < nExpertsExpr: logits[baseExpr + laneExpr] else: -1e30'f32
    var v1 = if laneExpr + 32'i32 < nExpertsExpr: logits[baseExpr + laneExpr + 32'i32] else: -1e30'f32
    var v2 = if laneExpr + 64'i32 < nExpertsExpr: logits[baseExpr + laneExpr + 64'i32] else: -1e30'f32
    var v3 = if laneExpr + 96'i32 < nExpertsExpr: logits[baseExpr + laneExpr + 96'i32] else: -1e30'f32
    var v4 = if laneExpr + 128'i32 < nExpertsExpr: logits[baseExpr + laneExpr + 128'i32] else: -1e30'f32
    var v5 = if laneExpr + 160'i32 < nExpertsExpr: logits[baseExpr + laneExpr + 160'i32] else: -1e30'f32
    var v6 = if laneExpr + 192'i32 < nExpertsExpr: logits[baseExpr + laneExpr + 192'i32] else: -1e30'f32
    var v7 = if laneExpr + 224'i32 < nExpertsExpr: logits[baseExpr + laneExpr + 224'i32] else: -1e30'f32
    moeTopKWarp256FromVals(v0, v1, v2, v3, v4, v5, v6, v7, indices, weights,
                           idxBaseExpr, wBaseExpr, topKExpr, laneExpr, hasShGate, shScaleExpr)

  proc moeTopKWarp256Kernel(logitsData: ptr cfloat,
                            indicesOut: ptr int32,
                            weightsOut: ptr cfloat,
                            nExperts, topK: cint) {.hippoGlobal.} =
    ## Zero-barrier 1-warp VGPR MoE top-K selection + softmax renormalization (nExperts <= 256, topK <= 32).
    let tok = cint(blockIdx.x)
    let lane = cint(threadIdx.x)
    let logits = cast[ptr UncheckedArray[cfloat]](logitsData)
    let indices = cast[ptr UncheckedArray[int32]](indicesOut)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
    moeTopKWarp256Body(logits, indices, weights,
                       tok * nExperts, tok * topK, tok * topK,
                       nExperts, topK, lane, hasShGate = false, 0.0'f32)

  proc moeTopKWithShGateWarp256Kernel(logitsData, xData, shGateW: ptr cfloat,
                                      indicesOut: ptr int32,
                                      weightsOut: ptr cfloat,
                                      nExperts, topK, nEmb: cint) {.hippoGlobal.} =
    ## Zero-barrier 1-warp VGPR MoE top-K + shared expert sigmoid gate (nExperts <= 256, topK <= 32).
    let tok = cint(blockIdx.x)
    let lane = cint(threadIdx.x)
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    let gw = cast[ptr UncheckedArray[cfloat]](shGateW)
    let xBase = tok * nEmb
    var shDot = 0.0'f32
    let nVec = nEmb and (not 3'i32)
    var i = lane * 4'i32
    while i < nVec:
      var x0, x1, x2, x3, g0, g1, g2, g3: cfloat
      loadX4(xArr, xBase + i, x0, x1, x2, x3)
      loadX4(gw, i, g0, g1, g2, g3)
      shDot = hippoFmaf(x0, g0, hippoFmaf(x1, g1, hippoFmaf(x2, g2, hippoFmaf(x3, g3, shDot))))
      i = i + 128'i32
    var rem = nVec + lane
    while rem < nEmb:
      shDot = hippoFmaf(xArr[xBase + rem], gw[rem], shDot)
      rem = rem + 32'i32
    let shSum = hippoShfl(warpReduceSum(shDot), 0)
    let shScale = 1.0'f32 / (1.0'f32 + hippoExpf(-shSum))

    let logits = cast[ptr UncheckedArray[cfloat]](logitsData)
    let indices = cast[ptr UncheckedArray[int32]](indicesOut)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
    moeTopKWarp256Body(logits, indices, weights,
                       tok * nExperts, tok * topK, tok * (topK + 1'i32),
                       nExperts, topK, lane, hasShGate = true, shScale)

proc gpuMoeTopK*(indicesOut, weightsOut, logits: pointer,
                 nExperts, topK, seqLen: int, stream: HippoStream) =
  ## Compute softmax + top-K expert indices and normalized weights entirely on GPU.
  let grid = newDim3(seqLen.uint32)
  var lPtr = logits; var iPtr = indicesOut; var wPtr = weightsOut
  var ne = nExperts.cint; var tk = topK.cint
  when HippoWarpSize >= 32:
    if nExperts <= 256 and topK <= 32:
      hippoLaunchKernel(moeTopKWarp256Kernel, gridDim = grid, blockDim = newDim3(32'u32),
                        stream = stream, args = hippoArgs(lPtr, iPtr, wPtr, ne, tk))
      return
  let blk = newDim3(GpuBlockSize.uint32)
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
  var lPtr = logits; var xPtr = xData; var gPtr = shGateW
  var iPtr = indicesOut; var wPtr = weightsOut
  var ne = nExperts.cint; var tk = topK.cint; var emb = nEmb.cint
  when HippoWarpSize >= 32:
    if nExperts <= 256 and topK <= 32:
      hippoLaunchKernel(moeTopKWithShGateWarp256Kernel, gridDim = grid, blockDim = newDim3(32'u32),
                        stream = stream, args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, ne, tk, emb))
      return
  let blk = newDim3(GpuBlockSize.uint32)
  hippoLaunchKernel(moeTopKWithShGateKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, ne, tk, emb))

when HippoWarpSize >= 32:
  proc moeRouterTopKWithShGateF32Kernel(
    indicesOut: ptr int32, weightsOut, logitsBuf, xData, routerW, shGateW: ptr cfloat,
    doneCounters: ptr int32, nExperts, topK, nEmb: cint
  ) {.hippoGlobal.} =
    ## Single-launch F32 MoE router + shared-expert sigmoid gate + top-K via atomic last-block completion.
    var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    var sIsLast {.hippoShared.}: cint
    let row = cint(blockIdx.x)
    let tok = cint(blockIdx.y)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let xArr = cast[ptr UncheckedArray[cfloat]](xData)
    let xBase = tok * nEmb
    let nVec = nEmb and (not 3'i32)
    let wPtr = if row < nExperts:
                 cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](routerW)[int64(row) * int64(nEmb)])
               else:
                 cast[ptr UncheckedArray[cfloat]](shGateW)
    var acc = 0.0'f32
    var c = tid * 4'i32
    while c < nVec:
      var x0, x1, x2, x3, a0, a1, a2, a3: cfloat
      loadX4(xArr, xBase + c, x0, x1, x2, x3)
      loadX4(wPtr, c, a0, a1, a2, a3)
      acc = hippoFmaf(a0, x0, hippoFmaf(a1, x1, hippoFmaf(a2, x2, hippoFmaf(a3, x3, acc))))
      c = c + GpuBlockSize.cint * 4'i32
    var sc = nVec + tid
    while sc < nEmb:
      acc = hippoFmaf(wPtr[sc], xArr[xBase + sc], acc)
      sc = sc + GpuBlockSize.cint
    let ws = warpReduceSum(acc)
    if lane == 0'i32:
      sWarp[warpId] = ws
    hippoSyncthreads()
    if tid == 0'i32:
      let s = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) +
              (sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7])
      if row < nExperts:
        cast[ptr UncheckedArray[cfloat]](logitsBuf)[tok * nExperts + row] = s
      else:
        cast[ptr UncheckedArray[cfloat]](weightsOut)[tok * (topK + 1'i32) + topK] =
          1.0'f32 / (1.0'f32 + hippoExpf(-s))
      hippoThreadfence()
      let ctrs = cast[ptr UncheckedArray[int32]](doneCounters)
      let prev = hippoAtomicAdd(addr ctrs[tok], 1'i32)
      if prev == nExperts:
        discard hippoAtomicAdd(addr ctrs[tok], -(nExperts + 1'i32))
        sIsLast = 1'i32
      else:
        sIsLast = 0'i32
    hippoSyncthreads()
    if sIsLast != 0'i32 and warpId == 0'i32:
      # Use GL2-coherent zero-add atomics so the last block bypasses stale GL0 cache lines on RDNA3.
      let logitsI = cast[ptr UncheckedArray[int32]](logitsBuf)
      let logBase = tok * nExperts
      var v0 = if lane < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane], 0'i32)) else: -1e30'f32
      var v1 = if lane + 32'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 32'i32], 0'i32)) else: -1e30'f32
      var v2 = if lane + 64'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 64'i32], 0'i32)) else: -1e30'f32
      var v3 = if lane + 96'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 96'i32], 0'i32)) else: -1e30'f32
      var v4 = if lane + 128'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 128'i32], 0'i32)) else: -1e30'f32
      var v5 = if lane + 160'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 160'i32], 0'i32)) else: -1e30'f32
      var v6 = if lane + 192'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 192'i32], 0'i32)) else: -1e30'f32
      var v7 = if lane + 224'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 224'i32], 0'i32)) else: -1e30'f32
      let indices = cast[ptr UncheckedArray[int32]](indicesOut)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
      moeTopKWarp256FromVals(v0, v1, v2, v3, v4, v5, v6, v7, indices, weights,
                             tok * topK, tok * (topK + 1'i32), topK, lane,
                             hasShGate = false, 0.0'f32)

  template defineMoeRouterTopKWithShGateF32Tile4Kernel(kName: untyped, xF16: static bool) =
    proc kName(
      indicesOut: ptr int32, weightsOut, logitsBuf, xData, routerW, shGateW: ptr cfloat,
      doneCounters, grpMeta: ptr int32, nExperts, topK, nEmb, nTok: cint
    ) {.hippoGlobal.} =
      ## Single-launch Tile4 F32 MoE router + shared gate + parallel-warp top-K + optional expert grouping (<= 4 tokens, F32 or FP16 x).
      var sWarp {.hippoShared.}: array[4 * GpuWarpsPerBlock, cfloat]
      var sIsLast {.hippoShared.}: cint
      var sHas {.hippoShared.}: array[256, uint32]
      var sWarpCnt {.hippoShared.}: array[GpuWarpsPerBlock, int32]
      let row = cint(blockIdx.x)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      when xF16:
        let xArr16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let xArr = cast[ptr UncheckedArray[cfloat]](xData)
      let nVec = nEmb and (not 3'i32)
      let t1 = if nTok > 1'i32: nEmb else: 0'i32
      let t2 = if nTok > 2'i32: 2'i32 * nEmb else: 0'i32
      let t3 = if nTok > 3'i32: 3'i32 * nEmb else: 0'i32
      let wPtr = if row < nExperts:
                   cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](routerW)[int64(row) * int64(nEmb)])
                 else:
                   cast[ptr UncheckedArray[cfloat]](shGateW)
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      template loadRouterX4(idx: cint, x0, x1, x2, x3: var cfloat) =
        when xF16:
          let pk = cast[ptr uint64](addr xArr16[idx])[]
          x0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
          x1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
          x2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
          x3 = hippoHalfToFloat(uint16(pk shr 48'u64))
        else:
          loadX4(xArr, idx, x0, x1, x2, x3)
      var c = tid * 4'i32
      while c < nVec:
        var w0, w1, w2, w3, x0, x1, x2, x3: cfloat
        loadX4(wPtr, c, w0, w1, w2, w3)
        loadRouterX4(c, x0, x1, x2, x3)
        a0 = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, a0))))
        if nTok > 1'i32:
          loadRouterX4(t1 + c, x0, x1, x2, x3)
          a1 = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, a1))))
        if nTok > 2'i32:
          loadRouterX4(t2 + c, x0, x1, x2, x3)
          a2 = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, a2))))
        if nTok > 3'i32:
          loadRouterX4(t3 + c, x0, x1, x2, x3)
          a3 = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, a3))))
        c = c + GpuBlockSize.cint * 4'i32
      var sc = nVec + tid
      while sc < nEmb:
        let wv = wPtr[sc]
        template rX(idx: cint): cfloat =
          when xF16: hippoHalfToFloat(xArr16[idx])
          else: xArr[idx]
        a0 = hippoFmaf(wv, rX(sc), a0)
        if nTok > 1'i32: a1 = hippoFmaf(wv, rX(t1 + sc), a1)
        if nTok > 2'i32: a2 = hippoFmaf(wv, rX(t2 + sc), a2)
        if nTok > 3'i32: a3 = hippoFmaf(wv, rX(t3 + sc), a3)
        sc = sc + GpuBlockSize.cint
      let r0 = warpReduceSum(a0)
      let r1 = if nTok > 1'i32: warpReduceSum(a1) else: 0.0'f32
      let r2 = if nTok > 2'i32: warpReduceSum(a2) else: 0.0'f32
      let r3 = if nTok > 3'i32: warpReduceSum(a3) else: 0.0'f32
      if lane == 0'i32:
        sWarp[0 * GpuWarpsPerBlock + warpId] = r0
        sWarp[1 * GpuWarpsPerBlock + warpId] = r1
        sWarp[2 * GpuWarpsPerBlock + warpId] = r2
        sWarp[3 * GpuWarpsPerBlock + warpId] = r3
      hippoSyncthreads()
      if tid == 0'i32:
        # Thread 0 stores all <= 4 tokens before threadfence so every store is ordered before the atomic.
        let logits = cast[ptr UncheckedArray[cfloat]](logitsBuf)
        let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
        var tt = 0'i32
        while tt < nTok:
          let b = tt * GpuWarpsPerBlock.cint
          let s = (sWarp[b + 0] + sWarp[b + 1] + sWarp[b + 2] + sWarp[b + 3]) +
                  (sWarp[b + 4] + sWarp[b + 5] + sWarp[b + 6] + sWarp[b + 7])
          if row < nExperts:
            logits[tt * nExperts + row] = s
          else:
            weights[tt * (topK + 1'i32) + topK] = 1.0'f32 / (1.0'f32 + hippoExpf(-s))
          tt = tt + 1'i32
        hippoThreadfence()
        let ctrs = cast[ptr UncheckedArray[int32]](doneCounters)
        let prev = hippoAtomicAdd(addr ctrs[0], 1'i32)
        if prev == nExperts:
          discard hippoAtomicAdd(addr ctrs[0], -(nExperts + 1'i32))
          sIsLast = 1'i32
        else:
          sIsLast = 0'i32
      hippoSyncthreads()
      if sIsLast != 0'i32:
        if warpId < nTok:
          let tok = warpId
          let logitsI = cast[ptr UncheckedArray[int32]](logitsBuf)
          let logBase = tok * nExperts
          var v0 = if lane < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane], 0'i32)) else: -1e30'f32
          var v1 = if lane + 32'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 32'i32], 0'i32)) else: -1e30'f32
          var v2 = if lane + 64'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 64'i32], 0'i32)) else: -1e30'f32
          var v3 = if lane + 96'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 96'i32], 0'i32)) else: -1e30'f32
          var v4 = if lane + 128'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 128'i32], 0'i32)) else: -1e30'f32
          var v5 = if lane + 160'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 160'i32], 0'i32)) else: -1e30'f32
          var v6 = if lane + 192'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 192'i32], 0'i32)) else: -1e30'f32
          var v7 = if lane + 224'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 224'i32], 0'i32)) else: -1e30'f32
          let indices = cast[ptr UncheckedArray[int32]](indicesOut)
          let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
          moeTopKWarp256FromVals(v0, v1, v2, v3, v4, v5, v6, v7, indices, weights,
                                 tok * topK, tok * (topK + 1'i32), topK, lane,
                                 hasShGate = false, 0.0'f32)
        if grpMeta != nil and nTok >= 2'i32 and nTok <= 4'i32 and nTok * topK <= 64'i32 and topK <= 32'i32:
          # O(1) parallel 256-thread expert grouping: warp 0 marks per-token bytes in sHas[256],
          # then all 256 threads compact active experts via 8-warp prefix sum (~30 cycles total!).
          sHas[tid] = 0'u32
          hippoSyncthreads()
          if tid < topK:
            let indices = cast[ptr UncheckedArray[int32]](indicesOut)
            var tt = 0'i32
            while tt < nTok:
              let e = indices[tt * topK + tid]
              let shift = uint32(tt * 8'i32)
              sHas[e] = sHas[e] or (uint32(tid + 1'i32) shl shift)
              tt = tt + 1'i32
          hippoSyncthreads()
          let mask = if tid < nExperts: sHas[tid] else: 0'u32
          let isAct = if mask != 0'u32: 1'i32 else: 0'i32
          # Inclusive scan within 32-lane warp using hippoShfl.
          var scan = isAct
          let p1 = hippoShfl(scan, if lane >= 1'i32: lane - 1'i32 else: 0'i32); if lane >= 1'i32: scan = scan + p1
          let p2 = hippoShfl(scan, if lane >= 2'i32: lane - 2'i32 else: 0'i32); if lane >= 2'i32: scan = scan + p2
          let p4 = hippoShfl(scan, if lane >= 4'i32: lane - 4'i32 else: 0'i32); if lane >= 4'i32: scan = scan + p4
          let p8 = hippoShfl(scan, if lane >= 8'i32: lane - 8'i32 else: 0'i32); if lane >= 8'i32: scan = scan + p8
          let p16 = hippoShfl(scan, if lane >= 16'i32: lane - 16'i32 else: 0'i32); if lane >= 16'i32: scan = scan + p16
          if lane == 31'i32:
            sWarpCnt[warpId] = scan
          hippoSyncthreads()
          let meta = cast[ptr UncheckedArray[int32]](grpMeta)
          if tid == 0'i32:
            # Group 0 is always the shared expert spanning all nTok tokens.
            meta[1] = -1'i32
            meta[2] = nTok
            var tt = 0'i32
            while tt < nTok:
              meta[3'i32 + tt] = (tt shl 8'i32) or topK
              tt = tt + 1'i32
            let totalAct = ((sWarpCnt[0] + sWarpCnt[1]) + (sWarpCnt[2] + sWarpCnt[3])) +
                           ((sWarpCnt[4] + sWarpCnt[5]) + (sWarpCnt[6] + sWarpCnt[7]))
            meta[0] = 1'i32 + totalAct
          if isAct != 0'i32:
            var wOff = 0'i32
            var wi = 0'i32
            while wi < warpId:
              wOff = wOff + sWarpCnt[wi]
              wi = wi + 1'i32
            let g = 1'i32 + wOff + (scan - 1'i32)
            let mBase = 1'i32 + g * 6'i32
            meta[mBase] = tid
            var c = 0'i32
            let b0 = mask and 0xFF'u32
            if b0 != 0'u32:
              meta[mBase + 2'i32 + c] = int32(b0 - 1'u32)
              c = c + 1'i32
            let b1 = (mask shr 8'u32) and 0xFF'u32
            if b1 != 0'u32:
              meta[mBase + 2'i32 + c] = (1'i32 shl 8'i32) or int32(b1 - 1'u32)
              c = c + 1'i32
            let b2 = (mask shr 16'u32) and 0xFF'u32
            if b2 != 0'u32:
              meta[mBase + 2'i32 + c] = (2'i32 shl 8'i32) or int32(b2 - 1'u32)
              c = c + 1'i32
            let b3 = mask shr 24'u32
            if b3 != 0'u32:
              meta[mBase + 2'i32 + c] = (3'i32 shl 8'i32) or int32(b3 - 1'u32)
              c = c + 1'i32
            meta[mBase + 1'i32] = c

  defineMoeRouterTopKWithShGateF32Tile4Kernel(moeRouterTopKWithShGateF32Tile4Kernel, false)
  defineMoeRouterTopKWithShGateF32Tile4Kernel(moeRouterTopKWithShGateF32Tile4F16XKernel, true)

  template defineMoeRouterTopKWithShGateAndGroup16F32Kernel(kName: untyped, xF16: static bool) =
    proc kName(
      indicesOut: ptr int32,
      weightsOut, logitsBuf, xData, routerW, shGateW: ptr cfloat,
      doneCounters, grpMeta: ptr int32,
      nExperts, topK, nEmb, seqLen: cint
    ) {.hippoGlobal.} =
      ## Opt #209A: Single-launch fused F32 router + shared gate + 8-warp parallel top-K + O(1) atomicOr nibble-bitmask Tile4 grouping for seqLen in 2..16 (topK <= 15).
      var sWarp {.hippoShared.}: array[16 * GpuWarpsPerBlock, cfloat]
      var sIdx {.hippoShared.}: array[256, int32]
      var sNibLo {.hippoShared.}: array[256, uint32]
      var sNibHi {.hippoShared.}: array[256, uint32]
      var sWarpCnt {.hippoShared.}: array[GpuWarpsPerBlock, int32]
      var sIsLast {.hippoShared.}: int32
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x)
      if row > nExperts:
        return
      let wRow = if row < nExperts:
                   cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](routerW)[row * nEmb])
                 else:
                   cast[ptr UncheckedArray[cfloat]](shGateW)
      when xF16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x32 = cast[ptr UncheckedArray[cfloat]](xData)
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var a4 = 0.0'f32; var a5 = 0.0'f32; var a6 = 0.0'f32; var a7 = 0.0'f32
      var a8 = 0.0'f32; var a9 = 0.0'f32; var a10 = 0.0'f32; var a11 = 0.0'f32
      var a12 = 0.0'f32; var a13 = 0.0'f32; var a14 = 0.0'f32; var a15 = 0.0'f32
      var c = tid * 4'i32
      while c < nEmb:
        var w0, w1, w2, w3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr wRow[c], w0, w1, w2, w3)
        else:
          w0 = wRow[c]; w1 = wRow[c + 1'i32]; w2 = wRow[c + 2'i32]; w3 = wRow[c + 3'i32]
        template accT(tIdx: cint, accV: var cfloat) =
          var x0, x1, x2, x3: cfloat
          when xF16:
            let pk = cast[ptr uint64](addr x16[tIdx * nEmb + c])[]
            x0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
            x1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
            x2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
            x3 = hippoHalfToFloat(uint16(pk shr 48'u64))
          else:
            loadX4(x32, tIdx * nEmb + c, x0, x1, x2, x3)
          accV = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accV))))
        accT(0'i32, a0)
        if seqLen > 1'i32: accT(1'i32, a1)
        if seqLen > 2'i32: accT(2'i32, a2)
        if seqLen > 3'i32: accT(3'i32, a3)
        if seqLen > 4'i32: accT(4'i32, a4)
        if seqLen > 5'i32: accT(5'i32, a5)
        if seqLen > 6'i32: accT(6'i32, a6)
        if seqLen > 7'i32: accT(7'i32, a7)
        if seqLen > 8'i32: accT(8'i32, a8)
        if seqLen > 9'i32: accT(9'i32, a9)
        if seqLen > 10'i32: accT(10'i32, a10)
        if seqLen > 11'i32: accT(11'i32, a11)
        if seqLen > 12'i32: accT(12'i32, a12)
        if seqLen > 13'i32: accT(13'i32, a13)
        if seqLen > 14'i32: accT(14'i32, a14)
        if seqLen > 15'i32: accT(15'i32, a15)
        c = c + GpuBlockSize.cint * 4'i32
      template redT(tIdx: cint, accVal: cfloat) =
        let rv = warpReduceSum(accVal)
        if lane == 0'i32:
          sWarp[tIdx * GpuWarpsPerBlock.cint + warpId] = rv
      redT(0'i32, a0)
      if seqLen > 1'i32: redT(1'i32, a1)
      if seqLen > 2'i32: redT(2'i32, a2)
      if seqLen > 3'i32: redT(3'i32, a3)
      if seqLen > 4'i32: redT(4'i32, a4)
      if seqLen > 5'i32: redT(5'i32, a5)
      if seqLen > 6'i32: redT(6'i32, a6)
      if seqLen > 7'i32: redT(7'i32, a7)
      if seqLen > 8'i32: redT(8'i32, a8)
      if seqLen > 9'i32: redT(9'i32, a9)
      if seqLen > 10'i32: redT(10'i32, a10)
      if seqLen > 11'i32: redT(11'i32, a11)
      if seqLen > 12'i32: redT(12'i32, a12)
      if seqLen > 13'i32: redT(13'i32, a13)
      if seqLen > 14'i32: redT(14'i32, a14)
      if seqLen > 15'i32: redT(15'i32, a15)
      hippoSyncthreads()
      if tid < seqLen:
        let b = tid * GpuWarpsPerBlock.cint
        let s = (sWarp[b + 0'i32] + sWarp[b + 1'i32] + sWarp[b + 2'i32] + sWarp[b + 3'i32]) +
                (sWarp[b + 4'i32] + sWarp[b + 5'i32] + sWarp[b + 6'i32] + sWarp[b + 7'i32])
        if row < nExperts:
          cast[ptr UncheckedArray[cfloat]](logitsBuf)[tid * nExperts + row] = s
        else:
          cast[ptr UncheckedArray[cfloat]](weightsOut)[tid * (topK + 1'i32) + topK] = 1.0'f32 / (1.0'f32 + hippoExpf(-s))
      hippoSyncthreads()
      if tid == 0'i32:
        hippoThreadfence()
        let ctrs = cast[ptr UncheckedArray[int32]](doneCounters)
        let prev = hippoAtomicAdd(addr ctrs[0], 1'i32)
        if prev == nExperts:
          discard hippoAtomicAdd(addr ctrs[0], -(nExperts + 1'i32))
          sIsLast = 1'i32
        else:
          sIsLast = 0'i32
      hippoSyncthreads()
      if sIsLast != 0'i32:
        sNibLo[tid] = 0'u32
        sNibHi[tid] = 0'u32
        let logitsI = cast[ptr UncheckedArray[int32]](logitsBuf)
        let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
        let sIdxArr = cast[ptr UncheckedArray[int32]](addr sIdx[0])
        var tok = warpId
        while tok < seqLen:
          let logBase = tok * nExperts
          var v0 = if lane < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane], 0'i32)) else: -1e30'f32
          var v1 = if lane + 32'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 32'i32], 0'i32)) else: -1e30'f32
          var v2 = if lane + 64'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 64'i32], 0'i32)) else: -1e30'f32
          var v3 = if lane + 96'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 96'i32], 0'i32)) else: -1e30'f32
          var v4 = if lane + 128'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 128'i32], 0'i32)) else: -1e30'f32
          var v5 = if lane + 160'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 160'i32], 0'i32)) else: -1e30'f32
          var v6 = if lane + 192'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 192'i32], 0'i32)) else: -1e30'f32
          var v7 = if lane + 224'i32 < nExperts: cast[cfloat](hippoAtomicAdd(addr logitsI[logBase + lane + 224'i32], 0'i32)) else: -1e30'f32
          moeTopKWarp256FromVals(v0, v1, v2, v3, v4, v5, v6, v7, sIdxArr, weights,
                                 tok * topK, tok * (topK + 1'i32), topK, lane,
                                 hasShGate = false, 0.0'f32)
          tok = tok + GpuWarpsPerBlock.cint
        hippoSyncthreads()

        let totalPairs = seqLen * topK
        if tid < totalPairs:
          let e = sIdx[tid]
          cast[ptr UncheckedArray[int32]](indicesOut)[tid] = e
          let t = tid div topK
          let s = tid - t * topK
          let nib = uint32(s + 1'i32)
          if t < 8'i32:
            discard hippoAtomicOr(addr sNibLo[e], nib shl uint32(t * 4'i32))
          else:
            discard hippoAtomicOr(addr sNibHi[e], nib shl uint32((t - 8'i32) * 4'i32))
        hippoSyncthreads()

        let lo = if tid < nExperts: sNibLo[tid] else: 0'u32
        let hi = if tid < nExperts: sNibHi[tid] else: 0'u32
        let mLo = (lo or (lo shr 1'u32) or (lo shr 2'u32) or (lo shr 3'u32)) and 0x11111111'u32
        let mHi = (hi or (hi shr 1'u32) or (hi shr 2'u32) or (hi shr 3'u32)) and 0x11111111'u32
        let cnt = int32((mLo * 0x11111111'u32) shr 28'u32) + int32((mHi * 0x11111111'u32) shr 28'u32)
        let nChunks = (cnt + 3'i32) shr 2'i32

        var scan = nChunks
        let p1 = hippoShfl(scan, if lane >= 1'i32: lane - 1'i32 else: 0'i32); if lane >= 1'i32: scan = scan + p1
        let p2 = hippoShfl(scan, if lane >= 2'i32: lane - 2'i32 else: 0'i32); if lane >= 2'i32: scan = scan + p2
        let p4 = hippoShfl(scan, if lane >= 4'i32: lane - 4'i32 else: 0'i32); if lane >= 4'i32: scan = scan + p4
        let p8 = hippoShfl(scan, if lane >= 8'i32: lane - 8'i32 else: 0'i32); if lane >= 8'i32: scan = scan + p8
        let p16 = hippoShfl(scan, if lane >= 16'i32: lane - 16'i32 else: 0'i32); if lane >= 16'i32: scan = scan + p16
        if lane == 31'i32:
          sWarpCnt[warpId] = scan
        hippoSyncthreads()

        let nShChunks = (seqLen + 3'i32) shr 2'i32
        let meta = cast[ptr UncheckedArray[int32]](grpMeta)
        if tid == 0'i32:
          var sc = 0'i32
          while sc < nShChunks:
            let t0 = sc * 4'i32
            let remT = seqLen - t0
            let cc = if remT > 4'i32: 4'i32 else: remT
            let mBase = 1'i32 + sc * 6'i32
            meta[mBase] = -1'i32
            meta[mBase + 1'i32] = cc
            var j = 0'i32
            while j < cc:
              meta[mBase + 2'i32 + j] = ((t0 + j) shl 8'i32) or topK
              j = j + 1'i32
            sc = sc + 1'i32
          let totalRouted = ((sWarpCnt[0] + sWarpCnt[1]) + (sWarpCnt[2] + sWarpCnt[3])) +
                            ((sWarpCnt[4] + sWarpCnt[5]) + (sWarpCnt[6] + sWarpCnt[7]))
          meta[0] = nShChunks + totalRouted

        if cnt > 0'i32:
          var wOff = 0'i32
          var wi = 0'i32
          while wi < warpId:
            wOff = wOff + sWarpCnt[wi]
            wi = wi + 1'i32
          let gStart = nShChunks + wOff + (scan - nChunks)
          var seen = 0'i32
          template emitTokSlot(tVal: cint, slotPlus1: uint32) =
            if slotPlus1 != 0'u32:
              let chunk = seen shr 2'i32
              let sub = seen and 3'i32
              let mBase = 1'i32 + (gStart + chunk) * 6'i32
              if sub == 0'i32:
                meta[mBase] = tid
                let rem = cnt - seen
                meta[mBase + 1'i32] = if rem > 4'i32: 4'i32 else: rem
              meta[mBase + 2'i32 + sub] = (tVal shl 8'i32) or int32(slotPlus1 - 1'u32)
              seen = seen + 1'i32
          if lo != 0'u32:
            var j = 0'i32
            while j < 8'i32:
              emitTokSlot(j, (lo shr uint32(j * 4'i32)) and 0xF'u32)
              j = j + 1'i32
          if hi != 0'u32:
            var j = 0'i32
            while j < 8'i32:
              emitTokSlot(8'i32 + j, (hi shr uint32(j * 4'i32)) and 0xF'u32)
              j = j + 1'i32

  defineMoeRouterTopKWithShGateAndGroup16F32Kernel(moeRouterTopKWithShGateAndGroup16F32Kernel, false)
  defineMoeRouterTopKWithShGateAndGroup16F32Kernel(moeRouterTopKWithShGateAndGroup16F32F16XKernel, true)

  template defineMoeTopKWithShGateAndGroup16Kernel(kName: untyped, xF16: static bool) =
    proc kName(
      logitsData, xData, shGateW: ptr cfloat,
      indicesOut: ptr int32,
      weightsOut: ptr cfloat,
      grpMeta: ptr int32,
      nExperts, topK, nEmb, seqLen: cint
    ) {.hippoGlobal.} =
      ## Single-block (256T) fused MoE top-K + shared gate + zero-atomic Tile4 chunk grouping for seqLen in 2..16 (optional FP16 x).
      var sIdx {.hippoShared.}: array[256, int32]
      var sWarpCnt {.hippoShared.}: array[GpuWarpsPerBlock, int32]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      when xF16:
        let xArr16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let xArr = cast[ptr UncheckedArray[cfloat]](xData)
      let gw = cast[ptr UncheckedArray[cfloat]](shGateW)
      let logits = cast[ptr UncheckedArray[cfloat]](logitsData)
      let indices = cast[ptr UncheckedArray[int32]](indicesOut)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
      let nVec = nEmb and (not 3'i32)

      var tok = warpId
      while tok < seqLen:
        let xBase = tok * nEmb
        var shDot = 0.0'f32
        var i = lane * 4'i32
        while i < nVec:
          var g0, g1, g2, g3: cfloat
          loadX4(gw, i, g0, g1, g2, g3)
          when xF16:
            let x0 = hippoHalfToFloat(xArr16[xBase + i])
            let x1 = hippoHalfToFloat(xArr16[xBase + i + 1'i32])
            let x2 = hippoHalfToFloat(xArr16[xBase + i + 2'i32])
            let x3 = hippoHalfToFloat(xArr16[xBase + i + 3'i32])
          else:
            var x0, x1, x2, x3: cfloat
            loadX4(xArr, xBase + i, x0, x1, x2, x3)
          shDot = hippoFmaf(x0, g0, hippoFmaf(x1, g1, hippoFmaf(x2, g2, hippoFmaf(x3, g3, shDot))))
          i = i + 128'i32
        var rem = nVec + lane
        while rem < nEmb:
          when xF16:
            shDot = hippoFmaf(hippoHalfToFloat(xArr16[xBase + rem]), gw[rem], shDot)
          else:
            shDot = hippoFmaf(xArr[xBase + rem], gw[rem], shDot)
          rem = rem + 32'i32
        let shSum = hippoShfl(warpReduceSum(shDot), 0)
        let shScale = 1.0'f32 / (1.0'f32 + hippoExpf(-shSum))
        moeTopKWarp256Body(logits, sIdx, weights,
                           tok * nExperts, tok * topK, tok * (topK + 1'i32),
                           nExperts, topK, lane, hasShGate = true, shScale)
        tok = tok + GpuWarpsPerBlock.cint

      hippoSyncthreads()

      let totalPairs = seqLen * topK
      if tid < totalPairs:
        indices[tid] = sIdx[tid]

      var cnt = 0'i32
      if tid < nExperts:
        var p = 0'i32
        while p < totalPairs:
          if sIdx[p] == tid:
            cnt = cnt + 1'i32
          p = p + 1'i32
      let nChunks = (cnt + 3'i32) shr 2'i32

      var scan = nChunks
      let p1 = hippoShfl(scan, if lane >= 1'i32: lane - 1'i32 else: 0'i32); if lane >= 1'i32: scan = scan + p1
      let p2 = hippoShfl(scan, if lane >= 2'i32: lane - 2'i32 else: 0'i32); if lane >= 2'i32: scan = scan + p2
      let p4 = hippoShfl(scan, if lane >= 4'i32: lane - 4'i32 else: 0'i32); if lane >= 4'i32: scan = scan + p4
      let p8 = hippoShfl(scan, if lane >= 8'i32: lane - 8'i32 else: 0'i32); if lane >= 8'i32: scan = scan + p8
      let p16 = hippoShfl(scan, if lane >= 16'i32: lane - 16'i32 else: 0'i32); if lane >= 16'i32: scan = scan + p16
      if lane == 31'i32:
        sWarpCnt[warpId] = scan
      hippoSyncthreads()

      let nShChunks = (seqLen + 3'i32) shr 2'i32
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      if tid == 0'i32:
        var sc = 0'i32
        while sc < nShChunks:
          let t0 = sc * 4'i32
          let remT = seqLen - t0
          let c = if remT > 4'i32: 4'i32 else: remT
          let mBase = 1'i32 + sc * 6'i32
          meta[mBase] = -1'i32
          meta[mBase + 1'i32] = c
          var j = 0'i32
          while j < c:
            meta[mBase + 2'i32 + j] = ((t0 + j) shl 8'i32) or topK
            j = j + 1'i32
          sc = sc + 1'i32
        let totalRouted = ((sWarpCnt[0] + sWarpCnt[1]) + (sWarpCnt[2] + sWarpCnt[3])) +
                          ((sWarpCnt[4] + sWarpCnt[5]) + (sWarpCnt[6] + sWarpCnt[7]))
        meta[0] = nShChunks + totalRouted

      if cnt > 0'i32:
        var wOff = 0'i32
        var wi = 0'i32
        while wi < warpId:
          wOff = wOff + sWarpCnt[wi]
          wi = wi + 1'i32
        let gStart = nShChunks + wOff + (scan - nChunks)
        var seen = 0'i32
        var p = 0'i32
        var tCur = 0'i32
        var sCur = 0'i32
        while p < totalPairs:
          if sIdx[p] == tid:
            let chunk = seen shr 2'i32
            let sub = seen and 3'i32
            let mBase = 1'i32 + (gStart + chunk) * 6'i32
            if sub == 0'i32:
              meta[mBase] = tid
              let rem = cnt - seen
              meta[mBase + 1'i32] = if rem > 4'i32: 4'i32 else: rem
            meta[mBase + 2'i32 + sub] = (tCur shl 8'i32) or sCur
            seen = seen + 1'i32
          p = p + 1'i32
          sCur = sCur + 1'i32
          if sCur == topK:
            sCur = 0'i32
            tCur = tCur + 1'i32

  defineMoeTopKWithShGateAndGroup16Kernel(moeTopKWithShGateAndGroup16Kernel, false)
  defineMoeTopKWithShGateAndGroup16Kernel(moeTopKWithShGateAndGroup16F16XKernel, true)

proc gpuMoeTopKWithShGateAndGroup16*(indicesOut, weightsOut, grpMeta, logits, xData, shGateW: pointer,
                                     nExperts, topK, nEmb, seqLen: int, stream: HippoStream,
                                     xIsFp16 = false) =
  ## Run single-block fused MoE top-K + shared gate + Tile4 chunk grouping for seqLen in 2..16 (optional FP16 x).
  when HippoWarpSize >= 32:
    var lPtr = logits; var xPtr = xData; var gPtr = shGateW
    var iPtr = indicesOut; var wPtr = weightsOut; var mPtr = grpMeta
    var ne = nExperts.cint; var tk = topK.cint; var emb = nEmb.cint; var sl = seqLen.cint
    if xIsFp16:
      hippoLaunchKernel(moeTopKWithShGateAndGroup16F16XKernel, gridDim = newDim3(1'u32),
                        blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                        args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, mPtr, ne, tk, emb, sl))
    else:
      hippoLaunchKernel(moeTopKWithShGateAndGroup16Kernel, gridDim = newDim3(1'u32),
                        blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                        args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, mPtr, ne, tk, emb, sl))
  else:
    discard indicesOut; discard weightsOut; discard grpMeta; discard logits
    discard xData; discard shGateW; discard nExperts; discard topK; discard nEmb; discard seqLen; discard stream; discard xIsFp16

when HippoWarpSize >= 32:
  template defineMoeTopKWithShGateAndGroup16SingleKernel(kName: untyped, xF16: static bool) =
    proc kName(
      logitsData, xData, shGateW: ptr cfloat,
      indicesOut: ptr int32,
      weightsOut: ptr cfloat,
      grpMeta: ptr int32,
      nExperts, topK, nEmb, seqLen: cint
    ) {.hippoGlobal.} =
      ## Single-block (256T) fused MoE top-K + shared gate + O(1) LDS atomic-histogram Tile16 grouping (stride 18, seqLen in 2..32, F32 or FP16 x).
      var sIdx {.hippoShared.}: array[256, int32]
      var sCnt {.hippoShared.}: array[256, int32]
      var sPos {.hippoShared.}: array[256, int32]
      var sGrpBase {.hippoShared.}: array[256, int32]
      var sWarpCnt {.hippoShared.}: array[GpuWarpsPerBlock, int32]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      when xF16:
        let xArr16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let xArr = cast[ptr UncheckedArray[cfloat]](xData)
      let gw = cast[ptr UncheckedArray[cfloat]](shGateW)
      let logits = cast[ptr UncheckedArray[cfloat]](logitsData)
      let indices = cast[ptr UncheckedArray[int32]](indicesOut)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
      let nVec = nEmb and (not 3'i32)

      sCnt[tid] = 0'i32

      var tok = warpId
      while tok < seqLen:
        let xBase = tok * nEmb
        var shDot = 0.0'f32
        var i = lane * 4'i32
        while i < nVec:
          var x0, x1, x2, x3, g0, g1, g2, g3: cfloat
          when xF16:
            let pk = cast[ptr uint64](addr xArr16[xBase + i])[]
            x0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
            x1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
            x2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
            x3 = hippoHalfToFloat(uint16(pk shr 48'u64))
          else:
            loadX4(xArr, xBase + i, x0, x1, x2, x3)
          loadX4(gw, i, g0, g1, g2, g3)
          shDot = hippoFmaf(x0, g0, hippoFmaf(x1, g1, hippoFmaf(x2, g2, hippoFmaf(x3, g3, shDot))))
          i = i + 128'i32
        var rem = nVec + lane
        while rem < nEmb:
          let xv =
            when xF16: hippoHalfToFloat(xArr16[xBase + rem])
            else: xArr[xBase + rem]
          shDot = hippoFmaf(xv, gw[rem], shDot)
          rem = rem + 32'i32
        let shSum = hippoShfl(warpReduceSum(shDot), 0)
        let shScale = 1.0'f32 / (1.0'f32 + hippoExpf(-shSum))
        moeTopKWarp256Body(logits, sIdx, weights,
                           tok * nExperts, tok * topK, tok * (topK + 1'i32),
                           nExperts, topK, lane, hasShGate = true, shScale)
        tok = tok + GpuWarpsPerBlock.cint

      hippoSyncthreads()

      let totalPairs = seqLen * topK
      if tid < totalPairs:
        let ex = sIdx[tid]
        indices[tid] = ex
        sPos[tid] = hippoAtomicAdd(addr sCnt[ex], 1'i32)
      hippoSyncthreads()

      let cnt = if tid < nExperts: sCnt[tid] else: 0'i32
      let nGrps = (cnt + 15'i32) shr 4'i32

      var scan = nGrps
      let p1 = hippoShfl(scan, if lane >= 1'i32: lane - 1'i32 else: 0'i32); if lane >= 1'i32: scan = scan + p1
      let p2 = hippoShfl(scan, if lane >= 2'i32: lane - 2'i32 else: 0'i32); if lane >= 2'i32: scan = scan + p2
      let p4 = hippoShfl(scan, if lane >= 4'i32: lane - 4'i32 else: 0'i32); if lane >= 4'i32: scan = scan + p4
      let p8 = hippoShfl(scan, if lane >= 8'i32: lane - 8'i32 else: 0'i32); if lane >= 8'i32: scan = scan + p8
      let p16 = hippoShfl(scan, if lane >= 16'i32: lane - 16'i32 else: 0'i32); if lane >= 16'i32: scan = scan + p16
      if lane == 31'i32:
        sWarpCnt[warpId] = scan
      hippoSyncthreads()

      let shGrps = (seqLen + 15'i32) shr 4'i32
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      if tid == 0'i32:
        # Groups 0..<shGrps are shared-expert Tile16 chunks spanning all seqLen <= 32 tokens.
        var sg = 0'i32
        while sg < shGrps:
          let t0 = sg * 16'i32
          let remS = seqLen - t0
          let sCntSh = if remS > 16'i32: 16'i32 else: remS
          let smBase = 1'i32 + sg * 18'i32
          meta[smBase] = -1'i32
          meta[smBase + 1'i32] = sCntSh
          var tt = 0'i32
          while tt < sCntSh:
            meta[smBase + 2'i32 + tt] = ((t0 + tt) shl 8'i32) or topK
            tt = tt + 1'i32
          sg = sg + 1'i32
        let totalRouted = ((sWarpCnt[0] + sWarpCnt[1]) + (sWarpCnt[2] + sWarpCnt[3])) +
                          ((sWarpCnt[4] + sWarpCnt[5]) + (sWarpCnt[6] + sWarpCnt[7]))
        meta[0] = shGrps + totalRouted

      if nGrps > 0'i32:
        var wOff = 0'i32
        var wi = 0'i32
        while wi < warpId:
          wOff = wOff + sWarpCnt[wi]
          wi = wi + 1'i32
        let gBase = shGrps + wOff + (scan - nGrps)
        sGrpBase[tid] = gBase
        var ch = 0'i32
        while ch < nGrps:
          let mBase = 1'i32 + (gBase + ch) * 18'i32
          let rem = cnt - ch * 16'i32
          let cCnt = if rem > 16'i32: 16'i32 else: rem
          meta[mBase] = tid
          meta[mBase + 1'i32] = cCnt
          ch = ch + 1'i32
      hippoSyncthreads()

      if tid < totalPairs:
        let ex = sIdx[tid]
        let pos = sPos[tid]
        let gBase = sGrpBase[ex]
        let chunk = pos shr 4'i32
        let slotInChunk = pos and 15'i32
        let tCur = tid div topK
        let sCur = tid - tCur * topK
        let mBase = 1'i32 + (gBase + chunk) * 18'i32
        meta[mBase + 2'i32 + slotInChunk] = (tCur shl 8'i32) or sCur

  defineMoeTopKWithShGateAndGroup16SingleKernel(moeTopKWithShGateAndGroup16SingleKernel, false)
  defineMoeTopKWithShGateAndGroup16SingleKernel(moeTopKWithShGateAndGroup16SingleF16XKernel, true)

proc gpuMoeTopKWithShGateAndGroup16Single*(indicesOut, weightsOut, grpMeta, logits, xData, shGateW: pointer,
                                           nExperts, topK, nEmb, seqLen: int, stream: HippoStream,
                                           xIsFp16 = false) =
  ## Run single-block fused MoE top-K + shared gate + single-pass Tile16 grouping (stride 18, seqLen in 2..16, optional FP16 x).
  when HippoWarpSize >= 32:
    var lPtr = logits; var xPtr = xData; var gPtr = shGateW
    var iPtr = indicesOut; var wPtr = weightsOut; var mPtr = grpMeta
    var ne = nExperts.cint; var tk = topK.cint; var emb = nEmb.cint; var sl = seqLen.cint
    if xIsFp16:
      hippoLaunchKernel(moeTopKWithShGateAndGroup16SingleF16XKernel, gridDim = newDim3(1'u32),
                        blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                        args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, mPtr, ne, tk, emb, sl))
    else:
      hippoLaunchKernel(moeTopKWithShGateAndGroup16SingleKernel, gridDim = newDim3(1'u32),
                        blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                        args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, mPtr, ne, tk, emb, sl))
  else:
    discard indicesOut; discard weightsOut; discard grpMeta; discard logits
    discard xData; discard shGateW; discard nExperts; discard topK; discard nEmb; discard seqLen
    discard stream; discard xIsFp16

when HippoWarpSize >= 32:
  template defineMoeTopKWithShGateAndGroup32SingleKernel(kName: untyped, xF16: static bool) =
    proc kName(
      logitsData, xData, shGateW: ptr cfloat,
      indicesOut: ptr int32,
      weightsOut: ptr cfloat,
      grpMeta: ptr int32,
      nExperts, topK, nEmb, seqLen: cint
    ) {.hippoGlobal.} =
      ## Opt #125/#132: Single-block (256T) fused MoE top-K + shared gate + O(1) LDS Tile32 grouping (stride 34, seqLen 17..32, F32 or FP16 x).
      var sIdx {.hippoShared.}: array[256, int32]
      var sCnt {.hippoShared.}: array[256, int32]
      var sPos {.hippoShared.}: array[256, int32]
      var sGrpBase {.hippoShared.}: array[256, int32]
      var sWarpCnt {.hippoShared.}: array[GpuWarpsPerBlock, int32]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      when xF16:
        let xArr16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let xArr = cast[ptr UncheckedArray[cfloat]](xData)
      let gw = cast[ptr UncheckedArray[cfloat]](shGateW)
      let logits = cast[ptr UncheckedArray[cfloat]](logitsData)
      let indices = cast[ptr UncheckedArray[int32]](indicesOut)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsOut)
      let nVec = nEmb and (not 3'i32)

      sCnt[tid] = 0'i32

      var tok = warpId
      while tok < seqLen:
        let xBase = tok * nEmb
        var shDot = 0.0'f32
        var i = lane * 4'i32
        while i < nVec:
          var x0, x1, x2, x3, g0, g1, g2, g3: cfloat
          when xF16:
            let pk = cast[ptr uint64](addr xArr16[xBase + i])[]
            x0 = hippoHalfToFloat(uint16(pk and 0xFFFF'u64))
            x1 = hippoHalfToFloat(uint16((pk shr 16'u64) and 0xFFFF'u64))
            x2 = hippoHalfToFloat(uint16((pk shr 32'u64) and 0xFFFF'u64))
            x3 = hippoHalfToFloat(uint16(pk shr 48'u64))
          else:
            loadX4(xArr, xBase + i, x0, x1, x2, x3)
          loadX4(gw, i, g0, g1, g2, g3)
          shDot = hippoFmaf(x0, g0, hippoFmaf(x1, g1, hippoFmaf(x2, g2, hippoFmaf(x3, g3, shDot))))
          i = i + 128'i32
        var rem = nVec + lane
        while rem < nEmb:
          let xv =
            when xF16: hippoHalfToFloat(xArr16[xBase + rem])
            else: xArr[xBase + rem]
          shDot = hippoFmaf(xv, gw[rem], shDot)
          rem = rem + 32'i32
        let shSum = hippoShfl(warpReduceSum(shDot), 0)
        let shScale = 1.0'f32 / (1.0'f32 + hippoExpf(-shSum))
        moeTopKWarp256Body(logits, sIdx, weights,
                           tok * nExperts, tok * topK, tok * (topK + 1'i32),
                           nExperts, topK, lane, hasShGate = true, shScale)
        tok = tok + GpuWarpsPerBlock.cint

      hippoSyncthreads()

      let totalPairs = seqLen * topK
      if tid < totalPairs:
        let ex = sIdx[tid]
        indices[tid] = ex
        sPos[tid] = hippoAtomicAdd(addr sCnt[ex], 1'i32)
      hippoSyncthreads()

      let cnt = if tid < nExperts: sCnt[tid] else: 0'i32
      let hasGrp = if cnt > 0'i32: 1'i32 else: 0'i32

      var scan = hasGrp
      let p1 = hippoShfl(scan, if lane >= 1'i32: lane - 1'i32 else: 0'i32); if lane >= 1'i32: scan = scan + p1
      let p2 = hippoShfl(scan, if lane >= 2'i32: lane - 2'i32 else: 0'i32); if lane >= 2'i32: scan = scan + p2
      let p4 = hippoShfl(scan, if lane >= 4'i32: lane - 4'i32 else: 0'i32); if lane >= 4'i32: scan = scan + p4
      let p8 = hippoShfl(scan, if lane >= 8'i32: lane - 8'i32 else: 0'i32); if lane >= 8'i32: scan = scan + p8
      let p16 = hippoShfl(scan, if lane >= 16'i32: lane - 16'i32 else: 0'i32); if lane >= 16'i32: scan = scan + p16
      if lane == 31'i32:
        sWarpCnt[warpId] = scan
      hippoSyncthreads()

      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      # Group 0 is the single shared-expert Tile32 chunk spanning all seqLen <= 32 tokens.
      if tid == 0'i32:
        meta[1] = -1'i32
        meta[2] = seqLen
        let totalRouted = ((sWarpCnt[0] + sWarpCnt[1]) + (sWarpCnt[2] + sWarpCnt[3])) +
                          ((sWarpCnt[4] + sWarpCnt[5]) + (sWarpCnt[6] + sWarpCnt[7]))
        meta[0] = 1'i32 + totalRouted
      if tid < seqLen:
        meta[3'i32 + tid] = (tid shl 8'i32) or topK

      if hasGrp != 0'i32:
        var wOff = 0'i32
        var wi = 0'i32
        while wi < warpId:
          wOff = wOff + sWarpCnt[wi]
          wi = wi + 1'i32
        let gBase = 1'i32 + wOff + (scan - 1'i32)
        sGrpBase[tid] = gBase
        let mBase = 1'i32 + gBase * 34'i32
        meta[mBase] = tid
        meta[mBase + 1'i32] = cnt
      hippoSyncthreads()

      if tid < totalPairs:
        let ex = sIdx[tid]
        let pos = sPos[tid]
        let gBase = sGrpBase[ex]
        let tCur = tid div topK
        let sCur = tid - tCur * topK
        let mBase = 1'i32 + gBase * 34'i32
        meta[mBase + 2'i32 + pos] = (tCur shl 8'i32) or sCur

  defineMoeTopKWithShGateAndGroup32SingleKernel(moeTopKWithShGateAndGroup32SingleKernel, false)
  defineMoeTopKWithShGateAndGroup32SingleKernel(moeTopKWithShGateAndGroup32SingleF16XKernel, true)

proc gpuMoeTopKWithShGateAndGroup32Single*(indicesOut, weightsOut, grpMeta, logits, xData, shGateW: pointer,
                                           nExperts, topK, nEmb, seqLen: int, stream: HippoStream,
                                           xIsFp16 = false) =
  ## Run single-block fused MoE top-K + shared gate + single-pass Tile32 grouping (stride 34, seqLen in 17..32, optional FP16 x).
  when HippoWarpSize >= 32:
    var lPtr = logits; var xPtr = xData; var gPtr = shGateW
    var iPtr = indicesOut; var wPtr = weightsOut; var mPtr = grpMeta
    var ne = nExperts.cint; var tk = topK.cint; var emb = nEmb.cint; var sl = seqLen.cint
    if xIsFp16:
      hippoLaunchKernel(moeTopKWithShGateAndGroup32SingleF16XKernel, gridDim = newDim3(1'u32),
                        blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                        args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, mPtr, ne, tk, emb, sl))
    else:
      hippoLaunchKernel(moeTopKWithShGateAndGroup32SingleKernel, gridDim = newDim3(1'u32),
                        blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                        args = hippoArgs(lPtr, xPtr, gPtr, iPtr, wPtr, mPtr, ne, tk, emb, sl))
  else:
    discard indicesOut; discard weightsOut; discard grpMeta; discard logits
    discard xData; discard shGateW; discard nExperts; discard topK; discard nEmb; discard seqLen
    discard stream; discard xIsFp16

proc gpuMoeRouterTopKWithShGate*(indicesOut, weightsOut, logitsBuf, xData: pointer,
                                 routerW: GpuQuantMatrix, shGateW, doneCounters: pointer,
                                 nExperts, topK, nEmb, seqLen: int, stream: HippoStream,
                                 grpMeta: pointer = nil, xIsFp16 = false) =
  ## Fused single-launch MoE router + shared gate + top-K for F32 router weights (optional FP16 x for seqLen 2..4), with safe fallback.
  when HippoWarpSize >= 32:
    if doneCounters != nil and routerW.qType == int32(GgmlTypeF32) and
       nExperts > 0 and nExperts <= 256 and topK <= 32 and seqLen >= 1 and seqLen <= 8:
      var iPtr = indicesOut; var wPtr = weightsOut; var lPtr = logitsBuf
      var xPtr = xData; var rPtr = routerW.buf.devPtr; var gPtr = shGateW
      var cPtr = doneCounters; var mPtr = grpMeta
      var ne = nExperts.cint; var tk = topK.cint; var emb = nEmb.cint
      let blk = newDim3(GpuBlockSize.uint32)
      if seqLen >= 2 and seqLen <= 4:
        var nt = seqLen.cint
        if xIsFp16:
          hippoLaunchKernel(moeRouterTopKWithShGateF32Tile4F16XKernel,
                            gridDim = newDim3(uint32(nExperts + 1), 1'u32), blockDim = blk,
                            stream = stream,
                            args = hippoArgs(iPtr, wPtr, lPtr, xPtr, rPtr, gPtr, cPtr, mPtr, ne, tk, emb, nt))
        else:
          hippoLaunchKernel(moeRouterTopKWithShGateF32Tile4Kernel,
                            gridDim = newDim3(uint32(nExperts + 1), 1'u32), blockDim = blk,
                            stream = stream,
                            args = hippoArgs(iPtr, wPtr, lPtr, xPtr, rPtr, gPtr, cPtr, mPtr, ne, tk, emb, nt))
      else:
        hippoLaunchKernel(moeRouterTopKWithShGateF32Kernel,
                          gridDim = newDim3(uint32(nExperts + 1), seqLen.uint32), blockDim = blk,
                          stream = stream,
                          args = hippoArgs(iPtr, wPtr, lPtr, xPtr, rPtr, gPtr, cPtr, ne, tk, emb))
      return
  else:
    discard xIsFp16
  gpuLinear(logitsBuf, xData, routerW, seqLen, stream)
  gpuMoeTopKWithShGate(indicesOut, weightsOut, logitsBuf, xData, shGateW,
                       nExperts, topK, nEmb, seqLen, stream)

proc gpuMoeRouterTopKWithShGateAndGroup16*(indicesOut, weightsOut, grpMeta, logitsBuf, xData: pointer,
                                           routerW: GpuQuantMatrix, shGateW, doneCounters: pointer,
                                           nExperts, topK, nEmb, seqLen: int, stream: HippoStream,
                                           xIsFp16 = false): bool =
  ## Opt #209A: Single-launch fused F32 router + shared gate + top-K + O(1) Tile4 grouping for seqLen in 2..16 (topK <= 15).
  when HippoWarpSize >= 32:
    if doneCounters != nil and grpMeta != nil and routerW.qType == int32(GgmlTypeF32) and
       nExperts > 0 and nExperts <= 256 and topK > 0 and topK <= 15 and
       seqLen >= 2 and seqLen <= 16 and (nEmb and 3) == 0:
      var iPtr = indicesOut; var wPtr = weightsOut; var lPtr = logitsBuf
      var xPtr = xData; var rPtr = routerW.buf.devPtr; var gPtr = shGateW
      var cPtr = doneCounters; var mPtr = grpMeta
      var ne = nExperts.cint; var tk = topK.cint; var emb = nEmb.cint; var sl = seqLen.cint
      let grid = newDim3(uint32(nExperts + 1), 1'u32)
      let blk = newDim3(GpuBlockSize.uint32)
      if xIsFp16:
        hippoLaunchKernel(moeRouterTopKWithShGateAndGroup16F32F16XKernel,
                          gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(iPtr, wPtr, lPtr, xPtr, rPtr, gPtr, cPtr, mPtr, ne, tk, emb, sl))
      else:
        hippoLaunchKernel(moeRouterTopKWithShGateAndGroup16F32Kernel,
                          gridDim = grid, blockDim = blk, stream = stream,
                          args = hippoArgs(iPtr, wPtr, lPtr, xPtr, rPtr, gPtr, cPtr, mPtr, ne, tk, emb, sl))
      return true
  else:
    discard indicesOut; discard weightsOut; discard grpMeta; discard logitsBuf; discard xData
    discard routerW; discard shGateW; discard doneCounters; discard nExperts; discard topK
    discard nEmb; discard seqLen; discard stream; discard xIsFp16
  false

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
                dGateUp: ptr cfloat,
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
      if dGateUp != nil:
        let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
        let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
        gAcc = gAcc + dArr[dBase + int64(row)]
        uAcc = uAcc + dArr[dBase + int64(expertRows + row)]
      let outIdx = (tok * topK + slot) * expertRows + row
      cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
        (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc moeGateUpSiluQ4KKernel(interOut, xData: ptr cfloat,
                            gateExps, upExps: ptr uint8,
                            indicesData: ptr int32,
                            dGateUp: ptr cfloat,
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
    if dGateUp != nil:
      let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
      let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
      gAcc = gAcc + dArr[dBase + int64(row)]
      uAcc = uAcc + dArr[dBase + int64(expertRows + row)]
    let outIdx = (tok * topK + slot) * expertRows + row
    cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
      (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

defineMoeGateUpKernel(moeGateUpSiluQ5KKernel, 256, 176, q5kRowDot)
defineMoeGateUpKernel(moeGateUpSiluQ6KKernel, 256, 210, q6kRowDot)
defineMoeGateUpKernel(moeGateUpSiluQ8_0Kernel, 32, 34, q8_0RowDot)
defineMoeGateUpKernel(moeGateUpSiluIQ4NLKernel, 32, 18, iq4nlRowDot)
defineMoeGateUpKernel(moeGateUpSiluIQ4XSKernel, 256, 136, iq4xsRowDot)

template defineMoeGateUpWithShKernel(procName: untyped, blockElems: static int,
                                     blockBytes: static int, dotExpr: untyped) =
  proc procName(interOut, xData: ptr cfloat,
                gateExps, upExps, shGate, shUp: ptr uint8,
                indicesData: ptr int32,
                nCols, expertRows, topK: cint,
                gateSliceBytes, upSliceBytes: int64,
                dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
    ## Fused MoE + shared expert (slot == topK) Gate+Up+SiLU with optional routed and shared LoRA deltas.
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
      if dGateUp != nil and slot < topK:
        let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
        let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
        gAcc = gAcc + dArr[dBase + int64(row)]
        uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
      elif dShGateUp != nil and slot == topK:
        let dArr = cast[ptr UncheckedArray[cfloat]](dShGateUp)
        let dBase = int64(tok) * int64(expertRows * 2'i32)
        gAcc = gAcc + dArr[dBase + int64(row)]
        uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
      let outIdx = (tok * totalSlots + slot) * expertRows + row
      cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
        (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc moeGateUpSiluWithShQ4KKernel(interOut, xData: ptr cfloat,
                                  gateExps, upExps, shGate, shUp: ptr uint8,
                                  indicesData: ptr int32,
                                  nCols, expertRows, topK: cint,
                                  gateSliceBytes, upSliceBytes: int64,
                                  dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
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
    if dGateUp != nil and slot < topK:
      let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
      let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
      gAcc = gAcc + dArr[dBase + int64(row)]
      uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
    elif dShGateUp != nil and slot == topK:
      let dArr = cast[ptr UncheckedArray[cfloat]](dShGateUp)
      let dBase = int64(tok) * int64(expertRows * 2'i32)
      gAcc = gAcc + dArr[dBase + int64(row)]
      uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
    let outIdx = (tok * totalSlots + slot) * expertRows + row
    cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
      (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc moeGateUpSiluWithShQ5KKernel(interOut, xData: ptr cfloat,
                                  gateExps, upExps, shGate, shUp: ptr uint8,
                                  indicesData: ptr int32,
                                  nCols, expertRows, topK: cint,
                                  gateSliceBytes, upSliceBytes: int64,
                                  dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
  ## Fused Q5_K MoE + shared expert (slot == topK) Gate+Up+SiLU reading xRow once via q5kDualRowDot.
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
  let rowBase = int64(row) * int64(nBlocks) * 176'i64
  var gAcc = 0.0'f32
  var uAcc = 0.0'f32
  q5kDualRowDot(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
  when HippoWarpSize >= 32:
    gAcc = warpReduceSum(gAcc)
    uAcc = warpReduceSum(uAcc)
  if lane == 0'i32:
    if dGateUp != nil and slot < topK:
      let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
      let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
      gAcc = gAcc + dArr[dBase + int64(row)]
      uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
    elif dShGateUp != nil and slot == topK:
      let dArr = cast[ptr UncheckedArray[cfloat]](dShGateUp)
      let dBase = int64(tok) * int64(expertRows * 2'i32)
      gAcc = gAcc + dArr[dBase + int64(row)]
      uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
    let outIdx = (tok * totalSlots + slot) * expertRows + row
    cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
      (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

proc moeGateUpSiluWithShQ6KKernel(interOut, xData: ptr cfloat,
                                  gateExps, upExps, shGate, shUp: ptr uint8,
                                  indicesData: ptr int32,
                                  nCols, expertRows, topK: cint,
                                  gateSliceBytes, upSliceBytes: int64,
                                  dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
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
    if dGateUp != nil and slot < topK:
      let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
      let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
      gAcc = gAcc + dArr[dBase + int64(row)]
      uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
    elif dShGateUp != nil and slot == topK:
      let dArr = cast[ptr UncheckedArray[cfloat]](dShGateUp)
      let dBase = int64(tok) * int64(expertRows * 2'i32)
      gAcc = gAcc + dArr[dBase + int64(row)]
      uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
    let outIdx = (tok * totalSlots + slot) * expertRows + row
    cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
      (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

defineMoeGateUpWithShKernel(moeGateUpSiluWithShQ8_0Kernel, 32, 34, q8_0RowDot)
defineMoeGateUpWithShKernel(moeGateUpSiluWithShIQ4NLKernel, 32, 18, iq4nlRowDot)
defineMoeGateUpWithShKernel(moeGateUpSiluWithShIQ4XSKernel, 256, 136, iq4xsRowDot)

when HippoWarpSize >= 32:
  template defineMoeGateUpQ4K2RowKernel(procName: untyped, sharedIsQ8: static bool) =
    proc procName(interOut, xData: ptr cfloat,
                  gateExps, upExps, shGate, shUp: ptr uint8,
                  indicesData: ptr int32,
                  nCols, expertRows, topK: cint,
                  gateSliceBytes, upSliceBytes: int64,
                  dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
      ## 2-rows-per-warp Q4_K MoE Gate+Up+SiLU (even nBlocks): shares xRow & xLo/xHi across 4 dot products.
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= expertRows:
        return
      let row1 = row0 + 1'i32
      let hasR1 = row1 < expertRows
      let totalSlots = topK + 1'i32
      let slotTok = cint(blockIdx.y)
      let tok = slotTok div totalSlots
      let slot = slotTok mod totalSlots
      let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
      var g0 = 0.0'f32; var u0 = 0.0'f32; var g1 = 0.0'f32; var u1 = 0.0'f32

      when sharedIsQ8:
        if slot == topK:
          let sg = cast[ptr UncheckedArray[uint8]](shGate)
          let su = cast[ptr UncheckedArray[uint8]](shUp)
          let sBlocks = nCols div 32'i32
          let sStride = int64(sBlocks) * 34'i64
          let rb0 = int64(row0) * sStride
          let rb1 = if hasR1: int64(row1) * sStride else: rb0
          g0 = q8_0RowDot(sg, xRow, rb0, sBlocks, lane, 32'i32)
          u0 = q8_0RowDot(su, xRow, rb0, sBlocks, lane, 32'i32)
          if hasR1:
            g1 = q8_0RowDot(sg, xRow, rb1, sBlocks, lane, 32'i32)
            u1 = q8_0RowDot(su, xRow, rb1, sBlocks, lane, 32'i32)
          let rg0 = warpReduceSum(g0); let ru0 = warpReduceSum(u0)
          let rg1 = warpReduceSum(g1); let ru1 = warpReduceSum(u1)
          if lane == 0'i32:
            let dst = cast[ptr UncheckedArray[cfloat]](interOut)
            let ob = (tok * totalSlots + slot) * expertRows
            dst[ob + row0] = (rg0 / (1.0'f32 + hippoExpf(-rg0))) * ru0
            if hasR1:
              dst[ob + row1] = (rg1 / (1.0'f32 + hippoExpf(-rg1))) * ru1
          return

      var gw, uw: ptr UncheckedArray[uint8]
      if slot < topK:
        let eidx = cast[ptr UncheckedArray[int32]](indicesData)[tok * topK + slot]
        gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
        uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
      else:
        gw = cast[ptr UncheckedArray[uint8]](shGate)
        uw = cast[ptr UncheckedArray[uint8]](shUp)

      let nBlocks = nCols div 256'i32
      let rowBytes = int64(nBlocks) * 144'i64
      let blkPar = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let subLane2 = lane and 3'i32
      let qOff2 = int64(sub2 * 32'i32 + subLane2 * 8'i32)
      let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
      let rb0 = int64(row0) * rowBytes + int64(blkPar) * 144'i64
      let rb1 = if hasR1: int64(row1) * rowBytes + int64(blkPar) * 144'i64 else: rb0
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let blkOff = int64(blkIdx) * 144'i64
        let xb = (blkIdx + blkPar) * 256'i32 + xOff2
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        loadX4(xRow, xb, x0, x1, x2, x3)
        loadX4(xRow, xb + 4'i32, x4, x5, x6, x7)
        loadX4(xRow, xb + 32'i32, x8, x9, x10, x11)
        loadX4(xRow, xb + 36'i32, x12, x13, x14, x15)
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let xHi = ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15))
        template doRowPair(rb: int64, ga, ua: var cfloat) =
          block:
            let bs = rb + blkOff
            template finQ4(ddm, sw0, sw1, sw2, qa, qb: uint32, accOut: var cfloat) =
              let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
              let dMin = hippoHalfToFloat(uint16(ddm shr 16))
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
              let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                        hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                        hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                        hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                        hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                        hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                        hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6, cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
              let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x8,
                        hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x9,
                        hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x10,
                        hippoFmaf(cfloat(qa shr 28'u32), x11,
                        hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x12,
                        hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x13,
                        hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x14, cfloat(qb shr 28'u32) * x15)))))))
              accOut = hippoFmaf(dAll * cfloat(sc0), sLo,
                       hippoFmaf(-(dMin * cfloat(mn0)), xLo,
                       hippoFmaf(dAll * cfloat(sc1), sHi,
                       hippoFmaf(-(dMin * cfloat(mn1)), xHi, accOut))))
            when declared(hippoLoadU64Aligned):
              let ah0 = hippoLoadU64Aligned(addr gw[bs]); let ah1 = hippoLoadU64Aligned(addr gw[bs + 8'i64])
              let aq64 = hippoLoadU64Aligned(addr gw[bs + 16'i64 + qOff2])
              let bh0 = hippoLoadU64Aligned(addr uw[bs]); let bh1 = hippoLoadU64Aligned(addr uw[bs + 8'i64])
              let bq64 = hippoLoadU64Aligned(addr uw[bs + 16'i64 + qOff2])
              finQ4(uint32(ah0 and 0xFFFFFFFF'u64), uint32(ah0 shr 32'u64),
                    uint32(ah1 and 0xFFFFFFFF'u64), uint32(ah1 shr 32'u64),
                    uint32(aq64 and 0xFFFFFFFF'u64), uint32(aq64 shr 32'u64), ga)
              finQ4(uint32(bh0 and 0xFFFFFFFF'u64), uint32(bh0 shr 32'u64),
                    uint32(bh1 and 0xFFFFFFFF'u64), uint32(bh1 shr 32'u64),
                    uint32(bq64 and 0xFFFFFFFF'u64), uint32(bq64 shr 32'u64), ua)
            elif declared(hippoLoadU64):
              let ah0 = hippoLoadU64(addr gw[bs]); let ah1 = hippoLoadU64(addr gw[bs + 8'i64])
              let aq64 = hippoLoadU64(addr gw[bs + 16'i64 + qOff2])
              let bh0 = hippoLoadU64(addr uw[bs]); let bh1 = hippoLoadU64(addr uw[bs + 8'i64])
              let bq64 = hippoLoadU64(addr uw[bs + 16'i64 + qOff2])
              finQ4(uint32(ah0 and 0xFFFFFFFF'u64), uint32(ah0 shr 32'u64),
                    uint32(ah1 and 0xFFFFFFFF'u64), uint32(ah1 shr 32'u64),
                    uint32(aq64 and 0xFFFFFFFF'u64), uint32(aq64 shr 32'u64), ga)
              finQ4(uint32(bh0 and 0xFFFFFFFF'u64), uint32(bh0 shr 32'u64),
                    uint32(bh1 and 0xFFFFFFFF'u64), uint32(bh1 shr 32'u64),
                    uint32(bq64 and 0xFFFFFFFF'u64), uint32(bq64 shr 32'u64), ua)
            else:
              finQ4(hippoLoadU32(addr gw[bs]), hippoLoadU32(addr gw[bs + 4'i64]),
                    hippoLoadU32(addr gw[bs + 8'i64]), hippoLoadU32(addr gw[bs + 12'i64]),
                    hippoLoadU32(addr gw[bs + 16'i64 + qOff2]), hippoLoadU32(addr gw[bs + 20'i64 + qOff2]), ga)
              finQ4(hippoLoadU32(addr uw[bs]), hippoLoadU32(addr uw[bs + 4'i64]),
                    hippoLoadU32(addr uw[bs + 8'i64]), hippoLoadU32(addr uw[bs + 12'i64]),
                    hippoLoadU32(addr uw[bs + 16'i64 + qOff2]), hippoLoadU32(addr uw[bs + 20'i64 + qOff2]), ua)
        doRowPair(rb0, g0, u0)
        doRowPair(rb1, g1, u1)
        blkIdx = blkIdx + 2'i32
      let rg0 = warpReduceSum(g0); let ru0 = warpReduceSum(u0)
      let rg1 = warpReduceSum(g1); let ru1 = warpReduceSum(u1)
      if lane == 0'i32:
        var g0v = rg0; var u0v = ru0
        var g1v = rg1; var u1v = ru1
        if dGateUp != nil and slot < topK:
          let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
          let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
          g0v = g0v + dArr[dBase + int64(row0)]
          u0v = u0v + dArr[dBase + int64(expertRows) + int64(row0)]
          if hasR1:
            g1v = g1v + dArr[dBase + int64(row1)]
            u1v = u1v + dArr[dBase + int64(expertRows) + int64(row1)]
        elif dShGateUp != nil and slot == topK:
          let dArr = cast[ptr UncheckedArray[cfloat]](dShGateUp)
          let dBase = int64(tok) * int64(expertRows * 2'i32)
          g0v = g0v + dArr[dBase + int64(row0)]
          u0v = u0v + dArr[dBase + int64(expertRows) + int64(row0)]
          if hasR1:
            g1v = g1v + dArr[dBase + int64(row1)]
            u1v = u1v + dArr[dBase + int64(expertRows) + int64(row1)]
        let dst = cast[ptr UncheckedArray[cfloat]](interOut)
        let ob = (tok * totalSlots + slot) * expertRows
        dst[ob + row0] = (g0v / (1.0'f32 + hippoExpf(-g0v))) * u0v
        if hasR1:
          dst[ob + row1] = (g1v / (1.0'f32 + hippoExpf(-g1v))) * u1v

  proc moeGateUpSiluWithShQ6K2RowKernel(interOut, xData: ptr cfloat,
                                        gateExps, upExps, shGate, shUp: ptr uint8,
                                        indicesData: ptr int32,
                                        nCols, expertRows, topK: cint,
                                        gateSliceBytes, upSliceBytes: int64,
                                        dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
    ## 2-rows-per-warp Q6_K MoE Gate+Up+SiLU (even nBlocks, B>=2): halves xRow loads.
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= expertRows:
      return
    let row1 = row0 + 1'i32
    let hasR1 = row1 < expertRows
    let totalSlots = topK + 1'i32
    let slotTok = cint(blockIdx.y)
    let tok = slotTok div totalSlots
    let slot = slotTok mod totalSlots
    var gw, uw: ptr UncheckedArray[uint8]
    if slot < topK:
      let eidx = cast[ptr UncheckedArray[int32]](indicesData)[tok * topK + slot]
      gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
      uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
    else:
      gw = cast[ptr UncheckedArray[uint8]](shGate)
      uw = cast[ptr UncheckedArray[uint8]](shUp)
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    let nBlocks = nCols div 256'i32
    let rowBytes = int64(nBlocks) * 210'i64
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let rb0 = int64(row0) * rowBytes + int64(blkPar) * 210'i64
    let rb1 = if hasR1: int64(row1) * rowBytes + int64(blkPar) * 210'i64 else: rb0
    var g0 = 0.0'f32; var u0 = 0.0'f32; var g1 = 0.0'f32; var u1 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let blkOff = int64(blkIdx) * 210'i64
      let xb = (blkIdx + blkPar) * 256'i32 + half * 128'i32 + lOff
      var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
      loadX4(xRow, xb, x0, x1, x2, x3)
      loadX4(xRow, xb + 32'i32, x4, x5, x6, x7)
      loadX4(xRow, xb + 64'i32, x8, x9, x10, x11)
      loadX4(xRow, xb + 96'i32, x12, x13, x14, x15)
      template doQ6(wPtr: ptr UncheckedArray[uint8], rb: int64, accOut: var cfloat) =
        block:
          let bs = rb + blkOff
          let ql0w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + lOff)])
          let ql1w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
          let qhw = hippoLoadU32(addr wPtr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
          let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
          let sc0 = cfloat(cast[int8](wPtr[scBase]))
          let sc1 = cfloat(cast[int8](wPtr[scBase + 2]))
          let sc2 = cfloat(cast[int8](wPtr[scBase + 4]))
          let sc3 = cfloat(cast[int8](wPtr[scBase + 6]))
          let dScale = hippoHalfToFloat(uint16(wPtr[bs + 208]) or (uint16(wPtr[bs + 209]) shl 8))
          var sum0 = 0.0'f32; var sum1 = 0.0'f32; var sum2 = 0.0'f32; var sum3 = 0.0'f32
          template qa(sh: uint32, xa, xb2, xc, xd: cfloat) =
            let a0 = (ql0w shr sh) and 0xFF'u32
            let a1 = (ql1w shr sh) and 0xFF'u32
            let ah = (qhw shr sh) and 0xFF'u32
            sum0 = hippoFmaf(cfloat(cint((a0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32), xa, sum0)
            sum1 = hippoFmaf(cfloat(cint((a1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32), xb2, sum1)
            sum2 = hippoFmaf(cfloat(cint((a0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32), xc, sum2)
            sum3 = hippoFmaf(cfloat(cint((a1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32), xd, sum3)
          qa(0'u32, x0, x4, x8, x12)
          qa(8'u32, x1, x5, x9, x13)
          qa(16'u32, x2, x6, x10, x14)
          qa(24'u32, x3, x7, x11, x15)
          accOut = hippoFmaf(dScale, hippoFmaf(sc0, sum0, hippoFmaf(sc1, sum1, hippoFmaf(sc2, sum2, sc3 * sum3))), accOut)
      doQ6(gw, rb0, g0); doQ6(uw, rb0, u0)
      doQ6(gw, rb1, g1); doQ6(uw, rb1, u1)
      blkIdx = blkIdx + 2'i32
    let rg0 = warpReduceSum(g0); let ru0 = warpReduceSum(u0)
    let rg1 = warpReduceSum(g1); let ru1 = warpReduceSum(u1)
    if lane == 0'i32:
      var g0v = rg0; var u0v = ru0
      var g1v = rg1; var u1v = ru1
      if dGateUp != nil and slot < topK:
        let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
        let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
        g0v = g0v + dArr[dBase + int64(row0)]
        u0v = u0v + dArr[dBase + int64(expertRows) + int64(row0)]
        if hasR1:
          g1v = g1v + dArr[dBase + int64(row1)]
          u1v = u1v + dArr[dBase + int64(expertRows) + int64(row1)]
      elif dShGateUp != nil and slot == topK:
        let dArr = cast[ptr UncheckedArray[cfloat]](dShGateUp)
        let dBase = int64(tok) * int64(expertRows * 2'i32)
        g0v = g0v + dArr[dBase + int64(row0)]
        u0v = u0v + dArr[dBase + int64(expertRows) + int64(row0)]
        if hasR1:
          g1v = g1v + dArr[dBase + int64(row1)]
          u1v = u1v + dArr[dBase + int64(expertRows) + int64(row1)]
      let dst = cast[ptr UncheckedArray[cfloat]](interOut)
      let ob = (tok * totalSlots + slot) * expertRows
      dst[ob + row0] = (g0v / (1.0'f32 + hippoExpf(-g0v))) * u0v
      if hasR1:
        dst[ob + row1] = (g1v / (1.0'f32 + hippoExpf(-g1v))) * u1v

  defineMoeGateUpQ4K2RowKernel(moeGateUpSiluWithShQ4K2RowKernel, false)
  defineMoeGateUpQ4K2RowKernel(moeGateUpWithShQ4K_Q8_0_2RowKernel, true)

template defineMoeGateUpWithShMixedKernel(procName: untyped,
                                          rBlockElems: static int, rBlockBytes: static int,
                                          rUseDual: static bool, rDotExpr: untyped,
                                          sBlockElems: static int, sBlockBytes: static int,
                                          sUseDual: static bool, sDotExpr: untyped) =
  proc procName(interOut, xData: ptr cfloat,
                gateExps, upExps, shGate, shUp: ptr uint8,
                indicesData: ptr int32,
                nCols, expertRows, topK: cint,
                gateSliceBytes, upSliceBytes: int64,
                dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
    ## Mixed-quant fused MoE routed (rDotExpr) + shared expert (sDotExpr, slot == topK) Gate+Up+SiLU.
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
    let xRow = cast[ptr UncheckedArray[cfloat]](addr cast[ptr UncheckedArray[cfloat]](xData)[tok * nCols])
    var gAcc = 0.0'f32
    var uAcc = 0.0'f32
    if slot < topK:
      let eidx = cast[ptr UncheckedArray[int32]](indicesData)[tok * topK + slot]
      let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
      let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
      let nBlocks = nCols div rBlockElems.cint
      let rowBase = int64(row) * int64(nBlocks) * int64(rBlockBytes)
      when rUseDual:
        rDotExpr(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
      else:
        gAcc = rDotExpr(gw, xRow, rowBase, nBlocks, lane, laneStride)
        uAcc = rDotExpr(uw, xRow, rowBase, nBlocks, lane, laneStride)
    else:
      let gw = cast[ptr UncheckedArray[uint8]](shGate)
      let uw = cast[ptr UncheckedArray[uint8]](shUp)
      let nBlocks = nCols div sBlockElems.cint
      let rowBase = int64(row) * int64(nBlocks) * int64(sBlockBytes)
      when sUseDual:
        sDotExpr(gw, uw, xRow, rowBase, rowBase, nBlocks, lane, laneStride, gAcc, uAcc)
      else:
        gAcc = sDotExpr(gw, xRow, rowBase, nBlocks, lane, laneStride)
        uAcc = sDotExpr(uw, xRow, rowBase, nBlocks, lane, laneStride)
    when HippoWarpSize >= 32:
      gAcc = warpReduceSum(gAcc)
      uAcc = warpReduceSum(uAcc)
    if lane == 0'i32:
      if dGateUp != nil and slot < topK:
        let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
        let dBase = int64(tok * topK + slot) * int64(expertRows * 2'i32)
        gAcc = gAcc + dArr[dBase + int64(row)]
        uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
      elif dShGateUp != nil and slot == topK:
        let dArr = cast[ptr UncheckedArray[cfloat]](dShGateUp)
        let dBase = int64(tok) * int64(expertRows * 2'i32)
        gAcc = gAcc + dArr[dBase + int64(row)]
        uAcc = uAcc + dArr[dBase + int64(expertRows) + int64(row)]
      let outIdx = (tok * totalSlots + slot) * expertRows + row
      cast[ptr UncheckedArray[cfloat]](interOut)[outIdx] =
        (gAcc / (1.0'f32 + hippoExpf(-gAcc))) * uAcc

defineMoeGateUpWithShMixedKernel(moeGateUpWithShQ4K_Q8_0Kernel, 256, 144, true, q4kDualRowDot, 32, 34, false, q8_0RowDot)
defineMoeGateUpWithShMixedKernel(moeGateUpWithShQ5K_Q8_0Kernel, 256, 176, true, q5kDualRowDot, 32, 34, false, q8_0RowDot)
defineMoeGateUpWithShMixedKernel(moeGateUpWithShQ4K_Q6KKernel, 256, 144, true, q4kDualRowDot, 256, 210, true, q6kDualRowDot)
defineMoeGateUpWithShMixedKernel(moeGateUpWithShQ5K_Q6KKernel, 256, 176, true, q5kDualRowDot, 256, 210, true, q6kDualRowDot)
defineMoeGateUpWithShMixedKernel(moeGateUpWithShQ6K_Q8_0Kernel, 256, 210, true, q6kDualRowDot, 32, 34, false, q8_0RowDot)
defineMoeGateUpWithShMixedKernel(moeGateUpWithShIQ4XS_Q8_0Kernel, 256, 136, true, iq4xsDualRowDot, 32, 34, false, q8_0RowDot)
defineMoeGateUpWithShMixedKernel(moeGateUpWithShIQ4XS_Q6KKernel, 256, 136, true, iq4xsDualRowDot, 256, 210, true, q6kDualRowDot)
defineMoeGateUpWithShMixedKernel(moeGateUpWithShIQ4XS_Q4KKernel, 256, 136, true, iq4xsDualRowDot, 256, 144, true, q4kDualRowDot)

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
defineMoeDownSumKernel(moeDownSumIQ4XSKernel, 256, 136, iq4xsRowDot)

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
defineMoeDownSumWithShKernel(moeDownSumWithShIQ4XSKernel, 256, 136, iq4xsRowDot)

when HippoWarpSize >= 32:
  template q6k512RowEval(wPtr: ptr UncheckedArray[uint8],
                         ql0Off, ql1Off, qhOff, scOff, dOff: int64,
                         x0, x1, x2, x3, x4, x5, x6, x7,
                         x8, x9, x10, x11, x12, x13, x14, x15: cfloat,
                         ew: cfloat, acc: var cfloat) =
    block:
      let ql0w = hippoLoadU32(addr wPtr[ql0Off])
      let ql1w = hippoLoadU32(addr wPtr[ql1Off])
      let qhw = hippoLoadU32(addr wPtr[qhOff])
      let sc0 = cfloat(cast[int8](wPtr[scOff]))
      let sc1 = cfloat(cast[int8](wPtr[scOff + 2'i64]))
      let sc2 = cfloat(cast[int8](wPtr[scOff + 4'i64]))
      let sc3 = cfloat(cast[int8](wPtr[scOff + 6'i64]))
      let dScale = hippoHalfToFloat(uint16(wPtr[dOff]) or (uint16(wPtr[dOff + 1'i64]) shl 8))
      var sum0 = 0.0'f32; var sum1 = 0.0'f32; var sum2 = 0.0'f32; var sum3 = 0.0'f32
      template qa(sh: uint32, xa, xb2, xc, xd: cfloat) =
        let a0 = (ql0w shr sh) and 0xFF'u32
        let a1 = (ql1w shr sh) and 0xFF'u32
        let ah = (qhw shr sh) and 0xFF'u32
        sum0 = hippoFmaf(cfloat(cint((a0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32), xa, sum0)
        sum1 = hippoFmaf(cfloat(cint((a1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32), xb2, sum1)
        sum2 = hippoFmaf(cfloat(cint((a0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32), xc, sum2)
        sum3 = hippoFmaf(cfloat(cint((a1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32), xd, sum3)
      qa(0'u32, x0, x4, x8, x12)
      qa(8'u32, x1, x5, x9, x13)
      qa(16'u32, x2, x6, x10, x14)
      qa(24'u32, x3, x7, x11, x15)
      let blkDot = hippoFmaf(sc0, sum0, hippoFmaf(sc1, sum1, hippoFmaf(sc2, sum2, sc3 * sum3)))
      acc = hippoFmaf(ew * dScale, blkDot, acc)

  template defineMoeDownQ6K512Kernel(procName: untyped, sharedIsQ8: static bool) =
    proc procName(dstOut, interData: ptr cfloat,
                  downExps, shDown: ptr uint8,
                  indicesData: ptr int32, weightsData: ptr cfloat,
                  outRows, topK: cint, downSliceBytes: int64) {.hippoGlobal.} =
      ## 1-row-per-warp hoisted expertCols==512 (nBlocks==2) Q6_K MoE Down+Shared for B=1.
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= outRows:
        return
      let tok = cint(blockIdx.y)
      let totalSlots = topK + 1'i32
      let indices = cast[ptr UncheckedArray[int32]](indicesData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let downBase = cast[ptr UncheckedArray[uint8]](downExps)
      let interArr = cast[ptr UncheckedArray[cfloat]](interData)
      let half = lane shr 4'i32
      let sub = (lane shr 3'i32) and 1'i32
      let blkPar = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      let rowBlkOff = int64(row) * 420'i64 + int64(blkPar) * 210'i64
      let ql0Off = rowBlkOff + int64(half * 64'i32 + lOff)
      let ql1Off = ql0Off + 32'i64
      let qhOff = rowBlkOff + 128'i64 + int64(half * 32'i32 + lOff)
      let scOff = rowBlkOff + 192'i64 + int64(half * 8'i32 + sub)
      let dOff = rowBlkOff + 208'i64
      let xb = blkPar * 256'i32 + half * 128'i32 + lOff

      var totalAcc = 0.0'f32
      var slot = 0'i32
      while slot < topK:
        let eidx = indices[tok * topK + slot]
        let ew = weights[tok * totalSlots + slot]
        let wPtr = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
        let xBase = (tok * totalSlots + slot) * 512'i32 + xb
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        loadX4(interArr, xBase, x0, x1, x2, x3)
        loadX4(interArr, xBase + 32'i32, x4, x5, x6, x7)
        loadX4(interArr, xBase + 64'i32, x8, x9, x10, x11)
        loadX4(interArr, xBase + 96'i32, x12, x13, x14, x15)
        q6k512RowEval(wPtr, ql0Off, ql1Off, qhOff, scOff, dOff,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, ew, totalAcc)
        slot = slot + 1'i32

      let shW = weights[tok * totalSlots + topK]
      let shDw = cast[ptr UncheckedArray[uint8]](shDown)
      when sharedIsQ8:
        let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * 512'i32])
        let shDot = q8_0RowDot(shDw, shX, int64(row) * 16'i64 * 34'i64, 16'i32, lane, 32'i32)
        totalAcc = hippoFmaf(shW, shDot, totalAcc)
      else:
        let sxBase = (tok * totalSlots + topK) * 512'i32 + xb
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        loadX4(interArr, sxBase, x0, x1, x2, x3)
        loadX4(interArr, sxBase + 32'i32, x4, x5, x6, x7)
        loadX4(interArr, sxBase + 64'i32, x8, x9, x10, x11)
        loadX4(interArr, sxBase + 96'i32, x12, x13, x14, x15)
        q6k512RowEval(shDw, ql0Off, ql1Off, qhOff, scOff, dOff,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, shW, totalAcc)

      totalAcc = warpReduceSum(totalAcc)
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](dstOut)[tok * outRows + row] = totalAcc

  template defineMoeDownQ6K_2Row512Kernel(procName: untyped, sharedIsQ8: static bool) =
    proc procName(dstOut, interData: ptr cfloat,
                  downExps, shDown: ptr uint8,
                  indicesData: ptr int32, weightsData: ptr cfloat,
                  outRows, topK: cint, downSliceBytes: int64) {.hippoGlobal.} =
      ## 2-rows-per-warp hoisted expertCols==512 (nBlocks==2) Q6_K MoE Down+Shared for B>=2.
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= outRows:
        return
      let row1 = row0 + 1'i32
      let hasR1 = row1 < outRows
      let tok = cint(blockIdx.y)
      let totalSlots = topK + 1'i32
      let indices = cast[ptr UncheckedArray[int32]](indicesData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let downBase = cast[ptr UncheckedArray[uint8]](downExps)
      let interArr = cast[ptr UncheckedArray[cfloat]](interData)
      let half = lane shr 4'i32
      let sub = (lane shr 3'i32) and 1'i32
      let blkPar = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      let r0Blk = int64(row0) * 420'i64 + int64(blkPar) * 210'i64
      let r1Blk = if hasR1: int64(row1) * 420'i64 + int64(blkPar) * 210'i64 else: r0Blk
      let ql0_0 = r0Blk + int64(half * 64'i32 + lOff); let ql1_0 = ql0_0 + 32'i64
      let qh_0 = r0Blk + 128'i64 + int64(half * 32'i32 + lOff)
      let sc_0 = r0Blk + 192'i64 + int64(half * 8'i32 + sub); let d_0 = r0Blk + 208'i64
      let ql0_1 = r1Blk + int64(half * 64'i32 + lOff); let ql1_1 = ql0_1 + 32'i64
      let qh_1 = r1Blk + 128'i64 + int64(half * 32'i32 + lOff)
      let sc_1 = r1Blk + 192'i64 + int64(half * 8'i32 + sub); let d_1 = r1Blk + 208'i64
      let xb = blkPar * 256'i32 + half * 128'i32 + lOff

      var acc0 = 0.0'f32; var acc1 = 0.0'f32
      var slot = 0'i32
      while slot < topK:
        let eidx = indices[tok * topK + slot]
        let ew = weights[tok * totalSlots + slot]
        let wPtr = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
        let xBase = (tok * totalSlots + slot) * 512'i32 + xb
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        loadX4(interArr, xBase, x0, x1, x2, x3)
        loadX4(interArr, xBase + 32'i32, x4, x5, x6, x7)
        loadX4(interArr, xBase + 64'i32, x8, x9, x10, x11)
        loadX4(interArr, xBase + 96'i32, x12, x13, x14, x15)
        q6k512RowEval(wPtr, ql0_0, ql1_0, qh_0, sc_0, d_0,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, ew, acc0)
        q6k512RowEval(wPtr, ql0_1, ql1_1, qh_1, sc_1, d_1,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, ew, acc1)
        slot = slot + 1'i32

      let shW = weights[tok * totalSlots + topK]
      let shDw = cast[ptr UncheckedArray[uint8]](shDown)
      when sharedIsQ8:
        let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * 512'i32])
        let shRow0 = int64(row0) * 16'i64 * 34'i64
        let shRow1 = if hasR1: int64(row1) * 16'i64 * 34'i64 else: shRow0
        acc0 = hippoFmaf(shW, q8_0RowDot(shDw, shX, shRow0, 16'i32, lane, 32'i32), acc0)
        acc1 = hippoFmaf(shW, q8_0RowDot(shDw, shX, shRow1, 16'i32, lane, 32'i32), acc1)
      else:
        let sxBase = (tok * totalSlots + topK) * 512'i32 + xb
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        loadX4(interArr, sxBase, x0, x1, x2, x3)
        loadX4(interArr, sxBase + 32'i32, x4, x5, x6, x7)
        loadX4(interArr, sxBase + 64'i32, x8, x9, x10, x11)
        loadX4(interArr, sxBase + 96'i32, x12, x13, x14, x15)
        q6k512RowEval(shDw, ql0_0, ql1_0, qh_0, sc_0, d_0,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, shW, acc0)
        q6k512RowEval(shDw, ql0_1, ql1_1, qh_1, sc_1, d_1,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, shW, acc1)

      let r0 = warpReduceSum(acc0)
      let r1 = warpReduceSum(acc1)
      if lane == 0'i32:
        let dst = cast[ptr UncheckedArray[cfloat]](dstOut)
        dst[tok * outRows + row0] = r0
        if hasR1:
          dst[tok * outRows + row1] = r1

  defineMoeDownQ6K512Kernel(moeDownSumWithShQ6K512Kernel, false)
  defineMoeDownQ6K_2Row512Kernel(moeDownSumWithShQ6K_2Row512Kernel, false)
  defineMoeDownQ6K512Kernel(moeDownSumWithShQ6K_Q8_0_512Kernel, true)
  defineMoeDownQ6K_2Row512Kernel(moeDownSumWithShQ6K_Q8_0_2Row512Kernel, true)

  template q4k512RowEval(wPtr: ptr UncheckedArray[uint8], rBlk, qOff2: int64,
                         sub2: cint,
                         x0, x1, x2, x3, x4, x5, x6, x7,
                         x8, x9, x10, x11, x12, x13, x14, x15,
                         xLo, xHi, ew: cfloat, accOut: var cfloat) =
    block:
      when declared(hippoLoadU64Aligned):
        let hdr0 = hippoLoadU64Aligned(addr wPtr[rBlk])
        let hdr1 = hippoLoadU64Aligned(addr wPtr[rBlk + 8'i64])
        let q64 = hippoLoadU64Aligned(addr wPtr[rBlk + 16'i64 + qOff2])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      elif declared(hippoLoadU64):
        let hdr0 = hippoLoadU64(addr wPtr[rBlk])
        let hdr1 = hippoLoadU64(addr wPtr[rBlk + 8'i64])
        let q64 = hippoLoadU64(addr wPtr[rBlk + 16'i64 + qOff2])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      else:
        let ddm = hippoLoadU32(addr wPtr[rBlk]); let sw0 = hippoLoadU32(addr wPtr[rBlk + 4'i64])
        let sw1 = hippoLoadU32(addr wPtr[rBlk + 8'i64]); let sw2 = hippoLoadU32(addr wPtr[rBlk + 12'i64])
        let qa = hippoLoadU32(addr wPtr[rBlk + 16'i64 + qOff2]); let qb = hippoLoadU32(addr wPtr[rBlk + 20'i64 + qOff2])
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
      let sLo = hippoFmaf(cfloat(qa and 0x0F'u32), x0,
                hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
                hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
                hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
                hippoFmaf(cfloat(qb and 0x0F'u32), x4,
                hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
                hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6,
                          cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
      let sHi = hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x8,
                hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x9,
                hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x10,
                hippoFmaf(cfloat(qa shr 28'u32), x11,
                hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x12,
                hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x13,
                hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x14,
                          cfloat(qb shr 28'u32) * x15)))))))
      let blkDot = hippoFmaf(dAll * cfloat(sc0), sLo,
                   hippoFmaf(-(dMin * cfloat(mn0)), xLo,
                   hippoFmaf(dAll * cfloat(sc1), sHi, -(dMin * cfloat(mn1)) * xHi)))
      accOut = hippoFmaf(ew, blkDot, accOut)

  template defineMoeDownQ4K_2Row512Kernel(procName: untyped, sharedIsQ8: static bool) =
    proc procName(dstOut, interData: ptr cfloat, downExps, shDown: ptr uint8,
                  indicesData: ptr int32, weightsData: ptr cfloat,
                  outRows, topK: cint, downSliceBytes: int64) {.hippoGlobal.} =
      ## Hoisted expertCols==512 (nBlocks==2) 2-row Q4_K MoE Down sum with 2-block half-warp U64 loads.
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= outRows:
        return
      let row1 = row0 + 1'i32
      let hasR1 = row1 < outRows
      let tok = cint(blockIdx.y)
      let totalSlots = topK + 1'i32
      let indices = cast[ptr UncheckedArray[int32]](indicesData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let downBase = cast[ptr UncheckedArray[uint8]](downExps)
      let interArr = cast[ptr UncheckedArray[cfloat]](interData)
      let blkPar = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let subLane2 = lane and 3'i32
      let qOff2 = int64(sub2 * 32'i32 + subLane2 * 8'i32)
      let xb = blkPar * 256'i32 + sub2 * 64'i32 + subLane2 * 8'i32
      let r0Blk = int64(row0) * 288'i64 + int64(blkPar) * 144'i64
      let r1Blk = if hasR1: int64(row1) * 288'i64 + int64(blkPar) * 144'i64 else: r0Blk

      var acc0 = 0.0'f32; var acc1 = 0.0'f32
      var slot = 0'i32
      while slot < topK:
        let eidx = indices[tok * topK + slot]
        let ew = weights[tok * totalSlots + slot]
        let wPtr = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
        let xBase = (tok * totalSlots + slot) * 512'i32 + xb
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        loadX4(interArr, xBase, x0, x1, x2, x3)
        loadX4(interArr, xBase + 4'i32, x4, x5, x6, x7)
        loadX4(interArr, xBase + 32'i32, x8, x9, x10, x11)
        loadX4(interArr, xBase + 36'i32, x12, x13, x14, x15)
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let xHi = ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15))
        q4k512RowEval(wPtr, r0Blk, qOff2, sub2,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15,
                      xLo, xHi, ew, acc0)
        q4k512RowEval(wPtr, r1Blk, qOff2, sub2,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15,
                      xLo, xHi, ew, acc1)
        slot = slot + 1'i32

      let shW = weights[tok * totalSlots + topK]
      let shDw = cast[ptr UncheckedArray[uint8]](shDown)
      when sharedIsQ8:
        let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * 512'i32])
        let shRow0 = int64(row0) * 16'i64 * 34'i64
        let shRow1 = if hasR1: int64(row1) * 16'i64 * 34'i64 else: shRow0
        acc0 = hippoFmaf(shW, q8_0RowDot(shDw, shX, shRow0, 16'i32, lane, 32'i32), acc0)
        acc1 = hippoFmaf(shW, q8_0RowDot(shDw, shX, shRow1, 16'i32, lane, 32'i32), acc1)
      else:
        let sxBase = (tok * totalSlots + topK) * 512'i32 + xb
        var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
        loadX4(interArr, sxBase, x0, x1, x2, x3)
        loadX4(interArr, sxBase + 4'i32, x4, x5, x6, x7)
        loadX4(interArr, sxBase + 32'i32, x8, x9, x10, x11)
        loadX4(interArr, sxBase + 36'i32, x12, x13, x14, x15)
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        let xHi = ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15))
        q4k512RowEval(shDw, r0Blk, qOff2, sub2,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15,
                      xLo, xHi, shW, acc0)
        q4k512RowEval(shDw, r1Blk, qOff2, sub2,
                      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15,
                      xLo, xHi, shW, acc1)

      let r0 = warpReduceSum(acc0)
      let r1 = warpReduceSum(acc1)
      if lane == 0'i32:
        let dst = cast[ptr UncheckedArray[cfloat]](dstOut)
        dst[tok * outRows + row0] = r0
        if hasR1:
          dst[tok * outRows + row1] = r1

  defineMoeDownQ4K_2Row512Kernel(moeDownSumWithShQ4K_2Row512Kernel, false)
  defineMoeDownQ4K_2Row512Kernel(moeDownSumWithShQ4K_Q8_0_2Row512Kernel, true)

  template q5k512RowEval(wPtr: ptr UncheckedArray[uint8], rBlk, qOff2, hOff2: int64,
                         sub2: cint, shLo2, shHi2: uint32,
                         x0, x1, x2, x3, x4, x5, x6, x7,
                         x8, x9, x10, x11, x12, x13, x14, x15,
                         xLo, xHi, ew: cfloat, accOut: var cfloat) =
    block:
      when declared(hippoLoadU64Aligned):
        let hdr0 = hippoLoadU64Aligned(addr wPtr[rBlk]); let hdr1 = hippoLoadU64Aligned(addr wPtr[rBlk + 8'i64])
        let qh64 = hippoLoadU64Aligned(addr wPtr[rBlk + 16'i64 + hOff2])
        let q64 = hippoLoadU64Aligned(addr wPtr[rBlk + 48'i64 + qOff2])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
        let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      elif declared(hippoLoadU64):
        let hdr0 = hippoLoadU64(addr wPtr[rBlk]); let hdr1 = hippoLoadU64(addr wPtr[rBlk + 8'i64])
        let qh64 = hippoLoadU64(addr wPtr[rBlk + 16'i64 + hOff2])
        let q64 = hippoLoadU64(addr wPtr[rBlk + 48'i64 + qOff2])
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64); let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64); let sw2 = uint32(hdr1 shr 32'u64)
        let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
        let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
      else:
        let ddm = hippoLoadU32(addr wPtr[rBlk]); let sw0 = hippoLoadU32(addr wPtr[rBlk + 4'i64])
        let sw1 = hippoLoadU32(addr wPtr[rBlk + 8'i64]); let sw2 = hippoLoadU32(addr wPtr[rBlk + 12'i64])
        let qha = hippoLoadU32(addr wPtr[rBlk + 16'i64 + hOff2]); let qhb = hippoLoadU32(addr wPtr[rBlk + 20'i64 + hOff2])
        let qa = hippoLoadU32(addr wPtr[rBlk + 48'i64 + qOff2]); let qb = hippoLoadU32(addr wPtr[rBlk + 52'i64 + qOff2])
      let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(ddm shr 16))
      var sc0, mn0, sc1, mn1: uint32
      getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
      let sLo = hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), x0,
                hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x1,
                hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x2,
                hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), x3,
                hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), x4,
                hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), x5,
                hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), x6,
                          cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)) * x7)))))))
      let sHi = hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), x8,
                hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x9,
                hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x10,
                hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), x11,
                hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), x12,
                hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), x13,
                hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), x14,
                          cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)) * x15)))))))
      let blkDot = hippoFmaf(dAll * cfloat(sc0), sLo,
                   hippoFmaf(-(dMin * cfloat(mn0)), xLo,
                   hippoFmaf(dAll * cfloat(sc1), sHi, -(dMin * cfloat(mn1)) * xHi)))
      accOut = hippoFmaf(ew, blkDot, accOut)

  proc moeDownSumWithShQ5K_Q8_0_512Kernel(dstOut, interData: ptr cfloat,
                                          downExps, shDown: ptr uint8,
                                          indicesData: ptr int32, weightsData: ptr cfloat,
                                          outRows, topK: cint, downSliceBytes: int64) {.hippoGlobal.} =
    ## Hoisted expertCols==512 (nBlocks==2) 1-row Q5_K routed + Q8_0 shared MoE Down sum for B=1 (UD-Q4_K_XL).
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    if row >= outRows:
      return
    let tok = cint(blockIdx.y)
    let totalSlots = topK + 1'i32
    let indices = cast[ptr UncheckedArray[int32]](indicesData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let downBase = cast[ptr UncheckedArray[uint8]](downExps)
    let interArr = cast[ptr UncheckedArray[cfloat]](interData)
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = int64(sub2 * 32'i32 + subLane2 * 8'i32)
    let hOff2 = int64(subLane2 * 8'i32)
    let xb = blkPar * 256'i32 + sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    let rBlk = int64(row) * 352'i64 + int64(blkPar) * 176'i64

    var totalAcc = 0.0'f32
    var slot = 0'i32
    while slot < topK:
      let eidx = indices[tok * topK + slot]
      let ew = weights[tok * totalSlots + slot]
      let wPtr = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
      let xBase = (tok * totalSlots + slot) * 512'i32 + xb
      var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
      loadX4(interArr, xBase, x0, x1, x2, x3)
      loadX4(interArr, xBase + 4'i32, x4, x5, x6, x7)
      loadX4(interArr, xBase + 32'i32, x8, x9, x10, x11)
      loadX4(interArr, xBase + 36'i32, x12, x13, x14, x15)
      let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
      let xHi = ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15))
      q5k512RowEval(wPtr, rBlk, qOff2, hOff2, sub2, shLo2, shHi2,
                    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15,
                    xLo, xHi, ew, totalAcc)
      slot = slot + 1'i32

    let shW = weights[tok * totalSlots + topK]
    let shDw = cast[ptr UncheckedArray[uint8]](shDown)
    let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * 512'i32])
    totalAcc = hippoFmaf(shW, q8_0RowDot(shDw, shX, int64(row) * 16'i64 * 34'i64, 16'i32, lane, 32'i32), totalAcc)
    totalAcc = warpReduceSum(totalAcc)
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](dstOut)[tok * outRows + row] = totalAcc

  proc moeDownSumWithShQ5K_Q8_0_2Row512Kernel(dstOut, interData: ptr cfloat,
                                              downExps, shDown: ptr uint8,
                                              indicesData: ptr int32, weightsData: ptr cfloat,
                                              outRows, topK: cint, downSliceBytes: int64) {.hippoGlobal.} =
    ## Hoisted expertCols==512 (nBlocks==2) 2-rows-per-warp Q5_K routed + Q8_0 shared MoE Down sum for B>=2.
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
    if row0 >= outRows:
      return
    let row1 = row0 + 1'i32
    let hasR1 = row1 < outRows
    let tok = cint(blockIdx.y)
    let totalSlots = topK + 1'i32
    let indices = cast[ptr UncheckedArray[int32]](indicesData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let downBase = cast[ptr UncheckedArray[uint8]](downExps)
    let interArr = cast[ptr UncheckedArray[cfloat]](interData)
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = int64(sub2 * 32'i32 + subLane2 * 8'i32)
    let hOff2 = int64(subLane2 * 8'i32)
    let xb = blkPar * 256'i32 + sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    let r0Blk = int64(row0) * 352'i64 + int64(blkPar) * 176'i64
    let r1Blk = if hasR1: int64(row1) * 352'i64 + int64(blkPar) * 176'i64 else: r0Blk

    var acc0 = 0.0'f32; var acc1 = 0.0'f32
    var slot = 0'i32
    while slot < topK:
      let eidx = indices[tok * topK + slot]
      let ew = weights[tok * totalSlots + slot]
      let wPtr = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
      let xBase = (tok * totalSlots + slot) * 512'i32 + xb
      var x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15: cfloat
      loadX4(interArr, xBase, x0, x1, x2, x3)
      loadX4(interArr, xBase + 4'i32, x4, x5, x6, x7)
      loadX4(interArr, xBase + 32'i32, x8, x9, x10, x11)
      loadX4(interArr, xBase + 36'i32, x12, x13, x14, x15)
      let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
      let xHi = ((x8 + x9) + (x10 + x11)) + ((x12 + x13) + (x14 + x15))
      q5k512RowEval(wPtr, r0Blk, qOff2, hOff2, sub2, shLo2, shHi2,
                    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15,
                    xLo, xHi, ew, acc0)
      q5k512RowEval(wPtr, r1Blk, qOff2, hOff2, sub2, shLo2, shHi2,
                    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15,
                    xLo, xHi, ew, acc1)
      slot = slot + 1'i32

    let shW = weights[tok * totalSlots + topK]
    let shDw = cast[ptr UncheckedArray[uint8]](shDown)
    let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * 512'i32])
    let shRow0 = int64(row0) * 16'i64 * 34'i64
    let shRow1 = if hasR1: int64(row1) * 16'i64 * 34'i64 else: shRow0
    acc0 = hippoFmaf(shW, q8_0RowDot(shDw, shX, shRow0, 16'i32, lane, 32'i32), acc0)
    acc1 = hippoFmaf(shW, q8_0RowDot(shDw, shX, shRow1, 16'i32, lane, 32'i32), acc1)
    let r0 = warpReduceSum(acc0)
    let r1 = warpReduceSum(acc1)
    if lane == 0'i32:
      let dst = cast[ptr UncheckedArray[cfloat]](dstOut)
      dst[tok * outRows + row0] = r0
      if hasR1:
        dst[tok * outRows + row1] = r1

template defineMoeDownSumWithShMixedKernel(procName: untyped,
                                           rBlockElems: static int, rBlockBytes: static int, rDotExpr: untyped,
                                           sBlockElems: static int, sBlockBytes: static int, sDotExpr: untyped) =
  proc procName(dstOut, interData: ptr cfloat,
                downExps, shDown: ptr uint8,
                indicesData: ptr int32,
                weightsData: ptr cfloat,
                expertCols, outRows, topK: cint,
                downSliceBytes: int64) {.hippoGlobal.} =
    ## Mixed-quant fused MoE routed (rDotExpr) + shared expert (sDotExpr, slot == topK) Down sum.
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
    let rBlocks = expertCols div rBlockElems.cint
    let rRowBase = int64(row) * int64(rBlocks) * int64(rBlockBytes)

    var totalAcc = 0.0'f32
    var slot = 0'i32
    while slot < topK:
      let eidx = indices[tok * topK + slot]
      let ew = weights[tok * totalSlots + slot]
      let dw = cast[ptr UncheckedArray[uint8]](addr downBase[int64(eidx) * downSliceBytes])
      let xRow = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + slot) * expertCols])
      let dot = rDotExpr(dw, xRow, rRowBase, rBlocks, lane, laneStride)
      totalAcc = hippoFmaf(ew, dot, totalAcc)
      slot = slot + 1'i32

    let shW = weights[tok * totalSlots + topK]
    let shDw = cast[ptr UncheckedArray[uint8]](shDown)
    let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * expertCols])
    let sBlocks = expertCols div sBlockElems.cint
    let sRowBase = int64(row) * int64(sBlocks) * int64(sBlockBytes)
    let shDot = sDotExpr(shDw, shX, sRowBase, sBlocks, lane, laneStride)
    totalAcc = hippoFmaf(shW, shDot, totalAcc)

    when HippoWarpSize >= 32:
      totalAcc = warpReduceSum(totalAcc)
    if lane == 0'i32:
      cast[ptr UncheckedArray[cfloat]](dstOut)[tok * outRows + row] = totalAcc

proc moeDownSumWithShQ6K_Q8_0_2RowKernel(dstOut, interData: ptr cfloat,
                                         downExps, shDown: ptr uint8,
                                         indicesData: ptr int32,
                                         weightsData: ptr cfloat,
                                         expertCols, outRows, topK: cint,
                                         downSliceBytes: int64) {.hippoGlobal.} =
  ## 2-rows-per-warp Q6_K routed + Q8_0 shared expert Down sum (hot path for UD-Q4_K_XL).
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
  let rBlocks = expertCols div 256'i32
  let rRowStride = int64(rBlocks) * 210'i64
  let rRowBase0 = int64(row0) * rRowStride
  let rRowBase1 = rRowBase0 + rRowStride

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
      q6kDualRowDot(dw, dw, xRow, rRowBase0, rRowBase1, rBlocks, lane, laneStride, d0, d1)
      totalAcc0 = hippoFmaf(ew, d0, totalAcc0)
      totalAcc1 = hippoFmaf(ew, d1, totalAcc1)
    else:
      let d0 = q6kRowDot(dw, xRow, rRowBase0, rBlocks, lane, laneStride)
      totalAcc0 = hippoFmaf(ew, d0, totalAcc0)
    slot = slot + 1'i32

  let shW = weights[tok * totalSlots + topK]
  let shDw = cast[ptr UncheckedArray[uint8]](shDown)
  let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * expertCols])
  let sBlocks = expertCols div 32'i32
  let sRowStride = int64(sBlocks) * 34'i64
  let sRowBase0 = int64(row0) * sRowStride
  let sd0 = q8_0RowDot(shDw, shX, sRowBase0, sBlocks, lane, laneStride)
  totalAcc0 = hippoFmaf(shW, sd0, totalAcc0)
  if hasRow1:
    let sd1 = q8_0RowDot(shDw, shX, sRowBase0 + sRowStride, sBlocks, lane, laneStride)
    totalAcc1 = hippoFmaf(shW, sd1, totalAcc1)

  when HippoWarpSize >= 32:
    totalAcc0 = warpReduceSum(totalAcc0)
    if hasRow1:
      totalAcc1 = warpReduceSum(totalAcc1)
  if lane == 0'i32:
    let dst = cast[ptr UncheckedArray[cfloat]](dstOut)
    dst[tok * outRows + row0] = totalAcc0
    if hasRow1:
      dst[tok * outRows + row1] = totalAcc1

proc moeDownSumWithShQ5K_Q8_0_2RowKernel(dstOut, interData: ptr cfloat,
                                         downExps, shDown: ptr uint8,
                                         indicesData: ptr int32,
                                         weightsData: ptr cfloat,
                                         expertCols, outRows, topK: cint,
                                         downSliceBytes: int64) {.hippoGlobal.} =
  ## 2-rows-per-warp Q5_K routed + Q8_0 shared expert Down sum (hot path for UD-Q4_K_XL L25..40).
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
  let rBlocks = expertCols div 256'i32
  let rRowStride = int64(rBlocks) * 176'i64
  let rRowBase0 = int64(row0) * rRowStride
  let rRowBase1 = rRowBase0 + rRowStride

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
      q5kDualRowDot(dw, dw, xRow, rRowBase0, rRowBase1, rBlocks, lane, laneStride, d0, d1)
      totalAcc0 = hippoFmaf(ew, d0, totalAcc0)
      totalAcc1 = hippoFmaf(ew, d1, totalAcc1)
    else:
      let d0 = q5kRowDot(dw, xRow, rRowBase0, rBlocks, lane, laneStride)
      totalAcc0 = hippoFmaf(ew, d0, totalAcc0)
    slot = slot + 1'i32

  let shW = weights[tok * totalSlots + topK]
  let shDw = cast[ptr UncheckedArray[uint8]](shDown)
  let shX = cast[ptr UncheckedArray[cfloat]](addr interArr[(tok * totalSlots + topK) * expertCols])
  let sBlocks = expertCols div 32'i32
  let sRowStride = int64(sBlocks) * 34'i64
  let sRowBase0 = int64(row0) * sRowStride
  let sd0 = q8_0RowDot(shDw, shX, sRowBase0, sBlocks, lane, laneStride)
  totalAcc0 = hippoFmaf(shW, sd0, totalAcc0)
  if hasRow1:
    let sd1 = q8_0RowDot(shDw, shX, sRowBase0 + sRowStride, sBlocks, lane, laneStride)
    totalAcc1 = hippoFmaf(shW, sd1, totalAcc1)

  when HippoWarpSize >= 32:
    totalAcc0 = warpReduceSum(totalAcc0)
    if hasRow1:
      totalAcc1 = warpReduceSum(totalAcc1)
  if lane == 0'i32:
    let dst = cast[ptr UncheckedArray[cfloat]](dstOut)
    dst[tok * outRows + row0] = totalAcc0
    if hasRow1:
      dst[tok * outRows + row1] = totalAcc1

defineMoeDownSumWithShMixedKernel(moeDownSumWithShQ6K_Q8_0Kernel, 256, 210, q6kRowDot, 32, 34, q8_0RowDot)
defineMoeDownSumWithShMixedKernel(moeDownSumWithShQ5K_Q8_0Kernel, 256, 176, q5kRowDot, 32, 34, q8_0RowDot)
defineMoeDownSumWithShMixedKernel(moeDownSumWithShQ4K_Q8_0Kernel, 256, 144, q4kRowDot, 32, 34, q8_0RowDot)
defineMoeDownSumWithShMixedKernel(moeDownSumWithShQ4K_Q6KKernel, 256, 144, q4kRowDot, 256, 210, q6kRowDot)
defineMoeDownSumWithShMixedKernel(moeDownSumWithShQ6K_Q4KKernel, 256, 210, q6kRowDot, 256, 144, q4kRowDot)
defineMoeDownSumWithShMixedKernel(moeDownSumWithShQ5K_Q6KKernel, 256, 176, q5kRowDot, 256, 210, q6kRowDot)
defineMoeDownSumWithShMixedKernel(moeDownSumWithShIQ4XS_Q8_0Kernel, 256, 136, iq4xsRowDot, 32, 34, q8_0RowDot)
defineMoeDownSumWithShMixedKernel(moeDownSumWithShIQ4XS_Q6KKernel, 256, 136, iq4xsRowDot, 256, 210, q6kRowDot)
defineMoeDownSumWithShMixedKernel(moeDownSumWithShIQ4XS_Q4KKernel, 256, 136, iq4xsRowDot, 256, 144, q4kRowDot)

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

when HippoWarpSize >= 32:
  proc sharedExpertGateAddVec4Kernel(dstData, shOutData, inpData, gateW: ptr cfloat,
                                     nEmb: cint) {.hippoGlobal.} =
    ## 1-barrier float4 vectorized dst[t, i] += shOut[t, i] * sigmoid(dot(inp[t], gateW)).
    var sWarp {.hippoShared.}: array[8, cfloat]
    let tok = cint(blockIdx.x)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let dst = cast[ptr UncheckedArray[cfloat]](dstData)
    let sh = cast[ptr UncheckedArray[cfloat]](shOutData)
    let inp = cast[ptr UncheckedArray[cfloat]](inpData)
    let gw = cast[ptr UncheckedArray[cfloat]](gateW)
    let base = tok * nEmb
    var dot = 0.0'f32
    var i = tid * 4'i32
    while i < nEmb:
      var a0, a1, a2, a3, b0, b1, b2, b3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr inp[base + i], a0, a1, a2, a3)
        hippoLoadF32x4(addr gw[i], b0, b1, b2, b3)
      else:
        a0 = inp[base + i]; a1 = inp[base + i + 1'i32]; a2 = inp[base + i + 2'i32]; a3 = inp[base + i + 3'i32]
        b0 = gw[i]; b1 = gw[i + 1'i32]; b2 = gw[i + 2'i32]; b3 = gw[i + 3'i32]
      dot = hippoFmaf(a0, b0, hippoFmaf(a1, b1, hippoFmaf(a2, b2, hippoFmaf(a3, b3, dot))))
      i = i + (GpuBlockSize * 4).cint
    dot = warpReduceSum(dot)
    if lane == 0'i32:
      sWarp[warpId] = dot
    hippoSyncthreads()
    var tot = if lane < 8'i32: sWarp[lane] else: 0.0'f32
    tot = hippoShfl(warpReduceSum(tot), 0'i32)
    let scale = 1.0'f32 / (1.0'f32 + hippoExpf(-tot))
    i = tid * 4'i32
    while i < nEmb:
      var s0, s1, s2, s3, d0, d1, d2, d3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr sh[base + i], s0, s1, s2, s3)
        hippoLoadF32x4(addr dst[base + i], d0, d1, d2, d3)
      else:
        s0 = sh[base + i]; s1 = sh[base + i + 1'i32]; s2 = sh[base + i + 2'i32]; s3 = sh[base + i + 3'i32]
        d0 = dst[base + i]; d1 = dst[base + i + 1'i32]; d2 = dst[base + i + 2'i32]; d3 = dst[base + i + 3'i32]
      dst[base + i + 0'i32] = hippoFmaf(s0, scale, d0)
      dst[base + i + 1'i32] = hippoFmaf(s1, scale, d1)
      dst[base + i + 2'i32] = hippoFmaf(s2, scale, d2)
      dst[base + i + 3'i32] = hippoFmaf(s3, scale, d3)
      i = i + (GpuBlockSize * 4).cint

proc gpuSharedExpertGateAdd*(dstData, shOutData, inpData, gateW: pointer,
                             nEmb, seqLen: int, stream: HippoStream) =
  ## Fuse shared expert sigmoid gating and accumulation into routed MoE output.
  let grid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dstData; var sPtr = shOutData; var iPtr = inpData; var gPtr = gateW
  var ne = nEmb.cint
  when HippoWarpSize >= 32:
    if (nEmb and 3) == 0:
      hippoLaunchKernel(sharedExpertGateAddVec4Kernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, sPtr, iPtr, gPtr, ne))
      return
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
                       topK, seqLen: int, stream: HippoStream,
                       dGateUp: pointer = nil) =
  ## Launch one fused kernel computing silu(gate_e * x + dGate) * (up_e * x + dUp) for all topK experts.
  if gateExps.qType != upExps.qType:
    raise newException(ValueError, "MoE gate/up expert quant mismatch: " &
      $gateExps.qType & " vs " & $upExps.qType)
  let grid = newDim3(((gateExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                     (topK * seqLen).uint32)
  let blk = when HippoWarpSize >= 32: newDim3(GpuBlockSize.uint32) else: newDim3(RowsPerBlock.uint32)
  var oPtr = interOut; var xPtr = x
  var gPtr = gateExps.buf.devPtr; var uPtr = upExps.buf.devPtr
  var idxPtr = indices; var dPtr = dGateUp
  var nc = gateExps.nCols.cint; var nr = gateExps.nRows.cint; var tk = topK.cint
  var gsb = gateExps.sliceBytes.int64; var usb = upExps.sliceBytes.int64
  case gateExps.qType
  of GgmlTypeQ4K:
    hippoLaunchKernel(moeGateUpSiluQ4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, dPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ5K:
    hippoLaunchKernel(moeGateUpSiluQ5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, dPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ6K:
    hippoLaunchKernel(moeGateUpSiluQ6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, dPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeQ8_0:
    hippoLaunchKernel(moeGateUpSiluQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, dPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeIQ4NL:
    hippoLaunchKernel(moeGateUpSiluIQ4NLKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, dPtr, nc, nr, tk, gsb, usb))
  of GgmlTypeIQ4XS:
    hippoLaunchKernel(moeGateUpSiluIQ4XSKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, idxPtr, dPtr, nc, nr, tk, gsb, usb))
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
  of GgmlTypeIQ4XS:
    hippoLaunchKernel(moeDownSumIQ4XSKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  else:
    raise newException(ValueError, "unsupported MoE down quant type: " & $downExps.qType)

proc canFuseMoeGateUpWithSh*(rType, sType: int32): bool =
  ## Return true when a fused routed+shared Gate+Up+SiLU kernel exists for (rType, sType).
  if rType == sType:
    return rType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0, GgmlTypeIQ4NL, GgmlTypeIQ4XS]
  (rType == GgmlTypeQ4K and sType in [GgmlTypeQ6K, GgmlTypeQ8_0]) or
    (rType == GgmlTypeQ5K and sType in [GgmlTypeQ6K, GgmlTypeQ8_0]) or
    (rType == GgmlTypeQ6K and sType == GgmlTypeQ8_0) or
    (rType == GgmlTypeIQ4XS and sType in [GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeQ8_0])

proc canFuseMoeDownWithSh*(rType, sType: int32): bool =
  ## Return true when a fused routed+shared Down+Reduce kernel exists for (rType, sType).
  if rType == sType:
    return rType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0, GgmlTypeIQ4NL, GgmlTypeIQ4XS]
  (rType == GgmlTypeQ4K and sType in [GgmlTypeQ6K, GgmlTypeQ8_0]) or
    (rType == GgmlTypeQ5K and sType in [GgmlTypeQ6K, GgmlTypeQ8_0]) or
    (rType == GgmlTypeQ6K and sType in [GgmlTypeQ4K, GgmlTypeQ8_0]) or
    (rType == GgmlTypeIQ4XS and sType in [GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeQ8_0])

proc canFuseMoeWithSh*(gateExps, upExps, downExps, shGate, shUp, shDown: GpuQuantMatrix): bool =
  ## Return true when routed + shared MoE can execute in the 3-launch fused WithSh path.
  shUp.buf.devPtr != nil and
    shGate.nRows == gateExps.nRows and
    gateExps.qType == upExps.qType and
    shGate.qType == shUp.qType and
    canFuseMoeGateUpWithSh(gateExps.qType, shGate.qType) and
    canFuseMoeDownWithSh(downExps.qType, shDown.qType)

proc gpuMoeGateUpSiluWithSh*(interOut, x, indices: pointer,
                             gateExps, upExps, shGate, shUp: GpuQuantMatrix,
                             topK, seqLen: int, stream: HippoStream,
                             dGateUp: pointer = nil, dShGateUp: pointer = nil) =
  ## Launch one fused kernel for routed topK experts plus shared expert (slot topK) Gate+Up+SiLU.
  if gateExps.qType != upExps.qType or shGate.qType != shUp.qType:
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
  var dPtr = dGateUp; var dShPtr = dShGateUp
  let rType = gateExps.qType
  let sType = shGate.qType
  if rType == sType:
    case rType
    of GgmlTypeQ4K:
      when HippoWarpSize >= 32:
        if ((gateExps.nCols div 256) and 1) == 0:
          let grid2 = newDim3(((gateExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                              ((topK + 1) * seqLen).uint32)
          hippoLaunchKernel(moeGateUpSiluWithShQ4K2RowKernel, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
          return
      hippoLaunchKernel(moeGateUpSiluWithShQ4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    of GgmlTypeQ5K:
      hippoLaunchKernel(moeGateUpSiluWithShQ5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    of GgmlTypeQ6K:
      when HippoWarpSize >= 32:
        if seqLen >= 2 and ((gateExps.nCols div 256) and 1) == 0:
          let grid2 = newDim3(((gateExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                              ((topK + 1) * seqLen).uint32)
          hippoLaunchKernel(moeGateUpSiluWithShQ6K2RowKernel, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
          return
      hippoLaunchKernel(moeGateUpSiluWithShQ6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    of GgmlTypeQ8_0:
      hippoLaunchKernel(moeGateUpSiluWithShQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    of GgmlTypeIQ4NL:
      hippoLaunchKernel(moeGateUpSiluWithShIQ4NLKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    of GgmlTypeIQ4XS:
      hippoLaunchKernel(moeGateUpSiluWithShIQ4XSKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    else:
      raise newException(ValueError, "unsupported MoE+shared gate/up quant type: " & $rType)
  elif rType == GgmlTypeQ4K and sType == GgmlTypeQ8_0:
    when HippoWarpSize >= 32:
      if ((gateExps.nCols div 256) and 1) == 0:
        let grid2 = newDim3(((gateExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                            ((topK + 1) * seqLen).uint32)
        hippoLaunchKernel(moeGateUpWithShQ4K_Q8_0_2RowKernel, gridDim = grid2, blockDim = blk, stream = stream,
                          args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
        return
    hippoLaunchKernel(moeGateUpWithShQ4K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  elif rType == GgmlTypeQ5K and sType == GgmlTypeQ8_0:
    hippoLaunchKernel(moeGateUpWithShQ5K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  elif rType == GgmlTypeQ4K and sType == GgmlTypeQ6K:
    hippoLaunchKernel(moeGateUpWithShQ4K_Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  elif rType == GgmlTypeQ5K and sType == GgmlTypeQ6K:
    hippoLaunchKernel(moeGateUpWithShQ5K_Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  elif rType == GgmlTypeQ6K and sType == GgmlTypeQ8_0:
    hippoLaunchKernel(moeGateUpWithShQ6K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ8_0:
    hippoLaunchKernel(moeGateUpWithShIQ4XS_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ6K:
    hippoLaunchKernel(moeGateUpWithShIQ4XS_Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ4K:
    hippoLaunchKernel(moeGateUpWithShIQ4XS_Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, idxPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  else:
    raise newException(ValueError, "unsupported mixed MoE+shared gate/up quant: " & $rType & " + " & $sType)

proc gpuMoeDownSumWithSh*(dstOut, interBuf, indices, weights: pointer,
                          downExps, shDown: GpuQuantMatrix,
                          topK, seqLen: int, stream: HippoStream) =
  ## Launch one fused kernel computing routed experts plus shared expert (slot topK) weighted down sum.
  let grid = newDim3(((downExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                     seqLen.uint32)
  let blk = when HippoWarpSize >= 32: newDim3(GpuBlockSize.uint32) else: newDim3(RowsPerBlock.uint32)
  var oPtr = dstOut; var iPtr = interBuf
  var dPtr = downExps.buf.devPtr; var sdPtr = shDown.buf.devPtr
  var idxPtr = indices; var wPtr = weights
  var nc = downExps.nCols.cint; var nr = downExps.nRows.cint; var tk = topK.cint
  var dsb = downExps.sliceBytes.int64
  let rType = downExps.qType
  let sType = shDown.qType
  if rType == sType:
    case rType
    of GgmlTypeQ4K:
      when HippoWarpSize >= 32:
        if downExps.nCols == 512:
          let grid2 = newDim3(((downExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                              seqLen.uint32)
          hippoLaunchKernel(moeDownSumWithShQ4K_2Row512Kernel, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nr, tk, dsb))
          return
      hippoLaunchKernel(moeDownSumWithShQ4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
    of GgmlTypeQ5K:
      hippoLaunchKernel(moeDownSumWithShQ5KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
    of GgmlTypeQ6K:
      when HippoWarpSize >= 32:
        if downExps.nCols == 512:
          if seqLen == 1:
            hippoLaunchKernel(moeDownSumWithShQ6K512Kernel, gridDim = grid, blockDim = blk, stream = stream,
                              args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nr, tk, dsb))
          else:
            let grid2 = newDim3(((downExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                                seqLen.uint32)
            hippoLaunchKernel(moeDownSumWithShQ6K_2Row512Kernel, gridDim = grid2, blockDim = blk, stream = stream,
                              args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nr, tk, dsb))
          return
      hippoLaunchKernel(moeDownSumWithShQ6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
    of GgmlTypeQ8_0:
      hippoLaunchKernel(moeDownSumWithShQ8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
    of GgmlTypeIQ4NL:
      hippoLaunchKernel(moeDownSumWithShIQ4NLKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
    of GgmlTypeIQ4XS:
      hippoLaunchKernel(moeDownSumWithShIQ4XSKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
    else:
      raise newException(ValueError, "unsupported MoE+shared down quant type: " & $rType)
  elif rType == GgmlTypeQ6K and sType == GgmlTypeQ8_0:
    when HippoWarpSize >= 32:
      if downExps.nCols == 512:
        if seqLen == 1:
          hippoLaunchKernel(moeDownSumWithShQ6K_Q8_0_512Kernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nr, tk, dsb))
        else:
          let grid2 = newDim3(((downExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                              seqLen.uint32)
          hippoLaunchKernel(moeDownSumWithShQ6K_Q8_0_2Row512Kernel, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nr, tk, dsb))
        return
    if seqLen == 1:
      hippoLaunchKernel(moeDownSumWithShQ6K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
    else:
      let grid2 = newDim3(((downExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                          seqLen.uint32)
      hippoLaunchKernel(moeDownSumWithShQ6K_Q8_0_2RowKernel, gridDim = grid2, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  elif rType == GgmlTypeQ5K and sType == GgmlTypeQ8_0:
    when HippoWarpSize >= 32:
      if downExps.nCols == 512:
        if seqLen == 1:
          hippoLaunchKernel(moeDownSumWithShQ5K_Q8_0_512Kernel, gridDim = grid, blockDim = blk, stream = stream,
                            args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nr, tk, dsb))
        else:
          let grid2 = newDim3(((downExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                              seqLen.uint32)
          hippoLaunchKernel(moeDownSumWithShQ5K_Q8_0_2Row512Kernel, gridDim = grid2, blockDim = blk, stream = stream,
                            args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nr, tk, dsb))
        return
    if seqLen == 1:
      hippoLaunchKernel(moeDownSumWithShQ5K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
    else:
      let grid2 = newDim3(((downExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                          seqLen.uint32)
      hippoLaunchKernel(moeDownSumWithShQ5K_Q8_0_2RowKernel, gridDim = grid2, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  elif rType == GgmlTypeQ4K and sType == GgmlTypeQ8_0:
    when HippoWarpSize >= 32:
      if downExps.nCols == 512:
        let grid2 = newDim3(((downExps.nRows + RowsPerBlock * 2 - 1) div (RowsPerBlock * 2)).uint32,
                            seqLen.uint32)
        hippoLaunchKernel(moeDownSumWithShQ4K_Q8_0_2Row512Kernel, gridDim = grid2, blockDim = blk, stream = stream,
                          args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nr, tk, dsb))
        return
    hippoLaunchKernel(moeDownSumWithShQ4K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  elif rType == GgmlTypeQ4K and sType == GgmlTypeQ6K:
    hippoLaunchKernel(moeDownSumWithShQ4K_Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  elif rType == GgmlTypeQ6K and sType == GgmlTypeQ4K:
    hippoLaunchKernel(moeDownSumWithShQ6K_Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  elif rType == GgmlTypeQ5K and sType == GgmlTypeQ6K:
    hippoLaunchKernel(moeDownSumWithShQ5K_Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ8_0:
    hippoLaunchKernel(moeDownSumWithShIQ4XS_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ6K:
    hippoLaunchKernel(moeDownSumWithShIQ4XS_Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ4K:
    hippoLaunchKernel(moeDownSumWithShIQ4XS_Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                      args = hippoArgs(oPtr, iPtr, dPtr, sdPtr, idxPtr, wPtr, nc, nr, tk, dsb))
  else:
    raise newException(ValueError, "unsupported mixed MoE+shared down quant: " & $rType & " + " & $sType)

# ---------------------------------------------------------------------------
# Expert-grouped MoE prefill kernels (each active expert's weights loaded ONCE
# across all tokens that selected it, instead of once per token!)
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  const MoePrefillTileT = 4

  template forMoeTile4(nTokExpr: cint, p0, p1, p2, p3: int32,
                       a0, a1, a2, a3: var cfloat, body: untyped) =
    ## Unrolled 4-item MoE tile helper keeping packed pairs and accumulators strictly in VGPRs.
    block:
      if nTokExpr > 0'i32:
        let tok {.inject.} = p0 shr 8'i32
        let slot {.inject, used.} = p0 and 0xFF'i32
        template accVar: var cfloat {.inject.} = a0
        body
      if nTokExpr > 1'i32:
        let tok {.inject.} = p1 shr 8'i32
        let slot {.inject, used.} = p1 and 0xFF'i32
        template accVar: var cfloat {.inject.} = a1
        body
      if nTokExpr > 2'i32:
        let tok {.inject.} = p2 shr 8'i32
        let slot {.inject, used.} = p2 and 0xFF'i32
        template accVar: var cfloat {.inject.} = a2
        body
      if nTokExpr > 3'i32:
        let tok {.inject.} = p3 shr 8'i32
        let slot {.inject, used.} = p3 and 0xFF'i32
        template accVar: var cfloat {.inject.} = a3
        body

  template forMoeGateUpTile4(nTokExpr: cint, p0, p1, p2, p3: int32,
                             g0, g1, g2, g3, u0, u1, u2, u3: var cfloat, body: untyped) =
    ## Unrolled 4-item MoE Gate+Up tile helper keeping all accumulators strictly in VGPRs.
    block:
      if nTokExpr > 0'i32:
        let tok {.inject.} = p0 shr 8'i32
        let slot {.inject, used.} = p0 and 0xFF'i32
        template gVar: var cfloat {.inject.} = g0
        template uVar: var cfloat {.inject.} = u0
        body
      if nTokExpr > 1'i32:
        let tok {.inject.} = p1 shr 8'i32
        let slot {.inject, used.} = p1 and 0xFF'i32
        template gVar: var cfloat {.inject.} = g1
        template uVar: var cfloat {.inject.} = u1
        body
      if nTokExpr > 2'i32:
        let tok {.inject.} = p2 shr 8'i32
        let slot {.inject, used.} = p2 and 0xFF'i32
        template gVar: var cfloat {.inject.} = g2
        template uVar: var cfloat {.inject.} = u2
        body
      if nTokExpr > 3'i32:
        let tok {.inject.} = p3 shr 8'i32
        let slot {.inject, used.} = p3 and 0xFF'i32
        template gVar: var cfloat {.inject.} = g3
        template uVar: var cfloat {.inject.} = u3
        body

  proc moeGroupByExpertKernel(countsOut, offsetsOut, activeOut, pairsOut, indicesData: ptr int32,
                              nExperts, topK, seqLen, maxActive: cint) {.hippoGlobal.} =
    ## O(total/256) LDS-atomic histogram + scatter CSR builder for grouped MoE prefill.
    var sCount {.hippoShared.}: array[512, int32]
    var sCursor {.hippoShared.}: array[512, int32]
    var sTileOff {.hippoShared.}: array[512, int32]
    var sTotalTiles {.hippoShared.}: int32
    let tid = cint(threadIdx.x)
    let total = seqLen * topK
    let indices = cast[ptr UncheckedArray[int32]](indicesData)
    let counts = cast[ptr UncheckedArray[int32]](countsOut)
    let offsets = cast[ptr UncheckedArray[int32]](offsetsOut)
    let active = cast[ptr UncheckedArray[int32]](activeOut)
    let pairs = cast[ptr UncheckedArray[int32]](pairsOut)

    var e = tid
    while e < nExperts:
      sCount[e] = 0'i32
      e = e + GpuBlockSize.cint
    hippoSyncthreads()

    var i = tid
    while i < total:
      let ex = indices[i]
      if ex >= 0'i32 and ex < nExperts:
        discard hippoAtomicAdd(addr sCount[ex], 1'i32)
      i = i + GpuBlockSize.cint
    hippoSyncthreads()

    if tid == 0'i32:
      var running = 0'i32
      var nAct = 0'i32
      var ex = 0'i32
      while ex < nExperts:
        let c = sCount[ex]
        counts[ex] = c
        offsets[ex] = running
        sCursor[ex] = running
        if c > 0'i32:
          active[nAct] = ex
          nAct = nAct + 1'i32
        running = running + c
        ex = ex + 1'i32
      while nAct < maxActive:
        active[nAct] = -1'i32
        nAct = nAct + 1'i32
    hippoSyncthreads()

    i = tid
    while i < total:
      let ex = indices[i]
      if ex >= 0'i32 and ex < nExperts:
        let pos = hippoAtomicAdd(addr sCursor[ex], 1'i32)
        let tok = i div topK
        let slot = i mod topK
        pairs[pos] = (tok shl 8'i32) or slot
      i = i + GpuBlockSize.cint

  proc moeGateUpGroupedQ4KKernel(interOut, xData: ptr cfloat,
                                 gateExps, upExps: ptr uint8,
                                 countsData, offsetsData, activeData, pairsData: ptr int32,
                                 nCols, expertRows, topK: cint,
                                 gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped Q4_K MoE Gate+Up+SiLU: 2-superblocks/iter + hippoLoadU64, sequential Gate then Up.
    let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
    if eidx < 0'i32:
      return
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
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
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let nPairs = nBlocks and (not 1'i32)

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      let p0 = if nTok > 0'i32: pairs[baseOff + pStart] else: 0'i32
      let p1 = if nTok > 1'i32: pairs[baseOff + pStart + 1'i32] else: 0'i32
      let p2 = if nTok > 2'i32: pairs[baseOff + pStart + 2'i32] else: 0'i32
      let p3 = if nTok > 3'i32: pairs[baseOff + pStart + 3'i32] else: 0'i32
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 144'i64
        let xb = curBlk * 256'i32 + xOff2

        template accumQ4Mat(wPtr: ptr UncheckedArray[uint8], r0, r1, r2, r3: var cfloat) =
          block:
            var sc0, mn0, sc1, mn1: uint32
            var ddm, qa, qb: uint32
            when declared(hippoLoadU64Aligned):
              let hdr0 = hippoLoadU64Aligned(addr wPtr[bs])
              let hdr1 = hippoLoadU64Aligned(addr wPtr[bs + 8'i64])
              ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
              getScaleMinK4PairWords(sub2, uint32(hdr0 shr 32), uint32(hdr1 and 0xFFFFFFFF'u64),
                                     uint32(hdr1 shr 32), sc0, mn0, sc1, mn1)
              let q8 = hippoLoadU64Aligned(addr wPtr[bs + 16'i64 + int64(qOff2)])
              qa = uint32(q8 and 0xFFFFFFFF'u64)
              qb = uint32(q8 shr 32)
            elif declared(hippoLoadU64):
              let hdr0 = hippoLoadU64(addr wPtr[bs])
              let hdr1 = hippoLoadU64(addr wPtr[bs + 8'i64])
              ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
              getScaleMinK4PairWords(sub2, uint32(hdr0 shr 32), uint32(hdr1 and 0xFFFFFFFF'u64),
                                     uint32(hdr1 shr 32), sc0, mn0, sc1, mn1)
              let q8 = hippoLoadU64(addr wPtr[bs + 16'i64 + int64(qOff2)])
              qa = uint32(q8 and 0xFFFFFFFF'u64)
              qb = uint32(q8 shr 32)
            else:
              ddm = hippoLoadU32(addr wPtr[bs])
              getScaleMinK4PairWords(sub2, hippoLoadU32(addr wPtr[bs + 4'i64]),
                                     hippoLoadU32(addr wPtr[bs + 8'i64]),
                                     hippoLoadU32(addr wPtr[bs + 12'i64]), sc0, mn0, sc1, mn1)
              qa = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(qOff2)])
              qb = hippoLoadU32(addr wPtr[bs + 20'i64 + int64(qOff2)])
            let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(ddm shr 16))
            let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
            let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
            let w0 = hippoFmaf(d0, cfloat(qa and 0x0F'u32), -m0)
            let w1 = hippoFmaf(d0, cfloat((qa shr 8'u32) and 0x0F'u32), -m0)
            let w2 = hippoFmaf(d0, cfloat((qa shr 16'u32) and 0x0F'u32), -m0)
            let w3 = hippoFmaf(d0, cfloat((qa shr 24'u32) and 0x0F'u32), -m0)
            let w4 = hippoFmaf(d0, cfloat(qb and 0x0F'u32), -m0)
            let w5 = hippoFmaf(d0, cfloat((qb shr 8'u32) and 0x0F'u32), -m0)
            let w6 = hippoFmaf(d0, cfloat((qb shr 16'u32) and 0x0F'u32), -m0)
            let w7 = hippoFmaf(d0, cfloat((qb shr 24'u32) and 0x0F'u32), -m0)
            let w8 = hippoFmaf(d1, cfloat((qa shr 4'u32) and 0x0F'u32), -m1)
            let w9 = hippoFmaf(d1, cfloat((qa shr 12'u32) and 0x0F'u32), -m1)
            let w10 = hippoFmaf(d1, cfloat((qa shr 20'u32) and 0x0F'u32), -m1)
            let w11 = hippoFmaf(d1, cfloat(qa shr 28'u32), -m1)
            let w12 = hippoFmaf(d1, cfloat((qb shr 4'u32) and 0x0F'u32), -m1)
            let w13 = hippoFmaf(d1, cfloat((qb shr 12'u32) and 0x0F'u32), -m1)
            let w14 = hippoFmaf(d1, cfloat((qb shr 20'u32) and 0x0F'u32), -m1)
            let w15 = hippoFmaf(d1, cfloat(qb shr 28'u32), -m1)
            forMoeTile4(nTok, p0, p1, p2, p3, r0, r1, r2, r3):
              let tb = tok * nCols + xb
              var x0, x1, x2, x3: cfloat
              var tmp = accVar
              loadX4(x, tb, x0, x1, x2, x3)
              tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
              loadX4(x, tb + 4'i32, x0, x1, x2, x3)
              tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
              loadX4(x, tb + 32'i32, x0, x1, x2, x3)
              tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
              loadX4(x, tb + 36'i32, x0, x1, x2, x3)
              accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))

        accumQ4Mat(gw, g0, g1, g2, g3)
        accumQ4Mat(uw, u0, u1, u2, u3)
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let sub = lane shr 3'i32
        let subLane = lane and 7'i32
        let qOff = sub * 32'i32 + subLane * 4'i32
        let bs = rowBase + int64(blkIdx) * 144'i64
        let xb = blkIdx * 256'i32 + sub * 64'i32 + subLane * 4'i32
        template accumQ4Rem(wPtr: ptr UncheckedArray[uint8], r0, r1, r2, r3: var cfloat) =
          block:
            let ddm = hippoLoadU32(addr wPtr[bs])
            let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(ddm shr 16))
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sub, hippoLoadU32(addr wPtr[bs + 4'i64]),
                                   hippoLoadU32(addr wPtr[bs + 8'i64]),
                                   hippoLoadU32(addr wPtr[bs + 12'i64]), sc0, mn0, sc1, mn1)
            let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
            let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
            let q4 = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(qOff)])
            let w0 = hippoFmaf(d0, cfloat(q4 and 0x0F'u32), -m0)
            let w1 = hippoFmaf(d0, cfloat((q4 shr 8'u32) and 0x0F'u32), -m0)
            let w2 = hippoFmaf(d0, cfloat((q4 shr 16'u32) and 0x0F'u32), -m0)
            let w3 = hippoFmaf(d0, cfloat((q4 shr 24'u32) and 0x0F'u32), -m0)
            let w4 = hippoFmaf(d1, cfloat((q4 shr 4'u32) and 0x0F'u32), -m1)
            let w5 = hippoFmaf(d1, cfloat((q4 shr 12'u32) and 0x0F'u32), -m1)
            let w6 = hippoFmaf(d1, cfloat((q4 shr 20'u32) and 0x0F'u32), -m1)
            let w7 = hippoFmaf(d1, cfloat(q4 shr 28'u32), -m1)
            forMoeTile4(nTok, p0, p1, p2, p3, r0, r1, r2, r3):
              let tb = tok * nCols + xb
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(x, tb, x0, x1, x2, x3)
              loadX4(x, tb + 32'i32, x4, x5, x6, x7)
              accVar = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3,
                       hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, accVar))))))))
        accumQ4Rem(gw, g0, g1, g2, g3)
        accumQ4Rem(uw, u0, u1, u2, u3)

      forMoeGateUpTile4(nTok, p0, p1, p2, p3, g0, g1, g2, g3, u0, u1, u2, u3):
        let g = warpReduceSum(gVar)
        let u = warpReduceSum(uVar)
        if lane == 0'i32:
          dst[(tok * topK + slot) * expertRows + row] = (g / (1.0'f32 + hippoExpf(-g))) * u
      pStart = pStart + MoePrefillTileT.cint

  proc moeDownGroupedQ6KKernel(dstOut, interData: ptr cfloat,
                               downExps: ptr uint8,
                               weightsData: ptr cfloat,
                               countsData, offsetsData, activeData, pairsData: ptr int32,
                               expertCols, outRows, topK: cint,
                               downSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped Q6_K MoE Down+Reduce: scalar VGPR tile, loads expert weights once per 4 tokens.
    let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
    if eidx < 0'i32:
      return
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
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
      let p0 = if nTok > 0'i32: pairs[baseOff + pStart] else: 0'i32
      let p1 = if nTok > 1'i32: pairs[baseOff + pStart + 1'i32] else: 0'i32
      let p2 = if nTok > 2'i32: pairs[baseOff + pStart + 2'i32] else: 0'i32
      let p3 = if nTok > 3'i32: pairs[baseOff + pStart + 3'i32] else: 0'i32
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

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
          let q0 = (ql0w shr shExpr) and 0xFF'u32
          let q1 = (ql1w shr shExpr) and 0xFF'u32
          let ah = (qhw shr shExpr) and 0xFF'u32
          o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
          o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
          o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
        decQ6M(0'u32, w0, w4, w8, w12)
        decQ6M(8'u32, w1, w5, w9, w13)
        decQ6M(16'u32, w2, w6, w10, w14)
        decQ6M(24'u32, w3, w7, w11, w15)

        forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
          let tb = (tok * topK + slot) * expertCols + xb
          var x0, x1, x2, x3: cfloat
          var tmp = accVar
          loadX4(interArr, tb, x0, x1, x2, x3)
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          loadX4(interArr, tb + 32'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
          loadX4(interArr, tb + 64'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
          loadX4(interArr, tb + 96'i32, x0, x1, x2, x3)
          accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
        blkIdx = blkIdx + 2'i32

      forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          let ew = weights[tok * topK + slot]
          discard hippoAtomicAdd(addr dst[tok * outRows + row], float32(ew * s))
      pStart = pStart + MoePrefillTileT.cint

  proc moeGateUpGroupedQ6KKernel(interOut, xData: ptr cfloat,
                                 gateExps, upExps: ptr uint8,
                                 countsData, offsetsData, activeData, pairsData: ptr int32,
                                 nCols, expertRows, topK: cint,
                                 gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped Q6_K MoE Gate+Up+SiLU: scalar VGPR tile, decodes Gate then Up to cut VGPR pressure 2x.
    let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
    if eidx < 0'i32:
      return
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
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
    let rowBase = int64(row) * int64(nBlocks) * 210'i64
    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let nPairs = nBlocks and (not 1'i32)

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      let p0 = if nTok > 0'i32: pairs[baseOff + pStart] else: 0'i32
      let p1 = if nTok > 1'i32: pairs[baseOff + pStart + 1'i32] else: 0'i32
      let p2 = if nTok > 2'i32: pairs[baseOff + pStart + 2'i32] else: 0'i32
      let p3 = if nTok > 3'i32: pairs[baseOff + pStart + 3'i32] else: 0'i32
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff

        template accumQ6Mat(wPtr: ptr UncheckedArray[uint8], r0, r1, r2, r3: var cfloat) =
          block:
            let ql0w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + lOff)])
            let ql1w = hippoLoadU32(addr wPtr[bs + int64(half * 64'i32 + 32'i32 + lOff)])
            let qhw = hippoLoadU32(addr wPtr[bs + 128'i64 + int64(half * 32'i32 + lOff)])
            let scBase = bs + 192'i64 + int64(half * 8'i32 + sub)
            let dScale = hippoHalfToFloat(uint16(wPtr[bs + 208]) or (uint16(wPtr[bs + 209]) shl 8))
            let s0 = dScale * cfloat(cast[int8](wPtr[scBase]))
            let s1 = dScale * cfloat(cast[int8](wPtr[scBase + 2]))
            let s2 = dScale * cfloat(cast[int8](wPtr[scBase + 4]))
            let s3 = dScale * cfloat(cast[int8](wPtr[scBase + 6]))
            var w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15: cfloat
            template decByte(shExpr: uint32, o0, o1, o2, o3: var cfloat) =
              let q0 = (ql0w shr shExpr) and 0xFF'u32
              let q1 = (ql1w shr shExpr) and 0xFF'u32
              let ah = (qhw shr shExpr) and 0xFF'u32
              o0 = s0 * cfloat(cint((q0 and 0x0F'u32) or ((ah and 3'u32) shl 4'u32)) - 32'i32)
              o1 = s1 * cfloat(cint((q1 and 0x0F'u32) or (((ah shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
              o2 = s2 * cfloat(cint((q0 shr 4'u32) or (((ah shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
              o3 = s3 * cfloat(cint((q1 shr 4'u32) or (((ah shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
            decByte(0'u32, w0, w4, w8, w12)
            decByte(8'u32, w1, w5, w9, w13)
            decByte(16'u32, w2, w6, w10, w14)
            decByte(24'u32, w3, w7, w11, w15)
            forMoeTile4(nTok, p0, p1, p2, p3, r0, r1, r2, r3):
              let tb = tok * nCols + xb
              var x0, x1, x2, x3: cfloat
              var tmp = accVar
              loadX4(x, tb, x0, x1, x2, x3)
              tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
              loadX4(x, tb + 32'i32, x0, x1, x2, x3)
              tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
              loadX4(x, tb + 64'i32, x0, x1, x2, x3)
              tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
              loadX4(x, tb + 96'i32, x0, x1, x2, x3)
              accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))

        accumQ6Mat(gw, g0, g1, g2, g3)
        accumQ6Mat(uw, u0, u1, u2, u3)
        blkIdx = blkIdx + 2'i32

      forMoeGateUpTile4(nTok, p0, p1, p2, p3, g0, g1, g2, g3, u0, u1, u2, u3):
        let gs = warpReduceSum(gVar)
        let us = warpReduceSum(uVar)
        if lane == 0'i32:
          dst[(tok * topK + slot) * expertRows + row] = (gs / (1.0'f32 + hippoExpf(-gs))) * us
      pStart = pStart + MoePrefillTileT.cint

  proc moeGateUpGroupedQ5KKernel(interOut, xData: ptr cfloat,
                                 gateExps, upExps: ptr uint8,
                                 countsData, offsetsData, activeData, pairsData: ptr int32,
                                 nCols, expertRows, topK: cint,
                                 gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped Q5_K MoE Gate+Up+SiLU: 2-superblocks/iter + hippoLoadU64, sequential Gate then Up.
    let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
    if eidx < 0'i32:
      return
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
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
    let rowBase = int64(row) * int64(nBlocks) * 176'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    let nPairs = nBlocks and (not 1'i32)

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      let p0 = if nTok > 0'i32: pairs[baseOff + pStart] else: 0'i32
      let p1 = if nTok > 1'i32: pairs[baseOff + pStart + 1'i32] else: 0'i32
      let p2 = if nTok > 2'i32: pairs[baseOff + pStart + 2'i32] else: 0'i32
      let p3 = if nTok > 3'i32: pairs[baseOff + pStart + 3'i32] else: 0'i32
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 176'i64
        let xb = curBlk * 256'i32 + xOff2

        template accumQ5Mat(wPtr: ptr UncheckedArray[uint8], r0, r1, r2, r3: var cfloat) =
          block:
            var sc0, mn0, sc1, mn1: uint32
            var ddm, qha, qhb, qa, qb: uint32
            when declared(hippoLoadU64):
              let hdr0 = hippoLoadU64(addr wPtr[bs])
              let hdr1 = hippoLoadU64(addr wPtr[bs + 8'i64])
              let qh64 = hippoLoadU64(addr wPtr[bs + 16'i64 + int64(hOff2)])
              let q64 = hippoLoadU64(addr wPtr[bs + 48'i64 + int64(qOff2)])
              ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
              getScaleMinK4PairWords(sub2, uint32(hdr0 shr 32'u64),
                                     uint32(hdr1 and 0xFFFFFFFF'u64),
                                     uint32(hdr1 shr 32'u64), sc0, mn0, sc1, mn1)
              qha = uint32(qh64 and 0xFFFFFFFF'u64); qhb = uint32(qh64 shr 32'u64)
              qa = uint32(q64 and 0xFFFFFFFF'u64); qb = uint32(q64 shr 32'u64)
            else:
              ddm = hippoLoadU32(addr wPtr[bs])
              getScaleMinK4PairWords(sub2, hippoLoadU32(addr wPtr[bs + 4'i64]),
                                     hippoLoadU32(addr wPtr[bs + 8'i64]),
                                     hippoLoadU32(addr wPtr[bs + 12'i64]), sc0, mn0, sc1, mn1)
              qha = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(hOff2)])
              qhb = hippoLoadU32(addr wPtr[bs + 20'i64 + int64(hOff2)])
              qa = hippoLoadU32(addr wPtr[bs + 48'i64 + int64(qOff2)])
              qb = hippoLoadU32(addr wPtr[bs + 52'i64 + int64(qOff2)])
            let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(ddm shr 16))
            let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
            let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
            let w0 = hippoFmaf(d0, cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), -m0)
            let w1 = hippoFmaf(d0, cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
            let w2 = hippoFmaf(d0, cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
            let w3 = hippoFmaf(d0, cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
            let w4 = hippoFmaf(d0, cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), -m0)
            let w5 = hippoFmaf(d0, cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
            let w6 = hippoFmaf(d0, cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
            let w7 = hippoFmaf(d0, cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
            let w8 = hippoFmaf(d1, cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), -m1)
            let w9 = hippoFmaf(d1, cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
            let w10 = hippoFmaf(d1, cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
            let w11 = hippoFmaf(d1, cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
            let w12 = hippoFmaf(d1, cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), -m1)
            let w13 = hippoFmaf(d1, cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
            let w14 = hippoFmaf(d1, cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
            let w15 = hippoFmaf(d1, cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
            forMoeTile4(nTok, p0, p1, p2, p3, r0, r1, r2, r3):
              let tb = tok * nCols + xb
              var x0, x1, x2, x3: cfloat
              var tmp = accVar
              loadX4(x, tb, x0, x1, x2, x3)
              tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
              loadX4(x, tb + 4'i32, x0, x1, x2, x3)
              tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
              loadX4(x, tb + 32'i32, x0, x1, x2, x3)
              tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
              loadX4(x, tb + 36'i32, x0, x1, x2, x3)
              accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))

        accumQ5Mat(gw, g0, g1, g2, g3)
        accumQ5Mat(uw, u0, u1, u2, u3)
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let sub = lane shr 3'i32
        let subLane = lane and 7'i32
        let qOff = sub * 32'i32 + subLane * 4'i32
        let hOff = subLane * 4'i32
        let bs = rowBase + int64(blkIdx) * 176'i64
        let xb = blkIdx * 256'i32 + sub * 64'i32 + subLane * 4'i32
        let shLo = uint32(sub * 2'i32)
        let shHi = shLo + 1'u32
        template accumQ5Rem(wPtr: ptr UncheckedArray[uint8], r0, r1, r2, r3: var cfloat) =
          block:
            let ddm = hippoLoadU32(addr wPtr[bs])
            let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(ddm shr 16))
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sub, hippoLoadU32(addr wPtr[bs + 4'i64]),
                                   hippoLoadU32(addr wPtr[bs + 8'i64]),
                                   hippoLoadU32(addr wPtr[bs + 12'i64]), sc0, mn0, sc1, mn1)
            let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
            let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
            let qh4 = hippoLoadU32(addr wPtr[bs + 16'i64 + int64(hOff)])
            let q4 = hippoLoadU32(addr wPtr[bs + 48'i64 + int64(qOff)])
            let w0 = hippoFmaf(d0, cfloat((q4 and 0x0F'u32) or (((qh4 shr shLo) and 1'u32) shl 4'u32)), -m0)
            let w1 = hippoFmaf(d0, cfloat(((q4 shr 8'u32) and 0x0F'u32) or ((((qh4 shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), -m0)
            let w2 = hippoFmaf(d0, cfloat(((q4 shr 16'u32) and 0x0F'u32) or ((((qh4 shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), -m0)
            let w3 = hippoFmaf(d0, cfloat(((q4 shr 24'u32) and 0x0F'u32) or ((((qh4 shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), -m0)
            let w4 = hippoFmaf(d1, cfloat(((q4 shr 4'u32) and 0x0F'u32) or (((qh4 shr shHi) and 1'u32) shl 4'u32)), -m1)
            let w5 = hippoFmaf(d1, cfloat(((q4 shr 12'u32) and 0x0F'u32) or ((((qh4 shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), -m1)
            let w6 = hippoFmaf(d1, cfloat(((q4 shr 20'u32) and 0x0F'u32) or ((((qh4 shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), -m1)
            let w7 = hippoFmaf(d1, cfloat((q4 shr 28'u32) or ((((qh4 shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), -m1)
            forMoeTile4(nTok, p0, p1, p2, p3, r0, r1, r2, r3):
              let tb = tok * nCols + xb
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(x, tb, x0, x1, x2, x3)
              loadX4(x, tb + 32'i32, x4, x5, x6, x7)
              var tmp = accVar
              tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
              accVar = hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, tmp))))
        accumQ5Rem(gw, g0, g1, g2, g3)
        accumQ5Rem(uw, u0, u1, u2, u3)

      forMoeGateUpTile4(nTok, p0, p1, p2, p3, g0, g1, g2, g3, u0, u1, u2, u3):
        let gs = warpReduceSum(gVar)
        let us = warpReduceSum(uVar)
        if lane == 0'i32:
          dst[(tok * topK + slot) * expertRows + row] = (gs / (1.0'f32 + hippoExpf(-gs))) * us
      pStart = pStart + MoePrefillTileT.cint

  proc moeDownGroupedQ5KKernel(dstOut, interData: ptr cfloat, downExps: ptr uint8,
                               weightsData: ptr cfloat,
                               countsData, offsetsData, activeData, pairsData: ptr int32,
                               expertCols, outRows, topK: cint,
                               downSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped Q5_K MoE Down+WeightedSum: 2-superblocks/iter + hippoLoadU64.
    let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
    if eidx < 0'i32:
      return
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    if row >= outRows:
      return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
    let interArr = cast[ptr UncheckedArray[cfloat]](interData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let dst = cast[ptr UncheckedArray[float32]](dstOut)
    let nBlocks = expertCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 176'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let hOff2 = subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let shLo2 = uint32(sub2 * 2'i32)
    let shHi2 = shLo2 + 1'u32
    let nPairs = nBlocks and (not 1'i32)

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      let p0 = if nTok > 0'i32: pairs[baseOff + pStart] else: 0'i32
      let p1 = if nTok > 1'i32: pairs[baseOff + pStart + 1'i32] else: 0'i32
      let p2 = if nTok > 2'i32: pairs[baseOff + pStart + 2'i32] else: 0'i32
      let p3 = if nTok > 3'i32: pairs[baseOff + pStart + 3'i32] else: 0'i32
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 176'i64
        let xb = curBlk * 256'i32 + xOff2
        var sc0, mn0, sc1, mn1: uint32
        var ddm, qha, qhb, qa, qb: uint32
        when declared(hippoLoadU64):
          let hdr0 = hippoLoadU64(addr dw[bs])
          let hdr1 = hippoLoadU64(addr dw[bs + 8'i64])
          let qh64 = hippoLoadU64(addr dw[bs + 16'i64 + int64(hOff2)])
          let q64 = hippoLoadU64(addr dw[bs + 48'i64 + int64(qOff2)])
          ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
          getScaleMinK4PairWords(sub2, uint32(hdr0 shr 32'u64),
                                 uint32(hdr1 and 0xFFFFFFFF'u64),
                                 uint32(hdr1 shr 32'u64), sc0, mn0, sc1, mn1)
          qha = uint32(qh64 and 0xFFFFFFFF'u64); qhb = uint32(qh64 shr 32'u64)
          qa = uint32(q64 and 0xFFFFFFFF'u64); qb = uint32(q64 shr 32'u64)
        else:
          ddm = hippoLoadU32(addr dw[bs])
          getScaleMinK4PairWords(sub2, hippoLoadU32(addr dw[bs + 4'i64]),
                                 hippoLoadU32(addr dw[bs + 8'i64]),
                                 hippoLoadU32(addr dw[bs + 12'i64]), sc0, mn0, sc1, mn1)
          qha = hippoLoadU32(addr dw[bs + 16'i64 + int64(hOff2)])
          qhb = hippoLoadU32(addr dw[bs + 20'i64 + int64(hOff2)])
          qa = hippoLoadU32(addr dw[bs + 48'i64 + int64(qOff2)])
          qb = hippoLoadU32(addr dw[bs + 52'i64 + int64(qOff2)])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        let w0 = hippoFmaf(d0, cfloat((qa and 0x0F'u32) or (((qha shr shLo2) and 1'u32) shl 4'u32)), -m0)
        let w1 = hippoFmaf(d0, cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
        let w2 = hippoFmaf(d0, cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
        let w3 = hippoFmaf(d0, cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
        let w4 = hippoFmaf(d0, cfloat((qb and 0x0F'u32) or (((qhb shr shLo2) and 1'u32) shl 4'u32)), -m0)
        let w5 = hippoFmaf(d0, cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
        let w6 = hippoFmaf(d0, cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
        let w7 = hippoFmaf(d0, cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo2) and 1'u32) shl 4'u32)), -m0)
        let w8 = hippoFmaf(d1, cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi2) and 1'u32) shl 4'u32)), -m1)
        let w9 = hippoFmaf(d1, cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
        let w10 = hippoFmaf(d1, cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
        let w11 = hippoFmaf(d1, cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
        let w12 = hippoFmaf(d1, cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi2) and 1'u32) shl 4'u32)), -m1)
        let w13 = hippoFmaf(d1, cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
        let w14 = hippoFmaf(d1, cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
        let w15 = hippoFmaf(d1, cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi2) and 1'u32) shl 4'u32)), -m1)
        forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
          let tb = (tok * topK + slot) * expertCols + xb
          var x0, x1, x2, x3: cfloat
          var tmp = accVar
          loadX4(interArr, tb, x0, x1, x2, x3)
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          loadX4(interArr, tb + 4'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
          loadX4(interArr, tb + 32'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
          loadX4(interArr, tb + 36'i32, x0, x1, x2, x3)
          accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let sub = lane shr 3'i32
        let subLane = lane and 7'i32
        let qOff = sub * 32'i32 + subLane * 4'i32
        let hOff = subLane * 4'i32
        let bs = rowBase + int64(blkIdx) * 176'i64
        let xb = blkIdx * 256'i32 + sub * 64'i32 + subLane * 4'i32
        let shLo = uint32(sub * 2'i32)
        let shHi = shLo + 1'u32
        let ddm = hippoLoadU32(addr dw[bs])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub, hippoLoadU32(addr dw[bs + 4'i64]),
                               hippoLoadU32(addr dw[bs + 8'i64]),
                               hippoLoadU32(addr dw[bs + 12'i64]), sc0, mn0, sc1, mn1)
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        let qh4 = hippoLoadU32(addr dw[bs + 16'i64 + int64(hOff)])
        let q4 = hippoLoadU32(addr dw[bs + 48'i64 + int64(qOff)])
        let w0 = hippoFmaf(d0, cfloat((q4 and 0x0F'u32) or (((qh4 shr shLo) and 1'u32) shl 4'u32)), -m0)
        let w1 = hippoFmaf(d0, cfloat(((q4 shr 8'u32) and 0x0F'u32) or ((((qh4 shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), -m0)
        let w2 = hippoFmaf(d0, cfloat(((q4 shr 16'u32) and 0x0F'u32) or ((((qh4 shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), -m0)
        let w3 = hippoFmaf(d0, cfloat(((q4 shr 24'u32) and 0x0F'u32) or ((((qh4 shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), -m0)
        let w4 = hippoFmaf(d1, cfloat(((q4 shr 4'u32) and 0x0F'u32) or (((qh4 shr shHi) and 1'u32) shl 4'u32)), -m1)
        let w5 = hippoFmaf(d1, cfloat(((q4 shr 12'u32) and 0x0F'u32) or ((((qh4 shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), -m1)
        let w6 = hippoFmaf(d1, cfloat(((q4 shr 20'u32) and 0x0F'u32) or ((((qh4 shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), -m1)
        let w7 = hippoFmaf(d1, cfloat((q4 shr 28'u32) or ((((qh4 shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), -m1)
        forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
          let tb = (tok * topK + slot) * expertCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(interArr, tb, x0, x1, x2, x3)
          loadX4(interArr, tb + 32'i32, x4, x5, x6, x7)
          var tmp = accVar
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          accVar = hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, tmp))))

      forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          let ew = weights[tok * topK + slot]
          discard hippoAtomicAdd(addr dst[tok * outRows + row], float32(ew * s))
      pStart = pStart + MoePrefillTileT.cint

  proc moeGateUpGroupedIQ4XSKernel(interOut, xData: ptr cfloat,
                                   gateExps, upExps: ptr uint8,
                                   countsData, offsetsData, activeData, pairsData: ptr int32,
                                   nCols, expertRows, topK: cint,
                                   gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped IQ4_XS MoE Gate+Up+SiLU: 2-superblocks/iter + wave32 shfl LUT.
    let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
    if eidx < 0'i32: return
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    if row >= expertRows: return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
    let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
    let x = cast[ptr UncheckedArray[cfloat]](xData)
    let dst = cast[ptr UncheckedArray[cfloat]](interOut)
    let nBlocks = nCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 136'i64
    let iqLut = iq4nlLut(uint8(lane and 15'i32))
    let blkPar = lane shr 4'i32
    let ib2 = (lane shr 1'i32) and 7'i32
    let half8 = lane and 1'i32
    let qOff2 = 8'i64 + int64(ib2 * 16'i32 + half8 * 8'i32)
    let xOff2 = ib2 * 32'i32 + half8 * 8'i32
    let nPairs = nBlocks and (not 1'i32)

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      let p0 = if nTok > 0'i32: pairs[baseOff + pStart] else: 0'i32
      let p1 = if nTok > 1'i32: pairs[baseOff + pStart + 1'i32] else: 0'i32
      let p2 = if nTok > 2'i32: pairs[baseOff + pStart + 2'i32] else: 0'i32
      let p3 = if nTok > 3'i32: pairs[baseOff + pStart + 3'i32] else: 0'i32
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 136'i64
        let xb = curBlk * 256'i32 + xOff2
        template accumIqMat(wPtr: ptr UncheckedArray[uint8], r0, r1, r2, r3: var cfloat) =
          block:
            when declared(hippoLoadU64):
              let hdr = hippoLoadU64(addr wPtr[bs])
              let q64 = hippoLoadU64(addr wPtr[bs + qOff2])
              let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
            else:
              let hdr = uint64(hippoLoadU32(addr wPtr[bs])) or (uint64(hippoLoadU32(addr wPtr[bs + 4'i64])) shl 32'u64)
              let qa = hippoLoadU32(addr wPtr[bs + qOff2]); let qb = hippoLoadU32(addr wPtr[bs + qOff2 + 4'i64])
            let dl = iq4xsScaleFromHdr(hdr, ib2)
            let wL0 = shfl(iqLut, cint(qa and 0x0F'u32)); let wL1 = shfl(iqLut, cint((qa shr 8'u32) and 0x0F'u32))
            let wL2 = shfl(iqLut, cint((qa shr 16'u32) and 0x0F'u32)); let wL3 = shfl(iqLut, cint((qa shr 24'u32) and 0x0F'u32))
            let wL4 = shfl(iqLut, cint(qb and 0x0F'u32)); let wL5 = shfl(iqLut, cint((qb shr 8'u32) and 0x0F'u32))
            let wL6 = shfl(iqLut, cint((qb shr 16'u32) and 0x0F'u32)); let wL7 = shfl(iqLut, cint((qb shr 24'u32) and 0x0F'u32))
            let wH0 = shfl(iqLut, cint((qa shr 4'u32) and 0x0F'u32)); let wH1 = shfl(iqLut, cint((qa shr 12'u32) and 0x0F'u32))
            let wH2 = shfl(iqLut, cint((qa shr 20'u32) and 0x0F'u32)); let wH3 = shfl(iqLut, cint(qa shr 28'u32))
            let wH4 = shfl(iqLut, cint((qb shr 4'u32) and 0x0F'u32)); let wH5 = shfl(iqLut, cint((qb shr 12'u32) and 0x0F'u32))
            let wH6 = shfl(iqLut, cint((qb shr 20'u32) and 0x0F'u32)); let wH7 = shfl(iqLut, cint(qb shr 28'u32))
            forMoeTile4(nTok, p0, p1, p2, p3, r0, r1, r2, r3):
              let tb = tok * nCols + xb
              var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
              loadX4(x, tb, x0, x1, x2, x3); loadX4(x, tb + 4'i32, x4, x5, x6, x7)
              let sLo = hippoFmaf(wL0, x0, hippoFmaf(wL1, x1, hippoFmaf(wL2, x2, hippoFmaf(wL3, x3,
                        hippoFmaf(wL4, x4, hippoFmaf(wL5, x5, hippoFmaf(wL6, x6, wL7 * x7)))))))
              loadX4(x, tb + 16'i32, x0, x1, x2, x3); loadX4(x, tb + 20'i32, x4, x5, x6, x7)
              let sHi = hippoFmaf(wH0, x0, hippoFmaf(wH1, x1, hippoFmaf(wH2, x2, hippoFmaf(wH3, x3,
                        hippoFmaf(wH4, x4, hippoFmaf(wH5, x5, hippoFmaf(wH6, x6, wH7 * x7)))))))
              accVar = hippoFmaf(dl, sLo + sHi, accVar)
        accumIqMat(gw, g0, g1, g2, g3)
        accumIqMat(uw, u0, u1, u2, u3)
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let ib = lane shr 2'i32; let qLane = lane and 3'i32
        let bs = rowBase + int64(blkIdx) * 136'i64
        let xb = blkIdx * 256'i32 + ib * 32'i32 + qLane * 4'i32
        template accumIqTail(wPtr: ptr UncheckedArray[uint8], r0, r1, r2, r3: var cfloat) =
          block:
            when declared(hippoLoadU64):
              let hdr = hippoLoadU64(addr wPtr[bs])
            else:
              let hdr = uint64(hippoLoadU32(addr wPtr[bs])) or (uint64(hippoLoadU32(addr wPtr[bs + 4'i64])) shl 32'u64)
            let dl = iq4xsScaleFromHdr(hdr, ib)
            let q4 = hippoLoadU32(addr wPtr[bs + 8'i64 + int64(ib * 16'i32 + qLane * 4'i32)])
            let wL0 = shfl(iqLut, cint(q4 and 0x0F'u32)); let wL1 = shfl(iqLut, cint((q4 shr 8'u32) and 0x0F'u32))
            let wL2 = shfl(iqLut, cint((q4 shr 16'u32) and 0x0F'u32)); let wL3 = shfl(iqLut, cint((q4 shr 24'u32) and 0x0F'u32))
            let wH0 = shfl(iqLut, cint((q4 shr 4'u32) and 0x0F'u32)); let wH1 = shfl(iqLut, cint((q4 shr 12'u32) and 0x0F'u32))
            let wH2 = shfl(iqLut, cint((q4 shr 20'u32) and 0x0F'u32)); let wH3 = shfl(iqLut, cint(q4 shr 28'u32))
            forMoeTile4(nTok, p0, p1, p2, p3, r0, r1, r2, r3):
              let tb = tok * nCols + xb
              var x0, x1, x2, x3: cfloat
              loadX4(x, tb, x0, x1, x2, x3)
              let sLo = hippoFmaf(wL0, x0, hippoFmaf(wL1, x1, hippoFmaf(wL2, x2, wL3 * x3)))
              loadX4(x, tb + 16'i32, x0, x1, x2, x3)
              let sHi = hippoFmaf(wH0, x0, hippoFmaf(wH1, x1, hippoFmaf(wH2, x2, wH3 * x3)))
              accVar = hippoFmaf(dl, sLo + sHi, accVar)
        accumIqTail(gw, g0, g1, g2, g3)
        accumIqTail(uw, u0, u1, u2, u3)

      template emitGu(pv: cint, gv, uv: cfloat) =
        let gs = warpReduceSum(gv); let us = warpReduceSum(uv)
        if lane == 0'i32:
          let tok = pv shr 8'i32; let slot = pv and 0xFF'i32
          dst[(tok * topK + slot) * expertRows + row] = (gs / (1.0'f32 + hippoExpf(-gs))) * us
      if nTok > 0'i32: emitGu(p0, g0, u0)
      if nTok > 1'i32: emitGu(p1, g1, u1)
      if nTok > 2'i32: emitGu(p2, g2, u2)
      if nTok > 3'i32: emitGu(p3, g3, u3)
      pStart = pStart + MoePrefillTileT.cint

  proc moeDownGroupedIQ4XSKernel(dstOut, interData: ptr cfloat, downExps: ptr uint8,
                                 weightsData: ptr cfloat,
                                 countsData, offsetsData, activeData, pairsData: ptr int32,
                                 expertCols, outRows, topK: cint,
                                 downSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped IQ4_XS MoE Down+WeightedSum: 2-superblocks/iter + wave32 shfl LUT.
    let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
    if eidx < 0'i32: return
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    if row >= outRows: return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
    let interArr = cast[ptr UncheckedArray[cfloat]](interData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let dst = cast[ptr UncheckedArray[float32]](dstOut)
    let nBlocks = expertCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 136'i64
    let iqLut = iq4nlLut(uint8(lane and 15'i32))
    let blkPar = lane shr 4'i32
    let ib2 = (lane shr 1'i32) and 7'i32
    let half8 = lane and 1'i32
    let qOff2 = 8'i64 + int64(ib2 * 16'i32 + half8 * 8'i32)
    let xOff2 = ib2 * 32'i32 + half8 * 8'i32
    let nPairs = nBlocks and (not 1'i32)

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      let p0 = if nTok > 0'i32: pairs[baseOff + pStart] else: 0'i32
      let p1 = if nTok > 1'i32: pairs[baseOff + pStart + 1'i32] else: 0'i32
      let p2 = if nTok > 2'i32: pairs[baseOff + pStart + 2'i32] else: 0'i32
      let p3 = if nTok > 3'i32: pairs[baseOff + pStart + 3'i32] else: 0'i32
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 136'i64
        let xb = curBlk * 256'i32 + xOff2
        when declared(hippoLoadU64):
          let hdr = hippoLoadU64(addr dw[bs])
          let q64 = hippoLoadU64(addr dw[bs + qOff2])
          let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
        else:
          let hdr = uint64(hippoLoadU32(addr dw[bs])) or (uint64(hippoLoadU32(addr dw[bs + 4'i64])) shl 32'u64)
          let qa = hippoLoadU32(addr dw[bs + qOff2]); let qb = hippoLoadU32(addr dw[bs + qOff2 + 4'i64])
        let dl = iq4xsScaleFromHdr(hdr, ib2)
        let wL0 = shfl(iqLut, cint(qa and 0x0F'u32)); let wL1 = shfl(iqLut, cint((qa shr 8'u32) and 0x0F'u32))
        let wL2 = shfl(iqLut, cint((qa shr 16'u32) and 0x0F'u32)); let wL3 = shfl(iqLut, cint((qa shr 24'u32) and 0x0F'u32))
        let wL4 = shfl(iqLut, cint(qb and 0x0F'u32)); let wL5 = shfl(iqLut, cint((qb shr 8'u32) and 0x0F'u32))
        let wL6 = shfl(iqLut, cint((qb shr 16'u32) and 0x0F'u32)); let wL7 = shfl(iqLut, cint((qb shr 24'u32) and 0x0F'u32))
        let wH0 = shfl(iqLut, cint((qa shr 4'u32) and 0x0F'u32)); let wH1 = shfl(iqLut, cint((qa shr 12'u32) and 0x0F'u32))
        let wH2 = shfl(iqLut, cint((qa shr 20'u32) and 0x0F'u32)); let wH3 = shfl(iqLut, cint(qa shr 28'u32))
        let wH4 = shfl(iqLut, cint((qb shr 4'u32) and 0x0F'u32)); let wH5 = shfl(iqLut, cint((qb shr 12'u32) and 0x0F'u32))
        let wH6 = shfl(iqLut, cint((qb shr 20'u32) and 0x0F'u32)); let wH7 = shfl(iqLut, cint(qb shr 28'u32))
        forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
          let tb = (tok * topK + slot) * expertCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(interArr, tb, x0, x1, x2, x3); loadX4(interArr, tb + 4'i32, x4, x5, x6, x7)
          let sLo = hippoFmaf(wL0, x0, hippoFmaf(wL1, x1, hippoFmaf(wL2, x2, hippoFmaf(wL3, x3,
                    hippoFmaf(wL4, x4, hippoFmaf(wL5, x5, hippoFmaf(wL6, x6, wL7 * x7)))))))
          loadX4(interArr, tb + 16'i32, x0, x1, x2, x3); loadX4(interArr, tb + 20'i32, x4, x5, x6, x7)
          let sHi = hippoFmaf(wH0, x0, hippoFmaf(wH1, x1, hippoFmaf(wH2, x2, hippoFmaf(wH3, x3,
                    hippoFmaf(wH4, x4, hippoFmaf(wH5, x5, hippoFmaf(wH6, x6, wH7 * x7)))))))
          accVar = hippoFmaf(dl, sLo + sHi, accVar)
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let ib = lane shr 2'i32; let qLane = lane and 3'i32
        let bs = rowBase + int64(blkIdx) * 136'i64
        let xb = blkIdx * 256'i32 + ib * 32'i32 + qLane * 4'i32
        when declared(hippoLoadU64):
          let hdr = hippoLoadU64(addr dw[bs])
        else:
          let hdr = uint64(hippoLoadU32(addr dw[bs])) or (uint64(hippoLoadU32(addr dw[bs + 4'i64])) shl 32'u64)
        let dl = iq4xsScaleFromHdr(hdr, ib)
        let q4 = hippoLoadU32(addr dw[bs + 8'i64 + int64(ib * 16'i32 + qLane * 4'i32)])
        let wL0 = shfl(iqLut, cint(q4 and 0x0F'u32)); let wL1 = shfl(iqLut, cint((q4 shr 8'u32) and 0x0F'u32))
        let wL2 = shfl(iqLut, cint((q4 shr 16'u32) and 0x0F'u32)); let wL3 = shfl(iqLut, cint((q4 shr 24'u32) and 0x0F'u32))
        let wH0 = shfl(iqLut, cint((q4 shr 4'u32) and 0x0F'u32)); let wH1 = shfl(iqLut, cint((q4 shr 12'u32) and 0x0F'u32))
        let wH2 = shfl(iqLut, cint((q4 shr 20'u32) and 0x0F'u32)); let wH3 = shfl(iqLut, cint(q4 shr 28'u32))
        forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
          let tb = (tok * topK + slot) * expertCols + xb
          var x0, x1, x2, x3: cfloat
          loadX4(interArr, tb, x0, x1, x2, x3)
          let sLo = hippoFmaf(wL0, x0, hippoFmaf(wL1, x1, hippoFmaf(wL2, x2, wL3 * x3)))
          loadX4(interArr, tb + 16'i32, x0, x1, x2, x3)
          let sHi = hippoFmaf(wH0, x0, hippoFmaf(wH1, x1, hippoFmaf(wH2, x2, wH3 * x3)))
          accVar = hippoFmaf(dl, sLo + sHi, accVar)

      forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          let ew = weights[tok * topK + slot]
          discard hippoAtomicAdd(addr dst[tok * outRows + row], float32(ew * s))
      pStart = pStart + MoePrefillTileT.cint

  proc moeDownGroupedQ4KKernel(dstOut, interData: ptr cfloat, downExps: ptr uint8,
                               weightsData: ptr cfloat,
                               countsData, offsetsData, activeData, pairsData: ptr int32,
                               expertCols, outRows, topK: cint,
                               downSliceBytes: int64) {.hippoGlobal.} =
    ## Grouped Q4_K MoE Down+WeightedSum: 2-superblocks/iter + hippoLoadU64.
    let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
    if eidx < 0'i32:
      return
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
    if row >= outRows:
      return
    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
    let interArr = cast[ptr UncheckedArray[cfloat]](interData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let dst = cast[ptr UncheckedArray[float32]](dstOut)
    let nBlocks = expertCols div 256'i32
    let rowBase = int64(row) * int64(nBlocks) * 144'i64
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let subLane2 = lane and 3'i32
    let qOff2 = sub2 * 32'i32 + subLane2 * 8'i32
    let xOff2 = sub2 * 64'i32 + subLane2 * 8'i32
    let nPairs = nBlocks and (not 1'i32)

    var pStart = 0'i32
    while pStart < cnt:
      let nTok = min(MoePrefillTileT.cint, cnt - pStart)
      let p0 = if nTok > 0'i32: pairs[baseOff + pStart] else: 0'i32
      let p1 = if nTok > 1'i32: pairs[baseOff + pStart + 1'i32] else: 0'i32
      let p2 = if nTok > 2'i32: pairs[baseOff + pStart + 2'i32] else: 0'i32
      let p3 = if nTok > 3'i32: pairs[baseOff + pStart + 3'i32] else: 0'i32
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32

      var blkIdx = 0'i32
      while blkIdx < nPairs:
        let curBlk = blkIdx + blkPar
        let bs = rowBase + int64(curBlk) * 144'i64
        let xb = curBlk * 256'i32 + xOff2
        var sc0, mn0, sc1, mn1: uint32
        var ddm, qa, qb: uint32
        when declared(hippoLoadU64):
          let hdr0 = hippoLoadU64(addr dw[bs])
          let hdr1 = hippoLoadU64(addr dw[bs + 8'i64])
          ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
          getScaleMinK4PairWords(sub2, uint32(hdr0 shr 32), uint32(hdr1 and 0xFFFFFFFF'u64),
                                 uint32(hdr1 shr 32), sc0, mn0, sc1, mn1)
          let q8 = hippoLoadU64(addr dw[bs + 16'i64 + int64(qOff2)])
          qa = uint32(q8 and 0xFFFFFFFF'u64)
          qb = uint32(q8 shr 32)
        else:
          ddm = hippoLoadU32(addr dw[bs])
          getScaleMinK4PairWords(sub2, hippoLoadU32(addr dw[bs + 4'i64]),
                                 hippoLoadU32(addr dw[bs + 8'i64]),
                                 hippoLoadU32(addr dw[bs + 12'i64]), sc0, mn0, sc1, mn1)
          qa = hippoLoadU32(addr dw[bs + 16'i64 + int64(qOff2)])
          qb = hippoLoadU32(addr dw[bs + 20'i64 + int64(qOff2)])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        let w0 = hippoFmaf(d0, cfloat(qa and 0x0F'u32), -m0)
        let w1 = hippoFmaf(d0, cfloat((qa shr 8'u32) and 0x0F'u32), -m0)
        let w2 = hippoFmaf(d0, cfloat((qa shr 16'u32) and 0x0F'u32), -m0)
        let w3 = hippoFmaf(d0, cfloat((qa shr 24'u32) and 0x0F'u32), -m0)
        let w4 = hippoFmaf(d0, cfloat(qb and 0x0F'u32), -m0)
        let w5 = hippoFmaf(d0, cfloat((qb shr 8'u32) and 0x0F'u32), -m0)
        let w6 = hippoFmaf(d0, cfloat((qb shr 16'u32) and 0x0F'u32), -m0)
        let w7 = hippoFmaf(d0, cfloat((qb shr 24'u32) and 0x0F'u32), -m0)
        let w8 = hippoFmaf(d1, cfloat((qa shr 4'u32) and 0x0F'u32), -m1)
        let w9 = hippoFmaf(d1, cfloat((qa shr 12'u32) and 0x0F'u32), -m1)
        let w10 = hippoFmaf(d1, cfloat((qa shr 20'u32) and 0x0F'u32), -m1)
        let w11 = hippoFmaf(d1, cfloat(qa shr 28'u32), -m1)
        let w12 = hippoFmaf(d1, cfloat((qb shr 4'u32) and 0x0F'u32), -m1)
        let w13 = hippoFmaf(d1, cfloat((qb shr 12'u32) and 0x0F'u32), -m1)
        let w14 = hippoFmaf(d1, cfloat((qb shr 20'u32) and 0x0F'u32), -m1)
        let w15 = hippoFmaf(d1, cfloat(qb shr 28'u32), -m1)
        forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
          let tb = (tok * topK + slot) * expertCols + xb
          var x0, x1, x2, x3: cfloat
          var tmp = accVar
          loadX4(interArr, tb, x0, x1, x2, x3)
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          loadX4(interArr, tb + 4'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, tmp))))
          loadX4(interArr, tb + 32'i32, x0, x1, x2, x3)
          tmp = hippoFmaf(w8, x0, hippoFmaf(w9, x1, hippoFmaf(w10, x2, hippoFmaf(w11, x3, tmp))))
          loadX4(interArr, tb + 36'i32, x0, x1, x2, x3)
          accVar = hippoFmaf(w12, x0, hippoFmaf(w13, x1, hippoFmaf(w14, x2, hippoFmaf(w15, x3, tmp))))
        blkIdx = blkIdx + 2'i32

      if blkIdx < nBlocks:
        let sub = lane shr 3'i32
        let subLane = lane and 7'i32
        let qOff = sub * 32'i32 + subLane * 4'i32
        let bs = rowBase + int64(blkIdx) * 144'i64
        let xb = blkIdx * 256'i32 + sub * 64'i32 + subLane * 4'i32
        let ddm = hippoLoadU32(addr dw[bs])
        let dAll = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(ddm shr 16))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(sub, hippoLoadU32(addr dw[bs + 4'i64]),
                               hippoLoadU32(addr dw[bs + 8'i64]),
                               hippoLoadU32(addr dw[bs + 12'i64]), sc0, mn0, sc1, mn1)
        let d0 = dAll * cfloat(sc0); let m0 = dMin * cfloat(mn0)
        let d1 = dAll * cfloat(sc1); let m1 = dMin * cfloat(mn1)
        let q4 = hippoLoadU32(addr dw[bs + 16'i64 + int64(qOff)])
        let w0 = hippoFmaf(d0, cfloat(q4 and 0x0F'u32), -m0)
        let w1 = hippoFmaf(d0, cfloat((q4 shr 8'u32) and 0x0F'u32), -m0)
        let w2 = hippoFmaf(d0, cfloat((q4 shr 16'u32) and 0x0F'u32), -m0)
        let w3 = hippoFmaf(d0, cfloat((q4 shr 24'u32) and 0x0F'u32), -m0)
        let w4 = hippoFmaf(d1, cfloat((q4 shr 4'u32) and 0x0F'u32), -m1)
        let w5 = hippoFmaf(d1, cfloat((q4 shr 12'u32) and 0x0F'u32), -m1)
        let w6 = hippoFmaf(d1, cfloat((q4 shr 20'u32) and 0x0F'u32), -m1)
        let w7 = hippoFmaf(d1, cfloat(q4 shr 28'u32), -m1)
        forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
          let tb = (tok * topK + slot) * expertCols + xb
          var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
          loadX4(interArr, tb, x0, x1, x2, x3)
          loadX4(interArr, tb + 32'i32, x4, x5, x6, x7)
          var tmp = accVar
          tmp = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, tmp))))
          accVar = hippoFmaf(w4, x4, hippoFmaf(w5, x5, hippoFmaf(w6, x6, hippoFmaf(w7, x7, tmp))))

      forMoeTile4(nTok, p0, p1, p2, p3, a0, a1, a2, a3):
        let s = warpReduceSum(accVar)
        if lane == 0'i32:
          let ew = weights[tok * topK + slot]
          discard hippoAtomicAdd(addr dst[tok * outRows + row], float32(ew * s))
      pStart = pStart + MoePrefillTileT.cint

when HasWmma16:
  const
    MoeWmmaBn16 = 16
    MoeWmmaMinAvg16 = 6
    MoeWmmaMinAvg32 = 16

  template defineMoeGateUpWmma32(procName: untyped, loadWTile64: untyped,
                                 useQ6Coal4: static bool = false) =
    proc procName(interOut, xData: ptr cfloat,
                  gateExps, upExps: ptr uint8,
                  countsData, offsetsData, activeData, pairsData: ptr int32,
                  nCols, expertRows, topK: cint,
                  gateSliceBytes, upSliceBytes: int64) {.hippoGlobal.} =
      ## WMMA 64x32 Bk=64 grouped MoE Gate+Up+SiLU (2 M-warps x 2 N-warps, unrolled K-substeps).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      var sTok {.hippoShared.}: array[WmmaBn32, cint]
      var sSlot {.hippoShared.}: array[WmmaBn32, cint]

      let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
      if eidx < 0'i32:
        return
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wLocalRow = tid and 63'i32
      let wHalf = tid shr 6'i32
      let gRow = rowBase + wLocalRow

      let xLocalTok = tid shr 2'i32
      let xColOff = (tid and 3'i32) * 16'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
      let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
      let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[cfloat]](interOut)

      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride64
      let a1RowBase = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride64

      var pStart = 0'i32
      while pStart < cnt:
        if tid < WmmaBn32.cint:
          if pStart + tid < cnt:
            let p = pairs[baseOff + pStart + tid]
            sTok[tid] = p shr 8'i32
            sSlot[tid] = p and 0xFF'i32
          else:
            sTok[tid] = -1'i32
            sSlot[tid] = 0'i32
        hippoSyncthreads()

        let myXTok = sTok[xLocalTok]
        var cg0 = hippoWmmaZeroF32(); var cg1 = hippoWmmaZeroF32()
        var cu0 = hippoWmmaZeroF32(); var cu1 = hippoWmmaZeroF32()

        var kBase = 0'i32
        while kBase < nCols:
          when useQ6Coal4:
            wmmaLoadTile64Q6KCoal4(gw, sW, rowBase, nCols, expertRows, kBase, tid)
          else:
            if gRow < expertRows:
              loadWTile64(gw, sW, gRow, wLocalRow, wHalf, nCols, kBase)
            else:
              let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
              for j in 0 ..< 16:
                sW[dLo + j] = 0'u16
                sW[dLo + 32 + j] = 0'u16

          let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
          if myXTok >= 0'i32:
            let xSrc = myXTok * nCols + kBase + xColOff
            wmmaUnroll4(q):
              var x0, x1, x2, x3: cfloat
              loadX4(x, xSrc + q * 4'i32, x0, x1, x2, x3)
              let d = xDstBase + int(q) * 4
              sX[d + 0] = hippoFloatToHalf(x0)
              sX[d + 1] = hippoFloatToHalf(x1)
              sX[d + 2] = hippoFloatToHalf(x2)
              sX[d + 3] = hippoFloatToHalf(x3)
          else:
            for j in 0 ..< 16:
              sX[xDstBase + j] = 0'u16
          hippoSyncthreads()

          template stepG(kOff: static int) =
            var fragB {.noinit.}: HippoWmmaHalf16
            var fragA {.noinit.}: HippoWmmaHalf16
            for i in 0 ..< 16:
              hippoWmmaSetF16(fragB, i, sX[bRowBase + kOff + i])
              hippoWmmaSetF16(fragA, i, sW[a0RowBase + kOff + i])
            cg0 = hippoWmmaF32_16x16x16_f16(fragA, fragB, cg0)
            for i in 0 ..< 16:
              hippoWmmaSetF16(fragA, i, sW[a1RowBase + kOff + i])
            cg1 = hippoWmmaF32_16x16x16_f16(fragA, fragB, cg1)
          stepG(0)
          stepG(16)
          stepG(32)
          stepG(48)
          hippoSyncthreads()

          when useQ6Coal4:
            wmmaLoadTile64Q6KCoal4(uw, sW, rowBase, nCols, expertRows, kBase, tid)
          else:
            if gRow < expertRows:
              loadWTile64(uw, sW, gRow, wLocalRow, wHalf, nCols, kBase)
            else:
              let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
              for j in 0 ..< 16:
                sW[dLo + j] = 0'u16
                sW[dLo + 32 + j] = 0'u16
          hippoSyncthreads()

          template stepU(kOff: static int) =
            var fragB {.noinit.}: HippoWmmaHalf16
            var fragA {.noinit.}: HippoWmmaHalf16
            for i in 0 ..< 16:
              hippoWmmaSetF16(fragB, i, sX[bRowBase + kOff + i])
              hippoWmmaSetF16(fragA, i, sW[a0RowBase + kOff + i])
            cu0 = hippoWmmaF32_16x16x16_f16(fragA, fragB, cu0)
            for i in 0 ..< 16:
              hippoWmmaSetF16(fragA, i, sW[a1RowBase + kOff + i])
            cu1 = hippoWmmaF32_16x16x16_f16(fragA, fragB, cu1)
          stepU(0)
          stepU(16)
          stepU(32)
          stepU(48)
          hippoSyncthreads()
          kBase = kBase + WmmaBk64.cint

        let localTok = warpN * 16'i32 + lane16
        let outTok = sTok[localTok]
        if outTok >= 0'i32:
          let outSlot = sSlot[localTok]
          let outBase = (outTok * topK + outSlot) * expertRows
          let mBase0 = rowBase + warpM * 32'i32 + laneHi
          let mBase1 = mBase0 + 16'i32
          for i in 0 ..< 8:
            let r0 = mBase0 + cint(i * 2)
            if r0 < expertRows:
              let gv = hippoWmmaGetF32(cg0, i)
              let uv = hippoWmmaGetF32(cu0, i)
              dst[outBase + r0] = (gv / (1.0'f32 + hippoExpf(-gv))) * uv
            let r1 = mBase1 + cint(i * 2)
            if r1 < expertRows:
              let gv = hippoWmmaGetF32(cg1, i)
              let uv = hippoWmmaGetF32(cu1, i)
              dst[outBase + r1] = (gv / (1.0'f32 + hippoExpf(-gv))) * uv
        hippoSyncthreads()
        pStart = pStart + WmmaBn32.cint

  template defineMoeDownWmma16(procName: untyped, loadWTile64: untyped,
                               useQ6Coal4: static bool = false) =
    proc procName(dstOut, interData: ptr cfloat, downExps: ptr uint8,
                  weightsData: ptr cfloat,
                  countsData, offsetsData, activeData, pairsData: ptr int32,
                  expertCols, outRows, topK: cint,
                  downSliceBytes: int64) {.hippoGlobal.} =
      ## WMMA 64x16 Bk=64 grouped MoE Down+WeightedSum (4 M-warps x 1 N-warp, 128 threads).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[MoeWmmaBn16 * WmmaStride64, uint16]
      var sTok {.hippoShared.}: array[MoeWmmaBn16, cint]
      var sPair {.hippoShared.}: array[MoeWmmaBn16, cint]
      var sWeight {.hippoShared.}: array[MoeWmmaBn16, cfloat]

      let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
      if eidx < 0'i32:
        return
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wLocalRow = tid and 63'i32
      let wHalf = tid shr 6'i32
      let gRow = rowBase + wLocalRow

      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
      let interArr = cast[ptr UncheckedArray[cfloat]](interData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let dst = cast[ptr UncheckedArray[float32]](dstOut)

      let bRowBase = int(lane16) * WmmaStride64
      let aRowBase = int(warpId * 16'i32 + lane16) * WmmaStride64

      var pStart = 0'i32
      while pStart < cnt:
        if tid < MoeWmmaBn16.cint:
          if pStart + tid < cnt:
            let p = pairs[baseOff + pStart + tid]
            let tk0 = p shr 8'i32
            let sl0 = p and 0xFF'i32
            let fp = tk0 * topK + sl0
            sPair[tid] = fp
            sTok[tid] = tk0
            sWeight[tid] = weights[fp]
          else:
            sPair[tid] = -1'i32
            sTok[tid] = -1'i32
            sWeight[tid] = 0.0'f32
        hippoSyncthreads()

        let myPair = sPair[xLocalTok]
        var c0 = hippoWmmaZeroF32()

        var kBase = 0'i32
        while kBase < expertCols:
          when useQ6Coal4:
            wmmaLoadTile64Q6KCoal4(dw, sW, rowBase, expertCols, outRows, kBase, tid)
          else:
            if gRow < outRows:
              loadWTile64(dw, sW, gRow, wLocalRow, wHalf, expertCols, kBase)
            else:
              let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
              for j in 0 ..< 16:
                sW[dLo + j] = 0'u16
                sW[dLo + 32 + j] = 0'u16

          let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
          if myPair >= 0'i32:
            let xSrc = myPair * expertCols + kBase + xColOff
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(interArr, xSrc, x0, x1, x2, x3)
            loadX4(interArr, xSrc + 4'i32, x4, x5, x6, x7)
            sX[xDstBase + 0] = hippoFloatToHalf(x0)
            sX[xDstBase + 1] = hippoFloatToHalf(x1)
            sX[xDstBase + 2] = hippoFloatToHalf(x2)
            sX[xDstBase + 3] = hippoFloatToHalf(x3)
            sX[xDstBase + 4] = hippoFloatToHalf(x4)
            sX[xDstBase + 5] = hippoFloatToHalf(x5)
            sX[xDstBase + 6] = hippoFloatToHalf(x6)
            sX[xDstBase + 7] = hippoFloatToHalf(x7)
          else:
            for j in 0 ..< 8:
              sX[xDstBase + j] = 0'u16
          hippoSyncthreads()

          template stepK(kOff: static int) =
            var fragB {.noinit.}: HippoWmmaHalf16
            var fragA {.noinit.}: HippoWmmaHalf16
            for i in 0 ..< 16:
              hippoWmmaSetF16(fragB, i, sX[bRowBase + kOff + i])
              hippoWmmaSetF16(fragA, i, sW[aRowBase + kOff + i])
            c0 = hippoWmmaF32_16x16x16_f16(fragA, fragB, c0)
          stepK(0)
          stepK(16)
          stepK(32)
          stepK(48)
          hippoSyncthreads()
          kBase = kBase + WmmaBk64.cint

        let outTok = sTok[lane16]
        if outTok >= 0'i32:
          let ew = sWeight[lane16]
          let outBase = outTok * outRows
          let mBase = rowBase + warpId * 16'i32 + laneHi
          for i in 0 ..< 8:
            let r = mBase + cint(i * 2)
            if r < outRows:
              discard hippoAtomicAdd(addr dst[outBase + r], float32(ew * hippoWmmaGetF32(c0, i)))
        hippoSyncthreads()
        pStart = pStart + MoeWmmaBn16.cint

  template defineMoeDownWmma32(procName: untyped, loadWTile64: untyped,
                               useQ6Coal4: static bool = false) =
    proc procName(dstOut, interData: ptr cfloat, downExps: ptr uint8,
                  weightsData: ptr cfloat,
                  countsData, offsetsData, activeData, pairsData: ptr int32,
                  expertCols, outRows, topK: cint,
                  downSliceBytes: int64) {.hippoGlobal.} =
      ## WMMA 64x32 Bk=64 grouped MoE Down+WeightedSum (2 M-warps x 2 N-warps, 128 threads).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[WmmaBn32 * WmmaStride64, uint16]
      var sTok {.hippoShared.}: array[WmmaBn32, cint]
      var sPair {.hippoShared.}: array[WmmaBn32, cint]
      var sWeight {.hippoShared.}: array[WmmaBn32, cfloat]

      let eidx = cast[ptr UncheckedArray[int32]](activeData)[blockIdx.y]
      if eidx < 0'i32:
        return
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wLocalRow = tid and 63'i32
      let wHalf = tid shr 6'i32
      let gRow = rowBase + wLocalRow

      let xLocalTok = tid shr 2'i32
      let xColOff = (tid and 3'i32) * 16'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
      let interArr = cast[ptr UncheckedArray[cfloat]](interData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let dst = cast[ptr UncheckedArray[float32]](dstOut)

      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      let a0RowBase = int(warpM * 32'i32 + lane16) * WmmaStride64
      let a1RowBase = int(warpM * 32'i32 + 16'i32 + lane16) * WmmaStride64

      var pStart = 0'i32
      while pStart < cnt:
        if tid < WmmaBn32.cint:
          if pStart + tid < cnt:
            let p = pairs[baseOff + pStart + tid]
            let tk0 = p shr 8'i32
            let sl0 = p and 0xFF'i32
            let fp = tk0 * topK + sl0
            sPair[tid] = fp
            sTok[tid] = tk0
            sWeight[tid] = weights[fp]
          else:
            sPair[tid] = -1'i32
            sTok[tid] = -1'i32
            sWeight[tid] = 0.0'f32
        hippoSyncthreads()

        let myPair = sPair[xLocalTok]
        var c0 = hippoWmmaZeroF32()
        var c1 = hippoWmmaZeroF32()

        var kBase = 0'i32
        while kBase < expertCols:
          when useQ6Coal4:
            wmmaLoadTile64Q6KCoal4(dw, sW, rowBase, expertCols, outRows, kBase, tid)
          else:
            if gRow < outRows:
              loadWTile64(dw, sW, gRow, wLocalRow, wHalf, expertCols, kBase)
            else:
              let dLo = int(wLocalRow) * WmmaStride64 + int(wHalf) * 16
              for j in 0 ..< 16:
                sW[dLo + j] = 0'u16
                sW[dLo + 32 + j] = 0'u16

          let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
          if myPair >= 0'i32:
            let xSrc = myPair * expertCols + kBase + xColOff
            wmmaUnroll4(q):
              var x0, x1, x2, x3: cfloat
              loadX4(interArr, xSrc + q * 4'i32, x0, x1, x2, x3)
              let d = xDstBase + int(q) * 4
              sX[d + 0] = hippoFloatToHalf(x0)
              sX[d + 1] = hippoFloatToHalf(x1)
              sX[d + 2] = hippoFloatToHalf(x2)
              sX[d + 3] = hippoFloatToHalf(x3)
          else:
            for j in 0 ..< 16:
              sX[xDstBase + j] = 0'u16
          hippoSyncthreads()

          template stepK(kOff: static int) =
            var fragB {.noinit.}: HippoWmmaHalf16
            var fragA {.noinit.}: HippoWmmaHalf16
            for i in 0 ..< 16:
              hippoWmmaSetF16(fragB, i, sX[bRowBase + kOff + i])
              hippoWmmaSetF16(fragA, i, sW[a0RowBase + kOff + i])
            c0 = hippoWmmaF32_16x16x16_f16(fragA, fragB, c0)
            for i in 0 ..< 16:
              hippoWmmaSetF16(fragA, i, sW[a1RowBase + kOff + i])
            c1 = hippoWmmaF32_16x16x16_f16(fragA, fragB, c1)
          stepK(0)
          stepK(16)
          stepK(32)
          stepK(48)
          hippoSyncthreads()
          kBase = kBase + WmmaBk64.cint

        let localTok = warpN * 16'i32 + lane16
        let outTok = sTok[localTok]
        if outTok >= 0'i32:
          let ew = sWeight[localTok]
          let outBase = outTok * outRows
          let mBase0 = rowBase + warpM * 32'i32 + laneHi
          let mBase1 = mBase0 + 16'i32
          for i in 0 ..< 8:
            let r0 = mBase0 + cint(i * 2)
            if r0 < outRows:
              discard hippoAtomicAdd(addr dst[outBase + r0], float32(ew * hippoWmmaGetF32(c0, i)))
            let r1 = mBase1 + cint(i * 2)
            if r1 < outRows:
              discard hippoAtomicAdd(addr dst[outBase + r1], float32(ew * hippoWmmaGetF32(c1, i)))
        hippoSyncthreads()
        pStart = pStart + WmmaBn32.cint

  defineMoeGateUpWmma32(moeGateUpGroupedWmma32Q4KKernel, wmmaLoadTile64Q4K)
  defineMoeGateUpWmma32(moeGateUpGroupedWmma32Q5KKernel, wmmaLoadTile64Q5K)
  defineMoeGateUpWmma32(moeGateUpGroupedWmma32Q6KKernel, wmmaLoadTile64Q6K, useQ6Coal4 = true)
  defineMoeDownWmma16(moeDownGroupedWmma16Q4KKernel, wmmaLoadTile64Q4K)
  defineMoeDownWmma16(moeDownGroupedWmma16Q5KKernel, wmmaLoadTile64Q5K)
  defineMoeDownWmma16(moeDownGroupedWmma16Q6KKernel, wmmaLoadTile64Q6K, useQ6Coal4 = true)
  defineMoeDownWmma32(moeDownGroupedWmma32Q4KKernel, wmmaLoadTile64Q4K)
  defineMoeDownWmma32(moeDownGroupedWmma32Q5KKernel, wmmaLoadTile64Q5K)
  defineMoeDownWmma32(moeDownGroupedWmma32Q6KKernel, wmmaLoadTile64Q6K, useQ6Coal4 = true)
  defineMoeGateUpWmma32(moeGateUpGroupedWmma32IQ4XSKernel, wmmaLoadTile64IQ4XS)
  defineMoeDownWmma16(moeDownGroupedWmma16IQ4XSKernel, wmmaLoadTile64IQ4XS)
  defineMoeDownWmma32(moeDownGroupedWmma32IQ4XSKernel, wmmaLoadTile64IQ4XS)

  # Opt #71A: Flat-tile 64x32 MoE WMMA (256T Parallel-sWg/sWu SkipN1 GateUp + 128T Coal2 SkipN1
  # Non-Atomic FP32 Down + Vec4 Reduce). Eliminates Zipfian tail serialization, uncoalesced
  # weight loads, half of GateUp barriers, and all Down FP32 atomicAdd collisions.
  proc moeBuildTilesKernel(countsOut, offsetsOut, tilesOut, pairsOut, indicesData: ptr int32,
                           nExperts, topK, seqLen, tileBn, maxTiles: cint) {.hippoGlobal.} =
    ## Build CSR pairs + flat (eidx, pStart) tile list in a single 256T block.
    var sCount {.hippoShared.}: array[512, int32]
    var sCursor {.hippoShared.}: array[512, int32]
    var sTileOff {.hippoShared.}: array[512, int32]
    var sTotalTiles {.hippoShared.}: int32
    let tid = cint(threadIdx.x)
    let total = seqLen * topK
    let indices = cast[ptr UncheckedArray[int32]](indicesData)
    let counts = cast[ptr UncheckedArray[int32]](countsOut)
    let offsets = cast[ptr UncheckedArray[int32]](offsetsOut)
    let tiles = cast[ptr UncheckedArray[int32]](tilesOut)
    let pairs = cast[ptr UncheckedArray[int32]](pairsOut)

    var e = tid
    while e < nExperts:
      sCount[e] = 0'i32
      e = e + GpuBlockSize.cint
    hippoSyncthreads()

    var i = tid
    while i < total:
      let ex = indices[i]
      if ex >= 0'i32 and ex < nExperts:
        discard hippoAtomicAdd(addr sCount[ex], 1'i32)
      i = i + GpuBlockSize.cint
    hippoSyncthreads()

    if tid == 0'i32:
      var running = 0'i32
      var nTiles = 0'i32
      var ex = 0'i32
      while ex < nExperts:
        let c = sCount[ex]
        counts[ex] = c
        offsets[ex] = running
        sCursor[ex] = running
        sTileOff[ex] = nTiles
        if c > 0'i32:
          nTiles = nTiles + (c + tileBn - 1'i32) div tileBn
        running = running + c
        ex = ex + 1'i32
      sTotalTiles = nTiles
    hippoSyncthreads()

    var exP = tid
    while exP < nExperts:
      let c = sCount[exP]
      if c > 0'i32:
        var tIdx = sTileOff[exP]
        var ps = 0'i32
        while ps < c:
          tiles[tIdx] = (exP shl 16'i32) or ps
          tIdx = tIdx + 1'i32
          ps = ps + tileBn
      exP = exP + GpuBlockSize.cint
    var nt = sTotalTiles + tid
    while nt < maxTiles:
      tiles[nt] = -1'i32
      nt = nt + GpuBlockSize.cint

    i = tid
    while i < total:
      let ex = indices[i]
      if ex >= 0'i32 and ex < nExperts:
        let pos = hippoAtomicAdd(addr sCursor[ex], 1'i32)
        pairs[pos] = ((i div topK) shl 8'i32) or (i mod topK)
      i = i + GpuBlockSize.cint

  template defineMoeGateUpFlatQ4K(procName: untyped, tileBn: static int,
                                  xIsFp16: static bool = false) =
    proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  nCols, expertRows, topK: cint,
                  gateSliceBytes, upSliceBytes: int64,
                  dGateUp: ptr cfloat) {.hippoGlobal.} =
      ## 256T Flat-tile 64x{32,64} Par-sW Q4_K Coal2 + 256-col header hoist (CUDA LDSM/native MMA, optional FP16 x).
      var sWg {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sWu {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * WmmaStride64, uint16]
      var sTok {.hippoShared.}: array[tileBn, cint]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32:
        return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wSubTid = tid and 127'i32
      let wIsUp = tid shr 7'i32
      let wLr = wSubTid shr 1'i32
      let wHalf = wSubTid and 1'i32
      let gRow = rowBase + wLr
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
      let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
      let wMat = if wIsUp == 0'i32: gw else: uw
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[uint16]](interOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          sTok[tid] = p shr 8'i32
        else:
          sTok[tid] = -1'i32
      hippoSyncthreads()

      let myXTok = sTok[xLocalTok]
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      let bTileBase = int(warpN * 16'i32) * WmmaStride64
      let aTileBase = int(warpM * 16'i32) * WmmaStride64
      var cg = hippoWmmaZeroF32()
      var cu = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        let myXTok1 = sTok[xLocalTok + 32'i32]
        let hasHi = pLen > 32'i32
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        let bTileBase1 = int(warpN * 16'i32 + 32'i32) * WmmaStride64
        var cg1 = hippoWmmaZeroF32()
        var cu1 = hippoWmmaZeroF32()

      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 144'i64
      let rowBaseBytes = int64(gRow) * rowStride
      let rowOk = gRow < expertRows
      let oLo = int(wLr) * WmmaStride64 + int(wHalf) * 16
      let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
      when xIsFp16:
        let ok0 = if myXTok >= 0'i32: 1'i32 else: 0'i32
        var xv0 {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv0, addr x16[myXTok * nCols + xColOff], ok0)
        when tileBn == WmmaBn64:
          let xDstBase1 = int(xLocalTok + 32'i32) * WmmaStride64 + int(xColOff)
          let ok1 = if hasHi and myXTok1 >= 0'i32: 1'i32 else: 0'i32
          var xv1 {.noinit.}: WmmaX16Dev
          if hasHi:
            wmmaLoad16BOutDev(addr xv1, addr x16[myXTok1 * nCols + xColOff], ok1)

      const usePipeW = xIsFp16 and declared(hippoLoadU64)
      var ha = 0'u64; var hb = 0'u64; var q64a = 0'u64; var q64b = 0'u64
      when usePipeW:
        if rowOk:
          ha = hippoLoadU64Aligned(addr wMat[rowBaseBytes])
          hb = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 8'i64])
          let qb0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
          q64a = hippoLoadU64Aligned(addr wMat[qb0])
          q64b = hippoLoadU64Aligned(addr wMat[qb0 + 8'i64])

      var kBase = 0'i32
      while kBase < nCols:
        let blk = kBase shr 8'i32
        let bs = rowBaseBytes + int64(blk) * 144'i64
        var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
        when usePipeW:
          h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
          h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
        else:
          if rowOk:
            when declared(hippoLoadU64):
              let haL = hippoLoadU64Aligned(addr wMat[bs])
              let hbL = hippoLoadU64Aligned(addr wMat[bs + 8'i64])
              h0 = uint32(haL and 0xFFFFFFFF'u64); h1 = uint32(haL shr 32'u64)
              h2 = uint32(hbL and 0xFFFFFFFF'u64); h3 = uint32(hbL shr 32'u64)
            else:
              h0 = hippoLoadU32Aligned(addr wMat[bs]); h1 = hippoLoadU32Aligned(addr wMat[bs + 4'i64])
              h2 = hippoLoadU32Aligned(addr wMat[bs + 8'i64]); h3 = hippoLoadU32Aligned(addr wMat[bs + 12'i64])
        let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

        template runSp(sp: static int) =
          block:
            if rowOk:
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
              let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
              let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
              let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
              let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
              template u4(q4w: uint32, qOff: int) =
                var pLo, pHi: uint64
                wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2, addr pLo, addr pHi)
                if wIsUp == 0'i32:
                  cast[ptr uint64](addr sWg[oLo + qOff])[] = pLo
                  cast[ptr uint64](addr sWg[oLo + 32 + qOff])[] = pHi
                else:
                  cast[ptr uint64](addr sWu[oLo + qOff])[] = pLo
                  cast[ptr uint64](addr sWu[oLo + 32 + qOff])[] = pHi
              when usePipeW:
                u4(uint32(q64a and 0xFFFFFFFF'u64), 0); u4(uint32(q64a shr 32'u64), 4)
                u4(uint32(q64b and 0xFFFFFFFF'u64), 8); u4(uint32(q64b shr 32'u64), 12)
              elif declared(hippoLoadU64):
                let qb = bs + 16'i64 + int64(sp * 32 + int(wHalf) * 16)
                let q64aL = hippoLoadU64Aligned(addr wMat[qb]); let q64bL = hippoLoadU64Aligned(addr wMat[qb + 8'i64])
                u4(uint32(q64aL and 0xFFFFFFFF'u64), 0); u4(uint32(q64aL shr 32'u64), 4)
                u4(uint32(q64bL and 0xFFFFFFFF'u64), 8); u4(uint32(q64bL shr 32'u64), 12)
              else:
                let qb = bs + 16'i64 + int64(sp * 32 + int(wHalf) * 16)
                u4(hippoLoadU32Aligned(addr wMat[qb]), 0); u4(hippoLoadU32Aligned(addr wMat[qb + 4'i64]), 4)
                u4(hippoLoadU32Aligned(addr wMat[qb + 8'i64]), 8); u4(hippoLoadU32Aligned(addr wMat[qb + 12'i64]), 12)
            else:
              if wIsUp == 0'i32:
                for q in 0 ..< 4:
                  cast[ptr uint64](addr sWg[oLo + q * 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oLo + 32 + q * 4])[] = 0'u64
              else:
                for q in 0 ..< 4:
                  cast[ptr uint64](addr sWu[oLo + q * 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oLo + 32 + q * 4])[] = 0'u64

            when xIsFp16:
              wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
              when tileBn == WmmaBn64:
                if hasHi:
                  wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
              hippoSyncthreads()
              let nxtCol = kBase + cint((sp + 1) * 64)
              if nxtCol < nCols:
                wmmaLoad16BOutDev(addr xv0, addr x16[myXTok * nCols + nxtCol + xColOff], ok0)
                when tileBn == WmmaBn64:
                  if hasHi:
                    wmmaLoad16BOutDev(addr xv1, addr x16[myXTok1 * nCols + nxtCol + xColOff], ok1)
                when usePipeW:
                  if rowOk:
                    when sp < 3:
                      let nqb = bs + 16'i64 + int64((sp + 1) * 32 + int(wHalf) * 16)
                      q64a = hippoLoadU64Aligned(addr wMat[nqb])
                      q64b = hippoLoadU64Aligned(addr wMat[nqb + 8'i64])
                    else:
                      let nbs = bs + 144'i64
                      ha = hippoLoadU64Aligned(addr wMat[nbs])
                      hb = hippoLoadU64Aligned(addr wMat[nbs + 8'i64])
                      let nqb = nbs + 16'i64 + int64(wHalf * 16'i32)
                      q64a = hippoLoadU64Aligned(addr wMat[nqb])
                      q64b = hippoLoadU64Aligned(addr wMat[nqb + 8'i64])
            else:
              if myXTok >= 0'i32:
                let xSrc = myXTok * nCols + kBase + cint(sp * 64) + xColOff
                var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                loadX4(x, xSrc, x0, x1, x2, x3)
                loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                wmmaStoreHalf4U64(sX, xDstBase + 0, x0, x1, x2, x3)
                wmmaStoreHalf4U64(sX, xDstBase + 4, x4, x5, x6, x7)
              elif xLocalTok < 16'i32 or pLen > 16'i32:
                cast[ptr uint64](addr sX[xDstBase + 0])[] = 0'u64
                cast[ptr uint64](addr sX[xDstBase + 4])[] = 0'u64
              when tileBn == WmmaBn64:
                if hasHi:
                  let xDstBase1 = int(xLocalTok + 32'i32) * WmmaStride64 + int(xColOff)
                  if myXTok1 >= 0'i32:
                    let xSrc = myXTok1 * nCols + kBase + cint(sp * 64) + xColOff
                    var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                    loadX4(x, xSrc, x0, x1, x2, x3)
                    loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                    wmmaStoreHalf4U64(sX, xDstBase1 + 0, x0, x1, x2, x3)
                    wmmaStoreHalf4U64(sX, xDstBase1 + 4, x4, x5, x6, x7)
                  elif xLocalTok < 16'i32 or pLen > 48'i32:
                    cast[ptr uint64](addr sX[xDstBase1 + 0])[] = 0'u64
                    cast[ptr uint64](addr sX[xDstBase1 + 4])[] = 0'u64
              hippoSyncthreads()

            if activeWarp:
              template stepGU(kOff: static int) =
                var fragB {.noinit.}: HippoWmmaTileFrag
                var fragAg {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragB, addr sX[bTileBase + kOff], WmmaStride64, lane16)
                wmmaLoadTile16(fragAg, addr sWg[aTileBase + kOff], WmmaStride64, lane16)
                cg = wmmaMmaNative(fragB, fragAg, cg)
                var fragAu {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragAu, addr sWu[aTileBase + kOff], WmmaStride64, lane16)
                cu = wmmaMmaNative(fragB, fragAu, cu)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16(fragB1, addr sX[bTileBase1 + kOff], WmmaStride64, lane16)
                    cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                    cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
              stepGU(0); stepGU(16); stepGU(32); stepGU(48)
            hippoSyncthreads()

        runSp(0); runSp(1); runSp(2); runSp(3)
        kBase = kBase + 256'i32

      if activeWarp:
        wmmaFinalizeAcc(cg); wmmaFinalizeAcc(cu)
        when tileBn == WmmaBn64:
          if activeWarp1:
            wmmaFinalizeAcc(cg1); wmmaFinalizeAcc(cu1)
      if (expertRows and 63'i32) == 0'i32 and rowBase + 64'i32 <= expertRows:
        # Opt #175: Coalesced 128-bit cacheable interOut epilogue reusing dead sWg (keeps interOut hot in L2 for moeDown).
        const EpStride = 68
        let rLocal = warpM * 16'i32 + lane16
        let r = rowBase + rLocal
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        if activeWarp:
          let tokBase = warpN * 16'i32 + laneHi
          for i in 0 ..< 8:
            let lt = tokBase + cint(i * 2)
            if lt < pLen:
              var gv = hippoWmmaGetF32(cg, i)
              var uv = hippoWmmaGetF32(cu, i)
              if dGateUp != nil:
                let pos = baseOff + pStart + lt
                let dBase = int64(pos) * int64(2'i32 * expertRows)
                gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
                uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
              sWg[int(lt) * EpStride + int(rLocal)] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)
          when tileBn == WmmaBn64:
            if activeWarp1:
              let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
              for i in 0 ..< 8:
                let lt = tokBase1 + cint(i * 2)
                if lt < pLen:
                  var gv = hippoWmmaGetF32(cg1, i)
                  var uv = hippoWmmaGetF32(cu1, i)
                  if dGateUp != nil:
                    let pos = baseOff + pStart + lt
                    let dBase = int64(pos) * int64(2'i32 * expertRows)
                    gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
                    uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
                  sWg[int(lt) * EpStride + int(rLocal)] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)
        hippoSyncthreads()
        let cOff = (tid and 7'i32) * 8'i32
        let tOff = tid shr 3'i32
        if tOff < pLen:
          let pos = baseOff + pStart + tOff
          let dstOff = pos * expertRows + rowBase + cOff
          let sOff = int(tOff) * EpStride + int(cOff)
          cast[ptr uint64](addr dst[dstOff])[] = cast[ptr uint64](addr sWg[sOff])[]
          cast[ptr uint64](addr dst[dstOff + 4'i32])[] = cast[ptr uint64](addr sWg[sOff + 4])[]
        when tileBn == WmmaBn64:
          if hasHi:
            let lt1 = tOff + 32'i32
            if lt1 < pLen:
              let pos = baseOff + pStart + lt1
              let dstOff = pos * expertRows + rowBase + cOff
              let sOff = int(lt1) * EpStride + int(cOff)
              cast[ptr uint64](addr dst[dstOff])[] = cast[ptr uint64](addr sWg[sOff])[]
              cast[ptr uint64](addr dst[dstOff + 4'i32])[] = cast[ptr uint64](addr sWg[sOff + 4])[]
        return
      let r = rowBase + warpM * 16'i32 + lane16
      if r < expertRows and activeWarp:
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let tokBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tokBase + cint(i * 2)
          if lt < pLen:
            let pos = baseOff + pStart + lt
            let outBase = pos * expertRows
            var gv = hippoWmmaGetF32(cg, i)
            var uv = hippoWmmaGetF32(cu, i)
            if dGateUp != nil:
              let dBase = int64(pos) * int64(2'i32 * expertRows)
              gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
              uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
            dst[outBase + r] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)
        when tileBn == WmmaBn64:
          if activeWarp1:
            let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let pos = baseOff + pStart + lt
                let outBase = pos * expertRows
                var gv = hippoWmmaGetF32(cg1, i)
                var uv = hippoWmmaGetF32(cu1, i)
                if dGateUp != nil:
                  let dBase = int64(pos) * int64(2'i32 * expertRows)
                  gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
                  uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
                dst[outBase + r] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)

  template defineMoeGateUpFlatQ5K(procName: untyped, tileBn: static int,
                                  xIsFp16: static bool = false) =
    proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  nCols, expertRows, topK: cint,
                  gateSliceBytes, upSliceBytes: int64,
                  dGateUp: ptr cfloat) {.hippoGlobal.} =
      ## Opt #187: 256T Flat-tile 64x{32,64} PipeX+Swz64 Q5_K Coal2 + 128-bit X loads + STS.64 unpack (0 LDG.U8).
      when HippoRuntime == "CUDA":
        const Stride64 = 64
      else:
        const Stride64 = WmmaStride64
      var sWg {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
      var sWu {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * Stride64, uint16]
      var sTok {.hippoShared.}: array[tileBn, cint]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32:
        return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wSubTid = tid and 127'i32
      let wIsUp = tid shr 7'i32
      let wLr = wSubTid shr 1'i32
      let wHalf = wSubTid and 1'i32
      let gRow = rowBase + wLr
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
      let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
      let wMat = if wIsUp == 0'i32: gw else: uw
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[uint16]](interOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          sTok[tid] = p shr 8'i32
        else:
          sTok[tid] = -1'i32
      hippoSyncthreads()

      let myXTok = sTok[xLocalTok]
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      var cg = hippoWmmaZeroF32()
      var cu = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        let myXTok1 = sTok[xLocalTok + 32'i32]
        let hasHi = pLen > 32'i32
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        var cg1 = hippoWmmaZeroF32()
        var cu1 = hippoWmmaZeroF32()

      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 176'i64
      when HippoRuntime == "CUDA":
        let swzW = (int(wLr) and 7) shl 3
        let swzX = (int(xLocalTok) and 7) shl 3
      else:
        let swzW = 0
        let swzX = 0
      let oLo0 = int(wLr) * Stride64 + ((int(wHalf) * 16) xor swzW)
      let oLo1 = int(wLr) * Stride64 + ((int(wHalf) * 16 + 8) xor swzW)
      let oHi0 = int(wLr) * Stride64 + ((int(wHalf) * 16 + 32) xor swzW)
      let oHi1 = int(wLr) * Stride64 + ((int(wHalf) * 16 + 40) xor swzW)
      let xDstBase = int(xLocalTok) * Stride64 + (int(xColOff) xor swzX)
      when tileBn == WmmaBn64:
        let xDstBase1 = xDstBase + 32 * Stride64

      let aRowOff = int(warpM * 16'i32)
      let bRowOff = int(warpN * 16'i32)
      let aTile = aRowOff * Stride64
      let bTile = bRowOff * Stride64
      when tileBn == WmmaBn64:
        let bTile1 = (bRowOff + 32) * Stride64

      when xIsFp16:
        let okX0 = if myXTok >= 0'i32: 1'i32 else: 0'i32
        let xRowOff0 = int64(if okX0 != 0'i32: myXTok else: 0'i32) * int64(nCols) + int64(xColOff)
        var xv0 {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0], okX0)
        when tileBn == WmmaBn64:
          let okX1 = if hasHi and myXTok1 >= 0'i32: 1'i32 else: 0'i32
          let xRowOff1 = int64(if okX1 != 0'i32: myXTok1 else: 0'i32) * int64(nCols) + int64(xColOff)
          var xv1 {.noinit.}: WmmaX16Dev
          if hasHi:
            wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1], okX1)

      var kBase = 0'i32
      while kBase < nCols:
        let blk = kBase shr 8'i32
        var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
        var qh0 = 0'u32; var qh1 = 0'u32; var qh2 = 0'u32; var qh3 = 0'u32
        var bs = 0'i64
        if gRow < expertRows:
          bs = int64(gRow) * rowStride + int64(blk) * 176'i64
          let qhOff = bs + 16'i64 + int64(wHalf * 16'i32)
          when declared(hippoLoadU64Aligned):
            let ha = hippoLoadU64Aligned(addr wMat[bs]); let hb = hippoLoadU64Aligned(addr wMat[bs + 8'i64])
            h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
            h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
            let qha = hippoLoadU64Aligned(addr wMat[qhOff]); let qhb = hippoLoadU64Aligned(addr wMat[qhOff + 8'i64])
            qh0 = uint32(qha and 0xFFFFFFFF'u64); qh1 = uint32(qha shr 32'u64)
            qh2 = uint32(qhb and 0xFFFFFFFF'u64); qh3 = uint32(qhb shr 32'u64)
          elif declared(hippoLoadU64):
            let ha = hippoLoadU64(addr wMat[bs]); let hb = hippoLoadU64(addr wMat[bs + 8'i64])
            h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
            h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
            let qha = hippoLoadU64(addr wMat[qhOff]); let qhb = hippoLoadU64(addr wMat[qhOff + 8'i64])
            qh0 = uint32(qha and 0xFFFFFFFF'u64); qh1 = uint32(qha shr 32'u64)
            qh2 = uint32(qhb and 0xFFFFFFFF'u64); qh3 = uint32(qhb shr 32'u64)
          else:
            h0 = hippoLoadU32(addr wMat[bs]); h1 = hippoLoadU32(addr wMat[bs + 4'i64])
            h2 = hippoLoadU32(addr wMat[bs + 8'i64]); h3 = hippoLoadU32(addr wMat[bs + 12'i64])
            qh0 = hippoLoadU32(addr wMat[qhOff]); qh1 = hippoLoadU32(addr wMat[qhOff + 4'i64])
            qh2 = hippoLoadU32(addr wMat[qhOff + 8'i64]); qh3 = hippoLoadU32(addr wMat[qhOff + 12'i64])
        let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

        template runSp(sp: static int) =
          block:
            if gRow < expertRows:
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
              let d0 = dAll * cfloat(sc0); let m0 = -(dMin * cfloat(mn0))
              let d1 = dAll * cfloat(sc1); let m1 = -(dMin * cfloat(mn1))
              let qb = bs + 48'i64 + int64(sp * 32 + int(wHalf) * 16)
              const hShLo = uint32(sp * 2)
              const hShHi = uint32(sp * 2 + 1)
              template u5(q4w, qh4w: uint32, dstLo, dstHi: int) =
                block:
                  let b0 = q4w and 0xFF'u32; let b1 = (q4w shr 8'u32) and 0xFF'u32
                  let b2 = (q4w shr 16'u32) and 0xFF'u32; let b3 = q4w shr 24'u32
                  let hb0 = qh4w and 0xFF'u32; let hb1 = (qh4w shr 8'u32) and 0xFF'u32
                  let hb2 = (qh4w shr 16'u32) and 0xFF'u32; let hb3 = qh4w shr 24'u32
                  let v0 = hippoFmaf(d0, cfloat((b0 and 0x0F'u32) or (((hb0 shr hShLo) and 1'u32) shl 4'u32)), m0)
                  let v1 = hippoFmaf(d0, cfloat((b1 and 0x0F'u32) or (((hb1 shr hShLo) and 1'u32) shl 4'u32)), m0)
                  let v2 = hippoFmaf(d0, cfloat((b2 and 0x0F'u32) or (((hb2 shr hShLo) and 1'u32) shl 4'u32)), m0)
                  let v3 = hippoFmaf(d0, cfloat((b3 and 0x0F'u32) or (((hb3 shr hShLo) and 1'u32) shl 4'u32)), m0)
                  let v4 = hippoFmaf(d1, cfloat((b0 shr 4'u32) or (((hb0 shr hShHi) and 1'u32) shl 4'u32)), m1)
                  let v5 = hippoFmaf(d1, cfloat((b1 shr 4'u32) or (((hb1 shr hShHi) and 1'u32) shl 4'u32)), m1)
                  let v6 = hippoFmaf(d1, cfloat((b2 shr 4'u32) or (((hb2 shr hShHi) and 1'u32) shl 4'u32)), m1)
                  let v7 = hippoFmaf(d1, cfloat((b3 shr 4'u32) or (((hb3 shr hShHi) and 1'u32) shl 4'u32)), m1)
                  if wIsUp == 0'i32:
                    wmmaStoreHalf4U64(sWg, dstLo, v0, v1, v2, v3)
                    wmmaStoreHalf4U64(sWg, dstHi, v4, v5, v6, v7)
                  else:
                    wmmaStoreHalf4U64(sWu, dstLo, v0, v1, v2, v3)
                    wmmaStoreHalf4U64(sWu, dstHi, v4, v5, v6, v7)
              when declared(hippoLoadU64Aligned):
                let q64a = hippoLoadU64Aligned(addr wMat[qb]); let q64b = hippoLoadU64Aligned(addr wMat[qb + 8'i64])
                u5(uint32(q64a and 0xFFFFFFFF'u64), qh0, oLo0, oHi0)
                u5(uint32(q64a shr 32'u64), qh1, oLo0 + 4, oHi0 + 4)
                u5(uint32(q64b and 0xFFFFFFFF'u64), qh2, oLo1, oHi1)
                u5(uint32(q64b shr 32'u64), qh3, oLo1 + 4, oHi1 + 4)
              elif declared(hippoLoadU64):
                let q64a = hippoLoadU64(addr wMat[qb]); let q64b = hippoLoadU64(addr wMat[qb + 8'i64])
                u5(uint32(q64a and 0xFFFFFFFF'u64), qh0, oLo0, oHi0)
                u5(uint32(q64a shr 32'u64), qh1, oLo0 + 4, oHi0 + 4)
                u5(uint32(q64b and 0xFFFFFFFF'u64), qh2, oLo1, oHi1)
                u5(uint32(q64b shr 32'u64), qh3, oLo1 + 4, oHi1 + 4)
              else:
                u5(hippoLoadU32(addr wMat[qb]), qh0, oLo0, oHi0)
                u5(hippoLoadU32(addr wMat[qb + 4'i64]), qh1, oLo0 + 4, oHi0 + 4)
                u5(hippoLoadU32(addr wMat[qb + 8'i64]), qh2, oLo1, oHi1)
                u5(hippoLoadU32(addr wMat[qb + 12'i64]), qh3, oLo1 + 4, oHi1 + 4)
            else:
              if wIsUp == 0'i32:
                cast[ptr uint64](addr sWg[oLo0])[] = 0'u64; cast[ptr uint64](addr sWg[oLo0 + 4])[] = 0'u64
                cast[ptr uint64](addr sWg[oLo1])[] = 0'u64; cast[ptr uint64](addr sWg[oLo1 + 4])[] = 0'u64
                cast[ptr uint64](addr sWg[oHi0])[] = 0'u64; cast[ptr uint64](addr sWg[oHi0 + 4])[] = 0'u64
                cast[ptr uint64](addr sWg[oHi1])[] = 0'u64; cast[ptr uint64](addr sWg[oHi1 + 4])[] = 0'u64
              else:
                cast[ptr uint64](addr sWu[oLo0])[] = 0'u64; cast[ptr uint64](addr sWu[oLo0 + 4])[] = 0'u64
                cast[ptr uint64](addr sWu[oLo1])[] = 0'u64; cast[ptr uint64](addr sWu[oLo1 + 4])[] = 0'u64
                cast[ptr uint64](addr sWu[oHi0])[] = 0'u64; cast[ptr uint64](addr sWu[oHi0 + 4])[] = 0'u64
                cast[ptr uint64](addr sWu[oHi1])[] = 0'u64; cast[ptr uint64](addr sWu[oHi1 + 4])[] = 0'u64

            when xIsFp16:
              wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
              when tileBn == WmmaBn64:
                if hasHi:
                  wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
            else:
              if myXTok >= 0'i32:
                let xSrc = myXTok * nCols + kBase + cint(sp * 64) + xColOff
                var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                loadX4(x, xSrc, x0, x1, x2, x3)
                loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                wmmaStoreHalf4U64(sX, xDstBase + 0, x0, x1, x2, x3)
                wmmaStoreHalf4U64(sX, xDstBase + 4, x4, x5, x6, x7)
              elif xLocalTok < 16'i32 or pLen > 16'i32:
                cast[ptr uint64](addr sX[xDstBase + 0])[] = 0'u64
                cast[ptr uint64](addr sX[xDstBase + 4])[] = 0'u64
              when tileBn == WmmaBn64:
                if hasHi:
                  if myXTok1 >= 0'i32:
                    let xSrc = myXTok1 * nCols + kBase + cint(sp * 64) + xColOff
                    var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                    loadX4(x, xSrc, x0, x1, x2, x3)
                    loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                    wmmaStoreHalf4U64(sX, xDstBase1 + 0, x0, x1, x2, x3)
                    wmmaStoreHalf4U64(sX, xDstBase1 + 4, x4, x5, x6, x7)
                  elif xLocalTok < 16'i32 or pLen > 48'i32:
                    cast[ptr uint64](addr sX[xDstBase1 + 0])[] = 0'u64
                    cast[ptr uint64](addr sX[xDstBase1 + 4])[] = 0'u64
            hippoSyncthreads()

            when xIsFp16:
              let nxtCol = kBase + cint(sp * 64 + 64)
              if nxtCol < nCols:
                wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0 + int64(nxtCol)], okX0)
                when tileBn == WmmaBn64:
                  if hasHi:
                    wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1 + int64(nxtCol)], okX1)

            if activeWarp:
              template stepGU(kOff: static int) =
                var fragB {.noinit.}: HippoWmmaTileFrag
                var fragAg {.noinit.}: HippoWmmaTileFrag
                when HippoRuntime == "CUDA":
                  wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                  wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                else:
                  wmmaLoadTile16(fragB, addr sX[bTile + kOff], Stride64, lane16)
                  wmmaLoadTile16(fragAg, addr sWg[aTile + kOff], Stride64, lane16)
                cg = wmmaMmaNative(fragB, fragAg, cg)
                var fragAu {.noinit.}: HippoWmmaTileFrag
                when HippoRuntime == "CUDA":
                  wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                else:
                  wmmaLoadTile16(fragAu, addr sWu[aTile + kOff], Stride64, lane16)
                cu = wmmaMmaNative(fragB, fragAu, cu)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    when HippoRuntime == "CUDA":
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff + 32, kOff)
                    else:
                      wmmaLoadTile16(fragB1, addr sX[bTile1 + kOff], Stride64, lane16)
                    cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                    cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
              stepGU(0); stepGU(16); stepGU(32); stepGU(48)
            hippoSyncthreads()

        runSp(0); runSp(1); runSp(2); runSp(3)
        kBase = kBase + 256'i32

      if activeWarp:
        wmmaFinalizeAcc(cg)
        wmmaFinalizeAcc(cu)
        when tileBn == WmmaBn64:
          if activeWarp1:
            wmmaFinalizeAcc(cg1)
            wmmaFinalizeAcc(cu1)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < expertRows and activeWarp:
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let tokBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tokBase + cint(i * 2)
          if lt < pLen:
            let pos = baseOff + pStart + lt
            let outBase = pos * expertRows
            var gv = hippoWmmaGetF32(cg, i)
            var uv = hippoWmmaGetF32(cu, i)
            if dGateUp != nil:
              let dBase = int64(pos) * int64(2'i32 * expertRows)
              gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
              uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
            dst[outBase + r] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)
        when tileBn == WmmaBn64:
          if activeWarp1:
            let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let pos = baseOff + pStart + lt
                let outBase = pos * expertRows
                var gv = hippoWmmaGetF32(cg1, i)
                var uv = hippoWmmaGetF32(cu1, i)
                if dGateUp != nil:
                  let dBase = int64(pos) * int64(2'i32 * expertRows)
                  gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
                  uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
                dst[outBase + r] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)

  template defineMoeGateUpFlatQ6K(procName: untyped, tileBn: static int,
                                  xIsFp16: static bool = false) =
    proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  nCols, expertRows, topK: cint,
                  gateSliceBytes, upSliceBytes: int64,
                  dGateUp: ptr cfloat) {.hippoGlobal.} =
      ## 256T Flat-tile 64x{32,64} Par-sW Q6_K Coal4 + 128-col reuse (CUDA LDSM/native MMA, optional FP16 x).
      var sWg {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sWu {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * WmmaStride64, uint16]
      var sTok {.hippoShared.}: array[tileBn, cint]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32:
        return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wSubTid = tid and 127'i32
      let wIsUp = tid shr 7'i32
      let wLr0 = wSubTid shr 2'i32
      let wQ4 = wSubTid and 3'i32
      let wHalf = wQ4 shr 1'i32
      let gRow0 = rowBase + wLr0
      let gRow1 = gRow0 + 32'i32
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
      let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
      let wMat = if wIsUp == 0'i32: gw else: uw
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[uint16]](interOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          sTok[tid] = p shr 8'i32
        else:
          sTok[tid] = -1'i32
      hippoSyncthreads()

      let myXTok = sTok[xLocalTok]
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      let bTileBase = int(warpN * 16'i32) * WmmaStride64
      let aTileBase = int(warpM * 16'i32) * WmmaStride64
      var cg = hippoWmmaZeroF32()
      var cu = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        let myXTok1 = sTok[xLocalTok + 32'i32]
        let hasHi = pLen > 32'i32
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        let bTileBase1 = int(warpN * 16'i32 + 32'i32) * WmmaStride64
        var cg1 = hippoWmmaZeroF32()
        var cu1 = hippoWmmaZeroF32()

      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 210'i64
      let oLo0 = int(wLr0) * WmmaStride64 + int(wQ4) * 8
      let oLo1 = int(wLr0 + 32'i32) * WmmaStride64 + int(wQ4) * 8

      var kBase = 0'i32
      while kBase < nCols:
        let blk = kBase shr 8'i32
        let h2 = (kBase shr 7'i32) and 1'i32
        let qlOff0 = int64(h2 * 64'i32 + wQ4 * 8'i32)
        let qhOff = 128'i64 + int64(h2 * 32'i32 + wQ4 * 8'i32)
        let scBaseOff = 192'i64 + int64(h2 * 8'i32)
        let scShift = uint32(wHalf * 8'i32)

        var ql0a0 = 0'u32; var ql0a1 = 0'u32; var ql1a0 = 0'u32; var ql1a1 = 0'u32; var qha0 = 0'u32; var qha1 = 0'u32
        var s0a = 0.0'f32; var s1a = 0.0'f32; var s2a = 0.0'f32; var s3a = 0.0'f32
        if gRow0 < expertRows:
          let bs = int64(gRow0) * rowStride + int64(blk) * 210'i64
          let ds = hippoHalfToFloat(uint16(wMat[bs + 208'i64]) or (uint16(wMat[bs + 209'i64]) shl 8))
          when declared(hippoLoadU64):
            let sc64 = hippoLoadU64(addr wMat[bs + scBaseOff])
            s0a = ds * cfloat(cast[int8](uint8((sc64 shr scShift) and 0xFF'u64)))
            s1a = ds * cfloat(cast[int8](uint8((sc64 shr (scShift + 16'u32)) and 0xFF'u64)))
            s2a = ds * cfloat(cast[int8](uint8((sc64 shr (scShift + 32'u32)) and 0xFF'u64)))
            s3a = ds * cfloat(cast[int8](uint8((sc64 shr (scShift + 48'u32)) and 0xFF'u64)))
            let t0 = hippoLoadU64(addr wMat[bs + qlOff0]); let t1 = hippoLoadU64(addr wMat[bs + qlOff0 + 32'i64])
            let th = hippoLoadU64(addr wMat[bs + qhOff])
            ql0a0 = uint32(t0 and 0xFFFFFFFF'u64); ql0a1 = uint32(t0 shr 32'u64)
            ql1a0 = uint32(t1 and 0xFFFFFFFF'u64); ql1a1 = uint32(t1 shr 32'u64)
            qha0 = uint32(th and 0xFFFFFFFF'u64); qha1 = uint32(th shr 32'u64)
          else:
            let scRel = scBaseOff + int64(wHalf)
            s0a = ds * cfloat(cast[int8](wMat[bs + scRel])); s1a = ds * cfloat(cast[int8](wMat[bs + scRel + 2'i64]))
            s2a = ds * cfloat(cast[int8](wMat[bs + scRel + 4'i64])); s3a = ds * cfloat(cast[int8](wMat[bs + scRel + 6'i64]))
            ql0a0 = hippoLoadU32(addr wMat[bs + qlOff0]); ql0a1 = hippoLoadU32(addr wMat[bs + qlOff0 + 4'i64])
            ql1a0 = hippoLoadU32(addr wMat[bs + qlOff0 + 32'i64]); ql1a1 = hippoLoadU32(addr wMat[bs + qlOff0 + 36'i64])
            qha0 = hippoLoadU32(addr wMat[bs + qhOff]); qha1 = hippoLoadU32(addr wMat[bs + qhOff + 4'i64])

        var ql0b0 = 0'u32; var ql0b1 = 0'u32; var ql1b0 = 0'u32; var ql1b1 = 0'u32; var qhb0 = 0'u32; var qhb1 = 0'u32
        var s0b = 0.0'f32; var s1b = 0.0'f32; var s2b = 0.0'f32; var s3b = 0.0'f32
        if gRow1 < expertRows:
          let bs = int64(gRow1) * rowStride + int64(blk) * 210'i64
          let ds = hippoHalfToFloat(uint16(wMat[bs + 208'i64]) or (uint16(wMat[bs + 209'i64]) shl 8))
          when declared(hippoLoadU64):
            let sc64 = hippoLoadU64(addr wMat[bs + scBaseOff])
            s0b = ds * cfloat(cast[int8](uint8((sc64 shr scShift) and 0xFF'u64)))
            s1b = ds * cfloat(cast[int8](uint8((sc64 shr (scShift + 16'u32)) and 0xFF'u64)))
            s2b = ds * cfloat(cast[int8](uint8((sc64 shr (scShift + 32'u32)) and 0xFF'u64)))
            s3b = ds * cfloat(cast[int8](uint8((sc64 shr (scShift + 48'u32)) and 0xFF'u64)))
            let t0 = hippoLoadU64(addr wMat[bs + qlOff0]); let t1 = hippoLoadU64(addr wMat[bs + qlOff0 + 32'i64])
            let th = hippoLoadU64(addr wMat[bs + qhOff])
            ql0b0 = uint32(t0 and 0xFFFFFFFF'u64); ql0b1 = uint32(t0 shr 32'u64)
            ql1b0 = uint32(t1 and 0xFFFFFFFF'u64); ql1b1 = uint32(t1 shr 32'u64)
            qhb0 = uint32(th and 0xFFFFFFFF'u64); qhb1 = uint32(th shr 32'u64)
          else:
            let scRel = scBaseOff + int64(wHalf)
            s0b = ds * cfloat(cast[int8](wMat[bs + scRel])); s1b = ds * cfloat(cast[int8](wMat[bs + scRel + 2'i64]))
            s2b = ds * cfloat(cast[int8](wMat[bs + scRel + 4'i64])); s3b = ds * cfloat(cast[int8](wMat[bs + scRel + 6'i64]))
            ql0b0 = hippoLoadU32(addr wMat[bs + qlOff0]); ql0b1 = hippoLoadU32(addr wMat[bs + qlOff0 + 4'i64])
            ql1b0 = hippoLoadU32(addr wMat[bs + qlOff0 + 32'i64]); ql1b1 = hippoLoadU32(addr wMat[bs + qlOff0 + 36'i64])
            qhb0 = hippoLoadU32(addr wMat[bs + qhOff]); qhb1 = hippoLoadU32(addr wMat[bs + qhOff + 4'i64])

        template runNib(hiNib: static int, aA, aB, bA, bB: cfloat, kOffIn: cint) =
          block:
            const qlShift = uint32(hiNib * 4)
            const qhShift0 = uint32(hiNib * 4)
            const qhShift1 = uint32(hiNib * 4 + 2)
            template emitRow(gR: cint, w00, w01, w10, w11, wh0, wh1: uint32, sA, sB: cfloat, oLo: int) =
              block:
                if gR < expertRows:
                  template u4(qlw0, qlw1, qhw: uint32, off: int) =
                    block:
                      let v0 = hippoFloatToHalf(sA * cfloat(cint(((qlw0 and 0xFF'u32) shr qlShift and 0x0F'u32) or (((qhw and 0xFF'u32) shr qhShift0 and 3'u32) shl 4'u32)) - 32'i32))
                      let v1 = hippoFloatToHalf(sA * cfloat(cint((((qlw0 shr 8'u32) and 0xFF'u32) shr qlShift and 0x0F'u32) or ((((qhw shr 8'u32) and 0xFF'u32) shr qhShift0 and 3'u32) shl 4'u32)) - 32'i32))
                      let v2 = hippoFloatToHalf(sA * cfloat(cint((((qlw0 shr 16'u32) and 0xFF'u32) shr qlShift and 0x0F'u32) or ((((qhw shr 16'u32) and 0xFF'u32) shr qhShift0 and 3'u32) shl 4'u32)) - 32'i32))
                      let v3 = hippoFloatToHalf(sA * cfloat(cint(((qlw0 shr 24'u32) shr qlShift and 0x0F'u32) or (((qhw shr 24'u32) shr qhShift0 and 3'u32) shl 4'u32)) - 32'i32))
                      let v4 = hippoFloatToHalf(sB * cfloat(cint(((qlw1 and 0xFF'u32) shr qlShift and 0x0F'u32) or (((qhw and 0xFF'u32) shr qhShift1 and 3'u32) shl 4'u32)) - 32'i32))
                      let v5 = hippoFloatToHalf(sB * cfloat(cint((((qlw1 shr 8'u32) and 0xFF'u32) shr qlShift and 0x0F'u32) or ((((qhw shr 8'u32) and 0xFF'u32) shr qhShift1 and 3'u32) shl 4'u32)) - 32'i32))
                      let v6 = hippoFloatToHalf(sB * cfloat(cint((((qlw1 shr 16'u32) and 0xFF'u32) shr qlShift and 0x0F'u32) or ((((qhw shr 16'u32) and 0xFF'u32) shr qhShift1 and 3'u32) shl 4'u32)) - 32'i32))
                      let v7 = hippoFloatToHalf(sB * cfloat(cint(((qlw1 shr 24'u32) shr qlShift and 0x0F'u32) or (((qhw shr 24'u32) shr qhShift1 and 3'u32) shl 4'u32)) - 32'i32))
                      if wIsUp == 0'i32:
                        sWg[oLo + off + 0] = v0; sWg[oLo + off + 1] = v1; sWg[oLo + off + 2] = v2; sWg[oLo + off + 3] = v3
                        sWg[oLo + 32 + off + 0] = v4; sWg[oLo + 32 + off + 1] = v5; sWg[oLo + 32 + off + 2] = v6; sWg[oLo + 32 + off + 3] = v7
                      else:
                        sWu[oLo + off + 0] = v0; sWu[oLo + off + 1] = v1; sWu[oLo + off + 2] = v2; sWu[oLo + off + 3] = v3
                        sWu[oLo + 32 + off + 0] = v4; sWu[oLo + 32 + off + 1] = v5; sWu[oLo + 32 + off + 2] = v6; sWu[oLo + 32 + off + 3] = v7
                  u4(w00, w10, wh0, 0); u4(w01, w11, wh1, 4)
                else:
                  if wIsUp == 0'i32:
                    for j in 0 ..< 8: sWg[oLo + j] = 0'u16; sWg[oLo + 32 + j] = 0'u16
                  else:
                    for j in 0 ..< 8: sWu[oLo + j] = 0'u16; sWu[oLo + 32 + j] = 0'u16
            emitRow(gRow0, ql0a0, ql0a1, ql1a0, ql1a1, qha0, qha1, aA, aB, oLo0)
            emitRow(gRow1, ql0b0, ql0b1, ql1b0, ql1b1, qhb0, qhb1, bA, bB, oLo1)

            let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
            if myXTok >= 0'i32:
              let xSrc = myXTok * nCols + kOffIn + xColOff
              when xIsFp16:
                wmmaDevMemcpy(addr sX[xDstBase], addr x16[xSrc], 16.csize_t)
              else:
                var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                loadX4(x, xSrc, x0, x1, x2, x3)
                loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                wmmaStoreHalf4U64(sX, xDstBase + 0, x0, x1, x2, x3)
                wmmaStoreHalf4U64(sX, xDstBase + 4, x4, x5, x6, x7)
            elif xLocalTok < 16'i32 or pLen > 16'i32:
              cast[ptr uint64](addr sX[xDstBase + 0])[] = 0'u64
              cast[ptr uint64](addr sX[xDstBase + 4])[] = 0'u64
            when tileBn == WmmaBn64:
              if hasHi:
                let xDstBase1 = int(xLocalTok + 32'i32) * WmmaStride64 + int(xColOff)
                if myXTok1 >= 0'i32:
                  let xSrc = myXTok1 * nCols + kOffIn + xColOff
                  when xIsFp16:
                    wmmaDevMemcpy(addr sX[xDstBase1], addr x16[xSrc], 16.csize_t)
                  else:
                    var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                    loadX4(x, xSrc, x0, x1, x2, x3)
                    loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                    wmmaStoreHalf4U64(sX, xDstBase1 + 0, x0, x1, x2, x3)
                    wmmaStoreHalf4U64(sX, xDstBase1 + 4, x4, x5, x6, x7)
                elif xLocalTok < 16'i32 or pLen > 48'i32:
                  cast[ptr uint64](addr sX[xDstBase1 + 0])[] = 0'u64
                  cast[ptr uint64](addr sX[xDstBase1 + 4])[] = 0'u64
            hippoSyncthreads()

            if activeWarp:
              template stepGU(kOff: static int) =
                var fragB {.noinit.}: HippoWmmaTileFrag
                var fragAg {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragB, addr sX[bTileBase + kOff], WmmaStride64, lane16)
                wmmaLoadTile16(fragAg, addr sWg[aTileBase + kOff], WmmaStride64, lane16)
                cg = wmmaMmaNative(fragB, fragAg, cg)
                var fragAu {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragAu, addr sWu[aTileBase + kOff], WmmaStride64, lane16)
                cu = wmmaMmaNative(fragB, fragAu, cu)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16(fragB1, addr sX[bTileBase1 + kOff], WmmaStride64, lane16)
                    cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                    cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
              stepGU(0); stepGU(16); stepGU(32); stepGU(48)
            hippoSyncthreads()

        runNib(0, s0a, s1a, s0b, s1b, kBase)
        runNib(1, s2a, s3a, s2b, s3b, kBase + 64'i32)
        kBase = kBase + 128'i32

      if activeWarp:
        wmmaFinalizeAcc(cg); wmmaFinalizeAcc(cu)
        when tileBn == WmmaBn64:
          if activeWarp1:
            wmmaFinalizeAcc(cg1); wmmaFinalizeAcc(cu1)
      if (expertRows and 63'i32) == 0'i32 and rowBase + 64'i32 <= expertRows:
        # Opt #175: Coalesced 128-bit cacheable interOut epilogue reusing dead sWg (keeps interOut hot in L2 for moeDown).
        const EpStride = 68
        let rLocal = warpM * 16'i32 + lane16
        let r = rowBase + rLocal
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        if activeWarp:
          let tokBase = warpN * 16'i32 + laneHi
          for i in 0 ..< 8:
            let lt = tokBase + cint(i * 2)
            if lt < pLen:
              var gv = hippoWmmaGetF32(cg, i)
              var uv = hippoWmmaGetF32(cu, i)
              if dGateUp != nil:
                let pos = baseOff + pStart + lt
                let dBase = int64(pos) * int64(2'i32 * expertRows)
                gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
                uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
              sWg[int(lt) * EpStride + int(rLocal)] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)
          when tileBn == WmmaBn64:
            if activeWarp1:
              let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
              for i in 0 ..< 8:
                let lt = tokBase1 + cint(i * 2)
                if lt < pLen:
                  var gv = hippoWmmaGetF32(cg1, i)
                  var uv = hippoWmmaGetF32(cu1, i)
                  if dGateUp != nil:
                    let pos = baseOff + pStart + lt
                    let dBase = int64(pos) * int64(2'i32 * expertRows)
                    gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
                    uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
                  sWg[int(lt) * EpStride + int(rLocal)] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)
        hippoSyncthreads()
        let cOff = (tid and 7'i32) * 8'i32
        let tOff = tid shr 3'i32
        if tOff < pLen:
          let pos = baseOff + pStart + tOff
          let dstOff = pos * expertRows + rowBase + cOff
          let sOff = int(tOff) * EpStride + int(cOff)
          cast[ptr uint64](addr dst[dstOff])[] = cast[ptr uint64](addr sWg[sOff])[]
          cast[ptr uint64](addr dst[dstOff + 4'i32])[] = cast[ptr uint64](addr sWg[sOff + 4])[]
        when tileBn == WmmaBn64:
          if hasHi:
            let lt1 = tOff + 32'i32
            if lt1 < pLen:
              let pos = baseOff + pStart + lt1
              let dstOff = pos * expertRows + rowBase + cOff
              let sOff = int(lt1) * EpStride + int(cOff)
              cast[ptr uint64](addr dst[dstOff])[] = cast[ptr uint64](addr sWg[sOff])[]
              cast[ptr uint64](addr dst[dstOff + 4'i32])[] = cast[ptr uint64](addr sWg[sOff + 4])[]
        return
      let r = rowBase + warpM * 16'i32 + lane16
      if r < expertRows and activeWarp:
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let tokBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tokBase + cint(i * 2)
          if lt < pLen:
            let pos = baseOff + pStart + lt
            let outBase = pos * expertRows
            var gv = hippoWmmaGetF32(cg, i)
            var uv = hippoWmmaGetF32(cu, i)
            if dGateUp != nil:
              let dBase = int64(pos) * int64(2'i32 * expertRows)
              gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
              uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
            dst[outBase + r] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)
        when tileBn == WmmaBn64:
          if activeWarp1:
            let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let pos = baseOff + pStart + lt
                let outBase = pos * expertRows
                var gv = hippoWmmaGetF32(cg1, i)
                var uv = hippoWmmaGetF32(cu1, i)
                if dGateUp != nil:
                  let dBase = int64(pos) * int64(2'i32 * expertRows)
                  gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
                  uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
                dst[outBase + r] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)

  defineMoeGateUpFlatQ4K(moeGateUpFlat32ParSkipQ4KKernel, WmmaBn32)
  defineMoeGateUpFlatQ4K(moeGateUpFlat64ParSkipQ4KKernel, WmmaBn64)
  defineMoeGateUpFlatQ4K(moeGateUpFlat32ParSkipQ4KF16XKernel, WmmaBn32, true)
  defineMoeGateUpFlatQ4K(moeGateUpFlat64ParSkipQ4KF16XKernel, WmmaBn64, true)

  when HippoRuntime == "CUDA":
    {.push stackTrace: off, checks: off.}
    template defineMoeGateUpFlat128Q4K(procName: untyped, tileBn: static int,
                                       xIsFp16: static bool = false) =
      proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                    countsData, offsetsData, tilesData, pairsData: ptr int32,
                    nCols, expertRows, topK: cint,
                    gateSliceBytes, upSliceBytes: int64,
                    dGateUp: ptr cfloat)
          {.exportc, codegenDecl: (when tileBn == WmmaBn32: "__global__ __launch_bounds__(512, 2) $# $#$#" else: "__global__ __launch_bounds__(512, 1) $# $#$#").} =
        ## Opt #178/#180: 512T (16W = 8Mx2N) Flat-tile 128x{32,64} Swz64 0-bank-conflict ldmatrix + 0-shuffle native epilogue Q4_K MoE Gate+Up.
        const Stride64 = 64
        var sWg {.hippoShared16.}: array[128 * Stride64, uint16]
        var sWu {.hippoShared16.}: array[128 * Stride64, uint16]
        var sX {.hippoShared16.}: array[tileBn * Stride64, uint16]
        var sTok {.hippoShared.}: array[tileBn, cint]

        let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
        if tp < 0'i32:
          return
        let eidx = tp shr 16'i32
        let pStart = tp and 0xFFFF'i32
        let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
        let pLen = min(tileBn.cint, cnt - pStart)
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let warpM = warpId shr 1'i32
        let warpN = warpId and 1'i32

        let rowBase = cint(blockIdx.x) * 128'i32
        let wSubTid = tid and 255'i32
        let wIsUp = tid shr 8'i32
        let wLr = wSubTid shr 1'i32
        let wHalf = wSubTid and 1'i32
        let gRow = rowBase + wLr
        let xLocalTok = tid shr 3'i32
        let xColOff = (tid and 7'i32) * 8'i32

        let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
        let pairs = cast[ptr UncheckedArray[int32]](pairsData)
        let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
        let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
        let wMat = if wIsUp == 0'i32: gw else: uw
        when xIsFp16:
          let x16 = cast[ptr UncheckedArray[uint16]](xData)
        else:
          let x = cast[ptr UncheckedArray[cfloat]](xData)
        let dst = cast[ptr UncheckedArray[uint16]](interOut)

        if tid < tileBn.cint:
          if tid < pLen:
            let p = pairs[baseOff + pStart + tid]
            sTok[tid] = p shr 8'i32
          else:
            sTok[tid] = -1'i32
        hippoSyncthreads()

        let xInRange = xLocalTok < tileBn.cint
        let myXTok = if xInRange: sTok[xLocalTok] else: -1'i32
        let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
        let bRowOff = int(warpN * 16'i32)
        let aRowOff = int(warpM * 16'i32)
        var cg = hippoWmmaZeroF32()
        var cu = hippoWmmaZeroF32()
        when tileBn == WmmaBn64:
          let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
          let bRowOff1 = bRowOff + 32
          var cg1 = hippoWmmaZeroF32()
          var cu1 = hippoWmmaZeroF32()

        let nBlocks = nCols div 256'i32
        let rowStride = int64(nBlocks) * 144'i64
        let rowBaseBytes = int64(gRow) * rowStride
        let rowOk = gRow < expertRows
        let oLoA = wLr * Stride64.cint + ((wHalf * 16'i32) xor ((wLr and 7'i32) shl 3'i32))
        let xDstBase = cint(xLocalTok) * Stride64.cint + (xColOff xor ((xLocalTok and 7'i32) shl 3'i32))
        when xIsFp16:
          let ok0 = if myXTok >= 0'i32: 1'i32 else: 0'i32
          var xv0 {.noinit.}: WmmaX16Dev
          if xInRange:
            wmmaLoad16BOutDev(addr xv0, addr x16[myXTok * nCols + xColOff], ok0)

        const usePipeW = (tileBn == WmmaBn64) and xIsFp16 and declared(hippoLoadU64)
        var ha = 0'u64; var hb = 0'u64; var q64a = 0'u64; var q64b = 0'u64
        when usePipeW:
          if rowOk:
            ha = hippoLoadU64Aligned(addr wMat[rowBaseBytes])
            hb = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 8'i64])
            let qb0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
            q64a = hippoLoadU64Aligned(addr wMat[qb0])
            q64b = hippoLoadU64Aligned(addr wMat[qb0 + 8'i64])

        var kBase = 0'i32
        while kBase < nCols:
          let blk = kBase shr 8'i32
          let bs = rowBaseBytes + int64(blk) * 144'i64
          var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
          when usePipeW:
            h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
            h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
          else:
            if rowOk:
              let haL = hippoLoadU64Aligned(addr wMat[bs])
              let hbL = hippoLoadU64Aligned(addr wMat[bs + 8'i64])
              h0 = uint32(haL and 0xFFFFFFFF'u64); h1 = uint32(haL shr 32'u64)
              h2 = uint32(hbL and 0xFFFFFFFF'u64); h3 = uint32(hbL shr 32'u64)
          let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

          template runSp128(sp: static int) =
            block:
              let oLoB = oLoA xor 8'i32
              let oHiA = oLoA xor 32'i32
              let oHiB = oLoA xor 40'i32
              if rowOk:
                var sc0, mn0, sc1, mn1: uint32
                getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
                let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
                let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
                let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
                let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
                template u4(q4w: uint32, dstLo, dstHi: int) =
                  var pLo, pHi: uint64
                  wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2, addr pLo, addr pHi)
                  if wIsUp == 0'i32:
                    cast[ptr uint64](addr sWg[dstLo])[] = pLo
                    cast[ptr uint64](addr sWg[dstHi])[] = pHi
                  else:
                    cast[ptr uint64](addr sWu[dstLo])[] = pLo
                    cast[ptr uint64](addr sWu[dstHi])[] = pHi
                when usePipeW:
                  u4(uint32(q64a and 0xFFFFFFFF'u64), oLoA, oHiA)
                  u4(uint32(q64a shr 32'u64), oLoA + 4, oHiA + 4)
                  u4(uint32(q64b and 0xFFFFFFFF'u64), oLoB, oHiB)
                  u4(uint32(q64b shr 32'u64), oLoB + 4, oHiB + 4)
                else:
                  let qb = bs + 16'i64 + int64(sp * 32 + int(wHalf) * 16)
                  let q64aL = hippoLoadU64Aligned(addr wMat[qb]); let q64bL = hippoLoadU64Aligned(addr wMat[qb + 8'i64])
                  u4(uint32(q64aL and 0xFFFFFFFF'u64), oLoA, oHiA)
                  u4(uint32(q64aL shr 32'u64), oLoA + 4, oHiA + 4)
                  u4(uint32(q64bL and 0xFFFFFFFF'u64), oLoB, oHiB)
                  u4(uint32(q64bL shr 32'u64), oLoB + 4, oHiB + 4)
              else:
                if wIsUp == 0'i32:
                  cast[ptr uint64](addr sWg[oLoA])[] = 0'u64; cast[ptr uint64](addr sWg[oLoA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oLoB])[] = 0'u64; cast[ptr uint64](addr sWg[oLoB + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oHiA])[] = 0'u64; cast[ptr uint64](addr sWg[oHiA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oHiB])[] = 0'u64; cast[ptr uint64](addr sWg[oHiB + 4])[] = 0'u64
                else:
                  cast[ptr uint64](addr sWu[oLoA])[] = 0'u64; cast[ptr uint64](addr sWu[oLoA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oLoB])[] = 0'u64; cast[ptr uint64](addr sWu[oLoB + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oHiA])[] = 0'u64; cast[ptr uint64](addr sWu[oHiA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oHiB])[] = 0'u64; cast[ptr uint64](addr sWu[oHiB + 4])[] = 0'u64

              when xIsFp16:
                if xInRange:
                  wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
                hippoSyncthreads()
                let nxtCol = kBase + cint((sp + 1) * 64)
                if nxtCol < nCols:
                  if xInRange:
                    wmmaLoad16BOutDev(addr xv0, addr x16[myXTok * nCols + nxtCol + xColOff], ok0)
                  when usePipeW:
                    if rowOk:
                      when sp < 3:
                        let nqb = bs + 16'i64 + int64((sp + 1) * 32 + int(wHalf) * 16)
                        q64a = hippoLoadU64Aligned(addr wMat[nqb])
                        q64b = hippoLoadU64Aligned(addr wMat[nqb + 8'i64])
                      else:
                        let nbs = bs + 144'i64
                        ha = hippoLoadU64Aligned(addr wMat[nbs])
                        hb = hippoLoadU64Aligned(addr wMat[nbs + 8'i64])
                        let nqb = nbs + 16'i64 + int64(wHalf * 16'i32)
                        q64a = hippoLoadU64Aligned(addr wMat[nqb])
                        q64b = hippoLoadU64Aligned(addr wMat[nqb + 8'i64])
              else:
                if xInRange:
                  if myXTok >= 0'i32:
                    let xSrc = myXTok * nCols + kBase + cint(sp * 64) + xColOff
                    var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                    loadX4(x, xSrc, x0, x1, x2, x3)
                    loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                    wmmaStoreHalf4U64(sX, xDstBase + 0, x0, x1, x2, x3)
                    wmmaStoreHalf4U64(sX, xDstBase + 4, x4, x5, x6, x7)
                  else:
                    cast[ptr uint64](addr sX[xDstBase + 0])[] = 0'u64
                    cast[ptr uint64](addr sX[xDstBase + 4])[] = 0'u64
                hippoSyncthreads()

              if activeWarp:
                template stepGU0(kOff: static int) =
                  var fragB {.noinit.}: HippoWmmaTileFrag
                  var fragAg {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                  wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                  cg = wmmaMmaNative(fragB, fragAg, cg)
                  var fragAu {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                  cu = wmmaMmaNative(fragB, fragAu, cu)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    template stepGU2(kOff: static int) =
                      var fragB {.noinit.}: HippoWmmaTileFrag
                      var fragAg {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                      wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                      cg = wmmaMmaNative(fragB, fragAg, cg)
                      var fragAu {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                      cu = wmmaMmaNative(fragB, fragAu, cu)
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, kOff)
                      cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                      cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
                    stepGU2(0); stepGU2(16); stepGU2(32); stepGU2(48)
                  else:
                    stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
                else:
                  stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
              hippoSyncthreads()

          runSp128(0); runSp128(1); runSp128(2); runSp128(3)
          kBase = kBase + 256'i32

        # Opt #180: Zero-shuffle native CUDA m16n8k16 epilogue with packed 32-bit half2 shared stores (EpStride128=128 fits 64*128=8192 in sWg[128*64]).
        const EpStride128 = 128
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        let cLocal0 = warpM * 16'i32 + t2
        let cLocal1 = cLocal0 + 8'i32
        template storeGuTileNat(cgV, cuV: HippoWmmaFloat8, tokTileBase: cint) =
          let lt0 = tokTileBase + gE
          let lt1 = lt0 + 8'i32
          template emitPair(lt: cint, cLoc: cint, idx0, idx1: static int) =
            if lt < pLen:
              var g0 = hippoWmmaGetF32(cgV, idx0); var u0 = hippoWmmaGetF32(cuV, idx0)
              var g1 = hippoWmmaGetF32(cgV, idx1); var u1 = hippoWmmaGetF32(cuV, idx1)
              if dGateUp != nil:
                let pos = baseOff + pStart + lt
                let dBase = int64(pos) * int64(2'i32 * expertRows)
                let gr = int64(rowBase + cLoc)
                g0 = g0 + hippoHalfToFloat(dArr[dBase + gr])
                g1 = g1 + hippoHalfToFloat(dArr[dBase + gr + 1'i64])
                u0 = u0 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr])
                u1 = u1 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr + 1'i64])
              cast[ptr uint32](addr sWg[int(lt) * EpStride128 + int(cLoc)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(g0) * u0, wmmaFastSiluDev(g1) * u1)
          emitPair(lt0, cLocal0, 0, 1)
          emitPair(lt1, cLocal0, 2, 3)
          emitPair(lt0, cLocal1, 4, 5)
          emitPair(lt1, cLocal1, 6, 7)
        if activeWarp:
          storeGuTileNat(cg, cu, warpN * 16'i32)
          when tileBn == WmmaBn64:
            if activeWarp1:
              storeGuTileNat(cg1, cu1, warpN * 16'i32 + 32'i32)
        hippoSyncthreads()
        let cOff = (tid and 15'i32) * 8'i32
        let tOff = tid shr 4'i32
        if tOff < pLen:
          let pos = baseOff + pStart + tOff
          let dstOff = pos * expertRows + rowBase + cOff
          let sOff = int(tOff) * EpStride128 + int(cOff)
          wmmaStore16BNtDev(addr dst[dstOff],
                            cast[ptr uint64](addr sWg[sOff])[],
                            cast[ptr uint64](addr sWg[sOff + 4])[])
        when tileBn == WmmaBn64:
          let lt1 = tOff + 32'i32
          if lt1 < pLen:
            let pos = baseOff + pStart + lt1
            let dstOff = pos * expertRows + rowBase + cOff
            let sOff = int(lt1) * EpStride128 + int(cOff)
            wmmaStore16BNtDev(addr dst[dstOff],
                              cast[ptr uint64](addr sWg[sOff])[],
                              cast[ptr uint64](addr sWg[sOff + 4])[])

    defineMoeGateUpFlat128Q4K(moeGateUpFlat128x32ParSkipQ4KKernel, WmmaBn32)
    defineMoeGateUpFlat128Q4K(moeGateUpFlat128x64ParSkipQ4KKernel, WmmaBn64)
    defineMoeGateUpFlat128Q4K(moeGateUpFlat128x32ParSkipQ4KF16XKernel, WmmaBn32, true)
    defineMoeGateUpFlat128Q4K(moeGateUpFlat128x64ParSkipQ4KF16XKernel, WmmaBn64, true)

    template defineMoeGateUpFlat128Q5K(procName: untyped, tileBn: static int) =
      proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                    countsData, offsetsData, tilesData, pairsData: ptr int32,
                    nCols, expertRows, topK: cint,
                    gateSliceBytes, upSliceBytes: int64,
                    dGateUp: ptr cfloat)
          {.exportc, codegenDecl: (when tileBn == WmmaBn32: "__global__ __launch_bounds__(512, 2) $# $#$#" else: "__global__ __launch_bounds__(512, 1) $# $#$#").} =
        ## Opt #194: 512T (16W = 8Mx2N) Flat-tile 128x{32,64} PipeW+PipeX SWAR-Q5_K Swz64 0-shuffle MoE Gate+Up (FP16 x).
        const Stride64 = 64
        var sWg {.hippoShared16.}: array[128 * Stride64, uint16]
        var sWu {.hippoShared16.}: array[128 * Stride64, uint16]
        var sX {.hippoShared16.}: array[tileBn * Stride64, uint16]
        var sTok {.hippoShared.}: array[tileBn, cint]

        let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
        if tp < 0'i32:
          return
        let eidx = tp shr 16'i32
        let pStart = tp and 0xFFFF'i32
        let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
        let pLen = min(tileBn.cint, cnt - pStart)
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let warpM = warpId shr 1'i32
        let warpN = warpId and 1'i32

        let rowBase = cint(blockIdx.x) * 128'i32
        let wSubTid = tid and 255'i32
        let wIsUp = tid shr 8'i32
        let wLr = wSubTid shr 1'i32
        let wHalf = wSubTid and 1'i32
        let gRow = rowBase + wLr
        let xLocalTok = tid shr 3'i32
        let xColOff = (tid and 7'i32) * 8'i32

        let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
        let pairs = cast[ptr UncheckedArray[int32]](pairsData)
        let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
        let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
        let wMat = if wIsUp == 0'i32: gw else: uw
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
        let dst = cast[ptr UncheckedArray[uint16]](interOut)

        if tid < tileBn.cint:
          if tid < pLen:
            let p = pairs[baseOff + pStart + tid]
            sTok[tid] = p shr 8'i32
          else:
            sTok[tid] = -1'i32
        hippoSyncthreads()

        let xInRange = xLocalTok < tileBn.cint
        let myXTok = if xInRange: sTok[xLocalTok] else: -1'i32
        let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
        let bRowOff = int(warpN * 16'i32)
        let aRowOff = int(warpM * 16'i32)
        var cg = hippoWmmaZeroF32()
        var cu = hippoWmmaZeroF32()
        when tileBn == WmmaBn64:
          let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
          let bRowOff1 = bRowOff + 32
          var cg1 = hippoWmmaZeroF32()
          var cu1 = hippoWmmaZeroF32()

        let nBlocks = nCols div 256'i32
        let rowStride = int64(nBlocks) * 176'i64
        let rowBaseBytes = int64(gRow) * rowStride
        let rowOk = gRow < expertRows
        let oLoA = int(wLr) * Stride64 + ((int(wHalf) * 16) xor ((int(wLr) and 7) shl 3))
        let xDstBase = int(xLocalTok) * Stride64 + (int(xColOff) xor ((int(xLocalTok) and 7) shl 3))
        let ok0 = if myXTok >= 0'i32: 1'i32 else: 0'i32
        let xRowOff0 = int64(if ok0 != 0'i32: myXTok else: 0'i32) * int64(nCols) + int64(xColOff)
        var xv0 {.noinit.}: WmmaX16Dev
        if xInRange:
          wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0], ok0)

        const usePipeW = (tileBn == WmmaBn64)
        when usePipeW:
          var ha = 0'u64; var hb = 0'u64; var qha = 0'u64; var qhb = 0'u64
          var q64a = 0'u64; var q64b = 0'u64
          if rowOk:
            ha = hippoLoadU64Aligned(addr wMat[rowBaseBytes])
            hb = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 8'i64])
            let qhOff0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
            qha = hippoLoadU64Aligned(addr wMat[qhOff0])
            qhb = hippoLoadU64Aligned(addr wMat[qhOff0 + 8'i64])
            let qb0 = rowBaseBytes + 48'i64 + int64(wHalf * 16'i32)
            q64a = hippoLoadU64Aligned(addr wMat[qb0])
            q64b = hippoLoadU64Aligned(addr wMat[qb0 + 8'i64])

        var kBase = 0'i32
        while kBase < nCols:
          let blk = kBase shr 8'i32
          let bs = rowBaseBytes + int64(blk) * 176'i64
          var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
          var qhaL = 0'u64; var qhbL = 0'u64
          when usePipeW:
            h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
            h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
            qhaL = qha; qhbL = qhb
          else:
            if rowOk:
              let haL = hippoLoadU64Aligned(addr wMat[bs])
              let hbL = hippoLoadU64Aligned(addr wMat[bs + 8'i64])
              h0 = uint32(haL and 0xFFFFFFFF'u64); h1 = uint32(haL shr 32'u64)
              h2 = uint32(hbL and 0xFFFFFFFF'u64); h3 = uint32(hbL shr 32'u64)
              let qhOff = bs + 16'i64 + int64(wHalf * 16'i32)
              qhaL = hippoLoadU64Aligned(addr wMat[qhOff])
              qhbL = hippoLoadU64Aligned(addr wMat[qhOff + 8'i64])
          let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

          template runSp128Q5(sp: static int) =
            block:
              let oLoB = oLoA xor 8
              let oHiA = oLoA xor 32
              let oHiB = oLoA xor 40
              if rowOk:
                var sc0, mn0, sc1, mn1: uint32
                getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
                let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
                let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
                let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
                let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
                const hShLo = uint32(sp * 2)
                const hShHi = uint32(sp * 2 + 1)
                template u5(q4w, qh4w: uint32, dstLo, dstHi: int) =
                  block:
                    var pLo, pHi: uint64
                    wmmaUnpackQ5LoHi4U64Dev(q4w, qh4w, hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2, addr pLo, addr pHi)
                    if wIsUp == 0'i32:
                      cast[ptr uint64](addr sWg[dstLo])[] = pLo
                      cast[ptr uint64](addr sWg[dstHi])[] = pHi
                    else:
                      cast[ptr uint64](addr sWu[dstLo])[] = pLo
                      cast[ptr uint64](addr sWu[dstHi])[] = pHi
                when usePipeW:
                  u5(uint32(q64a and 0xFFFFFFFF'u64), uint32(qhaL and 0xFFFFFFFF'u64), oLoA, oHiA)
                  u5(uint32(q64a shr 32'u64), uint32(qhaL shr 32'u64), oLoA + 4, oHiA + 4)
                  u5(uint32(q64b and 0xFFFFFFFF'u64), uint32(qhbL and 0xFFFFFFFF'u64), oLoB, oHiB)
                  u5(uint32(q64b shr 32'u64), uint32(qhbL shr 32'u64), oLoB + 4, oHiB + 4)
                else:
                  let qb = bs + 48'i64 + int64(sp * 32 + int(wHalf) * 16)
                  let q64aL = hippoLoadU64Aligned(addr wMat[qb])
                  let q64bL = hippoLoadU64Aligned(addr wMat[qb + 8'i64])
                  u5(uint32(q64aL and 0xFFFFFFFF'u64), uint32(qhaL and 0xFFFFFFFF'u64), oLoA, oHiA)
                  u5(uint32(q64aL shr 32'u64), uint32(qhaL shr 32'u64), oLoA + 4, oHiA + 4)
                  u5(uint32(q64bL and 0xFFFFFFFF'u64), uint32(qhbL and 0xFFFFFFFF'u64), oLoB, oHiB)
                  u5(uint32(q64bL shr 32'u64), uint32(qhbL shr 32'u64), oLoB + 4, oHiB + 4)
              else:
                if wIsUp == 0'i32:
                  cast[ptr uint64](addr sWg[oLoA])[] = 0'u64; cast[ptr uint64](addr sWg[oLoA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oLoB])[] = 0'u64; cast[ptr uint64](addr sWg[oLoB + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oHiA])[] = 0'u64; cast[ptr uint64](addr sWg[oHiA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oHiB])[] = 0'u64; cast[ptr uint64](addr sWg[oHiB + 4])[] = 0'u64
                else:
                  cast[ptr uint64](addr sWu[oLoA])[] = 0'u64; cast[ptr uint64](addr sWu[oLoA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oLoB])[] = 0'u64; cast[ptr uint64](addr sWu[oLoB + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oHiA])[] = 0'u64; cast[ptr uint64](addr sWu[oHiA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oHiB])[] = 0'u64; cast[ptr uint64](addr sWu[oHiB + 4])[] = 0'u64

              if xInRange:
                wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
              hippoSyncthreads()

              let nxtCol = kBase + cint((sp + 1) * 64)
              if nxtCol < nCols:
                if xInRange:
                  wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0 + int64(nxtCol)], ok0)
                when usePipeW:
                  if rowOk:
                    when sp < 3:
                      let nqb = bs + 48'i64 + int64((sp + 1) * 32 + int(wHalf) * 16)
                      q64a = hippoLoadU64Aligned(addr wMat[nqb])
                      q64b = hippoLoadU64Aligned(addr wMat[nqb + 8'i64])
                    else:
                      let nbs = bs + 176'i64
                      ha = hippoLoadU64Aligned(addr wMat[nbs])
                      hb = hippoLoadU64Aligned(addr wMat[nbs + 8'i64])
                      let nqh = nbs + 16'i64 + int64(wHalf * 16'i32)
                      qha = hippoLoadU64Aligned(addr wMat[nqh])
                      qhb = hippoLoadU64Aligned(addr wMat[nqh + 8'i64])
                      let nqb = nbs + 48'i64 + int64(wHalf * 16'i32)
                      q64a = hippoLoadU64Aligned(addr wMat[nqb])
                      q64b = hippoLoadU64Aligned(addr wMat[nqb + 8'i64])

              if activeWarp:
                template stepGU0(kOff: static int) =
                  var fragB {.noinit.}: HippoWmmaTileFrag
                  var fragAg {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                  wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                  cg = wmmaMmaNative(fragB, fragAg, cg)
                  var fragAu {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                  cu = wmmaMmaNative(fragB, fragAu, cu)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    template stepGU2(kOff: static int) =
                      var fragB {.noinit.}: HippoWmmaTileFrag
                      var fragAg {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                      wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                      cg = wmmaMmaNative(fragB, fragAg, cg)
                      var fragAu {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                      cu = wmmaMmaNative(fragB, fragAu, cu)
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, kOff)
                      cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                      cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
                    stepGU2(0); stepGU2(16); stepGU2(32); stepGU2(48)
                  else:
                    stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
                else:
                  stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
              hippoSyncthreads()

          runSp128Q5(0); runSp128Q5(1); runSp128Q5(2); runSp128Q5(3)
          kBase = kBase + 256'i32

        const EpStride128 = 128
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        let cLocal0 = warpM * 16'i32 + t2
        let cLocal1 = cLocal0 + 8'i32
        template storeGuTileNat(cgV, cuV: HippoWmmaFloat8, tokTileBase: cint) =
          let lt0 = tokTileBase + gE
          let lt1 = lt0 + 8'i32
          template emitPair(lt: cint, cLoc: cint, idx0, idx1: static int) =
            if lt < pLen:
              var g0 = hippoWmmaGetF32(cgV, idx0); var u0 = hippoWmmaGetF32(cuV, idx0)
              var g1 = hippoWmmaGetF32(cgV, idx1); var u1 = hippoWmmaGetF32(cuV, idx1)
              if dGateUp != nil:
                let pos = baseOff + pStart + lt
                let dBase = int64(pos) * int64(2'i32 * expertRows)
                let gr = int64(rowBase + cLoc)
                g0 = g0 + hippoHalfToFloat(dArr[dBase + gr])
                g1 = g1 + hippoHalfToFloat(dArr[dBase + gr + 1'i64])
                u0 = u0 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr])
                u1 = u1 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr + 1'i64])
              cast[ptr uint32](addr sWg[int(lt) * EpStride128 + int(cLoc)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(g0) * u0, wmmaFastSiluDev(g1) * u1)
          emitPair(lt0, cLocal0, 0, 1)
          emitPair(lt1, cLocal0, 2, 3)
          emitPair(lt0, cLocal1, 4, 5)
          emitPair(lt1, cLocal1, 6, 7)
        if activeWarp:
          storeGuTileNat(cg, cu, warpN * 16'i32)
          when tileBn == WmmaBn64:
            if activeWarp1:
              storeGuTileNat(cg1, cu1, warpN * 16'i32 + 32'i32)
        hippoSyncthreads()
        let cOff = (tid and 15'i32) * 8'i32
        let tOff = tid shr 4'i32
        if tOff < pLen:
          let pos = baseOff + pStart + tOff
          let dstOff = pos * expertRows + rowBase + cOff
          let sOff = int(tOff) * EpStride128 + int(cOff)
          wmmaStore16BNtDev(addr dst[dstOff],
                            cast[ptr uint64](addr sWg[sOff])[],
                            cast[ptr uint64](addr sWg[sOff + 4])[])
        when tileBn == WmmaBn64:
          let lt1 = tOff + 32'i32
          if lt1 < pLen:
            let pos = baseOff + pStart + lt1
            let dstOff = pos * expertRows + rowBase + cOff
            let sOff = int(lt1) * EpStride128 + int(cOff)
            wmmaStore16BNtDev(addr dst[dstOff],
                              cast[ptr uint64](addr sWg[sOff])[],
                              cast[ptr uint64](addr sWg[sOff + 4])[])

    defineMoeGateUpFlat128Q5K(moeGateUpFlat128x32ParSkipQ5KF16XKernel, WmmaBn32)
    defineMoeGateUpFlat128Q5K(moeGateUpFlat128x64ParSkipQ5KF16XKernel, WmmaBn64)

    const WmmaBn128 = 128

    template defineMoeGateUpFlat64x128F16X(procName: untyped, qKind: static int) =
      proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                    countsData, offsetsData, tilesData, pairsData: ptr int32,
                    nCols, expertRows, topK: cint,
                    gateSliceBytes, upSliceBytes: int64,
                    dGateUp: ptr cfloat)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(512, 1) $# $#$#".} =
        ## Opt #207A: 512T (16W = 4Mx4N) Flat-tile 64x128 PipeW+PipeX 4T/row Swz64 0-shuffle MoE Gate+Up (FP16 x, Q4_K/Q5_K/Q6_K).
        const Stride64 = 64
        var sWg {.hippoShared16.}: array[64 * Stride64, uint16]
        var sWu {.hippoShared16.}: array[64 * Stride64, uint16]
        var sX {.hippoShared16.}: array[WmmaBn128 * Stride64, uint16]
        var sTok {.hippoShared.}: array[WmmaBn128, cint]

        let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
        if tp < 0'i32:
          return
        let eidx = tp shr 16'i32
        let pStart = tp and 0xFFFF'i32
        let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
        let pLen = min(WmmaBn128.cint, cnt - pStart)
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let warpM = warpId shr 2'i32
        let warpN = warpId and 3'i32

        let rowBase = cint(blockIdx.x) * 64'i32
        let wSubTid = tid and 255'i32
        let wIsUp = tid shr 8'i32
        let wLr = wSubTid shr 2'i32
        let wQ4 = wSubTid and 3'i32
        let gRow = rowBase + wLr
        let xLocalTok = tid shr 3'i32
        let xColOff = (tid and 7'i32) * 8'i32

        let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
        let pairs = cast[ptr UncheckedArray[int32]](pairsData)
        let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
        let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
        let wMat = if wIsUp == 0'i32: gw else: uw
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
        let dst = cast[ptr UncheckedArray[uint16]](interOut)

        if tid < WmmaBn128.cint:
          if tid < pLen:
            let p = pairs[baseOff + pStart + tid]
            sTok[tid] = p shr 8'i32
          else:
            sTok[tid] = -1'i32
        hippoSyncthreads()

        let hasHi64 = pLen > 64'i32
        let myXTok0 = sTok[xLocalTok]
        let myXTok1 = if hasHi64: sTok[xLocalTok + 64'i32] else: -1'i32
        let activeWarp = (warpN * 16'i32) < pLen
        let activeWarp1 = (warpN * 16'i32 + 64'i32) < pLen
        let bRowOff = int(warpN * 16'i32)
        let bRowOff1 = bRowOff + 64
        let aRowOff = int(warpM * 16'i32)
        var cg = hippoWmmaZeroF32()
        var cu = hippoWmmaZeroF32()
        var cg1 = hippoWmmaZeroF32()
        var cu1 = hippoWmmaZeroF32()

        let nBlocks = nCols div 256'i32
        const BlkBytes = when qKind == 4: 144'i64 elif qKind == 5: 176'i64 else: 210'i64
        let rowBaseBytes = int64(gRow) * int64(nBlocks) * BlkBytes
        let rowOk = gRow < expertRows
        let oLo = int(wLr) * Stride64 + ((int(wQ4) * 8) xor ((int(wLr) and 7) shl 3))
        let oHi = oLo xor 32
        let xDstBase0 = int(xLocalTok) * Stride64 + (int(xColOff) xor ((int(xLocalTok) and 7) shl 3))
        let xDstBase1 = xDstBase0 + 64 * Stride64
        let ok0 = if myXTok0 >= 0'i32: 1'i32 else: 0'i32
        let ok1 = if hasHi64 and myXTok1 >= 0'i32: 1'i32 else: 0'i32
        let xRowOff0 = int64(if ok0 != 0'i32: myXTok0 else: 0'i32) * int64(nCols) + int64(xColOff)
        let xRowOff1 = int64(if ok1 != 0'i32: myXTok1 else: 0'i32) * int64(nCols) + int64(xColOff)
        var xv0 {.noinit.}: WmmaX16Dev
        var xv1 {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0], ok0)
        if hasHi64:
          wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1], ok1)

        when qKind == 4:
          var ha = 0'u64; var hb = 0'u64; var q64 = 0'u64
          if rowOk:
            ha = hippoLoadU64Aligned(addr wMat[rowBaseBytes])
            hb = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 8'i64])
            q64 = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 16'i64 + int64(wQ4 * 8'i32)])
          var kBase = 0'i32
          while kBase < nCols:
            let blk = kBase shr 8'i32
            let bs = rowBaseBytes + int64(blk) * 144'i64
            let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
            let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
            let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
            template runSp(sp: static int) =
              block:
                if rowOk:
                  var sc0, mn0, sc1, mn1: uint32
                  getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
                  let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
                  let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
                  let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
                  let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
                  template u4(q4w: uint32, dstLo, dstHi: int) =
                    block:
                      var pLo, pHi: uint64
                      wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2, addr pLo, addr pHi)
                      if wIsUp == 0'i32:
                        cast[ptr uint64](addr sWg[dstLo])[] = pLo
                        cast[ptr uint64](addr sWg[dstHi])[] = pHi
                      else:
                        cast[ptr uint64](addr sWu[dstLo])[] = pLo
                        cast[ptr uint64](addr sWu[dstHi])[] = pHi
                  u4(uint32(q64 and 0xFFFFFFFF'u64), oLo, oHi)
                  u4(uint32(q64 shr 32'u64), oLo + 4, oHi + 4)
                else:
                  if wIsUp == 0'i32:
                    cast[ptr uint64](addr sWg[oLo])[] = 0'u64; cast[ptr uint64](addr sWg[oLo + 4])[] = 0'u64
                    cast[ptr uint64](addr sWg[oHi])[] = 0'u64; cast[ptr uint64](addr sWg[oHi + 4])[] = 0'u64
                  else:
                    cast[ptr uint64](addr sWu[oLo])[] = 0'u64; cast[ptr uint64](addr sWu[oLo + 4])[] = 0'u64
                    cast[ptr uint64](addr sWu[oHi])[] = 0'u64; cast[ptr uint64](addr sWu[oHi + 4])[] = 0'u64

                wmmaStore16BToLdsDev(addr sX[xDstBase0], addr xv0)
                if hasHi64:
                  wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
                hippoSyncthreads()

                let nxtCol = kBase + cint((sp + 1) * 64)
                if nxtCol < nCols:
                  wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0 + int64(nxtCol)], ok0)
                  if hasHi64:
                    wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1 + int64(nxtCol)], ok1)
                  if rowOk:
                    when sp < 3:
                      q64 = hippoLoadU64Aligned(addr wMat[bs + 16'i64 + int64((sp + 1) * 32 + int(wQ4) * 8)])
                    else:
                      let nbs = bs + 144'i64
                      ha = hippoLoadU64Aligned(addr wMat[nbs])
                      hb = hippoLoadU64Aligned(addr wMat[nbs + 8'i64])
                      q64 = hippoLoadU64Aligned(addr wMat[nbs + 16'i64 + int64(wQ4 * 8'i32)])

                if activeWarp:
                  if activeWarp1:
                    template stepGU2(kOff: static int) =
                      var fragB {.noinit.}: HippoWmmaTileFrag
                      var fragAg {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                      wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                      cg = wmmaMmaNative(fragB, fragAg, cg)
                      var fragAu {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                      cu = wmmaMmaNative(fragB, fragAu, cu)
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, kOff)
                      cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                      cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
                    stepGU2(0); stepGU2(16); stepGU2(32); stepGU2(48)
                  else:
                    template stepGU0(kOff: static int) =
                      var fragB {.noinit.}: HippoWmmaTileFrag
                      var fragAg {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                      wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                      cg = wmmaMmaNative(fragB, fragAg, cg)
                      var fragAu {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                      cu = wmmaMmaNative(fragB, fragAu, cu)
                    stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
                hippoSyncthreads()
            runSp(0); runSp(1); runSp(2); runSp(3)
            kBase = kBase + 256'i32
        elif qKind == 5:
          var ha = 0'u64; var hb = 0'u64; var qh64 = 0'u64; var q64 = 0'u64
          if rowOk:
            ha = hippoLoadU64Aligned(addr wMat[rowBaseBytes])
            hb = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 8'i64])
            qh64 = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 16'i64 + int64(wQ4 * 8'i32)])
            q64 = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 48'i64 + int64(wQ4 * 8'i32)])
          var kBase = 0'i32
          while kBase < nCols:
            let blk = kBase shr 8'i32
            let bs = rowBaseBytes + int64(blk) * 176'i64
            let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
            let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
            let qhL = qh64
            let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
            template runSp(sp: static int) =
              block:
                if rowOk:
                  var sc0, mn0, sc1, mn1: uint32
                  getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
                  let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
                  let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
                  let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
                  let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
                  const hShLo = uint32(sp * 2)
                  const hShHi = uint32(sp * 2 + 1)
                  template u5(q4w, qh4w: uint32, dstLo, dstHi: int) =
                    block:
                      var pLo, pHi: uint64
                      wmmaUnpackQ5LoHi4U64Dev(q4w, qh4w, hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2, addr pLo, addr pHi)
                      if wIsUp == 0'i32:
                        cast[ptr uint64](addr sWg[dstLo])[] = pLo
                        cast[ptr uint64](addr sWg[dstHi])[] = pHi
                      else:
                        cast[ptr uint64](addr sWu[dstLo])[] = pLo
                        cast[ptr uint64](addr sWu[dstHi])[] = pHi
                  u5(uint32(q64 and 0xFFFFFFFF'u64), uint32(qhL and 0xFFFFFFFF'u64), oLo, oHi)
                  u5(uint32(q64 shr 32'u64), uint32(qhL shr 32'u64), oLo + 4, oHi + 4)
                else:
                  if wIsUp == 0'i32:
                    cast[ptr uint64](addr sWg[oLo])[] = 0'u64; cast[ptr uint64](addr sWg[oLo + 4])[] = 0'u64
                    cast[ptr uint64](addr sWg[oHi])[] = 0'u64; cast[ptr uint64](addr sWg[oHi + 4])[] = 0'u64
                  else:
                    cast[ptr uint64](addr sWu[oLo])[] = 0'u64; cast[ptr uint64](addr sWu[oLo + 4])[] = 0'u64
                    cast[ptr uint64](addr sWu[oHi])[] = 0'u64; cast[ptr uint64](addr sWu[oHi + 4])[] = 0'u64

                wmmaStore16BToLdsDev(addr sX[xDstBase0], addr xv0)
                if hasHi64:
                  wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
                hippoSyncthreads()

                let nxtCol = kBase + cint((sp + 1) * 64)
                if nxtCol < nCols:
                  wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0 + int64(nxtCol)], ok0)
                  if hasHi64:
                    wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1 + int64(nxtCol)], ok1)
                  if rowOk:
                    when sp < 3:
                      q64 = hippoLoadU64Aligned(addr wMat[bs + 48'i64 + int64((sp + 1) * 32 + int(wQ4) * 8)])
                    else:
                      let nbs = bs + 176'i64
                      ha = hippoLoadU64Aligned(addr wMat[nbs])
                      hb = hippoLoadU64Aligned(addr wMat[nbs + 8'i64])
                      qh64 = hippoLoadU64Aligned(addr wMat[nbs + 16'i64 + int64(wQ4 * 8'i32)])
                      q64 = hippoLoadU64Aligned(addr wMat[nbs + 48'i64 + int64(wQ4 * 8'i32)])

                if activeWarp:
                  if activeWarp1:
                    template stepGU2(kOff: static int) =
                      var fragB {.noinit.}: HippoWmmaTileFrag
                      var fragAg {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                      wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                      cg = wmmaMmaNative(fragB, fragAg, cg)
                      var fragAu {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                      cu = wmmaMmaNative(fragB, fragAu, cu)
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, kOff)
                      cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                      cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
                    stepGU2(0); stepGU2(16); stepGU2(32); stepGU2(48)
                  else:
                    template stepGU0(kOff: static int) =
                      var fragB {.noinit.}: HippoWmmaTileFrag
                      var fragAg {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                      wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                      cg = wmmaMmaNative(fragB, fragAg, cg)
                      var fragAu {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                      cu = wmmaMmaNative(fragB, fragAu, cu)
                    stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
                hippoSyncthreads()
            runSp(0); runSp(1); runSp(2); runSp(3)
            kBase = kBase + 256'i32
        else:
          let sh0 = uint32((wQ4 shr 1'i32) * 8'i32)
          let qlOffBase = int64(wQ4 * 8'i32)
          var dScaleP = 0.0'f32; var sc64P = 0'u64
          var ql0P = 0'u64; var ql1P = 0'u64; var qhP = 0'u64
          template loadHalfQ6KGu(bsIn: int64, blkIn, h2In: cint) =
            if rowOk:
              if h2In == 0'i32:
                dScaleP = hippoHalfToFloat(cast[ptr uint16](addr wMat[bsIn + 208'i64])[])
              let sbOff = bsIn + 192'i64 + int64(h2In * 8'i32)
              let qlOff = bsIn + int64(h2In * 64'i32) + qlOffBase
              let qhOff = bsIn + 128'i64 + int64(h2In * 32'i32) + qlOffBase
              if (blkIn and 1'i32) == 0'i32:
                sc64P = uint64(hippoLoadU32Aligned(addr wMat[sbOff])) or
                        (uint64(hippoLoadU32Aligned(addr wMat[sbOff + 4'i64])) shl 32'u64)
                ql0P = uint64(hippoLoadU32Aligned(addr wMat[qlOff])) or
                       (uint64(hippoLoadU32Aligned(addr wMat[qlOff + 4'i64])) shl 32'u64)
                ql1P = uint64(hippoLoadU32Aligned(addr wMat[qlOff + 32'i64])) or
                       (uint64(hippoLoadU32Aligned(addr wMat[qlOff + 36'i64])) shl 32'u64)
                qhP = uint64(hippoLoadU32Aligned(addr wMat[qhOff])) or
                      (uint64(hippoLoadU32Aligned(addr wMat[qhOff + 4'i64])) shl 32'u64)
              else:
                template ld8O(base: int64, oVal: var uint64) =
                  let w0 = hippoLoadU32Aligned(addr wMat[base - 2'i64])
                  let w1 = hippoLoadU32Aligned(addr wMat[base + 2'i64])
                  let w2 = hippoLoadU32Aligned(addr wMat[base + 6'i64])
                  oVal = uint64((w0 shr 16'u32) or (w1 shl 16'u32)) or
                         (uint64((w1 shr 16'u32) or (w2 shl 16'u32)) shl 32'u64)
                ld8O(sbOff, sc64P)
                ld8O(qlOff, ql0P)
                ld8O(qlOff + 32'i64, ql1P)
                ld8O(qhOff, qhP)
          loadHalfQ6KGu(rowBaseBytes, 0'i32, 0'i32)
          var kBase = 0'i32
          while kBase < nCols:
            var sc0 = 0.0'f32; var sc1 = 0.0'f32; var sc2 = 0.0'f32; var sc3 = 0.0'f32
            let ql0L = ql0P; let ql1L = ql1P; let qhL = qhP
            if rowOk:
              sc0 = dScaleP * cfloat(cast[int8](uint8((sc64P shr sh0) and 0xFF'u64)))
              sc1 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 16'u32)) and 0xFF'u64)))
              sc2 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 32'u32)) and 0xFF'u64)))
              sc3 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 48'u32)) and 0xFF'u64)))
            template runSubQ6(hiNib: static int, sA, sB: cfloat, kOffIn: cint) =
              block:
                if rowOk:
                  const qlShift = uint32(hiNib * 4)
                  const qhShift0 = uint32(hiNib * 4)
                  const qhShift1 = uint32(hiNib * 4 + 2)
                  let sAH2 = wmmaPackSameHalf2Dev(sA)
                  let sBH2 = wmmaPackSameHalf2Dev(sB)
                  template u6(qlw0, qlw1, qhw: uint32, dstLo, dstHi: int) =
                    let pLo = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlShift, qhShift0, sAH2)
                    let pHi = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlShift, qhShift1, sBH2)
                    if wIsUp == 0'i32:
                      cast[ptr uint64](addr sWg[dstLo])[] = pLo
                      cast[ptr uint64](addr sWg[dstHi])[] = pHi
                    else:
                      cast[ptr uint64](addr sWu[dstLo])[] = pLo
                      cast[ptr uint64](addr sWu[dstHi])[] = pHi
                  u6(uint32(ql0L and 0xFFFFFFFF'u64), uint32(ql1L and 0xFFFFFFFF'u64), uint32(qhL and 0xFFFFFFFF'u64), oLo, oHi)
                  u6(uint32(ql0L shr 32'u64), uint32(ql1L shr 32'u64), uint32(qhL shr 32'u64), oLo + 4, oHi + 4)
                else:
                  if wIsUp == 0'i32:
                    cast[ptr uint64](addr sWg[oLo])[] = 0'u64; cast[ptr uint64](addr sWg[oLo + 4])[] = 0'u64
                    cast[ptr uint64](addr sWg[oHi])[] = 0'u64; cast[ptr uint64](addr sWg[oHi + 4])[] = 0'u64
                  else:
                    cast[ptr uint64](addr sWu[oLo])[] = 0'u64; cast[ptr uint64](addr sWu[oLo + 4])[] = 0'u64
                    cast[ptr uint64](addr sWu[oHi])[] = 0'u64; cast[ptr uint64](addr sWu[oHi + 4])[] = 0'u64

                wmmaStore16BToLdsDev(addr sX[xDstBase0], addr xv0)
                if hasHi64:
                  wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
                hippoSyncthreads()

                let nxtCol = kOffIn + 64'i32
                if nxtCol < nCols:
                  wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0 + int64(nxtCol)], ok0)
                  if hasHi64:
                    wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1 + int64(nxtCol)], ok1)
                  when hiNib == 1:
                    let nBlk = nxtCol shr 8'i32
                    loadHalfQ6KGu(rowBaseBytes + int64(nBlk) * 210'i64, nBlk, (nxtCol shr 7'i32) and 1'i32)

                if activeWarp:
                  if activeWarp1:
                    template stepGU2(kOff: static int) =
                      var fragB {.noinit.}: HippoWmmaTileFrag
                      var fragAg {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                      wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                      cg = wmmaMmaNative(fragB, fragAg, cg)
                      var fragAu {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                      cu = wmmaMmaNative(fragB, fragAu, cu)
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, kOff)
                      cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                      cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
                    stepGU2(0); stepGU2(16); stepGU2(32); stepGU2(48)
                  else:
                    template stepGU0(kOff: static int) =
                      var fragB {.noinit.}: HippoWmmaTileFrag
                      var fragAg {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                      wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                      cg = wmmaMmaNative(fragB, fragAg, cg)
                      var fragAu {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                      cu = wmmaMmaNative(fragB, fragAu, cu)
                    stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
                hippoSyncthreads()
            runSubQ6(0, sc0, sc1, kBase)
            runSubQ6(1, sc2, sc3, kBase + 64'i32)
            kBase = kBase + 128'i32

        # 0-shuffle epilogue aliasing dead sX[128 * 64] (exact 16,384 B fit for 128 tokens x 64 FP16 rows).
        const EpStride64 = 64
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        let cLocal0 = warpM * 16'i32 + t2
        let cLocal1 = cLocal0 + 8'i32
        template storeGuTileNat(cgV, cuV: HippoWmmaFloat8, tokTileBase: cint) =
          let lt0 = tokTileBase + gE
          let lt1 = lt0 + 8'i32
          template emitPair(lt: cint, cLoc: cint, idx0, idx1: static int) =
            if lt < pLen:
              var g0 = hippoWmmaGetF32(cgV, idx0); var u0 = hippoWmmaGetF32(cuV, idx0)
              var g1 = hippoWmmaGetF32(cgV, idx1); var u1 = hippoWmmaGetF32(cuV, idx1)
              if dGateUp != nil:
                let pos = baseOff + pStart + lt
                let dBase = int64(pos) * int64(2'i32 * expertRows)
                let gr = int64(rowBase + cLoc)
                g0 = g0 + hippoHalfToFloat(dArr[dBase + gr])
                g1 = g1 + hippoHalfToFloat(dArr[dBase + gr + 1'i64])
                u0 = u0 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr])
                u1 = u1 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr + 1'i64])
              cast[ptr uint32](addr sX[int(lt) * EpStride64 + int(cLoc)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(g0) * u0, wmmaFastSiluDev(g1) * u1)
          emitPair(lt0, cLocal0, 0, 1)
          emitPair(lt1, cLocal0, 2, 3)
          emitPair(lt0, cLocal1, 4, 5)
          emitPair(lt1, cLocal1, 6, 7)
        if activeWarp:
          storeGuTileNat(cg, cu, warpN * 16'i32)
          if activeWarp1:
            storeGuTileNat(cg1, cu1, warpN * 16'i32 + 64'i32)
        hippoSyncthreads()
        let cOff = (tid and 7'i32) * 8'i32
        let tOff = tid shr 3'i32
        if tOff < pLen:
          let pos = baseOff + pStart + tOff
          let dstOff = int64(pos) * int64(expertRows) + int64(rowBase + cOff)
          let sOff = int(tOff) * EpStride64 + int(cOff)
          wmmaStore16BNtDev(addr dst[dstOff],
                            cast[ptr uint64](addr sX[sOff])[],
                            cast[ptr uint64](addr sX[sOff + 4])[])
        if hasHi64:
          let lt1 = tOff + 64'i32
          if lt1 < pLen:
            let pos = baseOff + pStart + lt1
            let dstOff = int64(pos) * int64(expertRows) + int64(rowBase + cOff)
            let sOff = int(lt1) * EpStride64 + int(cOff)
            wmmaStore16BNtDev(addr dst[dstOff],
                              cast[ptr uint64](addr sX[sOff])[],
                              cast[ptr uint64](addr sX[sOff + 4])[])

    defineMoeGateUpFlat64x128F16X(moeGateUpFlat64x128ParSkipQ4KF16XKernel, 4)
    defineMoeGateUpFlat64x128F16X(moeGateUpFlat64x128ParSkipQ5KF16XKernel, 5)
    defineMoeGateUpFlat64x128F16X(moeGateUpFlat64x128ParSkipQ6KF16XKernel, 6)

    template defineMoeGateUpFlat64x64F16X(procName: untyped, qKind: static int) =
      proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                    countsData, offsetsData, tilesData, pairsData: ptr int32,
                    nCols, expertRows, topK: cint,
                    gateSliceBytes, upSliceBytes: int64,
                    dGateUp: ptr cfloat)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(256, 2) $# $#$#".} =
        ## Opt #207B: 256T (8W = 4Mx2N, 2 blocks/SM) Flat-tile 64x64 PipeW+PipeX SWAR Swz64 0-shuffle MoE Gate+Up (FP16 x).
        const Stride64 = 64
        var sWg {.hippoShared16.}: array[64 * Stride64, uint16]
        var sWu {.hippoShared16.}: array[64 * Stride64, uint16]
        var sX {.hippoShared16.}: array[WmmaBn64 * Stride64, uint16]
        var sTok {.hippoShared.}: array[WmmaBn64, cint]

        let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
        if tp < 0'i32:
          return
        let eidx = tp shr 16'i32
        let pStart = tp and 0xFFFF'i32
        let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
        let pLen = min(WmmaBn64.cint, cnt - pStart)
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let warpM = warpId shr 1'i32
        let warpN = warpId and 1'i32

        let rowBase = cint(blockIdx.x) * 64'i32
        let wSubTid = tid and 127'i32
        let wIsUp = tid shr 7'i32
        let wLr = wSubTid shr 1'i32
        let wHalf = wSubTid and 1'i32
        let gRow = rowBase + wLr
        let xLocalTok = tid shr 3'i32
        let xColOff = (tid and 7'i32) * 8'i32

        let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
        let pairs = cast[ptr UncheckedArray[int32]](pairsData)
        let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
        let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
        let wMat = if wIsUp == 0'i32: gw else: uw
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
        let dst = cast[ptr UncheckedArray[uint16]](interOut)

        if tid < WmmaBn64.cint:
          if tid < pLen:
            let p = pairs[baseOff + pStart + tid]
            sTok[tid] = p shr 8'i32
          else:
            sTok[tid] = -1'i32
        hippoSyncthreads()

        let hasHi = pLen > 32'i32
        let myXTok0 = sTok[xLocalTok]
        let myXTok1 = if hasHi: sTok[xLocalTok + 32'i32] else: -1'i32
        let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        let bRowOff = int(warpN * 16'i32)
        let bRowOff1 = bRowOff + 32
        let aRowOff = int(warpM * 16'i32)
        var cg = hippoWmmaZeroF32()
        var cu = hippoWmmaZeroF32()
        var cg1 = hippoWmmaZeroF32()
        var cu1 = hippoWmmaZeroF32()

        let nBlocks = nCols div 256'i32
        const BlkBytes = when qKind == 4: 144'i64 else: 176'i64
        let rowBaseBytes = int64(gRow) * int64(nBlocks) * BlkBytes
        let rowOk = gRow < expertRows
        let oLoA = int(wLr) * Stride64 + ((int(wHalf) * 16) xor ((int(wLr) and 7) shl 3))
        let xDstBase0 = int(xLocalTok) * Stride64 + (int(xColOff) xor ((int(xLocalTok) and 7) shl 3))
        let xDstBase1 = xDstBase0 + 32 * Stride64
        let ok0 = if myXTok0 >= 0'i32: 1'i32 else: 0'i32
        let ok1 = if hasHi and myXTok1 >= 0'i32: 1'i32 else: 0'i32
        let xRowOff0 = int64(if ok0 != 0'i32: myXTok0 else: 0'i32) * int64(nCols) + int64(xColOff)
        let xRowOff1 = int64(if ok1 != 0'i32: myXTok1 else: 0'i32) * int64(nCols) + int64(xColOff)
        var xv0 {.noinit.}: WmmaX16Dev
        var xv1 {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0], ok0)
        if hasHi:
          wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1], ok1)

        var ha = 0'u64; var hb = 0'u64; var q64a = 0'u64; var q64b = 0'u64
        when qKind == 5:
          var qha = 0'u64; var qhb = 0'u64
        if rowOk:
          ha = hippoLoadU64Aligned(addr wMat[rowBaseBytes])
          hb = hippoLoadU64Aligned(addr wMat[rowBaseBytes + 8'i64])
          when qKind == 5:
            let qhOff0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
            qha = hippoLoadU64Aligned(addr wMat[qhOff0])
            qhb = hippoLoadU64Aligned(addr wMat[qhOff0 + 8'i64])
            let qb0 = rowBaseBytes + 48'i64 + int64(wHalf * 16'i32)
            q64a = hippoLoadU64Aligned(addr wMat[qb0])
            q64b = hippoLoadU64Aligned(addr wMat[qb0 + 8'i64])
          else:
            let qb0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
            q64a = hippoLoadU64Aligned(addr wMat[qb0])
            q64b = hippoLoadU64Aligned(addr wMat[qb0 + 8'i64])

        var kBase = 0'i32
        while kBase < nCols:
          let blk = kBase shr 8'i32
          let bs = rowBaseBytes + int64(blk) * BlkBytes
          let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
          let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
          when qKind == 5:
            let qhaL = qha; let qhbL = qhb
          let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
          let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

          template runSp64(sp: static int) =
            block:
              let oLoB = oLoA xor 8
              let oHiA = oLoA xor 32
              let oHiB = oLoA xor 40
              if rowOk:
                var sc0, mn0, sc1, mn1: uint32
                getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
                let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
                let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
                let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
                let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
                when qKind == 4:
                  template u4(q4w: uint32, dstLo, dstHi: int) =
                    block:
                      var pLo, pHi: uint64
                      wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2, addr pLo, addr pHi)
                      if wIsUp == 0'i32:
                        cast[ptr uint64](addr sWg[dstLo])[] = pLo
                        cast[ptr uint64](addr sWg[dstHi])[] = pHi
                      else:
                        cast[ptr uint64](addr sWu[dstLo])[] = pLo
                        cast[ptr uint64](addr sWu[dstHi])[] = pHi
                  u4(uint32(q64a and 0xFFFFFFFF'u64), oLoA, oHiA)
                  u4(uint32(q64a shr 32'u64), oLoA + 4, oHiA + 4)
                  u4(uint32(q64b and 0xFFFFFFFF'u64), oLoB, oHiB)
                  u4(uint32(q64b shr 32'u64), oLoB + 4, oHiB + 4)
                else:
                  const hShLo = uint32(sp * 2)
                  const hShHi = uint32(sp * 2 + 1)
                  template u5(q4w, qh4w: uint32, dstLo, dstHi: int) =
                    block:
                      var pLo, pHi: uint64
                      wmmaUnpackQ5LoHi4U64Dev(q4w, qh4w, hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2, addr pLo, addr pHi)
                      if wIsUp == 0'i32:
                        cast[ptr uint64](addr sWg[dstLo])[] = pLo
                        cast[ptr uint64](addr sWg[dstHi])[] = pHi
                      else:
                        cast[ptr uint64](addr sWu[dstLo])[] = pLo
                        cast[ptr uint64](addr sWu[dstHi])[] = pHi
                  u5(uint32(q64a and 0xFFFFFFFF'u64), uint32(qhaL and 0xFFFFFFFF'u64), oLoA, oHiA)
                  u5(uint32(q64a shr 32'u64), uint32(qhaL shr 32'u64), oLoA + 4, oHiA + 4)
                  u5(uint32(q64b and 0xFFFFFFFF'u64), uint32(qhbL and 0xFFFFFFFF'u64), oLoB, oHiB)
                  u5(uint32(q64b shr 32'u64), uint32(qhbL shr 32'u64), oLoB + 4, oHiB + 4)
              else:
                if wIsUp == 0'i32:
                  cast[ptr uint64](addr sWg[oLoA])[] = 0'u64; cast[ptr uint64](addr sWg[oLoA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oLoB])[] = 0'u64; cast[ptr uint64](addr sWg[oLoB + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oHiA])[] = 0'u64; cast[ptr uint64](addr sWg[oHiA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWg[oHiB])[] = 0'u64; cast[ptr uint64](addr sWg[oHiB + 4])[] = 0'u64
                else:
                  cast[ptr uint64](addr sWu[oLoA])[] = 0'u64; cast[ptr uint64](addr sWu[oLoA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oLoB])[] = 0'u64; cast[ptr uint64](addr sWu[oLoB + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oHiA])[] = 0'u64; cast[ptr uint64](addr sWu[oHiA + 4])[] = 0'u64
                  cast[ptr uint64](addr sWu[oHiB])[] = 0'u64; cast[ptr uint64](addr sWu[oHiB + 4])[] = 0'u64

              wmmaStore16BToLdsDev(addr sX[xDstBase0], addr xv0)
              if hasHi:
                wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
              hippoSyncthreads()

              let nxtCol = kBase + cint((sp + 1) * 64)
              if nxtCol < nCols:
                wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0 + int64(nxtCol)], ok0)
                if hasHi:
                  wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1 + int64(nxtCol)], ok1)
                if rowOk:
                  const qsBaseOff = when qKind == 4: 16'i64 else: 48'i64
                  when sp < 3:
                    let nqb = bs + qsBaseOff + int64((sp + 1) * 32 + int(wHalf) * 16)
                    q64a = hippoLoadU64Aligned(addr wMat[nqb])
                    q64b = hippoLoadU64Aligned(addr wMat[nqb + 8'i64])
                  else:
                    let nbs = bs + BlkBytes
                    ha = hippoLoadU64Aligned(addr wMat[nbs])
                    hb = hippoLoadU64Aligned(addr wMat[nbs + 8'i64])
                    when qKind == 5:
                      let nqh = nbs + 16'i64 + int64(wHalf * 16'i32)
                      qha = hippoLoadU64Aligned(addr wMat[nqh])
                      qhb = hippoLoadU64Aligned(addr wMat[nqh + 8'i64])
                    let nqb = nbs + qsBaseOff + int64(wHalf * 16'i32)
                    q64a = hippoLoadU64Aligned(addr wMat[nqb])
                    q64b = hippoLoadU64Aligned(addr wMat[nqb + 8'i64])

              if activeWarp:
                if activeWarp1:
                  template stepGU2(kOff: static int) =
                    var fragB {.noinit.}: HippoWmmaTileFrag
                    var fragAg {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                    wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                    cg = wmmaMmaNative(fragB, fragAg, cg)
                    var fragAu {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                    cu = wmmaMmaNative(fragB, fragAu, cu)
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, kOff)
                    cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                    cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
                  stepGU2(0); stepGU2(16); stepGU2(32); stepGU2(48)
                else:
                  template stepGU0(kOff: static int) =
                    var fragB {.noinit.}: HippoWmmaTileFrag
                    var fragAg {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                    wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                    cg = wmmaMmaNative(fragB, fragAg, cg)
                    var fragAu {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                    cu = wmmaMmaNative(fragB, fragAu, cu)
                  stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
              hippoSyncthreads()

          runSp64(0); runSp64(1); runSp64(2); runSp64(3)
          kBase = kBase + 256'i32

        # 0-shuffle epilogue aliasing dead sX[64 * 64] (exact 8,192 B fit for 64 tokens x 64 FP16 rows).
        const EpStride64 = 64
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        let cLocal0 = warpM * 16'i32 + t2
        let cLocal1 = cLocal0 + 8'i32
        template storeGuTileNat(cgV, cuV: HippoWmmaFloat8, tokTileBase: cint) =
          let lt0 = tokTileBase + gE
          let lt1 = lt0 + 8'i32
          template emitPair(lt: cint, cLoc: cint, idx0, idx1: static int) =
            if lt < pLen:
              var g0 = hippoWmmaGetF32(cgV, idx0); var u0 = hippoWmmaGetF32(cuV, idx0)
              var g1 = hippoWmmaGetF32(cgV, idx1); var u1 = hippoWmmaGetF32(cuV, idx1)
              if dGateUp != nil:
                let pos = baseOff + pStart + lt
                let dBase = int64(pos) * int64(2'i32 * expertRows)
                let gr = int64(rowBase + cLoc)
                g0 = g0 + hippoHalfToFloat(dArr[dBase + gr])
                g1 = g1 + hippoHalfToFloat(dArr[dBase + gr + 1'i64])
                u0 = u0 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr])
                u1 = u1 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr + 1'i64])
              cast[ptr uint32](addr sX[int(lt) * EpStride64 + int(cLoc)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(g0) * u0, wmmaFastSiluDev(g1) * u1)
          emitPair(lt0, cLocal0, 0, 1)
          emitPair(lt1, cLocal0, 2, 3)
          emitPair(lt0, cLocal1, 4, 5)
          emitPair(lt1, cLocal1, 6, 7)
        if activeWarp:
          storeGuTileNat(cg, cu, warpN * 16'i32)
          if activeWarp1:
            storeGuTileNat(cg1, cu1, warpN * 16'i32 + 32'i32)
        hippoSyncthreads()
        let cOff = (tid and 7'i32) * 8'i32
        let tOff = tid shr 3'i32
        if tOff < pLen:
          let pos = baseOff + pStart + tOff
          let dstOff = int64(pos) * int64(expertRows) + int64(rowBase + cOff)
          let sOff = int(tOff) * EpStride64 + int(cOff)
          wmmaStore16BNtDev(addr dst[dstOff],
                            cast[ptr uint64](addr sX[sOff])[],
                            cast[ptr uint64](addr sX[sOff + 4])[])
        if hasHi:
          let lt1 = tOff + 32'i32
          if lt1 < pLen:
            let pos = baseOff + pStart + lt1
            let dstOff = int64(pos) * int64(expertRows) + int64(rowBase + cOff)
            let sOff = int(lt1) * EpStride64 + int(cOff)
            wmmaStore16BNtDev(addr dst[dstOff],
                              cast[ptr uint64](addr sX[sOff])[],
                              cast[ptr uint64](addr sX[sOff + 4])[])

    defineMoeGateUpFlat64x64F16X(moeGateUpFlat64x64ParSkipQ4KF16XKernel, 4)
    defineMoeGateUpFlat64x64F16X(moeGateUpFlat64x64ParSkipQ5KF16XKernel, 5)

    template defineMoeGateUpFlat64x32F16X(procName: untyped, qKind: static int) =
      proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                    countsData, offsetsData, tilesData, pairsData: ptr int32,
                    nCols, expertRows, topK: cint,
                    gateSliceBytes, upSliceBytes: int64,
                    dGateUp: ptr cfloat)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(128, 4) $# $#$#".} =
        ## Opt #207C: 128T (4W = 4Mx1N, 4 blocks/SM, 0 idle warps even at pLen=1) Flat-tile 64x32 SWAR Swz64 0-shuffle MoE Gate+Up (FP16 x).
        const Stride64 = 64
        var sWg {.hippoShared16.}: array[64 * Stride64, uint16]
        var sWu {.hippoShared16.}: array[64 * Stride64, uint16]
        var sX {.hippoShared16.}: array[WmmaBn32 * Stride64, uint16]
        var sTok {.hippoShared.}: array[WmmaBn32, cint]

        let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
        if tp < 0'i32:
          return
        let eidx = tp shr 16'i32
        let pStart = tp and 0xFFFF'i32
        let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
        let pLen = min(WmmaBn32.cint, cnt - pStart)
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let warpM = warpId

        let rowBase = cint(blockIdx.x) * 64'i32
        let wIsUp = tid shr 6'i32
        let wLr = tid and 63'i32
        let gRow = rowBase + wLr
        let xLocalTok = tid shr 3'i32
        let xColOff = (tid and 7'i32) * 8'i32

        let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
        let pairs = cast[ptr UncheckedArray[int32]](pairsData)
        let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
        let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
        let wMat = if wIsUp == 0'i32: gw else: uw
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
        let dst = cast[ptr UncheckedArray[uint16]](interOut)

        if tid < WmmaBn32.cint:
          if tid < pLen:
            let p = pairs[baseOff + pStart + tid]
            sTok[tid] = p shr 8'i32
          else:
            sTok[tid] = -1'i32
        hippoSyncthreads()

        let hasHi16 = pLen > 16'i32
        let myXTok0 = sTok[xLocalTok]
        let myXTok1 = if hasHi16: sTok[xLocalTok + 16'i32] else: -1'i32
        let aRowOff = int(warpM * 16'i32)
        var cg0 = hippoWmmaZeroF32()
        var cu0 = hippoWmmaZeroF32()
        var cg1 = hippoWmmaZeroF32()
        var cu1 = hippoWmmaZeroF32()

        let nBlocks = nCols div 256'i32
        const BlkBytes = when qKind == 4: 144'i64 elif qKind == 5: 176'i64 else: 210'i64
        let rowBaseBytes = int64(gRow) * int64(nBlocks) * BlkBytes
        let rowOk = gRow < expertRows
        let swzW = (int(wLr) and 7) shl 3
        let wRowOff = int(wLr) * Stride64
        let xDstBase0 = int(xLocalTok) * Stride64 + (int(xColOff) xor ((int(xLocalTok) and 7) shl 3))
        let xDstBase1 = xDstBase0 + 16 * Stride64
        let ok0 = if myXTok0 >= 0'i32: 1'i32 else: 0'i32
        let ok1 = if hasHi16 and myXTok1 >= 0'i32: 1'i32 else: 0'i32
        let xRowOff0 = int64(if ok0 != 0'i32: myXTok0 else: 0'i32) * int64(nCols) + int64(xColOff)
        let xRowOff1 = int64(if ok1 != 0'i32: myXTok1 else: 0'i32) * int64(nCols) + int64(xColOff)
        var xv0 {.noinit.}: WmmaX16Dev
        var xv1 {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0], ok0)
        if hasHi16:
          wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1], ok1)

        var kBase = 0'i32
        while kBase < nCols:
          let blk = kBase shr 8'i32
          let bs = rowBaseBytes + int64(blk) * BlkBytes
          when qKind == 4 or qKind == 5:
            var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
            when qKind == 5:
              var qh0 = 0'u64; var qh1 = 0'u64; var qh2 = 0'u64; var qh3 = 0'u64
            if rowOk:
              let haL = hippoLoadU64Aligned(addr wMat[bs])
              let hbL = hippoLoadU64Aligned(addr wMat[bs + 8'i64])
              h0 = uint32(haL and 0xFFFFFFFF'u64); h1 = uint32(haL shr 32'u64)
              h2 = uint32(hbL and 0xFFFFFFFF'u64); h3 = uint32(hbL shr 32'u64)
              when qKind == 5:
                qh0 = hippoLoadU64Aligned(addr wMat[bs + 16'i64])
                qh1 = hippoLoadU64Aligned(addr wMat[bs + 24'i64])
                qh2 = hippoLoadU64Aligned(addr wMat[bs + 32'i64])
                qh3 = hippoLoadU64Aligned(addr wMat[bs + 40'i64])
            let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
          else:
            let dScaleQ6 = if rowOk: hippoHalfToFloat(cast[ptr uint16](addr wMat[bs + 208'i64])[]) else: 0.0'f32
            let blkOdd = (blk and 1'i32) != 0'i32
            template ldQ6U64(offIn: int64): uint64 =
              if not blkOdd:
                uint64(hippoLoadU32Aligned(addr wMat[offIn])) or
                  (uint64(hippoLoadU32Aligned(addr wMat[offIn + 4'i64])) shl 32'u64)
              else:
                let w0 = hippoLoadU32Aligned(addr wMat[offIn - 2'i64])
                let w1 = hippoLoadU32Aligned(addr wMat[offIn + 2'i64])
                let w2 = hippoLoadU32Aligned(addr wMat[offIn + 6'i64])
                uint64((w0 shr 16'u32) or (w1 shl 16'u32)) or
                  (uint64((w1 shr 16'u32) or (w2 shl 16'u32)) shl 32'u64)

          template runSp32(sp: static int) =
            block:
              if rowOk:
                when qKind == 4 or qKind == 5:
                  var sc0, mn0, sc1, mn1: uint32
                  getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
                  let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
                  let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
                  let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
                  let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
                  when qKind == 4:
                    let qb = bs + 16'i64 + int64(sp * 32)
                    template u4Grp(kGrp: static int) =
                      let q64 = hippoLoadU64Aligned(addr wMat[qb + int64(kGrp * 8)])
                      let dstLo = wRowOff + ((kGrp * 8) xor swzW)
                      let dstHi = dstLo xor 32
                      var pLo0, pHi0, pLo1, pHi1: uint64
                      wmmaUnpackQ4LoHi4U64Dev(uint32(q64 and 0xFFFFFFFF'u64), ds0H2, md0H2, ds1H2, md1H2, addr pLo0, addr pHi0)
                      wmmaUnpackQ4LoHi4U64Dev(uint32(q64 shr 32'u64), ds0H2, md0H2, ds1H2, md1H2, addr pLo1, addr pHi1)
                      if wIsUp == 0'i32:
                        cast[ptr uint64](addr sWg[dstLo])[] = pLo0; cast[ptr uint64](addr sWg[dstLo + 4])[] = pLo1
                        cast[ptr uint64](addr sWg[dstHi])[] = pHi0; cast[ptr uint64](addr sWg[dstHi + 4])[] = pHi1
                      else:
                        cast[ptr uint64](addr sWu[dstLo])[] = pLo0; cast[ptr uint64](addr sWu[dstLo + 4])[] = pLo1
                        cast[ptr uint64](addr sWu[dstHi])[] = pHi0; cast[ptr uint64](addr sWu[dstHi + 4])[] = pHi1
                    u4Grp(0); u4Grp(1); u4Grp(2); u4Grp(3)
                  else:
                    const hShLo = uint32(sp * 2)
                    const hShHi = uint32(sp * 2 + 1)
                    let qb = bs + 48'i64 + int64(sp * 32)
                    template u5Grp(kGrp: static int, qhVal: uint64) =
                      let q64 = hippoLoadU64Aligned(addr wMat[qb + int64(kGrp * 8)])
                      let dstLo = wRowOff + ((kGrp * 8) xor swzW)
                      let dstHi = dstLo xor 32
                      var pLo0, pHi0, pLo1, pHi1: uint64
                      wmmaUnpackQ5LoHi4U64Dev(uint32(q64 and 0xFFFFFFFF'u64), uint32(qhVal and 0xFFFFFFFF'u64),
                                              hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2, addr pLo0, addr pHi0)
                      wmmaUnpackQ5LoHi4U64Dev(uint32(q64 shr 32'u64), uint32(qhVal shr 32'u64),
                                              hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2, addr pLo1, addr pHi1)
                      if wIsUp == 0'i32:
                        cast[ptr uint64](addr sWg[dstLo])[] = pLo0; cast[ptr uint64](addr sWg[dstLo + 4])[] = pLo1
                        cast[ptr uint64](addr sWg[dstHi])[] = pHi0; cast[ptr uint64](addr sWg[dstHi + 4])[] = pHi1
                      else:
                        cast[ptr uint64](addr sWu[dstLo])[] = pLo0; cast[ptr uint64](addr sWu[dstLo + 4])[] = pLo1
                        cast[ptr uint64](addr sWu[dstHi])[] = pHi0; cast[ptr uint64](addr sWu[dstHi + 4])[] = pHi1
                    u5Grp(0, qh0); u5Grp(1, qh1); u5Grp(2, qh2); u5Grp(3, qh3)
                else:
                  const h2 = sp shr 1
                  const hiNib = sp and 1
                  const qlShift = uint32(hiNib * 4)
                  const qhShift0 = uint32(hiNib * 4)
                  const qhShift1 = uint32(hiNib * 4 + 2)
                  let sc64 = ldQ6U64(bs + 192'i64 + int64(h2 * 8))
                  const scBase = hiNib * 32
                  let sA0H2 = wmmaPackSameHalf2Dev(dScaleQ6 * cfloat(cast[int8](uint8((sc64 shr uint32(scBase)) and 0xFF'u64))))
                  let sA1H2 = wmmaPackSameHalf2Dev(dScaleQ6 * cfloat(cast[int8](uint8((sc64 shr uint32(scBase + 8)) and 0xFF'u64))))
                  let sB0H2 = wmmaPackSameHalf2Dev(dScaleQ6 * cfloat(cast[int8](uint8((sc64 shr uint32(scBase + 16)) and 0xFF'u64))))
                  let sB1H2 = wmmaPackSameHalf2Dev(dScaleQ6 * cfloat(cast[int8](uint8((sc64 shr uint32(scBase + 24)) and 0xFF'u64))))
                  template u6Grp(kGrp: static int) =
                    let qlOff = bs + int64(h2 * 64 + kGrp * 8)
                    let qhOff = bs + 128'i64 + int64(h2 * 32 + kGrp * 8)
                    let ql0 = ldQ6U64(qlOff)
                    let ql1 = ldQ6U64(qlOff + 32'i64)
                    let qh = ldQ6U64(qhOff)
                    let sAH2 = when kGrp < 2: sA0H2 else: sA1H2
                    let sBH2 = when kGrp < 2: sB0H2 else: sB1H2
                    let dstLo = wRowOff + ((kGrp * 8) xor swzW)
                    let dstHi = dstLo xor 32
                    let pLo0 = wmmaUnpackQ6Half4U64Dev(uint32(ql0 and 0xFFFFFFFF'u64), uint32(qh and 0xFFFFFFFF'u64), qlShift, qhShift0, sAH2)
                    let pHi0 = wmmaUnpackQ6Half4U64Dev(uint32(ql1 and 0xFFFFFFFF'u64), uint32(qh and 0xFFFFFFFF'u64), qlShift, qhShift1, sBH2)
                    let pLo1 = wmmaUnpackQ6Half4U64Dev(uint32(ql0 shr 32'u64), uint32(qh shr 32'u64), qlShift, qhShift0, sAH2)
                    let pHi1 = wmmaUnpackQ6Half4U64Dev(uint32(ql1 shr 32'u64), uint32(qh shr 32'u64), qlShift, qhShift1, sBH2)
                    if wIsUp == 0'i32:
                      cast[ptr uint64](addr sWg[dstLo])[] = pLo0; cast[ptr uint64](addr sWg[dstLo + 4])[] = pLo1
                      cast[ptr uint64](addr sWg[dstHi])[] = pHi0; cast[ptr uint64](addr sWg[dstHi + 4])[] = pHi1
                    else:
                      cast[ptr uint64](addr sWu[dstLo])[] = pLo0; cast[ptr uint64](addr sWu[dstLo + 4])[] = pLo1
                      cast[ptr uint64](addr sWu[dstHi])[] = pHi0; cast[ptr uint64](addr sWu[dstHi + 4])[] = pHi1
                  u6Grp(0); u6Grp(1); u6Grp(2); u6Grp(3)
              else:
                for kGrp in 0 ..< 8:
                  let off = wRowOff + kGrp * 8
                  if wIsUp == 0'i32:
                    cast[ptr uint64](addr sWg[off])[] = 0'u64; cast[ptr uint64](addr sWg[off + 4])[] = 0'u64
                  else:
                    cast[ptr uint64](addr sWu[off])[] = 0'u64; cast[ptr uint64](addr sWu[off + 4])[] = 0'u64

              wmmaStore16BToLdsDev(addr sX[xDstBase0], addr xv0)
              if hasHi16:
                wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
              hippoSyncthreads()

              let nxtCol = kBase + cint((sp + 1) * 64)
              if nxtCol < nCols:
                wmmaLoad16BOutDev(addr xv0, addr x16[xRowOff0 + int64(nxtCol)], ok0)
                if hasHi16:
                  wmmaLoad16BOutDev(addr xv1, addr x16[xRowOff1 + int64(nxtCol)], ok1)

              if hasHi16:
                template stepGU2(kOff: static int) =
                  var fragB0 {.noinit.}: HippoWmmaTileFrag
                  var fragAg {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragB0, addr sX[0], 0, kOff)
                  wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                  cg0 = wmmaMmaNative(fragB0, fragAg, cg0)
                  var fragAu {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                  cu0 = wmmaMmaNative(fragB0, fragAu, cu0)
                  var fragB1 {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragB1, addr sX[0], 16, kOff)
                  cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                  cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
                stepGU2(0); stepGU2(16); stepGU2(32); stepGU2(48)
              else:
                template stepGU0(kOff: static int) =
                  var fragB0 {.noinit.}: HippoWmmaTileFrag
                  var fragAg {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragB0, addr sX[0], 0, kOff)
                  wmmaLoadTile16Swz64(fragAg, addr sWg[0], aRowOff, kOff)
                  cg0 = wmmaMmaNative(fragB0, fragAg, cg0)
                  var fragAu {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragAu, addr sWu[0], aRowOff, kOff)
                  cu0 = wmmaMmaNative(fragB0, fragAu, cu0)
                stepGU0(0); stepGU0(16); stepGU0(32); stepGU0(48)
              hippoSyncthreads()

          runSp32(0); runSp32(1); runSp32(2); runSp32(3)
          kBase = kBase + 256'i32

        # 0-shuffle epilogue aliasing dead sX[32 * 64] (exact 4,096 B fit for 32 tokens x 64 FP16 rows).
        const EpStride64 = 64
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let gE = lane shr 2'i32
        let t2 = (lane and 3'i32) shl 1'i32
        let cLocal0 = warpM * 16'i32 + t2
        let cLocal1 = cLocal0 + 8'i32
        template storeGuTileNat(cgV, cuV: HippoWmmaFloat8, tokTileBase: cint) =
          let lt0 = tokTileBase + gE
          let lt1 = lt0 + 8'i32
          template emitPair(lt: cint, cLoc: cint, idx0, idx1: static int) =
            if lt < pLen:
              var g0 = hippoWmmaGetF32(cgV, idx0); var u0 = hippoWmmaGetF32(cuV, idx0)
              var g1 = hippoWmmaGetF32(cgV, idx1); var u1 = hippoWmmaGetF32(cuV, idx1)
              if dGateUp != nil:
                let pos = baseOff + pStart + lt
                let dBase = int64(pos) * int64(2'i32 * expertRows)
                let gr = int64(rowBase + cLoc)
                g0 = g0 + hippoHalfToFloat(dArr[dBase + gr])
                g1 = g1 + hippoHalfToFloat(dArr[dBase + gr + 1'i64])
                u0 = u0 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr])
                u1 = u1 + hippoHalfToFloat(dArr[dBase + int64(expertRows) + gr + 1'i64])
              cast[ptr uint32](addr sX[int(lt) * EpStride64 + int(cLoc)])[] =
                wmmaPackHalf2Dev(wmmaFastSiluDev(g0) * u0, wmmaFastSiluDev(g1) * u1)
          emitPair(lt0, cLocal0, 0, 1)
          emitPair(lt1, cLocal0, 2, 3)
          emitPair(lt0, cLocal1, 4, 5)
          emitPair(lt1, cLocal1, 6, 7)
        storeGuTileNat(cg0, cu0, 0'i32)
        if hasHi16:
          storeGuTileNat(cg1, cu1, 16'i32)
        hippoSyncthreads()
        let cOff = (tid and 7'i32) * 8'i32
        let tOff = tid shr 3'i32
        if tOff < pLen:
          let pos = baseOff + pStart + tOff
          let dstOff = int64(pos) * int64(expertRows) + int64(rowBase + cOff)
          let sOff = int(tOff) * EpStride64 + int(cOff)
          wmmaStore16BNtDev(addr dst[dstOff],
                            cast[ptr uint64](addr sX[sOff])[],
                            cast[ptr uint64](addr sX[sOff + 4])[])
        if hasHi16:
          let lt1 = tOff + 16'i32
          if lt1 < pLen:
            let pos = baseOff + pStart + lt1
            let dstOff = int64(pos) * int64(expertRows) + int64(rowBase + cOff)
            let sOff = int(lt1) * EpStride64 + int(cOff)
            wmmaStore16BNtDev(addr dst[dstOff],
                              cast[ptr uint64](addr sX[sOff])[],
                              cast[ptr uint64](addr sX[sOff + 4])[])

    defineMoeGateUpFlat64x32F16X(moeGateUpFlat64x32ParSkipQ4KF16XKernel, 4)
    defineMoeGateUpFlat64x32F16X(moeGateUpFlat64x32ParSkipQ5KF16XKernel, 5)
    defineMoeGateUpFlat64x32F16X(moeGateUpFlat64x32ParSkipQ6KF16XKernel, 6)
    {.pop.}
  defineMoeGateUpFlatQ5K(moeGateUpFlat32ParSkipQ5KKernel, WmmaBn32)
  defineMoeGateUpFlatQ5K(moeGateUpFlat64ParSkipQ5KKernel, WmmaBn64)
  defineMoeGateUpFlatQ5K(moeGateUpFlat32ParSkipQ5KF16XKernel, WmmaBn32, true)
  defineMoeGateUpFlatQ5K(moeGateUpFlat64ParSkipQ5KF16XKernel, WmmaBn64, true)
  defineMoeGateUpFlatQ6K(moeGateUpFlat32ParSkipQ6KKernel, WmmaBn32)
  defineMoeGateUpFlatQ6K(moeGateUpFlat64ParSkipQ6KKernel, WmmaBn64)
  defineMoeGateUpFlatQ6K(moeGateUpFlat32ParSkipQ6KF16XKernel, WmmaBn32, true)
  defineMoeGateUpFlatQ6K(moeGateUpFlat64ParSkipQ6KF16XKernel, WmmaBn64, true)

  template defineMoeGateUpFlatIQ4XS(procName: untyped, tileBn: static int,
                                    xIsFp16: static bool = false) =
    proc procName(interOut, xData: ptr cfloat, gateExps, upExps: ptr uint8,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  nCols, expertRows, topK: cint,
                  gateSliceBytes, upSliceBytes: int64,
                  dGateUp: ptr cfloat) {.hippoGlobal.} =
      ## 256T Flat-tile 64x{32,64} Par-sW IQ4_XS Coal2 + 256-col hdr hoist (ds_load_b128, optional FP16 x).
      var sWg {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sWu {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * WmmaStride64, uint16]
      var sTok {.hippoShared.}: array[tileBn, cint]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32: return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wSubTid = tid and 127'i32
      let wIsUp = tid shr 7'i32
      let wLr = wSubTid shr 1'i32
      let wHalf = wSubTid and 1'i32
      let gRow = rowBase + wLr
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let gw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](gateExps)[int64(eidx) * gateSliceBytes])
      let uw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](upExps)[int64(eidx) * upSliceBytes])
      let wMat = if wIsUp == 0'i32: gw else: uw
      when xIsFp16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[uint16]](interOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          sTok[tid] = p shr 8'i32
        else:
          sTok[tid] = -1'i32
      hippoSyncthreads()

      let myXTok = sTok[xLocalTok]
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64
      var cg = hippoWmmaZeroF32()
      var cu = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        let myXTok1 = sTok[xLocalTok + 32'i32]
        let hasHi = pLen > 32'i32
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        let bRowBase1 = int(warpN * 16'i32 + 32'i32 + lane16) * WmmaStride64
        var cg1 = hippoWmmaZeroF32()
        var cu1 = hippoWmmaZeroF32()

      let nBlocks = nCols div 256'i32
      let rowStride = int64(nBlocks) * 136'i64
      let oLo = int(wLr) * WmmaStride64 + int(wHalf) * 32
      let iqLut = iq4nlLut(uint8(lane and 15'i32))
      let inBounds = gRow < expertRows
      let gRowSafe = if inBounds: gRow else: 0'i32

      var kBase = 0'i32
      while kBase < nCols:
        let blk = kBase shr 8'i32
        let bs = int64(gRowSafe) * rowStride + int64(blk) * 136'i64
        when declared(hippoLoadU64):
          let hdr = hippoLoadU64(addr wMat[bs])
        else:
          let hdr = uint64(hippoLoadU32(addr wMat[bs])) or (uint64(hippoLoadU32(addr wMat[bs + 4'i64])) shl 32'u64)

        template runSp(sp: static int) =
          block:
            let ib = cint(sp * 2) + wHalf
            let dl = if inBounds: iq4xsScaleFromHdr(hdr, ib) else: 0.0'f32
            let qb = bs + 8'i64 + int64(ib * 16'i32)
            template uIq(q4w: uint32, qOff: int) =
              block:
                let b0 = q4w and 0xFF'u32; let b1 = (q4w shr 8'u32) and 0xFF'u32
                let b2 = (q4w shr 16'u32) and 0xFF'u32; let b3 = q4w shr 24'u32
                let lo4 = wmmaPackHalf4Dev(
                  dl * shfl(iqLut, cint(b0 and 0x0F'u32)), dl * shfl(iqLut, cint(b1 and 0x0F'u32)),
                  dl * shfl(iqLut, cint(b2 and 0x0F'u32)), dl * shfl(iqLut, cint(b3 and 0x0F'u32)))
                let hi4 = wmmaPackHalf4Dev(
                  dl * shfl(iqLut, cint(b0 shr 4'u32)), dl * shfl(iqLut, cint(b1 shr 4'u32)),
                  dl * shfl(iqLut, cint(b2 shr 4'u32)), dl * shfl(iqLut, cint(b3 shr 4'u32)))
                if wIsUp == 0'i32:
                  cast[ptr uint64](addr sWg[oLo + qOff])[] = lo4
                  cast[ptr uint64](addr sWg[oLo + 16 + qOff])[] = hi4
                else:
                  cast[ptr uint64](addr sWu[oLo + qOff])[] = lo4
                  cast[ptr uint64](addr sWu[oLo + 16 + qOff])[] = hi4
            when declared(hippoLoadU64):
              block:
                let q64a = hippoLoadU64(addr wMat[qb])
                uIq(uint32(q64a and 0xFFFFFFFF'u64), 0); uIq(uint32(q64a shr 32'u64), 4)
              block:
                let q64b = hippoLoadU64(addr wMat[qb + 8'i64])
                uIq(uint32(q64b and 0xFFFFFFFF'u64), 8); uIq(uint32(q64b shr 32'u64), 12)
            else:
              uIq(hippoLoadU32(addr wMat[qb]), 0); uIq(hippoLoadU32(addr wMat[qb + 4'i64]), 4)
              uIq(hippoLoadU32(addr wMat[qb + 8'i64]), 8); uIq(hippoLoadU32(addr wMat[qb + 12'i64]), 12)

            let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
            if myXTok >= 0'i32:
              let xSrc = myXTok * nCols + kBase + cint(sp * 64) + xColOff
              when xIsFp16:
                wmmaDevMemcpy(addr sX[xDstBase], addr x16[xSrc], 16.csize_t)
              else:
                var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                loadX4(x, xSrc, x0, x1, x2, x3)
                loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                wmmaStoreHalf4U64(sX, xDstBase + 0, x0, x1, x2, x3)
                wmmaStoreHalf4U64(sX, xDstBase + 4, x4, x5, x6, x7)
            elif xLocalTok < 16'i32 or pLen > 16'i32:
              cast[ptr uint64](addr sX[xDstBase + 0])[] = 0'u64
              cast[ptr uint64](addr sX[xDstBase + 4])[] = 0'u64
            when tileBn == WmmaBn64:
              if hasHi:
                let xDstBase1 = int(xLocalTok + 32'i32) * WmmaStride64 + int(xColOff)
                if myXTok1 >= 0'i32:
                  let xSrc = myXTok1 * nCols + kBase + cint(sp * 64) + xColOff
                  when xIsFp16:
                    wmmaDevMemcpy(addr sX[xDstBase1], addr x16[xSrc], 16.csize_t)
                  else:
                    var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
                    loadX4(x, xSrc, x0, x1, x2, x3)
                    loadX4(x, xSrc + 4'i32, x4, x5, x6, x7)
                    wmmaStoreHalf4U64(sX, xDstBase1 + 0, x0, x1, x2, x3)
                    wmmaStoreHalf4U64(sX, xDstBase1 + 4, x4, x5, x6, x7)
                elif xLocalTok < 16'i32 or pLen > 48'i32:
                  cast[ptr uint64](addr sX[xDstBase1 + 0])[] = 0'u64
                  cast[ptr uint64](addr sX[xDstBase1 + 4])[] = 0'u64
            hippoSyncthreads()

            if activeWarp:
              let bTile = int(warpN * 16'i32) * WmmaStride64
              let aTile = int(warpM * 16'i32) * WmmaStride64
              when tileBn == WmmaBn64:
                let bTile1 = int(warpN * 16'i32 + 32'i32) * WmmaStride64
              template stepGU(kOff: static int) =
                var fragB {.noinit.}: HippoWmmaTileFrag
                var fragAg {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragB, addr sX[bTile + kOff], WmmaStride64, lane16)
                wmmaLoadTile16(fragAg, addr sWg[aTile + kOff], WmmaStride64, lane16)
                cg = wmmaMmaNative(fragB, fragAg, cg)
                var fragAu {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragAu, addr sWu[aTile + kOff], WmmaStride64, lane16)
                cu = wmmaMmaNative(fragB, fragAu, cu)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16(fragB1, addr sX[bTile1 + kOff], WmmaStride64, lane16)
                    cg1 = wmmaMmaNative(fragB1, fragAg, cg1)
                    cu1 = wmmaMmaNative(fragB1, fragAu, cu1)
              stepGU(0); stepGU(16); stepGU(32); stepGU(48)
            hippoSyncthreads()

        runSp(0); runSp(1); runSp(2); runSp(3)
        kBase = kBase + 256'i32

      if activeWarp:
        wmmaFinalizeAcc(cg)
        wmmaFinalizeAcc(cu)
        when tileBn == WmmaBn64:
          if activeWarp1:
            wmmaFinalizeAcc(cg1)
            wmmaFinalizeAcc(cu1)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < expertRows and activeWarp:
        let dArr = cast[ptr UncheckedArray[uint16]](dGateUp)
        let tokBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tokBase + cint(i * 2)
          if lt < pLen:
            let pos = baseOff + pStart + lt
            let outBase = pos * expertRows
            var gv = hippoWmmaGetF32(cg, i)
            var uv = hippoWmmaGetF32(cu, i)
            if dGateUp != nil:
              let dBase = int64(pos) * int64(2'i32 * expertRows)
              gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
              uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
            dst[outBase + r] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)
        when tileBn == WmmaBn64:
          if activeWarp1:
            let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let pos = baseOff + pStart + lt
                let outBase = pos * expertRows
                var gv = hippoWmmaGetF32(cg1, i)
                var uv = hippoWmmaGetF32(cu1, i)
                if dGateUp != nil:
                  let dBase = int64(pos) * int64(2'i32 * expertRows)
                  gv = gv + hippoHalfToFloat(dArr[dBase + int64(r)])
                  uv = uv + hippoHalfToFloat(dArr[dBase + int64(expertRows + r)])
                dst[outBase + r] = hippoFloatToHalf(wmmaFastSiluDev(gv) * uv)

  defineMoeGateUpFlatIQ4XS(moeGateUpFlat32ParSkipIQ4XSKernel, WmmaBn32)
  defineMoeGateUpFlatIQ4XS(moeGateUpFlat64ParSkipIQ4XSKernel, WmmaBn64)
  defineMoeGateUpFlatIQ4XS(moeGateUpFlat32ParSkipIQ4XSF16XKernel, WmmaBn32, true)
  defineMoeGateUpFlatIQ4XS(moeGateUpFlat64ParSkipIQ4XSF16XKernel, WmmaBn64, true)

  template defineMoeDownFlatQ4K(procName: untyped, tileBn: static int) =
    proc procName(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                  weightsData: ptr cfloat,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  expertCols, outRows, topK: cint,
                  downSliceBytes: int64) {.hippoGlobal.} =
      ## 256T Flat-tile 64x{32,64} Coal4-1pass + 256-col header hoist non-atomic MoE Down Q4_K (CUDA LDSM/native MMA).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * WmmaStride64, uint16]
      var sPair {.hippoShared.}: array[tileBn, cint]
      var sWeight {.hippoShared.}: array[tileBn, cfloat]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32:
        return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wLr = tid shr 2'i32
      let wQ4 = tid and 3'i32
      let gRow = rowBase + wLr
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
      let interU16 = cast[ptr UncheckedArray[uint16]](interData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let dst = cast[ptr UncheckedArray[uint16]](pairOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
          sPair[tid] = fp
          sWeight[tid] = weights[fp]
        else:
          sPair[tid] = -1'i32
          sWeight[tid] = 0.0'f32
      hippoSyncthreads()

      let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      let bTileBase = int(warpN * 16'i32) * WmmaStride64
      let aTileBase = int(warpM * 16'i32) * WmmaStride64
      var c0 = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        let myPair1 = if xLocalTok + 32'i32 < pLen: baseOff + pStart + xLocalTok + 32'i32 else: -1'i32
        let hasHi = pLen > 32'i32
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        let bTileBase1 = int(warpN * 16'i32 + 32'i32) * WmmaStride64
        var c1 = hippoWmmaZeroF32()

      let nBlocks = expertCols div 256'i32
      let rowStride = int64(nBlocks) * 144'i64
      let oLo = int(wLr) * WmmaStride64 + int(wQ4) * 8
      let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
      let ok0 = if myPair >= 0'i32: 1'i32 else: 0'i32
      var xv0 {.noinit.}: WmmaX16Dev
      wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + xColOff], ok0)
      when tileBn == WmmaBn64:
        let xDstBase1 = int(xLocalTok + 32'i32) * WmmaStride64 + int(xColOff)
        let ok1 = if hasHi and myPair1 >= 0'i32: 1'i32 else: 0'i32
        var xv1 {.noinit.}: WmmaX16Dev
        if hasHi:
          wmmaLoad16BOutDev(addr xv1, addr interU16[myPair1 * expertCols + xColOff], ok1)

      var kBase = 0'i32
      while kBase < expertCols:
        let blk = kBase shr 8'i32
        var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
        var bs = 0'i64
        if gRow < outRows:
          bs = int64(gRow) * rowStride + int64(blk) * 144'i64
          when declared(hippoLoadU64):
            let ha = hippoLoadU64Aligned(addr dw[bs]); let hb = hippoLoadU64Aligned(addr dw[bs + 8'i64])
            h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
            h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
          else:
            h0 = hippoLoadU32Aligned(addr dw[bs]); h1 = hippoLoadU32Aligned(addr dw[bs + 4'i64])
            h2 = hippoLoadU32Aligned(addr dw[bs + 8'i64]); h3 = hippoLoadU32Aligned(addr dw[bs + 12'i64])
        let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

        template runSp(sp: static int) =
          block:
            if gRow < outRows:
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
              let d0 = dAll * cfloat(sc0); let m0 = -(dMin * cfloat(mn0))
              let d1 = dAll * cfloat(sc1); let m1 = -(dMin * cfloat(mn1))
              let qb = bs + 16'i64 + int64(sp * 32 + int(wQ4) * 8)
              template u4(q4w: uint32, qOff: int) =
                let b0 = q4w and 0xFF'u32; let b1 = (q4w shr 8'u32) and 0xFF'u32
                let b2 = (q4w shr 16'u32) and 0xFF'u32; let b3 = q4w shr 24'u32
                cast[ptr uint64](addr sW[oLo + qOff])[] = wmmaPackHalf4Dev(
                  hippoFmaf(d0, cfloat(b0 and 0x0F'u32), m0), hippoFmaf(d0, cfloat(b1 and 0x0F'u32), m0),
                  hippoFmaf(d0, cfloat(b2 and 0x0F'u32), m0), hippoFmaf(d0, cfloat(b3 and 0x0F'u32), m0))
                cast[ptr uint64](addr sW[oLo + 32 + qOff])[] = wmmaPackHalf4Dev(
                  hippoFmaf(d1, cfloat(b0 shr 4'u32), m1), hippoFmaf(d1, cfloat(b1 shr 4'u32), m1),
                  hippoFmaf(d1, cfloat(b2 shr 4'u32), m1), hippoFmaf(d1, cfloat(b3 shr 4'u32), m1))
              when declared(hippoLoadU64):
                let q64 = hippoLoadU64Aligned(addr dw[qb])
                u4(uint32(q64 and 0xFFFFFFFF'u64), 0); u4(uint32(q64 shr 32'u64), 4)
              else:
                u4(hippoLoadU32Aligned(addr dw[qb]), 0); u4(hippoLoadU32Aligned(addr dw[qb + 4'i64]), 4)
            else:
              cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
              cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64

            wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
            when tileBn == WmmaBn64:
              if hasHi:
                wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
            hippoSyncthreads()

            let nxtCol = kBase + cint((sp + 1) * 64)
            if nxtCol < expertCols:
              wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + nxtCol + xColOff], ok0)
              when tileBn == WmmaBn64:
                if hasHi:
                  wmmaLoad16BOutDev(addr xv1, addr interU16[myPair1 * expertCols + nxtCol + xColOff], ok1)

            if activeWarp:
              template stepK(kOff: static int) =
                var fragB {.noinit.}: HippoWmmaTileFrag
                var fragA {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragB, addr sX[bTileBase + kOff], WmmaStride64, lane16)
                wmmaLoadTile16(fragA, addr sW[aTileBase + kOff], WmmaStride64, lane16)
                c0 = wmmaMmaNative(fragB, fragA, c0)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16(fragB1, addr sX[bTileBase1 + kOff], WmmaStride64, lane16)
                    c1 = wmmaMmaNative(fragB1, fragA, c1)
              stepK(0); stepK(16); stepK(32); stepK(48)
            hippoSyncthreads()

        runSp(0); runSp(1); runSp(2); runSp(3)
        kBase = kBase + 256'i32

      if activeWarp:
        wmmaFinalizeAcc(c0)
        when tileBn == WmmaBn64:
          if activeWarp1:
            wmmaFinalizeAcc(c1)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < outRows and activeWarp:
        let tokBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tokBase + cint(i * 2)
          if lt < pLen:
            let outPair = sPair[lt]
            let v = sWeight[lt] * hippoWmmaGetF32(c0, i)
            let u = cast[uint32](v)
            dst[outPair * outRows + r] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
        when tileBn == WmmaBn64:
          if activeWarp1:
            let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let outPair = sPair[lt]
                let v = sWeight[lt] * hippoWmmaGetF32(c1, i)
                let u = cast[uint32](v)
                dst[outPair * outRows + r] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)

  template defineMoeDownFlatQ5K(procName: untyped, tileBn: static int) =
    proc procName(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                  weightsData: ptr cfloat,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  expertCols, outRows, topK: cint,
                  downSliceBytes: int64) {.hippoGlobal.} =
      ## Opt #187: 256T Flat-tile 64x{32,64} PipeX+Swz64 Coal4-1pass Q5_K non-atomic MoE Down (0 LDG.U8, STS.64).
      when HippoRuntime == "CUDA":
        const Stride64 = 64
      else:
        const Stride64 = WmmaStride64
      var sW {.hippoShared16.}: array[WmmaBm * Stride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * Stride64, uint16]
      var sPair {.hippoShared.}: array[tileBn, cint]
      var sWeight {.hippoShared.}: array[tileBn, cfloat]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32:
        return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wLr = tid shr 2'i32
      let wQ4 = tid and 3'i32
      let gRow = rowBase + wLr
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
      let interU16 = cast[ptr UncheckedArray[uint16]](interData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let dst = cast[ptr UncheckedArray[uint16]](pairOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
          sPair[tid] = fp
          sWeight[tid] = weights[fp]
        else:
          sPair[tid] = -1'i32
          sWeight[tid] = 0.0'f32
      hippoSyncthreads()

      let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      var c0 = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        let myPair1 = if xLocalTok + 32'i32 < pLen: baseOff + pStart + xLocalTok + 32'i32 else: -1'i32
        let hasHi = pLen > 32'i32
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        var c1 = hippoWmmaZeroF32()

      let nBlocks = expertCols div 256'i32
      let rowStride = int64(nBlocks) * 176'i64
      when HippoRuntime == "CUDA":
        let swzW = (int(wLr) and 7) shl 3
        let swzX = (int(xLocalTok) and 7) shl 3
      else:
        let swzW = 0
        let swzX = 0
      let oLo = int(wLr) * Stride64 + ((int(wQ4) * 8) xor swzW)
      let oHi = int(wLr) * Stride64 + ((int(wQ4) * 8 + 32) xor swzW)
      let xDstBase = int(xLocalTok) * Stride64 + (int(xColOff) xor swzX)
      when tileBn == WmmaBn64:
        let xDstBase1 = xDstBase + 32 * Stride64

      let aRowOff = int(warpM * 16'i32)
      let bRowOff = int(warpN * 16'i32)
      let aTile = aRowOff * Stride64
      let bTile = bRowOff * Stride64
      when tileBn == WmmaBn64:
        let bTile1 = (bRowOff + 32) * Stride64

      let ok0 = if myPair >= 0'i32: 1'i32 else: 0'i32
      let xRowOff0 = int64(if ok0 != 0'i32: myPair else: 0'i32) * int64(expertCols) + int64(xColOff)
      var xv0 {.noinit.}: WmmaX16Dev
      wmmaLoad16BOutDev(addr xv0, addr interU16[xRowOff0], ok0)
      when tileBn == WmmaBn64:
        let ok1 = if hasHi and myPair1 >= 0'i32: 1'i32 else: 0'i32
        let xRowOff1 = int64(if ok1 != 0'i32: myPair1 else: 0'i32) * int64(expertCols) + int64(xColOff)
        var xv1 {.noinit.}: WmmaX16Dev
        if hasHi:
          wmmaLoad16BOutDev(addr xv1, addr interU16[xRowOff1], ok1)

      var kBase = 0'i32
      while kBase < expertCols:
        let blk = kBase shr 8'i32
        var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
        var qh0 = 0'u32; var qh1 = 0'u32
        var bs = 0'i64
        if gRow < outRows:
          bs = int64(gRow) * rowStride + int64(blk) * 176'i64
          let qhOff = bs + 16'i64 + int64(wQ4 * 8'i32)
          when declared(hippoLoadU64Aligned):
            let ha = hippoLoadU64Aligned(addr dw[bs]); let hb = hippoLoadU64Aligned(addr dw[bs + 8'i64])
            h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
            h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
            let qh64 = hippoLoadU64Aligned(addr dw[qhOff])
            qh0 = uint32(qh64 and 0xFFFFFFFF'u64); qh1 = uint32(qh64 shr 32'u64)
          elif declared(hippoLoadU64):
            let ha = hippoLoadU64(addr dw[bs]); let hb = hippoLoadU64(addr dw[bs + 8'i64])
            h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
            h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
            let qh64 = hippoLoadU64(addr dw[qhOff])
            qh0 = uint32(qh64 and 0xFFFFFFFF'u64); qh1 = uint32(qh64 shr 32'u64)
          else:
            h0 = hippoLoadU32(addr dw[bs]); h1 = hippoLoadU32(addr dw[bs + 4'i64])
            h2 = hippoLoadU32(addr dw[bs + 8'i64]); h3 = hippoLoadU32(addr dw[bs + 12'i64])
            qh0 = hippoLoadU32(addr dw[qhOff]); qh1 = hippoLoadU32(addr dw[qhOff + 4'i64])
        let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

        template runSp(sp: static int) =
          block:
            if gRow < outRows:
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
              let d0 = dAll * cfloat(sc0); let m0 = -(dMin * cfloat(mn0))
              let d1 = dAll * cfloat(sc1); let m1 = -(dMin * cfloat(mn1))
              let qb = bs + 48'i64 + int64(sp * 32 + int(wQ4) * 8)
              const hShLo = uint32(sp * 2)
              const hShHi = uint32(sp * 2 + 1)
              template u5(q4w, qh4w: uint32, qOff: int) =
                block:
                  let b0 = q4w and 0xFF'u32; let b1 = (q4w shr 8'u32) and 0xFF'u32
                  let b2 = (q4w shr 16'u32) and 0xFF'u32; let b3 = q4w shr 24'u32
                  let hb0 = qh4w and 0xFF'u32; let hb1 = (qh4w shr 8'u32) and 0xFF'u32
                  let hb2 = (qh4w shr 16'u32) and 0xFF'u32; let hb3 = qh4w shr 24'u32
                  wmmaStoreHalf4U64(sW, oLo + qOff,
                    hippoFmaf(d0, cfloat((b0 and 0x0F'u32) or (((hb0 shr hShLo) and 1'u32) shl 4'u32)), m0),
                    hippoFmaf(d0, cfloat((b1 and 0x0F'u32) or (((hb1 shr hShLo) and 1'u32) shl 4'u32)), m0),
                    hippoFmaf(d0, cfloat((b2 and 0x0F'u32) or (((hb2 shr hShLo) and 1'u32) shl 4'u32)), m0),
                    hippoFmaf(d0, cfloat((b3 and 0x0F'u32) or (((hb3 shr hShLo) and 1'u32) shl 4'u32)), m0))
                  wmmaStoreHalf4U64(sW, oHi + qOff,
                    hippoFmaf(d1, cfloat((b0 shr 4'u32) or (((hb0 shr hShHi) and 1'u32) shl 4'u32)), m1),
                    hippoFmaf(d1, cfloat((b1 shr 4'u32) or (((hb1 shr hShHi) and 1'u32) shl 4'u32)), m1),
                    hippoFmaf(d1, cfloat((b2 shr 4'u32) or (((hb2 shr hShHi) and 1'u32) shl 4'u32)), m1),
                    hippoFmaf(d1, cfloat((b3 shr 4'u32) or (((hb3 shr hShHi) and 1'u32) shl 4'u32)), m1))
              when declared(hippoLoadU64Aligned):
                let q64 = hippoLoadU64Aligned(addr dw[qb])
                u5(uint32(q64 and 0xFFFFFFFF'u64), qh0, 0); u5(uint32(q64 shr 32'u64), qh1, 4)
              elif declared(hippoLoadU64):
                let q64 = hippoLoadU64(addr dw[qb])
                u5(uint32(q64 and 0xFFFFFFFF'u64), qh0, 0); u5(uint32(q64 shr 32'u64), qh1, 4)
              else:
                u5(hippoLoadU32(addr dw[qb]), qh0, 0); u5(hippoLoadU32(addr dw[qb + 4'i64]), qh1, 4)
            else:
              cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
              cast[ptr uint64](addr sW[oHi])[] = 0'u64; cast[ptr uint64](addr sW[oHi + 4])[] = 0'u64

            wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
            when tileBn == WmmaBn64:
              if hasHi:
                wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
            hippoSyncthreads()

            let nxtCol = kBase + cint(sp * 64 + 64)
            if nxtCol < expertCols:
              wmmaLoad16BOutDev(addr xv0, addr interU16[xRowOff0 + int64(nxtCol)], ok0)
              when tileBn == WmmaBn64:
                if hasHi:
                  wmmaLoad16BOutDev(addr xv1, addr interU16[xRowOff1 + int64(nxtCol)], ok1)

            if activeWarp:
              template stepK(kOff: static int) =
                var fragB {.noinit.}: HippoWmmaTileFrag
                var fragA {.noinit.}: HippoWmmaTileFrag
                when HippoRuntime == "CUDA":
                  wmmaLoadTile16Swz64(fragB, addr sX[0], bRowOff, kOff)
                  wmmaLoadTile16Swz64(fragA, addr sW[0], aRowOff, kOff)
                else:
                  wmmaLoadTile16(fragB, addr sX[bTile + kOff], Stride64, lane16)
                  wmmaLoadTile16(fragA, addr sW[aTile + kOff], Stride64, lane16)
                c0 = wmmaMmaNative(fragB, fragA, c0)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    when HippoRuntime == "CUDA":
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff + 32, kOff)
                    else:
                      wmmaLoadTile16(fragB1, addr sX[bTile1 + kOff], Stride64, lane16)
                    c1 = wmmaMmaNative(fragB1, fragA, c1)
              stepK(0); stepK(16); stepK(32); stepK(48)
            hippoSyncthreads()

        runSp(0); runSp(1); runSp(2); runSp(3)
        kBase = kBase + 256'i32

      if activeWarp:
        wmmaFinalizeAcc(c0)
        when tileBn == WmmaBn64:
          if activeWarp1:
            wmmaFinalizeAcc(c1)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < outRows and activeWarp:
        let tokBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tokBase + cint(i * 2)
          if lt < pLen:
            let outPair = sPair[lt]
            let v = sWeight[lt] * hippoWmmaGetF32(c0, i)
            let u = cast[uint32](v)
            dst[outPair * outRows + r] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
        when tileBn == WmmaBn64:
          if activeWarp1:
            let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let outPair = sPair[lt]
                let v = sWeight[lt] * hippoWmmaGetF32(c1, i)
                let u = cast[uint32](v)
                dst[outPair * outRows + r] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)

  template defineMoeDownFlatQ6K(procName: untyped, tileBn: static int) =
    proc procName(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                  weightsData: ptr cfloat,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  expertCols, outRows, topK: cint,
                  downSliceBytes: int64) {.hippoGlobal.} =
      ## 256T Flat-tile 64x{32,64} Coal4-1pass + 128-col half-SB reuse non-atomic MoE Down Q6_K.
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * WmmaStride64, uint16]
      var sPair {.hippoShared.}: array[tileBn, cint]
      var sWeight {.hippoShared.}: array[tileBn, cfloat]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32:
        return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wLr = tid shr 2'i32
      let wQ4 = tid and 3'i32
      let wHalf = wQ4 shr 1'i32
      let gRow = rowBase + wLr
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
      let interU16 = cast[ptr UncheckedArray[uint16]](interData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let dst = cast[ptr UncheckedArray[uint16]](pairOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
          sPair[tid] = fp
          sWeight[tid] = weights[fp]
        else:
          sPair[tid] = -1'i32
          sWeight[tid] = 0.0'f32
      hippoSyncthreads()

      let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64
      var c0 = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        let myPair1 = if xLocalTok + 32'i32 < pLen: baseOff + pStart + xLocalTok + 32'i32 else: -1'i32
        let hasHi = pLen > 32'i32
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        let bRowBase1 = int(warpN * 16'i32 + 32'i32 + lane16) * WmmaStride64
        var c1 = hippoWmmaZeroF32()

      let nBlocks = expertCols div 256'i32
      let rowStride = int64(nBlocks) * 210'i64
      let oLo = int(wLr) * WmmaStride64 + int(wQ4) * 8
      let oHi = oLo + 32
      let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
      let ok0 = if myPair >= 0'i32: 1'i32 else: 0'i32
      var xv0 {.noinit.}: WmmaX16Dev
      wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + xColOff], ok0)
      when tileBn == WmmaBn64:
        let xDstBase1 = int(xLocalTok + 32'i32) * WmmaStride64 + int(xColOff)
        let ok1 = if hasHi and myPair1 >= 0'i32: 1'i32 else: 0'i32
        var xv1 {.noinit.}: WmmaX16Dev
        if hasHi:
          wmmaLoad16BOutDev(addr xv1, addr interU16[myPair1 * expertCols + xColOff], ok1)

      when tileBn == WmmaBn64 and declared(hippoLoadU64):
        let rowBaseBytes = int64(gRow) * rowStride
        let sh0 = uint32(wHalf * 8'i32)
        var dScaleP = 0.0'f32; var sc64P = 0'u64; var ql0P = 0'u64; var ql1P = 0'u64; var qhP = 0'u64
        if gRow < outRows:
          dScaleP = hippoHalfToFloat(uint16(dw[rowBaseBytes + 208'i64]) or (uint16(dw[rowBaseBytes + 209'i64]) shl 8))
          sc64P = hippoLoadU64(addr dw[rowBaseBytes + 192'i64])
          let qlOffInit = int64(wQ4 * 8'i32)
          ql0P = hippoLoadU64(addr dw[rowBaseBytes + qlOffInit])
          ql1P = hippoLoadU64(addr dw[rowBaseBytes + qlOffInit + 32'i64])
          qhP = hippoLoadU64(addr dw[rowBaseBytes + 128'i64 + qlOffInit])

      var kBase = 0'i32
      while kBase < expertCols:
        var ql0_0 = 0'u32; var ql0_1 = 0'u32; var ql1_0 = 0'u32; var ql1_1 = 0'u32; var qh_0 = 0'u32; var qh_1 = 0'u32
        var sc0 = 0.0'f32; var sc1 = 0.0'f32; var sc2 = 0.0'f32; var sc3 = 0.0'f32
        when tileBn == WmmaBn64 and declared(hippoLoadU64):
          if gRow < outRows:
            sc0 = dScaleP * cfloat(cast[int8](uint8((sc64P shr sh0) and 0xFF'u64)))
            sc1 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 16'u32)) and 0xFF'u64)))
            sc2 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 32'u32)) and 0xFF'u64)))
            sc3 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 48'u32)) and 0xFF'u64)))
            ql0_0 = uint32(ql0P and 0xFFFFFFFF'u64); ql0_1 = uint32(ql0P shr 32'u64)
            ql1_0 = uint32(ql1P and 0xFFFFFFFF'u64); ql1_1 = uint32(ql1P shr 32'u64)
            qh_0 = uint32(qhP and 0xFFFFFFFF'u64); qh_1 = uint32(qhP shr 32'u64)
        else:
          let blk = kBase shr 8'i32
          let h2 = (kBase shr 7'i32) and 1'i32
          if gRow < outRows:
            let bs = int64(gRow) * rowStride + int64(blk) * 210'i64
            let dScale = hippoHalfToFloat(uint16(dw[bs + 208'i64]) or (uint16(dw[bs + 209'i64]) shl 8))
            let qlOff0 = int64(h2 * 64'i32 + wQ4 * 8'i32)
            let qhOff = 128'i64 + int64(h2 * 32'i32 + wQ4 * 8'i32)
            when declared(hippoLoadU64):
              let sc64 = hippoLoadU64(addr dw[bs + 192'i64 + int64(h2 * 8'i32)])
              let sh0 = uint32(wHalf * 8'i32)
              sc0 = dScale * cfloat(cast[int8](uint8((sc64 shr sh0) and 0xFF'u64)))
              sc1 = dScale * cfloat(cast[int8](uint8((sc64 shr (sh0 + 16'u32)) and 0xFF'u64)))
              sc2 = dScale * cfloat(cast[int8](uint8((sc64 shr (sh0 + 32'u32)) and 0xFF'u64)))
              sc3 = dScale * cfloat(cast[int8](uint8((sc64 shr (sh0 + 48'u32)) and 0xFF'u64)))
              let t0 = hippoLoadU64(addr dw[bs + qlOff0]); let t1 = hippoLoadU64(addr dw[bs + qlOff0 + 32'i64])
              let th = hippoLoadU64(addr dw[bs + qhOff])
              ql0_0 = uint32(t0 and 0xFFFFFFFF'u64); ql0_1 = uint32(t0 shr 32'u64)
              ql1_0 = uint32(t1 and 0xFFFFFFFF'u64); ql1_1 = uint32(t1 shr 32'u64)
              qh_0 = uint32(th and 0xFFFFFFFF'u64); qh_1 = uint32(th shr 32'u64)
            else:
              let scBase = bs + 192'i64 + int64(h2 * 8'i32 + wHalf)
              sc0 = dScale * cfloat(cast[int8](dw[scBase]))
              sc1 = dScale * cfloat(cast[int8](dw[scBase + 2'i64]))
              sc2 = dScale * cfloat(cast[int8](dw[scBase + 4'i64]))
              sc3 = dScale * cfloat(cast[int8](dw[scBase + 6'i64]))
              ql0_0 = hippoLoadU32(addr dw[bs + qlOff0]); ql0_1 = hippoLoadU32(addr dw[bs + qlOff0 + 4'i64])
              ql1_0 = hippoLoadU32(addr dw[bs + qlOff0 + 32'i64]); ql1_1 = hippoLoadU32(addr dw[bs + qlOff0 + 36'i64])
              qh_0 = hippoLoadU32(addr dw[bs + qhOff]); qh_1 = hippoLoadU32(addr dw[bs + qhOff + 4'i64])

        template runSub(hiNib: static int, sA, sB: cfloat, kOffIn: cint) =
          block:
            if gRow < outRows:
              const qlShift = uint32(hiNib * 4)
              const qhShift0 = uint32(hiNib * 4)
              const qhShift1 = uint32(hiNib * 4 + 2)
              let sAH2 = wmmaPackSameHalf2Dev(sA)
              let sBH2 = wmmaPackSameHalf2Dev(sB)
              template unpack4(qlw0, qlw1, qhw: uint32, off: static int) =
                cast[ptr uint64](addr sW[oLo + off])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlShift, qhShift0, sAH2)
                cast[ptr uint64](addr sW[oHi + off])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlShift, qhShift1, sBH2)
              unpack4(ql0_0, ql1_0, qh_0, 0)
              unpack4(ql0_1, ql1_1, qh_1, 4)
            else:
              cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
              cast[ptr uint64](addr sW[oHi])[] = 0'u64; cast[ptr uint64](addr sW[oHi + 4])[] = 0'u64

            wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
            when tileBn == WmmaBn64:
              if hasHi:
                wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
            hippoSyncthreads()

            let nxtCol = kOffIn + 64'i32
            if nxtCol < expertCols:
              wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + nxtCol + xColOff], ok0)
              when tileBn == WmmaBn64:
                if hasHi:
                  wmmaLoad16BOutDev(addr xv1, addr interU16[myPair1 * expertCols + nxtCol + xColOff], ok1)
              when tileBn == WmmaBn64 and declared(hippoLoadU64) and hiNib == 1:
                if gRow < outRows:
                  let nBlk = nxtCol shr 8'i32
                  let nH2 = (nxtCol shr 7'i32) and 1'i32
                  let nbs = rowBaseBytes + int64(nBlk) * 210'i64
                  if nH2 == 0'i32:
                    dScaleP = hippoHalfToFloat(uint16(dw[nbs + 208'i64]) or (uint16(dw[nbs + 209'i64]) shl 8))
                  sc64P = hippoLoadU64(addr dw[nbs + 192'i64 + int64(nH2 * 8'i32)])
                  let nQlOff = int64(nH2 * 64'i32 + wQ4 * 8'i32)
                  ql0P = hippoLoadU64(addr dw[nbs + nQlOff])
                  ql1P = hippoLoadU64(addr dw[nbs + nQlOff + 32'i64])
                  qhP = hippoLoadU64(addr dw[nbs + 128'i64 + int64(nH2 * 32'i32 + wQ4 * 8'i32)])

            if activeWarp:
              let bTile = int(warpN * 16'i32) * WmmaStride64
              let aTile = int(warpM * 16'i32) * WmmaStride64
              when tileBn == WmmaBn64:
                let bTile1 = int(warpN * 16'i32 + 32'i32) * WmmaStride64
              template stepK(kOff: static int) =
                var fragB {.noinit.}: HippoWmmaTileFrag
                var fragA {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragB, addr sX[bTile + kOff], WmmaStride64, lane16)
                wmmaLoadTile16(fragA, addr sW[aTile + kOff], WmmaStride64, lane16)
                c0 = wmmaMmaNative(fragB, fragA, c0)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16(fragB1, addr sX[bTile1 + kOff], WmmaStride64, lane16)
                    c1 = wmmaMmaNative(fragB1, fragA, c1)
              stepK(0); stepK(16); stepK(32); stepK(48)
            hippoSyncthreads()

        runSub(0, sc0, sc1, kBase)
        runSub(1, sc2, sc3, kBase + 64'i32)
        kBase = kBase + 128'i32

      if activeWarp:
        wmmaFinalizeAcc(c0)
        when tileBn == WmmaBn64:
          if activeWarp1:
            wmmaFinalizeAcc(c1)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < outRows and activeWarp:
        let tokBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tokBase + cint(i * 2)
          if lt < pLen:
            let outPair = sPair[lt]
            let v = sWeight[lt] * hippoWmmaGetF32(c0, i)
            let u = cast[uint32](v)
            dst[outPair * outRows + r] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
        when tileBn == WmmaBn64:
          if activeWarp1:
            let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let outPair = sPair[lt]
                let v = sWeight[lt] * hippoWmmaGetF32(c1, i)
                let u = cast[uint32](v)
                dst[outPair * outRows + r] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)

  {.push stackTrace: off, checks: off.}
  proc moeDownFlat128x64PairQ4KKernel(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                                      weightsData: ptr cfloat,
                                      countsData, offsetsData, tilesData, pairsData: ptr int32,
                                      expertCols, outRows, topK: cint,
                                      downSliceBytes: int64)
      {.exportc, codegenDecl: (when HippoRuntime == "CUDA": "__global__ __launch_bounds__(256, 2) $# $#$#" else: "__global__ $# $#$#").} =
    ## 256T Flat-tile 128x64 (2x2 WMMA/warp, CUDA Swz64 LDSM + 0-shuffle native epilogue) non-atomic MoE Down Q4_K.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[128 * Stride64, uint16]
    var sX {.hippoShared16.}: array[WmmaBn64 * Stride64, uint16]
    var sPair {.hippoShared.}: array[WmmaBn64, cint]
    var sWeight {.hippoShared.}: array[WmmaBn64, cfloat]

    let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
    if tp < 0'i32:
      return
    let eidx = tp shr 16'i32
    let pStart = tp and 0xFFFF'i32
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    let pLen = min(WmmaBn64.cint, cnt - pStart)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32

    let rowBase = cint(blockIdx.x) * 128'i32
    let wLr = tid shr 1'i32
    let wHalf = tid and 1'i32
    let gRow = rowBase + wLr
    let xLocalTok = tid shr 3'i32
    let xColOff = (tid and 7'i32) * 8'i32

    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
    let interU16 = cast[ptr UncheckedArray[uint16]](interData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let dst = cast[ptr UncheckedArray[uint16]](pairOut)

    if tid < WmmaBn64.cint:
      if tid < pLen:
        let p = pairs[baseOff + pStart + tid]
        let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
        sPair[tid] = fp
        sWeight[tid] = weights[fp]
      else:
        sPair[tid] = -1'i32
        sWeight[tid] = 0.0'f32
    hippoSyncthreads()

    let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
    let myPair1 = if xLocalTok + 32'i32 < pLen: baseOff + pStart + xLocalTok + 32'i32 else: -1'i32
    let hasHi = pLen > 32'i32
    let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
    let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
    let bRowOff = int(warpN * 16'i32)
    let aRowOff0 = int(warpM * 32'i32)
    let bTileBase = bRowOff * Stride64
    let aTileBase0 = aRowOff0 * Stride64
    var c00 = hippoWmmaZeroF32()
    var c01 = hippoWmmaZeroF32()
    var c10 = hippoWmmaZeroF32()
    var c11 = hippoWmmaZeroF32()

    let nBlocks = expertCols div 256'i32
    let rowBaseBytes = int64(gRow) * int64(nBlocks) * 144'i64
    let rowOk = gRow < outRows
    let oLoA = when HippoRuntime == "CUDA":
                 wLr * Stride64.cint + ((wHalf * 16'i32) xor ((wLr and 7'i32) shl 3'i32))
               else:
                 wLr * Stride64.cint + wHalf * 16'i32
    let swzX = when HippoRuntime == "CUDA": (xLocalTok and 7'i32) shl 3'i32 else: 0'i32
    let xDstBase = cint(xLocalTok) * Stride64.cint + (xColOff xor swzX)
    let ok0 = if myPair >= 0'i32: 1'i32 else: 0'i32
    let ok1 = if hasHi and myPair1 >= 0'i32: 1'i32 else: 0'i32
    var xv0 {.noinit.}: WmmaX16Dev
    var xv1 {.noinit.}: WmmaX16Dev
    wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + xColOff], ok0)
    if hasHi:
      wmmaLoad16BOutDev(addr xv1, addr interU16[myPair1 * expertCols + xColOff], ok1)

    var ha = 0'u64; var hb = 0'u64; var q64a = 0'u64; var q64b = 0'u64
    when declared(hippoLoadU64):
      if rowOk:
        ha = hippoLoadU64Aligned(addr dw[rowBaseBytes])
        hb = hippoLoadU64Aligned(addr dw[rowBaseBytes + 8'i64])
        let qb0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
        q64a = hippoLoadU64Aligned(addr dw[qb0])
        q64b = hippoLoadU64Aligned(addr dw[qb0 + 8'i64])

    var kBase = 0'i32
    while kBase < expertCols:
      let blk = kBase shr 8'i32
      let bs = rowBaseBytes + int64(blk) * 144'i64
      when not declared(hippoLoadU64):
        if rowOk:
          ha = uint64(hippoLoadU32Aligned(addr dw[bs])) or (uint64(hippoLoadU32Aligned(addr dw[bs + 4'i64])) shl 32'u64)
          hb = uint64(hippoLoadU32Aligned(addr dw[bs + 8'i64])) or (uint64(hippoLoadU32Aligned(addr dw[bs + 12'i64])) shl 32'u64)

      template runSp(sp: static int) =
        block:
          let oLoB = when HippoRuntime == "CUDA": oLoA xor 8'i32 else: oLoA + 8'i32
          let oHiA = when HippoRuntime == "CUDA": oLoA xor 32'i32 else: oLoA + 32'i32
          let oHiB = when HippoRuntime == "CUDA": oLoA xor 40'i32 else: oLoA + 40'i32
          if rowOk:
            let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
            let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
            let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
            let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
            let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
            let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
            let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
            template u4(q4w: uint32, dstLo, dstHi: int) =
              wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[dstLo]),
                                      cast[ptr uint64](addr sW[dstHi]))
            when declared(hippoLoadU64):
              u4(uint32(q64a and 0xFFFFFFFF'u64), oLoA, oHiA)
              u4(uint32(q64a shr 32'u64), oLoA + 4, oHiA + 4)
              u4(uint32(q64b and 0xFFFFFFFF'u64), oLoB, oHiB)
              u4(uint32(q64b shr 32'u64), oLoB + 4, oHiB + 4)
            else:
              let qb = bs + 16'i64 + int64(sp * 32 + int(wHalf) * 16)
              u4(hippoLoadU32Aligned(addr dw[qb]), oLoA, oHiA)
              u4(hippoLoadU32Aligned(addr dw[qb + 4'i64]), oLoA + 4, oHiA + 4)
              u4(hippoLoadU32Aligned(addr dw[qb + 8'i64]), oLoB, oHiB)
              u4(hippoLoadU32Aligned(addr dw[qb + 12'i64]), oLoB + 4, oHiB + 4)
          else:
            cast[ptr uint64](addr sW[oLoA])[] = 0'u64; cast[ptr uint64](addr sW[oLoA + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oLoB])[] = 0'u64; cast[ptr uint64](addr sW[oLoB + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oHiA])[] = 0'u64; cast[ptr uint64](addr sW[oHiA + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oHiB])[] = 0'u64; cast[ptr uint64](addr sW[oHiB + 4])[] = 0'u64

          wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
          if hasHi:
            wmmaStore16BToLdsDev(addr sX[xDstBase + 32 * Stride64], addr xv1)
          hippoSyncthreads()

          let nxtCol = kBase + cint((sp + 1) * 64)
          if nxtCol < expertCols:
            wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + nxtCol + xColOff], ok0)
            if hasHi:
              wmmaLoad16BOutDev(addr xv1, addr interU16[myPair1 * expertCols + nxtCol + xColOff], ok1)
            when declared(hippoLoadU64):
              if rowOk:
                when sp < 3:
                  let nqb = bs + 16'i64 + int64((sp + 1) * 32 + int(wHalf) * 16)
                  q64a = hippoLoadU64Aligned(addr dw[nqb])
                  q64b = hippoLoadU64Aligned(addr dw[nqb + 8'i64])
                else:
                  let nbs = bs + 144'i64
                  ha = hippoLoadU64Aligned(addr dw[nbs])
                  hb = hippoLoadU64Aligned(addr dw[nbs + 8'i64])
                  let nqb = nbs + 16'i64 + int64(wHalf * 16'i32)
                  q64a = hippoLoadU64Aligned(addr dw[nqb])
                  q64b = hippoLoadU64Aligned(addr dw[nqb + 8'i64])

          if activeWarp:
            template stepK(kOff: static int) =
              var fragA0 {.noinit.}: HippoWmmaTileFrag
              var fragA1 {.noinit.}: HippoWmmaTileFrag
              when HippoRuntime == "CUDA":
                wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, kOff)
                wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, kOff)
              else:
                wmmaLoadTile16(fragA0, addr sW[aTileBase0 + kOff], Stride64, lane16)
                wmmaLoadTile16(fragA1, addr sW[aTileBase0 + 16 * Stride64 + kOff], Stride64, lane16)
              block:
                var fragB0 {.noinit.}: HippoWmmaTileFrag
                when HippoRuntime == "CUDA":
                  wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, kOff)
                else:
                  wmmaLoadTile16(fragB0, addr sX[bTileBase + kOff], Stride64, lane16)
                c00 = wmmaMmaNative(fragB0, fragA0, c00)
                c10 = wmmaMmaNative(fragB0, fragA1, c10)
              if activeWarp1:
                var fragB1 {.noinit.}: HippoWmmaTileFrag
                when HippoRuntime == "CUDA":
                  wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff + 32, kOff)
                else:
                  wmmaLoadTile16(fragB1, addr sX[bTileBase + 32 * Stride64 + kOff], Stride64, lane16)
                c01 = wmmaMmaNative(fragB1, fragA0, c01)
                c11 = wmmaMmaNative(fragB1, fragA1, c11)
            stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()

      runSp(0); runSp(1); runSp(2); runSp(3)
      kBase = kBase + 256'i32

    when HippoRuntime != "CUDA":
      if activeWarp:
        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c10)
        if activeWarp1:
          wmmaFinalizeAcc(c01); wmmaFinalizeAcc(c11)

    # Opt #102/#180: Coalesced 128-bit Non-Temporal pairOut epilogue reusing dead sW (0-shuffle native CUDA + 32-bit packed BF16 writes).
    block:
      const EpStride = when HippoRuntime == "CUDA": 128 else: 136
      let eTid = cint(threadIdx.x)
      let eWarp = eTid shr 5'i32
      let eLane = eTid and 31'i32
      let eWm = eWarp shr 1'i32
      let eWn = eWarp and 1'i32
      when HippoRuntime == "CUDA":
        if activeWarp:
          let gE = eLane shr 2'i32
          let t2 = (eLane and 3'i32) shl 1'i32
          let cBase0 = eWm * 32'i32 + t2
          let cBase1 = cBase0 + 16'i32
          template stDnNat(v0, v1: HippoWmmaFloat8, tokB: cint) =
            let lt0 = tokB + gE
            let lt1 = lt0 + 8'i32
            if lt0 < pLen:
              let wt = sWeight[lt0]
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v0, 0), wt * hippoWmmaGetF32(v0, 1))
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v0, 4), wt * hippoWmmaGetF32(v0, 5))
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase1)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v1, 0), wt * hippoWmmaGetF32(v1, 1))
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase1 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v1, 4), wt * hippoWmmaGetF32(v1, 5))
            if lt1 < pLen:
              let wt = sWeight[lt1]
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v0, 2), wt * hippoWmmaGetF32(v0, 3))
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v0, 6), wt * hippoWmmaGetF32(v0, 7))
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase1)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v1, 2), wt * hippoWmmaGetF32(v1, 3))
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase1 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v1, 6), wt * hippoWmmaGetF32(v1, 7))
          stDnNat(c00, c10, eWn * 16'i32)
          if activeWarp1:
            stDnNat(c01, c11, eWn * 16'i32 + 32'i32)
      else:
        let eL16 = eLane and 15'i32
        let eLhi = eLane shr 4'i32
        let lr0 = eWm * 32'i32 + eL16
        let lr1 = lr0 + 16'i32
        if activeWarp:
          let tokBase = eWn * 16'i32 + eLhi
          for i in 0 ..< 8:
            let lt = tokBase + cint(i * 2)
            if lt < pLen:
              let wt = sWeight[lt]
              let u0 = cast[uint32](wt * hippoWmmaGetF32(c00, i))
              let u1 = cast[uint32](wt * hippoWmmaGetF32(c10, i))
              sW[int(lt) * EpStride + int(lr0)] = uint16((u0 + 0x7FFF'u32 + ((u0 shr 16'u32) and 1'u32)) shr 16'u32)
              sW[int(lt) * EpStride + int(lr1)] = uint16((u1 + 0x7FFF'u32 + ((u1 shr 16'u32) and 1'u32)) shr 16'u32)
          if activeWarp1:
            let tokBase1 = eWn * 16'i32 + 32'i32 + eLhi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let wt = sWeight[lt]
                let u0 = cast[uint32](wt * hippoWmmaGetF32(c01, i))
                let u1 = cast[uint32](wt * hippoWmmaGetF32(c11, i))
                sW[int(lt) * EpStride + int(lr0)] = uint16((u0 + 0x7FFF'u32 + ((u0 shr 16'u32) and 1'u32)) shr 16'u32)
                sW[int(lt) * EpStride + int(lr1)] = uint16((u1 + 0x7FFF'u32 + ((u1 shr 16'u32) and 1'u32)) shr 16'u32)
      hippoSyncthreads()
      let cOff = (eTid and 15'i32) * 8'i32
      let tOff = eTid shr 4'i32
      var pass = 0'i32
      while pass < 4'i32:
        let lt = pass * 16'i32 + tOff
        if lt < pLen:
          let op = sPair[lt]
          let lo = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff)])[]
          let hi = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff) + 4])[]
          wmmaStore16BNtDev(addr dst[op * outRows + rowBase + cOff], lo, hi)
        pass = pass + 1'i32

  proc moeDownFlat128x64PairQ6KKernel(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                                      weightsData: ptr cfloat,
                                      countsData, offsetsData, tilesData, pairsData: ptr int32,
                                      expertCols, outRows, topK: cint,
                                      downSliceBytes: int64) {.hippoGlobal.} =
    ## Opt #97/#170/#191: 256T 128x64 PipeW+PipeX Q6_K MoE Down with uniform 4B-aligned loads, Swz64 ldmatrix, and 0-shuffle CUDA epilogue.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[128 * Stride64, uint16]
    var sX {.hippoShared16.}: array[WmmaBn64 * Stride64, uint16]
    var sPair {.hippoShared.}: array[WmmaBn64, cint]
    var sWeight {.hippoShared.}: array[WmmaBn64, cfloat]

    let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
    if tp < 0'i32:
      return
    let eidx = tp shr 16'i32
    let pStart = tp and 0xFFFF'i32
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    let pLen = min(WmmaBn64.cint, cnt - pStart)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32

    let rowBase = cint(blockIdx.x) * 128'i32
    let wLr = tid shr 1'i32
    let wHalf = tid and 1'i32
    let gRow = rowBase + wLr
    let rowOk = gRow < outRows
    let xLocalTok = tid shr 3'i32
    let xColOff = (tid and 7'i32) * 8'i32

    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
    let interU16 = cast[ptr UncheckedArray[uint16]](interData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let dst = cast[ptr UncheckedArray[uint16]](pairOut)

    if tid < WmmaBn64.cint:
      if tid < pLen:
        let p = pairs[baseOff + pStart + tid]
        let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
        sPair[tid] = fp
        sWeight[tid] = weights[fp]
      else:
        sPair[tid] = -1'i32
        sWeight[tid] = 0.0'f32
    hippoSyncthreads()

    let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
    let myPair1 = if xLocalTok + 32'i32 < pLen: baseOff + pStart + xLocalTok + 32'i32 else: -1'i32
    let hasHi = pLen > 32'i32
    let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
    let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
    let bRowOff = int(warpN * 16'i32)
    let aRowOff0 = int(warpM * 32'i32)
    when HippoRuntime != "CUDA":
      let bTileBase = bRowOff * Stride64
      let bTileBase1 = (bRowOff + 32) * Stride64
      let aTileBase0 = aRowOff0 * Stride64
      let aTileBase1 = (aRowOff0 + 16) * Stride64
    var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
    var c10 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()

    let nBlocks = expertCols div 256'i32
    let rowStride = int64(nBlocks) * 210'i64
    let rowBaseBytes = int64(gRow) * rowStride
    let swzW = when HippoRuntime == "CUDA": (int(wLr) and 7) shl 3 else: 0
    let oLoA = int(wLr) * Stride64 + ((int(wHalf) * 16) xor swzW)
    let oLoB = int(wLr) * Stride64 + ((int(wHalf) * 16 + 8) xor swzW)
    let oHiA = int(wLr) * Stride64 + ((int(wHalf) * 16 + 32) xor swzW)
    let oHiB = int(wLr) * Stride64 + ((int(wHalf) * 16 + 40) xor swzW)
    let swzX = when HippoRuntime == "CUDA": (int(xLocalTok) and 7) shl 3 else: 0
    let xDstBase = int(xLocalTok) * Stride64 + (int(xColOff) xor swzX)
    let xDstBase1 = int(xLocalTok + 32'i32) * Stride64 + (int(xColOff) xor swzX)
    let ok0 = if myPair >= 0'i32: 1'i32 else: 0'i32
    let ok1 = if hasHi and myPair1 >= 0'i32: 1'i32 else: 0'i32
    var xv0 {.noinit.}: WmmaX16Dev
    var xv1 {.noinit.}: WmmaX16Dev
    wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + xColOff], ok0)
    if hasHi:
      wmmaLoad16BOutDev(addr xv1, addr interU16[myPair1 * expertCols + xColOff], ok1)

    let sh0 = uint32(wHalf * 8'i32)
    let qlOffBase = int64(wHalf * 16'i32)
    var dScaleP = 0.0'f32; var sc64P = 0'u64
    var ql0aP = 0'u64; var ql0bP = 0'u64; var ql1aP = 0'u64; var ql1bP = 0'u64
    var qhaP = 0'u64; var qhbP = 0'u64
    template loadHalfQ6K(bsIn: int64, blkIn, h2In: cint) =
      if rowOk:
        when HippoRuntime == "CUDA":
          if h2In == 0'i32:
            dScaleP = hippoHalfToFloat(cast[ptr uint16](addr dw[bsIn + 208'i64])[])
          let sbOff = bsIn + 192'i64 + int64(h2In * 8'i32)
          let qlOff = bsIn + int64(h2In * 64'i32) + qlOffBase
          let qhOff = bsIn + 128'i64 + int64(h2In * 32'i32) + qlOffBase
          if (blkIn and 1'i32) == 0'i32:
            sc64P = uint64(hippoLoadU32Aligned(addr dw[sbOff])) or
                    (uint64(hippoLoadU32Aligned(addr dw[sbOff + 4'i64])) shl 32'u64)
            template ld16E(base: int64, oA, oB: var uint64) =
              oA = uint64(hippoLoadU32Aligned(addr dw[base])) or
                   (uint64(hippoLoadU32Aligned(addr dw[base + 4'i64])) shl 32'u64)
              oB = uint64(hippoLoadU32Aligned(addr dw[base + 8'i64])) or
                   (uint64(hippoLoadU32Aligned(addr dw[base + 12'i64])) shl 32'u64)
            ld16E(qlOff, ql0aP, ql0bP)
            ld16E(qlOff + 32'i64, ql1aP, ql1bP)
            ld16E(qhOff, qhaP, qhbP)
          else:
            let s0 = hippoLoadU32Aligned(addr dw[sbOff - 2'i64])
            let s1 = hippoLoadU32Aligned(addr dw[sbOff + 2'i64])
            let s2 = hippoLoadU32Aligned(addr dw[sbOff + 6'i64])
            sc64P = uint64((s0 shr 16'u32) or (s1 shl 16'u32)) or
                    (uint64((s1 shr 16'u32) or (s2 shl 16'u32)) shl 32'u64)
            template ld16O(base: int64, oA, oB: var uint64) =
              let w0 = hippoLoadU32Aligned(addr dw[base - 2'i64])
              let w1 = hippoLoadU32Aligned(addr dw[base + 2'i64])
              let w2 = hippoLoadU32Aligned(addr dw[base + 6'i64])
              let w3 = hippoLoadU32Aligned(addr dw[base + 10'i64])
              let w4 = hippoLoadU32Aligned(addr dw[base + 14'i64])
              oA = uint64((w0 shr 16'u32) or (w1 shl 16'u32)) or
                   (uint64((w1 shr 16'u32) or (w2 shl 16'u32)) shl 32'u64)
              oB = uint64((w2 shr 16'u32) or (w3 shl 16'u32)) or
                   (uint64((w3 shr 16'u32) or (w4 shl 16'u32)) shl 32'u64)
            ld16O(qlOff, ql0aP, ql0bP)
            ld16O(qlOff + 32'i64, ql1aP, ql1bP)
            ld16O(qhOff, qhaP, qhbP)
        else:
          discard blkIn
          if h2In == 0'i32:
            dScaleP = hippoHalfToFloat(uint16(dw[bsIn + 208'i64]) or (uint16(dw[bsIn + 209'i64]) shl 8'u16))
          when declared(hippoLoadU64):
            sc64P = hippoLoadU64(addr dw[bsIn + 192'i64 + int64(h2In * 8'i32)])
            let qlOff = bsIn + int64(h2In * 64'i32) + qlOffBase
            let qhOff = bsIn + 128'i64 + int64(h2In * 32'i32) + qlOffBase
            ql0aP = hippoLoadU64(addr dw[qlOff]);        ql0bP = hippoLoadU64(addr dw[qlOff + 8'i64])
            ql1aP = hippoLoadU64(addr dw[qlOff + 32'i64]); ql1bP = hippoLoadU64(addr dw[qlOff + 40'i64])
            qhaP = hippoLoadU64(addr dw[qhOff]);         qhbP = hippoLoadU64(addr dw[qhOff + 8'i64])
          else:
            let sbOff = bsIn + 192'i64 + int64(h2In * 8'i32)
            sc64P = uint64(hippoLoadU32(addr dw[sbOff])) or (uint64(hippoLoadU32(addr dw[sbOff + 4'i64])) shl 32'u64)
            let qlOff = bsIn + int64(h2In * 64'i32) + qlOffBase
            let qhOff = bsIn + 128'i64 + int64(h2In * 32'i32) + qlOffBase
            ql0aP = uint64(hippoLoadU32(addr dw[qlOff])) or (uint64(hippoLoadU32(addr dw[qlOff + 4'i64])) shl 32'u64)
            ql0bP = uint64(hippoLoadU32(addr dw[qlOff + 8'i64])) or (uint64(hippoLoadU32(addr dw[qlOff + 12'i64])) shl 32'u64)
            ql1aP = uint64(hippoLoadU32(addr dw[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr dw[qlOff + 36'i64])) shl 32'u64)
            ql1bP = uint64(hippoLoadU32(addr dw[qlOff + 40'i64])) or (uint64(hippoLoadU32(addr dw[qlOff + 44'i64])) shl 32'u64)
            qhaP = uint64(hippoLoadU32(addr dw[qhOff])) or (uint64(hippoLoadU32(addr dw[qhOff + 4'i64])) shl 32'u64)
            qhbP = uint64(hippoLoadU32(addr dw[qhOff + 8'i64])) or (uint64(hippoLoadU32(addr dw[qhOff + 12'i64])) shl 32'u64)
    loadHalfQ6K(rowBaseBytes, 0'i32, 0'i32)

    var kBase = 0'i32
    while kBase < expertCols:
      var sc0 = 0.0'f32; var sc1 = 0.0'f32; var sc2 = 0.0'f32; var sc3 = 0.0'f32
      let ql0a = ql0aP; let ql0b = ql0bP; let ql1a = ql1aP; let ql1b = ql1bP
      let qha = qhaP; let qhb = qhbP
      if rowOk:
        sc0 = dScaleP * cfloat(cast[int8](uint8((sc64P shr sh0) and 0xFF'u64)))
        sc1 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 16'u32)) and 0xFF'u64)))
        sc2 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 32'u32)) and 0xFF'u64)))
        sc3 = dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + 48'u32)) and 0xFF'u64)))

      template runSub(hiNib: static int, sA, sB: cfloat, kOffIn: cint) =
        block:
          if rowOk:
            const qlShift = uint32(hiNib * 4)
            const qhShift0 = uint32(hiNib * 4)
            const qhShift1 = uint32(hiNib * 4 + 2)
            let sAH2 = wmmaPackSameHalf2Dev(sA)
            let sBH2 = wmmaPackSameHalf2Dev(sB)
            template unpack4(qlw0, qlw1, qhw: uint32, dstLo, dstHi: int) =
              cast[ptr uint64](addr sW[dstLo])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlShift, qhShift0, sAH2)
              cast[ptr uint64](addr sW[dstHi])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlShift, qhShift1, sBH2)
            unpack4(uint32(ql0a and 0xFFFFFFFF'u64), uint32(ql1a and 0xFFFFFFFF'u64), uint32(qha and 0xFFFFFFFF'u64), oLoA, oHiA)
            unpack4(uint32(ql0a shr 32'u64), uint32(ql1a shr 32'u64), uint32(qha shr 32'u64), oLoA + 4, oHiA + 4)
            unpack4(uint32(ql0b and 0xFFFFFFFF'u64), uint32(ql1b and 0xFFFFFFFF'u64), uint32(qhb and 0xFFFFFFFF'u64), oLoB, oHiB)
            unpack4(uint32(ql0b shr 32'u64), uint32(ql1b shr 32'u64), uint32(qhb shr 32'u64), oLoB + 4, oHiB + 4)
          else:
            cast[ptr uint64](addr sW[oLoA])[] = 0'u64; cast[ptr uint64](addr sW[oLoA + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oLoB])[] = 0'u64; cast[ptr uint64](addr sW[oLoB + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oHiA])[] = 0'u64; cast[ptr uint64](addr sW[oHiA + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oHiB])[] = 0'u64; cast[ptr uint64](addr sW[oHiB + 4])[] = 0'u64

          wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
          if hasHi:
            wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
          hippoSyncthreads()

          let nextK = kOffIn + 64'i32
          if nextK < expertCols:
            wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + nextK + xColOff], ok0)
            if hasHi:
              wmmaLoad16BOutDev(addr xv1, addr interU16[myPair1 * expertCols + nextK + xColOff], ok1)
            when hiNib == 1:
              let nBlk = nextK shr 8'i32
              loadHalfQ6K(rowBaseBytes + int64(nBlk) * 210'i64, nBlk, (nextK shr 7'i32) and 1'i32)

          if activeWarp:
            template stepK(ko: static int) =
              var fragA0 {.noinit.}: HippoWmmaTileFrag
              var fragA1 {.noinit.}: HippoWmmaTileFrag
              when HippoRuntime == "CUDA":
                wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, ko)
              else:
                wmmaLoadTile16(fragA0, addr sW[aTileBase0 + ko], Stride64, lane16)
                wmmaLoadTile16(fragA1, addr sW[aTileBase1 + ko], Stride64, lane16)
              block:
                var fragB0 {.noinit.}: HippoWmmaTileFrag
                when HippoRuntime == "CUDA":
                  wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, ko)
                else:
                  wmmaLoadTile16(fragB0, addr sX[bTileBase + ko], Stride64, lane16)
                c00 = wmmaMmaNative(fragB0, fragA0, c00)
                c10 = wmmaMmaNative(fragB0, fragA1, c10)
              if activeWarp1:
                var fragB1 {.noinit.}: HippoWmmaTileFrag
                when HippoRuntime == "CUDA":
                  wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff + 32, ko)
                else:
                  wmmaLoadTile16(fragB1, addr sX[bTileBase1 + ko], Stride64, lane16)
                c01 = wmmaMmaNative(fragB1, fragA0, c01)
                c11 = wmmaMmaNative(fragB1, fragA1, c11)
            stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()

      runSub(0, sc0, sc1, kBase)
      runSub(1, sc2, sc3, kBase + 64'i32)
      kBase = kBase + 128'i32

    when HippoRuntime != "CUDA":
      if activeWarp:
        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c10)
        if activeWarp1:
          wmmaFinalizeAcc(c01); wmmaFinalizeAcc(c11)

    # Opt #102/#191: Coalesced 128-bit Non-Temporal pairOut epilogue reusing dead sW (0-shuffle native CUDA + 32-bit packed writes).
    block:
      const EpStride = when HippoRuntime == "CUDA": 128 else: 136
      let eTid = cint(threadIdx.x)
      let eWarp = eTid shr 5'i32
      let eLane = eTid and 31'i32
      let eWm = eWarp shr 1'i32
      let eWn = eWarp and 1'i32
      when HippoRuntime == "CUDA":
        if activeWarp:
          let gE = eLane shr 2'i32
          let t2 = (eLane and 3'i32) shl 1'i32
          let cBase0 = eWm * 32'i32 + t2
          let cBase1 = cBase0 + 16'i32
          let lt0 = eWn * 16'i32 + gE
          let lt1 = lt0 + 8'i32
          if lt0 < pLen:
            let wt = sWeight[lt0]
            cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c00, 0), wt * hippoWmmaGetF32(c00, 1))
            cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0 + 8'i32)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c00, 4), wt * hippoWmmaGetF32(c00, 5))
            cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase1)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c10, 0), wt * hippoWmmaGetF32(c10, 1))
            cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase1 + 8'i32)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c10, 4), wt * hippoWmmaGetF32(c10, 5))
          if lt1 < pLen:
            let wt = sWeight[lt1]
            cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c00, 2), wt * hippoWmmaGetF32(c00, 3))
            cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0 + 8'i32)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c00, 6), wt * hippoWmmaGetF32(c00, 7))
            cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase1)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c10, 2), wt * hippoWmmaGetF32(c10, 3))
            cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase1 + 8'i32)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c10, 6), wt * hippoWmmaGetF32(c10, 7))
          if activeWarp1:
            let lt2 = lt0 + 32'i32
            let lt3 = lt1 + 32'i32
            if lt2 < pLen:
              let wt = sWeight[lt2]
              cast[ptr uint32](addr sW[int(lt2) * EpStride + int(cBase0)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c01, 0), wt * hippoWmmaGetF32(c01, 1))
              cast[ptr uint32](addr sW[int(lt2) * EpStride + int(cBase0 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c01, 4), wt * hippoWmmaGetF32(c01, 5))
              cast[ptr uint32](addr sW[int(lt2) * EpStride + int(cBase1)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c11, 0), wt * hippoWmmaGetF32(c11, 1))
              cast[ptr uint32](addr sW[int(lt2) * EpStride + int(cBase1 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c11, 4), wt * hippoWmmaGetF32(c11, 5))
            if lt3 < pLen:
              let wt = sWeight[lt3]
              cast[ptr uint32](addr sW[int(lt3) * EpStride + int(cBase0)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c01, 2), wt * hippoWmmaGetF32(c01, 3))
              cast[ptr uint32](addr sW[int(lt3) * EpStride + int(cBase0 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c01, 6), wt * hippoWmmaGetF32(c01, 7))
              cast[ptr uint32](addr sW[int(lt3) * EpStride + int(cBase1)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c11, 2), wt * hippoWmmaGetF32(c11, 3))
              cast[ptr uint32](addr sW[int(lt3) * EpStride + int(cBase1 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c11, 6), wt * hippoWmmaGetF32(c11, 7))
      else:
        let eL16 = eLane and 15'i32
        let eLhi = eLane shr 4'i32
        let lr0 = eWm * 32'i32 + eL16
        let lr1 = lr0 + 16'i32
        if activeWarp:
          let tokBase = eWn * 16'i32 + eLhi
          for i in 0 ..< 8:
            let lt = tokBase + cint(i * 2)
            if lt < pLen:
              let wt = sWeight[lt]
              let u0 = cast[uint32](wt * hippoWmmaGetF32(c00, i))
              let u1 = cast[uint32](wt * hippoWmmaGetF32(c10, i))
              sW[int(lt) * EpStride + int(lr0)] = uint16((u0 + 0x7FFF'u32 + ((u0 shr 16'u32) and 1'u32)) shr 16'u32)
              sW[int(lt) * EpStride + int(lr1)] = uint16((u1 + 0x7FFF'u32 + ((u1 shr 16'u32) and 1'u32)) shr 16'u32)
          if activeWarp1:
            let tokBase1 = eWn * 16'i32 + 32'i32 + eLhi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let wt = sWeight[lt]
                let u0 = cast[uint32](wt * hippoWmmaGetF32(c01, i))
                let u1 = cast[uint32](wt * hippoWmmaGetF32(c11, i))
                sW[int(lt) * EpStride + int(lr0)] = uint16((u0 + 0x7FFF'u32 + ((u0 shr 16'u32) and 1'u32)) shr 16'u32)
                sW[int(lt) * EpStride + int(lr1)] = uint16((u1 + 0x7FFF'u32 + ((u1 shr 16'u32) and 1'u32)) shr 16'u32)
      hippoSyncthreads()
      let cOff = (eTid and 15'i32) * 8'i32
      let tOff = eTid shr 4'i32
      var pass = 0'i32
      while pass < 4'i32:
        let lt = pass * 16'i32 + tOff
        if lt < pLen:
          let op = sPair[lt]
          let lo = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff)])[]
          let hi = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff) + 4])[]
          wmmaStore16BNtDev(addr dst[op * outRows + rowBase + cOff], lo, hi)
        pass = pass + 1'i32

  proc moeDownFlat128x32PairQ4KKernel(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                                      weightsData: ptr cfloat,
                                      countsData, offsetsData, tilesData, pairsData: ptr int32,
                                      expertCols, outRows, topK: cint,
                                      downSliceBytes: int64)
      {.exportc, codegenDecl: (when HippoRuntime == "CUDA": "__global__ __launch_bounds__(256, 3) $# $#$#" else: "__global__ $# $#$#").} =
    ## Opt #176/#180: 256T Flat-tile 128x32 (Swz64 0-bank-conflict ldmatrix + 0-shuffle native CUDA epilogue) non-atomic MoE Down Q4_K.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[128 * Stride64, uint16]
    var sX {.hippoShared16.}: array[WmmaBn32 * Stride64, uint16]
    var sPair {.hippoShared.}: array[WmmaBn32, cint]
    var sWeight {.hippoShared.}: array[WmmaBn32, cfloat]

    let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
    if tp < 0'i32:
      return
    let eidx = tp shr 16'i32
    let pStart = tp and 0xFFFF'i32
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    let pLen = min(WmmaBn32.cint, cnt - pStart)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32

    let rowBase = cint(blockIdx.x) * 128'i32
    let wLr = tid shr 1'i32
    let wHalf = tid and 1'i32
    let gRow = rowBase + wLr
    let xLocalTok = tid shr 3'i32
    let xColOff = (tid and 7'i32) * 8'i32

    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
    let interU16 = cast[ptr UncheckedArray[uint16]](interData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let dst = cast[ptr UncheckedArray[uint16]](pairOut)

    if tid < WmmaBn32.cint:
      if tid < pLen:
        let p = pairs[baseOff + pStart + tid]
        let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
        sPair[tid] = fp
        sWeight[tid] = weights[fp]
      else:
        sPair[tid] = -1'i32
        sWeight[tid] = 0.0'f32
    hippoSyncthreads()

    let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
    when HippoRuntime == "CUDA":
      let hasHi16 = pLen > 16'i32
      let aRowOff0 = int(warpId * 16'i32)
      var c00 = hippoWmmaZeroF32()
      var c01 = hippoWmmaZeroF32()
    else:
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      let bRowOff = int(warpN * 16'i32)
      let aRowOff0 = int(warpM * 32'i32)
      let bTileBase = bRowOff * Stride64
      let aTileBase0 = aRowOff0 * Stride64
      let aTileBase1 = (aRowOff0 + 16) * Stride64
      var c00 = hippoWmmaZeroF32()
      var c10 = hippoWmmaZeroF32()

    let nBlocks = expertCols div 256'i32
    let rowBaseBytes = int64(gRow) * int64(nBlocks) * 144'i64
    let rowOk = gRow < outRows
    let oLoA = when HippoRuntime == "CUDA":
                 wLr * Stride64.cint + ((wHalf * 16'i32) xor ((wLr and 7'i32) shl 3'i32))
               else:
                 wLr * Stride64.cint + wHalf * 16'i32
    let swzX = when HippoRuntime == "CUDA": (xLocalTok and 7'i32) shl 3'i32 else: 0'i32
    let xDstBase = cint(xLocalTok) * Stride64.cint + (xColOff xor swzX)
    let ok0 = if myPair >= 0'i32: 1'i32 else: 0'i32
    var xv0 {.noinit.}: WmmaX16Dev
    wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + xColOff], ok0)

    var ha = 0'u64; var hb = 0'u64; var q64a = 0'u64; var q64b = 0'u64
    when declared(hippoLoadU64):
      if rowOk:
        ha = hippoLoadU64Aligned(addr dw[rowBaseBytes])
        hb = hippoLoadU64Aligned(addr dw[rowBaseBytes + 8'i64])
        let qb0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
        q64a = hippoLoadU64Aligned(addr dw[qb0])
        q64b = hippoLoadU64Aligned(addr dw[qb0 + 8'i64])

    var kBase = 0'i32
    while kBase < expertCols:
      let blk = kBase shr 8'i32
      let bs = rowBaseBytes + int64(blk) * 144'i64
      var h0 = 0'u32; var h1 = 0'u32; var h2 = 0'u32; var h3 = 0'u32
      when declared(hippoLoadU64):
        h0 = uint32(ha and 0xFFFFFFFF'u64); h1 = uint32(ha shr 32'u64)
        h2 = uint32(hb and 0xFFFFFFFF'u64); h3 = uint32(hb shr 32'u64)
      else:
        if rowOk:
          h0 = hippoLoadU32Aligned(addr dw[bs]); h1 = hippoLoadU32Aligned(addr dw[bs + 4'i64])
          h2 = hippoLoadU32Aligned(addr dw[bs + 8'i64]); h3 = hippoLoadU32Aligned(addr dw[bs + 12'i64])
      let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
      let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

      template runSp32(sp: static int) =
        block:
          let oLoB = when HippoRuntime == "CUDA": oLoA xor 8'i32 else: oLoA + 8'i32
          let oHiA = when HippoRuntime == "CUDA": oLoA xor 32'i32 else: oLoA + 32'i32
          let oHiB = when HippoRuntime == "CUDA": oLoA xor 40'i32 else: oLoA + 40'i32
          if rowOk:
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
            let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
            let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
            let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
            let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
            template u4(q4w: uint32, dstLo, dstHi: int) =
              wmmaUnpackQ4LoHi4U64Dev(q4w, ds0H2, md0H2, ds1H2, md1H2,
                                      cast[ptr uint64](addr sW[dstLo]),
                                      cast[ptr uint64](addr sW[dstHi]))
            when declared(hippoLoadU64):
              u4(uint32(q64a and 0xFFFFFFFF'u64), oLoA, oHiA)
              u4(uint32(q64a shr 32'u64), oLoA + 4, oHiA + 4)
              u4(uint32(q64b and 0xFFFFFFFF'u64), oLoB, oHiB)
              u4(uint32(q64b shr 32'u64), oLoB + 4, oHiB + 4)
            else:
              let qb = bs + 16'i64 + int64(sp * 32 + int(wHalf) * 16)
              u4(hippoLoadU32Aligned(addr dw[qb]), oLoA, oHiA)
              u4(hippoLoadU32Aligned(addr dw[qb + 4'i64]), oLoA + 4, oHiA + 4)
              u4(hippoLoadU32Aligned(addr dw[qb + 8'i64]), oLoB, oHiB)
              u4(hippoLoadU32Aligned(addr dw[qb + 12'i64]), oLoB + 4, oHiB + 4)
          else:
            cast[ptr uint64](addr sW[oLoA])[] = 0'u64; cast[ptr uint64](addr sW[oLoA + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oLoB])[] = 0'u64; cast[ptr uint64](addr sW[oLoB + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oHiA])[] = 0'u64; cast[ptr uint64](addr sW[oHiA + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oHiB])[] = 0'u64; cast[ptr uint64](addr sW[oHiB + 4])[] = 0'u64

          wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
          hippoSyncthreads()

          let nxtCol = kBase + cint((sp + 1) * 64)
          if nxtCol < expertCols:
            wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + nxtCol + xColOff], ok0)
            when declared(hippoLoadU64):
              if rowOk:
                when sp < 3:
                  let nqb = bs + 16'i64 + int64((sp + 1) * 32 + int(wHalf) * 16)
                  q64a = hippoLoadU64Aligned(addr dw[nqb])
                  q64b = hippoLoadU64Aligned(addr dw[nqb + 8'i64])
                else:
                  let nbs = bs + 144'i64
                  ha = hippoLoadU64Aligned(addr dw[nbs])
                  hb = hippoLoadU64Aligned(addr dw[nbs + 8'i64])
                  let nqb = nbs + 16'i64 + int64(wHalf * 16'i32)
                  q64a = hippoLoadU64Aligned(addr dw[nqb])
                  q64b = hippoLoadU64Aligned(addr dw[nqb + 8'i64])

          when HippoRuntime == "CUDA":
            if hasHi16:
              template stepK2(kOff: static int) =
                var fragA0 {.noinit.}: HippoWmmaTileFrag
                var fragB0 {.noinit.}: HippoWmmaTileFrag
                var fragB1 {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, kOff)
                wmmaLoadTile16Swz64(fragB0, addr sX[0], 0, kOff)
                c00 = wmmaMmaNative(fragB0, fragA0, c00)
                wmmaLoadTile16Swz64(fragB1, addr sX[0], 16, kOff)
                c01 = wmmaMmaNative(fragB1, fragA0, c01)
              stepK2(0); stepK2(16); stepK2(32); stepK2(48)
            else:
              template stepK1(kOff: static int) =
                var fragA0 {.noinit.}: HippoWmmaTileFrag
                var fragB0 {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, kOff)
                wmmaLoadTile16Swz64(fragB0, addr sX[0], 0, kOff)
                c00 = wmmaMmaNative(fragB0, fragA0, c00)
              stepK1(0); stepK1(16); stepK1(32); stepK1(48)
          else:
            if activeWarp:
              template stepK(kOff: static int) =
                var fragA0 {.noinit.}: HippoWmmaTileFrag
                var fragA1 {.noinit.}: HippoWmmaTileFrag
                var fragB0 {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragA0, addr sW[aTileBase0 + kOff], Stride64, lane16)
                wmmaLoadTile16(fragA1, addr sW[aTileBase1 + kOff], Stride64, lane16)
                wmmaLoadTile16(fragB0, addr sX[bTileBase + kOff], Stride64, lane16)
                c00 = wmmaMmaNative(fragB0, fragA0, c00)
                c10 = wmmaMmaNative(fragB0, fragA1, c10)
              stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()

      runSp32(0); runSp32(1); runSp32(2); runSp32(3)
      kBase = kBase + 256'i32

    when HippoRuntime != "CUDA":
      if activeWarp:
        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c10)

    block:
      const EpStride = when HippoRuntime == "CUDA": 128 else: 136
      let eTid = cint(threadIdx.x)
      let eWarp = eTid shr 5'i32
      let eLane = eTid and 31'i32
      when HippoRuntime == "CUDA":
        let gE = eLane shr 2'i32
        let t2 = (eLane and 3'i32) shl 1'i32
        let cBase0 = eWarp * 16'i32 + t2
        template stDn8M1N(v: HippoWmmaFloat8, tokB: cint) =
          let lt0 = tokB + gE
          let lt1 = lt0 + 8'i32
          if lt0 < pLen:
            let wt = sWeight[lt0]
            cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 0), wt * hippoWmmaGetF32(v, 1))
            cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0 + 8'i32)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 4), wt * hippoWmmaGetF32(v, 5))
          if lt1 < pLen:
            let wt = sWeight[lt1]
            cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 2), wt * hippoWmmaGetF32(v, 3))
            cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0 + 8'i32)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 6), wt * hippoWmmaGetF32(v, 7))
        stDn8M1N(c00, 0'i32)
        if hasHi16:
          stDn8M1N(c01, 16'i32)
      else:
        let eWm = eWarp shr 1'i32
        let eWn = eWarp and 1'i32
        let eL16 = eLane and 15'i32
        let eLhi = eLane shr 4'i32
        let lr0 = eWm * 32'i32 + eL16
        let lr1 = lr0 + 16'i32
        if activeWarp:
          let tokBase = eWn * 16'i32 + eLhi
          for i in 0 ..< 8:
            let lt = tokBase + cint(i * 2)
            if lt < pLen:
              let wt = sWeight[lt]
              let u0 = cast[uint32](wt * hippoWmmaGetF32(c00, i))
              let u1 = cast[uint32](wt * hippoWmmaGetF32(c10, i))
              sW[int(lt) * EpStride + int(lr0)] = uint16((u0 + 0x7FFF'u32 + ((u0 shr 16'u32) and 1'u32)) shr 16'u32)
              sW[int(lt) * EpStride + int(lr1)] = uint16((u1 + 0x7FFF'u32 + ((u1 shr 16'u32) and 1'u32)) shr 16'u32)
      hippoSyncthreads()
      let cOff = (eTid and 15'i32) * 8'i32
      let tOff = eTid shr 4'i32
      var pass = 0'i32
      while pass < 2'i32:
        let lt = pass * 16'i32 + tOff
        if lt < pLen:
          let op = sPair[lt]
          let lo = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff)])[]
          let hi = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff) + 4])[]
          wmmaStore16BNtDev(addr dst[op * outRows + rowBase + cOff], lo, hi)
        pass = pass + 1'i32

  proc moeDownFlat128x32PairQ6KKernel(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                                      weightsData: ptr cfloat,
                                      countsData, offsetsData, tilesData, pairsData: ptr int32,
                                      expertCols, outRows, topK: cint,
                                      downSliceBytes: int64)
      {.exportc, codegenDecl: (when HippoRuntime == "CUDA": "__global__ __launch_bounds__(256, 3) $# $#$#" else: "__global__ $# $#$#").} =
    ## Opt #176/#191: 256T Flat-tile 128x32 PipeW+PipeX Q6_K MoE Down with uniform 4B-aligned loads, Swz64 ldmatrix, and 0-shuffle CUDA epilogue.
    const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
    var sW {.hippoShared16.}: array[128 * Stride64, uint16]
    var sX {.hippoShared16.}: array[WmmaBn32 * Stride64, uint16]
    var sPair {.hippoShared.}: array[WmmaBn32, cint]
    var sWeight {.hippoShared.}: array[WmmaBn32, cfloat]

    let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
    if tp < 0'i32:
      return
    let eidx = tp shr 16'i32
    let pStart = tp and 0xFFFF'i32
    let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
    let pLen = min(WmmaBn32.cint, cnt - pStart)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32

    let rowBase = cint(blockIdx.x) * 128'i32
    let wLr = tid shr 1'i32
    let wHalf = tid and 1'i32
    let gRow = rowBase + wLr
    let rowOk = gRow < outRows
    let xLocalTok = tid shr 3'i32
    let xColOff = (tid and 7'i32) * 8'i32

    let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
    let pairs = cast[ptr UncheckedArray[int32]](pairsData)
    let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
    let interU16 = cast[ptr UncheckedArray[uint16]](interData)
    let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
    let dst = cast[ptr UncheckedArray[uint16]](pairOut)

    if tid < WmmaBn32.cint:
      if tid < pLen:
        let p = pairs[baseOff + pStart + tid]
        let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
        sPair[tid] = fp
        sWeight[tid] = weights[fp]
      else:
        sPair[tid] = -1'i32
        sWeight[tid] = 0.0'f32
    hippoSyncthreads()

    let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
    when HippoRuntime == "CUDA":
      let hasHi16 = pLen > 16'i32
      let aRowOff0 = int(warpId * 16'i32)
      var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
    else:
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      let bRowOff = int(warpN * 16'i32)
      let aRowOff0 = int(warpM * 32'i32)
      let bTileBase = bRowOff * Stride64
      let aTileBase0 = aRowOff0 * Stride64
      let aTileBase1 = (aRowOff0 + 16) * Stride64
      var c00 = hippoWmmaZeroF32(); var c10 = hippoWmmaZeroF32()

    let nBlocks = expertCols div 256'i32
    let rowStride = int64(nBlocks) * 210'i64
    let rowBaseBytes = int64(gRow) * rowStride
    let swzW = when HippoRuntime == "CUDA": (int(wLr) and 7) shl 3 else: 0
    let oLoA = int(wLr) * Stride64 + ((int(wHalf) * 16) xor swzW)
    let swzX = when HippoRuntime == "CUDA": (int(xLocalTok) and 7) shl 3 else: 0
    let xDstBase = int(xLocalTok) * Stride64 + (int(xColOff) xor swzX)
    let ok0 = if myPair >= 0'i32: 1'i32 else: 0'i32
    var xv0 {.noinit.}: WmmaX16Dev
    wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + xColOff], ok0)

    let sh0 = uint32(wHalf * 8'i32)
    let qlOffBase = int64(wHalf * 16'i32)
    var dScaleP = 0.0'f32; var sc64P = 0'u64
    var ql0aP = 0'u64; var ql0bP = 0'u64; var ql1aP = 0'u64; var ql1bP = 0'u64
    var qhaP = 0'u64; var qhbP = 0'u64
    template loadHalfQ6K32(bsIn: int64, blkIn, h2In: cint) =
      if rowOk:
        when HippoRuntime == "CUDA":
          if h2In == 0'i32:
            dScaleP = hippoHalfToFloat(cast[ptr uint16](addr dw[bsIn + 208'i64])[])
          let sbOff = bsIn + 192'i64 + int64(h2In * 8'i32)
          let qlOff = bsIn + int64(h2In * 64'i32) + qlOffBase
          let qhOff = bsIn + 128'i64 + int64(h2In * 32'i32) + qlOffBase
          if (blkIn and 1'i32) == 0'i32:
            sc64P = uint64(hippoLoadU32Aligned(addr dw[sbOff])) or
                    (uint64(hippoLoadU32Aligned(addr dw[sbOff + 4'i64])) shl 32'u64)
            template ld16E(base: int64, oA, oB: var uint64) =
              oA = uint64(hippoLoadU32Aligned(addr dw[base])) or
                   (uint64(hippoLoadU32Aligned(addr dw[base + 4'i64])) shl 32'u64)
              oB = uint64(hippoLoadU32Aligned(addr dw[base + 8'i64])) or
                   (uint64(hippoLoadU32Aligned(addr dw[base + 12'i64])) shl 32'u64)
            ld16E(qlOff, ql0aP, ql0bP)
            ld16E(qlOff + 32'i64, ql1aP, ql1bP)
            ld16E(qhOff, qhaP, qhbP)
          else:
            let s0 = hippoLoadU32Aligned(addr dw[sbOff - 2'i64])
            let s1 = hippoLoadU32Aligned(addr dw[sbOff + 2'i64])
            let s2 = hippoLoadU32Aligned(addr dw[sbOff + 6'i64])
            sc64P = uint64((s0 shr 16'u32) or (s1 shl 16'u32)) or
                    (uint64((s1 shr 16'u32) or (s2 shl 16'u32)) shl 32'u64)
            template ld16O(base: int64, oA, oB: var uint64) =
              let w0 = hippoLoadU32Aligned(addr dw[base - 2'i64])
              let w1 = hippoLoadU32Aligned(addr dw[base + 2'i64])
              let w2 = hippoLoadU32Aligned(addr dw[base + 6'i64])
              let w3 = hippoLoadU32Aligned(addr dw[base + 10'i64])
              let w4 = hippoLoadU32Aligned(addr dw[base + 14'i64])
              oA = uint64((w0 shr 16'u32) or (w1 shl 16'u32)) or
                   (uint64((w1 shr 16'u32) or (w2 shl 16'u32)) shl 32'u64)
              oB = uint64((w2 shr 16'u32) or (w3 shl 16'u32)) or
                   (uint64((w3 shr 16'u32) or (w4 shl 16'u32)) shl 32'u64)
            ld16O(qlOff, ql0aP, ql0bP)
            ld16O(qlOff + 32'i64, ql1aP, ql1bP)
            ld16O(qhOff, qhaP, qhbP)
        else:
          discard blkIn
          if h2In == 0'i32:
            dScaleP = hippoHalfToFloat(uint16(dw[bsIn + 208'i64]) or (uint16(dw[bsIn + 209'i64]) shl 8'u16))
          when declared(hippoLoadU64):
            sc64P = hippoLoadU64(addr dw[bsIn + 192'i64 + int64(h2In * 8'i32)])
            let qlOff = bsIn + int64(h2In * 64'i32) + qlOffBase
            let qhOff = bsIn + 128'i64 + int64(h2In * 32'i32) + qlOffBase
            ql0aP = hippoLoadU64(addr dw[qlOff]);        ql0bP = hippoLoadU64(addr dw[qlOff + 8'i64])
            ql1aP = hippoLoadU64(addr dw[qlOff + 32'i64]); ql1bP = hippoLoadU64(addr dw[qlOff + 40'i64])
            qhaP = hippoLoadU64(addr dw[qhOff]);         qhbP = hippoLoadU64(addr dw[qhOff + 8'i64])
          else:
            let sbOff = bsIn + 192'i64 + int64(h2In * 8'i32)
            sc64P = uint64(hippoLoadU32(addr dw[sbOff])) or (uint64(hippoLoadU32(addr dw[sbOff + 4'i64])) shl 32'u64)
            let qlOff = bsIn + int64(h2In * 64'i32) + qlOffBase
            let qhOff = bsIn + 128'i64 + int64(h2In * 32'i32) + qlOffBase
            ql0aP = uint64(hippoLoadU32(addr dw[qlOff])) or (uint64(hippoLoadU32(addr dw[qlOff + 4'i64])) shl 32'u64)
            ql0bP = uint64(hippoLoadU32(addr dw[qlOff + 8'i64])) or (uint64(hippoLoadU32(addr dw[qlOff + 12'i64])) shl 32'u64)
            ql1aP = uint64(hippoLoadU32(addr dw[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr dw[qlOff + 36'i64])) shl 32'u64)
            ql1bP = uint64(hippoLoadU32(addr dw[qlOff + 40'i64])) or (uint64(hippoLoadU32(addr dw[qlOff + 44'i64])) shl 32'u64)
            qhaP = uint64(hippoLoadU32(addr dw[qhOff])) or (uint64(hippoLoadU32(addr dw[qhOff + 4'i64])) shl 32'u64)
            qhbP = uint64(hippoLoadU32(addr dw[qhOff + 8'i64])) or (uint64(hippoLoadU32(addr dw[qhOff + 12'i64])) shl 32'u64)
    loadHalfQ6K32(rowBaseBytes, 0'i32, 0'i32)

    var kBase = 0'i32
    while kBase < expertCols:
      template runSub32(hiNib: static int, scOffA, scOffB: static uint32, kOffIn: cint) =
        block:
          let oLoB = when HippoRuntime == "CUDA": oLoA xor 8 else: oLoA + 8
          let oHiA = when HippoRuntime == "CUDA": oLoA xor 32 else: oLoA + 32
          let oHiB = when HippoRuntime == "CUDA": oLoA xor 40 else: oLoA + 40
          if rowOk:
            const qlShift = uint32(hiNib * 4)
            const qhShift0 = uint32(hiNib * 4)
            const qhShift1 = uint32(hiNib * 4 + 2)
            let sAH2 = wmmaPackSameHalf2Dev(dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + scOffA)) and 0xFF'u64))))
            let sBH2 = wmmaPackSameHalf2Dev(dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + scOffB)) and 0xFF'u64))))
            template unpack4(qlw0, qlw1, qhw: uint32, dstLo, dstHi: int) =
              cast[ptr uint64](addr sW[dstLo])[] = wmmaUnpackQ6Half4U64Dev(qlw0, qhw, qlShift, qhShift0, sAH2)
              cast[ptr uint64](addr sW[dstHi])[] = wmmaUnpackQ6Half4U64Dev(qlw1, qhw, qlShift, qhShift1, sBH2)
            unpack4(uint32(ql0aP and 0xFFFFFFFF'u64), uint32(ql1aP and 0xFFFFFFFF'u64), uint32(qhaP and 0xFFFFFFFF'u64), oLoA, oHiA)
            unpack4(uint32(ql0aP shr 32'u64), uint32(ql1aP shr 32'u64), uint32(qhaP shr 32'u64), oLoA + 4, oHiA + 4)
            unpack4(uint32(ql0bP and 0xFFFFFFFF'u64), uint32(ql1bP and 0xFFFFFFFF'u64), uint32(qhbP and 0xFFFFFFFF'u64), oLoB, oHiB)
            unpack4(uint32(ql0bP shr 32'u64), uint32(ql1bP shr 32'u64), uint32(qhbP shr 32'u64), oLoB + 4, oHiB + 4)
          else:
            cast[ptr uint64](addr sW[oLoA])[] = 0'u64; cast[ptr uint64](addr sW[oLoA + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oLoB])[] = 0'u64; cast[ptr uint64](addr sW[oLoB + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oHiA])[] = 0'u64; cast[ptr uint64](addr sW[oHiA + 4])[] = 0'u64
            cast[ptr uint64](addr sW[oHiB])[] = 0'u64; cast[ptr uint64](addr sW[oHiB + 4])[] = 0'u64

          wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
          hippoSyncthreads()

          let nextK = kOffIn + 64'i32
          if nextK < expertCols:
            wmmaLoad16BOutDev(addr xv0, addr interU16[myPair * expertCols + nextK + xColOff], ok0)
            when hiNib == 1:
              let nBlk = nextK shr 8'i32
              loadHalfQ6K32(rowBaseBytes + int64(nBlk) * 210'i64, nBlk, (nextK shr 7'i32) and 1'i32)

          when HippoRuntime == "CUDA":
            if hasHi16:
              template stepK2(ko: static int) =
                var fragA0 {.noinit.}: HippoWmmaTileFrag
                var fragB0 {.noinit.}: HippoWmmaTileFrag
                var fragB1 {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                wmmaLoadTile16Swz64(fragB0, addr sX[0], 0, ko)
                c00 = wmmaMmaNative(fragB0, fragA0, c00)
                wmmaLoadTile16Swz64(fragB1, addr sX[0], 16, ko)
                c01 = wmmaMmaNative(fragB1, fragA0, c01)
              stepK2(0); stepK2(16); stepK2(32); stepK2(48)
            else:
              template stepK1(ko: static int) =
                var fragA0 {.noinit.}: HippoWmmaTileFrag
                var fragB0 {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                wmmaLoadTile16Swz64(fragB0, addr sX[0], 0, ko)
                c00 = wmmaMmaNative(fragB0, fragA0, c00)
              stepK1(0); stepK1(16); stepK1(32); stepK1(48)
          else:
            if activeWarp:
              template stepK(ko: static int) =
                var fragA0 {.noinit.}: HippoWmmaTileFrag
                var fragA1 {.noinit.}: HippoWmmaTileFrag
                var fragB0 {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragA0, addr sW[aTileBase0 + ko], Stride64, lane16)
                wmmaLoadTile16(fragA1, addr sW[aTileBase1 + ko], Stride64, lane16)
                wmmaLoadTile16(fragB0, addr sX[bTileBase + ko], Stride64, lane16)
                c00 = wmmaMmaNative(fragB0, fragA0, c00)
                c10 = wmmaMmaNative(fragB0, fragA1, c10)
              stepK(0); stepK(16); stepK(32); stepK(48)
          hippoSyncthreads()

      runSub32(0, 0'u32, 16'u32, kBase)
      runSub32(1, 32'u32, 48'u32, kBase + 64'i32)
      kBase = kBase + 128'i32

    when HippoRuntime != "CUDA":
      if activeWarp:
        wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c10)

    block:
      const EpStride = when HippoRuntime == "CUDA": 128 else: 136
      let eTid = cint(threadIdx.x)
      let eWarp = eTid shr 5'i32
      let eLane = eTid and 31'i32
      when HippoRuntime == "CUDA":
        let gE = eLane shr 2'i32
        let t2 = (eLane and 3'i32) shl 1'i32
        let cBase0 = eWarp * 16'i32 + t2
        template stDn8M1N(v: HippoWmmaFloat8, tokB: cint) =
          let lt0 = tokB + gE
          let lt1 = lt0 + 8'i32
          if lt0 < pLen:
            let wt = sWeight[lt0]
            cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 0), wt * hippoWmmaGetF32(v, 1))
            cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0 + 8'i32)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 4), wt * hippoWmmaGetF32(v, 5))
          if lt1 < pLen:
            let wt = sWeight[lt1]
            cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 2), wt * hippoWmmaGetF32(v, 3))
            cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0 + 8'i32)])[] =
              wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 6), wt * hippoWmmaGetF32(v, 7))
        stDn8M1N(c00, 0'i32)
        if hasHi16:
          stDn8M1N(c01, 16'i32)
      else:
        let eWm = eWarp shr 1'i32
        let eWn = eWarp and 1'i32
        let eL16 = eLane and 15'i32
        let eLhi = eLane shr 4'i32
        let lr0 = eWm * 32'i32 + eL16
        let lr1 = lr0 + 16'i32
        if activeWarp:
          let tokBase = eWn * 16'i32 + eLhi
          for i in 0 ..< 8:
            let lt = tokBase + cint(i * 2)
            if lt < pLen:
              let wt = sWeight[lt]
              let u0 = cast[uint32](wt * hippoWmmaGetF32(c00, i))
              let u1 = cast[uint32](wt * hippoWmmaGetF32(c10, i))
              sW[int(lt) * EpStride + int(lr0)] = uint16((u0 + 0x7FFF'u32 + ((u0 shr 16'u32) and 1'u32)) shr 16'u32)
              sW[int(lt) * EpStride + int(lr1)] = uint16((u1 + 0x7FFF'u32 + ((u1 shr 16'u32) and 1'u32)) shr 16'u32)
      hippoSyncthreads()
      let cOff = (eTid and 15'i32) * 8'i32
      let tOff = eTid shr 4'i32
      var pass = 0'i32
      while pass < 2'i32:
        let lt = pass * 16'i32 + tOff
        if lt < pLen:
          let op = sPair[lt]
          let lo = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff)])[]
          let hi = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff) + 4])[]
          wmmaStore16BNtDev(addr dst[op * outRows + rowBase + cOff], lo, hi)
        pass = pass + 1'i32
  {.pop.}

  template defineMoeDownFlat128Q5K(procName: untyped, tileBn: static int) =
    proc procName(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                  weightsData: ptr cfloat,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  expertCols, outRows, topK: cint,
                  downSliceBytes: int64)
        {.exportc, codegenDecl: (when HippoRuntime == "CUDA" and tileBn == WmmaBn32: "__global__ __launch_bounds__(256, 3) $# $#$#" else: "__global__ $# $#$#").} =
      ## Opt #194: 256T 128x{32,64} PipeW+PipeX SWAR-Q5_K Swz64 MoE Down with 0-shuffle coalesced BF16 STG.128 NT epilogue.
      const Stride64 = when HippoRuntime == "CUDA": 64 else: WmmaStride64
      var sW {.hippoShared16.}: array[128 * Stride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * Stride64, uint16]
      var sPair {.hippoShared.}: array[tileBn, cint]
      var sWeight {.hippoShared.}: array[tileBn, cfloat]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32:
        return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32

      let rowBase = cint(blockIdx.x) * 128'i32
      let wLr = tid shr 1'i32
      let wHalf = tid and 1'i32
      let gRow = rowBase + wLr
      let rowOk = gRow < outRows
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
      let interU16 = cast[ptr UncheckedArray[uint16]](interData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let dst = cast[ptr UncheckedArray[uint16]](pairOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
          sPair[tid] = fp
          sWeight[tid] = weights[fp]
        else:
          sPair[tid] = -1'i32
          sWeight[tid] = 0.0'f32
      hippoSyncthreads()

      let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
      when HippoRuntime == "CUDA" and tileBn == WmmaBn32:
        let hasHi16 = pLen > 16'i32
        let aRowOff0 = int(warpId * 16'i32)
        var c00 = hippoWmmaZeroF32(); var c01 = hippoWmmaZeroF32()
      else:
        let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
        let bRowOff = int(warpN * 16'i32)
        let aRowOff0 = int(warpM * 32'i32)
        when HippoRuntime != "CUDA":
          let bTileBase = bRowOff * Stride64
          let aTileBase0 = aRowOff0 * Stride64
          let aTileBase1 = (aRowOff0 + 16) * Stride64
        var c00 = hippoWmmaZeroF32(); var c10 = hippoWmmaZeroF32()
        when tileBn == WmmaBn64:
          let myPair1 = if xLocalTok + 32'i32 < pLen: baseOff + pStart + xLocalTok + 32'i32 else: -1'i32
          let hasHi = pLen > 32'i32
          let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
          when HippoRuntime != "CUDA":
            let bTileBase1 = (bRowOff + 32) * Stride64
          var c01 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()

      let nBlocks = expertCols div 256'i32
      let rowStride = int64(nBlocks) * 176'i64
      let rowBaseBytes = int64(gRow) * rowStride
      let swzW = when HippoRuntime == "CUDA": (int(wLr) and 7) shl 3 else: 0
      let oLoA = int(wLr) * Stride64 + ((int(wHalf) * 16) xor swzW)
      let swzX = when HippoRuntime == "CUDA": (int(xLocalTok) and 7) shl 3 else: 0
      let xDstBase = int(xLocalTok) * Stride64 + (int(xColOff) xor swzX)
      when tileBn == WmmaBn64:
        let xDstBase1 = int(xLocalTok + 32'i32) * Stride64 + (int(xColOff) xor swzX)
      let ok0 = if myPair >= 0'i32: 1'i32 else: 0'i32
      let xRowOff0 = int64(if ok0 != 0'i32: myPair else: 0'i32) * int64(expertCols) + int64(xColOff)
      var xv0 {.noinit.}: WmmaX16Dev
      wmmaLoad16BOutDev(addr xv0, addr interU16[xRowOff0], ok0)
      when tileBn == WmmaBn64:
        let ok1 = if hasHi and myPair1 >= 0'i32: 1'i32 else: 0'i32
        let xRowOff1 = int64(if ok1 != 0'i32: myPair1 else: 0'i32) * int64(expertCols) + int64(xColOff)
        var xv1 {.noinit.}: WmmaX16Dev
        if hasHi:
          wmmaLoad16BOutDev(addr xv1, addr interU16[xRowOff1], ok1)

      template ldU64Q5(p: ptr uint8): uint64 =
        when declared(hippoLoadU64Aligned):
          hippoLoadU64Aligned(p)
        elif declared(hippoLoadU64):
          hippoLoadU64(p)
        else:
          let pp = cast[ptr UncheckedArray[uint8]](p)
          uint64(hippoLoadU32(addr pp[0])) or (uint64(hippoLoadU32(addr pp[4])) shl 32'u64)

      var ha = 0'u64; var hb = 0'u64; var qha = 0'u64; var qhb = 0'u64
      var q64a = 0'u64; var q64b = 0'u64
      if rowOk:
        ha = ldU64Q5(addr dw[rowBaseBytes])
        hb = ldU64Q5(addr dw[rowBaseBytes + 8'i64])
        let qhOff0 = rowBaseBytes + 16'i64 + int64(wHalf * 16'i32)
        qha = ldU64Q5(addr dw[qhOff0])
        qhb = ldU64Q5(addr dw[qhOff0 + 8'i64])
        let qb0 = rowBaseBytes + 48'i64 + int64(wHalf * 16'i32)
        q64a = ldU64Q5(addr dw[qb0])
        q64b = ldU64Q5(addr dw[qb0 + 8'i64])

      var kBase = 0'i32
      while kBase < expertCols:
        let blk = kBase shr 8'i32
        let bs = rowBaseBytes + int64(blk) * 176'i64
        let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
        let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
        let qh0 = uint32(qha and 0xFFFFFFFF'u64); let qh1 = uint32(qha shr 32'u64)
        let qh2 = uint32(qhb and 0xFFFFFFFF'u64); let qh3 = uint32(qhb shr 32'u64)
        let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
        let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))

        template runSpDnQ5(sp: static int) =
          block:
            let oLoB = when HippoRuntime == "CUDA": oLoA xor 8 else: oLoA + 8
            let oHiA = when HippoRuntime == "CUDA": oLoA xor 32 else: oLoA + 32
            let oHiB = when HippoRuntime == "CUDA": oLoA xor 40 else: oLoA + 40
            if rowOk:
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
              let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
              let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
              let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
              let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
              const hShLo = uint32(sp * 2)
              const hShHi = uint32(sp * 2 + 1)
              template u5(q4w, qh4w: uint32, dstLo, dstHi: int) =
                wmmaUnpackQ5LoHi4U64Dev(q4w, qh4w, hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2,
                                        cast[ptr uint64](addr sW[dstLo]),
                                        cast[ptr uint64](addr sW[dstHi]))
              u5(uint32(q64a and 0xFFFFFFFF'u64), qh0, oLoA, oHiA)
              u5(uint32(q64a shr 32'u64), qh1, oLoA + 4, oHiA + 4)
              u5(uint32(q64b and 0xFFFFFFFF'u64), qh2, oLoB, oHiB)
              u5(uint32(q64b shr 32'u64), qh3, oLoB + 4, oHiB + 4)
            else:
              cast[ptr uint64](addr sW[oLoA])[] = 0'u64; cast[ptr uint64](addr sW[oLoA + 4])[] = 0'u64
              cast[ptr uint64](addr sW[oLoB])[] = 0'u64; cast[ptr uint64](addr sW[oLoB + 4])[] = 0'u64
              cast[ptr uint64](addr sW[oHiA])[] = 0'u64; cast[ptr uint64](addr sW[oHiA + 4])[] = 0'u64
              cast[ptr uint64](addr sW[oHiB])[] = 0'u64; cast[ptr uint64](addr sW[oHiB + 4])[] = 0'u64

            wmmaStore16BToLdsDev(addr sX[xDstBase], addr xv0)
            when tileBn == WmmaBn64:
              if hasHi:
                wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
            hippoSyncthreads()

            let nxtCol = kBase + cint((sp + 1) * 64)
            if nxtCol < expertCols:
              wmmaLoad16BOutDev(addr xv0, addr interU16[xRowOff0 + int64(nxtCol)], ok0)
              when tileBn == WmmaBn64:
                if hasHi:
                  wmmaLoad16BOutDev(addr xv1, addr interU16[xRowOff1 + int64(nxtCol)], ok1)
              if rowOk:
                when sp < 3:
                  let nqb = bs + 48'i64 + int64((sp + 1) * 32 + int(wHalf) * 16)
                  q64a = ldU64Q5(addr dw[nqb])
                  q64b = ldU64Q5(addr dw[nqb + 8'i64])
                else:
                  let nbs = bs + 176'i64
                  ha = ldU64Q5(addr dw[nbs])
                  hb = ldU64Q5(addr dw[nbs + 8'i64])
                  let nqh = nbs + 16'i64 + int64(wHalf * 16'i32)
                  qha = ldU64Q5(addr dw[nqh])
                  qhb = ldU64Q5(addr dw[nqh + 8'i64])
                  let nqb = nbs + 48'i64 + int64(wHalf * 16'i32)
                  q64a = ldU64Q5(addr dw[nqb])
                  q64b = ldU64Q5(addr dw[nqb + 8'i64])

            when HippoRuntime == "CUDA" and tileBn == WmmaBn32:
              if hasHi16:
                template stepK2(ko: static int) =
                  var fragA0 {.noinit.}: HippoWmmaTileFrag
                  var fragB0 {.noinit.}: HippoWmmaTileFrag
                  var fragB1 {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                  wmmaLoadTile16Swz64(fragB0, addr sX[0], 0, ko)
                  c00 = wmmaMmaNative(fragB0, fragA0, c00)
                  wmmaLoadTile16Swz64(fragB1, addr sX[0], 16, ko)
                  c01 = wmmaMmaNative(fragB1, fragA0, c01)
                stepK2(0); stepK2(16); stepK2(32); stepK2(48)
              else:
                template stepK1(ko: static int) =
                  var fragA0 {.noinit.}: HippoWmmaTileFrag
                  var fragB0 {.noinit.}: HippoWmmaTileFrag
                  wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                  wmmaLoadTile16Swz64(fragB0, addr sX[0], 0, ko)
                  c00 = wmmaMmaNative(fragB0, fragA0, c00)
                stepK1(0); stepK1(16); stepK1(32); stepK1(48)
            else:
              if activeWarp:
                template stepK(ko: static int) =
                  var fragB0 {.noinit.}: HippoWmmaTileFrag
                  var fragA0 {.noinit.}: HippoWmmaTileFrag
                  var fragA1 {.noinit.}: HippoWmmaTileFrag
                  when HippoRuntime == "CUDA":
                    wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, ko)
                    wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                    wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, ko)
                  else:
                    wmmaLoadTile16(fragB0, addr sX[bTileBase + ko], Stride64, lane16)
                    wmmaLoadTile16(fragA0, addr sW[aTileBase0 + ko], Stride64, lane16)
                    wmmaLoadTile16(fragA1, addr sW[aTileBase1 + ko], Stride64, lane16)
                  c00 = wmmaMmaNative(fragB0, fragA0, c00)
                  c10 = wmmaMmaNative(fragB0, fragA1, c10)
                  when tileBn == WmmaBn64:
                    if activeWarp1:
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      when HippoRuntime == "CUDA":
                        wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff + 32, ko)
                      else:
                        wmmaLoadTile16(fragB1, addr sX[bTileBase1 + ko], Stride64, lane16)
                      c01 = wmmaMmaNative(fragB1, fragA0, c01)
                      c11 = wmmaMmaNative(fragB1, fragA1, c11)
                stepK(0); stepK(16); stepK(32); stepK(48)
            hippoSyncthreads()

        runSpDnQ5(0); runSpDnQ5(1); runSpDnQ5(2); runSpDnQ5(3)
        kBase = kBase + 256'i32

      when HippoRuntime != "CUDA":
        if activeWarp:
          wmmaFinalizeAcc(c00); wmmaFinalizeAcc(c10)
          when tileBn == WmmaBn64:
            if activeWarp1:
              wmmaFinalizeAcc(c01); wmmaFinalizeAcc(c11)

      block:
        const EpStride = when HippoRuntime == "CUDA": 128 else: 136
        let eTid = cint(threadIdx.x)
        let eWarp = eTid shr 5'i32
        let eLane = eTid and 31'i32
        when HippoRuntime == "CUDA" and tileBn == WmmaBn32:
          let gE = eLane shr 2'i32
          let t2 = (eLane and 3'i32) shl 1'i32
          let cBase0 = eWarp * 16'i32 + t2
          template stDn8M1N(v: HippoWmmaFloat8, tokB: cint) =
            let lt0 = tokB + gE
            let lt1 = lt0 + 8'i32
            if lt0 < pLen:
              let wt = sWeight[lt0]
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 0), wt * hippoWmmaGetF32(v, 1))
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 4), wt * hippoWmmaGetF32(v, 5))
            if lt1 < pLen:
              let wt = sWeight[lt1]
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 2), wt * hippoWmmaGetF32(v, 3))
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v, 6), wt * hippoWmmaGetF32(v, 7))
          stDn8M1N(c00, 0'i32)
          if hasHi16:
            stDn8M1N(c01, 16'i32)
        elif HippoRuntime == "CUDA":
          let eWm = eWarp shr 1'i32
          let eWn = eWarp and 1'i32
          if activeWarp:
            let gE = eLane shr 2'i32
            let t2 = (eLane and 3'i32) shl 1'i32
            let cBase0 = eWm * 32'i32 + t2
            let cBase1 = cBase0 + 16'i32
            let lt0 = eWn * 16'i32 + gE
            let lt1 = lt0 + 8'i32
            if lt0 < pLen:
              let wt = sWeight[lt0]
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c00, 0), wt * hippoWmmaGetF32(c00, 1))
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase0 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c00, 4), wt * hippoWmmaGetF32(c00, 5))
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase1)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c10, 0), wt * hippoWmmaGetF32(c10, 1))
              cast[ptr uint32](addr sW[int(lt0) * EpStride + int(cBase1 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c10, 4), wt * hippoWmmaGetF32(c10, 5))
            if lt1 < pLen:
              let wt = sWeight[lt1]
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c00, 2), wt * hippoWmmaGetF32(c00, 3))
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase0 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c00, 6), wt * hippoWmmaGetF32(c00, 7))
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase1)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c10, 2), wt * hippoWmmaGetF32(c10, 3))
              cast[ptr uint32](addr sW[int(lt1) * EpStride + int(cBase1 + 8'i32)])[] =
                wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c10, 6), wt * hippoWmmaGetF32(c10, 7))
            when tileBn == WmmaBn64:
              if activeWarp1:
                let lt2 = lt0 + 32'i32
                let lt3 = lt1 + 32'i32
                if lt2 < pLen:
                  let wt = sWeight[lt2]
                  cast[ptr uint32](addr sW[int(lt2) * EpStride + int(cBase0)])[] =
                    wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c01, 0), wt * hippoWmmaGetF32(c01, 1))
                  cast[ptr uint32](addr sW[int(lt2) * EpStride + int(cBase0 + 8'i32)])[] =
                    wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c01, 4), wt * hippoWmmaGetF32(c01, 5))
                  cast[ptr uint32](addr sW[int(lt2) * EpStride + int(cBase1)])[] =
                    wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c11, 0), wt * hippoWmmaGetF32(c11, 1))
                  cast[ptr uint32](addr sW[int(lt2) * EpStride + int(cBase1 + 8'i32)])[] =
                    wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c11, 4), wt * hippoWmmaGetF32(c11, 5))
                if lt3 < pLen:
                  let wt = sWeight[lt3]
                  cast[ptr uint32](addr sW[int(lt3) * EpStride + int(cBase0)])[] =
                    wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c01, 2), wt * hippoWmmaGetF32(c01, 3))
                  cast[ptr uint32](addr sW[int(lt3) * EpStride + int(cBase0 + 8'i32)])[] =
                    wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c01, 6), wt * hippoWmmaGetF32(c01, 7))
                  cast[ptr uint32](addr sW[int(lt3) * EpStride + int(cBase1)])[] =
                    wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c11, 2), wt * hippoWmmaGetF32(c11, 3))
                  cast[ptr uint32](addr sW[int(lt3) * EpStride + int(cBase1 + 8'i32)])[] =
                    wmmaPackBf16PairDev(wt * hippoWmmaGetF32(c11, 6), wt * hippoWmmaGetF32(c11, 7))
        else:
          let eWm = eWarp shr 1'i32
          let eWn = eWarp and 1'i32
          let eL16 = eLane and 15'i32
          let eLhi = eLane shr 4'i32
          let lr0 = eWm * 32'i32 + eL16
          let lr1 = lr0 + 16'i32
          if activeWarp:
            let tokBase = eWn * 16'i32 + eLhi
            for i in 0 ..< 8:
              let lt = tokBase + cint(i * 2)
              if lt < pLen:
                let wt = sWeight[lt]
                let u0 = cast[uint32](wt * hippoWmmaGetF32(c00, i))
                let u1 = cast[uint32](wt * hippoWmmaGetF32(c10, i))
                sW[int(lt) * EpStride + int(lr0)] = uint16((u0 + 0x7FFF'u32 + ((u0 shr 16'u32) and 1'u32)) shr 16'u32)
                sW[int(lt) * EpStride + int(lr1)] = uint16((u1 + 0x7FFF'u32 + ((u1 shr 16'u32) and 1'u32)) shr 16'u32)
            when tileBn == WmmaBn64:
              if activeWarp1:
                let tokBase1 = eWn * 16'i32 + 32'i32 + eLhi
                for i in 0 ..< 8:
                  let lt = tokBase1 + cint(i * 2)
                  if lt < pLen:
                    let wt = sWeight[lt]
                    let u0 = cast[uint32](wt * hippoWmmaGetF32(c01, i))
                    let u1 = cast[uint32](wt * hippoWmmaGetF32(c11, i))
                    sW[int(lt) * EpStride + int(lr0)] = uint16((u0 + 0x7FFF'u32 + ((u0 shr 16'u32) and 1'u32)) shr 16'u32)
                    sW[int(lt) * EpStride + int(lr1)] = uint16((u1 + 0x7FFF'u32 + ((u1 shr 16'u32) and 1'u32)) shr 16'u32)
        hippoSyncthreads()
        let cOff = (eTid and 15'i32) * 8'i32
        let tOff = eTid shr 4'i32
        const nPass = when tileBn == WmmaBn64: 4'i32 else: 2'i32
        var pass = 0'i32
        while pass < nPass:
          let lt = pass * 16'i32 + tOff
          if lt < pLen:
            let op = sPair[lt]
            let lo = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff)])[]
            let hi = cast[ptr uint64](addr sW[int(lt) * EpStride + int(cOff) + 4])[]
            wmmaStore16BNtDev(addr dst[op * outRows + rowBase + cOff], lo, hi)
          pass = pass + 1'i32

  {.push stackTrace: off, checks: off.}
  defineMoeDownFlat128Q5K(moeDownFlat128x32PairQ5KKernel, WmmaBn32)
  defineMoeDownFlat128Q5K(moeDownFlat128x64PairQ5KKernel, WmmaBn64)

  when HippoRuntime == "CUDA":
    template defineMoeDownFlat64x128Pair(procName: untyped, qKind: static int) =
      proc procName(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                    weightsData: ptr cfloat,
                    countsData, offsetsData, tilesData, pairsData: ptr int32,
                    expertCols, outRows, topK: cint,
                    downSliceBytes: int64)
          {.exportc, codegenDecl: "__global__ __launch_bounds__(256, 2) $# $#$#".} =
        ## Opt #207A: 256T (8W = 2Mx4N, 2+ blocks/SM) Flat-tile 64x128 PipeW+PipeX 4T/row Swz64 0-shuffle MoE Down (Q4_K/Q5_K/Q6_K).
        const Stride64 = 64
        var sW {.hippoShared16.}: array[64 * Stride64, uint16]
        var sX {.hippoShared16.}: array[WmmaBn128 * Stride64, uint16]
        var sPair {.hippoShared.}: array[WmmaBn128, cint]
        var sWeight {.hippoShared.}: array[WmmaBn128, cfloat]

        let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
        if tp < 0'i32:
          return
        let eidx = tp shr 16'i32
        let pStart = tp and 0xFFFF'i32
        let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
        let pLen = min(WmmaBn128.cint, cnt - pStart)
        let tid = cint(threadIdx.x)
        let warpId = tid shr 5'i32
        let lane = tid and 31'i32
        let warpM = warpId shr 2'i32
        let warpN = warpId and 3'i32

        let rowBase = cint(blockIdx.x) * 64'i32
        let wLr = tid shr 2'i32
        let wQ4 = tid and 3'i32
        let gRow = rowBase + wLr
        let rowOk = gRow < outRows
        let xLocalTok = tid shr 3'i32
        let xColOff = (tid and 7'i32) * 8'i32

        let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
        let pairs = cast[ptr UncheckedArray[int32]](pairsData)
        let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
        let interU16 = cast[ptr UncheckedArray[uint16]](interData)
        let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
        let dst = cast[ptr UncheckedArray[uint16]](pairOut)

        if tid < WmmaBn128.cint:
          if tid < pLen:
            let p = pairs[baseOff + pStart + tid]
            let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
            sPair[tid] = fp
            sWeight[tid] = weights[fp]
          else:
            sPair[tid] = -1'i32
            sWeight[tid] = 0.0'f32
        hippoSyncthreads()

        let hasHi32 = pLen > 32'i32
        let hasHi64 = pLen > 64'i32
        let hasHi96 = pLen > 96'i32
        let myPair0 = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
        let myPair1 = if hasHi32 and xLocalTok + 32'i32 < pLen: baseOff + pStart + xLocalTok + 32'i32 else: -1'i32
        let myPair2 = if hasHi64 and xLocalTok + 64'i32 < pLen: baseOff + pStart + xLocalTok + 64'i32 else: -1'i32
        let myPair3 = if hasHi96 and xLocalTok + 96'i32 < pLen: baseOff + pStart + xLocalTok + 96'i32 else: -1'i32
        let activeWarp = (warpN * 16'i32) < pLen
        let activeWarp1 = (warpN * 16'i32 + 64'i32) < pLen
        let bRowOff = int(warpN * 16'i32)
        let bRowOff1 = bRowOff + 64
        let aRowOff0 = int(warpM * 32'i32)
        var c00 = hippoWmmaZeroF32(); var c10 = hippoWmmaZeroF32()
        var c01 = hippoWmmaZeroF32(); var c11 = hippoWmmaZeroF32()

        let nBlocks = expertCols div 256'i32
        const BlkBytes = when qKind == 4: 144'i64 elif qKind == 5: 176'i64 else: 210'i64
        let rowBaseBytes = int64(gRow) * int64(nBlocks) * BlkBytes
        let oLo = int(wLr) * Stride64 + ((int(wQ4) * 8) xor ((int(wLr) and 7) shl 3))
        let oHi = oLo xor 32
        let xDstBase0 = int(xLocalTok) * Stride64 + (int(xColOff) xor ((int(xLocalTok) and 7) shl 3))
        let xDstBase1 = xDstBase0 + 32 * Stride64
        let xDstBase2 = xDstBase0 + 64 * Stride64
        let xDstBase3 = xDstBase0 + 96 * Stride64
        let ok0 = if myPair0 >= 0'i32: 1'i32 else: 0'i32
        let ok1 = if hasHi32 and myPair1 >= 0'i32: 1'i32 else: 0'i32
        let ok2 = if hasHi64 and myPair2 >= 0'i32: 1'i32 else: 0'i32
        let ok3 = if hasHi96 and myPair3 >= 0'i32: 1'i32 else: 0'i32
        let mp0 = if ok0 != 0'i32: myPair0 else: 0'i32
        let mp1 = if ok1 != 0'i32: myPair1 else: 0'i32
        let mp2 = if ok2 != 0'i32: myPair2 else: 0'i32
        let mp3 = if ok3 != 0'i32: myPair3 else: 0'i32
        template interIdx(mp, col: cint): int64 =
          int64(mp) * int64(expertCols) + int64(col)
        var xv0 {.noinit.}: WmmaX16Dev
        var xv1 {.noinit.}: WmmaX16Dev
        var xv2 {.noinit.}: WmmaX16Dev
        var xv3 {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv0, addr interU16[interIdx(mp0, xColOff)], ok0)
        if hasHi32:
          wmmaLoad16BOutDev(addr xv1, addr interU16[interIdx(mp1, xColOff)], ok1)
        if hasHi64:
          wmmaLoad16BOutDev(addr xv2, addr interU16[interIdx(mp2, xColOff)], ok2)
        if hasHi96:
          wmmaLoad16BOutDev(addr xv3, addr interU16[interIdx(mp3, xColOff)], ok3)

        when qKind == 4:
          var ha = 0'u64; var hb = 0'u64; var q64 = 0'u64
          if rowOk:
            ha = hippoLoadU64Aligned(addr dw[rowBaseBytes])
            hb = hippoLoadU64Aligned(addr dw[rowBaseBytes + 8'i64])
            q64 = hippoLoadU64Aligned(addr dw[rowBaseBytes + 16'i64 + int64(wQ4 * 8'i32)])
          var kBase = 0'i32
          while kBase < expertCols:
            let blk = kBase shr 8'i32
            let bs = rowBaseBytes + int64(blk) * 144'i64
            let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
            let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
            let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
            template runSpDn(sp: static int) =
              block:
                if rowOk:
                  var sc0, mn0, sc1, mn1: uint32
                  getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
                  let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
                  let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
                  let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
                  let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
                  wmmaUnpackQ4LoHi4U64Dev(uint32(q64 and 0xFFFFFFFF'u64), ds0H2, md0H2, ds1H2, md1H2,
                                          cast[ptr uint64](addr sW[oLo]), cast[ptr uint64](addr sW[oHi]))
                  wmmaUnpackQ4LoHi4U64Dev(uint32(q64 shr 32'u64), ds0H2, md0H2, ds1H2, md1H2,
                                          cast[ptr uint64](addr sW[oLo + 4]), cast[ptr uint64](addr sW[oHi + 4]))
                else:
                  cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
                  cast[ptr uint64](addr sW[oHi])[] = 0'u64; cast[ptr uint64](addr sW[oHi + 4])[] = 0'u64

                wmmaStore16BToLdsDev(addr sX[xDstBase0], addr xv0)
                if hasHi32:
                  wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
                if hasHi64:
                  wmmaStore16BToLdsDev(addr sX[xDstBase2], addr xv2)
                if hasHi96:
                  wmmaStore16BToLdsDev(addr sX[xDstBase3], addr xv3)
                hippoSyncthreads()

                let nxtCol = kBase + cint((sp + 1) * 64)
                if nxtCol < expertCols:
                  wmmaLoad16BOutDev(addr xv0, addr interU16[interIdx(mp0, nxtCol + xColOff)], ok0)
                  if hasHi32:
                    wmmaLoad16BOutDev(addr xv1, addr interU16[interIdx(mp1, nxtCol + xColOff)], ok1)
                  if hasHi64:
                    wmmaLoad16BOutDev(addr xv2, addr interU16[interIdx(mp2, nxtCol + xColOff)], ok2)
                  if hasHi96:
                    wmmaLoad16BOutDev(addr xv3, addr interU16[interIdx(mp3, nxtCol + xColOff)], ok3)
                  if rowOk:
                    when sp < 3:
                      q64 = hippoLoadU64Aligned(addr dw[bs + 16'i64 + int64((sp + 1) * 32 + int(wQ4) * 8)])
                    else:
                      let nbs = bs + 144'i64
                      ha = hippoLoadU64Aligned(addr dw[nbs])
                      hb = hippoLoadU64Aligned(addr dw[nbs + 8'i64])
                      q64 = hippoLoadU64Aligned(addr dw[nbs + 16'i64 + int64(wQ4 * 8'i32)])

                if activeWarp:
                  if activeWarp1:
                    template stepK2(ko: static int) =
                      var fragA0 {.noinit.}: HippoWmmaTileFrag
                      var fragA1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                      wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, ko)
                      var fragB0 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, ko)
                      c00 = wmmaMmaNative(fragB0, fragA0, c00)
                      c10 = wmmaMmaNative(fragB0, fragA1, c10)
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, ko)
                      c01 = wmmaMmaNative(fragB1, fragA0, c01)
                      c11 = wmmaMmaNative(fragB1, fragA1, c11)
                    stepK2(0); stepK2(16); stepK2(32); stepK2(48)
                  else:
                    template stepK1(ko: static int) =
                      var fragA0 {.noinit.}: HippoWmmaTileFrag
                      var fragA1 {.noinit.}: HippoWmmaTileFrag
                      var fragB0 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                      wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, ko)
                      wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, ko)
                      c00 = wmmaMmaNative(fragB0, fragA0, c00)
                      c10 = wmmaMmaNative(fragB0, fragA1, c10)
                    stepK1(0); stepK1(16); stepK1(32); stepK1(48)
                hippoSyncthreads()
            runSpDn(0); runSpDn(1); runSpDn(2); runSpDn(3)
            kBase = kBase + 256'i32
        elif qKind == 5:
          var ha = 0'u64; var hb = 0'u64; var qh64 = 0'u64; var q64 = 0'u64
          if rowOk:
            ha = hippoLoadU64Aligned(addr dw[rowBaseBytes])
            hb = hippoLoadU64Aligned(addr dw[rowBaseBytes + 8'i64])
            qh64 = hippoLoadU64Aligned(addr dw[rowBaseBytes + 16'i64 + int64(wQ4 * 8'i32)])
            q64 = hippoLoadU64Aligned(addr dw[rowBaseBytes + 48'i64 + int64(wQ4 * 8'i32)])
          var kBase = 0'i32
          while kBase < expertCols:
            let blk = kBase shr 8'i32
            let bs = rowBaseBytes + int64(blk) * 176'i64
            let h0 = uint32(ha and 0xFFFFFFFF'u64); let h1 = uint32(ha shr 32'u64)
            let h2 = uint32(hb and 0xFFFFFFFF'u64); let h3 = uint32(hb shr 32'u64)
            let qhL = qh64
            let dAll = hippoHalfToFloat(uint16(h0 and 0xFFFF'u32))
            let dMin = hippoHalfToFloat(uint16(h0 shr 16'u32))
            template runSpDn(sp: static int) =
              block:
                if rowOk:
                  var sc0, mn0, sc1, mn1: uint32
                  getScaleMinK4PairWords(cint(sp), h1, h2, h3, sc0, mn0, sc1, mn1)
                  let ds0H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc0))
                  let md0H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn0)))
                  let ds1H2 = wmmaPackSameHalf2Dev(dAll * cfloat(sc1))
                  let md1H2 = wmmaPackSameHalf2Dev(-(dMin * cfloat(mn1)))
                  const hShLo = uint32(sp * 2)
                  const hShHi = uint32(sp * 2 + 1)
                  wmmaUnpackQ5LoHi4U64Dev(uint32(q64 and 0xFFFFFFFF'u64), uint32(qhL and 0xFFFFFFFF'u64),
                                          hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2,
                                          cast[ptr uint64](addr sW[oLo]), cast[ptr uint64](addr sW[oHi]))
                  wmmaUnpackQ5LoHi4U64Dev(uint32(q64 shr 32'u64), uint32(qhL shr 32'u64),
                                          hShLo, hShHi, ds0H2, md0H2, ds1H2, md1H2,
                                          cast[ptr uint64](addr sW[oLo + 4]), cast[ptr uint64](addr sW[oHi + 4]))
                else:
                  cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
                  cast[ptr uint64](addr sW[oHi])[] = 0'u64; cast[ptr uint64](addr sW[oHi + 4])[] = 0'u64

                wmmaStore16BToLdsDev(addr sX[xDstBase0], addr xv0)
                if hasHi32:
                  wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
                if hasHi64:
                  wmmaStore16BToLdsDev(addr sX[xDstBase2], addr xv2)
                if hasHi96:
                  wmmaStore16BToLdsDev(addr sX[xDstBase3], addr xv3)
                hippoSyncthreads()

                let nxtCol = kBase + cint((sp + 1) * 64)
                if nxtCol < expertCols:
                  wmmaLoad16BOutDev(addr xv0, addr interU16[interIdx(mp0, nxtCol + xColOff)], ok0)
                  if hasHi32:
                    wmmaLoad16BOutDev(addr xv1, addr interU16[interIdx(mp1, nxtCol + xColOff)], ok1)
                  if hasHi64:
                    wmmaLoad16BOutDev(addr xv2, addr interU16[interIdx(mp2, nxtCol + xColOff)], ok2)
                  if hasHi96:
                    wmmaLoad16BOutDev(addr xv3, addr interU16[interIdx(mp3, nxtCol + xColOff)], ok3)
                  if rowOk:
                    when sp < 3:
                      q64 = hippoLoadU64Aligned(addr dw[bs + 48'i64 + int64((sp + 1) * 32 + int(wQ4) * 8)])
                    else:
                      let nbs = bs + 176'i64
                      ha = hippoLoadU64Aligned(addr dw[nbs])
                      hb = hippoLoadU64Aligned(addr dw[nbs + 8'i64])
                      qh64 = hippoLoadU64Aligned(addr dw[nbs + 16'i64 + int64(wQ4 * 8'i32)])
                      q64 = hippoLoadU64Aligned(addr dw[nbs + 48'i64 + int64(wQ4 * 8'i32)])

                if activeWarp:
                  if activeWarp1:
                    template stepK2(ko: static int) =
                      var fragA0 {.noinit.}: HippoWmmaTileFrag
                      var fragA1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                      wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, ko)
                      var fragB0 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, ko)
                      c00 = wmmaMmaNative(fragB0, fragA0, c00)
                      c10 = wmmaMmaNative(fragB0, fragA1, c10)
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, ko)
                      c01 = wmmaMmaNative(fragB1, fragA0, c01)
                      c11 = wmmaMmaNative(fragB1, fragA1, c11)
                    stepK2(0); stepK2(16); stepK2(32); stepK2(48)
                  else:
                    template stepK1(ko: static int) =
                      var fragA0 {.noinit.}: HippoWmmaTileFrag
                      var fragA1 {.noinit.}: HippoWmmaTileFrag
                      var fragB0 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                      wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, ko)
                      wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, ko)
                      c00 = wmmaMmaNative(fragB0, fragA0, c00)
                      c10 = wmmaMmaNative(fragB0, fragA1, c10)
                    stepK1(0); stepK1(16); stepK1(32); stepK1(48)
                hippoSyncthreads()
            runSpDn(0); runSpDn(1); runSpDn(2); runSpDn(3)
            kBase = kBase + 256'i32
        else:
          let sh0 = uint32((wQ4 shr 1'i32) * 8'i32)
          let qlOffBase = int64(wQ4 * 8'i32)
          var dScaleP = 0.0'f32; var sc64P = 0'u64
          var ql0P = 0'u64; var ql1P = 0'u64; var qhP = 0'u64
          template loadHalfQ6KDn(bsIn: int64, blkIn, h2In: cint) =
            if rowOk:
              if h2In == 0'i32:
                dScaleP = hippoHalfToFloat(cast[ptr uint16](addr dw[bsIn + 208'i64])[])
              let sbOff = bsIn + 192'i64 + int64(h2In * 8'i32)
              let qlOff = bsIn + int64(h2In * 64'i32) + qlOffBase
              let qhOff = bsIn + 128'i64 + int64(h2In * 32'i32) + qlOffBase
              if (blkIn and 1'i32) == 0'i32:
                sc64P = uint64(hippoLoadU32Aligned(addr dw[sbOff])) or
                        (uint64(hippoLoadU32Aligned(addr dw[sbOff + 4'i64])) shl 32'u64)
                ql0P = uint64(hippoLoadU32Aligned(addr dw[qlOff])) or
                       (uint64(hippoLoadU32Aligned(addr dw[qlOff + 4'i64])) shl 32'u64)
                ql1P = uint64(hippoLoadU32Aligned(addr dw[qlOff + 32'i64])) or
                       (uint64(hippoLoadU32Aligned(addr dw[qlOff + 36'i64])) shl 32'u64)
                qhP = uint64(hippoLoadU32Aligned(addr dw[qhOff])) or
                      (uint64(hippoLoadU32Aligned(addr dw[qhOff + 4'i64])) shl 32'u64)
              else:
                template ld8O(base: int64, oVal: var uint64) =
                  let w0 = hippoLoadU32Aligned(addr dw[base - 2'i64])
                  let w1 = hippoLoadU32Aligned(addr dw[base + 2'i64])
                  let w2 = hippoLoadU32Aligned(addr dw[base + 6'i64])
                  oVal = uint64((w0 shr 16'u32) or (w1 shl 16'u32)) or
                         (uint64((w1 shr 16'u32) or (w2 shl 16'u32)) shl 32'u64)
                ld8O(sbOff, sc64P)
                ld8O(qlOff, ql0P)
                ld8O(qlOff + 32'i64, ql1P)
                ld8O(qhOff, qhP)
          loadHalfQ6KDn(rowBaseBytes, 0'i32, 0'i32)
          var kBase = 0'i32
          while kBase < expertCols:
            template runSubQ6Dn(hiNib: static int, scOffA, scOffB: static uint32, kOffIn: cint) =
              block:
                if rowOk:
                  const qlShift = uint32(hiNib * 4)
                  const qhShift0 = uint32(hiNib * 4)
                  const qhShift1 = uint32(hiNib * 4 + 2)
                  let sAH2 = wmmaPackSameHalf2Dev(dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + scOffA)) and 0xFF'u64))))
                  let sBH2 = wmmaPackSameHalf2Dev(dScaleP * cfloat(cast[int8](uint8((sc64P shr (sh0 + scOffB)) and 0xFF'u64))))
                  cast[ptr uint64](addr sW[oLo])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0P and 0xFFFFFFFF'u64), uint32(qhP and 0xFFFFFFFF'u64), qlShift, qhShift0, sAH2)
                  cast[ptr uint64](addr sW[oHi])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1P and 0xFFFFFFFF'u64), uint32(qhP and 0xFFFFFFFF'u64), qlShift, qhShift1, sBH2)
                  cast[ptr uint64](addr sW[oLo + 4])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql0P shr 32'u64), uint32(qhP shr 32'u64), qlShift, qhShift0, sAH2)
                  cast[ptr uint64](addr sW[oHi + 4])[] = wmmaUnpackQ6Half4U64Dev(uint32(ql1P shr 32'u64), uint32(qhP shr 32'u64), qlShift, qhShift1, sBH2)
                else:
                  cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
                  cast[ptr uint64](addr sW[oHi])[] = 0'u64; cast[ptr uint64](addr sW[oHi + 4])[] = 0'u64

                wmmaStore16BToLdsDev(addr sX[xDstBase0], addr xv0)
                if hasHi32:
                  wmmaStore16BToLdsDev(addr sX[xDstBase1], addr xv1)
                if hasHi64:
                  wmmaStore16BToLdsDev(addr sX[xDstBase2], addr xv2)
                if hasHi96:
                  wmmaStore16BToLdsDev(addr sX[xDstBase3], addr xv3)
                hippoSyncthreads()

                let nxtCol = kOffIn + 64'i32
                if nxtCol < expertCols:
                  wmmaLoad16BOutDev(addr xv0, addr interU16[interIdx(mp0, nxtCol + xColOff)], ok0)
                  if hasHi32:
                    wmmaLoad16BOutDev(addr xv1, addr interU16[interIdx(mp1, nxtCol + xColOff)], ok1)
                  if hasHi64:
                    wmmaLoad16BOutDev(addr xv2, addr interU16[interIdx(mp2, nxtCol + xColOff)], ok2)
                  if hasHi96:
                    wmmaLoad16BOutDev(addr xv3, addr interU16[interIdx(mp3, nxtCol + xColOff)], ok3)
                  when hiNib == 1:
                    let nBlk = nxtCol shr 8'i32
                    loadHalfQ6KDn(rowBaseBytes + int64(nBlk) * 210'i64, nBlk, (nxtCol shr 7'i32) and 1'i32)

                if activeWarp:
                  if activeWarp1:
                    template stepK2(ko: static int) =
                      var fragA0 {.noinit.}: HippoWmmaTileFrag
                      var fragA1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                      wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, ko)
                      var fragB0 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, ko)
                      c00 = wmmaMmaNative(fragB0, fragA0, c00)
                      c10 = wmmaMmaNative(fragB0, fragA1, c10)
                      var fragB1 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragB1, addr sX[0], bRowOff1, ko)
                      c01 = wmmaMmaNative(fragB1, fragA0, c01)
                      c11 = wmmaMmaNative(fragB1, fragA1, c11)
                    stepK2(0); stepK2(16); stepK2(32); stepK2(48)
                  else:
                    template stepK1(ko: static int) =
                      var fragA0 {.noinit.}: HippoWmmaTileFrag
                      var fragA1 {.noinit.}: HippoWmmaTileFrag
                      var fragB0 {.noinit.}: HippoWmmaTileFrag
                      wmmaLoadTile16Swz64(fragA0, addr sW[0], aRowOff0, ko)
                      wmmaLoadTile16Swz64(fragA1, addr sW[0], aRowOff0 + 16, ko)
                      wmmaLoadTile16Swz64(fragB0, addr sX[0], bRowOff, ko)
                      c00 = wmmaMmaNative(fragB0, fragA0, c00)
                      c10 = wmmaMmaNative(fragB0, fragA1, c10)
                    stepK1(0); stepK1(16); stepK1(32); stepK1(48)
                hippoSyncthreads()
            runSubQ6Dn(0, 0'u32, 16'u32, kBase)
            runSubQ6Dn(1, 32'u32, 48'u32, kBase + 64'i32)
            kBase = kBase + 128'i32

        # 0-shuffle epilogue aliasing dead sX[128 * 64] (exact 16,384 B fit for 128 tokens x 64 BF16 rows).
        block:
          const EpStride64 = 64
          let eTid = cint(threadIdx.x)
          let eWarp = eTid shr 5'i32
          let eLane = eTid and 31'i32
          let eWm = eWarp shr 2'i32
          let eWn = eWarp and 3'i32
          if activeWarp:
            let gE = eLane shr 2'i32
            let t2 = (eLane and 3'i32) shl 1'i32
            let cBase0 = eWm * 32'i32 + t2
            let cBase1 = cBase0 + 16'i32
            template stDnNat(v0, v1: HippoWmmaFloat8, tokB: cint) =
              let lt0 = tokB + gE
              let lt1 = lt0 + 8'i32
              if lt0 < pLen:
                let wt = sWeight[lt0]
                cast[ptr uint32](addr sX[int(lt0) * EpStride64 + int(cBase0)])[] =
                  wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v0, 0), wt * hippoWmmaGetF32(v0, 1))
                cast[ptr uint32](addr sX[int(lt0) * EpStride64 + int(cBase0 + 8'i32)])[] =
                  wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v0, 4), wt * hippoWmmaGetF32(v0, 5))
                cast[ptr uint32](addr sX[int(lt0) * EpStride64 + int(cBase1)])[] =
                  wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v1, 0), wt * hippoWmmaGetF32(v1, 1))
                cast[ptr uint32](addr sX[int(lt0) * EpStride64 + int(cBase1 + 8'i32)])[] =
                  wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v1, 4), wt * hippoWmmaGetF32(v1, 5))
              if lt1 < pLen:
                let wt = sWeight[lt1]
                cast[ptr uint32](addr sX[int(lt1) * EpStride64 + int(cBase0)])[] =
                  wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v0, 2), wt * hippoWmmaGetF32(v0, 3))
                cast[ptr uint32](addr sX[int(lt1) * EpStride64 + int(cBase0 + 8'i32)])[] =
                  wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v0, 6), wt * hippoWmmaGetF32(v0, 7))
                cast[ptr uint32](addr sX[int(lt1) * EpStride64 + int(cBase1)])[] =
                  wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v1, 2), wt * hippoWmmaGetF32(v1, 3))
                cast[ptr uint32](addr sX[int(lt1) * EpStride64 + int(cBase1 + 8'i32)])[] =
                  wmmaPackBf16PairDev(wt * hippoWmmaGetF32(v1, 6), wt * hippoWmmaGetF32(v1, 7))
            stDnNat(c00, c10, eWn * 16'i32)
            if activeWarp1:
              stDnNat(c01, c11, eWn * 16'i32 + 64'i32)
          hippoSyncthreads()
          let cOff = (eTid and 7'i32) * 8'i32
          let tOff = eTid shr 3'i32
          var pass = 0'i32
          while pass < 4'i32:
            let lt = pass * 32'i32 + tOff
            if lt < pLen:
              let op = sPair[lt]
              let lo = cast[ptr uint64](addr sX[int(lt) * EpStride64 + int(cOff)])[]
              let hi = cast[ptr uint64](addr sX[int(lt) * EpStride64 + int(cOff) + 4])[]
              wmmaStore16BNtDev(addr dst[int64(op) * int64(outRows) + int64(rowBase + cOff)], lo, hi)
            pass = pass + 1'i32

    defineMoeDownFlat64x128Pair(moeDownFlat64x128PairQ4KKernel, 4)
    defineMoeDownFlat64x128Pair(moeDownFlat64x128PairQ5KKernel, 5)
    defineMoeDownFlat64x128Pair(moeDownFlat64x128PairQ6KKernel, 6)
  {.pop.}

  defineMoeDownFlatQ4K(moeDownFlat32PairQ4KKernel, WmmaBn32)
  defineMoeDownFlatQ4K(moeDownFlat64PairQ4KKernel, WmmaBn64)
  defineMoeDownFlatQ5K(moeDownFlat32PairQ5KKernel, WmmaBn32)
  defineMoeDownFlatQ5K(moeDownFlat64PairQ5KKernel, WmmaBn64)
  defineMoeDownFlatQ6K(moeDownFlat32PairQ6KKernel, WmmaBn32)
  defineMoeDownFlatQ6K(moeDownFlat64PairQ6KKernel, WmmaBn64)

  template defineMoeDownFlatIQ4XS(procName: untyped, tileBn: static int) =
    proc procName(pairOut, interData: ptr cfloat, downExps: ptr uint8,
                  weightsData: ptr cfloat,
                  countsData, offsetsData, tilesData, pairsData: ptr int32,
                  expertCols, outRows, topK: cint,
                  downSliceBytes: int64) {.hippoGlobal.} =
      ## 256T Flat-tile 64x{32,64} Coal4 + 256-col hdr hoist non-atomic MoE Down IQ4_XS.
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[tileBn * WmmaStride64, uint16]
      var sPair {.hippoShared.}: array[tileBn, cint]
      var sWeight {.hippoShared.}: array[tileBn, cfloat]

      let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
      if tp < 0'i32: return
      let eidx = tp shr 16'i32
      let pStart = tp and 0xFFFF'i32
      let cnt = cast[ptr UncheckedArray[int32]](countsData)[eidx]
      let pLen = min(tileBn.cint, cnt - pStart)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32

      let rowBase = cint(blockIdx.x) * WmmaBm.cint
      let wLr = tid shr 2'i32
      let wQ4 = tid and 3'i32
      let gRow = rowBase + wLr
      let xLocalTok = tid shr 3'i32
      let xColOff = (tid and 7'i32) * 8'i32

      let baseOff = cast[ptr UncheckedArray[int32]](offsetsData)[eidx]
      let pairs = cast[ptr UncheckedArray[int32]](pairsData)
      let dw = cast[ptr UncheckedArray[uint8]](addr cast[ptr UncheckedArray[uint8]](downExps)[int64(eidx) * downSliceBytes])
      when declared(hippoLoadU64):
        let interU8 = cast[ptr UncheckedArray[uint8]](interData)
      else:
        let interU16 = cast[ptr UncheckedArray[uint16]](interData)
      let weights = cast[ptr UncheckedArray[cfloat]](weightsData)
      let dst = cast[ptr UncheckedArray[uint16]](pairOut)

      if tid < tileBn.cint:
        if tid < pLen:
          let p = pairs[baseOff + pStart + tid]
          let fp = (p shr 8'i32) * topK + (p and 0xFF'i32)
          sPair[tid] = fp
          sWeight[tid] = weights[fp]
        else:
          sPair[tid] = -1'i32
          sWeight[tid] = 0.0'f32
      hippoSyncthreads()

      let myPair = if xLocalTok < pLen: baseOff + pStart + xLocalTok else: -1'i32
      let activeWarp = (warpN == 0'i32) or (pLen > 16'i32)
      let bRowBase = int(warpN * 16'i32 + lane16) * WmmaStride64
      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64
      var c0 = hippoWmmaZeroF32()
      when tileBn == WmmaBn64:
        let myPair1 = if xLocalTok + 32'i32 < pLen: baseOff + pStart + xLocalTok + 32'i32 else: -1'i32
        let hasHi = pLen > 32'i32
        let activeWarp1 = (warpN == 0'i32 and pLen > 32'i32) or (pLen > 48'i32)
        let bRowBase1 = int(warpN * 16'i32 + 32'i32 + lane16) * WmmaStride64
        var c1 = hippoWmmaZeroF32()

      let nBlocks = expertCols div 256'i32
      let rowStride = int64(nBlocks) * 136'i64
      let oLo = int(wLr) * WmmaStride64 + int(wQ4) * 16
      let qSubBit = wQ4 shr 1'i32
      let sh = uint32((wQ4 and 1'i32) * 4'i32)
      let iqLut = iq4nlLut(uint8(lane and 15'i32))
      let inBounds = gRow < outRows
      let gRowSafe = if inBounds: gRow else: 0'i32

      var kBase = 0'i32
      while kBase < expertCols:
        let blk = kBase shr 8'i32
        let bs = int64(gRowSafe) * rowStride + int64(blk) * 136'i64
        when declared(hippoLoadU64):
          let hdr = hippoLoadU64(addr dw[bs])
        else:
          let hdr = uint64(hippoLoadU32(addr dw[bs])) or (uint64(hippoLoadU32(addr dw[bs + 4'i64])) shl 32'u64)

        template runSp(sp: static int) =
          block:
            let ib = cint(sp * 2) + qSubBit
            let dl = if inBounds: iq4xsScaleFromHdr(hdr, ib) else: 0.0'f32
            let qb = bs + 8'i64 + int64(ib * 16'i32)
            template uIq4(qw: uint32, off: int) =
              wmmaStoreHalf4U64(sW, oLo + off,
                dl * shfl(iqLut, cint((qw shr sh) and 0x0F'u32)),
                dl * shfl(iqLut, cint(((qw shr 8'u32) shr sh) and 0x0F'u32)),
                dl * shfl(iqLut, cint(((qw shr 16'u32) shr sh) and 0x0F'u32)),
                dl * shfl(iqLut, cint(((qw shr 24'u32) shr sh) and 0x0F'u32)))
            when declared(hippoLoadU64):
              block:
                let q64a = hippoLoadU64(addr dw[qb])
                uIq4(uint32(q64a and 0xFFFFFFFF'u64), 0); uIq4(uint32(q64a shr 32'u64), 4)
              block:
                let q64b = hippoLoadU64(addr dw[qb + 8'i64])
                uIq4(uint32(q64b and 0xFFFFFFFF'u64), 8); uIq4(uint32(q64b shr 32'u64), 12)
            else:
              uIq4(hippoLoadU32(addr dw[qb]), 0); uIq4(hippoLoadU32(addr dw[qb + 4'i64]), 4)
              uIq4(hippoLoadU32(addr dw[qb + 8'i64]), 8); uIq4(hippoLoadU32(addr dw[qb + 12'i64]), 12)

            let xDstBase = int(xLocalTok) * WmmaStride64 + int(xColOff)
            if myPair >= 0'i32:
              let xSrc = myPair * expertCols + kBase + cint(sp * 64) + xColOff
              when declared(hippoLoadU64):
                wmmaDevMemcpy(addr sX[xDstBase], addr interU8[int64(xSrc) * 2'i64], 16.csize_t)
              else:
                for j in 0 ..< 8: sX[xDstBase + j] = interU16[xSrc + cint(j)]
            elif xLocalTok < 16'i32 or pLen > 16'i32:
              cast[ptr uint64](addr sX[xDstBase + 0])[] = 0'u64
              cast[ptr uint64](addr sX[xDstBase + 4])[] = 0'u64
            when tileBn == WmmaBn64:
              if hasHi:
                let xDstBase1 = int(xLocalTok + 32'i32) * WmmaStride64 + int(xColOff)
                if myPair1 >= 0'i32:
                  let xSrc = myPair1 * expertCols + kBase + cint(sp * 64) + xColOff
                  when declared(hippoLoadU64):
                    wmmaDevMemcpy(addr sX[xDstBase1], addr interU8[int64(xSrc) * 2'i64], 16.csize_t)
                  else:
                    for j in 0 ..< 8: sX[xDstBase1 + j] = interU16[xSrc + cint(j)]
                elif xLocalTok < 16'i32 or pLen > 48'i32:
                  cast[ptr uint64](addr sX[xDstBase1 + 0])[] = 0'u64
                  cast[ptr uint64](addr sX[xDstBase1 + 4])[] = 0'u64
            hippoSyncthreads()

            if activeWarp:
              let bTile = int(warpN * 16'i32) * WmmaStride64
              let aTile = int(warpM * 16'i32) * WmmaStride64
              when tileBn == WmmaBn64:
                let bTile1 = int(warpN * 16'i32 + 32'i32) * WmmaStride64
              template stepK(kOff: static int) =
                var fragB {.noinit.}: HippoWmmaTileFrag
                var fragA {.noinit.}: HippoWmmaTileFrag
                wmmaLoadTile16(fragB, addr sX[bTile + kOff], WmmaStride64, lane16)
                wmmaLoadTile16(fragA, addr sW[aTile + kOff], WmmaStride64, lane16)
                c0 = wmmaMmaNative(fragB, fragA, c0)
                when tileBn == WmmaBn64:
                  if activeWarp1:
                    var fragB1 {.noinit.}: HippoWmmaTileFrag
                    wmmaLoadTile16(fragB1, addr sX[bTile1 + kOff], WmmaStride64, lane16)
                    c1 = wmmaMmaNative(fragB1, fragA, c1)
              stepK(0); stepK(16); stepK(32); stepK(48)
            hippoSyncthreads()

        runSp(0); runSp(1); runSp(2); runSp(3)
        kBase = kBase + 256'i32

      if activeWarp:
        wmmaFinalizeAcc(c0)
        when tileBn == WmmaBn64:
          if activeWarp1:
            wmmaFinalizeAcc(c1)
      let r = rowBase + warpM * 16'i32 + lane16
      if r < outRows and activeWarp:
        let tokBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tokBase + cint(i * 2)
          if lt < pLen:
            let outPair = sPair[lt]
            let v = sWeight[lt] * hippoWmmaGetF32(c0, i)
            let u = cast[uint32](v)
            dst[outPair * outRows + r] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
        when tileBn == WmmaBn64:
          if activeWarp1:
            let tokBase1 = warpN * 16'i32 + 32'i32 + laneHi
            for i in 0 ..< 8:
              let lt = tokBase1 + cint(i * 2)
              if lt < pLen:
                let outPair = sPair[lt]
                let v = sWeight[lt] * hippoWmmaGetF32(c1, i)
                let u = cast[uint32](v)
                dst[outPair * outRows + r] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)

  defineMoeDownFlatIQ4XS(moeDownFlat32PairIQ4XSKernel, WmmaBn32)
  defineMoeDownFlatIQ4XS(moeDownFlat64PairIQ4XSKernel, WmmaBn64)

  proc moeReduceTopKBF16Vec4Kernel(dstOut, pairOut, loraDown: ptr cfloat,
                                    outRows, topK: cint) {.hippoGlobal.} =
    ## Zero-div block-per-token vectorized BF16 reduction of [seqLen, topK, outRows] (+ optional FP32 loraDown) -> FP32 [seqLen, outRows].
    let tok = cint(blockIdx.y)
    let r = (cint(blockIdx.x) * 256'i32 + cint(threadIdx.x)) * 4'i32
    if r >= outRows:
      return
    var s0 = 0.0'f32; var s1 = 0.0'f32; var s2 = 0.0'f32; var s3 = 0.0'f32
    when declared(hippoLoadU64):
      let pU8 = cast[ptr UncheckedArray[uint8]](pairOut)
      var k = 0'i32
      while k < topK:
        let q = hippoLoadU64(addr pU8[int64((tok * topK + k) * outRows + r) * 2'i64])
        let u0 = uint32(q and 0xFFFFFFFF'u64)
        let u1 = uint32(q shr 32'u64)
        s0 = s0 + cast[cfloat](u0 shl 16'u32)
        s1 = s1 + cast[cfloat](u0 and 0xFFFF0000'u32)
        s2 = s2 + cast[cfloat](u1 shl 16'u32)
        s3 = s3 + cast[cfloat](u1 and 0xFFFF0000'u32)
        k = k + 1'i32
    else:
      let pU16 = cast[ptr UncheckedArray[uint16]](pairOut)
      var k = 0'i32
      while k < topK:
        let b = (tok * topK + k) * outRows + r
        s0 = s0 + cast[cfloat](uint32(pU16[b + 0]) shl 16'u32)
        s1 = s1 + cast[cfloat](uint32(pU16[b + 1]) shl 16'u32)
        s2 = s2 + cast[cfloat](uint32(pU16[b + 2]) shl 16'u32)
        s3 = s3 + cast[cfloat](uint32(pU16[b + 3]) shl 16'u32)
        k = k + 1'i32
    let d = cast[ptr UncheckedArray[cfloat]](dstOut)
    let ob = tok * outRows + r
    if loraDown != nil:
      let ld = cast[ptr UncheckedArray[cfloat]](loraDown)
      s0 = s0 + ld[ob + 0]; s1 = s1 + ld[ob + 1]; s2 = s2 + ld[ob + 2]; s3 = s3 + ld[ob + 3]
    d[ob + 0] = s0; d[ob + 1] = s1; d[ob + 2] = s2; d[ob + 3] = s3

  proc moeReduceTopKWithShGate2048Kernel(
      dstOut, pairOut, shOutFp16, inpFp16, gateW, loraDown: ptr cfloat,
      topK, outFp16Flag: cint) {.hippoGlobal.} =
    ## Fused TopK BF16 pair reduction + Shared Expert sigmoid(dot(xF16, gateW)) * shOutF16 (+ optional FP32 loraDown) for nEmb == 2048.
    var sWarp {.hippoShared.}: array[8, cfloat]
    let tok = cint(blockIdx.x)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let x16 = cast[ptr UncheckedArray[uint16]](inpFp16)
    let gw = cast[ptr UncheckedArray[cfloat]](gateW)
    let base = tok * 2048'i32
    let i0 = tid * 4'i32
    let i1 = i0 + 1024'i32
    var b0, b1, b2, b3, b4, b5, b6, b7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr gw[i0], b0, b1, b2, b3)
      hippoLoadF32x4(addr gw[i1], b4, b5, b6, b7)
    else:
      b0 = gw[i0]; b1 = gw[i0 + 1'i32]; b2 = gw[i0 + 2'i32]; b3 = gw[i0 + 3'i32]
      b4 = gw[i1]; b5 = gw[i1 + 1'i32]; b6 = gw[i1 + 2'i32]; b7 = gw[i1 + 3'i32]
    let px0 = cast[ptr uint64](addr x16[base + i0])[]
    let px1 = cast[ptr uint64](addr x16[base + i1])[]
    var dot = hippoFmaf(hippoHalfToFloat(uint16(px0 and 0xFFFF'u64)), b0,
              hippoFmaf(hippoHalfToFloat(uint16((px0 shr 16'u64) and 0xFFFF'u64)), b1,
              hippoFmaf(hippoHalfToFloat(uint16((px0 shr 32'u64) and 0xFFFF'u64)), b2,
              hippoFmaf(hippoHalfToFloat(uint16(px0 shr 48'u64)), b3,
              hippoFmaf(hippoHalfToFloat(uint16(px1 and 0xFFFF'u64)), b4,
              hippoFmaf(hippoHalfToFloat(uint16((px1 shr 16'u64) and 0xFFFF'u64)), b5,
              hippoFmaf(hippoHalfToFloat(uint16((px1 shr 32'u64) and 0xFFFF'u64)), b6,
                        hippoHalfToFloat(uint16(px1 shr 48'u64)) * b7)))))))
    dot = warpReduceSum(dot)
    if lane == 0'i32:
      sWarp[warpId] = dot
    hippoSyncthreads()
    let tot = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) +
              (sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7])
    let scale = 1.0'f32 / (1.0'f32 + hippoExpf(-tot))

    let sh16 = cast[ptr UncheckedArray[uint16]](shOutFp16)
    let ps0 = cast[ptr uint64](addr sh16[base + i0])[]
    let ps1 = cast[ptr uint64](addr sh16[base + i1])[]
    var s0 = hippoHalfToFloat(uint16(ps0 and 0xFFFF'u64)) * scale
    var s1 = hippoHalfToFloat(uint16((ps0 shr 16'u64) and 0xFFFF'u64)) * scale
    var s2 = hippoHalfToFloat(uint16((ps0 shr 32'u64) and 0xFFFF'u64)) * scale
    var s3 = hippoHalfToFloat(uint16(ps0 shr 48'u64)) * scale
    var s4 = hippoHalfToFloat(uint16(ps1 and 0xFFFF'u64)) * scale
    var s5 = hippoHalfToFloat(uint16((ps1 shr 16'u64) and 0xFFFF'u64)) * scale
    var s6 = hippoHalfToFloat(uint16((ps1 shr 32'u64) and 0xFFFF'u64)) * scale
    var s7 = hippoHalfToFloat(uint16(ps1 shr 48'u64)) * scale

    when declared(hippoLoadU64):
      let pU8 = cast[ptr UncheckedArray[uint8]](pairOut)
      var k = 0'i32
      while k < topK:
        let pBase = int64((tok * topK + k) * 2048'i32) * 2'i64
        let q0 = hippoLoadU64(addr pU8[pBase + int64(i0) * 2'i64])
        let q1 = hippoLoadU64(addr pU8[pBase + int64(i1) * 2'i64])
        let u0 = uint32(q0 and 0xFFFFFFFF'u64); let u1 = uint32(q0 shr 32'u64)
        let u2 = uint32(q1 and 0xFFFFFFFF'u64); let u3 = uint32(q1 shr 32'u64)
        s0 = s0 + cast[cfloat](u0 shl 16'u32); s1 = s1 + cast[cfloat](u0 and 0xFFFF0000'u32)
        s2 = s2 + cast[cfloat](u1 shl 16'u32); s3 = s3 + cast[cfloat](u1 and 0xFFFF0000'u32)
        s4 = s4 + cast[cfloat](u2 shl 16'u32); s5 = s5 + cast[cfloat](u2 and 0xFFFF0000'u32)
        s6 = s6 + cast[cfloat](u3 shl 16'u32); s7 = s7 + cast[cfloat](u3 and 0xFFFF0000'u32)
        k = k + 1'i32
    else:
      let pU16 = cast[ptr UncheckedArray[uint16]](pairOut)
      var k = 0'i32
      while k < topK:
        let pb = (tok * topK + k) * 2048'i32
        s0 = s0 + cast[cfloat](uint32(pU16[pb + i0 + 0'i32]) shl 16'u32)
        s1 = s1 + cast[cfloat](uint32(pU16[pb + i0 + 1'i32]) shl 16'u32)
        s2 = s2 + cast[cfloat](uint32(pU16[pb + i0 + 2'i32]) shl 16'u32)
        s3 = s3 + cast[cfloat](uint32(pU16[pb + i0 + 3'i32]) shl 16'u32)
        s4 = s4 + cast[cfloat](uint32(pU16[pb + i1 + 0'i32]) shl 16'u32)
        s5 = s5 + cast[cfloat](uint32(pU16[pb + i1 + 1'i32]) shl 16'u32)
        s6 = s6 + cast[cfloat](uint32(pU16[pb + i1 + 2'i32]) shl 16'u32)
        s7 = s7 + cast[cfloat](uint32(pU16[pb + i1 + 3'i32]) shl 16'u32)
        k = k + 1'i32

    if loraDown != nil:
      let ld = cast[ptr UncheckedArray[cfloat]](loraDown)
      var l0, l1, l2, l3, l4, l5, l6, l7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr ld[base + i0], l0, l1, l2, l3)
        hippoLoadF32x4(addr ld[base + i1], l4, l5, l6, l7)
      else:
        l0 = ld[base + i0]; l1 = ld[base + i0 + 1'i32]; l2 = ld[base + i0 + 2'i32]; l3 = ld[base + i0 + 3'i32]
        l4 = ld[base + i1]; l5 = ld[base + i1 + 1'i32]; l6 = ld[base + i1 + 2'i32]; l7 = ld[base + i1 + 3'i32]
      s0 = s0 + l0; s1 = s1 + l1; s2 = s2 + l2; s3 = s3 + l3
      s4 = s4 + l4; s5 = s5 + l5; s6 = s6 + l6; s7 = s7 + l7

    if outFp16Flag != 0'i32:
      let d16 = cast[ptr UncheckedArray[uint16]](dstOut)
      cast[ptr uint64](addr d16[base + i0])[] = wmmaPackHalf4Dev(s0, s1, s2, s3)
      cast[ptr uint64](addr d16[base + i1])[] = wmmaPackHalf4Dev(s4, s5, s6, s7)
    else:
      let d = cast[ptr UncheckedArray[cfloat]](dstOut)
      wmmaStoreF32x4Dev(addr d[base + i0], s0, s1, s2, s3)
      wmmaStoreF32x4Dev(addr d[base + i1], s4, s5, s6, s7)

  proc moeReduceShGateHcCombineNorm2048Bf16Kernel(
      xnOut, resHcOut, resHcIn, pairOut, shOutFp16, inpFp16, gateW, inject, normW, loraDown: ptr cfloat,
      hc, topK: cint, eps: cfloat) {.hippoGlobal.} =
    ## Opt #103/#202: Coalesced 128-bit NT fused TopK BF16 pair reduction (2x prefetched) + fast-sigmoid Shared Expert gate (+ optional FP32 loraDown) + BF16 HC combine + 5-barrier RMSNorm2048.
    var sWarp {.hippoShared.}: array[40, cfloat]
    let tok = cint(blockIdx.x)
    let tid = cint(threadIdx.x)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let i0 = tid * 8'i32
    let base = tok * 2048'i32 + i0
    let x16 = cast[ptr UncheckedArray[uint16]](inpFp16)
    let gw = cast[ptr UncheckedArray[cfloat]](gateW)

    var b0, b1, b2, b3, b4, b5, b6, b7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr gw[i0], b0, b1, b2, b3)
      hippoLoadF32x4(addr gw[i0 + 4'i32], b4, b5, b6, b7)
    else:
      b0 = gw[i0]; b1 = gw[i0 + 1'i32]; b2 = gw[i0 + 2'i32]; b3 = gw[i0 + 3'i32]
      b4 = gw[i0 + 4'i32]; b5 = gw[i0 + 5'i32]; b6 = gw[i0 + 6'i32]; b7 = gw[i0 + 7'i32]
    var xt {.noinit.}: WmmaX16Dev
    wmmaLoad16BNtDev(addr xt, addr x16[base])
    let xp = cast[ptr UncheckedArray[uint16]](addr xt)
    var dot = hippoFmaf(hippoHalfToFloat(xp[0]), b0,
              hippoFmaf(hippoHalfToFloat(xp[1]), b1,
              hippoFmaf(hippoHalfToFloat(xp[2]), b2,
              hippoFmaf(hippoHalfToFloat(xp[3]), b3,
              hippoFmaf(hippoHalfToFloat(xp[4]), b4,
              hippoFmaf(hippoHalfToFloat(xp[5]), b5,
              hippoFmaf(hippoHalfToFloat(xp[6]), b6, hippoHalfToFloat(xp[7]) * b7)))))))
    dot = wmmaWarpAllReduceSumSwizzleDev(dot)
    if lane == 0'i32:
      sWarp[warpId] = dot
    hippoSyncthreads()
    let tot = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) +
              (sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7])
    let scale = wmmaFastSigmoidDev(tot)

    let sh16 = cast[ptr UncheckedArray[uint16]](shOutFp16)
    var st {.noinit.}: WmmaX16Dev
    wmmaLoad16BNtDev(addr st, addr sh16[base])
    let sp = cast[ptr UncheckedArray[uint16]](addr st)
    var s0 = hippoHalfToFloat(sp[0]) * scale
    var s1 = hippoHalfToFloat(sp[1]) * scale
    var s2 = hippoHalfToFloat(sp[2]) * scale
    var s3 = hippoHalfToFloat(sp[3]) * scale
    var s4 = hippoHalfToFloat(sp[4]) * scale
    var s5 = hippoHalfToFloat(sp[5]) * scale
    var s6 = hippoHalfToFloat(sp[6]) * scale
    var s7 = hippoHalfToFloat(sp[7]) * scale

    let p16 = cast[ptr UncheckedArray[uint16]](pairOut)
    var k = 0'i32
    while k + 1'i32 < topK:
      var pt0 {.noinit.}: WmmaX16Dev
      var pt1 {.noinit.}: WmmaX16Dev
      wmmaLoad16BNtDev(addr pt0, addr p16[(tok * topK + k) * 2048'i32 + i0])
      wmmaLoad16BNtDev(addr pt1, addr p16[(tok * topK + k + 1'i32) * 2048'i32 + i0])
      let pp0 = cast[ptr UncheckedArray[uint16]](addr pt0)
      let pp1 = cast[ptr UncheckedArray[uint16]](addr pt1)
      s0 = s0 + wmmaBf16ToF32Dev(pp0[0]) + wmmaBf16ToF32Dev(pp1[0])
      s1 = s1 + wmmaBf16ToF32Dev(pp0[1]) + wmmaBf16ToF32Dev(pp1[1])
      s2 = s2 + wmmaBf16ToF32Dev(pp0[2]) + wmmaBf16ToF32Dev(pp1[2])
      s3 = s3 + wmmaBf16ToF32Dev(pp0[3]) + wmmaBf16ToF32Dev(pp1[3])
      s4 = s4 + wmmaBf16ToF32Dev(pp0[4]) + wmmaBf16ToF32Dev(pp1[4])
      s5 = s5 + wmmaBf16ToF32Dev(pp0[5]) + wmmaBf16ToF32Dev(pp1[5])
      s6 = s6 + wmmaBf16ToF32Dev(pp0[6]) + wmmaBf16ToF32Dev(pp1[6])
      s7 = s7 + wmmaBf16ToF32Dev(pp0[7]) + wmmaBf16ToF32Dev(pp1[7])
      k = k + 2'i32
    if k < topK:
      var pt {.noinit.}: WmmaX16Dev
      wmmaLoad16BNtDev(addr pt, addr p16[(tok * topK + k) * 2048'i32 + i0])
      let pp = cast[ptr UncheckedArray[uint16]](addr pt)
      s0 = s0 + wmmaBf16ToF32Dev(pp[0]); s1 = s1 + wmmaBf16ToF32Dev(pp[1])
      s2 = s2 + wmmaBf16ToF32Dev(pp[2]); s3 = s3 + wmmaBf16ToF32Dev(pp[3])
      s4 = s4 + wmmaBf16ToF32Dev(pp[4]); s5 = s5 + wmmaBf16ToF32Dev(pp[5])
      s6 = s6 + wmmaBf16ToF32Dev(pp[6]); s7 = s7 + wmmaBf16ToF32Dev(pp[7])

    if loraDown != nil:
      let ld = cast[ptr UncheckedArray[cfloat]](loraDown)
      var l0, l1, l2, l3, l4, l5, l6, l7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr ld[base], l0, l1, l2, l3)
        hippoLoadF32x4(addr ld[base + 4'i32], l4, l5, l6, l7)
      else:
        l0 = ld[base]; l1 = ld[base + 1'i32]; l2 = ld[base + 2'i32]; l3 = ld[base + 3'i32]
        l4 = ld[base + 4'i32]; l5 = ld[base + 5'i32]; l6 = ld[base + 6'i32]; l7 = ld[base + 7'i32]
      s0 = s0 + l0; s1 = s1 + l1; s2 = s2 + l2; s3 = s3 + l3
      s4 = s4 + l4; s5 = s5 + l5; s6 = s6 + l6; s7 = s7 + l7

    let injArr = cast[ptr UncheckedArray[cfloat]](inject)
    let wArr = cast[ptr UncheckedArray[cfloat]](normW)
    let rIn16 = cast[ptr UncheckedArray[uint16]](resHcIn)
    let rOut16 = cast[ptr UncheckedArray[uint16]](resHcOut)
    let xOut16 = cast[ptr UncheckedArray[uint16]](xnOut)

    var c = 0'i32
    while c < hc:
      let wInj = 2.0'f32 * wmmaFastSigmoidDev(injArr[tok * hc + c])
      let hcBase = (tok * hc + c) * 2048'i32 + i0
      let wBase = c * 2048'i32 + i0
      var rt {.noinit.}: WmmaX16Dev
      wmmaLoad16BNtDev(addr rt, addr rIn16[hcBase])
      let rp = cast[ptr UncheckedArray[uint16]](addr rt)
      let v0 = hippoFmaf(wInj, s0, wmmaBf16ToF32Dev(rp[0]))
      let v1 = hippoFmaf(wInj, s1, wmmaBf16ToF32Dev(rp[1]))
      let v2 = hippoFmaf(wInj, s2, wmmaBf16ToF32Dev(rp[2]))
      let v3 = hippoFmaf(wInj, s3, wmmaBf16ToF32Dev(rp[3]))
      let v4 = hippoFmaf(wInj, s4, wmmaBf16ToF32Dev(rp[4]))
      let v5 = hippoFmaf(wInj, s5, wmmaBf16ToF32Dev(rp[5]))
      let v6 = hippoFmaf(wInj, s6, wmmaBf16ToF32Dev(rp[6]))
      let v7 = hippoFmaf(wInj, s7, wmmaBf16ToF32Dev(rp[7]))
      wmmaStore16BNtDev(addr rOut16[hcBase],
                        wmmaPackBf16x4Dev(v0, v1, v2, v3),
                        wmmaPackBf16x4Dev(v4, v5, v6, v7))
      let sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
               hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
      let ws = wmmaWarpAllReduceSumSwizzleDev(sq)
      let swOff = (1'i32 + (c and 3'i32)) * 8'i32
      if c >= 4'i32:
        hippoSyncthreads()
      if lane == 0'i32:
        sWarp[swOff + warpId] = ws
      hippoSyncthreads()
      let sqTot = (sWarp[swOff + 0] + sWarp[swOff + 1] + sWarp[swOff + 2] + sWarp[swOff + 3]) +
                  (sWarp[swOff + 4] + sWarp[swOff + 5] + sWarp[swOff + 6] + sWarp[swOff + 7])
      let invRms = hippoRsqrtf(sqTot * (1.0'f32 / 2048.0'f32) + eps)
      var nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr wArr[wBase], nw0, nw1, nw2, nw3)
        hippoLoadF32x4(addr wArr[wBase + 4'i32], nw4, nw5, nw6, nw7)
      else:
        nw0 = wArr[wBase]; nw1 = wArr[wBase + 1'i32]
        nw2 = wArr[wBase + 2'i32]; nw3 = wArr[wBase + 3'i32]
        nw4 = wArr[wBase + 4'i32]; nw5 = wArr[wBase + 5'i32]
        nw6 = wArr[wBase + 6'i32]; nw7 = wArr[wBase + 7'i32]
      wmmaStore16BNtDev(addr xOut16[hcBase],
                        wmmaPackHalf4Dev(v0 * invRms * nw0, v1 * invRms * nw1, v2 * invRms * nw2, v3 * invRms * nw3),
                        wmmaPackHalf4Dev(v4 * invRms * nw4, v5 * invRms * nw5, v6 * invRms * nw6, v7 * invRms * nw7))
      c = c + 1'i32

var gMoeCuCount = -1

proc getMoeCuCount(): int =
  ## Return cached active GPU compute unit count for MoE tile dispatch heuristics.
  when HippoRuntime in ["HIP", "CUDA"]:
    if gMoeCuCount <= 0:
      gMoeCuCount = max(1, hippoDeviceInfo().cuCount)
    gMoeCuCount
  else:
    1

proc canMoePrefillFlatWithShGate*(gateExps, upExps, downExps: GpuQuantMatrix,
                                  nExperts, topK, seqLen,
                                  pairOutBytes, activeBufBytes: int): bool =
  ## Return true when gpuMoePrefillGrouped will dispatch the flat-tile WMMA path supporting fused nEmb=2048 shared-gate reduction.
  when HippoWarpSize >= 32 and HasWmma16:
    if not (gpuSupportsSmallWmma16() or (gpuSupportsWmma16() and seqLen >= PrefillWmmaMinSeq)):
      return false
    let guOk = gateExps.qType == upExps.qType and
               (gateExps.qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeIQ4XS]) and
               (gateExps.qType != GgmlTypeQ6K or ((gateExps.nCols div 256) and 1) == 0)
    let dnOk = (downExps.qType == GgmlTypeQ6K and ((downExps.nCols div 256) and 1) == 0) or
               (downExps.qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeIQ4XS])
    if not guOk or not dnOk or nExperts > 512 or downExps.nRows != 2048:
      return false
    let totalPairs = seqLen * topK
    let minWmmaAvg = when HippoRuntime == "CUDA": 1 else: (if gateExps.qType == GgmlTypeQ6K: MoeWmmaMinAvg16 else: 1)
    let flat64MinAvg = when HippoRuntime == "CUDA":
                         if getMoeCuCount() < 32 or nExperts >= 128: 16 else: 24
                       else:
                         if getMoeCuCount() < 32: 16 else: 24
    let useFlat64 = totalPairs >= flat64MinAvg * nExperts
    let tileBn = if useFlat64: WmmaBn64 else: WmmaBn32
    let maxTilesF = totalPairs div tileBn + nExperts
    totalPairs >= minWmmaAvg * nExperts and totalPairs < 65536 and
      (gateExps.nCols and 255) == 0 and (downExps.nCols and 255) == 0 and
      pairOutBytes >= totalPairs * downExps.nRows * sizeof(uint16) and
      activeBufBytes >= maxTilesF * sizeof(int32)
  else:
    discard gateExps; discard upExps; discard downExps
    discard nExperts; discard topK; discard seqLen; discard pairOutBytes; discard activeBufBytes
    false

proc gpuMoePrefillGrouped*(dstOut, interBuf, x, indices, weights: pointer,
                           countsBuf, offsetsBuf, activeBuf, pairsBuf: pointer,
                           gateExps, upExps, downExps: GpuQuantMatrix,
                           nExperts, topK, seqLen: int, stream: HippoStream,
                           pairOutBuf: pointer = nil, pairOutBytes: int = 0,
                           activeBufBytes: int = 0,
                           xFp16: pointer = nil,
                           shOutFp16: pointer = nil, shInpFp16: pointer = nil,
                           shGateW: pointer = nil, outIsFp16 = false,
                           hcXnOut: pointer = nil, hcResOut: pointer = nil,
                           hcResIn: pointer = nil, hcInject: pointer = nil,
                           hcNormW: pointer = nil, hcMult: int = 0,
                           hcEps: float32 = 1e-6'f32,
                           hcCombinedOut: ptr bool = nil,
                           moeGu: GpuMoeLoraBank = default(GpuMoeLoraBank),
                           moeDown: GpuMoeLoraBank = default(GpuMoeLoraBank),
                           loraTmp: pointer = nil,
                           loraGuDelta: pointer = nil): bool =
  ## Run expert-grouped MoE prefill (Q4_K/Q5_K/Q6_K gate/up + down, flat-tile WMMA + optional grouped MoE LoRA, fused shared-gate, and BF16 HC combine+norm).
  let hasMoeGu = moeGu.rank > 0 and moeGu.scale != 0.0'f32 and
                 moeGu.a.devPtr != nil and moeGu.bT.devPtr != nil and
                 loraTmp != nil and loraGuDelta != nil
  let hasMoeDown = moeDown.rank > 0 and moeDown.scale != 0.0'f32 and
                   moeDown.a.devPtr != nil and moeDown.bT.devPtr != nil and
                   loraTmp != nil
  when not HasWmma16:
    discard xFp16; discard shOutFp16; discard shInpFp16; discard shGateW; discard outIsFp16
    discard hcXnOut; discard hcResOut; discard hcResIn; discard hcInject; discard hcNormW
    discard hcMult; discard hcEps; discard hcCombinedOut
    if hasMoeGu or hasMoeDown:
      return false
  when HippoWarpSize >= 32:
    let guOk = gateExps.qType == upExps.qType and
               (gateExps.qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeIQ4XS]) and
               (gateExps.qType != GgmlTypeQ6K or ((gateExps.nCols div 256) and 1) == 0)
    let dnOk = (downExps.qType == GgmlTypeQ6K and ((downExps.nCols div 256) and 1) == 0) or
               (downExps.qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeIQ4XS])
    if not guOk or not dnOk or nExperts > 512:
      return false
    var cPtr = countsBuf; var oPtr = offsetsBuf; var aPtr = activeBuf; var pPtr = pairsBuf; var iPtr = indices
    var ne = nExperts.cint; var tk = topK.cint; var sl = seqLen.cint
    var interPtr = interBuf; var xPtr = x
    var gPtr = gateExps.buf.devPtr; var uPtr = upExps.buf.devPtr
    var nc = gateExps.nCols.cint; var nr = gateExps.nRows.cint
    var gsb = gateExps.sliceBytes.int64; var usb = upExps.sliceBytes.int64
    var dOutPtr = dstOut; var dPtr = downExps.buf.devPtr; var wPtr = weights
    var dnc = downExps.nCols.cint; var dnr = downExps.nRows.cint
    var dsb = downExps.sliceBytes.int64

    when HasWmma16:
      let totalPairs = seqLen * topK
      let minWmmaAvg = when HippoRuntime == "CUDA": 1 else: (if gateExps.qType == GgmlTypeQ6K: MoeWmmaMinAvg16 else: 1)
      let flat64MinAvg = when HippoRuntime == "CUDA":
                           if getMoeCuCount() < 32 or nExperts >= 128: 16 else: 24
                         else:
                           if getMoeCuCount() < 32: 16 else: 24
      let useFlat128 = when HippoRuntime == "CUDA":
                         totalPairs >= 48 * nExperts and
                         not hasMoeGu and not hasMoeDown and
                         xFp16 != nil and
                         (gateExps.qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K]) and
                         (downExps.qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K]) and
                         gateExps.nRows >= 64 and (gateExps.nRows and 63) == 0 and
                         downExps.nRows >= 64 and (downExps.nRows and 63) == 0
                       else:
                         false
      let useFlat64 = (not useFlat128) and (totalPairs >= flat64MinAvg * nExperts)
      let tileBn = if useFlat128: 128 elif useFlat64: WmmaBn64 else: WmmaBn32
      let maxTilesF = totalPairs div tileBn + nExperts
      if (gpuSupportsSmallWmma16() or (gpuSupportsWmma16() and seqLen >= PrefillWmmaMinSeq)) and
         totalPairs >= minWmmaAvg * nExperts and totalPairs < 65536 and
         (gateExps.nCols and 255) == 0 and (downExps.nCols and 255) == 0 and
         pairOutBuf != nil and pairOutBytes >= totalPairs * downExps.nRows * sizeof(uint16) and
         activeBufBytes >= maxTilesF * sizeof(int32) and (downExps.nRows and 3) == 0:
        var bnF = tileBn.cint; var mtF = maxTilesF.cint
        hippoLaunchKernel(moeBuildTilesKernel, gridDim = newDim3(1),
                          blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                          args = hippoArgs(cPtr, oPtr, aPtr, pPtr, iPtr, ne, tk, sl, bnF, mtF))
        var dGuPtr: pointer = nil
        var xFlatPtr = if xFp16 != nil: xFp16 else: xPtr
        if hasMoeGu:
          withStage(psMoeLoraRouted, stream):
            gpuMoeLoraGateUpDeltaGroupedTiles(loraGuDelta, loraTmp, xFlatPtr,
                                              moeGu.a.devPtr, moeGu.bT.devPtr,
                                              cPtr, oPtr, aPtr, pPtr,
                                              moeGu.inDim, moeGu.outDim, moeGu.rank,
                                              tileBn, maxTilesF, moeGu.scale,
                                              xIsFp16 = (xFp16 != nil),
                                              outIsFp16 = true, totalPairs = totalPairs,
                                              indices = iPtr, topK = topK,
                                              stream = stream)
          dGuPtr = loraGuDelta
        let guGridF = newDim3(((gateExps.nRows + WmmaBm - 1) div WmmaBm).uint32, maxTilesF.uint32)
        let dnGridF = newDim3(((downExps.nRows + WmmaBm - 1) div WmmaBm).uint32, maxTilesF.uint32)
        let blk256 = newDim3(256'u32)
        if useFlat128:
          when HippoRuntime == "CUDA":
            let guGrid64 = newDim3((gateExps.nRows div 64).uint32, maxTilesF.uint32)
            case gateExps.qType
            of GgmlTypeQ4K:
              hippoLaunchKernel(moeGateUpFlat64x128ParSkipQ4KF16XKernel, gridDim = guGrid64, blockDim = newDim3(512'u32), stream = stream,
                                args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ5K:
              hippoLaunchKernel(moeGateUpFlat64x128ParSkipQ5KF16XKernel, gridDim = guGrid64, blockDim = newDim3(512'u32), stream = stream,
                                args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ6K:
              hippoLaunchKernel(moeGateUpFlat64x128ParSkipQ6KF16XKernel, gridDim = guGrid64, blockDim = newDim3(512'u32), stream = stream,
                                args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            else:
              return false
        elif useFlat64:
          if xFp16 != nil:
            case gateExps.qType
            of GgmlTypeQ4K:
              when HippoRuntime == "CUDA":
                if gateExps.nRows >= 128 and (gateExps.nRows and 127) == 0:
                  let guGrid128 = newDim3((gateExps.nRows div 128).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat128x64ParSkipQ4KF16XKernel, gridDim = guGrid128, blockDim = newDim3(512'u32), stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                elif gateExps.nRows >= 64 and (gateExps.nRows and 63) == 0:
                  let guGrid64 = newDim3((gateExps.nRows div 64).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat64x64ParSkipQ4KF16XKernel, gridDim = guGrid64, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                else:
                  hippoLaunchKernel(moeGateUpFlat64ParSkipQ4KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
              else:
                hippoLaunchKernel(moeGateUpFlat64ParSkipQ4KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                  args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                   nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ5K:
              when HippoRuntime == "CUDA":
                if gateExps.nRows >= 128 and (gateExps.nRows and 127) == 0:
                  let guGrid128 = newDim3((gateExps.nRows div 128).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat128x64ParSkipQ5KF16XKernel, gridDim = guGrid128, blockDim = newDim3(512'u32), stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                elif gateExps.nRows >= 64 and (gateExps.nRows and 63) == 0:
                  let guGrid64 = newDim3((gateExps.nRows div 64).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat64x64ParSkipQ5KF16XKernel, gridDim = guGrid64, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                else:
                  hippoLaunchKernel(moeGateUpFlat64ParSkipQ5KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
              else:
                hippoLaunchKernel(moeGateUpFlat64ParSkipQ5KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                  args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                   nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ6K:
              hippoLaunchKernel(moeGateUpFlat64ParSkipQ6KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeIQ4XS:
              hippoLaunchKernel(moeGateUpFlat64ParSkipIQ4XSF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            else:
              return false
          else:
            case gateExps.qType
            of GgmlTypeQ4K:
              when HippoRuntime == "CUDA":
                if gateExps.nRows >= 128 and (gateExps.nRows and 127) == 0:
                  let guGrid128 = newDim3((gateExps.nRows div 128).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat128x64ParSkipQ4KKernel, gridDim = guGrid128, blockDim = newDim3(512'u32), stream = stream,
                                    args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                else:
                  hippoLaunchKernel(moeGateUpFlat64ParSkipQ4KKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
              else:
                hippoLaunchKernel(moeGateUpFlat64ParSkipQ4KKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                  args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                   nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ5K:
              hippoLaunchKernel(moeGateUpFlat64ParSkipQ5KKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ6K:
              hippoLaunchKernel(moeGateUpFlat64ParSkipQ6KKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeIQ4XS:
              hippoLaunchKernel(moeGateUpFlat64ParSkipIQ4XSKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            else:
              return false
        else:
          if xFp16 != nil:
            case gateExps.qType
            of GgmlTypeQ4K:
              when HippoRuntime == "CUDA":
                if gateExps.nRows >= 64 and (gateExps.nRows and 63) == 0:
                  let guGrid64 = newDim3((gateExps.nRows div 64).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat64x32ParSkipQ4KF16XKernel, gridDim = guGrid64, blockDim = newDim3(128'u32), stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                else:
                  hippoLaunchKernel(moeGateUpFlat32ParSkipQ4KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
              else:
                hippoLaunchKernel(moeGateUpFlat32ParSkipQ4KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                  args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                   nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ5K:
              when HippoRuntime == "CUDA":
                if gateExps.nRows >= 64 and (gateExps.nRows and 63) == 0:
                  let guGrid64 = newDim3((gateExps.nRows div 64).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat64x32ParSkipQ5KF16XKernel, gridDim = guGrid64, blockDim = newDim3(128'u32), stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                else:
                  hippoLaunchKernel(moeGateUpFlat32ParSkipQ5KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
              else:
                hippoLaunchKernel(moeGateUpFlat32ParSkipQ5KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                  args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                   nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ6K:
              when HippoRuntime == "CUDA":
                if gateExps.nRows >= 64 and (gateExps.nRows and 63) == 0:
                  let guGrid64 = newDim3((gateExps.nRows div 64).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat64x32ParSkipQ6KF16XKernel, gridDim = guGrid64, blockDim = newDim3(128'u32), stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                else:
                  hippoLaunchKernel(moeGateUpFlat32ParSkipQ6KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
              else:
                hippoLaunchKernel(moeGateUpFlat32ParSkipQ6KF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                  args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                   nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeIQ4XS:
              hippoLaunchKernel(moeGateUpFlat32ParSkipIQ4XSF16XKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xFlatPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            else:
              return false
          else:
            case gateExps.qType
            of GgmlTypeQ4K:
              when HippoRuntime == "CUDA":
                if gateExps.nRows >= 128 and (gateExps.nRows and 127) == 0:
                  let guGrid128 = newDim3((gateExps.nRows div 128).uint32, maxTilesF.uint32)
                  hippoLaunchKernel(moeGateUpFlat128x32ParSkipQ4KKernel, gridDim = guGrid128, blockDim = newDim3(512'u32), stream = stream,
                                    args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
                else:
                  hippoLaunchKernel(moeGateUpFlat32ParSkipQ4KKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                    args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                     nc, nr, tk, gsb, usb, dGuPtr))
              else:
                hippoLaunchKernel(moeGateUpFlat32ParSkipQ4KKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                  args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                   nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ5K:
              hippoLaunchKernel(moeGateUpFlat32ParSkipQ5KKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeQ6K:
              hippoLaunchKernel(moeGateUpFlat32ParSkipQ6KKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            of GgmlTypeIQ4XS:
              hippoLaunchKernel(moeGateUpFlat32ParSkipIQ4XSKernel, gridDim = guGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                                 nc, nr, tk, gsb, usb, dGuPtr))
            else:
              return false
        var pairPtr = pairOutBuf
        if useFlat128:
          when HippoRuntime == "CUDA":
            let dnGrid64 = newDim3((downExps.nRows div 64).uint32, maxTilesF.uint32)
            case downExps.qType
            of GgmlTypeQ4K:
              hippoLaunchKernel(moeDownFlat64x128PairQ4KKernel, gridDim = dnGrid64, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            of GgmlTypeQ5K:
              hippoLaunchKernel(moeDownFlat64x128PairQ5KKernel, gridDim = dnGrid64, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            of GgmlTypeQ6K:
              hippoLaunchKernel(moeDownFlat64x128PairQ6KKernel, gridDim = dnGrid64, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            else:
              return false
        elif useFlat64:
          case downExps.qType
          of GgmlTypeQ4K:
            if downExps.nRows >= 256 and (downExps.nRows and 127) == 0:
              let dnGrid128 = newDim3((downExps.nRows div 128).uint32, maxTilesF.uint32)
              hippoLaunchKernel(moeDownFlat128x64PairQ4KKernel, gridDim = dnGrid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            else:
              hippoLaunchKernel(moeDownFlat64PairQ4KKernel, gridDim = dnGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
          of GgmlTypeQ5K:
            if downExps.nRows >= 256 and (downExps.nRows and 127) == 0:
              let dnGrid128 = newDim3((downExps.nRows div 128).uint32, maxTilesF.uint32)
              hippoLaunchKernel(moeDownFlat128x64PairQ5KKernel, gridDim = dnGrid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            else:
              hippoLaunchKernel(moeDownFlat64PairQ5KKernel, gridDim = dnGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
          of GgmlTypeQ6K:
            if downExps.nRows >= 256 and (downExps.nRows and 127) == 0:
              let dnGrid128 = newDim3((downExps.nRows div 128).uint32, maxTilesF.uint32)
              hippoLaunchKernel(moeDownFlat128x64PairQ6KKernel, gridDim = dnGrid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            else:
              hippoLaunchKernel(moeDownFlat64PairQ6KKernel, gridDim = dnGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
          of GgmlTypeIQ4XS:
            hippoLaunchKernel(moeDownFlat64PairIQ4XSKernel, gridDim = dnGridF, blockDim = blk256, stream = stream,
                              args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          else:
            return false
        else:
          case downExps.qType
          of GgmlTypeQ4K:
            if downExps.nRows >= 256 and (downExps.nRows and 127) == 0:
              let dnGrid128 = newDim3((downExps.nRows div 128).uint32, maxTilesF.uint32)
              hippoLaunchKernel(moeDownFlat128x32PairQ4KKernel, gridDim = dnGrid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            else:
              hippoLaunchKernel(moeDownFlat32PairQ4KKernel, gridDim = dnGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
          of GgmlTypeQ5K:
            if downExps.nRows >= 256 and (downExps.nRows and 127) == 0:
              let dnGrid128 = newDim3((downExps.nRows div 128).uint32, maxTilesF.uint32)
              hippoLaunchKernel(moeDownFlat128x32PairQ5KKernel, gridDim = dnGrid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            else:
              hippoLaunchKernel(moeDownFlat32PairQ5KKernel, gridDim = dnGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
          of GgmlTypeQ6K:
            if downExps.nRows >= 256 and (downExps.nRows and 127) == 0:
              let dnGrid128 = newDim3((downExps.nRows div 128).uint32, maxTilesF.uint32)
              hippoLaunchKernel(moeDownFlat128x32PairQ6KKernel, gridDim = dnGrid128, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
            else:
              hippoLaunchKernel(moeDownFlat32PairQ6KKernel, gridDim = dnGridF, blockDim = blk256, stream = stream,
                                args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                                 dnc, dnr, tk, dsb))
          of GgmlTypeIQ4XS:
            hippoLaunchKernel(moeDownFlat32PairIQ4XSKernel, gridDim = dnGridF, blockDim = blk256, stream = stream,
                              args = hippoArgs(pairPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          else:
            return false
        var loraDownPtr: pointer = nil
        if hasMoeDown:
          withStage(psMoeLoraRouted, stream):
            if loraGuDelta != nil:
              loraDownPtr = loraGuDelta
              gpuMoeLoraDownAddGroupedTiles(loraDownPtr, loraTmp, interPtr,
                                            moeDown.a.devPtr, moeDown.bT.devPtr,
                                            cPtr, oPtr, aPtr, pPtr, wPtr,
                                            moeDown.inDim, moeDown.outDim, moeDown.rank,
                                            topK, tileBn, maxTilesF, moeDown.scale,
                                            interIsFp16 = true, indices = iPtr,
                                            seqLen = seqLen, overwriteDst = true,
                                            totalPairs = totalPairs,
                                            stream = stream)
            else:
              gpuMoeLoraDownAddPairsGroupedTiles(pairPtr, loraTmp, interPtr,
                                                 moeDown.a.devPtr, moeDown.bT.devPtr,
                                                 cPtr, oPtr, aPtr, pPtr, wPtr,
                                                 moeDown.inDim, moeDown.outDim, moeDown.rank,
                                                 topK, tileBn, maxTilesF, moeDown.scale,
                                                 interIsFp16 = true, totalPairs = totalPairs,
                                                 stream = stream)
        if shOutFp16 != nil and shInpFp16 != nil and shGateW != nil and downExps.nRows == 2048:
          var shO = shOutFp16; var shI = shInpFp16; var shG = shGateW
          if hcXnOut != nil and hcResOut != nil and hcResIn != nil and
             hcInject != nil and hcNormW != nil and hcMult > 0:
            var xnP = hcXnOut; var roP = hcResOut; var riP = hcResIn
            var injP = hcInject; var nwP = hcNormW
            var hcv = hcMult.cint; var epv = hcEps.cfloat
            hippoLaunchKernel(moeReduceShGateHcCombineNorm2048Bf16Kernel, gridDim = newDim3(seqLen.uint32),
                              blockDim = blk256, stream = stream,
                              args = hippoArgs(xnP, roP, riP, pairPtr, shO, shI, shG, injP, nwP, loraDownPtr, hcv, tk, epv))
            if hcCombinedOut != nil:
              hcCombinedOut[] = true
          else:
            var f16Out = if outIsFp16: 1'i32 else: 0'i32
            hippoLaunchKernel(moeReduceTopKWithShGate2048Kernel, gridDim = newDim3(seqLen.uint32),
                              blockDim = blk256, stream = stream,
                              args = hippoArgs(dOutPtr, pairPtr, shO, shI, shG, loraDownPtr, tk, f16Out))
        else:
          let redBlksX = (((downExps.nRows div 4) + 255) div 256).uint32
          hippoLaunchKernel(moeReduceTopKBF16Vec4Kernel, gridDim = newDim3(redBlksX, seqLen.uint32),
                            blockDim = blk256, stream = stream,
                            args = hippoArgs(dOutPtr, pairPtr, loraDownPtr, dnr, tk))
        return true

    if hasMoeGu or hasMoeDown:
      return false

    let maxActive = min(seqLen * topK, nExperts)
    var ma = maxActive.cint
    hippoLaunchKernel(moeGroupByExpertKernel, gridDim = newDim3(1),
                      blockDim = newDim3(GpuBlockSize.uint32), stream = stream,
                      args = hippoArgs(cPtr, oPtr, aPtr, pPtr, iPtr, ne, tk, sl, ma))

    when HasWmma16:
      if (gpuSupportsSmallWmma16() or (gpuSupportsWmma16() and seqLen >= 64)) and
         totalPairs >= minWmmaAvg * nExperts and
         (gateExps.nCols and 255) == 0 and (downExps.nCols and 255) == 0:
        let use32 = totalPairs >= MoeWmmaMinAvg32 * nExperts
        let guGridW = newDim3(((gateExps.nRows + WmmaBm - 1) div WmmaBm).uint32, maxActive.uint32)
        let dnGridW = newDim3(((downExps.nRows + WmmaBm - 1) div WmmaBm).uint32, maxActive.uint32)
        let blkW = newDim3(WmmaThreads.uint32)
        case gateExps.qType
        of GgmlTypeQ4K:
          hippoLaunchKernel(moeGateUpGroupedWmma32Q4KKernel, gridDim = guGridW, blockDim = blkW, stream = stream,
                            args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                             nc, nr, tk, gsb, usb))
        of GgmlTypeQ5K:
          hippoLaunchKernel(moeGateUpGroupedWmma32Q5KKernel, gridDim = guGridW, blockDim = blkW, stream = stream,
                            args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                             nc, nr, tk, gsb, usb))
        of GgmlTypeQ6K:
          hippoLaunchKernel(moeGateUpGroupedWmma32Q6KKernel, gridDim = guGridW, blockDim = blkW, stream = stream,
                            args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                             nc, nr, tk, gsb, usb))
        of GgmlTypeIQ4XS:
          hippoLaunchKernel(moeGateUpGroupedWmma32IQ4XSKernel, gridDim = guGridW, blockDim = blkW, stream = stream,
                            args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                             nc, nr, tk, gsb, usb))
        else:
          return false

        hippoMemsetAsync(dstOut, 0, seqLen * downExps.nRows * sizeof(float32), stream)
        if use32:
          case downExps.qType
          of GgmlTypeQ4K:
            hippoLaunchKernel(moeDownGroupedWmma32Q4KKernel, gridDim = dnGridW, blockDim = blkW, stream = stream,
                              args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          of GgmlTypeQ5K:
            hippoLaunchKernel(moeDownGroupedWmma32Q5KKernel, gridDim = dnGridW, blockDim = blkW, stream = stream,
                              args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          of GgmlTypeQ6K:
            hippoLaunchKernel(moeDownGroupedWmma32Q6KKernel, gridDim = dnGridW, blockDim = blkW, stream = stream,
                              args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          of GgmlTypeIQ4XS:
            hippoLaunchKernel(moeDownGroupedWmma32IQ4XSKernel, gridDim = dnGridW, blockDim = blkW, stream = stream,
                              args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          else:
            return false
        else:
          case downExps.qType
          of GgmlTypeQ4K:
            hippoLaunchKernel(moeDownGroupedWmma16Q4KKernel, gridDim = dnGridW, blockDim = blkW, stream = stream,
                              args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          of GgmlTypeQ5K:
            hippoLaunchKernel(moeDownGroupedWmma16Q5KKernel, gridDim = dnGridW, blockDim = blkW, stream = stream,
                              args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          of GgmlTypeQ6K:
            hippoLaunchKernel(moeDownGroupedWmma16Q6KKernel, gridDim = dnGridW, blockDim = blkW, stream = stream,
                              args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          of GgmlTypeIQ4XS:
            hippoLaunchKernel(moeDownGroupedWmma16IQ4XSKernel, gridDim = dnGridW, blockDim = blkW, stream = stream,
                              args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                               dnc, dnr, tk, dsb))
          else:
            return false
        return true

    let guGrid = newDim3(((gateExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                         maxActive.uint32)
    let blk = newDim3(GpuBlockSize.uint32)
    case gateExps.qType
    of GgmlTypeQ4K:
      hippoLaunchKernel(moeGateUpGroupedQ4KKernel, gridDim = guGrid, blockDim = blk, stream = stream,
                        args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                         nc, nr, tk, gsb, usb))
    of GgmlTypeQ5K:
      hippoLaunchKernel(moeGateUpGroupedQ5KKernel, gridDim = guGrid, blockDim = blk, stream = stream,
                        args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                         nc, nr, tk, gsb, usb))
    of GgmlTypeQ6K:
      hippoLaunchKernel(moeGateUpGroupedQ6KKernel, gridDim = guGrid, blockDim = blk, stream = stream,
                        args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                         nc, nr, tk, gsb, usb))
    of GgmlTypeIQ4XS:
      hippoLaunchKernel(moeGateUpGroupedIQ4XSKernel, gridDim = guGrid, blockDim = blk, stream = stream,
                        args = hippoArgs(interPtr, xPtr, gPtr, uPtr, cPtr, oPtr, aPtr, pPtr,
                                         nc, nr, tk, gsb, usb))
    else:
      return false

    hippoMemsetAsync(dstOut, 0, seqLen * downExps.nRows * sizeof(float32), stream)
    let dnGrid = newDim3(((downExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                         maxActive.uint32)
    case downExps.qType
    of GgmlTypeQ4K:
      hippoLaunchKernel(moeDownGroupedQ4KKernel, gridDim = dnGrid, blockDim = blk, stream = stream,
                        args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                         dnc, dnr, tk, dsb))
    of GgmlTypeQ6K:
      hippoLaunchKernel(moeDownGroupedQ6KKernel, gridDim = dnGrid, blockDim = blk, stream = stream,
                        args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                         dnc, dnr, tk, dsb))
    of GgmlTypeQ5K:
      hippoLaunchKernel(moeDownGroupedQ5KKernel, gridDim = dnGrid, blockDim = blk, stream = stream,
                        args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                         dnc, dnr, tk, dsb))
    of GgmlTypeIQ4XS:
      hippoLaunchKernel(moeDownGroupedIQ4XSKernel, gridDim = dnGrid, blockDim = blk, stream = stream,
                        args = hippoArgs(dOutPtr, interPtr, dPtr, wPtr, cPtr, oPtr, aPtr, pPtr,
                                         dnc, dnr, tk, dsb))
    else:
      return false
    return true
  else:
    discard dstOut; discard interBuf; discard x; discard indices; discard weights
    discard countsBuf; discard offsetsBuf; discard activeBuf; discard pairsBuf
    discard gateExps; discard upExps; discard downExps
    discard nExperts; discard topK; discard seqLen; discard stream
    discard pairOutBuf; discard pairOutBytes; discard activeBufBytes
    false

# ---------------------------------------------------------------------------
# Opt #68: Small-batch (seqLen in 2..4) Grouped Tile4 MoE+Sh Gate+Up+SiLU.
# Reads grpMeta populated inline by moeRouterTopKWithShGateF32Tile4Kernel
# (zero extra launches, static grid, 100% HIP-Graph safe) so the shared expert
# and every overlapping routed expert load weights ONCE across all tokens.
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  template emitGroupedGateUp(outArr: ptr UncheckedArray[cfloat],
                             dGateUp: ptr cfloat,
                             ts, totalSlots, nRows, row, lane: cint, gv, uv: cfloat) =
    var sg = warpReduceSum(gv)
    var su = warpReduceSum(uv)
    if lane == 0'i32:
      let slot = ts and 0xFF'i32
      let tok = ts shr 8'i32
      let routedK = totalSlots - 1'i32
      if dGateUp != nil:
        let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
        let dBase = if slot < routedK:
                      int64(tok * routedK + slot) * int64(2'i32 * nRows)
                    else:
                      int64(tok) * int64(2'i32 * nRows)
        sg = sg + dArr[dBase + int64(row)]
        su = su + dArr[dBase + int64(nRows + row)]
      outArr[(tok * totalSlots + slot) * nRows + row] =
        (sg / (1.0'f32 + hippoExpf(-sg))) * su

  template moeGroupedGateUpQ4KBody(outArr, xArr: ptr UncheckedArray[cfloat],
                                   wG, wU: ptr UncheckedArray[uint8],
                                   rbG, rbU: int64, nCols, nRows, totalSlots, row, lane: cint,
                                   cnt, ts0, ts1, ts2, ts3: cint, dGateUp: ptr cfloat) =
    let nBlocks = nCols div 256'i32
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let gLane = lane and 3'i32
    let qOff = int64(16'i32 + sub2 * 32'i32 + gLane * 8'i32)
    let xOff = sub2 * 64'i32 + gLane * 8'i32
    let xB0 = (ts0 shr 8'i32) * nCols
    if cnt == 1'i32:
      var g0 = 0.0'f32; var u0 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        let bo = int64(curBlk) * 144'i64
        let xb = curBlk * 256'i32 + xOff
        let pG = rbG + bo; let pU = rbU + bo
        when declared(hippoLoadU64):
          let hGa = hippoLoadU64(addr wG[pG]); let hGb = hippoLoadU64(addr wG[pG + 8'i64]); let qG64 = hippoLoadU64(addr wG[pG + qOff])
          let hUa = hippoLoadU64(addr wU[pU]); let hUb = hippoLoadU64(addr wU[pU + 8'i64]); let qU64 = hippoLoadU64(addr wU[pU + qOff])
          let ddmG = uint32(hGa and 0xFFFFFFFF'u64); let swG0 = uint32(hGa shr 32'u64)
          let swG1 = uint32(hGb and 0xFFFFFFFF'u64); let swG2 = uint32(hGb shr 32'u64)
          let qGa = uint32(qG64 and 0xFFFFFFFF'u64); let qGb = uint32(qG64 shr 32'u64)
          let ddmU = uint32(hUa and 0xFFFFFFFF'u64); let swU0 = uint32(hUa shr 32'u64)
          let swU1 = uint32(hUb and 0xFFFFFFFF'u64); let swU2 = uint32(hUb shr 32'u64)
          let qUa = uint32(qU64 and 0xFFFFFFFF'u64); let qUb = uint32(qU64 shr 32'u64)
        else:
          let ddmG = hippoLoadU32(addr wG[pG]); let swG0 = hippoLoadU32(addr wG[pG + 4'i64])
          let swG1 = hippoLoadU32(addr wG[pG + 8'i64]); let swG2 = hippoLoadU32(addr wG[pG + 12'i64])
          let qGa = hippoLoadU32(addr wG[pG + qOff]); let qGb = hippoLoadU32(addr wG[pG + qOff + 4'i64])
          let ddmU = hippoLoadU32(addr wU[pU]); let swU0 = hippoLoadU32(addr wU[pU + 4'i64])
          let swU1 = hippoLoadU32(addr wU[pU + 8'i64]); let swU2 = hippoLoadU32(addr wU[pU + 12'i64])
          let qUa = hippoLoadU32(addr wU[pU + qOff]); let qUb = hippoLoadU32(addr wU[pU + qOff + 4'i64])
        let dG = hippoHalfToFloat(uint16(ddmG and 0xFFFF'u32)); let dmG = hippoHalfToFloat(uint16(ddmG shr 16))
        var scG0, mnG0, scG1, mnG1: uint32
        getScaleMinK4PairWords(sub2, swG0, swG1, swG2, scG0, mnG0, scG1, mnG1)
        let dsG0 = dG * cfloat(scG0); let mdG0 = -(dmG * cfloat(mnG0))
        let dsG1 = dG * cfloat(scG1); let mdG1 = -(dmG * cfloat(mnG1))
        let dU = hippoHalfToFloat(uint16(ddmU and 0xFFFF'u32)); let dmU = hippoHalfToFloat(uint16(ddmU shr 16))
        var scU0, mnU0, scU1, mnU1: uint32
        getScaleMinK4PairWords(sub2, swU0, swU1, swU2, scU0, mnU0, scU1, mnU1)
        let dsU0 = dU * cfloat(scU0); let mdU0 = -(dmU * cfloat(mnU0))
        let dsU1 = dU * cfloat(scU1); let mdU1 = -(dmU * cfloat(mnU1))
        var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
        loadX4(xArr, xB0 + xb, x0, x1, x2, x3); loadX4(xArr, xB0 + xb + 4'i32, x4, x5, x6, x7)
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        template dot4Lo1(qa, qb: uint32): cfloat =
          hippoFmaf(cfloat(qa and 0x0F'u32), x0,
          hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), x1,
          hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), x2,
          hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), x3,
          hippoFmaf(cfloat(qb and 0x0F'u32), x4,
          hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), x5,
          hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), x6,
                    cfloat((qb shr 24'u32) and 0x0F'u32) * x7)))))))
        g0 = hippoFmaf(dsG0, dot4Lo1(qGa, qGb), hippoFmaf(mdG0, xLo, g0))
        u0 = hippoFmaf(dsU0, dot4Lo1(qUa, qUb), hippoFmaf(mdU0, xLo, u0))
        loadX4(xArr, xB0 + xb + 32'i32, x0, x1, x2, x3); loadX4(xArr, xB0 + xb + 36'i32, x4, x5, x6, x7)
        let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        template dot4Hi1(qa, qb: uint32): cfloat =
          hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), x0,
          hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), x1,
          hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), x2,
          hippoFmaf(cfloat(qa shr 28'u32), x3,
          hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), x4,
          hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), x5,
          hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), x6,
                    cfloat(qb shr 28'u32) * x7)))))))
        g0 = hippoFmaf(dsG1, dot4Hi1(qGa, qGb), hippoFmaf(mdG1, xHi, g0))
        u0 = hippoFmaf(dsU1, dot4Hi1(qUa, qUb), hippoFmaf(mdU1, xHi, u0))
        blkIdx = blkIdx + 2'i32
      emitGroupedGateUp(outArr, dGateUp, ts0, totalSlots, nRows, row, lane, g0, u0)
      return
    let xB1 = (ts1 shr 8'i32) * nCols
    let xB2 = (ts2 shr 8'i32) * nCols
    let xB3 = (ts3 shr 8'i32) * nCols
    var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
    var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let bo = int64(curBlk) * 144'i64
      let xb = curBlk * 256'i32 + xOff
      let pG = rbG + bo; let pU = rbU + bo
      when declared(hippoLoadU64):
        let hGa = hippoLoadU64(addr wG[pG]); let hGb = hippoLoadU64(addr wG[pG + 8'i64]); let qG64 = hippoLoadU64(addr wG[pG + qOff])
        let hUa = hippoLoadU64(addr wU[pU]); let hUb = hippoLoadU64(addr wU[pU + 8'i64]); let qU64 = hippoLoadU64(addr wU[pU + qOff])
        let ddmG = uint32(hGa and 0xFFFFFFFF'u64); let swG0 = uint32(hGa shr 32'u64)
        let swG1 = uint32(hGb and 0xFFFFFFFF'u64); let swG2 = uint32(hGb shr 32'u64)
        let qGa = uint32(qG64 and 0xFFFFFFFF'u64); let qGb = uint32(qG64 shr 32'u64)
        let ddmU = uint32(hUa and 0xFFFFFFFF'u64); let swU0 = uint32(hUa shr 32'u64)
        let swU1 = uint32(hUb and 0xFFFFFFFF'u64); let swU2 = uint32(hUb shr 32'u64)
        let qUa = uint32(qU64 and 0xFFFFFFFF'u64); let qUb = uint32(qU64 shr 32'u64)
      else:
        let ddmG = hippoLoadU32(addr wG[pG]); let swG0 = hippoLoadU32(addr wG[pG + 4'i64])
        let swG1 = hippoLoadU32(addr wG[pG + 8'i64]); let swG2 = hippoLoadU32(addr wG[pG + 12'i64])
        let qGa = hippoLoadU32(addr wG[pG + qOff]); let qGb = hippoLoadU32(addr wG[pG + qOff + 4'i64])
        let ddmU = hippoLoadU32(addr wU[pU]); let swU0 = hippoLoadU32(addr wU[pU + 4'i64])
        let swU1 = hippoLoadU32(addr wU[pU + 8'i64]); let swU2 = hippoLoadU32(addr wU[pU + 12'i64])
        let qUa = hippoLoadU32(addr wU[pU + qOff]); let qUb = hippoLoadU32(addr wU[pU + qOff + 4'i64])
      let dG = hippoHalfToFloat(uint16(ddmG and 0xFFFF'u32)); let dmG = hippoHalfToFloat(uint16(ddmG shr 16))
      var scG0, mnG0, scG1, mnG1: uint32
      getScaleMinK4PairWords(sub2, swG0, swG1, swG2, scG0, mnG0, scG1, mnG1)
      let dsG0 = dG * cfloat(scG0); let mdG0 = -(dmG * cfloat(mnG0))
      let dsG1 = dG * cfloat(scG1); let mdG1 = -(dmG * cfloat(mnG1))
      let dU = hippoHalfToFloat(uint16(ddmU and 0xFFFF'u32)); let dmU = hippoHalfToFloat(uint16(ddmU shr 16))
      var scU0, mnU0, scU1, mnU1: uint32
      getScaleMinK4PairWords(sub2, swU0, swU1, swU2, scU0, mnU0, scU1, mnU1)
      let dsU0 = dU * cfloat(scU0); let mdU0 = -(dmU * cfloat(mnU0))
      let dsU1 = dU * cfloat(scU1); let mdU1 = -(dmU * cfloat(mnU1))
      block:
        let wg0 = hippoFmaf(dsG0, cfloat(qGa and 0x0F'u32), mdG0)
        let wg1 = hippoFmaf(dsG0, cfloat((qGa shr 8'u32) and 0x0F'u32), mdG0)
        let wg2 = hippoFmaf(dsG0, cfloat((qGa shr 16'u32) and 0x0F'u32), mdG0)
        let wg3 = hippoFmaf(dsG0, cfloat((qGa shr 24'u32) and 0x0F'u32), mdG0)
        let wg4 = hippoFmaf(dsG0, cfloat(qGb and 0x0F'u32), mdG0)
        let wg5 = hippoFmaf(dsG0, cfloat((qGb shr 8'u32) and 0x0F'u32), mdG0)
        let wg6 = hippoFmaf(dsG0, cfloat((qGb shr 16'u32) and 0x0F'u32), mdG0)
        let wg7 = hippoFmaf(dsG0, cfloat((qGb shr 24'u32) and 0x0F'u32), mdG0)
        let wu0 = hippoFmaf(dsU0, cfloat(qUa and 0x0F'u32), mdU0)
        let wu1 = hippoFmaf(dsU0, cfloat((qUa shr 8'u32) and 0x0F'u32), mdU0)
        let wu2 = hippoFmaf(dsU0, cfloat((qUa shr 16'u32) and 0x0F'u32), mdU0)
        let wu3 = hippoFmaf(dsU0, cfloat((qUa shr 24'u32) and 0x0F'u32), mdU0)
        let wu4 = hippoFmaf(dsU0, cfloat(qUb and 0x0F'u32), mdU0)
        let wu5 = hippoFmaf(dsU0, cfloat((qUb shr 8'u32) and 0x0F'u32), mdU0)
        let wu6 = hippoFmaf(dsU0, cfloat((qUb shr 16'u32) and 0x0F'u32), mdU0)
        let wu7 = hippoFmaf(dsU0, cfloat((qUb shr 24'u32) and 0x0F'u32), mdU0)
        template doLo(xBase: cint, accG, accU: var cfloat) =
          block:
            var x0, x1, x2, x3: cfloat
            loadX4(xArr, xBase + xb, x0, x1, x2, x3)
            accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3, accG))))
            accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3, accU))))
            loadX4(xArr, xBase + xb + 4'i32, x0, x1, x2, x3)
            accG = hippoFmaf(wg4, x0, hippoFmaf(wg5, x1, hippoFmaf(wg6, x2, hippoFmaf(wg7, x3, accG))))
            accU = hippoFmaf(wu4, x0, hippoFmaf(wu5, x1, hippoFmaf(wu6, x2, hippoFmaf(wu7, x3, accU))))
        if cnt == 4'i32:
          doLo(xB0, g0, u0); doLo(xB1, g1, u1); doLo(xB2, g2, u2); doLo(xB3, g3, u3)
        else:
          doLo(xB0, g0, u0)
          if cnt > 1'i32: doLo(xB1, g1, u1)
          if cnt > 2'i32: doLo(xB2, g2, u2)
      block:
        let wg0 = hippoFmaf(dsG1, cfloat((qGa shr 4'u32) and 0x0F'u32), mdG1)
        let wg1 = hippoFmaf(dsG1, cfloat((qGa shr 12'u32) and 0x0F'u32), mdG1)
        let wg2 = hippoFmaf(dsG1, cfloat((qGa shr 20'u32) and 0x0F'u32), mdG1)
        let wg3 = hippoFmaf(dsG1, cfloat(qGa shr 28'u32), mdG1)
        let wg4 = hippoFmaf(dsG1, cfloat((qGb shr 4'u32) and 0x0F'u32), mdG1)
        let wg5 = hippoFmaf(dsG1, cfloat((qGb shr 12'u32) and 0x0F'u32), mdG1)
        let wg6 = hippoFmaf(dsG1, cfloat((qGb shr 20'u32) and 0x0F'u32), mdG1)
        let wg7 = hippoFmaf(dsG1, cfloat(qGb shr 28'u32), mdG1)
        let wu0 = hippoFmaf(dsU1, cfloat((qUa shr 4'u32) and 0x0F'u32), mdU1)
        let wu1 = hippoFmaf(dsU1, cfloat((qUa shr 12'u32) and 0x0F'u32), mdU1)
        let wu2 = hippoFmaf(dsU1, cfloat((qUa shr 20'u32) and 0x0F'u32), mdU1)
        let wu3 = hippoFmaf(dsU1, cfloat(qUa shr 28'u32), mdU1)
        let wu4 = hippoFmaf(dsU1, cfloat((qUb shr 4'u32) and 0x0F'u32), mdU1)
        let wu5 = hippoFmaf(dsU1, cfloat((qUb shr 12'u32) and 0x0F'u32), mdU1)
        let wu6 = hippoFmaf(dsU1, cfloat((qUb shr 20'u32) and 0x0F'u32), mdU1)
        let wu7 = hippoFmaf(dsU1, cfloat(qUb shr 28'u32), mdU1)
        template doHi(xBase: cint, accG, accU: var cfloat) =
          block:
            var x0, x1, x2, x3: cfloat
            loadX4(xArr, xBase + xb + 32'i32, x0, x1, x2, x3)
            accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3, accG))))
            accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3, accU))))
            loadX4(xArr, xBase + xb + 36'i32, x0, x1, x2, x3)
            accG = hippoFmaf(wg4, x0, hippoFmaf(wg5, x1, hippoFmaf(wg6, x2, hippoFmaf(wg7, x3, accG))))
            accU = hippoFmaf(wu4, x0, hippoFmaf(wu5, x1, hippoFmaf(wu6, x2, hippoFmaf(wu7, x3, accU))))
        if cnt == 4'i32:
          doHi(xB0, g0, u0); doHi(xB1, g1, u1); doHi(xB2, g2, u2); doHi(xB3, g3, u3)
        else:
          doHi(xB0, g0, u0)
          if cnt > 1'i32: doHi(xB1, g1, u1)
          if cnt > 2'i32: doHi(xB2, g2, u2)
      blkIdx = blkIdx + 2'i32
    emitGroupedGateUp(outArr, dGateUp, ts0, totalSlots, nRows, row, lane, g0, u0)
    if cnt > 1'i32: emitGroupedGateUp(outArr, dGateUp, ts1, totalSlots, nRows, row, lane, g1, u1)
    if cnt > 2'i32: emitGroupedGateUp(outArr, dGateUp, ts2, totalSlots, nRows, row, lane, g2, u2)
    if cnt > 3'i32: emitGroupedGateUp(outArr, dGateUp, ts3, totalSlots, nRows, row, lane, g3, u3)

  template moeGroupedGateUpQ5KBody(outArr, xArr: ptr UncheckedArray[cfloat],
                                   wG, wU: ptr UncheckedArray[uint8],
                                   rbG, rbU: int64, nCols, nRows, totalSlots, row, lane: cint,
                                   cnt, ts0, ts1, ts2, ts3: cint, dGateUp: ptr cfloat) =
    let nBlocks = nCols div 256'i32
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let gLane = lane and 3'i32
    let hOff = int64(16'i32 + gLane * 8'i32)
    let qOff = int64(48'i32 + sub2 * 32'i32 + gLane * 8'i32)
    let xOff = sub2 * 64'i32 + gLane * 8'i32
    let shLo = uint32(sub2 * 2'i32)
    let shHi = shLo + 1'u32
    let xB0 = (ts0 shr 8'i32) * nCols
    let xB1 = (ts1 shr 8'i32) * nCols
    let xB2 = (ts2 shr 8'i32) * nCols
    let xB3 = (ts3 shr 8'i32) * nCols
    var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
    var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let bo = int64(curBlk) * 176'i64
      let xb = curBlk * 256'i32 + xOff
      let pG = rbG + bo; let pU = rbU + bo
      when declared(hippoLoadU64):
        let hGa = hippoLoadU64(addr wG[pG]); let hGb = hippoLoadU64(addr wG[pG + 8'i64])
        let qhG64 = hippoLoadU64(addr wG[pG + hOff]); let qG64 = hippoLoadU64(addr wG[pG + qOff])
        let hUa = hippoLoadU64(addr wU[pU]); let hUb = hippoLoadU64(addr wU[pU + 8'i64])
        let qhU64 = hippoLoadU64(addr wU[pU + hOff]); let qU64 = hippoLoadU64(addr wU[pU + qOff])
        let ddmG = uint32(hGa and 0xFFFFFFFF'u64); let swG0 = uint32(hGa shr 32'u64)
        let swG1 = uint32(hGb and 0xFFFFFFFF'u64); let swG2 = uint32(hGb shr 32'u64)
        let qhGa = uint32(qhG64 and 0xFFFFFFFF'u64); let qhGb = uint32(qhG64 shr 32'u64)
        let qGa = uint32(qG64 and 0xFFFFFFFF'u64); let qGb = uint32(qG64 shr 32'u64)
        let ddmU = uint32(hUa and 0xFFFFFFFF'u64); let swU0 = uint32(hUa shr 32'u64)
        let swU1 = uint32(hUb and 0xFFFFFFFF'u64); let swU2 = uint32(hUb shr 32'u64)
        let qhUa = uint32(qhU64 and 0xFFFFFFFF'u64); let qhUb = uint32(qhU64 shr 32'u64)
        let qUa = uint32(qU64 and 0xFFFFFFFF'u64); let qUb = uint32(qU64 shr 32'u64)
      else:
        let ddmG = hippoLoadU32(addr wG[pG]); let swG0 = hippoLoadU32(addr wG[pG + 4'i64])
        let swG1 = hippoLoadU32(addr wG[pG + 8'i64]); let swG2 = hippoLoadU32(addr wG[pG + 12'i64])
        let qhGa = hippoLoadU32(addr wG[pG + hOff]); let qhGb = hippoLoadU32(addr wG[pG + hOff + 4'i64])
        let qGa = hippoLoadU32(addr wG[pG + qOff]); let qGb = hippoLoadU32(addr wG[pG + qOff + 4'i64])
        let ddmU = hippoLoadU32(addr wU[pU]); let swU0 = hippoLoadU32(addr wU[pU + 4'i64])
        let swU1 = hippoLoadU32(addr wU[pU + 8'i64]); let swU2 = hippoLoadU32(addr wU[pU + 12'i64])
        let qhUa = hippoLoadU32(addr wU[pU + hOff]); let qhUb = hippoLoadU32(addr wU[pU + hOff + 4'i64])
        let qUa = hippoLoadU32(addr wU[pU + qOff]); let qUb = hippoLoadU32(addr wU[pU + qOff + 4'i64])
      let dG = hippoHalfToFloat(uint16(ddmG and 0xFFFF'u32)); let dmG = hippoHalfToFloat(uint16(ddmG shr 16))
      var scG0, mnG0, scG1, mnG1: uint32
      getScaleMinK4PairWords(sub2, swG0, swG1, swG2, scG0, mnG0, scG1, mnG1)
      let dsG0 = dG * cfloat(scG0); let mdG0 = -(dmG * cfloat(mnG0))
      let dsG1 = dG * cfloat(scG1); let mdG1 = -(dmG * cfloat(mnG1))
      let dU = hippoHalfToFloat(uint16(ddmU and 0xFFFF'u32)); let dmU = hippoHalfToFloat(uint16(ddmU shr 16))
      var scU0, mnU0, scU1, mnU1: uint32
      getScaleMinK4PairWords(sub2, swU0, swU1, swU2, scU0, mnU0, scU1, mnU1)
      let dsU0 = dU * cfloat(scU0); let mdU0 = -(dmU * cfloat(mnU0))
      let dsU1 = dU * cfloat(scU1); let mdU1 = -(dmU * cfloat(mnU1))
      if cnt == 1'i32:
        var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
        loadX4(xArr, xB0 + xb, x0, x1, x2, x3); loadX4(xArr, xB0 + xb + 4'i32, x4, x5, x6, x7)
        let xLo = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        template dot5Lo(qa, qb, qha, qhb: uint32): cfloat =
          hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo) and 1'u32) shl 4'u32)), x0,
          hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), x1,
          hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), x2,
          hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), x3,
          hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo) and 1'u32) shl 4'u32)), x4,
          hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), x5,
          hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), x6,
                    cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo) and 1'u32) shl 4'u32)) * x7)))))))
        g0 = hippoFmaf(dsG0, dot5Lo(qGa, qGb, qhGa, qhGb), hippoFmaf(mdG0, xLo, g0))
        u0 = hippoFmaf(dsU0, dot5Lo(qUa, qUb, qhUa, qhUb), hippoFmaf(mdU0, xLo, u0))
        loadX4(xArr, xB0 + xb + 32'i32, x0, x1, x2, x3); loadX4(xArr, xB0 + xb + 36'i32, x4, x5, x6, x7)
        let xHi = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
        template dot5Hi(qa, qb, qha, qhb: uint32): cfloat =
          hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi) and 1'u32) shl 4'u32)), x0,
          hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), x1,
          hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), x2,
          hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), x3,
          hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi) and 1'u32) shl 4'u32)), x4,
          hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), x5,
          hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), x6,
                    cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi) and 1'u32) shl 4'u32)) * x7)))))))
        g0 = hippoFmaf(dsG1, dot5Hi(qGa, qGb, qhGa, qhGb), hippoFmaf(mdG1, xHi, g0))
        u0 = hippoFmaf(dsU1, dot5Hi(qUa, qUb, qhUa, qhUb), hippoFmaf(mdU1, xHi, u0))
      else:
        block:
          let wg0 = hippoFmaf(dsG0, cfloat((qGa and 0x0F'u32) or (((qhGa shr shLo) and 1'u32) shl 4'u32)), mdG0)
          let wg1 = hippoFmaf(dsG0, cfloat(((qGa shr 8'u32) and 0x0F'u32) or ((((qhGa shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), mdG0)
          let wg2 = hippoFmaf(dsG0, cfloat(((qGa shr 16'u32) and 0x0F'u32) or ((((qhGa shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), mdG0)
          let wg3 = hippoFmaf(dsG0, cfloat(((qGa shr 24'u32) and 0x0F'u32) or ((((qhGa shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), mdG0)
          let wg4 = hippoFmaf(dsG0, cfloat((qGb and 0x0F'u32) or (((qhGb shr shLo) and 1'u32) shl 4'u32)), mdG0)
          let wg5 = hippoFmaf(dsG0, cfloat(((qGb shr 8'u32) and 0x0F'u32) or ((((qhGb shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), mdG0)
          let wg6 = hippoFmaf(dsG0, cfloat(((qGb shr 16'u32) and 0x0F'u32) or ((((qhGb shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), mdG0)
          let wg7 = hippoFmaf(dsG0, cfloat(((qGb shr 24'u32) and 0x0F'u32) or ((((qhGb shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), mdG0)
          let wu0 = hippoFmaf(dsU0, cfloat((qUa and 0x0F'u32) or (((qhUa shr shLo) and 1'u32) shl 4'u32)), mdU0)
          let wu1 = hippoFmaf(dsU0, cfloat(((qUa shr 8'u32) and 0x0F'u32) or ((((qhUa shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), mdU0)
          let wu2 = hippoFmaf(dsU0, cfloat(((qUa shr 16'u32) and 0x0F'u32) or ((((qhUa shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), mdU0)
          let wu3 = hippoFmaf(dsU0, cfloat(((qUa shr 24'u32) and 0x0F'u32) or ((((qhUa shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), mdU0)
          let wu4 = hippoFmaf(dsU0, cfloat((qUb and 0x0F'u32) or (((qhUb shr shLo) and 1'u32) shl 4'u32)), mdU0)
          let wu5 = hippoFmaf(dsU0, cfloat(((qUb shr 8'u32) and 0x0F'u32) or ((((qhUb shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), mdU0)
          let wu6 = hippoFmaf(dsU0, cfloat(((qUb shr 16'u32) and 0x0F'u32) or ((((qhUb shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), mdU0)
          let wu7 = hippoFmaf(dsU0, cfloat(((qUb shr 24'u32) and 0x0F'u32) or ((((qhUb shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), mdU0)
          template doLo5(xBase: cint, accG, accU: var cfloat) =
            block:
              var x0, x1, x2, x3: cfloat
              loadX4(xArr, xBase + xb, x0, x1, x2, x3)
              accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3, accG))))
              accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3, accU))))
              loadX4(xArr, xBase + xb + 4'i32, x0, x1, x2, x3)
              accG = hippoFmaf(wg4, x0, hippoFmaf(wg5, x1, hippoFmaf(wg6, x2, hippoFmaf(wg7, x3, accG))))
              accU = hippoFmaf(wu4, x0, hippoFmaf(wu5, x1, hippoFmaf(wu6, x2, hippoFmaf(wu7, x3, accU))))
          if cnt == 4'i32:
            doLo5(xB0, g0, u0); doLo5(xB1, g1, u1); doLo5(xB2, g2, u2); doLo5(xB3, g3, u3)
          elif cnt == 2'i32:
            doLo5(xB0, g0, u0); doLo5(xB1, g1, u1)
          else:
            doLo5(xB0, g0, u0); doLo5(xB1, g1, u1); doLo5(xB2, g2, u2)
        block:
          let wg0 = hippoFmaf(dsG1, cfloat(((qGa shr 4'u32) and 0x0F'u32) or (((qhGa shr shHi) and 1'u32) shl 4'u32)), mdG1)
          let wg1 = hippoFmaf(dsG1, cfloat(((qGa shr 12'u32) and 0x0F'u32) or ((((qhGa shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), mdG1)
          let wg2 = hippoFmaf(dsG1, cfloat(((qGa shr 20'u32) and 0x0F'u32) or ((((qhGa shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), mdG1)
          let wg3 = hippoFmaf(dsG1, cfloat((qGa shr 28'u32) or ((((qhGa shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), mdG1)
          let wg4 = hippoFmaf(dsG1, cfloat(((qGb shr 4'u32) and 0x0F'u32) or (((qhGb shr shHi) and 1'u32) shl 4'u32)), mdG1)
          let wg5 = hippoFmaf(dsG1, cfloat(((qGb shr 12'u32) and 0x0F'u32) or ((((qhGb shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), mdG1)
          let wg6 = hippoFmaf(dsG1, cfloat(((qGb shr 20'u32) and 0x0F'u32) or ((((qhGb shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), mdG1)
          let wg7 = hippoFmaf(dsG1, cfloat((qGb shr 28'u32) or ((((qhGb shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), mdG1)
          let wu0 = hippoFmaf(dsU1, cfloat(((qUa shr 4'u32) and 0x0F'u32) or (((qhUa shr shHi) and 1'u32) shl 4'u32)), mdU1)
          let wu1 = hippoFmaf(dsU1, cfloat(((qUa shr 12'u32) and 0x0F'u32) or ((((qhUa shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), mdU1)
          let wu2 = hippoFmaf(dsU1, cfloat(((qUa shr 20'u32) and 0x0F'u32) or ((((qhUa shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), mdU1)
          let wu3 = hippoFmaf(dsU1, cfloat((qUa shr 28'u32) or ((((qhUa shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), mdU1)
          let wu4 = hippoFmaf(dsU1, cfloat(((qUb shr 4'u32) and 0x0F'u32) or (((qhUb shr shHi) and 1'u32) shl 4'u32)), mdU1)
          let wu5 = hippoFmaf(dsU1, cfloat(((qUb shr 12'u32) and 0x0F'u32) or ((((qhUb shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), mdU1)
          let wu6 = hippoFmaf(dsU1, cfloat(((qUb shr 20'u32) and 0x0F'u32) or ((((qhUb shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), mdU1)
          let wu7 = hippoFmaf(dsU1, cfloat((qUb shr 28'u32) or ((((qhUb shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), mdU1)
          template doHi5(xBase: cint, accG, accU: var cfloat) =
            block:
              var x0, x1, x2, x3: cfloat
              loadX4(xArr, xBase + xb + 32'i32, x0, x1, x2, x3)
              accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3, accG))))
              accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3, accU))))
              loadX4(xArr, xBase + xb + 36'i32, x0, x1, x2, x3)
              accG = hippoFmaf(wg4, x0, hippoFmaf(wg5, x1, hippoFmaf(wg6, x2, hippoFmaf(wg7, x3, accG))))
              accU = hippoFmaf(wu4, x0, hippoFmaf(wu5, x1, hippoFmaf(wu6, x2, hippoFmaf(wu7, x3, accU))))
          if cnt == 4'i32:
            doHi5(xB0, g0, u0); doHi5(xB1, g1, u1); doHi5(xB2, g2, u2); doHi5(xB3, g3, u3)
          elif cnt == 2'i32:
            doHi5(xB0, g0, u0); doHi5(xB1, g1, u1)
          else:
            doHi5(xB0, g0, u0); doHi5(xB1, g1, u1); doHi5(xB2, g2, u2)
      blkIdx = blkIdx + 2'i32
    emitGroupedGateUp(outArr, dGateUp, ts0, totalSlots, nRows, row, lane, g0, u0)
    if cnt > 1'i32: emitGroupedGateUp(outArr, dGateUp, ts1, totalSlots, nRows, row, lane, g1, u1)
    if cnt > 2'i32: emitGroupedGateUp(outArr, dGateUp, ts2, totalSlots, nRows, row, lane, g2, u2)
    if cnt > 3'i32: emitGroupedGateUp(outArr, dGateUp, ts3, totalSlots, nRows, row, lane, g3, u3)

  template moeGroupedGateUpQ6KBody(outArr, xArr: ptr UncheckedArray[cfloat],
                                   wG, wU: ptr UncheckedArray[uint8],
                                   rbG, rbU: int64, nCols, nRows, totalSlots, row, lane: cint,
                                   cnt, ts0, ts1, ts2, ts3: cint, dGateUp: ptr cfloat) =
    let nBlocks = nCols div 256'i32
    if cnt == 1'i32:
      let tok0 = ts0 shr 8'i32
      let xRow = cast[ptr UncheckedArray[cfloat]](addr xArr[tok0 * nCols])
      var g0 = 0.0'f32; var u0 = 0.0'f32
      q6kDualRowDot(wG, wU, xRow, rbG, rbU, nBlocks, lane, 32'i32, g0, u0)
      emitGroupedGateUp(outArr, dGateUp, ts0, totalSlots, nRows, row, lane, g0, u0)
    else:
      let half = lane shr 4'i32
      let sub = (lane shr 3'i32) and 1'i32
      let blkPar = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      let xB0 = (ts0 shr 8'i32) * nCols; let xB1 = (ts1 shr 8'i32) * nCols
      let xB2 = (ts2 shr 8'i32) * nCols; let xB3 = (ts3 shr 8'i32) * nCols
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        let bo = int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        let pG = rbG + bo; let pU = rbU + bo
        let ql0G = hippoLoadU32(addr wG[pG + int64(half * 64'i32 + lOff)])
        let ql1G = hippoLoadU32(addr wG[pG + int64(half * 64'i32 + 32'i32 + lOff)])
        let qhG = hippoLoadU32(addr wG[pG + 128'i64 + int64(half * 32'i32 + lOff)])
        let scBG = pG + 192'i64 + int64(half * 8'i32 + sub)
        let dG = hippoHalfToFloat(uint16(wG[pG + 208'i64]) or (uint16(wG[pG + 209'i64]) shl 8))
        let sG0 = dG * cfloat(cast[int8](wG[scBG])); let sG1 = dG * cfloat(cast[int8](wG[scBG + 2'i64]))
        let sG2 = dG * cfloat(cast[int8](wG[scBG + 4'i64])); let sG3 = dG * cfloat(cast[int8](wG[scBG + 6'i64]))
        let ql0U = hippoLoadU32(addr wU[pU + int64(half * 64'i32 + lOff)])
        let ql1U = hippoLoadU32(addr wU[pU + int64(half * 64'i32 + 32'i32 + lOff)])
        let qhU = hippoLoadU32(addr wU[pU + 128'i64 + int64(half * 32'i32 + lOff)])
        let scBU = pU + 192'i64 + int64(half * 8'i32 + sub)
        let dU = hippoHalfToFloat(uint16(wU[pU + 208'i64]) or (uint16(wU[pU + 209'i64]) shl 8))
        let sU0 = dU * cfloat(cast[int8](wU[scBU])); let sU1 = dU * cfloat(cast[int8](wU[scBU + 2'i64]))
        let sU2 = dU * cfloat(cast[int8](wU[scBU + 4'i64])); let sU3 = dU * cfloat(cast[int8](wU[scBU + 6'i64]))
        block:
          var wg0, wg1, wg2, wg3, wg8, wg9, wg10, wg11: cfloat
          var wu0, wu1, wu2, wu3, wu8, wu9, wu10, wu11: cfloat
          template decH0(ql, qh: uint32, sa, sb: cfloat, a0, a1, a2, a3, b0, b1, b2, b3: var cfloat) =
            a0 = sa * cfloat(cint((ql and 0x0F'u32) or ((qh and 3'u32) shl 4'u32)) - 32'i32)
            b0 = sb * cfloat(cint(((ql shr 4'u32) and 0x0F'u32) or (((qh shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32)
            a1 = sa * cfloat(cint(((ql shr 8'u32) and 0x0F'u32) or (((qh shr 8'u32) and 3'u32) shl 4'u32)) - 32'i32)
            b1 = sb * cfloat(cint(((ql shr 12'u32) and 0x0F'u32) or (((qh shr 12'u32) and 3'u32) shl 4'u32)) - 32'i32)
            a2 = sa * cfloat(cint(((ql shr 16'u32) and 0x0F'u32) or (((qh shr 16'u32) and 3'u32) shl 4'u32)) - 32'i32)
            b2 = sb * cfloat(cint(((ql shr 20'u32) and 0x0F'u32) or (((qh shr 20'u32) and 3'u32) shl 4'u32)) - 32'i32)
            a3 = sa * cfloat(cint(((ql shr 24'u32) and 0x0F'u32) or (((qh shr 24'u32) and 3'u32) shl 4'u32)) - 32'i32)
            b3 = sb * cfloat(cint((ql shr 28'u32) or (((qh shr 28'u32) and 3'u32) shl 4'u32)) - 32'i32)
          decH0(ql0G, qhG, sG0, sG2, wg0, wg1, wg2, wg3, wg8, wg9, wg10, wg11)
          decH0(ql0U, qhU, sU0, sU2, wu0, wu1, wu2, wu3, wu8, wu9, wu10, wu11)
          template dotH0(xBase: cint, accG, accU: var cfloat) =
            block:
              var x0, x1, x2, x3: cfloat
              loadX4(xArr, xBase + xb, x0, x1, x2, x3)
              accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3, accG))))
              accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3, accU))))
              loadX4(xArr, xBase + xb + 64'i32, x0, x1, x2, x3)
              accG = hippoFmaf(wg8, x0, hippoFmaf(wg9, x1, hippoFmaf(wg10, x2, hippoFmaf(wg11, x3, accG))))
              accU = hippoFmaf(wu8, x0, hippoFmaf(wu9, x1, hippoFmaf(wu10, x2, hippoFmaf(wu11, x3, accU))))
          if cnt == 4'i32: dotH0(xB0, g0, u0); dotH0(xB1, g1, u1); dotH0(xB2, g2, u2); dotH0(xB3, g3, u3)
          elif cnt == 2'i32: dotH0(xB0, g0, u0); dotH0(xB1, g1, u1)
          else: dotH0(xB0, g0, u0); dotH0(xB1, g1, u1); dotH0(xB2, g2, u2)
        block:
          var wg4, wg5, wg6, wg7, wg12, wg13, wg14, wg15: cfloat
          var wu4, wu5, wu6, wu7, wu12, wu13, wu14, wu15: cfloat
          template decH1(ql, qh: uint32, sa, sb: cfloat, a0, a1, a2, a3, b0, b1, b2, b3: var cfloat) =
            a0 = sa * cfloat(cint((ql and 0x0F'u32) or (((qh shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32)
            b0 = sb * cfloat(cint(((ql shr 4'u32) and 0x0F'u32) or (((qh shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32)
            a1 = sa * cfloat(cint(((ql shr 8'u32) and 0x0F'u32) or (((qh shr 10'u32) and 3'u32) shl 4'u32)) - 32'i32)
            b1 = sb * cfloat(cint(((ql shr 12'u32) and 0x0F'u32) or (((qh shr 14'u32) and 3'u32) shl 4'u32)) - 32'i32)
            a2 = sa * cfloat(cint(((ql shr 16'u32) and 0x0F'u32) or (((qh shr 18'u32) and 3'u32) shl 4'u32)) - 32'i32)
            b2 = sb * cfloat(cint(((ql shr 20'u32) and 0x0F'u32) or (((qh shr 22'u32) and 3'u32) shl 4'u32)) - 32'i32)
            a3 = sa * cfloat(cint(((ql shr 24'u32) and 0x0F'u32) or (((qh shr 26'u32) and 3'u32) shl 4'u32)) - 32'i32)
            b3 = sb * cfloat(cint((ql shr 28'u32) or (((qh shr 30'u32) and 3'u32) shl 4'u32)) - 32'i32)
          decH1(ql1G, qhG, sG1, sG3, wg4, wg5, wg6, wg7, wg12, wg13, wg14, wg15)
          decH1(ql1U, qhU, sU1, sU3, wu4, wu5, wu6, wu7, wu12, wu13, wu14, wu15)
          template dotH1(xBase: cint, accG, accU: var cfloat) =
            block:
              var x0, x1, x2, x3: cfloat
              loadX4(xArr, xBase + xb + 32'i32, x0, x1, x2, x3)
              accG = hippoFmaf(wg4, x0, hippoFmaf(wg5, x1, hippoFmaf(wg6, x2, hippoFmaf(wg7, x3, accG))))
              accU = hippoFmaf(wu4, x0, hippoFmaf(wu5, x1, hippoFmaf(wu6, x2, hippoFmaf(wu7, x3, accU))))
              loadX4(xArr, xBase + xb + 96'i32, x0, x1, x2, x3)
              accG = hippoFmaf(wg12, x0, hippoFmaf(wg13, x1, hippoFmaf(wg14, x2, hippoFmaf(wg15, x3, accG))))
              accU = hippoFmaf(wu12, x0, hippoFmaf(wu13, x1, hippoFmaf(wu14, x2, hippoFmaf(wu15, x3, accU))))
          if cnt == 4'i32: dotH1(xB0, g0, u0); dotH1(xB1, g1, u1); dotH1(xB2, g2, u2); dotH1(xB3, g3, u3)
          elif cnt == 2'i32: dotH1(xB0, g0, u0); dotH1(xB1, g1, u1)
          else: dotH1(xB0, g0, u0); dotH1(xB1, g1, u1); dotH1(xB2, g2, u2)
        blkIdx = blkIdx + 2'i32
      emitGroupedGateUp(outArr, dGateUp, ts0, totalSlots, nRows, row, lane, g0, u0)
      emitGroupedGateUp(outArr, dGateUp, ts1, totalSlots, nRows, row, lane, g1, u1)
      if cnt > 2'i32: emitGroupedGateUp(outArr, dGateUp, ts2, totalSlots, nRows, row, lane, g2, u2)
      if cnt > 3'i32: emitGroupedGateUp(outArr, dGateUp, ts3, totalSlots, nRows, row, lane, g3, u3)

  template moeGroupedGateUpQ8_0Body(outArr, xArr: ptr UncheckedArray[cfloat],
                                    wG, wU: ptr UncheckedArray[uint8],
                                    rbG, rbU: int64, nCols, nRows, totalSlots, row, lane: cint,
                                    cnt, ts0, ts1, ts2, ts3: cint, dGateUp: ptr cfloat) =
    let nBlocks = nCols div 32'i32
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let xB0 = (ts0 shr 8'i32) * nCols; let xB1 = (ts1 shr 8'i32) * nCols
    let xB2 = (ts2 shr 8'i32) * nCols; let xB3 = (ts3 shr 8'i32) * nCols
    var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
    var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let bo = int64(curBlk) * 34'i64
      let xb = curBlk * 32'i32 + subOff
      let pG = rbG + bo; let pU = rbU + bo
      let dG = hippoHalfToFloat(cast[ptr uint16](addr wG[pG])[])
      let dU = hippoHalfToFloat(cast[ptr uint16](addr wU[pU])[])
      when declared(hippoLoadU64):
        let qG64 = hippoLoadU64(addr wG[pG + 2'i64 + int64(subOff)])
        let qGa = uint32(qG64 and 0xFFFFFFFF'u64); let qGb = uint32(qG64 shr 32'u64)
        let qU64 = hippoLoadU64(addr wU[pU + 2'i64 + int64(subOff)])
        let qUa = uint32(qU64 and 0xFFFFFFFF'u64); let qUb = uint32(qU64 shr 32'u64)
      else:
        let qGa = hippoLoadU32(addr wG[pG + 2'i64 + int64(subOff)])
        let qGb = hippoLoadU32(addr wG[pG + 6'i64 + int64(subOff)])
        let qUa = hippoLoadU32(addr wU[pU + 2'i64 + int64(subOff)])
        let qUb = hippoLoadU32(addr wU[pU + 6'i64 + int64(subOff)])
      let wg0 = dG * cfloat(cast[int8](qGa and 0xFF'u32))
      let wg1 = dG * cfloat(cast[int8]((qGa shr 8'u32) and 0xFF'u32))
      let wg2 = dG * cfloat(cast[int8]((qGa shr 16'u32) and 0xFF'u32))
      let wg3 = dG * cfloat(cast[int8](qGa shr 24'u32))
      let wg4 = dG * cfloat(cast[int8](qGb and 0xFF'u32))
      let wg5 = dG * cfloat(cast[int8]((qGb shr 8'u32) and 0xFF'u32))
      let wg6 = dG * cfloat(cast[int8]((qGb shr 16'u32) and 0xFF'u32))
      let wg7 = dG * cfloat(cast[int8](qGb shr 24'u32))
      let wu0 = dU * cfloat(cast[int8](qUa and 0xFF'u32))
      let wu1 = dU * cfloat(cast[int8]((qUa shr 8'u32) and 0xFF'u32))
      let wu2 = dU * cfloat(cast[int8]((qUa shr 16'u32) and 0xFF'u32))
      let wu3 = dU * cfloat(cast[int8](qUa shr 24'u32))
      let wu4 = dU * cfloat(cast[int8](qUb and 0xFF'u32))
      let wu5 = dU * cfloat(cast[int8]((qUb shr 8'u32) and 0xFF'u32))
      let wu6 = dU * cfloat(cast[int8]((qUb shr 16'u32) and 0xFF'u32))
      let wu7 = dU * cfloat(cast[int8](qUb shr 24'u32))
      template doT(xBase: cint, accG, accU: var cfloat) =
        block:
          var x0, x1, x2, x3: cfloat
          loadX4(xArr, xBase + xb, x0, x1, x2, x3)
          accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3, accG))))
          accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3, accU))))
          loadX4(xArr, xBase + xb + 4'i32, x0, x1, x2, x3)
          accG = hippoFmaf(wg4, x0, hippoFmaf(wg5, x1, hippoFmaf(wg6, x2, hippoFmaf(wg7, x3, accG))))
          accU = hippoFmaf(wu4, x0, hippoFmaf(wu5, x1, hippoFmaf(wu6, x2, hippoFmaf(wu7, x3, accU))))
      if cnt == 4'i32:
        doT(xB0, g0, u0)
        when defined(HippoRuntime) and HippoRuntime == "HIP":
          wmmaSchedBarrierDev()
        doT(xB1, g1, u1)
        when defined(HippoRuntime) and HippoRuntime == "HIP":
          wmmaSchedBarrierDev()
        doT(xB2, g2, u2)
        when defined(HippoRuntime) and HippoRuntime == "HIP":
          wmmaSchedBarrierDev()
        doT(xB3, g3, u3)
      else:
        doT(xB0, g0, u0)
        if cnt > 1'i32: doT(xB1, g1, u1)
        if cnt > 2'i32: doT(xB2, g2, u2)
      blkIdx = blkIdx + 8'i32
    emitGroupedGateUp(outArr, dGateUp, ts0, totalSlots, nRows, row, lane, g0, u0)
    if cnt > 1'i32: emitGroupedGateUp(outArr, dGateUp, ts1, totalSlots, nRows, row, lane, g1, u1)
    if cnt > 2'i32: emitGroupedGateUp(outArr, dGateUp, ts2, totalSlots, nRows, row, lane, g2, u2)
    if cnt > 3'i32: emitGroupedGateUp(outArr, dGateUp, ts3, totalSlots, nRows, row, lane, g3, u3)

  template moeGroupedGateUpIQ4XSBody(outArr, xArr: ptr UncheckedArray[cfloat],
                                     wG, wU: ptr UncheckedArray[uint8],
                                     rbG, rbU: int64, nCols, nRows, totalSlots, row, lane: cint,
                                     cnt, ts0, ts1, ts2, ts3: cint, dGateUp: ptr cfloat) =
    let nBlocks = nCols div 256'i32
    let iqLut = iq4nlLut(uint8(lane and 15'i32))
    let blkPar = lane shr 4'i32
    let ib = (lane shr 1'i32) and 7'i32
    let half8 = lane and 1'i32
    let qOff = 8'i64 + int64(ib * 16'i32 + half8 * 8'i32)
    let xOff = ib * 32'i32 + half8 * 8'i32
    let xB0 = (ts0 shr 8'i32) * nCols
    let xB1 = (ts1 shr 8'i32) * nCols
    let xB2 = (ts2 shr 8'i32) * nCols
    let xB3 = (ts3 shr 8'i32) * nCols
    var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
    var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let bo = int64(curBlk) * 136'i64
      let xb = curBlk * 256'i32 + xOff
      let pG = rbG + bo; let pU = rbU + bo
      when declared(hippoLoadU64):
        let hG = hippoLoadU64(addr wG[pG]); let qG64 = hippoLoadU64(addr wG[pG + qOff])
        let hU = hippoLoadU64(addr wU[pU]); let qU64 = hippoLoadU64(addr wU[pU + qOff])
        let qGa = uint32(qG64 and 0xFFFFFFFF'u64); let qGb = uint32(qG64 shr 32'u64)
        let qUa = uint32(qU64 and 0xFFFFFFFF'u64); let qUb = uint32(qU64 shr 32'u64)
      else:
        let hG = uint64(hippoLoadU32(addr wG[pG])) or (uint64(hippoLoadU32(addr wG[pG + 4'i64])) shl 32'u64)
        let qGa = hippoLoadU32(addr wG[pG + qOff]); let qGb = hippoLoadU32(addr wG[pG + qOff + 4'i64])
        let hU = uint64(hippoLoadU32(addr wU[pU])) or (uint64(hippoLoadU32(addr wU[pU + 4'i64])) shl 32'u64)
        let qUa = hippoLoadU32(addr wU[pU + qOff]); let qUb = hippoLoadU32(addr wU[pU + qOff + 4'i64])
      let dlG = iq4xsScaleFromHdr(hG, ib)
      let dlU = iq4xsScaleFromHdr(hU, ib)
      block:
        let wg0 = dlG * shfl(iqLut, cint(qGa and 0x0F'u32))
        let wg1 = dlG * shfl(iqLut, cint((qGa shr 8'u32) and 0x0F'u32))
        let wg2 = dlG * shfl(iqLut, cint((qGa shr 16'u32) and 0x0F'u32))
        let wg3 = dlG * shfl(iqLut, cint((qGa shr 24'u32) and 0x0F'u32))
        let wg4 = dlG * shfl(iqLut, cint(qGb and 0x0F'u32))
        let wg5 = dlG * shfl(iqLut, cint((qGb shr 8'u32) and 0x0F'u32))
        let wg6 = dlG * shfl(iqLut, cint((qGb shr 16'u32) and 0x0F'u32))
        let wg7 = dlG * shfl(iqLut, cint((qGb shr 24'u32) and 0x0F'u32))
        let wu0 = dlU * shfl(iqLut, cint(qUa and 0x0F'u32))
        let wu1 = dlU * shfl(iqLut, cint((qUa shr 8'u32) and 0x0F'u32))
        let wu2 = dlU * shfl(iqLut, cint((qUa shr 16'u32) and 0x0F'u32))
        let wu3 = dlU * shfl(iqLut, cint((qUa shr 24'u32) and 0x0F'u32))
        let wu4 = dlU * shfl(iqLut, cint(qUb and 0x0F'u32))
        let wu5 = dlU * shfl(iqLut, cint((qUb shr 8'u32) and 0x0F'u32))
        let wu6 = dlU * shfl(iqLut, cint((qUb shr 16'u32) and 0x0F'u32))
        let wu7 = dlU * shfl(iqLut, cint((qUb shr 24'u32) and 0x0F'u32))
        template doLo(xBase: cint, accG, accU: var cfloat) =
          block:
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(xArr, xBase + xb, x0, x1, x2, x3); loadX4(xArr, xBase + xb + 4'i32, x4, x5, x6, x7)
            accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3,
                   hippoFmaf(wg4, x4, hippoFmaf(wg5, x5, hippoFmaf(wg6, x6, hippoFmaf(wg7, x7, accG))))))))
            accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3,
                   hippoFmaf(wu4, x4, hippoFmaf(wu5, x5, hippoFmaf(wu6, x6, hippoFmaf(wu7, x7, accU))))))))
        if cnt == 4'i32:
          doLo(xB0, g0, u0); doLo(xB1, g1, u1); doLo(xB2, g2, u2); doLo(xB3, g3, u3)
        else:
          doLo(xB0, g0, u0)
          if cnt > 1'i32: doLo(xB1, g1, u1)
          if cnt > 2'i32: doLo(xB2, g2, u2)
      block:
        let wg0 = dlG * shfl(iqLut, cint((qGa shr 4'u32) and 0x0F'u32))
        let wg1 = dlG * shfl(iqLut, cint((qGa shr 12'u32) and 0x0F'u32))
        let wg2 = dlG * shfl(iqLut, cint((qGa shr 20'u32) and 0x0F'u32))
        let wg3 = dlG * shfl(iqLut, cint(qGa shr 28'u32))
        let wg4 = dlG * shfl(iqLut, cint((qGb shr 4'u32) and 0x0F'u32))
        let wg5 = dlG * shfl(iqLut, cint((qGb shr 12'u32) and 0x0F'u32))
        let wg6 = dlG * shfl(iqLut, cint((qGb shr 20'u32) and 0x0F'u32))
        let wg7 = dlG * shfl(iqLut, cint(qGb shr 28'u32))
        let wu0 = dlU * shfl(iqLut, cint((qUa shr 4'u32) and 0x0F'u32))
        let wu1 = dlU * shfl(iqLut, cint((qUa shr 12'u32) and 0x0F'u32))
        let wu2 = dlU * shfl(iqLut, cint((qUa shr 20'u32) and 0x0F'u32))
        let wu3 = dlU * shfl(iqLut, cint(qUa shr 28'u32))
        let wu4 = dlU * shfl(iqLut, cint((qUb shr 4'u32) and 0x0F'u32))
        let wu5 = dlU * shfl(iqLut, cint((qUb shr 12'u32) and 0x0F'u32))
        let wu6 = dlU * shfl(iqLut, cint((qUb shr 20'u32) and 0x0F'u32))
        let wu7 = dlU * shfl(iqLut, cint(qUb shr 28'u32))
        template doHi(xBase: cint, accG, accU: var cfloat) =
          block:
            var x0, x1, x2, x3, x4, x5, x6, x7: cfloat
            loadX4(xArr, xBase + xb + 16'i32, x0, x1, x2, x3); loadX4(xArr, xBase + xb + 20'i32, x4, x5, x6, x7)
            accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3,
                   hippoFmaf(wg4, x4, hippoFmaf(wg5, x5, hippoFmaf(wg6, x6, hippoFmaf(wg7, x7, accG))))))))
            accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3,
                   hippoFmaf(wu4, x4, hippoFmaf(wu5, x5, hippoFmaf(wu6, x6, hippoFmaf(wu7, x7, accU))))))))
        if cnt == 4'i32:
          doHi(xB0, g0, u0); doHi(xB1, g1, u1); doHi(xB2, g2, u2); doHi(xB3, g3, u3)
        else:
          doHi(xB0, g0, u0)
          if cnt > 1'i32: doHi(xB1, g1, u1)
          if cnt > 2'i32: doHi(xB2, g2, u2)
      blkIdx = blkIdx + 2'i32
    emitGroupedGateUp(outArr, dGateUp, ts0, totalSlots, nRows, row, lane, g0, u0)
    if cnt > 1'i32: emitGroupedGateUp(outArr, dGateUp, ts1, totalSlots, nRows, row, lane, g1, u1)
    if cnt > 2'i32: emitGroupedGateUp(outArr, dGateUp, ts2, totalSlots, nRows, row, lane, g2, u2)
    if cnt > 3'i32: emitGroupedGateUp(outArr, dGateUp, ts3, totalSlots, nRows, row, lane, g3, u3)

  template defineMoeGateUpGroupedTile4SameKernel(procName: untyped, blkBytes: static int, bodyTmpl: untyped) =
    proc procName(interOut, xData: ptr cfloat,
                  wGateExps, wUpExps, wShGate, wShUp: ptr uint8,
                  grpMeta: ptr int32,
                  nCols, nRows, topK: cint, gsb, usb: int64,
                  dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
      ## Grouped Tile4 same-quant MoE+Sh Gate+Up+SiLU (loads each unique/shared expert weight once for <= 4 tokens).
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]: return
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows: return
      let mBase = 1'i32 + g * 6'i32
      let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
      let ts0 = meta[mBase + 2'i32]
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
      let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
      let rowStride = int64(nCols div 256'i32) * int64(blkBytes)
      let isSh = expId < 0'i32
      let wG = cast[ptr UncheckedArray[uint8]](if isSh: wShGate else: wGateExps)
      let wU = cast[ptr UncheckedArray[uint8]](if isSh: wShUp else: wUpExps)
      let rbG = (if isSh: 0'i64 else: int64(expId) * gsb) + int64(row) * rowStride
      let rbU = (if isSh: 0'i64 else: int64(expId) * usb) + int64(row) * rowStride
      let dUse = if isSh: dShGateUp else: dGateUp
      bodyTmpl(cast[ptr UncheckedArray[cfloat]](interOut), cast[ptr UncheckedArray[cfloat]](xData),
               wG, wU, rbG, rbU, nCols, nRows, topK + 1'i32, row, lane, cnt, ts0, ts1, ts2, ts3, dUse)

  template defineMoeGateUpGroupedTile4MixedQ8ShKernel(procName: untyped, rBlkBytes: static int, rBodyTmpl: untyped) =
    proc procName(interOut, xData: ptr cfloat,
                  wGateExps, wUpExps, wShGate, wShUp: ptr uint8,
                  grpMeta: ptr int32,
                  nCols, nRows, topK: cint, gsb, usb: int64,
                  dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
      ## Grouped Tile4 mixed-quant (routed Q4_K/Q5_K + Q8_0 shared) MoE+Sh Gate+Up+SiLU.
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]: return
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows: return
      let mBase = 1'i32 + g * 6'i32
      let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
      let ts0 = meta[mBase + 2'i32]
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
      let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
      let outArr = cast[ptr UncheckedArray[cfloat]](interOut)
      let xArr = cast[ptr UncheckedArray[cfloat]](xData)
      if expId < 0'i32:
        let shStride = int64(nCols div 32'i32) * 34'i64
        let rb = int64(row) * shStride
        moeGroupedGateUpQ8_0Body(outArr, xArr,
                                 cast[ptr UncheckedArray[uint8]](wShGate),
                                 cast[ptr UncheckedArray[uint8]](wShUp),
                                 rb, rb, nCols, nRows, topK + 1'i32, row, lane, cnt, ts0, ts1, ts2, ts3, dShGateUp)
      else:
        let rStride = int64(nCols div 256'i32) * int64(rBlkBytes)
        let rbG = int64(expId) * gsb + int64(row) * rStride
        let rbU = int64(expId) * usb + int64(row) * rStride
        rBodyTmpl(outArr, xArr,
                  cast[ptr UncheckedArray[uint8]](wGateExps),
                  cast[ptr UncheckedArray[uint8]](wUpExps),
                  rbG, rbU, nCols, nRows, topK + 1'i32, row, lane, cnt, ts0, ts1, ts2, ts3, dGateUp)

  template defineMoeGateUpGroupedTile4Mixed256ShKernel(procName: untyped, rBlkBytes: static int, rBodyTmpl: untyped,
                                                       sBlkBytes: static int, sBodyTmpl: untyped) =
    proc procName(interOut, xData: ptr cfloat,
                  wGateExps, wUpExps, wShGate, wShUp: ptr uint8,
                  grpMeta: ptr int32,
                  nCols, nRows, topK: cint, gsb, usb: int64,
                  dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
      ## Grouped Tile4 mixed-quant (256-elem routed + 256-elem shared) MoE+Sh Gate+Up+SiLU.
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]: return
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let row = cint(blockIdx.x) * RowsPerBlock.cint + warpId
      if row >= nRows: return
      let mBase = 1'i32 + g * 6'i32
      let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
      let ts0 = meta[mBase + 2'i32]
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
      let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
      let outArr = cast[ptr UncheckedArray[cfloat]](interOut)
      let xArr = cast[ptr UncheckedArray[cfloat]](xData)
      if expId < 0'i32:
        let shStride = int64(nCols div 256'i32) * int64(sBlkBytes)
        let rb = int64(row) * shStride
        sBodyTmpl(outArr, xArr,
                  cast[ptr UncheckedArray[uint8]](wShGate),
                  cast[ptr UncheckedArray[uint8]](wShUp),
                  rb, rb, nCols, nRows, topK + 1'i32, row, lane, cnt, ts0, ts1, ts2, ts3, dShGateUp)
      else:
        let rStride = int64(nCols div 256'i32) * int64(rBlkBytes)
        let rbG = int64(expId) * gsb + int64(row) * rStride
        let rbU = int64(expId) * usb + int64(row) * rStride
        rBodyTmpl(outArr, xArr,
                  cast[ptr UncheckedArray[uint8]](wGateExps),
                  cast[ptr UncheckedArray[uint8]](wUpExps),
                  rbG, rbU, nCols, nRows, topK + 1'i32, row, lane, cnt, ts0, ts1, ts2, ts3, dGateUp)

  defineMoeGateUpGroupedTile4SameKernel(moeGateUpSiluGroupedTile4Q4KKernel, 144, moeGroupedGateUpQ4KBody)
  defineMoeGateUpGroupedTile4SameKernel(moeGateUpSiluGroupedTile4Q6KKernel, 210, moeGroupedGateUpQ6KBody)
  defineMoeGateUpGroupedTile4SameKernel(moeGateUpSiluGroupedTile4IQ4XSKernel, 136, moeGroupedGateUpIQ4XSBody)
  defineMoeGateUpGroupedTile4MixedQ8ShKernel(moeGateUpSiluGroupedTile4Q4K_Q8_0Kernel, 144, moeGroupedGateUpQ4KBody)
  defineMoeGateUpGroupedTile4MixedQ8ShKernel(moeGateUpSiluGroupedTile4Q5K_Q8_0Kernel, 176, moeGroupedGateUpQ5KBody)
  defineMoeGateUpGroupedTile4MixedQ8ShKernel(moeGateUpSiluGroupedTile4Q6K_Q8_0Kernel, 210, moeGroupedGateUpQ6KBody)
  defineMoeGateUpGroupedTile4MixedQ8ShKernel(moeGateUpSiluGroupedTile4IQ4XS_Q8_0Kernel, 136, moeGroupedGateUpIQ4XSBody)
  defineMoeGateUpGroupedTile4Mixed256ShKernel(moeGateUpSiluGroupedTile4IQ4XS_Q6KKernel, 136, moeGroupedGateUpIQ4XSBody, 210, moeGroupedGateUpQ6KBody)
  defineMoeGateUpGroupedTile4Mixed256ShKernel(moeGateUpSiluGroupedTile4IQ4XS_Q4KKernel, 136, moeGroupedGateUpIQ4XSBody, 144, moeGroupedGateUpQ4KBody)

when HasWmma16 and HippoWarpSize >= 32 and declared(wmmaFdot2Dev):
  template moeLoadU64Opt163(p: pointer): uint64 =
    when declared(hippoLoadU64):
      hippoLoadU64(cast[ptr uint8](p))
    else:
      let pb = cast[ptr UncheckedArray[uint8]](p)
      uint64(hippoLoadU32(addr pb[0])) or (uint64(hippoLoadU32(addr pb[4])) shl 32'u64)

  template moeLoadU64AlignedOpt163(p: pointer): uint64 =
    when declared(hippoLoadU64Aligned):
      hippoLoadU64Aligned(cast[ptr uint8](p))
    else:
      moeLoadU64Opt163(p)

  template emitGroupedGateUpOpt163(interOut: pointer, outFp16: static bool,
                                   dGateUp: ptr cfloat,
                                   ts, totalSlots, nRows, row, lane: cint, gv, uv: cfloat) =
    var sg = warpReduceSum(gv)
    var su = warpReduceSum(uv)
    if lane == 0'i32:
      let slot = ts and 0xFF'i32
      let tok = ts shr 8'i32
      let routedK = totalSlots - 1'i32
      if dGateUp != nil:
        let dArr = cast[ptr UncheckedArray[cfloat]](dGateUp)
        let dBase = if slot < routedK:
                      int64(tok * routedK + slot) * int64(2'i32 * nRows)
                    else:
                      int64(tok) * int64(2'i32 * nRows)
        sg = sg + dArr[dBase + int64(row)]
        su = su + dArr[dBase + int64(nRows + row)]
      let val = (sg / (1.0'f32 + hippoExpf(-sg))) * su
      let idx = (tok * totalSlots + slot) * nRows + row
      when outFp16:
        cast[ptr UncheckedArray[uint16]](interOut)[idx] = hippoFloatToHalf(val)
      else:
        cast[ptr UncheckedArray[cfloat]](interOut)[idx] = val

  template defineMoeGateUpGroupedTile4Q4KPipeWF16Kernel(procName: untyped, outFp16: static bool) =
    proc procName(interOut, x16Data: ptr cfloat,
                  wGateExps, wUpExps, wShGate, wShUp: ptr uint8,
                  grpMeta: ptr int32,
                  nCols, nRows, topK: cint, gsb, usb: int64,
                  dGateUp, dShGateUp: ptr cfloat) {.hippoGlobal.} =
      ## Opt #163: 4W (128T) PipeW FP16-x fdot2 grouped Tile4 MoE+Sh Q4_K Gate+Up+SiLU (F32 or FP16 interOut).
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]: return
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let row = cint(blockIdx.x) * 4'i32 + warpId
      if row >= nRows: return
      let mBase = 1'i32 + g * 6'i32
      let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
      let ts0 = meta[mBase + 2'i32]
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
      let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
      let nBlocks = nCols shr 8'i32
      let rowStride = int64(nBlocks) * 144'i64
      let isSh = expId < 0'i32
      let wG = cast[ptr UncheckedArray[uint8]](if isSh: wShGate else: wGateExps)
      let wU = cast[ptr UncheckedArray[uint8]](if isSh: wShUp else: wUpExps)
      let rbG = (if isSh: 0'i64 else: int64(expId) * gsb) + int64(row) * rowStride
      let rbU = (if isSh: 0'i64 else: int64(expId) * usb) + int64(row) * rowStride
      let dUse = if isSh: dShGateUp else: dGateUp
      let x16 = cast[ptr UncheckedArray[uint16]](x16Data)

      let blkPar = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let gLane = lane and 3'i32
      let qOff = int64(16'i32 + sub2 * 32'i32 + gLane * 8'i32)
      let xOff = sub2 * 64'i32 + gLane * 8'i32
      let xB0 = (ts0 shr 8'i32) * nCols
      let xB1 = (ts1 shr 8'i32) * nCols
      let xB2 = (ts2 shr 8'i32) * nCols
      let xB3 = (ts3 shr 8'i32) * nCols
      var g0 = 0.0'f32; var g1 = 0.0'f32; var g2 = 0.0'f32; var g3 = 0.0'f32
      var u0 = 0.0'f32; var u1 = 0.0'f32; var u2 = 0.0'f32; var u3 = 0.0'f32

      var hGa, hGb, qG, hUa, hUb, qU: uint64
      if blkPar < nBlocks:
        let pG0 = rbG + int64(blkPar) * 144'i64
        let pU0 = rbU + int64(blkPar) * 144'i64
        hGa = moeLoadU64AlignedOpt163(addr wG[pG0]); hGb = moeLoadU64AlignedOpt163(addr wG[pG0 + 8'i64]); qG = moeLoadU64AlignedOpt163(addr wG[pG0 + qOff])
        hUa = moeLoadU64AlignedOpt163(addr wU[pU0]); hUb = moeLoadU64AlignedOpt163(addr wU[pU0 + 8'i64]); qU = moeLoadU64AlignedOpt163(addr wU[pU0 + qOff])

      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        if curBlk < nBlocks:
          let cHGa = hGa; let cHGb = hGb; let cQG = qG
          let cHUa = hUa; let cHUb = hUb; let cQU = qU
          let nxtBlk = curBlk + 2'i32
          if nxtBlk < nBlocks:
            let npG = rbG + int64(nxtBlk) * 144'i64
            let npU = rbU + int64(nxtBlk) * 144'i64
            hGa = moeLoadU64AlignedOpt163(addr wG[npG]); hGb = moeLoadU64AlignedOpt163(addr wG[npG + 8'i64]); qG = moeLoadU64AlignedOpt163(addr wG[npG + qOff])
            hUa = moeLoadU64AlignedOpt163(addr wU[npU]); hUb = moeLoadU64AlignedOpt163(addr wU[npU + 8'i64]); qU = moeLoadU64AlignedOpt163(addr wU[npU + qOff])
          let ddmG = uint32(cHGa and 0xFFFFFFFF'u64); let swG0 = uint32(cHGa shr 32'u64)
          let swG1 = uint32(cHGb and 0xFFFFFFFF'u64); let swG2 = uint32(cHGb shr 32'u64)
          let qGa = uint32(cQG and 0xFFFFFFFF'u64); let qGb = uint32(cQG shr 32'u64)
          let ddmU = uint32(cHUa and 0xFFFFFFFF'u64); let swU0 = uint32(cHUa shr 32'u64)
          let swU1 = uint32(cHUb and 0xFFFFFFFF'u64); let swU2 = uint32(cHUb shr 32'u64)
          let qUa = uint32(cQU and 0xFFFFFFFF'u64); let qUb = uint32(cQU shr 32'u64)
          let dG = hippoHalfToFloat(uint16(ddmG and 0xFFFF'u32)); let dmG = hippoHalfToFloat(uint16(ddmG shr 16'u32))
          let dU = hippoHalfToFloat(uint16(ddmU and 0xFFFF'u32)); let dmU = hippoHalfToFloat(uint16(ddmU shr 16'u32))
          var scG0, mnG0, scG1, mnG1, scU0, mnU0, scU1, mnU1: uint32
          getScaleMinK4PairWords(sub2, swG0, swG1, swG2, scG0, mnG0, scG1, mnG1)
          getScaleMinK4PairWords(sub2, swU0, swU1, swU2, scU0, mnU0, scU1, mnU1)
          let dsG0 = dG * cfloat(scG0); let mdG0 = -(dmG * cfloat(mnG0))
          let dsG1 = dG * cfloat(scG1); let mdG1 = -(dmG * cfloat(mnG1))
          let dsU0 = dU * cfloat(scU0); let mdU0 = -(dmU * cfloat(mnU0))
          let dsU1 = dU * cfloat(scU1); let mdU1 = -(dmU * cfloat(mnU1))
          let xb = curBlk * 256'i32 + xOff
          block:
            when HippoRuntime == "CUDA":
              let wg0 = hippoFmaf(dsG0, cfloat(qGa and 0x0F'u32), mdG0)
              let wg1 = hippoFmaf(dsG0, cfloat((qGa shr 8'u32) and 0x0F'u32), mdG0)
              let wg2 = hippoFmaf(dsG0, cfloat((qGa shr 16'u32) and 0x0F'u32), mdG0)
              let wg3 = hippoFmaf(dsG0, cfloat((qGa shr 24'u32) and 0x0F'u32), mdG0)
              let wg4 = hippoFmaf(dsG0, cfloat(qGb and 0x0F'u32), mdG0)
              let wg5 = hippoFmaf(dsG0, cfloat((qGb shr 8'u32) and 0x0F'u32), mdG0)
              let wg6 = hippoFmaf(dsG0, cfloat((qGb shr 16'u32) and 0x0F'u32), mdG0)
              let wg7 = hippoFmaf(dsG0, cfloat((qGb shr 24'u32) and 0x0F'u32), mdG0)
              let wu0 = hippoFmaf(dsU0, cfloat(qUa and 0x0F'u32), mdU0)
              let wu1 = hippoFmaf(dsU0, cfloat((qUa shr 8'u32) and 0x0F'u32), mdU0)
              let wu2 = hippoFmaf(dsU0, cfloat((qUa shr 16'u32) and 0x0F'u32), mdU0)
              let wu3 = hippoFmaf(dsU0, cfloat((qUa shr 24'u32) and 0x0F'u32), mdU0)
              let wu4 = hippoFmaf(dsU0, cfloat(qUb and 0x0F'u32), mdU0)
              let wu5 = hippoFmaf(dsU0, cfloat((qUb shr 8'u32) and 0x0F'u32), mdU0)
              let wu6 = hippoFmaf(dsU0, cfloat((qUb shr 16'u32) and 0x0F'u32), mdU0)
              let wu7 = hippoFmaf(dsU0, cfloat((qUb shr 24'u32) and 0x0F'u32), mdU0)
              template doLo(xBase: cint, accG, accU: var cfloat) =
                let v0 = moeLoadU64AlignedOpt163(addr x16[xBase + xb])
                let v1 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 4'i32])
                let xf0 = hippoHalfToFloat(uint16(v0 and 0xFFFF'u64))
                let xf1 = hippoHalfToFloat(uint16((v0 shr 16'u64) and 0xFFFF'u64))
                let xf2 = hippoHalfToFloat(uint16((v0 shr 32'u64) and 0xFFFF'u64))
                let xf3 = hippoHalfToFloat(uint16(v0 shr 48'u64))
                let xf4 = hippoHalfToFloat(uint16(v1 and 0xFFFF'u64))
                let xf5 = hippoHalfToFloat(uint16((v1 shr 16'u64) and 0xFFFF'u64))
                let xf6 = hippoHalfToFloat(uint16((v1 shr 32'u64) and 0xFFFF'u64))
                let xf7 = hippoHalfToFloat(uint16(v1 shr 48'u64))
                accG = hippoFmaf(wg0, xf0, hippoFmaf(wg1, xf1, hippoFmaf(wg2, xf2, hippoFmaf(wg3, xf3,
                       hippoFmaf(wg4, xf4, hippoFmaf(wg5, xf5, hippoFmaf(wg6, xf6, hippoFmaf(wg7, xf7, accG))))))))
                accU = hippoFmaf(wu0, xf0, hippoFmaf(wu1, xf1, hippoFmaf(wu2, xf2, hippoFmaf(wu3, xf3,
                       hippoFmaf(wu4, xf4, hippoFmaf(wu5, xf5, hippoFmaf(wu6, xf6, hippoFmaf(wu7, xf7, accU))))))))
            else:
              let wg01 = wmmaPackHalf2Dev(hippoFmaf(dsG0, cfloat(qGa and 0x0F'u32), mdG0), hippoFmaf(dsG0, cfloat((qGa shr 8'u32) and 0x0F'u32), mdG0))
              let wg23 = wmmaPackHalf2Dev(hippoFmaf(dsG0, cfloat((qGa shr 16'u32) and 0x0F'u32), mdG0), hippoFmaf(dsG0, cfloat((qGa shr 24'u32) and 0x0F'u32), mdG0))
              let wg45 = wmmaPackHalf2Dev(hippoFmaf(dsG0, cfloat(qGb and 0x0F'u32), mdG0), hippoFmaf(dsG0, cfloat((qGb shr 8'u32) and 0x0F'u32), mdG0))
              let wg67 = wmmaPackHalf2Dev(hippoFmaf(dsG0, cfloat((qGb shr 16'u32) and 0x0F'u32), mdG0), hippoFmaf(dsG0, cfloat((qGb shr 24'u32) and 0x0F'u32), mdG0))
              let wu01 = wmmaPackHalf2Dev(hippoFmaf(dsU0, cfloat(qUa and 0x0F'u32), mdU0), hippoFmaf(dsU0, cfloat((qUa shr 8'u32) and 0x0F'u32), mdU0))
              let wu23 = wmmaPackHalf2Dev(hippoFmaf(dsU0, cfloat((qUa shr 16'u32) and 0x0F'u32), mdU0), hippoFmaf(dsU0, cfloat((qUa shr 24'u32) and 0x0F'u32), mdU0))
              let wu45 = wmmaPackHalf2Dev(hippoFmaf(dsU0, cfloat(qUb and 0x0F'u32), mdU0), hippoFmaf(dsU0, cfloat((qUb shr 8'u32) and 0x0F'u32), mdU0))
              let wu67 = wmmaPackHalf2Dev(hippoFmaf(dsU0, cfloat((qUb shr 16'u32) and 0x0F'u32), mdU0), hippoFmaf(dsU0, cfloat((qUb shr 24'u32) and 0x0F'u32), mdU0))
              template doLo(xBase: cint, accG, accU: var cfloat) =
                let v0 = moeLoadU64AlignedOpt163(addr x16[xBase + xb])
                let v1 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 4'i32])
                let x01 = uint32(v0 and 0xFFFFFFFF'u64); let x23 = uint32(v0 shr 32'u64)
                let x45 = uint32(v1 and 0xFFFFFFFF'u64); let x67 = uint32(v1 shr 32'u64)
                accG = wmmaFdot2Dev(wg67, x67, wmmaFdot2Dev(wg45, x45, wmmaFdot2Dev(wg23, x23, wmmaFdot2Dev(wg01, x01, accG))))
                accU = wmmaFdot2Dev(wu67, x67, wmmaFdot2Dev(wu45, x45, wmmaFdot2Dev(wu23, x23, wmmaFdot2Dev(wu01, x01, accU))))
            if cnt == 1'i32: doLo(xB0, g0, u0)
            elif cnt == 4'i32: doLo(xB0, g0, u0); doLo(xB1, g1, u1); doLo(xB2, g2, u2); doLo(xB3, g3, u3)
            elif cnt == 2'i32: doLo(xB0, g0, u0); doLo(xB1, g1, u1)
            else: doLo(xB0, g0, u0); doLo(xB1, g1, u1); doLo(xB2, g2, u2)
          block:
            when HippoRuntime == "CUDA":
              let wg0 = hippoFmaf(dsG1, cfloat((qGa shr 4'u32) and 0x0F'u32), mdG1)
              let wg1 = hippoFmaf(dsG1, cfloat((qGa shr 12'u32) and 0x0F'u32), mdG1)
              let wg2 = hippoFmaf(dsG1, cfloat((qGa shr 20'u32) and 0x0F'u32), mdG1)
              let wg3 = hippoFmaf(dsG1, cfloat(qGa shr 28'u32), mdG1)
              let wg4 = hippoFmaf(dsG1, cfloat((qGb shr 4'u32) and 0x0F'u32), mdG1)
              let wg5 = hippoFmaf(dsG1, cfloat((qGb shr 12'u32) and 0x0F'u32), mdG1)
              let wg6 = hippoFmaf(dsG1, cfloat((qGb shr 20'u32) and 0x0F'u32), mdG1)
              let wg7 = hippoFmaf(dsG1, cfloat(qGb shr 28'u32), mdG1)
              let wu0 = hippoFmaf(dsU1, cfloat((qUa shr 4'u32) and 0x0F'u32), mdU1)
              let wu1 = hippoFmaf(dsU1, cfloat((qUa shr 12'u32) and 0x0F'u32), mdU1)
              let wu2 = hippoFmaf(dsU1, cfloat((qUa shr 20'u32) and 0x0F'u32), mdU1)
              let wu3 = hippoFmaf(dsU1, cfloat(qUa shr 28'u32), mdU1)
              let wu4 = hippoFmaf(dsU1, cfloat((qUb shr 4'u32) and 0x0F'u32), mdU1)
              let wu5 = hippoFmaf(dsU1, cfloat((qUb shr 12'u32) and 0x0F'u32), mdU1)
              let wu6 = hippoFmaf(dsU1, cfloat((qUb shr 20'u32) and 0x0F'u32), mdU1)
              let wu7 = hippoFmaf(dsU1, cfloat(qUb shr 28'u32), mdU1)
              template doHi(xBase: cint, accG, accU: var cfloat) =
                let v0 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 32'i32])
                let v1 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 36'i32])
                let xf0 = hippoHalfToFloat(uint16(v0 and 0xFFFF'u64))
                let xf1 = hippoHalfToFloat(uint16((v0 shr 16'u64) and 0xFFFF'u64))
                let xf2 = hippoHalfToFloat(uint16((v0 shr 32'u64) and 0xFFFF'u64))
                let xf3 = hippoHalfToFloat(uint16(v0 shr 48'u64))
                let xf4 = hippoHalfToFloat(uint16(v1 and 0xFFFF'u64))
                let xf5 = hippoHalfToFloat(uint16((v1 shr 16'u64) and 0xFFFF'u64))
                let xf6 = hippoHalfToFloat(uint16((v1 shr 32'u64) and 0xFFFF'u64))
                let xf7 = hippoHalfToFloat(uint16(v1 shr 48'u64))
                accG = hippoFmaf(wg0, xf0, hippoFmaf(wg1, xf1, hippoFmaf(wg2, xf2, hippoFmaf(wg3, xf3,
                       hippoFmaf(wg4, xf4, hippoFmaf(wg5, xf5, hippoFmaf(wg6, xf6, hippoFmaf(wg7, xf7, accG))))))))
                accU = hippoFmaf(wu0, xf0, hippoFmaf(wu1, xf1, hippoFmaf(wu2, xf2, hippoFmaf(wu3, xf3,
                       hippoFmaf(wu4, xf4, hippoFmaf(wu5, xf5, hippoFmaf(wu6, xf6, hippoFmaf(wu7, xf7, accU))))))))
            else:
              let wg01 = wmmaPackHalf2Dev(hippoFmaf(dsG1, cfloat((qGa shr 4'u32) and 0x0F'u32), mdG1), hippoFmaf(dsG1, cfloat((qGa shr 12'u32) and 0x0F'u32), mdG1))
              let wg23 = wmmaPackHalf2Dev(hippoFmaf(dsG1, cfloat((qGa shr 20'u32) and 0x0F'u32), mdG1), hippoFmaf(dsG1, cfloat(qGa shr 28'u32), mdG1))
              let wg45 = wmmaPackHalf2Dev(hippoFmaf(dsG1, cfloat((qGb shr 4'u32) and 0x0F'u32), mdG1), hippoFmaf(dsG1, cfloat((qGb shr 12'u32) and 0x0F'u32), mdG1))
              let wg67 = wmmaPackHalf2Dev(hippoFmaf(dsG1, cfloat((qGb shr 20'u32) and 0x0F'u32), mdG1), hippoFmaf(dsG1, cfloat(qGb shr 28'u32), mdG1))
              let wu01 = wmmaPackHalf2Dev(hippoFmaf(dsU1, cfloat((qUa shr 4'u32) and 0x0F'u32), mdU1), hippoFmaf(dsU1, cfloat((qUa shr 12'u32) and 0x0F'u32), mdU1))
              let wu23 = wmmaPackHalf2Dev(hippoFmaf(dsU1, cfloat((qUa shr 20'u32) and 0x0F'u32), mdU1), hippoFmaf(dsU1, cfloat(qUa shr 28'u32), mdU1))
              let wu45 = wmmaPackHalf2Dev(hippoFmaf(dsU1, cfloat((qUb shr 4'u32) and 0x0F'u32), mdU1), hippoFmaf(dsU1, cfloat((qUb shr 12'u32) and 0x0F'u32), mdU1))
              let wu67 = wmmaPackHalf2Dev(hippoFmaf(dsU1, cfloat((qUb shr 20'u32) and 0x0F'u32), mdU1), hippoFmaf(dsU1, cfloat(qUb shr 28'u32), mdU1))
              template doHi(xBase: cint, accG, accU: var cfloat) =
                let v0 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 32'i32])
                let v1 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 36'i32])
                let x01 = uint32(v0 and 0xFFFFFFFF'u64); let x23 = uint32(v0 shr 32'u64)
                let x45 = uint32(v1 and 0xFFFFFFFF'u64); let x67 = uint32(v1 shr 32'u64)
                accG = wmmaFdot2Dev(wg67, x67, wmmaFdot2Dev(wg45, x45, wmmaFdot2Dev(wg23, x23, wmmaFdot2Dev(wg01, x01, accG))))
                accU = wmmaFdot2Dev(wu67, x67, wmmaFdot2Dev(wu45, x45, wmmaFdot2Dev(wu23, x23, wmmaFdot2Dev(wu01, x01, accU))))
            if cnt == 1'i32: doHi(xB0, g0, u0)
            elif cnt == 4'i32: doHi(xB0, g0, u0); doHi(xB1, g1, u1); doHi(xB2, g2, u2); doHi(xB3, g3, u3)
            elif cnt == 2'i32: doHi(xB0, g0, u0); doHi(xB1, g1, u1)
            else: doHi(xB0, g0, u0); doHi(xB1, g1, u1); doHi(xB2, g2, u2)
        blkIdx = blkIdx + 2'i32
      let totalSlots = topK + 1'i32
      emitGroupedGateUpOpt163(interOut, outFp16, dUse, ts0, totalSlots, nRows, row, lane, g0, u0)
      if cnt > 1'i32: emitGroupedGateUpOpt163(interOut, outFp16, dUse, ts1, totalSlots, nRows, row, lane, g1, u1)
      if cnt > 2'i32: emitGroupedGateUpOpt163(interOut, outFp16, dUse, ts2, totalSlots, nRows, row, lane, g2, u2)
      if cnt > 3'i32: emitGroupedGateUpOpt163(interOut, outFp16, dUse, ts3, totalSlots, nRows, row, lane, g3, u3)

  defineMoeGateUpGroupedTile4Q4KPipeWF16Kernel(moeGateUpSiluGroupedTile4Q4KPipeWF16XKernel, false)
  defineMoeGateUpGroupedTile4Q4KPipeWF16Kernel(moeGateUpSiluGroupedTile4Q4KPipeWF16XF16OutKernel, true)

proc canMoeGateUpGroupedTile4WithSh*(gateExps, upExps, shGate, shUp: GpuQuantMatrix,
                                     topK, seqLen: int): bool =
  ## Return true when small-batch (seqLen in 2..16) grouped Tile4 MoE+Sh Gate+Up+SiLU is supported.
  when HippoWarpSize >= 32:
    if seqLen < 2 or seqLen > 16 or topK <= 0 or seqLen * topK > 256 or
       gateExps.qType != upExps.qType or shGate.qType != shUp.qType or
       shGate.nRows != gateExps.nRows or (gateExps.nCols and 511) != 0:
      return false
    let rType = gateExps.qType; let sType = shGate.qType
    (rType == GgmlTypeQ4K and sType == GgmlTypeQ4K) or
      (rType == GgmlTypeQ6K and sType == GgmlTypeQ6K) or
      (rType == GgmlTypeIQ4XS and sType in [GgmlTypeIQ4XS, GgmlTypeQ8_0, GgmlTypeQ6K, GgmlTypeQ4K]) or
      (rType == GgmlTypeQ4K and sType == GgmlTypeQ8_0) or
      (rType == GgmlTypeQ5K and sType == GgmlTypeQ8_0) or
      (rType == GgmlTypeQ6K and sType == GgmlTypeQ8_0)
  else:
    false

proc canMoeGateUpGroupedTile4PipeWF16WithSh*(gateExps, upExps, shGate, shUp: GpuQuantMatrix,
                                             topK, seqLen: int): bool =
  ## Return true when Opt #163/#165/#173 PipeW FP16-x fdot2 Tile4 MoE+Sh Q4_K Gate+Up+SiLU is supported (seqLen in 2..16).
  when HasWmma16 and HippoWarpSize >= 32 and declared(wmmaFdot2Dev):
    return gpuSupportsWmma16() and seqLen >= 2 and seqLen <= 16 and
      canMoeGateUpGroupedTile4WithSh(gateExps, upExps, shGate, shUp, topK, seqLen) and
      gateExps.qType == GgmlTypeQ4K and shGate.qType == GgmlTypeQ4K
  else:
    discard gateExps; discard upExps; discard shGate; discard shUp; discard topK; discard seqLen
    return false

proc gpuMoeGateUpSiluGroupedTile4WithSh*(interOut, x, grpMeta: pointer,
                                         gateExps, upExps, shGate, shUp: GpuQuantMatrix,
                                         topK, seqLen: int, stream: HippoStream,
                                         dGateUp: pointer = nil, dShGateUp: pointer = nil,
                                         xIsFp16 = false, interOutFp16 = false) =
  ## Launch grouped Tile4 MoE+Sh Gate+Up+SiLU reading each unique/shared expert weight once per Tile4 chunk.
  when HippoWarpSize >= 32:
    let maxGroups = ((seqLen + 3) div 4) + seqLen * topK
    var oPtr = interOut; var xPtr = x; var mPtr = grpMeta; var dPtr = dGateUp; var dShPtr = dShGateUp
    var gPtr = gateExps.buf.devPtr; var uPtr = upExps.buf.devPtr
    var sgPtr = shGate.buf.devPtr; var suPtr = shUp.buf.devPtr
    var nc = gateExps.nCols.cint; var nr = gateExps.nRows.cint; var tk = topK.cint
    var gsb = gateExps.sliceBytes.int64; var usb = upExps.sliceBytes.int64
    let rType = gateExps.qType; let sType = shGate.qType
    when HasWmma16 and declared(wmmaFdot2Dev):
      if gpuSupportsWmma16() and xIsFp16 and canMoeGateUpGroupedTile4PipeWF16WithSh(gateExps, upExps, shGate, shUp, topK, seqLen):
        let grid4W = newDim3(((gateExps.nRows + 3) div 4).uint32, maxGroups.uint32)
        let blk4W = newDim3(128'u32)
        if interOutFp16:
          hippoLaunchKernel(moeGateUpSiluGroupedTile4Q4KPipeWF16XF16OutKernel, gridDim = grid4W, blockDim = blk4W, stream = stream,
                            args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
        else:
          hippoLaunchKernel(moeGateUpSiluGroupedTile4Q4KPipeWF16XKernel, gridDim = grid4W, blockDim = blk4W, stream = stream,
                            args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
        return
    else:
      discard xIsFp16; discard interOutFp16
    let grid = newDim3(((gateExps.nRows + RowsPerBlock - 1) div RowsPerBlock).uint32,
                       maxGroups.uint32)
    let blk = newDim3(GpuBlockSize.uint32)
    if rType == GgmlTypeQ4K and sType == GgmlTypeQ4K:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    elif rType == GgmlTypeQ6K and sType == GgmlTypeQ6K:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    elif rType == GgmlTypeIQ4XS and sType == GgmlTypeIQ4XS:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4IQ4XSKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ8_0:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4IQ4XS_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ6K:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4IQ4XS_Q6KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ4K:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4IQ4XS_Q4KKernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    elif rType == GgmlTypeQ4K and sType == GgmlTypeQ8_0:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4Q4K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    elif rType == GgmlTypeQ5K and sType == GgmlTypeQ8_0:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4Q5K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    else:
      hippoLaunchKernel(moeGateUpSiluGroupedTile4Q6K_Q8_0Kernel, gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  else:
    discard dGateUp; discard dShGateUp; discard xIsFp16; discard interOutFp16

# ---------------------------------------------------------------------------
# Opt #81: Small-batch (seqLen in 2..4) Grouped Tile4 MoE+Sh Down + Reduce.
# Reuses grpMeta populated inline by moeRouterTopKWithShGateF32Tile4Kernel
# (zero extra routing, static grid, 100% HIP-Graph safe) so the shared expert
# and every overlapping routed expert load Down weights ONCE across <= 4 tokens.
# ---------------------------------------------------------------------------

when HippoWarpSize >= 32:
  template emitGroupedDownPair(dstArr, wtsArr: ptr UncheckedArray[cfloat],
                               sIdx, nRows, row0, row1: cint, hasR1: bool,
                               lane: cint, va, vb: cfloat) =
    let r0 = warpReduceSum(va)
    let r1 = warpReduceSum(vb)
    if lane == 0'i32:
      let wt = wtsArr[sIdx]
      dstArr[sIdx * nRows + row0] = r0 * wt
      if hasR1:
        dstArr[sIdx * nRows + row1] = r1 * wt

  template moeGroupedDownQ4K2RowBody(dstArr, xArr, wtsArr: ptr UncheckedArray[cfloat],
                                     w: ptr UncheckedArray[uint8],
                                     rb0, rb1: int64, nCols, nRows, row0, row1: cint, hasR1: bool,
                                     lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3: cint) =
    let nBlocks = nCols div 256'i32
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let gLane = lane and 3'i32
    let qOff = int64(16'i32 + sub2 * 32'i32 + gLane * 8'i32)
    let xOff = sub2 * 64'i32 + gLane * 8'i32
    let xB0 = sIdx0 * nCols
    if cnt == 1'i32:
      var a0 = 0.0'f32; var b0 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        let bo = int64(curBlk) * 144'i64
        let xb = curBlk * 256'i32 + xOff
        let p0 = rb0 + bo; let p1 = rb1 + bo
        when declared(hippoLoadU64):
          let h0a = hippoLoadU64(addr w[p0]); let h0b = hippoLoadU64(addr w[p0 + 8'i64]); let q0_64 = hippoLoadU64(addr w[p0 + qOff])
          let h1a = hippoLoadU64(addr w[p1]); let h1b = hippoLoadU64(addr w[p1 + 8'i64]); let q1_64 = hippoLoadU64(addr w[p1 + qOff])
          let ddm0 = uint32(h0a and 0xFFFFFFFF'u64); let sw00 = uint32(h0a shr 32'u64)
          let sw01 = uint32(h0b and 0xFFFFFFFF'u64); let sw02 = uint32(h0b shr 32'u64)
          let qa0 = uint32(q0_64 and 0xFFFFFFFF'u64); let qb0 = uint32(q0_64 shr 32'u64)
          let ddm1 = uint32(h1a and 0xFFFFFFFF'u64); let sw10 = uint32(h1a shr 32'u64)
          let sw11 = uint32(h1b and 0xFFFFFFFF'u64); let sw12 = uint32(h1b shr 32'u64)
          let qa1 = uint32(q1_64 and 0xFFFFFFFF'u64); let qb1 = uint32(q1_64 shr 32'u64)
        else:
          let ddm0 = hippoLoadU32(addr w[p0]); let sw00 = hippoLoadU32(addr w[p0 + 4'i64])
          let sw01 = hippoLoadU32(addr w[p0 + 8'i64]); let sw02 = hippoLoadU32(addr w[p0 + 12'i64])
          let qa0 = hippoLoadU32(addr w[p0 + qOff]); let qb0 = hippoLoadU32(addr w[p0 + qOff + 4'i64])
          let ddm1 = hippoLoadU32(addr w[p1]); let sw10 = hippoLoadU32(addr w[p1 + 4'i64])
          let sw11 = hippoLoadU32(addr w[p1 + 8'i64]); let sw12 = hippoLoadU32(addr w[p1 + 12'i64])
          let qa1 = hippoLoadU32(addr w[p1 + qOff]); let qb1 = hippoLoadU32(addr w[p1 + qOff + 4'i64])
        let d0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32)); let dm0 = hippoHalfToFloat(uint16(ddm0 shr 16))
        var sc00, mn00, sc01, mn01: uint32
        getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
        let ds00 = d0 * cfloat(sc00); let md00 = -(dm0 * cfloat(mn00))
        let ds01 = d0 * cfloat(sc01); let md01 = -(dm0 * cfloat(mn01))
        let d1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32)); let dm1 = hippoHalfToFloat(uint16(ddm1 shr 16))
        var sc10, mn10, sc11, mn11: uint32
        getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
        let ds10 = d1 * cfloat(sc10); let md10 = -(dm1 * cfloat(mn10))
        let ds11 = d1 * cfloat(sc11); let md11 = -(dm1 * cfloat(mn11))
        var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
        loadX4(xArr, xB0 + xb, v0, v1, v2, v3); loadX4(xArr, xB0 + xb + 4'i32, v4, v5, v6, v7)
        let xLo = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))
        template dot4LoD(qa, qb: uint32): cfloat =
          hippoFmaf(cfloat(qa and 0x0F'u32), v0,
          hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), v1,
          hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), v2,
          hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), v3,
          hippoFmaf(cfloat(qb and 0x0F'u32), v4,
          hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), v5,
          hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), v6,
                    cfloat((qb shr 24'u32) and 0x0F'u32) * v7)))))))
        a0 = hippoFmaf(ds00, dot4LoD(qa0, qb0), hippoFmaf(md00, xLo, a0))
        b0 = hippoFmaf(ds10, dot4LoD(qa1, qb1), hippoFmaf(md10, xLo, b0))
        loadX4(xArr, xB0 + xb + 32'i32, v0, v1, v2, v3); loadX4(xArr, xB0 + xb + 36'i32, v4, v5, v6, v7)
        let xHi = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))
        template dot4HiD(qa, qb: uint32): cfloat =
          hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), v0,
          hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), v1,
          hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), v2,
          hippoFmaf(cfloat(qa shr 28'u32), v3,
          hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), v4,
          hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), v5,
          hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), v6,
                    cfloat(qb shr 28'u32) * v7)))))))
        a0 = hippoFmaf(ds01, dot4HiD(qa0, qb0), hippoFmaf(md01, xHi, a0))
        b0 = hippoFmaf(ds11, dot4HiD(qa1, qb1), hippoFmaf(md11, xHi, b0))
        blkIdx = blkIdx + 2'i32
      emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, row0, row1, hasR1, lane, a0, b0)
    else:
      let xB1 = sIdx1 * nCols
      let xB2 = sIdx2 * nCols; let xB3 = sIdx3 * nCols
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        let bo = int64(curBlk) * 144'i64
        let xb = curBlk * 256'i32 + xOff
        let p0 = rb0 + bo; let p1 = rb1 + bo
        when declared(hippoLoadU64):
          let h0a = hippoLoadU64(addr w[p0]); let h0b = hippoLoadU64(addr w[p0 + 8'i64]); let q0_64 = hippoLoadU64(addr w[p0 + qOff])
          let h1a = hippoLoadU64(addr w[p1]); let h1b = hippoLoadU64(addr w[p1 + 8'i64]); let q1_64 = hippoLoadU64(addr w[p1 + qOff])
          let ddm0 = uint32(h0a and 0xFFFFFFFF'u64); let sw00 = uint32(h0a shr 32'u64)
          let sw01 = uint32(h0b and 0xFFFFFFFF'u64); let sw02 = uint32(h0b shr 32'u64)
          let qa0 = uint32(q0_64 and 0xFFFFFFFF'u64); let qb0 = uint32(q0_64 shr 32'u64)
          let ddm1 = uint32(h1a and 0xFFFFFFFF'u64); let sw10 = uint32(h1a shr 32'u64)
          let sw11 = uint32(h1b and 0xFFFFFFFF'u64); let sw12 = uint32(h1b shr 32'u64)
          let qa1 = uint32(q1_64 and 0xFFFFFFFF'u64); let qb1 = uint32(q1_64 shr 32'u64)
        else:
          let ddm0 = hippoLoadU32(addr w[p0]); let sw00 = hippoLoadU32(addr w[p0 + 4'i64])
          let sw01 = hippoLoadU32(addr w[p0 + 8'i64]); let sw02 = hippoLoadU32(addr w[p0 + 12'i64])
          let qa0 = hippoLoadU32(addr w[p0 + qOff]); let qb0 = hippoLoadU32(addr w[p0 + qOff + 4'i64])
          let ddm1 = hippoLoadU32(addr w[p1]); let sw10 = hippoLoadU32(addr w[p1 + 4'i64])
          let sw11 = hippoLoadU32(addr w[p1 + 8'i64]); let sw12 = hippoLoadU32(addr w[p1 + 12'i64])
          let qa1 = hippoLoadU32(addr w[p1 + qOff]); let qb1 = hippoLoadU32(addr w[p1 + qOff + 4'i64])
        let d0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32)); let dm0 = hippoHalfToFloat(uint16(ddm0 shr 16))
        var sc00, mn00, sc01, mn01: uint32
        getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
        let ds00 = d0 * cfloat(sc00); let md00 = -(dm0 * cfloat(mn00))
        let ds01 = d0 * cfloat(sc01); let md01 = -(dm0 * cfloat(mn01))
        let d1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32)); let dm1 = hippoHalfToFloat(uint16(ddm1 shr 16))
        var sc10, mn10, sc11, mn11: uint32
        getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
        let ds10 = d1 * cfloat(sc10); let md10 = -(dm1 * cfloat(mn10))
        let ds11 = d1 * cfloat(sc11); let md11 = -(dm1 * cfloat(mn11))
        block:
          let wa0 = hippoFmaf(ds00, cfloat(qa0 and 0x0F'u32), md00)
          let wa1 = hippoFmaf(ds00, cfloat((qa0 shr 8'u32) and 0x0F'u32), md00)
          let wa2 = hippoFmaf(ds00, cfloat((qa0 shr 16'u32) and 0x0F'u32), md00)
          let wa3 = hippoFmaf(ds00, cfloat((qa0 shr 24'u32) and 0x0F'u32), md00)
          let wa4 = hippoFmaf(ds00, cfloat(qb0 and 0x0F'u32), md00)
          let wa5 = hippoFmaf(ds00, cfloat((qb0 shr 8'u32) and 0x0F'u32), md00)
          let wa6 = hippoFmaf(ds00, cfloat((qb0 shr 16'u32) and 0x0F'u32), md00)
          let wa7 = hippoFmaf(ds00, cfloat((qb0 shr 24'u32) and 0x0F'u32), md00)
          let wb0 = hippoFmaf(ds10, cfloat(qa1 and 0x0F'u32), md10)
          let wb1 = hippoFmaf(ds10, cfloat((qa1 shr 8'u32) and 0x0F'u32), md10)
          let wb2 = hippoFmaf(ds10, cfloat((qa1 shr 16'u32) and 0x0F'u32), md10)
          let wb3 = hippoFmaf(ds10, cfloat((qa1 shr 24'u32) and 0x0F'u32), md10)
          let wb4 = hippoFmaf(ds10, cfloat(qb1 and 0x0F'u32), md10)
          let wb5 = hippoFmaf(ds10, cfloat((qb1 shr 8'u32) and 0x0F'u32), md10)
          let wb6 = hippoFmaf(ds10, cfloat((qb1 shr 16'u32) and 0x0F'u32), md10)
          let wb7 = hippoFmaf(ds10, cfloat((qb1 shr 24'u32) and 0x0F'u32), md10)
          template doLo(xBase: cint, acc0, acc1: var cfloat) =
            block:
              var v0, v1, v2, v3: cfloat
              loadX4(xArr, xBase + xb, v0, v1, v2, v3)
              acc0 = hippoFmaf(wa0, v0, hippoFmaf(wa1, v1, hippoFmaf(wa2, v2, hippoFmaf(wa3, v3, acc0))))
              acc1 = hippoFmaf(wb0, v0, hippoFmaf(wb1, v1, hippoFmaf(wb2, v2, hippoFmaf(wb3, v3, acc1))))
              loadX4(xArr, xBase + xb + 4'i32, v0, v1, v2, v3)
              acc0 = hippoFmaf(wa4, v0, hippoFmaf(wa5, v1, hippoFmaf(wa6, v2, hippoFmaf(wa7, v3, acc0))))
              acc1 = hippoFmaf(wb4, v0, hippoFmaf(wb5, v1, hippoFmaf(wb6, v2, hippoFmaf(wb7, v3, acc1))))
          if cnt == 4'i32:
            doLo(xB0, a0, b0); doLo(xB1, a1, b1); doLo(xB2, a2, b2); doLo(xB3, a3, b3)
          elif cnt == 2'i32:
            doLo(xB0, a0, b0); doLo(xB1, a1, b1)
          else:
            doLo(xB0, a0, b0); doLo(xB1, a1, b1); doLo(xB2, a2, b2)
        block:
          let wa0 = hippoFmaf(ds01, cfloat((qa0 shr 4'u32) and 0x0F'u32), md01)
          let wa1 = hippoFmaf(ds01, cfloat((qa0 shr 12'u32) and 0x0F'u32), md01)
          let wa2 = hippoFmaf(ds01, cfloat((qa0 shr 20'u32) and 0x0F'u32), md01)
          let wa3 = hippoFmaf(ds01, cfloat(qa0 shr 28'u32), md01)
          let wa4 = hippoFmaf(ds01, cfloat((qb0 shr 4'u32) and 0x0F'u32), md01)
          let wa5 = hippoFmaf(ds01, cfloat((qb0 shr 12'u32) and 0x0F'u32), md01)
          let wa6 = hippoFmaf(ds01, cfloat((qb0 shr 20'u32) and 0x0F'u32), md01)
          let wa7 = hippoFmaf(ds01, cfloat(qb0 shr 28'u32), md01)
          let wb0 = hippoFmaf(ds11, cfloat((qa1 shr 4'u32) and 0x0F'u32), md11)
          let wb1 = hippoFmaf(ds11, cfloat((qa1 shr 12'u32) and 0x0F'u32), md11)
          let wb2 = hippoFmaf(ds11, cfloat((qa1 shr 20'u32) and 0x0F'u32), md11)
          let wb3 = hippoFmaf(ds11, cfloat(qa1 shr 28'u32), md11)
          let wb4 = hippoFmaf(ds11, cfloat((qb1 shr 4'u32) and 0x0F'u32), md11)
          let wb5 = hippoFmaf(ds11, cfloat((qb1 shr 12'u32) and 0x0F'u32), md11)
          let wb6 = hippoFmaf(ds11, cfloat((qb1 shr 20'u32) and 0x0F'u32), md11)
          let wb7 = hippoFmaf(ds11, cfloat(qb1 shr 28'u32), md11)
          template doHi(xBase: cint, acc0, acc1: var cfloat) =
            block:
              var v0, v1, v2, v3: cfloat
              loadX4(xArr, xBase + xb + 32'i32, v0, v1, v2, v3)
              acc0 = hippoFmaf(wa0, v0, hippoFmaf(wa1, v1, hippoFmaf(wa2, v2, hippoFmaf(wa3, v3, acc0))))
              acc1 = hippoFmaf(wb0, v0, hippoFmaf(wb1, v1, hippoFmaf(wb2, v2, hippoFmaf(wb3, v3, acc1))))
              loadX4(xArr, xBase + xb + 36'i32, v0, v1, v2, v3)
              acc0 = hippoFmaf(wa4, v0, hippoFmaf(wa5, v1, hippoFmaf(wa6, v2, hippoFmaf(wa7, v3, acc0))))
              acc1 = hippoFmaf(wb4, v0, hippoFmaf(wb5, v1, hippoFmaf(wb6, v2, hippoFmaf(wb7, v3, acc1))))
          if cnt == 4'i32:
            doHi(xB0, a0, b0); doHi(xB1, a1, b1); doHi(xB2, a2, b2); doHi(xB3, a3, b3)
          elif cnt == 2'i32:
            doHi(xB0, a0, b0); doHi(xB1, a1, b1)
          else:
            doHi(xB0, a0, b0); doHi(xB1, a1, b1); doHi(xB2, a2, b2)
        blkIdx = blkIdx + 2'i32
      emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, row0, row1, hasR1, lane, a0, b0)
      emitGroupedDownPair(dstArr, wtsArr, sIdx1, nRows, row0, row1, hasR1, lane, a1, b1)
      if cnt > 2'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx2, nRows, row0, row1, hasR1, lane, a2, b2)
      if cnt > 3'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx3, nRows, row0, row1, hasR1, lane, a3, b3)

  template moeGroupedDownQ5K2RowBody(dstArr, xArr, wtsArr: ptr UncheckedArray[cfloat],
                                     w: ptr UncheckedArray[uint8],
                                     rb0, rb1: int64, nCols, nRows, row0, row1: cint, hasR1: bool,
                                     lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3: cint) =
    let nBlocks = nCols div 256'i32
    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let gLane = lane and 3'i32
    let hOff = int64(16'i32 + gLane * 8'i32)
    let qOff = int64(48'i32 + sub2 * 32'i32 + gLane * 8'i32)
    let xOff = sub2 * 64'i32 + gLane * 8'i32
    let shLo = uint32(sub2 * 2'i32)
    let shHi = shLo + 1'u32
    let xB0 = sIdx0 * nCols; let xB1 = sIdx1 * nCols
    let xB2 = sIdx2 * nCols; let xB3 = sIdx3 * nCols
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let bo = int64(curBlk) * 176'i64
      let xb = curBlk * 256'i32 + xOff
      let p0 = rb0 + bo; let p1 = rb1 + bo
      when declared(hippoLoadU64):
        let h0a = hippoLoadU64(addr w[p0]); let h0b = hippoLoadU64(addr w[p0 + 8'i64])
        let qh0_64 = hippoLoadU64(addr w[p0 + hOff]); let q0_64 = hippoLoadU64(addr w[p0 + qOff])
        let h1a = hippoLoadU64(addr w[p1]); let h1b = hippoLoadU64(addr w[p1 + 8'i64])
        let qh1_64 = hippoLoadU64(addr w[p1 + hOff]); let q1_64 = hippoLoadU64(addr w[p1 + qOff])
        let ddm0 = uint32(h0a and 0xFFFFFFFF'u64); let sw00 = uint32(h0a shr 32'u64)
        let sw01 = uint32(h0b and 0xFFFFFFFF'u64); let sw02 = uint32(h0b shr 32'u64)
        let qha0 = uint32(qh0_64 and 0xFFFFFFFF'u64); let qhb0 = uint32(qh0_64 shr 32'u64)
        let qa0 = uint32(q0_64 and 0xFFFFFFFF'u64); let qb0 = uint32(q0_64 shr 32'u64)
        let ddm1 = uint32(h1a and 0xFFFFFFFF'u64); let sw10 = uint32(h1a shr 32'u64)
        let sw11 = uint32(h1b and 0xFFFFFFFF'u64); let sw12 = uint32(h1b shr 32'u64)
        let qha1 = uint32(qh1_64 and 0xFFFFFFFF'u64); let qhb1 = uint32(qh1_64 shr 32'u64)
        let qa1 = uint32(q1_64 and 0xFFFFFFFF'u64); let qb1 = uint32(q1_64 shr 32'u64)
      else:
        let ddm0 = hippoLoadU32(addr w[p0]); let sw00 = hippoLoadU32(addr w[p0 + 4'i64])
        let sw01 = hippoLoadU32(addr w[p0 + 8'i64]); let sw02 = hippoLoadU32(addr w[p0 + 12'i64])
        let qha0 = hippoLoadU32(addr w[p0 + hOff]); let qhb0 = hippoLoadU32(addr w[p0 + hOff + 4'i64])
        let qa0 = hippoLoadU32(addr w[p0 + qOff]); let qb0 = hippoLoadU32(addr w[p0 + qOff + 4'i64])
        let ddm1 = hippoLoadU32(addr w[p1]); let sw10 = hippoLoadU32(addr w[p1 + 4'i64])
        let sw11 = hippoLoadU32(addr w[p1 + 8'i64]); let sw12 = hippoLoadU32(addr w[p1 + 12'i64])
        let qha1 = hippoLoadU32(addr w[p1 + hOff]); let qhb1 = hippoLoadU32(addr w[p1 + hOff + 4'i64])
        let qa1 = hippoLoadU32(addr w[p1 + qOff]); let qb1 = hippoLoadU32(addr w[p1 + qOff + 4'i64])
      let d0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32)); let dm0 = hippoHalfToFloat(uint16(ddm0 shr 16))
      var sc00, mn00, sc01, mn01: uint32
      getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
      let ds00 = d0 * cfloat(sc00); let md00 = -(dm0 * cfloat(mn00))
      let ds01 = d0 * cfloat(sc01); let md01 = -(dm0 * cfloat(mn01))
      let d1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32)); let dm1 = hippoHalfToFloat(uint16(ddm1 shr 16))
      var sc10, mn10, sc11, mn11: uint32
      getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
      let ds10 = d1 * cfloat(sc10); let md10 = -(dm1 * cfloat(mn10))
      let ds11 = d1 * cfloat(sc11); let md11 = -(dm1 * cfloat(mn11))
      if cnt == 1'i32:
        var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
        loadX4(xArr, xB0 + xb, v0, v1, v2, v3); loadX4(xArr, xB0 + xb + 4'i32, v4, v5, v6, v7)
        let xLo = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))
        template dot5Lo(qa, qb, qha, qhb: uint32): cfloat =
          hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo) and 1'u32) shl 4'u32)), v0,
          hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), v1,
          hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), v2,
          hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), v3,
          hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo) and 1'u32) shl 4'u32)), v4,
          hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), v5,
          hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), v6,
                    cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo) and 1'u32) shl 4'u32)) * v7)))))))
        a0 = hippoFmaf(ds00, dot5Lo(qa0, qb0, qha0, qhb0), hippoFmaf(md00, xLo, a0))
        b0 = hippoFmaf(ds10, dot5Lo(qa1, qb1, qha1, qhb1), hippoFmaf(md10, xLo, b0))
        loadX4(xArr, xB0 + xb + 32'i32, v0, v1, v2, v3); loadX4(xArr, xB0 + xb + 36'i32, v4, v5, v6, v7)
        let xHi = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))
        template dot5Hi(qa, qb, qha, qhb: uint32): cfloat =
          hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi) and 1'u32) shl 4'u32)), v0,
          hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), v1,
          hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), v2,
          hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), v3,
          hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi) and 1'u32) shl 4'u32)), v4,
          hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), v5,
          hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), v6,
                    cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi) and 1'u32) shl 4'u32)) * v7)))))))
        a0 = hippoFmaf(ds01, dot5Hi(qa0, qb0, qha0, qhb0), hippoFmaf(md01, xHi, a0))
        b0 = hippoFmaf(ds11, dot5Hi(qa1, qb1, qha1, qhb1), hippoFmaf(md11, xHi, b0))
      else:
        block:
          let wa0 = hippoFmaf(ds00, cfloat((qa0 and 0x0F'u32) or (((qha0 shr shLo) and 1'u32) shl 4'u32)), md00)
          let wa1 = hippoFmaf(ds00, cfloat(((qa0 shr 8'u32) and 0x0F'u32) or ((((qha0 shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), md00)
          let wa2 = hippoFmaf(ds00, cfloat(((qa0 shr 16'u32) and 0x0F'u32) or ((((qha0 shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), md00)
          let wa3 = hippoFmaf(ds00, cfloat(((qa0 shr 24'u32) and 0x0F'u32) or ((((qha0 shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), md00)
          let wa4 = hippoFmaf(ds00, cfloat((qb0 and 0x0F'u32) or (((qhb0 shr shLo) and 1'u32) shl 4'u32)), md00)
          let wa5 = hippoFmaf(ds00, cfloat(((qb0 shr 8'u32) and 0x0F'u32) or ((((qhb0 shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), md00)
          let wa6 = hippoFmaf(ds00, cfloat(((qb0 shr 16'u32) and 0x0F'u32) or ((((qhb0 shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), md00)
          let wa7 = hippoFmaf(ds00, cfloat(((qb0 shr 24'u32) and 0x0F'u32) or ((((qhb0 shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), md00)
          let wb0 = hippoFmaf(ds10, cfloat((qa1 and 0x0F'u32) or (((qha1 shr shLo) and 1'u32) shl 4'u32)), md10)
          let wb1 = hippoFmaf(ds10, cfloat(((qa1 shr 8'u32) and 0x0F'u32) or ((((qha1 shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), md10)
          let wb2 = hippoFmaf(ds10, cfloat(((qa1 shr 16'u32) and 0x0F'u32) or ((((qha1 shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), md10)
          let wb3 = hippoFmaf(ds10, cfloat(((qa1 shr 24'u32) and 0x0F'u32) or ((((qha1 shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), md10)
          let wb4 = hippoFmaf(ds10, cfloat((qb1 and 0x0F'u32) or (((qhb1 shr shLo) and 1'u32) shl 4'u32)), md10)
          let wb5 = hippoFmaf(ds10, cfloat(((qb1 shr 8'u32) and 0x0F'u32) or ((((qhb1 shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), md10)
          let wb6 = hippoFmaf(ds10, cfloat(((qb1 shr 16'u32) and 0x0F'u32) or ((((qhb1 shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), md10)
          let wb7 = hippoFmaf(ds10, cfloat(((qb1 shr 24'u32) and 0x0F'u32) or ((((qhb1 shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), md10)
          template doLo5(xBase: cint, acc0, acc1: var cfloat) =
            block:
              var v0, v1, v2, v3: cfloat
              loadX4(xArr, xBase + xb, v0, v1, v2, v3)
              acc0 = hippoFmaf(wa0, v0, hippoFmaf(wa1, v1, hippoFmaf(wa2, v2, hippoFmaf(wa3, v3, acc0))))
              acc1 = hippoFmaf(wb0, v0, hippoFmaf(wb1, v1, hippoFmaf(wb2, v2, hippoFmaf(wb3, v3, acc1))))
              loadX4(xArr, xBase + xb + 4'i32, v0, v1, v2, v3)
              acc0 = hippoFmaf(wa4, v0, hippoFmaf(wa5, v1, hippoFmaf(wa6, v2, hippoFmaf(wa7, v3, acc0))))
              acc1 = hippoFmaf(wb4, v0, hippoFmaf(wb5, v1, hippoFmaf(wb6, v2, hippoFmaf(wb7, v3, acc1))))
          if cnt == 4'i32:
            doLo5(xB0, a0, b0); doLo5(xB1, a1, b1); doLo5(xB2, a2, b2); doLo5(xB3, a3, b3)
          elif cnt == 2'i32:
            doLo5(xB0, a0, b0); doLo5(xB1, a1, b1)
          else:
            doLo5(xB0, a0, b0); doLo5(xB1, a1, b1); doLo5(xB2, a2, b2)
        block:
          let wa0 = hippoFmaf(ds01, cfloat(((qa0 shr 4'u32) and 0x0F'u32) or (((qha0 shr shHi) and 1'u32) shl 4'u32)), md01)
          let wa1 = hippoFmaf(ds01, cfloat(((qa0 shr 12'u32) and 0x0F'u32) or ((((qha0 shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), md01)
          let wa2 = hippoFmaf(ds01, cfloat(((qa0 shr 20'u32) and 0x0F'u32) or ((((qha0 shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), md01)
          let wa3 = hippoFmaf(ds01, cfloat((qa0 shr 28'u32) or ((((qha0 shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), md01)
          let wa4 = hippoFmaf(ds01, cfloat(((qb0 shr 4'u32) and 0x0F'u32) or (((qhb0 shr shHi) and 1'u32) shl 4'u32)), md01)
          let wa5 = hippoFmaf(ds01, cfloat(((qb0 shr 12'u32) and 0x0F'u32) or ((((qhb0 shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), md01)
          let wa6 = hippoFmaf(ds01, cfloat(((qb0 shr 20'u32) and 0x0F'u32) or ((((qhb0 shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), md01)
          let wa7 = hippoFmaf(ds01, cfloat((qb0 shr 28'u32) or ((((qhb0 shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), md01)
          let wb0 = hippoFmaf(ds11, cfloat(((qa1 shr 4'u32) and 0x0F'u32) or (((qha1 shr shHi) and 1'u32) shl 4'u32)), md11)
          let wb1 = hippoFmaf(ds11, cfloat(((qa1 shr 12'u32) and 0x0F'u32) or ((((qha1 shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), md11)
          let wb2 = hippoFmaf(ds11, cfloat(((qa1 shr 20'u32) and 0x0F'u32) or ((((qha1 shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), md11)
          let wb3 = hippoFmaf(ds11, cfloat((qa1 shr 28'u32) or ((((qha1 shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), md11)
          let wb4 = hippoFmaf(ds11, cfloat(((qb1 shr 4'u32) and 0x0F'u32) or (((qhb1 shr shHi) and 1'u32) shl 4'u32)), md11)
          let wb5 = hippoFmaf(ds11, cfloat(((qb1 shr 12'u32) and 0x0F'u32) or ((((qhb1 shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), md11)
          let wb6 = hippoFmaf(ds11, cfloat(((qb1 shr 20'u32) and 0x0F'u32) or ((((qhb1 shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), md11)
          let wb7 = hippoFmaf(ds11, cfloat((qb1 shr 28'u32) or ((((qhb1 shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), md11)
          template doHi5(xBase: cint, acc0, acc1: var cfloat) =
            block:
              var v0, v1, v2, v3: cfloat
              loadX4(xArr, xBase + xb + 32'i32, v0, v1, v2, v3)
              acc0 = hippoFmaf(wa0, v0, hippoFmaf(wa1, v1, hippoFmaf(wa2, v2, hippoFmaf(wa3, v3, acc0))))
              acc1 = hippoFmaf(wb0, v0, hippoFmaf(wb1, v1, hippoFmaf(wb2, v2, hippoFmaf(wb3, v3, acc1))))
              loadX4(xArr, xBase + xb + 36'i32, v0, v1, v2, v3)
              acc0 = hippoFmaf(wa4, v0, hippoFmaf(wa5, v1, hippoFmaf(wa6, v2, hippoFmaf(wa7, v3, acc0))))
              acc1 = hippoFmaf(wb4, v0, hippoFmaf(wb5, v1, hippoFmaf(wb6, v2, hippoFmaf(wb7, v3, acc1))))
          if cnt == 4'i32:
            doHi5(xB0, a0, b0); doHi5(xB1, a1, b1); doHi5(xB2, a2, b2); doHi5(xB3, a3, b3)
          elif cnt == 2'i32:
            doHi5(xB0, a0, b0); doHi5(xB1, a1, b1)
          else:
            doHi5(xB0, a0, b0); doHi5(xB1, a1, b1); doHi5(xB2, a2, b2)
      blkIdx = blkIdx + 2'i32
    emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, row0, row1, hasR1, lane, a0, b0)
    if cnt > 1'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx1, nRows, row0, row1, hasR1, lane, a1, b1)
    if cnt > 2'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx2, nRows, row0, row1, hasR1, lane, a2, b2)
    if cnt > 3'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx3, nRows, row0, row1, hasR1, lane, a3, b3)

  template moeGroupedDownQ6K2RowBody(dstArr, xArr, wtsArr: ptr UncheckedArray[cfloat],
                                     w: ptr UncheckedArray[uint8],
                                     rb0, rb1: int64, nCols, nRows, row0, row1: cint, hasR1: bool,
                                     lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3: cint) =
    let nBlocks = nCols div 256'i32
    if cnt == 1'i32:
      let xRow = cast[ptr UncheckedArray[cfloat]](addr xArr[sIdx0 * nCols])
      var v0 = 0.0'f32; var v1 = 0.0'f32
      q6kDualRowDot(w, w, xRow, rb0, rb1, nBlocks, lane, 32'i32, v0, v1)
      emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, row0, row1, hasR1, lane, v0, v1)
    else:
      let half = lane shr 4'i32
      let sub = (lane shr 3'i32) and 1'i32
      let blkPar = (lane shr 2'i32) and 1'i32
      let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
      let xB0 = sIdx0 * nCols; let xB1 = sIdx1 * nCols
      let xB2 = sIdx2 * nCols; let xB3 = sIdx3 * nCols
      var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
      var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
      var blkIdx = 0'i32
      while blkIdx < nBlocks:
        let curBlk = blkIdx + blkPar
        let bo = int64(curBlk) * 210'i64
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        let bs0 = rb0 + bo; let bs1 = rb1 + bo
        let ql0_0 = hippoLoadU32(addr w[bs0 + int64(half * 64'i32 + lOff)])
        let ql1_0 = hippoLoadU32(addr w[bs0 + int64(half * 64'i32 + 32'i32 + lOff)])
        let qh_0 = hippoLoadU32(addr w[bs0 + 128'i64 + int64(half * 32'i32 + lOff)])
        let scB0 = bs0 + 192'i64 + int64(half * 8'i32 + sub)
        let d0 = hippoHalfToFloat(uint16(w[bs0 + 208'i64]) or (uint16(w[bs0 + 209'i64]) shl 8))
        let ql0_1 = hippoLoadU32(addr w[bs1 + int64(half * 64'i32 + lOff)])
        let ql1_1 = hippoLoadU32(addr w[bs1 + int64(half * 64'i32 + 32'i32 + lOff)])
        let qh_1 = hippoLoadU32(addr w[bs1 + 128'i64 + int64(half * 32'i32 + lOff)])
        let scB1 = bs1 + 192'i64 + int64(half * 8'i32 + sub)
        let d1 = hippoHalfToFloat(uint16(w[bs1 + 208'i64]) or (uint16(w[bs1 + 209'i64]) shl 8))
        template dot4Both(qlA, qlB, qhSh, qlSh: uint32, scOff: int64, xOff: cint) =
          block:
            let sA = d0 * cfloat(cast[int8](w[scB0 + scOff]))
            let sB = d1 * cfloat(cast[int8](w[scB1 + scOff]))
            let wa0 = sA * cfloat(cint(((qlA shr qlSh) and 0x0F'u32) or (((qh_0 shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
            let wa1 = sA * cfloat(cint((((qlA shr 8'u32) shr qlSh) and 0x0F'u32) or ((((qh_0 shr 8'u32) shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
            let wa2 = sA * cfloat(cint((((qlA shr 16'u32) shr qlSh) and 0x0F'u32) or ((((qh_0 shr 16'u32) shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
            let wa3 = sA * cfloat(cint((((qlA shr 24'u32) shr qlSh) and 0x0F'u32) or ((((qh_0 shr 24'u32) shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
            let wb0 = sB * cfloat(cint(((qlB shr qlSh) and 0x0F'u32) or (((qh_1 shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
            let wb1 = sB * cfloat(cint((((qlB shr 8'u32) shr qlSh) and 0x0F'u32) or ((((qh_1 shr 8'u32) shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
            let wb2 = sB * cfloat(cint((((qlB shr 16'u32) shr qlSh) and 0x0F'u32) or ((((qh_1 shr 16'u32) shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
            let wb3 = sB * cfloat(cint((((qlB shr 24'u32) shr qlSh) and 0x0F'u32) or ((((qh_1 shr 24'u32) shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
            template oneT(base: cint, accA, accB: var cfloat) =
              var v0, v1, v2, v3: cfloat
              loadX4(xArr, base + xb + xOff, v0, v1, v2, v3)
              accA = hippoFmaf(wa0, v0, hippoFmaf(wa1, v1, hippoFmaf(wa2, v2, hippoFmaf(wa3, v3, accA))))
              accB = hippoFmaf(wb0, v0, hippoFmaf(wb1, v1, hippoFmaf(wb2, v2, hippoFmaf(wb3, v3, accB))))
            if cnt == 4'i32:
              oneT(xB0, a0, b0); oneT(xB1, a1, b1); oneT(xB2, a2, b2); oneT(xB3, a3, b3)
            elif cnt == 2'i32:
              oneT(xB0, a0, b0); oneT(xB1, a1, b1)
            else:
              oneT(xB0, a0, b0); oneT(xB1, a1, b1); oneT(xB2, a2, b2)
        dot4Both(ql0_0, ql0_1, 0'u32, 0'u32, 0'i64, 0'i32)
        dot4Both(ql1_0, ql1_1, 2'u32, 0'u32, 2'i64, 32'i32)
        dot4Both(ql0_0, ql0_1, 4'u32, 4'u32, 4'i64, 64'i32)
        dot4Both(ql1_0, ql1_1, 6'u32, 4'u32, 6'i64, 96'i32)
        blkIdx = blkIdx + 2'i32
      emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, row0, row1, hasR1, lane, a0, b0)
      emitGroupedDownPair(dstArr, wtsArr, sIdx1, nRows, row0, row1, hasR1, lane, a1, b1)
      if cnt > 2'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx2, nRows, row0, row1, hasR1, lane, a2, b2)
      if cnt > 3'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx3, nRows, row0, row1, hasR1, lane, a3, b3)

  template moeGroupedDownQ8_0_2RowBody(dstArr, xArr, wtsArr: ptr UncheckedArray[cfloat],
                                       w: ptr UncheckedArray[uint8],
                                       rb0, rb1: int64, nCols, nRows, row0, row1: cint, hasR1: bool,
                                       lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3: cint) =
    let nBlocks = nCols div 32'i32
    let blkPar = lane shr 2'i32
    let subOff = (lane and 3'i32) * 8'i32
    let xB0 = sIdx0 * nCols; let xB1 = sIdx1 * nCols
    let xB2 = sIdx2 * nCols; let xB3 = sIdx3 * nCols
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let bo = int64(curBlk) * 34'i64
      let xb = curBlk * 32'i32 + subOff
      let p0 = rb0 + bo; let p1 = rb1 + bo
      let d0 = hippoHalfToFloat(cast[ptr uint16](addr w[p0])[])
      let d1 = hippoHalfToFloat(cast[ptr uint16](addr w[p1])[])
      when declared(hippoLoadU64):
        let q0_64 = hippoLoadU64(addr w[p0 + 2'i64 + int64(subOff)])
        let qa0 = uint32(q0_64 and 0xFFFFFFFF'u64); let qb0 = uint32(q0_64 shr 32'u64)
        let q1_64 = hippoLoadU64(addr w[p1 + 2'i64 + int64(subOff)])
        let qa1 = uint32(q1_64 and 0xFFFFFFFF'u64); let qb1 = uint32(q1_64 shr 32'u64)
      else:
        let qa0 = hippoLoadU32(addr w[p0 + 2'i64 + int64(subOff)])
        let qb0 = hippoLoadU32(addr w[p0 + 6'i64 + int64(subOff)])
        let qa1 = hippoLoadU32(addr w[p1 + 2'i64 + int64(subOff)])
        let qb1 = hippoLoadU32(addr w[p1 + 6'i64 + int64(subOff)])
      let wa0 = d0 * cfloat(cast[int8](qa0 and 0xFF'u32))
      let wa1 = d0 * cfloat(cast[int8]((qa0 shr 8'u32) and 0xFF'u32))
      let wa2 = d0 * cfloat(cast[int8]((qa0 shr 16'u32) and 0xFF'u32))
      let wa3 = d0 * cfloat(cast[int8](qa0 shr 24'u32))
      let wa4 = d0 * cfloat(cast[int8](qb0 and 0xFF'u32))
      let wa5 = d0 * cfloat(cast[int8]((qb0 shr 8'u32) and 0xFF'u32))
      let wa6 = d0 * cfloat(cast[int8]((qb0 shr 16'u32) and 0xFF'u32))
      let wa7 = d0 * cfloat(cast[int8](qb0 shr 24'u32))
      let wb0 = d1 * cfloat(cast[int8](qa1 and 0xFF'u32))
      let wb1 = d1 * cfloat(cast[int8]((qa1 shr 8'u32) and 0xFF'u32))
      let wb2 = d1 * cfloat(cast[int8]((qa1 shr 16'u32) and 0xFF'u32))
      let wb3 = d1 * cfloat(cast[int8](qa1 shr 24'u32))
      let wb4 = d1 * cfloat(cast[int8](qb1 and 0xFF'u32))
      let wb5 = d1 * cfloat(cast[int8]((qb1 shr 8'u32) and 0xFF'u32))
      let wb6 = d1 * cfloat(cast[int8]((qb1 shr 16'u32) and 0xFF'u32))
      let wb7 = d1 * cfloat(cast[int8](qb1 shr 24'u32))
      template doT(xBase: cint, acc0, acc1: var cfloat) =
        block:
          var v0, v1, v2, v3: cfloat
          loadX4(xArr, xBase + xb, v0, v1, v2, v3)
          acc0 = hippoFmaf(wa0, v0, hippoFmaf(wa1, v1, hippoFmaf(wa2, v2, hippoFmaf(wa3, v3, acc0))))
          acc1 = hippoFmaf(wb0, v0, hippoFmaf(wb1, v1, hippoFmaf(wb2, v2, hippoFmaf(wb3, v3, acc1))))
          loadX4(xArr, xBase + xb + 4'i32, v0, v1, v2, v3)
          acc0 = hippoFmaf(wa4, v0, hippoFmaf(wa5, v1, hippoFmaf(wa6, v2, hippoFmaf(wa7, v3, acc0))))
          acc1 = hippoFmaf(wb4, v0, hippoFmaf(wb5, v1, hippoFmaf(wb6, v2, hippoFmaf(wb7, v3, acc1))))
      if cnt == 4'i32:
        doT(xB0, a0, b0); doT(xB1, a1, b1); doT(xB2, a2, b2); doT(xB3, a3, b3)
      else:
        doT(xB0, a0, b0)
        if cnt > 1'i32: doT(xB1, a1, b1)
        if cnt > 2'i32: doT(xB2, a2, b2)
      blkIdx = blkIdx + 8'i32
    emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, row0, row1, hasR1, lane, a0, b0)
    if cnt > 1'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx1, nRows, row0, row1, hasR1, lane, a1, b1)
    if cnt > 2'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx2, nRows, row0, row1, hasR1, lane, a2, b2)
    if cnt > 3'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx3, nRows, row0, row1, hasR1, lane, a3, b3)

  template moeGroupedDownIQ4XS2RowBody(dstArr, xArr, wtsArr: ptr UncheckedArray[cfloat],
                                       w: ptr UncheckedArray[uint8],
                                       rb0, rb1: int64, nCols, nRows, row0, row1: cint, hasR1: bool,
                                       lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3: cint) =
    let nBlocks = nCols div 256'i32
    let iqLut = iq4nlLut(uint8(lane and 15'i32))
    let blkPar = lane shr 4'i32
    let ib = (lane shr 1'i32) and 7'i32
    let half8 = lane and 1'i32
    let qOff = 8'i64 + int64(ib * 16'i32 + half8 * 8'i32)
    let xOff = ib * 32'i32 + half8 * 8'i32
    let xB0 = sIdx0 * nCols; let xB1 = sIdx1 * nCols
    let xB2 = sIdx2 * nCols; let xB3 = sIdx3 * nCols
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      let bo = int64(curBlk) * 136'i64
      let xb = curBlk * 256'i32 + xOff
      let p0 = rb0 + bo; let p1 = rb1 + bo
      when declared(hippoLoadU64):
        let h0 = hippoLoadU64(addr w[p0]); let q0_64 = hippoLoadU64(addr w[p0 + qOff])
        let h1 = hippoLoadU64(addr w[p1]); let q1_64 = hippoLoadU64(addr w[p1 + qOff])
        let qa0 = uint32(q0_64 and 0xFFFFFFFF'u64); let qb0 = uint32(q0_64 shr 32'u64)
        let qa1 = uint32(q1_64 and 0xFFFFFFFF'u64); let qb1 = uint32(q1_64 shr 32'u64)
      else:
        let h0 = uint64(hippoLoadU32(addr w[p0])) or (uint64(hippoLoadU32(addr w[p0 + 4'i64])) shl 32'u64)
        let qa0 = hippoLoadU32(addr w[p0 + qOff]); let qb0 = hippoLoadU32(addr w[p0 + qOff + 4'i64])
        let h1 = uint64(hippoLoadU32(addr w[p1])) or (uint64(hippoLoadU32(addr w[p1 + 4'i64])) shl 32'u64)
        let qa1 = hippoLoadU32(addr w[p1 + qOff]); let qb1 = hippoLoadU32(addr w[p1 + qOff + 4'i64])
      let dl0 = iq4xsScaleFromHdr(h0, ib)
      let dl1 = iq4xsScaleFromHdr(h1, ib)
      block:
        let wa0 = dl0 * shfl(iqLut, cint(qa0 and 0x0F'u32))
        let wa1 = dl0 * shfl(iqLut, cint((qa0 shr 8'u32) and 0x0F'u32))
        let wa2 = dl0 * shfl(iqLut, cint((qa0 shr 16'u32) and 0x0F'u32))
        let wa3 = dl0 * shfl(iqLut, cint((qa0 shr 24'u32) and 0x0F'u32))
        let wa4 = dl0 * shfl(iqLut, cint(qb0 and 0x0F'u32))
        let wa5 = dl0 * shfl(iqLut, cint((qb0 shr 8'u32) and 0x0F'u32))
        let wa6 = dl0 * shfl(iqLut, cint((qb0 shr 16'u32) and 0x0F'u32))
        let wa7 = dl0 * shfl(iqLut, cint((qb0 shr 24'u32) and 0x0F'u32))
        let wb0 = dl1 * shfl(iqLut, cint(qa1 and 0x0F'u32))
        let wb1 = dl1 * shfl(iqLut, cint((qa1 shr 8'u32) and 0x0F'u32))
        let wb2 = dl1 * shfl(iqLut, cint((qa1 shr 16'u32) and 0x0F'u32))
        let wb3 = dl1 * shfl(iqLut, cint((qa1 shr 24'u32) and 0x0F'u32))
        let wb4 = dl1 * shfl(iqLut, cint(qb1 and 0x0F'u32))
        let wb5 = dl1 * shfl(iqLut, cint((qb1 shr 8'u32) and 0x0F'u32))
        let wb6 = dl1 * shfl(iqLut, cint((qb1 shr 16'u32) and 0x0F'u32))
        let wb7 = dl1 * shfl(iqLut, cint((qb1 shr 24'u32) and 0x0F'u32))
        template doLo(xBase: cint, acc0, acc1: var cfloat) =
          block:
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            loadX4(xArr, xBase + xb, v0, v1, v2, v3); loadX4(xArr, xBase + xb + 4'i32, v4, v5, v6, v7)
            acc0 = hippoFmaf(wa0, v0, hippoFmaf(wa1, v1, hippoFmaf(wa2, v2, hippoFmaf(wa3, v3,
                   hippoFmaf(wa4, v4, hippoFmaf(wa5, v5, hippoFmaf(wa6, v6, hippoFmaf(wa7, v7, acc0))))))))
            acc1 = hippoFmaf(wb0, v0, hippoFmaf(wb1, v1, hippoFmaf(wb2, v2, hippoFmaf(wb3, v3,
                   hippoFmaf(wb4, v4, hippoFmaf(wb5, v5, hippoFmaf(wb6, v6, hippoFmaf(wb7, v7, acc1))))))))
        if cnt == 4'i32:
          doLo(xB0, a0, b0); doLo(xB1, a1, b1); doLo(xB2, a2, b2); doLo(xB3, a3, b3)
        else:
          doLo(xB0, a0, b0)
          if cnt > 1'i32: doLo(xB1, a1, b1)
          if cnt > 2'i32: doLo(xB2, a2, b2)
      block:
        let wa0 = dl0 * shfl(iqLut, cint((qa0 shr 4'u32) and 0x0F'u32))
        let wa1 = dl0 * shfl(iqLut, cint((qa0 shr 12'u32) and 0x0F'u32))
        let wa2 = dl0 * shfl(iqLut, cint((qa0 shr 20'u32) and 0x0F'u32))
        let wa3 = dl0 * shfl(iqLut, cint(qa0 shr 28'u32))
        let wa4 = dl0 * shfl(iqLut, cint((qb0 shr 4'u32) and 0x0F'u32))
        let wa5 = dl0 * shfl(iqLut, cint((qb0 shr 12'u32) and 0x0F'u32))
        let wa6 = dl0 * shfl(iqLut, cint((qb0 shr 20'u32) and 0x0F'u32))
        let wa7 = dl0 * shfl(iqLut, cint(qb0 shr 28'u32))
        let wb0 = dl1 * shfl(iqLut, cint((qa1 shr 4'u32) and 0x0F'u32))
        let wb1 = dl1 * shfl(iqLut, cint((qa1 shr 12'u32) and 0x0F'u32))
        let wb2 = dl1 * shfl(iqLut, cint((qa1 shr 20'u32) and 0x0F'u32))
        let wb3 = dl1 * shfl(iqLut, cint(qa1 shr 28'u32))
        let wb4 = dl1 * shfl(iqLut, cint((qb1 shr 4'u32) and 0x0F'u32))
        let wb5 = dl1 * shfl(iqLut, cint((qb1 shr 12'u32) and 0x0F'u32))
        let wb6 = dl1 * shfl(iqLut, cint((qb1 shr 20'u32) and 0x0F'u32))
        let wb7 = dl1 * shfl(iqLut, cint(qb1 shr 28'u32))
        template doHi(xBase: cint, acc0, acc1: var cfloat) =
          block:
            var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
            loadX4(xArr, xBase + xb + 16'i32, v0, v1, v2, v3); loadX4(xArr, xBase + xb + 20'i32, v4, v5, v6, v7)
            acc0 = hippoFmaf(wa0, v0, hippoFmaf(wa1, v1, hippoFmaf(wa2, v2, hippoFmaf(wa3, v3,
                   hippoFmaf(wa4, v4, hippoFmaf(wa5, v5, hippoFmaf(wa6, v6, hippoFmaf(wa7, v7, acc0))))))))
            acc1 = hippoFmaf(wb0, v0, hippoFmaf(wb1, v1, hippoFmaf(wb2, v2, hippoFmaf(wb3, v3,
                   hippoFmaf(wb4, v4, hippoFmaf(wb5, v5, hippoFmaf(wb6, v6, hippoFmaf(wb7, v7, acc1))))))))
        if cnt == 4'i32:
          doHi(xB0, a0, b0); doHi(xB1, a1, b1); doHi(xB2, a2, b2); doHi(xB3, a3, b3)
        else:
          doHi(xB0, a0, b0)
          if cnt > 1'i32: doHi(xB1, a1, b1)
          if cnt > 2'i32: doHi(xB2, a2, b2)
      blkIdx = blkIdx + 2'i32
    emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, row0, row1, hasR1, lane, a0, b0)
    if cnt > 1'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx1, nRows, row0, row1, hasR1, lane, a1, b1)
    if cnt > 2'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx2, nRows, row0, row1, hasR1, lane, a2, b2)
    if cnt > 3'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx3, nRows, row0, row1, hasR1, lane, a3, b3)

  template defineMoeDownGroupedTile4SameKernel(procName: untyped, blkBytes: static int, bodyTmpl: untyped) =
    proc procName(pairOut, interData, weightsData: ptr cfloat,
                  wDownExps, wShDown: ptr uint8,
                  grpMeta: ptr int32,
                  nCols, nRows, topK: cint, dsb: int64) {.hippoGlobal.} =
      ## Grouped Tile4 same-quant 2-row/warp MoE+Sh Down (loads each unique/shared expert once for <= 4 tokens).
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]: return
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      let row1 = row0 + 1'i32
      let hasR1 = row1 < nRows
      let mBase = 1'i32 + g * 6'i32
      let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
      let totalSlots = topK + 1'i32
      let ts0 = meta[mBase + 2'i32]
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
      let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
      let sIdx0 = (ts0 shr 8'i32) * totalSlots + (ts0 and 0xFF'i32)
      let sIdx1 = (ts1 shr 8'i32) * totalSlots + (ts1 and 0xFF'i32)
      let sIdx2 = (ts2 shr 8'i32) * totalSlots + (ts2 and 0xFF'i32)
      let sIdx3 = (ts3 shr 8'i32) * totalSlots + (ts3 and 0xFF'i32)
      let isSh = expId < 0'i32
      let w = cast[ptr UncheckedArray[uint8]](if isSh: wShDown else: wDownExps)
      let rowStride = int64(nCols div 256'i32) * int64(blkBytes)
      let rb0 = (if isSh: 0'i64 else: int64(expId) * dsb) + int64(row0) * rowStride
      let rb1 = if hasR1: rb0 + rowStride else: rb0
      bodyTmpl(cast[ptr UncheckedArray[cfloat]](pairOut), cast[ptr UncheckedArray[cfloat]](interData),
               cast[ptr UncheckedArray[cfloat]](weightsData), w, rb0, rb1,
               nCols, nRows, row0, row1, hasR1, lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)

  template defineMoeDownGroupedTile4MixedQ8ShKernel(procName: untyped, rBlkBytes: static int, rBodyTmpl: untyped) =
    proc procName(pairOut, interData, weightsData: ptr cfloat,
                  wDownExps, wShDown: ptr uint8,
                  grpMeta: ptr int32,
                  nCols, nRows, topK: cint, dsb: int64) {.hippoGlobal.} =
      ## Grouped Tile4 mixed-quant (routed Q4_K/Q5_K/Q6_K + Q8_0 shared) 2-row/warp MoE+Sh Down.
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]: return
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      let row1 = row0 + 1'i32
      let hasR1 = row1 < nRows
      let mBase = 1'i32 + g * 6'i32
      let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
      let totalSlots = topK + 1'i32
      let ts0 = meta[mBase + 2'i32]
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
      let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
      let sIdx0 = (ts0 shr 8'i32) * totalSlots + (ts0 and 0xFF'i32)
      let sIdx1 = (ts1 shr 8'i32) * totalSlots + (ts1 and 0xFF'i32)
      let sIdx2 = (ts2 shr 8'i32) * totalSlots + (ts2 and 0xFF'i32)
      let sIdx3 = (ts3 shr 8'i32) * totalSlots + (ts3 and 0xFF'i32)
      let dstArr = cast[ptr UncheckedArray[cfloat]](pairOut)
      let xArr = cast[ptr UncheckedArray[cfloat]](interData)
      let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)
      if expId < 0'i32:
        let shStride = int64(nCols div 32'i32) * 34'i64
        let rb0 = int64(row0) * shStride
        let rb1 = if hasR1: rb0 + shStride else: rb0
        moeGroupedDownQ8_0_2RowBody(dstArr, xArr, wtsArr, cast[ptr UncheckedArray[uint8]](wShDown),
                                    rb0, rb1, nCols, nRows, row0, row1, hasR1,
                                    lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)
      else:
        let rStride = int64(nCols div 256'i32) * int64(rBlkBytes)
        let rb0 = int64(expId) * dsb + int64(row0) * rStride
        let rb1 = if hasR1: rb0 + rStride else: rb0
        rBodyTmpl(dstArr, xArr, wtsArr, cast[ptr UncheckedArray[uint8]](wDownExps),
                  rb0, rb1, nCols, nRows, row0, row1, hasR1,
                  lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)

  template defineMoeDownGroupedTile4Mixed256ShKernel(procName: untyped, rBlkBytes: static int, rBodyTmpl: untyped,
                                                     sBlkBytes: static int, sBodyTmpl: untyped) =
    proc procName(pairOut, interData, weightsData: ptr cfloat,
                  wDownExps, wShDown: ptr uint8,
                  grpMeta: ptr int32,
                  nCols, nRows, topK: cint, dsb: int64) {.hippoGlobal.} =
      ## Grouped Tile4 mixed-quant (256-elem routed + 256-elem shared) 2-row/warp MoE+Sh Down.
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]: return
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 2'i32
      if row0 >= nRows: return
      let row1 = row0 + 1'i32
      let hasR1 = row1 < nRows
      let mBase = 1'i32 + g * 6'i32
      let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
      let totalSlots = topK + 1'i32
      let ts0 = meta[mBase + 2'i32]
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
      let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
      let sIdx0 = (ts0 shr 8'i32) * totalSlots + (ts0 and 0xFF'i32)
      let sIdx1 = (ts1 shr 8'i32) * totalSlots + (ts1 and 0xFF'i32)
      let sIdx2 = (ts2 shr 8'i32) * totalSlots + (ts2 and 0xFF'i32)
      let sIdx3 = (ts3 shr 8'i32) * totalSlots + (ts3 and 0xFF'i32)
      let dstArr = cast[ptr UncheckedArray[cfloat]](pairOut)
      let xArr = cast[ptr UncheckedArray[cfloat]](interData)
      let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)
      if expId < 0'i32:
        let shStride = int64(nCols div 256'i32) * int64(sBlkBytes)
        let rb0 = int64(row0) * shStride
        let rb1 = if hasR1: rb0 + shStride else: rb0
        sBodyTmpl(dstArr, xArr, wtsArr, cast[ptr UncheckedArray[uint8]](wShDown),
                  rb0, rb1, nCols, nRows, row0, row1, hasR1,
                  lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)
      else:
        let rStride = int64(nCols div 256'i32) * int64(rBlkBytes)
        let rb0 = int64(expId) * dsb + int64(row0) * rStride
        let rb1 = if hasR1: rb0 + rStride else: rb0
        rBodyTmpl(dstArr, xArr, wtsArr, cast[ptr UncheckedArray[uint8]](wDownExps),
                  rb0, rb1, nCols, nRows, row0, row1, hasR1,
                  lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)

  defineMoeDownGroupedTile4SameKernel(moeDownGroupedTile4Q4KKernel, 144, moeGroupedDownQ4K2RowBody)
  defineMoeDownGroupedTile4SameKernel(moeDownGroupedTile4Q6KKernel, 210, moeGroupedDownQ6K2RowBody)
  defineMoeDownGroupedTile4SameKernel(moeDownGroupedTile4IQ4XSKernel, 136, moeGroupedDownIQ4XS2RowBody)
  defineMoeDownGroupedTile4MixedQ8ShKernel(moeDownGroupedTile4Q4K_Q8_0Kernel, 144, moeGroupedDownQ4K2RowBody)
  defineMoeDownGroupedTile4MixedQ8ShKernel(moeDownGroupedTile4Q5K_Q8_0Kernel, 176, moeGroupedDownQ5K2RowBody)
  defineMoeDownGroupedTile4MixedQ8ShKernel(moeDownGroupedTile4Q6K_Q8_0Kernel, 210, moeGroupedDownQ6K2RowBody)
  defineMoeDownGroupedTile4MixedQ8ShKernel(moeDownGroupedTile4IQ4XS_Q8_0Kernel, 136, moeGroupedDownIQ4XS2RowBody)

  template defineMoeDownGroupedTile4MixedQ8Sh4RowKernel(procName: untyped, qKind: static int, rBlkBytes: static int, rBodyTmpl: untyped) =
    proc procName(pairOut, interData, weightsData: ptr cfloat,
                  wDownExps, wShDown: ptr uint8,
                  grpMeta: ptr int32,
                  nCols, nRows, topK: cint, dsb: int64) {.hippoGlobal.} =
      ## Opt #212B: 4-row/warp (32 rows/block, halves grid & cnt==1 x loads) Tile4 mixed-quant (Q4_K/Q5_K + Q8_0 shared) MoE+Sh Down for nCols == 512.
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]: return
      let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
      let row0 = (cint(blockIdx.x) * RowsPerBlock.cint + warpId) * 4'i32
      if row0 >= nRows: return
      let mBase = 1'i32 + g * 6'i32
      let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
      let totalSlots = topK + 1'i32
      let ts0 = meta[mBase + 2'i32]
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
      let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
      let sIdx0 = (ts0 shr 8'i32) * totalSlots + (ts0 and 0xFF'i32)
      let sIdx1 = (ts1 shr 8'i32) * totalSlots + (ts1 and 0xFF'i32)
      let sIdx2 = (ts2 shr 8'i32) * totalSlots + (ts2 and 0xFF'i32)
      let sIdx3 = (ts3 shr 8'i32) * totalSlots + (ts3 and 0xFF'i32)
      let dstArr = cast[ptr UncheckedArray[cfloat]](pairOut)
      let xArr = cast[ptr UncheckedArray[cfloat]](interData)
      let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)
      if expId < 0'i32:
        let shStride = int64(nCols div 32'i32) * 34'i64
        let rb0 = int64(row0) * shStride
        moeGroupedDownQ8_0_2RowBody(dstArr, xArr, wtsArr, cast[ptr UncheckedArray[uint8]](wShDown),
                                    rb0, rb0 + shStride, nCols, nRows, row0, row0 + 1'i32, true,
                                    lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)
        moeGroupedDownQ8_0_2RowBody(dstArr, xArr, wtsArr, cast[ptr UncheckedArray[uint8]](wShDown),
                                    rb0 + 2'i64 * shStride, rb0 + 3'i64 * shStride, nCols, nRows, row0 + 2'i32, row0 + 3'i32, true,
                                    lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)
      elif cnt == 1'i32:
        let w = cast[ptr UncheckedArray[uint8]](wDownExps)
        let rStride = 2'i64 * int64(rBlkBytes)
        let blkPar = lane shr 4'i32
        let sub2 = (lane shr 2'i32) and 3'i32
        let gLane = lane and 3'i32
        let bo = int64(blkPar) * int64(rBlkBytes)
        let xb = sIdx0 * 512'i32 + blkPar * 256'i32 + sub2 * 64'i32 + gLane * 8'i32
        var vl0, vl1, vl2, vl3, vl4, vl5, vl6, vl7: cfloat
        var vh0, vh1, vh2, vh3, vh4, vh5, vh6, vh7: cfloat
        loadX4(xArr, xb, vl0, vl1, vl2, vl3); loadX4(xArr, xb + 4'i32, vl4, vl5, vl6, vl7)
        loadX4(xArr, xb + 32'i32, vh0, vh1, vh2, vh3); loadX4(xArr, xb + 36'i32, vh4, vh5, vh6, vh7)
        let xLo = ((vl0 + vl1) + (vl2 + vl3)) + ((vl4 + vl5) + (vl6 + vl7))
        let xHi = ((vh0 + vh1) + (vh2 + vh3)) + ((vh4 + vh5) + (vh6 + vh7))
        let rbBase = int64(expId) * dsb + int64(row0) * rStride + bo
        var v0, v1, v2, v3: cfloat
        when qKind == 4:
          let qOff = int64(16'i32 + sub2 * 32'i32 + gLane * 8'i32)
          template evalQ4Row(rOff: static int): cfloat =
            block:
              let p = rbBase + int64(rOff) * rStride
              when declared(hippoLoadU64):
                let ha = hippoLoadU64(addr w[p]); let hb = hippoLoadU64(addr w[p + 8'i64]); let q64 = hippoLoadU64(addr w[p + qOff])
                let ddm = uint32(ha and 0xFFFFFFFF'u64); let sw0 = uint32(ha shr 32'u64)
                let sw1 = uint32(hb and 0xFFFFFFFF'u64); let sw2 = uint32(hb shr 32'u64)
                let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
              else:
                let ddm = hippoLoadU32(addr w[p]); let sw0 = hippoLoadU32(addr w[p + 4'i64])
                let sw1 = hippoLoadU32(addr w[p + 8'i64]); let sw2 = hippoLoadU32(addr w[p + 12'i64])
                let qa = hippoLoadU32(addr w[p + qOff]); let qb = hippoLoadU32(addr w[p + qOff + 4'i64])
              let d = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32)); let dm = hippoHalfToFloat(uint16(ddm shr 16))
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
              let dotLo =
                hippoFmaf(cfloat(qa and 0x0F'u32), vl0,
                hippoFmaf(cfloat((qa shr 8'u32) and 0x0F'u32), vl1,
                hippoFmaf(cfloat((qa shr 16'u32) and 0x0F'u32), vl2,
                hippoFmaf(cfloat((qa shr 24'u32) and 0x0F'u32), vl3,
                hippoFmaf(cfloat(qb and 0x0F'u32), vl4,
                hippoFmaf(cfloat((qb shr 8'u32) and 0x0F'u32), vl5,
                hippoFmaf(cfloat((qb shr 16'u32) and 0x0F'u32), vl6,
                          cfloat((qb shr 24'u32) and 0x0F'u32) * vl7)))))))
              let dotHi =
                hippoFmaf(cfloat((qa shr 4'u32) and 0x0F'u32), vh0,
                hippoFmaf(cfloat((qa shr 12'u32) and 0x0F'u32), vh1,
                hippoFmaf(cfloat((qa shr 20'u32) and 0x0F'u32), vh2,
                hippoFmaf(cfloat(qa shr 28'u32), vh3,
                hippoFmaf(cfloat((qb shr 4'u32) and 0x0F'u32), vh4,
                hippoFmaf(cfloat((qb shr 12'u32) and 0x0F'u32), vh5,
                hippoFmaf(cfloat((qb shr 20'u32) and 0x0F'u32), vh6,
                          cfloat(qb shr 28'u32) * vh7)))))))
              hippoFmaf(d * cfloat(sc1), dotHi,
                hippoFmaf(-(dm * cfloat(mn1)), xHi,
                  hippoFmaf(d * cfloat(sc0), dotLo, -(dm * cfloat(mn0)) * xLo)))
          v0 = evalQ4Row(0); v1 = evalQ4Row(1); v2 = evalQ4Row(2); v3 = evalQ4Row(3)
        else:
          let hOff = int64(16'i32 + gLane * 8'i32)
          let qOff = int64(48'i32 + sub2 * 32'i32 + gLane * 8'i32)
          let shLo = uint32(sub2 * 2'i32)
          let shHi = shLo + 1'u32
          template evalQ5Row(rOff: static int): cfloat =
            block:
              let p = rbBase + int64(rOff) * rStride
              when declared(hippoLoadU64):
                let ha = hippoLoadU64(addr w[p]); let hb = hippoLoadU64(addr w[p + 8'i64])
                let qh64 = hippoLoadU64(addr w[p + hOff]); let q64 = hippoLoadU64(addr w[p + qOff])
                let ddm = uint32(ha and 0xFFFFFFFF'u64); let sw0 = uint32(ha shr 32'u64)
                let sw1 = uint32(hb and 0xFFFFFFFF'u64); let sw2 = uint32(hb shr 32'u64)
                let qha = uint32(qh64 and 0xFFFFFFFF'u64); let qhb = uint32(qh64 shr 32'u64)
                let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
              else:
                let ddm = hippoLoadU32(addr w[p]); let sw0 = hippoLoadU32(addr w[p + 4'i64])
                let sw1 = hippoLoadU32(addr w[p + 8'i64]); let sw2 = hippoLoadU32(addr w[p + 12'i64])
                let qha = hippoLoadU32(addr w[p + hOff]); let qhb = hippoLoadU32(addr w[p + hOff + 4'i64])
                let qa = hippoLoadU32(addr w[p + qOff]); let qb = hippoLoadU32(addr w[p + qOff + 4'i64])
              let d = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32)); let dm = hippoHalfToFloat(uint16(ddm shr 16))
              var sc0, mn0, sc1, mn1: uint32
              getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
              let dotLo =
                hippoFmaf(cfloat((qa and 0x0F'u32) or (((qha shr shLo) and 1'u32) shl 4'u32)), vl0,
                hippoFmaf(cfloat(((qa shr 8'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), vl1,
                hippoFmaf(cfloat(((qa shr 16'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), vl2,
                hippoFmaf(cfloat(((qa shr 24'u32) and 0x0F'u32) or ((((qha shr 24'u32) shr shLo) and 1'u32) shl 4'u32)), vl3,
                hippoFmaf(cfloat((qb and 0x0F'u32) or (((qhb shr shLo) and 1'u32) shl 4'u32)), vl4,
                hippoFmaf(cfloat(((qb shr 8'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shLo) and 1'u32) shl 4'u32)), vl5,
                hippoFmaf(cfloat(((qb shr 16'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shLo) and 1'u32) shl 4'u32)), vl6,
                          cfloat(((qb shr 24'u32) and 0x0F'u32) or ((((qhb shr 24'u32) shr shLo) and 1'u32) shl 4'u32)) * vl7)))))))
              let dotHi =
                hippoFmaf(cfloat(((qa shr 4'u32) and 0x0F'u32) or (((qha shr shHi) and 1'u32) shl 4'u32)), vh0,
                hippoFmaf(cfloat(((qa shr 12'u32) and 0x0F'u32) or ((((qha shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), vh1,
                hippoFmaf(cfloat(((qa shr 20'u32) and 0x0F'u32) or ((((qha shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), vh2,
                hippoFmaf(cfloat((qa shr 28'u32) or ((((qha shr 24'u32) shr shHi) and 1'u32) shl 4'u32)), vh3,
                hippoFmaf(cfloat(((qb shr 4'u32) and 0x0F'u32) or (((qhb shr shHi) and 1'u32) shl 4'u32)), vh4,
                hippoFmaf(cfloat(((qb shr 12'u32) and 0x0F'u32) or ((((qhb shr 8'u32) shr shHi) and 1'u32) shl 4'u32)), vh5,
                hippoFmaf(cfloat(((qb shr 20'u32) and 0x0F'u32) or ((((qhb shr 16'u32) shr shHi) and 1'u32) shl 4'u32)), vh6,
                          cfloat((qb shr 28'u32) or ((((qhb shr 24'u32) shr shHi) and 1'u32) shl 4'u32)) * vh7)))))))
              hippoFmaf(d * cfloat(sc1), dotHi,
                hippoFmaf(-(dm * cfloat(mn1)), xHi,
                  hippoFmaf(d * cfloat(sc0), dotLo, -(dm * cfloat(mn0)) * xLo)))
          v0 = evalQ5Row(0); v1 = evalQ5Row(1); v2 = evalQ5Row(2); v3 = evalQ5Row(3)
        let r0 = warpReduceSum(v0); let r1 = warpReduceSum(v1)
        let r2 = warpReduceSum(v2); let r3 = warpReduceSum(v3)
        if lane == 0'i32:
          let wt = wtsArr[sIdx0]
          let oBase = sIdx0 * nRows + row0
          when declared(wmmaStoreF32x4Dev):
            wmmaStoreF32x4Dev(addr dstArr[oBase], r0 * wt, r1 * wt, r2 * wt, r3 * wt)
          else:
            dstArr[oBase] = r0 * wt; dstArr[oBase + 1'i32] = r1 * wt
            dstArr[oBase + 2'i32] = r2 * wt; dstArr[oBase + 3'i32] = r3 * wt
      else:
        let rStride = int64(nCols div 256'i32) * int64(rBlkBytes)
        let rb0 = int64(expId) * dsb + int64(row0) * rStride
        rBodyTmpl(dstArr, xArr, wtsArr, cast[ptr UncheckedArray[uint8]](wDownExps),
                  rb0, rb0 + rStride, nCols, nRows, row0, row0 + 1'i32, true,
                  lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)
        rBodyTmpl(dstArr, xArr, wtsArr, cast[ptr UncheckedArray[uint8]](wDownExps),
                  rb0 + 2'i64 * rStride, rb0 + 3'i64 * rStride, nCols, nRows, row0 + 2'i32, row0 + 3'i32, true,
                  lane, cnt, sIdx0, sIdx1, sIdx2, sIdx3)

  defineMoeDownGroupedTile4MixedQ8Sh4RowKernel(moeDownGroupedTile4Q4K_Q8_0_4RowKernel, 4, 144, moeGroupedDownQ4K2RowBody)
  defineMoeDownGroupedTile4MixedQ8Sh4RowKernel(moeDownGroupedTile4Q5K_Q8_0_4RowKernel, 5, 176, moeGroupedDownQ5K2RowBody)
  defineMoeDownGroupedTile4Mixed256ShKernel(moeDownGroupedTile4IQ4XS_Q6KKernel, 136, moeGroupedDownIQ4XS2RowBody, 210, moeGroupedDownQ6K2RowBody)
  defineMoeDownGroupedTile4Mixed256ShKernel(moeDownGroupedTile4IQ4XS_Q4KKernel, 136, moeGroupedDownIQ4XS2RowBody, 144, moeGroupedDownQ4K2RowBody)

when HasWmma16 and HippoWarpSize >= 32 and declared(wmmaFdot2Dev):
  proc moeDownGroupedTile4Q4K4RowF16Kernel(pairOut, inter16Data, weightsData: ptr cfloat,
                                           wDownExps, wShDown: ptr uint8,
                                           grpMeta: ptr int32,
                                           nCols, nRows, topK: cint, dsb: int64) {.hippoGlobal.} =
    ## Opt #163: 4W (128T) 4-row/warp PipeW FP16-inter fdot2 grouped Tile4 MoE+Sh Q4_K Down for nCols == 512.
    let meta = cast[ptr UncheckedArray[int32]](grpMeta)
    let g = cint(blockIdx.y)
    if g >= meta[0]: return
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let rowBase = (cint(blockIdx.x) * 4'i32 + warpId) * 4'i32
    if rowBase >= nRows: return
    let mBase = 1'i32 + g * 6'i32
    let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
    let totalSlots = topK + 1'i32
    let ts0 = meta[mBase + 2'i32]
    let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
    let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
    let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
    let sIdx0 = (ts0 shr 8'i32) * totalSlots + (ts0 and 0xFF'i32)
    let sIdx1 = (ts1 shr 8'i32) * totalSlots + (ts1 and 0xFF'i32)
    let sIdx2 = (ts2 shr 8'i32) * totalSlots + (ts2 and 0xFF'i32)
    let sIdx3 = (ts3 shr 8'i32) * totalSlots + (ts3 and 0xFF'i32)
    let isSh = expId < 0'i32
    let w = cast[ptr UncheckedArray[uint8]](if isSh: wShDown else: wDownExps)
    let rowStride = 288'i64
    let expBase = if isSh: 0'i64 else: int64(expId) * dsb
    let dstArr = cast[ptr UncheckedArray[cfloat]](pairOut)
    let x16 = cast[ptr UncheckedArray[uint16]](inter16Data)
    let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)

    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let gLane = lane and 3'i32
    let qOff = int64(16'i32 + sub2 * 32'i32 + gLane * 8'i32)
    let xOff = sub2 * 64'i32 + gLane * 8'i32
    let xB0 = sIdx0 * nCols; let xB1 = sIdx1 * nCols
    let xB2 = sIdx2 * nCols; let xB3 = sIdx3 * nCols

    let r0 = rowBase; let r1 = rowBase + 1'i32; let r2 = rowBase + 2'i32; let r3 = rowBase + 3'i32
    let hasR1 = r1 < nRows; let hasR2 = r2 < nRows; let hasR3 = r3 < nRows
    let rb0 = expBase + int64(r0) * rowStride
    let rb1 = if hasR1: rb0 + rowStride else: rb0
    let rb2 = if hasR2: rb0 + 2'i64 * rowStride else: rb0
    let rb3 = if hasR3: rb0 + 3'i64 * rowStride else: rb0
    let bo = int64(blkPar) * 144'i64
    let xb = blkPar * 256'i32 + xOff

    let p0 = rb0 + bo; let p1 = rb1 + bo
    let h0a = moeLoadU64AlignedOpt163(addr w[p0]); let h0b = moeLoadU64AlignedOpt163(addr w[p0 + 8'i64]); let q0 = moeLoadU64AlignedOpt163(addr w[p0 + qOff])
    let h1a = moeLoadU64AlignedOpt163(addr w[p1]); let h1b = moeLoadU64AlignedOpt163(addr w[p1 + 8'i64]); let q1 = moeLoadU64AlignedOpt163(addr w[p1 + qOff])
    let p2 = rb2 + bo; let p3 = rb3 + bo
    let h2a = moeLoadU64AlignedOpt163(addr w[p2]); let h2b = moeLoadU64AlignedOpt163(addr w[p2 + 8'i64]); let q2 = moeLoadU64AlignedOpt163(addr w[p2 + qOff])
    let h3a = moeLoadU64AlignedOpt163(addr w[p3]); let h3b = moeLoadU64AlignedOpt163(addr w[p3 + 8'i64]); let q3 = moeLoadU64AlignedOpt163(addr w[p3 + qOff])

    let l0_0 = moeLoadU64AlignedOpt163(addr x16[xB0 + xb]); let l0_1 = moeLoadU64AlignedOpt163(addr x16[xB0 + xb + 4'i32])
    let h0_0 = moeLoadU64AlignedOpt163(addr x16[xB0 + xb + 32'i32]); let h0_1 = moeLoadU64AlignedOpt163(addr x16[xB0 + xb + 36'i32])
    var l1_0, l1_1, h1_0, h1_1, l2_0, l2_1, h2_0, h2_1, l3_0, l3_1, h3_0, h3_1: uint64
    if cnt > 1'i32:
      l1_0 = moeLoadU64AlignedOpt163(addr x16[xB1 + xb]); l1_1 = moeLoadU64AlignedOpt163(addr x16[xB1 + xb + 4'i32])
      h1_0 = moeLoadU64AlignedOpt163(addr x16[xB1 + xb + 32'i32]); h1_1 = moeLoadU64AlignedOpt163(addr x16[xB1 + xb + 36'i32])
    if cnt > 2'i32:
      l2_0 = moeLoadU64AlignedOpt163(addr x16[xB2 + xb]); l2_1 = moeLoadU64AlignedOpt163(addr x16[xB2 + xb + 4'i32])
      h2_0 = moeLoadU64AlignedOpt163(addr x16[xB2 + xb + 32'i32]); h2_1 = moeLoadU64AlignedOpt163(addr x16[xB2 + xb + 36'i32])
    if cnt > 3'i32:
      l3_0 = moeLoadU64AlignedOpt163(addr x16[xB3 + xb]); l3_1 = moeLoadU64AlignedOpt163(addr x16[xB3 + xb + 4'i32])
      h3_0 = moeLoadU64AlignedOpt163(addr x16[xB3 + xb + 32'i32]); h3_1 = moeLoadU64AlignedOpt163(addr x16[xB3 + xb + 36'i32])

    template evalPair(ha, hb, qa, haB, hbB, qaB: uint64, ra, rb: cint, hasRb: bool) =
      block:
        let ddm0 = uint32(ha and 0xFFFFFFFF'u64); let sw00 = uint32(ha shr 32'u64)
        let sw01 = uint32(hb and 0xFFFFFFFF'u64); let sw02 = uint32(hb shr 32'u64)
        let q0a = uint32(qa and 0xFFFFFFFF'u64); let q0b = uint32(qa shr 32'u64)
        let ddm1 = uint32(haB and 0xFFFFFFFF'u64); let sw10 = uint32(haB shr 32'u64)
        let sw11 = uint32(hbB and 0xFFFFFFFF'u64); let sw12 = uint32(hbB shr 32'u64)
        let q1a = uint32(qaB and 0xFFFFFFFF'u64); let q1b = uint32(qaB shr 32'u64)
        let d0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32)); let dm0 = hippoHalfToFloat(uint16(ddm0 shr 16'u32))
        let d1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32)); let dm1 = hippoHalfToFloat(uint16(ddm1 shr 16'u32))
        var sc00, mn00, sc01, mn01, sc10, mn10, sc11, mn11: uint32
        getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
        getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
        let ds00 = d0 * cfloat(sc00); let md00 = -(dm0 * cfloat(mn00))
        let ds01 = d0 * cfloat(sc01); let md01 = -(dm0 * cfloat(mn01))
        let ds10 = d1 * cfloat(sc10); let md10 = -(dm1 * cfloat(mn10))
        let ds11 = d1 * cfloat(sc11); let md11 = -(dm1 * cfloat(mn11))
        var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
        var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
        block:
          when HippoRuntime == "CUDA":
            let w0 = hippoFmaf(ds00, cfloat(q0a and 0x0F'u32), md00)
            let w1 = hippoFmaf(ds00, cfloat((q0a shr 8'u32) and 0x0F'u32), md00)
            let w2 = hippoFmaf(ds00, cfloat((q0a shr 16'u32) and 0x0F'u32), md00)
            let w3 = hippoFmaf(ds00, cfloat((q0a shr 24'u32) and 0x0F'u32), md00)
            let w4 = hippoFmaf(ds00, cfloat(q0b and 0x0F'u32), md00)
            let w5 = hippoFmaf(ds00, cfloat((q0b shr 8'u32) and 0x0F'u32), md00)
            let w6 = hippoFmaf(ds00, cfloat((q0b shr 16'u32) and 0x0F'u32), md00)
            let w7 = hippoFmaf(ds00, cfloat((q0b shr 24'u32) and 0x0F'u32), md00)
            let v0 = hippoFmaf(ds10, cfloat(q1a and 0x0F'u32), md10)
            let v1 = hippoFmaf(ds10, cfloat((q1a shr 8'u32) and 0x0F'u32), md10)
            let v2 = hippoFmaf(ds10, cfloat((q1a shr 16'u32) and 0x0F'u32), md10)
            let v3 = hippoFmaf(ds10, cfloat((q1a shr 24'u32) and 0x0F'u32), md10)
            let v4 = hippoFmaf(ds10, cfloat(q1b and 0x0F'u32), md10)
            let v5 = hippoFmaf(ds10, cfloat((q1b shr 8'u32) and 0x0F'u32), md10)
            let v6 = hippoFmaf(ds10, cfloat((q1b shr 16'u32) and 0x0F'u32), md10)
            let v7 = hippoFmaf(ds10, cfloat((q1b shr 24'u32) and 0x0F'u32), md10)
            template dot4(uA, uB: uint64, accA, accB: var cfloat) =
              let xf0 = hippoHalfToFloat(uint16(uA and 0xFFFF'u64))
              let xf1 = hippoHalfToFloat(uint16((uA shr 16'u64) and 0xFFFF'u64))
              let xf2 = hippoHalfToFloat(uint16((uA shr 32'u64) and 0xFFFF'u64))
              let xf3 = hippoHalfToFloat(uint16(uA shr 48'u64))
              let xf4 = hippoHalfToFloat(uint16(uB and 0xFFFF'u64))
              let xf5 = hippoHalfToFloat(uint16((uB shr 16'u64) and 0xFFFF'u64))
              let xf6 = hippoHalfToFloat(uint16((uB shr 32'u64) and 0xFFFF'u64))
              let xf7 = hippoHalfToFloat(uint16(uB shr 48'u64))
              accA = hippoFmaf(w0, xf0, hippoFmaf(w1, xf1, hippoFmaf(w2, xf2, hippoFmaf(w3, xf3,
                     hippoFmaf(w4, xf4, hippoFmaf(w5, xf5, hippoFmaf(w6, xf6, hippoFmaf(w7, xf7, accA))))))))
              accB = hippoFmaf(v0, xf0, hippoFmaf(v1, xf1, hippoFmaf(v2, xf2, hippoFmaf(v3, xf3,
                     hippoFmaf(v4, xf4, hippoFmaf(v5, xf5, hippoFmaf(v6, xf6, hippoFmaf(v7, xf7, accB))))))))
          else:
            let w01 = wmmaPackHalf2Dev(hippoFmaf(ds00, cfloat(q0a and 0x0F'u32), md00), hippoFmaf(ds00, cfloat((q0a shr 8'u32) and 0x0F'u32), md00))
            let w23 = wmmaPackHalf2Dev(hippoFmaf(ds00, cfloat((q0a shr 16'u32) and 0x0F'u32), md00), hippoFmaf(ds00, cfloat((q0a shr 24'u32) and 0x0F'u32), md00))
            let w45 = wmmaPackHalf2Dev(hippoFmaf(ds00, cfloat(q0b and 0x0F'u32), md00), hippoFmaf(ds00, cfloat((q0b shr 8'u32) and 0x0F'u32), md00))
            let w67 = wmmaPackHalf2Dev(hippoFmaf(ds00, cfloat((q0b shr 16'u32) and 0x0F'u32), md00), hippoFmaf(ds00, cfloat((q0b shr 24'u32) and 0x0F'u32), md00))
            let v01 = wmmaPackHalf2Dev(hippoFmaf(ds10, cfloat(q1a and 0x0F'u32), md10), hippoFmaf(ds10, cfloat((q1a shr 8'u32) and 0x0F'u32), md10))
            let v23 = wmmaPackHalf2Dev(hippoFmaf(ds10, cfloat((q1a shr 16'u32) and 0x0F'u32), md10), hippoFmaf(ds10, cfloat((q1a shr 24'u32) and 0x0F'u32), md10))
            let v45 = wmmaPackHalf2Dev(hippoFmaf(ds10, cfloat(q1b and 0x0F'u32), md10), hippoFmaf(ds10, cfloat((q1b shr 8'u32) and 0x0F'u32), md10))
            let v67 = wmmaPackHalf2Dev(hippoFmaf(ds10, cfloat((q1b shr 16'u32) and 0x0F'u32), md10), hippoFmaf(ds10, cfloat((q1b shr 24'u32) and 0x0F'u32), md10))
            template dot4(uA, uB: uint64, accA, accB: var cfloat) =
              let x01 = uint32(uA and 0xFFFFFFFF'u64); let x23 = uint32(uA shr 32'u64)
              let x45 = uint32(uB and 0xFFFFFFFF'u64); let x67 = uint32(uB shr 32'u64)
              accA = wmmaFdot2Dev(w67, x67, wmmaFdot2Dev(w45, x45, wmmaFdot2Dev(w23, x23, wmmaFdot2Dev(w01, x01, accA))))
              accB = wmmaFdot2Dev(v67, x67, wmmaFdot2Dev(v45, x45, wmmaFdot2Dev(v23, x23, wmmaFdot2Dev(v01, x01, accB))))
          dot4(l0_0, l0_1, a0, b0)
          if cnt > 1'i32: dot4(l1_0, l1_1, a1, b1)
          if cnt > 2'i32: dot4(l2_0, l2_1, a2, b2)
          if cnt > 3'i32: dot4(l3_0, l3_1, a3, b3)
        block:
          when HippoRuntime == "CUDA":
            let w0 = hippoFmaf(ds01, cfloat((q0a shr 4'u32) and 0x0F'u32), md01)
            let w1 = hippoFmaf(ds01, cfloat((q0a shr 12'u32) and 0x0F'u32), md01)
            let w2 = hippoFmaf(ds01, cfloat((q0a shr 20'u32) and 0x0F'u32), md01)
            let w3 = hippoFmaf(ds01, cfloat(q0a shr 28'u32), md01)
            let w4 = hippoFmaf(ds01, cfloat((q0b shr 4'u32) and 0x0F'u32), md01)
            let w5 = hippoFmaf(ds01, cfloat((q0b shr 12'u32) and 0x0F'u32), md01)
            let w6 = hippoFmaf(ds01, cfloat((q0b shr 20'u32) and 0x0F'u32), md01)
            let w7 = hippoFmaf(ds01, cfloat(q0b shr 28'u32), md01)
            let v0 = hippoFmaf(ds11, cfloat((q1a shr 4'u32) and 0x0F'u32), md11)
            let v1 = hippoFmaf(ds11, cfloat((q1a shr 12'u32) and 0x0F'u32), md11)
            let v2 = hippoFmaf(ds11, cfloat((q1a shr 20'u32) and 0x0F'u32), md11)
            let v3 = hippoFmaf(ds11, cfloat(q1a shr 28'u32), md11)
            let v4 = hippoFmaf(ds11, cfloat((q1b shr 4'u32) and 0x0F'u32), md11)
            let v5 = hippoFmaf(ds11, cfloat((q1b shr 12'u32) and 0x0F'u32), md11)
            let v6 = hippoFmaf(ds11, cfloat((q1b shr 20'u32) and 0x0F'u32), md11)
            let v7 = hippoFmaf(ds11, cfloat(q1b shr 28'u32), md11)
            template dot4(uA, uB: uint64, accA, accB: var cfloat) =
              let xf0 = hippoHalfToFloat(uint16(uA and 0xFFFF'u64))
              let xf1 = hippoHalfToFloat(uint16((uA shr 16'u64) and 0xFFFF'u64))
              let xf2 = hippoHalfToFloat(uint16((uA shr 32'u64) and 0xFFFF'u64))
              let xf3 = hippoHalfToFloat(uint16(uA shr 48'u64))
              let xf4 = hippoHalfToFloat(uint16(uB and 0xFFFF'u64))
              let xf5 = hippoHalfToFloat(uint16((uB shr 16'u64) and 0xFFFF'u64))
              let xf6 = hippoHalfToFloat(uint16((uB shr 32'u64) and 0xFFFF'u64))
              let xf7 = hippoHalfToFloat(uint16(uB shr 48'u64))
              accA = hippoFmaf(w0, xf0, hippoFmaf(w1, xf1, hippoFmaf(w2, xf2, hippoFmaf(w3, xf3,
                     hippoFmaf(w4, xf4, hippoFmaf(w5, xf5, hippoFmaf(w6, xf6, hippoFmaf(w7, xf7, accA))))))))
              accB = hippoFmaf(v0, xf0, hippoFmaf(v1, xf1, hippoFmaf(v2, xf2, hippoFmaf(v3, xf3,
                     hippoFmaf(v4, xf4, hippoFmaf(v5, xf5, hippoFmaf(v6, xf6, hippoFmaf(v7, xf7, accB))))))))
          else:
            let w01 = wmmaPackHalf2Dev(hippoFmaf(ds01, cfloat((q0a shr 4'u32) and 0x0F'u32), md01), hippoFmaf(ds01, cfloat((q0a shr 12'u32) and 0x0F'u32), md01))
            let w23 = wmmaPackHalf2Dev(hippoFmaf(ds01, cfloat((q0a shr 20'u32) and 0x0F'u32), md01), hippoFmaf(ds01, cfloat(q0a shr 28'u32), md01))
            let w45 = wmmaPackHalf2Dev(hippoFmaf(ds01, cfloat((q0b shr 4'u32) and 0x0F'u32), md01), hippoFmaf(ds01, cfloat((q0b shr 12'u32) and 0x0F'u32), md01))
            let w67 = wmmaPackHalf2Dev(hippoFmaf(ds01, cfloat((q0b shr 20'u32) and 0x0F'u32), md01), hippoFmaf(ds01, cfloat(q0b shr 28'u32), md01))
            let v01 = wmmaPackHalf2Dev(hippoFmaf(ds11, cfloat((q1a shr 4'u32) and 0x0F'u32), md11), hippoFmaf(ds11, cfloat((q1a shr 12'u32) and 0x0F'u32), md11))
            let v23 = wmmaPackHalf2Dev(hippoFmaf(ds11, cfloat((q1a shr 20'u32) and 0x0F'u32), md11), hippoFmaf(ds11, cfloat(q1a shr 28'u32), md11))
            let v45 = wmmaPackHalf2Dev(hippoFmaf(ds11, cfloat((q1b shr 4'u32) and 0x0F'u32), md11), hippoFmaf(ds11, cfloat((q1b shr 12'u32) and 0x0F'u32), md11))
            let v67 = wmmaPackHalf2Dev(hippoFmaf(ds11, cfloat((q1b shr 20'u32) and 0x0F'u32), md11), hippoFmaf(ds11, cfloat(q1b shr 28'u32), md11))
            template dot4(uA, uB: uint64, accA, accB: var cfloat) =
              let x01 = uint32(uA and 0xFFFFFFFF'u64); let x23 = uint32(uA shr 32'u64)
              let x45 = uint32(uB and 0xFFFFFFFF'u64); let x67 = uint32(uB shr 32'u64)
              accA = wmmaFdot2Dev(w67, x67, wmmaFdot2Dev(w45, x45, wmmaFdot2Dev(w23, x23, wmmaFdot2Dev(w01, x01, accA))))
              accB = wmmaFdot2Dev(v67, x67, wmmaFdot2Dev(v45, x45, wmmaFdot2Dev(v23, x23, wmmaFdot2Dev(v01, x01, accB))))
          dot4(h0_0, h0_1, a0, b0)
          if cnt > 1'i32: dot4(h1_0, h1_1, a1, b1)
          if cnt > 2'i32: dot4(h2_0, h2_1, a2, b2)
          if cnt > 3'i32: dot4(h3_0, h3_1, a3, b3)
        emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, ra, rb, hasRb, lane, a0, b0)
        if cnt > 1'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx1, nRows, ra, rb, hasRb, lane, a1, b1)
        if cnt > 2'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx2, nRows, ra, rb, hasRb, lane, a2, b2)
        if cnt > 3'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx3, nRows, ra, rb, hasRb, lane, a3, b3)

    evalPair(h0a, h0b, q0, h1a, h1b, q1, r0, r1, hasR1)
    if hasR2:
      evalPair(h2a, h2b, q2, h3a, h3b, q3, r2, r3, hasR3)

  proc moeDownGroupedTile4Q4K2RowPipeWF16Kernel(pairOut, inter16Data, weightsData: ptr cfloat,
                                                wDownExps, wShDown: ptr uint8,
                                                grpMeta: ptr int32,
                                                nCols, nRows, topK: cint, dsb: int64) {.hippoGlobal.} =
    ## Opt #163: 4W (128T) 2-row/warp PipeW FP16-inter fdot2 grouped Tile4 MoE+Sh Q4_K Down for arbitrary (nCols and 511) == 0.
    let meta = cast[ptr UncheckedArray[int32]](grpMeta)
    let g = cint(blockIdx.y)
    if g >= meta[0]: return
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let r0 = (cint(blockIdx.x) * 4'i32 + warpId) * 2'i32
    if r0 >= nRows: return
    let r1 = r0 + 1'i32
    let hasR1 = r1 < nRows
    let mBase = 1'i32 + g * 6'i32
    let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
    let totalSlots = topK + 1'i32
    let ts0 = meta[mBase + 2'i32]
    let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
    let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
    let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
    let sIdx0 = (ts0 shr 8'i32) * totalSlots + (ts0 and 0xFF'i32)
    let sIdx1 = (ts1 shr 8'i32) * totalSlots + (ts1 and 0xFF'i32)
    let sIdx2 = (ts2 shr 8'i32) * totalSlots + (ts2 and 0xFF'i32)
    let sIdx3 = (ts3 shr 8'i32) * totalSlots + (ts3 and 0xFF'i32)
    let isSh = expId < 0'i32
    let w = cast[ptr UncheckedArray[uint8]](if isSh: wShDown else: wDownExps)
    let nBlocks = nCols shr 8'i32
    let rowStride = int64(nBlocks) * 144'i64
    let rb0 = (if isSh: 0'i64 else: int64(expId) * dsb) + int64(r0) * rowStride
    let rb1 = if hasR1: rb0 + rowStride else: rb0
    let dstArr = cast[ptr UncheckedArray[cfloat]](pairOut)
    let x16 = cast[ptr UncheckedArray[uint16]](inter16Data)
    let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)

    let blkPar = lane shr 4'i32
    let sub2 = (lane shr 2'i32) and 3'i32
    let gLane = lane and 3'i32
    let qOff = int64(16'i32 + sub2 * 32'i32 + gLane * 8'i32)
    let xOff = sub2 * 64'i32 + gLane * 8'i32
    let xB0 = sIdx0 * nCols; let xB1 = sIdx1 * nCols
    let xB2 = sIdx2 * nCols; let xB3 = sIdx3 * nCols
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32

    var h0a, h0b, q0, h1a, h1b, q1: uint64
    if blkPar < nBlocks:
      let p00 = rb0 + int64(blkPar) * 144'i64
      let p10 = rb1 + int64(blkPar) * 144'i64
      h0a = moeLoadU64AlignedOpt163(addr w[p00]); h0b = moeLoadU64AlignedOpt163(addr w[p00 + 8'i64]); q0 = moeLoadU64AlignedOpt163(addr w[p00 + qOff])
      h1a = moeLoadU64AlignedOpt163(addr w[p10]); h1b = moeLoadU64AlignedOpt163(addr w[p10 + 8'i64]); q1 = moeLoadU64AlignedOpt163(addr w[p10 + qOff])

    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let c0a = h0a; let c0b = h0b; let c0q = q0
        let c1a = h1a; let c1b = h1b; let c1q = q1
        let nxtBlk = curBlk + 2'i32
        if nxtBlk < nBlocks:
          let np0 = rb0 + int64(nxtBlk) * 144'i64
          let np1 = rb1 + int64(nxtBlk) * 144'i64
          h0a = moeLoadU64AlignedOpt163(addr w[np0]); h0b = moeLoadU64AlignedOpt163(addr w[np0 + 8'i64]); q0 = moeLoadU64AlignedOpt163(addr w[np0 + qOff])
          h1a = moeLoadU64AlignedOpt163(addr w[np1]); h1b = moeLoadU64AlignedOpt163(addr w[np1 + 8'i64]); q1 = moeLoadU64AlignedOpt163(addr w[np1 + qOff])
        let ddm0 = uint32(c0a and 0xFFFFFFFF'u64); let sw00 = uint32(c0a shr 32'u64)
        let sw01 = uint32(c0b and 0xFFFFFFFF'u64); let sw02 = uint32(c0b shr 32'u64)
        let q0a = uint32(c0q and 0xFFFFFFFF'u64); let q0b = uint32(c0q shr 32'u64)
        let ddm1 = uint32(c1a and 0xFFFFFFFF'u64); let sw10 = uint32(c1a shr 32'u64)
        let sw11 = uint32(c1b and 0xFFFFFFFF'u64); let sw12 = uint32(c1b shr 32'u64)
        let q1a = uint32(c1q and 0xFFFFFFFF'u64); let q1b = uint32(c1q shr 32'u64)
        let d0 = hippoHalfToFloat(uint16(ddm0 and 0xFFFF'u32)); let dm0 = hippoHalfToFloat(uint16(ddm0 shr 16'u32))
        let d1 = hippoHalfToFloat(uint16(ddm1 and 0xFFFF'u32)); let dm1 = hippoHalfToFloat(uint16(ddm1 shr 16'u32))
        var sc00, mn00, sc01, mn01, sc10, mn10, sc11, mn11: uint32
        getScaleMinK4PairWords(sub2, sw00, sw01, sw02, sc00, mn00, sc01, mn01)
        getScaleMinK4PairWords(sub2, sw10, sw11, sw12, sc10, mn10, sc11, mn11)
        let ds00 = d0 * cfloat(sc00); let md00 = -(dm0 * cfloat(mn00))
        let ds01 = d0 * cfloat(sc01); let md01 = -(dm0 * cfloat(mn01))
        let ds10 = d1 * cfloat(sc10); let md10 = -(dm1 * cfloat(mn10))
        let ds11 = d1 * cfloat(sc11); let md11 = -(dm1 * cfloat(mn11))
        let xb = curBlk * 256'i32 + xOff
        block:
          when HippoRuntime == "CUDA":
            let w0 = hippoFmaf(ds00, cfloat(q0a and 0x0F'u32), md00)
            let w1 = hippoFmaf(ds00, cfloat((q0a shr 8'u32) and 0x0F'u32), md00)
            let w2 = hippoFmaf(ds00, cfloat((q0a shr 16'u32) and 0x0F'u32), md00)
            let w3 = hippoFmaf(ds00, cfloat((q0a shr 24'u32) and 0x0F'u32), md00)
            let w4 = hippoFmaf(ds00, cfloat(q0b and 0x0F'u32), md00)
            let w5 = hippoFmaf(ds00, cfloat((q0b shr 8'u32) and 0x0F'u32), md00)
            let w6 = hippoFmaf(ds00, cfloat((q0b shr 16'u32) and 0x0F'u32), md00)
            let w7 = hippoFmaf(ds00, cfloat((q0b shr 24'u32) and 0x0F'u32), md00)
            let v0 = hippoFmaf(ds10, cfloat(q1a and 0x0F'u32), md10)
            let v1 = hippoFmaf(ds10, cfloat((q1a shr 8'u32) and 0x0F'u32), md10)
            let v2 = hippoFmaf(ds10, cfloat((q1a shr 16'u32) and 0x0F'u32), md10)
            let v3 = hippoFmaf(ds10, cfloat((q1a shr 24'u32) and 0x0F'u32), md10)
            let v4 = hippoFmaf(ds10, cfloat(q1b and 0x0F'u32), md10)
            let v5 = hippoFmaf(ds10, cfloat((q1b shr 8'u32) and 0x0F'u32), md10)
            let v6 = hippoFmaf(ds10, cfloat((q1b shr 16'u32) and 0x0F'u32), md10)
            let v7 = hippoFmaf(ds10, cfloat((q1b shr 24'u32) and 0x0F'u32), md10)
            template doLo(xBase: cint, accA, accB: var cfloat) =
              let u0 = moeLoadU64AlignedOpt163(addr x16[xBase + xb]); let u1 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 4'i32])
              let xf0 = hippoHalfToFloat(uint16(u0 and 0xFFFF'u64))
              let xf1 = hippoHalfToFloat(uint16((u0 shr 16'u64) and 0xFFFF'u64))
              let xf2 = hippoHalfToFloat(uint16((u0 shr 32'u64) and 0xFFFF'u64))
              let xf3 = hippoHalfToFloat(uint16(u0 shr 48'u64))
              let xf4 = hippoHalfToFloat(uint16(u1 and 0xFFFF'u64))
              let xf5 = hippoHalfToFloat(uint16((u1 shr 16'u64) and 0xFFFF'u64))
              let xf6 = hippoHalfToFloat(uint16((u1 shr 32'u64) and 0xFFFF'u64))
              let xf7 = hippoHalfToFloat(uint16(u1 shr 48'u64))
              accA = hippoFmaf(w0, xf0, hippoFmaf(w1, xf1, hippoFmaf(w2, xf2, hippoFmaf(w3, xf3,
                     hippoFmaf(w4, xf4, hippoFmaf(w5, xf5, hippoFmaf(w6, xf6, hippoFmaf(w7, xf7, accA))))))))
              accB = hippoFmaf(v0, xf0, hippoFmaf(v1, xf1, hippoFmaf(v2, xf2, hippoFmaf(v3, xf3,
                     hippoFmaf(v4, xf4, hippoFmaf(v5, xf5, hippoFmaf(v6, xf6, hippoFmaf(v7, xf7, accB))))))))
          else:
            let w01 = wmmaPackHalf2Dev(hippoFmaf(ds00, cfloat(q0a and 0x0F'u32), md00), hippoFmaf(ds00, cfloat((q0a shr 8'u32) and 0x0F'u32), md00))
            let w23 = wmmaPackHalf2Dev(hippoFmaf(ds00, cfloat((q0a shr 16'u32) and 0x0F'u32), md00), hippoFmaf(ds00, cfloat((q0a shr 24'u32) and 0x0F'u32), md00))
            let w45 = wmmaPackHalf2Dev(hippoFmaf(ds00, cfloat(q0b and 0x0F'u32), md00), hippoFmaf(ds00, cfloat((q0b shr 8'u32) and 0x0F'u32), md00))
            let w67 = wmmaPackHalf2Dev(hippoFmaf(ds00, cfloat((q0b shr 16'u32) and 0x0F'u32), md00), hippoFmaf(ds00, cfloat((q0b shr 24'u32) and 0x0F'u32), md00))
            let v01 = wmmaPackHalf2Dev(hippoFmaf(ds10, cfloat(q1a and 0x0F'u32), md10), hippoFmaf(ds10, cfloat((q1a shr 8'u32) and 0x0F'u32), md10))
            let v23 = wmmaPackHalf2Dev(hippoFmaf(ds10, cfloat((q1a shr 16'u32) and 0x0F'u32), md10), hippoFmaf(ds10, cfloat((q1a shr 24'u32) and 0x0F'u32), md10))
            let v45 = wmmaPackHalf2Dev(hippoFmaf(ds10, cfloat(q1b and 0x0F'u32), md10), hippoFmaf(ds10, cfloat((q1b shr 8'u32) and 0x0F'u32), md10))
            let v67 = wmmaPackHalf2Dev(hippoFmaf(ds10, cfloat((q1b shr 16'u32) and 0x0F'u32), md10), hippoFmaf(ds10, cfloat((q1b shr 24'u32) and 0x0F'u32), md10))
            template doLo(xBase: cint, accA, accB: var cfloat) =
              let u0 = moeLoadU64AlignedOpt163(addr x16[xBase + xb]); let u1 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 4'i32])
              let x01 = uint32(u0 and 0xFFFFFFFF'u64); let x23 = uint32(u0 shr 32'u64)
              let x45 = uint32(u1 and 0xFFFFFFFF'u64); let x67 = uint32(u1 shr 32'u64)
              accA = wmmaFdot2Dev(w67, x67, wmmaFdot2Dev(w45, x45, wmmaFdot2Dev(w23, x23, wmmaFdot2Dev(w01, x01, accA))))
              accB = wmmaFdot2Dev(v67, x67, wmmaFdot2Dev(v45, x45, wmmaFdot2Dev(v23, x23, wmmaFdot2Dev(v01, x01, accB))))
          doLo(xB0, a0, b0)
          if cnt > 1'i32: doLo(xB1, a1, b1)
          if cnt > 2'i32: doLo(xB2, a2, b2)
          if cnt > 3'i32: doLo(xB3, a3, b3)
        block:
          when HippoRuntime == "CUDA":
            let w0 = hippoFmaf(ds01, cfloat((q0a shr 4'u32) and 0x0F'u32), md01)
            let w1 = hippoFmaf(ds01, cfloat((q0a shr 12'u32) and 0x0F'u32), md01)
            let w2 = hippoFmaf(ds01, cfloat((q0a shr 20'u32) and 0x0F'u32), md01)
            let w3 = hippoFmaf(ds01, cfloat(q0a shr 28'u32), md01)
            let w4 = hippoFmaf(ds01, cfloat((q0b shr 4'u32) and 0x0F'u32), md01)
            let w5 = hippoFmaf(ds01, cfloat((q0b shr 12'u32) and 0x0F'u32), md01)
            let w6 = hippoFmaf(ds01, cfloat((q0b shr 20'u32) and 0x0F'u32), md01)
            let w7 = hippoFmaf(ds01, cfloat(q0b shr 28'u32), md01)
            let v0 = hippoFmaf(ds11, cfloat((q1a shr 4'u32) and 0x0F'u32), md11)
            let v1 = hippoFmaf(ds11, cfloat((q1a shr 12'u32) and 0x0F'u32), md11)
            let v2 = hippoFmaf(ds11, cfloat((q1a shr 20'u32) and 0x0F'u32), md11)
            let v3 = hippoFmaf(ds11, cfloat(q1a shr 28'u32), md11)
            let v4 = hippoFmaf(ds11, cfloat((q1b shr 4'u32) and 0x0F'u32), md11)
            let v5 = hippoFmaf(ds11, cfloat((q1b shr 12'u32) and 0x0F'u32), md11)
            let v6 = hippoFmaf(ds11, cfloat((q1b shr 20'u32) and 0x0F'u32), md11)
            let v7 = hippoFmaf(ds11, cfloat(q1b shr 28'u32), md11)
            template doHi(xBase: cint, accA, accB: var cfloat) =
              let u0 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 32'i32]); let u1 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 36'i32])
              let xf0 = hippoHalfToFloat(uint16(u0 and 0xFFFF'u64))
              let xf1 = hippoHalfToFloat(uint16((u0 shr 16'u64) and 0xFFFF'u64))
              let xf2 = hippoHalfToFloat(uint16((u0 shr 32'u64) and 0xFFFF'u64))
              let xf3 = hippoHalfToFloat(uint16(u0 shr 48'u64))
              let xf4 = hippoHalfToFloat(uint16(u1 and 0xFFFF'u64))
              let xf5 = hippoHalfToFloat(uint16((u1 shr 16'u64) and 0xFFFF'u64))
              let xf6 = hippoHalfToFloat(uint16((u1 shr 32'u64) and 0xFFFF'u64))
              let xf7 = hippoHalfToFloat(uint16(u1 shr 48'u64))
              accA = hippoFmaf(w0, xf0, hippoFmaf(w1, xf1, hippoFmaf(w2, xf2, hippoFmaf(w3, xf3,
                     hippoFmaf(w4, xf4, hippoFmaf(w5, xf5, hippoFmaf(w6, xf6, hippoFmaf(w7, xf7, accA))))))))
              accB = hippoFmaf(v0, xf0, hippoFmaf(v1, xf1, hippoFmaf(v2, xf2, hippoFmaf(v3, xf3,
                     hippoFmaf(v4, xf4, hippoFmaf(v5, xf5, hippoFmaf(v6, xf6, hippoFmaf(v7, xf7, accB))))))))
          else:
            let w01 = wmmaPackHalf2Dev(hippoFmaf(ds01, cfloat((q0a shr 4'u32) and 0x0F'u32), md01), hippoFmaf(ds01, cfloat((q0a shr 12'u32) and 0x0F'u32), md01))
            let w23 = wmmaPackHalf2Dev(hippoFmaf(ds01, cfloat((q0a shr 20'u32) and 0x0F'u32), md01), hippoFmaf(ds01, cfloat(q0a shr 28'u32), md01))
            let w45 = wmmaPackHalf2Dev(hippoFmaf(ds01, cfloat((q0b shr 4'u32) and 0x0F'u32), md01), hippoFmaf(ds01, cfloat((q0b shr 12'u32) and 0x0F'u32), md01))
            let w67 = wmmaPackHalf2Dev(hippoFmaf(ds01, cfloat((q0b shr 20'u32) and 0x0F'u32), md01), hippoFmaf(ds01, cfloat(q0b shr 28'u32), md01))
            let v01 = wmmaPackHalf2Dev(hippoFmaf(ds11, cfloat((q1a shr 4'u32) and 0x0F'u32), md11), hippoFmaf(ds11, cfloat((q1a shr 12'u32) and 0x0F'u32), md11))
            let v23 = wmmaPackHalf2Dev(hippoFmaf(ds11, cfloat((q1a shr 20'u32) and 0x0F'u32), md11), hippoFmaf(ds11, cfloat(q1a shr 28'u32), md11))
            let v45 = wmmaPackHalf2Dev(hippoFmaf(ds11, cfloat((q1b shr 4'u32) and 0x0F'u32), md11), hippoFmaf(ds11, cfloat((q1b shr 12'u32) and 0x0F'u32), md11))
            let v67 = wmmaPackHalf2Dev(hippoFmaf(ds11, cfloat((q1b shr 20'u32) and 0x0F'u32), md11), hippoFmaf(ds11, cfloat(q1b shr 28'u32), md11))
            template doHi(xBase: cint, accA, accB: var cfloat) =
              let u0 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 32'i32]); let u1 = moeLoadU64AlignedOpt163(addr x16[xBase + xb + 36'i32])
              let x01 = uint32(u0 and 0xFFFFFFFF'u64); let x23 = uint32(u0 shr 32'u64)
              let x45 = uint32(u1 and 0xFFFFFFFF'u64); let x67 = uint32(u1 shr 32'u64)
              accA = wmmaFdot2Dev(w67, x67, wmmaFdot2Dev(w45, x45, wmmaFdot2Dev(w23, x23, wmmaFdot2Dev(w01, x01, accA))))
              accB = wmmaFdot2Dev(v67, x67, wmmaFdot2Dev(v45, x45, wmmaFdot2Dev(v23, x23, wmmaFdot2Dev(v01, x01, accB))))
          doHi(xB0, a0, b0)
          if cnt > 1'i32: doHi(xB1, a1, b1)
          if cnt > 2'i32: doHi(xB2, a2, b2)
          if cnt > 3'i32: doHi(xB3, a3, b3)
      blkIdx = blkIdx + 2'i32
    emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, r0, r1, hasR1, lane, a0, b0)
    if cnt > 1'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx1, nRows, r0, r1, hasR1, lane, a1, b1)
    if cnt > 2'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx2, nRows, r0, r1, hasR1, lane, a2, b2)
    if cnt > 3'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx3, nRows, r0, r1, hasR1, lane, a3, b3)

  proc moeDownGroupedTile4Q6K2RowPipeWF16Kernel(pairOut, inter16Data, weightsData: ptr cfloat,
                                                wDownExps, wShDown: ptr uint8,
                                                grpMeta: ptr int32,
                                                nCols, nRows, topK: cint, dsb: int64) {.hippoGlobal.} =
    ## Opt #163: 4W (128T) 2-row/warp PipeW FP16-inter fdot2 grouped Tile4 MoE+Sh Q6_K Down.
    let meta = cast[ptr UncheckedArray[int32]](grpMeta)
    let g = cint(blockIdx.y)
    if g >= meta[0]: return
    let tid = cint(threadIdx.x); let warpId = tid shr 5'i32; let lane = tid and 31'i32
    let r0 = (cint(blockIdx.x) * 4'i32 + warpId) * 2'i32
    if r0 >= nRows: return
    let r1 = r0 + 1'i32
    let hasR1 = r1 < nRows
    let mBase = 1'i32 + g * 6'i32
    let expId = meta[mBase]; let cnt = meta[mBase + 1'i32]
    let totalSlots = topK + 1'i32
    let ts0 = meta[mBase + 2'i32]
    let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
    let ts2 = if cnt > 2'i32: meta[mBase + 4'i32] else: ts0
    let ts3 = if cnt > 3'i32: meta[mBase + 5'i32] else: ts0
    let sIdx0 = (ts0 shr 8'i32) * totalSlots + (ts0 and 0xFF'i32)
    let sIdx1 = (ts1 shr 8'i32) * totalSlots + (ts1 and 0xFF'i32)
    let sIdx2 = (ts2 shr 8'i32) * totalSlots + (ts2 and 0xFF'i32)
    let sIdx3 = (ts3 shr 8'i32) * totalSlots + (ts3 and 0xFF'i32)
    let isSh = expId < 0'i32
    let w = cast[ptr UncheckedArray[uint8]](if isSh: wShDown else: wDownExps)
    let nBlocks = nCols shr 8'i32
    let rowStride = int64(nBlocks) * 210'i64
    let rb0 = (if isSh: 0'i64 else: int64(expId) * dsb) + int64(r0) * rowStride
    let rb1 = if hasR1: rb0 + rowStride else: rb0
    let dstArr = cast[ptr UncheckedArray[cfloat]](pairOut)
    let x16 = cast[ptr UncheckedArray[uint16]](inter16Data)
    let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)

    let half = lane shr 4'i32
    let sub = (lane shr 3'i32) and 1'i32
    let blkPar = (lane shr 2'i32) and 1'i32
    let lOff = sub * 16'i32 + (lane and 3'i32) * 4'i32
    let ql0Off = int64(half * 64'i32 + lOff)
    let ql1Off = int64(half * 64'i32 + 32'i32 + lOff)
    let qhOff = 128'i64 + int64(half * 32'i32 + lOff)
    let scOff = 192'i64 + int64(half * 8'i32 + sub)
    let xB0 = sIdx0 * nCols; let xB1 = sIdx1 * nCols
    let xB2 = sIdx2 * nCols; let xB3 = sIdx3 * nCols
    var a0 = 0.0'f32; var a1 = 0.0'f32; var a2 = 0.0'f32; var a3 = 0.0'f32
    var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32

    var ql0A, ql1A, qhA, ql0B, ql1B, qhB: uint32
    var dA, dB: uint16
    var s0A, s1A, s2A, s3A, s0B, s1B, s2B, s3B: int8
    template pfQ6(bs: int64, ql0, ql1, qh: var uint32, d: var uint16, s0, s1, s2, s3: var int8) =
      ql0 = hippoLoadU32(addr w[bs + ql0Off])
      ql1 = hippoLoadU32(addr w[bs + ql1Off])
      qh = hippoLoadU32(addr w[bs + qhOff])
      d = uint16(w[bs + 208'i64]) or (uint16(w[bs + 209'i64]) shl 8)
      s0 = cast[int8](w[bs + scOff]); s1 = cast[int8](w[bs + scOff + 2'i64])
      s2 = cast[int8](w[bs + scOff + 4'i64]); s3 = cast[int8](w[bs + scOff + 6'i64])

    if blkPar < nBlocks:
      pfQ6(rb0 + int64(blkPar) * 210'i64, ql0A, ql1A, qhA, dA, s0A, s1A, s2A, s3A)
      pfQ6(rb1 + int64(blkPar) * 210'i64, ql0B, ql1B, qhB, dB, s0B, s1B, s2B, s3B)

    var blkIdx = 0'i32
    while blkIdx < nBlocks:
      let curBlk = blkIdx + blkPar
      if curBlk < nBlocks:
        let cQl0A = ql0A; let cQl1A = ql1A; let cQhA = qhA; let cDA = dA
        let cS0A = s0A; let cS1A = s1A; let cS2A = s2A; let cS3A = s3A
        let cQl0B = ql0B; let cQl1B = ql1B; let cQhB = qhB; let cDB = dB
        let cS0B = s0B; let cS1B = s1B; let cS2B = s2B; let cS3B = s3B
        let nxtBlk = curBlk + 2'i32
        if nxtBlk < nBlocks:
          pfQ6(rb0 + int64(nxtBlk) * 210'i64, ql0A, ql1A, qhA, dA, s0A, s1A, s2A, s3A)
          pfQ6(rb1 + int64(nxtBlk) * 210'i64, ql0B, ql1B, qhB, dB, s0B, s1B, s2B, s3B)
        let dfA = hippoHalfToFloat(cDA); let dfB = hippoHalfToFloat(cDB)
        let f0A = dfA * cfloat(cS0A); let f1A = dfA * cfloat(cS1A); let f2A = dfA * cfloat(cS2A); let f3A = dfA * cfloat(cS3A)
        let f0B = dfB * cfloat(cS0B); let f1B = dfB * cfloat(cS1B); let f2B = dfB * cfloat(cS2B); let f3B = dfB * cfloat(cS3B)
        template unpackQ6(ql0w, ql1w, qhw: uint32, fs0, fs1, fs2, fs3: cfloat,
                          p01, p23, p45, p67, p89, pAB, pCD, pEF: var uint32) =
          block:
            template dqP(shA, shB: uint32, o0, o1, o2, o3: var uint32) =
              let q0a = (ql0w shr shA) and 0xFF'u32; let q1a = (ql1w shr shA) and 0xFF'u32; let aha = (qhw shr shA) and 0xFF'u32
              let q0b = (ql0w shr shB) and 0xFF'u32; let q1b = (ql1w shr shB) and 0xFF'u32; let ahb = (qhw shr shB) and 0xFF'u32
              o0 = wmmaPackHalf2Dev(fs0 * cfloat(cint((q0a and 0x0F'u32) or ((aha and 3'u32) shl 4'u32)) - 32'i32),
                                    fs0 * cfloat(cint((q0b and 0x0F'u32) or ((ahb and 3'u32) shl 4'u32)) - 32'i32))
              o1 = wmmaPackHalf2Dev(fs1 * cfloat(cint((q1a and 0x0F'u32) or (((aha shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32),
                                    fs1 * cfloat(cint((q1b and 0x0F'u32) or (((ahb shr 2'u32) and 3'u32) shl 4'u32)) - 32'i32))
              o2 = wmmaPackHalf2Dev(fs2 * cfloat(cint((q0a shr 4'u32) or (((aha shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32),
                                    fs2 * cfloat(cint((q0b shr 4'u32) or (((ahb shr 4'u32) and 3'u32) shl 4'u32)) - 32'i32))
              o3 = wmmaPackHalf2Dev(fs3 * cfloat(cint((q1a shr 4'u32) or (((aha shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32),
                                    fs3 * cfloat(cint((q1b shr 4'u32) or (((ahb shr 6'u32) and 3'u32) shl 4'u32)) - 32'i32))
            dqP(0'u32, 8'u32, p01, p45, p89, pCD)
            dqP(16'u32, 24'u32, p23, p67, pAB, pEF)
        var w01, w23, w45, w67, w89, wAB, wCD, wEF: uint32
        var u01, u23, u45, u67, u89, uAB, uCD, uEF: uint32
        unpackQ6(cQl0A, cQl1A, cQhA, f0A, f1A, f2A, f3A, w01, w23, w45, w67, w89, wAB, wCD, wEF)
        unpackQ6(cQl0B, cQl1B, cQhB, f0B, f1B, f2B, f3B, u01, u23, u45, u67, u89, uAB, uCD, uEF)
        let xb = curBlk * 256'i32 + half * 128'i32 + lOff
        template doT(xBase: cint, accA, accB: var cfloat) =
          let tb = xBase + xb
          let v0 = moeLoadU64Opt163(addr x16[tb])
          let v1 = moeLoadU64Opt163(addr x16[tb + 32'i32])
          let v2 = moeLoadU64Opt163(addr x16[tb + 64'i32])
          let v3 = moeLoadU64Opt163(addr x16[tb + 96'i32])
          let x0a = uint32(v0 and 0xFFFFFFFF'u64); let x0b = uint32(v0 shr 32'u64)
          let x1a = uint32(v1 and 0xFFFFFFFF'u64); let x1b = uint32(v1 shr 32'u64)
          let x2a = uint32(v2 and 0xFFFFFFFF'u64); let x2b = uint32(v2 shr 32'u64)
          let x3a = uint32(v3 and 0xFFFFFFFF'u64); let x3b = uint32(v3 shr 32'u64)
          accA = wmmaFdot2Dev(w01, x0a, accA); accB = wmmaFdot2Dev(u01, x0a, accB)
          accA = wmmaFdot2Dev(w23, x0b, accA); accB = wmmaFdot2Dev(u23, x0b, accB)
          accA = wmmaFdot2Dev(w45, x1a, accA); accB = wmmaFdot2Dev(u45, x1a, accB)
          accA = wmmaFdot2Dev(w67, x1b, accA); accB = wmmaFdot2Dev(u67, x1b, accB)
          accA = wmmaFdot2Dev(w89, x2a, accA); accB = wmmaFdot2Dev(u89, x2a, accB)
          accA = wmmaFdot2Dev(wAB, x2b, accA); accB = wmmaFdot2Dev(uAB, x2b, accB)
          accA = wmmaFdot2Dev(wCD, x3a, accA); accB = wmmaFdot2Dev(uCD, x3a, accB)
          accA = wmmaFdot2Dev(wEF, x3b, accA); accB = wmmaFdot2Dev(uEF, x3b, accB)
        if cnt == 1'i32: doT(xB0, a0, b0)
        elif cnt == 4'i32: doT(xB0, a0, b0); doT(xB1, a1, b1); doT(xB2, a2, b2); doT(xB3, a3, b3)
        elif cnt == 2'i32: doT(xB0, a0, b0); doT(xB1, a1, b1)
        else: doT(xB0, a0, b0); doT(xB1, a1, b1); doT(xB2, a2, b2)
      blkIdx = blkIdx + 2'i32
    emitGroupedDownPair(dstArr, wtsArr, sIdx0, nRows, r0, r1, hasR1, lane, a0, b0)
    if cnt > 1'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx1, nRows, r0, r1, hasR1, lane, a1, b1)
    if cnt > 2'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx2, nRows, r0, r1, hasR1, lane, a2, b2)
    if cnt > 3'i32: emitGroupedDownPair(dstArr, wtsArr, sIdx3, nRows, r0, r1, hasR1, lane, a3, b3)

when HippoWarpSize >= 32:
  proc moeReduceTile4SlotsVec4Kernel(dstOut, pairIn: ptr cfloat, nRows, totalSlots: cint) {.hippoGlobal.} =
    ## Deterministic float4 reduction across totalSlots = topK + 1 for grouped Tile4 MoE Down.
    let tok = cint(blockIdx.y)
    let r4 = (cint(blockIdx.x) * GpuBlockSize.cint + cint(threadIdx.x)) * 4'i32
    if r4 >= nRows: return
    let p = cast[ptr UncheckedArray[cfloat]](pairIn)
    let d = cast[ptr UncheckedArray[cfloat]](dstOut)
    var s0 = 0.0'f32; var s1 = 0.0'f32; var s2 = 0.0'f32; var s3 = 0.0'f32
    let baseTok = tok * totalSlots * nRows + r4
    var sl = 0'i32
    while sl < totalSlots:
      var v0, v1, v2, v3: cfloat
      loadX4(p, baseTok + sl * nRows, v0, v1, v2, v3)
      s0 = s0 + v0; s1 = s1 + v1; s2 = s2 + v2; s3 = s3 + v3
      sl = sl + 1'i32
    let oBase = tok * nRows + r4
    d[oBase] = s0; d[oBase + 1'i32] = s1; d[oBase + 2'i32] = s2; d[oBase + 3'i32] = s3

  template defineMoeReduceTile4HcCombineGroupedRmsNorm2048Kernel(kName: untyped, outFp16: static bool) =
    proc kName(
      xnOut, resHc, pairIn, inject, normW: ptr cfloat,
      totalSlots, hc: cint, eps: cfloat
    ) {.hippoGlobal.} =
      ## Opt #109/#161: Fused Tile4 MoE slot reduction + HC combine + grouped RMSNorm for nEmb == 2048 (FP32 or FP16 xnOut).
      var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
      let tok = cint(blockIdx.y)
      let c = cint(blockIdx.x)
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let p = cast[ptr UncheckedArray[cfloat]](pairIn)
      let rArr = cast[ptr UncheckedArray[cfloat]](resHc)
      when outFp16:
        let o16 = cast[ptr UncheckedArray[uint16]](xnOut)
      else:
        let oArr = cast[ptr UncheckedArray[cfloat]](xnOut)
      let wArr = cast[ptr UncheckedArray[cfloat]](normW)
      let inj = cast[ptr UncheckedArray[cfloat]](inject)[tok * hc + c]
      let wInj = 2.0'f32 / (1.0'f32 + hippoExpf(-inj))
      let i0 = tid * 4'i32
      let i1 = i0 + 1024'i32
      let baseTok0 = tok * totalSlots * 2048'i32 + i0
      let baseTok1 = tok * totalSlots * 2048'i32 + i1
      var b0 = 0.0'f32; var b1 = 0.0'f32; var b2 = 0.0'f32; var b3 = 0.0'f32
      var b4 = 0.0'f32; var b5 = 0.0'f32; var b6 = 0.0'f32; var b7 = 0.0'f32
      var sl = 0'i32
      while sl < totalSlots:
        var t0, t1, t2, t3: cfloat
        let off = sl * 2048'i32
        loadX4(p, baseTok0 + off, t0, t1, t2, t3)
        b0 = b0 + t0; b1 = b1 + t1; b2 = b2 + t2; b3 = b3 + t3
        loadX4(p, baseTok1 + off, t0, t1, t2, t3)
        b4 = b4 + t0; b5 = b5 + t1; b6 = b6 + t2; b7 = b7 + t3
        sl = sl + 1'i32
      let base = (tok * hc + c) * 2048'i32
      let wBase = c * 2048'i32
      var r0, r1, r2, r3, r4, r5, r6, r7: cfloat
      loadX4(rArr, base + i0, r0, r1, r2, r3)
      loadX4(rArr, base + i1, r4, r5, r6, r7)
      let v0 = hippoFmaf(wInj, b0, r0); let v1 = hippoFmaf(wInj, b1, r1)
      let v2 = hippoFmaf(wInj, b2, r2); let v3 = hippoFmaf(wInj, b3, r3)
      let v4 = hippoFmaf(wInj, b4, r4); let v5 = hippoFmaf(wInj, b5, r5)
      let v6 = hippoFmaf(wInj, b6, r6); let v7 = hippoFmaf(wInj, b7, r7)
      when HasWmma16 and declared(wmmaStoreF32x4Dev):
        wmmaStoreF32x4Dev(addr rArr[base + i0], v0, v1, v2, v3)
        wmmaStoreF32x4Dev(addr rArr[base + i1], v4, v5, v6, v7)
      else:
        rArr[base + i0] = v0; rArr[base + i0 + 1'i32] = v1; rArr[base + i0 + 2'i32] = v2; rArr[base + i0 + 3'i32] = v3
        rArr[base + i1] = v4; rArr[base + i1 + 1'i32] = v5; rArr[base + i1 + 2'i32] = v6; rArr[base + i1 + 3'i32] = v7
      let sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
               hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
      let ws = warpReduceSum(sq)
      if lane == 0'i32:
        sWarp[warpId] = ws
      hippoSyncthreads()
      let totalSq = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) +
                    (sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7])
      let invRms = hippoRsqrtf(totalSq * (1.0'f32 / 2048.0'f32) + eps)
      var nw0, nw1, nw2, nw3, nw4, nw5, nw6, nw7: cfloat
      loadX4(wArr, wBase + i0, nw0, nw1, nw2, nw3)
      loadX4(wArr, wBase + i1, nw4, nw5, nw6, nw7)
      when outFp16:
        when HasWmma16 and declared(wmmaPackHalf4Dev):
          cast[ptr uint64](addr o16[base + i0])[] = wmmaPackHalf4Dev(
            v0 * invRms * nw0, v1 * invRms * nw1, v2 * invRms * nw2, v3 * invRms * nw3)
          cast[ptr uint64](addr o16[base + i1])[] = wmmaPackHalf4Dev(
            v4 * invRms * nw4, v5 * invRms * nw5, v6 * invRms * nw6, v7 * invRms * nw7)
        else:
          o16[base + i0] = hippoFloatToHalf(v0 * invRms * nw0)
          o16[base + i0 + 1'i32] = hippoFloatToHalf(v1 * invRms * nw1)
          o16[base + i0 + 2'i32] = hippoFloatToHalf(v2 * invRms * nw2)
          o16[base + i0 + 3'i32] = hippoFloatToHalf(v3 * invRms * nw3)
          o16[base + i1] = hippoFloatToHalf(v4 * invRms * nw4)
          o16[base + i1 + 1'i32] = hippoFloatToHalf(v5 * invRms * nw5)
          o16[base + i1 + 2'i32] = hippoFloatToHalf(v6 * invRms * nw6)
          o16[base + i1 + 3'i32] = hippoFloatToHalf(v7 * invRms * nw7)
      else:
        when HasWmma16 and declared(wmmaStoreF32x4Dev):
          wmmaStoreF32x4Dev(addr oArr[base + i0], v0 * invRms * nw0, v1 * invRms * nw1,
                            v2 * invRms * nw2, v3 * invRms * nw3)
          wmmaStoreF32x4Dev(addr oArr[base + i1], v4 * invRms * nw4, v5 * invRms * nw5,
                            v6 * invRms * nw6, v7 * invRms * nw7)
        else:
          oArr[base + i0] = v0 * invRms * nw0; oArr[base + i0 + 1'i32] = v1 * invRms * nw1
          oArr[base + i0 + 2'i32] = v2 * invRms * nw2; oArr[base + i0 + 3'i32] = v3 * invRms * nw3
          oArr[base + i1] = v4 * invRms * nw4; oArr[base + i1 + 1'i32] = v5 * invRms * nw5
          oArr[base + i1 + 2'i32] = v6 * invRms * nw6; oArr[base + i1 + 3'i32] = v7 * invRms * nw7

  defineMoeReduceTile4HcCombineGroupedRmsNorm2048Kernel(moeReduceTile4HcCombineGroupedRmsNorm2048Kernel, false)
  defineMoeReduceTile4HcCombineGroupedRmsNorm2048Kernel(moeReduceTile4HcCombineGroupedRmsNorm2048F16Kernel, true)

  proc moeReduceTile4SlotsScalarKernel(dstOut, pairIn: ptr cfloat, nRows, totalSlots: cint) {.hippoGlobal.} =
    ## Deterministic scalar reduction across totalSlots = topK + 1 for arbitrary nRows.
    let tok = cint(blockIdx.y)
    let r = cint(blockIdx.x) * GpuBlockSize.cint + cint(threadIdx.x)
    if r >= nRows: return
    let p = cast[ptr UncheckedArray[cfloat]](pairIn)
    let d = cast[ptr UncheckedArray[cfloat]](dstOut)
    var s = 0.0'f32
    let baseTok = tok * totalSlots * nRows + r
    var sl = 0'i32
    while sl < totalSlots:
      s = s + p[baseTok + sl * nRows]
      sl = sl + 1'i32
    d[tok * nRows + r] = s

proc canMoeDownGroupedTile4WithSh*(downExps, shDown: GpuQuantMatrix,
                                   topK, seqLen, pairOutBytes: int): bool =
  ## Return true when small-batch (seqLen in 2..16) grouped Tile4 MoE+Sh Down is supported.
  when HippoWarpSize >= 32:
    if seqLen < 2 or seqLen > 16 or topK <= 0 or seqLen * topK > 256 or
       shDown.nRows != downExps.nRows or downExps.nCols < 512 or (downExps.nCols and 511) != 0:
      return false
    let needBytes = seqLen * (topK + 1) * downExps.nRows * sizeof(float32)
    if needBytes <= 0 or needBytes > pairOutBytes:
      return false
    let rType = downExps.qType; let sType = shDown.qType
    (rType == GgmlTypeQ4K and sType == GgmlTypeQ4K) or
      (rType == GgmlTypeQ6K and sType == GgmlTypeQ6K) or
      (rType == GgmlTypeIQ4XS and sType in [GgmlTypeIQ4XS, GgmlTypeQ8_0, GgmlTypeQ6K, GgmlTypeQ4K]) or
      (rType == GgmlTypeQ4K and sType == GgmlTypeQ8_0) or
      (rType == GgmlTypeQ5K and sType == GgmlTypeQ8_0) or
      (rType == GgmlTypeQ6K and sType == GgmlTypeQ8_0)
  else:
    discard downExps; discard shDown; discard topK; discard seqLen; discard pairOutBytes
    false

proc canMoeDownGroupedTile4PipeWF16WithSh*(downExps, shDown: GpuQuantMatrix,
                                           topK, seqLen, pairOutBytes: int): bool =
  ## Return true when Opt #163/#165/#173 PipeW FP16-inter fdot2 Tile4 MoE+Sh Q4_K/Q6_K Down is supported (seqLen in 2..16).
  when HasWmma16 and HippoWarpSize >= 32 and declared(wmmaFdot2Dev):
    return gpuSupportsWmma16() and seqLen >= 2 and seqLen <= 16 and
      canMoeDownGroupedTile4WithSh(downExps, shDown, topK, seqLen, pairOutBytes) and
      ((downExps.qType == GgmlTypeQ4K and shDown.qType == GgmlTypeQ4K) or
       (downExps.qType == GgmlTypeQ6K and shDown.qType == GgmlTypeQ6K))
  else:
    discard downExps; discard shDown; discard topK; discard seqLen; discard pairOutBytes
    return false

proc gpuMoeDownGroupedTile4PairsWithSh*(pairOut, interBuf, weights, grpMeta: pointer,
                                        downExps, shDown: GpuQuantMatrix,
                                        topK, seqLen: int, stream: HippoStream,
                                        interIsFp16 = false) =
  ## Launch grouped Tile4 MoE+Sh Down writing weighted per-slot outputs into pairOut[seqLen, topK+1, nRows].
  when HippoWarpSize >= 32:
    let maxGroups = ((seqLen + 3) div 4) + seqLen * topK
    var pPtr = pairOut; var iPtr = interBuf; var wPtr = weights; var mPtr = grpMeta
    var dPtr = downExps.buf.devPtr; var sdPtr = shDown.buf.devPtr
    var nc = downExps.nCols.cint; var nr = downExps.nRows.cint; var tk = topK.cint
    var dsb = downExps.sliceBytes.int64
    let rType = downExps.qType; let sType = shDown.qType
    when HasWmma16 and declared(wmmaFdot2Dev):
      if gpuSupportsWmma16() and interIsFp16 and seqLen >= 2 and seqLen <= 16 and
         ((rType == GgmlTypeQ4K and sType == GgmlTypeQ4K) or
          (rType == GgmlTypeQ6K and sType == GgmlTypeQ6K)):
        let blk4W = newDim3(128'u32)
        if rType == GgmlTypeQ4K and downExps.nCols == 512:
          let grid4R = newDim3(((downExps.nRows + 15) div 16).uint32, maxGroups.uint32)
          hippoLaunchKernel(moeDownGroupedTile4Q4K4RowF16Kernel, gridDim = grid4R, blockDim = blk4W, stream = stream,
                            args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
        elif rType == GgmlTypeQ4K:
          let grid2R = newDim3(((downExps.nRows + 7) div 8).uint32, maxGroups.uint32)
          hippoLaunchKernel(moeDownGroupedTile4Q4K2RowPipeWF16Kernel, gridDim = grid2R, blockDim = blk4W, stream = stream,
                            args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
        else:
          let grid2R = newDim3(((downExps.nRows + 7) div 8).uint32, maxGroups.uint32)
          hippoLaunchKernel(moeDownGroupedTile4Q6K2RowPipeWF16Kernel, gridDim = grid2R, blockDim = blk4W, stream = stream,
                            args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
        return
    else:
      discard interIsFp16
    let rpb = RowsPerBlock * 2
    let gridDown = newDim3(((downExps.nRows + rpb - 1) div rpb).uint32, maxGroups.uint32)
    let blk = newDim3(GpuBlockSize.uint32)
    if rType == GgmlTypeQ4K and sType == GgmlTypeQ4K:
      hippoLaunchKernel(moeDownGroupedTile4Q4KKernel, gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    elif rType == GgmlTypeQ6K and sType == GgmlTypeQ6K:
      hippoLaunchKernel(moeDownGroupedTile4Q6KKernel, gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    elif rType == GgmlTypeIQ4XS and sType == GgmlTypeIQ4XS:
      hippoLaunchKernel(moeDownGroupedTile4IQ4XSKernel, gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ8_0:
      hippoLaunchKernel(moeDownGroupedTile4IQ4XS_Q8_0Kernel, gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ6K:
      hippoLaunchKernel(moeDownGroupedTile4IQ4XS_Q6KKernel, gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    elif rType == GgmlTypeIQ4XS and sType == GgmlTypeQ4K:
      hippoLaunchKernel(moeDownGroupedTile4IQ4XS_Q4KKernel, gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    elif rType == GgmlTypeQ4K and sType == GgmlTypeQ8_0:
      if downExps.nCols == 512 and (downExps.nRows and 3) == 0:
        let grid4R = newDim3(((downExps.nRows + RowsPerBlock * 4 - 1) div (RowsPerBlock * 4)).uint32, maxGroups.uint32)
        hippoLaunchKernel(moeDownGroupedTile4Q4K_Q8_0_4RowKernel, gridDim = grid4R, blockDim = blk, stream = stream,
                          args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
      else:
        hippoLaunchKernel(moeDownGroupedTile4Q4K_Q8_0Kernel, gridDim = gridDown, blockDim = blk, stream = stream,
                          args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    elif rType == GgmlTypeQ5K and sType == GgmlTypeQ8_0:
      if downExps.nCols == 512 and (downExps.nRows and 3) == 0:
        let grid4R = newDim3(((downExps.nRows + RowsPerBlock * 4 - 1) div (RowsPerBlock * 4)).uint32, maxGroups.uint32)
        hippoLaunchKernel(moeDownGroupedTile4Q5K_Q8_0_4RowKernel, gridDim = grid4R, blockDim = blk, stream = stream,
                          args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
      else:
        hippoLaunchKernel(moeDownGroupedTile4Q5K_Q8_0Kernel, gridDim = gridDown, blockDim = blk, stream = stream,
                          args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    else:
      hippoLaunchKernel(moeDownGroupedTile4Q6K_Q8_0Kernel, gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(pPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
  else:
    discard pairOut; discard interBuf; discard weights; discard grpMeta
    discard downExps; discard shDown; discard topK; discard seqLen; discard stream; discard interIsFp16

proc gpuMoeReduceTile4WithSh*(dstOut, pairOut: pointer, nRows, topK, seqLen: int, stream: HippoStream,
                              hcXnOut: pointer = nil, hcResHc: pointer = nil,
                              hcInject: pointer = nil, hcNormW: pointer = nil,
                              hcMult = 0, hcEps = 1e-6'f32,
                              hcCombinedOut: ptr bool = nil,
                              hcXnFp16 = false) =
  ## Deterministically reduce Tile4 weighted pairOut[seqLen, topK+1, nRows] into dstOut or fused HC combine+norm.
  if hcCombinedOut != nil:
    hcCombinedOut[] = false
  when HippoWarpSize >= 32:
    let blk = newDim3(GpuBlockSize.uint32)
    var pPtr = pairOut
    var nr = nRows.cint
    var ts = (topK + 1).cint
    if nRows == 2048 and hcXnOut != nil and hcResHc != nil and
       hcInject != nil and hcNormW != nil and hcMult > 0:
      var xnp = hcXnOut; var rhp = hcResHc; var injp = hcInject; var nwp = hcNormW
      var hcm = hcMult.cint; var eps = hcEps.cfloat
      let gridHc = newDim3(hcMult.uint32, seqLen.uint32)
      if hcXnFp16:
        hippoLaunchKernel(moeReduceTile4HcCombineGroupedRmsNorm2048F16Kernel,
                          gridDim = gridHc, blockDim = blk, stream = stream,
                          args = hippoArgs(xnp, rhp, pPtr, injp, nwp, ts, hcm, eps))
      else:
        hippoLaunchKernel(moeReduceTile4HcCombineGroupedRmsNorm2048Kernel,
                          gridDim = gridHc, blockDim = blk, stream = stream,
                          args = hippoArgs(xnp, rhp, pPtr, injp, nwp, ts, hcm, eps))
      if hcCombinedOut != nil:
        hcCombinedOut[] = true
      return

    var oPtr = dstOut
    if (nRows and 3) == 0:
      let nVec = nRows div 4
      let gridRed = newDim3(((nVec + GpuBlockSize - 1) div GpuBlockSize).uint32, seqLen.uint32)
      hippoLaunchKernel(moeReduceTile4SlotsVec4Kernel, gridDim = gridRed, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, pPtr, nr, ts))
    else:
      let gridRed = newDim3(((nRows + GpuBlockSize - 1) div GpuBlockSize).uint32, seqLen.uint32)
      hippoLaunchKernel(moeReduceTile4SlotsScalarKernel, gridDim = gridRed, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, pPtr, nr, ts))
  else:
    discard dstOut; discard pairOut; discard nRows; discard topK; discard seqLen; discard stream
    discard hcXnOut; discard hcResHc; discard hcInject; discard hcNormW; discard hcMult; discard hcEps
    discard hcXnFp16

proc gpuMoeDownSumGroupedTile4WithSh*(dstOut, pairOut, interBuf, weights, grpMeta: pointer,
                                      downExps, shDown: GpuQuantMatrix,
                                      topK, seqLen: int, stream: HippoStream,
                                      hcXnOut: pointer = nil, hcResHc: pointer = nil,
                                      hcInject: pointer = nil, hcNormW: pointer = nil,
                                      hcMult = 0, hcEps = 1e-6'f32,
                                      hcCombinedOut: ptr bool = nil,
                                      hcXnFp16 = false, interIsFp16 = false) =
  ## Launch grouped Tile4 MoE+Sh Down reading each unique/shared expert once per Tile4 chunk, then deterministic slot reduce (or fused HC combine+norm).
  gpuMoeDownGroupedTile4PairsWithSh(pairOut, interBuf, weights, grpMeta, downExps, shDown, topK, seqLen, stream,
                                    interIsFp16 = interIsFp16)
  gpuMoeReduceTile4WithSh(dstOut, pairOut, downExps.nRows, topK, seqLen, stream,
                          hcXnOut = hcXnOut, hcResHc = hcResHc, hcInject = hcInject, hcNormW = hcNormW,
                          hcMult = hcMult, hcEps = hcEps, hcCombinedOut = hcCombinedOut,
                          hcXnFp16 = hcXnFp16)

# ---------------------------------------------------------------------------
# Opt #116: Single-Pass Grouped Tile16 PipeW WMMA 64x16 MoE+Sh (seqLen 5..16).
# Reads each active routed expert and the shared expert strictly ONCE across
# all 1..16 tokens (eliminating 2x-4x chunk splitting of Tile4) and fuses
# deterministic slot reduction + HC combine + grouped RMSNorm.
# ---------------------------------------------------------------------------

when HasWmma16:
  template defineMoeGateUpSiluGroupedTile16Q4KWmma64x16PipeWKernel(kName: untyped, xF16: static bool) =
    proc kName(
      interOut, xData: ptr cfloat,
      wGateExps, wUpExps, wShGate, wShUp: ptr uint8,
      grpMeta: ptr int32,
      nCols, nRows, topK: cint, gsb, usb: int64
    ) {.hippoGlobal.} =
      ## Opt #116/#132: 256T K-split2 PipeW Q4_K WMMA 64x16 grouped MoE+Sh Gate+Up+SiLU (F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
      var sTs {.hippoShared.}: array[16, cint]
      var sRed {.hippoShared.}: array[64 * 16 * 2, cfloat]
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]:
        return
      let mBase = 1'i32 + g * 18'i32
      let expId = meta[mBase]
      let cnt = meta[mBase + 1'i32]
      let tid = cint(threadIdx.x)
      if tid < cnt:
        sTs[tid] = meta[mBase + 2'i32 + tid]
      elif tid < 16'i32:
        sTs[tid] = -1'i32
      hippoSyncthreads()

      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let warpM = warpId shr 1'i32
      let warpK = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let rowBase = cint(blockIdx.x) * 64'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 4'i32
      let xCol4 = (tid and 15'i32) * 4'i32
      let xTs = sTs[xTok]
      let gTok = if xTs >= 0'i32: xTs shr 8'i32 else: -1'i32
      let isSh = expId < 0'i32
      let wG = cast[ptr UncheckedArray[uint8]](if isSh: wShGate else: wGateExps)
      let wU = cast[ptr UncheckedArray[uint8]](if isSh: wShUp else: wUpExps)
      when xF16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[uint16]](interOut)
      var accG = hippoWmmaZeroF32()
      var accU = hippoWmmaZeroF32()
      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64 + int(warpK * 32'i32)
      let bRowBase = int(lane16) * WmmaStride64 + int(warpK * 32'i32)
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      let rowBytes = int64(nCols shr 8'i32) * 144'i64
      var bsG = (if isSh: 0'i64 else: int64(expId) * gsb) + int64(gRow) * rowBytes
      var bsU = (if isSh: 0'i64 else: int64(expId) * usb) + int64(gRow) * rowBytes
      var hdrG0 = 0'u64; var hdrG1 = 0'u64
      var hdrU0 = 0'u64; var hdrU1 = 0'u64
      var q64 = 0'u64

      template pfHdr(wPtr: ptr UncheckedArray[uint8], bsBase: int64, h0, h1: var uint64) =
        when declared(hippoLoadU64):
          h0 = hippoLoadU64(addr wPtr[bsBase])
          h1 = hippoLoadU64(addr wPtr[bsBase + 8'i64])
        else:
          h0 = uint64(hippoLoadU32(addr wPtr[bsBase])) or (uint64(hippoLoadU32(addr wPtr[bsBase + 4'i64])) shl 32'u64)
          h1 = uint64(hippoLoadU32(addr wPtr[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr wPtr[bsBase + 12'i64])) shl 32'u64)
      template pfQ(wPtr: ptr UncheckedArray[uint8], bsBase: int64, grpIdx: cint) =
        let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          q64 = hippoLoadU64(addr wPtr[qOff])
        else:
          q64 = uint64(hippoLoadU32(addr wPtr[qOff])) or (uint64(hippoLoadU32(addr wPtr[qOff + 4'i64])) shl 32'u64)
      template unpackQ4Tile(h0, h1, qv: uint64, grpIdx: cint) =
        if okRow:
          let ddm = uint32(h0 and 0xFFFFFFFF'u64)
          let sw0 = uint32(h0 shr 32'u64)
          let sw1 = uint32(h1 and 0xFFFFFFFF'u64)
          let sw2 = uint32(h1 shr 32'u64)
          let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(grpIdx, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let ds0 = dVal * cfloat(sc0); let md0 = -(dmVal * cfloat(mn0))
          let ds1 = dVal * cfloat(sc1); let md1 = -(dmVal * cfloat(mn1))
          template u4(qw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaPackHalf4Dev(
              hippoFmaf(ds0, cfloat(qw and 0x0F'u32), md0),
              hippoFmaf(ds0, cfloat((qw shr 8'u32) and 0x0F'u32), md0),
              hippoFmaf(ds0, cfloat((qw shr 16'u32) and 0x0F'u32), md0),
              hippoFmaf(ds0, cfloat((qw shr 24'u32) and 0x0F'u32), md0))
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaPackHalf4Dev(
              hippoFmaf(ds1, cfloat((qw shr 4'u32) and 0x0F'u32), md1),
              hippoFmaf(ds1, cfloat((qw shr 12'u32) and 0x0F'u32), md1),
              hippoFmaf(ds1, cfloat((qw shr 20'u32) and 0x0F'u32), md1),
              hippoFmaf(ds1, cfloat(qw shr 28'u32), md1))
          u4(uint32(qv and 0xFFFFFFFF'u64), 0)
          u4(uint32(qv shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64

      if okRow:
        pfHdr(wG, bsG, hdrG0, hdrG1)
        pfQ(wG, bsG, 0'i32)

      var kCol = 0'i32
      while kCol < nCols:
        let grp = (kCol shr 6'i32) and 3'i32
        let xDst = int(xTok) * WmmaStride64 + int(xCol4)
        if gTok >= 0'i32:
          when xF16:
            cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[gTok * nCols + kCol + xCol4])[]
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, gTok * nCols + kCol + xCol4, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
        else:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
        unpackQ4Tile(hdrG0, hdrG1, q64, grp)
        hippoSyncthreads()

        # Prefetch Up while Gate WMMA runs.
        if okRow:
          if grp == 0'i32:
            pfHdr(wU, bsU, hdrU0, hdrU1)
          pfQ(wU, bsU, grp)
        template skG(ko: static int) =
          var fa {.noinit.}: HippoWmmaHalf16
          var fb {.noinit.}: HippoWmmaHalf16
          wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
          wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
          accG = hippoWmmaF32_16x16x16_f16(fb, fa, accG)
          wmmaSchedBarrierDev()
        skG(0)
        skG(16)
        hippoSyncthreads()

        # Unpack Up into sW (reusing sX!), then prefetch next Gate while Up WMMA runs.
        unpackQ4Tile(hdrU0, hdrU1, q64, grp)
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and okRow:
          if grp < 3'i32:
            pfQ(wG, bsG, grp + 1'i32)
          else:
            bsG = bsG + 144'i64
            bsU = bsU + 144'i64
            pfHdr(wG, bsG, hdrG0, hdrG1)
            pfQ(wG, bsG, 0'i32)
        template skU(ko: static int) =
          var fa {.noinit.}: HippoWmmaHalf16
          var fb {.noinit.}: HippoWmmaHalf16
          wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
          wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
          accU = hippoWmmaF32_16x16x16_f16(fb, fa, accU)
          wmmaSchedBarrierDev()
        skU(0)
        skU(16)
        hippoSyncthreads()
        kCol = nxtCol

      let lrOut = warpM * 16'i32 + lane16
      if warpK == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          let idx = int(lrOut) * 16 + int(lt)
          sRed[idx] = hippoWmmaGetF32(accG, i)
          sRed[1024 + idx] = hippoWmmaGetF32(accU, i)
      hippoSyncthreads()
      if warpK == 0'i32:
        let r = rowBase + lrOut
        let totalSlots = topK + 1'i32
        if r < nRows:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            if lt < cnt:
              let idx = int(lrOut) * 16 + int(lt)
              let gv = hippoWmmaGetF32(accG, i) + sRed[idx]
              let uv = hippoWmmaGetF32(accU, i) + sRed[1024 + idx]
              let ts = sTs[lt]
              let outIdx = ((ts shr 8'i32) * totalSlots + (ts and 0xFF'i32)) * nRows + r
              dst[outIdx] = hippoFloatToHalf((gv / (1.0'f32 + hippoExpf(-gv))) * uv)

  defineMoeGateUpSiluGroupedTile16Q4KWmma64x16PipeWKernel(moeGateUpSiluGroupedTile16Q4KWmma64x16PipeWKernel, false)
  defineMoeGateUpSiluGroupedTile16Q4KWmma64x16PipeWKernel(moeGateUpSiluGroupedTile16Q4KWmma64x16PipeWF16XKernel, true)

  proc moeDownGroupedTile16Q4KWmma64x16PipeWKernel(
    dstOut, interData, weightsData: ptr cfloat,
    wDownExps, wShDown: ptr uint8,
    grpMeta: ptr int32,
    nCols, nRows, topK: cint, dsb: int64
  ) {.hippoGlobal.} =
    ## Opt #116/#131: 256T K-split2 PipeW Q4_K WMMA 64x16 grouped MoE+Sh Down accumulating directly into L2-resident FP32 dstOut via unsafeAtomicAdd.
    var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
    var sSIdx {.hippoShared.}: array[16, cint]
    var sTok {.hippoShared.}: array[16, cint]
    var sWt {.hippoShared.}: array[16, cfloat]
    var sRed {.hippoShared.}: array[64 * 16, cfloat]
    let meta = cast[ptr UncheckedArray[int32]](grpMeta)
    let g = cint(blockIdx.y)
    if g >= meta[0]:
      return
    let mBase = 1'i32 + g * 18'i32
    let expId = meta[mBase]
    let cnt = meta[mBase + 1'i32]
    let totalSlots = topK + 1'i32
    let tid = cint(threadIdx.x)
    let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)
    if tid < cnt:
      let ts = meta[mBase + 2'i32 + tid]
      let tok = ts shr 8'i32
      let si = tok * totalSlots + (ts and 0xFF'i32)
      sSIdx[tid] = si
      sTok[tid] = tok
      sWt[tid] = wtsArr[si]
    elif tid < 16'i32:
      sSIdx[tid] = -1'i32
      sTok[tid] = 0'i32
      sWt[tid] = 0.0'f32
    hippoSyncthreads()

    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpK = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let rowBase = cint(blockIdx.x) * 64'i32
    let lr = tid shr 2'i32
    let q4 = tid and 3'i32
    let gRow = rowBase + lr
    let okRow = gRow < nRows
    let xTok = tid shr 4'i32
    let xCol4 = (tid and 15'i32) * 4'i32
    let xSIdx = sSIdx[xTok]
    let isSh = expId < 0'i32
    let w = cast[ptr UncheckedArray[uint8]](if isSh: wShDown else: wDownExps)
    let x16 = cast[ptr UncheckedArray[uint16]](interData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstOut)
    var acc = hippoWmmaZeroF32()
    let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64 + int(warpK * 32'i32)
    let bRowBase = int(lane16) * WmmaStride64 + int(warpK * 32'i32)
    let oLo = int(lr) * WmmaStride64 + int(q4) * 8
    var bsCur = (if isSh: 0'i64 else: int64(expId) * dsb) + int64(gRow) * int64(nCols shr 8'i32) * 144'i64
    var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
    template pfHdr(bsBase: int64) =
      when declared(hippoLoadU64):
        hdr0 = hippoLoadU64(addr w[bsBase])
        hdr1 = hippoLoadU64(addr w[bsBase + 8'i64])
      else:
        hdr0 = uint64(hippoLoadU32(addr w[bsBase])) or (uint64(hippoLoadU32(addr w[bsBase + 4'i64])) shl 32'u64)
        hdr1 = uint64(hippoLoadU32(addr w[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr w[bsBase + 12'i64])) shl 32'u64)
    template pfQ(bsBase: int64, grpIdx: cint) =
      let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
      when declared(hippoLoadU64):
        q64 = hippoLoadU64(addr w[qOff])
      else:
        q64 = uint64(hippoLoadU32(addr w[qOff])) or (uint64(hippoLoadU32(addr w[qOff + 4'i64])) shl 32'u64)
    if okRow:
      pfHdr(bsCur)
      pfQ(bsCur, 0'i32)
    var kCol = 0'i32
    while kCol < nCols:
      let grp = (kCol shr 6'i32) and 3'i32
      if okRow:
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
        let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
        let sw2 = uint32(hdr1 shr 32'u64)
        let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(grp, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
        let ds0 = dVal * cfloat(sc0); let md0 = -(dmVal * cfloat(mn0))
        let ds1 = dVal * cfloat(sc1); let md1 = -(dmVal * cfloat(mn1))
        template u4(qw: uint32, off: static int) =
          cast[ptr uint64](addr sW[oLo + off])[] = wmmaPackHalf4Dev(
            hippoFmaf(ds0, cfloat(qw and 0x0F'u32), md0),
            hippoFmaf(ds0, cfloat((qw shr 8'u32) and 0x0F'u32), md0),
            hippoFmaf(ds0, cfloat((qw shr 16'u32) and 0x0F'u32), md0),
            hippoFmaf(ds0, cfloat((qw shr 24'u32) and 0x0F'u32), md0))
          cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaPackHalf4Dev(
            hippoFmaf(ds1, cfloat((qw shr 4'u32) and 0x0F'u32), md1),
            hippoFmaf(ds1, cfloat((qw shr 12'u32) and 0x0F'u32), md1),
            hippoFmaf(ds1, cfloat((qw shr 20'u32) and 0x0F'u32), md1),
            hippoFmaf(ds1, cfloat(qw shr 28'u32), md1))
        u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
        u4(uint32(q64 shr 32'u64), 4)
      else:
        cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
        cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
      let xDst = int(xTok) * WmmaStride64 + int(xCol4)
      if xSIdx >= 0'i32:
        cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[xSIdx * nCols + kCol + xCol4])[]
      else:
        cast[ptr uint64](addr sX[xDst])[] = 0'u64
      hippoSyncthreads()
      let nxtCol = kCol + 64'i32
      if nxtCol < nCols and okRow:
        if grp < 3'i32:
          pfQ(bsCur, grp + 1'i32)
        else:
          bsCur = bsCur + 144'i64
          pfHdr(bsCur)
          pfQ(bsCur, 0'i32)
      template sk(ko: static int) =
        var fa {.noinit.}: HippoWmmaHalf16
        var fb {.noinit.}: HippoWmmaHalf16
        wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
        wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
        acc = hippoWmmaF32_16x16x16_f16(fb, fa, acc)
        wmmaSchedBarrierDev()
      sk(0)
      sk(16)
      hippoSyncthreads()
      kCol = nxtCol
    let lrOut = warpM * 16'i32 + lane16
    if warpK == 1'i32:
      for i in 0 ..< 8:
        let lt = laneHi + cint(i * 2)
        sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
    hippoSyncthreads()
    if warpK == 0'i32:
      let r = rowBase + lrOut
      if r < nRows:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          if lt < cnt:
            wmmaAtomicAddF32Dev(addr dst[sTok[lt] * nRows + r],
                                (hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]) * sWt[lt])

  proc moeDownGroupedTile16Q6KWmma64x16PipeWKernel(
    dstOut, interData, weightsData: ptr cfloat,
    wDownExps, wShDown: ptr uint8,
    grpMeta: ptr int32,
    nCols, nRows, topK: cint, dsb: int64
  ) {.hippoGlobal.} =
    ## Opt #116/#131: 256T K-split2 PipeW Q6_K WMMA 64x16 grouped MoE+Sh Down accumulating directly into L2-resident FP32 dstOut via unsafeAtomicAdd.
    var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[16 * WmmaStride64, uint16]
    var sSIdx {.hippoShared.}: array[16, cint]
    var sTok {.hippoShared.}: array[16, cint]
    var sWt {.hippoShared.}: array[16, cfloat]
    var sRed {.hippoShared.}: array[64 * 16, cfloat]
    let meta = cast[ptr UncheckedArray[int32]](grpMeta)
    let g = cint(blockIdx.y)
    if g >= meta[0]:
      return
    let mBase = 1'i32 + g * 18'i32
    let expId = meta[mBase]
    let cnt = meta[mBase + 1'i32]
    let totalSlots = topK + 1'i32
    let tid = cint(threadIdx.x)
    let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)
    if tid < cnt:
      let ts = meta[mBase + 2'i32 + tid]
      let tok = ts shr 8'i32
      let si = tok * totalSlots + (ts and 0xFF'i32)
      sSIdx[tid] = si
      sTok[tid] = tok
      sWt[tid] = wtsArr[si]
    elif tid < 16'i32:
      sSIdx[tid] = -1'i32
      sTok[tid] = 0'i32
      sWt[tid] = 0.0'f32
    hippoSyncthreads()

    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let warpM = warpId shr 1'i32
    let warpK = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let rowBase = cint(blockIdx.x) * 64'i32
    let lr = tid shr 2'i32
    let q4 = tid and 3'i32
    let gRow = rowBase + lr
    let okRow = gRow < nRows
    let xTok = tid shr 4'i32
    let xCol4 = (tid and 15'i32) * 4'i32
    let xSIdx = sSIdx[xTok]
    let isSh = expId < 0'i32
    let w = cast[ptr UncheckedArray[uint8]](if isSh: wShDown else: wDownExps)
    let x16 = cast[ptr UncheckedArray[uint16]](interData)
    let dst = cast[ptr UncheckedArray[cfloat]](dstOut)
    var acc = hippoWmmaZeroF32()
    let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64 + int(warpK * 32'i32)
    let bRowBase = int(lane16) * WmmaStride64 + int(warpK * 32'i32)
    let oLo = int(lr) * WmmaStride64 + int(q4) * 8
    let sh0 = uint32((q4 shr 1'i32) * 8'i32)
    var bsCur = (if isSh: 0'i64 else: int64(expId) * dsb) + int64(gRow) * int64(nCols shr 8'i32) * 210'i64
    var dVal = 0.0'f32
    var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
    template pfH(bsBase: int64, hi: cint) =
      if okRow:
        let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
        let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
        let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          sc64 = hippoLoadU64(addr w[scOff])
          ql0_64 = hippoLoadU64(addr w[qlOff])
          ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
          qh_64 = hippoLoadU64(addr w[qhOff])
        else:
          sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
          ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
          ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
          qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
    if okRow:
      dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
      pfH(bsCur, 0'i32)
    var kCol = 0'i32
    while kCol < nCols:
      let spRel = (kCol shr 6'i32) and 1'i32
      let hIdx = (kCol shr 7'i32) and 1'i32
      if okRow:
        let scSh = sh0 + uint32(spRel * 32'i32)
        let dA = dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64)))
        let dB = dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64)))
        let qlSh = uint32(spRel * 4'i32)
        let qhSh0 = uint32(spRel * 4'i32)
        let qhSh1 = qhSh0 + 2'u32
        template u4(qlw0, qlw1, qhw: uint32, off: static int) =
          block:
            let hb0 = qhw and 0xFF'u32; let hb1 = (qhw shr 8'u32) and 0xFF'u32
            let hb2 = (qhw shr 16'u32) and 0xFF'u32; let hb3 = qhw shr 24'u32
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaPackHalf4Dev(
              dA * cfloat(cint((((qlw0 and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb0 shr qhSh0) and 3'u32) shl 4'u32)) - 32'i32),
              dA * cfloat(cint(((((qlw0 shr 8'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb1 shr qhSh0) and 3'u32) shl 4'u32)) - 32'i32),
              dA * cfloat(cint(((((qlw0 shr 16'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb2 shr qhSh0) and 3'u32) shl 4'u32)) - 32'i32),
              dA * cfloat(cint((((qlw0 shr 24'u32) shr qlSh) and 0x0F'u32) or (((hb3 shr qhSh0) and 3'u32) shl 4'u32)) - 32'i32))
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaPackHalf4Dev(
              dB * cfloat(cint((((qlw1 and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb0 shr qhSh1) and 3'u32) shl 4'u32)) - 32'i32),
              dB * cfloat(cint(((((qlw1 shr 8'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb1 shr qhSh1) and 3'u32) shl 4'u32)) - 32'i32),
              dB * cfloat(cint(((((qlw1 shr 16'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb2 shr qhSh1) and 3'u32) shl 4'u32)) - 32'i32),
              dB * cfloat(cint((((qlw1 shr 24'u32) shr qlSh) and 0x0F'u32) or (((hb3 shr qhSh1) and 3'u32) shl 4'u32)) - 32'i32))
        u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
        u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
      else:
        cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
        cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
      let xDst = int(xTok) * WmmaStride64 + int(xCol4)
      if xSIdx >= 0'i32:
        cast[ptr uint64](addr sX[xDst])[] = cast[ptr uint64](addr x16[xSIdx * nCols + kCol + xCol4])[]
      else:
        cast[ptr uint64](addr sX[xDst])[] = 0'u64
      hippoSyncthreads()
      let nxtCol = kCol + 64'i32
      if nxtCol < nCols and spRel == 1'i32:
        if hIdx == 0'i32:
          pfH(bsCur, 1'i32)
        else:
          bsCur = bsCur + 210'i64
          if okRow:
            dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
            pfH(bsCur, 0'i32)
      template sk(ko: static int) =
        var fa {.noinit.}: HippoWmmaHalf16
        var fb {.noinit.}: HippoWmmaHalf16
        wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
        wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
        acc = hippoWmmaF32_16x16x16_f16(fb, fa, acc)
        wmmaSchedBarrierDev()
      sk(0)
      sk(16)
      hippoSyncthreads()
      kCol = nxtCol
    let lrOut = warpM * 16'i32 + lane16
    if warpK == 1'i32:
      for i in 0 ..< 8:
        let lt = laneHi + cint(i * 2)
        sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
    hippoSyncthreads()
    if warpK == 0'i32:
      let r = rowBase + lrOut
      if r < nRows:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          if lt < cnt:
            wmmaAtomicAddF32Dev(addr dst[sTok[lt] * nRows + r],
                                (hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]) * sWt[lt])

proc canMoeGroupedTile16WmmaWithSh*(gateExps, upExps, downExps, shGate, shUp, shDown: GpuQuantMatrix,
                                    nExperts, topK, seqLen, pairOutBytes: int): bool =
  ## Return true when single-pass Grouped Tile16/Tile32 PipeW WMMA MoE+Sh is supported for seqLen in 5..32.
  when HasWmma16:
    discard pairOutBytes
    if not gpuSupportsSmallWmma16():
      return false
    if seqLen < 5 or seqLen > 32 or nExperts <= 0 or nExperts > 256 or
       topK <= 0 or topK > 32 or seqLen * topK > 256 or
       shGate.nRows != gateExps.nRows or shDown.nRows != downExps.nRows or
       (gateExps.nCols and 255) != 0 or (downExps.nCols and 255) != 0:
      return false
    let guOk = gateExps.qType == GgmlTypeQ4K and upExps.qType == GgmlTypeQ4K and
               shGate.qType == GgmlTypeQ4K and shUp.qType == GgmlTypeQ4K
    let dnOk = (downExps.qType == GgmlTypeQ4K and shDown.qType == GgmlTypeQ4K) or
               (downExps.qType == GgmlTypeQ6K and shDown.qType == GgmlTypeQ6K)
    guOk and dnOk
  else:
    discard gateExps; discard upExps; discard downExps; discard shGate; discard shUp; discard shDown
    discard nExperts; discard topK; discard seqLen; discard pairOutBytes
    false

proc gpuMoeGateUpSiluGroupedTile16WmmaWithSh*(interOut, x, grpMeta: pointer,
                                              gateExps, upExps, shGate, shUp: GpuQuantMatrix,
                                              nExperts, topK, seqLen: int, stream: HippoStream,
                                              xIsFp16 = false) =
  ## Launch single-pass PipeW WMMA 64x16 grouped MoE+Sh Gate+Up+SiLU (1 weight read per active/shared expert, optional FP16 x).
  when HasWmma16:
    let shGrps = (seqLen + 15) div 16
    let maxGroups = shGrps + min(nExperts * shGrps, seqLen * topK)
    let grid = newDim3(((gateExps.nRows + 63) div 64).uint32, maxGroups.uint32)
    let blk = newDim3(256'u32)
    var oPtr = interOut; var xPtr = x; var mPtr = grpMeta
    var gPtr = gateExps.buf.devPtr; var uPtr = upExps.buf.devPtr
    var sgPtr = shGate.buf.devPtr; var suPtr = shUp.buf.devPtr
    var nc = gateExps.nCols.cint; var nr = gateExps.nRows.cint; var tk = topK.cint
    var gsb = gateExps.sliceBytes.int64; var usb = upExps.sliceBytes.int64
    if xIsFp16:
      hippoLaunchKernel(moeGateUpSiluGroupedTile16Q4KWmma64x16PipeWF16XKernel,
                        gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb))
    else:
      hippoLaunchKernel(moeGateUpSiluGroupedTile16Q4KWmma64x16PipeWKernel,
                        gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb))
  else:
    discard interOut; discard x; discard grpMeta; discard gateExps; discard upExps
    discard shGate; discard shUp; discard nExperts; discard topK; discard seqLen; discard stream; discard xIsFp16

proc gpuMoeDownSumGroupedTile16WmmaWithSh*(dstOut, pairOut, interBuf, weights, grpMeta: pointer,
                                           downExps, shDown: GpuQuantMatrix,
                                           nExperts, topK, seqLen: int, stream: HippoStream,
                                           hcXnOut: pointer = nil, hcResHc: pointer = nil,
                                           hcInject: pointer = nil, hcNormW: pointer = nil,
                                           hcMult = 0, hcEps = 1e-6'f32,
                                           hcCombinedOut: ptr bool = nil) =
  ## Launch single-pass PipeW WMMA 64x16 grouped MoE+Sh Down accumulating directly into L2-resident FP32 dstOut via unsafeAtomicAdd (zero pairOut traffic, zero moeReduce launch).
  if hcCombinedOut != nil:
    hcCombinedOut[] = false
  when HasWmma16:
    let shGrps = (seqLen + 15) div 16
    let maxGroups = shGrps + min(nExperts * shGrps, seqLen * topK)
    let gridDown = newDim3(((downExps.nRows + 63) div 64).uint32, maxGroups.uint32)
    let blk = newDim3(256'u32)
    hippoMemsetAsync(dstOut, 0, seqLen * downExps.nRows * sizeof(float32), stream)
    var oPtr = dstOut; var iPtr = interBuf; var wPtr = weights; var mPtr = grpMeta
    var dPtr = downExps.buf.devPtr; var sdPtr = shDown.buf.devPtr
    var nc = downExps.nCols.cint; var nr = downExps.nRows.cint; var tk = topK.cint
    var dsb = downExps.sliceBytes.int64
    if downExps.qType == GgmlTypeQ4K:
      hippoLaunchKernel(moeDownGroupedTile16Q4KWmma64x16PipeWKernel,
                        gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    else:
      hippoLaunchKernel(moeDownGroupedTile16Q6KWmma64x16PipeWKernel,
                        gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    discard pairOut; discard hcXnOut; discard hcResHc; discard hcInject; discard hcNormW
    discard hcMult; discard hcEps
  else:
    discard dstOut; discard pairOut; discard interBuf; discard weights; discard grpMeta
    discard downExps; discard shDown; discard nExperts; discard topK; discard seqLen; discard stream
    discard hcXnOut; discard hcResHc; discard hcInject; discard hcNormW; discard hcMult; discard hcEps

# ---------------------------------------------------------------------------
# Opt #125: Grouped Tile32 PipeW WMMA 64x32 MoE+Sh (seqLen 17..32, 1x weight read, zero sRed)
# ---------------------------------------------------------------------------

when HasWmma16:
  template defineMoeGateUpSiluGroupedTile32Q4KWmma64x32PipeWKernel(kName: untyped, xF16: static bool) =
    proc kName(
      interOut, xData: ptr cfloat,
      wGateExps, wUpExps, wShGate, wShUp: ptr uint8,
      grpMeta: ptr int32,
      nCols, nRows, topK: cint, gsb, usb: int64,
      dGateUp, dShGateUp: ptr cfloat
    ) {.hippoGlobal.} =
      ## Opt #125/#132: 256T (4x2 warp grid, zero sRed) PipeW Q4_K WMMA 64x32 grouped MoE+Sh Gate+Up+SiLU (F32 or FP16 x).
      var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
      var sX {.hippoShared16.}: array[32 * WmmaStride64, uint16]
      var sTs {.hippoShared.}: array[32, cint]
      let meta = cast[ptr UncheckedArray[int32]](grpMeta)
      let g = cint(blockIdx.y)
      if g >= meta[0]:
        return
      let mBase = 1'i32 + g * 34'i32
      let expId = meta[mBase]
      let cnt = meta[mBase + 1'i32]
      let tid = cint(threadIdx.x)
      let warpId = tid shr 5'i32
      let lane = tid and 31'i32
      let rowBase = cint(blockIdx.x) * 64'i32
      let isSh = expId < 0'i32
      let wG = cast[ptr UncheckedArray[uint8]](if isSh: wShGate else: wGateExps)
      let wU = cast[ptr UncheckedArray[uint8]](if isSh: wShUp else: wUpExps)
      when xF16:
        let x16 = cast[ptr UncheckedArray[uint16]](xData)
      else:
        let x = cast[ptr UncheckedArray[cfloat]](xData)
      let dst = cast[ptr UncheckedArray[uint16]](interOut)
      let rowBytes = int64(nCols shr 8'i32) * 144'i64
      let expG = if isSh: 0'i64 else: int64(expId) * gsb
      let expU = if isSh: 0'i64 else: int64(expId) * usb
      let totalSlots = topK + 1'i32
      let dUse = if isSh: dShGateUp else: dGateUp
      let dArr = cast[ptr UncheckedArray[cfloat]](dUse)

      if cnt <= 2'i32 and (nCols and 511'i32) == 0'i32:
        # Opt #153: Zero-LDS, zero-barrier register-direct Q4_K fast path for low-occupancy
        # experts (cnt == 1..2, ~75% of active experts in independent multi-slot B=4 MTP=3).
        let ts0 = meta[mBase + 2'i32]
        let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
        let nBlocks = nCols shr 8'i32
        let blkPar = lane shr 4'i32
        let sub2 = (lane shr 2'i32) and 3'i32
        let gLane = lane and 3'i32
        let qOff = int64(16'i32 + sub2 * 32'i32 + gLane * 8'i32)
        let xOff = sub2 * 64'i32 + gLane * 8'i32
        let xB0 = (ts0 shr 8'i32) * nCols
        let xB1 = (ts1 shr 8'i32) * nCols
        template loadX4Gu(idx: cint, v0, v1, v2, v3: var cfloat) =
          when xF16:
            when declared(hippoLoadU64):
              let u = hippoLoadU64(cast[ptr uint8](addr x16[idx]))
              v0 = hippoHalfToFloat(uint16(u and 0xFFFF'u64))
              v1 = hippoHalfToFloat(uint16((u shr 16'u64) and 0xFFFF'u64))
              v2 = hippoHalfToFloat(uint16((u shr 32'u64) and 0xFFFF'u64))
              v3 = hippoHalfToFloat(uint16(u shr 48'u64))
            else:
              v0 = hippoHalfToFloat(x16[idx])
              v1 = hippoHalfToFloat(x16[idx + 1'i32])
              v2 = hippoHalfToFloat(x16[idx + 2'i32])
              v3 = hippoHalfToFloat(x16[idx + 3'i32])
          else:
            loadX4(x, idx, v0, v1, v2, v3)
        var rStep = 0'i32
        while rStep < 8'i32:
          let row = rowBase + rStep * 8'i32 + warpId
          if row < nRows:
            let rbG = expG + int64(row) * rowBytes
            let rbU = expU + int64(row) * rowBytes
            var g0 = 0.0'f32; var g1 = 0.0'f32
            var u0 = 0.0'f32; var u1 = 0.0'f32
            var blkIdx = 0'i32
            while blkIdx < nBlocks:
              let curBlk = blkIdx + blkPar
              let bo = int64(curBlk) * 144'i64
              let xb = curBlk * 256'i32 + xOff
              let pG = rbG + bo; let pU = rbU + bo
              when declared(hippoLoadU64):
                let hGa = hippoLoadU64(addr wG[pG]); let hGb = hippoLoadU64(addr wG[pG + 8'i64]); let qG64 = hippoLoadU64(addr wG[pG + qOff])
                let hUa = hippoLoadU64(addr wU[pU]); let hUb = hippoLoadU64(addr wU[pU + 8'i64]); let qU64 = hippoLoadU64(addr wU[pU + qOff])
                let ddmG = uint32(hGa and 0xFFFFFFFF'u64); let swG0 = uint32(hGa shr 32'u64)
                let swG1 = uint32(hGb and 0xFFFFFFFF'u64); let swG2 = uint32(hGb shr 32'u64)
                let qGa = uint32(qG64 and 0xFFFFFFFF'u64); let qGb = uint32(qG64 shr 32'u64)
                let ddmU = uint32(hUa and 0xFFFFFFFF'u64); let swU0 = uint32(hUa shr 32'u64)
                let swU1 = uint32(hUb and 0xFFFFFFFF'u64); let swU2 = uint32(hUb shr 32'u64)
                let qUa = uint32(qU64 and 0xFFFFFFFF'u64); let qUb = uint32(qU64 shr 32'u64)
              else:
                let ddmG = hippoLoadU32(addr wG[pG]); let swG0 = hippoLoadU32(addr wG[pG + 4'i64])
                let swG1 = hippoLoadU32(addr wG[pG + 8'i64]); let swG2 = hippoLoadU32(addr wG[pG + 12'i64])
                let qGa = hippoLoadU32(addr wG[pG + qOff]); let qGb = hippoLoadU32(addr wG[pG + qOff + 4'i64])
                let ddmU = hippoLoadU32(addr wU[pU]); let swU0 = hippoLoadU32(addr wU[pU + 4'i64])
                let swU1 = hippoLoadU32(addr wU[pU + 8'i64]); let swU2 = hippoLoadU32(addr wU[pU + 12'i64])
                let qUa = hippoLoadU32(addr wU[pU + qOff]); let qUb = hippoLoadU32(addr wU[pU + qOff + 4'i64])
              let dG = hippoHalfToFloat(uint16(ddmG and 0xFFFF'u32)); let dmG = hippoHalfToFloat(uint16(ddmG shr 16'u32))
              var scG0, mnG0, scG1, mnG1: uint32
              getScaleMinK4PairWords(sub2, swG0, swG1, swG2, scG0, mnG0, scG1, mnG1)
              let dsG0 = dG * cfloat(scG0); let mdG0 = -(dmG * cfloat(mnG0))
              let dsG1 = dG * cfloat(scG1); let mdG1 = -(dmG * cfloat(mnG1))
              let dU = hippoHalfToFloat(uint16(ddmU and 0xFFFF'u32)); let dmU = hippoHalfToFloat(uint16(ddmU shr 16'u32))
              var scU0, mnU0, scU1, mnU1: uint32
              getScaleMinK4PairWords(sub2, swU0, swU1, swU2, scU0, mnU0, scU1, mnU1)
              let dsU0 = dU * cfloat(scU0); let mdU0 = -(dmU * cfloat(mnU0))
              let dsU1 = dU * cfloat(scU1); let mdU1 = -(dmU * cfloat(mnU1))
              block:
                let wg0 = hippoFmaf(dsG0, cfloat(qGa and 0x0F'u32), mdG0)
                let wg1 = hippoFmaf(dsG0, cfloat((qGa shr 8'u32) and 0x0F'u32), mdG0)
                let wg2 = hippoFmaf(dsG0, cfloat((qGa shr 16'u32) and 0x0F'u32), mdG0)
                let wg3 = hippoFmaf(dsG0, cfloat((qGa shr 24'u32) and 0x0F'u32), mdG0)
                let wg4 = hippoFmaf(dsG0, cfloat(qGb and 0x0F'u32), mdG0)
                let wg5 = hippoFmaf(dsG0, cfloat((qGb shr 8'u32) and 0x0F'u32), mdG0)
                let wg6 = hippoFmaf(dsG0, cfloat((qGb shr 16'u32) and 0x0F'u32), mdG0)
                let wg7 = hippoFmaf(dsG0, cfloat((qGb shr 24'u32) and 0x0F'u32), mdG0)
                let wu0 = hippoFmaf(dsU0, cfloat(qUa and 0x0F'u32), mdU0)
                let wu1 = hippoFmaf(dsU0, cfloat((qUa shr 8'u32) and 0x0F'u32), mdU0)
                let wu2 = hippoFmaf(dsU0, cfloat((qUa shr 16'u32) and 0x0F'u32), mdU0)
                let wu3 = hippoFmaf(dsU0, cfloat((qUa shr 24'u32) and 0x0F'u32), mdU0)
                let wu4 = hippoFmaf(dsU0, cfloat(qUb and 0x0F'u32), mdU0)
                let wu5 = hippoFmaf(dsU0, cfloat((qUb shr 8'u32) and 0x0F'u32), mdU0)
                let wu6 = hippoFmaf(dsU0, cfloat((qUb shr 16'u32) and 0x0F'u32), mdU0)
                let wu7 = hippoFmaf(dsU0, cfloat((qUb shr 24'u32) and 0x0F'u32), mdU0)
                template doLo(xBase: cint, accG, accU: var cfloat) =
                  block:
                    var x0, x1, x2, x3: cfloat
                    loadX4Gu(xBase + xb, x0, x1, x2, x3)
                    accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3, accG))))
                    accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3, accU))))
                    loadX4Gu(xBase + xb + 4'i32, x0, x1, x2, x3)
                    accG = hippoFmaf(wg4, x0, hippoFmaf(wg5, x1, hippoFmaf(wg6, x2, hippoFmaf(wg7, x3, accG))))
                    accU = hippoFmaf(wu4, x0, hippoFmaf(wu5, x1, hippoFmaf(wu6, x2, hippoFmaf(wu7, x3, accU))))
                doLo(xB0, g0, u0)
                if cnt > 1'i32: doLo(xB1, g1, u1)
              block:
                let wg0 = hippoFmaf(dsG1, cfloat((qGa shr 4'u32) and 0x0F'u32), mdG1)
                let wg1 = hippoFmaf(dsG1, cfloat((qGa shr 12'u32) and 0x0F'u32), mdG1)
                let wg2 = hippoFmaf(dsG1, cfloat((qGa shr 20'u32) and 0x0F'u32), mdG1)
                let wg3 = hippoFmaf(dsG1, cfloat(qGa shr 28'u32), mdG1)
                let wg4 = hippoFmaf(dsG1, cfloat((qGb shr 4'u32) and 0x0F'u32), mdG1)
                let wg5 = hippoFmaf(dsG1, cfloat((qGb shr 12'u32) and 0x0F'u32), mdG1)
                let wg6 = hippoFmaf(dsG1, cfloat((qGb shr 20'u32) and 0x0F'u32), mdG1)
                let wg7 = hippoFmaf(dsG1, cfloat(qGb shr 28'u32), mdG1)
                let wu0 = hippoFmaf(dsU1, cfloat((qUa shr 4'u32) and 0x0F'u32), mdU1)
                let wu1 = hippoFmaf(dsU1, cfloat((qUa shr 12'u32) and 0x0F'u32), mdU1)
                let wu2 = hippoFmaf(dsU1, cfloat((qUa shr 20'u32) and 0x0F'u32), mdU1)
                let wu3 = hippoFmaf(dsU1, cfloat(qUa shr 28'u32), mdU1)
                let wu4 = hippoFmaf(dsU1, cfloat((qUb shr 4'u32) and 0x0F'u32), mdU1)
                let wu5 = hippoFmaf(dsU1, cfloat((qUb shr 12'u32) and 0x0F'u32), mdU1)
                let wu6 = hippoFmaf(dsU1, cfloat((qUb shr 20'u32) and 0x0F'u32), mdU1)
                let wu7 = hippoFmaf(dsU1, cfloat(qUb shr 28'u32), mdU1)
                template doHi(xBase: cint, accG, accU: var cfloat) =
                  block:
                    var x0, x1, x2, x3: cfloat
                    loadX4Gu(xBase + xb + 32'i32, x0, x1, x2, x3)
                    accG = hippoFmaf(wg0, x0, hippoFmaf(wg1, x1, hippoFmaf(wg2, x2, hippoFmaf(wg3, x3, accG))))
                    accU = hippoFmaf(wu0, x0, hippoFmaf(wu1, x1, hippoFmaf(wu2, x2, hippoFmaf(wu3, x3, accU))))
                    loadX4Gu(xBase + xb + 36'i32, x0, x1, x2, x3)
                    accG = hippoFmaf(wg4, x0, hippoFmaf(wg5, x1, hippoFmaf(wg6, x2, hippoFmaf(wg7, x3, accG))))
                    accU = hippoFmaf(wu4, x0, hippoFmaf(wu5, x1, hippoFmaf(wu6, x2, hippoFmaf(wu7, x3, accU))))
                doHi(xB0, g0, u0)
                if cnt > 1'i32: doHi(xB1, g1, u1)
              blkIdx = blkIdx + 2'i32
            template emitSmall(ts: cint, gv, uv: cfloat) =
              var rg = warpReduceSum(gv)
              var ru = warpReduceSum(uv)
              if lane == 0'i32:
                let tok = ts shr 8'i32
                let slot = ts and 0xFF'i32
                if dUse != nil:
                  let dBase = if slot < topK:
                                int64(tok * topK + slot) * int64(2'i32 * nRows)
                              else:
                                int64(tok) * int64(2'i32 * nRows)
                  rg = rg + dArr[dBase + int64(row)]
                  ru = ru + dArr[dBase + int64(nRows + row)]
                dst[(tok * totalSlots + slot) * nRows + row] =
                  hippoFloatToHalf((rg / (1.0'f32 + hippoExpf(-rg))) * ru)
            emitSmall(ts0, g0, u0)
            if cnt > 1'i32: emitSmall(ts1, g1, u1)
          rStep = rStep + 1'i32
        return

      if tid < cnt:
        sTs[tid] = meta[mBase + 2'i32 + tid]
      elif tid < 32'i32:
        sTs[tid] = -1'i32
      hippoSyncthreads()

      let warpM = warpId shr 1'i32
      let warpN = warpId and 1'i32
      let lane16 = lane and 15'i32
      let laneHi = lane shr 4'i32
      let lr = tid shr 2'i32
      let q4 = tid and 3'i32
      let gRow = rowBase + lr
      let okRow = gRow < nRows
      let xTok = tid shr 3'i32
      let xCol8 = (tid and 7'i32) * 8'i32
      let xTs = sTs[xTok]
      let gTok = if xTs >= 0'i32: xTs shr 8'i32 else: -1'i32
      let useKSplit = cnt <= 16'i32
      var accG = hippoWmmaZeroF32()
      var accU = hippoWmmaZeroF32()
      let kHalfOff = if useKSplit: int(warpN * 32'i32) else: 0
      let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64 + kHalfOff
      let bRowBase = int((if useKSplit: 0'i32 else: warpN * 16'i32) + lane16) * WmmaStride64 + kHalfOff
      let oLo = int(lr) * WmmaStride64 + int(q4) * 8
      var bsG = expG + int64(gRow) * rowBytes
      var bsU = expU + int64(gRow) * rowBytes
      var hdrG0 = 0'u64; var hdrG1 = 0'u64
      var hdrU0 = 0'u64; var hdrU1 = 0'u64
      var q64 = 0'u64

      template pfHdr(wPtr: ptr UncheckedArray[uint8], bsBase: int64, h0, h1: var uint64) =
        when declared(hippoLoadU64):
          h0 = hippoLoadU64(addr wPtr[bsBase])
          h1 = hippoLoadU64(addr wPtr[bsBase + 8'i64])
        else:
          h0 = uint64(hippoLoadU32(addr wPtr[bsBase])) or (uint64(hippoLoadU32(addr wPtr[bsBase + 4'i64])) shl 32'u64)
          h1 = uint64(hippoLoadU32(addr wPtr[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr wPtr[bsBase + 12'i64])) shl 32'u64)
      template pfQ(wPtr: ptr UncheckedArray[uint8], bsBase: int64, grpIdx: cint) =
        let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          q64 = hippoLoadU64(addr wPtr[qOff])
        else:
          q64 = uint64(hippoLoadU32(addr wPtr[qOff])) or (uint64(hippoLoadU32(addr wPtr[qOff + 4'i64])) shl 32'u64)
      template unpackQ4Tile(h0, h1, qv: uint64, grpIdx: cint) =
        if okRow:
          let ddm = uint32(h0 and 0xFFFFFFFF'u64)
          let sw0 = uint32(h0 shr 32'u64)
          let sw1 = uint32(h1 and 0xFFFFFFFF'u64)
          let sw2 = uint32(h1 shr 32'u64)
          let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
          let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
          var sc0, mn0, sc1, mn1: uint32
          getScaleMinK4PairWords(grpIdx, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
          let ds0 = dVal * cfloat(sc0); let md0 = -(dmVal * cfloat(mn0))
          let ds1 = dVal * cfloat(sc1); let md1 = -(dmVal * cfloat(mn1))
          template u4(qw: uint32, off: static int) =
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaPackHalf4Dev(
              hippoFmaf(ds0, cfloat(qw and 0x0F'u32), md0),
              hippoFmaf(ds0, cfloat((qw shr 8'u32) and 0x0F'u32), md0),
              hippoFmaf(ds0, cfloat((qw shr 16'u32) and 0x0F'u32), md0),
              hippoFmaf(ds0, cfloat((qw shr 24'u32) and 0x0F'u32), md0))
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaPackHalf4Dev(
              hippoFmaf(ds1, cfloat((qw shr 4'u32) and 0x0F'u32), md1),
              hippoFmaf(ds1, cfloat((qw shr 12'u32) and 0x0F'u32), md1),
              hippoFmaf(ds1, cfloat((qw shr 20'u32) and 0x0F'u32), md1),
              hippoFmaf(ds1, cfloat(qw shr 28'u32), md1))
          u4(uint32(qv and 0xFFFFFFFF'u64), 0)
          u4(uint32(qv shr 32'u64), 4)
        else:
          cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
          cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64

      if okRow:
        pfHdr(wG, bsG, hdrG0, hdrG1)
        pfQ(wG, bsG, 0'i32)

      var kCol = 0'i32
      while kCol < nCols:
        let grp = (kCol shr 6'i32) and 3'i32
        let xDst = int(xTok) * WmmaStride64 + int(xCol8)
        if gTok >= 0'i32:
          when xF16:
            var xv {.noinit.}: WmmaX16Dev
            wmmaLoad16BOutDev(addr xv, addr x16[gTok * nCols + kCol + xCol8], 1'i32)
            wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
          else:
            var v0, v1, v2, v3: cfloat
            loadX4(x, gTok * nCols + kCol + xCol8, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst, v0, v1, v2, v3)
            loadX4(x, gTok * nCols + kCol + xCol8 + 4'i32, v0, v1, v2, v3)
            wmmaStoreHalf4U64(sX, xDst + 4, v0, v1, v2, v3)
        elif (not useKSplit) or xTok < 16'i32:
          cast[ptr uint64](addr sX[xDst])[] = 0'u64
          cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
        unpackQ4Tile(hdrG0, hdrG1, q64, grp)
        hippoSyncthreads()

        if okRow:
          if grp == 0'i32:
            pfHdr(wU, bsU, hdrU0, hdrU1)
          pfQ(wU, bsU, grp)
        template skG(ko: static int) =
          var fa {.noinit.}: HippoWmmaHalf16
          var fb {.noinit.}: HippoWmmaHalf16
          wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
          wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
          accG = hippoWmmaF32_16x16x16_f16(fb, fa, accG)
          wmmaSchedBarrierDev()
        skG(0); skG(16)
        if not useKSplit:
          skG(32); skG(48)
        hippoSyncthreads()

        unpackQ4Tile(hdrU0, hdrU1, q64, grp)
        hippoSyncthreads()
        let nxtCol = kCol + 64'i32
        if nxtCol < nCols and okRow:
          if grp < 3'i32:
            pfQ(wG, bsG, grp + 1'i32)
          else:
            bsG = bsG + 144'i64
            bsU = bsU + 144'i64
            pfHdr(wG, bsG, hdrG0, hdrG1)
            pfQ(wG, bsG, 0'i32)
        template skU(ko: static int) =
          var fa {.noinit.}: HippoWmmaHalf16
          var fb {.noinit.}: HippoWmmaHalf16
          wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
          wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
          accU = hippoWmmaF32_16x16x16_f16(fb, fa, accU)
          wmmaSchedBarrierDev()
        skU(0); skU(16)
        if not useKSplit:
          skU(32); skU(48)
        hippoSyncthreads()
        kCol = nxtCol

      let lrOut = warpM * 16'i32 + lane16
      if useKSplit:
        let sRed = cast[ptr UncheckedArray[cfloat]](addr sW[0])
        if warpN == 1'i32:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            let idx = int(lrOut) * 16 + int(lt)
            sRed[idx] = hippoWmmaGetF32(accG, i)
            sRed[1024 + idx] = hippoWmmaGetF32(accU, i)
        hippoSyncthreads()
        if warpN == 0'i32:
          let r = rowBase + lrOut
          if r < nRows:
            for i in 0 ..< 8:
              let lt = laneHi + cint(i * 2)
              if lt < cnt:
                let idx = int(lrOut) * 16 + int(lt)
                var gv = hippoWmmaGetF32(accG, i) + sRed[idx]
                var uv = hippoWmmaGetF32(accU, i) + sRed[1024 + idx]
                let ts = sTs[lt]
                let tok = ts shr 8'i32
                let slot = ts and 0xFF'i32
                if dUse != nil:
                  let dBase = if slot < topK:
                                int64(tok * topK + slot) * int64(2'i32 * nRows)
                              else:
                                int64(tok) * int64(2'i32 * nRows)
                  gv = gv + dArr[dBase + int64(r)]
                  uv = uv + dArr[dBase + int64(nRows + r)]
                let outIdx = (tok * totalSlots + slot) * nRows + r
                dst[outIdx] = hippoFloatToHalf((gv / (1.0'f32 + hippoExpf(-gv))) * uv)
      else:
        let r = rowBase + lrOut
        if r < nRows:
          let tBase = warpN * 16'i32 + laneHi
          for i in 0 ..< 8:
            let lt = tBase + cint(i * 2)
            if lt < cnt:
              var gv = hippoWmmaGetF32(accG, i)
              var uv = hippoWmmaGetF32(accU, i)
              let ts = sTs[lt]
              let tok = ts shr 8'i32
              let slot = ts and 0xFF'i32
              if dUse != nil:
                let dBase = if slot < topK:
                              int64(tok * topK + slot) * int64(2'i32 * nRows)
                            else:
                              int64(tok) * int64(2'i32 * nRows)
                gv = gv + dArr[dBase + int64(r)]
                uv = uv + dArr[dBase + int64(nRows + r)]
              let outIdx = (tok * totalSlots + slot) * nRows + r
              dst[outIdx] = hippoFloatToHalf((gv / (1.0'f32 + hippoExpf(-gv))) * uv)

  defineMoeGateUpSiluGroupedTile32Q4KWmma64x32PipeWKernel(moeGateUpSiluGroupedTile32Q4KWmma64x32PipeWKernel, false)
  defineMoeGateUpSiluGroupedTile32Q4KWmma64x32PipeWKernel(moeGateUpSiluGroupedTile32Q4KWmma64x32PipeWF16XKernel, true)

  proc moeDownGroupedTile32Q4KWmma64x32PipeWKernel(
    pairOut, interData, weightsData: ptr cfloat,
    wDownExps, wShDown: ptr uint8,
    grpMeta: ptr int32,
    nCols, nRows, topK: cint, dsb: int64
  ) {.hippoGlobal.} =
    ## Opt #125: 256T (4x2 warp grid, zero sRed) PipeW Q4_K WMMA 64x32 grouped MoE+Sh Down (1x weight read for 1..32 tokens).
    var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[32 * WmmaStride64, uint16]
    var sSIdx {.hippoShared.}: array[32, cint]
    var sTok {.hippoShared.}: array[32, cint]
    var sWt {.hippoShared.}: array[32, cfloat]
    let meta = cast[ptr UncheckedArray[int32]](grpMeta)
    let g = cint(blockIdx.y)
    if g >= meta[0]:
      return
    let mBase = 1'i32 + g * 34'i32
    let expId = meta[mBase]
    let cnt = meta[mBase + 1'i32]
    let totalSlots = topK + 1'i32
    let tid = cint(threadIdx.x)
    let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let rowBase = cint(blockIdx.x) * 64'i32
    let isSh = expId < 0'i32
    let w = cast[ptr UncheckedArray[uint8]](if isSh: wShDown else: wDownExps)
    let x16 = cast[ptr UncheckedArray[uint16]](interData)
    let dst = cast[ptr UncheckedArray[cfloat]](pairOut)
    let rowBytes = int64(nCols shr 8'i32) * 144'i64
    let expBase = if isSh: 0'i64 else: int64(expId) * dsb

    if cnt <= 2'i32 and (nCols and 511'i32) == 0'i32:
      # Opt #153: Zero-LDS, zero-barrier register-direct Q4_K Down fast path for cnt == 1..2
      # (covers nCols=512 in a single 2-block warp pass with zero WMMA padding).
      let ts0 = meta[mBase + 2'i32]
      let tok0 = ts0 shr 8'i32
      let si0 = tok0 * totalSlots + (ts0 and 0xFF'i32)
      let wt0 = wtsArr[si0]
      let xB0 = si0 * nCols
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let tok1 = ts1 shr 8'i32
      let si1 = tok1 * totalSlots + (ts1 and 0xFF'i32)
      let wt1 = wtsArr[si1]
      let xB1 = si1 * nCols
      let nBlocks = nCols shr 8'i32
      let blkPar = lane shr 4'i32
      let sub2 = (lane shr 2'i32) and 3'i32
      let gLane = lane and 3'i32
      let qOff = int64(16'i32 + sub2 * 32'i32 + gLane * 8'i32)
      let xOff = sub2 * 64'i32 + gLane * 8'i32
      template loadX4DnQ4(idx: cint, v0, v1, v2, v3: var cfloat) =
        when declared(hippoLoadU64):
          let u = hippoLoadU64(cast[ptr uint8](addr x16[idx]))
          v0 = hippoHalfToFloat(uint16(u and 0xFFFF'u64))
          v1 = hippoHalfToFloat(uint16((u shr 16'u64) and 0xFFFF'u64))
          v2 = hippoHalfToFloat(uint16((u shr 32'u64) and 0xFFFF'u64))
          v3 = hippoHalfToFloat(uint16(u shr 48'u64))
        else:
          v0 = hippoHalfToFloat(x16[idx])
          v1 = hippoHalfToFloat(x16[idx + 1'i32])
          v2 = hippoHalfToFloat(x16[idx + 2'i32])
          v3 = hippoHalfToFloat(x16[idx + 3'i32])
      var rStep = 0'i32
      while rStep < 8'i32:
        let row = rowBase + rStep * 8'i32 + warpId
        if row < nRows:
          let rb = expBase + int64(row) * rowBytes
          var a0 = 0.0'f32; var a1 = 0.0'f32
          var blkIdx = 0'i32
          while blkIdx < nBlocks:
            let curBlk = blkIdx + blkPar
            let pW = rb + int64(curBlk) * 144'i64
            let xb = curBlk * 256'i32 + xOff
            when declared(hippoLoadU64):
              let ha = hippoLoadU64(addr w[pW]); let hb = hippoLoadU64(addr w[pW + 8'i64]); let q64 = hippoLoadU64(addr w[pW + qOff])
              let ddm = uint32(ha and 0xFFFFFFFF'u64); let sw0 = uint32(ha shr 32'u64)
              let sw1 = uint32(hb and 0xFFFFFFFF'u64); let sw2 = uint32(hb shr 32'u64)
              let qa = uint32(q64 and 0xFFFFFFFF'u64); let qb = uint32(q64 shr 32'u64)
            else:
              let ddm = hippoLoadU32(addr w[pW]); let sw0 = hippoLoadU32(addr w[pW + 4'i64])
              let sw1 = hippoLoadU32(addr w[pW + 8'i64]); let sw2 = hippoLoadU32(addr w[pW + 12'i64])
              let qa = hippoLoadU32(addr w[pW + qOff]); let qb = hippoLoadU32(addr w[pW + qOff + 4'i64])
            let dV = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32)); let dmV = hippoHalfToFloat(uint16(ddm shr 16'u32))
            var sc0, mn0, sc1, mn1: uint32
            getScaleMinK4PairWords(sub2, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
            let ds0 = dV * cfloat(sc0); let md0 = -(dmV * cfloat(mn0))
            let ds1 = dV * cfloat(sc1); let md1 = -(dmV * cfloat(mn1))
            block:
              let w0 = hippoFmaf(ds0, cfloat(qa and 0x0F'u32), md0)
              let w1 = hippoFmaf(ds0, cfloat((qa shr 8'u32) and 0x0F'u32), md0)
              let w2 = hippoFmaf(ds0, cfloat((qa shr 16'u32) and 0x0F'u32), md0)
              let w3 = hippoFmaf(ds0, cfloat((qa shr 24'u32) and 0x0F'u32), md0)
              let w4 = hippoFmaf(ds0, cfloat(qb and 0x0F'u32), md0)
              let w5 = hippoFmaf(ds0, cfloat((qb shr 8'u32) and 0x0F'u32), md0)
              let w6 = hippoFmaf(ds0, cfloat((qb shr 16'u32) and 0x0F'u32), md0)
              let w7 = hippoFmaf(ds0, cfloat((qb shr 24'u32) and 0x0F'u32), md0)
              template dotLo(xBase: cint, accV: var cfloat) =
                block:
                  var x0, x1, x2, x3: cfloat
                  loadX4DnQ4(xBase + xb, x0, x1, x2, x3)
                  accV = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accV))))
                  loadX4DnQ4(xBase + xb + 4'i32, x0, x1, x2, x3)
                  accV = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accV))))
              dotLo(xB0, a0)
              if cnt > 1'i32: dotLo(xB1, a1)
            block:
              let w0 = hippoFmaf(ds1, cfloat((qa shr 4'u32) and 0x0F'u32), md1)
              let w1 = hippoFmaf(ds1, cfloat((qa shr 12'u32) and 0x0F'u32), md1)
              let w2 = hippoFmaf(ds1, cfloat((qa shr 20'u32) and 0x0F'u32), md1)
              let w3 = hippoFmaf(ds1, cfloat(qa shr 28'u32), md1)
              let w4 = hippoFmaf(ds1, cfloat((qb shr 4'u32) and 0x0F'u32), md1)
              let w5 = hippoFmaf(ds1, cfloat((qb shr 12'u32) and 0x0F'u32), md1)
              let w6 = hippoFmaf(ds1, cfloat((qb shr 20'u32) and 0x0F'u32), md1)
              let w7 = hippoFmaf(ds1, cfloat(qb shr 28'u32), md1)
              template dotHi(xBase: cint, accV: var cfloat) =
                block:
                  var x0, x1, x2, x3: cfloat
                  loadX4DnQ4(xBase + xb + 32'i32, x0, x1, x2, x3)
                  accV = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, accV))))
                  loadX4DnQ4(xBase + xb + 36'i32, x0, x1, x2, x3)
                  accV = hippoFmaf(w4, x0, hippoFmaf(w5, x1, hippoFmaf(w6, x2, hippoFmaf(w7, x3, accV))))
              dotHi(xB0, a0)
              if cnt > 1'i32: dotHi(xB1, a1)
            blkIdx = blkIdx + 2'i32
          let r0 = warpReduceSum(a0)
          if lane == 0'i32:
            wmmaAtomicAddF32Dev(addr dst[tok0 * nRows + row], r0 * wt0)
          if cnt > 1'i32:
            let r1 = warpReduceSum(a1)
            if lane == 0'i32:
              wmmaAtomicAddF32Dev(addr dst[tok1 * nRows + row], r1 * wt1)
        rStep = rStep + 1'i32
      return

    if tid < cnt:
      let ts = meta[mBase + 2'i32 + tid]
      let tok = ts shr 8'i32
      let si = tok * totalSlots + (ts and 0xFF'i32)
      sSIdx[tid] = si
      sTok[tid] = tok
      sWt[tid] = wtsArr[si]
    elif tid < 32'i32:
      sSIdx[tid] = -1'i32
      sTok[tid] = 0'i32
      sWt[tid] = 0.0'f32
    hippoSyncthreads()

    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let lr = tid shr 2'i32
    let q4 = tid and 3'i32
    let gRow = rowBase + lr
    let okRow = gRow < nRows
    let xTok = tid shr 3'i32
    let xCol8 = (tid and 7'i32) * 8'i32
    let xSIdx = sSIdx[xTok]
    let useKSplit = cnt <= 16'i32
    var acc = hippoWmmaZeroF32()
    let kHalfOff = if useKSplit: int(warpN * 32'i32) else: 0
    let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64 + kHalfOff
    let bRowBase = int((if useKSplit: 0'i32 else: warpN * 16'i32) + lane16) * WmmaStride64 + kHalfOff
    let oLo = int(lr) * WmmaStride64 + int(q4) * 8
    var bsCur = expBase + int64(gRow) * rowBytes
    var hdr0 = 0'u64; var hdr1 = 0'u64; var q64 = 0'u64
    template pfHdr(bsBase: int64) =
      when declared(hippoLoadU64):
        hdr0 = hippoLoadU64(addr w[bsBase])
        hdr1 = hippoLoadU64(addr w[bsBase + 8'i64])
      else:
        hdr0 = uint64(hippoLoadU32(addr w[bsBase])) or (uint64(hippoLoadU32(addr w[bsBase + 4'i64])) shl 32'u64)
        hdr1 = uint64(hippoLoadU32(addr w[bsBase + 8'i64])) or (uint64(hippoLoadU32(addr w[bsBase + 12'i64])) shl 32'u64)
    template pfQ(bsBase: int64, grpIdx: cint) =
      let qOff = bsBase + 16'i64 + int64(grpIdx * 32'i32) + int64(q4) * 8'i64
      when declared(hippoLoadU64):
        q64 = hippoLoadU64(addr w[qOff])
      else:
        q64 = uint64(hippoLoadU32(addr w[qOff])) or (uint64(hippoLoadU32(addr w[qOff + 4'i64])) shl 32'u64)
    if okRow:
      pfHdr(bsCur)
      pfQ(bsCur, 0'i32)
    var kCol = 0'i32
    while kCol < nCols:
      let grp = (kCol shr 6'i32) and 3'i32
      if okRow:
        let ddm = uint32(hdr0 and 0xFFFFFFFF'u64)
        let sw0 = uint32(hdr0 shr 32'u64)
        let sw1 = uint32(hdr1 and 0xFFFFFFFF'u64)
        let sw2 = uint32(hdr1 shr 32'u64)
        let dVal = hippoHalfToFloat(uint16(ddm and 0xFFFF'u32))
        let dmVal = hippoHalfToFloat(uint16(ddm shr 16'u32))
        var sc0, mn0, sc1, mn1: uint32
        getScaleMinK4PairWords(grp, sw0, sw1, sw2, sc0, mn0, sc1, mn1)
        let ds0 = dVal * cfloat(sc0); let md0 = -(dmVal * cfloat(mn0))
        let ds1 = dVal * cfloat(sc1); let md1 = -(dmVal * cfloat(mn1))
        template u4(qw: uint32, off: static int) =
          cast[ptr uint64](addr sW[oLo + off])[] = wmmaPackHalf4Dev(
            hippoFmaf(ds0, cfloat(qw and 0x0F'u32), md0),
            hippoFmaf(ds0, cfloat((qw shr 8'u32) and 0x0F'u32), md0),
            hippoFmaf(ds0, cfloat((qw shr 16'u32) and 0x0F'u32), md0),
            hippoFmaf(ds0, cfloat((qw shr 24'u32) and 0x0F'u32), md0))
          cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaPackHalf4Dev(
            hippoFmaf(ds1, cfloat((qw shr 4'u32) and 0x0F'u32), md1),
            hippoFmaf(ds1, cfloat((qw shr 12'u32) and 0x0F'u32), md1),
            hippoFmaf(ds1, cfloat((qw shr 20'u32) and 0x0F'u32), md1),
            hippoFmaf(ds1, cfloat(qw shr 28'u32), md1))
        u4(uint32(q64 and 0xFFFFFFFF'u64), 0)
        u4(uint32(q64 shr 32'u64), 4)
      else:
        cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
        cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
      let xDst = int(xTok) * WmmaStride64 + int(xCol8)
      if xSIdx >= 0'i32:
        var xv {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv, addr x16[xSIdx * nCols + kCol + xCol8], 1'i32)
        wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
      elif (not useKSplit) or xTok < 16'i32:
        cast[ptr uint64](addr sX[xDst])[] = 0'u64
        cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
      hippoSyncthreads()
      let nxtCol = kCol + 64'i32
      if nxtCol < nCols and okRow:
        if grp < 3'i32:
          pfQ(bsCur, grp + 1'i32)
        else:
          bsCur = bsCur + 144'i64
          pfHdr(bsCur)
          pfQ(bsCur, 0'i32)
      template sk(ko: static int) =
        var fa {.noinit.}: HippoWmmaHalf16
        var fb {.noinit.}: HippoWmmaHalf16
        wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
        wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
        acc = hippoWmmaF32_16x16x16_f16(fb, fa, acc)
        wmmaSchedBarrierDev()
      sk(0); sk(16)
      if not useKSplit:
        sk(32); sk(48)
      hippoSyncthreads()
      kCol = nxtCol
    let lrOut = warpM * 16'i32 + lane16
    if useKSplit:
      let sRed = cast[ptr UncheckedArray[cfloat]](addr sW[0])
      if warpN == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpN == 0'i32:
        let r = rowBase + lrOut
        if r < nRows:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            if lt < cnt:
              wmmaAtomicAddF32Dev(addr dst[sTok[lt] * nRows + r],
                                  (hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]) * sWt[lt])
    else:
      let r = rowBase + lrOut
      if r < nRows:
        let tBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tBase + cint(i * 2)
          if lt < cnt:
            wmmaAtomicAddF32Dev(addr dst[sTok[lt] * nRows + r], hippoWmmaGetF32(acc, i) * sWt[lt])

  proc moeDownGroupedTile32Q6KWmma64x32PipeWKernel(
    pairOut, interData, weightsData: ptr cfloat,
    wDownExps, wShDown: ptr uint8,
    grpMeta: ptr int32,
    nCols, nRows, topK: cint, dsb: int64
  ) {.hippoGlobal.} =
    ## Opt #125: 256T (4x2 warp grid, zero sRed) PipeW Q6_K WMMA 64x32 grouped MoE+Sh Down (1x weight read for 1..32 tokens).
    var sW {.hippoShared16.}: array[WmmaBm * WmmaStride64, uint16]
    var sX {.hippoShared16.}: array[32 * WmmaStride64, uint16]
    var sSIdx {.hippoShared.}: array[32, cint]
    var sTok {.hippoShared.}: array[32, cint]
    var sWt {.hippoShared.}: array[32, cfloat]
    let meta = cast[ptr UncheckedArray[int32]](grpMeta)
    let g = cint(blockIdx.y)
    if g >= meta[0]:
      return
    let mBase = 1'i32 + g * 34'i32
    let expId = meta[mBase]
    let cnt = meta[mBase + 1'i32]
    let totalSlots = topK + 1'i32
    let tid = cint(threadIdx.x)
    let wtsArr = cast[ptr UncheckedArray[cfloat]](weightsData)
    let warpId = tid shr 5'i32
    let lane = tid and 31'i32
    let rowBase = cint(blockIdx.x) * 64'i32
    let isSh = expId < 0'i32
    let w = cast[ptr UncheckedArray[uint8]](if isSh: wShDown else: wDownExps)
    let x16 = cast[ptr UncheckedArray[uint16]](interData)
    let dst = cast[ptr UncheckedArray[cfloat]](pairOut)
    let rowBytes = int64(nCols shr 8'i32) * 210'i64
    let expBase = if isSh: 0'i64 else: int64(expId) * dsb

    if cnt <= 2'i32 and (nCols and 511'i32) == 0'i32:
      # Opt #153: Zero-LDS, zero-barrier register-direct Q6_K Down fast path for cnt == 1..2.
      let ts0 = meta[mBase + 2'i32]
      let tok0 = ts0 shr 8'i32
      let si0 = tok0 * totalSlots + (ts0 and 0xFF'i32)
      let wt0 = wtsArr[si0]
      let xB0 = si0 * nCols
      let ts1 = if cnt > 1'i32: meta[mBase + 3'i32] else: ts0
      let tok1 = ts1 shr 8'i32
      let si1 = tok1 * totalSlots + (ts1 and 0xFF'i32)
      let wt1 = wtsArr[si1]
      let xB1 = si1 * nCols
      let nBlocks = nCols shr 8'i32
      let blkPar = lane shr 4'i32
      let hIdx = (lane shr 3'i32) and 1'i32
      let qLane = lane and 7'i32
      let isOff = qLane shr 2'i32
      template loadX4DnQ6(idx: cint, v0, v1, v2, v3: var cfloat) =
        when declared(hippoLoadU64):
          let u = hippoLoadU64(cast[ptr uint8](addr x16[idx]))
          v0 = hippoHalfToFloat(uint16(u and 0xFFFF'u64))
          v1 = hippoHalfToFloat(uint16((u shr 16'u64) and 0xFFFF'u64))
          v2 = hippoHalfToFloat(uint16((u shr 32'u64) and 0xFFFF'u64))
          v3 = hippoHalfToFloat(uint16(u shr 48'u64))
        else:
          v0 = hippoHalfToFloat(x16[idx])
          v1 = hippoHalfToFloat(x16[idx + 1'i32])
          v2 = hippoHalfToFloat(x16[idx + 2'i32])
          v3 = hippoHalfToFloat(x16[idx + 3'i32])
      var rStep = 0'i32
      while rStep < 8'i32:
        let row = rowBase + rStep * 8'i32 + warpId
        if row < nRows:
          let rb = expBase + int64(row) * rowBytes
          var a0 = 0.0'f32; var a1 = 0.0'f32
          var blkIdx = 0'i32
          while blkIdx < nBlocks:
            let curBlk = blkIdx + blkPar
            let bo = rb + int64(curBlk) * 210'i64
            let dV = hippoHalfToFloat(uint16(w[bo + 208'i64]) or (uint16(w[bo + 209'i64]) shl 8'u16))
            let scBase = bo + 192'i64 + int64(hIdx * 8'i32 + isOff)
            let d0 = dV * cfloat(cast[int8](w[scBase]))
            let d1 = dV * cfloat(cast[int8](w[scBase + 2'i64]))
            let d2 = dV * cfloat(cast[int8](w[scBase + 4'i64]))
            let d3 = dV * cfloat(cast[int8](w[scBase + 6'i64]))
            let ql0 = hippoLoadU32(addr w[bo + int64(hIdx * 64'i32 + qLane * 4'i32)])
            let ql1 = hippoLoadU32(addr w[bo + int64(hIdx * 64'i32 + 32'i32 + qLane * 4'i32)])
            let qh = hippoLoadU32(addr w[bo + 128'i64 + int64(hIdx * 32'i32 + qLane * 4'i32)])
            let hb0 = qh and 0xFF'u32; let hb1 = (qh shr 8'u32) and 0xFF'u32
            let hb2 = (qh shr 16'u32) and 0xFF'u32; let hb3 = qh shr 24'u32
            let xb = curBlk * 256'i32 + hIdx * 128'i32 + qLane * 4'i32
            template dotQuad(qlw: uint32, qlSh, qhSh: static uint32, scD: cfloat, xDelta: static cint) =
              block:
                let w0 = scD * cfloat(cint((((qlw and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb0 shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
                let w1 = scD * cfloat(cint(((((qlw shr 8'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb1 shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
                let w2 = scD * cfloat(cint(((((qlw shr 16'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb2 shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
                let w3 = scD * cfloat(cint((((qlw shr 24'u32) shr qlSh) and 0x0F'u32) or (((hb3 shr qhSh) and 3'u32) shl 4'u32)) - 32'i32)
                var x0, x1, x2, x3: cfloat
                loadX4DnQ6(xB0 + xb + xDelta, x0, x1, x2, x3)
                a0 = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, a0))))
                if cnt > 1'i32:
                  loadX4DnQ6(xB1 + xb + xDelta, x0, x1, x2, x3)
                  a1 = hippoFmaf(w0, x0, hippoFmaf(w1, x1, hippoFmaf(w2, x2, hippoFmaf(w3, x3, a1))))
            dotQuad(ql0, 0'u32, 0'u32, d0, 0'i32)
            dotQuad(ql1, 0'u32, 2'u32, d1, 32'i32)
            dotQuad(ql0, 4'u32, 4'u32, d2, 64'i32)
            dotQuad(ql1, 4'u32, 6'u32, d3, 96'i32)
            blkIdx = blkIdx + 2'i32
          let r0 = warpReduceSum(a0)
          if lane == 0'i32:
            wmmaAtomicAddF32Dev(addr dst[tok0 * nRows + row], r0 * wt0)
          if cnt > 1'i32:
            let r1 = warpReduceSum(a1)
            if lane == 0'i32:
              wmmaAtomicAddF32Dev(addr dst[tok1 * nRows + row], r1 * wt1)
        rStep = rStep + 1'i32
      return

    if tid < cnt:
      let ts = meta[mBase + 2'i32 + tid]
      let tok = ts shr 8'i32
      let si = tok * totalSlots + (ts and 0xFF'i32)
      sSIdx[tid] = si
      sTok[tid] = tok
      sWt[tid] = wtsArr[si]
    elif tid < 32'i32:
      sSIdx[tid] = -1'i32
      sTok[tid] = 0'i32
      sWt[tid] = 0.0'f32
    hippoSyncthreads()

    let warpM = warpId shr 1'i32
    let warpN = warpId and 1'i32
    let lane16 = lane and 15'i32
    let laneHi = lane shr 4'i32
    let lr = tid shr 2'i32
    let q4 = tid and 3'i32
    let gRow = rowBase + lr
    let okRow = gRow < nRows
    let xTok = tid shr 3'i32
    let xCol8 = (tid and 7'i32) * 8'i32
    let xSIdx = sSIdx[xTok]
    let useKSplit = cnt <= 16'i32
    var acc = hippoWmmaZeroF32()
    let kHalfOff = if useKSplit: int(warpN * 32'i32) else: 0
    let aRowBase = int(warpM * 16'i32 + lane16) * WmmaStride64 + kHalfOff
    let bRowBase = int((if useKSplit: 0'i32 else: warpN * 16'i32) + lane16) * WmmaStride64 + kHalfOff
    let oLo = int(lr) * WmmaStride64 + int(q4) * 8
    let sh0 = uint32((q4 shr 1'i32) * 8'i32)
    var bsCur = expBase + int64(gRow) * rowBytes
    var dVal = 0.0'f32
    var sc64 = 0'u64; var ql0_64 = 0'u64; var ql1_64 = 0'u64; var qh_64 = 0'u64
    template pfH(bsBase: int64, hi: cint) =
      if okRow:
        let scOff = bsBase + 192'i64 + int64(hi * 8'i32)
        let qlOff = bsBase + int64(hi * 64'i32) + int64(q4) * 8'i64
        let qhOff = bsBase + 128'i64 + int64(hi * 32'i32) + int64(q4) * 8'i64
        when declared(hippoLoadU64):
          sc64 = hippoLoadU64(addr w[scOff])
          ql0_64 = hippoLoadU64(addr w[qlOff])
          ql1_64 = hippoLoadU64(addr w[qlOff + 32'i64])
          qh_64 = hippoLoadU64(addr w[qhOff])
        else:
          sc64 = uint64(hippoLoadU32(addr w[scOff])) or (uint64(hippoLoadU32(addr w[scOff + 4'i64])) shl 32'u64)
          ql0_64 = uint64(hippoLoadU32(addr w[qlOff])) or (uint64(hippoLoadU32(addr w[qlOff + 4'i64])) shl 32'u64)
          ql1_64 = uint64(hippoLoadU32(addr w[qlOff + 32'i64])) or (uint64(hippoLoadU32(addr w[qlOff + 36'i64])) shl 32'u64)
          qh_64 = uint64(hippoLoadU32(addr w[qhOff])) or (uint64(hippoLoadU32(addr w[qhOff + 4'i64])) shl 32'u64)
    if okRow:
      dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
      pfH(bsCur, 0'i32)
    var kCol = 0'i32
    while kCol < nCols:
      let spRel = (kCol shr 6'i32) and 1'i32
      let hIdx = (kCol shr 7'i32) and 1'i32
      if okRow:
        let scSh = sh0 + uint32(spRel * 32'i32)
        let dA = dVal * cfloat(cast[int8](uint8((sc64 shr scSh) and 0xFF'u64)))
        let dB = dVal * cfloat(cast[int8](uint8((sc64 shr (scSh + 16'u32)) and 0xFF'u64)))
        let qlSh = uint32(spRel * 4'i32)
        let qhSh0 = uint32(spRel * 4'i32)
        let qhSh1 = qhSh0 + 2'u32
        template u4(qlw0, qlw1, qhw: uint32, off: static int) =
          block:
            let hb0 = qhw and 0xFF'u32; let hb1 = (qhw shr 8'u32) and 0xFF'u32
            let hb2 = (qhw shr 16'u32) and 0xFF'u32; let hb3 = qhw shr 24'u32
            cast[ptr uint64](addr sW[oLo + off])[] = wmmaPackHalf4Dev(
              dA * cfloat(cint((((qlw0 and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb0 shr qhSh0) and 3'u32) shl 4'u32)) - 32'i32),
              dA * cfloat(cint(((((qlw0 shr 8'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb1 shr qhSh0) and 3'u32) shl 4'u32)) - 32'i32),
              dA * cfloat(cint(((((qlw0 shr 16'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb2 shr qhSh0) and 3'u32) shl 4'u32)) - 32'i32),
              dA * cfloat(cint((((qlw0 shr 24'u32) shr qlSh) and 0x0F'u32) or (((hb3 shr qhSh0) and 3'u32) shl 4'u32)) - 32'i32))
            cast[ptr uint64](addr sW[oLo + 32 + off])[] = wmmaPackHalf4Dev(
              dB * cfloat(cint((((qlw1 and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb0 shr qhSh1) and 3'u32) shl 4'u32)) - 32'i32),
              dB * cfloat(cint(((((qlw1 shr 8'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb1 shr qhSh1) and 3'u32) shl 4'u32)) - 32'i32),
              dB * cfloat(cint(((((qlw1 shr 16'u32) and 0xFF'u32) shr qlSh) and 0x0F'u32) or (((hb2 shr qhSh1) and 3'u32) shl 4'u32)) - 32'i32),
              dB * cfloat(cint((((qlw1 shr 24'u32) shr qlSh) and 0x0F'u32) or (((hb3 shr qhSh1) and 3'u32) shl 4'u32)) - 32'i32))
        u4(uint32(ql0_64 and 0xFFFFFFFF'u64), uint32(ql1_64 and 0xFFFFFFFF'u64), uint32(qh_64 and 0xFFFFFFFF'u64), 0)
        u4(uint32(ql0_64 shr 32'u64), uint32(ql1_64 shr 32'u64), uint32(qh_64 shr 32'u64), 4)
      else:
        cast[ptr uint64](addr sW[oLo])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 4])[] = 0'u64
        cast[ptr uint64](addr sW[oLo + 32])[] = 0'u64; cast[ptr uint64](addr sW[oLo + 36])[] = 0'u64
      let xDst = int(xTok) * WmmaStride64 + int(xCol8)
      if xSIdx >= 0'i32:
        var xv {.noinit.}: WmmaX16Dev
        wmmaLoad16BOutDev(addr xv, addr x16[xSIdx * nCols + kCol + xCol8], 1'i32)
        wmmaStore16BToLdsDev(addr sX[xDst], addr xv)
      elif (not useKSplit) or xTok < 16'i32:
        cast[ptr uint64](addr sX[xDst])[] = 0'u64
        cast[ptr uint64](addr sX[xDst + 4])[] = 0'u64
      hippoSyncthreads()
      let nxtCol = kCol + 64'i32
      if nxtCol < nCols and spRel == 1'i32:
        if hIdx == 0'i32:
          pfH(bsCur, 1'i32)
        else:
          bsCur = bsCur + 210'i64
          if okRow:
            dVal = hippoHalfToFloat(uint16(w[bsCur + 208'i64]) or (uint16(w[bsCur + 209'i64]) shl 8'u16))
            pfH(bsCur, 0'i32)
      template sk(ko: static int) =
        var fa {.noinit.}: HippoWmmaHalf16
        var fb {.noinit.}: HippoWmmaHalf16
        wmmaLoadFrag16Vec(fa, addr sW[aRowBase + ko])
        wmmaLoadFrag16Vec(fb, addr sX[bRowBase + ko])
        acc = hippoWmmaF32_16x16x16_f16(fb, fa, acc)
        wmmaSchedBarrierDev()
      sk(0); sk(16)
      if not useKSplit:
        sk(32); sk(48)
      hippoSyncthreads()
      kCol = nxtCol
    let lrOut = warpM * 16'i32 + lane16
    if useKSplit:
      let sRed = cast[ptr UncheckedArray[cfloat]](addr sW[0])
      if warpN == 1'i32:
        for i in 0 ..< 8:
          let lt = laneHi + cint(i * 2)
          sRed[int(lrOut) * 16 + int(lt)] = hippoWmmaGetF32(acc, i)
      hippoSyncthreads()
      if warpN == 0'i32:
        let r = rowBase + lrOut
        if r < nRows:
          for i in 0 ..< 8:
            let lt = laneHi + cint(i * 2)
            if lt < cnt:
              wmmaAtomicAddF32Dev(addr dst[sTok[lt] * nRows + r],
                                  (hippoWmmaGetF32(acc, i) + sRed[int(lrOut) * 16 + int(lt)]) * sWt[lt])
    else:
      let r = rowBase + lrOut
      if r < nRows:
        let tBase = warpN * 16'i32 + laneHi
        for i in 0 ..< 8:
          let lt = tBase + cint(i * 2)
          if lt < cnt:
            wmmaAtomicAddF32Dev(addr dst[sTok[lt] * nRows + r], hippoWmmaGetF32(acc, i) * sWt[lt])

proc gpuMoeGateUpSiluGroupedTile32WmmaWithSh*(interOut, x, grpMeta: pointer,
                                              gateExps, upExps, shGate, shUp: GpuQuantMatrix,
                                              nExperts, topK, seqLen: int, stream: HippoStream,
                                              xIsFp16 = false, dGateUp: pointer = nil,
                                              dShGateUp: pointer = nil) =
  ## Launch single-pass PipeW WMMA 64x32 grouped MoE+Sh Gate+Up+SiLU (1 weight read per active/shared expert, seqLen 5..32, optional FP16 x and routed/shared LoRA deltas).
  when HasWmma16:
    let maxGroups = 1 + min(nExperts, seqLen * topK)
    let grid = newDim3(((gateExps.nRows + 63) div 64).uint32, maxGroups.uint32)
    let blk = newDim3(256'u32)
    var oPtr = interOut; var xPtr = x; var mPtr = grpMeta; var dPtr = dGateUp; var dShPtr = dShGateUp
    var gPtr = gateExps.buf.devPtr; var uPtr = upExps.buf.devPtr
    var sgPtr = shGate.buf.devPtr; var suPtr = shUp.buf.devPtr
    var nc = gateExps.nCols.cint; var nr = gateExps.nRows.cint; var tk = topK.cint
    var gsb = gateExps.sliceBytes.int64; var usb = upExps.sliceBytes.int64
    if xIsFp16:
      hippoLaunchKernel(moeGateUpSiluGroupedTile32Q4KWmma64x32PipeWF16XKernel,
                        gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
    else:
      hippoLaunchKernel(moeGateUpSiluGroupedTile32Q4KWmma64x32PipeWKernel,
                        gridDim = grid, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, xPtr, gPtr, uPtr, sgPtr, suPtr, mPtr, nc, nr, tk, gsb, usb, dPtr, dShPtr))
  else:
    discard interOut; discard x; discard grpMeta; discard gateExps; discard upExps
    discard shGate; discard shUp; discard nExperts; discard topK; discard seqLen; discard stream
    discard xIsFp16; discard dGateUp; discard dShGateUp

proc gpuMoeDownSumGroupedTile32WmmaWithSh*(dstOut, pairOut, interBuf, weights, grpMeta: pointer,
                                           downExps, shDown: GpuQuantMatrix,
                                           nExperts, topK, seqLen: int, stream: HippoStream,
                                           hcXnOut: pointer = nil, hcResHc: pointer = nil,
                                           hcInject: pointer = nil, hcNormW: pointer = nil,
                                           hcMult = 0, hcEps = 1e-6'f32,
                                           hcCombinedOut: ptr bool = nil) =
  ## Launch single-pass PipeW WMMA 64x32 grouped MoE+Sh Down (1x weight read for 1..32 tokens), accumulating directly into L2-resident FP32 dstOut via hardware unsafeAtomicAdd (zero pairOut traffic, zero moeReduce launch).
  if hcCombinedOut != nil:
    hcCombinedOut[] = false
  when HasWmma16:
    let maxGroups = 1 + min(nExperts, seqLen * topK)
    let gridDown = newDim3(((downExps.nRows + 63) div 64).uint32, maxGroups.uint32)
    let blk = newDim3(256'u32)
    hippoMemsetAsync(dstOut, 0, seqLen * downExps.nRows * sizeof(float32), stream)
    var oPtr = dstOut; var iPtr = interBuf; var wPtr = weights; var mPtr = grpMeta
    var dPtr = downExps.buf.devPtr; var sdPtr = shDown.buf.devPtr
    var nc = downExps.nCols.cint; var nr = downExps.nRows.cint; var tk = topK.cint
    var dsb = downExps.sliceBytes.int64
    if downExps.qType == GgmlTypeQ4K:
      hippoLaunchKernel(moeDownGroupedTile32Q4KWmma64x32PipeWKernel,
                        gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    else:
      hippoLaunchKernel(moeDownGroupedTile32Q6KWmma64x32PipeWKernel,
                        gridDim = gridDown, blockDim = blk, stream = stream,
                        args = hippoArgs(oPtr, iPtr, wPtr, dPtr, sdPtr, mPtr, nc, nr, tk, dsb))
    discard pairOut; discard hcXnOut; discard hcResHc; discard hcInject; discard hcNormW
    discard hcMult; discard hcEps
  else:
    discard dstOut; discard pairOut; discard interBuf; discard weights; discard grpMeta
    discard downExps; discard shDown; discard nExperts; discard topK; discard seqLen; discard stream
    discard hcXnOut; discard hcResHc; discard hcInject; discard hcNormW; discard hcMult; discard hcEps
