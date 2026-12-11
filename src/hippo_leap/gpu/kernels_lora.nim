## Pure-Hippo GPU kernels for runtime FP16 LoRA delta projection (y += scale * B * (A * x)).
## Stores A and transposed B in FP16 (halving LoRA VRAM, H2D load time, and memory bandwidth).

when not defined(cpp):
  {.error: "gpu/kernels_lora requires Nim's C++ backend. Build with `nim cpp`.".}

import
  hippo,
  ./types

const
  LoraMaxSharedRank* = 256

proc loraProjectAF16Kernel(tmp, x, aMat: pointer, inDim, rank, seqLen: cint) {.hippoGlobal.} =
  ## Compute tmp[t, k] = dot(A_f16[k, 0..<inDim], x[t, 0..<inDim]) with one warp per (t, k).
  when HippoRuntime != "HIP":
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let t = int(blockIdx.y)

  var acc = 0.0'f32
  if k < int(rank) and t < int(seqLen):
    let inD = int(inDim)
    let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(t * inD * sizeof(cfloat)))
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aMat) + uint(k * inD * sizeof(uint16)))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)

    if (inD and 3) == 0:
      let n4 = inD shr 2
      var i = lane
      while i < n4:
        let off = i shl 2
        var x0, x1, x2, x3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
        else:
          x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
        let p01 = hippoLoadU32(addr aRowU8[off * 2])
        let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
        let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
        let a1 = hippoHalfToFloat(uint16(p01 shr 16))
        let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
        let a3 = hippoHalfToFloat(uint16(p23 shr 16))
        acc = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc))))
        i = i + GpuWarpSize
    else:
      var i = lane
      while i < inD:
        acc = hippoFmaf(xRow[i], hippoHalfToFloat(aRowU16[i]), acc)
        i = i + GpuWarpSize

  when HippoRuntime == "HIP":
    if k < int(rank) and t < int(seqLen):
      acc = warpReduceSum(acc)
      if lane == 0:
        cast[ptr UncheckedArray[cfloat]](tmp)[t * int(rank) + k] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < int(rank) and t < int(seqLen):
      cast[ptr UncheckedArray[cfloat]](tmp)[t * int(rank) + k] = sWarp[tid]

proc loraProjectBAddF16Kernel(y, tmp, bMatT: pointer, outDim, rank, seqLen: cint,
                              scale: cfloat) {.hippoGlobal.} =
  ## Compute y[t, o] += scale * dot(B_T_f16[0..<rank, o], tmp[t, 0..<rank]) with coalesced B_T reads.
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let r = int(rank)
  let outD = int(outDim)
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmp) + uint(t * r * sizeof(cfloat)))

  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let bT = cast[ptr UncheckedArray[uint16]](bMatT)
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(sTmp[k], b0, hippoFmaf(sTmp[k + 1], b1, hippoFmaf(sTmp[k + 2], b2, hippoFmaf(sTmp[k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(sTmp[k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = hippoFmaf(tmpRow[k], hippoHalfToFloat(bT[k * outD + o]), acc)

  let yArr = cast[ptr UncheckedArray[cfloat]](y)
  yArr[t * outD + o] = hippoFmaf(scale, acc, yArr[t * outD + o])

proc gpuLoraAdd*(y, tmp, x, aBuf, bTBuf: pointer,
                 inDim, outDim, rank, seqLen: int,
                 scale: float32, stream: HippoStream = nil) =
  ## Add an FP16 LoRA delta (scale * B * (A * x)) in-place to y[seqLen, outDim].
  if rank <= 0 or seqLen <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp
  var xP = x
  var aP = aBuf
  var yP = y
  var bTP = bTBuf
  var inC = cint(inDim)
  var outC = cint(outDim)
  var rC = cint(rank)
  var seqC = cint(seqLen)
  var scC = cfloat(scale)

  hippoLaunchKernel(loraProjectAF16Kernel,
                    gridDim = newDim3(gridAX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, inC, rC, seqC))
  hippoLaunchKernel(loraProjectBAddF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))

proc moeLoraProjectAF16Kernel(tmp, x, aBank, indices: pointer,
                              inDim, rank, topK, nPairs, xPerPair: cint) {.hippoGlobal.} =
  ## Compute tmp[pair, k] = dot(A_f16[e, k, 0..<inDim], x[row, 0..<inDim]) for routed expert e = indices[pair].
  when HippoRuntime != "HIP":
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let pairIdx = int(blockIdx.y)

  var acc = 0.0'f32
  if k < int(rank) and pairIdx < int(nPairs):
    let inD = int(inDim)
    let r = int(rank)
    let e = int(cast[ptr UncheckedArray[int32]](indices)[pairIdx])
    let xRowIdx = if xPerPair != 0'i32: pairIdx else: pairIdx div int(topK)
    let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(xRowIdx) * int64(inD) * int64(sizeof(cfloat))))
    let aOffBytes = (int64(e) * int64(r) + int64(k)) * int64(inD) * int64(sizeof(uint16))
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)

    if (inD and 3) == 0:
      let n4 = inD shr 2
      var i = lane
      while i < n4:
        let off = i shl 2
        var x0, x1, x2, x3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
        else:
          x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
        let p01 = hippoLoadU32(addr aRowU8[off * 2])
        let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
        let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
        let a1 = hippoHalfToFloat(uint16(p01 shr 16))
        let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
        let a3 = hippoHalfToFloat(uint16(p23 shr 16))
        acc = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc))))
        i = i + GpuWarpSize
    else:
      var i = lane
      while i < inD:
        acc = hippoFmaf(xRow[i], hippoHalfToFloat(aRowU16[i]), acc)
        i = i + GpuWarpSize

  when HippoRuntime == "HIP":
    if k < int(rank) and pairIdx < int(nPairs):
      acc = warpReduceSum(acc)
      if lane == 0:
        cast[ptr UncheckedArray[cfloat]](tmp)[pairIdx * int(rank) + k] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < int(rank) and pairIdx < int(nPairs):
      cast[ptr UncheckedArray[cfloat]](tmp)[pairIdx * int(rank) + k] = sWarp[tid]

proc moeLoraProjectBWriteF16Kernel(outDelta, tmp, bTBank, indices: pointer,
                                   outDim, rank, nPairs: cint,
                                   scale: cfloat) {.hippoGlobal.} =
  ## Write outDelta[pair, o] = scale * dot(B_T_f16[e, 0..<rank, o], tmp[pair, 0..<rank]) for routed expert e.
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let pairIdx = int(blockIdx.y)
  let r = int(rank)
  let outD = int(outDim)
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmp) + uint(int64(pairIdx) * int64(r) * int64(sizeof(cfloat))))

  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or pairIdx >= int(nPairs):
    return

  let e = int(cast[ptr UncheckedArray[int32]](indices)[pairIdx])
  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(sTmp[k], b0, hippoFmaf(sTmp[k + 1], b1, hippoFmaf(sTmp[k + 2], b2, hippoFmaf(sTmp[k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(sTmp[k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = hippoFmaf(tmpRow[k], hippoHalfToFloat(bT[k * outD + o]), acc)

  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)
  outArr[int64(pairIdx) * int64(outD) + int64(o)] = scale * acc

proc moeLoraDownBAddF16Kernel(y, tmp, bTBank, indices, weights: pointer,
                              outDim, rank, topK, seqLen: cint,
                              scale: cfloat) {.hippoGlobal.} =
  ## Accumulate y[t, o] += scale * sum_slot(w[t, slot] * dot(B_T_f16[e, 0..<rank, o], tmp[t*topK+slot, 0..<rank])).
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let outD = int(outDim)
  if o >= outD or t >= int(seqLen):
    return

  let r = int(rank)
  let tk = int(topK)
  let idxArr = cast[ptr UncheckedArray[int32]](indices)
  let wArr = cast[ptr UncheckedArray[cfloat]](weights)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  var total = 0.0'f32
  var slot = 0
  while slot < tk:
    let pairIdx = t * tk + slot
    let e = int(idxArr[pairIdx])
    let w = wArr[pairIdx]
    let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
    let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
    let tmpBase = pairIdx * r
    var acc = 0.0'f32
    var k = 0
    while k + 3 < r:
      let b0 = hippoHalfToFloat(bT[k * outD + o])
      let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
      let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
      let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
      acc = hippoFmaf(tmpArr[tmpBase + k], b0,
              hippoFmaf(tmpArr[tmpBase + k + 1], b1,
                hippoFmaf(tmpArr[tmpBase + k + 2], b2,
                  hippoFmaf(tmpArr[tmpBase + k + 3], b3, acc))))
      k = k + 4
    while k < r:
      acc = hippoFmaf(tmpArr[tmpBase + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      k = k + 1
    total = hippoFmaf(w, acc, total)
    slot = slot + 1

  let yArr = cast[ptr UncheckedArray[cfloat]](y)
  yArr[t * outD + o] = hippoFmaf(scale, total, yArr[t * outD + o])

proc gpuMoeLoraGateUpDelta*(outDelta, tmp, x, aBank, bTBank, indices: pointer,
                            inDim, outDim, rank, topK, seqLen: int,
                            scale: float32, stream: HippoStream = nil) =
  ## Compute routed-MoE Gate+Up LoRA deltas outDelta[seqLen*topK, outDim] = scale * B[e] * (A[e] * x[t]).
  if rank <= 0 or seqLen <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let nPairs = seqLen * topK
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = x; var aP = aBank; var bTP = bTBank; var idxP = indices
  var outP = outDelta
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var npC = cint(nPairs); var perPairC = 0'i32
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraProjectAF16Kernel,
                    gridDim = newDim3(gridAX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, idxP, inC, rC, tkC, npC, perPairC))
  hippoLaunchKernel(moeLoraProjectBWriteF16Kernel,
                    gridDim = newDim3(gridBX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(outP, tmpP, bTP, idxP, outC, rC, npC, scC))

proc gpuMoeLoraDownAdd*(y, tmp, interBuf, aBank, bTBank, indices, weights: pointer,
                        inDim, outDim, rank, topK, seqLen: int,
                        scale: float32, stream: HippoStream = nil) =
  ## Add weighted routed-MoE Down LoRA deltas in-place to y[seqLen, outDim].
  if rank <= 0 or seqLen <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let nPairs = seqLen * topK
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = interBuf; var aP = aBank; var bTP = bTBank
  var idxP = indices; var wP = weights; var yP = y
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var npC = cint(nPairs); var seqC = cint(seqLen); var perPairC = 1'i32
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraProjectAF16Kernel,
                    gridDim = newDim3(gridAX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, idxP, inC, rC, tkC, npC, perPairC))
  hippoLaunchKernel(moeLoraDownBAddF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(yP, tmpP, bTP, idxP, wP, outC, rC, tkC, seqC, scC))
