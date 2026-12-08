## Pure-Hippo GPU kernels for runtime LoRA delta projection (y += scale * B * (A * x)).

when not defined(cpp):
  {.error: "gpu/kernels_lora requires Nim's C++ backend. Build with `nim cpp`.".}

import
  hippo,
  ./types

const
  LoraMaxSharedRank* = 256

proc loraProjectAKernel(tmp, x, aMat: pointer, inDim, rank, seqLen: cint) {.hippoGlobal.} =
  ## Compute tmp[t, k] = dot(A[k, 0..<inDim], x[t, 0..<inDim]) with one warp per (t, k).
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
    let aRow = cast[ptr UncheckedArray[cfloat]](cast[uint](aMat) + uint(k * inD * sizeof(cfloat)))

    if (inD and 3) == 0:
      let n4 = inD shr 2
      var i = lane
      while i < n4:
        let off = i shl 2
        var x0, x1, x2, x3, a0, a1, a2, a3: cfloat
        hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
        hippoLoadF32x4(addr aRow[off], a0, a1, a2, a3)
        acc = acc + (x0 * a0 + x1 * a1 + x2 * a2 + x3 * a3)
        i = i + GpuWarpSize
    else:
      var i = lane
      while i < inD:
        acc = acc + xRow[i] * aRow[i]
        i = i + GpuWarpSize

  when HippoRuntime == "HIP":
    if k < int(rank) and t < int(seqLen):
      acc = acc + hippoShflDown(acc, 16'i32)
      acc = acc + hippoShflDown(acc, 8'i32)
      acc = acc + hippoShflDown(acc, 4'i32)
      acc = acc + hippoShflDown(acc, 2'i32)
      acc = acc + hippoShflDown(acc, 1'i32)
      if lane == 0:
        let outArr = cast[ptr UncheckedArray[cfloat]](tmp)
        outArr[t * int(rank) + k] = acc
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
      let outArr = cast[ptr UncheckedArray[cfloat]](tmp)
      outArr[t * int(rank) + k] = sWarp[tid]

proc loraProjectBAddKernel(y, tmp, bMatT: pointer, outDim, rank, seqLen: cint,
                           scale: cfloat) {.hippoGlobal.} =
  ## Compute y[t, o] += scale * dot(B_T[0..<rank, o], tmp[t, 0..<rank]) with coalesced B_T reads.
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

  let bT = cast[ptr UncheckedArray[cfloat]](bMatT)
  var acc = 0.0'f32
  if r <= LoraMaxSharedRank:
    var k = 0
    while k + 3 < r:
      acc = acc + (sTmp[k] * bT[k * outD + o] +
                   sTmp[k + 1] * bT[(k + 1) * outD + o] +
                   sTmp[k + 2] * bT[(k + 2) * outD + o] +
                   sTmp[k + 3] * bT[(k + 3) * outD + o])
      k = k + 4
    while k < r:
      acc = acc + sTmp[k] * bT[k * outD + o]
      k = k + 1
  else:
    for k in 0 ..< r:
      acc = acc + tmpRow[k] * bT[k * outD + o]

  let yArr = cast[ptr UncheckedArray[cfloat]](y)
  yArr[t * outD + o] = yArr[t * outD + o] + scale * acc

proc gpuLoraAdd*(y, tmp, x, aBuf, bTBuf: pointer,
                 inDim, outDim, rank, seqLen: int,
                 scale: float32, stream: HippoStream = nil) =
  ## Add a LoRA delta (scale * B * (A * x)) in-place to y[seqLen, outDim].
  if rank <= 0 or seqLen <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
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

  hippoLaunchKernel(loraProjectAKernel,
                    gridDim = newDim3(gridAX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, inC, rC, seqC))

  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  hippoLaunchKernel(loraProjectBAddKernel,
                    gridDim = newDim3(gridBX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(yP, tmpP, bTP, outC, rC, seqC, scC))
