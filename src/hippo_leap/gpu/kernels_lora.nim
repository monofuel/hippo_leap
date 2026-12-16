## Pure-Hippo GPU kernels for runtime FP16 LoRA delta projection (y += scale * B * (A * x)).
## Stores A and transposed B in FP16 (halving LoRA VRAM, H2D load time, and memory bandwidth).

when not defined(cpp):
  {.error: "gpu/kernels_lora requires Nim's C++ backend. Build with `nim cpp`.".}

import
  hippo,
  ./[types, kernels_quant]

const
  LoraMaxSharedRank* = 256
  LoraGroupTileMax* = 64
  LoraGroupChunkM = 16
  LoraGroupSharedTmpMax = 2048
  LoraRegRankMax = 16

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

proc loraProjectDualAF16Kernel(tmpG, tmpU, x, aG, aU: pointer,
                               inDim, rankG, rankU, seqLen, xIsFp16: cint) {.hippoGlobal.} =
  ## Compute tmpG[t, k] = dot(A_g[k], x[t]) and tmpU[t, k] = dot(A_u[k], x[t]) in one launch.
  when HippoRuntime != "HIP":
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let t = int(blockIdx.y)
  let rG = int(rankG)
  let rU = int(rankU)
  let totalR = rG + rU

  var acc = 0.0'f32
  if k < totalR and t < int(seqLen):
    let inD = int(inDim)
    let isUp = k >= rG
    let kLocal = if isUp: k - rG else: k
    let aBase = if isUp: aU else: aG
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBase) + uint(int64(kLocal) * int64(inD) * int64(sizeof(uint16))))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)

    if xIsFp16 != 0'i32:
      let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(t) * int64(inD) * int64(sizeof(uint16))))
      let xRowU16 = cast[ptr UncheckedArray[uint16]](xRowU8)
      if (inD and 3) == 0:
        let n4 = inD shr 2
        var i = lane
        while i < n4:
          let off = i shl 2
          let xp01 = hippoLoadU32(addr xRowU8[off * 2])
          let xp23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
          let x0 = hippoHalfToFloat(uint16(xp01 and 0xFFFF'u32))
          let x1 = hippoHalfToFloat(uint16(xp01 shr 16))
          let x2 = hippoHalfToFloat(uint16(xp23 and 0xFFFF'u32))
          let x3 = hippoHalfToFloat(uint16(xp23 shr 16))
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
          acc = hippoFmaf(hippoHalfToFloat(xRowU16[i]), hippoHalfToFloat(aRowU16[i]), acc)
          i = i + GpuWarpSize
    else:
      let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(t) * int64(inD) * int64(sizeof(cfloat))))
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
    if k < totalR and t < int(seqLen):
      acc = warpReduceSum(acc)
      if lane == 0:
        if k < rG:
          cast[ptr UncheckedArray[cfloat]](tmpG)[t * rG + k] = acc
        else:
          cast[ptr UncheckedArray[cfloat]](tmpU)[t * rU + (k - rG)] = acc
  else:
    sWarp[tid] = acc
    hippoSyncthreads()
    var stride = GpuWarpSize shr 1
    while stride > 0:
      if lane < stride:
        sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1
    if lane == 0 and k < totalR and t < int(seqLen):
      if k < rG:
        cast[ptr UncheckedArray[cfloat]](tmpG)[t * rG + k] = sWarp[tid]
      else:
        cast[ptr UncheckedArray[cfloat]](tmpU)[t * rU + (k - rG)] = sWarp[tid]

proc loraProjectDualBWriteF16Kernel(outGateUp, tmpG, tmpU, bTG, bTU: pointer,
                                    outDim, rankG, rankU, seqLen: cint,
                                    scaleG, scaleU: cfloat) {.hippoGlobal.} =
  ## Write outGateUp[t, 0..<outDim] (z=0) and outGateUp[t, outDim..<2*outDim] (z=1) from shared-expert LoRA.
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let isUp = int(blockIdx.z) != 0
  let outD = int(outDim)
  let r = if isUp: int(rankU) else: int(rankG)
  let sc = if isUp: scaleU else: scaleG
  let dstOff = t * (2 * outD) + (if isUp: outD else: 0) + o

  if r <= 0:
    if o < outD and t < int(seqLen):
      cast[ptr UncheckedArray[cfloat]](outGateUp)[dstOff] = 0.0'f32
    return

  let tmpBase = if isUp: tmpU else: tmpG
  let bMatT = if isUp: bTU else: bTG
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmpBase) + uint(int64(t) * int64(r) * int64(sizeof(cfloat))))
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
  cast[ptr UncheckedArray[cfloat]](outGateUp)[dstOff] = sc * acc

proc gpuLoraWriteGateUpPair*(outGateUp, tmp, x, aG, bTG, aU, bTU: pointer,
                             inDim, outDim, rankG, rankU, seqLen: int,
                             scaleG, scaleU: float32,
                             xIsFp16 = false, stream: HippoStream = nil) =
  ## Compute shared-expert gate+up LoRA deltas into outGateUp[seqLen, 2 * outDim] in 2 launches.
  let effRG = if rankG > 0 and scaleG != 0.0'f32 and aG != nil and bTG != nil: rankG else: 0
  let effRU = if rankU > 0 and scaleU != 0.0'f32 and aU != nil and bTU != nil: rankU else: 0
  if (effRG + effRU) <= 0 or seqLen <= 0:
    return
  let totalR = effRG + effRU
  let gridAX = uint32((totalR + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpGP = tmp
  var tmpUP = cast[pointer](cast[uint](tmp) + uint(seqLen * effRG * sizeof(float32)))
  var xP = x
  var aGP = aG; var aUP = aU
  var bTGP = bTG; var bTUP = bTU
  var outP = outGateUp
  var inC = cint(inDim); var outC = cint(outDim)
  var rGC = cint(effRG); var rUC = cint(effRU)
  var seqC = cint(seqLen)
  var xF16C = cint(if xIsFp16: 1 else: 0)
  var scGC = cfloat(scaleG); var scUC = cfloat(scaleU)

  hippoLaunchKernel(loraProjectDualAF16Kernel,
                    gridDim = newDim3(gridAX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpGP, tmpUP, xP, aGP, aUP, inC, rGC, rUC, seqC, xF16C))
  hippoLaunchKernel(loraProjectDualBWriteF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32, 2'u32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(outP, tmpGP, tmpUP, bTGP, bTUP, outC, rGC, rUC, seqC, scGC, scUC))

proc loraProjectASlotF16Kernel(tmp, inter, aMat: pointer,
                               inDim, rank, slotIdx, slotStride, seqLen, interIsFp16: cint) {.hippoGlobal.} =
  ## Compute tmp[t, k] = dot(A_f16[k, 0..<inDim], inter[(t * slotStride + slotIdx) * inDim]).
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
    let xRowIdx = int64(t) * int64(slotStride) + int64(slotIdx)
    let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aMat) + uint(int64(k) * int64(inD) * int64(sizeof(uint16))))
    let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)

    if interIsFp16 != 0'i32:
      let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](inter) + uint(xRowIdx * int64(inD) * int64(sizeof(uint16))))
      let xRowU16 = cast[ptr UncheckedArray[uint16]](xRowU8)
      if (inD and 3) == 0:
        let n4 = inD shr 2
        var i = lane
        while i < n4:
          let off = i shl 2
          let xp01 = hippoLoadU32(addr xRowU8[off * 2])
          let xp23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
          let x0 = hippoHalfToFloat(uint16(xp01 and 0xFFFF'u32))
          let x1 = hippoHalfToFloat(uint16(xp01 shr 16))
          let x2 = hippoHalfToFloat(uint16(xp23 and 0xFFFF'u32))
          let x3 = hippoHalfToFloat(uint16(xp23 shr 16))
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
          acc = hippoFmaf(hippoHalfToFloat(xRowU16[i]), hippoHalfToFloat(aRowU16[i]), acc)
          i = i + GpuWarpSize
    else:
      let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](inter) + uint(xRowIdx * int64(inD) * int64(sizeof(cfloat))))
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

proc loraProjectBAddWeightedF16Kernel(y, tmp, bMatT, weights: pointer,
                                      outDim, rank, slotIdx, weightStride, seqLen: cint,
                                      scale: cfloat) {.hippoGlobal.} =
  ## Compute y[t, o] += (scale * weights[t * weightStride + slotIdx]) * dot(B_T[0..<rank, o], tmp[t, 0..<rank]).
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let r = int(rank)
  let outD = int(outDim)
  let tmpRow = cast[ptr UncheckedArray[cfloat]](cast[uint](tmp) + uint(int64(t) * int64(r) * int64(sizeof(cfloat))))

  if r <= LoraMaxSharedRank:
    var idx = tid
    while idx < r:
      sTmp[idx] = tmpRow[idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let w = cast[ptr UncheckedArray[cfloat]](weights)[t * int(weightStride) + int(slotIdx)]
  let effScale = scale * w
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
  yArr[t * outD + o] = hippoFmaf(effScale, acc, yArr[t * outD + o])

proc gpuLoraAddWeightedSlot*(y, tmp, inter, aBuf, bTBuf, weights: pointer,
                             inDim, outDim, rank, slotIdx, slotStride, weightStride, seqLen: int,
                             scale: float32, interIsFp16 = false, stream: HippoStream = nil) =
  ## Add a scalar-weighted FP16 LoRA delta reading inter from a strided expert slot (e.g. shared expert slot topK).
  if rank <= 0 or seqLen <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var interP = inter; var aP = aBuf
  var yP = y; var bTP = bTBuf; var wP = weights
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var slotC = cint(slotIdx); var sStrideC = cint(slotStride); var wStrideC = cint(weightStride)
  var seqC = cint(seqLen); var f16C = cint(if interIsFp16: 1 else: 0)
  var scC = cfloat(scale)

  hippoLaunchKernel(loraProjectASlotF16Kernel,
                    gridDim = newDim3(gridAX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, interP, aP, inC, rC, slotC, sStrideC, seqC, f16C))
  hippoLaunchKernel(loraProjectBAddWeightedF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(yP, tmpP, bTP, wP, outC, rC, slotC, wStrideC, seqC, scC))

proc moeLoraProjectAF16Kernel(tmp, x, aBank, indices: pointer,
                              inDim, rank, topK, nPairs, xPerPair, xSlotStride: cint) {.hippoGlobal.} =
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
    let tk = int(topK)
    let e = int(cast[ptr UncheckedArray[int32]](indices)[pairIdx])
    let xRowIdx = if xPerPair != 0'i32:
      (pairIdx div tk) * int(xSlotStride) + (pairIdx mod tk)
    else:
      pairIdx div tk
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
                              outDim, rank, topK, weightStride, seqLen: cint,
                              scale: cfloat) {.hippoGlobal.} =
  ## Accumulate y[t, o] += scale * sum_slot(w[t, slot] * dot(B_T_f16[e, 0..<rank, o], tmp[t*topK+slot, 0..<rank])).
  var sTmp {.hippoShared.}: array[LoraMaxSharedRank, cfloat]
  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let t = int(blockIdx.y)
  let outD = int(outDim)
  let r = int(rank)
  let tk = int(topK)
  let wStride = int(weightStride)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let tokTmpCount = tk * r
  let useShared = tokTmpCount <= LoraMaxSharedRank
  if useShared and t < int(seqLen):
    let tokTmpBase = t * tokTmpCount
    var idx = tid
    while idx < tokTmpCount:
      sTmp[idx] = tmpArr[tokTmpBase + idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD or t >= int(seqLen):
    return

  let idxArr = cast[ptr UncheckedArray[int32]](indices)
  let wArr = cast[ptr UncheckedArray[cfloat]](weights)
  var total = 0.0'f32
  var slot = 0
  while slot < tk:
    let pairIdx = t * tk + slot
    let e = int(idxArr[pairIdx])
    let w = wArr[t * wStride + slot]
    let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
    let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
    var acc = 0.0'f32
    var k = 0
    if useShared:
      let sBase = slot * r
      while k + 3 < r:
        let b0 = hippoHalfToFloat(bT[k * outD + o])
        let b1 = hippoHalfToFloat(bT[(k + 1) * outD + o])
        let b2 = hippoHalfToFloat(bT[(k + 2) * outD + o])
        let b3 = hippoHalfToFloat(bT[(k + 3) * outD + o])
        acc = hippoFmaf(sTmp[sBase + k], b0,
                hippoFmaf(sTmp[sBase + k + 1], b1,
                  hippoFmaf(sTmp[sBase + k + 2], b2,
                    hippoFmaf(sTmp[sBase + k + 3], b3, acc))))
        k = k + 4
      while k < r:
        acc = hippoFmaf(sTmp[sBase + k], hippoHalfToFloat(bT[k * outD + o]), acc)
        k = k + 1
    else:
      let tmpBase = pairIdx * r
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
  var tkC = cint(topK); var npC = cint(nPairs); var perPairC = 0'i32; var xStrideC = cint(topK)
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraProjectAF16Kernel,
                    gridDim = newDim3(gridAX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, idxP, inC, rC, tkC, npC, perPairC, xStrideC))
  hippoLaunchKernel(moeLoraProjectBWriteF16Kernel,
                    gridDim = newDim3(gridBX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(outP, tmpP, bTP, idxP, outC, rC, npC, scC))

proc gpuMoeLoraDownAdd*(y, tmp, interBuf, aBank, bTBank, indices, weights: pointer,
                        inDim, outDim, rank, topK, seqLen: int,
                        scale: float32, stream: HippoStream = nil,
                        interSlotStride = 0, weightStride = 0) =
  ## Add weighted routed-MoE Down LoRA deltas in-place to y[seqLen, outDim].
  if rank <= 0 or seqLen <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let effInterStride = if interSlotStride > 0: interSlotStride else: topK
  let effWeightStride = if weightStride > 0: weightStride else: topK
  let nPairs = seqLen * topK
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = interBuf; var aP = aBank; var bTP = bTBank
  var idxP = indices; var wP = weights; var yP = y
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var npC = cint(nPairs); var seqC = cint(seqLen); var perPairC = 1'i32
  var xStrideC = cint(effInterStride); var wStrideC = cint(effWeightStride)
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraProjectAF16Kernel,
                    gridDim = newDim3(gridAX, nPairs.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, idxP, inC, rC, tkC, npC, perPairC, xStrideC))
  hippoLaunchKernel(moeLoraDownBAddF16Kernel,
                    gridDim = newDim3(gridBX, seqLen.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(yP, tmpP, bTP, idxP, wP, outC, rC, tkC, wStrideC, seqC, scC))

template loraAtomicAddF32(p: ptr cfloat, v: cfloat) =
  when HippoRuntime == "HIP" and declared(wmmaAtomicAddF32Dev):
    wmmaAtomicAddF32Dev(p, v)
  else:
    discard hippoAtomicAdd(p, float32(v))

proc moeLoraGroupedTilesProjectAF16Kernel(tmp, x, aBank, countsData, offsetsData, tilesData, pairsData: pointer,
                                          inDim, rank, tileBn, xIsFp16, xInCsrOrder: cint) {.hippoGlobal.} =
  ## Grouped-by-expert CSR tile A-projection: loads A[e, k] once per <=16 tokens in a tile and writes tmp[pos, k].
  var sTok {.hippoShared.}: array[LoraGroupTileMax, cint]
  when HippoRuntime != "HIP":
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let r = int(rank)
  let inD = int(inDim)

  if xInCsrOrder == 0'i32:
    if tid < pLen:
      let p = cast[ptr UncheckedArray[int32]](pairsData)[baseOff + pStart + tid]
      sTok[tid] = cint(p shr 8'i32)
    hippoSyncthreads()

  let validK = k < r
  let aOffBytes = (int64(e) * int64(r) + int64(if validK: k else: 0)) * int64(inD) * int64(sizeof(uint16))
  let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
  let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)

  var ltBase = 0
  while ltBase < pLen:
    let mLen = min(LoraGroupChunkM, pLen - ltBase)
    var acc {.noinit.}: array[LoraGroupChunkM, cfloat]
    for m in 0 ..< LoraGroupChunkM:
      acc[m] = 0.0'f32

    if validK:
      if (inD and 3) == 0:
        let n4 = inD shr 2
        var i = lane
        while i < n4:
          let off = i shl 2
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          if xIsFp16 != 0'i32:
            when HippoRuntime == "HIP" and declared(wmmaFdot2Dev):
              for m in 0 ..< mLen:
                let rowIdx = if xInCsrOrder != 0'i32: baseOff + pStart + ltBase + m else: int(sTok[ltBase + m])
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x01 = hippoLoadU32(addr xRowU8[off * 2])
                let x23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
                acc[m] = wmmaFdot2Dev(p01, x01, wmmaFdot2Dev(p23, x23, acc[m]))
            else:
              let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let a1 = hippoHalfToFloat(uint16(p01 shr 16))
              let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let a3 = hippoHalfToFloat(uint16(p23 shr 16))
              for m in 0 ..< mLen:
                let rowIdx = if xInCsrOrder != 0'i32: baseOff + pStart + ltBase + m else: int(sTok[ltBase + m])
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x01 = hippoLoadU32(addr xRowU8[off * 2])
                let x23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
                let x0 = hippoHalfToFloat(uint16(x01 and 0xFFFF'u32))
                let x1 = hippoHalfToFloat(uint16(x01 shr 16))
                let x2 = hippoHalfToFloat(uint16(x23 and 0xFFFF'u32))
                let x3 = hippoHalfToFloat(uint16(x23 shr 16))
                acc[m] = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc[m]))))
          else:
            let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let a1 = hippoHalfToFloat(uint16(p01 shr 16))
            let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let a3 = hippoHalfToFloat(uint16(p23 shr 16))
            for m in 0 ..< mLen:
              let rowIdx = if xInCsrOrder != 0'i32: baseOff + pStart + ltBase + m else: int(sTok[ltBase + m])
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              acc[m] = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc[m]))))
          i = i + GpuWarpSize
      else:
        var i = lane
        while i < inD:
          let av = hippoHalfToFloat(aRowU16[i])
          for m in 0 ..< mLen:
            let rowIdx = if xInCsrOrder != 0'i32: baseOff + pStart + ltBase + m else: int(sTok[ltBase + m])
            let xv = if xIsFp16 != 0'i32:
              hippoHalfToFloat(cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))[i])
            else:
              cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))[i]
            acc[m] = hippoFmaf(xv, av, acc[m])
          i = i + GpuWarpSize

    when HippoRuntime == "HIP":
      if validK:
        for m in 0 ..< mLen:
          let s = warpReduceSum(acc[m])
          if lane == 0:
            tmpArr[(baseOff + pStart + ltBase + m) * r + k] = s
    else:
      for m in 0 ..< mLen:
        sWarp[tid] = acc[m]
        hippoSyncthreads()
        var stride = GpuWarpSize shr 1
        while stride > 0:
          if lane < stride:
            sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
          hippoSyncthreads()
          stride = stride shr 1
        if lane == 0 and validK:
          tmpArr[(baseOff + pStart + ltBase + m) * r + k] = sWarp[tid]
        hippoSyncthreads()

    ltBase = ltBase + LoraGroupChunkM

proc moeLoraGroupedTilesProjectBWriteF16Kernel(outDelta, tmp, bTBank, countsData, offsetsData, tilesData: pointer,
                                               outDim, rank, tileBn: cint, scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert CSR tile B-projection: reads B_T[e, 0..<r, o] once per tile and writes outDelta[pos, o].
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tmpBase = (baseOff + pStart) * r
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let useShared = pLen * r <= LoraGroupSharedTmpMax
  if useShared:
    let totalElems = pLen * r
    var idx = tid
    while idx < totalElems:
      sTmp[idx] = tmpArr[tmpBase + idx]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      outArr[int64(baseOff + pStart + lt) * int64(outD) + int64(o)] = scale * acc
  else:
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      outArr[int64(baseOff + pStart + lt) * int64(outD) + int64(o)] = scale * acc

proc moeLoraGroupedTilesDownBAddF16Kernel(dstOut, tmp, bTBank, countsData, offsetsData, tilesData, pairsData, weightsData: pointer,
                                          outDim, rank, topK, tileBn: cint, scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert CSR tile Down B-projection: loads B_T[e, 0..<r, o] once per tile and atomic-adds weighted deltas into FP32 dstOut.
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]
  var sTok {.hippoShared.}: array[LoraGroupTileMax, cint]
  var sW {.hippoShared.}: array[LoraGroupTileMax, cfloat]

  let tp = cast[ptr UncheckedArray[int32]](tilesData)[blockIdx.y]
  if tp < 0'i32:
    return
  let e = int(tp shr 16'i32)
  let pStart = int(tp and 0xFFFF'i32)
  let cnt = int(cast[ptr UncheckedArray[int32]](countsData)[e])
  let pLen = min(int(tileBn), cnt - pStart)
  if pLen <= 0:
    return
  let baseOff = int(cast[ptr UncheckedArray[int32]](offsetsData)[e])

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let tmpBase = (baseOff + pStart) * r
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let pairsArr = cast[ptr UncheckedArray[int32]](pairsData)
  let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)
  let useShared = pLen * r <= LoraGroupSharedTmpMax

  if tid < pLen:
    let p = pairsArr[baseOff + pStart + tid]
    let tok = int(p shr 8'i32)
    let slot = int(p and 0xFF'i32)
    sTok[tid] = cint(tok)
    sW[tid] = scale * wArr[tok * tk + slot]
  if useShared:
    let totalElems = pLen * r
    var idx = tid
    while idx < totalElems:
      sTmp[idx] = tmpArr[tmpBase + idx]
      idx = idx + GpuBlockSize
  hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      let val = sW[lt] * acc
      loraAtomicAddF32(addr dstArr[int64(sTok[lt]) * int64(outD) + int64(o)], val)
  else:
    for lt in 0 ..< pLen:
      var acc = 0.0'f32
      let tOff = if useShared: lt * r else: tmpBase + lt * r
      if useShared:
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      let val = sW[lt] * acc
      loraAtomicAddF32(addr dstArr[int64(sTok[lt]) * int64(outD) + int64(o)], val)

proc gpuMoeLoraGateUpDeltaGroupedTiles*(outDelta, tmp, x, aBank, bTBank,
                                        counts, offsets, tiles, pairs: pointer,
                                        inDim, outDim, rank, tileBn, maxTiles: int,
                                        scale: float32, xIsFp16 = false,
                                        stream: HippoStream = nil) =
  ## Compute CSR-ordered routed-MoE Gate+Up LoRA deltas outDelta[pos, outDim] using expert-grouped tiles.
  if rank <= 0 or maxTiles <= 0 or tileBn <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = x; var aP = aBank; var bTP = bTBank
  var cP = counts; var oP = offsets; var tP = tiles; var pP = pairs; var outP = outDelta
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var bnC = cint(tileBn); var f16C = cint(if xIsFp16: 1 else: 0); var csrC = 0'i32
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraGroupedTilesProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC))
  hippoLaunchKernel(moeLoraGroupedTilesProjectBWriteF16Kernel,
                    gridDim = newDim3(gridBX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(outP, tmpP, bTP, cP, oP, tP, outC, rC, bnC, scC))

proc gpuMoeLoraDownAddGroupedTiles*(dstOut, tmp, interBuf, aBank, bTBank,
                                    counts, offsets, tiles, pairs, weights: pointer,
                                    inDim, outDim, rank, topK, tileBn, maxTiles: int,
                                    scale: float32, interIsFp16 = true,
                                    stream: HippoStream = nil) =
  ## Add weighted routed-MoE Down LoRA deltas into FP32 dstOut[seqLen, outDim] using CSR-ordered expert tiles.
  if rank <= 0 or maxTiles <= 0 or tileBn <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = interBuf; var aP = aBank; var bTP = bTBank
  var cP = counts; var oP = offsets; var tP = tiles; var pP = pairs
  var wP = weights; var dstP = dstOut
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var bnC = cint(tileBn)
  var f16C = cint(if interIsFp16: 1 else: 0); var csrC = 1'i32
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraGroupedTilesProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, cP, oP, tP, pP, inC, rC, bnC, f16C, csrC))
  hippoLaunchKernel(moeLoraGroupedTilesDownBAddF16Kernel,
                    gridDim = newDim3(gridBX, maxTiles.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(dstP, tmpP, bTP, cP, oP, tP, pP, wP, outC, rC, tkC, bnC, scC))

proc moeLoraGroupedMetaProjectAF16Kernel(tmp, x, aBank, grpMeta: pointer,
                                         inDim, rank, topK, metaStride, xIsFp16, xSlotStride: cint) {.hippoGlobal.} =
  ## Grouped-by-expert grpMeta (Tile4 stride=6 / Tile32 stride=34) A-projection; writes tmp[tok*topK+slot, k].
  var sRow {.hippoShared.}: array[32, cint]
  var sPair {.hippoShared.}: array[32, cint]
  when HippoRuntime != "HIP":
    var sWarp {.hippoShared.}: array[GpuBlockSize, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0:
    return

  let tid = int(threadIdx.x)
  let warpId = tid div GpuWarpSize
  let lane = tid mod GpuWarpSize
  let k = int(blockIdx.x) * GpuWarpsPerBlock + warpId
  let r = int(rank)
  let inD = int(inDim)
  let tk = int(topK)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sPair[tid] = cint(tok * tk + slot)
    if xSlotStride > 0'i32:
      sRow[tid] = cint(tok * int(xSlotStride) + slot)
    else:
      sRow[tid] = cint(tok)
  hippoSyncthreads()

  let validK = k < r
  let aOffBytes = (int64(e) * int64(r) + int64(if validK: k else: 0)) * int64(inD) * int64(sizeof(uint16))
  let aRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](aBank) + uint(aOffBytes))
  let aRowU16 = cast[ptr UncheckedArray[uint16]](aRowU8)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)

  var ltBase = 0
  while ltBase < cnt:
    let mLen = min(LoraGroupChunkM, cnt - ltBase)
    var acc {.noinit.}: array[LoraGroupChunkM, cfloat]
    for m in 0 ..< LoraGroupChunkM:
      acc[m] = 0.0'f32

    if validK:
      if (inD and 3) == 0:
        let n4 = inD shr 2
        var i = lane
        while i < n4:
          let off = i shl 2
          let p01 = hippoLoadU32(addr aRowU8[off * 2])
          let p23 = hippoLoadU32(addr aRowU8[off * 2 + 4])
          if xIsFp16 != 0'i32:
            when HippoRuntime == "HIP" and declared(wmmaFdot2Dev):
              for m in 0 ..< mLen:
                let rowIdx = int(sRow[ltBase + m])
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x01 = hippoLoadU32(addr xRowU8[off * 2])
                let x23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
                acc[m] = wmmaFdot2Dev(p01, x01, wmmaFdot2Dev(p23, x23, acc[m]))
            else:
              let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
              let a1 = hippoHalfToFloat(uint16(p01 shr 16))
              let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
              let a3 = hippoHalfToFloat(uint16(p23 shr 16))
              for m in 0 ..< mLen:
                let rowIdx = int(sRow[ltBase + m])
                let xRowU8 = cast[ptr UncheckedArray[uint8]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))
                let x01 = hippoLoadU32(addr xRowU8[off * 2])
                let x23 = hippoLoadU32(addr xRowU8[off * 2 + 4])
                let x0 = hippoHalfToFloat(uint16(x01 and 0xFFFF'u32))
                let x1 = hippoHalfToFloat(uint16(x01 shr 16))
                let x2 = hippoHalfToFloat(uint16(x23 and 0xFFFF'u32))
                let x3 = hippoHalfToFloat(uint16(x23 shr 16))
                acc[m] = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc[m]))))
          else:
            let a0 = hippoHalfToFloat(uint16(p01 and 0xFFFF'u32))
            let a1 = hippoHalfToFloat(uint16(p01 shr 16))
            let a2 = hippoHalfToFloat(uint16(p23 and 0xFFFF'u32))
            let a3 = hippoHalfToFloat(uint16(p23 shr 16))
            for m in 0 ..< mLen:
              let rowIdx = int(sRow[ltBase + m])
              let xRow = cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))
              var x0, x1, x2, x3: cfloat
              when declared(hippoLoadF32x4):
                hippoLoadF32x4(addr xRow[off], x0, x1, x2, x3)
              else:
                x0 = xRow[off]; x1 = xRow[off + 1]; x2 = xRow[off + 2]; x3 = xRow[off + 3]
              acc[m] = hippoFmaf(x0, a0, hippoFmaf(x1, a1, hippoFmaf(x2, a2, hippoFmaf(x3, a3, acc[m]))))
          i = i + GpuWarpSize
      else:
        var i = lane
        while i < inD:
          let av = hippoHalfToFloat(aRowU16[i])
          for m in 0 ..< mLen:
            let rowIdx = int(sRow[ltBase + m])
            let xv = if xIsFp16 != 0'i32:
              hippoHalfToFloat(cast[ptr UncheckedArray[uint16]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(uint16))))[i])
            else:
              cast[ptr UncheckedArray[cfloat]](cast[uint](x) + uint(int64(rowIdx) * int64(inD) * int64(sizeof(cfloat))))[i]
            acc[m] = hippoFmaf(xv, av, acc[m])
          i = i + GpuWarpSize

    when HippoRuntime == "HIP":
      if validK:
        for m in 0 ..< mLen:
          let s = warpReduceSum(acc[m])
          if lane == 0:
            tmpArr[int(sPair[ltBase + m]) * r + k] = s
    else:
      for m in 0 ..< mLen:
        sWarp[tid] = acc[m]
        hippoSyncthreads()
        var stride = GpuWarpSize shr 1
        while stride > 0:
          if lane < stride:
            sWarp[tid] = sWarp[tid] + sWarp[tid + stride]
          hippoSyncthreads()
          stride = stride shr 1
        if lane == 0 and validK:
          tmpArr[int(sPair[ltBase + m]) * r + k] = sWarp[tid]
        hippoSyncthreads()

    ltBase = ltBase + LoraGroupChunkM

proc moeLoraGroupedMetaProjectBWriteF16Kernel(outDelta, tmp, bTBank, grpMeta: pointer,
                                              outDim, rank, topK, metaStride: cint,
                                              scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert grpMeta Gate+Up B-projection: writes outDelta[tok*topK+slot, o].
  var sPair {.hippoShared.}: array[32, cint]
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0:
    return

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    sPair[tid] = cint(int(ts shr 8'i32) * tk + int(ts and 0xFF'i32))
  hippoSyncthreads()

  let useShared = cnt * r <= LoraGroupSharedTmpMax
  if useShared:
    let totalElems = cnt * r
    var idx = tid
    while idx < totalElems:
      let lt = idx div r
      let kk = idx - lt * r
      sTmp[idx] = tmpArr[int(sPair[lt]) * r + kk]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let outArr = cast[ptr UncheckedArray[cfloat]](outDelta)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< cnt:
      var acc = 0.0'f32
      if useShared:
        let tOff = lt * r
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        let tOff = int(sPair[lt]) * r
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      outArr[int64(sPair[lt]) * int64(outD) + int64(o)] = scale * acc
  else:
    for lt in 0 ..< cnt:
      var acc = 0.0'f32
      if useShared:
        let tOff = lt * r
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        let tOff = int(sPair[lt]) * r
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      outArr[int64(sPair[lt]) * int64(outD) + int64(o)] = scale * acc

proc moeLoraGroupedMetaDownBAddF16Kernel(dstOut, tmp, bTBank, grpMeta, weightsData: pointer,
                                         outDim, rank, topK, weightStride, metaStride: cint,
                                         scale: cfloat) {.hippoGlobal.} =
  ## Grouped-by-expert grpMeta Down B-projection: loads B_T[e, 0..<r, o] once per group and atomic-adds into FP32 dstOut.
  var sTok {.hippoShared.}: array[32, cint]
  var sPair {.hippoShared.}: array[32, cint]
  var sW {.hippoShared.}: array[32, cfloat]
  var sTmp {.hippoShared.}: array[LoraGroupSharedTmpMax, cfloat]

  let meta = cast[ptr UncheckedArray[int32]](grpMeta)
  let g = cint(blockIdx.y)
  if g >= meta[0]:
    return
  let mBase = 1'i32 + g * metaStride
  let e = int(meta[mBase])
  if e < 0:
    return
  let cnt = int(meta[mBase + 1'i32])
  if cnt <= 0:
    return

  let tid = int(threadIdx.x)
  let o = int(blockIdx.x) * GpuBlockSize + tid
  let r = int(rank)
  let outD = int(outDim)
  let tk = int(topK)
  let ws = int(weightStride)
  let tmpArr = cast[ptr UncheckedArray[cfloat]](tmp)
  let wArr = cast[ptr UncheckedArray[cfloat]](weightsData)

  if tid < cnt:
    let ts = meta[mBase + 2'i32 + cint(tid)]
    let tok = int(ts shr 8'i32)
    let slot = int(ts and 0xFF'i32)
    sTok[tid] = cint(tok)
    sPair[tid] = cint(tok * tk + slot)
    sW[tid] = scale * wArr[tok * ws + slot]
  hippoSyncthreads()

  let useShared = cnt * r <= LoraGroupSharedTmpMax
  if useShared:
    let totalElems = cnt * r
    var idx = tid
    while idx < totalElems:
      let lt = idx div r
      let kk = idx - lt * r
      sTmp[idx] = tmpArr[int(sPair[lt]) * r + kk]
      idx = idx + GpuBlockSize
    hippoSyncthreads()

  if o >= outD:
    return

  let bOffBytes = int64(e) * int64(r) * int64(outD) * int64(sizeof(uint16))
  let bT = cast[ptr UncheckedArray[uint16]](cast[uint](bTBank) + uint(bOffBytes))
  let dstArr = cast[ptr UncheckedArray[cfloat]](dstOut)

  if r <= LoraRegRankMax:
    var bReg {.noinit.}: array[LoraRegRankMax, cfloat]
    for k in 0 ..< r:
      bReg[k] = hippoHalfToFloat(bT[k * outD + o])
    for lt in 0 ..< cnt:
      var acc = 0.0'f32
      if useShared:
        let tOff = lt * r
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], bReg[k], acc)
      else:
        let tOff = int(sPair[lt]) * r
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], bReg[k], acc)
      let val = sW[lt] * acc
      loraAtomicAddF32(addr dstArr[int64(sTok[lt]) * int64(outD) + int64(o)], val)
  else:
    for lt in 0 ..< cnt:
      var acc = 0.0'f32
      if useShared:
        let tOff = lt * r
        for k in 0 ..< r:
          acc = hippoFmaf(sTmp[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      else:
        let tOff = int(sPair[lt]) * r
        for k in 0 ..< r:
          acc = hippoFmaf(tmpArr[tOff + k], hippoHalfToFloat(bT[k * outD + o]), acc)
      let val = sW[lt] * acc
      loraAtomicAddF32(addr dstArr[int64(sTok[lt]) * int64(outD) + int64(o)], val)

proc gpuMoeLoraGateUpDeltaGroupedMeta*(outDelta, tmp, x, aBank, bTBank, grpMeta: pointer,
                                       inDim, outDim, rank, topK, metaStride, maxGroups: int,
                                       scale: float32, xIsFp16 = false,
                                       stream: HippoStream = nil) =
  ## Compute routed-MoE Gate+Up LoRA deltas outDelta[tok*topK+slot, outDim] using grpMeta expert groups.
  if rank <= 0 or maxGroups <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = x; var aP = aBank; var bTP = bTBank
  var mP = grpMeta; var outP = outDelta
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var msC = cint(metaStride)
  var f16C = cint(if xIsFp16: 1 else: 0); var xssC = 0'i32
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraGroupedMetaProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxGroups.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, mP, inC, rC, tkC, msC, f16C, xssC))
  hippoLaunchKernel(moeLoraGroupedMetaProjectBWriteF16Kernel,
                    gridDim = newDim3(gridBX, maxGroups.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(outP, tmpP, bTP, mP, outC, rC, tkC, msC, scC))

proc gpuMoeLoraDownAddGroupedMeta*(dstOut, tmp, interBuf, aBank, bTBank, grpMeta, weights: pointer,
                                   inDim, outDim, rank, topK, weightStride, interSlotStride,
                                   metaStride, maxGroups: int,
                                   scale: float32, interIsFp16 = true,
                                   stream: HippoStream = nil) =
  ## Add weighted routed-MoE Down LoRA deltas into FP32 dstOut[seqLen, outDim] using grpMeta expert groups.
  if rank <= 0 or maxGroups <= 0 or topK <= 0 or scale == 0.0'f32:
    return
  let gridAX = uint32((rank + GpuWarpsPerBlock - 1) div GpuWarpsPerBlock)
  let gridBX = uint32((outDim + GpuBlockSize - 1) div GpuBlockSize)
  let blk = newDim3(GpuBlockSize.uint32)
  var tmpP = tmp; var xP = interBuf; var aP = aBank; var bTP = bTBank
  var mP = grpMeta; var wP = weights; var dstP = dstOut
  var inC = cint(inDim); var outC = cint(outDim); var rC = cint(rank)
  var tkC = cint(topK); var wsC = cint(weightStride); var msC = cint(metaStride)
  var f16C = cint(if interIsFp16: 1 else: 0); var xssC = cint(interSlotStride)
  var scC = cfloat(scale)
  hippoLaunchKernel(moeLoraGroupedMetaProjectAF16Kernel,
                    gridDim = newDim3(gridAX, maxGroups.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(tmpP, xP, aP, mP, inC, rC, tkC, msC, f16C, xssC))
  hippoLaunchKernel(moeLoraGroupedMetaDownBAddF16Kernel,
                    gridDim = newDim3(gridBX, maxGroups.uint32),
                    blockDim = blk,
                    stream = stream,
                    args = hippoArgs(dstP, tmpP, bTP, mP, wP, outC, rC, tkC, wsC, msC, scC))
