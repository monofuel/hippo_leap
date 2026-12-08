## Pure-Hippo RoPE, KV cache store, and GQA decode/prefill attention kernels.
## Token-major layout: Q is [seqLen, nHead, headDim], KV cache is [maxLen, nHeadKv, headDim].
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_attn requires Nim's C++ backend. Build with `nim cpp`.".}

import
  std/math,
  hippo,
  ./[types, kernels_norm]

# ---------------------------------------------------------------------------
# RoPE kernel (supports both NeoX half-split and standard adjacent pairs)
# ---------------------------------------------------------------------------

proc ropeKernel(data: ptr cfloat, nHeads, headDim, ropeDim,
                startPos, seqLen: cint, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  let halfRope = ropeDim shr 1'i32
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * nHeads * halfRope
  if idx >= total:
    return
  let pair = idx mod halfRope
  let rem = idx div halfRope
  let h = rem mod nHeads
  let t = rem div nHeads
  let pos = cfloat(startPos + t)
  let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
  let angle = pos * invFreq
  let c = hippoCos(angle)
  let s = hippoSin(angle)
  let arr = cast[ptr UncheckedArray[cfloat]](data)
  let base = (t * nHeads + h) * headDim
  if neoxFlag != 0'i32:
    let x0 = arr[base + pair]
    let x1 = arr[base + pair + halfRope]
    arr[base + pair] = x0 * c - x1 * s
    arr[base + pair + halfRope] = x0 * s + x1 * c
  else:
    let p2 = pair * 2'i32
    let x0 = arr[base + p2]
    let x1 = arr[base + p2 + 1'i32]
    arr[base + p2] = x0 * c - x1 * s
    arr[base + p2 + 1'i32] = x0 * s + x1 * c

proc gpuRope*(data: pointer, nHeads, headDim, ropeDim, startPos, seqLen: int,
              freqBase: float32, neox: bool, stream: HippoStream) =
  ## Apply rotary position embeddings in-place over [seqLen, nHeads, headDim].
  let halfRope = ropeDim shr 1
  if halfRope <= 0:
    return
  let total = seqLen * nHeads * halfRope
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = data
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var sp = startPos.cint; var sl = seqLen.cint
  var fb = freqBase.cfloat
  var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(ropeKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, nh, hd, rd, sp, sl, fb, nf))

proc ropePosKernel(data: ptr cfloat, posPtr: ptr cint, nHeads, headDim, ropeDim,
                   seqLen: cint, freqBase: cfloat, neoxFlag: cint) {.hippoGlobal.} =
  ## RoPE kernel reading startPos from a device pointer (for HIP Graph decode replay).
  let startPos = posPtr[]
  let halfRope = ropeDim shr 1'i32
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * nHeads * halfRope
  if idx >= total:
    return
  let pair = idx mod halfRope
  let rem = idx div halfRope
  let h = rem mod nHeads
  let t = rem div nHeads
  let pos = cfloat(startPos + t)
  let invFreq = hippoPow(freqBase, -2.0'f32 * cfloat(pair) / cfloat(ropeDim))
  let angle = pos * invFreq
  let c = hippoCos(angle)
  let s = hippoSin(angle)
  let arr = cast[ptr UncheckedArray[cfloat]](data)
  let base = (t * nHeads + h) * headDim
  if neoxFlag != 0'i32:
    let x0 = arr[base + pair]
    let x1 = arr[base + pair + halfRope]
    arr[base + pair] = x0 * c - x1 * s
    arr[base + pair + halfRope] = x0 * s + x1 * c
  else:
    let p2 = pair * 2'i32
    let x0 = arr[base + p2]
    let x1 = arr[base + p2 + 1'i32]
    arr[base + p2] = x0 * c - x1 * s
    arr[base + p2 + 1'i32] = x0 * s + x1 * c

proc gpuRopeDevPos*(data, posBuf: pointer, nHeads, headDim, ropeDim, seqLen: int,
                    freqBase: float32, neox: bool, stream: HippoStream) =
  ## Apply RoPE reading startPos from device buffer posBuf (HIP Graph compatible).
  let halfRope = ropeDim shr 1
  if halfRope <= 0:
    return
  let total = seqLen * nHeads * halfRope
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = data; var pPtr = posBuf
  var nh = nHeads.cint; var hd = headDim.cint; var rd = ropeDim.cint
  var sl = seqLen.cint; var fb = freqBase.cfloat
  var nf = (if neox: 1'i32 else: 0'i32)
  hippoLaunchKernel(ropePosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, pPtr, nh, hd, rd, sl, fb, nf))

# ---------------------------------------------------------------------------
# KV cache store: writes [seqLen, kvDim] into cache[startPos ..< startPos + seqLen, kvDim]
# ---------------------------------------------------------------------------

proc storeKvPosKernel(kCache, vCache, kSrc, vSrc: ptr cfloat, posPtr: ptr cint,
                      kvDim, seqLen: cint) {.hippoGlobal.} =
  ## Append K/V vectors to cache reading startPos from a device pointer.
  let startPos = posPtr[]
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * kvDim
  if idx >= total:
    return
  let t = idx div kvDim
  let c = idx mod kvDim
  let dstOff = (startPos + t) * kvDim + c
  cast[ptr UncheckedArray[cfloat]](kCache)[dstOff] = cast[ptr UncheckedArray[cfloat]](kSrc)[idx]
  cast[ptr UncheckedArray[cfloat]](vCache)[dstOff] = cast[ptr UncheckedArray[cfloat]](vSrc)[idx]

proc gpuStoreKvDevPos*(kCache, vCache, kSrc, vSrc, posBuf: pointer,
                       kvDim, seqLen: int, stream: HippoStream) =
  ## Append seqLen token K/V vectors reading startPos from posBuf (HIP Graph compatible).
  let total = seqLen * kvDim
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc; var pp = posBuf
  var kd = kvDim.cint; var sl = seqLen.cint
  hippoLaunchKernel(storeKvPosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(kc, vc, ks, vs, pp, kd, sl))

proc storeKvKernel(kCache, vCache, kSrc, vSrc: ptr cfloat,
                   kvDim, startPos, seqLen: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = seqLen * kvDim
  if idx >= total:
    return
  let t = idx div kvDim
  let c = idx mod kvDim
  let dstOff = (startPos + t) * kvDim + c
  cast[ptr UncheckedArray[cfloat]](kCache)[dstOff] = cast[ptr UncheckedArray[cfloat]](kSrc)[idx]
  cast[ptr UncheckedArray[cfloat]](vCache)[dstOff] = cast[ptr UncheckedArray[cfloat]](vSrc)[idx]

proc gpuStoreKv*(kCache, vCache, kSrc, vSrc: pointer,
                 kvDim, startPos, seqLen: int, stream: HippoStream) =
  ## Append seqLen token K/V vectors to the layer KV cache starting at startPos.
  let total = seqLen * kvDim
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var kc = kCache; var vc = vCache; var ks = kSrc; var vs = vSrc
  var kd = kvDim.cint; var sp = startPos.cint; var sl = seqLen.cint
  hippoLaunchKernel(storeKvKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(kc, vc, ks, vs, kd, sp, sl))

# ---------------------------------------------------------------------------
# Causal GQA attention (unified for both decode seqLen=1 and prefill seqLen>1)
# Grid: (nHead, seqLen), Block: GpuBlockSize (256 threads)
# Uses online softmax in shared memory so arbitrary context lengths need no score buffer!
# ---------------------------------------------------------------------------

proc attentionCausalKernel(dst, qData, kCache, vCache: ptr cfloat,
                           nHead, nHeadKv, headDim, startPos: cint,
                           scale: cfloat) {.hippoGlobal.} =
  var sReduce {.hippoShared.}: array[GpuBlockSize, cfloat]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let maxKeyPos = startPos + t # causal inclusive upper bound
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let kArr = cast[ptr UncheckedArray[cfloat]](kCache)
  let vArr = cast[ptr UncheckedArray[cfloat]](vCache)
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)

  # Keep per-thread output accumulator in registers (up to 4 dims/thread for headDim<=1024).
  var acc0 = 0.0'f32
  var acc1 = 0.0'f32
  var acc2 = 0.0'f32
  var acc3 = 0.0'f32
  var maxScore = -1e30'f32
  var sumExp = 0.0'f32

  var kp = 0'i32
  while kp <= maxKeyPos:
    let kBase = kp * kvDim + kvHead * headDim
    var dot = 0.0'f32
    var d = cint(tid)
    while d < headDim:
      dot = hippoFmaf(qArr[qBase + d], kArr[kBase + d], dot)
      d = d + GpuBlockSize.cint
    sReduce[tid] = dot
    hippoSyncthreads()
    blockReduceSumShared(sReduce, tid, GpuBlockSize)
    let score = sReduce[0] * scale
    let newMax = hippoFmaxf(maxScore, score)
    let oldScale = hippoExpf(maxScore - newMax)
    let curWeight = hippoExpf(score - newMax)
    sumExp = sumExp * oldScale + curWeight
    maxScore = newMax

    let d0 = cint(tid)
    let d1 = d0 + GpuBlockSize.cint
    let d2 = d1 + GpuBlockSize.cint
    let d3 = d2 + GpuBlockSize.cint
    if d0 < headDim: acc0 = hippoFmaf(curWeight, vArr[kBase + d0], acc0 * oldScale)
    if d1 < headDim: acc1 = hippoFmaf(curWeight, vArr[kBase + d1], acc1 * oldScale)
    if d2 < headDim: acc2 = hippoFmaf(curWeight, vArr[kBase + d2], acc2 * oldScale)
    if d3 < headDim: acc3 = hippoFmaf(curWeight, vArr[kBase + d3], acc3 * oldScale)
    hippoSyncthreads()
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  let d0 = cint(tid)
  let d1 = d0 + GpuBlockSize.cint
  let d2 = d1 + GpuBlockSize.cint
  let d3 = d2 + GpuBlockSize.cint
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

proc attentionCausalPosKernel(dst, qData, kCache, vCache: ptr cfloat,
                              posPtr: ptr cint,
                              nHead, nHeadKv, headDim: cint,
                              scale: cfloat) {.hippoGlobal.} =
  ## Causal online-softmax GQA attention reading startPos from device posPtr (HIP Graph compatible).
  var sReduce {.hippoShared.}: array[GpuBlockSize, cfloat]
  let startPos = posPtr[]
  let h = cint(blockIdx.x)
  let t = cint(blockIdx.y)
  let tid = int(threadIdx.x)
  let kvGroup = nHead div nHeadKv
  let kvHead = h div kvGroup
  let kvDim = nHeadKv * headDim
  let qDim = nHead * headDim
  let qBase = t * qDim + h * headDim
  let maxKeyPos = startPos + t
  let qArr = cast[ptr UncheckedArray[cfloat]](qData)
  let kArr = cast[ptr UncheckedArray[cfloat]](kCache)
  let vArr = cast[ptr UncheckedArray[cfloat]](vCache)
  let outArr = cast[ptr UncheckedArray[cfloat]](dst)

  var acc0 = 0.0'f32
  var acc1 = 0.0'f32
  var acc2 = 0.0'f32
  var acc3 = 0.0'f32
  var maxScore = -1e30'f32
  var sumExp = 0.0'f32

  var kp = 0'i32
  while kp <= maxKeyPos:
    let kBase = kp * kvDim + kvHead * headDim
    var dot = 0.0'f32
    var d = cint(tid)
    while d < headDim:
      dot = hippoFmaf(qArr[qBase + d], kArr[kBase + d], dot)
      d = d + GpuBlockSize.cint
    sReduce[tid] = dot
    hippoSyncthreads()
    blockReduceSumShared(sReduce, tid, GpuBlockSize)
    let score = sReduce[0] * scale
    let newMax = hippoFmaxf(maxScore, score)
    let oldScale = hippoExpf(maxScore - newMax)
    let curWeight = hippoExpf(score - newMax)
    sumExp = sumExp * oldScale + curWeight
    maxScore = newMax

    let d0 = cint(tid)
    let d1 = d0 + GpuBlockSize.cint
    let d2 = d1 + GpuBlockSize.cint
    let d3 = d2 + GpuBlockSize.cint
    if d0 < headDim: acc0 = hippoFmaf(curWeight, vArr[kBase + d0], acc0 * oldScale)
    if d1 < headDim: acc1 = hippoFmaf(curWeight, vArr[kBase + d1], acc1 * oldScale)
    if d2 < headDim: acc2 = hippoFmaf(curWeight, vArr[kBase + d2], acc2 * oldScale)
    if d3 < headDim: acc3 = hippoFmaf(curWeight, vArr[kBase + d3], acc3 * oldScale)
    hippoSyncthreads()
    kp = kp + 1'i32

  let invSum = 1.0'f32 / sumExp
  let d0 = cint(tid)
  let d1 = d0 + GpuBlockSize.cint
  let d2 = d1 + GpuBlockSize.cint
  let d3 = d2 + GpuBlockSize.cint
  if d0 < headDim: outArr[qBase + d0] = acc0 * invSum
  if d1 < headDim: outArr[qBase + d1] = acc1 * invSum
  if d2 < headDim: outArr[qBase + d2] = acc2 * invSum
  if d3 < headDim: outArr[qBase + d3] = acc3 * invSum

proc gpuAttentionDevPos*(dst, q, kCache, vCache, posBuf: pointer,
                         nHead, nHeadKv, headDim, seqLen: int,
                         stream: HippoStream) =
  ## Run causal GQA attention reading startPos from device posBuf (HIP Graph compatible).
  let grid = newDim3(nHead.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache; var pPtr = posBuf
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var sc = cfloat(1.0 / math.sqrt(float(headDim)))
  hippoLaunchKernel(attentionCausalPosKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, pPtr, nh, nhk, hd, sc))

proc gpuAttention*(dst, q, kCache, vCache: pointer,
                   nHead, nHeadKv, headDim, startPos, seqLen: int,
                   stream: HippoStream) =
  ## Run causal online-softmax GQA attention for seqLen query tokens starting at startPos.
  let grid = newDim3(nHead.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var qPtr = q; var kcPtr = kCache; var vcPtr = vCache
  var nh = nHead.cint; var nhk = nHeadKv.cint; var hd = headDim.cint
  var sp = startPos.cint
  var sc = cfloat(1.0 / math.sqrt(float(headDim)))
  hippoLaunchKernel(attentionCausalKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, qPtr, kcPtr, vcPtr, nh, nhk, hd, sp, sc))
