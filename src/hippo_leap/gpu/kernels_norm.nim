## Pure-Hippo normalization, activation, embedding, and utility kernels.
## Compiles cleanly on both HIP GPU and SIMPLE CPU runtimes.

when not defined(cpp):
  {.error: "gpu/kernels_norm requires Nim's C++ backend. Build with `nim cpp`.".}

import
  hippo,
  ../model,
  ./types

template blockReduceSumShared*(sdata: untyped, tid: int, nThreads: int) =
  ## Reduce `sdata[0 ..< nThreads]` into `sdata[0]` using warp-shuffle-first reduction on GPU.
  when HippoWarpSize >= 32:
    var v = sdata[tid]
    hippoSyncthreads()
    v = warpReduceSum(v)
    let lane = tid and 31
    let warpId = tid shr 5
    if lane == 0:
      sdata[warpId] = v
    hippoSyncthreads()
    let nWarps = nThreads shr 5
    if warpId == 0:
      var wv = if lane < nWarps: sdata[lane] else: 0.0'f32
      wv = warpReduceSum(wv)
      if lane == 0:
        sdata[0] = wv
    hippoSyncthreads()
  else:
    var stride = nThreads shr 1
    while stride > 0:
      if tid < stride:
        sdata[tid] = sdata[tid] + sdata[tid + stride]
      hippoSyncthreads()
      stride = stride shr 1

template blockReduceMaxShared*(sdata: untyped, tid: int, nThreads: int) =
  ## Reduce `sdata[0 ..< nThreads]` max into `sdata[0]` using warp-shuffle-first reduction on GPU.
  when HippoWarpSize >= 32:
    var v = sdata[tid]
    hippoSyncthreads()
    v = hippoFmaxf(v, hippoShflDown(v, 16'i32))
    v = hippoFmaxf(v, hippoShflDown(v, 8'i32))
    v = hippoFmaxf(v, hippoShflDown(v, 4'i32))
    v = hippoFmaxf(v, hippoShflDown(v, 2'i32))
    v = hippoFmaxf(v, hippoShflDown(v, 1'i32))
    let lane = tid and 31
    let warpId = tid shr 5
    if lane == 0:
      sdata[warpId] = v
    hippoSyncthreads()
    let nWarps = nThreads shr 5
    if warpId == 0:
      var wv = if lane < nWarps: sdata[lane] else: -1e30'f32
      wv = hippoFmaxf(wv, hippoShflDown(wv, 16'i32))
      wv = hippoFmaxf(wv, hippoShflDown(wv, 8'i32))
      wv = hippoFmaxf(wv, hippoShflDown(wv, 4'i32))
      wv = hippoFmaxf(wv, hippoShflDown(wv, 2'i32))
      wv = hippoFmaxf(wv, hippoShflDown(wv, 1'i32))
      if lane == 0:
        sdata[0] = wv
    hippoSyncthreads()
  else:
    var stride = nThreads shr 1
    while stride > 0:
      if tid < stride:
        sdata[tid] = hippoFmaxf(sdata[tid], sdata[tid + stride])
      hippoSyncthreads()
      stride = stride shr 1

proc bf16BitsToFloat*(b: uint16): cfloat {.hippoDeviceInline.} =
  ## Convert IEEE bfloat16 bits to float32 on device.
  cast[cfloat](uint32(b) shl 16)

proc getScaleMinK4Device*(j: cint, scales: ptr UncheckedArray[uint8],
                          sc, mn: var uint8) {.hippoDeviceInline.} =
  ## Unpack 6-bit scale and min for sub-block j of a Q4_K / Q5_K super-block.
  if j < 4'i32:
    sc = scales[j] and 63'u8
    mn = scales[j + 4'i32] and 63'u8
  else:
    sc = (scales[j + 4'i32] and 0x0F'u8) or ((scales[j - 4'i32] shr 6'u8) shl 4'u8)
    mn = (scales[j + 4'i32] shr 4'u8) or ((scales[j] shr 6'u8) shl 4'u8)

proc getScaleMinK4PairWords*(sub: cint, w0, w1, w2: uint32,
                             sc0, mn0, sc1, mn1: var uint32) {.hippoDeviceInline.} =
  ## Branchlessly unpack sub-group scale/min pair from 3 uniform uint32 scale words (zero warp divergence).
  let sh = uint32(sub and 1'i32) shl 4'u32
  let p0 = w0 shr sh
  let p1 = w1 shr sh
  let p2 = w2 shr sh
  let mask = cast[uint32](0'i32 - (sub shr 1'i32))
  let sc0Lo = p0 and 63'u32
  let mn0Lo = p1 and 63'u32
  let sc1Lo = (p0 shr 8'u32) and 63'u32
  let mn1Lo = (p1 shr 8'u32) and 63'u32
  let sc0Hi = (p2 and 0x0F'u32) or ((p0 shr 2'u32) and 0x30'u32)
  let mn0Hi = ((p2 shr 4'u32) and 0x0F'u32) or ((p1 shr 2'u32) and 0x30'u32)
  let sc1Hi = ((p2 shr 8'u32) and 0x0F'u32) or ((p0 shr 10'u32) and 0x30'u32)
  let mn1Hi = ((p2 shr 12'u32) and 0x0F'u32) or ((p1 shr 10'u32) and 0x30'u32)
  sc0 = sc0Lo xor ((sc0Lo xor sc0Hi) and mask)
  mn0 = mn0Lo xor ((mn0Lo xor mn0Hi) and mask)
  sc1 = sc1Lo xor ((sc1Lo xor sc1Hi) and mask)
  mn1 = mn1Lo xor ((mn1Lo xor mn1Hi) and mask)

# ---------------------------------------------------------------------------
# Quantized / F32 / F16 / BF16 embedding lookup (no 2 GB F32 expansion!)
# ---------------------------------------------------------------------------

proc embeddingF32Kernel(dst: ptr cfloat, weight: ptr cfloat,
                        tokenIds: ptr int32, nEmb, seqLen, nVocab: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nEmb * seqLen
  if idx >= total:
    return
  let t = idx div nEmb
  let d = idx mod nEmb
  let tok = cast[ptr UncheckedArray[int32]](tokenIds)[t]
  let w = cast[ptr UncheckedArray[cfloat]](weight)
  let o = cast[ptr UncheckedArray[cfloat]](dst)
  if tok >= 0'i32 and tok < nVocab:
    o[t * nEmb + d] = w[tok * nEmb + d]
  else:
    o[t * nEmb + d] = 0.0'f32

proc embeddingF16Kernel(dst: ptr cfloat, weight: ptr uint16,
                        tokenIds: ptr int32, nEmb, seqLen, nVocab: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nEmb * seqLen
  if idx >= total:
    return
  let t = idx div nEmb
  let d = idx mod nEmb
  let tok = cast[ptr UncheckedArray[int32]](tokenIds)[t]
  let w = cast[ptr UncheckedArray[uint16]](weight)
  let o = cast[ptr UncheckedArray[cfloat]](dst)
  if tok >= 0'i32 and tok < nVocab:
    o[t * nEmb + d] = hippoHalfToFloat(w[tok * nEmb + d])
  else:
    o[t * nEmb + d] = 0.0'f32

proc embeddingBf16Kernel(dst: ptr cfloat, weight: ptr uint16,
                         tokenIds: ptr int32, nEmb, seqLen, nVocab: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nEmb * seqLen
  if idx >= total:
    return
  let t = idx div nEmb
  let d = idx mod nEmb
  let tok = cast[ptr UncheckedArray[int32]](tokenIds)[t]
  let w = cast[ptr UncheckedArray[uint16]](weight)
  let o = cast[ptr UncheckedArray[cfloat]](dst)
  if tok >= 0'i32 and tok < nVocab:
    o[t * nEmb + d] = bf16BitsToFloat(w[tok * nEmb + d])
  else:
    o[t * nEmb + d] = 0.0'f32

proc embeddingQ8_0Kernel(dst: ptr cfloat, weight: ptr uint8,
                         tokenIds: ptr int32, nEmb, seqLen, nVocab: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nEmb * seqLen
  if idx >= total:
    return
  let t = idx div nEmb
  let d = idx mod nEmb
  let tok = cast[ptr UncheckedArray[int32]](tokenIds)[t]
  let o = cast[ptr UncheckedArray[cfloat]](dst)
  if tok < 0'i32 or tok >= nVocab:
    o[t * nEmb + d] = 0.0'f32
    return
  let w = cast[ptr UncheckedArray[uint8]](weight)
  let nBlocks = nEmb div 32'i32
  let rowBytes = nBlocks * 34'i32
  let blk = d shr 5'i32
  let elem = d and 31'i32
  let bs = int64(tok) * int64(rowBytes) + int64(blk) * 34'i64
  let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
  let q = cast[int8](w[bs + 2 + int64(elem)])
  o[t * nEmb + d] = dScale * cfloat(q)

proc embeddingQ4KKernel(dst: ptr cfloat, weight: ptr uint8,
                        tokenIds: ptr int32, nEmb, seqLen, nVocab: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nEmb * seqLen
  if idx >= total:
    return
  let t = idx div nEmb
  let d = idx mod nEmb
  let tok = cast[ptr UncheckedArray[int32]](tokenIds)[t]
  let o = cast[ptr UncheckedArray[cfloat]](dst)
  if tok < 0'i32 or tok >= nVocab:
    o[t * nEmb + d] = 0.0'f32
    return
  let w = cast[ptr UncheckedArray[uint8]](weight)
  let nBlocks = nEmb div 256'i32
  let rowBytes = nBlocks * 144'i32
  let blk = d shr 8'i32
  let inBlk = d and 255'i32
  let bs = int64(tok) * int64(rowBytes) + int64(blk) * 144'i64
  let dAll = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
  let dMin = hippoHalfToFloat(uint16(w[bs + 2]) or (uint16(w[bs + 3]) shl 8))
  let scales = cast[ptr UncheckedArray[uint8]](addr w[bs + 4])
  let qs = cast[ptr UncheckedArray[uint8]](addr w[bs + 16])
  let grp = inBlk shr 6'i32
  let rem = inBlk and 63'i32
  let isHigh = rem >= 32'i32
  let subIdx = grp * 2'i32 + (if isHigh: 1'i32 else: 0'i32)
  var sc, mn: uint8
  getScaleMinK4Device(subIdx, scales, sc, mn)
  let qByte = qs[grp * 32'i32 + (rem and 31'i32)]
  let qVal = if isHigh: (qByte shr 4'u8) else: (qByte and 0x0F'u8)
  o[t * nEmb + d] = dAll * cfloat(sc) * cfloat(qVal) - dMin * cfloat(mn)

proc embeddingQ6KKernel(dst: ptr cfloat, weight: ptr uint8,
                        tokenIds: ptr int32, nEmb, seqLen, nVocab: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nEmb * seqLen
  if idx >= total:
    return
  let t = idx div nEmb
  let d = idx mod nEmb
  let tok = cast[ptr UncheckedArray[int32]](tokenIds)[t]
  let o = cast[ptr UncheckedArray[cfloat]](dst)
  if tok < 0'i32 or tok >= nVocab:
    o[t * nEmb + d] = 0.0'f32
    return
  let w = cast[ptr UncheckedArray[uint8]](weight)
  let nBlocks = nEmb div 256'i32
  let rowBytes = nBlocks * 210'i32
  let blk = d shr 8'i32
  let inBlk = d and 255'i32
  let bs = int64(tok) * int64(rowBytes) + int64(blk) * 210'i64
  let ql = cast[ptr UncheckedArray[uint8]](addr w[bs])
  let qh = cast[ptr UncheckedArray[uint8]](addr w[bs + 128])
  let sc = cast[ptr UncheckedArray[int8]](addr w[bs + 192])
  let dScale = hippoHalfToFloat(uint16(w[bs + 208]) or (uint16(w[bs + 209]) shl 8))
  let half = inBlk shr 7'i32
  let rem = inBlk and 127'i32
  let quad = rem shr 5'i32
  let l = rem and 31'i32
  let qlOff = half * 64'i32 + (if (quad and 1'i32) == 0'i32: l else: l + 32'i32)
  let qhOff = half * 32'i32 + l
  let qlShift = uint8((quad shr 1'i32) * 4'i32)
  let qhShift = uint8(quad * 2'i32)
  let low4 = (ql[qlOff] shr qlShift) and 0x0F'u8
  let high2 = ((qh[qhOff] shr qhShift) and 0x03'u8) shl 4'u8
  let q = cint(low4 or high2) - 32'i32
  let scIdx = half * 8'i32 + (rem shr 4'i32)
  o[t * nEmb + d] = dScale * cfloat(sc[scIdx]) * cfloat(q)

proc iq4nlLutDevice(idx: uint8): cfloat {.hippoDeviceInline.} =
  ## Non-linear 4-bit lookup table for IQ4_NL embedding dequantization.
  case idx
  of 0'u8: -127.0'f32
  of 1'u8: -104.0'f32
  of 2'u8: -83.0'f32
  of 3'u8: -65.0'f32
  of 4'u8: -49.0'f32
  of 5'u8: -35.0'f32
  of 6'u8: -22.0'f32
  of 7'u8: -10.0'f32
  of 8'u8: 1.0'f32
  of 9'u8: 13.0'f32
  of 10'u8: 25.0'f32
  of 11'u8: 38.0'f32
  of 12'u8: 53.0'f32
  of 13'u8: 69.0'f32
  of 14'u8: 89.0'f32
  else: 113.0'f32

proc embeddingIQ4NLKernel(dst: ptr cfloat, weight: ptr uint8,
                          tokenIds: ptr int32, nEmb, seqLen, nVocab: cint) {.hippoGlobal.} =
  ## Dequantize IQ4_NL (18 bytes / 32 elements) token embeddings on GPU.
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nEmb * seqLen
  if idx >= total:
    return
  let t = idx div nEmb
  let d = idx mod nEmb
  let tok = cast[ptr UncheckedArray[int32]](tokenIds)[t]
  let o = cast[ptr UncheckedArray[cfloat]](dst)
  if tok < 0'i32 or tok >= nVocab:
    o[t * nEmb + d] = 0.0'f32
    return
  let w = cast[ptr UncheckedArray[uint8]](weight)
  let nBlocks = nEmb div 32'i32
  let blk = d shr 5'i32
  let inBlk = d and 31'i32
  let bs = (int64(tok) * int64(nBlocks) + int64(blk)) * 18'i64
  let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1]) shl 8))
  let qByte = w[bs + 2'i64 + int64(inBlk and 15'i32)]
  let qIdx = if inBlk < 16'i32: (qByte and 0x0F'u8) else: (qByte shr 4'u8)
  o[t * nEmb + d] = dScale * iq4nlLutDevice(qIdx)

proc embeddingIQ4XSKernel(dst: ptr cfloat, weight: ptr uint8,
                          tokenIds: ptr int32, nEmb, seqLen, nVocab: cint) {.hippoGlobal.} =
  ## Dequantize IQ4_XS (136 bytes / 256 elements) token embeddings on GPU.
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let total = nEmb * seqLen
  if idx >= total:
    return
  let t = idx div nEmb
  let d = idx mod nEmb
  let tok = cast[ptr UncheckedArray[int32]](tokenIds)[t]
  let o = cast[ptr UncheckedArray[cfloat]](dst)
  if tok < 0'i32 or tok >= nVocab:
    o[t * nEmb + d] = 0.0'f32
    return
  let w = cast[ptr UncheckedArray[uint8]](weight)
  let nBlocks = nEmb shr 8'i32
  let blk = d shr 8'i32
  let inBlk = d and 255'i32
  let ib = inBlk shr 5'i32
  let inSub = inBlk and 31'i32
  let bs = (int64(tok) * int64(nBlocks) + int64(blk)) * 136'i64
  let dScale = hippoHalfToFloat(uint16(w[bs]) or (uint16(w[bs + 1'i64]) shl 8))
  let scH = uint32(w[bs + 2'i64]) or (uint32(w[bs + 3'i64]) shl 8)
  let scLByte = uint32(w[bs + 4'i64 + int64(ib shr 1'i32)])
  let ls = ((scLByte shr uint32((ib and 1'i32) * 4'i32)) and 0x0F'u32) or
           (((scH shr uint32(ib * 2'i32)) and 3'u32) shl 4'u32)
  let dl = dScale * cfloat(cint(ls) - 32'i32)
  let qByte = w[bs + 8'i64 + int64(ib * 16'i32 + (inSub and 15'i32))]
  let qIdx = if inSub < 16'i32: (qByte and 0x0F'u8) else: (qByte shr 4'u8)
  o[t * nEmb + d] = dl * iq4nlLutDevice(qIdx)

proc gpuEmbedding*(dst: pointer, tokEmb: GpuQuantMatrix, tokenIds: pointer,
                   seqLen: int, stream: HippoStream) =
  ## Look up token embeddings directly from quantized or floating-point weights on GPU.
  ## Output layout is token-major: [seqLen, nEmb].
  let total = tokEmb.nCols * seqLen
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst
  var wPtr = tokEmb.buf.devPtr
  var tPtr = tokenIds
  var ne = tokEmb.nCols.cint
  var sl = seqLen.cint
  var nv = tokEmb.nRows.cint
  case tokEmb.qType
  of GgmlTypeF32:
    hippoLaunchKernel(embeddingF32Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, wPtr, tPtr, ne, sl, nv))
  of GgmlTypeF16:
    hippoLaunchKernel(embeddingF16Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, wPtr, tPtr, ne, sl, nv))
  of GgmlTypeBF16:
    hippoLaunchKernel(embeddingBf16Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, wPtr, tPtr, ne, sl, nv))
  of GgmlTypeQ8_0:
    hippoLaunchKernel(embeddingQ8_0Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, wPtr, tPtr, ne, sl, nv))
  of GgmlTypeQ4K:
    hippoLaunchKernel(embeddingQ4KKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, wPtr, tPtr, ne, sl, nv))
  of GgmlTypeQ6K:
    hippoLaunchKernel(embeddingQ6KKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, wPtr, tPtr, ne, sl, nv))
  of GgmlTypeIQ4NL:
    hippoLaunchKernel(embeddingIQ4NLKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, wPtr, tPtr, ne, sl, nv))
  of GgmlTypeIQ4XS:
    hippoLaunchKernel(embeddingIQ4XSKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, wPtr, tPtr, ne, sl, nv))
  else:
    raise newException(ValueError, "unsupported token_embd quant type: " & $tokEmb.qType)

# ---------------------------------------------------------------------------
# Normalization & elementwise kernels (token-major layout: [seqLen, dim])
# ---------------------------------------------------------------------------

proc rmsNormKernel(dst, src, weight: ptr cfloat, dim: cint, eps: cfloat) {.hippoGlobal.} =
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = int(blockIdx.x)
  let tid = int(threadIdx.x)
  let s = cast[ptr UncheckedArray[cfloat]](src)
  let d = cast[ptr UncheckedArray[cfloat]](dst)
  let w = cast[ptr UncheckedArray[cfloat]](weight)
  let base = tok * int(dim)
  var sumSq = 0.0'f32
  var i = tid
  while i < int(dim):
    let v = s[base + i]
    sumSq = sumSq + v * v
    i = i + GpuBlockSize
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(dim) + eps)
  i = tid
  while i < int(dim):
    d[base + i] = s[base + i] * invRms * w[i]
    i = i + GpuBlockSize

when HippoWarpSize >= 32:
  proc rmsNorm2048Kernel(dst, src, weight: ptr cfloat, eps: cfloat) {.hippoGlobal.} =
    ## Single-pass VGPR + 1-barrier 8-warp RMSNorm for dim == 2048.
    var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    let tok = cint(blockIdx.x)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let s = cast[ptr UncheckedArray[cfloat]](src)
    let d = cast[ptr UncheckedArray[cfloat]](dst)
    let w = cast[ptr UncheckedArray[cfloat]](weight)
    let base = tok * 2048'i32
    let i0 = cint(tid) * 4'i32
    let i1 = i0 + 1024'i32
    var v0, v1, v2, v3, v4, v5, v6, v7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr s[base + i0], v0, v1, v2, v3)
      hippoLoadF32x4(addr s[base + i1], v4, v5, v6, v7)
    else:
      v0 = s[base + i0]; v1 = s[base + i0 + 1'i32]; v2 = s[base + i0 + 2'i32]; v3 = s[base + i0 + 3'i32]
      v4 = s[base + i1]; v5 = s[base + i1 + 1'i32]; v6 = s[base + i1 + 2'i32]; v7 = s[base + i1 + 3'i32]
    let sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
             hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
    let wSum = warpReduceSum(sq)
    if lane == 0:
      sWarp[warpId] = wSum
    hippoSyncthreads()
    let total = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) +
                ((sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]))
    let invRms = hippoRsqrtf(total * (1.0'f32 / 2048.0'f32) + eps)
    var w0, w1, w2, w3, w4, w5, w6, w7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr w[i0], w0, w1, w2, w3)
      hippoLoadF32x4(addr w[i1], w4, w5, w6, w7)
    else:
      w0 = w[i0]; w1 = w[i0 + 1'i32]; w2 = w[i0 + 2'i32]; w3 = w[i0 + 3'i32]
      w4 = w[i1]; w5 = w[i1 + 1'i32]; w6 = w[i1 + 2'i32]; w7 = w[i1 + 3'i32]
    d[base + i0] = v0 * invRms * w0; d[base + i0 + 1'i32] = v1 * invRms * w1
    d[base + i0 + 2'i32] = v2 * invRms * w2; d[base + i0 + 3'i32] = v3 * invRms * w3
    d[base + i1] = v4 * invRms * w4; d[base + i1 + 1'i32] = v5 * invRms * w5
    d[base + i1 + 2'i32] = v6 * invRms * w6; d[base + i1 + 3'i32] = v7 * invRms * w7

  proc residualRmsNorm2048Kernel(normOut, x, residual, weight: ptr cfloat,
                                 eps: cfloat) {.hippoGlobal.} =
    ## Single-pass VGPR + 1-barrier 8-warp residual add + RMSNorm for dim == 2048.
    var sWarp {.hippoShared.}: array[GpuWarpsPerBlock, cfloat]
    let tok = cint(blockIdx.x)
    let tid = int(threadIdx.x)
    let warpId = tid shr 5
    let lane = tid and 31
    let xArr = cast[ptr UncheckedArray[cfloat]](x)
    let rArr = cast[ptr UncheckedArray[cfloat]](residual)
    let oArr = cast[ptr UncheckedArray[cfloat]](normOut)
    let wArr = cast[ptr UncheckedArray[cfloat]](weight)
    let base = tok * 2048'i32
    let i0 = cint(tid) * 4'i32
    let i1 = i0 + 1024'i32
    var x0, x1, x2, x3, r0, r1, r2, r3: cfloat
    var x4, x5, x6, x7, r4, r5, r6, r7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr xArr[base + i0], x0, x1, x2, x3)
      hippoLoadF32x4(addr rArr[base + i0], r0, r1, r2, r3)
      hippoLoadF32x4(addr xArr[base + i1], x4, x5, x6, x7)
      hippoLoadF32x4(addr rArr[base + i1], r4, r5, r6, r7)
    else:
      x0 = xArr[base + i0]; x1 = xArr[base + i0 + 1'i32]; x2 = xArr[base + i0 + 2'i32]; x3 = xArr[base + i0 + 3'i32]
      r0 = rArr[base + i0]; r1 = rArr[base + i0 + 1'i32]; r2 = rArr[base + i0 + 2'i32]; r3 = rArr[base + i0 + 3'i32]
      x4 = xArr[base + i1]; x5 = xArr[base + i1 + 1'i32]; x6 = xArr[base + i1 + 2'i32]; x7 = xArr[base + i1 + 3'i32]
      r4 = rArr[base + i1]; r5 = rArr[base + i1 + 1'i32]; r6 = rArr[base + i1 + 2'i32]; r7 = rArr[base + i1 + 3'i32]
    let v0 = x0 + r0; let v1 = x1 + r1; let v2 = x2 + r2; let v3 = x3 + r3
    let v4 = x4 + r4; let v5 = x5 + r5; let v6 = x6 + r6; let v7 = x7 + r7
    xArr[base + i0] = v0; xArr[base + i0 + 1'i32] = v1
    xArr[base + i0 + 2'i32] = v2; xArr[base + i0 + 3'i32] = v3
    xArr[base + i1] = v4; xArr[base + i1 + 1'i32] = v5
    xArr[base + i1 + 2'i32] = v6; xArr[base + i1 + 3'i32] = v7
    let sq = hippoFmaf(v0, v0, hippoFmaf(v1, v1, hippoFmaf(v2, v2, hippoFmaf(v3, v3,
             hippoFmaf(v4, v4, hippoFmaf(v5, v5, hippoFmaf(v6, v6, v7 * v7)))))))
    let wSum = warpReduceSum(sq)
    if lane == 0:
      sWarp[warpId] = wSum
    hippoSyncthreads()
    let total = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) +
                ((sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]))
    let invRms = hippoRsqrtf(total * (1.0'f32 / 2048.0'f32) + eps)
    var w0, w1, w2, w3, w4, w5, w6, w7: cfloat
    when declared(hippoLoadF32x4):
      hippoLoadF32x4(addr wArr[i0], w0, w1, w2, w3)
      hippoLoadF32x4(addr wArr[i1], w4, w5, w6, w7)
    else:
      w0 = wArr[i0]; w1 = wArr[i0 + 1'i32]; w2 = wArr[i0 + 2'i32]; w3 = wArr[i0 + 3'i32]
      w4 = wArr[i1]; w5 = wArr[i1 + 1'i32]; w6 = wArr[i1 + 2'i32]; w7 = wArr[i1 + 3'i32]
    oArr[base + i0] = v0 * invRms * w0; oArr[base + i0 + 1'i32] = v1 * invRms * w1
    oArr[base + i0 + 2'i32] = v2 * invRms * w2; oArr[base + i0 + 3'i32] = v3 * invRms * w3
    oArr[base + i1] = v4 * invRms * w4; oArr[base + i1 + 1'i32] = v5 * invRms * w5
    oArr[base + i1 + 2'i32] = v6 * invRms * w6; oArr[base + i1 + 3'i32] = v7 * invRms * w7

proc gpuRmsNorm*(dst, src, weight: pointer, dim, seqLen: int,
                 eps: float32, stream: HippoStream) =
  ## Apply RMSNorm to each token row in [seqLen, dim].
  let grid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var sPtr = src; var wPtr = weight
  var nDim = dim.cint; var e = eps.cfloat
  when HippoWarpSize >= 32:
    if dim == 2048:
      hippoLaunchKernel(rmsNorm2048Kernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(dPtr, sPtr, wPtr, e))
      return
  hippoLaunchKernel(rmsNormKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, sPtr, wPtr, nDim, e))

proc residualRmsNormKernel(normOut, x, residual, weight: ptr cfloat,
                           dim: cint, eps: cfloat) {.hippoGlobal.} =
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = int(blockIdx.x)
  let tid = int(threadIdx.x)
  let xArr = cast[ptr UncheckedArray[cfloat]](x)
  let rArr = cast[ptr UncheckedArray[cfloat]](residual)
  let oArr = cast[ptr UncheckedArray[cfloat]](normOut)
  let wArr = cast[ptr UncheckedArray[cfloat]](weight)
  let base = tok * int(dim)
  var sumSq = 0.0'f32
  var i = tid
  while i < int(dim):
    let v = xArr[base + i] + rArr[base + i]
    xArr[base + i] = v
    sumSq = sumSq + v * v
    i = i + GpuBlockSize
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(dim) + eps)
  i = tid
  while i < int(dim):
    oArr[base + i] = xArr[base + i] * invRms * wArr[i]
    i = i + GpuBlockSize

proc gpuResidualRmsNorm*(normOut, x, residual, weight: pointer, dim, seqLen: int,
                         eps: float32, stream: HippoStream) =
  ## Fused x += residual followed by normOut = rmsNorm(x, weight).
  let grid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var oPtr = normOut; var xPtr = x; var rPtr = residual; var wPtr = weight
  var nDim = dim.cint; var e = eps.cfloat
  when HippoWarpSize >= 32:
    if dim == 2048:
      hippoLaunchKernel(residualRmsNorm2048Kernel, gridDim = grid, blockDim = blk,
                        stream = stream, args = hippoArgs(oPtr, xPtr, rPtr, wPtr, e))
      return
  hippoLaunchKernel(residualRmsNormKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(oPtr, xPtr, rPtr, wPtr, nDim, e))

proc rmsNormHeadsKernel(data, weight: ptr cfloat,
                        nHeads, headDim: cint, eps: cfloat) {.hippoGlobal.} =
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = int(blockIdx.y)
  let h = int(blockIdx.x)
  let tid = int(threadIdx.x)
  let d = cast[ptr UncheckedArray[cfloat]](data)
  let w = cast[ptr UncheckedArray[cfloat]](weight)
  let base = (tok * int(nHeads) + h) * int(headDim)
  var sumSq = 0.0'f32
  var i = tid
  while i < int(headDim):
    let v = d[base + i]
    sumSq = sumSq + v * v
    i = i + GpuBlockSize
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(headDim) + eps)
  i = tid
  while i < int(headDim):
    d[base + i] = d[base + i] * invRms * w[i]
    i = i + GpuBlockSize

proc gpuRmsNormHeads*(data, weight: pointer, nHeads, headDim, seqLen: int,
                      eps: float32, stream: HippoStream) =
  ## In-place per-head RMSNorm (QK-norm) over [seqLen, nHeads, headDim].
  let grid = newDim3(nHeads.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = data; var wPtr = weight
  var nh = nHeads.cint; var hd = headDim.cint; var e = eps.cfloat
  hippoLaunchKernel(rmsNormHeadsKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, wPtr, nh, hd, e))

proc l2NormHeadsKernel(data: ptr cfloat, nHeads, headDim: cint, eps: cfloat) {.hippoGlobal.} =
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = int(blockIdx.y)
  let h = int(blockIdx.x)
  let tid = int(threadIdx.x)
  let d = cast[ptr UncheckedArray[cfloat]](data)
  let base = (tok * int(nHeads) + h) * int(headDim)
  var sumSq = 0.0'f32
  var i = tid
  while i < int(headDim):
    let v = d[base + i]
    sumSq = sumSq + v * v
    i = i + GpuBlockSize
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invNorm = hippoRsqrtf(sdata[0] + eps)
  i = tid
  while i < int(headDim):
    d[base + i] = d[base + i] * invNorm
    i = i + GpuBlockSize

proc gpuL2NormHeads*(data: pointer, nHeads, headDim, seqLen: int,
                     eps: float32, stream: HippoStream) =
  ## In-place per-head L2 normalization for DeltaNet Q and K.
  let grid = newDim3(nHeads.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = data; var nh = nHeads.cint; var hd = headDim.cint; var e = eps.cfloat
  hippoLaunchKernel(l2NormHeadsKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, nh, hd, e))

proc gatedRmsNormKernel(outData, xData, zData, weight: ptr cfloat,
                        nHeads, headDim: cint, eps: cfloat) {.hippoGlobal.} =
  var sdata {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = int(blockIdx.y)
  let h = int(blockIdx.x)
  let tid = int(threadIdx.x)
  let o = cast[ptr UncheckedArray[cfloat]](outData)
  let x = cast[ptr UncheckedArray[cfloat]](xData)
  let z = cast[ptr UncheckedArray[cfloat]](zData)
  let w = cast[ptr UncheckedArray[cfloat]](weight)
  let base = (tok * int(nHeads) + h) * int(headDim)
  var sumSq = 0.0'f32
  var i = tid
  while i < int(headDim):
    let v = x[base + i]
    sumSq = sumSq + v * v
    i = i + GpuBlockSize
  sdata[tid] = sumSq
  hippoSyncthreads()
  blockReduceSumShared(sdata, tid, GpuBlockSize)
  let invRms = hippoRsqrtf(sdata[0] / cfloat(headDim) + eps)
  i = tid
  while i < int(headDim):
    let zv = z[base + i]
    let siluZ = zv / (1.0'f32 + hippoExpf(-zv))
    o[base + i] = x[base + i] * invRms * w[i] * siluZ
    i = i + GpuBlockSize

proc gpuGatedRmsNorm*(outData, xData, zData, weight: pointer,
                      nHeads, headDim, seqLen: int,
                      eps: float32, stream: HippoStream) =
  ## Per-head gated RMSNorm: out = rmsNorm(x, weight) * silu(z).
  let grid = newDim3(nHeads.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var oPtr = outData; var xPtr = xData; var zPtr = zData; var wPtr = weight
  var nh = nHeads.cint; var hd = headDim.cint; var e = eps.cfloat
  hippoLaunchKernel(gatedRmsNormKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(oPtr, xPtr, zPtr, wPtr, nh, hd, e))

proc addKernel(dst, a, b: ptr cfloat, n: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if idx < n:
    cast[ptr UncheckedArray[cfloat]](dst)[idx] =
      cast[ptr UncheckedArray[cfloat]](a)[idx] + cast[ptr UncheckedArray[cfloat]](b)[idx]

proc gpuAdd*(dst, a, b: pointer, nElems: int, stream: HippoStream) =
  ## Compute dst[i] = a[i] + b[i].
  let grid = newDim3(((nElems + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var aPtr = a; var bPtr = b; var n = nElems.cint
  hippoLaunchKernel(addKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, aPtr, bPtr, n))

proc siluMulKernel(dst, gate, up: ptr cfloat, n: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if idx < n:
    let g = cast[ptr UncheckedArray[cfloat]](gate)[idx]
    let u = cast[ptr UncheckedArray[cfloat]](up)[idx]
    cast[ptr UncheckedArray[cfloat]](dst)[idx] = (g / (1.0'f32 + hippoExpf(-g))) * u

proc siluMulF16Kernel(dst, gate, up: pointer, n: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if idx < n:
    let g = hippoHalfToFloat(cast[ptr UncheckedArray[uint16]](gate)[idx])
    let u = hippoHalfToFloat(cast[ptr UncheckedArray[uint16]](up)[idx])
    cast[ptr UncheckedArray[uint16]](dst)[idx] = hippoFloatToHalf((g / (1.0'f32 + hippoExpf(-g))) * u)

proc gpuSiluMul*(dst, gate, up: pointer, nElems: int, stream: HippoStream,
                 inIsFp16 = false, outIsFp16 = false) =
  ## Compute dst[i] = silu(gate[i]) * up[i] (FP32, or FP16 when inIsFp16 and outIsFp16).
  let grid = newDim3(((nElems + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var gPtr = gate; var uPtr = up; var n = nElems.cint
  if inIsFp16 and outIsFp16:
    hippoLaunchKernel(siluMulF16Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, gPtr, uPtr, n))
  else:
    hippoLaunchKernel(siluMulKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, gPtr, uPtr, n))

proc attnGateKernel(dst, gate: ptr cfloat, n: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  if idx < n:
    let g = cast[ptr UncheckedArray[cfloat]](gate)[idx]
    let d = cast[ptr UncheckedArray[cfloat]](dst)
    d[idx] = d[idx] / (1.0'f32 + hippoExpf(-g))

proc gpuAttnGate*(dst, gate: pointer, nElems: int, stream: HippoStream) =
  ## Multiply dst[i] in-place by sigmoid(gate[i]).
  let grid = newDim3(((nElems + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var dPtr = dst; var gPtr = gate; var n = nElems.cint
  hippoLaunchKernel(attnGateKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(dPtr, gPtr, n))

proc deinterleaveQGateKernel(qOut, gateOut, fused: ptr cfloat,
                             nHead, headDim, seqLen: cint) {.hippoGlobal.} =
  let idx = cint(blockIdx.x * blockDim.x + threadIdx.x)
  let qDim = nHead * headDim
  let total = qDim * seqLen
  if idx >= total:
    return
  let tok = idx div qDim
  let elem = idx mod qDim
  let h = elem div headDim
  let d = elem mod headDim
  let fBase = tok * qDim * 2'i32 + h * headDim * 2'i32
  let f = cast[ptr UncheckedArray[cfloat]](fused)
  cast[ptr UncheckedArray[cfloat]](qOut)[idx] = f[fBase + d]
  cast[ptr UncheckedArray[cfloat]](gateOut)[idx] = f[fBase + headDim + d]

proc gpuDeinterleaveQGate*(qOut, gateOut, fused: pointer,
                           nHead, headDim, seqLen: int, stream: HippoStream) =
  ## Split interleaved [Q_h, G_h] per head into contiguous Q and gate buffers.
  let total = nHead * headDim * seqLen
  let grid = newDim3(((total + GpuBlockSize - 1) div GpuBlockSize).uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var qPtr = qOut; var gPtr = gateOut; var fPtr = fused
  var nh = nHead.cint; var hd = headDim.cint; var sl = seqLen.cint
  hippoLaunchKernel(deinterleaveQGateKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(qPtr, gPtr, fPtr, nh, hd, sl))

const
  ArgmaxBlocks* = 64

proc argmaxScratchBytes*(seqLen: int): int =
  ## Return required scratch bytes for multi-block vectorized gpuArgmax / gpuArgmaxBatch.
  let plane = ((seqLen * ArgmaxBlocks * sizeof(float32) + 255) div 256) * 256
  3 * plane

when HippoWarpSize >= 32:
  template defineArgmaxVec4Stage1Kernel(procName: untyped, wantTop2: static bool) =
    proc procName(
      partVal, partVal2: ptr cfloat, partIdx: ptr cint,
      logits: ptr cfloat, n: cint
    ) {.hippoGlobal.} =
      ## Opt #156: Multi-block F32x4 vectorized Stage-1 argmax (and optional top-2) with exact lowest-index tie-break.
      var sVal {.hippoShared.}: array[8, cfloat]
      when wantTop2:
        var sVal2 {.hippoShared.}: array[8, cfloat]
      var sIdx {.hippoShared.}: array[8, cint]
      let tok = cint(blockIdx.y)
      let blkId = cint(blockIdx.x)
      let tid = cint(threadIdx.x)
      let lane = tid and 31'i32
      let warpId = tid shr 5'i32
      let arr = cast[ptr UncheckedArray[cfloat]](logits)
      let base = int64(tok) * int64(n)
      let nVec4 = n shr 2'i32
      let stride = cint(gridDim.x) * GpuBlockSize.cint

      var bv = -1e38'f32
      when wantTop2:
        var bv2 = -1e38'f32
      var bi = 0x7FFFFFFF'i32

      template updElem(idx: cint, v: cfloat) =
        if v > bv or (v == bv and idx < bi):
          when wantTop2:
            bv2 = bv
          bv = v
          bi = idx
        else:
          when wantTop2:
            if v > bv2:
              bv2 = v

      var vi = blkId * GpuBlockSize.cint + tid
      while vi < nVec4:
        let idx = vi shl 2'i32
        var v0, v1, v2, v3: cfloat
        when declared(hippoLoadF32x4):
          hippoLoadF32x4(addr arr[base + int64(idx)], v0, v1, v2, v3)
        else:
          v0 = arr[base + int64(idx)]
          v1 = arr[base + int64(idx + 1'i32)]
          v2 = arr[base + int64(idx + 2'i32)]
          v3 = arr[base + int64(idx + 3'i32)]
        updElem(idx, v0)
        updElem(idx + 1'i32, v1)
        updElem(idx + 2'i32, v2)
        updElem(idx + 3'i32, v3)
        vi = vi + stride

      template shflMerge(mask: static cint) =
        let ov = hippoShflXor(bv, mask)
        let oi = hippoShflXor(bi, mask)
        when wantTop2:
          let ov2 = hippoShflXor(bv2, mask)
        if ov > bv or (ov == bv and oi < bi):
          when wantTop2:
            let prev = bv
            bv2 = if prev > ov2: prev else: ov2
          bv = ov
          bi = oi
        else:
          when wantTop2:
            if ov > bv2:
              bv2 = ov

      shflMerge(16'i32); shflMerge(8'i32); shflMerge(4'i32); shflMerge(2'i32); shflMerge(1'i32)
      if lane == 0'i32:
        sVal[warpId] = bv
        when wantTop2:
          sVal2[warpId] = bv2
        sIdx[warpId] = bi
      hippoSyncthreads()

      if warpId == 0'i32:
        bv = if lane < 8'i32: sVal[lane] else: -1e38'f32
        when wantTop2:
          bv2 = if lane < 8'i32: sVal2[lane] else: -1e38'f32
        bi = if lane < 8'i32: sIdx[lane] else: 0x7FFFFFFF'i32
        shflMerge(4'i32); shflMerge(2'i32); shflMerge(1'i32)
        if lane == 0'i32:
          let outIdx = tok * cint(gridDim.x) + blkId
          cast[ptr UncheckedArray[cfloat]](partVal)[outIdx] = bv
          when wantTop2:
            cast[ptr UncheckedArray[cfloat]](partVal2)[outIdx] = bv2
          cast[ptr UncheckedArray[cint]](partIdx)[outIdx] = bi

  template defineArgmaxStage2Kernel(procName: untyped, wantTop2: static bool) =
    proc procName(
      resultOut: ptr cint, marginOut: ptr cfloat,
      partVal, partVal2: ptr cfloat, partIdx: ptr cint,
      nBlocks: cint
    ) {.hippoGlobal.} =
      ## Opt #156: Finalize multi-block argmax partials across 64 blocks/row into resultOut (+ optional marginOut).
      var sVal {.hippoShared.}: array[2, cfloat]
      when wantTop2:
        var sVal2 {.hippoShared.}: array[2, cfloat]
      var sIdx {.hippoShared.}: array[2, cint]
      let tok = cint(blockIdx.x)
      let tid = cint(threadIdx.x)
      let lane = tid and 31'i32
      let warpId = tid shr 5'i32
      let base = tok * nBlocks
      let pv = cast[ptr UncheckedArray[cfloat]](partVal)
      let pi = cast[ptr UncheckedArray[cint]](partIdx)
      when wantTop2:
        let pv2 = cast[ptr UncheckedArray[cfloat]](partVal2)

      var bv = if tid < nBlocks: pv[base + tid] else: -1e38'f32
      when wantTop2:
        var bv2 = if tid < nBlocks: pv2[base + tid] else: -1e38'f32
      var bi = if tid < nBlocks: pi[base + tid] else: 0x7FFFFFFF'i32

      template shflMerge(mask: static cint) =
        let ov = hippoShflXor(bv, mask)
        let oi = hippoShflXor(bi, mask)
        when wantTop2:
          let ov2 = hippoShflXor(bv2, mask)
        if ov > bv or (ov == bv and oi < bi):
          when wantTop2:
            let prev = bv
            bv2 = if prev > ov2: prev else: ov2
          bv = ov
          bi = oi
        else:
          when wantTop2:
            if ov > bv2:
              bv2 = ov

      shflMerge(16'i32); shflMerge(8'i32); shflMerge(4'i32); shflMerge(2'i32); shflMerge(1'i32)
      if lane == 0'i32:
        sVal[warpId] = bv
        when wantTop2:
          sVal2[warpId] = bv2
        sIdx[warpId] = bi
      hippoSyncthreads()

      if tid == 0'i32:
        var f1 = sVal[0]
        var fi = sIdx[0]
        when wantTop2:
          var f2 = sVal2[0]
        let o1 = sVal[1]
        let oi = sIdx[1]
        when wantTop2:
          let o2 = sVal2[1]
        if o1 > f1 or (o1 == f1 and oi < fi):
          when wantTop2:
            let prev = f1
            f2 = if prev > o2: prev else: o2
          f1 = o1
          fi = oi
        else:
          when wantTop2:
            if o1 > f2:
              f2 = o1
        cast[ptr UncheckedArray[cint]](resultOut)[tok] = fi
        when wantTop2:
          if marginOut != nil:
            cast[ptr UncheckedArray[cfloat]](marginOut)[tok] = f1 - f2

  defineArgmaxVec4Stage1Kernel(argmaxVec4Stage1Kernel, false)
  defineArgmaxVec4Stage1Kernel(argmaxVec4Top2Stage1Kernel, true)
  defineArgmaxStage2Kernel(argmaxStage2Kernel, false)
  defineArgmaxStage2Kernel(argmaxTop2Stage2Kernel, true)

proc argmaxKernel(resultOut: ptr cint, marginOut: ptr cfloat, logits: ptr cfloat, n: cint) {.hippoGlobal.} =
  var sVal {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sVal2 {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sIdx {.hippoShared.}: array[GpuBlockSize, cint]
  let tid = int(threadIdx.x)
  let arr = cast[ptr UncheckedArray[cfloat]](logits)
  var bestVal = -1e30'f32
  var bestVal2 = -1e30'f32
  var bestIdx = 0'i32
  var i = cint(tid)
  while i < n:
    let v = arr[i]
    if v > bestVal:
      bestVal2 = bestVal
      bestVal = v
      bestIdx = i
    elif v > bestVal2:
      bestVal2 = v
    i = i + GpuBlockSize.cint
  sVal[tid] = bestVal
  sVal2[tid] = bestVal2
  sIdx[tid] = bestIdx
  hippoSyncthreads()
  var stride = GpuBlockSize shr 1
  while stride > 0:
    if tid < stride:
      let ov1 = sVal[tid + stride]
      let ov2 = sVal2[tid + stride]
      if ov1 > sVal[tid]:
        let prev = sVal[tid]
        sVal2[tid] = if prev > ov2: prev else: ov2
        sVal[tid] = ov1
        sIdx[tid] = sIdx[tid + stride]
      elif ov1 > sVal2[tid]:
        sVal2[tid] = ov1
    hippoSyncthreads()
    stride = stride shr 1
  if tid == 0:
    resultOut[] = sIdx[0]
    if marginOut != nil:
      marginOut[] = sVal[0] - sVal2[0]

proc gpuArgmax*(resultBuf, logits: pointer, nElems: int, stream: HippoStream,
                marginOut: pointer = nil, scratchBuf: pointer = nil) =
  ## Compute argmax over logits[0 ..< nElems] into resultBuf[0] (and optional top1-top2 margin) on GPU.
  when HippoWarpSize >= 32:
    if scratchBuf != nil and nElems >= 8192 and (nElems and 3) == 0:
      let plane = ((ArgmaxBlocks * sizeof(float32) + 255) div 256) * 256
      var pv = scratchBuf
      var pv2 = cast[pointer](cast[uint](scratchBuf) + uint(plane))
      var pi = cast[pointer](cast[uint](scratchBuf) + uint(2 * plane))
      var lPtr = logits; var n = nElems.cint
      var rPtr = resultBuf; var mPtr = marginOut; var nb = ArgmaxBlocks.cint
      let g1 = newDim3(ArgmaxBlocks.uint32, 1'u32)
      let b1 = newDim3(GpuBlockSize.uint32)
      let g2 = newDim3(1'u32)
      let b2 = newDim3(ArgmaxBlocks.uint32)
      if marginOut != nil:
        hippoLaunchKernel(argmaxVec4Top2Stage1Kernel, gridDim = g1, blockDim = b1,
                          stream = stream, args = hippoArgs(pv, pv2, pi, lPtr, n))
        hippoLaunchKernel(argmaxTop2Stage2Kernel, gridDim = g2, blockDim = b2,
                          stream = stream, args = hippoArgs(rPtr, mPtr, pv, pv2, pi, nb))
      else:
        hippoLaunchKernel(argmaxVec4Stage1Kernel, gridDim = g1, blockDim = b1,
                          stream = stream, args = hippoArgs(pv, pv2, pi, lPtr, n))
        hippoLaunchKernel(argmaxStage2Kernel, gridDim = g2, blockDim = b2,
                          stream = stream, args = hippoArgs(rPtr, mPtr, pv, pv2, pi, nb))
      return
  let grid = newDim3(1'u32)
  let blk = newDim3(GpuBlockSize.uint32)
  var rPtr = resultBuf; var mPtr = marginOut; var lPtr = logits; var n = nElems.cint
  hippoLaunchKernel(argmaxKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(rPtr, mPtr, lPtr, n))

proc argmaxBatchKernel(resultOut: ptr cint, logits: ptr cfloat, n: cint) {.hippoGlobal.} =
  ## Compute per-token argmax over [seqLen, n] logits into resultOut[0 ..< seqLen].
  var sVal {.hippoShared.}: array[GpuBlockSize, cfloat]
  var sIdx {.hippoShared.}: array[GpuBlockSize, cint]
  let tok = cint(blockIdx.x)
  let tid = int(threadIdx.x)
  let arr = cast[ptr UncheckedArray[cfloat]](logits)
  let base = int64(tok) * int64(n)
  var bestVal = -1e30'f32
  var bestIdx = 0'i32
  var i = cint(tid)
  while i < n:
    let v = arr[base + int64(i)]
    if v > bestVal:
      bestVal = v
      bestIdx = i
    i = i + GpuBlockSize.cint
  sVal[tid] = bestVal
  sIdx[tid] = bestIdx
  hippoSyncthreads()
  var stride = GpuBlockSize shr 1
  while stride > 0:
    if tid < stride:
      if sVal[tid + stride] > sVal[tid]:
        sVal[tid] = sVal[tid + stride]
        sIdx[tid] = sIdx[tid + stride]
    hippoSyncthreads()
    stride = stride shr 1
  if tid == 0:
    cast[ptr UncheckedArray[cint]](resultOut)[tok] = sIdx[0]

proc gpuArgmaxBatch*(resultBuf, logits: pointer, nElems, seqLen: int, stream: HippoStream,
                     scratchBuf: pointer = nil) =
  ## Compute argmax for each of seqLen token rows in logits[seqLen, nElems] on GPU.
  when HippoWarpSize >= 32:
    if scratchBuf != nil and nElems >= 8192 and (nElems and 3) == 0:
      let plane = ((seqLen * ArgmaxBlocks * sizeof(float32) + 255) div 256) * 256
      var pv = scratchBuf
      var pv2 = cast[pointer](cast[uint](scratchBuf) + uint(plane))
      var pi = cast[pointer](cast[uint](scratchBuf) + uint(2 * plane))
      var lPtr = logits; var n = nElems.cint
      var rPtr = resultBuf; var mNil: pointer = nil; var nb = ArgmaxBlocks.cint
      hippoLaunchKernel(argmaxVec4Stage1Kernel,
                        gridDim = newDim3(ArgmaxBlocks.uint32, seqLen.uint32),
                        blockDim = newDim3(GpuBlockSize.uint32),
                        stream = stream, args = hippoArgs(pv, pv2, pi, lPtr, n))
      hippoLaunchKernel(argmaxStage2Kernel,
                        gridDim = newDim3(seqLen.uint32),
                        blockDim = newDim3(ArgmaxBlocks.uint32),
                        stream = stream, args = hippoArgs(rPtr, mNil, pv, pv2, pi, nb))
      return
  let grid = newDim3(seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var rPtr = resultBuf; var lPtr = logits; var n = nElems.cint
  hippoLaunchKernel(argmaxBatchKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(rPtr, lPtr, n))

proc extractLogitCandidatesBatchKernel(
  countsOut, idsOut: ptr int32, valsOut: ptr cfloat,
  logits: ptr cfloat, argmaxIds: ptr cint,
  nVocab, maxOut: cint, deltaCutoff: cfloat
) {.hippoGlobal.} =
  ## Extract all (id, logit) pairs within deltaCutoff of logits[argmaxIds[tok]] per token.
  let tok = cint(blockIdx.y)
  let tid = cint(blockIdx.x) * GpuBlockSize.cint + cint(threadIdx.x)
  let stride = cint(gridDim.x) * GpuBlockSize.cint
  let lArr = cast[ptr UncheckedArray[cfloat]](logits)
  let base = int64(tok) * int64(nVocab)
  let bestId = cast[ptr UncheckedArray[cint]](argmaxIds)[tok]
  let cutoff = lArr[base + int64(bestId)] - deltaCutoff
  let counts = cast[ptr UncheckedArray[int32]](countsOut)
  let outIds = cast[ptr UncheckedArray[int32]](idsOut)
  let outVals = cast[ptr UncheckedArray[cfloat]](valsOut)
  let outBase = tok * maxOut

  var i = tid
  while i < nVocab:
    let v = lArr[base + int64(i)]
    if v >= cutoff:
      let slot = hippoAtomicAdd(addr counts[tok], 1'i32)
      if slot < maxOut:
        outIds[outBase + slot] = int32(i)
        outVals[outBase + slot] = v
    i = i + stride

proc gpuExtractLogitCandidatesBatch*(countsOut, idsOut, valsOut, logits, argmaxIds: pointer,
                                     nVocab, seqLen, maxOut: int, deltaCutoff: float32,
                                     stream: HippoStream) =
  ## Compact all logits within deltaCutoff of per-token max into [seqLen, maxOut] buffers on GPU.
  hippoMemsetAsync(countsOut, 0, seqLen * sizeof(int32), stream)
  const FilterBlocks = 64
  let grid = newDim3(FilterBlocks.uint32, seqLen.uint32)
  let blk = newDim3(GpuBlockSize.uint32)
  var cPtr = countsOut; var iPtr = idsOut; var vPtr = valsOut
  var lPtr = logits; var aPtr = argmaxIds
  var nv = nVocab.cint; var mo = maxOut.cint; var dc = deltaCutoff.cfloat
  hippoLaunchKernel(extractLogitCandidatesBatchKernel, gridDim = grid, blockDim = blk,
                    stream = stream, args = hippoArgs(cPtr, iPtr, vPtr, lPtr, aPtr, nv, mo, dc))

const
  LogitHistBins* = 64
  LogitFilterBlocks* = 64

proc logitHistAndZBatchKernel(
  histOut: ptr int32, blockZOut: ptr cfloat,
  logits: ptr cfloat, argmaxIds: ptr cint,
  maxDeltas, invTemps: ptr cfloat, nVocab: cint
) {.hippoGlobal.} =
  ## Opt #156: Vectorized F32x4 64-bin per-row histogram (skipping d > maxD & bin-63 register-reduced) + optional Z.
  var sHist {.hippoShared.}: array[LogitHistBins, int32]
  when HippoWarpSize >= 32:
    var sZ {.hippoShared.}: array[8, cfloat]
  else:
    var sZ {.hippoShared.}: array[GpuBlockSize, cfloat]
  let tok = cint(blockIdx.y)
  let maxD = cast[ptr UncheckedArray[cfloat]](maxDeltas)[tok]
  if maxD < 0.0'f32:
    return
  let tid = cint(threadIdx.x)
  if tid < LogitHistBins.cint:
    sHist[tid] = 0'i32
  hippoSyncthreads()

  let invT = cast[ptr UncheckedArray[cfloat]](invTemps)[tok]
  let histCut = maxD + 1e-4'f32
  let lArr = cast[ptr UncheckedArray[cfloat]](logits)
  let base = int64(tok) * int64(nVocab)
  let bestId = cast[ptr UncheckedArray[cint]](argmaxIds)[tok]
  let rawMax = lArr[base + int64(bestId)]
  let stride = cint(gridDim.x) * GpuBlockSize.cint
  var localZ = 0.0'f32
  var localBin63 = 0'i32

  template procElem(v: cfloat) =
    var d = rawMax - v
    if d < 0.0'f32:
      d = 0.0'f32
    if d <= histCut:
      if d < 8.0'f32:
        discard hippoAtomicAdd(addr sHist[cint(d * 4.0'f32)], 1'i32)
      elif d < 23.5'f32:
        discard hippoAtomicAdd(addr sHist[32'i32 + cint((d - 8.0'f32) * 2.0'f32)], 1'i32)
      else:
        localBin63 = localBin63 + 1'i32
    if invT > 0.0'f32 and d <= 30.0'f32:
      localZ = localZ + hippoExpf(-d * invT)

  if (nVocab and 3'i32) == 0'i32:
    let nVec4 = nVocab shr 2'i32
    var vi = cint(blockIdx.x) * GpuBlockSize.cint + tid
    while vi < nVec4:
      let idx = vi shl 2'i32
      var v0, v1, v2, v3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr lArr[base + int64(idx)], v0, v1, v2, v3)
      else:
        v0 = lArr[base + int64(idx)]
        v1 = lArr[base + int64(idx + 1'i32)]
        v2 = lArr[base + int64(idx + 2'i32)]
        v3 = lArr[base + int64(idx + 3'i32)]
      procElem(v0)
      procElem(v1)
      procElem(v2)
      procElem(v3)
      vi = vi + stride
  else:
    var i = cint(blockIdx.x) * GpuBlockSize.cint + tid
    while i < nVocab:
      procElem(lArr[base + int64(i)])
      i = i + stride

  when HippoWarpSize >= 32:
    let lane = tid and 31'i32
    let warpId = tid shr 5'i32
    localBin63 = localBin63 + hippoShflXor(localBin63, 16'i32)
    localBin63 = localBin63 + hippoShflXor(localBin63, 8'i32)
    localBin63 = localBin63 + hippoShflXor(localBin63, 4'i32)
    localBin63 = localBin63 + hippoShflXor(localBin63, 2'i32)
    localBin63 = localBin63 + hippoShflXor(localBin63, 1'i32)
    if lane == 0'i32 and localBin63 > 0'i32:
      discard hippoAtomicAdd(addr sHist[63], localBin63)
    if invT > 0.0'f32:
      localZ = warpReduceSum(localZ)
      if lane == 0'i32:
        sZ[warpId] = localZ
    hippoSyncthreads()
    if invT > 0.0'f32 and warpId == 0'i32:
      var wz = if lane < 8'i32: sZ[lane] else: 0.0'f32
      wz = warpReduceSum(wz)
      if lane == 0'i32:
        cast[ptr UncheckedArray[cfloat]](blockZOut)[tok * LogitFilterBlocks.cint + cint(blockIdx.x)] = wz
  else:
    if localBin63 > 0'i32:
      discard hippoAtomicAdd(addr sHist[63], localBin63)
    if invT > 0.0'f32:
      sZ[tid] = localZ
    hippoSyncthreads()
    if invT > 0.0'f32:
      var rStride = GpuBlockSize.cint shr 1'i32
      while rStride > 0'i32:
        if tid < rStride:
          sZ[tid] = sZ[tid] + sZ[tid + rStride]
        hippoSyncthreads()
        rStride = rStride shr 1'i32
      if tid == 0'i32:
        cast[ptr UncheckedArray[cfloat]](blockZOut)[tok * LogitFilterBlocks.cint + cint(blockIdx.x)] = sZ[0]

  if tid < LogitHistBins.cint:
    let cnt = sHist[tid]
    if cnt > 0'i32:
      discard hippoAtomicAdd(addr cast[ptr UncheckedArray[int32]](histOut)[tok * LogitHistBins.cint + tid], cnt)

proc logitSelectCutoffBatchKernel(
  countsOut: ptr int32, chosenDeltas, totalZOut: ptr cfloat,
  histIn: ptr int32, blockZIn: ptr cfloat,
  wantMins: ptr int32, extraDeltas, maxDeltas, invTemps: ptr cfloat,
  maxOut: cint
) {.hippoGlobal.} =
  ## Choose an exact per-row non-overflowing delta cutoff from the 64-bin histogram, reduce totalZ, and zero countsOut.
  let tok = cint(blockIdx.x)
  cast[ptr UncheckedArray[int32]](countsOut)[tok] = 0'i32
  let maxD = cast[ptr UncheckedArray[cfloat]](maxDeltas)[tok]
  if maxD < 0.0'f32:
    cast[ptr UncheckedArray[cfloat]](chosenDeltas)[tok] = -1.0'f32
    cast[ptr UncheckedArray[cfloat]](totalZOut)[tok] = 0.0'f32
    return
  let hArr = cast[ptr UncheckedArray[int32]](histIn)
  let bzArr = cast[ptr UncheckedArray[cfloat]](blockZIn)
  let hBase = tok * LogitHistBins.cint
  let zBase = tok * LogitFilterBlocks.cint
  let invT = cast[ptr UncheckedArray[cfloat]](invTemps)[tok]

  var totZ = 0.0'f32
  if invT > 0.0'f32:
    for b in 0'i32 ..< LogitFilterBlocks.cint:
      totZ = totZ + bzArr[zBase + b]
  cast[ptr UncheckedArray[cfloat]](totalZOut)[tok] = totZ

  var cum {.noinit.}: array[LogitHistBins, int32]
  var running = 0'i32
  for b in 0'i32 ..< LogitHistBins.cint:
    running = running + hArr[hBase + b]
    cum[b] = running

  template binEdge(b: cint): cfloat =
    if b < 32'i32: cfloat(b + 1'i32) * 0.25'f32
    else: 8.0'f32 + cfloat(b - 31'i32) * 0.5'f32

  let wMin = cast[ptr UncheckedArray[int32]](wantMins)[tok]
  let eDelta = cast[ptr UncheckedArray[cfloat]](extraDeltas)[tok]
  var chosen = 0.0'f32
  if wMin > 0'i32:
    var bK = 62'i32
    for b in 0'i32 ..< 63'i32:
      if cum[b] >= wMin or binEdge(b) >= maxD - 1e-4'f32:
        bK = b
        break
    var targetD = binEdge(bK) + eDelta
    if targetD > maxD:
      targetD = maxD
    var bTarget = 62'i32
    for b in bK ..< 63'i32:
      if binEdge(b) >= targetD - 1e-4'f32:
        bTarget = b
        break
    var bUse = bTarget
    while bUse >= 0'i32 and cum[bUse] > maxOut:
      bUse = bUse - 1'i32
    if bUse < 0'i32:
      chosen = 0.0'f32
    elif binEdge(bUse) >= maxD - 1e-4'f32 or (bUse == 62'i32 and cum[63] <= maxOut):
      chosen = maxD
    else:
      chosen = binEdge(bUse)
  else:
    var bUse = -1'i32
    for b in 0'i32 ..< 63'i32:
      if cum[b] <= maxOut:
        bUse = b
        if binEdge(b) >= maxD - 1e-4'f32:
          break
      else:
        break
    if bUse < 0'i32:
      chosen = 0.0'f32
    elif binEdge(bUse) >= maxD - 1e-4'f32 or (bUse == 62'i32 and cum[63] <= maxOut):
      chosen = maxD
    else:
      chosen = binEdge(bUse)
  cast[ptr UncheckedArray[cfloat]](chosenDeltas)[tok] = chosen

proc extractLogitCandidatesPerRowKernel(
  countsOut, idsOut: ptr int32, valsOut: ptr cfloat,
  logits: ptr cfloat, argmaxIds: ptr cint,
  chosenDeltas: ptr cfloat, nVocab, maxOut: cint
) {.hippoGlobal.} =
  ## Opt #156: Vectorized F32x4 compaction of all (id, logit) pairs within per-row chosenDeltas[tok] of row max.
  let tok = cint(blockIdx.y)
  let delta = cast[ptr UncheckedArray[cfloat]](chosenDeltas)[tok]
  if delta < 0.0'f32:
    return
  let tid = cint(blockIdx.x) * GpuBlockSize.cint + cint(threadIdx.x)
  let stride = cint(gridDim.x) * GpuBlockSize.cint
  let lArr = cast[ptr UncheckedArray[cfloat]](logits)
  let base = int64(tok) * int64(nVocab)
  let bestId = cast[ptr UncheckedArray[cint]](argmaxIds)[tok]
  let cutoff = lArr[base + int64(bestId)] - delta
  let counts = cast[ptr UncheckedArray[int32]](countsOut)
  let outIds = cast[ptr UncheckedArray[int32]](idsOut)
  let outVals = cast[ptr UncheckedArray[cfloat]](valsOut)
  let outBase = tok * maxOut

  template emitElem(idx: cint, v: cfloat) =
    if v >= cutoff:
      let slot = hippoAtomicAdd(addr counts[tok], 1'i32)
      if slot < maxOut:
        outIds[outBase + slot] = int32(idx)
        outVals[outBase + slot] = v

  if (nVocab and 3'i32) == 0'i32:
    let nVec4 = nVocab shr 2'i32
    var vi = tid
    while vi < nVec4:
      let idx = vi shl 2'i32
      var v0, v1, v2, v3: cfloat
      when declared(hippoLoadF32x4):
        hippoLoadF32x4(addr lArr[base + int64(idx)], v0, v1, v2, v3)
      else:
        v0 = lArr[base + int64(idx)]
        v1 = lArr[base + int64(idx + 1'i32)]
        v2 = lArr[base + int64(idx + 2'i32)]
        v3 = lArr[base + int64(idx + 3'i32)]
      if v0 >= cutoff or v1 >= cutoff or v2 >= cutoff or v3 >= cutoff:
        emitElem(idx, v0)
        emitElem(idx + 1'i32, v1)
        emitElem(idx + 2'i32, v2)
        emitElem(idx + 3'i32, v3)
      vi = vi + stride
  else:
    var i = tid
    while i < nVocab:
      emitElem(i, lArr[base + int64(i)])
      i = i + stride

proc gpuExtractAdaptiveCandidatesBatch*(
  countsOut, idsOut, valsOut, chosenDeltasOut, totalZOut,
  histBuf, blockZBuf, wantMinsBuf, extraDeltasBuf, maxDeltasBuf, invTempsBuf,
  logits, argmaxIds: pointer,
  nVocab, seqLen, maxOut: int, stream: HippoStream
) =
  ## Single-shot adaptive GPU logit candidate compaction with per-row non-overflowing cutoffs and exact Z.
  hippoMemsetAsync(histBuf, 0, seqLen * LogitHistBins * sizeof(int32), stream)
  var hPtr = histBuf; var bzPtr = blockZBuf; var lPtr = logits; var aPtr = argmaxIds
  var wmPtr = wantMinsBuf; var edPtr = extraDeltasBuf; var mdPtr = maxDeltasBuf; var itPtr = invTempsBuf
  var cdPtr = chosenDeltasOut; var tzPtr = totalZOut
  var cPtr = countsOut; var iPtr = idsOut; var vPtr = valsOut
  var nv = nVocab.cint; var mo = maxOut.cint

  let gridScan = newDim3(LogitFilterBlocks.uint32, seqLen.uint32)
  let blkScan = newDim3(GpuBlockSize.uint32)
  hippoLaunchKernel(logitHistAndZBatchKernel, gridDim = gridScan, blockDim = blkScan,
                    stream = stream, args = hippoArgs(hPtr, bzPtr, lPtr, aPtr, mdPtr, itPtr, nv))
  hippoLaunchKernel(logitSelectCutoffBatchKernel, gridDim = newDim3(seqLen.uint32), blockDim = newDim3(1'u32),
                    stream = stream, args = hippoArgs(cPtr, cdPtr, tzPtr, hPtr, bzPtr, wmPtr, edPtr, mdPtr, itPtr, mo))
  hippoLaunchKernel(extractLogitCandidatesPerRowKernel, gridDim = gridScan, blockDim = blkScan,
                    stream = stream, args = hippoArgs(cPtr, iPtr, vPtr, lPtr, aPtr, cdPtr, nv, mo))

proc convertF32ToF16Vec4Kernel(dstF16: ptr uint64, srcF32: ptr cfloat, nVec4: cint) {.hippoGlobal.} =
  ## Vectorized float4 -> packed uint64 (4x FP16) conversion for prefill WMMA activation reuse.
  let idx = cint(blockIdx.x) * GpuBlockSize.cint + cint(threadIdx.x)
  if idx >= nVec4:
    return
  let s = cast[ptr UncheckedArray[cfloat]](srcF32)
  let d = cast[ptr UncheckedArray[uint64]](dstF16)
  let base = idx * 4'i32
  var v0, v1, v2, v3: cfloat
  when declared(hippoLoadF32x4):
    hippoLoadF32x4(addr s[base], v0, v1, v2, v3)
  else:
    v0 = s[base]; v1 = s[base + 1'i32]; v2 = s[base + 2'i32]; v3 = s[base + 3'i32]
  let h0 = uint64(hippoFloatToHalf(v0))
  let h1 = uint64(hippoFloatToHalf(v1))
  let h2 = uint64(hippoFloatToHalf(v2))
  let h3 = uint64(hippoFloatToHalf(v3))
  d[idx] = h0 or (h1 shl 16'u64) or (h2 shl 32'u64) or (h3 shl 48'u64)

proc convertF32ToF16ScalarKernel(dstF16: ptr uint16, srcF32: ptr cfloat, n: cint) {.hippoGlobal.} =
  ## Scalar float32 -> FP16 conversion fallback for non-4-aligned element counts.
  let idx = cint(blockIdx.x) * GpuBlockSize.cint + cint(threadIdx.x)
  if idx >= n:
    return
  cast[ptr UncheckedArray[uint16]](dstF16)[idx] =
    hippoFloatToHalf(cast[ptr UncheckedArray[cfloat]](srcF32)[idx])

proc gpuConvertF32ToF16*(dstF16, srcF32: pointer, nElems: int, stream: HippoStream) =
  ## Convert nElems FP32 activations into packed FP16 on GPU.
  if nElems <= 0:
    return
  var dPtr = dstF16; var sPtr = srcF32
  let blk = newDim3(GpuBlockSize.uint32)
  if (nElems and 3) == 0:
    let nv = nElems div 4
    var n = nv.cint
    let grid = newDim3(((nv + GpuBlockSize - 1) div GpuBlockSize).uint32)
    hippoLaunchKernel(convertF32ToF16Vec4Kernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, sPtr, n))
  else:
    var n = nElems.cint
    let grid = newDim3(((nElems + GpuBlockSize - 1) div GpuBlockSize).uint32)
    hippoLaunchKernel(convertF32ToF16ScalarKernel, gridDim = grid, blockDim = blk,
                      stream = stream, args = hippoArgs(dPtr, sPtr, n))
