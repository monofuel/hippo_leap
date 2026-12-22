## Fast numerical equivalence test comparing grouped/batched routed-MoE LoRA kernels
## (CSR tile-grouped prefill + grpMeta Tile32/Tile4 batched decode) against the unbatched reference.

import
  std/[math, random, strformat],
  hippo,
  ../src/hippo_leap/[model, quant],
  ../src/hippo_leap/gpu/[types, kernels_deltanet, kernels_lora, kernels_moe, kernels_norm, kernels_quant, kernels_qwen4]

proc buildCsrTiles(indices: seq[int32], nExperts, topK, seqLen, tileBn: int): tuple[
    counts, offsets, tiles, pairs: seq[int32], maxTiles: int] =
  ## Build exact moeBuildTilesKernel CSR metadata on host for equivalence verification.
  let total = seqLen * topK
  result.counts = newSeq[int32](nExperts)
  result.offsets = newSeq[int32](nExperts)
  result.pairs = newSeq[int32](total)
  for i in 0 ..< total:
    inc result.counts[indices[i]]
  result.maxTiles = total div tileBn + nExperts
  result.tiles = newSeq[int32](result.maxTiles)
  var cursor = newSeq[int32](nExperts)
  var running = 0'i32
  var nTiles = 0
  for e in 0 ..< nExperts:
    let c = result.counts[e]
    result.offsets[e] = running
    cursor[e] = running
    var ps = 0'i32
    while ps < c:
      result.tiles[nTiles] = (int32(e) shl 16'i32) or ps
      inc nTiles
      ps += int32(tileBn)
    running += c
  while nTiles < result.maxTiles:
    result.tiles[nTiles] = -1'i32
    inc nTiles
  for i in 0 ..< total:
    let e = int(indices[i])
    let pos = int(cursor[e])
    inc cursor[e]
    result.pairs[pos] = int32(((i div topK) shl 8) or (i mod topK))

proc buildGrpMeta(indices: seq[int32], nExperts, topK, seqLen, metaStride: int): tuple[
    meta: seq[int32], maxGroups: int] =
  ## Build exact Tile32 (stride=34) or Tile4 (stride=6) grpMeta with shared expert group(s) (expId=-1).
  let maxPerGrp = metaStride - 2
  var buckets = newSeq[seq[int32]](nExperts)
  for t in 0 ..< seqLen:
    for s in 0 ..< topK:
      let e = int(indices[t * topK + s])
      buckets[e].add(int32((t shl 8) or s))
  var groups: seq[tuple[e: int32, items: seq[int32]]]
  # Group 0..: shared expert chunks (expId = -1) matching Tile32 / Tile4 kernels.
  var t = 0
  while t < seqLen:
    var items: seq[int32]
    let chunk = min(maxPerGrp, seqLen - t)
    for dt in 0 ..< chunk:
      items.add(int32(((t + dt) shl 8) or topK))
    groups.add((-1'i32, items))
    t += chunk
  for e in 0 ..< nExperts:
    var off = 0
    while off < buckets[e].len:
      let chunk = min(maxPerGrp, buckets[e].len - off)
      groups.add((int32(e), buckets[e][off ..< off + chunk]))
      off += chunk
  result.maxGroups = groups.len + 4
  result.meta = newSeq[int32](1 + result.maxGroups * metaStride)
  result.meta[0] = int32(groups.len)
  for g, grp in groups:
    let mBase = 1 + g * metaStride
    result.meta[mBase] = grp.e
    result.meta[mBase + 1] = int32(grp.items.len)
    for k, ts in grp.items:
      result.meta[mBase + 2 + k] = ts

proc randF32(rng: var Rand, n: int, scale: float32): seq[float32] =
  ## Generate reproducible pseudo-random float32 values in [-scale, scale].
  result = newSeq[float32](n)
  for i in 0 ..< n:
    result[i] = float32(rng.rand(-1.0 .. 1.0)) * scale

proc packF16(src: seq[float32]): seq[uint16] =
  ## Convert float32 slice to IEEE-754 half-precision uint16 values.
  result = newSeq[uint16](src.len)
  for i, v in src:
    result[i] = quant.floatToHalf(v)

proc testCsrTileEquivalence(tileBn, seqLen, nExperts, topK, inDim, guOutDim, dnInDim, dnOutDim, rank: int,
                            scale: float32, xIsFp16: bool) =
  ## Verify CSR tile-grouped Gate+Up and Down LoRA match unbatched reference kernels.
  var rng = initRand(42 + tileBn * 7 + (if xIsFp16: 1 else: 0))
  let totalPairs = seqLen * topK
  var indices = newSeq[int32](totalPairs)
  var weights = newSeq[float32](totalPairs)
  for t in 0 ..< seqLen:
    var sumW = 0.0'f32
    for s in 0 ..< topK:
      # Skew expert routing so some experts exceed tileBn (>32 / >64), some have 1..17, and some have 0.
      let e = if s == 0: 0 elif s == 1: 1 else: int(rng.rand(0 ..< nExperts))
      indices[t * topK + s] = int32(e)
      let w = float32(rng.rand(0.05 .. 1.0))
      weights[t * topK + s] = w
      sumW += w
    for s in 0 ..< topK:
      weights[t * topK + s] /= sumW

  let xF32 = randF32(rng, seqLen * inDim, 0.5'f32)
  let xF16 = packF16(xF32)
  let xRefF32 = block:
    var v = newSeq[float32](xF32.len)
    for i in 0 ..< xF32.len:
      v[i] = if xIsFp16: quant.halfToFloat(xF16[i]) else: xF32[i]
    v
  let aGuF16 = packF16(randF32(rng, nExperts * rank * inDim, 0.25'f32))
  let bTGuF16 = packF16(randF32(rng, nExperts * rank * guOutDim, 0.25'f32))

  let csr = buildCsrTiles(indices, nExperts, topK, seqLen, tileBn)

  let dXRef = uploadGpuBuf(unsafeAddr xRefF32[0], xRefF32.len * sizeof(float32))
  let dXGrp = if xIsFp16:
    uploadGpuBuf(unsafeAddr xF16[0], xF16.len * sizeof(uint16))
  else:
    uploadGpuBuf(unsafeAddr xF32[0], xF32.len * sizeof(float32))
  let dAGu = uploadGpuBuf(unsafeAddr aGuF16[0], aGuF16.len * sizeof(uint16))
  let dBTGu = uploadGpuBuf(unsafeAddr bTGuF16[0], bTGuF16.len * sizeof(uint16))
  let dIdx = uploadGpuBuf(unsafeAddr indices[0], indices.len * sizeof(int32))
  let dW = uploadGpuBuf(unsafeAddr weights[0], weights.len * sizeof(float32))
  let dCounts = uploadGpuBuf(unsafeAddr csr.counts[0], csr.counts.len * sizeof(int32))
  let dOffsets = uploadGpuBuf(unsafeAddr csr.offsets[0], csr.offsets.len * sizeof(int32))
  let dTiles = uploadGpuBuf(unsafeAddr csr.tiles[0], csr.tiles.len * sizeof(int32))
  let dPairs = uploadGpuBuf(unsafeAddr csr.pairs[0], csr.pairs.len * sizeof(int32))
  let dTmp = allocGpuBuf(totalPairs * rank * sizeof(float32))
  let dOutRef = allocGpuBuf(totalPairs * guOutDim * sizeof(float32))
  let dOutGrp = allocGpuBuf(totalPairs * guOutDim * sizeof(float32))
  let dOutGrpF16 = allocGpuBuf(totalPairs * guOutDim * sizeof(uint16))

  gpuMoeLoraGateUpDelta(dOutRef.devPtr, dTmp.devPtr, dXRef.devPtr,
                        dAGu.devPtr, dBTGu.devPtr, dIdx.devPtr,
                        inDim, guOutDim, rank, topK, seqLen, scale)
  gpuMoeLoraGateUpDeltaGroupedTiles(dOutGrp.devPtr, dTmp.devPtr, dXGrp.devPtr,
                                    dAGu.devPtr, dBTGu.devPtr,
                                    dCounts.devPtr, dOffsets.devPtr, dTiles.devPtr, dPairs.devPtr,
                                    inDim, guOutDim, rank, tileBn, csr.maxTiles, scale,
                                    xIsFp16 = xIsFp16)
  gpuMoeLoraGateUpDeltaGroupedTiles(dOutGrpF16.devPtr, dTmp.devPtr, dXGrp.devPtr,
                                    dAGu.devPtr, dBTGu.devPtr,
                                    dCounts.devPtr, dOffsets.devPtr, dTiles.devPtr, dPairs.devPtr,
                                    inDim, guOutDim, rank, tileBn, csr.maxTiles, scale,
                                    xIsFp16 = xIsFp16, outIsFp16 = true)
  hippoSynchronize()

  var outRef = newSeq[float32](totalPairs * guOutDim)
  var outGrp = newSeq[float32](totalPairs * guOutDim)
  var outGrpF16 = newSeq[uint16](totalPairs * guOutDim)
  hippoMemcpy(addr outRef[0], dOutRef.devPtr, outRef.len * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr outGrp[0], dOutGrp.devPtr, outGrp.len * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr outGrpF16[0], dOutGrpF16.devPtr, outGrpF16.len * sizeof(uint16), HippoMemcpyDeviceToHost)

  var maxGuDiff = 0.0'f32
  var maxGuF16Diff = 0.0'f32
  for pos in 0 ..< totalPairs:
    let p = csr.pairs[pos]
    let pairIdx = int(p shr 8'i32) * topK + int(p and 0xFF'i32)
    for o in 0 ..< guOutDim:
      let diff = abs(outRef[pairIdx * guOutDim + o] - outGrp[pos * guOutDim + o])
      if diff > maxGuDiff:
        maxGuDiff = diff
      let f16Diff = abs(outRef[pairIdx * guOutDim + o] - quant.halfToFloat(outGrpF16[pos * guOutDim + o]))
      if f16Diff > maxGuF16Diff:
        maxGuF16Diff = f16Diff
  let tolCsr = if gpuSupportsWmma16(): 5e-2'f32 else: 1e-4'f32
  doAssert maxGuDiff < tolCsr, &"CSR GateUp mismatch (tileBn={tileBn}, xIsFp16={xIsFp16}): maxDiff={maxGuDiff}"
  doAssert maxGuF16Diff < 5e-2'f32, &"CSR GateUp F16 mismatch (tileBn={tileBn}, xIsFp16={xIsFp16}): maxDiff={maxGuF16Diff}"

  # Down LoRA equivalence: inter in pair order (ref) vs CSR order (grouped, FP16 or FP32).
  let interF32 = randF32(rng, totalPairs * dnInDim, 0.5'f32)
  let interF16 = packF16(interF32)
  var interRefF32 = newSeq[float32](totalPairs * dnInDim)
  var interCsrF16 = newSeq[uint16](totalPairs * dnInDim)
  var interCsrF32 = newSeq[float32](totalPairs * dnInDim)
  for pos in 0 ..< totalPairs:
    let p = csr.pairs[pos]
    let pairIdx = int(p shr 8'i32) * topK + int(p and 0xFF'i32)
    for c in 0 ..< dnInDim:
      let v16 = interF16[pairIdx * dnInDim + c]
      let v32 = if xIsFp16: quant.halfToFloat(v16) else: interF32[pairIdx * dnInDim + c]
      interRefF32[pairIdx * dnInDim + c] = v32
      interCsrF16[pos * dnInDim + c] = v16
      interCsrF32[pos * dnInDim + c] = v32

  let aDnF16 = packF16(randF32(rng, nExperts * rank * dnInDim, 0.25'f32))
  let bTDnF16 = packF16(randF32(rng, nExperts * rank * dnOutDim, 0.25'f32))
  let baseY = randF32(rng, seqLen * dnOutDim, 1.0'f32)

  let dInterRef = uploadGpuBuf(unsafeAddr interRefF32[0], interRefF32.len * sizeof(float32))
  let dInterCsr = if xIsFp16:
    uploadGpuBuf(unsafeAddr interCsrF16[0], interCsrF16.len * sizeof(uint16))
  else:
    uploadGpuBuf(unsafeAddr interCsrF32[0], interCsrF32.len * sizeof(float32))
  let dADn = uploadGpuBuf(unsafeAddr aDnF16[0], aDnF16.len * sizeof(uint16))
  let dBTDn = uploadGpuBuf(unsafeAddr bTDnF16[0], bTDnF16.len * sizeof(uint16))
  let dYRef = uploadGpuBuf(unsafeAddr baseY[0], baseY.len * sizeof(float32))
  let dYGrp = uploadGpuBuf(unsafeAddr baseY[0], baseY.len * sizeof(float32))
  var pairInitBf16 = newSeq[uint16](totalPairs * dnOutDim)
  for t in 0 ..< seqLen:
    for s in 0 ..< topK:
      let pBase = (t * topK + s) * dnOutDim
      for o in 0 ..< dnOutDim:
        let v = if s == 0: baseY[t * dnOutDim + o] else: 0.0'f32
        let u = cast[uint32](v)
        pairInitBf16[pBase + o] = uint16((u + 0x7FFF'u32 + ((u shr 16'u32) and 1'u32)) shr 16'u32)
  let dPairGrp = uploadGpuBuf(unsafeAddr pairInitBf16[0], pairInitBf16.len * sizeof(uint16))

  gpuMoeLoraDownAdd(dYRef.devPtr, dTmp.devPtr, dInterRef.devPtr,
                    dADn.devPtr, dBTDn.devPtr, dIdx.devPtr, dW.devPtr,
                    dnInDim, dnOutDim, rank, topK, seqLen, scale)
  gpuMoeLoraDownAddGroupedTiles(dYGrp.devPtr, dTmp.devPtr, dInterCsr.devPtr,
                                dADn.devPtr, dBTDn.devPtr,
                                dCounts.devPtr, dOffsets.devPtr, dTiles.devPtr, dPairs.devPtr,
                                dW.devPtr, dnInDim, dnOutDim, rank, topK, tileBn, csr.maxTiles,
                                scale, interIsFp16 = xIsFp16)
  gpuMoeLoraDownAddPairsGroupedTiles(dPairGrp.devPtr, dTmp.devPtr, dInterCsr.devPtr,
                                     dADn.devPtr, dBTDn.devPtr,
                                     dCounts.devPtr, dOffsets.devPtr, dTiles.devPtr, dPairs.devPtr,
                                     dW.devPtr, dnInDim, dnOutDim, rank, topK, tileBn, csr.maxTiles,
                                     scale, interIsFp16 = xIsFp16)
  hippoSynchronize()

  var yRef = newSeq[float32](seqLen * dnOutDim)
  var yGrp = newSeq[float32](seqLen * dnOutDim)
  var pairOutH = newSeq[uint16](totalPairs * dnOutDim)
  hippoMemcpy(addr yRef[0], dYRef.devPtr, yRef.len * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr yGrp[0], dYGrp.devPtr, yGrp.len * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr pairOutH[0], dPairGrp.devPtr, pairOutH.len * sizeof(uint16), HippoMemcpyDeviceToHost)

  var maxDnDiff = 0.0'f32
  var maxPairDiff = 0.0'f32
  for t in 0 ..< seqLen:
    for o in 0 ..< dnOutDim:
      let i = t * dnOutDim + o
      let diff = abs(yRef[i] - yGrp[i])
      if diff > maxDnDiff:
        maxDnDiff = diff
      var pairSum = 0.0'f32
      for s in 0 ..< topK:
        let b16 = pairOutH[(t * topK + s) * dnOutDim + o]
        pairSum += cast[float32](uint32(b16) shl 16'u32)
      let pDiff = abs(yRef[i] - pairSum)
      if pDiff > maxPairDiff:
        maxPairDiff = pDiff
  doAssert maxDnDiff < tolCsr, &"CSR Down mismatch (tileBn={tileBn}, xIsFp16={xIsFp16}): maxDiff={maxDnDiff}"
  doAssert maxPairDiff < 5e-2'f32, &"CSR PairOut BF16 Down mismatch (tileBn={tileBn}, xIsFp16={xIsFp16}): maxDiff={maxPairDiff}"
  echo &"PASS CSR tileBn={tileBn} xIsFp16={xIsFp16}: guMaxDiff={maxGuDiff:.2e}, dnMaxDiff={maxDnDiff:.2e}, pairMaxDiff={maxPairDiff:.2e}"

proc testGrpMetaEquivalence(metaStride, seqLen, nExperts, topK, inDim, guOutDim, dnInDim, dnOutDim, rank: int,
                            scale: float32, useFp16: bool) =
  ## Verify grpMeta (Tile32 stride=34 / Tile4 stride=6) Gate+Up and Down LoRA match unbatched reference.
  var rng = initRand(99 + metaStride * 13 + (if useFp16: 1 else: 0))
  let totalPairs = seqLen * topK
  var indices = newSeq[int32](totalPairs)
  var weights = newSeq[float32](totalPairs)
  var weightsWithSh = newSeq[float32](seqLen * (topK + 1))
  for t in 0 ..< seqLen:
    var sumW = 0.0'f32
    for s in 0 ..< topK:
      let e = if s == 0: 0 else: int(rng.rand(0 ..< nExperts))
      indices[t * topK + s] = int32(e)
      let w = float32(rng.rand(0.05 .. 1.0))
      weights[t * topK + s] = w
      sumW += w
    for s in 0 ..< topK:
      weights[t * topK + s] /= sumW
      weightsWithSh[t * (topK + 1) + s] = weights[t * topK + s]
    weightsWithSh[t * (topK + 1) + topK] = 0.77'f32

  let xF32 = randF32(rng, seqLen * inDim, 0.5'f32)
  let xF16 = packF16(xF32)
  var xRefF32 = newSeq[float32](xF32.len)
  for i in 0 ..< xF32.len:
    xRefF32[i] = if useFp16: quant.halfToFloat(xF16[i]) else: xF32[i]

  let aGuF16 = packF16(randF32(rng, nExperts * rank * inDim, 0.25'f32))
  let bTGuF16 = packF16(randF32(rng, nExperts * rank * guOutDim, 0.25'f32))
  let gm = buildGrpMeta(indices, nExperts, topK, seqLen, metaStride)

  let dXRef = uploadGpuBuf(unsafeAddr xRefF32[0], xRefF32.len * sizeof(float32))
  let dXGrp = if useFp16:
    uploadGpuBuf(unsafeAddr xF16[0], xF16.len * sizeof(uint16))
  else:
    uploadGpuBuf(unsafeAddr xF32[0], xF32.len * sizeof(float32))
  let dAGu = uploadGpuBuf(unsafeAddr aGuF16[0], aGuF16.len * sizeof(uint16))
  let dBTGu = uploadGpuBuf(unsafeAddr bTGuF16[0], bTGuF16.len * sizeof(uint16))
  let dIdx = uploadGpuBuf(unsafeAddr indices[0], indices.len * sizeof(int32))
  let dW = uploadGpuBuf(unsafeAddr weights[0], weights.len * sizeof(float32))
  let dWSh = uploadGpuBuf(unsafeAddr weightsWithSh[0], weightsWithSh.len * sizeof(float32))
  let dMeta = uploadGpuBuf(unsafeAddr gm.meta[0], gm.meta.len * sizeof(int32))
  let dTmp = allocGpuBuf(totalPairs * rank * sizeof(float32))
  let dOutRef = allocGpuBuf(totalPairs * guOutDim * sizeof(float32))
  let dOutGrp = allocGpuBuf(totalPairs * guOutDim * sizeof(float32))

  gpuMoeLoraGateUpDelta(dOutRef.devPtr, dTmp.devPtr, dXRef.devPtr,
                        dAGu.devPtr, dBTGu.devPtr, dIdx.devPtr,
                        inDim, guOutDim, rank, topK, seqLen, scale)
  gpuMoeLoraGateUpDeltaGroupedMeta(dOutGrp.devPtr, dTmp.devPtr, dXGrp.devPtr,
                                   dAGu.devPtr, dBTGu.devPtr, dMeta.devPtr,
                                   inDim, guOutDim, rank, topK, metaStride, gm.maxGroups,
                                   scale, xIsFp16 = useFp16)
  hippoSynchronize()

  var outRef = newSeq[float32](totalPairs * guOutDim)
  var outGrp = newSeq[float32](totalPairs * guOutDim)
  hippoMemcpy(addr outRef[0], dOutRef.devPtr, outRef.len * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr outGrp[0], dOutGrp.devPtr, outGrp.len * sizeof(float32), HippoMemcpyDeviceToHost)

  var maxGuDiff = 0.0'f32
  for i in 0 ..< outRef.len:
    let diff = abs(outRef[i] - outGrp[i])
    if diff > maxGuDiff:
      maxGuDiff = diff
  doAssert maxGuDiff < 1e-4'f32, &"grpMeta GateUp mismatch (stride={metaStride}, useFp16={useFp16}): maxDiff={maxGuDiff}"

  # Down LoRA with (topK+1) inter & weight stride (matching GroupedTile32/Tile4WithSh layout).
  let interF32 = randF32(rng, totalPairs * dnInDim, 0.5'f32)
  let interF16 = packF16(interF32)
  var interRefF32 = newSeq[float32](totalPairs * dnInDim)
  var interShF16 = newSeq[uint16](seqLen * (topK + 1) * dnInDim)
  var interShF32 = newSeq[float32](seqLen * (topK + 1) * dnInDim)
  for t in 0 ..< seqLen:
    for s in 0 ..< topK:
      let pIdx = t * topK + s
      let shIdx = t * (topK + 1) + s
      for c in 0 ..< dnInDim:
        let v16 = interF16[pIdx * dnInDim + c]
        let v32 = if useFp16: quant.halfToFloat(v16) else: interF32[pIdx * dnInDim + c]
        interRefF32[pIdx * dnInDim + c] = v32
        interShF16[shIdx * dnInDim + c] = v16
        interShF32[shIdx * dnInDim + c] = v32

  let aDnF16 = packF16(randF32(rng, nExperts * rank * dnInDim, 0.25'f32))
  let bTDnF16 = packF16(randF32(rng, nExperts * rank * dnOutDim, 0.25'f32))
  let baseY = randF32(rng, seqLen * dnOutDim, 1.0'f32)

  let dInterRef = uploadGpuBuf(unsafeAddr interRefF32[0], interRefF32.len * sizeof(float32))
  let dInterSh = if useFp16:
    uploadGpuBuf(unsafeAddr interShF16[0], interShF16.len * sizeof(uint16))
  else:
    uploadGpuBuf(unsafeAddr interShF32[0], interShF32.len * sizeof(float32))
  let dADn = uploadGpuBuf(unsafeAddr aDnF16[0], aDnF16.len * sizeof(uint16))
  let dBTDn = uploadGpuBuf(unsafeAddr bTDnF16[0], bTDnF16.len * sizeof(uint16))
  let dYRef = uploadGpuBuf(unsafeAddr baseY[0], baseY.len * sizeof(float32))
  let dYGrp = uploadGpuBuf(unsafeAddr baseY[0], baseY.len * sizeof(float32))

  gpuMoeLoraDownAdd(dYRef.devPtr, dTmp.devPtr, dInterRef.devPtr,
                    dADn.devPtr, dBTDn.devPtr, dIdx.devPtr, dW.devPtr,
                    dnInDim, dnOutDim, rank, topK, seqLen, scale)
  gpuMoeLoraDownAddGroupedMeta(dYGrp.devPtr, dTmp.devPtr, dInterSh.devPtr,
                               dADn.devPtr, dBTDn.devPtr, dMeta.devPtr, dWSh.devPtr,
                               dnInDim, dnOutDim, rank, topK,
                               weightStride = topK + 1, interSlotStride = topK + 1,
                               metaStride = metaStride, maxGroups = gm.maxGroups,
                               scale = scale, interIsFp16 = useFp16)
  hippoSynchronize()

  var yRef = newSeq[float32](seqLen * dnOutDim)
  var yGrp = newSeq[float32](seqLen * dnOutDim)
  hippoMemcpy(addr yRef[0], dYRef.devPtr, yRef.len * sizeof(float32), HippoMemcpyDeviceToHost)
  hippoMemcpy(addr yGrp[0], dYGrp.devPtr, yGrp.len * sizeof(float32), HippoMemcpyDeviceToHost)

  var maxDnDiff = 0.0'f32
  for i in 0 ..< yRef.len:
    let diff = abs(yRef[i] - yGrp[i])
    if diff > maxDnDiff:
      maxDnDiff = diff
  doAssert maxDnDiff < 1e-4'f32, &"grpMeta Down mismatch (stride={metaStride}, useFp16={useFp16}): maxDiff={maxDnDiff}"
  echo &"PASS grpMeta stride={metaStride} useFp16={useFp16}: guMaxDiff={maxGuDiff:.2e}, dnMaxDiff={maxDnDiff:.2e}"

proc makeFakeQuant(qType: int32, nBytes, seed: int): seq[uint8] =
  ## Build valid synthetic Q4_K / Q6_K quantized blocks with small scales for stable numerical testing.
  let blkBytes = if qType == GgmlTypeQ4K: 144 else: 210
  result = newSeq[uint8](nBytes)
  for b in 0 ..< (nBytes div blkBytes):
    let o = b * blkBytes
    let d16 = quant.floatToHalf(0.008'f32 * float32(1 + ((b + seed) and 3)))
    if qType == GgmlTypeQ4K:
      let m16 = quant.floatToHalf(0.004'f32 * float32(1 + ((b + seed) and 3)))
      result[o + 0] = uint8(d16 and 0xFF'u16); result[o + 1] = uint8(d16 shr 8)
      result[o + 2] = uint8(m16 and 0xFF'u16); result[o + 3] = uint8(m16 shr 8)
      for j in 0 ..< 12:
        result[o + 4 + j] = uint8(((b * 7 + seed * 11 + j * 5) and 0x1F) + 1)
      for j in 0 ..< 128:
        result[o + 16 + j] = uint8((b * 13 + seed * 3 + j * 17) and 0xFF)
    else:
      # Q6_K: 128 ql + 64 qh + 16 scales + 2 d
      for j in 0 ..< 128:
        result[o + j] = uint8((b * 11 + seed * 5 + j * 13) and 0xFF)
      for j in 0 ..< 64:
        result[o + 128 + j] = uint8((b * 7 + seed * 3 + j * 19) and 0xFF)
      for j in 0 ..< 16:
        result[o + 192 + j] = cast[uint8](int8(((b + seed + j) mod 7) - 3))
      result[o + 208] = uint8(d16 and 0xFF'u16); result[o + 209] = uint8(d16 shr 8)

proc testFullMoeLayerParity() =
  ## End-to-end Q4_K gate/up + Q6_K down + routed-MoE LoRA parity across Prefill Flat32/Flat64, Tile32, and Tile4.
  when HasWmma16:
    if not gpuSupportsWmma16():
      return
    const
      NExperts = 8
      TopK = 4
      NEmb = 512
      ExpFfn = 512
      Rank = 8
    var rng = initRand(2026)
    let guSliceBytes = ExpFfn * (NEmb div 256) * 144
    let dnSliceBytes = NEmb * (ExpFfn div 256) * 210
    let wGateBytes = makeFakeQuant(GgmlTypeQ4K, NExperts * guSliceBytes, 1)
    let wUpBytes = makeFakeQuant(GgmlTypeQ4K, NExperts * guSliceBytes, 2)
    let wDnBytes = makeFakeQuant(GgmlTypeQ6K, NExperts * dnSliceBytes, 3)
    let wShGateBytes = makeFakeQuant(GgmlTypeQ4K, guSliceBytes, 4)
    let wShUpBytes = makeFakeQuant(GgmlTypeQ4K, guSliceBytes, 5)
    let wShDnBytes = makeFakeQuant(GgmlTypeQ6K, dnSliceBytes, 6)

    let matGate = GpuQuantMatrix(buf: uploadGpuBuf(unsafeAddr wGateBytes[0], wGateBytes.len),
                                 nCols: NEmb, nRows: ExpFfn, qType: int32(GgmlTypeQ4K),
                                 sliceBytes: guSliceBytes, nSlices: NExperts)
    let matUp = GpuQuantMatrix(buf: uploadGpuBuf(unsafeAddr wUpBytes[0], wUpBytes.len),
                               nCols: NEmb, nRows: ExpFfn, qType: int32(GgmlTypeQ4K),
                               sliceBytes: guSliceBytes, nSlices: NExperts)
    let matDn = GpuQuantMatrix(buf: uploadGpuBuf(unsafeAddr wDnBytes[0], wDnBytes.len),
                               nCols: ExpFfn, nRows: NEmb, qType: int32(GgmlTypeQ6K),
                               sliceBytes: dnSliceBytes, nSlices: NExperts)
    let matShGate = GpuQuantMatrix(buf: uploadGpuBuf(unsafeAddr wShGateBytes[0], wShGateBytes.len),
                                   nCols: NEmb, nRows: ExpFfn, qType: int32(GgmlTypeQ4K),
                                   sliceBytes: guSliceBytes, nSlices: 1)
    let matShUp = GpuQuantMatrix(buf: uploadGpuBuf(unsafeAddr wShUpBytes[0], wShUpBytes.len),
                                 nCols: NEmb, nRows: ExpFfn, qType: int32(GgmlTypeQ4K),
                                 sliceBytes: guSliceBytes, nSlices: 1)
    let matShDn = GpuQuantMatrix(buf: uploadGpuBuf(unsafeAddr wShDnBytes[0], wShDnBytes.len),
                                 nCols: ExpFfn, nRows: NEmb, qType: int32(GgmlTypeQ6K),
                                 sliceBytes: dnSliceBytes, nSlices: 1)

    let aGuF16 = packF16(randF32(rng, NExperts * Rank * NEmb, 0.08'f32))
    let bTGuF16 = packF16(randF32(rng, NExperts * Rank * (2 * ExpFfn), 0.08'f32))
    let aDnF16 = packF16(randF32(rng, NExperts * Rank * ExpFfn, 0.08'f32))
    let bTDnF16 = packF16(randF32(rng, NExperts * Rank * NEmb, 0.08'f32))
    let bankGu = GpuMoeLoraBank(
      a: uploadGpuBuf(unsafeAddr aGuF16[0], aGuF16.len * sizeof(uint16)),
      bT: uploadGpuBuf(unsafeAddr bTGuF16[0], bTGuF16.len * sizeof(uint16)),
      nExperts: NExperts, inDim: NEmb, outDim: 2 * ExpFfn, rank: Rank, scale: 1.7'f32,
    )
    let bankDn = GpuMoeLoraBank(
      a: uploadGpuBuf(unsafeAddr aDnF16[0], aDnF16.len * sizeof(uint16)),
      bT: uploadGpuBuf(unsafeAddr bTDnF16[0], bTDnF16.len * sizeof(uint16)),
      nExperts: NExperts, inDim: ExpFfn, outDim: NEmb, rank: Rank, scale: 1.7'f32,
    )

    # 1. Full gpuMoePrefillGrouped (Flat32 at seqLen=32 & Flat64 at seqLen=96) vs unbatched reference.
    for seqLen in [32, 96]:
      if seqLen < 64 and not gpuSupportsSmallWmma16():
        continue
      let totalPairs = seqLen * TopK
      var indices = newSeq[int32](totalPairs)
      var weights = newSeq[float32](totalPairs)
      for t in 0 ..< seqLen:
        var sumW = 0.0'f32
        for s in 0 ..< TopK:
          indices[t * TopK + s] = int32((t * 3 + s * 2) mod NExperts)
          let w = float32(rng.rand(0.1 .. 1.0))
          weights[t * TopK + s] = w
          sumW += w
        for s in 0 ..< TopK:
          weights[t * TopK + s] /= sumW
      let xF32 = randF32(rng, seqLen * NEmb, 0.3'f32)
      let xF16 = packF16(xF32)
      var xF16Ref = newSeq[float32](xF32.len)
      for i in 0 ..< xF32.len:
        xF16Ref[i] = quant.halfToFloat(xF16[i])

      let dXRef = uploadGpuBuf(unsafeAddr xF16Ref[0], xF16Ref.len * sizeof(float32))
      let dXF16 = uploadGpuBuf(unsafeAddr xF16[0], xF16.len * sizeof(uint16))
      let dIdx = uploadGpuBuf(unsafeAddr indices[0], indices.len * sizeof(int32))
      let dW = uploadGpuBuf(unsafeAddr weights[0], weights.len * sizeof(float32))
      let dTmp = allocGpuBuf(totalPairs * Rank * sizeof(float32))
      let dGuDelta = allocGpuBuf(totalPairs * (2 * ExpFfn) * sizeof(float32))
      let dInterRef = allocGpuBuf(totalPairs * ExpFfn * sizeof(float32))
      let dInterGrp = allocGpuBuf(totalPairs * ExpFfn * sizeof(float32))
      let dOutRef = allocGpuBuf(seqLen * NEmb * sizeof(float32))
      let dOutGrp = allocGpuBuf(seqLen * NEmb * sizeof(float32))
      let dCounts = allocGpuBuf(NExperts * sizeof(int32))
      let dOffsets = allocGpuBuf(NExperts * sizeof(int32))
      let dActive = allocGpuBuf((totalPairs + NExperts) * sizeof(int32))
      let dPairs = allocGpuBuf(totalPairs * sizeof(int32))
      let dPairOut = allocGpuBuf(totalPairs * NEmb * sizeof(float32))

      # Reference: unbatched Gate+Up+LoRA -> unbatched Down -> unbatched Down LoRA.
      gpuMoeLoraGateUpDelta(dGuDelta.devPtr, dTmp.devPtr, dXRef.devPtr,
                            bankGu.a.devPtr, bankGu.bT.devPtr, dIdx.devPtr,
                            bankGu.inDim, bankGu.outDim, bankGu.rank, TopK, seqLen, bankGu.scale)
      gpuMoeGateUpSilu(dInterRef.devPtr, dXRef.devPtr, dIdx.devPtr,
                       matGate, matUp, TopK, seqLen, nil, dGateUp = dGuDelta.devPtr)
      gpuMoeDownSum(dOutRef.devPtr, dInterRef.devPtr, dIdx.devPtr, dW.devPtr,
                    matDn, TopK, seqLen, nil)
      gpuMoeLoraDownAdd(dOutRef.devPtr, dTmp.devPtr, dInterRef.devPtr,
                        bankDn.a.devPtr, bankDn.bT.devPtr, dIdx.devPtr, dW.devPtr,
                        bankDn.inDim, bankDn.outDim, bankDn.rank, TopK, seqLen, bankDn.scale)

      # Grouped prefill: WMMA Flat32/Flat64 + CSR grouped LoRA.
      let ok = gpuMoePrefillGrouped(dOutGrp.devPtr, dInterGrp.devPtr, dXRef.devPtr,
                                    dIdx.devPtr, dW.devPtr,
                                    dCounts.devPtr, dOffsets.devPtr, dActive.devPtr, dPairs.devPtr,
                                    matGate, matUp, matDn, NExperts, TopK, seqLen, nil,
                                    pairOutBuf = dPairOut.devPtr, pairOutBytes = dPairOut.sizeBytes,
                                    activeBufBytes = dActive.sizeBytes, xFp16 = dXF16.devPtr,
                                    moeGu = bankGu, moeDown = bankDn,
                                    loraTmp = dTmp.devPtr, loraGuDelta = dGuDelta.devPtr)
      doAssert ok, &"gpuMoePrefillGrouped returned false for seqLen={seqLen}"
      hippoSynchronize()

      var refH = newSeq[float32](seqLen * NEmb)
      var grpH = newSeq[float32](seqLen * NEmb)
      hippoMemcpy(addr refH[0], dOutRef.devPtr, refH.len * sizeof(float32), HippoMemcpyDeviceToHost)
      hippoMemcpy(addr grpH[0], dOutGrp.devPtr, grpH.len * sizeof(float32), HippoMemcpyDeviceToHost)
      var maxDiff = 0.0'f32
      var maxAbs = 0.0'f32
      for i in 0 ..< refH.len:
        let d = abs(refH[i] - grpH[i])
        if d > maxDiff: maxDiff = d
        if abs(refH[i]) > maxAbs: maxAbs = abs(refH[i])
      # FP16 WMMA inter + BF16 pairOut vs FP32 unbatched reference: expect tight ~1% relative tolerance.
      doAssert maxDiff < max(0.05'f32, maxAbs * 0.02'f32),
        &"Full Prefill MoE+LoRA parity failed (seqLen={seqLen}): maxDiff={maxDiff}, maxAbs={maxAbs}"
      echo &"PASS Full Prefill MoE+LoRA seqLen={seqLen}: maxDiff={maxDiff:.4e} (maxAbs={maxAbs:.4e})"

    # Create shared-expert LoRA adapters (shGate, shUp, shDown) for Opt #136 combined Routed+Shared LoRA tests.
    const ShRank = 16
    let shGA = packF16(randF32(rng, ShRank * NEmb, 0.3'f32))
    let shGBT = packF16(randF32(rng, ShRank * ExpFfn, 0.3'f32))
    let shUA = packF16(randF32(rng, ShRank * NEmb, 0.3'f32))
    let shUBT = packF16(randF32(rng, ShRank * ExpFfn, 0.3'f32))
    let shDA = packF16(randF32(rng, ShRank * ExpFfn, 0.3'f32))
    let shDBT = packF16(randF32(rng, ShRank * NEmb, 0.3'f32))
    let dShGA = uploadGpuBuf(unsafeAddr shGA[0], shGA.len * sizeof(uint16))
    let dShGBT = uploadGpuBuf(unsafeAddr shGBT[0], shGBT.len * sizeof(uint16))
    let dShUA = uploadGpuBuf(unsafeAddr shUA[0], shUA.len * sizeof(uint16))
    let dShUBT = uploadGpuBuf(unsafeAddr shUBT[0], shUBT.len * sizeof(uint16))
    let dShDA = uploadGpuBuf(unsafeAddr shDA[0], shDA.len * sizeof(uint16))
    let dShDBT = uploadGpuBuf(unsafeAddr shDBT[0], shDBT.len * sizeof(uint16))
    const ShScaleG = 1.25'f32
    const ShScaleU = 1.5'f32
    const ShScaleD = 1.75'f32

    # 2. Full GroupedTile32WmmaWithSh (seqLen=16) & GroupedTile4WithSh (seqLen=4) with Routed+Shared LoRA.
    for cfg in [(16, 34, true), (4, 6, false)]:
      let seqLen = cfg[0]
      let metaStride = cfg[1]
      let useTile32 = cfg[2]
      let totalPairs = seqLen * TopK
      var indices = newSeq[int32](totalPairs)
      var weights = newSeq[float32](totalPairs)
      var weightsSh = newSeq[float32](seqLen * (TopK + 1))
      for t in 0 ..< seqLen:
        var sumW = 0.0'f32
        for s in 0 ..< TopK:
          indices[t * TopK + s] = int32((t * 3 + s * 2) mod NExperts)
          let w = float32(rng.rand(0.1 .. 1.0))
          weights[t * TopK + s] = w
          sumW += w
        for s in 0 ..< TopK:
          weights[t * TopK + s] /= sumW
          weightsSh[t * (TopK + 1) + s] = weights[t * TopK + s]
        weightsSh[t * (TopK + 1) + TopK] = 0.5'f32
      let gm = buildGrpMeta(indices, NExperts, TopK, seqLen, metaStride)
      let xF32 = randF32(rng, seqLen * NEmb, 0.3'f32)
      let xF16 = packF16(xF32)
      var xRef = newSeq[float32](xF32.len)
      for i in 0 ..< xF32.len:
        xRef[i] = if useTile32: quant.halfToFloat(xF16[i]) else: xF32[i]

      let dXRef = uploadGpuBuf(unsafeAddr xRef[0], xRef.len * sizeof(float32))
      let dXF16 = uploadGpuBuf(unsafeAddr xF16[0], xF16.len * sizeof(uint16))
      let dIdx = uploadGpuBuf(unsafeAddr indices[0], indices.len * sizeof(int32))
      let dW = uploadGpuBuf(unsafeAddr weights[0], weights.len * sizeof(float32))
      let dWSh = uploadGpuBuf(unsafeAddr weightsSh[0], weightsSh.len * sizeof(float32))
      let dMeta = uploadGpuBuf(unsafeAddr gm.meta[0], gm.meta.len * sizeof(int32))
      let dTmp = allocGpuBuf(max(totalPairs * Rank, seqLen * 2 * ShRank) * sizeof(float32))
      let dGuDelta = allocGpuBuf(totalPairs * (2 * ExpFfn) * sizeof(float32))
      let dShGuDelta = allocGpuBuf(seqLen * (2 * ExpFfn) * sizeof(float32))
      let dInterRef = allocGpuBuf(totalPairs * ExpFfn * sizeof(float32))
      let dInterGrp = allocGpuBuf(seqLen * (TopK + 1) * ExpFfn * sizeof(float32))
      let dOutRef = allocGpuBuf(seqLen * NEmb * sizeof(float32))
      let dOutGrp = allocGpuBuf(seqLen * NEmb * sizeof(float32))
      let dShInter = allocGpuBuf(seqLen * ExpFfn * sizeof(float32))
      let dShTmp = allocGpuBuf(seqLen * ExpFfn * sizeof(float32))
      let dShOut = allocGpuBuf(seqLen * NEmb * sizeof(float32))
      let dPairOut = allocGpuBuf(seqLen * (TopK + 1) * NEmb * sizeof(float32))

      # Reference: unbatched routed + LoRA + separate shared expert + shared LoRA * 0.5.
      gpuMoeLoraGateUpDelta(dGuDelta.devPtr, dTmp.devPtr, dXRef.devPtr,
                            bankGu.a.devPtr, bankGu.bT.devPtr, dIdx.devPtr,
                            bankGu.inDim, bankGu.outDim, bankGu.rank, TopK, seqLen, bankGu.scale)
      gpuMoeGateUpSilu(dInterRef.devPtr, dXRef.devPtr, dIdx.devPtr,
                       matGate, matUp, TopK, seqLen, nil, dGateUp = dGuDelta.devPtr)
      gpuMoeDownSum(dOutRef.devPtr, dInterRef.devPtr, dIdx.devPtr, dW.devPtr,
                    matDn, TopK, seqLen, nil)
      gpuMoeLoraDownAdd(dOutRef.devPtr, dTmp.devPtr, dInterRef.devPtr,
                        bankDn.a.devPtr, bankDn.bT.devPtr, dIdx.devPtr, dW.devPtr,
                        bankDn.inDim, bankDn.outDim, bankDn.rank, TopK, seqLen, bankDn.scale)
      gpuLinear(dShInter.devPtr, dXRef.devPtr, matShGate, seqLen, nil)
      gpuLoraAdd(dShInter.devPtr, dTmp.devPtr, dXRef.devPtr, dShGA.devPtr, dShGBT.devPtr,
                 NEmb, ExpFfn, ShRank, seqLen, ShScaleG)
      gpuLinear(dShTmp.devPtr, dXRef.devPtr, matShUp, seqLen, nil)
      gpuLoraAdd(dShTmp.devPtr, dTmp.devPtr, dXRef.devPtr, dShUA.devPtr, dShUBT.devPtr,
                 NEmb, ExpFfn, ShRank, seqLen, ShScaleU)
      gpuSiluMul(dShInter.devPtr, dShInter.devPtr, dShTmp.devPtr, seqLen * ExpFfn, nil)
      gpuLinear(dShOut.devPtr, dShInter.devPtr, matShDn, seqLen, nil)
      gpuLoraAdd(dShOut.devPtr, dTmp.devPtr, dShInter.devPtr, dShDA.devPtr, dShDBT.devPtr,
                 ExpFfn, NEmb, ShRank, seqLen, ShScaleD)
      hippoSynchronize()
      var refH = newSeq[float32](seqLen * NEmb)
      var shH = newSeq[float32](seqLen * NEmb)
      hippoMemcpy(addr refH[0], dOutRef.devPtr, refH.len * sizeof(float32), HippoMemcpyDeviceToHost)
      hippoMemcpy(addr shH[0], dShOut.devPtr, shH.len * sizeof(float32), HippoMemcpyDeviceToHost)
      for i in 0 ..< refH.len:
        refH[i] += 0.5'f32 * shH[i]

      # Grouped Tile32 / Tile4 WithSh + grpMeta grouped routed LoRA + fused shared LoRA.
      let xPtr = if useTile32: dXF16.devPtr else: dXRef.devPtr
      gpuMoeLoraGateUpDeltaGroupedMeta(dGuDelta.devPtr, dTmp.devPtr, xPtr,
                                       bankGu.a.devPtr, bankGu.bT.devPtr, dMeta.devPtr,
                                       bankGu.inDim, bankGu.outDim, bankGu.rank, TopK,
                                       metaStride, gm.maxGroups, bankGu.scale, xIsFp16 = useTile32)
      gpuLoraWriteGateUpPair(dShGuDelta.devPtr, dTmp.devPtr, xPtr,
                             dShGA.devPtr, dShGBT.devPtr, dShUA.devPtr, dShUBT.devPtr,
                             NEmb, ExpFfn, ShRank, ShRank, seqLen, ShScaleG, ShScaleU,
                             xIsFp16 = useTile32)
      if useTile32:
        gpuMoeGateUpSiluGroupedTile32WmmaWithSh(dInterGrp.devPtr, xPtr, dMeta.devPtr,
                                                matGate, matUp, matShGate, matShUp,
                                                NExperts, TopK, seqLen, nil,
                                                xIsFp16 = true, dGateUp = dGuDelta.devPtr,
                                                dShGateUp = dShGuDelta.devPtr)
        gpuMoeDownSumGroupedTile32WmmaWithSh(dOutGrp.devPtr, dPairOut.devPtr, dInterGrp.devPtr,
                                             dWSh.devPtr, dMeta.devPtr, matDn, matShDn,
                                             NExperts, TopK, seqLen, nil)
        gpuMoeLoraDownAddGroupedMeta(dOutGrp.devPtr, dTmp.devPtr, dInterGrp.devPtr,
                                     bankDn.a.devPtr, bankDn.bT.devPtr, dMeta.devPtr, dWSh.devPtr,
                                     bankDn.inDim, bankDn.outDim, bankDn.rank, TopK,
                                     weightStride = TopK + 1, interSlotStride = TopK + 1,
                                     metaStride = metaStride, maxGroups = gm.maxGroups,
                                     scale = bankDn.scale, interIsFp16 = true)
      else:
        gpuMoeGateUpSiluGroupedTile4WithSh(dInterGrp.devPtr, dXRef.devPtr, dMeta.devPtr,
                                           matGate, matUp, matShGate, matShUp,
                                           TopK, seqLen, nil, dGateUp = dGuDelta.devPtr,
                                           dShGateUp = dShGuDelta.devPtr)
        gpuMoeDownGroupedTile4PairsWithSh(dPairOut.devPtr, dInterGrp.devPtr, dWSh.devPtr,
                                          dMeta.devPtr, matDn, matShDn, TopK, seqLen, nil)
        gpuMoeLoraDownAddGroupedMeta(dPairOut.devPtr, dTmp.devPtr, dInterGrp.devPtr,
                                     bankDn.a.devPtr, bankDn.bT.devPtr, dMeta.devPtr, dWSh.devPtr,
                                     bankDn.inDim, bankDn.outDim, bankDn.rank, TopK,
                                     weightStride = TopK + 1, interSlotStride = TopK + 1,
                                     metaStride = metaStride, maxGroups = gm.maxGroups,
                                     scale = bankDn.scale, interIsFp16 = false,
                                     dstIsPairOut = true)
        gpuMoeReduceTile4WithSh(dOutGrp.devPtr, dPairOut.devPtr, matDn.nRows, TopK, seqLen, nil)
      gpuLoraAddWeightedSlot(dOutGrp.devPtr, dTmp.devPtr, dInterGrp.devPtr,
                             dShDA.devPtr, dShDBT.devPtr, dWSh.devPtr,
                             ExpFfn, NEmb, ShRank, slotIdx = TopK,
                             slotStride = TopK + 1, weightStride = TopK + 1,
                             seqLen = seqLen, scale = ShScaleD, interIsFp16 = useTile32)
      hippoSynchronize()

      var grpH = newSeq[float32](seqLen * NEmb)
      hippoMemcpy(addr grpH[0], dOutGrp.devPtr, grpH.len * sizeof(float32), HippoMemcpyDeviceToHost)
      var maxDiff = 0.0'f32
      var maxAbs = 0.0'f32
      for i in 0 ..< refH.len:
        let d = abs(refH[i] - grpH[i])
        if d > maxDiff: maxDiff = d
        if abs(refH[i]) > maxAbs: maxAbs = abs(refH[i])
      let tol = if useTile32: max(0.05'f32, maxAbs * 0.02'f32) else: max(1e-3'f32, maxAbs * 1e-6'f32)
      doAssert maxDiff < tol,
        &"Full GroupedTile MoE+ShLoRA parity failed (seqLen={seqLen}, tile32={useTile32}): maxDiff={maxDiff}, maxAbs={maxAbs}"
      echo &"PASS Full GroupedTile MoE+ShLoRA seqLen={seqLen} tile32={useTile32}: maxDiff={maxDiff:.4e} (maxAbs={maxAbs:.4e})"

    # 3. Fused WithSh seqLen=1 decode path (Opt #136: Routed+Shared LoRA).
    block:
      const seqLen = 1
      var indices = newSeq[int32](TopK)
      var weights = newSeq[float32](TopK)
      var weightsSh = newSeq[float32](TopK + 1)
      var sumW = 0.0'f32
      for s in 0 ..< TopK:
        indices[s] = int32((s * 3 + 1) mod NExperts)
        weights[s] = float32(rng.rand(0.1 .. 1.0))
        sumW += weights[s]
      for s in 0 ..< TopK:
        weights[s] /= sumW
        weightsSh[s] = weights[s]
      weightsSh[TopK] = 0.5'f32

      let xF32 = randF32(rng, NEmb, 0.5'f32)
      let dX = uploadGpuBuf(unsafeAddr xF32[0], xF32.len * sizeof(float32))
      let dIdx = uploadGpuBuf(unsafeAddr indices[0], indices.len * sizeof(int32))
      let dW = uploadGpuBuf(unsafeAddr weights[0], weights.len * sizeof(float32))
      let dWSh = uploadGpuBuf(unsafeAddr weightsSh[0], weightsSh.len * sizeof(float32))
      let dTmp = allocGpuBuf(max(TopK * Rank, 2 * ShRank) * sizeof(float32))
      let dGuDelta = allocGpuBuf(TopK * 2 * ExpFfn * sizeof(float32))
      let dShGuDelta = allocGpuBuf(2 * ExpFfn * sizeof(float32))
      let dInterRef = allocGpuBuf(TopK * ExpFfn * sizeof(float32))
      let dInterFused = allocGpuBuf((TopK + 1) * ExpFfn * sizeof(float32))
      let dOutRef = allocGpuBuf(NEmb * sizeof(float32))
      let dOutFused = allocGpuBuf(NEmb * sizeof(float32))
      let dShInter = allocGpuBuf(ExpFfn * sizeof(float32))
      let dShTmp = allocGpuBuf(ExpFfn * sizeof(float32))
      let dShOut = allocGpuBuf(NEmb * sizeof(float32))

      # Unfused reference.
      gpuMoeLoraGateUpDelta(dGuDelta.devPtr, dTmp.devPtr, dX.devPtr,
                            bankGu.a.devPtr, bankGu.bT.devPtr, dIdx.devPtr,
                            bankGu.inDim, bankGu.outDim, bankGu.rank, TopK, seqLen, bankGu.scale)
      gpuMoeGateUpSilu(dInterRef.devPtr, dX.devPtr, dIdx.devPtr, matGate, matUp, TopK, seqLen, nil,
                       dGateUp = dGuDelta.devPtr)
      gpuMoeDownSum(dOutRef.devPtr, dInterRef.devPtr, dIdx.devPtr, dW.devPtr, matDn, TopK, seqLen, nil)
      gpuMoeLoraDownAdd(dOutRef.devPtr, dTmp.devPtr, dInterRef.devPtr,
                        bankDn.a.devPtr, bankDn.bT.devPtr, dIdx.devPtr, dW.devPtr,
                        bankDn.inDim, bankDn.outDim, bankDn.rank, TopK, seqLen, bankDn.scale)
      gpuLinear(dShInter.devPtr, dX.devPtr, matShGate, seqLen, nil)
      gpuLoraAdd(dShInter.devPtr, dTmp.devPtr, dX.devPtr, dShGA.devPtr, dShGBT.devPtr,
                 NEmb, ExpFfn, ShRank, seqLen, ShScaleG)
      gpuLinear(dShTmp.devPtr, dX.devPtr, matShUp, seqLen, nil)
      gpuLoraAdd(dShTmp.devPtr, dTmp.devPtr, dX.devPtr, dShUA.devPtr, dShUBT.devPtr,
                 NEmb, ExpFfn, ShRank, seqLen, ShScaleU)
      gpuSiluMul(dShInter.devPtr, dShInter.devPtr, dShTmp.devPtr, ExpFfn, nil)
      gpuLinear(dShOut.devPtr, dShInter.devPtr, matShDn, seqLen, nil)
      gpuLoraAdd(dShOut.devPtr, dTmp.devPtr, dShInter.devPtr, dShDA.devPtr, dShDBT.devPtr,
                 ExpFfn, NEmb, ShRank, seqLen, ShScaleD)
      hippoSynchronize()
      var refH = newSeq[float32](NEmb)
      var shH = newSeq[float32](NEmb)
      hippoMemcpy(addr refH[0], dOutRef.devPtr, refH.len * sizeof(float32), HippoMemcpyDeviceToHost)
      hippoMemcpy(addr shH[0], dShOut.devPtr, shH.len * sizeof(float32), HippoMemcpyDeviceToHost)
      for i in 0 ..< NEmb:
        refH[i] += 0.5'f32 * shH[i]

      # Fused WithSh path (Opt #136: Routed+Shared LoRA).
      gpuMoeLoraGateUpDelta(dGuDelta.devPtr, dTmp.devPtr, dX.devPtr,
                            bankGu.a.devPtr, bankGu.bT.devPtr, dIdx.devPtr,
                            bankGu.inDim, bankGu.outDim, bankGu.rank, TopK, seqLen, bankGu.scale)
      gpuLoraWriteGateUpPair(dShGuDelta.devPtr, dTmp.devPtr, dX.devPtr,
                             dShGA.devPtr, dShGBT.devPtr, dShUA.devPtr, dShUBT.devPtr,
                             NEmb, ExpFfn, ShRank, ShRank, seqLen, ShScaleG, ShScaleU)
      gpuMoeGateUpSiluWithSh(dInterFused.devPtr, dX.devPtr, dIdx.devPtr,
                             matGate, matUp, matShGate, matShUp, TopK, seqLen, nil,
                             dGateUp = dGuDelta.devPtr, dShGateUp = dShGuDelta.devPtr)
      gpuMoeDownSumWithSh(dOutFused.devPtr, dInterFused.devPtr, dIdx.devPtr, dWSh.devPtr,
                          matDn, matShDn, TopK, seqLen, nil)
      gpuMoeLoraDownAdd(dOutFused.devPtr, dTmp.devPtr, dInterFused.devPtr,
                        bankDn.a.devPtr, bankDn.bT.devPtr, dIdx.devPtr, dWSh.devPtr,
                        bankDn.inDim, bankDn.outDim, bankDn.rank, TopK, seqLen, bankDn.scale,
                        interSlotStride = TopK + 1, weightStride = TopK + 1)
      gpuLoraAddWeightedSlot(dOutFused.devPtr, dTmp.devPtr, dInterFused.devPtr,
                             dShDA.devPtr, dShDBT.devPtr, dWSh.devPtr,
                             ExpFfn, NEmb, ShRank, slotIdx = TopK,
                             slotStride = TopK + 1, weightStride = TopK + 1,
                             seqLen = seqLen, scale = ShScaleD)
      hippoSynchronize()

      var fusedH = newSeq[float32](NEmb)
      hippoMemcpy(addr fusedH[0], dOutFused.devPtr, fusedH.len * sizeof(float32), HippoMemcpyDeviceToHost)
      var maxDiff = 0.0'f32
      var maxAbs = 0.0'f32
      for i in 0 ..< NEmb:
        let d = abs(refH[i] - fusedH[i])
        if d > maxDiff: maxDiff = d
        if abs(refH[i]) > maxAbs: maxAbs = abs(refH[i])
      let relErr = maxDiff / max(1e-6'f32, maxAbs)
      doAssert maxDiff < max(1e-3'f32, maxAbs * 1e-6'f32),
        &"Fused WithSh seqLen=1 MoE+ShLoRA parity failed: maxDiff={maxDiff}, maxAbs={maxAbs}"
      echo &"PASS Fused WithSh seqLen=1 MoE+ShLoRA (Opt #136): maxDiff={maxDiff:.4e} (maxAbs={maxAbs:.4e}, rel={relErr:.2e})"

proc testMultiTargetLoraEquivalence() =
  ## Verify gpuLoraAdd (F32 & FP16 x, GEMV + WMMA), gpuLoraAddDual, and gpuLoraAddTriple against CPU FP32 reference.
  var rng = initRand(4242)
  const
    InDim = 256
    Out0 = 384
    Out1 = 128
    Out2 = 192
    R0 = 20
    R1 = 8
    R2 = 36
  let a0 = packF16(randF32(rng, R0 * InDim, 0.3'f32))
  let bT0 = packF16(randF32(rng, R0 * Out0, 0.3'f32))
  let a1 = packF16(randF32(rng, R1 * InDim, 0.3'f32))
  let bT1 = packF16(randF32(rng, R1 * Out1, 0.3'f32))
  let a2 = packF16(randF32(rng, R2 * InDim, 0.3'f32))
  let bT2 = packF16(randF32(rng, R2 * Out2, 0.3'f32))
  let dA0 = uploadGpuBuf(unsafeAddr a0[0], a0.len * sizeof(uint16))
  let dBT0 = uploadGpuBuf(unsafeAddr bT0[0], bT0.len * sizeof(uint16))
  let dA1 = uploadGpuBuf(unsafeAddr a1[0], a1.len * sizeof(uint16))
  let dBT1 = uploadGpuBuf(unsafeAddr bT1[0], bT1.len * sizeof(uint16))
  let dA2 = uploadGpuBuf(unsafeAddr a2[0], a2.len * sizeof(uint16))
  let dBT2 = uploadGpuBuf(unsafeAddr bT2[0], bT2.len * sizeof(uint16))

  proc cpuLoraRef(yInit, xRef: seq[float32], aMat, bTMat: seq[uint16],
                  inD, outD, r, sl: int, sc: float32): seq[float32] =
    result = yInit
    for t in 0 ..< sl:
      var tmp = newSeq[float32](r)
      for k in 0 ..< r:
        var s = 0.0'f32
        for i in 0 ..< inD:
          s += xRef[t * inD + i] * quant.halfToFloat(aMat[k * inD + i])
        tmp[k] = s
      for o in 0 ..< outD:
        var s = 0.0'f32
        for k in 0 ..< r:
          s += tmp[k] * quant.halfToFloat(bTMat[k * outD + o])
        result[t * outD + o] += sc * s

  for seqLenIter in [1, 4, 16, 48, 96]:
    let seqLen = seqLenIter
    let xF32 = randF32(rng, seqLen * InDim, 0.5'f32)
    let xF16 = packF16(xF32)
    var xRef = newSeq[float32](xF32.len)
    for i in 0 ..< xF32.len:
      xRef[i] = quant.halfToFloat(xF16[i])
    let y0Init = randF32(rng, seqLen * Out0, 1.0'f32)
    let y1Init = randF32(rng, seqLen * Out1, 1.0'f32)
    let y2Init = randF32(rng, seqLen * Out2, 1.0'f32)
    let y0InitF16 = packF16(y0Init)
    let y1InitF16 = packF16(y1Init)
    let cpuY0 = cpuLoraRef(y0Init, xRef, a0, bT0, InDim, Out0, R0, seqLen, 1.25'f32)
    let cpuY1 = cpuLoraRef(y1Init, xRef, a1, bT1, InDim, Out1, R1, seqLen, 0.85'f32)
    let cpuY2 = cpuLoraRef(y2Init, xRef, a2, bT2, InDim, Out2, R2, seqLen, 1.60'f32)

    let dXRef = uploadGpuBuf(unsafeAddr xRef[0], xRef.len * sizeof(float32))
    let dXF16 = uploadGpuBuf(unsafeAddr xF16[0], xF16.len * sizeof(uint16))
    let dTmp = allocGpuBuf(seqLen * (R0 + R1 + R2) * sizeof(float32))
    let tol = if seqLen >= 16: 5e-2'f32 else: 1e-4'f32

    for useF16Iter in [false, true]:
      let useF16 = useF16Iter
      let xPtr = if useF16: dXF16.devPtr else: dXRef.devPtr
      let dY0One = uploadGpuBuf(unsafeAddr y0Init[0], y0Init.len * sizeof(float32))
      gpuLoraAdd(dY0One.devPtr, dTmp.devPtr, xPtr, dA0.devPtr, dBT0.devPtr,
                 InDim, Out0, R0, seqLen, 1.25'f32, xIsFp16 = useF16)

      let dY0OneF16 = uploadGpuBuf(unsafeAddr y0InitF16[0], y0InitF16.len * sizeof(uint16))
      gpuLoraAdd(dY0OneF16.devPtr, dTmp.devPtr, xPtr, dA0.devPtr, dBT0.devPtr,
                 InDim, Out0, R0, seqLen, 1.25'f32, xIsFp16 = useF16, yIsFp16 = true)

      let dY0Dual = uploadGpuBuf(unsafeAddr y0Init[0], y0Init.len * sizeof(float32))
      let dY1Dual = uploadGpuBuf(unsafeAddr y1Init[0], y1Init.len * sizeof(float32))
      gpuLoraAddDual(dY0Dual.devPtr, dY1Dual.devPtr, dTmp.devPtr, xPtr,
                     dA0.devPtr, dBT0.devPtr, dA1.devPtr, dBT1.devPtr,
                     InDim, Out0, Out1, R0, R1, seqLen, 1.25'f32, 0.85'f32, xIsFp16 = useF16)

      let dY0DualF16 = uploadGpuBuf(unsafeAddr y0InitF16[0], y0InitF16.len * sizeof(uint16))
      let dY1DualF16 = uploadGpuBuf(unsafeAddr y1InitF16[0], y1InitF16.len * sizeof(uint16))
      gpuLoraAddDual(dY0DualF16.devPtr, dY1DualF16.devPtr, dTmp.devPtr, xPtr,
                     dA0.devPtr, dBT0.devPtr, dA1.devPtr, dBT1.devPtr,
                     InDim, Out0, Out1, R0, R1, seqLen, 1.25'f32, 0.85'f32,
                     xIsFp16 = useF16, yIsFp16 = true)

      let dY0Tri = uploadGpuBuf(unsafeAddr y0Init[0], y0Init.len * sizeof(float32))
      let dY1Tri = uploadGpuBuf(unsafeAddr y1Init[0], y1Init.len * sizeof(float32))
      let dY2Tri = uploadGpuBuf(unsafeAddr y2Init[0], y2Init.len * sizeof(float32))
      gpuLoraAddTriple(dY0Tri.devPtr, dY1Tri.devPtr, dY2Tri.devPtr, dTmp.devPtr, xPtr,
                       dA0.devPtr, dBT0.devPtr, dA1.devPtr, dBT1.devPtr, dA2.devPtr, dBT2.devPtr,
                       InDim, Out0, Out1, Out2, R0, R1, R2, seqLen, 1.25'f32, 0.85'f32, 1.60'f32, xIsFp16 = useF16)
      hippoSynchronize()

      proc checkCpu(cpuRef: seq[float32], testBuf: GpuBuf, tag: string) =
        var tH = newSeq[float32](cpuRef.len)
        hippoMemcpy(addr tH[0], testBuf.devPtr, cpuRef.len * sizeof(float32), HippoMemcpyDeviceToHost)
        var md = 0.0'f32
        for i in 0 ..< cpuRef.len:
          let d = abs(cpuRef[i] - tH[i])
          if d > md: md = d
        doAssert md < tol, &"{tag} (seqLen={seqLen}, xIsFp16={useF16}) parity failed: maxDiff={md} (tol={tol})"

      proc checkCpuF16(cpuRef: seq[float32], testBuf: GpuBuf, tag: string) =
        var tH = newSeq[uint16](cpuRef.len)
        hippoMemcpy(addr tH[0], testBuf.devPtr, cpuRef.len * sizeof(uint16), HippoMemcpyDeviceToHost)
        var md = 0.0'f32
        for i in 0 ..< cpuRef.len:
          let d = abs(cpuRef[i] - quant.halfToFloat(tH[i]))
          if d > md: md = d
        doAssert md < 5e-2'f32, &"{tag} (seqLen={seqLen}, xIsFp16={useF16}, yIsFp16=true) parity failed: maxDiff={md}"

      checkCpu(cpuY0, dY0One, "gpuLoraAdd single")
      checkCpuF16(cpuY0, dY0OneF16, "gpuLoraAdd single F16")
      checkCpu(cpuY0, dY0Dual, "gpuLoraAddDual y0")
      checkCpu(cpuY1, dY1Dual, "gpuLoraAddDual y1")
      checkCpuF16(cpuY0, dY0DualF16, "gpuLoraAddDual y0 F16")
      checkCpuF16(cpuY1, dY1DualF16, "gpuLoraAddDual y1 F16")
      checkCpu(cpuY0, dY0Tri, "gpuLoraAddTriple y0")
      checkCpu(cpuY1, dY1Tri, "gpuLoraAddTriple y1")
      checkCpu(cpuY2, dY2Tri, "gpuLoraAddTriple y2")
      echo &"PASS Multi-target LoRA (single/dual/triple, F32+F16 y) seqLen={seqLen} xIsFp16={useF16}"

proc testOpt175FusedMoeShAndQuadGateEquivalence() =
  ## Opt #175: Verify combined routed+shared MoE LoRA (GateUp & 2x-grid Down) and QuadB+DeltaNetGate parity.
  var rng = initRand(175175)

  # 1. Combined routed-MoE (r=8) + shared-expert (r=32) GateUp and 2x-grid Down (outDim=2048) for seqLen=4 & 16, F16 & F32.
  const
    NExperts = 16
    TopK = 4
    InDim = 256
    ShInter = 512
    OutDim = 2048
    RoutedRank = 8
    SharedRank = 32
  let guA = packF16(randF32(rng, NExperts * RoutedRank * InDim, 0.25'f32))
  let guBT = packF16(randF32(rng, NExperts * RoutedRank * (2 * ShInter), 0.25'f32))
  let dnA = packF16(randF32(rng, NExperts * RoutedRank * ShInter, 0.25'f32))
  let dnBT = packF16(randF32(rng, NExperts * RoutedRank * OutDim, 0.25'f32))
  let shGA = packF16(randF32(rng, SharedRank * InDim, 0.25'f32))
  let shGBT = packF16(randF32(rng, SharedRank * ShInter, 0.25'f32))
  let shUA = packF16(randF32(rng, SharedRank * InDim, 0.25'f32))
  let shUBT = packF16(randF32(rng, SharedRank * ShInter, 0.25'f32))
  let shDA = packF16(randF32(rng, SharedRank * ShInter, 0.25'f32))
  let shDBT = packF16(randF32(rng, SharedRank * OutDim, 0.25'f32))

  let dGuA = uploadGpuBuf(unsafeAddr guA[0], guA.len * sizeof(uint16))
  let dGuBT = uploadGpuBuf(unsafeAddr guBT[0], guBT.len * sizeof(uint16))
  let dDnA = uploadGpuBuf(unsafeAddr dnA[0], dnA.len * sizeof(uint16))
  let dDnBT = uploadGpuBuf(unsafeAddr dnBT[0], dnBT.len * sizeof(uint16))
  let dShGA = uploadGpuBuf(unsafeAddr shGA[0], shGA.len * sizeof(uint16))
  let dShGBT = uploadGpuBuf(unsafeAddr shGBT[0], shGBT.len * sizeof(uint16))
  let dShUA = uploadGpuBuf(unsafeAddr shUA[0], shUA.len * sizeof(uint16))
  let dShUBT = uploadGpuBuf(unsafeAddr shUBT[0], shUBT.len * sizeof(uint16))
  let dShDA = uploadGpuBuf(unsafeAddr shDA[0], shDA.len * sizeof(uint16))
  let dShDBT = uploadGpuBuf(unsafeAddr shDBT[0], shDBT.len * sizeof(uint16))

  for seqLenVal in [4, 16]:
    let seqLen = seqLenVal
    let totalPairs = seqLen * TopK
    let totalSlots = TopK + 1
    var indices = newSeq[int32](totalPairs)
    var weightsSh = newSeq[float32](seqLen * totalSlots)
    for t in 0 ..< seqLen:
      for s in 0 ..< TopK:
        indices[t * TopK + s] = int32((t * 5 + s * 3) mod NExperts)
        weightsSh[t * totalSlots + s] = float32(rng.rand(0.1 .. 0.9))
      weightsSh[t * totalSlots + TopK] = float32(rng.rand(0.2 .. 0.8))
    let gm = buildGrpMeta(indices, NExperts, TopK, seqLen, metaStride = 6)
    let xF32 = randF32(rng, seqLen * InDim, 0.4'f32)
    let xF16 = packF16(xF32)
    let interF32 = randF32(rng, seqLen * totalSlots * ShInter, 0.4'f32)
    let interF16 = packF16(interF32)
    let pairInit = randF32(rng, seqLen * totalSlots * OutDim, 0.5'f32)

    let dMeta = uploadGpuBuf(unsafeAddr gm.meta[0], gm.meta.len * sizeof(int32))
    let dWSh = uploadGpuBuf(unsafeAddr weightsSh[0], weightsSh.len * sizeof(float32))
    let dXF32 = uploadGpuBuf(unsafeAddr xF32[0], xF32.len * sizeof(float32))
    let dXF16 = uploadGpuBuf(unsafeAddr xF16[0], xF16.len * sizeof(uint16))
    let dInterF32 = uploadGpuBuf(unsafeAddr interF32[0], interF32.len * sizeof(float32))
    let dInterF16 = uploadGpuBuf(unsafeAddr interF16[0], interF16.len * sizeof(uint16))
    let dTmp = allocGpuBuf(max(totalPairs * RoutedRank, seqLen * 2 * SharedRank) * sizeof(float32))

    for useFp16Val in [false, true]:
      let useFp16 = useFp16Val
      let xPtr = if useFp16: dXF16.devPtr else: dXF32.devPtr
      let interPtr = if useFp16: dInterF16.devPtr else: dInterF32.devPtr
      let dRefGu = allocGpuBuf(totalPairs * (2 * ShInter) * sizeof(float32))
      let dRefShGu = allocGpuBuf(seqLen * (2 * ShInter) * sizeof(float32))
      let dFusGu = allocGpuBuf(totalPairs * (2 * ShInter) * sizeof(float32))
      let dFusShGu = allocGpuBuf(seqLen * (2 * ShInter) * sizeof(float32))

      gpuMoeLoraGateUpDeltaGroupedMeta(dRefGu.devPtr, dTmp.devPtr, xPtr, dGuA.devPtr, dGuBT.devPtr,
                                       dMeta.devPtr, InDim, 2 * ShInter, RoutedRank, TopK,
                                       metaStride = 6, maxGroups = gm.maxGroups, 1.35'f32, xIsFp16 = useFp16)
      gpuLoraWriteGateUpPair(dRefShGu.devPtr, dTmp.devPtr, xPtr,
                             dShGA.devPtr, dShGBT.devPtr, dShUA.devPtr, dShUBT.devPtr,
                             InDim, ShInter, SharedRank, SharedRank, seqLen,
                             1.15'f32, 0.95'f32, xIsFp16 = useFp16)
      gpuMoeLoraGateUpWithShGroupedMeta(dFusGu.devPtr, dFusShGu.devPtr, dTmp.devPtr, xPtr,
                                        dGuA.devPtr, dGuBT.devPtr, dMeta.devPtr,
                                        dShGA.devPtr, dShGBT.devPtr, dShUA.devPtr, dShUBT.devPtr,
                                        InDim, 2 * ShInter, RoutedRank, TopK,
                                        metaStride = 6, maxGroups = gm.maxGroups,
                                        ShInter, SharedRank, SharedRank, seqLen,
                                        1.35'f32, 1.15'f32, 0.95'f32, xIsFp16 = useFp16)

      let dRefPair = uploadGpuBuf(unsafeAddr pairInit[0], pairInit.len * sizeof(float32))
      let dFusPair = uploadGpuBuf(unsafeAddr pairInit[0], pairInit.len * sizeof(float32))
      gpuMoeLoraDownAddGroupedMeta(dRefPair.devPtr, dTmp.devPtr, interPtr,
                                   dDnA.devPtr, dDnBT.devPtr, dMeta.devPtr, dWSh.devPtr,
                                   ShInter, OutDim, RoutedRank, TopK, totalSlots, totalSlots,
                                   metaStride = 6, maxGroups = gm.maxGroups, 1.45'f32,
                                   interIsFp16 = useFp16, dstIsPairOut = true)
      gpuLoraAddWeightedSlot(dRefPair.devPtr, dTmp.devPtr, interPtr,
                             dShDA.devPtr, dShDBT.devPtr, dWSh.devPtr,
                             ShInter, OutDim, SharedRank, TopK, totalSlots, totalSlots,
                             seqLen, 0.85'f32, interIsFp16 = useFp16, dstIsPairOut = true)
      gpuMoeLoraDownWithShGroupedMeta(dFusPair.devPtr, dTmp.devPtr, interPtr,
                                      dDnA.devPtr, dDnBT.devPtr, dMeta.devPtr, dWSh.devPtr,
                                      dShDA.devPtr, dShDBT.devPtr,
                                      ShInter, OutDim, RoutedRank, TopK, totalSlots, totalSlots,
                                      metaStride = 6, maxGroups = gm.maxGroups,
                                      SharedRank, TopK, seqLen, 1.45'f32, 0.85'f32,
                                      interIsFp16 = useFp16, dstIsPairOut = true)
      hippoSynchronize()

      proc checkPairBuf(refB, fusB: GpuBuf, nElems: int, tol: float32, tag: string) =
        var rH = newSeq[float32](nElems)
        var fH = newSeq[float32](nElems)
        hippoMemcpy(addr rH[0], refB.devPtr, nElems * sizeof(float32), HippoMemcpyDeviceToHost)
        hippoMemcpy(addr fH[0], fusB.devPtr, nElems * sizeof(float32), HippoMemcpyDeviceToHost)
        var md = 0.0'f32
        for i in 0 ..< nElems:
          let d = abs(rH[i] - fH[i])
          if d > md: md = d
        doAssert md < tol, &"{tag} (seqLen={seqLen}, fp16={useFp16}) failed: maxDiff={md} (tol={tol})"

      checkPairBuf(dRefGu, dFusGu, totalPairs * 2 * ShInter, 1e-4'f32, "Opt175 routed GateUp")
      checkPairBuf(dRefShGu, dFusShGu, seqLen * 2 * ShInter, 5e-2'f32, "Opt175 shared GateUp")
      checkPairBuf(dRefPair, dFusPair, seqLen * totalSlots * OutDim, 5e-2'f32, "Opt175 routed+shared Down pairOut")
      echo &"PASS Opt175 Fused Routed+Shared MoE LoRA seqLen={seqLen} fp16={useFp16}"

  # 2. QuadB fused packed-BA split + DeltaNetGate parity for seqLen=4 (Tile8) & seqLen=16 (WMMA 64x16 / Tile16).
  const
    QIn = 256
    QOut0 = 256
    QOut1 = 128
    NVHeads = 32
    QRank = 32
  let qA0 = packF16(randF32(rng, QRank * QIn, 0.25'f32))
  let qBT0 = packF16(randF32(rng, QRank * QOut0, 0.25'f32))
  let qA1 = packF16(randF32(rng, QRank * QIn, 0.25'f32))
  let qBT1 = packF16(randF32(rng, QRank * QOut1, 0.25'f32))
  let qA2 = packF16(randF32(rng, QRank * QIn, 0.25'f32))
  let qBT2 = packF16(randF32(rng, QRank * NVHeads, 0.25'f32))
  let qA3 = packF16(randF32(rng, QRank * QIn, 0.25'f32))
  let qBT3 = packF16(randF32(rng, QRank * NVHeads, 0.25'f32))
  let dtBiasH = randF32(rng, NVHeads, 1.0'f32)
  let ssmAH = randF32(rng, NVHeads, 1.0'f32)
  let dQA0 = uploadGpuBuf(unsafeAddr qA0[0], qA0.len * sizeof(uint16))
  let dQBT0 = uploadGpuBuf(unsafeAddr qBT0[0], qBT0.len * sizeof(uint16))
  let dQA1 = uploadGpuBuf(unsafeAddr qA1[0], qA1.len * sizeof(uint16))
  let dQBT1 = uploadGpuBuf(unsafeAddr qBT1[0], qBT1.len * sizeof(uint16))
  let dQA2 = uploadGpuBuf(unsafeAddr qA2[0], qA2.len * sizeof(uint16))
  let dQBT2 = uploadGpuBuf(unsafeAddr qBT2[0], qBT2.len * sizeof(uint16))
  let dQA3 = uploadGpuBuf(unsafeAddr qA3[0], qA3.len * sizeof(uint16))
  let dQBT3 = uploadGpuBuf(unsafeAddr qBT3[0], qBT3.len * sizeof(uint16))
  let dDtBias = uploadGpuBuf(unsafeAddr dtBiasH[0], dtBiasH.len * sizeof(float32))
  let dSsmA = uploadGpuBuf(unsafeAddr ssmAH[0], ssmAH.len * sizeof(float32))

  for seqLen in [4, 16]:
    if not canLoraAddQuadFusedGate(QIn, NVHeads, NVHeads, QRank, QRank, QRank, seqLen):
      echo &"SKIP Opt175 QuadB+SplitBA+DeltaNetGate seqLen={seqLen} (runtime does not support TileB Quad fusion)"
      continue
    let qXF16 = packF16(randF32(rng, seqLen * QIn, 0.35'f32))
    let y0I = randF32(rng, seqLen * QOut0, 0.5'f32)
    let y1I = randF32(rng, seqLen * QOut1, 0.5'f32)
    let baPacked = randF32(rng, seqLen * 2 * NVHeads, 1.2'f32)
    let dQX = uploadGpuBuf(unsafeAddr qXF16[0], qXF16.len * sizeof(uint16))
    let dBaPk = uploadGpuBuf(unsafeAddr baPacked[0], baPacked.len * sizeof(float32))
    let dQTmp = allocGpuBuf(seqLen * 4 * QRank * sizeof(float32))

    let dY0Ref = uploadGpuBuf(unsafeAddr y0I[0], y0I.len * sizeof(float32))
    let dY1Ref = uploadGpuBuf(unsafeAddr y1I[0], y1I.len * sizeof(float32))
    let dG2Ref = allocGpuBuf(seqLen * NVHeads * sizeof(float32))
    let dB3Ref = allocGpuBuf(seqLen * NVHeads * sizeof(float32))
    gpuSplitCols(dB3Ref.devPtr, dG2Ref.devPtr, dBaPk.devPtr, NVHeads, NVHeads, seqLen, nil)
    gpuLoraAddQuad(dY0Ref.devPtr, dY1Ref.devPtr, dG2Ref.devPtr, dB3Ref.devPtr, dQTmp.devPtr, dQX.devPtr,
                   dQA0.devPtr, dQBT0.devPtr, dQA1.devPtr, dQBT1.devPtr,
                   dQA2.devPtr, dQBT2.devPtr, dQA3.devPtr, dQBT3.devPtr,
                   QIn, QOut0, QOut1, NVHeads, NVHeads, QRank, QRank, QRank, QRank, seqLen,
                   1.2'f32, 0.9'f32, 1.1'f32, 0.8'f32, xIsFp16 = true)
    gpuDeltaNetGate(dG2Ref.devPtr, dB3Ref.devPtr, dG2Ref.devPtr, dDtBias.devPtr, dSsmA.devPtr,
                    dB3Ref.devPtr, NVHeads, seqLen, nil)

    let dY0Fus = uploadGpuBuf(unsafeAddr y0I[0], y0I.len * sizeof(float32))
    let dY1Fus = uploadGpuBuf(unsafeAddr y1I[0], y1I.len * sizeof(float32))
    let dG2Fus = allocGpuBuf(seqLen * NVHeads * sizeof(float32))
    let dB3Fus = allocGpuBuf(seqLen * NVHeads * sizeof(float32))
    gpuLoraAddQuad(dY0Fus.devPtr, dY1Fus.devPtr, dG2Fus.devPtr, dB3Fus.devPtr, dQTmp.devPtr, dQX.devPtr,
                   dQA0.devPtr, dQBT0.devPtr, dQA1.devPtr, dQBT1.devPtr,
                   dQA2.devPtr, dQBT2.devPtr, dQA3.devPtr, dQBT3.devPtr,
                   QIn, QOut0, QOut1, NVHeads, NVHeads, QRank, QRank, QRank, QRank, seqLen,
                   1.2'f32, 0.9'f32, 1.1'f32, 0.8'f32, xIsFp16 = true,
                   baRawPacked = dBaPk.devPtr, dtBias = dDtBias.devPtr, ssmA = dSsmA.devPtr)
    hippoSynchronize()

    for item in [("y0", dY0Ref, dY0Fus, seqLen * QOut0),
                 ("y1", dY1Ref, dY1Fus, seqLen * QOut1),
                 ("gate", dG2Ref, dG2Fus, seqLen * NVHeads),
                 ("beta", dB3Ref, dB3Fus, seqLen * NVHeads)]:
      var rH = newSeq[float32](item[3])
      var fH = newSeq[float32](item[3])
      hippoMemcpy(addr rH[0], item[1].devPtr, item[3] * sizeof(float32), HippoMemcpyDeviceToHost)
      hippoMemcpy(addr fH[0], item[2].devPtr, item[3] * sizeof(float32), HippoMemcpyDeviceToHost)
      var md = 0.0'f32
      for i in 0 ..< item[3]:
        let d = abs(rH[i] - fH[i])
        if d > md: md = d
      doAssert md < 1e-4'f32, &"Opt175 QuadB+Gate {item[0]} (seqLen={seqLen}) failed: maxDiff={md}"
    echo &"PASS Opt175 QuadB+SplitBA+DeltaNetGate seqLen={seqLen}"

proc main() =
  ## Run focused numerical equivalence suite for CSR tile-grouped and grpMeta-grouped routed-MoE LoRA.
  testMultiTargetLoraEquivalence()
  testOpt175FusedMoeShAndQuadGateEquivalence()
  # CSR tile-grouped prefill (tileBn=32 & 64, F32 & FP16 inputs, rank=8 & rank=20 > LoraRegRankMax).
  testCsrTileEquivalence(tileBn = 32, seqLen = 40, nExperts = 12, topK = 4,
                         inDim = 128, guOutDim = 256, dnInDim = 128, dnOutDim = 128,
                         rank = 8, scale = 1.7'f32, xIsFp16 = false)
  testCsrTileEquivalence(tileBn = 64, seqLen = 72, nExperts = 16, topK = 4,
                         inDim = 128, guOutDim = 256, dnInDim = 128, dnOutDim = 128,
                         rank = 8, scale = 1.7'f32, xIsFp16 = true)
  testCsrTileEquivalence(tileBn = 32, seqLen = 24, nExperts = 8, topK = 4,
                         inDim = 64, guOutDim = 128, dnInDim = 64, dnOutDim = 64,
                         rank = 20, scale = 0.85'f32, xIsFp16 = true)

  # grpMeta Tile32 (stride=34, B=4 MTP=3 seqLen=16) & Tile4 (stride=6, B=1 MTP=3 seqLen=4).
  testGrpMetaEquivalence(metaStride = 34, seqLen = 16, nExperts = 12, topK = 4,
                         inDim = 128, guOutDim = 256, dnInDim = 128, dnOutDim = 128,
                         rank = 8, scale = 1.7'f32, useFp16 = true)
  testGrpMetaEquivalence(metaStride = 34, seqLen = 16, nExperts = 12, topK = 4,
                         inDim = 128, guOutDim = 256, dnInDim = 128, dnOutDim = 128,
                         rank = 8, scale = 1.7'f32, useFp16 = false)
  testGrpMetaEquivalence(metaStride = 6, seqLen = 4, nExperts = 12, topK = 4,
                         inDim = 128, guOutDim = 256, dnInDim = 128, dnOutDim = 128,
                         rank = 8, scale = 1.7'f32, useFp16 = false)

  # End-to-end Q4_K+Q6_K MoE+LoRA layer parity (Prefill Flat32/Flat64, GroupedTile32, GroupedTile4).
  testFullMoeLayerParity()
  echo "ALL GROUPED MOE LORA EQUIVALENCE TESTS PASSED!"
  echo "[OK] simple_moe_lora_grouped passed"
  stdout.flushFile()

main()
