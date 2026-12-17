## Qwen3-VL / Qwen4 Vision Transformer (ViT) + 2x2 Spatial Merger encoder (mmproj GGUF).
## Supports GPU-resident execution (high-VRAM nodes) and host-streamed layer-by-layer execution
## (--host-mmproj, ~0 persistent VRAM on 24 GiB discrete GPUs).

when not defined(cpp):
  {.error: "gpu/vision_encoder requires Nim's C++ backend. Build with `nim cpp`.".}

import
  std/[math, os, strformat, strutils, tables, times],
  hippo,
  ../[config, gguf_loader, model, vision_image],
  ./[types, kernels_norm, kernels_quant, kernels_vision]

const
  DefaultVisionMinTokens* = 8
  DefaultVisionMaxTokens* = 46 * 46 # 2116, matching llama.cpp mtmd default_max_tokens
  DefaultVisionRopeTheta* = 10000.0'f32
  HostMmprojAutoVramHeadroomBytes = 3'i64 * 1024'i64 * 1024'i64 * 1024'i64
  VisionEmbedCacheEntries = 8

type
  VisionConfig* = object
    projectorType*: string
    nLayer*: int
    nEmb*: int
    nFfn*: int
    nHead*: int
    headDim*: int
    patchSize*: int
    mergeSize*: int
    imageSize*: int
    projDim*: int
    eps*: float32
    ropeTheta*: float32
    imageMean*: array[3, float32]
    imageStd*: array[3, float32]
    minPixels*: int64
    maxPixels*: int64
    posGridSide*: int

  VisionLayerGpu = object
    ln1W: GpuBuf
    ln1B: GpuBuf
    qkvW: GpuQuantMatrix
    qkvB: GpuBuf
    outW: GpuQuantMatrix
    outB: GpuBuf
    ln2W: GpuBuf
    ln2B: GpuBuf
    ffnUpW: GpuQuantMatrix
    ffnUpB: GpuBuf
    ffnDownW: GpuQuantMatrix
    ffnDownB: GpuBuf

  VisionWorkRef = ref object
    xBuf: GpuBuf
    curBuf: GpuBuf
    scratchBuf: GpuBuf
    auxBuf: GpuBuf
    xFp16Buf: GpuBuf
    posYBuf: GpuBuf
    posXBuf: GpuBuf

  VisionModel* = object
    loaded*: bool
    path*: string
    hostResident*: bool
    cfg*: VisionConfig
    gguf*: GgufFile
    infos*: Table[string, GgufTensorInfo]
    # Host-resident pre-merged patch weight [nEmb, 3 * patchSize * patchSize] and pos embedding [nPosGrid, nEmb].
    patchWeightHost*: seq[float32]
    posEmbHost*: seq[float32]
    # GPU-resident weights (populated when hostResident == false).
    patchWeightGpu: GpuQuantMatrix
    patchBiasGpu: GpuBuf
    postLnWGpu: GpuBuf
    postLnBGpu: GpuBuf
    mm0WGpu: GpuQuantMatrix
    mm0BGpu: GpuBuf
    mm2WGpu: GpuQuantMatrix
    mm2BGpu: GpuBuf
    layersGpu: seq[VisionLayerGpu]
    # Reusable activation buffers (kept persistent only when GPU-resident so --host-mmproj stays ~0 VRAM).
    work: VisionWorkRef
    # Small host-RAM LRU cache of encoded image embeddings for multi-turn image reuse.
    embedCache: ref seq[EncodedImage]

  EncodedImage* = object
    nx*: int
    ny*: int
    nTokens*: int
    dim*: int
    imageHash*: uint64
    embeddings*: seq[float32]
    encodeMs*: float64

proc readF32TensorHost(g: GgufFile, info: GgufTensorInfo): seq[float32] =
  ## Read an F32 or BF16/F16 tensor from a GGUF file into a flat float32 seq on host.
  let count = tensorElemCount(info)
  result = newSeq[float32](count)
  let rawPtr = tensorDataPtr(g, info)
  case info.elemType
  of GgmlTypeF32:
    copyMem(addr result[0], addr rawPtr[0], count * sizeof(float32))
  of GgmlTypeBF16:
    let srcU16 = cast[ptr UncheckedArray[uint16]](rawPtr)
    for i in 0 ..< count:
      let bits = uint32(srcU16[i]) shl 16
      result[i] = cast[float32](bits)
  else:
    raise newException(ValueError, "unsupported mmproj F32 host tensor type " & $info.elemType & " for " & info.name)

proc uploadRawTensorToGpu(g: GgufFile, info: GgufTensorInfo, nCols, nRows: int,
                          padColsTo64 = false): GpuQuantMatrix =
  ## Upload a raw 2D GGUF weight tensor (F32/F16/BF16) to GPU VRAM, optionally zero-padding BF16 cols to 64.
  let rowBytes = rowSizeForType(info.elemType, nCols)
  let totalBytes = rowBytes * nRows
  let srcPtr = tensorDataPtr(g, info)
  if padColsTo64 and info.elemType == GgmlTypeBF16 and (nCols and 63) != 0:
    let padCols = (nCols + 63) and (not 63)
    var hostPad = newSeq[uint16](nRows * padCols)
    let srcU16 = cast[ptr UncheckedArray[uint16]](srcPtr)
    for r in 0 ..< nRows:
      copyMem(addr hostPad[r * padCols], addr srcU16[r * nCols], nCols * sizeof(uint16))
    let padBytes = hostPad.len * sizeof(uint16)
    result.buf = allocGpuBuf(padBytes)
    hippoMemcpy(result.buf.devPtr, addr hostPad[0], padBytes, HippoMemcpyHostToDevice)
    result.nCols = padCols
    result.nRows = nRows
    result.qType = info.elemType
    return
  result.buf = allocGpuBuf(totalBytes)
  hippoMemcpy(result.buf.devPtr, addr srcPtr[0], totalBytes, HippoMemcpyHostToDevice)
  result.nCols = nCols
  result.nRows = nRows
  result.qType = info.elemType

proc uploadVecF32ToGpu(g: GgufFile, info: GgufTensorInfo): GpuBuf =
  ## Upload a 1D F32 (or BF16 converted to F32) vector tensor to GPU VRAM.
  let hostData = readF32TensorHost(g, info)
  let nBytes = hostData.len * sizeof(float32)
  result = allocGpuBuf(nBytes)
  if nBytes > 0:
    hippoMemcpy(result.devPtr, unsafeAddr hostData[0], nBytes, HippoMemcpyHostToDevice)

proc uploadHostF32Matrix(data: openArray[float32], nCols, nRows: int): GpuQuantMatrix =
  ## Upload a host float32 matrix [nRows, nCols] to GPU VRAM.
  let totalBytes = data.len * sizeof(float32)
  result.buf = allocGpuBuf(totalBytes)
  if totalBytes > 0:
    hippoMemcpy(result.buf.devPtr, unsafeAddr data[0], totalBytes, HippoMemcpyHostToDevice)
  result.nCols = nCols
  result.nRows = nRows
  result.qType = GgmlTypeF32

proc loadTensorIntoStagingMat(g: GgufFile, info: GgufTensorInfo,
                              nCols, nRows: int,
                              stageBuf: var GpuBuf,
                              stream: HippoStream,
                              padStageBuf: ptr GpuBuf = nil): GpuQuantMatrix =
  ## Stream a 2D weight tensor from mmap into a reusable GPU staging buffer, optionally padding BF16 cols to 64.
  let rowBytes = rowSizeForType(info.elemType, nCols)
  let totalBytes = rowBytes * nRows
  ensureGpuBuf(stageBuf, totalBytes)
  let srcPtr = tensorDataPtr(g, info)
  hippoMemcpyAsync(stageBuf.devPtr, addr srcPtr[0], totalBytes, HippoMemcpyHostToDevice, stream)
  if padStageBuf != nil and info.elemType == GgmlTypeBF16 and (nCols and 63) != 0:
    let padCols = (nCols + 63) and (not 63)
    ensureGpuBuf(padStageBuf[], nRows * padCols * sizeof(uint16))
    gpuPadBf16Rows(padStageBuf[].devPtr, stageBuf.devPtr, nRows, nCols, padCols, stream)
    result.buf = padStageBuf[]
    result.nCols = padCols
    result.nRows = nRows
    result.qType = info.elemType
    return
  result.buf = stageBuf
  result.nCols = nCols
  result.nRows = nRows
  result.qType = info.elemType

proc loadVecIntoStagingBuf(g: GgufFile, info: GgufTensorInfo,
                           stageBuf: var GpuBuf,
                           stream: HippoStream): GpuBuf =
  ## Stream a 1D F32 vector tensor from mmap into a reusable GPU staging buffer.
  if info.elemType == GgmlTypeF32:
    let nBytes = tensorElemCount(info) * sizeof(float32)
    ensureGpuBuf(stageBuf, nBytes)
    let srcPtr = tensorDataPtr(g, info)
    hippoMemcpyAsync(stageBuf.devPtr, addr srcPtr[0], nBytes, HippoMemcpyHostToDevice, stream)
  else:
    let hostVec = readF32TensorHost(g, info)
    let nBytes = hostVec.len * sizeof(float32)
    ensureGpuBuf(stageBuf, nBytes)
    if nBytes > 0:
      hippoMemcpy(stageBuf.devPtr, unsafeAddr hostVec[0], nBytes, HippoMemcpyHostToDevice)
  stageBuf

proc requireInfo(infos: Table[string, GgufTensorInfo], name: string): GgufTensorInfo =
  ## Look up a required tensor in an mmproj GGUF table or raise IOError.
  if not infos.hasKey(name):
    raise newException(IOError, "mmproj GGUF missing required tensor: " & name)
  infos[name]

when HippoRuntime == "HIP":
  proc cHipMemGetInfoVision(freeBytes, totalBytes: ptr csize_t): cint {.
    importc: "hipMemGetInfo", header: "<hip/hip_runtime.h>".}

proc queryFreeVramBytes(): int64 =
  ## Return currently free GPU VRAM in bytes, or -1 if unavailable (e.g. SIMPLE CPU runtime).
  when HippoRuntime == "HIP":
    var freeBytes: csize_t = 0
    var totalBytes: csize_t = 0
    if cHipMemGetInfoVision(addr freeBytes, addr totalBytes) == 0'i32:
      return int64(freeBytes)
    return -1'i64
  else:
    return -1'i64

proc autoDiscoverMmproj*(modelPath: string): string =
  ## Look for a sibling mmproj*.gguf file next to modelPath, returning empty string if none found.
  if modelPath.len == 0:
    return ""
  let dir = parentDir(modelPath)
  if not dirExists(dir):
    return ""
  var candidates: seq[string]
  for kind, path in walkDir(dir):
    if kind in {pcFile, pcLinkToFile}:
      let name = extractFilename(path).toLowerAscii()
      if name.startsWith("mmproj") and name.endsWith(".gguf"):
        candidates.add(path)
  if candidates.len == 0:
    return ""
  for c in candidates:
    if "bf16" in extractFilename(c).toLowerAscii():
      return c
  candidates[0]

proc loadVisionModel*(mmprojPath: string,
                      hostMode = hemAuto,
                      maxImageTokens = DefaultVisionMaxTokens): VisionModel =
  ## Load a Qwen3-VL / Qwen4 mmproj GGUF vision encoder into GPU VRAM or host-streamed mode.
  if not fileExists(mmprojPath):
    raise newException(IOError, "mmproj GGUF file not found: " & mmprojPath)

  result.path = mmprojPath
  result.gguf = openGguf(mmprojPath)
  result.infos = initTable[string, GgufTensorInfo](result.gguf.tensors.len * 2)
  for t in result.gguf.tensors:
    result.infos[t.name] = t

  var cfg: VisionConfig
  discard result.gguf.getKvStr("clip.projector_type", cfg.projectorType)
  if cfg.projectorType != "qwen3vl_merger":
    result.gguf.close()
    raise newException(ValueError, "unsupported mmproj projector_type '" & cfg.projectorType &
      "' (expected 'qwen3vl_merger')")

  var u: uint32
  var f: float32
  if result.gguf.getKvU32("clip.vision.block_count", u): cfg.nLayer = int(u)
  if result.gguf.getKvU32("clip.vision.embedding_length", u): cfg.nEmb = int(u)
  if result.gguf.getKvU32("clip.vision.feed_forward_length", u): cfg.nFfn = int(u)
  if result.gguf.getKvU32("clip.vision.attention.head_count", u): cfg.nHead = int(u)
  if result.gguf.getKvU32("clip.vision.patch_size", u): cfg.patchSize = int(u)
  if result.gguf.getKvU32("clip.vision.spatial_merge_size", u): cfg.mergeSize = int(u)
  else: cfg.mergeSize = 2
  if result.gguf.getKvU32("clip.vision.image_size", u): cfg.imageSize = int(u)
  if result.gguf.getKvU32("clip.vision.projection_dim", u): cfg.projDim = int(u)
  if result.gguf.getKvF32("clip.vision.attention.layer_norm_epsilon", f): cfg.eps = f
  else: cfg.eps = 1e-6'f32
  cfg.ropeTheta = DefaultVisionRopeTheta

  if cfg.nLayer <= 0 or cfg.nEmb <= 0 or cfg.nFfn <= 0 or cfg.nHead <= 0 or
     cfg.patchSize <= 0 or cfg.mergeSize != 2 or cfg.projDim <= 0:
    result.gguf.close()
    raise newException(ValueError, "invalid or incomplete clip.vision metadata in " & mmprojPath)
  cfg.headDim = cfg.nEmb div cfg.nHead
  if cfg.headDim * cfg.nHead != cfg.nEmb or (cfg.headDim mod 4) != 0:
    result.gguf.close()
    raise newException(ValueError, "vision headDim must be divisible by 4, got " & $cfg.headDim)

  var meanArr: seq[float32]
  if result.gguf.getKvArrF32("clip.vision.image_mean", meanArr) and meanArr.len >= 3:
    cfg.imageMean = [meanArr[0], meanArr[1], meanArr[2]]
  else:
    cfg.imageMean = [0.5'f32, 0.5'f32, 0.5'f32]
  var stdArr: seq[float32]
  if result.gguf.getKvArrF32("clip.vision.image_std", stdArr) and stdArr.len >= 3:
    cfg.imageStd = [stdArr[0], stdArr[1], stdArr[2]]
  else:
    cfg.imageStd = [0.5'f32, 0.5'f32, 0.5'f32]

  var deepstackFlags: seq[bool]
  if result.gguf.getKvArrBool("clip.vision.is_deepstack_layers", deepstackFlags):
    for fl in deepstackFlags:
      if fl:
        result.gguf.close()
        raise newException(ValueError, "deepstack vision layers are not yet supported")

  let patchArea = int64(cfg.patchSize * cfg.patchSize * cfg.mergeSize * cfg.mergeSize)
  let capTokens = if maxImageTokens > 0: maxImageTokens else: DefaultVisionMaxTokens
  cfg.minPixels = int64(DefaultVisionMinTokens) * patchArea
  cfg.maxPixels = int64(capTokens) * patchArea

  # Pre-merge Conv3D temporal patch weights: W_patch = patch_embd.weight + patch_embd.weight.1.
  let patchDim = 3 * cfg.patchSize * cfg.patchSize
  let w0 = readF32TensorHost(result.gguf, requireInfo(result.infos, "v.patch_embd.weight"))
  if w0.len != cfg.nEmb * patchDim:
    result.gguf.close()
    raise newException(ValueError, "unexpected v.patch_embd.weight elem count: " & $w0.len)
  result.patchWeightHost = w0
  if result.infos.hasKey("v.patch_embd.weight.1"):
    let w1 = readF32TensorHost(result.gguf, result.infos["v.patch_embd.weight.1"])
    if w1.len != w0.len:
      result.gguf.close()
      raise newException(ValueError, "v.patch_embd.weight.1 size mismatch")
    for i in 0 ..< w0.len:
      result.patchWeightHost[i] += w1[i]

  # Learned 2D position embeddings [posGridSide * posGridSide, nEmb] kept on host for bilinear resize.
  let posInfo = requireInfo(result.infos, "v.position_embd.weight")
  result.posEmbHost = readF32TensorHost(result.gguf, posInfo)
  let nPosGrid = int(posInfo.ne[1])
  cfg.posGridSide = int(math.round(math.sqrt(float64(nPosGrid))))
  if cfg.posGridSide * cfg.posGridSide != nPosGrid or int(posInfo.ne[0]) != cfg.nEmb:
    result.gguf.close()
    raise newException(ValueError, "unexpected v.position_embd.weight shape")

  result.cfg = cfg

  # Decide GPU-resident vs host-streamed mode based on flag and available VRAM headroom.
  result.hostResident = case hostMode
    of hemOn: true
    of hemOff: false
    of hemAuto:
      when HippoRuntime == "HIP":
        let freeVram = queryFreeVramBytes()
        freeVram >= 0'i64 and freeVram < HostMmprojAutoVramHeadroomBytes
      else:
        false

  if not result.hostResident:
    result.patchWeightGpu = uploadHostF32Matrix(result.patchWeightHost, patchDim, cfg.nEmb)
    result.patchBiasGpu = uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, "v.patch_embd.bias"))
    result.postLnWGpu = uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, "v.post_ln.weight"))
    result.postLnBGpu = uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, "v.post_ln.bias"))

    let mergedDim = cfg.nEmb * cfg.mergeSize * cfg.mergeSize
    result.mm0WGpu = uploadRawTensorToGpu(result.gguf, requireInfo(result.infos, "mm.0.weight"),
                                          mergedDim, mergedDim)
    result.mm0BGpu = uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, "mm.0.bias"))
    result.mm2WGpu = uploadRawTensorToGpu(result.gguf, requireInfo(result.infos, "mm.2.weight"),
                                          mergedDim, cfg.projDim)
    result.mm2BGpu = uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, "mm.2.bias"))

    result.layersGpu = newSeq[VisionLayerGpu](cfg.nLayer)
    for l in 0 ..< cfg.nLayer:
      let p = &"v.blk.{l}."
      result.layersGpu[l] = VisionLayerGpu(
        ln1W: uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, p & "ln1.weight")),
        ln1B: uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, p & "ln1.bias")),
        qkvW: uploadRawTensorToGpu(result.gguf, requireInfo(result.infos, p & "attn_qkv.weight"),
                                   cfg.nEmb, cfg.nEmb * 3),
        qkvB: uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, p & "attn_qkv.bias")),
        outW: uploadRawTensorToGpu(result.gguf, requireInfo(result.infos, p & "attn_out.weight"),
                                   cfg.nEmb, cfg.nEmb),
        outB: uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, p & "attn_out.bias")),
        ln2W: uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, p & "ln2.weight")),
        ln2B: uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, p & "ln2.bias")),
        ffnUpW: uploadRawTensorToGpu(result.gguf, requireInfo(result.infos, p & "ffn_up.weight"),
                                     cfg.nEmb, cfg.nFfn),
        ffnUpB: uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, p & "ffn_up.bias")),
        ffnDownW: uploadRawTensorToGpu(result.gguf, requireInfo(result.infos, p & "ffn_down.weight"),
                                       cfg.nFfn, cfg.nEmb, padColsTo64 = true),
        ffnDownB: uploadVecF32ToGpu(result.gguf, requireInfo(result.infos, p & "ffn_down.bias")),
      )

  result.work = VisionWorkRef()
  result.embedCache = new(seq[EncodedImage])
  result.loaded = true

proc closeVisionModel*(vm: var VisionModel) =
  ## Release all mmproj GGUF mappings and GPU buffers.
  vm.layersGpu.setLen(0)
  vm.patchWeightHost.setLen(0)
  vm.posEmbHost.setLen(0)
  vm.work = nil
  if vm.embedCache != nil:
    vm.embedCache[].setLen(0)
  if vm.gguf.data != nil or vm.gguf.shards.len > 0:
    vm.gguf.close()
  vm.loaded = false

proc resizePosEmbForImage(vm: VisionModel, nPatchesX, nPatchesY: int): seq[float32] =
  ## Bilinearly resize learned 2D position embeddings (align_corners=true) into 2x2 merge block order.
  let srcSide = vm.cfg.posGridSide
  let nEmb = vm.cfg.nEmb
  let mergeSize = vm.cfg.mergeSize
  let gx = nPatchesX div mergeSize
  let gy = nPatchesY div mergeSize
  let nPos = nPatchesX * nPatchesY
  result = newSeq[float32](nPos * nEmb)

  let scaleY = if nPatchesY > 1: float32(srcSide - 1) / float32(nPatchesY - 1) else: 0.0'f32
  let scaleX = if nPatchesX > 1: float32(srcSide - 1) / float32(nPatchesX - 1) else: 0.0'f32

  var patchIdx = 0
  for ty in 0 ..< gy:
    for tx in 0 ..< gx:
      for dy in 0 ..< mergeSize:
        for dx in 0 ..< mergeSize:
          let py = ty * mergeSize + dy
          let px = tx * mergeSize + dx
          let dstOff = patchIdx * nEmb
          if nPatchesX == srcSide and nPatchesY == srcSide:
            let srcOff = (py * srcSide + px) * nEmb
            copyMem(addr result[dstOff], unsafeAddr vm.posEmbHost[srcOff], nEmb * sizeof(float32))
          else:
            let fy = float32(py) * scaleY
            let fx = float32(px) * scaleX
            let y0 = int(math.floor(fy))
            let x0 = int(math.floor(fx))
            let y1 = min(y0 + 1, srcSide - 1)
            let x1 = min(x0 + 1, srcSide - 1)
            let wy = fy - float32(y0)
            let wx = fx - float32(x0)
            let w00 = (1.0'f32 - wy) * (1.0'f32 - wx)
            let w01 = (1.0'f32 - wy) * wx
            let w10 = wy * (1.0'f32 - wx)
            let w11 = wy * wx
            let s00 = (y0 * srcSide + x0) * nEmb
            let s01 = (y0 * srcSide + x1) * nEmb
            let s10 = (y1 * srcSide + x0) * nEmb
            let s11 = (y1 * srcSide + x1) * nEmb
            for d in 0 ..< nEmb:
              result[dstOff + d] = w00 * vm.posEmbHost[s00 + d] +
                                   w01 * vm.posEmbHost[s01 + d] +
                                   w10 * vm.posEmbHost[s10 + d] +
                                   w11 * vm.posEmbHost[s11 + d]
          inc patchIdx

proc runLinearMaybeFp16(dst, xF32, xFp16: pointer, w: GpuQuantMatrix,
                        seqLen: int, stream: HippoStream, srcCols = 0) =
  ## Run BF16/F32 linear projection using fast FP16-input WMMA when aligned and seqLen >= 64.
  when HippoRuntime == "HIP" and declared(hippoWmmaF32_16x16x16_f16):
    if w.qType == GgmlTypeBF16 and xFp16 != nil and seqLen >= 64 and (w.nCols and 63) == 0:
      if srcCols > 0 and srcCols < w.nCols:
        gpuConvertF32ToF16Padded(xFp16, xF32, seqLen, srcCols, w.nCols, stream)
      else:
        gpuConvertF32ToF16(xFp16, xF32, seqLen * w.nCols, stream)
      gpuLinear(dst, xFp16, w, seqLen, stream, xIsFp16 = true)
      return
  if srcCols > 0 and srcCols < w.nCols:
    var padF32 = allocGpuBuf(seqLen * w.nCols * sizeof(float32))
    gpuPadF32Rows(padF32.devPtr, xF32, seqLen, srcCols, w.nCols, stream)
    gpuLinear(dst, padF32.devPtr, w, seqLen, stream)
    hippoStreamSynchronize(stream)
    return
  gpuLinear(dst, xF32, w, seqLen, stream)

proc encodeImage*(vm: VisionModel, img: RgbImage, imageHash: uint64,
                  stream: HippoStream): EncodedImage =
  ## Encode an RGB image through the Qwen3-VL / Qwen4 ViT + 2x2 spatial merger into [nx*ny, projDim] embeddings.
  if not vm.loaded:
    raise newException(ValueError, "vision model is not loaded")

  if vm.embedCache != nil and imageHash != 0'u64:
    for idx in 0 ..< vm.embedCache[].len:
      if vm.embedCache[][idx].imageHash == imageHash:
        result = vm.embedCache[][idx]
        result.encodeMs = 0.0
        if idx != vm.embedCache[].len - 1:
          let hit = vm.embedCache[][idx]
          vm.embedCache[].delete(idx)
          vm.embedCache[].add(hit)
        return

  let t0 = epochTime()
  let cfg = vm.cfg
  let factor = cfg.patchSize * cfg.mergeSize
  let (targetW, targetH) = smartResizeQwen3Vl(img.width, img.height, factor,
                                              cfg.minPixels, cfg.maxPixels)
  let resized = resizeBicubicPillow(img, targetW, targetH)
  let nPatchesX = resized.width div cfg.patchSize
  let nPatchesY = resized.height div cfg.patchSize
  let gx = nPatchesX div cfg.mergeSize
  let gy = nPatchesY div cfg.mergeSize
  let nPos = nPatchesX * nPatchesY
  let nMerged = gx * gy
  let patchDim = 3 * cfg.patchSize * cfg.patchSize
  let mergedDim = cfg.nEmb * cfg.mergeSize * cfg.mergeSize

  let patchesHost = packPatchesQwen3Vl(resized, cfg.patchSize, cfg.mergeSize,
                                       cfg.imageMean, cfg.imageStd)
  let posEmbResized = resizePosEmbForImage(vm, nPatchesX, nPatchesY)

  # Build 2D vision RoPE coordinate vectors in 2x2 merge block order.
  var posYHost = newSeq[cint](nPos)
  var posXHost = newSeq[cint](nPos)
  var pIdx = 0
  for ty in 0 ..< gy:
    for tx in 0 ..< gx:
      for dy in 0 ..< cfg.mergeSize:
        for dx in 0 ..< cfg.mergeSize:
          posYHost[pIdx] = cint(ty * cfg.mergeSize + dy)
          posXHost[pIdx] = cint(tx * cfg.mergeSize + dx)
          inc pIdx

  # Reuse persistent activation workspace when GPU-resident (zero hipMalloc/hipFree per image);
  # allocate transiently when hostResident so --host-mmproj stays ~0 persistent VRAM.
  let nFfnPad = (cfg.nFfn + 63) and (not 63)
  let canPadDown = when HippoRuntime == "HIP" and declared(hippoWmmaF32_16x16x16_f16): nPos >= 64 else: false
  let maxHiddenElems = max(nPos * cfg.nFfn, max(nPos * cfg.nEmb * 3, nMerged * mergedDim))
  let workRef = if (not vm.hostResident) and vm.work != nil: vm.work else: VisionWorkRef()
  ensureGpuBuf(workRef.xBuf, nPos * cfg.nEmb * sizeof(float32))
  ensureGpuBuf(workRef.curBuf, nPos * cfg.nEmb * sizeof(float32))
  ensureGpuBuf(workRef.scratchBuf, maxHiddenElems * sizeof(float32))
  ensureGpuBuf(workRef.auxBuf, max(nPos * cfg.nEmb, max(nPos * patchDim, nMerged * cfg.projDim)) * sizeof(float32))
  ensureGpuBuf(workRef.xFp16Buf, max(nPos * nFfnPad, max(nPos * cfg.nEmb, nMerged * mergedDim)) * sizeof(uint16))
  ensureGpuBuf(workRef.posYBuf, nPos * sizeof(cint))
  ensureGpuBuf(workRef.posXBuf, nPos * sizeof(cint))
  let xBuf = workRef.xBuf
  let curBuf = workRef.curBuf
  let scratchBuf = workRef.scratchBuf
  let auxBuf = workRef.auxBuf
  let xFp16Buf = workRef.xFp16Buf
  let posYBuf = workRef.posYBuf
  let posXBuf = workRef.posXBuf

  let canDirectFp16 = when HippoRuntime == "HIP" and declared(hippoWmmaF32_16x16x16_f16):
    nPos >= 64 and (cfg.nEmb and 63) == 0
  else:
    false

  # Pre-allocate staging buffers once when hostResident so no mid-stream reallocation occurs.
  var stageMatA, stageMatPad, stageVecA, stageVecB: GpuBuf
  if vm.hostResident:
    let maxWeightBytes = max(max(patchDim * cfg.nEmb * sizeof(float32),
                                 max(cfg.nEmb * cfg.nEmb * 3 * sizeof(uint16),
                                     cfg.nEmb * nFfnPad * sizeof(uint16))),
                             mergedDim * mergedDim * sizeof(uint16))
    let maxVecBytes = max(max(cfg.nEmb * 3, cfg.nFfn), mergedDim) * sizeof(float32)
    stageMatA = allocGpuBuf(maxWeightBytes)
    if canPadDown and (cfg.nFfn and 63) != 0:
      stageMatPad = allocGpuBuf(cfg.nEmb * nFfnPad * sizeof(uint16))
    stageVecA = allocGpuBuf(maxVecBytes)
    stageVecB = allocGpuBuf(maxVecBytes)

  hippoMemcpyAsync(posYBuf.devPtr, addr posYHost[0], nPos * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(posXBuf.devPtr, addr posXHost[0], nPos * sizeof(cint), HippoMemcpyHostToDevice, stream)

  # 1. Patch embedding: x = patches @ patchWeight^T + patchBias + learnedPosEmb.
  hippoMemcpyAsync(auxBuf.devPtr, unsafeAddr patchesHost[0],
                   patchesHost.len * sizeof(float32), HippoMemcpyHostToDevice, stream)
  if vm.hostResident:
    hippoMemcpyAsync(stageMatA.devPtr, unsafeAddr vm.patchWeightHost[0],
                     vm.patchWeightHost.len * sizeof(float32), HippoMemcpyHostToDevice, stream)
    let patchMat = GpuQuantMatrix(buf: stageMatA, nCols: patchDim, nRows: cfg.nEmb, qType: GgmlTypeF32)
    let pb = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, "v.patch_embd.bias"), stageVecA, stream)
    gpuLinear(xBuf.devPtr, auxBuf.devPtr, patchMat, nPos, stream)
    gpuAddBias(xBuf.devPtr, pb.devPtr, nPos, cfg.nEmb, stream)
  else:
    gpuLinear(xBuf.devPtr, auxBuf.devPtr, vm.patchWeightGpu, nPos, stream)
    gpuAddBias(xBuf.devPtr, vm.patchBiasGpu.devPtr, nPos, cfg.nEmb, stream)

  hippoMemcpyAsync(curBuf.devPtr, unsafeAddr posEmbResized[0],
                   posEmbResized.len * sizeof(float32), HippoMemcpyHostToDevice, stream)
  gpuAddResidualVec(xBuf.devPtr, xBuf.devPtr, curBuf.devPtr, nPos * cfg.nEmb, stream)

  # 2. Run 27 Qwen3-VL ViT transformer blocks.
  for l in 0 ..< cfg.nLayer:
    var ln1W, ln1B, qkvB, outB, ln2W, ln2B, ffnUpB, ffnDownB: GpuBuf
    var qkvW, outW, ffnUpW, ffnDownW: GpuQuantMatrix
    let p = &"v.blk.{l}."

    if vm.hostResident:
      let qkvInfo = requireInfo(vm.infos, p & "attn_qkv.weight")
      ln1W = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "ln1.weight"), stageVecA, stream)
      ln1B = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "ln1.bias"), stageVecB, stream)
      if canDirectFp16 and qkvInfo.elemType == GgmlTypeBF16:
        gpuLayerNorm(xFp16Buf.devPtr, xBuf.devPtr, ln1W.devPtr, ln1B.devPtr,
                     nPos, cfg.nEmb, cfg.eps, stream, outIsFp16 = true)
        qkvW = loadTensorIntoStagingMat(vm.gguf, qkvInfo, cfg.nEmb, cfg.nEmb * 3, stageMatA, stream)
        qkvB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "attn_qkv.bias"), stageVecA, stream)
        gpuLinear(scratchBuf.devPtr, xFp16Buf.devPtr, qkvW, nPos, stream, xIsFp16 = true)
      else:
        gpuLayerNorm(curBuf.devPtr, xBuf.devPtr, ln1W.devPtr, ln1B.devPtr, nPos, cfg.nEmb, cfg.eps, stream)
        qkvW = loadTensorIntoStagingMat(vm.gguf, qkvInfo, cfg.nEmb, cfg.nEmb * 3, stageMatA, stream)
        qkvB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "attn_qkv.bias"), stageVecA, stream)
        runLinearMaybeFp16(scratchBuf.devPtr, curBuf.devPtr, xFp16Buf.devPtr, qkvW, nPos, stream)
      gpuAddBias(scratchBuf.devPtr, qkvB.devPtr, nPos, cfg.nEmb * 3, stream)

      gpuVisionRope2d(scratchBuf.devPtr, posYBuf.devPtr, posXBuf.devPtr,
                      nPos, cfg.nHead, cfg.headDim, cfg.ropeTheta, stream)
      let outInfo = requireInfo(vm.infos, p & "attn_out.weight")
      if canDirectFp16 and outInfo.elemType == GgmlTypeBF16:
        gpuVisionBidirectionalAttn(xFp16Buf.devPtr, scratchBuf.devPtr, nPos, cfg.nHead, cfg.headDim,
                                   stream, outIsFp16 = true)
        outW = loadTensorIntoStagingMat(vm.gguf, outInfo, cfg.nEmb, cfg.nEmb, stageMatA, stream)
        outB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "attn_out.bias"), stageVecA, stream)
        gpuLinear(curBuf.devPtr, xFp16Buf.devPtr, outW, nPos, stream, xIsFp16 = true)
      else:
        gpuVisionBidirectionalAttn(auxBuf.devPtr, scratchBuf.devPtr, nPos, cfg.nHead, cfg.headDim, stream)
        outW = loadTensorIntoStagingMat(vm.gguf, outInfo, cfg.nEmb, cfg.nEmb, stageMatA, stream)
        outB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "attn_out.bias"), stageVecA, stream)
        runLinearMaybeFp16(curBuf.devPtr, auxBuf.devPtr, xFp16Buf.devPtr, outW, nPos, stream)
      gpuAddBiasResidual(xBuf.devPtr, curBuf.devPtr, outB.devPtr, nPos, cfg.nEmb, stream)

      let ffnUpInfo = requireInfo(vm.infos, p & "ffn_up.weight")
      let ffnDownInfo = requireInfo(vm.infos, p & "ffn_down.weight")
      ln2W = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "ln2.weight"), stageVecA, stream)
      ln2B = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "ln2.bias"), stageVecB, stream)
      if canDirectFp16 and ffnUpInfo.elemType == GgmlTypeBF16:
        gpuLayerNorm(xFp16Buf.devPtr, xBuf.devPtr, ln2W.devPtr, ln2B.devPtr,
                     nPos, cfg.nEmb, cfg.eps, stream, outIsFp16 = true)
        ffnUpW = loadTensorIntoStagingMat(vm.gguf, ffnUpInfo, cfg.nEmb, cfg.nFfn, stageMatA, stream)
        ffnUpB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "ffn_up.bias"), stageVecA, stream)
        gpuLinear(scratchBuf.devPtr, xFp16Buf.devPtr, ffnUpW, nPos, stream, xIsFp16 = true)
      else:
        gpuLayerNorm(curBuf.devPtr, xBuf.devPtr, ln2W.devPtr, ln2B.devPtr, nPos, cfg.nEmb, cfg.eps, stream)
        ffnUpW = loadTensorIntoStagingMat(vm.gguf, ffnUpInfo, cfg.nEmb, cfg.nFfn, stageMatA, stream)
        ffnUpB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "ffn_up.bias"), stageVecA, stream)
        runLinearMaybeFp16(scratchBuf.devPtr, curBuf.devPtr, xFp16Buf.devPtr, ffnUpW, nPos, stream)

      if canDirectFp16 and ffnDownInfo.elemType == GgmlTypeBF16 and canPadDown:
        gpuAddBiasGeluToF16Padded(xFp16Buf.devPtr, scratchBuf.devPtr, ffnUpB.devPtr,
                                  nPos, cfg.nFfn, nFfnPad, stream)
        ffnDownW = loadTensorIntoStagingMat(vm.gguf, ffnDownInfo, cfg.nFfn, cfg.nEmb, stageMatA, stream,
                                            padStageBuf = addr stageMatPad)
        ffnDownB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "ffn_down.bias"), stageVecA, stream)
        gpuLinear(curBuf.devPtr, xFp16Buf.devPtr, ffnDownW, nPos, stream, xIsFp16 = true)
      else:
        gpuAddBiasGelu(scratchBuf.devPtr, ffnUpB.devPtr, nPos, cfg.nFfn, stream)
        ffnDownW = loadTensorIntoStagingMat(vm.gguf, ffnDownInfo, cfg.nFfn, cfg.nEmb, stageMatA, stream,
                                            padStageBuf = (if canPadDown: addr stageMatPad else: nil))
        ffnDownB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, p & "ffn_down.bias"), stageVecA, stream)
        runLinearMaybeFp16(curBuf.devPtr, scratchBuf.devPtr,
                           (if canPadDown: xFp16Buf.devPtr else: nil),
                           ffnDownW, nPos, stream, srcCols = cfg.nFfn)
      gpuAddBiasResidual(xBuf.devPtr, curBuf.devPtr, ffnDownB.devPtr, nPos, cfg.nEmb, stream)
    else:
      let lw = vm.layersGpu[l]
      if canDirectFp16 and lw.qkvW.qType == GgmlTypeBF16:
        gpuLayerNorm(xFp16Buf.devPtr, xBuf.devPtr, lw.ln1W.devPtr, lw.ln1B.devPtr,
                     nPos, cfg.nEmb, cfg.eps, stream, outIsFp16 = true)
        gpuLinear(scratchBuf.devPtr, xFp16Buf.devPtr, lw.qkvW, nPos, stream, xIsFp16 = true)
      else:
        gpuLayerNorm(curBuf.devPtr, xBuf.devPtr, lw.ln1W.devPtr, lw.ln1B.devPtr, nPos, cfg.nEmb, cfg.eps, stream)
        runLinearMaybeFp16(scratchBuf.devPtr, curBuf.devPtr, xFp16Buf.devPtr, lw.qkvW, nPos, stream)
      gpuAddBias(scratchBuf.devPtr, lw.qkvB.devPtr, nPos, cfg.nEmb * 3, stream)
      gpuVisionRope2d(scratchBuf.devPtr, posYBuf.devPtr, posXBuf.devPtr,
                      nPos, cfg.nHead, cfg.headDim, cfg.ropeTheta, stream)
      if canDirectFp16 and lw.outW.qType == GgmlTypeBF16:
        gpuVisionBidirectionalAttn(xFp16Buf.devPtr, scratchBuf.devPtr, nPos, cfg.nHead, cfg.headDim,
                                   stream, outIsFp16 = true)
        gpuLinear(curBuf.devPtr, xFp16Buf.devPtr, lw.outW, nPos, stream, xIsFp16 = true)
      else:
        gpuVisionBidirectionalAttn(auxBuf.devPtr, scratchBuf.devPtr, nPos, cfg.nHead, cfg.headDim, stream)
        runLinearMaybeFp16(curBuf.devPtr, auxBuf.devPtr, xFp16Buf.devPtr, lw.outW, nPos, stream)
      gpuAddBiasResidual(xBuf.devPtr, curBuf.devPtr, lw.outB.devPtr, nPos, cfg.nEmb, stream)

      if canDirectFp16 and lw.ffnUpW.qType == GgmlTypeBF16:
        gpuLayerNorm(xFp16Buf.devPtr, xBuf.devPtr, lw.ln2W.devPtr, lw.ln2B.devPtr,
                     nPos, cfg.nEmb, cfg.eps, stream, outIsFp16 = true)
        gpuLinear(scratchBuf.devPtr, xFp16Buf.devPtr, lw.ffnUpW, nPos, stream, xIsFp16 = true)
      else:
        gpuLayerNorm(curBuf.devPtr, xBuf.devPtr, lw.ln2W.devPtr, lw.ln2B.devPtr, nPos, cfg.nEmb, cfg.eps, stream)
        runLinearMaybeFp16(scratchBuf.devPtr, curBuf.devPtr, xFp16Buf.devPtr, lw.ffnUpW, nPos, stream)
      if canDirectFp16 and lw.ffnDownW.qType == GgmlTypeBF16 and (lw.ffnDownW.nCols and 63) == 0:
        gpuAddBiasGeluToF16Padded(xFp16Buf.devPtr, scratchBuf.devPtr, lw.ffnUpB.devPtr,
                                  nPos, cfg.nFfn, lw.ffnDownW.nCols, stream)
        gpuLinear(curBuf.devPtr, xFp16Buf.devPtr, lw.ffnDownW, nPos, stream, xIsFp16 = true)
      else:
        gpuAddBiasGelu(scratchBuf.devPtr, lw.ffnUpB.devPtr, nPos, cfg.nFfn, stream)
        runLinearMaybeFp16(curBuf.devPtr, scratchBuf.devPtr,
                           (if lw.ffnDownW.nCols > cfg.nFfn: xFp16Buf.devPtr else: nil),
                           lw.ffnDownW, nPos, stream, srcCols = cfg.nFfn)
      gpuAddBiasResidual(xBuf.devPtr, curBuf.devPtr, lw.ffnDownB.devPtr, nPos, cfg.nEmb, stream)

  # 3. Post-LayerNorm + 2x2 spatial merger MLP ([nMerged, 4608] -> GELU -> [nMerged, 2048]).
  if vm.hostResident:
    let pW = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, "v.post_ln.weight"), stageVecA, stream)
    let pB = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, "v.post_ln.bias"), stageVecB, stream)
    gpuLayerNorm(curBuf.devPtr, xBuf.devPtr, pW.devPtr, pB.devPtr, nPos, cfg.nEmb, cfg.eps, stream)

    let mm0W = loadTensorIntoStagingMat(vm.gguf, requireInfo(vm.infos, "mm.0.weight"),
                                        mergedDim, mergedDim, stageMatA, stream)
    let mm0B = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, "mm.0.bias"), stageVecA, stream)
    runLinearMaybeFp16(scratchBuf.devPtr, curBuf.devPtr, xFp16Buf.devPtr, mm0W, nMerged, stream)
    gpuAddBiasGelu(scratchBuf.devPtr, mm0B.devPtr, nMerged, mergedDim, stream)

    let mm2W = loadTensorIntoStagingMat(vm.gguf, requireInfo(vm.infos, "mm.2.weight"),
                                        mergedDim, cfg.projDim, stageMatA, stream)
    let mm2B = loadVecIntoStagingBuf(vm.gguf, requireInfo(vm.infos, "mm.2.bias"), stageVecA, stream)
    runLinearMaybeFp16(auxBuf.devPtr, scratchBuf.devPtr, xFp16Buf.devPtr, mm2W, nMerged, stream)
    gpuAddBias(auxBuf.devPtr, mm2B.devPtr, nMerged, cfg.projDim, stream)
  else:
    gpuLayerNorm(curBuf.devPtr, xBuf.devPtr, vm.postLnWGpu.devPtr, vm.postLnBGpu.devPtr,
                 nPos, cfg.nEmb, cfg.eps, stream)
    runLinearMaybeFp16(scratchBuf.devPtr, curBuf.devPtr, xFp16Buf.devPtr, vm.mm0WGpu, nMerged, stream)
    gpuAddBiasGelu(scratchBuf.devPtr, vm.mm0BGpu.devPtr, nMerged, mergedDim, stream)
    runLinearMaybeFp16(auxBuf.devPtr, scratchBuf.devPtr, xFp16Buf.devPtr, vm.mm2WGpu, nMerged, stream)
    gpuAddBias(auxBuf.devPtr, vm.mm2BGpu.devPtr, nMerged, cfg.projDim, stream)

  hippoStreamSynchronize(stream)

  result.nx = gx
  result.ny = gy
  result.nTokens = nMerged
  result.dim = cfg.projDim
  result.imageHash = imageHash
  result.embeddings = newSeq[float32](nMerged * cfg.projDim)
  hippoMemcpy(addr result.embeddings[0], auxBuf.devPtr,
              result.embeddings.len * sizeof(float32), HippoMemcpyDeviceToHost)
  result.encodeMs = (epochTime() - t0) * 1000.0
  if vm.embedCache != nil and imageHash != 0'u64:
    if vm.embedCache[].len >= VisionEmbedCacheEntries:
      vm.embedCache[].delete(0)
    vm.embedCache[].add(result)
