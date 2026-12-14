## Multimodal image decoding (PNG/JPEG/WebP/BMP/GIF) and Qwen3-VL / Qwen4 preprocessing.

import
  std/[base64, dynlib, math, os, osproc, streams, strutils]

{.compile: "c_src/stb_image_wrap.c".}

proc hippo_stbi_load_rgb_from_memory(buffer: ptr uint8, len: cint,
                                     outW, outH: ptr cint): ptr uint8 {.importc, cdecl.}
proc hippo_stbi_failure_reason(): cstring {.importc, cdecl.}
proc hippo_stbi_image_free(p: pointer) {.importc, cdecl.}

const
  BicubicPrecisionBits = 22
  BicubicFilterSupport = 2.0
  BicubicCoeffA = -0.5
  MaxImageDim = 16384
  MaxDecodedImageBytes = 64 * 1024 * 1024
  FnvOffsetBasis = 14695981039346656037'u64
  FnvPrime = 1099511628211'u64

type
  RgbImage* = object
    width*: int
    height*: int
    data*: seq[uint8]

  WebPDecodeRGBProc = proc(data: ptr uint8, dataSize: csize_t,
                           width, height: ptr cint): ptr uint8 {.cdecl.}
  WebPFreeProc = proc(p: pointer) {.cdecl.}

var
  webpLibChecked = false
  webpDecodeRgbFn: WebPDecodeRGBProc = nil
  webpFreeFn: WebPFreeProc = nil

proc ensureWebpLib() =
  ## Lazily load libwebp via dynlib for zero-dependency WebP decoding when available.
  if webpLibChecked:
    return
  webpLibChecked = true
  for libName in ["libwebp.so.7", "libwebp.so", "libwebp.so.6"]:
    let h = loadLib(libName)
    if h != nil:
      let dec = cast[WebPDecodeRGBProc](symAddr(h, "WebPDecodeRGB"))
      let fre = cast[WebPFreeProc](symAddr(h, "WebPFree"))
      if dec != nil and fre != nil:
        webpDecodeRgbFn = dec
        webpFreeFn = fre
        return
      unloadLib(h)

proc isWebpHeader(raw: string): bool =
  ## Return true if raw bytes begin with a RIFF....WEBP container header.
  raw.len >= 12 and raw[0 .. 3] == "RIFF" and raw[8 .. 11] == "WEBP"

proc decodeWebpBytes(raw: string): RgbImage =
  ## Decode WebP image bytes into packed RGB8 via libwebp or ffmpeg fallback.
  ensureWebpLib()
  if webpDecodeRgbFn != nil and webpFreeFn != nil:
    var w: cint = 0
    var h: cint = 0
    let pixels = webpDecodeRgbFn(cast[ptr uint8](unsafeAddr raw[0]), csize_t(raw.len), addr w, addr h)
    if pixels == nil or w <= 0 or h <= 0:
      raise newException(ValueError, "libwebp failed to decode WebP image")
    defer: webpFreeFn(pixels)
    if int(w) > MaxImageDim or int(h) > MaxImageDim:
      raise newException(ValueError, "decoded WebP image exceeds max dimension")
    result.width = int(w)
    result.height = int(h)
    let nBytes = result.width * result.height * 3
    result.data = newSeq[uint8](nBytes)
    copyMem(addr result.data[0], pixels, nBytes)
    return

  let ffmpegPath = findExe("ffmpeg")
  if ffmpegPath.len == 0:
    raise newException(ValueError, "WebP image decoding requires libwebp or ffmpeg")
  let p = startProcess(ffmpegPath, args = [
    "-v", "error", "-f", "webp_pipe", "-i", "pipe:0",
    "-f", "image2pipe", "-vcodec", "png", "pipe:1"
  ], options = {})
  try:
    p.inputStream.write(raw)
    p.inputStream.close()
    let pngBytes = p.outputStream.readAll()
    let code = p.waitForExit()
    if code != 0 or pngBytes.len == 0:
      raise newException(ValueError, "ffmpeg failed to decode WebP image")
    var w: cint = 0
    var h: cint = 0
    let pixels = hippo_stbi_load_rgb_from_memory(
      cast[ptr uint8](unsafeAddr pngBytes[0]), cint(pngBytes.len), addr w, addr h)
    if pixels == nil or w <= 0 or h <= 0:
      raise newException(ValueError, "failed to decode converted WebP PNG bytes")
    defer: hippo_stbi_image_free(pixels)
    result.width = int(w)
    result.height = int(h)
    let nBytes = result.width * result.height * 3
    result.data = newSeq[uint8](nBytes)
    copyMem(addr result.data[0], pixels, nBytes)
  finally:
    p.close()

proc hashImageBytes*(raw: string): uint64 =
  ## Compute a deterministic 64-bit FNV-1a hash of raw image bytes for prefix-cache keying.
  result = FnvOffsetBasis
  for ch in raw:
    result = (result xor uint64(uint8(ch))) * FnvPrime

proc decodeImageBytes*(raw: string): RgbImage =
  ## Decode PNG, JPEG, WebP, BMP, GIF, or TGA image bytes into tightly packed RGB8.
  if raw.len == 0:
    raise newException(ValueError, "empty image payload")
  if raw.len > MaxDecodedImageBytes:
    raise newException(ValueError, "image payload exceeds 64 MiB limit")
  if isWebpHeader(raw):
    return decodeWebpBytes(raw)

  var w: cint = 0
  var h: cint = 0
  let pixels = hippo_stbi_load_rgb_from_memory(
    cast[ptr uint8](unsafeAddr raw[0]), cint(raw.len), addr w, addr h)
  if pixels == nil or w <= 0 or h <= 0:
    let reason = $hippo_stbi_failure_reason()
    raise newException(ValueError, "failed to decode image: " & reason)
  defer: hippo_stbi_image_free(pixels)
  if int(w) > MaxImageDim or int(h) > MaxImageDim:
    raise newException(ValueError, "decoded image exceeds max dimension")

  result.width = int(w)
  result.height = int(h)
  let nBytes = result.width * result.height * 3
  result.data = newSeq[uint8](nBytes)
  copyMem(addr result.data[0], pixels, nBytes)

proc resolveImageBytes*(urlOrPath: string, allowFilePath = false): string =
  ## Resolve a data:image/...;base64,... URI (or optional local file path) into raw image bytes.
  let s = urlOrPath.strip()
  if s.len == 0:
    raise newException(ValueError, "empty image_url")
  if s.startsWith("data:"):
    let commaIdx = s.find(',')
    if commaIdx < 0:
      raise newException(ValueError, "invalid data URI: missing comma separator")
    let meta = s[0 ..< commaIdx].toLowerAscii()
    if ";base64" notin meta:
      raise newException(ValueError, "unsupported image data URI encoding (expected ;base64)")
    let b64 = s[commaIdx + 1 .. ^1].replace("\r", "").replace("\n", "").replace(" ", "")
    return decode(b64)
  if s.startsWith("http://") or s.startsWith("https://"):
    raise newException(ValueError, "remote HTTP(S) image_url is not supported; pass a base64 data: URI")
  if allowFilePath:
    if not fileExists(s):
      raise newException(IOError, "image file not found: " & s)
    return readFile(s)
  raise newException(ValueError, "unsupported image_url scheme (expected data:image/...;base64,...)")

proc decodeImageDataUrl*(urlOrPath: string, allowFilePath = false): tuple[img: RgbImage, hash: uint64] =
  ## Decode a data URI (or allowed local path) into an RGB image and its raw content hash.
  let raw = resolveImageBytes(urlOrPath, allowFilePath = allowFilePath)
  (decodeImageBytes(raw), hashImageBytes(raw))

proc roundHalfEven(x: float64): int =
  ## Round a floating-point value to nearest integer with ties to even (matching Python round / std::nearbyint).
  let f = floor(x)
  let diff = x - f
  if diff < 0.5:
    return int(f)
  if diff > 0.5:
    return int(f) + 1
  let fi = int(f)
  if (fi and 1) == 0: fi else: fi + 1

proc smartResizeQwen3Vl*(width, height, factor: int,
                         minPixels, maxPixels: int64): tuple[w, h: int] =
  ## Compute Qwen3-VL / Qwen4 smart_resize dimensions aligned to factor = patchSize * mergeSize.
  if width <= 0 or height <= 0 or factor <= 0:
    raise newException(ValueError, "invalid image or factor dimensions for smartResizeQwen3Vl")
  let h = float64(height)
  let w = float64(width)
  var hBar = roundHalfEven(h / float64(factor)) * factor
  var wBar = roundHalfEven(w / float64(factor)) * factor
  if int64(hBar) * int64(wBar) > maxPixels:
    let beta = sqrt((h * w) / float64(maxPixels))
    hBar = int(floor(h / beta / float64(factor))) * factor
    wBar = int(floor(w / beta / float64(factor))) * factor
  elif int64(hBar) * int64(wBar) < minPixels:
    let beta = sqrt(float64(minPixels) / (h * w))
    hBar = int(ceil(h * beta / float64(factor))) * factor
    wBar = int(ceil(w * beta / float64(factor))) * factor
  (max(factor, wBar), max(factor, hBar))

proc bicubicWeight(xIn: float64): float64 =
  ## Evaluate Pillow bicubic (Catmull-Rom, a = -0.5) filter kernel at distance xIn.
  let x = abs(xIn)
  if x < 1.0:
    return ((BicubicCoeffA + 2.0) * x - (BicubicCoeffA + 3.0)) * x * x + 1.0
  if x < 2.0:
    return (((x - 5.0) * x + 8.0) * x - 4.0) * BicubicCoeffA
  0.0

proc clipU8(v: int32): uint8 =
  ## Clamp an int32 value into the uint8 range 0..255.
  if v < 0: 0'u8
  elif v > 255: 255'u8
  else: uint8(v)

proc precomputeBicubicWeights(inSize, outSize: int,
                              bounds: var seq[int],
                              weights: var seq[int32]): int =
  ## Precompute Pillow-exact 22-bit fixed-point separable bicubic filter coefficients.
  let scale = float64(inSize) / float64(outSize)
  let filterScale = if scale < 1.0: 1.0 else: scale
  let support = BicubicFilterSupport * filterScale
  let ksize = int(ceil(support)) * 2 + 1
  var preWeights = newSeq[float64](outSize * ksize)
  bounds.setLen(outSize * 2)

  for xx in 0 ..< outSize:
    let center = (float64(xx) + 0.5) * scale
    let ss = 1.0 / filterScale
    var xmin = int(center - support + 0.5)
    if xmin < 0:
      xmin = 0
    var xmax = int(center + support + 0.5)
    if xmax > inSize:
      xmax = inSize
    let xcnt = xmax - xmin
    var ww = 0.0
    for x in 0 ..< xcnt:
      let w = bicubicWeight((float64(x + xmin) - center + 0.5) * ss)
      preWeights[xx * ksize + x] = w
      ww += w
    if ww != 0.0:
      for x in 0 ..< xcnt:
        preWeights[xx * ksize + x] /= ww
    for x in xcnt ..< ksize:
      preWeights[xx * ksize + x] = 0.0
    bounds[xx * 2 + 0] = xmin
    bounds[xx * 2 + 1] = xcnt

  weights.setLen(outSize * ksize)
  let fxpScale = float64(1'i64 shl BicubicPrecisionBits)
  for i in 0 ..< outSize * ksize:
    let pw = preWeights[i]
    let rounded = pw * fxpScale + (if pw < 0.0: -0.5 else: 0.5)
    weights[i] = int32(rounded)
  ksize

proc resizeBicubicPillow*(img: RgbImage, outW, outH: int): RgbImage =
  ## Resize an RGB8 image using Pillow/llama.cpp exact separable 22-bit fixed-point bicubic resampling.
  if outW <= 0 or outH <= 0 or outW > MaxImageDim or outH > MaxImageDim:
    raise newException(ValueError, "invalid resize dimensions")
  if img.width == outW and img.height == outH:
    return img

  let needH = outW != img.width
  let needV = outH != img.height
  var curW = img.width
  var curH = img.height
  var curData = img.data

  if needH:
    var bounds: seq[int]
    var weights: seq[int32]
    let ksize = precomputeBicubicWeights(curW, outW, bounds, weights)
    var hOut = newSeq[uint8](outW * curH * 3)
    let bias = int32(1 shl (BicubicPrecisionBits - 1))
    for yy in 0 ..< curH:
      let srcRowOff = yy * curW * 3
      let dstRowOff = yy * outW * 3
      for xx in 0 ..< outW:
        let xmin = bounds[xx * 2 + 0]
        let xcnt = bounds[xx * 2 + 1]
        let wOff = xx * ksize
        var ss0 = bias
        var ss1 = bias
        var ss2 = bias
        var pOff = srcRowOff + xmin * 3
        for x in 0 ..< xcnt:
          let k = weights[wOff + x]
          ss0 += int32(curData[pOff + 0]) * k
          ss1 += int32(curData[pOff + 1]) * k
          ss2 += int32(curData[pOff + 2]) * k
          pOff += 3
        let dOff = dstRowOff + xx * 3
        hOut[dOff + 0] = clipU8(ss0 shr BicubicPrecisionBits)
        hOut[dOff + 1] = clipU8(ss1 shr BicubicPrecisionBits)
        hOut[dOff + 2] = clipU8(ss2 shr BicubicPrecisionBits)
    curData = hOut
    curW = outW

  if needV:
    var bounds: seq[int]
    var weights: seq[int32]
    let ksize = precomputeBicubicWeights(curH, outH, bounds, weights)
    let rowElems = curW * 3
    var vOut = newSeq[uint8](rowElems * outH)
    var acc = newSeq[int32](rowElems)
    let bias = int32(1 shl (BicubicPrecisionBits - 1))
    for yy in 0 ..< outH:
      let ymin = bounds[yy * 2 + 0]
      let ycnt = bounds[yy * 2 + 1]
      let wOff = yy * ksize
      for i in 0 ..< rowElems:
        acc[i] = bias
      for y in 0 ..< ycnt:
        let sOff = (ymin + y) * rowElems
        let k = weights[wOff + y]
        for i in 0 ..< rowElems:
          acc[i] += int32(curData[sOff + i]) * k
      let dOff = yy * rowElems
      for i in 0 ..< rowElems:
        vOut[dOff + i] = clipU8(acc[i] shr BicubicPrecisionBits)
    curData = vOut
    curH = outH

  RgbImage(width: curW, height: curH, data: curData)

proc packPatchesQwen3Vl*(img: RgbImage, patchSize, mergeSize: int,
                         mean, std: array[3, float32]): seq[float32] =
  ## Normalize an RGB image and pack patches in 2x2 spatial-merge block order [nPos, 3 * patchSize * patchSize].
  let factor = patchSize * mergeSize
  if img.width mod factor != 0 or img.height mod factor != 0:
    raise newException(ValueError, "image dimensions must be divisible by patchSize * mergeSize")
  let gx = img.width div factor
  let gy = img.height div factor
  let nPos = gx * gy * mergeSize * mergeSize
  let patchArea = patchSize * patchSize
  let patchDim = 3 * patchArea
  result = newSeq[float32](nPos * patchDim)

  var invScale: array[3, float32]
  var offset: array[3, float32]
  for c in 0 ..< 3:
    invScale[c] = 1.0'f32 / (255.0'f32 * std[c])
    offset[c] = -mean[c] / std[c]

  var patchIdx = 0
  for ty in 0 ..< gy:
    for tx in 0 ..< gx:
      for dy in 0 ..< mergeSize:
        for dx in 0 ..< mergeSize:
          let baseY = (ty * mergeSize + dy) * patchSize
          let baseX = (tx * mergeSize + dx) * patchSize
          let dstBase = patchIdx * patchDim
          for c in 0 ..< 3:
            let sc = invScale[c]
            let off = offset[c]
            let cOff = dstBase + c * patchArea
            for kh in 0 ..< patchSize:
              let rowOff = ((baseY + kh) * img.width + baseX) * 3 + c
              let dstRow = cOff + kh * patchSize
              for kw in 0 ..< patchSize:
                result[dstRow + kw] = float32(img.data[rowOff + kw * 3]) * sc + off
          inc patchIdx
