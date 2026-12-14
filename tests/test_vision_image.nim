## Unit tests for multimodal image decoding, Qwen3-VL smart_resize/bicubic/patch packing, and OpenAI multimodal request parsing.

import
  std/[json, os],
  hippo_leap/[responses_api, vision_image]

const
  # Valid 2x2 RGB PNG (red, green / blue, white).
  SamplePngBase64 = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAACXBIWXMAAAAAAAAAAQCEeRdzAAAAFUlEQVR4nGP8z8DA+J+BhZHhP5AFAB0rBASFmh0FAAAAAElFTkSuQmCC"
  # Valid 2x2 RGB lossless WebP (red, green / blue, white).
  SampleWebpBase64 = "UklGRiwAAABXRUJQVlA4TB8AAAAvAUAAAB8gEEjeHzqN+RcQFPwf3fxHZA/gBgwR/Q8BAA=="

proc testImageDecodersAndDataUrl() =
  ## Verify PNG, WebP, and JPEG decoding plus deterministic image byte hashing.
  let dataUri = "data:image/png;base64," & SamplePngBase64
  let (img, h1) = decodeImageDataUrl(dataUri)
  doAssert img.width == 2 and img.height == 2
  doAssert img.data == @[255'u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]
  doAssert h1 != 0'u64
  let (_, h2) = decodeImageDataUrl(dataUri)
  doAssert h1 == h2

  let webpUri = "data:image/webp;base64," & SampleWebpBase64
  let (wimg, wh) = decodeImageDataUrl(webpUri)
  doAssert wimg.width == 2 and wimg.height == 2
  doAssert wimg.data == @[255'u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]
  doAssert wh != h1

  let jpegFixture = "../llama.cpp/tools/mtmd/test-1.jpeg"
  if fileExists(jpegFixture):
    let (jimg, _) = decodeImageDataUrl(jpegFixture, allowFilePath = true)
    doAssert jimg.width > 0 and jimg.height > 0 and jimg.data.len == jimg.width * jimg.height * 3

  # Remote HTTP(S) URLs must be rejected cleanly.
  var rejected = false
  try:
    discard decodeImageDataUrl("https://example.com/cat.png")
  except ValueError:
    rejected = true
  doAssert rejected

proc testSmartResizeQwen3Vl() =
  ## Verify Qwen3-VL smart_resize matches factor=32 alignment and min/max pixel bounds.
  const Factor = 32
  const MinPx = 8'i64 * 1024'i64
  const MaxPx = 46'i64 * 46'i64 * 1024'i64

  # Exact multiple inside bounds stays unchanged.
  doAssert smartResizeQwen3Vl(768, 768, Factor, MinPx, MaxPx) == (768, 768)
  doAssert smartResizeQwen3Vl(640, 480, Factor, MinPx, MaxPx) == (640, 480)

  # Tiny image gets upscaled above minPixels.
  let (tw, th) = smartResizeQwen3Vl(2, 2, Factor, MinPx, MaxPx)
  doAssert tw mod Factor == 0 and th mod Factor == 0
  doAssert int64(tw) * int64(th) >= MinPx

  # Huge 4K image gets downscaled within maxPixels.
  let (lw, lh) = smartResizeQwen3Vl(3840, 2160, Factor, MinPx, MaxPx)
  doAssert lw mod Factor == 0 and lh mod Factor == 0
  doAssert int64(lw) * int64(lh) <= MaxPx
  doAssert lw > lh

proc testBicubicAndPatchPacking() =
  ## Verify Pillow bicubic resize preserves uniform colors and packPatchesQwen3Vl orders 2x2 blocks cleanly.
  var solid = RgbImage(width: 64, height: 64, data: newSeq[uint8](64 * 64 * 3))
  for i in 0 ..< 64 * 64:
    solid.data[i * 3 + 0] = 255'u8
    solid.data[i * 3 + 1] = 128'u8
    solid.data[i * 3 + 2] = 0'u8
  let resized = resizeBicubicPillow(solid, 32, 32)
  doAssert resized.width == 32 and resized.height == 32
  for i in 0 ..< 32 * 32:
    doAssert resized.data[i * 3 + 0] == 255'u8
    doAssert resized.data[i * 3 + 1] == 128'u8
    doAssert resized.data[i * 3 + 2] == 0'u8

  # Distinguish each of the 4 quadrants of a 32x32 image so we verify (ty, tx, dy, dx) patch order.
  var quad = RgbImage(width: 32, height: 32, data: newSeq[uint8](32 * 32 * 3))
  for y in 0 ..< 32:
    for x in 0 ..< 32:
      let q = (y div 16) * 2 + (x div 16)
      let v = uint8(q * 85)
      let off = (y * 32 + x) * 3
      quad.data[off + 0] = v
      quad.data[off + 1] = 0'u8
      quad.data[off + 2] = 255'u8
  let packed = packPatchesQwen3Vl(quad, patchSize = 16, mergeSize = 2,
                                  mean = [0.5'f32, 0.5'f32, 0.5'f32],
                                  std = [0.5'f32, 0.5'f32, 0.5'f32])
  doAssert packed.len == 4 * 3 * 16 * 16
  for p in 0 ..< 4:
    let expectedR = (float32(p * 85) / 255.0'f32 - 0.5'f32) / 0.5'f32
    let patchBase = p * 768
    doAssert abs(packed[patchBase + 0] - expectedR) < 1e-5'f32
    doAssert abs(packed[patchBase + 256] - (-1.0'f32)) < 1e-5'f32
    doAssert abs(packed[patchBase + 512] - 1.0'f32) < 1e-5'f32

proc testOpenAiMultimodalParsing() =
  ## Verify OpenAI Chat Completions image_url and Responses API input_image parsing.
  let dataUri = "data:image/png;base64," & SamplePngBase64
  let chatJson = $(%*{
    "model": "qwen4",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": dataUri}},
        {"type": "text", "text": "Describe this image."},
      ],
    }],
  })
  let chatReq = parseChatCompletionRequest(chatJson)
  doAssert chatReq.turns.len == 1
  doAssert chatReq.turns[0].images == @[dataUri]
  doAssert chatReq.turns[0].content == "<|vision_start|><|image_pad|><|vision_end|>Describe this image."

  let respJson = $(%*{
    "model": "qwen4",
    "input": [{
      "type": "message",
      "role": "user",
      "content": [
        {"type": "input_text", "text": "What is here?"},
        {"type": "input_image", "image_url": dataUri},
      ],
    }],
  })
  let respReq = parseResponseRequest(respJson)
  doAssert respReq.turns.len == 1
  doAssert respReq.turns[0].images == @[dataUri]
  doAssert respReq.turns[0].content == "What is here?<|vision_start|><|image_pad|><|vision_end|>"

when isMainModule:
  testImageDecodersAndDataUrl()
  testSmartResizeQwen3Vl()
  testBicubicAndPatchPacking()
  testOpenAiMultimodalParsing()
  echo "[OK] test_vision_image passed"
