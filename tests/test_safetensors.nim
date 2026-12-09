## Unit tests for pure-Nim SafeTensors reader and PEFT LoRA helpers.

import
  std/[json, math, os, strutils, tables],
  hippo_leap/safetensors

proc writeLeU64(f: File, v: uint64) =
  ## Write a little-endian uint64 to an open file.
  var buf: array[8, byte]
  for i in 0 ..< 8:
    buf[i] = byte((v shr (i * 8)) and 0xFF'u64)
  doAssert f.writeBytes(buf, 0, 8) == 8

proc testSafeTensorsRoundTrip() =
  ## Verify F32, F16, and BF16 tensor decoding from a synthetic .safetensors file.
  let tmpDir = getTempDir() / "hippo_leap_test_safetensors"
  createDir(tmpDir)
  defer: removeDir(tmpDir)

  let f32Vals = @[1.5'f32, -2.25'f32, 0.0'f32, 4.0'f32]
  # IEEE754 F16: 1.0 = 0x3C00, -2.0 = 0xC000, 0.5 = 0x3800, 0.0 = 0x0000
  let f16Vals = @[0x3C00'u16, 0xC000'u16, 0x3800'u16, 0x0000'u16]
  # BF16: 1.5 = 0x3FC0, -0.5 = 0xBF00
  let bf16Vals = @[0x3FC0'u16, 0xBF00'u16]

  let off0 = 0
  let off1 = off0 + f32Vals.len * sizeof(float32)
  let off2 = off1 + f16Vals.len * sizeof(uint16)
  let off3 = off2 + bf16Vals.len * sizeof(uint16)

  let header = %*{
    "__metadata__": {"format": "pt"},
    "t_f32": {"dtype": "F32", "shape": [2, 2], "data_offsets": [off0, off1]},
    "t_f16": {"dtype": "F16", "shape": [4], "data_offsets": [off1, off2]},
    "t_bf16": {"dtype": "BF16", "shape": [2], "data_offsets": [off2, off3]},
  }
  let headerStr = $header
  let sfPath = tmpDir / "adapter_model.safetensors"
  let f = open(sfPath, fmWrite)
  writeLeU64(f, uint64(headerStr.len))
  doAssert f.writeBuffer(unsafeAddr headerStr[0], headerStr.len) == headerStr.len
  doAssert f.writeBuffer(unsafeAddr f32Vals[0], f32Vals.len * sizeof(float32)) == f32Vals.len * sizeof(float32)
  doAssert f.writeBuffer(unsafeAddr f16Vals[0], f16Vals.len * sizeof(uint16)) == f16Vals.len * sizeof(uint16)
  doAssert f.writeBuffer(unsafeAddr bf16Vals[0], bf16Vals.len * sizeof(uint16)) == bf16Vals.len * sizeof(uint16)
  f.close()

  writeFile(tmpDir / "adapter_config.json", $(%*{
    "peft_type": "LORA",
    "r": 32,
    "lora_alpha": 64,
    "use_rslora": false,
    "target_modules": ["q_proj", "v_proj"],
  }))

  let (wPath, cPath) = resolveLoraPaths(tmpDir)
  doAssert wPath == sfPath
  doAssert cPath == tmpDir / "adapter_config.json"

  let cfg = loadLoraConfig(cPath)
  doAssert cfg.r == 32
  doAssert abs(cfg.loraAlpha - 64.0'f32) < 1e-6'f32
  doAssert not cfg.useRsLora
  doAssert abs(loraEffectiveScale(cfg, 32, 1.0'f32) - 2.0'f32) < 1e-6'f32
  doAssert abs(loraEffectiveScale(cfg, 32, 0.5'f32) - 1.0'f32) < 1e-6'f32

  var rsCfg = cfg
  rsCfg.useRsLora = true
  doAssert abs(loraEffectiveScale(rsCfg, 16, 1.0'f32) - 16.0'f32) < 1e-5'f32

  var sf = openSafeTensors(wPath)
  defer: sf.close()
  doAssert sf.metadata["format"] == "pt"
  doAssert sf.tensors.len == 3

  let gotF32 = sf.readTensorF32(sf.tensors["t_f32"])
  doAssert gotF32 == f32Vals

  let gotF16 = sf.readTensorF32(sf.tensors["t_f16"])
  doAssert abs(gotF16[0] - 1.0'f32) < 1e-6'f32
  doAssert abs(gotF16[1] - (-2.0'f32)) < 1e-6'f32
  doAssert abs(gotF16[2] - 0.5'f32) < 1e-6'f32
  doAssert abs(gotF16[3] - 0.0'f32) < 1e-6'f32

  let gotBf16 = sf.readTensorF32(sf.tensors["t_bf16"])
  doAssert abs(gotBf16[0] - 1.5'f32) < 1e-6'f32
  doAssert abs(gotBf16[1] - (-0.5'f32)) < 1e-6'f32

proc testLoraSpecAndDiscovery() =
  ## Verify parseLoraSpec and discoverLoraAdapters behavior.
  let (p0, s0) = parseLoraSpec("none")
  doAssert p0 == "" and s0 == 1.0'f32
  let (p1, s1) = parseLoraSpec("base")
  doAssert p1 == "" and s1 == 1.0'f32
  let (p2, s2) = parseLoraSpec("/tmp/foo/adapter:0.75")
  doAssert p2 == "/tmp/foo/adapter" and abs(s2 - 0.75'f32) < 1e-6'f32
  let (p3, s3) = parseLoraSpec("/tmp/foo/adapter")
  doAssert p3 == "/tmp/foo/adapter" and abs(s3 - 1.0'f32) < 1e-6'f32

  let soup = parseLoraSpecs("/tmp/a:0.75+/tmp/b:0.5")
  doAssert soup.len == 2
  doAssert soup[0].path == "/tmp/a" and abs(soup[0].scale - 0.75'f32) < 1e-6'f32
  doAssert soup[1].path == "/tmp/b" and abs(soup[1].scale - 0.5'f32) < 1e-6'f32
  let (soupPath, soupScale) = parseLoraSpec("/tmp/a:0.75+/tmp/b:0.5")
  doAssert soupPath == "/tmp/a:0.75+/tmp/b:0.5" and abs(soupScale - 1.0'f32) < 1e-6'f32

  let root = getTempDir() / "hippo_leap_test_lora_discover"
  createDir(root / "ckpt-50")
  createDir(root / "final-adapter")
  createDir(root / "not-an-adapter")
  defer: removeDir(root)

  writeFile(root / "ckpt-50" / "adapter_model.safetensors", "")
  writeFile(root / "final-adapter" / "adapter_model.safetensors", "")
  let entries = discoverLoraAdapters(root)
  doAssert entries.len == 2
  doAssert entries[0].name == "ckpt-50"
  doAssert entries[1].name == "final-adapter"

when isMainModule:
  testSafeTensorsRoundTrip()
  testLoraSpecAndDiscovery()
