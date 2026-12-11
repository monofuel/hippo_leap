## Unit tests for routed-MoE LoRA SafeTensors config/path resolution and scaling.

import
  std/[os, math],
  hippo_leap/safetensors

proc approx(a, b: float32, tol = 1e-5'f32): bool =
  abs(a - b) <= tol

proc testMoeLoraResolutionAndConfig() =
  ## Verify standalone moe_lora_adapter.safetensors + moe_lora_config.json and bundled adapter_model.safetensors.
  let tmpRoot = getTempDir() / "hippo_leap_test_moe_lora"
  if dirExists(tmpRoot):
    removeDir(tmpRoot)
  createDir(tmpRoot)
  defer: removeDir(tmpRoot)

  # 1. Standalone v12_moe_lora.py directory layout
  let moeDir = tmpRoot / "v12_moe_only"
  createDir(moeDir)
  writeFile(moeDir / "moe_lora_adapter.safetensors", "")
  writeFile(moeDir / "moe_lora_config.json", """{"rank": 4, "alpha": 8.0, "targets": "gate_up_down"}""")
  let (w1, c1) = resolveLoraPaths(moeDir)
  doAssert w1 == moeDir / "moe_lora_adapter.safetensors"
  doAssert c1 == moeDir / "moe_lora_config.json"
  let cfg1 = loadLoraConfig(c1)
  doAssert cfg1.r == 4
  doAssert approx(cfg1.loraAlpha, 8.0'f32)
  doAssert approx(loraMoeEffectiveScale(cfg1, 4, 1.0'f32), 2.0'f32)
  doAssert approx(loraMoeEffectiveScale(cfg1, 4, 0.5'f32), 1.0'f32)

  # 2. Bundled hippo_training Phase 2 layout (trunk + routed MoE in one adapter_model.safetensors)
  let bundledDir = tmpRoot / "phase2_bundled"
  createDir(bundledDir)
  writeFile(bundledDir / "adapter_model.safetensors", "")
  writeFile(bundledDir / "adapter_config.json",
    """{"peft_type": "LORA", "r": 32, "lora_alpha": 64.0, "moe_r": 4, "moe_lora_alpha": 16.0, "use_rslora": false}""")
  let (w2, c2) = resolveLoraPaths(bundledDir)
  doAssert w2 == bundledDir / "adapter_model.safetensors"
  doAssert c2 == bundledDir / "adapter_config.json"
  let cfg2 = loadLoraConfig(c2)
  doAssert cfg2.r == 32
  doAssert approx(cfg2.loraAlpha, 64.0'f32)
  doAssert cfg2.moeR == 4
  doAssert approx(cfg2.moeLoraAlpha, 16.0'f32)
  doAssert approx(loraEffectiveScale(cfg2, 32, 1.0'f32), 2.0'f32)
  doAssert approx(loraMoeEffectiveScale(cfg2, 4, 1.0'f32), 4.0'f32)

  # 3. Direct file path resolution for moe_lora_adapter.safetensors
  let (w3, c3) = resolveLoraPaths(moeDir / "moe_lora_adapter.safetensors")
  doAssert w3 == moeDir / "moe_lora_adapter.safetensors"
  doAssert c3 == moeDir / "moe_lora_config.json"

  # 4. Dual-file directory (sibling adapter_model.safetensors + moe_lora_adapter.safetensors)
  let dualDir = tmpRoot / "dual_trunk_and_moe"
  createDir(dualDir)
  writeFile(dualDir / "adapter_model.safetensors", "")
  writeFile(dualDir / "adapter_config.json", """{"r": 16, "lora_alpha": 32.0}""")
  writeFile(dualDir / "moe_lora_adapter.safetensors", "")
  writeFile(dualDir / "moe_lora_config.json", """{"rank": 4, "alpha": 8.0}""")
  let dualFiles = resolveLoraFiles(dualDir)
  doAssert dualFiles.len == 2
  doAssert dualFiles[0].weightsPath == dualDir / "adapter_model.safetensors"
  doAssert dualFiles[0].configPath == dualDir / "adapter_config.json"
  doAssert dualFiles[1].weightsPath == dualDir / "moe_lora_adapter.safetensors"
  doAssert dualFiles[1].configPath == dualDir / "moe_lora_config.json"

  # 5. Adapter discovery finds bundled, dual, and standalone MoE adapters
  let found = discoverLoraAdapters(tmpRoot)
  doAssert found.len == 3
  doAssert found[0].name == "dual_trunk_and_moe"
  doAssert found[1].name == "phase2_bundled"
  doAssert found[2].name == "v12_moe_only"

  echo "[OK] routed-MoE LoRA config, path resolution, scaling, and discovery"

when isMainModule:
  testMoeLoraResolutionAndConfig()
