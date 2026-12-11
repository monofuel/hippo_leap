import
  std/[os],
  hippo_leap/[common, config]

proc testDefaultConfig() =
  ## Verify defaultConfig returns expected default values.
  let cfg = defaultConfig()
  doAssert cfg.port == DefaultPort
  doAssert cfg.address == DefaultAddress
  doAssert cfg.modelPath == ""
  doAssert cfg.maxTokens == 256
  doAssert cfg.maxContextLen == 2048
  doAssert cfg.mtpDrafts == 0
  doAssert cfg.loraPath == ""
  doAssert cfg.loraDir == ""
  doAssert cfg.hostEmbMode == hemAuto
  doAssert cfg.hostKv == false
  doAssert cfg.kvQuantQ8 == false
  doAssert cfg.prefixCacheRamGb < 0.0
  doAssert cfg.streamPriority == spHigh
  doAssert cfg.skipVramCheck == false
  echo "[OK] defaultConfig returns expected defaults"

proc testEnvOverride() =
  ## Verify loadConfig reads environment variables.
  putEnv("HIPPO_LEAP_PORT", "9090")
  putEnv("HIPPO_LEAP_ADDRESS", "127.0.0.1")
  putEnv("HIPPO_LEAP_MODEL", "/tmp/test.gguf")
  putEnv("HIPPO_LEAP_MAX_TOKENS", "512")
  putEnv("HIPPO_LEAP_MAX_CONTEXT", "4096")
  putEnv("HIPPO_LEAP_MTP", "3")
  putEnv("HIPPO_LEAP_LORA", "/tmp/adapter")
  putEnv("HIPPO_LEAP_LORA_DIR", "/tmp/adapters")
  putEnv("HIPPO_LEAP_HOST_EMB", "on")
  putEnv("HIPPO_LEAP_HOST_KV", "1")
  putEnv("HIPPO_LEAP_KV_QUANT", "q8_0")
  putEnv("HIPPO_LEAP_PREFIX_CACHE_RAM_GB", "48")
  putEnv("HIPPO_LEAP_STREAM_PRIORITY", "low")
  putEnv("HIPPO_LEAP_NO_VRAM_CHECK", "1")
  let cfg = loadConfig()
  doAssert cfg.port == 9090
  doAssert cfg.address == "127.0.0.1"
  doAssert cfg.modelPath == "/tmp/test.gguf"
  doAssert cfg.maxTokens == 512
  doAssert cfg.maxContextLen == 4096
  doAssert cfg.mtpDrafts == 3
  doAssert cfg.loraPath == "/tmp/adapter"
  doAssert cfg.loraDir == "/tmp/adapters"
  doAssert cfg.hostEmbMode == hemOn
  doAssert cfg.hostKv == true
  doAssert cfg.kvQuantQ8 == true
  doAssert cfg.prefixCacheRamGb == 48.0
  doAssert cfg.streamPriority == spLow
  doAssert cfg.skipVramCheck == true
  delEnv("HIPPO_LEAP_PORT")
  delEnv("HIPPO_LEAP_ADDRESS")
  delEnv("HIPPO_LEAP_MODEL")
  delEnv("HIPPO_LEAP_MAX_TOKENS")
  delEnv("HIPPO_LEAP_MAX_CONTEXT")
  delEnv("HIPPO_LEAP_MTP")
  delEnv("HIPPO_LEAP_LORA")
  delEnv("HIPPO_LEAP_LORA_DIR")
  delEnv("HIPPO_LEAP_HOST_EMB")
  delEnv("HIPPO_LEAP_HOST_KV")
  delEnv("HIPPO_LEAP_KV_QUANT")
  delEnv("HIPPO_LEAP_PREFIX_CACHE_RAM_GB")
  delEnv("HIPPO_LEAP_STREAM_PRIORITY")
  delEnv("HIPPO_LEAP_NO_VRAM_CHECK")
  doAssert parseHostEmbMode("auto") == hemAuto
  doAssert parseHostEmbMode("1") == hemOn
  doAssert parseHostEmbMode("off") == hemOff
  doAssert parseKvQuantQ8("f16") == false
  doAssert parseKvQuantQ8("q8_0") == true
  doAssert parseStreamPriority("high") == spHigh
  doAssert parseStreamPriority("normal") == spNormal
  doAssert parseStreamPriority("low") == spLow
  doAssert streamPriorityLabel(spHigh) == "high"
  doAssert streamPriorityLabel(spNormal) == "normal"
  doAssert streamPriorityLabel(spLow) == "low"
  var badRaised = false
  try:
    discard parseStreamPriority("invalid")
  except ValueError:
    badRaised = true
  doAssert badRaised
  echo "[OK] loadConfig reads environment variables"

when isMainModule:
  testDefaultConfig()
  testEnvOverride()
