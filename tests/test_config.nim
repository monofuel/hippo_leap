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
  doAssert cfg.servedModelName == ""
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
  putEnv("HIPPO_LEAP_SERVED_MODEL_NAME", "racha-qwen4-35b-a3b-v12")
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
  doAssert cfg.servedModelName == "racha-qwen4-35b-a3b-v12"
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
  delEnv("HIPPO_LEAP_SERVED_MODEL_NAME")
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

proc testResolveServedModelId() =
  ## Verify resolveServedModelId covers default base/LoRA naming, --served-model-name, and dynamic swaps.
  const
    Base = "racha-qwen4-35b-a3b-v12-base-Q4_K_XL.gguf"
    Served = "racha-qwen4-35b-a3b-v12"
    LoraA = "lora-r20-085"
    LoraAPath = "/models/r20/lora-r20-085"
    LoraB = "lora-r21-100"
    LoraBPath = "/models/r21/lora-r21-100"

  doAssert resolveServedModelId(Base, "", false, "", "", false, "", "") == Base
  doAssert resolveServedModelId(Base, "", true, LoraA, LoraAPath, true, LoraA, LoraAPath) == Base & "+" & LoraA
  doAssert resolveServedModelId(Base, "", false, "", "", true, LoraB, LoraBPath) == Base & "+" & LoraB
  doAssert resolveServedModelId(Base, Served, false, "", "", false, "", "") == Served
  doAssert resolveServedModelId(Base, Served, true, LoraA, LoraAPath, true, LoraA, LoraAPath) == Served
  doAssert resolveServedModelId(Base, Served, true, LoraA, LoraAPath, true, LoraB, LoraBPath) == Base & "+" & LoraB
  doAssert resolveServedModelId(Base, Served, true, LoraA, LoraAPath, false, "", "") == Base
  doAssert resolveServedModelId(Base, Served, false, "", "", true, LoraA, LoraAPath) == Base & "+" & LoraA
  doAssert resolveServedModelId(Base, Served, true, "final-adapter", "/r20/final-adapter",
                                true, "final-adapter", "/r21/final-adapter") == Base & "+final-adapter"
  echo "[OK] resolveServedModelId handles defaults, overrides, and dynamic LoRA swaps"

proc testSelectFreeSlotByAffinity() =
  ## Verify 4-tier slot affinity: live reuse -> warm KV rewind -> empty slot -> LRU warm eviction.
  # Tier 1: liveUsable beats kvMatchLen, empty, and LRU.
  doAssert selectFreeSlotByAffinity([
    SlotAffinityCandidate(slotIdx: 0, liveUsable: 0, kvMatchLen: 8000, cachedLen: 8100, lastUsedTick: 10),
    SlotAffinityCandidate(slotIdx: 1, liveUsable: 0, kvMatchLen: 0, cachedLen: 0, lastUsedTick: 0),
    SlotAffinityCandidate(slotIdx: 2, liveUsable: 6000, kvMatchLen: 0, cachedLen: 6000, lastUsedTick: 9),
    SlotAffinityCandidate(slotIdx: 3, liveUsable: 12000, kvMatchLen: 0, cachedLen: 12000, lastUsedTick: 8),
  ]) == 3

  # Tier 2: warm KV match (kvAlreadyValid rewind) beats empty and LRU.
  doAssert selectFreeSlotByAffinity([
    SlotAffinityCandidate(slotIdx: 0, liveUsable: 0, kvMatchLen: 0, cachedLen: 5000, lastUsedTick: 1),
    SlotAffinityCandidate(slotIdx: 1, liveUsable: 0, kvMatchLen: 0, cachedLen: 0, lastUsedTick: 0),
    SlotAffinityCandidate(slotIdx: 2, liveUsable: 0, kvMatchLen: 15000, cachedLen: 15400, lastUsedTick: 5),
    SlotAffinityCandidate(slotIdx: 3, liveUsable: 0, kvMatchLen: 12000, cachedLen: 12200, lastUsedTick: 6),
  ]) == 2

  # Tier 3: empty slot preserves another agent's warm slot instead of clobbering slot 0.
  doAssert selectFreeSlotByAffinity([
    SlotAffinityCandidate(slotIdx: 0, liveUsable: 0, kvMatchLen: 0, cachedLen: 20000, lastUsedTick: 10),
    SlotAffinityCandidate(slotIdx: 1, liveUsable: 0, kvMatchLen: 0, cachedLen: 0, lastUsedTick: 0),
    SlotAffinityCandidate(slotIdx: 2, liveUsable: 0, kvMatchLen: 0, cachedLen: 0, lastUsedTick: 0),
  ]) == 1

  # Tier 4: all slots warm with different prefixes -> evict least-recently-used slot.
  doAssert selectFreeSlotByAffinity([
    SlotAffinityCandidate(slotIdx: 0, liveUsable: 0, kvMatchLen: 0, cachedLen: 20000, lastUsedTick: 15),
    SlotAffinityCandidate(slotIdx: 1, liveUsable: 0, kvMatchLen: 0, cachedLen: 18000, lastUsedTick: 9),
    SlotAffinityCandidate(slotIdx: 2, liveUsable: 0, kvMatchLen: 0, cachedLen: 22000, lastUsedTick: 12),
    SlotAffinityCandidate(slotIdx: 3, liveUsable: 0, kvMatchLen: 0, cachedLen: 16000, lastUsedTick: 14),
  ]) == 1
  echo "[OK] selectFreeSlotByAffinity handles all 4 affinity tiers"

when isMainModule:
  testDefaultConfig()
  testEnvOverride()
  testResolveServedModelId()
  testSelectFreeSlotByAffinity()
