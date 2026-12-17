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

proc testSelectPendingJobByAffinity() =
  ## Verify cache-affinity queue admission ordering, tie-breaking, and starvation caps.
  # Tier 1: live-slot reuse beats FIFO, warm KV match, and host checkpoint match.
  doAssert selectPendingJobByAffinity([
    QueueAffinityCandidate(queueIdx: 0, bestLiveUsable: 0, bestKvMatchLen: 0, bestCheckpointLen: 0, skipCount: 0, waitSec: 1.0),
    QueueAffinityCandidate(queueIdx: 1, bestLiveUsable: 0, bestKvMatchLen: 12000, bestCheckpointLen: 12000, skipCount: 0, waitSec: 0.5),
    QueueAffinityCandidate(queueIdx: 2, bestLiveUsable: 8000, bestKvMatchLen: 0, bestCheckpointLen: 8000, skipCount: 0, waitSec: 0.2),
    QueueAffinityCandidate(queueIdx: 3, bestLiveUsable: 16000, bestKvMatchLen: 0, bestCheckpointLen: 16000, skipCount: 0, waitSec: 0.1),
  ]) == 3

  # Tier 1 tie-break: oldest queued job wins equal liveUsable.
  doAssert selectPendingJobByAffinity([
    QueueAffinityCandidate(queueIdx: 0, bestLiveUsable: 0, skipCount: 0, waitSec: 1.0),
    QueueAffinityCandidate(queueIdx: 1, bestLiveUsable: 10000, skipCount: 0, waitSec: 0.5),
    QueueAffinityCandidate(queueIdx: 2, bestLiveUsable: 10000, skipCount: 0, waitSec: 0.2),
  ]) == 1

  # Tier 2: warm KV-skip match beats checkpoint-only and cold FIFO.
  doAssert selectPendingJobByAffinity([
    QueueAffinityCandidate(queueIdx: 0, bestLiveUsable: 0, bestKvMatchLen: 0, bestCheckpointLen: 20000, skipCount: 0, waitSec: 1.0),
    QueueAffinityCandidate(queueIdx: 1, bestLiveUsable: 0, bestKvMatchLen: 8000, bestCheckpointLen: 8000, skipCount: 0, waitSec: 0.5),
  ]) == 1

  # Tier 3: host-RAM checkpoint match beats cold FIFO.
  doAssert selectPendingJobByAffinity([
    QueueAffinityCandidate(queueIdx: 0, bestLiveUsable: 0, bestKvMatchLen: 0, bestCheckpointLen: 0, skipCount: 0, waitSec: 1.0),
    QueueAffinityCandidate(queueIdx: 1, bestLiveUsable: 0, bestKvMatchLen: 0, bestCheckpointLen: 14000, skipCount: 0, waitSec: 0.2),
  ]) == 1

  # Tier 4: FIFO when no candidate has any cache hit.
  doAssert selectPendingJobByAffinity([
    QueueAffinityCandidate(queueIdx: 0, skipCount: 0, waitSec: 1.0),
    QueueAffinityCandidate(queueIdx: 1, skipCount: 0, waitSec: 0.2),
  ]) == 0

  # Starvation cap by skipCount: oldest job MUST be admitted once skipCount reaches maxSkips.
  doAssert selectPendingJobByAffinity([
    QueueAffinityCandidate(queueIdx: 0, bestLiveUsable: 0, skipCount: DefaultQueueAffinityMaxSkips, waitSec: 1.0),
    QueueAffinityCandidate(queueIdx: 1, bestLiveUsable: 24000, skipCount: 0, waitSec: 0.1),
  ]) == 0

  # Starvation cap by waitSec: oldest job MUST be admitted once waitSec reaches maxWaitSec.
  doAssert selectPendingJobByAffinity([
    QueueAffinityCandidate(queueIdx: 0, bestLiveUsable: 0, skipCount: 1, waitSec: DefaultQueueAffinityMaxWaitSec),
    QueueAffinityCandidate(queueIdx: 1, bestLiveUsable: 24000, skipCount: 0, waitSec: 0.1),
  ]) == 0
  echo "[OK] selectPendingJobByAffinity handles affinity tiers and starvation aging"

proc testSelectPrefixEvictionVictim() =
  ## Verify shared system-prompt checkpoints are protected from eviction by one-off session tips.
  const Budget = 1000'i64

  # Shared checkpoint (tick=1) is older than session tips (tick=5, 8), yet oldest session tip (idx=1) is evicted first.
  doAssert selectPrefixEvictionVictim([
    PrefixEvictionCandidate(idx: 0, lastUsedTick: 1, totalBytes: 200, isSessionTip: false, protected: false),
    PrefixEvictionCandidate(idx: 1, lastUsedTick: 5, totalBytes: 300, isSessionTip: true, protected: false),
    PrefixEvictionCandidate(idx: 2, lastUsedTick: 8, totalBytes: 300, isSessionTip: true, protected: false),
  ], incomingIsSessionTip = true, maxCacheBytes = Budget) == 1

  # Protected session tip (tick=2) is skipped; next-oldest unprotected session tip (idx=2) is evicted.
  doAssert selectPrefixEvictionVictim([
    PrefixEvictionCandidate(idx: 0, lastUsedTick: 1, totalBytes: 200, isSessionTip: false, protected: false),
    PrefixEvictionCandidate(idx: 1, lastUsedTick: 2, totalBytes: 300, isSessionTip: true, protected: true),
    PrefixEvictionCandidate(idx: 2, lastUsedTick: 9, totalBytes: 300, isSessionTip: true, protected: false),
  ], incomingIsSessionTip = true, maxCacheBytes = Budget) == 2

  # Only shared checkpoints remain and they use <= 50% of budget: one-off session tip MUST NOT evict them.
  doAssert selectPrefixEvictionVictim([
    PrefixEvictionCandidate(idx: 0, lastUsedTick: 1, totalBytes: 200, isSessionTip: false, protected: false),
    PrefixEvictionCandidate(idx: 1, lastUsedTick: 3, totalBytes: 250, isSessionTip: false, protected: false),
  ], incomingIsSessionTip = true, maxCacheBytes = Budget) == -1

  # When incoming checkpoint is ALSO a shared prompt, oldest unprotected shared checkpoint can rotate out.
  doAssert selectPrefixEvictionVictim([
    PrefixEvictionCandidate(idx: 0, lastUsedTick: 1, totalBytes: 200, isSessionTip: false, protected: false),
    PrefixEvictionCandidate(idx: 1, lastUsedTick: 3, totalBytes: 250, isSessionTip: false, protected: false),
  ], incomingIsSessionTip = false, maxCacheBytes = Budget) == 0

  # When shared checkpoints exceed 50% of total budget, oldest unprotected shared checkpoint can rotate out.
  doAssert selectPrefixEvictionVictim([
    PrefixEvictionCandidate(idx: 0, lastUsedTick: 1, totalBytes: 350, isSessionTip: false, protected: false),
    PrefixEvictionCandidate(idx: 1, lastUsedTick: 3, totalBytes: 300, isSessionTip: false, protected: false),
  ], incomingIsSessionTip = true, maxCacheBytes = Budget) == 0
  echo "[OK] selectPrefixEvictionVictim protects shared system-prompt checkpoints"

when isMainModule:
  testDefaultConfig()
  testEnvOverride()
  testResolveServedModelId()
  testSelectFreeSlotByAffinity()
  testSelectPendingJobByAffinity()
  testSelectPrefixEvictionVictim()
