import
  std/[os, strutils],
  ./common

type
  HostEmbMode* = enum
    hemAuto
    hemOn
    hemOff

  StreamPriority* = enum
    spHigh
    spNormal
    spLow

  ServerConfig* = object
    port*: int
    address*: string
    modelPath*: string
    maxTokens*: int
    maxContextLen*: int
    mtpDrafts*: int
    parallelSlots*: int
    loraPath*: string
    loraDir*: string
    hostEmbMode*: HostEmbMode
    hostKv*: bool
    kvQuantQ8*: bool
    prefixCacheRamGb*: float64
    streamPriority*: StreamPriority
    skipVramCheck*: bool
    mmprojPath*: string
    hostMmprojMode*: HostEmbMode
    imageMaxTokens*: int
    servedModelName*: string
    penaltyLastN*: int

proc parseHostEmbMode*(s: string): HostEmbMode =
  ## Parse host-mapped token embedding mode from CLI/env ("auto", "on"/"1"/"true", "off"/"0"/"false").
  case s.strip().toLowerAscii()
  of "", "auto": hemAuto
  of "1", "on", "true", "yes": hemOn
  of "0", "off", "false", "no": hemOff
  else:
    raise newException(ValueError, "invalid host embedding mode '" & s & "' (expected auto, on, or off)")

proc parseKvQuantQ8*(s: string): bool =
  ## Parse KV cache quantization format from CLI/env ("f16"/"fp16" -> false, "q8_0"/"q8" -> true).
  case s.strip().toLowerAscii()
  of "", "f16", "fp16": false
  of "q8_0", "q8": true
  else:
    raise newException(ValueError, "invalid KV cache quantization '" & s & "' (expected f16 or q8_0)")

proc parseStreamPriority*(s: string): StreamPriority =
  ## Parse GPU stream priority from CLI/env ("high"|"max", "normal"|"default", "low"|"min").
  case s.strip().toLowerAscii()
  of "", "high", "max": spHigh
  of "normal", "default": spNormal
  of "low", "min": spLow
  else:
    raise newException(ValueError, "invalid stream priority '" & s & "' (expected high, normal, or low)")

proc streamPriorityLabel*(p: StreamPriority): string =
  ## Return the canonical lowercase label for a StreamPriority value.
  case p
  of spHigh: "high"
  of spNormal: "normal"
  of spLow: "low"

proc resolveServedModelId*(baseModelId, servedModelName: string,
                           startupLoraActive: bool, startupLoraName, startupLoraPath: string,
                           activeLora: bool, activeLoraName, activeLoraPath: string): string =
  ## Compute the canonical served model ID for response stamping, /health, and /v1/models.
  let matchesStartup =
    if startupLoraActive:
      activeLora and activeLoraName == startupLoraName and
        (startupLoraPath.len == 0 or activeLoraPath.len == 0 or activeLoraPath == startupLoraPath)
    else:
      not activeLora

  if servedModelName.len > 0 and matchesStartup:
    return servedModelName

  if activeLora and activeLoraName.len > 0:
    if baseModelId.len > 0:
      return baseModelId & "+" & activeLoraName
    return activeLoraName

  if baseModelId.len > 0:
    return baseModelId
  servedModelName

type
  SlotAffinityCandidate* = object
    slotIdx*: int
    liveUsable*: int
    kvMatchLen*: int
    cachedLen*: int
    lastUsedTick*: int64

proc selectFreeSlotByAffinity*(cands: openArray[SlotAffinityCandidate]): int =
  ## Choose the best free KV slot using 4-tier affinity: live prefix reuse, warm KV match, empty slot, then LRU.
  if cands.len == 0:
    return -1

  # Tier 1: exact live-slot prefix reuse (zero-copy, 0ms restore).
  var bestIdx = -1
  for i in 0 ..< cands.len:
    if cands[i].liveUsable > 0:
      if bestIdx < 0 or cands[i].liveUsable > cands[bestIdx].liveUsable or
         (cands[i].liveUsable == cands[bestIdx].liveUsable and cands[i].lastUsedTick > cands[bestIdx].lastUsedTick):
        bestIdx = i
  if bestIdx >= 0:
    return cands[bestIdx].slotIdx

  # Tier 2: live slot already holds matching KV/idxKPool for a checkpoint rewind (skips ~85% restore DMA).
  for i in 0 ..< cands.len:
    if cands[i].kvMatchLen > 0:
      if bestIdx < 0 or cands[i].kvMatchLen > cands[bestIdx].kvMatchLen or
         (cands[i].kvMatchLen == cands[bestIdx].kvMatchLen and cands[i].lastUsedTick > cands[bestIdx].lastUsedTick):
        bestIdx = i
  if bestIdx >= 0:
    return cands[bestIdx].slotIdx

  # Tier 3: preserve other agents' warm slots by picking an unused empty slot first.
  for i in 0 ..< cands.len:
    if cands[i].cachedLen == 0:
      return cands[i].slotIdx

  # Tier 4: evict the least-recently-used warm slot.
  bestIdx = 0
  for i in 1 ..< cands.len:
    if cands[i].lastUsedTick < cands[bestIdx].lastUsedTick:
      bestIdx = i
  cands[bestIdx].slotIdx

const
  DefaultQueueAffinityMaxSkips* = 4
  DefaultQueueAffinityMaxWaitSec* = 15.0

type
  QueueAffinityCandidate* = object
    queueIdx*: int
    bestLiveUsable*: int
    bestKvMatchLen*: int
    bestCheckpointLen*: int
    skipCount*: int
    waitSec*: float64

  PrefixEvictionCandidate* = object
    idx*: int
    lastUsedTick*: int64
    totalBytes*: int64
    isSessionTip*: bool
    protected*: bool

proc selectPendingJobByAffinity*(cands: openArray[QueueAffinityCandidate],
                                 maxSkips = DefaultQueueAffinityMaxSkips,
                                 maxWaitSec = DefaultQueueAffinityMaxWaitSec): int =
  ## Choose which eligible queued request to admit next into a free slot, preferring live/warm
  ## cache matches while guaranteeing bounded wait for the oldest queued request.
  if cands.len == 0:
    return -1
  if cands.len == 1:
    return cands[0].queueIdx

  # Starvation cap: always admit the oldest eligible job once it hits maxSkips or maxWaitSec.
  if cands[0].skipCount >= maxSkips or cands[0].waitSec >= maxWaitSec:
    return cands[0].queueIdx

  # Tier 1: longest exact live-slot prefix match on a currently free slot (0ms zero-copy reuse).
  var bestIdx = -1
  for i in 0 ..< cands.len:
    if cands[i].bestLiveUsable > 0:
      if bestIdx < 0 or cands[i].bestLiveUsable > cands[bestIdx].bestLiveUsable:
        bestIdx = i
  if bestIdx >= 0:
    return cands[bestIdx].queueIdx

  # Tier 2: longest warm KV-skip match on a currently free slot (~85% restore DMA skipped).
  for i in 0 ..< cands.len:
    if cands[i].bestKvMatchLen > 0:
      if bestIdx < 0 or cands[i].bestKvMatchLen > cands[bestIdx].bestKvMatchLen:
        bestIdx = i
  if bestIdx >= 0:
    return cands[bestIdx].queueIdx

  # Tier 3: longest host-RAM prefix checkpoint match (fast SDMA restore vs cold prefill).
  for i in 0 ..< cands.len:
    if cands[i].bestCheckpointLen > 0:
      if bestIdx < 0 or cands[i].bestCheckpointLen > cands[bestIdx].bestCheckpointLen:
        bestIdx = i
  if bestIdx >= 0:
    return cands[bestIdx].queueIdx

  # Tier 4: FIFO when no candidate has a cache hit.
  cands[0].queueIdx

proc selectPrefixEvictionVictim*(cands: openArray[PrefixEvictionCandidate],
                                 incomingIsSessionTip: bool,
                                 maxCacheBytes: int64): int =
  ## Choose the LRU prefix checkpoint to evict while protecting shared (non-session-tip)
  ## system-prompt checkpoints from eviction by one-off session tips.
  if cands.len == 0:
    return -1

  # Tier 1: always evict the oldest unprotected session tip before touching shared checkpoints.
  var tipVictim = -1
  var sharedBytes: int64 = 0
  var sharedVictim = -1
  for i in 0 ..< cands.len:
    if not cands[i].isSessionTip:
      sharedBytes += cands[i].totalBytes
    if cands[i].protected:
      continue
    if cands[i].isSessionTip:
      if tipVictim < 0 or cands[i].lastUsedTick < cands[tipVictim].lastUsedTick:
        tipVictim = i
    else:
      if sharedVictim < 0 or cands[i].lastUsedTick < cands[sharedVictim].lastUsedTick:
        sharedVictim = i
  if tipVictim >= 0:
    return cands[tipVictim].idx

  # Tier 2: if no session tips remain, protect shared checkpoints from one-off session tips
  # as long as shared checkpoints stay within half the total prefix-cache budget.
  if sharedVictim < 0:
    return -1
  if incomingIsSessionTip and maxCacheBytes > 0'i64 and sharedBytes <= (maxCacheBytes div 2'i64):
    return -1
  cands[sharedVictim].idx

proc defaultConfig*(): ServerConfig =
  ## Return the default server configuration.
  result = ServerConfig(
    port: DefaultPort,
    address: DefaultAddress,
    modelPath: "",
    maxTokens: 256,
    maxContextLen: 2048,
    mtpDrafts: 0,
    parallelSlots: 1,
    loraPath: "",
    loraDir: "",
    hostEmbMode: hemAuto,
    hostKv: false,
    kvQuantQ8: false,
    prefixCacheRamGb: -1.0,
    streamPriority: spHigh,
    skipVramCheck: false,
    mmprojPath: "",
    hostMmprojMode: hemAuto,
    imageMaxTokens: 46 * 46,
    servedModelName: "",
    penaltyLastN: 0,
  )

proc loadConfig*(): ServerConfig =
  ## Load server configuration from environment variables.
  result = defaultConfig()
  let portEnv = getEnv("HIPPO_LEAP_PORT", "")
  if portEnv.len > 0:
    result.port = parseInt(portEnv)
  let addrEnv = getEnv("HIPPO_LEAP_ADDRESS", "")
  if addrEnv.len > 0:
    result.address = addrEnv
  let modelEnv = getEnv("HIPPO_LEAP_MODEL", "")
  if modelEnv.len > 0:
    result.modelPath = modelEnv
  let maxTokEnv = getEnv("HIPPO_LEAP_MAX_TOKENS", "")
  if maxTokEnv.len > 0:
    result.maxTokens = parseInt(maxTokEnv)
  let maxCtxEnv = getEnv("HIPPO_LEAP_MAX_CONTEXT", "")
  if maxCtxEnv.len > 0:
    result.maxContextLen = parseInt(maxCtxEnv)
  let mtpEnv = getEnv("HIPPO_LEAP_MTP", "")
  if mtpEnv.len > 0:
    result.mtpDrafts = parseInt(mtpEnv)
  let parallelEnv = getEnv("HIPPO_LEAP_PARALLEL", "")
  if parallelEnv.len > 0:
    result.parallelSlots = clamp(parseInt(parallelEnv), 1, 8)
  let loraEnv = getEnv("HIPPO_LEAP_LORA", "")
  if loraEnv.len > 0:
    result.loraPath = loraEnv
  let loraDirEnv = getEnv("HIPPO_LEAP_LORA_DIR", "")
  if loraDirEnv.len > 0:
    result.loraDir = loraDirEnv
  let hostEmbEnv = getEnv("HIPPO_LEAP_HOST_EMB", "")
  if hostEmbEnv.len > 0:
    result.hostEmbMode = parseHostEmbMode(hostEmbEnv)
  let hostKvEnv = getEnv("HIPPO_LEAP_HOST_KV", "").strip().toLowerAscii()
  if hostKvEnv in ["1", "true", "yes", "on"]:
    result.hostKv = true
  let kvQuantEnv = getEnv("HIPPO_LEAP_KV_QUANT", "")
  if kvQuantEnv.len > 0:
    result.kvQuantQ8 = parseKvQuantQ8(kvQuantEnv)
  let prefixRamEnv = getEnv("HIPPO_LEAP_PREFIX_CACHE_RAM_GB", "").strip()
  if prefixRamEnv.len > 0:
    result.prefixCacheRamGb = parseFloat(prefixRamEnv)
  let streamPrioEnv = getEnv("HIPPO_LEAP_STREAM_PRIORITY", "")
  if streamPrioEnv.len > 0:
    result.streamPriority = parseStreamPriority(streamPrioEnv)
  let noVramEnv = getEnv("HIPPO_LEAP_NO_VRAM_CHECK", "").strip().toLowerAscii()
  if noVramEnv in ["1", "true", "yes", "on"]:
    result.skipVramCheck = true
  let mmprojEnv = getEnv("HIPPO_LEAP_MMPROJ", "").strip()
  if mmprojEnv.len > 0:
    result.mmprojPath = mmprojEnv
  let hostMmprojEnv = getEnv("HIPPO_LEAP_HOST_MMPROJ", "")
  if hostMmprojEnv.len > 0:
    result.hostMmprojMode = parseHostEmbMode(hostMmprojEnv)
  let imgMaxTokEnv = getEnv("HIPPO_LEAP_IMAGE_MAX_TOKENS", "").strip()
  if imgMaxTokEnv.len > 0:
    result.imageMaxTokens = parseInt(imgMaxTokEnv)
  let servedModelEnv = getEnv("HIPPO_LEAP_SERVED_MODEL_NAME", "").strip()
  if servedModelEnv.len > 0:
    result.servedModelName = servedModelEnv
  let penLastNEnv = getEnv("HIPPO_LEAP_PENALTY_LAST_N", "").strip()
  if penLastNEnv.len > 0:
    result.penaltyLastN = max(0, parseInt(penLastNEnv))
