## Modular pure-Hippo GPU inference engine.
## Supports Llama, Qwen3, Qwen3.5 dense (qwen35), Qwen3.6 MoE (qwen35moe),
## and Qwen4 MoE (qwen4exp: Hyper-Connections, host-mmap PLE, QSA sparse attention)
## with quantized embeddings, fused GPU MoE, and zero per-layer host syncs.

when not defined(cpp):
  {.error: "gpu/engine requires Nim's C++ backend. Build with `nim cpp`.".}

import
  std/[algorithm, math, os, random, strformat, strutils, tables, times],
  hippo,
  ../[config, gguf_loader, model, quant, safetensors, sampling, tensor],
  ./[types, stage_profile, kernels_norm, kernels_quant, kernels_attn, kernels_deltanet, kernels_moe, kernels_qwen4, kernels_lora, kernels_vision]

when defined(profileHippo):

  type
    ProfileStats* = object
      hcMs*: float64
      pleMs*: float64
      deltaNetMs*: float64
      fullAttnMs*: float64
      moeRoutedMs*: float64
      moeSharedMs*: float64
      lmHeadMs*: float64
      otherMs*: float64
      decodeSteps*: int

  var gProfileStats*: ProfileStats

  template timeOp(field: untyped, streamExpr: HippoStream, body: untyped) =
    let doProfile =
      when defined(profilePrefill):
        when declared(seqLen): (seqLen >= 64)
        else: false
      else:
        when declared(allTokenLogits) and declared(seqLen): (seqLen == 1 or allTokenLogits)
        elif declared(seqLen): (seqLen == 1)
        elif declared(batchSize): true
        else: false
    if doProfile:
      let e0 = hippoEventCreate()
      let e1 = hippoEventCreate()
      hippoEventRecord(e0, streamExpr)
      body
      hippoEventRecord(e1, streamExpr)
      hippoEventSynchronize(e1)
      gProfileStats.field += float64(hippoEventElapsedTime(e0, e1))
      hippoEventDestroy(e0)
      hippoEventDestroy(e1)
    else:
      body
else:
  template timeOpStage(field: untyped): ProfStage =
    when astToStr(field) == "hcMs": psHc
    elif astToStr(field) == "pleMs": psPle
    elif astToStr(field) == "deltaNetMs": psDeltaNet
    elif astToStr(field) == "fullAttnMs": psQsa
    elif astToStr(field) == "moeRoutedMs": psMoeExp
    elif astToStr(field) == "lmHeadMs": psLmHead
    else: psOther

  template timeOp(field: untyped, streamExpr: HippoStream, body: untyped) =
    withStage(timeOpStage(field), streamExpr):
      body

const
  ZeroCopyPageBytes = 4096
  ZeroCopyMergeGapBytes = 262144
  WeightStageChunkBytes = 32 * 1024 * 1024
  VramHeadroomMinBytes = 256'i64 * 1024'i64 * 1024'i64
  DraftLmHeadDiscreteHeadroomBytes = 1024'i64 * 1024'i64 * 1024'i64
  DraftLmHeadMinVocab = 32768
  DraftLmHeadDefaultBits = 4
  Qwen4FullVocabSize = 248320
  Qwen4CtrlTailStart = 248044
  Qwen4DraftShortlistDefaultBase = 98304
  MtpEarlyStopDefaultMinProb = 0.85'f32
  StochMtpEarlyStopDefaultMinProb = 0.45'f32
  MaxMtpVerifyGraphLen = 8
  MaxMtpCatchupGraphLen = 16
  CatchupHostPinnedBytes = 1024
  StochHostOffParams = 0
  StochHostOffRandU = 256
  StochHostOffDraftToks = 768
  StochHostOffOverflow = 1280
  StochHostOffDistCount = 1312
  StochHostOffDistIds = 2048
  StochHostOffDistProbs = StochHostOffDistIds + GpuMaxBatchSlots * 16 * StochDraftMaxDistOut * sizeof(int32)
  StochHostOffSyncSlots = StochHostOffDistProbs + GpuMaxBatchSlots * 16 * StochDraftMaxDistOut * sizeof(float32)
  StochHostOffSyncOffs = StochHostOffSyncSlots + GpuMaxBatchSlots * sizeof(cint)
  StochHostOffSyncCnts = StochHostOffSyncOffs + GpuMaxBatchSlots * sizeof(cint)
  StochHostOffSyncToks = StochHostOffSyncCnts + GpuMaxBatchSlots * sizeof(cint)
  StochHostTotalBytes = StochHostOffSyncToks + GpuMaxBatchSlots * 32 * sizeof(cint)
  MaxPrefixCheckpoints* = 512
  DefaultDiscretePrefixCacheMaxBytes = 32'i64 * 1024'i64 * 1024'i64 * 1024'i64
  DefaultDiscretePrefixCacheMinBytes = 2'i64 * 1024'i64 * 1024'i64 * 1024'i64
  DefaultIntegratedPrefixCacheMaxBytes = 4'i64 * 1024'i64 * 1024'i64 * 1024'i64
  MinCheckpointTokens = 32
  MinCheckpointStepTokens = 64
  PrefillChunkSize* = 1024
  HighVramPrefillChunkSize* = 2560
  HighVramPrefillMinFreeBytes* = 24'i64 * 1024'i64 * 1024'i64 * 1024'i64
  GpuCandMaxOut* = 1024
  GpuCandMaxBatch* = 32

when HippoRuntime == "HIP":
  proc cGpuDeviceGetStreamPriorityRange(leastPriority, greatestPriority: ptr cint): cint {.
    importc: "hipDeviceGetStreamPriorityRange", header: "<hip/hip_runtime.h>".}
  proc cGpuStreamCreateWithPriority(stream: ptr HippoStream, flags: cuint, priority: cint): cint {.
    importc: "hipStreamCreateWithPriority", header: "<hip/hip_runtime.h>".}
  proc cGpuStreamGetPriority(stream: HippoStream, priority: ptr cint): cint {.
    importc: "hipStreamGetPriority", header: "<hip/hip_runtime.h>".}
elif HippoRuntime == "CUDA":
  proc cGpuDeviceGetStreamPriorityRange(leastPriority, greatestPriority: ptr cint): cint {.
    importc: "cudaDeviceGetStreamPriorityRange", header: "<cuda_runtime.h>".}
  proc cGpuStreamCreateWithPriority(stream: ptr HippoStream, flags: cuint, priority: cint): cint {.
    importc: "cudaStreamCreateWithPriority", header: "<cuda_runtime.h>".}
  proc cGpuStreamGetPriority(stream: HippoStream, priority: ptr cint): cint {.
    importc: "cudaStreamGetPriority", header: "<cuda_runtime.h>".}

proc createEngineStream*(priorityMode: StreamPriority): tuple[
    stream: HippoStream, least, greatest, actual: int, supported: bool] =
  ## Create a GPU stream with the requested priority (high/normal/low) and read back its negotiated priority.
  when HippoRuntime in ["HIP", "CUDA"]:
    var leastP: cint = 0
    var greatestP: cint = 0
    if cGpuDeviceGetStreamPriorityRange(addr leastP, addr greatestP) == 0:
      let lo = min(int(leastP), int(greatestP))
      let hi = max(int(leastP), int(greatestP))
      let target = case priorityMode
        of spHigh: int(greatestP)
        of spLow: int(leastP)
        of spNormal:
          if 0 >= lo and 0 <= hi: 0 else: (lo + hi) div 2
      var s: HippoStream
      if cGpuStreamCreateWithPriority(addr s, 0'u32, cint(target)) == 0:
        var actualP: cint = cint(target)
        discard cGpuStreamGetPriority(s, addr actualP)
        return (s, int(leastP), int(greatestP), int(actualP), true)
  else:
    discard priorityMode
  result = (hippoStreamCreate(), 0, 0, 0, false)

when defined(linux):
  const
    LinuxMadvRandom = 1'i32
    LinuxMadvSequential = 2'i32
    LinuxMadvWillNeed = 3'i32
    LinuxMadvDontNeed = 4'i32
    LinuxFadvRandom = 1'i32
    LinuxFadvSequential = 2'i32
    LinuxFadvWillNeed = 3'i32
    LinuxFadvDontNeed = 4'i32

  proc cPosixMadvise(p: pointer, length: csize_t, advice: cint): cint {.
    importc: "posix_madvise", header: "<sys/mman.h>".}
  proc cPosixFadvise(fd: cint, offset: int64, length: int64, advice: cint): cint {.
    importc: "posix_fadvise", header: "<fcntl.h>".}
  proc cMincore(p: pointer, length: csize_t, vec: ptr uint8): cint {.
    importc: "mincore", header: "<sys/mman.h>".}
  proc cPread(fd: cint, buf: pointer, count: csize_t, offset: int64): int {.
    importc: "pread", header: "<unistd.h>".}
  proc cOpenRdOnly(path: cstring, flags: cint): cint {.
    importc: "open", header: "<fcntl.h>".}
  proc cCloseFd(fd: cint): cint {.
    importc: "close", header: "<unistd.h>".}

  proc linuxTotalRamBytes(): int64 =
    ## Return host MemTotal in bytes from /proc/meminfo, or 0 if unavailable.
    if not fileExists("/proc/meminfo"):
      return 0'i64
    for line in readFile("/proc/meminfo").splitLines():
      if line.startsWith("MemTotal:"):
        let parts = line.splitWhitespace()
        if parts.len >= 2:
          return parseBiggestInt(parts[1]) * 1024'i64
    0'i64

  proc linuxAvailRamBytes(): int64 =
    ## Return host MemAvailable in bytes from /proc/meminfo, or 0 if unavailable.
    if not fileExists("/proc/meminfo"):
      return 0'i64
    for line in readFile("/proc/meminfo").splitLines():
      if line.startsWith("MemAvailable:"):
        let parts = line.splitWhitespace()
        if parts.len >= 2:
          return parseBiggestInt(parts[1]) * 1024'i64
    0'i64

  proc prefaultPleTableRange(shard: GgufShard, pleStart, pleEnd: int): tuple[
      resident: bool, prefaultedBytes: int64, elapsedMs: float64] =
    ## Sequentially stream any cold pages of Qwen4's host-mmap'd PLE table into Linux page cache
    ## at full sequential NFS/NVMe speed so Turn-1 prefill and decode avoid random 4 KB page faults.
    let pleSpan = pleEnd - pleStart
    if pleSpan <= 0 or pleEnd > shard.size:
      return (false, 0'i64, 0.0)
    let envOpt = getEnv("HIPPO_LEAP_PREFAULT_PLE", "").strip().toLowerAscii()
    if envOpt in ["0", "false", "off", "no"]:
      return (false, 0'i64, 0.0)
    let availRam = linuxAvailRamBytes()
    let totalRam = linuxTotalRamBytes()
    let minHeadroom = 8'i64 * 1024'i64 * 1024'i64 * 1024'i64
    if availRam > 0'i64 and availRam < int64(pleSpan) + minHeadroom and
       (totalRam == 0'i64 or totalRam < int64(pleSpan) + 24'i64 * 1024'i64 * 1024'i64 * 1024'i64):
      return (false, 0'i64, 0.0)

    let t0 = epochTime()
    const
      WindowBytes = 64 * 1024 * 1024
      ReadChunkBytes = 4 * 1024 * 1024
      WindowPages = WindowBytes div ZeroCopyPageBytes
    var mcVec = newSeq[uint8](WindowPages)
    var readBuf = newSeq[byte](ReadChunkBytes)
    var fd = shard.mem.handle
    var ownedFd = false
    if fd < 0 and shard.path.len > 0:
      fd = cOpenRdOnly(shard.path.cstring, 0'i32)
      ownedFd = fd >= 0
    defer:
      if ownedFd and fd >= 0:
        discard cCloseFd(fd)
    discard cPosixMadvise(cast[pointer](addr shard.data[pleStart]), csize_t(pleSpan), LinuxMadvSequential)
    if fd >= 0:
      discard cPosixFadvise(fd, int64(pleStart), int64(pleSpan), LinuxFadvSequential)

    var prefaulted = 0'i64
    var wOff = pleStart
    while wOff < pleEnd:
      let wLen = min(WindowBytes, pleEnd - wOff)
      let nPages = (wLen + ZeroCopyPageBytes - 1) div ZeroCopyPageBytes
      var allRes = false
      if cMincore(cast[pointer](addr shard.data[wOff]), csize_t(wLen), addr mcVec[0]) == 0'i32:
        allRes = true
        for p in 0 ..< nPages:
          if (mcVec[p] and 1'u8) == 0'u8:
            allRes = false
            break
      if not allRes:
        if fd >= 0:
          let nextOff = wOff + wLen
          if nextOff < pleEnd:
            let nextLen = min(WindowBytes, pleEnd - nextOff)
            discard cPosixFadvise(fd, int64(nextOff), int64(nextLen), LinuxFadvWillNeed)
          var rOff = wOff
          while rOff < wOff + wLen:
            let toRead = min(ReadChunkBytes, wOff + wLen - rOff)
            let got = cPread(fd, addr readBuf[0], csize_t(toRead), int64(rOff))
            if got <= 0:
              break
            rOff += got
            prefaulted += int64(got)
        else:
          discard cPosixMadvise(cast[pointer](addr shard.data[wOff]), csize_t(wLen), LinuxMadvWillNeed)
          var pOff = wOff
          while pOff < wOff + wLen:
            let pByte = cast[ptr byte](addr shard.data[pOff])
            var v: byte
            {.emit: [v, " = *(volatile unsigned char*)", pByte, ";"].}
            readBuf[0] = readBuf[0] xor v
            pOff += ZeroCopyPageBytes
          prefaulted += int64(wLen)
      wOff += wLen

    if fd >= 0:
      discard cPosixFadvise(fd, int64(pleStart), int64(pleSpan), LinuxFadvRandom)
    let elapsedMs = (epochTime() - t0) * 1000.0
    (true, prefaulted, elapsedMs)

  proc releaseCopiedMmapRange(shard: GgufShard, fileOff, byteLen: int) =
    ## Evict already-copied GPU weight pages from Linux page cache while keeping adjacent tensors hot.
    let pStart = ((fileOff + ZeroCopyPageBytes - 1) div ZeroCopyPageBytes) * ZeroCopyPageBytes
    let pEnd = ((fileOff + byteLen) div ZeroCopyPageBytes) * ZeroCopyPageBytes
    if pEnd <= pStart or pEnd > shard.size:
      return
    let span = pEnd - pStart
    discard cPosixMadvise(cast[pointer](addr shard.data[pStart]), csize_t(span), LinuxMadvDontNeed)
    if shard.mem.handle >= 0:
      discard cPosixFadvise(shard.mem.handle, int64(pStart), int64(span), LinuxFadvDontNeed)

type
  ZeroCopyRegion* = object
    shardIdx*: int
    regStart*: int
    regEnd*: int
    hostPtr*: pointer
    devBase*: pointer
    onlyTensorName*: string

  VramBudgetEstimate* = object
    weightsBytes*: int64
    kvBytes*: int64
    ssmBytes*: int64
    workspaceBytes*: int64
    totalBytes*: int64
    savedHostEmbBytes*: int64
    savedHostKvBytes*: int64

  SlabSlice* = object
    off*: int
    len*: int

  PrefixCheckpoint* = object
    tokens*: seq[int32]
    loraKey*: string
    hasMtp*: bool
    mtpValidLen*: int
    kvQuantQ8*: bool
    ropePosOffset*: int
    mropeT*: seq[int32]
    mropeH*: seq[int32]
    mropeW*: seq[int32]
    slab*: PinnedHostBuf
    totalBytes*: int64
    kvK*: seq[SlabSlice]
    kvV*: seq[SlabSlice]
    kvKScale*: seq[SlabSlice]
    kvVScale*: seq[SlabSlice]
    idxKPool*: seq[SlabSlice]
    idxKTail*: seq[SlabSlice]
    idxKTailRow*: seq[int]
    idxKFull*: seq[SlabSlice]
    convState*: seq[SlabSlice]
    recState*: seq[SlabSlice]
    pleConvState*: seq[SlabSlice]
    lastHc*: SlabSlice
    lastUsedTick*: int64
    isSessionTip*: bool

  HippoEngine* = object
    weights*: GpuModelWeights
    lora*: GpuLoraAdapter
    ws*: GpuWorkspace
    kv*: GpuKvCache
    ssm*: GpuSsmState
    nSlots*: int
    prevTokens*: seq[int32]
    slotPrevTokens*: seq[seq[int32]]
    cachedTokens*: seq[int32]
    cachedLoraKey*: string
    slotCachedTokens*: seq[seq[int32]]
    slotCachedLoraKey*: seq[string]
    mtpValidLen*: int
    slotMtpValidLen*: seq[int]
    slotRopePosOffset*: seq[int]
    slotMropeT*: seq[seq[int32]]
    slotMropeH*: seq[seq[int32]]
    slotMropeW*: seq[seq[int32]]
    activeChunkHasVision*: bool
    activeChunkHasMrope*: bool
    prefixCheckpoints*: seq[PrefixCheckpoint]
    prefixFreeSlabs*: seq[PinnedHostBuf]
    prefixFreeSlabBytes*: int64
    prefixTick*: int64
    prefixCacheEnabled*: bool
    prefixCacheMaxBytes*: int64
    prefixCacheBytes*: int64
    prefixCacheHits*: int64
    prefixLiveHits*: int64
    prefixKvSkipHits*: int64
    prefixCacheSaves*: int64
    prefixCacheReplaced*: int64
    prefixCacheEvictions*: int64
    prefixSlabReuses*: int64
    lastPrefixSaveMs*: float64
    lastPrefixRestoreMs*: float64
    lastPrefixReused*: int
    lastPrefillStartPos*: int
    lastPrefillCancelled*: bool
    hostPleBuf*: seq[float32]
    maxContextLen*: int
    curQsaMaxPos*: int
    zeroCopyRegions*: seq[ZeroCopyRegion]
    when UseGpuGraph:
      sparseQsaGraphBucketPos*: int
      decodeGraphExec*: GpuGraphExec
      decodeGraphReady*: bool
      sparseDecodeGraphExec*: GpuGraphExec
      sparseDecodeGraphReady*: bool
      mtpDraftGraphExec*: GpuGraphExec
      mtpDraftGraphReady*: bool
      mtpDraftGraphGreedy*: bool
      sparseMtpDraftGraphExec*: GpuGraphExec
      sparseMtpDraftGraphReady*: bool
      sparseMtpDraftGraphGreedy*: bool
      mtpDraftChainGraphExec*: GpuGraphExec
      mtpDraftChainGraphReady*: bool
      mtpDraftChainGraphLen*: int
      sparseMtpDraftChainGraphExec*: GpuGraphExec
      sparseMtpDraftChainGraphReady*: bool
      sparseMtpDraftChainGraphLen*: int
      mtpVerifyGraphExec*: array[2, array[MaxMtpVerifyGraphLen + 1, GpuGraphExec]]
      mtpVerifyGraphReady*: array[2, array[MaxMtpVerifyGraphLen + 1, bool]]
      sparseMtpVerifyGraphExec*: array[2, array[MaxMtpVerifyGraphLen + 1, GpuGraphExec]]
      sparseMtpVerifyGraphReady*: array[2, array[MaxMtpVerifyGraphLen + 1, bool]]
      batchDecodeGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      batchDecodeGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      sparseBatchDecodeGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      sparseBatchDecodeGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      batchDecodeGreedyGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      batchDecodeGreedyGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      sparseBatchDecodeGreedyGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      sparseBatchDecodeGreedyGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      batchMtpDraftGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      batchMtpDraftGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      batchMtpDraftGraphGreedy*: array[GpuMaxBatchSlots + 1, bool]
      sparseBatchMtpDraftGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      sparseBatchMtpDraftGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      sparseBatchMtpDraftGraphGreedy*: array[GpuMaxBatchSlots + 1, bool]
      batchMtpDraftChainGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      batchMtpDraftChainGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      batchMtpDraftChainGraphLen*: array[GpuMaxBatchSlots + 1, int]
      sparseBatchMtpDraftChainGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      sparseBatchMtpDraftChainGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      sparseBatchMtpDraftChainGraphLen*: array[GpuMaxBatchSlots + 1, int]
      batchMtpStochDraftChainGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      batchMtpStochDraftChainGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      batchMtpStochDraftChainGraphLen*: array[GpuMaxBatchSlots + 1, int]
      sparseBatchMtpStochDraftChainGraphExec*: array[GpuMaxBatchSlots + 1, GpuGraphExec]
      sparseBatchMtpStochDraftChainGraphReady*: array[GpuMaxBatchSlots + 1, bool]
      sparseBatchMtpStochDraftChainGraphLen*: array[GpuMaxBatchSlots + 1, int]
      batchMtpCatchupGraphExec*: array[MaxMtpCatchupGraphLen + 1, GpuGraphExec]
      batchMtpCatchupGraphReady*: array[MaxMtpCatchupGraphLen + 1, bool]
      batchMtpVerifyGraphExec*: array[GpuMaxBatchSlots + 1, array[MaxMtpVerifyGraphLen + 1, GpuGraphExec]]
      batchMtpVerifyGraphReady*: array[GpuMaxBatchSlots + 1, array[MaxMtpVerifyGraphLen + 1, bool]]
      batchMtpVerifyGraphGreedy*: array[GpuMaxBatchSlots + 1, array[MaxMtpVerifyGraphLen + 1, bool]]
      sparseBatchMtpVerifyGraphExec*: array[GpuMaxBatchSlots + 1, array[MaxMtpVerifyGraphLen + 1, GpuGraphExec]]
      sparseBatchMtpVerifyGraphReady*: array[GpuMaxBatchSlots + 1, array[MaxMtpVerifyGraphLen + 1, bool]]
      sparseBatchMtpVerifyGraphGreedy*: array[GpuMaxBatchSlots + 1, array[MaxMtpVerifyGraphLen + 1, bool]]
    slotSeenTrackerPtr*: seq[pointer]
    slotSeenKnownCount*: seq[int]
    seenBitsetWords*: int

proc initZeroCopyRegions(engine: var HippoEngine, m: Model): tuple[fullZeroCopy, dropMmapCache: bool] =
  ## Register GPU-used GGUF mmap ranges on unified-memory APUs for zero-copy weight access.
  ## Returns (fullZeroCopy, dropMmapCache): dropMmapCache is true on small APUs using cached hipMalloc.
  when HippoRuntime in ["HIP", "CUDA"] and declared(hippoHostRegister) and not defined(noZeroCopyWeights):
    var prop: HippoDeviceProp
    let dev = hippoGetDevice()
    hippoGetDeviceProperties(prop, dev)
    if (prop.integrated == 0 or prop.canMapHostMemory == 0) and not defined(forceZeroCopyWeights):
      return (false, false)
    # Small RDNA3 APUs (e.g. gfx1103 Phoenix/Hawk Point, cuCount < 16, zero MALL) map
    # hipHostRegister pages uncached (MTYPE_NC), costing 3-4x on WMMA prefill and 9-15% on decode.
    # Prefer cached hipMalloc (VRAM + GTT) whenever GPU weights fit comfortably in host RAM.
    when not defined(forceZeroCopyWeights):
      if prop.integrated != 0 and prop.multiProcessorCount < 16:
        var totalGpuWeightBytes = 0'i64
        for info in m.gguf.tensors:
          if info.nDims < 2'u32 or info.name == "per_layer_token_embd.weight":
            continue
          let nCols = int(info.ne[0])
          let nRows = int(info.ne[1])
          let nSlices = if info.nDims >= 3'u32: int(info.ne[2]) else: 1
          totalGpuWeightBytes += int64(nSlices) * int64(nRows) * int64(rowSizeForType(info.elemType, nCols))
        when defined(linux):
          let ramBytes = linuxTotalRamBytes()
          if ramBytes > 0'i64 and totalGpuWeightBytes <= (ramBytes * 7'i64) div 10'i64:
            return (false, true)
    for s in 0 ..< m.gguf.shards.len:
      let shard = m.gguf.shards[s]
      var spans: seq[(int, int)]
      for info in m.gguf.tensors:
        if info.shardIdx != s or info.nDims < 2'u32 or info.name == "per_layer_token_embd.weight":
          continue
        let nCols = int(info.ne[0])
        let nRows = int(info.ne[1])
        let nSlices = if info.nDims >= 3'u32: int(info.ne[2]) else: 1
        let byteLen = nSlices * nRows * rowSizeForType(info.elemType, nCols)
        let fileOff = int(shard.dataOffset + info.offset)
        let pStart = (fileOff div ZeroCopyPageBytes) * ZeroCopyPageBytes
        let pEnd = min(shard.size, ((fileOff + byteLen + ZeroCopyPageBytes - 1) div ZeroCopyPageBytes) * ZeroCopyPageBytes)
        if pEnd > pStart:
          spans.add((pStart, pEnd))
      if spans.len == 0:
        continue
      spans.sort(proc (a, b: (int, int)): int = cmp(a[0], b[0]))
      var merged: seq[(int, int)]
      merged.add(spans[0])
      for i in 1 ..< spans.len:
        let (ns, ne) = spans[i]
        if ns <= merged[^1][1] + ZeroCopyMergeGapBytes:
          if ne > merged[^1][1]:
            merged[^1][1] = ne
        else:
          merged.add((ns, ne))
      for (rs, re) in merged:
        let hostPtr = cast[pointer](addr shard.data[rs])
        hippoHostRegister(hostPtr, re - rs, HippoHostRegisterMapped or HippoHostRegisterReadOnly)
        let devBase = hippoHostGetDevicePointer(hostPtr)
        engine.zeroCopyRegions.add(ZeroCopyRegion(
          shardIdx: s, regStart: rs, regEnd: re, hostPtr: hostPtr, devBase: devBase))
    (engine.zeroCopyRegions.len > 0, false)
  else:
    discard engine
    discard m
    (false, false)

proc shouldHostMapTokenEmb(m: Model, hostEmbMode: HostEmbMode, fullZeroCopy: bool): bool =
  ## Return true when token_embd.weight should be zero-copy mapped from host mmap rather than copied to VRAM.
  if fullZeroCopy:
    return false
  if not m.infos.hasKey("token_embd.weight"):
    return false
  let tiedOutput = not m.infos.hasKey("output.weight")
  if tiedOutput:
    return false
  when HippoRuntime in ["HIP", "CUDA"] and declared(hippoHostRegister) and not defined(noZeroCopyWeights):
    var prop: HippoDeviceProp
    let dev = hippoGetDevice()
    hippoGetDeviceProperties(prop, dev)
    if prop.canMapHostMemory == 0:
      return false
    case hostEmbMode
    of hemOn: true
    of hemOff: false
    of hemAuto: prop.integrated == 0
  else:
    discard hostEmbMode
    false

proc initHostEmbRegion(engine: var HippoEngine, m: Model): int64 =
  ## Register only token_embd.weight's page-aligned mmap range as mapped read-only host memory; returns saved VRAM bytes.
  when HippoRuntime in ["HIP", "CUDA"] and declared(hippoHostRegister) and not defined(noZeroCopyWeights):
    if not m.infos.hasKey("token_embd.weight"):
      return 0'i64
    let info = m.infos["token_embd.weight"]
    let nCols = int(info.ne[0])
    let nRows = int(info.ne[1])
    let nSlices = if info.nDims >= 3'u32: int(info.ne[2]) else: 1
    let byteLen = nSlices * nRows * rowSizeForType(info.elemType, nCols)
    let shard = m.gguf.shards[info.shardIdx]
    let fileOff = int(shard.dataOffset + info.offset)
    let pStart = (fileOff div ZeroCopyPageBytes) * ZeroCopyPageBytes
    let pEnd = min(shard.size, ((fileOff + byteLen + ZeroCopyPageBytes - 1) div ZeroCopyPageBytes) * ZeroCopyPageBytes)
    if pEnd <= pStart:
      return 0'i64
    let hostPtr = cast[pointer](addr shard.data[pStart])
    hippoHostRegister(hostPtr, pEnd - pStart, HippoHostRegisterMapped or HippoHostRegisterReadOnly)
    let devBase = hippoHostGetDevicePointer(hostPtr)
    engine.zeroCopyRegions.add(ZeroCopyRegion(
      shardIdx: info.shardIdx,
      regStart: pStart,
      regEnd: pEnd,
      hostPtr: hostPtr,
      devBase: devBase,
      onlyTensorName: "token_embd.weight",
    ))
    int64(byteLen)
  else:
    discard engine
    discard m
    0'i64

proc lookupZeroCopyPtr(engine: HippoEngine, m: Model, name: string,
                       info: GgufTensorInfo, totalBytes: int): pointer =
  ## Return mapped GPU device pointer if tensor falls inside a registered zero-copy region.
  if engine.zeroCopyRegions.len == 0:
    return nil
  let shard = m.gguf.shards[info.shardIdx]
  let fileOff = int(shard.dataOffset + info.offset)
  for reg in engine.zeroCopyRegions:
    if reg.onlyTensorName.len > 0 and reg.onlyTensorName != name:
      continue
    if reg.shardIdx == info.shardIdx and fileOff >= reg.regStart and fileOff + totalBytes <= reg.regEnd:
      return cast[pointer](cast[uint](reg.devBase) + uint(fileOff - reg.regStart))
  nil

proc uploadF32Tensor(m: var Model, name: string, stream: HippoStream): GpuBuf =
  ## Upload a small 1D/2D parameter tensor (norms, biases, conv weights) as F32.
  let t = m.getTensor(name)
  uploadGpuBuf(unsafeAddr t.data[0], t.data.len * sizeof(float32), stream)

proc uploadOptionalF32(m: var Model, name: string, stream: HippoStream): GpuBuf =
  ## Upload an optional F32 tensor if present in the GGUF model.
  if m.infos.hasKey(name):
    result = uploadF32Tensor(m, name, stream)

proc uploadQuantMatrix(engine: HippoEngine, m: var Model, name: string,
                       stream: HippoStream,
                       stageA: pointer = nil, stageB: pointer = nil, stageBytes: int = 0,
                       dropMmapCache = false): GpuQuantMatrix =
  ## Map (on unified-memory APUs or host-mapped token_embd) or upload raw quantized 2D/3D weight bytes for GPU kernels.
  if not m.infos.hasKey(name):
    raise newException(KeyError, "missing weight tensor: " & name)
  let info = m.infos[name]
  let nCols = int(info.ne[0])
  let nRows = int(info.ne[1])
  let nSlices = if info.nDims >= 3'u32: int(info.ne[2]) else: 1
  let rowBytes = rowSizeForType(info.elemType, nCols)
  let sliceBytes = nRows * rowBytes
  let totalBytes = sliceBytes * nSlices
  let mappedPtr = lookupZeroCopyPtr(engine, m, name, info, totalBytes)
  let buf = if mappedPtr != nil:
    GpuBuf(devPtr: mappedPtr, sizeBytes: totalBytes)
  else:
    uploadGpuBufStaged(tensorDataPtr(m.gguf, info), totalBytes, stageA, stageB, stageBytes, stream)
  when defined(linux):
    if dropMmapCache and mappedPtr == nil and totalBytes >= 1024 * 1024:
      let shard = m.gguf.shards[info.shardIdx]
      releaseCopiedMmapRange(shard, int(shard.dataOffset + info.offset), totalBytes)
  else:
    discard dropMmapCache
  result = GpuQuantMatrix(
    buf: buf,
    nCols: nCols,
    nRows: nRows,
    qType: info.elemType,
    sliceBytes: sliceBytes,
    nSlices: nSlices,
  )

proc dequantRowHost(src: ptr UncheckedArray[byte], dst: ptr UncheckedArray[float32],
                    elemType: int32, nCols: int) =
  ## Dequantize a single row from host-mmap'd GGUF memory into dst[0 ..< nCols].
  case elemType
  of GgmlTypeF32:
    copyMem(addr dst[0], addr src[0], nCols * sizeof(float32))
  of GgmlTypeF16:
    let srcU16 = cast[ptr UncheckedArray[uint16]](src)
    for i in 0 ..< nCols:
      dst[i] = quant.halfToFloat(srcU16[i])
  of GgmlTypeBF16:
    dequantRowBF16(src, dst, nCols)
  of GgmlTypeQ5_0:
    dequantRowQ5_0(src, dst, nCols)
  of GgmlTypeQ5_1:
    dequantRowQ5_1(src, dst, nCols)
  of GgmlTypeQ8_0:
    dequantRowQ8_0(src, dst, nCols)
  of GgmlTypeQ4K:
    dequantRowQ4K(src, dst, nCols)
  of GgmlTypeQ5K:
    dequantRowQ5K(src, dst, nCols)
  of GgmlTypeQ6K:
    dequantRowQ6K(src, dst, nCols)
  of GgmlTypeIQ4NL:
    dequantRowIQ4NL(src, dst, nCols)
  of GgmlTypeIQ4XS:
    dequantRowIQ4XS(src, dst, nCols)
  else:
    raise newException(ValueError, "unsupported host PLE dequant type: " & $elemType)

proc isRecurrentLayer(hp: HParams, layer: int): bool =
  ## Return true when `layer` uses Gated DeltaNet recurrent attention.
  if layer < hp.recurrentLayers.len:
    return hp.recurrentLayers[layer]
  if hp.fullAttnInterval > 0:
    return ((layer + 1) mod hp.fullAttnInterval) != 0
  false

proc isPleLayer(hp: HParams, layer: int): bool =
  ## Return true when `layer` applies Qwen4 Per-Layer Embeddings.
  for pl in hp.pleLayers:
    if int(pl) == layer:
      return true
  false

proc kvSlotBytesForConfig*(maxContextLen, nHeadKv, headDim: int, kvQuantQ8 = false): int =
  ## Compute per-slot byte size of one K or V cache buffer (256-byte aligned for Q8_0).
  let kvDim = nHeadKv * headDim
  if kvQuantQ8:
    let rawBytes = maxContextLen * kvDim + maxContextLen * (kvDim div 32) * sizeof(uint16)
    ((rawBytes + 255) div 256) * 256
  else:
    maxContextLen * kvDim * sizeof(uint16)

proc resolvePrefixCacheMaxBytes*(prefixCacheRamGb: float64, isIntegrated: bool): int64 =
  ## Resolve host-RAM byte budget for LRU prefix checkpoints (negative = auto from host RAM, 0 = off).
  if prefixCacheRamGb >= 0.0:
    return int64(prefixCacheRamGb * 1024.0 * 1024.0 * 1024.0)
  when defined(linux):
    let totalRam = linuxTotalRamBytes()
    if totalRam > 0'i64:
      if isIntegrated:
        return min(DefaultIntegratedPrefixCacheMaxBytes, max(512'i64 * 1024'i64 * 1024'i64, totalRam div 16'i64))
      return min(DefaultDiscretePrefixCacheMaxBytes, max(DefaultDiscretePrefixCacheMinBytes, totalRam div 4'i64))
  if isIntegrated:
    DefaultIntegratedPrefixCacheMaxBytes
  else:
    DefaultDiscretePrefixCacheMinBytes

proc estimateGpuVramBytes*(m: Model, maxContextLen: int, loadMtp: bool, nSlots: int,
                           hostEmbMapped: bool, kvQuantQ8 = false,
                           hostKv = false): VramBudgetEstimate =
  ## Estimate peak GPU VRAM bytes (weights, KV caches, SSM/PLE states, and peak prefill workspace).
  let hp = m.hparams
  let slots = clamp(nSlots, 1, GpuMaxBatchSlots)
  let mtpPrefix = "blk." & $hp.nLayer & "."
  let hasMtp = loadMtp and hp.arch == "qwen4exp" and hp.nextnPredictLayers >= 1 and
               m.infos.hasKey(mtpPrefix & "nextn.eh_proj.weight")

  for info in m.gguf.tensors:
    if info.name == "per_layer_token_embd.weight" or info.name == "per_layer_token_embd.scale":
      continue
    if (not hasMtp) and hp.arch == "qwen4exp" and info.name.startsWith(mtpPrefix):
      continue
    var tBytes = 0'i64
    if info.nDims >= 2'u32:
      let nCols = int(info.ne[0])
      let nRows = int(info.ne[1])
      let nSlices = if info.nDims >= 3'u32: int(info.ne[2]) else: 1
      tBytes = int64(nSlices) * int64(nRows) * int64(rowSizeForType(info.elemType, nCols))
    else:
      tBytes = int64(info.ne[0]) * int64(sizeof(float32))
    if info.name == "token_embd.weight" and hostEmbMapped:
      result.savedHostEmbBytes += tBytes
    else:
      result.weightsBytes += tBytes

  let perSlotKv = int64(kvSlotBytesForConfig(maxContextLen, hp.nHeadKv, hp.headDim, kvQuantQ8))
  let idxKBytes = if hp.indexerHeadSize > 0: int64(maxContextLen) * int64(hp.indexerHeadSize) * int64(sizeof(float32)) else: 0'i64
  let convDim = if hp.ssmInnerSize > 0: hp.ssmInnerSize + 2 * hp.ssmGroupCount * hp.ssmStateSize else: 0
  let convBytes = int64(max(hp.ssmConvKernel - 1, 1)) * int64(convDim) * int64(sizeof(float32))
  let nVHeads = if hp.ssmDtRank > 0: hp.ssmDtRank else: hp.ssmGroupCount
  let recBytes = int64(nVHeads) * int64(hp.ssmStateSize) * int64(hp.ssmStateSize) * int64(sizeof(float32))
  let pleHist = max((hp.pleConvKernel - 1) * hp.pleNgramSize, 1)
  let pleConvBytes = int64(pleHist) * int64(max(hp.hcMult * hp.nEmb, 1)) * int64(sizeof(float32))

  var nSsmLayers = 0
  var nPleLayers = 0
  for l in 0 ..< hp.nLayer:
    if isRecurrentLayer(hp, l):
      inc nSsmLayers
    else:
      let layerKvBytes = int64(slots) * 2'i64 * perSlotKv
      if hostKv:
        result.savedHostKvBytes += layerKvBytes
      else:
        result.kvBytes += layerKvBytes
      if hp.arch == "qwen4exp" and idxKBytes > 0'i64:
        let layerIdxBytes = int64(slots) * idxKBytes
        if hostKv:
          result.savedHostKvBytes += layerIdxBytes
        else:
          result.kvBytes += layerIdxBytes
        let cr = if l < hp.compressRatios.len: int(hp.compressRatios[l]) else: 0
        if cr > 0 and hp.indexerHeadSize <= 256:
          result.kvBytes += int64(slots) * int64(maxContextLen div cr) * int64(hp.indexerHeadSize) * int64(sizeof(uint16))
    if hp.arch == "qwen4exp" and isPleLayer(hp, l):
      inc nPleLayers

  if hasMtp:
    let mtpKvBytes = int64(slots) * 2'i64 * perSlotKv
    if hostKv:
      result.savedHostKvBytes += mtpKvBytes
    else:
      result.kvBytes += mtpKvBytes
    if idxKBytes > 0'i64:
      let mtpIdxBytes = int64(slots) * idxKBytes
      if hostKv:
        result.savedHostKvBytes += mtpIdxBytes
      else:
        result.kvBytes += mtpIdxBytes
      let cr = if hp.nLayer < hp.compressRatios.len: int(hp.compressRatios[hp.nLayer]) else: 0
      if cr > 0 and hp.indexerHeadSize <= 256:
        result.kvBytes += int64(slots) * int64(maxContextLen div cr) * int64(hp.indexerHeadSize) * int64(sizeof(uint16))

  if hostKv and result.savedHostKvBytes > 0'i64:
    # Single shared VRAM staging buffer (1 layer x 1 slot K+V) for fast sequential prefill DMA.
    let stageBytes = 2'i64 * perSlotKv
    result.kvBytes += stageBytes
    result.savedHostKvBytes = max(0'i64, result.savedHostKvBytes - stageBytes)

  let ssmPerStep = int64(nSsmLayers) * (convBytes + recBytes) + int64(nPleLayers) * pleConvBytes
  result.ssmBytes = int64(slots) * ssmPerStep
  if hasMtp:
    let snapRecPerSlot = if hp.ssmStateSize == 128 and hp.ssmGroupCount > 0:
                           recBytes
                         else:
                           3'i64 * recBytes
    let snapPerSlot = int64(nSsmLayers) * (3'i64 * convBytes + snapRecPerSlot) +
                      int64(nPleLayers) * 3'i64 * pleConvBytes
    result.ssmBytes += int64(slots) * snapPerSlot

  let peakSeq = min(max(maxContextLen, 64), PrefillChunkSize)
  let qDim = max(hp.nHead * hp.headDim, hp.nEmb)
  let qkvGateDim = convDim + hp.ssmInnerSize
  let hcDim = if hp.hcMult > 0: hp.hcMult * hp.nEmb else: 0
  var baseMaxDim = max(max(hp.nEmb, hp.nFfn), max(qDim * 2, qkvGateDim))
  if hp.nExperts > 0:
    baseMaxDim = max(baseMaxDim, hp.nExperts)
    baseMaxDim = max(baseMaxDim, hp.sharedExpertFfnDim)
  let wideMaxDim = max(baseMaxDim, hcDim * 2)
  let xFp16Dim = max(max(hp.nEmb, qDim), max(hp.ssmInnerSize, max(hp.nFfn, hp.sharedExpertFfnDim)))
  let act0Bytes = int64(max(peakSeq * hp.nEmb, min(peakSeq, 8) * hp.nVocab)) * int64(sizeof(float32))
  let act1Bytes = int64(peakSeq) * int64(max(hp.nEmb, qDim)) * int64(sizeof(float32))
  let x16Bytes = int64(peakSeq) * int64(xFp16Dim) * int64(sizeof(uint16))
  let scratchBytes = 2'i64 * int64(peakSeq) * int64(wideMaxDim + baseMaxDim) * int64(sizeof(float32))
  var wsBytes = act0Bytes + act1Bytes + x16Bytes + scratchBytes
  if hp.headDim > 0 and hp.headDim <= AttnFlashMaxHeadDim and (hp.headDim and 3) == 0:
    let splitSlots = int64(AttnSplitMaxSeq) * int64(hp.nHead) * int64(AttnSplitMaxK)
    wsBytes += splitSlots * int64(hp.headDim + 2) * int64(sizeof(float32))
  if hp.nExperts > 0:
    let moeSlots = hp.nExpertsUsed + 1
    wsBytes += int64(peakSeq) * int64(moeSlots) * int64(hp.expertFfnDim) * int64(sizeof(float32))
    wsBytes += int64(peakSeq) * int64(hp.nEmb) * int64(sizeof(float32))
  if hp.hcMult > 0:
    wsBytes += int64(peakSeq) * int64(hcDim) * int64(sizeof(float32) + sizeof(uint16))
    wsBytes += int64(peakSeq) * int64(max(hcDim, qkvGateDim)) * int64(sizeof(float32))
    wsBytes += int64(peakSeq) * int64(hp.hcMult) * int64(sizeof(float32))
  if hp.pleNgramSize > 1 and hp.pleHeadsPerNgram > 0 and hp.pleEmbDim > 0:
    let pleFlatDim = (hp.pleNgramSize - 1) * hp.pleHeadsPerNgram * hp.pleEmbDim
    wsBytes += int64(peakSeq) * int64(pleFlatDim) * int64(sizeof(float32))
  if hp.indexerTopK > 0 and hp.indexerHeadSize > 0:
    var minCompress = 0
    for c in hp.compressRatios:
      if int(c) > 0 and (minCompress == 0 or int(c) < minCompress):
        minCompress = int(c)
    if minCompress <= 0:
      minCompress = 1
    let maxPools = max(maxContextLen div minCompress, 1)
    let maxTopPools = max(hp.indexerTopK div minCompress, 1)
    if hp.indexerHeadSize > 256:
      wsBytes += int64(slots) * int64(maxPools) * int64(hp.indexerHeadSize) * int64(sizeof(uint16))
    let scoreRows = qsaScoreMaxRows(max(peakSeq, slots), maxPools)
    wsBytes += int64(scoreRows) * int64(maxPools) * int64(sizeof(float32))
    wsBytes += int64(max(peakSeq, slots)) * int64(maxTopPools) * int64(sizeof(int32))
  result.workspaceBytes = wsBytes
  result.totalBytes = result.weightsBytes + result.kvBytes + result.ssmBytes + result.workspaceBytes

proc formatVramBudgetError*(est: VramBudgetEstimate, freeBytes, totalBytes: int64,
                            maxContextLen, nSlots: int, hostEmbMapped, kvQuantQ8: bool,
                            hostKv = false): string =
  ## Format a human-readable preflight VRAM budget error with exact breakdown and remediation hints.
  const GiB = 1024.0 * 1024.0 * 1024.0
  let needGiB = float64(est.totalBytes) / GiB
  let freeGiB = float64(freeBytes) / GiB
  let totalGiB = float64(totalBytes) / GiB
  let wGiB = float64(est.weightsBytes) / GiB
  let kvGiB = float64(est.kvBytes) / GiB
  let ssmGiB = float64(est.ssmBytes) / GiB
  let wsGiB = float64(est.workspaceBytes) / GiB
  result = &"Insufficient GPU VRAM before model load: estimated {needGiB:.2f} GiB exceeds usable free VRAM " &
           &"({freeGiB:.2f} GiB free / {totalGiB:.2f} GiB total, reserving 0.25 GiB runtime headroom).\n" &
           &"  Breakdown (context={maxContextLen}, slots={nSlots}): " &
           &"weights={wGiB:.2f} GiB, kv={kvGiB:.2f} GiB, ssm={ssmGiB:.2f} GiB, peak_workspace={wsGiB:.2f} GiB"
  if hostEmbMapped and est.savedHostEmbBytes > 0'i64:
    let savedMiB = int((est.savedHostEmbBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
    result.add(&" (token_embd host-mapped, saved {savedMiB} MiB)")
  if hostKv and est.savedHostKvBytes > 0'i64:
    let savedMiB = int((est.savedHostKvBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
    result.add(&" (KV/idxK host-mapped, saved {savedMiB} MiB)")
  result.add("\n  Suggestions: reduce --context or --parallel")
  if not hostEmbMapped:
    result.add(", enable --host-emb")
  if not hostKv:
    result.add(", enable --host-kv")
  if not kvQuantQ8:
    result.add(", use --kv-quant q8_0")
  result.add(", use a smaller quant (e.g. IQ4_XS / Q4_K_M), or bypass with --no-vram-check.")

proc checkDiscreteVramBudget(m: Model, maxContextLen: int, loadMtp: bool, nSlots: int,
                             hostEmbMapped, kvQuantQ8, hostKv, skipVramCheck: bool) =
  ## Fail fast on discrete GPUs when estimated VRAM exceeds hipMemGetInfo free VRAM minus headroom.
  if skipVramCheck:
    return
  when HippoRuntime in ["HIP", "CUDA"]:
    var prop: HippoDeviceProp
    let dev = hippoGetDevice()
    hippoGetDeviceProperties(prop, dev)
    if prop.integrated != 0:
      return
    var freeB, totalB: csize_t
    if not gpuMemGetInfo(freeB, totalB):
      return
    let est = estimateGpuVramBytes(m, maxContextLen, loadMtp, nSlots, hostEmbMapped, kvQuantQ8, hostKv)
    let avail = int64(freeB) - VramHeadroomMinBytes
    if est.totalBytes > avail:
      raise newException(ValueError, formatVramBudgetError(
        est, int64(freeB), int64(totalB), maxContextLen, nSlots, hostEmbMapped, kvQuantQ8, hostKv))
  else:
    discard m; discard maxContextLen; discard loadMtp; discard nSlots
    discard hostEmbMapped; discard kvQuantQ8; discard hostKv

proc initWorkspace(ws: var GpuWorkspace, hp: HParams, maxSeqLen, maxContextLen: int,
                   nSlots = 1, maxLogitsRows = 0, streamPriority = spHigh) =
  ## Allocate or grow reusable GPU workspace scratch buffers for up to maxSeqLen tokens.
  if not ws.initialized:
    let sp = createEngineStream(streamPriority)
    ws.stream = sp.stream
    ws.streamPriorityMode = streamPriority
    ws.streamPriorityLeast = sp.least
    ws.streamPriorityGreatest = sp.greatest
    ws.streamPriorityActual = sp.actual
    ws.streamPrioritySupported = sp.supported
    ws.benchStartEvt = hippoEventCreate()
    ws.benchEndEvt = hippoEventCreate()
    ws.eventsReady = true
    ws.initialized = true

  let qDim = max(hp.nHead * hp.headDim, hp.nEmb)
  let convDim = if hp.ssmInnerSize > 0:
    hp.ssmInnerSize + 2 * hp.ssmGroupCount * hp.ssmStateSize
  else: 0
  let qkvGateDim = convDim + hp.ssmInnerSize
  let hcDim = if hp.hcMult > 0: hp.hcMult * hp.nEmb else: 0

  var baseMaxDim = max(max(hp.nEmb, hp.nFfn), max(qDim * 2, qkvGateDim))
  if hp.nExperts > 0:
    baseMaxDim = max(baseMaxDim, hp.nExperts)
    baseMaxDim = max(baseMaxDim, hp.sharedExpertFfnDim)
  let wideMaxDim = max(baseMaxDim, hcDim * 2)

  # Only act0 holds output logits (at most 1 token during prefill/decode, or <= 32 during batched MTP verify).
  let logitsRows = if maxLogitsRows > 0: maxLogitsRows else: min(maxSeqLen, 8)
  let act0Bytes = max(maxSeqLen * hp.nEmb, logitsRows * hp.nVocab) * sizeof(float32)
  let wideTokBytes = maxSeqLen * wideMaxDim * sizeof(float32)
  let baseTokBytes = maxSeqLen * baseMaxDim * sizeof(float32)
  ensureGpuBuf(ws.act0, act0Bytes)
  ensureGpuBuf(ws.act1, maxSeqLen * max(hp.nEmb, qDim) * sizeof(float32))
  let xFp16Dim = max(max(hp.nEmb, qDim), max(hp.ssmInnerSize, max(hp.nFfn, hp.sharedExpertFfnDim)))
  ensureGpuBuf(ws.xFp16, maxSeqLen * xFp16Dim * sizeof(uint16))
  let moePairMinBytes = if hp.nExperts > 0:
    min(maxSeqLen, 32) * (hp.nExpertsUsed + 1) * hp.nEmb * sizeof(float32)
  else: 0
  ensureGpuBuf(ws.scratch0, wideTokBytes)
  ensureGpuBuf(ws.scratch1, max(wideTokBytes, moePairMinBytes))
  ensureGpuBuf(ws.scratch2, baseTokBytes)
  ensureGpuBuf(ws.scratch3, baseTokBytes)
  let batchMetaElems = max(maxSeqLen, GpuMaxBatchSlots)
  ensureGpuBuf(ws.tokenIdBuf, batchMetaElems * sizeof(int32))
  ensureGpuBuf(ws.posBuf, sizeof(cint))
  ensureGpuBuf(ws.batchPosBuf, batchMetaElems * sizeof(cint))
  ensureGpuBuf(ws.batchSlotBuf, batchMetaElems * sizeof(cint))
  ensureGpuBuf(ws.batchSlotIdBuf, GpuMaxBatchSlots * sizeof(cint))
  ensureGpuBuf(ws.batchRecParityBuf, GpuMaxBatchSlots * sizeof(cint))
  ensureGpuBuf(ws.batchPendingReplayBuf, GpuMaxBatchSlots * sizeof(cint))
  ensureGpuBuf(ws.rollbackSlotIdsBuf, GpuMaxBatchSlots * sizeof(cint))
  ensureGpuBuf(ws.rollbackSnapIdxBuf, GpuMaxBatchSlots * sizeof(cint))
  ensureGpuBuf(ws.argmaxResult, 2 * batchMetaElems * sizeof(cint))
  ensureGpuBuf(ws.argmaxPartBuf, argmaxScratchBytes(max(batchMetaElems, GpuCandMaxBatch)))
  ensureGpuBuf(ws.candCounts, GpuCandMaxBatch * sizeof(int32))
  ensureGpuBuf(ws.candIds, GpuCandMaxBatch * GpuCandMaxOut * sizeof(int32))
  ensureGpuBuf(ws.candVals, GpuCandMaxBatch * GpuCandMaxOut * sizeof(float32))
  ensureGpuBuf(ws.candHist, GpuCandMaxBatch * LogitHistBins * sizeof(int32))
  ensureGpuBuf(ws.candBlockZ, GpuCandMaxBatch * LogitFilterBlocks * sizeof(float32))
  ensureGpuBuf(ws.candWantMin, GpuCandMaxBatch * sizeof(int32))
  ensureGpuBuf(ws.candExtraDelta, GpuCandMaxBatch * sizeof(float32))
  ensureGpuBuf(ws.candMaxDelta, GpuCandMaxBatch * sizeof(float32))
  ensureGpuBuf(ws.candInvTemp, GpuCandMaxBatch * sizeof(float32))
  ensureGpuBuf(ws.candChosenDelta, GpuCandMaxBatch * sizeof(float32))
  ensureGpuBuf(ws.candTotalZ, GpuCandMaxBatch * sizeof(float32))
  if hp.headDim > 0 and hp.headDim <= AttnFlashMaxHeadDim and (hp.headDim and 3) == 0:
    let splitSlots = AttnSplitMaxSeq * hp.nHead * AttnSplitMaxK
    ensureGpuBuf(ws.attnSplitAcc, splitSlots * hp.headDim * sizeof(float32))
    ensureGpuBuf(ws.attnSplitMax, splitSlots * sizeof(float32))
    ensureGpuBuf(ws.attnSplitSum, splitSlots * sizeof(float32))

  if hp.nExperts > 0:
    let moeSlots = hp.nExpertsUsed + 1
    ensureGpuBuf(ws.moeIndices, maxSeqLen * hp.nExpertsUsed * sizeof(int32))
    ensureGpuBuf(ws.moeWeights, maxSeqLen * moeSlots * sizeof(float32))
    ensureGpuBuf(ws.moeInter, maxSeqLen * moeSlots * hp.expertFfnDim * sizeof(float32))
    ensureGpuBuf(ws.moeDownBuf, maxSeqLen * hp.nEmb * sizeof(float32))
    ensureGpuBuf(ws.moeExpertCounts, hp.nExperts * sizeof(int32))
    ensureGpuBuf(ws.moeExpertOffsets, hp.nExperts * sizeof(int32))
    let maxTiles32 = hp.nExperts + (maxSeqLen * hp.nExpertsUsed) div 32 + 16
    ensureGpuBuf(ws.moeActiveExperts, maxTiles32 * sizeof(int32))
    ensureGpuBuf(ws.moeSortedPairs, maxSeqLen * hp.nExpertsUsed * sizeof(int32))
    if ws.moeRouterDone.devPtr == nil:
      ensureGpuBuf(ws.moeRouterDone, 8 * sizeof(int32))
      zeroGpuBuf(ws.moeRouterDone, ws.stream)
    ensureGpuBuf(ws.moeGrpMeta, (1 + 260 * 34) * sizeof(int32))

  if hp.hcMult > 0:
    ensureGpuBuf(ws.hcState, maxSeqLen * hcDim * sizeof(float32))
    if maxSeqLen >= 64:
      ensureGpuBuf(ws.hcStateBf16, maxSeqLen * hcDim * sizeof(uint16))
    ensureGpuBuf(ws.hcScratch, maxSeqLen * max(hcDim, qkvGateDim) * sizeof(float32))
    ensureGpuBuf(ws.hcInject, maxSeqLen * hp.hcMult * sizeof(float32))
    if hp.nextnPredictLayers > 0:
      let mtpSlots = clamp(nSlots, 1, GpuMaxBatchSlots)
      ensureGpuBuf(ws.mtpPendingH, mtpSlots * hcDim * sizeof(float32))
      ensureGpuBuf(ws.mtpDraftH, mtpSlots * hcDim * sizeof(float32))
      ensureGpuBuf(ws.mtpHIn, maxSeqLen * hcDim * sizeof(float32))
      ensureGpuBuf(ws.mtpDraftToks, GpuMaxBatchSlots * 16 * sizeof(int32))
      let bitsetWords = (max(hp.nVocab, 1) + 31) div 32
      ensureGpuBuf(ws.seenBitset, mtpSlots * bitsetWords * sizeof(uint32))
      ensureGpuBuf(ws.seenSyncToksBuf, max(GpuMaxBatchSlots * 32, 4096) * sizeof(cint))
      ensureGpuBuf(ws.seenSyncSlotBuf, GpuMaxBatchSlots * sizeof(cint))
      ensureGpuBuf(ws.seenSyncOffBuf, GpuMaxBatchSlots * sizeof(cint))
      ensureGpuBuf(ws.seenSyncCntBuf, GpuMaxBatchSlots * sizeof(cint))
      ensureGpuBuf(ws.stochDraftParamsBuf, GpuMaxBatchSlots * StochDraftParamStride * sizeof(float32))
      ensureGpuBuf(ws.stochDraftRandUBuf, GpuMaxBatchSlots * 16 * sizeof(float32))
      ensureGpuBuf(ws.stochDraftDistCount, GpuMaxBatchSlots * 16 * sizeof(int32))
      ensureGpuBuf(ws.stochDraftDistIds, GpuMaxBatchSlots * 16 * StochDraftMaxDistOut * sizeof(int32))
      ensureGpuBuf(ws.stochDraftDistProbs, GpuMaxBatchSlots * 16 * StochDraftMaxDistOut * sizeof(float32))
      ensureGpuBuf(ws.stochDraftOverflow, GpuMaxBatchSlots * sizeof(int32))

  if hp.pleNgramSize > 1 and hp.pleHeadsPerNgram > 0 and hp.pleEmbDim > 0:
    let pleFlatDim = (hp.pleNgramSize - 1) * hp.pleHeadsPerNgram * hp.pleEmbDim
    ensureGpuBuf(ws.pleEmb, maxSeqLen * pleFlatDim * sizeof(float32))

  if hp.indexerTopK > 0 and hp.indexerHeadSize > 0:
    var minCompress = 0
    for c in hp.compressRatios:
      if int(c) > 0 and (minCompress == 0 or int(c) < minCompress):
        minCompress = int(c)
    if minCompress <= 0:
      minCompress = 1
    let maxPools = max(maxContextLen div minCompress, 1)
    let maxTopPools = max(hp.indexerTopK div minCompress, 1)
    let poolSlots = clamp(nSlots, 1, GpuMaxBatchSlots)
    if hp.indexerHeadSize > 256:
      ensureGpuBuf(ws.qsaPoolK, poolSlots * maxPools * hp.indexerHeadSize * sizeof(uint16))
    let scoreRows = qsaScoreMaxRows(max(maxSeqLen, poolSlots), maxPools)
    ensureGpuBuf(ws.qsaScores, scoreRows * maxPools * sizeof(float32))
    ensureGpuBuf(ws.qsaSelPools, max(maxSeqLen, poolSlots) * maxTopPools * sizeof(int32))

proc slotDevPtr(buf: GpuBuf, slot, slotBytes: int): pointer {.inline.} =
  ## Return device pointer for sequence slot `slot` inside a multi-slot GPU buffer.
  if buf.devPtr == nil or slot <= 0 or slotBytes <= 0:
    return buf.devPtr
  cast[pointer](cast[uint](buf.devPtr) + uint(slot * slotBytes))

proc allocKvBuf(sizeBytes: int, hostMapped: bool): GpuBuf =
  ## Allocate a KV or raw indexer K cache buffer in GPU VRAM or mapped pinned host RAM.
  if hostMapped:
    allocHostMappedGpuBuf(sizeBytes)
  else:
    allocGpuBuf(sizeBytes)

proc initCaches(engine: var HippoEngine, hp: HParams, maxContextLen: int,
                nSlots = 1, kvQuantQ8 = false, hostKv = false) =
  ## Allocate KV cache buffers for full-attention layers and SSM/PLE states for up to nSlots sequences.
  if kvQuantQ8 and (hp.headDim and 31) != 0:
    raise newException(ValueError, &"q8_0 KV cache requires headDim divisible by 32, got {hp.headDim}")
  let slots = clamp(nSlots, 1, GpuMaxBatchSlots)
  engine.maxContextLen = maxContextLen
  engine.nSlots = slots
  engine.slotPrevTokens = newSeq[seq[int32]](slots)
  engine.slotCachedTokens = newSeq[seq[int32]](slots)
  engine.slotCachedLoraKey = newSeq[string](slots)
  engine.slotMtpValidLen = newSeq[int](slots)
  engine.slotRopePosOffset = newSeq[int](slots)
  engine.slotMropeT = newSeq[seq[int32]](slots)
  engine.slotMropeH = newSeq[seq[int32]](slots)
  engine.slotMropeW = newSeq[seq[int32]](slots)
  let totalAttnMapLen = hp.nLayer + (if engine.weights.mtp.present: 1 else: 0)
  let kvBytes = kvSlotBytesForConfig(maxContextLen, hp.nHeadKv, hp.headDim, kvQuantQ8)
  let kvScaleOffBytes = if kvQuantQ8: maxContextLen * hp.nHeadKv * hp.headDim else: 0
  let idxKBytes = if hp.indexerHeadSize > 0: maxContextLen * hp.indexerHeadSize * sizeof(float32) else: 0
  let convDim = if hp.ssmInnerSize > 0:
    hp.ssmInnerSize + 2 * hp.ssmGroupCount * hp.ssmStateSize
  else: 0
  let convBytes = max(hp.ssmConvKernel - 1, 1) * convDim * sizeof(float32)
  let nVHeads = if hp.ssmDtRank > 0: hp.ssmDtRank else: hp.ssmGroupCount
  let recBytes = nVHeads * hp.ssmStateSize * hp.ssmStateSize * sizeof(float32)
  let pleHist = max((hp.pleConvKernel - 1) * hp.pleNgramSize, 1)
  let pleConvBytes = pleHist * max(hp.hcMult * hp.nEmb, 1) * sizeof(float32)

  engine.kv = GpuKvCache(
    curLen: 0,
    maxLen: maxContextLen,
    nHeadKv: hp.nHeadKv,
    headDim: hp.headDim,
    attnLayerMap: newSeq[int](totalAttnMapLen),
    nSlots: slots,
    slotCurLen: newSeq[int](slots),
    kvSlotBytes: kvBytes,
    kvQuantQ8: kvQuantQ8,
    hostKv: hostKv,
    kvScaleOffBytes: kvScaleOffBytes,
    idxKSlotBytes: idxKBytes,
  )
  engine.ssm = GpuSsmState(
    ssmLayerMap: newSeq[int](hp.nLayer),
    pleLayerMap: newSeq[int](hp.nLayer),
    nSlots: slots,
    convSlotBytes: convBytes,
    recSlotBytes: recBytes,
    pleConvSlotBytes: pleConvBytes,
    recSlotParity: newSeq[int8](slots),
    recSlotPendingReplay: newSeq[int32](slots),
  )

  for layer in 0 ..< hp.nLayer:
    engine.kv.attnLayerMap[layer] = -1
    engine.ssm.ssmLayerMap[layer] = -1
    engine.ssm.pleLayerMap[layer] = -1
    let kind = engine.weights.layers[layer].kind
    case kind
    of alkLlama, alkQwen35DenseAttn, alkQwen35MoeAttn, alkQwen4Attn:
      engine.kv.attnLayerMap[layer] = engine.kv.k.len
      engine.kv.k.add(allocKvBuf(slots * kvBytes, hostKv))
      engine.kv.v.add(allocKvBuf(slots * kvBytes, hostKv))
      if kind == alkQwen4Attn and idxKBytes > 0:
        engine.kv.idxK.add(allocKvBuf(slots * idxKBytes, hostKv))
        let cr = engine.weights.layers[layer].compressRatio
        let maxPools = if cr > 0: maxContextLen div cr else: 0
        let poolSlotBytes = maxPools * hp.indexerHeadSize * sizeof(uint16)
        if poolSlotBytes > 0 and hp.indexerHeadSize <= 256:
          engine.kv.idxKPool.add(allocGpuBuf(slots * poolSlotBytes))
          engine.kv.idxKPoolSlotBytes.add(poolSlotBytes)
        else:
          engine.kv.idxKPool.add(GpuBuf())
          engine.kv.idxKPoolSlotBytes.add(0)
      else:
        engine.kv.idxK.add(GpuBuf())
        engine.kv.idxKPool.add(GpuBuf())
        engine.kv.idxKPoolSlotBytes.add(0)
    of alkQwen35DenseSsm, alkQwen35MoeSsm, alkQwen4Ssm:
      engine.ssm.ssmLayerMap[layer] = engine.ssm.convState.len
      engine.ssm.convState.add(allocGpuBuf(slots * convBytes))
      engine.ssm.recState.add(allocGpuBuf(slots * recBytes))
    if engine.weights.layers[layer].hasPle:
      engine.ssm.pleLayerMap[layer] = engine.ssm.pleConvState.len
      engine.ssm.pleConvState.add(allocGpuBuf(slots * pleConvBytes))

  if engine.weights.mtp.present:
    engine.kv.attnLayerMap[hp.nLayer] = engine.kv.k.len
    engine.kv.k.add(allocKvBuf(slots * kvBytes, hostKv))
    engine.kv.v.add(allocKvBuf(slots * kvBytes, hostKv))
    if idxKBytes > 0:
      engine.kv.idxK.add(allocKvBuf(slots * idxKBytes, hostKv))
      let cr = engine.weights.mtp.layer.compressRatio
      let maxPools = if cr > 0: maxContextLen div cr else: 0
      let poolSlotBytes = maxPools * hp.indexerHeadSize * sizeof(uint16)
      if poolSlotBytes > 0 and hp.indexerHeadSize <= 256:
        engine.kv.idxKPool.add(allocGpuBuf(slots * poolSlotBytes))
        engine.kv.idxKPoolSlotBytes.add(poolSlotBytes)
      else:
        engine.kv.idxKPool.add(GpuBuf())
        engine.kv.idxKPoolSlotBytes.add(0)
    else:
      engine.kv.idxK.add(GpuBuf())
      engine.kv.idxKPool.add(GpuBuf())
      engine.kv.idxKPoolSlotBytes.add(0)

  if hostKv and engine.kv.k.len > 0:
    engine.kv.stageK = allocGpuBuf(kvBytes)
    engine.kv.stageV = allocGpuBuf(kvBytes)

const
  DeltaNetMaxLazyReplay = 8

proc useDeltaNetSnap0Replay(hp: HParams): bool =
  ## Return true when 128x128 DeltaNet MTP rollback uses 1x snap0 + in-register replay instead of K full snapshots.
  when HippoWarpSize >= 32:
    hp.ssmStateSize == 128 and hp.ssmGroupCount > 0
  else:
    discard hp
    false

proc ensureMtpSnapshots(engine: var HippoEngine, hp: HParams, maxDrafts: int) =
  ## Lazily allocate per-slot, per-step SSM/conv/PLE rollback snapshot buffers for up to maxDrafts draft tokens.
  let slots = max(engine.nSlots, 1)
  if maxDrafts <= 0 or (engine.ssm.snapMaxSteps >= maxDrafts and engine.ssm.snapMaxSlots >= slots):
    return
  let convDim = if hp.ssmInnerSize > 0:
    hp.ssmInnerSize + 2 * hp.ssmGroupCount * hp.ssmStateSize
  else: 0
  let convBytes = max(hp.ssmConvKernel - 1, 1) * convDim * sizeof(float32)
  let nVHeads = if hp.ssmDtRank > 0: hp.ssmDtRank else: hp.ssmGroupCount
  let recBytes = nVHeads * hp.ssmStateSize * hp.ssmStateSize * sizeof(float32)
  let pleHist = max((hp.pleConvKernel - 1) * hp.pleNgramSize, 1)
  let pleConvBytes = pleHist * max(hp.hcMult * hp.nEmb, 1) * sizeof(float32)
  let useReplay = useDeltaNetSnap0Replay(hp)
  let replayCap = max(maxDrafts, 1) + (if useReplay: DeltaNetMaxLazyReplay else: 0)
  let replayStepBytes = deltaNetReplayStepElems(hp.ssmGroupCount, nVHeads) * sizeof(float32)

  engine.ssm.convSnap.setLen(engine.ssm.convState.len)
  engine.ssm.recSnap.setLen(engine.ssm.recState.len)
  engine.ssm.recReplay.setLen(engine.ssm.recState.len)
  for i in 0 ..< engine.ssm.convState.len:
    ensureGpuBuf(engine.ssm.convSnap[i], slots * maxDrafts * convBytes)
    if useReplay:
      ensureGpuBuf(engine.ssm.recSnap[i], slots * recBytes)
      ensureGpuBuf(engine.ssm.recReplay[i], slots * replayCap * replayStepBytes)
    else:
      ensureGpuBuf(engine.ssm.recSnap[i], slots * maxDrafts * recBytes)
  engine.ssm.pleConvSnap.setLen(engine.ssm.pleConvState.len)
  for i in 0 ..< engine.ssm.pleConvState.len:
    ensureGpuBuf(engine.ssm.pleConvSnap[i], slots * maxDrafts * pleConvBytes)
  if engine.ssm.convState.len > 0:
    var dstPtrs = newSeq[uint64](engine.ssm.convState.len)
    var srcPtrs = newSeq[uint64](engine.ssm.convState.len)
    for i in 0 ..< engine.ssm.convState.len:
      dstPtrs[i] = cast[uint64](engine.ssm.convState[i].devPtr)
      srcPtrs[i] = cast[uint64](engine.ssm.convSnap[i].devPtr)
    ensureGpuBuf(engine.ssm.convDstPtrTable, dstPtrs.len * sizeof(uint64))
    ensureGpuBuf(engine.ssm.convSrcPtrTable, srcPtrs.len * sizeof(uint64))
    hippoMemcpyAsync(engine.ssm.convDstPtrTable.devPtr, addr dstPtrs[0],
                     dstPtrs.len * sizeof(uint64), HippoMemcpyHostToDevice, engine.ws.stream)
    hippoMemcpyAsync(engine.ssm.convSrcPtrTable.devPtr, addr srcPtrs[0],
                     srcPtrs.len * sizeof(uint64), HippoMemcpyHostToDevice, engine.ws.stream)
  if engine.ssm.pleConvState.len > 0:
    var dstPtrs = newSeq[uint64](engine.ssm.pleConvState.len)
    var srcPtrs = newSeq[uint64](engine.ssm.pleConvState.len)
    for i in 0 ..< engine.ssm.pleConvState.len:
      dstPtrs[i] = cast[uint64](engine.ssm.pleConvState[i].devPtr)
      srcPtrs[i] = cast[uint64](engine.ssm.pleConvSnap[i].devPtr)
    ensureGpuBuf(engine.ssm.pleDstPtrTable, dstPtrs.len * sizeof(uint64))
    ensureGpuBuf(engine.ssm.pleSrcPtrTable, srcPtrs.len * sizeof(uint64))
    hippoMemcpyAsync(engine.ssm.pleDstPtrTable.devPtr, addr dstPtrs[0],
                     dstPtrs.len * sizeof(uint64), HippoMemcpyHostToDevice, engine.ws.stream)
    hippoMemcpyAsync(engine.ssm.pleSrcPtrTable.devPtr, addr srcPtrs[0],
                     srcPtrs.len * sizeof(uint64), HippoMemcpyHostToDevice, engine.ws.stream)
  if engine.ssm.convState.len > 0 or engine.ssm.pleConvState.len > 0:
    hippoStreamSynchronize(engine.ws.stream)
  engine.ssm.snapMaxSteps = maxDrafts
  engine.ssm.snapMaxSlots = slots
  engine.ssm.snapReplayCap = replayCap
  when UseGpuGraph:
    for p in 0 .. 1:
      for l in 0 .. MaxMtpVerifyGraphLen:
        if engine.mtpVerifyGraphReady[p][l]:
          hippoGraphExecDestroy(engine.mtpVerifyGraphExec[p][l])
          engine.mtpVerifyGraphReady[p][l] = false
        if engine.sparseMtpVerifyGraphReady[p][l]:
          hippoGraphExecDestroy(engine.sparseMtpVerifyGraphExec[p][l])
          engine.sparseMtpVerifyGraphReady[p][l] = false
    for b in 1 .. GpuMaxBatchSlots:
      if engine.batchDecodeGraphReady[b]:
        hippoGraphExecDestroy(engine.batchDecodeGraphExec[b])
        engine.batchDecodeGraphReady[b] = false
      if engine.sparseBatchDecodeGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchDecodeGraphExec[b])
        engine.sparseBatchDecodeGraphReady[b] = false
      if engine.batchDecodeGreedyGraphReady[b]:
        hippoGraphExecDestroy(engine.batchDecodeGreedyGraphExec[b])
        engine.batchDecodeGreedyGraphReady[b] = false
      if engine.sparseBatchDecodeGreedyGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchDecodeGreedyGraphExec[b])
        engine.sparseBatchDecodeGreedyGraphReady[b] = false
      for l in 0 .. MaxMtpVerifyGraphLen:
        if engine.batchMtpVerifyGraphReady[b][l]:
          hippoGraphExecDestroy(engine.batchMtpVerifyGraphExec[b][l])
          engine.batchMtpVerifyGraphReady[b][l] = false
        if engine.sparseBatchMtpVerifyGraphReady[b][l]:
          hippoGraphExecDestroy(engine.sparseBatchMtpVerifyGraphExec[b][l])
          engine.sparseBatchMtpVerifyGraphReady[b][l] = false

proc ensureDraftLmHead(engine: var HippoEngine, hp: HParams) =
  ## Lazily quantize outputWeight (or lossless BPE shortlist subset) on GPU into a compact Q2/Q3/Q4 draft LM head.
  if engine.weights.draftOutputChecked or not engine.weights.mtp.present:
    return
  engine.weights.draftOutputChecked = true
  var bits = DraftLmHeadDefaultBits
  let envBits = getEnv("HIPPO_LEAP_DRAFT_LM_HEAD_BITS", "").strip()
  if envBits.len > 0:
    if envBits == "0":
      return
    elif envBits == "2":
      bits = 2
    elif envBits == "3":
      bits = 3
    elif envBits == "4":
      bits = 4
    else:
      return
  let outMat = engine.weights.outputWeight
  if outMat.nRows < DraftLmHeadMinVocab or not canBuildDraftLmHead(outMat, bits):
    return
  var draftVocab = outMat.nRows
  var baseCount = outMat.nRows
  var tailStart = outMat.nRows
  if hp.arch == "qwen4exp" and outMat.nRows == Qwen4FullVocabSize:
    let envVocab = getEnv("HIPPO_LEAP_DRAFT_VOCAB", "").strip().toLowerAscii()
    var wantBase = Qwen4DraftShortlistDefaultBase
    if envVocab.len > 0:
      if envVocab in ["0", "full", "all", "off", "false", "no"]:
        wantBase = outMat.nRows
      else:
        try:
          wantBase = parseInt(envVocab)
        except ValueError:
          wantBase = Qwen4DraftShortlistDefaultBase
    if wantBase > 0 and wantBase < Qwen4CtrlTailStart:
      baseCount = max(wantBase, 1024)
      tailStart = Qwen4CtrlTailStart
      draftVocab = baseCount + (outMat.nRows - tailStart)
  let needBytes = draftLmHeadBytes(draftVocab, outMat.nCols, bits)
  if needBytes >= outMat.buf.sizeBytes.int64:
    return
  let nBlocks = (draftVocab + DraftArgmaxRowsPerBlock - 1) div DraftArgmaxRowsPerBlock
  let partStride = ((nBlocks * sizeof(float32) + 255) div 256) * 256
  let scratchNeed = 2 * partStride + nBlocks * sizeof(cint)
  if engine.ws.act0.sizeBytes < scratchNeed:
    return
  when HippoRuntime in ["HIP", "CUDA"]:
    var prop: HippoDeviceProp
    let dev = hippoGetDevice()
    hippoGetDeviceProperties(prop, dev)
    if prop.integrated == 0:
      var freeB, totalB: csize_t
      if (not gpuMemGetInfo(freeB, totalB)) or
         int64(freeB) < needBytes + DraftLmHeadDiscreteHeadroomBytes:
        return
  engine.weights.draftOutputBuf = allocGpuBuf(int(needBytes))
  engine.weights.draftOutputBits = bits
  engine.weights.draftVocab = draftVocab
  engine.weights.draftBaseCount = baseCount
  engine.weights.draftTailStart = tailStart
  gpuQuantizeDraftLmHead(engine.weights.draftOutputBuf.devPtr, outMat, bits, engine.ws.stream,
                         draftRows = draftVocab, baseCount = baseCount, tailStart = tailStart)
  hippoStreamSynchronize(engine.ws.stream)

proc useDraftLogitsForMtp(engine: HippoEngine, seqLen: int): bool =
  ## Return true when stochastic MTP drafting uses the compact quantized draft LM head for logits.
  let stochQ4Env = getEnv("HIPPO_LEAP_STOCHASTIC_DRAFT_Q4", "").strip().toLowerAscii()
  let stochQ3Env = getEnv("HIPPO_LEAP_STOCHASTIC_DRAFT_Q3", "").strip().toLowerAscii()
  let allowDraftLogits =
    if engine.weights.draftOutputBits >= 4:
      stochQ4Env notin ["0", "false", "off", "no"]
    else:
      stochQ3Env in ["1", "true", "on", "yes"]
  let dVocab = if engine.weights.draftVocab > 0: engine.weights.draftVocab else: engine.weights.outputWeight.nRows
  allowDraftLogits and canDraftLmHeadLogits() and
    engine.weights.draftOutputBuf.devPtr != nil and
    engine.ws.scratch0.sizeBytes >= draftLmHeadBatchScratchBytes(dVocab, seqLen)

proc draftLogitRange(engine: HippoEngine, hp: HParams, seqLen: int): tuple[nRows, baseCount, tailStart: int] =
  ## Return (nRows, baseCount, tailStart) for logits written to act0 during stochastic MTP drafting.
  if useDraftLogitsForMtp(engine, seqLen) and engine.weights.draftVocab > 0:
    return (engine.weights.draftVocab, engine.weights.draftBaseCount, engine.weights.draftTailStart)
  (hp.nVocab, hp.nVocab, hp.nVocab)

proc recSlotCurPtr(engine: HippoEngine, ssmSlot, slot: int): pointer =
  ## Return device pointer for slot's currently committed DeltaNet recurrence state buffer.
  let useAlt = slot < engine.ssm.recSlotParity.len and engine.ssm.recSlotParity[slot] != 0'i8 and
               ssmSlot < engine.ssm.recSnap.len and engine.ssm.recSnap[ssmSlot].devPtr != nil
  if useAlt:
    slotDevPtr(engine.ssm.recSnap[ssmSlot], slot, engine.ssm.recSlotBytes)
  else:
    slotDevPtr(engine.ssm.recState[ssmSlot], slot, engine.ssm.recSlotBytes)

proc recSlotAltPtr(engine: HippoEngine, ssmSlot, slot: int): pointer =
  ## Return device pointer for slot's alternate ping-pong DeltaNet recurrence state buffer.
  let useAlt = slot < engine.ssm.recSlotParity.len and engine.ssm.recSlotParity[slot] != 0'i8
  if useAlt:
    slotDevPtr(engine.ssm.recState[ssmSlot], slot, engine.ssm.recSlotBytes)
  else:
    slotDevPtr(engine.ssm.recSnap[ssmSlot], slot, engine.ssm.recSlotBytes)

proc invalidateSlot0DecodeGraphs(engine: var HippoEngine) =
  ## Invalidate single-token slot-0 decode graphs when slot 0's DeltaNet buffer parity changes.
  when UseGpuGraph:
    if engine.decodeGraphReady:
      hippoGraphExecDestroy(engine.decodeGraphExec)
      engine.decodeGraphReady = false
    if engine.sparseDecodeGraphReady:
      hippoGraphExecDestroy(engine.sparseDecodeGraphExec)
      engine.sparseDecodeGraphReady = false

proc commitSsmState(engine: var HippoEngine, hp: HParams, slot = 0) =
  ## Commit deferred-commit ping-pong DeltaNet state for `slot` in 0 ms when all MTP drafts are accepted.
  if useDeltaNetSnap0Replay(hp) and engine.ssm.recState.len > 0 and
     engine.ssm.recSnap.len == engine.ssm.recState.len and
     slot >= 0 and slot < engine.ssm.recSlotParity.len:
    engine.ssm.recSlotParity[slot] = 1'i8 - engine.ssm.recSlotParity[slot]
    if slot < engine.ssm.recSlotPendingReplay.len:
      engine.ssm.recSlotPendingReplay[slot] = 0'i32
    if slot == 0:
      invalidateSlot0DecodeGraphs(engine)

proc flushPendingDeltaNetReplay(engine: var HippoEngine, hp: HParams, slot = 0) =
  ## Materialize any deferred lazy DeltaNet replay steps for `slot` into its committed recurrence buffer.
  if slot < 0 or slot >= engine.ssm.recSlotPendingReplay.len:
    return
  let nPending = int(engine.ssm.recSlotPendingReplay[slot])
  if nPending <= 0:
    return
  if not useDeltaNetSnap0Replay(hp) or engine.ssm.recReplay.len == 0:
    engine.ssm.recSlotPendingReplay[slot] = 0'i32
    return
  let stream = engine.ws.stream
  let nVHeads = if hp.ssmDtRank > 0: hp.ssmDtRank else: hp.ssmGroupCount
  let replayCap = max(engine.ssm.snapReplayCap, max(engine.ssm.snapMaxSteps, 1))
  let replaySlotBytes = replayCap * deltaNetReplayStepElems(hp.ssmGroupCount, nVHeads) * sizeof(float32)
  for i in 0 ..< engine.ssm.recState.len:
    if i < engine.ssm.recReplay.len and engine.ssm.recReplay[i].devPtr != nil:
      let rCur = recSlotCurPtr(engine, i, slot)
      let rRep = cast[pointer](cast[uint](engine.ssm.recReplay[i].devPtr) + uint(slot * replaySlotBytes))
      gpuDeltaNetReplayFromSnap0(rCur, rCur, rRep, hp.ssmGroupCount, nVHeads, nPending, stream)
  engine.ssm.recSlotPendingReplay[slot] = 0'i32

proc rollbackSsmState(engine: var HippoEngine, hp: HParams, snapIdx: int, slot = 0) =
  ## Restore DeltaNet, Conv1D, and PLE conv states for `slot` from snapshot `snapIdx` on MTP rejection.
  let stream = engine.ws.stream
  let convDim = if hp.ssmInnerSize > 0:
    hp.ssmInnerSize + 2 * hp.ssmGroupCount * hp.ssmStateSize
  else: 0
  let convBytes = max(hp.ssmConvKernel - 1, 1) * convDim * sizeof(float32)
  let nVHeads = if hp.ssmDtRank > 0: hp.ssmDtRank else: hp.ssmGroupCount
  let recBytes = nVHeads * hp.ssmStateSize * hp.ssmStateSize * sizeof(float32)
  let pleHist = max((hp.pleConvKernel - 1) * hp.pleNgramSize, 1)
  let pleConvBytes = pleHist * max(hp.hcMult * hp.nEmb, 1) * sizeof(float32)
  let useReplay = useDeltaNetSnap0Replay(hp)
  let maxSteps = max(engine.ssm.snapMaxSteps, 1)
  let replayCap = max(engine.ssm.snapReplayCap, maxSteps)
  let replaySlotBytes = replayCap * deltaNetReplayStepElems(hp.ssmGroupCount, nVHeads) * sizeof(float32)
  let prevPending = if slot >= 0 and slot < engine.ssm.recSlotPendingReplay.len:
    int(engine.ssm.recSlotPendingReplay[slot]) else: 0

  for i in 0 ..< engine.ssm.convState.len:
    let cDst = slotDevPtr(engine.ssm.convState[i], slot, convBytes)
    let cSrc = cast[pointer](cast[uint](engine.ssm.convSnap[i].devPtr) +
                             uint((slot * maxSteps + snapIdx) * convBytes))
    hippoMemcpyAsync(cDst, cSrc, convBytes, HippoMemcpyDeviceToDevice, stream)
    if useReplay and i < engine.ssm.recReplay.len and engine.ssm.recReplay[i].devPtr != nil:
      let rCur = recSlotCurPtr(engine, i, slot)
      let rRep = cast[pointer](cast[uint](engine.ssm.recReplay[i].devPtr) + uint(slot * replaySlotBytes))
      gpuDeltaNetReplayFromSnap0(rCur, rCur, rRep, hp.ssmGroupCount, nVHeads,
                                 prevPending + snapIdx + 1, stream)
    else:
      let rDst = slotDevPtr(engine.ssm.recState[i], slot, recBytes)
      let rSrc = cast[pointer](cast[uint](engine.ssm.recSnap[i].devPtr) +
                               uint((slot * maxSteps + snapIdx) * recBytes))
      hippoMemcpyAsync(rDst, rSrc, recBytes, HippoMemcpyDeviceToDevice, stream)
  if slot >= 0 and slot < engine.ssm.recSlotPendingReplay.len:
    engine.ssm.recSlotPendingReplay[slot] = 0'i32
  for i in 0 ..< engine.ssm.pleConvState.len:
    let pDst = slotDevPtr(engine.ssm.pleConvState[i], slot, pleConvBytes)
    let pSrc = cast[pointer](cast[uint](engine.ssm.pleConvSnap[i].devPtr) +
                             uint((slot * maxSteps + snapIdx) * pleConvBytes))
    hippoMemcpyAsync(pDst, pSrc, pleConvBytes, HippoMemcpyDeviceToDevice, stream)

proc rollbackSsmStateBatchLazy(engine: var HippoEngine, hp: HParams,
                               rejSlots, rejSnaps: openArray[cint],
                               verifyLen = 0) =
  ## Roll back Conv1D/PLE via 1-launch batched kernels and defer DeltaNet replay in registers (0 ms S traffic!) up to DeltaNetMaxLazyReplay.
  let nRej = rejSlots.len
  if nRej == 0:
    return
  let useReplay = useDeltaNetSnap0Replay(hp) and engine.ssm.recReplay.len == engine.ssm.recState.len
  if not useReplay:
    for j in 0 ..< nRej:
      rollbackSsmState(engine, hp, int(rejSnaps[j]), slot = int(rejSlots[j]))
    return
  let stream = engine.ws.stream
  let maxSteps = max(engine.ssm.snapMaxSteps, 1)
  let convBytes = engine.ssm.convSlotBytes
  let pleConvBytes = engine.ssm.pleConvSlotBytes
  if engine.ssm.convState.len > 0 or engine.ssm.pleConvState.len > 0:
    if engine.ws.catchupHostPinned.hostPtr == nil or engine.ws.catchupHostPinned.sizeBytes < CatchupHostPinnedBytes:
      engine.ws.catchupHostPinned = allocPinnedHostBuf(CatchupHostPinnedBytes, mapped = false)
    let pinBase = cast[uint](engine.ws.catchupHostPinned.hostPtr)
    let rejSlotsPin = cast[ptr UncheckedArray[cint]](pinBase)
    let rejSnapsPin = cast[ptr UncheckedArray[cint]](pinBase + 32'u)
    if nRej <= GpuMaxBatchSlots:
      for j in 0 ..< nRej:
        rejSlotsPin[j] = rejSlots[j]
        rejSnapsPin[j] = rejSnaps[j]
      hippoMemcpyAsync(engine.ws.rollbackSlotIdsBuf.devPtr, rejSlotsPin,
                       nRej * sizeof(cint), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.rollbackSnapIdxBuf.devPtr, rejSnapsPin,
                       nRej * sizeof(cint), HippoMemcpyHostToDevice, stream)
    else:
      hippoMemcpyAsync(engine.ws.rollbackSlotIdsBuf.devPtr, unsafeAddr rejSlots[0],
                       nRej * sizeof(cint), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.rollbackSnapIdxBuf.devPtr, unsafeAddr rejSnaps[0],
                       nRej * sizeof(cint), HippoMemcpyHostToDevice, stream)
  if engine.ssm.convState.len > 0:
    if hp.ssmConvKernel == 4 and verifyLen >= 2 and verifyLen <= 4 and
       (convBytes mod 48) == 0 and engine.ssm.convDstPtrTable.devPtr != nil:
      gpuRestoreConv4WindowBatched(engine.ssm.convDstPtrTable.devPtr, engine.ssm.convSrcPtrTable.devPtr,
                                   engine.ws.rollbackSlotIdsBuf.devPtr, engine.ws.rollbackSnapIdxBuf.devPtr,
                                   engine.ssm.convState.len, nRej, convBytes div 3, maxSteps, verifyLen, stream)
    elif (convBytes and 15) == 0 and engine.ssm.convDstPtrTable.devPtr != nil:
      gpuRestoreSlotSnapsBatched(engine.ssm.convDstPtrTable.devPtr, engine.ssm.convSrcPtrTable.devPtr,
                                 engine.ws.rollbackSlotIdsBuf.devPtr, engine.ws.rollbackSnapIdxBuf.devPtr,
                                 engine.ssm.convState.len, nRej, convBytes, maxSteps, stream)
    else:
      for j in 0 ..< nRej:
        let sl = int(rejSlots[j]); let sn = int(rejSnaps[j])
        for i in 0 ..< engine.ssm.convState.len:
          let cDst = slotDevPtr(engine.ssm.convState[i], sl, convBytes)
          let cSrc = cast[pointer](cast[uint](engine.ssm.convSnap[i].devPtr) +
                                   uint((sl * maxSteps + sn) * convBytes))
          hippoMemcpyAsync(cDst, cSrc, convBytes, HippoMemcpyDeviceToDevice, stream)
  if engine.ssm.pleConvState.len > 0:
    if (pleConvBytes and 15) == 0 and engine.ssm.pleDstPtrTable.devPtr != nil:
      gpuRestoreSlotSnapsBatched(engine.ssm.pleDstPtrTable.devPtr, engine.ssm.pleSrcPtrTable.devPtr,
                                 engine.ws.rollbackSlotIdsBuf.devPtr, engine.ws.rollbackSnapIdxBuf.devPtr,
                                 engine.ssm.pleConvState.len, nRej, pleConvBytes, maxSteps, stream)
    else:
      for j in 0 ..< nRej:
        let sl = int(rejSlots[j]); let sn = int(rejSnaps[j])
        for i in 0 ..< engine.ssm.pleConvState.len:
          let pDst = slotDevPtr(engine.ssm.pleConvState[i], sl, pleConvBytes)
          let pSrc = cast[pointer](cast[uint](engine.ssm.pleConvSnap[i].devPtr) +
                                   uint((sl * maxSteps + sn) * pleConvBytes))
          hippoMemcpyAsync(pDst, pSrc, pleConvBytes, HippoMemcpyDeviceToDevice, stream)
  for j in 0 ..< nRej:
    let sl = int(rejSlots[j])
    let sn = int(rejSnaps[j])
    if sl >= 0 and sl < engine.ssm.recSlotPendingReplay.len:
      let newPending = int(engine.ssm.recSlotPendingReplay[sl]) + sn + 1
      engine.ssm.recSlotPendingReplay[sl] = int32(newPending)
      if newPending > DeltaNetMaxLazyReplay:
        flushPendingDeltaNetReplay(engine, hp, slot = sl)

proc hasMtp*(engine: HippoEngine): bool =
  ## Return true when Qwen4 MTP weights were loaded for this engine.
  engine.weights.mtp.present

proc resetSlot*(engine: var HippoEngine, slot: int) =
  ## Reset sequence position, PLE token history, and recurrent SSM/conv/PLE states for one slot.
  if slot < 0 or slot >= engine.nSlots:
    raise newException(ValueError, "invalid slot index: " & $slot)
  engine.kv.slotCurLen[slot] = 0
  engine.slotPrevTokens[slot].setLen(0)
  engine.slotCachedTokens[slot].setLen(0)
  if slot < engine.slotMtpValidLen.len:
    engine.slotMtpValidLen[slot] = 0
  if slot < engine.slotRopePosOffset.len:
    engine.slotRopePosOffset[slot] = 0
  if slot < engine.slotMropeT.len:
    engine.slotMropeT[slot].setLen(0)
    engine.slotMropeH[slot].setLen(0)
    engine.slotMropeW[slot].setLen(0)
  if slot == 0:
    engine.kv.curLen = 0
    engine.prevTokens.setLen(0)
    engine.cachedTokens.setLen(0)
    engine.mtpValidLen = 0
    engine.lastPrefixReused = 0
    engine.lastPrefillStartPos = 0
  if slot < engine.ssm.recSlotParity.len and engine.ssm.recSlotParity[slot] != 0'i8:
    engine.ssm.recSlotParity[slot] = 0'i8
    if slot == 0:
      invalidateSlot0DecodeGraphs(engine)
  if slot < engine.ssm.recSlotPendingReplay.len:
    engine.ssm.recSlotPendingReplay[slot] = 0'i32
  if slot < engine.slotSeenKnownCount.len:
    engine.slotSeenKnownCount[slot] = -1
    engine.slotSeenTrackerPtr[slot] = nil
  let stream = engine.ws.stream
  for i in 0 ..< engine.ssm.convState.len:
    hippoMemsetAsync(slotDevPtr(engine.ssm.convState[i], slot, engine.ssm.convSlotBytes),
                     0, engine.ssm.convSlotBytes, stream)
    hippoMemsetAsync(slotDevPtr(engine.ssm.recState[i], slot, engine.ssm.recSlotBytes),
                     0, engine.ssm.recSlotBytes, stream)
  for i in 0 ..< engine.ssm.pleConvState.len:
    hippoMemsetAsync(slotDevPtr(engine.ssm.pleConvState[i], slot, engine.ssm.pleConvSlotBytes),
                     0, engine.ssm.pleConvSlotBytes, stream)

proc resetCaches*(engine: var HippoEngine) =
  ## Reset sequence position, token history, and recurrent SSM/conv/PLE states for all slots.
  engine.kv.curLen = 0
  engine.prevTokens.setLen(0)
  engine.cachedTokens.setLen(0)
  engine.mtpValidLen = 0
  engine.lastPrefixReused = 0
  engine.lastPrefillStartPos = 0
  for s in 0 ..< engine.kv.slotCurLen.len:
    engine.kv.slotCurLen[s] = 0
  for s in 0 ..< engine.slotPrevTokens.len:
    engine.slotPrevTokens[s].setLen(0)
  for s in 0 ..< engine.slotCachedTokens.len:
    engine.slotCachedTokens[s].setLen(0)
  for s in 0 ..< engine.slotMtpValidLen.len:
    engine.slotMtpValidLen[s] = 0
  for s in 0 ..< engine.slotRopePosOffset.len:
    engine.slotRopePosOffset[s] = 0
  for s in 0 ..< engine.slotMropeT.len:
    engine.slotMropeT[s].setLen(0)
    engine.slotMropeH[s].setLen(0)
    engine.slotMropeW[s].setLen(0)
  engine.activeChunkHasVision = false
  engine.activeChunkHasMrope = false
  if engine.ssm.recSlotParity.len > 0 and engine.ssm.recSlotParity[0] != 0'i8:
    invalidateSlot0DecodeGraphs(engine)
  for s in 0 ..< engine.ssm.recSlotParity.len:
    engine.ssm.recSlotParity[s] = 0'i8
  for s in 0 ..< engine.ssm.recSlotPendingReplay.len:
    engine.ssm.recSlotPendingReplay[s] = 0'i32
  for s in 0 ..< engine.slotSeenKnownCount.len:
    engine.slotSeenKnownCount[s] = -1
    engine.slotSeenTrackerPtr[s] = nil
  engine.ssm.batchHasPendingReplay = false
  for i in 0 ..< engine.ssm.convState.len:
    zeroGpuBuf(engine.ssm.convState[i], engine.ws.stream)
    zeroGpuBuf(engine.ssm.recState[i], engine.ws.stream)
  for i in 0 ..< engine.ssm.pleConvState.len:
    zeroGpuBuf(engine.ssm.pleConvState[i], engine.ws.stream)

const
  PrefixSlabSlackBytes = 32 * 1024 * 1024
  PrefixTipMinHeadroomBytes = 16 * 1024 * 1024

proc clearPrefixCache*(engine: var HippoEngine) =
  ## Clear all saved host-RAM prefix checkpoints, recycled slabs, and reset live GPU sequence caches.
  engine.prefixCheckpoints.setLen(0)
  engine.prefixFreeSlabs.setLen(0)
  engine.prefixCacheBytes = 0'i64
  engine.prefixFreeSlabBytes = 0'i64
  engine.resetCaches()

proc currentLoraKey(engine: HippoEngine): string =
  ## Build a cache-invalidation key identifying the currently active LoRA adapter and scale.
  if not engine.lora.active:
    return ""
  engine.lora.path & ":" & $engine.lora.userScale

proc matchPrefixLen(a, b: openArray[int32], maxMatch: int): int =
  ## Return longest common prefix length between a and b, clamped to maxMatch.
  let limit = min(min(a.len, b.len), maxMatch)
  while result < limit and a[result] == b[result]:
    inc result

proc alignUp64(n: int): int {.inline.} =
  ## Round a byte size up to the next 64-byte boundary for aligned DMA slices.
  (n + 63) and (not 63)

proc slabPtr(slab: PinnedHostBuf, off: int): pointer {.inline.} =
  ## Return a host pointer at byte offset `off` inside a contiguous pinned checkpoint slab.
  cast[pointer](cast[uint](slab.hostPtr) + uint(off))

proc slotHostPtr(buf: GpuBuf, slot, slotBytes: int): pointer {.inline.} =
  ## Return host pointer for sequence slot `slot` inside a mapped host-memory KV buffer.
  if buf.hostPtr == nil or slot <= 0 or slotBytes <= 0:
    return buf.hostPtr
  cast[pointer](cast[uint](buf.hostPtr) + uint(slot * slotBytes))

proc layerCompressRatioForAttnSlot(engine: HippoEngine, hp: HParams, attnSlot, mtpSlot: int): int =
  ## Return the QSA pooling compressRatio for attention cache slot `attnSlot`.
  if attnSlot == mtpSlot:
    return engine.weights.mtp.layer.compressRatio
  for l in 0 ..< hp.nLayer:
    if engine.kv.attnLayerMap[l] == attnSlot:
      return engine.weights.layers[l].compressRatio
  0

proc copyBufToSlab(slab: PinnedHostBuf, slabOff: int,
                   srcBuf: GpuBuf, slot, slotBytes, extraOffBytes, nBytes: int,
                   stream: HippoStream) {.inline.} =
  ## Copy `nBytes` from a GPU or host-mapped KV/state buffer into a pinned checkpoint slab via SDMA/copyMem.
  if nBytes <= 0:
    return
  if srcBuf.hostPtr != nil:
    let srcH = cast[pointer](cast[uint](slotHostPtr(srcBuf, slot, slotBytes)) + uint(extraOffBytes))
    copyMem(slabPtr(slab, slabOff), srcH, nBytes)
  else:
    let srcD = cast[pointer](cast[uint](slotDevPtr(srcBuf, slot, slotBytes)) + uint(extraOffBytes))
    hippoMemcpyAsync(slabPtr(slab, slabOff), srcD, nBytes, HippoMemcpyDeviceToHost, stream)

proc copySlabToBuf(dstBuf: GpuBuf, slot, slotBytes, extraOffBytes: int,
                   slab: PinnedHostBuf, slabOff, nBytes: int,
                   stream: HippoStream) {.inline.} =
  ## Copy `nBytes` from a pinned checkpoint slab back into a GPU or host-mapped KV/state buffer via SDMA/copyMem.
  if nBytes <= 0:
    return
  if dstBuf.hostPtr != nil:
    let dstH = cast[pointer](cast[uint](slotHostPtr(dstBuf, slot, slotBytes)) + uint(extraOffBytes))
    copyMem(dstH, slabPtr(slab, slabOff), nBytes)
  else:
    let dstD = cast[pointer](cast[uint](slotDevPtr(dstBuf, slot, slotBytes)) + uint(extraOffBytes))
    hippoMemcpyAsync(dstD, slabPtr(slab, slabOff), nBytes, HippoMemcpyHostToDevice, stream)

proc recyclePrefixSlab(engine: var HippoEngine, slab: PinnedHostBuf) {.inline.} =
  ## Park a discarded pinned slab in the reuse pool instead of calling synchronous hipHostFree.
  if slab.hostPtr != nil and slab.sizeBytes > 0:
    engine.prefixFreeSlabs.add(slab)
    engine.prefixFreeSlabBytes += int64(slab.sizeBytes)

proc popReusablePrefixSlab(engine: var HippoEngine, neededBytes: int): PinnedHostBuf =
  ## Pop the smallest pooled pinned slab that fits `neededBytes` without excessive slack.
  let maxReuseBytes = neededBytes * 2 + PrefixSlabSlackBytes
  var bestIdx = -1
  for i in 0 ..< engine.prefixFreeSlabs.len:
    let sz = engine.prefixFreeSlabs[i].sizeBytes
    if sz >= neededBytes and sz <= maxReuseBytes and
       engine.prefixCacheBytes + int64(sz) <= engine.prefixCacheMaxBytes:
      if bestIdx < 0 or sz < engine.prefixFreeSlabs[bestIdx].sizeBytes:
        bestIdx = i
  if bestIdx >= 0:
    result = engine.prefixFreeSlabs[bestIdx]
    engine.prefixFreeSlabBytes -= int64(result.sizeBytes)
    engine.prefixFreeSlabs.delete(bestIdx)
    inc engine.prefixSlabReuses

proc trimFreePrefixSlabs(engine: var HippoEngine, reserveBytes: int64) =
  ## Release pooled slabs (largest first) until reserveBytes fits within prefixCacheMaxBytes.
  while engine.prefixFreeSlabs.len > 0 and
        engine.prefixCacheBytes + engine.prefixFreeSlabBytes + reserveBytes > engine.prefixCacheMaxBytes:
    var bigIdx = 0
    for i in 1 ..< engine.prefixFreeSlabs.len:
      if engine.prefixFreeSlabs[i].sizeBytes > engine.prefixFreeSlabs[bigIdx].sizeBytes:
        bigIdx = i
    engine.prefixFreeSlabBytes -= int64(engine.prefixFreeSlabs[bigIdx].sizeBytes)
    engine.prefixFreeSlabs.delete(bigIdx)

proc pickPrefixEvictionVictim(engine: HippoEngine, protectedTick: int64,
                              incomingIsSessionTip: bool): int =
  ## Select an eviction victim index in engine.prefixCheckpoints protecting shared prefixes.
  var cands = newSeqOfCap[PrefixEvictionCandidate](engine.prefixCheckpoints.len)
  for i in 0 ..< engine.prefixCheckpoints.len:
    let ck = engine.prefixCheckpoints[i]
    cands.add(PrefixEvictionCandidate(
      idx: i,
      lastUsedTick: ck.lastUsedTick,
      totalBytes: ck.totalBytes,
      isSessionTip: ck.isSessionTip,
      protected: protectedTick >= 0'i64 and ck.lastUsedTick == protectedTick,
    ))
  selectPrefixEvictionVictim(cands, incomingIsSessionTip, engine.prefixCacheMaxBytes)

proc canEvictEnoughPrefixBytes(engine: HippoEngine, protectedTick: int64,
                               incomingIsSessionTip: bool, neededBytes: int64): bool =
  ## Return true when enough evictable checkpoints exist to fit neededBytes without clobbering
  ## protected shared system-prompt checkpoints.
  if engine.prefixCacheBytes + neededBytes <= engine.prefixCacheMaxBytes:
    return true
  var freeableTipBytes: int64 = 0
  var totalSharedBytes: int64 = 0
  var freeableSharedBytes: int64 = 0
  for i in 0 ..< engine.prefixCheckpoints.len:
    let ck = engine.prefixCheckpoints[i]
    let isProt = protectedTick >= 0'i64 and ck.lastUsedTick == protectedTick
    if ck.isSessionTip:
      if not isProt:
        freeableTipBytes += ck.totalBytes
    else:
      totalSharedBytes += ck.totalBytes
      if not isProt:
        freeableSharedBytes += ck.totalBytes
  if engine.prefixCacheBytes - freeableTipBytes + neededBytes <= engine.prefixCacheMaxBytes:
    return true
  if incomingIsSessionTip and totalSharedBytes <= (engine.prefixCacheMaxBytes div 2'i64):
    return false
  let maxSharedEvictable =
    if incomingIsSessionTip:
      min(freeableSharedBytes, max(0'i64, totalSharedBytes - (engine.prefixCacheMaxBytes div 2'i64)))
    else:
      freeableSharedBytes
  engine.prefixCacheBytes - freeableTipBytes - maxSharedEvictable + neededBytes <= engine.prefixCacheMaxBytes

proc savePrefixCheckpoint(engine: var HippoEngine, hp: HParams, slot = 0,
                          protectedTick: int64 = -1'i64,
                          isSessionTip = false) =
  ## Snapshot full slot state (KV, compact QSA idxKPool + tail, SSM, Conv1D, PLE, and optional MTP)
  ## into a reusable mapped pinned host-RAM slab via one coalesced GPU multi-region copy kernel.
  if not engine.prefixCacheEnabled or engine.prefixCacheMaxBytes <= 0'i64:
    return
  let tSave0 = epochTime()
  flushPendingDeltaNetReplay(engine, hp, slot = slot)
  let slotToks = if slot == 0: engine.cachedTokens else: engine.slotCachedTokens[slot]
  let tokCount = slotToks.len
  if tokCount < MinCheckpointTokens:
    return
  let loraKey = if slot < engine.slotCachedLoraKey.len and engine.slotCachedLoraKey[slot].len > 0:
                  engine.slotCachedLoraKey[slot]
                elif slot == 0 and engine.cachedLoraKey.len > 0:
                  engine.cachedLoraKey
                else:
                  currentLoraKey(engine)
  inc engine.prefixTick

  let mtpSlot = if engine.weights.mtp.present: engine.kv.attnLayerMap[hp.nLayer] else: -1
  let slotMtpLen = if slot < engine.slotMtpValidLen.len: engine.slotMtpValidLen[slot] else: 0
  let wantMtp = engine.weights.mtp.present and slotMtpLen >= tokCount
  let hcRowBytes = hp.hcMult * hp.nEmb * sizeof(float32)
  let slotMtpPendingPtr = if engine.ws.mtpPendingH.devPtr != nil:
                            cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(slot * hcRowBytes))
                          else: nil

  var existingIdx = -1
  var bestCoveredLen = 0
  for idx in 0 ..< engine.prefixCheckpoints.len:
    let ck = engine.prefixCheckpoints[idx]
    if ck.loraKey != loraKey:
      continue
    if ck.tokens == slotToks:
      engine.prefixCheckpoints[idx].lastUsedTick = engine.prefixTick
      if not isSessionTip:
        engine.prefixCheckpoints[idx].isSessionTip = false
      if (not wantMtp) or ck.hasMtp:
        return
      existingIdx = idx
      break
    if isSessionTip and ck.tokens.len < tokCount and ck.tokens.len > bestCoveredLen and
       ((not wantMtp) or ck.hasMtp) and
       matchPrefixLen(ck.tokens, slotToks, ck.tokens.len) == ck.tokens.len:
      bestCoveredLen = ck.tokens.len

  # Skip saving a near-duplicate session tip that only advanced < MinCheckpointStepTokens beyond an existing checkpoint.
  if isSessionTip and existingIdx < 0 and bestCoveredLen > 0 and
     tokCount - bestCoveredLen < MinCheckpointStepTokens:
    return

  # Plan exact contiguous pinned-slab layout for this checkpoint.
  let nAttn = engine.kv.k.len
  let kvElems = tokCount * engine.kv.nHeadKv * engine.kv.headDim
  let kvDataBytes = if engine.kv.kvQuantQ8: kvElems else: kvElems * sizeof(uint16)
  let kvScBytes = if engine.kv.kvQuantQ8: (kvElems div 32) * sizeof(uint16) else: 0
  let scOff = engine.kv.kvScaleOffBytes

  var ckpt = PrefixCheckpoint(
    tokens: slotToks,
    loraKey: loraKey,
    hasMtp: wantMtp,
    mtpValidLen: if wantMtp: min(slotMtpLen, tokCount) else: 0,
    kvQuantQ8: engine.kv.kvQuantQ8,
    ropePosOffset: if slot < engine.slotRopePosOffset.len: engine.slotRopePosOffset[slot] else: 0,
    mropeT: if slot < engine.slotMropeT.len: engine.slotMropeT[slot] else: @[],
    mropeH: if slot < engine.slotMropeH.len: engine.slotMropeH[slot] else: @[],
    mropeW: if slot < engine.slotMropeW.len: engine.slotMropeW[slot] else: @[],
    kvK: newSeq[SlabSlice](nAttn),
    kvV: newSeq[SlabSlice](nAttn),
    kvKScale: newSeq[SlabSlice](nAttn),
    kvVScale: newSeq[SlabSlice](nAttn),
    idxKPool: newSeq[SlabSlice](nAttn),
    idxKTail: newSeq[SlabSlice](nAttn),
    idxKTailRow: newSeq[int](nAttn),
    idxKFull: newSeq[SlabSlice](nAttn),
    convState: newSeq[SlabSlice](engine.ssm.convState.len),
    recState: newSeq[SlabSlice](engine.ssm.recState.len),
    pleConvState: newSeq[SlabSlice](engine.ssm.pleConvState.len),
    lastUsedTick: engine.prefixTick,
    isSessionTip: isSessionTip,
  )

  var cursor = 0
  template reserveSlice(nBytes: int): SlabSlice =
    var sl = SlabSlice(off: 0, len: 0)
    if nBytes > 0:
      sl = SlabSlice(off: cursor, len: nBytes)
      cursor = alignUp64(cursor + nBytes)
    sl

  for s in 0 ..< nAttn:
    if s == mtpSlot and not wantMtp:
      continue
    ckpt.kvK[s] = reserveSlice(kvDataBytes)
    ckpt.kvV[s] = reserveSlice(kvDataBytes)
    if kvScBytes > 0:
      ckpt.kvKScale[s] = reserveSlice(kvScBytes)
      ckpt.kvVScale[s] = reserveSlice(kvScBytes)
    if s < engine.kv.idxK.len and engine.kv.idxK[s].devPtr != nil:
      let cr = layerCompressRatioForAttnSlot(engine, hp, s, mtpSlot)
      if s < engine.kv.idxKPool.len and engine.kv.idxKPool[s].devPtr != nil and cr > 0:
        let nPools = tokCount div cr
        let tailStart = nPools * cr
        let tailRows = tokCount - tailStart
        ckpt.idxKTailRow[s] = tailStart
        if nPools > 0:
          ckpt.idxKPool[s] = reserveSlice(nPools * hp.indexerHeadSize * sizeof(uint16))
        if tailRows > 0:
          ckpt.idxKTail[s] = reserveSlice(tailRows * hp.indexerHeadSize * sizeof(float32))
      else:
        ckpt.idxKFull[s] = reserveSlice(tokCount * hp.indexerHeadSize * sizeof(float32))

  let cBytes = engine.ssm.convSlotBytes
  let rBytes = engine.ssm.recSlotBytes
  for i in 0 ..< engine.ssm.convState.len:
    ckpt.convState[i] = reserveSlice(cBytes)
    ckpt.recState[i] = reserveSlice(rBytes)

  let pBytes = engine.ssm.pleConvSlotBytes
  for i in 0 ..< engine.ssm.pleConvState.len:
    ckpt.pleConvState[i] = reserveSlice(pBytes)

  if wantMtp and slotMtpPendingPtr != nil and hcRowBytes > 0:
    ckpt.lastHc = reserveSlice(hcRowBytes)

  let neededBytes = int64(cursor)
  if neededBytes <= 0'i64 or neededBytes > engine.prefixCacheMaxBytes:
    return

  # If upgrading an existing checkpoint with MTP state, recycle its old slab first.
  if existingIdx >= 0:
    if not engine.prefixCheckpoints[existingIdx].isSessionTip:
      ckpt.isSessionTip = false
    engine.prefixCacheBytes -= engine.prefixCheckpoints[existingIdx].totalBytes
    recyclePrefixSlab(engine, engine.prefixCheckpoints[existingIdx].slab)
    engine.prefixCheckpoints.delete(existingIdx)

  # Replace superseded earlier session-tip checkpoints from this same conversation, recycling their slabs
  # so growing conversations reuse the same pinned memory with zero hipHostMalloc/hipHostFree stalls.
  if ckpt.isSessionTip:
    var i = engine.prefixCheckpoints.len - 1
    while i >= 0:
      let old = engine.prefixCheckpoints[i]
      if old.isSessionTip and
         (protectedTick < 0'i64 or old.lastUsedTick != protectedTick) and
         old.loraKey == loraKey and
         old.tokens.len < tokCount and
         ((not old.hasMtp) or wantMtp) and
         matchPrefixLen(old.tokens, slotToks, old.tokens.len) == old.tokens.len:
        engine.prefixCacheBytes -= old.totalBytes
        recyclePrefixSlab(engine, old.slab)
        engine.prefixCheckpoints.delete(i)
        inc engine.prefixCacheReplaced
      dec i

  # First try reusing an already-pinned slab from the pool (0ms allocation cost).
  var chosenSlab = popReusablePrefixSlab(engine, cursor)
  if chosenSlab.hostPtr != nil and engine.prefixCheckpoints.len >= MaxPrefixCheckpoints:
    let victimIdx = pickPrefixEvictionVictim(engine, protectedTick, ckpt.isSessionTip)
    if victimIdx < 0:
      recyclePrefixSlab(engine, chosenSlab)
      return
    engine.prefixCacheBytes -= engine.prefixCheckpoints[victimIdx].totalBytes
    recyclePrefixSlab(engine, engine.prefixCheckpoints[victimIdx].slab)
    engine.prefixCheckpoints.delete(victimIdx)
    inc engine.prefixCacheEvictions

  if chosenSlab.hostPtr == nil:
    if not canEvictEnoughPrefixBytes(engine, protectedTick, ckpt.isSessionTip, neededBytes):
      return
    # Evict unprotected checkpoints (session tips first, protecting shared system prompts),
    # reusing a victim's slab if it fits `cursor`.
    while engine.prefixCheckpoints.len > 0 and
          (engine.prefixCacheBytes + neededBytes > engine.prefixCacheMaxBytes or
           engine.prefixCheckpoints.len >= MaxPrefixCheckpoints):
      let victimIdx = pickPrefixEvictionVictim(engine, protectedTick, ckpt.isSessionTip)
      if victimIdx < 0:
        return
      let victimSlab = engine.prefixCheckpoints[victimIdx].slab
      engine.prefixCacheBytes -= engine.prefixCheckpoints[victimIdx].totalBytes
      engine.prefixCheckpoints.delete(victimIdx)
      inc engine.prefixCacheEvictions
      let maxReuseBytes = cursor * 2 + PrefixSlabSlackBytes
      if chosenSlab.hostPtr == nil and
         victimSlab.hostPtr != nil and
         victimSlab.sizeBytes >= cursor and
         victimSlab.sizeBytes <= maxReuseBytes and
         engine.prefixCacheBytes + int64(victimSlab.sizeBytes) <= engine.prefixCacheMaxBytes and
         engine.prefixCheckpoints.len < MaxPrefixCheckpoints:
        chosenSlab = victimSlab
        inc engine.prefixSlabReuses
      else:
        recyclePrefixSlab(engine, victimSlab)

  if chosenSlab.hostPtr == nil:
    # Give growing session tips +25% headroom (when budget permits without extra evictions) so subsequent turns reuse in-place.
    var allocCap = cursor
    if ckpt.isSessionTip:
      let growCap = alignUp64(cursor + max(cursor div 4, PrefixTipMinHeadroomBytes))
      if engine.prefixCacheBytes + int64(growCap) <= engine.prefixCacheMaxBytes:
        allocCap = growCap
    trimFreePrefixSlabs(engine, int64(allocCap))
    chosenSlab = allocPinnedHostBuf(allocCap, mapped = false)
  else:
    trimFreePrefixSlabs(engine, int64(chosenSlab.sizeBytes))

  ckpt.slab = chosenSlab
  ckpt.totalBytes = int64(chosenSlab.sizeBytes)

  let stream = engine.ws.stream
  if engine.kv.hostKv:
    # Ensure GPU kernels finish writing host-mapped KV/idxK before CPU copyMem reads them.
    hippoStreamSynchronize(stream)

  # Use hardware SDMA (hippoMemcpyAsync D2H) for GPU->host-pinned saves: GPU CU stores to
  # coherent hipHostAllocMapped memory bypass L2 and serialize at ~0.9 GB/s, whereas SDMA hits ~25-30 GB/s.
  for s in 0 ..< nAttn:
    if ckpt.kvK[s].len == 0:
      continue
    copyBufToSlab(ckpt.slab, ckpt.kvK[s].off, engine.kv.k[s], slot, engine.kv.kvSlotBytes,
                  0, ckpt.kvK[s].len, stream)
    copyBufToSlab(ckpt.slab, ckpt.kvV[s].off, engine.kv.v[s], slot, engine.kv.kvSlotBytes,
                  0, ckpt.kvV[s].len, stream)
    if ckpt.kvKScale[s].len > 0:
      copyBufToSlab(ckpt.slab, ckpt.kvKScale[s].off, engine.kv.k[s], slot, engine.kv.kvSlotBytes,
                    scOff, ckpt.kvKScale[s].len, stream)
      copyBufToSlab(ckpt.slab, ckpt.kvVScale[s].off, engine.kv.v[s], slot, engine.kv.kvSlotBytes,
                    scOff, ckpt.kvVScale[s].len, stream)
    if ckpt.idxKPool[s].len > 0:
      copyBufToSlab(ckpt.slab, ckpt.idxKPool[s].off, engine.kv.idxKPool[s], slot,
                    engine.kv.idxKPoolSlotBytes[s], 0, ckpt.idxKPool[s].len, stream)
    if ckpt.idxKTail[s].len > 0:
      let tailByteOff = ckpt.idxKTailRow[s] * hp.indexerHeadSize * sizeof(float32)
      copyBufToSlab(ckpt.slab, ckpt.idxKTail[s].off, engine.kv.idxK[s], slot,
                    engine.kv.idxKSlotBytes, tailByteOff, ckpt.idxKTail[s].len, stream)
    if ckpt.idxKFull[s].len > 0:
      copyBufToSlab(ckpt.slab, ckpt.idxKFull[s].off, engine.kv.idxK[s], slot,
                    engine.kv.idxKSlotBytes, 0, ckpt.idxKFull[s].len, stream)

  for i in 0 ..< engine.ssm.convState.len:
    hippoMemcpyAsync(slabPtr(ckpt.slab, ckpt.convState[i].off),
                     slotDevPtr(engine.ssm.convState[i], slot, cBytes),
                     cBytes, HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(slabPtr(ckpt.slab, ckpt.recState[i].off),
                     recSlotCurPtr(engine, i, slot),
                     rBytes, HippoMemcpyDeviceToHost, stream)

  for i in 0 ..< engine.ssm.pleConvState.len:
    hippoMemcpyAsync(slabPtr(ckpt.slab, ckpt.pleConvState[i].off),
                     slotDevPtr(engine.ssm.pleConvState[i], slot, pBytes),
                     pBytes, HippoMemcpyDeviceToHost, stream)

  if ckpt.lastHc.len > 0:
    hippoMemcpyAsync(slabPtr(ckpt.slab, ckpt.lastHc.off), slotMtpPendingPtr,
                     ckpt.lastHc.len, HippoMemcpyDeviceToHost, stream)

  hippoStreamSynchronize(stream)
  engine.lastPrefixSaveMs = (epochTime() - tSave0) * 1000.0
  engine.prefixCacheBytes += ckpt.totalBytes
  inc engine.prefixCacheSaves
  engine.prefixCheckpoints.add(ckpt)

proc restorePrefixCheckpoint(engine: var HippoEngine, hp: HParams, ckptIdx: int, slot = 0) =
  ## Restore a mapped pinned host-RAM prefix checkpoint onto `slot` via one coalesced GPU copy kernel.
  let t0 = epochTime()
  inc engine.prefixTick
  engine.prefixCheckpoints[ckptIdx].lastUsedTick = engine.prefixTick
  let stream = engine.ws.stream
  let tokCount = engine.prefixCheckpoints[ckptIdx].tokens.len
  let mtpSlot = if engine.weights.mtp.present: engine.kv.attnLayerMap[hp.nLayer] else: -1

  let curKey = if slot == 0: engine.cachedLoraKey else: engine.slotCachedLoraKey[slot]
  let curToks = if slot == 0: engine.cachedTokens else: engine.slotCachedTokens[slot]
  let curMtpLen = if slot < engine.slotMtpValidLen.len: engine.slotMtpValidLen[slot] else: 0
  let kvAlreadyValid =
    curKey == engine.prefixCheckpoints[ckptIdx].loraKey and
    curToks.len >= tokCount and
    matchPrefixLen(curToks, engine.prefixCheckpoints[ckptIdx].tokens, tokCount) == tokCount and
    ((not engine.prefixCheckpoints[ckptIdx].hasMtp) or curMtpLen >= tokCount)

  let slab = engine.prefixCheckpoints[ckptIdx].slab
  var poolRebuilds: seq[int]
  if kvAlreadyValid:
    inc engine.prefixKvSkipHits
  else:
    if engine.kv.hostKv:
      # Ensure prior GPU work on this slot completes before CPU copyMem overwrites host-mapped KV.
      hippoStreamSynchronize(stream)
    let scOff = engine.kv.kvScaleOffBytes
    let nAttn = engine.prefixCheckpoints[ckptIdx].kvK.len
    for s in 0 ..< nAttn:
      let slK = engine.prefixCheckpoints[ckptIdx].kvK[s]
      if slK.len == 0:
        continue
      let slV = engine.prefixCheckpoints[ckptIdx].kvV[s]
      copySlabToBuf(engine.kv.k[s], slot, engine.kv.kvSlotBytes, 0, slab, slK.off, slK.len, stream)
      copySlabToBuf(engine.kv.v[s], slot, engine.kv.kvSlotBytes, 0, slab, slV.off, slV.len, stream)
      let slKSc = engine.prefixCheckpoints[ckptIdx].kvKScale[s]
      if slKSc.len > 0:
        let slVSc = engine.prefixCheckpoints[ckptIdx].kvVScale[s]
        copySlabToBuf(engine.kv.k[s], slot, engine.kv.kvSlotBytes, scOff, slab, slKSc.off, slKSc.len, stream)
        copySlabToBuf(engine.kv.v[s], slot, engine.kv.kvSlotBytes, scOff, slab, slVSc.off, slVSc.len, stream)
      let slPool = engine.prefixCheckpoints[ckptIdx].idxKPool[s]
      if slPool.len > 0:
        copySlabToBuf(engine.kv.idxKPool[s], slot, engine.kv.idxKPoolSlotBytes[s], 0,
                      slab, slPool.off, slPool.len, stream)
      let slTail = engine.prefixCheckpoints[ckptIdx].idxKTail[s]
      if slTail.len > 0:
        let tailByteOff = engine.prefixCheckpoints[ckptIdx].idxKTailRow[s] * hp.indexerHeadSize * sizeof(float32)
        copySlabToBuf(engine.kv.idxK[s], slot, engine.kv.idxKSlotBytes, tailByteOff,
                      slab, slTail.off, slTail.len, stream)
      let slFull = engine.prefixCheckpoints[ckptIdx].idxKFull[s]
      if slFull.len > 0:
        copySlabToBuf(engine.kv.idxK[s], slot, engine.kv.idxKSlotBytes, 0,
                      slab, slFull.off, slFull.len, stream)
        if s < engine.kv.idxKPool.len and engine.kv.idxKPool[s].devPtr != nil:
          poolRebuilds.add(s)

  if slot < engine.ssm.recSlotParity.len and engine.ssm.recSlotParity[slot] != 0'i8:
    engine.ssm.recSlotParity[slot] = 0'i8
    if slot == 0:
      invalidateSlot0DecodeGraphs(engine)
  if slot < engine.ssm.recSlotPendingReplay.len:
    engine.ssm.recSlotPendingReplay[slot] = 0'i32
  if slot < engine.slotSeenKnownCount.len:
    engine.slotSeenKnownCount[slot] = -1
    engine.slotSeenTrackerPtr[slot] = nil
  let cBytes = engine.ssm.convSlotBytes
  let rBytes = engine.ssm.recSlotBytes
  for i in 0 ..< engine.prefixCheckpoints[ckptIdx].convState.len:
    let slC = engine.prefixCheckpoints[ckptIdx].convState[i]
    let slR = engine.prefixCheckpoints[ckptIdx].recState[i]
    hippoMemcpyAsync(slotDevPtr(engine.ssm.convState[i], slot, cBytes),
                     slabPtr(slab, slC.off), slC.len, HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(slotDevPtr(engine.ssm.recState[i], slot, rBytes),
                     slabPtr(slab, slR.off), slR.len, HippoMemcpyHostToDevice, stream)

  let pBytes = engine.ssm.pleConvSlotBytes
  for i in 0 ..< engine.prefixCheckpoints[ckptIdx].pleConvState.len:
    let slP = engine.prefixCheckpoints[ckptIdx].pleConvState[i]
    hippoMemcpyAsync(slotDevPtr(engine.ssm.pleConvState[i], slot, pBytes),
                     slabPtr(slab, slP.off), slP.len, HippoMemcpyHostToDevice, stream)

  let slHc = engine.prefixCheckpoints[ckptIdx].lastHc
  if engine.prefixCheckpoints[ckptIdx].hasMtp and
     slHc.len > 0 and
     engine.ws.mtpPendingH.devPtr != nil:
    let hcRowBytes = hp.hcMult * hp.nEmb * sizeof(float32)
    let dstPending = cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(slot * hcRowBytes))
    hippoMemcpyAsync(dstPending, slabPtr(slab, slHc.off), slHc.len,
                     HippoMemcpyHostToDevice, stream)

  for s in poolRebuilds:
    let cr = layerCompressRatioForAttnSlot(engine, hp, s, mtpSlot)
    var kNormPtr: pointer = nil
    if s == mtpSlot:
      kNormPtr = engine.weights.mtp.layer.indexerKNorm.devPtr
    else:
      for l in 0 ..< hp.nLayer:
        if engine.kv.attnLayerMap[l] == s:
          kNormPtr = engine.weights.layers[l].indexerKNorm.devPtr
          break
    if cr > 0 and kNormPtr != nil:
      let nPools = tokCount div cr
      if nPools > 0:
        let idxDst = slotDevPtr(engine.kv.idxK[s], slot, engine.kv.idxKSlotBytes)
        let poolDst = slotDevPtr(engine.kv.idxKPool[s], slot, engine.kv.idxKPoolSlotBytes[s])
        let ropeDim = if hp.ropeDim > 0: hp.ropeDim else: hp.headDim
        gpuQsaPoolKeysRange(poolDst, idxDst, kNormPtr, hp.indexerHeadSize, cr, ropeDim,
                            0, nPools, hp.rmsEps, hp.ropeFreqBase, stream)

  hippoStreamSynchronize(stream)
  engine.lastPrefixRestoreMs = (epochTime() - t0) * 1000.0
  inc engine.prefixCacheHits

  engine.kv.slotCurLen[slot] = tokCount
  engine.slotCachedTokens[slot] = engine.prefixCheckpoints[ckptIdx].tokens
  engine.slotCachedLoraKey[slot] = engine.prefixCheckpoints[ckptIdx].loraKey
  if slot < engine.slotMtpValidLen.len:
    engine.slotMtpValidLen[slot] = engine.prefixCheckpoints[ckptIdx].mtpValidLen
  if slot < engine.slotRopePosOffset.len:
    engine.slotRopePosOffset[slot] = engine.prefixCheckpoints[ckptIdx].ropePosOffset
  if slot < engine.slotMropeT.len:
    engine.slotMropeT[slot] = engine.prefixCheckpoints[ckptIdx].mropeT
    engine.slotMropeH[slot] = engine.prefixCheckpoints[ckptIdx].mropeH
    engine.slotMropeW[slot] = engine.prefixCheckpoints[ckptIdx].mropeW
  if hp.arch == "qwen4exp":
    engine.slotPrevTokens[slot] = engine.prefixCheckpoints[ckptIdx].tokens
  else:
    engine.slotPrevTokens[slot].setLen(0)

  if slot == 0:
    engine.kv.curLen = tokCount
    engine.cachedTokens = engine.prefixCheckpoints[ckptIdx].tokens
    engine.cachedLoraKey = engine.prefixCheckpoints[ckptIdx].loraKey
    engine.mtpValidLen = engine.prefixCheckpoints[ckptIdx].mtpValidLen
    if hp.arch == "qwen4exp":
      engine.prevTokens = engine.prefixCheckpoints[ckptIdx].tokens
    else:
      engine.prevTokens.setLen(0)

proc initEngine*(m: var Model, maxContextLen: int, loadMtp = true, nSlots = 1,
                 hostEmbMode = hemAuto, skipVramCheck = false,
                 kvQuantQ8 = false, hostKv = false,
                 prefixCacheRamGb = -1.0,
                 streamPriority = spHigh): HippoEngine =
  ## Map (on unified-memory APUs or host-mapped token_embd) or upload model weights and initialize workspace and caches.
  let hp = m.hparams
  if hp.arch notin ["", "llama", "qwen3", "qwen35", "qwen35moe", "qwen4exp"]:
    raise newException(ValueError, "unsupported architecture in HippoEngine: " & hp.arch)
  if kvQuantQ8 and (hp.headDim and 31) != 0:
    raise newException(ValueError, &"q8_0 KV cache requires headDim divisible by 32, got {hp.headDim}")

  let (fullZeroCopy, dropMmapCache) = initZeroCopyRegions(result, m)
  let wantHostEmb = shouldHostMapTokenEmb(m, hostEmbMode, fullZeroCopy)
  let effectiveHostKv = hostKv and (not fullZeroCopy)
  if not fullZeroCopy:
    checkDiscreteVramBudget(m, maxContextLen, loadMtp, nSlots,
                            hostEmbMapped = wantHostEmb, kvQuantQ8 = kvQuantQ8,
                            hostKv = effectiveHostKv, skipVramCheck = skipVramCheck)

  initWorkspace(result.ws, hp, maxSeqLen = 64, maxContextLen = maxContextLen,
                nSlots = nSlots, streamPriority = streamPriority)
  if wantHostEmb:
    let savedBytes = initHostEmbRegion(result, m)
    if savedBytes > 0'i64:
      result.weights.tokEmbHostMapped = true
      result.weights.tokEmbSavedBytes = savedBytes
  let stream = result.ws.stream
  var stageA: pointer = nil
  var stageB: pointer = nil
  var stageBytes = 0
  when HippoRuntime in ["HIP", "CUDA"] and declared(hippoHostAlloc):
    if not fullZeroCopy:
      stageA = hippoHostAlloc(WeightStageChunkBytes)
      stageB = hippoHostAlloc(WeightStageChunkBytes)
      stageBytes = WeightStageChunkBytes
  defer:
    when HippoRuntime in ["HIP", "CUDA"] and declared(hippoHostFree):
      if stageA != nil: hippoHostFree(stageA)
      if stageB != nil: hippoHostFree(stageB)
  template upMat(name: string): GpuQuantMatrix =
    uploadQuantMatrix(result, m, name, stream, stageA, stageB, stageBytes, dropMmapCache)

  result.weights.tokEmb = upMat("token_embd.weight")
  if hp.arch == "qwen4exp":
    result.weights.outputHcNorm = uploadF32Tensor(m, "output_hc_norm.weight", stream)
    result.weights.outputHcDown = upMat("output_hc_down.weight")
    result.weights.outputHcUp = upMat("output_hc_up.weight")
    if m.infos.hasKey("per_layer_token_embd.weight"):
      let pleInfo = m.infos["per_layer_token_embd.weight"]
      result.weights.hasPleTable = true
      result.weights.pleTablePtr = tensorDataPtr(m.gguf, pleInfo)
      result.weights.pleTableType = pleInfo.elemType
      result.weights.pleTableHeadDim = int(pleInfo.ne[0])
      result.weights.pleTableRowBytes = rowSizeForType(pleInfo.elemType, int(pleInfo.ne[0]))
      when defined(linux):
        var pleRows = 1
        for d in 1 ..< int(pleInfo.nDims):
          pleRows *= int(pleInfo.ne[d])
        let pleBytes = pleRows * result.weights.pleTableRowBytes
        result.weights.pleTableBytes = int64(pleBytes)
        let pleShard = m.gguf.shards[pleInfo.shardIdx]
        let pleOff = int(pleShard.dataOffset + pleInfo.offset)
        let pleStart = (pleOff div ZeroCopyPageBytes) * ZeroCopyPageBytes
        let pleEnd = min(((pleOff + pleBytes + ZeroCopyPageBytes - 1) div ZeroCopyPageBytes) * ZeroCopyPageBytes, pleShard.size)
        if pleEnd > pleStart:
          let pf = prefaultPleTableRange(pleShard, pleStart, pleEnd)
          result.weights.pleResident = pf.resident
          result.weights.plePrefaultedBytes = pf.prefaultedBytes
          result.weights.plePrefaultMs = pf.elapsedMs
          discard cPosixMadvise(cast[pointer](addr pleShard.data[pleStart]), csize_t(pleEnd - pleStart), LinuxMadvRandom)
          if pleShard.mem.handle >= 0:
            discard cPosixFadvise(pleShard.mem.handle, int64(pleStart), int64(pleEnd - pleStart), LinuxFadvRandom)
      result.weights.pleTableScale = 1.0'f32
      if m.infos.hasKey("per_layer_token_embd.scale"):
        let scaleT = m.getTensor("per_layer_token_embd.scale")
        if scaleT.data.len > 0:
          result.weights.pleTableScale = scaleT.data[0]
  else:
    result.weights.outputNorm = uploadF32Tensor(m, "output_norm.weight", stream)

  if m.infos.hasKey("output.weight"):
    result.weights.outputWeight = upMat("output.weight")
    result.weights.tiedOutput = false
  else:
    result.weights.outputWeight = result.weights.tokEmb
    result.weights.tiedOutput = true

  result.weights.layers = newSeq[GpuLayer](hp.nLayer)
  for l in 0 ..< hp.nLayer:
    let p = "blk." & $l & "."
    var lw: GpuLayer

    if hp.arch == "qwen4exp":
      lw.hcAttnNorm = uploadF32Tensor(m, p & "hc_attn_norm.weight", stream)
      lw.hcAttnUp = upMat(p & "hc_attn_up.weight")
      if m.infos.hasKey(p & "hc_attn_down_inject.weight"):
        lw.hcAttnDownInject = upMat(p & "hc_attn_down_inject.weight")
      else:
        lw.hcAttnDown = upMat(p & "hc_attn_down.weight")
        lw.hcAttnInject = upMat(p & "hc_attn_inject.weight")

      lw.hcFfnNorm = uploadF32Tensor(m, p & "hc_ffn_norm.weight", stream)
      lw.hcFfnUp = upMat(p & "hc_ffn_up.weight")
      if m.infos.hasKey(p & "hc_ffn_down_inject.weight"):
        lw.hcFfnDownInject = upMat(p & "hc_ffn_down_inject.weight")
      else:
        lw.hcFfnDown = upMat(p & "hc_ffn_down.weight")
        lw.hcFfnInject = upMat(p & "hc_ffn_inject.weight")

      if isPleLayer(hp, l):
        lw.hasPle = true
        lw.pleKey = upMat(p & "ple_key.weight")
        lw.pleValue = upMat(p & "ple_value.weight")
        lw.pleNormKey = uploadF32Tensor(m, p & "ple_norm_key.weight", stream)
        lw.pleNormQuery = uploadF32Tensor(m, p & "ple_norm_query.weight", stream)
        lw.pleNormConv = uploadF32Tensor(m, p & "ple_norm_conv.weight", stream)
        lw.pleConv1dW = uploadF32Tensor(m, p & "ple_conv1d.weight", stream)

      if isRecurrentLayer(hp, l):
        lw.kind = alkQwen4Ssm
        if m.infos.hasKey(p & "attn_qkv_gate.weight"):
          lw.wqkvGate = upMat(p & "attn_qkv_gate.weight")
        else:
          lw.wqkv = upMat(p & "attn_qkv.weight")
          lw.ssmGate = upMat(p & "attn_gate.weight")
        if m.infos.hasKey(p & "ssm_beta_alpha.weight"):
          lw.ssmBetaAlpha = upMat(p & "ssm_beta_alpha.weight")
        else:
          lw.ssmAlpha = upMat(p & "ssm_alpha.weight")
          lw.ssmBeta = upMat(p & "ssm_beta.weight")
        lw.ssmConv1dW = uploadF32Tensor(m, p & "ssm_conv1d.weight", stream)
        lw.ssmDtBias = uploadF32Tensor(m, p & "ssm_dt.bias", stream)
        lw.ssmA = uploadF32Tensor(m, p & "ssm_a", stream)
        lw.ssmNorm = uploadF32Tensor(m, p & "ssm_norm.weight", stream)
        lw.ssmOut = upMat(p & "ssm_out.weight")
      else:
        lw.kind = alkQwen4Attn
        lw.wq = upMat(p & "attn_q.weight")
        lw.wk = upMat(p & "attn_k.weight")
        lw.wv = upMat(p & "attn_v.weight")
        lw.wo = upMat(p & "attn_output.weight")
        lw.attnQNorm = uploadOptionalF32(m, p & "attn_q_norm.weight", stream)
        lw.attnKNorm = uploadOptionalF32(m, p & "attn_k_norm.weight", stream)
        if m.infos.hasKey(p & "indexer.q_proj.weight"):
          lw.indexerQProj = upMat(p & "indexer.q_proj.weight")
          lw.indexerKProj = upMat(p & "indexer.k_proj.weight")
          lw.indexerQNorm = uploadF32Tensor(m, p & "indexer.q_norm.weight", stream)
          lw.indexerKNorm = uploadF32Tensor(m, p & "indexer.k_norm.weight", stream)
          lw.compressRatio = if l < hp.compressRatios.len: int(hp.compressRatios[l]) else: 0

      if hp.nExperts > 0 and m.infos.hasKey(p & "ffn_gate_inp.weight"):
        lw.moeRouterW = upMat(p & "ffn_gate_inp.weight")
        lw.moeGateExps = upMat(p & "ffn_gate_exps.weight")
        lw.moeUpExps = upMat(p & "ffn_up_exps.weight")
        lw.moeDownExps = upMat(p & "ffn_down_exps.weight")
        if m.infos.hasKey(p & "ffn_up_shexp.weight"):
          lw.moeShGate = upMat(p & "ffn_gate_shexp.weight")
          lw.moeShUp = upMat(p & "ffn_up_shexp.weight")
          lw.moeShDown = upMat(p & "ffn_down_shexp.weight")
          lw.moeShGateScalar = uploadF32Tensor(m, p & "ffn_gate_inp_shexp.weight", stream)
      else:
        lw.wGate = upMat(p & "ffn_gate.weight")
        lw.wUp = upMat(p & "ffn_up.weight")
        lw.wDown = upMat(p & "ffn_down.weight")
    elif hp.arch == "qwen35":
      lw.attnNorm = uploadF32Tensor(m, p & "attn_norm.weight", stream)
      lw.postAttnNorm = uploadF32Tensor(m, p & "post_attention_norm.weight", stream)
      lw.wGate = upMat(p & "ffn_gate.weight")
      lw.wUp = upMat(p & "ffn_up.weight")
      lw.wDown = upMat(p & "ffn_down.weight")
      if isRecurrentLayer(hp, l):
        lw.kind = alkQwen35DenseSsm
        lw.wqkv = upMat(p & "attn_qkv.weight")
        lw.ssmGate = upMat(p & "attn_gate.weight")
        lw.ssmAlpha = upMat(p & "ssm_alpha.weight")
        lw.ssmBeta = upMat(p & "ssm_beta.weight")
        lw.ssmConv1dW = uploadF32Tensor(m, p & "ssm_conv1d.weight", stream)
        lw.ssmDtBias = uploadF32Tensor(m, p & "ssm_dt.bias", stream)
        lw.ssmA = uploadF32Tensor(m, p & "ssm_a", stream)
        lw.ssmNorm = uploadF32Tensor(m, p & "ssm_norm.weight", stream)
        lw.ssmOut = upMat(p & "ssm_out.weight")
      else:
        lw.kind = alkQwen35DenseAttn
        lw.wq = upMat(p & "attn_q.weight")
        lw.wk = upMat(p & "attn_k.weight")
        lw.wv = upMat(p & "attn_v.weight")
        lw.wo = upMat(p & "attn_output.weight")
        lw.attnQNorm = uploadOptionalF32(m, p & "attn_q_norm.weight", stream)
        lw.attnKNorm = uploadOptionalF32(m, p & "attn_k_norm.weight", stream)
    elif hp.arch == "qwen35moe":
      lw.attnNorm = uploadF32Tensor(m, p & "attn_norm.weight", stream)
      lw.postAttnNorm = uploadF32Tensor(m, p & "post_attention_norm.weight", stream)
      lw.moeRouterW = upMat(p & "ffn_gate_inp.weight")
      lw.moeGateExps = upMat(p & "ffn_gate_exps.weight")
      lw.moeUpExps = upMat(p & "ffn_up_exps.weight")
      lw.moeDownExps = upMat(p & "ffn_down_exps.weight")
      lw.moeShGate = upMat(p & "ffn_gate_shexp.weight")
      lw.moeShUp = upMat(p & "ffn_up_shexp.weight")
      lw.moeShDown = upMat(p & "ffn_down_shexp.weight")
      lw.moeShGateScalar = uploadF32Tensor(m, p & "ffn_gate_inp_shexp.weight", stream)
      if isRecurrentLayer(hp, l):
        lw.kind = alkQwen35MoeSsm
        lw.wqkv = upMat(p & "attn_qkv.weight")
        lw.ssmGate = upMat(p & "attn_gate.weight")
        lw.ssmAlpha = upMat(p & "ssm_alpha.weight")
        lw.ssmBeta = upMat(p & "ssm_beta.weight")
        lw.ssmConv1dW = uploadF32Tensor(m, p & "ssm_conv1d.weight", stream)
        lw.ssmDtBias = uploadF32Tensor(m, p & "ssm_dt.bias", stream)
        lw.ssmA = uploadF32Tensor(m, p & "ssm_a", stream)
        lw.ssmNorm = uploadF32Tensor(m, p & "ssm_norm.weight", stream)
        lw.ssmOut = upMat(p & "ssm_out.weight")
      else:
        lw.kind = alkQwen35MoeAttn
        lw.wq = upMat(p & "attn_q.weight")
        lw.wk = upMat(p & "attn_k.weight")
        lw.wv = upMat(p & "attn_v.weight")
        lw.wo = upMat(p & "attn_output.weight")
        lw.attnQNorm = uploadOptionalF32(m, p & "attn_q_norm.weight", stream)
        lw.attnKNorm = uploadOptionalF32(m, p & "attn_k_norm.weight", stream)
    else:
      lw.kind = alkLlama
      lw.attnNorm = uploadF32Tensor(m, p & "attn_norm.weight", stream)
      lw.ffnNorm = uploadF32Tensor(m, p & "ffn_norm.weight", stream)
      lw.wq = upMat(p & "attn_q.weight")
      lw.wk = upMat(p & "attn_k.weight")
      lw.wv = upMat(p & "attn_v.weight")
      lw.wo = upMat(p & "attn_output.weight")
      lw.attnQNorm = uploadOptionalF32(m, p & "attn_q_norm.weight", stream)
      lw.attnKNorm = uploadOptionalF32(m, p & "attn_k_norm.weight", stream)
      lw.wGate = upMat(p & "ffn_gate.weight")
      lw.wUp = upMat(p & "ffn_up.weight")
      lw.wDown = upMat(p & "ffn_down.weight")

    result.weights.layers[l] = lw

  # Load optional Qwen4 MTP block (blk.<nLayer>.* + nextn projections) when present.
  if loadMtp and hp.arch == "qwen4exp" and hp.nextnPredictLayers >= 1:
    let mtpIdx = hp.nLayer
    let p = "blk." & $mtpIdx & "."
    if m.infos.hasKey(p & "nextn.eh_proj.weight"):
      var mtp: GpuMtpWeights
      mtp.present = true
      mtp.ehProj = upMat(p & "nextn.eh_proj.weight")
      mtp.eNorm = uploadF32Tensor(m, p & "nextn.enorm.weight", stream)
      mtp.hNorm = uploadF32Tensor(m, p & "nextn.hnorm.weight", stream)
      mtp.hcHeadNorm = uploadF32Tensor(m, p & "nextn.hc_head_norm.weight", stream)
      mtp.hcHeadDown = upMat(p & "nextn.hc_head_down.weight")
      mtp.hcHeadUp = upMat(p & "nextn.hc_head_up.weight")

      var lw: GpuLayer
      lw.kind = alkQwen4Attn
      lw.hcAttnNorm = uploadF32Tensor(m, p & "hc_attn_norm.weight", stream)
      lw.hcAttnUp = upMat(p & "hc_attn_up.weight")
      if m.infos.hasKey(p & "hc_attn_down_inject.weight"):
        lw.hcAttnDownInject = upMat(p & "hc_attn_down_inject.weight")
      else:
        lw.hcAttnDown = upMat(p & "hc_attn_down.weight")
        lw.hcAttnInject = upMat(p & "hc_attn_inject.weight")

      lw.hcFfnNorm = uploadF32Tensor(m, p & "hc_ffn_norm.weight", stream)
      lw.hcFfnUp = upMat(p & "hc_ffn_up.weight")
      if m.infos.hasKey(p & "hc_ffn_down_inject.weight"):
        lw.hcFfnDownInject = upMat(p & "hc_ffn_down_inject.weight")
      else:
        lw.hcFfnDown = upMat(p & "hc_ffn_down.weight")
        lw.hcFfnInject = upMat(p & "hc_ffn_inject.weight")

      lw.wq = upMat(p & "attn_q.weight")
      lw.wk = upMat(p & "attn_k.weight")
      lw.wv = upMat(p & "attn_v.weight")
      lw.wo = upMat(p & "attn_output.weight")
      lw.attnQNorm = uploadOptionalF32(m, p & "attn_q_norm.weight", stream)
      lw.attnKNorm = uploadOptionalF32(m, p & "attn_k_norm.weight", stream)
      if m.infos.hasKey(p & "indexer.q_proj.weight"):
        lw.indexerQProj = upMat(p & "indexer.q_proj.weight")
        lw.indexerKProj = upMat(p & "indexer.k_proj.weight")
        lw.indexerQNorm = uploadF32Tensor(m, p & "indexer.q_norm.weight", stream)
        lw.indexerKNorm = uploadF32Tensor(m, p & "indexer.k_norm.weight", stream)
        lw.compressRatio = if mtpIdx < hp.compressRatios.len: int(hp.compressRatios[mtpIdx]) else: 0

      if hp.nExperts > 0 and m.infos.hasKey(p & "ffn_gate_inp.weight"):
        lw.moeRouterW = upMat(p & "ffn_gate_inp.weight")
        lw.moeGateExps = upMat(p & "ffn_gate_exps.weight")
        lw.moeUpExps = upMat(p & "ffn_up_exps.weight")
        lw.moeDownExps = upMat(p & "ffn_down_exps.weight")
        if m.infos.hasKey(p & "ffn_up_shexp.weight"):
          lw.moeShGate = upMat(p & "ffn_gate_shexp.weight")
          lw.moeShUp = upMat(p & "ffn_up_shexp.weight")
          lw.moeShDown = upMat(p & "ffn_down_shexp.weight")
          lw.moeShGateScalar = uploadF32Tensor(m, p & "ffn_gate_inp_shexp.weight", stream)
      else:
        lw.wGate = upMat(p & "ffn_gate.weight")
        lw.wUp = upMat(p & "ffn_up.weight")
        lw.wDown = upMat(p & "ffn_down.weight")
      mtp.layer = lw
      result.weights.mtp = mtp

  result.weights.loaded = true
  result.prefixCacheEnabled = true
  result.prefixCacheMaxBytes = resolvePrefixCacheMaxBytes(prefixCacheRamGb, isIntegrated = fullZeroCopy)
  initCaches(result, hp, maxContextLen, nSlots = nSlots, kvQuantQ8 = kvQuantQ8, hostKv = effectiveHostKv)
  resetCaches(result)
  hippoStreamSynchronize(stream)

proc nextQsaGraphBucketPos(curTotalCtx, maxContextLen: int): int =
  ## Return the power-of-2 context bucket (>= 16384, capped at maxContextLen) covering curTotalCtx.
  var b = 16384
  while b < curTotalCtx and b < maxContextLen:
    b = b shl 1
  min(b, maxContextLen)

proc invalidateSparseSlot0Graphs(engine: var HippoEngine) =
  ## Invalidate sparse QSA HIP graphs when context grows into a larger pool bucket.
  when UseGpuGraph:
    if engine.sparseDecodeGraphReady:
      hippoGraphExecDestroy(engine.sparseDecodeGraphExec)
      engine.sparseDecodeGraphReady = false
    if engine.sparseMtpDraftGraphReady:
      hippoGraphExecDestroy(engine.sparseMtpDraftGraphExec)
      engine.sparseMtpDraftGraphReady = false
    if engine.sparseMtpDraftChainGraphReady:
      hippoGraphExecDestroy(engine.sparseMtpDraftChainGraphExec)
      engine.sparseMtpDraftChainGraphReady = false
    for p in 0 .. 1:
      for l in 0 .. MaxMtpVerifyGraphLen:
        if engine.sparseMtpVerifyGraphReady[p][l]:
          hippoGraphExecDestroy(engine.sparseMtpVerifyGraphExec[p][l])
          engine.sparseMtpVerifyGraphReady[p][l] = false
    for b in 1 .. GpuMaxBatchSlots:
      if engine.sparseBatchDecodeGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchDecodeGraphExec[b])
        engine.sparseBatchDecodeGraphReady[b] = false
      if engine.sparseBatchDecodeGreedyGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchDecodeGreedyGraphExec[b])
        engine.sparseBatchDecodeGreedyGraphReady[b] = false
      if engine.sparseBatchMtpDraftGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchMtpDraftGraphExec[b])
        engine.sparseBatchMtpDraftGraphReady[b] = false
      if engine.sparseBatchMtpDraftChainGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchMtpDraftChainGraphExec[b])
        engine.sparseBatchMtpDraftChainGraphReady[b] = false
        engine.sparseBatchMtpDraftChainGraphLen[b] = 0
      if engine.sparseBatchMtpStochDraftChainGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchMtpStochDraftChainGraphExec[b])
        engine.sparseBatchMtpStochDraftChainGraphReady[b] = false
        engine.sparseBatchMtpStochDraftChainGraphLen[b] = 0
      for l in 0 .. MaxMtpVerifyGraphLen:
        if engine.sparseBatchMtpVerifyGraphReady[b][l]:
          hippoGraphExecDestroy(engine.sparseBatchMtpVerifyGraphExec[b][l])
          engine.sparseBatchMtpVerifyGraphReady[b][l] = false
    engine.sparseQsaGraphBucketPos = 0

proc ensureSparseQsaGraphBucket(engine: var HippoEngine, neededTotalCtx: int): int =
  ## Ensure single-slot sparse HIP graphs cover neededTotalCtx without launching 65k dead pools at short context.
  when UseGpuGraph:
    if engine.sparseQsaGraphBucketPos < neededTotalCtx:
      invalidateSparseSlot0Graphs(engine)
      engine.sparseQsaGraphBucketPos = nextQsaGraphBucketPos(neededTotalCtx, engine.maxContextLen)
    return engine.sparseQsaGraphBucketPos
  else:
    return engine.maxContextLen

proc invalidateDecodeGraph(engine: var HippoEngine) =
  ## Destroy any captured HIP decode or MTP graphs (called on buffer reallocation or teardown).
  when UseGpuGraph:
    engine.sparseQsaGraphBucketPos = 0
    if engine.decodeGraphReady:
      hippoGraphExecDestroy(engine.decodeGraphExec)
      engine.decodeGraphReady = false
    if engine.sparseDecodeGraphReady:
      hippoGraphExecDestroy(engine.sparseDecodeGraphExec)
      engine.sparseDecodeGraphReady = false
    if engine.mtpDraftGraphReady:
      hippoGraphExecDestroy(engine.mtpDraftGraphExec)
      engine.mtpDraftGraphReady = false
    if engine.sparseMtpDraftGraphReady:
      hippoGraphExecDestroy(engine.sparseMtpDraftGraphExec)
      engine.sparseMtpDraftGraphReady = false
    if engine.mtpDraftChainGraphReady:
      hippoGraphExecDestroy(engine.mtpDraftChainGraphExec)
      engine.mtpDraftChainGraphReady = false
      engine.mtpDraftChainGraphLen = 0
    if engine.sparseMtpDraftChainGraphReady:
      hippoGraphExecDestroy(engine.sparseMtpDraftChainGraphExec)
      engine.sparseMtpDraftChainGraphReady = false
      engine.sparseMtpDraftChainGraphLen = 0
    for p in 0 .. 1:
      for l in 0 .. MaxMtpVerifyGraphLen:
        if engine.mtpVerifyGraphReady[p][l]:
          hippoGraphExecDestroy(engine.mtpVerifyGraphExec[p][l])
          engine.mtpVerifyGraphReady[p][l] = false
        if engine.sparseMtpVerifyGraphReady[p][l]:
          hippoGraphExecDestroy(engine.sparseMtpVerifyGraphExec[p][l])
          engine.sparseMtpVerifyGraphReady[p][l] = false
    for b in 1 .. GpuMaxBatchSlots:
      if engine.batchDecodeGraphReady[b]:
        hippoGraphExecDestroy(engine.batchDecodeGraphExec[b])
        engine.batchDecodeGraphReady[b] = false
      if engine.sparseBatchDecodeGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchDecodeGraphExec[b])
        engine.sparseBatchDecodeGraphReady[b] = false
      if engine.batchDecodeGreedyGraphReady[b]:
        hippoGraphExecDestroy(engine.batchDecodeGreedyGraphExec[b])
        engine.batchDecodeGreedyGraphReady[b] = false
      if engine.sparseBatchDecodeGreedyGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchDecodeGreedyGraphExec[b])
        engine.sparseBatchDecodeGreedyGraphReady[b] = false
      if engine.batchMtpDraftGraphReady[b]:
        hippoGraphExecDestroy(engine.batchMtpDraftGraphExec[b])
        engine.batchMtpDraftGraphReady[b] = false
      if engine.sparseBatchMtpDraftGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchMtpDraftGraphExec[b])
        engine.sparseBatchMtpDraftGraphReady[b] = false
      if engine.batchMtpDraftChainGraphReady[b]:
        hippoGraphExecDestroy(engine.batchMtpDraftChainGraphExec[b])
        engine.batchMtpDraftChainGraphReady[b] = false
        engine.batchMtpDraftChainGraphLen[b] = 0
      if engine.sparseBatchMtpDraftChainGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchMtpDraftChainGraphExec[b])
        engine.sparseBatchMtpDraftChainGraphReady[b] = false
        engine.sparseBatchMtpDraftChainGraphLen[b] = 0
      if engine.batchMtpStochDraftChainGraphReady[b]:
        hippoGraphExecDestroy(engine.batchMtpStochDraftChainGraphExec[b])
        engine.batchMtpStochDraftChainGraphReady[b] = false
        engine.batchMtpStochDraftChainGraphLen[b] = 0
      if engine.sparseBatchMtpStochDraftChainGraphReady[b]:
        hippoGraphExecDestroy(engine.sparseBatchMtpStochDraftChainGraphExec[b])
        engine.sparseBatchMtpStochDraftChainGraphReady[b] = false
        engine.sparseBatchMtpStochDraftChainGraphLen[b] = 0
      for l in 0 .. MaxMtpVerifyGraphLen:
        if engine.batchMtpVerifyGraphReady[b][l]:
          hippoGraphExecDestroy(engine.batchMtpVerifyGraphExec[b][l])
          engine.batchMtpVerifyGraphReady[b][l] = false
        if engine.sparseBatchMtpVerifyGraphReady[b][l]:
          hippoGraphExecDestroy(engine.sparseBatchMtpVerifyGraphExec[b][l])
          engine.sparseBatchMtpVerifyGraphReady[b][l] = false
    for c in 1 .. MaxMtpCatchupGraphLen:
      if engine.batchMtpCatchupGraphReady[c]:
        hippoGraphExecDestroy(engine.batchMtpCatchupGraphExec[c])
        engine.batchMtpCatchupGraphReady[c] = false

proc destroyEngine*(engine: var HippoEngine) =
  ## Release Hippo stream, events, graph, zero-copy registrations, and GPU allocations owned by engine.
  invalidateDecodeGraph(engine)
  if engine.ws.initialized:
    hippoStreamSynchronize(engine.ws.stream)
  if engine.ws.eventsReady:
    hippoEventDestroy(engine.ws.benchStartEvt)
    hippoEventDestroy(engine.ws.benchEndEvt)
    engine.ws.eventsReady = false
  if engine.ws.initialized:
    hippoStreamDestroy(engine.ws.stream)
    engine.ws.initialized = false
  engine.prefixCheckpoints.setLen(0)
  engine.prefixCacheBytes = 0'i64
  engine.lora = GpuLoraAdapter()
  engine.weights = GpuModelWeights()
  engine.kv = GpuKvCache()
  engine.ssm = GpuSsmState()
  when HippoRuntime in ["HIP", "CUDA"] and declared(hippoHostUnregister) and not defined(noZeroCopyWeights):
    for reg in engine.zeroCopyRegions:
      hippoHostUnregister(reg.hostPtr)
  engine.zeroCopyRegions.setLen(0)

proc clearLoraAdapter*(engine: var HippoEngine) =
  ## Unload any active runtime LoRA adapter, invalidate cached HIP graphs, and drop stale prefix checkpoints.
  if not engine.lora.active:
    return
  if engine.ws.initialized:
    hippoStreamSynchronize(engine.ws.stream)
  invalidateDecodeGraph(engine)
  engine.lora = GpuLoraAdapter()
  clearPrefixCache(engine)

type
  MoeLoraKind* = enum
    mlkNone
    mlkGuFused
    mlkGate
    mlkUp
    mlkDown

proc parsePeftLoraKey*(key: string): tuple[ok: bool, layerIdx: int, modulePath: string, isA: bool] =
  ## Extract (layerIdx, modulePath, isA) from a 2D trunk PEFT LoRA SafeTensors tensor name.
  let isA = key.endsWith(".lora_A.weight")
  let isB = key.endsWith(".lora_B.weight")
  if not isA and not isB:
    return (false, -1, "", false)
  var afterLayers = -1
  if key.startsWith("layers."):
    afterLayers = len("layers.")
  else:
    let idxPos = key.find(".layers.")
    if idxPos < 0:
      return (false, -1, "", false)
    afterLayers = idxPos + len(".layers.")
  let dotAfterNum = key.find('.', afterLayers)
  if dotAfterNum < 0:
    return (false, -1, "", false)
  let layerStr = key[afterLayers ..< dotAfterNum]
  var layerIdx: int
  try:
    layerIdx = parseInt(layerStr)
  except ValueError:
    return (false, -1, "", false)
  let suffixLen = len(".lora_A.weight")
  let modEnd = key.len - suffixLen
  if modEnd <= dotAfterNum + 1:
    return (false, -1, "", false)
  let modPath = key[dotAfterNum + 1 ..< modEnd]
  result = (true, layerIdx, modPath, isA)

proc parseMoeLoraKey*(key: string): tuple[ok: bool, layerIdx: int, kind: MoeLoraKind, expertIdx: int, isA: bool] =
  ## Parse routed-MoE expert LoRA tensor names in 3D fused (`layers.{l}.mlp.experts.lora_{gu,down}_{A,B}`),
  ## 3D split (`...mlp.experts.{gate_proj,up_proj,down_proj,gate_up_proj}.lora_{A,B}[.weight]`), or
  ## per-expert 2D (`...mlp.experts.{e}.{gate_proj,up_proj,down_proj}.lora_{A,B}[.weight]`) formats.
  result = (false, -1, mlkNone, -1, false)
  var norm = key
  if norm.endsWith(".weight"):
    norm = norm[0 ..< norm.len - len(".weight")]
  var afterLayers = -1
  if norm.startsWith("layers."):
    afterLayers = len("layers.")
  else:
    let idxPos = norm.find(".layers.")
    if idxPos < 0:
      return
    afterLayers = idxPos + len(".layers.")
  let dotAfterNum = norm.find('.', afterLayers)
  if dotAfterNum < 0:
    return
  var layerIdx: int
  try:
    layerIdx = parseInt(norm[afterLayers ..< dotAfterNum])
  except ValueError:
    return
  let rest = norm[dotAfterNum + 1 .. ^1]
  const ExpPrefix = "mlp.experts."
  if not rest.startsWith(ExpPrefix):
    return
  let tail = rest[ExpPrefix.len .. ^1]
  case tail
  of "lora_gu_A", "gate_up_proj.lora_A":
    return (true, layerIdx, mlkGuFused, -1, true)
  of "lora_gu_B", "gate_up_proj.lora_B":
    return (true, layerIdx, mlkGuFused, -1, false)
  of "lora_down_A", "down_proj.lora_A":
    return (true, layerIdx, mlkDown, -1, true)
  of "lora_down_B", "down_proj.lora_B":
    return (true, layerIdx, mlkDown, -1, false)
  of "lora_gate_A", "gate_proj.lora_A":
    return (true, layerIdx, mlkGate, -1, true)
  of "lora_gate_B", "gate_proj.lora_B":
    return (true, layerIdx, mlkGate, -1, false)
  of "lora_up_A", "up_proj.lora_A":
    return (true, layerIdx, mlkUp, -1, true)
  of "lora_up_B", "up_proj.lora_B":
    return (true, layerIdx, mlkUp, -1, false)
  else:
    # Check per-expert 2D format: "{e}.{gate_proj|up_proj|down_proj|gate_up_proj}.lora_{A|B}"
    let dotExp = tail.find('.')
    if dotExp <= 0:
      return
    var expIdx: int
    try:
      expIdx = parseInt(tail[0 ..< dotExp])
    except ValueError:
      return
    let sub = tail[dotExp + 1 .. ^1]
    case sub
    of "gate_up_proj.lora_A": return (true, layerIdx, mlkGuFused, expIdx, true)
    of "gate_up_proj.lora_B": return (true, layerIdx, mlkGuFused, expIdx, false)
    of "gate_proj.lora_A": return (true, layerIdx, mlkGate, expIdx, true)
    of "gate_proj.lora_B": return (true, layerIdx, mlkGate, expIdx, false)
    of "up_proj.lora_A": return (true, layerIdx, mlkUp, expIdx, true)
    of "up_proj.lora_B": return (true, layerIdx, mlkUp, expIdx, false)
    of "down_proj.lora_A": return (true, layerIdx, mlkDown, expIdx, true)
    of "down_proj.lora_B": return (true, layerIdx, mlkDown, expIdx, false)
    else:
      return

proc packF16(src: seq[float32]): seq[uint16] =
  ## Pack a float32 tensor into IEEE 754 FP16 (uint16) for halved GPU bandwidth and VRAM.
  result = newSeq[uint16](src.len)
  for i in 0 ..< src.len:
    result[i] = quant.floatToHalf(src[i])

proc transposePackF16(src: seq[float32], rows, cols: int): seq[uint16] =
  ## Transpose a [rows, cols] row-major float32 matrix into [cols, rows] FP16 (uint16).
  result = newSeq[uint16](rows * cols)
  for r in 0 ..< rows:
    let rOff = r * cols
    for c in 0 ..< cols:
      result[c * rows + r] = quant.floatToHalf(src[rOff + c])

proc reorderVHeadsRows*(src: seq[float32], rows, cols, rowOffset, nKHeads, nVPerK, headDim: int): seq[float32] =
  ## Reorder V-head rows [rowOffset ..< rowOffset + nKHeads*nVPerK*headDim] from HF grouped
  ## order [G0_v0..v{r-1}, G1_v0..v{r-1}, ...] into llama.cpp tiled order [G0_v0, G1_v0, ...].
  result = src
  let vRows = nKHeads * nVPerK * headDim
  if rowOffset < 0 or rowOffset + vRows > rows:
    return
  for v in 0 ..< nVPerK:
    for k in 0 ..< nKHeads:
      let srcHeadRow = rowOffset + (k * nVPerK + v) * headDim
      let dstHeadRow = rowOffset + (v * nKHeads + k) * headDim
      for d in 0 ..< headDim:
        let sOff = (srcHeadRow + d) * cols
        let dOff = (dstHeadRow + d) * cols
        for c in 0 ..< cols:
          result[dOff + c] = src[sOff + c]

proc reorderVHeadsCols*(src: seq[float32], rows, cols, nKHeads, nVPerK, headDim: int): seq[float32] =
  ## Reorder V-head columns of a [rows, cols] matrix from HF grouped order into llama.cpp tiled order.
  result = newSeq[float32](src.len)
  let vCols = nKHeads * nVPerK * headDim
  if vCols != cols:
    return src
  for r in 0 ..< rows:
    let rOff = r * cols
    for v in 0 ..< nVPerK:
      for k in 0 ..< nKHeads:
        let srcCol = (k * nVPerK + v) * headDim
        let dstCol = (v * nKHeads + k) * headDim
        for d in 0 ..< headDim:
          result[rOff + dstCol + d] = src[rOff + srcCol + d]

proc applyDeltaNetLoraReorder(hp: HParams, modPath: string, aF32, bF32: var seq[float32],
                              inDim, outDim, rank: int) =
  ## Permute HF PEFT DeltaNet LoRA A/B weights to match llama.cpp's tiled V-head GGUF layout.
  let nKHeads = hp.ssmGroupCount
  let nVHeads = hp.ssmDtRank
  if nKHeads <= 0 or nVHeads <= 0 or nKHeads == nVHeads or (nVHeads mod nKHeads) != 0:
    return
  let nVPerK = nVHeads div nKHeads
  let headKDim = hp.ssmStateSize
  let headVDim = if hp.ssmInnerSize > 0 and (hp.ssmInnerSize mod nVHeads) == 0:
    hp.ssmInnerSize div nVHeads
  else:
    headKDim
  case modPath
  of "linear_attn.in_proj_qkv":
    let qkDim = 2 * nKHeads * headKDim
    if qkDim + nVHeads * headVDim == outDim:
      bF32 = reorderVHeadsRows(bF32, outDim, rank, qkDim, nKHeads, nVPerK, headVDim)
  of "linear_attn.in_proj_z":
    if nVHeads * headVDim == outDim:
      bF32 = reorderVHeadsRows(bF32, outDim, rank, 0, nKHeads, nVPerK, headVDim)
  of "linear_attn.in_proj_a", "linear_attn.in_proj_b":
    if nVHeads == outDim:
      bF32 = reorderVHeadsRows(bF32, outDim, rank, 0, nKHeads, nVPerK, 1)
  of "linear_attn.out_proj":
    if nVHeads * headVDim == inDim:
      aF32 = reorderVHeadsCols(aF32, rank, inDim, nKHeads, nVPerK, headVDim)
  else:
    discard

proc loadLoraAdapter*(engine: var HippoEngine, hp: HParams, path: string,
                      userScale: float32 = 1.0'f32, adapterName = "") =
  ## Load one or more ('+'-delimited soup) PEFT SafeTensors LoRA adapters onto GPU without reloading base weights.
  if engine.ws.initialized:
    hippoStreamSynchronize(engine.ws.stream)
  invalidateDecodeGraph(engine)

  let specs = parseLoraSpecs(path)
  if specs.len == 0:
    raise newException(ValueError, &"No valid LoRA adapter path in spec: {path}")

  type
    PairKey = tuple[layerIdx: int, modPath: string]
    LoraComponent = object
      aF32: seq[float32]
      bF32: seq[float32]
      inDim: int
      outDim: int
      rank: int
      effScale: float32

    MoePairKey = tuple[layerIdx: int, kind: MoeLoraKind, expertIdx: int]
    MoeBankKey = tuple[layerIdx: int, isDown: bool]
    MoeLoraComponent = object
      aF32: seq[float32]
      bF32: seq[float32]
      nExperts: int
      inDim: int
      outDim: int        # full target outDim: 2*I for Gu, H for Down
      rowOffset: int     # 0 for GuFused/Gate/Down, I for Up
      sliceOutDim: int   # 2*I for GuFused, I for Gate/Up, H for Down
      expertIdx: int     # -1 for 3D [E, ...], >=0 for single-expert 2D
      rank: int
      effScale: float32

  var grouped = initTable[PairKey, seq[LoraComponent]]()
  var moeGrouped = initTable[MoeBankKey, seq[MoeLoraComponent]]()
  var firstAlpha = 0.0'f32
  var unmatched: seq[string]

  for specIdx, spec in specs:
    let loraFiles = resolveLoraFiles(spec.path)
    for fileIdx, wf in loraFiles:
      let (weightsPath, configPath) = wf
      let cfg = loadLoraConfig(configPath)
      if specIdx == 0 and fileIdx == 0:
        firstAlpha = if cfg.loraAlpha > 0.0'f32: cfg.loraAlpha else: cfg.moeLoraAlpha
      var sf = openSafeTensors(weightsPath)
      defer: sf.close()

      var aInfos = initTable[PairKey, SafeTensorInfo]()
      var bInfos = initTable[PairKey, SafeTensorInfo]()
      var moeAInfos = initTable[MoePairKey, SafeTensorInfo]()
      var moeBInfos = initTable[MoePairKey, SafeTensorInfo]()
      for name, info in sf.tensors.pairs:
        let moeParsed = parseMoeLoraKey(name)
        if moeParsed.ok:
          let mpk: MoePairKey = (moeParsed.layerIdx, moeParsed.kind, moeParsed.expertIdx)
          if moeParsed.isA:
            moeAInfos[mpk] = info
          else:
            moeBInfos[mpk] = info
          continue
        let parsed = parsePeftLoraKey(name)
        if not parsed.ok:
          continue
        let pk: PairKey = (parsed.layerIdx, parsed.modulePath)
        if parsed.isA:
          aInfos[pk] = info
        else:
          bInfos[pk] = info

      for pk, aInfo in aInfos.pairs:
        if not bInfos.hasKey(pk):
          raise newException(ValueError, &"LoRA missing lora_B for layer {pk.layerIdx} {pk.modPath}")
        let bInfo = bInfos[pk]
        if aInfo.shape.len != 2 or bInfo.shape.len != 2:
          raise newException(ValueError, &"LoRA tensor must be 2D: {aInfo.name}")
        let rank = aInfo.shape[0]
        let inDim = aInfo.shape[1]
        let outDim = bInfo.shape[0]
        if bInfo.shape[1] != rank:
          raise newException(ValueError, &"LoRA rank mismatch for {aInfo.name}: A={aInfo.shape}, B={bInfo.shape}")
        if pk.layerIdx < 0 or pk.layerIdx >= hp.nLayer:
          continue

        let lw = engine.weights.layers[pk.layerIdx]
        var expectedIn = 0
        var expectedOut = 0
        case pk.modPath
        of "self_attn.q_proj":
          expectedIn = lw.wq.nCols; expectedOut = lw.wq.nRows
        of "self_attn.k_proj":
          expectedIn = lw.wk.nCols; expectedOut = lw.wk.nRows
        of "self_attn.v_proj":
          expectedIn = lw.wv.nCols; expectedOut = lw.wv.nRows
        of "self_attn.o_proj":
          expectedIn = lw.wo.nCols; expectedOut = lw.wo.nRows
        of "linear_attn.in_proj_qkv":
          if lw.wqkvGate.buf.devPtr != nil:
            expectedIn = lw.wqkvGate.nCols
            expectedOut = 2 * hp.ssmGroupCount * hp.ssmStateSize + hp.ssmInnerSize
          else:
            expectedIn = lw.wqkv.nCols; expectedOut = lw.wqkv.nRows
        of "linear_attn.in_proj_z":
          if lw.wqkvGate.buf.devPtr != nil:
            expectedIn = lw.wqkvGate.nCols
            expectedOut = hp.ssmInnerSize
          else:
            expectedIn = lw.ssmGate.nCols; expectedOut = lw.ssmGate.nRows
        of "linear_attn.in_proj_a":
          if lw.ssmBetaAlpha.buf.devPtr != nil:
            expectedIn = lw.ssmBetaAlpha.nCols; expectedOut = hp.ssmDtRank
          else:
            expectedIn = lw.ssmAlpha.nCols; expectedOut = lw.ssmAlpha.nRows
        of "linear_attn.in_proj_b":
          if lw.ssmBetaAlpha.buf.devPtr != nil:
            expectedIn = lw.ssmBetaAlpha.nCols; expectedOut = hp.ssmDtRank
          else:
            expectedIn = lw.ssmBeta.nCols; expectedOut = lw.ssmBeta.nRows
        of "linear_attn.out_proj":
          expectedIn = lw.ssmOut.nCols; expectedOut = lw.ssmOut.nRows
        of "mlp.shared_expert.gate_proj":
          expectedIn = lw.moeShGate.nCols; expectedOut = lw.moeShGate.nRows
        of "mlp.shared_expert.up_proj":
          expectedIn = lw.moeShUp.nCols; expectedOut = lw.moeShUp.nRows
        of "mlp.shared_expert.down_proj":
          expectedIn = lw.moeShDown.nCols; expectedOut = lw.moeShDown.nRows
        of "mlp.gate_proj":
          expectedIn = lw.wGate.nCols; expectedOut = lw.wGate.nRows
        of "mlp.up_proj":
          expectedIn = lw.wUp.nCols; expectedOut = lw.wUp.nRows
        of "mlp.down_proj":
          expectedIn = lw.wDown.nCols; expectedOut = lw.wDown.nRows
        else:
          unmatched.add(pk.modPath)
          continue

        if expectedIn != inDim or expectedOut != outDim:
          raise newException(ValueError,
            &"LoRA shape mismatch at layer {pk.layerIdx} {pk.modPath}: adapter=[{outDim}, {inDim}], model=[{expectedOut}, {expectedIn}]")

        var aF32 = sf.readTensorF32(aInfo)
        var bF32 = sf.readTensorF32(bInfo)
        applyDeltaNetLoraReorder(hp, pk.modPath, aF32, bF32, inDim, outDim, rank)
        let effScale = loraEffectiveScale(cfg, rank, spec.scale * userScale)
        grouped.mgetOrPut(pk, @[]).add(LoraComponent(
          aF32: aF32,
          bF32: bF32,
          inDim: inDim,
          outDim: outDim,
          rank: rank,
          effScale: effScale,
        ))

      # Process routed-MoE expert LoRA tensors (3D grouped or per-expert 2D).
      for mpk, aInfo in moeAInfos.pairs:
        if not moeBInfos.hasKey(mpk):
          raise newException(ValueError, &"MoE LoRA missing B tensor for layer {mpk.layerIdx} ({mpk.kind})")
        if mpk.layerIdx < 0 or mpk.layerIdx >= hp.nLayer:
          continue
        let lw = engine.weights.layers[mpk.layerIdx]
        if lw.moeGateExps.buf.devPtr == nil or lw.moeDownExps.buf.devPtr == nil:
          unmatched.add(aInfo.name)
          continue
        let bInfo = moeBInfos[mpk]
        let nExp = lw.moeGateExps.nSlices
        let hDim = lw.moeGateExps.nCols
        let iDim = lw.moeGateExps.nRows
        let isDown = mpk.kind == mlkDown
        let expectedIn = if isDown: iDim else: hDim
        let expectedSliceOut = case mpk.kind
          of mlkGuFused: 2 * iDim
          of mlkGate, mlkUp: iDim
          of mlkDown: hDim
          of mlkNone: 0
        let fullOutDim = if isDown: hDim else: 2 * iDim
        let rowOffset = if mpk.kind == mlkUp: iDim else: 0

        var rank, inDim, sliceOut: int
        if mpk.expertIdx < 0:
          if aInfo.shape.len != 3 or bInfo.shape.len != 3:
            raise newException(ValueError, &"Grouped MoE LoRA tensor must be 3D: {aInfo.name} ({aInfo.shape})")
          if aInfo.shape[0] != nExp or bInfo.shape[0] != nExp:
            raise newException(ValueError, &"MoE LoRA expert count mismatch for {aInfo.name}: adapter={aInfo.shape[0]}, model={nExp}")
          rank = aInfo.shape[1]
          inDim = aInfo.shape[2]
          sliceOut = bInfo.shape[1]
          if bInfo.shape[2] != rank:
            raise newException(ValueError, &"MoE LoRA rank mismatch for {aInfo.name}: A={aInfo.shape}, B={bInfo.shape}")
        else:
          if mpk.expertIdx < 0 or mpk.expertIdx >= nExp:
            raise newException(ValueError, &"MoE LoRA expert index {mpk.expertIdx} out of range 0..<{nExp}")
          if aInfo.shape.len != 2 or bInfo.shape.len != 2:
            raise newException(ValueError, &"Per-expert MoE LoRA tensor must be 2D: {aInfo.name} ({aInfo.shape})")
          rank = aInfo.shape[0]
          inDim = aInfo.shape[1]
          sliceOut = bInfo.shape[0]
          if bInfo.shape[1] != rank:
            raise newException(ValueError, &"MoE LoRA rank mismatch for {aInfo.name}: A={aInfo.shape}, B={bInfo.shape}")

        if inDim != expectedIn or sliceOut != expectedSliceOut:
          raise newException(ValueError,
            &"MoE LoRA shape mismatch at layer {mpk.layerIdx} ({mpk.kind}): adapter=[{sliceOut}, {inDim}], model=[{expectedSliceOut}, {expectedIn}]")

        let aF32 = sf.readTensorF32(aInfo)
        let bF32 = sf.readTensorF32(bInfo)
        let effScale = loraMoeEffectiveScale(cfg, rank, spec.scale * userScale)
        let bk: MoeBankKey = (mpk.layerIdx, isDown)
        moeGrouped.mgetOrPut(bk, @[]).add(MoeLoraComponent(
          aF32: aF32,
          bF32: bF32,
          nExperts: nExp,
          inDim: inDim,
          outDim: fullOutDim,
          rowOffset: rowOffset,
          sliceOutDim: sliceOut,
          expertIdx: mpk.expertIdx,
          rank: rank,
          effScale: effScale,
        ))

  var adapter = GpuLoraAdapter(
    active: false,
    name: if adapterName.len > 0: adapterName else: extractFilename(specs[0].path.strip(trailing = true, chars = {'/'})),
    path: path,
    userScale: userScale,
    alpha: firstAlpha,
    maxRank: 0,
    pairCount: 0,
    layers: newSeq[GpuLayerLora](hp.nLayer),
  )

  for pk, comps in grouped.pairs:
    let inDim = comps[0].inDim
    let outDim = comps[0].outDim
    var totalRank = 0
    for c in comps:
      totalRank += c.rank

    var aHost: seq[uint16]
    var bTHost: seq[uint16]
    var pairScale: float32
    if comps.len == 1:
      aHost = packF16(comps[0].aF32)
      bTHost = transposePackF16(comps[0].bF32, outDim, totalRank)
      pairScale = comps[0].effScale
    else:
      # Exact multi-LoRA soup: sum_i (s_i * B_i @ A_i) == [s_1*B_1 | s_2*B_2 ...] @ [A_1; A_2 ...]
      aHost = newSeq[uint16](totalRank * inDim)
      bTHost = newSeq[uint16](totalRank * outDim)
      var rCursor = 0
      for c in comps:
        for r in 0 ..< c.rank:
          let srcAOff = r * inDim
          let dstAOff = (rCursor + r) * inDim
          for col in 0 ..< inDim:
            aHost[dstAOff + col] = quant.floatToHalf(c.aF32[srcAOff + col])
        for o in 0 ..< outDim:
          let srcBOff = o * c.rank
          for r in 0 ..< c.rank:
            bTHost[(rCursor + r) * outDim + o] = quant.floatToHalf(c.bF32[srcBOff + r] * c.effScale)
        rCursor += c.rank
      pairScale = 1.0'f32

    let pair = GpuLoraPair(
      a: uploadGpuBuf(unsafeAddr aHost[0], aHost.len * sizeof(uint16)),
      bT: uploadGpuBuf(unsafeAddr bTHost[0], bTHost.len * sizeof(uint16)),
      inDim: inDim,
      outDim: outDim,
      rank: totalRank,
      scale: pairScale,
    )

    if totalRank > adapter.maxRank:
      adapter.maxRank = totalRank
    inc adapter.pairCount

    case pk.modPath
    of "self_attn.q_proj": adapter.layers[pk.layerIdx].wq = pair
    of "self_attn.k_proj": adapter.layers[pk.layerIdx].wk = pair
    of "self_attn.v_proj": adapter.layers[pk.layerIdx].wv = pair
    of "self_attn.o_proj": adapter.layers[pk.layerIdx].wo = pair
    of "linear_attn.in_proj_qkv": adapter.layers[pk.layerIdx].wqkv = pair
    of "linear_attn.in_proj_z": adapter.layers[pk.layerIdx].ssmGate = pair
    of "linear_attn.in_proj_a":
      adapter.layers[pk.layerIdx].ssmAlpha = pair
      adapter.layers[pk.layerIdx].hasSsmBaLora = true
    of "linear_attn.in_proj_b":
      adapter.layers[pk.layerIdx].ssmBeta = pair
      adapter.layers[pk.layerIdx].hasSsmBaLora = true
    of "linear_attn.out_proj": adapter.layers[pk.layerIdx].ssmOut = pair
    of "mlp.shared_expert.gate_proj":
      adapter.layers[pk.layerIdx].moeShGate = pair
      adapter.layers[pk.layerIdx].hasSharedLora = true
    of "mlp.shared_expert.up_proj":
      adapter.layers[pk.layerIdx].moeShUp = pair
      adapter.layers[pk.layerIdx].hasSharedLora = true
    of "mlp.shared_expert.down_proj":
      adapter.layers[pk.layerIdx].moeShDown = pair
      adapter.layers[pk.layerIdx].hasSharedLora = true
    of "mlp.gate_proj": adapter.layers[pk.layerIdx].wGate = pair
    of "mlp.up_proj": adapter.layers[pk.layerIdx].wUp = pair
    of "mlp.down_proj": adapter.layers[pk.layerIdx].wDown = pair
    else: discard

  # Pack and upload routed-MoE expert LoRA banks ([nExperts, totalRank, inDim] & [nExperts, totalRank, outDim] FP16).
  for bk, comps in moeGrouped.pairs:
    let nExp = comps[0].nExperts
    let inDim = comps[0].inDim
    let outDim = comps[0].outDim
    # Per-expert 2D components targeting the same (rowOffset) share rank slots across distinct experts.
    var perExpertRanks = newSeq[int](nExp)
    var sharedRankBase = 0
    for c in comps:
      if c.expertIdx < 0:
        sharedRankBase += c.rank
      else:
        perExpertRanks[c.expertIdx] += c.rank
    var maxPerExpRank = 0
    for r in perExpertRanks:
      if r > maxPerExpRank: maxPerExpRank = r
    let totalRank = sharedRankBase + maxPerExpRank

    var aHost = newSeq[uint16](nExp * totalRank * inDim)
    var bTHost = newSeq[uint16](nExp * totalRank * outDim)
    let singleDirect = comps.len == 1 and comps[0].expertIdx < 0
    let bankScale = if singleDirect: comps[0].effScale else: 1.0'f32

    var sharedCursor = 0
    var expCursors = newSeq[int](nExp)
    for e in 0 ..< nExp:
      expCursors[e] = sharedRankBase

    for c in comps:
      let scaleMul = if singleDirect: 1.0'f32 else: c.effScale
      if c.expertIdx < 0:
        for e in 0 ..< nExp:
          let aSrcExp = e * c.rank * inDim
          let aDstExp = e * totalRank * inDim
          for r in 0 ..< c.rank:
            let srcOff = aSrcExp + r * inDim
            let dstOff = aDstExp + (sharedCursor + r) * inDim
            for col in 0 ..< inDim:
              aHost[dstOff + col] = quant.floatToHalf(c.aF32[srcOff + col])
          let bSrcExp = e * c.sliceOutDim * c.rank
          let bDstExp = e * totalRank * outDim
          for o in 0 ..< c.sliceOutDim:
            let srcOff = bSrcExp + o * c.rank
            let dstCol = c.rowOffset + o
            for r in 0 ..< c.rank:
              bTHost[bDstExp + (sharedCursor + r) * outDim + dstCol] =
                quant.floatToHalf(c.bF32[srcOff + r] * scaleMul)
        sharedCursor += c.rank
      else:
        let e = c.expertIdx
        let rStart = expCursors[e]
        let aDstExp = e * totalRank * inDim
        for r in 0 ..< c.rank:
          let srcOff = r * inDim
          let dstOff = aDstExp + (rStart + r) * inDim
          for col in 0 ..< inDim:
            aHost[dstOff + col] = quant.floatToHalf(c.aF32[srcOff + col])
        let bDstExp = e * totalRank * outDim
        for o in 0 ..< c.sliceOutDim:
          let srcOff = o * c.rank
          let dstCol = c.rowOffset + o
          for r in 0 ..< c.rank:
            bTHost[bDstExp + (rStart + r) * outDim + dstCol] =
              quant.floatToHalf(c.bF32[srcOff + r] * scaleMul)
        expCursors[e] += c.rank

    let bank = GpuMoeLoraBank(
      a: uploadGpuBuf(unsafeAddr aHost[0], aHost.len * sizeof(uint16)),
      bT: uploadGpuBuf(unsafeAddr bTHost[0], bTHost.len * sizeof(uint16)),
      nExperts: nExp,
      inDim: inDim,
      outDim: outDim,
      rank: totalRank,
      scale: bankScale,
    )
    if totalRank > adapter.maxRank:
      adapter.maxRank = totalRank
    inc adapter.pairCount
    if bk.isDown:
      adapter.layers[bk.layerIdx].moeDown = bank
    else:
      adapter.layers[bk.layerIdx].moeGu = bank
    adapter.layers[bk.layerIdx].hasMoeLora = true

  if adapter.pairCount == 0:
    raise newException(ValueError, &"No compatible LoRA pairs found in {path} (unmatched: {unmatched.len})")

  adapter.active = true
  let loraMaxPairs = max(PrefillChunkSize, 256) * max(hp.nExpertsUsed, 4)
  let neededTmpBytes = loraMaxPairs * max(adapter.maxRank, 64) * sizeof(float32)
  ensureGpuBuf(engine.ws.loraTmp, neededTmpBytes)
  var maxMoeGuOut = 0
  for l in 0 ..< adapter.layers.len:
    if adapter.layers[l].moeGu.rank > 0 and adapter.layers[l].moeGu.outDim > maxMoeGuOut:
      maxMoeGuOut = adapter.layers[l].moeGu.outDim
  if maxMoeGuOut > 0:
    ensureGpuBuf(engine.ws.scratch2, loraMaxPairs * maxMoeGuOut * sizeof(float32))
  engine.lora = adapter
  clearPrefixCache(engine)

proc maybeLoraAdd(engine: HippoEngine, y, x: pointer, pair: GpuLoraPair, seqLen: int,
                  xIsFp16 = false, yIsFp16 = false) {.inline.} =
  ## Apply a LoRA delta in-place if the pair is populated.
  if pair.rank > 0 and pair.a.devPtr != nil and pair.scale != 0.0'f32:
    withStage(psTrunkLora, engine.ws.stream):
      gpuLoraAdd(y, engine.ws.loraTmp.devPtr, x, pair.a.devPtr, pair.bT.devPtr,
                 pair.inDim, pair.outDim, pair.rank, seqLen, pair.scale, engine.ws.stream,
                 xIsFp16 = xIsFp16, yIsFp16 = yIsFp16)

proc maybeLoraAddDual(engine: HippoEngine, y0, y1, x: pointer, p0, p1: GpuLoraPair,
                      seqLen: int, xIsFp16 = false, yIsFp16 = false) {.inline.} =
  ## Apply up to two shared-input LoRA deltas in-place in 2 kernel launches total.
  let a0 = p0.rank > 0 and p0.a.devPtr != nil and p0.scale != 0.0'f32
  let a1 = p1.rank > 0 and p1.a.devPtr != nil and p1.scale != 0.0'f32
  if a0 and a1:
    withStage(psTrunkLora, engine.ws.stream):
      gpuLoraAddDual(y0, y1, engine.ws.loraTmp.devPtr, x,
                     p0.a.devPtr, p0.bT.devPtr, p1.a.devPtr, p1.bT.devPtr,
                     p0.inDim, p0.outDim, p1.outDim, p0.rank, p1.rank, seqLen,
                     p0.scale, p1.scale, xIsFp16 = xIsFp16, yIsFp16 = yIsFp16,
                     stream = engine.ws.stream)
  elif a0:
    maybeLoraAdd(engine, y0, x, p0, seqLen, xIsFp16 = xIsFp16, yIsFp16 = yIsFp16)
  elif a1:
    maybeLoraAdd(engine, y1, x, p1, seqLen, xIsFp16 = xIsFp16, yIsFp16 = yIsFp16)

proc maybeLoraAddTriple(engine: HippoEngine, y0, y1, y2, x: pointer,
                        p0, p1, p2: GpuLoraPair, seqLen: int, xIsFp16 = false) {.inline.} =
  ## Apply up to three shared-input LoRA deltas in-place in 2 kernel launches total.
  let a0 = p0.rank > 0 and p0.a.devPtr != nil and p0.scale != 0.0'f32
  let a1 = p1.rank > 0 and p1.a.devPtr != nil and p1.scale != 0.0'f32
  let a2 = p2.rank > 0 and p2.a.devPtr != nil and p2.scale != 0.0'f32
  let cnt = ord(a0) + ord(a1) + ord(a2)
  if cnt >= 2:
    let inD = if a0: p0.inDim elif a1: p1.inDim else: p2.inDim
    withStage(psTrunkLora, engine.ws.stream):
      gpuLoraAddTriple(y0, y1, y2, engine.ws.loraTmp.devPtr, x,
                       (if a0: p0.a.devPtr else: nil), (if a0: p0.bT.devPtr else: nil),
                       (if a1: p1.a.devPtr else: nil), (if a1: p1.bT.devPtr else: nil),
                       (if a2: p2.a.devPtr else: nil), (if a2: p2.bT.devPtr else: nil),
                       inD,
                       (if a0: p0.outDim else: 0), (if a1: p1.outDim else: 0), (if a2: p2.outDim else: 0),
                       (if a0: p0.rank else: 0), (if a1: p1.rank else: 0), (if a2: p2.rank else: 0),
                       seqLen,
                       (if a0: p0.scale else: 0.0'f32), (if a1: p1.scale else: 0.0'f32), (if a2: p2.scale else: 0.0'f32),
                       xIsFp16 = xIsFp16, stream = engine.ws.stream)
  elif a0:
    maybeLoraAdd(engine, y0, x, p0, seqLen, xIsFp16 = xIsFp16)
  elif a1:
    maybeLoraAdd(engine, y1, x, p1, seqLen, xIsFp16 = xIsFp16)
  elif a2:
    maybeLoraAdd(engine, y2, x, p2, seqLen, xIsFp16 = xIsFp16)

proc maybeLoraAddQuad(engine: HippoEngine, y0, y1, y2, y3, x: pointer,
                      p0, p1, p2, p3: GpuLoraPair, seqLen: int, xIsFp16 = false,
                      baRawPacked: pointer = nil, dtBias: pointer = nil, ssmA: pointer = nil) {.inline.} =
  ## Opt #167/#175: Apply up to four shared-input LoRA deltas in-place in 2 kernel launches total (optional fused BA split + DeltaNetGate).
  let a0 = p0.rank > 0 and p0.a.devPtr != nil and p0.scale != 0.0'f32
  let a1 = p1.rank > 0 and p1.a.devPtr != nil and p1.scale != 0.0'f32
  let a2 = p2.rank > 0 and p2.a.devPtr != nil and p2.scale != 0.0'f32
  let a3 = p3.rank > 0 and p3.a.devPtr != nil and p3.scale != 0.0'f32
  let cnt = ord(a0) + ord(a1) + ord(a2) + ord(a3)
  if cnt >= 2:
    let inD = if a0: p0.inDim elif a1: p1.inDim elif a2: p2.inDim else: p3.inDim
    withStage(psTrunkLora, engine.ws.stream):
      gpuLoraAddQuad(y0, y1, y2, y3, engine.ws.loraTmp.devPtr, x,
                     (if a0: p0.a.devPtr else: nil), (if a0: p0.bT.devPtr else: nil),
                     (if a1: p1.a.devPtr else: nil), (if a1: p1.bT.devPtr else: nil),
                     (if a2: p2.a.devPtr else: nil), (if a2: p2.bT.devPtr else: nil),
                     (if a3: p3.a.devPtr else: nil), (if a3: p3.bT.devPtr else: nil),
                     inD,
                     (if a0: p0.outDim else: 0), (if a1: p1.outDim else: 0),
                     (if a2: p2.outDim else: 0), (if a3: p3.outDim else: 0),
                     (if a0: p0.rank else: 0), (if a1: p1.rank else: 0),
                     (if a2: p2.rank else: 0), (if a3: p3.rank else: 0),
                     seqLen,
                     (if a0: p0.scale else: 0.0'f32), (if a1: p1.scale else: 0.0'f32),
                     (if a2: p2.scale else: 0.0'f32), (if a3: p3.scale else: 0.0'f32),
                     xIsFp16 = xIsFp16, stream = engine.ws.stream,
                     baRawPacked = baRawPacked, dtBias = dtBias, ssmA = ssmA)
  elif a0:
    maybeLoraAdd(engine, y0, x, p0, seqLen, xIsFp16 = xIsFp16)
  elif a1:
    maybeLoraAdd(engine, y1, x, p1, seqLen, xIsFp16 = xIsFp16)
  elif a2:
    maybeLoraAdd(engine, y2, x, p2, seqLen, xIsFp16 = xIsFp16)
  elif a3:
    maybeLoraAdd(engine, y3, x, p3, seqLen, xIsFp16 = xIsFp16)

when defined(posix):
  {.passL: "-lpthread".}
  type
    PlePthreadT {.importc: "pthread_t", header: "<pthread.h>".} = culong
    PlePthreadFn = proc(arg: pointer): pointer {.cdecl.}
  proc plePthreadCreate(t: ptr PlePthreadT, attr: pointer, fn: PlePthreadFn,
                        arg: pointer): cint {.importc: "pthread_create", header: "<pthread.h>".}
  proc plePthreadJoin(t: PlePthreadT, ret: ptr pointer): cint {.importc: "pthread_join", header: "<pthread.h>".}

type
  PleLookupRangeArg = object
    tStart, tEnd, startPos: int
    nGram, perGram, headDim, flatDim, rowBytes: int
    elemType: int32
    eos: int32
    scale: float32
    tblPtr: ptr UncheckedArray[byte]
    tokensPtr: ptr UncheckedArray[int32]
    prevPtr: ptr UncheckedArray[int32]
    multsPtr: ptr UncheckedArray[uint64]
    vocabSizesPtr: ptr UncheckedArray[uint64]
    offsetsPtr: ptr UncheckedArray[uint64]
    dstBuf: ptr UncheckedArray[float32]
    dstBuf16: ptr UncheckedArray[uint16]

proc pleLookupRangeWorker(argPtr: pointer): pointer {.cdecl.} =
  ## Hash n-gram token windows, dequantize PLE rows, apply scale, and optionally convert to FP16 for a token subrange.
  let a = cast[ptr PleLookupRangeArg](argPtr)
  var ctxToks: array[16, int64]
  var tmpRow: array[256, float32]
  let sc = a.scale
  let writeF16 = a.dstBuf16 != nil
  for i in a.tStart ..< a.tEnd:
    ctxToks[0] = int64(a.tokensPtr[i])
    var cut = false
    for s in 1 ..< a.nGram:
      let prevPos = a.startPos + i - s
      let t = if cut or prevPos < 0: -1'i32
              elif prevPos < a.startPos: a.prevPtr[prevPos]
              else: a.tokensPtr[prevPos - a.startPos]
      cut = cut or t < 0'i32 or t == a.eos
      ctxToks[s] = if cut: int64(a.eos) else: int64(t)

    for n in 2 .. a.nGram:
      var mixed = uint64(ctxToks[0]) * a.multsPtr[0]
      for j in 1 ..< n:
        mixed = mixed xor (uint64(ctxToks[j]) * a.multsPtr[j])
      let hBase = (n - 2) * a.perGram
      for g in 0 ..< a.perGram:
        let hIdx = hBase + g
        let rowIdx = int((mixed mod a.vocabSizesPtr[hIdx]) + a.offsetsPtr[hIdx])
        let src = cast[ptr UncheckedArray[byte]](addr a.tblPtr[rowIdx * a.rowBytes])
        let elemOff = i * a.flatDim + hIdx * a.headDim
        if writeF16:
          let dstTmp = cast[ptr UncheckedArray[float32]](addr tmpRow[0])
          dequantRowHost(src, dstTmp, a.elemType, a.headDim)
          if sc != 1.0'f32:
            for d in 0 ..< a.headDim:
              a.dstBuf16[elemOff + d] = quant.floatToHalf(tmpRow[d] * sc)
          else:
            for d in 0 ..< a.headDim:
              a.dstBuf16[elemOff + d] = quant.floatToHalf(tmpRow[d])
        else:
          let dst = cast[ptr UncheckedArray[float32]](addr a.dstBuf[elemOff])
          dequantRowHost(src, dst, a.elemType, a.headDim)
          if sc != 1.0'f32:
            for d in 0 ..< a.headDim:
              dst[d] *= sc
  nil

proc pleLookupAndUpload(engine: var HippoEngine, hp: HParams,
                        tokens: openArray[int32], startPos: int, slotIdx = 0,
                        outFp16 = false) =
  ## Hash n-gram token windows on host, dequantize 16 PLE rows per token from mmap (parallel for prefill), and upload.
  if not engine.weights.hasPleTable or tokens.len == 0:
    return
  let seqLen = tokens.len
  let nGram = hp.pleNgramSize
  let perGram = hp.pleHeadsPerNgram
  let nHeads = (nGram - 1) * perGram
  let headDim = engine.weights.pleTableHeadDim
  let rowBytes = engine.weights.pleTableRowBytes
  let flatDim = nHeads * headDim
  let totalElems = seqLen * flatDim
  let useF16 = outFp16 and headDim <= 256
  let copyBytes = totalElems * (if useF16: sizeof(uint16) else: sizeof(float32))
  let needF32 = (copyBytes + sizeof(float32) - 1) div sizeof(float32)
  if engine.hostPleBuf.len < needF32:
    engine.hostPleBuf.setLen(needF32)

  if nGram > 16:
    raise newException(ValueError, "PLE nGram exceeds stack buffer limit")
  if engine.weights.pleTableType notin [GgmlTypeF32, GgmlTypeF16, GgmlTypeBF16,
      GgmlTypeQ5_0, GgmlTypeQ5_1, GgmlTypeQ8_0, GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K,
      GgmlTypeIQ4NL, GgmlTypeIQ4XS]:
    raise newException(ValueError, "unsupported host PLE dequant type: " & $engine.weights.pleTableType)

  let hostSrcPtr = addr engine.hostPleBuf[0]
  let dstF32 = if useF16: nil else: cast[ptr UncheckedArray[float32]](hostSrcPtr)
  let dstF16 = if useF16: cast[ptr UncheckedArray[uint16]](hostSrcPtr) else: nil
  let prevPtr =
    if startPos > 0:
      if slotIdx == 0: cast[ptr UncheckedArray[int32]](addr engine.prevTokens[0])
      else: cast[ptr UncheckedArray[int32]](addr engine.slotPrevTokens[slotIdx][0])
    else: nil
  let baseArg = PleLookupRangeArg(
    tStart: 0,
    tEnd: seqLen,
    startPos: startPos,
    nGram: nGram,
    perGram: perGram,
    headDim: headDim,
    flatDim: flatDim,
    rowBytes: rowBytes,
    elemType: engine.weights.pleTableType,
    eos: hp.pleEosTokenId,
    scale: engine.weights.pleTableScale,
    tblPtr: engine.weights.pleTablePtr,
    tokensPtr: cast[ptr UncheckedArray[int32]](unsafeAddr tokens[0]),
    prevPtr: prevPtr,
    multsPtr: cast[ptr UncheckedArray[uint64]](unsafeAddr hp.pleLayerMultipliers[0]),
    vocabSizesPtr: cast[ptr UncheckedArray[uint64]](unsafeAddr hp.pleHeadVocabSizes[0]),
    offsetsPtr: cast[ptr UncheckedArray[uint64]](unsafeAddr hp.pleHeadOffsets[0]),
    dstBuf: dstF32,
    dstBuf16: dstF16,
  )

  when defined(posix):
    const MaxPleThreads = 8
    if seqLen >= 64:
      let nWorkers = min(MaxPleThreads, (seqLen + 15) div 16)
      let chunk = (seqLen + nWorkers - 1) div nWorkers
      var threads: array[MaxPleThreads, PlePthreadT]
      var args: array[MaxPleThreads, PleLookupRangeArg]
      var spawned = 0
      for ti in 0 ..< nWorkers:
        let ts = ti * chunk
        if ts >= seqLen:
          break
        args[ti] = baseArg
        args[ti].tStart = ts
        args[ti].tEnd = min(seqLen, ts + chunk)
        if ti < nWorkers - 1 and args[ti].tEnd < seqLen:
          if plePthreadCreate(addr threads[spawned], nil, pleLookupRangeWorker, addr args[ti]) == 0'i32:
            inc spawned
          else:
            discard pleLookupRangeWorker(addr args[ti])
        else:
          discard pleLookupRangeWorker(addr args[ti])
      for ti in 0 ..< spawned:
        discard plePthreadJoin(threads[ti], nil)
    else:
      var arg0 = baseArg
      discard pleLookupRangeWorker(addr arg0)
  else:
    var arg0 = baseArg
    discard pleLookupRangeWorker(addr arg0)

  hippoMemcpyAsync(engine.ws.pleEmb.devPtr, hostSrcPtr,
                   copyBytes, HippoMemcpyHostToDevice, engine.ws.stream)

proc pleLookupAndUploadBatch(engine: var HippoEngine, hp: HParams,
                             slots: openArray[int32], tokens: openArray[int32]) =
  ## Hash per-slot n-gram token windows on host for a batched decode step and upload PLE embeddings.
  if not engine.weights.hasPleTable:
    return
  let batchSize = tokens.len
  let nGram = hp.pleNgramSize
  let perGram = hp.pleHeadsPerNgram
  let nHeads = (nGram - 1) * perGram
  let headDim = engine.weights.pleTableHeadDim
  let rowBytes = engine.weights.pleTableRowBytes
  let flatDim = nHeads * headDim
  let totalElems = batchSize * flatDim
  if engine.hostPleBuf.len < totalElems:
    engine.hostPleBuf.setLen(totalElems)

  let eos = hp.pleEosTokenId
  let tblPtr = engine.weights.pleTablePtr
  var ctxToks: array[16, int64]
  if nGram > ctxToks.len:
    raise newException(ValueError, "PLE nGram exceeds stack buffer limit")

  for i in 0 ..< batchSize:
    let sl = int(slots[i])
    let histLen = engine.slotPrevTokens[sl].len
    ctxToks[0] = int64(tokens[i])
    var cut = false
    for s in 1 ..< nGram:
      let prevPos = histLen - s
      let t = if cut or prevPos < 0: -1'i32
              else: engine.slotPrevTokens[sl][prevPos]
      cut = cut or t < 0'i32 or t == eos
      ctxToks[s] = if cut: int64(eos) else: int64(t)

    for n in 2 .. nGram:
      var mixed = uint64(ctxToks[0]) * hp.pleLayerMultipliers[0]
      for j in 1 ..< n:
        mixed = mixed xor (uint64(ctxToks[j]) * hp.pleLayerMultipliers[j])
      let hBase = (n - 2) * perGram
      for g in 0 ..< perGram:
        let hIdx = hBase + g
        let rowIdx = int((mixed mod hp.pleHeadVocabSizes[hIdx]) + hp.pleHeadOffsets[hIdx])
        let src = cast[ptr UncheckedArray[byte]](addr tblPtr[rowIdx * rowBytes])
        let dst = cast[ptr UncheckedArray[float32]](addr engine.hostPleBuf[i * flatDim + hIdx * headDim])
        dequantRowHost(src, dst, engine.weights.pleTableType, headDim)

  if engine.weights.pleTableScale != 1.0'f32:
    let sc = engine.weights.pleTableScale
    for idx in 0 ..< totalElems:
      engine.hostPleBuf[idx] *= sc

  hippoMemcpyAsync(engine.ws.pleEmb.devPtr, addr engine.hostPleBuf[0],
                   totalElems * sizeof(float32), HippoMemcpyHostToDevice, engine.ws.stream)

proc pleLookupAndUploadBatchMtp(engine: var HippoEngine, hp: HParams,
                                slots: openArray[int32], verifyToks: openArray[int32],
                                verifyLen: int) =
  ## Hash per-slot n-gram token windows for a batched MTP verify step (B * verifyLen tokens) and upload PLE embeddings.
  if not engine.weights.hasPleTable or slots.len == 0 or verifyLen <= 0:
    return
  let batchSize = slots.len
  let totalToks = batchSize * verifyLen
  let nGram = hp.pleNgramSize
  let perGram = hp.pleHeadsPerNgram
  let nHeads = (nGram - 1) * perGram
  let headDim = engine.weights.pleTableHeadDim
  let rowBytes = engine.weights.pleTableRowBytes
  let flatDim = nHeads * headDim
  let totalElems = totalToks * flatDim
  if engine.hostPleBuf.len < totalElems:
    engine.hostPleBuf.setLen(totalElems)

  let eos = hp.pleEosTokenId
  let tblPtr = engine.weights.pleTablePtr
  var ctxToks: array[16, int64]
  if nGram > ctxToks.len:
    raise newException(ValueError, "PLE nGram exceeds stack buffer limit")

  for b in 0 ..< batchSize:
    let sl = int(slots[b])
    let histLen = engine.slotPrevTokens[sl].len
    let tokBase = b * verifyLen
    for v in 0 ..< verifyLen:
      let outTok = tokBase + v
      ctxToks[0] = int64(verifyToks[outTok])
      var cut = false
      for s in 1 ..< nGram:
        let rel = v - s
        let t =
          if cut: -1'i32
          elif rel >= 0: verifyToks[tokBase + rel]
          else:
            let prevPos = histLen + rel
            if prevPos < 0: -1'i32 else: engine.slotPrevTokens[sl][prevPos]
        cut = cut or t < 0'i32 or t == eos
        ctxToks[s] = if cut: int64(eos) else: int64(t)

      for n in 2 .. nGram:
        var mixed = uint64(ctxToks[0]) * hp.pleLayerMultipliers[0]
        for j in 1 ..< n:
          mixed = mixed xor (uint64(ctxToks[j]) * hp.pleLayerMultipliers[j])
        let hBase = (n - 2) * perGram
        for g in 0 ..< perGram:
          let hIdx = hBase + g
          let rowIdx = int((mixed mod hp.pleHeadVocabSizes[hIdx]) + hp.pleHeadOffsets[hIdx])
          let src = cast[ptr UncheckedArray[byte]](addr tblPtr[rowIdx * rowBytes])
          let dst = cast[ptr UncheckedArray[float32]](addr engine.hostPleBuf[outTok * flatDim + hIdx * headDim])
          dequantRowHost(src, dst, engine.weights.pleTableType, headDim)

  if engine.weights.pleTableScale != 1.0'f32:
    let sc = engine.weights.pleTableScale
    for idx in 0 ..< totalElems:
      engine.hostPleBuf[idx] *= sc

  hippoMemcpyAsync(engine.ws.pleEmb.devPtr, addr engine.hostPleBuf[0],
                   totalElems * sizeof(float32), HippoMemcpyHostToDevice, engine.ws.stream)

proc canUseFp16HcXn(hp: HParams, wDownInject, wDown, wInject, wUp: GpuQuantMatrix,
                    seqLen: int, wantInject: bool, partBufBytes: int): bool =
  ## Return true when HC can keep xn in FP16 across GroupedRmsNorm -> DownInject -> UpGatedMean.
  when HasWmma16:
    if not gpuSupportsWmma16():
      return false
    let hc = hp.hcMult
    let lr = hp.hcLowRank
    let hcDim = hc * hp.nEmb
    if hp.nEmb != 2048 or hc <= 0 or hc > 4 or lr != 256 or (hcDim and 255) != 0:
      return false
    let isTinyFdot2 =
      when declared(wmmaFdot2Dev):
        seqLen >= 2 and seqLen <= 4
      else:
        false
    let isSmallBatch = ((gpuSupportsSmallWmma16() and seqLen >= 5) or (gpuSupportsWmma16() and seqLen >= 9)) and seqLen <= 32
    let isPrefill = seqLen >= PrefillWmmaMinSeq
    if not isTinyFdot2 and not isSmallBatch and not isPrefill:
      return false
    let hasFused = wDownInject.buf.devPtr != nil
    let qDown = if hasFused: wDownInject.qType else: wDown.qType
    let sepInj = not hasFused
    let effWantInj = wantInject and (hasFused or wInject.buf.devPtr != nil)
    let qInj = if effWantInj and sepInj: wInject.qType else: qDown
    if isTinyFdot2:
      if wUp.qType != GgmlTypeQ4K or (lr and 1) != 0:
        return false
      return (qDown == GgmlTypeQ4K and qInj == GgmlTypeQ4K) or
             (qDown == GgmlTypeQ6K and qInj in [GgmlTypeQ4K, GgmlTypeQ6K])
    if isSmallBatch:
      if wUp.qType != GgmlTypeQ4K or qInj != GgmlTypeQ4K or qDown notin [GgmlTypeQ4K, GgmlTypeQ6K]:
        return false
      if effWantInj and ((lr + 63) div 64) < hc:
        return false
    else:
      if wUp.qType notin [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0]:
        return false
      let downOk =
        (qDown == GgmlTypeQ4K and qInj == GgmlTypeQ4K) or
        (qDown == GgmlTypeQ5K and qInj == GgmlTypeQ5K) or
        (qDown == GgmlTypeQ6K and qInj in [GgmlTypeQ4K, GgmlTypeQ6K]) or
        (qDown == GgmlTypeQ8_0 and qInj == GgmlTypeQ8_0)
      if not downOk:
        return false
    let outCols = if effWantInj: lr + hc else: lr
    let sliceBytes = seqLen * outCols * sizeof(float32)
    sliceBytes > 0 and sliceBytes <= partBufBytes
  else:
    discard hp; discard wDownInject; discard wDown; discard wInject; discard wUp
    discard seqLen; discard wantInject; discard partBufBytes
    false

proc runHcMix(engine: var HippoEngine, hcStatePtr: pointer,
              wNorm: GpuBuf, wDownInject, wDown, wInject, wUp: GpuQuantMatrix,
              hp: HParams, seqLen: int, wantInject: bool,
              xnPrecomputed = false, xnIsFp16 = false,
              xFp16Out: pointer = nil, skipF32Out = false): bool {.discardable.} =
  ## Run Hyper-Connections pre-mixer from hcStatePtr into act1 (and optional hcInject / xFp16Out).
  let stream = engine.ws.stream
  let hc = hp.hcMult
  let lr = hp.hcLowRank
  let hcDim = hc * hp.nEmb
  let xn = engine.ws.hcScratch.devPtr
  let s1 = engine.ws.scratch1.devPtr
  let s2 = engine.ws.scratch2.devPtr
  let injPtr = if wantInject: engine.ws.hcInject.devPtr else: nil

  let useFp16Xn = if xnPrecomputed: xnIsFp16
                  else: canUseFp16HcXn(hp, wDownInject, wDown, wInject, wUp, seqLen,
                                       wantInject, engine.ws.scratch1.sizeBytes)
  let useLoFp16 = useFp16Xn and lr >= 256 and (lr and 255) == 0 and
                  ((seqLen >= 128 and
                    wUp.qType in [GgmlTypeQ4K, GgmlTypeQ5K, GgmlTypeQ6K, GgmlTypeQ8_0] and
                    ((hp.nEmb + 63) div 64) * ((seqLen + 127) div 128) >= 64) or
                   (seqLen >= PrefillWmmaMinSeq and hc == 4 and lr == 256 and (hp.nEmb and 15) == 0 and
                    wUp.qType in [GgmlTypeQ4K, GgmlTypeQ6K, GgmlTypeQ8_0] and
                    ((hp.nEmb + 63) div 64) * ((seqLen + 63) div 64) >= 32))
  if not xnPrecomputed:
    gpuHcGroupedRmsNorm(xn, hcStatePtr, wNorm.devPtr, hc, hp.nEmb, seqLen, hp.rmsEps, stream,
                        outFp16 = useFp16Xn)
  if wDownInject.buf.devPtr != nil:
    if wDownInject.qType == GgmlTypeBF16 and not useFp16Xn:
      gpuHcDownInjectSiluBf16(s2, injPtr, xn, wDownInject.buf.devPtr,
                              hcDim, lr, hc, wDownInject.nRows, seqLen, stream)
    elif (not gpuHcDownInjectSiluQuant(s2, injPtr, xn, wDownInject.buf.devPtr, nil,
                                       wDownInject.qType, wDownInject.qType,
                                       hcDim, lr, hc, seqLen, wantInject, false, stream,
                                       xnIsFp16 = useFp16Xn)) and
         not gpuHcDownInjectSiluPrefillWmma(s2, injPtr, s1, xn, wDownInject.buf.devPtr, nil,
                                            wDownInject.qType, wDownInject.qType,
                                            hcDim, lr, hc, seqLen, engine.ws.scratch1.sizeBytes,
                                            wantInject, false, stream, xnIsFp16 = useFp16Xn,
                                            loOutFp16 = useLoFp16):
      gpuLinear(s1, xn, wDownInject, seqLen, stream)
      gpuHcScaleSiluSplit(s2, injPtr, s1, lr, hc, seqLen, stream)
  else:
    if wDown.qType == GgmlTypeBF16 and not useFp16Xn:
      gpuHcDownInjectSiluBf16(s2, nil, xn, wDown.buf.devPtr,
                              hcDim, lr, hc, wDown.nRows, seqLen, stream)
      if wantInject and wInject.buf.devPtr != nil:
        gpuLinear(s1, xn, wInject, seqLen, stream)
        gpuHcScaleSiluSplit(s1, injPtr, s1, 0, hc, seqLen, stream)
    elif (not gpuHcDownInjectSiluQuant(s2, injPtr, xn, wDown.buf.devPtr, wInject.buf.devPtr,
                                       wDown.qType, wInject.qType,
                                       hcDim, lr, hc, seqLen,
                                       wantInject and wInject.buf.devPtr != nil,
                                       true, stream, xnIsFp16 = useFp16Xn)) and
         not gpuHcDownInjectSiluPrefillWmma(s2, injPtr, s1, xn, wDown.buf.devPtr, wInject.buf.devPtr,
                                            wDown.qType, wInject.qType,
                                            hcDim, lr, hc, seqLen, engine.ws.scratch1.sizeBytes,
                                            wantInject and wInject.buf.devPtr != nil,
                                            true, stream, xnIsFp16 = useFp16Xn,
                                            loOutFp16 = useLoFp16):
      gpuLinear(s1, xn, wDown, seqLen, stream)
      gpuHcScaleSiluSplit(s2, nil, s1, lr, hc, seqLen, stream)
      if wantInject and wInject.buf.devPtr != nil:
        gpuLinear(s1, xn, wInject, seqLen, stream)
        gpuHcScaleSiluSplit(s1, injPtr, s1, 0, hc, seqLen, stream)

  if wUp.qType == GgmlTypeBF16 and not useFp16Xn:
    gpuHcUpGatedMeanBf16(engine.ws.act1.devPtr, xn, s2, wUp.buf.devPtr,
                         hc, hp.nEmb, lr, seqLen, stream)
  elif gpuHcUpGatedMeanQuant(engine.ws.act1.devPtr, xn, s2, wUp.buf.devPtr,
                             wUp.qType, hc, hp.nEmb, lr, seqLen, stream,
                             xnIsFp16 = useFp16Xn, xFp16Out = xFp16Out,
                             skipF32Out = skipF32Out, loIsFp16 = useLoFp16):
    result = xFp16Out != nil
  else:
    gpuLinear(s1, s2, wUp, seqLen, stream)
    gpuHcGatedMean(engine.ws.act1.devPtr, xn, s1, hc, hp.nEmb, seqLen, stream)

proc linearMaybeFp16X(dst, xF32, xF16: pointer, w: GpuQuantMatrix, seqLen: int,
                      stream: HippoStream, outIsFp16 = false): bool {.inline, discardable.} =
  ## Run gpuLinear using pre-converted FP16 activations when supported by WMMA, else FP32; returns true if output was written in FP16.
  if xF16 != nil and canLinearWmmaFp16X(w, seqLen):
    gpuLinear(dst, xF16, w, seqLen, stream, xIsFp16 = true, outIsFp16 = outIsFp16)
    return outIsFp16
  else:
    gpuLinear(dst, xF32, w, seqLen, stream)
    return false

proc linearWithTempFp16X(engine: HippoEngine, dst, xF32: pointer, w: GpuQuantMatrix,
                         seqLen: int, stream: HippoStream) {.inline.} =
  ## Convert xF32 to FP16 in ws.xFp16 and run WMMA FP16-X linear when profitable (seqLen >= 64).
  let needBytes = seqLen * w.nCols * sizeof(uint16)
  if canLinearWmmaFp16X(w, seqLen) and engine.ws.xFp16.devPtr != nil and
     engine.ws.xFp16.sizeBytes >= needBytes:
    gpuConvertF32ToF16(engine.ws.xFp16.devPtr, xF32, seqLen * w.nCols, stream)
    gpuLinear(dst, engine.ws.xFp16.devPtr, w, seqLen, stream, xIsFp16 = true)
  else:
    gpuLinear(dst, xF32, w, seqLen, stream)

proc runPleLayer(engine: var HippoEngine, lw: GpuLayer, layerIdx: int,
                 hp: HParams, seqLen: int, saveSnap = false,
                 slotIdx = 0, isBatch = false, pleEmbIsFp16 = false,
                 batchVerifyLen = 1) =
  ## Apply Qwen4 Per-Layer Embedding key/value gating and dilated causal conv1d to hcState.
  let stream = engine.ws.stream
  let hc = hp.hcMult
  let hcDim = hc * hp.nEmb
  let pleSlot = engine.ssm.pleLayerMap[layerIdx]
  let s0 = engine.ws.scratch0.devPtr
  let s1 = engine.ws.scratch1.devPtr
  let s2 = engine.ws.scratch2.devPtr
  let qNorm = engine.ws.hcScratch.devPtr
  let maxSnapSteps = max(engine.ssm.snapMaxSteps, 1)
  let snapPtr = if saveSnap and pleSlot < engine.ssm.pleConvSnap.len:
    if isBatch:
      engine.ssm.pleConvSnap[pleSlot].devPtr
    else:
      cast[pointer](cast[uint](engine.ssm.pleConvSnap[pleSlot].devPtr) +
                    uint(slotIdx * maxSnapSteps * engine.ssm.pleConvSlotBytes))
  else: nil

  let needF16Bytes = seqLen * lw.pleKey.nCols * sizeof(uint16)
  let canFp16Ple = (not isBatch) and seqLen >= PrefillWmmaMinSeq and hp.nEmb == 2048 and
                   hp.pleConvKernel == 4 and snapPtr == nil and
                   canLinearWmmaFp16X(lw.pleKey, seqLen) and
                   canLinearWmmaFp16X(lw.pleValue, seqLen) and
                   lw.pleKey.nCols == lw.pleValue.nCols and
                   (pleEmbIsFp16 or (engine.ws.xFp16.devPtr != nil and
                                     engine.ws.xFp16.sizeBytes >= needF16Bytes))
  if canFp16Ple:
    let x16Ptr = if pleEmbIsFp16: engine.ws.pleEmb.devPtr
                 else:
                   gpuConvertF32ToF16(engine.ws.xFp16.devPtr, engine.ws.pleEmb.devPtr,
                                      seqLen * lw.pleKey.nCols, stream)
                   engine.ws.xFp16.devPtr
    gpuLinear(s0, x16Ptr, lw.pleKey, seqLen, stream, xIsFp16 = true, outIsFp16 = true)
    gpuLinear(s1, x16Ptr, lw.pleValue, seqLen, stream, xIsFp16 = true, outIsFp16 = true)
    gpuPleNormGateNorm(s0, s2, qNorm, s0, engine.ws.hcState.devPtr, s1,
                       lw.pleNormKey.devPtr, lw.pleNormQuery.devPtr, lw.pleNormConv.devPtr,
                       hc, hp.nEmb, seqLen, hp.rmsEps, stream, ioFp16 = true)
    let pleStPtr = slotDevPtr(engine.ssm.pleConvState[pleSlot], slotIdx, engine.ssm.pleConvSlotBytes)
    gpuPleDilatedConvSiluAdd(pleStPtr, engine.ws.hcState.devPtr, s0, s2, lw.pleConv1dW.devPtr,
                             hcDim, hp.pleConvKernel, hp.pleNgramSize, seqLen, stream,
                             snapOut = nil, ioFp16 = true)
    return

  if seqLen >= PrefillWmmaMinSeq and canLinearWmmaFp16X(lw.pleKey, seqLen) and
     canLinearWmmaFp16X(lw.pleValue, seqLen) and lw.pleKey.nCols == lw.pleValue.nCols and
     (pleEmbIsFp16 or (engine.ws.xFp16.devPtr != nil and engine.ws.xFp16.sizeBytes >= needF16Bytes)):
    let x16Ptr = if pleEmbIsFp16: engine.ws.pleEmb.devPtr
                 else:
                   gpuConvertF32ToF16(engine.ws.xFp16.devPtr, engine.ws.pleEmb.devPtr,
                                      seqLen * lw.pleKey.nCols, stream)
                   engine.ws.xFp16.devPtr
    gpuLinear(s0, x16Ptr, lw.pleKey, seqLen, stream, xIsFp16 = true)
    gpuLinear(s1, x16Ptr, lw.pleValue, seqLen, stream, xIsFp16 = true)
  else:
    gpuLinearDual(s0, s1, engine.ws.pleEmb.devPtr, lw.pleKey, lw.pleValue, seqLen, stream)
  gpuPleNormGateNorm(s0, s2, qNorm, s0, engine.ws.hcState.devPtr, s1,
                     lw.pleNormKey.devPtr, lw.pleNormQuery.devPtr, lw.pleNormConv.devPtr,
                     hc, hp.nEmb, seqLen, hp.rmsEps, stream)
  if isBatch:
    let pleSlotElems = int64(engine.ssm.pleConvSlotBytes div sizeof(float32))
    if batchVerifyLen > 1:
      let batchSlots = seqLen div batchVerifyLen
      gpuPleDilatedConvSiluAddBatchedMtp(engine.ssm.pleConvState[pleSlot].devPtr,
                                         engine.ws.hcState.devPtr, s0, s2, lw.pleConv1dW.devPtr,
                                         engine.ws.batchSlotIdBuf.devPtr, pleSlotElems,
                                         hcDim, hp.pleConvKernel, hp.pleNgramSize,
                                         batchSlots, batchVerifyLen, maxSnapSteps, stream,
                                         snapOut = snapPtr)
    else:
      gpuPleDilatedConvSiluAddBatched(engine.ssm.pleConvState[pleSlot].devPtr,
                                      engine.ws.hcState.devPtr, s0, s2, lw.pleConv1dW.devPtr,
                                      engine.ws.batchSlotBuf.devPtr, pleSlotElems,
                                      hcDim, hp.pleConvKernel, hp.pleNgramSize, seqLen, stream)
  else:
    let pleStPtr = slotDevPtr(engine.ssm.pleConvState[pleSlot], slotIdx, engine.ssm.pleConvSlotBytes)
    gpuPleDilatedConvSiluAdd(pleStPtr, engine.ws.hcState.devPtr, s0, s2, lw.pleConv1dW.devPtr,
                             hcDim, hp.pleConvKernel, hp.pleNgramSize, seqLen, stream,
                             snapOut = snapPtr)

proc mropeSections(hp: HParams): tuple[s0, s1, s2: int] {.inline.} =
  ## Return Qwen4 interleaved M-RoPE (t, h, w) pair counts per rotary half-dim.
  if hp.ropeDimSections.len >= 3:
    (int(hp.ropeDimSections[0]), int(hp.ropeDimSections[1]), int(hp.ropeDimSections[2]))
  else:
    let ropeDim = if hp.ropeDim > 0: hp.ropeDim else: hp.headDim
    let half = ropeDim shr 1
    let a = half div 3
    let b = (half - a) div 2
    (half - a - b, a, b)

proc uploadPoolMropePos(engine: var HippoEngine, slot, compressRatio,
                        firstPool, newPools: int) =
  ## Upload 3D M-RoPE positions [3 * newPools] for QSA indexer pool blocks [firstPool ..< firstPool + newPools].
  if newPools <= 0:
    return
  let ropeOff = if slot < engine.slotRopePosOffset.len: engine.slotRopePosOffset[slot] else: 0
  let hasSlotMrope = slot < engine.slotMropeT.len and engine.slotMropeT[slot].len > 0
  var hostPos = newSeq[cint](3 * newPools)
  for i in 0 ..< newPools:
    let firstCell = (firstPool + i) * compressRatio
    if hasSlotMrope and firstCell < engine.slotMropeT[slot].len:
      hostPos[i] = cint(engine.slotMropeT[slot][firstCell])
      hostPos[newPools + i] = cint(engine.slotMropeH[slot][firstCell])
      hostPos[2 * newPools + i] = cint(engine.slotMropeW[slot][firstCell])
    else:
      let p = cint(firstCell + ropeOff)
      hostPos[i] = p
      hostPos[newPools + i] = p
      hostPos[2 * newPools + i] = p
  ensureGpuBuf(engine.ws.qsaPoolMropePosBuf, hostPos.len * sizeof(cint))
  hippoMemcpy(engine.ws.qsaPoolMropePosBuf.devPtr, addr hostPos[0],
              hostPos.len * sizeof(cint), HippoMemcpyHostToDevice)

proc prepareChunkVisionState(engine: var HippoEngine, hp: HParams,
                             vision: VisionPromptInput,
                             chunkStart, chunkLen, slot: int) =
  ## Upload vision embeddings, embMap, and 3D M-RoPE positions for prefill chunk [chunkStart ..< chunkStart+chunkLen].
  engine.activeChunkHasVision = false
  engine.activeChunkHasMrope = false
  if vision.visionKey.len == 0 or chunkLen <= 0:
    return
  if vision.embMap.len >= chunkStart + chunkLen and vision.embeddings.len > 0:
    var hasImgInChunk = false
    var chunkMap = newSeq[cint](chunkLen)
    for i in 0 ..< chunkLen:
      let vIdx = vision.embMap[chunkStart + i]
      chunkMap[i] = cint(vIdx)
      if vIdx >= 0'i32:
        hasImgInChunk = true
    if hasImgInChunk:
      let embBytes = vision.embeddings.len * sizeof(float32)
      ensureGpuBuf(engine.ws.visionEmbsBuf, embBytes)
      hippoMemcpy(engine.ws.visionEmbsBuf.devPtr, unsafeAddr vision.embeddings[0],
                  embBytes, HippoMemcpyHostToDevice)
      ensureGpuBuf(engine.ws.visionEmbMapBuf, chunkLen * sizeof(cint))
      hippoMemcpy(engine.ws.visionEmbMapBuf.devPtr, addr chunkMap[0],
                  chunkLen * sizeof(cint), HippoMemcpyHostToDevice)
      engine.activeChunkHasVision = true

  if vision.mropeT.len >= chunkStart + chunkLen and
     vision.mropeH.len >= chunkStart + chunkLen and
     vision.mropeW.len >= chunkStart + chunkLen:
    var mPos = newSeq[cint](3 * chunkLen)
    for i in 0 ..< chunkLen:
      let idx = chunkStart + i
      mPos[i] = cint(vision.mropeT[idx])
      mPos[chunkLen + i] = cint(vision.mropeH[idx])
      mPos[2 * chunkLen + i] = cint(vision.mropeW[idx])
    ensureGpuBuf(engine.ws.mropePosBuf, mPos.len * sizeof(cint))
    hippoMemcpy(engine.ws.mropePosBuf.devPtr, addr mPos[0],
                mPos.len * sizeof(cint), HippoMemcpyHostToDevice)
    engine.activeChunkHasMrope = true
    if slot < engine.slotMropeT.len:
      let needLen = chunkStart + chunkLen
      if engine.slotMropeT[slot].len < needLen:
        engine.slotMropeT[slot].setLen(needLen)
        engine.slotMropeH[slot].setLen(needLen)
        engine.slotMropeW[slot].setLen(needLen)
      for i in 0 ..< chunkLen:
        let idx = chunkStart + i
        engine.slotMropeT[slot][idx] = vision.mropeT[idx]
        engine.slotMropeH[slot][idx] = vision.mropeH[idx]
        engine.slotMropeW[slot][idx] = vision.mropeW[idx]
  discard hp

proc clearChunkVisionState(engine: var HippoEngine) {.inline.} =
  ## Reset transient per-chunk multimodal prefill flags after chunk execution.
  engine.activeChunkHasVision = false
  engine.activeChunkHasMrope = false

proc runGatedAttention(engine: var HippoEngine, lw: GpuLayer, layerIdx: int,
                       hp: HParams, startPos, seqLen: int, hasQGate: bool,
                       isQwen4 = false, useDevPos = false, useSparse = false,
                       slotIdx = 0, isBatch = false, xFp16Precomputed = false,
                       wantOutFp16 = false, multiTokPerSlot = false,
                       batchVerifyLen = 1): bool {.discardable.} =
  ## Execute full GQA attention (with optional Q+Gate, QK-norm, and Qwen4 QSA indexer) into scratch0; returns true if scratch0 is FP16.
  let stream = engine.ws.stream
  let xNorm = engine.ws.act1.devPtr
  let s0 = engine.ws.scratch0.devPtr
  let s1 = engine.ws.scratch1.devPtr
  let s2 = engine.ws.scratch2.devPtr
  let s3 = engine.ws.scratch3.devPtr
  let posPtr = engine.ws.posBuf.devPtr
  let kvDim = hp.nHeadKv * hp.headDim
  let ropeDim = if hp.ropeDim > 0: hp.ropeDim else: hp.headDim
  let neox = hp.arch in ["qwen3", "qwen35", "qwen35moe", "qwen4exp"]
  let kvSlot = engine.kv.attnLayerMap[layerIdx]
  let kvSlotB = engine.kv.kvSlotBytes
  let kvScaleOff = engine.kv.kvScaleOffBytes
  let hasLora = engine.lora.active and layerIdx >= 0 and layerIdx < engine.lora.layers.len
  let kvKPtr = if isBatch: engine.kv.k[kvSlot].devPtr
               else: slotDevPtr(engine.kv.k[kvSlot], slotIdx, engine.kv.kvSlotBytes)
  let kvVPtr = if isBatch: engine.kv.v[kvSlot].devPtr
               else: slotDevPtr(engine.kv.v[kvSlot], slotIdx, engine.kv.kvSlotBytes)
  let idxKPtr = if isBatch: engine.kv.idxK[kvSlot].devPtr
                else: slotDevPtr(engine.kv.idxK[kvSlot], slotIdx, engine.kv.idxKSlotBytes)
  let idxKPoolPtr = if kvSlot < engine.kv.idxKPool.len:
                      (if isBatch: engine.kv.idxKPool[kvSlot].devPtr
                       else: slotDevPtr(engine.kv.idxKPool[kvSlot], slotIdx, engine.kv.idxKPoolSlotBytes[kvSlot]))
                    else: nil
  let canPoolCache = idxKPoolPtr != nil and lw.compressRatio > 0 and
                     lw.indexerKNorm.devPtr != nil and hp.indexerHeadSize <= 256
  let kvStride = (seqLen * kvDim + 3) and (not 3)
  let hasIdxK = isQwen4 and lw.indexerKProj.buf.devPtr != nil and idxKPtr != nil
  let canFuseQkv = hp.headDim <= GpuBlockSize and
                   (2 * kvStride + seqLen * hp.indexerHeadSize) * sizeof(float32) <= engine.ws.scratch1.sizeBytes
  let vTmpPtr = cast[pointer](cast[uint](s1) + uint(kvStride * sizeof(float32)))
  let idxKTmpPtr = cast[pointer](cast[uint](s1) + uint(2 * kvStride * sizeof(float32)))

  if isBatch:
    let qSrcPtr = if hasQGate: s3 else: s0
    if canFuseQkv:
      let gatePtr = if hasQGate: s2 else: nil
      var usedSparse = false
      let maxPools = if hasIdxK and lw.compressRatio > 0: engine.maxContextLen div lw.compressRatio else: 0
      let maxTopPools = if hasIdxK and lw.compressRatio > 0 and hp.indexerTopK > 0:
                          hp.indexerTopK div lw.compressRatio
                        else: 0
      let willSparse = hasIdxK and useSparse and lw.compressRatio > 0 and hp.indexerTopK > 0 and
                       maxPools > maxTopPools and maxTopPools > 0 and
                       lw.indexerQProj.buf.devPtr != nil
      let canFuseIdxQ = willSparse and hp.indexerHeadSize <= GpuBlockSize and
                        engine.ws.hcScratch.devPtr != nil and
                        (seqLen * hp.indexerNHead * hp.indexerHeadSize * sizeof(float32)) <= engine.ws.hcScratch.sizeBytes
      let idxQPtr = if canFuseIdxQ: engine.ws.hcScratch.devPtr else: s3
      let batchAttnUseF16 = xFp16Precomputed and seqLen >= 2 and seqLen <= 32 and
                            engine.ws.xFp16.devPtr != nil and
                            engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
                            canLinearPipeWTripleFp16X(lw.wq, lw.wk, lw.wv, seqLen)
      if hasIdxK and (not batchAttnUseF16) and
         canLinearTriplePlusIdx(lw.wq, lw.wk, lw.wv, lw.indexerKProj, lw.indexerQProj, canFuseIdxQ, seqLen):
        gpuLinearTriplePlusIdx(qSrcPtr, s1, vTmpPtr, idxKTmpPtr, idxQPtr, xNorm,
                               lw.wq, lw.wk, lw.wv, lw.indexerKProj, lw.indexerQProj,
                               canFuseIdxQ, seqLen, stream)
        if hasLora:
          maybeLoraAddTriple(engine, qSrcPtr, s1, vTmpPtr, xNorm,
                             engine.lora.layers[layerIdx].wq,
                             engine.lora.layers[layerIdx].wk,
                             engine.lora.layers[layerIdx].wv, seqLen)
      else:
        let batchAttnX = if batchAttnUseF16: engine.ws.xFp16.devPtr else: xNorm
        gpuLinearTriple(qSrcPtr, s1, vTmpPtr, batchAttnX, lw.wq, lw.wk, lw.wv, seqLen, stream,
                        xIsFp16 = batchAttnUseF16)
        if hasLora:
          maybeLoraAddTriple(engine, qSrcPtr, s1, vTmpPtr, batchAttnX,
                             engine.lora.layers[layerIdx].wq,
                             engine.lora.layers[layerIdx].wk,
                             engine.lora.layers[layerIdx].wv,
                             seqLen, xIsFp16 = batchAttnUseF16)
        if hasIdxK:
          let idxKUseF16 = batchAttnUseF16 and canLinearBf16SmallRowFp16X(lw.indexerKProj, seqLen)
          let idxQUseF16 = batchAttnUseF16 and canLinearBf16SmallRowFp16X(lw.indexerQProj, seqLen)
          if canFuseIdxQ:
            if idxKUseF16 and idxQUseF16:
              gpuLinearDual(idxQPtr, idxKTmpPtr, batchAttnX, lw.indexerQProj, lw.indexerKProj, seqLen, stream,
                            xIsFp16 = true)
            else:
              gpuLinearDual(idxQPtr, idxKTmpPtr, xNorm, lw.indexerQProj, lw.indexerKProj, seqLen, stream)
          else:
            gpuLinear(idxKTmpPtr, (if idxKUseF16: batchAttnX else: xNorm), lw.indexerKProj, seqLen, stream,
                      xIsFp16 = idxKUseF16)

      gpuPrepAttnQkvIdxBatched(s0, gatePtr, qSrcPtr, lw.attnQNorm.devPtr,
                               kvKPtr, kvVPtr, s1, vTmpPtr, lw.attnKNorm.devPtr,
                               idxKPtr, idxKPoolPtr, idxKTmpPtr, lw.indexerKNorm.devPtr,
                               idxQPtr, idxQPtr, lw.indexerQNorm.devPtr,
                               engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                               hp.nHead, hp.nHeadKv, hp.headDim, ropeDim, hasQGate,
                               hasIdxK, (not multiTokPerSlot) and canPoolCache and maxPools > 0,
                               hp.indexerHeadSize, lw.compressRatio, engine.maxContextLen, maxPools,
                               (if canFuseIdxQ: hp.indexerNHead else: 0), seqLen,
                               hp.rmsEps, hp.ropeFreqBase, neox, stream,
                               kvSlotBytes = kvSlotB, kvScaleOffBytes = kvScaleOff)
      if multiTokPerSlot and hasIdxK and canPoolCache and maxPools > 0:
        gpuQsaPoolCompletedBatched(idxKPtr, idxKPoolPtr, lw.indexerKNorm.devPtr,
                                   engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                   hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                   engine.maxContextLen, maxPools, seqLen,
                                   hp.rmsEps, hp.ropeFreqBase, stream)

      let launchPools = if engine.curQsaMaxPos > 0 and lw.compressRatio > 0:
                          min(maxPools, max(1, engine.curQsaMaxPos div lw.compressRatio))
                        else: maxPools
      var attnOutF16 = false
      let woWantF16 = canLinearPipeWFp16X(lw.wo, seqLen)
      if willSparse:
        let pooledPtr = if canPoolCache: idxKPoolPtr else: engine.ws.qsaPoolK.devPtr
        if not canPoolCache:
          gpuQsaPoolKeysBatched(engine.ws.qsaPoolK.devPtr, idxKPtr, lw.indexerKNorm.devPtr,
                                engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                engine.maxContextLen, maxPools, hp.indexerTopK, seqLen,
                                hp.rmsEps, hp.ropeFreqBase, stream)
        if not canFuseIdxQ:
          let idxQSpF16 = xFp16Precomputed and seqLen >= 2 and seqLen <= 32 and
                          engine.ws.xFp16.devPtr != nil and
                          engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
                          canLinearBf16SmallRowFp16X(lw.indexerQProj, seqLen)
          gpuLinear(s3, (if idxQSpF16: engine.ws.xFp16.devPtr else: xNorm), lw.indexerQProj, seqLen, stream,
                    xIsFp16 = idxQSpF16)
          gpuPrepQGateRmsRopeBatched(s3, nil, s3, lw.indexerQNorm.devPtr, engine.ws.batchPosBuf.devPtr,
                                     hp.indexerNHead, hp.indexerHeadSize, ropeDim, seqLen,
                                     hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)
        attnOutF16 = gpuQsaSparseAttentionBatched(s1, s0, kvKPtr, kvVPtr, idxQPtr,
                                     pooledPtr, engine.ws.qsaScores.devPtr,
                                     engine.ws.qsaSelPools.devPtr,
                                     engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                     hp.nHead, hp.nHeadKv, hp.headDim,
                                     hp.indexerNHead, hp.indexerHeadSize,
                                     engine.maxContextLen, lw.compressRatio,
                                     maxPools, maxTopPools, hp.indexerTopK, seqLen, stream,
                                     engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                                     engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                                     pooledBySlot = canPoolCache,
                                     kvSlotBytes = kvSlotB, kvScaleOffBytes = kvScaleOff,
                                     batchVerifyLen = batchVerifyLen,
                                     launchPools = launchPools,
                                     outIsFp16 = woWantF16)
        usedSparse = true

      if not usedSparse:
        attnOutF16 = gpuAttentionBatched(s1, s0, kvKPtr, kvVPtr,
                            engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                            hp.nHead, hp.nHeadKv, hp.headDim, engine.maxContextLen, seqLen, stream,
                            engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                            engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                            kvSlotBytes = kvSlotB, kvScaleOffBytes = kvScaleOff,
                            outIsFp16 = woWantF16)

      gpuLinear(s0, s1, lw.wo, seqLen, stream, xIsFp16 = attnOutF16)
      if hasLora:
        maybeLoraAdd(engine, s0, s1, engine.lora.layers[layerIdx].wo, seqLen, xIsFp16 = attnOutF16)
      return

    gpuLinear(qSrcPtr, xNorm, lw.wq, seqLen, stream)
    if hasLora:
      maybeLoraAdd(engine, qSrcPtr, xNorm, engine.lora.layers[layerIdx].wq, seqLen)

    if hasQGate:
      gpuPrepQGateRmsRopeBatched(s0, s2, s3, lw.attnQNorm.devPtr, engine.ws.batchPosBuf.devPtr,
                                 hp.nHead, hp.headDim, ropeDim, seqLen,
                                 hasQGate = true, hp.rmsEps, hp.ropeFreqBase, neox, stream)
    else:
      gpuPrepQGateRmsRopeBatched(s0, nil, s0, lw.attnQNorm.devPtr, engine.ws.batchPosBuf.devPtr,
                                 hp.nHead, hp.headDim, ropeDim, seqLen,
                                 hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)

    gpuLinearDual(s1, s3, xNorm, lw.wk, lw.wv, seqLen, stream)
    if hasLora:
      maybeLoraAddDual(engine, s1, s3, xNorm,
                       engine.lora.layers[layerIdx].wk,
                       engine.lora.layers[layerIdx].wv, seqLen)
    gpuPrepKvRmsRopeStoreBatched(kvKPtr, kvVPtr, s1, s3, lw.attnKNorm.devPtr,
                                 engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                 hp.nHeadKv, hp.headDim, ropeDim, engine.maxContextLen, seqLen,
                                 hp.rmsEps, hp.ropeFreqBase, neox, stream,
                                 kvSlotBytes = kvSlotB, kvScaleOffBytes = kvScaleOff)

    let gatePtr = if hasQGate: s2 else: nil
    var usedSparse = false
    if isQwen4 and lw.indexerKProj.buf.devPtr != nil and idxKPtr != nil:
      let maxPools = if lw.compressRatio > 0: engine.maxContextLen div lw.compressRatio else: 0
      let maxTopPools = if lw.compressRatio > 0 and hp.indexerTopK > 0:
                          hp.indexerTopK div lw.compressRatio
                        else: 0
      let willSparse = useSparse and lw.compressRatio > 0 and hp.indexerTopK > 0 and
                       maxPools > maxTopPools and maxTopPools > 0 and
                       lw.indexerQProj.buf.devPtr != nil
      if willSparse:
        gpuLinearDual(s3, s1, xNorm, lw.indexerQProj, lw.indexerKProj, seqLen, stream)
      else:
        gpuLinear(s1, xNorm, lw.indexerKProj, seqLen, stream)
      if (not multiTokPerSlot) and canPoolCache and maxPools > 0:
        gpuStoreIdxKRawAndPoolBatched(idxKPtr, idxKPoolPtr, s1, lw.indexerKNorm.devPtr,
                                      engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                      hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                      engine.maxContextLen, maxPools, seqLen,
                                      hp.rmsEps, hp.ropeFreqBase, stream)
      else:
        gpuStoreIdxKRawBatched(idxKPtr, s1, engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                               hp.indexerHeadSize, engine.maxContextLen, seqLen, stream)
        if multiTokPerSlot and canPoolCache and maxPools > 0:
          gpuQsaPoolCompletedBatched(idxKPtr, idxKPoolPtr, lw.indexerKNorm.devPtr,
                                     engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                     hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                     engine.maxContextLen, maxPools, seqLen,
                                     hp.rmsEps, hp.ropeFreqBase, stream)
      if willSparse:
        let pooledPtr = if canPoolCache: idxKPoolPtr else: engine.ws.qsaPoolK.devPtr
        if not canPoolCache:
          gpuQsaPoolKeysBatched(engine.ws.qsaPoolK.devPtr, idxKPtr, lw.indexerKNorm.devPtr,
                                engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                engine.maxContextLen, maxPools, hp.indexerTopK, seqLen,
                                hp.rmsEps, hp.ropeFreqBase, stream)
        gpuPrepQGateRmsRopeBatched(s3, nil, s3, lw.indexerQNorm.devPtr, engine.ws.batchPosBuf.devPtr,
                                   hp.indexerNHead, hp.indexerHeadSize, ropeDim, seqLen,
                                   hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)
        let launchPoolsFb = if engine.curQsaMaxPos > 0 and lw.compressRatio > 0:
                              min(maxPools, max(1, engine.curQsaMaxPos div lw.compressRatio))
                            else: maxPools
        gpuQsaSparseAttentionBatched(s1, s0, kvKPtr, kvVPtr, s3,
                                     pooledPtr, engine.ws.qsaScores.devPtr,
                                     engine.ws.qsaSelPools.devPtr,
                                     engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                     hp.nHead, hp.nHeadKv, hp.headDim,
                                     hp.indexerNHead, hp.indexerHeadSize,
                                     engine.maxContextLen, lw.compressRatio,
                                     maxPools, maxTopPools, hp.indexerTopK, seqLen, stream,
                                     engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                                     engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                                     pooledBySlot = canPoolCache,
                                     kvSlotBytes = kvSlotB, kvScaleOffBytes = kvScaleOff,
                                     batchVerifyLen = batchVerifyLen,
                                     launchPools = launchPoolsFb)
        usedSparse = true

    if not usedSparse:
      gpuAttentionBatched(s1, s0, kvKPtr, kvVPtr,
                          engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                          hp.nHead, hp.nHeadKv, hp.headDim, engine.maxContextLen, seqLen, stream,
                          engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                          engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                          kvSlotBytes = kvSlotB, kvScaleOffBytes = kvScaleOff)

    gpuLinear(s0, s1, lw.wo, seqLen, stream)
    if hasLora:
      maybeLoraAdd(engine, s0, s1, engine.lora.layers[layerIdx].wo, seqLen)
    return

  if useDevPos and canFuseQkv:
    let qSrcPtr = if hasQGate: s3 else: s0
    let gatePtr = if hasQGate: s2 else: nil
    var usedSparse = false
    let maxPools = if hasIdxK and lw.compressRatio > 0: engine.maxContextLen div lw.compressRatio else: 0
    let maxTopPools = if hasIdxK and lw.compressRatio > 0 and hp.indexerTopK > 0:
                        hp.indexerTopK div lw.compressRatio
                      else: 0
    let willSparse = hasIdxK and useSparse and lw.compressRatio > 0 and hp.indexerTopK > 0 and
                     maxPools > maxTopPools and maxTopPools > 0 and
                     lw.indexerQProj.buf.devPtr != nil
    let canFuseIdxQ = willSparse and hp.indexerHeadSize <= GpuBlockSize and
                      engine.ws.hcScratch.devPtr != nil and
                      (seqLen * hp.indexerNHead * hp.indexerHeadSize * sizeof(float32)) <= engine.ws.hcScratch.sizeBytes
    let idxQPtr = if canFuseIdxQ: engine.ws.hcScratch.devPtr else: s3
    let devPosAttnUseF16 = xFp16Precomputed and seqLen >= 2 and seqLen <= 32 and
                           engine.ws.xFp16.devPtr != nil and
                           engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
                           canLinearPipeWTripleFp16X(lw.wq, lw.wk, lw.wv, seqLen)
    if hasIdxK and (not devPosAttnUseF16) and
       canLinearTriplePlusIdx(lw.wq, lw.wk, lw.wv, lw.indexerKProj, lw.indexerQProj, canFuseIdxQ, seqLen):
      gpuLinearTriplePlusIdx(qSrcPtr, s1, vTmpPtr, idxKTmpPtr, idxQPtr, xNorm,
                             lw.wq, lw.wk, lw.wv, lw.indexerKProj, lw.indexerQProj,
                             canFuseIdxQ, seqLen, stream)
      if hasLora:
        maybeLoraAddTriple(engine, qSrcPtr, s1, vTmpPtr, xNorm,
                           engine.lora.layers[layerIdx].wq,
                           engine.lora.layers[layerIdx].wk,
                           engine.lora.layers[layerIdx].wv, seqLen)
    else:
      let devPosAttnX = if devPosAttnUseF16: engine.ws.xFp16.devPtr else: xNorm
      gpuLinearTriple(qSrcPtr, s1, vTmpPtr, devPosAttnX, lw.wq, lw.wk, lw.wv, seqLen, stream,
                      xIsFp16 = devPosAttnUseF16)
      if hasLora:
        maybeLoraAddTriple(engine, qSrcPtr, s1, vTmpPtr, devPosAttnX,
                           engine.lora.layers[layerIdx].wq,
                           engine.lora.layers[layerIdx].wk,
                           engine.lora.layers[layerIdx].wv,
                           seqLen, xIsFp16 = devPosAttnUseF16)
      if hasIdxK:
        let idxKUseF16 = devPosAttnUseF16 and canLinearBf16SmallRowFp16X(lw.indexerKProj, seqLen)
        let idxQUseF16 = devPosAttnUseF16 and canLinearBf16SmallRowFp16X(lw.indexerQProj, seqLen)
        if canFuseIdxQ:
          if idxKUseF16 and idxQUseF16:
            gpuLinearDual(idxQPtr, idxKTmpPtr, devPosAttnX, lw.indexerQProj, lw.indexerKProj, seqLen, stream,
                          xIsFp16 = true)
          else:
            gpuLinearDual(idxQPtr, idxKTmpPtr, xNorm, lw.indexerQProj, lw.indexerKProj, seqLen, stream)
        else:
          gpuLinear(idxKTmpPtr, (if idxKUseF16: devPosAttnX else: xNorm), lw.indexerKProj, seqLen, stream,
                    xIsFp16 = idxKUseF16)

    let doSinglePool = canPoolCache and seqLen == 1
    gpuPrepAttnQkvIdxDevPos(s0, gatePtr, qSrcPtr, lw.attnQNorm.devPtr,
                            kvKPtr, kvVPtr, s1, vTmpPtr, lw.attnKNorm.devPtr,
                            idxKPtr, idxKPoolPtr, idxKTmpPtr, lw.indexerKNorm.devPtr,
                            idxQPtr, idxQPtr, lw.indexerQNorm.devPtr, posPtr,
                            hp.nHead, hp.nHeadKv, hp.headDim, ropeDim, hasQGate,
                            hasIdxK, doSinglePool,
                            hp.indexerHeadSize, lw.compressRatio,
                            (if canFuseIdxQ: hp.indexerNHead else: 0), seqLen,
                            hp.rmsEps, hp.ropeFreqBase, neox, stream,
                            kvScaleOffBytes = kvScaleOff)

    if hasIdxK and canPoolCache and seqLen > 1:
      gpuQsaPoolKeysIncDevPos(idxKPoolPtr, idxKPtr, lw.indexerKNorm.devPtr, posPtr,
                              hp.indexerHeadSize, lw.compressRatio, ropeDim, seqLen,
                              hp.rmsEps, hp.ropeFreqBase, stream)
    if willSparse:
      let pooledPtr = if canPoolCache: idxKPoolPtr else: engine.ws.qsaPoolK.devPtr
      if not canPoolCache:
        gpuQsaPoolKeysDevPos(engine.ws.qsaPoolK.devPtr, idxKPtr,
                             lw.indexerKNorm.devPtr, posPtr, hp.indexerHeadSize,
                             lw.compressRatio, ropeDim, maxPools, seqLen,
                             hp.rmsEps, hp.ropeFreqBase, stream)
      if not canFuseIdxQ:
        let idxQSpF16 = devPosAttnUseF16 and canLinearBf16SmallRowFp16X(lw.indexerQProj, seqLen)
        gpuLinear(s3, (if idxQSpF16: engine.ws.xFp16.devPtr else: xNorm), lw.indexerQProj, seqLen, stream,
                  xIsFp16 = idxQSpF16)
        if hp.indexerHeadSize <= GpuBlockSize:
          gpuPrepQGateRmsRopeDevPos(s3, nil, s3, lw.indexerQNorm.devPtr, posPtr,
                                    hp.indexerNHead, hp.indexerHeadSize, ropeDim, seqLen,
                                    hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)
        else:
          gpuRmsNormHeads(s3, lw.indexerQNorm.devPtr, hp.indexerNHead, hp.indexerHeadSize,
                          seqLen, hp.rmsEps, stream)
          gpuRopeDevPos(s3, posPtr, hp.indexerNHead, hp.indexerHeadSize, ropeDim,
                        seqLen, hp.ropeFreqBase, neox, stream)
      let launchPoolsDp = if engine.curQsaMaxPos > 0 and lw.compressRatio > 0:
                            min(maxPools, max(1, engine.curQsaMaxPos div lw.compressRatio))
                          else: maxPools
      gpuQsaSparseAttentionDevPos(s1, s0, kvKPtr, kvVPtr,
                                  idxQPtr, pooledPtr, engine.ws.qsaScores.devPtr,
                                  engine.ws.qsaSelPools.devPtr, posPtr,
                                  hp.nHead, hp.nHeadKv, hp.headDim,
                                  hp.indexerNHead, hp.indexerHeadSize,
                                  seqLen, lw.compressRatio, maxPools, maxTopPools, stream,
                                  engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                                  engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                                  kvScaleOffBytes = kvScaleOff,
                                  launchPools = launchPoolsDp)
      usedSparse = true

    if not usedSparse:
      gpuAttentionDevPos(s1, s0, kvKPtr, kvVPtr,
                         posPtr, hp.nHead, hp.nHeadKv, hp.headDim, seqLen, stream,
                         engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                         engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                         kvScaleOffBytes = kvScaleOff)

    gpuLinear(s0, s1, lw.wo, seqLen, stream)
    if hasLora:
      maybeLoraAdd(engine, s0, s1, engine.lora.layers[layerIdx].wo, seqLen)
    return

  let ropeOff = if slotIdx < engine.slotRopePosOffset.len: engine.slotRopePosOffset[slotIdx] else: 0
  let useMrope = (not useDevPos) and (not isBatch) and (engine.activeChunkHasMrope or ropeOff != 0)
  let (mSec0, mSec1, mSec2) = mropeSections(hp)

  let smallSeqPipeWF16 = (not useDevPos) and (not useMrope) and xFp16Precomputed and
                         seqLen >= 2 and seqLen <= 4 and canFuseQkv and
                         engine.ws.xFp16.devPtr != nil and
                         engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
                         canLinearPipeWTripleFp16X(lw.wq, lw.wk, lw.wv, seqLen)
  var xF16: pointer = nil
  if smallSeqPipeWF16:
    xF16 = engine.ws.xFp16.devPtr
  elif (not useDevPos) and seqLen >= PrefillWmmaMinSeq and engine.ws.xFp16.devPtr != nil and
     engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
     (canLinearWmmaFp16X(lw.wq, seqLen) or canLinearWmmaFp16X(lw.wk, seqLen)):
    xF16 = engine.ws.xFp16.devPtr
    if not xFp16Precomputed:
      gpuConvertF32ToF16(xF16, xNorm, seqLen * hp.nEmb, stream)

  var qGateOutFp16 = false
  if (not useDevPos) and (not useMrope) and hasQGate and hp.headDim <= GpuBlockSize:
    let totalCtxPre = startPos + seqLen
    let nPoolsPre = if lw.compressRatio > 0: totalCtxPre div lw.compressRatio else: 0
    let nTopPoolsPre = if lw.compressRatio > 0 and hp.indexerTopK > 0:
                         min(nPoolsPre, hp.indexerTopK div lw.compressRatio)
                       else: 0
    let willSparsePre = isQwen4 and lw.indexerKProj.buf.devPtr != nil and idxKPtr != nil and
                        lw.compressRatio > 0 and hp.indexerTopK > 0 and totalCtxPre > hp.indexerTopK and
                        nPoolsPre > nTopPoolsPre and nTopPoolsPre > 0 and
                        lw.indexerQProj.buf.devPtr != nil
    if willSparsePre:
      qGateOutFp16 = canQsaDirectFp16Out(hp.nHead, hp.nHeadKv, hp.headDim, seqLen,
                                         lw.compressRatio, nPoolsPre, nTopPoolsPre)
    else:
      qGateOutFp16 = canAttentionDirectFp16Out(hp.nHead, hp.nHeadKv, hp.headDim, startPos, seqLen)

  if smallSeqPipeWF16:
    let qSrcPtr = if hasQGate: s3 else: s0
    gpuLinearTriple(qSrcPtr, s1, vTmpPtr, xF16, lw.wq, lw.wk, lw.wv, seqLen, stream,
                    xIsFp16 = true)
    if hasLora:
      maybeLoraAddTriple(engine, qSrcPtr, s1, vTmpPtr, xF16,
                         engine.lora.layers[layerIdx].wq,
                         engine.lora.layers[layerIdx].wk,
                         engine.lora.layers[layerIdx].wv, seqLen, xIsFp16 = true)
    if hasQGate:
      gpuPrepQGateRmsRope(s0, s2, s3, lw.attnQNorm.devPtr,
                          hp.nHead, hp.headDim, ropeDim, startPos, seqLen,
                          hasQGate = true, hp.rmsEps, hp.ropeFreqBase, neox, stream,
                          inIsFp16 = false, outIsFp16 = qGateOutFp16)
    else:
      gpuPrepQGateRmsRope(s0, nil, s0, lw.attnQNorm.devPtr,
                          hp.nHead, hp.headDim, ropeDim, startPos, seqLen,
                          hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)
    gpuPrepKvRmsRopeStore(kvKPtr, kvVPtr, s1, vTmpPtr, lw.attnKNorm.devPtr,
                          hp.nHeadKv, hp.headDim, ropeDim, startPos, seqLen,
                          hp.rmsEps, hp.ropeFreqBase, neox, stream,
                          kvScaleOffBytes = kvScaleOff)
  elif (not useMrope) and hp.headDim <= GpuBlockSize:
    var faTmpQ, faTmpK, faTmpV: pointer = nil
    if hasLora and xF16 != nil and (not useDevPos) and seqLen >= 64:
      let pQ = engine.lora.layers[layerIdx].wq
      let pK = engine.lora.layers[layerIdx].wk
      let pV = engine.lora.layers[layerIdx].wv
      let aQ = pQ.rank > 0 and pQ.a.devPtr != nil and pQ.scale != 0.0'f32
      let aK = pK.rank > 0 and pK.a.devPtr != nil and pK.scale != 0.0'f32
      let aV = pV.rank > 0 and pV.a.devPtr != nil and pV.scale != 0.0'f32
      let maxR = max(pQ.rank, max(pK.rank, pV.rank))
      if aQ and aK and aV and canLoraMultiAWmma(hp.nEmb, seqLen, true, maxR):
        let needBytes = seqLen * (pQ.rank + pK.rank + pV.rank) * sizeof(float32)
        if engine.ws.loraTmp.sizeBytes >= needBytes:
          faTmpQ = engine.ws.loraTmp.devPtr
          faTmpK = cast[pointer](cast[uint](faTmpQ) + uint(seqLen * pQ.rank * sizeof(float32)))
          faTmpV = cast[pointer](cast[uint](faTmpK) + uint(seqLen * pK.rank * sizeof(float32)))
          withStage(psTrunkLora, stream):
            gpuLoraProjectTripleA(faTmpQ, faTmpK, faTmpV, xF16,
                                  pQ.a.devPtr, pK.a.devPtr, pV.a.devPtr,
                                  hp.nEmb, pQ.rank, pK.rank, pV.rank, seqLen,
                                  xIsFp16 = true, stream = stream)
    if hasQGate:
      let wqOutF16 = linearMaybeFp16X(s3, xNorm, xF16, lw.wq, seqLen, stream,
                                      outIsFp16 = not useDevPos)
      if hasLora:
        if faTmpQ != nil:
          let pQ = engine.lora.layers[layerIdx].wq
          withStage(psTrunkLora, stream):
            gpuLoraProjectBAdd(s3, faTmpQ, pQ.bT.devPtr, pQ.outDim, pQ.rank, seqLen,
                               pQ.scale, stream = stream, yIsFp16 = wqOutF16)
        else:
          maybeLoraAdd(engine, s3, (if xF16 != nil: xF16 else: xNorm),
                       engine.lora.layers[layerIdx].wq, seqLen,
                       xIsFp16 = (xF16 != nil), yIsFp16 = wqOutF16)
      if useDevPos:
        gpuPrepQGateRmsRopeDevPos(s0, s2, s3, lw.attnQNorm.devPtr, posPtr,
                                  hp.nHead, hp.headDim, ropeDim, seqLen,
                                  hasQGate = true, hp.rmsEps, hp.ropeFreqBase, neox, stream)
      else:
        gpuPrepQGateRmsRope(s0, s2, s3, lw.attnQNorm.devPtr,
                            hp.nHead, hp.headDim, ropeDim, startPos, seqLen,
                            hasQGate = true, hp.rmsEps, hp.ropeFreqBase, neox, stream,
                            inIsFp16 = wqOutF16, outIsFp16 = qGateOutFp16)
    else:
      linearMaybeFp16X(s0, xNorm, xF16, lw.wq, seqLen, stream)
      if hasLora:
        if faTmpQ != nil:
          let pQ = engine.lora.layers[layerIdx].wq
          withStage(psTrunkLora, stream):
            gpuLoraProjectBAdd(s0, faTmpQ, pQ.bT.devPtr, pQ.outDim, pQ.rank, seqLen,
                               pQ.scale, stream = stream)
        else:
          maybeLoraAdd(engine, s0, (if xF16 != nil: xF16 else: xNorm),
                       engine.lora.layers[layerIdx].wq, seqLen, xIsFp16 = (xF16 != nil))
      if useDevPos:
        gpuPrepQGateRmsRopeDevPos(s0, nil, s0, lw.attnQNorm.devPtr, posPtr,
                                  hp.nHead, hp.headDim, ropeDim, seqLen,
                                  hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)
      else:
        gpuPrepQGateRmsRope(s0, nil, s0, lw.attnQNorm.devPtr,
                            hp.nHead, hp.headDim, ropeDim, startPos, seqLen,
                            hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)

    if xF16 != nil:
      linearMaybeFp16X(s1, xNorm, xF16, lw.wk, seqLen, stream)
      linearMaybeFp16X(s3, xNorm, xF16, lw.wv, seqLen, stream)
      if hasLora:
        if faTmpK != nil:
          let pK = engine.lora.layers[layerIdx].wk
          let pV = engine.lora.layers[layerIdx].wv
          withStage(psTrunkLora, stream):
            gpuLoraProjectBAdd(s1, faTmpK, pK.bT.devPtr, pK.outDim, pK.rank, seqLen, pK.scale, stream = stream)
            gpuLoraProjectBAdd(s3, faTmpV, pV.bT.devPtr, pV.outDim, pV.rank, seqLen, pV.scale, stream = stream)
        else:
          maybeLoraAddDual(engine, s1, s3, xF16,
                           engine.lora.layers[layerIdx].wk,
                           engine.lora.layers[layerIdx].wv, seqLen, xIsFp16 = true)
    else:
      gpuLinearDual(s1, s3, xNorm, lw.wk, lw.wv, seqLen, stream)
      if hasLora:
        maybeLoraAddDual(engine, s1, s3, xNorm,
                         engine.lora.layers[layerIdx].wk,
                         engine.lora.layers[layerIdx].wv, seqLen)
    if useDevPos:
      gpuPrepKvRmsRopeStoreDevPos(kvKPtr, kvVPtr,
                                  s1, s3, lw.attnKNorm.devPtr, posPtr,
                                  hp.nHeadKv, hp.headDim, ropeDim, seqLen,
                                  hp.rmsEps, hp.ropeFreqBase, neox, stream,
                                  kvScaleOffBytes = kvScaleOff)
    else:
      gpuPrepKvRmsRopeStore(kvKPtr, kvVPtr,
                            s1, s3, lw.attnKNorm.devPtr,
                            hp.nHeadKv, hp.headDim, ropeDim, startPos, seqLen,
                            hp.rmsEps, hp.ropeFreqBase, neox, stream,
                            kvScaleOffBytes = kvScaleOff)
  else:
    if hasQGate:
      # wq produces interleaved [Q_h, Gate_h] into s3 -> split into Q (s0) and Gate (s2).
      linearMaybeFp16X(s3, xNorm, xF16, lw.wq, seqLen, stream)
      if hasLora:
        maybeLoraAdd(engine, s3, (if xF16 != nil: xF16 else: xNorm),
                     engine.lora.layers[layerIdx].wq, seqLen, xIsFp16 = (xF16 != nil))
      gpuDeinterleaveQGate(s0, s2, s3, hp.nHead, hp.headDim, seqLen, stream)
    else:
      linearMaybeFp16X(s0, xNorm, xF16, lw.wq, seqLen, stream)
      if hasLora:
        maybeLoraAdd(engine, s0, (if xF16 != nil: xF16 else: xNorm),
                     engine.lora.layers[layerIdx].wq, seqLen, xIsFp16 = (xF16 != nil))

    linearMaybeFp16X(s1, xNorm, xF16, lw.wk, seqLen, stream)
    if hasLora:
      maybeLoraAdd(engine, s1, (if xF16 != nil: xF16 else: xNorm),
                   engine.lora.layers[layerIdx].wk, seqLen, xIsFp16 = (xF16 != nil))
    if lw.attnQNorm.devPtr != nil:
      gpuRmsNormHeads(s0, lw.attnQNorm.devPtr, hp.nHead, hp.headDim, seqLen, hp.rmsEps, stream)
    if lw.attnKNorm.devPtr != nil:
      gpuRmsNormHeads(s1, lw.attnKNorm.devPtr, hp.nHeadKv, hp.headDim, seqLen, hp.rmsEps, stream)

    if useDevPos:
      gpuRopeDevPos(s0, posPtr, hp.nHead, hp.headDim, ropeDim, seqLen, hp.ropeFreqBase, neox, stream)
      gpuRopeDevPos(s1, posPtr, hp.nHeadKv, hp.headDim, ropeDim, seqLen, hp.ropeFreqBase, neox, stream)
    elif engine.activeChunkHasMrope:
      gpuImRope(s0, engine.ws.mropePosBuf.devPtr, hp.nHead, hp.headDim, ropeDim, seqLen,
                mSec0, mSec1, mSec2, hp.ropeFreqBase, stream)
      gpuImRope(s1, engine.ws.mropePosBuf.devPtr, hp.nHeadKv, hp.headDim, ropeDim, seqLen,
                mSec0, mSec1, mSec2, hp.ropeFreqBase, stream)
    else:
      gpuRope(s0, hp.nHead, hp.headDim, ropeDim, startPos + ropeOff, seqLen, hp.ropeFreqBase, neox, stream)
      gpuRope(s1, hp.nHeadKv, hp.headDim, ropeDim, startPos + ropeOff, seqLen, hp.ropeFreqBase, neox, stream)

    # Compute V into s3 (s2 holds attn gate when hasQGate).
    linearMaybeFp16X(s3, xNorm, xF16, lw.wv, seqLen, stream)
    if hasLora:
      maybeLoraAdd(engine, s3, (if xF16 != nil: xF16 else: xNorm),
                   engine.lora.layers[layerIdx].wv, seqLen, xIsFp16 = (xF16 != nil))
    if useDevPos:
      gpuStoreKvDevPos(kvKPtr, kvVPtr, s1, s3, posPtr, kvDim, seqLen, stream,
                       kvScaleOffBytes = kvScaleOff)
    else:
      gpuStoreKv(kvKPtr, kvVPtr, s1, s3, kvDim, startPos, seqLen, stream,
                 kvScaleOffBytes = kvScaleOff)

  # When --host-kv is active during multi-token prefill, burst-DMA the active layer's K/V prefix
  # into one shared VRAM staging buffer so sparse/flash attention reads L2-cached VRAM (960 GB/s)
  # instead of scattered uncached PCIe host reads.
  var attnKPtr = kvKPtr
  var attnVPtr = kvVPtr
  if (not useDevPos) and engine.kv.hostKv and seqLen >= 32 and
     engine.kv.stageK.devPtr != nil and engine.kv.stageV.devPtr != nil:
    let totalCtxStage = startPos + seqLen
    let stageDataBytes = if engine.kv.kvQuantQ8: totalCtxStage * kvDim
                         else: totalCtxStage * kvDim * sizeof(uint16)
    let kSrcHost = slotHostPtr(engine.kv.k[kvSlot], slotIdx, engine.kv.kvSlotBytes)
    let vSrcHost = slotHostPtr(engine.kv.v[kvSlot], slotIdx, engine.kv.kvSlotBytes)
    hippoMemcpyAsync(engine.kv.stageK.devPtr, kSrcHost, stageDataBytes, HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(engine.kv.stageV.devPtr, vSrcHost, stageDataBytes, HippoMemcpyHostToDevice, stream)
    if engine.kv.kvQuantQ8:
      let stageScBytes = (totalCtxStage * kvDim div 32) * sizeof(uint16)
      hippoMemcpyAsync(cast[pointer](cast[uint](engine.kv.stageK.devPtr) + uint(kvScaleOff)),
                       cast[pointer](cast[uint](kSrcHost) + uint(kvScaleOff)),
                       stageScBytes, HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(cast[pointer](cast[uint](engine.kv.stageV.devPtr) + uint(kvScaleOff)),
                       cast[pointer](cast[uint](vSrcHost) + uint(kvScaleOff)),
                       stageScBytes, HippoMemcpyHostToDevice, stream)
    attnKPtr = engine.kv.stageK.devPtr
    attnVPtr = engine.kv.stageV.devPtr

  # Qwen4 QSA indexer: always store raw indexer keys; switch to sparse scoring when ctx > topK.
  let gatePtr = if hasQGate: s2 else: nil
  var usedSparse = false
  if isQwen4 and lw.indexerKProj.buf.devPtr != nil and idxKPtr != nil:
    if useDevPos:
      let maxPools = if lw.compressRatio > 0: engine.maxContextLen div lw.compressRatio else: 0
      let maxTopPools = if lw.compressRatio > 0 and hp.indexerTopK > 0:
                          hp.indexerTopK div lw.compressRatio
                        else: 0
      let willSparse = useSparse and lw.compressRatio > 0 and hp.indexerTopK > 0 and
                       maxPools > maxTopPools and maxTopPools > 0 and
                       lw.indexerQProj.buf.devPtr != nil
      if willSparse:
        gpuLinearDual(s3, s1, xNorm, lw.indexerQProj, lw.indexerKProj, seqLen, stream)
      else:
        gpuLinear(s1, xNorm, lw.indexerKProj, seqLen, stream)
      if canPoolCache and seqLen == 1:
        gpuStoreIdxKRawAndPool1DevPos(idxKPtr, idxKPoolPtr, s1, lw.indexerKNorm.devPtr, posPtr,
                                      hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                      hp.rmsEps, hp.ropeFreqBase, stream)
      else:
        gpuStoreIdxKRawDevPos(idxKPtr, s1, posPtr,
                              hp.indexerHeadSize, seqLen, stream)
        if canPoolCache:
          gpuQsaPoolKeysIncDevPos(idxKPoolPtr, idxKPtr, lw.indexerKNorm.devPtr, posPtr,
                                  hp.indexerHeadSize, lw.compressRatio, ropeDim, seqLen,
                                  hp.rmsEps, hp.ropeFreqBase, stream)
      if willSparse:
        let pooledPtr = if canPoolCache: idxKPoolPtr else: engine.ws.qsaPoolK.devPtr
        if not canPoolCache:
          gpuQsaPoolKeysDevPos(engine.ws.qsaPoolK.devPtr, idxKPtr,
                               lw.indexerKNorm.devPtr, posPtr, hp.indexerHeadSize,
                               lw.compressRatio, ropeDim, maxPools, seqLen,
                               hp.rmsEps, hp.ropeFreqBase, stream)
        if hp.indexerHeadSize <= GpuBlockSize:
          gpuPrepQGateRmsRopeDevPos(s3, nil, s3, lw.indexerQNorm.devPtr, posPtr,
                                    hp.indexerNHead, hp.indexerHeadSize, ropeDim, seqLen,
                                    hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)
        else:
          gpuRmsNormHeads(s3, lw.indexerQNorm.devPtr, hp.indexerNHead, hp.indexerHeadSize,
                          seqLen, hp.rmsEps, stream)
          gpuRopeDevPos(s3, posPtr, hp.indexerNHead, hp.indexerHeadSize, ropeDim,
                        seqLen, hp.ropeFreqBase, neox, stream)
        let launchPoolsDp2 = if engine.curQsaMaxPos > 0 and lw.compressRatio > 0:
                               min(maxPools, max(1, engine.curQsaMaxPos div lw.compressRatio))
                             else: maxPools
        gpuQsaSparseAttentionDevPos(s1, s0, kvKPtr, kvVPtr,
                                    s3, pooledPtr, engine.ws.qsaScores.devPtr,
                                    engine.ws.qsaSelPools.devPtr, posPtr,
                                    hp.nHead, hp.nHeadKv, hp.headDim,
                                    hp.indexerNHead, hp.indexerHeadSize,
                                    seqLen, lw.compressRatio, maxPools, maxTopPools, stream,
                                    engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                                    engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                                    kvScaleOffBytes = kvScaleOff,
                                    launchPools = launchPoolsDp2)
        usedSparse = true
    else:
      let totalCtx = startPos + seqLen
      let nPools = if lw.compressRatio > 0: totalCtx div lw.compressRatio else: 0
      let nTopPools = if lw.compressRatio > 0 and hp.indexerTopK > 0:
                        min(nPools, hp.indexerTopK div lw.compressRatio)
                      else: 0
      let willSparse = lw.compressRatio > 0 and hp.indexerTopK > 0 and totalCtx > hp.indexerTopK and
                       nPools > nTopPools and nTopPools > 0 and
                       lw.indexerQProj.buf.devPtr != nil
      let idxQCanF16 = xF16 != nil and (canLinearWmmaFp16X(lw.indexerQProj, seqLen) or
                                        canLinearBf16SmallRowFp16X(lw.indexerQProj, seqLen))
      let idxKCanF16 = xF16 != nil and (canLinearWmmaFp16X(lw.indexerKProj, seqLen) or
                                        canLinearBf16SmallRowFp16X(lw.indexerKProj, seqLen))
      if willSparse:
        if idxQCanF16 and idxKCanF16:
          gpuLinear(s3, xF16, lw.indexerQProj, seqLen, stream, xIsFp16 = true)
          gpuLinear(s1, xF16, lw.indexerKProj, seqLen, stream, xIsFp16 = true)
        else:
          gpuLinearDual(s3, s1, xNorm, lw.indexerQProj, lw.indexerKProj, seqLen, stream)
      elif idxKCanF16:
        gpuLinear(s1, xF16, lw.indexerKProj, seqLen, stream, xIsFp16 = true)
      else:
        linearMaybeFp16X(s1, xNorm, xF16, lw.indexerKProj, seqLen, stream)
      gpuStoreIdxKRaw(idxKPtr, s1, hp.indexerHeadSize, startPos, seqLen, stream)
      if canPoolCache:
        let firstPool = startPos div lw.compressRatio
        let newPools = (totalCtx div lw.compressRatio) - firstPool
        if newPools > 0:
          if useMrope:
            uploadPoolMropePos(engine, slotIdx, lw.compressRatio, firstPool, newPools)
            gpuQsaPoolKeysMrope(idxKPoolPtr, idxKPtr, lw.indexerKNorm.devPtr,
                                engine.ws.qsaPoolMropePosBuf.devPtr,
                                hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                firstPool, newPools, mSec0, mSec1, mSec2,
                                hp.rmsEps, hp.ropeFreqBase, stream)
          else:
            gpuQsaPoolKeysRange(idxKPoolPtr, idxKPtr, lw.indexerKNorm.devPtr,
                                hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                firstPool, newPools, hp.rmsEps, hp.ropeFreqBase, stream)
      if willSparse:
        let pooledPtr = if canPoolCache: idxKPoolPtr else: engine.ws.qsaPoolK.devPtr
        if not canPoolCache:
          if useMrope:
            uploadPoolMropePos(engine, slotIdx, lw.compressRatio, 0, nPools)
            gpuQsaPoolKeysMrope(engine.ws.qsaPoolK.devPtr, idxKPtr, lw.indexerKNorm.devPtr,
                                engine.ws.qsaPoolMropePosBuf.devPtr,
                                hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                0, nPools, mSec0, mSec1, mSec2,
                                hp.rmsEps, hp.ropeFreqBase, stream)
          else:
            gpuQsaPoolKeys(engine.ws.qsaPoolK.devPtr, idxKPtr,
                           lw.indexerKNorm.devPtr, hp.indexerHeadSize, lw.compressRatio,
                           ropeDim, nPools, hp.rmsEps, hp.ropeFreqBase, stream)
        if engine.activeChunkHasMrope:
          gpuRmsNormHeads(s3, lw.indexerQNorm.devPtr, hp.indexerNHead, hp.indexerHeadSize,
                          seqLen, hp.rmsEps, stream)
          gpuImRope(s3, engine.ws.mropePosBuf.devPtr, hp.indexerNHead, hp.indexerHeadSize,
                    ropeDim, seqLen, mSec0, mSec1, mSec2, hp.ropeFreqBase, stream)
        elif hp.indexerHeadSize <= GpuBlockSize:
          gpuPrepQGateRmsRope(s3, nil, s3, lw.indexerQNorm.devPtr,
                              hp.indexerNHead, hp.indexerHeadSize, ropeDim, startPos + ropeOff, seqLen,
                              hasQGate = false, hp.rmsEps, hp.ropeFreqBase, neox, stream)
        else:
          gpuRmsNormHeads(s3, lw.indexerQNorm.devPtr, hp.indexerNHead, hp.indexerHeadSize,
                          seqLen, hp.rmsEps, stream)
          gpuRope(s3, hp.indexerNHead, hp.indexerHeadSize, ropeDim, startPos + ropeOff, seqLen,
                  hp.ropeFreqBase, neox, stream)
        let qsaDirectF16 = canLinearWmmaFp16X(lw.wo, seqLen) and
                           engine.ws.xFp16.devPtr != nil and
                           engine.ws.xFp16.sizeBytes >= seqLen * hp.nHead * hp.headDim * sizeof(uint16) and
                           canQsaDirectFp16Out(hp.nHead, hp.nHeadKv, hp.headDim, seqLen,
                                               lw.compressRatio, nPools, nTopPools)
        let qsaDst = if qsaDirectF16: engine.ws.xFp16.devPtr else: s1
        let qsaScoreRows = if nPools > 0: max(QsaScoreMaxSeq, engine.ws.qsaScores.sizeBytes div (nPools * sizeof(float32)))
                           else: QsaScoreMaxSeq
        gpuQsaSparseAttention(qsaDst, s0, attnKPtr, attnVPtr,
                              s3, pooledPtr, engine.ws.qsaScores.devPtr,
                              engine.ws.qsaSelPools.devPtr,
                              hp.nHead, hp.nHeadKv, hp.headDim,
                              hp.indexerNHead, hp.indexerHeadSize,
                              startPos, seqLen, lw.compressRatio, nPools, nTopPools, stream,
                              engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                              engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                              outIsFp16 = qsaDirectF16,
                              qIsFp16 = qGateOutFp16, gateIsFp16 = qGateOutFp16,
                              kvScaleOffBytes = kvScaleOff,
                              scoreMaxRows = qsaScoreRows)
        usedSparse = true
        if qsaDirectF16:
          let outF16 = wantOutFp16
          gpuLinear(s0, engine.ws.xFp16.devPtr, lw.wo, seqLen, stream,
                    xIsFp16 = true, outIsFp16 = outF16)
          if hasLora:
            maybeLoraAdd(engine, s0, engine.ws.xFp16.devPtr, engine.lora.layers[layerIdx].wo,
                         seqLen, xIsFp16 = true, yIsFp16 = outF16)
          return outF16

  if not usedSparse:
    if useDevPos:
      gpuAttentionDevPos(s1, s0, kvKPtr, kvVPtr,
                         posPtr, hp.nHead, hp.nHeadKv, hp.headDim, seqLen, stream,
                         engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                         engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                         kvScaleOffBytes = kvScaleOff)
    else:
      let attnDirectF16 = canLinearWmmaFp16X(lw.wo, seqLen) and
                          engine.ws.xFp16.devPtr != nil and
                          engine.ws.xFp16.sizeBytes >= seqLen * hp.nHead * hp.headDim * sizeof(uint16) and
                          canAttentionDirectFp16Out(hp.nHead, hp.nHeadKv, hp.headDim, startPos, seqLen)
      let attnDst = if attnDirectF16: engine.ws.xFp16.devPtr else: s1
      gpuAttention(attnDst, s0, attnKPtr, attnVPtr,
                   hp.nHead, hp.nHeadKv, hp.headDim, startPos, seqLen, stream,
                   engine.ws.attnSplitAcc.devPtr, engine.ws.attnSplitMax.devPtr,
                   engine.ws.attnSplitSum.devPtr, gate = gatePtr,
                   outIsFp16 = attnDirectF16,
                   qIsFp16 = qGateOutFp16, gateIsFp16 = qGateOutFp16,
                   kvScaleOffBytes = kvScaleOff)
      if attnDirectF16:
        let outF16 = wantOutFp16
        gpuLinear(s0, engine.ws.xFp16.devPtr, lw.wo, seqLen, stream,
                  xIsFp16 = true, outIsFp16 = outF16)
        if hasLora:
          maybeLoraAdd(engine, s0, engine.ws.xFp16.devPtr, engine.lora.layers[layerIdx].wo,
                       seqLen, xIsFp16 = true, yIsFp16 = outF16)
        return outF16

  # Output projection into s0.
  linearWithTempFp16X(engine, s0, s1, lw.wo, seqLen, stream)
  if hasLora:
    maybeLoraAdd(engine, s0, s1, engine.lora.layers[layerIdx].wo, seqLen)

proc runGatedAttentionKvOnly(engine: var HippoEngine, lw: GpuLayer, layerIdx: int,
                             hp: HParams, startPos, seqLen: int,
                             isQwen4 = false, useDevPos = false,
                             slotIdx = 0, isBatch = false, multiTokPerSlot = false,
                             xFp16Precomputed = false) =
  ## Populate K/V (and optional Qwen4 QSA indexer K/pool) caches without Q projection, attention, or Wo.
  let stream = engine.ws.stream
  let xNorm = engine.ws.act1.devPtr
  let s1 = engine.ws.scratch1.devPtr
  let s3 = engine.ws.scratch3.devPtr
  let posPtr = engine.ws.posBuf.devPtr
  let kvDim = hp.nHeadKv * hp.headDim
  let ropeDim = if hp.ropeDim > 0: hp.ropeDim else: hp.headDim
  let neox = hp.arch in ["qwen3", "qwen35", "qwen35moe", "qwen4exp"]
  let kvSlot = engine.kv.attnLayerMap[layerIdx]
  let kvSlotB = engine.kv.kvSlotBytes
  let kvScaleOff = engine.kv.kvScaleOffBytes
  let hasLora = engine.lora.active and layerIdx >= 0 and layerIdx < engine.lora.layers.len
  let kvKPtr = if isBatch: engine.kv.k[kvSlot].devPtr
               else: slotDevPtr(engine.kv.k[kvSlot], slotIdx, engine.kv.kvSlotBytes)
  let kvVPtr = if isBatch: engine.kv.v[kvSlot].devPtr
               else: slotDevPtr(engine.kv.v[kvSlot], slotIdx, engine.kv.kvSlotBytes)
  let idxKPtr = if isBatch: engine.kv.idxK[kvSlot].devPtr
                else: slotDevPtr(engine.kv.idxK[kvSlot], slotIdx, engine.kv.idxKSlotBytes)
  let idxKPoolPtr = if kvSlot < engine.kv.idxKPool.len:
                      (if isBatch: engine.kv.idxKPool[kvSlot].devPtr
                       else: slotDevPtr(engine.kv.idxKPool[kvSlot], slotIdx, engine.kv.idxKPoolSlotBytes[kvSlot]))
                    else: nil
  let canPoolCache = idxKPoolPtr != nil and lw.compressRatio > 0 and
                     lw.indexerKNorm.devPtr != nil and hp.indexerHeadSize <= 256
  let hasIdxK = isQwen4 and lw.indexerKProj.buf.devPtr != nil and idxKPtr != nil

  var xF16: pointer = nil
  if (not isBatch) and (not useDevPos) and seqLen >= PrefillWmmaMinSeq and engine.ws.xFp16.devPtr != nil and
     engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
     (canLinearWmmaFp16X(lw.wk, seqLen) or canLinearWmmaFp16X(lw.wv, seqLen) or
      (hasIdxK and canLinearWmmaFp16X(lw.indexerKProj, seqLen))):
    xF16 = engine.ws.xFp16.devPtr
    if not xFp16Precomputed:
      gpuConvertF32ToF16(xF16, xNorm, seqLen * hp.nEmb, stream)

  if xF16 != nil:
    linearMaybeFp16X(s1, xNorm, xF16, lw.wk, seqLen, stream)
    linearMaybeFp16X(s3, xNorm, xF16, lw.wv, seqLen, stream)
    if hasLora:
      maybeLoraAddDual(engine, s1, s3, xF16,
                       engine.lora.layers[layerIdx].wk,
                       engine.lora.layers[layerIdx].wv, seqLen, xIsFp16 = true)
  else:
    gpuLinearDual(s1, s3, xNorm, lw.wk, lw.wv, seqLen, stream)
    if hasLora:
      maybeLoraAddDual(engine, s1, s3, xNorm,
                       engine.lora.layers[layerIdx].wk,
                       engine.lora.layers[layerIdx].wv, seqLen)

  if isBatch:
    gpuPrepKvRmsRopeStoreBatched(kvKPtr, kvVPtr, s1, s3, lw.attnKNorm.devPtr,
                                 engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                 hp.nHeadKv, hp.headDim, ropeDim, engine.maxContextLen, seqLen,
                                 hp.rmsEps, hp.ropeFreqBase, neox, stream,
                                 kvSlotBytes = kvSlotB, kvScaleOffBytes = kvScaleOff)
    if hasIdxK:
      gpuLinear(s1, xNorm, lw.indexerKProj, seqLen, stream)
      let maxPools = if lw.compressRatio > 0: engine.maxContextLen div lw.compressRatio else: 0
      if (not multiTokPerSlot) and canPoolCache and maxPools > 0:
        gpuStoreIdxKRawAndPoolBatched(idxKPtr, idxKPoolPtr, s1, lw.indexerKNorm.devPtr,
                                      engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                      hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                      engine.maxContextLen, maxPools, seqLen,
                                      hp.rmsEps, hp.ropeFreqBase, stream)
      else:
        gpuStoreIdxKRawBatched(idxKPtr, s1, engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                               hp.indexerHeadSize, engine.maxContextLen, seqLen, stream)
        if multiTokPerSlot and canPoolCache and maxPools > 0:
          gpuQsaPoolCompletedBatched(idxKPtr, idxKPoolPtr, lw.indexerKNorm.devPtr,
                                     engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
                                     hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                     engine.maxContextLen, maxPools, seqLen,
                                     hp.rmsEps, hp.ropeFreqBase, stream)
    return

  let ropeOffKv = if slotIdx < engine.slotRopePosOffset.len: engine.slotRopePosOffset[slotIdx] else: 0
  let useMropeKv = (not useDevPos) and (not isBatch) and (engine.activeChunkHasMrope or ropeOffKv != 0)
  let (kvSec0, kvSec1, kvSec2) = mropeSections(hp)
  if (not useMropeKv) and hp.headDim <= GpuBlockSize:
    if useDevPos:
      gpuPrepKvRmsRopeStoreDevPos(kvKPtr, kvVPtr,
                                  s1, s3, lw.attnKNorm.devPtr, posPtr,
                                  hp.nHeadKv, hp.headDim, ropeDim, seqLen,
                                  hp.rmsEps, hp.ropeFreqBase, neox, stream,
                                  kvScaleOffBytes = kvScaleOff)
    else:
      gpuPrepKvRmsRopeStore(kvKPtr, kvVPtr,
                            s1, s3, lw.attnKNorm.devPtr,
                            hp.nHeadKv, hp.headDim, ropeDim, startPos, seqLen,
                            hp.rmsEps, hp.ropeFreqBase, neox, stream,
                            kvScaleOffBytes = kvScaleOff)
  else:
    if lw.attnKNorm.devPtr != nil:
      gpuRmsNormHeads(s1, lw.attnKNorm.devPtr, hp.nHeadKv, hp.headDim, seqLen, hp.rmsEps, stream)
    if useDevPos:
      gpuRopeDevPos(s1, posPtr, hp.nHeadKv, hp.headDim, ropeDim, seqLen, hp.ropeFreqBase, neox, stream)
      gpuStoreKvDevPos(kvKPtr, kvVPtr, s1, s3, posPtr, kvDim, seqLen, stream,
                       kvScaleOffBytes = kvScaleOff)
    elif engine.activeChunkHasMrope:
      gpuImRope(s1, engine.ws.mropePosBuf.devPtr, hp.nHeadKv, hp.headDim, ropeDim, seqLen,
                kvSec0, kvSec1, kvSec2, hp.ropeFreqBase, stream)
      gpuStoreKv(kvKPtr, kvVPtr, s1, s3, kvDim, startPos, seqLen, stream,
                 kvScaleOffBytes = kvScaleOff)
    else:
      gpuRope(s1, hp.nHeadKv, hp.headDim, ropeDim, startPos + ropeOffKv, seqLen, hp.ropeFreqBase, neox, stream)
      gpuStoreKv(kvKPtr, kvVPtr, s1, s3, kvDim, startPos, seqLen, stream,
                 kvScaleOffBytes = kvScaleOff)

  if hasIdxK:
    linearMaybeFp16X(s1, xNorm, xF16, lw.indexerKProj, seqLen, stream)
    if useDevPos:
      if canPoolCache and seqLen == 1:
        gpuStoreIdxKRawAndPool1DevPos(idxKPtr, idxKPoolPtr, s1, lw.indexerKNorm.devPtr, posPtr,
                                      hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                      hp.rmsEps, hp.ropeFreqBase, stream)
      else:
        gpuStoreIdxKRawDevPos(idxKPtr, s1, posPtr,
                              hp.indexerHeadSize, seqLen, stream)
        if canPoolCache:
          gpuQsaPoolKeysIncDevPos(idxKPoolPtr, idxKPtr, lw.indexerKNorm.devPtr, posPtr,
                                  hp.indexerHeadSize, lw.compressRatio, ropeDim, seqLen,
                                  hp.rmsEps, hp.ropeFreqBase, stream)
    else:
      gpuStoreIdxKRaw(idxKPtr, s1, hp.indexerHeadSize, startPos, seqLen, stream)
      if canPoolCache:
        let totalCtx = startPos + seqLen
        let firstPool = startPos div lw.compressRatio
        let newPools = (totalCtx div lw.compressRatio) - firstPool
        if newPools > 0:
          if useMropeKv:
            uploadPoolMropePos(engine, slotIdx, lw.compressRatio, firstPool, newPools)
            gpuQsaPoolKeysMrope(idxKPoolPtr, idxKPtr, lw.indexerKNorm.devPtr,
                                engine.ws.qsaPoolMropePosBuf.devPtr,
                                hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                firstPool, newPools, kvSec0, kvSec1, kvSec2,
                                hp.rmsEps, hp.ropeFreqBase, stream)
          else:
            gpuQsaPoolKeysRange(idxKPoolPtr, idxKPtr, lw.indexerKNorm.devPtr,
                                hp.indexerHeadSize, lw.compressRatio, ropeDim,
                                firstPool, newPools, hp.rmsEps, hp.ropeFreqBase, stream)

proc runDeltaNet(engine: var HippoEngine, lw: GpuLayer, layerIdx: int,
                 hp: HParams, seqLen: int, isQwen4 = false, saveSnap = false,
                 slotIdx = 0, isBatch = false, xFp16Precomputed = false,
                 wantOutFp16 = false, batchVerifyLen = 1): bool {.discardable.} =
  ## Execute Gated DeltaNet recurrent attention into scratch0; returns true if scratch0 is FP16.
  let stream = engine.ws.stream
  let xNorm = engine.ws.act1.devPtr
  let s0 = engine.ws.scratch0.devPtr
  let s1 = engine.ws.scratch1.devPtr
  let s2 = engine.ws.scratch2.devPtr
  let s3 = engine.ws.scratch3.devPtr
  let ssmSlot = engine.ssm.ssmLayerMap[layerIdx]
  let hasLora = engine.lora.active and layerIdx >= 0 and layerIdx < engine.lora.layers.len
  let maxSnapSteps = max(engine.ssm.snapMaxSteps, 1)
  let useReplay = useDeltaNetSnap0Replay(hp)
  let replayCap = max(engine.ssm.snapReplayCap, max(maxSnapSteps, 1))
  let replaySlotElems = int64(replayCap) * int64(deltaNetReplayStepElems(hp.ssmGroupCount,
    if hp.ssmDtRank > 0: hp.ssmDtRank else: hp.ssmGroupCount))
  let convSnapPtr = if saveSnap and ssmSlot < engine.ssm.convSnap.len:
    if isBatch:
      engine.ssm.convSnap[ssmSlot].devPtr
    else:
      cast[pointer](cast[uint](engine.ssm.convSnap[ssmSlot].devPtr) +
                    uint(slotIdx * maxSnapSteps * engine.ssm.convSlotBytes))
  else: nil
  let recSnapPtr = if saveSnap and ssmSlot < engine.ssm.recSnap.len:
    if isBatch:
      engine.ssm.recSnap[ssmSlot].devPtr
    elif useReplay:
      recSlotAltPtr(engine, ssmSlot, slotIdx)
    else:
      cast[pointer](cast[uint](engine.ssm.recSnap[ssmSlot].devPtr) +
                    uint(slotIdx * maxSnapSteps * engine.ssm.recSlotBytes))
  else: nil
  let recReplayPtr = if saveSnap and useReplay and ssmSlot < engine.ssm.recReplay.len:
    if isBatch:
      engine.ssm.recReplay[ssmSlot].devPtr
    else:
      cast[pointer](cast[uint](engine.ssm.recReplay[ssmSlot].devPtr) +
                    uint(int(replaySlotElems) * slotIdx * sizeof(float32)))
  else: nil
  let convStPtr = if isBatch: engine.ssm.convState[ssmSlot].devPtr
                  else: slotDevPtr(engine.ssm.convState[ssmSlot], slotIdx, engine.ssm.convSlotBytes)
  let recStPtr = if isBatch: engine.ssm.recState[ssmSlot].devPtr
                 else: recSlotCurPtr(engine, ssmSlot, slotIdx)
  let recAltBatchPtr = if isBatch and useReplay and ssmSlot < engine.ssm.recSnap.len:
                         engine.ssm.recSnap[ssmSlot].devPtr
                       else: nil
  let convSlotElems = int64(engine.ssm.convSlotBytes div sizeof(float32))
  let recSlotElems = int64(engine.ssm.recSlotBytes div sizeof(float32))
  let batchSlots = if isBatch and batchVerifyLen > 1: seqLen div batchVerifyLen else: seqLen

  let nKHeads = hp.ssmGroupCount
  let headDim = hp.ssmStateSize
  let nVHeads = hp.ssmDtRank
  let qDim = nKHeads * headDim
  let vDim = hp.ssmInnerSize
  let convDim = 2 * qDim + vDim

  # QKV (+ optional fused Z gate) projection -> conv1d + SiLU -> Q, K, V (+ L2 norm).
  let hasFusedZ = lw.wqkvGate.buf.devPtr != nil
  let canFuseConv = headDim <= GpuBlockSize and (headDim and 31) == 0 and (vDim mod headDim) == 0
  let dualMaxSeq = when HasWmma16:
    if gpuSupportsWmma16() and lw.wqkv.qType in [GgmlTypeQ4K, GgmlTypeQ6K] and
       lw.ssmGate.qType in [GgmlTypeQ4K, GgmlTypeQ6K] and
       lw.wqkv.nRows >= 512 and lw.ssmGate.nRows >= 512 and
       lw.wqkv.nCols >= 1024 and (lw.wqkv.nCols and 255) == 0:
      32
    elif gpuSupportsSmallWmma16():
      4
    else:
      8
  else:
    8
  let headVecBytes = seqLen * nVHeads * sizeof(float32)
  let gatePtr = s3
  let betaPtr = cast[pointer](cast[uint](s3) + uint(headVecBytes))
  let wyWorkOff = ((2 * headVecBytes + 255) div 256) * 256
  let wyWorkPtr = if engine.ws.scratch3.sizeBytes > wyWorkOff:
    cast[pointer](cast[uint](s3) + uint(wyWorkOff))
  else: nil
  let wyWorkBytes = max(0, engine.ws.scratch3.sizeBytes - wyWorkOff)
  let useWyFp16 = (not isBatch) and canFuseConv and
                  hp.ssmConvKernel == 4 and recSnapPtr == nil and convSnapPtr == nil and
                  wyWorkPtr != nil and
                  canDeltaNetWyPrefill(headDim, headDim, nVHeads, seqLen, wyWorkBytes)
  let canDualQkvZ = (not hasFusedZ) and (not useWyFp16) and
                    seqLen >= 1 and seqLen <= dualMaxSeq and
                    engine.ws.hcScratch.devPtr != nil and
                    engine.ws.hcScratch.sizeBytes >= seqLen * vDim * sizeof(float32)
  let qBytes = seqLen * qDim * (if useWyFp16: sizeof(uint16) else: sizeof(float32))
  let qPtr = s0
  let kPtr = cast[pointer](cast[uint](s0) + uint(qBytes))
  let vPtr = cast[pointer](cast[uint](s0) + uint(2 * qBytes))
  let hasSsmBaLora = hasLora and engine.lora.layers[layerIdx].hasSsmBaLora
  var fusedBaDone = false
  var zIsFp16 = false
  let hasBaPacked = lw.ssmBetaAlpha.buf.devPtr != nil
  let hasBaSplit = (not hasBaPacked) and lw.ssmAlpha.qType == lw.ssmBeta.qType and
                   lw.ssmBeta.buf.devPtr != nil and lw.ssmAlpha.buf.devPtr != nil
  let baQType = if hasBaPacked: lw.ssmBetaAlpha.qType elif hasBaSplit: lw.ssmBeta.qType else: -1'i32
  let baWBeta = if hasBaPacked: lw.ssmBetaAlpha.buf.devPtr else: lw.ssmBeta.buf.devPtr
  let baWAlpha = if hasBaPacked: nil else: lw.ssmAlpha.buf.devPtr
  let baIsSplit = hasBaSplit
  let canFuseDualBa = (not hasSsmBaLora) and (hasBaPacked or hasBaSplit) and
                      canLinearDualPlusBetaAlpha(lw.wqkv, lw.ssmGate, baQType, nVHeads, seqLen)
  let canFuseSingleBa = (not hasSsmBaLora) and (hasBaPacked or hasBaSplit) and
                        canLinearPlusBetaAlpha(lw.wqkvGate, baQType, nVHeads, seqLen)
  var zPtr: pointer
  var xF16: pointer = nil
  let dnF16MinSeq = when HasWmma16 and HippoRuntime == "CUDA":
    (if gpuSupportsSmallWmma16(): 32 else: PrefillWmmaMinSeq)
  else: 64
  if (not isBatch) and seqLen >= dnF16MinSeq and engine.ws.xFp16.devPtr != nil and
     engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16):
    let qkvCanF16 = (hasFusedZ and canLinearWmmaFp16X(lw.wqkvGate, seqLen)) or
                    ((not hasFusedZ) and (canLinearWmmaFp16X(lw.wqkv, seqLen) or canLinearWmmaFp16X(lw.ssmGate, seqLen)))
    if qkvCanF16:
      xF16 = engine.ws.xFp16.devPtr
      if not xFp16Precomputed:
        gpuConvertF32ToF16(xF16, xNorm, seqLen * hp.nEmb, stream)
  elif (isBatch or (seqLen >= 2 and seqLen <= 4)) and xFp16Precomputed and seqLen >= 2 and seqLen <= 32 and
       engine.ws.xFp16.devPtr != nil and
       engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16):
    xF16 = engine.ws.xFp16.devPtr
  var dnTmpWqkv, dnTmpZ, dnTmpAlpha, dnTmpBeta: pointer = nil
  if (not isBatch) and canFuseConv and (not hasFusedZ) and (not canDualQkvZ) and
     hasLora and xF16 != nil and seqLen >= 64:
    let pQkv = engine.lora.layers[layerIdx].wqkv
    let pZ = engine.lora.layers[layerIdx].ssmGate
    let pAl = engine.lora.layers[layerIdx].ssmAlpha
    let pBe = engine.lora.layers[layerIdx].ssmBeta
    let aQkv = pQkv.rank > 0 and pQkv.a.devPtr != nil and pQkv.scale != 0.0'f32
    let aZ = pZ.rank > 0 and pZ.a.devPtr != nil and pZ.scale != 0.0'f32
    let aAl = pAl.rank > 0 and pAl.a.devPtr != nil and pAl.scale != 0.0'f32
    let aBe = pBe.rank > 0 and pBe.a.devPtr != nil and pBe.scale != 0.0'f32
    if aQkv and aZ and aAl and aBe:
      let maxR = max(max(pQkv.rank, pZ.rank), max(pAl.rank, pBe.rank))
      let needBytes = seqLen * (pQkv.rank + pZ.rank + pAl.rank + pBe.rank) * sizeof(float32)
      if canLoraMultiAWmma(hp.nEmb, seqLen, true, maxR) and engine.ws.loraTmp.sizeBytes >= needBytes:
        dnTmpWqkv = engine.ws.loraTmp.devPtr
        dnTmpZ = cast[pointer](cast[uint](dnTmpWqkv) + uint(seqLen * pQkv.rank * sizeof(float32)))
        dnTmpAlpha = cast[pointer](cast[uint](dnTmpZ) + uint(seqLen * pZ.rank * sizeof(float32)))
        dnTmpBeta = cast[pointer](cast[uint](dnTmpAlpha) + uint(seqLen * pAl.rank * sizeof(float32)))
        withStage(psTrunkLora, stream):
          gpuLoraProjectQuadA(dnTmpWqkv, dnTmpZ, dnTmpAlpha, dnTmpBeta, xF16,
                              pQkv.a.devPtr, pZ.a.devPtr, pAl.a.devPtr, pBe.a.devPtr,
                              hp.nEmb, pQkv.rank, pZ.rank, pAl.rank, pBe.rank, seqLen,
                              xIsFp16 = true, stream = stream)
    elif aQkv and aZ and (not hasSsmBaLora):
      let maxR = max(pQkv.rank, pZ.rank)
      let needBytes = seqLen * (pQkv.rank + pZ.rank) * sizeof(float32)
      if canLoraMultiAWmma(hp.nEmb, seqLen, true, maxR) and engine.ws.loraTmp.sizeBytes >= needBytes:
        dnTmpWqkv = engine.ws.loraTmp.devPtr
        dnTmpZ = cast[pointer](cast[uint](dnTmpWqkv) + uint(seqLen * pQkv.rank * sizeof(float32)))
        withStage(psTrunkLora, stream):
          gpuLoraProjectDualA(dnTmpWqkv, dnTmpZ, xF16, pQkv.a.devPtr, pZ.a.devPtr,
                              hp.nEmb, pQkv.rank, pZ.rank, seqLen, xIsFp16 = true, stream = stream)
  if isBatch:
    template launchBatchConv(zOutPtr, inPtr: pointer, inStrideVal: int) =
      if batchVerifyLen > 1:
        let compactConvSnap = convSnapPtr != nil and hp.ssmConvKernel == 4 and
          batchVerifyLen >= 2 and batchVerifyLen <= 4 and
          useDeltaNetSnap0Replay(hp) and engine.ssm.recReplay.len == engine.ssm.recState.len and
          (engine.ssm.convSlotBytes mod 48) == 0 and engine.ssm.convDstPtrTable.devPtr != nil
        gpuConv1dSiluSplitL2NormBatchedMtp(convStPtr, qPtr, kPtr, vPtr, zOutPtr, inPtr,
                                           lw.ssmConv1dW.devPtr, engine.ws.batchSlotIdBuf.devPtr,
                                           convSlotElems, inStrideVal, nKHeads, headDim, vDim,
                                           hp.ssmConvKernel, batchSlots, batchVerifyLen,
                                           maxSnapSteps, hp.rmsEps, stream, snapOut = convSnapPtr,
                                           compactSnap = compactConvSnap)
      else:
        gpuConv1dSiluSplitL2NormBatched(convStPtr, qPtr, kPtr, vPtr, zOutPtr, inPtr,
                                        lw.ssmConv1dW.devPtr, engine.ws.batchSlotBuf.devPtr,
                                        convSlotElems, inStrideVal, nKHeads, headDim, vDim,
                                        hp.ssmConvKernel, seqLen, hp.rmsEps, stream)
    if hasFusedZ:
      if not hasLora:
        zPtr = engine.ws.hcScratch.devPtr
        if canFuseSingleBa:
          gpuLinearPlusBetaAlpha(s1, gatePtr, betaPtr, xNorm, lw.wqkvGate,
                                 baWBeta, baWAlpha, lw.ssmDtBias.devPtr, lw.ssmA.devPtr,
                                 baQType, nVHeads, baIsSplit, seqLen, stream)
          fusedBaDone = true
          launchBatchConv(zPtr, s1, convDim + vDim)
        else:
          gpuLinear(s3, xNorm, lw.wqkvGate, seqLen, stream)
          launchBatchConv(zPtr, s3, convDim + vDim)
      else:
        gpuLinear(s3, xNorm, lw.wqkvGate, seqLen, stream)
        zPtr = engine.ws.hcScratch.devPtr
        gpuSplitCols(s1, zPtr, s3, convDim, vDim, seqLen, stream)
        if hasSsmBaLora and seqLen >= 2 and seqLen < 32:
          let p0q = engine.lora.layers[layerIdx].wqkv
          let p1q = engine.lora.layers[layerIdx].ssmGate
          let p2q = engine.lora.layers[layerIdx].ssmAlpha
          let p3q = engine.lora.layers[layerIdx].ssmBeta
          let maxRq = max(max(p0q.rank, p1q.rank), max(p2q.rank, p3q.rank))
          let fuseQuadGate = canLoraAddQuadFusedGate(hp.nEmb, p2q.outDim, p3q.outDim,
                                                     p2q.rank, p3q.rank, maxRq, seqLen) and
                             p2q.outDim == nVHeads and p2q.a.devPtr != nil and p2q.scale != 0.0'f32 and
                             p3q.a.devPtr != nil and p3q.scale != 0.0'f32
          if lw.ssmBetaAlpha.buf.devPtr != nil:
            gpuLinear(s2, xNorm, lw.ssmBetaAlpha, seqLen, stream)
            if fuseQuadGate:
              maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, xNorm,
                               p0q, p1q, p2q, p3q, seqLen,
                               baRawPacked = s2, dtBias = lw.ssmDtBias.devPtr, ssmA = lw.ssmA.devPtr)
            else:
              gpuSplitCols(betaPtr, gatePtr, s2, nVHeads, nVHeads, seqLen, stream)
              maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, xNorm,
                               p0q, p1q, p2q, p3q, seqLen)
              gpuDeltaNetGate(gatePtr, betaPtr, gatePtr, lw.ssmDtBias.devPtr,
                              lw.ssmA.devPtr, betaPtr, nVHeads, seqLen, stream)
          else:
            gpuLinear(gatePtr, xNorm, lw.ssmAlpha, seqLen, stream)
            gpuLinear(betaPtr, xNorm, lw.ssmBeta, seqLen, stream)
            if fuseQuadGate:
              maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, xNorm,
                               p0q, p1q, p2q, p3q, seqLen,
                               dtBias = lw.ssmDtBias.devPtr, ssmA = lw.ssmA.devPtr)
            else:
              maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, xNorm,
                               p0q, p1q, p2q, p3q, seqLen)
              gpuDeltaNetGate(gatePtr, betaPtr, gatePtr, lw.ssmDtBias.devPtr,
                              lw.ssmA.devPtr, betaPtr, nVHeads, seqLen, stream)
          fusedBaDone = true
        else:
          maybeLoraAddDual(engine, s1, zPtr, xNorm,
                           engine.lora.layers[layerIdx].wqkv,
                           engine.lora.layers[layerIdx].ssmGate, seqLen)
        launchBatchConv(nil, s1, convDim)
    else:
      if canDualQkvZ:
        zPtr = engine.ws.hcScratch.devPtr
        let dualF16 = xF16 != nil and canLinearPipeWDualFp16X(lw.wqkv, lw.ssmGate, seqLen)
        if canFuseDualBa and (not dualF16):
          gpuLinearDualPlusBetaAlpha(s1, zPtr, gatePtr, betaPtr, xNorm, lw.wqkv, lw.ssmGate,
                                     baWBeta, baWAlpha, lw.ssmDtBias.devPtr, lw.ssmA.devPtr,
                                     baQType, nVHeads, baIsSplit, seqLen, stream)
          fusedBaDone = true
          if hasLora:
            maybeLoraAddDual(engine, s1, zPtr, xNorm,
                             engine.lora.layers[layerIdx].wqkv,
                             engine.lora.layers[layerIdx].ssmGate, seqLen)
        else:
          let dualX = if dualF16: xF16 else: xNorm
          gpuLinearDual(s1, zPtr, dualX, lw.wqkv, lw.ssmGate, seqLen, stream,
                        xIsFp16 = dualF16)
          if hasLora:
            if hasSsmBaLora and seqLen >= 2 and seqLen < 32:
              let baUseF16 = xF16 != nil and
                ((lw.ssmBetaAlpha.buf.devPtr != nil and
                  (canLinearF32SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
                   canLinearBf16SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
                   canLinearQ8_0SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
                   canLinearWmmaFp16X(lw.ssmBetaAlpha, seqLen))) or
                 (lw.ssmBetaAlpha.buf.devPtr == nil and
                  (canLinearF32SmallRowFp16X(lw.ssmAlpha, seqLen) or
                   canLinearBf16SmallRowFp16X(lw.ssmAlpha, seqLen) or
                   canLinearQ8_0SmallRowFp16X(lw.ssmAlpha, seqLen) or
                   canLinearWmmaFp16X(lw.ssmAlpha, seqLen)) and
                  (canLinearF32SmallRowFp16X(lw.ssmBeta, seqLen) or
                   canLinearBf16SmallRowFp16X(lw.ssmBeta, seqLen) or
                   canLinearQ8_0SmallRowFp16X(lw.ssmBeta, seqLen) or
                   canLinearWmmaFp16X(lw.ssmBeta, seqLen))))
              let baX = if baUseF16: xF16 else: xNorm
              let p0q = engine.lora.layers[layerIdx].wqkv
              let p1q = engine.lora.layers[layerIdx].ssmGate
              let p2q = engine.lora.layers[layerIdx].ssmAlpha
              let p3q = engine.lora.layers[layerIdx].ssmBeta
              let maxRq = max(max(p0q.rank, p1q.rank), max(p2q.rank, p3q.rank))
              let fuseQuadGate = canLoraAddQuadFusedGate(hp.nEmb, p2q.outDim, p3q.outDim,
                                                         p2q.rank, p3q.rank, maxRq, seqLen) and
                                 p2q.outDim == nVHeads and p2q.a.devPtr != nil and p2q.scale != 0.0'f32 and
                                 p3q.a.devPtr != nil and p3q.scale != 0.0'f32
              if lw.ssmBetaAlpha.buf.devPtr != nil:
                gpuLinear(s2, baX, lw.ssmBetaAlpha, seqLen, stream, xIsFp16 = baUseF16)
                if fuseQuadGate:
                  maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, dualX,
                                   p0q, p1q, p2q, p3q, seqLen, xIsFp16 = dualF16,
                                   baRawPacked = s2, dtBias = lw.ssmDtBias.devPtr, ssmA = lw.ssmA.devPtr)
                else:
                  gpuSplitCols(betaPtr, gatePtr, s2, nVHeads, nVHeads, seqLen, stream)
                  maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, dualX,
                                   p0q, p1q, p2q, p3q, seqLen, xIsFp16 = dualF16)
                  gpuDeltaNetGate(gatePtr, betaPtr, gatePtr, lw.ssmDtBias.devPtr,
                                  lw.ssmA.devPtr, betaPtr, nVHeads, seqLen, stream)
              else:
                gpuLinear(gatePtr, baX, lw.ssmAlpha, seqLen, stream, xIsFp16 = baUseF16)
                gpuLinear(betaPtr, baX, lw.ssmBeta, seqLen, stream, xIsFp16 = baUseF16)
                if fuseQuadGate:
                  maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, dualX,
                                   p0q, p1q, p2q, p3q, seqLen, xIsFp16 = dualF16,
                                   dtBias = lw.ssmDtBias.devPtr, ssmA = lw.ssmA.devPtr)
                else:
                  maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, dualX,
                                   p0q, p1q, p2q, p3q, seqLen, xIsFp16 = dualF16)
                  gpuDeltaNetGate(gatePtr, betaPtr, gatePtr, lw.ssmDtBias.devPtr,
                                  lw.ssmA.devPtr, betaPtr, nVHeads, seqLen, stream)
              fusedBaDone = true
            else:
              maybeLoraAddDual(engine, s1, zPtr, dualX,
                               engine.lora.layers[layerIdx].wqkv,
                               engine.lora.layers[layerIdx].ssmGate,
                               seqLen, xIsFp16 = dualF16)
      else:
        gpuLinear(s1, xNorm, lw.wqkv, seqLen, stream)
        if hasLora:
          maybeLoraAdd(engine, s1, xNorm, engine.lora.layers[layerIdx].wqkv, seqLen)
      launchBatchConv(nil, s1, convDim)
  elif canFuseConv:
    if hasFusedZ:
      if seqLen == 1:
        let qkvzPtr = engine.ws.hcScratch.devPtr
        if canFuseSingleBa:
          gpuLinearPlusBetaAlpha(qkvzPtr, gatePtr, betaPtr, xNorm, lw.wqkvGate,
                                 baWBeta, baWAlpha, lw.ssmDtBias.devPtr, lw.ssmA.devPtr,
                                 baQType, nVHeads, baIsSplit, 1, stream)
          fusedBaDone = true
        else:
          gpuLinear(qkvzPtr, xNorm, lw.wqkvGate, 1, stream)
        zPtr = cast[pointer](cast[uint](qkvzPtr) + uint(convDim * sizeof(float32)))
        if hasLora:
          maybeLoraAddDual(engine, qkvzPtr, zPtr, xNorm,
                           engine.lora.layers[layerIdx].wqkv,
                           engine.lora.layers[layerIdx].ssmGate, 1)
        gpuConv1dSiluSplitL2Norm(convStPtr,
                                 qPtr, kPtr, vPtr, nil, qkvzPtr, lw.ssmConv1dW.devPtr,
                                 convDim + vDim, nKHeads, headDim, vDim, hp.ssmConvKernel,
                                 1, hp.rmsEps, stream, snapOut = convSnapPtr)
      elif not hasLora:
        zPtr = engine.ws.hcScratch.devPtr
        if canFuseSingleBa:
          gpuLinearPlusBetaAlpha(s1, gatePtr, betaPtr, xNorm, lw.wqkvGate,
                                 baWBeta, baWAlpha, lw.ssmDtBias.devPtr, lw.ssmA.devPtr,
                                 baQType, nVHeads, baIsSplit, seqLen, stream)
          fusedBaDone = true
          gpuConv1dSiluSplitL2Norm(convStPtr,
                                   qPtr, kPtr, vPtr, zPtr, s1, lw.ssmConv1dW.devPtr,
                                   convDim + vDim, nKHeads, headDim, vDim, hp.ssmConvKernel,
                                   seqLen, hp.rmsEps, stream, snapOut = convSnapPtr)
        else:
          let wqkvF16 = linearMaybeFp16X(s3, xNorm, xF16, lw.wqkvGate, seqLen, stream,
                                         outIsFp16 = useWyFp16)
          gpuConv1dSiluSplitL2Norm(convStPtr,
                                   qPtr, kPtr, vPtr, zPtr, s3, lw.ssmConv1dW.devPtr,
                                   convDim + vDim, nKHeads, headDim, vDim, hp.ssmConvKernel,
                                   seqLen, hp.rmsEps, stream, snapOut = convSnapPtr,
                                   inIsFp16 = wqkvF16, outIsFp16 = useWyFp16)
          zIsFp16 = useWyFp16
      else:
        linearMaybeFp16X(s3, xNorm, xF16, lw.wqkvGate, seqLen, stream)
        zPtr = engine.ws.hcScratch.devPtr
        gpuSplitCols(s1, zPtr, s3, convDim, vDim, seqLen, stream)
        if hasSsmBaLora and seqLen >= 2 and seqLen < 32:
          let qkvF16 = xF16 != nil
          let qkvX = if qkvF16: xF16 else: xNorm
          let baUseF16 = xF16 != nil and
            ((lw.ssmBetaAlpha.buf.devPtr != nil and
              (canLinearF32SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
               canLinearBf16SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
               canLinearQ8_0SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
               canLinearWmmaFp16X(lw.ssmBetaAlpha, seqLen))) or
             (lw.ssmBetaAlpha.buf.devPtr == nil and
              (canLinearF32SmallRowFp16X(lw.ssmAlpha, seqLen) or
               canLinearBf16SmallRowFp16X(lw.ssmAlpha, seqLen) or
               canLinearQ8_0SmallRowFp16X(lw.ssmAlpha, seqLen) or
               canLinearWmmaFp16X(lw.ssmAlpha, seqLen)) and
              (canLinearF32SmallRowFp16X(lw.ssmBeta, seqLen) or
               canLinearBf16SmallRowFp16X(lw.ssmBeta, seqLen) or
               canLinearQ8_0SmallRowFp16X(lw.ssmBeta, seqLen) or
               canLinearWmmaFp16X(lw.ssmBeta, seqLen))))
          let baX = if baUseF16: xF16 else: xNorm
          let p0q = engine.lora.layers[layerIdx].wqkv
          let p1q = engine.lora.layers[layerIdx].ssmGate
          let p2q = engine.lora.layers[layerIdx].ssmAlpha
          let p3q = engine.lora.layers[layerIdx].ssmBeta
          let maxRq = max(max(p0q.rank, p1q.rank), max(p2q.rank, p3q.rank))
          let fuseQuadGate = canLoraAddQuadFusedGate(hp.nEmb, p2q.outDim, p3q.outDim,
                                                     p2q.rank, p3q.rank, maxRq, seqLen) and
                             p2q.outDim == nVHeads and p2q.a.devPtr != nil and p2q.scale != 0.0'f32 and
                             p3q.a.devPtr != nil and p3q.scale != 0.0'f32
          if lw.ssmBetaAlpha.buf.devPtr != nil:
            gpuLinear(s2, baX, lw.ssmBetaAlpha, seqLen, stream, xIsFp16 = baUseF16)
            if fuseQuadGate:
              maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, qkvX,
                               p0q, p1q, p2q, p3q, seqLen, xIsFp16 = qkvF16,
                               baRawPacked = s2, dtBias = lw.ssmDtBias.devPtr, ssmA = lw.ssmA.devPtr)
            else:
              gpuSplitCols(betaPtr, gatePtr, s2, nVHeads, nVHeads, seqLen, stream)
              maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, qkvX,
                               p0q, p1q, p2q, p3q, seqLen, xIsFp16 = qkvF16)
              gpuDeltaNetGate(gatePtr, betaPtr, gatePtr, lw.ssmDtBias.devPtr,
                              lw.ssmA.devPtr, betaPtr, nVHeads, seqLen, stream)
          else:
            gpuLinear(gatePtr, baX, lw.ssmAlpha, seqLen, stream, xIsFp16 = baUseF16)
            gpuLinear(betaPtr, baX, lw.ssmBeta, seqLen, stream, xIsFp16 = baUseF16)
            if fuseQuadGate:
              maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, qkvX,
                               p0q, p1q, p2q, p3q, seqLen, xIsFp16 = qkvF16,
                               dtBias = lw.ssmDtBias.devPtr, ssmA = lw.ssmA.devPtr)
            else:
              maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, qkvX,
                               p0q, p1q, p2q, p3q, seqLen, xIsFp16 = qkvF16)
              gpuDeltaNetGate(gatePtr, betaPtr, gatePtr, lw.ssmDtBias.devPtr,
                              lw.ssmA.devPtr, betaPtr, nVHeads, seqLen, stream)
          fusedBaDone = true
        else:
          maybeLoraAddDual(engine, s1, zPtr, (if xF16 != nil: xF16 else: xNorm),
                           engine.lora.layers[layerIdx].wqkv,
                           engine.lora.layers[layerIdx].ssmGate,
                           seqLen, xIsFp16 = (xF16 != nil))
        gpuConv1dSiluSplitL2Norm(convStPtr,
                                 qPtr, kPtr, vPtr, nil, s1, lw.ssmConv1dW.devPtr,
                                 convDim, nKHeads, headDim, vDim, hp.ssmConvKernel,
                                 seqLen, hp.rmsEps, stream, snapOut = convSnapPtr,
                                 outIsFp16 = useWyFp16)
    else:
      var wqkvF16 = false
      if canDualQkvZ:
        zPtr = engine.ws.hcScratch.devPtr
        let dualF16 = xF16 != nil and canLinearPipeWDualFp16X(lw.wqkv, lw.ssmGate, seqLen)
        if canFuseDualBa and (not dualF16):
          gpuLinearDualPlusBetaAlpha(s1, zPtr, gatePtr, betaPtr, xNorm, lw.wqkv, lw.ssmGate,
                                     baWBeta, baWAlpha, lw.ssmDtBias.devPtr, lw.ssmA.devPtr,
                                     baQType, nVHeads, baIsSplit, seqLen, stream)
          fusedBaDone = true
          if hasLora:
            maybeLoraAddDual(engine, s1, zPtr, xNorm,
                             engine.lora.layers[layerIdx].wqkv,
                             engine.lora.layers[layerIdx].ssmGate, seqLen)
        else:
          let dualX = if dualF16: xF16 else: xNorm
          gpuLinearDual(s1, zPtr, dualX, lw.wqkv, lw.ssmGate, seqLen, stream,
                        xIsFp16 = dualF16)
          if hasLora:
            if hasSsmBaLora and seqLen >= 2 and seqLen < 32:
              let baUseF16 = xF16 != nil and
                ((lw.ssmBetaAlpha.buf.devPtr != nil and
                  (canLinearF32SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
                   canLinearBf16SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
                   canLinearQ8_0SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
                   canLinearWmmaFp16X(lw.ssmBetaAlpha, seqLen))) or
                 (lw.ssmBetaAlpha.buf.devPtr == nil and
                  (canLinearF32SmallRowFp16X(lw.ssmAlpha, seqLen) or
                   canLinearBf16SmallRowFp16X(lw.ssmAlpha, seqLen) or
                   canLinearQ8_0SmallRowFp16X(lw.ssmAlpha, seqLen) or
                   canLinearWmmaFp16X(lw.ssmAlpha, seqLen)) and
                  (canLinearF32SmallRowFp16X(lw.ssmBeta, seqLen) or
                   canLinearBf16SmallRowFp16X(lw.ssmBeta, seqLen) or
                   canLinearQ8_0SmallRowFp16X(lw.ssmBeta, seqLen) or
                   canLinearWmmaFp16X(lw.ssmBeta, seqLen))))
              let baX = if baUseF16: xF16 else: xNorm
              let p0q = engine.lora.layers[layerIdx].wqkv
              let p1q = engine.lora.layers[layerIdx].ssmGate
              let p2q = engine.lora.layers[layerIdx].ssmAlpha
              let p3q = engine.lora.layers[layerIdx].ssmBeta
              let maxRq = max(max(p0q.rank, p1q.rank), max(p2q.rank, p3q.rank))
              let fuseQuadGate = canLoraAddQuadFusedGate(hp.nEmb, p2q.outDim, p3q.outDim,
                                                         p2q.rank, p3q.rank, maxRq, seqLen) and
                                 p2q.outDim == nVHeads and p2q.a.devPtr != nil and p2q.scale != 0.0'f32 and
                                 p3q.a.devPtr != nil and p3q.scale != 0.0'f32
              if lw.ssmBetaAlpha.buf.devPtr != nil:
                gpuLinear(s2, baX, lw.ssmBetaAlpha, seqLen, stream, xIsFp16 = baUseF16)
                if fuseQuadGate:
                  maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, dualX,
                                   p0q, p1q, p2q, p3q, seqLen, xIsFp16 = dualF16,
                                   baRawPacked = s2, dtBias = lw.ssmDtBias.devPtr, ssmA = lw.ssmA.devPtr)
                else:
                  gpuSplitCols(betaPtr, gatePtr, s2, nVHeads, nVHeads, seqLen, stream)
                  maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, dualX,
                                   p0q, p1q, p2q, p3q, seqLen, xIsFp16 = dualF16)
                  gpuDeltaNetGate(gatePtr, betaPtr, gatePtr, lw.ssmDtBias.devPtr,
                                  lw.ssmA.devPtr, betaPtr, nVHeads, seqLen, stream)
              else:
                gpuLinear(gatePtr, baX, lw.ssmAlpha, seqLen, stream, xIsFp16 = baUseF16)
                gpuLinear(betaPtr, baX, lw.ssmBeta, seqLen, stream, xIsFp16 = baUseF16)
                if fuseQuadGate:
                  maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, dualX,
                                   p0q, p1q, p2q, p3q, seqLen, xIsFp16 = dualF16,
                                   dtBias = lw.ssmDtBias.devPtr, ssmA = lw.ssmA.devPtr)
                else:
                  maybeLoraAddQuad(engine, s1, zPtr, gatePtr, betaPtr, dualX,
                                   p0q, p1q, p2q, p3q, seqLen, xIsFp16 = dualF16)
                  gpuDeltaNetGate(gatePtr, betaPtr, gatePtr, lw.ssmDtBias.devPtr,
                                  lw.ssmA.devPtr, betaPtr, nVHeads, seqLen, stream)
              fusedBaDone = true
            else:
              maybeLoraAddDual(engine, s1, zPtr, dualX,
                               engine.lora.layers[layerIdx].wqkv,
                               engine.lora.layers[layerIdx].ssmGate,
                               seqLen, xIsFp16 = dualF16)
      else:
        wqkvF16 = linearMaybeFp16X(s1, xNorm, xF16, lw.wqkv, seqLen, stream,
                                   outIsFp16 = useWyFp16)
        if hasLora:
          if dnTmpWqkv != nil:
            let pQkv = engine.lora.layers[layerIdx].wqkv
            withStage(psTrunkLora, stream):
              gpuLoraProjectBAdd(s1, dnTmpWqkv, pQkv.bT.devPtr, pQkv.outDim, pQkv.rank, seqLen,
                                 pQkv.scale, stream = stream, yIsFp16 = wqkvF16)
          else:
            maybeLoraAdd(engine, s1, (if xF16 != nil: xF16 else: xNorm),
                         engine.lora.layers[layerIdx].wqkv, seqLen,
                         xIsFp16 = (xF16 != nil), yIsFp16 = wqkvF16)
      gpuConv1dSiluSplitL2Norm(convStPtr,
                               qPtr, kPtr, vPtr, nil, s1, lw.ssmConv1dW.devPtr,
                               convDim, nKHeads, headDim, vDim, hp.ssmConvKernel,
                               seqLen, hp.rmsEps, stream, snapOut = convSnapPtr,
                               inIsFp16 = wqkvF16, outIsFp16 = useWyFp16)
  else:
    if hasFusedZ:
      if seqLen == 1:
        let qkvzPtr = engine.ws.hcScratch.devPtr
        gpuLinear(qkvzPtr, xNorm, lw.wqkvGate, 1, stream)
        zPtr = cast[pointer](cast[uint](qkvzPtr) + uint(convDim * sizeof(float32)))
        if hasLora:
          maybeLoraAddDual(engine, qkvzPtr, zPtr, xNorm,
                           engine.lora.layers[layerIdx].wqkv,
                           engine.lora.layers[layerIdx].ssmGate, 1)
        gpuConv1dSilu(convStPtr, s0, qkvzPtr, lw.ssmConv1dW.devPtr,
                      convDim, hp.ssmConvKernel, 1, stream, snapOut = convSnapPtr)
      else:
        gpuLinear(s3, xNorm, lw.wqkvGate, seqLen, stream)
        zPtr = engine.ws.hcScratch.devPtr
        gpuSplitCols(s1, zPtr, s3, convDim, vDim, seqLen, stream)
        if hasLora:
          maybeLoraAdd(engine, s1, xNorm, engine.lora.layers[layerIdx].wqkv, seqLen)
          maybeLoraAdd(engine, zPtr, xNorm, engine.lora.layers[layerIdx].ssmGate, seqLen)
        gpuConv1dSilu(convStPtr, s2, s1, lw.ssmConv1dW.devPtr,
                      convDim, hp.ssmConvKernel, seqLen, stream, snapOut = convSnapPtr)
    else:
      gpuLinear(s1, xNorm, lw.wqkv, seqLen, stream)
      if hasLora:
        maybeLoraAdd(engine, s1, xNorm, engine.lora.layers[layerIdx].wqkv, seqLen)
      gpuConv1dSilu(convStPtr,
                    (if seqLen == 1: s0 else: s2), s1, lw.ssmConv1dW.devPtr,
                    convDim, hp.ssmConvKernel, seqLen, stream, snapOut = convSnapPtr)

    if seqLen > 1:
      gpuSplitConvQkv(qPtr, kPtr, vPtr, s2, qDim, vDim, seqLen, stream)
      gpuL2NormHeads(qPtr, nKHeads, headDim, seqLen, hp.rmsEps, stream)
      gpuL2NormHeads(kPtr, nKHeads, headDim, seqLen, hp.rmsEps, stream)
    else:
      gpuL2NormHeads(qPtr, 2 * nKHeads, headDim, 1, hp.rmsEps, stream)

  # Compute alpha, betaRaw -> gate, beta packed in s3 (skipped if already fused above).
  if (not fusedBaDone) and (not hasSsmBaLora):
    if lw.ssmBetaAlpha.buf.devPtr != nil:
      if lw.ssmBetaAlpha.qType == GgmlTypeBF16:
        gpuDeltaNetBetaAlphaGateBf16(gatePtr, betaPtr, xNorm, lw.ssmBetaAlpha.buf.devPtr,
                                     lw.ssmDtBias.devPtr, lw.ssmA.devPtr,
                                     hp.nEmb, nVHeads, seqLen, stream)
        fusedBaDone = true
      else:
        let baF16 = xF16 != nil and canDeltaNetBaFp16X(lw.ssmBetaAlpha.qType, hp.nEmb, nVHeads, seqLen)
        fusedBaDone = gpuDeltaNetBetaAlphaGateQuant(
          gatePtr, betaPtr, (if baF16: xF16 else: xNorm), lw.ssmBetaAlpha.buf.devPtr, nil,
          lw.ssmDtBias.devPtr, lw.ssmA.devPtr, lw.ssmBetaAlpha.qType,
          hp.nEmb, nVHeads, seqLen, isSplit = false, stream,
          partBuf = s1, partBufBytes = engine.ws.scratch1.sizeBytes,
          xIsFp16 = baF16)
    elif lw.ssmAlpha.qType == lw.ssmBeta.qType:
      let baF16 = xF16 != nil and canDeltaNetBaFp16X(lw.ssmBeta.qType, hp.nEmb, nVHeads, seqLen)
      fusedBaDone = gpuDeltaNetBetaAlphaGateQuant(
        gatePtr, betaPtr, (if baF16: xF16 else: xNorm), lw.ssmBeta.buf.devPtr, lw.ssmAlpha.buf.devPtr,
        lw.ssmDtBias.devPtr, lw.ssmA.devPtr, lw.ssmBeta.qType,
        hp.nEmb, nVHeads, seqLen, isSplit = true, stream,
        partBuf = s1, partBufBytes = engine.ws.scratch1.sizeBytes,
        xIsFp16 = baF16)

  if not fusedBaDone:
    var alphaPtr = s1
    var betaRawPtr = cast[pointer](cast[uint](s1) + uint(headVecBytes))
    let baUseF16 = xF16 != nil and
      ((lw.ssmBetaAlpha.buf.devPtr != nil and
        (canLinearF32SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
         canLinearBf16SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
         canLinearQ8_0SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
         canLinearWmmaFp16X(lw.ssmBetaAlpha, seqLen))) or
       (lw.ssmBetaAlpha.buf.devPtr == nil and
        (canLinearF32SmallRowFp16X(lw.ssmAlpha, seqLen) or
         canLinearBf16SmallRowFp16X(lw.ssmAlpha, seqLen) or
         canLinearQ8_0SmallRowFp16X(lw.ssmAlpha, seqLen) or
         canLinearWmmaFp16X(lw.ssmAlpha, seqLen)) and
        (canLinearF32SmallRowFp16X(lw.ssmBeta, seqLen) or
         canLinearBf16SmallRowFp16X(lw.ssmBeta, seqLen) or
         canLinearQ8_0SmallRowFp16X(lw.ssmBeta, seqLen) or
         canLinearWmmaFp16X(lw.ssmBeta, seqLen))))
    let baX = if baUseF16: xF16 else: xNorm
    if lw.ssmBetaAlpha.buf.devPtr != nil:
      # Qwen4 packs [beta, alpha] in ssm_beta_alpha.weight.
      if seqLen == 1:
        gpuLinear(s1, xNorm, lw.ssmBetaAlpha, 1, stream)
        betaRawPtr = s1
        alphaPtr = cast[pointer](cast[uint](s1) + uint(headVecBytes))
      else:
        gpuLinear(s2, baX, lw.ssmBetaAlpha, seqLen, stream, xIsFp16 = baUseF16)
        gpuSplitCols(betaRawPtr, alphaPtr, s2, nVHeads, nVHeads, seqLen, stream)
    else:
      gpuLinear(alphaPtr, baX, lw.ssmAlpha, seqLen, stream, xIsFp16 = baUseF16)
      gpuLinear(betaRawPtr, baX, lw.ssmBeta, seqLen, stream, xIsFp16 = baUseF16)
    if hasSsmBaLora:
      if dnTmpAlpha != nil:
        let pAl = engine.lora.layers[layerIdx].ssmAlpha
        let pBe = engine.lora.layers[layerIdx].ssmBeta
        withStage(psTrunkLora, stream):
          gpuLoraProjectBAdd(alphaPtr, dnTmpAlpha, pAl.bT.devPtr, pAl.outDim, pAl.rank, seqLen, pAl.scale, stream = stream)
          gpuLoraProjectBAdd(betaRawPtr, dnTmpBeta, pBe.bT.devPtr, pBe.outDim, pBe.rank, seqLen, pBe.scale, stream = stream)
      else:
        maybeLoraAddDual(engine, alphaPtr, betaRawPtr, baX,
                         engine.lora.layers[layerIdx].ssmAlpha,
                         engine.lora.layers[layerIdx].ssmBeta,
                         seqLen, xIsFp16 = baUseF16)
    gpuDeltaNetGate(gatePtr, betaPtr, alphaPtr, lw.ssmDtBias.devPtr,
                    lw.ssmA.devPtr, betaRawPtr, nVHeads, seqLen, stream)

  # Compute Z gate before recurrence when unfused so DeltaNet + Gated RMSNorm fuse in one kernel.
  if not hasFusedZ and zPtr == nil:
    zPtr = s1
    zIsFp16 = linearMaybeFp16X(s1, xNorm, xF16, lw.ssmGate, seqLen, stream,
                               outIsFp16 = useWyFp16)
    if hasLora:
      if dnTmpZ != nil:
        let pZ = engine.lora.layers[layerIdx].ssmGate
        withStage(psTrunkLora, stream):
          gpuLoraProjectBAdd(s1, dnTmpZ, pZ.bT.devPtr, pZ.outDim, pZ.rank, seqLen,
                             pZ.scale, stream = stream, yIsFp16 = zIsFp16)
      else:
        maybeLoraAdd(engine, s1, (if xF16 != nil: xF16 else: xNorm),
                     engine.lora.layers[layerIdx].ssmGate, seqLen,
                     xIsFp16 = (xF16 != nil), yIsFp16 = zIsFp16)

  if isBatch:
    let dnWantF16 = canLinearPipeWFp16X(lw.ssmOut, seqLen)
    let dnF16Dst = if dnWantF16 and engine.ws.xFp16.devPtr != nil and
                      engine.ws.xFp16.sizeBytes >= seqLen * nVHeads * headDim * sizeof(uint16):
                     engine.ws.xFp16.devPtr
                   else: nil
    var dnOutIsF16 = false
    var dnOutPtr = s2
    if batchVerifyLen > 1:
      let pendPtr = if engine.ssm.batchHasPendingReplay: engine.ws.batchPendingReplayBuf.devPtr else: nil
      dnOutIsF16 = gpuDeltaNetStepGatedBatchedMtp(recStPtr, qPtr, kPtr, vPtr,
                                     gatePtr, betaPtr, zPtr, lw.ssmNorm.devPtr, s2,
                                     engine.ws.batchSlotIdBuf.devPtr, recSlotElems, replaySlotElems,
                                     nKHeads, nVHeads, headDim, headDim, batchSlots, batchVerifyLen,
                                     maxSnapSteps, hp.rmsEps, isQwen4, stream,
                                     snapOut = recSnapPtr, replayBuf = recReplayPtr,
                                     parityBuf = engine.ws.batchRecParityBuf.devPtr,
                                     pendingReplayBuf = pendPtr,
                                     outIsFp16 = dnWantF16,
                                     outFp16Buf = dnF16Dst)
      if dnOutIsF16 and dnF16Dst != nil:
        dnOutPtr = dnF16Dst
    else:
      dnOutIsF16 = gpuDeltaNetStepGatedBatched(recStPtr, qPtr, kPtr, vPtr,
                                  gatePtr, betaPtr, zPtr, lw.ssmNorm.devPtr, s2,
                                  engine.ws.batchSlotBuf.devPtr, recSlotElems,
                                  nKHeads, nVHeads, headDim, headDim, seqLen,
                                  hp.rmsEps, isQwen4, stream,
                                  altState = recAltBatchPtr,
                                  parityBuf = engine.ws.batchRecParityBuf.devPtr,
                                  outIsFp16 = dnWantF16)
    gpuLinear(s0, dnOutPtr, lw.ssmOut, seqLen, stream, xIsFp16 = dnOutIsF16)
    if hasLora:
      maybeLoraAdd(engine, s0, dnOutPtr, engine.lora.layers[layerIdx].ssmOut, seqLen, xIsFp16 = dnOutIsF16)
  elif headDim <= GpuBlockSize and headDim <= 256:
    let dnDirectF16Ptr = if canLinearWmmaFp16X(lw.ssmOut, seqLen) and
                            engine.ws.xFp16.devPtr != nil and
                            engine.ws.xFp16.sizeBytes >= seqLen * nVHeads * headDim * sizeof(uint16):
                           engine.ws.xFp16.devPtr
                         else: nil
    let wroteF16 = gpuDeltaNetStepGated(recStPtr, qPtr, kPtr, vPtr,
                                        gatePtr, betaPtr, zPtr, lw.ssmNorm.devPtr, s2,
                                        nKHeads, nVHeads, headDim, headDim, seqLen,
                                        hp.rmsEps, isQwen4, stream, snapOut = recSnapPtr,
                                        workBuf = wyWorkPtr, workBufBytes = wyWorkBytes,
                                        outFp16 = dnDirectF16Ptr,
                                        qkvIsFp16 = useWyFp16, zIsFp16 = zIsFp16,
                                        outRawIsFp16 = useWyFp16 and dnDirectF16Ptr != nil,
                                        replayBuf = recReplayPtr)
    if wroteF16:
      let outF16 = wantOutFp16
      gpuLinear(s0, dnDirectF16Ptr, lw.ssmOut, seqLen, stream,
                xIsFp16 = true, outIsFp16 = outF16)
      if hasLora:
        maybeLoraAdd(engine, s0, dnDirectF16Ptr, engine.lora.layers[layerIdx].ssmOut,
                     seqLen, xIsFp16 = true, yIsFp16 = outF16)
      return outF16
    else:
      linearWithTempFp16X(engine, s0, s2, lw.ssmOut, seqLen, stream)
      if hasLora:
        maybeLoraAdd(engine, s0, s2, engine.lora.layers[layerIdx].ssmOut, seqLen)
  else:
    gpuDeltaNetStep(recStPtr, qPtr, kPtr, vPtr,
                    gatePtr, betaPtr, s2, nKHeads, nVHeads, headDim, headDim, seqLen, stream,
                    snapOut = recSnapPtr)
    if isQwen4:
      gpuGatedRmsNormSigmoid(s3, s2, zPtr, lw.ssmNorm.devPtr, nVHeads, headDim, seqLen, hp.rmsEps, stream)
    else:
      gpuGatedRmsNorm(s3, s2, zPtr, lw.ssmNorm.devPtr, nVHeads, headDim, seqLen, hp.rmsEps, stream)
    linearWithTempFp16X(engine, s0, s3, lw.ssmOut, seqLen, stream)
    if hasLora:
      maybeLoraAdd(engine, s0, s3, engine.lora.layers[layerIdx].ssmOut, seqLen)

proc runDenseFfn(engine: var HippoEngine, lw: GpuLayer, layerIdx: int, seqLen: int,
                 xFp16Precomputed = false) =
  ## Execute dense SwiGLU FFN from act1 into scratch0.
  let stream = engine.ws.stream
  let hasLora = engine.lora.active and layerIdx >= 0 and layerIdx < engine.lora.layers.len
  if hasLora and (engine.lora.layers[layerIdx].wGate.rank > 0 or engine.lora.layers[layerIdx].wUp.rank > 0):
    var xF16: pointer = nil
    if seqLen >= 64 and engine.ws.xFp16.devPtr != nil and
       engine.ws.xFp16.sizeBytes >= seqLen * lw.wGate.nCols * sizeof(uint16) and
       (canLinearWmmaFp16X(lw.wGate, seqLen) or canLinearWmmaFp16X(lw.wUp, seqLen)):
      xF16 = engine.ws.xFp16.devPtr
      if not xFp16Precomputed:
        gpuConvertF32ToF16(xF16, engine.ws.act1.devPtr, seqLen * lw.wGate.nCols, stream)
    linearMaybeFp16X(engine.ws.scratch1.devPtr, engine.ws.act1.devPtr, xF16, lw.wGate, seqLen, stream)
    maybeLoraAdd(engine, engine.ws.scratch1.devPtr, engine.ws.act1.devPtr,
                 engine.lora.layers[layerIdx].wGate, seqLen)
    linearMaybeFp16X(engine.ws.scratch2.devPtr, engine.ws.act1.devPtr, xF16, lw.wUp, seqLen, stream)
    maybeLoraAdd(engine, engine.ws.scratch2.devPtr, engine.ws.act1.devPtr,
                 engine.lora.layers[layerIdx].wUp, seqLen)
    gpuSiluMul(engine.ws.scratch1.devPtr, engine.ws.scratch1.devPtr,
               engine.ws.scratch2.devPtr, lw.wGate.nRows * seqLen, stream)
  elif canFusedGateUpWmmaFp16X(lw.wGate, lw.wUp, seqLen) and engine.ws.xFp16.devPtr != nil and
       engine.ws.xFp16.sizeBytes >= seqLen * lw.wGate.nCols * sizeof(uint16):
    if not xFp16Precomputed:
      gpuConvertF32ToF16(engine.ws.xFp16.devPtr, engine.ws.act1.devPtr, seqLen * lw.wGate.nCols, stream)
    gpuFusedGateUpSilu(engine.ws.scratch1.devPtr, engine.ws.xFp16.devPtr,
                       engine.ws.scratch2.devPtr, lw.wGate, lw.wUp, seqLen, stream, xIsFp16 = true)
  else:
    gpuFusedGateUpSilu(engine.ws.scratch1.devPtr, engine.ws.act1.devPtr,
                       engine.ws.scratch2.devPtr, lw.wGate, lw.wUp, seqLen, stream)
  linearWithTempFp16X(engine, engine.ws.scratch0.devPtr, engine.ws.scratch1.devPtr, lw.wDown, seqLen, stream)
  if hasLora:
    maybeLoraAdd(engine, engine.ws.scratch0.devPtr, engine.ws.scratch1.devPtr,
                 engine.lora.layers[layerIdx].wDown, seqLen)

proc runMoeFfn(engine: var HippoEngine, lw: GpuLayer, layerIdx: int, hp: HParams, seqLen: int,
               xFp16Precomputed = false, wantOutFp16 = false,
               hcXnOut: pointer = nil, hcResOut: pointer = nil, hcResIn: pointer = nil,
               hcInject: pointer = nil, hcNormW: pointer = nil,
               hcCombinedOut: ptr bool = nil, hcXnFp16 = false): bool {.discardable.} =
  ## Execute fused GPU MoE + optional shared expert FFN (and optional fused BF16 HC combine+norm) from act1 into scratch0; returns true if scratch0 is FP16.
  let stream = engine.ws.stream
  let xNorm = engine.ws.act1.devPtr
  let hasShLora = engine.lora.active and layerIdx >= 0 and
    layerIdx < engine.lora.layers.len and engine.lora.layers[layerIdx].hasSharedLora
  let hasMoeLora = engine.lora.active and layerIdx >= 0 and
    layerIdx < engine.lora.layers.len and engine.lora.layers[layerIdx].hasMoeLora
  let moeGuBank = if hasMoeLora: engine.lora.layers[layerIdx].moeGu else: default(GpuMoeLoraBank)
  let moeDownBank = if hasMoeLora: engine.lora.layers[layerIdx].moeDown else: default(GpuMoeLoraBank)
  let hasMoeGu = hasMoeLora and moeGuBank.rank > 0 and moeGuBank.scale != 0.0'f32 and
    moeGuBank.a.devPtr != nil and moeGuBank.bT.devPtr != nil
  let hasMoeDown = hasMoeLora and moeDownBank.rank > 0 and moeDownBank.scale != 0.0'f32 and
    moeDownBank.a.devPtr != nil and moeDownBank.bT.devPtr != nil
  let shGateLora = if hasShLora: engine.lora.layers[layerIdx].moeShGate else: default(GpuLoraPair)
  let shUpLora = if hasShLora: engine.lora.layers[layerIdx].moeShUp else: default(GpuLoraPair)
  let shDownLora = if hasShLora: engine.lora.layers[layerIdx].moeShDown else: default(GpuLoraPair)
  let hasShGate = hasShLora and shGateLora.rank > 0 and shGateLora.scale != 0.0'f32 and
    shGateLora.a.devPtr != nil and shGateLora.bT.devPtr != nil
  let hasShUp = hasShLora and shUpLora.rank > 0 and shUpLora.scale != 0.0'f32 and
    shUpLora.a.devPtr != nil and shUpLora.bT.devPtr != nil
  let hasShGu = hasShGate or hasShUp
  let hasShDown = hasShLora and shDownLora.rank > 0 and shDownLora.scale != 0.0'f32 and
    shDownLora.a.devPtr != nil and shDownLora.bT.devPtr != nil

  let canFuseSharedBase = canFuseMoeWithSh(lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                           lw.moeShGate, lw.moeShUp, lw.moeShDown)
  let canFuseShared = canFuseSharedBase and (not hasShLora) and (not hasMoeLora)

  let useGroupedTile4Small = seqLen >= 2 and seqLen <= 4 and
    lw.moeRouterW.qType == int32(GgmlTypeF32) and
    hp.nExperts > 0 and hp.nExperts <= 256 and
    engine.ws.moeRouterDone.devPtr != nil and engine.ws.moeGrpMeta.devPtr != nil and
    canMoeGateUpGroupedTile4WithSh(lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                   hp.nExpertsUsed, seqLen) and
    canMoeDownGroupedTile4WithSh(lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen,
                                 engine.ws.scratch1.sizeBytes)

  if seqLen <= 4 and canFuseSharedBase:
    # Single-launch fused F32 router + shared gate + top-K (+ inline grouping for seqLen=2..4).
    let useGroupedTile4 = seqLen >= 2 and seqLen <= 4 and
      lw.moeRouterW.qType == int32(GgmlTypeF32) and
      hp.nExperts > 0 and hp.nExperts <= 256 and
      engine.ws.moeRouterDone.devPtr != nil and engine.ws.moeGrpMeta.devPtr != nil and
      canMoeGateUpGroupedTile4WithSh(lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                     hp.nExpertsUsed, seqLen)
    let useTile4X16 = useGroupedTile4 and xFp16Precomputed and
      engine.ws.xFp16.devPtr != nil and
      canMoeGateUpGroupedTile4PipeWF16WithSh(lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                             hp.nExpertsUsed, seqLen)
    let useTile4Down = useGroupedTile4 and
      canMoeDownGroupedTile4WithSh(lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen,
                                   engine.ws.scratch1.sizeBytes)
    let useTile4InterF16 = useTile4X16 and useTile4Down and
      canMoeDownGroupedTile4PipeWF16WithSh(lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen,
                                           engine.ws.scratch1.sizeBytes)
    let xUse = if useTile4X16: engine.ws.xFp16.devPtr else: xNorm
    let grpMetaPtr = if useGroupedTile4: engine.ws.moeGrpMeta.devPtr else: nil
    withStage(psMoeRouter, stream):
      gpuMoeRouterTopKWithShGate(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                                 engine.ws.scratch1.devPtr, xUse, lw.moeRouterW,
                                 lw.moeShGateScalar.devPtr, engine.ws.moeRouterDone.devPtr,
                                 hp.nExperts, hp.nExpertsUsed, hp.nEmb, seqLen, stream,
                                 grpMeta = grpMetaPtr, xIsFp16 = useTile4X16)
    let tile4MaxGroups = ((seqLen + 3) div 4) + seqLen * hp.nExpertsUsed
    var guDeltaPtr: pointer = nil
    if hasMoeGu:
      ensureGpuBuf(engine.ws.scratch2, seqLen * hp.nExpertsUsed * moeGuBank.outDim * sizeof(float32))
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeGuBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        if useGroupedTile4:
          gpuMoeLoraGateUpDeltaGroupedMeta(engine.ws.scratch2.devPtr, engine.ws.loraTmp.devPtr, xUse,
                                           moeGuBank.a.devPtr, moeGuBank.bT.devPtr, grpMetaPtr,
                                           moeGuBank.inDim, moeGuBank.outDim, moeGuBank.rank,
                                           hp.nExpertsUsed, metaStride = 6, maxGroups = tile4MaxGroups,
                                           moeGuBank.scale, xIsFp16 = useTile4X16, stream = stream)
        else:
          gpuMoeLoraGateUpDelta(engine.ws.scratch2.devPtr, engine.ws.loraTmp.devPtr, xNorm,
                                moeGuBank.a.devPtr, moeGuBank.bT.devPtr, engine.ws.moeIndices.devPtr,
                                moeGuBank.inDim, moeGuBank.outDim, moeGuBank.rank,
                                hp.nExpertsUsed, seqLen, moeGuBank.scale, stream = stream)
      guDeltaPtr = engine.ws.scratch2.devPtr
    var shGuDeltaPtr: pointer = nil
    if hasShGu:
      let shInter = lw.moeShGate.nRows
      ensureGpuBuf(engine.ws.moeDownBuf, seqLen * 2 * shInter * sizeof(float32))
      let rG = if hasShGate: shGateLora.rank else: 0
      let rU = if hasShUp: shUpLora.rank else: 0
      ensureGpuBuf(engine.ws.loraTmp, seqLen * (rG + rU) * sizeof(float32))
      withStageOpaque(psMoeLoraShared, stream):
        gpuLoraWriteGateUpPair(engine.ws.moeDownBuf.devPtr, engine.ws.loraTmp.devPtr, xUse,
                               (if hasShGate: shGateLora.a.devPtr else: nil),
                               (if hasShGate: shGateLora.bT.devPtr else: nil),
                               (if hasShUp: shUpLora.a.devPtr else: nil),
                               (if hasShUp: shUpLora.bT.devPtr else: nil),
                               hp.nEmb, shInter, rG, rU, seqLen,
                               (if hasShGate: shGateLora.scale else: 0.0'f32),
                               (if hasShUp: shUpLora.scale else: 0.0'f32),
                               xIsFp16 = useTile4X16, stream = stream)
      shGuDeltaPtr = engine.ws.moeDownBuf.devPtr
    if useGroupedTile4:
      gpuMoeGateUpSiluGroupedTile4WithSh(engine.ws.moeInter.devPtr, xUse, grpMetaPtr,
                                         lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                         hp.nExpertsUsed, seqLen, stream,
                                         dGateUp = guDeltaPtr, dShGateUp = shGuDeltaPtr,
                                         xIsFp16 = useTile4X16, interOutFp16 = useTile4InterF16)
    else:
      gpuMoeGateUpSiluWithSh(engine.ws.moeInter.devPtr, xNorm, engine.ws.moeIndices.devPtr,
                             lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                             hp.nExpertsUsed, seqLen, stream,
                             dGateUp = guDeltaPtr, dShGateUp = shGuDeltaPtr)
    if useTile4Down:
      # Opt #142/#164: Add routed moeDown LoRA and shared shDown LoRA non-atomically directly into
      # Tile4 pairOut before reduction so fused HC combine+norm stays enabled across all 40 layers!
      let usePairOutMoeDown = hasMoeDown and (moeDownBank.outDim and 3) == 0
      let downHcXn = if hasMoeDown and not usePairOutMoeDown: nil else: hcXnOut
      gpuMoeDownGroupedTile4PairsWithSh(engine.ws.scratch1.devPtr, engine.ws.moeInter.devPtr,
                                        engine.ws.moeWeights.devPtr, grpMetaPtr,
                                        lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen, stream,
                                        interIsFp16 = useTile4InterF16)
      if usePairOutMoeDown:
        ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
        withStage(psMoeLoraRouted, stream):
          gpuMoeLoraDownAddGroupedMeta(engine.ws.scratch1.devPtr, engine.ws.loraTmp.devPtr,
                                       engine.ws.moeInter.devPtr,
                                       moeDownBank.a.devPtr, moeDownBank.bT.devPtr,
                                       grpMetaPtr, engine.ws.moeWeights.devPtr,
                                       moeDownBank.inDim, moeDownBank.outDim, moeDownBank.rank,
                                       hp.nExpertsUsed,
                                       weightStride = hp.nExpertsUsed + 1,
                                       interSlotStride = hp.nExpertsUsed + 1,
                                       metaStride = 6, maxGroups = tile4MaxGroups,
                                       moeDownBank.scale, interIsFp16 = useTile4InterF16,
                                       dstIsPairOut = true, stream = stream)
      if hasShDown:
        ensureGpuBuf(engine.ws.loraTmp, seqLen * shDownLora.rank * sizeof(float32))
        withStageOpaque(psMoeLoraShared, stream):
          gpuLoraAddWeightedSlot(engine.ws.scratch1.devPtr, engine.ws.loraTmp.devPtr,
                                 engine.ws.moeInter.devPtr,
                                 shDownLora.a.devPtr, shDownLora.bT.devPtr,
                                 engine.ws.moeWeights.devPtr,
                                 shDownLora.inDim, shDownLora.outDim, shDownLora.rank,
                                 slotIdx = hp.nExpertsUsed,
                                 slotStride = hp.nExpertsUsed + 1,
                                 weightStride = hp.nExpertsUsed + 1,
                                 seqLen = seqLen, scale = shDownLora.scale,
                                 interIsFp16 = useTile4InterF16, dstIsPairOut = true, stream = stream)
      gpuMoeReduceTile4WithSh(engine.ws.scratch0.devPtr, engine.ws.scratch1.devPtr,
                              lw.moeDownExps.nRows, hp.nExpertsUsed, seqLen, stream,
                              hcXnOut = downHcXn, hcResHc = hcResOut,
                              hcInject = hcInject, hcNormW = hcNormW,
                              hcMult = (if downHcXn != nil: hp.hcMult else: 0),
                              hcEps = hp.rmsEps,
                              hcCombinedOut = hcCombinedOut,
                              hcXnFp16 = hcXnFp16)
      if hasMoeDown and not usePairOutMoeDown:
        ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
        withStage(psMoeLoraRouted, stream):
          gpuMoeLoraDownAddGroupedMeta(engine.ws.scratch0.devPtr, engine.ws.loraTmp.devPtr,
                                       engine.ws.moeInter.devPtr,
                                       moeDownBank.a.devPtr, moeDownBank.bT.devPtr,
                                       grpMetaPtr, engine.ws.moeWeights.devPtr,
                                       moeDownBank.inDim, moeDownBank.outDim, moeDownBank.rank,
                                       hp.nExpertsUsed,
                                       weightStride = hp.nExpertsUsed + 1,
                                       interSlotStride = hp.nExpertsUsed + 1,
                                       metaStride = 6, maxGroups = tile4MaxGroups,
                                       moeDownBank.scale, interIsFp16 = useTile4InterF16, stream = stream)
    else:
      gpuMoeDownSumWithSh(engine.ws.scratch0.devPtr, engine.ws.moeInter.devPtr,
                          engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                          lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen, stream)
      if hasMoeDown:
        ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
        withStage(psMoeLoraRouted, stream):
          gpuMoeLoraDownAdd(engine.ws.scratch0.devPtr, engine.ws.loraTmp.devPtr,
                            engine.ws.moeInter.devPtr,
                            moeDownBank.a.devPtr, moeDownBank.bT.devPtr,
                            engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                            moeDownBank.inDim, moeDownBank.outDim, moeDownBank.rank,
                            hp.nExpertsUsed, seqLen, moeDownBank.scale,
                            interSlotStride = hp.nExpertsUsed + 1,
                            weightStride = hp.nExpertsUsed + 1,
                            stream = stream)
      if hasShDown:
        ensureGpuBuf(engine.ws.loraTmp, seqLen * shDownLora.rank * sizeof(float32))
        withStageOpaque(psMoeLoraShared, stream):
          gpuLoraAddWeightedSlot(engine.ws.scratch0.devPtr, engine.ws.loraTmp.devPtr,
                                 engine.ws.moeInter.devPtr,
                                 shDownLora.a.devPtr, shDownLora.bT.devPtr,
                                 engine.ws.moeWeights.devPtr,
                                 shDownLora.inDim, shDownLora.outDim, shDownLora.rank,
                                 slotIdx = hp.nExpertsUsed,
                                 slotStride = hp.nExpertsUsed + 1,
                                 weightStride = hp.nExpertsUsed + 1,
                                 seqLen = seqLen, scale = shDownLora.scale,
                                 interIsFp16 = false, stream = stream)
    return

  # Opt #165/#173: Use zero-barrier Tile4 PipeW FP16-x (with fused moeDown/shDown pairOut + HC combine)
  # for seqLen in 5..8 on HIP (where Tile32 WMMA takes over at 9..32) and 5..16 on CUDA (MTP=3 B=4).
  if seqLen >= 5 and seqLen <= (if gpuSupportsSmallWmma16(): 8 else: 16) and canFuseSharedBase and
     hp.nExperts > 0 and hp.nExperts <= 256 and hp.nExpertsUsed <= 32 and
     seqLen * hp.nExpertsUsed <= 256 and engine.ws.moeGrpMeta.devPtr != nil and
     xFp16Precomputed and engine.ws.xFp16.devPtr != nil and
     engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
     canLinearF32SmallRowFp16X(lw.moeRouterW, seqLen) and
     canMoeGateUpGroupedTile4PipeWF16WithSh(lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                            hp.nExpertsUsed, seqLen) and
     canMoeDownGroupedTile4PipeWF16WithSh(lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen,
                                          engine.ws.scratch1.sizeBytes):
    let moeXPtr = engine.ws.xFp16.devPtr
    withStage(psMoeRouter, stream):
      if not gpuMoeRouterTopKWithShGateAndGroup16(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                                                  engine.ws.moeGrpMeta.devPtr, engine.ws.scratch1.devPtr,
                                                  moeXPtr, lw.moeRouterW, lw.moeShGateScalar.devPtr,
                                                  engine.ws.moeRouterDone.devPtr,
                                                  hp.nExperts, hp.nExpertsUsed, hp.nEmb, seqLen, stream,
                                                  xIsFp16 = true):
        gpuLinear(engine.ws.scratch1.devPtr, moeXPtr, lw.moeRouterW, seqLen, stream, xIsFp16 = true)
        gpuMoeTopKWithShGateAndGroup16(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                                       engine.ws.moeGrpMeta.devPtr, engine.ws.scratch1.devPtr,
                                       moeXPtr, lw.moeShGateScalar.devPtr,
                                       hp.nExperts, hp.nExpertsUsed, hp.nEmb, seqLen, stream,
                                       xIsFp16 = true)
    let tile4MaxGroups = ((seqLen + 3) div 4) + seqLen * hp.nExpertsUsed
    var guDeltaPtr: pointer = nil
    if hasMoeGu:
      ensureGpuBuf(engine.ws.scratch2, seqLen * hp.nExpertsUsed * moeGuBank.outDim * sizeof(float32))
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeGuBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        gpuMoeLoraGateUpDeltaGroupedMeta(engine.ws.scratch2.devPtr, engine.ws.loraTmp.devPtr, moeXPtr,
                                         moeGuBank.a.devPtr, moeGuBank.bT.devPtr, engine.ws.moeGrpMeta.devPtr,
                                         moeGuBank.inDim, moeGuBank.outDim, moeGuBank.rank,
                                         hp.nExpertsUsed, metaStride = 6, maxGroups = tile4MaxGroups,
                                         moeGuBank.scale, xIsFp16 = true, stream = stream)
      guDeltaPtr = engine.ws.scratch2.devPtr
    var shGuDeltaPtr: pointer = nil
    if hasShGu:
      let shInter = lw.moeShGate.nRows
      ensureGpuBuf(engine.ws.moeDownBuf, seqLen * 2 * shInter * sizeof(float32))
      let rG = if hasShGate: shGateLora.rank else: 0
      let rU = if hasShUp: shUpLora.rank else: 0
      ensureGpuBuf(engine.ws.loraTmp, seqLen * (rG + rU) * sizeof(float32))
      withStageOpaque(psMoeLoraShared, stream):
        gpuLoraWriteGateUpPair(engine.ws.moeDownBuf.devPtr, engine.ws.loraTmp.devPtr, moeXPtr,
                               (if hasShGate: shGateLora.a.devPtr else: nil),
                               (if hasShGate: shGateLora.bT.devPtr else: nil),
                               (if hasShUp: shUpLora.a.devPtr else: nil),
                               (if hasShUp: shUpLora.bT.devPtr else: nil),
                               hp.nEmb, shInter, rG, rU, seqLen,
                               (if hasShGate: shGateLora.scale else: 0.0'f32),
                               (if hasShUp: shUpLora.scale else: 0.0'f32),
                               xIsFp16 = true, stream = stream)
      shGuDeltaPtr = engine.ws.moeDownBuf.devPtr
    gpuMoeGateUpSiluGroupedTile4WithSh(engine.ws.moeInter.devPtr, moeXPtr, engine.ws.moeGrpMeta.devPtr,
                                       lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                       hp.nExpertsUsed, seqLen, stream,
                                       dGateUp = guDeltaPtr, dShGateUp = shGuDeltaPtr,
                                       xIsFp16 = true, interOutFp16 = true)
    let usePairOutMoeDown = hasMoeDown and (moeDownBank.outDim and 3) == 0
    let downHcXn = if hasMoeDown and not usePairOutMoeDown: nil else: hcXnOut
    gpuMoeDownGroupedTile4PairsWithSh(engine.ws.scratch1.devPtr, engine.ws.moeInter.devPtr,
                                      engine.ws.moeWeights.devPtr, engine.ws.moeGrpMeta.devPtr,
                                      lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen, stream,
                                      interIsFp16 = true)
    if usePairOutMoeDown:
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        gpuMoeLoraDownAddGroupedMeta(engine.ws.scratch1.devPtr, engine.ws.loraTmp.devPtr,
                                     engine.ws.moeInter.devPtr,
                                     moeDownBank.a.devPtr, moeDownBank.bT.devPtr,
                                     engine.ws.moeGrpMeta.devPtr, engine.ws.moeWeights.devPtr,
                                     moeDownBank.inDim, moeDownBank.outDim, moeDownBank.rank,
                                     hp.nExpertsUsed,
                                     weightStride = hp.nExpertsUsed + 1,
                                     interSlotStride = hp.nExpertsUsed + 1,
                                     metaStride = 6, maxGroups = tile4MaxGroups,
                                     moeDownBank.scale, interIsFp16 = true,
                                     dstIsPairOut = true, stream = stream)
    if hasShDown:
      ensureGpuBuf(engine.ws.loraTmp, seqLen * shDownLora.rank * sizeof(float32))
      withStageOpaque(psMoeLoraShared, stream):
        gpuLoraAddWeightedSlot(engine.ws.scratch1.devPtr, engine.ws.loraTmp.devPtr,
                               engine.ws.moeInter.devPtr,
                               shDownLora.a.devPtr, shDownLora.bT.devPtr,
                               engine.ws.moeWeights.devPtr,
                               shDownLora.inDim, shDownLora.outDim, shDownLora.rank,
                               slotIdx = hp.nExpertsUsed,
                               slotStride = hp.nExpertsUsed + 1,
                               weightStride = hp.nExpertsUsed + 1,
                               seqLen = seqLen, scale = shDownLora.scale,
                               interIsFp16 = true, dstIsPairOut = true, stream = stream)
    gpuMoeReduceTile4WithSh(engine.ws.scratch0.devPtr, engine.ws.scratch1.devPtr,
                            lw.moeDownExps.nRows, hp.nExpertsUsed, seqLen, stream,
                            hcXnOut = downHcXn, hcResHc = hcResOut,
                            hcInject = hcInject, hcNormW = hcNormW,
                            hcMult = (if downHcXn != nil: hp.hcMult else: 0),
                            hcEps = hp.rmsEps,
                            hcCombinedOut = hcCombinedOut,
                            hcXnFp16 = hcXnFp16)
    if hasMoeDown and not usePairOutMoeDown:
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        gpuMoeLoraDownAddGroupedMeta(engine.ws.scratch0.devPtr, engine.ws.loraTmp.devPtr,
                                     engine.ws.moeInter.devPtr,
                                     moeDownBank.a.devPtr, moeDownBank.bT.devPtr,
                                     engine.ws.moeGrpMeta.devPtr, engine.ws.moeWeights.devPtr,
                                     moeDownBank.inDim, moeDownBank.outDim, moeDownBank.rank,
                                     hp.nExpertsUsed,
                                     weightStride = hp.nExpertsUsed + 1,
                                     interSlotStride = hp.nExpertsUsed + 1,
                                     metaStride = 6, maxGroups = tile4MaxGroups,
                                     moeDownBank.scale, interIsFp16 = true, stream = stream)
    return

  if seqLen >= 5 and seqLen <= 32 and canFuseSharedBase and
     engine.ws.moeGrpMeta.devPtr != nil and
     canMoeGroupedTile16WmmaWithSh(lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                   lw.moeShGate, lw.moeShUp, lw.moeShDown,
                                   hp.nExperts, hp.nExpertsUsed, seqLen,
                                   engine.ws.scratch1.sizeBytes):
    let moeUseF16X = xFp16Precomputed and
                     engine.ws.xFp16.devPtr != nil and
                     engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
                     canLinearF32SmallRowFp16X(lw.moeRouterW, seqLen)
    let moeXPtr = if moeUseF16X: engine.ws.xFp16.devPtr else: xNorm
    withStage(psMoeRouter, stream):
      gpuLinear(engine.ws.scratch1.devPtr, moeXPtr, lw.moeRouterW, seqLen, stream, xIsFp16 = moeUseF16X)
      # Opt #133: Use Tile32 PipeW WMMA (64 VGPRs, Occ=16, dynamic K-split for cnt<=16) for all seqLen in 5..32.
      gpuMoeTopKWithShGateAndGroup32Single(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                                           engine.ws.moeGrpMeta.devPtr, engine.ws.scratch1.devPtr,
                                           moeXPtr, lw.moeShGateScalar.devPtr,
                                           hp.nExperts, hp.nExpertsUsed, hp.nEmb, seqLen, stream,
                                           xIsFp16 = moeUseF16X)
    let tile32MaxGroups = 1 + min(hp.nExperts, seqLen * hp.nExpertsUsed)
    var guDeltaPtr: pointer = nil
    if hasMoeGu:
      ensureGpuBuf(engine.ws.scratch2, seqLen * hp.nExpertsUsed * moeGuBank.outDim * sizeof(float32))
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeGuBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        gpuMoeLoraGateUpDeltaGroupedMeta(engine.ws.scratch2.devPtr, engine.ws.loraTmp.devPtr, moeXPtr,
                                         moeGuBank.a.devPtr, moeGuBank.bT.devPtr, engine.ws.moeGrpMeta.devPtr,
                                         moeGuBank.inDim, moeGuBank.outDim, moeGuBank.rank,
                                         hp.nExpertsUsed, metaStride = 34, maxGroups = tile32MaxGroups,
                                         moeGuBank.scale, xIsFp16 = moeUseF16X, stream = stream)
      guDeltaPtr = engine.ws.scratch2.devPtr
    var shGuDeltaPtr: pointer = nil
    if hasShGu:
      let shInter = lw.moeShGate.nRows
      ensureGpuBuf(engine.ws.moeDownBuf, seqLen * 2 * shInter * sizeof(float32))
      let rG = if hasShGate: shGateLora.rank else: 0
      let rU = if hasShUp: shUpLora.rank else: 0
      ensureGpuBuf(engine.ws.loraTmp, seqLen * (rG + rU) * sizeof(float32))
      withStageOpaque(psMoeLoraShared, stream):
        gpuLoraWriteGateUpPair(engine.ws.moeDownBuf.devPtr, engine.ws.loraTmp.devPtr, moeXPtr,
                               (if hasShGate: shGateLora.a.devPtr else: nil),
                               (if hasShGate: shGateLora.bT.devPtr else: nil),
                               (if hasShUp: shUpLora.a.devPtr else: nil),
                               (if hasShUp: shUpLora.bT.devPtr else: nil),
                               hp.nEmb, shInter, rG, rU, seqLen,
                               (if hasShGate: shGateLora.scale else: 0.0'f32),
                               (if hasShUp: shUpLora.scale else: 0.0'f32),
                               xIsFp16 = moeUseF16X, stream = stream)
      shGuDeltaPtr = engine.ws.moeDownBuf.devPtr
    gpuMoeGateUpSiluGroupedTile32WmmaWithSh(engine.ws.moeInter.devPtr, moeXPtr, engine.ws.moeGrpMeta.devPtr,
                                            lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                            hp.nExperts, hp.nExpertsUsed, seqLen, stream,
                                            xIsFp16 = moeUseF16X, dGateUp = guDeltaPtr,
                                            dShGateUp = shGuDeltaPtr)
    let downHcXn = if hasMoeDown or hasShDown: nil else: hcXnOut
    gpuMoeDownSumGroupedTile32WmmaWithSh(engine.ws.scratch0.devPtr, engine.ws.scratch1.devPtr,
                                         engine.ws.moeInter.devPtr, engine.ws.moeWeights.devPtr,
                                         engine.ws.moeGrpMeta.devPtr, lw.moeDownExps, lw.moeShDown,
                                         hp.nExperts, hp.nExpertsUsed, seqLen, stream,
                                         hcXnOut = downHcXn, hcResHc = hcResOut,
                                         hcInject = hcInject, hcNormW = hcNormW,
                                         hcMult = (if downHcXn != nil: hp.hcMult else: 0),
                                         hcEps = hp.rmsEps,
                                         hcCombinedOut = hcCombinedOut)
    if hasMoeDown:
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        gpuMoeLoraDownAddGroupedMeta(engine.ws.scratch0.devPtr, engine.ws.loraTmp.devPtr,
                                     engine.ws.moeInter.devPtr,
                                     moeDownBank.a.devPtr, moeDownBank.bT.devPtr,
                                     engine.ws.moeGrpMeta.devPtr, engine.ws.moeWeights.devPtr,
                                     moeDownBank.inDim, moeDownBank.outDim, moeDownBank.rank,
                                     hp.nExpertsUsed,
                                     weightStride = hp.nExpertsUsed + 1,
                                     interSlotStride = hp.nExpertsUsed + 1,
                                     metaStride = 34, maxGroups = tile32MaxGroups,
                                     moeDownBank.scale, interIsFp16 = true, stream = stream)
    if hasShDown:
      ensureGpuBuf(engine.ws.loraTmp, seqLen * shDownLora.rank * sizeof(float32))
      withStageOpaque(psMoeLoraShared, stream):
        gpuLoraAddWeightedSlot(engine.ws.scratch0.devPtr, engine.ws.loraTmp.devPtr,
                               engine.ws.moeInter.devPtr,
                               shDownLora.a.devPtr, shDownLora.bT.devPtr,
                               engine.ws.moeWeights.devPtr,
                               shDownLora.inDim, shDownLora.outDim, shDownLora.rank,
                               slotIdx = hp.nExpertsUsed,
                               slotStride = hp.nExpertsUsed + 1,
                               weightStride = hp.nExpertsUsed + 1,
                               seqLen = seqLen, scale = shDownLora.scale,
                               interIsFp16 = true, stream = stream)
    return

  if seqLen >= 5 and seqLen <= 16 and canFuseSharedBase and
     hp.nExperts > 0 and hp.nExperts <= 256 and hp.nExpertsUsed <= 32 and
     seqLen * hp.nExpertsUsed <= 256 and engine.ws.moeGrpMeta.devPtr != nil and
     canMoeGateUpGroupedTile4WithSh(lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                    hp.nExpertsUsed, seqLen) and
     canMoeDownGroupedTile4WithSh(lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen,
                                  engine.ws.scratch1.sizeBytes):
    withStage(psMoeRouter, stream):
      let rX16 = xFp16Precomputed and engine.ws.xFp16.devPtr != nil and
                 engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16)
      let rXPtr = if rX16: engine.ws.xFp16.devPtr else: xNorm
      if not gpuMoeRouterTopKWithShGateAndGroup16(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                                                  engine.ws.moeGrpMeta.devPtr, engine.ws.scratch1.devPtr,
                                                  rXPtr, lw.moeRouterW, lw.moeShGateScalar.devPtr,
                                                  engine.ws.moeRouterDone.devPtr,
                                                  hp.nExperts, hp.nExpertsUsed, hp.nEmb, seqLen, stream,
                                                  xIsFp16 = rX16):
        gpuLinear(engine.ws.scratch1.devPtr, xNorm, lw.moeRouterW, seqLen, stream)
        gpuMoeTopKWithShGateAndGroup16(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                                       engine.ws.moeGrpMeta.devPtr, engine.ws.scratch1.devPtr,
                                       xNorm, lw.moeShGateScalar.devPtr,
                                       hp.nExperts, hp.nExpertsUsed, hp.nEmb, seqLen, stream)
    let tile4MaxGroups = ((seqLen + 3) div 4) + seqLen * hp.nExpertsUsed
    var guDeltaPtr: pointer = nil
    if hasMoeGu:
      ensureGpuBuf(engine.ws.scratch2, seqLen * hp.nExpertsUsed * moeGuBank.outDim * sizeof(float32))
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeGuBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        gpuMoeLoraGateUpDeltaGroupedMeta(engine.ws.scratch2.devPtr, engine.ws.loraTmp.devPtr, xNorm,
                                         moeGuBank.a.devPtr, moeGuBank.bT.devPtr, engine.ws.moeGrpMeta.devPtr,
                                         moeGuBank.inDim, moeGuBank.outDim, moeGuBank.rank,
                                         hp.nExpertsUsed, metaStride = 6, maxGroups = tile4MaxGroups,
                                         moeGuBank.scale, xIsFp16 = false, stream = stream)
      guDeltaPtr = engine.ws.scratch2.devPtr
    var shGuDeltaPtr: pointer = nil
    if hasShGu:
      let shInter = lw.moeShGate.nRows
      ensureGpuBuf(engine.ws.moeDownBuf, seqLen * 2 * shInter * sizeof(float32))
      let rG = if hasShGate: shGateLora.rank else: 0
      let rU = if hasShUp: shUpLora.rank else: 0
      ensureGpuBuf(engine.ws.loraTmp, seqLen * (rG + rU) * sizeof(float32))
      withStageOpaque(psMoeLoraShared, stream):
        gpuLoraWriteGateUpPair(engine.ws.moeDownBuf.devPtr, engine.ws.loraTmp.devPtr, xNorm,
                               (if hasShGate: shGateLora.a.devPtr else: nil),
                               (if hasShGate: shGateLora.bT.devPtr else: nil),
                               (if hasShUp: shUpLora.a.devPtr else: nil),
                               (if hasShUp: shUpLora.bT.devPtr else: nil),
                               hp.nEmb, shInter, rG, rU, seqLen,
                               (if hasShGate: shGateLora.scale else: 0.0'f32),
                               (if hasShUp: shUpLora.scale else: 0.0'f32),
                               xIsFp16 = false, stream = stream)
      shGuDeltaPtr = engine.ws.moeDownBuf.devPtr
    gpuMoeGateUpSiluGroupedTile4WithSh(engine.ws.moeInter.devPtr, xNorm, engine.ws.moeGrpMeta.devPtr,
                                       lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                                       hp.nExpertsUsed, seqLen, stream,
                                       dGateUp = guDeltaPtr, dShGateUp = shGuDeltaPtr)
    let usePairOutMoeDown = hasMoeDown and (moeDownBank.outDim and 3) == 0
    let downHcXn = if hasMoeDown and not usePairOutMoeDown: nil else: hcXnOut
    gpuMoeDownGroupedTile4PairsWithSh(engine.ws.scratch1.devPtr, engine.ws.moeInter.devPtr,
                                      engine.ws.moeWeights.devPtr, engine.ws.moeGrpMeta.devPtr,
                                      lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen, stream)
    if usePairOutMoeDown:
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        gpuMoeLoraDownAddGroupedMeta(engine.ws.scratch1.devPtr, engine.ws.loraTmp.devPtr,
                                     engine.ws.moeInter.devPtr,
                                     moeDownBank.a.devPtr, moeDownBank.bT.devPtr,
                                     engine.ws.moeGrpMeta.devPtr, engine.ws.moeWeights.devPtr,
                                     moeDownBank.inDim, moeDownBank.outDim, moeDownBank.rank,
                                     hp.nExpertsUsed,
                                     weightStride = hp.nExpertsUsed + 1,
                                     interSlotStride = hp.nExpertsUsed + 1,
                                     metaStride = 6, maxGroups = tile4MaxGroups,
                                     moeDownBank.scale, interIsFp16 = false,
                                     dstIsPairOut = true, stream = stream)
    if hasShDown:
      ensureGpuBuf(engine.ws.loraTmp, seqLen * shDownLora.rank * sizeof(float32))
      withStageOpaque(psMoeLoraShared, stream):
        gpuLoraAddWeightedSlot(engine.ws.scratch1.devPtr, engine.ws.loraTmp.devPtr,
                               engine.ws.moeInter.devPtr,
                               shDownLora.a.devPtr, shDownLora.bT.devPtr,
                               engine.ws.moeWeights.devPtr,
                               shDownLora.inDim, shDownLora.outDim, shDownLora.rank,
                               slotIdx = hp.nExpertsUsed,
                               slotStride = hp.nExpertsUsed + 1,
                               weightStride = hp.nExpertsUsed + 1,
                               seqLen = seqLen, scale = shDownLora.scale,
                               interIsFp16 = false, dstIsPairOut = true, stream = stream)
    gpuMoeReduceTile4WithSh(engine.ws.scratch0.devPtr, engine.ws.scratch1.devPtr,
                            lw.moeDownExps.nRows, hp.nExpertsUsed, seqLen, stream,
                            hcXnOut = downHcXn, hcResHc = hcResOut,
                            hcInject = hcInject, hcNormW = hcNormW,
                            hcMult = (if downHcXn != nil: hp.hcMult else: 0),
                            hcEps = hp.rmsEps,
                            hcCombinedOut = hcCombinedOut,
                            hcXnFp16 = hcXnFp16)
    if hasMoeDown and not usePairOutMoeDown:
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
      withStage(psMoeLoraRouted, stream):
        gpuMoeLoraDownAddGroupedMeta(engine.ws.scratch0.devPtr, engine.ws.loraTmp.devPtr,
                                     engine.ws.moeInter.devPtr,
                                     moeDownBank.a.devPtr, moeDownBank.bT.devPtr,
                                     engine.ws.moeGrpMeta.devPtr, engine.ws.moeWeights.devPtr,
                                     moeDownBank.inDim, moeDownBank.outDim, moeDownBank.rank,
                                     hp.nExpertsUsed,
                                     weightStride = hp.nExpertsUsed + 1,
                                     interSlotStride = hp.nExpertsUsed + 1,
                                     metaStride = 6, maxGroups = tile4MaxGroups,
                                     moeDownBank.scale, interIsFp16 = false, stream = stream)
    return

  var xF16: pointer = nil
  when HasWmma16:
    if gpuSupportsWmma16() and seqLen >= PrefillWmmaMinSeq and engine.ws.xFp16.devPtr != nil and
       engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16):
      xF16 = engine.ws.xFp16.devPtr
      if not xFp16Precomputed:
        gpuConvertF32ToF16(xF16, xNorm, seqLen * hp.nEmb, stream)

  withStage(psMoeRouter, stream):
    linearMaybeFp16X(engine.ws.scratch1.devPtr, xNorm, xF16, lw.moeRouterW, seqLen, stream)

  # During multi-token prefill/batched-MTP, group tokens by expert so each active expert's weights and LoRA banks load once.
  if seqLen >= 5:
    withStage(psMoeRouter, stream):
      gpuMoeTopK(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                 engine.ws.scratch1.devPtr, hp.nExperts, hp.nExpertsUsed, seqLen, stream)
    if hasMoeGu:
      ensureGpuBuf(engine.ws.scratch2, seqLen * hp.nExpertsUsed * moeGuBank.outDim * sizeof(uint16))
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeGuBank.rank * sizeof(float32))
    if hasMoeDown:
      ensureGpuBuf(engine.ws.scratch2, seqLen * moeDownBank.outDim * sizeof(float32))
      ensureGpuBuf(engine.ws.loraTmp, seqLen * hp.nExpertsUsed * moeDownBank.rank * sizeof(float32))
    let canFuseSh = lw.moeShUp.buf.devPtr != nil and
                    lw.moeShGateScalar.devPtr != nil and engine.ws.moeDownBuf.devPtr != nil and
                    hp.nEmb == 2048 and xF16 != nil and
                    canFusedGateUpWmmaFp16X(lw.moeShGate, lw.moeShUp, seqLen) and
                    canLinearWmmaFp16X(lw.moeShDown, seqLen) and
                    canMoePrefillFlatWithShGate(lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                                hp.nExperts, hp.nExpertsUsed, seqLen,
                                                engine.ws.scratch1.sizeBytes,
                                                engine.ws.moeActiveExperts.sizeBytes) and
                    ((not hasShLora) or
                     (canLinearWmmaFp16X(lw.moeShGate, seqLen) and
                      canLinearWmmaFp16X(lw.moeShUp, seqLen) and
                      engine.ws.scratch1.sizeBytes >= seqLen * lw.moeShGate.nRows * (if seqLen >= PrefillWmmaMinSeq: sizeof(uint16) else: sizeof(float32)) and
                      engine.ws.scratch2.sizeBytes >= seqLen * lw.moeShGate.nRows * (if seqLen >= PrefillWmmaMinSeq: sizeof(uint16) else: sizeof(float32))))
    if canFuseSh:
      if hasShLora:
        if seqLen >= PrefillWmmaMinSeq:
          gpuLinear(engine.ws.scratch1.devPtr, xF16, lw.moeShGate, seqLen, stream, xIsFp16 = true, outIsFp16 = true)
          gpuLinear(engine.ws.scratch2.devPtr, xF16, lw.moeShUp, seqLen, stream, xIsFp16 = true, outIsFp16 = true)
          withStageOpaque(psMoeLoraShared, stream):
            maybeLoraAddDual(engine, engine.ws.scratch1.devPtr, engine.ws.scratch2.devPtr, xF16,
                             engine.lora.layers[layerIdx].moeShGate,
                             engine.lora.layers[layerIdx].moeShUp, seqLen, xIsFp16 = true, yIsFp16 = true)
          gpuSiluMul(engine.ws.scratch1.devPtr, engine.ws.scratch1.devPtr,
                     engine.ws.scratch2.devPtr, lw.moeShGate.nRows * seqLen, stream,
                     inIsFp16 = true, outIsFp16 = true)
          gpuLinear(engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr,
                    lw.moeShDown, seqLen, stream, xIsFp16 = true, outIsFp16 = true)
          withStageOpaque(psMoeLoraShared, stream):
            maybeLoraAdd(engine, engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr,
                         engine.lora.layers[layerIdx].moeShDown, seqLen, xIsFp16 = true, yIsFp16 = true)
        else:
          gpuLinear(engine.ws.scratch1.devPtr, xNorm, lw.moeShGate, seqLen, stream)
          gpuLinear(engine.ws.scratch2.devPtr, xNorm, lw.moeShUp, seqLen, stream)
          withStageOpaque(psMoeLoraShared, stream):
            maybeLoraAddDual(engine, engine.ws.scratch1.devPtr, engine.ws.scratch2.devPtr, xNorm,
                             engine.lora.layers[layerIdx].moeShGate,
                             engine.lora.layers[layerIdx].moeShUp, seqLen)
          gpuSiluMul(engine.ws.scratch1.devPtr, engine.ws.scratch1.devPtr,
                     engine.ws.scratch2.devPtr, lw.moeShGate.nRows * seqLen, stream)
          gpuConvertF32ToF16(engine.ws.scratch2.devPtr, engine.ws.scratch1.devPtr,
                             lw.moeShGate.nRows * seqLen, stream)
          gpuLinear(engine.ws.moeDownBuf.devPtr, engine.ws.scratch2.devPtr,
                    lw.moeShDown, seqLen, stream, xIsFp16 = true, outIsFp16 = true)
          withStageOpaque(psMoeLoraShared, stream):
            maybeLoraAdd(engine, engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr,
                         engine.lora.layers[layerIdx].moeShDown, seqLen, yIsFp16 = true)
      else:
        gpuFusedGateUpSilu(engine.ws.scratch1.devPtr, xF16, engine.ws.scratch2.devPtr,
                           lw.moeShGate, lw.moeShUp, seqLen, stream,
                           xIsFp16 = true, outIsFp16 = true)
        gpuLinear(engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr,
                  lw.moeShDown, seqLen, stream, xIsFp16 = true, outIsFp16 = true)
      let outF16 = wantOutFp16
      let fuseHcXn = hcXnOut
      doAssert gpuMoePrefillGrouped(engine.ws.scratch0.devPtr, engine.ws.moeInter.devPtr, xNorm,
                                    engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                                    engine.ws.moeExpertCounts.devPtr, engine.ws.moeExpertOffsets.devPtr,
                                    engine.ws.moeActiveExperts.devPtr, engine.ws.moeSortedPairs.devPtr,
                                    lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                    hp.nExperts, hp.nExpertsUsed, seqLen, stream,
                                    pairOutBuf = engine.ws.scratch1.devPtr,
                                    pairOutBytes = engine.ws.scratch1.sizeBytes,
                                    activeBufBytes = engine.ws.moeActiveExperts.sizeBytes,
                                    xFp16 = xF16,
                                    shOutFp16 = engine.ws.moeDownBuf.devPtr,
                                    shInpFp16 = xF16,
                                    shGateW = lw.moeShGateScalar.devPtr,
                                    outIsFp16 = outF16,
                                    hcXnOut = fuseHcXn,
                                    hcResOut = hcResOut,
                                    hcResIn = hcResIn,
                                    hcInject = hcInject,
                                    hcNormW = hcNormW,
                                    hcMult = (if fuseHcXn != nil: hp.hcMult else: 0),
                                    hcEps = hp.rmsEps,
                                    hcCombinedOut = hcCombinedOut,
                                    moeGu = moeGuBank,
                                    moeDown = moeDownBank,
                                    loraTmp = engine.ws.loraTmp.devPtr,
                                    loraGuDelta = engine.ws.scratch2.devPtr)
      return outF16
    if gpuMoePrefillGrouped(engine.ws.scratch0.devPtr, engine.ws.moeInter.devPtr, xNorm,
                            engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                            engine.ws.moeExpertCounts.devPtr, engine.ws.moeExpertOffsets.devPtr,
                            engine.ws.moeActiveExperts.devPtr, engine.ws.moeSortedPairs.devPtr,
                            lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                            hp.nExperts, hp.nExpertsUsed, seqLen, stream,
                            pairOutBuf = engine.ws.scratch1.devPtr,
                            pairOutBytes = engine.ws.scratch1.sizeBytes,
                            activeBufBytes = engine.ws.moeActiveExperts.sizeBytes,
                            xFp16 = xF16,
                            moeGu = moeGuBank,
                            moeDown = moeDownBank,
                            loraTmp = engine.ws.loraTmp.devPtr,
                            loraGuDelta = engine.ws.scratch2.devPtr):
      if lw.moeShUp.buf.devPtr != nil:
        if hasShLora:
          let shX16 = if seqLen >= PrefillWmmaMinSeq: xF16 else: nil
          linearMaybeFp16X(engine.ws.scratch1.devPtr, xNorm, shX16, lw.moeShGate, seqLen, stream)
          linearMaybeFp16X(engine.ws.scratch2.devPtr, xNorm, shX16, lw.moeShUp, seqLen, stream)
          withStageOpaque(psMoeLoraShared, stream):
            maybeLoraAddDual(engine, engine.ws.scratch1.devPtr, engine.ws.scratch2.devPtr,
                             (if shX16 != nil: shX16 else: xNorm),
                             engine.lora.layers[layerIdx].moeShGate,
                             engine.lora.layers[layerIdx].moeShUp,
                             seqLen, xIsFp16 = (shX16 != nil))
          gpuSiluMul(engine.ws.scratch1.devPtr, engine.ws.scratch1.devPtr,
                     engine.ws.scratch2.devPtr, lw.moeShGate.nRows * seqLen, stream)
          linearWithTempFp16X(engine, engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr, lw.moeShDown, seqLen, stream)
          withStageOpaque(psMoeLoraShared, stream):
            maybeLoraAdd(engine, engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr,
                         engine.lora.layers[layerIdx].moeShDown, seqLen)
        else:
          if xF16 != nil and canFusedGateUpWmmaFp16X(lw.moeShGate, lw.moeShUp, seqLen):
            let shOutF16 = canLinearWmmaFp16X(lw.moeShDown, seqLen)
            gpuFusedGateUpSilu(engine.ws.scratch1.devPtr, xF16, engine.ws.scratch2.devPtr,
                               lw.moeShGate, lw.moeShUp, seqLen, stream,
                               xIsFp16 = true, outIsFp16 = shOutF16)
            if shOutF16:
              gpuLinear(engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr,
                        lw.moeShDown, seqLen, stream, xIsFp16 = true)
            else:
              linearWithTempFp16X(engine, engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr, lw.moeShDown, seqLen, stream)
          else:
            gpuFusedGateUpSilu(engine.ws.scratch1.devPtr, xNorm, engine.ws.scratch2.devPtr,
                               lw.moeShGate, lw.moeShUp, seqLen, stream)
            linearWithTempFp16X(engine, engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr, lw.moeShDown, seqLen, stream)
        gpuSharedExpertGateAdd(engine.ws.scratch0.devPtr, engine.ws.moeDownBuf.devPtr,
                               xNorm, lw.moeShGateScalar.devPtr, hp.nEmb, seqLen, stream)
      return

  if canFuseShared:
    # Fuse shared expert as slot topK across TopK+ShGate, Gate+Up+SiLU, and Down+Reduce.
    withStage(psMoeRouter, stream):
      gpuMoeTopKWithShGate(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                           engine.ws.scratch1.devPtr, xNorm, lw.moeShGateScalar.devPtr,
                           hp.nExperts, hp.nExpertsUsed, hp.nEmb, seqLen, stream)
    gpuMoeGateUpSiluWithSh(engine.ws.moeInter.devPtr, xNorm, engine.ws.moeIndices.devPtr,
                           lw.moeGateExps, lw.moeUpExps, lw.moeShGate, lw.moeShUp,
                           hp.nExpertsUsed, seqLen, stream)
    gpuMoeDownSumWithSh(engine.ws.scratch0.devPtr, engine.ws.moeInter.devPtr,
                        engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                        lw.moeDownExps, lw.moeShDown, hp.nExpertsUsed, seqLen, stream)
    return

  withStage(psMoeRouter, stream):
    gpuMoeTopK(engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
               engine.ws.scratch1.devPtr, hp.nExperts, hp.nExpertsUsed, seqLen, stream)

  var moeGuDeltaPtr: pointer = nil
  if hasMoeLora and engine.lora.layers[layerIdx].moeGu.rank > 0 and
     engine.lora.layers[layerIdx].moeGu.scale != 0.0'f32:
    let gu = engine.lora.layers[layerIdx].moeGu
    let neededDeltaBytes = seqLen * hp.nExpertsUsed * gu.outDim * sizeof(float32)
    ensureGpuBuf(engine.ws.scratch2, neededDeltaBytes)
    let neededTmpBytes = seqLen * hp.nExpertsUsed * gu.rank * sizeof(float32)
    ensureGpuBuf(engine.ws.loraTmp, neededTmpBytes)
    withStage(psMoeLoraRouted, stream):
      gpuMoeLoraGateUpDelta(engine.ws.scratch2.devPtr, engine.ws.loraTmp.devPtr, xNorm,
                            gu.a.devPtr, gu.bT.devPtr, engine.ws.moeIndices.devPtr,
                            gu.inDim, gu.outDim, gu.rank, hp.nExpertsUsed, seqLen,
                            gu.scale, stream)
    moeGuDeltaPtr = engine.ws.scratch2.devPtr

  gpuMoeGateUpSilu(engine.ws.moeInter.devPtr, xNorm, engine.ws.moeIndices.devPtr,
                   lw.moeGateExps, lw.moeUpExps, hp.nExpertsUsed, seqLen, stream,
                   dGateUp = moeGuDeltaPtr)
  gpuMoeDownSum(engine.ws.scratch0.devPtr, engine.ws.moeInter.devPtr,
                engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                lw.moeDownExps, hp.nExpertsUsed, seqLen, stream)
  if hasMoeLora and engine.lora.layers[layerIdx].moeDown.rank > 0 and
     engine.lora.layers[layerIdx].moeDown.scale != 0.0'f32:
    let dn = engine.lora.layers[layerIdx].moeDown
    let neededTmpBytes = seqLen * hp.nExpertsUsed * dn.rank * sizeof(float32)
    ensureGpuBuf(engine.ws.loraTmp, neededTmpBytes)
    withStage(psMoeLoraRouted, stream):
      gpuMoeLoraDownAdd(engine.ws.scratch0.devPtr, engine.ws.loraTmp.devPtr, engine.ws.moeInter.devPtr,
                        dn.a.devPtr, dn.bT.devPtr, engine.ws.moeIndices.devPtr, engine.ws.moeWeights.devPtr,
                        dn.inDim, dn.outDim, dn.rank, hp.nExpertsUsed, seqLen,
                        dn.scale, stream)

  if lw.moeShUp.buf.devPtr != nil:
    if hasShLora:
      gpuLinear(engine.ws.scratch1.devPtr, xNorm, lw.moeShGate, seqLen, stream)
      withStageOpaque(psMoeLoraShared, stream):
        maybeLoraAdd(engine, engine.ws.scratch1.devPtr, xNorm, engine.lora.layers[layerIdx].moeShGate, seqLen)
      gpuLinear(engine.ws.scratch2.devPtr, xNorm, lw.moeShUp, seqLen, stream)
      withStageOpaque(psMoeLoraShared, stream):
        maybeLoraAdd(engine, engine.ws.scratch2.devPtr, xNorm, engine.lora.layers[layerIdx].moeShUp, seqLen)
      gpuSiluMul(engine.ws.scratch1.devPtr, engine.ws.scratch1.devPtr,
                 engine.ws.scratch2.devPtr, lw.moeShGate.nRows * seqLen, stream)
      gpuLinear(engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr, lw.moeShDown, seqLen, stream)
      withStageOpaque(psMoeLoraShared, stream):
        maybeLoraAdd(engine, engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr,
                     engine.lora.layers[layerIdx].moeShDown, seqLen)
    else:
      gpuFusedGateUpSilu(engine.ws.scratch1.devPtr, xNorm, engine.ws.scratch2.devPtr,
                         lw.moeShGate, lw.moeShUp, seqLen, stream)
      gpuLinear(engine.ws.moeDownBuf.devPtr, engine.ws.scratch1.devPtr, lw.moeShDown, seqLen, stream)
    gpuSharedExpertGateAdd(engine.ws.scratch0.devPtr, engine.ws.moeDownBuf.devPtr,
                           xNorm, lw.moeShGateScalar.devPtr, hp.nEmb, seqLen, stream)

proc canUploadPleFp16(engine: HippoEngine, hp: HParams, seqLen: int): bool =
  ## Return true when all PLE layers can consume direct FP16 pleEmb activations for prefill.
  if seqLen < 64 or engine.weights.pleTableHeadDim > 256 or not engine.weights.hasPleTable:
    return false
  var anyPle = false
  for l in 0 ..< hp.nLayer:
    let lw = engine.weights.layers[l]
    if lw.hasPle:
      anyPle = true
      if not (canLinearWmmaFp16X(lw.pleKey, seqLen) and
              canLinearWmmaFp16X(lw.pleValue, seqLen) and
              lw.pleKey.nCols == lw.pleValue.nCols):
        return false
  anyPle

proc forwardGpuBody(engine: var HippoEngine, hp: HParams,
                    seqLen, startPos: int, useDevPos: bool,
                    allTokenLogits = false, saveSsmSnap = false,
                    useSparse = false, slotIdx = 0, isBatch = false,
                    skipLmHead = false, pleEmbIsFp16 = false,
                    batchVerifyLen = 1,
                    greedyArgmaxOut: pointer = nil) =
  ## Run GPU transformer layers from tokenIdBuf (+ pleEmb for qwen4exp), leaving logits in act0.
  let stream = engine.ws.stream
  withStage(psOther, stream):
    gpuEmbedding(engine.ws.act0.devPtr, engine.weights.tokEmb,
                 engine.ws.tokenIdBuf.devPtr, seqLen, stream)
    if engine.activeChunkHasVision and (not useDevPos) and (not isBatch):
      gpuSpliceVisionEmbeddings(engine.ws.act0.devPtr, engine.ws.visionEmbsBuf.devPtr,
                                engine.ws.visionEmbMapBuf.devPtr, seqLen, hp.nEmb, stream)

  if hp.arch == "qwen4exp":
    timeOp(hcMs, stream):
      gpuHcInit(engine.ws.hcState.devPtr, engine.ws.act0.devPtr, hp.hcMult, hp.nEmb, seqLen, stream)

    let useBf16Hc = (not useDevPos) and
                    ((if gpuSupportsSmallWmma16(): seqLen >= 5 else: seqLen >= 17) or
                     ((not isBatch) and (not allTokenLogits) and seqLen >= 64)) and
                    hp.nEmb == 2048 and hp.nLayer >= 2 and
                    engine.ws.hcStateBf16.devPtr != nil and
                    engine.ws.hcStateBf16.sizeBytes >= seqLen * hp.hcMult * hp.nEmb * sizeof(uint16)

    var hcInBf16 = false
    var attnXnPrecomputed = false
    var attnXnIsFp16 = false
    var finalXnPrecomputed = false
    var finalXnIsFp16 = false
    for l in 0 ..< hp.nLayer:
      let lw = engine.weights.layers[l]
      if lw.hasPle:
        timeOp(pleMs, stream):
          runPleLayer(engine, lw, l, hp, seqLen, saveSnap = saveSsmSnap,
                      slotIdx = slotIdx, isBatch = isBatch,
                      pleEmbIsFp16 = pleEmbIsFp16,
                      batchVerifyLen = batchVerifyLen)
        attnXnPrecomputed = false
        attnXnIsFp16 = false

      let hcX16Ptr = if (not isBatch) and (not useDevPos) and seqLen >= PrefillWmmaMinSeq and
                        engine.ws.xFp16.devPtr != nil and
                        engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16):
                       engine.ws.xFp16.devPtr
                     else: nil
      let singleSlotCanPipeW = (not isBatch) and seqLen >= 2 and seqLen <= 4 and
                               (useDevPos or (not engine.activeChunkHasMrope and
                                              (slotIdx >= engine.slotRopePosOffset.len or
                                               engine.slotRopePosOffset[slotIdx] == 0)))
      let canBatchPipeWX16 = ((isBatch and (not useDevPos) and seqLen >= 2) or singleSlotCanPipeW) and
                             seqLen <= 32 and hp.hcLowRank == 256 and
                             engine.ws.xFp16.devPtr != nil and
                             engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16)
      let wantBlockOutF16 = (not isBatch) and (not useDevPos) and seqLen >= PrefillWmmaMinSeq and hp.nEmb == 2048
      let hasLayerLora = engine.lora.active and l >= 0 and l < engine.lora.layers.len
      let hasShLora = hasLayerLora and engine.lora.layers[l].hasSharedLora
      let hasSsmBaLora = hasLayerLora and engine.lora.layers[l].hasSsmBaLora
      let ssmBaSupportsF16X = if hasSsmBaLora:
        (lw.ssmBetaAlpha.buf.devPtr != nil and
         (canLinearF32SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
          canLinearBf16SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
          canLinearQ8_0SmallRowFp16X(lw.ssmBetaAlpha, seqLen))) or
        (lw.ssmBetaAlpha.buf.devPtr == nil and
         lw.ssmBeta.buf.devPtr != nil and lw.ssmAlpha.buf.devPtr != nil and
         (canLinearF32SmallRowFp16X(lw.ssmAlpha, seqLen) or
          canLinearBf16SmallRowFp16X(lw.ssmAlpha, seqLen) or
          canLinearQ8_0SmallRowFp16X(lw.ssmAlpha, seqLen)) and
         (canLinearF32SmallRowFp16X(lw.ssmBeta, seqLen) or
          canLinearBf16SmallRowFp16X(lw.ssmBeta, seqLen) or
          canLinearQ8_0SmallRowFp16X(lw.ssmBeta, seqLen)))
      else:
        (lw.ssmBetaAlpha.buf.devPtr != nil and
         canDeltaNetBaFp16X(lw.ssmBetaAlpha.qType, hp.nEmb, hp.ssmDtRank, seqLen)) or
        (lw.ssmBetaAlpha.buf.devPtr == nil and
         lw.ssmBeta.buf.devPtr != nil and lw.ssmAlpha.buf.devPtr != nil and
         lw.ssmAlpha.qType == lw.ssmBeta.qType and
         canDeltaNetBaFp16X(lw.ssmBeta.qType, hp.nEmb, hp.ssmDtRank, seqLen))
      let batchSsmCanPipeW = lw.kind == alkQwen4Ssm and lw.wqkvGate.buf.devPtr == nil and
                             (isBatch or (hp.ssmStateSize <= GpuBlockSize and (hp.ssmStateSize and 31) == 0 and
                                          (hp.ssmInnerSize mod hp.ssmStateSize) == 0)) and
                             engine.ws.hcScratch.devPtr != nil and
                             engine.ws.hcScratch.sizeBytes >= seqLen * hp.ssmInnerSize * sizeof(float32) and
                             canLinearPipeWDualFp16X(lw.wqkv, lw.ssmGate, seqLen)
      let batchFullCanPipeW = lw.kind != alkQwen4Ssm and hp.headDim <= GpuBlockSize and
                              (2 * ((seqLen * hp.nHeadKv * hp.headDim + 3) and (not 3)) +
                               seqLen * hp.indexerHeadSize) * sizeof(float32) <= engine.ws.scratch1.sizeBytes and
                              canLinearPipeWTripleFp16X(lw.wq, lw.wk, lw.wv, seqLen) and
                              (lw.indexerKProj.buf.devPtr == nil or
                               canLinearBf16SmallRowFp16X(lw.indexerKProj, seqLen)) and
                              (lw.indexerQProj.buf.devPtr == nil or
                               canLinearBf16SmallRowFp16X(lw.indexerQProj, seqLen))
      let batchSkipAttnF32 = canBatchPipeWX16 and lw.hcAttnUp.qType == GgmlTypeQ4K and
                             ((batchSsmCanPipeW and ssmBaSupportsF16X) or batchFullCanPipeW)
      let batchWantAttnX16 = batchSkipAttnF32 or
                             (canBatchPipeWX16 and lw.hcAttnUp.qType == GgmlTypeQ4K and batchSsmCanPipeW)
      let ssmBaPrefillSupportsF16X = if hasSsmBaLora:
        (lw.ssmBetaAlpha.buf.devPtr != nil and
         (canLinearF32SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
          canLinearBf16SmallRowFp16X(lw.ssmBetaAlpha, seqLen) or
          canLinearWmmaFp16X(lw.ssmBetaAlpha, seqLen))) or
        (lw.ssmBetaAlpha.buf.devPtr == nil and
         lw.ssmBeta.buf.devPtr != nil and lw.ssmAlpha.buf.devPtr != nil and
         (canLinearF32SmallRowFp16X(lw.ssmAlpha, seqLen) or
          canLinearBf16SmallRowFp16X(lw.ssmAlpha, seqLen) or
          canLinearWmmaFp16X(lw.ssmAlpha, seqLen)) and
         (canLinearF32SmallRowFp16X(lw.ssmBeta, seqLen) or
          canLinearBf16SmallRowFp16X(lw.ssmBeta, seqLen) or
          canLinearWmmaFp16X(lw.ssmBeta, seqLen)))
      else:
        (lw.ssmBetaAlpha.buf.devPtr != nil and
         canDeltaNetBaWmmaFp16X(lw.ssmBetaAlpha.qType, hp.nEmb, hp.ssmDtRank, seqLen)) or
        (lw.ssmBetaAlpha.buf.devPtr == nil and
         lw.ssmBeta.buf.devPtr != nil and lw.ssmAlpha.buf.devPtr != nil and
         lw.ssmAlpha.qType == lw.ssmBeta.qType and
         canDeltaNetBaWmmaFp16X(lw.ssmBeta.qType, hp.nEmb, hp.ssmDtRank, seqLen))
      let skipAttnF32Out = batchSkipAttnF32 or
                           (hcX16Ptr != nil and
                           ((lw.kind == alkQwen4Ssm and
                             hp.ssmStateSize <= GpuBlockSize and (hp.ssmStateSize and 31) == 0 and
                             (hp.ssmInnerSize mod hp.ssmStateSize) == 0 and
                             ((lw.wqkvGate.buf.devPtr != nil and canLinearWmmaFp16X(lw.wqkvGate, seqLen)) or
                              (lw.wqkvGate.buf.devPtr == nil and canLinearWmmaFp16X(lw.wqkv, seqLen) and
                               canLinearWmmaFp16X(lw.ssmGate, seqLen))) and
                             ssmBaPrefillSupportsF16X) or
                            (lw.kind != alkQwen4Ssm and hp.headDim <= GpuBlockSize and
                             canLinearWmmaFp16X(lw.wq, seqLen) and
                             canLinearWmmaFp16X(lw.wk, seqLen) and
                             canLinearWmmaFp16X(lw.wv, seqLen) and
                             (lw.indexerKProj.buf.devPtr == nil or canLinearWmmaFp16X(lw.indexerKProj, seqLen)) and
                             (lw.indexerQProj.buf.devPtr == nil or canLinearWmmaFp16X(lw.indexerQProj, seqLen)))))
      let attnHcX16Ptr = if batchWantAttnX16: engine.ws.xFp16.devPtr else: hcX16Ptr
      var attnX16Ready = false
      timeOp(hcMs, stream):
        attnX16Ready = runHcMix(engine, engine.ws.hcState.devPtr, lw.hcAttnNorm, lw.hcAttnDownInject,
                                lw.hcAttnDown, lw.hcAttnInject, lw.hcAttnUp, hp, seqLen,
                                wantInject = true, xnPrecomputed = attnXnPrecomputed,
                                xnIsFp16 = attnXnIsFp16, xFp16Out = attnHcX16Ptr,
                                skipF32Out = skipAttnF32Out)
      var attnOutF16 = false
      if lw.kind == alkQwen4Ssm:
        timeOp(deltaNetMs, stream):
          attnOutF16 = runDeltaNet(engine, lw, l, hp, seqLen, isQwen4 = true, saveSnap = saveSsmSnap,
                                   slotIdx = slotIdx, isBatch = isBatch, xFp16Precomputed = attnX16Ready,
                                   wantOutFp16 = wantBlockOutF16,
                                   batchVerifyLen = batchVerifyLen)
      else:
        timeOp(fullAttnMs, stream):
          attnOutF16 = runGatedAttention(engine, lw, l, hp, startPos, seqLen, hasQGate = true,
                                         isQwen4 = true, useDevPos = useDevPos, useSparse = useSparse,
                                         slotIdx = slotIdx, isBatch = isBatch, xFp16Precomputed = attnX16Ready,
                                         wantOutFp16 = wantBlockOutF16,
                                         multiTokPerSlot = (isBatch and batchVerifyLen > 1),
                                         batchVerifyLen = batchVerifyLen)
      let ffnXnIsFp16 = canUseFp16HcXn(hp, lw.hcFfnDownInject, lw.hcFfnDown, lw.hcFfnInject,
                                       lw.hcFfnUp, seqLen, wantInject = true,
                                       engine.ws.scratch1.sizeBytes)
      timeOp(hcMs, stream):
        if useBf16Hc:
          let resInPtr = if hcInBf16: engine.ws.hcStateBf16.devPtr else: engine.ws.hcState.devPtr
          gpuHcCombineGroupedRmsNorm(engine.ws.hcScratch.devPtr, engine.ws.hcStateBf16.devPtr,
                                     engine.ws.scratch0.devPtr, engine.ws.hcInject.devPtr,
                                     lw.hcFfnNorm.devPtr, hp.hcMult, hp.nEmb, seqLen, hp.rmsEps, stream,
                                     outFp16 = ffnXnIsFp16, blockOutFp16 = attnOutF16,
                                     resHcIn = resInPtr, resInBf16 = hcInBf16, resOutBf16 = true)
          hcInBf16 = true
        else:
          gpuHcCombineGroupedRmsNorm(engine.ws.hcScratch.devPtr, engine.ws.hcState.devPtr,
                                     engine.ws.scratch0.devPtr, engine.ws.hcInject.devPtr,
                                     lw.hcFfnNorm.devPtr, hp.hcMult, hp.nEmb, seqLen, hp.rmsEps, stream,
                                     outFp16 = ffnXnIsFp16, blockOutFp16 = attnOutF16)

      let batchSkipFfnF32 = canBatchPipeWX16 and lw.hcFfnUp.qType == GgmlTypeQ4K and
                            lw.moeRouterW.buf.devPtr != nil and engine.ws.moeGrpMeta.devPtr != nil and
                            canFuseMoeWithSh(lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                             lw.moeShGate, lw.moeShUp, lw.moeShDown) and
                            ((canLinearF32SmallRowFp16X(lw.moeRouterW, seqLen) and
                              canMoeGroupedTile16WmmaWithSh(lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                                            lw.moeShGate, lw.moeShUp, lw.moeShDown,
                                                            hp.nExperts, hp.nExpertsUsed, seqLen,
                                                            engine.ws.scratch1.sizeBytes)) or
                             (seqLen >= 2 and seqLen <= 4 and
                              lw.moeRouterW.qType == int32(GgmlTypeF32) and
                              hp.nExperts > 0 and hp.nExperts <= 256 and
                              engine.ws.moeRouterDone.devPtr != nil and
                              canMoeGateUpGroupedTile4PipeWF16WithSh(lw.moeGateExps, lw.moeUpExps,
                                                                     lw.moeShGate, lw.moeShUp,
                                                                     hp.nExpertsUsed, seqLen)) or
                             (seqLen >= 5 and seqLen <= (if gpuSupportsSmallWmma16(): 8 else: 16) and
                              canLinearF32SmallRowFp16X(lw.moeRouterW, seqLen) and
                              canMoeGateUpGroupedTile4PipeWF16WithSh(lw.moeGateExps, lw.moeUpExps,
                                                                     lw.moeShGate, lw.moeShUp,
                                                                     hp.nExpertsUsed, seqLen) and
                              canMoeDownGroupedTile4PipeWF16WithSh(lw.moeDownExps, lw.moeShDown,
                                                                   hp.nExpertsUsed, seqLen,
                                                                   engine.ws.scratch1.sizeBytes)))
      let skipFfnF32Out = batchSkipFfnF32 or
                          (hcX16Ptr != nil and seqLen >= 64 and lw.moeRouterW.buf.devPtr != nil and
                          lw.moeShUp.buf.devPtr != nil and lw.moeShGateScalar.devPtr != nil and
                          engine.ws.moeDownBuf.devPtr != nil and hp.nEmb == 2048 and
                          canLinearWmmaFp16X(lw.moeRouterW, seqLen) and
                          canFusedGateUpWmmaFp16X(lw.moeShGate, lw.moeShUp, seqLen) and
                          canLinearWmmaFp16X(lw.moeShDown, seqLen) and
                          canMoePrefillFlatWithShGate(lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                                      hp.nExperts, hp.nExpertsUsed, seqLen,
                                                      engine.ws.scratch1.sizeBytes,
                                                      engine.ws.moeActiveExperts.sizeBytes) and
                          ((not hasShLora) or
                           (canLinearWmmaFp16X(lw.moeShGate, seqLen) and
                            canLinearWmmaFp16X(lw.moeShUp, seqLen) and
                            engine.ws.scratch1.sizeBytes >= seqLen * lw.moeShGate.nRows * sizeof(uint16) and
                            engine.ws.scratch2.sizeBytes >= seqLen * lw.moeShGate.nRows * sizeof(uint16))))
      let ffnHcX16Ptr = if batchSkipFfnF32: engine.ws.xFp16.devPtr else: hcX16Ptr
      var ffnX16Ready = false
      timeOp(hcMs, stream):
        ffnX16Ready = runHcMix(engine, engine.ws.hcState.devPtr, lw.hcFfnNorm, lw.hcFfnDownInject,
                               lw.hcFfnDown, lw.hcFfnInject, lw.hcFfnUp, hp, seqLen,
                               wantInject = true, xnPrecomputed = true, xnIsFp16 = ffnXnIsFp16,
                               xFp16Out = ffnHcX16Ptr, skipF32Out = skipFfnF32Out)
      var ffnOutF16 = false
      var fusedMoeHcDone = false
      var fusedMoeHcIsTile4 = false
      var fusedMoeHcIsFinal = false
      var fusedMoeHcTile4F16 = false
      if lw.moeRouterW.buf.devPtr != nil:
        let nextCanFuseHc = useBf16Hc and hcInBf16 and seqLen >= PrefillWmmaMinSeq and hp.nEmb == 2048 and
                            l < hp.nLayer - 1 and not engine.weights.layers[l + 1].hasPle
        var fuseNextXnF16 = false
        if nextCanFuseHc:
          let nextLw = engine.weights.layers[l + 1]
          fuseNextXnF16 = canUseFp16HcXn(hp, nextLw.hcAttnDownInject, nextLw.hcAttnDown,
                                         nextLw.hcAttnInject, nextLw.hcAttnUp, seqLen,
                                         wantInject = true, engine.ws.scratch1.sizeBytes)
        let tile4FuseNext = (not useBf16Hc) and (not hcInBf16) and seqLen >= 2 and seqLen <= 16 and
                            hp.nEmb == 2048 and l < hp.nLayer - 1 and
                            not engine.weights.layers[l + 1].hasPle
        let tile4FuseFinal = (not useBf16Hc) and (not hcInBf16) and seqLen >= 2 and seqLen <= 16 and
                             hp.nEmb == 2048 and l == hp.nLayer - 1 and
                             (not skipLmHead) and allTokenLogits
        timeOp(moeRoutedMs, stream):
          if fuseNextXnF16:
            let nextLw = engine.weights.layers[l + 1]
            ffnOutF16 = runMoeFfn(engine, lw, l, hp, seqLen, xFp16Precomputed = ffnX16Ready,
                                  wantOutFp16 = wantBlockOutF16,
                                  hcXnOut = engine.ws.hcScratch.devPtr,
                                  hcResOut = engine.ws.hcStateBf16.devPtr,
                                  hcResIn = engine.ws.hcStateBf16.devPtr,
                                  hcInject = engine.ws.hcInject.devPtr,
                                  hcNormW = nextLw.hcAttnNorm.devPtr,
                                  hcCombinedOut = addr fusedMoeHcDone)
          elif tile4FuseNext or tile4FuseFinal:
            let normPtr = if tile4FuseNext: engine.weights.layers[l + 1].hcAttnNorm.devPtr
                          else: engine.weights.outputHcNorm.devPtr
            var emptyMatTile4: GpuQuantMatrix
            let tile4XnF16 =
              if tile4FuseNext:
                let nextLw = engine.weights.layers[l + 1]
                canUseFp16HcXn(hp, nextLw.hcAttnDownInject, nextLw.hcAttnDown,
                               nextLw.hcAttnInject, nextLw.hcAttnUp, seqLen,
                               wantInject = true, engine.ws.scratch1.sizeBytes)
              else:
                canUseFp16HcXn(hp, emptyMatTile4, engine.weights.outputHcDown, emptyMatTile4,
                               engine.weights.outputHcUp, seqLen, wantInject = false,
                               engine.ws.scratch1.sizeBytes)
            ffnOutF16 = runMoeFfn(engine, lw, l, hp, seqLen, xFp16Precomputed = ffnX16Ready,
                                  wantOutFp16 = wantBlockOutF16,
                                  hcXnOut = engine.ws.hcScratch.devPtr,
                                  hcResOut = engine.ws.hcState.devPtr,
                                  hcResIn = engine.ws.hcState.devPtr,
                                  hcInject = engine.ws.hcInject.devPtr,
                                  hcNormW = normPtr,
                                  hcCombinedOut = addr fusedMoeHcDone,
                                  hcXnFp16 = tile4XnF16)
            fusedMoeHcIsTile4 = fusedMoeHcDone
            fusedMoeHcIsFinal = fusedMoeHcDone and tile4FuseFinal
            fusedMoeHcTile4F16 = fusedMoeHcDone and tile4XnF16
          else:
            ffnOutF16 = runMoeFfn(engine, lw, l, hp, seqLen, xFp16Precomputed = ffnX16Ready,
                                  wantOutFp16 = wantBlockOutF16)
      else:
        timeOp(moeRoutedMs, stream):
          runDenseFfn(engine, lw, l, seqLen, xFp16Precomputed = ffnX16Ready)
      if fusedMoeHcDone:
        if fusedMoeHcIsFinal:
          finalXnPrecomputed = true
          finalXnIsFp16 = fusedMoeHcTile4F16
          attnXnIsFp16 = false
        elif fusedMoeHcIsTile4:
          attnXnIsFp16 = fusedMoeHcTile4F16
          attnXnPrecomputed = true
        else:
          attnXnIsFp16 = true
          attnXnPrecomputed = true
          hcInBf16 = true
      else:
        timeOp(hcMs, stream):
          if l < hp.nLayer - 1 and not engine.weights.layers[l + 1].hasPle:
            let nextLw = engine.weights.layers[l + 1]
            attnXnIsFp16 = canUseFp16HcXn(hp, nextLw.hcAttnDownInject, nextLw.hcAttnDown,
                                          nextLw.hcAttnInject, nextLw.hcAttnUp, seqLen,
                                          wantInject = true, engine.ws.scratch1.sizeBytes)
            if useBf16Hc:
              gpuHcCombineGroupedRmsNorm(engine.ws.hcScratch.devPtr, engine.ws.hcStateBf16.devPtr,
                                         engine.ws.scratch0.devPtr, engine.ws.hcInject.devPtr,
                                         nextLw.hcAttnNorm.devPtr,
                                         hp.hcMult, hp.nEmb, seqLen, hp.rmsEps, stream,
                                         outFp16 = attnXnIsFp16, blockOutFp16 = ffnOutF16,
                                         resHcIn = (if hcInBf16: engine.ws.hcStateBf16.devPtr else: engine.ws.hcState.devPtr),
                                         resInBf16 = hcInBf16, resOutBf16 = true)
              hcInBf16 = true
            else:
              gpuHcCombineGroupedRmsNorm(engine.ws.hcScratch.devPtr, engine.ws.hcState.devPtr,
                                         engine.ws.scratch0.devPtr, engine.ws.hcInject.devPtr,
                                         nextLw.hcAttnNorm.devPtr,
                                         hp.hcMult, hp.nEmb, seqLen, hp.rmsEps, stream,
                                         outFp16 = attnXnIsFp16, blockOutFp16 = ffnOutF16)
            attnXnPrecomputed = true
          elif l == hp.nLayer - 1 and not skipLmHead and (seqLen == 1 or allTokenLogits):
            var emptyMatFinal: GpuQuantMatrix
            finalXnIsFp16 = canUseFp16HcXn(hp, emptyMatFinal, engine.weights.outputHcDown, emptyMatFinal,
                                           engine.weights.outputHcUp, seqLen, wantInject = false,
                                           engine.ws.scratch1.sizeBytes)
            gpuHcCombineGroupedRmsNorm(engine.ws.hcScratch.devPtr, engine.ws.hcState.devPtr,
                                       engine.ws.scratch0.devPtr, engine.ws.hcInject.devPtr,
                                       engine.weights.outputHcNorm.devPtr,
                                       hp.hcMult, hp.nEmb, seqLen, hp.rmsEps, stream,
                                       outFp16 = finalXnIsFp16, blockOutFp16 = ffnOutF16,
                                       resHcIn = (if hcInBf16: engine.ws.hcStateBf16.devPtr else: engine.ws.hcState.devPtr),
                                       resInBf16 = hcInBf16, resOutBf16 = false)
            hcInBf16 = false
            finalXnPrecomputed = true
            attnXnIsFp16 = false
          else:
            if hcInBf16:
              gpuHcCombine(engine.ws.hcState.devPtr, engine.ws.scratch0.devPtr,
                           engine.ws.hcInject.devPtr, hp.hcMult, hp.nEmb, seqLen, stream,
                           blockOutFp16 = ffnOutF16,
                           resHcIn = engine.ws.hcStateBf16.devPtr, resInBf16 = true)
              hcInBf16 = false
            else:
              gpuHcCombine(engine.ws.hcState.devPtr, engine.ws.scratch0.devPtr,
                           engine.ws.hcInject.devPtr, hp.hcMult, hp.nEmb, seqLen, stream,
                           blockOutFp16 = ffnOutF16)
            attnXnPrecomputed = false
            attnXnIsFp16 = false

    # Final HC collapse -> LM head logits in act0 (skipped on intermediate prefill chunks).
    if not skipLmHead:
      var emptyMat: GpuQuantMatrix
      let logitsSeq = if allTokenLogits: seqLen else: 1
      let headHcPtr = if allTokenLogits:
        engine.ws.hcState.devPtr
      else:
        let hcDim = hp.hcMult * hp.nEmb
        let lastHcOff = (seqLen - 1) * hcDim * sizeof(float32)
        cast[pointer](cast[uint](engine.ws.hcState.devPtr) + uint(lastHcOff))
      let lmCanBatchArgmax = greedyArgmaxOut != nil and
                             canFuseQ6KLmHeadArgmaxBatch(engine.weights.outputWeight.qType,
                                                         engine.weights.outputWeight.nCols,
                                                         engine.weights.outputWeight.nRows,
                                                         logitsSeq, engine.ws.act0.sizeBytes)
      let lmCanPipeWF16 = (not lmCanBatchArgmax) and
                          canLinearQ6KPipeWLogitsFp16X(engine.weights.outputWeight, logitsSeq)
      let lmCanDirectF16 = (lmCanBatchArgmax or lmCanPipeWF16) and
                           logitsSeq >= 2 and logitsSeq <= 32 and hp.hcLowRank == 256 and
                           engine.weights.outputHcUp.qType == GgmlTypeQ4K and
                           engine.ws.xFp16.devPtr != nil and
                           engine.ws.xFp16.sizeBytes >= logitsSeq * hp.nEmb * sizeof(uint16)
      var lmX16Ready = false
      timeOp(hcMs, stream):
        lmX16Ready = runHcMix(engine, headHcPtr, engine.weights.outputHcNorm, emptyMat,
                              engine.weights.outputHcDown, emptyMat, engine.weights.outputHcUp,
                              hp, logitsSeq, wantInject = false, xnPrecomputed = finalXnPrecomputed,
                              xnIsFp16 = finalXnIsFp16,
                              xFp16Out = (if lmCanDirectF16: engine.ws.xFp16.devPtr else: nil),
                              skipF32Out = lmCanDirectF16)
      timeOp(lmHeadMs, stream):
        if lmCanBatchArgmax:
          let lmUseF16 = engine.ws.xFp16.devPtr != nil and
                         engine.ws.xFp16.sizeBytes >= logitsSeq * hp.nEmb * sizeof(uint16)
          if lmUseF16:
            if not lmX16Ready:
              gpuConvertF32ToF16(engine.ws.xFp16.devPtr, engine.ws.act1.devPtr, logitsSeq * hp.nEmb, stream)
            gpuLinearQ6KArgmaxBatch(greedyArgmaxOut, engine.ws.act0.devPtr,
                                    engine.ws.xFp16.devPtr, engine.weights.outputWeight.buf.devPtr,
                                    engine.weights.outputWeight.nCols,
                                    engine.weights.outputWeight.nRows,
                                    logitsSeq, stream, xIsFp16 = true)
          else:
            gpuLinearQ6KArgmaxBatch(greedyArgmaxOut, engine.ws.act0.devPtr,
                                    engine.ws.act1.devPtr, engine.weights.outputWeight.buf.devPtr,
                                    engine.weights.outputWeight.nCols,
                                    engine.weights.outputWeight.nRows,
                                    logitsSeq, stream)
        elif lmCanPipeWF16 and lmX16Ready:
          gpuLinear(engine.ws.act0.devPtr, engine.ws.xFp16.devPtr, engine.weights.outputWeight,
                    logitsSeq, stream, xIsFp16 = true)
          if greedyArgmaxOut != nil:
            gpuArgmaxBatch(greedyArgmaxOut, engine.ws.act0.devPtr, hp.nVocab, logitsSeq, stream,
                           scratchBuf = engine.ws.argmaxPartBuf.devPtr)
        else:
          gpuLinear(engine.ws.act0.devPtr, engine.ws.act1.devPtr, engine.weights.outputWeight, logitsSeq, stream)
          if greedyArgmaxOut != nil:
            gpuArgmaxBatch(greedyArgmaxOut, engine.ws.act0.devPtr, hp.nVocab, logitsSeq, stream,
                           scratchBuf = engine.ws.argmaxPartBuf.devPtr)

    when defined(profileHippo):
      let isProfTarget =
        when defined(profilePrefill): (seqLen >= 64)
        else: (seqLen == 1 or allTokenLogits)
      let profReportAt =
        when defined(profilePrefill): 4
        else: 10
      if isProfTarget:
        inc gProfileStats.decodeSteps
        if gProfileStats.decodeSteps == profReportAt:
          let n = float64(gProfileStats.decodeSteps)
          let tot = (gProfileStats.hcMs + gProfileStats.pleMs + gProfileStats.deltaNetMs +
                     gProfileStats.fullAttnMs + gProfileStats.moeRoutedMs + gProfileStats.lmHeadMs) / n
          echo &"[PROFILE avg/step (seqLen={seqLen}) over {gProfileStats.decodeSteps} steps, sum={tot:.2f} ms]"
          echo &"  HC (81x)      : {gProfileStats.hcMs/n:6.2f} ms ({100.0*gProfileStats.hcMs/n/tot:4.1f}%)"
          echo &"  PLE (1x)      : {gProfileStats.pleMs/n:6.2f} ms ({100.0*gProfileStats.pleMs/n/tot:4.1f}%)"
          echo &"  DeltaNet (30x): {gProfileStats.deltaNetMs/n:6.2f} ms ({100.0*gProfileStats.deltaNetMs/n/tot:4.1f}%)"
          echo &"  FullAttn (10x): {gProfileStats.fullAttnMs/n:6.2f} ms ({100.0*gProfileStats.fullAttnMs/n/tot:4.1f}%)"
          echo &"  MoE+Sh (40x)  : {gProfileStats.moeRoutedMs/n:6.2f} ms ({100.0*gProfileStats.moeRoutedMs/n/tot:4.1f}%)"
          echo &"  LM Head (1x)  : {gProfileStats.lmHeadMs/n:6.2f} ms ({100.0*gProfileStats.lmHeadMs/n/tot:4.1f}%)"
    return

  # Standard residual architectures: Llama, Qwen3, Qwen3.5 dense, Qwen3.6 MoE.
  timeOp(otherMs, stream):
    gpuRmsNorm(engine.ws.act1.devPtr, engine.ws.act0.devPtr,
               engine.weights.layers[0].attnNorm.devPtr, hp.nEmb, seqLen, hp.rmsEps, stream)

  for l in 0 ..< hp.nLayer:
    let lw = engine.weights.layers[l]
    case lw.kind
    of alkLlama:
      timeOp(fullAttnMs, stream):
        runGatedAttention(engine, lw, l, hp, startPos, seqLen, hasQGate = false,
                          useDevPos = useDevPos, slotIdx = slotIdx, isBatch = isBatch)
      timeOp(otherMs, stream):
        gpuResidualRmsNorm(engine.ws.act1.devPtr, engine.ws.act0.devPtr,
                           engine.ws.scratch0.devPtr, lw.ffnNorm.devPtr,
                           hp.nEmb, seqLen, hp.rmsEps, stream)
      timeOp(moeRoutedMs, stream):
        runDenseFfn(engine, lw, l, seqLen)
    of alkQwen35DenseAttn:
      timeOp(fullAttnMs, stream):
        runGatedAttention(engine, lw, l, hp, startPos, seqLen, hasQGate = true,
                          useDevPos = useDevPos, slotIdx = slotIdx, isBatch = isBatch)
      timeOp(otherMs, stream):
        gpuResidualRmsNorm(engine.ws.act1.devPtr, engine.ws.act0.devPtr,
                           engine.ws.scratch0.devPtr, lw.postAttnNorm.devPtr,
                           hp.nEmb, seqLen, hp.rmsEps, stream)
      timeOp(moeRoutedMs, stream):
        runDenseFfn(engine, lw, l, seqLen)
    of alkQwen35DenseSsm:
      timeOp(deltaNetMs, stream):
        runDeltaNet(engine, lw, l, hp, seqLen, slotIdx = slotIdx, isBatch = isBatch)
      timeOp(otherMs, stream):
        gpuResidualRmsNorm(engine.ws.act1.devPtr, engine.ws.act0.devPtr,
                           engine.ws.scratch0.devPtr, lw.postAttnNorm.devPtr,
                           hp.nEmb, seqLen, hp.rmsEps, stream)
      timeOp(moeRoutedMs, stream):
        runDenseFfn(engine, lw, l, seqLen)
    of alkQwen35MoeAttn:
      timeOp(fullAttnMs, stream):
        runGatedAttention(engine, lw, l, hp, startPos, seqLen, hasQGate = true,
                          useDevPos = useDevPos, slotIdx = slotIdx, isBatch = isBatch)
      timeOp(otherMs, stream):
        gpuResidualRmsNorm(engine.ws.act1.devPtr, engine.ws.act0.devPtr,
                           engine.ws.scratch0.devPtr, lw.postAttnNorm.devPtr,
                           hp.nEmb, seqLen, hp.rmsEps, stream)
      timeOp(moeRoutedMs, stream):
        runMoeFfn(engine, lw, l, hp, seqLen)
    of alkQwen35MoeSsm:
      timeOp(deltaNetMs, stream):
        runDeltaNet(engine, lw, l, hp, seqLen, slotIdx = slotIdx, isBatch = isBatch)
      timeOp(otherMs, stream):
        gpuResidualRmsNorm(engine.ws.act1.devPtr, engine.ws.act0.devPtr,
                           engine.ws.scratch0.devPtr, lw.postAttnNorm.devPtr,
                           hp.nEmb, seqLen, hp.rmsEps, stream)
      timeOp(moeRoutedMs, stream):
        runMoeFfn(engine, lw, l, hp, seqLen)
    of alkQwen4Ssm, alkQwen4Attn:
      discard

    timeOp(otherMs, stream):
      if l < hp.nLayer - 1:
        gpuResidualRmsNorm(engine.ws.act1.devPtr, engine.ws.act0.devPtr,
                           engine.ws.scratch0.devPtr, engine.weights.layers[l + 1].attnNorm.devPtr,
                           hp.nEmb, seqLen, hp.rmsEps, stream)
      else:
        gpuAdd(engine.ws.act0.devPtr, engine.ws.act0.devPtr,
               engine.ws.scratch0.devPtr, hp.nEmb * seqLen, stream)

  if not skipLmHead:
    let logitsSeq = if allTokenLogits: seqLen else: 1
    let headHidden = if allTokenLogits:
      engine.ws.act0.devPtr
    else:
      let lastTokOff = (seqLen - 1) * hp.nEmb * sizeof(float32)
      cast[pointer](cast[uint](engine.ws.act0.devPtr) + uint(lastTokOff))
    timeOp(otherMs, stream):
      gpuRmsNorm(engine.ws.act1.devPtr, headHidden, engine.weights.outputNorm.devPtr,
                 hp.nEmb, logitsSeq, hp.rmsEps, stream)
    timeOp(lmHeadMs, stream):
      if greedyArgmaxOut != nil and
         canFuseQ6KLmHeadArgmaxBatch(engine.weights.outputWeight.qType,
                                     engine.weights.outputWeight.nCols,
                                     engine.weights.outputWeight.nRows,
                                     logitsSeq, engine.ws.act0.sizeBytes):
        let lmUseF16 = engine.ws.xFp16.devPtr != nil and
                       engine.ws.xFp16.sizeBytes >= logitsSeq * hp.nEmb * sizeof(uint16)
        if lmUseF16:
          gpuConvertF32ToF16(engine.ws.xFp16.devPtr, engine.ws.act1.devPtr, logitsSeq * hp.nEmb, stream)
          gpuLinearQ6KArgmaxBatch(greedyArgmaxOut, engine.ws.act0.devPtr,
                                  engine.ws.xFp16.devPtr, engine.weights.outputWeight.buf.devPtr,
                                  engine.weights.outputWeight.nCols,
                                  engine.weights.outputWeight.nRows,
                                  logitsSeq, stream, xIsFp16 = true)
        else:
          gpuLinearQ6KArgmaxBatch(greedyArgmaxOut, engine.ws.act0.devPtr,
                                  engine.ws.act1.devPtr, engine.weights.outputWeight.buf.devPtr,
                                  engine.weights.outputWeight.nCols,
                                  engine.weights.outputWeight.nRows,
                                  logitsSeq, stream)
      else:
        gpuLinear(engine.ws.act0.devPtr, engine.ws.act1.devPtr, engine.weights.outputWeight, logitsSeq, stream)
        if greedyArgmaxOut != nil:
          gpuArgmaxBatch(greedyArgmaxOut, engine.ws.act0.devPtr, hp.nVocab, logitsSeq, stream,
                         scratchBuf = engine.ws.argmaxPartBuf.devPtr)

  when defined(profileHippo):
    if seqLen == 1:
      inc gProfileStats.decodeSteps
      if gProfileStats.decodeSteps == 10:
        let n = float64(gProfileStats.decodeSteps)
        let tot = (gProfileStats.deltaNetMs + gProfileStats.fullAttnMs +
                   gProfileStats.moeRoutedMs + gProfileStats.lmHeadMs + gProfileStats.otherMs) / n
        echo &"[PROFILE avg/tok over {gProfileStats.decodeSteps} decode steps, sum={tot:.2f} ms]"
        echo &"  DeltaNet      : {gProfileStats.deltaNetMs/n:6.2f} ms ({100.0*gProfileStats.deltaNetMs/n/tot:4.1f}%)"
        echo &"  FullAttn      : {gProfileStats.fullAttnMs/n:6.2f} ms ({100.0*gProfileStats.fullAttnMs/n/tot:4.1f}%)"
        echo &"  FFN/MoE       : {gProfileStats.moeRoutedMs/n:6.2f} ms ({100.0*gProfileStats.moeRoutedMs/n/tot:4.1f}%)"
        echo &"  LM Head (1x)  : {gProfileStats.lmHeadMs/n:6.2f} ms ({100.0*gProfileStats.lmHeadMs/n/tot:4.1f}%)"
        echo &"  Norms/Other   : {gProfileStats.otherMs/n:6.2f} ms ({100.0*gProfileStats.otherMs/n/tot:4.1f}%)"

proc forwardTokensGpu*(engine: var HippoEngine, hp: HParams,
                       tokens: openArray[int32], startPos: int,
                       skipLmHead = false) =
  ## Run full transformer forward pass on GPU for `tokens`, leaving last-token logits in act0.
  flushPendingDeltaNetReplay(engine, hp, slot = 0)
  let seqLen = tokens.len
  if startPos + seqLen > engine.maxContextLen:
    raise newException(ValueError, "KV cache full")

  let oldScratchPtr = engine.ws.scratch0.devPtr
  initWorkspace(engine.ws, hp, seqLen, engine.maxContextLen)
  if engine.ws.scratch0.devPtr != oldScratchPtr:
    invalidateDecodeGraph(engine)

  let stream = engine.ws.stream
  hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, unsafeAddr tokens[0],
                   seqLen * sizeof(int32), HippoMemcpyHostToDevice, stream)
  var pleF16 = false
  if hp.arch == "qwen4exp":
    pleF16 = canUploadPleFp16(engine, hp, seqLen)
    timeOp(pleMs, stream):
      pleLookupAndUpload(engine, hp, tokens, startPos, outFp16 = pleF16)

  forwardGpuBody(engine, hp, seqLen, startPos, useDevPos = false, skipLmHead = skipLmHead,
                 pleEmbIsFp16 = pleF16)

  if hp.arch == "qwen4exp":
    for tok in tokens:
      engine.prevTokens.add(tok)
      if engine.slotPrevTokens.len > 0:
        engine.slotPrevTokens[0].add(tok)
  for tok in tokens:
    engine.cachedTokens.add(tok)
    if engine.slotCachedTokens.len > 0:
      engine.slotCachedTokens[0].add(tok)
  engine.kv.curLen = startPos + seqLen
  if engine.kv.slotCurLen.len > 0:
    engine.kv.slotCurLen[0] = engine.kv.curLen

proc qsaGraphMode(hp: HParams, totalCtx: int): int =
  ## Return 0 for dense HIP graph, 1 for sparse QSA HIP graph, or -1 in the narrow transition window.
  if hp.indexerTopK <= 0 or totalCtx <= hp.indexerTopK:
    return 0
  var maxCompress = 0
  for c in hp.compressRatios:
    if int(c) > maxCompress:
      maxCompress = int(c)
  if maxCompress > 0 and totalCtx >= hp.indexerTopK + maxCompress:
    return 1
  -1

proc forwardDecodeTokenTimed*(engine: var HippoEngine, hp: HParams,
                              token: int32, gpuMs: var float32): int32 =
  ## Run one decode step on GPU (via captured dense or sparse QSA HIP Graph), returning next token + GPU ms.
  flushPendingDeltaNetReplay(engine, hp, slot = 0)
  let stream = engine.ws.stream
  let startPos = engine.kv.curLen
  if startPos + 1 > engine.maxContextLen:
    raise newException(ValueError, "KV cache full")
  var tokVal = token
  var posVal = cint(startPos)

  when UseGpuGraph:
    let gMode = qsaGraphMode(hp, startPos + 1)
    if (not stageProfActive()) and gMode >= 0 and (engine.slotRopePosOffset.len == 0 or engine.slotRopePosOffset[0] == 0):
      let useSparse = gMode == 1
      if not useSparse:
        if not engine.decodeGraphReady:
          hippoStreamSynchronize(stream)
          hippoStreamBeginCapture(stream)
          forwardGpuBody(engine, hp, 1, 0, useDevPos = true, useSparse = false)
          gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                    scratchBuf = engine.ws.argmaxPartBuf.devPtr)
          let graph = hippoStreamEndCapture(stream)
          engine.decodeGraphExec = hippoGraphInstantiate(graph)
          hippoGraphDestroy(graph)
          engine.decodeGraphReady = true
      else:
        let bucketPos = ensureSparseQsaGraphBucket(engine, startPos + 1)
        if not engine.sparseDecodeGraphReady:
          engine.curQsaMaxPos = bucketPos
          try:
            hippoStreamSynchronize(stream)
            hippoStreamBeginCapture(stream)
            forwardGpuBody(engine, hp, 1, 0, useDevPos = true, useSparse = true)
            gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                      scratchBuf = engine.ws.argmaxPartBuf.devPtr)
            let graph = hippoStreamEndCapture(stream)
            engine.sparseDecodeGraphExec = hippoGraphInstantiate(graph)
            hippoGraphDestroy(graph)
            engine.sparseDecodeGraphReady = true
          finally:
            engine.curQsaMaxPos = 0

      hippoEventRecord(engine.ws.benchStartEvt, stream)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr tokVal, sizeof(int32),
                       HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr posVal, sizeof(cint),
                       HippoMemcpyHostToDevice, stream)
      if hp.arch == "qwen4exp":
        pleLookupAndUpload(engine, hp, [tokVal], startPos)
      if not useSparse:
        hippoGraphLaunch(engine.decodeGraphExec, stream)
      else:
        hippoGraphLaunch(engine.sparseDecodeGraphExec, stream)
      hippoEventRecord(engine.ws.benchEndEvt, stream)
      var nextTok: cint
      hippoMemcpyAsync(addr nextTok, engine.ws.argmaxResult.devPtr,
                       sizeof(cint), HippoMemcpyDeviceToHost, stream)
      hippoStreamSynchronize(stream)
      gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
      if hp.arch == "qwen4exp":
        engine.prevTokens.add(tokVal)
      engine.cachedTokens.add(tokVal)
      engine.kv.curLen = startPos + 1
      return int32(nextTok)

  let toks = [tokVal]
  let profStarted = stageProfBeginStep(pbDecode, 1)
  defer: stageProfEndStep(stream, profStarted)
  hippoEventRecord(engine.ws.benchStartEvt, stream)
  forwardTokensGpu(engine, hp, toks, startPos)
  withStage(psLmHead, stream):
    gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
              scratchBuf = engine.ws.argmaxPartBuf.devPtr)
  hippoEventRecord(engine.ws.benchEndEvt, stream)
  var nextTok: cint
  hippoMemcpyAsync(addr nextTok, engine.ws.argmaxResult.devPtr,
                   sizeof(cint), HippoMemcpyDeviceToHost, stream)
  hippoStreamSynchronize(stream)
  gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
  int32(nextTok)

proc forwardDecodeTokenLogitsTimed*(engine: var HippoEngine, hp: HParams,
                                    token: int32, logitsOut: var seq[float32],
                                    gpuMs: var float32) =
  ## Run one decode step on GPU (via captured dense or sparse QSA HIP Graph) and copy logits [nVocab] to host.
  flushPendingDeltaNetReplay(engine, hp, slot = 0)
  let stream = engine.ws.stream
  let startPos = engine.kv.curLen
  if startPos + 1 > engine.maxContextLen:
    raise newException(ValueError, "KV cache full")
  var tokVal = token
  var posVal = cint(startPos)
  logitsOut.setLen(hp.nVocab)

  when UseGpuGraph:
    let gMode = qsaGraphMode(hp, startPos + 1)
    if (not stageProfActive()) and gMode >= 0 and (engine.slotRopePosOffset.len == 0 or engine.slotRopePosOffset[0] == 0):
      let useSparse = gMode == 1
      if not useSparse:
        if not engine.decodeGraphReady:
          hippoStreamSynchronize(stream)
          hippoStreamBeginCapture(stream)
          forwardGpuBody(engine, hp, 1, 0, useDevPos = true, useSparse = false)
          gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                    scratchBuf = engine.ws.argmaxPartBuf.devPtr)
          let graph = hippoStreamEndCapture(stream)
          engine.decodeGraphExec = hippoGraphInstantiate(graph)
          hippoGraphDestroy(graph)
          engine.decodeGraphReady = true
      else:
        let bucketPos = ensureSparseQsaGraphBucket(engine, startPos + 1)
        if not engine.sparseDecodeGraphReady:
          engine.curQsaMaxPos = bucketPos
          try:
            hippoStreamSynchronize(stream)
            hippoStreamBeginCapture(stream)
            forwardGpuBody(engine, hp, 1, 0, useDevPos = true, useSparse = true)
            gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                      scratchBuf = engine.ws.argmaxPartBuf.devPtr)
            let graph = hippoStreamEndCapture(stream)
            engine.sparseDecodeGraphExec = hippoGraphInstantiate(graph)
            hippoGraphDestroy(graph)
            engine.sparseDecodeGraphReady = true
          finally:
            engine.curQsaMaxPos = 0

      hippoEventRecord(engine.ws.benchStartEvt, stream)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr tokVal, sizeof(int32),
                       HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr posVal, sizeof(cint),
                       HippoMemcpyHostToDevice, stream)
      if hp.arch == "qwen4exp":
        pleLookupAndUpload(engine, hp, [tokVal], startPos)
      if not useSparse:
        hippoGraphLaunch(engine.decodeGraphExec, stream)
      else:
        hippoGraphLaunch(engine.sparseDecodeGraphExec, stream)
      hippoEventRecord(engine.ws.benchEndEvt, stream)
      hippoMemcpyAsync(addr logitsOut[0], engine.ws.act0.devPtr,
                       hp.nVocab * sizeof(float32), HippoMemcpyDeviceToHost, stream)
      hippoStreamSynchronize(stream)
      gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
      if hp.arch == "qwen4exp":
        engine.prevTokens.add(tokVal)
      engine.cachedTokens.add(tokVal)
      engine.kv.curLen = startPos + 1
      return

  let toks = [tokVal]
  hippoEventRecord(engine.ws.benchStartEvt, stream)
  forwardTokensGpu(engine, hp, toks, startPos)
  hippoEventRecord(engine.ws.benchEndEvt, stream)
  hippoStreamSynchronize(stream)
  gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
  hippoMemcpy(addr logitsOut[0], engine.ws.act0.devPtr,
              hp.nVocab * sizeof(float32), HippoMemcpyDeviceToHost)

proc runMtpForwardBody(engine: var HippoEngine, hp: HParams, hInPtr: pointer,
                       seqLen, startPos: int, wantLogits, useDevPos: bool,
                       useSparse = false, useDraftArgmax = true,
                       slotIdx = 0, isBatch = false, multiTokPerSlot = false) =
  ## Run Qwen4 MTP layer (blk.<nLayer>) from tokenIdBuf and hInPtr, leaving h_mtp in hcState.
  let stream = engine.ws.stream
  let mtpProfTok = if stageProfActive(): stageProfBegin(psMtpDraft, stream, opaque = true) else: -1
  defer:
    if mtpProfTok >= 0:
      stageProfEnd(mtpProfTok, stream)
  let mtp = engine.weights.mtp
  let hc = hp.hcMult
  let hcDim = hc * hp.nEmb

  gpuEmbedding(engine.ws.act0.devPtr, engine.weights.tokEmb,
               engine.ws.tokenIdBuf.devPtr, seqLen, stream)
  if engine.activeChunkHasVision and (not useDevPos) and (not isBatch):
    gpuSpliceVisionEmbeddings(engine.ws.act0.devPtr, engine.ws.visionEmbsBuf.devPtr,
                              engine.ws.visionEmbMapBuf.devPtr, seqLen, hp.nEmb, stream)
  gpuRmsNorm(engine.ws.act1.devPtr, engine.ws.act0.devPtr,
             mtp.eNorm.devPtr, hp.nEmb, seqLen, hp.rmsEps, stream)
  gpuRmsNorm(engine.ws.scratch1.devPtr, hInPtr,
             mtp.hNorm.devPtr, hcDim, seqLen, hp.rmsEps, stream)
  gpuMtpConcatEh(engine.ws.scratch0.devPtr, engine.ws.act1.devPtr,
                 engine.ws.scratch1.devPtr, hc, hp.nEmb, seqLen, stream)
  gpuLinear(engine.ws.hcState.devPtr, engine.ws.scratch0.devPtr,
            mtp.ehProj, seqLen * hc, stream)

  let lw = mtp.layer
  if not wantLogits:
    # KV-only path for prefill initMtpChunk and MTP Phase D catchup.
    # Downstream callers only read the MTP attention K/V and QSA indexer K caches.
    let kvWantX16 = (not isBatch) and (not useDevPos) and seqLen >= 64 and engine.ws.xFp16.devPtr != nil and
                    engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
                    (canLinearWmmaFp16X(lw.wk, seqLen) or canLinearWmmaFp16X(lw.wv, seqLen))
    let hcX16Ptr = if kvWantX16: engine.ws.xFp16.devPtr else: nil
    let x16Ready = runHcMix(engine, engine.ws.hcState.devPtr, lw.hcAttnNorm, lw.hcAttnDownInject,
                            lw.hcAttnDown, lw.hcAttnInject, lw.hcAttnUp, hp, seqLen,
                            wantInject = false, xnPrecomputed = false,
                            xFp16Out = hcX16Ptr, skipF32Out = false)
    runGatedAttentionKvOnly(engine, lw, hp.nLayer, hp, startPos, seqLen,
                            isQwen4 = true, useDevPos = useDevPos,
                            slotIdx = slotIdx, isBatch = isBatch,
                            multiTokPerSlot = multiTokPerSlot,
                            xFp16Precomputed = x16Ready)
    return

  let mtpSkipAttnF32 = isBatch and (not useDevPos) and seqLen >= 4 and seqLen <= 32 and
                       hp.hcLowRank == 256 and lw.hcAttnUp.qType == GgmlTypeQ4K and
                       hp.headDim <= GpuBlockSize and
                       engine.ws.xFp16.devPtr != nil and
                       engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
                       (2 * ((seqLen * hp.nHeadKv * hp.headDim + 3) and (not 3)) +
                        seqLen * hp.indexerHeadSize) * sizeof(float32) <= engine.ws.scratch1.sizeBytes and
                       canLinearPipeWTripleFp16X(lw.wq, lw.wk, lw.wv, seqLen) and
                       (lw.indexerKProj.buf.devPtr == nil or
                        canLinearBf16SmallRowFp16X(lw.indexerKProj, seqLen)) and
                       ((not useSparse) or lw.indexerQProj.buf.devPtr == nil or
                        canLinearBf16SmallRowFp16X(lw.indexerQProj, seqLen))
  let mtpAttnX16Ready = runHcMix(engine, engine.ws.hcState.devPtr, lw.hcAttnNorm, lw.hcAttnDownInject,
                                 lw.hcAttnDown, lw.hcAttnInject, lw.hcAttnUp, hp, seqLen,
                                 wantInject = true, xnPrecomputed = false,
                                 xFp16Out = (if mtpSkipAttnF32: engine.ws.xFp16.devPtr else: nil),
                                 skipF32Out = mtpSkipAttnF32)
  runGatedAttention(engine, lw, hp.nLayer, hp, startPos, seqLen, hasQGate = true,
                    isQwen4 = true, useDevPos = useDevPos, useSparse = useSparse,
                    slotIdx = slotIdx, isBatch = isBatch,
                    xFp16Precomputed = mtpAttnX16Ready,
                    multiTokPerSlot = multiTokPerSlot)
  let mtpFfnXnFp16 = canUseFp16HcXn(hp, lw.hcFfnDownInject, lw.hcFfnDown, lw.hcFfnInject,
                                    lw.hcFfnUp, seqLen, wantInject = true,
                                    engine.ws.scratch1.sizeBytes)
  gpuHcCombineGroupedRmsNorm(engine.ws.hcScratch.devPtr, engine.ws.hcState.devPtr,
                             engine.ws.scratch0.devPtr, engine.ws.hcInject.devPtr,
                             lw.hcFfnNorm.devPtr, hc, hp.nEmb, seqLen, hp.rmsEps, stream,
                             outFp16 = mtpFfnXnFp16)
  let mtpSkipFfnF32 = isBatch and (not useDevPos) and seqLen >= 2 and seqLen <= 32 and
                      hp.hcLowRank == 256 and lw.hcFfnUp.qType == GgmlTypeQ4K and
                      lw.moeRouterW.buf.devPtr != nil and engine.ws.moeGrpMeta.devPtr != nil and
                      engine.ws.xFp16.devPtr != nil and
                      engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16) and
                      canFuseMoeWithSh(lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                       lw.moeShGate, lw.moeShUp, lw.moeShDown) and
                      ((seqLen >= 5 and canLinearF32SmallRowFp16X(lw.moeRouterW, seqLen) and
                        canMoeGroupedTile16WmmaWithSh(lw.moeGateExps, lw.moeUpExps, lw.moeDownExps,
                                                      lw.moeShGate, lw.moeShUp, lw.moeShDown,
                                                      hp.nExperts, hp.nExpertsUsed, seqLen,
                                                      engine.ws.scratch1.sizeBytes)) or
                       (seqLen >= 2 and seqLen <= 4 and
                        lw.moeRouterW.qType == int32(GgmlTypeF32) and
                        hp.nExperts > 0 and hp.nExperts <= 256 and
                        engine.ws.moeRouterDone.devPtr != nil and
                        canMoeGateUpGroupedTile4PipeWF16WithSh(lw.moeGateExps, lw.moeUpExps,
                                                               lw.moeShGate, lw.moeShUp,
                                                               hp.nExpertsUsed, seqLen)))
  let mtpFfnX16Ready = runHcMix(engine, engine.ws.hcState.devPtr, lw.hcFfnNorm, lw.hcFfnDownInject,
                                lw.hcFfnDown, lw.hcFfnInject, lw.hcFfnUp, hp, seqLen,
                                wantInject = true, xnPrecomputed = true, xnIsFp16 = mtpFfnXnFp16,
                                xFp16Out = (if mtpSkipFfnF32: engine.ws.xFp16.devPtr else: nil),
                                skipF32Out = mtpSkipFfnF32)
  if lw.moeRouterW.buf.devPtr != nil:
    runMoeFfn(engine, lw, hp.nLayer, hp, seqLen, xFp16Precomputed = mtpFfnX16Ready)
  else:
    runDenseFfn(engine, lw, hp.nLayer, seqLen)

  if wantLogits and (seqLen == 1 or isBatch):
    var emptyMat: GpuQuantMatrix
    let mtpHeadXnFp16 = canUseFp16HcXn(hp, emptyMat, mtp.hcHeadDown, emptyMat, mtp.hcHeadUp,
                                       seqLen, wantInject = false, engine.ws.scratch1.sizeBytes)
    gpuHcCombineGroupedRmsNorm(engine.ws.hcScratch.devPtr, engine.ws.hcState.devPtr,
                               engine.ws.scratch0.devPtr, engine.ws.hcInject.devPtr,
                               mtp.hcHeadNorm.devPtr, hc, hp.nEmb, seqLen, hp.rmsEps, stream,
                               outFp16 = mtpHeadXnFp16)
    let dVocab = if engine.weights.draftVocab > 0: engine.weights.draftVocab else: hp.nVocab
    let dBase = if engine.weights.draftBaseCount > 0: engine.weights.draftBaseCount else: dVocab
    let dTail = if engine.weights.draftTailStart > 0: engine.weights.draftTailStart else: dVocab
    let useDraftLogits = (not useDraftArgmax) and useDraftLogitsForMtp(engine, seqLen)
    let mtpHeadCanDirectF16 = (seqLen >= 4 and seqLen <= 32) and
                              (not useDraftArgmax) and (not useDraftLogits) and
                              canLinearQ6KPipeWLogitsFp16X(engine.weights.outputWeight, seqLen) and
                              hp.hcLowRank == 256 and mtp.hcHeadUp.qType == GgmlTypeQ4K and
                              engine.ws.xFp16.devPtr != nil and
                              engine.ws.xFp16.sizeBytes >= seqLen * hp.nEmb * sizeof(uint16)
    let mtpHeadX16Ready = runHcMix(engine, engine.ws.hcState.devPtr, mtp.hcHeadNorm, emptyMat,
                                   mtp.hcHeadDown, emptyMat, mtp.hcHeadUp,
                                   hp, seqLen, wantInject = false, xnPrecomputed = true,
                                   xnIsFp16 = mtpHeadXnFp16,
                                   xFp16Out = (if mtpHeadCanDirectF16: engine.ws.xFp16.devPtr else: nil),
                                   skipF32Out = mtpHeadCanDirectF16)
    if seqLen == 1:
      let marginPtr = cast[pointer](cast[uint](engine.ws.argmaxResult.devPtr) + uint(sizeof(cint)))
      if useDraftArgmax and engine.weights.draftOutputBuf.devPtr != nil:
        gpuDraftLmHeadArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                             engine.ws.act1.devPtr, engine.weights.draftOutputBuf.devPtr,
                             hp.nEmb, dVocab, engine.weights.draftOutputBits, stream,
                             marginOut = marginPtr, baseCount = dBase, tailStart = dTail)
      elif useDraftLogits:
        gpuDraftLmHeadLogitsAndArgmaxBatch(engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
                                           engine.ws.scratch0.devPtr, engine.ws.act1.devPtr,
                                           engine.weights.draftOutputBuf.devPtr,
                                           hp.nEmb, dVocab, 1, engine.weights.draftOutputBits,
                                           stream, marginOut = marginPtr)
      else:
        gpuLinear(engine.ws.act0.devPtr, engine.ws.act1.devPtr, engine.weights.outputWeight, 1, stream)
        gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                  marginOut = marginPtr, scratchBuf = engine.ws.argmaxPartBuf.devPtr)
    else:
      if useDraftArgmax and engine.weights.draftOutputBuf.devPtr != nil and
         engine.ws.act0.sizeBytes >= draftLmHeadBatchScratchBytes(dVocab, seqLen):
        let marginPtr = cast[pointer](cast[uint](engine.ws.argmaxResult.devPtr) + uint(seqLen * sizeof(cint)))
        gpuDraftLmHeadArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                                  engine.ws.act1.devPtr, engine.weights.draftOutputBuf.devPtr,
                                  hp.nEmb, dVocab, seqLen, engine.weights.draftOutputBits,
                                  stream, marginOut = marginPtr, baseCount = dBase, tailStart = dTail)
      elif useDraftLogits:
        gpuDraftLmHeadLogitsAndArgmaxBatch(engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
                                           engine.ws.scratch0.devPtr, engine.ws.act1.devPtr,
                                           engine.weights.draftOutputBuf.devPtr,
                                           hp.nEmb, dVocab, seqLen, engine.weights.draftOutputBits,
                                           stream)
      elif mtpHeadCanDirectF16 and mtpHeadX16Ready:
        gpuLinear(engine.ws.act0.devPtr, engine.ws.xFp16.devPtr, engine.weights.outputWeight,
                  seqLen, stream, xIsFp16 = true)
        gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, seqLen, stream,
                       scratchBuf = engine.ws.argmaxPartBuf.devPtr)
      else:
        gpuLinear(engine.ws.act0.devPtr, engine.ws.act1.devPtr, engine.weights.outputWeight, seqLen, stream)
        gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, seqLen, stream,
                       scratchBuf = engine.ws.argmaxPartBuf.devPtr)
  else:
    gpuHcCombine(engine.ws.hcState.devPtr, engine.ws.scratch0.devPtr,
                 engine.ws.hcInject.devPtr, hc, hp.nEmb, seqLen, stream)

proc runMtpForward(engine: var HippoEngine, hp: HParams, hInPtr: pointer,
                   tokens: openArray[int32], startPos: int, wantLogits: bool,
                   useDraftArgmax = true, slotIdx = 0) =
  ## Upload tokens and run Qwen4 MTP layer on (hInPtr, tokens) at startPos, leaving h_mtp in hcState.
  let seqLen = tokens.len
  hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, unsafeAddr tokens[0],
                   seqLen * sizeof(int32), HippoMemcpyHostToDevice, engine.ws.stream)
  runMtpForwardBody(engine, hp, hInPtr, seqLen, startPos, wantLogits = wantLogits,
                    useDevPos = false, useDraftArgmax = useDraftArgmax, slotIdx = slotIdx)

proc initMtpChunkSlot(engine: var HippoEngine, hp: HParams, slot: int,
                      tokens: openArray[int32], startPos: int) =
  ## Populate `slot`'s MTP KV cache over tokens[0..<seqLen] at startPos using shifted trunk hidden states.
  if not engine.weights.mtp.present or tokens.len == 0:
    return
  let seqLen = tokens.len
  let stream = engine.ws.stream
  let hcDim = hp.hcMult * hp.nEmb
  let rowBytes = hcDim * sizeof(float32)

  let oldScratchPtr = engine.ws.scratch0.devPtr
  initWorkspace(engine.ws, hp, seqLen, engine.maxContextLen, nSlots = engine.nSlots)
  if engine.ws.scratch0.devPtr != oldScratchPtr:
    invalidateDecodeGraph(engine)

  let pendingPtr = cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(slot * rowBytes))
  # Pair (0 or prev pending_h, tokens[0]) and (h_trunk[p-1], tokens[p]) for p = 1..<seqLen into mtpHIn.
  if startPos == 0:
    hippoMemsetAsync(engine.ws.mtpHIn.devPtr, 0, rowBytes, stream)
  else:
    hippoMemcpyAsync(engine.ws.mtpHIn.devPtr, pendingPtr, rowBytes,
                     HippoMemcpyDeviceToDevice, stream)
  if seqLen > 1:
    let dstShift = cast[pointer](cast[uint](engine.ws.mtpHIn.devPtr) + uint(rowBytes))
    hippoMemcpyAsync(dstShift, engine.ws.hcState.devPtr, (seqLen - 1) * rowBytes,
                     HippoMemcpyDeviceToDevice, stream)

  # Save last chunk token's trunk hidden state as pending_h for draft step 0 or next chunk.
  let lastHcPtr = cast[pointer](cast[uint](engine.ws.hcState.devPtr) + uint((seqLen - 1) * rowBytes))
  hippoMemcpyAsync(pendingPtr, lastHcPtr, rowBytes,
                   HippoMemcpyDeviceToDevice, stream)

  runMtpForward(engine, hp, engine.ws.mtpHIn.devPtr, tokens, startPos = startPos,
                wantLogits = false, slotIdx = slot)
  if slot < engine.slotMtpValidLen.len:
    engine.slotMtpValidLen[slot] = startPos + seqLen
  if slot == 0:
    engine.mtpValidLen = startPos + seqLen

proc initMtpChunk(engine: var HippoEngine, hp: HParams,
                  tokens: openArray[int32], startPos: int) =
  ## Populate slot 0's MTP KV cache over tokens[0..<seqLen] at startPos using shifted trunk hidden states.
  initMtpChunkSlot(engine, hp, 0, tokens, startPos)

proc initMtpAfterPrefill*(engine: var HippoEngine, hp: HParams,
                          promptTokens: openArray[int32],
                          vision: VisionPromptInput = VisionPromptInput()) =
  ## Populate MTP KV cache over any uninitialized prompt suffix and save pending_h.
  if not engine.weights.mtp.present or promptTokens.len == 0:
    return
  if engine.mtpValidLen >= promptTokens.len:
    return
  let startPos = engine.lastPrefillStartPos
  prepareChunkVisionState(engine, hp, vision, startPos, promptTokens.len - startPos, slot = 0)
  try:
    initMtpChunk(engine, hp, promptTokens.toOpenArray(startPos, promptTokens.len - 1), startPos)
  finally:
    clearChunkVisionState(engine)
  hippoStreamSynchronize(engine.ws.stream)

proc effectivePrefillChunkSize(engine: HippoEngine, hp: HParams): int =
  ## Return VRAM-aware prefill chunk size (up to 2560 on high-VRAM CUDA GPUs to avoid multi-pass MoE weight re-reads).
  result = PrefillChunkSize
  when HippoRuntime == "CUDA":
    if gpuSupportsWmma16():
      var freeB, totalB: csize_t
      if gpuMemGetInfo(freeB, totalB) and int64(freeB) >= HighVramPrefillMinFreeBytes:
        result = HighVramPrefillChunkSize
  discard engine; discard hp

proc ensurePrefillLoraScratch(engine: var HippoEngine, hp: HParams, cLen: int) =
  ## Ensure LoRA temporary scratch buffers cover a dynamic prefill chunk larger than PrefillChunkSize.
  if not engine.lora.active or cLen <= PrefillChunkSize:
    return
  let loraMaxPairs = max(cLen, 256) * max(hp.nExpertsUsed, 4)
  let neededTmpBytes = loraMaxPairs * max(engine.lora.maxRank, 64) * sizeof(float32)
  ensureGpuBuf(engine.ws.loraTmp, neededTmpBytes)
  var maxMoeGuOut = 0
  for l in 0 ..< engine.lora.layers.len:
    if engine.lora.layers[l].moeGu.rank > 0 and engine.lora.layers[l].moeGu.outDim > maxMoeGuOut:
      maxMoeGuOut = engine.lora.layers[l].moeGu.outDim
  if maxMoeGuOut > 0:
    ensureGpuBuf(engine.ws.scratch2, loraMaxPairs * maxMoeGuOut * sizeof(float32))

proc forwardPrefillRangeChunked(engine: var HippoEngine, hp: HParams,
                                tokens: openArray[int32], rangeStart, rangeEnd: int,
                                needMtp, computeFinalLogits: bool,
                                isCancelled: proc(): bool {.gcsafe.} = nil,
                                vision: VisionPromptInput = VisionPromptInput()): bool =
  ## Prefill tokens[rangeStart ..< rangeEnd] in balanced VRAM-aware chunks,
  ## skipping lm_head on non-final chunks and populating MTP incrementally on non-final chunks.
  ## Returns false if aborted early via isCancelled (leaving live cache consistent at chunk boundary).
  let maxChunk = effectivePrefillChunkSize(engine, hp)
  var pos = rangeStart
  while pos < rangeEnd:
    if isCancelled != nil and isCancelled():
      engine.lastPrefillCancelled = true
      return false
    let rem = rangeEnd - pos
    let nChunks = max(1, (rem + maxChunk - 1) div maxChunk)
    let cLen = (rem + nChunks - 1) div nChunks
    let cEnd = pos + cLen
    let isFinal = computeFinalLogits and (cEnd == rangeEnd)
    engine.lastPrefillStartPos = pos
    ensurePrefillLoraScratch(engine, hp, cLen)
    prepareChunkVisionState(engine, hp, vision, pos, cEnd - pos, slot = 0)
    try:
      forwardTokensGpu(engine, hp, tokens.toOpenArray(pos, cEnd - 1), pos,
                       skipLmHead = not isFinal)
      if needMtp and engine.weights.mtp.present and not isFinal:
        initMtpChunk(engine, hp, tokens.toOpenArray(pos, cEnd - 1), pos)
    finally:
      clearChunkVisionState(engine)
    pos = cEnd
  true

proc forwardPrefillLastLogits*(engine: var HippoEngine, hp: HParams,
                               tokens: openArray[int32],
                               needMtp = false,
                               checkpointSplits: openArray[int] = [],
                               isCancelled: proc(): bool {.gcsafe.} = nil,
                               vision: VisionPromptInput = VisionPromptInput()): Tensor =
  ## Run prefill on `tokens` (reusing live GPU prefix or host-RAM checkpoints when enabled)
  ## and return last-token logits [1, nVocab] on host.
  engine.lastPrefillCancelled = false
  if tokens.len == 0:
    raise newException(ValueError, "empty prompt tokens")
  if isCancelled != nil and isCancelled():
    engine.lastPrefillCancelled = true
    return newTensor(@[1, hp.nVocab])
  let maxReuse = tokens.len - 1
  let baseLoraKey = currentLoraKey(engine)
  let loraKey = if vision.visionKey.len > 0: baseLoraKey & "|v:" & vision.visionKey else: baseLoraKey
  let hasRecurrent = engine.ssm.convState.len > 0 or engine.ssm.recState.len > 0 or
                     engine.ssm.pleConvState.len > 0

  var startPos = 0
  if engine.prefixCacheEnabled and maxReuse > 0:
    var liveUsable = 0
    if engine.cachedLoraKey == loraKey and engine.cachedTokens.len > 0:
      let lcp = matchPrefixLen(engine.cachedTokens, tokens, maxReuse)
      if not hasRecurrent:
        liveUsable = if needMtp: min(lcp, engine.mtpValidLen) else: lcp
      elif lcp == engine.cachedTokens.len:
        if (not needMtp) or engine.mtpValidLen >= lcp:
          liveUsable = lcp

    var bestCkptIdx = -1
    var bestCkptLen = 0
    for i in 0 ..< engine.prefixCheckpoints.len:
      let ck = engine.prefixCheckpoints[i]
      if ck.loraKey != loraKey or ck.tokens.len > maxReuse or ck.tokens.len <= bestCkptLen:
        continue
      if needMtp and not ck.hasMtp:
        continue
      if matchPrefixLen(ck.tokens, tokens, ck.tokens.len) == ck.tokens.len:
        bestCkptLen = ck.tokens.len
        bestCkptIdx = i

    if liveUsable > 0 and liveUsable >= bestCkptLen:
      if not hasRecurrent and liveUsable < engine.cachedTokens.len:
        engine.kv.curLen = liveUsable
        engine.cachedTokens.setLen(liveUsable)
        engine.mtpValidLen = min(engine.mtpValidLen, liveUsable)
        if engine.kv.slotCurLen.len > 0:
          engine.kv.slotCurLen[0] = liveUsable
          engine.slotCachedTokens[0].setLen(liveUsable)
          engine.slotMtpValidLen[0] = min(engine.slotMtpValidLen[0], liveUsable)
      inc engine.prefixLiveHits
      startPos = liveUsable
    elif bestCkptIdx >= 0:
      # Protect the matched checkpoint from LRU eviction before snapshotting live state.
      inc engine.prefixTick
      let protectedTick = engine.prefixTick + 100
      engine.prefixCheckpoints[bestCkptIdx].lastUsedTick = protectedTick
      let liveMin = min(engine.cachedTokens.len, bestCkptLen)
      let liveDiverged = engine.cachedLoraKey != engine.prefixCheckpoints[bestCkptIdx].loraKey or
                         matchPrefixLen(engine.cachedTokens, engine.prefixCheckpoints[bestCkptIdx].tokens, liveMin) < liveMin
      # Only snapshot live slot state when it belongs to a different conversation; do not pollute
      # the LRU cache with the discarded post-decode <think> tail of the same conversation.
      if liveDiverged and engine.cachedTokens.len >= MinCheckpointTokens:
        savePrefixCheckpoint(engine, hp, slot = 0, protectedTick = protectedTick, isSessionTip = true)
      var resolvedIdx = -1
      for i in 0 ..< engine.prefixCheckpoints.len:
        if engine.prefixCheckpoints[i].lastUsedTick == protectedTick:
          resolvedIdx = i
          break
      if resolvedIdx >= 0:
        restorePrefixCheckpoint(engine, hp, resolvedIdx)
        startPos = engine.kv.curLen
      else:
        engine.resetCaches()
        engine.cachedLoraKey = loraKey
        startPos = 0
    else:
      if engine.cachedTokens.len >= MinCheckpointTokens:
        savePrefixCheckpoint(engine, hp, slot = 0, isSessionTip = true)
      engine.resetCaches()
      engine.cachedLoraKey = loraKey
      startPos = 0
  else:
    engine.resetCaches()
    engine.cachedLoraKey = loraKey
    startPos = 0

  engine.lastPrefixReused = startPos
  if engine.slotSeenKnownCount.len > 0:
    engine.slotSeenKnownCount[0] = -1
    engine.slotSeenTrackerPtr[0] = nil

  # Auto-checkpoint requested boundaries (system+tools end as shared splits; final user turn as session tip).
  if engine.prefixCacheEnabled and engine.prefixCacheMaxBytes > 0'i64:
    for splitIdx, splitPos in checkpointSplits:
      if splitPos > startPos and splitPos <= maxReuse and
         splitPos >= MinCheckpointTokens and
         (startPos == 0 or splitPos - startPos >= MinCheckpointStepTokens):
        if not forwardPrefillRangeChunked(engine, hp, tokens, startPos, splitPos,
                                          needMtp = needMtp, computeFinalLogits = false,
                                          isCancelled = isCancelled, vision = vision):
          hippoStreamSynchronize(engine.ws.stream)
          return newTensor(@[1, hp.nVocab])
        let isTip = checkpointSplits.len >= 2 and splitIdx == checkpointSplits.len - 1
        savePrefixCheckpoint(engine, hp, slot = 0, isSessionTip = isTip)
        startPos = splitPos

  engine.lastPrefillStartPos = startPos
  let profStarted = stageProfBeginStep(pbPrefill, tokens.len - startPos)
  defer: stageProfEndStep(engine.ws.stream, profStarted)
  if not forwardPrefillRangeChunked(engine, hp, tokens, startPos, tokens.len,
                                    needMtp = needMtp, computeFinalLogits = true,
                                    isCancelled = isCancelled, vision = vision):
    hippoStreamSynchronize(engine.ws.stream)
    return newTensor(@[1, hp.nVocab])
  if engine.slotRopePosOffset.len > 0:
    engine.slotRopePosOffset[0] = vision.ropePosOffset
  if vision.visionKey.len > 0 and engine.slotCachedLoraKey.len > 0:
    engine.slotCachedLoraKey[0] = loraKey
    engine.cachedLoraKey = loraKey
  hippoStreamSynchronize(engine.ws.stream)
  result = newTensor(@[1, hp.nVocab])
  hippoMemcpy(addr result.data[0], engine.ws.act0.devPtr,
              hp.nVocab * sizeof(float32), HippoMemcpyDeviceToHost)
  if needMtp and engine.weights.mtp.present and engine.mtpValidLen < tokens.len:
    let mtpStart = engine.lastPrefillStartPos
    prepareChunkVisionState(engine, hp, vision, mtpStart, tokens.len - mtpStart, slot = 0)
    try:
      initMtpChunk(engine, hp, tokens.toOpenArray(mtpStart, tokens.len - 1), mtpStart)
    finally:
      clearChunkVisionState(engine)
    hippoStreamSynchronize(engine.ws.stream)

when UseGpuGraph:
  proc ensureMtpVerifyGraph(engine: var HippoEngine, hp: HParams, verifyLen: int, useSparse: bool) =
    ## Capture HIP verify graph for (recParity, verifyLen, useSparse) and its ping-pong dual parity.
    if verifyLen < 1 or verifyLen > MaxMtpVerifyGraphLen:
      return
    let stream = engine.ws.stream
    let p0 = if engine.ssm.recSlotParity.len > 0: int(engine.ssm.recSlotParity[0]) else: 0
    template capOne(p: int) =
      if not useSparse:
        if not engine.mtpVerifyGraphReady[p][verifyLen]:
          hippoStreamSynchronize(stream)
          hippoStreamBeginCapture(stream)
          forwardGpuBody(engine, hp, verifyLen, 0, useDevPos = true,
                         allTokenLogits = true, saveSsmSnap = true, useSparse = false)
          gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                         hp.nVocab, verifyLen, stream,
                         scratchBuf = engine.ws.argmaxPartBuf.devPtr)
          let vGraph = hippoStreamEndCapture(stream)
          engine.mtpVerifyGraphExec[p][verifyLen] = hippoGraphInstantiate(vGraph)
          hippoGraphDestroy(vGraph)
          engine.mtpVerifyGraphReady[p][verifyLen] = true
      else:
        if not engine.sparseMtpVerifyGraphReady[p][verifyLen]:
          hippoStreamSynchronize(stream)
          hippoStreamBeginCapture(stream)
          forwardGpuBody(engine, hp, verifyLen, 0, useDevPos = true,
                         allTokenLogits = true, saveSsmSnap = true, useSparse = true)
          gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                         hp.nVocab, verifyLen, stream,
                         scratchBuf = engine.ws.argmaxPartBuf.devPtr)
          let vGraph = hippoStreamEndCapture(stream)
          engine.sparseMtpVerifyGraphExec[p][verifyLen] = hippoGraphInstantiate(vGraph)
          hippoGraphDestroy(vGraph)
          engine.sparseMtpVerifyGraphReady[p][verifyLen] = true
    capOne(p0)
    if useDeltaNetSnap0Replay(hp) and engine.ssm.recState.len > 0 and
       engine.ssm.recSnap.len == engine.ssm.recState.len and
       engine.ssm.recSlotParity.len > 0:
      let p1 = 1 - p0
      let needDual = if not useSparse: not engine.mtpVerifyGraphReady[p1][verifyLen]
                     else: not engine.sparseMtpVerifyGraphReady[p1][verifyLen]
      if needDual:
        engine.ssm.recSlotParity[0] = int8(p1)
        capOne(p1)
        engine.ssm.recSlotParity[0] = int8(p0)

proc mtpEarlyStopMinProb(): float32 =
  ## Return the minimum cumulative 2-class draft survival probability required to keep drafting in MTP.
  let envVal = getEnv("HIPPO_LEAP_MTP_MIN_PROB", "").strip()
  if envVal.len == 0:
    return MtpEarlyStopDefaultMinProb
  let parsed = parseFloat(envVal)
  if parsed <= 0.0:
    return 0.0'f32
  if parsed >= 1.0:
    return 0.9999'f32
  float32(parsed)

proc stochMtpEarlyStopMinProb(): float32 =
  ## Return the minimum cumulative sampled draft probability required to keep drafting in stochastic B=1 MTP.
  let envVal = getEnv("HIPPO_LEAP_STOCH_MTP_MIN_PROB", "").strip()
  if envVal.len == 0:
    let baseEnv = getEnv("HIPPO_LEAP_MTP_MIN_PROB", "").strip()
    if baseEnv == "0" or baseEnv == "0.0":
      return 0.0'f32
    return StochMtpEarlyStopDefaultMinProb
  let parsed = parseFloat(envVal)
  if parsed <= 0.0:
    return 0.0'f32
  if parsed >= 1.0:
    return 0.9999'f32
  float32(parsed)

proc forwardMtpStepTimed*(engine: var HippoEngine, hp: HParams,
                          lastToken: int32, nDrafts, maxEmit: int,
                          stopTokenIds: openArray[int32],
                          emittedOut: var seq[int32],
                          acceptedOut, draftedOut: var int,
                          gpuMs: var float32, slot = 0) =
  ## Draft up to nDrafts tokens via Qwen4 MTP on `slot`, verify in parallel on the main trunk,
  ## roll back rejected recurrent/KV state, and emit 1..(nDrafts+1) lossless greedy tokens.
  flushPendingDeltaNetReplay(engine, hp, slot = slot)
  emittedOut.setLen(0)
  acceptedOut = 0
  draftedOut = 0
  let startPos = if slot < engine.kv.slotCurLen.len: engine.kv.slotCurLen[slot] else: engine.kv.curLen
  let maxCtxDrafts = engine.maxContextLen - startPos - 1
  var kDraft = min(nDrafts, min(maxCtxDrafts, maxEmit - 1))
  if kDraft <= 0 or not engine.weights.mtp.present:
    if slot == 0:
      let nextTok = forwardDecodeTokenTimed(engine, hp, lastToken, gpuMs)
      if engine.kv.slotCurLen.len > 0:
        engine.kv.slotCurLen[0] = engine.kv.curLen
        engine.slotCachedTokens[0].add(lastToken)
        if hp.arch == "qwen4exp":
          engine.slotPrevTokens[0].add(lastToken)
      emittedOut.add(nextTok)
      return
    let stream = engine.ws.stream
    var tokVal = lastToken
    hippoEventRecord(engine.ws.benchStartEvt, stream)
    hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr tokVal, sizeof(int32),
                     HippoMemcpyHostToDevice, stream)
    if hp.arch == "qwen4exp":
      pleLookupAndUpload(engine, hp, [tokVal], startPos, slotIdx = slot)
    forwardGpuBody(engine, hp, 1, startPos, useDevPos = false, slotIdx = slot)
    gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
              scratchBuf = engine.ws.argmaxPartBuf.devPtr)
    hippoEventRecord(engine.ws.benchEndEvt, stream)
    var nextTok: cint
    hippoMemcpyAsync(addr nextTok, engine.ws.argmaxResult.devPtr,
                     sizeof(cint), HippoMemcpyDeviceToHost, stream)
    hippoStreamSynchronize(stream)
    gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
    engine.kv.slotCurLen[slot] = startPos + 1
    engine.slotCachedTokens[slot].add(lastToken)
    if hp.arch == "qwen4exp":
      engine.slotPrevTokens[slot].add(lastToken)
    emittedOut.add(int32(nextTok))
    return

  let verifyMax = kDraft + 1
  let oldScratchPtr = engine.ws.scratch0.devPtr
  initWorkspace(engine.ws, hp, verifyMax, engine.maxContextLen, nSlots = engine.nSlots)
  if engine.ws.scratch0.devPtr != oldScratchPtr:
    invalidateDecodeGraph(engine)
  ensureMtpSnapshots(engine, hp, kDraft)
  ensureDraftLmHead(engine, hp)

  let stream = engine.ws.stream
  let hcDim = hp.hcMult * hp.nEmb
  let rowBytes = hcDim * sizeof(float32)
  let pendingPtr = cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(slot * rowBytes))
  let minProb = mtpEarlyStopMinProb()
  let useEarlyStop = minProb > 0.0'f32 and kDraft >= 2

  when UseGpuGraph:
    let gModeStart = qsaGraphMode(hp, startPos + 1)
    let gModeEnd = qsaGraphMode(hp, startPos + verifyMax)
    let ropeZero = slot >= engine.slotRopePosOffset.len or engine.slotRopePosOffset[slot] == 0
    let mtpGraphMode = if slot == 0 and ropeZero and gModeStart >= 0 and gModeStart == gModeEnd: gModeStart else: -1
    if mtpGraphMode >= 0:
      let useSparse = mtpGraphMode == 1
      if not useSparse:
        if (not useEarlyStop) and kDraft == nDrafts and kDraft <= 16:
          if not engine.mtpDraftChainGraphReady or engine.mtpDraftChainGraphLen != kDraft:
            if engine.mtpDraftChainGraphReady:
              hippoGraphExecDestroy(engine.mtpDraftChainGraphExec)
              engine.mtpDraftChainGraphReady = false
            hippoStreamSynchronize(stream)
            hippoStreamBeginCapture(stream)
            hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.mtpPendingH.devPtr, rowBytes,
                             HippoMemcpyDeviceToDevice, stream)
            for d in 0 ..< kDraft:
              runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, 1, 0,
                                wantLogits = true, useDevPos = true, useSparse = false)
              if d + 1 < kDraft:
                hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                                 HippoMemcpyDeviceToDevice, stream)
              gpuMtpAdvanceDraft(engine.ws.tokenIdBuf.devPtr, engine.ws.posBuf.devPtr,
                                 engine.ws.argmaxResult.devPtr, engine.ws.mtpDraftToks.devPtr,
                                 d, stream)
            let dcGraph = hippoStreamEndCapture(stream)
            engine.mtpDraftChainGraphExec = hippoGraphInstantiate(dcGraph)
            hippoGraphDestroy(dcGraph)
            engine.mtpDraftChainGraphReady = true
            engine.mtpDraftChainGraphLen = kDraft
        elif not engine.mtpDraftGraphReady or not engine.mtpDraftGraphGreedy:
          if engine.mtpDraftGraphReady:
            hippoGraphExecDestroy(engine.mtpDraftGraphExec)
            engine.mtpDraftGraphReady = false
          hippoStreamSynchronize(stream)
          hippoStreamBeginCapture(stream)
          runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, 1, 0,
                            wantLogits = true, useDevPos = true, useSparse = false,
                            useDraftArgmax = true)
          hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                           HippoMemcpyDeviceToDevice, stream)
          let dGraph = hippoStreamEndCapture(stream)
          engine.mtpDraftGraphExec = hippoGraphInstantiate(dGraph)
          hippoGraphDestroy(dGraph)
          engine.mtpDraftGraphReady = true
          engine.mtpDraftGraphGreedy = true
        if useEarlyStop:
          for vLen in 2 .. verifyMax:
            ensureMtpVerifyGraph(engine, hp, vLen, useSparse = false)
        else:
          ensureMtpVerifyGraph(engine, hp, verifyMax, useSparse = false)
      else:
        let bucketPos = ensureSparseQsaGraphBucket(engine, startPos + verifyMax)
        engine.curQsaMaxPos = bucketPos
        try:
          if (not useEarlyStop) and kDraft == nDrafts and kDraft <= 16:
            if not engine.sparseMtpDraftChainGraphReady or engine.sparseMtpDraftChainGraphLen != kDraft:
              if engine.sparseMtpDraftChainGraphReady:
                hippoGraphExecDestroy(engine.sparseMtpDraftChainGraphExec)
                engine.sparseMtpDraftChainGraphReady = false
              hippoStreamSynchronize(stream)
              hippoStreamBeginCapture(stream)
              hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.mtpPendingH.devPtr, rowBytes,
                               HippoMemcpyDeviceToDevice, stream)
              for d in 0 ..< kDraft:
                runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, 1, 0,
                                  wantLogits = true, useDevPos = true, useSparse = true)
                if d + 1 < kDraft:
                  hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                                   HippoMemcpyDeviceToDevice, stream)
                gpuMtpAdvanceDraft(engine.ws.tokenIdBuf.devPtr, engine.ws.posBuf.devPtr,
                                   engine.ws.argmaxResult.devPtr, engine.ws.mtpDraftToks.devPtr,
                                   d, stream)
              let dcGraph = hippoStreamEndCapture(stream)
              engine.sparseMtpDraftChainGraphExec = hippoGraphInstantiate(dcGraph)
              hippoGraphDestroy(dcGraph)
              engine.sparseMtpDraftChainGraphReady = true
              engine.sparseMtpDraftChainGraphLen = kDraft
          elif not engine.sparseMtpDraftGraphReady or not engine.sparseMtpDraftGraphGreedy:
            if engine.sparseMtpDraftGraphReady:
              hippoGraphExecDestroy(engine.sparseMtpDraftGraphExec)
              engine.sparseMtpDraftGraphReady = false
            hippoStreamSynchronize(stream)
            hippoStreamBeginCapture(stream)
            runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, 1, 0,
                              wantLogits = true, useDevPos = true, useSparse = true,
                              useDraftArgmax = true)
            hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                             HippoMemcpyDeviceToDevice, stream)
            let dGraph = hippoStreamEndCapture(stream)
            engine.sparseMtpDraftGraphExec = hippoGraphInstantiate(dGraph)
            hippoGraphDestroy(dGraph)
            engine.sparseMtpDraftGraphReady = true
            engine.sparseMtpDraftGraphGreedy = true
          if useEarlyStop:
            for vLen in 2 .. verifyMax:
              ensureMtpVerifyGraph(engine, hp, vLen, useSparse = true)
          else:
            ensureMtpVerifyGraph(engine, hp, verifyMax, useSparse = true)
        finally:
          engine.curQsaMaxPos = 0

  hippoEventRecord(engine.ws.benchStartEvt, stream)
  let profStarted = stageProfBeginStep(pbDecode, 1)
  defer: stageProfEndStep(stream, profStarted)
  when defined(profileMtp):
    let evDraftEnd = hippoEventCreate()
    let evVerifyEnd = hippoEventCreate()
    let evRollbackEnd = hippoEventCreate()

  # Phase A: Draft up to kDraft candidate tokens using the 1-layer MTP head.
  var drafts = newSeq[int32](kDraft)
  var actualDrafts = 0
  var curTok = lastToken
  var cumProb = 1.0'f32
  when UseGpuGraph:
    let useDenseChain = (not useEarlyStop) and mtpGraphMode == 0 and engine.mtpDraftChainGraphReady and
                        engine.mtpDraftChainGraphLen == kDraft
    let useSparseChain = (not useEarlyStop) and mtpGraphMode == 1 and engine.sparseMtpDraftChainGraphReady and
                         engine.sparseMtpDraftChainGraphLen == kDraft
    let draftGraphReady = (mtpGraphMode == 0 and engine.mtpDraftGraphReady and engine.mtpDraftGraphGreedy) or
                          (mtpGraphMode == 1 and engine.sparseMtpDraftGraphReady and engine.sparseMtpDraftGraphGreedy)
    if useDenseChain or useSparseChain:
      var dPos = cint(startPos)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr curTok, sizeof(int32),
                       HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr dPos, sizeof(cint),
                       HippoMemcpyHostToDevice, stream)
      withStageOpaque(psMtpDraft, stream):
        if useDenseChain:
          hippoGraphLaunch(engine.mtpDraftChainGraphExec, stream)
        else:
          hippoGraphLaunch(engine.sparseMtpDraftChainGraphExec, stream)
      hippoMemcpyAsync(addr drafts[0], engine.ws.mtpDraftToks.devPtr,
                       kDraft * sizeof(int32), HippoMemcpyDeviceToHost, stream)
      hippoStreamSynchronize(stream)
      actualDrafts = kDraft
      for d in 0 ..< kDraft:
        if drafts[d] in stopTokenIds:
          actualDrafts = d + 1
          break
    elif draftGraphReady:
      hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.mtpPendingH.devPtr, rowBytes,
                       HippoMemcpyDeviceToDevice, stream)
      for d in 0 ..< kDraft:
        var dPos = cint(startPos + d)
        hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr curTok, sizeof(int32),
                         HippoMemcpyHostToDevice, stream)
        hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr dPos, sizeof(cint),
                         HippoMemcpyHostToDevice, stream)
        withStageOpaque(psMtpDraft, stream):
          if mtpGraphMode == 0:
            hippoGraphLaunch(engine.mtpDraftGraphExec, stream)
          else:
            hippoGraphLaunch(engine.sparseMtpDraftGraphExec, stream)
        var dPair: array[2, uint32]
        hippoMemcpyAsync(addr dPair[0], engine.ws.argmaxResult.devPtr,
                         sizeof(dPair), HippoMemcpyDeviceToHost, stream)
        hippoStreamSynchronize(stream)
        curTok = cast[int32](dPair[0])
        drafts[d] = curTok
        actualDrafts = d + 1
        if curTok in stopTokenIds:
          break
        if useEarlyStop and d + 1 < kDraft:
          let margin = cast[float32](dPair[1])
          cumProb = cumProb / (1.0'f32 + exp(-margin))
          if cumProb < minProb:
            break
    else:
      for d in 0 ..< kDraft:
        let hSrc = if d == 0: pendingPtr else: engine.ws.mtpDraftH.devPtr
        runMtpForward(engine, hp, hSrc, [curTok], startPos + d, wantLogits = true, slotIdx = slot)
        if d + 1 < kDraft:
          hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                           HippoMemcpyDeviceToDevice, stream)
        var dPair: array[2, uint32]
        hippoMemcpyAsync(addr dPair[0], engine.ws.argmaxResult.devPtr,
                         sizeof(dPair), HippoMemcpyDeviceToHost, stream)
        hippoStreamSynchronize(stream)
        curTok = cast[int32](dPair[0])
        drafts[d] = curTok
        actualDrafts = d + 1
        if curTok in stopTokenIds:
          break
        if useEarlyStop and d + 1 < kDraft:
          let margin = cast[float32](dPair[1])
          cumProb = cumProb / (1.0'f32 + exp(-margin))
          if cumProb < minProb:
            break
  else:
    for d in 0 ..< kDraft:
      let hSrc = if d == 0: pendingPtr else: engine.ws.mtpDraftH.devPtr
      runMtpForward(engine, hp, hSrc, [curTok], startPos + d, wantLogits = true, slotIdx = slot)
      if d + 1 < kDraft:
        hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                         HippoMemcpyDeviceToDevice, stream)
      var dPair: array[2, uint32]
      hippoMemcpyAsync(addr dPair[0], engine.ws.argmaxResult.devPtr,
                       sizeof(dPair), HippoMemcpyDeviceToHost, stream)
      hippoStreamSynchronize(stream)
      curTok = cast[int32](dPair[0])
      drafts[d] = curTok
      actualDrafts = d + 1
      if curTok in stopTokenIds:
        break
      if useEarlyStop and d + 1 < kDraft:
        let margin = cast[float32](dPair[1])
        cumProb = cumProb / (1.0'f32 + exp(-margin))
        if cumProb < minProb:
          break
  kDraft = actualDrafts
  draftedOut = kDraft
  when defined(profileMtp):
    hippoEventRecord(evDraftEnd, stream)

  # Phase B: Verify [lastToken, drafts[0..kDraft-1]] in parallel through the 40-layer trunk.
  let verifyLen = kDraft + 1
  var verifyToks = newSeq[int32](verifyLen)
  verifyToks[0] = lastToken
  for d in 0 ..< kDraft:
    verifyToks[d + 1] = drafts[d]

  hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr verifyToks[0],
                   verifyLen * sizeof(int32), HippoMemcpyHostToDevice, stream)
  if hp.arch == "qwen4exp":
    withStage(psPle, stream):
      pleLookupAndUpload(engine, hp, verifyToks, startPos, slotIdx = slot)

  var usedVerifyGraph = false
  when UseGpuGraph:
    if (not stageProfActive()) and mtpGraphMode >= 0 and verifyLen >= 1 and verifyLen <= MaxMtpVerifyGraphLen:
      let p = if engine.ssm.recSlotParity.len > 0: int(engine.ssm.recSlotParity[0]) else: 0
      if mtpGraphMode == 0 and engine.mtpVerifyGraphReady[p][verifyLen]:
        var vPos = cint(startPos)
        hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr vPos, sizeof(cint),
                         HippoMemcpyHostToDevice, stream)
        hippoGraphLaunch(engine.mtpVerifyGraphExec[p][verifyLen], stream)
        usedVerifyGraph = true
      elif mtpGraphMode == 1 and engine.sparseMtpVerifyGraphReady[p][verifyLen]:
        var vPos = cint(startPos)
        hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr vPos, sizeof(cint),
                         HippoMemcpyHostToDevice, stream)
        hippoGraphLaunch(engine.sparseMtpVerifyGraphExec[p][verifyLen], stream)
        usedVerifyGraph = true
  if not usedVerifyGraph:
    forwardGpuBody(engine, hp, verifyLen, startPos, useDevPos = false,
                   allTokenLogits = true, saveSsmSnap = true, slotIdx = slot,
                   greedyArgmaxOut = engine.ws.argmaxResult.devPtr)
  when defined(profileMtp):
    hippoEventRecord(evVerifyEnd, stream)
  var targetPreds = newSeq[cint](verifyLen)
  hippoMemcpyAsync(addr targetPreds[0], engine.ws.argmaxResult.devPtr,
                   verifyLen * sizeof(cint), HippoMemcpyDeviceToHost, stream)
  hippoStreamSynchronize(stream)

  # Phase C: Lossless greedy acceptance check and exact state commit/rollback.
  var nAcc = 0
  while nAcc < kDraft and int32(targetPreds[nAcc]) == drafts[nAcc]:
    inc nAcc
  acceptedOut = nAcc

  for j in 0 ..< nAcc:
    emittedOut.add(drafts[j])
  emittedOut.add(int32(targetPreds[nAcc]))

  let newLen = startPos + nAcc + 1
  if slot < engine.kv.slotCurLen.len:
    engine.kv.slotCurLen[slot] = newLen
    for j in 0 .. nAcc:
      engine.slotCachedTokens[slot].add(verifyToks[j])
      if hp.arch == "qwen4exp":
        engine.slotPrevTokens[slot].add(verifyToks[j])
  if slot == 0:
    if hp.arch == "qwen4exp":
      for j in 0 .. nAcc:
        engine.prevTokens.add(verifyToks[j])
    for j in 0 .. nAcc:
      engine.cachedTokens.add(verifyToks[j])
    engine.kv.curLen = newLen
  if nAcc < kDraft:
    rollbackSsmState(engine, hp, nAcc, slot = slot)
  else:
    commitSsmState(engine, hp, slot = slot)
  when defined(profileMtp):
    hippoEventRecord(evRollbackEnd, stream)

  # Phase D: Save true trunk hidden state at accepted tip and refresh MTP KV for accepted drafts.
  let accHcPtr = cast[pointer](cast[uint](engine.ws.hcState.devPtr) + uint(nAcc * rowBytes))
  hippoMemcpyAsync(pendingPtr, accHcPtr, rowBytes,
                   HippoMemcpyDeviceToDevice, stream)
  if nAcc > 0:
    hippoMemcpyAsync(engine.ws.mtpHIn.devPtr, engine.ws.hcState.devPtr, nAcc * rowBytes,
                     HippoMemcpyDeviceToDevice, stream)
    runMtpForward(engine, hp, engine.ws.mtpHIn.devPtr, drafts[0 ..< nAcc],
                  startPos = startPos + 1, wantLogits = false, slotIdx = slot)
  if slot < engine.slotMtpValidLen.len:
    engine.slotMtpValidLen[slot] = newLen
  if slot == 0:
    engine.mtpValidLen = newLen

  hippoEventRecord(engine.ws.benchEndEvt, stream)
  hippoStreamSynchronize(stream)
  gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
  when defined(profileMtp):
    let dMs = hippoEventElapsedTime(engine.ws.benchStartEvt, evDraftEnd)
    let vMs = hippoEventElapsedTime(evDraftEnd, evVerifyEnd)
    let rMs = hippoEventElapsedTime(evVerifyEnd, evRollbackEnd)
    let cMs = hippoEventElapsedTime(evRollbackEnd, engine.ws.benchEndEvt)
    echo &"[MTP step pos={startPos} k={kDraft} acc={nAcc}] total={gpuMs:.1f}ms (draft={dMs:.1f} verify={vMs:.1f} rollback={rMs:.1f} catchup={cMs:.1f})"
    hippoEventDestroy(evDraftEnd)
    hippoEventDestroy(evVerifyEnd)
    hippoEventDestroy(evRollbackEnd)

const
  CandHostOffWantMin = 0
  CandHostOffExtraDelta = GpuCandMaxBatch * sizeof(int32)
  CandHostOffMaxDelta = CandHostOffExtraDelta + GpuCandMaxBatch * sizeof(float32)
  CandHostOffInvTemp = CandHostOffMaxDelta + GpuCandMaxBatch * sizeof(float32)
  CandHostOffCounts = CandHostOffInvTemp + GpuCandMaxBatch * sizeof(float32)
  CandHostOffChosenDelta = CandHostOffCounts + GpuCandMaxBatch * sizeof(int32)
  CandHostOffTotalZ = CandHostOffChosenDelta + GpuCandMaxBatch * sizeof(float32)
  CandHostOffIds = ((CandHostOffTotalZ + GpuCandMaxBatch * sizeof(float32) + 255) div 256) * 256
  CandHostOffVals = CandHostOffIds + GpuCandMaxBatch * GpuCandMaxOut * sizeof(int32)
  CandHostTotalBytes = CandHostOffVals + GpuCandMaxBatch * GpuCandMaxOut * sizeof(float32)

type
  AdaptiveCandBatch* = object
    totalRows*: int
    canGpu*: bool
    counts*: ptr UncheckedArray[int32]
    chosenDeltas*: ptr UncheckedArray[float32]
    totalZ*: ptr UncheckedArray[float32]
    maxDeltas*: ptr UncheckedArray[float32]
    invTemps*: ptr UncheckedArray[float32]
    ids*: ptr UncheckedArray[int32]
    vals*: ptr UncheckedArray[float32]

proc prepareAdaptiveCandidatesParams*(engine: var HippoEngine,
                                      totalRows: int,
                                      rowNeedDist: openArray[bool],
                                      rowSamplings: openArray[SamplingParams],
                                      forceUploadMaxD = false): AdaptiveCandBatch =
  ## Populate pinned host sampling descriptors and upload them once to GPU before launching (graphed or eager) compaction.
  let stream = engine.ws.stream
  result.totalRows = totalRows
  if totalRows <= 0 or totalRows > GpuCandMaxBatch:
    result.canGpu = false
    return
  if engine.ws.candHostPinned.hostPtr == nil or engine.ws.candHostPinned.sizeBytes < CandHostTotalBytes:
    engine.ws.candHostPinned = allocPinnedHostBuf(CandHostTotalBytes, mapped = false)
  let baseAddr = cast[uint](engine.ws.candHostPinned.hostPtr)
  let wantMins = cast[ptr UncheckedArray[int32]](baseAddr + uint(CandHostOffWantMin))
  let extraDeltas = cast[ptr UncheckedArray[float32]](baseAddr + uint(CandHostOffExtraDelta))
  let maxDeltas = cast[ptr UncheckedArray[float32]](baseAddr + uint(CandHostOffMaxDelta))
  let invTemps = cast[ptr UncheckedArray[float32]](baseAddr + uint(CandHostOffInvTemp))
  result.counts = cast[ptr UncheckedArray[int32]](baseAddr + uint(CandHostOffCounts))
  result.chosenDeltas = cast[ptr UncheckedArray[float32]](baseAddr + uint(CandHostOffChosenDelta))
  result.totalZ = cast[ptr UncheckedArray[float32]](baseAddr + uint(CandHostOffTotalZ))
  result.maxDeltas = maxDeltas
  result.invTemps = invTemps
  result.ids = cast[ptr UncheckedArray[int32]](baseAddr + uint(CandHostOffIds))
  result.vals = cast[ptr UncheckedArray[float32]](baseAddr + uint(CandHostOffVals))

  var anyGpu = false
  for r in 0 ..< totalRows:
    wantMins[r] = 0'i32
    extraDeltas[r] = 0.0'f32
    maxDeltas[r] = -1.0'f32
    invTemps[r] = 0.0'f32
    if not rowNeedDist[r]:
      continue
    let sp = rowSamplings[r]
    if sp.temperature > 0.0'f32 and sp.repeatPenalty == 1.0'f32 and
       sp.presencePenalty >= 0.0'f32 and sp.frequencyPenalty >= 0.0'f32 and
       sp.dryMultiplier >= 0.0'f32:
      anyGpu = true
      let baseCutoff = computeLogitDeltaCutoff(sp)
      let presPen = sp.presencePenalty
      let freqPad = if sp.frequencyPenalty > 0.0'f32: min(sp.frequencyPenalty * 8.0'f32, 6.0'f32) else: 0.0'f32
      let dryPad = if sp.dryMultiplier > 0.0'f32: min(sp.dryMultiplier * 4.0'f32, 6.0'f32) else: 0.0'f32
      let extraPad = presPen + freqPad + dryPad
      let hasVarPen = sp.frequencyPenalty > 0.0'f32 or sp.dryMultiplier > 0.0'f32
      wantMins[r] = if sp.topK > 0: int32(sp.topK + (if hasVarPen: 8 else: 0)) else: 0'i32
      extraDeltas[r] = extraPad
      maxDeltas[r] = baseCutoff + extraPad
      invTemps[r] = if sp.topK <= 0 and presPen == 0.0'f32 and (not hasVarPen) and
                       sp.topP > 0.0'f32 and sp.topP < 1.0'f32:
                      1.0'f32 / sp.temperature
                    else:
                      0.0'f32

  result.canGpu = anyGpu
  if result.canGpu:
    hippoMemcpyAsync(engine.ws.candWantMin.devPtr, wantMins,
                     totalRows * sizeof(int32), HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(engine.ws.candExtraDelta.devPtr, extraDeltas,
                     totalRows * sizeof(float32), HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(engine.ws.candMaxDelta.devPtr, maxDeltas,
                     totalRows * sizeof(float32), HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(engine.ws.candInvTemp.devPtr, invTemps,
                     totalRows * sizeof(float32), HippoMemcpyHostToDevice, stream)
  elif forceUploadMaxD:
    hippoMemcpyAsync(engine.ws.candMaxDelta.devPtr, maxDeltas,
                     totalRows * sizeof(float32), HippoMemcpyHostToDevice, stream)

proc finishAdaptiveCandidatesD2H*(engine: HippoEngine, batch: AdaptiveCandBatch) =
  ## Copy compacted GPU candidates into pinned host staging and synchronize the stream.
  let stream = engine.ws.stream
  if batch.canGpu:
    let totalRows = batch.totalRows
    hippoMemcpyAsync(batch.counts, engine.ws.candCounts.devPtr,
                     totalRows * sizeof(int32), HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(batch.chosenDeltas, engine.ws.candChosenDelta.devPtr,
                     totalRows * sizeof(float32), HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(batch.totalZ, engine.ws.candTotalZ.devPtr,
                     totalRows * sizeof(float32), HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(batch.ids, engine.ws.candIds.devPtr,
                     totalRows * GpuCandMaxOut * sizeof(int32), HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(batch.vals, engine.ws.candVals.devPtr,
                     totalRows * GpuCandMaxOut * sizeof(float32), HippoMemcpyDeviceToHost, stream)
  hippoStreamSynchronize(stream)

proc extractAdaptiveCandidatesRaw*(engine: var HippoEngine, hp: HParams,
                                   totalRows: int,
                                   rowNeedDist: openArray[bool],
                                   rowSamplings: openArray[SamplingParams]): AdaptiveCandBatch =
  ## Run single-shot adaptive per-row GPU logit histogram + candidate compaction into pinned zero-alloc host staging.
  result = prepareAdaptiveCandidatesParams(engine, totalRows, rowNeedDist, rowSamplings)
  if result.canGpu:
    gpuExtractAdaptiveCandidatesBatch(
      engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
      engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
      engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
      engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
      engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
      engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
      hp.nVocab, totalRows, GpuCandMaxOut, engine.ws.stream)
  finishAdaptiveCandidatesD2H(engine, result)

proc buildDistFromAdaptiveRow*(engine: HippoEngine, hp: HParams,
                               batch: AdaptiveCandBatch, r: int,
                               tracker: PenaltyTracker,
                               sampling: SamplingParams,
                               rowBuf: var seq[float32],
                               extraSeen: openArray[int32] = [],
                               logitRows = 0, baseCount = 0, tailStart = 0): seq[LogitCandidate] =
  ## Build an exact normalized distribution for row `r` from pre-extracted GPU candidates,
  ## falling back to a lossless full-row D2H copy only on rare overflow/underflow or repeat_penalty.
  let presPen = sampling.presencePenalty
  let freqPen = sampling.frequencyPenalty
  let dryMult = sampling.dryMultiplier
  let anyPen = presPen > 0.0'f32 or freqPen > 0.0'f32 or dryMult > 0.0'f32
  if batch.canGpu and batch.maxDeltas[r] >= 0.0'f32:
    let cnt = int(batch.counts[r])
    if cnt > 0 and cnt <= GpuCandMaxOut:
      let off = r * GpuCandMaxOut
      var rawMax = batch.vals[off]
      for i in 1 ..< cnt:
        let v = batch.vals[off + i]
        if v > rawMax:
          rawMax = v
      let chosenD = batch.chosenDeltas[r]
      let rawFloor = rawMax - chosenD
      let invT = batch.invTemps[r]
      let dryPens = if dryMult > 0.0'f32: computeDryPenalties(tracker, sampling, extraSeen)
                    else: initTable[int32, float32]()
      var cands = newSeq[LogitCandidate](cnt)
      var aboveFloor = 0
      var penMax = -1e30'f32
      var keptZ = 0.0'f64
      for i in 0 ..< cnt:
        let id = batch.ids[off + i]
        var v = batch.vals[off + i]
        if presPen > 0.0'f32 or freqPen > 0.0'f32:
          let occ = tracker.tokenCount(id, extraSeen)
          if occ > 0:
            if presPen > 0.0'f32:
              v -= presPen
            if freqPen > 0.0'f32:
              v -= freqPen * float32(occ)
        if dryPens.len > 0:
          let dp = dryPens.getOrDefault(id)
          if dp > 0.0'f32:
            v -= dp
        if v > penMax:
          penMax = v
        if v >= rawFloor:
          inc aboveFloor
        if invT > 0.0'f32:
          keptZ += math.exp(float64((v - rawMax) * invT))
        cands[i] = LogitCandidate(id: id, logit: v, prob: 0.0'f32)

      let cutDelta = computeLogitDeltaCutoff(sampling)
      let exactCutoff = (rawFloor <= penMax - cutDelta + 1e-4'f32)
      let exactTopK = sampling.topK > 0 and aboveFloor >= sampling.topK
      let exactTopP = sampling.topK <= 0 and (not anyPen) and
                      sampling.topP > 0.0'f32 and sampling.topP < 1.0'f32 and
                      batch.totalZ[r] > 0.0'f32 and
                      keptZ >= float64(batch.totalZ[r]) * float64(sampling.topP) + 1e-5
      if exactCutoff or exactTopK or exactTopP:
        if anyPen:
          let cutFloor = penMax - cutDelta
          var kept = newSeqOfCap[LogitCandidate](cands.len)
          for c in cands:
            if c.logit >= cutFloor:
              kept.add(c)
          if kept.len > 0:
            cands = kept
        let ovSum = if exactTopP and (not exactCutoff): float64(batch.totalZ[r]) else: 0.0'f64
        return buildSampleDistributionFromCands(cands, sampling, overrideSumProb = ovSum)

  if rowBuf.len != hp.nVocab:
    rowBuf = newSeq[float32](hp.nVocab)
  if logitRows > 0 and logitRows < hp.nVocab:
    var shortRow = newSeq[float32](logitRows)
    let rowPtr = cast[pointer](cast[uint](engine.ws.act0.devPtr) + uint(r * logitRows * sizeof(float32)))
    hippoMemcpy(addr shortRow[0], rowPtr, logitRows * sizeof(float32), HippoMemcpyDeviceToHost)
    for i in 0 ..< hp.nVocab:
      rowBuf[i] = -1e30'f32
    let bc = if baseCount > 0: min(baseCount, logitRows) else: logitRows
    for i in 0 ..< bc:
      rowBuf[i] = shortRow[i]
    let tailCount = logitRows - bc
    if tailCount > 0 and tailStart >= 0 and tailStart + tailCount <= hp.nVocab:
      for i in 0 ..< tailCount:
        rowBuf[tailStart + i] = shortRow[bc + i]
  else:
    let rowPtr = cast[pointer](cast[uint](engine.ws.act0.devPtr) + uint(r * hp.nVocab * sizeof(float32)))
    hippoMemcpy(addr rowBuf[0], rowPtr, hp.nVocab * sizeof(float32), HippoMemcpyDeviceToHost)
  buildSampleDistribution(rowBuf, tracker, sampling, extraSeen)

proc buildDistFromAdaptiveRow*(engine: HippoEngine, hp: HParams,
                               batch: AdaptiveCandBatch, r: int,
                               seenCounts: Table[int32, int],
                               sampling: SamplingParams,
                               rowBuf: var seq[float32],
                               extraSeen: openArray[int32] = []): seq[LogitCandidate] =
  ## Convenience overload accepting a plain seenCounts table (unbounded window).
  let tracker = PenaltyTracker(counts: seenCounts, history: @[], head: 0, lastN: 0,
                               dryHistory: @[], dryHead: 0, dryLastN: -1)
  buildDistFromAdaptiveRow(engine, hp, batch, r, tracker, sampling, rowBuf, extraSeen)

proc extractBatchDistributionsFromGpu(engine: var HippoEngine, hp: HParams,
                                      seqLen: int, tracker: PenaltyTracker,
                                      sampling: SamplingParams,
                                      extraSeen: openArray[int32] = []): seq[seq[LogitCandidate]] =
  ## Extract normalized candidate distributions for seqLen logit rows in act0 using single-shot adaptive GPU filtering.
  var needDist = newSeq[bool](seqLen)
  var samps = newSeq[SamplingParams](seqLen)
  for t in 0 ..< seqLen:
    needDist[t] = true
    samps[t] = sampling
  let batch = extractAdaptiveCandidatesRaw(engine, hp, seqLen, needDist, samps)
  result = newSeq[seq[LogitCandidate]](seqLen)
  var rowBuf: seq[float32]
  for t in 0 ..< seqLen:
    result[t] = buildDistFromAdaptiveRow(engine, hp, batch, t, tracker, sampling, rowBuf, extraSeen)

proc forwardDecodeTokenSampledTimed*(engine: var HippoEngine, hp: HParams,
                                     token: int32, tracker: PenaltyTracker,
                                     sampling: SamplingParams, rng: var Rand,
                                     gpuMs: var float32): int32 =
  ## Run one decode step via captured HIP Graph and GPU candidate extraction (avoids 1 MB/tok D2H).
  flushPendingDeltaNetReplay(engine, hp, slot = 0)
  let stream = engine.ws.stream
  let startPos = engine.kv.curLen
  if startPos + 1 > engine.maxContextLen:
    raise newException(ValueError, "KV cache full")
  var tokVal = token
  var posVal = cint(startPos)

  var ranGraph = false
  when UseGpuGraph:
    let gMode = qsaGraphMode(hp, startPos + 1)
    if (not stageProfActive()) and gMode >= 0 and (engine.slotRopePosOffset.len == 0 or engine.slotRopePosOffset[0] == 0):
      let useSparse = gMode == 1
      if not useSparse:
        if not engine.decodeGraphReady:
          hippoStreamSynchronize(stream)
          hippoStreamBeginCapture(stream)
          forwardGpuBody(engine, hp, 1, 0, useDevPos = true, useSparse = false)
          gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                    scratchBuf = engine.ws.argmaxPartBuf.devPtr)
          let graph = hippoStreamEndCapture(stream)
          engine.decodeGraphExec = hippoGraphInstantiate(graph)
          hippoGraphDestroy(graph)
          engine.decodeGraphReady = true
      else:
        let bucketPos = ensureSparseQsaGraphBucket(engine, startPos + 1)
        if not engine.sparseDecodeGraphReady:
          engine.curQsaMaxPos = bucketPos
          try:
            hippoStreamSynchronize(stream)
            hippoStreamBeginCapture(stream)
            forwardGpuBody(engine, hp, 1, 0, useDevPos = true, useSparse = true)
            gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                      scratchBuf = engine.ws.argmaxPartBuf.devPtr)
            let graph = hippoStreamEndCapture(stream)
            engine.sparseDecodeGraphExec = hippoGraphInstantiate(graph)
            hippoGraphDestroy(graph)
            engine.sparseDecodeGraphReady = true
          finally:
            engine.curQsaMaxPos = 0

      hippoEventRecord(engine.ws.benchStartEvt, stream)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr tokVal, sizeof(int32),
                       HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr posVal, sizeof(cint),
                       HippoMemcpyHostToDevice, stream)
      if hp.arch == "qwen4exp":
        pleLookupAndUpload(engine, hp, [tokVal], startPos)
      if not useSparse:
        hippoGraphLaunch(engine.decodeGraphExec, stream)
      else:
        hippoGraphLaunch(engine.sparseDecodeGraphExec, stream)
      hippoEventRecord(engine.ws.benchEndEvt, stream)
      if hp.arch == "qwen4exp":
        engine.prevTokens.add(tokVal)
      engine.cachedTokens.add(tokVal)
      engine.kv.curLen = startPos + 1
      ranGraph = true

  if not ranGraph:
    let toks = [tokVal]
    let profStarted = stageProfBeginStep(pbDecode, 1)
    defer: stageProfEndStep(stream, profStarted)
    hippoEventRecord(engine.ws.benchStartEvt, stream)
    forwardTokensGpu(engine, hp, toks, startPos)
    withStage(psLmHead, stream):
      gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                scratchBuf = engine.ws.argmaxPartBuf.devPtr)
    hippoEventRecord(engine.ws.benchEndEvt, stream)
    let dists = extractBatchDistributionsFromGpu(engine, hp, 1, tracker, sampling)
    gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
    return sampleFromDistribution(dists[0], rng)

  let dists = extractBatchDistributionsFromGpu(engine, hp, 1, tracker, sampling)
  gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
  sampleFromDistribution(dists[0], rng)

proc forwardMtpStepStochasticTimed*(engine: var HippoEngine, hp: HParams,
                                    lastToken: int32, nDrafts, maxEmit: int,
                                    stopTokenIds: openArray[int32],
                                    tracker: var PenaltyTracker,
                                    sampling: SamplingParams, rng: var Rand,
                                    emittedOut: var seq[int32],
                                    acceptedOut, draftedOut: var int,
                                    gpuMs: var float32, slot = 0) =
  ## Lossless stochastic MTP speculative decoding (Leviathan et al. 2023) for temperature > 0 on `slot`.
  ## Preserves the exact target sampling distribution while keeping MTP parallel verification speed.
  flushPendingDeltaNetReplay(engine, hp, slot = slot)
  emittedOut.setLen(0)
  acceptedOut = 0
  draftedOut = 0
  let startPos = if slot < engine.kv.slotCurLen.len: engine.kv.slotCurLen[slot] else: engine.kv.curLen
  let maxCtxDrafts = engine.maxContextLen - startPos - 1
  var kDraft = min(nDrafts, min(maxCtxDrafts, maxEmit - 1))
  if kDraft <= 0 or not engine.weights.mtp.present:
    if slot == 0:
      let nextTok = forwardDecodeTokenSampledTimed(engine, hp, lastToken, tracker, sampling, rng, gpuMs)
      if engine.kv.slotCurLen.len > 0:
        engine.kv.slotCurLen[0] = engine.kv.curLen
        engine.slotCachedTokens[0].add(lastToken)
        if hp.arch == "qwen4exp":
          engine.slotPrevTokens[0].add(lastToken)
      tracker.recordToken(nextTok)
      emittedOut.add(nextTok)
      return
    let stream = engine.ws.stream
    var tokVal = lastToken
    hippoEventRecord(engine.ws.benchStartEvt, stream)
    hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr tokVal, sizeof(int32),
                     HippoMemcpyHostToDevice, stream)
    if hp.arch == "qwen4exp":
      pleLookupAndUpload(engine, hp, [tokVal], startPos, slotIdx = slot)
    forwardGpuBody(engine, hp, 1, startPos, useDevPos = false, slotIdx = slot)
    gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
              scratchBuf = engine.ws.argmaxPartBuf.devPtr)
    let dist = extractBatchDistributionsFromGpu(engine, hp, 1, tracker, sampling)[0]
    hippoEventRecord(engine.ws.benchEndEvt, stream)
    hippoStreamSynchronize(stream)
    gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
    let nextTok = sampleFromDistribution(dist, rng)
    engine.kv.slotCurLen[slot] = startPos + 1
    engine.slotCachedTokens[slot].add(lastToken)
    if hp.arch == "qwen4exp":
      engine.slotPrevTokens[slot].add(lastToken)
    tracker.recordToken(nextTok)
    emittedOut.add(nextTok)
    return

  let verifyMax = kDraft + 1
  let oldScratchPtr = engine.ws.scratch0.devPtr
  initWorkspace(engine.ws, hp, verifyMax, engine.maxContextLen, nSlots = engine.nSlots)
  if engine.ws.scratch0.devPtr != oldScratchPtr:
    invalidateDecodeGraph(engine)
  ensureMtpSnapshots(engine, hp, kDraft)
  ensureDraftLmHead(engine, hp)

  let stream = engine.ws.stream
  let hcDim = hp.hcMult * hp.nEmb
  let rowBytes = hcDim * sizeof(float32)
  let pendingPtr = cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(slot * rowBytes))
  let minProb = stochMtpEarlyStopMinProb()
  let useEarlyStop = minProb > 0.0'f32 and kDraft >= 2
  let dRange = draftLogitRange(engine, hp, 1)

  when UseGpuGraph:
    let gModeStart = qsaGraphMode(hp, startPos + 1)
    let gModeEnd = qsaGraphMode(hp, startPos + verifyMax)
    let ropeZero = slot >= engine.slotRopePosOffset.len or engine.slotRopePosOffset[slot] == 0
    let mtpGraphMode = if slot == 0 and ropeZero and gModeStart >= 0 and gModeStart == gModeEnd: gModeStart else: -1
    if mtpGraphMode >= 0:
      let useSparse = mtpGraphMode == 1
      if not useSparse:
        if not engine.mtpDraftGraphReady or engine.mtpDraftGraphGreedy:
          if engine.mtpDraftGraphReady:
            hippoGraphExecDestroy(engine.mtpDraftGraphExec)
            engine.mtpDraftGraphReady = false
          hippoStreamSynchronize(stream)
          hippoStreamBeginCapture(stream)
          runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, 1, 0,
                            wantLogits = true, useDevPos = true, useSparse = false,
                            useDraftArgmax = false)
          hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                           HippoMemcpyDeviceToDevice, stream)
          gpuExtractAdaptiveCandidatesBatch(
            engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
            engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
            engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
            engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
            engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
            engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
            dRange.nRows, 1, GpuCandMaxOut, stream,
            baseCount = dRange.baseCount, tailStart = dRange.tailStart)
          let dGraph = hippoStreamEndCapture(stream)
          engine.mtpDraftGraphExec = hippoGraphInstantiate(dGraph)
          hippoGraphDestroy(dGraph)
          engine.mtpDraftGraphReady = true
          engine.mtpDraftGraphGreedy = false
        if useEarlyStop:
          for vLen in 2 .. min(verifyMax, MaxMtpVerifyGraphLen):
            ensureMtpVerifyGraph(engine, hp, vLen, useSparse = false)
        else:
          ensureMtpVerifyGraph(engine, hp, verifyMax, useSparse = false)
      else:
        let bucketPos = ensureSparseQsaGraphBucket(engine, startPos + verifyMax)
        engine.curQsaMaxPos = bucketPos
        try:
          if not engine.sparseMtpDraftGraphReady or engine.sparseMtpDraftGraphGreedy:
            if engine.sparseMtpDraftGraphReady:
              hippoGraphExecDestroy(engine.sparseMtpDraftGraphExec)
              engine.sparseMtpDraftGraphReady = false
            hippoStreamSynchronize(stream)
            hippoStreamBeginCapture(stream)
            runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, 1, 0,
                              wantLogits = true, useDevPos = true, useSparse = true,
                              useDraftArgmax = false)
            hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                             HippoMemcpyDeviceToDevice, stream)
            gpuExtractAdaptiveCandidatesBatch(
              engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
              engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
              engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
              engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
              engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
              engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
              dRange.nRows, 1, GpuCandMaxOut, stream,
              baseCount = dRange.baseCount, tailStart = dRange.tailStart)
            let dGraph = hippoStreamEndCapture(stream)
            engine.sparseMtpDraftGraphExec = hippoGraphInstantiate(dGraph)
            hippoGraphDestroy(dGraph)
            engine.sparseMtpDraftGraphReady = true
            engine.sparseMtpDraftGraphGreedy = false
          if useEarlyStop:
            for vLen in 2 .. min(verifyMax, MaxMtpVerifyGraphLen):
              ensureMtpVerifyGraph(engine, hp, vLen, useSparse = true)
          else:
            ensureMtpVerifyGraph(engine, hp, verifyMax, useSparse = true)
        finally:
          engine.curQsaMaxPos = 0

  hippoEventRecord(engine.ws.benchStartEvt, stream)
  let profStarted = stageProfBeginStep(pbDecode, 1)
  defer: stageProfEndStep(stream, profStarted)

  # Phase A: Draft up to kDraft candidate tokens from MTP head distribution q_d.
  var drafts = newSeq[int32](kDraft)
  var draftDists = newSeq[seq[LogitCandidate]](kDraft)
  var actualDrafts = 0
  var curTok = lastToken
  var draftAdded: array[16, int32]
  var draftAddedLen = 0

  let useDraftGraph = when UseGpuGraph:
    (mtpGraphMode == 0 and engine.mtpDraftGraphReady) or
    (mtpGraphMode == 1 and engine.sparseMtpDraftGraphReady)
  else:
    false

  if useDraftGraph:
    hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.mtpPendingH.devPtr, rowBytes,
                     HippoMemcpyDeviceToDevice, stream)

  let draftCandBatch = prepareAdaptiveCandidatesParams(engine, 1, [true], [sampling],
                                                       forceUploadMaxD = useDraftGraph)
  var rawDraftRow: seq[float32]
  var cumProb = 1.0'f32
  for d in 0 ..< kDraft:
    var ranDraftGraph = false
    when UseGpuGraph:
      if useDraftGraph:
        var dPos = cint(startPos + d)
        hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr curTok, sizeof(int32),
                         HippoMemcpyHostToDevice, stream)
        hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr dPos, sizeof(cint),
                         HippoMemcpyHostToDevice, stream)
        withStageOpaque(psMtpDraft, stream):
          if mtpGraphMode == 0:
            hippoGraphLaunch(engine.mtpDraftGraphExec, stream)
          else:
            hippoGraphLaunch(engine.sparseMtpDraftGraphExec, stream)
        ranDraftGraph = true
    if not ranDraftGraph:
      let hSrc = if d == 0: pendingPtr else: engine.ws.mtpDraftH.devPtr
      runMtpForward(engine, hp, hSrc, [curTok], startPos + d, wantLogits = true,
                    useDraftArgmax = false, slotIdx = slot)
      if d + 1 < kDraft:
        hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr, rowBytes,
                         HippoMemcpyDeviceToDevice, stream)
      if draftCandBatch.canGpu:
        gpuExtractAdaptiveCandidatesBatch(
          engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
          engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
          engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
          engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
          engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
          engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
          dRange.nRows, 1, GpuCandMaxOut, stream,
          baseCount = dRange.baseCount, tailStart = dRange.tailStart)

    finishAdaptiveCandidatesD2H(engine, draftCandBatch)
    let qDist = buildDistFromAdaptiveRow(
      engine, hp, draftCandBatch, 0, tracker, sampling, rawDraftRow,
      draftAdded.toOpenArray(0, draftAddedLen - 1),
      logitRows = dRange.nRows, baseCount = dRange.baseCount, tailStart = dRange.tailStart)
    let dTok = sampleFromDistribution(qDist, rng)
    draftDists[d] = qDist
    drafts[d] = dTok
    if draftAddedLen < draftAdded.len:
      draftAdded[draftAddedLen] = dTok
      inc draftAddedLen
    curTok = dTok
    actualDrafts = d + 1
    if curTok in stopTokenIds:
      break
    if useEarlyStop and d + 1 < kDraft:
      var pTok = 0.0'f32
      for c in qDist:
        if c.id == dTok:
          pTok = c.prob
          break
      cumProb *= pTok
      if cumProb < minProb:
        break

  kDraft = actualDrafts
  draftedOut = kDraft

  # Phase B: Verify [lastToken, drafts[0..kDraft-1]] in parallel through the 40-layer trunk.
  let verifyLen = kDraft + 1
  var verifyToks = newSeq[int32](verifyLen)
  verifyToks[0] = lastToken
  for d in 0 ..< kDraft:
    verifyToks[d + 1] = drafts[d]

  hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr verifyToks[0],
                   verifyLen * sizeof(int32), HippoMemcpyHostToDevice, stream)
  if hp.arch == "qwen4exp":
    withStage(psPle, stream):
      pleLookupAndUpload(engine, hp, verifyToks, startPos, slotIdx = slot)

  var usedVerifyGraph = false
  when UseGpuGraph:
    if (not stageProfActive()) and mtpGraphMode >= 0 and verifyLen >= 1 and verifyLen <= MaxMtpVerifyGraphLen:
      let p = if engine.ssm.recSlotParity.len > 0: int(engine.ssm.recSlotParity[0]) else: 0
      if mtpGraphMode == 0 and engine.mtpVerifyGraphReady[p][verifyLen]:
        var vPos = cint(startPos)
        hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr vPos, sizeof(cint),
                         HippoMemcpyHostToDevice, stream)
        hippoGraphLaunch(engine.mtpVerifyGraphExec[p][verifyLen], stream)
        usedVerifyGraph = true
      elif mtpGraphMode == 1 and engine.sparseMtpVerifyGraphReady[p][verifyLen]:
        var vPos = cint(startPos)
        hippoMemcpyAsync(engine.ws.posBuf.devPtr, addr vPos, sizeof(cint),
                         HippoMemcpyHostToDevice, stream)
        hippoGraphLaunch(engine.sparseMtpVerifyGraphExec[p][verifyLen], stream)
        usedVerifyGraph = true
  if not usedVerifyGraph:
    forwardGpuBody(engine, hp, verifyLen, startPos, useDevPos = false,
                   allTokenLogits = true, saveSsmSnap = true, slotIdx = slot)
    gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, verifyLen, stream,
                   scratchBuf = engine.ws.argmaxPartBuf.devPtr)

  # Phase C: Lossless speculative rejection sampling and exact state commit/rollback.
  var verifyNeed = newSeq[bool](verifyLen)
  var verifySamps = newSeq[SamplingParams](verifyLen)
  for j in 0 ..< verifyLen:
    verifyNeed[j] = true
    verifySamps[j] = sampling
  let candBatch = extractAdaptiveCandidatesRaw(engine, hp, verifyLen, verifyNeed, verifySamps)
  var rawVerifyRow: seq[float32]

  var nAcc = 0
  var rejected = false
  for j in 0 ..< kDraft:
    let pDist = buildDistFromAdaptiveRow(engine, hp, candBatch, j, tracker, sampling, rawVerifyRow)
    let (acc, tok) = speculativeSampleStep(drafts[j], draftDists[j], pDist, rng)
    emittedOut.add(tok)
    tracker.recordToken(tok)
    if acc:
      inc nAcc
    else:
      rejected = true
      break

  if not rejected:
    let bonusDist = buildDistFromAdaptiveRow(engine, hp, candBatch, kDraft, tracker, sampling, rawVerifyRow)
    let bonusTok = sampleFromDistribution(bonusDist, rng)
    emittedOut.add(bonusTok)
    tracker.recordToken(bonusTok)

  acceptedOut = nAcc
  let newLen = startPos + nAcc + 1
  if slot < engine.kv.slotCurLen.len:
    engine.kv.slotCurLen[slot] = newLen
    for j in 0 .. nAcc:
      engine.slotCachedTokens[slot].add(verifyToks[j])
      if hp.arch == "qwen4exp":
        engine.slotPrevTokens[slot].add(verifyToks[j])
  if slot == 0:
    if hp.arch == "qwen4exp":
      for j in 0 .. nAcc:
        engine.prevTokens.add(verifyToks[j])
    for j in 0 .. nAcc:
      engine.cachedTokens.add(verifyToks[j])
    engine.kv.curLen = newLen
  if nAcc < kDraft:
    rollbackSsmState(engine, hp, nAcc, slot = slot)
  else:
    commitSsmState(engine, hp, slot = slot)

  # Phase D: Save true trunk hidden state at accepted tip and refresh MTP KV for accepted drafts.
  let accHcPtr = cast[pointer](cast[uint](engine.ws.hcState.devPtr) + uint(nAcc * rowBytes))
  hippoMemcpyAsync(pendingPtr, accHcPtr, rowBytes,
                   HippoMemcpyDeviceToDevice, stream)
  if nAcc > 0:
    hippoMemcpyAsync(engine.ws.mtpHIn.devPtr, engine.ws.hcState.devPtr, nAcc * rowBytes,
                     HippoMemcpyDeviceToDevice, stream)
    runMtpForward(engine, hp, engine.ws.mtpHIn.devPtr, drafts[0 ..< nAcc],
                  startPos = startPos + 1, wantLogits = false, slotIdx = slot)
  if slot < engine.slotMtpValidLen.len:
    engine.slotMtpValidLen[slot] = newLen
  if slot == 0:
    engine.mtpValidLen = newLen

  hippoEventRecord(engine.ws.benchEndEvt, stream)
  hippoStreamSynchronize(stream)
  gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)

# ---------------------------------------------------------------------------
# Multi-slot batched prefill & decode APIs (continuous batching across B <= 8 slots)
# ---------------------------------------------------------------------------

proc forwardPrefillSlotRangeChunked(engine: var HippoEngine, hp: HParams, slot: int,
                                    tokens: openArray[int32], rangeStart, rangeEnd: int,
                                    needMtp, computeFinalLogits: bool,
                                    isCancelled: proc(): bool {.gcsafe.} = nil,
                                    vision: VisionPromptInput = VisionPromptInput()): bool =
  ## Prefill tokens[rangeStart ..< rangeEnd] into `slot` in memory-bounded PrefillChunkSize chunks.
  ## Returns false if aborted early via isCancelled (leaving slot cache consistent at chunk boundary).
  if rangeStart > 0:
    flushPendingDeltaNetReplay(engine, hp, slot = slot)
  let stream = engine.ws.stream
  let maxChunk = effectivePrefillChunkSize(engine, hp)
  var pos = rangeStart
  while pos < rangeEnd:
    if isCancelled != nil and isCancelled():
      engine.lastPrefillCancelled = true
      return false
    let rem = rangeEnd - pos
    let nChunks = max(1, (rem + maxChunk - 1) div maxChunk)
    let cLen = (rem + nChunks - 1) div nChunks
    let cEnd = pos + cLen
    let isFinal = computeFinalLogits and (cEnd == rangeEnd)
    engine.lastPrefillStartPos = pos
    let oldScratchPtr = engine.ws.scratch0.devPtr
    initWorkspace(engine.ws, hp, cLen, engine.maxContextLen, nSlots = engine.nSlots)
    ensurePrefillLoraScratch(engine, hp, cLen)
    if engine.ws.scratch0.devPtr != oldScratchPtr:
      invalidateDecodeGraph(engine)

    hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, unsafeAddr tokens[pos],
                     cLen * sizeof(int32), HippoMemcpyHostToDevice, stream)
    var pleF16 = false
    if hp.arch == "qwen4exp":
      pleF16 = canUploadPleFp16(engine, hp, cLen)
      timeOp(pleMs, stream):
        pleLookupAndUpload(engine, hp, tokens.toOpenArray(pos, cEnd - 1),
                           startPos = pos, slotIdx = slot, outFp16 = pleF16)

    prepareChunkVisionState(engine, hp, vision, pos, cLen, slot = slot)
    try:
      forwardGpuBody(engine, hp, cLen, startPos = pos, useDevPos = false,
                     slotIdx = slot, skipLmHead = not isFinal, pleEmbIsFp16 = pleF16)

      for ti in pos ..< cEnd:
        engine.slotCachedTokens[slot].add(tokens[ti])
        if hp.arch == "qwen4exp":
          engine.slotPrevTokens[slot].add(tokens[ti])
        if slot == 0:
          engine.cachedTokens.add(tokens[ti])
          if hp.arch == "qwen4exp":
            engine.prevTokens.add(tokens[ti])
      engine.kv.slotCurLen[slot] = cEnd
      if slot == 0:
        engine.kv.curLen = cEnd
      if needMtp and engine.weights.mtp.present and not isFinal:
        initMtpChunkSlot(engine, hp, slot, tokens.toOpenArray(pos, cEnd - 1), pos)
    finally:
      clearChunkVisionState(engine)
    pos = cEnd
  true

proc evaluateSlotAffinityCandidates(engine: HippoEngine, freeSlots: openArray[int],
                                    tokens: openArray[int32], needMtp: bool,
                                    slotLastUsedTick: openArray[int64],
                                    visionKey: string): tuple[cands: seq[SlotAffinityCandidate], bestCkptLen: int] =
  ## Evaluate live-slot reuse, warm KV-skip, and host-RAM checkpoint match lengths across freeSlots.
  let maxReuse = max(0, tokens.len - 1)
  let baseLoraKey = currentLoraKey(engine)
  let loraKey = if visionKey.len > 0: baseLoraKey & "|v:" & visionKey else: baseLoraKey
  let hasRecurrent = engine.ssm.convState.len > 0 or engine.ssm.recState.len > 0 or
                     engine.ssm.pleConvState.len > 0

  var bestCkptLen = 0
  if engine.prefixCacheEnabled and maxReuse > 0:
    for i in 0 ..< engine.prefixCheckpoints.len:
      let ck = engine.prefixCheckpoints[i]
      if ck.loraKey != loraKey or ck.tokens.len > maxReuse or ck.tokens.len <= bestCkptLen:
        continue
      if needMtp and not ck.hasMtp:
        continue
      if matchPrefixLen(ck.tokens, tokens, ck.tokens.len) == ck.tokens.len:
        bestCkptLen = ck.tokens.len

  var cands = newSeqOfCap[SlotAffinityCandidate](freeSlots.len)
  for s in freeSlots:
    var liveUsable = 0
    var kvMatchLen = 0
    let cachedLen = if s < engine.slotCachedTokens.len: engine.slotCachedTokens[s].len else: 0
    if engine.prefixCacheEnabled and maxReuse > 0 and s < engine.slotCachedTokens.len and
       s < engine.slotCachedLoraKey.len and engine.slotCachedLoraKey[s] == loraKey and cachedLen > 0:
      let lcp = matchPrefixLen(engine.slotCachedTokens[s], tokens, maxReuse)
      let curMtpLen = if s < engine.slotMtpValidLen.len: engine.slotMtpValidLen[s] else: 0
      if not hasRecurrent:
        liveUsable = if needMtp: min(lcp, curMtpLen) else: lcp
      elif lcp == cachedLen:
        if (not needMtp) or curMtpLen >= lcp:
          liveUsable = lcp
      if liveUsable == 0 and bestCkptLen > 0 and cachedLen >= bestCkptLen and lcp >= bestCkptLen:
        if (not needMtp) or curMtpLen >= bestCkptLen:
          kvMatchLen = bestCkptLen
    let tick = if s < slotLastUsedTick.len: slotLastUsedTick[s] else: 0'i64
    cands.add(SlotAffinityCandidate(
      slotIdx: s,
      liveUsable: liveUsable,
      kvMatchLen: kvMatchLen,
      cachedLen: cachedLen,
      lastUsedTick: tick,
    ))
  (cands: cands, bestCkptLen: bestCkptLen)

proc selectBestFreeSlot*(engine: HippoEngine, freeSlots: openArray[int],
                         tokens: openArray[int32], needMtp: bool,
                         slotLastUsedTick: openArray[int64],
                         visionKey = ""): int =
  ## Pick the highest-affinity free slot for `tokens` (live reuse -> warm KV rewind -> empty -> LRU).
  if freeSlots.len == 0:
    return -1
  if freeSlots.len == 1:
    return freeSlots[0]
  let ev = evaluateSlotAffinityCandidates(engine, freeSlots, tokens, needMtp, slotLastUsedTick, visionKey)
  selectFreeSlotByAffinity(ev.cands)

proc scorePendingJobAffinity*(engine: HippoEngine, freeSlots: openArray[int],
                              tokens: openArray[int32], needMtp: bool,
                              visionKey = ""): tuple[liveUsable, kvMatchLen, ckptLen: int] =
  ## Score a queued request's best live-slot reuse, warm KV-skip, and host-RAM checkpoint match across freeSlots.
  if freeSlots.len == 0 or not engine.prefixCacheEnabled or tokens.len <= 1:
    return (0, 0, 0)
  let ev = evaluateSlotAffinityCandidates(engine, freeSlots, tokens, needMtp, [], visionKey)
  var bestLive = 0
  var bestKv = 0
  for c in ev.cands:
    if c.liveUsable > bestLive:
      bestLive = c.liveUsable
    if c.kvMatchLen > bestKv:
      bestKv = c.kvMatchLen
  (liveUsable: bestLive, kvMatchLen: bestKv, ckptLen: ev.bestCkptLen)

proc forwardPrefillSlot*(engine: var HippoEngine, hp: HParams, slot: int,
                         tokens: openArray[int32],
                         needMtp = false,
                         checkpointSplits: openArray[int] = [],
                         isCancelled: proc(): bool {.gcsafe.} = nil,
                         vision: VisionPromptInput = VisionPromptInput()): Tensor =
  ## Prefill `tokens` into `slot` (reusing live slot prefix or shared host-RAM checkpoints
  ## across slots when prefix caching is enabled) and return last-token logits.
  engine.lastPrefillCancelled = false
  if slot >= 0 and slot < engine.slotSeenKnownCount.len:
    engine.slotSeenKnownCount[slot] = -1
    engine.slotSeenTrackerPtr[slot] = nil
  if slot < 0 or slot >= engine.nSlots:
    raise newException(ValueError, "invalid slot index: " & $slot)
  if tokens.len == 0:
    raise newException(ValueError, "empty prompt tokens")
  if tokens.len > engine.maxContextLen:
    raise newException(ValueError, "prompt exceeds maxContextLen")
  if isCancelled != nil and isCancelled():
    engine.lastPrefillCancelled = true
    return newTensor(@[1, hp.nVocab])

  let maxReuse = tokens.len - 1
  let baseLoraKey = currentLoraKey(engine)
  let loraKey = if vision.visionKey.len > 0: baseLoraKey & "|v:" & vision.visionKey else: baseLoraKey
  let hasRecurrent = engine.ssm.convState.len > 0 or engine.ssm.recState.len > 0 or
                     engine.ssm.pleConvState.len > 0

  var startPos = 0
  if engine.prefixCacheEnabled and maxReuse > 0:
    var liveUsable = 0
    if engine.slotCachedLoraKey[slot] == loraKey and engine.slotCachedTokens[slot].len > 0:
      let lcp = matchPrefixLen(engine.slotCachedTokens[slot], tokens, maxReuse)
      let curMtpLen = if slot < engine.slotMtpValidLen.len: engine.slotMtpValidLen[slot] else: 0
      if not hasRecurrent:
        liveUsable = if needMtp: min(lcp, curMtpLen) else: lcp
      elif lcp == engine.slotCachedTokens[slot].len:
        if (not needMtp) or curMtpLen >= lcp:
          liveUsable = lcp

    var bestCkptIdx = -1
    var bestCkptLen = 0
    for i in 0 ..< engine.prefixCheckpoints.len:
      let ck = engine.prefixCheckpoints[i]
      if ck.loraKey != loraKey or ck.tokens.len > maxReuse or ck.tokens.len <= bestCkptLen:
        continue
      if needMtp and not ck.hasMtp:
        continue
      if matchPrefixLen(ck.tokens, tokens, ck.tokens.len) == ck.tokens.len:
        bestCkptLen = ck.tokens.len
        bestCkptIdx = i

    if liveUsable > 0 and liveUsable >= bestCkptLen:
      if not hasRecurrent and liveUsable < engine.slotCachedTokens[slot].len:
        engine.kv.slotCurLen[slot] = liveUsable
        engine.slotCachedTokens[slot].setLen(liveUsable)
        if slot < engine.slotMtpValidLen.len:
          engine.slotMtpValidLen[slot] = min(engine.slotMtpValidLen[slot], liveUsable)
        if slot == 0:
          engine.kv.curLen = liveUsable
          engine.cachedTokens.setLen(liveUsable)
          engine.mtpValidLen = min(engine.mtpValidLen, liveUsable)
      inc engine.prefixLiveHits
      startPos = liveUsable
    elif bestCkptIdx >= 0:
      inc engine.prefixTick
      let protectedTick = engine.prefixTick + 100
      engine.prefixCheckpoints[bestCkptIdx].lastUsedTick = protectedTick
      let liveMin = min(engine.slotCachedTokens[slot].len, bestCkptLen)
      let liveDiverged = engine.slotCachedLoraKey[slot] != engine.prefixCheckpoints[bestCkptIdx].loraKey or
                         matchPrefixLen(engine.slotCachedTokens[slot], engine.prefixCheckpoints[bestCkptIdx].tokens, liveMin) < liveMin
      # Only snapshot live slot state when it belongs to a different conversation; skip saving
      # discarded post-decode <think> tails of the same conversation.
      if liveDiverged and engine.slotCachedTokens[slot].len >= MinCheckpointTokens:
        savePrefixCheckpoint(engine, hp, slot = slot, protectedTick = protectedTick, isSessionTip = true)
      var resolvedIdx = -1
      for i in 0 ..< engine.prefixCheckpoints.len:
        if engine.prefixCheckpoints[i].lastUsedTick == protectedTick:
          resolvedIdx = i
          break
      if resolvedIdx >= 0:
        restorePrefixCheckpoint(engine, hp, resolvedIdx, slot = slot)
        startPos = engine.kv.slotCurLen[slot]
      else:
        engine.resetSlot(slot)
        engine.slotCachedLoraKey[slot] = loraKey
        if slot == 0:
          engine.cachedLoraKey = loraKey
        startPos = 0
    else:
      if engine.slotCachedTokens[slot].len >= MinCheckpointTokens:
        savePrefixCheckpoint(engine, hp, slot = slot, isSessionTip = true)
      engine.resetSlot(slot)
      engine.slotCachedLoraKey[slot] = loraKey
      if slot == 0:
        engine.cachedLoraKey = loraKey
      startPos = 0
  else:
    engine.resetSlot(slot)
    engine.slotCachedLoraKey[slot] = loraKey
    if slot == 0:
      engine.cachedLoraKey = loraKey
    startPos = 0

  engine.lastPrefixReused = startPos
  if engine.slotSeenKnownCount.len > 0:
    engine.slotSeenKnownCount[0] = -1
    engine.slotSeenTrackerPtr[0] = nil

  if engine.prefixCacheEnabled and engine.prefixCacheMaxBytes > 0'i64:
    for splitIdx, splitPos in checkpointSplits:
      if splitPos > startPos and splitPos <= maxReuse and
         splitPos >= MinCheckpointTokens and
         (startPos == 0 or splitPos - startPos >= MinCheckpointStepTokens):
        if not forwardPrefillSlotRangeChunked(engine, hp, slot, tokens, startPos, splitPos,
                                              needMtp = needMtp, computeFinalLogits = false,
                                              isCancelled = isCancelled, vision = vision):
          hippoStreamSynchronize(engine.ws.stream)
          return newTensor(@[1, hp.nVocab])
        let isTip = checkpointSplits.len >= 2 and splitIdx == checkpointSplits.len - 1
        savePrefixCheckpoint(engine, hp, slot = slot, isSessionTip = isTip)
        startPos = splitPos

  engine.lastPrefillStartPos = startPos
  let profStarted = stageProfBeginStep(pbPrefill, tokens.len - startPos)
  defer: stageProfEndStep(engine.ws.stream, profStarted)
  if not forwardPrefillSlotRangeChunked(engine, hp, slot, tokens, startPos, tokens.len,
                                        needMtp = needMtp, computeFinalLogits = true,
                                        isCancelled = isCancelled, vision = vision):
    hippoStreamSynchronize(engine.ws.stream)
    return newTensor(@[1, hp.nVocab])
  if slot < engine.slotRopePosOffset.len:
    engine.slotRopePosOffset[slot] = vision.ropePosOffset

  hippoStreamSynchronize(engine.ws.stream)
  result = newTensor(@[1, hp.nVocab])
  hippoMemcpy(addr result.data[0], engine.ws.act0.devPtr,
              hp.nVocab * sizeof(float32), HippoMemcpyDeviceToHost)
  let curMtpLen = if slot < engine.slotMtpValidLen.len: engine.slotMtpValidLen[slot] else: 0
  if needMtp and engine.weights.mtp.present and curMtpLen < tokens.len:
    let mtpStart = engine.lastPrefillStartPos
    prepareChunkVisionState(engine, hp, vision, mtpStart, tokens.len - mtpStart, slot = slot)
    try:
      initMtpChunkSlot(engine, hp, slot, tokens.toOpenArray(mtpStart, tokens.len - 1), mtpStart)
    finally:
      clearChunkVisionState(engine)
    hippoStreamSynchronize(engine.ws.stream)

proc batchHasSparseQsa(hp: HParams, batchPos: openArray[cint]): bool {.inline.} =
  ## Return true when any active batch slot exceeds Qwen4's dense indexerTopK window.
  if hp.arch == "qwen4exp" and hp.indexerTopK > 0:
    for i in 0 ..< batchPos.len:
      if int(batchPos[i]) + 1 > hp.indexerTopK:
        return true
  false

proc ensureBatchDecodeGraph(engine: var HippoEngine, hp: HParams, batchSize: int,
                            useSparse = false, greedyOnly = false, bucketPos = 0) =
  ## Capture and instantiate a HIP graph for batched dense or mixed-sparse decode + argmax.
  when UseGpuGraph:
    let ready = if greedyOnly:
      if useSparse: engine.sparseBatchDecodeGreedyGraphReady[batchSize]
      else: engine.batchDecodeGreedyGraphReady[batchSize]
    else:
      if useSparse: engine.sparseBatchDecodeGraphReady[batchSize]
      else: engine.batchDecodeGraphReady[batchSize]
    if not ready:
      let stream = engine.ws.stream
      hippoStreamSynchronize(stream)
      engine.curQsaMaxPos = if useSparse: bucketPos else: 0
      hippoStreamBeginCapture(stream)
      try:
        if greedyOnly:
          forwardGpuBody(engine, hp, batchSize, startPos = 0, useDevPos = false,
                         allTokenLogits = true, useSparse = useSparse, isBatch = true,
                         greedyArgmaxOut = engine.ws.argmaxResult.devPtr)
        else:
          forwardGpuBody(engine, hp, batchSize, startPos = 0, useDevPos = false,
                         allTokenLogits = true, useSparse = useSparse, isBatch = true)
          gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                         hp.nVocab, batchSize, stream,
                         scratchBuf = engine.ws.argmaxPartBuf.devPtr)
      finally:
        engine.curQsaMaxPos = 0
      let graph = hippoStreamEndCapture(stream)
      if greedyOnly:
        if useSparse:
          engine.sparseBatchDecodeGreedyGraphExec[batchSize] = hippoGraphInstantiate(graph)
          engine.sparseBatchDecodeGreedyGraphReady[batchSize] = true
        else:
          engine.batchDecodeGreedyGraphExec[batchSize] = hippoGraphInstantiate(graph)
          engine.batchDecodeGreedyGraphReady[batchSize] = true
      else:
        if useSparse:
          engine.sparseBatchDecodeGraphExec[batchSize] = hippoGraphInstantiate(graph)
          engine.sparseBatchDecodeGraphReady[batchSize] = true
        else:
          engine.batchDecodeGraphExec[batchSize] = hippoGraphInstantiate(graph)
          engine.batchDecodeGraphReady[batchSize] = true
      hippoGraphDestroy(graph)

proc forwardDecodeBatchGreedyTimed*(engine: var HippoEngine, hp: HParams,
                                    slots: openArray[int32],
                                    tokens: openArray[int32]): tuple[nextTokens: seq[int32], gpuMs: float64] =
  ## Decode one token per active slot in a single batched GPU pass, returning argmax next tokens and GPU ms.
  let batchSize = tokens.len
  if batchSize <= 0 or batchSize != slots.len or batchSize > GpuMaxBatchSlots:
    raise newException(ValueError, "invalid batch size for decode: " & $batchSize)

  var anyMropeOff = false
  for sl in slots:
    let s = int(sl)
    if s >= 0 and s < engine.slotRopePosOffset.len and engine.slotRopePosOffset[s] != 0:
      anyMropeOff = true
      break
  if anyMropeOff:
    result.nextTokens = newSeq[int32](batchSize)
    var totMs = 0.0
    let stream = engine.ws.stream
    for i in 0 ..< batchSize:
      let sl = int(slots[i])
      flushPendingDeltaNetReplay(engine, hp, slot = sl)
      let p = engine.kv.slotCurLen[sl]
      if p >= engine.maxContextLen:
        raise newException(ValueError, "KV cache full on slot " & $sl)
      var tokVal = tokens[i]
      hippoEventRecord(engine.ws.benchStartEvt, stream)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr tokVal, sizeof(int32),
                       HippoMemcpyHostToDevice, stream)
      if hp.arch == "qwen4exp":
        pleLookupAndUpload(engine, hp, [tokVal], p, slotIdx = sl)
      forwardGpuBody(engine, hp, 1, p, useDevPos = false, slotIdx = sl)
      gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                scratchBuf = engine.ws.argmaxPartBuf.devPtr)
      hippoEventRecord(engine.ws.benchEndEvt, stream)
      var nextTok: cint
      hippoMemcpyAsync(addr nextTok, engine.ws.argmaxResult.devPtr, sizeof(cint),
                       HippoMemcpyDeviceToHost, stream)
      hippoStreamSynchronize(stream)
      totMs += hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
      result.nextTokens[i] = int32(nextTok)
      engine.kv.slotCurLen[sl] = p + 1
      engine.slotCachedTokens[sl].add(tokVal)
      if hp.arch == "qwen4exp":
        engine.slotPrevTokens[sl].add(tokVal)
      if sl == 0:
        engine.kv.curLen = p + 1
        engine.cachedTokens.add(tokVal)
        if hp.arch == "qwen4exp":
          engine.prevTokens.add(tokVal)
    result.gpuMs = totMs
    return

  var batchPos = newSeq[cint](batchSize)
  var batchSlotsC = newSeq[cint](batchSize)
  var batchRecParityC = newSeq[cint](batchSize)
  for i in 0 ..< batchSize:
    let sl = int(slots[i])
    if sl < 0 or sl >= engine.nSlots:
      raise newException(ValueError, "invalid slot index: " & $sl)
    flushPendingDeltaNetReplay(engine, hp, slot = sl)
    let p = engine.kv.slotCurLen[sl]
    if p >= engine.maxContextLen:
      raise newException(ValueError, "KV cache full on slot " & $sl)
    batchPos[i] = cint(p)
    batchSlotsC[i] = cint(sl)
    batchRecParityC[i] = if sl < engine.ssm.recSlotParity.len: cint(engine.ssm.recSlotParity[sl]) else: 0'i32

  let oldScratchPtr = engine.ws.scratch0.devPtr
  let oldAct0Ptr = engine.ws.act0.devPtr
  let oldQsaPoolPtr = engine.ws.qsaPoolK.devPtr
  initWorkspace(engine.ws, hp, batchSize, engine.maxContextLen, nSlots = engine.nSlots)
  if engine.ws.scratch0.devPtr != oldScratchPtr or engine.ws.act0.devPtr != oldAct0Ptr or
     engine.ws.qsaPoolK.devPtr != oldQsaPoolPtr:
    invalidateDecodeGraph(engine)

  let stream = engine.ws.stream
  let anySparse = batchHasSparseQsa(hp, batchPos)
  var maxBatchPos = 0
  if anySparse:
    for i in 0 ..< batchSize:
      if int(batchPos[i]) > maxBatchPos: maxBatchPos = int(batchPos[i])
  when UseGpuGraph:
    let bucketPos = if anySparse: ensureSparseQsaGraphBucket(engine, maxBatchPos + 1) else: 0
    ensureBatchDecodeGraph(engine, hp, batchSize, useSparse = anySparse, greedyOnly = true,
                           bucketPos = bucketPos)

  hippoEventRecord(engine.ws.benchStartEvt, stream)
  let profStarted = stageProfBeginStep(pbDecode, batchSize)
  defer: stageProfEndStep(stream, profStarted)
  hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, unsafeAddr tokens[0],
                   batchSize * sizeof(int32), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr batchPos[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr batchSlotsC[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchRecParityBuf.devPtr, addr batchRecParityC[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  if hp.arch == "qwen4exp":
    timeOp(pleMs, stream):
      pleLookupAndUploadBatch(engine, hp, slots, tokens)

  var launchedGraph = false
  when UseGpuGraph:
    if not stageProfActive():
      if anySparse and engine.sparseBatchDecodeGreedyGraphReady[batchSize]:
        hippoGraphLaunch(engine.sparseBatchDecodeGreedyGraphExec[batchSize], stream)
        launchedGraph = true
      elif not anySparse and engine.batchDecodeGreedyGraphReady[batchSize]:
        hippoGraphLaunch(engine.batchDecodeGreedyGraphExec[batchSize], stream)
        launchedGraph = true
  if not launchedGraph:
    engine.curQsaMaxPos = if anySparse: maxBatchPos + 1 else: 0
    try:
      forwardGpuBody(engine, hp, batchSize, startPos = 0, useDevPos = false,
                     allTokenLogits = true, useSparse = anySparse, isBatch = true,
                     greedyArgmaxOut = engine.ws.argmaxResult.devPtr)
    finally:
      engine.curQsaMaxPos = 0
  hippoEventRecord(engine.ws.benchEndEvt, stream)

  var resHost = newSeq[cint](batchSize)
  hippoMemcpyAsync(addr resHost[0], engine.ws.argmaxResult.devPtr,
                   batchSize * sizeof(cint), HippoMemcpyDeviceToHost, stream)
  hippoStreamSynchronize(stream)

  result.nextTokens = newSeq[int32](batchSize)
  for i in 0 ..< batchSize:
    let sl = int(slots[i])
    result.nextTokens[i] = int32(resHost[i])
    engine.kv.slotCurLen[sl] = int(batchPos[i]) + 1
    engine.slotCachedTokens[sl].add(tokens[i])
    if hp.arch == "qwen4exp":
      engine.slotPrevTokens[sl].add(tokens[i])
    if sl == 0:
      engine.kv.curLen = engine.kv.slotCurLen[0]
      if hp.arch == "qwen4exp":
        engine.prevTokens.add(tokens[i])
      engine.cachedTokens.add(tokens[i])
  result.gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)

proc forwardDecodeBatchCandidatesTimed*(engine: var HippoEngine, hp: HParams,
                                        slots: openArray[int32],
                                        tokens: openArray[int32],
                                        deltaCutoff: float32,
                                        needCands: openArray[bool] = @[]): tuple[
                                          argmax: seq[int32],
                                          cands: seq[seq[(int32, float32)]],
                                          gpuMs: float64] =
  ## Decode one token per active slot in a single batched GPU pass, returning exact GPU argmax
  ## and lossless filtered logit candidates per slot (with automatic row fallback on overflow).
  let batchSize = tokens.len
  if batchSize <= 0 or batchSize != slots.len or batchSize > GpuMaxBatchSlots:
    raise newException(ValueError, "invalid batch size for decode: " & $batchSize)

  var anyMropeOff = false
  for sl in slots:
    let s = int(sl)
    if s >= 0 and s < engine.slotRopePosOffset.len and engine.slotRopePosOffset[s] != 0:
      anyMropeOff = true
      break
  if anyMropeOff:
    result.argmax = newSeq[int32](batchSize)
    result.cands = newSeq[seq[(int32, float32)]](batchSize)
    var totMs = 0.0
    var rowBuf: seq[float32]
    let stream = engine.ws.stream
    for i in 0 ..< batchSize:
      let sl = int(slots[i])
      flushPendingDeltaNetReplay(engine, hp, slot = sl)
      let p = engine.kv.slotCurLen[sl]
      if p >= engine.maxContextLen:
        raise newException(ValueError, "KV cache full on slot " & $sl)
      var tokVal = tokens[i]
      hippoEventRecord(engine.ws.benchStartEvt, stream)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr tokVal, sizeof(int32),
                       HippoMemcpyHostToDevice, stream)
      if hp.arch == "qwen4exp":
        pleLookupAndUpload(engine, hp, [tokVal], p, slotIdx = sl)
      forwardGpuBody(engine, hp, 1, p, useDevPos = false, slotIdx = sl)
      gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                scratchBuf = engine.ws.argmaxPartBuf.devPtr)
      hippoEventRecord(engine.ws.benchEndEvt, stream)
      var nextTok: cint
      hippoMemcpyAsync(addr nextTok, engine.ws.argmaxResult.devPtr, sizeof(cint),
                       HippoMemcpyDeviceToHost, stream)
      hippoStreamSynchronize(stream)
      totMs += hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
      result.argmax[i] = int32(nextTok)
      let wantC = needCands.len == 0 or (i < needCands.len and needCands[i])
      if wantC:
        if rowBuf.len != hp.nVocab:
          rowBuf = newSeq[float32](hp.nVocab)
        hippoMemcpy(addr rowBuf[0], engine.ws.act0.devPtr, hp.nVocab * sizeof(float32),
                    HippoMemcpyDeviceToHost)
        let maxVal = rowBuf[int(nextTok)]
        let floorVal = maxVal - deltaCutoff
        for v in 0 ..< hp.nVocab:
          if rowBuf[v] >= floorVal:
            result.cands[i].add((int32(v), rowBuf[v]))
      engine.kv.slotCurLen[sl] = p + 1
      engine.slotCachedTokens[sl].add(tokVal)
      if hp.arch == "qwen4exp":
        engine.slotPrevTokens[sl].add(tokVal)
      if sl == 0:
        engine.kv.curLen = p + 1
        engine.cachedTokens.add(tokVal)
        if hp.arch == "qwen4exp":
          engine.prevTokens.add(tokVal)
    result.gpuMs = totMs
    return

  var batchPos = newSeq[cint](batchSize)
  var batchSlotsC = newSeq[cint](batchSize)
  var batchRecParityC = newSeq[cint](batchSize)
  for i in 0 ..< batchSize:
    let sl = int(slots[i])
    if sl < 0 or sl >= engine.nSlots:
      raise newException(ValueError, "invalid slot index: " & $sl)
    flushPendingDeltaNetReplay(engine, hp, slot = sl)
    let p = engine.kv.slotCurLen[sl]
    if p >= engine.maxContextLen:
      raise newException(ValueError, "KV cache full on slot " & $sl)
    batchPos[i] = cint(p)
    batchSlotsC[i] = cint(sl)
    batchRecParityC[i] = if sl < engine.ssm.recSlotParity.len: cint(engine.ssm.recSlotParity[sl]) else: 0'i32

  var anyNeedCands = needCands.len == 0
  if not anyNeedCands:
    for i in 0 ..< min(batchSize, needCands.len):
      if needCands[i]:
        anyNeedCands = true
        break

  let oldScratchPtr = engine.ws.scratch0.devPtr
  let oldAct0Ptr = engine.ws.act0.devPtr
  let oldQsaPoolPtr = engine.ws.qsaPoolK.devPtr
  initWorkspace(engine.ws, hp, batchSize, engine.maxContextLen, nSlots = engine.nSlots)
  if engine.ws.scratch0.devPtr != oldScratchPtr or engine.ws.act0.devPtr != oldAct0Ptr or
     engine.ws.qsaPoolK.devPtr != oldQsaPoolPtr:
    invalidateDecodeGraph(engine)

  let stream = engine.ws.stream
  let anySparse = batchHasSparseQsa(hp, batchPos)
  var maxBatchPos = 0
  if anySparse:
    for i in 0 ..< batchSize:
      if int(batchPos[i]) > maxBatchPos: maxBatchPos = int(batchPos[i])
  let greedyOnly = not anyNeedCands
  when UseGpuGraph:
    let bucketPos = if anySparse: ensureSparseQsaGraphBucket(engine, maxBatchPos + 1) else: 0
    ensureBatchDecodeGraph(engine, hp, batchSize, useSparse = anySparse, greedyOnly = greedyOnly,
                           bucketPos = bucketPos)

  hippoEventRecord(engine.ws.benchStartEvt, stream)
  let profStarted = stageProfBeginStep(pbDecode, batchSize)
  defer: stageProfEndStep(stream, profStarted)
  hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, unsafeAddr tokens[0],
                   batchSize * sizeof(int32), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr batchPos[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr batchSlotsC[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchRecParityBuf.devPtr, addr batchRecParityC[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  if hp.arch == "qwen4exp":
    timeOp(pleMs, stream):
      pleLookupAndUploadBatch(engine, hp, slots, tokens)

  var launchedGraph = false
  when UseGpuGraph:
    if not stageProfActive():
      if greedyOnly:
        if anySparse and engine.sparseBatchDecodeGreedyGraphReady[batchSize]:
          hippoGraphLaunch(engine.sparseBatchDecodeGreedyGraphExec[batchSize], stream)
          launchedGraph = true
        elif not anySparse and engine.batchDecodeGreedyGraphReady[batchSize]:
          hippoGraphLaunch(engine.batchDecodeGreedyGraphExec[batchSize], stream)
          launchedGraph = true
      else:
        if anySparse and engine.sparseBatchDecodeGraphReady[batchSize]:
          hippoGraphLaunch(engine.sparseBatchDecodeGraphExec[batchSize], stream)
          launchedGraph = true
        elif not anySparse and engine.batchDecodeGraphReady[batchSize]:
          hippoGraphLaunch(engine.batchDecodeGraphExec[batchSize], stream)
          launchedGraph = true
  if not launchedGraph:
    engine.curQsaMaxPos = if anySparse: maxBatchPos + 1 else: 0
    try:
      if greedyOnly:
        forwardGpuBody(engine, hp, batchSize, startPos = 0, useDevPos = false,
                       allTokenLogits = true, useSparse = anySparse, isBatch = true,
                       greedyArgmaxOut = engine.ws.argmaxResult.devPtr)
      else:
        forwardGpuBody(engine, hp, batchSize, startPos = 0, useDevPos = false,
                       allTokenLogits = true, useSparse = anySparse, isBatch = true)
        gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                       hp.nVocab, batchSize, stream,
                       scratchBuf = engine.ws.argmaxPartBuf.devPtr)
    finally:
      engine.curQsaMaxPos = 0
  if anyNeedCands:
    gpuExtractLogitCandidatesBatch(engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr,
                                   engine.ws.candVals.devPtr, engine.ws.act0.devPtr,
                                   engine.ws.argmaxResult.devPtr, hp.nVocab, batchSize,
                                   GpuCandMaxOut, deltaCutoff, stream)
  hippoEventRecord(engine.ws.benchEndEvt, stream)

  var argmaxHost = newSeq[cint](batchSize)
  var counts: seq[int32]
  var ids: seq[int32]
  var vals: seq[float32]
  hippoMemcpyAsync(addr argmaxHost[0], engine.ws.argmaxResult.devPtr,
                   batchSize * sizeof(cint), HippoMemcpyDeviceToHost, stream)
  if anyNeedCands:
    counts = newSeq[int32](batchSize)
    ids = newSeq[int32](batchSize * GpuCandMaxOut)
    vals = newSeq[float32](batchSize * GpuCandMaxOut)
    hippoMemcpyAsync(addr counts[0], engine.ws.candCounts.devPtr,
                     batchSize * sizeof(int32), HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr ids[0], engine.ws.candIds.devPtr,
                     batchSize * GpuCandMaxOut * sizeof(int32), HippoMemcpyDeviceToHost, stream)
    hippoMemcpyAsync(addr vals[0], engine.ws.candVals.devPtr,
                     batchSize * GpuCandMaxOut * sizeof(float32), HippoMemcpyDeviceToHost, stream)
  hippoStreamSynchronize(stream)

  result.argmax = newSeq[int32](batchSize)
  result.cands = newSeq[seq[(int32, float32)]](batchSize)
  var rowBuf: seq[float32]
  for i in 0 ..< batchSize:
    let sl = int(slots[i])
    result.argmax[i] = int32(argmaxHost[i])
    let wantCand = needCands.len == 0 or (i < needCands.len and needCands[i])
    if wantCand:
      let cnt = int(counts[i])
      if cnt > 0 and cnt <= GpuCandMaxOut:
        result.cands[i] = newSeqOfCap[(int32, float32)](cnt)
        for j in 0 ..< cnt:
          result.cands[i].add((ids[i * GpuCandMaxOut + j], vals[i * GpuCandMaxOut + j]))
      else:
        # Overflow fallback: copy this slot's full logit row once so sampling remains lossless.
        if rowBuf.len != hp.nVocab:
          rowBuf = newSeq[float32](hp.nVocab)
        let rowOffBytes = uint(i * hp.nVocab * sizeof(float32))
        hippoMemcpy(addr rowBuf[0],
                    cast[pointer](cast[uint](engine.ws.act0.devPtr) + rowOffBytes),
                    hp.nVocab * sizeof(float32), HippoMemcpyDeviceToHost)
        let maxVal = rowBuf[int(argmaxHost[i])]
        let cutoff = maxVal - deltaCutoff
        result.cands[i] = newSeqOfCap[(int32, float32)](512)
        for vIdx in 0 ..< hp.nVocab:
          if rowBuf[vIdx] >= cutoff:
            result.cands[i].add((int32(vIdx), rowBuf[vIdx]))
    engine.kv.slotCurLen[sl] = int(batchPos[i]) + 1
    engine.slotCachedTokens[sl].add(tokens[i])
    if hp.arch == "qwen4exp":
      engine.slotPrevTokens[sl].add(tokens[i])
    if sl == 0:
      engine.kv.curLen = engine.kv.slotCurLen[0]
      if hp.arch == "qwen4exp":
        engine.prevTokens.add(tokens[i])
      engine.cachedTokens.add(tokens[i])
  result.gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)

proc forwardDecodeBatchSampledTimed*(engine: var HippoEngine, hp: HParams,
                                     slots: openArray[int32],
                                     tokens: openArray[int32],
                                     samplings: openArray[SamplingParams],
                                     trackers: openArray[ptr PenaltyTracker],
                                     rngs: var seq[Rand]): tuple[
                                       tokens: seq[int32],
                                       gpuMs: float64] =
  ## Decode and sample one token per active slot in a single batched pass using lossless adaptive GPU filtering
  ## (exact presence_penalty, repeat_penalty, penalty_last_n, min_p, top_k, and top_p parity with full-vocab CPU sampling).
  let batchSize = tokens.len
  if batchSize <= 0 or batchSize != slots.len or batchSize != samplings.len or
     batchSize != trackers.len or batchSize != rngs.len or batchSize > GpuMaxBatchSlots:
    raise newException(ValueError, "invalid batch size for sampled decode: " & $batchSize)

  result.tokens = newSeq[int32](batchSize)
  var anyMropeOff = false
  for sl in slots:
    let s = int(sl)
    if s >= 0 and s < engine.slotRopePosOffset.len and engine.slotRopePosOffset[s] != 0:
      anyMropeOff = true
      break
  if anyMropeOff:
    var totMs = 0.0
    var rowBuf: seq[float32]
    let stream = engine.ws.stream
    for i in 0 ..< batchSize:
      let sl = int(slots[i])
      flushPendingDeltaNetReplay(engine, hp, slot = sl)
      let p = engine.kv.slotCurLen[sl]
      if p >= engine.maxContextLen:
        raise newException(ValueError, "KV cache full on slot " & $sl)
      var tokVal = tokens[i]
      hippoEventRecord(engine.ws.benchStartEvt, stream)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr tokVal, sizeof(int32),
                       HippoMemcpyHostToDevice, stream)
      if hp.arch == "qwen4exp":
        pleLookupAndUpload(engine, hp, [tokVal], p, slotIdx = sl)
      forwardGpuBody(engine, hp, 1, p, useDevPos = false, slotIdx = sl)
      gpuArgmax(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr, hp.nVocab, stream,
                scratchBuf = engine.ws.argmaxPartBuf.devPtr)
      hippoEventRecord(engine.ws.benchEndEvt, stream)
      var nextTok: cint
      hippoMemcpyAsync(addr nextTok, engine.ws.argmaxResult.devPtr, sizeof(cint),
                       HippoMemcpyDeviceToHost, stream)
      if isGreedy(samplings[i]):
        hippoStreamSynchronize(stream)
        result.tokens[i] = int32(nextTok)
      else:
        let candBatch = extractAdaptiveCandidatesRaw(engine, hp, 1, [true], [samplings[i]])
        let dist = buildDistFromAdaptiveRow(engine, hp, candBatch, 0, trackers[i][], samplings[i], rowBuf)
        result.tokens[i] = sampleFromDistribution(dist, rngs[i])
      totMs += hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
      engine.kv.slotCurLen[sl] = p + 1
      engine.slotCachedTokens[sl].add(tokVal)
      if hp.arch == "qwen4exp":
        engine.slotPrevTokens[sl].add(tokVal)
      if sl == 0:
        engine.kv.curLen = p + 1
        engine.cachedTokens.add(tokVal)
        if hp.arch == "qwen4exp":
          engine.prevTokens.add(tokVal)
    result.gpuMs = totMs
    return

  var batchPos = newSeq[cint](batchSize)
  var batchSlotsC = newSeq[cint](batchSize)
  var batchRecParityC = newSeq[cint](batchSize)
  var needDist = newSeq[bool](batchSize)
  var anyNeedDist = false
  for i in 0 ..< batchSize:
    let sl = int(slots[i])
    if sl < 0 or sl >= engine.nSlots:
      raise newException(ValueError, "invalid slot index: " & $sl)
    flushPendingDeltaNetReplay(engine, hp, slot = sl)
    let p = engine.kv.slotCurLen[sl]
    if p >= engine.maxContextLen:
      raise newException(ValueError, "KV cache full on slot " & $sl)
    batchPos[i] = cint(p)
    batchSlotsC[i] = cint(sl)
    batchRecParityC[i] = if sl < engine.ssm.recSlotParity.len: cint(engine.ssm.recSlotParity[sl]) else: 0'i32
    if not isGreedy(samplings[i]):
      needDist[i] = true
      anyNeedDist = true

  let oldScratchPtr = engine.ws.scratch0.devPtr
  let oldAct0Ptr = engine.ws.act0.devPtr
  let oldQsaPoolPtr = engine.ws.qsaPoolK.devPtr
  initWorkspace(engine.ws, hp, batchSize, engine.maxContextLen, nSlots = engine.nSlots)
  if engine.ws.scratch0.devPtr != oldScratchPtr or engine.ws.act0.devPtr != oldAct0Ptr or
     engine.ws.qsaPoolK.devPtr != oldQsaPoolPtr:
    invalidateDecodeGraph(engine)

  let stream = engine.ws.stream
  let anySparse = batchHasSparseQsa(hp, batchPos)
  var maxBatchPos = 0
  if anySparse:
    for i in 0 ..< batchSize:
      if int(batchPos[i]) > maxBatchPos: maxBatchPos = int(batchPos[i])
  let greedyOnly = not anyNeedDist
  when UseGpuGraph:
    let bucketPos = if anySparse: ensureSparseQsaGraphBucket(engine, maxBatchPos + 1) else: 0
    ensureBatchDecodeGraph(engine, hp, batchSize, useSparse = anySparse, greedyOnly = greedyOnly,
                           bucketPos = bucketPos)

  hippoEventRecord(engine.ws.benchStartEvt, stream)
  let profStarted = stageProfBeginStep(pbDecode, batchSize)
  defer: stageProfEndStep(stream, profStarted)
  hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, unsafeAddr tokens[0],
                   batchSize * sizeof(int32), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr batchPos[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr batchSlotsC[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchRecParityBuf.devPtr, addr batchRecParityC[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  if hp.arch == "qwen4exp":
    timeOp(pleMs, stream):
      pleLookupAndUploadBatch(engine, hp, slots, tokens)

  var launchedGraph = false
  when UseGpuGraph:
    if not stageProfActive():
      if greedyOnly:
        if anySparse and engine.sparseBatchDecodeGreedyGraphReady[batchSize]:
          hippoGraphLaunch(engine.sparseBatchDecodeGreedyGraphExec[batchSize], stream)
          launchedGraph = true
        elif not anySparse and engine.batchDecodeGreedyGraphReady[batchSize]:
          hippoGraphLaunch(engine.batchDecodeGreedyGraphExec[batchSize], stream)
          launchedGraph = true
      else:
        if anySparse and engine.sparseBatchDecodeGraphReady[batchSize]:
          hippoGraphLaunch(engine.sparseBatchDecodeGraphExec[batchSize], stream)
          launchedGraph = true
        elif not anySparse and engine.batchDecodeGraphReady[batchSize]:
          hippoGraphLaunch(engine.batchDecodeGraphExec[batchSize], stream)
          launchedGraph = true
  if not launchedGraph:
    engine.curQsaMaxPos = if anySparse: maxBatchPos + 1 else: 0
    try:
      if greedyOnly:
        forwardGpuBody(engine, hp, batchSize, startPos = 0, useDevPos = false,
                       allTokenLogits = true, useSparse = anySparse, isBatch = true,
                       greedyArgmaxOut = engine.ws.argmaxResult.devPtr)
      else:
        forwardGpuBody(engine, hp, batchSize, startPos = 0, useDevPos = false,
                       allTokenLogits = true, useSparse = anySparse, isBatch = true)
        gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                       hp.nVocab, batchSize, stream,
                       scratchBuf = engine.ws.argmaxPartBuf.devPtr)
    finally:
      engine.curQsaMaxPos = 0
  hippoEventRecord(engine.ws.benchEndEvt, stream)

  var argmaxHost = newSeq[cint](batchSize)
  hippoMemcpyAsync(addr argmaxHost[0], engine.ws.argmaxResult.devPtr,
                   batchSize * sizeof(cint), HippoMemcpyDeviceToHost, stream)
  var candBatch: AdaptiveCandBatch
  if anyNeedDist:
    candBatch = extractAdaptiveCandidatesRaw(engine, hp, batchSize, needDist, samplings)
  else:
    hippoStreamSynchronize(stream)

  var rowBuf: seq[float32]
  for i in 0 ..< batchSize:
    let sl = int(slots[i])
    if isGreedy(samplings[i]):
      result.tokens[i] = int32(argmaxHost[i])
    else:
      let dist = buildDistFromAdaptiveRow(engine, hp, candBatch, i, trackers[i][], samplings[i], rowBuf)
      result.tokens[i] = sampleFromDistribution(dist, rngs[i])
    engine.kv.slotCurLen[sl] = int(batchPos[i]) + 1
    engine.slotCachedTokens[sl].add(tokens[i])
    if hp.arch == "qwen4exp":
      engine.slotPrevTokens[sl].add(tokens[i])
    if sl == 0:
      engine.kv.curLen = engine.kv.slotCurLen[0]
      if hp.arch == "qwen4exp":
        engine.prevTokens.add(tokens[i])
      engine.cachedTokens.add(tokens[i])
  result.gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)

when UseGpuGraph:
  proc ensureBatchMtpDraftGraph(engine: var HippoEngine, hp: HParams, batchSize: int,
                                useSparse, allGreedy: bool, bucketPos = 0) =
    ## Capture and instantiate a HIP graph for one batched MTP Phase A draft step (+ mtpDraftH advance + adaptive compaction).
    if batchSize < 1 or batchSize > GpuMaxBatchSlots:
      return
    let hcDim = hp.hcMult * hp.nEmb
    let rowBytes = hcDim * sizeof(float32)
    let stream = engine.ws.stream
    if not useSparse:
      if engine.batchMtpDraftGraphReady[batchSize] and engine.batchMtpDraftGraphGreedy[batchSize] == allGreedy:
        return
      if engine.batchMtpDraftGraphReady[batchSize]:
        hippoGraphExecDestroy(engine.batchMtpDraftGraphExec[batchSize])
        engine.batchMtpDraftGraphReady[batchSize] = false
      hippoStreamSynchronize(stream)
      hippoStreamBeginCapture(stream)
      runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, seqLen = batchSize, startPos = 0,
                        wantLogits = true, useDevPos = false, useSparse = false,
                        useDraftArgmax = allGreedy, isBatch = true)
      hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr,
                       batchSize * rowBytes, HippoMemcpyDeviceToDevice, stream)
      if not allGreedy:
        let dRange = draftLogitRange(engine, hp, batchSize)
        gpuExtractAdaptiveCandidatesBatch(
          engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
          engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
          engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
          engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
          engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
          engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
          dRange.nRows, batchSize, GpuCandMaxOut, stream,
          baseCount = dRange.baseCount, tailStart = dRange.tailStart)
      let g = hippoStreamEndCapture(stream)
      engine.batchMtpDraftGraphExec[batchSize] = hippoGraphInstantiate(g)
      hippoGraphDestroy(g)
      engine.batchMtpDraftGraphReady[batchSize] = true
      engine.batchMtpDraftGraphGreedy[batchSize] = allGreedy
    else:
      if engine.sparseBatchMtpDraftGraphReady[batchSize] and
         engine.sparseBatchMtpDraftGraphGreedy[batchSize] == allGreedy:
        return
      if engine.sparseBatchMtpDraftGraphReady[batchSize]:
        hippoGraphExecDestroy(engine.sparseBatchMtpDraftGraphExec[batchSize])
        engine.sparseBatchMtpDraftGraphReady[batchSize] = false
      hippoStreamSynchronize(stream)
      engine.curQsaMaxPos = bucketPos
      hippoStreamBeginCapture(stream)
      try:
        runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, seqLen = batchSize, startPos = 0,
                          wantLogits = true, useDevPos = false, useSparse = true,
                          useDraftArgmax = allGreedy, isBatch = true)
        hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr,
                         batchSize * rowBytes, HippoMemcpyDeviceToDevice, stream)
        if not allGreedy:
          let dRange = draftLogitRange(engine, hp, batchSize)
          gpuExtractAdaptiveCandidatesBatch(
            engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
            engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
            engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
            engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
            engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
            engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
            dRange.nRows, batchSize, GpuCandMaxOut, stream,
            baseCount = dRange.baseCount, tailStart = dRange.tailStart)
      finally:
        engine.curQsaMaxPos = 0
      let g = hippoStreamEndCapture(stream)
      engine.sparseBatchMtpDraftGraphExec[batchSize] = hippoGraphInstantiate(g)
      hippoGraphDestroy(g)
      engine.sparseBatchMtpDraftGraphReady[batchSize] = true
      engine.sparseBatchMtpDraftGraphGreedy[batchSize] = allGreedy

  proc ensureBatchMtpVerifyGraph(engine: var HippoEngine, hp: HParams, batchSize, verifyLen: int,
                                 useSparse, allGreedy: bool, bucketPos = 0) =
    ## Capture and instantiate a HIP graph for batched MTP Phase B main-trunk verification (+ argmax + adaptive compaction).
    if batchSize < 1 or batchSize > GpuMaxBatchSlots or
       verifyLen < 2 or verifyLen > MaxMtpVerifyGraphLen:
      return
    let stream = engine.ws.stream
    let totalToks = batchSize * verifyLen
    let ready = if useSparse:
      engine.sparseBatchMtpVerifyGraphReady[batchSize][verifyLen] and
      engine.sparseBatchMtpVerifyGraphGreedy[batchSize][verifyLen] == allGreedy
    else:
      engine.batchMtpVerifyGraphReady[batchSize][verifyLen] and
      engine.batchMtpVerifyGraphGreedy[batchSize][verifyLen] == allGreedy
    if ready:
      return
    if useSparse and engine.sparseBatchMtpVerifyGraphReady[batchSize][verifyLen]:
      hippoGraphExecDestroy(engine.sparseBatchMtpVerifyGraphExec[batchSize][verifyLen])
      engine.sparseBatchMtpVerifyGraphReady[batchSize][verifyLen] = false
    elif (not useSparse) and engine.batchMtpVerifyGraphReady[batchSize][verifyLen]:
      hippoGraphExecDestroy(engine.batchMtpVerifyGraphExec[batchSize][verifyLen])
      engine.batchMtpVerifyGraphReady[batchSize][verifyLen] = false

    hippoStreamSynchronize(stream)
    let savedPending = engine.ssm.batchHasPendingReplay
    engine.ssm.batchHasPendingReplay = useDeltaNetSnap0Replay(hp)
    engine.curQsaMaxPos = if useSparse: bucketPos else: 0
    hippoStreamBeginCapture(stream)
    try:
      if allGreedy:
        forwardGpuBody(engine, hp, totalToks, startPos = 0, useDevPos = false,
                       allTokenLogits = true, saveSsmSnap = true, useSparse = useSparse,
                       isBatch = true, batchVerifyLen = verifyLen,
                       greedyArgmaxOut = engine.ws.argmaxResult.devPtr)
      else:
        forwardGpuBody(engine, hp, totalToks, startPos = 0, useDevPos = false,
                       allTokenLogits = true, saveSsmSnap = true, useSparse = useSparse,
                       isBatch = true, batchVerifyLen = verifyLen)
        gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                       hp.nVocab, totalToks, stream,
                       scratchBuf = engine.ws.argmaxPartBuf.devPtr)
        if totalToks <= GpuCandMaxBatch:
          gpuExtractAdaptiveCandidatesBatch(
            engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
            engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
            engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
            engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
            engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
            engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
            hp.nVocab, totalToks, GpuCandMaxOut, stream)
    finally:
      engine.curQsaMaxPos = 0
      engine.ssm.batchHasPendingReplay = savedPending
    let g = hippoStreamEndCapture(stream)
    if useSparse:
      engine.sparseBatchMtpVerifyGraphExec[batchSize][verifyLen] = hippoGraphInstantiate(g)
      engine.sparseBatchMtpVerifyGraphReady[batchSize][verifyLen] = true
      engine.sparseBatchMtpVerifyGraphGreedy[batchSize][verifyLen] = allGreedy
    else:
      engine.batchMtpVerifyGraphExec[batchSize][verifyLen] = hippoGraphInstantiate(g)
      engine.batchMtpVerifyGraphReady[batchSize][verifyLen] = true
      engine.batchMtpVerifyGraphGreedy[batchSize][verifyLen] = allGreedy
    hippoGraphDestroy(g)

  proc ensureBatchMtpDraftChainGraph(engine: var HippoEngine, hp: HParams, batchSize, kDraft: int,
                                     useSparse: bool, bucketPos = 0) =
    ## Capture a zero-sync chained HIP graph executing all kDraft greedy MTP drafts across B slots.
    if batchSize < 1 or batchSize > GpuMaxBatchSlots or kDraft < 1 or kDraft > 16:
      return
    let hcDim = hp.hcMult * hp.nEmb
    let rowBytes = hcDim * sizeof(float32)
    let stream = engine.ws.stream
    if not useSparse:
      if engine.batchMtpDraftChainGraphReady[batchSize] and engine.batchMtpDraftChainGraphLen[batchSize] == kDraft:
        return
      if engine.batchMtpDraftChainGraphReady[batchSize]:
        hippoGraphExecDestroy(engine.batchMtpDraftChainGraphExec[batchSize])
        engine.batchMtpDraftChainGraphReady[batchSize] = false
        engine.batchMtpDraftChainGraphLen[batchSize] = 0
      hippoStreamSynchronize(stream)
      hippoStreamBeginCapture(stream)
      for d in 0 ..< kDraft:
        runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, seqLen = batchSize, startPos = 0,
                          wantLogits = true, useDevPos = false, useSparse = false,
                          useDraftArgmax = true, isBatch = true)
        if d + 1 < kDraft:
          hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr,
                           batchSize * rowBytes, HippoMemcpyDeviceToDevice, stream)
        gpuMtpAdvanceDraftBatch(engine.ws.tokenIdBuf.devPtr, engine.ws.batchPosBuf.devPtr,
                                engine.ws.argmaxResult.devPtr, engine.ws.mtpDraftToks.devPtr,
                                batchSize, kDraft, d, stream)
      let g = hippoStreamEndCapture(stream)
      engine.batchMtpDraftChainGraphExec[batchSize] = hippoGraphInstantiate(g)
      hippoGraphDestroy(g)
      engine.batchMtpDraftChainGraphReady[batchSize] = true
      engine.batchMtpDraftChainGraphLen[batchSize] = kDraft
    else:
      if engine.sparseBatchMtpDraftChainGraphReady[batchSize] and
         engine.sparseBatchMtpDraftChainGraphLen[batchSize] == kDraft:
        return
      if engine.sparseBatchMtpDraftChainGraphReady[batchSize]:
        hippoGraphExecDestroy(engine.sparseBatchMtpDraftChainGraphExec[batchSize])
        engine.sparseBatchMtpDraftChainGraphReady[batchSize] = false
        engine.sparseBatchMtpDraftChainGraphLen[batchSize] = 0
      hippoStreamSynchronize(stream)
      engine.curQsaMaxPos = bucketPos
      hippoStreamBeginCapture(stream)
      try:
        for d in 0 ..< kDraft:
          runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, seqLen = batchSize, startPos = 0,
                            wantLogits = true, useDevPos = false, useSparse = true,
                            useDraftArgmax = true, isBatch = true)
          if d + 1 < kDraft:
            hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr,
                             batchSize * rowBytes, HippoMemcpyDeviceToDevice, stream)
          gpuMtpAdvanceDraftBatch(engine.ws.tokenIdBuf.devPtr, engine.ws.batchPosBuf.devPtr,
                                  engine.ws.argmaxResult.devPtr, engine.ws.mtpDraftToks.devPtr,
                                  batchSize, kDraft, d, stream)
      finally:
        engine.curQsaMaxPos = 0
      let g = hippoStreamEndCapture(stream)
      engine.sparseBatchMtpDraftChainGraphExec[batchSize] = hippoGraphInstantiate(g)
      hippoGraphDestroy(g)
      engine.sparseBatchMtpDraftChainGraphReady[batchSize] = true
      engine.sparseBatchMtpDraftChainGraphLen[batchSize] = kDraft

  proc ensureBatchMtpCatchupGraph(engine: var HippoEngine, hp: HParams, catchupCount: int) =
    ## Capture a HIP graph for Phase D KV-only MTP catchup across `catchupCount` accepted tokens.
    if catchupCount < 1 or catchupCount > MaxMtpCatchupGraphLen:
      return
    if engine.batchMtpCatchupGraphReady[catchupCount]:
      return
    let stream = engine.ws.stream
    hippoStreamSynchronize(stream)
    hippoStreamBeginCapture(stream)
    runMtpForwardBody(engine, hp, engine.ws.mtpHIn.devPtr, seqLen = catchupCount, startPos = 0,
                      wantLogits = false, useDevPos = false, isBatch = true, multiTokPerSlot = true)
    let g = hippoStreamEndCapture(stream)
    engine.batchMtpCatchupGraphExec[catchupCount] = hippoGraphInstantiate(g)
    hippoGraphDestroy(g)
    engine.batchMtpCatchupGraphReady[catchupCount] = true

  proc ensureBatchMtpStochDraftChainGraph(engine: var HippoEngine, hp: HParams, batchSize, kDraft: int,
                                          useSparse: bool, bucketPos = 0) =
    ## Opt #159: Capture a zero-sync chained HIP graph running all kDraft stochastic/mixed MTP drafts on GPU.
    if batchSize < 1 or batchSize > GpuMaxBatchSlots or kDraft < 1 or kDraft > 16:
      return
    let hcDim = hp.hcMult * hp.nEmb
    let rowBytes = hcDim * sizeof(float32)
    let bitsetWords = (max(hp.nVocab, 1) + 31) div 32
    let dRange = draftLogitRange(engine, hp, batchSize)
    let stream = engine.ws.stream
    if not useSparse:
      if engine.batchMtpStochDraftChainGraphReady[batchSize] and
         engine.batchMtpStochDraftChainGraphLen[batchSize] == kDraft:
        return
      if engine.batchMtpStochDraftChainGraphReady[batchSize]:
        hippoGraphExecDestroy(engine.batchMtpStochDraftChainGraphExec[batchSize])
        engine.batchMtpStochDraftChainGraphReady[batchSize] = false
        engine.batchMtpStochDraftChainGraphLen[batchSize] = 0
      hippoStreamSynchronize(stream)
      hippoStreamBeginCapture(stream)
      hippoMemsetAsync(engine.ws.stochDraftOverflow.devPtr, 0, batchSize * sizeof(int32), stream)
      for d in 0 ..< kDraft:
        runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, seqLen = batchSize, startPos = 0,
                          wantLogits = true, useDevPos = false, useSparse = false,
                          useDraftArgmax = false, isBatch = true)
        if d + 1 < kDraft:
          hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr,
                           batchSize * rowBytes, HippoMemcpyDeviceToDevice, stream)
        gpuExtractAdaptiveCandidatesBatch(
          engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
          engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
          engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
          engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
          engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
          engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
          dRange.nRows, batchSize, GpuCandMaxOut, stream,
          baseCount = dRange.baseCount, tailStart = dRange.tailStart)
        gpuMtpSampleDraftFromCandsBatch(
          engine.ws.tokenIdBuf.devPtr, engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
          engine.ws.argmaxResult.devPtr, engine.ws.mtpDraftToks.devPtr,
          engine.ws.stochDraftDistCount.devPtr, engine.ws.stochDraftDistIds.devPtr,
          engine.ws.stochDraftDistProbs.devPtr, engine.ws.stochDraftOverflow.devPtr,
          engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
          engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
          engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
          engine.ws.seenBitset.devPtr, engine.ws.stochDraftParamsBuf.devPtr,
          engine.ws.stochDraftRandUBuf.devPtr,
          hp.nVocab, bitsetWords, GpuCandMaxOut, StochDraftMaxDistOut,
          batchSize, kDraft, d, stream,
          baseCount = dRange.baseCount, tailStart = dRange.tailStart)
      let g = hippoStreamEndCapture(stream)
      engine.batchMtpStochDraftChainGraphExec[batchSize] = hippoGraphInstantiate(g)
      hippoGraphDestroy(g)
      engine.batchMtpStochDraftChainGraphReady[batchSize] = true
      engine.batchMtpStochDraftChainGraphLen[batchSize] = kDraft
    else:
      if engine.sparseBatchMtpStochDraftChainGraphReady[batchSize] and
         engine.sparseBatchMtpStochDraftChainGraphLen[batchSize] == kDraft:
        return
      if engine.sparseBatchMtpStochDraftChainGraphReady[batchSize]:
        hippoGraphExecDestroy(engine.sparseBatchMtpStochDraftChainGraphExec[batchSize])
        engine.sparseBatchMtpStochDraftChainGraphReady[batchSize] = false
        engine.sparseBatchMtpStochDraftChainGraphLen[batchSize] = 0
      hippoStreamSynchronize(stream)
      engine.curQsaMaxPos = bucketPos
      hippoStreamBeginCapture(stream)
      try:
        hippoMemsetAsync(engine.ws.stochDraftOverflow.devPtr, 0, batchSize * sizeof(int32), stream)
        for d in 0 ..< kDraft:
          runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, seqLen = batchSize, startPos = 0,
                            wantLogits = true, useDevPos = false, useSparse = true,
                            useDraftArgmax = false, isBatch = true)
          if d + 1 < kDraft:
            hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr,
                             batchSize * rowBytes, HippoMemcpyDeviceToDevice, stream)
          gpuExtractAdaptiveCandidatesBatch(
            engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
            engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
            engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
            engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
            engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
            engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
            dRange.nRows, batchSize, GpuCandMaxOut, stream,
            baseCount = dRange.baseCount, tailStart = dRange.tailStart)
          gpuMtpSampleDraftFromCandsBatch(
            engine.ws.tokenIdBuf.devPtr, engine.ws.batchPosBuf.devPtr, engine.ws.batchSlotBuf.devPtr,
            engine.ws.argmaxResult.devPtr, engine.ws.mtpDraftToks.devPtr,
            engine.ws.stochDraftDistCount.devPtr, engine.ws.stochDraftDistIds.devPtr,
            engine.ws.stochDraftDistProbs.devPtr, engine.ws.stochDraftOverflow.devPtr,
            engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
            engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
            engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
            engine.ws.seenBitset.devPtr, engine.ws.stochDraftParamsBuf.devPtr,
            engine.ws.stochDraftRandUBuf.devPtr,
            hp.nVocab, bitsetWords, GpuCandMaxOut, StochDraftMaxDistOut,
            batchSize, kDraft, d, stream,
            baseCount = dRange.baseCount, tailStart = dRange.tailStart)
      finally:
        engine.curQsaMaxPos = 0
      let g = hippoStreamEndCapture(stream)
      engine.sparseBatchMtpStochDraftChainGraphExec[batchSize] = hippoGraphInstantiate(g)
      hippoGraphDestroy(g)
      engine.sparseBatchMtpStochDraftChainGraphReady[batchSize] = true
      engine.sparseBatchMtpStochDraftChainGraphLen[batchSize] = kDraft

proc ensureSeenBitsetMeta(engine: var HippoEngine, hp: HParams) =
  ## Ensure per-slot presence-penalty GPU bitset tracking arrays match engine.nSlots and hp.nVocab.
  let words = (max(hp.nVocab, 1) + 31) div 32
  if engine.seenBitsetWords != words or engine.slotSeenKnownCount.len != engine.nSlots:
    engine.seenBitsetWords = words
    engine.slotSeenTrackerPtr = newSeq[pointer](engine.nSlots)
    engine.slotSeenKnownCount = newSeq[int](engine.nSlots)
    for s in 0 ..< engine.nSlots:
      engine.slotSeenKnownCount[s] = -1

proc syncSeenBitsetsForSlots(engine: var HippoEngine, hp: HParams,
                             slots: openArray[int32],
                             samplings: openArray[SamplingParams],
                             trackers: openArray[ptr PenaltyTracker]) =
  ## Lazily synchronize GPU presence-penalty bitsets for any slot whose PenaltyTracker was reset or switched.
  ensureSeenBitsetMeta(engine, hp)
  let words = engine.seenBitsetWords
  let slotBytes = words * sizeof(uint32)
  let stream = engine.ws.stream
  var syncSlots: seq[cint]
  var syncOffs: seq[cint]
  var syncCnts: seq[cint]
  var syncToks: seq[cint]
  for j in 0 ..< slots.len:
    if samplings[j].presencePenalty <= 0.0'f32:
      continue
    let sl = int(slots[j])
    let tPtr = cast[pointer](trackers[j])
    let curLen = trackers[j][].counts.len
    if engine.slotSeenKnownCount[sl] == curLen and engine.slotSeenTrackerPtr[sl] == tPtr:
      continue
    let bsPtr = cast[pointer](cast[uint](engine.ws.seenBitset.devPtr) + uint(sl * slotBytes))
    hippoMemsetAsync(bsPtr, 0, slotBytes, stream)
    let off = syncToks.len
    var cnt = 0
    for tokId, c in trackers[j][].counts.pairs:
      if c > 0 and tokId >= 0'i32 and int(tokId) < hp.nVocab:
        syncToks.add(cint(tokId))
        inc cnt
    if cnt > 0:
      syncSlots.add(cint(sl))
      syncOffs.add(cint(off))
      syncCnts.add(cint(cnt))
    engine.slotSeenTrackerPtr[sl] = tPtr
    engine.slotSeenKnownCount[sl] = curLen
  if syncSlots.len > 0:
    let needBytes = syncToks.len * sizeof(cint)
    if engine.ws.seenSyncToksBuf.sizeBytes < needBytes:
      ensureGpuBuf(engine.ws.seenSyncToksBuf, needBytes)
    hippoMemcpy(engine.ws.seenSyncSlotBuf.devPtr, addr syncSlots[0],
                syncSlots.len * sizeof(cint), HippoMemcpyHostToDevice)
    hippoMemcpy(engine.ws.seenSyncOffBuf.devPtr, addr syncOffs[0],
                syncOffs.len * sizeof(cint), HippoMemcpyHostToDevice)
    hippoMemcpy(engine.ws.seenSyncCntBuf.devPtr, addr syncCnts[0],
                syncCnts.len * sizeof(cint), HippoMemcpyHostToDevice)
    hippoMemcpy(engine.ws.seenSyncToksBuf.devPtr, addr syncToks[0],
                needBytes, HippoMemcpyHostToDevice)
    gpuSeenBitsetSetBatch(engine.ws.seenBitset.devPtr, engine.ws.seenSyncSlotBuf.devPtr,
                          engine.ws.seenSyncOffBuf.devPtr, engine.ws.seenSyncCntBuf.devPtr,
                          engine.ws.seenSyncToksBuf.devPtr, words, syncSlots.len, stream)

proc updateSeenBitsetsEmitted(engine: var HippoEngine, hp: HParams,
                              slots: openArray[int32],
                              samplings: openArray[SamplingParams],
                              trackers: openArray[ptr PenaltyTracker],
                              emittedOut: openArray[seq[int32]]) =
  ## Incrementally mark Phase-C newly emitted tokens in GPU presence-penalty bitsets (pinned async H2D).
  if engine.seenBitsetWords <= 0 or engine.ws.seenBitset.devPtr == nil:
    return
  if engine.ws.stochDraftHostPinned.hostPtr == nil or engine.ws.stochDraftHostPinned.sizeBytes < StochHostTotalBytes:
    engine.ws.stochDraftHostPinned = allocPinnedHostBuf(StochHostTotalBytes, mapped = false)
  let pinBase = cast[uint](engine.ws.stochDraftHostPinned.hostPtr)
  let pinSlots = cast[ptr UncheckedArray[cint]](pinBase + uint(StochHostOffSyncSlots))
  let pinOffs = cast[ptr UncheckedArray[cint]](pinBase + uint(StochHostOffSyncOffs))
  let pinCnts = cast[ptr UncheckedArray[cint]](pinBase + uint(StochHostOffSyncCnts))
  let pinToks = cast[ptr UncheckedArray[cint]](pinBase + uint(StochHostOffSyncToks))
  let maxToks = GpuMaxBatchSlots * 32
  var nUpd = 0
  var tokCursor = 0
  for j in 0 ..< slots.len:
    if samplings[j].presencePenalty <= 0.0'f32:
      continue
    let sl = int(slots[j])
    if sl < 0 or sl >= engine.slotSeenKnownCount.len:
      continue
    if engine.slotSeenKnownCount[sl] < 0 or engine.slotSeenTrackerPtr[sl] != cast[pointer](trackers[j]):
      continue
    let startOff = tokCursor
    var cnt = 0
    for tok in emittedOut[j]:
      if tok >= 0'i32 and int(tok) < hp.nVocab and tokCursor < maxToks:
        pinToks[tokCursor] = cint(tok)
        inc tokCursor
        inc cnt
    if cnt > 0:
      pinSlots[nUpd] = cint(sl)
      pinOffs[nUpd] = cint(startOff)
      pinCnts[nUpd] = cint(cnt)
      inc nUpd
    engine.slotSeenKnownCount[sl] = trackers[j][].counts.len
  if nUpd > 0:
    let stream = engine.ws.stream
    hippoMemcpyAsync(engine.ws.seenSyncSlotBuf.devPtr, pinSlots,
                     nUpd * sizeof(cint), HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(engine.ws.seenSyncOffBuf.devPtr, pinOffs,
                     nUpd * sizeof(cint), HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(engine.ws.seenSyncCntBuf.devPtr, pinCnts,
                     nUpd * sizeof(cint), HippoMemcpyHostToDevice, stream)
    hippoMemcpyAsync(engine.ws.seenSyncToksBuf.devPtr, pinToks,
                     tokCursor * sizeof(cint), HippoMemcpyHostToDevice, stream)
    gpuSeenBitsetSetBatch(engine.ws.seenBitset.devPtr, engine.ws.seenSyncSlotBuf.devPtr,
                          engine.ws.seenSyncOffBuf.devPtr, engine.ws.seenSyncCntBuf.devPtr,
                          engine.ws.seenSyncToksBuf.devPtr, engine.seenBitsetWords, nUpd, stream)

proc forwardMtpStepBatchTimed*(engine: var HippoEngine, hp: HParams,
                               slots: openArray[int32],
                               lastTokens: openArray[int32],
                               nDrafts: int,
                               maxEmits: openArray[int],
                               stopTokenIds: openArray[int32],
                               samplings: openArray[SamplingParams],
                               trackers: openArray[ptr PenaltyTracker],
                               rngs: var seq[Rand],
                               emittedOut: var seq[seq[int32]],
                               acceptedOut, draftedOut: var seq[int],
                               gpuMs: var float64,
                               syncEnd = true) =
  ## Run one lossless batched MTP speculative decode step across B active slots (greedy, stochastic, or mixed).
  let batchSize = slots.len
  if batchSize <= 0 or batchSize != lastTokens.len or batchSize > GpuMaxBatchSlots:
    raise newException(ValueError, "invalid batch size for MTP decode: " & $batchSize)
  emittedOut = newSeq[seq[int32]](batchSize)
  acceptedOut = newSeq[int](batchSize)
  draftedOut = newSeq[int](batchSize)

  var anyMropeOff = false
  for sl in slots:
    let s = int(sl)
    if s >= 0 and s < engine.slotRopePosOffset.len and engine.slotRopePosOffset[s] != 0:
      anyMropeOff = true
      break
  if anyMropeOff:
    var totMs = 0.0
    for j in 0 ..< batchSize:
      let sl = int(slots[j])
      var gMs32 = 0.0'f32
      if isGreedy(samplings[j]):
        forwardMtpStepTimed(engine, hp, lastTokens[j], nDrafts, maxEmits[j], stopTokenIds,
                            emittedOut[j], acceptedOut[j], draftedOut[j], gMs32, slot = sl)
        for tok in emittedOut[j]:
          trackers[j][].recordToken(tok)
      else:
        forwardMtpStepStochasticTimed(engine, hp, lastTokens[j], nDrafts, maxEmits[j], stopTokenIds,
                                      trackers[j][], samplings[j], rngs[j],
                                      emittedOut[j], acceptedOut[j], draftedOut[j], gMs32, slot = sl)
      totMs += float64(gMs32)
    gpuMs = totMs
    return

  var startPos = newSeq[int](batchSize)
  var minCtxDrafts = nDrafts
  var maxNeedDrafts = 0
  var allGreedy = true
  for j in 0 ..< batchSize:
    let sl = int(slots[j])
    if sl < 0 or sl >= engine.nSlots:
      raise newException(ValueError, "invalid slot index: " & $sl)
    let p = engine.kv.slotCurLen[sl]
    if p >= engine.maxContextLen:
      raise newException(ValueError, "KV cache full on slot " & $sl)
    startPos[j] = p
    let ctxRoom = engine.maxContextLen - p - 1
    if ctxRoom < minCtxDrafts:
      minCtxDrafts = ctxRoom
    let needD = max(maxEmits[j] - 1, 0)
    if needD > maxNeedDrafts:
      maxNeedDrafts = needD
    if not isGreedy(samplings[j]):
      allGreedy = false

  var kDraft = min(nDrafts, min(minCtxDrafts, maxNeedDrafts))
  let stream = engine.ws.stream
  let hcDim = hp.hcMult * hp.nEmb
  let rowBytes = hcDim * sizeof(float32)

  # Fallback to plain 1-token batched decode (+ MTP KV sync) when context leaves no draft headroom.
  if kDraft <= 0 or not engine.weights.mtp.present:
    var gMs = 0.0
    if allGreedy:
      let (nt, stepMs) = forwardDecodeBatchGreedyTimed(engine, hp, slots, lastTokens)
      gMs = stepMs
      for j in 0 ..< batchSize:
        emittedOut[j].add(nt[j])
        trackers[j][].recordToken(nt[j])
    else:
      let (nt, stepMs) = forwardDecodeBatchSampledTimed(engine, hp, slots, lastTokens,
                                                        samplings, trackers, rngs)
      gMs = stepMs
      for j in 0 ..< batchSize:
        emittedOut[j].add(nt[j])
        trackers[j][].recordToken(nt[j])
    if engine.weights.mtp.present:
      var posC = newSeq[cint](batchSize)
      var slC = newSeq[cint](batchSize)
      for j in 0 ..< batchSize:
        let sl = int(slots[j])
        posC[j] = cint(startPos[j])
        slC[j] = cint(sl)
        let pendingPtr = cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(sl * rowBytes))
        let hInPtr = cast[pointer](cast[uint](engine.ws.mtpHIn.devPtr) + uint(j * rowBytes))
        let hcPtr = cast[pointer](cast[uint](engine.ws.hcState.devPtr) + uint(j * rowBytes))
        hippoMemcpyAsync(hInPtr, pendingPtr, rowBytes, HippoMemcpyDeviceToDevice, stream)
        hippoMemcpyAsync(pendingPtr, hcPtr, rowBytes, HippoMemcpyDeviceToDevice, stream)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, unsafeAddr lastTokens[0],
                       batchSize * sizeof(int32), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr posC[0],
                       batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr slC[0],
                       batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
      runMtpForwardBody(engine, hp, engine.ws.mtpHIn.devPtr, seqLen = batchSize, startPos = 0,
                        wantLogits = false, useDevPos = false, isBatch = true)
      hippoStreamSynchronize(stream)
      for j in 0 ..< batchSize:
        let sl = int(slots[j])
        if sl < engine.slotMtpValidLen.len:
          engine.slotMtpValidLen[sl] = engine.kv.slotCurLen[sl]
        if sl == 0:
          engine.mtpValidLen = engine.kv.curLen
    gpuMs = gMs
    return

  let verifyMax = kDraft + 1
  let totalMax = batchSize * verifyMax
  let oldScratchPtr = engine.ws.scratch0.devPtr
  let oldAct0Ptr = engine.ws.act0.devPtr
  let oldQsaPoolPtr = engine.ws.qsaPoolK.devPtr
  let oldHcStatePtr = engine.ws.hcState.devPtr
  let oldMtpHInPtr = engine.ws.mtpHIn.devPtr
  let oldSeenBitsetPtr = engine.ws.seenBitset.devPtr
  initWorkspace(engine.ws, hp, totalMax, engine.maxContextLen, nSlots = engine.nSlots,
                maxLogitsRows = totalMax)
  if engine.ws.scratch0.devPtr != oldScratchPtr or engine.ws.act0.devPtr != oldAct0Ptr or
     engine.ws.qsaPoolK.devPtr != oldQsaPoolPtr or engine.ws.hcState.devPtr != oldHcStatePtr or
     engine.ws.mtpHIn.devPtr != oldMtpHInPtr or engine.ws.seenBitset.devPtr != oldSeenBitsetPtr:
    invalidateDecodeGraph(engine)
  ensureMtpSnapshots(engine, hp, kDraft)
  ensureDraftLmHead(engine, hp)

  let minProb = mtpEarlyStopMinProb()
  let stochMinProb = stochMtpEarlyStopMinProb()
  let dVocabBatch = if engine.weights.draftVocab > 0: engine.weights.draftVocab else: hp.nVocab
  let draftRange = draftLogitRange(engine, hp, batchSize)
  let hasBatchDraftHead = allGreedy and engine.weights.draftOutputBuf.devPtr != nil and
                          engine.ws.act0.sizeBytes >= draftLmHeadBatchScratchBytes(dVocabBatch, batchSize)
  let useEarlyStop = hasBatchDraftHead and minProb > 0.0'f32 and kDraft >= 2
  let useStochEarlyStop = (not allGreedy) and batchSize == 1 and stochMinProb > 0.0'f32 and kDraft >= 2
  var draftChainUniformSparse = false
  var canUseGreedyDraftChain = false
  var canUseStochDraftChain = false

  when UseGpuGraph:
    var maxStartPos = 0
    for j in 0 ..< batchSize:
      if startPos[j] > maxStartPos:
        maxStartPos = startPos[j]
    let draftAnySparseEnd = hp.arch == "qwen4exp" and hp.indexerTopK > 0 and
                            (maxStartPos + kDraft) > hp.indexerTopK
    let draftAnySparseStart = hp.arch == "qwen4exp" and hp.indexerTopK > 0 and
                              (maxStartPos + 1) > hp.indexerTopK
    let verifyAnySparse = hp.arch == "qwen4exp" and hp.indexerTopK > 0 and
                          (maxStartPos + verifyMax) > hp.indexerTopK
    let sparseBucket = if draftAnySparseEnd or verifyAnySparse:
                         ensureSparseQsaGraphBucket(engine, maxStartPos + verifyMax)
                       else: 0
    canUseGreedyDraftChain = allGreedy and (not useEarlyStop) and kDraft == nDrafts and kDraft <= 16 and
                             (draftAnySparseStart == draftAnySparseEnd)
    let stochChainEnv = getEnv("HIPPO_LEAP_STOCH_DRAFT_CHAIN", "1").strip().toLowerAscii()
    if (not allGreedy) and (not useStochEarlyStop) and stochChainEnv notin ["0", "false", "off", "no"] and
       kDraft == nDrafts and kDraft <= 16 and (draftAnySparseStart == draftAnySparseEnd) and
       engine.ws.seenBitset.devPtr != nil:
      var stochOk = true
      for j in 0 ..< batchSize:
        let sp = samplings[j]
        if not isGreedy(sp):
          if not (sp.temperature > 0.0'f32 and sp.repeatPenalty == 1.0'f32 and
                  sp.presencePenalty >= 0.0'f32 and sp.frequencyPenalty == 0.0'f32 and
                  sp.dryMultiplier <= 0.0'f32 and sp.penaltyLastN == 0 and
                  sp.topK <= StochDraftMaxDistOut):
            stochOk = false
            break
      canUseStochDraftChain = stochOk
    draftChainUniformSparse = draftAnySparseStart
    if canUseGreedyDraftChain:
      ensureBatchMtpDraftChainGraph(engine, hp, batchSize, kDraft,
                                    useSparse = draftChainUniformSparse,
                                    bucketPos = sparseBucket)
    elif canUseStochDraftChain:
      ensureBatchMtpStochDraftChainGraph(engine, hp, batchSize, kDraft,
                                         useSparse = draftChainUniformSparse,
                                         bucketPos = sparseBucket)
    else:
      if not draftAnySparseStart:
        ensureBatchMtpDraftGraph(engine, hp, batchSize, useSparse = false, allGreedy = allGreedy)
      if draftAnySparseEnd:
        ensureBatchMtpDraftGraph(engine, hp, batchSize, useSparse = true, allGreedy = allGreedy,
                                 bucketPos = sparseBucket)
    if not stageProfActive():
      if useEarlyStop or useStochEarlyStop:
        for vLen in 2 .. min(verifyMax, MaxMtpVerifyGraphLen):
          ensureBatchMtpVerifyGraph(engine, hp, batchSize, vLen, useSparse = verifyAnySparse,
                                    allGreedy = allGreedy, bucketPos = sparseBucket)
      elif verifyMax <= MaxMtpVerifyGraphLen:
        ensureBatchMtpVerifyGraph(engine, hp, batchSize, verifyMax, useSparse = verifyAnySparse,
                                  allGreedy = allGreedy, bucketPos = sparseBucket)

  hippoEventRecord(engine.ws.benchStartEvt, stream)
  let profStarted = stageProfBeginStep(pbDecode, batchSize)
  defer: stageProfEndStep(stream, profStarted)
  when defined(profileMtp):
    let evBatchDraftEnd = hippoEventCreate()
    let evBatchVerifyEnd = hippoEventCreate()
    let evBatchExtractEnd = hippoEventCreate()
    var profDraftGraphHits = 0
    var profVerifyGraphHit = false
  for j in 0 ..< batchSize:
    let sl = int(slots[j])
    let srcPtr = cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(sl * rowBytes))
    let dstPtr = cast[pointer](cast[uint](engine.ws.mtpDraftH.devPtr) + uint(j * rowBytes))
    hippoMemcpyAsync(dstPtr, srcPtr, rowBytes, HippoMemcpyDeviceToDevice, stream)

  var drafts = newSeq[seq[int32]](batchSize)
  var draftDists = newSeq[seq[seq[LogitCandidate]]](batchSize)
  var draftAdded: array[GpuMaxBatchSlots, array[16, int32]]
  var draftAddedLen: array[GpuMaxBatchSlots, int]
  var curToks = newSeq[int32](batchSize)
  var slotStopDraft = newSeq[bool](batchSize)
  var draftNeedDist = newSeq[bool](batchSize)
  var cumProbs = newSeq[float32](batchSize)
  for j in 0 ..< batchSize:
    drafts[j] = newSeq[int32](kDraft)
    if not isGreedy(samplings[j]):
      draftDists[j] = newSeq[seq[LogitCandidate]](kDraft)
      draftNeedDist[j] = true
    curToks[j] = lastTokens[j]
    slotStopDraft[j] = maxEmits[j] <= 1
    cumProbs[j] = 1.0'f32

  var draftPos = newSeq[cint](batchSize)
  var draftSlotsC = newSeq[cint](batchSize)
  for j in 0 ..< batchSize:
    draftSlotsC[j] = cint(slots[j])
  var argmaxDraftHost = newSeq[cint](batchSize)
  var draftPairHost = newSeq[uint32](2 * batchSize)
  var draftRowBuf: seq[float32]
  var actualDrafts = 0

  var draftCandBatch: AdaptiveCandBatch
  if not allGreedy:
    draftCandBatch = prepareAdaptiveCandidatesParams(engine, batchSize, draftNeedDist, samplings,
                                                     forceUploadMaxD = true)

  var ranDraftChain = false
  when UseGpuGraph:
    if canUseGreedyDraftChain:
      let chainReady = if draftChainUniformSparse:
        engine.sparseBatchMtpDraftChainGraphReady[batchSize] and
        engine.sparseBatchMtpDraftChainGraphLen[batchSize] == kDraft
      else:
        engine.batchMtpDraftChainGraphReady[batchSize] and
        engine.batchMtpDraftChainGraphLen[batchSize] == kDraft
      if chainReady:
        for j in 0 ..< batchSize:
          draftPos[j] = cint(startPos[j])
        hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr curToks[0],
                         batchSize * sizeof(int32), HippoMemcpyHostToDevice, stream)
        hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr draftPos[0],
                         batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
        hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr draftSlotsC[0],
                         batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
        withStageOpaque(psMtpDraft, stream):
          if draftChainUniformSparse:
            hippoGraphLaunch(engine.sparseBatchMtpDraftChainGraphExec[batchSize], stream)
          else:
            hippoGraphLaunch(engine.batchMtpDraftChainGraphExec[batchSize], stream)
        var flatDrafts = newSeq[int32](batchSize * kDraft)
        hippoMemcpyAsync(addr flatDrafts[0], engine.ws.mtpDraftToks.devPtr,
                         batchSize * kDraft * sizeof(int32), HippoMemcpyDeviceToHost, stream)
        hippoStreamSynchronize(stream)
        when defined(profileMtp):
          profDraftGraphHits += kDraft
        for d in 0 ..< kDraft:
          for j in 0 ..< batchSize:
            let tok = flatDrafts[j * kDraft + d]
            drafts[j][d] = tok
            if tok in stopTokenIds or (d + 1) >= (maxEmits[j] - 1):
              slotStopDraft[j] = true
          actualDrafts = d + 1
          var allStopped = true
          for j in 0 ..< batchSize:
            if not slotStopDraft[j]:
              allStopped = false
              break
          if allStopped:
            break
        ranDraftChain = true
    elif canUseStochDraftChain and draftCandBatch.canGpu:
      let chainReady = if draftChainUniformSparse:
        engine.sparseBatchMtpStochDraftChainGraphReady[batchSize] and
        engine.sparseBatchMtpStochDraftChainGraphLen[batchSize] == kDraft
      else:
        engine.batchMtpStochDraftChainGraphReady[batchSize] and
        engine.batchMtpStochDraftChainGraphLen[batchSize] == kDraft
      if chainReady:
        syncSeenBitsetsForSlots(engine, hp, slots, samplings, trackers)
        if engine.ws.stochDraftHostPinned.hostPtr == nil or
           engine.ws.stochDraftHostPinned.sizeBytes < StochHostTotalBytes:
          engine.ws.stochDraftHostPinned = allocPinnedHostBuf(StochHostTotalBytes, mapped = false)
        let pinBase = cast[uint](engine.ws.stochDraftHostPinned.hostPtr)
        let paramsPin = cast[ptr UncheckedArray[float32]](pinBase + uint(StochHostOffParams))
        let randUPin = cast[ptr UncheckedArray[float32]](pinBase + uint(StochHostOffRandU))
        let draftToksPin = cast[ptr UncheckedArray[cint]](pinBase + uint(StochHostOffDraftToks))
        let overflowPin = cast[ptr UncheckedArray[int32]](pinBase + uint(StochHostOffOverflow))
        let distCountPin = cast[ptr UncheckedArray[int32]](pinBase + uint(StochHostOffDistCount))
        let distIdsPin = cast[ptr UncheckedArray[int32]](pinBase + uint(StochHostOffDistIds))
        let distProbsPin = cast[ptr UncheckedArray[float32]](pinBase + uint(StochHostOffDistProbs))
        let savedRngs = rngs
        for j in 0 ..< batchSize:
          draftPos[j] = cint(startPos[j])
          let sp = samplings[j]
          let pb = j * StochDraftParamStride
          if isGreedy(sp):
            paramsPin[pb] = 0.0'f32
            paramsPin[pb + 1] = 1.0'f32
            paramsPin[pb + 2] = 0.0'f32
            paramsPin[pb + 3] = 0.0'f32
            paramsPin[pb + 4] = 0.0'f32
            for d in 0 ..< kDraft:
              randUPin[j * kDraft + d] = 0.0'f32
          else:
            paramsPin[pb] = sp.temperature
            paramsPin[pb + 1] = sp.topP
            paramsPin[pb + 2] = computeLogitDeltaCutoff(sp)
            paramsPin[pb + 3] = sp.presencePenalty
            paramsPin[pb + 4] = float32(sp.topK)
            for d in 0 ..< kDraft:
              randUPin[j * kDraft + d] = float32(rngs[j].rand(1.0))
        hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr curToks[0],
                         batchSize * sizeof(int32), HippoMemcpyHostToDevice, stream)
        hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr draftPos[0],
                         batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
        hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr draftSlotsC[0],
                         batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
        hippoMemcpyAsync(engine.ws.stochDraftParamsBuf.devPtr, paramsPin,
                         batchSize * StochDraftParamStride * sizeof(float32),
                         HippoMemcpyHostToDevice, stream)
        hippoMemcpyAsync(engine.ws.stochDraftRandUBuf.devPtr, randUPin,
                         batchSize * kDraft * sizeof(float32),
                         HippoMemcpyHostToDevice, stream)
        withStageOpaque(psMtpDraft, stream):
          if draftChainUniformSparse:
            hippoGraphLaunch(engine.sparseBatchMtpStochDraftChainGraphExec[batchSize], stream)
          else:
            hippoGraphLaunch(engine.batchMtpStochDraftChainGraphExec[batchSize], stream)
        let totalDraftSlots = batchSize * kDraft
        hippoMemcpyAsync(draftToksPin, engine.ws.mtpDraftToks.devPtr,
                         totalDraftSlots * sizeof(cint), HippoMemcpyDeviceToHost, stream)
        hippoMemcpyAsync(overflowPin, engine.ws.stochDraftOverflow.devPtr,
                         batchSize * sizeof(int32), HippoMemcpyDeviceToHost, stream)
        hippoMemcpyAsync(distCountPin, engine.ws.stochDraftDistCount.devPtr,
                         totalDraftSlots * sizeof(int32), HippoMemcpyDeviceToHost, stream)
        hippoMemcpyAsync(distIdsPin, engine.ws.stochDraftDistIds.devPtr,
                         totalDraftSlots * StochDraftMaxDistOut * sizeof(int32),
                         HippoMemcpyDeviceToHost, stream)
        hippoMemcpyAsync(distProbsPin, engine.ws.stochDraftDistProbs.devPtr,
                         totalDraftSlots * StochDraftMaxDistOut * sizeof(float32),
                         HippoMemcpyDeviceToHost, stream)
        hippoStreamSynchronize(stream)
        var anyOv = false
        for j in 0 ..< batchSize:
          if overflowPin[j] != 0'i32:
            anyOv = true
            break
        if not anyOv:
          when defined(profileMtp):
            profDraftGraphHits += kDraft
          for d in 0 ..< kDraft:
            for j in 0 ..< batchSize:
              let dsIdx = j * kDraft + d
              let tok = int32(draftToksPin[dsIdx])
              drafts[j][d] = tok
              if not isGreedy(samplings[j]):
                let dc = int(distCountPin[dsIdx])
                let dBase = dsIdx * StochDraftMaxDistOut
                var qDist = newSeq[LogitCandidate](dc)
                for k in 0 ..< dc:
                  qDist[k] = LogitCandidate(id: distIdsPin[dBase + k], logit: 0.0'f32, prob: distProbsPin[dBase + k])
                draftDists[j][d] = qDist
              if tok in stopTokenIds or (d + 1) >= (maxEmits[j] - 1):
                slotStopDraft[j] = true
            actualDrafts = d + 1
            var allStopped = true
            for j in 0 ..< batchSize:
              if not slotStopDraft[j]:
                allStopped = false
                break
            if allStopped:
              break
          ranDraftChain = true
        else:
          rngs = savedRngs
          for j in 0 ..< batchSize:
            let sl = int(slots[j])
            let srcPtr = cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(sl * rowBytes))
            let dstPtr = cast[pointer](cast[uint](engine.ws.mtpDraftH.devPtr) + uint(j * rowBytes))
            hippoMemcpyAsync(dstPtr, srcPtr, rowBytes, HippoMemcpyDeviceToDevice, stream)

  if not ranDraftChain:
    for d in 0 ..< kDraft:
      var maxDraftPos = 0
      for j in 0 ..< batchSize:
        let p = startPos[j] + d
        draftPos[j] = cint(p)
        if p > maxDraftPos:
          maxDraftPos = p
      let anySparseDraft = batchHasSparseQsa(hp, draftPos)
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr curToks[0],
                       batchSize * sizeof(int32), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr draftPos[0],
                       batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr draftSlotsC[0],
                       batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)

      var launchedDraftGraph = false
      when UseGpuGraph:
        if anySparseDraft:
          if engine.sparseBatchMtpDraftGraphReady[batchSize] and
             engine.sparseBatchMtpDraftGraphGreedy[batchSize] == allGreedy and
             engine.sparseQsaGraphBucketPos >= maxDraftPos + 1:
            withStageOpaque(psMtpDraft, stream):
              hippoGraphLaunch(engine.sparseBatchMtpDraftGraphExec[batchSize], stream)
            launchedDraftGraph = true
        elif engine.batchMtpDraftGraphReady[batchSize] and
             engine.batchMtpDraftGraphGreedy[batchSize] == allGreedy:
          withStageOpaque(psMtpDraft, stream):
            hippoGraphLaunch(engine.batchMtpDraftGraphExec[batchSize], stream)
          launchedDraftGraph = true
      when defined(profileMtp):
        if launchedDraftGraph:
          inc profDraftGraphHits
      if not launchedDraftGraph:
        engine.curQsaMaxPos = if anySparseDraft: maxDraftPos + 1 else: 0
        try:
          runMtpForwardBody(engine, hp, engine.ws.mtpDraftH.devPtr, seqLen = batchSize, startPos = 0,
                            wantLogits = true, useDevPos = false, useSparse = anySparseDraft,
                            useDraftArgmax = allGreedy, isBatch = true)
        finally:
          engine.curQsaMaxPos = 0
        if d + 1 < kDraft:
          hippoMemcpyAsync(engine.ws.mtpDraftH.devPtr, engine.ws.hcState.devPtr,
                           batchSize * rowBytes, HippoMemcpyDeviceToDevice, stream)
        if (not allGreedy) and draftCandBatch.canGpu:
          gpuExtractAdaptiveCandidatesBatch(
            engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
            engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
            engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
            engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
            engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
            engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
            draftRange.nRows, batchSize, GpuCandMaxOut, stream,
            baseCount = draftRange.baseCount, tailStart = draftRange.tailStart)
      if allGreedy:
        if useEarlyStop:
          hippoMemcpyAsync(addr draftPairHost[0], engine.ws.argmaxResult.devPtr,
                           2 * batchSize * sizeof(uint32), HippoMemcpyDeviceToHost, stream)
          hippoStreamSynchronize(stream)
          for j in 0 ..< batchSize:
            let tok = cast[int32](draftPairHost[j])
            drafts[j][d] = tok
            curToks[j] = tok
            if tok in stopTokenIds or (d + 1) >= (maxEmits[j] - 1):
              slotStopDraft[j] = true
            elif d + 1 < kDraft:
              let margin = cast[float32](draftPairHost[batchSize + j])
              cumProbs[j] = cumProbs[j] / (1.0'f32 + exp(-margin))
              if cumProbs[j] < minProb:
                slotStopDraft[j] = true
        else:
          hippoMemcpyAsync(addr argmaxDraftHost[0], engine.ws.argmaxResult.devPtr,
                           batchSize * sizeof(cint), HippoMemcpyDeviceToHost, stream)
          hippoStreamSynchronize(stream)
          for j in 0 ..< batchSize:
            let tok = int32(argmaxDraftHost[j])
            drafts[j][d] = tok
            curToks[j] = tok
            if tok in stopTokenIds or (d + 1) >= (maxEmits[j] - 1):
              slotStopDraft[j] = true
      else:
        hippoMemcpyAsync(addr argmaxDraftHost[0], engine.ws.argmaxResult.devPtr,
                         batchSize * sizeof(cint), HippoMemcpyDeviceToHost, stream)
        finishAdaptiveCandidatesD2H(engine, draftCandBatch)
        for j in 0 ..< batchSize:
          let tok = if isGreedy(samplings[j]):
            let rawId = int(argmaxDraftHost[j])
            int32(if rawId >= draftRange.baseCount: draftRange.tailStart + (rawId - draftRange.baseCount) else: rawId)
          else:
            let qDist = buildDistFromAdaptiveRow(
              engine, hp, draftCandBatch, j, trackers[j][], samplings[j], draftRowBuf,
              draftAdded[j].toOpenArray(0, draftAddedLen[j] - 1),
              logitRows = draftRange.nRows, baseCount = draftRange.baseCount, tailStart = draftRange.tailStart)
            draftDists[j][d] = qDist
            let t = sampleFromDistribution(qDist, rngs[j])
            if draftAddedLen[j] < draftAdded[j].len:
              draftAdded[j][draftAddedLen[j]] = t
              inc draftAddedLen[j]
            t
          drafts[j][d] = tok
          curToks[j] = tok
          if tok in stopTokenIds or (d + 1) >= (maxEmits[j] - 1):
            slotStopDraft[j] = true
          elif useStochEarlyStop and (not isGreedy(samplings[j])) and d + 1 < kDraft:
            var pTok = 0.0'f32
            for c in draftDists[j][d]:
              if c.id == tok:
                pTok = c.prob
                break
            cumProbs[j] *= pTok
            if cumProbs[j] < stochMinProb:
              slotStopDraft[j] = true
      actualDrafts = d + 1
      var allStopped = true
      for j in 0 ..< batchSize:
        if not slotStopDraft[j]:
          allStopped = false
          break
      if allStopped:
        break
  when defined(profileMtp):
    hippoEventRecord(evBatchDraftEnd, stream)

  # Phase B: Verify all B * (actualDrafts + 1) tokens in one batched main-trunk pass.
  let verifyLen = actualDrafts + 1
  let totalToks = batchSize * verifyLen
  var verifyToks = newSeq[int32](totalToks)
  var vPos = newSeq[cint](totalToks)
  var vSlots = newSeq[cint](totalToks)
  var vSlotIds = newSeq[cint](batchSize)
  var vRecParity = newSeq[cint](batchSize)
  var vPendingReplay = newSeq[cint](batchSize)
  var anyPending = false
  for j in 0 ..< batchSize:
    let sl = cint(slots[j])
    vSlotIds[j] = sl
    vRecParity[j] = if int(sl) < engine.ssm.recSlotParity.len: cint(engine.ssm.recSlotParity[int(sl)]) else: 0'i32
    let pVal = if int(sl) < engine.ssm.recSlotPendingReplay.len: cint(engine.ssm.recSlotPendingReplay[int(sl)]) else: 0'i32
    vPendingReplay[j] = pVal
    if pVal > 0'i32:
      anyPending = true
    let base = j * verifyLen
    verifyToks[base] = lastTokens[j]
    vPos[base] = cint(startPos[j])
    vSlots[base] = sl
    for d in 0 ..< actualDrafts:
      verifyToks[base + d + 1] = drafts[j][d]
      vPos[base + d + 1] = cint(startPos[j] + d + 1)
      vSlots[base + d + 1] = sl

  let anySparseVerify = batchHasSparseQsa(hp, vPos)
  var maxVerifyPos = 0
  for p in vPos:
    if int(p) > maxVerifyPos:
      maxVerifyPos = int(p)
  hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr verifyToks[0],
                   totalToks * sizeof(int32), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr vPos[0],
                   totalToks * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr vSlots[0],
                   totalToks * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchSlotIdBuf.devPtr, addr vSlotIds[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  hippoMemcpyAsync(engine.ws.batchRecParityBuf.devPtr, addr vRecParity[0],
                   batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  if useDeltaNetSnap0Replay(hp) or anyPending:
    hippoMemcpyAsync(engine.ws.batchPendingReplayBuf.devPtr, addr vPendingReplay[0],
                     batchSize * sizeof(cint), HippoMemcpyHostToDevice, stream)
  if hp.arch == "qwen4exp":
    withStage(psPle, stream):
      pleLookupAndUploadBatchMtp(engine, hp, slots, verifyToks, verifyLen)

  var verifyCandBatch: AdaptiveCandBatch
  var rawVerifyRow: seq[float32]
  if not allGreedy:
    var rowNeedDist = newSeq[bool](totalToks)
    var rowSamplings = newSeq[SamplingParams](totalToks)
    for j in 0 ..< batchSize:
      if not isGreedy(samplings[j]):
        let sp = samplings[j]
        for v in 0 ..< verifyLen:
          let r = j * verifyLen + v
          rowNeedDist[r] = true
          rowSamplings[r] = sp
    verifyCandBatch = prepareAdaptiveCandidatesParams(engine, totalToks, rowNeedDist, rowSamplings,
                                                      forceUploadMaxD = true)

  var launchedVerifyGraph = false
  when UseGpuGraph:
    if (not stageProfActive()) and verifyLen >= 2 and verifyLen <= MaxMtpVerifyGraphLen:
      if anySparseVerify:
        if engine.sparseBatchMtpVerifyGraphReady[batchSize][verifyLen] and
           engine.sparseBatchMtpVerifyGraphGreedy[batchSize][verifyLen] == allGreedy and
           engine.sparseQsaGraphBucketPos >= maxVerifyPos + 1:
          hippoGraphLaunch(engine.sparseBatchMtpVerifyGraphExec[batchSize][verifyLen], stream)
          launchedVerifyGraph = true
      elif engine.batchMtpVerifyGraphReady[batchSize][verifyLen] and
           engine.batchMtpVerifyGraphGreedy[batchSize][verifyLen] == allGreedy:
        hippoGraphLaunch(engine.batchMtpVerifyGraphExec[batchSize][verifyLen], stream)
        launchedVerifyGraph = true
  when defined(profileMtp):
    profVerifyGraphHit = launchedVerifyGraph
  if not launchedVerifyGraph:
    engine.ssm.batchHasPendingReplay = anyPending
    engine.curQsaMaxPos = if anySparseVerify: maxVerifyPos + 1 else: 0
    try:
      if allGreedy:
        forwardGpuBody(engine, hp, totalToks, startPos = 0, useDevPos = false,
                       allTokenLogits = true, saveSsmSnap = true, useSparse = anySparseVerify,
                       isBatch = true, batchVerifyLen = verifyLen,
                       greedyArgmaxOut = engine.ws.argmaxResult.devPtr)
      else:
        forwardGpuBody(engine, hp, totalToks, startPos = 0, useDevPos = false,
                       allTokenLogits = true, saveSsmSnap = true, useSparse = anySparseVerify,
                       isBatch = true, batchVerifyLen = verifyLen)
        withStage(psLmHead, stream):
          gpuArgmaxBatch(engine.ws.argmaxResult.devPtr, engine.ws.act0.devPtr,
                         hp.nVocab, totalToks, stream,
                         scratchBuf = engine.ws.argmaxPartBuf.devPtr)
    finally:
      engine.curQsaMaxPos = 0
  if (not allGreedy) and (not launchedVerifyGraph or totalToks > GpuCandMaxBatch) and verifyCandBatch.canGpu:
    withStage(psLmHead, stream):
      gpuExtractAdaptiveCandidatesBatch(
        engine.ws.candCounts.devPtr, engine.ws.candIds.devPtr, engine.ws.candVals.devPtr,
        engine.ws.candChosenDelta.devPtr, engine.ws.candTotalZ.devPtr,
        engine.ws.candHist.devPtr, engine.ws.candBlockZ.devPtr,
        engine.ws.candWantMin.devPtr, engine.ws.candExtraDelta.devPtr,
        engine.ws.candMaxDelta.devPtr, engine.ws.candInvTemp.devPtr,
        engine.ws.act0.devPtr, engine.ws.argmaxResult.devPtr,
        hp.nVocab, totalToks, GpuCandMaxOut, stream)

  when defined(profileMtp):
    hippoEventRecord(evBatchVerifyEnd, stream)
  let doSyncEnd = when defined(profileMtp): true else: syncEnd
  if not doSyncEnd:
    hippoEventRecord(engine.ws.benchEndEvt, stream)
  var targetPreds = newSeq[cint](totalToks)
  hippoMemcpyAsync(addr targetPreds[0], engine.ws.argmaxResult.devPtr,
                   totalToks * sizeof(cint), HippoMemcpyDeviceToHost, stream)

  if allGreedy:
    hippoStreamSynchronize(stream)
  else:
    finishAdaptiveCandidatesD2H(engine, verifyCandBatch)
  if not doSyncEnd:
    gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
  when defined(profileMtp):
    hippoEventRecord(evBatchExtractEnd, stream)

  # Phase C: Per-slot lossless acceptance and exact state commit/rollback.
  var nAccs = newSeq[int](batchSize)
  var rejSlots: seq[cint]
  var rejSnaps: seq[cint]
  for j in 0 ..< batchSize:
    let sl = int(slots[j])
    let base = j * verifyLen
    let maxE = max(maxEmits[j], 1)
    let slotDraftCap = min(actualDrafts, maxE - 1)
    draftedOut[j] = slotDraftCap
    var nAcc = 0

    if isGreedy(samplings[j]):
      var hitStop = false
      while nAcc < slotDraftCap and int32(targetPreds[base + nAcc]) == drafts[j][nAcc]:
        let tok = drafts[j][nAcc]
        emittedOut[j].add(tok)
        trackers[j][].recordToken(tok)
        inc nAcc
        if tok in stopTokenIds:
          hitStop = true
          break
      if not hitStop:
        let bonusTok = int32(targetPreds[base + nAcc])
        emittedOut[j].add(bonusTok)
        trackers[j][].recordToken(bonusTok)
    else:
      let sp = samplings[j]
      var rejected = false
      var hitStop = false
      for v in 0 ..< slotDraftCap:
        let r = base + v
        let pDist = buildDistFromAdaptiveRow(engine, hp, verifyCandBatch, r, trackers[j][], sp, rawVerifyRow)
        let (acc, tok) = speculativeSampleStep(drafts[j][v], draftDists[j][v], pDist, rngs[j])
        emittedOut[j].add(tok)
        trackers[j][].recordToken(tok)
        if acc:
          inc nAcc
          if tok in stopTokenIds:
            hitStop = true
            break
        else:
          rejected = true
          break
      if not rejected and not hitStop:
        let r = base + nAcc
        let bonusDist = buildDistFromAdaptiveRow(engine, hp, verifyCandBatch, r, trackers[j][], sp, rawVerifyRow)
        let bonusTok = sampleFromDistribution(bonusDist, rngs[j])
        emittedOut[j].add(bonusTok)
        trackers[j][].recordToken(bonusTok)

    acceptedOut[j] = nAcc
    nAccs[j] = nAcc
    let newLen = startPos[j] + nAcc + 1
    engine.kv.slotCurLen[sl] = newLen
    for v in 0 .. nAcc:
      engine.slotCachedTokens[sl].add(verifyToks[base + v])
      if hp.arch == "qwen4exp":
        engine.slotPrevTokens[sl].add(verifyToks[base + v])
    if sl == 0:
      engine.kv.curLen = newLen
      for v in 0 .. nAcc:
        engine.cachedTokens.add(verifyToks[base + v])
        if hp.arch == "qwen4exp":
          engine.prevTokens.add(verifyToks[base + v])
    if nAcc < actualDrafts:
      rejSlots.add(cint(sl))
      rejSnaps.add(cint(nAcc))
    else:
      commitSsmState(engine, hp, slot = sl)

  if rejSlots.len > 0:
    rollbackSsmStateBatchLazy(engine, hp, rejSlots, rejSnaps, verifyLen)
  if not allGreedy:
    updateSeenBitsetsEmitted(engine, hp, slots, samplings, trackers, emittedOut)

  # Phase D: Save true trunk hidden state per slot and refresh MTP KV for all accepted drafts in one batch.
  var catchupToks: seq[int32]
  var catchupPos: seq[cint]
  var catchupSlots: seq[cint]
  var catchupCount = 0
  for j in 0 ..< batchSize:
    let sl = int(slots[j])
    let base = j * verifyLen
    let nAcc = nAccs[j]
    let accHcPtr = cast[pointer](cast[uint](engine.ws.hcState.devPtr) + uint((base + nAcc) * rowBytes))
    let pendingPtr = cast[pointer](cast[uint](engine.ws.mtpPendingH.devPtr) + uint(sl * rowBytes))
    hippoMemcpyAsync(pendingPtr, accHcPtr, rowBytes, HippoMemcpyDeviceToDevice, stream)
    if nAcc > 0:
      let srcHc = cast[pointer](cast[uint](engine.ws.hcState.devPtr) + uint(base * rowBytes))
      let dstHIn = cast[pointer](cast[uint](engine.ws.mtpHIn.devPtr) + uint(catchupCount * rowBytes))
      hippoMemcpyAsync(dstHIn, srcHc, nAcc * rowBytes, HippoMemcpyDeviceToDevice, stream)
      for v in 0 ..< nAcc:
        catchupToks.add(drafts[j][v])
        catchupPos.add(cint(startPos[j] + 1 + v))
        catchupSlots.add(cint(sl))
      catchupCount += nAcc

  if catchupCount > 0:
    if catchupCount <= 64:
      if engine.ws.catchupHostPinned.hostPtr == nil or engine.ws.catchupHostPinned.sizeBytes < CatchupHostPinnedBytes:
        engine.ws.catchupHostPinned = allocPinnedHostBuf(CatchupHostPinnedBytes, mapped = false)
      let pinBase = cast[uint](engine.ws.catchupHostPinned.hostPtr)
      let tokPin = cast[ptr UncheckedArray[int32]](pinBase + 64'u)
      let posPin = cast[ptr UncheckedArray[cint]](pinBase + 320'u)
      let slPin = cast[ptr UncheckedArray[cint]](pinBase + 576'u)
      for ci in 0 ..< catchupCount:
        tokPin[ci] = catchupToks[ci]
        posPin[ci] = catchupPos[ci]
        slPin[ci] = catchupSlots[ci]
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, tokPin,
                       catchupCount * sizeof(int32), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, posPin,
                       catchupCount * sizeof(cint), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, slPin,
                       catchupCount * sizeof(cint), HippoMemcpyHostToDevice, stream)
    else:
      hippoMemcpyAsync(engine.ws.tokenIdBuf.devPtr, addr catchupToks[0],
                       catchupCount * sizeof(int32), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.batchPosBuf.devPtr, addr catchupPos[0],
                       catchupCount * sizeof(cint), HippoMemcpyHostToDevice, stream)
      hippoMemcpyAsync(engine.ws.batchSlotBuf.devPtr, addr catchupSlots[0],
                       catchupCount * sizeof(cint), HippoMemcpyHostToDevice, stream)
    var launchedCatchupGraph = false
    when UseGpuGraph:
      if (not stageProfActive()) and catchupCount <= MaxMtpCatchupGraphLen:
        ensureBatchMtpCatchupGraph(engine, hp, catchupCount)
        if engine.batchMtpCatchupGraphReady[catchupCount]:
          hippoGraphLaunch(engine.batchMtpCatchupGraphExec[catchupCount], stream)
          launchedCatchupGraph = true
    if not launchedCatchupGraph:
      runMtpForwardBody(engine, hp, engine.ws.mtpHIn.devPtr, seqLen = catchupCount, startPos = 0,
                        wantLogits = false, useDevPos = false, isBatch = true, multiTokPerSlot = true)

  if stageProfActive():
    var totEmitted = 0
    for j in 0 ..< batchSize:
      totEmitted += emittedOut[j].len
    stageProfSetStepTokens(totEmitted)

  for j in 0 ..< batchSize:
    let sl = int(slots[j])
    if sl < engine.slotMtpValidLen.len:
      engine.slotMtpValidLen[sl] = engine.kv.slotCurLen[sl]
    if sl == 0:
      engine.mtpValidLen = engine.kv.curLen

  if doSyncEnd:
    hippoEventRecord(engine.ws.benchEndEvt, stream)
    hippoStreamSynchronize(stream)
    gpuMs = hippoEventElapsedTime(engine.ws.benchStartEvt, engine.ws.benchEndEvt)
  when defined(profileMtp):
    let dMs = hippoEventElapsedTime(engine.ws.benchStartEvt, evBatchDraftEnd)
    let vMs = hippoEventElapsedTime(evBatchDraftEnd, evBatchVerifyEnd)
    let eMs = hippoEventElapsedTime(evBatchVerifyEnd, evBatchExtractEnd)
    let cMs = hippoEventElapsedTime(evBatchExtractEnd, engine.ws.benchEndEvt)
    var sumAcc = 0
    for a in nAccs: sumAcc += a
    echo &"[MTP batch B={batchSize} k={actualDrafts} greedy={allGreedy} dg={profDraftGraphHits} vg={profVerifyGraphHit} acc={sumAcc}/{batchSize*actualDrafts}] total={gpuMs:.1f}ms (draft={dMs:.1f} verify={vMs:.1f} extract={eMs:.1f} post={cMs:.1f})"
    hippoEventDestroy(evBatchDraftEnd)
    hippoEventDestroy(evBatchVerifyEnd)
    hippoEventDestroy(evBatchExtractEnd)
