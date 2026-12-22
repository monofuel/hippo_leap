## Compile-time backend dispatch and generation loop.

import
  std/[locks, options, random, strutils, tables, times],
  ./[config, model, tokenizer, sampling, vision_image]

const UseHippoEngine* = not defined(backendNaive) and not defined(backendMegakernel)

when UseHippoEngine:
  import ./gpu/[types, stage_profile, engine, vision_encoder]
  export types, stage_profile, engine, vision_encoder
elif defined(backendNaive):
  import ./backend_types
  import ./backends/naive
  export backend_types, naive
else:
  import ./backend_types
  import ./backends/megakernel
  export backend_types, megakernel

when not UseHippoEngine:
  proc setStageProfileEnabled*(enabled: bool) =
    ## No-op stage profiler hook for non-HippoEngine backends.
    discard enabled

  proc isStageProfileEnabled*(): bool =
    ## Return false for non-HippoEngine backends.
    false

  proc resetStageProfile*() =
    ## No-op stage profiler reset for non-HippoEngine backends.
    discard

  proc printStageProfileSummary*() =
    ## No-op stage profiler summary printer for non-HippoEngine backends.
    discard

type
  TokenCallback* = proc(delta: string) {.closure.}
  CancelCallback* = proc(): bool {.closure, gcsafe.}

  LoraStatus* = object
    active*: bool
    name*: string
    path*: string
    scale*: float32
    pairs*: int
    maxRank*: int

  PrefixCacheStats* = object
    enabled*: bool
    entries*: int
    usedBytes*: int64
    maxBytes*: int64
    hits*: int64
    liveHits*: int64
    kvSkipHits*: int64
    saves*: int64
    replaced*: int64
    evictions*: int64

  GenerateResult* = object
    text*: string
    promptTokens*: int
    cachedPromptTokens*: int
    completionTokens*: int
    reasoningTokens*: int
    totalTokens*: int
    prefillMs*: float64
    elapsedMs*: float64
    gpuMs*: float64
    mtpSteps*: int
    mtpDrafts*: int
    mtpAccepted*: int
    finishReason*: string

  InferenceContext* = object
    model*: Model
    vocab*: Vocab
    when UseHippoEngine:
      engine*: HippoEngine
      vision*: VisionModel
    else:
      cache*: KvCache
    maxContextLen*: int
    lock*: Lock
    loaded*: bool

proc completeUtf8PrefixLen*(s: string): int =
  ## Return the byte length of s excluding any trailing incomplete multi-byte UTF-8 sequence.
  let n = s.len
  if n == 0:
    return 0
  var i = n - 1
  var contCount = 0
  while i >= 0 and contCount < 3 and (byte(s[i]) and 0xC0'u8) == 0x80'u8:
    inc contCount
    dec i
  if i < 0:
    return n
  let lead = byte(s[i])
  var expected = 1
  if (lead and 0x80'u8) == 0'u8:
    expected = 1
  elif (lead and 0xE0'u8) == 0xC0'u8:
    expected = 2
  elif (lead and 0xF0'u8) == 0xE0'u8:
    expected = 3
  elif (lead and 0xF8'u8) == 0xF0'u8:
    expected = 4
  else:
    return n
  let actual = n - i
  if actual < expected:
    return i
  n

proc loadInferenceContext*(modelPath: string, maxContextLen: int,
                           loadMtp = true, nSlots = 1,
                           hostEmbMode = hemAuto,
                           skipVramCheck = false,
                           kvQuantQ8 = false,
                           hostKv = false,
                           prefixCacheRamGb = -1.0,
                           streamPriority = spHigh,
                           mmprojPath = "",
                           hostMmprojMode = hemAuto,
                           imageMaxTokens = 46 * 46): InferenceContext =
  ## Load a GGUF model, parse vocab, init KV/SSM caches, upload weights to GPU, and optionally load mmproj.
  result.model = loadModel(modelPath)
  result.vocab = loadVocab(result.model.gguf)
  result.maxContextLen = maxContextLen
  initLock(result.lock)
  when UseHippoEngine:
    result.engine = initEngine(result.model, maxContextLen, loadMtp = loadMtp, nSlots = nSlots,
                               hostEmbMode = hostEmbMode, skipVramCheck = skipVramCheck,
                               kvQuantQ8 = kvQuantQ8, hostKv = hostKv,
                               prefixCacheRamGb = prefixCacheRamGb,
                               streamPriority = streamPriority)
    let resolvedMmproj = if mmprojPath.strip().toLowerAscii() == "auto":
      autoDiscoverMmproj(modelPath)
    else:
      mmprojPath.strip()
    if resolvedMmproj.len > 0:
      result.vision = loadVisionModel(resolvedMmproj, hostMode = hostMmprojMode,
                                      maxImageTokens = imageMaxTokens)
  else:
    discard nSlots
    discard loadMtp
    discard hostEmbMode
    discard skipVramCheck
    discard kvQuantQ8
    discard hostKv
    discard prefixCacheRamGb
    discard streamPriority
    discard mmprojPath
    discard hostMmprojMode
    discard imageMaxTokens
    result.cache = initKvCache(result.model.hparams, maxContextLen)
    loadModelBackend(result.model, result.model.hparams)
  result.loaded = true

proc hasVision*(ctx: InferenceContext): bool =
  ## Return true when a multimodal vision projector (mmproj) is loaded on this context.
  when UseHippoEngine:
    ctx.vision.loaded
  else:
    discard ctx
    false

proc unloadInferenceContext*(ctx: var InferenceContext) =
  ## Release GPU resources and close the model file.
  if ctx.loaded:
    when UseHippoEngine:
      if ctx.vision.loaded:
        closeVisionModel(ctx.vision)
      destroyEngine(ctx.engine)
    else:
      unloadModelBackend()
    ctx.model.close()
    deinitLock(ctx.lock)
    ctx.loaded = false

proc setLora*(ctx: var InferenceContext, path: string, scale: float32 = 1.0'f32,
              adapterName = "") =
  ## Load or hot-swap a runtime LoRA adapter onto GPU without reloading base weights.
  acquire(ctx.lock)
  defer: release(ctx.lock)
  when UseHippoEngine:
    if path.len == 0:
      clearLoraAdapter(ctx.engine)
      return
    if ctx.engine.lora.active and ctx.engine.lora.path == path and ctx.engine.lora.userScale == scale:
      if adapterName.len > 0:
        ctx.engine.lora.name = adapterName
      return
    loadLoraAdapter(ctx.engine, ctx.model.hparams, path, userScale = scale, adapterName = adapterName)
  else:
    discard path
    discard scale
    discard adapterName
    raise newException(ValueError, "Runtime LoRA is only supported on the HippoEngine backend")

proc clearLora*(ctx: var InferenceContext) =
  ## Unload any active runtime LoRA adapter and revert to the base model.
  acquire(ctx.lock)
  defer: release(ctx.lock)
  when UseHippoEngine:
    clearLoraAdapter(ctx.engine)

proc setPrefixCacheEnabled*(ctx: var InferenceContext, enabled: bool) =
  ## Enable or disable KV/recurrent prefix caching on the inference engine.
  acquire(ctx.lock)
  defer: release(ctx.lock)
  when UseHippoEngine:
    ctx.engine.prefixCacheEnabled = enabled
    if not enabled:
      clearPrefixCache(ctx.engine)
  else:
    discard enabled

proc clearPrefixCache*(ctx: var InferenceContext) =
  ## Drop all saved prefix checkpoints and reset live GPU sequence caches.
  acquire(ctx.lock)
  defer: release(ctx.lock)
  when UseHippoEngine:
    clearPrefixCache(ctx.engine)

proc findCheckpointSplits*(vocab: Vocab, tokens: openArray[int32]): seq[int] =
  ## Return up to three turn-end (<|im_end|>/EOS) boundaries: tools/first system block end,
  ## second system block end (Qwen4 puts tools + user system prompt in separate system turns),
  ## and the last turn end before the assistant generation prompt.
  if tokens.len < 40:
    return @[]
  var firstEnd = -1
  var secondEnd = -1
  var lastEnd = -1
  for i in 0 ..< tokens.len - 3:
    if tokens[i] in vocab.stopTokenIds:
      let splitPos = i + 1
      if splitPos >= 32:
        if firstEnd < 0:
          firstEnd = splitPos
        elif secondEnd < 0 and splitPos >= firstEnd + 64:
          secondEnd = splitPos
        lastEnd = splitPos
  if firstEnd > 0:
    result.add(firstEnd)
    var prev = firstEnd
    if secondEnd > 0 and secondEnd >= prev + 64:
      result.add(secondEnd)
      prev = secondEnd
    if lastEnd >= prev + 64:
      result.add(lastEnd)

proc activeLoraStatus*(ctx: InferenceContext): LoraStatus =
  ## Return metadata for the currently active runtime LoRA adapter.
  when UseHippoEngine:
    result = LoraStatus(
      active: ctx.engine.lora.active,
      name: ctx.engine.lora.name,
      path: ctx.engine.lora.path,
      scale: ctx.engine.lora.userScale,
      pairs: ctx.engine.lora.pairCount,
      maxRank: ctx.engine.lora.maxRank,
    )

proc prefixCacheStats*(ctx: InferenceContext): PrefixCacheStats =
  ## Return current prefix-cache usage and hit/save/replacement/eviction counters.
  when UseHippoEngine:
    result = PrefixCacheStats(
      enabled: ctx.engine.prefixCacheEnabled,
      entries: ctx.engine.prefixCheckpoints.len,
      usedBytes: ctx.engine.prefixCacheBytes,
      maxBytes: ctx.engine.prefixCacheMaxBytes,
      hits: ctx.engine.prefixCacheHits,
      liveHits: ctx.engine.prefixLiveHits,
      kvSkipHits: ctx.engine.prefixKvSkipHits,
      saves: ctx.engine.prefixCacheSaves,
      replaced: ctx.engine.prefixCacheReplaced,
      evictions: ctx.engine.prefixCacheEvictions,
    )

proc turnsHaveImages*(turns: openArray[ChatTurn]): bool =
  ## Return true when any conversation turn carries one or more image attachments.
  for t in turns:
    if t.images.len > 0:
      return true
  false

when UseHippoEngine:
  proc prepareMultimodalPrompt*(ctx: var InferenceContext, turns: seq[ChatTurn],
                                chatOpts: ChatFormatOptions = ChatFormatOptions(),
                                allowFilePath = false): tuple[tokens: seq[int32], vision: VisionPromptInput] =
    ## Tokenize chat turns and, when images are present, encode them with mmproj and build 3D M-RoPE positions.
    var allImages: seq[string]
    for t in turns:
      for imgUrl in t.images:
        allImages.add(imgUrl)
    let rawTokens = encodeChatTokens(ctx.vocab, turns, chatOpts)
    if allImages.len == 0:
      return (rawTokens, VisionPromptInput())
    if not ctx.vision.loaded:
      raise newException(ValueError, "image input received but no vision projector (--mmproj) is loaded")

    let nEmb = ctx.model.hparams.nEmb
    if ctx.vision.cfg.projDim != nEmb:
      raise newException(ValueError, "mmproj projection_dim (" & $ctx.vision.cfg.projDim &
        ") does not match model embedding_length (" & $nEmb & ")")

    var encoded = newSeq[EncodedImage](allImages.len)
    var hashParts = newSeq[string](allImages.len)
    var totalImgTokens = 0
    for i, url in allImages:
      let (rgb, imgHash) = decodeImageDataUrl(url, allowFilePath = allowFilePath)
      encoded[i] = encodeImage(ctx.vision, rgb, imgHash, ctx.engine.ws.stream)
      hashParts[i] = toHex(imgHash) & ":" & $encoded[i].nx & "x" & $encoded[i].ny
      totalImgTokens += encoded[i].nTokens

    let imgPadId = if ctx.vocab.tokenToId.hasKey("<|image_pad|>"):
      int32(ctx.vocab.tokenToId["<|image_pad|>"])
    elif ctx.model.hparams.pleImageTokenId > 0'i32:
      ctx.model.hparams.pleImageTokenId
    else:
      raise newException(ValueError, "model vocabulary is missing <|image_pad|> token")

    let finalLen = rawTokens.len - allImages.len + totalImgTokens
    result.tokens = newSeqOfCap[int32](finalLen)
    result.vision.embMap = newSeqOfCap[int32](finalLen)
    result.vision.mropeT = newSeqOfCap[int32](finalLen)
    result.vision.mropeH = newSeqOfCap[int32](finalLen)
    result.vision.mropeW = newSeqOfCap[int32](finalLen)
    result.vision.embeddings = newSeqOfCap[float32](totalImgTokens * nEmb)
    result.vision.visionKey = hashParts.join(",")

    var curPos = 0
    var imgIdx = 0
    var embCursor = 0
    for tok in rawTokens:
      if tok == imgPadId and imgIdx < encoded.len:
        let enc = encoded[imgIdx]
        for v in enc.embeddings:
          result.vision.embeddings.add(v)
        for k in 0 ..< enc.nTokens:
          result.tokens.add(imgPadId)
          result.vision.embMap.add(int32(embCursor + k))
          result.vision.mropeT.add(int32(curPos))
          result.vision.mropeH.add(int32(curPos + (k div enc.nx)))
          result.vision.mropeW.add(int32(curPos + (k mod enc.nx)))
        curPos += max(enc.nx, enc.ny)
        embCursor += enc.nTokens
        inc imgIdx
      else:
        result.tokens.add(tok)
        result.vision.embMap.add(-1'i32)
        result.vision.mropeT.add(int32(curPos))
        result.vision.mropeH.add(int32(curPos))
        result.vision.mropeW.add(int32(curPos))
        inc curPos

    if imgIdx != encoded.len:
      raise newException(ValueError, "image placeholder mismatch: expected " & $encoded.len &
        " <|image_pad|> tokens, expanded " & $imgIdx)
    result.vision.ropePosOffset = curPos - result.tokens.len

proc generateFromTokens(ctx: var InferenceContext, promptTokens: seq[int32],
                        maxTokens: int, mtpDrafts = 0,
                        sampling: SamplingParams = defaultSamplingParams(),
                        onToken: TokenCallback = nil,
                        isCancelled: CancelCallback = nil,
                        vision: VisionPromptInput = VisionPromptInput(),
                        startedInThink = false): GenerateResult =
  ## Run prefill + decode loop from pre-tokenized prompt IDs and emit optional text deltas.
  let t0 = epochTime()
  if promptTokens.len == 0:
    return GenerateResult(text: "", promptTokens: 0, completionTokens: 0,
                          totalTokens: 0, elapsedMs: 0.0, finishReason: "stop")
  if isCancelled != nil and isCancelled():
    return GenerateResult(text: "", promptTokens: promptTokens.len, completionTokens: 0,
                          totalTokens: promptTokens.len, elapsedMs: 0.0, finishReason: "cancelled")

  let hp = ctx.model.hparams
  let maxGen = min(maxTokens, ctx.maxContextLen - promptTokens.len)
  if maxGen <= 0:
    return GenerateResult(text: "", promptTokens: promptTokens.len,
                          completionTokens: 0, totalTokens: promptTokens.len,
                          elapsedMs: 0.0, finishReason: "length")

  let greedy = isGreedy(sampling)
  var rng = if sampling.seed.isSome:
    initRand(sampling.seed.get)
  else:
    initRand(int64(epochTime() * 1_000_000.0))

  var penalty = initPenaltyTracker(sampling, ctx.vocab, startedInThink = startedInThink)
  var logitsVec: seq[float32]

  var cachedPromptTokens = 0
  when UseHippoEngine:
    let useMtp = mtpDrafts > 0 and hasMtp(ctx.engine)
    let splits = findCheckpointSplits(ctx.vocab, promptTokens)
    var logits = forwardPrefillLastLogits(ctx.engine, hp, promptTokens,
                                          needMtp = useMtp,
                                          checkpointSplits = splits,
                                          isCancelled = isCancelled,
                                          vision = vision)
    cachedPromptTokens = ctx.engine.lastPrefixReused
    if ctx.engine.lastPrefillCancelled or (isCancelled != nil and isCancelled()):
      let elapsedMs = (epochTime() - t0) * 1000.0
      return GenerateResult(text: "", promptTokens: promptTokens.len,
                            cachedPromptTokens: cachedPromptTokens,
                            completionTokens: 0, totalTokens: promptTokens.len,
                            prefillMs: elapsedMs, elapsedMs: elapsedMs,
                            finishReason: "cancelled")
    if useMtp:
      initMtpAfterPrefill(ctx.engine, hp, promptTokens, vision = vision)
  else:
    discard mtpDrafts
    ctx.cache.curLen = 0
    var logits = forwardPrefill(ctx.model, promptTokens, ctx.cache)
  let prefillMs = (epochTime() - t0) * 1000.0

  var nextToken: int32
  if greedy:
    nextToken = argmaxLast(logits, hp.nVocab)
  else:
    extractLastLogits(logits, hp.nVocab, logitsVec)
    nextToken = sampleFromLogits(logitsVec, penalty, sampling, rng)
    penalty.recordToken(nextToken)

  var generated: seq[int32]
  generated.add(nextToken)

  var decodedText = ""
  var detokenizedTokCount = 0
  var emittedTextLen = 0
  template emitDeltaIfNeeded(flushAll: bool = false) =
    if onToken != nil:
      if detokenizedTokCount < generated.len:
        ctx.vocab.detokenizeAppend(generated.toOpenArray(detokenizedTokCount, generated.len - 1), decodedText)
        detokenizedTokCount = generated.len
      let safeLen = if flushAll: decodedText.len else: completeUtf8PrefixLen(decodedText)
      if safeLen > emittedTextLen:
        let delta = decodedText[emittedTextLen ..< safeLen]
        emittedTextLen = safeLen
        onToken(delta)

  emitDeltaIfNeeded()

  var totalGpuMs: float32 = 0.0
  var totalMtpSteps = 0
  var totalMtpDrafts = 0
  var totalMtpAccepted = 0
  var hitStop = nextToken in ctx.vocab.stopTokenIds
  var hitCancel = isCancelled != nil and isCancelled()

  when UseHippoEngine:
    if useMtp:
      var emitted: seq[int32]
      let hasVisionMrope = vision.embeddings.len > 0 or vision.ropePosOffset != 0 or
        (ctx.engine.slotRopePosOffset.len > 0 and ctx.engine.slotRopePosOffset[0] != 0)
      while generated.len < maxGen and not hitStop and not hitCancel:
        var stepMs: float32
        var stepAcc, stepDrafted: int
        let remaining = maxGen - generated.len
        if not hasVisionMrope:
          var emittedBatch: seq[seq[int32]]
          var accBatch, draftBatch: seq[int]
          var stepMs64 = 0.0
          var rngs = @[rng]
          let trackers = [addr penalty]
          forwardMtpStepBatchTimed(ctx.engine, hp, [0'i32], [nextToken], mtpDrafts,
                                   [remaining], ctx.vocab.stopTokenIds, [sampling],
                                   trackers, rngs, emittedBatch, accBatch, draftBatch, stepMs64)
          rng = rngs[0]
          emitted = emittedBatch[0]
          stepAcc = accBatch[0]
          stepDrafted = draftBatch[0]
          stepMs = float32(stepMs64)
        elif greedy:
          forwardMtpStepTimed(ctx.engine, hp, nextToken, mtpDrafts, remaining,
                              ctx.vocab.stopTokenIds, emitted, stepAcc, stepDrafted, stepMs)
        else:
          forwardMtpStepStochasticTimed(ctx.engine, hp, nextToken, mtpDrafts, remaining,
                                        ctx.vocab.stopTokenIds, penalty, sampling, rng,
                                        emitted, stepAcc, stepDrafted, stepMs)
        totalGpuMs += stepMs
        if stepDrafted > 0:
          inc totalMtpSteps
          totalMtpDrafts += stepDrafted
          totalMtpAccepted += stepAcc
        for tok in emitted:
          generated.add(tok)
          nextToken = tok
          if tok in ctx.vocab.stopTokenIds:
            hitStop = true
            break
          if generated.len >= maxGen:
            break
        emitDeltaIfNeeded()
        if isCancelled != nil and isCancelled():
          hitCancel = true
    elif greedy:
      for i in 1 ..< maxGen:
        if hitStop or hitCancel:
          break
        var stepMs: float32
        nextToken = forwardDecodeTokenTimed(ctx.engine, hp, nextToken, stepMs)
        totalGpuMs += stepMs
        generated.add(nextToken)
        if nextToken in ctx.vocab.stopTokenIds:
          hitStop = true
        emitDeltaIfNeeded()
        if isCancelled != nil and isCancelled():
          hitCancel = true
    else:
      for i in 1 ..< maxGen:
        if hitStop or hitCancel:
          break
        var stepMs: float32
        nextToken = forwardDecodeTokenSampledTimed(ctx.engine, hp, nextToken,
                                                   penalty, sampling, rng, stepMs)
        totalGpuMs += stepMs
        penalty.recordToken(nextToken)
        generated.add(nextToken)
        if nextToken in ctx.vocab.stopTokenIds:
          hitStop = true
        emitDeltaIfNeeded()
        if isCancelled != nil and isCancelled():
          hitCancel = true
  else:
    for i in 1 ..< maxGen:
      if hitStop or hitCancel:
        break
      var stepMs: float32
      nextToken = forwardDecodeTokenTimed(ctx.model, nextToken, ctx.cache, stepMs)
      totalGpuMs += stepMs
      generated.add(nextToken)
      if nextToken in ctx.vocab.stopTokenIds:
        hitStop = true
      emitDeltaIfNeeded()
      if isCancelled != nil and isCancelled():
        hitCancel = true

  if not hitCancel:
    emitDeltaIfNeeded(flushAll = true)
  if detokenizedTokCount < generated.len:
    ctx.vocab.detokenizeAppend(generated.toOpenArray(detokenizedTokCount, generated.len - 1), decodedText)
    detokenizedTokCount = generated.len

  let t1 = epochTime()
  let outText = decodedText
  let finishReason = if hitCancel: "cancelled"
                     elif hitStop: "stop"
                     else: "length"

  result = GenerateResult(
    text: outText,
    promptTokens: promptTokens.len,
    cachedPromptTokens: cachedPromptTokens,
    completionTokens: generated.len,
    reasoningTokens: countReasoningTokens(ctx.vocab, generated, startedInThink),
    totalTokens: promptTokens.len + generated.len,
    prefillMs: prefillMs,
    elapsedMs: (t1 - t0) * 1000.0,
    gpuMs: float64(totalGpuMs),
    mtpSteps: totalMtpSteps,
    mtpDrafts: totalMtpDrafts,
    mtpAccepted: totalMtpAccepted,
    finishReason: finishReason,
  )

proc generateTurns*(ctx: var InferenceContext, turns: seq[ChatTurn], maxTokens: int,
                    mtpDrafts = 0,
                    sampling: SamplingParams = defaultSamplingParams(),
                    chatOpts: ChatFormatOptions = ChatFormatOptions(),
                    onToken: TokenCallback = nil,
                    isCancelled: CancelCallback = nil,
                    allowFilePath = false): GenerateResult =
  ## Run multi-turn chat generation (including multimodal images when present) under the context lock.
  if isCancelled != nil and isCancelled():
    return GenerateResult(text: "", finishReason: "cancelled")
  acquire(ctx.lock)
  defer: release(ctx.lock)
  let startedInThink = promptStartsInThink(ctx.vocab, chatOpts)
  when UseHippoEngine:
    let (promptTokens, vision) = prepareMultimodalPrompt(ctx, turns, chatOpts, allowFilePath = allowFilePath)
    generateFromTokens(ctx, promptTokens, maxTokens, mtpDrafts = mtpDrafts,
                       sampling = sampling, onToken = onToken, isCancelled = isCancelled,
                       vision = vision, startedInThink = startedInThink)
  else:
    discard allowFilePath
    let promptTokens = encodeChatTokens(ctx.vocab, turns, chatOpts)
    generateFromTokens(ctx, promptTokens, maxTokens, mtpDrafts = mtpDrafts,
                       sampling = sampling, onToken = onToken, isCancelled = isCancelled,
                       startedInThink = startedInThink)

proc generate*(ctx: var InferenceContext, text: string, maxTokens: int,
               rawPrompt = false, mtpDrafts = 0,
               sampling: SamplingParams = defaultSamplingParams(),
               chatOpts: ChatFormatOptions = ChatFormatOptions(),
               onToken: TokenCallback = nil,
               isCancelled: CancelCallback = nil): GenerateResult =
  ## Run prefill + decode loop (with optional Qwen4 MTP speculative decoding) and return timing stats.
  if isCancelled != nil and isCancelled():
    return GenerateResult(text: "", finishReason: "cancelled")
  acquire(ctx.lock)
  defer: release(ctx.lock)
  let promptTokens = if rawPrompt:
    tokenizeWithSpecial(ctx.vocab, text, addSpecial = false)
  else:
    encodePromptTokens(ctx.vocab, text, chatOpts)
  let startedInThink = (not rawPrompt) and promptStartsInThink(ctx.vocab, chatOpts)
  generateFromTokens(ctx, promptTokens, maxTokens, mtpDrafts = mtpDrafts,
                     sampling = sampling, onToken = onToken, isCancelled = isCancelled,
                     startedInThink = startedInThink)

when UseHippoEngine:
  proc generateBatchBench*(ctx: var InferenceContext, prompt: string, maxTokens, batchSize: int,
                           rawPrompt = false, mtpDrafts = 0,
                           sampling: SamplingParams = defaultSamplingParams(),
                           chatOpts: ChatFormatOptions = ChatFormatOptions()): GenerateResult =
    ## Benchmark continuous-batched decode (with optional parallel MTP) across `batchSize` simultaneous slots.
    if not ctx.loaded:
      raise newException(ValueError, "InferenceContext not loaded")
    acquire(ctx.lock)
    defer: release(ctx.lock)

    let hp = ctx.model.hparams
    let useMtp = mtpDrafts > 0 and hasMtp(ctx.engine)
    let promptToks = if rawPrompt:
      tokenizeWithSpecial(ctx.vocab, prompt, addSpecial = false)
    else:
      encodePromptTokens(ctx.vocab, prompt, chatOpts)

    let tPrefill0 = epochTime()
    var curToks = newSeq[int32](batchSize)
    var slotIds = newSeq[int32](batchSize)
    var slotGen = newSeq[seq[int32]](batchSize)
    var trackerList = newSeq[PenaltyTracker](batchSize)
    var rngList = newSeq[Rand](batchSize)
    var samplings = newSeq[SamplingParams](batchSize)
    let startedInThink = (not rawPrompt) and promptStartsInThink(ctx.vocab, chatOpts)
    for b in 0 ..< batchSize:
      slotIds[b] = int32(b)
      samplings[b] = sampling
      trackerList[b] = initPenaltyTracker(sampling, ctx.vocab, startedInThink = startedInThink)
      rngList[b] = if sampling.seed.isSome:
        initRand(sampling.seed.get + int64(b))
      else:
        initRand(int64(epochTime() * 1_000_000.0) xor int64(b * 9973))
      var logits = forwardPrefillSlot(ctx.engine, hp, slot = b, promptToks, needMtp = useMtp)
      let tok0 = if isGreedy(sampling):
        var bestIdx = 0
        var bestVal = logits.data[0]
        for k in 1 ..< logits.data.len:
          if logits.data[k] > bestVal:
            bestVal = logits.data[k]
            bestIdx = k
        int32(bestIdx)
      else:
        sampleFromLogits(logits.data, trackerList[b], sampling, rngList[b])
      curToks[b] = tok0
      slotGen[b].add(tok0)
      trackerList[b].recordToken(tok0)
    let prefillMs = (epochTime() - tPrefill0) * 1000.0

    let tDec0 = epochTime()
    var totalGpuMs = 0.0
    var totalDecodeToks = 0
    var totalMtpSteps = 0
    var totalMtpDrafts = 0
    var totalMtpAccepted = 0
    if useMtp:
      var slotActive = newSeq[bool](batchSize)
      for b in 0 ..< batchSize:
        slotActive[b] = slotGen[b].len < maxTokens
      while true:
        var activeIds: seq[int32]
        var activeToks: seq[int32]
        var activeMaxEmits: seq[int]
        var activeSamplings: seq[SamplingParams]
        var activeTrackers: seq[ptr PenaltyTracker]
        var activeRngs: seq[Rand]
        for b in 0 ..< batchSize:
          if slotActive[b]:
            activeIds.add(int32(b))
            activeToks.add(curToks[b])
            activeMaxEmits.add(max(maxTokens - slotGen[b].len, 1))
            activeSamplings.add(samplings[b])
            activeTrackers.add(addr trackerList[b])
            activeRngs.add(rngList[b])
        if activeIds.len == 0:
          break
        var emitted: seq[seq[int32]]
        var accOut, draftOut: seq[int]
        var stepMs = 0.0
        forwardMtpStepBatchTimed(ctx.engine, hp, activeIds, activeToks, mtpDrafts,
                                 activeMaxEmits, @[], activeSamplings, activeTrackers, activeRngs,
                                 emitted, accOut, draftOut, stepMs)
        totalGpuMs += stepMs
        for j, slId in activeIds:
          let b = int(slId)
          rngList[b] = activeRngs[j]
          if draftOut[j] > 0:
            inc totalMtpSteps
            totalMtpDrafts += draftOut[j]
            totalMtpAccepted += accOut[j]
          for tok in emitted[j]:
            if slotGen[b].len >= maxTokens:
              break
            curToks[b] = tok
            slotGen[b].add(tok)
            inc totalDecodeToks
          if slotGen[b].len >= maxTokens:
            slotActive[b] = false
    else:
      for step in 1 ..< maxTokens:
        let (nextToks, gMs) = forwardDecodeBatchGreedyTimed(ctx.engine, hp, slotIds, curToks)
        totalGpuMs += gMs
        totalDecodeToks += batchSize
        for b in 0 ..< batchSize:
          curToks[b] = nextToks[b]
          slotGen[b].add(nextToks[b])
    let elapsedMs = (epochTime() - tDec0) * 1000.0

    result.text = detokenize(ctx.vocab, slotGen[0])
    result.promptTokens = promptToks.len * batchSize
    result.completionTokens = totalDecodeToks + batchSize
    result.totalTokens = result.promptTokens + result.completionTokens
    result.prefillMs = prefillMs
    result.elapsedMs = elapsedMs
    result.gpuMs = totalGpuMs
    result.mtpSteps = totalMtpSteps
    result.mtpDrafts = totalMtpDrafts
    result.mtpAccepted = totalMtpAccepted
    result.finishReason = "length"
