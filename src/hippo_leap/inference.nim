## Compile-time backend dispatch and generation loop.

import
  std/[locks, times],
  ./[model, tokenizer, sampling]

const UseHippoEngine* = not defined(backendNaive) and not defined(backendMegakernel)

when UseHippoEngine:
  import ./gpu/engine
  export engine
elif defined(backendNaive):
  import ./backend_types
  import ./backends/naive
  export backend_types, naive
else:
  import ./backend_types
  import ./backends/megakernel
  export backend_types, megakernel

type
  TokenCallback* = proc(delta: string) {.closure.}

  LoraStatus* = object
    active*: bool
    name*: string
    path*: string
    scale*: float32
    pairs*: int
    maxRank*: int

  GenerateResult* = object
    text*: string
    promptTokens*: int
    completionTokens*: int
    totalTokens*: int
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
    else:
      cache*: KvCache
    maxContextLen*: int
    lock*: Lock
    loaded*: bool

proc loadInferenceContext*(modelPath: string, maxContextLen: int,
                           loadMtp = true): InferenceContext =
  ## Load a GGUF model, parse vocab, init KV/SSM caches, and upload weights to GPU.
  result.model = loadModel(modelPath)
  result.vocab = loadVocab(result.model.gguf)
  result.maxContextLen = maxContextLen
  initLock(result.lock)
  when UseHippoEngine:
    result.engine = initEngine(result.model, maxContextLen, loadMtp = loadMtp)
  else:
    discard loadMtp
    result.cache = initKvCache(result.model.hparams, maxContextLen)
    loadModelBackend(result.model, result.model.hparams)
  result.loaded = true

proc unloadInferenceContext*(ctx: var InferenceContext) =
  ## Release GPU resources and close the model file.
  if ctx.loaded:
    when UseHippoEngine:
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

proc generateFromTokens(ctx: var InferenceContext, promptTokens: seq[int32],
                        maxTokens: int, mtpDrafts = 0,
                        onToken: TokenCallback = nil): GenerateResult =
  ## Run prefill + decode loop from pre-tokenized prompt IDs and emit optional text deltas.
  let t0 = epochTime()
  if promptTokens.len == 0:
    return GenerateResult(text: "", promptTokens: 0, completionTokens: 0,
                          totalTokens: 0, elapsedMs: 0.0, finishReason: "stop")

  let hp = ctx.model.hparams
  let maxGen = min(maxTokens, ctx.maxContextLen - promptTokens.len)
  if maxGen <= 0:
    return GenerateResult(text: "", promptTokens: promptTokens.len,
                          completionTokens: 0, totalTokens: promptTokens.len,
                          elapsedMs: 0.0, finishReason: "length")

  when UseHippoEngine:
    var logits = forwardPrefillLastLogits(ctx.engine, hp, promptTokens)
    let useMtp = mtpDrafts > 0 and hasMtp(ctx.engine)
    if useMtp:
      initMtpAfterPrefill(ctx.engine, hp, promptTokens)
  else:
    discard mtpDrafts
    ctx.cache.curLen = 0
    var logits = forwardPrefill(ctx.model, promptTokens, ctx.cache)

  var nextToken = argmaxLast(logits, hp.nVocab)
  var generated: seq[int32]
  generated.add(nextToken)

  var emittedTextLen = 0
  template emitDeltaIfNeeded() =
    if onToken != nil:
      let fullNow = ctx.vocab.detokenize(generated)
      if fullNow.len > emittedTextLen:
        let delta = fullNow[emittedTextLen .. ^1]
        emittedTextLen = fullNow.len
        onToken(delta)

  emitDeltaIfNeeded()

  var totalGpuMs: float32 = 0.0
  var totalMtpSteps = 0
  var totalMtpDrafts = 0
  var totalMtpAccepted = 0
  var hitStop = nextToken in ctx.vocab.stopTokenIds

  when UseHippoEngine:
    if useMtp:
      var emitted: seq[int32]
      while generated.len < maxGen and not hitStop:
        var stepMs: float32
        var stepAcc, stepDrafted: int
        let remaining = maxGen - generated.len
        forwardMtpStepTimed(ctx.engine, hp, nextToken, mtpDrafts, remaining,
                            ctx.vocab.stopTokenIds, emitted, stepAcc, stepDrafted, stepMs)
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
    else:
      for i in 1 ..< maxGen:
        if hitStop:
          break
        var stepMs: float32
        nextToken = forwardDecodeTokenTimed(ctx.engine, hp, nextToken, stepMs)
        totalGpuMs += stepMs
        generated.add(nextToken)
        if nextToken in ctx.vocab.stopTokenIds:
          hitStop = true
        emitDeltaIfNeeded()
  else:
    for i in 1 ..< maxGen:
      if hitStop:
        break
      var stepMs: float32
      nextToken = forwardDecodeTokenTimed(ctx.model, nextToken, ctx.cache, stepMs)
      totalGpuMs += stepMs
      generated.add(nextToken)
      if nextToken in ctx.vocab.stopTokenIds:
        hitStop = true
      emitDeltaIfNeeded()

  let t1 = epochTime()
  let outText = ctx.vocab.detokenize(generated)
  let finishReason = if hitStop: "stop" else: "length"

  result = GenerateResult(
    text: outText,
    promptTokens: promptTokens.len,
    completionTokens: generated.len,
    totalTokens: promptTokens.len + generated.len,
    elapsedMs: (t1 - t0) * 1000.0,
    gpuMs: float64(totalGpuMs),
    mtpSteps: totalMtpSteps,
    mtpDrafts: totalMtpDrafts,
    mtpAccepted: totalMtpAccepted,
    finishReason: finishReason,
  )

proc generateTurns*(ctx: var InferenceContext, turns: seq[ChatTurn], maxTokens: int,
                    mtpDrafts = 0, onToken: TokenCallback = nil): GenerateResult =
  ## Run multi-turn chat generation under the context lock.
  acquire(ctx.lock)
  defer: release(ctx.lock)
  let promptTokens = encodeChatTokens(ctx.vocab, turns)
  generateFromTokens(ctx, promptTokens, maxTokens, mtpDrafts = mtpDrafts, onToken = onToken)

proc generate*(ctx: var InferenceContext, text: string, maxTokens: int,
               rawPrompt = false, mtpDrafts = 0,
               onToken: TokenCallback = nil): GenerateResult =
  ## Run prefill + decode loop (with optional Qwen4 MTP speculative decoding) and return timing stats.
  acquire(ctx.lock)
  defer: release(ctx.lock)
  let promptTokens = if rawPrompt:
    tokenizeWithSpecial(ctx.vocab, text, addSpecial = false)
  else:
    encodePromptTokens(ctx.vocab, text)
  generateFromTokens(ctx, promptTokens, maxTokens, mtpDrafts = mtpDrafts, onToken = onToken)
