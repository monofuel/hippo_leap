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
  GenerateResult* = object
    text*: string
    promptTokens*: int
    completionTokens*: int
    totalTokens*: int
    elapsedMs*: float64
    gpuMs*: float64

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

proc loadInferenceContext*(modelPath: string, maxContextLen: int): InferenceContext =
  ## Load a GGUF model, parse vocab, init KV/SSM caches, and upload weights to GPU.
  result.model = loadModel(modelPath)
  result.vocab = loadVocab(result.model.gguf)
  result.maxContextLen = maxContextLen
  initLock(result.lock)
  when UseHippoEngine:
    result.engine = initEngine(result.model, maxContextLen)
  else:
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

proc generate*(ctx: var InferenceContext, text: string, maxTokens: int,
               rawPrompt = false): GenerateResult =
  ## Run prefill + decode loop and return the generated text and timing stats.
  acquire(ctx.lock)
  defer: release(ctx.lock)

  let t0 = epochTime()
  let promptTokens = if rawPrompt:
    tokenizeWithSpecial(ctx.vocab, text, addSpecial = false)
  else:
    encodePromptTokens(ctx.vocab, text)
  if promptTokens.len == 0:
    return GenerateResult(text: "", promptTokens: 0, completionTokens: 0,
                          totalTokens: 0, elapsedMs: 0.0)

  let hp = ctx.model.hparams
  let maxGen = min(maxTokens, ctx.maxContextLen - promptTokens.len)
  if maxGen <= 0:
    return GenerateResult(text: "", promptTokens: promptTokens.len,
                          completionTokens: 0, totalTokens: promptTokens.len,
                          elapsedMs: 0.0)

  when UseHippoEngine:
    var logits = forwardPrefillLastLogits(ctx.engine, hp, promptTokens)
  else:
    ctx.cache.curLen = 0
    var logits = forwardPrefill(ctx.model, promptTokens, ctx.cache)

  var nextToken = argmaxLast(logits, hp.nVocab)
  var generated: seq[int32]
  generated.add(nextToken)

  var totalGpuMs: float32 = 0.0
  for i in 1 ..< maxGen:
    if nextToken in ctx.vocab.stopTokenIds:
      break
    var stepMs: float32
    when UseHippoEngine:
      nextToken = forwardDecodeTokenTimed(ctx.engine, hp, nextToken, stepMs)
    else:
      nextToken = forwardDecodeTokenTimed(ctx.model, nextToken, ctx.cache, stepMs)
    totalGpuMs += stepMs
    generated.add(nextToken)

  let t1 = epochTime()
  let outText = ctx.vocab.detokenize(generated)

  result = GenerateResult(
    text: outText,
    promptTokens: promptTokens.len,
    completionTokens: generated.len,
    totalTokens: promptTokens.len + generated.len,
    elapsedMs: (t1 - t0) * 1000.0,
    gpuMs: float64(totalGpuMs),
  )
