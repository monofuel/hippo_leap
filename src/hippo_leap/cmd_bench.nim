## Structured benchmark runner CLI command.

import
  std/[json, os, options, strutils, strformat, math, times],
  ./[config, inference, safetensors, sampling, tokenizer]

const
  BenchUsage = """Usage: hippo_leap bench [options]

Options:
  --model, -m <path>         GGUF model file (or HIPPO_LEAP_MODEL env)
  --prompt, -p <text>        Prompt text (default: "Write a short story about a cat.")
  --tokens, -n <int>         Max tokens to generate (default: 128)
  --context <int>            Max context length (default: 2048)
  --runs, -r <int>           Number of benchmark runs (default: 5)
  --warmup <int>             Warmup runs before timing (default: 3)
  --mtp <int>                MTP speculative draft tokens per step (default: 0, off)
  --batch <int>              Simultaneous batch slots for decode throughput (default: 1, max 8)
  --temperature <float>      Sampling temperature (default: 0.0, greedy)
  --top-p <float>            Nucleus sampling top-p (default: 1.0)
  --top-k <int>              Top-k sampling limit (default: 0, off)
  --presence-penalty <float> Presence penalty for seen tokens (default: 0.0)
  --frequency-penalty <float> Frequency penalty per seen count (default: 0.0)
  --penalty-last-n <int>     Sliding window for penalties (0=unbounded, default: 0)
  --dry-multiplier <float>   DRY n-gram loop breaker multiplier (default: 0.0, off)
  --dry-base <float>         DRY exponential base (default: 1.75)
  --dry-allowed-length <int> DRY minimum matching suffix length (default: 2)
  --dry-penalty-last-n <int> DRY history window (0=unbounded, default: 512)
  --dry-think-only           Scope DRY strictly to <think> spans (default: on)
  --no-dry-think-only        Allow DRY outside <think> (still fenced on </think>/<tool_call>)
  --dry-sequence-breakers    JSON array of DRY breaker strings or "none"
  --seed <int>               Optional RNG seed for deterministic sampling
  --lora <path[:scale]>      Runtime LoRA adapter (repeatable; use "base" for no LoRA)
  --reasoning-effort <lvl>   Qwen4 reasoning effort (off/none, low, high, xhigh)
  --prefix-cache             Enable KV/SSM prefix caching across runs (default: off)
  --host-emb                 Keep token_embd.weight mapped in host RAM (default: auto on discrete GPUs)
  --no-host-emb              Upload token_embd.weight to GPU VRAM
  --host-kv                  Keep attention K/V and raw indexer K caches in pinned zero-copy host RAM
  --kv-quant <f16|q8_0>      KV cache storage quantization (default: f16)
  --prefix-cache-ram-gb <gb> Pinned host RAM budget in GiB for LRU prefix-state cache (default: auto, 0=off)
  --stream-priority <high|normal|low> GPU stream priority (default: high)
  --mmproj <path|auto>       Vision projector GGUF path (or 'auto')
  --host-mmproj              Stream vision projector layers from host RAM (~0 persistent VRAM)
  --no-host-mmproj           Keep vision projector resident in GPU VRAM
  --image-max-tokens <int>   Max merged vision tokens per image (default: 2116)
  --image <path>             Optional input image file to attach to prompt (repeatable)
  --no-vram-check            Skip preflight discrete-GPU VRAM budget check
  --profile-stages           Print per-stage CUDA/HIP event GPU timings (or HIPPO_PROFILE_STAGES=1)
  --raw                      Send prompt verbatim without chat template"""

proc cmdBench*(args: seq[string]) =
  ## Run structured inference benchmarks, optionally sweeping multiple runtime LoRA adapters.
  var modelPath = getEnv("HIPPO_LEAP_MODEL", "")
  var prompt = "Write a short story about a cat."
  var maxTokens = 128
  var maxContext = 2048
  var runs = 5
  var warmup = 3
  var mtpDrafts = 0
  var batchSize = 1
  var sampling = defaultSamplingParams()
  var rawPrompt = false
  var profileStages = isStageProfileEnabled()
  var prefixCache = false
  var reasoningEffort = ""
  var loraSpecs: seq[string]
  let envCfg = loadConfig()
  var hostEmbMode = envCfg.hostEmbMode
  var hostKv = envCfg.hostKv
  var kvQuantQ8 = envCfg.kvQuantQ8
  var prefixCacheRamGb = envCfg.prefixCacheRamGb
  var streamPriority = envCfg.streamPriority
  var skipVramCheck = envCfg.skipVramCheck
  var mmprojPath = envCfg.mmprojPath
  var hostMmprojMode = envCfg.hostMmprojMode
  var imageMaxTokens = envCfg.imageMaxTokens
  var imagePaths: seq[string]

  var i = 0
  while i < args.len:
    case args[i]
    of "--model", "-m":
      inc i
      if i >= args.len:
        echo "Error: --model requires a path"
        quit(1)
      modelPath = args[i]
    of "--prompt", "-p":
      inc i
      if i >= args.len:
        echo "Error: --prompt requires text"
        quit(1)
      prompt = args[i]
    of "--tokens", "-n":
      inc i
      if i >= args.len:
        echo "Error: --tokens requires a number"
        quit(1)
      maxTokens = parseInt(args[i])
    of "--context":
      inc i
      if i >= args.len:
        echo "Error: --context requires a number"
        quit(1)
      maxContext = parseInt(args[i])
    of "--runs", "-r":
      inc i
      if i >= args.len:
        echo "Error: --runs requires a number"
        quit(1)
      runs = parseInt(args[i])
    of "--warmup":
      inc i
      if i >= args.len:
        echo "Error: --warmup requires a number"
        quit(1)
      warmup = parseInt(args[i])
    of "--mtp":
      inc i
      if i >= args.len:
        echo "Error: --mtp requires a number"
        quit(1)
      mtpDrafts = parseInt(args[i])
    of "--batch":
      inc i
      if i >= args.len:
        echo "Error: --batch requires a number"
        quit(1)
      batchSize = clamp(parseInt(args[i]), 1, 8)
    of "--temperature":
      inc i
      if i >= args.len:
        echo "Error: --temperature requires a float"
        quit(1)
      sampling.temperature = parseFloat(args[i]).float32
    of "--top-p":
      inc i
      if i >= args.len:
        echo "Error: --top-p requires a float"
        quit(1)
      sampling.topP = parseFloat(args[i]).float32
    of "--top-k":
      inc i
      if i >= args.len:
        echo "Error: --top-k requires an integer"
        quit(1)
      sampling.topK = parseInt(args[i])
    of "--presence-penalty":
      inc i
      if i >= args.len:
        echo "Error: --presence-penalty requires a float"
        quit(1)
      sampling.presencePenalty = parseFloat(args[i]).float32
    of "--frequency-penalty":
      inc i
      if i >= args.len:
        echo "Error: --frequency-penalty requires a float"
        quit(1)
      sampling.frequencyPenalty = parseFloat(args[i]).float32
    of "--penalty-last-n":
      inc i
      if i >= args.len:
        echo "Error: --penalty-last-n requires an integer"
        quit(1)
      sampling.penaltyLastN = max(0, parseInt(args[i]))
    of "--dry-multiplier":
      inc i
      if i >= args.len:
        echo "Error: --dry-multiplier requires a float"
        quit(1)
      sampling.dryMultiplier = max(0.0'f32, parseFloat(args[i]).float32)
    of "--dry-base":
      inc i
      if i >= args.len:
        echo "Error: --dry-base requires a float"
        quit(1)
      sampling.dryBase = max(1.0'f32, parseFloat(args[i]).float32)
    of "--dry-allowed-length":
      inc i
      if i >= args.len:
        echo "Error: --dry-allowed-length requires an integer"
        quit(1)
      sampling.dryAllowedLength = max(1, parseInt(args[i]))
    of "--dry-penalty-last-n":
      inc i
      if i >= args.len:
        echo "Error: --dry-penalty-last-n requires an integer"
        quit(1)
      sampling.dryPenaltyLastN = max(0, parseInt(args[i]))
    of "--dry-think-only":
      sampling.dryThinkOnly = true
    of "--no-dry-think-only":
      sampling.dryThinkOnly = false
    of "--dry-sequence-breakers":
      inc i
      if i >= args.len:
        echo "Error: --dry-sequence-breakers requires a JSON array or 'none'"
        quit(1)
      if args[i] == "none":
        sampling.drySequenceBreakers = @[]
      else:
        let arr = parseJson(args[i])
        if arr.kind != JArray:
          echo "Error: --dry-sequence-breakers must be a JSON string array or 'none'"
          quit(1)
        var breakers: seq[string]
        for item in arr:
          if item.kind == JString and item.getStr().len > 0:
            breakers.add(item.getStr())
        sampling.drySequenceBreakers = breakers
    of "--seed":
      inc i
      if i >= args.len:
        echo "Error: --seed requires an integer"
        quit(1)
      sampling.seed = some(parseBiggestInt(args[i]).int64)
    of "--lora":
      inc i
      if i >= args.len:
        echo "Error: --lora requires a path[:scale] or 'base'"
        quit(1)
      loraSpecs.add(args[i])
    of "--reasoning-effort":
      inc i
      if i >= args.len:
        echo "Error: --reasoning-effort requires a level (off, low, high, xhigh)"
        quit(1)
      reasoningEffort = args[i]
    of "--prefix-cache":
      prefixCache = true
    of "--host-emb":
      hostEmbMode = hemOn
    of "--no-host-emb":
      hostEmbMode = hemOff
    of "--host-kv":
      hostKv = true
    of "--kv-quant":
      inc i
      if i >= args.len:
        echo "Error: --kv-quant requires f16 or q8_0"
        quit(1)
      kvQuantQ8 = parseKvQuantQ8(args[i])
    of "--prefix-cache-ram-gb":
      inc i
      if i >= args.len:
        echo "Error: --prefix-cache-ram-gb requires a number"
        quit(1)
      prefixCacheRamGb = parseFloat(args[i])
    of "--stream-priority":
      inc i
      if i >= args.len:
        echo "Error: --stream-priority requires high, normal, or low"
        quit(1)
      streamPriority = parseStreamPriority(args[i])
    of "--mmproj":
      inc i
      if i >= args.len:
        echo "Error: --mmproj requires a path or 'auto'"
        quit(1)
      mmprojPath = args[i]
    of "--host-mmproj":
      hostMmprojMode = hemOn
    of "--no-host-mmproj":
      hostMmprojMode = hemOff
    of "--image-max-tokens":
      inc i
      if i >= args.len:
        echo "Error: --image-max-tokens requires a number"
        quit(1)
      imageMaxTokens = parseInt(args[i])
    of "--image":
      inc i
      if i >= args.len:
        echo "Error: --image requires a file path"
        quit(1)
      imagePaths.add(args[i])
    of "--no-vram-check":
      skipVramCheck = true
    of "--profile-stages":
      profileStages = true
    of "--raw":
      rawPrompt = true
    of "--help", "-h":
      echo BenchUsage
      quit(0)
    else:
      echo &"Unknown option: {args[i]}"
      echo BenchUsage
      quit(1)
    inc i

  if modelPath.len == 0:
    echo "Error: no model specified. Use --model or set HIPPO_LEAP_MODEL"
    quit(1)
  if not fileExists(modelPath):
    echo &"Error: model file not found: {modelPath}"
    quit(1)

  echo "Loading model..."
  stdout.flushFile()
  let tLoad0 = epochTime()
  var ctx = loadInferenceContext(modelPath, maxContext, loadMtp = (mtpDrafts > 0), nSlots = batchSize,
                                 hostEmbMode = hostEmbMode, skipVramCheck = skipVramCheck,
                                 kvQuantQ8 = kvQuantQ8, hostKv = hostKv,
                                 prefixCacheRamGb = prefixCacheRamGb,
                                 streamPriority = streamPriority,
                                 mmprojPath = mmprojPath,
                                 hostMmprojMode = hostMmprojMode,
                                 imageMaxTokens = imageMaxTokens)
  defer: unloadInferenceContext(ctx)
  setPrefixCacheEnabled(ctx, prefixCache)
  let loadSec = epochTime() - tLoad0

  let modelName = modelPath.extractFilename()
  echo &"Model: {modelName} (loaded in {loadSec:.1f}s)"
  when UseHippoEngine:
    if ctx.engine.ws.streamPrioritySupported:
      echo &"GPU stream priority: {streamPriorityLabel(ctx.engine.ws.streamPriorityMode)} (active={ctx.engine.ws.streamPriorityActual}, device range greatest={ctx.engine.ws.streamPriorityGreatest}..least={ctx.engine.ws.streamPriorityLeast})"
    if ctx.engine.weights.tokEmbHostMapped:
      let savedMiB = int((ctx.engine.weights.tokEmbSavedBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
      echo &"Host-mapped token_embd.weight: enabled (saved {savedMiB} MiB VRAM)"
    if ctx.engine.weights.hasPleTable and ctx.engine.weights.pleTableBytes > 0'i64:
      let pleMiB = int((ctx.engine.weights.pleTableBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
      if ctx.engine.weights.pleResident:
        if ctx.engine.weights.plePrefaultedBytes > 0'i64:
          let pfMiB = int((ctx.engine.weights.plePrefaultedBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
          echo &"PLE table: resident ({pleMiB} MiB, prefaulted {pfMiB} MiB in {ctx.engine.weights.plePrefaultMs / 1000.0:.2f}s)"
        else:
          echo &"PLE table: resident ({pleMiB} MiB, already cached)"
      else:
        echo &"PLE table: demand-paged mmap ({pleMiB} MiB)"
    if ctx.engine.kv.hostKv:
      echo "Host-mapped KV/indexer cache: enabled (pinned zero-copy host RAM)"
    if ctx.engine.kv.kvQuantQ8:
      echo "KV cache quant: q8_0"
    if ctx.vision.loaded:
      let vMode = if ctx.vision.hostResident: "host-streamed" else: "GPU-resident"
      echo &"Vision projector: {extractFilename(ctx.vision.path)} ({vMode})"
  echo &"Prompt: \"{prompt}\""
  echo &"Max tokens: {maxTokens}"
  echo &"Context: {maxContext}"
  if batchSize > 1:
    echo &"Batch slots: {batchSize}"
  if mtpDrafts > 0:
    echo &"MTP drafts: {mtpDrafts}"
  echo &"Runs: {runs} ({warmup} warmup)"
  stdout.flushFile()

  proc statsLine(label: string, data: seq[float64]): string =
    if data.len == 0: return ""
    var sum = 0.0
    var minVal = data[0]
    var maxVal = data[0]
    for v in data:
      sum += v
      if v < minVal: minVal = v
      if v > maxVal: maxVal = v
    let mean = sum / float64(data.len)
    var variance = 0.0
    for v in data:
      variance += (v - mean) * (v - mean)
    let stddev = sqrt(variance / float64(data.len))
    &"{label}: {mean:.2f} ± {stddev:.2f} tok/s  (min {minVal:.1f}, max {maxVal:.1f})"

  let sweep = if loraSpecs.len > 0: loraSpecs else: @[""]
  for specIdx, spec in sweep:
    if spec.len > 0:
      let (loraPath, loraScale) = parseLoraSpec(spec)
      if loraPath.len == 0:
        clearLora(ctx)
        echo ""
        echo "=== LoRA: none (base model) ==="
      else:
        let tLora0 = epochTime()
        setLora(ctx, loraPath, loraScale)
        let loraSec = epochTime() - tLora0
        let st = activeLoraStatus(ctx)
        echo ""
        echo &"=== LoRA: {st.name} (pairs={st.pairs}, r={st.maxRank}, scale={st.scale:.2f}, loaded in {loraSec:.2f}s) ==="
    elif sweep.len > 1 or specIdx == 0:
      echo ""
    stdout.flushFile()

    let chatOpts = ChatFormatOptions(reasoningEffort: reasoningEffort)
    var imageTurns: seq[ChatTurn]
    if imagePaths.len > 0:
      var imgContent = ""
      for _ in imagePaths:
        imgContent.add("<|vision_start|><|image_pad|><|vision_end|>")
      imgContent.add(prompt)
      imageTurns = @[ChatTurn(role: "user", content: imgContent, images: imagePaths)]

    if profileStages:
      setStageProfileEnabled(false)
    for w in 0 ..< warmup:
      echo &"Warmup {w + 1}/{warmup}..."
      stdout.flushFile()
      if imageTurns.len > 0:
        discard generateTurns(ctx, imageTurns, maxTokens, mtpDrafts = mtpDrafts,
                              sampling = sampling, chatOpts = chatOpts, allowFilePath = true)
        continue
      when UseHippoEngine:
        if batchSize > 1:
          discard generateBatchBench(ctx, prompt, maxTokens, batchSize, rawPrompt = rawPrompt,
                                     mtpDrafts = mtpDrafts, sampling = sampling, chatOpts = chatOpts)
          continue
      discard generate(ctx, prompt, maxTokens, rawPrompt = rawPrompt,
                       mtpDrafts = mtpDrafts, sampling = sampling, chatOpts = chatOpts)

    echo ""
    echo " Run  Prompt  PP(ms)  pp tok/s  Tokens  Time(ms)   tok/s   GPU(ms)  gpu tok/s"
    stdout.flushFile()

    var ppToksSec: seq[float64]
    var toksSec: seq[float64]
    var gpuToksSec: seq[float64]
    var lastText = ""
    var lastMtpSteps = 0
    var lastMtpDrafts = 0
    var lastMtpAccepted = 0

    if profileStages:
      setStageProfileEnabled(true)
      resetStageProfile()

    for r in 0 ..< runs:
      let res = block:
        if imageTurns.len > 0:
          generateTurns(ctx, imageTurns, maxTokens, mtpDrafts = mtpDrafts,
                        sampling = sampling, chatOpts = chatOpts, allowFilePath = true)
        else:
          when UseHippoEngine:
            if batchSize > 1:
              generateBatchBench(ctx, prompt, maxTokens, batchSize, rawPrompt = rawPrompt,
                                 mtpDrafts = mtpDrafts, sampling = sampling, chatOpts = chatOpts)
            else:
              generate(ctx, prompt, maxTokens, rawPrompt = rawPrompt,
                       mtpDrafts = mtpDrafts, sampling = sampling, chatOpts = chatOpts)
          else:
            generate(ctx, prompt, maxTokens, rawPrompt = rawPrompt,
                     mtpDrafts = mtpDrafts, sampling = sampling, chatOpts = chatOpts)
      lastText = res.text
      lastMtpSteps = res.mtpSteps
      lastMtpDrafts = res.mtpDrafts
      lastMtpAccepted = res.mtpAccepted
      let ppTps = if res.prefillMs > 0 and res.promptTokens > 0:
        float64(res.promptTokens) / (res.prefillMs / 1000.0)
      else:
        0.0
      let decodeTokens = res.completionTokens - batchSize
      let tps = if res.elapsedMs > 0:
        float64(if batchSize > 1: decodeTokens else: res.completionTokens) / (res.elapsedMs / 1000.0)
      else:
        0.0
      let gpuTps = if res.gpuMs > 0 and decodeTokens > 0:
        float64(decodeTokens) / (res.gpuMs / 1000.0)
      else:
        0.0
      ppToksSec.add(ppTps)
      toksSec.add(tps)
      gpuToksSec.add(gpuTps)
      echo &"{r + 1:>4}  {res.promptTokens:>6}  {res.prefillMs:>6.1f}  {ppTps:>8.1f}  {res.completionTokens:>6}  {res.elapsedMs:>8.1f}  {tps:>6.1f}  {res.gpuMs:>7.1f}  {gpuTps:>9.1f}"
      stdout.flushFile()

    echo ""
    echo statsLine("PP  ", ppToksSec)
    echo statsLine("Wall", toksSec)
    echo statsLine("GPU ", gpuToksSec)
    if lastMtpSteps > 0 and lastMtpDrafts > 0:
      let accRate = 100.0 * float64(lastMtpAccepted) / float64(lastMtpDrafts)
      let tokPerStep = float64(lastMtpAccepted + lastMtpSteps) / float64(lastMtpSteps)
      echo &"MTP : {lastMtpAccepted}/{lastMtpDrafts} drafts accepted ({accRate:.1f}%), {tokPerStep:.2f} tok/step over {lastMtpSteps} steps"
    if profileStages:
      printStageProfileSummary()
    echo ""
    echo "Output: ", lastText
