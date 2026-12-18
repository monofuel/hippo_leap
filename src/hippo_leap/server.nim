## HTTP server entry point exposing OpenAI Chat Completions, Responses API, and LoRA routes.

import
  std/[os, posix, strformat, strutils, times],
  mummy, mummy/routers,
  ./[common, config, handlers, inference, safetensors, scheduler]

const
  DrainPollMs = 50
  DrainGraceSeconds = 15.0

when defined(posix):
  proc posixExitNow(code: cint) {.importc: "_exit", header: "<unistd.h>", noreturn.}

var
  ctx: InferenceContext
  sigStopFlag {.volatile.}: cint = 0
  drainThread: Thread[void]

proc handleShutdownSignal(sig: cint) {.noconv.} =
  ## Signal-safe POSIX handler that marks the server for graceful drain on SIGTERM/SIGINT.
  discard sig
  sigStopFlag = 1

proc drainWatcherBody() {.gcsafe.} =
  ## Monitor shutdown signals or /admin/drain, wait for active requests to finish, then exit cleanly.
  {.cast(gcsafe).}:
    while sigStopFlag == 0 and not isDrainRequested():
      sleep(DrainPollMs)

    requestServerDrain()
    let tStart = epochTime()
    let activeNow = getActiveRequests()
    echo &"[hippo_leap] Drain requested (active_requests={activeNow}); waiting up to {int(DrainGraceSeconds)}s..."
    stdout.flushFile()

    while getActiveRequests() > 0 and (epochTime() - tStart) < DrainGraceSeconds:
      sleep(DrainPollMs)

    let remaining = getActiveRequests()
    if remaining == 0:
      echo "[hippo_leap] All active requests drained cleanly; shutting down."
    else:
      echo &"[hippo_leap] Drain grace elapsed with {remaining} active request(s); shutting down."
    stdout.flushFile()

    if inferScheduler != nil:
      stopBatchScheduler(inferScheduler, abortActive = remaining > 0)
      inferScheduler = nil
    stdout.flushFile()
    stderr.flushFile()
    when defined(posix):
      posixExitNow(0)
    else:
      quit(0)

proc drainWatcherThread() {.thread.} =
  ## Thread trampoline for graceful drain supervision.
  drainWatcherBody()

proc formatDisplayUrl(address: string, port: int): string =
  ## Return a clickable loopback URL for wildcard binds or the configured host URL.
  if address == "0.0.0.0" or address == "::" or address.len == 0:
    return &"http://127.0.0.1:{port}/"
  if ':' in address and not address.startsWith("["):
    return &"http://[{address}]:{port}/"
  &"http://{address}:{port}/"

proc createHttpServer*(handler: RequestHandler,
                       logHandler: LogHandler = nil,
                       workerThreads = DefaultServerWorkerThreads,
                       maxBodyLen = DefaultMaxBodyLen,
                       maxHeadersLen = DefaultMaxHeadersLen): Server =
  ## Create the Mummy HTTP server with raised body and header limits for 262k contexts and base64 vision payloads.
  newServer(handler,
            logHandler = logHandler,
            workerThreads = workerThreads,
            maxHeadersLen = maxHeadersLen,
            maxBodyLen = maxBodyLen,
            tcpNoDelay = true)

proc runServer*(cfg: ServerConfig) =
  ## Start the mummy HTTP server with OpenAI-compatible Chat, Responses, and LoRA routes.
  initServerState()
  setServerState(ssLoading)
  inferDefaultMaxTokens = cfg.maxTokens
  inferMtpDrafts = cfg.mtpDrafts
  inferMaxContext = cfg.maxContextLen
  inferKvQuant = if cfg.kvQuantQ8: "q8_0" else: "f16"
  inferServedModelName = cfg.servedModelName.strip()
  inferPenaltyLastN = max(0, cfg.penaltyLastN)
  inferStartupLoraActive = false
  inferStartupLoraName = ""
  inferStartupLoraPath = ""

  echo &"Starting hippo_leap {Version} (bind {cfg.address}:{cfg.port})"
  stdout.flushFile()

  if cfg.modelPath.len > 0:
    echo &"Loading model: {cfg.modelPath}"
    stdout.flushFile()
    let t0 = epochTime()
    let effectiveSlots = when UseHippoEngine: clamp(cfg.parallelSlots, 1, 8) else: 1
    ctx = loadInferenceContext(cfg.modelPath, cfg.maxContextLen,
                               loadMtp = (cfg.mtpDrafts > 0),
                               nSlots = effectiveSlots,
                               hostEmbMode = cfg.hostEmbMode,
                               skipVramCheck = cfg.skipVramCheck,
                               kvQuantQ8 = cfg.kvQuantQ8,
                               hostKv = cfg.hostKv,
                               prefixCacheRamGb = cfg.prefixCacheRamGb,
                               streamPriority = cfg.streamPriority,
                               mmprojPath = cfg.mmprojPath,
                               hostMmprojMode = cfg.hostMmprojMode,
                               imageMaxTokens = cfg.imageMaxTokens)
    inferCtx = addr ctx
    inferBaseModelId = extractFilename(cfg.modelPath)
    echo &"Model loaded in {epochTime() - t0:.1f}s: {inferBaseModelId} ({ctx.model.hparams.arch}, {ctx.model.hparams.nLayer} layers, {ctx.model.hparams.nVocab} vocab)"
    when UseHippoEngine:
      if ctx.engine.ws.streamPrioritySupported:
        echo &"GPU stream priority: {streamPriorityLabel(ctx.engine.ws.streamPriorityMode)} (active={ctx.engine.ws.streamPriorityActual}, device range greatest={ctx.engine.ws.streamPriorityGreatest}..least={ctx.engine.ws.streamPriorityLeast})"
      else:
        echo &"GPU stream priority: {streamPriorityLabel(ctx.engine.ws.streamPriorityMode)} (device priority range unavailable; using default stream)"
      if ctx.engine.weights.tokEmbHostMapped:
        let savedMiB = int((ctx.engine.weights.tokEmbSavedBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
        echo &"Host-mapped token_embd.weight enabled (saved {savedMiB} MiB VRAM)"
      if ctx.engine.weights.hasPleTable and ctx.engine.weights.pleTableBytes > 0'i64:
        let pleMiB = int((ctx.engine.weights.pleTableBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
        if ctx.engine.weights.pleResident:
          if ctx.engine.weights.plePrefaultedBytes > 0'i64:
            let pfMiB = int((ctx.engine.weights.plePrefaultedBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
            echo &"PLE table resident in host RAM: {pleMiB} MiB (prefaulted {pfMiB} MiB in {ctx.engine.weights.plePrefaultMs / 1000.0:.2f}s)"
          else:
            echo &"PLE table resident in host RAM: {pleMiB} MiB (already cached)"
        else:
          echo &"PLE table on demand-paged mmap: {pleMiB} MiB (startup prefault skipped)"
      if ctx.engine.kv.hostKv:
        echo "Host-mapped KV/indexer cache enabled (pinned zero-copy host RAM; idxKPool in VRAM)"
      if ctx.engine.kv.kvQuantQ8:
        echo "Quantized KV cache enabled: q8_0"
      if ctx.engine.prefixCacheMaxBytes > 0'i64:
        let budgetGiB = float64(ctx.engine.prefixCacheMaxBytes) / (1024.0 * 1024.0 * 1024.0)
        echo &"Pinned Host-RAM LRU prefix-state cache enabled (budget: {budgetGiB:.1f} GiB)"
      else:
        echo "Pinned Host-RAM LRU prefix-state cache disabled (budget: 0 GiB)"
      if ctx.vision.loaded:
        let vMode = if ctx.vision.hostResident: "host-streamed (~0 persistent VRAM)" else: "GPU-resident"
        echo &"Vision projector loaded: {extractFilename(ctx.vision.path)} ({ctx.vision.cfg.projectorType}, {ctx.vision.cfg.nLayer} layers, {ctx.vision.cfg.nEmb}->{ctx.vision.cfg.projDim}, {vMode})"
    if cfg.mtpDrafts > 0:
      echo &"MTP speculative decoding enabled: {cfg.mtpDrafts} draft tokens/step"
    when UseHippoEngine:
      if effectiveSlots > 1:
        inferScheduler = startBatchScheduler(addr ctx, effectiveSlots, mtpDrafts = cfg.mtpDrafts)
        if cfg.mtpDrafts > 0 and hasMtp(ctx.engine):
          echo &"Continuous batching enabled: {effectiveSlots} parallel slots (MTP {cfg.mtpDrafts} drafts/step)"
        else:
          echo &"Continuous batching enabled: {effectiveSlots} parallel slots"

    if cfg.loraDir.len > 0:
      let discovered = discoverLoraAdapters(cfg.loraDir)
      for entry in discovered:
        registerLora(entry.name, entry.path)
      echo &"Discovered {discovered.len} LoRA adapter(s) in {cfg.loraDir}"

    if cfg.loraPath.len > 0:
      let (loraPath, loraScale) = parseLoraSpec(cfg.loraPath)
      if loraPath.len > 0:
        let tLora = epochTime()
        let loraName = extractFilename(loraPath.strip(trailing = true, chars = {'/'}))
        setLora(ctx, loraPath, loraScale, adapterName = loraName)
        registerLora(loraName, loraPath, loraScale)
        let st = activeLoraStatus(ctx)
        inferStartupLoraActive = st.active
        inferStartupLoraName = st.name
        inferStartupLoraPath = st.path
        echo &"LoRA active: {st.name} ({st.pairs} pairs, r={st.maxRank}, scale={st.scale:.2f}) loaded in {epochTime() - tLora:.2f}s"
    echo &"Served model ID: {currentServedModelId()}"
  else:
    echo "WARNING: No model path set. Inference will be unavailable."
    echo "Set HIPPO_LEAP_MODEL=/path/to/model.gguf to enable inference."

  setServerState(ssReady)
  var sa: Sigaction
  sa.sa_handler = handleShutdownSignal
  discard sigemptyset(sa.sa_mask)
  sa.sa_flags = 0
  discard sigaction(SIGTERM, sa, nil)
  discard sigaction(SIGINT, sa, nil)
  createThread(drainThread, drainWatcherThread)

  var router: Router
  router.get("/health", healthHandler)
  router.get("/healthz", healthHandler)
  router.get("/v1/health", healthHandler)
  router.post("/admin/drain", drainHandler)
  router.get("/v1/models", listModelsHandler)
  router.post("/v1/chat/completions", chatCompletionsHandler)
  router.post("/v1/responses", createResponseHandler)
  router.get("/v1/responses/@id", getResponseHandler)
  router.addRoute("DELETE", "/v1/responses/@id", deleteResponseHandler)
  router.get("/v1/loras", listLorasHandler)
  router.post("/v1/loras/load", loadLoraHandler)
  router.post("/v1/loras/unload", unloadLoraHandler)
  router.notFoundHandler = notFoundHandler

  let server = createHttpServer(router.toHandler())
  let url = formatDisplayUrl(cfg.address, cfg.port)
  echo &"Starting server at {url} (listening on {cfg.address}:{cfg.port}, max_body_mb={DefaultMaxBodyLen div (1024 * 1024)}, max_headers_kb={DefaultMaxHeadersLen div 1024})"
  stdout.flushFile()
  server.serve(Port(cfg.port), address = cfg.address)
