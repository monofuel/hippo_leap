## HTTP server entry point exposing OpenAI Chat Completions, Responses API, and LoRA routes.

import
  std/[atomics, locks, os, posix, strformat, strutils, times],
  mummy, mummy/routers,
  ./[common, config, handlers, inference, ple_prefault, safetensors, scheduler]

const
  DrainPollMs = 50
  DrainGraceSeconds = 15.0
  HttpBindPollMs = 5
  HttpBindTimeoutSeconds = 10.0

when defined(posix):
  proc posixExitNow(code: cint) {.importc: "_exit", header: "<unistd.h>", noreturn.}

var
  ctx: InferenceContext
  sigStopFlag {.volatile.}: cint = 0
  drainThread: Thread[void]
  httpServeThread: Thread[void]
  httpServeTarget: Server = nil
  httpServeAddr: string = ""
  httpServePort: int = 0
  httpBindFailed: Atomic[bool]
  httpBindErrLock: Lock
  httpBindErrInit: bool = false
  httpBindErrMsg: string = ""

proc initHttpBindState() =
  ## Initialize synchronization state for background HTTP listener startup.
  if not httpBindErrInit:
    initLock(httpBindErrLock)
    httpBindErrInit = true
  httpBindFailed.store(false, moRelease)
  acquire(httpBindErrLock)
  httpBindErrMsg = ""
  release(httpBindErrLock)

proc handleShutdownSignal(sig: cint) {.noconv.} =
  ## Signal-safe POSIX handler that marks the server for graceful drain on SIGTERM/SIGINT.
  discard sig
  sigStopFlag = 1

proc drainWatcherBody() {.gcsafe.} =
  ## Monitor shutdown signals or /admin/drain, wait for active requests to finish, then exit cleanly.
  {.cast(gcsafe).}:
    while sigStopFlag == 0 and not isDrainRequested():
      sleep(DrainPollMs)

    let prevState = getServerState()
    requestServerDrain()
    requestPlePrefaultStop()
    let tStart = epochTime()
    let activeNow = getActiveRequests()
    if prevState == ssLoading:
      echo &"[hippo_leap] Drain requested during loading (active_requests={activeNow}); shutting down."
    else:
      echo &"[hippo_leap] Drain requested (active_requests={activeNow}); waiting up to {int(DrainGraceSeconds)}s..."
    stdout.flushFile()

    while getActiveRequests() > 0 and (epochTime() - tStart) < DrainGraceSeconds:
      sleep(DrainPollMs)

    let remaining = getActiveRequests()
    if prevState != ssLoading:
      if remaining == 0:
        echo "[hippo_leap] All active requests drained cleanly; shutting down."
      else:
        echo &"[hippo_leap] Drain grace elapsed with {remaining} active request(s); shutting down."
      stdout.flushFile()

    let sched = takeSchedulerForShutdown()
    if sched != nil:
      stopBatchScheduler(sched, abortActive = remaining > 0)
    stdout.flushFile()
    stderr.flushFile()
    when defined(posix):
      posixExitNow(0)
    else:
      quit(0)

proc drainWatcherThread() {.thread.} =
  ## Thread trampoline for graceful drain supervision.
  drainWatcherBody()

proc httpServeThreadBody() {.thread.} =
  ## Run Mummy's blocking accept/select loop on a dedicated thread so model loading runs on the main thread.
  {.cast(gcsafe).}:
    try:
      httpServeTarget.serve(Port(httpServePort), address = httpServeAddr)
    except CatchableError as e:
      acquire(httpBindErrLock)
      httpBindErrMsg = e.msg
      release(httpBindErrLock)
      httpBindFailed.store(true, moRelease)

proc isServerListening*(server: Server): bool =
  ## Non-blocking check whether Mummy's server has bound its listening socket and entered its accept loop.
  try:
    server.waitUntilReady(timeout = -1.0)
    true
  except MummyError:
    false

proc waitForHttpBind(server: Server, timeoutSec = HttpBindTimeoutSeconds) =
  ## Wait until the background HTTP listener binds its socket, or raise immediately on bind failure.
  let t0 = epochTime()
  while true:
    if httpBindFailed.load(moAcquire):
      var errMsg = "HTTP server bind failed"
      acquire(httpBindErrLock)
      if httpBindErrMsg.len > 0:
        errMsg = httpBindErrMsg
      release(httpBindErrLock)
      raise newException(MummyError, errMsg)
    if isServerListening(server):
      return
    if (epochTime() - t0) >= timeoutSec:
      raise newException(MummyError, "Timed out waiting for HTTP listener to bind")
    sleep(HttpBindPollMs)

proc formatDisplayUrl(address: string, port: int): string =
  ## Return a clickable loopback URL for wildcard binds or the configured host URL.
  if address == "0.0.0.0" or address == "::" or address.len == 0:
    return &"http://127.0.0.1:{port}/"
  if ':' in address and not address.startsWith("["):
    return &"http://[{address}]:{port}/"
  &"http://{address}:{port}/"

proc buildServerRouter*(): Router =
  ## Build the standard OpenAI-compatible HTTP router for hippo_leap serving and tests.
  result.get("/health", healthHandler)
  result.get("/healthz", healthHandler)
  result.get("/v1/health", healthHandler)
  result.post("/admin/drain", drainHandler)
  result.get("/v1/models", listModelsHandler)
  result.post("/v1/chat/completions", chatCompletionsHandler)
  result.post("/v1/responses", createResponseHandler)
  result.get("/v1/responses/@id", getResponseHandler)
  result.addRoute("DELETE", "/v1/responses/@id", deleteResponseHandler)
  result.get("/v1/loras", listLorasHandler)
  result.post("/v1/loras/load", loadLoraHandler)
  result.post("/v1/loras/unload", unloadLoraHandler)
  result.notFoundHandler = notFoundHandler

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

when UseHippoEngine:
  proc maybeStartPleBackgroundPrefault(w: GpuModelWeights) =
    ## Evaluate post-load PLE prefault policy and start a non-blocking background warmer when safe.
    if not w.hasPleTable or w.pleTableBytes <= 0'i64:
      return
    let pleMiB = int((w.pleTableBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
    if w.pleResident:
      return
    let pleSpan = int64(w.pleRangeEnd - w.pleRangeStart)
    if pleSpan <= 0'i64 or w.pleMmapBase == nil:
      echo &"PLE table on demand-paged mmap: {pleMiB} MiB (background prefault unavailable)"
      stdout.flushFile()
      return
    let mount = inspectPathMount(w.pleShardPath)
    let availRam = linuxAvailRamBytes()
    let envOpt = getEnv("HIPPO_LEAP_PREFAULT_PLE", "")
    let decision = evaluatePlePrefaultPolicy(pleSpan, availRam, mount, envOpt)
    if decision.shouldRun and not decision.syncMode:
      if startPleBackgroundPrefault(w.pleMmapBase, w.pleShardPath, w.pleRangeStart, w.pleRangeEnd,
                                    hasFsc = mount.hasFsc):
        echo &"PLE table background prefault started: {pleMiB} MiB ({decision.reason}; server already ready)"
      else:
        echo &"PLE table on demand-paged mmap: {pleMiB} MiB (background prefault not started)"
    else:
      echo &"PLE table on demand-paged mmap: {pleMiB} MiB (background prefault skipped: {decision.reason})"
    stdout.flushFile()

proc runServer*(cfg: ServerConfig) =
  ## Start the mummy HTTP server immediately in loading state (503 /health), then load the model and transition to ready.
  initServerState()
  resetServerLifecycle(ssLoading)
  resetPlePrefaultStop()
  initHttpBindState()

  let effectiveSlots = when UseHippoEngine: clamp(cfg.parallelSlots, 1, 8) else: 1
  inferCtx = nil
  inferScheduler = nil
  inferDefaultMaxTokens = cfg.maxTokens
  inferMtpDrafts = cfg.mtpDrafts
  inferMaxContext = cfg.maxContextLen
  inferConfiguredSlots = effectiveSlots
  inferKvQuant = if cfg.kvQuantQ8: "q8_0" else: "f16"
  inferBaseModelId = if cfg.modelPath.len > 0: extractFilename(cfg.modelPath) else: ""
  inferServedModelName = cfg.servedModelName.strip()
  inferPenaltyLastN = max(0, cfg.penaltyLastN)
  inferStartupLoraActive = false
  inferStartupLoraName = ""
  inferStartupLoraPath = ""

  echo &"Starting hippo_leap {Version} (bind {cfg.address}:{cfg.port})"
  stdout.flushFile()

  sigStopFlag = 0
  var sa: Sigaction
  sa.sa_handler = handleShutdownSignal
  discard sigemptyset(sa.sa_mask)
  sa.sa_flags = 0
  discard sigaction(SIGTERM, sa, nil)
  discard sigaction(SIGINT, sa, nil)
  createThread(drainThread, drainWatcherThread)

  var router = buildServerRouter()
  let server = createHttpServer(router.toHandler())
  let url = formatDisplayUrl(cfg.address, cfg.port)
  httpServeTarget = server
  httpServeAddr = cfg.address
  httpServePort = cfg.port
  createThread(httpServeThread, httpServeThreadBody)
  waitForHttpBind(server)
  echo &"HTTP listener bound at {url} ({cfg.address}:{cfg.port}, state=loading, max_body_mb={DefaultMaxBodyLen div (1024 * 1024)}, max_headers_kb={DefaultMaxHeadersLen div 1024})"
  stdout.flushFile()

  if cfg.modelPath.len > 0:
    var localSched: BatchScheduler = nil
    try:
      echo &"Loading model: {cfg.modelPath}"
      stdout.flushFile()
      let t0 = epochTime()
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
      echo &"Model loaded in {epochTime() - t0:.1f}s: {inferBaseModelId} ({ctx.model.hparams.arch}, {ctx.model.hparams.nLayer} layers, {ctx.model.hparams.nVocab} vocab)"
      when UseHippoEngine:
        if ctx.engine.ws.streamPrioritySupported:
          echo &"GPU stream priority: {streamPriorityLabel(ctx.engine.ws.streamPriorityMode)} (active={ctx.engine.ws.streamPriorityActual}, device range greatest={ctx.engine.ws.streamPriorityGreatest}..least={ctx.engine.ws.streamPriorityLeast})"
        else:
          echo &"GPU stream priority: {streamPriorityLabel(ctx.engine.ws.streamPriorityMode)} (device priority range unavailable; using default stream)"
        if ctx.engine.weights.tokEmbHostMapped:
          let savedMiB = int((ctx.engine.weights.tokEmbSavedBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
          echo &"Host-mapped token_embd.weight enabled (saved {savedMiB} MiB VRAM)"
        if ctx.engine.weights.hasPleTable and ctx.engine.weights.pleTableBytes > 0'i64 and ctx.engine.weights.pleResident:
          let pleMiB = int((ctx.engine.weights.pleTableBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
          if ctx.engine.weights.plePrefaultedBytes > 0'i64:
            let pfMiB = int((ctx.engine.weights.plePrefaultedBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
            echo &"PLE table resident in host RAM: {pleMiB} MiB (prefaulted {pfMiB} MiB in {ctx.engine.weights.plePrefaultMs / 1000.0:.2f}s)"
          else:
            echo &"PLE table resident in host RAM: {pleMiB} MiB (already cached)"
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
          localSched = startBatchScheduler(addr ctx, effectiveSlots, mtpDrafts = cfg.mtpDrafts)
          if cfg.mtpDrafts > 0 and hasMtp(ctx.engine):
            echo &"Continuous batching enabled: {effectiveSlots} parallel slots (MTP {cfg.mtpDrafts} drafts/step)"
          else:
            echo &"Continuous batching enabled: {effectiveSlots} parallel slots"

      if cfg.loraDir.len > 0:
        let discovered = discoverLoraAdapters(cfg.loraDir)
        for entry in discovered:
          registerLora(entry.name, entry.path)
        echo &"Discovered {discovered.len} LoRA adapter(s) in {cfg.loraDir}"

      var startupLoraActive = false
      var startupLoraName = ""
      var startupLoraPath = ""
      if cfg.loraPath.len > 0:
        let (loraPath, loraScale) = parseLoraSpec(cfg.loraPath)
        if loraPath.len > 0:
          let tLora = epochTime()
          let loraName = extractFilename(loraPath.strip(trailing = true, chars = {'/'}))
          setLora(ctx, loraPath, loraScale, adapterName = loraName)
          registerLora(loraName, loraPath, loraScale)
          let st = activeLoraStatus(ctx)
          startupLoraActive = st.active
          startupLoraName = st.name
          startupLoraPath = st.path
          echo &"LoRA active: {st.name} ({st.pairs} pairs, r={st.maxRank}, scale={st.scale:.2f}) loaded in {epochTime() - tLora:.2f}s"

      if not publishInferenceReady(addr ctx, localSched, startupLoraActive, startupLoraName, startupLoraPath):
        if localSched != nil:
          stopBatchScheduler(localSched, abortActive = true)
        stdout.flushFile()
        stderr.flushFile()
        when defined(posix):
          posixExitNow(0)
        else:
          quit(0)

      echo &"Served model ID: {currentServedModelId()}"
      echo &"Server ready at {url} (listening on {cfg.address}:{cfg.port}, state=ready)"
      stdout.flushFile()
      when UseHippoEngine:
        maybeStartPleBackgroundPrefault(ctx.engine.weights)
    except CatchableError as e:
      stderr.writeLine(&"[hippo_leap] ERROR: Startup failed while loading model: {e.msg}")
      stderr.flushFile()
      requestPlePrefaultStop()
      if localSched != nil:
        stopBatchScheduler(localSched, abortActive = true)
      when defined(posix):
        posixExitNow(1)
      else:
        quit(1)
  else:
    echo "WARNING: No model path set. Inference will be unavailable."
    echo "Set HIPPO_LEAP_MODEL=/path/to/model.gguf to enable inference."
    if not markServerReady():
      when defined(posix):
        posixExitNow(0)
      else:
        quit(0)
    echo &"Server ready at {url} (listening on {cfg.address}:{cfg.port}, state=ready, no model loaded)"
    stdout.flushFile()

  joinThread(httpServeThread)
