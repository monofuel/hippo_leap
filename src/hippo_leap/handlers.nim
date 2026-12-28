## HTTP request handlers for OpenAI Chat Completions, Responses API, and Runtime LoRA management.

import
  std/[algorithm, json, locks, options, os, strformat, strutils, tables, times],
  jsony, mummy,
  openai_leap/common as oai_common,
  ./[common, config, inference, responses_api, sampling, scheduler, tokenizer]

type
  ServerState* = enum
    ssLoading = "loading"
    ssReady = "ready"
    ssDraining = "draining"

  RegisteredLora* = object
    name*: string
    path*: string
    scale*: float32

var
  inferCtx*: ptr InferenceContext
  inferScheduler*: BatchScheduler = nil
  inferMtpDrafts*: int = 0
  inferDefaultMaxTokens*: int = 256
  inferMaxContext*: int = 0
  inferConfiguredSlots*: int = 1
  inferKvQuant*: string = "f16"
  inferBaseModelId*: string = ""
  inferServedModelName*: string = ""
  inferPenaltyLastN*: int = 0
  inferStartupLoraActive*: bool = false
  inferStartupLoraName*: string = ""
  inferStartupLoraPath*: string = ""
  responseStore*: ResponseStore
  loraRegLock*: Lock
  loraRegInitialized*: bool = false
  loraRegistry*: Table[string, RegisteredLora]
  serverStateLock*: Lock
  serverStateInit*: bool = false
  serverLifecycleState*: ServerState = ssReady
  activeRequestCount*: int = 0
  serverDrainRequested*: bool = false

proc initServerState*() =
  ## Initialize thread-safe response store, lifecycle state, and LoRA adapter registry.
  initResponseStore(responseStore)
  if not loraRegInitialized:
    initLock(loraRegLock)
    loraRegistry = initTable[string, RegisteredLora]()
    loraRegInitialized = true
  if not serverStateInit:
    initLock(serverStateLock)
    serverStateInit = true

proc setServerState*(state: ServerState) =
  ## Set the HTTP server lifecycle state (loading, ready, or draining).
  initServerState()
  acquire(serverStateLock)
  serverLifecycleState = state
  if state == ssDraining:
    serverDrainRequested = true
  release(serverStateLock)

proc resetServerLifecycle*(state: ServerState = ssLoading) =
  ## Reset lifecycle state, active count, and drain flag at server startup or in tests.
  initServerState()
  acquire(serverStateLock)
  serverLifecycleState = state
  serverDrainRequested = (state == ssDraining)
  activeRequestCount = 0
  release(serverStateLock)

proc markServerReady*(): bool =
  ## Transition the server from loading to ready unless drain/shutdown was already requested.
  initServerState()
  acquire(serverStateLock)
  defer: release(serverStateLock)
  if serverDrainRequested or serverLifecycleState == ssDraining:
    return false
  serverLifecycleState = ssReady
  true

proc publishInferenceReady*(ctxPtr: ptr InferenceContext, sched: BatchScheduler,
                            startupLoraActive: bool, startupLoraName, startupLoraPath: string): bool =
  ## Atomically publish loaded inference globals and transition to ready unless draining.
  initServerState()
  acquire(serverStateLock)
  defer: release(serverStateLock)
  if serverDrainRequested or serverLifecycleState == ssDraining:
    return false
  inferCtx = ctxPtr
  inferScheduler = sched
  inferStartupLoraActive = startupLoraActive
  inferStartupLoraName = startupLoraName
  inferStartupLoraPath = startupLoraPath
  serverLifecycleState = ssReady
  true

proc takeSchedulerForShutdown*(): BatchScheduler =
  ## Atomically detach the active batch scheduler pointer for safe shutdown.
  if not serverStateInit:
    result = inferScheduler
    inferScheduler = nil
    return
  acquire(serverStateLock)
  result = inferScheduler
  inferScheduler = nil
  release(serverStateLock)

proc getServerState*(): ServerState =
  ## Return the current HTTP server lifecycle state.
  if not serverStateInit:
    return serverLifecycleState
  acquire(serverStateLock)
  result = serverLifecycleState
  release(serverStateLock)

proc getActiveRequests*(): int =
  ## Return the number of currently executing inference HTTP requests.
  if not serverStateInit:
    return 0
  acquire(serverStateLock)
  result = activeRequestCount
  release(serverStateLock)

proc isDrainRequested*(): bool =
  ## Return true when a graceful drain has been triggered via /admin/drain or signal.
  if not serverStateInit:
    return serverDrainRequested
  acquire(serverStateLock)
  result = serverDrainRequested
  release(serverStateLock)

proc requestServerDrain*() =
  ## Transition the server into draining mode so /health returns 503 and new requests are rejected.
  initServerState()
  acquire(serverStateLock)
  serverLifecycleState = ssDraining
  serverDrainRequested = true
  release(serverStateLock)

proc beginActiveRequest*(): bool =
  ## Atomically admit a new inference request when ready, or return false when loading/draining.
  initServerState()
  acquire(serverStateLock)
  if serverLifecycleState != ssReady:
    release(serverStateLock)
    return false
  inc activeRequestCount
  release(serverStateLock)
  true

proc endActiveRequest*() =
  ## Release one active inference request slot after completion or error.
  if not serverStateInit:
    return
  acquire(serverStateLock)
  if activeRequestCount > 0:
    dec activeRequestCount
  release(serverStateLock)

proc registerLora*(name, path: string, scale: float32 = 1.0'f32) =
  ## Register a named LoRA adapter for per-request model selection and /v1/models listing.
  initServerState()
  acquire(loraRegLock)
  defer: release(loraRegLock)
  loraRegistry[name] = RegisteredLora(name: name, path: path, scale: scale)

proc listRegisteredLoras*(): seq[RegisteredLora] =
  ## Return all registered LoRA adapters sorted by name.
  if not loraRegInitialized:
    return @[]
  acquire(loraRegLock)
  defer: release(loraRegLock)
  for v in loraRegistry.values:
    result.add(v)
  result.sort(proc(a, b: RegisteredLora): int = cmp(a.name, b.name))

proc lookupRegisteredLora*(modelName: string): tuple[found: bool, clearToBase: bool, entry: RegisteredLora] =
  ## Resolve a requested model name to either a registered LoRA, an explicit base-model reset, or no change.
  let trimmed = modelName.strip()
  if trimmed.len == 0:
    return (false, false, RegisteredLora())
  let lower = trimmed.toLowerAscii()
  if lower in ["base", "none"]:
    return (false, true, RegisteredLora())
  if not loraRegInitialized:
    return (false, false, RegisteredLora())

  acquire(loraRegLock)
  defer: release(loraRegLock)
  if loraRegistry.hasKey(trimmed):
    return (true, false, loraRegistry[trimmed])
  let colonIdx = trimmed.find(':')
  if colonIdx > 0 and colonIdx < trimmed.len - 1:
    let suffix = trimmed[colonIdx + 1 .. ^1]
    if suffix.toLowerAscii() in ["base", "none"]:
      return (false, true, RegisteredLora())
    if loraRegistry.hasKey(suffix):
      return (true, false, loraRegistry[suffix])
  if inferBaseModelId.len > 0 and trimmed.startsWith(inferBaseModelId & "+"):
    let suffix = trimmed[inferBaseModelId.len + 1 .. ^1]
    if loraRegistry.hasKey(suffix):
      return (true, false, loraRegistry[suffix])
  if inferBaseModelId.len > 0 and trimmed == inferBaseModelId and
     trimmed != inferServedModelName and loraRegistry.len > 0:
    return (false, true, RegisteredLora())
  (false, false, RegisteredLora())

proc currentServedModelId*(): string =
  ## Return the currently active served model identifier based on server config and loaded LoRA state.
  var activeLora = false
  var activeName = ""
  var activePath = ""
  if getServerState() != ssLoading and inferCtx != nil and inferCtx[].loaded:
    let st = activeLoraStatus(inferCtx[])
    activeLora = st.active
    activeName = st.name
    activePath = st.path
  resolveServedModelId(
    inferBaseModelId, inferServedModelName,
    inferStartupLoraActive, inferStartupLoraName, inferStartupLoraPath,
    activeLora, activeName, activePath,
  )

proc resolveBatchLoraReq*(modelName: string): BatchLoraReq =
  ## Resolve a requested model name into a deferred LoRA swap specification for the batch scheduler.
  let resolved = lookupRegisteredLora(modelName)
  if resolved.clearToBase:
    return BatchLoraReq(change: true, clearToBase: true)
  if resolved.found:
    return BatchLoraReq(
      change: true,
      clearToBase: false,
      path: resolved.entry.path,
      name: resolved.entry.name,
      scale: resolved.entry.scale,
    )
  BatchLoraReq(change: false)

proc resolveRequestServedModel*(requestedModel: string): string =
  ## Return the served model ID that will execute for requestedModel, including deferred scheduler LoRA swaps.
  if inferScheduler != nil:
    let loraReq = resolveBatchLoraReq(requestedModel)
    if loraReq.change:
      if loraReq.clearToBase:
        return resolveServedModelId(
          inferBaseModelId, inferServedModelName,
          inferStartupLoraActive, inferStartupLoraName, inferStartupLoraPath,
          activeLora = false, activeLoraName = "", activeLoraPath = "",
        )
      return resolveServedModelId(
        inferBaseModelId, inferServedModelName,
        inferStartupLoraActive, inferStartupLoraName, inferStartupLoraPath,
        activeLora = true, activeLoraName = loraReq.name, activeLoraPath = loraReq.path,
      )
  currentServedModelId()

proc applyModelLoraSelection(modelName: string) =
  ## Hot-swap or unload the active GPU LoRA adapter when modelName explicitly selects one.
  if inferCtx == nil or not inferCtx[].loaded:
    return
  let resolved = lookupRegisteredLora(modelName)
  if resolved.clearToBase:
    clearLora(inferCtx[])
  elif resolved.found:
    setLora(inferCtx[], resolved.entry.path, resolved.entry.scale, adapterName = resolved.entry.name)

proc runGenerateTurns(turns: seq[ChatTurn], maxTokens: int, modelName: string,
                      sampling: SamplingParams, chatOpts: ChatFormatOptions,
                      onToken: TokenCallback = nil,
                      isCancelled: CancelCallback = nil): GenerateResult =
  ## Dispatch generation through the continuous-batching scheduler when enabled, else single-slot.
  if inferScheduler != nil:
    let loraReq = resolveBatchLoraReq(modelName)
    return generateTurnsBatched(
      inferScheduler, turns, maxTokens,
      sampling = sampling,
      chatOpts = chatOpts,
      loraReq = loraReq,
      onToken = onToken,
      isCancelled = isCancelled,
    )
  generateTurns(
    inferCtx[], turns, maxTokens,
    mtpDrafts = inferMtpDrafts,
    sampling = sampling,
    chatOpts = chatOpts,
    onToken = onToken,
    isCancelled = isCancelled,
  )

proc jsonError(request: Request, code: int, msg, errType: string) =
  ## Send an OpenAI-formatted JSON error response.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  let body = $(%*{"error": {"message": msg, "type": errType}})
  request.respond(code, headers, body)

proc healthHandler*(request: Request) {.gcsafe.} =
  ## Handle GET /health and GET /healthz with server readiness, lifecycle state, and backend capabilities.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  var code = 200
  var body = ""
  {.cast(gcsafe).}:
    let st = getServerState()
    let activeReqs = getActiveRequests()
    let canReadCtx = st != ssLoading and inferCtx != nil and inferCtx[].loaded
    let loaded = canReadCtx
    let modelId = inferBaseModelId
    let servedModelId = currentServedModelId()
    let visionReady = canReadCtx and hasVision(inferCtx[])
    var parallelSlots = max(1, inferConfiguredSlots)
    var mtpDrafts = 0
    if st == ssReady and inferScheduler != nil:
      parallelSlots = inferScheduler[].maxSlots
    if inferMtpDrafts > 0 and canReadCtx:
      when UseHippoEngine:
        if hasMtp(inferCtx[].engine):
          mtpDrafts = inferMtpDrafts
    let effectiveState = if st == ssDraining: ssDraining
                         elif st == ssLoading: ssLoading
                         else: ssReady
    let statusStr = case effectiveState
                    of ssReady: "ok"
                    of ssLoading: "loading"
                    of ssDraining: "draining"
    code = if effectiveState == ssReady: 200 else: 503
    var healthObj = %*{
      "status": statusStr,
      "state": $effectiveState,
      "version": Version,
      "loaded": loaded,
      "model": modelId,
      "served_model": servedModelId,
      "max_context": inferMaxContext,
      "max_slots": parallelSlots,
      "parallel_slots": parallelSlots,
      "active_requests": activeReqs,
      "mtp_drafts": mtpDrafts,
      "kv_quant": inferKvQuant,
      "vision": visionReady,
    }
    if canReadCtx:
      let pc = prefixCacheStats(inferCtx[])
      healthObj["prefix_cache"] = %*{
        "enabled": pc.enabled,
        "entries": pc.entries,
        "used_mb": pc.usedBytes div (1024'i64 * 1024'i64),
        "max_mb": pc.maxBytes div (1024'i64 * 1024'i64),
        "hits": pc.hits,
        "live_hits": pc.liveHits,
        "kv_skip_hits": pc.kvSkipHits,
        "saves": pc.saves,
        "replaced": pc.replaced,
        "evictions": pc.evictions,
      }
    body = $healthObj
  request.respond(code, headers, body)

proc drainHandler*(request: Request) {.gcsafe.} =
  ## Handle POST /admin/drain to stop accepting new requests and exit once in-flight work completes.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  var activeReqs = 0
  {.cast(gcsafe).}:
    requestServerDrain()
    activeReqs = getActiveRequests()
  let body = $(%*{
    "status": "draining",
    "state": "draining",
    "active_requests": activeReqs,
  })
  request.respond(200, headers, body)

proc listModelsHandler*(request: Request) {.gcsafe.} =
  ## Handle GET /v1/models, listing the served model, base model, and any registered LoRA adapters.
  var models: seq[OpenAiModel]
  var seenIds: seq[string]
  let nowTs = epochTime().int
  {.cast(gcsafe).}:
    let isLoading = getServerState() == ssLoading
    let baseId = if inferBaseModelId.len > 0:
      inferBaseModelId
    elif (not isLoading) and inferCtx != nil and inferCtx[].loaded:
      inferCtx[].model.hparams.arch & " (" & $inferCtx[].model.hparams.nVocab & " vocab)"
    else:
      DefaultModel
    let servedId = currentServedModelId()
    let primaryId = if servedId.len > 0: servedId else: baseId
    models.add(OpenAiModel(
      id: primaryId,
      created: nowTs,
      `object`: "model",
      owned_by: "hippo_leap",
    ))
    seenIds.add(primaryId)
    if baseId.len > 0 and baseId notin seenIds:
      models.add(OpenAiModel(
        id: baseId,
        created: nowTs,
        `object`: "model",
        owned_by: "hippo_leap:base",
      ))
      seenIds.add(baseId)
    for entry in listRegisteredLoras():
      if entry.name notin seenIds:
        models.add(OpenAiModel(
          id: entry.name,
          created: nowTs,
          `object`: "model",
          owned_by: "hippo_leap:lora",
        ))
        seenIds.add(entry.name)
  let resp = ListModelResponse(
    data: models,
    `object`: "list",
  )
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  request.respond(200, headers, resp.toJson())

proc listLorasHandler*(request: Request) {.gcsafe.} =
  ## Handle GET /v1/loras, reporting active LoRA status and registered adapters.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  var activeNode = newJNull()
  var availNode = newJArray()
  {.cast(gcsafe).}:
    if getServerState() != ssLoading and inferCtx != nil and inferCtx[].loaded:
      let st = activeLoraStatus(inferCtx[])
      if st.active:
        activeNode = %*{
          "name": st.name,
          "path": st.path,
          "scale": st.scale,
          "pairs": st.pairs,
          "max_rank": st.maxRank,
        }
    for entry in listRegisteredLoras():
      availNode.add(%*{
        "name": entry.name,
        "path": entry.path,
        "scale": entry.scale,
      })
  let payload = %*{
    "object": "list",
    "active": activeNode,
    "data": availNode,
  }
  request.respond(200, headers, $payload)

proc loadLoraHandler*(request: Request) {.gcsafe.} =
  ## Handle POST /v1/loras/load to load and activate a LoRA adapter on the fly.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  {.cast(gcsafe).}:
    if not beginActiveRequest():
      let msg = if getServerState() == ssLoading: "server is loading" else: "server is draining"
      jsonError(request, 503, msg, "server_error")
      return
  defer:
    {.cast(gcsafe).}:
      endActiveRequest()
  {.cast(gcsafe).}:
    if inferCtx == nil or not inferCtx[].loaded:
      jsonError(request, 503, "model not loaded", "server_error")
      return
    var path = ""
    var name = ""
    var scale = 1.0'f32
    try:
      let root = parseJson(request.body)
      if root.hasKey("adapters") and root["adapters"].kind == JArray:
        var parts: seq[string]
        for item in root["adapters"]:
          if item.kind == JString:
            let s = item.getStr().strip()
            if s.len > 0:
              parts.add(s)
          elif item.kind == JObject and item.hasKey("path") and item["path"].kind == JString:
            let p = item["path"].getStr().strip()
            let sc = if item.hasKey("scale") and item["scale"].kind in {JInt, JFloat}:
              item["scale"].getFloat()
            else:
              1.0
            if p.len > 0:
              parts.add(&"{p}:{sc}")
        path = parts.join("+")
      elif root.hasKey("path") and root["path"].kind == JString:
        path = root["path"].getStr()
      if root.hasKey("name") and root["name"].kind == JString:
        name = root["name"].getStr()
      if root.hasKey("scale") and root["scale"].kind in {JInt, JFloat}:
        scale = float32(root["scale"].getFloat())
    except CatchableError as e:
      jsonError(request, 400, "invalid JSON: " & e.msg, "invalid_request_error")
      return

    if path.len == 0:
      jsonError(request, 400, "missing required 'path' or 'adapters' field", "invalid_request_error")
      return

    let resolvedName = if name.len > 0:
      name
    else:
      let firstPart = path.split('+')[0].strip()
      extractFilename(firstPart.strip(trailing = true, chars = {'/'}))

    let t0 = epochTime()
    try:
      if inferScheduler != nil:
        swapLoraBatched(inferScheduler, BatchLoraReq(
          change: true,
          clearToBase: false,
          path: path,
          name: resolvedName,
          scale: scale,
        ))
      else:
        setLora(inferCtx[], path, scale, adapterName = resolvedName)
      registerLora(resolvedName, path, scale)
    except CatchableError as e:
      jsonError(request, 400, e.msg, "invalid_request_error")
      return
    let elapsedMs = (epochTime() - t0) * 1000.0
    let st = activeLoraStatus(inferCtx[])
    let payload = %*{
      "status": "loaded",
      "name": st.name,
      "path": st.path,
      "scale": st.scale,
      "pairs": st.pairs,
      "max_rank": st.maxRank,
      "load_ms": elapsedMs,
    }
    request.respond(200, headers, $payload)

proc unloadLoraHandler*(request: Request) {.gcsafe.} =
  ## Handle POST /v1/loras/unload to clear the active LoRA and revert to base weights.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  {.cast(gcsafe).}:
    if not beginActiveRequest():
      let msg = if getServerState() == ssLoading: "server is loading" else: "server is draining"
      jsonError(request, 503, msg, "server_error")
      return
  defer:
    {.cast(gcsafe).}:
      endActiveRequest()
  {.cast(gcsafe).}:
    if inferCtx == nil or not inferCtx[].loaded:
      jsonError(request, 503, "model not loaded", "server_error")
      return
    if inferScheduler != nil:
      swapLoraBatched(inferScheduler, BatchLoraReq(change: true, clearToBase: true))
    else:
      clearLora(inferCtx[])
  request.respond(200, headers, """{"status": "unloaded"}""")

proc sseHeaders(): HttpHeaders =
  ## Construct standard Server-Sent Events HTTP response headers.
  result["Content-Type"] = "text/event-stream; charset=utf-8"
  result["Cache-Control"] = "no-cache"
  result["X-Accel-Buffering"] = "no"

proc chatCompletionsHandler*(request: Request) {.gcsafe.} =
  ## Handle POST /v1/chat/completions with multi-turn ChatML, tools, reasoning split, sampling, and SSE.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"

  {.cast(gcsafe).}:
    if not beginActiveRequest():
      let msg = if getServerState() == ssLoading: "server is loading" else: "server is draining"
      jsonError(request, 503, msg, "server_error")
      return
  defer:
    {.cast(gcsafe).}:
      endActiveRequest()

  {.cast(gcsafe).}:
    if inferCtx == nil or not inferCtx[].loaded:
      jsonError(request, 503, "model not loaded", "server_error")
      return

  var parsed: ParsedChatReq
  try:
    parsed = parseChatCompletionRequest(request.body)
  except CatchableError as e:
    jsonError(request, 400, "invalid JSON: " & e.msg, "invalid_request_error")
    return

  if parsed.turns.len == 0:
    jsonError(request, 400, "no message text found", "invalid_request_error")
    return

  let createdTs = epochTime().int
  let chatId = "chatcmpl-" & $createdTs
  let callIdPrefix = "call_" & $createdTs
  var genResult: GenerateResult
  var effectiveModel = parsed.model
  var startedInThink = false

  {.cast(gcsafe).}:
    let maxTok = if parsed.maxTokens.isSome: parsed.maxTokens.get else: inferDefaultMaxTokens

    if inferScheduler == nil:
      try:
        applyModelLoraSelection(parsed.model)
      except CatchableError as e:
        jsonError(request, 400, e.msg, "invalid_request_error")
        return

    effectiveModel = resolveRequestServedModel(parsed.model)
    if effectiveModel.len == 0:
      effectiveModel = if parsed.model.len > 0: parsed.model else: inferBaseModelId

    if turnsHaveImages(parsed.turns) and not hasVision(inferCtx[]):
      jsonError(request, 400, "image input requires starting hippo_leap with --mmproj", "invalid_request_error")
      return

    startedInThink = promptStartsInThink(inferCtx[].vocab, parsed.chatOpts)
    let thinkingEnabled = normalizeReasoningEffort(parsed.chatOpts.reasoningEffort) != "off"
    let effectiveSampling = resolveRequestSampling(parsed.sampling, parsed.samplingOverrides,
                                                   inferCtx[].model.hparams.arch, parsed.chatOpts,
                                                   defaultPenaltyLastN = inferPenaltyLastN)
    let effortTag = if parsed.chatOpts.reasoningEffort.len > 0: parsed.chatOpts.reasoningEffort else: "default"
    stderr.writeLine(&"[hippo_leap] req /v1/chat/completions model={effectiveModel} req_model={parsed.model} stream={parsed.stream} effort={effortTag} " &
                     formatSamplingLog(effectiveSampling, parsed.samplingOverrides,
                                       inferCtx[].model.hparams.arch, thinkingEnabled))
    stderr.flushFile()

    if parsed.stream:
      request.startStream(200, sseHeaders())
      var streamParser = initStreamOutputParser(startedInThink, callIdPrefix, parsed.chatOpts.tools,
                                                allowToolCalls = parsed.chatOpts.tools.len > 0)
      var emittedToolCalls = 0
      var clientDisconnected = not request.isConnected()

      proc emitDeltas(deltas: seq[StreamDelta]) =
        if clientDisconnected:
          return
        for d in deltas:
          case d.kind
          of sdkReasoning:
            if d.text.len > 0:
              if not request.sendChunk(formatChatChunkDelta(chatId, effectiveModel, createdTs, "",
                                                            reasoningContent = d.text)):
                clientDisconnected = true
                return
          of sdkContent:
            if d.text.len > 0:
              if not request.sendChunk(formatChatChunkDelta(chatId, effectiveModel, createdTs, d.text)):
                clientDisconnected = true
                return
          of sdkToolCall:
            if not request.sendChunk(formatChatChunkToolCall(chatId, effectiveModel, createdTs,
                                                             d.toolCall, emittedToolCalls)):
              clientDisconnected = true
              return
            inc emittedToolCalls

      let onTok: TokenCallback = proc(delta: string) =
        emitDeltas(streamParser.feed(delta))

      let reqRef = request
      let checkCancel: CancelCallback = proc(): bool {.gcsafe.} =
        clientDisconnected or not reqRef.isConnected()

      try:
        genResult = runGenerateTurns(parsed.turns, maxTok, parsed.model,
                                     sampling = effectiveSampling,
                                     chatOpts = parsed.chatOpts,
                                     onToken = onTok,
                                     isCancelled = checkCancel)
        if not checkCancel():
          emitDeltas(streamParser.flush())
        if not checkCancel():
          let finishReason = if emittedToolCalls > 0: "tool_calls"
                             elif genResult.finishReason.len > 0: genResult.finishReason
                             else: "stop"
          discard request.sendChunk(formatChatChunkDelta(chatId, effectiveModel, createdTs, "", finishReason))
          if parsed.includeUsage:
            discard request.sendChunk(formatChatChunkUsage(chatId, effectiveModel, createdTs,
                                                           genResult.promptTokens, genResult.completionTokens,
                                                           genResult.reasoningTokens,
                                                           genResult.cachedPromptTokens))
          discard request.sendChunk(formatChatStreamDone())
      finally:
        request.finishStream()
      return

    try:
      genResult = runGenerateTurns(parsed.turns, maxTok, parsed.model,
                                   sampling = effectiveSampling,
                                   chatOpts = parsed.chatOpts)
    except ValueError as e:
      jsonError(request, 400, e.msg, "invalid_request_error")
      return
    except CatchableError as e:
      jsonError(request, 500, e.msg, "server_error")
      return

  let parsedOut = parseAssistantOutput(genResult.text, startedInThink, callIdPrefix, parsed.chatOpts.tools,
                                       allowToolCalls = parsed.chatOpts.tools.len > 0)
  let body = formatChatCompletionResp(chatId, effectiveModel, createdTs, parsedOut,
                                      genResult.finishReason,
                                      genResult.promptTokens, genResult.completionTokens,
                                      genResult.reasoningTokens,
                                      genResult.cachedPromptTokens)
  request.respond(200, headers, body)

proc createResponseHandler*(request: Request) {.gcsafe.} =
  ## Handle POST /v1/responses using openai_leap types with tools, reasoning split, sampling, and SSE.
  {.cast(gcsafe).}:
    initServerState()
    if not beginActiveRequest():
      let msg = if getServerState() == ssLoading: "server is loading" else: "server is draining"
      jsonError(request, 503, msg, "server_error")
      return
  defer:
    {.cast(gcsafe).}:
      endActiveRequest()

  {.cast(gcsafe).}:
    if inferCtx == nil or not inferCtx[].loaded:
      jsonError(request, 503, "model not loaded", "server_error")
      return

  var parsed: ParsedResponseReq
  try:
    parsed = parseResponseRequest(request.body)
  except CatchableError as e:
    jsonError(request, 400, "invalid JSON: " & e.msg, "invalid_request_error")
    return

  {.cast(gcsafe).}:
    var priorTurns: seq[ChatTurn]
    if parsed.previousResponseId.isSome:
      let prevOpt = getStoredResponse(responseStore, parsed.previousResponseId.get)
      if prevOpt.isNone:
        jsonError(request, 404, &"previous_response_id not found: {parsed.previousResponseId.get}", "invalid_request_error")
        return
      priorTurns = prevOpt.get.turns

    let allTurns = buildConversationTurns(priorTurns, parsed.instructions, parsed.turns)
    if allTurns.len == 0:
      jsonError(request, 400, "input must contain at least one text item", "invalid_request_error")
      return

    if inferScheduler == nil:
      try:
        applyModelLoraSelection(parsed.model)
      except CatchableError as e:
        jsonError(request, 400, e.msg, "invalid_request_error")
        return

    if turnsHaveImages(allTurns) and not hasVision(inferCtx[]):
      jsonError(request, 400, "image input requires starting hippo_leap with --mmproj", "invalid_request_error")
      return

    let maxTok = if parsed.maxOutputTokens.isSome: parsed.maxOutputTokens.get else: inferDefaultMaxTokens
    var effectiveModel = resolveRequestServedModel(parsed.model)
    if effectiveModel.len == 0:
      effectiveModel = if parsed.model.len > 0: parsed.model else: inferBaseModelId
    let (respId, msgId) = nextResponseIds(responseStore)
    let callIdPrefix = "call_" & respId
    let createdAt = epochTime().int
    let startedInThink = promptStartsInThink(inferCtx[].vocab, parsed.chatOpts)
    let thinkingEnabled = normalizeReasoningEffort(parsed.chatOpts.reasoningEffort) != "off"
    let effectiveSampling = resolveRequestSampling(parsed.sampling, parsed.samplingOverrides,
                                                   inferCtx[].model.hparams.arch, parsed.chatOpts,
                                                   defaultPenaltyLastN = inferPenaltyLastN)
    let effortTag = if parsed.chatOpts.reasoningEffort.len > 0: parsed.chatOpts.reasoningEffort else: "default"
    stderr.writeLine(&"[hippo_leap] req /v1/responses model={effectiveModel} req_model={parsed.model} stream={parsed.stream} effort={effortTag} " &
                     formatSamplingLog(effectiveSampling, parsed.samplingOverrides,
                                       inferCtx[].model.hparams.arch, thinkingEnabled))
    stderr.flushFile()

    if parsed.stream:
      request.startStream(200, sseHeaders())
      var clientDisconnected = not request.sendChunk(formatResponseStreamStart(
        respId, msgId, effectiveModel, createdAt,
        parsed.instructions, parsed.previousResponseId,
        parsed.maxOutputTokens, parsed.metadata, some(true),
        openMessageImmediately = false,
      ))
      var streamParser = initStreamOutputParser(startedInThink, callIdPrefix, parsed.chatOpts.tools,
                                                allowToolCalls = parsed.chatOpts.tools.len > 0)
      var nextOutIdx = 0
      var sawReasoning = false
      var reasoningOutIdx = 0
      var msgOpened = false
      var msgOutIdx = 0
      var toolIdx = 0

      proc emitResponseDeltas(deltas: seq[StreamDelta]) =
        if clientDisconnected:
          return
        for d in deltas:
          case d.kind
          of sdkReasoning:
            if d.text.len > 0:
              if not sawReasoning:
                reasoningOutIdx = nextOutIdx
                inc nextOutIdx
                sawReasoning = true
              if not request.sendChunk(formatResponseReasoningDelta(respId, d.text, reasoningOutIdx)):
                clientDisconnected = true
                return
          of sdkContent:
            if d.text.len > 0:
              if not msgOpened:
                msgOutIdx = nextOutIdx
                inc nextOutIdx
                msgOpened = true
                if not request.sendChunk(formatResponseMessageOpen(msgId, msgOutIdx)):
                  clientDisconnected = true
                  return
              if not request.sendChunk(formatResponseTextDelta(msgId, d.text, msgOutIdx)):
                clientDisconnected = true
                return
          of sdkToolCall:
            inc toolIdx
            let outIdx = nextOutIdx
            inc nextOutIdx
            if not request.sendChunk(formatResponseToolCallEvents(respId, d.toolCall, outIdx, toolIdx)):
              clientDisconnected = true
              return

      let onTok: TokenCallback = proc(delta: string) =
        emitResponseDeltas(streamParser.feed(delta))

      let reqRef = request
      let checkCancel: CancelCallback = proc(): bool {.gcsafe.} =
        clientDisconnected or not reqRef.isConnected()

      try:
        let genResult = runGenerateTurns(allTurns, maxTok, parsed.model,
                                         sampling = effectiveSampling,
                                         chatOpts = parsed.chatOpts,
                                         onToken = onTok,
                                         isCancelled = checkCancel)
        if not checkCancel():
          emitResponseDeltas(streamParser.flush())
        if not checkCancel():
          let parsedOut = parseAssistantOutput(genResult.text, startedInThink,
                                               callIdPrefix, parsed.chatOpts.tools,
                                               allowToolCalls = parsed.chatOpts.tools.len > 0)
          let statusStr = if genResult.completionTokens == 0 and genResult.finishReason == "length":
            "incomplete"
          else:
            "completed"
          let resp = buildOpenAiResponse(
            respId = respId,
            msgId = msgId,
            modelName = effectiveModel,
            outText = parsedOut.content,
            inputTokens = genResult.promptTokens,
            outputTokens = genResult.completionTokens,
            status = statusStr,
            instructions = parsed.instructions,
            previousResponseId = parsed.previousResponseId,
            maxOutputTokens = parsed.maxOutputTokens,
            metadata = parsed.metadata,
            storeFlag = some(true),
            reasoningText = parsedOut.reasoning,
            toolCalls = parsedOut.toolCalls,
          )
          var fullHistory = allTurns
          fullHistory.add(ChatTurn(
            role: "assistant",
            content: parsedOut.content,
            reasoning: parsedOut.reasoning,
            toolCalls: parsedOut.toolCalls,
          ))
          putResponse(responseStore, resp, fullHistory, genResult.reasoningTokens,
                      genResult.cachedPromptTokens)
          discard request.sendChunk(formatResponseStreamEnd(resp, msgId,
                                                            closeMessage = msgOpened,
                                                            msgOutputIndex = msgOutIdx,
                                                            reasoningTokens = genResult.reasoningTokens,
                                                            cachedPromptTokens = genResult.cachedPromptTokens))
      finally:
        request.finishStream()
      return

    var genResult: GenerateResult
    try:
      genResult = runGenerateTurns(allTurns, maxTok, parsed.model,
                                   sampling = effectiveSampling,
                                   chatOpts = parsed.chatOpts)
    except ValueError as e:
      jsonError(request, 400, e.msg, "invalid_request_error")
      return
    except CatchableError as e:
      jsonError(request, 500, e.msg, "server_error")
      return

    let parsedOut = parseAssistantOutput(genResult.text, startedInThink,
                                         callIdPrefix, parsed.chatOpts.tools,
                                         allowToolCalls = parsed.chatOpts.tools.len > 0)
    let statusStr = if genResult.completionTokens == 0 and genResult.finishReason == "length":
      "incomplete"
    else:
      "completed"
    let resp = buildOpenAiResponse(
      respId = respId,
      msgId = msgId,
      modelName = effectiveModel,
      outText = parsedOut.content,
      inputTokens = genResult.promptTokens,
      outputTokens = genResult.completionTokens,
      status = statusStr,
      instructions = parsed.instructions,
      previousResponseId = parsed.previousResponseId,
      maxOutputTokens = parsed.maxOutputTokens,
      metadata = parsed.metadata,
      storeFlag = some(true),
      reasoningText = parsedOut.reasoning,
      toolCalls = parsedOut.toolCalls,
    )

    var fullHistory = allTurns
    fullHistory.add(ChatTurn(
      role: "assistant",
      content: parsedOut.content,
      reasoning: parsedOut.reasoning,
      toolCalls: parsedOut.toolCalls,
    ))
    putResponse(responseStore, resp, fullHistory, genResult.reasoningTokens,
                genResult.cachedPromptTokens)

    var headers: HttpHeaders
    headers["Content-Type"] = "application/json"
    request.respond(200, headers, toOpenAiResponseJson(resp, genResult.reasoningTokens,
                                                       genResult.cachedPromptTokens))

proc getResponseHandler*(request: Request) {.gcsafe.} =
  ## Handle GET /v1/responses/@id.
  let respId = request.pathParams["id"]
  {.cast(gcsafe).}:
    initServerState()
    let found = getStoredResponse(responseStore, respId)
    if found.isNone:
      jsonError(request, 404, &"response not found: {respId}", "invalid_request_error")
      return
    var headers: HttpHeaders
    headers["Content-Type"] = "application/json"
    request.respond(200, headers, toOpenAiResponseJson(found.get.response, found.get.reasoningTokens,
                                                       found.get.cachedPromptTokens))

proc deleteResponseHandler*(request: Request) {.gcsafe.} =
  ## Handle DELETE /v1/responses/@id.
  let respId = request.pathParams["id"]
  {.cast(gcsafe).}:
    initServerState()
    if not deleteStoredResponse(responseStore, respId):
      jsonError(request, 404, &"response not found: {respId}", "invalid_request_error")
      return
  let delResp = DeleteResponse(
    id: respId,
    `object`: "response.deleted",
    deleted: true,
  )
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  request.respond(200, headers, delResp.toJson())

proc notFoundHandler*(request: Request) =
  ## Return a 404 JSON response.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  request.respond(404, headers, """{"error": "not found"}""")
