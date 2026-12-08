## HTTP request handlers for OpenAI Chat Completions, Responses API, and Runtime LoRA management.

import
  std/[algorithm, json, locks, options, os, strformat, strutils, tables, times],
  jsony, mummy,
  openai_leap/common as oai_common,
  ./[common, inference, responses_api, tokenizer]

type
  RegisteredLora* = object
    name*: string
    path*: string
    scale*: float32

var
  inferCtx*: ptr InferenceContext
  inferMtpDrafts*: int = 0
  inferDefaultMaxTokens*: int = 256
  inferBaseModelId*: string = ""
  responseStore*: ResponseStore
  loraRegLock*: Lock
  loraRegInitialized*: bool = false
  loraRegistry*: Table[string, RegisteredLora]

proc initServerState*() =
  ## Initialize thread-safe response store and LoRA adapter registry.
  initResponseStore(responseStore)
  if not loraRegInitialized:
    initLock(loraRegLock)
    loraRegistry = initTable[string, RegisteredLora]()
    loraRegInitialized = true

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

proc lookupRegisteredLora(modelName: string): tuple[found: bool, clearToBase: bool, entry: RegisteredLora] =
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
  if inferBaseModelId.len > 0 and trimmed == inferBaseModelId and loraRegistry.len > 0:
    return (false, true, RegisteredLora())
  (false, false, RegisteredLora())

proc applyModelLoraSelection(modelName: string) =
  ## Hot-swap or unload the active GPU LoRA adapter when modelName explicitly selects one.
  if inferCtx == nil or not inferCtx[].loaded:
    return
  let resolved = lookupRegisteredLora(modelName)
  if resolved.clearToBase:
    clearLora(inferCtx[])
  elif resolved.found:
    setLora(inferCtx[], resolved.entry.path, resolved.entry.scale, adapterName = resolved.entry.name)

proc jsonError(request: Request, code: int, msg, errType: string) =
  ## Send an OpenAI-formatted JSON error response.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  let body = $(%*{"error": {"message": msg, "type": errType}})
  request.respond(code, headers, body)

proc healthHandler*(request: Request) =
  ## Handle GET /health.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  request.respond(200, headers, """{"status": "ok"}""")

proc listModelsHandler*(request: Request) {.gcsafe.} =
  ## Handle GET /v1/models, listing the base model and any registered LoRA adapters.
  var models: seq[OpenAiModel]
  let nowTs = epochTime().int
  {.cast(gcsafe).}:
    let baseId = if inferBaseModelId.len > 0:
      inferBaseModelId
    elif inferCtx != nil and inferCtx[].loaded:
      inferCtx[].model.hparams.arch & " (" & $inferCtx[].model.hparams.nVocab & " vocab)"
    else:
      DefaultModel
    models.add(OpenAiModel(
      id: baseId,
      created: nowTs,
      `object`: "model",
      owned_by: "hippo_leap",
    ))
    for entry in listRegisteredLoras():
      models.add(OpenAiModel(
        id: entry.name,
        created: nowTs,
        `object`: "model",
        owned_by: "hippo_leap:lora",
      ))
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
    if inferCtx != nil and inferCtx[].loaded:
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
    if inferCtx == nil or not inferCtx[].loaded:
      jsonError(request, 503, "model not loaded", "server_error")
      return
    var path = ""
    var name = ""
    var scale = 1.0'f32
    try:
      let root = parseJson(request.body)
      if root.hasKey("path") and root["path"].kind == JString:
        path = root["path"].getStr()
      if root.hasKey("name") and root["name"].kind == JString:
        name = root["name"].getStr()
      if root.hasKey("scale") and root["scale"].kind in {JInt, JFloat}:
        scale = float32(root["scale"].getFloat())
    except CatchableError as e:
      jsonError(request, 400, "invalid JSON: " & e.msg, "invalid_request_error")
      return

    if path.len == 0:
      jsonError(request, 400, "missing required 'path' field", "invalid_request_error")
      return

    let resolvedName = if name.len > 0:
      name
    else:
      extractFilename(path.strip(trailing = true, chars = {'/'}))

    let t0 = epochTime()
    try:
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
    if inferCtx == nil or not inferCtx[].loaded:
      jsonError(request, 503, "model not loaded", "server_error")
      return
    clearLora(inferCtx[])
  request.respond(200, headers, """{"status": "unloaded"}""")

proc sseHeaders(): HttpHeaders =
  ## Construct standard Server-Sent Events HTTP response headers.
  result["Content-Type"] = "text/event-stream; charset=utf-8"
  result["Cache-Control"] = "no-cache"
  result["X-Accel-Buffering"] = "no"

proc chatCompletionsHandler*(request: Request) {.gcsafe.} =
  ## Handle POST /v1/chat/completions with multi-turn messages, live SSE streaming, and per-request LoRA switching.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"

  var parsed: tuple[model: string, turns: seq[ChatTurn], maxTokens: Option[int], stream: bool]
  try:
    parsed = parseChatCompletionTurns(request.body)
  except CatchableError as e:
    jsonError(request, 400, "invalid JSON: " & e.msg, "invalid_request_error")
    return

  if parsed.turns.len == 0:
    jsonError(request, 400, "no message text found", "invalid_request_error")
    return

  let chatId = "chatcmpl-" & $epochTime().int
  let createdTs = epochTime().int
  var genResult: GenerateResult
  var effectiveModel = parsed.model

  {.cast(gcsafe).}:
    if inferCtx == nil or not inferCtx[].loaded:
      jsonError(request, 503, "model not loaded", "server_error")
      return

    let maxTok = if parsed.maxTokens.isSome: parsed.maxTokens.get else: inferDefaultMaxTokens
    if effectiveModel.len == 0:
      effectiveModel = inferBaseModelId

    try:
      applyModelLoraSelection(parsed.model)
    except CatchableError as e:
      jsonError(request, 400, e.msg, "invalid_request_error")
      return

    if parsed.stream:
      request.startStream(200, sseHeaders())
      let onTok: TokenCallback = proc(delta: string) =
        if delta.len > 0:
          request.sendChunk(formatChatChunkDelta(chatId, effectiveModel, createdTs, delta))
      try:
        genResult = generateTurns(inferCtx[], parsed.turns, maxTok,
                                  mtpDrafts = inferMtpDrafts, onToken = onTok)
        let finishReason = if genResult.finishReason.len > 0: genResult.finishReason else: "stop"
        request.sendChunk(formatChatChunkDelta(chatId, effectiveModel, createdTs, "", finishReason))
        request.sendChunk(formatChatStreamDone())
      finally:
        request.finishStream()
      return

    try:
      genResult = generateTurns(inferCtx[], parsed.turns, maxTok, mtpDrafts = inferMtpDrafts)
    except CatchableError as e:
      jsonError(request, 500, e.msg, "server_error")
      return

  let resp = CreateChatCompletionResp(
    id: chatId,
    choices: @[CreateChatMessage(
      finish_reason: if genResult.finishReason.len > 0: genResult.finishReason else: "stop",
      index: 0,
      message: some(RespMessage(
        content: genResult.text,
        role: "assistant",
      )),
    )],
    created: createdTs,
    model: effectiveModel,
    system_fingerprint: "hippo_leap",
    `object`: "chat.completion",
    usage: Usage(
      prompt_tokens: genResult.promptTokens,
      total_tokens: genResult.totalTokens,
    ),
  )
  request.respond(200, headers, resp.toJson())

proc createResponseHandler*(request: Request) {.gcsafe.} =
  ## Handle POST /v1/responses using openai_leap types with live chunked SSE streaming and state chaining.
  var parsed: ParsedResponseReq
  try:
    parsed = parseResponseRequest(request.body)
  except CatchableError as e:
    jsonError(request, 400, "invalid JSON: " & e.msg, "invalid_request_error")
    return

  {.cast(gcsafe).}:
    initServerState()
    if inferCtx == nil or not inferCtx[].loaded:
      jsonError(request, 503, "model not loaded", "server_error")
      return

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

    try:
      applyModelLoraSelection(parsed.model)
    except CatchableError as e:
      jsonError(request, 400, e.msg, "invalid_request_error")
      return

    let maxTok = if parsed.maxOutputTokens.isSome: parsed.maxOutputTokens.get else: inferDefaultMaxTokens
    let effectiveModel = if parsed.model.len > 0: parsed.model else: inferBaseModelId
    let (respId, msgId) = nextResponseIds(responseStore)
    let createdAt = epochTime().int

    if parsed.stream:
      request.startStream(200, sseHeaders())
      request.sendChunk(formatResponseStreamStart(
        respId, msgId, effectiveModel, createdAt,
        parsed.instructions, parsed.previousResponseId,
        parsed.maxOutputTokens, parsed.metadata, some(true),
      ))
      let onTok: TokenCallback = proc(delta: string) =
        let ev = formatResponseTextDelta(msgId, delta)
        if ev.len > 0:
          request.sendChunk(ev)
      try:
        let genResult = generateTurns(inferCtx[], allTurns, maxTok,
                                      mtpDrafts = inferMtpDrafts, onToken = onTok)
        let statusStr = if genResult.completionTokens == 0 and genResult.finishReason == "length":
          "incomplete"
        else:
          "completed"
        let resp = buildOpenAiResponse(
          respId = respId,
          msgId = msgId,
          modelName = effectiveModel,
          outText = genResult.text,
          inputTokens = genResult.promptTokens,
          outputTokens = genResult.completionTokens,
          status = statusStr,
          instructions = parsed.instructions,
          previousResponseId = parsed.previousResponseId,
          maxOutputTokens = parsed.maxOutputTokens,
          metadata = parsed.metadata,
          storeFlag = some(true),
        )
        var fullHistory = allTurns
        fullHistory.add(ChatTurn(role: "assistant", content: genResult.text))
        putResponse(responseStore, resp, fullHistory)
        request.sendChunk(formatResponseStreamEnd(resp, msgId))
      finally:
        request.finishStream()
      return

    var genResult: GenerateResult
    try:
      genResult = generateTurns(inferCtx[], allTurns, maxTok, mtpDrafts = inferMtpDrafts)
    except CatchableError as e:
      jsonError(request, 500, e.msg, "server_error")
      return

    let statusStr = if genResult.completionTokens == 0 and genResult.finishReason == "length":
      "incomplete"
    else:
      "completed"
    let resp = buildOpenAiResponse(
      respId = respId,
      msgId = msgId,
      modelName = effectiveModel,
      outText = genResult.text,
      inputTokens = genResult.promptTokens,
      outputTokens = genResult.completionTokens,
      status = statusStr,
      instructions = parsed.instructions,
      previousResponseId = parsed.previousResponseId,
      maxOutputTokens = parsed.maxOutputTokens,
      metadata = parsed.metadata,
      storeFlag = some(true),
    )

    var fullHistory = allTurns
    fullHistory.add(ChatTurn(role: "assistant", content: genResult.text))
    putResponse(responseStore, resp, fullHistory)

    var headers: HttpHeaders
    headers["Content-Type"] = "application/json"
    request.respond(200, headers, toOpenAiJson(resp))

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
    request.respond(200, headers, toOpenAiJson(found.get.response))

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
