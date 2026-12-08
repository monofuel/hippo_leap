## OpenAI Responses API protocol helpers, SSE formatting, and in-memory state store.

import
  std/[json, locks, options, strformat, strutils, tables, times],
  jsony,
  openai_leap/common as oai_common,
  ./tokenizer

type
  ParsedResponseReq* = object
    model*: string
    instructions*: Option[string]
    turns*: seq[ChatTurn]
    previousResponseId*: Option[string]
    maxOutputTokens*: Option[int]
    stream*: bool
    store*: Option[bool]
    metadata*: Option[Table[string, string]]

  StoredResponse* = object
    response*: OpenAiResponse
    turns*: seq[ChatTurn]

  ResponseStore* = object
    lock*: Lock
    initialized*: bool
    entries*: Table[string, StoredResponse]
    order*: seq[string]
    nextSeq*: int64

const
  MaxStoredResponses = 256

proc dumpHook(s: var string, v: object) =
  ## Omit Option fields set to none when serializing OpenAI objects with jsony.
  s.add '{'
  var i = 0
  for k, e in v.fieldPairs:
    when compiles(e.isSome):
      if e.isSome:
        if i > 0:
          s.add ','
        s.dumpHook(k)
        s.add ':'
        s.dumpHook(e)
        inc i
    else:
      if i > 0:
        s.add ','
      s.dumpHook(k)
      s.add ':'
      s.dumpHook(e)
      inc i
  s.add '}'

proc toOpenAiJson*(v: OpenAiResponse): string =
  ## Serialize an OpenAiResponse to JSON with unset Option fields omitted.
  toJson(v)

proc toOpenAiJson*(v: CreateResponseReq): string =
  ## Serialize a CreateResponseReq to JSON with unset Option fields omitted.
  toJson(v)

proc initResponseStore*(store: var ResponseStore) =
  ## Initialize the thread-safe in-memory response store.
  if not store.initialized:
    initLock(store.lock)
    store.entries = initTable[string, StoredResponse]()
    store.order = @[]
    store.nextSeq = 0
    store.initialized = true

proc nextResponseIds*(store: var ResponseStore): tuple[respId, msgId: string] =
  ## Generate unique response and output message identifiers.
  acquire(store.lock)
  defer: release(store.lock)
  inc store.nextSeq
  let ts = epochTime().int64
  result = (&"resp_{ts}_{store.nextSeq}", &"msg_{ts}_{store.nextSeq}")

proc putResponse*(store: var ResponseStore, resp: OpenAiResponse, turns: seq[ChatTurn]) =
  ## Store a completed response and its conversation history, evicting oldest beyond capacity.
  acquire(store.lock)
  defer: release(store.lock)
  if not store.entries.hasKey(resp.id):
    store.order.add(resp.id)
  store.entries[resp.id] = StoredResponse(response: resp, turns: turns)
  while store.order.len > MaxStoredResponses:
    let oldest = store.order[0]
    store.order.delete(0)
    store.entries.del(oldest)

proc getStoredResponse*(store: var ResponseStore, id: string): Option[StoredResponse] =
  ## Look up a stored response by ID.
  acquire(store.lock)
  defer: release(store.lock)
  if store.entries.hasKey(id):
    return some(store.entries[id])
  none(StoredResponse)

proc deleteStoredResponse*(store: var ResponseStore, id: string): bool =
  ## Delete a stored response by ID, returning true if it existed.
  acquire(store.lock)
  defer: release(store.lock)
  if not store.entries.hasKey(id):
    return false
  store.entries.del(id)
  for i in 0 ..< store.order.len:
    if store.order[i] == id:
      store.order.delete(i)
      break
  true

proc extractContentText(node: JsonNode): string =
  ## Extract plain text from either a JSON string or an array of OpenAI content parts.
  if node.isNil:
    return ""
  case node.kind
  of JString:
    return node.getStr()
  of JArray:
    var parts: seq[string]
    for item in node:
      if item.kind == JString:
        parts.add(item.getStr())
      elif item.kind == JObject:
        if item.hasKey("text") and item["text"].kind == JString:
          parts.add(item["text"].getStr())
    return parts.join("\n")
  else:
    return ""

proc parseResponseRequest*(body: string): ParsedResponseReq =
  ## Parse a POST /v1/responses JSON body supporting both openai_leap arrays and string shorthand.
  let root = parseJson(body)
  if root.kind != JObject:
    raise newException(ValueError, "request body must be a JSON object")

  if root.hasKey("model") and root["model"].kind == JString:
    result.model = root["model"].getStr()
  if root.hasKey("instructions") and root["instructions"].kind == JString:
    let inst = root["instructions"].getStr()
    if inst.len > 0:
      result.instructions = some(inst)
  if root.hasKey("previous_response_id") and root["previous_response_id"].kind == JString:
    let prev = root["previous_response_id"].getStr()
    if prev.len > 0:
      result.previousResponseId = some(prev)
  if root.hasKey("max_output_tokens") and root["max_output_tokens"].kind == JInt:
    result.maxOutputTokens = some(root["max_output_tokens"].getInt())
  if root.hasKey("stream") and root["stream"].kind == JBool:
    result.stream = root["stream"].getBool()
  if root.hasKey("store") and root["store"].kind == JBool:
    result.store = some(root["store"].getBool())
  if root.hasKey("metadata") and root["metadata"].kind == JObject:
    var meta = initTable[string, string]()
    for k, v in root["metadata"].pairs:
      if v.kind == JString:
        meta[k] = v.getStr()
    result.metadata = some(meta)

  if root.hasKey("input"):
    let inp = root["input"]
    case inp.kind
    of JString:
      let text = inp.getStr()
      if text.len > 0:
        result.turns.add(ChatTurn(role: "user", content: text))
    of JArray:
      for item in inp:
        if item.kind == JString:
          result.turns.add(ChatTurn(role: "user", content: item.getStr()))
        elif item.kind == JObject:
          let itemType = if item.hasKey("type") and item["type"].kind == JString:
            item["type"].getStr()
          else:
            "message"
          case itemType
          of "function_call":
            let name = if item.hasKey("name") and item["name"].kind == JString: item["name"].getStr() else: ""
            let args = if item.hasKey("arguments") and item["arguments"].kind == JString: item["arguments"].getStr() else: "{}"
            result.turns.add(ChatTurn(role: "assistant", content: &"[tool_call:{name}] {args}"))
          of "function_call_output":
            let outStr = if item.hasKey("output") and item["output"].kind == JString: item["output"].getStr() else: ""
            result.turns.add(ChatTurn(role: "user", content: &"[tool_output] {outStr}"))
          else:
            let role = if item.hasKey("role") and item["role"].kind == JString:
              item["role"].getStr()
            else:
              "user"
            let text = if item.hasKey("content"): extractContentText(item["content"]) else: ""
            if text.len > 0:
              result.turns.add(ChatTurn(role: role, content: text))
    else:
      discard

proc parseChatCompletionTurns*(body: string): tuple[
  model: string,
  turns: seq[ChatTurn],
  maxTokens: Option[int],
  stream: bool,
] =
  ## Parse a POST /v1/chat/completions JSON body supporting both string and array message content.
  let root = parseJson(body)
  if root.kind != JObject:
    raise newException(ValueError, "request body must be a JSON object")
  if root.hasKey("model") and root["model"].kind == JString:
    result.model = root["model"].getStr()
  if root.hasKey("max_tokens") and root["max_tokens"].kind == JInt:
    result.maxTokens = some(root["max_tokens"].getInt())
  elif root.hasKey("max_completion_tokens") and root["max_completion_tokens"].kind == JInt:
    result.maxTokens = some(root["max_completion_tokens"].getInt())
  if root.hasKey("stream") and root["stream"].kind == JBool:
    result.stream = root["stream"].getBool()
  if root.hasKey("messages") and root["messages"].kind == JArray:
    for msg in root["messages"]:
      if msg.kind != JObject:
        continue
      let role = if msg.hasKey("role") and msg["role"].kind == JString:
        msg["role"].getStr()
      else:
        "user"
      let text = if msg.hasKey("content"): extractContentText(msg["content"]) else: ""
      if text.len > 0:
        result.turns.add(ChatTurn(role: role, content: text))

proc buildConversationTurns*(priorTurns: seq[ChatTurn], instructions: Option[string],
                             newTurns: seq[ChatTurn]): seq[ChatTurn] =
  ## Assemble the ordered conversation turns with optional instructions and previous history.
  if instructions.isSome and instructions.get.len > 0:
    result.add(ChatTurn(role: "system", content: instructions.get))
  for t in priorTurns:
    if t.role == "system" and instructions.isSome:
      continue
    result.add(t)
  for t in newTurns:
    result.add(t)

proc buildOpenAiResponse*(respId, msgId, modelName, outText: string,
                          inputTokens, outputTokens: int,
                          status = "completed",
                          instructions: Option[string] = none(string),
                          previousResponseId: Option[string] = none(string),
                          maxOutputTokens: Option[int] = none(int),
                          metadata: Option[Table[string, string]] = none(Table[string, string]),
                          storeFlag: Option[bool] = some(true)): OpenAiResponse =
  ## Construct an openai_leap OpenAiResponse matching the OpenAI Responses API schema.
  let outPart = ResponseOutputContent(
    `type`: "output_text",
    text: some(outText),
  )
  let outMsg = ResponseOutput(
    id: msgId,
    `type`: "message",
    status: some(status),
    role: some("assistant"),
    content: some(@[outPart]),
  )
  result = OpenAiResponse(
    id: respId,
    `object`: "response",
    created_at: epochTime().int,
    model: modelName,
    status: status,
    instructions: instructions,
    max_output_tokens: maxOutputTokens,
    metadata: metadata,
    output: @[outMsg],
    output_text: some(outText),
    previous_response_id: previousResponseId,
    store: storeFlag,
    usage: some(ResponseUsage(
      input_tokens: inputTokens,
      output_tokens: outputTokens,
      total_tokens: inputTokens + outputTokens,
    )),
  )

proc sseEvent*(eventName, dataJson: string): string =
  ## Format a single Server-Sent Event block.
  &"event: {eventName}\ndata: {dataJson}\n\n"

proc formatResponseStreamStart*(respId, msgId, modelName: string, createdAt: int,
                                instructions: Option[string] = none(string),
                                previousResponseId: Option[string] = none(string),
                                maxOutputTokens: Option[int] = none(int),
                                metadata: Option[Table[string, string]] = none(Table[string, string]),
                                storeFlag: Option[bool] = some(true)): string =
  ## Format the opening OpenAI Responses API SSE events emitted before token generation begins.
  let inProg = OpenAiResponse(
    id: respId,
    `object`: "response",
    created_at: createdAt,
    model: modelName,
    status: "in_progress",
    instructions: instructions,
    max_output_tokens: maxOutputTokens,
    metadata: metadata,
    output: @[],
    previous_response_id: previousResponseId,
    store: storeFlag,
  )
  let inProgJson = parseJson(toOpenAiJson(inProg))
  result.add(sseEvent("response.created", $(%*{"type": "response.created", "response": inProgJson})))
  result.add(sseEvent("response.in_progress", $(%*{"type": "response.in_progress", "response": inProgJson})))
  result.add(sseEvent("response.output_item.added", $(%*{
    "type": "response.output_item.added",
    "output_index": 0,
    "item": {
      "id": msgId,
      "type": "message",
      "status": "in_progress",
      "role": "assistant",
      "content": [],
    },
  })))
  result.add(sseEvent("response.content_part.added", $(%*{
    "type": "response.content_part.added",
    "item_id": msgId,
    "output_index": 0,
    "content_index": 0,
    "part": {
      "type": "output_text",
      "text": "",
    },
  })))

proc formatResponseTextDelta*(msgId, delta: string): string =
  ## Format a single response.output_text.delta SSE event for live token streaming.
  if delta.len == 0:
    return ""
  sseEvent("response.output_text.delta", $(%*{
    "type": "response.output_text.delta",
    "item_id": msgId,
    "output_index": 0,
    "content_index": 0,
    "delta": delta,
  }))

proc formatResponseStreamEnd*(resp: OpenAiResponse, msgId: string): string =
  ## Format the closing OpenAI Responses API SSE events including response.completed.
  let fullText = if resp.output_text.isSome: resp.output_text.get else: ""
  let completedJson = parseJson(toOpenAiJson(resp))
  result.add(sseEvent("response.output_text.done", $(%*{
    "type": "response.output_text.done",
    "item_id": msgId,
    "output_index": 0,
    "content_index": 0,
    "text": fullText,
  })))
  result.add(sseEvent("response.content_part.done", $(%*{
    "type": "response.content_part.done",
    "item_id": msgId,
    "output_index": 0,
    "content_index": 0,
    "part": {
      "type": "output_text",
      "text": fullText,
    },
  })))
  result.add(sseEvent("response.output_item.done", $(%*{
    "type": "response.output_item.done",
    "output_index": 0,
    "item": {
      "id": msgId,
      "type": "message",
      "status": "completed",
      "role": "assistant",
      "content": [{"type": "output_text", "text": fullText}],
    },
  })))
  result.add(sseEvent("response.completed", $(%*{"type": "response.completed", "response": completedJson})))

proc formatResponseSse*(resp: OpenAiResponse, msgId: string, deltas: seq[string]): string =
  ## Format a completed response and its token deltas as an OpenAI Responses API SSE stream.
  result.add(formatResponseStreamStart(
    resp.id, msgId, resp.model, resp.created_at,
    resp.instructions, resp.previous_response_id,
    resp.max_output_tokens, resp.metadata, resp.store,
  ))
  let fullText = if resp.output_text.isSome: resp.output_text.get else: ""
  if deltas.len > 0:
    for d in deltas:
      result.add(formatResponseTextDelta(msgId, d))
  elif fullText.len > 0:
    result.add(formatResponseTextDelta(msgId, fullText))
  result.add(formatResponseStreamEnd(resp, msgId))

proc formatChatChunkDelta*(chatId, modelName: string, created: int,
                           content: string, finishReason = ""): string =
  ## Format a single OpenAI Chat Completions SSE chunk compatible with openai_leap.
  let chunk = ChatCompletionChunk(
    id: chatId,
    `object`: "chat.completion.chunk",
    created: created,
    model: modelName,
    system_fingerprint: "hippo_leap",
    choices: @[CreateChatMessage(
      finish_reason: finishReason,
      index: 0,
      delta: some(RespMessage(
        content: content,
        role: "assistant",
      )),
    )],
  )
  "data: " & toJson(chunk) & "\n\n"

proc formatChatStreamDone*(): string =
  ## Format the terminating Chat Completions SSE marker.
  "data: [DONE]\n\n"
