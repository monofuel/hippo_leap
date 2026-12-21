## OpenAI Responses API and Chat Completions protocol helpers, output parsing, SSE formatting, and state store.

import
  std/[json, locks, options, strformat, strutils, tables, times],
  jsony,
  openai_leap/common as oai_common,
  ./[sampling, tokenizer]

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
    chatOpts*: ChatFormatOptions
    sampling*: SamplingParams
    samplingOverrides*: SamplingOverrides

  ParsedChatReq* = object
    model*: string
    turns*: seq[ChatTurn]
    maxTokens*: Option[int]
    stream*: bool
    includeUsage*: bool
    chatOpts*: ChatFormatOptions
    sampling*: SamplingParams
    samplingOverrides*: SamplingOverrides

  ParsedAssistantOutput* = object
    reasoning*: string
    content*: string
    toolCalls*: seq[ChatToolCall]

  StreamDeltaKind* = enum
    sdkReasoning
    sdkContent
    sdkToolCall

  StreamDelta* = object
    kind*: StreamDeltaKind
    text*: string
    toolCall*: ChatToolCall

  StreamParserState = enum
    spThinking
    spContent
    spToolCall

  StreamOutputParser* = object
    state: StreamParserState
    pending: string
    toolBuf: string
    sawThinkBlock: bool
    startedInThink: bool
    stripLeadingContentNewline: bool
    callIdPrefix: string
    toolCallSeq: int
    tools: seq[JsonNode]
    allowToolCalls: bool

  StoredResponse* = object
    response*: OpenAiResponse
    turns*: seq[ChatTurn]
    reasoningTokens*: int
    cachedPromptTokens*: int

  ResponseStore* = object
    lock*: Lock
    initialized*: bool
    entries*: Table[string, StoredResponse]
    order*: seq[string]
    nextSeq*: int64

const
  MaxStoredResponses = 256
  ThinkOpenTag = "<think>"
  ThinkCloseTag = "</think>"
  ToolCallOpenTag = "<tool_call>"
  ToolCallCloseTag = "</tool_call>"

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

proc toOpenAiResponseJson*(v: OpenAiResponse, reasoningTokens = 0,
                           cachedPromptTokens = 0): string =
  ## Serialize an OpenAiResponse to JSON, attaching input_tokens_details and output_tokens_details.
  let raw = toOpenAiJson(v)
  if v.usage.isNone:
    return raw
  var node = parseJson(raw)
  if node.kind == JObject and node.hasKey("usage") and node["usage"].kind == JObject:
    node["usage"]["input_tokens_details"] = %*{"cached_tokens": cachedPromptTokens}
    node["usage"]["output_tokens_details"] = %*{"reasoning_tokens": reasoningTokens}
  $node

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

proc putResponse*(store: var ResponseStore, resp: OpenAiResponse, turns: seq[ChatTurn],
                  reasoningTokens = 0, cachedPromptTokens = 0) =
  ## Store a completed response and its conversation history, evicting oldest beyond capacity.
  acquire(store.lock)
  defer: release(store.lock)
  if not store.entries.hasKey(resp.id):
    store.order.add(resp.id)
  store.entries[resp.id] = StoredResponse(
    response: resp,
    turns: turns,
    reasoningTokens: reasoningTokens,
    cachedPromptTokens: cachedPromptTokens,
  )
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

proc extractImageUrl(item: JsonNode): string =
  ## Extract an image URL or data URI from an OpenAI Chat Completions or Responses API image content part.
  if item.kind != JObject:
    return ""
  if item.hasKey("image_url"):
    let imgNode = item["image_url"]
    if imgNode.kind == JString:
      return imgNode.getStr()
    if imgNode.kind == JObject and imgNode.hasKey("url") and imgNode["url"].kind == JString:
      return imgNode["url"].getStr()
  if item.hasKey("url") and item["url"].kind == JString:
    return item["url"].getStr()
  if item.hasKey("image") and item["image"].kind == JString:
    return item["image"].getStr()
  ""

proc extractContentAndImages(node: JsonNode): tuple[text: string, images: seq[string]] =
  ## Extract text and ordered image URLs from an OpenAI string or multipart content array,
  ## inserting Qwen4 <|vision_start|><|image_pad|><|vision_end|> markers at each image position.
  if node.isNil:
    return ("", @[])
  case node.kind
  of JString:
    return (node.getStr(), @[])
  of JArray:
    var hasImages = false
    for item in node:
      if item.kind == JObject and item.hasKey("type") and item["type"].kind == JString:
        let t = item["type"].getStr().toLowerAscii()
        if t in ["image_url", "image", "input_image"]:
          hasImages = true
          break
    if not hasImages:
      var parts: seq[string]
      for item in node:
        if item.kind == JString:
          parts.add(item.getStr())
        elif item.kind == JObject:
          if item.hasKey("text") and item["text"].kind == JString:
            parts.add(item["text"].getStr())
      return (parts.join("\n"), @[])
    var buf = ""
    for item in node:
      if item.kind == JString:
        buf.add(item.getStr())
      elif item.kind == JObject:
        let itemType = if item.hasKey("type") and item["type"].kind == JString:
          item["type"].getStr().toLowerAscii()
        else:
          ""
        if itemType in ["image_url", "image", "input_image"]:
          let url = extractImageUrl(item)
          if url.len == 0:
            raise newException(ValueError, "image content part is missing image_url")
          result.images.add(url)
          buf.add("<|vision_start|><|image_pad|><|vision_end|>")
        elif item.hasKey("text") and item["text"].kind == JString:
          buf.add(item["text"].getStr())
    result.text = buf
  else:
    return ("", @[])

proc parseSamplingParams(root: JsonNode): tuple[params: SamplingParams, overrides: SamplingOverrides] =
  ## Parse OpenAI, llama.cpp, and HF/vLLM sampling fields and track which fields were explicitly provided.
  result.params = defaultSamplingParams()
  if root.hasKey("temperature") and root["temperature"].kind in {JInt, JFloat}:
    result.params.temperature = float32(root["temperature"].getFloat())
    result.overrides.hasTemperature = true
  if root.hasKey("top_p") and root["top_p"].kind in {JInt, JFloat}:
    result.params.topP = float32(root["top_p"].getFloat())
    result.overrides.hasTopP = true
  if root.hasKey("top_k") and root["top_k"].kind == JInt:
    result.params.topK = root["top_k"].getInt()
    result.overrides.hasTopK = true
  if root.hasKey("min_p") and root["min_p"].kind in {JInt, JFloat}:
    result.params.minP = float32(root["min_p"].getFloat())
    result.overrides.hasMinP = true
  if root.hasKey("presence_penalty") and root["presence_penalty"].kind in {JInt, JFloat}:
    result.params.presencePenalty = float32(root["presence_penalty"].getFloat())
    result.overrides.hasPresencePenalty = true
  if root.hasKey("frequency_penalty") and root["frequency_penalty"].kind in {JInt, JFloat}:
    result.params.frequencyPenalty = float32(root["frequency_penalty"].getFloat())
    result.overrides.hasFrequencyPenalty = true
  if root.hasKey("repeat_penalty") and root["repeat_penalty"].kind in {JInt, JFloat}:
    result.params.repeatPenalty = float32(root["repeat_penalty"].getFloat())
    result.overrides.hasRepeatPenalty = true
  elif root.hasKey("repetition_penalty") and root["repetition_penalty"].kind in {JInt, JFloat}:
    result.params.repeatPenalty = float32(root["repetition_penalty"].getFloat())
    result.overrides.hasRepeatPenalty = true
  if root.hasKey("penalty_last_n") and root["penalty_last_n"].kind == JInt:
    result.params.penaltyLastN = max(0, root["penalty_last_n"].getInt())
    result.overrides.hasPenaltyLastN = true
  elif root.hasKey("repeat_last_n") and root["repeat_last_n"].kind == JInt:
    result.params.penaltyLastN = max(0, root["repeat_last_n"].getInt())
    result.overrides.hasPenaltyLastN = true
  if root.hasKey("dry_multiplier") and root["dry_multiplier"].kind in {JInt, JFloat}:
    result.params.dryMultiplier = max(0.0'f32, float32(root["dry_multiplier"].getFloat()))
    result.overrides.hasDryMultiplier = true
  if root.hasKey("dry_base") and root["dry_base"].kind in {JInt, JFloat}:
    result.params.dryBase = max(1.0'f32, float32(root["dry_base"].getFloat()))
    result.overrides.hasDryBase = true
  if root.hasKey("dry_allowed_length") and root["dry_allowed_length"].kind == JInt:
    result.params.dryAllowedLength = max(1, root["dry_allowed_length"].getInt())
    result.overrides.hasDryAllowedLength = true
  if root.hasKey("dry_penalty_last_n") and root["dry_penalty_last_n"].kind == JInt:
    result.params.dryPenaltyLastN = max(0, root["dry_penalty_last_n"].getInt())
    result.overrides.hasDryPenaltyLastN = true
  if root.hasKey("dry_think_only") and root["dry_think_only"].kind == JBool:
    result.params.dryThinkOnly = root["dry_think_only"].getBool()
    result.overrides.hasDryThinkOnly = true
  if root.hasKey("dry_sequence_breakers") and root["dry_sequence_breakers"].kind == JArray:
    var breakers: seq[string]
    for item in root["dry_sequence_breakers"]:
      if item.kind == JString:
        let s = item.getStr()
        if s.len > 0:
          breakers.add(s)
    result.params.drySequenceBreakers = breakers
    result.overrides.hasDrySequenceBreakers = true
  if root.hasKey("seed") and root["seed"].kind == JInt:
    result.params.seed = some(int64(root["seed"].getBiggestInt()))
    result.overrides.hasSeed = true

proc resolveRequestSampling*(parsed: SamplingParams, overrides: SamplingOverrides,
                             arch: string, chatOpts: ChatFormatOptions,
                             defaultPenaltyLastN = 0): SamplingParams =
  ## Resolve effective per-request sampling parameters using architecture and thinking-mode defaults.
  let thinkingEnabled = normalizeReasoningEffort(chatOpts.reasoningEffort) != "off"
  resolveSamplingParams(parsed, overrides, arch, thinkingEnabled, defaultPenaltyLastN = defaultPenaltyLastN)

proc parseChatFormatOptions(root: JsonNode): ChatFormatOptions =
  ## Parse reasoning effort, thinking toggles, and tool definitions from a JSON request body.
  if root.hasKey("reasoning_effort") and root["reasoning_effort"].kind == JString:
    result.reasoningEffort = root["reasoning_effort"].getStr()
  elif root.hasKey("reasoning") and root["reasoning"].kind == JObject:
    let rObj = root["reasoning"]
    if rObj.hasKey("effort") and rObj["effort"].kind == JString:
      result.reasoningEffort = rObj["effort"].getStr()

  if root.hasKey("chat_template_kwargs") and root["chat_template_kwargs"].kind == JObject:
    let kwargs = root["chat_template_kwargs"]
    if kwargs.hasKey("reasoning_effort") and kwargs["reasoning_effort"].kind == JString and
       result.reasoningEffort.len == 0:
      result.reasoningEffort = kwargs["reasoning_effort"].getStr()
    if kwargs.hasKey("enable_thinking") and kwargs["enable_thinking"].kind == JBool:
      if not kwargs["enable_thinking"].getBool():
        result.reasoningEffort = "off"
  if root.hasKey("enable_thinking") and root["enable_thinking"].kind == JBool:
    if not root["enable_thinking"].getBool():
      result.reasoningEffort = "off"

  if root.hasKey("tools") and root["tools"].kind == JArray:
    for tool in root["tools"]:
      if tool.kind == JObject:
        result.tools.add(tool)

  var rfNode: JsonNode = nil
  if root.hasKey("response_format") and root["response_format"].kind == JObject:
    rfNode = root["response_format"]
  elif root.hasKey("text") and root["text"].kind == JObject and
       root["text"].hasKey("format") and root["text"]["format"].kind == JObject:
    rfNode = root["text"]["format"]
  if not rfNode.isNil and rfNode.hasKey("type") and rfNode["type"].kind == JString:
    let rfType = rfNode["type"].getStr().toLowerAscii()
    if rfType == "json_schema":
      var schemaNode: JsonNode = nil
      if rfNode.hasKey("json_schema") and rfNode["json_schema"].kind == JObject:
        let jsObj = rfNode["json_schema"]
        if jsObj.hasKey("schema") and jsObj["schema"].kind == JObject:
          schemaNode = jsObj["schema"]
      elif rfNode.hasKey("schema") and rfNode["schema"].kind == JObject:
        schemaNode = rfNode["schema"]
      if not schemaNode.isNil:
        result.responseFormatInstruction =
          "You MUST respond ONLY with a single valid JSON object matching this exact JSON Schema (no markdown fences, no prose): " &
          $schemaNode
      else:
        result.responseFormatInstruction =
          "You MUST respond ONLY with a single valid JSON object (no markdown fences, no prose)."
    elif rfType == "json_object":
      result.responseFormatInstruction =
        "You MUST respond ONLY with a single valid JSON object (no markdown fences, no prose)."

proc parseToolCallsField(node: JsonNode): seq[ChatToolCall] =
  ## Parse an OpenAI assistant message tool_calls array into ChatToolCall values.
  if node.isNil or node.kind != JArray:
    return @[]
  for item in node:
    if item.kind != JObject:
      continue
    var tc: ChatToolCall
    if item.hasKey("id") and item["id"].kind == JString:
      tc.id = item["id"].getStr()
    if item.hasKey("function") and item["function"].kind == JObject:
      let fn = item["function"]
      if fn.hasKey("name") and fn["name"].kind == JString:
        tc.name = fn["name"].getStr()
      if fn.hasKey("arguments"):
        if fn["arguments"].kind == JString:
          tc.arguments = fn["arguments"].getStr()
        elif fn["arguments"].kind == JObject:
          tc.arguments = $fn["arguments"]
    else:
      if item.hasKey("name") and item["name"].kind == JString:
        tc.name = item["name"].getStr()
      if item.hasKey("arguments"):
        if item["arguments"].kind == JString:
          tc.arguments = item["arguments"].getStr()
        elif item["arguments"].kind == JObject:
          tc.arguments = $item["arguments"]
    if tc.name.len > 0:
      result.add(tc)

proc parseResponseRequest*(body: string): ParsedResponseReq =
  ## Parse a POST /v1/responses JSON body supporting openai_leap arrays, tools, reasoning, and sampling.
  let root = parseJson(body)
  if root.kind != JObject:
    raise newException(ValueError, "request body must be a JSON object")

  result.chatOpts = parseChatFormatOptions(root)
  let (parsedSampling, parsedOverrides) = parseSamplingParams(root)
  result.sampling = parsedSampling
  result.samplingOverrides = parsedOverrides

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
            let callId = if item.hasKey("call_id") and item["call_id"].kind == JString:
              item["call_id"].getStr()
            elif item.hasKey("id") and item["id"].kind == JString:
              item["id"].getStr()
            else:
              ""
            let name = if item.hasKey("name") and item["name"].kind == JString: item["name"].getStr() else: ""
            let args = if item.hasKey("arguments") and item["arguments"].kind == JString: item["arguments"].getStr() else: "{}"
            let tc = ChatToolCall(id: callId, name: name, arguments: args)
            if result.turns.len > 0 and result.turns[^1].role == "assistant":
              result.turns[^1].toolCalls.add(tc)
            else:
              result.turns.add(ChatTurn(role: "assistant", toolCalls: @[tc]))
          of "function_call_output":
            let callId = if item.hasKey("call_id") and item["call_id"].kind == JString:
              item["call_id"].getStr()
            else:
              ""
            let outStr = if item.hasKey("output") and item["output"].kind == JString: item["output"].getStr() else: ""
            result.turns.add(ChatTurn(role: "tool", content: outStr, toolCallId: callId))
          else:
            let role = if item.hasKey("role") and item["role"].kind == JString:
              item["role"].getStr()
            else:
              "user"
            let (text, imgs) = if item.hasKey("content"): extractContentAndImages(item["content"]) else: ("", @[])
            if text.len > 0 or imgs.len > 0:
              result.turns.add(ChatTurn(role: role, content: text, images: imgs))
    else:
      discard

proc parseChatCompletionRequest*(body: string): ParsedChatReq =
  ## Parse a POST /v1/chat/completions JSON body including tools, reasoning effort, and sampling params.
  let root = parseJson(body)
  if root.kind != JObject:
    raise newException(ValueError, "request body must be a JSON object")

  result.chatOpts = parseChatFormatOptions(root)
  let (parsedSampling, parsedOverrides) = parseSamplingParams(root)
  result.sampling = parsedSampling
  result.samplingOverrides = parsedOverrides

  if root.hasKey("model") and root["model"].kind == JString:
    result.model = root["model"].getStr()
  if root.hasKey("max_tokens") and root["max_tokens"].kind == JInt:
    result.maxTokens = some(root["max_tokens"].getInt())
  elif root.hasKey("max_completion_tokens") and root["max_completion_tokens"].kind == JInt:
    result.maxTokens = some(root["max_completion_tokens"].getInt())
  if root.hasKey("stream") and root["stream"].kind == JBool:
    result.stream = root["stream"].getBool()
  if root.hasKey("stream_options") and root["stream_options"].kind == JObject:
    let so = root["stream_options"]
    if so.hasKey("include_usage") and so["include_usage"].kind == JBool:
      result.includeUsage = so["include_usage"].getBool()

  if root.hasKey("messages") and root["messages"].kind == JArray:
    for msg in root["messages"]:
      if msg.kind != JObject:
        continue
      let role = if msg.hasKey("role") and msg["role"].kind == JString:
        msg["role"].getStr()
      else:
        "user"
      let (text, imgs) = if msg.hasKey("content"): extractContentAndImages(msg["content"]) else: ("", @[])
      var reasoning = ""
      if msg.hasKey("reasoning_content") and msg["reasoning_content"].kind == JString:
        reasoning = msg["reasoning_content"].getStr()
      elif msg.hasKey("reasoning") and msg["reasoning"].kind == JString:
        reasoning = msg["reasoning"].getStr()
      let toolCalls = if msg.hasKey("tool_calls"): parseToolCallsField(msg["tool_calls"]) else: @[]
      let toolCallId = if msg.hasKey("tool_call_id") and msg["tool_call_id"].kind == JString:
        msg["tool_call_id"].getStr()
      else:
        ""
      if text.len > 0 or imgs.len > 0 or reasoning.len > 0 or toolCalls.len > 0 or role == "tool":
        result.turns.add(ChatTurn(
          role: role,
          content: text,
          reasoning: reasoning,
          toolCalls: toolCalls,
          toolCallId: toolCallId,
          images: imgs,
        ))

proc parseChatCompletionTurns*(body: string): tuple[
  model: string,
  turns: seq[ChatTurn],
  maxTokens: Option[int],
  stream: bool,
] =
  ## Legacy wrapper returning core chat completion fields for callers that do not inspect sampling or tools.
  let req = parseChatCompletionRequest(body)
  (req.model, req.turns, req.maxTokens, req.stream)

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

proc lookupParamSchemaType(tools: seq[JsonNode], fnName, paramName: string): string =
  ## Return the JSON Schema "type" string for a tool parameter when declared in tools.
  for tool in tools:
    if tool.kind != JObject:
      continue
    let fnObj = if tool.hasKey("function") and tool["function"].kind == JObject:
      tool["function"]
    else:
      tool
    if not fnObj.hasKey("name") or fnObj["name"].kind != JString or
       fnObj["name"].getStr() != fnName:
      continue
    if fnObj.hasKey("parameters") and fnObj["parameters"].kind == JObject:
      let params = fnObj["parameters"]
      if params.hasKey("properties") and params["properties"].kind == JObject:
        let props = params["properties"]
        if props.hasKey(paramName) and props[paramName].kind == JObject:
          let prop = props[paramName]
          if prop.hasKey("type") and prop["type"].kind == JString:
            return prop["type"].getStr()
  ""

proc coerceParamValue(rawVal, schemaType: string): JsonNode =
  ## Convert a Qwen4 XML parameter string into a typed JSON value respecting declared schema types.
  if schemaType == "string":
    return %rawVal
  let trimmed = rawVal.strip()
  if trimmed.len == 0:
    return %rawVal
  if trimmed == "true":
    return %true
  if trimmed == "false":
    return %false
  if trimmed == "null":
    return newJNull()
  if (trimmed[0] == '{' and trimmed[^1] == '}') or
     (trimmed[0] == '[' and trimmed[^1] == ']'):
    try:
      return parseJson(trimmed)
    except CatchableError:
      return %rawVal
  if trimmed[0] in {'-', '0'..'9'}:
    # Avoid turning zero-padded identifiers like "02134" into integers.
    let hasLeadingZero = (trimmed.len > 1 and trimmed[0] == '0' and trimmed[1] in {'0'..'9'}) or
                         (trimmed.len > 2 and trimmed[0] == '-' and trimmed[1] == '0' and trimmed[2] in {'0'..'9'})
    if not hasLeadingZero:
      try:
        let parsed = parseJson(trimmed)
        if parsed.kind in {JInt, JFloat}:
          return parsed
      except CatchableError:
        discard
  %rawVal

proc stripSingleOuterNewlines(s: string): string =
  ## Strip at most one leading and one trailing newline added by Qwen4's XML parameter format.
  var startIdx = 0
  var endIdx = s.len
  if startIdx < endIdx and s[startIdx] == '\r':
    inc startIdx
  if startIdx < endIdx and s[startIdx] == '\n':
    inc startIdx
  if endIdx > startIdx and s[endIdx - 1] == '\n':
    dec endIdx
  if endIdx > startIdx and s[endIdx - 1] == '\r':
    dec endIdx
  s[startIdx ..< endIdx]

proc parseSingleToolCallBody*(body: string, callId: string,
                              tools: seq[JsonNode] = @[]): Option[ChatToolCall] =
  ## Parse the inner body of a <tool_call>...</tool_call> block (Qwen4 XML or JSON format).
  let fnIdx = body.find("<function=")
  if fnIdx >= 0:
    let nameStart = fnIdx + "<function=".len
    let nameEnd = body.find('>', nameStart)
    if nameEnd > nameStart:
      let fnName = body[nameStart ..< nameEnd].strip()
      let fnClose = body.find("</function>", nameEnd + 1)
      let paramRegion = if fnClose >= 0: body[nameEnd + 1 ..< fnClose] else: body[nameEnd + 1 .. ^1]
      var argsObj = newJObject()
      var pos = 0
      while pos < paramRegion.len:
        let pIdx = paramRegion.find("<parameter=", pos)
        if pIdx < 0:
          break
        let keyStart = pIdx + "<parameter=".len
        let keyEnd = paramRegion.find('>', keyStart)
        if keyEnd < 0:
          break
        let key = paramRegion[keyStart ..< keyEnd].strip()
        let valStart = keyEnd + 1
        let valEnd = paramRegion.find("</parameter>", valStart)
        if valEnd < 0:
          break
        let rawVal = stripSingleOuterNewlines(paramRegion[valStart ..< valEnd])
        let schemaType = lookupParamSchemaType(tools, fnName, key)
        argsObj[key] = coerceParamValue(rawVal, schemaType)
        pos = valEnd + "</parameter>".len
      if fnName.len > 0:
        return some(ChatToolCall(id: callId, name: fnName, arguments: $argsObj))

  let trimmed = body.strip()
  if trimmed.len > 0 and trimmed[0] == '{':
    try:
      let j = parseJson(trimmed)
      if j.kind == JObject and j.hasKey("name") and j["name"].kind == JString:
        let fnName = j["name"].getStr()
        let argsStr = if j.hasKey("arguments"):
          if j["arguments"].kind == JString: j["arguments"].getStr()
          else: $j["arguments"]
        else:
          "{}"
        return some(ChatToolCall(id: callId, name: fnName, arguments: argsStr))
    except CatchableError:
      discard
  none(ChatToolCall)

proc parseAssistantOutput*(rawText: string, startedInThink: bool,
                           callIdPrefix = "call",
                           tools: seq[JsonNode] = @[],
                           allowToolCalls = true): ParsedAssistantOutput =
  ## Split raw generated model text into reasoning_content, visible content, and structured tool_calls.
  var remainder = rawText
  var hadThink = false

  if startedInThink:
    hadThink = true
    var work = rawText
    if work.startsWith(ThinkOpenTag):
      work = work[ThinkOpenTag.len .. ^1]
    let closeIdx = work.find(ThinkCloseTag)
    if closeIdx >= 0:
      result.reasoning = work[0 ..< closeIdx].strip()
      remainder = work[closeIdx + ThinkCloseTag.len .. ^1]
    else:
      result.reasoning = work.strip()
      remainder = ""
  else:
    let openIdx = rawText.find(ThinkOpenTag)
    if openIdx >= 0:
      hadThink = true
      let bodyStart = openIdx + ThinkOpenTag.len
      let closeIdx = rawText.find(ThinkCloseTag, bodyStart)
      if closeIdx >= 0:
        result.reasoning = rawText[bodyStart ..< closeIdx].strip()
        remainder = rawText[0 ..< openIdx] & rawText[closeIdx + ThinkCloseTag.len .. ^1]
      else:
        result.reasoning = rawText[bodyStart .. ^1].strip()
        remainder = rawText[0 ..< openIdx]

  if hadThink:
    var trimStart = 0
    while trimStart < remainder.len and remainder[trimStart] in {'\r', '\n'}:
      inc trimStart
    if trimStart > 0:
      remainder = remainder[trimStart .. ^1]

  if not allowToolCalls:
    result.content = remainder
    return

  var visible = ""
  var pos = 0
  var callIdx = 0
  while pos < remainder.len:
    let tcStart = remainder.find(ToolCallOpenTag, pos)
    if tcStart < 0:
      visible.add(remainder[pos .. ^1])
      break
    let tcEnd = remainder.find(ToolCallCloseTag, tcStart + ToolCallOpenTag.len)
    if tcEnd < 0:
      visible.add(remainder[pos .. ^1])
      break
    if tcStart > pos:
      visible.add(remainder[pos ..< tcStart])
    let body = remainder[tcStart + ToolCallOpenTag.len ..< tcEnd]
    inc callIdx
    let parsedTc = parseSingleToolCallBody(body, &"{callIdPrefix}_{callIdx}", tools)
    if parsedTc.isSome:
      result.toolCalls.add(parsedTc.get)
    else:
      visible.add(remainder[tcStart ..< tcEnd + ToolCallCloseTag.len])
    pos = tcEnd + ToolCallCloseTag.len

  if result.toolCalls.len > 0:
    result.content = visible.strip()
  else:
    result.content = visible

proc longestTagPrefixSuffix(s: string, tags: openArray[string]): int =
  ## Return the length of the longest suffix of s that is a strict prefix of any tag in tags.
  var maxKeep = 0
  for tag in tags:
    let upper = min(s.len, tag.len - 1)
    for k in countdown(upper, 1):
      if k <= maxKeep:
        break
      var match = true
      for j in 0 ..< k:
        if s[s.len - k + j] != tag[j]:
          match = false
          break
      if match:
        maxKeep = k
        break
  maxKeep

proc initStreamOutputParser*(startedInThink: bool, callIdPrefix = "call",
                             tools: seq[JsonNode] = @[],
                             allowToolCalls = true): StreamOutputParser =
  ## Create an incremental streaming parser separating reasoning, visible text, and tool calls.
  StreamOutputParser(
    state: if startedInThink: spThinking else: spContent,
    startedInThink: startedInThink,
    sawThinkBlock: startedInThink,
    stripLeadingContentNewline: startedInThink,
    callIdPrefix: callIdPrefix,
    toolCallSeq: 0,
    tools: tools,
    allowToolCalls: allowToolCalls,
  )

proc feed*(p: var StreamOutputParser, chunk: string): seq[StreamDelta] =
  ## Feed a newly decoded UTF-8 delta and return immediately streamable reasoning, content, or tool events.
  if chunk.len == 0:
    return @[]
  if p.state == spToolCall:
    p.toolBuf.add(chunk)
  else:
    p.pending.add(chunk)

  while true:
    case p.state
    of spThinking:
      let closeIdx = p.pending.find(ThinkCloseTag)
      if closeIdx >= 0:
        if closeIdx > 0:
          result.add(StreamDelta(kind: sdkReasoning, text: p.pending[0 ..< closeIdx]))
        p.pending = p.pending[closeIdx + ThinkCloseTag.len .. ^1]
        p.state = spContent
        p.stripLeadingContentNewline = true
        continue
      let keep = longestTagPrefixSuffix(p.pending, [ThinkCloseTag])
      let emitLen = p.pending.len - keep
      if emitLen > 0:
        result.add(StreamDelta(kind: sdkReasoning, text: p.pending[0 ..< emitLen]))
        p.pending = p.pending[emitLen .. ^1]
      break
    of spContent:
      if p.stripLeadingContentNewline:
        var i = 0
        while i < p.pending.len and p.pending[i] in {'\r', '\n'}:
          inc i
        if i > 0:
          p.pending = p.pending[i .. ^1]
        if p.pending.len > 0:
          p.stripLeadingContentNewline = false
        else:
          break

      let tcIdx = if p.allowToolCalls: p.pending.find(ToolCallOpenTag) else: -1
      let thIdx = if not p.sawThinkBlock: p.pending.find(ThinkOpenTag) else: -1
      if thIdx >= 0 and (tcIdx < 0 or thIdx < tcIdx):
        if thIdx > 0:
          result.add(StreamDelta(kind: sdkContent, text: p.pending[0 ..< thIdx]))
        p.pending = p.pending[thIdx + ThinkOpenTag.len .. ^1]
        p.sawThinkBlock = true
        p.state = spThinking
        continue
      if tcIdx >= 0:
        if tcIdx > 0:
          result.add(StreamDelta(kind: sdkContent, text: p.pending[0 ..< tcIdx]))
        p.toolBuf = p.pending[tcIdx + ToolCallOpenTag.len .. ^1]
        p.pending = ""
        p.state = spToolCall
        continue

      let keep = if p.allowToolCalls:
        if p.sawThinkBlock:
          longestTagPrefixSuffix(p.pending, [ToolCallOpenTag])
        else:
          longestTagPrefixSuffix(p.pending, [ToolCallOpenTag, ThinkOpenTag])
      else:
        if p.sawThinkBlock:
          0
        else:
          longestTagPrefixSuffix(p.pending, [ThinkOpenTag])
      let emitLen = p.pending.len - keep
      if emitLen > 0:
        result.add(StreamDelta(kind: sdkContent, text: p.pending[0 ..< emitLen]))
        p.pending = p.pending[emitLen .. ^1]
      break
    of spToolCall:
      let closeIdx = p.toolBuf.find(ToolCallCloseTag)
      if closeIdx < 0:
        break
      let body = p.toolBuf[0 ..< closeIdx]
      let rest = p.toolBuf[closeIdx + ToolCallCloseTag.len .. ^1]
      p.toolBuf = ""
      inc p.toolCallSeq
      let parsedTc = parseSingleToolCallBody(body, &"{p.callIdPrefix}_{p.toolCallSeq}", p.tools)
      if parsedTc.isSome:
        result.add(StreamDelta(kind: sdkToolCall, toolCall: parsedTc.get))
      else:
        result.add(StreamDelta(kind: sdkContent, text: ToolCallOpenTag & body & ToolCallCloseTag))
      p.pending = rest
      p.state = spContent
      continue

proc flush*(p: var StreamOutputParser): seq[StreamDelta] =
  ## Flush any held-back suffix bytes when generation ends.
  case p.state
  of spThinking:
    if p.pending.len > 0:
      result.add(StreamDelta(kind: sdkReasoning, text: p.pending))
      p.pending = ""
  of spContent:
    if p.pending.len > 0:
      result.add(StreamDelta(kind: sdkContent, text: p.pending))
      p.pending = ""
  of spToolCall:
    if p.toolBuf.len > 0:
      result.add(StreamDelta(kind: sdkContent, text: ToolCallOpenTag & p.toolBuf))
      p.toolBuf = ""

proc buildOpenAiResponse*(respId, msgId, modelName, outText: string,
                          inputTokens, outputTokens: int,
                          status = "completed",
                          instructions: Option[string] = none(string),
                          previousResponseId: Option[string] = none(string),
                          maxOutputTokens: Option[int] = none(int),
                          metadata: Option[Table[string, string]] = none(Table[string, string]),
                          storeFlag: Option[bool] = some(true),
                          reasoningText = "",
                          toolCalls: seq[ChatToolCall] = @[]): OpenAiResponse =
  ## Construct an openai_leap OpenAiResponse with reasoning summary, message text, and function_call items.
  var outputs: seq[ResponseOutput]
  if reasoningText.len > 0:
    outputs.add(ResponseOutput(
      id: "rs_" & respId,
      `type`: "reasoning",
      status: some(status),
      summary: some(@[ReasoningSummaryPart(
        `type`: "summary_text",
        text: reasoningText,
      )]),
    ))

  if outText.len > 0 or toolCalls.len == 0:
    let outPart = ResponseOutputContent(
      `type`: "output_text",
      text: some(outText),
    )
    outputs.add(ResponseOutput(
      id: msgId,
      `type`: "message",
      status: some(status),
      role: some("assistant"),
      content: some(@[outPart]),
    ))

  for idx, tc in toolCalls:
    outputs.add(ResponseOutput(
      id: &"fc_{respId}_{idx + 1}",
      `type`: "function_call",
      status: some("completed"),
      call_id: some(tc.id),
      name: some(tc.name),
      arguments: some(tc.arguments),
    ))

  result = OpenAiResponse(
    id: respId,
    `object`: "response",
    created_at: epochTime().int,
    model: modelName,
    status: status,
    instructions: instructions,
    max_output_tokens: maxOutputTokens,
    metadata: metadata,
    output: outputs,
    output_text: some(outText),
    previous_response_id: previousResponseId,
    store: storeFlag,
    usage: some(ResponseUsage(
      input_tokens: inputTokens,
      output_tokens: outputTokens,
      total_tokens: inputTokens + outputTokens,
    )),
  )

proc formatChatCompletionResp*(chatId, modelName: string, created: int,
                               parsed: ParsedAssistantOutput,
                               finishReason: string,
                               promptTokens, completionTokens: int,
                               reasoningTokens = 0,
                               cachedPromptTokens = 0): string =
  ## Format a non-streaming /v1/chat/completions JSON response with reasoning_content and tool_calls.
  var msgObj = %*{
    "role": "assistant",
    "content": parsed.content,
  }
  if parsed.reasoning.len > 0:
    msgObj["reasoning_content"] = %parsed.reasoning
  if parsed.toolCalls.len > 0:
    var tcArr = newJArray()
    for tc in parsed.toolCalls:
      tcArr.add(%*{
        "id": tc.id,
        "type": "function",
        "function": {
          "name": tc.name,
          "arguments": tc.arguments,
        },
      })
    msgObj["tool_calls"] = tcArr

  let effectiveFinish = if parsed.toolCalls.len > 0: "tool_calls"
                        elif finishReason.len > 0: finishReason
                        else: "stop"
  let payload = %*{
    "id": chatId,
    "object": "chat.completion",
    "created": created,
    "model": modelName,
    "system_fingerprint": "hippo_leap",
    "choices": [{
      "index": 0,
      "message": msgObj,
      "finish_reason": effectiveFinish,
    }],
    "usage": {
      "prompt_tokens": promptTokens,
      "completion_tokens": completionTokens,
      "total_tokens": promptTokens + completionTokens,
      "prompt_tokens_details": {
        "cached_tokens": cachedPromptTokens,
      },
      "completion_tokens_details": {
        "reasoning_tokens": reasoningTokens,
      },
    },
  }
  $payload

proc sseEvent*(eventName, dataJson: string): string =
  ## Format a single Server-Sent Event block.
  &"event: {eventName}\ndata: {dataJson}\n\n"

proc formatResponseStreamStart*(respId, msgId, modelName: string, createdAt: int,
                                instructions: Option[string] = none(string),
                                previousResponseId: Option[string] = none(string),
                                maxOutputTokens: Option[int] = none(int),
                                metadata: Option[Table[string, string]] = none(Table[string, string]),
                                storeFlag: Option[bool] = some(true),
                                openMessageImmediately = true): string =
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
  if openMessageImmediately:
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

proc formatResponseMessageOpen*(msgId: string, outputIndex = 0): string =
  ## Format output_item.added and content_part.added SSE events when opening a message output item.
  result.add(sseEvent("response.output_item.added", $(%*{
    "type": "response.output_item.added",
    "output_index": outputIndex,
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
    "output_index": outputIndex,
    "content_index": 0,
    "part": {
      "type": "output_text",
      "text": "",
    },
  })))

proc formatResponseReasoningDelta*(respId, delta: string, outputIndex = 0): string =
  ## Format a response.reasoning_summary_text.delta SSE event for live thinking token streaming.
  if delta.len == 0:
    return ""
  sseEvent("response.reasoning_summary_text.delta", $(%*{
    "type": "response.reasoning_summary_text.delta",
    "item_id": "rs_" & respId,
    "output_index": outputIndex,
    "summary_index": 0,
    "delta": delta,
  }))

proc formatResponseTextDelta*(msgId, delta: string, outputIndex = 0): string =
  ## Format a single response.output_text.delta SSE event for live token streaming.
  if delta.len == 0:
    return ""
  sseEvent("response.output_text.delta", $(%*{
    "type": "response.output_text.delta",
    "item_id": msgId,
    "output_index": outputIndex,
    "content_index": 0,
    "delta": delta,
  }))

proc formatResponseToolCallEvents*(respId: string, tc: ChatToolCall,
                                   outputIndex: int, toolIdx: int): string =
  ## Format Responses API SSE events for a completed function_call output item.
  let itemId = &"fc_{respId}_{toolIdx}"
  result.add(sseEvent("response.output_item.added", $(%*{
    "type": "response.output_item.added",
    "output_index": outputIndex,
    "item": {
      "id": itemId,
      "type": "function_call",
      "status": "in_progress",
      "call_id": tc.id,
      "name": tc.name,
      "arguments": "",
    },
  })))
  result.add(sseEvent("response.function_call_arguments.delta", $(%*{
    "type": "response.function_call_arguments.delta",
    "item_id": itemId,
    "output_index": outputIndex,
    "delta": tc.arguments,
  })))
  result.add(sseEvent("response.function_call_arguments.done", $(%*{
    "type": "response.function_call_arguments.done",
    "item_id": itemId,
    "output_index": outputIndex,
    "arguments": tc.arguments,
  })))
  result.add(sseEvent("response.output_item.done", $(%*{
    "type": "response.output_item.done",
    "output_index": outputIndex,
    "item": {
      "id": itemId,
      "type": "function_call",
      "status": "completed",
      "call_id": tc.id,
      "name": tc.name,
      "arguments": tc.arguments,
    },
  })))

proc formatResponseStreamEnd*(resp: OpenAiResponse, msgId: string,
                              closeMessage = true, msgOutputIndex = 0,
                              reasoningTokens = 0,
                              cachedPromptTokens = 0): string =
  ## Format the closing OpenAI Responses API SSE events including response.completed.
  let fullText = if resp.output_text.isSome: resp.output_text.get else: ""
  let completedJson = parseJson(toOpenAiResponseJson(resp, reasoningTokens, cachedPromptTokens))
  if closeMessage:
    result.add(sseEvent("response.output_text.done", $(%*{
      "type": "response.output_text.done",
      "item_id": msgId,
      "output_index": msgOutputIndex,
      "content_index": 0,
      "text": fullText,
    })))
    result.add(sseEvent("response.content_part.done", $(%*{
      "type": "response.content_part.done",
      "item_id": msgId,
      "output_index": msgOutputIndex,
      "content_index": 0,
      "part": {
        "type": "output_text",
        "text": fullText,
      },
    })))
    result.add(sseEvent("response.output_item.done", $(%*{
      "type": "response.output_item.done",
      "output_index": msgOutputIndex,
      "item": {
        "id": msgId,
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": fullText}],
      },
    })))
  result.add(sseEvent("response.completed", $(%*{"type": "response.completed", "response": completedJson})))

proc formatResponseSse*(resp: OpenAiResponse, msgId: string, deltas: seq[string],
                        reasoningTokens = 0, cachedPromptTokens = 0): string =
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
  result.add(formatResponseStreamEnd(resp, msgId, reasoningTokens = reasoningTokens,
                                     cachedPromptTokens = cachedPromptTokens))

proc formatChatChunkDelta*(chatId, modelName: string, created: int,
                           content: string, finishReason = "",
                           reasoningContent = ""): string =
  ## Format a single OpenAI Chat Completions SSE chunk with content or reasoning_content delta.
  var deltaObj = %*{"role": "assistant"}
  if reasoningContent.len > 0:
    deltaObj["reasoning_content"] = %reasoningContent
    deltaObj["content"] = %""
  elif content.len > 0 or finishReason.len == 0:
    deltaObj["content"] = %content
  let finishNode = if finishReason.len > 0: %finishReason else: newJNull()
  let chunk = %*{
    "id": chatId,
    "object": "chat.completion.chunk",
    "created": created,
    "model": modelName,
    "system_fingerprint": "hippo_leap",
    "choices": [{
      "index": 0,
      "delta": deltaObj,
      "finish_reason": finishNode,
    }],
  }
  "data: " & $chunk & "\n\n"

proc formatChatChunkToolCall*(chatId, modelName: string, created: int,
                              tc: ChatToolCall, tcIndex: int): string =
  ## Format a Chat Completions SSE chunk carrying a parsed assistant tool call.
  let chunk = %*{
    "id": chatId,
    "object": "chat.completion.chunk",
    "created": created,
    "model": modelName,
    "system_fingerprint": "hippo_leap",
    "choices": [{
      "index": 0,
      "delta": {
        "role": "assistant",
        "tool_calls": [{
          "index": tcIndex,
          "id": tc.id,
          "type": "function",
          "function": {
            "name": tc.name,
            "arguments": tc.arguments,
          },
        }],
      },
      "finish_reason": newJNull(),
    }],
  }
  "data: " & $chunk & "\n\n"

proc formatChatChunkUsage*(chatId, modelName: string, created: int,
                           promptTokens, completionTokens: int,
                           reasoningTokens = 0,
                           cachedPromptTokens = 0): string =
  ## Format the trailing Chat Completions usage SSE chunk emitted when stream_options.include_usage is true.
  let chunk = %*{
    "id": chatId,
    "object": "chat.completion.chunk",
    "created": created,
    "model": modelName,
    "system_fingerprint": "hippo_leap",
    "choices": [],
    "usage": {
      "prompt_tokens": promptTokens,
      "completion_tokens": completionTokens,
      "total_tokens": promptTokens + completionTokens,
      "prompt_tokens_details": {
        "cached_tokens": cachedPromptTokens,
      },
      "completion_tokens_details": {
        "reasoning_tokens": reasoningTokens,
      },
    },
  }
  "data: " & $chunk & "\n\n"

proc formatChatStreamDone*(): string =
  ## Format the terminating Chat Completions SSE marker.
  "data: [DONE]\n\n"
