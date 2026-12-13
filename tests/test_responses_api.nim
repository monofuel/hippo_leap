## Unit tests for OpenAI Responses API protocol helpers and openai_leap round-trip compatibility.

import
  std/[json, options, strutils, tables],
  jsony,
  openai_leap/common as oai_common,
  hippo_leap/[responses_api, sampling, tokenizer]

proc testMultiTurnTemplates() =
  ## Verify multi-turn formatting across ChatML and Llama 3 chat templates.
  var vChatMl: Vocab
  vChatMl.chatTemplate = "{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}"
  let formatted = formatChatMessages(vChatMl, @[
    ChatTurn(role: "developer", content: "Be concise."),
    ChatTurn(role: "user", content: "Hi"),
    ChatTurn(role: "assistant", content: "Hello"),
    ChatTurn(role: "user", content: "2+2?"),
  ])
  doAssert "<|im_start|>system\nBe concise.<|im_end|>\n" in formatted
  doAssert "<|im_start|>user\nHi<|im_end|>\n" in formatted
  doAssert "<|im_start|>assistant\nHello<|im_end|>\n" in formatted
  doAssert formatted.endsWith("<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n")

  var vLlama: Vocab
  vLlama.chatTemplate = "<|start_header_id|>user<|end_header_id|>"
  let llamaFmt = formatChatMessages(vLlama, @[
    ChatTurn(role: "system", content: "Sys"),
    ChatTurn(role: "user", content: "Hello"),
  ])
  doAssert llamaFmt.startsWith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSys<|eot_id|>")
  doAssert llamaFmt.endsWith("<|start_header_id|>assistant<|end_header_id|>\n\n")

proc testRequestParsingAndRoundTrip() =
  ## Verify openai_leap CreateResponseReq JSON, string shorthand, and OpenAiResponse round-trip.
  let oaiReq = CreateResponseReq(
    model: "racha-v9",
    instructions: some("Answer in Nim."),
    max_output_tokens: some(64),
    stream: some(true),
    input: some(@[
      ResponseInput(
        `type`: "message",
        role: some("user"),
        content: some(@[
          ResponseInputContent(`type`: "input_text", text: some("Hello from openai_leap"))
        ]),
      )
    ]),
  )
  let parsed = parseResponseRequest(toOpenAiJson(oaiReq))
  doAssert parsed.model == "racha-v9"
  doAssert parsed.instructions == some("Answer in Nim.")
  doAssert parsed.maxOutputTokens == some(64)
  doAssert parsed.stream
  doAssert parsed.turns.len == 1
  doAssert parsed.turns[0].role == "user"
  doAssert parsed.turns[0].content == "Hello from openai_leap"

  let shortReq = parseResponseRequest($(%*{
    "model": "base",
    "input": "Quick string input",
    "previous_response_id": "resp_1",
  }))
  doAssert shortReq.turns.len == 1
  doAssert shortReq.turns[0].content == "Quick string input"
  doAssert shortReq.previousResponseId == some("resp_1")

  let resp = buildOpenAiResponse(
    respId = "resp_42",
    msgId = "msg_42",
    modelName = "racha-v9",
    outText = "4",
    inputTokens = 12,
    outputTokens = 1,
    instructions = some("Answer concisely."),
  )
  let serialized = toOpenAiJson(resp)
  let decoded = fromJson(serialized, OpenAiResponse)
  doAssert decoded.id == "resp_42"
  doAssert decoded.`object` == "response"
  doAssert decoded.status == "completed"
  doAssert decoded.model == "racha-v9"
  doAssert decoded.output_text == some("4")
  doAssert decoded.output.len == 1
  doAssert decoded.output[0].`type` == "message"
  doAssert decoded.output[0].content.isSome
  doAssert decoded.output[0].content.get[0].text == some("4")
  doAssert decoded.usage.isSome
  doAssert decoded.usage.get.input_tokens == 12
  doAssert decoded.usage.get.output_tokens == 1
  doAssert decoded.usage.get.total_tokens == 13

proc testResponseStoreAndSse() =
  ## Verify ResponseStore lifecycle and SSE event stream formatting for openai_leap clients.
  var store: ResponseStore
  initResponseStore(store)
  let (rid, mid) = nextResponseIds(store)
  let resp = buildOpenAiResponse(rid, mid, "qwen4", "hello world", 10, 2)
  putResponse(store, resp, @[
    ChatTurn(role: "user", content: "hi"),
    ChatTurn(role: "assistant", content: "hello world"),
  ])
  let got = getStoredResponse(store, rid)
  doAssert got.isSome
  doAssert got.get.turns.len == 2

  let sse = formatResponseSse(resp, mid, @["hello", " world"])
  var sawDeltas: seq[string]
  var sawCompleted = false
  for blockStr in sse.split("\n\n"):
    if blockStr.strip().len == 0:
      continue
    for line in blockStr.splitLines():
      if line.startsWith("data: "):
        let j = parseJson(line[6 .. ^1])
        let evType = j["type"].getStr()
        if evType == "response.output_text.delta":
          sawDeltas.add(j["delta"].getStr())
        elif evType == "response.completed":
          let completed = fromJson($j["response"], OpenAiResponse)
          doAssert completed.id == rid
          doAssert completed.output_text == some("hello world")
          sawCompleted = true
  doAssert sawDeltas == @["hello", " world"]
  doAssert sawCompleted

  doAssert deleteStoredResponse(store, rid)
  doAssert getStoredResponse(store, rid).isNone
  doAssert not deleteStoredResponse(store, rid)

  let chatChunkLine = formatChatChunkDelta("chatcmpl-1", "qwen4", 123, "hi")
  doAssert chatChunkLine.startsWith("data: ")
  let chatDecoded = fromJson(chatChunkLine[6 .. ^1].strip(), ChatCompletionChunk)
  doAssert chatDecoded.id == "chatcmpl-1"
  doAssert chatDecoded.`object` == "chat.completion.chunk"
  doAssert chatDecoded.choices.len == 1
  doAssert chatDecoded.choices[0].delta.isSome
  doAssert chatDecoded.choices[0].delta.get.content == "hi"
  doAssert formatChatStreamDone() == "data: [DONE]\n\n"

proc testReasoningAndToolParsing() =
  ## Verify <think> splitting, Qwen4 XML & JSON <tool_call> parsing, and schema-aware argument typing.
  let tools = @[%*{
    "type": "function",
    "function": {
      "name": "lookup_weather",
      "parameters": {
        "type": "object",
        "properties": {
          "city": {"type": "string"},
          "zip": {"type": "string"},
          "days": {"type": "integer"},
        },
      },
    },
  }]

  let rawThink = "Let me check.\n</think>\n\n<tool_call>\n<function=lookup_weather>\n" &
                 "<parameter=city>\nSeattle\n</parameter>\n" &
                 "<parameter=zip>\n02134\n</parameter>\n" &
                 "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
  let parsed = parseAssistantOutput(rawThink, startedInThink = true, callIdPrefix = "c", tools = tools)
  doAssert parsed.reasoning == "Let me check."
  doAssert parsed.content == ""
  doAssert parsed.toolCalls.len == 1
  doAssert parsed.toolCalls[0].id == "c_1"
  doAssert parsed.toolCalls[0].name == "lookup_weather"
  let args = parseJson(parsed.toolCalls[0].arguments)
  doAssert args["city"].getStr() == "Seattle"
  doAssert args["zip"].kind == JString and args["zip"].getStr() == "02134"
  doAssert args["days"].kind == JInt and args["days"].getInt() == 3

  let truncated = parseAssistantOutput("Still thinking about LRU...", startedInThink = true)
  doAssert truncated.reasoning == "Still thinking about LRU..."
  doAssert truncated.content == ""
  doAssert truncated.toolCalls.len == 0

  let jsonFallback = parseAssistantOutput(
    """<tool_call>{"name":"ping","arguments":{"host":"azem"}}</tool_call>""",
    startedInThink = false,
  )
  doAssert jsonFallback.toolCalls.len == 1
  doAssert jsonFallback.toolCalls[0].name == "ping"
  doAssert parseJson(jsonFallback.toolCalls[0].arguments)["host"].getStr() == "azem"

proc testStreamOutputParser() =
  ## Verify incremental StreamOutputParser splits reasoning, content, and tool calls across split tags.
  let raw = "Plan step 1.</think>\nHello!<tool_call>\n<function=echo>\n<parameter=msg>\nhi\n</parameter>\n</function>\n</tool_call>"
  var parser = initStreamOutputParser(startedInThink = true, callIdPrefix = "sc")
  var gotReasoning = ""
  var gotContent = ""
  var gotCalls: seq[ChatToolCall]

  var pos = 0
  while pos < raw.len:
    let step = min(3, raw.len - pos)
    for d in parser.feed(raw[pos ..< pos + step]):
      case d.kind
      of sdkReasoning: gotReasoning.add(d.text)
      of sdkContent: gotContent.add(d.text)
      of sdkToolCall: gotCalls.add(d.toolCall)
    pos += step
  for d in parser.flush():
    case d.kind
    of sdkReasoning: gotReasoning.add(d.text)
    of sdkContent: gotContent.add(d.text)
    of sdkToolCall: gotCalls.add(d.toolCall)

  doAssert gotReasoning == "Plan step 1."
  doAssert gotContent == "Hello!"
  doAssert gotCalls.len == 1
  doAssert gotCalls[0].name == "echo"
  doAssert parseJson(gotCalls[0].arguments)["msg"].getStr() == "hi"

proc testChatRequestAndResponseFormats() =
  ## Verify sampling params, reasoning_effort, tools, and openai_leap response deserialization.
  let reqJson = $(%*{
    "model": "racha-v9",
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 40,
    "min_p": 0.05,
    "presence_penalty": 0.5,
    "seed": 99,
    "reasoning_effort": "none",
    "stream": true,
    "stream_options": {"include_usage": true},
    "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
    "messages": [
      {"role": "system", "content": "Be brief."},
      {"role": "user", "content": "Ping azem"},
      {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Need ping.",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
      },
      {"role": "tool", "tool_call_id": "c1", "content": "pong"},
    ],
  })
  let parsed = parseChatCompletionRequest(reqJson)
  doAssert parsed.includeUsage
  doAssert parsed.chatOpts.reasoningEffort == "none"
  doAssert parsed.chatOpts.tools.len == 1
  doAssert parsed.sampling.temperature > 0.19'f32 and parsed.sampling.temperature < 0.21'f32
  doAssert parsed.sampling.topK == 40
  doAssert parsed.sampling.presencePenalty > 0.49'f32
  doAssert parsed.sampling.seed == some(99'i64)
  doAssert parsed.turns.len == 4
  doAssert parsed.turns[2].toolCalls.len == 1
  doAssert parsed.turns[2].reasoning == "Need ping."
  doAssert parsed.turns[3].role == "tool" and parsed.turns[3].toolCallId == "c1"

  let outParsed = ParsedAssistantOutput(
    reasoning: "Checked host.",
    content: "",
    toolCalls: @[ChatToolCall(id: "call_1", name: "ping", arguments: """{"host":"azem"}""")],
  )
  let respJson = formatChatCompletionResp("chatcmpl-9", "racha-v9", 100, outParsed, "stop", 20, 8)
  let rawNode = parseJson(respJson)
  doAssert rawNode["choices"][0]["finish_reason"].getStr() == "tool_calls"
  doAssert rawNode["choices"][0]["message"]["reasoning_content"].getStr() == "Checked host."
  doAssert rawNode["usage"]["completion_tokens"].getInt() == 8
  let decoded = fromJson(respJson, CreateChatCompletionResp)
  doAssert decoded.choices[0].finish_reason == "tool_calls"
  doAssert decoded.choices[0].message.isSome
  doAssert decoded.choices[0].message.get.tool_calls.isSome
  doAssert decoded.choices[0].message.get.tool_calls.get[0].function.name == "ping"

  let respApi = buildOpenAiResponse(
    respId = "resp_9",
    msgId = "msg_9",
    modelName = "racha-v9",
    outText = "",
    inputTokens = 20,
    outputTokens = 8,
    reasoningText = "Checked host.",
    toolCalls = outParsed.toolCalls,
  )
  let respApiDecoded = fromJson(toOpenAiJson(respApi), OpenAiResponse)
  doAssert respApiDecoded.output.len == 2
  doAssert respApiDecoded.output[0].`type` == "reasoning"
  doAssert respApiDecoded.output[1].`type` == "function_call"
  doAssert respApiDecoded.output[1].call_id == some("call_1")
  doAssert respApiDecoded.output[1].name == some("ping")

proc testResponseFormatAndNoToolCalls() =
  ## Verify response_format json_schema/json_object parsing and allowToolCalls=false behavior.
  let schemaReq = $(%*{
    "model": "racha-v9",
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "cls",
        "schema": {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]},
      },
    },
    "messages": [{"role": "user", "content": "Classify"}],
  })
  let parsedSchema = parseChatCompletionRequest(schemaReq)
  doAssert "JSON Schema" in parsedSchema.chatOpts.responseFormatInstruction
  doAssert "\"kind\"" in parsedSchema.chatOpts.responseFormatInstruction

  let objReq = $(%*{
    "model": "racha-v9",
    "response_format": {"type": "json_object"},
    "messages": [{"role": "user", "content": "Return JSON"}],
  })
  let parsedObj = parseChatCompletionRequest(objReq)
  doAssert "valid JSON object" in parsedObj.chatOpts.responseFormatInstruction

  let rawLeaked = "<tool_call><function=game_action></function></tool_call>"
  let noTools = parseAssistantOutput(rawLeaked, startedInThink = false, allowToolCalls = false)
  doAssert noTools.toolCalls.len == 0
  doAssert noTools.content == rawLeaked

  var sp = initStreamOutputParser(startedInThink = false, allowToolCalls = false)
  var gotText = ""
  for d in sp.feed(rawLeaked):
    doAssert d.kind == sdkContent
    gotText.add(d.text)
  for d in sp.flush():
    doAssert d.kind == sdkContent
    gotText.add(d.text)
  doAssert gotText == rawLeaked

proc testQwen4DefaultSamplingResolution() =
  ## Verify Qwen4 mode-aware sampling resolution across omitted fields, null fields, and explicit overrides.
  # 1. Omitted sampling fields -> thinking defaults on qwen4exp.
  let bareChat = parseChatCompletionRequest($(%*{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "hi"}],
  }))
  doAssert not bareChat.samplingOverrides.hasTemperature
  let sThink = resolveRequestSampling(bareChat.sampling, bareChat.samplingOverrides, "qwen4exp", bareChat.chatOpts)
  doAssert abs(sThink.temperature - 1.0'f32) < 1e-6'f32
  doAssert abs(sThink.topP - 0.95'f32) < 1e-6'f32
  doAssert sThink.topK == 20
  doAssert abs(sThink.presencePenalty - 1.0'f32) < 1e-6'f32
  doAssert abs(sThink.repeatPenalty - 1.0'f32) < 1e-6'f32

  # 2. Non-thinking via reasoning_effort="off" or enable_thinking=false -> non-thinking defaults.
  for offBody in [
    $(%*{"model": "qwen4", "reasoning_effort": "off", "messages": [{"role": "user", "content": "hi"}]}),
    $(%*{"model": "qwen4", "reasoning_effort": "none", "messages": [{"role": "user", "content": "hi"}]}),
    $(%*{"model": "qwen4", "enable_thinking": false, "messages": [{"role": "user", "content": "hi"}]}),
    $(%*{"model": "qwen4", "chat_template_kwargs": {"enable_thinking": false}, "temperature": newJNull(), "messages": [{"role": "user", "content": "hi"}]}),
  ]:
    let p = parseChatCompletionRequest(offBody)
    let s = resolveRequestSampling(p.sampling, p.samplingOverrides, "qwen4exp", p.chatOpts)
    doAssert abs(s.temperature - 0.7'f32) < 1e-6'f32
    doAssert abs(s.topP - 0.80'f32) < 1e-6'f32
    doAssert s.topK == 20
    doAssert abs(s.minP - 0.0'f32) < 1e-6'f32
    doAssert abs(s.presencePenalty - 1.5'f32) < 1e-6'f32
    doAssert abs(s.repeatPenalty - 1.0'f32) < 1e-6'f32

  # 3. Explicit client overrides + repetition_penalty alias + Responses API path.
  let overrideResp = parseResponseRequest($(%*{
    "model": "qwen4",
    "input": "hello",
    "reasoning": {"effort": "off"},
    "temperature": 0.2,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.15,
    "seed": 42,
  }))
  let sOv = resolveRequestSampling(overrideResp.sampling, overrideResp.samplingOverrides, "qwen4exp", overrideResp.chatOpts)
  doAssert abs(sOv.temperature - 0.2'f32) < 1e-6'f32
  doAssert abs(sOv.topP - 0.80'f32) < 1e-6'f32
  doAssert sOv.topK == 20
  doAssert abs(sOv.presencePenalty - 0.0'f32) < 1e-6'f32
  doAssert abs(sOv.repeatPenalty - 1.15'f32) < 1e-6'f32
  doAssert sOv.seed == some(42'i64)

  # 4. Explicit temperature=0 keeps per-field presence_penalty default; explicit presence_penalty=0 gives pure greedy.
  let zeroTemp = parseChatCompletionRequest($(%*{
    "model": "qwen4",
    "temperature": 0,
    "messages": [{"role": "user", "content": "hi"}],
  }))
  let sZero = resolveRequestSampling(zeroTemp.sampling, zeroTemp.samplingOverrides, "qwen4exp", zeroTemp.chatOpts)
  doAssert abs(sZero.temperature - 0.0'f32) < 1e-6'f32
  doAssert abs(sZero.presencePenalty - 1.0'f32) < 1e-6'f32
  doAssert not isGreedy(sZero)
  let zeroLog = formatSamplingLog(sZero, zeroTemp.samplingOverrides, "qwen4exp", thinkingEnabled = true)
  doAssert "temp=0.00(cli)" in zeroLog and "pres_pen=1.00(def)" in zeroLog

  let pureGreedy = parseChatCompletionRequest($(%*{
    "model": "qwen4",
    "temperature": 0,
    "presence_penalty": 0,
    "messages": [{"role": "user", "content": "hi"}],
  }))
  let sGreedy = resolveRequestSampling(pureGreedy.sampling, pureGreedy.samplingOverrides, "qwen4exp", pureGreedy.chatOpts)
  doAssert isGreedy(sGreedy)

when isMainModule:
  testMultiTurnTemplates()
  testRequestParsingAndRoundTrip()
  testResponseStoreAndSse()
  testReasoningAndToolParsing()
  testStreamOutputParser()
  testChatRequestAndResponseFormats()
  testResponseFormatAndNoToolCalls()
  testQwen4DefaultSamplingResolution()
