## Unit tests for OpenAI Responses API protocol helpers and openai_leap round-trip compatibility.

import
  std/[json, options, strutils, tables],
  jsony,
  openai_leap/common as oai_common,
  hippo_leap/[responses_api, tokenizer]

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

when isMainModule:
  testMultiTurnTemplates()
  testRequestParsingAndRoundTrip()
  testResponseStoreAndSse()
