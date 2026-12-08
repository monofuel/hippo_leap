## End-to-end client test for OpenAI Responses API and Runtime LoRA switching using openai_leap.
## Run against a running server: nim r tests/e2e_responses_lora.nim --url http://127.0.0.1:18935/v1 [--lora /path/to/adapter]

import
  std/[json, options, os, osproc, strformat, strutils, times],
  curly,
  openai_leap,
  webby/httpheaders

const
  DefaultModelPath = "/mnt/steel-chest/LLM/lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
  DefaultLoraPath = "/mnt/steel-chest/Monolab/Home/racha/src/racha_training/saves/v9-qwen4-35b-a3b-r2/final-adapter"
  BinaryPath = "./hippo_leap"
  SelfTestPort = 18936

proc waitForHealth(baseRoot: string, maxWaitSec: int): bool =
  ## Poll /health until the server responds 200 or maxWaitSec expires.
  let pool = newCurly()
  defer: pool.close()
  let deadline = epochTime() + float64(maxWaitSec)
  while epochTime() < deadline:
    try:
      let resp = pool.get(baseRoot & "/health")
      if resp.code == 200:
        return true
    except CatchableError:
      discard
    sleep(500)
  false

proc runE2e(baseUrl, loraPath: string) =
  ## Exercise Responses API (create, get, previous_response_id, stream, delete) and LoRA switching.
  let api = newOpenAiApi(baseUrl = baseUrl, apiKey = "local", curlTimeout = 180)
  defer: api.close()

  # 1. List models via openai_leap.
  let models = api.listModels()
  doAssert models.len > 0, "expected at least 1 model"
  let baseModelId = models[0].id
  echo &"[OK] /v1/models returned {models.len} model(s), base={baseModelId}"

  # 2. Non-streaming POST /v1/responses via openai_leap.
  let req1 = CreateResponseReq()
  req1.model = baseModelId
  req1.instructions = option("Reply in one short sentence without extra explanation.")
  req1.max_output_tokens = option(128)
  req1.reasoning = option(%*{"effort": "none"})
  req1.input = option(@[ResponseInput(
    `type`: "message",
    role: option("user"),
    content: option(@[ResponseInputContent(
      `type`: "input_text",
      text: option("Remember the code word: AZEM42. Say acknowledged.")
    )])
  )])
  let resp1 = api.createResponse(req1)
  doAssert resp1.`object` == "response"
  doAssert resp1.status == "completed"
  doAssert resp1.id.startsWith("resp_")
  doAssert resp1.output.len >= 1
  doAssert resp1.output_text.isSome and resp1.output_text.get.len > 0
  doAssert resp1.usage.isSome and resp1.usage.get.input_tokens > 0 and resp1.usage.get.output_tokens > 0
  echo &"[OK] POST /v1/responses id={resp1.id} tokens={resp1.usage.get.input_tokens}+{resp1.usage.get.output_tokens}: {resp1.output_text.get.strip()}"

  # 3. GET /v1/responses/@id via openai_leap.
  let fetched = api.getResponse(resp1.id)
  doAssert fetched.id == resp1.id
  doAssert fetched.output_text == resp1.output_text
  echo &"[OK] GET /v1/responses/{resp1.id} matched"

  # 4. Chained multi-turn via previous_response_id.
  let req2 = CreateResponseReq()
  req2.model = baseModelId
  req2.previous_response_id = option(resp1.id)
  req2.max_output_tokens = option(128)
  req2.reasoning = option(%*{"effort": "none"})
  req2.input = option(@[ResponseInput(
    `type`: "message",
    role: option("user"),
    content: option(@[ResponseInputContent(
      `type`: "input_text",
      text: option("What was the code word I just gave you?")
    )])
  )])
  let resp2 = api.createResponse(req2)
  doAssert resp2.status == "completed"
  doAssert resp2.previous_response_id == option(resp1.id)
  doAssert resp2.output_text.isSome and "AZEM42" in resp2.output_text.get,
    "expected AZEM42 in response: " & resp2.output_text.get("")
  echo &"[OK] previous_response_id recall: {resp2.output_text.get.strip()}"

  # 5. Live incremental SSE streaming on POST /v1/responses via openai_leap streamResponse.
  let reqStream = CreateResponseReq()
  reqStream.model = baseModelId
  reqStream.max_output_tokens = option(80)
  reqStream.reasoning = option(%*{"effort": "none"})
  reqStream.input = option(@[ResponseInput(
    `type`: "message",
    role: option("user"),
    content: option(@[ResponseInputContent(
      `type`: "input_text",
      text: option("Write a short 3-line poem about Nim programming.")
    )])
  )])
  let tStreamStart = epochTime()
  let stream = api.streamResponse(reqStream)
  var deltaCount = 0
  var streamedText = ""
  var sawCompleted = false
  var streamedRespId = ""
  var tFirstDelta = -1.0
  var tLastDelta = -1.0
  while true:
    let chunkOpt = stream.nextResponseChunk()
    if chunkOpt.isNone:
      break
    let chunk = chunkOpt.get
    if chunk.hasKey("type") and chunk["type"].kind == JString:
      case chunk["type"].str
      of "response.output_text.delta":
        let now = epochTime()
        if tFirstDelta < 0.0:
          tFirstDelta = now
        tLastDelta = now
        inc deltaCount
        streamedText.add(chunk["delta"].str)
      of "response.completed":
        sawCompleted = true
        streamedRespId = chunk["response"]["id"].str
      else:
        discard
  doAssert deltaCount > 3, "expected multiple streaming deltas, got " & $deltaCount
  doAssert sawCompleted, "expected response.completed event"
  doAssert streamedText.len > 0, "expected non-empty streamed text"
  let ttftMs = (tFirstDelta - tStreamStart) * 1000.0
  let streamSpanMs = (tLastDelta - tFirstDelta) * 1000.0
  doAssert streamSpanMs > 200.0,
    &"responses stream looked buffered instead of live: ttft={ttftMs:.1f}ms, span={streamSpanMs:.1f}ms"
  echo &"[OK] Live SSE /v1/responses: {deltaCount} deltas, ttft={ttftMs:.0f}ms, span={streamSpanMs:.0f}ms, id={streamedRespId}"

  # 5b. Live incremental SSE streaming on POST /v1/chat/completions via openai_leap streamChatCompletion.
  let chatReq = CreateChatCompletionReq(
    model: baseModelId,
    max_tokens: option(512),
    messages: @[Message(
      role: "user",
      content: option(@[MessageContentPart(`type`: "text", text: option("Count from 1 to 10 separated by commas."))])
    )]
  )
  let tChatStart = epochTime()
  let chatStream = api.streamChatCompletion(chatReq)
  var chatChunks = 0
  var chatText = ""
  var tChatFirst = -1.0
  var tChatLast = -1.0
  while true:
    let chunkOpt = chatStream.next()
    if chunkOpt.isNone:
      break
    let c = chunkOpt.get
    if c.choices.len > 0 and c.choices[0].delta.isSome:
      let piece = c.choices[0].delta.get.content
      if piece.len > 0:
        let now = epochTime()
        if tChatFirst < 0.0:
          tChatFirst = now
        tChatLast = now
        inc chatChunks
        chatText.add(piece)
  doAssert chatChunks > 2, "expected multiple chat streaming chunks, got " & $chatChunks
  doAssert chatText.len > 0, "expected non-empty chat streamed text"
  let chatTtftMs = (tChatFirst - tChatStart) * 1000.0
  let chatSpanMs = (tChatLast - tChatFirst) * 1000.0
  doAssert chatSpanMs > 150.0,
    &"chat stream looked buffered instead of live: ttft={chatTtftMs:.1f}ms, span={chatSpanMs:.1f}ms"
  echo &"[OK] Live SSE /v1/chat/completions: {chatChunks} chunks, ttft={chatTtftMs:.0f}ms, span={chatSpanMs:.0f}ms"

  # 6. DELETE /v1/responses/@id via openai_leap.
  let delResp = api.deleteResponse(resp1.id)
  doAssert delResp.deleted
  doAssert delResp.id == resp1.id
  var got404 = false
  try:
    discard api.getResponse(resp1.id)
  except OpenAiError:
    got404 = true
  doAssert got404, "expected 404 after deleteResponse"
  echo &"[OK] DELETE /v1/responses/{resp1.id} confirmed"

  # 7. Optional runtime LoRA load / generate / switch-to-base / unload test.
  if loraPath.len > 0:
    let pool = newCurly()
    defer: pool.close()
    var headers: HttpHeaders
    headers["Content-Type"] = "application/json"

    let loadBody = $(%*{"path": loraPath, "name": "test-lora", "scale": 1.0})
    let loadResp = pool.post(baseUrl & "/loras/load", headers, loadBody, timeout = 60)
    doAssert loadResp.code == 200, "POST /v1/loras/load failed: " & $loadResp.code & " " & loadResp.body
    let loadJson = parseJson(loadResp.body)
    doAssert loadJson["pairs"].getInt() > 0
    echo &"[OK] POST /v1/loras/load: name={loadJson[\"name\"].getStr()} pairs={loadJson[\"pairs\"].getInt()} in {loadJson[\"load_ms\"].getFloat():.1f}ms"

    let reqLora = CreateResponseReq()
    reqLora.model = "test-lora"
    reqLora.max_output_tokens = option(96)
    reqLora.reasoning = option(%*{"effort": "none"})
    reqLora.input = option(@[ResponseInput(
      `type`: "message",
      role: option("user"),
      content: option(@[ResponseInputContent(
        `type`: "input_text",
        text: option("Who are you?")
      )])
    )])
    let respLora = api.createResponse(reqLora)
    doAssert respLora.output_text.isSome and respLora.output_text.get.len > 0
    echo &"[OK] LoRA response (model=test-lora): {respLora.output_text.get.strip()}"

    let reqBase = CreateResponseReq()
    reqBase.model = "base"
    reqBase.max_output_tokens = option(96)
    reqBase.reasoning = option(%*{"effort": "none"})
    reqBase.input = reqLora.input
    let respBase = api.createResponse(reqBase)
    doAssert respBase.output_text.isSome and respBase.output_text.get.len > 0
    echo &"[OK] Base response (model=base): {respBase.output_text.get.strip()}"

    let unloadResp = pool.post(baseUrl & "/loras/unload", headers, "{}", timeout = 30)
    doAssert unloadResp.code == 200
    echo "[OK] POST /v1/loras/unload confirmed"

proc main() =
  ## Parse CLI flags and execute the live Responses API + LoRA E2E test.
  var baseUrl = getEnv("HIPPO_LEAP_TEST_URL", "")
  var loraPath = getEnv("HIPPO_LEAP_TEST_LORA", "")
  let args = commandLineParams()
  var i = 0
  while i < args.len:
    case args[i]
    of "--url":
      inc i
      baseUrl = args[i]
    of "--lora":
      inc i
      loraPath = args[i]
    else:
      discard
    inc i

  if baseUrl.len > 0:
    runE2e(baseUrl, loraPath)
    return

  if not fileExists(BinaryPath):
    echo "[SKIP] Binary not found: " & BinaryPath
    return
  let modelPath = getEnv("HIPPO_LEAP_MODEL", DefaultModelPath)
  if not fileExists(modelPath):
    echo "[SKIP] Model file not found: " & modelPath
    return
  if loraPath.len == 0 and dirExists(DefaultLoraPath):
    loraPath = DefaultLoraPath

  putEnv("HIPPO_LEAP_PORT", $SelfTestPort)
  putEnv("HIPPO_LEAP_ADDRESS", "127.0.0.1")
  putEnv("HIPPO_LEAP_MODEL", modelPath)
  putEnv("HIPPO_LEAP_MAX_CONTEXT", "1024")
  putEnv("HIPPO_LEAP_MTP", "3")
  let srv = startProcess(BinaryPath, args = @["serve"], env = nil, options = {poStdErrToStdOut})
  defer:
    srv.terminate()
    try: srv.kill() except CatchableError: discard
    srv.close()
    delEnv("HIPPO_LEAP_PORT")
    delEnv("HIPPO_LEAP_ADDRESS")
    delEnv("HIPPO_LEAP_MODEL")
    delEnv("HIPPO_LEAP_MAX_CONTEXT")
    delEnv("HIPPO_LEAP_MTP")

  let rootUrl = &"http://127.0.0.1:{SelfTestPort}"
  doAssert waitForHealth(rootUrl, 120), "Server did not become healthy"
  runE2e(rootUrl & "/v1", loraPath)

when isMainModule:
  main()
