## End-to-end Qwen4 parity test verifying thinking, tool calling, sampling, and SSE streaming.
## Run against a live server: nim r tests/e2e_qwen4_parity.nim --url http://127.0.0.1:18935/v1

import
  std/[json, options, os, osproc, strformat, strutils, times],
  curly, openai_leap, webby/httpheaders

proc extractNimCodeBlock(text: string): string =
  ## Extract the first fenced Nim code block (or fallback to raw text if unfenced).
  for marker in ["```nim\n", "```nim\r\n", "```\n", "```\r\n"]:
    let sIdx = text.find(marker)
    if sIdx >= 0:
      let bodyStart = sIdx + marker.len
      let eIdx = text.find("```", bodyStart)
      if eIdx > bodyStart:
        return text[bodyStart ..< eIdx]
  text

proc postJson(pool: Curly, url: string, body: JsonNode, timeoutSec = 180): JsonNode =
  ## Send a JSON POST request and assert HTTP 200 before parsing the response body.
  var headers: HttpHeaders
  headers["Content-Type"] = "application/json"
  let resp = pool.post(url, headers, $body, timeout = timeoutSec)
  doAssert resp.code == 200, &"POST {url} failed ({resp.code}): {resp.body}"
  parseJson(resp.body)

proc runParityChecks(baseUrl: string) =
  ## Verify Qwen4 reasoning effort, Nim LRU compilation, Chat/Responses tool calling, sampling, and SSE.
  let pool = newCurly()
  defer: pool.close()
  let api = newOpenAiApi(baseUrl = baseUrl, apiKey = "local", curlTimeout = 180)
  defer: api.close()

  let models = api.listModels()
  doAssert models.len > 0
  let modelId = models[0].id
  echo &"[INFO] Testing model={modelId} at {baseUrl}"

  # 1. reasoning_effort = "none" vs "high" on /v1/chat/completions.
  let noThinkResp = postJson(pool, baseUrl & "/chat/completions", %*{
    "model": modelId,
    "reasoning_effort": "none",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "What is 6 * 7? Answer with just the number."}],
  })
  let noThinkMsg = noThinkResp["choices"][0]["message"]
  doAssert not noThinkMsg.hasKey("reasoning_content") or noThinkMsg["reasoning_content"].getStr().len == 0,
    "expected no reasoning_content when reasoning_effort=none"
  doAssert "42" in noThinkMsg["content"].getStr(),
    "expected 42 in non-thinking content: " & $noThinkMsg
  echo &"[OK] reasoning_effort=none -> content={noThinkMsg[\"content\"].getStr().strip()}"

  # 2. Think-enabled Nim coding check (reasoning_content split + valid compiled & executed Nim code).
  let codeResp = postJson(pool, baseUrl & "/chat/completions", %*{
    "model": modelId,
    "reasoning_effort": "high",
    "max_tokens": 2048,
    "messages": [{
      "role": "user",
      "content": "Write a compact Nim 2.2 iterative `proc fib*(n: int): int` and a `when isMainModule:` block asserting `fib(0) == 0`, `fib(1) == 1`, and `fib(10) == 55`.",
    }],
  })
  let codeMsg = codeResp["choices"][0]["message"]
  let codeReasoning = if codeMsg.hasKey("reasoning_content"): codeMsg["reasoning_content"].getStr() else: ""
  let codeContent = codeMsg["content"].getStr()
  doAssert codeReasoning.len > 20, "expected substantive reasoning_content on think coding task"
  doAssert "<think>" notin codeContent and "</think>" notin codeContent,
    "raw think tags leaked into content"
  let nimSrc = extractNimCodeBlock(codeContent)
  doAssert nimSrc.len > 60, &"expected non-empty Nim code, got ({nimSrc.len} chars): {codeContent}"
  let tmpNim = getTempDir() / &"hippo_code_check_{epochTime().int}.nim"
  writeFile(tmpNim, nimSrc)
  defer:
    if fileExists(tmpNim): removeFile(tmpNim)
    let tmpBin = tmpNim.changeFileExt("")
    if fileExists(tmpBin): removeFile(tmpBin)
  let (compileOut, compileCode) = execCmdEx(&"nim c -r --hints:off {quoteShell(tmpNim)}")
  doAssert compileCode == 0, &"generated Nim code failed to compile/run (rc={compileCode}):\n{compileOut}\n---\n{nimSrc}"
  echo &"[OK] think-enabled Nim code compiled & passed (reasoning={codeReasoning.len} chars, code={nimSrc.len} chars)"

  # 3. Chat Completions multi-turn tool calling (tools -> tool_calls -> tool role -> final answer).
  let toolsDef = %*[{
    "type": "function",
    "function": {
      "name": "get_node_temp",
      "description": "Get the current GPU temperature in Celsius for a named homelab node.",
      "parameters": {
        "type": "object",
        "properties": {
          "node": {"type": "string", "description": "Hostname such as azem or high-steel"},
        },
        "required": ["node"],
      },
    },
  }]
  let tcTurn1 = postJson(pool, baseUrl & "/chat/completions", %*{
    "model": modelId,
    "reasoning_effort": "none",
    "max_tokens": 256,
    "tools": toolsDef,
    "messages": [
      {"role": "system", "content": "Always call the provided tool to answer hardware status questions."},
      {"role": "user", "content": "What is the GPU temperature on azem right now?"},
    ],
  })
  let tcChoice1 = tcTurn1["choices"][0]
  doAssert tcChoice1["finish_reason"].getStr() == "tool_calls",
    "expected finish_reason=tool_calls, got: " & $tcChoice1
  doAssert tcChoice1["message"].hasKey("tool_calls") and tcChoice1["message"]["tool_calls"].len >= 1
  let callObj = tcChoice1["message"]["tool_calls"][0]
  let callId = callObj["id"].getStr()
  let fnName = callObj["function"]["name"].getStr()
  let fnArgs = parseJson(callObj["function"]["arguments"].getStr())
  doAssert fnName == "get_node_temp", "unexpected tool name: " & fnName
  doAssert fnArgs["node"].getStr().toLowerAscii() == "azem", "unexpected node arg: " & $fnArgs
  echo &"[OK] Chat Completions tool_call parsed: id={callId} {fnName}({$fnArgs})"

  let tcTurn2 = postJson(pool, baseUrl & "/chat/completions", %*{
    "model": modelId,
    "reasoning_effort": "none",
    "max_tokens": 256,
    "tools": toolsDef,
    "messages": [
      {"role": "system", "content": "Always call the provided tool to answer hardware status questions."},
      {"role": "user", "content": "What is the GPU temperature on azem right now?"},
      {
        "role": "assistant",
        "content": "",
        "tool_calls": [callObj],
      },
      {
        "role": "tool",
        "tool_call_id": callId,
        "content": """{"node":"azem","gpu_temp_c":61}""",
      },
    ],
  })
  let finalAnswer = tcTurn2["choices"][0]["message"]["content"].getStr()
  doAssert "61" in finalAnswer, "expected tool result 61 in final answer: " & finalAnswer
  echo &"[OK] Chat Completions tool follow-up answered: {finalAnswer.strip()}"

  # 4. Responses API automatic multi-turn tool calling via openai_leap.createResponseWithTools.
  var respTools = newResponseToolsTable()
  var toolInvoked = 0
  let lookupFn = ToolFunction(
    name: "get_rack_power",
    description: option("Return current rack power draw in watts."),
    parameters: option(%*{
      "type": "object",
      "properties": {"rack": {"type": "string"}},
      "required": ["rack"],
    }),
  )
  respTools.register("get_rack_power", lookupFn, proc(args: JsonNode): string =
    inc toolInvoked
    let rack = if args.hasKey("rack"): args["rack"].getStr() else: "unknown"
    $(%*{"rack": rack, "watts": 318})
  )
  var rReq = CreateResponseReq(
    model: modelId,
    instructions: option("Use the get_rack_power tool to check rack power before answering."),
    max_output_tokens: option(256),
    reasoning: option(%*{"effort": "none"}),
    input: option(@[ResponseInput(
      `type`: "message",
      role: option("user"),
      content: option(@[ResponseInputContent(
        `type`: "input_text",
        text: option("How many watts is rack-a drawing right now?"),
      )]),
    )]),
  )
  let rFinal = api.createResponseWithTools(rReq, respTools, usePreviousResponseId = true)
  doAssert toolInvoked >= 1, "expected openai_leap to execute get_rack_power tool"
  doAssert rFinal.output_text.isSome and "318" in rFinal.output_text.get,
    "expected 318W in final Responses API answer: " & rFinal.output_text.get("")
  echo &"[OK] Responses API createResponseWithTools (invoked={toolInvoked}x): {rFinal.output_text.get.strip()}"

  # 5. Live SSE streaming with reasoning_effort=high, stream_options.include_usage, and seeded sampling.
  var streamHeaders: HttpHeaders
  streamHeaders["Content-Type"] = "application/json"
  let streamBody = $(%*{
    "model": modelId,
    "reasoning_effort": "low",
    "temperature": 0.2,
    "top_p": 0.9,
    "presence_penalty": 0.1,
    "seed": 42,
    "max_tokens": 512,
    "stream": true,
    "stream_options": {"include_usage": true},
    "messages": [{"role": "user", "content": "What is 17 * 19? Give a brief answer."}],
  })
  let sResp = pool.post(baseUrl & "/chat/completions", streamHeaders, streamBody, timeout = 180)
  doAssert sResp.code == 200, "stream POST failed: " & $sResp.code
  var sawReasonChunks = 0
  var sawContentChunks = 0
  var sawUsageChunk = false
  var sawDone = false
  var streamedReasoning = ""
  var streamedContent = ""
  for line in sResp.body.splitLines():
    if not line.startsWith("data: "):
      continue
    let payload = line[6 .. ^1].strip()
    if payload == "[DONE]":
      sawDone = true
      continue
    let j = parseJson(payload)
    if j.hasKey("usage") and j["usage"].kind == JObject:
      doAssert j["usage"]["prompt_tokens"].getInt() > 0
      doAssert j["usage"]["completion_tokens"].getInt() > 0
      sawUsageChunk = true
    if j.hasKey("choices") and j["choices"].len > 0:
      let delta = j["choices"][0]["delta"]
      if delta.hasKey("reasoning_content") and delta["reasoning_content"].kind == JString:
        let r = delta["reasoning_content"].getStr()
        if r.len > 0:
          inc sawReasonChunks
          streamedReasoning.add(r)
      if delta.hasKey("content") and delta["content"].kind == JString:
        let c = delta["content"].getStr()
        if c.len > 0:
          inc sawContentChunks
          streamedContent.add(c)
  doAssert sawReasonChunks > 0, "expected reasoning_content stream deltas"
  doAssert sawContentChunks > 0, "expected content stream deltas"
  doAssert sawUsageChunk, "expected trailing usage chunk with stream_options.include_usage"
  doAssert sawDone, "expected [DONE] sentinel"
  doAssert "323" in streamedContent, "expected 323 in streamed answer: " & streamedContent
  echo &"[OK] Streaming SSE + sampling + usage: reasonChunks={sawReasonChunks} contentChunks={sawContentChunks} ans={streamedContent.strip()}"

  # 6. Deterministic seeded stochastic sampling check (temperature=0.4, seed=777).
  let sampleReq = %*{
    "model": modelId,
    "reasoning_effort": "none",
    "temperature": 0.4,
    "top_p": 0.9,
    "top_k": 40,
    "min_p": 0.05,
    "presence_penalty": 0.2,
    "seed": 777,
    "max_tokens": 48,
    "messages": [{"role": "user", "content": "Name three moons of Jupiter in one short sentence."}],
  }
  let s1 = postJson(pool, baseUrl & "/chat/completions", sampleReq)["choices"][0]["message"]["content"].getStr()
  let s2 = postJson(pool, baseUrl & "/chat/completions", sampleReq)["choices"][0]["message"]["content"].getStr()
  doAssert s1.len > 0 and s1 == s2, &"seeded sampling diverged:\n1: {s1}\n2: {s2}"
  echo &"[OK] Seeded stochastic sampling deterministic (seed=777): {s1.strip()}"

proc main() =
  ## Parse --url and run the live Qwen4 parity E2E suite.
  var url = "http://127.0.0.1:18935/v1"
  var i = 1
  while i <= paramCount():
    if paramStr(i) == "--url" and i + 1 <= paramCount():
      inc i
      url = paramStr(i)
    inc i
  runParityChecks(url)

when isMainModule:
  main()
