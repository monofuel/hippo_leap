## End-to-end test for continuous-batching HTTP serving (`hippo_leap serve --parallel 4`).
## Verifies concurrent Chat Completions (streaming & non-streaming, greedy & stochastic),
## concurrent Responses API SSE, bit-exact parity vs single-request output, and queue admission > N slots.

import
  std/[json, os, osproc, strformat, strutils, times],
  curly,
  webby/httpheaders

const
  ModelPath = "/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"
  BinaryPath = "./hippo_leap"
  TestPort = 18944
  BaseUrl = "http://127.0.0.1:" & $TestPort

proc waitForHealth(pool: Curly, maxWaitSec: int): bool =
  ## Poll /health until the server responds with HTTP 200 or deadline expires.
  let deadline = epochTime() + maxWaitSec.float64
  while epochTime() < deadline:
    try:
      let resp = pool.get(BaseUrl & "/health", timeout = 5)
      if resp.code == 200:
        return true
    except CatchableError:
      discard
    sleep(300)
  false

proc jsonHeaders(): HttpHeaders =
  ## Construct JSON Content-Type headers.
  result["Content-Type"] = "application/json"

proc chatBody(prompt: string, maxTok: int, stream: bool, temp = 0.0,
              seed = -1, includeUsage = false): string =
  ## Build an OpenAI /v1/chat/completions JSON request body.
  var obj = %*{
    "model": "qwen3.5-4b",
    "messages": [
      {"role": "system", "content": "Be concise. No thinking."},
      {"role": "user", "content": prompt},
    ],
    "max_tokens": maxTok,
    "temperature": temp,
    "stream": stream,
    "chat_template_kwargs": {"enable_thinking": false},
  }
  if seed >= 0:
    obj["seed"] = %seed
  if stream and includeUsage:
    obj["stream_options"] = %*{"include_usage": true}
  $obj

proc responsesBody(prompt: string, maxTok: int, stream: bool): string =
  ## Build an OpenAI /v1/responses JSON request body.
  $(%*{
    "model": "qwen3.5-4b",
    "instructions": "Be concise.",
    "input": prompt,
    "max_output_tokens": maxTok,
    "temperature": 0.0,
    "stream": stream,
    "reasoning": {"effort": "none"},
  })

proc extractSseChatText(body: string): tuple[text: string, chunks: int, sawDone: bool, sawUsage: bool] =
  ## Parse an SSE /v1/chat/completions response stream into concatenated content text.
  for rawLine in body.splitLines():
    let line = rawLine.strip()
    if not line.startsWith("data: "):
      continue
    let payload = line[6 .. ^1].strip()
    if payload == "[DONE]":
      result.sawDone = true
      continue
    let j = parseJson(payload)
    if j.hasKey("usage") and j["usage"].kind == JObject:
      result.sawUsage = true
    if j.hasKey("choices") and j["choices"].len > 0:
      let delta = j["choices"][0]["delta"]
      if delta.hasKey("content") and delta["content"].kind == JString:
        let s = delta["content"].getStr()
        if s.len > 0:
          result.text.add(s)
          inc result.chunks

proc main() =
  ## Launch hippo_leap serve --parallel 4 and validate concurrent batched HTTP serving.
  if not fileExists(BinaryPath):
    echo "[SKIP] ./hippo_leap binary not found"
    quit(0)
  if not fileExists(ModelPath):
    echo "[SKIP] Model not found: " & ModelPath
    quit(0)

  let serverProc = startProcess(
    BinaryPath,
    args = @[
      "serve",
      "--model", ModelPath,
      "--port", $TestPort,
      "--address", "127.0.0.1",
      "--parallel", "4",
      "--context", "1024",
    ],
    options = {poStdErrToStdOut},
  )
  defer:
    if serverProc.running():
      serverProc.terminate()
      discard serverProc.waitForExit(timeout = 5000)
    serverProc.close()

  let curl = newCurly()
  defer: curl.close()

  doAssert waitForHealth(curl, 60), "Server failed to become healthy within 60s"
  echo "[OK] Server healthy with --parallel 4"

  # 1. Single-request baseline (greedy, non-streaming).
  let p0 = "List three primary colors separated by commas."
  let tBase0 = epochTime()
  let baseResp = curl.post(BaseUrl & "/v1/chat/completions", jsonHeaders(),
                           chatBody(p0, 48, stream = false, temp = 0.0), timeout = 120)
  let baseSec = epochTime() - tBase0
  doAssert baseResp.code == 200, "baseline HTTP " & $baseResp.code & ": " & baseResp.body
  let baseJson = parseJson(baseResp.body)
  let baseContent = baseJson["choices"][0]["message"]["content"].getStr()
  let baseCompTok = baseJson["usage"]["completion_tokens"].getInt()
  doAssert baseContent.len > 0, "baseline output empty"
  echo &"[OK] Single baseline: {baseCompTok} tok in {baseSec:.2f}s ({float64(baseCompTok)/baseSec:.1f} tok/s) -> {baseContent.strip()}"

  # 2. Four simultaneous mixed requests:
  #    [0] chat non-streaming greedy (must match baseline bit-exact!)
  #    [1] chat streaming greedy + include_usage
  #    [2] chat streaming stochastic (temp=0.4, seed=42)
  #    [3] responses streaming greedy
  var batch: RequestBatch
  batch.addRequest("POST", BaseUrl & "/v1/chat/completions", jsonHeaders(),
                   chatBody(p0, 48, stream = false, temp = 0.0), tag = "chat_sync_greedy")
  batch.addRequest("POST", BaseUrl & "/v1/chat/completions", jsonHeaders(),
                   chatBody("Count from 1 to 10 separated by spaces.", 48, stream = true,
                            temp = 0.0, includeUsage = true), tag = "chat_sse_greedy")
  batch.addRequest("POST", BaseUrl & "/v1/chat/completions", jsonHeaders(),
                   chatBody("Write a short haiku about moonlight over water.", 48, stream = true,
                            temp = 0.4, seed = 42), tag = "chat_sse_stochastic")
  batch.addRequest("POST", BaseUrl & "/v1/responses", jsonHeaders(),
                   responsesBody("Name the four seasons in order.", 48, stream = true),
                   tag = "responses_sse_greedy")

  let tBatch0 = epochTime()
  let resps = curl.makeRequests(batch, timeout = 180)
  let batchSec = epochTime() - tBatch0
  doAssert resps.len == 4
  for i, item in resps:
    doAssert item.error.len == 0, &"req {i} transport error: {item.error}"
    doAssert item.response.code == 200, &"req {i} HTTP {item.response.code}: {item.response.body}"

  # Verify req 0 bit-exact parity with single-request baseline.
  let j0 = parseJson(resps[0].response.body)
  let c0 = j0["choices"][0]["message"]["content"].getStr()
  doAssert c0 == baseContent, &"Slot 0 parity mismatch!\n  base: {baseContent}\n  batch: {c0}"
  echo "[OK] Wave 1 req 0 (chat sync greedy): bit-exact parity with baseline!"

  # Verify req 1 streaming SSE greedy + usage.
  let sse1 = extractSseChatText(resps[1].response.body)
  doAssert sse1.sawDone, "req 1 missing [DONE]"
  doAssert sse1.sawUsage, "req 1 missing usage chunk"
  doAssert sse1.chunks > 0 and sse1.text.len > 0, "req 1 empty SSE content"
  echo &"[OK] Wave 1 req 1 (chat SSE greedy): {sse1.chunks} chunks -> {sse1.text.strip()}"

  # Verify req 2 streaming SSE stochastic (mixed greedy + sampled batch step!).
  let sse2 = extractSseChatText(resps[2].response.body)
  doAssert sse2.sawDone, "req 2 missing [DONE]"
  doAssert sse2.chunks > 0 and sse2.text.len > 0, "req 2 empty SSE content"
  let haiku = sse2.text.strip().replace("\n", " / ")
  echo &"[OK] Wave 1 req 2 (chat SSE temp=0.4): {sse2.chunks} chunks -> {haiku}"

  # Verify req 3 Responses API streaming SSE.
  let body3 = resps[3].response.body
  doAssert "event: response.created" in body3, "req 3 missing response.created"
  doAssert "event: response.completed" in body3, "req 3 missing response.completed"
  echo &"[OK] Wave 1 req 3 (responses SSE): valid SSE lifecycle ({body3.len} bytes)"
  echo &"[OK] Wave 1 (4 concurrent mixed reqs) finished in {batchSec:.2f}s"

  # 3. Wave 2: 6 concurrent requests on 4 slots (verifies queue waiting + dynamic re-admission).
  var batch2: RequestBatch
  let prompts2 = [
    "What is 2 + 2?",
    "What is the capital of Japan?",
    "Name one planet in the solar system.",
    "What color is grass?",
    "How many days are in a week?",
    "Name a common programming language.",
  ]
  for idx, pr in prompts2:
    batch2.addRequest("POST", BaseUrl & "/v1/chat/completions", jsonHeaders(),
                      chatBody(pr, 32, stream = false, temp = 0.0), tag = &"w2_{idx}")
  let tW2 = epochTime()
  let resps2 = curl.makeRequests(batch2, timeout = 180)
  let w2Sec = epochTime() - tW2
  var totalTok2 = 0
  for i, item in resps2:
    doAssert item.error.len == 0, &"wave2 req {i} error: {item.error}"
    doAssert item.response.code == 200, &"wave2 req {i} HTTP {item.response.code}: {item.response.body}"
    let j = parseJson(item.response.body)
    let txt = j["choices"][0]["message"]["content"].getStr()
    doAssert txt.len > 0, &"wave2 req {i} empty content"
    totalTok2 += j["usage"]["completion_tokens"].getInt()
  echo &"[OK] Wave 2 (6 concurrent reqs on 4 slots): {totalTok2} total tok in {w2Sec:.2f}s ({float64(totalTok2)/w2Sec:.1f} agg tok/s)"

when isMainModule:
  main()
