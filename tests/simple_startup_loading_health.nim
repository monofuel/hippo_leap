## Regression test verifying immediate HTTP 503 /health & route gating during ssLoading, transition to 200 ready, and drain race safety.

import
  std/[json, nativesockets, net, strutils],
  mummy, mummy/routers,
  ../src/hippo_leap/[handlers, server]

const
  TestPort = 18097

var
  srv: Server
  clientThread: Thread[void]
  clientPassed: bool = false

proc httpRequest(meth, path: string, body = ""): tuple[code: int, body: string] =
  ## Issue one raw HTTP/1.1 request to the local test server and parse status code and body.
  let sock = newSocket()
  defer: sock.close()
  sock.connect("127.0.0.1", Port(TestPort))
  var req = meth & " " & path & " HTTP/1.1\r\n" &
            "Host: 127.0.0.1\r\n" &
            "Connection: close\r\n"
  if body.len > 0 or meth == "POST":
    req.add("Content-Type: application/json\r\n")
    req.add("Content-Length: " & $body.len & "\r\n")
  req.add("\r\n")
  req.add(body)
  sock.send(req)

  var raw = ""
  var buf = newString(4096)
  while true:
    let n = int(nativesockets.recv(sock.getFd(), addr buf[0], buf.len.cint, 0))
    if n <= 0:
      break
    raw.add(buf[0 ..< n])

  let sep = raw.find("\r\n\r\n")
  doAssert sep > 0, "malformed HTTP response: " & raw
  let statusLine = raw[0 ..< raw.find("\r\n")]
  let parts = statusLine.splitWhitespace()
  doAssert parts.len >= 2, "malformed status line: " & statusLine
  (parseInt(parts[1]), raw[sep + 4 .. ^1])

proc clientProc() {.thread.} =
  ## Verify 503 loading responses across health and inference routes, transition to 200 ready, and drain protection.
  {.cast(gcsafe).}:
    srv.waitUntilReady()
    doAssert isServerListening(srv)
    defer: srv.close()

    # 1. While ssLoading, all health endpoints return HTTP 503 with state=loading and loaded=false.
    for ep in ["/health", "/healthz", "/v1/health"]:
      let r = httpRequest("GET", ep)
      doAssert r.code == 503, "expected 503 on " & ep & " during loading, got " & $r.code
      let j = parseJson(r.body)
      doAssert j["status"].getStr() == "loading"
      doAssert j["state"].getStr() == "loading"
      doAssert j["loaded"].getBool() == false
      doAssert j["model"].getStr() == "Qwen4-35B-A3B-Test.gguf"
      doAssert j["served_model"].getStr() == "after-dark-test"
      doAssert j["parallel_slots"].getInt() == 4
      doAssert j["max_slots"].getInt() == 4

    # 2. While ssLoading, inference and LoRA mutation endpoints reject cleanly with HTTP 503.
    let chatResp = httpRequest("POST", "/v1/chat/completions", """{"messages":[{"role":"user","content":"hi"}]}""")
    doAssert chatResp.code == 503 and "loading" in chatResp.body
    let respApi = httpRequest("POST", "/v1/responses", """{"input":"hi"}""")
    doAssert respApi.code == 503 and "loading" in respApi.body
    let loraLoad = httpRequest("POST", "/v1/loras/load", """{"path":"/tmp/x"}""")
    doAssert loraLoad.code == 503 and "loading" in loraLoad.body
    let loraUnload = httpRequest("POST", "/v1/loras/unload", "{}")
    doAssert loraUnload.code == 503 and "loading" in loraUnload.body

    # 3. Read-only listing routes remain safe during loading (zero nil-ctx dereference).
    let modelsResp = httpRequest("GET", "/v1/models")
    doAssert modelsResp.code == 200 and "after-dark-test" in modelsResp.body
    let lorasResp = httpRequest("GET", "/v1/loras")
    doAssert lorasResp.code == 200

    # 4. Transition ssLoading -> ssReady flips /health to HTTP 200.
    doAssert markServerReady()
    let readyResp = httpRequest("GET", "/health")
    doAssert readyResp.code == 200
    let jReady = parseJson(readyResp.body)
    doAssert jReady["status"].getStr() == "ok"
    doAssert jReady["state"].getStr() == "ready"

    # 5. Drain transitions /health back to 503 draining and blocks markServerReady().
    let drainResp = httpRequest("POST", "/admin/drain", "{}")
    doAssert drainResp.code == 200
    let drainingHealth = httpRequest("GET", "/health")
    doAssert drainingHealth.code == 503
    let jDrain = parseJson(drainingHealth.body)
    doAssert jDrain["status"].getStr() == "draining"
    doAssert jDrain["state"].getStr() == "draining"
    doAssert not markServerReady()

    clientPassed = true

when isMainModule:
  initServerState()
  resetServerLifecycle(ssLoading)
  inferCtx = nil
  inferScheduler = nil
  inferBaseModelId = "Qwen4-35B-A3B-Test.gguf"
  inferServedModelName = "after-dark-test"
  inferConfiguredSlots = 4
  inferMaxContext = 262144
  inferKvQuant = "q8_0"

  var router = buildServerRouter()
  srv = createHttpServer(router.toHandler(), workerThreads = 2)
  createThread(clientThread, clientProc)
  srv.serve(Port(TestPort), address = "127.0.0.1")
  joinThread(clientThread)
  doAssert clientPassed, "HTTP loading lifecycle client checks did not complete"
  echo "[OK] simple_startup_loading_health passed"
