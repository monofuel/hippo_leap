## Regression test verifying streaming client disconnect immediately aborts generation and releases the active slot.

import
  std/[atomics, locks, nativesockets, net, os, strutils, times],
  mummy

const
  TestPort = 18094

var
  slotLock: Lock
  abortedSteps: Atomic[int]
  abortedMs: Atomic[int]
  droppedLogCount: Atomic[int]

proc testLogger(level: LogLevel, args: varargs[string]) {.gcsafe.} =
  ## Count any Mummy dropped-response logs to verify disconnect aborts cleanly without log spam.
  discard level
  for a in args:
    if "Dropped response to disconnected client" in a:
      discard droppedLogCount.fetchAdd(1, moRelaxed)

proc streamHandler(request: Request) {.gcsafe.} =
  ## Simulate a 1-slot streaming generation handler that aborts immediately when client disconnects.
  var headers: mummy.HttpHeaders
  headers["Content-Type"] = "text/event-stream; charset=utf-8"
  headers["Cache-Control"] = "no-cache"

  case request.uri
  of "/v1/chat/completions":
    {.cast(gcsafe).}:
      acquire(slotLock)
      defer: release(slotLock)
      request.startStream(200, headers)
      var clientDisconnected = not request.isConnected()
      let reqRef = request
      let isCancelled = proc(): bool {.gcsafe.} =
        clientDisconnected or not reqRef.isConnected()
      let t0 = epochTime()
      var steps = 0
      let maxSteps = if "long" in request.body: 200 else: 3
      for i in 0 ..< maxSteps:
        if isCancelled():
          break
        if not request.sendChunk("data: {\"step\":" & $i & "}\n\n"):
          clientDisconnected = true
          break
        inc steps
        sleep(15)
      if not isCancelled():
        discard request.sendChunk("data: [DONE]\n\n")
      if "long" in request.body:
        abortedSteps.store(steps, moRelease)
        abortedMs.store(int((epochTime() - t0) * 1000.0), moRelease)
      request.finishStream()
  else:
    request.respond(404)

proc recvSome(sock: Socket, buf: var string): int =
  ## Perform one non-accumulating TCP recv.
  int(nativesockets.recv(sock.getFd(), addr buf[0], buf.len.cint, 0))

proc readUntil(sock: Socket, marker: string): string =
  ## Read from TCP socket until marker is observed.
  var buf = newString(1024)
  while marker notin result:
    let n = recvSome(sock, buf)
    doAssert n > 0, "unexpected EOF waiting for " & marker
    result.add(buf[0 ..< n])

var server: Server
var clientThread: Thread[void]

proc clientProc() =
  ## Disconnect a long streaming request after chunk 0, then verify a follow-up request acquires the slot immediately.
  server.waitUntilReady()

  # 1. Start a long (200-step = 3s) streaming request and close TCP socket right after first chunk.
  let sock1 = newSocket()
  sock1.connect("127.0.0.1", Port(TestPort))
  let body1 = """{"mode":"long"}"""
  sock1.send("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " &
             $body1.len & "\r\nConnection: close\r\n\r\n" & body1)
  discard readUntil(sock1, """data: {"step":0}""")
  let tClose = epochTime()
  sock1.close()

  # 2. Immediately send a second request; with abort-on-disconnect it acquires the single slot in <200ms.
  let sock2 = newSocket()
  defer: sock2.close()
  sock2.connect("127.0.0.1", Port(TestPort))
  let body2 = """{"mode":"short"}"""
  sock2.send("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " &
             $body2.len & "\r\nConnection: close\r\n\r\n" & body2)
  let resp2 = readUntil(sock2, "data: [DONE]\n\n")
  let slotWaitMs = (epochTime() - tClose) * 1000.0

  doAssert """data: {"step":2}""" in resp2
  let steps = abortedSteps.load(moAcquire)
  let abortMs = abortedMs.load(moAcquire)
  let dropped = droppedLogCount.load(moAcquire)
  doAssert steps >= 1 and steps < 15, "cancelled stream ran too many steps: " & $steps
  doAssert abortMs >= 0 and abortMs < 400, "cancelled stream took too long to abort: " & $abortMs & "ms"
  doAssert slotWaitMs < 500.0, "follow-up request waited too long for slot release: " & $slotWaitMs & "ms"
  doAssert dropped == 0, "expected zero dropped-response logs, got " & $dropped
  echo "[OK] streaming client disconnect aborted in ", abortMs, "ms (", steps, " steps), follow-up finished in ", int(slotWaitMs), "ms, droppedLogs=", dropped
  server.close()

when isMainModule:
  initLock(slotLock)
  abortedSteps.store(-1, moRelease)
  abortedMs.store(-1, moRelease)
  droppedLogCount.store(0, moRelease)
  server = newServer(streamHandler, logHandler = testLogger, workerThreads = 4)
  createThread(clientThread, clientProc)
  server.serve(Port(TestPort), "127.0.0.1")
  joinThread(clientThread)
  deinitLock(slotLock)
