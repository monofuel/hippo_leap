## Regression test verifying hippo_leap's Mummy HTTP server accepts >1.5 MiB POST bodies and >8 KiB headers without dropping connections.

import
  std/[atomics, nativesockets, net, strutils],
  mummy,
  ../src/hippo_leap/common

const
  TestPort = 18095
  LargeBodyPayloadBytes = 1_600_000
  LargeHeaderBytes = 12_288

var
  droppedBodyCount: Atomic[int]
  receivedBodyLen: Atomic[int]
  receivedHeaderLen: Atomic[int]
  srv: Server
  clientThread: Thread[void]

proc testLogger(level: LogLevel, args: varargs[string]) {.gcsafe.} =
  ## Track any Mummy dropped-connection logs for oversized bodies or headers.
  discard level
  for a in args:
    if "body too long" in a.toLowerAscii() or "headers too long" in a.toLowerAscii():
      discard droppedBodyCount.fetchAdd(1, moRelaxed)

proc largeRequestHandler(request: Request) {.gcsafe.} =
  ## Record received body and custom header lengths and reply 200 OK.
  receivedBodyLen.store(request.body.len, moRelease)
  receivedHeaderLen.store(request.headers["X-Large-Context"].len, moRelease)
  var headers: mummy.HttpHeaders
  headers["Content-Type"] = "application/json"
  request.respond(200, headers, "{\"ok\":true,\"bytes\":" & $request.body.len & "}")

proc sendAll(sock: Socket, data: string) =
  ## Write the complete request buffer over TCP, handling partial sends.
  var sent = 0
  while sent < data.len:
    let n = int(nativesockets.send(sock.getFd(), unsafeAddr data[sent], cint(data.len - sent), 0))
    doAssert n > 0, "TCP send failed after " & $sent & " bytes"
    sent += n

proc readAll(sock: Socket): string =
  ## Read the full HTTP response until EOF on Connection: close.
  var buf = newString(4096)
  while true:
    let n = int(nativesockets.recv(sock.getFd(), addr buf[0], buf.len.cint, 0))
    if n <= 0:
      break
    result.add(buf[0 ..< n])

proc clientProc() =
  ## Post a >1.5 MiB JSON body with >12 KiB custom header and verify 200 OK with zero drops.
  srv.waitUntilReady()
  let pad = repeat('a', LargeBodyPayloadBytes)
  let body = "{\"model\":\"racha-local\",\"messages\":[{\"role\":\"user\",\"content\":\"" & pad & "\"}]}"
  let bigHdr = repeat('x', LargeHeaderBytes)
  let req = "POST /v1/chat/completions HTTP/1.1\r\n" &
            "Host: localhost\r\n" &
            "Content-Type: application/json\r\n" &
            "X-Large-Context: " & bigHdr & "\r\n" &
            "Content-Length: " & $body.len & "\r\n" &
            "Connection: close\r\n\r\n" &
            body

  let sock = newSocket()
  defer: sock.close()
  sock.connect("127.0.0.1", Port(TestPort))
  sendAll(sock, req)
  let resp = readAll(sock)

  doAssert resp.startsWith("HTTP/1.1 200"), "expected 200 OK, got: " & resp[0 ..< min(resp.len, 160)]
  doAssert "\"bytes\":" & $body.len in resp, "missing echoed body length in response"
  doAssert receivedBodyLen.load(moAcquire) == body.len, "server saw truncated body"
  doAssert receivedHeaderLen.load(moAcquire) == LargeHeaderBytes, "server saw truncated header"
  doAssert droppedBodyCount.load(moAcquire) == 0, "unexpected dropped-connection log"
  echo "[OK] server accepted ", body.len, "-byte POST body and ", LargeHeaderBytes, "-byte header (default maxBodyLen=", DefaultMaxBodyLen div (1024 * 1024), " MiB)"
  srv.close()

when isMainModule:
  doAssert DefaultMaxBodyLen == 128 * 1024 * 1024
  doAssert DefaultMaxHeadersLen == 64 * 1024
  droppedBodyCount.store(0, moRelease)
  receivedBodyLen.store(-1, moRelease)
  receivedHeaderLen.store(-1, moRelease)
  srv = newServer(largeRequestHandler,
                  logHandler = testLogger,
                  workerThreads = 2,
                  maxHeadersLen = DefaultMaxHeadersLen,
                  maxBodyLen = DefaultMaxBodyLen,
                  tcpNoDelay = true)
  createThread(clientThread, clientProc)
  srv.serve(Port(TestPort), "127.0.0.1")
  joinThread(clientThread)
