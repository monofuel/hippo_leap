## Regression test for served-model stamping, LoRA alias routing, /health, and /v1/models handlers.

import
  std/[json, os, strutils],
  curly, mummy, mummy/routers,
  hippo_leap/[config, handlers]

const
  TestPort = 18096

var
  testServer: Server

proc clientThread() {.thread.} =
  ## Exercise /health and /v1/models against the running loopback server and then close it cleanly.
  {.cast(gcsafe).}:
    sleep(150)
    let curl = newCurly()
    defer:
      curl.close()
      testServer.close()

    # 1. With --served-model-name set.
    let h1 = parseJson(curl.get("http://127.0.0.1:" & $TestPort & "/health").body)
    doAssert h1["model"].getStr() == inferBaseModelId
    doAssert h1["served_model"].getStr() == "racha-qwen4-35b-a3b-v12"

    let m1 = parseJson(curl.get("http://127.0.0.1:" & $TestPort & "/v1/models").body)
    doAssert m1["data"].len == 3
    doAssert m1["data"][0]["id"].getStr() == "racha-qwen4-35b-a3b-v12"
    doAssert m1["data"][0]["owned_by"].getStr() == "hippo_leap"
    doAssert m1["data"][1]["id"].getStr() == inferBaseModelId
    doAssert m1["data"][1]["owned_by"].getStr() == "hippo_leap:base"
    doAssert m1["data"][2]["id"].getStr() == "lora-r20-085"
    doAssert m1["data"][2]["owned_by"].getStr() == "hippo_leap:lora"

    # 2. Without --served-model-name -> falls back to base model filename when no LoRA is active.
    inferServedModelName = ""
    let h2 = parseJson(curl.get("http://127.0.0.1:" & $TestPort & "/health").body)
    doAssert h2["served_model"].getStr() == inferBaseModelId

    let m2 = parseJson(curl.get("http://127.0.0.1:" & $TestPort & "/v1/models").body)
    doAssert m2["data"].len == 2
    doAssert m2["data"][0]["id"].getStr() == inferBaseModelId
    doAssert m2["data"][0]["owned_by"].getStr() == "hippo_leap"
    doAssert m2["data"][1]["id"].getStr() == "lora-r20-085"

    echo "[OK] simple_served_model passed"

proc main() =
  ## Verify LoRA alias routing preservation and /health + /v1/models served_model reporting.
  initServerState()
  setServerState(ssReady)
  inferCtx = nil
  inferScheduler = nil
  inferBaseModelId = "racha-qwen4-35b-a3b-v12-base-Q4_K_XL.gguf"
  inferServedModelName = "racha-qwen4-35b-a3b-v12"
  inferStartupLoraActive = false
  inferStartupLoraName = ""
  inferStartupLoraPath = ""
  registerLora("lora-r20-085", "/models/lora-r20-085", 0.85'f32)

  # Unversioned / stale aliases must NOT trigger clearToBase.
  for alias in ["racha-local", "racha-qwen4-35b-a3b-v11-Q4_K_XL.gguf", "racha-qwen4-35b-a3b-v12", ""]:
    let r = lookupRegisteredLora(alias)
    doAssert not r.found and not r.clearToBase

  # Explicit base requests trigger clearToBase.
  for baseReq in ["base", "none", inferBaseModelId, "qwen4:base"]:
    let r = lookupRegisteredLora(baseReq)
    doAssert not r.found and r.clearToBase

  # Explicit LoRA selectors (bare, colon, or <base>+<lora>) select the registered adapter.
  for loraReq in ["lora-r20-085", "qwen4:lora-r20-085", inferBaseModelId & "+lora-r20-085"]:
    let r = lookupRegisteredLora(loraReq)
    doAssert r.found and not r.clearToBase and r.entry.name == "lora-r20-085"

  doAssert currentServedModelId() == "racha-qwen4-35b-a3b-v12"
  doAssert resolveRequestServedModel("racha-local") == "racha-qwen4-35b-a3b-v12"

  var router: Router
  router.get("/health", healthHandler)
  router.get("/v1/models", listModelsHandler)
  testServer = newServer(router, workerThreads = 2, tcpNoDelay = true)
  var thr: Thread[void]
  createThread(thr, clientThread)
  testServer.serve(Port(TestPort), address = "127.0.0.1")
  joinThread(thr)

when isMainModule:
  main()
