## Unit tests for runtime per-stage GPU profiler exclusive nesting and summary formatting.

import
  std/[os, strutils],
  ../src/hippo_leap/gpu/stage_profile

when defined(cpp):
  import hippo

proc testDisabledZeroOp() =
  ## Verify disabled stage profiler leaves stats untouched and suppresses step capture.
  setStageProfileEnabled(false)
  resetStageProfile()
  let started = stageProfBeginStep(pbDecode, 4)
  doAssert not started
  let stream: HippoStream = nil
  withStage(psMoeExp, stream):
    withStage(psMoeRouter, stream):
      discard
  stageProfEndStep(stream, started)
  let st = getStageProfileStats(pbDecode)
  doAssert st.steps == 0
  doAssert formatStageProfileSummary().len == 0

proc testNestedExclusiveAndOpaque() =
  ## Verify exclusive nested subtraction, opaque child suppression, and summary formatting.
  setStageProfileEnabled(true)
  resetStageProfile()
  let stream: HippoStream = when defined(cpp): hippoStreamCreate() else: nil
  when defined(cpp):
    defer: hippoStreamDestroy(stream)

  let s0 = stageProfBeginStep(pbDecode, 4)
  doAssert s0
  withStage(psDeltaNet, stream):
    sleep(4)
    withStage(psTrunkLora, stream):
      sleep(6)
  withStage(psMoeExp, stream):
    withStage(psMoeRouter, stream):
      sleep(3)
    withStage(psMoeLoraRouted, stream):
      sleep(4)
    withStageOpaque(psMoeLoraShared, stream):
      withStage(psTrunkLora, stream):
        sleep(5)
    sleep(4)
  withStageOpaque(psMtpDraft, stream):
    withStage(psMoeExp, stream):
      sleep(5)
  stageProfEndStep(stream, s0)

  let st = getStageProfileStats(pbDecode)
  doAssert st.steps == 1
  doAssert st.totalTokens == 4
  doAssert st.stageCalls[psDeltaNet] == 1
  doAssert st.stageCalls[psTrunkLora] == 1, "opaque moe_lora_shared must suppress inner trunk_lora"
  doAssert st.stageCalls[psMoeExp] == 1, "opaque mtp_draft must suppress inner moe_exp"
  doAssert st.stageCalls[psMoeRouter] == 1
  doAssert st.stageCalls[psMoeLoraRouted] == 1
  doAssert st.stageCalls[psMoeLoraShared] == 1
  doAssert st.stageCalls[psMtpDraft] == 1
  doAssert st.stageCalls[psHostSync] == 1
  when not defined(cpp):
    doAssert st.stageMs[psDeltaNet] >= 2.0 and st.stageMs[psDeltaNet] < 10.0,
      "deltanet exclusive time should exclude inner trunk_lora"
    doAssert st.stageMs[psTrunkLora] >= 4.0
    doAssert st.stageMs[psMoeLoraShared] >= 3.5
    doAssert st.stageMs[psMtpDraft] >= 3.5
  else:
    doAssert st.wallMs >= 20.0
    doAssert st.stageMs[psHostSync] >= 0.0

  let txt = formatStageProfileSummary()
  for name in ["[STAGE PROFILE] decode:", "hc", "deltanet", "qsa", "moe_router", "moe_exp",
               "moe_lora_routed", "moe_lora_shared", "trunk_lora", "lm_head", "mtp_draft", "host_sync"]:
    doAssert name in txt, "missing stage in summary: " & name

  setStageProfileEnabled(false)
  resetStageProfile()

testDisabledZeroOp()
testNestedExclusiveAndOpaque()
echo "[OK] test_stage_profile passed"
