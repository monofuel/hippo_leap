## Runtime zero-overhead-when-off per-stage GPU profiler using non-blocking CUDA/HIP events.

import
  std/[os, strformat, strutils, times]

when defined(cpp):
  import
    hippo,
    ./types
  const UseGpuEvents = HippoRuntime in ["HIP", "CUDA"]
else:
  type HippoStream* = pointer
  const UseGpuEvents = false

const
  InitialEventPoolCap = 1024
  EventPoolGrowStep = 512

type
  ProfStage* = enum
    psHc = "hc"
    psPle = "ple"
    psDeltaNet = "deltanet"
    psQsa = "qsa"
    psMoeRouter = "moe_router"
    psMoeExp = "moe_exp"
    psMoeLoraRouted = "moe_lora_routed"
    psMoeLoraShared = "moe_lora_shared"
    psTrunkLora = "trunk_lora"
    psLmHead = "lm_head"
    psMtpDraft = "mtp_draft"
    psHostSync = "host_sync"
    psOther = "other"

  ProfBucket* = enum
    pbPrefill = "prefill"
    pbDecode = "decode"

  ProfSpan = object
    stage: ProfStage
    parentIdx: int
    opaque: bool
    when UseGpuEvents:
      evStart: int
      evEnd: int
    else:
      tStart: float64
      tEnd: float64

  BucketStats* = object
    steps*: int
    totalTokens*: int
    wallMs*: float64
    gpuMs*: float64
    stageMs*: array[ProfStage, float64]
    stageCalls*: array[ProfStage, int]

proc envStageProfileEnabled(): bool =
  ## Check HIPPO_PROFILE_STAGES environment variable for runtime stage profiling.
  let v = getEnv("HIPPO_PROFILE_STAGES", "").strip().toLowerAscii()
  v in ["1", "true", "yes", "on"]

var
  gStageProfEnabled*: bool = envStageProfileEnabled()
  gStepActive: bool = false
  gStepBucket: ProfBucket = pbDecode
  gStepTokens: int = 0
  gStepWall0: float64 = 0.0
  gOpaqueDepth: int = 0
  gSpans: seq[ProfSpan]
  gStack: seq[int]
  gStats: array[ProfBucket, BucketStats]

when UseGpuEvents:
  var
    gEventPool: seq[HippoEvent]
    gEventCursor: int = 0

proc setStageProfileEnabled*(enabled: bool) =
  ## Enable or disable runtime per-stage GPU profiling.
  gStageProfEnabled = enabled

proc isStageProfileEnabled*(): bool {.inline.} =
  ## Return true when runtime per-stage GPU profiling is currently enabled.
  gStageProfEnabled

template stageProfActive*(): bool =
  ## Fast predicted-not-taken check for zero-overhead gating when profiling is disabled.
  unlikely(gStageProfEnabled)

proc resetStageProfile*() =
  ## Clear all accumulated stage timings and step counters.
  for b in ProfBucket:
    gStats[b] = BucketStats()
  gStepActive = false
  gOpaqueDepth = 0
  gSpans.setLen(0)
  gStack.setLen(0)
  when UseGpuEvents:
    gEventCursor = 0

when UseGpuEvents:
  proc allocPooledEvent(): int {.inline.} =
    ## Return the index of a reusable CUDA/HIP event from the pool, growing lazily if needed.
    if gEventCursor >= gEventPool.len:
      let target = max(InitialEventPoolCap, gEventPool.len + EventPoolGrowStep)
      while gEventPool.len < target:
        gEventPool.add(hippoEventCreate())
    result = gEventCursor
    inc gEventCursor

proc stageProfBeginStep*(bucket: ProfBucket, tokensInStep: int = 1): bool =
  ## Start a profiled prefill or decode step; returns true if this call owns closing the step.
  if not stageProfActive():
    return false
  if gStepActive:
    return false
  gStepActive = true
  gStepBucket = bucket
  gStepTokens = tokensInStep
  gStepWall0 = epochTime()
  gOpaqueDepth = 0
  gSpans.setLen(0)
  gStack.setLen(0)
  when UseGpuEvents:
    gEventCursor = 0
  true

proc stageProfSetStepTokens*(tokensInStep: int) {.inline.} =
  ## Update the effective token count for the currently active profiled step.
  if stageProfActive() and gStepActive:
    gStepTokens = tokensInStep

proc stageProfBegin*(stage: ProfStage, stream: HippoStream, opaque = false): int =
  ## Record the non-blocking start event of a stage span and return its token (-1 if suppressed).
  if not gStepActive or gOpaqueDepth > 0:
    return -1
  let parentIdx = if gStack.len > 0: gStack[^1] else: -1
  let spanIdx = gSpans.len
  when UseGpuEvents:
    let ev0 = allocPooledEvent()
    hippoEventRecord(gEventPool[ev0], stream)
    gSpans.add(ProfSpan(stage: stage, parentIdx: parentIdx, opaque: opaque,
                        evStart: ev0, evEnd: -1))
  else:
    discard stream
    gSpans.add(ProfSpan(stage: stage, parentIdx: parentIdx, opaque: opaque,
                        tStart: epochTime(), tEnd: 0.0))
  gStack.add(spanIdx)
  if opaque:
    inc gOpaqueDepth
  spanIdx

proc stageProfEnd*(tok: int, stream: HippoStream) =
  ## Record the non-blocking end event for the span opened by `stageProfBegin`.
  if tok < 0 or not gStepActive or tok >= gSpans.len:
    return
  when UseGpuEvents:
    let ev1 = allocPooledEvent()
    hippoEventRecord(gEventPool[ev1], stream)
    gSpans[tok].evEnd = ev1
  else:
    discard stream
    gSpans[tok].tEnd = epochTime()
  if gSpans[tok].opaque and gOpaqueDepth > 0:
    dec gOpaqueDepth
  if gStack.len > 0 and gStack[^1] == tok:
    discard gStack.pop()

proc stageProfEndStep*(stream: HippoStream, started: bool) =
  ## Synchronize once at step end, compute exclusive stage GPU times, and update bucket totals.
  if not started or not gStepActive:
    return
  when UseGpuEvents:
    hippoStreamSynchronize(stream)
  else:
    discard stream
  let wallMs = max(0.0'f64, (epochTime() - gStepWall0) * 1000.0)
  let n = gSpans.len
  var rawMs = newSeq[float64](n)
  var exclMs = newSeq[float64](n)
  for i in 0 ..< n:
    let sp = gSpans[i]
    var dt = 0.0'f64
    when UseGpuEvents:
      if sp.evStart >= 0 and sp.evEnd >= 0:
        dt = max(0.0'f64, float64(hippoEventElapsedTime(gEventPool[sp.evStart], gEventPool[sp.evEnd])))
    else:
      dt = max(0.0'f64, (sp.tEnd - sp.tStart) * 1000.0)
    rawMs[i] = dt
    exclMs[i] = dt
  for i in 0 ..< n:
    let p = gSpans[i].parentIdx
    if p >= 0 and p < n:
      exclMs[p] -= rawMs[i]
  var gpuTotalMs = 0.0'f64
  let b = gStepBucket
  for i in 0 ..< n:
    let em = max(0.0'f64, exclMs[i])
    exclMs[i] = em
    gpuTotalMs += em
    gStats[b].stageMs[gSpans[i].stage] += em
    inc gStats[b].stageCalls[gSpans[i].stage]
  let hostSyncMs = max(0.0'f64, wallMs - gpuTotalMs)
  gStats[b].stageMs[psHostSync] += hostSyncMs
  inc gStats[b].stageCalls[psHostSync]
  inc gStats[b].steps
  gStats[b].totalTokens += gStepTokens
  gStats[b].wallMs += wallMs
  gStats[b].gpuMs += gpuTotalMs
  gStepActive = false
  gOpaqueDepth = 0
  gSpans.setLen(0)
  gStack.setLen(0)
  when UseGpuEvents:
    gEventCursor = 0

template withStage*(stage: ProfStage, streamExpr: HippoStream, body: untyped) =
  ## Measure `body` under `stage` with zero overhead when runtime stage profiling is disabled.
  if stageProfActive():
    let profTok {.gensym.} = stageProfBegin(stage, streamExpr, opaque = false)
    try:
      body
    finally:
      stageProfEnd(profTok, streamExpr)
  else:
    body

template withStageOpaque*(stage: ProfStage, streamExpr: HippoStream, body: untyped) =
  ## Measure `body` under `stage` while suppressing nested child stage attribution.
  if stageProfActive():
    let profTok {.gensym.} = stageProfBegin(stage, streamExpr, opaque = true)
    try:
      body
    finally:
      stageProfEnd(profTok, streamExpr)
  else:
    body

proc getStageProfileStats*(bucket: ProfBucket): BucketStats =
  ## Return a snapshot of accumulated stage profile metrics for `bucket`.
  gStats[bucket]

proc formatStageProfileSummary*(): string =
  ## Format accumulated prefill and decode per-stage GPU timings into a concise report.
  var lines: seq[string]
  for b in [pbPrefill, pbDecode]:
    let st = gStats[b]
    if st.steps <= 0:
      continue
    let n = float64(st.steps)
    let wallAvg = st.wallMs / n
    let gpuAvg = st.gpuMs / n
    let tokPerStep = float64(st.totalTokens) / n
    let denom = if wallAvg > 0.0: wallAvg else: 1.0
    lines.add(&"[STAGE PROFILE] {$b}: {st.steps} steps ({st.totalTokens} tok, {tokPerStep:.2f} tok/step) | wall={wallAvg:.3f} ms/step | gpu={gpuAvg:.3f} ms/step ({100.0 * gpuAvg / denom:.1f}%)")
    for s in ProfStage:
      let msAvg = st.stageMs[s] / n
      let callsAvg = float64(st.stageCalls[s]) / n
      let pct = 100.0 * msAvg / denom
      let name = $s
      lines.add(&"  {name:<16}: {msAvg:7.3f} ms/step ({pct:5.1f}%) [{callsAvg:5.1f} calls/step]")
  lines.join("\n")

proc printStageProfileSummary*() =
  ## Print the accumulated per-stage GPU timing report to stdout and flush.
  let report = formatStageProfileSummary()
  if report.len > 0:
    echo ""
    echo report
    stdout.flushFile()
