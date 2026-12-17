## Regression test verifying BatchScheduler cross-thread LoRA swaps and cancelled jobs
## do not trigger Nim ORC cycle-collector SIGSEGV across worker threads.

import
  std/[atomics, locks, strutils, times],
  ../src/hippo_leap/[config, inference, scheduler, tokenizer],
  ../src/hippo_leap/gpu/engine

const
  NumWorkers = 4
  SwapsPerWorker = 8

type
  WorkerArg = object
    sched: BatchScheduler
    workerId: int
    okCount: ptr Atomic[int]
    errCount: ptr Atomic[int]

proc workerThread(arg: WorkerArg) {.thread.} =
  ## Stress swapLoraBatched and cancelled generateTurnsBatched from non-main threads.
  {.cast(gcsafe).}:
    for iter in 0 ..< SwapsPerWorker:
      # 1. Clear-to-base LoRA swap (no-op on empty engine, exercises full queue roundtrip).
      swapLoraBatched(arg.sched, BatchLoraReq(
        change: true,
        clearToBase: true,
      ))
      discard arg.okCount[].fetchAdd(1, moRelaxed)

      # 2. Invalid path LoRA swap (exercises exception propagation from scheduler worker thread).
      var sawErr = false
      try:
        swapLoraBatched(arg.sched, BatchLoraReq(
          change: true,
          clearToBase: false,
          path: "/nonexistent/lora_" & $arg.workerId & "_" & $iter,
          name: "missing",
          scale: 1.0'f32,
        ))
      except ValueError:
        sawErr = true
      doAssert sawErr, "expected ValueError for nonexistent LoRA path"
      discard arg.errCount[].fetchAdd(1, moRelaxed)

      # 3. Batched generation job with a closure cancellation callback evaluated on the scheduler thread.
      # First call (pre-enqueue check in generateTurnsBatched) returns false so the job is actually
      # pushed to sched[].pending; subsequent calls on schedulerWorkerBody return true and cancel it.
      var cancelCalls: Atomic[int]
      cancelCalls.store(0, moRelaxed)
      let cancelCallsPtr = addr cancelCalls
      let localTag = arg.workerId * 100 + iter
      let checkCancel: CancelCallback = proc(): bool {.gcsafe.} =
        discard localTag
        cancelCallsPtr[].fetchAdd(1, moAcquireRelease) >= 1
      let res = generateTurnsBatched(
        arg.sched,
        turns = @[ChatTurn(role: "user", content: "hello")],
        maxTokens = 8,
        isCancelled = checkCancel,
      )
      doAssert res.finishReason == "cancelled", "expected cancelled finishReason, got: " & res.finishReason
      doAssert cancelCalls.load(moAcquire) >= 2, "expected scheduler worker thread to invoke isCancelled"

proc main() =
  ## Run multi-threaded BatchScheduler LoRA swap and cancellation regression tests.
  var ctx: InferenceContext
  initLock(ctx.lock)
  ctx.maxContextLen = 128
  ctx.loaded = true

  let sched = startBatchScheduler(addr ctx, maxSlots = 4, mtpDrafts = 0)
  defer:
    stopBatchScheduler(sched)
    deinitLock(ctx.lock)

  var okCount: Atomic[int]
  var errCount: Atomic[int]
  okCount.store(0, moRelaxed)
  errCount.store(0, moRelaxed)

  # First verify from the main thread (exact single-call repro of swapLoraBatched ORC crash).
  swapLoraBatched(sched, BatchLoraReq(change: true, clearToBase: true))
  var mainErr = false
  try:
    swapLoraBatched(sched, BatchLoraReq(
      change: true,
      clearToBase: false,
      path: "/nonexistent/main_lora",
      name: "main_missing",
      scale: 1.0'f32,
    ))
  except ValueError:
    mainErr = true
  doAssert mainErr, "expected ValueError on main-thread invalid LoRA load"

  # Then stress from multiple worker threads (mirrors Mummy HTTP worker pool).
  let t0 = epochTime()
  var threads: array[NumWorkers, Thread[WorkerArg]]
  for i in 0 ..< NumWorkers:
    createThread(threads[i], workerThread, WorkerArg(
      sched: sched,
      workerId: i,
      okCount: addr okCount,
      errCount: addr errCount,
    ))
  for i in 0 ..< NumWorkers:
    joinThread(threads[i])

  let expected = NumWorkers * SwapsPerWorker
  doAssert okCount.load(moAcquire) == expected,
    "expected " & $expected & " ok swaps, got " & $okCount.load(moAcquire)
  doAssert errCount.load(moAcquire) == expected,
    "expected " & $expected & " error swaps, got " & $errCount.load(moAcquire)

  # Verify forced-abort shutdown (abortActive=true) exits immediately without hanging.
  var ctx2: InferenceContext
  initLock(ctx2.lock)
  ctx2.maxContextLen = 128
  ctx2.loaded = true
  let sched2 = startBatchScheduler(addr ctx2, maxSlots = 2, mtpDrafts = 0)
  let tAbort0 = epochTime()
  stopBatchScheduler(sched2, abortActive = true)
  let abortMs = (epochTime() - tAbort0) * 1000.0
  doAssert abortMs < 500.0, "abortActive shutdown took too long: " & $abortMs & " ms"
  deinitLock(ctx2.lock)

  # Verify engine-level scorePendingJobAffinity + selectBestFreeSlot with live slot + host checkpoint.
  var eng: HippoEngine
  eng.prefixCacheEnabled = true
  eng.nSlots = 2
  eng.slotCachedTokens = @[
    @[1'i32, 2, 3, 4, 5, 6],
    @[9'i32, 9, 9, 9],
  ]
  eng.slotCachedLoraKey = @["", ""]
  eng.slotMtpValidLen = @[6, 4]
  eng.prefixCheckpoints = @[
    PrefixCheckpoint(tokens: @[10'i32, 11, 12, 13], loraKey: "", hasMtp: true, isSessionTip: false),
  ]
  let scLive = scorePendingJobAffinity(eng, [0, 1], [1'i32, 2, 3, 4, 5, 6, 7], needMtp = true)
  doAssert scLive.liveUsable == 6 and scLive.ckptLen == 0
  let scCkpt = scorePendingJobAffinity(eng, [0, 1], [10'i32, 11, 12, 13, 14], needMtp = true)
  doAssert scCkpt.liveUsable == 0 and scCkpt.ckptLen == 4
  let scCold = scorePendingJobAffinity(eng, [0, 1], [99'i32, 98, 97], needMtp = true)
  doAssert scCold.liveUsable == 0 and scCold.kvMatchLen == 0 and scCold.ckptLen == 0
  doAssert selectPendingJobByAffinity([
    QueueAffinityCandidate(queueIdx: 0, bestLiveUsable: scCold.liveUsable, bestKvMatchLen: scCold.kvMatchLen, bestCheckpointLen: scCold.ckptLen),
    QueueAffinityCandidate(queueIdx: 1, bestLiveUsable: scCkpt.liveUsable, bestKvMatchLen: scCkpt.kvMatchLen, bestCheckpointLen: scCkpt.ckptLen),
    QueueAffinityCandidate(queueIdx: 2, bestLiveUsable: scLive.liveUsable, bestKvMatchLen: scLive.kvMatchLen, bestCheckpointLen: scLive.ckptLen),
  ]) == 2
  doAssert selectBestFreeSlot(eng, [0, 1], [1'i32, 2, 3, 4, 5, 6, 7], needMtp = true, [10'i64, 5'i64]) == 0

  let ms = (epochTime() - t0) * 1000.0
  echo "PASS: simple_scheduler_lora (" & $expected & " ok swaps + " & $expected &
       " error swaps + " & $expected & " cancelled jobs + forced-abort shutdown + affinity scoring in " &
       formatFloat(ms, ffDecimal, 1) & " ms)"

main()
