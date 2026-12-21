## Regression test verifying BatchScheduler cross-thread LoRA swaps and cancelled jobs
## do not trigger Nim ORC cycle-collector SIGSEGV across worker threads.

import
  std/[atomics, locks, math, strutils, tables, times],
  hippo,
  ../src/hippo_leap/[config, inference, model, sampling, scheduler, tokenizer],
  ../src/hippo_leap/gpu/[engine, kernels_norm, types]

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

  # Verify Kanban #51: exact bit-for-bit GPU adaptive candidate compaction + buildDistFromAdaptiveRow
  # parity against full-vocab CPU buildSampleDistribution across B=1 and B=4x4 (MTP=3 verify) rows,
  # presence_penalty in [0.5, 1.0, 1.5], repeat_penalty=1.05, min_p>0, extraSeen, and fallback regimes.
  block kanban51AdaptiveParity:
    const
      NVocab = 16384
      TotalRows = 16 # B=4 x (MTP=3 + 1)
    var hp: HParams
    hp.nVocab = NVocab
    var pe: HippoEngine
    pe.ws.stream = hippoStreamCreate()
    pe.ws.act0 = allocGpuBuf(TotalRows * NVocab * sizeof(float32))
    pe.ws.argmaxResult = allocGpuBuf(TotalRows * sizeof(cint))
    pe.ws.candCounts = allocGpuBuf(GpuCandMaxBatch * sizeof(int32))
    pe.ws.candIds = allocGpuBuf(GpuCandMaxBatch * GpuCandMaxOut * sizeof(int32))
    pe.ws.candVals = allocGpuBuf(GpuCandMaxBatch * GpuCandMaxOut * sizeof(float32))
    pe.ws.candChosenDelta = allocGpuBuf(GpuCandMaxBatch * sizeof(float32))
    pe.ws.candTotalZ = allocGpuBuf(GpuCandMaxBatch * sizeof(float32))
    pe.ws.candHist = allocGpuBuf(GpuCandMaxBatch * LogitHistBins * sizeof(int32))
    pe.ws.candBlockZ = allocGpuBuf(GpuCandMaxBatch * LogitFilterBlocks * sizeof(float32))
    pe.ws.candWantMin = allocGpuBuf(GpuCandMaxBatch * sizeof(int32))
    pe.ws.candExtraDelta = allocGpuBuf(GpuCandMaxBatch * sizeof(float32))
    pe.ws.candMaxDelta = allocGpuBuf(GpuCandMaxBatch * sizeof(float32))
    pe.ws.candInvTemp = allocGpuBuf(GpuCandMaxBatch * sizeof(float32))
    defer:
      freeGpuBuf(pe.ws.act0); freeGpuBuf(pe.ws.argmaxResult)
      freeGpuBuf(pe.ws.candCounts); freeGpuBuf(pe.ws.candIds); freeGpuBuf(pe.ws.candVals)
      freeGpuBuf(pe.ws.candChosenDelta); freeGpuBuf(pe.ws.candTotalZ)
      freeGpuBuf(pe.ws.candHist); freeGpuBuf(pe.ws.candBlockZ)
      freeGpuBuf(pe.ws.candWantMin); freeGpuBuf(pe.ws.candExtraDelta)
      freeGpuBuf(pe.ws.candMaxDelta); freeGpuBuf(pe.ws.candInvTemp)
      hippoStreamDestroy(pe.ws.stream)

    var logitsH = newSeq[float32](TotalRows * NVocab)
    var needDist = newSeq[bool](TotalRows)
    var samps = newSeq[SamplingParams](TotalRows)
    var seenArr = newSeq[Table[int32, int]](TotalRows)
    var extraArr = newSeq[seq[int32]](TotalRows)

    for r in 0 ..< TotalRows:
      needDist[r] = true
      seenArr[r] = initTable[int32, int]()
      for v in 0 ..< NVocab:
        logitsH[r * NVocab + v] = -10.0'f32 + float32((r * 131 + v * 17) mod 1000) * 0.003'f32
      for k in 0 ..< 48:
        let vid = (r * 257 + k * 73 + 5) mod NVocab
        logitsH[r * NVocab + vid] = 10.0'f32 - float32(k) * 0.14'f32

    # Rows 0..2: standard Qwen4 think temp=1.0, top_p=0.95, top_k=20 with presence_penalty=0.5, 1.0, 1.5.
    for idx, pp in [0.5'f32, 1.0'f32, 1.5'f32]:
      samps[idx] = SamplingParams(temperature: 1.0'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32,
                                  presencePenalty: pp, repeatPenalty: 1.0'f32)
      for k in 0 ..< 15:
        seenArr[idx][int32((idx * 257 + k * 73 + 5) mod NVocab)] = 1

    # Row 3: Adversarial — top-25 raw tokens ALL penalized by 1.5 so top-1 drops well below rawFloor.
    samps[3] = SamplingParams(temperature: 1.0'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32,
                              presencePenalty: 1.5'f32, repeatPenalty: 1.0'f32)
    for k in 0 ..< 25:
      seenArr[3][int32((3 * 257 + k * 73 + 5) mod NVocab)] = 2

    # Row 4: Adversarial — flat 1800-token cluster within 0.2 of rawMax + top-25 seen (forces aboveFloor < topK fallback).
    samps[4] = SamplingParams(temperature: 1.0'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32,
                              presencePenalty: 1.5'f32, repeatPenalty: 1.0'f32)
    for v in 0 ..< 1800:
      logitsH[4 * NVocab + v] = 9.95'f32 - float32(v mod 20) * 0.005'f32
    for v in 0 ..< 1500:
      seenArr[4][int32(v)] = 1

    # Row 5: min_p=0.05 + presence_penalty=1.5 (exercises cutFloor post-penalty pruning).
    samps[5] = SamplingParams(temperature: 1.0'f32, topP: 0.95'f32, topK: 20, minP: 0.05'f32,
                              presencePenalty: 1.5'f32, repeatPenalty: 1.0'f32)
    for k in 0 ..< 5:
      seenArr[5][int32((5 * 257 + k * 73 + 5) mod NVocab)] = 1

    # Row 6: repeat_penalty=1.05 + presence_penalty=1.0 + extraSeen with duplicate & seenCounts overlap.
    samps[6] = SamplingParams(temperature: 1.0'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32,
                              presencePenalty: 1.0'f32, repeatPenalty: 1.05'f32)
    let r6t0 = int32((6 * 257 + 0 * 73 + 5) mod NVocab)
    let r6t1 = int32((6 * 257 + 1 * 73 + 5) mod NVocab)
    let r6t2 = int32((6 * 257 + 2 * 73 + 5) mod NVocab)
    seenArr[6][r6t0] = 1
    extraArr[6] = @[r6t0, r6t1, r6t1, r6t2]

    # Row 7: MTP draft extraSeen on GPU fast path (repeat_penalty=1.0, presence_penalty=1.5).
    samps[7] = SamplingParams(temperature: 1.0'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32,
                              presencePenalty: 1.5'f32, repeatPenalty: 1.0'f32)
    let r7t0 = int32((7 * 257 + 0 * 73 + 5) mod NVocab)
    let r7t1 = int32((7 * 257 + 1 * 73 + 5) mod NVocab)
    let r7t2 = int32((7 * 257 + 2 * 73 + 5) mod NVocab)
    seenArr[7][r7t0] = 1
    extraArr[7] = @[r7t0, r7t1, r7t1, r7t2]

    # Row 8: temp=0.0 + presence_penalty=1.5 (non-greedy penalized argmax fallback).
    samps[8] = SamplingParams(temperature: 0.0'f32, topP: 1.0'f32, topK: 0, minP: 0.0'f32,
                              presencePenalty: 1.5'f32, repeatPenalty: 1.0'f32)
    seenArr[8][int32((8 * 257 + 0 * 73 + 5) mod NVocab)] = 1

    # Rows 9..15: mixed B=4 MTP verify batch (non-think 1.5, think 1.0, repeat 1.05, top_k=0 + pres_pen=1.0).
    for r in 9 ..< TotalRows:
      samps[r] = SamplingParams(
        temperature: if (r and 1) == 0: 1.0'f32 else: 0.7'f32,
        topP: if (r and 1) == 0: 0.95'f32 else: 0.80'f32,
        topK: if r == 15: 0 else: 20,
        minP: if r == 14: 0.02'f32 else: 0.0'f32,
        presencePenalty: if r == 12: 0.5'f32 else: 1.5'f32,
        repeatPenalty: if r == 13: 1.05'f32 else: 1.0'f32,
      )
      for k in 0 ..< 10:
        seenArr[r][int32((r * 257 + k * 73 + 5) mod NVocab)] = 1

    hippoMemcpyAsync(pe.ws.act0.devPtr, addr logitsH[0], logitsH.len * sizeof(float32),
                     HippoMemcpyHostToDevice, pe.ws.stream)
    gpuArgmaxBatch(pe.ws.argmaxResult.devPtr, pe.ws.act0.devPtr, NVocab, TotalRows, pe.ws.stream)
    let candBatch = extractAdaptiveCandidatesRaw(pe, hp, TotalRows, needDist, samps)
    var rowBuf: seq[float32]
    for r in 0 ..< TotalRows:
      let gpuDist = buildDistFromAdaptiveRow(pe, hp, candBatch, r, seenArr[r], samps[r], rowBuf, extraArr[r])
      var cpuRow = logitsH[r * NVocab ..< (r + 1) * NVocab]
      var cpuSeen = seenArr[r]
      for tok in extraArr[r]:
        cpuSeen[tok] = cpuSeen.getOrDefault(tok) + 1
      let cpuDist = buildSampleDistribution(cpuRow, cpuSeen, samps[r])
      doAssert gpuDist.len == cpuDist.len,
        "row " & $r & " dist len mismatch: gpu=" & $gpuDist.len & " cpu=" & $cpuDist.len
      for i in 0 ..< cpuDist.len:
        doAssert gpuDist[i].id == cpuDist[i].id,
          "row " & $r & " idx " & $i & " id mismatch: gpu=" & $gpuDist[i].id & " cpu=" & $cpuDist[i].id
        doAssert abs(gpuDist[i].logit - cpuDist[i].logit) <= 1e-6'f32,
          "row " & $r & " idx " & $i & " logit mismatch"
        doAssert abs(gpuDist[i].prob - cpuDist[i].prob) <= 1e-6'f32,
          "row " & $r & " idx " & $i & " prob mismatch"

    # Also verify sliding-window PenaltyTracker (lastN=3) on GPU fast path when extraSeen evicts top-1!
    let rWin = 7
    let winTop0 = int32((rWin * 257 + 0 * 73 + 5) mod NVocab)
    let winTop1 = int32((rWin * 257 + 1 * 73 + 5) mod NVocab)
    let winTop2 = int32((rWin * 257 + 2 * 73 + 5) mod NVocab)
    var trWin = initPenaltyTracker(3)
    trWin.recordToken(winTop0) # oldest -> will slide out once 2 extraSeen tokens are appended
    trWin.recordToken(winTop1)
    trWin.recordToken(winTop2)
    let winExtra = @[int32(999), int32(998)]
    var winSp = samps[rWin]
    winSp.penaltyLastN = 3
    let gpuWinDist = buildDistFromAdaptiveRow(pe, hp, candBatch, rWin, trWin, winSp, rowBuf, winExtra)
    var cpuWinRow = logitsH[rWin * NVocab ..< (rWin + 1) * NVocab]
    var trWinCopy = trWin
    for tok in winExtra:
      trWinCopy.recordToken(tok)
    let cpuWinDist = buildSampleDistribution(cpuWinRow, trWinCopy, winSp)
    doAssert gpuWinDist.len == cpuWinDist.len
    for i in 0 ..< cpuWinDist.len:
      doAssert gpuWinDist[i].id == cpuWinDist[i].id
      doAssert abs(gpuWinDist[i].logit - cpuWinDist[i].logit) <= 1e-6'f32
      doAssert abs(gpuWinDist[i].prob - cpuWinDist[i].prob) <= 1e-6'f32

    # Verify Kanban #51 Part 2: GPU adaptive compaction + buildDistFromAdaptiveRow parity under
    # frequency_penalty + strong DRY loop penalty (including hammering raw top-1 below rawFloor!).
    var spDry = SamplingParams(
      temperature: 0.6'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32,
      presencePenalty: 0.5'f32, frequencyPenalty: 0.35'f32, repeatPenalty: 1.0'f32,
      penaltyLastN: 16, dryMultiplier: 0.8'f32, dryBase: 1.75'f32,
      dryAllowedLength: 2, dryPenaltyLastN: 64,
    )
    let rDry = 4
    let dryTop0 = int32((rDry * 257 + 0 * 73 + 5) mod NVocab)
    let dryTop1 = int32((rDry * 257 + 1 * 73 + 5) mod NVocab)
    # Seed a clean 8-token loop where extraSeen completes the suffix matching right before dryTop0,
    # and repeat dryTop1 3x to exercise frequency_penalty alongside DRY + MTP extraSeen!
    var trLoopGpu = initPenaltyTracker(spDry)
    for _ in 0 ..< 3:
      trLoopGpu.recordToken(dryTop1)
    trLoopGpu.recordToken(dryTop0)
    for k in 1 ..< 8:
      trLoopGpu.recordToken(int32(3100 + k))
    trLoopGpu.recordToken(dryTop0)
    for k in 1 ..< 6:
      trLoopGpu.recordToken(int32(3100 + k))
    let gpuExtraDry = @[int32(3106), int32(3107)] # completes 7-token suffix -> dryTop0 gets 0.8 * 1.75^5 ≈ 13.1!

    let nRowsTest = samps.len
    var dryNeed = newSeq[bool](nRowsTest)
    var drySamps = newSeq[SamplingParams](nRowsTest)
    for r in 0 ..< nRowsTest:
      dryNeed[r] = (r == rDry)
      drySamps[r] = spDry
    let dryCandBatch = extractAdaptiveCandidatesRaw(pe, hp, nRowsTest, dryNeed, drySamps)
    doAssert dryCandBatch.canGpu
    let gpuDryDist = buildDistFromAdaptiveRow(pe, hp, dryCandBatch, rDry, trLoopGpu, spDry, rowBuf, gpuExtraDry)
    var cpuDryRow = logitsH[rDry * NVocab ..< (rDry + 1) * NVocab]
    var trLoopCopy = trLoopGpu
    for tok in gpuExtraDry:
      trLoopCopy.recordToken(tok)
    let cpuDryDist = buildSampleDistribution(cpuDryRow, trLoopCopy, spDry)
    doAssert gpuDryDist.len == cpuDryDist.len and gpuDryDist.len > 0
    doAssert gpuDryDist[0].id != dryTop0, "DRY should demote looping raw top-1 token dryTop0"
    for i in 0 ..< cpuDryDist.len:
      doAssert gpuDryDist[i].id == cpuDryDist[i].id,
        "DRY+freq GPU/CPU id mismatch idx=" & $i & " gpu=" & $gpuDryDist[i].id & " cpu=" & $cpuDryDist[i].id
      doAssert abs(gpuDryDist[i].logit - cpuDryDist[i].logit) <= 1e-5'f32
      doAssert abs(gpuDryDist[i].prob - cpuDryDist[i].prob) <= 1e-5'f32

    # Verify Kanban #60: GPU adaptive compaction + MTP extraSeen parity across </think> transition.
    var vThink: Vocab
    vThink.bosId = -1'i32
    vThink.eosId = -1'i32
    vThink.tokenToId = initTable[string, int]()
    for idx in 0 ..< NVocab:
      vThink.tokens.add(TokenData(text: "tok_" & $idx, attr: tokNormal))
    let thinkOpenTok = 3200'i32
    let thinkCloseTok = 3201'i32
    vThink.tokens[int(thinkOpenTok)].text = "<think>"
    vThink.tokens[int(thinkCloseTok)].text = "</think>"
    vThink.tokenToId["<think>"] = int(thinkOpenTok)
    vThink.tokenToId["</think>"] = int(thinkCloseTok)
    vThink.defaultDryBreakerBits = buildDryBreakerBitset(vThink, DefaultDrySequenceBreakers)

    var spThinkGpu = spDry
    spThinkGpu.presencePenalty = 0.0'f32
    spThinkGpu.frequencyPenalty = 0.0'f32
    spThinkGpu.dryThinkOnly = true
    spThinkGpu.drySequenceBreakers = DefaultDrySequenceBreakers
    let rThink = 0
    let thinkTop0 = int32((rThink * 257 + 0 * 73 + 5) mod NVocab)
    var thinkNeed = newSeq[bool](nRowsTest)
    var thinkSamps = newSeq[SamplingParams](nRowsTest)
    for r in 0 ..< nRowsTest:
      thinkNeed[r] = (r == rThink)
      thinkSamps[r] = spThinkGpu
    let thinkCandBatch = extractAdaptiveCandidatesRaw(pe, hp, nRowsTest, thinkNeed, thinkSamps)
    doAssert thinkCandBatch.canGpu
    var trThinkGpu = initPenaltyTracker(spThinkGpu, vThink, startedInThink = true)
    trThinkGpu.recordToken(thinkTop0)
    for k in 1 ..< 8:
      trThinkGpu.recordToken(int32(3100 + k))
    trThinkGpu.recordToken(thinkTop0)
    for k in 1 ..< 6:
      trThinkGpu.recordToken(int32(3100 + k))
    # Inside <think>: extraSeen completes the loop -> thinkTop0 demoted, GPU == CPU bit-for-bit.
    let gpuInThink = buildDistFromAdaptiveRow(pe, hp, thinkCandBatch, rThink, trThinkGpu, spThinkGpu, rowBuf, gpuExtraDry)
    var cpuInThinkRow = logitsH[rThink * NVocab ..< (rThink + 1) * NVocab]
    var trThinkCopy = trThinkGpu
    for tok in gpuExtraDry:
      trThinkCopy.recordToken(tok)
    let cpuInThink = buildSampleDistribution(cpuInThinkRow, trThinkCopy, spThinkGpu)
    doAssert gpuInThink.len == cpuInThink.len and gpuInThink[0].id != thinkTop0
    for i in 0 ..< cpuInThink.len:
      doAssert gpuInThink[i].id == cpuInThink[i].id
      doAssert abs(gpuInThink[i].logit - cpuInThink[i].logit) <= 1e-5'f32
      doAssert abs(gpuInThink[i].prob - cpuInThink[i].prob) <= 1e-5'f32

    # Once </think> appears in tentative MTP extraSeen, DRY shuts off completely -> thinkTop0 stays #1!
    let extraAfterClose = @[thinkCloseTok, int32(3106), int32(3107)]
    let gpuPostThink = buildDistFromAdaptiveRow(pe, hp, thinkCandBatch, rThink, trThinkGpu, spThinkGpu, rowBuf, extraAfterClose)
    var cpuPostRow = logitsH[rThink * NVocab ..< (rThink + 1) * NVocab]
    var trPostCopy = trThinkGpu
    for tok in extraAfterClose:
      trPostCopy.recordToken(tok)
    let cpuPostThink = buildSampleDistribution(cpuPostRow, trPostCopy, spThinkGpu)
    doAssert gpuPostThink.len == cpuPostThink.len and gpuPostThink[0].id == thinkTop0
    for i in 0 ..< cpuPostThink.len:
      doAssert gpuPostThink[i].id == cpuPostThink[i].id
      doAssert abs(gpuPostThink[i].logit - cpuPostThink[i].logit) <= 1e-5'f32
      doAssert abs(gpuPostThink[i].prob - cpuPostThink[i].prob) <= 1e-5'f32

  let ms = (epochTime() - t0) * 1000.0
  echo "PASS: simple_scheduler_lora (" & $expected & " ok swaps + " & $expected &
       " error swaps + " & $expected & " cancelled jobs + forced-abort shutdown + affinity + Kanban #51 adaptive penalty parity in " &
       formatFloat(ms, ffDecimal, 1) & " ms)"

main()
