## Continuous-batching GPU scheduler for concurrent HTTP serving (--parallel 2..8).
## Runs one dedicated GPU worker thread that dynamically admits incoming requests into
## free KV/SSM/PLE slots, executes batched decode steps across all active slots, and
## streams UTF-8 token deltas back to waiting Mummy HTTP handler threads with zero busy-wait.

import
  std/[atomics, locks, options, random, tables, times],
  ./[config, inference, model, sampling, tokenizer]

type
  BatchLoraReq* = object
    change*: bool
    clearToBase*: bool
    path*: string
    name*: string
    scale*: float32

  BatchJobObj = object
    loraOnly: bool
    promptTokens: seq[int32]
    checkpointSplits: seq[int]
    when UseHippoEngine:
      vision: VisionPromptInput
    maxTokens: int
    startedInThink: bool
    sampling: SamplingParams
    loraReq: BatchLoraReq
    enqueuedAt: float64
    affinitySkips: int
    isCancelled: CancelCallback
    cancelled: Atomic[bool]
    lock: Lock
    cond: Cond
    deltas: seq[string]
    done: bool
    errMsg: string
    result: GenerateResult

  BatchJob = ptr BatchJobObj

  ActiveSlot = object
    inUse: bool
    job: BatchJob
    curToken: int32
    maxGen: int
    cachedPromptTokens: int
    generated: seq[int32]
    emittedTextLen: int
    seenCounts: Table[int32, int]
    rng: Rand
    tStart: float64
    prefillMs: float64
    gpuMs: float64
    mtpSteps: int
    mtpDrafts: int
    mtpAccepted: int

  BatchSchedulerObj* = object
    ctx*: ptr InferenceContext
    maxSlots*: int
    mtpDrafts*: int
    queueLock: Lock
    queueCond: Cond
    pending: seq[BatchJob]
    running: bool
    aborting: Atomic[bool]
    worker: Thread[ptr BatchSchedulerObj]

  BatchScheduler* = ptr BatchSchedulerObj

proc pushDelta(job: BatchJob, delta: string) =
  ## Enqueue a UTF-8 output delta for a waiting HTTP handler thread.
  if delta.len == 0:
    return
  acquire(job.lock)
  job.deltas.add(delta)
  signal(job.cond)
  release(job.lock)

proc jobCancelled(job: BatchJob): bool {.inline.} =
  ## Return true when a batch job has been cancelled by client disconnect.
  if job == nil:
    return true
  if job.cancelled.load(moAcquire):
    return true
  if job.isCancelled != nil and job.isCancelled():
    job.cancelled.store(true, moRelease)
    return true
  false

proc finishJob(job: BatchJob, res: GenerateResult, errMsg = "") =
  ## Mark a batch job completed and wake its waiting HTTP handler thread.
  acquire(job.lock)
  job.result = res
  job.errMsg = errMsg
  job.done = true
  signal(job.cond)
  release(job.lock)

proc emitSlotDelta(vocab: Vocab, slot: var ActiveSlot, flushAll = false) =
  ## Detokenize newly generated complete UTF-8 text and push to the slot's job.
  let fullNow = vocab.detokenize(slot.generated)
  let safeLen = if flushAll: fullNow.len else: completeUtf8PrefixLen(fullNow)
  if safeLen > slot.emittedTextLen:
    let delta = fullNow[slot.emittedTextLen ..< safeLen]
    slot.emittedTextLen = safeLen
    pushDelta(slot.job, delta)

proc loraDiffers(ctx: InferenceContext, req: BatchLoraReq): bool =
  ## Return true when req requires loading, switching, or unloading the active GPU LoRA.
  if not req.change:
    return false
  let st = activeLoraStatus(ctx)
  if req.clearToBase:
    return st.active
  (not st.active) or st.path != req.path or abs(st.scale - req.scale) > 1e-6'f32

proc applyBatchLora(ctx: var InferenceContext, req: BatchLoraReq) =
  ## Apply a deferred LoRA swap while no batch slots are active.
  if not req.change:
    return
  if req.clearToBase:
    clearLora(ctx)
  else:
    setLora(ctx, req.path, req.scale, adapterName = req.name)

proc argmaxSlice(data: openArray[float32]): int32 =
  ## Return the index of the maximum value in a non-empty float32 slice.
  var bestIdx = 0
  var bestVal = data[0]
  for i in 1 ..< data.len:
    if data[i] > bestVal:
      bestVal = data[i]
      bestIdx = i
  int32(bestIdx)

proc schedulerWorkerBody(sched: ptr BatchSchedulerObj) =
  ## Inner continuous-batching GPU loop (called inside a gcsafe wrapper on the worker thread).
  when UseHippoEngine:
    let ctx = sched[].ctx
    let hp = ctx[].model.hparams
    let maxSlots = sched[].maxSlots
    let mtpDrafts = sched[].mtpDrafts
    let useMtp = mtpDrafts > 0 and hasMtp(ctx[].engine)
    var slots = newSeq[ActiveSlot](maxSlots)
    var slotLastUsedTick = newSeq[int64](maxSlots)
    var slotUseTick: int64 = 0

    while true:
      var activeCount = 0
      for s in 0 ..< maxSlots:
        if slots[s].inUse:
          inc activeCount

      # Sleep cleanly when idle; otherwise immediately check for newly arrived jobs.
      acquire(sched[].queueLock)
      while activeCount == 0 and sched[].pending.len == 0 and sched[].running:
        wait(sched[].queueCond, sched[].queueLock)
      if not sched[].running and activeCount == 0 and sched[].pending.len == 0:
        release(sched[].queueLock)
        break

      # Admit pending jobs into free slots (draining first if a LoRA swap is requested).
      var remainingFree: seq[int]
      for s in 0 ..< maxSlots:
        if not slots[s].inUse:
          remainingFree.add(s)

      var poppedJobs: seq[BatchJob]
      var admitted: seq[(int, BatchJob)]
      let abortPending = sched[].aborting.load(moAcquire)
      while sched[].pending.len > 0:
        if abortPending:
          let nextJob = sched[].pending[0]
          sched[].pending.delete(0)
          if nextJob.loraOnly:
            finishJob(nextJob, GenerateResult(), errMsg = "server shutting down")
          else:
            finishJob(nextJob, GenerateResult(text: "", promptTokens: nextJob.promptTokens.len,
                                              totalTokens: nextJob.promptTokens.len,
                                              finishReason: "cancelled"))
          continue
        # Sweep disconnected clients anywhere in pending so they never consume slots or block affinity scans.
        var prunedAny = false
        var pi = 0
        while pi < sched[].pending.len:
          let j = sched[].pending[pi]
          if (not j.loraOnly) and jobCancelled(j):
            sched[].pending.delete(pi)
            finishJob(j, GenerateResult(text: "", promptTokens: j.promptTokens.len,
                                        totalTokens: j.promptTokens.len,
                                        finishReason: "cancelled"))
            prunedAny = true
          else:
            inc pi
        if sched[].pending.len == 0:
          break
        if prunedAny:
          continue

        let headJob = sched[].pending[0]
        if headJob.loraOnly:
          if activeCount > 0 or poppedJobs.len > 0 or admitted.len > 0:
            break
          sched[].pending.delete(0)
          release(sched[].queueLock)
          try:
            applyBatchLora(ctx[], headJob.loraReq)
            finishJob(headJob, GenerateResult())
          except CatchableError as e:
            finishJob(headJob, GenerateResult(), errMsg = e.msg)
          acquire(sched[].queueLock)
          continue
        if loraDiffers(ctx[], headJob.loraReq):
          if activeCount > 0 or poppedJobs.len > 0 or admitted.len > 0:
            break
          sched[].pending.delete(0)
          release(sched[].queueLock)
          try:
            applyBatchLora(ctx[], headJob.loraReq)
          except CatchableError as e:
            finishJob(headJob, GenerateResult(), errMsg = e.msg)
            acquire(sched[].queueLock)
            continue
          acquire(sched[].queueLock)
          sched[].pending.insert(headJob, 0)
          continue
        if remainingFree.len == 0:
          break

        # Count the eligible contiguous prefix before any LoRA-swap barrier.
        var eligibleLen = 0
        while eligibleLen < sched[].pending.len:
          let candJob = sched[].pending[eligibleLen]
          if candJob.loraOnly or loraDiffers(ctx[], candJob.loraReq):
            break
          inc eligibleLen
        if eligibleLen == 0:
          break

        if eligibleLen <= remainingFree.len:
          for _ in 0 ..< eligibleLen:
            poppedJobs.add(sched[].pending[0])
            sched[].pending.delete(0)
          break

        # Queue contention (eligibleLen > remainingFree.len): snapshot eligible jobs, release queueLock
        # before acquiring ctx[].lock (strict lock ordering), and admit by cache affinity + starvation cap.
        var snapJobs = newSeqOfCap[BatchJob](eligibleLen)
        for idx in 0 ..< eligibleLen:
          snapJobs.add(sched[].pending[idx])
        let nowTs = epochTime()
        release(sched[].queueLock)

        var chosenJobs: seq[BatchJob]
        acquire(ctx[].lock)
        try:
          while remainingFree.len > 0 and snapJobs.len > 0:
            var qCands = newSeqOfCap[QueueAffinityCandidate](snapJobs.len)
            for idx in 0 ..< snapJobs.len:
              let j = snapJobs[idx]
              let sc = scorePendingJobAffinity(
                ctx[].engine, remainingFree, j.promptTokens,
                needMtp = useMtp, visionKey = j.vision.visionKey,
              )
              qCands.add(QueueAffinityCandidate(
                queueIdx: idx,
                bestLiveUsable: sc.liveUsable,
                bestKvMatchLen: sc.kvMatchLen,
                bestCheckpointLen: sc.ckptLen,
                skipCount: j.affinitySkips,
                waitSec: max(0.0, nowTs - j.enqueuedAt),
              ))
            let pickSnapIdx = selectPendingJobByAffinity(qCands)
            let chosenJob = snapJobs[pickSnapIdx]
            for sIdx in 0 ..< pickSnapIdx:
              inc snapJobs[sIdx].affinitySkips
            snapJobs.delete(pickSnapIdx)

            let bestSlot = selectBestFreeSlot(
              ctx[].engine, remainingFree, chosenJob.promptTokens,
              needMtp = useMtp,
              slotLastUsedTick = slotLastUsedTick,
              visionKey = chosenJob.vision.visionKey,
            )
            let chosenSlot = if bestSlot >= 0: bestSlot else: remainingFree[0]
            inc slotUseTick
            slotLastUsedTick[chosenSlot] = slotUseTick
            admitted.add((chosenSlot, chosenJob))
            chosenJobs.add(chosenJob)
            for fIdx in 0 ..< remainingFree.len:
              if remainingFree[fIdx] == chosenSlot:
                remainingFree.delete(fIdx)
                break
        finally:
          release(ctx[].lock)

        acquire(sched[].queueLock)
        for cj in chosenJobs:
          for pIdx in 0 ..< sched[].pending.len:
            if sched[].pending[pIdx] == cj:
              sched[].pending.delete(pIdx)
              break
        break
      release(sched[].queueLock)

      # Assign any fast-path popped jobs to the best free slot using 4-tier prefix affinity + LRU.
      if poppedJobs.len > 0:
        acquire(ctx[].lock)
        try:
          for job in poppedJobs:
            let bestSlot = selectBestFreeSlot(
              ctx[].engine, remainingFree, job.promptTokens,
              needMtp = useMtp,
              slotLastUsedTick = slotLastUsedTick,
              visionKey = job.vision.visionKey,
            )
            let chosen = if bestSlot >= 0: bestSlot else: remainingFree[0]
            inc slotUseTick
            slotLastUsedTick[chosen] = slotUseTick
            admitted.add((chosen, job))
            for idx in 0 ..< remainingFree.len:
              if remainingFree[idx] == chosen:
                remainingFree.delete(idx)
                break
        finally:
          release(ctx[].lock)

      # Prefill each newly admitted job into its assigned KV/SSM/PLE slot and emit token 0.
      for pair in admitted:
        let s = pair[0]
        let job = pair[1]
        let t0 = epochTime()
        if jobCancelled(job):
          finishJob(job, GenerateResult(text: "", promptTokens: job.promptTokens.len,
                                        totalTokens: job.promptTokens.len,
                                        finishReason: "cancelled"))
          continue
        if job.promptTokens.len == 0:
          finishJob(job, GenerateResult(text: "", finishReason: "stop"))
          continue
        let maxGen = min(job.maxTokens, ctx[].maxContextLen - job.promptTokens.len)
        if maxGen <= 0:
          finishJob(job, GenerateResult(text: "", promptTokens: job.promptTokens.len,
                                        totalTokens: job.promptTokens.len, finishReason: "length"))
          continue

        try:
          let slotCancel: CancelCallback = proc(): bool {.gcsafe.} =
            sched[].aborting.load(moAcquire) or jobCancelled(job)
          acquire(ctx[].lock)
          var cachedToks = 0
          var prefillCancelled = false
          var logits = try:
            let l = forwardPrefillSlot(ctx[].engine, hp, slot = s, job.promptTokens,
                                       needMtp = useMtp,
                                       checkpointSplits = job.checkpointSplits,
                                       isCancelled = slotCancel,
                                       vision = job.vision)
            cachedToks = ctx[].engine.lastPrefixReused
            prefillCancelled = ctx[].engine.lastPrefillCancelled
            l
          finally:
            release(ctx[].lock)
          if prefillCancelled or jobCancelled(job):
            let elapsedMs = (epochTime() - t0) * 1000.0
            finishJob(job, GenerateResult(text: "", promptTokens: job.promptTokens.len,
                                          cachedPromptTokens: cachedToks,
                                          totalTokens: job.promptTokens.len,
                                          prefillMs: elapsedMs, elapsedMs: elapsedMs,
                                          finishReason: "cancelled"))
            continue
          let prefillMs = (epochTime() - t0) * 1000.0
          var rng = if job.sampling.seed.isSome:
            initRand(job.sampling.seed.get)
          else:
            initRand(int64(epochTime() * 1_000_000.0) xor int64(s * 9973))
          var seen = initTable[int32, int]()
          let tok0 = if isGreedy(job.sampling):
            argmaxSlice(logits.data)
          else:
            sampleFromLogits(logits.data, seen, job.sampling, rng)
          seen[tok0] = seen.getOrDefault(tok0) + 1

          slots[s] = ActiveSlot(
            inUse: true,
            job: job,
            curToken: tok0,
            maxGen: maxGen,
            cachedPromptTokens: cachedToks,
            generated: @[tok0],
            emittedTextLen: 0,
            seenCounts: seen,
            rng: rng,
            tStart: t0,
            prefillMs: prefillMs,
            gpuMs: 0.0,
          )
          let hitStop = tok0 in ctx[].vocab.stopTokenIds
          if hitStop or maxGen <= 1:
            emitSlotDelta(ctx[].vocab, slots[s], flushAll = true)
            let genText = ctx[].vocab.detokenize(slots[s].generated)
            let res = GenerateResult(
              text: genText,
              promptTokens: job.promptTokens.len,
              cachedPromptTokens: cachedToks,
              completionTokens: slots[s].generated.len,
              reasoningTokens: countReasoningTokens(ctx[].vocab, slots[s].generated, job.startedInThink),
              totalTokens: job.promptTokens.len + slots[s].generated.len,
              prefillMs: prefillMs,
              elapsedMs: (epochTime() - t0) * 1000.0,
              gpuMs: 0.0,
              finishReason: if hitStop: "stop" else: "length",
            )
            slots[s].inUse = false
            slots[s].job = nil
            inc slotUseTick
            slotLastUsedTick[s] = slotUseTick
            finishJob(job, res)
          else:
            emitSlotDelta(ctx[].vocab, slots[s], flushAll = false)
        except CatchableError as e:
          slots[s].inUse = false
          slots[s].job = nil
          finishJob(job, GenerateResult(), errMsg = e.msg)

      # Evict any disconnected/cancelled active slots (or all slots during forced shutdown) immediately.
      let abortSlots = sched[].aborting.load(moAcquire)
      for s in 0 ..< maxSlots:
        if slots[s].inUse and (abortSlots or jobCancelled(slots[s].job)):
          let job = slots[s].job
          let res = GenerateResult(
            text: ctx[].vocab.detokenize(slots[s].generated),
            promptTokens: job.promptTokens.len,
            cachedPromptTokens: slots[s].cachedPromptTokens,
            completionTokens: slots[s].generated.len,
            reasoningTokens: countReasoningTokens(ctx[].vocab, slots[s].generated, job.startedInThink),
            totalTokens: job.promptTokens.len + slots[s].generated.len,
            prefillMs: slots[s].prefillMs,
            elapsedMs: (epochTime() - slots[s].tStart) * 1000.0,
            gpuMs: slots[s].gpuMs,
            finishReason: "cancelled",
            mtpSteps: slots[s].mtpSteps,
            mtpDrafts: slots[s].mtpDrafts,
            mtpAccepted: slots[s].mtpAccepted,
          )
          slots[s].inUse = false
          slots[s].job = nil
          finishJob(job, res)

      # Collect active slots for one batched GPU decode step.
      var activeIds: seq[int32]
      var activeToks: seq[int32]
      var needCands: seq[bool]
      var allGreedy = true
      var maxDeltaCutoff = 0.0'f32
      for s in 0 ..< maxSlots:
        if slots[s].inUse:
          activeIds.add(int32(s))
          activeToks.add(slots[s].curToken)
          let slotGreedy = isGreedy(slots[s].job.sampling)
          needCands.add(not slotGreedy)
          if not slotGreedy:
            allGreedy = false
            let dc = computeLogitDeltaCutoff(slots[s].job.sampling)
            if dc > maxDeltaCutoff:
              maxDeltaCutoff = dc

      if activeIds.len == 0:
        continue

      try:
        var emittedPerSlot = newSeq[seq[int32]](activeIds.len)
        var accPerSlot = newSeq[int](activeIds.len)
        var draftPerSlot = newSeq[int](activeIds.len)
        var stepMs = 0.0
        var didMtpStep = false
        if useMtp:
          var maxEmits = newSeq[int](activeIds.len)
          var samplings = newSeq[SamplingParams](activeIds.len)
          var seenList = newSeq[Table[int32, int]](activeIds.len)
          var rngList = newSeq[Rand](activeIds.len)
          for j, slId in activeIds:
            let s = int(slId)
            maxEmits[j] = max(slots[s].maxGen - slots[s].generated.len, 1)
            samplings[j] = slots[s].job.sampling
            seenList[j] = slots[s].seenCounts
            rngList[j] = slots[s].rng
          acquire(ctx[].lock)
          try:
            forwardMtpStepBatchTimed(ctx[].engine, hp, activeIds, activeToks,
                                     mtpDrafts, maxEmits, ctx[].vocab.stopTokenIds,
                                     samplings, seenList, rngList,
                                     emittedPerSlot, accPerSlot, draftPerSlot, stepMs)
          finally:
            release(ctx[].lock)
          for j, slId in activeIds:
            let s = int(slId)
            slots[s].seenCounts = seenList[j]
            slots[s].rng = rngList[j]
          didMtpStep = true
        elif allGreedy:
          acquire(ctx[].lock)
          let (nt, gMs) = try:
            forwardDecodeBatchGreedyTimed(ctx[].engine, hp, activeIds, activeToks)
          finally:
            release(ctx[].lock)
          for j in 0 ..< activeIds.len:
            emittedPerSlot[j] = @[nt[j]]
          stepMs = gMs
        else:
          let deltaCutoff = max(6.0'f32, maxDeltaCutoff)
          acquire(ctx[].lock)
          let (argmaxIds, cands, gMs) = try:
            forwardDecodeBatchCandidatesTimed(ctx[].engine, hp, activeIds, activeToks,
                                              deltaCutoff, needCands)
          finally:
            release(ctx[].lock)
          stepMs = gMs
          for j, slId in activeIds:
            let s = int(slId)
            let tok = if isGreedy(slots[s].job.sampling):
              argmaxIds[j]
            else:
              let params = slots[s].job.sampling
              var lcands = newSeqOfCap[LogitCandidate](cands[j].len)
              for pair in cands[j]:
                var v = pair[1]
                if (params.presencePenalty != 0.0'f32 or params.repeatPenalty != 1.0'f32) and
                   slots[s].seenCounts.getOrDefault(pair[0]) > 0:
                  if params.repeatPenalty != 1.0'f32 and params.repeatPenalty > 0.0'f32:
                    if v > 0.0'f32:
                      v = v / params.repeatPenalty
                    else:
                      v = v * params.repeatPenalty
                  if params.presencePenalty != 0.0'f32:
                    v -= params.presencePenalty
                lcands.add(LogitCandidate(id: pair[0], logit: v, prob: 0.0'f32))
              let dist = buildSampleDistributionFromCands(lcands, params)
              sampleFromDistribution(dist, slots[s].rng)
            emittedPerSlot[j] = @[tok]

        for j, slId in activeIds:
          let s = int(slId)
          slots[s].gpuMs += stepMs
          if didMtpStep and draftPerSlot[j] > 0:
            inc slots[s].mtpSteps
            slots[s].mtpDrafts += draftPerSlot[j]
            slots[s].mtpAccepted += accPerSlot[j]
          var hitStop = false
          var hitLen = false
          for nt in emittedPerSlot[j]:
            slots[s].curToken = nt
            slots[s].generated.add(nt)
            if not didMtpStep:
              slots[s].seenCounts[nt] = slots[s].seenCounts.getOrDefault(nt) + 1
            if nt in ctx[].vocab.stopTokenIds:
              hitStop = true
              break
            if slots[s].generated.len >= slots[s].maxGen:
              hitLen = true
              break
          if hitStop or hitLen:
            emitSlotDelta(ctx[].vocab, slots[s], flushAll = true)
            let genText = ctx[].vocab.detokenize(slots[s].generated)
            let job = slots[s].job
            let res = GenerateResult(
              text: genText,
              promptTokens: job.promptTokens.len,
              cachedPromptTokens: slots[s].cachedPromptTokens,
              completionTokens: slots[s].generated.len,
              reasoningTokens: countReasoningTokens(ctx[].vocab, slots[s].generated, job.startedInThink),
              totalTokens: job.promptTokens.len + slots[s].generated.len,
              prefillMs: slots[s].prefillMs,
              elapsedMs: (epochTime() - slots[s].tStart) * 1000.0,
              gpuMs: slots[s].gpuMs,
              finishReason: if hitStop: "stop" else: "length",
              mtpSteps: slots[s].mtpSteps,
              mtpDrafts: slots[s].mtpDrafts,
              mtpAccepted: slots[s].mtpAccepted,
            )
            slots[s].inUse = false
            slots[s].job = nil
            inc slotUseTick
            slotLastUsedTick[s] = slotUseTick
            finishJob(job, res)
          else:
            emitSlotDelta(ctx[].vocab, slots[s], flushAll = false)
      except CatchableError as e:
        for slId in activeIds:
          let s = int(slId)
          let job = slots[s].job
          slots[s].inUse = false
          slots[s].job = nil
          finishJob(job, GenerateResult(), errMsg = e.msg)

proc schedulerWorker(sched: ptr BatchSchedulerObj) {.thread.} =
  ## Dedicated GPU worker thread entry point for continuous-batching inference.
  {.cast(gcsafe).}:
    schedulerWorkerBody(sched)

proc startBatchScheduler*(ctx: ptr InferenceContext, maxSlots: int, mtpDrafts = 0): BatchScheduler =
  ## Start the background continuous-batching GPU worker thread for up to `maxSlots` slots.
  result = cast[BatchScheduler](allocShared0(sizeof(BatchSchedulerObj)))
  result[].ctx = ctx
  result[].maxSlots = clamp(maxSlots, 1, 8)
  result[].mtpDrafts = max(mtpDrafts, 0)
  initLock(result[].queueLock)
  initCond(result[].queueCond)
  result[].running = true
  result[].aborting.store(false, moRelaxed)
  createThread(result[].worker, schedulerWorker, result)

proc stopBatchScheduler*(sched: BatchScheduler, abortActive = false) =
  ## Stop the continuous-batching GPU worker thread (draining by default, or aborting in-flight jobs immediately when abortActive=true).
  if sched == nil:
    return
  if abortActive:
    sched[].aborting.store(true, moRelease)
  acquire(sched[].queueLock)
  sched[].running = false
  signal(sched[].queueCond)
  release(sched[].queueLock)
  joinThread(sched[].worker)
  deinitCond(sched[].queueCond)
  deinitLock(sched[].queueLock)
  deallocShared(sched)

proc generateTurnsBatched*(sched: BatchScheduler, turns: seq[ChatTurn], maxTokens: int,
                           sampling: SamplingParams = defaultSamplingParams(),
                           chatOpts: ChatFormatOptions = ChatFormatOptions(),
                           loraReq: BatchLoraReq = BatchLoraReq(),
                           onToken: TokenCallback = nil,
                           isCancelled: CancelCallback = nil): GenerateResult =
  ## Submit a chat generation request to the continuous-batching scheduler and stream deltas as they arrive.
  if isCancelled != nil and isCancelled():
    return GenerateResult(text: "", finishReason: "cancelled")
  var promptTokens: seq[int32]
  when UseHippoEngine:
    var vision: VisionPromptInput
    if turnsHaveImages(turns):
      acquire(sched[].ctx[].lock)
      try:
        let prep = prepareMultimodalPrompt(sched[].ctx[], turns, chatOpts)
        promptTokens = prep.tokens
        vision = prep.vision
      finally:
        release(sched[].ctx[].lock)
    else:
      promptTokens = encodeChatTokens(sched[].ctx[].vocab, turns, chatOpts)
  else:
    promptTokens = encodeChatTokens(sched[].ctx[].vocab, turns, chatOpts)
  let ckptSplits = findCheckpointSplits(sched[].ctx[].vocab, promptTokens)
  # Stack-owned BatchJobObj avoids cross-thread ORC cycle-collector refcounting
  # (BatchJobObj contains a closure callback); worker only ever sees a raw ptr
  # and this frame does not return until jobObj.done is signaled under jobObj.lock.
  var jobObj = BatchJobObj(
    promptTokens: promptTokens,
    checkpointSplits: ckptSplits,
    maxTokens: maxTokens,
    startedInThink: promptStartsInThink(sched[].ctx[].vocab, chatOpts),
    sampling: sampling,
    loraReq: loraReq,
    enqueuedAt: epochTime(),
    affinitySkips: 0,
    isCancelled: isCancelled,
    done: false,
  )
  when UseHippoEngine:
    jobObj.vision = vision
  initLock(jobObj.lock)
  initCond(jobObj.cond)
  defer:
    deinitCond(jobObj.cond)
    deinitLock(jobObj.lock)

  let job: BatchJob = addr jobObj
  acquire(sched[].queueLock)
  if not sched[].running:
    release(sched[].queueLock)
    return GenerateResult(text: "", promptTokens: promptTokens.len,
                          totalTokens: promptTokens.len, finishReason: "cancelled")
  sched[].pending.add(job)
  signal(sched[].queueCond)
  release(sched[].queueLock)

  var cbErr: ref CatchableError = nil
  while true:
    acquire(jobObj.lock)
    while jobObj.deltas.len == 0 and not jobObj.done:
      wait(jobObj.cond, jobObj.lock)
    var localDeltas: seq[string]
    if jobObj.deltas.len > 0:
      localDeltas = move(jobObj.deltas)
    let isDone = jobObj.done
    release(jobObj.lock)

    if cbErr == nil and onToken != nil and not jobObj.cancelled.load(moAcquire):
      try:
        for d in localDeltas:
          onToken(d)
          if isCancelled != nil and isCancelled():
            jobObj.cancelled.store(true, moRelease)
            break
      except CatchableError as e:
        cbErr = e
        jobObj.cancelled.store(true, moRelease)
    elif isCancelled != nil and isCancelled():
      jobObj.cancelled.store(true, moRelease)
    if isDone:
      break

  if cbErr != nil:
    raise cbErr
  if jobObj.errMsg.len > 0:
    raise newException(ValueError, jobObj.errMsg)
  jobObj.result

proc swapLoraBatched*(sched: BatchScheduler, loraReq: BatchLoraReq) =
  ## Drain active batch slots on the GPU worker and apply a runtime LoRA load/unload safely.
  var jobObj = BatchJobObj(
    loraOnly: true,
    loraReq: loraReq,
    done: false,
  )
  initLock(jobObj.lock)
  initCond(jobObj.cond)
  defer:
    deinitCond(jobObj.cond)
    deinitLock(jobObj.lock)

  let job: BatchJob = addr jobObj
  acquire(sched[].queueLock)
  if not sched[].running:
    release(sched[].queueLock)
    raise newException(ValueError, "server shutting down")
  sched[].pending.add(job)
  signal(sched[].queueCond)
  release(sched[].queueLock)

  acquire(jobObj.lock)
  while not jobObj.done:
    wait(jobObj.cond, jobObj.lock)
  let err = jobObj.errMsg
  release(jobObj.lock)

  if err.len > 0:
    raise newException(ValueError, err)
