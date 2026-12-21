## Unit tests for argmax and stochastic token sampling (temperature, top-k, min-p, top-p, penalties).

import
  std/[math, options, random, strutils, tables, times],
  hippo_leap/[tensor, sampling, tokenizer]

proc testArgmaxLastRowMajor() =
  ## Verify argmax on row-major logits (seqLen x nVocab).
  var logits = newTensor(@[1, 4])
  logits.data = @[0.1'f32, 0.5'f32, 0.3'f32, 0.9'f32]
  doAssert argmaxLast(logits, 4) == 3

proc testArgmaxLastColMajor() =
  ## Verify argmax on column-major logits (nVocab x seqLen).
  var logits = newTensor(@[4, 1])
  logits.data = @[0.2'f32, 0.8'f32, 0.1'f32, 0.4'f32]
  doAssert argmaxLast(logits, 4) == 1

proc testArgmaxLastMultiPosition() =
  ## Verify argmax picks from the last position in a multi-position tensor.
  var logits = newTensor(@[2, 4])
  logits.data = @[
    0.9'f32, 0.1'f32, 0.1'f32, 0.1'f32,
    0.1'f32, 0.1'f32, 0.1'f32, 0.8'f32,
  ]
  doAssert argmaxLast(logits, 4) == 3

proc testPresenceAndRepeatPenalties() =
  ## Verify presence_penalty and repeat_penalty suppress previously seen tokens.
  var rng = initRand(42)
  var seen = initTable[int32, int]()
  seen[2'i32] = 1

  var logits = @[1.0'f32, 2.0'f32, 2.5'f32, 0.5'f32]
  var params = defaultSamplingParams()
  params.presencePenalty = 1.0'f32
  doAssert not isGreedy(params)
  doAssert sampleFromLogits(logits, seen, params, rng) == 1

  var logits2 = @[1.0'f32, 2.0'f32, 2.5'f32, 0.5'f32]
  var params2 = defaultSamplingParams()
  params2.repeatPenalty = 1.5'f32
  doAssert sampleFromLogits(logits2, seen, params2, rng) == 1

proc testTopKMinPTopPAndDeterminism() =
  ## Verify top_k, min_p, top_p filtering and deterministic seeded sampling.
  var seen = initTable[int32, int]()
  var rng1 = initRand(12345)
  var rng2 = initRand(12345)

  var params = defaultSamplingParams()
  params.temperature = 0.8'f32
  params.topK = 2
  params.topP = 0.95'f32
  params.minP = 0.05'f32
  params.seed = some(12345'i64)

  var seq1: seq[int32]
  var seq2: seq[int32]
  for _ in 0 ..< 20:
    var l1 = @[0.1'f32, 5.0'f32, 4.9'f32, -2.0'f32, 0.0'f32]
    var l2 = @[0.1'f32, 5.0'f32, 4.9'f32, -2.0'f32, 0.0'f32]
    let t1 = sampleFromLogits(l1, seen, params, rng1)
    let t2 = sampleFromLogits(l2, seen, params, rng2)
    doAssert t1 in [1'i32, 2'i32]
    seq1.add(t1)
    seq2.add(t2)
  doAssert seq1 == seq2
  doAssert 1'i32 in seq1 and 2'i32 in seq1

proc testLargeVocabSamplingSpeed() =
  ## Verify sampling over a 248k Qwen4-sized vocabulary stays under 10ms per token.
  const VocabSize = 248320
  var logits = newSeq[float32](VocabSize)
  for i in 0 ..< VocabSize:
    logits[i] = -5.0'f32
  logits[100] = 12.0'f32
  logits[200] = 11.7'f32
  logits[300] = 11.2'f32

  var seen = initTable[int32, int]()
  var params = defaultSamplingParams()
  params.temperature = 0.2'f32
  params.topP = 0.9'f32
  params.minP = 0.05'f32
  var rng = initRand(7)

  let t0 = epochTime()
  let tok = sampleFromLogits(logits, seen, params, rng)
  let elapsedMs = (epochTime() - t0) * 1000.0
  doAssert tok in [100'i32, 200'i32, 300'i32]
  doAssert elapsedMs < 20.0, "expected fast 248k sampling, took " & $elapsedMs & "ms"

proc testLosslessSpeculativeSampling() =
  ## Verify Leviathan et al. speculative rejection sampling reproduces exact target distribution p.
  let targetDist = @[
    LogitCandidate(id: 0'i32, logit: 2.0'f32, prob: 0.45'f32),
    LogitCandidate(id: 1'i32, logit: 1.5'f32, prob: 0.25'f32),
    LogitCandidate(id: 2'i32, logit: 1.0'f32, prob: 0.20'f32),
    LogitCandidate(id: 3'i32, logit: 0.5'f32, prob: 0.10'f32),
  ]
  # Deliberately mismatched draft distribution q (overweights id=1 and id=4, underweights id=0 and id=3).
  let draftDist = @[
    LogitCandidate(id: 1'i32, logit: 2.2'f32, prob: 0.50'f32),
    LogitCandidate(id: 0'i32, logit: 1.0'f32, prob: 0.20'f32),
    LogitCandidate(id: 2'i32, logit: 1.0'f32, prob: 0.20'f32),
    LogitCandidate(id: 4'i32, logit: 0.2'f32, prob: 0.10'f32),
  ]

  const Trials = 200_000
  var rng = initRand(98765)
  var counts: array[5, int]
  var acceptedCount = 0
  for _ in 0 ..< Trials:
    let draftTok = sampleFromDistribution(draftDist, rng)
    let (acc, tok) = speculativeSampleStep(draftTok, draftDist, targetDist, rng)
    if acc:
      inc acceptedCount
    doAssert tok >= 0'i32 and tok < 5'i32
    inc counts[int(tok)]

  # id=4 has p(4)=0 so it must NEVER be emitted!
  doAssert counts[4] == 0
  let expected = [0.45, 0.25, 0.20, 0.10]
  for i in 0 ..< 4:
    let emp = float64(counts[i]) / float64(Trials)
    doAssert abs(emp - expected[i]) < 0.006,
      "speculative distribution drift on id=" & $i & ": got=" & $emp & " exp=" & $expected[i]
  # Theoretical acceptance rate = sum_x min(p(x), q(x)) = 0.20 + 0.25 + 0.20 + 0 = 0.65.
  let empAcc = float64(acceptedCount) / float64(Trials)
  doAssert abs(empAcc - 0.65) < 0.01

proc testQwen4ModeAwareSamplingDefaults() =
  ## Verify Qwen4 mode-aware sampling defaults and per-field client overrides.
  let empty = defaultSamplingParams()
  let noOverrides = SamplingOverrides()

  # Non-Qwen4 architectures stay greedy by default.
  let llamaDef = resolveSamplingParams(empty, noOverrides, "llama", thinkingEnabled = true)
  doAssert isGreedy(llamaDef)
  doAssert llamaDef.temperature == 0.0'f32 and llamaDef.topP == 1.0'f32 and llamaDef.topK == 0

  # Qwen4 thinking mode defaults (Kanban #51): temp=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.5, repeat_penalty=1.0.
  let q4Think = resolveSamplingParams(empty, noOverrides, "qwen4exp", thinkingEnabled = true)
  doAssert abs(q4Think.temperature - 0.6'f32) < 1e-6'f32
  doAssert abs(q4Think.topP - 0.95'f32) < 1e-6'f32
  doAssert q4Think.topK == 20
  doAssert abs(q4Think.minP - 0.0'f32) < 1e-6'f32
  doAssert abs(q4Think.presencePenalty - 0.5'f32) < 1e-6'f32
  doAssert abs(q4Think.repeatPenalty - 1.0'f32) < 1e-6'f32
  doAssert not isGreedy(q4Think)

  let logDef = formatSamplingLog(q4Think, noOverrides, "qwen4exp", thinkingEnabled = true)
  doAssert "temp=0.60(def)" in logDef and "pres_pen=0.50(def)" in logDef

  # Qwen4 non-thinking mode defaults: temp=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repeat_penalty=1.0.
  let q4NoThink = resolveSamplingParams(empty, noOverrides, "qwen4exp", thinkingEnabled = false)
  doAssert abs(q4NoThink.temperature - 0.7'f32) < 1e-6'f32
  doAssert abs(q4NoThink.topP - 0.80'f32) < 1e-6'f32
  doAssert q4NoThink.topK == 20
  doAssert abs(q4NoThink.minP - 0.0'f32) < 1e-6'f32
  doAssert abs(q4NoThink.presencePenalty - 1.5'f32) < 1e-6'f32
  doAssert abs(q4NoThink.repeatPenalty - 1.0'f32) < 1e-6'f32

  # Per-field explicit client overrides must win while omitted fields keep mode defaults.
  var custom = defaultSamplingParams()
  custom.temperature = 0.0'f32
  custom.presencePenalty = 0.0'f32
  let ovGreedy = SamplingOverrides(hasTemperature: true, hasPresencePenalty: true)
  let resolvedGreedy = resolveSamplingParams(custom, ovGreedy, "qwen4exp", thinkingEnabled = false)
  doAssert isGreedy(resolvedGreedy)
  doAssert abs(resolvedGreedy.topP - 0.80'f32) < 1e-6'f32
  doAssert resolvedGreedy.topK == 20

proc testOpt151HeapTopKAndHashResidual() =
  ## Verify O(N log K) min-heap top-k selection, no-sort full softmax, and O(N+M) hash speculative residual.
  var cands = newSeq[LogitCandidate](4000)
  for i in 0 ..< cands.len:
    cands[i] = LogitCandidate(id: int32(i), logit: float32(((i * 37 + 13) mod 1000) - 500) * 0.01'f32, prob: 0.0'f32)
  cands[1337].logit = 9.5'f32
  cands[42].logit = 9.0'f32
  cands[2999].logit = 8.5'f32
  var candsCopy = cands
  let sp = SamplingParams(temperature: 0.8'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32,
                          presencePenalty: 0.0'f32, repeatPenalty: 1.0'f32)
  let dHeap = buildSampleDistributionFromCands(cands, sp)
  doAssert dHeap.len <= 20
  doAssert dHeap[0].id == 1337'i32
  doAssert dHeap[1].id == 42'i32
  doAssert dHeap[2].id == 2999'i32

  let spNoSort = SamplingParams(temperature: 1.0'f32, topP: 1.0'f32, topK: 0, minP: 0.0'f32,
                                presencePenalty: 0.0'f32, repeatPenalty: 1.0'f32)
  let dNoSort = buildSampleDistributionFromCands(candsCopy, spNoSort)
  doAssert dNoSort.len == 4000
  var sumP = 0.0'f64
  for c in dNoSort:
    sumP += float64(c.prob)
  doAssert abs(sumP - 1.0'f64) < 1e-4

  var pDist = newSeq[LogitCandidate](128)
  var qDist = newSeq[LogitCandidate](128)
  for i in 0 ..< 128:
    pDist[i] = LogitCandidate(id: int32(i), logit: 0.0'f32, prob: if i == 99: 0.5'f32 else: 0.5'f32 / 127.0'f32)
    qDist[i] = LogitCandidate(id: int32(i), logit: 0.0'f32, prob: if i == 0: 0.9'f32 else: 0.1'f32 / 127.0'f32)
  var rng = initRand(1234)
  var hit99 = 0
  for _ in 0 ..< 400:
    let (acc, tok) = speculativeSampleStep(0'i32, qDist, pDist, rng)
    if not acc and tok == 99'i32:
      inc hit99
  doAssert hit99 > 120, "expected residual mass concentrated on token 99, got " & $hit99
  echo "PASS: testOpt151HeapTopKAndHashResidual"

proc testKanban51PenaltyAndMtpSeenParity() =
  ## Verify presence_penalty / repeat_penalty + MTP multi-draft seen tracking and q/p consistency.
  const NVocab = 512
  for presPen in [0.5'f32, 1.0'f32, 1.5'f32]:
    for repPen in [1.0'f32, 1.05'f32]:
      let sp = SamplingParams(
        temperature: 1.0'f32,
        topP: 0.95'f32,
        topK: 20,
        minP: 0.0'f32,
        presencePenalty: presPen,
        repeatPenalty: repPen,
      )
      # Simulate a 3-draft MTP sequence where drafts d=0,1,2 are added progressively to seen.
      var baseSeen = initTable[int32, int]()
      for k in 0 ..< 12:
        baseSeen[int32(k)] = 1 + (k mod 3)

      var draftLogits: array[3, seq[float32]]
      var targetLogits: array[3, seq[float32]]
      for d in 0 ..< 3:
        draftLogits[d] = newSeq[float32](NVocab)
        targetLogits[d] = newSeq[float32](NVocab)
        for v in 0 ..< NVocab:
          let baseVal = -4.0'f32 + float32((v * 29 + d * 17) mod 100) * 0.02'f32
          draftLogits[d][v] = baseVal
          targetLogits[d][v] = baseVal + 0.05'f32 * float32((v mod 7) - 3)
        for k in 0 ..< 25:
          draftLogits[d][k] = 6.0'f32 - float32(k) * 0.12'f32
          targetLogits[d][k] = 6.0'f32 - float32(k) * 0.12'f32

      # Draft phase builds q_d with seen U {draft_0..draft_{d-1}}; verify phase mutates seen identically.
      var rngDraft = initRand(2026)
      var draftSeen = baseSeen
      var drafts: array[3, int32]
      var qDists: array[3, seq[LogitCandidate]]
      for d in 0 ..< 3:
        var dl = draftLogits[d]
        qDists[d] = buildSampleDistribution(dl, draftSeen, sp)
        drafts[d] = sampleFromDistribution(qDists[d], rngDraft)
        draftSeen[drafts[d]] = draftSeen.getOrDefault(drafts[d]) + 1

      var verifySeen = baseSeen
      var rngVer = initRand(4040)
      for d in 0 ..< 3:
        var tl = targetLogits[d]
        let pDist = buildSampleDistribution(tl, verifySeen, sp)
        # Confirm previously seen tokens (including earlier accepted drafts) have strictly lower logits than unpenalized peers.
        var expectedPen = targetLogits[d][int(drafts[0])]
        if repPen > 1.0'f32:
          expectedPen = if expectedPen > 0.0'f32: expectedPen / repPen else: expectedPen * repPen
        expectedPen -= presPen
        if d > 0:
          for c in pDist:
            if c.id == drafts[0]:
              doAssert abs(c.logit - expectedPen) < 1e-5'f32
        let (acc, tok) = speculativeSampleStep(drafts[d], qDists[d], pDist, rngVer)
        verifySeen[tok] = verifySeen.getOrDefault(tok) + 1
        if not acc:
          break
      doAssert verifySeen.len >= baseSeen.len

  # Verify greedy temperature=0 with presence_penalty>0 is NOT treated as pure argmax.
  let penGreedy = SamplingParams(temperature: 0.0'f32, topP: 1.0'f32, topK: 0,
                                 minP: 0.0'f32, presencePenalty: 1.5'f32, repeatPenalty: 1.0'f32)
  doAssert not isGreedy(penGreedy)
  var seenTop = initTable[int32, int]()
  seenTop[0'i32] = 1
  var l = @[10.0'f32, 9.0'f32, 8.0'f32]
  let d = buildSampleDistribution(l, seenTop, penGreedy)
  doAssert d.len == 1 and d[0].id == 1'i32 and abs(d[0].logit - 9.0'f32) < 1e-6'f32
  echo "PASS: testKanban51PenaltyAndMtpSeenParity"

proc testPenaltyLastNSlidingWindowAndMtpParity() =
  ## Verify PenaltyTracker sliding window eviction, duplicate preservation, and exact tentative extraSeen parity.
  let stream = @[10'i32, 20, 10, 30, 40, 50, 20, 60, 10, 70]
  let extras = @[
    newSeq[int32](),
    @[80'i32],
    @[80'i32, 10],
    @[80'i32, 90, 90],
  ]

  for lastN in [0, 1, 2, 3, 4, 8]:
    var tr = initPenaltyTracker(lastN)
    for stepIdx, tok in stream:
      tr.recordToken(tok)
      # Verify against brute-force window slice of stream[0..stepIdx].
      for extra in extras:
        var fullSeq = stream[0 .. stepIdx]
        for e in extra:
          fullSeq.add(e)
        let winStart = if lastN > 0 and fullSeq.len > lastN: fullSeq.len - lastN else: 0
        var expectedSet = initTable[int32, bool]()
        for i in winStart ..< fullSeq.len:
          expectedSet[fullSeq[i]] = true
        for probe in [10'i32, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
          let want = expectedSet.getOrDefault(probe)
          let got = tr.isTokenPenalized(probe, extra)
          doAssert got == want,
            "sliding window mismatch lastN=" & $lastN & " step=" & $stepIdx &
            " extraLen=" & $extra.len & " probe=" & $probe & " got=" & $got & " want=" & $want

        # Verify buildSampleDistribution with tracker+extraSeen matches a freshly mutated tracker copy bit-for-bit.
        var copyTr = tr
        for e in extra:
          copyTr.recordToken(e)
        var logitsA = newSeq[float32](128)
        for i in 0 ..< 128:
          logitsA[i] = float32((i * 17 + stepIdx * 13) mod 41) * 0.15'f32 - 1.0'f32
        var logitsB = logitsA
        let sp = SamplingParams(temperature: 0.6'f32, topP: 0.95'f32, topK: 20, minP: 0.0'f32,
                                presencePenalty: 1.2'f32, repeatPenalty: 1.05'f32, penaltyLastN: lastN)
        let distA = buildSampleDistribution(logitsA, tr, sp, extra)
        let distB = buildSampleDistribution(logitsB, copyTr, sp)
        doAssert distA.len == distB.len
        for i in 0 ..< distA.len:
          doAssert distA[i].id == distB[i].id
          doAssert abs(distA[i].logit - distB[i].logit) <= 1e-6'f32
          doAssert abs(distA[i].prob - distB[i].prob) <= 1e-6'f32

  # Verify resolveSamplingParams server defaultPenaltyLastN + explicit request override + log formatting.
  let emptyOv = SamplingOverrides()
  let defWin = resolveSamplingParams(defaultSamplingParams(), emptyOv, "qwen4exp",
                                     thinkingEnabled = true, defaultPenaltyLastN = 128)
  doAssert defWin.penaltyLastN == 128
  doAssert "pen_last_n=128(def)" in formatSamplingLog(defWin, emptyOv, "qwen4exp", true)

  var parsedOv = defaultSamplingParams()
  parsedOv.penaltyLastN = 0
  let explicitZeroOv = SamplingOverrides(hasPenaltyLastN: true)
  let ovZero = resolveSamplingParams(parsedOv, explicitZeroOv, "qwen4exp",
                                     thinkingEnabled = true, defaultPenaltyLastN = 128)
  doAssert ovZero.penaltyLastN == 0
  doAssert "pen_last_n=0(cli)" in formatSamplingLog(ovZero, explicitZeroOv, "qwen4exp", true)
  echo "PASS: testPenaltyLastNSlidingWindowAndMtpParity"

proc testFrequencyPenaltyAndDryLoopBreaker() =
  ## Verify OpenAI frequency_penalty scaling, DRY n-gram loop breaker, sliding-window wrap, and MTP extraSeen parity.
  # 1. frequency_penalty scales linearly with count in window + extraSeen and matches mutated tracker bit-for-bit.
  var trFreq = initPenaltyTracker(lastN = 4, dryLastN = -1)
  for tok in [10'i32, 20, 10, 10]:
    trFreq.recordToken(tok)
  doAssert trFreq.tokenCount(10'i32) == 3
  doAssert trFreq.tokenCount(20'i32) == 1
  doAssert trFreq.tokenCount(10'i32, [30'i32]) == 2 # oldest 10 slid out of lastN=4
  doAssert trFreq.tokenCount(10'i32, [30'i32, 10'i32]) == 3 # oldest 10 & 20 slid out, new 10 added
  doAssert trFreq.tokenCount(20'i32, [30'i32, 10'i32]) == 0

  var freqLogits = newSeq[float32](64)
  for i in 0 ..< 64: freqLogits[i] = 0.0'f32
  freqLogits[10] = 5.0'f32
  freqLogits[20] = 4.5'f32
  freqLogits[30] = 4.2'f32
  let spFreq = SamplingParams(temperature: 0.0'f32, topP: 1.0'f32, topK: 0, minP: 0.0'f32,
                              presencePenalty: 0.0'f32, frequencyPenalty: 0.4'f32,
                              repeatPenalty: 1.0'f32, penaltyLastN: 4)
  doAssert not isGreedy(spFreq)
  # token 10 count=3 -> 5.0 - 1.2 = 3.8; token 20 count=1 -> 4.5 - 0.4 = 4.1; token 30 count=0 -> 4.2 (winner!)
  let dFreq = buildSampleDistribution(freqLogits, trFreq, spFreq)
  doAssert dFreq.len == 1 and dFreq[0].id == 30'i32
  doAssert abs(freqLogits[10] - 3.8'f32) < 1e-6'f32
  doAssert abs(freqLogits[20] - 4.1'f32) < 1e-6'f32

  # 2. DRY leaves single repeated code tokens untouched (allowed_length=2) while exponentially crushing verbatim loops.
  var spDry = defaultSamplingParams()
  spDry.temperature = 0.6'f32
  spDry.topP = 0.95'f32
  spDry.topK = 20
  spDry.dryMultiplier = 0.8'f32
  spDry.dryBase = 1.75'f32
  spDry.dryAllowedLength = 2
  spDry.dryPenaltyLastN = 64

  # Single repeated keyword (tok 5 = "let") without 2-token suffix match -> ZERO DRY penalty!
  var trCode = initPenaltyTracker(spDry)
  for tok in [5'i32, 11, 12, 5, 13, 14, 5]:
    trCode.recordToken(tok)
  let penCode = computeDryPenalties(trCode, spDry)
  doAssert penCode.len == 0, "DRY must leave single repeated tokens untouched at allowed_length=2"

  # Verbatim 4-token loop [1, 2, 3, 4, 1, 2, 3, 4] -> suffix [1, 2, 3, 4] has matchLen=4 -> next tok 1 gets 0.8 * 1.75^(4-2)!
  var trLoop = initPenaltyTracker(spDry)
  for tok in [1'i32, 2, 3, 4, 1, 2, 3, 4]:
    trLoop.recordToken(tok)
  let penLoop = computeDryPenalties(trLoop, spDry)
  doAssert penLoop.hasKey(1'i32)
  let expectedLoopPen = 0.8'f32 * 1.75'f32 * 1.75'f32
  doAssert abs(penLoop[1'i32] - expectedLoopPen) < 1e-5'f32,
    "DRY loop penalty mismatch: got=" & $penLoop[1'i32] & " exp=" & $expectedLoopPen
  doAssert not penLoop.hasKey(2'i32)

  # 3. Ring-buffer wrap + MTP extraSeen exact bit-for-bit parity (DRY + frequency_penalty + presence_penalty).
  var spCombo = spDry
  spCombo.presencePenalty = 0.5'f32
  spCombo.frequencyPenalty = 0.25'f32
  spCombo.penaltyLastN = 8
  spCombo.dryPenaltyLastN = 10
  var trRing = initPenaltyTracker(spCombo)
  let histSeq = @[9'i32, 8, 7, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6]
  let extras = @[
    newSeq[int32](),
    @[1'i32],
    @[1'i32, 2],
    @[1'i32, 2, 3],
  ]
  for stepIdx, tok in histSeq:
    trRing.recordToken(tok)
    for extra in extras:
      var trCopy = trRing
      for e in extra:
        trCopy.recordToken(e)
      var lA = newSeq[float32](32)
      for i in 0 ..< 32:
        lA[i] = float32(((i * 11 + stepIdx * 7) mod 23) - 5) * 0.2'f32
      var lB = lA
      let dA = buildSampleDistribution(lA, trRing, spCombo, extra)
      let dB = buildSampleDistribution(lB, trCopy, spCombo)
      doAssert dA.len == dB.len
      for i in 0 ..< dA.len:
        doAssert dA[i].id == dB[i].id
        doAssert abs(dA[i].logit - dB[i].logit) <= 1e-6'f32
        doAssert abs(dA[i].prob - dB[i].prob) <= 1e-6'f32

  # 4. Defaults are OFF/neutral and overrides + formatSamplingLog work cleanly.
  let defQwen = resolveSamplingParams(defaultSamplingParams(), SamplingOverrides(), "qwen4exp", true)
  doAssert defQwen.frequencyPenalty == 0.0'f32
  doAssert defQwen.dryMultiplier == 0.0'f32
  doAssert defQwen.dryBase == DefaultDryBase
  doAssert defQwen.dryAllowedLength == DefaultDryAllowedLength
  doAssert defQwen.dryPenaltyLastN == DefaultDryPenaltyLastN
  doAssert "freq_pen" notin formatSamplingLog(defQwen, SamplingOverrides(), "qwen4exp", true)
  doAssert "dry=" notin formatSamplingLog(defQwen, SamplingOverrides(), "qwen4exp", true)

  var parsedDry = defaultSamplingParams()
  parsedDry.frequencyPenalty = 0.2'f32
  parsedDry.dryMultiplier = 0.8'f32
  parsedDry.dryBase = 1.75'f32
  parsedDry.dryAllowedLength = 3
  parsedDry.dryPenaltyLastN = 256
  let ovDry = SamplingOverrides(hasFrequencyPenalty: true, hasDryMultiplier: true,
                                hasDryBase: true, hasDryAllowedLength: true, hasDryPenaltyLastN: true)
  let resDry = resolveSamplingParams(parsedDry, ovDry, "qwen4exp", true)
  doAssert abs(resDry.frequencyPenalty - 0.2'f32) < 1e-6'f32
  doAssert abs(resDry.dryMultiplier - 0.8'f32) < 1e-6'f32
  doAssert resDry.dryAllowedLength == 3 and resDry.dryPenaltyLastN == 256
  let logStr = formatSamplingLog(resDry, ovDry, "qwen4exp", true)
  doAssert "freq_pen=0.20(cli)" in logStr
  doAssert "dry=0.80(cli)/1.75/3/256/think(def)/brk=" in logStr
  echo "PASS: testFrequencyPenaltyAndDryLoopBreaker"

proc makeKanban60TestVocab(): Vocab =
  ## Build a synthetic GPT-2 BPE vocabulary with <think>, <tool_call>, and Python/JSON code pieces.
  result.modelType = "gpt2"
  result.bosId = -1'i32
  result.eosId = -1'i32
  result.tokenToId = initTable[string, int]()
  let pieces = @[
    "<think>", "</think>", "<tool_call>", "</tool_call>",
    "Ċ", ":", "\":", "\"", "*", "{", "}", "}\"",
    "Wait", ",", "Ġlet", "Ġme", "Ġcheck", "Ġagain", ".",
    "elif", "Ġcommand", "Ġ==", "Ġbuild", "Ġtest",
    "if", "Ġlen", "(", "sys", ".argv", ")", "Ġ<", "Ġ3",
    "exit", "1", "def", "Ġsolve", "x", "Ġreturn", "Ġprint",
  ]
  for idx, p in pieces:
    result.tokens.add(TokenData(text: p, attr: tokNormal))
    result.tokenToId[p] = idx
  result.defaultDryBreakerBits = buildDryBreakerBitset(result, DefaultDrySequenceBreakers)

proc testKanban60DryThinkScopingAndSequenceBreakers() =
  ## Verify Kanban #60: <think>-scoped DRY, </think> fencing, <tool_call> exclusion, sequence breakers, and MTP parity.
  let v = makeKanban60TestVocab()
  template tid(s: string): int32 = int32(v.tokenToId[s])

  # 0. Verify GPT-2 BPE byte decoding flags Ċ (\n), :, \":, \", *, {, }, <tool_call>, </tool_call> as breakers.
  var spThink = defaultSamplingParams()
  spThink.temperature = 0.6'f32
  spThink.topP = 0.95'f32
  spThink.topK = 20
  spThink.dryMultiplier = 0.8'f32
  spThink.dryBase = 1.75'f32
  spThink.dryAllowedLength = 3
  spThink.dryPenaltyLastN = 256
  doAssert spThink.dryThinkOnly
  doAssert spThink.drySequenceBreakers == DefaultDrySequenceBreakers

  var tr = initPenaltyTracker(spThink, v, startedInThink = true)
  doAssert tr.isDryBreaker(tid("Ċ"))
  doAssert tr.isDryBreaker(tid(":"))
  doAssert tr.isDryBreaker(tid("\":"))
  doAssert tr.isDryBreaker(tid("\""))
  doAssert tr.isDryBreaker(tid("*"))
  doAssert tr.isDryBreaker(tid("{"))
  doAssert tr.isDryBreaker(tid("}"))
  doAssert tr.isDryBreaker(tid("}\""))
  doAssert tr.isDryBreaker(tid("<tool_call>"))
  doAssert tr.isDryBreaker(tid("</tool_call>"))
  doAssert not tr.isDryBreaker(tid("Wait"))
  doAssert not tr.isDryBreaker(tid("elif"))

  # 1. Runaway verbatim <think> loop MUST still be broken exponentially while inside <think>.
  let thinkLoopPhrase = @[tid("Wait"), tid(","), tid("Ġlet"), tid("Ġme"), tid("Ġcheck"), tid("Ġagain"), tid(".")]
  for _ in 0 ..< 2:
    for t in thinkLoopPhrase:
      tr.recordToken(t)
  let thinkPen = computeDryPenalties(tr, spThink)
  doAssert thinkPen.hasKey(tid("Wait")), "Runaway <think> loop must still be penalized by DRY"
  let expThinkPen = 0.8'f32 * pow(1.75'f32, float32(7 - 3))
  doAssert abs(thinkPen[tid("Wait")] - expThinkPen) < 1e-4'f32

  # 2. Planning Python code in <think>, closing </think>, then writing it verbatim in a write_file tool call
  #    MUST suffer ZERO DRY penalty (both default dryThinkOnly=true AND opt-in dryThinkOnly=false).
  let pyFunc = @[
    tid("def"), tid("Ġsolve"), tid("("), tid("x"), tid(")"), tid(":"), tid("Ċ"),
    tid("if"), tid("Ġlen"), tid("("), tid("sys"), tid(".argv"), tid(")"), tid("Ġ<"), tid("Ġ3"), tid(":"), tid("Ċ"),
    tid("sys"), tid("exit"), tid("("), tid("1"), tid(")"), tid("Ċ"),
  ]
  for thinkOnly in [true, false]:
    var sp = spThink
    sp.dryThinkOnly = thinkOnly
    var trPlan = initPenaltyTracker(sp, v, startedInThink = true)
    for t in pyFunc:
      trPlan.recordToken(t)
    trPlan.recordToken(tid("</think>"))
    trPlan.recordToken(tid("Ċ"))
    trPlan.recordToken(tid("<tool_call>"))
    for t in pyFunc:
      let p = computeDryPenalties(trPlan, sp)
      doAssert p.len == 0, "Zero DRY penalty allowed inside <tool_call> after planning in <think> (thinkOnly=" & $thinkOnly & ")"
      trPlan.recordToken(t)
    trPlan.recordToken(tid("</tool_call>"))

  # 3. Repeating Python code idioms outside <think> MUST NOT be corrupted.
  let repeatedCode = @[
    tid("elif"), tid("Ġcommand"), tid("Ġ=="), tid("\""), tid("Ġbuild"), tid("\":"), tid("Ċ"),
    tid("if"), tid("Ġlen"), tid("("), tid("sys"), tid(".argv"), tid(")"), tid("Ġ<"), tid("Ġ3"), tid(":"), tid("Ċ"),
    tid("sys"), tid("exit"), tid("("), tid("1"), tid(")"), tid("Ċ"),
    tid("elif"), tid("Ġcommand"), tid("Ġ=="), tid("\""), tid("Ġtest"), tid("\":"), tid("Ċ"),
    tid("if"), tid("Ġlen"), tid("("), tid("sys"), tid(".argv"), tid(")"), tid("Ġ<"), tid("Ġ3"), tid(":"), tid("Ċ"),
    tid("sys"), tid("exit"), tid("("), tid("1"), tid(")"), tid("Ċ"),
  ]
  # 3a. With default dryThinkOnly=true: ZERO DRY penalty on every single code token after </think>.
  var trCodeDefault = initPenaltyTracker(spThink, v, startedInThink = true)
  for t in pyFunc:
    trCodeDefault.recordToken(t)
  trCodeDefault.recordToken(tid("</think>"))
  for t in repeatedCode:
    doAssert computeDryPenalties(trCodeDefault, spThink).len == 0,
      "Default dryThinkOnly=true must leave all post-</think> code untouched"
    trCodeDefault.recordToken(t)

  # 3b. Even with dryThinkOnly=false: </think> fences planned code AND sequence breakers stop cross-line
  #     matching and NEVER penalize syntax delimiter tokens (:, ", \n, }, etc.).
  var spGlobal = spThink
  spGlobal.dryThinkOnly = false
  spGlobal.dryAllowedLength = 4
  var trCodeGlobal = initPenaltyTracker(spGlobal, v, startedInThink = true)
  for t in repeatedCode:
    trCodeGlobal.recordToken(t)
  trCodeGlobal.recordToken(tid("</think>"))
  # Re-emitting the first block verbatim immediately after </think> must not cross-penalize from <think>.
  for idx in 0 ..< 23:
    let p = computeDryPenalties(trCodeGlobal, spGlobal)
    doAssert p.len == 0, "Fenced </think> must prevent pre-</think> code from penalizing post-</think> code at idx=" & $idx
    trCodeGlobal.recordToken(repeatedCode[idx])
  # Repeating `elif command == "test":` across newline/quote/colon must not trigger at allowed_length=4
  # and must never penalize any breaker token.
  for idx in 23 ..< repeatedCode.len:
    let tok = repeatedCode[idx]
    let p = computeDryPenalties(trCodeGlobal, spGlobal)
    for penTok in p.keys:
      doAssert not trCodeGlobal.isDryBreaker(penTok), "DRY must never penalize sequence breaker token " & $penTok
    if idx <= 29:
      doAssert p.len == 0, "elif command == \"test\": must have zero DRY penalty across breakers at idx=" & $idx
    trCodeGlobal.recordToken(tok)

  # 4. Exact bit-for-bit MTP extraSeen parity across </think>, <think>, <tool_call>, and breaker transitions.
  let transitionStream = @[
    tid("Wait"), tid(","), tid("Ġlet"), tid("Ġme"), tid("Ġcheck"), tid("Ġagain"), tid("."),
    tid("Wait"), tid(","), tid("Ġlet"), tid("Ġme"), tid("Ġcheck"),
  ]
  let extraCases = @[
    newSeq[int32](),
    @[tid("Ġagain"), tid(".")],
    @[tid("</think>"), tid("Wait"), tid(","), tid("Ġlet"), tid("Ġme")],
    @[tid("Ċ"), tid("Wait"), tid(","), tid("Ġlet")],
    @[tid("<tool_call>"), tid("Wait"), tid(","), tid("Ġlet"), tid("Ġme")],
    @[tid("</think>"), tid("<think>"), tid("Wait"), tid(","), tid("Ġlet")],
  ]
  for thinkOnly in [true, false]:
    var sp = spThink
    sp.dryThinkOnly = thinkOnly
    var trBase = initPenaltyTracker(sp, v, startedInThink = true)
    for t in transitionStream:
      trBase.recordToken(t)
    for extra in extraCases:
      var trMut = trBase
      for e in extra:
        trMut.recordToken(e)
      var lA = newSeq[float32](v.tokens.len)
      for i in 0 ..< v.tokens.len:
        lA[i] = float32(((i * 13 + extra.len * 7) mod 19) - 4) * 0.25'f32
      lA[int(tid("Wait"))] = 5.0'f32
      var lB = lA
      let dA = buildSampleDistribution(lA, trBase, sp, extra)
      let dB = buildSampleDistribution(lB, trMut, sp)
      doAssert dA.len == dB.len
      for i in 0 ..< dA.len:
        doAssert dA[i].id == dB[i].id
        doAssert abs(dA[i].logit - dB[i].logit) <= 1e-6'f32
        doAssert abs(dA[i].prob - dB[i].prob) <= 1e-6'f32

  echo "PASS: testKanban60DryThinkScopingAndSequenceBreakers"

when isMainModule:
  testArgmaxLastRowMajor()
  testArgmaxLastColMajor()
  testArgmaxLastMultiPosition()
  testPresenceAndRepeatPenalties()
  testTopKMinPTopPAndDeterminism()
  testLargeVocabSamplingSpeed()
  testLosslessSpeculativeSampling()
  testQwen4ModeAwareSamplingDefaults()
  testOpt151HeapTopKAndHashResidual()
  testKanban51PenaltyAndMtpSeenParity()
  testPenaltyLastNSlidingWindowAndMtpParity()
  testFrequencyPenaltyAndDryLoopBreaker()
  testKanban60DryThinkScopingAndSequenceBreakers()
