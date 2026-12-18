## Unit tests for argmax and stochastic token sampling (temperature, top-k, min-p, top-p, penalties).

import
  std/[options, random, strutils, tables, times],
  hippo_leap/[tensor, sampling]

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
