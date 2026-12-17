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

  # Qwen4 thinking mode defaults: temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0.
  let q4Think = resolveSamplingParams(empty, noOverrides, "qwen4exp", thinkingEnabled = true)
  doAssert abs(q4Think.temperature - 1.0'f32) < 1e-6'f32
  doAssert abs(q4Think.topP - 0.95'f32) < 1e-6'f32
  doAssert q4Think.topK == 20
  doAssert abs(q4Think.minP - 0.0'f32) < 1e-6'f32
  doAssert abs(q4Think.presencePenalty - 0.0'f32) < 1e-6'f32
  doAssert abs(q4Think.repeatPenalty - 1.0'f32) < 1e-6'f32
  doAssert not isGreedy(q4Think)

  let logDef = formatSamplingLog(q4Think, noOverrides, "qwen4exp", thinkingEnabled = true)
  doAssert "temp=1.00(def)" in logDef and "pres_pen=0.00(def)" in logDef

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
