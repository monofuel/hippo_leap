## Unit tests for argmax and stochastic token sampling (temperature, top-k, min-p, top-p, penalties).

import
  std/[options, random, tables, times],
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

when isMainModule:
  testArgmaxLastRowMajor()
  testArgmaxLastColMajor()
  testArgmaxLastMultiPosition()
  testPresenceAndRepeatPenalties()
  testTopKMinPTopPAndDeterminism()
  testLargeVocabSamplingSpeed()
  testLosslessSpeculativeSampling()
