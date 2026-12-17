## Shared inference helpers for token sampling and prompt encoding.

import
  std/[algorithm, math, options, random, strutils, tables],
  ./[tokenizer, tensor]

type
  SamplingParams* = object
    temperature*: float32
    topP*: float32
    topK*: int
    minP*: float32
    presencePenalty*: float32
    repeatPenalty*: float32
    seed*: Option[int64]

  SamplingOverrides* = object
    hasTemperature*: bool
    hasTopP*: bool
    hasTopK*: bool
    hasMinP*: bool
    hasPresencePenalty*: bool
    hasRepeatPenalty*: bool
    hasSeed*: bool

  LogitCandidate* = object
    id*: int32
    logit*: float32
    prob*: float32

const
  MinNegLogProbWindow = 20.0'f32
  Qwen4ThinkTemp = 1.0'f32
  Qwen4ThinkTopP = 0.95'f32
  Qwen4ThinkTopK = 20
  Qwen4ThinkMinP = 0.0'f32
  Qwen4ThinkPresencePenalty = 0.0'f32
  Qwen4ThinkRepeatPenalty = 1.0'f32
  Qwen4NoThinkTemp = 0.7'f32
  Qwen4NoThinkTopP = 0.80'f32
  Qwen4NoThinkTopK = 20
  Qwen4NoThinkMinP = 0.0'f32
  Qwen4NoThinkPresencePenalty = 1.5'f32
  Qwen4NoThinkRepeatPenalty = 1.0'f32

proc defaultSamplingParams*(): SamplingParams =
  ## Return default greedy sampling parameters matching deterministic inference.
  SamplingParams(
    temperature: 0.0'f32,
    topP: 1.0'f32,
    topK: 0,
    minP: 0.0'f32,
    presencePenalty: 0.0'f32,
    repeatPenalty: 1.0'f32,
    seed: none(int64),
  )

proc defaultQwen4SamplingParams*(thinkingEnabled: bool): SamplingParams =
  ## Return official Qwen4 recommended sampling defaults for thinking or non-thinking mode.
  if thinkingEnabled:
    SamplingParams(
      temperature: Qwen4ThinkTemp,
      topP: Qwen4ThinkTopP,
      topK: Qwen4ThinkTopK,
      minP: Qwen4ThinkMinP,
      presencePenalty: Qwen4ThinkPresencePenalty,
      repeatPenalty: Qwen4ThinkRepeatPenalty,
      seed: none(int64),
    )
  else:
    SamplingParams(
      temperature: Qwen4NoThinkTemp,
      topP: Qwen4NoThinkTopP,
      topK: Qwen4NoThinkTopK,
      minP: Qwen4NoThinkMinP,
      presencePenalty: Qwen4NoThinkPresencePenalty,
      repeatPenalty: Qwen4NoThinkRepeatPenalty,
      seed: none(int64),
    )

proc resolveSamplingParams*(parsed: SamplingParams, overrides: SamplingOverrides,
                            arch: string, thinkingEnabled: bool): SamplingParams =
  ## Resolve architecture-aware sampling defaults while preserving every explicit client override.
  let isQwen4 = arch.toLowerAscii().startsWith("qwen4")
  result = if isQwen4: defaultQwen4SamplingParams(thinkingEnabled) else: defaultSamplingParams()
  if overrides.hasTemperature:
    result.temperature = parsed.temperature
  if overrides.hasTopP:
    result.topP = parsed.topP
  if overrides.hasTopK:
    result.topK = parsed.topK
  if overrides.hasMinP:
    result.minP = parsed.minP
  if overrides.hasPresencePenalty:
    result.presencePenalty = parsed.presencePenalty
  if overrides.hasRepeatPenalty:
    result.repeatPenalty = parsed.repeatPenalty
  if overrides.hasSeed:
    result.seed = parsed.seed

proc isGreedy*(p: SamplingParams): bool =
  ## Return true when sampling reduces to pure argmax with no temperature or repetition penalties.
  p.temperature <= 0.0'f32 and p.presencePenalty == 0.0'f32 and p.repeatPenalty == 1.0'f32

proc formatSamplingLog*(resolved: SamplingParams, overrides: SamplingOverrides,
                        arch: string, thinkingEnabled: bool): string =
  ## Format effective sampling parameters with (cli) vs (def) source tags for request diagnostics.
  template srcTag(flag: bool): string =
    if flag: "cli" else: "def"
  result = "arch=" & arch &
    " think=" & $thinkingEnabled &
    " temp=" & formatFloat(resolved.temperature, ffDecimal, 2) & "(" & srcTag(overrides.hasTemperature) & ")" &
    " top_p=" & formatFloat(resolved.topP, ffDecimal, 2) & "(" & srcTag(overrides.hasTopP) & ")" &
    " top_k=" & $resolved.topK & "(" & srcTag(overrides.hasTopK) & ")" &
    " min_p=" & formatFloat(resolved.minP, ffDecimal, 2) & "(" & srcTag(overrides.hasMinP) & ")" &
    " pres_pen=" & formatFloat(resolved.presencePenalty, ffDecimal, 2) & "(" & srcTag(overrides.hasPresencePenalty) & ")" &
    " rep_pen=" & formatFloat(resolved.repeatPenalty, ffDecimal, 2) & "(" & srcTag(overrides.hasRepeatPenalty) & ")"
  if resolved.seed.isSome:
    result.add(" seed=" & $resolved.seed.get & "(" & srcTag(overrides.hasSeed) & ")")

proc argmaxLast*(logits: Tensor, nVocab: int): int32 =
  ## Return the best token ID from the final logits position.
  if logits.shape.len != 2:
    raise newException(ValueError, "logits must be 2D")
  if logits.shape[0] == nVocab:
    let seqLen = logits.shape[1]
    let col = seqLen - 1
    var bestIdx = 0
    var bestVal = logits.data[col]
    for i in 1 ..< nVocab:
      let v = logits.data[i * seqLen + col]
      if v > bestVal:
        bestVal = v
        bestIdx = i
    return int32(bestIdx)
  if logits.shape[1] == nVocab:
    let seqLen = logits.shape[0]
    let base = (seqLen - 1) * nVocab
    var bestIdx = 0
    var bestVal = logits.data[base]
    for i in 1 ..< nVocab:
      let v = logits.data[base + i]
      if v > bestVal:
        bestVal = v
        bestIdx = i
    return int32(bestIdx)
  raise newException(ValueError, "logits shape mismatch for vocab")

proc extractLastLogits*(logits: Tensor, nVocab: int, dst: var seq[float32]) =
  ## Copy the final token's logits vector [nVocab] from a 2D logits tensor into dst.
  if logits.shape.len != 2:
    raise newException(ValueError, "logits must be 2D")
  dst.setLen(nVocab)
  if logits.shape[0] == nVocab:
    let seqLen = logits.shape[1]
    let col = seqLen - 1
    for i in 0 ..< nVocab:
      dst[i] = logits.data[i * seqLen + col]
    return
  if logits.shape[1] == nVocab:
    let seqLen = logits.shape[0]
    let base = (seqLen - 1) * nVocab
    for i in 0 ..< nVocab:
      dst[i] = logits.data[base + i]
    return
  raise newException(ValueError, "logits shape mismatch for vocab")

proc computeLogitDeltaCutoff*(params: SamplingParams): float32 =
  ## Return the maximum distance below maxLogit that can survive min-p / log-prob truncation.
  if params.temperature <= 0.0'f32:
    return max(0.0'f32, params.presencePenalty)
  var delta = MinNegLogProbWindow * params.temperature
  if params.minP > 0.0'f32 and params.minP < 1.0'f32:
    let minPDelta = -params.temperature * ln(params.minP)
    if minPDelta < delta:
      delta = minPDelta
  delta

proc buildSampleDistributionFromCands*(cands: var seq[LogitCandidate],
                                       params: SamplingParams,
                                       overrideSumProb = 0.0'f64): seq[LogitCandidate] =
  ## Sort, apply top-k, temperature softmax, and top-p filtering to pre-filtered candidates,
  ## returning normalized probabilities summing to 1.0.
  if cands.len == 0:
    return @[]
  if params.temperature <= 0.0'f32 or cands.len == 1:
    var best = cands[0]
    for i in 1 ..< cands.len:
      let c = cands[i]
      if c.logit > best.logit or (c.logit == best.logit and c.id < best.id):
        best = c
    best.prob = 1.0'f32
    return @[best]

  let needSort = params.topK > 0 or (params.topP > 0.0'f32 and params.topP < 1.0'f32)
  if needSort:
    # When a CPU fallback produces thousands of candidates for a small top-k, keep only the exact top-k
    # in O(N log K) via a min-heap before sorting instead of O(N log N) over the full vocabulary.
    if params.topK > 0 and cands.len > max(256, params.topK * 4):
      let k = params.topK
      var heap = newSeqOfCap[LogitCandidate](k)
      template worse(a, b: LogitCandidate): bool =
        a.logit < b.logit or (a.logit == b.logit and a.id > b.id)
      template siftDown(pos0: int) =
        var p = pos0
        while true:
          let l = 2 * p + 1
          if l >= heap.len:
            break
          var s = l
          let r = l + 1
          if r < heap.len and worse(heap[r], heap[l]):
            s = r
          if worse(heap[s], heap[p]):
            swap(heap[p], heap[s])
            p = s
          else:
            break
      for i in 0 ..< k:
        heap.add(cands[i])
      for i in countdown((k div 2) - 1, 0):
        siftDown(i)
      for i in k ..< cands.len:
        let c = cands[i]
        if worse(heap[0], c):
          heap[0] = c
          siftDown(0)
      cands = heap

    cands.sort(proc(a, b: LogitCandidate): int =
      if a.logit > b.logit: -1
      elif a.logit < b.logit: 1
      else: cmp(a.id, b.id)
    )
    if params.topK > 0 and cands.len > params.topK:
      cands.setLen(params.topK)

  var maxVal = cands[0].logit
  if not needSort:
    for i in 1 ..< cands.len:
      if cands[i].logit > maxVal:
        maxVal = cands[i].logit
  let invTemp = 1.0'f32 / params.temperature
  var sumProb = 0.0'f64
  for i in 0 ..< cands.len:
    let p = exp(float64((cands[i].logit - maxVal) * invTemp))
    cands[i].prob = float32(p)
    sumProb += p

  if sumProb <= 0.0:
    cands[0].prob = 1.0'f32
    return @[cands[0]]

  let denomProb = if overrideSumProb > sumProb: overrideSumProb else: sumProb
  let invSum = 1.0 / denomProb
  if params.topP > 0.0'f32 and params.topP < 1.0'f32:
    var cumProb = 0.0
    var keepCount = cands.len
    for i in 0 ..< cands.len:
      cumProb += float64(cands[i].prob) * invSum
      if cumProb >= float64(params.topP):
        keepCount = i + 1
        break
    if keepCount < 1:
      keepCount = 1
    cands.setLen(keepCount)

  var finalSum = 0.0
  for i in 0 ..< cands.len:
    finalSum += float64(cands[i].prob)
  let invFinal = if finalSum > 0.0: 1.0 / finalSum else: 1.0
  for i in 0 ..< cands.len:
    cands[i].prob = float32(float64(cands[i].prob) * invFinal)
  cands

proc buildSampleDistribution*(logits: var openArray[float32], seenCounts: Table[int32, int],
                              params: SamplingParams): seq[LogitCandidate] =
  ## Apply penalties, min-p, top-k, top-p, and temperature to logits in place and return a normalized distribution.
  let nVocab = logits.len
  if nVocab == 0:
    raise newException(ValueError, "empty logits vector")

  if params.presencePenalty != 0.0'f32 or params.repeatPenalty != 1.0'f32:
    for tokId, count in seenCounts.pairs:
      if count <= 0:
        continue
      let idx = int(tokId)
      if idx < 0 or idx >= nVocab:
        continue
      var val = logits[idx]
      if params.repeatPenalty != 1.0'f32 and params.repeatPenalty > 0.0'f32:
        if val > 0.0'f32:
          val = val / params.repeatPenalty
        else:
          val = val * params.repeatPenalty
      if params.presencePenalty != 0.0'f32:
        val -= params.presencePenalty
      logits[idx] = val

  var maxIdx = 0
  var maxVal = logits[0]
  for i in 1 ..< nVocab:
    if logits[i] > maxVal:
      maxVal = logits[i]
      maxIdx = i

  if params.temperature <= 0.0'f32:
    return @[LogitCandidate(id: int32(maxIdx), logit: maxVal, prob: 1.0'f32)]

  let cutoff = maxVal - computeLogitDeltaCutoff(params)
  var cands = newSeqOfCap[LogitCandidate](256)
  for i in 0 ..< nVocab:
    let v = logits[i]
    if v >= cutoff:
      cands.add(LogitCandidate(id: int32(i), logit: v, prob: 0.0'f32))
  buildSampleDistributionFromCands(cands, params)

proc sampleFromDistribution*(dist: openArray[LogitCandidate], rng: var Rand): int32 =
  ## Draw one token ID from a normalized candidate distribution.
  if dist.len == 0:
    raise newException(ValueError, "empty candidate distribution")
  if dist.len == 1:
    return dist[0].id
  var total = 0.0'f64
  for c in dist:
    total += float64(c.prob)
  let target = rng.rand(total)
  var acc = 0.0'f64
  for c in dist:
    acc += float64(c.prob)
    if acc >= target:
      return c.id
  dist[^1].id

proc lookupDistProb(dist: openArray[LogitCandidate], id: int32): float64 =
  ## Return probability of token id in a sparse candidate distribution (0 if absent).
  for c in dist:
    if c.id == id:
      return float64(c.prob)
  0.0'f64

proc speculativeSampleStep*(draftTok: int32, draftDist, targetDist: openArray[LogitCandidate],
                            rng: var Rand): tuple[accepted: bool, token: int32] =
  ## Lossless speculative rejection sampling (Leviathan et al. 2023):
  ## accepts draftTok with prob min(1, p/q); otherwise resamples from norm(max(0, p - q)).
  let pDraft = lookupDistProb(targetDist, draftTok)
  let qDraft = lookupDistProb(draftDist, draftTok)
  if qDraft > 0.0'f64 and pDraft > 0.0'f64:
    if pDraft >= qDraft or rng.rand(1.0) * qDraft < pDraft:
      return (true, draftTok)

  # Rejected: build residual distribution r(v) = max(0, p(v) - q(v)) over target support.
  var resSum = 0.0'f64
  var residual = newSeqOfCap[LogitCandidate](targetDist.len)
  if draftDist.len > 32 and targetDist.len > 32:
    var draftProbMap = initTable[int32, float64](nextPowerOfTwo(draftDist.len * 2))
    for dc in draftDist:
      draftProbMap[dc.id] = float64(dc.prob)
    for tc in targetDist:
      let diff = float64(tc.prob) - draftProbMap.getOrDefault(tc.id)
      if diff > 0.0'f64:
        residual.add(LogitCandidate(id: tc.id, logit: tc.logit, prob: float32(diff)))
        resSum += diff
  else:
    for tc in targetDist:
      let diff = float64(tc.prob) - lookupDistProb(draftDist, tc.id)
      if diff > 0.0'f64:
        residual.add(LogitCandidate(id: tc.id, logit: tc.logit, prob: float32(diff)))
        resSum += diff

  if resSum > 0.0'f64 and residual.len > 0:
    return (false, sampleFromDistribution(residual, rng))
  (false, sampleFromDistribution(targetDist, rng))

proc sampleFromLogits*(logits: var openArray[float32], seenCounts: Table[int32, int],
                       params: SamplingParams, rng: var Rand): int32 =
  ## Apply penalties, top-k, min-p, top-p, and temperature sampling to a logits vector in place.
  let dist = buildSampleDistribution(logits, seenCounts, params)
  sampleFromDistribution(dist, rng)

proc encodeChatTokens*(vocab: Vocab, turns: seq[ChatTurn],
                       opts: ChatFormatOptions = ChatFormatOptions()): seq[int32] =
  ## Format multi-turn chat messages and tokenize them with special token handling.
  let fullPrompt = formatChatMessages(vocab, turns, opts)
  let hasTemplate = vocab.chatTemplate.len > 0 and (
    vocab.chatTemplate.contains("<|start_header_id|>") or
    vocab.chatTemplate.contains("<|im_start|>") or
    (vocab.chatTemplate.contains("<|user|>") and vocab.chatTemplate.contains("<|assistant|>"))
  )
  result = tokenizeWithSpecial(vocab, fullPrompt, addSpecial = not hasTemplate)

proc encodePromptTokens*(vocab: Vocab, userText: string,
                         opts: ChatFormatOptions = ChatFormatOptions()): seq[int32] =
  ## Format chat input and tokenize it with special token handling.
  let fullPrompt = formatChatPrompt(vocab, userText, opts)
  let useSpecial = fullPrompt != userText
  result = tokenizeWithSpecial(vocab, fullPrompt, addSpecial = not useSpecial)
