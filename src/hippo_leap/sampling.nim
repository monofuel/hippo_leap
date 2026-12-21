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
    frequencyPenalty*: float32
    repeatPenalty*: float32
    penaltyLastN*: int
    dryMultiplier*: float32
    dryBase*: float32
    dryAllowedLength*: int
    dryPenaltyLastN*: int
    dryThinkOnly*: bool
    drySequenceBreakers*: seq[string]
    seed*: Option[int64]

  SamplingOverrides* = object
    hasTemperature*: bool
    hasTopP*: bool
    hasTopK*: bool
    hasMinP*: bool
    hasPresencePenalty*: bool
    hasFrequencyPenalty*: bool
    hasRepeatPenalty*: bool
    hasPenaltyLastN*: bool
    hasDryMultiplier*: bool
    hasDryBase*: bool
    hasDryAllowedLength*: bool
    hasDryPenaltyLastN*: bool
    hasDryThinkOnly*: bool
    hasDrySequenceBreakers*: bool
    hasSeed*: bool

  PenaltyTracker* = object
    counts*: Table[int32, int]
    history*: seq[int32]
    head*: int
    lastN*: int
    dryHistory*: seq[int32]
    dryHead*: int
    dryLastN*: int
    dryBreakerBits*: seq[uint64]
    hasThinkOpen*: bool
    thinkOpenId*: int32
    hasThinkClose*: bool
    thinkCloseId*: int32
    hasToolCallOpen*: bool
    toolCallOpenId*: int32
    hasToolCallClose*: bool
    toolCallCloseId*: int32
    inThink*: bool
    inToolCall*: bool

  LogitCandidate* = object
    id*: int32
    logit*: float32
    prob*: float32

const
  MinNegLogProbWindow = 20.0'f32
  DefaultDryBase* = 1.75'f32
  DefaultDryAllowedLength* = 2
  DefaultDryPenaltyLastN* = 512
  DefaultDryThinkOnly* = true
  DryMaxExponent = 32
  Qwen4ThinkTemp = 0.6'f32
  Qwen4ThinkTopP = 0.95'f32
  Qwen4ThinkTopK = 20
  Qwen4ThinkMinP = 0.0'f32
  Qwen4ThinkPresencePenalty = 0.5'f32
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
    frequencyPenalty: 0.0'f32,
    repeatPenalty: 1.0'f32,
    dryMultiplier: 0.0'f32,
    dryBase: DefaultDryBase,
    dryAllowedLength: DefaultDryAllowedLength,
    dryPenaltyLastN: DefaultDryPenaltyLastN,
    dryThinkOnly: DefaultDryThinkOnly,
    drySequenceBreakers: DefaultDrySequenceBreakers,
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
      frequencyPenalty: 0.0'f32,
      repeatPenalty: Qwen4ThinkRepeatPenalty,
      dryMultiplier: 0.0'f32,
      dryBase: DefaultDryBase,
      dryAllowedLength: DefaultDryAllowedLength,
      dryPenaltyLastN: DefaultDryPenaltyLastN,
      dryThinkOnly: DefaultDryThinkOnly,
      drySequenceBreakers: DefaultDrySequenceBreakers,
      seed: none(int64),
    )
  else:
    SamplingParams(
      temperature: Qwen4NoThinkTemp,
      topP: Qwen4NoThinkTopP,
      topK: Qwen4NoThinkTopK,
      minP: Qwen4NoThinkMinP,
      presencePenalty: Qwen4NoThinkPresencePenalty,
      frequencyPenalty: 0.0'f32,
      repeatPenalty: Qwen4NoThinkRepeatPenalty,
      dryMultiplier: 0.0'f32,
      dryBase: DefaultDryBase,
      dryAllowedLength: DefaultDryAllowedLength,
      dryPenaltyLastN: DefaultDryPenaltyLastN,
      dryThinkOnly: DefaultDryThinkOnly,
      drySequenceBreakers: DefaultDrySequenceBreakers,
      seed: none(int64),
    )

proc resolveSamplingParams*(parsed: SamplingParams, overrides: SamplingOverrides,
                            arch: string, thinkingEnabled: bool,
                            defaultPenaltyLastN = 0): SamplingParams =
  ## Resolve architecture-aware sampling defaults while preserving every explicit client override.
  let isQwen4 = arch.toLowerAscii().startsWith("qwen4")
  result = if isQwen4: defaultQwen4SamplingParams(thinkingEnabled) else: defaultSamplingParams()
  result.penaltyLastN = max(0, defaultPenaltyLastN)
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
  if overrides.hasFrequencyPenalty:
    result.frequencyPenalty = parsed.frequencyPenalty
  if overrides.hasRepeatPenalty:
    result.repeatPenalty = parsed.repeatPenalty
  if overrides.hasPenaltyLastN:
    result.penaltyLastN = max(0, parsed.penaltyLastN)
  if overrides.hasDryMultiplier:
    result.dryMultiplier = max(0.0'f32, parsed.dryMultiplier)
  if overrides.hasDryBase:
    result.dryBase = max(1.0'f32, parsed.dryBase)
  if overrides.hasDryAllowedLength:
    result.dryAllowedLength = max(1, parsed.dryAllowedLength)
  if overrides.hasDryPenaltyLastN:
    result.dryPenaltyLastN = max(0, parsed.dryPenaltyLastN)
  if overrides.hasDryThinkOnly:
    result.dryThinkOnly = parsed.dryThinkOnly
  if overrides.hasDrySequenceBreakers:
    result.drySequenceBreakers = parsed.drySequenceBreakers
  if overrides.hasSeed:
    result.seed = parsed.seed

proc initPenaltyTracker*(lastN = 0, dryLastN = -1): PenaltyTracker =
  ## Create a token penalty tracker (lastN == 0 tracks full history; dryLastN < 0 disables DRY history).
  PenaltyTracker(
    counts: initTable[int32, int](),
    history: @[],
    head: 0,
    lastN: max(0, lastN),
    dryHistory: @[],
    dryHead: 0,
    dryLastN: dryLastN,
  )

proc initPenaltyTracker*(params: SamplingParams): PenaltyTracker =
  ## Create a token penalty tracker configured for params (zero DRY overhead when dryMultiplier <= 0).
  let dryN = if params.dryMultiplier > 0.0'f32: max(0, params.dryPenaltyLastN) else: -1
  initPenaltyTracker(lastN = params.penaltyLastN, dryLastN = dryN)

proc initPenaltyTracker*(params: SamplingParams, vocab: Vocab,
                         startedInThink = false): PenaltyTracker =
  ## Create a token penalty tracker with vocab-aware <think>/<tool_call> span tracking and DRY sequence breakers.
  result = initPenaltyTracker(params)
  if params.dryMultiplier <= 0.0'f32:
    return
  if vocab.tokenToId.hasKey("<think>"):
    result.hasThinkOpen = true
    result.thinkOpenId = int32(vocab.tokenToId["<think>"])
  if vocab.tokenToId.hasKey("</think>"):
    result.hasThinkClose = true
    result.thinkCloseId = int32(vocab.tokenToId["</think>"])
  if vocab.tokenToId.hasKey("<tool_call>"):
    result.hasToolCallOpen = true
    result.toolCallOpenId = int32(vocab.tokenToId["<tool_call>"])
  if vocab.tokenToId.hasKey("</tool_call>"):
    result.hasToolCallClose = true
    result.toolCallCloseId = int32(vocab.tokenToId["</tool_call>"])
  result.inThink = startedInThink and (result.hasThinkOpen or result.hasThinkClose)
  result.inToolCall = false
  if params.drySequenceBreakers.len > 0:
    if params.drySequenceBreakers == DefaultDrySequenceBreakers and vocab.defaultDryBreakerBits.len > 0:
      result.dryBreakerBits = vocab.defaultDryBreakerBits
    else:
      result.dryBreakerBits = buildDryBreakerBitset(vocab, params.drySequenceBreakers)

proc isDryBreaker*(tracker: PenaltyTracker, tok: int32): bool {.inline.} =
  ## Return true when tok is a configured DRY sequence breaker or span delimiter token.
  if (tracker.hasThinkOpen and tok == tracker.thinkOpenId) or
     (tracker.hasThinkClose and tok == tracker.thinkCloseId) or
     (tracker.hasToolCallOpen and tok == tracker.toolCallOpenId) or
     (tracker.hasToolCallClose and tok == tracker.toolCallCloseId):
    return true
  let idx = int(tok)
  if idx < 0:
    return false
  let wordIdx = idx shr 6
  if wordIdx >= tracker.dryBreakerBits.len:
    return false
  (tracker.dryBreakerBits[wordIdx] and (1'u64 shl (idx and 63))) != 0'u64

proc isDrySpanBoundary(tracker: PenaltyTracker, tok: int32): bool {.inline.} =
  ## Return true when tok transitions between <think>, final text, or <tool_call> spans.
  (tracker.hasThinkOpen and tok == tracker.thinkOpenId) or
  (tracker.hasThinkClose and tok == tracker.thinkCloseId) or
  (tracker.hasToolCallOpen and tok == tracker.toolCallOpenId) or
  (tracker.hasToolCallClose and tok == tracker.toolCallCloseId)

proc recordToken*(tracker: var PenaltyTracker, tok: int32) {.inline.} =
  ## Record one generated token into the penalty tracker, span state, and optional DRY ring buffer.
  tracker.counts[tok] = tracker.counts.getOrDefault(tok) + 1
  if tracker.lastN > 0:
    if tracker.history.len < tracker.lastN:
      tracker.history.add(tok)
    else:
      let oldTok = tracker.history[tracker.head]
      tracker.history[tracker.head] = tok
      tracker.head = (tracker.head + 1) mod tracker.lastN
      let prev = tracker.counts.getOrDefault(oldTok)
      if prev <= 1:
        tracker.counts.del(oldTok)
      else:
        tracker.counts[oldTok] = prev - 1
  if tracker.dryLastN >= 0:
    if tracker.hasThinkClose and tok == tracker.thinkCloseId:
      tracker.inThink = false
    elif tracker.hasThinkOpen and tok == tracker.thinkOpenId:
      tracker.inThink = true
    if tracker.hasToolCallClose and tok == tracker.toolCallCloseId:
      tracker.inToolCall = false
    elif tracker.hasToolCallOpen and tok == tracker.toolCallOpenId:
      tracker.inToolCall = true
    if tracker.dryLastN == 0:
      tracker.dryHistory.add(tok)
    elif tracker.dryHistory.len < tracker.dryLastN:
      tracker.dryHistory.add(tok)
    else:
      tracker.dryHistory[tracker.dryHead] = tok
      tracker.dryHead = (tracker.dryHead + 1) mod tracker.dryLastN

proc tokenCount*(tracker: PenaltyTracker, tok: int32,
                 extraSeen: openArray[int32] = []): int {.inline.} =
  ## Return the exact occurrence count of tok in the effective penalty window after tentatively appending extraSeen.
  if extraSeen.len == 0:
    return tracker.counts.getOrDefault(tok)
  if tracker.lastN <= 0:
    result = tracker.counts.getOrDefault(tok)
    for e in extraSeen:
      if e == tok:
        inc result
    return result
  if extraSeen.len >= tracker.lastN:
    let startIdx = extraSeen.len - tracker.lastN
    for i in startIdx ..< extraSeen.len:
      if extraSeen[i] == tok:
        inc result
    return result
  result = tracker.counts.getOrDefault(tok)
  let dropCount = tracker.history.len + extraSeen.len - tracker.lastN
  if dropCount > 0 and result > 0:
    for di in 0 ..< dropCount:
      if tracker.history[(tracker.head + di) mod tracker.lastN] == tok:
        dec result
        if result <= 0:
          result = 0
          break
  for e in extraSeen:
    if e == tok:
      inc result

proc isTokenPenalized*(tracker: PenaltyTracker, tok: int32,
                       extraSeen: openArray[int32] = []): bool {.inline.} =
  ## Return true when tok is present in the effective penalty window after tentatively appending extraSeen.
  tokenCount(tracker, tok, extraSeen) > 0

proc computeDryPenalties*(tracker: PenaltyTracker, params: SamplingParams,
                          extraSeen: openArray[int32] = []): Table[int32, float32] =
  ## Compute DRY (Don't Repeat Yourself) n-gram repetition penalties for candidate next tokens.
  ## Respects <think> scoping (dryThinkOnly), <tool_call> exclusion, span fencing on </think>, and sequence breakers.
  if params.dryMultiplier <= 0.0'f32:
    return
  var effInThink = tracker.inThink
  var effInToolCall = tracker.inToolCall
  for e in extraSeen:
    if tracker.hasThinkClose and e == tracker.thinkCloseId:
      effInThink = false
    elif tracker.hasThinkOpen and e == tracker.thinkOpenId:
      effInThink = true
    if tracker.hasToolCallClose and e == tracker.toolCallCloseId:
      effInToolCall = false
    elif tracker.hasToolCallOpen and e == tracker.toolCallOpenId:
      effInToolCall = true
  if effInToolCall:
    return
  if params.dryThinkOnly and (tracker.hasThinkOpen or tracker.hasThinkClose) and (not effInThink):
    return

  let allowLen = max(1, params.dryAllowedLength)
  let histLen = tracker.dryHistory.len
  let totalAvail = histLen + extraSeen.len
  if totalAvail < allowLen + 1:
    return
  let limit = if params.dryPenaltyLastN > 0: min(totalAvail, params.dryPenaltyLastN) else: totalAvail
  if limit < allowLen + 1:
    return

  var seqToks = newSeq[int32](limit)
  let skipTotal = totalAvail - limit
  var writeIdx = 0
  if skipTotal < histLen:
    let startHist = skipTotal
    let baseHead = if tracker.dryLastN > 0 and histLen == tracker.dryLastN: tracker.dryHead else: 0
    for i in startHist ..< histLen:
      let ringIdx = if baseHead > 0: (baseHead + i) mod tracker.dryLastN else: i
      seqToks[writeIdx] = tracker.dryHistory[ringIdx]
      inc writeIdx
    for e in extraSeen:
      seqToks[writeIdx] = e
      inc writeIdx
  else:
    let startExtra = skipTotal - histLen
    for i in startExtra ..< extraSeen.len:
      seqToks[writeIdx] = extraSeen[i]
      inc writeIdx

  let n = seqToks.len
  let lastTok = seqToks[n - 1]
  if isDryBreaker(tracker, lastTok):
    return

  var spanStart = 0
  for idx in countdown(n - 1, 0):
    if isDrySpanBoundary(tracker, seqToks[idx]):
      spanStart = idx + 1
      break
  if n - spanStart < allowLen + 1:
    return

  var maxMatchLen = initTable[int32, int]()
  for pos in countdown(n - 2, spanStart):
    if seqToks[pos] != lastTok:
      continue
    let nextTok = seqToks[pos + 1]
    if isDryBreaker(tracker, nextTok):
      continue
    var mLen = 1
    while mLen <= (pos - spanStart) and
          seqToks[pos - mLen] == seqToks[n - 1 - mLen] and
          (not isDryBreaker(tracker, seqToks[n - 1 - mLen])):
      inc mLen
    if mLen >= allowLen:
      let prev = maxMatchLen.getOrDefault(nextTok)
      if mLen > prev:
        maxMatchLen[nextTok] = mLen

  if maxMatchLen.len == 0:
    return
  let base = max(1.0'f32, params.dryBase)
  result = initTable[int32, float32](nextPowerOfTwo(max(4, maxMatchLen.len * 2)))
  for tok, mLen in maxMatchLen.pairs:
    let expVal = min(mLen - allowLen, DryMaxExponent)
    result[tok] = params.dryMultiplier * pow(base, float32(expVal))

proc isGreedy*(p: SamplingParams): bool =
  ## Return true when sampling reduces to pure argmax with no temperature or repetition penalties.
  p.temperature <= 0.0'f32 and p.presencePenalty == 0.0'f32 and
    p.frequencyPenalty == 0.0'f32 and p.repeatPenalty == 1.0'f32 and
    p.dryMultiplier <= 0.0'f32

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
  if resolved.frequencyPenalty != 0.0'f32 or overrides.hasFrequencyPenalty:
    result.add(" freq_pen=" & formatFloat(resolved.frequencyPenalty, ffDecimal, 2) &
               "(" & srcTag(overrides.hasFrequencyPenalty) & ")")
  if resolved.penaltyLastN > 0 or overrides.hasPenaltyLastN:
    result.add(" pen_last_n=" & $resolved.penaltyLastN & "(" & srcTag(overrides.hasPenaltyLastN) & ")")
  if resolved.dryMultiplier > 0.0'f32 or overrides.hasDryMultiplier or overrides.hasDryBase or
     overrides.hasDryAllowedLength or overrides.hasDryPenaltyLastN or
     overrides.hasDryThinkOnly or overrides.hasDrySequenceBreakers:
    let scopeTag = if resolved.dryThinkOnly: "think" else: "all"
    result.add(" dry=" & formatFloat(resolved.dryMultiplier, ffDecimal, 2) &
               "(" & srcTag(overrides.hasDryMultiplier) & ")" &
               "/" & formatFloat(resolved.dryBase, ffDecimal, 2) &
               "/" & $resolved.dryAllowedLength &
               "/" & $resolved.dryPenaltyLastN &
               "/" & scopeTag & "(" & srcTag(overrides.hasDryThinkOnly) & ")" &
               "/brk=" & $resolved.drySequenceBreakers.len & "(" & srcTag(overrides.hasDrySequenceBreakers) & ")")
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

proc applyTokenPenalty(logits: var openArray[float32], tokId: int32, count: int,
                       params: SamplingParams) {.inline.} =
  ## Apply repeat, presence, and frequency penalties to one token logit in place.
  let idx = int(tokId)
  if idx < 0 or idx >= logits.len or count <= 0:
    return
  var val = logits[idx]
  if params.repeatPenalty != 1.0'f32 and params.repeatPenalty > 0.0'f32:
    if val > 0.0'f32:
      val = val / params.repeatPenalty
    else:
      val = val * params.repeatPenalty
  if params.presencePenalty != 0.0'f32:
    val -= params.presencePenalty
  if params.frequencyPenalty != 0.0'f32:
    val -= params.frequencyPenalty * float32(count)
  logits[idx] = val

proc buildSampleDistribution*(logits: var openArray[float32], tracker: PenaltyTracker,
                              params: SamplingParams,
                              extraSeen: openArray[int32] = []): seq[LogitCandidate] =
  ## Apply penalties (repeat, presence, frequency, sliding-window penaltyLastN, DRY n-gram + tentative extraSeen),
  ## min-p, top-k, top-p, and temperature to logits in place and return a normalized distribution.
  let nVocab = logits.len
  if nVocab == 0:
    raise newException(ValueError, "empty logits vector")

  if params.presencePenalty != 0.0'f32 or params.frequencyPenalty != 0.0'f32 or params.repeatPenalty != 1.0'f32:
    for tokId, count in tracker.counts.pairs:
      if count > 0:
        let effCnt = tracker.tokenCount(tokId, extraSeen)
        if effCnt > 0:
          applyTokenPenalty(logits, tokId, effCnt, params)
    for ei in 0 ..< extraSeen.len:
      let tokId = extraSeen[ei]
      if tracker.counts.getOrDefault(tokId) > 0:
        continue
      var dup = false
      for prev in 0 ..< ei:
        if extraSeen[prev] == tokId:
          dup = true
          break
      if not dup:
        let effCnt = tracker.tokenCount(tokId, extraSeen)
        if effCnt > 0:
          applyTokenPenalty(logits, tokId, effCnt, params)

  if params.dryMultiplier > 0.0'f32:
    let dryPens = computeDryPenalties(tracker, params, extraSeen)
    for tokId, pen in dryPens.pairs:
      let idx = int(tokId)
      if idx >= 0 and idx < nVocab:
        logits[idx] -= pen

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

proc buildSampleDistribution*(logits: var openArray[float32], seenCounts: Table[int32, int],
                              params: SamplingParams): seq[LogitCandidate] =
  ## Apply penalties from a plain seenCounts table and return a normalized distribution.
  let tracker = PenaltyTracker(counts: seenCounts, history: @[], head: 0, lastN: 0,
                               dryHistory: @[], dryHead: 0, dryLastN: -1)
  buildSampleDistribution(logits, tracker, params)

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

proc sampleFromLogits*(logits: var openArray[float32], tracker: PenaltyTracker,
                       params: SamplingParams, rng: var Rand): int32 =
  ## Apply penalties, top-k, min-p, top-p, and temperature sampling to a logits vector in place.
  let dist = buildSampleDistribution(logits, tracker, params)
  sampleFromDistribution(dist, rng)

proc sampleFromLogits*(logits: var openArray[float32], seenCounts: Table[int32, int],
                       params: SamplingParams, rng: var Rand): int32 =
  ## Apply penalties from a plain seenCounts table and sample one token ID.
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
