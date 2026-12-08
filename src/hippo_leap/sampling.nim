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

  LogitCandidate = object
    id: int32
    logit: float32
    prob: float32

const
  MinNegLogProbWindow = 20.0'f32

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

proc isGreedy*(p: SamplingParams): bool =
  ## Return true when sampling reduces to pure argmax with no temperature or repetition penalties.
  p.temperature <= 0.0'f32 and p.presencePenalty == 0.0'f32 and p.repeatPenalty == 1.0'f32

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

proc sampleFromLogits*(logits: var openArray[float32], seenCounts: Table[int32, int],
                       params: SamplingParams, rng: var Rand): int32 =
  ## Apply penalties, top-k, min-p, top-p, and temperature sampling to a logits vector in place.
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
    return int32(maxIdx)

  let temp = params.temperature
  let invTemp = 1.0'f32 / temp
  var cutoff = maxVal - MinNegLogProbWindow * temp
  if params.minP > 0.0'f32 and params.minP < 1.0'f32:
    let minPCutoff = maxVal + temp * ln(params.minP)
    if minPCutoff > cutoff:
      cutoff = minPCutoff

  var cands = newSeqOfCap[LogitCandidate](256)
  for i in 0 ..< nVocab:
    let v = logits[i]
    if v >= cutoff:
      cands.add(LogitCandidate(id: int32(i), logit: v, prob: 0.0'f32))

  if cands.len <= 1:
    return int32(maxIdx)

  cands.sort(proc(a, b: LogitCandidate): int =
    if a.logit > b.logit: -1
    elif a.logit < b.logit: 1
    else: cmp(a.id, b.id)
  )

  if params.topK > 0 and cands.len > params.topK:
    cands.setLen(params.topK)

  var sumProb = 0.0'f64
  for i in 0 ..< cands.len:
    let p = exp(float64((cands[i].logit - maxVal) * invTemp))
    cands[i].prob = float32(p)
    sumProb += p

  if sumProb <= 0.0:
    return cands[0].id

  let invSum = 1.0 / sumProb
  var keepCount = cands.len
  if params.topP > 0.0'f32 and params.topP < 1.0'f32:
    var cumProb = 0.0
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

  let target = rng.rand(finalSum)
  var acc = 0.0
  for i in 0 ..< cands.len:
    acc += float64(cands[i].prob)
    if acc >= target:
      return cands[i].id

  cands[^1].id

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
