## Tokenizer and chat template renderer for GGUF models (SPM and byte-level BPE).

import
  std/[algorithm, heapqueue, json, strutils, tables, unicode],
  ./gguf_loader

type
  TokenAttr* = enum
    tokNormal, tokUnknown, tokControl, tokUserDefined, tokUnused, tokByte

  TokenData* = object
    text*: string
    score*: float32
    attr*: TokenAttr

  Vocab* = object
    tokens*: seq[TokenData]
    tokenToId*: Table[string, int]
    mergeRank*: Table[string, int]
    addBos*: bool
    addEos*: bool
    addSpacePrefix*: bool
    bosId*: int32
    eosId*: int32
    unkId*: int32
    modelType*: string
    preType*: string
    chatTemplate*: string
    stopTokenIds*: seq[int32]
    specialTokens*: seq[string]
    defaultDryBreakerBits*: seq[uint64]

  ChatToolCall* = object
    id*: string
    name*: string
    arguments*: string

  ChatTurn* = object
    role*: string
    content*: string
    reasoning*: string
    toolCalls*: seq[ChatToolCall]
    toolCallId*: string
    images*: seq[string]

  ChatFormatOptions* = object
    reasoningEffort*: string
    tools*: seq[JsonNode]
    responseFormatInstruction*: string
    omitGenerationPrompt*: bool

  Symbol = object
    prev, next: int
    start, len: int

  Bigram = object
    keyScore: float32
    keyLeft: int
    left, right: int
    size: int

  BpeNode = object
    prev, next: int
    piece: string
    alive: bool

  BpeMergeItem = object
    rank: int
    left: int
    right: int
    leftLen: int
    rightLen: int

const
  TokenModelKey = "tokenizer.ggml.model"
  TokenPreKey = "tokenizer.ggml.pre"
  TokenListKey = "tokenizer.ggml.tokens"
  TokenScoresKey = "tokenizer.ggml.scores"
  TokenTypesKey = "tokenizer.ggml.token_type"
  TokenAddBosKey = "tokenizer.ggml.add_bos_token"
  TokenAddEosKey = "tokenizer.ggml.add_eos_token"
  TokenAddPrefixKey = "tokenizer.ggml.add_space_prefix"
  TokenBosIdKey = "tokenizer.ggml.bos_token_id"
  TokenEosIdKey = "tokenizer.ggml.eos_token_id"
  TokenUnkIdKey = "tokenizer.ggml.unknown_token_id"
  TokenChatTemplateKey = "tokenizer.chat_template"

  GgufTokTypeNormal = 1'i32
  GgufTokTypeUnknown = 2'i32
  GgufTokTypeControl = 3'i32
  GgufTokTypeUserDefined = 4'i32
  GgufTokTypeUnused = 5'i32
  GgufTokTypeByte = 6'i32

  FallbackSpecialTokens = [
    "<|user|>", "<|assistant|>", "<|system|>", "</s>", "<s>",
    "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>",
    "<|end_header_id|>", "<|eot_id|>", "<|im_start|>", "<|im_end|>",
    "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>",
    "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
  ]

  Qwen4TemplateMarker = "Reasoning effort is set to "
  DefaultDrySequenceBreakers* = @[
    "\n", ":", "\"", "*", "{", "}", "<tool_call>", "</tool_call>"
  ]

proc buildByteToUnicode(): array[256, string] =
  ## Build the GPT-2 byte-to-unicode reversible mapping table.
  var n = 0
  for b in 0..255:
    if (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255):
      var s: string
      s.add(Rune(b))
      result[b] = s
    else:
      var s: string
      s.add(Rune(256 + n))
      result[b] = s
      inc n

proc buildUnicodeToByteArr(table: array[256, string]): array[324, int16] =
  ## Build a flat O(1) lookup table from GPT-2 unicode codepoint (0..323) back to raw byte (or -1).
  for i in 0 ..< result.len:
    result[i] = -1'i16
  for b in 0..255:
    var r: Rune
    fastRuneAt(table[b], 0, r, false)
    let code = int(r)
    if code >= 0 and code < result.len:
      result[code] = int16(b)

let
  byteToUnicode = buildByteToUnicode()
  unicodeToByteArr = buildUnicodeToByteArr(byteToUnicode)

proc `<`(a, b: Bigram): bool =
  ## Order SPM bigrams by highest score first (stored negated), breaking ties left-to-right.
  if a.keyScore == b.keyScore:
    return a.keyLeft < b.keyLeft
  a.keyScore < b.keyScore

proc `<`(a, b: BpeMergeItem): bool =
  ## Order BPE merge candidates by lowest merge rank first, breaking ties left-to-right.
  if a.rank == b.rank:
    return a.left < b.left
  a.rank < b.rank

proc utf8Len(b: byte): int =
  ## Return the UTF-8 byte length implied by a leading byte.
  if b < 0x80: return 1
  if b < 0xE0: return 2
  if b < 0xF0: return 3
  if b < 0xF8: return 4
  1

proc escapeWhitespace(s: string): string =
  ## Replace ASCII spaces with the SentencePiece metaspace character.
  result = s.replace(" ", "\xE2\x96\x81")

proc hexByte(ch: byte): string =
  ## Format a byte as a SentencePiece hex fallback token like <0x0A>.
  const HexDigits = "0123456789ABCDEF"
  result = "<0x" & $HexDigits[int(ch) shr 4] & $HexDigits[int(ch) and 15] & ">"

proc byteToToken(v: Vocab, ch: byte): int32 =
  ## Map a raw byte to its SentencePiece byte-fallback token ID.
  let t1 = hexByte(ch)
  if v.tokenToId.hasKey(t1):
    return int32(v.tokenToId[t1])
  let t2 = $char(ch)
  if v.tokenToId.hasKey(t2):
    return int32(v.tokenToId[t2])
  v.unkId

proc mapGgufTokenAttr(rawType: int32): TokenAttr =
  ## Convert a GGUF llama_token_type integer into a TokenAttr enum value.
  case rawType
  of GgufTokTypeNormal: tokNormal
  of GgufTokTypeUnknown: tokUnknown
  of GgufTokTypeControl: tokControl
  of GgufTokTypeUserDefined: tokUserDefined
  of GgufTokTypeUnused: tokUnused
  of GgufTokTypeByte: tokByte
  else: tokNormal

proc collectSpecialTokens(v: Vocab): seq[string] =
  ## Collect non-empty control and user-defined special tokens sorted longest-first.
  var seen = initTable[string, bool]()
  for td in v.tokens:
    if td.text.len > 0 and td.attr in {tokControl, tokUserDefined}:
      if not seen.hasKey(td.text):
        seen[td.text] = true
        result.add(td.text)
  for tok in FallbackSpecialTokens:
    if v.tokenToId.hasKey(tok) and not seen.hasKey(tok):
      seen[tok] = true
      result.add(tok)
  result.sort(proc(a, b: string): int = cmp(b.len, a.len))

proc tokenToPiece*(v: Vocab, id: int32): string =
  ## Convert a token ID back to its raw vocabulary piece string.
  let idx = int(id)
  if idx < 0 or idx >= v.tokens.len:
    return ""
  result = v.tokens[idx].text

proc decodeTokenPiece*(v: Vocab, id: int32): string =
  ## Decode a single token ID to its UTF-8 text without stripping control or special tokens.
  let piece = tokenToPiece(v, id)
  if piece.len == 0:
    return ""
  if piece.len == 6 and piece.startsWith("<0x") and piece.endsWith(">"):
    let hex = piece[3..4]
    try:
      let b = parseHexInt(hex)
      return $char(b)
    except ValueError:
      discard
  if v.modelType == "gpt2":
    result = newStringOfCap(piece.len)
    for r in piece.runes:
      let code = int(r)
      if code >= 0 and code < unicodeToByteArr.len:
        let mapped = unicodeToByteArr[code]
        if mapped >= 0'i16:
          result.add(char(mapped))
        else:
          result.add(r)
      else:
        result.add(r)
  else:
    if piece.contains("\xE2\x96\x81"):
      result = piece.replace("\xE2\x96\x81", " ")
    else:
      result = piece

proc buildDryBreakerBitset*(v: Vocab, breakers: openArray[string]): seq[uint64] =
  ## Build a compact per-token bitset flagging vocabulary pieces containing any DRY sequence breaker.
  if breakers.len == 0 or v.tokens.len == 0:
    return @[]
  var activeBreakers: seq[string]
  for b in breakers:
    if b.len > 0:
      activeBreakers.add(b)
  if activeBreakers.len == 0:
    return @[]
  result = newSeq[uint64]((v.tokens.len + 63) div 64)
  for id in 0 ..< v.tokens.len:
    let decoded = decodeTokenPiece(v, int32(id))
    if decoded.len == 0:
      continue
    for b in activeBreakers:
      if decoded.contains(b):
        result[id shr 6] = result[id shr 6] or (1'u64 shl (id and 63))
        break

proc loadVocab*(g: GgufFile): Vocab =
  ## Load the tokenizer vocabulary, token attributes, merges, and chat template from a GGUF file.
  var modelType: string
  discard g.getKvStr(TokenModelKey, modelType)
  var preType: string
  discard g.getKvStr(TokenPreKey, preType)

  var tokenList: seq[string]
  let okTokens = g.getKvArrStr(TokenListKey, tokenList)
  if not okTokens:
    raise newException(IOError, "tokenizer tokens missing")

  var scores: seq[float32]
  discard g.getKvArrF32(TokenScoresKey, scores)
  if scores.len != tokenList.len:
    scores.setLen(tokenList.len)

  var tokenTypes: seq[int32]
  discard g.getKvArrI32(TokenTypesKey, tokenTypes)
  if tokenTypes.len != tokenList.len:
    tokenTypes.setLen(tokenList.len)

  var addBos = false
  var addEos = false
  var addSpacePrefix = true
  let hasAddBos = g.getKvBool(TokenAddBosKey, addBos)
  discard g.getKvBool(TokenAddEosKey, addEos)
  discard g.getKvBool(TokenAddPrefixKey, addSpacePrefix)
  if modelType == "llama" and not hasAddBos:
    addBos = true

  var hasBos = false
  var hasEos = false
  var bosId: int32 = -1
  var eosId: int32 = -1
  var unkId: int32 = 0
  if g.getKvI32(TokenBosIdKey, bosId):
    hasBos = true
  else:
    var u: uint32
    if g.getKvU32(TokenBosIdKey, u):
      bosId = int32(u)
      hasBos = true
  if g.getKvI32(TokenEosIdKey, eosId):
    hasEos = true
  else:
    var u: uint32
    if g.getKvU32(TokenEosIdKey, u):
      eosId = int32(u)
      hasEos = true
  if not g.getKvI32(TokenUnkIdKey, unkId):
    var u: uint32
    if g.getKvU32(TokenUnkIdKey, u):
      unkId = int32(u)

  if modelType != "gpt2":
    if not hasBos:
      bosId = 1
    if not hasEos:
      eosId = 2

  result.modelType = modelType
  result.preType = preType
  result.addBos = addBos
  result.addEos = addEos
  result.addSpacePrefix = addSpacePrefix
  result.bosId = bosId
  result.eosId = eosId
  result.unkId = unkId
  discard g.getKvStr(TokenChatTemplateKey, result.chatTemplate)

  result.tokens.setLen(tokenList.len)
  for i, tok in tokenList:
    result.tokens[i].text = tok
    result.tokens[i].score = scores[i]
    result.tokens[i].attr = mapGgufTokenAttr(tokenTypes[i])

  result.tokenToId = initTable[string, int](tokenList.len * 2)
  for i, tok in tokenList:
    result.tokenToId[tok] = i

  if result.modelType == "gpt2":
    var mergeStrs: seq[string]
    if g.getKvArrStr("tokenizer.ggml.merges", mergeStrs):
      result.mergeRank = initTable[string, int](mergeStrs.len * 2)
      for i, m in mergeStrs:
        result.mergeRank[m] = i

    if result.bosId < 0 and result.tokenToId.hasKey("<|begin_of_text|>"):
      result.bosId = int32(result.tokenToId["<|begin_of_text|>"])
    if result.eosId < 0 and result.tokenToId.hasKey("<|end_of_text|>"):
      result.eosId = int32(result.tokenToId["<|end_of_text|>"])
    if result.eosId < 0 and result.tokenToId.hasKey("<|endoftext|>"):
      result.eosId = int32(result.tokenToId["<|endoftext|>"])

  if result.eosId >= 0:
    result.stopTokenIds = @[result.eosId]
  for s in ["<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "</s>", "<|im_end|>"]:
    if result.tokenToId.hasKey(s):
      let id = int32(result.tokenToId[s])
      if id notin result.stopTokenIds:
        result.stopTokenIds.add(id)

  result.specialTokens = collectSpecialTokens(result)
  result.defaultDryBreakerBits = buildDryBreakerBitset(result, DefaultDrySequenceBreakers)

proc resegmentSpm(v: Vocab, raw: string, symbols: seq[Symbol],
                  revMerge: Table[string, (int, int)], idx: int, outp: var seq[int32]) =
  ## Emit token IDs for a merged SPM symbol, recursively falling back to original sub-merges or bytes.
  let sym = symbols[idx]
  if sym.len == 0:
    return
  let piece = raw.substr(sym.start, sym.start + sym.len - 1)
  if v.tokenToId.hasKey(piece):
    outp.add(int32(v.tokenToId[piece]))
    return
  if revMerge.hasKey(piece):
    let (l, r) = revMerge[piece]
    resegmentSpm(v, raw, symbols, revMerge, l, outp)
    resegmentSpm(v, raw, symbols, revMerge, r, outp)
    return
  for i in 0 ..< sym.len:
    outp.add(byteToToken(v, raw[sym.start + i].byte))

proc tokenizeSpm(v: Vocab, text: string): seq[int32] =
  ## Tokenize text with SentencePiece greedy score-ranked bigram merging.
  var raw = text
  if v.addSpacePrefix and raw.len > 0:
    raw = " " & raw
  raw = escapeWhitespace(raw)

  var symbols: seq[Symbol] = @[]
  var revMerge = initTable[string, (int, int)]()
  var work = initHeapQueue[Bigram]()

  var index = 0
  var offs = 0
  while offs < raw.len:
    let b = raw[offs].byte
    let n = min(utf8Len(b), raw.len - offs)
    var sym: Symbol
    sym.start = offs
    sym.len = n
    sym.prev = index - 1
    sym.next = (if offs + n == raw.len: -1 else: index + 1)
    symbols.add(sym)
    offs += n
    inc index

  template tryAddBigram(leftVal, rightVal: int) =
    let lIdx = leftVal
    let rIdx = rightVal
    if lIdx >= 0 and rIdx >= 0:
      let a = symbols[lIdx]
      let b = symbols[rIdx]
      if a.len > 0 and b.len > 0:
        let textLen = a.len + b.len
        let piece = raw.substr(a.start, a.start + textLen - 1)
        if v.tokenToId.hasKey(piece):
          let id = v.tokenToId[piece]
          if id >= 0 and id < v.tokens.len:
            let score = v.tokens[id].score
            work.push(Bigram(
              keyScore: -score,
              keyLeft: lIdx,
              left: lIdx,
              right: rIdx,
              size: textLen,
            ))
            revMerge[piece] = (lIdx, rIdx)

  for i in 1 ..< symbols.len:
    tryAddBigram(i - 1, i)

  while work.len > 0:
    let bigram = work.pop()
    var leftSym = symbols[bigram.left]
    var rightSym = symbols[bigram.right]
    if leftSym.len == 0 or rightSym.len == 0: continue
    if leftSym.len + rightSym.len != bigram.size: continue

    leftSym.len += rightSym.len
    rightSym.len = 0
    leftSym.next = rightSym.next
    if rightSym.next >= 0:
      symbols[rightSym.next].prev = bigram.left
    symbols[bigram.left] = leftSym
    symbols[bigram.right] = rightSym

    tryAddBigram(leftSym.prev, bigram.left)
    tryAddBigram(bigram.left, leftSym.next)

  var outp: seq[int32] = @[]
  var i = 0
  while i >= 0 and i < symbols.len:
    if symbols[i].prev == -1 or i == 0:
      break
    i = symbols[i].prev
  for j in 0 ..< symbols.len:
    if symbols[j].prev == -1:
      i = j
      break
  while i != -1:
    resegmentSpm(v, raw, symbols, revMerge, i, outp)
    i = symbols[i].next

  outp

proc isUnicodeNumber(r: Rune): bool {.inline.} =
  ## Return true if a Unicode rune belongs to the Number (\p{N}) category.
  let cp = int32(r)
  if cp >= ord('0') and cp <= ord('9'):
    return true
  if cp < 0x80:
    return false
  (cp >= 0x00B2 and cp <= 0x00B3) or cp == 0x00B9 or
    (cp >= 0x00BC and cp <= 0x00BE) or
    (cp >= 0x0660 and cp <= 0x0669) or
    (cp >= 0x06F0 and cp <= 0x06F9) or
    (cp >= 0x0966 and cp <= 0x096F) or
    (cp >= 0x2070 and cp <= 0x2089) or
    (cp >= 0x2150 and cp <= 0x2189) or
    (cp >= 0xFF10 and cp <= 0xFF19)

proc isAsciiLower(r: Rune, ch: char): bool {.inline.} =
  ## Return true if a rune matches an ASCII lowercase letter case-insensitively.
  let cp = int32(r)
  cp == ord(ch) or cp == ord(ch) - 32

proc isNewline(r: Rune): bool {.inline.} =
  ## Return true if a rune is CR or LF.
  let cp = int32(r)
  cp == 0x0D or cp == 0x0A

proc preTokenizeBpe*(text: string, maxDigits = 1, includeMarks = true): seq[string] =
  ## Split text using the Qwen2/Qwen3.5/Qwen4 or Llama-3 byte-level BPE pre-tokenization pattern.
  if text.len == 0:
    return @[]

  var runes = newSeqOfCap[Rune](text.len)
  var starts = newSeqOfCap[int](text.len + 1)
  var bytePos = 0
  while bytePos < text.len:
    starts.add(bytePos)
    var r: Rune
    fastRuneAt(text, bytePos, r, true)
    runes.add(r)
  starts.add(text.len)

  let n = runes.len

  template isLetterOrMark(r: Rune): bool =
    isAlpha(r) or (includeMarks and isCombining(r))

  template isPunctSym(r: Rune): bool =
    not isWhiteSpace(r) and not isLetterOrMark(r) and not isUnicodeNumber(r)

  var i = 0
  while i < n:
    let r = runes[i]
    var nextIdx = i + 1

    # Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    var matched = false
    if int32(r) == ord('\'') and i + 1 < n:
      let r1 = runes[i + 1]
      if isAsciiLower(r1, 's') or isAsciiLower(r1, 't') or
         isAsciiLower(r1, 'm') or isAsciiLower(r1, 'd'):
        nextIdx = i + 2
        matched = true
      elif i + 2 < n:
        let r2 = runes[i + 2]
        if (isAsciiLower(r1, 'r') and isAsciiLower(r2, 'e')) or
           (isAsciiLower(r1, 'v') and isAsciiLower(r2, 'e')) or
           (isAsciiLower(r1, 'l') and isAsciiLower(r2, 'l')):
          nextIdx = i + 3
          matched = true

    # Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if not matched:
      if isLetterOrMark(r):
        var j = i + 1
        while j < n and isLetterOrMark(runes[j]):
          inc j
        nextIdx = j
        matched = true
      elif not isNewline(r) and not isUnicodeNumber(r) and
           i + 1 < n and isLetterOrMark(runes[i + 1]):
        var j = i + 2
        while j < n and isLetterOrMark(runes[j]):
          inc j
        nextIdx = j
        matched = true

    # Branch 3: \p{N} (Qwen) or \p{N}{1,3} (Llama 3)
    if not matched and isUnicodeNumber(r):
      var j = i + 1
      let limit = min(n, i + maxDigits)
      while j < limit and isUnicodeNumber(runes[j]):
        inc j
      nextIdx = j
      matched = true

    # Branch 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    if not matched:
      if int32(r) == ord(' ') and i + 1 < n and isPunctSym(runes[i + 1]):
        var j = i + 2
        while j < n and isPunctSym(runes[j]):
          inc j
        while j < n and isNewline(runes[j]):
          inc j
        nextIdx = j
        matched = true
      elif isPunctSym(r):
        var j = i + 1
        while j < n and isPunctSym(runes[j]):
          inc j
        while j < n and isNewline(runes[j]):
          inc j
        nextIdx = j
        matched = true

    # Branches 5, 6, 7: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
    if not matched and isWhiteSpace(r):
      var wsEnd = i
      var lastNl = -1
      while wsEnd < n and isWhiteSpace(runes[wsEnd]):
        if isNewline(runes[wsEnd]):
          lastNl = wsEnd
        inc wsEnd
      if lastNl >= i:
        nextIdx = lastNl + 1
      elif wsEnd == n:
        nextIdx = wsEnd
      elif wsEnd - i >= 2:
        nextIdx = wsEnd - 1
      else:
        nextIdx = wsEnd
      matched = true

    result.add(text[starts[i] ..< starts[nextIdx]])
    i = nextIdx

proc tokenizeBpeChunk(v: Vocab, chunk: string, pairKey: var string): seq[int32] =
  ## Run O(M log M) priority-queue BPE merging on a single pre-tokenized chunk.
  if chunk.len == 0:
    return @[]
  if chunk.len == 1:
    let piece = byteToUnicode[int(byte(chunk[0]))]
    if v.tokenToId.hasKey(piece):
      return @[int32(v.tokenToId[piece])]
    return @[v.unkId]

  var nodes = newSeq[BpeNode](chunk.len)
  for i in 0 ..< chunk.len:
    nodes[i] = BpeNode(
      prev: i - 1,
      next: (if i + 1 < chunk.len: i + 1 else: -1),
      piece: byteToUnicode[int(byte(chunk[i]))],
      alive: true,
    )

  var heap = initHeapQueue[BpeMergeItem]()

  template pushPair(leftVal, rightVal: int) =
    let lIdx = leftVal
    let rIdx = rightVal
    if lIdx >= 0 and rIdx >= 0 and nodes[lIdx].alive and nodes[rIdx].alive:
      pairKey.setLen(0)
      pairKey.add(nodes[lIdx].piece)
      pairKey.add(' ')
      pairKey.add(nodes[rIdx].piece)
      let rank = v.mergeRank.getOrDefault(pairKey, -1)
      if rank >= 0:
        heap.push(BpeMergeItem(
          rank: rank,
          left: lIdx,
          right: rIdx,
          leftLen: nodes[lIdx].piece.len,
          rightLen: nodes[rIdx].piece.len,
        ))

  for i in 0 ..< nodes.len - 1:
    pushPair(i, i + 1)

  while heap.len > 0:
    let item = heap.pop()
    if not nodes[item.left].alive or not nodes[item.right].alive:
      continue
    if nodes[item.left].next != item.right:
      continue
    if nodes[item.left].piece.len != item.leftLen or
       nodes[item.right].piece.len != item.rightLen:
      continue

    nodes[item.left].piece.add(nodes[item.right].piece)
    nodes[item.right].alive = false
    let after = nodes[item.right].next
    nodes[item.left].next = after
    if after >= 0:
      nodes[after].prev = item.left

    pushPair(nodes[item.left].prev, item.left)
    pushPair(item.left, after)

  var idx = 0
  while idx >= 0:
    if nodes[idx].alive:
      let p = nodes[idx].piece
      if v.tokenToId.hasKey(p):
        result.add(int32(v.tokenToId[p]))
      else:
        result.add(v.unkId)
    idx = nodes[idx].next

proc tokenizeBpeAppend(v: Vocab, text: string,
                       cache: var Table[string, seq[int32]],
                       pairKey: var string,
                       outTokens: var seq[int32]) =
  ## Tokenize text with byte-level BPE pre-tokenization and shared cross-span memoization.
  if text.len == 0:
    return

  let isLlamaBpe = v.preType == "llama3" or v.preType == "llama-bpe"
  let maxDigits = if isLlamaBpe: 3 else: 1
  let includeMarks = not isLlamaBpe
  let chunks = preTokenizeBpe(text, maxDigits = maxDigits, includeMarks = includeMarks)

  for chunk in chunks:
    let existing = cache.mgetOrPut(chunk, @[])
    if existing.len > 0:
      outTokens.add(existing)
    else:
      let ids = tokenizeBpeChunk(v, chunk, pairKey)
      cache[chunk] = ids
      outTokens.add(ids)

proc tokenizeBpe(v: Vocab, text: string): seq[int32] =
  ## Tokenize text with byte-level BPE pre-tokenization and per-chunk memoization.
  if text.len == 0:
    return @[]
  var cache = initTable[string, seq[int32]](min(max(text.len div 8, 16), 4096))
  var pairKey = newStringOfCap(64)
  result = newSeqOfCap[int32](text.len div 3)
  tokenizeBpeAppend(v, text, cache, pairKey, result)

proc tokenize*(v: Vocab, text: string, addSpecial = true): seq[int32] =
  ## Tokenize text, dispatching between SPM and BPE based on model type.
  if v.modelType == "gpt2":
    result = tokenizeBpe(v, text)
  else:
    result = tokenizeSpm(v, text)
  if addSpecial and v.addBos and v.bosId >= 0:
    result.insert(v.bosId, 0)
  if addSpecial and v.addEos and v.eosId >= 0:
    result.add(v.eosId)

proc tokenizeRaw(v: Vocab, text: string): seq[int32] =
  ## Tokenize plain text without inserting BOS/EOS or matching special tokens.
  if v.modelType == "gpt2":
    tokenizeBpe(v, text)
  else:
    tokenizeSpm(v, text)

proc tokenizeWithSpecial*(v: Vocab, text: string, addSpecial = true): seq[int32] =
  ## Tokenize text while preserving all GGUF control and user-defined special tokens as single IDs.
  let specials = if v.specialTokens.len > 0:
    v.specialTokens
  else:
    collectSpecialTokens(v)

  if specials.len == 0:
    return tokenize(v, text, addSpecial)

  var byFirstByte: array[256, seq[int]]
  for idx, tok in specials:
    if tok.len > 0:
      byFirstByte[int(byte(tok[0]))].add(idx)

  var outTokens = newSeqOfCap[int32](max(16, text.len div 3))
  let isGpt2 = v.modelType == "gpt2"
  var bpeCache: Table[string, seq[int32]]
  var pairKey: string
  if isGpt2:
    bpeCache = initTable[string, seq[int32]](min(max(text.len div 8, 64), 4096))
    pairKey = newStringOfCap(64)
  var spanStart = 0
  var pos = 0
  while pos < text.len:
    let b = int(byte(text[pos]))
    var matchedIdx = -1
    if byFirstByte[b].len > 0:
      for idx in byFirstByte[b]:
        let tokLen = specials[idx].len
        if pos + tokLen <= text.len and
           text.continuesWith(specials[idx], pos):
          matchedIdx = idx
          break
    if matchedIdx >= 0:
      if pos > spanStart:
        if isGpt2:
          tokenizeBpeAppend(v, text[spanStart ..< pos], bpeCache, pairKey, outTokens)
        else:
          outTokens.add(tokenizeRaw(v, text[spanStart ..< pos]))
      outTokens.add(int32(v.tokenToId[specials[matchedIdx]]))
      pos += specials[matchedIdx].len
      spanStart = pos
    else:
      inc pos

  if spanStart < text.len:
    if isGpt2:
      tokenizeBpeAppend(v, text[spanStart ..< text.len], bpeCache, pairKey, outTokens)
    else:
      outTokens.add(tokenizeRaw(v, text[spanStart ..< text.len]))

  if addSpecial and v.addBos and v.bosId >= 0:
    outTokens.insert(v.bosId, 0)
  if addSpecial and v.addEos and v.eosId >= 0:
    outTokens.add(v.eosId)
  outTokens

proc detokenizeAppend*(v: Vocab, tokens: openArray[int32], dst: var string) =
  ## Incrementally decode token IDs and append their UTF-8 bytes to dst (O(tokens.len) with O(1) GPT-2 byte lookup).
  let isGpt2 = v.modelType == "gpt2"
  for t in tokens:
    if t in v.stopTokenIds or (v.bosId >= 0 and t == v.bosId):
      continue
    let piece = tokenToPiece(v, t)
    if piece.startsWith("<|") and piece.endsWith("|>"):
      continue
    if piece == "<s>" or piece == "</s>":
      continue
    if piece.len == 6 and piece.startsWith("<0x") and piece.endsWith(">"):
      let hex = piece[3..4]
      try:
        let b = parseHexInt(hex)
        dst.add(char(b))
        continue
      except ValueError:
        discard
    if isGpt2:
      for r in piece.runes:
        let code = int(r)
        if code >= 0 and code < unicodeToByteArr.len:
          let mapped = unicodeToByteArr[code]
          if mapped >= 0'i16:
            dst.add(char(mapped))
          else:
            dst.add(r)
        else:
          dst.add(r)
    else:
      if piece.contains("\xE2\x96\x81"):
        dst.add(piece.replace("\xE2\x96\x81", " "))
      else:
        dst.add(piece)

proc detokenize*(v: Vocab, tokens: openArray[int32]): string =
  ## Convert a sequence of token IDs back to UTF-8 text, omitting stop and pipe-delimited control tokens.
  result = newStringOfCap(tokens.len * 4)
  v.detokenizeAppend(tokens, result)

proc isQwen4Template*(v: Vocab): bool =
  ## Return true when the vocabulary uses Qwen4's reasoning-effort ChatML template.
  v.chatTemplate.contains(Qwen4TemplateMarker) or (
    v.chatTemplate.contains("<|im_start|>") and
    v.tokenToId.hasKey("<think>") and
    v.tokenToId.hasKey("</think>") and
    v.chatTemplate.contains("<think>")
  )

proc normalizeReasoningEffort*(effort: string): string =
  ## Map OpenAI and Qwen4 reasoning effort strings to Qwen4's canonical effort levels.
  case effort.strip().toLowerAscii()
  of "none", "off", "disabled", "false": "off"
  of "low": "low"
  of "xhigh": "xhigh"
  of "medium", "high", "": "high"
  else: "high"

proc promptStartsInThink*(v: Vocab, opts: ChatFormatOptions = ChatFormatOptions()): bool =
  ## Return true when formatting opens an unclosed <think> block at the end of the prompt.
  isQwen4Template(v) and not opts.omitGenerationPrompt and
    normalizeReasoningEffort(opts.reasoningEffort) != "off"

proc countReasoningTokens*(v: Vocab, generated: openArray[int32], startedInThink: bool): int =
  ## Count generated non-stop tokens emitted inside the <think>...</think> reasoning span.
  if generated.len == 0:
    return 0
  let thinkOpenId = if v.tokenToId.hasKey("<think>"): int32(v.tokenToId["<think>"]) else: -1'i32
  let thinkCloseId = if v.tokenToId.hasKey("</think>"): int32(v.tokenToId["</think>"]) else: -1'i32
  if thinkOpenId >= 0'i32 or thinkCloseId >= 0'i32:
    var inThink = startedInThink
    for tok in generated:
      if tok in v.stopTokenIds:
        break
      if inThink:
        if thinkCloseId >= 0'i32 and tok == thinkCloseId:
          inThink = false
        else:
          inc result
      elif thinkOpenId >= 0'i32 and tok == thinkOpenId:
        inThink = true
    return

  var spans: seq[tuple[startByte, endByte: int]]
  var fullText = ""
  for tok in generated:
    if tok in v.stopTokenIds:
      break
    let startByte = fullText.len
    fullText.add(v.detokenize(@[tok]))
    spans.add((startByte, fullText.len))

  var inThink = startedInThink
  var pos = 0
  var thinkRanges: seq[tuple[lo, hi: int]]
  while pos < fullText.len:
    if inThink:
      let closeIdx = fullText.find("</think>", pos)
      if closeIdx < 0:
        thinkRanges.add((pos, fullText.len))
        break
      if closeIdx > pos:
        thinkRanges.add((pos, closeIdx))
      pos = closeIdx + "</think>".len
      inThink = false
    else:
      let openIdx = fullText.find("<think>", pos)
      if openIdx < 0:
        break
      pos = openIdx + "<think>".len
      inThink = true

  for sp in spans:
    for r in thinkRanges:
      if sp.startByte < r.hi and sp.endByte > r.lo:
        inc result
        break

proc normalizeToolDefinition(tool: JsonNode): JsonNode =
  ## Normalize a Chat Completions or Responses API tool schema to Qwen4's {type, function} shape.
  if tool.kind != JObject:
    return tool
  if tool.hasKey("type") and tool["type"].kind == JString and
     tool["type"].getStr() == "function" and tool.hasKey("function"):
    return tool
  if tool.hasKey("function"):
    return %*{"type": "function", "function": tool["function"]}
  var fnObj = newJObject()
  for k, val in tool.pairs:
    if k != "type":
      fnObj[k] = val
  %*{"type": "function", "function": fnObj}

proc renderQwen4Tools(tools: seq[JsonNode]): string =
  ## Render OpenAI tool definitions using Qwen4's XML <tools> specification block.
  result = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" &
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
  for tool in tools:
    let normalized = normalizeToolDefinition(tool)
    result.add($normalized & "\n")
  result.add("</tools>\n\nIf you choose to call a function, use exactly this format:\n" &
             "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n" &
             "{parameter-value}\n</parameter>\n</function>\n</tool_call>")

proc renderQwen4ToolCalls(calls: seq[ChatToolCall]): string =
  ## Render assistant tool calls into Qwen4's XML <tool_call><function=...><parameter=...> format.
  for tc in calls:
    result.add("<tool_call>\n<function=" & tc.name & ">\n")
    let trimmedArgs = tc.arguments.strip()
    if trimmedArgs.len > 0:
      try:
        let argsNode = parseJson(trimmedArgs)
        if argsNode.kind == JObject:
          for argName, argVal in argsNode.pairs:
            result.add("<parameter=" & argName & ">\n")
            if argVal.kind == JString:
              result.add(argVal.getStr())
            else:
              result.add($argVal)
            result.add("\n</parameter>\n")
      except CatchableError:
        discard
    result.add("</function>\n</tool_call>")

proc reorderQwen4ToolResults(turns: seq[ChatTurn]): seq[ChatTurn] =
  ## Reorder consecutive tool turns to match the preceding assistant turn's tool_call IDs when unambiguous.
  var callIds: seq[string]
  var pending: seq[tuple[pos: int, turn: ChatTurn]]
  var unresolved = false

  proc flushPending(dst: var seq[ChatTurn], items: var seq[tuple[pos: int, turn: ChatTurn]],
                    bad: var bool) =
    if items.len > 0:
      if not bad:
        items.sort(proc(a, b: tuple[pos: int, turn: ChatTurn]): int = cmp(a.pos, b.pos))
      for it in items:
        dst.add(it.turn)
      items.setLen(0)
    bad = false

  for t in turns:
    if t.role != "tool":
      flushPending(result, pending, unresolved)
      if t.role == "assistant":
        callIds.setLen(0)
        for tc in t.toolCalls:
          if tc.id.len > 0:
            callIds.add(tc.id)
      result.add(t)
    else:
      var matchPos = -1
      if t.toolCallId.len > 0:
        for idx, cid in callIds:
          if cid == t.toolCallId:
            matchPos = idx
            break
      if matchPos < 0:
        unresolved = true
      pending.add((matchPos, t))

  flushPending(result, pending, unresolved)

proc formatQwen4Messages(turns: seq[ChatTurn], opts: ChatFormatOptions): string =
  ## Format conversation turns with Qwen4's exact ChatML, reasoning-effort, and XML tool template.
  let effort = normalizeReasoningEffort(opts.reasoningEffort)
  result.add("<|im_start|>system\nReasoning effort is set to " & effort & ".")
  if opts.tools.len > 0:
    result.add("\n\n")
    result.add(renderQwen4Tools(opts.tools))
  if opts.responseFormatInstruction.len > 0:
    result.add("\n\n")
    result.add(opts.responseFormatInstruction)
  result.add("<|im_end|>\n")

  let orderedTurns = reorderQwen4ToolResults(turns)
  for t in orderedTurns:
    let role = if t.role == "developer": "system" else: t.role
    case role
    of "system", "user":
      result.add("<|im_start|>" & role & "\n" & t.content & "<|im_end|>\n")
    of "assistant":
      let reasoning = t.reasoning.strip()
      let content = t.content.strip()
      result.add("<|im_start|>assistant\n<think>")
      if effort == "off" and reasoning.len == 0:
        result.add("</think>")
      else:
        result.add(reasoning & "</think>")
      result.add(content)
      if t.toolCalls.len > 0:
        result.add(renderQwen4ToolCalls(t.toolCalls))
      result.add("<|im_end|>\n")
    of "tool":
      result.add("<|im_start|>tool\n" & t.content & "\n<|im_end|>\n")
    else:
      result.add("<|im_start|>" & role & "\n" & t.content & "<|im_end|>\n")

  if not opts.omitGenerationPrompt:
    result.add("<|im_start|>assistant\n<think>")
    if effort == "off":
      result.add("</think>")

proc formatChatMessages*(v: Vocab, turns: seq[ChatTurn],
                         opts: ChatFormatOptions = ChatFormatOptions()): string =
  ## Format multi-turn chat messages using the model's chat template and optional reasoning/tool settings.
  if turns.len == 0:
    return ""
  if v.chatTemplate.len == 0:
    var parts: seq[string]
    for t in turns:
      parts.add(t.content)
    return parts.join("\n")

  if isQwen4Template(v):
    return formatQwen4Messages(turns, opts)

  if v.chatTemplate.contains("<|start_header_id|>"):
    result = "<|begin_of_text|>"
    for t in turns:
      let role = if t.role == "developer": "system" else: t.role
      result.add("<|start_header_id|>" & role & "<|end_header_id|>\n\n" & t.content & "<|eot_id|>")
    if not opts.omitGenerationPrompt:
      result.add("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return

  if v.chatTemplate.contains("<|im_start|>"):
    for t in turns:
      let role = if t.role == "developer": "system" else: t.role
      result.add("<|im_start|>" & role & "\n" & t.content & "<|im_end|>\n")
    if not opts.omitGenerationPrompt:
      result.add("<|im_start|>assistant\n")
    return

  if v.chatTemplate.contains("<|user|>") and v.chatTemplate.contains("<|assistant|>"):
    let eosPiece = tokenToPiece(v, v.eosId)
    for t in turns:
      let role = if t.role == "developer": "system" else: t.role
      case role
      of "system":
        result.add("<|system|>\n" & t.content & eosPiece)
      of "assistant":
        result.add("<|assistant|>\n" & t.content & eosPiece)
      else:
        result.add("<|user|>\n" & t.content & eosPiece)
    if not opts.omitGenerationPrompt:
      result.add("<|assistant|>")
    return

  var parts: seq[string]
  for t in turns:
    parts.add(t.content)
  result = parts.join("\n")

proc formatChatPrompt*(v: Vocab, userText: string,
                       opts: ChatFormatOptions = ChatFormatOptions()): string =
  ## Format single-turn user text using the model's chat template.
  formatChatMessages(v, @[ChatTurn(role: "user", content: userText)], opts)
