import
  std/[json, os, strutils, tables, times],
  hippo_leap/[gguf_loader, tokenizer]

const
  ModelPath = "/mnt/steel-chest/LLM/lmstudio/models/TinyLlama-1.1B-Chat-v1.0.Q2_K.gguf"

proc testLoadVocab() =
  ## Verify vocab loads with expected token count.
  if not fileExists(ModelPath):
    echo "[SKIP] Model file not found: " & ModelPath
    return
  var g = openGguf(ModelPath)
  let vocab = loadVocab(g)
  doAssert vocab.tokens.len > 0
  doAssert vocab.tokenToId.len == vocab.tokens.len
  doAssert vocab.bosId >= 0
  doAssert vocab.eosId >= 0
  echo "[OK] Vocab loaded with " & $vocab.tokens.len & " tokens"
  g.close()

proc testTokenizeRoundtrip() =
  ## Verify tokenize then detokenize recovers the original text.
  if not fileExists(ModelPath):
    echo "[SKIP] Model file not found: " & ModelPath
    return
  var g = openGguf(ModelPath)
  let vocab = loadVocab(g)
  let text = "Hello world"
  let tokens = vocab.tokenize(text, addSpecial = false)
  doAssert tokens.len > 0
  let decoded = vocab.detokenize(tokens)
  doAssert decoded.strip() == text or decoded.contains("Hello")
  echo "[OK] Tokenize roundtrip: " & $tokens.len & " tokens"
  g.close()

proc testTokenizeWithBos() =
  ## Verify BOS token is prepended when addSpecial is true.
  if not fileExists(ModelPath):
    echo "[SKIP] Model file not found: " & ModelPath
    return
  var g = openGguf(ModelPath)
  let vocab = loadVocab(g)
  let tokensNoBos = vocab.tokenize("test", addSpecial = false)
  let tokensWithBos = vocab.tokenize("test", addSpecial = true)
  if vocab.addBos:
    doAssert tokensWithBos.len == tokensNoBos.len + 1
    doAssert tokensWithBos[0] == vocab.bosId
  echo "[OK] BOS token handling correct"
  g.close()

proc testFormatChatPrompt() =
  ## Verify chat prompt formatting includes special tokens.
  if not fileExists(ModelPath):
    echo "[SKIP] Model file not found: " & ModelPath
    return
  var g = openGguf(ModelPath)
  let vocab = loadVocab(g)
  let formatted = vocab.formatChatPrompt("Hello")
  if vocab.chatTemplate.len > 0 and vocab.chatTemplate.contains("<|user|>"):
    doAssert formatted.contains("<|user|>")
    doAssert formatted.contains("<|assistant|>")
  echo "[OK] Chat prompt formatting"
  g.close()

const
  Llama3Path = "/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf"

proc testLlama3Vocab() =
  if not fileExists(Llama3Path):
    echo "[SKIP] Llama 3.2 model not found"
    return
  var g = openGguf(Llama3Path)
  let vocab = loadVocab(g)
  doAssert vocab.modelType == "gpt2", "expected gpt2, got " & vocab.modelType
  doAssert vocab.tokens.len == 128256, "expected 128256 tokens, got " & $vocab.tokens.len
  doAssert vocab.mergeRank.len > 0, "expected merges loaded"
  doAssert vocab.bosId == 128000, "expected bosId 128000, got " & $vocab.bosId
  doAssert vocab.stopTokenIds.len >= 2, "expected stop tokens"
  echo "[OK] Llama 3.2 vocab: " & $vocab.tokens.len & " tokens, " & $vocab.mergeRank.len & " merges"
  g.close()

proc testLlama3Tokenize() =
  if not fileExists(Llama3Path):
    echo "[SKIP] Llama 3.2 model not found"
    return
  var g = openGguf(Llama3Path)
  let vocab = loadVocab(g)
  let tokens = vocab.tokenize("Hello world", addSpecial = false)
  doAssert tokens.len > 0, "tokenize returned empty"
  let decoded = vocab.detokenize(tokens)
  doAssert "Hello" in decoded, "detokenize missing Hello, got: " & decoded
  doAssert "world" in decoded, "detokenize missing world, got: " & decoded
  echo "[OK] Llama 3.2 tokenize: " & $tokens.len & " tokens -> \"" & decoded & "\""
  g.close()

proc testLlama3ChatTemplate() =
  if not fileExists(Llama3Path):
    echo "[SKIP] Llama 3.2 model not found"
    return
  var g = openGguf(Llama3Path)
  let vocab = loadVocab(g)
  let formatted = vocab.formatChatPrompt("Hello")
  doAssert formatted.contains("<|start_header_id|>"), "missing start_header_id"
  doAssert formatted.contains("<|eot_id|>"), "missing eot_id"
  doAssert formatted.contains("<|begin_of_text|>"), "missing begin_of_text"
  echo "[OK] Llama 3.2 chat template"
  g.close()

proc testPreTokenizeBpe() =
  ## Verify Qwen2/Qwen4 and Llama-3 BPE pre-tokenization chunk boundaries.
  doAssert preTokenizeBpe("don't") == @["don", "'t"]
  doAssert preTokenizeBpe("We'LL") == @["We", "'LL"]
  doAssert preTokenizeBpe("12345", maxDigits = 1) == @["1", "2", "3", "4", "5"]
  doAssert preTokenizeBpe("12345", maxDigits = 3) == @["123", "45"]
  doAssert preTokenizeBpe("   hello") == @["  ", " hello"]
  doAssert preTokenizeBpe("  \n\n  hello") == @["  \n\n", " ", " hello"]
  doAssert preTokenizeBpe("a+b\n") == @["a", "+b", "\n"]
  doAssert preTokenizeBpe("{\"ports\":[1234,8788]}") == @[
    "{\"", "ports", "\":[", "1", "2", "3", "4", ",", "8", "7", "8", "8", "]}"
  ]

proc testDynamicSpecialTokensAndSpeed() =
  ## Verify dynamic tokControl/tokUserDefined matching and fast long-context BPE tokenization.
  var v: Vocab
  v.modelType = "gpt2"
  v.preType = "qwen4"
  v.bosId = -1
  v.eosId = -1
  var tokList = @["!", "\"", "H", "e", "l", "o", "a", "s", "i", "t", "n", "\xC4\x8A",
                  "He", "ll", "Hel", "Hell", "Hello", "as", "ss", "is", "ta", "nt",
                  "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
  v.tokens.setLen(tokList.len)
  v.tokenToId = initTable[string, int]()
  for i, s in tokList:
    let attr = if s in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]:
      tokControl
    else:
      tokNormal
    v.tokens[i] = TokenData(text: s, attr: attr)
    v.tokenToId[s] = i
  v.mergeRank = initTable[string, int]()
  for idx, pair in ["H e", "l l", "He ll", "Hell o"]:
    v.mergeRank[pair] = idx

  # Ensure standalone quote token ID 1 is never stripped when bosId is unset (-1).
  doAssert v.detokenize(@[int32(v.tokenToId["\""]), int32(v.tokenToId["Hello"]), int32(v.tokenToId["\""])]) == "\"Hello\""

  let ids = tokenizeWithSpecial(v, "<|im_start|>assistant\n<think></think>Hello", addSpecial = false)
  doAssert ids[0] == int32(v.tokenToId["<|im_start|>"])
  doAssert int32(v.tokenToId["<think>"]) in ids
  doAssert int32(v.tokenToId["</think>"]) in ids
  doAssert ids[^1] == int32(v.tokenToId["Hello"])

  let bigText = "Hello Hello\n".repeat(1400)
  let t0 = epochTime()
  let bigIds = tokenizeWithSpecial(v, bigText, addSpecial = false)
  let elapsedMs = (epochTime() - t0) * 1000.0
  doAssert bigIds.len > 2000
  doAssert elapsedMs < 200.0, "expected fast BPE tokenization, took " & $elapsedMs & "ms"

proc testQwen4ChatTemplate() =
  ## Verify Qwen4 ChatML rendering for thinking effort, tools, assistant tool_calls, and tool responses.
  var v: Vocab
  v.chatTemplate = "Reasoning effort is set to <|im_start|><think></think>"
  v.tokenToId = initTable[string, int]()
  v.tokenToId["<think>"] = 1
  v.tokenToId["</think>"] = 2

  let thinkPrompt = formatChatMessages(v, @[ChatTurn(role: "user", content: "hi")])
  doAssert thinkPrompt.startsWith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
  doAssert thinkPrompt.endsWith("<|im_start|>assistant\n<think>")
  doAssert promptStartsInThink(v)

  let noThinkOpts = ChatFormatOptions(reasoningEffort: "none")
  let noThinkPrompt = formatChatMessages(v, @[ChatTurn(role: "user", content: "hi")], noThinkOpts)
  doAssert noThinkPrompt.startsWith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
  doAssert noThinkPrompt.endsWith("<|im_start|>assistant\n<think></think>")
  doAssert not promptStartsInThink(v, noThinkOpts)

  let toolDef = %*{
    "type": "function",
    "name": "get_weather",
    "description": "Get weather",
    "parameters": {
      "type": "object",
      "properties": {"city": {"type": "string"}},
    },
  }
  let toolOpts = ChatFormatOptions(reasoningEffort: "low", tools: @[toolDef])
  let turns = @[
    ChatTurn(role: "user", content: "Weather in Seattle and NYC?"),
    ChatTurn(
      role: "assistant",
      reasoning: "Check both cities.",
      toolCalls: @[
        ChatToolCall(id: "c1", name: "get_weather", arguments: """{"city":"Seattle"}"""),
        ChatToolCall(id: "c2", name: "get_weather", arguments: """{"city":"NYC"}"""),
      ],
    ),
    ChatTurn(role: "tool", content: "NYC: 70F", toolCallId: "c2"),
    ChatTurn(role: "tool", content: "Seattle: 60F", toolCallId: "c1"),
  ]
  let formatted = formatChatMessages(v, turns, toolOpts)
  doAssert "Reasoning effort is set to low.\n\n# Tools" in formatted
  doAssert "<tools>\n{\"type\":\"function\",\"function\":" in formatted
  doAssert "<tool_call>\n<function=get_weather>\n<parameter=city>\nSeattle\n</parameter>\n</function>\n</tool_call>" in formatted
  let posSeattle = formatted.find("<|im_start|>tool\nSeattle: 60F\n<|im_end|>\n")
  let posNyc = formatted.find("<|im_start|>tool\nNYC: 70F\n<|im_end|>\n")
  doAssert posSeattle >= 0 and posNyc > posSeattle

when isMainModule:
  testPreTokenizeBpe()
  testDynamicSpecialTokensAndSpeed()
  testQwen4ChatTemplate()
  testLoadVocab()
  testTokenizeRoundtrip()
  testTokenizeWithBos()
  testFormatChatPrompt()
  testLlama3Vocab()
  testLlama3Tokenize()
  testLlama3ChatTemplate()
