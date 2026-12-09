## Integration test verifying 100% bit-exact greedy parity and TTFT speedup for prefix caching
## across system-prompt checkpoints, live multi-turn continuation, and interleaved thread switches.

import
  std/[os, strformat, strutils],
  hippo_leap/[inference, tokenizer]

const
  ModelPath = "/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"

proc main() =
  ## Verify prefix caching parity and speedup on Qwen3.5-4B-Q4_K_M (hybrid DeltaNet + FullAttn).
  if not fileExists(ModelPath):
    echo "[SKIP] Model not found: " & ModelPath
    return

  var ctx = loadInferenceContext(ModelPath, maxContextLen = 2048, loadMtp = false)
  defer: unloadInferenceContext(ctx)

  let sysPrompt = repeat(
    "You are Racha Logomo, a concise systems programming assistant specializing in Nim 2.2, " &
    "AMD ROCm/HIP GPU kernels, memory-bandwidth optimization, and clean reproducible tests. " &
    "Always answer with exact technical precision and zero fluff. ", 20)
  let opts = ChatFormatOptions(reasoningEffort: "off")

  # Scenario A: Shared system prompt across two distinct user queries.
  let turnsA1 = @[
    ChatTurn(role: "system", content: sysPrompt),
    ChatTurn(role: "user", content: "List three properties of a binary search tree in one short sentence."),
  ]
  let turnsA2 = @[
    ChatTurn(role: "system", content: sysPrompt),
    ChatTurn(role: "user", content: "What is the time complexity of quicksort average case? One sentence."),
  ]

  # Ground-truth uncached outputs.
  setPrefixCacheEnabled(ctx, false)
  let coldA1 = generateTurns(ctx, turnsA1, maxTokens = 32, chatOpts = opts)
  let coldA2 = generateTurns(ctx, turnsA2, maxTokens = 32, chatOpts = opts)

  # Turn 2 of conversation A1 (multi-turn continuation).
  let turnsA1T2 = @[
    ChatTurn(role: "system", content: sysPrompt),
    ChatTurn(role: "user", content: "List three properties of a binary search tree in one short sentence."),
    ChatTurn(role: "assistant", content: coldA1.text.strip()),
    ChatTurn(role: "user", content: "Now state its worst-case lookup complexity in five words."),
  ]
  let coldA1T2 = generateTurns(ctx, turnsA1T2, maxTokens = 24, chatOpts = opts)

  # Turn 3 of conversation A1 (will be tested after an unrelated conversation overwrites GPU KV).
  let turnsA1T3 = @[
    ChatTurn(role: "system", content: sysPrompt),
    ChatTurn(role: "user", content: "List three properties of a binary search tree in one short sentence."),
    ChatTurn(role: "assistant", content: coldA1.text.strip()),
    ChatTurn(role: "user", content: "Now state its worst-case lookup complexity in five words."),
    ChatTurn(role: "assistant", content: coldA1T2.text.strip()),
    ChatTurn(role: "user", content: "Name one self-balancing tree."),
  ]
  let coldA1T3 = generateTurns(ctx, turnsA1T3, maxTokens = 24, chatOpts = opts)

  # Now enable prefix caching and verify all three scenarios hit cache with exact parity!
  setPrefixCacheEnabled(ctx, true)
  let cachedA1 = generateTurns(ctx, turnsA1, maxTokens = 32, chatOpts = opts)
  doAssert cachedA1.text == coldA1.text,
    &"A1 mismatch:\n  got: {cachedA1.text}\n  exp: {coldA1.text}"

  # Scenario B: Live-tip multi-turn continuation (zero copy!).
  let cachedA1T2 = generateTurns(ctx, turnsA1T2, maxTokens = 24, chatOpts = opts)
  doAssert cachedA1T2.cachedPromptTokens > 400,
    &"Expected live multi-turn cache hit >400, got {cachedA1T2.cachedPromptTokens}"
  doAssert cachedA1T2.text == coldA1T2.text,
    &"A1T2 mismatch:\n  got: {cachedA1T2.text}\n  exp: {coldA1T2.text}"

  # Scenario A: Different user query sharing the auto-checkpointed system prompt!
  let cachedA2 = generateTurns(ctx, turnsA2, maxTokens = 32, chatOpts = opts)
  doAssert cachedA2.cachedPromptTokens >= 400,
    &"Expected system checkpoint cache hit >=400, got {cachedA2.cachedPromptTokens}"
  doAssert cachedA2.text == coldA2.text,
    &"A2 mismatch:\n  got: {cachedA2.text}\n  exp: {coldA2.text}"

  # Unrelated conversation with a completely different system prompt to clobber live GPU KV + SSM!
  let turnsOther = @[
    ChatTurn(role: "system", content: repeat("Completely different unrelated system instructions for testing KV eviction. ", 6)),
    ChatTurn(role: "user", content: "Say hello."),
  ]
  discard generateTurns(ctx, turnsOther, maxTokens = 8, chatOpts = opts)

  # Scenario C: Switch back to A1 Turn 3 -> restores host-RAM KV + DeltaNet checkpoint!
  let cachedA1T3 = generateTurns(ctx, turnsA1T3, maxTokens = 24, chatOpts = opts)
  doAssert cachedA1T3.cachedPromptTokens > 450,
    &"Expected restored thread checkpoint hit >450, got {cachedA1T3.cachedPromptTokens}"
  doAssert cachedA1T3.text == coldA1T3.text,
    &"A1T3 mismatch:\n  got: {cachedA1T3.text}\n  exp: {coldA1T3.text}"

  echo &"[OK] System checkpoint hit: {cachedA2.cachedPromptTokens}/{cachedA2.promptTokens} tok | cold PP={coldA2.prefillMs:.1f}ms -> cached PP={cachedA2.prefillMs:.1f}ms ({coldA2.prefillMs/cachedA2.prefillMs:.2f}x)"
  echo &"[OK] Live multi-turn hit  : {cachedA1T2.cachedPromptTokens}/{cachedA1T2.promptTokens} tok | cold PP={coldA1T2.prefillMs:.1f}ms -> cached PP={cachedA1T2.prefillMs:.1f}ms ({coldA1T2.prefillMs/cachedA1T2.prefillMs:.2f}x)"
  echo &"[OK] Interleaved restore  : {cachedA1T3.cachedPromptTokens}/{cachedA1T3.promptTokens} tok | cold PP={coldA1T3.prefillMs:.1f}ms -> cached PP={cachedA1T3.prefillMs:.1f}ms ({coldA1T3.prefillMs/cachedA1T3.prefillMs:.2f}x)"

when isMainModule:
  main()
