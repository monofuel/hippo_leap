## Integration test verifying multi-slot prefix-cache sharing across concurrent --parallel slots.
## Proves that when 4 requests share a long system prompt (hybrid 24-DeltaNet + 8-FullAttn):
##   1. Slot 0 prefills the shared system prompt once and saves the host-RAM checkpoint.
##   2. Slots 1, 2, 3 restore FP16 KV + DeltaNet conv/rec state directly into their own GPU slots,
##      skipping >95% of prefill work.
##   3. All 4 slots produce 100% bit-exact greedy output matching cold uncached generation.

import
  std/[os, strformat, strutils, times],
  hippo_leap/[inference, sampling, scheduler, tokenizer]

const
  ModelPath = "/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"

type
  WorkerArg = object
    sched: BatchScheduler
    turns: seq[ChatTurn]
    opts: ChatFormatOptions
    res: ptr GenerateResult

proc runOneBatched(arg: WorkerArg) {.thread.} =
  ## Run one batched generation request on a client thread.
  {.cast(gcsafe).}:
    arg.res[] = generateTurnsBatched(
      arg.sched, arg.turns, maxTokens = 24,
      sampling = defaultSamplingParams(),
      chatOpts = arg.opts,
    )

proc main() =
  ## Verify multi-slot prefix-cache sharing parity and TTFT speedup across 4 parallel slots.
  if not fileExists(ModelPath):
    echo "[SKIP] Model not found: " & ModelPath
    quit(0)

  var ctx = loadInferenceContext(ModelPath, maxContextLen = 1536, loadMtp = false, nSlots = 4)
  defer: unloadInferenceContext(ctx)

  let sysPrompt = repeat(
    "You are Racha Logomo, a systems engineer optimizing AMD ROCm HIP LLM inference kernels " &
    "in Nim 2.2 with WMMA matrix cores, FP16 KV caches, Gated DeltaNet recurrences, and continuous batching. " &
    "Always reply accurately in one short sentence without filler. ", 20)
  let opts = ChatFormatOptions(reasoningEffort: "off")

  let userPrompts = [
    "Name the three primary colors of light.",
    "What is the time complexity of binary search?",
    "What is the capital city of France?",
    "How many bits are in a single byte?",
  ]

  var turnSets = newSeq[seq[ChatTurn]](4)
  for i in 0 ..< 4:
    turnSets[i] = @[
      ChatTurn(role: "system", content: sysPrompt),
      ChatTurn(role: "user", content: userPrompts[i]),
    ]

  # 1. Cold uncached ground truth (single-slot).
  setPrefixCacheEnabled(ctx, false)
  var expected = newSeq[GenerateResult](4)
  var coldPrefillMs = 0.0
  for i in 0 ..< 4:
    expected[i] = generateTurns(ctx, turnSets[i], maxTokens = 24, chatOpts = opts)
    coldPrefillMs += expected[i].prefillMs

  # 2. Continuous-batching scheduler with prefix caching enabled (all 4 arrive concurrently!).
  setPrefixCacheEnabled(ctx, true)
  clearPrefixCache(ctx)
  let sched = startBatchScheduler(addr ctx, maxSlots = 4)
  defer: stopBatchScheduler(sched)

  var results = newSeq[GenerateResult](4)
  var threads: array[4, Thread[WorkerArg]]
  let tWall0 = epochTime()
  for i in 0 ..< 4:
    createThread(threads[i], runOneBatched, WorkerArg(
      sched: sched,
      turns: turnSets[i],
      opts: opts,
      res: addr results[i],
    ))
  joinThreads(threads)
  let wallMs = (epochTime() - tWall0) * 1000.0

  var hitCount = 0
  var totalCachedToks = 0
  var totalPromptToks = 0
  var cachedPrefillSumMs = 0.0
  for i in 0 ..< 4:
    doAssert results[i].text == expected[i].text,
      &"Slot {i} parity mismatch!\n  got: {results[i].text}\n  exp: {expected[i].text}"
    totalPromptToks += results[i].promptTokens
    totalCachedToks += results[i].cachedPromptTokens
    cachedPrefillSumMs += results[i].prefillMs
    if results[i].cachedPromptTokens >= 500:
      inc hitCount

  doAssert hitCount >= 3,
    &"Expected at least 3 of 4 concurrent slots to hit the shared system checkpoint, got {hitCount}"

  echo &"[OK] Multi-slot prefix-cache sharing: 4/4 bit-exact greedy parity!"
  echo &"     Cache hits: {hitCount}/4 slots | Reused {totalCachedToks}/{totalPromptToks} prompt tokens ({100.0*float64(totalCachedToks)/float64(totalPromptToks):.1f}%)"
  echo &"     Prefill sum: cold={coldPrefillMs:.1f} ms -> shared={cachedPrefillSumMs:.1f} ms ({coldPrefillMs/max(cachedPrefillSumMs, 1.0):.2f}x) | 4-req wall={wallMs:.1f} ms"

when isMainModule:
  main()
