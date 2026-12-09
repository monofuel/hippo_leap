## Integration test verifying multi-slot continuous batched decode (B=1..4)
## against single-slot greedy ground truth on Qwen3.5-4B-Q4_K_M.gguf (hybrid DeltaNet + FullAttn).

import
  std/[os, strformat],
  ../src/hippo_leap/[model, tokenizer],
  ../src/hippo_leap/gpu/engine

const
  ModelPath = "/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"

proc argmaxHost(data: openArray[float32]): int32 =
  var bestIdx = 0
  var bestVal = data[0]
  for i in 1 ..< data.len:
    if data[i] > bestVal:
      bestVal = data[i]
      bestIdx = i
  int32(bestIdx)

proc main() =
  if not fileExists(ModelPath):
    echo "[SKIP] Model not found: ", ModelPath
    return

  var m = loadModel(ModelPath)
  let tok = loadVocab(m.gguf)
  let hp = m.hparams
  let prompts = [
    "Write a concise Nim proc that computes Fibonacci numbers iteratively.",
    "Explain the difference between a TCP socket and a UDP socket in three bullet points, focusing on reliability, ordering, and overhead.",
    "Summarize how rotary position embeddings work in transformer attention models, including why relative position information is preserved in the Q*K inner product.",
    "List five tips for writing fast GPU kernels on AMD RDNA3 GPUs, covering wave32 execution, LDS bank conflicts, coalesced global memory loads, register pressure, and kernel fusion.",
  ]
  let targetLens = [20, 26, 32, 32]
  let opts = ChatFormatOptions(reasoningEffort: "off")
  var promptToks = newSeq[seq[int32]](prompts.len)
  for i, p in prompts:
    let formatted = formatChatMessages(tok, @[ChatTurn(role: "user", content: p)], opts)
    promptToks[i] = tokenizeWithSpecial(tok, formatted, addSpecial = false)

  # 1) Ground truth: single-slot greedy decode for each prompt + B=1 throughput.
  var eng = initEngine(m, maxContextLen = 1024, loadMtp = false, nSlots = 4)
  defer: destroyEngine(eng)

  var expected = newSeq[seq[int32]](prompts.len)
  var b1GpuMs = 0.0
  var b1Toks = 0
  for i in 0 ..< prompts.len:
    let logits = forwardPrefillSlot(eng, hp, slot = 0, promptToks[i])
    var cur = argmaxHost(logits.data)
    expected[i].add(cur)
    for step in 1 ..< targetLens[i]:
      let (nextT, gMs) = forwardDecodeBatchGreedyTimed(eng, hp, @[0'i32], @[cur])
      cur = nextT[0]
      expected[i].add(cur)
      b1GpuMs += gMs
      inc b1Toks

  # 2) Batched continuous decode: prefill all 4 slots, decode B=4 -> B=3 -> B=2 -> B=1 dynamically!
  var got = newSeq[seq[int32]](prompts.len)
  var curTok = newSeq[int32](prompts.len)
  for i in 0 ..< prompts.len:
    let logits = forwardPrefillSlot(eng, hp, slot = i, promptToks[i])
    curTok[i] = argmaxHost(logits.data)
    got[i].add(curTok[i])

  var b4GpuMs = 0.0
  var b4Toks = 0
  var fullBatchGpuMs = 0.0
  var fullBatchToks = 0
  while true:
    var activeSlots: seq[int32]
    var activeToks: seq[int32]
    for i in 0 ..< prompts.len:
      if got[i].len < targetLens[i]:
        activeSlots.add(int32(i))
        activeToks.add(curTok[i])
    if activeSlots.len == 0:
      break
    let (nextToks, gMs) = forwardDecodeBatchGreedyTimed(eng, hp, activeSlots, activeToks)
    b4GpuMs += gMs
    b4Toks += activeSlots.len
    if activeSlots.len == 4:
      fullBatchGpuMs += gMs
      fullBatchToks += 4
    for j, sl in activeSlots:
      let sIdx = int(sl)
      curTok[sIdx] = nextToks[j]
      got[sIdx].add(nextToks[j])

  # Assert 100% bit-exact greedy parity across all 4 sequences!
  for i in 0 ..< prompts.len:
    doAssert got[i].len == expected[i].len,
      fmt"Slot {i} length mismatch: {got[i].len} vs {expected[i].len}"
    for j in 0 ..< expected[i].len:
      doAssert got[i][j] == expected[i][j],
        fmt"Slot {i} token mismatch at step {j}: got={got[i][j]} exp={expected[i][j]}"

  # 3) Also verify forwardDecodeBatchCandidatesTimed returns exact argmax and lossless candidates.
  let (argmaxIds, cands, _) = forwardDecodeBatchCandidatesTimed(eng, hp, @[0'i32, 1'i32, 2'i32, 3'i32],
                                                                curTok, deltaCutoff = 5.0'f32)
  doAssert argmaxIds.len == 4 and cands.len == 4
  for i in 0 ..< 4:
    doAssert cands[i].len >= 1, "expected >= 1 candidate for slot " & $i
    var bestId = cands[i][0][0]
    var bestVal = cands[i][0][1]
    for pair in cands[i]:
      if pair[1] > bestVal:
        bestVal = pair[1]
        bestId = pair[0]
    doAssert bestId == argmaxIds[i], fmt"Slot {i} candidate top mismatch: {bestId} vs {argmaxIds[i]}"

  let b1Tps = float(b1Toks) / (b1GpuMs / 1000.0)
  let b4Tps = float(b4Toks) / (b4GpuMs / 1000.0)
  let fullTps = float(fullBatchToks) / (fullBatchGpuMs / 1000.0)
  echo fmt"[OK] Multi-slot batched decode 100% bit-exact across 4 prompts (lens 20,26,32,32)"
  echo fmt"     B=1 GPU: {b1Tps:6.1f} tok/s | Continuous B=4->1: {b4Tps:6.1f} tok/s ({b4Tps/b1Tps:.2f}x) | Full B=4: {fullTps:6.1f} tok/s ({fullTps/b1Tps:.2f}x)"

when isMainModule:
  main()
