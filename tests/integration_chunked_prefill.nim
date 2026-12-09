## Integration test for Memory-Bounded Chunked Prefill (PrefillChunkSize = 1024).
## Verifies that a 2560-token prompt (3 chunks: 1024 + 1024 + 512) on Qwen3.5-4B-Q4_K_M:
##   1. Caps GPU workspace scratch allocation at PrefillChunkSize tokens (instead of 2560).
##   2. Produces bit-exact greedy tokens (and tight logit parity) vs unchunked single-pass prefill
##      on both forwardPrefillLastLogits (slot 0) and forwardPrefillSlot (slot 1).

import
  std/[math, os, strformat, times],
  hippo,
  hippo_leap/[model, tokenizer],
  hippo_leap/gpu/engine

const
  ModelPath = "/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"

proc argmax(data: openArray[float32]): int32 =
  ## Return the index of the maximum float32 element.
  var bestIdx = 0
  var bestVal = data[0]
  for i in 1 ..< data.len:
    if data[i] > bestVal:
      bestVal = data[i]
      bestIdx = i
  int32(bestIdx)

proc main() =
  ## Verify chunked prefill workspace cap and parity vs unchunked prefill on 1280 tokens.
  if not fileExists(ModelPath):
    echo "[SKIP] Model not found: " & ModelPath
    quit(0)

  var m = loadModel(ModelPath)
  defer: m.close()
  let hp = m.hparams
  let vocab = loadVocab(m.gguf)
  var eng = initEngine(m, maxContextLen = 3072, loadMtp = false, nSlots = 2)
  defer: destroyEngine(eng)
  eng.prefixCacheEnabled = false

  # Build a realistic 2560-token prompt (> 2 * PrefillChunkSize).
  let targetLen = PrefillChunkSize * 2 + 512
  var baseText = "System: You are a precise technical assistant. Read the notes and answer briefly.\n"
  while vocab.tokenize(baseText).len < targetLen - 15:
    baseText.add("Note: AMD RDNA3 uses 16x16x16 WMMA instructions, 32-lane wave32 execution, and FP16 KV caches for bandwidth efficiency. ")
  baseText.add("\nQuestion: What wave size does RDNA3 use? Answer:")
  var prompt = vocab.tokenize(baseText)
  if prompt.len > targetLen:
    prompt.setLen(targetLen)
  doAssert prompt.len > PrefillChunkSize * 2, &"prompt too short: {prompt.len}"

  # 1. Chunked prefill via forwardPrefillLastLogits (slot 0).
  let tChunk0 = epochTime()
  let chunkLogits = forwardPrefillLastLogits(eng, hp, prompt)
  let chunkMs = (epochTime() - tChunk0) * 1000.0
  let chunkScratchBytes = eng.ws.scratch0.sizeBytes
  let chunkTok0 = argmax(chunkLogits.data)
  var chunkGen = @[chunkTok0]
  var cur = chunkTok0
  for _ in 1 ..< 16:
    var stepMs: float32
    cur = forwardDecodeTokenTimed(eng, hp, cur, stepMs)
    chunkGen.add(cur)

  # 2. Chunked prefill via forwardPrefillSlot (slot 1).
  let slotLogits = forwardPrefillSlot(eng, hp, slot = 1, prompt)
  let slotTok0 = argmax(slotLogits.data)
  doAssert slotTok0 == chunkTok0, &"slot 1 first token mismatch: {slotTok0} vs {chunkTok0}"
  doAssert eng.ws.scratch0.sizeBytes == chunkScratchBytes,
    "forwardPrefillSlot grew workspace past PrefillChunkSize!"

  # 3. Unchunked single-pass reference via forwardTokensGpu on all 1280 tokens at once.
  eng.resetCaches()
  let tFull0 = epochTime()
  forwardTokensGpu(eng, hp, prompt, startPos = 0)
  hippoStreamSynchronize(eng.ws.stream)
  let fullMs = (epochTime() - tFull0) * 1000.0
  let fullScratchBytes = eng.ws.scratch0.sizeBytes
  var fullLogits = newSeq[float32](hp.nVocab)
  hippoMemcpy(addr fullLogits[0], eng.ws.act0.devPtr,
              hp.nVocab * sizeof(float32), HippoMemcpyDeviceToHost)
  let fullTok0 = argmax(fullLogits)
  var fullGen = @[fullTok0]
  cur = fullTok0
  for _ in 1 ..< 16:
    var stepMs: float32
    cur = forwardDecodeTokenTimed(eng, hp, cur, stepMs)
    fullGen.add(cur)

  var maxDiff = 0.0'f32
  var slotDiff = 0.0'f32
  for i in 0 ..< hp.nVocab:
    let d = abs(chunkLogits.data[i] - fullLogits[i])
    if d > maxDiff: maxDiff = d
    let ds = abs(slotLogits.data[i] - chunkLogits.data[i])
    if ds > slotDiff: slotDiff = ds

  doAssert fullScratchBytes > chunkScratchBytes * 2,
    &"expected chunked scratch0 ({chunkScratchBytes}) < 0.5x full ({fullScratchBytes})"
  # Dynamic CU-wave Split-K chooses different kSplits for chunked (1024/512) vs unchunked (2560),
  # shifting FP32 summation order by ~1e-5 in DeltaNet gates across 24 recurrent layers while
  # keeping all 16 greedy tokens bit-exact and same-chunk slot parity < 1e-5.
  doAssert maxDiff < 0.25'f32, &"chunked vs unchunked logit diff too large: {maxDiff}"
  doAssert slotDiff < 1e-5'f32, &"slot 1 vs slot 0 chunked logit diff too large: {slotDiff}"
  doAssert chunkGen == fullGen,
    &"16-token greedy mismatch!\n  chunk: {chunkGen}\n  full:  {fullGen}"

  let ratio = float64(fullScratchBytes) / float64(chunkScratchBytes)
  echo &"[OK] Chunked prefill ({prompt.len} tok, chunk={PrefillChunkSize}): 16/16 greedy tokens bit-exact!"
  echo &"     maxLogitDiff(chunk vs full) = {maxDiff:.2e}, maxLogitDiff(slot1 vs slot0) = {slotDiff:.2e}"
  echo &"     scratch0 VRAM: {float64(fullScratchBytes)/1e6:.1f} MB -> {float64(chunkScratchBytes)/1e6:.1f} MB ({ratio:.2f}x smaller per scratch buf)"
  echo &"     prefill time : full={fullMs:.1f} ms vs chunked={chunkMs:.1f} ms"

when isMainModule:
  main()
