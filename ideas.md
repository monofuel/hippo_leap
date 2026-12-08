# hippo_leap Research Ideas

Durable candidate queue and experiment ledger for [goal.md](goal.md).
Keep the actionable queue at the top (~60 lines) and append completed experiment
verdicts below. Failed experiments remain here as negative evidence.

## Candidate queue

1. **Vectorized GEMV (`BF16` + `Q4_K` + `Q6_K`) & 2-row/warp ILP:**
   - Profile Qwen4-35B-A3B per-op decode time on Azem (`gfx1151`).
   - Hyper-Connections `BF16` GEMVs are ~0.68 GB/tok (~25% of total Qwen4 bandwidth) and currently use scalar 16-bit loads (`1 uint16/lane`). Vectorize to 4x BF16 (`2x uint32`) with multi-row-per-warp `x` reuse.
   - Factor `d1/m1` and `dScale` out of `q4kRowDot`/`q6kRowDot` inner loops and process 2 rows/warp in `linearQ4K`, `linearQ6K`, and fused MoE kernels to double memory-level parallelism and cut `output.weight` (417 MB `Q6_K`) latency.
2. **HIP Graph capture for Qwen4 decode (dogfooding `hippo`):**
   - Replace `startPos: cint` kernel arg with a 4-byte device `posBuf` updated via `hippoMemcpyAsync`, then capture the 40-layer Qwen4 decode step via `hippoStreamBeginCapture` / `hippoGraphLaunch` to eliminate ~550 launches/token overhead on Azem.
3. **Zero-copy host-mapped weights on Azem (`../hippo` branch):**
   - Add `hippoHostRegister` / `hippoHostUnregister` (and `hippoLoadU64`) on a `../hippo` feature branch so Azem's unified 128 GB LPDDR5X maps GGUF weights directly (1x RAM instead of 2x RAM, instant load). Ask Monofuel before merging/pushing to `hippo` `master`.
4. **Batched prefill & split-GGUF / fine-tune validation:**
   - Validate split-GGUF `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and `monofuel/racha-qwen4-35b-a3b-v9` once export finishes.
   - Add tiled multi-token GEMM / RDNA3.5 WMMA prefill (`hippoWmmaF32_16x16x16_f16`) to close the gap to `llama.cpp` `pp128 = 727 tok/s` on Azem.

## Experiment log

For each completed experiment record:
- Date
- Hypothesis
- Baseline commit / machine / model / quant
- Exact change (and any `hippo` branch/worktree dependency)
- Measured evidence (parity check + decode/prefill tok/s vs baseline & `llama.cpp`)
- Verdict: `promote` | `revise` | `reject` | `wait`
- Next candidate

### 2026-12-08 — Phase 1: `llama.cpp` (`0a59041`) baselines on Azem (`gfx1151`, ROCm 7.2.53210)
- **Hypothesis:** Establish reference `llama.cpp` HIP decode/prefill throughput and greedy parity strings across the stepping-stone ladder.
- **Measured evidence (`llama-bench`, `ngl=99`):**
  - `Qwen3.5-4B-Q4_K_M.gguf` (2.51 GiB): `pp128 = 1677.72 ± 208.38 tok/s`, `tg64 = 67.62 ± 0.10 tok/s`
  - `Qwen3.6-35B-A3B-Q4_K_M.gguf` (19.70 GiB, `fa=1`): `pp128 = 1031.34 ± 57.73 tok/s`, `tg64 = 56.02 ± 21.31 tok/s`
  - `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` (33.52 GiB, `fa=1`, `-ot per_layer_token_embd=CPU`): `pp128 = 727.26 ± 52.80 tok/s`, `tg64 = 44.08 ± 0.13 tok/s`
- **Verdict:** `promote` (anchor targets recorded).

### 2026-12-08 — Phase 2 & 3: Pure-Hippo `HippoEngine` (Qwen3.5, Qwen3.6 MoE, Qwen4 `qwen4exp`)
- **Hypothesis:** Replacing the broken/OOM legacy backends with a modular 100% pure-Hippo engine (`src/hippo_leap/gpu/*`) featuring quantized GPU embeddings, fused 3-launch GPU MoE (zero host syncs), Hyper-Connections, host-mmap'd `per_layer_token_embd` (saves 14.1 GB VRAM), and QSA sparse attention will run the entire ladder including Qwen4-35B-A3B with exact parity.
- **Baseline / Machine:** `high-steel` (RX 7900 XTX `gfx1100`, 24 GB VRAM, ROCm 7.2.3); stock `hippo 0.17.0` (`689b623`).
- **Measured evidence:**
  - `make test` + `make test-kernels` (`HippoRuntime:SIMPLE` CPU) + GPU kernel tests (`HippoRuntime:HIP`): PASS.
  - `Qwen3.5-4B-Q4_K_M.gguf`: 24/24 bit-exact greedy parity vs `llama.cpp`; 52.30 tok/s GPU.
  - `Qwen3.6-27B-Q4_K_M.gguf`: 24/24 bit-exact greedy parity vs `llama.cpp`.
  - `Qwen3.6-35B-A3B-Q4_K_M.gguf`: fits in 24 GB VRAM (legacy `naive.nim` OOM'd); 52.39 tok/s GPU; layer-0 FP32 matmul verified exact to 5 decimals against FP64 CPU reference (diff vs `llama.cpp` is `llama.cpp`'s 8-bit `Q8_K`/`Q8_1` activation quantization); fixed shared-memory barrier bug in `moeTopKKernel`.
  - `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`: fits in 21.5 GB VRAM on 7900 XTX (14.1 GB `per_layer_token_embd` kept host-mmap'd, 8 KB/tok uploaded); **24/24 bit-exact greedy parity vs `llama.cpp`**; `39.94 ± 0.14 tok/s` GPU (`39.07 ± 0.14 tok/s` wall) unoptimized.
- **Verdict:** `promote` (Phase 2 & 3 complete; moving to Azem baselines & Phase 4 optimization).
- **Next candidate:** Azem baseline measurement + per-op Qwen4 profiling + vectorized `BF16`/`Q4_K`/`Q6_K` GEMV kernels.
