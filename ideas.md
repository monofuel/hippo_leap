# hippo_leap Research Ideas

Durable candidate queue and experiment ledger for [goal.md](goal.md).
Keep the actionable queue at the top (~60 lines) and append completed experiment
verdicts below. Failed experiments remain here as negative evidence.

## Candidate queue

1. **Codebase audit & cleanup:** Remove dead megakernel paths/hints, fix the
   broken `naive` backend (`forwardDecodeTokenTimed`), and establish a clean
   shared architecture between GGUF loading, quantization, and Hippo kernels.
2. **Baseline `llama.cpp` numbers on Azem:** Measure decode/prefill tok/s for
   `Qwen3.5-4B`, `Qwen3.6-35B-A3B`, and `Qwen4-35B-A3B` on Azem to anchor our
   targets and bandwidth roofline.
3. **Stepping stone 1 — `Qwen3.5-4B` (`qwen35`):** Implement GGUF loading +
   Gated DeltaNet recurrent layer + hybrid attention parity against `llama.cpp`.
4. **Stepping stone 2 — `Qwen3.6-27B` (`qwen35`):** Scale validation and
   bandwidth optimization on Azem.
5. **Stepping stone 3 — `Qwen3.6-35B-A3B` (`qwen35moe`):** Add sparse MoE
   routing + shared expert kernels via Hippo; benchmark against `llama.cpp`.
6. **Target — `Qwen4-35B-A3B` (`qwen4exp`):** Add Hyper-Connections, sparse
   attention indexer, n-gram/Engram lookup, split-GGUF support, and optional MTP;
   optimize decode/prefill on Azem and validate against Monofuel's fine-tunes.

## Experiment log

For each completed experiment record:
- Date
- Hypothesis
- Baseline commit / machine / model / quant
- Exact change (and any `hippo` branch/worktree dependency)
- Measured evidence (parity check + decode/prefill tok/s vs baseline & `llama.cpp`)
- Verdict: `promote` | `revise` | `reject` | `wait`
- Next candidate
