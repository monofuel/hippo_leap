# Qwen4 Parity & Logic Audit (`racha-qwen4-35b-a3b-v9-Q4_K_XL.gguf`)

Audit of `hippo_leap` commit `cdbec82` on Azem (`gfx1151`, ROCm) against `llama.cpp-linux-x86_64-vulkan-avx2@2.86.0` using the same GGUF:
`/mnt/steel-chest/LLM/lmstudio/models/monofuel/racha-qwen4-35b-a3b-v9/racha-qwen4-35b-a3b-v9-Q4_K_XL.gguf` (`31.39 GiB`, `1054` tensors, `MTP=6`, `PLE=IQ4_NL`, `Q6_K` sensitive projections, `Q8_0` `ssm_alpha`/`ssm_beta`, `Q4_K` routed experts and Hyper-Connections).

Raw parity artifacts and repro script live in `racha_flywheel`:
- `/mnt/steel-chest/Monolab/Home/racha/src/racha_flywheel/runs/20261208-qwen4-perf-sweep/hippo_leap_parity.py`
- `/mnt/steel-chest/Monolab/Home/racha/src/racha_flywheel/runs/20261208-qwen4-perf-sweep/hippo_leap_parity.json`

## Summary Verdict

**Core GPU kernels, MTP speculative decoding rollback, and QSA sparse attention past 2,048 tokens are clean.** Every observed quality or parity divergence traced back to the **tokenizer (`src/hippo_leap/tokenizer.nim`)** and the **HTTP request handler (`src/hippo_leap/handlers.nim`)**.

## Verified Passing

| Check | Result | Details |
| --- | --- | --- |
| `hippo_leap --mtp 0` vs `--mtp 2` lossless parity | **PASS (5/5)** | 100% character-for-character identical outputs across Nim Fibonacci (`715` ch), Nim LRU (`773` ch), bat-and-ball math (`531` ch), strict JSON (`140` ch), and long-context needle recall. Zero DeltaNet / QSA KV rollback drift (`71.2%` draft acceptance, `35.6 -> 52.5 tok/s` GPU on `Q4_K_XL`, `0.8s` warm load). |
| QSA sparse attention past `2,048`-token budget | **PASS** | `4,362`-token prompt (`--context 8192 --mtp 2`) with `EarlySecretKey = "COBALT-4829-EARLY"` (~token 120) and `LateSecretKey = "AMBER-9317-LATE"` (~token 4,200): both needles recalled accurately strictly inside the generated output. |
| Raw greedy token parity (`temperature=0`, `repeat_penalty=1.0`) | **PASS** | On `"The capital of France is"` (`--raw`), identical tokenization (`[760, 6511, 314, 9338, 369]`) and matching continuation (`" Paris, and the capital of..."`). |
| Task correctness (single-turn) | **PASS (3/4)** | `nim_fib_think` compiled and passed assertions (`nim c -r` exit `0`); `math_logic` returned `$0.05`; `json_strict` returned exact valid JSON `{"host":"azem","ports":[1234,8788],"healthy":true}`. The 1 failure (`nim_lru_think`) was caused by Issue #3 below. |

## Issues to Fix

### 1. Missing Qwen4 special tokens in `tokenizeWithSpecial`
- **Where:** `src/hippo_leap/tokenizer.nim` (`tokenizeWithSpecial`, lines ~334–340)
- **Bug:** Hardcodes a 12-item special-token list that omits Qwen4 control/user-defined tokens including `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`.
- **Repro:**
  ```bash
  ./hippo_leap tokenize -m /mnt/steel-chest/LLM/lmstudio/models/monofuel/racha-qwen4-35b-a3b-v9/racha-qwen4-35b-a3b-v9-Q4_K_XL.gguf $'<|im_start|>assistant\n<think></think>Hello'
  ```
- **Observed:** 8 tokens — `<think></think>Hello` splits into ordinary subwords `[13314] <th`, `[741] ink`, `[1419] ></`, `[26003] think`, `[76759] >Hello`.
- **Expected:** `<think>` and `</think>` emit their single GGUF control/user-defined token IDs, followed by `Hello` as its own token.
- **Fix:** Populate `specials` dynamically from `v.tokens` where `attr in {tokControl, tokUserDefined}` (and non-empty text), sorted longest-first (or via a trie/Aho-Corasick pass), rather than a hardcoded list.

### 2. Missing BPE pre-tokenization regex + $O(N^2)$ merge loop in `tokenizeBpe`
- **Where:** `src/hippo_leap/tokenizer.nim` (`tokenizeBpe`, lines ~286–315)
- **Bug:**
  1. Runs BPE merges across the entire input string at once without Qwen's GPT-2/tiktoken pre-tokenization split (`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`). This merges across punctuation, digit, and whitespace boundaries (e.g., `>Hello` merged into a single token `[76759]` above), causing subtle prompt token ID drift vs `llama.cpp` on code, JSON, and numbers.
  2. The `while parts.len >= 2` linear scan + `parts.delete(bestIdx + 1)` over the entire prompt is $O(N^2)$: tokenizing a `4,362`-token (~15 KB) prompt takes tens of seconds on CPU before GPU prefill even begins.
- **Fix:** Split each non-special span using Qwen/GPT-2 pre-tokenization chunks first, then run BPE merges per chunk (with a priority queue / linked-list bigram merger like `tokenizeSpm`, or caching common word chunks). That fixes both token-ID parity with `llama.cpp` and makes long-context tokenization effectively instantaneous.

### 3. `formatChatPrompt` omits Qwen4's `<think>` / `<think></think>` assistant prefix
- **Where:** `src/hippo_leap/tokenizer.nim` (`formatChatPrompt`, lines ~408–416)
- **Bug:** Ends ChatML generation prompts with `<|im_start|>assistant\n`, whereas Qwen4's Jinja template ends with:
  - Think enabled (`low` / `high` / `xhigh`): `<|im_start|>assistant\n<think>`
  - Think disabled (`reasoning_effort = "none"` / `off`): `<|im_start|>assistant\n<think></think>`
- **Impact:** On `nim_lru_think`, omitting `<think>` allowed the model to self-emit `<think></think>` and jump straight into code without reasoning, hallucinating `DoublyLinkedQueue` from `std/lists` (failed `nim c`). `llama.cpp` injected `<think>`, reasoned cleanly, and produced a valid solution. Also caused missing leading newline right after `<think>` on `math_logic` and `json_strict`.
- **Fix:** Append `<think>` (or `<think></think>` when `reasoning_effort == "none"` / thinking disabled) when formatting Qwen4 prompts, once Issue #1 ensures those tokens map to their special token IDs.

### 4. HTTP API gaps blocking full agentic & Switchyard benchmarks
- **Where:** `src/hippo_leap/handlers.nim` (lines ~38–101), `src/hippo_leap/server.nim`
- **Current state:** `chatCompletionsHandler` only extracts text from the last `user` message (`extractText`), drops `system` messages and multi-turn conversation history, ignores `tools` / tool responses / `reasoning_effort` / sampling params (`temperature`, `top_p`, `presence_penalty`), and returns `400` on `stream: true`.
- **What's needed to run full `v8-fair-agentic-v1` (40 tasks), `v9-persona-probe-v1` (24 checks), and Switchyard integration:**
  1. Full multi-turn ChatML rendering (`system` / `developer` / `user` / `assistant` / `tool` roles + tool definitions + `reasoning_effort: "none" | "low" | "high" | "xhigh"`).
  2. Split `<think>...</think>` into `reasoning_content` vs `content`, and parse `<tool_call>...</tool_call>` blocks into OpenAI `tool_calls` (matching Qwen4's GGUF `tokenizer.chat_template`).
  3. Sampling controls (`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`) and SSE streaming (`stream: true` with `stream_options.include_usage`).
  4. `/v1/responses` endpoint (requested by Monofuel alongside `/v1/chat/completions`).
  5. Optional note for Azem `Q4_K_XL` speed: our `Q4_K_XL` export keeps `ssm_alpha`/`ssm_beta` in `Q8_0` and `attn_{k,v,output}`/`ssm_out`/`ffn_down_exps` in `Q6_K`, so small-row `Q8_0` kernels (already #3 in `ideas.md`) will immediately lift `Q4_K_XL` from `35.6 tok/s` (no-MTP) / `52.5 tok/s` (`MTP=2`) toward `60+` / `90+ tok/s`.

## Follow-up Verification Plan

Once Issues #1–#4 land in `hippo_leap`, re-run the matched Flywheel quality suites on Azem against `racha-qwen4-35b-a3b-v9-Q4_K_XL.gguf` and compare directly against our recorded `llama.cpp 2.86.0` Vulkan baselines:
- `v9-persona-probe-v1` (`nothink`, 24 checks): `llama.cpp` baseline = **`17/24`**
- `v8-fair-agentic-v1` (`nothink`, 40 tasks, `t=0.2`): `llama.cpp` baseline = **`34/40`** (`70/70` valid tools, `2.06s` median wall)
- `v8-fair-agentic-v1` (`think`, 40 tasks, `t=0.2`): `llama.cpp` baseline = **`37/40`** (`63/63` valid tools, `3.25s` median wall)
