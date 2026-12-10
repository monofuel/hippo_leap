# Goal

Run **Qwen4 35B A3B** (stock GGUFs and Monofuel's fine-tunes) as fast and
efficiently as possible in **Nim** using **Hippo** on **Azem** (Framework Desktop,
AMD Strix Halo `gfx1151`, 40 CU, 128 GB unified memory).

Working, fast, accurate inference on Azem is the product. Code cleanup, kernel
refactoring, microbenchmarks, and Hippo improvements exist to advance correctness,
throughput (decode and prefill tok/s), latency, or memory efficiency toward that
target.

## Target hardware

- **Primary target — Azem (`azem`):** AMD Strix Halo (`gfx1151`, RDNA 3.5, 40 CU,
  wave32, 64 KiB LDS, ~256 GB/s unified LPDDR5X, 128 GB RAM). All primary
  optimization and benchmark verdicts are measured here.
- **Secondary target — High Steel (`high-steel`, lower priority):** AMD Radeon RX
  7900 XTX (`gfx1100`, 96 CU, wave32, 64 KiB LDS, 960 GB/s, 24 GB VRAM). Keep
  builds and models that fit in VRAM working cleanly here when practical, without
  compromising Azem's design or performance.
- **Tertiary target — Cieldalaes (`cieldalaes`, `10.11.2.21`, low priority):**
  Framework Laptop 16, AMD Ryzen 9 7940HS / Radeon 780M (`gfx1103`, RDNA 3,
  12 CU, wave32, 64 KiB LDS, 64 GB DDR5 unified memory with ~46 GiB GTT). Keep
  Qwen4 builds and inference working cleanly here as an overflow/laptop target
  without compromising Azem (note: unset legacy `HSA_OVERRIDE_GFX_VERSION=11.0.0`
  to target native `gfx1103`).

## Model progression (stepping stones)

If jumping directly to `qwen4exp` is too large a leap, work up the Qwen
architecture ladder so each rung introduces one major subsystem and can be
verified end-to-end against `../llama.cpp` before moving on:

1. **Qwen3.5 4B (`qwen35`, dense)** — Gated DeltaNet recurrent layers + periodic
   full attention (`full_attn_interval = 4`) + Q4_K / Q8_0 dequantization.
   - Reference GGUFs: `/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/`
2. **Qwen3.5 / 3.6 27B (`qwen35`, dense)** — Same dense architecture at larger
   scale to validate memory footprint, prefill, and bandwidth utilization.
   - Reference GGUFs: `/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Qwen3.6-27B-GGUF/`
3. **Qwen3.6 35B A3B (`qwen35moe`, sparse MoE)** — Adds MoE routing, routed
   experts, and shared expert on top of the `qwen35` hybrid trunk.
   - Reference GGUFs: `/mnt/steel-chest/LLM/lmstudio/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/`
     and `/mnt/steel-chest/LLM/lmstudio/models/monofuel/racha-qwen3.6-35b-a3b-v8/`
4. **Qwen4 35B A3B (`qwen4exp`, primary target)** — Adds Hyper-Connections
   (`hc_mult`, `hc_low_rank`), sparse attention indexer, n-gram/Engram tables,
   split-GGUF loading, and optional MTP support.
   - Reference GGUFs:
     - `/mnt/steel-chest/LLM/lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/` (2-shard `UD-Q4_K_XL`)
     - `/mnt/steel-chest/LLM/lmstudio/models/monofuel/racha-qwen4-35b-a3b-*` (fine-tunes, e.g. `racha-qwen4-35b-a3b-v9-Q6_K.gguf`)

Reference implementations live read-only in `../llama.cpp`
(`src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`, `src/models/qwen4exp.cpp`).

## Success criteria

- **Correctness first:** Every supported model and quantization must pass
  numerical/logit and greedy-token parity checks against `../llama.cpp` on the
  same GGUF file before performance claims count.
- **Performance:** Measure both **decode tok/s** and **prefill tok/s** (plus
  memory footprint) on Azem against `../llama.cpp` on the exact same GGUF, quant,
  prompt/context length, and verified GPU clock/health state. Goal is to approach
  or beat `llama.cpp` on Azem while approaching the memory-bandwidth roofline for
  decode.
- **Usable server & CLI:** Model loading, tokenization, chat/completions serving
  (OpenAI-compatible via `mummy` + `openai_leap`), and benchmarking work cleanly
  without ad-hoc workarounds.
- **Code quality:** Maintain clean, readable, idiomatic Nim with proper Nimdoc
  comments, no dead experimental kernels, and minimal duplication. Prefer deleting
  or simplifying over layering new variants on top of old ones.

## Operating loop

Every session or research turn works from disk state (`AGENTS.md`, `goal.md`, and
the top ~60 lines of `ideas.md`):

1. **Read state:** Read `AGENTS.md`, `goal.md`, and the candidate queue at the top
   of `ideas.md`. Search older log entries only when needed for evidence.
2. **Pick one concrete unit of work:** Choose one hypothesis, architecture
   milestone, correctness fix, or performance optimization against a frozen
   baseline. Keep only one major change per experiment so gains and regressions
   stay attributable.
3. **Verify correctness before speed (tiered checks):**
   - *Diagnostic:* Unit tests (`make test`) and small layer/kernel parity checks
     (comparing against CPU/reference or `llama.cpp`) to prove the mechanism works.
   - *Focused benchmark:* Matched decode/prefill run on Azem (with GPU health and
     clock checks per `AGENTS.md`) comparing baseline vs candidate on identical
     GGUF, prompt, and token counts.
   - *Promotion:* Keep/promote only when correctness holds and the change either
     unlocks a required capability, meaningfully simplifies the codebase without
     regressing speed, or delivers a measured performance improvement.
4. **Record the verdict in `ideas.md`:** Log the date, hypothesis, baseline
   commit, exact change, machine/model/quant, measured numbers (including
   `llama.cpp` reference when applicable), verdict (`promote`, `revise`, `reject`,
   or `wait`), and next candidate. Keep failed experiments as negative evidence.
5. **Keep Git clean:** Commit coherent, verified increments on `hippo_leap` with
   clear messages.

## Technology, dependencies, and Hippo dogfooding

- **Language:** Write all application code, kernels, benchmarks, tests, and
  supporting analysis tools in **Nim** (no Python or Bash tooling unless wrapping
  an external tool like `llama.cpp` briefly).
- **Trusted Nim libraries only:** Restrict Nim dependencies to the standard
  library and trusted libraries from **monofuel**, **treeform**, **Guzba**, and
  **Araq** (managed via `nimby.lock` and Nimby 0.2.3+ workspaces). Do not add
  unvetted third-party packages.
- **All GPU work goes through Hippo:** Route every GPU allocation, transfer,
  kernel launch, synchronization primitive, stream, event, and graph through
  `hippo` (`../hippo`). Do not bypass Hippo with raw HIP C++ wrappers inside
  `hippo_leap`—dogfood Hippo so missing capabilities and ergonomics get fixed at
  the source.
- **Hippo changes require permission before `master`:** When `hippo_leap` needs a
  new Hippo feature, bug fix, or optimization, develop and verify it on a
  **branch or worktree** in `../hippo`. **Ask Monofuel for explicit permission
  before merging or pushing any changes to `hippo`'s `master` branch.**

## Storage and safety boundaries

- **Never commit bulk artifacts:** Do not commit GGUF weights, tensor dumps, raw
  traces, logs, compiled binaries, or any file larger than 1 MiB. Keep Git for
  source, config, compact summaries, and small tests.
- **Model weights stay on the NAS:** Read GGUFs directly from
  `/mnt/steel-chest/LLM/lmstudio/models/`; never copy multi-gigabyte weights into
  the repo, home directory, or `/tmp`.
- **Respect live services on Azem:** Check GPU health (`dmesg` for page faults,
  lingering processes, clocks) before trusting benchmarks, and avoid disturbing
  resident serving workloads on Azem without coordination.
- **Preserve reference checkouts:** Treat `../llama.cpp` as read-only reference
  material.
