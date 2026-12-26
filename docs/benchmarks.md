# Benchmarks — hippo_leap vs llama.cpp

## Qwen4-35B-A3B-UD-Q4_K_XL on NVIDIA RTX PRO 6000 Blackwell (sm_120, 96 GiB)

**Date**: 2026-12-25 (verified live on Colab Blackwell G4, NVML verified, `Xid 0`, `4/4` native parity)

### Matched A/B: Opt #211 (`af29d9f`) vs Opt #209 (`918fc03`) — ALL-TIME CHAMPION

| Case | Metric | `918fc03` (Opt #209) | `af29d9f` (Opt #211) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `21,254.32` | **`22,143.16`** | **+4.18%!!** (SMASHED **22,000+**, `moe_exp -0.272 ms`, `deltanet -0.161 ms`) |
| `pp512_base` | `pp_tok_s` | `11,978.12` | **`12,036.35`** | **+0.49%** (broke **12,000+**, `moe_exp -0.152 ms`) |
| `pp55_base` | `pp_tok_s` | `2,864.17` | **`2,890.18`** | **+0.91%** (new record, `moe_exp -0.202 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `431.27` | **`466.74`** | **+8.22%!!** (new record; decode `25.99 -> 21.85 ms/step`: `hc -2.729 ms`, `moe_router -0.951 ms`, `moe_exp -0.290 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `224.68` | **`224.63`** | -0.02% (**exact greedy text match 386/386 chars**, `76/106` 71.7% MTP identical) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `220.62` | **`220.51`** | -0.05% (`79/129` 61.2% MTP identical) |

- **Verified:** `4/4` native parity (`normal` + `force-wmma` × `simple_gpu_kernels` + `simple_moe_lora_grouped`), `Exact greedy text match: True`, `NVML=True`, `Xid 0`.

### Matched A/B: Opt #210 (`3196813`) vs Opt #209 (`918fc03`) — Diagnostic Run (Reverted #210C in #211)

| Case | Metric | `918fc03` (Opt #209) | `3196813` (Opt #210) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `431.21` | **`476.80`** | **+10.57%!!** (decode `25.99 -> 21.39 ms/step (-4.60 ms)`: `hc -2.74 ms`, `moe_router -0.94 ms`, `moe_exp -0.41 ms`) |
| `pp512_base` | `pp_tok_s` | `11,948.24` | **`12,037.59`** | **+0.75%** (broke **12,000+**, `moe_exp -0.194 ms`) |
| `pp2048_base` | `pp_tok_s` | `21,255.14` | **`21,994.18`** | **+3.48%** (`moe_exp -0.209 ms`, `deltanet -0.117 ms`) |
| `pp55_base` | `pp_tok_s` | `2,861.61` | `2,856.91` | -0.16% (`moe_exp -0.169 ms`, canceled by `#210C` `moe_router +0.170 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `224.73` | `191.85` | -14.63% (step faster `13.23 -> 12.96 ms`, but `#210C` FP16 router WMMA at `seqLen=55` flipped prompt top-K, dropping MTP accept `71.7% -> 57.5%`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `220.45` | `188.13` | -14.66% (same `#210C` `seqLen=55` FP16 router drift: `2.65 -> 2.19 tok/step`) |

- **Root-cause fix in Opt #211:** Reverted `#210C` (`seqLen=55` FP16 router WMMA), kept `#210A` (`b4` `hc -2.74 ms`), `#210B` (`b4` fused single-launch `moe_router -0.94 ms`, switched to exact FP32 `xNorm` for bit-exact router parity), and `#210D` (`2T shfl Q8_0` `fusedGateUp`/`hcUp 16x64C4` + overlapped `kDec` `Stage2V16C32`), plus overlapped `u0A`/`lqk` loads with `ldWQ(24)` in `Stage2V16C32` (bit-exact). Benchmarked directly against clean `918fc03` with explicit greedy MTP acceptance + exact text parity verification.

### Matched A/B: Opt #209 (`918fc03`) vs Opt #208 (`7cd6025`)

| Case | Metric | `7cd6025` (Opt #208) | `918fc03` (Opt #209) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `20,983.70` | **`21,929.91`** | **+4.51%** (new record! `deltanet 27.55 -> 26.63 ms (-0.92 ms)`, `hc -0.20 ms`) |
| `pp512_base` | `pp_tok_s` | `11,862.57` | **`11,982.06`** | **+1.01%** (new record! `deltanet 10.41 -> 10.03 ms (-0.38 ms)`, `moe_exp -0.08 ms`, `hc -0.06 ms`) |
| `pp55_base` | `pp_tok_s` | `2,835.94` | **`2,859.06`** | **+0.82%** (new record! `hc 2.83 -> 2.64 ms (-0.19 ms)`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `224.68` | **`224.77`** | **+0.04%** (55-tok prefill `hc 2.80 -> 2.64 ms`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `220.49` | **`220.50`** | **+0.00%** (55-tok prefill `hc 2.80 -> 2.63 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `452.07` | `433.79` | -4.04% (isolated culprit: `hc 3.70 -> 6.32 ms (+2.62 ms)` from `16x16C4` uncoalesced `.cs` epilogue + `kSplits4=32`; reverted in #210) |

- **Confirmed keepers:** `2-block/SM` `deltaNet128WyStage2V16C32CudaKernel` restore for `nChunks >= 4` (`deltanet -0.92 ms` on `pp2048`, `-0.38 ms` on `pp512`) and 4-thread `shfl` `Q8_0` loader on `hcUp 16x128C4Q8_0` & `hcDown 4MBlk128Q8_0` (`hc -0.19 ms` on `pp55`, `-0.20 ms` on `pp2048`).
- **Diagnostic catches fixed in Opt #210:** (1) revert `seqLen in 9..16` `hc` (`16x16C4` + `kSplits4=32`) back to `7cd6025` (`-2.62 ms` reclaim on `b4`); (2) wire fused single-launch `gpuMoeRouterTopKWithShGateAndGroup16` into `engine.nim:6000` (the mixed-quant `Q4K/Q5K/Q6K + Q8_0` branch `UD-Q4_K_XL` actually executes at `b4`!); (3) pass `xF16` to `moeRouterW` at `seqLen=55` (`engine.nim:6104`, unlocking `linearF32Wmma32x32PipeF16XKernel` on `pp55` & 55-tok prefill!); (4) overlap `kDec` `LDG.128` pairs with `uNew` in `Stage2V16C32` + 2-thread `shfl` `Q8_0` loader in `fusedGateUpQ8_0Wmma64{,x32}` & `hcUp 16x64C4Q8_0`.

### Matched A/B: Opt #208 (`7cd6025`) vs Opt #207 (`b1431b9`)

| Case | Metric | `b1431b9` (Opt #207) | `7cd6025` (Opt #208) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `379.90` | **`465.28`** | **+22.47%!!** (decode `26.04 -> 22.77 ms/step`: `deltanet 6.04 -> 3.48 ms (-42.5%)`, `qsa 2.12 -> 1.17 ms (-44.6%)`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `193.22` | **`220.49`** | **+14.11%** (55-tok prefill `38.33 -> 35.55 ms`, `-7.3%`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `219.68` | **`224.69`** | **+2.28%** (new record! 55-tok prefill `38.33 -> 35.54 ms`) |
| `pp55_base` | `pp_tok_s` | `2,619.34` | **`2,831.88`** | **+8.11%** (new record, `3.36x` vs `843`! `deltanet 4.81 -> 3.88 ms`, `qsa 2.38 -> 1.81 ms`) |
| `pp512_base` | `pp_tok_s` | `11,573.08` | **`11,900.66`** | **+2.83%** (new record! `deltanet 10.88 -> 10.24 ms`, `qsa 4.56 -> 4.07 ms`, `moe_exp 24.83 -> 24.46 ms`) |
| `pp2048_base` | `pp_tok_s` | `20,880.54` | **`21,662.94`** | **+3.75%** (`qsa 12.36 -> 11.83 ms (-0.54 ms)`, `deltanet 27.60 -> 27.45 ms`) |

- **6/6 blowout win** via `64T` `1M×2K` Split-K `16x16` Single/Dual/Triple `Q8_0` WMMA (`54` regs, `0` spills, `deltanet -42.5%` / `qsa -44.6%` on `b4` decode!), 4-thread warp-quad `shfl` `Q8_0` loader (`7 -> 4.25` LDGs, `0 LDG.U16`, `qsa -24%` on `pp55` & `-0.54 ms` on `pp2048`), and `pp512` `128x64` MoE Gate+Up restore (`-0.38 ms`).
- Remaining `7cd6025` hotspots targeted in Opt #209: (1) `b4` decode `moe_router` (`1.663 ms` — 2-launch `linearF32Tile16` + 1-block `Group16` looping over 128 pairs 2x -> single-launch fused `257`-block `moeRouterTopKWithShGateAndGroup16` with O(1) `atomicOr` nibble grouping); (2) `b4` decode `hc` (`3.616 ms`, slower than `pp55`'s `2.812 ms` because `hcUp 64x16` launches only `32` blocks on 188 SMs & `hcDown` caps `kSplits4 <= 16` -> `128`-block `hcUp 16x16C4` + `kSplits4=32` `160`-block `hcDown` + `loOutFp16`); (3) `pp2048`/`pp512` `deltanet` (`Stage2V32C32` 1-blk/SM reg pressure gave back `~1.0-1.5 ms` on 68-chunk `pp2048` -> restore 2-blk/SM `Stage2V16C32` for `nChunks >= 4`); (4) 4-thread `shfl` `Q8_0` loader on `hcUp 16x128C4` & `hcDown 4MBlk128`.

### Matched A/B: Opt #207 (`b1431b9`) vs Opt #206 (`e279772`)

| Case | Metric | `e279772` (Opt #206) | `b1431b9` (Opt #207) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp55_base` | `pp_tok_s` | `2,572.19` | **`2,615.81`** | **+1.70%** (new record! `22.01 -> 21.62 ms/step`, `moe_exp 10.08 -> 9.70 ms`) |
| `pp2048_base` | `pp_tok_s` | `20,878.22` | **`21,640.64`** | **+3.65%** (`100.64 -> 100.24 ms/step`, `moe_exp 41.97 -> 41.53 ms`, `-0.44 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `383.20` | **`395.70`** | **+3.26%** (55-tok prefill `38.86 -> 37.80 ms`, `moe_exp 20.76 -> 19.70 ms`, `-1.07 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `219.32` | **`219.69`** | **+0.17%** (55-tok prefill `39.39 -> 38.23 ms`, `moe_exp 20.88 -> 19.80 ms`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `193.04` | **`193.34`** | **+0.16%** (55-tok prefill `39.40 -> 38.25 ms`) |
| `pp512_base` | `pp_tok_s` | `11,699.13` | `11,678.75` | -0.17% (`moe_exp 24.47 -> 24.65 ms`, `+0.18 ms` from `64x64` doubling `X` reads; reverted in #208) |

- **5/6 green** via `64x128` Flat128 MoE (`Q4_K`/`Q5_K`/`Q6_K`, `-0.44 ms` on `pp2048`) and zero-idle-warp `64x32` `4M×1N` Gate+Up + `128x32` `8M×1N` Down (`-0.38 ms` on `pp55_base`, `-1.08 ms` on `b1`/`b4` 55-tok prefill). Confirmed `b1`/`b4` vs `pp55_base` `2.04x` `moe_exp` ratio (`19.80` vs `9.70 ms`) is prompt expert diversity (~220 vs ~105 active experts) on the identical fused path.
- Remaining `b1431b9` hotspots targeted in Opt #208: (1) `b4` decode (`seqLen=16`) `Q8_0` linear/dual/triple WMMA gap (`deltanet 5.99 ms` + `qsa 2.11 ms` = `31.6%` of `b4` wall falling back to scalar `Tile8` with `2x` weight reads!); (2) `deltanet` prefill (`27.51 ms` `pp2048`, `10.65 ms` `pp512`) via 4-thread `shfl` Q8_0 loader (`7 -> 4.25` LDGs, `0 LDG.U16`), WY Stage 1 `ex2.approx` + `STG.128` NT, and 4-barrier 1-wave `Stage2V32C32`; (3) revert `pp512` Gate+Up back to `128x64` (`-0.18 ms`).

### Matched A/B: Opt #206 (`e279772`) vs Opt #205 (`46b170c`)

| Case | Metric | `46b170c` (Opt #205) | `e279772` (Opt #206) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp55_base` | `pp_tok_s` | `2,003.27` | **`2,568.52`** | **+28.22%** (`28.13 -> 21.89 ms/step`, `deltanet 8.60 -> 4.79 ms`, `qsa 4.40 -> 2.36 ms`, `3.05x` vs `843`!) |
| `pp512_base` | `pp_tok_s` | `11,499.84` | **`11,802.83`** | **+2.63%** (new record! `hc 4.96 -> 4.25 ms`, `deltanet 10.64 -> 10.47 ms`, `moe_exp 24.28 -> 24.19 ms`) |
| `pp2048_base` | `pp_tok_s` | `20,674.79` | **`21,678.11`** | **+4.85%** (new record! `hc 13.63 -> 12.82 ms`, `deltanet 27.37 -> 27.22 ms`, `qsa 12.25 -> 12.19 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `382.52` | **`393.19`** | **+2.79%** (55-tok prefill `-22.2%`, `moe_lora_routed 5.93 -> 1.77 ms (-70.1%)`, decode `moe_exp 6.62 -> 6.43 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `219.20` | **`219.35`** | **+0.07%** (55-tok prefill `50.61 -> 39.38 ms`, decode `13.39 -> 13.23 ms/step`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `203.23` | `193.00` | -5.03% (stoch MTP accept draw `2.40 -> 2.27 tok/step`; 55-tok prefill `-22.2%`) |

- **New all-time records across all 3 prefill lengths** (`21,678 pp2048`, `11,803 pp512`, `2,569 pp55`) and `-22.2%` on `seqLen=55` LoRA prefill (`50.61 -> 39.38 ms`) via `64T` `16x64` `Swz64` `PipeW` `linear{Q4K,Q6K,Q8_0}` (`deltanet -3.81 ms`, `qsa -2.04 ms` on `pp55`), `256T` `3-block/SM` `16x128` 4-stream `HC Up` (`hc -0.81 ms` on `pp2048`, `-0.71 ms` on `pp512`), `Swz128` `0-SHFL` QSA scorer, and pair-parallel sparse CSR MoE LoRA (`moe_lora_routed 5.93 -> 1.77 ms`).
- Remaining `e279772` prefill hotspots targeted in Opt #207: (1) `moe_exp` (`41.61 ms` `pp2048`, `24.19 ms` `pp512`, `10.03 ms` `pp55`, AND `20.90 ms` on `b1`/`b4` `seqLen=55` LoRA vs `10.03 ms` base!); (2) `deltanet` (`27.22 ms` `pp2048`, `10.47 ms` `pp512`, `4.79 ms` `pp55`); (3) `hc` (`12.82 ms` `pp2048`) & `qsa` (`12.19 ms` `pp2048`).

### Matched A/B: Opt #205 (`46b170c`) vs Opt #204 (`1d0f6f1`)

| Case | Metric | `1d0f6f1` (Opt #204) | `46b170c` (Opt #205) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp55_base` | `pp_tok_s` | `1,569.17` | **`1,993.93`** | **+27.07%** (`35.78 -> 28.14 ms/step`, `hc 9.780 / 162 -> 2.817 ms / 124`, `-6.96 ms`, `3.47x`!) |
| `pp512_base` | `pp_tok_s` | `11,272.19` | **`11,506.42`** | **+2.08%** (new record! `48.63 -> 47.52 ms/step`, `deltanet 11.49 -> 10.71 ms`, `moe_exp 24.59 -> 24.36 ms`) |
| `pp2048_base` | `pp_tok_s` | `20,519.43` | **`21,291.75`** | **+3.76%** (`101.94 -> 101.38 ms/step`, `deltanet 28.14 -> 27.47 ms`, `moe_exp 41.86 -> 41.78 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `201.55` | **`219.17`** | **+8.74%** (55-tok prefill `56.28 -> 50.59 ms`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `188.61` | **`203.15`** | **+7.71%** (55-tok prefill `56.18 -> 50.40 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `374.82` | **`392.72`** | **+4.78%** (55-tok prefill `55.70 -> 49.66 ms`, decode `26.44 -> 25.64 ms/step`) |

- **6/6 all-green smash** via `hcDownInj4MBlk128{Q4K,Q6K}` 188-SM launch fix + `seqLen=33..63` 124-call `hc` WMMA unlock (`-6.96 ms` on `pp55`!), `linearQ{4,6}KWmma64x128F16XKernel` `2 blocks/SM` revert (`moe_exp` + `deltanet` win), and `deltaNet` prefill overlap improvements.
- Remaining `46b170c` prefill hotspots targeted in Opt #206: (1) `seqLen=55` LoRA `moe_lora_routed` jumped `3.47 -> 5.94 ms` vs `1.20 ms` on `a60ee7c` (`~4.8 ms` free reclaim on `b1`/`b4`); (2) `pp55_base` (`28.14 ms`) `moe_exp 10.41 ms` + `deltanet 8.60 ms` + `qsa 4.41 ms` (low-grid `64x128` WMMA leaves >66% of 188 SMs idle at `seqLen=55`); (3) `pp2048_base` (`101.38 ms`) / `pp512_base` (`47.52 ms`) `moe_exp 41.78 / 24.36 ms`, `deltanet 27.47 / 10.71 ms`, `hc 13.65 / 5.00 ms`, `qsa 12.29 / 4.48 ms`.

### Matched A/B: Opt #204 (`1d0f6f1`) vs Opt #202 (`a60ee7c`)

| Case | Metric | `a60ee7c` (Opt #202) | `1d0f6f1` (Opt #204) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `20,534.20` | **`21,278.32`** | **+3.62%** (`deltanet 28.50 -> 27.95 ms`, `-0.55 ms`!; `moe_exp 41.30 -> 41.67 ms`) |
| `pp512_base` | `pp_tok_s` | `11,268.33` | **`11,369.75`** | **+0.90%** (new record! `deltanet 11.46 -> 11.37 ms`, `hc 4.98 -> 4.98 ms`) |
| `pp55_base` | `pp_tok_s` | `1,585.05` | `1,570.44` | -0.92% (`hc 9.40 -> 9.72 ms` still 162 calls/step; `deltanet 8.74 -> 8.67 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `193.96` | **`201.74`** | **+4.01%** (decode `13.31 -> 13.10 ms/step`; 55-tok `moe_exp 24.46 -> 21.75 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `391.58` | `383.51` | -2.06% (55-tok `moe_lora_routed 1.20 -> 3.39 ms`, `hc 9.00 -> 9.61 ms`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `227.49` | `188.63` | -17.08% (MTP acceptance draw `2.82 -> 2.31 tok/step`; 55-tok prefill `56.23 -> 56.16 ms`) |

- Confirmed keeper: 5-barrier overlapped `deltaNet128WyStage2V16C32CudaKernel` (`pp2048` `deltanet -0.55 ms`, `pp512` `-0.09 ms`, `pp55` `-0.07 ms`) and `a60ee7c` 2-blk/SM `moeDownFlat128x64Pair` revert.
- Three high-leverage findings targeted in Opt #205: (1) `hcDownInj4MBlk128{Q4K,Q6K}` never launched on 188-SM Blackwell (`mBlocks4*nBlocks128 = 85 < 188`, falling back to `1MBlk32` with `4x` weight traffic), AND `pp55` `hc` stayed on 162 calls / 32-block `hcUp`; (2) `seqLen=55` `moe_lora_routed` ran 4 un-fused sparse CSR-tile launches (`3.45 ms` vs `1.20 ms`); (3) Opt #203's `3-blk/SM` non-PipeX `linearQ{4,6}KWmma64x128F16XKernel` accounted for the remaining `+0.37 ms` on `pp2048` `moe_exp`.

### Matched A/B: Opt #203 (`e32c916`) vs Opt #202 (`a60ee7c`)

| Case | Metric | `a60ee7c` (Opt #202) | `e32c916` (Opt #203) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `20,484.58` | **`21,155.57`** | **+3.28%** (profiled `moe_exp` `41.28 -> 42.02 ms` from 3-blk `moeDown`, reverted in #204) |
| `pp55_base` | `pp_tok_s` | `1,587.95` | **`1,591.23`** | **+0.21%** (`moe_exp 10.88 -> 10.78 ms`; `hc` still `9.40 ms` / 162 calls) |
| `pp512_base` | `pp_tok_s` | `11,282.15` | `11,196.44` | -0.76% (`moe_exp 24.52 -> 24.73 ms`, `deltanet 11.51 -> 11.49 ms`, `hc 5.01 -> 4.98 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `193.90` | **`210.05`** | **+8.33%** (55-tok prefill `moe_exp 24.79 -> 21.26 ms`, `moe_lora_routed 1.20 -> 4.29 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `382.42` | `380.02` | -0.63% (decode faster `25.96 -> 25.19 ms/step`; 55-tok `moe_lora_routed +3.04 ms`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `227.40` | `195.12` | -14.20% (MTP acceptance draw `2.82 -> 2.40 tok/step`; 55-tok prefill `57.57 -> 56.29 ms`) |

- Confirmed keepers: `3 blocks/SM` (`80` regs, `0` spills) on `linearQ{4,6}KWmma64x128F16XKernel` & `fusedGateUpQ8_0Wmma64{,x32}`, and `seqLen=55` LoRA `Flat128x32` (`moe_exp -3.53 ms`, `moe_lora_shared -0.56 ms`). Diagnostic catches fixed in Opt #204: revert `moeDownFlat128x64Pair{Q4K,Q6K}` to `2 blocks/SM` (`-0.74 ms` `pp2048`) and fix sparse `seqLen=55` `moe_lora_routed` (`+3.09 ms`) + `hc` `seqLen=33..63` WMMA hole (`9.40 ms`).

### Matched A/B: Opt #202 (`a60ee7c`) vs Opt #201 (`e54ce7d`)

| Case | Metric | `e54ce7d` (Opt #201) | `a60ee7c` (Opt #202) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp55_base` | `pp_tok_s` | `1,033.90` | **`1,586.38`** | **+53.44%** (`53.20 -> 35.01 ms/step`, `moe_exp 28.82 -> 10.79 ms`, `-18.04 ms`!) |
| `pp2048_base` | `pp_tok_s` | `20,114.86` | **`21,312.98`** | **+5.96%** (first **>21k**! `103.76 -> 101.20 ms/step`, `deltanet 29.88 -> 28.35 ms`) |
| `pp512_base` | `pp_tok_s` | `11,271.67` | **`11,298.39`** | **+0.24%** (profiled `48.58 -> 47.83 ms`, `deltanet 11.73 -> 11.25 ms`, `hc 5.13 -> 4.90 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `382.28` | **`397.28`** | **+3.92%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `227.62` | **`227.78`** | **+0.07%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `194.02` | **`194.06`** | **+0.02%** |

- **6/6 all-green win** via `3 blocks/SM` (`80` regs, `0` spills, `0 SHFL`) on `linearQ8_0Wmma64x128Bk64F16XKernel` and `hcDownInj4MBlk128{,SplitK}Q8_0F16Kernel`, `seqLen=55` base `Flat128x32` MoE unlock (`-18.04 ms`), and 5-barrier `moeReduceShGateHcCombineNorm2048Bf16Kernel`.
- Remaining `a60ee7c` prefill hotspots (`pp2048_base` `101.20 ms` / `pp512_base` `47.83 ms` / `pp55_base` `35.01 ms` / `b1` 55-tok LoRA `56.45 ms`): `#1` `moe_exp` (`41.14 ms` / `24.35 ms` / `10.79 ms` / `24.43 ms` LoRA), `#2` `deltanet` (`28.35 ms` / `11.25 ms` / `8.64 ms`), `#3` `hc` (`13.62 ms` / `4.90 ms` / `9.28 ms`), `#4` `qsa` (`12.22 ms` / `4.41 ms` / `4.35 ms`).

### Matched A/B: Opt #201 (`e54ce7d`) vs Opt #197 (`eb0637c`)

| Case | Metric | `eb0637c` (Opt #197) | `e54ce7d` (Opt #201) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp55_base` | `pp_tok_s` | `843.48` | **`1,035.05`** | **+22.71%** (first **>1k**! `64.05 -> 52.95 ms/step`, `deltanet 19.21 -> 8.68 ms`) |
| `pp512_base` | `pp_tok_s` | `11,177.09` | **`11,294.49`** | **+1.05%** (`48.68 -> 48.14 ms/step`, `moe_exp 24.55 -> 24.38 ms`, `deltanet 11.79 -> 11.56 ms`) |
| `pp2048_base` | `pp_tok_s` | `19,935.51` | **`20,821.24`** | **+4.44%** (new record! `20.6x` vs WMMA OFF `1,013`, `deltanet 30.52 -> 29.97 ms`) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `185.30` | **`227.82`** | **+22.95%** (55-tok prefill `66.74 -> 56.76 ms/step`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `389.14` | **`395.27`** | **+1.58%** (55-tok prefill `64.94 -> 55.25 ms`, decode `26.25 -> 25.95 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `206.50` | `193.94` | `-6.08%` (prefill `66.57 -> 56.65 ms`, decode faster `13.315 -> 13.303 ms`, `156 -> 171` MTP steps) |

- Reverted `linearQ8_0Wmma128x128Bk64F16XKernel` while keeping Opt #199 (`0`-spill `moeDownFlat128x64PairQ4K`, SWAR-FP16 `Q5_K`/`Q8_0`, coalesced `STG.128` DeltaNet Stage 1, `C32 V16 DeltaNet`) + Opt #200 (`not xIsFp16 >= 64` fix, `hcUp PipeW`).
- Remaining `e54ce7d` prefill hotspots (`pp2048_base` `103.65 ms` / `pp512_base` `48.14 ms` / `pp55_base` `52.95 ms`): `#1` `moe_exp` (`41.52 ms` / `24.38 ms` / `28.67 ms`), `#2` `deltanet` (`29.97 ms` / `11.56 ms` / `8.68 ms`), `#3` `hc` (`13.77 ms` / `5.03 ms` / `9.27 ms`), `#4` `qsa` (`12.49 ms` / `4.23 ms` / `4.38 ms`).

### Matched A/B: Opt #200 (`4fde422`) vs Opt #197 (`eb0637c`) (Diagnostic)

| Case | Metric | `eb0637c` (Opt #197) | `4fde422` (Opt #200) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `185.37` | **`227.90`** | **+22.94%** (55-tok prefill `-14.7%`!) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `386.00` | **`397.35`** | **+2.94%** (prefill `-9.66 ms`, decode `26.25 -> 25.94 ms`) |
| `pp512_base` | `pp_tok_s` | `11,163.28` | `11,019.95` | -1.28% (`128x128 Q8_0` regressed `deltanet +0.52 ms`) |
| `pp2048_base` | `pp_tok_s` | `19,915.46` | `19,687.76` | -1.14% (`128x128 Q8_0` regressed `deltanet/qsa +5.18 ms`) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `206.56` | `194.01` | -6.08% (prefill `-10.07 ms`, decode faster `13.33 -> 13.31 ms`, `156 -> 171` MTP steps) |

- Confirmed keepers: `not xIsFp16 >= 64` fix (`b1` 55-tok prefill `66.55 -> 56.49 ms/step`, `-15.1%`), `hcUp PipeW` (`hc 13.84 -> 13.74 ms` / `5.12 -> 5.01 ms`), and Opt #199 `moe_exp` (`41.83 -> 41.51 ms` / `24.57 -> 24.28 ms`). Reverted `linearQ8_0Wmma128x128Bk64F16XKernel` (`+5.18 ms` on `pp2048`) in Opt #201.

### Matched A/B: Opt #199 (`60d4a33`) vs Opt #197 (`eb0637c`)

| Case | Metric | `eb0637c` (Opt #197) | `60d4a33` (Opt #199) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `19,949.51` | **`20,821.25`** | **+4.37%** (new record! `20.6x` vs WMMA OFF) |
| `pp512_base` | `pp_tok_s` | `11,180.05` | **`11,445.64`** | **+2.38%** (new record!) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `185.26` | **`194.46`** | **+4.97%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `395.97` | `386.83` | -2.31% (decode faster `26.26 -> 25.67 ms`, 55-tok prefill FP32-x WMMA bug) |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `207.29` | `180.60` | -12.88% (decode faster `13.20 -> 13.02 ms`, 55-tok prefill FP32-x WMMA bug) |

- `pp2048_base` (`102.783 ms/step`): `moe_exp 41.68 -> 41.22 ms (-0.46 ms)`, `deltanet 30.11 -> 29.67 ms (-0.43 ms, first <30 ms!)`, `hc 13.80 -> 13.73 ms`, `qsa 12.52 -> 12.38 ms` via 0-spill `moeDownFlat128x64PairQ4K`, SWAR-FP16 `Q5_K`/`Q8_0`, and coalesced `STG.128` DeltaNet Stage 1.
- 55-tok prefill regression isolated to `not xIsFp16` `gpuLinear` branches triggering low-grid FP32-`x` WMMA (`hc 9.04 -> 68.33 ms`, `moe_exp 24.19 -> 40.49 ms`, `moe_router 1.18 -> 4.24 ms`); fixed in Opt #200.

### Matched A/B: Opt #198 (`bd32713`) vs Opt #197 (`eb0637c`) (Diagnostic)

| Case | Metric | `eb0637c` (Opt #197) | `bd32713` (Opt #198) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `19,963.73` | `20,441.77` | **+2.39%** (profiled `moe_exp +2.058 ms`) |
| `pp512_base` | `pp_tok_s` | `11,168.61` | `11,277.60` | **+0.98%** (`deltanet -0.149 ms`) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `383.83` | **`407.43`** | **+6.15%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `206.46` | `204.11` | -1.14% (`156 -> 162` MTP steps) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `185.39` | **`190.11`** | **+2.55%** |

- Stage profile isolated two clear winners (`C32 V16 DeltaNet` `-0.344 ms` on `pp2048` / `-0.149 ms` on `pp512`, and `PrefillWmmaMinSeq=33` on base trunk `deltanet -8.597 ms`, `qsa -0.768 ms`, `ple -0.282 ms` on 55-tok prefill) and two regressions reverted in Opt #199 (`128x128` MoE `+2.058 ms` on `pp2048`, and `seqLen=55` LoRA/HC/MoE `+16.49 ms`).

### Matched A/B: Opt #197 (`eb0637c`) vs Opt #196 (`d81ef74`)

| Case | Metric | `d81ef74` (Opt #196) | `eb0637c` (Opt #197) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `19,972.12` | **`20,684.74`** | **+3.57%** (`20.4x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `10,501.61` | **`11,337.36`** | **+7.96%** (first **>11k**!) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `395.66` | `399.38` | **+0.94%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `206.64` | `207.94` | **+0.63%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `185.34` | `186.93` | **+0.86%** |

- `pp512_base`: `moe_exp 27.364 -> 24.259 ms/step (-3.105 ms, -11.3%)`, wall `50.902 -> 47.727 ms/step` via lowering CUDA `flat64MinAvg` from `24` to `16` when `nExperts >= 128`, moving `pp512_base` (`avg=17.1`) off spilling `Flat128x32` onto `Flat128x64`. `pp2048_base` `moe_exp` stayed flat (`41.534 -> 41.637 ms`) on `64x128` Gate+Up (`BM=64` doubled `X` HBM traffic, cancelling `BN=128` weight savings) + `512T 1-block/SM` Down.
- Remaining `eb0637c` hotspots (`pp2048_base` `103.546 ms/step` / `pp512_base` `47.727 ms/step` / `b4_mtp3_lora_stoch` decode `26.250 ms/step`): `#1` `moe_exp` (`41.637 ms` / `24.259 ms` / `6.698 ms`), `#2` `deltanet` (`30.047 ms` / `11.505 ms` / `6.138 ms`), `#3` `hc` (`13.716 ms` / `4.905 ms` / `3.587 ms`), `#4` `qsa` (`12.387 ms` / `4.148 ms` / `2.148 ms`).

### Matched A/B: Opt #196 (`d81ef74`) vs Opt #195 (`bc57275`)

| Case | Metric | `bc57275` (Opt #195) | `d81ef74` (Opt #196) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `19,650.40` | **`20,703.72`** | **+5.36%** (`20.4x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `10,406.95` | **`10,625.62`** | **+2.10%** (new record!) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `387.70` | `399.24` | **+2.98%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `206.59` | `206.87` | **+0.14%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `185.30` | `185.65` | **+0.19%** |

- `pp2048_base`: `deltanet 32.079 -> 30.255 ms/step (-1.824 ms)`, wall `106.278 -> 104.188 ms/step`; `pp512_base`: `deltanet 12.102 -> 11.681 ms/step (-0.421 ms)` via native CUDA `C=32` blockwise-inverse WY Stage 1 (`92` regs, `0` spills) + `C=32` `V32` Stage 2 (`128` blocks = `1.0` wave on 188 Blackwell SMs, `0` SHFL/STS.U16/spills, `168` regs, `32 KB` smem) + zero-barrier Vec4 `conv1d`-with-Z (`568` insns, `0` barriers/`CALL`/`LDG.U8/16`), plus `seqLen >= 32` WY/FP16-X prefill unlock.
- Remaining `d81ef74` hotspots (`pp2048_base` `104.188 ms/step` / `pp512_base` `51.569 ms/step` / `b4_mtp3_lora_stoch` decode `26.263 ms/step`): `#1` `moe_exp` (`41.695 ms` / `27.556 ms` / `6.685 ms`), `#2` `deltanet` (`30.255 ms` / `11.681 ms` / `6.133 ms`), `#3` `hc` (`13.842 ms` / `5.069 ms` / `3.601 ms`), `#4` `qsa` (`12.462 ms` / `4.214 ms` / `2.151 ms`).

### Matched A/B: Opt #195 (`bc57275`) vs Opt #194 (`17b9029`)

| Case | Metric | `17b9029` (Opt #194) | `bc57275` (Opt #195) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `18,061.36` | **`20,399.32`** | **+12.94%** (first **>20k**! `20.1x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `10,180.64` | `10,446.94` | **+2.62%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `398.70` | `399.28` | **+0.15%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.36` | `207.02` | `-1.12%` (decode `13.358 -> 13.300 ms/step`, `153 -> 156` MTP steps) |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.21` | `186.01` | **+1.53%** |

- `pp2048_base`: `qsa 20.215 -> 12.390 ms/step (-7.825 ms, -38.7%)`; `pp512_base`: `qsa 4.751 -> 4.200 ms/step (-0.551 ms)` via 256T native CUDA `m16n8k16` 0-shuffle `Swz256` + `ldmatrix.x4.trans` `PipeV` GQA-4 `Bc=32` dense & QSA-masked FlashAttention (`-67.4%` to `-68.5%` SASS insns, `0` spills, `SHFL 174 -> 8`, `0 LDG.U8/16`, `0 STS.U16`, `CALL 130 -> 2`), `ex2.approx`/`rcp.approx`, and single-launch full-batch `qsaScoreMaxRows` (16 MiB cap).
- Remaining `bc57275` hotspots (`pp2048_base` `105.578 ms/step` / `pp512_base` `51.908 ms/step` / `b4_mtp3_lora_stoch` decode `26.250 ms/step`): `#1` `moe_exp` (`41.582 ms` / `27.660 ms` / `6.696 ms`), `#2` `deltanet` (`31.707 ms` / `12.025 ms` / `6.136 ms`), `#3` `hc` (`13.737 ms` / `5.033 ms` / `3.589 ms`), `#4` `qsa` (`12.390 ms` / `4.200 ms` / `2.149 ms`).

### Matched A/B: Opt #194 (`17b9029`) vs Opt #193 (`6044d58`)

| Case | Metric | `6044d58` (Opt #193) | `17b9029` (Opt #194) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `17,670.53` | `18,810.60` | **+6.45%** (`18.6x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `10,244.73` | `10,307.02` | **+0.61%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `405.22` | `412.20` | **+1.72%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.50` | `210.66` | **+0.55%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.22` | `184.90` | **+0.92%** |

- `pp2048_base`: `moe_exp 44.645 -> 41.795 ms/step (-2.850 ms)` via `moeGateUpFlat128x{32,64}ParSkipQ5KF16XKernel` and `moeDownFlat128x{32,64}PairQ5KKernel` (`128x{32,64}` SWAR-Q5_K `Swz64` 0-shuffle MoE Gate+Up & Down across the 16 Q5_K MoE layers).
- Remaining `17b9029` hotspots (`pp2048_base` `114.408 ms/step` / `pp512_base` `52.338 ms/step` / `b4_mtp3_lora_stoch` decode `25.962 ms/step`): `#1` `moe_exp` (`41.795 ms` / `27.505 ms` / `6.655 ms`), `#2` `deltanet` (`31.711 ms` / `11.890 ms` / `6.028 ms`), `#3` `qsa` (`20.102 ms` / `4.663 ms` / `2.126 ms`), `#4` `hc` (`14.520 ms` / `5.383 ms` / `3.569 ms`).

### Matched A/B: Opt #193 (`6044d58`) vs Opt #192 (`8f2239a`)

| Case | Metric | `8f2239a` (Opt #192) | `6044d58` (Opt #193) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `17,479.97` | `18,332.86` | **+4.88%** (`18.1x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `9,932.79` | `10,361.33` | **+4.31%** (first >10k!) |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `402.95` | `412.07` | **+2.26%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.42` | `210.54` | **+0.53%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.17` | `184.59` | **+0.78%** |

- `pp2048_base`: `moe_exp 45.859 -> 44.601 ms/step (-1.258 ms)`; `pp512_base`: `moe_exp 28.911 -> 27.286 ms/step (-1.625 ms)` via `defineWmmaFusedGateUpQ8_0Bk64F16XFastKernel` (`64x64` + `64x32` adaptive dispatch, 4B-aligned `PipeW+PipeX`, `Swz64`, 0-shuffle coalesced `STG.128` NT; `0` spills, `114`/`72` regs, `-39.8%`/`-63.0%` SASS insns, `0 LDG.E.U8`/`SHFL`).
- Remaining #1 compute hotspot (`6044d58`): `moe_exp` (`44.601 ms/step` `38.3%` on `pp2048_base`, `27.286 ms/step` `52.5%` on `pp512_base`), `#2`: `deltanet` (`31.713 ms` / `11.905 ms`), `#3`: `qsa` (`20.138 ms` / `4.666 ms`), `#4`: `hc` (`14.434 ms` / `5.550 ms`).

### Matched A/B: Opt #192 (`8f2239a`) vs Opt #191 (`70c3c8e`)

| Case | Metric | `70c3c8e` (Opt #191) | `8f2239a` (Opt #192) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `16,126.89` | `18,040.13` | **+11.86%** (`17.8x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `9,436.49` | `9,962.67` | **+5.58%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `398.51` | `412.17` | **+3.43%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.42` | `209.88` | **+0.22%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.18` | `183.62` | **+0.24%** |

- `pp2048_base`: `hc 25.002 -> 14.641 ms/step (-10.361 ms, -41.4%)`; `pp512_base`: `hc 8.781 -> 5.537 ms/step (-3.244 ms, -36.9%)` via `defineHcDownInj4MBlk128Q8_0F16FastKernel` (direct + Split-K `64x128` 4B-aligned `PipeW+PipeX`, `Swz64`, 75% `isInjBlk` MMA skip, 0-shuffle CUDA epilogue; `0` spills, `94` regs, `1,216` vs `3,400` SASS insns `-64.2%`, `0 LDG.E.U8`/`SHFL`, `2` vs `4 BAR.SYNC`).
- Remaining #1 compute hotspot (`8f2239a`): `moe_exp` (`46.045 ms/step` `38.6%` on `pp2048_base`, `29.005 ms/step` `53.8%` on `pp512_base`).

### Matched A/B: Opt #191 (`70c3c8e`) vs Opt #190 (`306bb77`)

| Case | Metric | `306bb77` (Opt #190) | `70c3c8e` (Opt #191) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `15,920.32` | `16,781.45` | **+5.41%** (`16.6x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `9,325.36` | `9,497.58` | **+1.85%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `399.59` | `412.14` | **+3.14%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.41` | `210.00` | **+0.28%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.24` | `183.67` | **+0.23%** |

- `pp2048_base`: `moe_exp 47.551 -> 45.886 ms/step (-1.665 ms)`; `pp512_base`: `moe_exp 29.603 -> 28.725 ms/step (-0.878 ms)` via uniform 4B-aligned `Q6_K` loader + `Swz64` conflict-free `ldmatrix` + 0-shuffle BF16 `STG.128` epilogue in `moeDownFlat128x64PairQ6KKernel` / `moeDownFlat128x32PairQ6KKernel` (`0` spills, `64` regs `4` blocks/SM on `Flat128x32`, `-55%` to `-56.5%` SASS insns, `0 LDG.U8`/`STS.U16`/`SHFL`).
- Remaining #1 compute hotspot (`70c3c8e`): `moe_exp` (`45.886 ms/step` `35.6%` on `pp2048_base`, `28.725 ms/step` `50.5%` on `pp512_base`); next: `deltanet` (`31.984 ms/step`), `hc` (`24.823 ms/step`), `qsa` (`20.230 ms/step`).

### Matched A/B: Opt #190 (`306bb77`) vs Opt #189 (`b9ecc6b`)

| Case | Metric | `b9ecc6b` (Opt #189) | `306bb77` (Opt #190) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `15,122.11` | `16,547.18` | **+9.42%** (`16.3x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `8,732.31` | `9,440.94` | **+8.12%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `405.60` | `412.24` | **+1.64%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.46` | `210.34` | **+0.42%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.22` | `184.73` | **+0.82%** |

- `pp2048_base`: `deltanet 36.613 -> 31.701 ms/step (-4.912 ms)`, `qsa 21.788 -> 20.110 ms/step (-1.678 ms)`; `pp512_base`: `deltanet 14.242 -> 11.879 ms/step (-2.363 ms)`, `qsa 5.900 -> 4.657 ms/step (-1.243 ms)` via pipelined 4B-aligned `PipeW+PipeX` `Swz64` 0-shuffle `linearQ8_0Wmma64x128Bk64F16XKernel` (0 spills, 94 regs, 24,576 B smem).
- Remaining #1 compute hotspot (`306bb77`): `moe_exp` (`47.438 ms/step` on `pp2048_base`, `29.362 ms/step` on `pp512_base`).

### Matched A/B: Opt #189 (`b9ecc6b`) vs Opt #188 (`c291c6b`)

| Case | Metric | `c291c6b` (Opt #188) | `b9ecc6b` (Opt #189) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `14,364.09` | `15,757.84` | **+9.70%** (`15.6x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `8,231.04` | `8,862.17` | **+7.67%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `408.82` | `412.05` | **+0.79%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.37` | `211.50` | **+1.02%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.18` | `186.11` | **+1.60%** |

- `pp2048_base` `hc`: `31.628 -> 24.594 ms/step` (`-7.034 ms/step`, `-22.2%`); `pp512_base` `hc`: `11.967 -> 8.351 ms/step` (`-3.616 ms/step`, `-30.2%`) via `hcUpGatedMeanWmma64x128Q8_0F16Fast256Kernel` (4B-aligned `Q8_0`, `Swz64`, 0-shuffle CUDA `sEp`, coalesced 128-bit `xn16`/`dst16` NT, 0 spills, 127 regs).
- Remaining `pp2048_base` hotspots (`b9ecc6b`, `136.435 ms/step` wall): `moe_exp` `47.556 ms` (`34.9%`), `deltanet` `36.563 ms` (`26.8%`), `hc` `24.594 ms` (`18.0%`), `qsa` `21.778 ms` (`16.0%`).

### Matched A/B: Opt #188 (`c291c6b`) vs Opt #187 (`1d45d12`)

| Case | Metric | `1d45d12` (Opt #187) | `c291c6b` (Opt #188) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `14,322.26` | `14,984.43` | **+4.62%** (`14.8x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `8,302.39` | `8,376.14` | **+0.89%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `406.95` | `412.13` | **+1.27%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.42` | `210.72` | **+0.62%** |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.19` | `184.27` | **+0.59%** |

- `pp2048_base` `deltanet`: `37.157 -> 36.776 ms/step` (256T `64x32` `PipeX + Swz64` + 4B-aligned `Q8_0` `deltaNetBaWmma`, `0 LDG.E.U8`, `0 SHFL`, `0` spills, single launch for `tBlks >= 16`).
- Remaining `pp2048_base` hotspots (`c291c6b`): `moe_exp` `47.600 ms` (`33.1%`), `deltanet` `36.776 ms` (`25.6%`), `hc` `31.733 ms` (`22.1%`), `qsa` `21.826 ms` (`15.2%`).

### Matched A/B: Opt #187 (`1d45d12`) vs Opt #185 (`52452ab`)

| Case | Metric | `52452ab` (Opt #185) | `1d45d12` (Opt #187) | Delta |
|:-----|:-------|---------------------:|---------------------:|------:|
| `pp2048_base` | `pp_tok_s` | `13,918.52` | `14,829.10` | **+6.54%** (`14.6x` vs WMMA OFF `1,013`) |
| `pp512_base` | `pp_tok_s` | `8,247.50` | `8,323.33` | **+0.92%** |
| `b4_mtp3_lora_stoch` | `wall_tok_s` | `397.73` | `412.22` | **+3.64%** |
| `b1_mtp3_lora_greedy` | `wall_tok_s` | `209.48` | `209.52` | `+0.02%` |
| `b1_mtp3_lora_stoch` | `wall_tok_s` | `183.21` | `183.39` | `+0.10%` |

- `pp2048_base` `moe_exp`: `51.652 -> 47.788 ms/step` (`-3.864 ms/step`, 17/40 `Q5_K` MoE layers `PipeX + Swz64 + aligned U64 + STS.64`, `0 LDG.E.U8`, `0` spills).
- Next compute hotspot in `1d45d12` stage profile: **`deltanet`** (`37.426 ms/step` on `pp2048`, `14.279 ms/step` on `pp512`).

---

## Llama 3.2 1B Instruct (Q4_K_M)

**Date**: 2026-04-28

### Setup

- **Model**: Llama 3.2 1B Instruct Q4_K_M (762.8 MiB, 1.24B params)
- **GPU**: AMD Radeon 8060S (Strix Halo, RDNA3.5, gfx1151)
- **OS**: NixOS, Linux 6.12.78

### Compile modes

**hippo_leap** (Nim + hippo, hand-written HIP kernels):
```
nim cpp --cc:hipcc -d:release -d:useMalloc -d:backendNaive -d:zippyNoSimd
```

**llama.cpp** (C++, Vulkan backend, cooperative matrix):
```
cmake -B build-vulkan -DGGML_VULKAN=ON && cmake --build build-vulkan
llama-bench -ngl 99
```

### Results

| Metric            | llama.cpp Vulkan (tok/s) | hippo_leap HIP (tok/s) |   Delta |
|:------------------|-------------------------:|-----------------------:|--------:|
| Prompt (pp128)    |          5534.08 ± 94.62 |                      — |       — |
| Decode (tg64)     |            212.89 ± 0.67 |           35.7 (mean)  |  -83.2% |

hippo_leap decode: 3 runs, 1 warmup, 64 tokens. Min 34.1, max 37.4 tok/s.

### Notes

hippo_leap is at ~17% of llama.cpp Vulkan decode throughput. Key differences:
- llama.cpp uses cooperative matrix extensions (KHR_coopmat), hippo_leap uses scalar warp-per-row kernels
- llama.cpp has optimized prompt processing (batched GEMM), hippo_leap processes tokens sequentially during prefill
- No FlashAttention in hippo_leap yet — using shared-memory attention kernel

---

## TinyLlama 1.1B (Q2_K) — historical

**Date**: 2025 (pre-hippo_leap, standalone tinylama binary)

### Setup

- **Model**: TinyLlama 1.1B Chat v1.0 (Q2_K GGUF, ~459 MiB)
- **GPU**: AMD Radeon 7900 XTX (RDNA3, 24GB, 960 GB/s)
- **OS**: NixOS, Linux 6.19.9-zen1, ROCm
- **Benchmark**: 3 warmup runs, 10 sample runs, avg tok/s ± stdev

### Compile modes

**tinylama** (Nim + hippo, hand-written HIP kernels):
```
HIP_PLATFORM=amd nim cpp -d:release --cc:hipcc -d:useHippo -d:useMalloc --path:../hippo/src
```

**llama.cpp** (C++, ROCm backend, hipBLAS + FlashAttention):
```
nix build '.#rocm'   # from llama.cpp flake
llama-bench -ngl 99
```

### Results

| Decode Tokens | tinylama (tok/s) | llama.cpp (tok/s) |  Delta |
|:-------------:|-----------------:|------------------:|-------:|
|            32 |   363.04 ± 7.12  |   353.28 ± 5.94   | +2.8%  |
|           128 |   360.39 ± 10.38 |   349.56 ± 0.72   | +3.1%  |
|           256 |   346.54 ± 11.24 |   349.69 ± 2.78   | -0.9%  |
|           512 |   325.66 ± 1.96  |   339.50 ± 1.25   | -4.1%  |

### Analysis

tinylama wins at short sequences (32-128 tokens) where kernel launch
overhead dominates — our fused kernels eliminate more launches than
llama.cpp. As sequences grow (256-512), llama.cpp's FlashAttention
scales better than our shared-memory attention kernel, and the gap
reverses.

The crossover point is around 256 tokens — suggesting the attention
kernel is the primary target for further optimization at longer contexts.
