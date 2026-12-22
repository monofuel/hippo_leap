#!/usr/bin/env bash
# Self-contained NVIDIA Blackwell G4 (sm_120, 96 GiB) verification & benchmark runner for hippo_leap.
#
# Invocable in one shot on Colab (e.g. fw-gpu-20261220-172):
#   bash scripts/bench_blackwell_g4.sh
#
# Key environment overrides:
#   MODEL_PATH=/content/.../racha-qwen4-35b-a3b-v12-base-Q4_K_XL.gguf
#   LORA_SPEC=/content/.../lora-r20-085:0.85   (optional; auto-discovered if present)
#   OUT_DIR=/content/blackwell_leap_bench
#   CUDA_ARCH=sm_120                            (or blackwell)
#   PREBUILT_BIN=/path/to/hippo_leap            (optional; reused if executable & runnable)
#   ROOFLINE_DIR=../hippo_roofline              (optional; also checks /content/hippo_roofline)
#   RUNS=3 WARMUP=2 TOKENS=128 CONTEXT=4096
#   SKIP_TESTS=0 SKIP_ROOFLINE=0 SKIP_BENCH=0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

OUT_DIR="${OUT_DIR:-/content/blackwell_leap_bench}"
CUDA_ARCH="${CUDA_ARCH:-sm_120}"
MODEL_PATH="${MODEL_PATH:-}"
LORA_SPEC="${LORA_SPEC:-}"
PREBUILT_BIN="${PREBUILT_BIN:-}"
ROOFLINE_DIR="${ROOFLINE_DIR:-}"
RUNS="${RUNS:-3}"
WARMUP="${WARMUP:-2}"
TOKENS="${TOKENS:-128}"
CONTEXT="${CONTEXT:-4096}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
SKIP_TESTS="${SKIP_TESTS:-0}"
SKIP_ROOFLINE="${SKIP_ROOFLINE:-0}"
SKIP_BENCH="${SKIP_BENCH:-0}"
PROFILE_STAGES="${PROFILE_STAGES:-0}"
BUILD_CACHE="${BUILD_CACHE:-/tmp/hippo_leap_sm120_cache}"
DEPS_DIR="${DEPS_DIR:-/tmp/hippo_leap_sm120_deps}"

mkdir -p "$OUT_DIR" "$BUILD_CACHE"

# Ensure CUDA and Nim toolchains are on PATH for Colab / Ubuntu / Gentoo layouts.
for p in /usr/local/cuda/bin /opt/cuda/bin "$HOME/.nimble/bin" /opt/nim/bin /usr/local/bin; do
  if [ -d "$p" ] && [[ ":$PATH:" != *":$p:"* ]]; then
    export PATH="$p:$PATH"
  fi
done
for libdir in /usr/local/cuda/lib64 /opt/cuda/lib64; do
  if [ -d "$libdir" ] && [[ ":${LD_LIBRARY_PATH:-}:" != *":$libdir:"* ]]; then
    export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done

log() {
  printf '[blackwell-g4 %s] %s\n' "$(date +%H:%M:%S)" "$*"
}

json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\n'/\\n}"
  s="${s//$'\r'/}"
  s="${s//$'\t'/\\t}"
  printf '%s' "$s"
}

cd "$REPO_ROOT"

GIT_REV="$(git rev-parse --short HEAD 2>/dev/null || true)"; GIT_REV="${GIT_REV:-unknown}"
GIT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)"; GIT_BRANCH="${GIT_BRANCH:-unknown}"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '\r\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true)"; GPU_NAME="${GPU_NAME:-unknown}"
GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -cd '0-9' || true)"; GPU_VRAM_MIB="${GPU_VRAM_MIB:-0}"
GPU_DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '\r\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' || true)"; GPU_DRIVER="${GPU_DRIVER:-unknown}"
NVCC_VER="$(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' | head -n 1 || true)"; NVCC_VER="${NVCC_VER:-unknown}"
NIM_VER="$(nim --version 2>/dev/null | head -n 1 || true)"; NIM_VER="${NIM_VER:-missing}"
GLIBC_VER="$(ldd --version 2>/dev/null | head -n 1 || true)"; GLIBC_VER="${GLIBC_VER:-unknown}"

{
  echo "timestamp=$(date -Iseconds)"
  echo "host=$(hostname)"
  echo "git_rev=$GIT_REV"
  echo "git_branch=$GIT_BRANCH"
  echo "cuda_arch=$CUDA_ARCH"
  echo "gpu_name=$GPU_NAME"
  echo "gpu_vram_mib=$GPU_VRAM_MIB"
  echo "gpu_driver=$GPU_DRIVER"
  echo "nvcc=$NVCC_VER"
  echo "nim=$NIM_VER"
  echo "glibc=$GLIBC_VER"
  echo "--- nvidia-smi ---"
  nvidia-smi 2>&1 || true
} > "$OUT_DIR/env_info.txt"

log "Host=$(hostname) GPU='$GPU_NAME' (${GPU_VRAM_MIB} MiB) Driver=$GPU_DRIVER nvcc='$NVCC_VER' git=$GIT_REV"
log "Output directory: $OUT_DIR"

# Auto-discover cached Qwen4-35B-A3B GGUF if MODEL_PATH was not provided.
if [ -z "$MODEL_PATH" ] && [ "$SKIP_BENCH" != "1" ]; then
  for search_root in /content /content/models /content/gguf /mnt/steel-chest/LLM; do
    [ -d "$search_root" ] || continue
    found="$(find "$search_root" -maxdepth 4 -type f \( -iname '*qwen4*35b*q4_k_xl*.gguf' -o -iname '*racha-qwen4-35b*.gguf' \) ! -iname '*mmproj*' 2>/dev/null | sort | head -n 1 || true)"
    if [ -n "$found" ]; then
      MODEL_PATH="$found"
      break
    fi
  done
  if [ -z "$MODEL_PATH" ]; then
    for search_root in /content /content/models /content/gguf; do
      [ -d "$search_root" ] || continue
      found="$(find "$search_root" -maxdepth 4 -type f -iname '*.gguf' ! -iname '*mmproj*' ! -iname '*lora*' 2>/dev/null | sort | head -n 1 || true)"
      if [ -n "$found" ]; then
        MODEL_PATH="$found"
        break
      fi
    done
  fi
fi

# Auto-discover LoRA adapter if LORA_SPEC was not provided.
if [ -z "$LORA_SPEC" ] && [ "$SKIP_BENCH" != "1" ]; then
  for search_root in /content /content/models /content/loras; do
    [ -d "$search_root" ] || continue
    found_lora="$(find "$search_root" -maxdepth 4 \( -type d -iname 'lora-r20-085' -o -type f -iname '*lora*r20*.safetensors' -o -type f -iname '*lora*.gguf' \) 2>/dev/null | sort | head -n 1 || true)"
    if [ -n "$found_lora" ]; then
      LORA_SPEC="${found_lora}:0.85"
      break
    fi
  done
fi

log "MODEL_PATH=${MODEL_PATH:-<none>}"
log "LORA_SPEC=${LORA_SPEC:-<none>}"

# Resolve Nim dependencies (use parent ../nim.cfg if present, else nimby, else clone pinned commits from nimby.lock).
EXTRA_PATH_FLAGS=""
resolve_deps() {
  if [ -f "$REPO_ROOT/../nim.cfg" ]; then
    log "Using existing parent Nimby config: $REPO_ROOT/../nim.cfg"
    return 0
  fi
  if command -v nimby >/dev/null 2>&1; then
    log "Syncing dependencies via nimby..."
    (cd "$REPO_ROOT/.." && nimby create >/dev/null 2>&1 || true)
    (cd "$REPO_ROOT" && nimby sync nimby.lock)
    return 0
  fi
  log "No ../nim.cfg or nimby found; syncing pinned commits from nimby.lock into $DEPS_DIR..."
  mkdir -p "$DEPS_DIR"
  while read -r pkg ver url rev; do
    [ -z "${pkg:-}" ] && continue
    [[ "$pkg" == \#* ]] && continue
    local dst="$DEPS_DIR/$pkg"
    if [ ! -d "$dst/.git" ]; then
      git clone --quiet "$url" "$dst"
    fi
    (cd "$dst" && git checkout --quiet "$rev")
    if [ -d "$dst/src" ]; then
      EXTRA_PATH_FLAGS="$EXTRA_PATH_FLAGS --path:$dst/src"
    else
      EXTRA_PATH_FLAGS="$EXTRA_PATH_FLAGS --path:$dst"
    fi
  done < "$REPO_ROOT/nimby.lock"
}

# Resolve hippo_leap binary (reuse compatible PREBUILT_BIN if provided, otherwise build sm_120 CUDA).
HIPPO_BIN=""
NEED_BUILD=1
if [ -n "$PREBUILT_BIN" ] && [ -x "$PREBUILT_BIN" ]; then
  if "$PREBUILT_BIN" --help >/dev/null 2>&1; then
    log "Reusing compatible prebuilt binary: $PREBUILT_BIN"
    HIPPO_BIN="$PREBUILT_BIN"
    NEED_BUILD=0
  else
    log "Prebuilt binary $PREBUILT_BIN is not runnable here (likely glibc mismatch); building natively."
  fi
fi

if [ "$NEED_BUILD" = "1" ] || [ "$SKIP_TESTS" != "1" ]; then
  command -v nim >/dev/null 2>&1 || { echo "ERROR: nim not found on PATH." >&2; exit 1; }
  command -v nvcc >/dev/null 2>&1 || { echo "ERROR: nvcc not found on PATH." >&2; exit 1; }
  resolve_deps
fi

if [ "$NEED_BUILD" = "1" ]; then
  log "Building hippo_leap CUDA ($CUDA_ARCH, -j$JOBS)..."
  make build-cuda \
    CUDA_ARCH="$CUDA_ARCH" \
    NIM_CUDA_EXTRA_FLAGS="--parallelBuild:$JOBS --nimcache:$BUILD_CACHE/leap $EXTRA_PATH_FLAGS" \
    2>&1 | tee "$OUT_DIR/build_cuda.log"
  HIPPO_BIN="$REPO_ROOT/hippo_leap"
fi

"$HIPPO_BIN" --help >/dev/null
log "Binary ready: $HIPPO_BIN"

# 1. CUDA kernel parity tests (simple_gpu_kernels, simple_moe_lora_grouped, simple_vision_kernels).
TEST_KERNELS_STATUS="skipped"
TEST_MOE_LORA_STATUS="skipped"
TEST_VISION_STATUS="skipped"
TESTS_FAILED=0

if [ "$SKIP_TESTS" != "1" ]; then
  log "Running CUDA $CUDA_ARCH kernel parity test suite..."
  if make test-kernels-cuda \
      CUDA_ARCH="$CUDA_ARCH" \
      NIM_CUDA_EXTRA_FLAGS="--parallelBuild:$JOBS --nimcache:$BUILD_CACHE/kernels $EXTRA_PATH_FLAGS" \
      2>&1 | tee "$OUT_DIR/test_kernels.log"; then
    TEST_KERNELS_STATUS="pass"
  else
    TEST_KERNELS_STATUS="fail"
    TESTS_FAILED=1
    log "ERROR: test-kernels-cuda failed (continuing to remaining tests & roofline; see $OUT_DIR/test_kernels.log)"
  fi

  log "Running CUDA $CUDA_ARCH grouped MoE LoRA parity test..."
  if make test-moe-lora-grouped-cuda \
      CUDA_ARCH="$CUDA_ARCH" \
      NIM_CUDA_EXTRA_FLAGS="--parallelBuild:$JOBS --nimcache:$BUILD_CACHE/moe_lora $EXTRA_PATH_FLAGS" \
      2>&1 | tee "$OUT_DIR/test_moe_lora.log"; then
    TEST_MOE_LORA_STATUS="pass"
  else
    TEST_MOE_LORA_STATUS="fail"
    TESTS_FAILED=1
    log "ERROR: test-moe-lora-grouped-cuda failed (continuing to remaining tests & roofline; see $OUT_DIR/test_moe_lora.log)"
  fi

  log "Running CUDA $CUDA_ARCH vision kernel parity test..."
  if make test-vision-cuda \
      CUDA_ARCH="$CUDA_ARCH" \
      NIM_CUDA_EXTRA_FLAGS="--parallelBuild:$JOBS --nimcache:$BUILD_CACHE/vision $EXTRA_PATH_FLAGS" \
      2>&1 | tee "$OUT_DIR/test_vision.log"; then
    TEST_VISION_STATUS="pass"
  else
    TEST_VISION_STATUS="fail"
    TESTS_FAILED=1
    log "ERROR: test-vision-cuda failed (continuing to roofline; see $OUT_DIR/test_vision.log)"
  fi
fi

# 2. Optional hippo_roofline sm_120 hardware ceiling sweep.
ROOFLINE_STATUS="skipped"
ROOFLINE_JSON=""
if [ "$SKIP_ROOFLINE" != "1" ]; then
  if [ -z "$ROOFLINE_DIR" ]; then
    for cand in "$REPO_ROOT/../hippo_roofline" /content/hippo_roofline; do
      if [ -f "$cand/Makefile" ]; then
        ROOFLINE_DIR="$cand"
        break
      fi
    done
  fi
  if [ -n "$ROOFLINE_DIR" ] && [ -f "$ROOFLINE_DIR/Makefile" ]; then
    log "Running hippo_roofline CUDA ($CUDA_ARCH) from $ROOFLINE_DIR..."
    if [ -z "$EXTRA_PATH_FLAGS" ] && [ ! -f "$ROOFLINE_DIR/../nim.cfg" ] && [ ! -f "$ROOFLINE_DIR/nim.cfg" ]; then
      resolve_deps
    fi
    if [ "$CUDA_ARCH" = "blackwell" ]; then
      RF_GENCODE="-gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_120,code=compute_120"
    else
      RF_COMPUTE="${CUDA_ARCH/sm_/compute_}"
      RF_GENCODE="-gencode=arch=${RF_COMPUTE},code=${CUDA_ARCH} -gencode=arch=${RF_COMPUTE},code=${RF_COMPUTE}"
    fi
    if (
      cd "$ROOFLINE_DIR"
      NVCC_PREPEND_FLAGS="$RF_GENCODE -Wno-deprecated-gpu-targets" \
        nim cpp --cc:nvcc -d:release -d:useMalloc -d:HippoRuntime:CUDA \
        --parallelBuild:"$JOBS" --nimcache:"$BUILD_CACHE/roofline" \
        $EXTRA_PATH_FLAGS --path:src -o:"$BUILD_CACHE/hippo_roofline" src/hippo_roofline.nim
      "$BUILD_CACHE/hippo_roofline" run \
        --output="$OUT_DIR/roofline_${CUDA_ARCH}.json" \
        --svg="$OUT_DIR/roofline_${CUDA_ARCH}.svg"
    ) 2>&1 | tee "$OUT_DIR/roofline.log"; then
      ROOFLINE_STATUS="pass"
      ROOFLINE_JSON="$OUT_DIR/roofline_${CUDA_ARCH}.json"
    else
      ROOFLINE_STATUS="fail"
      log "WARNING: hippo_roofline failed (continuing to hippo_leap benchmarks; see $OUT_DIR/roofline.log)"
    fi
  else
    log "hippo_roofline not found; skipping roofline sweep."
  fi
fi

# 3. Real Blackwell G4 inference benchmark suite.
CODING_PROMPT="Write a clean, idiomatic Nim module implementing a generic thread-safe LRU cache with O(1) get and put operations, TTL expiration, and unit tests."

make_repeat_prompt() {
  local target_words="$1"
  local unit="The Blackwell GPU runs quantized sparse mixture-of-experts inference with linear attention and multi-token prediction across long context windows cleanly. "
  local out=""
  local reps=$(( (target_words / 20) + 1 ))
  local i
  for (( i = 0; i < reps; i++ )); do
    out+="$unit"
  done
  printf '%s' "$out"
}

CASE_NAMES=()
CASE_DESCS=()
CASE_PP_MEAN=()
CASE_PP_STD=()
CASE_WALL_MEAN=()
CASE_WALL_STD=()
CASE_GPU_MEAN=()
CASE_GPU_STD=()
CASE_MTP_ACC=()
CASE_MTP_TPS=()
CASE_LOG_FILES=()

parse_stat_field() {
  local log_file="$1"
  local prefix="$2"
  local field="$3" # mean or std
  awk -v p="$prefix" -v f="$field" '
    index($0, p ":") == 1 {
      line = substr($0, length(p) + 2)
      gsub(/[^0-9.]+/, " ", line)
      n = split(line, vals, " ")
      c = 0
      for (i = 1; i <= n; i++) {
        if (vals[i] ~ /^[0-9]+\.[0-9]+$/) {
          out[++c] = vals[i]
        }
      }
      if (f == "mean" && c >= 1) res = out[1]
      else if (f == "std" && c >= 2) res = out[2]
    }
    END { print (res == "" ? "null" : res) }
  ' "$log_file"
}

parse_mtp_field() {
  local log_file="$1"
  local field="$2" # acc or tps
  awk -v f="$field" '
    index($0, "MTP :") == 1 {
      if (f == "acc") {
        if (match($0, /\([0-9]+\.[0-9]+%\)/)) {
          s = substr($0, RSTART + 1, RLENGTH - 3)
          val = s
        }
      } else {
        if (match($0, /[0-9]+\.[0-9]+ tok\/step/)) {
          s = substr($0, RSTART, RLENGTH - 9)
          val = s
        }
      }
    }
    END { print (val == "" ? "null" : val) }
  ' "$log_file"
}

run_case() {
  local name="$1"
  local desc="$2"
  shift 2
  local logfile="$OUT_DIR/bench_${name}.log"
  log "Running benchmark [$name]: $desc"
  local prof_args=()
  if [ "$PROFILE_STAGES" = "1" ]; then
    prof_args+=(--profile-stages)
  fi
  "$HIPPO_BIN" bench \
    --model "$MODEL_PATH" \
    --no-host-emb \
    --kv-quant q8_0 \
    --context "$CONTEXT" \
    --runs "$RUNS" \
    --warmup "$WARMUP" \
    "${prof_args[@]}" \
    "$@" 2>&1 | tee "$logfile"

  CASE_NAMES+=("$name")
  CASE_DESCS+=("$desc")
  CASE_PP_MEAN+=("$(parse_stat_field "$logfile" "PP  " mean)")
  CASE_PP_STD+=("$(parse_stat_field "$logfile" "PP  " std)")
  CASE_WALL_MEAN+=("$(parse_stat_field "$logfile" "Wall" mean)")
  CASE_WALL_STD+=("$(parse_stat_field "$logfile" "Wall" std)")
  CASE_GPU_MEAN+=("$(parse_stat_field "$logfile" "GPU " mean)")
  CASE_GPU_STD+=("$(parse_stat_field "$logfile" "GPU " std)")
  CASE_MTP_ACC+=("$(parse_mtp_field "$logfile" acc)")
  CASE_MTP_TPS+=("$(parse_mtp_field "$logfile" tps)")
  CASE_LOG_FILES+=("bench_${name}.log")
}

if [ "$SKIP_BENCH" != "1" ] && [ "$TESTS_FAILED" = "0" ]; then
  if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: No GGUF model found. Set MODEL_PATH=/path/to/model.gguf and re-run." >&2
    exit 1
  fi

  run_case "b1_mtp0_base" "B=1 MTP=0 Coding NoThink BASE (CUDA Graphs)" \
    --prompt "$CODING_PROMPT" --reasoning-effort off --tokens "$TOKENS" --batch 1 --mtp 0

  run_case "b1_mtp3_base" "B=1 MTP=3 Coding NoThink BASE (CUDA Graphs)" \
    --prompt "$CODING_PROMPT" --reasoning-effort off --tokens "$TOKENS" --batch 1 --mtp 3

  run_case "b4_mtp0_base" "B=4 MTP=0 Coding NoThink BASE (CUDA Graphs)" \
    --prompt "$CODING_PROMPT" --reasoning-effort off --tokens "$TOKENS" --batch 4 --mtp 0

  run_case "b4_mtp3_base" "B=4 MTP=3 Coding NoThink BASE (CUDA Graphs)" \
    --prompt "$CODING_PROMPT" --reasoning-effort off --tokens "$TOKENS" --batch 4 --mtp 3

  PP512_PROMPT="$(make_repeat_prompt 410)"
  run_case "pp512_base" "Prefill ~512 tok BASE (--raw -n 16)" \
    --prompt "$PP512_PROMPT" --raw --tokens 16 --batch 1 --mtp 0

  PP2048_PROMPT="$(make_repeat_prompt 1640)"
  run_case "pp2048_base" "Prefill ~2048 tok BASE (--raw -n 16)" \
    --prompt "$PP2048_PROMPT" --raw --tokens 16 --batch 1 --mtp 0

  if [ -n "$LORA_SPEC" ]; then
    run_case "b1_mtp3_lora_greedy" "B=1 MTP=3 Coding Think +LoRA (greedy)" \
      --prompt "$CODING_PROMPT" --lora "$LORA_SPEC" --tokens "$TOKENS" --batch 1 --mtp 3

    run_case "b1_mtp3_lora_stoch" "B=1 MTP=3 Coding Think +LoRA (T=0.6 top_p=0.95 top_k=20 pres=0.5)" \
      --prompt "$CODING_PROMPT" --lora "$LORA_SPEC" --tokens "$TOKENS" --batch 1 --mtp 3 \
      --temperature 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.5 --seed 42

    run_case "b4_mtp3_lora_stoch" "B=4 MTP=3 Coding Think +LoRA (T=0.6 top_p=0.95 top_k=20 pres=0.5)" \
      --prompt "$CODING_PROMPT" --lora "$LORA_SPEC" --tokens "$TOKENS" --batch 4 --mtp 3 \
      --temperature 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.5 --seed 42
  fi
fi

# Capture post-run GPU health snapshot.
nvidia-smi > "$OUT_DIR/nvidia_smi_after.txt" 2>&1 || true

# Emit structured summary.json and summary.md.
SUMMARY_JSON="$OUT_DIR/summary.json"
SUMMARY_MD="$OUT_DIR/summary.md"

{
  printf '{\n'
  printf '  "timestamp": "%s",\n' "$(json_escape "$(date -Iseconds)")"
  printf '  "host": "%s",\n' "$(json_escape "$(hostname)")"
  printf '  "git_rev": "%s",\n' "$(json_escape "$GIT_REV")"
  printf '  "cuda_arch": "%s",\n' "$(json_escape "$CUDA_ARCH")"
  printf '  "gpu_name": "%s",\n' "$(json_escape "$GPU_NAME")"
  printf '  "gpu_vram_mib": %s,\n' "${GPU_VRAM_MIB:-0}"
  printf '  "gpu_driver": "%s",\n' "$(json_escape "$GPU_DRIVER")"
  printf '  "nvcc": "%s",\n' "$(json_escape "$NVCC_VER")"
  printf '  "model_path": "%s",\n' "$(json_escape "$MODEL_PATH")"
  printf '  "lora_spec": "%s",\n' "$(json_escape "$LORA_SPEC")"
  printf '  "tests": {\n'
  printf '    "simple_gpu_kernels": "%s",\n' "$TEST_KERNELS_STATUS"
  printf '    "simple_moe_lora_grouped": "%s",\n' "$TEST_MOE_LORA_STATUS"
  printf '    "simple_vision_kernels": "%s"\n' "$TEST_VISION_STATUS"
  printf '  },\n'
  printf '  "roofline": {\n'
  printf '    "status": "%s",\n' "$ROOFLINE_STATUS"
  printf '    "json": "%s"\n' "$(json_escape "$ROOFLINE_JSON")"
  printf '  },\n'
  printf '  "benchmarks": [\n'
  for (( idx = 0; idx < ${#CASE_NAMES[@]}; idx++ )); do
    comma=","
    if (( idx + 1 == ${#CASE_NAMES[@]} )); then comma=""; fi
    printf '    {"name": "%s", "description": "%s", "pp_tok_s": %s, "pp_std": %s, "wall_tok_s": %s, "wall_std": %s, "gpu_tok_s": %s, "gpu_std": %s, "mtp_accept_pct": %s, "mtp_tok_per_step": %s, "log": "%s"}%s\n' \
      "$(json_escape "${CASE_NAMES[$idx]}")" \
      "$(json_escape "${CASE_DESCS[$idx]}")" \
      "${CASE_PP_MEAN[$idx]}" \
      "${CASE_PP_STD[$idx]}" \
      "${CASE_WALL_MEAN[$idx]}" \
      "${CASE_WALL_STD[$idx]}" \
      "${CASE_GPU_MEAN[$idx]}" \
      "${CASE_GPU_STD[$idx]}" \
      "${CASE_MTP_ACC[$idx]}" \
      "${CASE_MTP_TPS[$idx]}" \
      "$(json_escape "${CASE_LOG_FILES[$idx]}")" \
      "$comma"
  done
  printf '  ]\n'
  printf '}\n'
} > "$SUMMARY_JSON"

{
  echo "# Blackwell G4 ($CUDA_ARCH) hippo_leap Benchmark Summary"
  echo ""
  echo "- **GPU:** $GPU_NAME (${GPU_VRAM_MIB} MiB), Driver $GPU_DRIVER, $NVCC_VER"
  echo "- **Commit:** \`$GIT_REV\` (\`$GIT_BRANCH\`)"
  echo "- **Model:** \`$MODEL_PATH\`"
  if [ -n "$LORA_SPEC" ]; then
    echo "- **LoRA:** \`$LORA_SPEC\`"
  fi
  echo "- **Parity tests:** kernels=\`$TEST_KERNELS_STATUS\`, moe_lora=\`$TEST_MOE_LORA_STATUS\`, vision=\`$TEST_VISION_STATUS\`"
  echo "- **Roofline:** \`$ROOFLINE_STATUS\` ${ROOFLINE_JSON:+(\`$ROOFLINE_JSON\`)}"
  echo ""
  if (( ${#CASE_NAMES[@]} > 0 )); then
    echo "| Case | PP (tok/s) | Wall (tok/s) | GPU (tok/s) | MTP Accept | Tok/Step |"
    echo "|---|---:|---:|---:|---:|---:|"
    for (( idx = 0; idx < ${#CASE_NAMES[@]}; idx++ )); do
      acc="${CASE_MTP_ACC[$idx]}"
      tps="${CASE_MTP_TPS[$idx]}"
      [ "$acc" = "null" ] && acc="-" || acc="${acc}%"
      [ "$tps" = "null" ] && tps="-"
      printf '| `%s` | %s ± %s | %s ± %s | %s ± %s | %s | %s |\n' \
        "${CASE_NAMES[$idx]}" \
        "${CASE_PP_MEAN[$idx]}" "${CASE_PP_STD[$idx]}" \
        "${CASE_WALL_MEAN[$idx]}" "${CASE_WALL_STD[$idx]}" \
        "${CASE_GPU_MEAN[$idx]}" "${CASE_GPU_STD[$idx]}" \
        "$acc" "$tps"
    done
  fi
} > "$SUMMARY_MD"

log "Done! Summary written to:"
log "  $SUMMARY_JSON"
log "  $SUMMARY_MD"
cat "$SUMMARY_MD"
if [ "$TESTS_FAILED" != "0" ]; then
  log "Exiting non-zero because one or more CUDA parity tests failed (roofline & summary were still collected)."
  exit 1
fi
