.PHONY: sync test test-kernels test-kernels-cuda test-scheduler test-moe-lora-grouped test-moe-lora-grouped-cuda test-vision test-vision-cuda integration-test e2e-test build build-hippo build-cuda build-megakernel build-naive build-graph tools bench bench-gpu

NIMBY_SYNC_FLAGS ?=
TARGET_MACHINE ?= azem
TARGET_MODEL ?= tinyllama_q2k

# Shared flags for AMD HIP GPU builds
NIM_COMMON_FLAGS = --cc:hipcc -d:release -d:useMalloc -d:HippoRuntime:HIP

# NVIDIA CUDA build flags (requires nvcc; supports Pascal sm_61 on CUDA <=12.9 through Blackwell sm_120).
# CUDA_ARCH accepts:
#   - portable (default): sm_80 + compute_80 PTX (Ampere/Ada/Hopper/Blackwell on CUDA >= 11.8)
#   - pascal / burtgang / sm_61: native sm_61 SASS + compute_61 PTX (GTX 1070 / GP104, CUDA <= 12.9)
#   - blackwell: sm_80 + sm_100 + sm_120 + compute_100 PTX (requires CUDA >= 12.8)
#   - any explicit SM (e.g. sm_61, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120): native SASS + matching PTX
# Nim's --cc:nvcc wraps --passC inside -Xcompiler="...", so nvcc arch flags go via NVCC_PREPEND_FLAGS.
CUDA_ARCH ?= portable
ifeq ($(CUDA_ARCH),blackwell)
CUDA_GENCODE ?= -gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_100,code=sm_100 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_100,code=compute_100
else ifeq ($(CUDA_ARCH),portable)
CUDA_GENCODE ?= -gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_80,code=compute_80
else ifneq (,$(filter $(CUDA_ARCH),pascal burtgang))
CUDA_GENCODE ?= -gencode=arch=compute_61,code=sm_61 -gencode=arch=compute_61,code=compute_61
else
CUDA_COMPUTE := $(subst sm_,compute_,$(CUDA_ARCH))
CUDA_GENCODE ?= -gencode=arch=$(CUDA_COMPUTE),code=$(CUDA_ARCH) -gencode=arch=$(CUDA_COMPUTE),code=$(CUDA_COMPUTE)
endif
CUDA_NVCC_FLAGS ?= $(CUDA_GENCODE) -Wno-deprecated-gpu-targets -diag-suppress=177,550,1305,2464
NIM_CUDA_EXTRA_FLAGS ?=
NIM_CUDA_FLAGS = --cc:nvcc -d:release -d:useMalloc -d:HippoRuntime:CUDA $(NIM_CUDA_EXTRA_FLAGS)
NIM_CUDA_ENV = NVCC_PREPEND_FLAGS="$(CUDA_NVCC_FLAGS)"

# Sync locked dependencies into the parent Nimby 0.2.x workspace (`cd .. && nimby create`).
sync:
	nimby sync $(NIMBY_SYNC_FLAGS) nimby.lock

# --- Build targets ---

# Modular pure-Hippo backend (default: supports Qwen3.5, Qwen3.6 MoE, Qwen4, Llama)
build-hippo:
	nim cpp $(NIM_COMMON_FLAGS) \
		-o:hippo_leap src/hippo_leap.nim

# Modular pure-Hippo backend compiled for NVIDIA CUDA via nvcc
build-cuda:
	$(NIM_CUDA_ENV) nim cpp $(NIM_CUDA_FLAGS) \
		-o:hippo_leap src/hippo_leap.nim

# Legacy TinyLlama Q2_K specialized backend
build-megakernel:
	nim cpp $(NIM_COMMON_FLAGS) \
		-d:backendMegakernel -d:useIndividualLaunches \
		-d:targetMachine=$(TARGET_MACHINE) -d:targetModel=$(TARGET_MODEL) \
		-o:hippo_leap_megakernel src/hippo_leap.nim

# Legacy naive backend
build-naive:
	nim cpp $(NIM_COMMON_FLAGS) \
		-d:backendNaive \
		-o:hippo_leap_naive src/hippo_leap.nim

# Default build is the modular pure-Hippo backend
build: build-hippo

tools:
	nim c -o:health_check src/tools/health_check.nim

# --- Benchmark targets ---

build-graph:
	nim cpp $(NIM_COMMON_FLAGS) \
		-d:backendMegakernel -d:useIndividualLaunches -d:useGraphCapture \
		-d:targetMachine=$(TARGET_MACHINE) -d:targetModel=$(TARGET_MODEL) \
		-o:hippo_leap src/hippo_leap.nim

bench: build-megakernel
	./hippo_leap bench -m /mnt/steel-chest/LLM/lmstudio/models/TinyLlama-1.1B-Chat-v1.0.Q2_K.gguf

bench-gpu:
	nim cpp $(NIM_COMMON_FLAGS) \
		-d:backendMegakernel -d:useIndividualLaunches \
		-d:targetMachine=$(TARGET_MACHINE) -d:targetModel=$(TARGET_MODEL) \
		-r tests/bench_gpu.nim

NIM_TEST_FLAGS ?= --hints:off --warnings:off

# CPU-only unit tests (no GPU needed)
test:
	@files=$$(ls tests/test_*.nim 2>/dev/null); \
	if [ -z "$$files" ]; then \
		echo "No unit tests found in tests/test_*.nim"; \
		exit 0; \
	fi; \
	fail=0; \
	pids=""; \
	for f in $$files; do \
		( nim r $(NIM_TEST_FLAGS) "$$f" 2>&1 | sed "s|^|[$$f] |" ) & \
		pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do \
		wait $$pid || fail=1; \
	done; \
	exit $$fail

# CPU-only Hippo SIMPLE kernel parity tests (no GPU needed)
test-kernels:
	nim cpp -d:HippoRuntime:SIMPLE $(NIM_TEST_FLAGS) -r tests/simple_gpu_kernels.nim

# NVIDIA CUDA GPU kernel parity tests (requires nvcc + NVIDIA GPU)
test-kernels-cuda:
	$(NIM_CUDA_ENV) nim cpp $(NIM_CUDA_FLAGS) $(NIM_TEST_FLAGS) -r tests/simple_gpu_kernels.nim

# CPU-only BatchScheduler multi-threaded ORC / LoRA swap regression test (no GPU needed)
test-scheduler:
	nim cpp -d:HippoRuntime:SIMPLE --threads:on --mm:orc -d:useMalloc -d:release $(NIM_TEST_FLAGS) -r tests/simple_scheduler_lora.nim

# Grouped/batched routed-MoE LoRA numerical equivalence test (CPU SIMPLE; use --cc:hipcc -d:HippoRuntime:HIP for GPU E2E)
test-moe-lora-grouped:
	nim cpp -d:HippoRuntime:SIMPLE -d:release -d:useMalloc $(NIM_TEST_FLAGS) -r tests/simple_moe_lora_grouped.nim

# Grouped/batched routed-MoE LoRA numerical equivalence test on NVIDIA CUDA
test-moe-lora-grouped-cuda:
	$(NIM_CUDA_ENV) nim cpp $(NIM_CUDA_FLAGS) $(NIM_TEST_FLAGS) -r tests/simple_moe_lora_grouped.nim

# Vision Transformer and Qwen4 3D IMROPE kernel parity test (CPU SIMPLE; use --cc:hipcc -d:HippoRuntime:HIP for GPU)
test-vision:
	nim cpp -d:HippoRuntime:SIMPLE -d:release -d:useMalloc $(NIM_TEST_FLAGS) -r tests/simple_vision_kernels.nim

# Vision Transformer and Qwen4 3D IMROPE kernel parity test on NVIDIA CUDA
test-vision-cuda:
	$(NIM_CUDA_ENV) nim cpp $(NIM_CUDA_FLAGS) $(NIM_TEST_FLAGS) -r tests/simple_vision_kernels.nim

# GPU integration tests (requires nim cpp + hipcc)
integration-test:
	@export TMPDIR=/dev/shm; \
	files=$$(ls tests/integration_*.nim 2>/dev/null); \
	if [ -z "$$files" ]; then \
		echo "No integration tests found in tests/integration_*.nim"; \
		exit 0; \
	fi; \
	fail=0; \
	pids=""; \
	for f in $$files; do \
		( nim cpp $(NIM_COMMON_FLAGS) $(NIM_TEST_FLAGS) --run "$$f" 2>&1 | sed "s|^|[$$f] |" ) & \
		pids="$$pids $$!"; \
	done; \
	for pid in $$pids; do \
		wait $$pid || fail=1; \
	done; \
	exit $$fail

e2e-test:
	@found=0; \
	for f in tests/e2e_*.nim; do \
		[ -e "$$f" ] || continue; \
		found=1; \
		echo "--- $$f ---"; \
		nim r $(NIM_TEST_FLAGS) "$$f" || exit 1; \
	done; \
	if [ $$found -eq 0 ]; then \
		echo "No e2e tests found in tests/e2e_*.nim"; \
	fi
