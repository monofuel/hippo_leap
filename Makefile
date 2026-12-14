.PHONY: sync test test-kernels test-scheduler test-moe-lora-grouped test-vision integration-test e2e-test build build-hippo build-megakernel build-naive build-graph tools bench bench-gpu

NIMBY_SYNC_FLAGS ?=
TARGET_MACHINE ?= azem
TARGET_MODEL ?= tinyllama_q2k

# Shared flags for all GPU builds
NIM_COMMON_FLAGS = --cc:hipcc -d:release -d:useMalloc -d:HippoRuntime:HIP

# Sync locked dependencies into the parent Nimby 0.2.x workspace (`cd .. && nimby create`).
sync:
	nimby sync $(NIMBY_SYNC_FLAGS) nimby.lock

# --- Build targets ---

# Modular pure-Hippo backend (default: supports Qwen3.5, Qwen3.6 MoE, Qwen4, Llama)
build-hippo:
	nim cpp $(NIM_COMMON_FLAGS) \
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

# CPU-only BatchScheduler multi-threaded ORC / LoRA swap regression test (no GPU needed)
test-scheduler:
	nim cpp -d:HippoRuntime:SIMPLE --threads:on --mm:orc -d:useMalloc -d:release $(NIM_TEST_FLAGS) -r tests/simple_scheduler_lora.nim

# Grouped/batched routed-MoE LoRA numerical equivalence test (CPU SIMPLE; use --cc:hipcc -d:HippoRuntime:HIP for GPU E2E)
test-moe-lora-grouped:
	nim cpp -d:HippoRuntime:SIMPLE -d:release -d:useMalloc $(NIM_TEST_FLAGS) -r tests/simple_moe_lora_grouped.nim

# Vision Transformer and Qwen4 3D IMROPE kernel parity test (CPU SIMPLE; use --cc:hipcc -d:HippoRuntime:HIP for GPU)
test-vision:
	nim cpp -d:HippoRuntime:SIMPLE -d:release -d:useMalloc $(NIM_TEST_FLAGS) -r tests/simple_vision_kernels.nim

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
