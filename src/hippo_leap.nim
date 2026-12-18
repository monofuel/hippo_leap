import
  std/[os, strformat, strutils],
  ./hippo_leap/[common, config, server, cmd_chat, cmd_bench, cmd_tokenize]

const
  Usage = """hippo_leap - OpenAI-compatible LLM inference server

Usage:
  hippo_leap serve [options] Start the inference server
  hippo_leap chat            Interactive chat REPL
  hippo_leap bench           Run inference benchmarks
  hippo_leap tokenize <text> Show tokenization of text
  hippo_leap --version       Print version
  hippo_leap --help          Show this help

Serve Options (override environment):
  -m, --model <path>         Path to GGUF model file
      --served-model-name <id>  Canonical model ID stamped in responses, /health, and /v1/models
  -p, --port <port>          Server port (default: 8080)
      --address <addr>       Bind address (default: 0.0.0.0)
  -c, --context <len>        Max context length per slot (default: 2048)
  -n, --max-tokens <n>       Default max tokens per response (default: 256)
      --mtp <n>              MTP draft tokens per step (default: 0)
      --parallel <n>         Continuous-batching slots 1..8 (default: 1)
      --lora <path[:scale]>  Initial runtime LoRA adapter
      --lora-dir <dir>       Directory of runtime LoRA adapters
      --host-emb             Keep token_embd.weight mapped in host RAM (default: auto on discrete GPUs)
      --no-host-emb          Upload token_embd.weight to GPU VRAM
      --host-kv              Keep attention K/V and raw indexer K caches in pinned zero-copy host RAM
      --kv-quant <f16|q8_0>  KV cache storage quantization (default: f16)
      --prefix-cache-ram-gb <gb>  Pinned host RAM budget in GiB for LRU prefix-state cache (default: auto, 0=off)
      --stream-priority <high|normal|low>  GPU stream scheduling priority (default: high)
      --mmproj <path|auto>   Vision projector GGUF path (or 'auto' for sibling mmproj*.gguf)
      --host-mmproj          Keep vision projector in host RAM and stream layers on demand (~0 persistent VRAM)
      --no-host-mmproj       Keep vision projector resident in GPU VRAM
      --image-max-tokens <n> Max merged vision tokens per image (default: 2116)
      --penalty-last-n <n>   Sliding window for presence/repeat penalties (0=unbounded, default: 0)
      --no-vram-check        Skip preflight discrete-GPU VRAM budget check

Environment:
  HIPPO_LEAP_MODEL           Path to GGUF model file (required for inference)
  HIPPO_LEAP_SERVED_MODEL_NAME  Canonical model ID stamped in responses, /health, and /v1/models
  HIPPO_LEAP_PORT            Server port (default: 8080)
  HIPPO_LEAP_ADDRESS         Bind address (default: 0.0.0.0)
  HIPPO_LEAP_MAX_TOKENS      Default max tokens per response (default: 256)
  HIPPO_LEAP_MAX_CONTEXT     Max context length (default: 2048)
  HIPPO_LEAP_MTP             MTP draft tokens per step (default: 0)
  HIPPO_LEAP_PARALLEL        Continuous-batching slots 1..8 (default: 1)
  HIPPO_LEAP_HOST_EMB        Host-map token_embd.weight: auto|on|off (default: auto)
  HIPPO_LEAP_HOST_KV         Set to 1 to keep K/V + raw indexer K in pinned zero-copy host RAM
  HIPPO_LEAP_KV_QUANT        KV cache quantization: f16|q8_0 (default: f16)
  HIPPO_LEAP_PREFIX_CACHE_RAM_GB  Host RAM budget in GiB for LRU prefix-state cache (default: auto)
  HIPPO_LEAP_STREAM_PRIORITY      GPU stream priority: high|normal|low (default: high)
  HIPPO_LEAP_MMPROJ          Vision projector GGUF path (or 'auto')
  HIPPO_LEAP_HOST_MMPROJ     Host-stream vision projector: auto|on|off (default: auto)
  HIPPO_LEAP_IMAGE_MAX_TOKENS Max merged vision tokens per image (default: 2116)
  HIPPO_LEAP_PENALTY_LAST_N  Sliding window for presence/repeat penalties (0=unbounded)
  HIPPO_LEAP_NO_VRAM_CHECK   Set to 1 to skip preflight discrete-GPU VRAM check"""

proc cmdServe(args: seq[string]) =
  ## Start the HTTP inference server, applying CLI flag overrides over environment config.
  var cfg = loadConfig()
  var i = 0
  while i < args.len:
    case args[i]
    of "-m", "--model":
      inc i
      if i < args.len: cfg.modelPath = args[i]
    of "--served-model-name":
      inc i
      if i < args.len: cfg.servedModelName = args[i].strip()
    of "-p", "--port":
      inc i
      if i < args.len: cfg.port = parseInt(args[i])
    of "--address":
      inc i
      if i < args.len: cfg.address = args[i]
    of "-c", "--context":
      inc i
      if i < args.len: cfg.maxContextLen = parseInt(args[i])
    of "-n", "--max-tokens":
      inc i
      if i < args.len: cfg.maxTokens = parseInt(args[i])
    of "--mtp":
      inc i
      if i < args.len: cfg.mtpDrafts = parseInt(args[i])
    of "--parallel":
      inc i
      if i < args.len: cfg.parallelSlots = clamp(parseInt(args[i]), 1, 8)
    of "--lora":
      inc i
      if i < args.len: cfg.loraPath = args[i]
    of "--lora-dir":
      inc i
      if i < args.len: cfg.loraDir = args[i]
    of "--host-emb":
      cfg.hostEmbMode = hemOn
    of "--no-host-emb":
      cfg.hostEmbMode = hemOff
    of "--host-kv":
      cfg.hostKv = true
    of "--kv-quant":
      inc i
      if i < args.len: cfg.kvQuantQ8 = parseKvQuantQ8(args[i])
    of "--prefix-cache-ram-gb":
      inc i
      if i < args.len: cfg.prefixCacheRamGb = parseFloat(args[i])
    of "--stream-priority":
      inc i
      if i < args.len: cfg.streamPriority = parseStreamPriority(args[i])
    of "--mmproj":
      inc i
      if i < args.len: cfg.mmprojPath = args[i]
    of "--host-mmproj":
      cfg.hostMmprojMode = hemOn
    of "--no-host-mmproj":
      cfg.hostMmprojMode = hemOff
    of "--image-max-tokens":
      inc i
      if i < args.len: cfg.imageMaxTokens = parseInt(args[i])
    of "--penalty-last-n":
      inc i
      if i < args.len: cfg.penaltyLastN = max(0, parseInt(args[i]))
    of "--no-vram-check":
      cfg.skipVramCheck = true
    of "-h", "--help":
      echo Usage
      quit(0)
    else:
      echo &"hippo_leap serve: unknown option '{args[i]}'"
      echo Usage
      quit(1)
    inc i

  if cfg.modelPath.len == 0:
    echo "WARNING: HIPPO_LEAP_MODEL not set. Server will start without inference."
  elif not fileExists(cfg.modelPath):
    echo &"Error: model file not found: {cfg.modelPath}"
    quit(1)
  runServer(cfg)

when isMainModule:
  let args = commandLineParams()

  if args.len == 0:
    echo Usage
    quit(0)

  case args[0]
  of "serve":
    cmdServe(args[1..^1])
  of "chat":
    cmdChat(args[1..^1])
  of "bench":
    cmdBench(args[1..^1])
  of "tokenize":
    cmdTokenize(args[1..^1])
  of "--version":
    echo Version
  of "--help", "-h":
    echo Usage
  else:
    echo &"hippo_leap: unknown command '{args[0]}'"
    echo Usage
    quit(1)
