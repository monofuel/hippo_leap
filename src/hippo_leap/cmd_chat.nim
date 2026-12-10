## Interactive chat REPL CLI command.

import
  std/[os, strutils, strformat, times],
  ./[config, inference, safetensors]

const
  ChatUsage = """Usage: hippo_leap chat [options]

Options:
  --model, -m <path>    GGUF model file (or HIPPO_LEAP_MODEL env)
  --tokens, -n <int>    Max tokens per response (default: 256)
  --context <int>       Max context length (default: 2048)
  --mtp <int>           MTP speculative draft tokens per step (default: 0, off)
  --lora <path[:scale]> Runtime LoRA adapter (or HIPPO_LEAP_LORA env)
  --host-emb            Keep token_embd.weight mapped in host RAM (default: auto on discrete GPUs)
  --no-host-emb         Upload token_embd.weight to GPU VRAM
  --kv-quant <f16|q8_0> KV cache storage quantization (default: f16)
  --no-vram-check       Skip preflight discrete-GPU VRAM budget check

Interactive commands:
  /lora                 Show active LoRA adapter
  /lora <path[:scale]>  Hot-swap LoRA adapter without reloading base model
  /lora off             Unload LoRA adapter and revert to base model
  quit / exit           Stop session"""

proc cmdChat*(args: seq[string]) =
  ## Run an interactive terminal chat session with live LoRA hot-swapping.
  var modelPath = getEnv("HIPPO_LEAP_MODEL", "")
  var maxTokens = 256
  var maxContext = 2048
  var mtpDrafts = 0
  let mtpEnv = getEnv("HIPPO_LEAP_MTP", "")
  if mtpEnv.len > 0:
    mtpDrafts = parseInt(mtpEnv)
  var loraSpec = getEnv("HIPPO_LEAP_LORA", "")
  let envCfg = loadConfig()
  var hostEmbMode = envCfg.hostEmbMode
  var kvQuantQ8 = envCfg.kvQuantQ8
  var skipVramCheck = envCfg.skipVramCheck

  var i = 0
  while i < args.len:
    case args[i]
    of "--model", "-m":
      inc i
      if i >= args.len:
        echo "Error: --model requires a path"
        quit(1)
      modelPath = args[i]
    of "--tokens", "-n":
      inc i
      if i >= args.len:
        echo "Error: --tokens requires a number"
        quit(1)
      maxTokens = parseInt(args[i])
    of "--context":
      inc i
      if i >= args.len:
        echo "Error: --context requires a number"
        quit(1)
      maxContext = parseInt(args[i])
    of "--mtp":
      inc i
      if i >= args.len:
        echo "Error: --mtp requires a number"
        quit(1)
      mtpDrafts = parseInt(args[i])
    of "--lora":
      inc i
      if i >= args.len:
        echo "Error: --lora requires a path[:scale]"
        quit(1)
      loraSpec = args[i]
    of "--host-emb":
      hostEmbMode = hemOn
    of "--no-host-emb":
      hostEmbMode = hemOff
    of "--kv-quant":
      inc i
      if i >= args.len:
        echo "Error: --kv-quant requires f16 or q8_0"
        quit(1)
      kvQuantQ8 = parseKvQuantQ8(args[i])
    of "--no-vram-check":
      skipVramCheck = true
    of "--help", "-h":
      echo ChatUsage
      quit(0)
    else:
      echo &"Unknown option: {args[i]}"
      echo ChatUsage
      quit(1)
    inc i

  if modelPath.len == 0:
    echo "Error: no model specified. Use --model or set HIPPO_LEAP_MODEL"
    quit(1)
  if not fileExists(modelPath):
    echo &"Error: model file not found: {modelPath}"
    quit(1)

  echo "Loading model..."
  var ctx = loadInferenceContext(modelPath, maxContext, loadMtp = (mtpDrafts > 0),
                                 hostEmbMode = hostEmbMode, skipVramCheck = skipVramCheck,
                                 kvQuantQ8 = kvQuantQ8)
  defer: unloadInferenceContext(ctx)

  if loraSpec.len > 0:
    let (loraPath, loraScale) = parseLoraSpec(loraSpec)
    if loraPath.len > 0:
      let t0 = epochTime()
      setLora(ctx, loraPath, loraScale)
      let st = activeLoraStatus(ctx)
      echo &"LoRA loaded: {st.name} ({st.pairs} pairs, r={st.maxRank}, scale={st.scale:.2f}) in {epochTime() - t0:.2f}s"

  let modelName = modelPath.extractFilename()
  echo &"Model: {modelName}"
  if mtpDrafts > 0:
    echo &"Context: {maxContext}, Max tokens: {maxTokens}, MTP drafts: {mtpDrafts}"
  else:
    echo &"Context: {maxContext}, Max tokens: {maxTokens}"
  echo "Type '/lora <path>' to hot-swap adapters, '/lora off' to unload, or 'quit' to stop."
  echo ""

  while true:
    stdout.write("> ")
    stdout.flushFile()
    var line: string
    try:
      if not stdin.readLine(line):
        break
    except EOFError:
      break

    line = line.strip()
    if line.len == 0:
      continue
    if line == "quit" or line == "exit":
      break
    if line == "/lora":
      let st = activeLoraStatus(ctx)
      if st.active:
        echo &"Active LoRA: {st.name} ({st.path}, pairs={st.pairs}, r={st.maxRank}, scale={st.scale:.2f})"
      else:
        echo "Active LoRA: none (base model)"
      echo ""
      continue
    if line.startsWith("/lora "):
      let arg = line[6 .. ^1].strip()
      let (loraPath, loraScale) = parseLoraSpec(arg)
      if loraPath.len == 0:
        clearLora(ctx)
        echo "LoRA unloaded (using base model)."
      else:
        try:
          let t0 = epochTime()
          setLora(ctx, loraPath, loraScale)
          let st = activeLoraStatus(ctx)
          echo &"Swapped LoRA -> {st.name} ({st.pairs} pairs, r={st.maxRank}, scale={st.scale:.2f}) in {epochTime() - t0:.2f}s"
        except CatchableError as e:
          echo &"LoRA load failed: {e.msg}"
      echo ""
      continue

    let res = generate(ctx, line, maxTokens, mtpDrafts = mtpDrafts)
    echo res.text
    let tps = if res.elapsedMs > 0:
      float64(res.completionTokens) / (res.elapsedMs / 1000.0)
    else:
      0.0
    echo &"({res.promptTokens} prompt, {res.completionTokens} completion, {tps:.1f} tok/s)"
    echo ""
