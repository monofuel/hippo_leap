## Pure-Nim SafeTensors reader and PEFT LoRA adapter discovery.

import
  std/[algorithm, json, math, os, strformat, strutils, tables]

type
  SafeTensorInfo* = object
    name*: string
    dtype*: string
    shape*: seq[int]
    dataOffset*: int64
    dataLen*: int64

  SafeTensorsFile* = object
    path*: string
    dataBase*: int64
    tensors*: Table[string, SafeTensorInfo]
    metadata*: Table[string, string]
    rawFile*: File
    opened*: bool

  LoraAdapterConfig* = object
    r*: int
    loraAlpha*: float32
    moeR*: int
    moeLoraAlpha*: float32
    useRsLora*: bool
    peftType*: string
    targetModules*: seq[string]

  LoraEntry* = object
    name*: string
    path*: string

const
  SafeTensorsHeaderLenSize = 8
  MaxSafeTensorsHeaderBytes = 100 * 1024 * 1024

proc readLeU64(buf: openArray[byte]): uint64 =
  ## Decode a little-endian uint64 from 8 bytes.
  for i in 0 ..< 8:
    result = result or (uint64(buf[i]) shl (i * 8))

proc f16ToF32(h: uint16): float32 =
  ## Convert an IEEE-754 binary16 value to float32.
  let sign = uint32(h and 0x8000'u16) shl 16
  let exp = int((h shr 10) and 0x1F'u16)
  let frac = uint32(h and 0x03FF'u16)
  var bits: uint32
  if exp == 0:
    if frac == 0:
      bits = sign
    else:
      var f = frac
      var e = -14
      while (f and 0x0400'u32) == 0:
        f = f shl 1
        dec e
      f = f and 0x03FF'u32
      bits = sign or (uint32(e + 127) shl 23) or (f shl 13)
  elif exp == 31:
    bits = sign or 0x7F800000'u32 or (frac shl 13)
  else:
    bits = sign or (uint32(exp + 112) shl 23) or (frac shl 13)
  result = cast[float32](bits)

proc bf16ToF32(b: uint16): float32 =
  ## Convert a bfloat16 value to float32.
  let bits = uint32(b) shl 16
  result = cast[float32](bits)

proc openSafeTensors*(path: string): SafeTensorsFile =
  ## Open a .safetensors file and parse its JSON tensor header.
  if not fileExists(path):
    raise newException(IOError, &"SafeTensors file not found: {path}")

  let f = open(path, fmRead)
  var lenBuf: array[SafeTensorsHeaderLenSize, byte]
  let nRead = f.readBytes(lenBuf, 0, SafeTensorsHeaderLenSize)
  if nRead != SafeTensorsHeaderLenSize:
    f.close()
    raise newException(IOError, &"Truncated SafeTensors header length in: {path}")

  let headerLenU64 = readLeU64(lenBuf)
  if headerLenU64 == 0 or headerLenU64 > uint64(MaxSafeTensorsHeaderBytes):
    f.close()
    raise newException(IOError, &"Invalid SafeTensors header length ({headerLenU64}) in: {path}")

  let headerLen = int(headerLenU64)
  var headerStr = newString(headerLen)
  let hRead = f.readBuffer(addr headerStr[0], headerLen)
  if hRead != headerLen:
    f.close()
    raise newException(IOError, &"Truncated SafeTensors JSON header in: {path}")

  let root = parseJson(headerStr)
  if root.kind != JObject:
    f.close()
    raise newException(IOError, &"SafeTensors header is not a JSON object in: {path}")

  let fileSize = getFileSize(path)
  let dataBase = int64(SafeTensorsHeaderLenSize + headerLen)
  result = SafeTensorsFile(
    path: path,
    dataBase: dataBase,
    tensors: initTable[string, SafeTensorInfo](),
    metadata: initTable[string, string](),
    rawFile: f,
    opened: true,
  )

  for key, val in root.pairs:
    if key == "__metadata__":
      if val.kind == JObject:
        for mk, mv in val.pairs:
          if mv.kind == JString:
            result.metadata[mk] = mv.getStr()
      continue
    if val.kind != JObject:
      continue
    let dtype = val["dtype"].getStr()
    var shape: seq[int]
    for dimNode in val["shape"]:
      shape.add(dimNode.getInt())
    let offsets = val["data_offsets"]
    let startOff = offsets[0].getBiggestInt()
    let endOff = offsets[1].getBiggestInt()
    if startOff < 0 or endOff < startOff or dataBase + endOff > fileSize:
      f.close()
      raise newException(IOError, &"Out-of-bounds tensor offsets for '{key}' in: {path}")
    result.tensors[key] = SafeTensorInfo(
      name: key,
      dtype: dtype,
      shape: shape,
      dataOffset: startOff,
      dataLen: endOff - startOff,
    )

proc close*(sf: var SafeTensorsFile) =
  ## Close an opened SafeTensors file handle.
  if sf.opened:
    sf.rawFile.close()
    sf.opened = false

proc readTensorF32*(sf: SafeTensorsFile, info: SafeTensorInfo): seq[float32] =
  ## Read a SafeTensors tensor (F32, F16, or BF16) as a contiguous float32 sequence.
  var nElems = 1
  for d in info.shape:
    nElems *= d
  result = newSeq[float32](nElems)
  if nElems == 0:
    return

  sf.rawFile.setFilePos(sf.dataBase + info.dataOffset)
  case info.dtype
  of "F32":
    let expectedBytes = nElems * sizeof(float32)
    if info.dataLen != int64(expectedBytes):
      raise newException(IOError, &"Byte size mismatch for F32 tensor '{info.name}'")
    let got = sf.rawFile.readBuffer(addr result[0], expectedBytes)
    if got != expectedBytes:
      raise newException(IOError, &"Short read for F32 tensor '{info.name}'")
  of "F16":
    let expectedBytes = nElems * sizeof(uint16)
    if info.dataLen != int64(expectedBytes):
      raise newException(IOError, &"Byte size mismatch for F16 tensor '{info.name}'")
    var raw = newSeq[uint16](nElems)
    let got = sf.rawFile.readBuffer(addr raw[0], expectedBytes)
    if got != expectedBytes:
      raise newException(IOError, &"Short read for F16 tensor '{info.name}'")
    for i in 0 ..< nElems:
      result[i] = f16ToF32(raw[i])
  of "BF16":
    let expectedBytes = nElems * sizeof(uint16)
    if info.dataLen != int64(expectedBytes):
      raise newException(IOError, &"Byte size mismatch for BF16 tensor '{info.name}'")
    var raw = newSeq[uint16](nElems)
    let got = sf.rawFile.readBuffer(addr raw[0], expectedBytes)
    if got != expectedBytes:
      raise newException(IOError, &"Short read for BF16 tensor '{info.name}'")
    for i in 0 ..< nElems:
      result[i] = bf16ToF32(raw[i])
  else:
    raise newException(IOError, &"Unsupported SafeTensors dtype '{info.dtype}' for tensor '{info.name}'")

proc resolveLoraFiles*(path: string): seq[tuple[weightsPath, configPath: string]] =
  ## Resolve a LoRA directory or .safetensors path to all adapter weight/config files (supporting sibling adapter_model + moe_lora_adapter).
  if dirExists(path):
    let w = path / "adapter_model.safetensors"
    let mw = path / "moe_lora_adapter.safetensors"
    let cfg = path / "adapter_config.json"
    let moeCfg = path / "moe_lora_config.json"
    if fileExists(w):
      result.add((w, if fileExists(cfg): cfg elif fileExists(moeCfg): moeCfg else: ""))
    if fileExists(mw):
      result.add((mw, if fileExists(moeCfg): moeCfg elif fileExists(cfg): cfg else: ""))
    if result.len == 0:
      raise newException(IOError, &"No adapter_model.safetensors or moe_lora_adapter.safetensors found in directory: {path}")
    return
  if fileExists(path):
    let parent = path.parentDir()
    let cfg = parent / "adapter_config.json"
    let moeCfg = parent / "moe_lora_config.json"
    if extractFilename(path) == "moe_lora_adapter.safetensors" and fileExists(moeCfg):
      return @[(path, moeCfg)]
    return @[(path, if fileExists(cfg): cfg elif fileExists(moeCfg): moeCfg else: "")]
  raise newException(IOError, &"LoRA path not found: {path}")

proc resolveLoraPaths*(path: string): tuple[weightsPath, configPath: string] =
  ## Resolve a LoRA directory or .safetensors path to its primary weights and optional config file.
  let files = resolveLoraFiles(path)
  result = files[0]

proc loadLoraConfig*(configPath: string): LoraAdapterConfig =
  ## Parse a PEFT adapter_config.json or moe_lora_config.json file into LoraAdapterConfig.
  result = LoraAdapterConfig(r: 0, loraAlpha: 0.0'f32, moeR: 0, moeLoraAlpha: 0.0'f32,
                             useRsLora: false, peftType: "LORA")
  if configPath.len == 0 or not fileExists(configPath):
    return
  let j = parseJson(readFile(configPath))
  if j.hasKey("r") and j["r"].kind in {JInt, JFloat}:
    result.r = j["r"].getInt()
  elif j.hasKey("rank") and j["rank"].kind in {JInt, JFloat}:
    result.r = j["rank"].getInt()
  if j.hasKey("lora_alpha") and j["lora_alpha"].kind in {JInt, JFloat}:
    result.loraAlpha = float32(j["lora_alpha"].getFloat())
  elif j.hasKey("alpha") and j["alpha"].kind in {JInt, JFloat}:
    result.loraAlpha = float32(j["alpha"].getFloat())
  if j.hasKey("moe_r") and j["moe_r"].kind in {JInt, JFloat}:
    result.moeR = j["moe_r"].getInt()
  elif j.hasKey("moe_rank") and j["moe_rank"].kind in {JInt, JFloat}:
    result.moeR = j["moe_rank"].getInt()
  elif j.hasKey("moe_lora_rank") and j["moe_lora_rank"].kind in {JInt, JFloat}:
    result.moeR = j["moe_lora_rank"].getInt()
  if j.hasKey("moe_lora_alpha") and j["moe_lora_alpha"].kind in {JInt, JFloat}:
    result.moeLoraAlpha = float32(j["moe_lora_alpha"].getFloat())
  elif j.hasKey("moe_alpha") and j["moe_alpha"].kind in {JInt, JFloat}:
    result.moeLoraAlpha = float32(j["moe_alpha"].getFloat())
  if j.hasKey("use_rslora") and j["use_rslora"].kind == JBool:
    result.useRsLora = j["use_rslora"].getBool()
  if j.hasKey("peft_type") and j["peft_type"].kind == JString:
    result.peftType = j["peft_type"].getStr()
  if j.hasKey("target_modules") and j["target_modules"].kind == JArray:
    for m in j["target_modules"]:
      if m.kind == JString:
        result.targetModules.add(m.getStr())

proc loraEffectiveScale*(cfg: LoraAdapterConfig, rank: int, userScale: float32 = 1.0'f32): float32 =
  ## Compute the effective LoRA scaling factor (alpha/r or alpha/sqrt(r)) times userScale.
  let r = if rank > 0: rank elif cfg.r > 0: cfg.r else: 1
  let alpha = if cfg.loraAlpha > 0.0'f32: cfg.loraAlpha else: float32(r)
  let baseScale = if cfg.useRsLora:
    alpha / sqrt(float32(r))
  else:
    alpha / float32(r)
  result = baseScale * userScale

proc loraMoeEffectiveScale*(cfg: LoraAdapterConfig, rank: int, userScale: float32 = 1.0'f32): float32 =
  ## Compute the effective routed-MoE LoRA scaling factor, honoring optional moe_lora_alpha / moe_r overrides.
  let r = if rank > 0: rank elif cfg.moeR > 0: cfg.moeR elif cfg.r > 0: cfg.r else: 1
  let alpha = if cfg.moeLoraAlpha > 0.0'f32: cfg.moeLoraAlpha
              elif cfg.loraAlpha > 0.0'f32: cfg.loraAlpha
              else: float32(r)
  let baseScale = if cfg.useRsLora:
    alpha / sqrt(float32(r))
  else:
    alpha / float32(r)
  result = baseScale * userScale

proc parseLoraSpec*(spec: string): tuple[path: string, scale: float32] =
  ## Parse a LoRA spec of the form "path", "path:scale", or '+'-delimited multi-LoRA soup.
  let trimmed = spec.strip()
  if trimmed.len == 0 or trimmed.toLowerAscii() in ["none", "off", "base"]:
    return ("", 1.0'f32)
  if '+' in trimmed and not (fileExists(trimmed) or dirExists(trimmed)):
    return (trimmed, 1.0'f32)
  let colonIdx = trimmed.rfind(':')
  if colonIdx > 0 and colonIdx < trimmed.len - 1:
    let tail = trimmed[colonIdx + 1 .. ^1]
    try:
      let sc = float32(parseFloat(tail))
      let basePath = trimmed[0 ..< colonIdx]
      if fileExists(basePath) or dirExists(basePath) or not (fileExists(trimmed) or dirExists(trimmed)):
        return (basePath, sc)
    except ValueError:
      discard
  result = (trimmed, 1.0'f32)

proc parseLoraSpecs*(spec: string): seq[tuple[path: string, scale: float32]] =
  ## Parse a single or '+'-delimited multi-LoRA soup spec ("p1:s1+p2:s2") into (path, scale) pairs.
  let trimmed = spec.strip()
  if trimmed.len == 0 or trimmed.toLowerAscii() in ["none", "off", "base"]:
    return @[]
  if fileExists(trimmed) or dirExists(trimmed):
    return @[(trimmed, 1.0'f32)]
  for part in trimmed.split('+'):
    let parsed = parseLoraSpec(part)
    if parsed.path.len > 0:
      result.add(parsed)

proc discoverLoraAdapters*(rootDir: string, maxDepth = 3): seq[LoraEntry] =
  ## Discover PEFT LoRA adapter directories under rootDir up to maxDepth levels deep.
  if not dirExists(rootDir):
    return @[]
  let normRoot = normalizedPath(rootDir)

  proc walkDirRec(dir: string, depth: int, acc: var seq[LoraEntry]) =
    if fileExists(dir / "adapter_model.safetensors") or fileExists(dir / "moe_lora_adapter.safetensors"):
      var rel = relativePath(dir, normRoot)
      if rel == "." or rel.len == 0:
        rel = extractFilename(normRoot)
      acc.add(LoraEntry(name: rel, path: dir))
    if depth >= maxDepth:
      return
    for kind, p in walkDir(dir):
      if kind in {pcDir, pcLinkToDir}:
        let baseName = extractFilename(p)
        if baseName.startsWith("."):
          continue
        walkDirRec(p, depth + 1, acc)

  walkDirRec(normRoot, 0, result)
  result.sort(proc(a, b: LoraEntry): int = cmp(a.name, b.name))
