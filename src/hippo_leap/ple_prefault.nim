## Linux mount inspection and non-blocking PLE table prefault policy and background warmer.

import
  std/[atomics, os, strformat, strutils, times]

const
  PleZeroCopyPageBytes* = 4096
  PlePrefaultMinHeadroomBytes* = 12'i64 * 1024'i64 * 1024'i64 * 1024'i64
  PlePrefaultMinRuntimeAvailBytes* = 8'i64 * 1024'i64 * 1024'i64 * 1024'i64
  PlePrefaultWindowBytes* = 64 * 1024 * 1024
  PlePrefaultReadChunkBytes* = 4 * 1024 * 1024
  PlePrefaultFscChunkBytes* = 1 * 1024 * 1024
  PlePrefaultFscMaxMBs* = 64.0
  PlePrefaultMaxPacingSleepMs* = 2000
  PlePrefaultLoadHigh* = 24.0
  PlePrefaultLoadResume* = 16.0
  PlePrefaultLoadAbort* = 64.0
  PlePrefaultLoadAbortSec* = 15.0
  PlePrefaultLoadBackoffPollMs* = 250
  PlePrefaultMinThroughputMBs* = 15.0
  PlePrefaultMinThroughputWindowBytes* = 16'i64 * 1024'i64 * 1024'i64
  PlePrefaultSlowWindowLimit* = 2

type
  MountInfo* = object
    found*: bool
    isNfs*: bool
    hasFsc*: bool
    fsType*: string
    mountPoint*: string

  PlePrefaultMode* = enum
    ppmDisabled
    ppmAuto
    ppmBackgroundForce
    ppmSync

  LoadGuardAction* = enum
    lgaProceed
    lgaBackoff
    lgaAbort

  PlePrefaultDecision* = object
    shouldRun*: bool
    syncMode*: bool
    reason*: string

  PlePrefaultResult* = object
    resident*: bool
    prefaultedBytes*: int64
    elapsedMs*: float64
    aborted*: bool
    reason*: string

  PleBgPrefaultConfig = object
    mmapBase: pointer
    path: string
    pleStart: int
    pleEnd: int
    hasFsc: bool
    maxRateMBs: float64
    minAvailRam: int64
    minThroughputMBs: float64
    loadHigh: float64
    loadResume: float64
    loadAbort: float64
    loadAbortSec: float64

var
  plePrefaultStopFlag: Atomic[bool]
  plePrefaultBgActive: Atomic[bool]
  plePrefaultBgThread: Thread[void]
  plePrefaultBgCfg: PleBgPrefaultConfig

proc requestPlePrefaultStop*() {.gcsafe.} =
  ## Signal any in-progress background PLE prefault thread to stop immediately.
  plePrefaultStopFlag.store(true, moRelease)

proc resetPlePrefaultStop*() {.gcsafe.} =
  ## Clear the PLE prefault stop flag before starting a new server lifecycle or test.
  plePrefaultStopFlag.store(false, moRelease)

proc isPlePrefaultStopRequested*(): bool {.gcsafe.} =
  ## Return true when background PLE prefaulting has been asked to stop.
  plePrefaultStopFlag.load(moAcquire)

proc isPlePrefaultRunning*(): bool {.gcsafe.} =
  ## Return true while a background PLE prefault thread is actively running.
  plePrefaultBgActive.load(moAcquire)

proc parsePlePrefaultMode*(envVal: string): PlePrefaultMode =
  ## Parse HIPPO_LEAP_PREFAULT_PLE into a prefault execution mode.
  let norm = envVal.strip().toLowerAscii()
  if norm in ["0", "false", "off", "no"]:
    return ppmDisabled
  if norm in ["sync", "blocking"]:
    return ppmSync
  if norm in ["bg", "background", "force", "force_bg"]:
    return ppmBackgroundForce
  ppmAuto

proc unescapeMountInfoPath*(s: string): string =
  ## Decode octal escape sequences (such as \040 for space) used in /proc/self/mountinfo paths.
  result = newStringOfCap(s.len)
  var i = 0
  while i < s.len:
    if s[i] == '\\' and i + 3 < s.len and
       s[i + 1] in {'0'..'7'} and s[i + 2] in {'0'..'7'} and s[i + 3] in {'0'..'7'}:
      let code = (ord(s[i + 1]) - ord('0')) * 64 +
                 (ord(s[i + 2]) - ord('0')) * 8 +
                 (ord(s[i + 3]) - ord('0'))
      result.add(chr(code))
      i += 4
    else:
      result.add(s[i])
      inc i

proc pathMatchesMountPoint(resolvedPath, mountPoint: string): bool =
  ## Return true when resolvedPath resides under mountPoint.
  if mountPoint.len == 0:
    return false
  if mountPoint == "/":
    return resolvedPath.startsWith("/")
  resolvedPath == mountPoint or resolvedPath.startsWith(mountPoint & "/")

proc parseMountInfoForPath*(resolvedPath, mountInfoText: string): MountInfo =
  ## Match resolvedPath against Linux /proc/self/mountinfo lines using the longest mount prefix.
  if resolvedPath.len == 0 or mountInfoText.len == 0:
    return MountInfo()
  var bestLen = -1
  var bestIsAutofs = true
  for rawLine in mountInfoText.splitLines():
    let line = rawLine.strip()
    if line.len == 0:
      continue
    let sepIdx = line.find(" - ")
    if sepIdx < 0:
      continue
    let leftFields = line[0 ..< sepIdx].split(' ')
    let rightFields = line[sepIdx + 3 .. ^1].split(' ')
    if leftFields.len < 6 or rightFields.len < 3:
      continue
    let mp = unescapeMountInfoPath(leftFields[4])
    if not pathMatchesMountPoint(resolvedPath, mp):
      continue
    let fsType = rightFields[0]
    let isAutofs = (fsType == "autofs")
    let better =
      if mp.len > bestLen: true
      elif mp.len == bestLen:
        if bestIsAutofs and not isAutofs: true
        elif not bestIsAutofs and isAutofs: false
        else: true
      else: false
    if better:
      let mountOpts = leftFields[5].split(',')
      let superOpts = rightFields[2].split(',')
      let isNfs = (fsType == "nfs" or fsType == "nfs4")
      let hasFsc = isNfs and ("fsc" in superOpts or "fsc" in mountOpts)
      bestLen = mp.len
      bestIsAutofs = isAutofs
      result = MountInfo(
        found: true,
        isNfs: isNfs,
        hasFsc: hasFsc,
        fsType: fsType,
        mountPoint: mp,
      )

proc inspectPathMount*(path: string): MountInfo =
  ## Resolve symlinks for path and inspect its backing filesystem entry in /proc/self/mountinfo.
  if path.len == 0:
    return MountInfo()
  when defined(linux):
    if not fileExists("/proc/self/mountinfo"):
      return MountInfo()
    var resolved = path
    try:
      if fileExists(path) or dirExists(path):
        resolved = expandFilename(path)
      else:
        resolved = absolutePath(path)
    except OSError:
      resolved = absolutePath(path)
    try:
      return parseMountInfoForPath(resolved, readFile("/proc/self/mountinfo"))
    except IOError, OSError:
      return MountInfo()
  else:
    MountInfo()

proc parseLoadAvg1*(text: string): float64 =
  ## Parse the 1-minute load average from Linux /proc/loadavg text, or return -1.0 if invalid.
  let trimmed = text.strip()
  if trimmed.len == 0:
    return -1.0
  let parts = trimmed.splitWhitespace()
  if parts.len == 0:
    return -1.0
  try:
    result = parseFloat(parts[0])
    if result < 0.0:
      return -1.0
  except ValueError:
    return -1.0

proc evaluateLoadGuard*(load1: float64, backingOff: bool, highSinceSec, nowSec: float64,
                        loadHigh = PlePrefaultLoadHigh,
                        loadResume = PlePrefaultLoadResume,
                        loadAbort = PlePrefaultLoadAbort,
                        abortSec = PlePrefaultLoadAbortSec): tuple[
    action: LoadGuardAction, nextBackingOff: bool, nextHighSinceSec: float64] =
  ## Hysteresis load-average guard that backs off above loadHigh, resumes below loadResume, and aborts if >= loadAbort persists.
  if load1 < 0.0 or loadHigh <= 0.0:
    return (lgaProceed, false, -1.0)
  if loadAbort > 0.0 and load1 >= loadAbort:
    let since = if highSinceSec >= 0.0: highSinceSec else: nowSec
    if abortSec >= 0.0 and (nowSec - since) >= abortSec:
      return (lgaAbort, true, since)
    return (lgaBackoff, true, since)
  if load1 >= loadHigh:
    return (lgaBackoff, true, -1.0)
  if backingOff and load1 >= loadResume:
    return (lgaBackoff, true, -1.0)
  (lgaProceed, false, -1.0)

proc computePacingSleepMs*(bytesRead: int64, chunkElapsedSec, maxRateMBs: float64): int =
  ## Compute inter-chunk sleep milliseconds required to keep sequential reads at or below maxRateMBs.
  if maxRateMBs <= 0.0 or bytesRead <= 0'i64:
    return 0
  let targetSec = (float64(bytesRead) / (1024.0 * 1024.0)) / maxRateMBs
  let remSec = targetSec - max(0.0, chunkElapsedSec)
  if remSec <= 0.0:
    return 0
  min(PlePrefaultMaxPacingSleepMs, int(remSec * 1000.0 + 0.5))

proc effectivePrefaultRateMBs*(hasFsc: bool, maxRateOverride = -1.0): float64 =
  ## Return the effective bandwidth cap in MB/s for PLE prefaulting (0.0 means uncapped).
  if maxRateOverride >= 0.0:
    return maxRateOverride
  if hasFsc:
    return PlePrefaultFscMaxMBs
  0.0

proc effectivePrefaultChunkBytes*(hasFsc: bool): int =
  ## Return the per-pread chunk size in bytes (smaller on nfs+fsc to avoid netfs copy-to-cache bursts).
  if hasFsc:
    return PlePrefaultFscChunkBytes
  PlePrefaultReadChunkBytes

proc evaluatePlePrefaultPolicy*(pleSpan, availRam: int64, mount: MountInfo, envOpt: string,
                                minHeadroom = PlePrefaultMinHeadroomBytes): PlePrefaultDecision =
  ## Decide whether and how to prefault a host-mmap'd PLE table without blocking or thrashing RAM/fscache.
  if pleSpan <= 0'i64:
    return PlePrefaultDecision(shouldRun: false, syncMode: false, reason: "empty PLE range")
  let mode = parsePlePrefaultMode(envOpt)
  case mode
  of ppmDisabled:
    return PlePrefaultDecision(
      shouldRun: false,
      syncMode: false,
      reason: "disabled by HIPPO_LEAP_PREFAULT_PLE",
    )
  of ppmAuto:
    if availRam > 0'i64 and availRam < pleSpan + minHeadroom:
      let availMiB = availRam div (1024'i64 * 1024'i64)
      let needMiB = (pleSpan + minHeadroom) div (1024'i64 * 1024'i64)
      return PlePrefaultDecision(
        shouldRun: false,
        syncMode: false,
        reason: &"insufficient MemAvailable ({availMiB} MiB < {needMiB} MiB needed)",
      )
    let mountTag =
      if mount.hasFsc: &"nfs+fsc:{mount.mountPoint}"
      elif mount.found: &"{mount.fsType}:{mount.mountPoint}"
      else: "unknown"
    let paceTag =
      if mount.hasFsc: &", paced <={int(PlePrefaultFscMaxMBs)} MB/s, no FADV_SEQUENTIAL"
      else: ""
    return PlePrefaultDecision(
      shouldRun: true,
      syncMode: false,
      reason: &"non-blocking background prefault ({mountTag}{paceTag}, load guard >={int(PlePrefaultLoadHigh)}/<{int(PlePrefaultLoadResume)} abort>={int(PlePrefaultLoadAbort)}, stall guard <{int(PlePrefaultMinThroughputMBs)} MB/s)",
    )
  of ppmBackgroundForce:
    if availRam > 0'i64 and availRam < pleSpan + minHeadroom:
      let availMiB = availRam div (1024'i64 * 1024'i64)
      let needMiB = (pleSpan + minHeadroom) div (1024'i64 * 1024'i64)
      return PlePrefaultDecision(
        shouldRun: false,
        syncMode: false,
        reason: &"insufficient MemAvailable ({availMiB} MiB < {needMiB} MiB needed)",
      )
    return PlePrefaultDecision(
      shouldRun: true,
      syncMode: false,
      reason: "forced non-blocking background prefault",
    )
  of ppmSync:
    if availRam > 0'i64 and availRam < pleSpan + minHeadroom:
      let availMiB = availRam div (1024'i64 * 1024'i64)
      let needMiB = (pleSpan + minHeadroom) div (1024'i64 * 1024'i64)
      return PlePrefaultDecision(
        shouldRun: false,
        syncMode: true,
        reason: &"insufficient MemAvailable ({availMiB} MiB < {needMiB} MiB needed)",
      )
    return PlePrefaultDecision(
      shouldRun: true,
      syncMode: true,
      reason: "explicit synchronous startup prefault",
    )

when defined(linux):
  const
    LinuxMadvRandom = 1'i32
    LinuxMadvSequential = 2'i32
    LinuxFadvRandom = 1'i32
    LinuxFadvSequential = 2'i32

  proc cPlePosixMadvise(p: pointer, length: csize_t, advice: cint): cint {.
    importc: "posix_madvise", header: "<sys/mman.h>".}
  proc cPlePosixFadvise(fd: cint, offset: int64, length: int64, advice: cint): cint {.
    importc: "posix_fadvise", header: "<fcntl.h>".}
  proc cPleMincore(p: pointer, length: csize_t, vec: ptr uint8): cint {.
    importc: "mincore", header: "<sys/mman.h>".}
  proc cPlePread(fd: cint, buf: pointer, count: csize_t, offset: int64): int {.
    importc: "pread", header: "<unistd.h>".}
  proc cPleOpenRdOnly(path: cstring, flags: cint): cint {.
    importc: "open", header: "<fcntl.h>".}
  proc cPleCloseFd(fd: cint): cint {.
    importc: "close", header: "<unistd.h>".}

  proc linuxAvailRamBytes*(): int64 =
    ## Return host MemAvailable in bytes from /proc/meminfo, or 0 if unavailable.
    if not fileExists("/proc/meminfo"):
      return 0'i64
    try:
      for line in readFile("/proc/meminfo").splitLines():
        if line.startsWith("MemAvailable:"):
          let parts = line.splitWhitespace()
          if parts.len >= 2:
            return parseBiggestInt(parts[1]) * 1024'i64
    except IOError, OSError, ValueError:
      return 0'i64
    0'i64

  proc linuxLoadAvg1*(): float64 =
    ## Return Linux 1-minute load average from /proc/loadavg, or -1.0 if unavailable.
    if not fileExists("/proc/loadavg"):
      return -1.0
    try:
      return parseLoadAvg1(readFile("/proc/loadavg"))
    except IOError, OSError:
      return -1.0

  proc sleepInterruptibleMs(totalMs: int): bool =
    ## Sleep up to totalMs in short slices, returning false immediately if stop was requested.
    var rem = totalMs
    while rem > 0:
      if isPlePrefaultStopRequested():
        return false
      let step = min(rem, 50)
      sleep(step)
      rem -= step
    not isPlePrefaultStopRequested()

  proc waitForLoadGuard(loadBackingOff: var bool, loadHighSince: var float64,
                        loadHigh, loadResume, loadAbort, loadAbortSec: float64): string =
    ## Wait while host load1 exceeds hysteresis bounds, returning an abort reason or "" to proceed.
    while true:
      if isPlePrefaultStopRequested():
        return "stopped on shutdown/drain"
      let curLoad1 = linuxLoadAvg1()
      let lg = evaluateLoadGuard(
        curLoad1, loadBackingOff, loadHighSince, epochTime(),
        loadHigh = loadHigh, loadResume = loadResume,
        loadAbort = loadAbort, abortSec = loadAbortSec,
      )
      loadBackingOff = lg.nextBackingOff
      loadHighSince = lg.nextHighSinceSec
      case lg.action
      of lgaProceed:
        return ""
      of lgaAbort:
        return &"host loadavg sustained >={loadAbort:.0f} (load1={curLoad1:.1f})"
      of lgaBackoff:
        if not sleepInterruptibleMs(PlePrefaultLoadBackoffPollMs):
          return "stopped on shutdown/drain"

  proc prefaultPleRangeStream*(mmapBase: pointer, path: string, pleStart, pleEnd: int,
                               fdIn: cint = -1'i32,
                               hasFsc: bool = false,
                               maxRateMBs: float64 = -1.0,
                               minAvailRam: int64 = PlePrefaultMinRuntimeAvailBytes,
                               minThroughputMBs: float64 = PlePrefaultMinThroughputMBs,
                               loadHigh: float64 = PlePrefaultLoadHigh,
                               loadResume: float64 = PlePrefaultLoadResume,
                               loadAbort: float64 = PlePrefaultLoadAbort,
                               loadAbortSec: float64 = PlePrefaultLoadAbortSec): PlePrefaultResult =
    ## Warm cold pages of a host-mmap'd PLE range with stop, RAM-headroom, nfs+fsc pacing, loadavg, and stall guards.
    let pleSpan = pleEnd - pleStart
    if mmapBase == nil or pleSpan <= 0:
      return PlePrefaultResult(resident: false, aborted: true, reason: "invalid PLE mmap range")

    let baseBytes = cast[ptr UncheckedArray[byte]](mmapBase)
    let t0 = epochTime()
    let chunkBytes = effectivePrefaultChunkBytes(hasFsc)
    let rateCapMBs = effectivePrefaultRateMBs(hasFsc, maxRateMBs)
    const WindowPages = PlePrefaultWindowBytes div PleZeroCopyPageBytes
    var mcVec = newSeq[uint8](WindowPages)
    var readBuf = newSeq[byte](chunkBytes)
    var fd = fdIn
    var ownedFd = false
    if fd < 0 and path.len > 0:
      fd = cPleOpenRdOnly(path.cstring, 0'i32)
      ownedFd = fd >= 0
    defer:
      discard cPlePosixMadvise(cast[pointer](addr baseBytes[pleStart]), csize_t(pleSpan), LinuxMadvRandom)
      if fd >= 0:
        discard cPlePosixFadvise(fd, int64(pleStart), int64(pleSpan), LinuxFadvRandom)
      if ownedFd and fd >= 0:
        discard cPleCloseFd(fd)

    if hasFsc:
      # Never enable FADV_SEQUENTIAL/MADV_SEQUENTIAL on nfs+fsc: kernel readahead amplifies netfs 2C workqueue bursts.
      discard cPlePosixMadvise(cast[pointer](addr baseBytes[pleStart]), csize_t(pleSpan), LinuxMadvRandom)
      if fd >= 0:
        discard cPlePosixFadvise(fd, int64(pleStart), int64(pleSpan), LinuxFadvRandom)
    else:
      discard cPlePosixMadvise(cast[pointer](addr baseBytes[pleStart]), csize_t(pleSpan), LinuxMadvSequential)
      if fd >= 0:
        discard cPlePosixFadvise(fd, int64(pleStart), int64(pleSpan), LinuxFadvSequential)

    var prefaulted = 0'i64
    var consecutiveSlow = 0
    var loadBackingOff = false
    var loadHighSince = -1.0

    var wOff = pleStart
    while wOff < pleEnd:
      let wAbort = waitForLoadGuard(loadBackingOff, loadHighSince, loadHigh, loadResume, loadAbort, loadAbortSec)
      if wAbort.len > 0:
        return PlePrefaultResult(
          resident: false,
          prefaultedBytes: prefaulted,
          elapsedMs: (epochTime() - t0) * 1000.0,
          aborted: true,
          reason: wAbort,
        )
      if minAvailRam > 0'i64:
        let curAvail = linuxAvailRamBytes()
        if curAvail > 0'i64 and curAvail < minAvailRam:
          let availMiB = curAvail div (1024'i64 * 1024'i64)
          let minMiB = minAvailRam div (1024'i64 * 1024'i64)
          return PlePrefaultResult(
            resident: false,
            prefaultedBytes: prefaulted,
            elapsedMs: (epochTime() - t0) * 1000.0,
            aborted: true,
            reason: &"MemAvailable dropped to {availMiB} MiB (< {minMiB} MiB)",
          )

      let wLen = min(PlePrefaultWindowBytes, pleEnd - wOff)
      let nPages = (wLen + PleZeroCopyPageBytes - 1) div PleZeroCopyPageBytes
      var allRes = false
      if cPleMincore(cast[pointer](addr baseBytes[wOff]), csize_t(wLen), addr mcVec[0]) == 0'i32:
        allRes = true
        for p in 0 ..< nPages:
          if (mcVec[p] and 1'u8) == 0'u8:
            allRes = false
            break

      if not allRes:
        var wPrefaulted = 0'i64
        var wReadSec = 0.0
        if fd >= 0:
          var rOff = wOff
          while rOff < wOff + wLen:
            let cAbort = waitForLoadGuard(loadBackingOff, loadHighSince, loadHigh, loadResume, loadAbort, loadAbortSec)
            if cAbort.len > 0:
              return PlePrefaultResult(
                resident: false,
                prefaultedBytes: prefaulted,
                elapsedMs: (epochTime() - t0) * 1000.0,
                aborted: true,
                reason: cAbort,
              )
            let toRead = min(chunkBytes, wOff + wLen - rOff)
            let tc0 = epochTime()
            let got = cPlePread(fd, addr readBuf[0], csize_t(toRead), int64(rOff))
            let chunkSec = epochTime() - tc0
            if got <= 0:
              break
            rOff += got
            wPrefaulted += int64(got)
            prefaulted += int64(got)
            wReadSec += chunkSec
            let paceMs = computePacingSleepMs(int64(got), chunkSec, rateCapMBs)
            if paceMs > 0 and not sleepInterruptibleMs(paceMs):
              return PlePrefaultResult(
                resident: false,
                prefaultedBytes: prefaulted,
                elapsedMs: (epochTime() - t0) * 1000.0,
                aborted: true,
                reason: "stopped on shutdown/drain",
              )
        else:
          var pOff = wOff
          while pOff < wOff + wLen:
            let cAbort = waitForLoadGuard(loadBackingOff, loadHighSince, loadHigh, loadResume, loadAbort, loadAbortSec)
            if cAbort.len > 0:
              return PlePrefaultResult(
                resident: false,
                prefaultedBytes: prefaulted,
                elapsedMs: (epochTime() - t0) * 1000.0,
                aborted: true,
                reason: cAbort,
              )
            let sliceStart = pOff
            let sliceEnd = min(sliceStart + chunkBytes, wOff + wLen)
            let tc0 = epochTime()
            while pOff < sliceEnd:
              let pByte = cast[ptr byte](addr baseBytes[pOff])
              var v: byte
              {.emit: [v, " = *(volatile unsigned char*)", pByte, ";"].}
              readBuf[0] = readBuf[0] xor v
              pOff += PleZeroCopyPageBytes
            let chunkSec = epochTime() - tc0
            let sliceBytes = int64(sliceEnd - sliceStart)
            wPrefaulted += sliceBytes
            prefaulted += sliceBytes
            wReadSec += chunkSec
            let paceMs = computePacingSleepMs(sliceBytes, chunkSec, rateCapMBs)
            if paceMs > 0 and not sleepInterruptibleMs(paceMs):
              return PlePrefaultResult(
                resident: false,
                prefaultedBytes: prefaulted,
                elapsedMs: (epochTime() - t0) * 1000.0,
                aborted: true,
                reason: "stopped on shutdown/drain",
              )

        if minThroughputMBs > 0.0 and wPrefaulted >= PlePrefaultMinThroughputWindowBytes and wReadSec > 0.0:
          let mbPerSec = (float64(wPrefaulted) / (1024.0 * 1024.0)) / wReadSec
          if mbPerSec < minThroughputMBs:
            inc consecutiveSlow
            if consecutiveSlow >= PlePrefaultSlowWindowLimit:
              return PlePrefaultResult(
                resident: false,
                prefaultedBytes: prefaulted,
                elapsedMs: (epochTime() - t0) * 1000.0,
                aborted: true,
                reason: &"storage/reclaim stall ({mbPerSec:.1f} MB/s < {minThroughputMBs:.1f} MB/s)",
              )
          else:
            consecutiveSlow = 0
      wOff += wLen

    PlePrefaultResult(
      resident: true,
      prefaultedBytes: prefaulted,
      elapsedMs: (epochTime() - t0) * 1000.0,
      aborted: false,
      reason: "completed",
    )

  proc pleBgPrefaultWorker() {.thread.} =
    ## Background thread entry point that warms the PLE mmap range after the server is already ready.
    {.cast(gcsafe).}:
      defer:
        plePrefaultBgActive.store(false, moRelease)
      let res = prefaultPleRangeStream(
        plePrefaultBgCfg.mmapBase,
        plePrefaultBgCfg.path,
        plePrefaultBgCfg.pleStart,
        plePrefaultBgCfg.pleEnd,
        hasFsc = plePrefaultBgCfg.hasFsc,
        maxRateMBs = plePrefaultBgCfg.maxRateMBs,
        minAvailRam = plePrefaultBgCfg.minAvailRam,
        minThroughputMBs = plePrefaultBgCfg.minThroughputMBs,
        loadHigh = plePrefaultBgCfg.loadHigh,
        loadResume = plePrefaultBgCfg.loadResume,
        loadAbort = plePrefaultBgCfg.loadAbort,
        loadAbortSec = plePrefaultBgCfg.loadAbortSec,
      )
      let pfMiB = int((res.prefaultedBytes + 512'i64 * 1024'i64) div (1024'i64 * 1024'i64))
      if res.aborted:
        echo &"[hippo_leap] PLE background prefault stopped early after {pfMiB} MiB in {res.elapsedMs / 1000.0:.2f}s ({res.reason})"
      elif res.prefaultedBytes > 0'i64:
        echo &"[hippo_leap] PLE background prefault complete: {pfMiB} MiB in {res.elapsedMs / 1000.0:.2f}s"
      else:
        echo &"[hippo_leap] PLE background prefault complete: already cached ({res.elapsedMs / 1000.0:.2f}s)"
      stdout.flushFile()

  proc startPleBackgroundPrefault*(mmapBase: pointer, path: string, pleStart, pleEnd: int,
                                   hasFsc: bool = false,
                                   maxRateMBs: float64 = -1.0,
                                   minAvailRam: int64 = PlePrefaultMinRuntimeAvailBytes,
                                   minThroughputMBs: float64 = PlePrefaultMinThroughputMBs,
                                   loadHigh: float64 = PlePrefaultLoadHigh,
                                   loadResume: float64 = PlePrefaultLoadResume,
                                   loadAbort: float64 = PlePrefaultLoadAbort,
                                   loadAbortSec: float64 = PlePrefaultLoadAbortSec): bool =
    ## Spawn a non-blocking background thread to warm the PLE mmap range if one is not already active.
    if mmapBase == nil or pleEnd <= pleStart:
      return false
    if plePrefaultBgActive.exchange(true, moAcquireRelease):
      return false
    plePrefaultBgCfg = PleBgPrefaultConfig(
      mmapBase: mmapBase,
      path: path,
      pleStart: pleStart,
      pleEnd: pleEnd,
      hasFsc: hasFsc,
      maxRateMBs: maxRateMBs,
      minAvailRam: minAvailRam,
      minThroughputMBs: minThroughputMBs,
      loadHigh: loadHigh,
      loadResume: loadResume,
      loadAbort: loadAbort,
      loadAbortSec: loadAbortSec,
    )
    createThread(plePrefaultBgThread, pleBgPrefaultWorker)
    true

else:
  proc linuxAvailRamBytes*(): int64 =
    ## Non-Linux stub returning 0.
    0'i64

  proc linuxLoadAvg1*(): float64 =
    ## Non-Linux stub returning -1.0.
    -1.0

  proc startPleBackgroundPrefault*(mmapBase: pointer, path: string, pleStart, pleEnd: int,
                                   hasFsc: bool = false,
                                   maxRateMBs: float64 = -1.0,
                                   minAvailRam: int64 = PlePrefaultMinRuntimeAvailBytes,
                                   minThroughputMBs: float64 = PlePrefaultMinThroughputMBs,
                                   loadHigh: float64 = PlePrefaultLoadHigh,
                                   loadResume: float64 = PlePrefaultLoadResume,
                                   loadAbort: float64 = PlePrefaultLoadAbort,
                                   loadAbortSec: float64 = PlePrefaultLoadAbortSec): bool =
    ## Non-Linux stub returning false.
    discard mmapBase
    discard path
    discard pleStart
    discard pleEnd
    discard hasFsc
    discard maxRateMBs
    discard minAvailRam
    discard minThroughputMBs
    discard loadHigh
    discard loadResume
    discard loadAbort
    discard loadAbortSec
    false
