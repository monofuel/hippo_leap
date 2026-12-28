## Unit tests for Linux mountinfo parsing, NFS fsc detection, RAM headroom, and non-blocking PLE prefault stream guards.

import
  std/[memfiles, os, strutils],
  ../src/hippo_leap/ple_prefault

const
  GiB = 1024'i64 * 1024'i64 * 1024'i64
  AzemMountInfo = """
29 1 253:0 / / rw,relatime shared:1 - ext4 /dev/mapper/azem-root rw
47 29 0:37 / /mnt/steel-chest/LLM rw,relatime - nfs4 10.11.4.11:/mnt/steel-chest/LLM rw,vers=4.2,rsize=1048576,wsize=1048576,namlen=255,soft,fatal_neterrors=none,proto=tcp,timeo=30,retrans=2,sec=sys,clientaddr=10.11.2.22,fsc,local_lock=none,addr=10.11.4.11
"""
  CieldalaesMountInfo = """
72 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw
46 72 0:43 / /mnt/steel-chest/LLM rw,relatime shared:100 - autofs systemd-1 rw,fd=202,pgrp=1,timeout=300,minproto=5,maxproto=5,direct,pipe_ino=11114
503 46 0:81 / /mnt/steel-chest/LLM rw,relatime shared:740 - nfs4 10.11.4.11:/mnt/steel-chest/LLM rw,vers=4.2,rsize=1048576,wsize=1048576,namlen=255,soft,fatal_neterrors=none,proto=tcp,timeo=30,retrans=2,sec=sys,clientaddr=10.11.2.21,local_lock=none,addr=10.11.4.11
"""

proc main() =
  ## Exercise mountinfo parsing, symlink handling, PLE policy decisions, and mmap prefault stop guards.
  let azemPath = "/mnt/steel-chest/LLM/lmstudio/models/HauhauCS/Qwen4-35B/model.gguf"
  let mAzem = parseMountInfoForPath(azemPath, AzemMountInfo)
  doAssert mAzem.found and mAzem.isNfs and mAzem.hasFsc
  doAssert mAzem.fsType == "nfs4" and mAzem.mountPoint == "/mnt/steel-chest/LLM"

  let mCiel = parseMountInfoForPath(azemPath, CieldalaesMountInfo)
  doAssert mCiel.found and mCiel.isNfs and (not mCiel.hasFsc)
  doAssert mCiel.fsType == "nfs4" and mCiel.mountPoint == "/mnt/steel-chest/LLM"

  let mLocal = parseMountInfoForPath("/var/models/qwen4.gguf", AzemMountInfo)
  doAssert mLocal.found and (not mLocal.isNfs) and (not mLocal.hasFsc)
  doAssert mLocal.fsType == "ext4" and mLocal.mountPoint == "/"

  doAssert unescapeMountInfoPath("/mnt/my\\040models") == "/mnt/my models"

  let pleSpan = 20'i64 * GiB
  let dAzem = evaluatePlePrefaultPolicy(pleSpan, 80'i64 * GiB, mAzem, "")
  doAssert dAzem.shouldRun and (not dAzem.syncMode) and ("nfs+fsc" in dAzem.reason)

  let dLocalOk = evaluatePlePrefaultPolicy(pleSpan, 40'i64 * GiB, mLocal, "")
  doAssert dLocalOk.shouldRun and (not dLocalOk.syncMode)

  let dTight = evaluatePlePrefaultPolicy(pleSpan, 24'i64 * GiB, mLocal, "")
  doAssert not dTight.shouldRun and ("MemAvailable" in dTight.reason)
  let dAzemTight = evaluatePlePrefaultPolicy(pleSpan, 24'i64 * GiB, mAzem, "")
  doAssert not dAzemTight.shouldRun and ("MemAvailable" in dAzemTight.reason)

  let dOff = evaluatePlePrefaultPolicy(pleSpan, 80'i64 * GiB, mLocal, "0")
  doAssert not dOff.shouldRun and ("disabled" in dOff.reason)
  let dSync = evaluatePlePrefaultPolicy(pleSpan, 40'i64 * GiB, mLocal, "sync")
  doAssert dSync.shouldRun and dSync.syncMode
  let dBgForce = evaluatePlePrefaultPolicy(pleSpan, 40'i64 * GiB, mAzem, "bg")
  doAssert dBgForce.shouldRun and (not dBgForce.syncMode)

  when defined(linux):
    let pid = $getCurrentProcessId()
    let tmpPath = getTempDir() / ("hippo_leap_ple_test_" & pid & ".bin")
    let symPath = getTempDir() / ("hippo_leap_ple_sym_" & pid & ".bin")
    let fileBytes = 64 * 1024
    writeFile(tmpPath, repeat('x', fileBytes))
    createSymlink(tmpPath, symPath)
    defer:
      if symlinkExists(symPath):
        removeFile(symPath)
      if fileExists(tmpPath):
        removeFile(tmpPath)

    let symMount = inspectPathMount(symPath)
    doAssert symMount.found and symMount.mountPoint.len > 0

    var mf = memfiles.open(tmpPath, mode = fmRead)
    defer: mf.close()

    resetPlePrefaultStop()
    let rOk = prefaultPleRangeStream(mf.mem, tmpPath, 0, fileBytes, minAvailRam = 0'i64, minThroughputMBs = 0.0)
    doAssert rOk.resident and (not rOk.aborted)

    requestPlePrefaultStop()
    let rStop = prefaultPleRangeStream(mf.mem, tmpPath, 0, fileBytes, minAvailRam = 0'i64, minThroughputMBs = 0.0)
    doAssert rStop.aborted and (not rStop.resident) and ("stopped" in rStop.reason)
    resetPlePrefaultStop()

  echo "[OK] test_ple_prefault passed"

when isMainModule:
  main()
