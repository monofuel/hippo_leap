## Owned GPU buffer, weight, cache, and engine types for the Hippo backend.

when not defined(cpp):
  {.error: "gpu/types requires Nim's C++ backend. Build with `nim cpp`.".}

import
  std/[macros, os, strutils],
  hippo,
  ../config

macro hippoShared16*(v: untyped): untyped =
  ## Declare a 16-byte-aligned static shared memory array (`__shared__ alignas(16)`) for LDS.128 and LDSM.
  when HippoRuntime != "SIMPLE":
    quote do:
      {.push stackTrace: off, checks: off, noinit, exportc, codegenDecl: "__shared__ alignas(16) $# $#".}
      `v`
      {.pop.}
  else:
    quote do:
      hippoShared(`v`)

const
  GpuBlockSize* = 256
  GpuWarpSize* = 32
  GpuWarpsPerBlock* = GpuBlockSize div GpuWarpSize
  GpuMaxBatchSlots* = 8
  UseGpuGraph* = HippoRuntime in ["HIP", "CUDA"] and not defined(noHipGraph) and not defined(profileHippo)

when HippoRuntime == "HIP":
  template hippoLoadU32*(p: ptr uint8): uint32 =
    ## Forward to Hippo's HIP uint32 load helper.
    hippo.hippoLoadU32(p)

  template hippoLoadU64*(p: ptr uint8): uint64 =
    ## Forward to Hippo's HIP uint64 load helper.
    hippo.hippoLoadU64(p)

  template hippoLoadF32x4*(p: ptr cfloat, x0, x1, x2, x3: var cfloat) =
    ## Forward to Hippo's HIP float4 load helper.
    hippo.hippoLoadF32x4(p, x0, x1, x2, x3)

  template hippoLoadU32Aligned*(p: ptr uint8): uint32 =
    ## Aligned 32-bit load (identical to hippoLoadU32 on HIP).
    hippo.hippoLoadU32(p)

  template hippoLoadU64Aligned*(p: ptr uint8): uint64 =
    ## Aligned 64-bit load (identical to hippoLoadU64 on HIP).
    hippo.hippoLoadU64(p)

  template hippoLoadF32x4Aligned*(p: ptr cfloat, x0, x1, x2, x3: var cfloat) =
    ## Aligned 128-bit float4 load (identical to hippoLoadF32x4 on HIP).
    hippo.hippoLoadF32x4(p, x0, x1, x2, x3)

  const HasWmma16* = declared(hippoWmmaF32_16x16x16_f16)

  type GpuGraphExec* = hipGraphExec_t
  proc cGpuMemGetInfo(freeBytes, totalBytes: ptr csize_t): cint {.
    importc: "hipMemGetInfo", header: "<hip/hip_runtime.h>".}
elif HippoRuntime == "CUDA":
  const
    CudaDevHelpersHeader = currentSourcePath()[0 ..< currentSourcePath().len - "types.nim".len] & "cuda_dev_helpers.hpp"
    CudaWmmaHelpersHeader = currentSourcePath()[0 ..< currentSourcePath().len - "types.nim".len] & "cuda_wmma_helpers.hpp"

  proc cHippoCudaLoadU32(p: ptr uint8): uint32 {.
    importcpp: "hippoCudaLoadU32(@)", header: CudaDevHelpersHeader.}
  proc cHippoCudaLoadU64(p: ptr uint8): uint64 {.
    importcpp: "hippoCudaLoadU64(@)", header: CudaDevHelpersHeader.}
  proc cHippoCudaLoadF32x4(p: ptr cfloat, x0, x1, x2, x3: var cfloat) {.
    importcpp: "hippoCudaLoadF32x4(@)", header: CudaDevHelpersHeader.}
  proc cHippoCudaLoadU32Aligned(p: ptr uint8): uint32 {.
    importcpp: "hippoCudaLoadU32Aligned(@)", header: CudaDevHelpersHeader.}
  proc cHippoCudaLoadU64Aligned(p: ptr uint8): uint64 {.
    importcpp: "hippoCudaLoadU64Aligned(@)", header: CudaDevHelpersHeader.}
  proc cHippoCudaLoadF32x4Aligned(p: ptr cfloat, x0, x1, x2, x3: var cfloat) {.
    importcpp: "hippoCudaLoadF32x4Aligned(@)", header: CudaDevHelpersHeader.}
  proc hippoCudaDp4a*(a, b, c: cint): cint {.
    importcpp: "hippoCudaDp4a(@)", header: CudaDevHelpersHeader.}
  proc cHippoCudaComputeMajor(dev: cint): cint {.
    importcpp: "hippoCudaComputeMajor(@)", header: CudaDevHelpersHeader.}

  template hippoLoadU32*(p: ptr uint8): uint32 =
    ## Vectorized alignment-checked 32-bit load on CUDA (avoids nvcc LDG.E.U8 lowering).
    cHippoCudaLoadU32(p)

  template hippoLoadU64*(p: ptr uint8): uint64 =
    ## Vectorized alignment-checked 64-bit load on CUDA (avoids nvcc LDG.E.U8 lowering).
    cHippoCudaLoadU64(p)

  template hippoLoadF32x4*(p: ptr cfloat, x0, x1, x2, x3: var cfloat) =
    ## Vectorized alignment-checked 128-bit float4 load on CUDA (avoids nvcc LDG.E.U8 lowering).
    cHippoCudaLoadF32x4(p, x0, x1, x2, x3)

  template hippoLoadU32Aligned*(p: ptr uint8): uint32 =
    ## Branch-free 4-byte aligned LDG.E load on CUDA (e.g. Q4_K/Q5_K headers & qs).
    cHippoCudaLoadU32Aligned(p)

  template hippoLoadU64Aligned*(p: ptr uint8): uint64 =
    ## Branch-free 8-byte aligned LDG.E.64 load on CUDA (e.g. 16-byte-aligned Q4_K/Q5_K blocks).
    cHippoCudaLoadU64Aligned(p)

  template hippoLoadF32x4Aligned*(p: ptr cfloat, x0, x1, x2, x3: var cfloat) =
    ## Branch-free 16-byte aligned LDG.E.128 float4 load on CUDA.
    cHippoCudaLoadF32x4Aligned(p, x0, x1, x2, x3)

  when not declared(hippoWmmaF32_16x16x16_f16):
    type
      HippoWmmaHalf16* {.importcpp: "HippoCudaWmmaHalf16", header: CudaWmmaHelpersHeader, bycopy.} = object
      HippoCudaMmaFrag4* {.importcpp: "HippoCudaMmaFrag4", header: CudaWmmaHelpersHeader, bycopy.} = object
      HippoWmmaFloat8* {.importcpp: "HippoCudaWmmaFloat8", header: CudaWmmaHelpersHeader, bycopy.} = object

    proc cCudaWmmaF32_16x16x16_f16(a, b: HippoWmmaHalf16, c: HippoWmmaFloat8): HippoWmmaFloat8 {.
      importcpp: "hippoCudaWmmaF32_16x16x16_f16(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaLdmatrix16x16*(tileBase: ptr uint16, strideU16: cint): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaLdmatrix16x16(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaLdmatrix16x16Swz64*(sBase: ptr uint16, rowOff, colOff: cint): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaLdmatrix16x16Swz64(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaLdmatrix16x16Swz256*(sBase: ptr uint16, rowOff, colOff: cint): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaLdmatrix16x16Swz256(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaLdmatrix16x16TransSwz256*(sBase: ptr uint16, kOff, dOff: cint): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaLdmatrix16x16TransSwz256(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaLdmatrix16x16Swz32*(sBase: ptr uint16, rowOff, colOff: cint): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaLdmatrix16x16Swz32(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaLdmatrix16x16Swz128*(sBase: ptr uint16, rowOff, colOff: cint): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaLdmatrix16x16Swz128(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaLdmatrix16x16TransSwz128*(sBase: ptr uint16, kOff, dOff: cint): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaLdmatrix16x16TransSwz128(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaLdmatrix16x16TransSwz32*(sBase: ptr uint16, kOff, dOff: cint): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaLdmatrix16x16TransSwz32(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaSyncwarp*() {.
      importcpp: "hippoCudaSyncwarp()", header: CudaWmmaHelpersHeader.}
    proc cCudaPackFrag4FromHalf16*(a: HippoWmmaHalf16): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaPackFrag4FromHalf16(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaPackPToFrag4*(p0, p1, p2, p3, p4, p5, p6, p7: cfloat): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaPackPToFrag4(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaPackFrag4FromNativeAcc*(r0, r1, r2, r3, r4, r5, r6, r7: cfloat): HippoCudaMmaFrag4 {.
      importcpp: "hippoCudaPackFrag4FromNativeAcc(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaMmaNative16x16x16*(a, b: HippoCudaMmaFrag4, c: HippoWmmaFloat8): HippoWmmaFloat8 {.
      importcpp: "hippoCudaMmaNative16x16x16(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaWmmaFinalizeToRdna3*(c: HippoWmmaFloat8): HippoWmmaFloat8 {.
      importcpp: "hippoCudaWmmaFinalizeToRdna3(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaWmmaSetF16(v: var HippoWmmaHalf16, idx: cint, val: cushort) {.
      importcpp: "hippoCudaWmmaSetF16(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaWmmaGetF32(v: HippoWmmaFloat8, idx: cint): cfloat {.
      importcpp: "hippoCudaWmmaGetF32(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaWmmaSetF32(v: var HippoWmmaFloat8, idx: cint, val: cfloat) {.
      importcpp: "hippoCudaWmmaSetF32(@)", header: CudaWmmaHelpersHeader.}
    proc cCudaWmmaZeroF32(): HippoWmmaFloat8 {.
      importcpp: "hippoCudaWmmaZeroF32()", header: CudaWmmaHelpersHeader.}

    template hippoWmmaF32_16x16x16_f16*(a, b: HippoWmmaHalf16, c: HippoWmmaFloat8): HippoWmmaFloat8 =
      ## Execute 16x16x16 FP16->FP32 Tensor Core WMMA (mma.sync.aligned.m16n8k16 on sm_80+).
      cCudaWmmaF32_16x16x16_f16(a, b, c)

    template hippoWmmaSetF16*(v: var HippoWmmaHalf16, idx: int, val: uint16) =
      ## Write one FP16 element into a CUDA WMMA input fragment.
      cCudaWmmaSetF16(v, idx.cint, val.cushort)

    template hippoWmmaGetF32*(v: HippoWmmaFloat8, idx: int): cfloat =
      ## Read one FP32 element from a CUDA WMMA accumulator fragment.
      cCudaWmmaGetF32(v, idx.cint)

    template hippoWmmaSetF32*(v: var HippoWmmaFloat8, idx: int, val: cfloat) =
      ## Write one FP32 element into a CUDA WMMA accumulator fragment.
      cCudaWmmaSetF32(v, idx.cint, val)

    template hippoWmmaZeroF32*(): HippoWmmaFloat8 =
      ## Construct a zero-initialized CUDA WMMA accumulator fragment.
      cCudaWmmaZeroF32()

  const HasWmma16* = true

  proc cGpuMemGetInfo(freeBytes, totalBytes: ptr csize_t): cint {.
    importc: "cudaMemGetInfo", header: "<cuda_runtime.h>".}

  when not declared(hippoGraphLaunch):
    type
      cudaGraph_t* {.importcpp: "cudaGraph_t", header: "<cuda_runtime.h>".} = pointer
      cudaGraphExec_t* {.importcpp: "cudaGraphExec_t", header: "<cuda_runtime.h>".} = pointer
      cudaStreamCaptureMode* {.size: sizeof(cint), importcpp: "cudaStreamCaptureMode", header: "<cuda_runtime.h>".} = enum
        cudaStreamCaptureModeGlobal = 0
        cudaStreamCaptureModeThreadLocal = 1
        cudaStreamCaptureModeRelaxed = 2

    proc cCudaStreamBeginCapture(stream: HippoStream, mode: cudaStreamCaptureMode): HippoError {.
      importcpp: "cudaStreamBeginCapture(@)", header: "<cuda_runtime.h>".}
    proc cCudaStreamEndCapture(stream: HippoStream, pGraph: ptr cudaGraph_t): HippoError {.
      importcpp: "cudaStreamEndCapture(@)", header: "<cuda_runtime.h>".}
    proc cCudaGraphInstantiate(pGraphExec: ptr cudaGraphExec_t, graph: cudaGraph_t, flags: culonglong = 0'u64): HippoError {.
      importcpp: "cudaGraphInstantiate(@)", header: "<cuda_runtime.h>".}
    proc cCudaGraphLaunch(graphExec: cudaGraphExec_t, stream: HippoStream): HippoError {.
      importcpp: "cudaGraphLaunch(@)", header: "<cuda_runtime.h>".}
    proc cCudaGraphDestroy(graph: cudaGraph_t): HippoError {.
      importcpp: "cudaGraphDestroy(@)", header: "<cuda_runtime.h>".}
    proc cCudaGraphExecDestroy(graphExec: cudaGraphExec_t): HippoError {.
      importcpp: "cudaGraphExecDestroy(@)", header: "<cuda_runtime.h>".}

    template hippoStreamBeginCapture*(stream: HippoStream,
        mode: cudaStreamCaptureMode = cudaStreamCaptureModeThreadLocal) =
      ## Begin CUDA stream graph capture for the current host thread.
      handleError(cCudaStreamBeginCapture(stream, mode))

    template hippoStreamEndCapture*(stream: HippoStream): cudaGraph_t =
      ## End CUDA stream graph capture and return the captured graph handle.
      var graph: cudaGraph_t
      handleError(cCudaStreamEndCapture(stream, addr graph))
      graph

    template hippoGraphInstantiate*(graph: cudaGraph_t): cudaGraphExec_t =
      ## Instantiate an executable CUDA graph from a captured graph template.
      var exec: cudaGraphExec_t
      handleError(cCudaGraphInstantiate(addr exec, graph, 0'u64))
      exec

    template hippoGraphLaunch*(exec: cudaGraphExec_t, stream: HippoStream) =
      ## Launch an instantiated CUDA graph onto a stream.
      handleError(cCudaGraphLaunch(exec, stream))

    template hippoGraphDestroy*(graph: cudaGraph_t) =
      ## Destroy a CUDA graph template.
      handleError(cCudaGraphDestroy(graph))

    template hippoGraphExecDestroy*(exec: cudaGraphExec_t) =
      ## Destroy an instantiated executable CUDA graph.
      handleError(cCudaGraphExecDestroy(exec))

  type GpuGraphExec* = cudaGraphExec_t
else:
  template hippoLoadU32*(p: ptr uint8): uint32 =
    ## Forward to Hippo's SIMPLE/CPU uint32 load helper.
    hippo.hippoLoadU32(p)

  template hippoLoadU64*(p: ptr uint8): uint64 =
    ## Forward to Hippo's SIMPLE/CPU uint64 load helper.
    hippo.hippoLoadU64(p)

  template hippoLoadF32x4*(p: ptr cfloat, x0, x1, x2, x3: var cfloat) =
    ## Forward to Hippo's SIMPLE/CPU float4 load helper.
    hippo.hippoLoadF32x4(p, x0, x1, x2, x3)

  template hippoLoadU32Aligned*(p: ptr uint8): uint32 =
    ## Aligned 32-bit load on SIMPLE/CPU.
    hippo.hippoLoadU32(p)

  template hippoLoadU64Aligned*(p: ptr uint8): uint64 =
    ## Aligned 64-bit load on SIMPLE/CPU.
    hippo.hippoLoadU64(p)

  template hippoLoadF32x4Aligned*(p: ptr cfloat, x0, x1, x2, x3: var cfloat) =
    ## Aligned 128-bit float4 load on SIMPLE/CPU.
    hippo.hippoLoadF32x4(p, x0, x1, x2, x3)

  const HasWmma16* = false

var cachedGpuWmma16Support = -1
var cachedGpuSmallWmma16Support = -1

proc gpuSupportsWmma16*(): bool {.inline.} =
  ## Return true when the active GPU supports native 16x16x16 FP16->FP32 WMMA / fdot2 kernels
  ## (RDNA3/3.5 on HIP; sm_80+ Ampere/Ada/Hopper/Blackwell on CUDA, unless disabled via env).
  when HippoRuntime == "HIP":
    HasWmma16
  elif HippoRuntime == "CUDA":
    if cachedGpuWmma16Support >= 0:
      return cachedGpuWmma16Support != 0
    let disableEnv = getEnv("HIPPO_LEAP_DISABLE_CUDA_WMMA", "0").strip().toLowerAscii()
    if disableEnv in ["1", "true", "on", "yes"]:
      cachedGpuWmma16Support = 0
      return false
    let forceEnv = getEnv("HIPPO_LEAP_FORCE_CUDA_WMMA", "0").strip().toLowerAscii()
    if forceEnv in ["1", "true", "on", "yes", "large"]:
      cachedGpuWmma16Support = 1
      return true
    let dev = hippoGetDevice()
    let major = cHippoCudaComputeMajor(dev)
    cachedGpuWmma16Support = if major >= 8'i32: 1 else: 0
    cachedGpuWmma16Support != 0
  else:
    false

const
  PrefillWmmaMinSeq* = when HippoRuntime == "CUDA": 33 else: 64

proc gpuSupportsSmallWmma16*(): bool {.inline.} =
  ## Return true when small-M (seqLen < 64) WMMA & Reg128 Draft LM Head kernels should dispatch
  ## (true on RDNA3/3.5 HIP; false on CUDA by default so small-M stays on fast scalar/BitTrick paths
  ## unless HIPPO_LEAP_FORCE_CUDA_WMMA=1 is set for full parity testing).
  when HippoRuntime == "HIP":
    HasWmma16
  elif HippoRuntime == "CUDA":
    if cachedGpuSmallWmma16Support >= 0:
      return cachedGpuSmallWmma16Support != 0
    let disableEnv = getEnv("HIPPO_LEAP_DISABLE_CUDA_WMMA", "0").strip().toLowerAscii()
    if disableEnv in ["1", "true", "on", "yes"]:
      cachedGpuSmallWmma16Support = 0
      return false
    let forceEnv = getEnv("HIPPO_LEAP_FORCE_CUDA_WMMA", "0").strip().toLowerAscii()
    cachedGpuSmallWmma16Support = if forceEnv in ["1", "true", "on", "yes"]: 1 else: 0
    cachedGpuSmallWmma16Support != 0
  else:
    false

proc gpuMemGetInfo*(freeBytes, totalBytes: var csize_t): bool =
  ## Query free and total device VRAM in bytes on HIP or CUDA; returns false on SIMPLE.
  when HippoRuntime in ["HIP", "CUDA"]:
    result = cGpuMemGetInfo(addr freeBytes, addr totalBytes) == 0'i32
  else:
    freeBytes = 0
    totalBytes = 0
    result = false

type
  HippoAllocRef* = type(hippoMalloc(1))

  PinnedHostAllocObj = object
    hostPtr*: pointer
    devPtr*: pointer
    sizeBytes*: int
    mapped*: bool

  PinnedHostAllocRef* = ref PinnedHostAllocObj

  PinnedHostBuf* = object
    alloc*: PinnedHostAllocRef
    hostPtr*: pointer
    devPtr*: pointer
    sizeBytes*: int

  GpuBuf* = object
    alloc*: HippoAllocRef
    hostAlloc*: PinnedHostAllocRef
    hostPtr*: pointer
    devPtr*: pointer
    sizeBytes*: int

  GpuQuantMatrix* = object
    buf*: GpuBuf
    nCols*: int
    nRows*: int
    qType*: int32
    sliceBytes*: int
    nSlices*: int

  ArchLayerKind* = enum
    alkLlama
    alkQwen35DenseSsm
    alkQwen35DenseAttn
    alkQwen35MoeSsm
    alkQwen35MoeAttn
    alkQwen4Ssm
    alkQwen4Attn

  GpuLayer* = object
    kind*: ArchLayerKind
    # Norms
    attnNorm*: GpuBuf
    postAttnNorm*: GpuBuf
    ffnNorm*: GpuBuf
    attnQNorm*: GpuBuf
    attnKNorm*: GpuBuf
    # Attention projections
    wq*: GpuQuantMatrix
    wk*: GpuQuantMatrix
    wv*: GpuQuantMatrix
    wo*: GpuQuantMatrix
    # Dense FFN projections
    wGate*: GpuQuantMatrix
    wUp*: GpuQuantMatrix
    wDown*: GpuQuantMatrix
    # Gated DeltaNet / SSM projections
    wqkv*: GpuQuantMatrix
    wqkvGate*: GpuQuantMatrix
    ssmGate*: GpuQuantMatrix
    ssmAlpha*: GpuQuantMatrix
    ssmBeta*: GpuQuantMatrix
    ssmBetaAlpha*: GpuQuantMatrix
    ssmConv1dW*: GpuBuf
    ssmDtBias*: GpuBuf
    ssmA*: GpuBuf
    ssmNorm*: GpuBuf
    ssmOut*: GpuQuantMatrix
    # MoE router + experts (3D stacks) + shared expert
    moeRouterW*: GpuQuantMatrix
    moeGateExps*: GpuQuantMatrix
    moeUpExps*: GpuQuantMatrix
    moeDownExps*: GpuQuantMatrix
    moeShGate*: GpuQuantMatrix
    moeShUp*: GpuQuantMatrix
    moeShDown*: GpuQuantMatrix
    moeShGateScalar*: GpuBuf
    # Qwen4 Hyper-Connections
    hcAttnNorm*: GpuBuf
    hcAttnDownInject*: GpuQuantMatrix
    hcAttnDown*: GpuQuantMatrix
    hcAttnInject*: GpuQuantMatrix
    hcAttnUp*: GpuQuantMatrix
    hcFfnNorm*: GpuBuf
    hcFfnDownInject*: GpuQuantMatrix
    hcFfnDown*: GpuQuantMatrix
    hcFfnInject*: GpuQuantMatrix
    hcFfnUp*: GpuQuantMatrix
    # Qwen4 QSA sparse attention indexer
    compressRatio*: int
    indexerQProj*: GpuQuantMatrix
    indexerKProj*: GpuQuantMatrix
    indexerQNorm*: GpuBuf
    indexerKNorm*: GpuBuf
    # Qwen4 Per-Layer Embedding (PLE)
    hasPle*: bool
    pleKey*: GpuQuantMatrix
    pleValue*: GpuQuantMatrix
    pleNormKey*: GpuBuf
    pleNormQuery*: GpuBuf
    pleNormConv*: GpuBuf
    pleConv1dW*: GpuBuf

  GpuMtpWeights* = object
    present*: bool
    layer*: GpuLayer
    ehProj*: GpuQuantMatrix
    eNorm*: GpuBuf
    hNorm*: GpuBuf
    hcHeadNorm*: GpuBuf
    hcHeadDown*: GpuQuantMatrix
    hcHeadUp*: GpuQuantMatrix

  GpuLoraPair* = object
    a*: GpuBuf     ## [rank, inDim] row-major FP16
    bT*: GpuBuf    ## [rank, outDim] transposed B in FP16 for coalesced GPU loads
    inDim*: int
    outDim*: int
    rank*: int
    scale*: float32

  GpuMoeLoraBank* = object
    a*: GpuBuf     ## [nExperts, rank, inDim] contiguous row-major FP16
    bT*: GpuBuf    ## [nExperts, rank, outDim] transposed B per expert in FP16
    nExperts*: int
    inDim*: int
    outDim*: int
    rank*: int
    scale*: float32

  GpuLayerLora* = object
    wq*, wk*, wv*, wo*: GpuLoraPair
    wGate*, wUp*, wDown*: GpuLoraPair
    wqkv*, ssmGate*, ssmAlpha*, ssmBeta*, ssmOut*: GpuLoraPair
    moeShGate*, moeShUp*, moeShDown*: GpuLoraPair
    moeGu*: GpuMoeLoraBank
    moeDown*: GpuMoeLoraBank
    hasSharedLora*: bool
    hasMoeLora*: bool
    hasSsmBaLora*: bool

  GpuLoraAdapter* = object
    active*: bool
    name*: string
    path*: string
    userScale*: float32
    alpha*: float32
    maxRank*: int
    pairCount*: int
    layers*: seq[GpuLayerLora]

  GpuModelWeights* = object
    tokEmb*: GpuQuantMatrix
    tokEmbHostMapped*: bool
    tokEmbSavedBytes*: int64
    outputNorm*: GpuBuf
    outputWeight*: GpuQuantMatrix
    draftOutputBuf*: GpuBuf
    draftOutputBits*: int
    draftOutputChecked*: bool
    draftVocab*: int
    draftBaseCount*: int
    draftTailStart*: int
    tiedOutput*: bool
    # Qwen4 output Hyper-Connections
    outputHcNorm*: GpuBuf
    outputHcDown*: GpuQuantMatrix
    outputHcUp*: GpuQuantMatrix
    # Qwen4 host-mmap'd per_layer_token_embd (14 GB stays on host, 8 KB/tok uploaded!)
    hasPleTable*: bool
    pleTablePtr*: ptr UncheckedArray[byte]
    pleTableType*: int32
    pleTableRowBytes*: int
    pleTableHeadDim*: int
    pleTableScale*: float32
    pleTableBytes*: int64
    plePrefaultedBytes*: int64
    plePrefaultMs*: float64
    pleResident*: bool
    pleShardPath*: string
    pleMmapBase*: pointer
    pleRangeStart*: int
    pleRangeEnd*: int
    plePrefaultSkipReason*: string
    layers*: seq[GpuLayer]
    mtp*: GpuMtpWeights
    loaded*: bool

  GpuKvCache* = object
    k*: seq[GpuBuf]
    v*: seq[GpuBuf]
    stageK*: GpuBuf
    stageV*: GpuBuf
    # Indexer K cache + persistent pooled/normed/RoPE K cache for Qwen4 QSA attention layers
    idxK*: seq[GpuBuf]
    idxKPool*: seq[GpuBuf]
    attnLayerMap*: seq[int]
    curLen*: int
    maxLen*: int
    nHeadKv*: int
    headDim*: int
    nSlots*: int
    slotCurLen*: seq[int]
    kvQuantQ8*: bool
    hostKv*: bool
    kvSlotBytes*: int
    kvScaleOffBytes*: int
    idxKSlotBytes*: int
    idxKPoolSlotBytes*: seq[int]

  GpuSsmState* = object
    convState*: seq[GpuBuf]
    recState*: seq[GpuBuf]
    ssmLayerMap*: seq[int]
    pleConvState*: seq[GpuBuf]
    pleLayerMap*: seq[int]
    nSlots*: int
    convSlotBytes*: int
    recSlotBytes*: int
    pleConvSlotBytes*: int
    # Optional MTP speculative-verify rollback snapshots (allocated lazily on first MTP step)
    convSnap*: seq[GpuBuf]
    recSnap*: seq[GpuBuf]
    recReplay*: seq[GpuBuf]
    pleConvSnap*: seq[GpuBuf]
    snapMaxSteps*: int
    snapMaxSlots*: int
    snapReplayCap*: int
    recSlotParity*: seq[int8]
    recSlotPendingReplay*: seq[int32]
    batchHasPendingReplay*: bool
    convDstPtrTable*: GpuBuf
    convSrcPtrTable*: GpuBuf
    pleDstPtrTable*: GpuBuf
    pleSrcPtrTable*: GpuBuf

  GpuWorkspace* = object
    stream*: HippoStream
    streamPriorityMode*: StreamPriority
    streamPriorityLeast*: int
    streamPriorityGreatest*: int
    streamPriorityActual*: int
    streamPrioritySupported*: bool
    act0*: GpuBuf
    act1*: GpuBuf
    xFp16*: GpuBuf
    hcState*: GpuBuf
    hcStateBf16*: GpuBuf
    hcScratch*: GpuBuf
    hcInject*: GpuBuf
    mtpPendingH*: GpuBuf
    mtpDraftH*: GpuBuf
    mtpHIn*: GpuBuf
    mtpDraftToks*: GpuBuf
    pleEmb*: GpuBuf
    qsaPoolK*: GpuBuf
    qsaScores*: GpuBuf
    qsaSelPools*: GpuBuf
    scratch0*: GpuBuf
    scratch1*: GpuBuf
    scratch2*: GpuBuf
    scratch3*: GpuBuf
    moeIndices*: GpuBuf
    moeWeights*: GpuBuf
    moeInter*: GpuBuf
    moeDownBuf*: GpuBuf
    moeExpertCounts*: GpuBuf
    moeExpertOffsets*: GpuBuf
    moeActiveExperts*: GpuBuf
    moeSortedPairs*: GpuBuf
    moeRouterDone*: GpuBuf
    moeGrpMeta*: GpuBuf
    loraTmp*: GpuBuf
    attnScores*: GpuBuf
    attnSplitAcc*: GpuBuf
    attnSplitMax*: GpuBuf
    attnSplitSum*: GpuBuf
    tokenIdBuf*: GpuBuf
    posBuf*: GpuBuf
    batchPosBuf*: GpuBuf
    batchSlotBuf*: GpuBuf
    batchSlotIdBuf*: GpuBuf
    batchRecParityBuf*: GpuBuf
    batchPendingReplayBuf*: GpuBuf
    rollbackSlotIdsBuf*: GpuBuf
    rollbackSnapIdxBuf*: GpuBuf
    argmaxResult*: GpuBuf
    argmaxPartBuf*: GpuBuf
    candCounts*: GpuBuf
    candIds*: GpuBuf
    candVals*: GpuBuf
    candHist*: GpuBuf
    candBlockZ*: GpuBuf
    candWantMin*: GpuBuf
    candExtraDelta*: GpuBuf
    candMaxDelta*: GpuBuf
    candInvTemp*: GpuBuf
    candChosenDelta*: GpuBuf
    candTotalZ*: GpuBuf
    candHostPinned*: PinnedHostBuf
    catchupHostPinned*: PinnedHostBuf
    seenBitset*: GpuBuf
    seenSyncToksBuf*: GpuBuf
    seenSyncSlotBuf*: GpuBuf
    seenSyncOffBuf*: GpuBuf
    seenSyncCntBuf*: GpuBuf
    stochDraftParamsBuf*: GpuBuf
    stochDraftRandUBuf*: GpuBuf
    stochDraftDistCount*: GpuBuf
    stochDraftDistIds*: GpuBuf
    stochDraftDistProbs*: GpuBuf
    stochDraftOverflow*: GpuBuf
    stochDraftHostPinned*: PinnedHostBuf
    visionEmbsBuf*: GpuBuf
    visionEmbMapBuf*: GpuBuf
    mropePosBuf*: GpuBuf
    qsaPoolMropePosBuf*: GpuBuf
    benchStartEvt*: HippoEvent
    benchEndEvt*: HippoEvent
    eventsReady*: bool
    initialized*: bool

  VisionPromptInput* = object
    embeddings*: seq[float32]
    embMap*: seq[int32]
    mropeT*: seq[int32]
    mropeH*: seq[int32]
    mropeW*: seq[int32]
    ropePosOffset*: int
    visionKey*: string

proc `=destroy`(x: var PinnedHostAllocObj) =
  ## Release page-locked host memory when the owning ref count reaches zero.
  if x.hostPtr != nil:
    try:
      hippoHostFree(x.hostPtr)
    except Exception:
      discard
    x.hostPtr = nil
    x.devPtr = nil
    x.sizeBytes = 0

proc allocPinnedHostBuf*(sizeBytes: int, mapped = false): PinnedHostBuf =
  ## Allocate page-locked host memory (optionally mapped into GPU address space for zero-copy kernels).
  let allocSize = max(sizeBytes, 4)
  let flags = if mapped: HippoHostAllocMapped else: HippoHostAllocDefault
  let hp = hippoHostAlloc(allocSize, flags)
  let dp = if mapped: hippoHostGetDevicePointer(hp) else: nil
  let a = PinnedHostAllocRef(hostPtr: hp, devPtr: dp, sizeBytes: allocSize, mapped: mapped)
  PinnedHostBuf(alloc: a, hostPtr: hp, devPtr: dp, sizeBytes: allocSize)

proc freePinnedHostBuf*(buf: var PinnedHostBuf) =
  ## Release reference to a page-locked host buffer.
  buf.alloc = nil
  buf.hostPtr = nil
  buf.devPtr = nil
  buf.sizeBytes = 0

proc allocGpuBuf*(sizeBytes: int): GpuBuf =
  ## Allocate a GPU buffer via Hippo.
  let allocSize = max(sizeBytes, 4)
  let a = hippoMalloc(allocSize)
  GpuBuf(alloc: a, devPtr: a.p, sizeBytes: allocSize)

proc allocHostMappedGpuBuf*(sizeBytes: int): GpuBuf =
  ## Allocate mapped page-locked host memory exposed as a zero-copy GPU buffer.
  let allocSize = max(sizeBytes, 4)
  let pb = allocPinnedHostBuf(allocSize, mapped = true)
  zeroMem(pb.hostPtr, allocSize)
  GpuBuf(alloc: nil, hostAlloc: pb.alloc, hostPtr: pb.hostPtr, devPtr: pb.devPtr, sizeBytes: allocSize)

proc uploadGpuBuf*(src: pointer, sizeBytes: int, stream: HippoStream = nil): GpuBuf =
  ## Allocate a GPU buffer and copy host bytes into it safely (unpinned mmap compatible).
  discard stream
  result = allocGpuBuf(sizeBytes)
  hippoMemcpy(result.devPtr, src, sizeBytes, HippoMemcpyHostToDevice)

proc uploadGpuBufStaged*(src: pointer, sizeBytes: int,
                         stageA, stageB: pointer, stageBytes: int,
                         stream: HippoStream): GpuBuf =
  ## Allocate a GPU buffer and copy host bytes via double-buffered pinned staging buffers.
  result = allocGpuBuf(sizeBytes)
  if stageA == nil or stageB == nil or stageBytes <= 0 or sizeBytes < 1024 * 1024:
    hippoMemcpy(result.devPtr, src, sizeBytes, HippoMemcpyHostToDevice)
    return
  var off = 0
  let firstChunk = min(stageBytes, sizeBytes)
  copyMem(stageA, src, firstChunk)
  hippoMemcpyAsync(result.devPtr, stageA, firstChunk, HippoMemcpyHostToDevice, stream)
  off += firstChunk
  var inFlight = stageA
  var freeStage = stageB
  while off < sizeBytes:
    let chunk = min(stageBytes, sizeBytes - off)
    copyMem(freeStage, cast[pointer](cast[uint](src) + uint(off)), chunk)
    hippoStreamSynchronize(stream)
    hippoMemcpyAsync(cast[pointer](cast[uint](result.devPtr) + uint(off)),
                     freeStage, chunk, HippoMemcpyHostToDevice, stream)
    swap(inFlight, freeStage)
    off += chunk
  hippoStreamSynchronize(stream)

proc zeroGpuBuf*(buf: GpuBuf, stream: HippoStream = nil) =
  ## Zero-fill an allocated GPU or mapped host buffer.
  if buf.devPtr == nil or buf.sizeBytes <= 0:
    return
  if stream != nil:
    hippoMemsetAsync(buf.devPtr, 0, buf.sizeBytes, stream)
  elif buf.hostPtr != nil:
    zeroMem(buf.hostPtr, buf.sizeBytes)
  else:
    hippoMemset(buf.devPtr, 0, buf.sizeBytes)

proc ensureGpuBuf*(buf: var GpuBuf, neededBytes: int) =
  ## Grow a reusable GPU scratch buffer if smaller than neededBytes.
  if buf.sizeBytes < neededBytes:
    buf = allocGpuBuf(neededBytes)

proc freeGpuBuf*(buf: var GpuBuf) =
  ## Release reference to a GPU or mapped host buffer (ARC/ORC destructor frees backing memory).
  buf.alloc = nil
  buf.hostAlloc = nil
  buf.hostPtr = nil
  buf.devPtr = nil
  buf.sizeBytes = 0
