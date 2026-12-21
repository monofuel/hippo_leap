#ifndef HIPPO_LEAP_CUDA_WMMA_HELPERS_HPP
#define HIPPO_LEAP_CUDA_WMMA_HELPERS_HPP

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Drop-in CUDA Tensor Core 16x16x16 FP16->FP32 WMMA bridge matching hippo_leap's
// wave32 RDNA3 fragment layout:
//   - Input A (HippoCudaWmmaHalf16): lane L holds row (L & 15) of A[16, 16] (duplicated across L & L+16).
//   - Input B (HippoCudaWmmaHalf16): lane L holds row (L & 15) of B[16, 16] (duplicated across L & L+16).
//   - Accumulator C (HippoCudaWmmaFloat8): lane L holds C[2*i + (L >> 4), L & 15] for i in 0..7,
//     computing C[m, n] += sum_{k=0..15} A[m, k] * B[n, k].
//
// On Ampere/Ada/Hopper/Blackwell (__CUDA_ARCH__ >= 800, including sm_120):
//   Uses two native PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` Tensor Core
//   instructions with an 8-shuffle input pack per operand and an 8-shuffle 4x4 cyclic
//   diagonal transpose for the 256-element output tile (zero shared memory, zero local spills).
// On Pascal/Volta (__CUDA_ARCH__ < 800, e.g. sm_61):
//   Uses an exact warp-shuffle fallback over the identical a0..a3 / b0..b1 registers so
//   multi-arch fatbins compile cleanly and sm_61 can verify the shuffle/transpose math.

struct alignas(16) HippoCudaWmmaHalf16 {
  unsigned int u[8];
};

struct alignas(16) HippoCudaMmaFrag4 {
  unsigned int r[4];
};

struct HippoCudaWmmaFloat8 {
  float f[8];
};

// Native sm_80+ Tensor Core 16x16 FP16 shared-memory tile loader (1 LDSM.16.M88.4 instruction,
// 0 warp shuffles) matching mma.sync.aligned.m16n8k16.row.col fragment layout for BOTH A and B:
//   - For A[m, k]: a0=r[0], a1=r[1], a2=r[2], a3=r[3].
//   - For B[n, k]: lo half uses {r[0], r[2]}, hi half uses {r[1], r[3]}.
// tileBase MUST be a 16-byte-aligned pointer into __shared__ memory and strideU16 a multiple of 8.
static __device__ __forceinline__ HippoCudaMmaFrag4 hippoCudaLdmatrix16x16(
    const unsigned short* tileBase, int strideU16) {
  unsigned int lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  HippoCudaMmaFrag4 f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const unsigned short* rowPtr =
      tileBase + static_cast<int>(lane & 15u) * strideU16 + static_cast<int>((lane >> 4) << 3);
  unsigned int smemAddr = static_cast<unsigned int>(__cvta_generic_to_shared(rowPtr));
  asm volatile(
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
    : "=r"(f.r[0]), "=r"(f.r[1]), "=r"(f.r[2]), "=r"(f.r[3])
    : "r"(smemAddr));
#else
  const unsigned int g = lane >> 2;
  const unsigned int t = lane & 3u;
  const unsigned int* p0 = reinterpret_cast<const unsigned int*>(tileBase + static_cast<int>(g) * strideU16);
  const unsigned int* p1 = reinterpret_cast<const unsigned int*>(tileBase + static_cast<int>(g + 8u) * strideU16);
  f.r[0] = p0[t];
  f.r[1] = p1[t];
  f.r[2] = p0[t + 4u];
  f.r[3] = p1[t + 4u];
#endif
  return f;
}

// Pack a row-major HippoCudaWmmaHalf16 (lane L holds row L&15, cols 0..15) into
// native m16n8k16 HippoCudaMmaFrag4 (8 warp shuffles, executed once before a K/KV loop).
static __device__ __forceinline__ HippoCudaMmaFrag4 hippoCudaPackFrag4FromHalf16(
    HippoCudaWmmaHalf16 a) {
  unsigned int lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  const unsigned int g = lane >> 2;
  const unsigned int t = lane & 3u;
  const unsigned int isHi = lane >> 4;
  const unsigned int srcLo = g | ((t & 1u) << 4);
  const unsigned int srcHi = (g + 8u) | ((t & 1u) << 4);
  const unsigned int mask = 0xFFFFFFFFu;
  const unsigned int s01 = isHi ? a.u[1] : a.u[0];
  const unsigned int s23 = isHi ? a.u[3] : a.u[2];
  const unsigned int s45 = isHi ? a.u[5] : a.u[4];
  const unsigned int s67 = isHi ? a.u[7] : a.u[6];
  const unsigned int a0_01 = __shfl_sync(mask, s01, srcLo);
  const unsigned int a0_23 = __shfl_sync(mask, s23, srcLo);
  const unsigned int a1_01 = __shfl_sync(mask, s01, srcHi);
  const unsigned int a1_23 = __shfl_sync(mask, s23, srcHi);
  const unsigned int a2_45 = __shfl_sync(mask, s45, srcLo);
  const unsigned int a2_67 = __shfl_sync(mask, s67, srcLo);
  const unsigned int a3_45 = __shfl_sync(mask, s45, srcHi);
  const unsigned int a3_67 = __shfl_sync(mask, s67, srcHi);
  HippoCudaMmaFrag4 f;
  f.r[0] = (t & 2u) ? a0_23 : a0_01;
  f.r[1] = (t & 2u) ? a1_23 : a1_01;
  f.r[2] = (t & 2u) ? a2_67 : a2_45;
  f.r[3] = (t & 2u) ? a3_67 : a3_45;
  return f;
}

// Zero-shuffle pack of 8 FP32 registers held in native CUDA m16n8k16 accumulator layout
// (c.f[0..7] = (g,2t), (g,2t+1), (g+8,2t), (g+8,2t+1), (g,2t+8), (g,2t+9), (g+8,2t+8), (g+8,2t+9))
// directly into a native HippoCudaMmaFrag4 operand (4 __floats2half2_rn instructions, 0 warp shuffles).
static __device__ __forceinline__ HippoCudaMmaFrag4 hippoCudaPackFrag4FromNativeAcc(
    float r0, float r1, float r2, float r3, float r4, float r5, float r6, float r7) {
  HippoCudaMmaFrag4 f;
  union { __half2 h2; unsigned int u; } p0, p1, p2, p3;
  p0.h2 = __floats2half2_rn(r0, r1);
  p1.h2 = __floats2half2_rn(r2, r3);
  p2.h2 = __floats2half2_rn(r4, r5);
  p3.h2 = __floats2half2_rn(r6, r7);
  f.r[0] = p0.u;
  f.r[1] = p1.u;
  f.r[2] = p2.u;
  f.r[3] = p3.u;
  return f;
}

static __device__ __forceinline__ float hippoCudaWmmaFdot2Internal(unsigned int a, unsigned int b, float acc);

// Native-accumulator 16x16x16 FP16->FP32 MMA: accumulates directly into c.f[0..7] in NVIDIA
// m16n8k16 register layout (2 HMMA.16816.F32 instructions, 0 warp shuffles, 0 extra FADDs).
// Call hippoCudaWmmaFinalizeToRdna3(c) ONCE after the K-loop to convert c into RDNA3 layout.
static __device__ __forceinline__ HippoCudaWmmaFloat8 hippoCudaMmaNative16x16x16(
    HippoCudaMmaFrag4 a, HippoCudaMmaFrag4 b, HippoCudaWmmaFloat8 c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(c.f[0]), "+f"(c.f[1]), "+f"(c.f[2]), "+f"(c.f[3])
    : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[2]));
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(c.f[4]), "+f"(c.f[5]), "+f"(c.f[6]), "+f"(c.f[7])
    : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[1]), "r"(b.r[3]));
#else
  unsigned int lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  const unsigned int g = lane >> 2;
  const unsigned int t = lane & 3u;
  const unsigned int mask = 0xFFFFFFFFu;
  for (unsigned int kk = 0; kk < 4u; ++kk) {
    const unsigned int sA = (g << 2) | kk;
    const unsigned int sBe = ((t << 1) << 2) | kk;
    const unsigned int sBo = (((t << 1) + 1u) << 2) | kk;
    const unsigned int va0 = __shfl_sync(mask, a.r[0], sA);
    const unsigned int va1 = __shfl_sync(mask, a.r[1], sA);
    const unsigned int va2 = __shfl_sync(mask, a.r[2], sA);
    const unsigned int va3 = __shfl_sync(mask, a.r[3], sA);
    const unsigned int vb0e = __shfl_sync(mask, b.r[0], sBe);
    const unsigned int vb1e = __shfl_sync(mask, b.r[2], sBe);
    const unsigned int vb0o = __shfl_sync(mask, b.r[0], sBo);
    const unsigned int vb1o = __shfl_sync(mask, b.r[2], sBo);
    const unsigned int vb2e = __shfl_sync(mask, b.r[1], sBe);
    const unsigned int vb3e = __shfl_sync(mask, b.r[3], sBe);
    const unsigned int vb2o = __shfl_sync(mask, b.r[1], sBo);
    const unsigned int vb3o = __shfl_sync(mask, b.r[3], sBo);
    c.f[0] = hippoCudaWmmaFdot2Internal(va2, vb1e, hippoCudaWmmaFdot2Internal(va0, vb0e, c.f[0]));
    c.f[1] = hippoCudaWmmaFdot2Internal(va2, vb1o, hippoCudaWmmaFdot2Internal(va0, vb0o, c.f[1]));
    c.f[2] = hippoCudaWmmaFdot2Internal(va3, vb1e, hippoCudaWmmaFdot2Internal(va1, vb0e, c.f[2]));
    c.f[3] = hippoCudaWmmaFdot2Internal(va3, vb1o, hippoCudaWmmaFdot2Internal(va1, vb0o, c.f[3]));
    c.f[4] = hippoCudaWmmaFdot2Internal(va2, vb3e, hippoCudaWmmaFdot2Internal(va0, vb2e, c.f[4]));
    c.f[5] = hippoCudaWmmaFdot2Internal(va2, vb3o, hippoCudaWmmaFdot2Internal(va0, vb2o, c.f[5]));
    c.f[6] = hippoCudaWmmaFdot2Internal(va3, vb3e, hippoCudaWmmaFdot2Internal(va1, vb2e, c.f[6]));
    c.f[7] = hippoCudaWmmaFdot2Internal(va3, vb3o, hippoCudaWmmaFdot2Internal(va1, vb2o, c.f[7]));
  }
#endif
  return c;
}

// Single-shot epilogue transpose from native CUDA m16n8k16 accumulator layout to RDNA3 layout
// (8 warp shuffles, 0 FADDs, executed ONCE per output tile instead of every K=16 iteration).
static __device__ __forceinline__ HippoCudaWmmaFloat8 hippoCudaWmmaFinalizeToRdna3(
    HippoCudaWmmaFloat8 c) {
  unsigned int lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  const unsigned int mask = 0xFFFFFFFFu;
  const unsigned int iSrc = lane >> 3;
  const unsigned int lane16 = lane & 15u;
  const unsigned int laneHi = lane >> 4;
  const unsigned int tDst = (lane16 >> 1) & 3u;
  const unsigned int qDst = ((lane16 >> 3) << 1) | (lane16 & 1u);
  const unsigned int baseS = (laneHi << 2) | tDst;

  HippoCudaWmmaFloat8 out;
  #pragma unroll
  for (unsigned int k = 0; k < 4u; ++k) {
    const unsigned int qSend = (iSrc + k) & 3u;
    const float sLo = (qSend == 0u) ? c.f[0] : ((qSend == 1u) ? c.f[1] : ((qSend == 2u) ? c.f[4] : c.f[5]));
    const float sHi = (qSend == 0u) ? c.f[2] : ((qSend == 1u) ? c.f[3] : ((qSend == 2u) ? c.f[6] : c.f[7]));
    const unsigned int iRecv = (qDst - k) & 3u;
    const unsigned int sLane = (iRecv << 3) | baseS;
    const float vLo = __shfl_sync(mask, sLo, sLane);
    const float vHi = __shfl_sync(mask, sHi, sLane);
    if (iRecv == 0u)      { out.f[0] = vLo; out.f[4] = vHi; }
    else if (iRecv == 1u) { out.f[1] = vLo; out.f[5] = vHi; }
    else if (iRecv == 2u) { out.f[2] = vLo; out.f[6] = vHi; }
    else                  { out.f[3] = vLo; out.f[7] = vHi; }
  }
  return out;
}

static __device__ __forceinline__ HippoCudaWmmaFloat8 hippoCudaWmmaZeroF32() {
  HippoCudaWmmaFloat8 r;
  r.f[0] = 0.0f; r.f[1] = 0.0f; r.f[2] = 0.0f; r.f[3] = 0.0f;
  r.f[4] = 0.0f; r.f[5] = 0.0f; r.f[6] = 0.0f; r.f[7] = 0.0f;
  return r;
}

static __device__ __forceinline__ void hippoCudaWmmaSetF16(HippoCudaWmmaHalf16& v, int idx, unsigned short val) {
  reinterpret_cast<unsigned short*>(v.u)[idx] = val;
}

static __device__ __forceinline__ float hippoCudaWmmaGetF32(const HippoCudaWmmaFloat8& v, int idx) {
  return v.f[idx];
}

static __device__ __forceinline__ void hippoCudaWmmaSetF32(HippoCudaWmmaFloat8& v, int idx, float val) {
  v.f[idx] = val;
}

static __device__ __forceinline__ float hippoCudaWmmaFdot2Internal(unsigned int a, unsigned int b, float acc) {
  __half2 ha = *reinterpret_cast<const __half2*>(&a);
  __half2 hb = *reinterpret_cast<const __half2*>(&b);
  float2 fa = __half22float2(ha);
  float2 fb = __half22float2(hb);
  return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, acc));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
static __device__ __noinline__ HippoCudaWmmaFloat8 hippoCudaWmmaF32_16x16x16_f16(
#else
static __device__ __forceinline__ HippoCudaWmmaFloat8 hippoCudaWmmaF32_16x16x16_f16(
#endif
    HippoCudaWmmaHalf16 a, HippoCudaWmmaHalf16 b, HippoCudaWmmaFloat8 c) {
  unsigned int lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  const unsigned int g = lane >> 2;      // 0..7
  const unsigned int t = lane & 3u;      // 0..3
  const unsigned int isHi = lane >> 4;   // 0 (lanes 0..15) or 1 (lanes 16..31)
  const unsigned int srcLo = g | ((t & 1u) << 4);
  const unsigned int srcHi = (g + 8u) | ((t & 1u) << 4);
  const unsigned int mask = 0xFFFFFFFFu;

  // Pack A (16x16 row-major) into m16n8k16 fragment (a0, a1, a2, a3) in 8 shuffles.
  const unsigned int sA01 = isHi ? a.u[1] : a.u[0];
  const unsigned int sA23 = isHi ? a.u[3] : a.u[2];
  const unsigned int sA45 = isHi ? a.u[5] : a.u[4];
  const unsigned int sA67 = isHi ? a.u[7] : a.u[6];
  const unsigned int a0_01 = __shfl_sync(mask, sA01, srcLo);
  const unsigned int a0_23 = __shfl_sync(mask, sA23, srcLo);
  const unsigned int a1_01 = __shfl_sync(mask, sA01, srcHi);
  const unsigned int a1_23 = __shfl_sync(mask, sA23, srcHi);
  const unsigned int a2_45 = __shfl_sync(mask, sA45, srcLo);
  const unsigned int a2_67 = __shfl_sync(mask, sA67, srcLo);
  const unsigned int a3_45 = __shfl_sync(mask, sA45, srcHi);
  const unsigned int a3_67 = __shfl_sync(mask, sA67, srcHi);
  const unsigned int a0 = (t & 2u) ? a0_23 : a0_01;
  const unsigned int a1 = (t & 2u) ? a1_23 : a1_01;
  const unsigned int a2 = (t & 2u) ? a2_67 : a2_45;
  const unsigned int a3 = (t & 2u) ? a3_67 : a3_45;

  // Pack B (16x16 col-major = B_row[n, k]) into low (n=0..7) and high (n=8..15) halves in 8 shuffles.
  const unsigned int sB01 = isHi ? b.u[1] : b.u[0];
  const unsigned int sB23 = isHi ? b.u[3] : b.u[2];
  const unsigned int sB45 = isHi ? b.u[5] : b.u[4];
  const unsigned int sB67 = isHi ? b.u[7] : b.u[6];
  const unsigned int b0l_01 = __shfl_sync(mask, sB01, srcLo);
  const unsigned int b0l_23 = __shfl_sync(mask, sB23, srcLo);
  const unsigned int b1l_45 = __shfl_sync(mask, sB45, srcLo);
  const unsigned int b1l_67 = __shfl_sync(mask, sB67, srcLo);
  const unsigned int b0h_01 = __shfl_sync(mask, sB01, srcHi);
  const unsigned int b0h_23 = __shfl_sync(mask, sB23, srcHi);
  const unsigned int b1h_45 = __shfl_sync(mask, sB45, srcHi);
  const unsigned int b1h_67 = __shfl_sync(mask, sB67, srcHi);
  const unsigned int b0_lo = (t & 2u) ? b0l_23 : b0l_01;
  const unsigned int b1_lo = (t & 2u) ? b1l_67 : b1l_45;
  const unsigned int b0_hi = (t & 2u) ? b0h_23 : b0h_01;
  const unsigned int b1_hi = (t & 2u) ? b1h_67 : b1h_45;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
#else
  for (unsigned int kk = 0; kk < 4u; ++kk) {
    const unsigned int sA = (g << 2) | kk;
    const unsigned int sBe = ((t << 1) << 2) | kk;
    const unsigned int sBo = (((t << 1) + 1u) << 2) | kk;
    const unsigned int va0 = __shfl_sync(mask, a0, sA);
    const unsigned int va1 = __shfl_sync(mask, a1, sA);
    const unsigned int va2 = __shfl_sync(mask, a2, sA);
    const unsigned int va3 = __shfl_sync(mask, a3, sA);
    const unsigned int vb0e = __shfl_sync(mask, b0_lo, sBe);
    const unsigned int vb1e = __shfl_sync(mask, b1_lo, sBe);
    const unsigned int vb0o = __shfl_sync(mask, b0_lo, sBo);
    const unsigned int vb1o = __shfl_sync(mask, b1_lo, sBo);
    const unsigned int vb2e = __shfl_sync(mask, b0_hi, sBe);
    const unsigned int vb3e = __shfl_sync(mask, b1_hi, sBe);
    const unsigned int vb2o = __shfl_sync(mask, b0_hi, sBo);
    const unsigned int vb3o = __shfl_sync(mask, b1_hi, sBo);
    d0 = hippoCudaWmmaFdot2Internal(va2, vb1e, hippoCudaWmmaFdot2Internal(va0, vb0e, d0));
    d1 = hippoCudaWmmaFdot2Internal(va2, vb1o, hippoCudaWmmaFdot2Internal(va0, vb0o, d1));
    d2 = hippoCudaWmmaFdot2Internal(va3, vb1e, hippoCudaWmmaFdot2Internal(va1, vb0e, d2));
    d3 = hippoCudaWmmaFdot2Internal(va3, vb1o, hippoCudaWmmaFdot2Internal(va1, vb0o, d3));
    d4 = hippoCudaWmmaFdot2Internal(va2, vb3e, hippoCudaWmmaFdot2Internal(va0, vb2e, d4));
    d5 = hippoCudaWmmaFdot2Internal(va2, vb3o, hippoCudaWmmaFdot2Internal(va0, vb2o, d5));
    d6 = hippoCudaWmmaFdot2Internal(va3, vb3e, hippoCudaWmmaFdot2Internal(va1, vb2e, d6));
    d7 = hippoCudaWmmaFdot2Internal(va3, vb3o, hippoCudaWmmaFdot2Internal(va1, vb2o, d7));
  }
#endif

  // 4-lane cyclic diagonal transpose: map m16n8k16 (d0..d7) -> RDNA3 c.f[0..7] in 8 shuffles.
  const unsigned int iSrc = lane >> 3;
  const unsigned int lane16 = lane & 15u;
  const unsigned int laneHi = lane >> 4;
  const unsigned int tDst = (lane16 >> 1) & 3u;
  const unsigned int qDst = ((lane16 >> 3) << 1) | (lane16 & 1u);
  const unsigned int baseS = (laneHi << 2) | tDst;

  #pragma unroll
  for (unsigned int k = 0; k < 4u; ++k) {
    const unsigned int qSend = (iSrc + k) & 3u;
    const float sLo = (qSend == 0u) ? d0 : ((qSend == 1u) ? d1 : ((qSend == 2u) ? d4 : d5));
    const float sHi = (qSend == 0u) ? d2 : ((qSend == 1u) ? d3 : ((qSend == 2u) ? d6 : d7));
    const unsigned int iRecv = (qDst - k) & 3u;
    const unsigned int sLane = (iRecv << 3) | baseS;
    const float vLo = __shfl_sync(mask, sLo, sLane);
    const float vHi = __shfl_sync(mask, sHi, sLane);
    if (iRecv == 0u)      { c.f[0] += vLo; c.f[4] += vHi; }
    else if (iRecv == 1u) { c.f[1] += vLo; c.f[5] += vHi; }
    else if (iRecv == 2u) { c.f[2] += vLo; c.f[6] += vHi; }
    else                  { c.f[3] += vLo; c.f[7] += vHi; }
  }
  return c;
}

#endif
