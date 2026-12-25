#ifndef HIPPO_LEAP_WMMA_DEV_HELPERS_HPP
#define HIPPO_LEAP_WMMA_DEV_HELPERS_HPP

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#else
#include <hip/hip_fp16.h>
#endif

static __device__ __forceinline__ unsigned int wmmaPackHalf2Dev(float a, float b) {
  union { __half2 h2; unsigned int u; } r;
  r.h2 = __floats2half2_rn(a, b);
  return r.u;
}

static __device__ __forceinline__ unsigned long long wmmaPackHalf4Dev(float a, float b, float c, float d) {
  unsigned long long lo = (unsigned long long)wmmaPackHalf2Dev(a, b);
  unsigned long long hi = (unsigned long long)wmmaPackHalf2Dev(c, d);
  return lo | (hi << 32);
}

static __device__ __forceinline__ void wmmaStoreF32x4Dev(float* p, float a, float b, float c, float d) {
#ifdef __CUDACC__
  uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (__builtin_expect((addr & 15u) == 0u, 1)) {
    asm volatile("st.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
  } else {
    asm volatile("st.f32 [%0], %1;\n\t"
                 "st.f32 [%0+4], %2;\n\t"
                 "st.f32 [%0+8], %3;\n\t"
                 "st.f32 [%0+12], %4;" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
  }
#else
  float4 v;
  v.x = a;
  v.y = b;
  v.z = c;
  v.w = d;
  *reinterpret_cast<float4*>(p) = v;
#endif
}

static __device__ __forceinline__ unsigned int wmmaPackBf16PairDev(float a, float b) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  union { __nv_bfloat162 b2; unsigned int u; } lo;
  lo.b2 = __floats2bfloat162_rn(a, b);
  return lo.u;
#else
  unsigned int ua = __float_as_uint(a);
  unsigned int ub = __float_as_uint(b);
  unsigned int b0 = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
  unsigned int b1 = (ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16;
  return b0 | (b1 << 16);
#endif
}

static __device__ __forceinline__ unsigned long long wmmaPackBf16x4Dev(float a, float b, float c, float d) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  union { __nv_bfloat162 b2; unsigned int u; } lo, hi;
  lo.b2 = __floats2bfloat162_rn(a, b);
  hi.b2 = __floats2bfloat162_rn(c, d);
  return static_cast<unsigned long long>(lo.u) | (static_cast<unsigned long long>(hi.u) << 32);
#else
  unsigned int ua = __float_as_uint(a);
  unsigned int ub = __float_as_uint(b);
  unsigned int uc = __float_as_uint(c);
  unsigned int ud = __float_as_uint(d);
  unsigned long long b0 = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
  unsigned long long b1 = (ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16;
  unsigned long long b2 = (uc + 0x7FFFu + ((uc >> 16) & 1u)) >> 16;
  unsigned long long b3 = (ud + 0x7FFFu + ((ud >> 16) & 1u)) >> 16;
  return b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
#endif
}

static __device__ __forceinline__ float wmmaBf16ToF32Dev(unsigned short h) {
  return __uint_as_float(((unsigned int)h) << 16);
}

struct WmmaX32Dev {
  uint4 a;
  uint4 b;
};

struct WmmaX16Dev {
  uint4 a;
};

static __device__ __forceinline__ void wmmaLoad32BOutDev(WmmaX32Dev* dst, const unsigned short* src, int valid) {
  if (valid) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    dst->a = s[0];
    dst->b = s[1];
  } else {
    dst->a = make_uint4(0, 0, 0, 0);
    dst->b = make_uint4(0, 0, 0, 0);
  }
}

static __device__ __forceinline__ void wmmaStore32BToLdsPairDev(
    unsigned short* dst0, unsigned short* dst1, const WmmaX32Dev* v) {
#ifdef __CUDACC__
  *reinterpret_cast<uint4*>(dst0) = v->a;
  *reinterpret_cast<uint4*>(dst1) = v->b;
#else
  unsigned long long* d0 = (unsigned long long*)dst0;
  unsigned long long* d1 = (unsigned long long*)dst1;
  d0[0] = ((unsigned long long)v->a.x) | (((unsigned long long)v->a.y) << 32);
  d0[1] = ((unsigned long long)v->a.z) | (((unsigned long long)v->a.w) << 32);
  d1[0] = ((unsigned long long)v->b.x) | (((unsigned long long)v->b.y) << 32);
  d1[1] = ((unsigned long long)v->b.z) | (((unsigned long long)v->b.w) << 32);
#endif
}

static __device__ __forceinline__ void wmmaStore32BToLdsDev(unsigned short* dst, const WmmaX32Dev* v) {
#ifdef __CUDACC__
  uint4* d = reinterpret_cast<uint4*>(dst);
  d[0] = v->a;
  d[1] = v->b;
#else
  unsigned long long* d = (unsigned long long*)dst;
  d[0] = ((unsigned long long)v->a.x) | (((unsigned long long)v->a.y) << 32);
  d[1] = ((unsigned long long)v->a.z) | (((unsigned long long)v->a.w) << 32);
  d[2] = ((unsigned long long)v->b.x) | (((unsigned long long)v->b.y) << 32);
  d[3] = ((unsigned long long)v->b.z) | (((unsigned long long)v->b.w) << 32);
#endif
}

static __device__ __forceinline__ void wmmaLoad16BOutDev(WmmaX16Dev* dst, const unsigned short* src, int valid) {
  if (valid) {
    dst->a = *reinterpret_cast<const uint4*>(src);
  } else {
    dst->a = make_uint4(0, 0, 0, 0);
  }
}

static __device__ __forceinline__ void wmmaStore16BToLdsDev(unsigned short* dst, const WmmaX16Dev* v) {
#ifdef __CUDACC__
  *reinterpret_cast<uint4*>(dst) = v->a;
#else
  unsigned long long* d = (unsigned long long*)dst;
  d[0] = ((unsigned long long)v->a.x) | (((unsigned long long)v->a.y) << 32);
  d[1] = ((unsigned long long)v->a.z) | (((unsigned long long)v->a.w) << 32);
#endif
}

static __device__ __forceinline__ void wmmaCopy32BToLdsDev(unsigned short* dst, const unsigned short* src, int valid) {
#ifdef __CUDACC__
  uint4* d = reinterpret_cast<uint4*>(dst);
  if (valid) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    d[0] = s[0];
    d[1] = s[1];
  } else {
    uint4 z = make_uint4(0, 0, 0, 0);
    d[0] = z;
    d[1] = z;
  }
#else
  unsigned long long* d = (unsigned long long*)dst;
  if (valid) {
    const uint4* s = (const uint4*)src;
    uint4 v0 = s[0];
    uint4 v1 = s[1];
    d[0] = ((unsigned long long)v0.x) | (((unsigned long long)v0.y) << 32);
    d[1] = ((unsigned long long)v0.z) | (((unsigned long long)v0.w) << 32);
    d[2] = ((unsigned long long)v1.x) | (((unsigned long long)v1.y) << 32);
    d[3] = ((unsigned long long)v1.z) | (((unsigned long long)v1.w) << 32);
  } else {
    d[0] = 0ULL;
    d[1] = 0ULL;
    d[2] = 0ULL;
    d[3] = 0ULL;
  }
#endif
}

static __device__ __forceinline__ void wmmaLoadFrag16VecDev(void* dst, const void* src) {
#ifdef __CUDACC__
  const uint4* s = reinterpret_cast<const uint4*>(src);
  uint4* d = reinterpret_cast<uint4*>(dst);
  d[0] = s[0];
  d[1] = s[1];
#else
  __builtin_memcpy(dst, src, 32);
#endif
}

static __device__ __forceinline__ float wmmaFastExp2fDev(float x) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#elif defined(__CUDACC__)
  return exp2f(x);
#else
  return __builtin_amdgcn_exp2f(x);
#endif
}

static __device__ __forceinline__ float wmmaFastSigmoidDev(float x) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  float r;
  float denom = 1.0f + __expf(-x);
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(denom));
  return r;
#else
  return 1.0f / (1.0f + __expf(-x));
#endif
}

static __device__ __forceinline__ float wmmaFastSiluDev(float x) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
  float r;
  float denom = 1.0f + __expf(-x);
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(denom));
  return x * r;
#else
  return x / (1.0f + __expf(-x));
#endif
}

static __device__ __forceinline__ int wmmaWarpAnyDev(int pred) {
#ifdef __CUDACC__
  return __any_sync(0xFFFFFFFFu, pred);
#else
  return __any(pred);
#endif
}

static __device__ __forceinline__ void wmmaLoad16BNtDev(WmmaX16Dev* dst, const unsigned short* src) {
#ifdef __CUDACC__
  dst->a = *reinterpret_cast<const uint4*>(src);
#else
  typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
  u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(src));
  *reinterpret_cast<u32x4*>(dst) = v;
#endif
}

static __device__ __forceinline__ void wmmaStore16BNtDev(unsigned short* dst, unsigned long long lo, unsigned long long hi) {
#ifdef __CUDACC__
  uint4 v = make_uint4(
    static_cast<unsigned int>(lo),
    static_cast<unsigned int>(lo >> 32),
    static_cast<unsigned int>(hi),
    static_cast<unsigned int>(hi >> 32));
  *reinterpret_cast<uint4*>(dst) = v;
#else
  typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
  u32x4 v = {
    static_cast<unsigned int>(lo),
    static_cast<unsigned int>(lo >> 32),
    static_cast<unsigned int>(hi),
    static_cast<unsigned int>(hi >> 32)
  };
  __builtin_nontemporal_store(v, reinterpret_cast<u32x4*>(dst));
#endif
}

static __device__ __forceinline__ float wmmaFdot2Dev(unsigned int a, unsigned int b, float acc) {
#ifdef __CUDACC__
  __half2 ha = *reinterpret_cast<const __half2*>(&a);
  __half2 hb = *reinterpret_cast<const __half2*>(&b);
  float2 fa = __half22float2(ha);
  float2 fb = __half22float2(hb);
  return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, acc));
#else
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  f16x2 va, vb;
  __builtin_memcpy(&va, &a, 4);
  __builtin_memcpy(&vb, &b, 4);
  return __builtin_amdgcn_fdot2(va, vb, acc, false);
#endif
}

static __device__ __forceinline__ float wmmaHalf4DotF32Dev(
    unsigned long long x4, float a0, float a1, float a2, float a3, float acc) {
  unsigned int lo = static_cast<unsigned int>(x4);
  unsigned int hi = static_cast<unsigned int>(x4 >> 32);
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
#ifdef __CUDACC__
  float s0 = fmaf(f0.x, a0, acc);
  float s1 = f0.y * a1;
  s0 = fmaf(f1.x, a2, s0);
  s1 = fmaf(f1.y, a3, s1);
  return s0 + s1;
#else
  return fmaf(f1.y, a3, fmaf(f1.x, a2, fmaf(f0.y, a1, fmaf(f0.x, a0, acc))));
#endif
}

static __device__ __forceinline__ void wmmaUnpackHalf2F32Dev(
    unsigned int a2, float* a0, float* a1) {
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&a2));
  *a0 = f0.x;
  *a1 = f0.y;
}

static __device__ __forceinline__ void wmmaUnpackHalf4F32Dev(
    unsigned long long a4, float* a0, float* a1, float* a2, float* a3) {
  unsigned int lo = static_cast<unsigned int>(a4);
  unsigned int hi = static_cast<unsigned int>(a4 >> 32);
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  *a0 = f0.x;
  *a1 = f0.y;
  *a2 = f1.x;
  *a3 = f1.y;
}

static __device__ __forceinline__ float wmmaHalf4DotHalf4F32Dev(
    unsigned long long a4, unsigned long long x4, float acc) {
  unsigned int alo = static_cast<unsigned int>(a4);
  unsigned int ahi = static_cast<unsigned int>(a4 >> 32);
  unsigned int xlo = static_cast<unsigned int>(x4);
  unsigned int xhi = static_cast<unsigned int>(x4 >> 32);
  float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&alo));
  float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&ahi));
  float2 fx0 = __half22float2(*reinterpret_cast<const __half2*>(&xlo));
  float2 fx1 = __half22float2(*reinterpret_cast<const __half2*>(&xhi));
#ifdef __CUDACC__
  float s0 = fmaf(fx0.x, fa0.x, acc);
  float s1 = fx0.y * fa0.y;
  s0 = fmaf(fx1.x, fa1.x, s0);
  s1 = fmaf(fx1.y, fa1.y, s1);
  return s0 + s1;
#else
  return fmaf(fx1.y, fa1.y, fmaf(fx1.x, fa1.x, fmaf(fx0.y, fa0.y, fmaf(fx0.x, fa0.x, acc))));
#endif
}

static __device__ __forceinline__ void wmmaHalf4FmaBroadcastDev(
    unsigned long long b4, float t, float* a0, float* a1, float* a2, float* a3) {
  unsigned int lo = static_cast<unsigned int>(b4);
  unsigned int hi = static_cast<unsigned int>(b4 >> 32);
  float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  *a0 = fmaf(t, f0.x, *a0);
  *a1 = fmaf(t, f0.y, *a1);
  *a2 = fmaf(t, f1.x, *a2);
  *a3 = fmaf(t, f1.y, *a3);
}

static __device__ __forceinline__ void wmmaLoadU64PairDev(
    const void* src, void* lo, void* hi) {
  uint4 v = *reinterpret_cast<const uint4*>(src);
  *reinterpret_cast<unsigned long long*>(lo) = static_cast<unsigned long long>(v.x) | (static_cast<unsigned long long>(v.y) << 32);
  *reinterpret_cast<unsigned long long*>(hi) = static_cast<unsigned long long>(v.z) | (static_cast<unsigned long long>(v.w) << 32);
}

static __device__ __forceinline__ unsigned int wmmaPermB32Dev(unsigned int hi, unsigned int lo, unsigned int sel) {
#ifdef __CUDACC__
  // Convert AMD v_perm_b32 byte-lane selector (e.g. 0x05040100) to CUDA __byte_perm nibble selector (0x5410).
  unsigned int s = (sel & 0xFu) | ((sel >> 4) & 0xF0u) | ((sel >> 8) & 0xF00u) | ((sel >> 12) & 0xF000u);
  return __byte_perm(lo, hi, s);
#else
  return __builtin_amdgcn_perm(hi, lo, sel);
#endif
}

static __device__ __forceinline__ unsigned int wmmaPackSameHalf2Dev(float v) {
  union { __half2 h2; unsigned int u; } r;
  r.h2 = __float2half2_rn(v);
  return r.u;
}

static __device__ __forceinline__ unsigned int wmmaUnpackQ4Half2Dev(unsigned int bits02, unsigned int dsH2, unsigned int mdH2) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 530)
  float2 ds = __half22float2(*reinterpret_cast<__half2*>(&dsH2));
  float2 md = __half22float2(*reinterpret_cast<__half2*>(&mdH2));
  float q0 = static_cast<float>(bits02 & 0xFFFFu);
  float q1 = static_cast<float>(bits02 >> 16);
  __half2 w = __floats2half2_rn(fmaf(q0, ds.x, md.x), fmaf(q1, ds.y, md.y));
  return *reinterpret_cast<unsigned int*>(&w);
#else
  unsigned int b1024 = 0x64006400u;
  unsigned int hBits = bits02 | b1024;
  __half2 h = *reinterpret_cast<__half2*>(&hBits);
  __half2 bias = *reinterpret_cast<__half2*>(&b1024);
  __half2 ds = *reinterpret_cast<__half2*>(&dsH2);
  __half2 md = *reinterpret_cast<__half2*>(&mdH2);
  __half2 w = __hfma2(__hsub2(h, bias), ds, md);
  return *reinterpret_cast<unsigned int*>(&w);
#endif
}

static __device__ __forceinline__ unsigned int wmmaUnpackQ6Sub32Half2Dev(unsigned int bits02) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 530)
  float q0 = static_cast<float>(bits02 & 0xFFFFu) - 32.0f;
  float q1 = static_cast<float>(bits02 >> 16) - 32.0f;
  __half2 q = __floats2half2_rn(q0, q1);
  return *reinterpret_cast<unsigned int*>(&q);
#else
  unsigned int b1024 = 0x64006400u;
  unsigned int b1056 = 0x64206420u;
  unsigned int hBits = bits02 | b1024;
  __half2 h = *reinterpret_cast<__half2*>(&hBits);
  __half2 bias = *reinterpret_cast<__half2*>(&b1056);
  __half2 q = __hsub2(h, bias);
  return *reinterpret_cast<unsigned int*>(&q);
#endif
}

// Fast FP16 bit-trick unpack of 4 Q4_K bytes -> two uint64 (4x FP16 lo nibbles, 4x FP16 hi nibbles).
static __device__ __forceinline__ void wmmaUnpackQ4LoHi4U64Dev(
    unsigned int q4w, unsigned int ds0H2, unsigned int md0H2,
    unsigned int ds1H2, unsigned int md1H2,
    void* outLo, void* outHi) {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 530)
  unsigned int lo01 = (q4w & 0x0000000Fu) | ((q4w & 0x00000F00u) << 8);
  unsigned int lo23 = ((q4w >> 16) & 0x0000000Fu) | ((q4w >> 8) & 0x000F0000u);
  unsigned int hi01 = ((q4w >> 4) & 0x0000000Fu) | ((q4w & 0x0000F000u) << 4);
  unsigned int hi23 = ((q4w >> 20) & 0x0000000Fu) | ((q4w >> 12) & 0x000F0000u);
  unsigned int rLo01 = wmmaUnpackQ4Half2Dev(lo01, ds0H2, md0H2);
  unsigned int rLo23 = wmmaUnpackQ4Half2Dev(lo23, ds0H2, md0H2);
  unsigned int rHi01 = wmmaUnpackQ4Half2Dev(hi01, ds1H2, md1H2);
  unsigned int rHi23 = wmmaUnpackQ4Half2Dev(hi23, ds1H2, md1H2);
#else
  unsigned int lo4b = q4w & 0x0F0F0F0Fu;
  unsigned int hi4b = (q4w >> 4) & 0x0F0F0F0Fu;
#ifdef __CUDACC__
  unsigned int hLo01 = __byte_perm(lo4b, 0x00006400u, 0x5150u);
  unsigned int hLo23 = __byte_perm(lo4b, 0x00006400u, 0x5352u);
  unsigned int hHi01 = __byte_perm(hi4b, 0x00006400u, 0x5150u);
  unsigned int hHi23 = __byte_perm(hi4b, 0x00006400u, 0x5352u);
#else
  unsigned int hLo01 = __builtin_amdgcn_perm(0x00006400u, lo4b, 0x05010500u);
  unsigned int hLo23 = __builtin_amdgcn_perm(0x00006400u, lo4b, 0x05030502u);
  unsigned int hHi01 = __builtin_amdgcn_perm(0x00006400u, hi4b, 0x05010500u);
  unsigned int hHi23 = __builtin_amdgcn_perm(0x00006400u, hi4b, 0x05030502u);
#endif
  unsigned int b1024 = 0x64006400u;
  __half2 bias = *reinterpret_cast<__half2*>(&b1024);
  __half2 ds0 = *reinterpret_cast<__half2*>(&ds0H2);
  __half2 md0 = *reinterpret_cast<__half2*>(&md0H2);
  __half2 ds1 = *reinterpret_cast<__half2*>(&ds1H2);
  __half2 md1 = *reinterpret_cast<__half2*>(&md1H2);
  __half2 wLo01 = __hfma2(__hsub2(*reinterpret_cast<__half2*>(&hLo01), bias), ds0, md0);
  __half2 wLo23 = __hfma2(__hsub2(*reinterpret_cast<__half2*>(&hLo23), bias), ds0, md0);
  __half2 wHi01 = __hfma2(__hsub2(*reinterpret_cast<__half2*>(&hHi01), bias), ds1, md1);
  __half2 wHi23 = __hfma2(__hsub2(*reinterpret_cast<__half2*>(&hHi23), bias), ds1, md1);
  unsigned int rLo01 = *reinterpret_cast<unsigned int*>(&wLo01);
  unsigned int rLo23 = *reinterpret_cast<unsigned int*>(&wLo23);
  unsigned int rHi01 = *reinterpret_cast<unsigned int*>(&wHi01);
  unsigned int rHi23 = *reinterpret_cast<unsigned int*>(&wHi23);
#endif
  *reinterpret_cast<unsigned long long*>(outLo) = static_cast<unsigned long long>(rLo01) | (static_cast<unsigned long long>(rLo23) << 32);
  *reinterpret_cast<unsigned long long*>(outHi) = static_cast<unsigned long long>(rHi01) | (static_cast<unsigned long long>(rHi23) << 32);
}

// Fast FP16 bit-trick unpack of 4 Q6_K quants -> uint64 (4x FP16).
static __device__ __forceinline__ unsigned long long wmmaUnpackQ6Half4U64Dev(
    unsigned int qlw, unsigned int qhw, unsigned int qlSh, unsigned int qhSh, unsigned int scH2) {
  unsigned int q4b = ((qlw >> qlSh) & 0x0F0F0F0Fu) | (((qhw >> qhSh) & 0x03030303u) << 4);
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 530)
  unsigned int p01 = (q4b & 0x000000FFu) | ((q4b & 0x0000FF00u) << 8);
  unsigned int p23 = ((q4b >> 16) & 0x000000FFu) | ((q4b >> 8) & 0x00FF0000u);
  unsigned int q01 = wmmaUnpackQ6Sub32Half2Dev(p01);
  unsigned int q23 = wmmaUnpackQ6Sub32Half2Dev(p23);
  float2 sc = __half22float2(*reinterpret_cast<__half2*>(&scH2));
  float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&q01));
  float2 f23 = __half22float2(*reinterpret_cast<__half2*>(&q23));
  __half2 r01h = __floats2half2_rn(f01.x * sc.x, f01.y * sc.y);
  __half2 r23h = __floats2half2_rn(f23.x * sc.x, f23.y * sc.y);
  unsigned int r01 = *reinterpret_cast<unsigned int*>(&r01h);
  unsigned int r23 = *reinterpret_cast<unsigned int*>(&r23h);
#else
#ifdef __CUDACC__
  unsigned int h01 = __byte_perm(q4b, 0x00006400u, 0x5150u);
  unsigned int h23 = __byte_perm(q4b, 0x00006400u, 0x5352u);
#else
  unsigned int h01 = __builtin_amdgcn_perm(0x00006400u, q4b, 0x05010500u);
  unsigned int h23 = __builtin_amdgcn_perm(0x00006400u, q4b, 0x05030502u);
#endif
  unsigned int b1056 = 0x64206420u;
  __half2 bias = *reinterpret_cast<__half2*>(&b1056);
  __half2 sc = *reinterpret_cast<__half2*>(&scH2);
  __half2 r01h = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&h01), bias), sc);
  __half2 r23h = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&h23), bias), sc);
  unsigned int r01 = *reinterpret_cast<unsigned int*>(&r01h);
  unsigned int r23 = *reinterpret_cast<unsigned int*>(&r23h);
#endif
  return static_cast<unsigned long long>(r01) | (static_cast<unsigned long long>(r23) << 32);
}

// Fast FP16 bit-trick unpack of 4 Q5_K bytes -> two uint64 (4x FP16 lo quants, 4x FP16 hi quants).
static __device__ __forceinline__ void wmmaUnpackQ5LoHi4U64Dev(
    unsigned int q4w, unsigned int qh4w, unsigned int hShLo, unsigned int hShHi,
    unsigned int ds0H2, unsigned int md0H2,
    unsigned int ds1H2, unsigned int md1H2,
    void* outLo, void* outHi) {
  unsigned int bLo = (q4w & 0x0F0F0F0Fu) | (((qh4w >> hShLo) & 0x01010101u) << 4);
  unsigned int bHi = ((q4w >> 4) & 0x0F0F0F0Fu) | (((qh4w >> hShHi) & 0x01010101u) << 4);
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 530)
  unsigned int lo01 = (bLo & 0x000000FFu) | ((bLo & 0x0000FF00u) << 8);
  unsigned int lo23 = ((bLo >> 16) & 0x000000FFu) | ((bLo >> 8) & 0x00FF0000u);
  unsigned int hi01 = (bHi & 0x000000FFu) | ((bHi & 0x0000FF00u) << 8);
  unsigned int hi23 = ((bHi >> 16) & 0x000000FFu) | ((bHi >> 8) & 0x00FF0000u);
  unsigned int rLo01 = wmmaUnpackQ4Half2Dev(lo01, ds0H2, md0H2);
  unsigned int rLo23 = wmmaUnpackQ4Half2Dev(lo23, ds0H2, md0H2);
  unsigned int rHi01 = wmmaUnpackQ4Half2Dev(hi01, ds1H2, md1H2);
  unsigned int rHi23 = wmmaUnpackQ4Half2Dev(hi23, ds1H2, md1H2);
#else
#ifdef __CUDACC__
  unsigned int hLo01 = __byte_perm(bLo, 0x00006400u, 0x5150u);
  unsigned int hLo23 = __byte_perm(bLo, 0x00006400u, 0x5352u);
  unsigned int hHi01 = __byte_perm(bHi, 0x00006400u, 0x5150u);
  unsigned int hHi23 = __byte_perm(bHi, 0x00006400u, 0x5352u);
#else
  unsigned int hLo01 = __builtin_amdgcn_perm(0x00006400u, bLo, 0x05010500u);
  unsigned int hLo23 = __builtin_amdgcn_perm(0x00006400u, bLo, 0x05030502u);
  unsigned int hHi01 = __builtin_amdgcn_perm(0x00006400u, bHi, 0x05010500u);
  unsigned int hHi23 = __builtin_amdgcn_perm(0x00006400u, bHi, 0x05030502u);
#endif
  unsigned int b1024 = 0x64006400u;
  __half2 bias = *reinterpret_cast<__half2*>(&b1024);
  __half2 ds0 = *reinterpret_cast<__half2*>(&ds0H2);
  __half2 md0 = *reinterpret_cast<__half2*>(&md0H2);
  __half2 ds1 = *reinterpret_cast<__half2*>(&ds1H2);
  __half2 md1 = *reinterpret_cast<__half2*>(&md1H2);
  __half2 wLo01 = __hfma2(__hsub2(*reinterpret_cast<__half2*>(&hLo01), bias), ds0, md0);
  __half2 wLo23 = __hfma2(__hsub2(*reinterpret_cast<__half2*>(&hLo23), bias), ds0, md0);
  __half2 wHi01 = __hfma2(__hsub2(*reinterpret_cast<__half2*>(&hHi01), bias), ds1, md1);
  __half2 wHi23 = __hfma2(__hsub2(*reinterpret_cast<__half2*>(&hHi23), bias), ds1, md1);
  unsigned int rLo01 = *reinterpret_cast<unsigned int*>(&wLo01);
  unsigned int rLo23 = *reinterpret_cast<unsigned int*>(&wLo23);
  unsigned int rHi01 = *reinterpret_cast<unsigned int*>(&wHi01);
  unsigned int rHi23 = *reinterpret_cast<unsigned int*>(&wHi23);
#endif
  *reinterpret_cast<unsigned long long*>(outLo) = static_cast<unsigned long long>(rLo01) | (static_cast<unsigned long long>(rLo23) << 32);
  *reinterpret_cast<unsigned long long*>(outHi) = static_cast<unsigned long long>(rHi01) | (static_cast<unsigned long long>(rHi23) << 32);
}

// Fast FP16 bit-trick unpack of 4 signed int8 Q8_0 quants -> uint64 (4x FP16).
static __device__ __forceinline__ unsigned long long wmmaUnpackQ8Half4U64Dev(
    unsigned int q4w, unsigned int dH2) {
  unsigned int u4b = q4w ^ 0x80808080u;
#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 530)
  float2 sc = __half22float2(*reinterpret_cast<__half2*>(&dH2));
  float q0 = static_cast<float>(static_cast<int>(u4b & 0xFFu) - 128);
  float q1 = static_cast<float>(static_cast<int>((u4b >> 8) & 0xFFu) - 128);
  float q2 = static_cast<float>(static_cast<int>((u4b >> 16) & 0xFFu) - 128);
  float q3 = static_cast<float>(static_cast<int>((u4b >> 24) & 0xFFu) - 128);
  __half2 r01h = __floats2half2_rn(q0 * sc.x, q1 * sc.y);
  __half2 r23h = __floats2half2_rn(q2 * sc.x, q3 * sc.y);
  unsigned int r01 = *reinterpret_cast<unsigned int*>(&r01h);
  unsigned int r23 = *reinterpret_cast<unsigned int*>(&r23h);
#else
#ifdef __CUDACC__
  unsigned int h01 = __byte_perm(u4b, 0x00006400u, 0x5150u);
  unsigned int h23 = __byte_perm(u4b, 0x00006400u, 0x5352u);
#else
  unsigned int h01 = __builtin_amdgcn_perm(0x00006400u, u4b, 0x05010500u);
  unsigned int h23 = __builtin_amdgcn_perm(0x00006400u, u4b, 0x05030502u);
#endif
  unsigned int b1152 = 0x64806480u;
  __half2 bias = *reinterpret_cast<__half2*>(&b1152);
  __half2 sc = *reinterpret_cast<__half2*>(&dH2);
  __half2 r01h = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&h01), bias), sc);
  __half2 r23h = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&h23), bias), sc);
  unsigned int r01 = *reinterpret_cast<unsigned int*>(&r01h);
  unsigned int r23 = *reinterpret_cast<unsigned int*>(&r23h);
#endif
  return static_cast<unsigned long long>(r01) | (static_cast<unsigned long long>(r23) << 32);
}

static __device__ __forceinline__ float wmmaDsSwizzleXor16F32Dev(float v) {
#ifdef __CUDACC__
  return __shfl_xor_sync(0xFFFFFFFFu, v, 16);
#else
  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
#endif
}

static __device__ __forceinline__ float wmmaWarpAllReduceSumSwizzleDev(float v) {
#ifdef __CUDACC__
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
#else
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F));
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F));
  return v;
#endif
}

static __device__ __forceinline__ void wmmaAtomicAddF32Dev(float* p, float v) {
#ifdef __CUDACC__
  atomicAdd(p, v);
#else
  unsafeAtomicAdd(p, v);
#endif
}

static __device__ __forceinline__ void wmmaSchedBarrierDev() {
#ifndef __CUDACC__
  __builtin_amdgcn_sched_barrier(0);
#endif
}

static __device__ __forceinline__ void draftUnpackQ3ToFrag16Dev(void* fragPtr, unsigned int a, unsigned int b, unsigned short dBits) {
  unsigned int dPair = (unsigned int)dBits | ((unsigned int)dBits << 16);
  __half2 scale = *reinterpret_cast<__half2*>(&dPair);
  unsigned int b515 = 0x60076007u;
  __half2 bias = *reinterpret_cast<__half2*>(&b515);
  unsigned int* dst = reinterpret_cast<unsigned int*>(fragPtr);
  unsigned int bPair = (b & 0xFFu) | ((b << 8) & 0xFFFF0000u);
  #define UNPACK_DR3(val, idx) do { \
    unsigned int bits = (((val) & 0x00070007u) << 1) | 0x60006000u; \
    __half2 h = *reinterpret_cast<__half2*>(&bits); \
    __half2 r = __hmul2(__hsub2(h, bias), scale); \
    dst[idx] = *reinterpret_cast<unsigned int*>(&r); \
  } while(0)
  UNPACK_DR3(a, 0);
  UNPACK_DR3(a >> 3, 1);
  UNPACK_DR3(a >> 6, 2);
  UNPACK_DR3(a >> 9, 3);
  UNPACK_DR3(a >> 12, 4);
  UNPACK_DR3(bPair, 5);
  UNPACK_DR3(bPair >> 3, 6);
  unsigned int p7 = ((bPair >> 6) & 0x00030003u) | ((a >> 13) & 0x00040004u);
  UNPACK_DR3(p7, 7);
  #undef UNPACK_DR3
}

static __device__ __forceinline__ void draftUnpackQ2ToFrag16Dev(void* fragPtr, unsigned int a, unsigned short dBits) {
  unsigned int dPair = (unsigned int)dBits | ((unsigned int)dBits << 16);
  __half2 scale = *reinterpret_cast<__half2*>(&dPair);
  unsigned int b513 = 0x60036003u;
  __half2 bias = *reinterpret_cast<__half2*>(&b513);
  unsigned int* dst = reinterpret_cast<unsigned int*>(fragPtr);
  #define UNPACK_DR2(val, idx) do { \
    unsigned int bits = (((val) & 0x00030003u) << 1) | 0x60006000u; \
    __half2 h = *reinterpret_cast<__half2*>(&bits); \
    __half2 r = __hmul2(__hsub2(h, bias), scale); \
    dst[idx] = *reinterpret_cast<unsigned int*>(&r); \
  } while(0)
  UNPACK_DR2(a, 0);
  UNPACK_DR2(a >> 2, 1);
  UNPACK_DR2(a >> 4, 2);
  UNPACK_DR2(a >> 6, 3);
  UNPACK_DR2(a >> 8, 4);
  UNPACK_DR2(a >> 10, 5);
  UNPACK_DR2(a >> 12, 6);
  UNPACK_DR2(a >> 14, 7);
  #undef UNPACK_DR2
}

static __device__ __forceinline__ void draftUnpackQ4ToFrag16Dev(void* fragPtr, unsigned int a, unsigned int b, unsigned short dBits) {
  unsigned int dPair = (unsigned int)dBits | ((unsigned int)dBits << 16);
  __half2 scale = *reinterpret_cast<__half2*>(&dPair);
  unsigned int b519 = 0x600F600Fu;
  __half2 bias = *reinterpret_cast<__half2*>(&b519);
  unsigned int* dst = reinterpret_cast<unsigned int*>(fragPtr);
  #define UNPACK_DR4(val, idx) do { \
    unsigned int bits = (((val) & 0x000F000Fu) << 1) | 0x60006000u; \
    __half2 h = *reinterpret_cast<__half2*>(&bits); \
    __half2 r = __hmul2(__hsub2(h, bias), scale); \
    dst[idx] = *reinterpret_cast<unsigned int*>(&r); \
  } while(0)
  UNPACK_DR4(a, 0);
  UNPACK_DR4(a >> 4, 1);
  UNPACK_DR4(a >> 8, 2);
  UNPACK_DR4(a >> 12, 3);
  UNPACK_DR4(b, 4);
  UNPACK_DR4(b >> 4, 5);
  UNPACK_DR4(b >> 8, 6);
  UNPACK_DR4(b >> 12, 7);
  #undef UNPACK_DR4
}

#endif
