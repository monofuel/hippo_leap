#ifndef HIPPO_LEAP_WMMA_DEV_HELPERS_HPP
#define HIPPO_LEAP_WMMA_DEV_HELPERS_HPP

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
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

static __device__ __forceinline__ unsigned long long wmmaPackBf16x4Dev(float a, float b, float c, float d) {
  unsigned int ua = __float_as_uint(a);
  unsigned int ub = __float_as_uint(b);
  unsigned int uc = __float_as_uint(c);
  unsigned int ud = __float_as_uint(d);
  unsigned long long b0 = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
  unsigned long long b1 = (ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16;
  unsigned long long b2 = (uc + 0x7FFFu + ((uc >> 16) & 1u)) >> 16;
  unsigned long long b3 = (ud + 0x7FFFu + ((ud >> 16) & 1u)) >> 16;
  return b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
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

#ifdef __CUDACC__
static __device__ __forceinline__ uint4 wmmaCudaLoad16BSafe(const void* src) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  uint4 v;
  if (__builtin_expect((addr & 15u) == 0u, 1)) {
    asm volatile("ld.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src));
  } else if (__builtin_expect((addr & 7u) == 0u, 1)) {
    unsigned long long w0, w1;
    asm volatile("ld.u64 %0, [%2];\n\t"
                 "ld.u64 %1, [%2+8];"
                 : "=&l"(w0), "=l"(w1) : "l"(src));
    v = make_uint4((unsigned int)w0, (unsigned int)(w0 >> 32), (unsigned int)w1, (unsigned int)(w1 >> 32));
  } else if (__builtin_expect((addr & 3u) == 0u, 1)) {
    asm volatile("ld.u32 %0, [%4];\n\t"
                 "ld.u32 %1, [%4+4];\n\t"
                 "ld.u32 %2, [%4+8];\n\t"
                 "ld.u32 %3, [%4+12];"
                 : "=&r"(v.x), "=&r"(v.y), "=&r"(v.z), "=r"(v.w) : "l"(src));
  } else {
    unsigned short h0, h1, h2, h3, h4, h5, h6, h7;
    asm volatile("ld.u16 %0, [%8];\n\t"   "ld.u16 %1, [%8+2];\n\t"
                 "ld.u16 %2, [%8+4];\n\t" "ld.u16 %3, [%8+6];\n\t"
                 "ld.u16 %4, [%8+8];\n\t" "ld.u16 %5, [%8+10];\n\t"
                 "ld.u16 %6, [%8+12];\n\t""ld.u16 %7, [%8+14];"
                 : "=&h"(h0), "=&h"(h1), "=&h"(h2), "=&h"(h3),
                   "=&h"(h4), "=&h"(h5), "=&h"(h6), "=h"(h7) : "l"(src));
    v = make_uint4((unsigned int)h0 | ((unsigned int)h1 << 16),
                   (unsigned int)h2 | ((unsigned int)h3 << 16),
                   (unsigned int)h4 | ((unsigned int)h5 << 16),
                   (unsigned int)h6 | ((unsigned int)h7 << 16));
  }
  return v;
}

static __device__ __forceinline__ void wmmaCudaStore16BSafe(void* dst, uint4 v) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  if (__builtin_expect((addr & 15u) == 0u, 1)) {
    asm volatile("st.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  } else if (__builtin_expect((addr & 7u) == 0u, 1)) {
    unsigned long long w0 = (unsigned long long)v.x | ((unsigned long long)v.y << 32);
    unsigned long long w1 = (unsigned long long)v.z | ((unsigned long long)v.w << 32);
    asm volatile("st.u64 [%0], %1;\n\t"
                 "st.u64 [%0+8], %2;"
                 :: "l"(dst), "l"(w0), "l"(w1) : "memory");
  } else if (__builtin_expect((addr & 3u) == 0u, 1)) {
    asm volatile("st.u32 [%0], %1;\n\t"
                 "st.u32 [%0+4], %2;\n\t"
                 "st.u32 [%0+8], %3;\n\t"
                 "st.u32 [%0+12], %4;"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  } else {
    unsigned short h0 = (unsigned short)v.x, h1 = (unsigned short)(v.x >> 16);
    unsigned short h2 = (unsigned short)v.y, h3 = (unsigned short)(v.y >> 16);
    unsigned short h4 = (unsigned short)v.z, h5 = (unsigned short)(v.z >> 16);
    unsigned short h6 = (unsigned short)v.w, h7 = (unsigned short)(v.w >> 16);
    asm volatile("st.u16 [%0], %1;\n\t"   "st.u16 [%0+2], %2;\n\t"
                 "st.u16 [%0+4], %3;\n\t" "st.u16 [%0+6], %4;\n\t"
                 "st.u16 [%0+8], %5;\n\t" "st.u16 [%0+10], %6;\n\t"
                 "st.u16 [%0+12], %7;\n\t""st.u16 [%0+14], %8;"
                 :: "l"(dst), "h"(h0), "h"(h1), "h"(h2), "h"(h3),
                    "h"(h4), "h"(h5), "h"(h6), "h"(h7) : "memory");
  }
}
#endif

static __device__ __forceinline__ void wmmaLoad32BOutDev(WmmaX32Dev* dst, const unsigned short* src, int valid) {
  if (valid) {
#ifdef __CUDACC__
    dst->a = wmmaCudaLoad16BSafe(src);
    dst->b = wmmaCudaLoad16BSafe(src + 8);
#else
    const uint4* s = (const uint4*)src;
    dst->a = s[0];
    dst->b = s[1];
#endif
  } else {
    dst->a = make_uint4(0, 0, 0, 0);
    dst->b = make_uint4(0, 0, 0, 0);
  }
}

static __device__ __forceinline__ void wmmaStore32BToLdsDev(unsigned short* dst, const WmmaX32Dev* v) {
#ifdef __CUDACC__
  wmmaCudaStore16BSafe(dst, v->a);
  wmmaCudaStore16BSafe(dst + 8, v->b);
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
#ifdef __CUDACC__
    dst->a = wmmaCudaLoad16BSafe(src);
#else
    dst->a = *(const uint4*)src;
#endif
  } else {
    dst->a = make_uint4(0, 0, 0, 0);
  }
}

static __device__ __forceinline__ void wmmaStore16BToLdsDev(unsigned short* dst, const WmmaX16Dev* v) {
#ifdef __CUDACC__
  wmmaCudaStore16BSafe(dst, v->a);
#else
  unsigned long long* d = (unsigned long long*)dst;
  d[0] = ((unsigned long long)v->a.x) | (((unsigned long long)v->a.y) << 32);
  d[1] = ((unsigned long long)v->a.z) | (((unsigned long long)v->a.w) << 32);
#endif
}

static __device__ __forceinline__ void wmmaCopy32BToLdsDev(unsigned short* dst, const unsigned short* src, int valid) {
#ifdef __CUDACC__
  if (valid) {
    wmmaCudaStore16BSafe(dst, wmmaCudaLoad16BSafe(src));
    wmmaCudaStore16BSafe(dst + 8, wmmaCudaLoad16BSafe(src + 8));
  } else {
    uint4 z = make_uint4(0, 0, 0, 0);
    wmmaCudaStore16BSafe(dst, z);
    wmmaCudaStore16BSafe(dst + 8, z);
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
  const unsigned char* sp = reinterpret_cast<const unsigned char*>(src);
  uint4* d = reinterpret_cast<uint4*>(dst);
  d[0] = wmmaCudaLoad16BSafe(sp);
  d[1] = wmmaCudaLoad16BSafe(sp + 16);
#else
  __builtin_memcpy(dst, src, 32);
#endif
}

static __device__ __forceinline__ float wmmaFastExp2fDev(float x) {
#ifdef __CUDACC__
  return exp2f(x);
#else
  return __builtin_amdgcn_exp2f(x);
#endif
}

static __device__ __forceinline__ float wmmaFastSigmoidDev(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float wmmaFastSiluDev(float x) {
  return x / (1.0f + __expf(-x));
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
  uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  if (__builtin_expect((addr & 15u) == 0u, 1)) {
    asm volatile("ld.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(dst->a.x), "=r"(dst->a.y), "=r"(dst->a.z), "=r"(dst->a.w) : "l"(src));
  } else {
    dst->a = wmmaCudaLoad16BSafe(src);
  }
#else
  typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
  u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(src));
  *reinterpret_cast<u32x4*>(dst) = v;
#endif
}

static __device__ __forceinline__ void wmmaStore16BNtDev(unsigned short* dst, unsigned long long lo, unsigned long long hi) {
#ifdef __CUDACC__
  uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  uint4 v = make_uint4(
    static_cast<unsigned int>(lo),
    static_cast<unsigned int>(lo >> 32),
    static_cast<unsigned int>(hi),
    static_cast<unsigned int>(hi >> 32));
  if (__builtin_expect((addr & 15u) == 0u, 1)) {
    asm volatile("st.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  } else {
    wmmaCudaStore16BSafe(dst, v);
  }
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
