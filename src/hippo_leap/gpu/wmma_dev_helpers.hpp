#ifndef HIPPO_LEAP_WMMA_DEV_HELPERS_HPP
#define HIPPO_LEAP_WMMA_DEV_HELPERS_HPP

#include <hip/hip_fp16.h>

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
  float4 v;
  v.x = a;
  v.y = b;
  v.z = c;
  v.w = d;
  *reinterpret_cast<float4*>(p) = v;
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

static __device__ __forceinline__ void wmmaLoad32BOutDev(WmmaX32Dev* dst, const unsigned short* src, int valid) {
  if (valid) {
    const uint4* s = (const uint4*)src;
    dst->a = s[0];
    dst->b = s[1];
  } else {
    dst->a = make_uint4(0, 0, 0, 0);
    dst->b = make_uint4(0, 0, 0, 0);
  }
}

static __device__ __forceinline__ void wmmaStore32BToLdsDev(unsigned short* dst, const WmmaX32Dev* v) {
  unsigned long long* d = (unsigned long long*)dst;
  d[0] = ((unsigned long long)v->a.x) | (((unsigned long long)v->a.y) << 32);
  d[1] = ((unsigned long long)v->a.z) | (((unsigned long long)v->a.w) << 32);
  d[2] = ((unsigned long long)v->b.x) | (((unsigned long long)v->b.y) << 32);
  d[3] = ((unsigned long long)v->b.z) | (((unsigned long long)v->b.w) << 32);
}

static __device__ __forceinline__ void wmmaLoad16BOutDev(WmmaX16Dev* dst, const unsigned short* src, int valid) {
  if (valid) {
    dst->a = *(const uint4*)src;
  } else {
    dst->a = make_uint4(0, 0, 0, 0);
  }
}

static __device__ __forceinline__ void wmmaStore16BToLdsDev(unsigned short* dst, const WmmaX16Dev* v) {
  unsigned long long* d = (unsigned long long*)dst;
  d[0] = ((unsigned long long)v->a.x) | (((unsigned long long)v->a.y) << 32);
  d[1] = ((unsigned long long)v->a.z) | (((unsigned long long)v->a.w) << 32);
}

static __device__ __forceinline__ void wmmaCopy32BToLdsDev(unsigned short* dst, const unsigned short* src, int valid) {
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
}

static __device__ __forceinline__ float wmmaFastSigmoidDev(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float wmmaFastSiluDev(float x) {
  return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ int wmmaWarpAnyDev(int pred) {
  return __any(pred);
}

static __device__ __forceinline__ void wmmaLoad16BNtDev(WmmaX16Dev* dst, const unsigned short* src) {
  typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
  u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(src));
  *reinterpret_cast<u32x4*>(dst) = v;
}

static __device__ __forceinline__ void wmmaStore16BNtDev(unsigned short* dst, unsigned long long lo, unsigned long long hi) {
  typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
  u32x4 v = {
    static_cast<unsigned int>(lo),
    static_cast<unsigned int>(lo >> 32),
    static_cast<unsigned int>(hi),
    static_cast<unsigned int>(hi >> 32)
  };
  __builtin_nontemporal_store(v, reinterpret_cast<u32x4*>(dst));
}

static __device__ __forceinline__ float wmmaFdot2Dev(unsigned int a, unsigned int b, float acc) {
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  f16x2 va, vb;
  __builtin_memcpy(&va, &a, 4);
  __builtin_memcpy(&vb, &b, 4);
  return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

static __device__ __forceinline__ unsigned int wmmaPermB32Dev(unsigned int hi, unsigned int lo, unsigned int sel) {
  return __builtin_amdgcn_perm(hi, lo, sel);
}

static __device__ __forceinline__ unsigned int wmmaPackSameHalf2Dev(float v) {
  union { __half2 h2; unsigned int u; } r;
  r.h2 = __float2half2_rn(v);
  return r.u;
}

static __device__ __forceinline__ unsigned int wmmaUnpackQ4Half2Dev(unsigned int bits02, unsigned int dsH2, unsigned int mdH2) {
  unsigned int b1024 = 0x64006400u;
  unsigned int hBits = bits02 | b1024;
  __half2 h = *reinterpret_cast<__half2*>(&hBits);
  __half2 bias = *reinterpret_cast<__half2*>(&b1024);
  __half2 ds = *reinterpret_cast<__half2*>(&dsH2);
  __half2 md = *reinterpret_cast<__half2*>(&mdH2);
  __half2 w = __hfma2(__hsub2(h, bias), ds, md);
  return *reinterpret_cast<unsigned int*>(&w);
}

static __device__ __forceinline__ unsigned int wmmaUnpackQ6Sub32Half2Dev(unsigned int bits02) {
  unsigned int b1024 = 0x64006400u;
  unsigned int b1056 = 0x64206420u;
  unsigned int hBits = bits02 | b1024;
  __half2 h = *reinterpret_cast<__half2*>(&hBits);
  __half2 bias = *reinterpret_cast<__half2*>(&b1056);
  __half2 q = __hsub2(h, bias);
  return *reinterpret_cast<unsigned int*>(&q);
}

static __device__ __forceinline__ float wmmaDsSwizzleXor16F32Dev(float v) {
  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
}

static __device__ __forceinline__ float wmmaWarpAllReduceSumSwizzleDev(float v) {
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F));
  v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F));
  return v;
}

static __device__ __forceinline__ void wmmaAtomicAddF32Dev(float* p, float v) {
  unsafeAtomicAdd(p, v);
}

static __device__ __forceinline__ void wmmaSchedBarrierDev() {
  __builtin_amdgcn_sched_barrier(0);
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
