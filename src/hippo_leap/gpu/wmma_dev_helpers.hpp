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

#endif
