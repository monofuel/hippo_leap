#ifndef HIPPO_LEAP_CUDA_DEV_HELPERS_HPP
#define HIPPO_LEAP_CUDA_DEV_HELPERS_HPP

#include <cuda_runtime.h>
#include <stdint.h>

// Alignment-checked vectorized global loads for CUDA devices (sm_61 Pascal through sm_120 Blackwell).
// nvcc lowers __builtin_memcpy from unsigned char* (align 1) to byte-wise LDG.E.U8, causing a ~15-20x
// bandwidth collapse on quantized GEMV/GEMM. These helpers emit native LDG.E.64 / LDG.E.128 / LDG.E
// when aligned while staying 100% safe and in-bounds for 2-byte-aligned formats (Q6_K, Q8_0, Q3_K).

static __device__ __forceinline__ unsigned int hippoCudaLoadU32(const unsigned char* p) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if ((addr & 3u) == 0u) {
    return *reinterpret_cast<const unsigned int*>(p);
  }
  if ((addr & 1u) == 0u) {
    const unsigned short* p16 = reinterpret_cast<const unsigned short*>(p);
    return (unsigned int)p16[0] | ((unsigned int)p16[1] << 16);
  }
  unsigned int v;
  __builtin_memcpy(&v, p, 4);
  return v;
}

static __device__ __forceinline__ unsigned long long hippoCudaLoadU64(const unsigned char* p) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if ((addr & 7u) == 0u) {
    return *reinterpret_cast<const unsigned long long*>(p);
  }
  if ((addr & 3u) == 0u) {
    const unsigned int* p32 = reinterpret_cast<const unsigned int*>(p);
    return (unsigned long long)p32[0] | ((unsigned long long)p32[1] << 32);
  }
  if ((addr & 1u) == 0u) {
    const unsigned short* p16 = reinterpret_cast<const unsigned short*>(p);
    unsigned long long a = p16[0];
    unsigned long long b = p16[1];
    unsigned long long c = p16[2];
    unsigned long long d = p16[3];
    return a | (b << 16) | (c << 32) | (d << 48);
  }
  unsigned long long v;
  __builtin_memcpy(&v, p, 8);
  return v;
}

static __device__ __forceinline__ void hippoCudaLoadF32x4(const float* p, float& x0, float& x1, float& x2, float& x3) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    float4 v = *reinterpret_cast<const float4*>(p);
    x0 = v.x; x1 = v.y; x2 = v.z; x3 = v.w;
  } else {
    x0 = p[0]; x1 = p[1]; x2 = p[2]; x3 = p[3];
  }
}

#endif
