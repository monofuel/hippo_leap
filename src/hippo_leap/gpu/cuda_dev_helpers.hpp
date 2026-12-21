#ifndef HIPPO_LEAP_CUDA_DEV_HELPERS_HPP
#define HIPPO_LEAP_CUDA_DEV_HELPERS_HPP

#include <cuda_runtime.h>
#include <stdint.h>

// Alignment-checked and aligned-fast vectorized global loads + INT8 dp4a for CUDA
// (sm_61 Pascal through sm_120 Blackwell).
// nvcc lowers __builtin_memcpy from unsigned char* (align 1) to byte-wise LDG.E.U8, causing a ~15-20x
// bandwidth collapse on quantized GEMV/GEMM. Meanwhile nvcc/LLVM SimplifyCFG on sm_120 can merge
// `if ((addr & 15) == 0) *(float4*)p else p[0..3]` into an unconditional LDG.E.128, causing
// CUDA misaligned-address traps. Inline PTX with `asm volatile` and early-clobber (`=&`) outputs
// guarantees nvcc preserves every alignment guard, respects shared/global memory ordering, and
// never aliases an output register with the pointer operand across multi-instruction loads.

static __device__ __forceinline__ unsigned int hippoCudaLoadU32Aligned(const unsigned char* p) {
  return *reinterpret_cast<const unsigned int*>(p);
}

static __device__ __forceinline__ unsigned long long hippoCudaLoadU64Aligned(const unsigned char* p) {
  return *reinterpret_cast<const unsigned long long*>(p);
}

static __device__ __forceinline__ void hippoCudaLoadF32x4Aligned(const float* p, float& x0, float& x1, float& x2, float& x3) {
  float4 v = *reinterpret_cast<const float4*>(p);
  x0 = v.x; x1 = v.y; x2 = v.z; x3 = v.w;
}

static __device__ __forceinline__ unsigned int hippoCudaLoadU32(const unsigned char* p) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  unsigned int v;
  if (__builtin_expect((addr & 3u) == 0u, 1)) {
    asm volatile("ld.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
  }
  if (__builtin_expect((addr & 1u) == 0u, 1)) {
    unsigned short a, b;
    asm volatile("ld.u16 %0, [%2];\n\t"
                 "ld.u16 %1, [%2+2];"
                 : "=&h"(a), "=h"(b) : "l"(p));
    return (unsigned int)a | ((unsigned int)b << 16);
  }
  unsigned int b0, b1, b2, b3;
  asm volatile("ld.u8 %0, [%4];\n\t"
               "ld.u8 %1, [%4+1];\n\t"
               "ld.u8 %2, [%4+2];\n\t"
               "ld.u8 %3, [%4+3];"
               : "=&r"(b0), "=&r"(b1), "=&r"(b2), "=r"(b3) : "l"(p));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static __device__ __forceinline__ unsigned long long hippoCudaLoadU64(const unsigned char* p) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (__builtin_expect((addr & 7u) == 0u, 1)) {
    unsigned long long v;
    asm volatile("ld.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
  }
  if (__builtin_expect((addr & 3u) == 0u, 1)) {
    unsigned int lo, hi;
    asm volatile("ld.u32 %0, [%2];\n\t"
                 "ld.u32 %1, [%2+4];"
                 : "=&r"(lo), "=r"(hi) : "l"(p));
    return (unsigned long long)lo | ((unsigned long long)hi << 32);
  }
  if (__builtin_expect((addr & 1u) == 0u, 1)) {
    unsigned short a, b, c, d;
    asm volatile("ld.u16 %0, [%4];\n\t"
                 "ld.u16 %1, [%4+2];\n\t"
                 "ld.u16 %2, [%4+4];\n\t"
                 "ld.u16 %3, [%4+6];"
                 : "=&h"(a), "=&h"(b), "=&h"(c), "=h"(d) : "l"(p));
    return (unsigned long long)a |
           ((unsigned long long)b << 16) |
           ((unsigned long long)c << 32) |
           ((unsigned long long)d << 48);
  }
  unsigned int lo = hippoCudaLoadU32(p);
  unsigned int hi = hippoCudaLoadU32(p + 4);
  return (unsigned long long)lo | ((unsigned long long)hi << 32);
}

static __device__ __forceinline__ void hippoCudaLoadF32x4(const float* p, float& x0, float& x1, float& x2, float& x3) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  if (__builtin_expect((addr & 15u) == 0u, 1)) {
    asm volatile("ld.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3) : "l"(p));
  } else {
    asm volatile("ld.f32 %0, [%4];\n\t"
                 "ld.f32 %1, [%4+4];\n\t"
                 "ld.f32 %2, [%4+8];\n\t"
                 "ld.f32 %3, [%4+12];"
                 : "=&f"(x0), "=&f"(x1), "=&f"(x2), "=f"(x3) : "l"(p));
  }
}

static __device__ __forceinline__ int hippoCudaDp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int acc = c;
  acc += (int)(signed char)(a & 0xFF) * (int)(signed char)(b & 0xFF);
  acc += (int)(signed char)((a >> 8) & 0xFF) * (int)(signed char)((b >> 8) & 0xFF);
  acc += (int)(signed char)((a >> 16) & 0xFF) * (int)(signed char)((b >> 16) & 0xFF);
  acc += (int)(signed char)((a >> 24) & 0xFF) * (int)(signed char)((b >> 24) & 0xFF);
  return acc;
#endif
}

static __host__ inline int hippoCudaComputeMajor(int dev) {
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    return 0;
  }
  return major;
}

#endif
