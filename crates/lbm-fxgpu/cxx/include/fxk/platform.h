// Shared by the CPU build (MSVC) and the GPU build (nvcc), as in crates/lbm-kernels.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

// a*b+c must never be contracted into an FMA on the host: the fp64 part of the kernel (the
// subgrid viscosity) has to give the same bits on the CPU and on the GPU, which is built
// with --fmad=false.
#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#pragma fp_contract(off)
#endif

#if defined(__CUDACC__)
#define FXK_HD __host__ __device__
#define FXK_INLINE __forceinline__
#define FXK_NOINLINE __noinline__
#else
#define FXK_HD
#if defined(_MSC_VER)
#define FXK_INLINE __forceinline
#define FXK_NOINLINE __declspec(noinline)
#else
#define FXK_INLINE inline __attribute__((always_inline))
#define FXK_NOINLINE __attribute__((noinline))
#endif
#endif

// True only while nvcc compiles device code (not the host half of a .cu file).
#if defined(__CUDA_ARCH__)
#define FXK_ON_DEVICE 1
#else
#define FXK_ON_DEVICE 0
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif
