// Shared by the CPU build (MSVC) and the GPU build (nvcc). Everything numerical lives in
// headers under this directory and is compiled for both, so the CPU and the GPU run the
// same code.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

// a*b+c must never be contracted into an FMA on the host: CPU and GPU results have to
// match bit for bit (the GPU side is built with --fmad=false unless LBM_FMAD=1).
#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#pragma fp_contract(off)
#endif

#if defined(__CUDACC__)
#define LBM_HD __host__ __device__
#define LBM_INLINE __forceinline__
#define LBM_NOINLINE __noinline__
#else
#define LBM_HD
#if defined(_MSC_VER)
#define LBM_INLINE __forceinline
#define LBM_NOINLINE __declspec(noinline)
#else
#define LBM_INLINE inline __attribute__((always_inline))
#define LBM_NOINLINE __attribute__((noinline))
#endif
#endif

// A part of a stage, large enough that its call costs nothing: inlined on the GPU, a function of
// its own on the CPU, because MSVC takes more than linear time in the size of a function (with
// every part inlined, the wall stages took it 10 minutes).
#if defined(__CUDACC__)
#define LBM_PART LBM_INLINE
#else
#define LBM_PART LBM_NOINLINE inline
#endif

// True only while nvcc compiles device code (not the host half of a .cu file).
#if defined(__CUDA_ARCH__)
#define LBM_ON_DEVICE 1
#else
#define LBM_ON_DEVICE 0
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

// ==================== index widths: begin (docs/spec/amr_pool.md section 3.1)
#include "lbm_index.h"

namespace lbm {
using patch_t = ::lbm_patch_t; // patch number in index arithmetic, -1 = none (64-bit)
using cell_t = ::lbm_cell_t;   // patch * 64 + cell (64-bit)
using nbr_t = ::lbm_nbr_t;     // entry of a stored neighbour table (32-bit until decision D1)
} // namespace lbm
// ==================== index widths: end
