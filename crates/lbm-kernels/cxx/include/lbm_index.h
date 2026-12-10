/* Widths of patch and cell numbers in the kernels (docs/spec/amr_pool.md section 3.1). Plain C
 * so that the C ABI (lbm_capi.h) and the C++ kernels (lbm/platform.h: lbm::patch_t, lbm::cell_t,
 * lbm::nbr_t) share one definition; mirrored in crates/lbm-kernels/src/ffi.rs (PatchIx, CellIx,
 * NbrIx).
 *
 * All 64-bit: a device may hold more patches than 32 bits number (CXL memory, several TB per
 * device). Patch counts, ranges and lists of the C ABI are uint64_t; GPU launches cover at most
 * 2^28 patches each and run longer ranges in parts. */
#pragma once

#include <stdint.h>

/* A patch number (the slot of a patch in a level's buffers) in index arithmetic; -1 = none. */
typedef int64_t lbm_patch_t;

/* A cell number: patch * 64 + cell. */
typedef uint64_t lbm_cell_t;

/* An entry of a stored patch-number table (nbr[27] of the step, boundary, coupling and
 * refluxing kernels; ghost sources, children and interface patches of the coupling): a patch
 * number or -1. */
typedef int64_t lbm_nbr_t;

/* The largest patch number a stored table can hold. */
#define LBM_NBR_MAX INT64_MAX
