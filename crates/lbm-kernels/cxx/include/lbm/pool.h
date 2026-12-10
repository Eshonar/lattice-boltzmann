// Element functions of the patch pool of device-resident AMR (docs/spec/amr_pool.md sections
// 5 and 7). What is counted, which slot an allocation gets and what a sum adds up are decided
// here only; the CPU entry points (one range per call, the caller splits the work over
// threads) and the GPU kernels (CUB scans, grid-stride loops) both call these functions. All
// counts, offsets and slot numbers are 64-bit.
#pragma once

#include <cstdint>

#include "lbm/i128.h"
#include "lbm/lattice.h"
#include "lbm/platform.h"

namespace lbm::pool {

// 1 if slot i of the pool is free (its live flag is 0), else 0.
LBM_HD LBM_INLINE uint64_t free_flag(const uint8_t* live, uint64_t i) {
    return live[i] == 0 ? 1u : 0u;
}

// The slot of allocation number j of one round (section 5): the free slots below the
// high-water mark `hwm` in increasing order (`free_list`, `n_free` of them), then the slots
// from the mark upwards.
LBM_HD LBM_INLINE uint64_t slot_of(uint64_t j, const uint64_t* free_list, uint64_t n_free,
                                   uint64_t hwm) {
    return j < n_free ? free_list[j] : hwm + (j - n_free);
}

// 1 if slot s may not be released: it lies at or above the high-water mark, or it is free.
LBM_HD LBM_INLINE uint64_t release_bad(const uint8_t* live, uint64_t hwm, uint64_t s) {
    return (s >= hwm || live[s] == 0) ? 1u : 0u;
}

// Sum of the Q stored values of cell c of the patch in `slot`, for an F buffer of 64-bit
// integer slots laid out as docs/spec/layout.md section 3: [slot][q][cell].
LBM_HD LBM_INLINE I128 cell_sum(const int64_t* f, uint64_t slot, int c) {
    const int64_t* p = f + slot * (uint64_t)F_PER_PATCH + (uint64_t)c;
    I128 s = i128_zero();
    for (int q = 0; q < Q; ++q) s = i128_add(s, i128_from_i64(p[(uint64_t)q * PATCH_CELLS]));
    return s;
}

// Sum of all Q x PATCH_CELLS stored values of the patch in `slot`. With the AA layout in its
// even placement (where output, checkpoints and regrids happen) this is the patch's mass in
// stored units; a patch alone can exceed 64 bits.
LBM_HD LBM_INLINE I128 patch_sum(const int64_t* f, uint64_t slot) {
    I128 s = i128_zero();
    for (int c = 0; c < PATCH_CELLS; ++c) s = i128_add(s, cell_sum(f, slot, c));
    return s;
}

} // namespace lbm::pool
