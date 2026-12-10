// Element functions of the slot exchange between devices (docs/spec/amr_pool.md section 8.4),
// shared by the CPU (pool_multi_cpu.cpp) and the GPU (pool_multi_gpu.cu) builds: one 8-byte
// word (or byte, for rows that are not whole words) of one packed row.
#pragma once

#include <cstdint>

#include "lbm/platform.h"

namespace lbm::pool {

// Word w of packed row k: copied from (gather) or to (scatter) row slots[k] of the base.
// Returns false when the slot lies outside the base.
LBM_HD LBM_INLINE bool move_row_word(uint8_t* base, uint64_t row_bytes, uint64_t n_rows,
                                     const uint64_t* slots, uint64_t k, uint64_t w,
                                     uint8_t* packed, bool gather) {
    const uint64_t s = slots[k];
    if (s >= n_rows) return false;
    const bool words = row_bytes % 8u == 0u;
    const uint64_t unit = words ? 8u : 1u;
    uint8_t* row = base + s * row_bytes + w * unit;
    uint8_t* pk = packed + k * row_bytes + w * unit;
    if (words) {
        if (gather) {
            *reinterpret_cast<uint64_t*>(pk) = *reinterpret_cast<const uint64_t*>(row);
        } else {
            *reinterpret_cast<uint64_t*>(row) = *reinterpret_cast<const uint64_t*>(pk);
        }
    } else if (gather) {
        *pk = *row;
    } else {
        *row = *pk;
    }
    return true;
}

// Units (words or bytes) of a row.
LBM_HD LBM_INLINE uint64_t row_units(uint64_t row_bytes) {
    return row_bytes % 8u == 0u ? row_bytes / 8u : row_bytes;
}

} // namespace lbm::pool
