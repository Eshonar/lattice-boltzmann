// 128-bit two's-complement integers as two 64-bit words: the global counters of the patch
// pool (docs/spec/amr_pool.md section 7). Plain word arithmetic: MSVC has no __int128, and
// nvcc offers it in device code only where the host compiler has it, so neither is used.
// Integer addition is exact, so every build and every order of summation gives the same bits.
#pragma once

#include <cstdint>

#include "lbm/platform.h"

namespace lbm {

// value = hi * 2^64 + lo. The layout of lbm_pool_i128 in lbm_pool.h.
struct I128 {
    uint64_t lo;
    int64_t hi;
};

LBM_HD LBM_INLINE I128 i128_zero() { return I128{0u, 0}; }

LBM_HD LBM_INLINE I128 i128_from_i64(int64_t v) {
    return I128{(uint64_t)v, v < 0 ? (int64_t)-1 : (int64_t)0};
}

LBM_HD LBM_INLINE I128 i128_from_u64(uint64_t v) { return I128{v, 0}; }

// a + b modulo 2^128. The high word is added as unsigned so that a wrap is defined
// behaviour; C++20 converts it back to the signed word modulo 2^64.
LBM_HD LBM_INLINE I128 i128_add(I128 a, I128 b) {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t carry = lo < a.lo ? 1u : 0u;
    const uint64_t hi = (uint64_t)a.hi + (uint64_t)b.hi + carry;
    return I128{lo, (int64_t)hi};
}

// -a modulo 2^128.
LBM_HD LBM_INLINE I128 i128_neg(I128 a) {
    const uint64_t lo = ~a.lo + 1u;
    const uint64_t hi = ~(uint64_t)a.hi + (lo == 0u ? 1u : 0u);
    return I128{lo, (int64_t)hi};
}

LBM_HD LBM_INLINE I128 i128_sub(I128 a, I128 b) { return i128_add(a, i128_neg(b)); }

LBM_HD LBM_INLINE bool i128_eq(I128 a, I128 b) { return a.lo == b.lo && a.hi == b.hi; }

LBM_HD LBM_INLINE bool i128_lt(I128 a, I128 b) {
    return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo;
}

} // namespace lbm
