// 64-bit binary fixed-point primitives. A value v is stored as the integer round(v * 2^frac).
// Addition and subtraction are the plain integer operations and are exact.
#pragma once

#include "platform.h"

namespace lbm {

// High 64 bits of the signed 128-bit product a*b.
LBM_HD LBM_INLINE int64_t mulhi_s64(int64_t a, int64_t b) {
#if LBM_ON_DEVICE
    return __mul64hi(a, b);
#elif defined(_MSC_VER)
    return __mulh(a, b);
#else
    return (int64_t)(((__int128)a * (__int128)b) >> 64);
#endif
}

// Fixed-point multiply: round((a * b) / 2^frac), ties toward +infinity, for 1 <= frac <= 63.
// Rounding (not truncation) matters: truncation biases every product by -1/2 ulp, which
// shows up as a slow mass drift.
LBM_HD LBM_INLINE int64_t fx_mul(int64_t a, int64_t b, int frac) {
    uint64_t lo = (uint64_t)a * (uint64_t)b;
    int64_t hi = mulhi_s64(a, b);
    uint64_t lo_r = lo + ((uint64_t)1 << (frac - 1));
    hi += (int64_t)(lo_r < lo);
    return (int64_t)((lo_r >> frac) | ((uint64_t)hi << (64 - frac)));
}

// Nearest integer, ties to even, exact for every |s| < 2^63 (the caller guarantees the range).
// One conversion instruction on both targets. Adding 0.5 and truncating is not equivalent:
// for 2^52 <= |s| < 2^53 the sum is itself a tie and moves every odd integer by one.
LBM_HD LBM_INLINE int64_t round_to_i64(double s) {
#if LBM_ON_DEVICE
    return (int64_t)llrint(s);
#elif defined(_MSC_VER)
    return _mm_cvtsd_si64(_mm_set_sd(s));
#else
    return (int64_t)llrint(s);
#endif
}

// fp64 -> fixed, round to nearest (ties to even). The caller guarantees |v| < 2^(63-frac).
LBM_HD LBM_INLINE int64_t fx_from_f64(double v, int frac) {
    return round_to_i64(v * (double)((uint64_t)1 << frac));
}

LBM_HD LBM_INLINE double fx_to_f64(int64_t v, int frac) {
    return (double)v / (double)((uint64_t)1 << frac);
}

// A small fp64 expression used by the self test to check that CPU and GPU round identically
// (multiply, add, divide and square root, with no FMA contraction).
LBM_HD LBM_INLINE double selftest_fp(double x) {
    double a = x * x * 0.3 + x * 1.7;
    double b = 0.25 / (1.0 + x * x);
    return a - b + sqrt(1.0 + x * x);
}

} // namespace lbm
