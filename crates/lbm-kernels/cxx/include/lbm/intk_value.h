// The value types and elementary operations of the integer kernels (docs/spec/fixedpoint.md
// section 2), split out of intk.h so that lbm/force.h can use them and intk.h can use the
// force maps (docs/spec/force.md 2.4) without an include cycle.
//
//   I64  the kernels: sums wrap in two's complement, so a cell outside the working range
//        computes garbage without undefined behaviour;
//   Chk  LBM_CHECK_FULL: the same, and the value carries a mark once an operation on the
//        way to it has left the 64-bit range.
#pragma once

#include "fx64.h"
#include "platform.h"

namespace lbm {
namespace ik {

struct I64 {
    int64_t v;
    I64() = default;
    LBM_HD LBM_INLINE I64(int64_t x) : v(x) {}
};

LBM_HD LBM_INLINE I64 operator+(I64 a, I64 b) {
    return I64((int64_t)((uint64_t)a.v + (uint64_t)b.v));
}
LBM_HD LBM_INLINE I64 operator-(I64 a, I64 b) {
    return I64((int64_t)((uint64_t)a.v - (uint64_t)b.v));
}
LBM_HD LBM_INLINE I64 operator-(I64 a) { return I64((int64_t)(0 - (uint64_t)a.v)); }

struct Chk {
    int64_t v;
    uint32_t bad;
    Chk() = default;
    LBM_HD LBM_INLINE Chk(int64_t x) : v(x), bad(0) {}
    LBM_HD LBM_INLINE Chk(int64_t x, uint32_t b) : v(x), bad(b) {}
};

LBM_HD LBM_INLINE Chk operator+(Chk a, Chk b) {
    const int64_t r = (int64_t)((uint64_t)a.v + (uint64_t)b.v);
    // the sum wrapped if both operands differ in sign from it
    const uint32_t w = (uint32_t)((uint64_t)((a.v ^ r) & (b.v ^ r)) >> 63);
    return Chk(r, a.bad | b.bad | w);
}

LBM_HD LBM_INLINE Chk operator-(Chk a, Chk b) {
    const int64_t r = (int64_t)((uint64_t)a.v - (uint64_t)b.v);
    const uint32_t w = (uint32_t)((uint64_t)((a.v ^ b.v) & (a.v ^ r)) >> 63);
    return Chk(r, a.bad | b.bad | w);
}

LBM_HD LBM_INLINE Chk operator-(Chk a) { return Chk((int64_t)0) - a; }

LBM_HD LBM_INLINE int64_t raw(I64 v) { return v.v; }
LBM_HD LBM_INLINE int64_t raw(Chk v) { return v.v; }
LBM_HD LBM_INLINE uint32_t bad_of(I64) { return 0; }
LBM_HD LBM_INLINE uint32_t bad_of(Chk v) { return v.bad; }

// mul(a, b, n) = (a b + 2^(n-1)) >> n for 1 <= n <= 63 (section 2).
LBM_HD LBM_INLINE I64 mul(I64 a, I64 b, int shift) { return I64(fx_mul(a.v, b.v, shift)); }

LBM_HD LBM_INLINE Chk mul(Chk a, Chk b, int shift) {
    const uint64_t lo = (uint64_t)a.v * (uint64_t)b.v;
    int64_t hi = mulhi_s64(a.v, b.v);
    const uint64_t lo_r = lo + ((uint64_t)1 << (shift - 1));
    hi += (int64_t)(lo_r < lo);
    const int64_t r = (int64_t)((lo_r >> shift) | ((uint64_t)hi << (64 - shift)));
    // the shifted 128-bit value fits 64 bits when the bits of `hi` from shift - 1 upward
    // are all copies of its sign
    const int64_t top = hi >> (shift - 1);
    const uint32_t w = (top != 0 && top != -1) ? 1u : 0u;
    return Chk(r, a.bad | b.bad | w);
}

// half(v) = (v >> 1) + (v & (v >> 1) & 1): nearest, ties to even (section 2).
LBM_HD LBM_INLINE int64_t half_i64(int64_t v) {
    const int64_t q = v >> 1;
    return q + (v & q & 1);
}
LBM_HD LBM_INLINE I64 half(I64 v) { return I64(half_i64(v.v)); }
LBM_HD LBM_INLINE Chk half(Chk v) { return Chk(half_i64(v.v), v.bad); }

// v 2^shift for 0 <= shift <= 62.
LBM_HD LBM_INLINE I64 shl(I64 v, int shift) { return I64((int64_t)((uint64_t)v.v << shift)); }
LBM_HD LBM_INLINE Chk shl(Chk v, int shift) {
    const int64_t r = (int64_t)((uint64_t)v.v << shift);
    return Chk(r, v.bad | ((r >> shift) != v.v ? 1u : 0u));
}

// (v + 2^(shift-1)) >> shift for shift >= 1.
template <class V>
LBM_HD LBM_INLINE V shr_round(V v, int shift) {
    V r = v + V((int64_t)1 << (shift - 1));
    r.v >>= shift;
    return r;
}

} // namespace ik
} // namespace lbm
