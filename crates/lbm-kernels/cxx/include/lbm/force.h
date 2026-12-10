// The body force of the kernels (docs/spec/force.md sections 2.1 and 2.4): the force function
// and the five maps of the two half steps, in fp64 and in fixed point. CPU and GPU compile
// the same text without contraction; crates/lbm-kernels/src/force.rs is the Rust copy of the
// fp64 maps, operation for operation.
//
//   field(f, x)   c = a0 + g (x - x0): the force of a cell at x without its velocity part
//   kick(w)       u = P (Q w + (c_prev + c_now) / 2)        the collision velocity
//   pend(w)       V = Q w + c_prev / 2                       the velocity at time n
//   unpend(V)     w = Q^-1 (V - c_prev / 2)
//   unkick(u)     w = Q^-1 (P^-1 u - (c_prev + c_now) / 2)
//
// The uniform part a0 is always added (adding zero keeps the bits of a run without a force);
// the position part and the matrices only when lbm_force_step::kind says so.
#pragma once

#include "../lbm_force.h"
#include "fx64.h"
#include "intk_value.h"
#include "platform.h"

namespace lbm {
namespace force {

LBM_HD LBM_INLINE bool has(const lbm_force_step& s, int32_t bit) { return (s.kind & bit) != 0; }

// The centre of cell c (x + 4 y + 16 z) of the patch with origin o (patch coordinates at the
// level) in level-0 cells: ((4 o + i) + 1/2) 2^-l, exact.
LBM_HD LBM_INLINE void centre(const lbm_force_step& s, const int32_t* o, uint32_t c, double* x) {
    const int32_t i[3] = {(int32_t)(c & 3u), (int32_t)((c >> 2) & 3u), (int32_t)(c >> 4)};
    for (int a = 0; a < 3; ++a) x[a] = ((double)(o[a] * 4 + i[a]) + 0.5) * s.cell;
}

// The centre of cell c of patch (or slot) p of a view whose patch origins are `origin`
// ([P][3]) in x, and x; null without LBM_FORCE_FIELD, when no position is read (x is then
// not written and origin may be null).
LBM_HD LBM_INLINE const double* centre_at(const lbm_force_step& s, const int32_t* origin,
                                          uint64_t p, uint32_t c, double* x) {
    if (!has(s, LBM_FORCE_FIELD)) return nullptr;
    centre(s, origin + 3 * p, c, x);
    return x;
}

// ------------------------------------------------------------------ fp64

// The force function: c = a0 + g (x - x0). With `pos` false only a0 (x is not read).
LBM_HD LBM_INLINE void field(const lbm_force& f, bool pos, const double* x, double* c) {
    if (!pos) {
        for (int a = 0; a < 3; ++a) c[a] = f.a0[a];
        return;
    }
    const double d[3] = {x[0] - f.x0[0], x[1] - f.x0[1], x[2] - f.x0[2]};
    for (int a = 0; a < 3; ++a) {
        c[a] = f.a0[a] + ((f.g[a][0] * d[0] + f.g[a][1] * d[1]) + f.g[a][2] * d[2]);
    }
}

// c_prev and c_now of the cell at x (x may be null without LBM_FORCE_FIELD).
LBM_HD LBM_INLINE void fields(const lbm_force_step& s, const double* x, double* cp, double* cn) {
    const bool pos = has(s, LBM_FORCE_FIELD);
    field(s.prev, pos, x, cp);
    field(s.now, pos, x, cn);
}

// out = M v; out may be v.
LBM_HD LBM_INLINE void mat(const double m[3][3], const double* v, double* out) {
    const double v0 = v[0], v1 = v[1], v2 = v[2];
    for (int a = 0; a < 3; ++a) out[a] = (m[a][0] * v0 + m[a][1] * v1) + m[a][2] * v2;
}

LBM_HD LBM_INLINE void kick(const lbm_force_step& s, const double* cp, const double* cn,
                            const double* w, double* u) {
    double y[3] = {w[0], w[1], w[2]};
    if (has(s, LBM_FORCE_SPIN_PREV)) mat(s.q, y, y);
    for (int a = 0; a < 3; ++a) y[a] = y[a] + (cp[a] + cn[a]) * 0.5;
    if (has(s, LBM_FORCE_SPIN)) mat(s.p, y, y);
    for (int a = 0; a < 3; ++a) u[a] = y[a];
}

LBM_HD LBM_INLINE void pend(const lbm_force_step& s, const double* cp, const double* w,
                            double* v) {
    double y[3] = {w[0], w[1], w[2]};
    if (has(s, LBM_FORCE_SPIN_PREV)) mat(s.q, y, y);
    for (int a = 0; a < 3; ++a) v[a] = y[a] + cp[a] * 0.5;
}

LBM_HD LBM_INLINE void unpend(const lbm_force_step& s, const double* cp, const double* v,
                              double* w) {
    double y[3];
    for (int a = 0; a < 3; ++a) y[a] = v[a] - cp[a] * 0.5;
    if (has(s, LBM_FORCE_SPIN_PREV)) mat(s.q_inv, y, y);
    for (int a = 0; a < 3; ++a) w[a] = y[a];
}

LBM_HD LBM_INLINE void unkick(const lbm_force_step& s, const double* cp, const double* cn,
                              const double* u, double* w) {
    double y[3] = {u[0], u[1], u[2]};
    if (has(s, LBM_FORCE_SPIN)) mat(s.p_inv, y, y);
    for (int a = 0; a < 3; ++a) y[a] = y[a] - (cp[a] + cn[a]) * 0.5;
    if (has(s, LBM_FORCE_SPIN_PREV)) mat(s.q_inv, y, y);
    for (int a = 0; a < 3; ++a) w[a] = y[a];
}

// ------------------------------------------------------------------ fixed point

// The matrices in fixed point with `bits` fractional bits, the ones the kind uses.
struct FixMats {
    int64_t p[3][3];
    int64_t p_inv[3][3];
    int64_t q[3][3];
    int64_t q_inv[3][3];
};

LBM_HD LBM_INLINE void fix_mat(const double m[3][3], int bits, int64_t out[3][3]) {
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) out[a][b] = fx_from_f64(m[a][b], bits);
    }
}

LBM_HD LBM_INLINE void fix_mats(const lbm_force_step& s, int bits, FixMats& fm) {
    if (has(s, LBM_FORCE_SPIN)) {
        fix_mat(s.p, bits, fm.p);
        fix_mat(s.p_inv, bits, fm.p_inv);
    }
    if (has(s, LBM_FORCE_SPIN_PREV)) {
        fix_mat(s.q, bits, fm.q);
        fix_mat(s.q_inv, bits, fm.q_inv);
    }
}

// half(x + y) (nearest, ties to even) without forming the sum (force.md 2.4).
LBM_HD LBM_INLINE int64_t half2_i64(int64_t x, int64_t y) {
    const int64_t s = (x >> 1) + (y >> 1);
    const int64_t r = (x & 1) + (y & 1);
    return s + (r >> 1) + ((r & 1) & s);
}
LBM_HD LBM_INLINE ik::I64 half2(ik::I64 x, ik::I64 y) { return ik::I64(half2_i64(x.v, y.v)); }
LBM_HD LBM_INLINE ik::Chk half2(ik::Chk x, ik::Chk y) {
    return ik::Chk(half2_i64(x.v, y.v), x.bad | y.bad);
}

// out = M v with every product rounded to `bits`; out may be v.
template <class V>
LBM_HD LBM_INLINE void mat_fix(const int64_t m[3][3], const V* v, V* out, int bits) {
    const V v0 = v[0], v1 = v[1], v2 = v[2];
    for (int a = 0; a < 3; ++a) {
        out[a] = (ik::mul(v0, V(m[a][0]), bits) + ik::mul(v1, V(m[a][1]), bits)) +
                 ik::mul(v2, V(m[a][2]), bits);
    }
}

// The maps on fixed-point velocities; cp, cn are the force values in the velocity format
// (the caller converts field() with its own rule), the matrices have `bits` fractional bits.
template <class V>
LBM_HD LBM_INLINE void kick_fix(const lbm_force_step& s, const FixMats& fm, int bits,
                                const int64_t* cp, const int64_t* cn, const V* w, V* u) {
    V y[3] = {w[0], w[1], w[2]};
    if (has(s, LBM_FORCE_SPIN_PREV)) mat_fix(fm.q, y, y, bits);
    for (int a = 0; a < 3; ++a) y[a] = y[a] + half2(V(cp[a]), V(cn[a]));
    if (has(s, LBM_FORCE_SPIN)) mat_fix(fm.p, y, y, bits);
    for (int a = 0; a < 3; ++a) u[a] = y[a];
}

template <class V>
LBM_HD LBM_INLINE void pend_fix(const lbm_force_step& s, const FixMats& fm, int bits,
                                const int64_t* cp, const V* w, V* v) {
    V y[3] = {w[0], w[1], w[2]};
    if (has(s, LBM_FORCE_SPIN_PREV)) mat_fix(fm.q, y, y, bits);
    for (int a = 0; a < 3; ++a) v[a] = y[a] + ik::half(V(cp[a]));
}

template <class V>
LBM_HD LBM_INLINE void unpend_fix(const lbm_force_step& s, const FixMats& fm, int bits,
                                  const int64_t* cp, const V* v, V* w) {
    V y[3];
    for (int a = 0; a < 3; ++a) y[a] = v[a] - ik::half(V(cp[a]));
    if (has(s, LBM_FORCE_SPIN_PREV)) mat_fix(fm.q_inv, y, y, bits);
    for (int a = 0; a < 3; ++a) w[a] = y[a];
}

template <class V>
LBM_HD LBM_INLINE void unkick_fix(const lbm_force_step& s, const FixMats& fm, int bits,
                                  const int64_t* cp, const int64_t* cn, const V* u, V* w) {
    V y[3] = {u[0], u[1], u[2]};
    if (has(s, LBM_FORCE_SPIN)) mat_fix(fm.p_inv, y, y, bits);
    for (int a = 0; a < 3; ++a) y[a] = y[a] - half2(V(cp[a]), V(cn[a]));
    if (has(s, LBM_FORCE_SPIN_PREV)) mat_fix(fm.q_inv, y, y, bits);
    for (int a = 0; a < 3; ++a) w[a] = y[a];
}

// ------------------------------------------------------------------ F-T0

// Cell k of lbm_force_maps_{cpu,gpu} (lbm_force.h).
LBM_HD LBM_INLINE void maps_cell(const lbm_force_step& s, const int32_t* origin, uint32_t cell,
                                 const double* w, const int64_t* wi, int vbits, int mbits,
                                 double* out, int64_t* out_i) {
    double x[3], cp[3], cn[3];
    centre(s, origin, cell, x);
    fields(s, x, cp, cn);
    double u[3], v[3];
    kick(s, cp, cn, w, u);
    pend(s, cp, w, v);
    for (int a = 0; a < 3; ++a) {
        out[a] = u[a];
        out[3 + a] = v[a];
    }
    unpend(s, cp, v, out + 6);
    unkick(s, cp, cn, u, out + 9);
    for (int a = 0; a < 3; ++a) {
        out[12 + a] = cn[a];
        out[15 + a] = cp[a];
    }
    FixMats fm;
    fix_mats(s, mbits, fm);
    int64_t cpi[3], cni[3];
    for (int a = 0; a < 3; ++a) {
        cpi[a] = fx_from_f64(cp[a], vbits);
        cni[a] = fx_from_f64(cn[a], vbits);
    }
    ik::I64 W[3] = {ik::I64(wi[0]), ik::I64(wi[1]), ik::I64(wi[2])};
    ik::I64 U[3], P[3], B[3], K[3];
    kick_fix(s, fm, mbits, cpi, cni, W, U);
    pend_fix(s, fm, mbits, cpi, W, P);
    unpend_fix(s, fm, mbits, cpi, P, B);
    unkick_fix(s, fm, mbits, cpi, cni, U, K);
    for (int a = 0; a < 3; ++a) {
        out_i[a] = U[a].v;
        out_i[3 + a] = P[a].v;
        out_i[6 + a] = B[a].v;
        out_i[9 + a] = K[a].v;
    }
}

} // namespace force
} // namespace lbm
