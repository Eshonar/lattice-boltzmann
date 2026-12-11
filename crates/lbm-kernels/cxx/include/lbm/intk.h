// The collision operator in 64-bit integer arithmetic (LBM_STORAGE_INT64), as
// docs/spec/fixedpoint.md prescribes it. Section numbers in the comments refer to that
// document. crates/lbm-fxexp/src/intk.rs is the Rust reference of the same text; the two
// must agree in every bit.
//
// Two binary points: the small format with `s` fractional bits (stored deviations, moments,
// velocity, gradients) and the unit format with `w` bits (density, its reciprocal, the
// relaxation coefficients, the constants). Sums and differences are the integer operations
// and are exact inside the working range; every product goes through 128 bits and is
// rounded to nearest (ties toward +infinity); halving rounds ties to even.
//
// Every function is a template over the value type:
//   I64  the kernels: sums wrap in two's complement, so a cell outside the working range
//        computes garbage without undefined behaviour (spec section 9);
//   Chk  LBM_CHECK_FULL: the same, and the value carries a mark once an operation on the
//        way to it has left the 64-bit range.
#pragma once

#include "../lbm_capi.h"
#include "force.h"
#include "fx64.h"
#include "intk_value.h"
#include "lattice.h"

namespace lbm {
namespace ik {

// The products of the kernel, named by the formats of their operands (section 2). An
// operand may be a value or a constant.
struct Ops {
    int s;
    int w;
    // small x small -> small
    template <class V>
    LBM_HD LBM_INLINE V ss(V a, V b) const {
        return mul(a, b, s);
    }
    // small x unit -> small
    template <class V>
    LBM_HD LBM_INLINE V su(V a, V u) const {
        return mul(a, u, w);
    }
    template <class V>
    LBM_HD LBM_INLINE V su(V a, int64_t u) const {
        return mul(a, V(u), w);
    }
    // unit x unit -> unit
    template <class V>
    LBM_HD LBM_INLINE V uu(V a, V b) const {
        return mul(a, b, w);
    }
    template <class V>
    LBM_HD LBM_INLINE V uu(V a, int64_t b) const {
        return mul(a, V(b), w);
    }
    // sym(a, c) = su(a, c) for a >= 0, -su(-a, c) otherwise: odd in `a` also at ties
    template <class V>
    LBM_HD LBM_INLINE V sym(V a, V c) const {
        return raw(a) >= 0 ? mul(a, c, w) : -mul(-a, c, w);
    }
};

// Bits of the range record (section 9).
constexpr uint32_t RANGE_R1 = LBM_RANGE_DENSITY;
constexpr uint32_t RANGE_R2 = LBM_RANGE_VELOCITY;
constexpr uint32_t RANGE_R3 = LBM_RANGE_STRESS;
constexpr uint32_t RANGE_R4 = LBM_RANGE_VISCOSITY;
constexpr uint32_t RANGE_R5 = LBM_RANGE_VALUE;
constexpr uint32_t RANGE_WRAPPED = LBM_RANGE_WRAPPED;

// Limits of the working range as num 2^-exp of the real values.
constexpr int R1_NUM = 5;        // |drho| <= 5 2^-3 (fixedpoint.md section 9)
constexpr int R1_EXP = 3;
constexpr int R2_NUM = 3;        // |u_a| <= 3 2^-2
constexpr int R2_EXP = 2;
constexpr int R2W_NUM = 13;      // |w_a| <= 13 2^-4: the stored velocity j / rho (force.md 2.4,
constexpr int R2W_EXP = 4;       // the bound 0.81 rounded up to a binary fraction)
constexpr int R3_EXP = 2;        // |N_ab| <= 2^-2, before and after blending
constexpr int R5_REST_EXP = 1;   // rest direction: |df| <= 2^-1
constexpr int R5_FACE_EXP = 1;   // face directions: |df| <= 2^-1 (2^-2 until 2026-12-11)
constexpr int R5_EDGE_EXP = 3;   // edge directions: |df| <= 2^-3
constexpr int R5_CORNER_EXP = 5; // corner directions: |df| <= 2^-5

// Nonzero when |v| > lim, for 0 < lim < 2^63: one unsigned comparison.
LBM_HD LBM_INLINE uint64_t outside_of(int64_t v, uint64_t lim) {
    return (uint64_t)((uint64_t)v + lim > (lim << 1));
}

// Nonzero when |v| > 2^bits, for 1 <= bits <= 62.
LBM_HD LBM_INLINE uint64_t outside(int64_t v, int bits) {
    return outside_of(v, (uint64_t)1 << bits);
}

// The R5 limit of direction q as a number of bits below the binary point.
LBM_HD constexpr int r5_exp(int q) {
    const int n = (dir_cx(q) != 0) + (dir_cy(q) != 0) + (dir_cz(q) != 0);
    return n == 0 ? R5_REST_EXP : n == 1 ? R5_FACE_EXP : n == 2 ? R5_EDGE_EXP : R5_CORNER_EXP;
}

// Raw moments of order 0 to 2 of the 27 stored values (sections 4.1 and 5.1): exact
// integer sums.
template <class V>
struct Moments {
    V m0;
    V j[3];
    V p2[6]; // xx, yy, zz, xy, xz, yz
};

template <class V>
LBM_HD LBM_INLINE Moments<V> raw_moments(const V* f) {
    // sums over x of each (y, z) row: orders 0, 1, 2 in x
    V s0[9], s1[9], s2[9];
    for (int r = 0; r < 9; ++r) {
        const V fm = f[3 * r], f0 = f[3 * r + 1], fp = f[3 * r + 2];
        s2[r] = fp + fm;
        s1[r] = fp - fm;
        s0[r] = s2[r] + f0;
    }
    // sums over y for each z
    V a00[3], a01[3], a02[3], a10[3], a11[3], a20[3];
    for (int k = 0; k < 3; ++k) {
        const int r = 3 * k;
        a02[k] = s0[r + 2] + s0[r];
        a01[k] = s0[r + 2] - s0[r];
        a00[k] = a02[k] + s0[r + 1];
        a10[k] = s1[r] + s1[r + 1] + s1[r + 2];
        a11[k] = s1[r + 2] - s1[r];
        a20[k] = s2[r] + s2[r + 1] + s2[r + 2];
    }
    Moments<V> mo;
    mo.p2[2] = a00[2] + a00[0];
    mo.j[2] = a00[2] - a00[0];
    mo.m0 = mo.p2[2] + a00[1];
    mo.j[1] = a01[0] + a01[1] + a01[2];
    mo.p2[5] = a01[2] - a01[0];
    mo.p2[1] = a02[0] + a02[1] + a02[2];
    mo.j[0] = a10[0] + a10[1] + a10[2];
    mo.p2[4] = a10[2] - a10[0];
    mo.p2[3] = a11[0] + a11[1] + a11[2];
    mo.p2[0] = a20[0] + a20[1] + a20[2];
    return mo;
}

// A small value in the unit format.
template <class V>
LBM_HD LBM_INLINE V to_unit(const lbm_int_consts& k, V v) {
    if (k.w == k.s) return v;
    if (k.w > k.s) return shl(v, k.w - k.s);
    return shr_round(v, k.s - k.w);
}

// rho and 1 / rho in the unit format from the density deviation in the small format
// (section 4.2): (1 - d)(1 + d^2)(1 + d^4)(1 + d^8)(1 + d^16)(1 + d^32)(1 + d^64) with
// d = rho - 1, twelve products and no division.
template <class V>
LBM_HD LBM_INLINE void density(const lbm_int_consts& k, const Ops& o, V drho, V& rho, V& inv_rho) {
    const V d = to_unit(k, drho);
    rho = d + V(k.one);
    V x = V(k.one) - d;
    V p = o.uu(d, d);
    x = x + o.uu(x, p);
    p = o.uu(p, p);
    x = x + o.uu(x, p);
    p = o.uu(p, p);
    x = x + o.uu(x, p);
    p = o.uu(p, p);
    x = x + o.uu(x, p);
    p = o.uu(p, p);
    x = x + o.uu(x, p);
    p = o.uu(p, p);
    inv_rho = x + o.uu(x, p);
}

// Density deviation and velocity of a cell as the M buffer holds them (section 4), with
// rho and 1 / rho and the stored velocity w.
template <class V>
struct Macro {
    V drho;
    V u[3];    // the collision velocity kick(w) (force.md 2.4), what M holds
    V rho;     // unit
    V inv_rho; // unit
    V w[3];    // su(j_a, inv_rho): the velocity of the stored distribution
};

// u = kick(w) of a cell whose force is more than the uniform shortcut (force.md 2.4): the
// force values at the cell centre x (null without LBM_FORCE_FIELD) in the small format, the
// matrices in the unit format.
template <class V>
LBM_HD LBM_INLINE void kick_cell(const lbm_int_consts& k, const double* x, const V* w, V* u) {
    double cp[3], cn[3];
    force::fields(k.force, x, cp, cn);
    int64_t cpi[3], cni[3];
    for (int a = 0; a < 3; ++a) {
        cpi[a] = fx_from_f64(cp[a], k.s);
        cni[a] = fx_from_f64(cn[a], k.s);
    }
    force::FixMats fm;
    force::fix_mats(k.force, k.w, fm);
    force::kick_fix(k.force, fm, k.w, cpi, cni, w, u);
}

// w_a = su(j_a, inv_rho) and u = kick(w) (force.md 2.4): w + K (K = half2(A_prev, A)) when
// the force descriptor has no mark, kick_cell() otherwise; x is the cell centre, read only
// with LBM_FORCE_FIELD. With `check`, R1 and R2 (u within 3/4, w within 13/16) are tested.
template <class V>
LBM_HD LBM_INLINE Macro<V> macro_of(const lbm_int_consts& k, const Ops& o, V m0, const V* j,
                                    bool check, uint32_t& flags, const double* x = nullptr) {
    Macro<V> mac;
    mac.drho = m0;
    density(k, o, m0, mac.rho, mac.inv_rho);
    for (int a = 0; a < 3; ++a) mac.w[a] = o.su(j[a], mac.inv_rho);
    if (k.force.kind == 0) {
        for (int a = 0; a < 3; ++a) mac.u[a] = mac.w[a] + V(k.kick[a]);
    } else {
        kick_cell(k, x, mac.w, mac.u);
    }
    if (check) {
        if (outside_of(raw(m0), (uint64_t)R1_NUM << (k.s - R1_EXP))) flags |= RANGE_R1;
        const uint64_t lim = (uint64_t)R2_NUM << (k.s - R2_EXP);
        const uint64_t lim_w = (uint64_t)R2W_NUM << (k.s - R2W_EXP);
        if (outside_of(raw(mac.u[0]), lim) | outside_of(raw(mac.u[1]), lim) |
            outside_of(raw(mac.u[2]), lim) | outside_of(raw(mac.w[0]), lim_w) |
            outside_of(raw(mac.w[1]), lim_w) | outside_of(raw(mac.w[2]), lim_w)) {
            flags |= RANGE_R2;
        }
    }
    return mac;
}

// The ten coefficients that come from the relaxation rates (section 5.3), unit format: the
// constants of section 3, or those of the cell's own viscosity with the subgrid model.
struct Rates {
    int64_t t1, t1_3, hw1, omw1, omhw1;
    int64_t t2, t2_29, hw2, omw2, omhw2;
};

LBM_HD LBM_INLINE Rates base_rates(const lbm_int_consts& k) {
    return Rates{k.inv_w1, k.inv_3w1, k.half_w1, k.one_m_w1, k.one_m_hw1,
                 k.inv_w2, k.two_9w2, k.half_w2, k.one_m_w2, k.one_m_hw2};
}

// One line of the inverse transform (section 5.7): the moments l0, l1, l2 about `ua`
// become the values at -1, 0, +1. With `closing`, f(+1) - f(-1) is set to `*diff` instead
// of computed; otherwise the computed difference is returned in `*diff`.
template <class V>
LBM_HD LBM_INLINE void inverse_line(const Ops& o, V* f, int i0, int i1, int i2, V ua, int64_t kk,
                                    bool closing, V* diff) {
    const V l0 = f[i0], l1 = f[i1], l2 = f[i2];
    // (m0 + K) u
    V e = o.ss(l0, ua);
    if (kk != 0) e = e + o.su(ua, kk);
    const V sum = o.ss(e, ua) + o.ss(ua + ua, l1) + l2;
    if (!closing) *diff = e + l1;
    const V fp = half(sum + *diff);
    const V fm = fp - *diff;
    f[i0] = fm;
    f[i1] = l0 - fp - fm;
    f[i2] = fp;
}

// The gradients of a cell held in arrays: g[3 a + b] = d u_b / d x_a, grho[a] = d rho / d x_a.
template <class V>
struct GradArrays {
    const V* gv;
    const V* gr;
    LBM_HD LBM_INLINE V g(int i) const { return gv[i]; }
    LBM_HD LBM_INLINE V grho(int a) const { return gr[a]; }
};

// Collision of one cell (section 5): the raw moments `mo` of the stored deviations, `mac` =
// macro_of() of them, the velocity gradient gp.g(3 a + b) = d u_b / d x_a and the density
// gradient gp.grho(a) (small format; read only with `has_grad`, each where it is used) give
// the 27 post-collision deviations in `f`. Their sum is that of the inputs and their
// momentum is j_a + ra[a], in the integers as they are; ra[a] = su(K_a, rho) is returned,
// K = u - w the kick of the body force (force.md 2.2: the force enters only as the shift
// from w to u, the post-collision first central moments are zero).
// With `check`, R3 and R5 are tested. `gp` is GradArrays or a source that computes each
// gradient from shared memory when it is read (the GPU copy of level_gpu.cu).
template <class V, class GP>
LBM_HD LBM_INLINE void collide_gp(const lbm_int_consts& k, const Rates& rt, const Moments<V>& mo,
                                  const Macro<V>& mac, const GP& gp, bool has_grad, bool check,
                                  V* f, V* ra, uint32_t& flags) {
    const Ops o{k.s, k.w};
    const V m0 = mo.m0;
    const V* j = mo.j;
    const V rho = mac.rho, inv_rho = mac.inv_rho;
    const V* u = mac.u;
    const V* w = mac.w;

    // 5.1: N about the stored velocity w (force.md 2.2): N = P - w_a j_b - w_b (j_a - rho w_a),
    // less drho / 3 on the diagonal. Without a force w = u, the bits of before. rho u is for
    // the defect terms of 5.4, which stay about u.
    const V ru[3] = {o.su(u[0], rho), o.su(u[1], rho), o.su(u[2], rho)};
    const V rw[3] = {o.su(w[0], rho), o.su(w[1], rho), o.su(w[2], rho)};
    const V dr3 = o.su(m0, k.third);
    V nxx = mo.p2[0] - o.ss(w[0], j[0] + j[0] - rw[0]) - dr3;
    V nyy = mo.p2[1] - o.ss(w[1], j[1] + j[1] - rw[1]) - dr3;
    V nzz = mo.p2[2] - o.ss(w[2], j[2] + j[2] - rw[2]) - dr3;
    V nxy = mo.p2[3] - o.ss(w[0], j[1]) - o.ss(w[1], j[0] - rw[0]);
    V nxz = mo.p2[4] - o.ss(w[0], j[2]) - o.ss(w[2], j[0] - rw[0]);
    V nyz = mo.p2[5] - o.ss(w[1], j[2]) - o.ss(w[2], j[1] - rw[1]);
    const V u2[3] = {o.ss(u[0], u[0]), o.ss(u[1], u[1]), o.ss(u[2], u[2])};
    if (check) {
        const int b = k.s - R3_EXP;
        if (outside(raw(nxx), b) | outside(raw(nyy), b) | outside(raw(nzz), b) |
            outside(raw(nxy), b) | outside(raw(nxz), b) | outside(raw(nyz), b)) {
            flags |= RANGE_R3;
        }
    }

    // 5.4: finite-difference stress and blending
    if (k.blend && has_grad) {
        const V tr = gp.g(0) + gp.g(4) + gp.g(8);
        const V cs = -o.uu(rho, rt.t1_3); // -rho / (3 omega1)
        const V cd = cs + cs;
        const V cb = -o.su(tr, o.uu(rho, rt.t2_29)); // -(2 rho / (9 omega2)) trG
        const V tr3 = o.su(tr, k.third);
        const V fxy = o.su(gp.g(1) + gp.g(3), cs);
        const V fxz = o.su(gp.g(2) + gp.g(6), cs);
        const V fyz = o.su(gp.g(5) + gp.g(7), cs);
        V fd[3] = {o.su(gp.g(0) - tr3, cd) + cb, o.su(gp.g(4) - tr3, cd) + cb,
                   o.su(gp.g(8) - tr3, cd) + cb};
        // lattice defect terms
        V r[3];
        for (int a = 0; a < 3; ++a) {
            // (3 rho / 2) u_a^2 G[a][a]
            const V t = o.ss(o.ss(u[a], ru[a]), gp.g(4 * a));
            fd[a] = fd[a] + half(t + t + t);
            // R_a = u_a^3 grho[a]
            r[a] = o.ss(o.ss(u2[a], u[a]), gp.grho(a));
        }
        const V rm = o.su(r[0] + r[1] + r[2], k.third);
        const V rm2 = o.su(rm, rt.t2);
        for (int a = 0; a < 3; ++a) fd[a] = fd[a] + o.su(r[a] - rm, rt.t1) + rm2;
        // N + (1 - sigma) (N_FD - N)
        nxx = nxx + o.su(fd[0] - nxx, k.sigma_c);
        nyy = nyy + o.su(fd[1] - nyy, k.sigma_c);
        nzz = nzz + o.su(fd[2] - nzz, k.sigma_c);
        nxy = nxy + o.su(fxy - nxy, k.sigma_c);
        nxz = nxz + o.su(fxz - nxz, k.sigma_c);
        nyz = nyz + o.su(fyz - nyz, k.sigma_c);
        // R3 again on the blended values, which the products of 5.6 take
        if (check) {
            const int b = k.s - R3_EXP;
            if (outside(raw(nxx), b) | outside(raw(nyy), b) | outside(raw(nzz), b) |
                outside(raw(nxy), b) | outside(raw(nxz), b) | outside(raw(nyz), b)) {
                flags |= RANGE_R3;
            }
        }
    }

    // 5.5: relaxation and Galilean correction
    const V da = nxx - nyy;
    const V db = nxx - nzz;
    const V dt = nxx + nyy + nzz;
    V a_star = o.su(da, rt.omw1);
    V b_star = o.su(db, rt.omw1);
    V t_star = o.su(dt, rt.omw2);
    {
        const V h1 = o.uu(inv_rho, rt.hw1); // omega1 / (2 rho)
        const V h2 = o.uu(inv_rho, rt.hw2);
        const V dx = -o.su(da + db, h1) - o.su(dt, h2);
        const V ya = o.su(da, h1);
        const V yb = o.su(db, h1);
        const V dy = dx + (ya + ya + ya);
        const V dz = dx + (yb + yb + yb);
        const V g1 = o.uu(rho, rt.omhw1); // rho (1 - omega1 / 2)
        const V g2 = o.uu(rho, rt.omhw2);
        const V ex = o.ss(u2[0], dx), ey = o.ss(u2[1], dy), ez = o.ss(u2[2], dz);
        const V ca = o.su(ex - ey, g1);
        const V cb = o.su(ex - ez, g1);
        const V ct = o.su(ex + ey + ez, g2);
        a_star = a_star - (ca + ca + ca);
        b_star = b_star - (cb + cb + cb);
        t_star = t_star - (ct + ct + ct);
    }
    const V A = o.su(a_star + b_star + t_star, k.third) + dr3;
    const V B = o.su(t_star - (a_star + a_star) + b_star, k.third) + dr3;
    const V C = o.su(t_star + a_star - (b_star + b_star), k.third) + dr3;
    const V P = o.su(nxy, rt.omw1);
    const V Qm = o.su(nxz, rt.omw1);
    const V R = o.su(nyz, rt.omw1);

    // 5.1: momentum given by the body force, rho K with K = u - w (force.md 2.4). A zero
    // component skips its product; the product of zero is zero.
    for (int a = 0; a < 3; ++a) {
        const V ka = u[a] - w[a];
        ra[a] = raw(ka) != 0 ? o.su(ka, rho) : V(0);
    }

    // 5.6: post-collision moments of every order; index a + 3 b + 9 c for the orders
    // (a, b, c)
    for (int q = 0; q < Q; ++q) f[q] = V(0);
    f[0] = m0;
    f[2] = A;
    f[6] = B;
    f[18] = C;
    f[4] = P;
    f[10] = Qm;
    f[12] = R;
    const V dr9 = o.su(m0, k.ninth);
    const V ab = o.ss(A, B), ac = o.ss(A, C), bc = o.ss(B, C);
    const V pp = o.ss(P, P), qq = o.ss(Qm, Qm), rr = o.ss(R, R);
    const V pq = o.ss(P, Qm), pr = o.ss(P, R), qr = o.ss(Qm, R);
    const V a2 = o.su(ab + pp + pp + o.su(A + B, k.third) - dr9, inv_rho);
    const V b2 = o.su(ac + qq + qq + o.su(A + C, k.third) - dr9, inv_rho);
    const V c2 = o.su(bc + rr + rr + o.su(B + C, k.third) - dr9, inv_rho);
    const V d1 = o.su(o.ss(A, R) + o.su(R, k.third) + pq + pq, inv_rho);
    const V d2 = o.su(o.ss(B, Qm) + o.su(Qm, k.third) + pr + pr, inv_rho);
    const V d3 = o.su(o.ss(C, P) + o.su(P, k.third) + qr + qr, inv_rho);
    f[8] = a2;
    f[20] = b2;
    f[24] = c2;
    f[14] = d1;
    f[16] = d2;
    f[22] = d3;
    const V x1 = o.ss(R, d1) + o.ss(Qm, d2) + o.ss(P, d3);
    const V x1_2 = x1 + x1;
    const V t1 = o.su(o.ss(A, c2) + o.ss(B, b2) + o.ss(C, a2) + o.su(A + B + C, k.ninth) +
                          o.su(a2 + b2 + c2, k.third) + (x1_2 + x1_2),
                      inv_rho);
    const V inv_rho2 = o.uu(inv_rho, inv_rho);
    const V x2 = o.ss(pq, R);
    const V x2_4 = (x2 + x2) + (x2 + x2);
    const V x3 = o.ss(qq, B) + o.ss(rr, A) + o.ss(pp, C);
    const V x3_2 = x3 + x3;
    const V x4 = o.ss(ab, C);
    const V t2 = o.su(((x2_4 + x2_4) + (x2_4 + x2_4)) + (x3_2 + x3_2) +
                          o.su(pp + qq + rr, k.four_thirds) + (x4 + x4) +
                          o.su(ab + bc + ac, k.two_thirds) + o.su(A + B + C, k.two_ninths),
                      inv_rho2);
    const V t3 = o.su(o.su(m0 - o.ss(m0, m0), k.inv27), inv_rho2);
    f[26] = t1 - t2 + t3;

    // 5.7: inverse transform, x then y then z. In each pass the closing line comes last:
    // its difference is what the other lines that carry the momentum of the axis leave of
    // J = j + ra.
    V diff, closing;
    // x: line (b, c) holds 3 (b + 3 c) + {0, 1, 2}; only line 0 carries the x momentum
    for (int line = 1; line < 9; ++line) {
        inverse_line(o, f, 3 * line, 3 * line + 1, 3 * line + 2, u[0], k.k[0][line], false, &diff);
    }
    closing = j[0] + ra[0];
    inverse_line(o, f, 0, 1, 2, u[0], k.k[0][0], true, &closing);
    // y: line (i, c) holds i + 9 c + {0, 3, 6}; lines 0 to 2 carry the y momentum
    closing = j[1] + ra[1];
    for (int line = 0; line < 9; ++line) {
        if (line == 1) continue;
        const int b = line % 3 + 9 * (line / 3);
        inverse_line(o, f, b, b + 3, b + 6, u[1], k.k[1][line], false, &diff);
        if (line < 3) closing = closing - diff;
    }
    inverse_line(o, f, 1, 4, 7, u[1], k.k[1][1], true, &closing);
    // z: line (i, j) holds i + 3 j + {0, 9, 18}; every line carries the z momentum
    closing = j[2] + ra[2];
    for (int line = 0; line < 9; ++line) {
        if (line == 4) continue;
        inverse_line(o, f, line, line + 9, line + 18, u[2], k.k[2][line], false, &diff);
        closing = closing - diff;
    }
    inverse_line(o, f, 4, 13, 22, u[2], k.k[2][4], true, &closing);

    if (check) {
        uint64_t out = 0;
        for (int q = 0; q < Q; ++q) out |= outside(raw(f[q]), k.s - r5_exp(q));
        if (out) flags |= RANGE_R5;
    }
}

// collide_gp() with the gradients in arrays g[9] and grho[3].
template <class V>
LBM_HD LBM_INLINE void collide(const lbm_int_consts& k, const Rates& rt, const Moments<V>& mo,
                               const Macro<V>& mac, const V* g, const V* grho, bool has_grad,
                               bool check, V* f, V* ra, uint32_t& flags) {
    collide_gp(k, rt, mo, mac, GradArrays<V>{g, grho}, has_grad, check, f, ra, flags);
}

} // namespace ik
} // namespace lbm
