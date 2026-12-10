// The integer time step of docs/spec/fixedpoint.md, per cell: (a) density and velocity into
// M; (b) gradients from the neighbours' M, collision, push into F_dst with the wall rule.
// MSVC compiles this for the CPU and nvcc for the GPU; both give the bits of the Rust
// reference in crates/lbm-fxexp (tests/bitwise.rs). The section numbers in the comments are
// those of the spec.
//
// Two binary points: the small format with `s` fractional bits (stored deviations, moments,
// velocity, gradients, wall velocities, acceleration) and the unit format with `w` bits
// (density, its reciprocal, the constants).
//
// A value is held as its two's-complement bit pattern in an unsigned 64-bit integer, so
// that addition, subtraction and small integer multiples wrap instead of being undefined
// when a cell is outside the range of section 9. Products and halving read the pattern as
// signed.
//
// What a cell of a smooth flow away from walls never executes is kept out of line (the
// moving-wall term, the wall formula of the gradient, the subgrid viscosity), and the range
// checks are written without branches: on the GPU the kernel is several times slower when
// that code is inlined into the main path, although it does not run
// (docs/reports/fixedpoint.md).
#pragma once

#include "../fxk_capi.h"
#include "platform.h"

namespace fxk {

using fx = uint64_t;

constexpr int Q = 27;
constexpr int Q_REST = 13;
constexpr int PATCH_CELLS = 64;
constexpr int NBR = 27;
constexpr int NBR_SELF = 13;
constexpr uint8_t FLAG_FLUID = 0;
constexpr uint8_t FLAG_INACTIVE = 255;
constexpr size_t F_PER_PATCH = (size_t)Q * PATCH_CELLS;
constexpr size_t M_PER_PATCH = (size_t)4 * PATCH_CELLS;

// round(a b / 2^shift), ties toward +infinity, for 1 <= shift <= 63: the low 64 bits.
FXK_HD FXK_INLINE fx mul(fx a, fx b, int shift) {
#if FXK_ON_DEVICE
    const uint64_t lo = a * b;
    const uint64_t hi = (uint64_t)__mul64hi((int64_t)a, (int64_t)b);
#elif defined(_MSC_VER)
    int64_t hi_s;
    const uint64_t lo = (uint64_t)_mul128((int64_t)a, (int64_t)b, &hi_s);
    const uint64_t hi = (uint64_t)hi_s;
#else
    const __int128 p = (__int128)(int64_t)a * (__int128)(int64_t)b;
    const uint64_t lo = (uint64_t)p;
    const uint64_t hi = (uint64_t)(p >> 64);
#endif
    const uint64_t lo_r = lo + ((uint64_t)1 << (shift - 1));
    const uint64_t hi_r = hi + (uint64_t)(lo_r < lo);
    return (lo_r >> shift) | (hi_r << (64 - shift));
}

// Half, rounded to nearest with ties to even.
FXK_HD FXK_INLINE fx half(fx v) {
    const fx q = (fx)((int64_t)v >> 1);
    return q + (v & q & 1);
}

// A product on a path that is rarely taken: not inlined.
static FXK_HD FXK_NOINLINE fx mul_cold(fx a, fx b, int shift) { return mul(a, b, shift); }

// |v| as an unsigned number (2^63 for the most negative value), without a branch.
FXK_HD FXK_INLINE uint64_t magnitude(fx v) {
    const fx sign = (fx)((int64_t)v >> 63);
    return (v ^ sign) - sign;
}

FXK_HD FXK_INLINE uint64_t larger(uint64_t a, uint64_t b) { return a > b ? a : b; }

// Whether |v| exceeds `limit`.
FXK_HD FXK_INLINE bool exceeds(fx v, uint64_t limit) { return magnitude(v) > limit; }

// The value 2^(s - bits): a limit of 2^-bits in the small format. Formats that cannot hold
// it have no limit.
FXK_HD FXK_INLINE uint64_t limit(const fxk_consts& k, int bits) {
    return k.s >= bits ? (uint64_t)1 << (k.s - bits) : ~(uint64_t)0;
}

// The value 3 2^(s - bits): a limit of 3 2^-bits in the small format.
FXK_HD FXK_INLINE uint64_t limit3(const fxk_consts& k, int bits) {
    return k.s >= bits ? (uint64_t)3 << (k.s - bits) : ~(uint64_t)0;
}

// The value 5 2^(s - bits): a limit of 5 2^-bits in the small format (R1 is 5/8).
FXK_HD FXK_INLINE uint64_t limit5(const fxk_consts& k, int bits) {
    return k.s >= bits ? (uint64_t)5 << (k.s - bits) : ~(uint64_t)0;
}

// The value 13 2^(s - bits): R2 on the stored velocity w is 13/16 (docs/spec/force.md 2.4).
FXK_HD FXK_INLINE uint64_t limit13(const fxk_consts& k, int bits) {
    return k.s >= bits ? (uint64_t)13 << (k.s - bits) : ~(uint64_t)0;
}

// The three products of the kernel, named by the formats of their operands.
struct Ops {
    int s;
    int w;
    // small x small -> small
    FXK_HD FXK_INLINE fx ss(fx a, fx b) const { return mul(a, b, s); }
    // small x unit -> small
    FXK_HD FXK_INLINE fx su(fx a, fx u) const { return mul(a, u, w); }
    // unit x unit -> unit
    FXK_HD FXK_INLINE fx uu(fx a, fx b) const { return mul(a, b, w); }
};

// Raw moments of order 0 to 2 of the 27 stored values: integer sums (4.1, 5.1).
struct Moments {
    fx m0;
    fx j[3];
    fx p2[6]; // xx, yy, zz, xy, xz, yz
};

FXK_HD FXK_INLINE Moments raw_moments(const fx* f) {
    // sums over x of each (y, z) row: orders 0, 1, 2 in x
    fx s0[9], s1[9], s2[9];
    for (int r = 0; r < 9; ++r) {
        const fx fm = f[3 * r], f0 = f[3 * r + 1], fp = f[3 * r + 2];
        s2[r] = fp + fm;
        s1[r] = fp - fm;
        s0[r] = s2[r] + f0;
    }
    // sums over y for each z
    fx a00[3], a01[3], a02[3], a10[3], a11[3], a20[3];
    for (int k = 0; k < 3; ++k) {
        const int r = 3 * k;
        a02[k] = s0[r + 2] + s0[r];
        a01[k] = s0[r + 2] - s0[r];
        a00[k] = a02[k] + s0[r + 1];
        a10[k] = s1[r] + s1[r + 1] + s1[r + 2];
        a11[k] = s1[r + 2] - s1[r];
        a20[k] = s2[r] + s2[r + 1] + s2[r + 2];
    }
    Moments mo;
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
FXK_HD FXK_INLINE fx to_unit(const fxk_consts& k, fx v) {
    if (k.w >= k.s) return v << (k.w - k.s);
    const int shift = k.s - k.w;
    return (fx)((int64_t)(v + ((fx)1 << (shift - 1))) >> shift);
}

// rho and 1 / rho in the unit format from the density deviation in the small format (4.2).
// The reciprocal is (1 - d)(1 + d^2)(1 + d^4)(1 + d^8)(1 + d^16)(1 + d^32)(1 + d^64) with
// d = rho - 1: twelve products, no division.
FXK_HD FXK_INLINE void density(const fxk_consts& k, const Ops& o, fx drho, fx& rho,
                               fx& inv_rho) {
    const fx d = to_unit(k, drho);
    rho = (fx)k.one + d;
    fx x = (fx)k.one - d;
    fx p = o.uu(d, d);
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

// The ten coefficients that depend on the relaxation rates (5.3).
struct Coef {
    fx one_m_w1, one_m_w2;
    fx inv_w1, inv_w2;
    fx inv_3w1, two_9w2;
    fx half_w1, half_w2;
    fx one_m_hw1, one_m_hw2;
};

FXK_HD FXK_INLINE Coef constant_coef(const fxk_consts& k) {
    return Coef{(fx)k.one_m_w1,  (fx)k.one_m_w2, (fx)k.inv_w1,    (fx)k.inv_w2,   (fx)k.inv_3w1,
                (fx)k.two_9w2,   (fx)k.half_w1,  (fx)k.half_w2,   (fx)k.one_m_hw1, (fx)k.one_m_hw2};
}

// WALE subgrid viscosity in fp64 from the integer velocity gradient gab = d u_b / d x_a
// (section 8). Only + - * / and sqrt in the order of the spec, without fused multiply-add,
// so the CPU, the GPU and the Rust reference give the same bits. Not inlined and with
// scalar arguments only, so that the collision keeps its values in registers.
static FXK_HD FXK_NOINLINE double wale_nu_t(double small_ulp, double c_w, fx gxx, fx gxy, fx gxz,
                                            fx gyx, fx gyy, fx gyz, fx gzx, fx gzy, fx gzz) {
    // g_ij = d u_i / d x_j
    const double g00 = (double)(int64_t)gxx * small_ulp;
    const double g01 = (double)(int64_t)gyx * small_ulp;
    const double g02 = (double)(int64_t)gzx * small_ulp;
    const double g10 = (double)(int64_t)gxy * small_ulp;
    const double g11 = (double)(int64_t)gyy * small_ulp;
    const double g12 = (double)(int64_t)gzy * small_ulp;
    const double g20 = (double)(int64_t)gxz * small_ulp;
    const double g21 = (double)(int64_t)gyz * small_ulp;
    const double g22 = (double)(int64_t)gzz * small_ulp;
    const double s01 = 0.5 * (g01 + g10);
    const double s02 = 0.5 * (g02 + g20);
    const double s12 = 0.5 * (g12 + g21);
    const double h00 = g00 * g00 + g01 * g10 + g02 * g20;
    const double h01 = g00 * g01 + g01 * g11 + g02 * g21;
    const double h02 = g00 * g02 + g01 * g12 + g02 * g22;
    const double h10 = g10 * g00 + g11 * g10 + g12 * g20;
    const double h11 = g10 * g01 + g11 * g11 + g12 * g21;
    const double h12 = g10 * g02 + g11 * g12 + g12 * g22;
    const double h20 = g20 * g00 + g21 * g10 + g22 * g20;
    const double h21 = g20 * g01 + g21 * g11 + g22 * g21;
    const double h22 = g20 * g02 + g21 * g12 + g22 * g22;
    const double tr3 = (h00 + h11 + h22) / 3.0;
    const double d00 = h00 - tr3, d11 = h11 - tr3, d22 = h22 - tr3;
    const double d01 = 0.5 * (h01 + h10);
    const double d02 = 0.5 * (h02 + h20);
    const double d12 = 0.5 * (h12 + h21);
    const double sdsd =
        (d00 * d00 + d11 * d11 + d22 * d22) + 2.0 * (d01 * d01 + d02 * d02 + d12 * d12);
    const double ss =
        (g00 * g00 + g11 * g11 + g22 * g22) + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12);
    const double op1 = sdsd * sqrt(sdsd);
    const double op2 = (ss * ss) * sqrt(ss) + sdsd * sqrt(sqrt(sdsd));
    return ((c_w * c_w) * op1) / (op2 + 1e-30);
}

// The coefficients of a cell of a run with the subgrid model (section 8). A cell that fails
// the check R4 keeps the constants and `*in_range` becomes false: its fp64 values are not
// converted, because a conversion outside the integer range is undefined.
FXK_HD FXK_INLINE Coef wale_coef(const fxk_consts& k, const Ops& o, const fx* g, bool* in_range) {
    Coef c = constant_coef(k);
    const double nu_eff = k.nu + wale_nu_t(k.small_ulp, k.c_w, g[0], g[1], g[2], g[3], g[4], g[5],
                                           g[6], g[7], g[8]);
    *in_range = nu_eff <= 0.125 && (k.omega2_given || k.r_zeta * nu_eff <= 0.125);
    if (!*in_range) return c;
    const double tau1 = 3.0 * nu_eff + 0.5;
    c.inv_w1 = (fx)(int64_t)(tau1 * k.unit_scale);
    c.half_w1 = (fx)(int64_t)((0.5 / tau1) * k.unit_scale);
    c.one_m_hw1 = (fx)k.one - c.half_w1;
    c.one_m_w1 = c.one_m_hw1 - c.half_w1;
    c.inv_3w1 = o.uu(c.inv_w1, (fx)k.third);
    if (!k.omega2_given) {
        const double tau2 = 4.5 * (k.r_zeta * nu_eff) + 0.5;
        c.inv_w2 = (fx)(int64_t)(tau2 * k.unit_scale);
        c.half_w2 = (fx)(int64_t)((0.5 / tau2) * k.unit_scale);
        c.one_m_hw2 = (fx)k.one - c.half_w2;
        c.one_m_w2 = c.one_m_hw2 - c.half_w2;
        c.two_9w2 = o.uu(c.inv_w2, (fx)k.two_ninths);
    }
    return c;
}

// One line of the inverse transform (5.7): the moments l0, l1, l2 about `ua` become the
// values at -1, 0, +1. With `closing`, f(+1) - f(-1) is set to `*diff` instead of computed;
// otherwise the computed difference is returned in `*diff`.
FXK_HD FXK_INLINE void inverse_line(const Ops& o, fx* f, int i0, int i1, int i2, fx ua, fx kk,
                                    bool closing, fx* diff) {
    const fx l0 = f[i0], l1 = f[i1], l2 = f[i2];
    // (m0 + K) u
    fx e = o.ss(l0, ua);
    if (kk != 0) e += o.su(ua, kk);
    const fx sum = o.ss(e, ua) + o.ss(ua + ua, l1) + l2;
    if (!closing) *diff = e + l1;
    const fx fp = half(sum + *diff);
    const fx fm = fp - *diff;
    f[i0] = fm;
    f[i1] = l0 - fp - fm;
    f[i2] = fp;
}

// Weight class of direction q for the check R5: the number of nonzero velocity components,
// 0 for the rest, 1 for the faces, 2 for the edges, 3 for the corners.
FXK_HD constexpr int stored_class(int q) {
    return (q % 3 != 1) + ((q / 3) % 3 != 1) + (q / 9 != 1);
}

// The largest magnitude a stored value of a weight class may have (check R5): 1/2, 1/4,
// 1/8, 1/32.
FXK_HD FXK_INLINE uint64_t stored_limit(const fxk_consts& k, int cls) {
    return limit(k, cls == 0 ? 1 : cls == 1 ? 2 : cls == 2 ? 3 : 5);
}

// Collision of one cell (section 5): the raw moments `mo` of the stored deviations and, with
// `has_grad`, the velocity gradient g[3 a + b] = d u_b / d x_a and the density gradient
// grho[a] give the 27 post-collision deviations in `f` and the density in `*rho_out`.
// Returns the bits of the checks R3 to R5 that failed (0 without CHECK).
template <bool CHECK>
FXK_HD FXK_INLINE uint32_t collide(const fxk_consts& k, const Moments& mo, bool has_grad,
                                   const fx* g, const fx* grho, fx* f, fx* rho_out) {
    const Ops o{k.s, k.w};
    uint32_t bits = 0;
    const fx m0 = mo.m0;
    const fx* j = mo.j;

    fx rho, inv_rho;
    density(k, o, m0, rho, inv_rho);
    *rho_out = rho;
    // the stored velocity w = j / rho and u = w + K (docs/spec/force.md 2.2)
    const fx w[3] = {o.su(j[0], inv_rho), o.su(j[1], inv_rho), o.su(j[2], inv_rho)};
    const fx u[3] = {w[0] + (fx)k.kick[0], w[1] + (fx)k.kick[1], w[2] + (fx)k.kick[2]};
    // rho K = rho (u - w): what the collision adds to the momentum. A zero component skips
    // its product.
    fx ra[3];
    for (int a = 0; a < 3; ++a) {
        const fx ka = u[a] - w[a];
        ra[a] = ka == 0 ? 0 : o.su(ka, rho);
    }
    // rho u for the defect terms, which stay about u; rho w and the central second moments
    // about the stored velocity, P - w_a j_b - w_b (j_a - rho w_a). Without a force w = u.
    const fx ru[3] = {o.su(u[0], rho), o.su(u[1], rho), o.su(u[2], rho)};
    const fx rw[3] = {o.su(w[0], rho), o.su(w[1], rho), o.su(w[2], rho)};
    const fx dr3 = o.su(m0, (fx)k.third);
    fx nxx = mo.p2[0] - o.ss(w[0], j[0] + j[0] - rw[0]) - dr3;
    fx nyy = mo.p2[1] - o.ss(w[1], j[1] + j[1] - rw[1]) - dr3;
    fx nzz = mo.p2[2] - o.ss(w[2], j[2] + j[2] - rw[2]) - dr3;
    fx nxy = mo.p2[3] - o.ss(w[0], j[1]) - o.ss(w[1], j[0] - rw[0]);
    fx nxz = mo.p2[4] - o.ss(w[0], j[2]) - o.ss(w[2], j[0] - rw[0]);
    fx nyz = mo.p2[5] - o.ss(w[1], j[2]) - o.ss(w[2], j[1] - rw[1]);
    // R3 on the largest of the six, before and after blending, kept for the end
    uint64_t stress =
        CHECK ? larger(larger(larger(magnitude(nxx), magnitude(nyy)),
                              larger(magnitude(nzz), magnitude(nxy))),
                       larger(magnitude(nxz), magnitude(nyz)))
              : 0;
    const fx u2[3] = {o.ss(u[0], u[0]), o.ss(u[1], u[1]), o.ss(u[2], u[2])};

    // 5.3 coefficients of the relaxation rates
    Coef c = constant_coef(k);
    if (k.wale && has_grad) {
        bool in_range;
        c = wale_coef(k, o, g, &in_range);
        if (CHECK && !in_range) bits |= FXK_RANGE_VISCOSITY;
    }

    // 5.4 finite-difference stress and blending
    if (k.blend && has_grad) {
        const fx tr = g[0] + g[4] + g[8];
        const fx cs = (fx)0 - o.uu(rho, c.inv_3w1); // -rho / (3 omega1)
        const fx cd = cs + cs;
        const fx cb = (fx)0 - o.su(tr, o.uu(rho, c.two_9w2)); // -(2 rho / (9 omega2)) trG
        const fx tr3 = o.su(tr, (fx)k.third);
        const fx fxy = o.su(g[1] + g[3], cs);
        const fx fxz = o.su(g[2] + g[6], cs);
        const fx fyz = o.su(g[5] + g[7], cs);
        fx fd[3] = {o.su(g[0] - tr3, cd) + cb, o.su(g[4] - tr3, cd) + cb,
                    o.su(g[8] - tr3, cd) + cb};
        if (k.correction && k.defect) {
            fx r[3];
            for (int a = 0; a < 3; ++a) {
                // (3 rho / 2) u_a^2 G[a][a]
                const fx t = o.ss(o.ss(u[a], ru[a]), g[4 * a]);
                fd[a] += half(t + t + t);
                // R_a = u_a^3 grho[a]
                r[a] = o.ss(o.ss(u2[a], u[a]), grho[a]);
            }
            const fx rm = o.su(r[0] + r[1] + r[2], (fx)k.third);
            const fx rm2 = o.su(rm, c.inv_w2);
            for (int a = 0; a < 3; ++a) fd[a] += o.su(r[a] - rm, c.inv_w1) + rm2;
        }
        // sigma N + (1 - sigma) N_FD = N + (1 - sigma) (N_FD - N)
        nxx += o.su(fd[0] - nxx, (fx)k.sigma_c);
        nyy += o.su(fd[1] - nyy, (fx)k.sigma_c);
        nzz += o.su(fd[2] - nzz, (fx)k.sigma_c);
        nxy += o.su(fxy - nxy, (fx)k.sigma_c);
        nxz += o.su(fxz - nxz, (fx)k.sigma_c);
        nyz += o.su(fyz - nyz, (fx)k.sigma_c);
        if (CHECK) {
            stress = larger(stress, larger(larger(larger(magnitude(nxx), magnitude(nyy)),
                                                  larger(magnitude(nzz), magnitude(nxy))),
                                           larger(magnitude(nxz), magnitude(nyz))));
        }
    }

    // 5.5 relaxation and Galilean correction
    const fx da = nxx - nyy;
    const fx db = nxx - nzz;
    const fx dt = nxx + nyy + nzz;
    fx a_star = o.su(da, c.one_m_w1);
    fx b_star = o.su(db, c.one_m_w1);
    fx t_star = o.su(dt, c.one_m_w2);
    if (k.correction) {
        const fx h1 = o.uu(c.half_w1, inv_rho); // omega1 / (2 rho)
        const fx h2 = o.uu(c.half_w2, inv_rho);
        const fx dx = (fx)0 - o.su(da + db, h1) - o.su(dt, h2);
        const fx ya = o.su(da, h1);
        const fx yb = o.su(db, h1);
        const fx dy = dx + ya + ya + ya;
        const fx dz = dx + yb + yb + yb;
        const fx g1 = o.uu(rho, c.one_m_hw1); // rho (1 - omega1 / 2)
        const fx g2 = o.uu(rho, c.one_m_hw2);
        const fx ex = o.ss(u2[0], dx), ey = o.ss(u2[1], dy), ez = o.ss(u2[2], dz);
        const fx ca = o.su(ex - ey, g1);
        const fx cb = o.su(ex - ez, g1);
        const fx ct = o.su(ex + ey + ez, g2);
        a_star -= ca + ca + ca;
        b_star -= cb + cb + cb;
        t_star -= ct + ct + ct;
    }

    // post-collision second moments
    const fx A = o.su(a_star + b_star + t_star, (fx)k.third) + dr3;
    const fx B = o.su(t_star - (a_star + a_star) + b_star, (fx)k.third) + dr3;
    const fx C = o.su(t_star + a_star - (b_star + b_star), (fx)k.third) + dr3;
    const fx P = o.su(nxy, c.one_m_w1);
    const fx Qm = o.su(nxz, c.one_m_w1);
    const fx R = o.su(nyz, c.one_m_w1);

    // 5.6 post-collision moments of every order; index a + 3 b + 9 c for the orders
    // (a, b, c). The first central moments are zero (docs/spec/force.md 2.2).
    for (int q = 0; q < Q; ++q) f[q] = 0;
    f[0] = m0;
    f[2] = A;
    f[6] = B;
    f[18] = C;
    f[4] = P;
    f[10] = Qm;
    f[12] = R;
    const fx dr9 = o.su(m0, (fx)k.ninth);
    const fx ab = o.ss(A, B), ac = o.ss(A, C), bc = o.ss(B, C);
    const fx pp = o.ss(P, P), qq = o.ss(Qm, Qm), rr = o.ss(R, R);
    const fx pq = o.ss(P, Qm), pr = o.ss(P, R), qr = o.ss(Qm, R);
    const fx a2 = o.su(ab + pp + pp + o.su(A + B, (fx)k.third) - dr9, inv_rho);
    const fx b2 = o.su(ac + qq + qq + o.su(A + C, (fx)k.third) - dr9, inv_rho);
    const fx c2 = o.su(bc + rr + rr + o.su(B + C, (fx)k.third) - dr9, inv_rho);
    const fx d1 = o.su(o.ss(A, R) + o.su(R, (fx)k.third) + pq + pq, inv_rho);
    const fx d2 = o.su(o.ss(B, Qm) + o.su(Qm, (fx)k.third) + pr + pr, inv_rho);
    const fx d3 = o.su(o.ss(C, P) + o.su(P, (fx)k.third) + qr + qr, inv_rho);
    f[8] = a2;
    f[20] = b2;
    f[24] = c2;
    f[14] = d1;
    f[16] = d2;
    f[22] = d3;
    const fx t1 =
        o.su(o.ss(A, c2) + o.ss(B, b2) + o.ss(C, a2) + o.su(A + B + C, (fx)k.ninth) +
                 o.su(a2 + b2 + c2, (fx)k.third) + 4 * (o.ss(R, d1) + o.ss(Qm, d2) + o.ss(P, d3)),
             inv_rho);
    const fx inv_rho2 = o.uu(inv_rho, inv_rho);
    const fx t2 =
        o.su(16 * o.ss(pq, R) + 4 * (o.ss(qq, B) + o.ss(rr, A) + o.ss(pp, C)) +
                 o.su(pp + qq + rr, (fx)k.four_thirds) + 2 * o.ss(ab, C) +
                 o.su(ab + bc + ac, (fx)k.two_thirds) + o.su(A + B + C, (fx)k.two_ninths),
             inv_rho2);
    const fx t3 = o.su(o.su(m0 - o.ss(m0, m0), (fx)k.inv27), inv_rho2);
    f[26] = t1 - t2 + t3;

    // 5.7 inverse transform, x then y then z. In each pass the closing line comes last: its
    // difference is what the lines that carry the momentum of the axis leave of j + rho a,
    // so the three momentum sums are exact.
    fx diff, closing;
    // x: line (b, c) holds 3 (b + 3 c) + {0, 1, 2}; only line 0 carries the x momentum
    for (int line = 1; line < 9; ++line) {
        inverse_line(o, f, 3 * line, 3 * line + 1, 3 * line + 2, u[0], (fx)k.k[0][line], false,
                     &diff);
    }
    closing = j[0] + ra[0];
    inverse_line(o, f, 0, 1, 2, u[0], (fx)k.k[0][0], true, &closing);
    // y: line (a, c) holds a + 9 c + {0, 3, 6}; lines 0 to 2 carry the y momentum
    closing = j[1] + ra[1];
    for (int line = 0; line < 9; ++line) {
        if (line == 1) continue;
        const int b = line % 3 + 9 * (line / 3);
        inverse_line(o, f, b, b + 3, b + 6, u[1], (fx)k.k[1][line], false, &diff);
        if (line < 3) closing -= diff;
    }
    inverse_line(o, f, 1, 4, 7, u[1], (fx)k.k[1][1], true, &closing);
    // z: line (a, b) holds a + 3 b + {0, 9, 18}; every line carries the z momentum
    closing = j[2] + ra[2];
    for (int line = 0; line < 9; ++line) {
        if (line == 4) continue;
        inverse_line(o, f, line, line + 9, line + 18, u[2], (fx)k.k[2][line], false, &diff);
        closing -= diff;
    }
    inverse_line(o, f, 4, 13, 22, u[2], (fx)k.k[2][4], true, &closing);

    if (CHECK) {
        // R5 on the largest value of each weight class
        uint64_t top0 = 0, top1 = 0, top2 = 0, top3 = 0;
#define FXK_TOP(QD)                                              \
    if constexpr (stored_class(QD) == 0) {                       \
        top0 = larger(top0, magnitude(f[QD]));                   \
    } else if constexpr (stored_class(QD) == 1) {                \
        top1 = larger(top1, magnitude(f[QD]));                   \
    } else if constexpr (stored_class(QD) == 2) {                \
        top2 = larger(top2, magnitude(f[QD]));                   \
    } else {                                                     \
        top3 = larger(top3, magnitude(f[QD]));                   \
    }
        FXK_TOP(0) FXK_TOP(1) FXK_TOP(2) FXK_TOP(3) FXK_TOP(4) FXK_TOP(5) FXK_TOP(6)
        FXK_TOP(7) FXK_TOP(8) FXK_TOP(9) FXK_TOP(10) FXK_TOP(11) FXK_TOP(12) FXK_TOP(13)
        FXK_TOP(14) FXK_TOP(15) FXK_TOP(16) FXK_TOP(17) FXK_TOP(18) FXK_TOP(19) FXK_TOP(20)
        FXK_TOP(21) FXK_TOP(22) FXK_TOP(23) FXK_TOP(24) FXK_TOP(25) FXK_TOP(26)
#undef FXK_TOP
        const bool stored = (top0 > stored_limit(k, 0)) | (top1 > stored_limit(k, 1)) |
                            (top2 > stored_limit(k, 2)) | (top3 > stored_limit(k, 3));
        bits |= (stress > limit(k, 2) ? FXK_RANGE_STRESS : 0u) | (stored ? FXK_RANGE_STORED : 0u);
    }
    return bits;
}

// Loads the 27 stored values of cell (p, c).
FXK_HD FXK_INLINE void load_cell(const fxk_view& v, uint32_t p, uint32_t c, fx* f) {
    const size_t base = (size_t)p * F_PER_PATCH + c;
    for (int q = 0; q < Q; ++q) f[q] = (fx)v.f_src[base + (size_t)q * PATCH_CELLS];
}

// Phase (a) for one cell (section 4): drho and u = w + K of a fluid cell, zero and the wall
// velocity of a solid cell; an inactive cell is left alone. Returns the bits of the checks R1
// and R2 (R2 on u and on the stored velocity w) that failed (0 without CHECK).
template <bool CHECK>
FXK_HD FXK_INLINE uint32_t macro_cell(const fxk_view& v, const fxk_consts& k, uint32_t p,
                                      uint32_t c) {
    const uint8_t flag = v.flags[(size_t)p * PATCH_CELLS + c];
    if (flag == FLAG_INACTIVE) return 0;
    int64_t* m = v.m + (size_t)p * M_PER_PATCH + c;
    if (flag != FLAG_FLUID) {
        const int64_t* uw = v.wall_u + (size_t)3 * (flag - 1);
        m[0] = 0;
        m[PATCH_CELLS] = uw[0];
        m[2 * PATCH_CELLS] = uw[1];
        m[3 * PATCH_CELLS] = uw[2];
        return 0;
    }
    fx f[Q];
    load_cell(v, p, c, f);
    const Moments mo = raw_moments(f);
    const Ops o{k.s, k.w};
    fx rho, inv_rho;
    density(k, o, mo.m0, rho, inv_rho);
    const fx w[3] = {o.su(mo.j[0], inv_rho), o.su(mo.j[1], inv_rho), o.su(mo.j[2], inv_rho)};
    const fx u[3] = {w[0] + (fx)k.kick[0], w[1] + (fx)k.kick[1], w[2] + (fx)k.kick[2]};
    m[0] = (int64_t)mo.m0;
    m[PATCH_CELLS] = (int64_t)u[0];
    m[2 * PATCH_CELLS] = (int64_t)u[1];
    m[3 * PATCH_CELLS] = (int64_t)u[2];
    uint32_t bits = 0;
    if (CHECK) {
        if (exceeds(mo.m0, limit5(k, 3))) bits |= FXK_RANGE_DENSITY;
        const uint64_t lim = limit3(k, 2);
        const uint64_t lim_w = limit13(k, 4);
        if (exceeds(u[0], lim) || exceeds(u[1], lim) || exceeds(u[2], lim) ||
            exceeds(w[0], lim_w) || exceeds(w[1], lim_w) || exceeds(w[2], lim_w)) {
            bits |= FXK_RANGE_VELOCITY;
        }
    }
    return bits;
}

// The gradients along one axis at fluid cell (p, c) from the neighbours' M (5.2):
// g[b] = d u_b / d x_axis and *grho = d rho / d x_axis.
FXK_HD FXK_INLINE void gradient_axis(const fxk_view& v, const fxk_consts& k, uint32_t p,
                                     uint32_t c, int axis, fx* g, fx* grho) {
    const uint32_t stride = 1u << (2 * axis);
    const uint32_t coord = (c >> (2 * axis)) & 3u;
    const int slot = axis == 0 ? 1 : axis == 1 ? 3 : 9;
    // the centre slot of the neighbour table holds p itself
    const bool first = coord == 0, last = coord == 3;
    const int64_t pm = v.nbr[(size_t)p * NBR + (first ? NBR_SELF - slot : NBR_SELF)];
    const int64_t pp = v.nbr[(size_t)p * NBR + (last ? NBR_SELF + slot : NBR_SELF)];
    const uint32_t cm = first ? c + 3 * stride : c - stride;
    const uint32_t cp = last ? c - 3 * stride : c + stride;
    g[0] = 0;
    g[1] = 0;
    g[2] = 0;
    *grho = 0;
    if (pm < 0 || pp < 0) return;
    const uint8_t flag_m = v.flags[(size_t)pm * PATCH_CELLS + cm];
    const uint8_t flag_p = v.flags[(size_t)pp * PATCH_CELLS + cp];
    if (flag_m == FLAG_INACTIVE || flag_p == FLAG_INACTIVE) return;
    const int64_t* mm = v.m + (size_t)pm * M_PER_PATCH + cm;
    const int64_t* mp = v.m + (size_t)pp * M_PER_PATCH + cp;
    const int64_t* mc = v.m + (size_t)p * M_PER_PATCH + c;
    const bool solid_m = flag_m != FLAG_FLUID, solid_p = flag_p != FLAG_FLUID;
    for (int b = 0; b < 3; ++b) {
        const size_t at = (size_t)(1 + b) * PATCH_CELLS;
        const fx um = (fx)mm[at], up = (fx)mp[at], uc = (fx)mc[at];
        if (!solid_m && !solid_p) {
            g[b] = half(up - um);
        } else if (solid_m && !solid_p) {
            // -(4/3) u_w + u + (1/3) u_p, with the wall velocity u_w in the solid cell's M
            g[b] = (uc - um) + mul_cold(up - um, (fx)k.third, k.w);
        } else if (!solid_m) {
            g[b] = (up - uc) + mul_cold(up - um, (fx)k.third, k.w);
        } else {
            g[b] = up - um;
        }
    }
    if (!solid_m && !solid_p) {
        *grho = half((fx)mp[0] - (fx)mm[0]);
    } else if (solid_m && !solid_p) {
        *grho = half((fx)mp[0] - (fx)mc[0]);
    } else if (!solid_m) {
        *grho = half((fx)mc[0] - (fx)mm[0]);
    }
}

// The moving-wall term sym(cu, rho * c6) of section 6: the product is rounded on the
// magnitude, so that opposite c . u_w give opposite terms.
static FXK_HD FXK_NOINLINE fx wall_term(fx cu, fx rho, fx c6, int w) {
    const fx r6 = mul(rho, c6, w);
    const bool negative = (int64_t)cu < 0;
    const fx term = mul(negative ? (fx)0 - cu : cu, r6, w);
    return negative ? (fx)0 - term : term;
}

// Sends the post-collision value of direction QD from cell (p, c) (section 6). A fluid
// target takes the value; a missing patch or an inactive target drops it; a solid target
// sends it back into the opposite direction of the sender with the moving-wall term, for
// which `rho` is the sender's density. Returns the bit of the check R5 when the reflected
// value fails it (0 without CHECK).
template <int QD, bool CHECK>
FXK_HD FXK_INLINE uint32_t push_dir(const fxk_view& v, const fxk_consts& k, uint32_t p,
                                    uint32_t c, fx value, fx rho) {
    if constexpr (QD == Q_REST) {
        v.f_dst[((size_t)p * Q + Q_REST) * PATCH_CELLS + c] = (int64_t)value;
        return 0;
    } else {
        constexpr int cx = QD % 3 - 1, cy = (QD / 3) % 3 - 1, cz = QD / 9 - 1;
        const int x = (int)(c & 3u) + cx;
        const int y = (int)((c >> 2) & 3u) + cy;
        const int z = (int)(c >> 4) + cz;
        const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
        const uint32_t tc = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
        const int64_t pn = v.nbr[(size_t)p * NBR + slot];
        if (pn < 0) return 0;
        const uint8_t flag = v.flags[(size_t)pn * PATCH_CELLS + tc];
        if (flag == FLAG_FLUID) {
            v.f_dst[((size_t)pn * Q + QD) * PATCH_CELLS + tc] = (int64_t)value;
            return 0;
        }
        if (flag == FLAG_INACTIVE) return 0;
        const int64_t* uw = v.wall_u + (size_t)3 * (flag - 1);
        fx cu = 0;
        if constexpr (cx != 0) cu = cx > 0 ? cu + (fx)uw[0] : cu - (fx)uw[0];
        if constexpr (cy != 0) cu = cy > 0 ? cu + (fx)uw[1] : cu - (fx)uw[1];
        if constexpr (cz != 0) cu = cz > 0 ? cu + (fx)uw[2] : cu - (fx)uw[2];
        constexpr int nonzero = (cx != 0) + (cy != 0) + (cz != 0);
        // 6 w_q
        const fx c6 = nonzero == 1 ? (fx)k.four_ninths : nonzero == 2 ? (fx)k.ninth : (fx)k.inv36;
        const fx back = value - wall_term(cu, rho, c6, k.w);
        v.f_dst[((size_t)p * Q + (Q - 1 - QD)) * PATCH_CELLS + c] = (int64_t)back;
        if (CHECK && exceeds(back, stored_limit(k, stored_class(QD)))) return FXK_RANGE_STORED;
        return 0;
    }
}

// Phase (b) for one cell. Returns the bits of the checks R3 to R5 that failed (0 without
// CHECK). In the stream-only mode nothing is computed and a wall reflects with density 1.
template <bool CHECK>
FXK_HD FXK_INLINE uint32_t collide_push_cell(const fxk_view& v, const fxk_consts& k, uint32_t p,
                                             uint32_t c) {
    if (v.flags[(size_t)p * PATCH_CELLS + c] != FLAG_FLUID) return 0;
    fx f[Q];
    load_cell(v, p, c, f);
    fx rho = (fx)k.one;
    uint32_t bits = 0;
    if (k.mode != FXK_MODE_STREAM_ONLY) {
        const Moments mo = raw_moments(f);
        fx g[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        fx grho[3] = {0, 0, 0};
        if (k.grad) {
            gradient_axis(v, k, p, c, 0, g, grho);
            gradient_axis(v, k, p, c, 1, g + 3, grho + 1);
            gradient_axis(v, k, p, c, 2, g + 6, grho + 2);
        }
        bits = collide<CHECK>(k, mo, k.grad != 0, g, grho, f, &rho);
    }
#define FXK_PUSH(QD) bits |= push_dir<QD, CHECK>(v, k, p, c, f[QD], rho);
    FXK_PUSH(0) FXK_PUSH(1) FXK_PUSH(2) FXK_PUSH(3) FXK_PUSH(4) FXK_PUSH(5) FXK_PUSH(6)
    FXK_PUSH(7) FXK_PUSH(8) FXK_PUSH(9) FXK_PUSH(10) FXK_PUSH(11) FXK_PUSH(12) FXK_PUSH(13)
    FXK_PUSH(14) FXK_PUSH(15) FXK_PUSH(16) FXK_PUSH(17) FXK_PUSH(18) FXK_PUSH(19) FXK_PUSH(20)
    FXK_PUSH(21) FXK_PUSH(22) FXK_PUSH(23) FXK_PUSH(24) FXK_PUSH(25) FXK_PUSH(26)
#undef FXK_PUSH
    return bits;
}

} // namespace fxk
