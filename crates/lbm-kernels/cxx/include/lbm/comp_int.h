// The integer path of the compressible model (docs/spec/compressible.md 17, selected by
// LBM_STORAGE_INT64 with frac 60): the macroscopic pass, the collision and the carried part
// of the face fluxes in 64-bit integer arithmetic. crates/lbm-comp/src/int.rs is the Rust
// reference; the two agree in every bit.
//
// Every integer has 60 fractional bits (fixedpoint.md section 1 with S = W = 60). Sums wrap
// in two's complement (ik::I64), products go through 128 bits and round to nearest, ties
// toward +infinity (fx_mul), halving rounds ties to even. The temperature, the entropy variable
// and rho^(gamma - 1) of a cell are integers too (spec 17.3), and so is the interpolation of A
// and nu~ at the departure point (spec 17.7); M holds their fp64 values. The other scalars of a
// cell or a face that are not sums over the 27 directions stay fp64 (spec 17.2) and enter the
// integers once, through fix().
#pragma once

#include "intk.h"
#include "step_comp.h"

namespace lbm {
namespace comp {
namespace ci {

using ik::half;
using ik::I64;

constexpr int BITS = 60;
constexpr int64_t ONE = (int64_t)1 << BITS;

// The nearest integer of n 2^60 / d for 0 < n < 8 (spec 17.8): floor(2 x) + 1, halved. None
// of the denominators below gives a fraction of exactly one half.
LBM_HD constexpr int64_t ratio(uint64_t n, uint64_t d) {
    return (int64_t)((((n << 61) / d) + 1) >> 1);
}

constexpr int64_t THIRD = ratio(1, 3);
constexpr int64_t SIXTH = ratio(1, 6);
constexpr int64_t NINTH = ratio(1, 9);
constexpr int64_t EIGHTEENTH = ratio(1, 18);
constexpr int64_t THIRTY_SIXTH = ratio(1, 36);
constexpr int64_t TWO_NINTHS = ratio(2, 9);
constexpr int64_t TWO_THIRDS = ratio(2, 3);
constexpr int64_t FOUR_THIRDS = ratio(4, 3);
constexpr int64_t FOUR_NINTHS = ratio(4, 9);
constexpr int64_t INV27 = ratio(1, 27);

// 1 / q for the denominators of gamma - 1 = p / q.
LBM_HD LBM_INLINE int64_t inverse_of(int q) {
    switch (q) {
    case 1: return ONE;
    case 2: return ONE >> 1;
    case 3: return THIRD;
    case 4: return ONE >> 2;
    case 5: return ratio(1, 5);
    case 6: return SIXTH;
    case 7: return ratio(1, 7);
    default: return ONE >> 3;
    }
}
// lattice weights of the face, edge and corner directions
constexpr int64_t W_FACE = ratio(2, 27);
constexpr int64_t W_EDGE = ratio(1, 54);
constexpr int64_t W_CORNER = ratio(1, 216);

// Range bits (fixedpoint.md section 9, spec 17.5).
constexpr uint32_t R1 = LBM_RANGE_DENSITY;
constexpr uint32_t R2 = LBM_RANGE_VELOCITY;
constexpr uint32_t R3 = LBM_RANGE_STRESS;
constexpr uint32_t R4 = LBM_RANGE_VISCOSITY;
constexpr uint32_t R5 = LBM_RANGE_VALUE;
constexpr uint32_t R6 = LBM_COMP_RANGE_THERMAL;

LBM_HD LBM_INLINE I64 mul(I64 a, I64 b) { return I64(fx_mul(a.v, b.v, BITS)); }

// v / rho from the quarter inverse q = 1 / (4 rho) of density(): a product with two bits less
// in the shift. 1 / rho itself leaves the unit format (below 8) at rho = 1 / 8; its quarter
// holds down to rho = 1 / 32, twice below the 1 / 16 that R1 lets through (spec 17.5).
constexpr int INV_SHIFT = 2;
LBM_HD LBM_INLINE I64 over_rho(I64 v, I64 qinv) {
    return I64(fx_mul(v.v, qinv.v, BITS - INV_SHIFT));
}

// The bound of a non-equilibrium second moment and of a source of the cell (R3, R4; spec
// 17.5): 1/4, and 2 rho / 3 where that is less (rho < 3/8).
LBM_HD LBM_INLINE uint64_t second_limit(I64 rho) {
    const int64_t rel = mul(rho, I64(TWO_THIRDS)).v;
    const int64_t quarter = (int64_t)1 << (BITS - 2);
    return (uint64_t)(rel < 0 ? 0 : rel < quarter ? rel : quarter);
}

// R1 (spec 17.5): -15/16 <= drho <= 5/8, the density between 1/16 and 13/8.
constexpr int64_t R1_LOW = (int64_t)15 << (BITS - 4);
constexpr int64_t R1_HIGH = (int64_t)5 << (BITS - 3);

// R4 of nu + nu_t (spec 17.5): the viscosity enters the integers in the stress coefficient
// theta / 6 + nu alone, whose largest product stays below 2 of the 8 the format holds.
constexpr double NU_MAX = 3.0 / 16.0;

// x 2^60 to the nearest integer, ties to even; false outside the range or for a value that
// is not finite.
LBM_HD LBM_INLINE bool fix(double x, int64_t& out) { return energy_to_fix(x, out); }

LBM_HD LBM_INLINE double to_f64(int64_t v) { return energy_to_f64(v); }

// Weight w_q of a direction that is not the rest direction.
LBM_HD LBM_INLINE int64_t weight_of(int q) {
    const int n = (dir_cx(q) != 0) + (dir_cy(q) != 0) + (dir_cz(q) != 0);
    return n == 1 ? W_FACE : n == 2 ? W_EDGE : W_CORNER;
}

// K[axis][line] of the inverse transform (collision.md section 6), as backward_ref() lists
// them.
LBM_HD LBM_INLINE int64_t k_line(int axis, int line) {
    if (axis == 0) {
        return line == 0 ? ONE : (line == 2 || line == 6) ? THIRD : line == 8 ? NINTH : 0;
    }
    if (axis == 1) {
        switch (line) {
        case 0:
        case 2:
            return SIXTH;
        case 1:
            return TWO_THIRDS;
        case 6:
        case 8:
            return EIGHTEENTH;
        case 7:
            return TWO_NINTHS;
        default:
            return 0;
        }
    }
    switch (line) {
    case 4:
        return FOUR_NINTHS;
    case 1:
    case 3:
    case 5:
    case 7:
        return NINTH;
    default:
        return THIRTY_SIXTH;
    }
}

// Records range bits; atomically, since cells of other threads record into the same word.
LBM_HD LBM_INLINE void record(uint32_t* range, uint32_t flags) {
    if (flags == 0 || range == nullptr) return;
#if LBM_ON_DEVICE
    atomicOr(range, flags);
#elif defined(_MSC_VER)
    _InterlockedOr(reinterpret_cast<volatile long*>(range), (long)flags);
#else
    __atomic_fetch_or(range, flags, __ATOMIC_RELAXED);
#endif
}

// (rho, 1 / (4 rho)) from the density deviation: the series of fixedpoint.md 4.2 with ten
// factors (its error drho^1024 is 2^-95 at drho = -15/16) and every term quartered.
LBM_HD LBM_INLINE void density(I64 drho, I64& rho, I64& qinv) {
    rho = I64(ONE) + drho;
    I64 x = half(half(I64(ONE) - drho));
    I64 p = mul(drho, drho);
    x = x + mul(x, p);
    for (int i = 0; i < 8; ++i) {
        p = mul(p, p);
        x = x + mul(x, p);
    }
    qinv = x;
}

// The body force of one cell on the integer path (docs/spec/force.md 2.4): the force values
// c_prev, c_now of the cell computed in fp64 and converted there (the R4 rule of a value that
// cannot be represented: zero), and the matrices of the half steps in 60 bits.
struct CellForce {
    bool on;      // the step carries a force (comp::forced)
    int64_t cp[3];
    int64_t cn[3];
    force::FixMats fm;
};

// The force of the cell at x (x may be null without LBM_FORCE_FIELD); R4 when a force value
// cannot be represented.
LBM_HD LBM_INLINE uint32_t cell_force(const lbm_comp_params& prm, const double* x,
                                      CellForce& cf) {
    cf.on = forced(prm);
    uint32_t flags = 0;
    if (!cf.on) return flags;
    double cp[3], cn[3];
    force_fields(prm, x, cp, cn);
    for (int k = 0; k < 3; ++k) {
        if (!fix(cp[k], cf.cp[k])) {
            cf.cp[k] = 0;
            flags |= R4;
        }
        if (!fix(cn[k], cf.cn[k])) {
            cf.cn[k] = 0;
            flags |= R4;
        }
    }
    force::fix_mats(prm.force, BITS, cf.fm);
    return flags;
}

// The stored velocity W = j / rho and the collision velocity U = kick(W) (force.md 2.4), and
// R1, R2: U within 3/4, W within 13/16 (force.md 2.4, the bound 0.81 rounded up to a binary
// fraction). Without a force U = W, the bits of the former j / rho + 0 / 2.
LBM_HD LBM_INLINE uint32_t velocity(const lbm_comp_params& prm, const CellForce& cf, I64 m0,
                                    const I64* j, I64 qinv, I64* w, I64* u) {
    uint32_t flags = 0;
    for (int a = 0; a < 3; ++a) w[a] = over_rho(j[a], qinv);
    if (cf.on) {
        force::kick_fix(prm.force, cf.fm, BITS, cf.cp, cf.cn, w, u);
    } else {
        for (int a = 0; a < 3; ++a) u[a] = w[a];
    }
    if (m0.v > R1_HIGH || m0.v < -R1_LOW) flags |= R1;
    // |j| <= rho on the values before the division: the quotient of a larger momentum may
    // leave the format (1 / rho reaches 16, and R5 lets |j| up to 9/4) and come back inside R2
    const int64_t rho_v = (I64(ONE) + m0).v;
    const uint64_t lim_j = rho_v > 0 ? (uint64_t)rho_v : 0;
    if (ik::outside_of(j[0].v, lim_j) | ik::outside_of(j[1].v, lim_j) |
        ik::outside_of(j[2].v, lim_j)) {
        flags |= R2;
    }
    const uint64_t lim = (uint64_t)3 << (BITS - 2);
    if (ik::outside_of(u[0].v, lim) | ik::outside_of(u[1].v, lim) | ik::outside_of(u[2].v, lim)) {
        flags |= R2;
    }
    const uint64_t lim_w = (uint64_t)13 << (BITS - 4);
    if (ik::outside_of(w[0].v, lim_w) | ik::outside_of(w[1].v, lim_w) |
        ik::outside_of(w[2].v, lim_w)) {
        flags |= R2;
    }
    return flags;
}

// rho |u|^2 / 2.
LBM_HD LBM_INLINE I64 kinetic(I64 rho, const I64* u) {
    return half(mul(mul(u[0], u[0]) + mul(u[1], u[1]) + mul(u[2], u[2]), rho));
}

// ------------------------------------------------------------------ macroscopic pass

// rho^(p / q) and its inverse by Newton's iteration on z = rho^(-p / q) without a division,
//   z <- z + z (1 - rho^p z^q) / q,   rho^(p / q) = rho^p z^(q - 1)
// (spec 17.3; 0 < p / q < 2 / 3). The products z^i rho^ceil(p i / q), which are
// rho^(ceil(p i / q) - p i / q), stay below 2 for every density R1 lets through.
LBM_HD LBM_INLINE void rho_powers(I64 rho, int p, int q, I64& y, I64& z) {
    const int64_t part = inverse_of(q);
    // the start: log2 rho = e + (m - 1) and 2^t = 2^floor(t) (1 + frac(t)), each with half its
    // largest error taken off (1 / 23, one part in 33); five steps bring the 5 % left below 2^-60
    const int e = (rho.v < ONE) + (rho.v < ONE / 2) + (rho.v < ONE / 4) + (rho.v < ONE / 8);
    const I64 m((int64_t)((uint64_t)rho.v << e));
    const I64 log2 = m - I64(ONE) - I64(e * ONE) + I64(ratio(1, 23));
    const I64 t = -mul(log2, I64(p * part));
    const int whole = (int)(t.v >> BITS);
    const I64 one_frac((t.v & (ONE - 1)) + ONE);
    const int64_t start = (one_frac - mul(one_frac, I64(ratio(1, 33)))).v;
    z = I64(whole >= 0 ? (int64_t)((uint64_t)start << whole) : start >> -whole);
    for (int step = 0; step <= 5; ++step) {
        const I64 zr = mul(z, rho);
        // up to z^(q - 1) rho^p: the exponent of rho grows where ceil(p i / q) does
        y = zr;
        int left = q - p;
        for (int i = 2; i < q; ++i) {
            left -= p;
            y = mul(y, left < 0 ? zr : z);
            if (left < 0) left += q;
        }
        if (step == 5) break;
        z = z + mul(mul(z, I64(ONE) - mul(y, z)), I64(part));
    }
}

// The macroscopic pass of one cell from its 27 stored deviations and its stored E and A
// (spec 17.3); x is the centre of the cell (force.md 2.4), read only with LBM_FORCE_FIELD.
LBM_HD LBM_INLINE lbm_comp_int_macro macro_of(const lbm_comp_params& prm, const I64* f,
                                              int64_t e, double a_in, const double* x) {
    const ik::Moments<I64> mo = ik::raw_moments(f);
    I64 rho, qinv;
    density(mo.m0, rho, qinv);
    CellForce cf;
    uint32_t flags = cell_force(prm, x, cf);
    // E pairs with the stored velocity w = j / rho (force.md 2.3); M takes u = kick(w)
    I64 vk[3], u[3];
    flags |= velocity(prm, cf, mo.m0, mo.j, qinv, vk, u);
    const I64 ke = kinetic(rho, vk);
    I64 power, inverse;
    rho_powers(rho, prm.pow_p, prm.pow_q, power, inverse);
    lbm_comp_int_macro out;
    out.rpow = to_f64(power.v);
    const int64_t d = wrap_sub(e, ke.v);
    // a wrapped difference means an energy far outside the range: no internal energy
    const bool wrapped = ((e ^ ke.v) & (e ^ d)) < 0;
    if (e != ENERGY_NONE && !wrapped && d > 0) {
        // theta = 3 (gamma - 1) rho e / rho, A = theta / rho^(gamma - 1)
        const int64_t g3 = 3 * prm.pow_p * inverse_of(prm.pow_q);
        const I64 theta = over_rho(mul(I64(d), I64(g3)), qinv);
        out.theta = to_f64(theta.v);
        out.a = to_f64(mul(theta, inverse).v);
        out.e = e;
        // R6 (spec 17.5): the temperature up to 2, and the entropy variable that the face sums
        // carry up to 3; compared before the products that may leave the format, the first on
        // quarters
        const int64_t quarter = mul(I64(d >> 2), I64(g3)).v;
        if (theta.v <= 0 || quarter > (rho.v >> 1) || theta.v > (power + power + power).v) {
            flags |= R6;
        }
    } else {
        const double inner3 = 3.0 * (prm.gamma - 1.0);
        out.a = a_in;
        out.theta = a_in * out.rpow;
        int64_t fi = 0;
        out.e = ENERGY_NONE;
        if (fix(to_f64(rho.v) * out.theta / inner3, fi)) {
            const int64_t s = wrap_add(fi, ke.v);
            if (((fi ^ s) & (ke.v ^ s)) >= 0) out.e = s;
        }
        if (!(out.theta > 0.0 && out.theta <= 2.0 && out.a <= 3.0)) flags |= R6;
    }
    out.drho = mo.m0.v;
    for (int k = 0; k < 3; ++k) out.u[k] = u[k].v;
    out.drho_f = to_f64(mo.m0.v);
    for (int k = 0; k < 3; ++k) out.u_f[k] = to_f64(u[k].v);
    out.range = flags;
    out.reserved = 0;
    return out;
}

template <int L>
LBM_HD LBM_INLINE void load_raw(const View& v, CellRef r, I64* f) {
    const int64_t* src = static_cast<const int64_t*>(v.f_src);
    for (int q = 0; q < Q; ++q) f[q] = I64(src[pre_at<L>(v, r, q)]);
}

// The macroscopic pass for one cell: M as fp64 (to_f64 of the integers), with `sync` also A
// and E.
template <int L>
LBM_HD LBM_INLINE void macro_cell(const View& v, const lbm_comp_params& prm, patch_t p,
                                  uint32_t c, bool sync) {
    const CellRef self{p, c};
    I64 f[Q];
    load_raw<L>(v, self, f);
    const size_t ic = (size_t)p * PATCH_CELLS + c;
    double x[3];
    centre_of(v, prm, self, x);
    const lbm_comp_int_macro mac = macro_of(prm, f, v.e[ic], v.a[ic], x);
    double* m = v.m + (size_t)p * MC_PER_PATCH + c;
    m[0] = mac.drho_f;
    m[PATCH_CELLS] = mac.u_f[0];
    m[2 * PATCH_CELLS] = mac.u_f[1];
    m[3 * PATCH_CELLS] = mac.u_f[2];
    m[4 * PATCH_CELLS] = mac.theta;
    m[5 * PATCH_CELLS] = mac.a;
    m[6 * PATCH_CELLS] = mac.rpow;
    // nu~ of the step, as step_comp.h's macro_cell (fp64 on this path too, turbulence.md 9.7)
    m[(size_t)MC_NT * PATCH_CELLS] = prm.sa != LBM_COMP_SA_OFF ? v.nt[ic] : 0.0;
    if (sst_on(prm)) sst_copy(v, p, c);
    if (sync) {
        v.a[ic] = mac.a;
        v.e[ic] = mac.e;
    }
    record(v.range, mac.range);
}

// ------------------------------------------------------------------ collision

// Integer coefficients of the collision of one cell (spec 17.4).
struct Coef {
    int64_t th3;   // (theta - 1) / 3
    int64_t cs;    // theta / (3 omega1)
    int64_t cb;    // (2/9) theta g_b / omega2
    int64_t sigc;  // 1 - sigma
    int64_t omw1;  // 1 - omega1
    int64_t omhw1; // 1 - omega1 / 2
    int64_t omw2;
    int64_t omhw2;
    int64_t source[3];
};

// The coefficients from the fp64 scalars of the cell, R4 when one is outside its bound or not
// representable (all coefficients zero then). With omega1 = 1 / (3 nu / theta + 1/2) and
// omega2 = 1 / ((9/2) zeta / (theta g_b) + 1/2) the stress coefficients are
// theta / (3 omega1) = nu + theta / 6 and (2/9) theta g_b / omega2 = zeta + theta g_b / 9: a
// division is left only in each rate. zeta receives the total bulk viscosity.
LBM_HD LBM_INLINE uint32_t coefficients(const lbm_comp_params& prm,
                                        const lbm_comp_int_scalars& s, Coef& k, double& zeta) {
    const double nu_eff = s.nu + s.nu_t;
    const double tg = s.theta * bulk_factor(prm);
    const double hw1 = s.theta / (nu_eff * 6.0 + s.theta);
    const double cs = nu_eff + s.theta * (1.0 / 6.0);
    double hw2, cb;
    if (prm.omega2 > 0.0) {
        hw2 = 0.5 * prm.omega2;
        cb = tg / prm.omega2 * (2.0 / 9.0);
        zeta = (cb - tg * (1.0 / 9.0)) + s.zeta_a;
    } else {
        zeta = prm.r_zeta * nu_eff + s.zeta_a;
        hw2 = tg / (zeta * 9.0 + tg);
        cb = zeta + tg * (1.0 / 9.0);
    }
    const double th3 = (s.theta - 1.0) * (1.0 / 3.0);
    bool ok = nu_eff <= NU_MAX && cb <= 2.0 && fabs(cb * s.trace) <= 0.5 && s.sigma >= 0.0 &&
              s.sigma <= 1.0 && fabs(s.source[0]) <= 0.25 && fabs(s.source[1]) <= 0.25 &&
              fabs(s.source[2]) <= 0.25 && hw1 > 0.0 && hw1 <= 1.0 && hw2 > 0.0 && hw2 <= 1.0;
    int64_t hw1_i = 0, hw2_i = 0, sig_i = 0;
    ok = fix(hw1, hw1_i) && ok;
    ok = fix(hw2, hw2_i) && ok;
    ok = fix(th3, k.th3) && ok;
    ok = fix(cs, k.cs) && ok;
    ok = fix(cb, k.cb) && ok;
    ok = fix(s.sigma, sig_i) && ok;
    for (int a = 0; a < 3; ++a) ok = fix(s.source[a], k.source[a]) && ok;
    if (!ok) {
        k = Coef{0, 0, 0, 0, 0, 0, 0, 0, {0, 0, 0}};
        return R4;
    }
    k.sigc = ONE - sig_i;
    k.omhw1 = ONE - hw1_i;
    k.omw1 = ONE - hw1_i - hw1_i;
    k.omhw2 = ONE - hw2_i;
    k.omw2 = ONE - hw2_i - hw2_i;
    return 0;
}

// One collision (spec 17.4, docs/spec/force.md 2.4): df[27] -> f[27]. g[9] (g[3 a + b] =
// d u_b / d x_a) or null without gradients; cf the force of the cell. The second central
// moments about the stored velocity W, the first ones after the collision zero, the momentum
// closed on j + rho K with the impulse K = U - W, the inverse transform about U. work_e
// receives KE(U) - KE(W) (0 without a force). Returns R3, R4 (a source above its bound) and R5.
LBM_HD LBM_INLINE uint32_t collide(const I64* df, const lbm_comp_params& prm,
                                   const CellForce& cf, const I64* g, const Coef& c, I64* f,
                                   int64_t& work_e) {
    // fixedpoint.md 5.1: moments before collision, exact
    const ik::Moments<I64> mo = ik::raw_moments(df);
    const I64 m0 = mo.m0;
    const I64* j = mo.j;
    I64 rho, qinv;
    density(m0, rho, qinv);
    I64 w[3], u[3];
    velocity(prm, cf, m0, j, qinv, w, u);
    I64 rk[3];
    for (int a = 0; a < 3; ++a) rk[a] = cf.on ? mul(u[a] - w[a], rho) : I64(0);
    work_e = cf.on ? (kinetic(rho, u) - kinetic(rho, w)).v : 0;
    const I64 rw[3] = {mul(w[0], rho), mul(w[1], rho), mul(w[2], rho)};
    I64 nxx = mo.p2[0] - mul(w[0], j[0] + j[0] - rw[0]);
    I64 nyy = mo.p2[1] - mul(w[1], j[1] + j[1] - rw[1]);
    I64 nzz = mo.p2[2] - mul(w[2], j[2] + j[2] - rw[2]);
    I64 nxy = mo.p2[3] - mul(w[0], j[1]) - mul(w[1], j[0] - rw[0]);
    I64 nxz = mo.p2[4] - mul(w[0], j[2]) - mul(w[2], j[0] - rw[0]);
    I64 nyz = mo.p2[5] - mul(w[1], j[2]) - mul(w[2], j[1] - rw[1]);
    uint32_t flags = 0;
    // R3 and the bound of the source (spec 17.5): 1/4, and 2 rho / 3 below rho = 3/8, the
    // ratio to the density that 1/4 is at rho = 3/8. The closure divides by rho twice in a row.
    const uint64_t lim3 = second_limit(rho);

    // spec 3.2, 4.1: non-equilibrium part about the theta equilibrium
    const I64 dr3 = mul(m0, I64(THIRD));
    const I64 eth = mul(rho, I64(c.th3));
    nxx = nxx - dr3 - eth;
    nyy = nyy - dr3 - eth;
    nzz = nzz - dr3 - eth;
    if (ik::outside_of(nxx.v, lim3) | ik::outside_of(nyy.v, lim3) | ik::outside_of(nzz.v, lim3) |
        ik::outside_of(nxy.v, lim3) | ik::outside_of(nxz.v, lim3) | ik::outside_of(nyz.v, lim3)) {
        flags |= R3;
    }
    const I64 src[3] = {I64(c.source[0]), I64(c.source[1]), I64(c.source[2])};
    if (ik::outside_of(src[0].v, lim3) | ik::outside_of(src[1].v, lim3) |
        ik::outside_of(src[2].v, lim3)) {
        flags |= R4;
    }

    // spec 5.1: finite-difference stress and blending
    if (g != nullptr) {
        const I64 tr = g[0] + g[4] + g[8];
        const I64 cs = -mul(rho, I64(c.cs));
        const I64 cd = cs + cs;
        const I64 cb = -mul(tr, mul(rho, I64(c.cb)));
        const I64 tr3 = mul(tr, I64(THIRD));
        const I64 fxy = mul(g[1] + g[3], cs);
        const I64 fxz = mul(g[2] + g[6], cs);
        const I64 fyz = mul(g[5] + g[7], cs);
        I64 fd[3];
        // the kinetic stress carries -S/2 in steady state (spec 4.3)
        for (int a = 0; a < 3; ++a) fd[a] = mul(g[4 * a] - tr3, cd) + cb - half(src[a]);
        const I64 t(c.sigc);
        nxx = nxx + mul(fd[0] - nxx, t);
        nyy = nyy + mul(fd[1] - nyy, t);
        nzz = nzz + mul(fd[2] - nzz, t);
        nxy = nxy + mul(fxy - nxy, t);
        nxz = nxz + mul(fxz - nxz, t);
        nyz = nyz + mul(fyz - nyz, t);
        if (ik::outside_of(nxx.v, lim3) | ik::outside_of(nyy.v, lim3) |
            ik::outside_of(nzz.v, lim3) | ik::outside_of(nxy.v, lim3) |
            ik::outside_of(nxz.v, lim3) | ik::outside_of(nyz.v, lim3)) {
            flags |= R3;
        }
    }

    // spec 4.4: relaxation and defect source (cubic_fd: no kinetic Galilean correction)
    const I64 da = nxx - nyy;
    const I64 db = nxx - nzz;
    const I64 dt = nxx + nyy + nzz;
    const I64 a_star = mul(da, I64(c.omw1)) + mul(src[0] - src[1], I64(c.omhw1));
    const I64 b_star = mul(db, I64(c.omw1)) + mul(src[0] - src[2], I64(c.omhw1));
    const I64 t_star = mul(dt, I64(c.omw2)) + mul(src[0] + src[1] + src[2], I64(c.omhw2));

    // spec 4.5: post-collision second moments
    const I64 A = mul(a_star + b_star + t_star, I64(THIRD)) + dr3 + eth;
    const I64 B = mul(t_star - (a_star + a_star) + b_star, I64(THIRD)) + dr3 + eth;
    const I64 C = mul(t_star + a_star - (b_star + b_star), I64(THIRD)) + dr3 + eth;
    const I64 P = mul(nxy, I64(c.omw1));
    const I64 Qm = mul(nxz, I64(c.omw1));
    const I64 R = mul(nyz, I64(c.omw1));

    // fixedpoint.md 5.6: moments of every order, index a + 3 b + 9 c for the orders (a, b, c)
    for (int q = 0; q < Q; ++q) f[q] = I64(0);
    f[0] = m0;
    // the first central moments after the collision are zero (force.md 2.2)
    f[2] = A;
    f[6] = B;
    f[18] = C;
    f[4] = P;
    f[10] = Qm;
    f[12] = R;
    const I64 dr9 = mul(m0, I64(NINTH));
    const I64 ab = mul(A, B), ac = mul(A, C), bc = mul(B, C);
    const I64 pp = mul(P, P), qq = mul(Qm, Qm), rr = mul(R, R);
    const I64 pq = mul(P, Qm), pr = mul(P, R), qr = mul(Qm, R);
    const I64 third(THIRD);
    const I64 a2 = over_rho(ab + (pp + pp) + mul(A + B, third) - dr9, qinv);
    const I64 b2 = over_rho(ac + (qq + qq) + mul(A + C, third) - dr9, qinv);
    const I64 c2 = over_rho(bc + (rr + rr) + mul(B + C, third) - dr9, qinv);
    const I64 d1 = over_rho(mul(A, R) + mul(R, third) + (pq + pq), qinv);
    const I64 d2 = over_rho(mul(B, Qm) + mul(Qm, third) + (pr + pr), qinv);
    const I64 d3 = over_rho(mul(C, P) + mul(P, third) + (qr + qr), qinv);
    f[8] = a2;
    f[20] = b2;
    f[24] = c2;
    f[14] = d1;
    f[16] = d2;
    f[22] = d3;
    const I64 x1 = mul(R, d1) + mul(Qm, d2) + mul(P, d3);
    const I64 x1_2 = x1 + x1;
    const I64 t1 = over_rho(mul(A, c2) + mul(B, b2) + mul(C, a2) + mul(A + B + C, I64(NINTH)) +
                                mul(a2 + b2 + c2, third) + (x1_2 + x1_2),
                            qinv);
    const I64 x2 = mul(pq, R);
    const I64 x2_4 = (x2 + x2) + (x2 + x2);
    const I64 x3 = mul(qq, B) + mul(rr, A) + mul(pp, C);
    const I64 x3_2 = x3 + x3;
    const I64 x4 = mul(ab, C);
    // The two terms over rho^2 of fixedpoint.md 5.6 (t2, t3) each grow as 2 / (27 rho^2) and
    // cancel; here their numerators are subtracted first and the difference, of the order
    // of rho, is divided twice (spec 17.4): nothing larger than 1 / (9 rho) is formed.
    const I64 n2 = ((x2_4 + x2_4) + (x2_4 + x2_4)) + (x3_2 + x3_2) +
                   mul(pp + qq + rr, I64(FOUR_THIRDS)) + (x4 + x4) +
                   mul(ab + bc + ac, I64(TWO_THIRDS)) + mul(A + B + C, I64(TWO_NINTHS));
    const I64 n3 = mul(m0 - mul(m0, m0), I64(INV27));
    f[26] = t1 + over_rho(over_rho(n3 - n2, qinv), qinv);

    // fixedpoint.md 5.7: inverse transform, x then y then z; the closing line of each axis
    // takes what the other lines that carry its momentum leave of J = j + rk
    const ik::Ops o{BITS, BITS};
    I64 diff, closing;
    for (int line = 1; line < 9; ++line) {
        ik::inverse_line(o, f, 3 * line, 3 * line + 1, 3 * line + 2, u[0], k_line(0, line), false,
                         &diff);
    }
    closing = j[0] + rk[0];
    ik::inverse_line(o, f, 0, 1, 2, u[0], k_line(0, 0), true, &closing);
    closing = j[1] + rk[1];
    for (int line = 0; line < 9; ++line) {
        if (line == 1) continue;
        const int b = line % 3 + 9 * (line / 3);
        ik::inverse_line(o, f, b, b + 3, b + 6, u[1], k_line(1, line), false, &diff);
        if (line < 3) closing = closing - diff;
    }
    ik::inverse_line(o, f, 1, 4, 7, u[1], k_line(1, 1), true, &closing);
    closing = j[2] + rk[2];
    for (int line = 0; line < 9; ++line) {
        if (line == 4) continue;
        ik::inverse_line(o, f, line, line + 9, line + 18, u[2], k_line(2, line), false, &diff);
        closing = closing - diff;
    }
    ik::inverse_line(o, f, 4, 13, 22, u[2], k_line(2, 4), true, &closing);

    uint64_t out = 0;
    for (int q = 0; q < Q; ++q) out |= ik::outside(f[q].v, BITS - ik::r5_exp(q));
    if (out) flags |= R5;
    return flags;
}

// The collision of one cell from its fp64 scalars: coefficients, body force of the cell at x
// (x read only with LBM_FORCE_FIELD), collision. info takes nu_t, zeta and the work of the
// body force (work_e exact, work its fp64 value); drho, u, omega1 and omega2 are not set.
// Returns R3, R4, R5.
LBM_HD LBM_INLINE uint32_t collide_scalars(const lbm_comp_params& prm, const I64* df,
                                           const lbm_comp_int_scalars& s, const I64* g,
                                           const double* x, I64* f, lbm_comp_collision& info) {
    Coef k;
    double zeta;
    uint32_t flags = coefficients(prm, s, k, zeta);
    CellForce cf;
    flags |= cell_force(prm, x, cf);
    int64_t work_e = 0;
    flags |= collide(df, prm, cf, g, k, f, work_e);
    info.nu_t = s.nu_t;
    info.zeta = zeta;
    info.work_e = work_e;
    info.work = to_f64(work_e);
    return flags;
}

// ------------------------------------------------------------------ advection of A and nu~

// Interpolation stencil of one axis (axis_stencil of step_comp.h in integers): nodes
// i0 - 1 .. i0 + 2 with cubic Lagrange weights, the departure clipped to the bracket [-1, 1].
struct Stencil {
    int i0;
    I64 w[4];
};

LBM_HD LBM_INLINE Stencil stencil_of(I64 d) {
    int64_t i0 = d.v >> BITS;
    int64_t t = d.v & (ONE - 1);
    if (i0 < -1) {
        i0 = -1;
        t = 0;
    } else if (i0 > 0) {
        i0 = 0;
        t = ONE;
    }
    const I64 at(t), m1 = at - I64(ONE), p1 = at + I64(ONE), m2 = m1 - I64(ONE);
    const I64 a = mul(at, m1), b = mul(p1, m2);
    Stencil s;
    s.i0 = (int)i0;
    s.w[0] = -mul(mul(a, m2), I64(SIXTH));
    s.w[1] = half(mul(b, m1));
    s.w[2] = -half(mul(b, at));
    s.w[3] = mul(mul(a, p1), I64(SIXTH));
    return s;
}

// The departure point d = -u + (u . grad) u / 2 of a cell; g null: -u.
LBM_HD LBM_INLINE void departure(const I64* u, const I64* g, I64* d) {
    for (int b = 0; b < 3; ++b) {
        d[b] = -u[b];
        if (g != nullptr) {
            d[b] = d[b] + half(mul(u[0], g[b]) + mul(u[1], g[3 + b]) + mul(u[2], g[6 + b]));
        }
    }
}

// The values of N fields at the departure point d (spec 17.7): cubic interpolation over 4^3
// nodes, one axis after the other, of the differences from the cell's own value; with clip[k]
// limited to the 2^3 nodes around the point. node(dx, dy, dz, x) gives the fields of the node at
// that offset (-2 .. 2) from the cell as integers.
template <int N, class Node>
LBM_HD LBM_INLINE void advect(const I64* d, const bool* clip, const Node& node, I64* out,
                              I64* low = nullptr) {
    const Stencil sx = stencil_of(d[0]), sy = stencil_of(d[1]), sz = stencil_of(d[2]);
    int64_t own[N], lo[N], hi[N];
    node(0, 0, 0, own);
    I64 sum[N];
    for (int k = 0; k < N; ++k) {
        sum[k] = I64(0);
        lo[k] = INT64_MAX;
        hi[k] = INT64_MIN;
    }
    for (int kz = 0; kz < 4; ++kz) {
        I64 plane[N];
        for (int k = 0; k < N; ++k) plane[k] = I64(0);
        for (int ky = 0; ky < 4; ++ky) {
            I64 line[N];
            for (int k = 0; k < N; ++k) line[k] = I64(0);
            for (int kx = 0; kx < 4; ++kx) {
                int64_t x[N];
                node(sx.i0 - 1 + kx, sy.i0 - 1 + ky, sz.i0 - 1 + kz, x);
                const bool inner = (kx == 1 || kx == 2) && (ky == 1 || ky == 2) &&
                                   (kz == 1 || kz == 2);
                for (int k = 0; k < N; ++k) {
                    line[k] = line[k] + mul(sx.w[kx], I64(x[k]) - I64(own[k]));
                    if (inner) {
                        if (x[k] < lo[k]) lo[k] = x[k];
                        if (x[k] > hi[k]) hi[k] = x[k];
                    }
                }
            }
            for (int k = 0; k < N; ++k) plane[k] = plane[k] + mul(sy.w[ky], line[k]);
        }
        for (int k = 0; k < N; ++k) sum[k] = sum[k] + mul(sz.w[kz], plane[k]);
    }
    for (int k = 0; k < N; ++k) {
        int64_t a = (I64(own[k]) + sum[k]).v;
        if (clip[k]) {
            if (a < lo[k]) a = lo[k];
            if (a > hi[k]) a = hi[k];
        }
        out[k] = I64(a);
        // the smallest of the 2^3 nodes around the point, for a caller that bounds from below
        if (low != nullptr) low[k] = I64(lo[k]);
    }
}

// nu~ in the lattice units of the level times this is interpolated with three bits more: R4 of
// nu + nu_t <= 3/16 keeps nu~ below 1/2 (nu~ / (nu + nu~ f_v1) <= 2.55), so eight times it and
// the sums over the weights of three axes (1.25 each in magnitude) stay below 8.
constexpr double NT_UNIT = 8.0;

// k of the k-omega SST model times K_UNIT, and its omega in the lattice units of the level times
// W_UNIT, are interpolated beside A (turbulence.md 14.8). k is a velocity squared and stays below
// 1/8. The largest omega is that of a cell of the wall function 1/16 of a cell from the wall,
// below 20480 nu + 130 u_tau: below 4096 for nu up to 1/6. So both integers stay below one and
// the interpolation cannot leave the range; a value that has no integer raises R4. Each
// interpolated value is held within those of the cells around the point.
constexpr double K_UNIT = 8.0;
constexpr double W_UNIT = 1.0 / 4096.0;

// A (and for N = 2 nu~ times `unit` = NT_UNIT sa_scale; for N = 3 k times `unit` = K_UNIT and the
// stored omega times `unit2` = W_UNIT / sa_scale) of the cells around r, from M and mt. `flags`
// takes R6 for an A and R4 for a value of the model that has no integer, which counts as 0.
template <int N>
struct NodeOfLevel {
    const View* v;
    CellRef r;
    double unit;
    uint32_t* flags;
    double unit2 = 0.0;
    LBM_HD LBM_INLINE void operator()(int dx, int dy, int dz, int64_t* x) const {
        const CellRef n = cell_at(*v, r.p, r.c, dx, dy, dz);
        if (!energy_to_fix_many(mval(*v, n, MC_A), x[0])) {
            x[0] = 0;
            *flags |= R6;
        }
        if constexpr (N == 2) {
            if (!scaled_to_fix(mval(*v, n, MC_NT), unit, x[1])) {
                x[1] = 0;
                *flags |= R4;
            }
        }
        if constexpr (N == 3) {
            if (!scaled_to_fix(mval(*v, n, MC_NT), unit, x[1])) {
                x[1] = 0;
                *flags |= R4;
            }
            if (!scaled_to_fix(mt_val(*v, n, MT_OMEGA), unit2, x[2])) {
                x[2] = 0;
                *flags |= R4;
            }
        }
    }
};

// Collision pass for one cell: the fp64 inputs of step_comp.h, the integer collision, the
// push, and the new A and nu~: their advection in integers, what the sources add in fp64.
template <int L, class N = MuHere>
LBM_HD LBM_INLINE void collide_cell(const View& v, const lbm_comp_params& prm, patch_t p,
                                    uint32_t c, const N& visc = N{}) {
    const CellRef self{p, c};
    const Mac m = load_mac(v, self);
    const bool has_grad = has(prm, LBM_COMP_USE_GRAD);
    double G[9], grho[3];
    lbm_comp_extras ex;
    cell_inputs(v, self, m, prm, has_grad, G, grho, ex, visc);
    lbm_comp_int_scalars s;
    s.theta = ex.theta;
    s.nu = ex.nu;
    // with the Spalart-Allmaras model its eddy viscosity instead of WALE, as step_comp.h's
    // collide_cell; a nu~ that is not finite or too large ends in R4 through nu + nu_t
    const bool model = sa_on(prm);
    const bool two = sst_on(prm);
    const double x0 = model ? sa_value(v, prm, self) : 0.0;
    s.nu_t = model ? sa::eddy_viscosity(x0, ex.nu)
             : two ? sst_nut(v, prm, self)
                   : (has_grad && prm.c_wale != 0.0) ? wale_ref(G, prm.c_wale) : 0.0;
    s.zeta_a = ex.zeta_a;
    s.sigma = ex.sigma;
    for (int a = 0; a < 3; ++a) s.source[a] = ex.source[a];
    s.trace = has_grad ? G[0] + G[4] + G[8] : 0.0;
    uint32_t flags = 0;
    I64 g[9];
    if (has_grad) {
        for (int i = 0; i < 9; ++i) {
            int64_t gi = 0;
            if (!fix(G[i], gi)) {
                gi = 0;
                flags |= R4;
            }
            g[i] = I64(gi);
        }
    }
    I64 df[Q], out[Q];
    load_raw<L>(v, self, df);
    double x[3];
    centre_of(v, prm, self, x);
    lbm_comp_collision col;
    flags |= collide_scalars(prm, df, s, has_grad ? g : nullptr, x, out, col);
    // the work of the body force joins E here (force.md 2.3, F-D1)
    if (forced(prm) && dual(prm)) add_work(v.e + (size_t)p * PATCH_CELLS + c, col.work_e);
    // F goes out before the steps of nu~ and A, which read M alone: they need most of the
    // registers of a GPU thread for themselves (docs/spec/load_queue.md Q-D15)
    int64_t* dst = static_cast<int64_t*>(v.f_dst);
    for (int q = 0; q < Q; ++q) dst[post_at<L>(v, self, q)] = out[q].v;

    const bool entropy = has(prm, LBM_COMP_ENTROPY);
    const bool eddies = model && !sa_hold(prm);
    const bool pair = two && !sa_hold(prm);
    double a_new = m.a;
    if (entropy || eddies || pair) {
        // A and nu~ go with the same point (the model needs LBM_COMP_SECOND_ORDER, comp_check.h)
        I64 u[3], d[3], at[3];
        for (int b = 0; b < 3; ++b) {
            int64_t ub = 0;
            if (!fix(m.u[b], ub)) {
                ub = 0;
                flags |= R2;
            }
            u[b] = I64(ub);
        }
        departure(u, has_grad && has(prm, LBM_COMP_SECOND_ORDER) ? g : nullptr, d);
        const bool clip[2] = {has(prm, LBM_COMP_CLIP), true};
        if (eddies) {
            advect<2>(d, clip, NodeOfLevel<2>{&v, self, NT_UNIT * prm.sa_scale, &flags}, at);
            const double advected = to_f64(at[1].v) * (1.0 / NT_UNIT);
            sa_store(v, prm, self, sa_advance(v, prm, self, m, G, ex.nu, x0, advected));
        } else if (pair) {
            // k and omega of the k-omega SST model with A; what the sources add is fp64
            const bool clip3[3] = {clip[0], true, true};
            I64 lo[3];
            advect<3>(d, clip3,
                      NodeOfLevel<3>{&v, self, K_UNIT, &flags, W_UNIT * sst_rate_unit(prm)}, at,
                      lo);
            const double advected[2] = {to_f64(at[1].v) * (1.0 / K_UNIT),
                                        to_f64(at[2].v) * (1.0 / W_UNIT)};
            const double low[2] = {to_f64(lo[1].v) * (1.0 / K_UNIT),
                                   to_f64(lo[2].v) * (1.0 / W_UNIT)};
            sst_store(v, prm, self, sst_advance(v, prm, self, m.u, G, ex.nu, advected, low));
        } else {
            advect<1>(d, clip, NodeOfLevel<1>{&v, self, 1.0, &flags}, at);
        }
        if (entropy) {
            a_new = to_f64(at[0].v);
            if (has(prm, LBM_COMP_HEAT) && has_grad) {
                a_new += entropy_heat(v, self, m, G, col.nu_t, col.zeta, prm, visc);
            }
        }
    }
    v.a[(size_t)p * PATCH_CELLS + c] = a_new;
    record(v.range, flags);
}

// ------------------------------------------------------------------ face flux

// Weights of the paths of a population that changes k + 1 coordinates, in sixths (k = 2).
constexpr int64_t PATH6_0 = 2, PATH6_1 = 1, PATH6_2 = 2;

// The carried part of the energy flux through a face normal to `axis` (spec 17.6), from the
// fixed face scalars: sum_q s (P_q U_q) + C (sum_q s T_q). post(q, back, f, a) gives the
// post-collision value of direction q and the fp64 entropy variable of the cell at offset
// `back` from the cell the population leaves. False if an A cannot be represented.
template <class Post>
LBM_HD LBM_INLINE bool carried_sum(int axis, int64_t a_i, int64_t c_i, const int64_t* u_i,
                                   const Post& post, I64& out) {
    I64 unit_sum(0), a_sum(0);
    for (int q = 0; q < Q; ++q) {
        const int cq[3] = {dir_cx(q), dir_cy(q), dir_cz(q)};
        if (cq[axis] == 0) continue;
        int others[2] = {0, 0};
        int n = 0;
        for (int b = 0; b < 3; ++b) {
            if (b != axis && cq[b] != 0) others[n++] = b;
        }
        I64 unit(a_i);
        for (int b = 0; b < 3; ++b) {
            if (cq[b] == 1) {
                unit = unit + I64(u_i[b]);
            } else if (cq[b] == -1) {
                unit = unit - I64(u_i[b]);
            }
        }
        const I64 wq(weight_of(q));
        // the paths in the order of their subsets
        I64 g[4], t[4];
        for (int subset = 0; subset < (1 << n); ++subset) {
            int back[3] = {0, 0, 0};
            for (int i = 0; i < n; ++i) {
                if (subset & (1 << i)) back[others[i]] = -cq[others[i]];
            }
            int64_t fx = 0;
            double ax = 0.0;
            post(q, back, fx, ax);
            int64_t a_fix = 0;
            if (!energy_to_fix_many(ax, a_fix)) return false;
            g[subset] = wq + I64(fx);
            t[subset] = mul(g[subset], I64(a_fix));
        }
        I64 pq, tq;
        if (n == 0) {
            pq = g[0];
            tq = t[0];
        } else if (n == 1) {
            pq = half(g[0] + g[1]);
            tq = half(t[0] + t[1]);
        } else {
            const I64 sg = (g[0] + g[0]) + (g[1] + g[2]) + (g[3] + g[3]);
            const I64 st = (t[0] + t[0]) + (t[1] + t[2]) + (t[3] + t[3]);
            pq = mul(sg, I64(SIXTH));
            tq = mul(st, I64(SIXTH));
        }
        const I64 carried_q = mul(pq, unit);
        if (cq[axis] > 0) {
            unit_sum = unit_sum + carried_q;
            a_sum = a_sum + tq;
        } else {
            unit_sum = unit_sum - carried_q;
            a_sum = a_sum - tq;
        }
    }
    out = unit_sum + mul(a_sum, I64(c_i));
    return true;
}

// The fixed face scalars Ā, C̄, Ū; false if one cannot be represented.
LBM_HD LBM_INLINE bool face_fixed(double a, double c, const double* u, int64_t& a_i,
                                  int64_t& c_i, int64_t* u_i) {
    bool ok = fix(a, a_i);
    ok = fix(c, c_i) && ok;
    for (int k = 0; k < 3; ++k) ok = fix(u[k], u_i[k]) && ok;
    return ok;
}

// The post-collision value and A of a cell on a path, from the buffers of the level.
template <int L>
struct PostOfLevel {
    const View* v;
    CellRef l, r;
    int axis;
    LBM_HD LBM_INLINE void operator()(int q, const int* back, int64_t& f, double& a) const {
        const int cq = axis == 0 ? dir_cx(q) : axis == 1 ? dir_cy(q) : dir_cz(q);
        const CellRef x = shifted(*v, cq > 0 ? l : r, back);
        f = static_cast<const int64_t*>(v->f_dst)[post_at<L>(*v, x, q)];
        a = mval(*v, x, MC_A);
    }
};

// Total-energy flux through the face between cell l and its +axis neighbour (spec 17.6):
// the integer carried sum plus fix((anti - pu) + heat); false when it is not representable.
template <int L>
LBM_HD LBM_INLINE bool face_flux(const View& v, const lbm_comp_params& prm, CellRef l,
                                 int axis, int64_t& out) {
    const FaceTerms ft = face_terms(v, prm, l, axis);
    int64_t a_i, c_i, u_i[3];
    if (!face_fixed(ft.a, ft.c, ft.u, a_i, c_i, u_i)) return false;
    PostOfLevel<L> post{&v, l, along(v, l, axis, 1), axis};
    I64 carried;
    if (!carried_sum(axis, a_i, c_i, u_i, post, carried)) return false;
    int64_t rest = 0;
    if (!fix((ft.anti - ft.pu) + ft.heat, rest)) return false;
    out = (carried + I64(rest)).v;
    return true;
}

// Flux pass for one cell: the fluxes through its +x, +y, +z faces (FLUX_NONE where not
// representable).
template <int L>
LBM_HD LBM_INLINE void flux_cell(const View& v, const lbm_comp_params& prm, patch_t p,
                                 uint32_t c) {
    const CellRef self{p, c};
    for (int axis = 0; axis < 3; ++axis) {
        int64_t f = 0;
        v.flux[flux_at(self, axis)] = face_flux<L>(v, prm, self, axis, f) ? f : FLUX_NONE;
    }
}

} // namespace ci
} // namespace comp
} // namespace lbm
