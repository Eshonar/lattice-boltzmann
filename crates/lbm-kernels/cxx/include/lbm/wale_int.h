// The relaxation coefficients of a cell with the subgrid model, for the integer kernel
// (docs/spec/fixedpoint.md section 8): the eddy viscosity and the relaxation times are
// computed in fp64 from the converted integer gradients and turned into integers exactly.
//
// Only + - * / sqrt and the conversions are used, in a fixed order and without FMA, so the
// CPU and the GPU produce the same bits.
#pragma once

#include "collision.h"
#include "intk.h"

namespace lbm {
namespace ik {

// The eddy viscosity of the gradient g[3 a + b] / 2^s.
LBM_HD LBM_INLINE double wale_nu_t_inline(double inv_small, double c_wale, int64_t g0, int64_t g1,
                                          int64_t g2, int64_t g3, int64_t g4, int64_t g5,
                                          int64_t g6, int64_t g7, int64_t g8) {
    const double G[9] = {(double)g0 * inv_small, (double)g1 * inv_small, (double)g2 * inv_small,
                         (double)g3 * inv_small, (double)g4 * inv_small, (double)g5 * inv_small,
                         (double)g6 * inv_small, (double)g7 * inv_small, (double)g8 * inv_small};
    return wale_viscosity(G, c_wale);
}

// wale_nu_t_inline() not inlined, with scalar arguments only: the fp64 values then do not
// compete with the integers of the collision for registers.
static LBM_HD LBM_NOINLINE double wale_nu_t(double inv_small, double c_wale, int64_t g0, int64_t g1,
                                            int64_t g2, int64_t g3, int64_t g4, int64_t g5,
                                            int64_t g6, int64_t g7, int64_t g8) {
    return wale_nu_t_inline(inv_small, c_wale, g0, g1, g2, g3, g4, g5, g6, g7, g8);
}

// Whether the copies of phase (b) inline the fp64 code of WALE (1) or call one out-of-line
// function (0). Inlined on the GPU: the compiler interleaves the fp64 work with integer work
// and the call no longer saves registers on the stack (2 % faster, fewer spills; section 11
// of docs/reports/kernel_bench.md). The CPU keeps the call (not measured).
#ifndef LBM_WALE_INLINE_DEFAULT
#ifdef __CUDACC__
#define LBM_WALE_INLINE_DEFAULT 1
#else
#define LBM_WALE_INLINE_DEFAULT 0
#endif
#endif

// The eddy viscosity of the velocity gradient g[3 a + b] = d u_b / d x_a (small format).
// INLINE: the fp64 code is inlined into the caller, where the compiler may interleave it with
// integer work that does not depend on it (same bits either way).
template <bool INLINE = LBM_WALE_INLINE_DEFAULT != 0, class V>
LBM_HD LBM_INLINE double wale_of(const lbm_int_consts& k, const V* g) {
    const double inv_small = 1.0 / (double)((uint64_t)1 << k.s);
    if constexpr (INLINE) {
        return wale_nu_t_inline(inv_small, k.c_wale, raw(g[0]), raw(g[1]), raw(g[2]), raw(g[3]),
                                raw(g[4]), raw(g[5]), raw(g[6]), raw(g[7]), raw(g[8]));
    } else {
        return wale_nu_t(inv_small, k.c_wale, raw(g[0]), raw(g[1]), raw(g[2]), raw(g[3]),
                         raw(g[4]), raw(g[5]), raw(g[6]), raw(g[7]), raw(g[8]));
    }
}

// Replaces the coefficients in `rt` by those of the cell with the eddy viscosity nu_t
// (wale_of() of its gradient). Returns RANGE_R4 when the viscosity is outside the working
// range; the coefficients are then those of the limit and the cell is void.
template <class V>
LBM_HD LBM_INLINE uint32_t rates_of_nu_t(const lbm_int_consts& k, const Ops& o, double nu_t,
                                         Rates& rt) {
    const double unit = (double)((uint64_t)1 << k.w);
    uint32_t flags = 0;
    double nu_eff = k.nu + nu_t;
    // written so that a NaN fails the test
    if (!(nu_eff <= 0.125)) {
        flags = RANGE_R4;
        nu_eff = 0.125;
    }
    const double tau1 = 3.0 * nu_eff + 0.5;
    const double hw1 = 0.5 / tau1;
    rt.t1 = (int64_t)(tau1 * unit);
    rt.hw1 = (int64_t)(hw1 * unit);
    rt.t1_3 = raw(o.uu(V(rt.t1), k.third));
    rt.omhw1 = k.one - rt.hw1;
    rt.omw1 = rt.omhw1 - rt.hw1;
    if (!k.omega2_given) {
        double rn = k.r_zeta * nu_eff;
        if (!(rn <= 0.125)) {
            flags = RANGE_R4;
            rn = 0.125;
        }
        const double tau2 = 4.5 * rn + 0.5;
        const double hw2 = 0.5 / tau2;
        rt.t2 = (int64_t)(tau2 * unit);
        rt.hw2 = (int64_t)(hw2 * unit);
        rt.t2_29 = raw(o.uu(V(rt.t2), k.two_ninths));
        rt.omhw2 = k.one - rt.hw2;
        rt.omw2 = rt.omhw2 - rt.hw2;
    }
    return flags;
}

// rates_of_nu_t() of the cell with the velocity gradient g.
template <bool INLINE = LBM_WALE_INLINE_DEFAULT != 0, class V>
LBM_HD LBM_INLINE uint32_t wale_rates(const lbm_int_consts& k, const Ops& o, const V* g, Rates& rt) {
    return rates_of_nu_t<V>(k, o, wale_of<INLINE>(k, g), rt);
}

} // namespace ik
} // namespace lbm
