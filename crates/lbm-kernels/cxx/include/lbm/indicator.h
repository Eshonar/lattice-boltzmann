// Element functions of the refinement indicator (docs/spec/amr_pool.md section 12), shared by
// the CPU (indicator_cpu.cpp) and the GPU (indicator_gpu.cu) builds. Every cell value is
// computed in a fixed order of fp64 operations; a patch value is a maximum over its cells.
#pragma once

#include <cstdint>

#include "lbm/comp.h"
#include "lbm/lattice.h"
#include "lbm/platform.h"
#include "lbm_indicator.h"

namespace lbm::indicator {

using View = ::lbm_indicator_view;
using Params = ::lbm_indicator_params;
using Out = ::lbm_indicator_out;

// A cell of the level: patch p (< 0: none) and cell c = x + 4 y + 16 z.
struct Cell {
    int64_t p;
    uint32_t c;
};

// The cell one step along `axis` (0 x, 1 y, 2 z) in direction dir (+1 or -1).
LBM_HD LBM_INLINE Cell step(const View& v, Cell r, int axis, int dir) {
    if (r.p < 0) return r;
    const uint32_t stride = 1u << (2 * axis);
    const uint32_t coord = (r.c >> (2 * axis)) & 3u;
    const int slot = axis == 0 ? 1 : axis == 1 ? 3 : 9;
    if (dir > 0) {
        if (coord == 3u) return Cell{(int64_t)v.nbr[(uint64_t)r.p * NBR + NBR_SELF + slot], r.c - 3u * stride};
        return Cell{r.p, r.c + stride};
    }
    if (coord == 0u) return Cell{(int64_t)v.nbr[(uint64_t)r.p * NBR + NBR_SELF - slot], r.c + 3u * stride};
    return Cell{r.p, r.c - stride};
}

LBM_HD LBM_INLINE uint64_t cell_index(Cell r) { return (uint64_t)r.p * PATCH_CELLS + r.c; }

LBM_HD LBM_INLINE bool fluid(const View& v, Cell r) {
    return r.p >= 0 && v.flags[cell_index(r)] == 0;
}

// Entry k of the cell's M.
LBM_HD LBM_INLINE double mval(const View& v, Cell r, int k) {
    return v.m[((uint64_t)r.p * (uint64_t)v.n_macro + (uint64_t)k) * PATCH_CELLS + r.c];
}

LBM_HD LBM_INLINE double theta_of(const View& v, Cell r) {
    return v.n_macro >= 5 ? mval(v, r, comp::MC_THETA) : 1.0;
}

// p = rho theta / 3 (lbm/comp.h: c_s^2 = gamma theta / 3).
LBM_HD LBM_INLINE double pressure(const View& v, Cell r) {
    return (1.0 + mval(v, r, 0)) * theta_of(v, r) * (1.0 / 3.0);
}

// Pass 1: the 7-point Laplacian of p at cell (p, c), valid when the cell and its six axis
// neighbours are fluid.
LBM_HD LBM_INLINE void lap_cell(const View& v, int64_t p, uint32_t c) {
    const Cell r{p, c};
    const uint64_t ic = cell_index(r);
    double sum = 0.0;
    bool ok = fluid(v, r);
    for (int axis = 0; axis < 3 && ok; ++axis) {
        const Cell m = step(v, r, axis, -1);
        const Cell q = step(v, r, axis, 1);
        if (!fluid(v, m) || !fluid(v, q)) {
            ok = false;
        } else {
            sum = sum + (pressure(v, m) + pressure(v, q));
        }
    }
    v.lap[ic] = ok ? sum - 6.0 * pressure(v, r) : 0.0;
    v.lap_ok[ic] = ok ? 1u : 0u;
}

// d(value)/d(axis) at r: central where both axis neighbours are fluid, one-sided toward the
// fluid side where one is, 0 where none is. `k` < 0 is the pressure, else entry k of M.
LBM_HD LBM_INLINE double axis_diff(const View& v, Cell r, int axis, int k, double self) {
    const Cell m = step(v, r, axis, -1);
    const Cell q = step(v, r, axis, 1);
    const bool fm = fluid(v, m), fq = fluid(v, q);
    const double vm = fm ? (k < 0 ? pressure(v, m) : mval(v, m, k)) : 0.0;
    const double vq = fq ? (k < 0 ? pressure(v, q) : mval(v, q, k)) : 0.0;
    if (fm && fq) return (vq - vm) * 0.5;
    if (fq) return vq - self;
    if (fm) return self - vm;
    return 0.0;
}

// What a cell contributes to its patch value.
struct CellOut {
    double eta2; // eta^2
    double d2;
    double amp2;
    int32_t j;
    int32_t shock;
};

// Pass 2 for a fluid cell (p, c): eta, the shock sensor and the acoustic demand.
LBM_HD LBM_INLINE CellOut eval_cell(const View& v, const Params& a, int64_t p, uint32_t c) {
    CellOut o{0.0, 0.0, 0.0, -1, 0};
    const Cell r{p, c};
    if (!fluid(v, r)) return o;

    // Flow indicator (12.1): eta^2 = max(3 |grad u|_F^2, w_rho^2 |grad rho|^2 / rho^2,
    // w_theta^2 |grad theta|^2 / theta^2), lattice units of the cell's level.
    double G[9];
    double gr[3];
    double gt[3] = {0.0, 0.0, 0.0};
    const double rho = 1.0 + mval(v, r, 0);
    const double theta = theta_of(v, r);
    for (int ax = 0; ax < 3; ++ax) {
        for (int b = 0; b < 3; ++b) G[3 * ax + b] = axis_diff(v, r, ax, 1 + b, mval(v, r, 1 + b));
        gr[ax] = axis_diff(v, r, ax, 0, mval(v, r, 0));
        if (v.n_macro >= 5) gt[ax] = axis_diff(v, r, ax, comp::MC_THETA, theta);
    }
    double gu2 = 0.0;
    for (int k = 0; k < 9; ++k) gu2 = gu2 + G[k] * G[k];
    const double eu = 3.0 * gu2;
    const double er = (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]) / (rho * rho) * a.rho_weight2;
    const double et = (gt[0] * gt[0] + gt[1] * gt[1] + gt[2] * gt[2]) / (theta * theta) * a.theta_weight2;
    o.eta2 = eu > er ? eu : er;
    if (et > o.eta2) o.eta2 = et;

    // Shock band (12.5): the sensor of the compressible model.
    double psi = 0.0, zeta = 0.0;
    comp::sensor_of(G, theta, a.comp, psi, zeta);
    if (psi > 0.0) {
        o.shock = 1;
        return o; // a shock cell asks nothing of the acoustic demand
    }

    // Acoustic demand (12.2): I2 = L^2 - g.h = A^2 k^4, I3 = h.h - L T = A^2 k^6.
    if (!(a.amp_min > 0.0) || !v.lap_ok[cell_index(r)]) return o;
    const double L = v.lap[cell_index(r)];
    double g[3], h[3];
    double lsum = 0.0;
    for (int ax = 0; ax < 3; ++ax) {
        const Cell m = step(v, r, ax, -1);
        const Cell q = step(v, r, ax, 1);
        // lap_ok of r implies that m and q are fluid cells of existing patches
        if (!v.lap_ok[cell_index(m)] || !v.lap_ok[cell_index(q)]) return o;
        const double lm = v.lap[cell_index(m)], lq = v.lap[cell_index(q)];
        g[ax] = (pressure(v, q) - pressure(v, m)) * 0.5;
        h[ax] = (lq - lm) * 0.5;
        lsum = lsum + (lm + lq);
    }
    const double T = lsum - 6.0 * L;
    const double I2 = L * L - (g[0] * h[0] + g[1] * h[1] + g[2] * h[2]);
    const double I3 = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]) - L * T;
    if (!(I2 > 0.0) || !(I3 > 0.0)) return o; // not wave-like
    const double kI2 = a.kappa2 * I2;
    if (I3 >= kI2) o.amp2 = I2 * I2 * I2 / (I3 * I3); // candidate: k >= kappa*
    // Demand: A >= amp_min, i.e. I2^3 >= amp_min^2 I3^2, and k > kappa* / 2 (j >= 0).
    const double amp_min2 = a.amp_min * a.amp_min;
    if (!(I2 * I2 * I2 >= amp_min2 * (I3 * I3)) || !(I3 > 0.25 * kI2)) return o;
    int32_t j = 0;
    double lim = kI2;
    while (I3 > lim && j < 62) { // j = ceil(log2(k / kappa*))
        lim = lim * 4.0;
        ++j;
    }
    o.j = j;
    o.d2 = I3 / kI2;
    return o;
}

LBM_HD LBM_INLINE void merge(CellOut& acc, const CellOut& o) {
    if (o.eta2 > acc.eta2) acc.eta2 = o.eta2;
    if (o.d2 > acc.d2) acc.d2 = o.d2;
    if (o.amp2 > acc.amp2) acc.amp2 = o.amp2;
    if (o.j > acc.j) acc.j = o.j;
    if (o.shock > acc.shock) acc.shock = o.shock;
}

LBM_HD LBM_INLINE Out finish(const CellOut& acc) {
    Out out;
    out.eta = sqrt(acc.eta2);
    out.d2 = acc.d2;
    out.amp2 = acc.amp2;
    out.j = acc.j;
    out.shock = acc.shock;
    return out;
}

} // namespace lbm::indicator
