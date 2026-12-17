// The Spalart-Allmaras model of the boundary layer (docs/spec/turbulence.md 2, 5, 9): the
// functions of one cell. They follow crates/lbm-wall/src/sa.rs operation by operation and in
// the same order, with + - * / sqrt, comparisons and the deterministic exp and ln of wall.h
// only, so the CPU, the GPU and the Rust reference give the same bits.
//
// The model is SA without the f_t2 term, with the limiter of the modified vorticity of
// Allmaras, Johnson and Spalart (2012). Values are in lattice units of the cell's level.
#pragma once

#include "wall.h"

namespace lbm {
namespace sa {

constexpr double C_B1 = 0.1355;
constexpr double SIGMA = 2.0 / 3.0;
constexpr double C_B2 = 0.622;
constexpr double KAPPA = 0.41;
constexpr double C_W2 = 0.3;
constexpr double C_W3_6 = 64.0; // c_w3^6, c_w3 = 2
constexpr double C_V1 = 7.1;
constexpr double C_2 = 0.7;
constexpr double C_3 = 0.9;

// max(v, 0) as a comparison: +0 for -0 and for NaN (lbm_wall::sa::floor0).
LBM_HD LBM_INLINE double floor0(double v) { return v > 0.0 ? v : 0.0; }

// c_w1 = c_b1 / kappa^2 + (1 + c_b2) / sigma.
LBM_HD LBM_INLINE double c_w1() { return C_B1 / (KAPPA * KAPPA) + (1.0 + C_B2) / SIGMA; }

LBM_HD LBM_INLINE double f_v1(double chi) {
    const double c3 = chi * chi * chi;
    return c3 / (c3 + C_V1 * C_V1 * C_V1);
}

LBM_HD LBM_INLINE double f_v2(double chi) { return 1.0 - chi / (1.0 + chi * f_v1(chi)); }

// nu_t = nu~ f_v1(nu~ / nu).
LBM_HD LBM_INLINE double eddy_viscosity(double nu_tilde, double nu) {
    return nu_tilde * f_v1(nu_tilde / nu);
}

// Modified vorticity S~ = Omega + nu~ f_v2 / (kappa^2 d^2) with the 2012 limiter.
LBM_HD LBM_INLINE double s_tilde(double omega, double nu_tilde, double nu, double d) {
    const double sbar = nu_tilde * f_v2(nu_tilde / nu) / (KAPPA * KAPPA * d * d);
    if (sbar >= -C_2 * omega) return omega + sbar;
    return omega + omega * (C_2 * C_2 * omega + C_3 * sbar) / ((C_3 - 2.0 * C_2) * omega - sbar);
}

// Destruction function f_w = g [(1 + c_w3^6) / (g^6 + c_w3^6)]^(1/6), g = r + c_w2 (r^6 - r),
// r = min(nu~ / (S~ kappa^2 d^2), 10), 10 where S~ is not positive.
LBM_HD LBM_INLINE double f_w(double nu_tilde, double st, double d) {
    double r = 10.0;
    if (st > 0.0) {
        const double q = nu_tilde / (st * (KAPPA * KAPPA * d * d));
        if (q < 10.0) r = q;
    }
    const double r2 = r * r;
    const double g = r + C_W2 * (r2 * r2 * r2 - r);
    const double g2 = g * g;
    const double h = (1.0 + C_W3_6) / (g2 * g2 * g2 + C_W3_6);
    return g * wall::det_exp(wall::det_ln(h) / 6.0);
}

// Largest coefficient (before the division by SIGMA) a face between neighbours takes: the
// diffusion number 1 / 12 (spec 5.2).
constexpr double FACE_MAX = SIGMA / 12.0;

// Diffusion over the six neighbour values nb (spec 5.2). far: the six values two cells away,
// which take what a coefficient has above FACE_MAX, or null (cells beside a wall).
LBM_HD LBM_INLINE double diffusion(double nu, double x, const double* nb,
                                   const double* far = nullptr) {
    double sum = 0.0;
    for (int k = 0; k < 6; ++k) {
        const double v = nb[k];
        double c = nu + 0.5 * (1.0 - C_B2) * x + 0.5 * (1.0 + C_B2) * v;
        if (far != nullptr && c > FACE_MAX) c = FACE_MAX;
        sum += c * (v - x);
    }
    if (far != nullptr) {
        for (int k = 0; k < 6; ++k) {
            const double v = far[k];
            const double c = nu + 0.5 * (1.0 - C_B2) * x + 0.5 * (1.0 + C_B2) * v;
            if (c > FACE_MAX) sum += (c - FACE_MAX) * 0.25 * (v - x);
        }
    }
    return sum / SIGMA;
}

// One step of a cell (spec 5.3): x is nu~ before the step, `advected` its value at the
// departure point, nb the six neighbour values, omega the vorticity magnitude (the slope of
// the wall law in a cell that sees the wall) and d the length of the model.
LBM_HD LBM_INLINE double step(double nu, double x, double advected, const double* nb,
                              double omega, double d, const double* far = nullptr) {
    const double st = s_tilde(omega, x, nu, d);
    const double production = C_B1 * st * x;
    const double rate = c_w1() * f_w(x, st, d) * x / (d * d);
    return floor0((advected + diffusion(nu, x, nb, far) + production) / (1.0 + rate));
}

// nu~ at the wall distance y on the curve k y + c y^2 through the value x0 at the distance y0
// (spec 4.1): what a cell that sees the wall reads at a point of its stencil that is not a
// full cell, and the value of a cut cell. The quadratic part is the cell's difference from
// the wall law, brought to zero at the wall: beyond y0, and beyond its mirror point behind
// the wall, the difference is carried as it is (|y / y0| <= 1 in the quadratic part).
LBM_HD LBM_INLINE double wall_curve(double k, double y, double y0, double x0) {
    if (y0 <= 0.0) return k * y;
    double q = y / y0;
    if (q > 1.0) q = 1.0;
    if (q < -1.0) q = -1.0;
    return k * y + (x0 - k * y0) * q * q;
}

// Weights of the quadratic interpolation of an axis on the offsets -1, 0, 1 at the departure
// coordinate d (spec 5.1).
LBM_HD LBM_INLINE void quadratic_weights(double d, double* w) {
    w[0] = d * (d - 1.0) / 2.0;
    w[1] = (1.0 - d) * (1.0 + d);
    w[2] = d * (d + 1.0) / 2.0;
}

// Vorticity magnitude sqrt(2 W_ij W_ij) from G[3 a + b] = d u_b / d x_a.
LBM_HD LBM_INLINE double vorticity(const double* G) {
    const double w01 = G[1] - G[3];
    const double w02 = G[2] - G[6];
    const double w12 = G[5] - G[7];
    return sqrt(w01 * w01 + w02 * w02 + w12 * w12);
}

// Departure point of the semi-Lagrangian step (compressible.md 6.2, second order):
// d_b = -u_b + (u . grad u)_b / 2.
LBM_HD LBM_INLINE void departure(const double* u, const double* G, double* d) {
    for (int b = 0; b < 3; ++b) {
        d[b] = -u[b] + 0.5 * (u[0] * G[b] + u[1] * G[3 + b] + u[2] * G[6 + b]);
    }
}

} // namespace sa
} // namespace lbm
