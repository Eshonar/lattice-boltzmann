// The Spalart-Allmaras model of the boundary layer (docs/spec/turbulence.md 2, 5, 9): the
// functions of one cell. They follow crates/lbm-wall/src/sa.rs operation by operation and in
// the same order, with + - * / sqrt, comparisons, the root of root.h and the deterministic exp
// of wall.h only, so the CPU, the GPU and the Rust reference give the same bits. Divisions are
// few: one costs a GPU as much as eight or nine multiplications (docs/spec/compressible.md 17.2).
//
// The model is SA without the f_t2 term, with the limiter of the modified vorticity of
// Allmaras, Johnson and Spalart (2012). Values are in lattice units of the cell's level.
#pragma once

#include "root.h"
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
constexpr double C_V1_3 = C_V1 * C_V1 * C_V1;
constexpr double INV_K2 = 1.0 / (KAPPA * KAPPA);
constexpr double ROOT_65 = 2.0051747451504216; // (1 + c_w3^6)^(1/6)
constexpr double C_2 = 0.7;
constexpr double C_3 = 0.9;
// the shielding of DDES (spec 3.2)
constexpr double C_DES = 0.65;
constexpr double F_W_STAR = 0.424;         // f_w in the equilibrium of the LES mode
constexpr double C_SHIELD = 50.0;          // strength along the wall
constexpr double COS_ALIGNED = 0.9961946980917455;  // 5 degrees: the whole strength up to here
constexpr double COS_DETACHED = 0.8660254037844386; // 30 degrees: none from here on

// max(v, 0) as a comparison: +0 for -0 and for NaN (lbm_wall::sa::floor0).
LBM_HD LBM_INLINE double floor0(double v) { return v > 0.0 ? v : 0.0; }

// c_w1 = c_b1 / kappa^2 + (1 + c_b2) / sigma.
LBM_HD LBM_INLINE double c_w1() { return C_B1 / (KAPPA * KAPPA) + (1.0 + C_B2) / SIGMA; }

LBM_HD LBM_INLINE double f_v1(double chi) {
    const double c3 = chi * chi * chi;
    return c3 / (c3 + C_V1_3);
}

// f_v2 = 1 - chi / (1 + chi f_v1(chi)), with one division.
LBM_HD LBM_INLINE double f_v2(double chi) {
    const double c3 = chi * chi * chi;
    const double v = c3 + C_V1_3;
    return 1.0 - chi * v / (v + chi * c3);
}

// nu_t = nu~ f_v1(nu~ / nu).
LBM_HD LBM_INLINE double eddy_viscosity(double nu_tilde, double nu) {
    return nu_tilde * f_v1(nu_tilde / nu);
}

// Modified vorticity S~ = Omega + s f_v2(chi) with the 2012 limiter: s = nu~ / (kappa^2 d^2),
// chi = nu~ / nu.
LBM_HD LBM_INLINE double s_tilde(double omega, double s, double chi) {
    const double sbar = s * f_v2(chi);
    if (sbar >= -C_2 * omega) return omega + sbar;
    return omega + omega * (C_2 * C_2 * omega + C_3 * sbar) / ((C_3 - 2.0 * C_2) * omega - sbar);
}

// Destruction function f_w = g [(1 + c_w3^6) / (g^6 + c_w3^6)]^(1/6), g = r + c_w2 (r^6 - r),
// r = min(s / S~, 10) with s = nu~ / (kappa^2 d^2), 10 where S~ is not positive.
LBM_HD LBM_INLINE double f_w(double s, double st) {
    double r = 10.0;
    if (st > 0.0) {
        const double q = s / st;
        if (q < 10.0) r = q;
    }
    const double r2 = r * r;
    const double g = r + C_W2 * (r2 * r2 * r2 - r);
    const double g2 = g * g;
    return g * (ROOT_65 * inverse_sixth_root(g2 * g2 * g2 + C_W3_6));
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
    return sum * (1.0 / SIGMA);
}

// One step of a cell (spec 5.3): x is nu~ before the step, `advected` its value at the
// departure point, nb the six neighbour values, omega the vorticity magnitude (the slope of
// the wall law in a cell that sees the wall) and d the length of the model.
LBM_HD LBM_INLINE double step(double nu, double x, double advected, const double* nb,
                              double omega, double d, const double* far = nullptr) {
    const double y2 = 1.0 / (d * d);
    const double s = x * (INV_K2 * y2);
    const double st = s_tilde(omega, s, x / nu);
    const double production = C_B1 * st * x;
    const double rate = c_w1() * f_w(s, st) * x * y2;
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

// Shielding function 1 - tanh((c r_d)^3) with r_d = (nu_t + nu) / (|grad u| kappa^2 d^2),
// grad_norm = sqrt(U_ij U_ij): 0 inside an attached layer, 1 outside. As 2 E / (1 + E) with
// E = exp(-2 (c r_d)^3) (lbm_wall::sa::shield).
LBM_HD LBM_INLINE double shield(double nu_t, double nu, double grad_norm, double d, double c) {
    const double g = grad_norm > 1e-10 ? grad_norm : 1e-10;
    const double rd = (nu_t + nu) / (g * (KAPPA * KAPPA * d * d));
    const double a = c * rd;
    const double e = wall::det_exp(-2.0 * (a * a * a));
    return 2.0 * e / (1.0 + e);
}

// cos(pi t) for t in [0, 1/2], from the series (lbm_wall::sa::cos_pi).
LBM_HD LBM_INLINE double cos_pi_half(double t) {
    const double x = 3.141592653589793 * t;
    const double x2 = x * x;
    double c = 1.0;
    // Horner in x^2 from the term x^22 / 22! down
    for (int k = 11; k >= 1; --k) c = 1.0 - c * x2 / (double)((2 * k - 1) * (2 * k));
    return c;
}

// Factor on the strength of the shielding by the direction of the flow: 1 where the velocity u
// is within 5 degrees of the plane of the wall (n is along the gradient of the wall distance),
// 0 beyond 30 degrees, (1 + cos(pi t)) / 2 between with t linear in the cosine of the angle.
// 1 without a direction. Walls at rest (lbm_wall::sa::flow_alignment).
LBM_HD LBM_INLINE double flow_alignment(const double* u, const double* n) {
    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    const double nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    const double un = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
    if (uu <= 0.0 || nn <= 0.0) return 1.0;
    const double c = sqrt(floor0(1.0 - un * un / (uu * nn)));
    if (c >= COS_ALIGNED) return 1.0;
    if (c <= COS_DETACHED) return 0.0;
    const double t = (c - COS_ALIGNED) / (COS_DETACHED - COS_ALIGNED);
    return 0.5 * (1.0 + (t <= 0.5 ? cos_pi_half(t) : -cos_pi_half(1.0 - t)));
}

// Length of the model in DDES, d~ = d - f_d max(0, d - l) with l = C_DES psi times the cell
// edge (1), psi^2 = min(100, (1 - c_b1 f_v2 / (c_w1 kappa^2 f_w*)) / f_v1) at chi = nu~ / nu.
// Computed as f_d l + (1 - f_d) d: without a wall (d = 1e30) the difference of the two large
// numbers would leave no length at all (lbm_wall::sa::psi, ddes_length).
LBM_HD LBM_INLINE double ddes_length(double d, double f_d, double chi) {
    const double v =
        (1.0 - C_B1 * f_v2(chi) / (c_w1() * (KAPPA * KAPPA) * F_W_STAR)) / f_v1(chi);
    const double psi = v < 100.0 ? sqrt(v) : 10.0; // v is +inf at chi = 0
    const double l = C_DES * psi;
    return d > l ? f_d * l + (1.0 - f_d) * d : d;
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
