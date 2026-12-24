// Menter's k-omega SST model (docs/spec/turbulence.md 14): the functions of one cell. They follow
// crates/lbm-wall/src/sst.rs operation by operation and in the same order, with + - * / sqrt,
// comparisons and the deterministic exp of wall.h only, so the CPU, the GPU and the Rust reference
// give the same bits. Divisions are few (docs/spec/compressible.md 17.2).
//
// The model is the version of 2003 with the sustaining terms of Spalart and Rumsey (2007),
// constants as published. The turbulent stress is the eddy viscosity's alone. Values are in
// lattice units of the cell's level: k is a velocity squared and the same on every level, omega
// is a rate per step.
#pragma once

#include <cmath>

#include "wall.h"

namespace lbm {
namespace sst {

// ==================== k-omega SST: begin (turbulence.md 14.3)
constexpr double SIGMA_K1 = 0.85;
constexpr double SIGMA_K2 = 1.0;
constexpr double SIGMA_W1 = 0.5;
constexpr double SIGMA_W2 = 0.856;
constexpr double BETA_1 = 0.075;
constexpr double BETA_2 = 0.0828;
constexpr double GAMMA_1 = 5.0 / 9.0;
constexpr double GAMMA_2 = 0.44;
constexpr double BETA_STAR = 0.09;
constexpr double ROOT_BETA_STAR = 0.3;
constexpr double KAPPA = 0.41;
constexpr double A1 = 0.31;
constexpr double P_LIMIT = 10.0;
// DDES (turbulence.md 14.7): the length of the grid in the destruction of k is this many cell
// edges, the inner (k-omega) and the outer (k-epsilon) value.
constexpr double C_DES_1 = 0.78;
constexpr double C_DES_2 = 0.61;
// DDES: strength of the shielding where the flow runs along the wall, f_d = 1 - tanh((C beta
// r_d)^3) with the factor beta of sa::flow_alignment (lbm_wall::sst::C_SHIELD_ALIGNED).
constexpr double C_SHIELD = 50.0;
// Largest coefficient a face between neighbours takes: the diffusion number 1 / 12.
constexpr double FACE_MAX = 1.0 / 12.0;
// A cell of the wall function has its log-layer values at a wall distance not below this.
constexpr double WALL_DISTANCE_MIN = 1.0 / 16.0;
// Square of the height in wall units below which a row of a wall column holds the omega of the
// viscous sublayer: y+ < 2.5.
constexpr double SUBLAYER_2 = 6.25;

// tanh x for x >= 0.
LBM_HD LBM_INLINE double tanh_pos(double x) {
    const double e = wall::det_exp(-2.0 * x);
    return (1.0 - e) / (1.0 + e);
}

// The blending functions of a cell and what they share with its step: F1, F2, the cross
// diffusion of omega where F1 = 0, and 1 / omega.
struct Blend {
    double f1, f2, cross, inv_omega;
};

// From the values before the step: molecular viscosity, k, omega, the wall distance d (very large
// without a wall: both functions are 0 then) and grad k . grad omega.
LBM_HD LBM_INLINE Blend blend(double nu, double k, double omega, double d, double gkgw,
                              double cd_min) {
    const double iw = 1.0 / omega;
    const double id = 1.0 / d;
    const double id2 = id * id;
    const double a = sqrt(k) * iw * id * (1.0 / BETA_STAR);
    const double b = 500.0 * nu * id2 * iw;
    const double cross = 2.0 * SIGMA_W2 * gkgw * iw;
    const double cd = cross > cd_min ? cross : cd_min;
    const double c = 4.0 * SIGMA_W2 * k * id2 / cd;
    double arg1 = a > b ? a : b;
    if (c < arg1) arg1 = c;
    const double a2 = arg1 * arg1;
    const double twice = 2.0 * a;
    const double arg2 = twice > b ? twice : b;
    Blend r;
    r.f1 = tanh_pos(a2 * a2);
    r.f2 = tanh_pos(arg2 * arg2);
    r.cross = cross;
    r.inv_omega = iw;
    return r;
}

// Eddy viscosity a1 k / max(a1 omega, S F2); sf is S F2.
LBM_HD LBM_INLINE double eddy_viscosity(double k, double omega, double sf) {
    const double a = A1 * omega;
    return A1 * k / (a > sf ? a : sf);
}

// S F2 of a cell that is given the eddy viscosity nu_t with its k (the ghosts of a level, spec
// 14.8): a1 k / nu_t, with which eddy_viscosity gives nu_t back where that is not above
// k / omega, and k / omega elsewhere. Zero for no eddy viscosity.
LBM_HD LBM_INLINE double limit_of(double k, double nu_t) {
    return nu_t > 0.0 ? A1 * k / nu_t : 0.0;
}

// k / nu_t: omega, or S F2 / a1 where Bradshaw's bound holds the eddy viscosity.
LBM_HD LBM_INLINE double rate(double omega, double sf) {
    const double scaled = sf * (1.0 / A1);
    return omega > scaled ? omega : scaled;
}

// omega of the viscous sublayer at a height with the inverse square inv_y2: 6 nu / (beta_1 y^2).
LBM_HD LBM_INLINE double sublayer_omega(double nu, double inv_y2) {
    return (6.0 / BETA_1) * nu * inv_y2;
}

// omega at the wall for a first row at the height y1 (Menter): 60 nu / (beta_1 y1^2).
LBM_HD LBM_INLINE double wall_omega(double nu, double y1) {
    return 60.0 * nu / (BETA_1 * (y1 * y1));
}

// Diffusion of a transported value x over its six neighbour values nb:
// sum (nu + sigma (nu_t + nu_t') / 2) (x' - x). far, nut_far: the six values two cells away and
// their eddy viscosities, which take what a coefficient has above FACE_MAX; null where they are
// not full cells.
LBM_HD LBM_INLINE double diffusion(double nu, double sigma, double nut, double x, const double* nb,
                                   const double* nut_nb, const double* far,
                                   const double* nut_far) {
    const double half = 0.5 * sigma;
    const double own = nu + half * nut;
    double sum = 0.0;
    for (int i = 0; i < 6; ++i) {
        double c = own + half * nut_nb[i];
        if (far != nullptr && c > FACE_MAX) c = FACE_MAX;
        sum += c * (nb[i] - x);
    }
    if (far != nullptr) {
        for (int i = 0; i < 6; ++i) {
            const double c = own + half * nut_far[i];
            if (c > FACE_MAX) sum += (c - FACE_MAX) * 0.25 * (far[i] - x);
        }
    }
    return sum;
}

// What the step of a cell reads of the cell itself: molecular viscosity, k and omega before the
// step, wall distance, S F2 of the eddy viscosity nut of this step, S^2 = 2 S_ab S_ab, the
// divergence of the velocity, and the shielding function of DDES (0: the model as it is).
struct Node {
    double nu, k, omega, d, sf, nut, s2, div, fd;
};

// What it reads around it: k and omega at the departure point, the lower bound of each, the six
// neighbours' k, omega and eddy viscosity in the order -x, +x, -y, +y, -z, +z, and the same two
// cells away (all three null where those are not full cells).
struct Around {
    double advected[2];
    double low[2];
    const double* k;
    const double* omega;
    const double* nut;
    const double* far_k;
    const double* far_omega;
    const double* far_nut;
};

// A cell after its step: k, omega, and S F2 for the eddy viscosity of the next step.
struct Stepped {
    double k, omega, sf;
};

// The smallest of x, the six values nb and low, by comparisons.
LBM_HD LBM_INLINE double smallest(double x, const double* nb, double low) {
    double m = low < x ? low : x;
    for (int i = 0; i < 6; ++i) {
        if (nb[i] < m) m = nb[i];
    }
    return m;
}

// The destruction of k over k, per step: beta* omega. With the shielding function fd > 0 of DDES
// it is sqrt(k) / l, l = l_R - fd max(0, l_R - l_L) with the length of the model
// l_R = sqrt(k) / (beta* omega) and that of the grid l_L = C_DES cell edges, C_DES blended by F1
// (spec 14.7). Computed as fd l_L + (1 - fd) l_R where l_R > l_L (lbm_wall::sst::destruction).
LBM_HD LBM_INLINE double destruction(const Node& n, const Blend& b) {
    if (n.fd > 0.0) {
        const double root = sqrt(n.k);
        const double lr = root * b.inv_omega * (1.0 / BETA_STAR);
        const double ll = C_DES_2 + b.f1 * (C_DES_1 - C_DES_2);
        if (lr > ll) return root / (n.fd * ll + (1.0 - n.fd) * lr);
    }
    return BETA_STAR * n.omega;
}

// One step of a cell (spec 14.4). amb_k, amb_omega: the values of the stream that the sustaining
// terms hold; cd_min: the floor of the cross diffusion in F1.
LBM_HD LBM_INLINE Stepped step(const Node& n, double amb_k, double amb_omega, double cd_min,
                               const Around& a) {
    double gkgw = 0.0;
    for (int i = 0; i < 3; ++i) {
        gkgw += (a.k[2 * i + 1] - a.k[2 * i]) * (a.omega[2 * i + 1] - a.omega[2 * i]);
    }
    const Blend b = blend(n.nu, n.k, n.omega, n.d, 0.25 * gkgw, cd_min);
    const double sigma_k = SIGMA_K2 + b.f1 * (SIGMA_K1 - SIGMA_K2);
    const double sigma_w = SIGMA_W2 + b.f1 * (SIGMA_W1 - SIGMA_W2);
    const double beta = BETA_2 + b.f1 * (BETA_1 - BETA_2);
    const double gamma = GAMMA_2 + b.f1 * (GAMMA_1 - GAMMA_2);
    // transport: the departure point's value and the diffusion, not below the neighbours
    const double dk = diffusion(n.nu, sigma_k, n.nut, n.k, a.k, a.nut, a.far_k, a.far_nut);
    const double dw =
        diffusion(n.nu, sigma_w, n.nut, n.omega, a.omega, a.nut, a.far_omega, a.far_nut);
    const double lk = smallest(n.k, a.k, a.low[0]);
    const double lw = smallest(n.omega, a.omega, a.low[1]);
    double ks = a.advected[0] + dk;
    if (ks < lk) ks = lk;
    double ws = a.advected[1] + dw;
    if (ws < lw) ws = lw;
    // sources: r = k / nu_t, production over k and over nu_t, both with the limit
    const double r = rate(n.omega, n.sf);
    const double third2 = 2.0 / 3.0;
    const double sd = n.s2 - third2 * (n.div * n.div);
    const double limit = P_LIMIT * BETA_STAR * n.omega;
    double qk = sd / r - third2 * n.div;
    if (limit < qk) qk = limit;
    double pw = sd - third2 * (r * n.div);
    const double limit_w = limit * r;
    if (limit_w < pw) pw = limit_w;
    pw *= gamma;
    const double cross = (1.0 - b.f1) * b.cross;
    double k_num = ks + BETA_STAR * amb_omega * amb_k;
    double k_den = 1.0 + destruction(n, b);
    if (qk > 0.0) {
        k_num += n.k * qk;
    } else {
        k_den -= qk;
    }
    double w_num = ws + beta * (amb_omega * amb_omega);
    double w_neg = 0.0;
    if (pw > 0.0) {
        w_num += pw;
    } else {
        w_neg -= pw;
    }
    if (cross > 0.0) {
        w_num += cross;
    } else {
        w_neg -= cross;
    }
    const double w_den = 1.0 + beta * n.omega + w_neg * b.inv_omega;
    Stepped out;
    out.k = k_num / k_den;
    out.omega = w_num / w_den;
    out.sf = sqrt(n.s2) * b.f2;
    return out;
}

// k and omega of a cell of the wall function (spec 14.5): the values of the log layer at the wall
// distance d, k = u_tau^2 / sqrt(beta*) and omega from the viscous and the log layer's value,
// added as squares. ut2 = tau_w / rho >= 0.
LBM_HD LBM_INLINE void wall_values(double nu, double ut2, double d, double* out) {
    const double dd = d > WALL_DISTANCE_MIN ? d : WALL_DISTANCE_MIN;
    const double id = 1.0 / dd;
    const double viscous = 6.0 * nu * (id * id) * (1.0 / BETA_1);
    const double log = sqrt(ut2) * id * (1.0 / (ROOT_BETA_STAR * KAPPA));
    out[0] = ut2 * (1.0 / ROOT_BETA_STAR);
    out[1] = sqrt(viscous * viscous + log * log);
}
// ==================== k-omega SST: end

} // namespace sst
} // namespace lbm
