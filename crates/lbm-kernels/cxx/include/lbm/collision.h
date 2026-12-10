// The collision operator of docs/spec/collision.md: cumulant relaxation of the second
// moments with the Galilean correction, blended with a finite-difference stress (HRR), third
// and higher cumulants set to zero. Section numbers in the comments refer to that document.
//
// Everything is fp64 built from + - * / and sqrt only, in a fixed order, so the MSVC build
// and the nvcc build (with FMA contraction off) round identically.
//
// Divisions are few on purpose: an fp64 division costs a consumer GPU as much as about
// eight multiplications or additions. 1 / rho is computed once per cell and multiplied
// where the specification writes "/ rho", and 1 / omega is kept as the relaxation time it
// was computed from. That moves results by rounding only, which is what the specification
// asks of an implementation.
#pragma once

#include "../lbm_force.h"
#include "force.h"
#include "lattice.h"

namespace lbm {

// Run-time parameters of one level (spec section 2).
struct Params {
    double nu;        // molecular viscosity
    double r_zeta;    // bulk viscosity over shear viscosity, a property of the fluid
    double omega2;    // > 0: bulk relaxation rate given directly, r_zeta is then ignored
    double sigma;     // stress blend: 1 keeps the cumulant stress, 0 takes the finite-difference one
    double c_wale;    // WALE constant, 0 switches the subgrid model off
    lbm_force_step force; // the body force of the step and of the level's previous step
                          // (docs/spec/force.md 2.4)
    int32_t use_grad; // nonzero: the velocity gradient is computed and passed on (has_grad)
    int32_t pad;
};

// Density deviation, momentum and second moments of one cell (spec section 3).
struct RawMoments {
    double drho;
    double jx, jy, jz;
    double pxx, pyy, pzz, pxy, pxz, pyz;
};

// Sums over the 27 directions. Opposite directions are paired first; the pairs are then
// summed per weight class (8 corners, 12 edges, 6 faces, rest) and the classes are added
// from the smallest weight to the largest, so terms of similar size meet first.
LBM_HD LBM_INLINE RawMoments raw_moments(const double* f) {
    // faces: +x/-x, +y/-y, +z/-z
    const double sx = f[14] + f[12], dx = f[14] - f[12];
    const double sy = f[16] + f[10], dy = f[16] - f[10];
    const double sz = f[22] + f[4], dz = f[22] - f[4];
    // edges: the name gives the plane and the sign of the first component, the second is +1
    const double sxyp = f[17] + f[9], dxyp = f[17] - f[9];   // (+1,+1, 0) and its opposite
    const double sxym = f[15] + f[11], dxym = f[15] - f[11]; // (-1,+1, 0)
    const double sxzp = f[23] + f[3], dxzp = f[23] - f[3];   // (+1, 0,+1)
    const double sxzm = f[21] + f[5], dxzm = f[21] - f[5];   // (-1, 0,+1)
    const double syzp = f[25] + f[1], dyzp = f[25] - f[1];   // ( 0,+1,+1)
    const double syzm = f[19] + f[7], dyzm = f[19] - f[7];   // ( 0,-1,+1)
    // corners: signs of (cx, cy), cz = +1
    const double spp = f[26] + f[0], dpp = f[26] - f[0]; // (+1,+1,+1)
    const double smp = f[24] + f[2], dmp = f[24] - f[2]; // (-1,+1,+1)
    const double spm = f[20] + f[6], dpm = f[20] - f[6]; // (+1,-1,+1)
    const double smm = f[18] + f[8], dmm = f[18] - f[8]; // (-1,-1,+1)

    const double corner = (spp + smp) + (spm + smm);
    const double exy = sxyp + sxym;
    const double exz = sxzp + sxzm;
    const double eyz = syzp + syzm;

    RawMoments m;
    m.drho = ((corner + ((exy + exz) + eyz)) + ((sx + sy) + sz)) + f[13];
    m.jx = (((dpp - dmp) + (dpm - dmm)) + ((dxyp - dxym) + (dxzp - dxzm))) + dx;
    m.jy = (((dpp + dmp) - (dpm + dmm)) + ((dxyp + dxym) + (dyzp - dyzm))) + dy;
    m.jz = (((dpp + dmp) + (dpm + dmm)) + ((dxzp + dxzm) + (dyzp + dyzm))) + dz;
    m.pxx = (corner + (exy + exz)) + sx;
    m.pyy = (corner + (exy + eyz)) + sy;
    m.pzz = (corner + (exz + eyz)) + sz;
    m.pxy = ((spp - smp) - (spm - smm)) + (sxyp - sxym);
    m.pxz = ((spp - smp) + (spm - smm)) + (sxzp - sxzm);
    m.pyz = ((spp + smp) - (spm + smm)) + (syzp - syzm);
    return m;
}

// Macroscopic state of a cell; drho and the velocity u are what the M buffer stores.
struct CellMacro {
    double drho;
    double ux, uy, uz; // u = kick(w): the collision velocity, the middle of the step
    double inv_rho;    // 1 / (1 + drho)
    double wx, wy, wz; // w = j / rho: the velocity of the stored distributions
};

// w = j inv_rho and u = kick(w) (docs/spec/force.md 2.1, 2.2, 2.4): the half step the stored
// distributions still carry, then the implicit half step of this step's force. `x` is the cell
// centre in level-0 cells (force::centre), read only with LBM_FORCE_FIELD; it may be null
// otherwise. Without a force u_a = w_a + 0, the bits of u = j / rho + a / 2 with a = 0.
LBM_HD LBM_INLINE CellMacro macro_of(const RawMoments& m, const Params& prm, const double* x) {
    CellMacro r;
    r.drho = m.drho;
    r.inv_rho = 1.0 / (1.0 + m.drho);
    const double w[3] = {m.jx * r.inv_rho, m.jy * r.inv_rho, m.jz * r.inv_rho};
    double cp[3], cn[3], u[3];
    force::fields(prm.force, x, cp, cn);
    force::kick(prm.force, cp, cn, w, u);
    r.wx = w[0];
    r.wy = w[1];
    r.wz = w[2];
    r.ux = u[0];
    r.uy = u[1];
    r.uz = u[2];
    return r;
}

// macro_of() of a cell whose force needs no position (no LBM_FORCE_FIELD).
LBM_HD LBM_INLINE CellMacro macro_of(const RawMoments& m, const Params& prm) {
    return macro_of(m, prm, nullptr);
}

// k = u - w: the kick, what the force changes in the velocity of the cell (force.md 2.1).
LBM_HD LBM_INLINE void kick_of(const CellMacro& mac, double* k) {
    k[0] = mac.ux - mac.wx;
    k[1] = mac.uy - mac.wy;
    k[2] = mac.uz - mac.wz;
}

// WALE subgrid viscosity (spec section 8). G[3 a + b] = d u_b / d x_a. The powers 3/2, 5/2
// and 5/4 are written with sqrt and products: pow() does not round the same on CPU and GPU.
LBM_HD LBM_INLINE double wale_viscosity(const double* G, double c_wale) {
    // g_ij = d u_i / d x_j = G[j][i]
    const double g00 = G[0], g01 = G[3], g02 = G[6];
    const double g10 = G[1], g11 = G[4], g12 = G[7];
    const double g20 = G[2], g21 = G[5], g22 = G[8];
    const double s01 = 0.5 * (g01 + g10);
    const double s02 = 0.5 * (g02 + g20);
    const double s12 = 0.5 * (g12 + g21);
    // h = g g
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
    const double sdsd = (d00 * d00 + d11 * d11 + d22 * d22) + 2.0 * (d01 * d01 + d02 * d02 + d12 * d12);
    const double ss = (g00 * g00 + g11 * g11 + g22 * g22) + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12);
    const double op1 = sdsd * sqrt(sdsd);
    const double op2 = ss * ss * sqrt(ss) + sdsd * sqrt(sqrt(sdsd));
    return c_wale * c_wale * op1 / (op2 + 1e-30);
}

// One line of the inverse central-moment transform (spec section 6): the moments
// (m0, m1, m2) of a line become the values at velocity -1, 0, +1, in place.
LBM_HD LBM_INLINE void inv_line(double& m0, double& m1, double& m2, double u, double K) {
    const double fm = ((m0 + K) * (u * u - u) + m1 * (2.0 * u - 1.0) + m2) * 0.5;
    const double f0 = m0 * (1.0 - u * u) - 2.0 * u * m1 - m2 - K * u * u;
    const double fp = ((m0 + K) * (u * u + u) + m1 * (2.0 * u + 1.0) + m2) * 0.5;
    m0 = fm;
    m1 = f0;
    m2 = fp;
}

// The same line with K = 0, written out so no multiplication by zero is executed.
LBM_HD LBM_INLINE void inv_line_k0(double& m0, double& m1, double& m2, double u) {
    const double fm = (m0 * (u * u - u) + m1 * (2.0 * u - 1.0) + m2) * 0.5;
    const double f0 = m0 * (1.0 - u * u) - 2.0 * u * m1 - m2;
    const double fp = (m0 * (u * u + u) + m1 * (2.0 * u + 1.0) + m2) * 0.5;
    m0 = fm;
    m1 = f0;
    m2 = fp;
}

// Inverse transform of all 27 central-moment deviations, in place, x then y then z
// (spec section 6). On entry m[a + 3 b + 9 c] is the moment of order (a, b, c); on return
// m[q] is the distribution deviation of direction q. K = g_b g_c, W_i g_c, W_i W_j with
// g = [1, 0, 1/3] and W = [1/6, 2/3, 1/6]; each K is the correctly rounded rational.
LBM_HD LBM_INLINE void inverse_transform(double* m, double ux, double uy, double uz) {
    // x pass: lines of fixed (b, c)
    inv_line(m[0], m[1], m[2], ux, 1.0);
    inv_line_k0(m[3], m[4], m[5], ux);
    inv_line(m[6], m[7], m[8], ux, 1.0 / 3.0);
    inv_line_k0(m[9], m[10], m[11], ux);
    inv_line_k0(m[12], m[13], m[14], ux);
    inv_line_k0(m[15], m[16], m[17], ux);
    inv_line(m[18], m[19], m[20], ux, 1.0 / 3.0);
    inv_line_k0(m[21], m[22], m[23], ux);
    inv_line(m[24], m[25], m[26], ux, 1.0 / 9.0);
    // y pass: lines of fixed (i, c)
    inv_line(m[0], m[3], m[6], uy, 1.0 / 6.0);
    inv_line(m[1], m[4], m[7], uy, 2.0 / 3.0);
    inv_line(m[2], m[5], m[8], uy, 1.0 / 6.0);
    inv_line_k0(m[9], m[12], m[15], uy);
    inv_line_k0(m[10], m[13], m[16], uy);
    inv_line_k0(m[11], m[14], m[17], uy);
    inv_line(m[18], m[21], m[24], uy, 1.0 / 18.0);
    inv_line(m[19], m[22], m[25], uy, 2.0 / 9.0);
    inv_line(m[20], m[23], m[26], uy, 1.0 / 18.0);
    // z pass: lines of fixed (i, j)
    inv_line(m[0], m[9], m[18], uz, 1.0 / 36.0);
    inv_line(m[1], m[10], m[19], uz, 1.0 / 9.0);
    inv_line(m[2], m[11], m[20], uz, 1.0 / 36.0);
    inv_line(m[3], m[12], m[21], uz, 1.0 / 9.0);
    inv_line(m[4], m[13], m[22], uz, 4.0 / 9.0);
    inv_line(m[5], m[14], m[23], uz, 1.0 / 9.0);
    inv_line(m[6], m[15], m[24], uz, 1.0 / 36.0);
    inv_line(m[7], m[16], m[25], uz, 1.0 / 9.0);
    inv_line(m[8], m[17], m[26], uz, 1.0 / 36.0);
}

// Correction after the collision (spec section 6.1). `df` holds the 27 values before the
// collision, `out` those the inverse transform returned. What the collision changed must
// add up to no mass and to the momentum rho * k, k the kick of kick_of() (force.md 2.2; it was
// rho * a before the half-step split); in fp64 it misses both by rounding (the
// line constants 1/6, 2/3, 1/36, 1/9 and 4/9 all round below their value, which alone costs
// 2^-54 u of momentum per step along y and z). The mass residual goes to the rest
// direction and the momentum residual of an axis, with opposite signs, to its two axis
// directions: neither changes the other residuals or a second moment. The sums run over the
// directions in ascending order, as the specification prescribes.
LBM_HD LBM_INLINE void post_correction(const double* df, double rho, const double* k,
                                       double* out) {
    double d[Q];
    for (int q = 0; q < Q; ++q) d[q] = out[q] - df[q];

    double r0 = d[0];
    for (int q = 1; q < Q; ++q) r0 = r0 + d[q];

    // x: directions with q % 3 == 0 carry -1, with q % 3 == 2 carry +1
    double rx = -d[0];
    rx = rx + d[2];
    for (int q = 3; q < Q; q += 3) {
        rx = rx - d[q];
        rx = rx + d[q + 2];
    }
    rx = rx - rho * k[0];
    // y: q in [9 k, 9 k + 3) carries -1, q in [9 k + 6, 9 k + 9) carries +1
    double ry = -d[0];
    ry = ((((ry - d[1]) - d[2]) + d[6]) + d[7]) + d[8];
    for (int q = 9; q < Q; q += 9) {
        ry = (((((ry - d[q]) - d[q + 1]) - d[q + 2]) + d[q + 6]) + d[q + 7]) + d[q + 8];
    }
    ry = ry - rho * k[1];
    // z: q < 9 carries -1, q >= 18 carries +1
    double rz = -d[0];
    for (int q = 1; q < 9; ++q) rz = rz - d[q];
    for (int q = 18; q < Q; ++q) rz = rz + d[q];
    rz = rz - rho * k[2];

    d[14] = d[14] - 0.5 * rx;
    d[12] = d[12] + 0.5 * rx;
    d[16] = d[16] - 0.5 * ry;
    d[10] = d[10] + 0.5 * ry;
    d[22] = d[22] - 0.5 * rz;
    d[4] = d[4] + 0.5 * rz;
    d[Q_REST] = d[Q_REST] - r0;
    for (int q = 0; q < Q; ++q) out[q] = df[q] + d[q];
}

// Second-order central-moment deviations after collision (spec section 4.5).
struct Stress {
    double a, b, c; // m*_xx, m*_yy, m*_zz
    double p, q, r; // m*_xy, m*_xz, m*_yz
};

// Central-moment deviations out[a + 3 b + 9 c] of the state with the given density, first
// central moments (-kx, -ky, -kz) and second central-moment deviations, and with all third
// and higher cumulants zero (spec section 5). `inv_rho` is 1 / (1 + drho).
LBM_HD LBM_INLINE void higher_moments(double drho, double inv_rho, double kx, double ky,
                                      double kz, const Stress& s, double* out) {
    const double third = 1.0 / 3.0;
    const double ninth = 1.0 / 9.0;
    const double inv_rho2 = inv_rho * inv_rho;
    const double a = s.a, b = s.b, c = s.c, p = s.p, q = s.q, r = s.r;

    // fourth order
    const double A2 = (a * b + 2.0 * p * p + (a + b) * third - drho * ninth) * inv_rho;
    const double B2 = (a * c + 2.0 * q * q + (a + c) * third - drho * ninth) * inv_rho;
    const double C2 = (b * c + 2.0 * r * r + (b + c) * third - drho * ninth) * inv_rho;
    const double d1 = ((a + third) * r + 2.0 * p * q) * inv_rho;
    const double d2 = ((b + third) * q + 2.0 * p * r) * inv_rho;
    const double d3 = ((c + third) * p + 2.0 * q * r) * inv_rho;
    // sixth order
    const double t1 = (a * C2 + b * B2 + c * A2 + (a + b + c) * ninth + (A2 + B2 + C2) * third +
                       4.0 * (r * d1 + q * d2 + p * d3)) *
                      inv_rho;
    const double t2 = (16.0 * p * q * r + 4.0 * (q * q * b + r * r * a + p * p * c) +
                       (4.0 / 3.0) * (p * p + q * q + r * r) + 2.0 * a * b * c +
                       (2.0 / 3.0) * (a * b + b * c + c * a) + (2.0 / 9.0) * (a + b + c)) *
                      inv_rho2;
    const double t3 = (drho - drho * drho) * (1.0 / 27.0) * inv_rho2;

    // m[a + 3 b + 9 c]; the third- and fifth-order entries stay zero
    out[0] = drho;
    out[1] = -kx;
    out[2] = a;
    out[3] = -ky;
    out[4] = p;
    out[5] = 0.0;
    out[6] = b;
    out[7] = 0.0;
    out[8] = A2;
    out[9] = -kz;
    out[10] = q;
    out[11] = 0.0;
    out[12] = r;
    out[13] = 0.0;
    out[14] = d1;
    out[15] = 0.0;
    out[16] = d2;
    out[17] = 0.0;
    out[18] = c;
    out[19] = 0.0;
    out[20] = B2;
    out[21] = 0.0;
    out[22] = d3;
    out[23] = 0.0;
    out[24] = C2;
    out[25] = 0.0;
    out[26] = t1 - t2 + t3;
}

// Distribution with the given density, velocity, first central moments (-kx, -ky, -kz) and
// second central-moment deviations, and with all third and higher cumulants zero (spec
// sections 5 and 6). The post-collision state is built with this, and so is any cell that
// has to be reconstructed from macroscopic data. `out` receives 27 deviations.
LBM_HD LBM_INLINE void reconstruct(double drho, double inv_rho, double ux, double uy, double uz,
                                   double kx, double ky, double kz, const Stress& s,
                                   double* out) {
    higher_moments(drho, inv_rho, kx, ky, kz, s, out);
    inverse_transform(out, ux, uy, uz);
}

// What collide() reports besides the distribution.
struct CollideInfo {
    double drho;
    double ux, uy, uz;
    double rho;
    double nu_t; // subgrid viscosity used
};

// The subgrid viscosity a collision uses (spec section 4.2): WALE of the velocity gradient
// when there is one and C_w > 0, zero otherwise.
LBM_HD LBM_INLINE double subgrid_viscosity(const double* G, bool has_grad, const Params& prm) {
    return (has_grad && prm.c_wale > 0.0) ? wale_viscosity(G, prm.c_wale) : 0.0;
}

// Collision of one cell from its raw moments and `mac` = macro_of(mo, prm) (spec sections 3
// to 6), without the correction of section 6.1, which post_correction() applies to the
// result. Up to that correction the operator needs nothing else of the pre-collision
// distribution: every cumulant above second order is replaced. The velocity gradient
// `G[3 a + b]` = d u_b / d x_a and the density gradient `grho[a]` = d rho / d x_a are read
// only when `has_grad` is true; `nu_t_of()` returns the subgrid viscosity, subgrid_viscosity()
// of the same gradient, and is called where the relaxation rates are computed (computing it
// earlier gives the same bits, but the GPU build then needs 2 to 6 % more time with WALE,
// docs/reports/kernel_bench.md section 10); `out` receives the 27 post-collision deviations.
template <class NuT>
LBM_HD LBM_INLINE void collide_moments_with(const RawMoments& mo, const CellMacro& mac,
                                            const double* G, const double* grho, bool has_grad,
                                            const NuT& nu_t_of, const Params& prm, double* out,
                                            CollideInfo& info) {
    const double third = 1.0 / 3.0;

    // section 3: velocity and central moments. The second central moments are taken about w,
    // the velocity of the stored distributions: the half steps of the force shift the
    // distribution in velocity space and leave its central moments as they are (force.md
    // 2.2). The first central moments after the collision are zero about u; what goes in is
    // j - rho w, zero in exact arithmetic and the rounding residual of j / rho otherwise
    // (without a force u = w, the expression and the bits of j - rho u before the split).
    const double drho = mo.drho;
    const double rho = 1.0 + drho;
    const double jx = mo.jx, jy = mo.jy, jz = mo.jz;
    const double ux = mac.ux, uy = mac.uy, uz = mac.uz;
    const double wx = mac.wx, wy = mac.wy, wz = mac.wz;

    const double mxx = mo.pxx - 2.0 * wx * jx + rho * wx * wx;
    const double myy = mo.pyy - 2.0 * wy * jy + rho * wy * wy;
    const double mzz = mo.pzz - 2.0 * wz * jz + rho * wz * wz;
    const double mxy = mo.pxy - wx * jy - wy * jx + rho * wx * wy;
    const double mxz = mo.pxz - wx * jz - wz * jx + rho * wx * wz;
    const double myz = mo.pyz - wy * jz - wz * jy + rho * wy * wz;
    const double kx = jx - rho * wx;
    const double ky = jy - rho * wy;
    const double kz = jz - rho * wz;
    const double ux2 = ux * ux, uy2 = uy * uy, uz2 = uz * uz;

    // section 4.1: non-equilibrium part
    double nxx = mxx - drho * third;
    double nyy = myy - drho * third;
    double nzz = mzz - drho * third;
    double nxy = mxy, nxz = mxz, nyz = myz;

    // section 4.2: relaxation rates
    const double nu_t = nu_t_of();
    const double nu_eff = prm.nu + nu_t;
    const double tau1 = 3.0 * nu_eff + 0.5;
    const double omega1 = 1.0 / tau1;
    double tau2, omega2;
    if (prm.omega2 > 0.0) {
        omega2 = prm.omega2;
        tau2 = 1.0 / omega2;
    } else {
        tau2 = 4.5 * (prm.r_zeta * nu_eff) + 0.5;
        omega2 = 1.0 / tau2;
    }
    const double half_inv_rho = 0.5 * mac.inv_rho;

    // section 4.3: blend with the finite-difference stress
    if (has_grad) {
        const double sigma = prm.sigma;
        const double trG = G[0] + G[4] + G[8];
        const double cs = -(rho * tau1 * third);
        const double fxy = cs * (G[1] + G[3]);
        const double fxz = cs * (G[2] + G[6]);
        const double fyz = cs * (G[5] + G[7]);
        const double cd = 2.0 * cs;
        const double cb = -(2.0 * rho * tau2 * (1.0 / 9.0)) * trG;
        double fxx = cd * (G[0] - trG * third) + cb;
        double fyy = cd * (G[4] - trG * third) + cb;
        double fzz = cd * (G[8] - trG * third) + cb;
        // Lattice defect terms: the diagonal non-equilibrium of the populations also holds
        // the part of d_a(rho u_a^3) that D3Q27 cannot represent. The velocity-gradient
        // part does not depend on the relaxation rates, the density-gradient part sits
        // there multiplied by the relaxation times (deviatoric part tau1, trace part tau2).
        const double dfc = 1.5 * rho;
        fxx = fxx + dfc * ux2 * G[0];
        fyy = fyy + dfc * uy2 * G[4];
        fzz = fzz + dfc * uz2 * G[8];
        const double rx = ux2 * ux * grho[0];
        const double ry = uy2 * uy * grho[1];
        const double rz = uz2 * uz * grho[2];
        const double rm = (rx + ry + rz) * third;
        const double rb = rm * tau2;
        fxx = fxx + (rx - rm) * tau1 + rb;
        fyy = fyy + (ry - rm) * tau1 + rb;
        fzz = fzz + (rz - rm) * tau1 + rb;
        nxx = sigma * nxx + (1.0 - sigma) * fxx;
        nyy = sigma * nyy + (1.0 - sigma) * fyy;
        nzz = sigma * nzz + (1.0 - sigma) * fzz;
        nxy = sigma * nxy + (1.0 - sigma) * fxy;
        nxz = sigma * nxz + (1.0 - sigma) * fxz;
        nyz = sigma * nyz + (1.0 - sigma) * fyz;
    }

    // section 4.4: relaxation with the Galilean correction
    const double A = nxx - nyy;
    const double B = nxx - nzz;
    const double T = nxx + nyy + nzz;
    const double Dx = -(omega1 * half_inv_rho) * (A + B) - (omega2 * half_inv_rho) * T;
    const double Dy = Dx + (3.0 * omega1 * half_inv_rho) * A;
    const double Dz = Dx + (3.0 * omega1 * half_inv_rho) * B;
    const double As = (1.0 - omega1) * A - 3.0 * rho * (1.0 - omega1 * 0.5) * (ux2 * Dx - uy2 * Dy);
    const double Bs = (1.0 - omega1) * B - 3.0 * rho * (1.0 - omega1 * 0.5) * (ux2 * Dx - uz2 * Dz);
    const double Ts = (1.0 - omega2) * T -
                      3.0 * rho * (1.0 - omega2 * 0.5) * (ux2 * Dx + uy2 * Dy + uz2 * Dz);

    // section 4.5: post-collision second moments
    Stress s;
    s.a = (As + Bs + Ts) * third + drho * third;
    s.b = (Ts - 2.0 * As + Bs) * third + drho * third;
    s.c = (Ts + As - 2.0 * Bs) * third + drho * third;
    s.p = (1.0 - omega1) * nxy;
    s.q = (1.0 - omega1) * nxz;
    s.r = (1.0 - omega1) * nyz;

    // sections 5 and 6
    reconstruct(drho, mac.inv_rho, ux, uy, uz, kx, ky, kz, s, out);

    info.drho = drho;
    info.ux = ux;
    info.uy = uy;
    info.uz = uz;
    info.rho = rho;
    info.nu_t = nu_t;
}

// collide_moments_with() with the subgrid viscosity of the gradient G.
LBM_HD LBM_INLINE void collide_moments(const RawMoments& mo, const CellMacro& mac,
                                       const double* G, const double* grho, bool has_grad,
                                       const Params& prm, double* out, CollideInfo& info) {
    collide_moments_with(
        mo, mac, G, grho, has_grad, [&] { return subgrid_viscosity(G, has_grad, prm); }, prm, out,
        info);
}

// Collision of one cell from its 27 pre-collision deviations `df`; `out` must not be `df`.
// `corrected` applies section 6.1; it is false only for checks of the formulas themselves.
// `x` is the cell centre (macro_of()), null without LBM_FORCE_FIELD.
LBM_HD LBM_INLINE void collide(const double* df, const double* G, const double* grho,
                               bool has_grad, const Params& prm, bool corrected, double* out,
                               CollideInfo& info, const double* x = nullptr) {
    const RawMoments mo = raw_moments(df);
    const CellMacro mac = macro_of(mo, prm, x);
    collide_moments(mo, mac, G, grho, has_grad, prm, out, info);
    if (corrected) {
        double k[3];
        kick_of(mac, k);
        post_correction(df, info.rho, k, out);
    }
}

} // namespace lbm
