// Moving the total energy E and the entropy variable A between two refinement levels
// (docs/spec/compressible.md section 13.8), one parent cell at a time. CPU and GPU builds use
// these functions alike.
//
// E is kept exactly: a cell of level l holds E (int64, units of 2^-60 of energy density) and
// a remainder r (uint32) in units of 1/N_l of E's unit, N_l = 8^(L - l) with L the finest
// level of the run, 0 <= r < N_l. The energy of the cell, in units of 2^-60 times the volume
// of a finest cell, is E * N_l + r; restriction, prolongation and refluxing keep the sum of
// that over all real cells unchanged. The finest level has N = 1 and r = 0.
//
// Children of a parent are in octant order o = x + 2y + 4z (bit set: the upper half of that
// axis). n_child is N of the child level; the parent's N is 8 * n_child.
#pragma once

#include "comp.h"
#include "coupling.h"
#include "sa.h"
#include "sst.h"

namespace lbm {
namespace comp {

constexpr int OCTANTS = 8;

// N = 8^levels_below for a level levels_below levels above the finest (0..10).
LBM_HD LBM_INLINE uint32_t energy_subunits(int levels_below) {
    uint32_t n = 1u;
    for (int i = 0; i < levels_below; ++i) n *= 8u;
    return n;
}

// Parent of eight children (a covered cell, or the cell that replaces them when the level
// is coarsened): the exact sum. E_NONE when a child is not fluid or has no total energy.
LBM_HD LBM_INLINE void restrict_energy(const int64_t* e, const uint32_t* r, bool all_fluid,
                                       uint32_t n_child, int64_t& e_p, uint32_t& r_p) {
    e_p = ENERGY_NONE;
    r_p = 0u;
    if (!all_fluid) return;
    int64_t whole = 0;  // sum of floor(e_k / 8)
    int64_t low = 0;    // sum of e_k mod 8, 0..56
    uint64_t sub = 0u;  // sum of r_k, below 8 n_child
    for (int k = 0; k < OCTANTS; ++k) {
        if (e[k] == ENERGY_NONE) return;
        whole += e[k] >> 3; // arithmetic shift: floor division
        low += e[k] & 7;
        sub += r[k];
    }
    const uint64_t n_parent = (uint64_t)n_child * 8u;
    int64_t ep = whole + (low >> 3);
    uint64_t rp = (uint64_t)(low & 7) * n_child + sub;
    if (rp >= n_parent) {
        rp -= n_parent;
        ep += 1;
    }
    e_p = ep;
    r_p = (uint32_t)rp;
}

// A of the parent: the mass-weighted mean over the fluid children, summed in octant order.
// The mean of A is at least exp(mean of ln A), so mixing does not lower the entropy. Zero
// when no child is fluid (the parent is then not fluid and A is not read).
LBM_HD LBM_INLINE double restrict_entropy(const double* drho, const double* a,
                                          const bool* fluid) {
    double mass = 0.0;
    double mass_a = 0.0;
    for (int k = 0; k < OCTANTS; ++k) {
        if (!fluid[k]) continue;
        const double rho = 1.0 + drho[k];
        mass += rho;
        mass_a += rho * a[k];
    }
    return mass > 0.0 ? mass_a / mass : 0.0;
}

// Limited slope of E along one axis for prolongation: minmod of the one-sided differences,
// divided by 4 (the children's centres lie a quarter of a parent cell off), cut toward zero.
// Zero when a cell has no total energy. Computed in fp64: any integer slope keeps the sum of
// the children exact, and the rounding is the same on every device.
LBM_HD LBM_INLINE int64_t energy_slope(int64_t e_minus, int64_t e_0, int64_t e_plus) {
    if (e_minus == ENERGY_NONE || e_0 == ENERGY_NONE || e_plus == ENERGY_NONE) return 0;
    const double dm = (double)e_0 - (double)e_minus;
    const double dp = (double)e_plus - (double)e_0;
    double m = 0.0;
    if (dm > 0.0 && dp > 0.0) {
        m = dm < dp ? dm : dp;
    } else if (dm < 0.0 && dp < 0.0) {
        m = dm > dp ? dm : dp;
    }
    return (int64_t)(m * 0.25); // the conversion cuts toward zero
}

// Eight children of a parent (refinement): E_k = E_p + sum over the axes of +-slope, so the
// children sum to exactly 8 E_p; the parent's remainder is shared out, the first r_p mod 8
// children in octant order taking one more sub-unit.
LBM_HD LBM_INLINE void prolong_energy(int64_t e_p, uint32_t r_p, const int64_t* slope,
                                      uint32_t n_child, int64_t* e, uint32_t* r) {
    if (e_p == ENERGY_NONE) {
        for (int k = 0; k < OCTANTS; ++k) {
            e[k] = ENERGY_NONE;
            r[k] = 0u;
        }
        return;
    }
    const uint32_t base = r_p / 8u;
    const uint32_t extra = r_p % 8u;
    for (int k = 0; k < OCTANTS; ++k) {
        int64_t v = e_p;
        v += (k & 1) ? slope[0] : -slope[0];
        v += (k & 2) ? slope[1] : -slope[1];
        v += (k & 4) ? slope[2] : -slope[2];
        uint32_t rk = base + ((uint32_t)k < extra ? 1u : 0u);
        if (rk >= n_child) {
            rk -= n_child;
            v += 1;
        }
        e[k] = v;
        r[k] = rk;
    }
}

// A of the children: the parent's value. Where E exists, the next synchronising
// macroscopic pass rewrites A from E.
LBM_HD LBM_INLINE void prolong_entropy(double a_p, double* a) {
    for (int k = 0; k < OCTANTS; ++k) a[k] = a_p;
}

// Flux correction of a real coarse cell at the interface: its energy pass took away a_coarse
// (the sum of its outward coarse fluxes through faces shared with covered cells); the fine
// level moved a_fine (the outward fine fluxes through the four fine faces on each of those
// faces, over both fine steps) in fine cells' units. E += a_coarse - a_fine / 8, exactly.
// Not for a cell without total energy (left alone), nor when a flux was not representable.
LBM_HD LBM_INLINE void reflux_energy(int64_t& e, uint32_t& r, int64_t a_coarse, int64_t a_fine,
                                     uint32_t n_child) {
    if (e == ENERGY_NONE) return;
    const uint64_t n_parent = (uint64_t)n_child * 8u;
    int64_t v = wrap_add(e, a_coarse);
    v = wrap_sub(v, a_fine >> 3);
    const uint64_t b = (uint64_t)(a_fine & 7) * n_child;
    if ((uint64_t)r >= b) {
        r = (uint32_t)((uint64_t)r - b);
    } else {
        r = (uint32_t)((uint64_t)r + n_parent - b);
        v = wrap_sub(v, 1);
    }
    e = v;
}


// ------------------------------------------------- level coupling, one cell (spec 15)
//
// The coupling of the compressible model rebuilds the stored distribution of a cell from its
// density, velocity, temperature ratio and gradients (comp_rebuild_cell) for the three
// transfers: a ghost from the coarse stencil (comp_prolong_cell), a covered cell from its
// children (comp_restrict_cell) and the mass and momentum correction at the interface
// (comp_reflux_cell). Operation by operation as lbm_comp::level (crates/lbm-comp/src/
// level.rs). Gathering the stencil and the children is the caller's work.

// Defect source S_a = d_a Gamma_a of a cell from its gradients (spec 15.1),
// Gamma_a = rho u_a (1 - theta - u_a^2) with the u_a^2 part only with LBM_COMP_CUBIC_FD.
// Zero where the collision applies none: source off, no thermal part, or no gradients.
LBM_HD LBM_INLINE void comp_defect_source(const lbm_comp_params& prm,
                                          const lbm_comp_cell_state& s, double* out) {
    out[0] = 0.0;
    out[1] = 0.0;
    out[2] = 0.0;
    const bool cubic = has(prm, LBM_COMP_CUBIC_FD);
    const bool thermal = cubic || prm.gamma != 1.0;
    if (prm.defect == LBM_COMP_DEFECT_OFF || !thermal || !has(prm, LBM_COMP_USE_GRAD)) return;
    const double rho = 1.0 + s.drho;
    for (int a = 0; a < 3; ++a) {
        const double ua = s.u[a];
        const double gaa = s.grad[4 * a];
        double w = 1.0 - s.theta;
        double dt = s.gtheta[a];
        if (cubic) {
            w = w - ua * ua;
            dt = dt + ua * 2.0 * gaa;
        }
        out[a] = w * (ua * s.grho[a] + rho * gaa) - rho * ua * dt;
    }
}

// The stored distribution (27 deviations) of a cell (spec 15.1, docs/spec/force.md 3): second
// moments at the theta equilibrium plus N^FD of spec 5.1 with the rates of the cell's first
// collision and its collision velocity s.u, first central moments about the stored velocity
// w zero, every cumulant of order three and more zero, closed on mass drho and momentum
// rho w.
LBM_HD LBM_INLINE void comp_rebuild_about(const lbm_comp_params& prm,
                                          const lbm_comp_cell_state& s, const double* w,
                                          const double* src, double* out) {
    const double third = 1.0 / 3.0;
    const double one = 1.0;
    const double drho = s.drho;
    const double rho = one + drho;
    const double* u = s.u;
    const double theta = s.theta;
    const bool thermal = theta != 1.0;
    const double gb = bulk_factor(prm);
    const bool has_src = src[0] != 0.0 || src[1] != 0.0 || src[2] != 0.0;
    const double* G = s.grad;
    const bool use_grad = has(prm, LBM_COMP_USE_GRAD);

    // rates of the first collision; with the Spalart-Allmaras model the eddy viscosity of the
    // cell's nu~ in place of WALE, as the collision of the cell takes it (turbulence.md 9.5),
    // with the k-omega SST model the eddy viscosity the cell carries (14.8)
    const double nu_mol = kinematic_viscosity(prm, rho, theta);
    const double nu_t = sa_on(prm)    ? sa::eddy_viscosity(s.nt, nu_mol)
                        : sst_on(prm) ? s.nt
                        : (use_grad && prm.c_wale != 0.0) ? wale_ref(G, prm.c_wale) : 0.0;
    double psi = 0.0, zeta_a = 0.0;
    if (use_grad) sensor_of(G, theta, prm, psi, zeta_a);
    const double nu_eff = nu_mol + nu_t;
    double omega1, omega2, zeta;
    rates(prm, theta, nu_eff, zeta_a, omega1, omega2, zeta);
    const double rt = rho * theta;
    const double rtg = rt * gb;

    // N^FD: the finite-difference stress of the collision (spec 4.3, 5.1)
    const double ux2 = u[0] * u[0], uy2 = u[1] * u[1], uz2 = u[2] * u[2];
    const double tr = G[0] + G[4] + G[8];
    const double cs = -(rt / omega1 * third);
    const double cd = cs * 2.0;
    const double cb = -(rtg / omega2 * (2.0 / 9.0)) * tr;
    const double fxy = cs * (G[1] + G[3]);
    const double fxz = cs * (G[2] + G[6]);
    const double fyz = cs * (G[5] + G[7]);
    double fxx = cd * (G[0] - tr * third) + cb;
    double fyy = cd * (G[4] - tr * third) + cb;
    double fzz = cd * (G[8] - tr * third) + cb;
    if (has(prm, LBM_COMP_GALILEAN) && has(prm, LBM_COMP_FD_DEFECT) &&
        !has(prm, LBM_COMP_CUBIC_FD)) {
        const double* gr = s.grho;
        fxx = fxx + (rho * ux2 * G[0]) * 3.0 * 0.5;
        fyy = fyy + (rho * uy2 * G[4]) * 3.0 * 0.5;
        fzz = fzz + (rho * uz2 * G[8]) * 3.0 * 0.5;
        const double rx = ux2 * u[0] * gr[0];
        const double ry = uy2 * u[1] * gr[1];
        const double rz = uz2 * u[2] * gr[2];
        const double rmean = (rx + ry + rz) * third;
        fxx = fxx + (rx - rmean) / omega1 + rmean / omega2;
        fyy = fyy + (ry - rmean) / omega1 + rmean / omega2;
        fzz = fzz + (rz - rmean) / omega1 + rmean / omega2;
    }
    if (has_src) {
        fxx = fxx - src[0] * 0.5;
        fyy = fyy - src[1] * 0.5;
        fzz = fzz - src[2] * 0.5;
    }

    // second moments as stored deviations (spec 3.2, 4.5)
    const double e_theta = thermal ? rho * (theta - one) * third : 0.0;
    double A = fxx + drho * third;
    double B = fyy + drho * third;
    double Cc = fzz + drho * third;
    if (thermal) {
        A = A + e_theta;
        B = B + e_theta;
        Cc = Cc + e_theta;
    }
    // first central moments zero: -0.0 as the former -(rho a / 2) gave without a force
    const double k0 = 0.0;
    closure(drho, rho, -k0, -k0, -k0, A, B, Cc, fxy, fxz, fyz, w, out);
    close_state(drho, rho * w[0], rho * w[1], rho * w[2], out);
}

// The same about w = unkick(s.u) at the cell's centre s.x (force.md 2.4): the form for a
// state that holds only the collision velocity. Without a force w = u.
LBM_HD LBM_INLINE void comp_rebuild_cell(const lbm_comp_params& prm, const lbm_comp_cell_state& s,
                                         const double* src, double* out) {
    double w[3];
    stored_velocity(prm, s.u, s.x, w);
    comp_rebuild_about(prm, s, w, src, out);
}

// h of a cell (docs/spec/force.md 2.3): the kinetic energy the stored distribution still owes,
// KE(rho, pend(w)) - KE(rho, w), in the units of E. E + h is the energy of the cell that does
// not depend on the level. Zero without a previous force (pend(w) = w). The coupling reads F
// as fp64 on both paths, so h is computed in fp64; Sum(E + h) is kept exactly since h is one
// integer per cell. False when h is not representable.
LBM_HD LBM_INLINE bool comp_level_debt(const lbm_comp_params& prm, double rho, const double* w,
                                       const double* x, int64_t& h) {
    h = 0;
    if (!owes(prm)) return true;
    double cp[3], cn[3], v[3];
    force_fields(prm, x, cp, cn);
    force::pend(prm.force, cp, w, v);
    return energy_to_fix(kinetic_energy(rho, v) - kinetic_energy(rho, w), h);
}

// The same from a stored distribution f[27] of the cell at x.
LBM_HD LBM_INLINE bool comp_level_debt_of(const lbm_comp_params& prm, const double* f,
                                          const double* x, int64_t& h) {
    h = 0;
    if (!owes(prm)) return true;
    double drho, j[3], w[3];
    mass_and_momentum(f, drho, j);
    const double rho = 1.0 + drho;
    raw_velocity(j, rho, w);
    return comp_level_debt(prm, rho, w, x, h);
}

// The temperature ratio the macroscopic pass gives a cell of density rho, stored velocity w
// (j / rho, the one E pairs with: docs/spec/force.md 2.3), total energy e and entropy
// variable a (spec 6.4): from E where it is kept, valid and E - rho |w|^2 / 2 > 0, else from A.
LBM_HD LBM_INLINE double comp_theta_of(const lbm_comp_params& prm, double rho, const double* w,
                                       int64_t e, double a) {
    if (dual(prm) && e != ENERGY_NONE) {
        const double rho_e = energy_to_f64(e) - kinetic_energy(rho, w);
        if (rho_e > 0.0) return theta_from_internal(rho, rho_e, prm.gamma);
    }
    const double rpow = rho_pow(rho, prm);
    return prm.gamma == 1.0 ? a : a * rpow;
}

// Value and the derivatives along x, y, z (coarse cell units) of the tricubic interpolant of
// one quantity val[x + 4 y + 16 z], contracted x, then y, then z as prolong_cell does.
LBM_HD LBM_INLINE void comp_interpolate(const double* val, const ProlongWeights* w, double& v,
                                        double* d) {
    double a[4][4], b[4][4];
    for (int z = 0; z < 4; ++z) {
        for (int y = 0; y < 4; ++y) {
            const double* row = val + 4 * y + 16 * z;
            double sa = w[0].value[0] * row[0];
            double sb = w[0].slope[0] * row[0];
            for (int x = 1; x < 4; ++x) {
                sa = sa + w[0].value[x] * row[x];
                sb = sb + w[0].slope[x] * row[x];
            }
            a[z][y] = sa;
            b[z][y] = sb;
        }
    }
    double aa[4], ab[4], ba[4];
    for (int z = 0; z < 4; ++z) {
        double s_aa = w[1].value[0] * a[z][0];
        double s_ab = w[1].slope[0] * a[z][0];
        double s_ba = w[1].value[0] * b[z][0];
        for (int y = 1; y < 4; ++y) {
            s_aa = s_aa + w[1].value[y] * a[z][y];
            s_ab = s_ab + w[1].slope[y] * a[z][y];
            s_ba = s_ba + w[1].value[y] * b[z][y];
        }
        aa[z] = s_aa;
        ab[z] = s_ab;
        ba[z] = s_ba;
    }
    double sv = w[2].value[0] * aa[0];
    double sx = w[2].value[0] * ba[0];
    double sy = w[2].value[0] * ab[0];
    double sz = w[2].slope[0] * aa[0];
    for (int z = 1; z < 4; ++z) {
        sv = sv + w[2].value[z] * aa[z];
        sx = sx + w[2].value[z] * ba[z];
        sy = sy + w[2].value[z] * ab[z];
        sz = sz + w[2].slope[z] * aa[z];
    }
    v = sv;
    d[0] = sx;
    d[1] = sy;
    d[2] = sz;
}

// v held between the least and the greatest of the eight stencil values about the fine centre
// (indices 1 and 2 of every axis): the interpolant of a positive quantity stays positive.
LBM_HD LBM_INLINE double comp_inner_bound(const double* val, double v) {
    double lo = val[1 + 4 + 16];
    double hi = lo;
    for (int z = 1; z < 3; ++z) {
        for (int y = 1; y < 3; ++y) {
            for (int x = 1; x < 3; ++x) {
                const double c = val[x + 4 * y + 16 * z];
                if (c < lo) lo = c;
                if (c > hi) hi = c;
            }
        }
    }
    return v < lo ? lo : v > hi ? hi : v;
}

// The state of a ghost cell (spec 15.3) in the fine level's units: drho, u and A of the
// tricubic interpolant and their derivatives, theta = A rho^(gamma - 1) and
// d theta = rho^(gamma - 1) dA + (gamma - 1)(theta / rho) d rho. When the stencil is not
// whole, or A <= 0 or rho <= 0 at the fine centre, the holder cell's values with zero
// gradients; returns false then. The velocity moves as V (docs/spec/force.md 3, 5.3): the
// coarse u read as V = pend_c(unkick_c(u)) with the coarse level's force at the fine centre
// (at the holder's centre for its values), written as w = unpend_f(V), u = kick_f(w) at the
// fine centre. fine and coarse carry the forces of the two levels at that time (force.md 4).
// model[3] takes the stored k, omega and S F2 of the cell with the k-omega SST model (zeros
// otherwise).
LBM_HD LBM_INLINE bool comp_prolong_state(const lbm_comp_params& fine,
                                          const lbm_comp_params& coarse,
                                          const lbm_comp_prolong_in& in, lbm_comp_cell_state& s,
                                          double& a_out, double* w_out, double* model) {
    ProlongWeights w[3];
    for (int a = 0; a < 3; ++a) w[a] = prolong_weights(in.high[a] != 0);
    // after the five the stored values of the model: nu~ with the Spalart-Allmaras model, or
    // k, omega and the eddy viscosity with the k-omega SST model
    const int nq = sa_on(fine) ? 6 : sst_on(fine) ? 8 : 5;
    double q[8], d[8][3];
    bool from_stencil = false;
    if (in.full) {
        for (int k = 0; k < nq; ++k) comp_interpolate(in.stencil[k], w, q[k], d[k]);
        from_stencil = q[4] > 0.0 && 1.0 + q[0] > 0.0;
    }
    if (!from_stencil) {
        for (int k = 0; k < nq; ++k) {
            q[k] = in.holder[k];
            d[k][0] = 0.0;
            d[k][1] = 0.0;
            d[k][2] = 0.0;
        }
    }
    // fine lattice units: a fine cell is half a coarse cell
    s.drho = q[0];
    s.u[0] = q[1];
    s.u[1] = q[2];
    s.u[2] = q[3];
    // nu~ (turbulence.md 9.5): the interpolant, or the holder's value, not below zero, in the
    // lattice units of the fine level
    s.nt = sa_on(fine) ? fine.sa_scale * sa::floor0(q[5]) : 0.0;
    // ==================== k-omega SST: begin (turbulence.md 14.8)
    // k, omega and the eddy viscosity of the interpolant are held between the values of the
    // eight coarse cells about the fine centre, so that omega stays above zero; the holder's
    // values are taken as they are. S F2 of the cell is the one that gives it that eddy
    // viscosity, and s.nt the eddy viscosity of the three in the lattice units of the fine
    // level.
    model[0] = 0.0;
    model[1] = 0.0;
    model[2] = 0.0;
    if (sst_on(fine)) {
        if (from_stencil) {
            for (int k = 5; k < 8; ++k) q[k] = comp_inner_bound(in.stencil[k], q[k]);
        }
        model[0] = q[5];
        model[1] = q[6];
        model[2] = sst::limit_of(q[5], q[7]);
        s.nt = fine.sa_scale * sst::eddy_viscosity(model[0], model[1], model[2]);
    }
    // ==================== k-omega SST: end
    // in.x is read only with LBM_FORCE_FIELD (callers without a field leave it unset)
    const bool field = ((fine.force.kind | coarse.force.kind) & LBM_FORCE_FIELD) != 0;
    for (int a = 0; a < 3; ++a) s.x[a] = field ? in.x[a] : 0.0;
    // ==================== level coupling keeps V: begin (force.md 3, 5.3)
    // No force: no operation, w = u.
    for (int a = 0; a < 3; ++a) w_out[a] = s.u[a];
    if (forced(fine) || forced(coarse)) {
        // the coarse cell the values come from: the fine centre itself for the interpolant
        // (the maps are affine in x and u, so they commute with the interpolation), the
        // holder's centre for its values
        double xc[3] = {s.x[0], s.x[1], s.x[2]};
        if (!from_stencil && (coarse.force.kind & LBM_FORCE_FIELD) != 0) {
            const double hc = coarse.force.cell;
            for (int a = 0; a < 3; ++a) xc[a] = (floor(s.x[a] / hc) + 0.5) * hc;
        }
        double cp[3], cn[3], wc[3], v[3];
        stored_velocity(coarse, s.u, xc, wc);
        force_fields(coarse, xc, cp, cn);
        force::pend(coarse.force, cp, wc, v);
        force_fields(fine, s.x, cp, cn);
        force::unpend(fine.force, cp, v, w_out);
        force::kick(fine.force, cp, cn, w_out, s.u);
    }
    // ==================== level coupling keeps V: end
    double grad_a[3];
    for (int a = 0; a < 3; ++a) {
        s.grho[a] = 0.5 * d[0][a];
        for (int b = 0; b < 3; ++b) s.grad[3 * a + b] = 0.5 * d[1 + b][a];
        grad_a[a] = 0.5 * d[4][a];
    }
    const double gamma = fine.gamma;
    const double a_cell = q[4];
    const double rho = 1.0 + s.drho;
    const double rpow = rho_pow(rho, fine);
    s.theta = gamma == 1.0 ? a_cell : a_cell * rpow;
    for (int a = 0; a < 3; ++a) {
        s.gtheta[a] = rpow * grad_a[a] + (gamma - 1.0) * (s.theta / rho) * s.grho[a];
    }
    a_out = a_cell;
    return from_stencil;
}

// The same without the values of the k-omega SST model.
LBM_HD LBM_INLINE bool comp_prolong_state(const lbm_comp_params& fine,
                                          const lbm_comp_params& coarse,
                                          const lbm_comp_prolong_in& in, lbm_comp_cell_state& s,
                                          double& a_out, double* w_out) {
    double model[3];
    return comp_prolong_state(fine, coarse, in, s, a_out, w_out, model);
}

// The same without the stored velocity (the pool's regrid rebuilds from s.u).
LBM_HD LBM_INLINE bool comp_prolong_state(const lbm_comp_params& fine,
                                          const lbm_comp_params& coarse,
                                          const lbm_comp_prolong_in& in, lbm_comp_cell_state& s,
                                          double& a_out) {
    double w[3];
    return comp_prolong_state(fine, coarse, in, s, a_out, w);
}

// Coarse to fine (spec 15.3): comp_prolong_state, the defect source and the stored
// distribution with the fine level's parameters, about the stored velocity w.
LBM_HD LBM_INLINE void comp_prolong_cell(const lbm_comp_params& fine,
                                         const lbm_comp_params& coarse,
                                         const lbm_comp_prolong_in& in,
                                         lbm_comp_prolong_out& out) {
    lbm_comp_cell_state s;
    double a = 0.0, w[3], model[3];
    const bool used = comp_prolong_state(fine, coarse, in, s, a, w, model);
    double src[3];
    comp_defect_source(fine, s, src);
    comp_rebuild_about(fine, s, w, src, out.f);
    out.a = a;
    out.from_stencil = used ? 1 : 0;
    out.reserved = 0;
    // (model is zero without the k-omega SST model)
    out.nt = sa_on(fine) ? s.nt / fine.sa_scale : model[0];
    out.sst[0] = model[1];
    out.sst[1] = model[2];
}

// Fine to coarse (spec 15.4): density averaged, velocity mass-weighted, E and r summed
// exactly, A mass-weighted, theta by the macroscopic pass's rule; gradients of density,
// velocity and the children's theta from the two halves of the block when all eight children
// are fluid (zero otherwise); then the stored distribution with the coarse parameters.
// Returns false, writing nothing, when no child is fluid. With a body force (docs/spec/
// force.md 3, 5.3) each child gives V = pend_f(w) at its centre, the mass-weighted mean V is
// written as w = unpend_c(V), u = kick_c(w) at the coarse centre in.x, and E moves as E + h:
// the coarse E is the exact sum of the children's E + h less the coarse cell's h (2.3).
// `debt`, when given, takes that h (0 without a previous force) for a caller that stores the
// distribution in another form and moves E to the h of what it stored (the pool's regrid).
LBM_HD LBM_INLINE bool comp_restrict_cell(const lbm_comp_params& fine,
                                          const lbm_comp_params& coarse,
                                          const lbm_comp_restrict_in& in,
                                          lbm_comp_restrict_out& out,
                                          int64_t* debt = nullptr) {
    if (debt) *debt = 0;
    const bool force_on = forced(fine) || forced(coarse);
    const bool field = ((fine.force.kind | coarse.force.kind) & LBM_FORCE_FIELD) != 0;
    double drho_f[OCTANTS], u_f[OCTANTS][3], v_f[OCTANTS][3], theta_f[OCTANTS];
    int64_t e_f[OCTANTS];
    bool fluid[OCTANTS];
    bool debt_ok = true;
    uint32_t n_fluid = 0u;
    for (int k = 0; k < OCTANTS; ++k) {
        fluid[k] = in.fluid[k] != 0;
        drho_f[k] = 0.0;
        e_f[k] = in.e[k];
        for (int a = 0; a < 3; ++a) {
            u_f[k][a] = 0.0;
            v_f[k][a] = 0.0;
        }
        theta_f[k] = 0.0;
        if (!fluid[k]) continue;
        ++n_fluid;
        double drho, j[3], w[3], u[3];
        mass_and_momentum(in.f[k], drho, j);
        const double rho = 1.0 + drho;
        // the child's centre: a quarter of a coarse cell off the coarse centre
        double xk[3] = {0.0, 0.0, 0.0};
        if (field) {
            const double qc = fine.force.cell * 0.5;
            for (int a = 0; a < 3; ++a) xk[a] = in.x[a] + (((k >> a) & 1) ? qc : -qc);
        }
        raw_velocity(j, rho, w);
        kick_velocity(fine, xk, w, u);
        drho_f[k] = drho;
        for (int a = 0; a < 3; ++a) {
            u_f[k][a] = u[a];
            v_f[k][a] = u[a];
        }
        theta_f[k] = comp_theta_of(fine, rho, w, in.e[k], in.a[k]);
        if (force_on) {
            double cp[3], cn[3];
            force_fields(fine, xk, cp, cn);
            force::pend(fine.force, cp, w, v_f[k]);
            int64_t h = 0;
            if (!comp_level_debt(fine, rho, w, xk, h)) debt_ok = false;
            if (e_f[k] != ENERGY_NONE) e_f[k] = wrap_add(e_f[k], h);
        }
    }
    if (n_fluid == 0u) return false;
    double sum_drho = 0.0, sum_rho = 0.0, mom[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < OCTANTS; ++k) {
        if (!fluid[k]) continue;
        const double rho = 1.0 + drho_f[k];
        sum_drho = sum_drho + drho_f[k];
        sum_rho = sum_rho + rho;
        for (int a = 0; a < 3; ++a) mom[a] = mom[a] + rho * v_f[k][a];
    }
    const double inv_n = 1.0 / (double)n_fluid;
    const double inv_sum_rho = 1.0 / sum_rho;
    lbm_comp_cell_state s;
    s.drho = sum_drho * inv_n;
    for (int a = 0; a < 3; ++a) {
        s.u[a] = mom[a] * inv_sum_rho;
        s.x[a] = field ? in.x[a] : 0.0; // in.x is read only with LBM_FORCE_FIELD
    }
    // ==================== level coupling keeps V: begin (force.md 3, 5.3)
    // No force: the mean of the children's u is the coarse u and w (no operation).
    double w_c[3] = {s.u[0], s.u[1], s.u[2]};
    if (force_on) {
        double cp[3], cn[3];
        const double vbar[3] = {s.u[0], s.u[1], s.u[2]};
        force_fields(coarse, s.x, cp, cn);
        force::unpend(coarse.force, cp, vbar, w_c);
        force::kick(coarse.force, cp, cn, w_c, s.u);
    }
    // ==================== level coupling keeps V: end
    for (int k = 0; k < 9; ++k) s.grad[k] = 0.0;
    for (int a = 0; a < 3; ++a) {
        s.grho[a] = 0.0;
        s.gtheta[a] = 0.0;
    }
    int64_t e = ENERGY_NONE;
    uint32_t r = 0u;
    restrict_energy(e_f, in.r, n_fluid == 8u, in.n_child, e, r);
    if (force_on && e != ENERGY_NONE) {
        int64_t h = 0;
        if (debt_ok && comp_level_debt(coarse, 1.0 + s.drho, w_c, s.x, h)) {
            e = wrap_sub(e, h);
            if (debt) *debt = h;
        } else {
            e = ENERGY_NONE;
            r = 0u;
        }
    }
    const double a = restrict_entropy(drho_f, in.a, fluid);
    // nu~ (turbulence.md 9.5): the mass-weighted mean of the fluid children, as A
    const double nt = model_on(coarse) ? restrict_entropy(drho_f, in.nt, fluid) : 0.0;
    // omega and S F2 of the k-omega SST model the same way (14.8); the covered cell carries the
    // eddy viscosity of the three means
    double two[2] = {0.0, 0.0};
    if (sst_on(coarse)) {
        two[0] = restrict_entropy(drho_f, in.sst[0], fluid);
        two[1] = restrict_entropy(drho_f, in.sst[1], fluid);
    }
    s.nt = sa_on(coarse)    ? coarse.sa_scale * nt
           : sst_on(coarse) ? coarse.sa_scale * sst::eddy_viscosity(nt, two[0], two[1])
                            : 0.0;
    s.theta = comp_theta_of(coarse, 1.0 + s.drho, w_c, e, a);
    // gradients in coarse cell units: (sum over the upper four - sum over the lower four) / 2
    if (n_fluid == 8u) {
        for (int ax = 0; ax < 3; ++ax) {
            double lo_r = 0.0, hi_r = 0.0;
            double lo_u[3] = {0.0, 0.0, 0.0}, hi_u[3] = {0.0, 0.0, 0.0};
            double lo_t = 0.0, hi_t = 0.0;
            for (int k = 0; k < OCTANTS; ++k) {
                if ((k >> ax) & 1) {
                    hi_r = hi_r + drho_f[k];
                    for (int b = 0; b < 3; ++b) hi_u[b] = hi_u[b] + u_f[k][b];
                    hi_t = hi_t + theta_f[k];
                } else {
                    lo_r = lo_r + drho_f[k];
                    for (int b = 0; b < 3; ++b) lo_u[b] = lo_u[b] + u_f[k][b];
                    lo_t = lo_t + theta_f[k];
                }
            }
            s.grho[ax] = 0.5 * (hi_r - lo_r);
            for (int b = 0; b < 3; ++b) s.grad[3 * ax + b] = 0.5 * (hi_u[b] - lo_u[b]);
            s.gtheta[ax] = 0.5 * (hi_t - lo_t);
        }
    }
    double src[3];
    comp_defect_source(coarse, s, src);
    comp_rebuild_about(coarse, s, w_c, src, out.f);
    out.e = e;
    out.r = r;
    out.a = a;
    out.theta = s.theta;
    out.ok = 1;
    out.nt = nt;
    out.sst[0] = two[0];
    out.sst[1] = two[1];
    return true;
}

// Mass and momentum correction of a coarse cell at the interface (spec 15.5): f gains dm of
// mass and dj of momentum as the difference of two theta equilibria,
// g(rho + dm, v + dv, theta) - g(rho, v, theta) with v = j / rho and
// dv = (dj - v dm) / (rho + dm), written as dm g' + rho (dphi_x phi'_y phi'_z +
// phi_x dphi_y phi'_z + phi_x phi_y dphi_z) so that every term is of the correction's size.
// The non-equilibrium part, and with it the stress the next macroscopic pass reads, stays.
LBM_HD LBM_INLINE void comp_reflux_cell(double theta, double dm, const double* dj, double* f) {
    double drho, j[3];
    mass_and_momentum(f, drho, j);
    const double rho = 1.0 + drho;
    const double rho1 = rho + dm;
    const double t = theta / 3.0;
    double phi[3][3], phi1[3][3], dphi[3][3];
    for (int a = 0; a < 3; ++a) {
        const double v = j[a] / rho;
        const double dv = (dj[a] - v * dm) / rho1;
        const double v1 = v + dv;
        const double s = v1 + v;
        phi[a][0] = (v * v - v + t) * 0.5;
        phi[a][1] = 1.0 - v * v - t;
        phi[a][2] = (v * v + v + t) * 0.5;
        phi1[a][0] = (v1 * v1 - v1 + t) * 0.5;
        phi1[a][1] = 1.0 - v1 * v1 - t;
        phi1[a][2] = (v1 * v1 + v1 + t) * 0.5;
        dphi[a][0] = (dv * s - dv) * 0.5;
        dphi[a][1] = -(dv * s);
        dphi[a][2] = (dv * s + dv) * 0.5;
    }
    for (int q = 0; q < Q; ++q) {
        const int ix = q % 3, iy = (q / 3) % 3, iz = q / 9;
        const double g1 = phi1[0][ix] * phi1[1][iy] * phi1[2][iz];
        const double d = dphi[0][ix] * phi1[1][iy] * phi1[2][iz] +
                         phi[0][ix] * dphi[1][iy] * phi1[2][iz] +
                         phi[0][ix] * phi[1][iy] * dphi[2][iz];
        f[q] = f[q] + (dm * g1 + rho * d);
    }
}

} // namespace comp
} // namespace lbm
