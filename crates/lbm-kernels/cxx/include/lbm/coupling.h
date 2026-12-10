// Coupling of refinement levels (docs/spec/coupling.md): the coarse level fills the ghost
// patches of the fine level, the fine level fills the covered patches of the coarse level.
// Both rebuild the stored distribution of a cell from density, velocity and their gradients
// with docs/spec/reconstruct.md, in the lattice units of the level that is written. Only
// + - * / and sqrt in a fixed order, so the CPU and GPU builds round identically.
#pragma once

#include "collision.h"
#include "storage.h"

namespace lbm {

// ------------------------------------------------------------------------ reconstruction

// The stored stress N (xx, yy, zz, xy, xz, yz) of reconstruct.md section 3 for the density
// rho, the velocity u, G[3 a + b] = d u_b / d x_a, grho[a] = d rho / d x_a and the rates w1,
// w2. The 3 x 3 system of section 3.3 is solved by Cramer's rule.
LBM_HD LBM_INLINE void stored_stress(double rho, const double* u, const double* G,
                                     const double* grho, double w1, double w2, double* N) {
    const double u2[3] = {u[0] * u[0], u[1] * u[1], u[2] * u[2]};
    double m[3][3];
    double rhs[3];
    const double cross = -0.75 * (w1 - w2);
    const double diag = 4.5 * (1.0 - 0.5 * w1);
    const double inv_rho = 1.0 / rho;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) m[a][b] = cross * u2[b];
        m[a][a] = m[a][a] + (1.0 - diag * u2[a]);
        rhs[a] = G[4 * a] * (1.0 - 4.5 * u2[a]) - (1.5 * inv_rho) * (u2[a] * u[a]) * grho[a];
    }
    const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                       m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                       m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const double inv_det = 1.0 / det;
    double d[3];
    for (int k = 0; k < 3; ++k) {
        double c[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int s = 0; s < 3; ++s) c[r][s] = s == k ? rhs[r] : m[r][s];
        }
        const double dk = c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1]) -
                          c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0]) +
                          c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0]);
        d[k] = dk * inv_det;
    }
    const double dm = (d[0] + d[1] + d[2]) * (1.0 / 3.0);
    const double c1 = -(2.0 * rho) / (3.0 * w1);
    const double c2 = -(2.0 * rho) / (3.0 * w2);
    N[0] = c1 * (d[0] - dm) + c2 * dm;
    N[1] = c1 * (d[1] - dm) + c2 * dm;
    N[2] = c1 * (d[2] - dm) + c2 * dm;
    const double cs = -rho / (3.0 * w1);
    N[3] = cs * (G[1] + G[3]);
    N[4] = cs * (G[2] + G[6]);
    N[5] = cs * (G[5] + G[7]);
}

// Puts back the mass drho and the momentum j that rounding moved, as the correction of
// collision.md section 6.1 does with the change of a collision: the residual of the mass
// goes to the rest direction, the residual of each momentum component with opposite signs
// to the two axis directions. Sums run over the directions in ascending order.
LBM_HD LBM_INLINE void close_state(double drho, double jx, double jy, double jz, double* out) {
    double r0 = out[0];
    for (int q = 1; q < Q; ++q) r0 = r0 + out[q];
    r0 = r0 - drho;
    double rx = -out[0];
    rx = rx + out[2];
    for (int q = 3; q < Q; q += 3) {
        rx = rx - out[q];
        rx = rx + out[q + 2];
    }
    rx = rx - jx;
    double ry = -out[0];
    ry = ((((ry - out[1]) - out[2]) + out[6]) + out[7]) + out[8];
    for (int q = 9; q < Q; q += 9) {
        ry = (((((ry - out[q]) - out[q + 1]) - out[q + 2]) + out[q + 6]) + out[q + 7]) + out[q + 8];
    }
    ry = ry - jy;
    double rz = -out[0];
    for (int q = 1; q < 9; ++q) rz = rz - out[q];
    for (int q = 18; q < Q; ++q) rz = rz + out[q];
    rz = rz - jz;
    out[14] = out[14] - 0.5 * rx;
    out[12] = out[12] + 0.5 * rx;
    out[16] = out[16] - 0.5 * ry;
    out[10] = out[10] + 0.5 * ry;
    out[22] = out[22] - 0.5 * rz;
    out[4] = out[4] + 0.5 * rz;
    out[Q_REST] = out[Q_REST] - r0;
}

// True when the step of `prm` carries a body force (docs/spec/force.md 2.4): a position or
// velocity part, or a uniform part of this step or of the previous one. Without one the
// coupling takes the paths of a run without a force, operation for operation.
LBM_HD LBM_INLINE bool coupling_forced(const Params& prm) {
    const lbm_force_step& s = prm.force;
    if (s.kind != 0) return true;
    for (int a = 0; a < 3; ++a) {
        if (s.now.a0[a] != 0.0 || s.prev.a0[a] != 0.0) return true;
    }
    return false;
}

// The stored distribution (27 deviations) of a cell with density deviation drho, collision
// velocity u = kick(w), stored velocity w = j / rho, velocity gradient G[3 a + b] =
// d u_b / d x_a and density gradient grho, for the parameters `prm` of the cell's level
// (reconstruct.md sections 3 to 5, docs/spec/force.md 3): the stored stress N from u, second
// moments about w at the equilibrium value plus N, the first central moments zero, every
// higher cumulant zero, mass drho and momentum rho w. The rates are those of the collision
// (collision.md 4.2) with the WALE viscosity of G when the level runs the subgrid model.
// Without a force w = u.
LBM_HD LBM_INLINE void reconstruct_about(double drho, const double* u, const double* w,
                                         const double* G, const double* grho, const Params& prm,
                                         double* out) {
    const double third = 1.0 / 3.0;
    const double rho = 1.0 + drho;
    const double inv_rho = 1.0 / rho;
    const double nu_t = subgrid_viscosity(G, prm.use_grad != 0, prm);
    const double nu_eff = prm.nu + nu_t;
    const double w1 = 1.0 / (3.0 * nu_eff + 0.5);
    const double w2 = prm.omega2 > 0.0 ? prm.omega2 : 1.0 / (4.5 * (prm.r_zeta * nu_eff) + 0.5);
    double N[6];
    stored_stress(rho, u, G, grho, w1, w2, N);
    Stress s;
    s.a = N[0] + drho * third;
    s.b = N[1] + drho * third;
    s.c = N[2] + drho * third;
    s.p = N[3];
    s.q = N[4];
    s.r = N[5];
    // higher_moments() writes -k as the first central moment: zero about w
    reconstruct(drho, inv_rho, w[0], w[1], w[2], 0.0, 0.0, 0.0, s, out);
    close_state(drho, rho * w[0], rho * w[1], rho * w[2], out);
}

// The same about w = unkick(u) at the cell centre x (force::centre, level-0 cells; read only
// with LBM_FORCE_FIELD, may be null otherwise): the form for a state that holds only the
// collision velocity. Without a force w = u.
LBM_HD LBM_INLINE void reconstruct_cell(double drho, const double* u, const double* G,
                                        const double* grho, const Params& prm, double* out,
                                        const double* x = nullptr) {
    double w[3] = {u[0], u[1], u[2]};
    if (coupling_forced(prm)) {
        double cp[3], cn[3];
        force::fields(prm.force, x, cp, cn);
        force::unkick(prm.force, cp, cn, u, w);
    }
    reconstruct_about(drho, u, w, G, grho, prm, out);
}

// ------------------------------------------------------------------ coarse to fine (ghost)

// Lagrange weights of four coarse cell centres for a fine cell centre a quarter of a coarse
// cell beside the nearest coarse centre (coupling.md section 3): WEIGHT_* for the value,
// SLOPE_* for the derivative in coarse cell units. _HI: the fine cell lies above the centre,
// the stencil is the coarse cells -1 .. +2 of it; _LO: below, cells -2 .. +1.
struct ProlongWeights {
    double value[4];
    double slope[4];
};

LBM_HD LBM_INLINE ProlongWeights prolong_weights(bool high) {
    ProlongWeights w;
    if (high) {
        w.value[0] = -7.0 / 128.0;
        w.value[1] = 105.0 / 128.0;
        w.value[2] = 35.0 / 128.0;
        w.value[3] = -5.0 / 128.0;
        w.slope[0] = -11.0 / 96.0;
        w.slope[1] = -29.0 / 32.0;
        w.slope[2] = 37.0 / 32.0;
        w.slope[3] = -13.0 / 96.0;
    } else {
        w.value[0] = -5.0 / 128.0;
        w.value[1] = 35.0 / 128.0;
        w.value[2] = 105.0 / 128.0;
        w.value[3] = -7.0 / 128.0;
        w.slope[0] = 13.0 / 96.0;
        w.slope[1] = -37.0 / 32.0;
        w.slope[2] = 29.0 / 32.0;
        w.slope[3] = 11.0 / 96.0;
    }
    return w;
}

// What the coarse-to-fine operator reads and writes.
struct ProlongView {
    const double* coarse_m;        // [Pc][4][64], M of the coarse level at time t
    const uint8_t* coarse_flags;   // [Pc][64]
    const nbr_t* coarse_nbr;       // [Pc][27]
    void* fine_f;                  // [Pf][27][64], F of the fine level at time t, written
    const uint8_t* fine_flags;     // [Pf][64]
    const nbr_t* ghost_src;        // [n]: coarse patch containing ghost i
    const uint8_t* ghost_octant;   // [n]: octant of ghost i in it (x + 2 y + 4 z)
    uint64_t ghost_first;          // fine patch index of ghost 0
    // [Pf][3]: the patch origins of the fine level in the frame of the body force
    // (docs/spec/force.md 2.4), read only with LBM_FORCE_FIELD; may be null otherwise
    const int32_t* fine_origin;
};

// Coarse-to-fine for cell c of ghost i (coupling.md section 3): density and velocity of the
// tricubic interpolant of the coarse M at the fine cell centre, their gradient from the
// derivative of the interpolant, and the stored distribution of the fine level. When a cell
// of the 4 x 4 x 4 coarse stencil is missing or not fluid, the coarse cell that holds the
// fine cell gives the value and the gradient is zero; returns false then. A fine cell that
// is not fluid is left as it is. The velocity moves as V (docs/spec/force.md 3, 5.3): the
// coarse u read as V = pend_c(unkick_c(u)) with the coarse level's force at the fine centre
// (at the holder's centre for its values), written as w = unpend_f(V), u = kick_f(w) at the
// fine centre. fine_prm and coarse_prm carry the forces of the two levels at that time
// (force.md 4).
template <class S>
LBM_HD LBM_INLINE bool prolong_cell(const ProlongView& v, const S& st, const Params& fine_prm,
                                    const Params& coarse_prm, uint64_t i, uint32_t c) {
    const size_t pf = (size_t)v.ghost_first + i;
    if (v.fine_flags[pf * PATCH_CELLS + c] != FLAG_FLUID) return true;
    const patch_t parent = v.ghost_src[i];
    const uint32_t oct = v.ghost_octant[i];
    const int fc[3] = {(int)(c & 3u), (int)((c >> 2) & 3u), (int)(c >> 4)};
    // first stencil cell along each axis, in coarse cells of the parent patch (-2 .. 2)
    int s0[3];
    ProlongWeights w[3];
    for (int a = 0; a < 3; ++a) {
        const int o = (int)((oct >> a) & 1u);
        const int kc = 2 * o + (fc[a] >> 1);
        const bool high = (fc[a] & 1) != 0;
        s0[a] = kc - 2 + (high ? 1 : 0);
        w[a] = prolong_weights(high);
    }
    // gather: v[quantity][z][y][x]
    double val[4][4][4][4];
    bool full = true;
    const nbr_t* nb = v.coarse_nbr + (size_t)parent * NBR;
    for (int z = 0; z < 4 && full; ++z) {
        const int ez = s0[2] + z;
        for (int y = 0; y < 4 && full; ++y) {
            const int ey = s0[1] + y;
            for (int x = 0; x < 4; ++x) {
                const int ex = s0[0] + x;
                const int slot = ((ex >> 2) + 1) + 3 * ((ey >> 2) + 1) + 9 * ((ez >> 2) + 1);
                const patch_t pc = nb[slot];
                const uint32_t cc = (uint32_t)((ex & 3) + 4 * (ey & 3) + 16 * (ez & 3));
                if (pc < 0 || v.coarse_flags[(size_t)pc * PATCH_CELLS + cc] != FLAG_FLUID) {
                    full = false;
                    break;
                }
                const double* m = v.coarse_m + (size_t)pc * M_PER_PATCH + cc;
                for (int k = 0; k < 4; ++k) val[k][z][y][x] = m[(size_t)k * PATCH_CELLS];
            }
        }
    }
    double q[4];      // drho, ux, uy, uz at the fine centre
    double d[4][3];   // their derivatives along x, y, z in coarse cell units
    if (full) {
        for (int k = 0; k < 4; ++k) {
            double a[4][4], b[4][4]; // x contracted with the value and the slope weights
            for (int z = 0; z < 4; ++z) {
                for (int y = 0; y < 4; ++y) {
                    double sa = w[0].value[0] * val[k][z][y][0];
                    double sb = w[0].slope[0] * val[k][z][y][0];
                    for (int x = 1; x < 4; ++x) {
                        sa = sa + w[0].value[x] * val[k][z][y][x];
                        sb = sb + w[0].slope[x] * val[k][z][y][x];
                    }
                    a[z][y] = sa;
                    b[z][y] = sb;
                }
            }
            double aa[4], ab[4], ba[4]; // then y: value-value, value-slope, slope-value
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
            q[k] = sv;
            d[k][0] = sx;
            d[k][1] = sy;
            d[k][2] = sz;
        }
    } else {
        // the coarse cell of the parent that holds the fine cell
        const uint32_t cc = (uint32_t)((2 * (int)(oct & 1u) + (fc[0] >> 1)) +
                                       4 * (2 * (int)((oct >> 1) & 1u) + (fc[1] >> 1)) +
                                       16 * (2 * (int)((oct >> 2) & 1u) + (fc[2] >> 1)));
        const double* m = v.coarse_m + (size_t)parent * M_PER_PATCH + cc;
        for (int k = 0; k < 4; ++k) {
            q[k] = m[(size_t)k * PATCH_CELLS];
            d[k][0] = 0.0;
            d[k][1] = 0.0;
            d[k][2] = 0.0;
        }
    }
    // fine lattice units: a fine cell is half a coarse cell
    double G[9], grho[3];
    for (int a = 0; a < 3; ++a) {
        grho[a] = 0.5 * d[0][a];
        for (int b = 0; b < 3; ++b) G[3 * a + b] = 0.5 * d[1 + b][a];
    }
    // ==================== level coupling keeps V: begin (force.md 3, 5.3)
    // No force: no operation, wf = u (w is the stencil weights).
    double u[3] = {q[1], q[2], q[3]};
    double wf[3] = {u[0], u[1], u[2]};
    if (coupling_forced(fine_prm) || coupling_forced(coarse_prm)) {
        // the fine centre; the coarse cell the values come from: the fine centre itself for
        // the interpolant (the maps are affine in x and u, so they commute with the
        // interpolation), the holder's centre for its values
        double x[3] = {0.0, 0.0, 0.0};
        if (force::has(fine_prm.force, LBM_FORCE_FIELD)) {
            force::centre(fine_prm.force, v.fine_origin + 3 * pf, c, x);
        }
        double xc[3] = {x[0], x[1], x[2]};
        if (!full && force::has(coarse_prm.force, LBM_FORCE_FIELD)) {
            const double hc = coarse_prm.force.cell;
            for (int a = 0; a < 3; ++a) xc[a] = (floor(x[a] / hc) + 0.5) * hc;
        }
        double cp[3], cn[3], wc[3], vv[3];
        force::fields(coarse_prm.force, xc, cp, cn);
        force::unkick(coarse_prm.force, cp, cn, u, wc);
        force::pend(coarse_prm.force, cp, wc, vv);
        force::fields(fine_prm.force, x, cp, cn);
        force::unpend(fine_prm.force, cp, vv, wf);
        force::kick(fine_prm.force, cp, cn, wf, u);
    }
    // ==================== level coupling keeps V: end
    double out[Q];
    reconstruct_about(q[0], u, wf, G, grho, fine_prm, out);
    for (int k = 0; k < Q; ++k) st.store(v.fine_f, (pf * Q + (size_t)k) * PATCH_CELLS + c, out[k]);
    return full;
}

// ---------------------------------------------------------------- fine to coarse (covered)

// What the fine-to-coarse operator reads and writes.
struct RestrictView {
    const void* fine_f;           // [Pf][27][64], F of the fine level at time t
    const uint8_t* fine_flags;    // [Pf][64]
    void* coarse_f;               // [Pc][27][64], F of the coarse level at time t, written
    const uint8_t* coarse_flags;  // [Pc][64]
    const nbr_t* children;        // [n][8]: fine patches of covered patch i in octant order,
                                  // -1 for a missing child
    uint64_t covered_first;       // coarse patch index of covered patch 0
    // [Pf][3], [Pc][3]: the patch origins of the two levels in the frame of the body force
    // (docs/spec/force.md 2.4), read only with LBM_FORCE_FIELD; may be null otherwise
    const int32_t* fine_origin;
    const int32_t* coarse_origin;
};

// Fine-to-coarse for cell c of covered patch i (coupling.md section 4): density and
// momentum averaged over the 8 fine cells it holds, the gradient from the difference of the
// two halves of the block along each axis, and the stored distribution of the coarse level.
// Fine cells that are not fluid are left out of the averages and set the gradient to zero.
// A coarse cell that is not fluid, or whose child patch is missing or holds no fluid cell,
// is left as it is. The velocity moves as V (docs/spec/force.md 3, 5.3): each child's
// V = pend_f(w) at its centre, their mass-weighted mean written as w = unpend_c(V),
// u = kick_c(w) at the coarse centre; the gradient is that of the children's u.
template <class S>
LBM_HD LBM_INLINE void restrict_cell(const RestrictView& v, const S& st, const Params& fine_prm,
                                     const Params& coarse_prm, uint64_t i, uint32_t c) {
    const size_t pc = (size_t)v.covered_first + i;
    if (v.coarse_flags[pc * PATCH_CELLS + c] != FLAG_FLUID) return;
    const int cx = (int)(c & 3u), cy = (int)((c >> 2) & 3u), cz = (int)(c >> 4);
    const int oct = (cx >> 1) + 2 * (cy >> 1) + 4 * (cz >> 1);
    const patch_t child = v.children[(size_t)i * 8 + (size_t)oct];
    if (child < 0) return;
    double drho_f[8], u_f[8][3], v_f[8][3];
    bool fluid[8];
    int n_fluid = 0;
    const bool forced = coupling_forced(fine_prm) || coupling_forced(coarse_prm);
    for (int k = 0; k < 8; ++k) {
        const int fx = 2 * (cx & 1) + (k & 1);
        const int fy = 2 * (cy & 1) + ((k >> 1) & 1);
        const int fz = 2 * (cz & 1) + (k >> 2);
        const uint32_t fcell = (uint32_t)(fx + 4 * fy + 16 * fz);
        fluid[k] = v.fine_flags[(size_t)child * PATCH_CELLS + fcell] == FLAG_FLUID;
        if (!fluid[k]) continue;
        ++n_fluid;
        double f[Q];
        const size_t base = (size_t)child * F_PER_PATCH + fcell;
        for (int q = 0; q < Q; ++q) f[q] = st.load(v.fine_f, base + (size_t)q * PATCH_CELLS);
        double xf[3];
        const double* px = force::centre_at(fine_prm.force, v.fine_origin, (uint64_t)child, fcell, xf);
        const CellMacro mac = macro_of(raw_moments(f), fine_prm, px);
        drho_f[k] = mac.drho;
        u_f[k][0] = mac.ux;
        u_f[k][1] = mac.uy;
        u_f[k][2] = mac.uz;
        // ==================== level coupling keeps V: begin (force.md 3, 5.3)
        for (int a = 0; a < 3; ++a) v_f[k][a] = u_f[k][a];
        if (forced) {
            double cp[3], cn[3];
            const double w[3] = {mac.wx, mac.wy, mac.wz};
            force::fields(fine_prm.force, px, cp, cn);
            force::pend(fine_prm.force, cp, w, v_f[k]);
        }
        // ==================== level coupling keeps V: end
    }
    if (n_fluid == 0) return;
    // averages over the fluid children, in octant order: mass and momentum rho V
    double sum_drho = 0.0, sum_rho = 0.0, mom[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 8; ++k) {
        if (!fluid[k]) continue;
        const double rho = 1.0 + drho_f[k];
        sum_drho = sum_drho + drho_f[k];
        sum_rho = sum_rho + rho;
        for (int a = 0; a < 3; ++a) mom[a] = mom[a] + rho * v_f[k][a];
    }
    const double inv_n = 1.0 / (double)n_fluid;
    const double drho = sum_drho * inv_n;
    const double inv_sum_rho = 1.0 / sum_rho;
    // ==================== level coupling keeps V: begin (force.md 3, 5.3)
    // No force: the mean of the children's u is the coarse u and w (no operation).
    double u[3] = {mom[0] * inv_sum_rho, mom[1] * inv_sum_rho, mom[2] * inv_sum_rho};
    double w[3] = {u[0], u[1], u[2]};
    if (forced) {
        double xc[3], cp[3], cn[3];
        const double* px = force::centre_at(coarse_prm.force, v.coarse_origin, (uint64_t)pc, c, xc);
        const double vbar[3] = {u[0], u[1], u[2]};
        force::fields(coarse_prm.force, px, cp, cn);
        force::unpend(coarse_prm.force, cp, vbar, w);
        force::kick(coarse_prm.force, cp, cn, w, u);
    }
    // ==================== level coupling keeps V: end
    // gradient in coarse cell units: the halves of the block are half a coarse cell apart,
    // so d/dx = 2 (mean of the upper four - mean of the lower four) = (sum - sum) / 2
    double G[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double grho[3] = {0.0, 0.0, 0.0};
    if (n_fluid == 8) {
        for (int a = 0; a < 3; ++a) {
            double lo_r = 0.0, hi_r = 0.0, lo_u[3] = {0.0, 0.0, 0.0}, hi_u[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < 8; ++k) {
                if ((k >> a) & 1) {
                    hi_r = hi_r + drho_f[k];
                    for (int b = 0; b < 3; ++b) hi_u[b] = hi_u[b] + u_f[k][b];
                } else {
                    lo_r = lo_r + drho_f[k];
                    for (int b = 0; b < 3; ++b) lo_u[b] = lo_u[b] + u_f[k][b];
                }
            }
            grho[a] = 0.5 * (hi_r - lo_r);
            for (int b = 0; b < 3; ++b) G[3 * a + b] = 0.5 * (hi_u[b] - lo_u[b]);
        }
    }
    double out[Q];
    reconstruct_about(drho, u, w, G, grho, coarse_prm, out);
    for (int k = 0; k < Q; ++k) st.store(v.coarse_f, (pc * Q + (size_t)k) * PATCH_CELLS + c, out[k]);
}

} // namespace lbm
