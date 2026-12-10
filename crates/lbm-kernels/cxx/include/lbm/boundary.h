// The boundary passes of a level, one item at a time (docs/spec/boundary.md; the C ABI and
// the order of the passes are in lbm_boundary.h). The CPU loops and the GPU threads call
// these functions, so a pass gives the same bits on either device whatever the order in
// which its items run: every item writes only its own slots and its own output entries.
//
// All arithmetic is fp64 without contraction. The expressions follow the order of the Rust
// implementation they replace (crates/lbm-sim/src/open.rs before the passes moved here).
#pragma once

#include "lattice.h"
#include "storage.h"
#include "lbm_boundary.h"

namespace lbm {
namespace bc {

// The buffers the passes use: those of one device, in its patch numbering.
struct Buffers {
    void* f_src;
    void* f_dst;
    double* m;
    const uint8_t* flags;
    const nbr_t* nbr;     // read as nbr_t, widened to patch_t for the arithmetic
    const double* wall_u;
};

// F and M elements of a cell id (patch * 64 + cell).
LBM_HD LBM_INLINE size_t f_at(cell_t cell, int q) {
    return ((size_t)(cell >> 6) * Q + (size_t)q) * PATCH_CELLS + (size_t)(cell & 63u);
}
LBM_HD LBM_INLINE size_t m_at(cell_t cell, int k) {
    return ((size_t)(cell >> 6) * MACRO + (size_t)k) * PATCH_CELLS + (size_t)(cell & 63u);
}

LBM_HD LBM_INLINE int dir_c(int q, int a) {
    return a == 0 ? dir_cx(q) : a == 1 ? dir_cy(q) : dir_cz(q);
}

// A double-length sum d[0] + d[1]: adds x keeping the rounding error of the addition.
LBM_HD LBM_INLINE void dd_add(double* d, double x) {
    const double hi = d[0];
    const double s = hi + x;
    const double bb = s - hi;
    const double err = (hi - (s - bb)) + (x - bb);
    const double lo = d[1] + err;
    const double h = s + lo;
    d[1] = lo - (h - s);
    d[0] = h;
}

// The counters of a group (LBM_BC_TALLY doubles) are 32 chains of additions. Chain k < 24
// is part k % 4 (mass, momentum x, y, z) of the counter of face k / 4, 24..27 the same of
// the solids, all double-length sums; 28..31 are the plain sums of the changes the absorbing
// layer made (mass, momentum x, y, z). Chain k starts at double chain_slot(k).
enum { TALLY_CHAINS = 32, TALLY_DD_CHAINS = 28 };

LBM_HD LBM_INLINE int chain_slot(int k) {
    return k < TALLY_DD_CHAINS ? 2 * k : 2 * TALLY_DD_CHAINS + (k - TALLY_DD_CHAINS);
}
static_assert(2 * TALLY_DD_CHAINS + (TALLY_CHAINS - TALLY_DD_CHAINS) == LBM_BC_TALLY,
              "the chains fill the counters of a group");

// c_q . u_w, as the push of the kernels forms it.
LBM_HD LBM_INLINE double wall_dot(int q, const double* uw) {
    double cu = 0.0;
    for (int a = 0; a < 3; ++a) {
        const int c = dir_c(q, a);
        if (c == 1) cu += uw[a];
        if (c == -1) cu -= uw[a];
    }
    return cu;
}

// phi(u) of spec section 3 for the velocities -1, 0, +1.
LBM_HD LBM_INLINE void phi(double u, double* p) {
    const double third = 1.0 / 3.0;
    const double two_thirds = 2.0 / 3.0;
    p[0] = (u * u - u + third) * 0.5;
    p[1] = two_thirds - u * u;
    p[2] = (u * u + u + third) * 0.5;
}

// phi of the three velocity components.
struct Phi {
    double v[3][3];
};

// phi_x phi_y phi_z of direction q: the equilibrium of unit density.
LBM_HD LBM_INLINE double phi_unit(const Phi& ph, int q) {
    return ph.v[0][dir_cx(q) + 1] * ph.v[1][dir_cy(q) + 1] * ph.v[2][dir_cz(q) + 1];
}

// g_q(u): the reference distribution per unit density (spec section 3), the equilibrium.
// With the half-step body force (docs/spec/force.md 2.2) the collision leaves no first
// central moment, so a uniformly accelerating flow holds it too: the force term of the former
// g_q(u, a) is gone.
struct RefDist {
    double ph[3][3];

    LBM_HD LBM_INLINE explicit RefDist(const double* u) {
        for (int k = 0; k < 3; ++k) phi(u[k], ph[k]);
    }

    LBM_HD LBM_INLINE double unit(int q) const {
        const int i = dir_cx(q) + 1, j = dir_cy(q) + 1, k = dir_cz(q) + 1;
        return ph[0][i] * ph[1][j] * ph[2][k];
    }
};

// ------------------------------------------------------------------------ macro pass

// M of a boundary cell of a face (spec section 5). A face value enters the central
// difference of the fluid cell next to the face as the cell value that gives the same
// derivative: v_b = (8/3) v_w - 2 v_c + (1/3) v_m.
LBM_HD LBM_INLINE void macro_item(double* m, const lbm_bc_step& st, const lbm_bc_macro_item& it) {
    const int k = (int)it.face;
    const int axis = k / 2;
    const lbm_bc_face& v = st.face[k];
    const double third = 1.0 / 3.0;
    const double eight_thirds = 8.0 / 3.0;
    const double drho_c = m[m_at(it.c, 0)];
    double u_c[3], u_b[3];
    for (int a = 0; a < 3; ++a) u_c[a] = m[m_at(it.c, 1 + a)];
    double drho_b = 0.0;
    switch (v.rule) {
    case LBM_BC_SYMMETRY:
        drho_b = drho_c;
        for (int a = 0; a < 3; ++a) u_b[a] = u_c[a];
        u_b[axis] = -u_b[axis];
        break;
    case LBM_BC_VELOCITY_INLET:
        drho_b = drho_c + v.drho_step;
        for (int a = 0; a < 3; ++a) {
            u_b[a] = eight_thirds * v.velocity[a] - 2.0 * u_c[a] + third * m[m_at(it.m, 1 + a)];
        }
        break;
    case LBM_BC_PRESSURE_OUTLET:
        drho_b = eight_thirds * v.drho - 2.0 * drho_c + third * m[m_at(it.m, 0)];
        for (int a = 0; a < 3; ++a) u_b[a] = u_c[a] + v.velocity_step[a];
        break;
    case LBM_BC_OUTFLOW:
        drho_b = drho_c + v.drho_step;
        for (int a = 0; a < 3; ++a) u_b[a] = u_c[a] + v.velocity_step[a];
        break;
    case LBM_BC_FAR_FIELD:
        drho_b = v.drho;
        for (int a = 0; a < 3; ++a) u_b[a] = v.velocity[a];
        break;
    default:
        for (int a = 0; a < 3; ++a) u_b[a] = 0.0;
        break;
    }
    m[m_at(it.b, 0)] = drho_b;
    for (int a = 0; a < 3; ++a) m[m_at(it.b, 1 + a)] = u_b[a];
}

// ------------------------------------------------------------ matched layer (spec 8.1)

// The constants of spec 8.1. They were measured in lbm-bc (docs/reports/boundary.md sections
// 11 and 11.8), not derived: the diffusivity of the integrals along the normal, the
// coefficient of the fourth difference along each tangential axis, and the share of the
// integrals forgotten per step (the leak).
constexpr double PML_CS2 = 1.0 / 3.0;
constexpr double PML_SMOOTH = 0.1;
constexpr double PML_HYPER = 0.0125;
constexpr double PML_KEEP = 1.0 - 0.001;

// Element (row, axis a, component k) of an array of integrals.
LBM_HD LBM_INLINE size_t pml_at(uint64_t row, int a, int k) {
    return (size_t)row * LBM_BC_PML_VALUES + (size_t)(4 * a + k);
}

// Component k of q = (delta rho - delta rho_t, u - u_t) of row j against the target of the
// face of its matched layer on axis a.
LBM_HD LBM_INLINE double pml_deviation(const double* m, const lbm_bc_step& st,
                                       const lbm_bc_pml_cell& j, int a, int k) {
    const lbm_bc_face& v = st.face[j.face[a]];
    return k == 0 ? m[m_at(j.cell, 0)] - v.target_drho
                  : m[m_at(j.cell, k)] - v.target_velocity[k - 1];
}

// Component k of the integral of axis a of row j at mid-step: I + q / 2.
LBM_HD LBM_INLINE double pml_mid(const double* m, const lbm_bc_step& st,
                                 const lbm_bc_tables& t, uint64_t j, int a, int k) {
    return t.pml_integrals[pml_at(j, a, k)] + 0.5 * pml_deviation(m, st, t.pml[j], a, k);
}

// The derivative along axis b of component k of the mid-step integral of axis a at row r: a
// central difference, one-sided where a neighbour is missing, 0 where both are. Behind a
// symmetry plane the neighbour is the mirror image, whose component along b changes sign.
LBM_HD LBM_INLINE double pml_slope(const double* m, const lbm_bc_step& st,
                                   const lbm_bc_tables& t, uint64_t r, int a, int b, int k) {
    const double parity = k == 1 + b ? -1.0 : 1.0;
    const double own = pml_mid(m, st, t, r, a, k);
    double v[2] = {0.0, 0.0};
    bool has[2] = {false, false};
    for (int s = 0; s < 2; ++s) {
        const int64_t code = t.pml[r].nbr[2 * b + s];
        if (code >= 0 && t.pml[code].sigma[a] != 0) {
            v[s] = pml_mid(m, st, t, (uint64_t)code, a, k);
            has[s] = true;
        } else if (code == LBM_BC_PML_MIRROR) {
            v[s] = parity * own;
            has[s] = true;
        }
    }
    if (has[1] && has[0]) return 0.5 * (v[1] - v[0]);
    if (has[1]) return v[1] - own;
    if (has[0]) return own - v[0];
    return 0.0;
}

// d = (d rho, d u_x, d u_y, d u_z) of row r into pml_d[4 r ..]: the terms of every axis whose
// matched layer holds the cell, then the cross term of every pair of them.
LBM_HD LBM_INLINE void pml_d_row(const double* m, const lbm_bc_step& st, const lbm_bc_tables& t,
                                 uint64_t r) {
    const lbm_bc_pml_cell row = t.pml[r];
    double d[4] = {0.0, 0.0, 0.0, 0.0};
    for (int a = 0; a < 3; ++a) {
        if (row.sigma[a] == 0) continue;
        const double s = t.sigma[row.sigma[a]];
        const lbm_bc_face& v = st.face[row.face[a]];
        const double rho0 = 1.0 + v.target_drho;
        const double un = v.target_velocity[a];
        double q[4];
        for (int k = 0; k < 4; ++k) q[k] = pml_deviation(m, st, row, a, k);
        const double beta = un / (PML_CS2 - un * un);
        d[0] -= s * beta * (un * q[0] + rho0 * q[1 + a]);
        d[1 + a] -= s * beta * (un * q[1 + a] + PML_CS2 * q[0] / rho0);
        for (int b = 0; b < 3; ++b) {
            if (b == a) continue;
            d[1 + b] -= s * beta * un * q[1 + b];
            const double dr = pml_slope(m, st, t, r, a, b, 0);
            const double du = pml_slope(m, st, t, r, a, b, 1 + b);
            d[0] -= s * rho0 * du;
            d[1 + b] -= s * PML_CS2 / rho0 * dr;
        }
    }
    for (int a = 0; a < 3; ++a) {
        for (int b = a + 1; b < 3; ++b) {
            if (row.sigma[a] == 0 || row.sigma[b] == 0) continue;
            const double ss = t.sigma[row.sigma[a]] * t.sigma[row.sigma[b]];
            for (int k = 0; k < 4; ++k) {
                d[k] -= ss * 0.5 * (pml_mid(m, st, t, r, a, k) + pml_mid(m, st, t, r, b, k));
            }
        }
    }
    for (int k = 0; k < 4; ++k) t.pml_d[4 * (size_t)r + k] = d[k];
}

// Component k of the integral of axis a in `field` at the neighbour of row r in direction
// `dir` (2 axis + upper), for the update: a row in the matched layer of axis a, the mirror
// image (the component along that axis changes sign), or else the row's own value.
LBM_HD LBM_INLINE double pml_near(const lbm_bc_tables& t, const double* field, uint64_t r,
                                  int dir, int a, int k, double own) {
    const int64_t code = t.pml[r].nbr[dir];
    if (code >= 0 && t.pml[code].sigma[a] != 0) return field[pml_at((uint64_t)code, a, k)];
    if (code == LBM_BC_PML_MIRROR) return k == 1 + dir / 2 ? -1.0 * own : own;
    return own;
}

// The second difference along axis b of component k of the integral of axis a in `field`.
LBM_HD LBM_INLINE double pml_second(const lbm_bc_tables& t, const double* field, uint64_t r,
                                    int a, int b, int k) {
    const double own = field[pml_at(r, a, k)];
    return pml_near(t, field, r, 2 * b + 1, a, k, own) - 2.0 * own +
           pml_near(t, field, r, 2 * b, a, k, own);
}

// Pass `pass` (lbm_bc_pml_pass) of the update of the integrals on row r. Entries of the axes
// whose matched layer does not hold the row are left as they are, and written as 0 where a
// pass writes another array.
LBM_HD LBM_INLINE void pml_update_row(const double* m, const lbm_bc_step& st,
                                      const lbm_bc_tables& t, int pass, uint64_t r) {
    const lbm_bc_pml_cell row = t.pml[r];
    const size_t n = (size_t)t.n_pml * LBM_BC_PML_VALUES;
    double* integrals = t.pml_integrals;
    double* s0 = t.pml_scratch;
    double* s1 = t.pml_scratch + n;
    if (pass <= LBM_BC_PML_FLOW_Z) {
        // step 1: Lax-Wendroff along the tangential axis b with the face's U_b. Upstream
        // beyond an open face the integral is zero: nothing was integrated outside the domain.
        const int b = pass - LBM_BC_PML_FLOW_X;
        const double* in = pass == LBM_BC_PML_FLOW_X ? integrals : pass == LBM_BC_PML_FLOW_Y ? s0 : s1;
        double* out = pass == LBM_BC_PML_FLOW_Y ? s1 : s0;
        for (int a = 0; a < 3; ++a) {
            const double v = row.sigma[a] == 0 || a == b ? 0.0 : st.face[row.face[a]].target_velocity[b];
            for (int k = 0; k < 4; ++k) {
                const size_t at = pml_at(r, a, k);
                if (row.sigma[a] == 0) {
                    out[at] = 0.0;
                    continue;
                }
                const double own = in[at];
                if (v == 0.0) {
                    out[at] = own;
                    continue;
                }
                const double p = v < 0.0 && row.nbr[2 * b + 1] == LBM_BC_PML_OPEN
                                     ? 0.0
                                     : pml_near(t, in, r, 2 * b + 1, a, k, own);
                const double mm = v > 0.0 && row.nbr[2 * b] == LBM_BC_PML_OPEN
                                      ? 0.0
                                      : pml_near(t, in, r, 2 * b, a, k, own);
                out[at] = own - 0.5 * v * (p - mm) + 0.5 * v * v * (p - 2.0 * own + mm);
            }
        }
    } else if (pass == LBM_BC_PML_SMOOTH) {
        // step 2: along the normal
        for (int a = 0; a < 3; ++a) {
            for (int k = 0; k < 4; ++k) {
                const size_t at = pml_at(r, a, k);
                if (row.sigma[a] == 0) {
                    integrals[at] = 0.0;
                    continue;
                }
                const double own = s0[at];
                integrals[at] = own + PML_SMOOTH * (pml_near(t, s0, r, 2 * a + 1, a, k, own) -
                                                    2.0 * own +
                                                    pml_near(t, s0, r, 2 * a, a, k, own));
            }
        }
    } else if (pass <= LBM_BC_PML_FILTER_Z) {
        // step 3: the fourth difference along the tangential axis b, as the second
        // difference of the second difference
        const int b = (pass - LBM_BC_PML_DIFF_X) / 2;
        const bool diff = (pass - LBM_BC_PML_DIFF_X) % 2 == 0;
        for (int a = 0; a < 3; ++a) {
            if (row.sigma[a] == 0 || a == b) continue;
            for (int k = 0; k < 4; ++k) {
                const size_t at = pml_at(r, a, k);
                if (diff) {
                    s1[at] = pml_second(t, integrals, r, a, b, k);
                } else {
                    integrals[at] -= PML_HYPER * pml_second(t, s1, r, a, b, k);
                }
            }
        }
    } else {
        // step 4: forget the leak and add this step's deviation
        for (int a = 0; a < 3; ++a) {
            if (row.sigma[a] == 0) continue;
            for (int k = 0; k < 4; ++k) {
                const size_t at = pml_at(r, a, k);
                integrals[at] = PML_KEEP * integrals[at] + pml_deviation(m, st, row, a, k);
            }
        }
    }
}

// ----------------------------------------------------------------------- sponge pass

// The absorbing layer (spec section 8) on the 27 values layer cell i pushed in phase (b),
// where the push put them: delta f_q -= sum over its layers of
// sigma (f_eq,q(rho, u) - f_eq,q(rho_t, u_t)), and in a matched layer
// += f_eq,q(rho + d rho, u + d u) - f_eq,q(rho, u) with the d of its row (spec 8.1). A value
// pushed at an inactive cell was dropped and is not changed; one pushed at a solid or a
// missing patch came back to the cell, and as the bounce is linear in the value the change
// applies there. Writes the change of mass and momentum to layer_sums[4 i ..].
template <class S>
LBM_HD LBM_INLINE void sponge_cell(const Buffers& b, const S& st, const lbm_bc_step& step,
                                   const lbm_bc_tables& t, uint64_t i) {
    const lbm_bc_cell cell = t.layer[i];
    const patch_t p = (patch_t)(cell.cell >> 6);
    const int c = (int)(cell.cell & 63u);
    const double rho = 1.0 + b.m[m_at(cell.cell, 0)];
    Phi ph;
    for (int a = 0; a < 3; ++a) phi(b.m[m_at(cell.cell, 1 + a)], ph.v[a]);
    double rho_t[6];
    Phi ph_t[6];
    for (int k = 0; k < 6; ++k) {
        if (cell.sigma[k] == 0) continue;
        rho_t[k] = 1.0 + step.face[k].target_drho;
        for (int a = 0; a < 3; ++a) phi(step.face[k].target_velocity[a], ph_t[k].v[a]);
    }
    // in a matched layer: the state moved by the cell's d (spec 8.1)
    double rho_m = rho;
    Phi ph_m = ph;
    if (cell.pml >= 0) {
        const double* d = t.pml_d + 4 * (size_t)cell.pml;
        rho_m = rho + d[0];
        for (int a = 0; a < 3; ++a) phi(b.m[m_at(cell.cell, 1 + a)] + d[1 + a], ph_m.v[a]);
    }
    double sum[4] = {0.0, 0.0, 0.0, 0.0};
    for (int q = 0; q < Q; ++q) {
        const PushTarget pt = push_target(c, q);
        const patch_t pn = b.nbr[(size_t)p * NBR + pt.nbr];
        size_t dest;
        if (pn < 0) {
            dest = f_at(cell.cell, dir_opp(q));
        } else {
            const uint8_t flag = b.flags[(size_t)pn * PATCH_CELLS + pt.cell];
            if (flag == FLAG_FLUID) {
                dest = f_at((cell_t)pn * PATCH_CELLS + (cell_t)pt.cell, q);
            } else if (flag == FLAG_INACTIVE) {
                continue;
            } else {
                dest = f_at(cell.cell, dir_opp(q));
            }
        }
        double delta = 0.0;
        for (int k = 0; k < 6; ++k) {
            if (cell.sigma[k] == 0) continue;
            const double sigma = t.sigma[cell.sigma[k]];
            delta += sigma * (rho * phi_unit(ph, q) - rho_t[k] * phi_unit(ph_t[k], q));
        }
        const double old = st.load(b.f_dst, dest);
        if (cell.pml >= 0) {
            // spec 8.1: + f_eq,q(rho + d rho, u + d u) - f_eq,q(rho, u)
            const double moved = rho_m * phi_unit(ph_m, q) - rho * phi_unit(ph, q);
            st.store(b.f_dst, dest, old - delta + moved);
        } else {
            st.store(b.f_dst, dest, old - delta);
        }
        const double change = st.load(b.f_dst, dest) - old;
        sum[0] += change;
        for (int a = 0; a < 3; ++a) {
            const int ca = dir_c(q, a);
            if (ca == 1) sum[1 + a] += change;
            if (ca == -1) sum[1 + a] -= change;
        }
    }
    for (int k = 0; k < 4; ++k) t.layer_sums[4 * (size_t)i + k] = sum[k];
}

// ----------------------------------------------------------------------- finish pass

// Density deviation and velocity of what fold cell j sent (spec 4.1), from its M and the
// change the absorbing layer made, with the d of its row in a matched layer (spec 8.1): the
// collision conserves mass and leaves the momentum rho u (force.md 2.2), so this equals the sum
// over the 27 values j sent up to rounding.
LBM_HD LBM_INLINE void fold_state(const double* m, const lbm_bc_step& step, const lbm_bc_tables& t,
                                  const lbm_bc_cell& fold, double* drho_out, double* u_out) {
    const double drho = m[m_at(fold.cell, 0)];
    double u[3];
    for (int a = 0; a < 3; ++a) u[a] = m[m_at(fold.cell, 1 + a)];
    bool layer = false;
    for (int k = 0; k < 6; ++k) layer = layer || fold.sigma[k] != 0;
    if (!layer) {
        *drho_out = drho;
        for (int a = 0; a < 3; ++a) u_out[a] = u[a];
        return;
    }
    const double rho = 1.0 + drho;
    double drho_j = drho;
    double mom[3];
    // the collision leaves the momentum rho u (force.md 2.2)
    for (int a = 0; a < 3; ++a) mom[a] = rho * u[a];
    for (int k = 0; k < 6; ++k) {
        if (fold.sigma[k] == 0) continue;
        const double sigma = t.sigma[fold.sigma[k]];
        const lbm_bc_face& v = step.face[k];
        const double rho_t = 1.0 + v.target_drho;
        drho_j -= sigma * (drho - v.target_drho);
        for (int a = 0; a < 3; ++a) mom[a] -= sigma * (rho * u[a] - rho_t * v.target_velocity[a]);
    }
    if (fold.pml >= 0) {
        // f_eq(rho + d rho, u + d u) - f_eq(rho, u) carries d rho and the change of rho u
        const double* d = t.pml_d + 4 * (size_t)fold.pml;
        drho_j += d[0];
        for (int a = 0; a < 3; ++a) mom[a] += (rho + d[0]) * (u[a] + d[1 + a]) - rho * u[a];
    }
    const double rho_j = 1.0 + drho_j;
    *drho_out = drho_j;
    for (int a = 0; a < 3; ++a) u_out[a] = mom[a] / rho_j;
}

// The value that enters fluid cell `dst` from a boundary cell (spec 4.2, 4.3), written to
// F_src; inflow_values[2 i ..] get it and the value dst sent out through the same link.
template <class S>
LBM_HD LBM_INLINE void inflow_item(const Buffers& b, const S& st, const lbm_bc_step& step,
                                   const lbm_bc_tables& t, uint64_t i) {
    const lbm_bc_inflow it = t.inflows[i];
    const lbm_bc_cell fold = t.folds[it.fold];
    const int q = it.q;
    double sent;
    if (it.kind == LBM_BC_SENT_SLOT) {
        sent = st.load(b.f_src, f_at(it.sent, it.sent_q));
    } else {
        const double back = st.load(b.f_src, f_at(it.sent, it.sent_q));
        if (it.row != LBM_BC_NO_ROW) {
            const double cu = wall_dot(it.sent_dir, b.wall_u + 3 * (size_t)it.row);
            const double rho = 1.0 + b.m[m_at(fold.cell, 0)];
            sent = back + 6.0 * dir_weight(it.sent_dir) * rho * cu;
        } else {
            sent = back;
        }
    }
    double value;
    if (it.rule == LBM_BC_SYMMETRY) {
        value = sent;
    } else {
        double drho_j, u_j[3];
        fold_state(b.m, step, t, fold, &drho_j, u_j);
        for (int a = 0; a < 3; ++a) {
            if ((it.mirror >> a) & 1u) u_j[a] = -u_j[a];
        }
        const lbm_bc_face& v = step.face[it.face];
        double delta = 0.0, u_b[3];
        switch (it.rule) {
        case LBM_BC_VELOCITY_INLET:
            delta = v.drho_step;
            for (int a = 0; a < 3; ++a) u_b[a] = 2.0 * v.velocity[a] - u_j[a];
            break;
        case LBM_BC_PRESSURE_OUTLET:
            delta = 2.0 * (v.drho - drho_j);
            for (int a = 0; a < 3; ++a) u_b[a] = u_j[a] + v.velocity_step[a];
            break;
        case LBM_BC_OUTFLOW:
            delta = v.drho_step;
            for (int a = 0; a < 3; ++a) u_b[a] = u_j[a] + v.velocity_step[a];
            break;
        case LBM_BC_FAR_FIELD:
            delta = v.drho - drho_j;
            for (int a = 0; a < 3; ++a) u_b[a] = v.velocity[a];
            break;
        default:
            for (int a = 0; a < 3; ++a) u_b[a] = u_j[a];
            break;
        }
        const double rho_j = 1.0 + drho_j;
        if (u_b[0] == u_j[0] && u_b[1] == u_j[1] && u_b[2] == u_j[2]) {
            // the order of spec 4.2: only the change of density, so that a uniform state is
            // kept exactly
            if (delta == 0.0) {
                value = sent;
            } else {
                value = sent + delta * RefDist(u_j).unit(q);
            }
        } else {
            value = sent + (rho_j + delta) * RefDist(u_b).unit(q) -
                    rho_j * RefDist(u_j).unit(q);
        }
    }
    const size_t at = f_at(it.dst, q);
    st.store(b.f_src, at, value);
    t.inflow_values[2 * (size_t)i] = st.load(b.f_src, at);
    t.inflow_values[2 * (size_t)i + 1] = st.load(b.f_src, f_at(it.out, dir_opp(q)));
}

// A value bounced back from a solid into fluid cell `cell`: wall_values[2 i ..] get what
// came back and what the cell sent.
template <class S>
LBM_HD LBM_INLINE void wall_item(const Buffers& b, const S& st, const lbm_bc_tables& t,
                                 uint64_t i) {
    const lbm_bc_wall w = t.walls[i];
    const int q = w.q;
    const double f_in = st.load(b.f_src, f_at(w.cell, q));
    const int sent_dir = dir_opp(q);
    double f_out = f_in;
    if (w.row != LBM_BC_NO_ROW) {
        const double cu = wall_dot(sent_dir, b.wall_u + 3 * (size_t)w.row);
        if (cu != 0.0) {
            f_out = f_in + 6.0 * dir_weight(sent_dir) * (1.0 + b.m[m_at(w.cell, 0)]) * cu;
        }
    }
    t.wall_values[2 * (size_t)i] = f_in;
    t.wall_values[2 * (size_t)i + 1] = f_out;
}

// A boundary cell back to rest: its own collision and push are never read, and it starts
// every step from the same state on every device.
template <class S>
LBM_HD LBM_INLINE void reset_item(const Buffers& b, const S& st, const lbm_bc_tables& t,
                                  uint64_t i) {
    const cell_t cell = t.reset[i];
    for (int q = 0; q < Q; ++q) st.store(b.f_src, f_at(cell, q), 0.0);
}

// Calls add(k, x) for every addition of x to chain k of the counters of group g, from the
// outputs of its items in table order: the inflows, the walls, then the layer cells. A link
// through a face or into a solid adds to the four chains of its counter from k0: f_in
// entered in direction q, f_out left in the opposite direction.
template <class Add>
LBM_HD LBM_INLINE void tally_visit(const lbm_bc_tables& t, uint64_t g, Add& add) {
    const lbm_bc_group grp = t.groups[g];
    auto link = [&add](int k0, double f_in, double f_out, int q) {
        add(k0, f_in);
        add(k0, -f_out);
        for (int a = 0; a < 3; ++a) {
            const int c = dir_c(q, a);
            if (c != 0) {
                const double s = (double)c;
                add(k0 + 1 + a, s * f_in);
                add(k0 + 1 + a, s * f_out);
            }
        }
    };
    for (uint64_t i = grp.inflow_begin; i < grp.inflow_end; ++i) {
        const lbm_bc_inflow& it = t.inflows[i];
        link(4 * (int)it.face, t.inflow_values[2 * (size_t)i], t.inflow_values[2 * (size_t)i + 1],
             (int)it.q);
    }
    for (uint64_t i = grp.wall_begin; i < grp.wall_end; ++i) {
        const lbm_bc_wall& w = t.walls[i];
        link(w.counter < 6 ? 4 * (int)w.counter : 24, t.wall_values[2 * (size_t)i],
             t.wall_values[2 * (size_t)i + 1], (int)w.q);
    }
    for (uint64_t i = grp.layer_begin; i < grp.layer_end; ++i) {
        for (int k = 0; k < 4; ++k) add(TALLY_DD_CHAINS + k, t.layer_sums[4 * (size_t)i + k]);
    }
}

// The counters of group g, every chain in one pass over its items. The sums stay in a local
// array until the end (writing them to the output after every addition made the GPU pass
// wait on memory for each one).
LBM_HD LBM_INLINE void tally_group(const lbm_bc_tables& t, uint64_t g) {
    double acc[LBM_BC_TALLY];
    for (int k = 0; k < LBM_BC_TALLY; ++k) acc[k] = 0.0;
    auto add = [&acc](int k, double x) {
        if (k < TALLY_DD_CHAINS) {
            dd_add(acc + chain_slot(k), x);
        } else {
            acc[chain_slot(k)] += x;
        }
    };
    tally_visit(t, g, add);
    double* out = t.tally + (size_t)g * LBM_BC_TALLY;
    for (int k = 0; k < LBM_BC_TALLY; ++k) out[k] = acc[k];
}

} // namespace bc
} // namespace lbm
