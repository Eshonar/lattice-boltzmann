// Open boundaries, absorbing and matched layers of the compressible model in kernel form
// (docs/spec/compressible.md sections 14 and 16.2), per boundary cell, per band cell and per
// patch. The CPU loops and the GPU threads call these. Every function follows
// lbm_comp::CompSim (crates/lbm-comp/src/sim.rs) and lbm_comp::boundary operation by
// operation, so a level with fp64 slots gives the bits of the reference:
//
//   ghost_macro   CompSim::fill_ghost_macro for one boundary cell (spec 14.2), and nu~ of
//                 the Spalart-Allmaras model, which the reference does not have
//                 (docs/spec/turbulence.md 7);
//   ghost_send    CompSim::fill_ghost_post for one cell of the first layer (spec 14.3);
//   ghost_flux    the flux through the face above a boundary cell below the box (spec 14.4);
//   band_patch    absorb_populations, absorb_entropy and the first part of apply_pml for the
//                 cells of one band patch (spec 14.8, 14.9);
//   pml_*         the transport, smoothing, filter and leak of the matched layer's integrals;
//   band_energy   absorb_energy and pml_energy for the cells of one band patch;
//   face_tally    count_face_mass and count_face_energy for the cells of one edge patch.
//
// The counters (face and layer sums) are summed per patch and step here, added to the running
// sum of the patch in its counter buffer, and summed patch after patch in the order of the
// lists by the caller when it reads them. The reference sums cell after cell into one total
// per step, so the double-double sums of mass and momentum agree with it to their rounding
// (about 1e-32 relative), not bit for bit; the energy sums are integers and agree exactly.
#pragma once

#include "comp_int.h"
#include "i128.h"
#include "step_comp.h"

namespace lbm {
namespace comp {

// Integer path (spec 17.10): the values the open stages write into F come from fp64, so each
// is checked against R5 (fixedpoint.md section 9, values written into F between steps); the
// caller records the bits in the level's range record. Other storages give 0.
LBM_HD LBM_INLINE uint32_t written_r5(const View& v, const lbm_comp_params& prm, size_t at,
                                      int q) {
    if (prm.storage != LBM_STORAGE_INT64) return 0u;
    const int64_t raw = static_cast<const int64_t*>(v.f_dst)[at];
    return ik::outside(raw, ci::BITS - ik::r5_exp(q)) ? ci::R5 : 0u;
}

// Matched layer constants (docs/spec/boundary.md 8.1, kept by compressible.md 14.9).
constexpr double PML_SMOOTH = 0.1;
constexpr double PML_FILTER = 0.0125;
constexpr double PML_LEAK = 0.001;

// --------------------------------------------------------------------- faces

// Rank in the ownership of edges and corners: velocity > farfield > pressure > outflow >
// symmetry (lbm_comp::FaceKind::rank).
LBM_HD LBM_INLINE int face_rank(int32_t kind) {
    switch (kind) {
    case LBM_COMP_FACE_VELOCITY:
        return 4;
    case LBM_COMP_FACE_FARFIELD:
        return 3;
    case LBM_COMP_FACE_PRESSURE:
        return 2;
    case LBM_COMP_FACE_OUTFLOW:
        return 1;
    default:
        return 0;
    }
}

// x^(m / n) by eight Newton steps from the tangent (lbm_comp::thermo::ratio_pow).
LBM_HD LBM_INLINE double ratio_pow(double x, int m, int n) {
    double xm = 1.0;
    for (int i = 0; i < m; ++i) xm *= x;
    const double mf = (double)m, nf = (double)n;
    double y = 1.0 + mf / nf * (x - 1.0);
    if (y <= 0.0) y = pow(x, mf / nf); // a state that has blown up
    for (int step = 0; step < 8; ++step) {
        double yn1 = 1.0;
        for (int i = 1; i < n; ++i) yn1 *= y;
        y = ((nf - 1.0) * y + xm / yn1) / nf;
    }
    return y;
}

// Density and temperature ratios of an isentropic change with pressure ratio x
// (lbm_comp::thermo::isentropic_ratios).
LBM_HD LBM_INLINE void isentropic_ratios(double x, const lbm_comp_params& prm, double& r_rho,
                                         double& r_theta) {
    if (prm.gamma == 1.0) {
        r_rho = x;
        r_theta = 1.0;
        return;
    }
    const int p = prm.pow_p, q = prm.pow_q;
    r_rho = ratio_pow(x, q, p + q);
    r_theta = ratio_pow(x, p, p + q);
}

// State [drho, u, theta, A] of a boundary cell from its face, its layer and the state m of
// its mirror image (velocity already reversed on the mirrored axes): lbm_comp::ghost_state.
LBM_HD LBM_INLINE void ghost_state(const lbm_comp_face& f, int layer, const double* m,
                                   const lbm_comp_params& prm, double* out) {
    const double dist = (double)(2 * layer - 1);
    const double rho_m = 1.0 + m[0];
    switch (f.kind) {
    case LBM_COMP_FACE_VELOCITY: {
        const double drho = m[0] + dist * f.g_rho;
        out[0] = drho;
        for (int k = 0; k < 3; ++k) out[1 + k] = 2.0 * f.u[k] - m[1 + k];
        const double ab = 2.0 * f.a - m[5];
        out[4] = ab * rho_pow(1.0 + drho, prm);
        out[5] = ab;
        return;
    }
    case LBM_COMP_FACE_PRESSURE: {
        const double p_m = rho_m * m[4] * (1.0 / 3.0);
        const double ratio = (2.0 * f.p - p_m) / p_m;
        double r_rho, r_theta;
        isentropic_ratios(ratio, prm, r_rho, r_theta);
        out[0] = rho_m * r_rho - 1.0;
        for (int k = 0; k < 3; ++k) out[1 + k] = m[1 + k] + dist * f.g_u[k];
        out[4] = m[4] * r_theta;
        out[5] = m[5];
        return;
    }
    case LBM_COMP_FACE_OUTFLOW: {
        const double drho = m[0] + dist * f.g_rho;
        out[0] = drho;
        for (int k = 0; k < 3; ++k) out[1 + k] = m[1 + k] + dist * f.g_u[k];
        out[4] = m[4] * rho_pow((1.0 + drho) / rho_m, prm);
        out[5] = m[5];
        return;
    }
    case LBM_COMP_FACE_FARFIELD:
        out[0] = f.rho - 1.0;
        for (int k = 0; k < 3; ++k) out[1 + k] = f.u[k];
        out[4] = f.theta;
        out[5] = entropy_of(f.rho, f.theta, prm);
        return;
    default: // symmetry (and periodic, which has no boundary cells)
        for (int k = 0; k < 6; ++k) out[k] = m[k];
        return;
    }
}

// --------------------------------------------------------------------- distributions

// phi of one axis: [(v^2 - v + T)/2, 1 - v^2 - T, (v^2 + v + T)/2], T = theta / 3.
LBM_HD LBM_INLINE void phi_of(double v, double t, double* phi) {
    phi[0] = (v * v - v + t) * 0.5;
    phi[1] = 1.0 - v * v - t;
    phi[2] = (v * v + v + t) * 0.5;
}

// rho phi_x phi_y phi_z - w_q: the theta equilibrium as a deviation
// (lbm_comp::collide::equilibrium).
LBM_HD LBM_INLINE void equilibrium(double rho, const double* u, double theta, double* f) {
    const double t = theta / 3.0;
    double phi[3][3];
    for (int a = 0; a < 3; ++a) phi_of(u[a], t, phi[a]);
    for (int q = 0; q < Q; ++q) {
        f[q] = rho * phi[0][dir_cx(q) + 1] * phi[1][dir_cy(q) + 1] * phi[2][dir_cz(q) + 1] -
               dir_weight(q);
    }
}

// g_q(u, theta) of spec 14.3 (lbm_comp::boundary::RefDist::units): the theta equilibrium per
// unit density. The values a cell sends after its collision carry the momentum rho u with no
// first central moment (docs/spec/force.md 2.2, 3), so the reference has no force part.
LBM_HD LBM_INLINE void ref_dist(const double* u, double theta, double* g) {
    const double t = theta / 3.0;
    double phi[3][3];
    for (int a = 0; a < 3; ++a) phi_of(u[a], t, phi[a]);
    for (int q = 0; q < Q; ++q) {
        const int i = dir_cx(q) + 1, j = dir_cy(q) + 1, k = dir_cz(q) + 1;
        g[q] = phi[0][i] * phi[1][j] * phi[2][k];
    }
}

// --------------------------------------------------------------------- boundary cells

LBM_HD LBM_INLINE size_t m_elem(CellRef r, int k) {
    return (size_t)r.p * MC_PER_PATCH + (size_t)k * PATCH_CELLS + r.c;
}

// M of boundary cell g from its image (spec 14.2), with rho^(gamma - 1) of its density as the
// macroscopic pass stores it.
LBM_HD LBM_INLINE void ghost_macro(const View& v, const lbm_comp_params& prm,
                                   const lbm_comp_open_params& op, const lbm_comp_ghost& g) {
    const Mac mi = load_mac(v, CellRef{g.image_patch, g.image_cell});
    double m[6] = {mi.drho, mi.u[0], mi.u[1], mi.u[2], mi.theta, mi.a};
    for (int a = 0; a < 3; ++a) {
        if ((g.flip >> a) & 1u) m[1 + a] = -m[1 + a];
    }
    double s[6];
    ghost_state(op.face[g.owner], g.layer, m, prm, s);
    const CellRef b{g.patch, g.cell};
    for (int k = 0; k < 6; ++k) v.m[m_elem(b, k)] = s[k];
    v.m[m_elem(b, MC_RPOW)] = prm.gamma == 1.0 ? 1.0 : rho_pow(1.0 + s[0], prm);
    // nu~ of the Spalart-Allmaras model (docs/spec/turbulence.md 7), the stored value as the
    // macroscopic pass copies it: a transported quantity, so the free-stream value where the
    // fluid enters the box through the owner's face, and the image's value where it leaves
    // or runs along the face and at a symmetry face. The velocity through the face is the
    // face's own where the face gives one (velocity, far field) and the image's otherwise
    // (pressure, outflow).
    // Without the model 0, as the macroscopic pass writes it.
    double nt = 0.0;
    if (model_on(prm)) {
        const lbm_comp_face& f = op.face[g.owner];
        const int axis = g.owner >> 1;
        double un = 0.0;
        if (f.kind == LBM_COMP_FACE_VELOCITY || f.kind == LBM_COMP_FACE_FARFIELD) {
            un = f.u[axis];
        } else if (f.kind == LBM_COMP_FACE_PRESSURE || f.kind == LBM_COMP_FACE_OUTFLOW) {
            un = mi.u[axis];
        }
        if (g.owner & 1u) un = -un; // into the box
        const CellRef j{g.image_patch, g.image_cell};
        if (sst_on(prm)) {
            // ==================== k-omega SST: begin (turbulence.md 14.6)
            // k, omega and the eddy viscosity the same way: the stream's values where the
            // fluid enters (S F2 = 0, so its eddy viscosity is k / omega), the image's
            // elsewhere. The copies are in the stored units.
            const bool enters = un > 0.0;
            const double w_far = prm.sst_omega * prm.sa_scale;
            double* mt = v.mt + (size_t)b.p * MT_PER_PATCH + b.c;
            nt = enters ? prm.sst_k : v.m[m_elem(j, MC_NT)];
            mt[(size_t)MT_OMEGA * PATCH_CELLS] = enters ? w_far : mt_val(v, j, MT_OMEGA);
            mt[(size_t)MT_NUT * PATCH_CELLS] =
                enters ? sst::eddy_viscosity(prm.sst_k, w_far, 0.0) : mt_val(v, j, MT_NUT);
            // ==================== k-omega SST: end
        } else {
            nt = un > 0.0 ? prm.sa_far : v.m[m_elem(j, MC_NT)];
        }
    }
    v.m[m_elem(b, MC_NT)] = nt;
}

// Direction q with the components of the mirrored axes reversed.
LBM_HD LBM_INLINE int mirrored(int q, uint32_t flip) {
    const int cx = (flip & 1u) ? -dir_cx(q) : dir_cx(q);
    const int cy = (flip & 2u) ? -dir_cy(q) : dir_cy(q);
    const int cz = (flip & 4u) ? -dir_cz(q) : dir_cz(q);
    return (cx + 1) + 3 * (cy + 1) + 9 * (cz + 1);
}

// Post-collision values of boundary cell g of the first layer (spec 14.3): those its image
// sent, mirrored, with the image's reference distribution exchanged for its own.
template <int L, class S>
LBM_HD LBM_INLINE void ghost_send(const View& v, const S& st, const lbm_comp_params& prm,
                                  const lbm_comp_ghost& g) {
    const CellRef b{g.patch, g.cell};
    const CellRef j{g.image_patch, g.image_cell};
    const Mac mb = load_mac(v, b);
    const Mac mj = load_mac(v, j);
    double uj[3];
    for (int a = 0; a < 3; ++a) uj[a] = ((g.flip >> a) & 1u) ? -mj.u[a] : mj.u[a];
    double out[Q];
    for (int q = 0; q < Q; ++q) {
        out[q] = st.load(v.f_dst, post_at<L>(v, j, mirrored(q, g.flip)));
    }
    if (mb.u[0] == uj[0] && mb.u[1] == uj[1] && mb.u[2] == uj[2] && mb.theta == mj.theta) {
        const double delta = mb.drho - mj.drho;
        if (delta != 0.0) {
            double gj[Q];
            ref_dist(uj, mj.theta, gj);
            for (int q = 0; q < Q; ++q) out[q] = out[q] + delta * gj[q];
        }
    } else {
        const double rb = 1.0 + mb.drho, rj = 1.0 + mj.drho;
        double gb[Q], gj[Q];
        ref_dist(mb.u, mb.theta, gb);
        ref_dist(uj, mj.theta, gj);
        for (int q = 0; q < Q; ++q) out[q] = out[q] + (rb * gb[q] - rj * gj[q]);
    }
    uint32_t flags = 0;
    for (int q = 0; q < Q; ++q) {
        const size_t at = post_at<L>(v, b, q);
        st.store(v.f_dst, at, out[q]);
        flags |= written_r5(v, prm, at, q);
    }
    ci::record(v.range, flags);
}

// Energy flux through the face above boundary cell gf (spec 14.4).
template <int L, class S>
LBM_HD LBM_INLINE void ghost_flux(const View& v, const S& st, const lbm_comp_params& prm,
                                  const lbm_comp_ghost_face& gf) {
    const CellRef l{gf.patch, gf.cell};
    int64_t f = 0;
    v.flux[flux_at(l, gf.axis)] = face_flux<L>(v, st, prm, l, gf.axis, f) ? f : FLUX_NONE;
}

// --------------------------------------------------------------------- double-double sums

// lbm_ref::Dd: value hi + lo, the operations of its Add.
struct Dd {
    double hi;
    double lo;
};

LBM_HD LBM_INLINE Dd dd_of(double x) { return Dd{x, 0.0}; }

LBM_HD LBM_INLINE Dd dd_neg(Dd a) { return Dd{-a.hi, -a.lo}; }

LBM_HD LBM_INLINE Dd dd_add(Dd a, Dd b) {
    double s1 = a.hi + b.hi;
    double bb = s1 - a.hi;
    double s2 = (a.hi - (s1 - bb)) + (b.hi - bb);
    const double t1 = a.lo + b.lo;
    bb = t1 - a.lo;
    const double t2 = (a.lo - (t1 - bb)) + (b.lo - bb);
    s2 = s2 + t1;
    double s = s1 + s2;
    double e = s2 - (s - s1);
    e = e + t2;
    const double hi = s + e;
    const double lo = e - (hi - s);
    return Dd{hi, lo};
}

// Adds d to the double-double (hi, lo) at out[0], out[1].
LBM_HD LBM_INLINE void dd_accumulate(double* out, Dd d) {
    const Dd s = dd_add(Dd{out[0], out[1]}, d);
    out[0] = s.hi;
    out[1] = s.lo;
}

// Adds d to the int128 (lo, hi) at out[0], out[1].
LBM_HD LBM_INLINE void i128_accumulate(int64_t* out, I128 d) {
    const I128 s = i128_add(I128{(uint64_t)out[0], out[1]}, d);
    out[0] = (int64_t)s.lo;
    out[1] = s.hi;
}

// --------------------------------------------------------------------- face counters

// Counters of the faces of the box for the cells of edge patch p in this step
// (CompSim::count_face_mass and count_face_energy), added to the patch's running sums:
// out[48] = per face (mass, momentum x, y, z) as (hi, lo); energy[12] = per face the energy
// into the box as int128 (lo, hi).
template <int L, class S>
LBM_HD LBM_INLINE void face_tally(const View& v, const S& st, const lbm_comp_params& prm,
                                  const lbm_comp_open_params& op, patch_t p, uint32_t touch,
                                  double* out, int64_t* energy) {
    Dd mass[6], mom[6][3];
    I128 en[6];
    for (int f = 0; f < 6; ++f) {
        mass[f] = Dd{0.0, 0.0};
        for (int a = 0; a < 3; ++a) mom[f][a] = Dd{0.0, 0.0};
        en[f] = i128_zero();
    }
    const bool count_energy = dual(prm);
    for (uint32_t c = 0; c < (uint32_t)PATCH_CELLS; ++c) {
        const int loc[3] = {(int)(c & 3u), (int)((c >> 2) & 3u), (int)(c >> 4)};
        bool edge = false;
        for (int a = 0; a < 3; ++a) {
            if ((((touch >> (2 * a)) & 1u) && loc[a] == 0) ||
                (((touch >> (2 * a + 1)) & 1u) && loc[a] == 3)) {
                edge = true;
            }
        }
        if (!edge) continue;
        const CellRef x{p, c};
        for (int q = 0; q < Q; ++q) {
            const int cq[3] = {dir_cx(q), dir_cy(q), dir_cz(q)};
            int owner = -1;
            for (int a = 0; a < 3; ++a) {
                const int t = loc[a] - cq[a];
                int face = -1;
                if (t < 0 && ((touch >> (2 * a)) & 1u)) face = 2 * a;
                if (t > 3 && ((touch >> (2 * a + 1)) & 1u)) face = 2 * a + 1;
                if (face >= 0 &&
                    (owner < 0 || face_rank(op.face[face].kind) >= face_rank(op.face[owner].kind))) {
                    owner = face;
                }
            }
            if (owner < 0) continue;
            const CellRef b = cell_at(v, p, c, -cq[0], -cq[1], -cq[2]);
            const double f_in = st.load(v.f_dst, post_at<L>(v, b, q));
            const double f_out = st.load(v.f_dst, post_at<L>(v, x, Q - 1 - q));
            mass[owner] = dd_add(dd_add(mass[owner], dd_of(f_in)), dd_neg(dd_of(f_out)));
            for (int a = 0; a < 3; ++a) {
                if (cq[a] == 0) continue;
                const Dd s = dd_add(dd_of(f_in), dd_of(f_out));
                mom[owner][a] = dd_add(mom[owner][a], cq[a] > 0 ? s : dd_neg(s));
            }
        }
        if (!count_energy) continue;
        for (int a = 0; a < 3; ++a) {
            if (((touch >> (2 * a)) & 1u) && loc[a] == 0) {
                const int64_t f = v.flux[flux_at(along(v, x, a, -1), a)];
                if (f != FLUX_NONE) en[2 * a] = i128_add(en[2 * a], i128_from_i64(f));
            }
            if (((touch >> (2 * a + 1)) & 1u) && loc[a] == 3) {
                const int64_t f = v.flux[flux_at(x, a)];
                if (f != FLUX_NONE) en[2 * a + 1] = i128_sub(en[2 * a + 1], i128_from_i64(f));
            }
        }
    }
    for (int f = 0; f < 6; ++f) {
        dd_accumulate(out + 8 * f, mass[f]);
        for (int a = 0; a < 3; ++a) dd_accumulate(out + 8 * f + 2 + 2 * a, mom[f][a]);
        i128_accumulate(energy + 2 * f, en[f]);
    }
}

// --------------------------------------------------------------------- layers

// status bits of a band cell (BAND writes them, BAND_ENERGY reads them)
constexpr uint8_t BAND_ABSORB = 1;       // inside an absorbing layer
constexpr uint8_t BAND_ABSORB_FIXED = 2; // the absorbing layer's change of E is representable
constexpr uint8_t BAND_MATCH = 4;        // inside a matched band
constexpr uint8_t BAND_E_NONE = 8;       // the synchronised E was none

LBM_HD LBM_INLINE size_t pml_at(int64_t slot, uint32_t c, int a, int k) {
    return ((size_t)slot * PATCH_CELLS + c) * LBM_COMP_PML_VALUES + (size_t)a * 5 + (size_t)k;
}

// Strength of the matched band of axis a at cell r (0 outside the band patches).
LBM_HD LBM_INLINE double match_sigma(const lbm_comp_open_view& o, CellRef r, int a) {
    if (o.match == nullptr) return 0.0;
    const int64_t s = o.band_slot[r.p];
    return s < 0 ? 0.0 : o.match[((size_t)s * 3 + (size_t)a) * PATCH_CELLS + r.c];
}

// Component k of axis a of an integral field (integral, scratch or aux) at cell r, 0 for a
// cell outside the band patches (the reference keeps zeros there).
LBM_HD LBM_INLINE double pml_value(const lbm_comp_open_view& o, const double* field, CellRef r,
                                   int a, int k) {
    const int64_t s = o.band_slot[r.p];
    return s < 0 ? 0.0 : field[pml_at(s, r.c, a, k)];
}

// Deviation [rho', u', p'] of cell r from target t = (rho, u, theta) with p_t.
LBM_HD LBM_INLINE void deviation(const View& v, const double* t, double p_t, CellRef r,
                                 double* q) {
    const Mac m = load_mac(v, r);
    const double p = (1.0 + m.drho) * m.theta * (1.0 / 3.0);
    q[0] = m.drho - (t[0] - 1.0);
    q[1] = m.u[0] - t[1];
    q[2] = m.u[1] - t[2];
    q[3] = m.u[2] - t[3];
    q[4] = p - p_t;
}

// Neighbour of a box cell along an axis as the matched layer sees it (CompSim::along).
enum AlongKind { ALONG_CELL = 0, ALONG_MIRROR = 1, ALONG_NOTHING = 2 };

struct Nb {
    int kind;
    CellRef r;
};

LBM_HD LBM_INLINE Nb band_along(const View& v, const lbm_comp_open_params& op, CellRef x,
                                uint32_t touch, int axis, int dir) {
    const int loc = axis == 0 ? (int)(x.c & 3u) : axis == 1 ? (int)((x.c >> 2) & 3u)
                                                            : (int)(x.c >> 4);
    const int side = dir > 0 ? 1 : 0;
    Nb nb;
    nb.r = x;
    if (((touch >> (2 * axis + side)) & 1u) && loc == (dir > 0 ? 3 : 0)) {
        nb.kind = op.face[2 * axis + side].kind == LBM_COMP_FACE_SYMMETRY ? ALONG_MIRROR
                                                                           : ALONG_NOTHING;
        return nb;
    }
    nb.kind = ALONG_CELL;
    nb.r = along(v, x, axis, dir);
    return nb;
}

// integral + deviation / 2 of cell r (the time-centred integral of apply_pml).
LBM_HD LBM_INLINE double pml_mid(const View& v, const lbm_comp_open_view& o, const double* t,
                                 double p_t, CellRef r, int a, int k) {
    double q[5];
    deviation(v, t, p_t, r, q);
    return pml_value(o, o.integral, r, a, k) + 0.5 * q[k];
}

// Derivative along b of pml_mid(., a, k) at x: central, or one-sided next to an open face;
// `parity` is its sign behind a symmetry face (CompSim::slope).
LBM_HD LBM_INLINE double pml_slope(const View& v, const lbm_comp_open_view& o,
                                   const lbm_comp_open_params& op, const double* t, double p_t,
                                   CellRef x, uint32_t touch, int b, double parity, int a,
                                   int k) {
    const double own = pml_mid(v, o, t, p_t, x, a, k);
    double val[2] = {0.0, 0.0};
    bool have[2] = {false, false};
    for (int s = 0; s < 2; ++s) {
        const Nb nb = band_along(v, op, x, touch, b, s == 0 ? 1 : -1);
        if (nb.kind == ALONG_CELL) {
            val[s] = pml_mid(v, o, t, p_t, nb.r, a, k);
            have[s] = true;
        } else if (nb.kind == ALONG_MIRROR) {
            val[s] = parity * own;
            have[s] = true;
        }
    }
    if (have[0] && have[1]) return 0.5 * (val[0] - val[1]);
    if (have[0]) return val[0] - own;
    if (have[1]) return own - val[1];
    return 0.0;
}

// The layers on the cells of band patch `slot` after the collision (CompSim::absorb_populations,
// absorb_entropy and the first part of apply_pml): post-collision values and A changed, the
// changes of E kept for band_energy, the mass and momentum they added in this step added to
// the patch's running sums in o.band_tally.
template <int L, class S>
LBM_HD LBM_INLINE void band_patch(const View& v, const S& st, const lbm_comp_params& prm,
                                  const lbm_comp_open_params& op, const lbm_comp_open_view& o,
                                  uint64_t slot) {
    const patch_t p = o.band[slot];
    const uint32_t touch = o.band_touch[slot];
    const double gamma = prm.gamma;
    Dd mass = Dd{0.0, 0.0};
    Dd mom[3] = {Dd{0.0, 0.0}, Dd{0.0, 0.0}, Dd{0.0, 0.0}};
    uint32_t range_flags = 0;

    // absorbing layers' target
    const double* ta = op.absorb_target;
    double there_a[Q];
    double e_ta = 0.0, a_ta = 0.0;
    if (o.absorb != nullptr) {
        const double ut[3] = {ta[1], ta[2], ta[3]};
        equilibrium(ta[0], ut, ta[4], there_a);
        // the layers run after the collision, whose E already holds the work of the body
        // force and pairs with u (docs/spec/force.md 2.3): so does the target's
        e_ta = internal_energy(ta[0], ta[4], gamma) + kinetic_energy(ta[0], ut);
        a_ta = entropy_of(ta[0], ta[4], prm);
    }
    // matched layer's target
    const double* tm = op.match_target;
    const double ut_m[3] = {tm[1], tm[2], tm[3]};
    const double rho_t = tm[0];
    const double p_t = rho_t * tm[4] * (1.0 / 3.0);
    const double c2 = gamma * tm[4] * (1.0 / 3.0);
    double there_m[Q];
    double e_tm = 0.0, a_tm = 0.0;
    if (o.match != nullptr) {
        equilibrium(rho_t, ut_m, tm[4], there_m);
        e_tm = internal_energy(rho_t, tm[4], gamma) + kinetic_energy(rho_t, ut_m);
        a_tm = entropy_of(rho_t, tm[4], prm);
    }

    for (uint32_t c = 0; c < (uint32_t)PATCH_CELLS; ++c) {
        const CellRef x{p, c};
        const size_t ic = (size_t)p * PATCH_CELLS + c;
        const size_t bc = (size_t)slot * PATCH_CELLS + c;
        uint8_t status = 0;
        const int64_t e_sync = v.e[ic];
        if (e_sync == ENERGY_NONE) status |= BAND_E_NONE;
        const Mac m = load_mac(v, x);

        // absorbing layer (spec 14.8)
        const double sig = o.absorb != nullptr ? o.absorb[bc] : 0.0;
        if (sig != 0.0) {
            status |= BAND_ABSORB;
            double here[Q];
            equilibrium(1.0 + m.drho, m.u, m.theta, here);
            for (int q = 0; q < Q; ++q) {
                const size_t at = post_at<L>(v, x, q);
                const double old = st.load(v.f_dst, at);
                const double nw = old - sig * (here[q] - there_a[q]);
                st.store(v.f_dst, at, nw);
                range_flags |= written_r5(v, prm, at, q);
                const Dd d = dd_add(dd_of(nw), dd_neg(dd_of(old)));
                mass = dd_add(mass, d);
                if (dir_cx(q) != 0) mom[0] = dd_add(mom[0], dir_cx(q) > 0 ? d : dd_neg(d));
                if (dir_cy(q) != 0) mom[1] = dd_add(mom[1], dir_cy(q) > 0 ? d : dd_neg(d));
                if (dir_cz(q) != 0) mom[2] = dd_add(mom[2], dir_cz(q) > 0 ? d : dd_neg(d));
            }
            v.a[ic] -= sig * (m.a - a_ta);
            if (e_sync != ENERGY_NONE) {
                int64_t d = 0;
                if (energy_to_fix(-sig * (energy_to_f64(e_sync) - e_ta), d)) {
                    status |= BAND_ABSORB_FIXED;
                    o.absorb_e[bc] = d;
                }
            }
        }

        // matched layer (spec 14.9)
        double s_ax[3] = {0.0, 0.0, 0.0};
        bool in_match = false;
        if (o.match != nullptr) {
            for (int a = 0; a < 3; ++a) {
                s_ax[a] = o.match[((size_t)slot * 3 + (size_t)a) * PATCH_CELLS + c];
                if (s_ax[a] != 0.0) in_match = true;
            }
        }
        if (in_match) {
            status |= BAND_MATCH;
            const double rho = 1.0 + m.drho;
            const double theta = m.theta;
            const double p = rho * theta * (1.0 / 3.0);
            double q[5];
            deviation(v, tm, p_t, x, q);
            double d[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
            double total = 0.0;
            for (int a = 0; a < 3; ++a) {
                const double s = s_ax[a];
                if (s == 0.0) continue;
                total += s;
                const double un = ut_m[a];
                const double beta = un / (c2 - un * un);
                d[0] -= s * beta * (un * q[0] + rho_t * q[1 + a]);
                d[1 + a] -= s * beta * (un * q[1 + a] + q[4] / rho_t);
                d[4] -= s * beta * (un * q[4] + gamma * p_t * q[1 + a]);
                for (int b = 0; b < 3; ++b) {
                    if (b == a) continue;
                    d[1 + b] -= s * beta * un * q[1 + b];
                    const double dp = pml_slope(v, o, op, tm, p_t, x, touch, b, 1.0, a, 4);
                    const double du = pml_slope(v, o, op, tm, p_t, x, touch, b, -1.0, a, 1 + b);
                    d[0] -= s * rho_t * du;
                    d[4] -= s * gamma * p_t * du;
                    d[1 + b] -= s / rho_t * dp;
                }
            }
            for (int a = 0; a < 3; ++a) {
                for (int b = a + 1; b < 3; ++b) {
                    const double ss = s_ax[a] * s_ax[b];
                    if (ss == 0.0) continue;
                    for (int k = 0; k < 5; ++k) {
                        d[k] -= ss * 0.5 *
                                (pml_mid(v, o, tm, p_t, x, a, k) + pml_mid(v, o, tm, p_t, x, b, k));
                    }
                }
            }
            const double rho_n = rho + d[0];
            const double u_n[3] = {m.u[0] + d[1], m.u[1] + d[2], m.u[2] + d[3]};
            const double p_n = p + d[4];
            const double theta_n = 3.0 * p_n / rho_n;
            double here[Q], moved[Q];
            equilibrium(rho, m.u, theta, here);
            equilibrium(rho_n, u_n, theta_n, moved);
            for (int qd = 0; qd < Q; ++qd) {
                const size_t at = post_at<L>(v, x, qd);
                const double old = st.load(v.f_dst, at);
                const double nw = old - total * (here[qd] - there_m[qd]) + (moved[qd] - here[qd]);
                st.store(v.f_dst, at, nw);
                range_flags |= written_r5(v, prm, at, qd);
                const Dd dv = dd_add(dd_of(nw), dd_neg(dd_of(old)));
                mass = dd_add(mass, dv);
                if (dir_cx(qd) != 0) mom[0] = dd_add(mom[0], dir_cx(qd) > 0 ? dv : dd_neg(dv));
                if (dir_cy(qd) != 0) mom[1] = dd_add(mom[1], dir_cy(qd) > 0 ? dv : dd_neg(dv));
                if (dir_cz(qd) != 0) mom[2] = dd_add(mom[2], dir_cz(qd) > 0 ? dv : dd_neg(dv));
            }
            const double e_n = energy_to_f64(e_sync);
            // the layer moves the post-collision state, whose velocity is u: the change of
            // its kinetic energy pairs with u (force.md 2.3)
            o.change[((size_t)slot * 2) * PATCH_CELLS + c] =
                -total * (e_n - e_tm) +
                (d[4] / (gamma - 1.0) + (kinetic_energy(rho_n, u_n) - kinetic_energy(rho, m.u)));
            o.change[((size_t)slot * 2 + 1) * PATCH_CELLS + c] =
                -total * (m.a - a_tm) +
                (entropy_of(rho_n, theta_n, prm) - entropy_of(rho, theta, prm));
        }
        o.status[bc] = status;
    }
    ci::record(v.range, range_flags);
    double* out = o.band_tally + slot * LBM_COMP_BAND_TALLY;
    dd_accumulate(out, mass);
    for (int a = 0; a < 3; ++a) dd_accumulate(out + 2 + 2 * a, mom[a]);
}

// The layers' changes of E and A of the cells of band patch `slot`, after the energy pass
// (CompSim::absorb_energy, then pml_energy); the energy they added in this step added to the
// patch's running sum in o.band_energy.
LBM_HD LBM_INLINE void band_energy(const View& v, const lbm_comp_params& prm,
                                   const lbm_comp_open_view& o, uint64_t slot) {
    const patch_t p = o.band[slot];
    const bool with_e = dual(prm);
    I128 added = i128_zero();
    for (uint32_t c = 0; c < (uint32_t)PATCH_CELLS; ++c) {
        const size_t ic = (size_t)p * PATCH_CELLS + c;
        const size_t bc = (size_t)slot * PATCH_CELLS + c;
        const uint8_t status = o.status[bc];
        const bool old_none = (status & BAND_E_NONE) != 0;
        if (with_e && (status & BAND_ABSORB) && !old_none && v.e[ic] != ENERGY_NONE) {
            if (status & BAND_ABSORB_FIXED) {
                const int64_t d = o.absorb_e[bc];
                v.e[ic] = wrap_add(v.e[ic], d);
                added = i128_add(added, i128_from_i64(d));
            } else {
                v.e[ic] = ENERGY_NONE;
            }
        }
        if (status & BAND_MATCH) {
            v.a[ic] += o.change[((size_t)slot * 2 + 1) * PATCH_CELLS + c];
            if (with_e && !old_none && v.e[ic] != ENERGY_NONE) {
                int64_t d = 0;
                if (energy_to_fix(o.change[((size_t)slot * 2) * PATCH_CELLS + c], d)) {
                    v.e[ic] = wrap_add(v.e[ic], d);
                    added = i128_add(added, i128_from_i64(d));
                } else {
                    v.e[ic] = ENERGY_NONE;
                }
            }
        }
    }
    i128_accumulate(o.band_energy + 2 * slot, added);
}

// --------------------------------------------------------------------- matched integrals

// scratch = integral for cell c of band patch slot.
LBM_HD LBM_INLINE void pml_copy(const lbm_comp_open_view& o, uint64_t slot, uint32_t c) {
    const size_t at = pml_at((int64_t)slot, c, 0, 0);
    for (int i = 0; i < LBM_COMP_PML_VALUES; ++i) o.scratch[at + i] = o.integral[at + i];
}

// Transport of the integrals of axis a along b with the target velocity (Lax-Wendroff);
// upstream beyond an open face nothing comes in. Reads scratch.
LBM_HD LBM_INLINE void pml_advect(const View& v, const lbm_comp_open_params& op,
                                  const lbm_comp_open_view& o, uint64_t slot, uint32_t c, int a,
                                  int b) {
    const CellRef x{o.band[slot], c};
    if (match_sigma(o, x, a) == 0.0) return;
    const double vel = op.match_target[1 + b];
    const uint32_t touch = o.band_touch[slot];
    const Nb np = band_along(v, op, x, touch, b, 1);
    const Nb nm = band_along(v, op, x, touch, b, -1);
    const bool zero_p = vel < 0.0 && np.kind == ALONG_NOTHING;
    const bool zero_m = vel > 0.0 && nm.kind == ALONG_NOTHING;
    for (int k = 0; k < 5; ++k) {
        const double parity = k == 1 + b ? -1.0 : 1.0;
        const double own = o.scratch[pml_at((int64_t)slot, c, a, k)];
        auto get = [&](const Nb& nb) {
            if (nb.kind == ALONG_CELL) return pml_value(o, o.scratch, nb.r, a, k);
            if (nb.kind == ALONG_MIRROR) return parity * own;
            return own;
        };
        const double pv = zero_p ? 0.0 : get(np);
        const double mv = zero_m ? 0.0 : get(nm);
        o.integral[pml_at((int64_t)slot, c, a, k)] =
            own - 0.5 * vel * (pv - mv) + 0.5 * vel * vel * (pv - 2.0 * own + mv);
    }
}

// Smoothing along the normal of each band of the cell. Reads scratch.
LBM_HD LBM_INLINE void pml_smooth(const View& v, const lbm_comp_open_params& op,
                                  const lbm_comp_open_view& o, uint64_t slot, uint32_t c) {
    const CellRef x{o.band[slot], c};
    const uint32_t touch = o.band_touch[slot];
    for (int a = 0; a < 3; ++a) {
        if (match_sigma(o, x, a) == 0.0) continue;
        Nb side[2] = {band_along(v, op, x, touch, a, 1), band_along(v, op, x, touch, a, -1)};
        for (int s = 0; s < 2; ++s) {
            if (side[s].kind == ALONG_CELL && match_sigma(o, side[s].r, a) == 0.0) {
                side[s].kind = ALONG_NOTHING;
            }
        }
        for (int k = 0; k < 5; ++k) {
            const double parity = k == 1 + a ? -1.0 : 1.0;
            const double own = o.scratch[pml_at((int64_t)slot, c, a, k)];
            double g[2];
            for (int s = 0; s < 2; ++s) {
                g[s] = side[s].kind == ALONG_CELL ? pml_value(o, o.scratch, side[s].r, a, k)
                       : side[s].kind == ALONG_MIRROR ? parity * own
                                                      : own;
            }
            o.integral[pml_at((int64_t)slot, c, a, k)] = own + PML_SMOOTH * (g[0] - 2.0 * own + g[1]);
        }
    }
}

// Second difference along b of component k of axis a of `field` at x
// (CompSim::pml_second_difference).
LBM_HD LBM_INLINE double pml_second(const View& v, const lbm_comp_open_params& op,
                                    const lbm_comp_open_view& o, const double* field, CellRef x,
                                    uint64_t slot, uint32_t touch, int a, int b, int k) {
    const double own = field[pml_at((int64_t)slot, x.c, a, k)];
    const double parity = k == 1 + b ? -1.0 : 1.0;
    double g[2];
    for (int s = 0; s < 2; ++s) {
        const Nb nb = band_along(v, op, x, touch, b, s == 0 ? 1 : -1);
        if (nb.kind == ALONG_CELL && match_sigma(o, nb.r, a) != 0.0) {
            g[s] = pml_value(o, field, nb.r, a, k);
        } else if (nb.kind == ALONG_MIRROR) {
            g[s] = parity * own;
        } else {
            g[s] = own;
        }
    }
    return g[0] - 2.0 * own + g[1];
}

// aux = second difference along b of the integrals (the bands of the other axes).
LBM_HD LBM_INLINE void pml_d2(const View& v, const lbm_comp_open_params& op,
                              const lbm_comp_open_view& o, uint64_t slot, uint32_t c, int b) {
    const CellRef x{o.band[slot], c};
    const uint32_t touch = o.band_touch[slot];
    for (int a = 0; a < 3; ++a) {
        if (a == b || match_sigma(o, x, a) == 0.0) continue;
        for (int k = 0; k < 5; ++k) {
            o.aux[pml_at((int64_t)slot, c, a, k)] =
                pml_second(v, op, o, o.integral, x, slot, touch, a, b, k);
        }
    }
}

// integral -= filter * second difference of aux along b: the fourth difference.
LBM_HD LBM_INLINE void pml_filter(const View& v, const lbm_comp_open_params& op,
                                  const lbm_comp_open_view& o, uint64_t slot, uint32_t c, int b) {
    const CellRef x{o.band[slot], c};
    const uint32_t touch = o.band_touch[slot];
    for (int a = 0; a < 3; ++a) {
        if (a == b || match_sigma(o, x, a) == 0.0) continue;
        for (int k = 0; k < 5; ++k) {
            o.integral[pml_at((int64_t)slot, c, a, k)] -=
                PML_FILTER * pml_second(v, op, o, o.aux, x, slot, touch, a, b, k);
        }
    }
}

// Leak, then this step's deviation added.
LBM_HD LBM_INLINE void pml_leak(const View& v, const lbm_comp_open_params& op,
                                const lbm_comp_open_view& o, uint64_t slot, uint32_t c) {
    const CellRef x{o.band[slot], c};
    const double* tm = op.match_target;
    const double p_t = tm[0] * tm[4] * (1.0 / 3.0);
    double q[5];
    deviation(v, tm, p_t, x, q);
    const double keep = 1.0 - PML_LEAK;
    for (int a = 0; a < 3; ++a) {
        if (match_sigma(o, x, a) == 0.0) continue;
        for (int k = 0; k < 5; ++k) {
            const size_t at = pml_at((int64_t)slot, c, a, k);
            o.integral[at] = keep * o.integral[at] + q[k];
        }
    }
}

} // namespace comp
} // namespace lbm
