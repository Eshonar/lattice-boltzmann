// The three passes of one step of the compressible model on a single level of fluid patches
// (docs/spec/compressible.md section 8 and 6.4), per cell. The CPU loops call these, and so
// does each GPU thread. They follow lbm_comp::CompSim::step operation by operation:
//
//   macro_cell    density, velocity, theta and A into M; A and E synchronised (spec 6.4);
//                 with the Spalart-Allmaras model the copy of nu~ into M;
//   collide_cell  gradients, sensor, blend factor and defect source from M, collision, push of
//                 the 27 post-collision values into F_dst, the new A (semi-Lagrangian step
//                 with conduction and dissipation); with the model its eddy viscosity in the
//                 collision and the new nu~ (docs/spec/turbulence.md 9.3);
//   flux_cell     the total-energy fluxes through the cell's +x, +y, +z faces into the flux
//                 buffer (spec 6.4, 13.4): every face is computed once;
//   energy_cell   E minus the fluxes through the cell's six faces (the work of the body force
//                 joined E in the collision pass, docs/spec/force.md 2.3, F-D1).
//
// Populations lie in one of the layouts of lbm_comp_layout (lbm_comp.h): two buffers, or one
// buffer in the AA pattern with the parity of the step. The layout is a template parameter
// L of the functions that touch F; pre_at and post_at give the element of a pre-collision
// value and of a post-collision value. Every value of F that a pass reads belongs to a fluid
// cell of this step (or to a wall cell whose values the wall stage wrote).
//
// Cells whose bit is set in the wall mask are skipped by the pass loops (CPU and GPU), not
// by the functions here: the wall stage may call these functions for its own cells. It
// writes the flux buffer entries of its cells (their +axis faces) between the flux pass and
// the energy pass, and reads the entries of the ordinary cells next to them.
//
// Every read reaches at most two cells away on each axis; patches are 4 cells wide, so the
// neighbour table of the cell's own patch covers it.
#pragma once

#include "comp.h"
#include "sa.h"
#include "sst.h"
#include "storage.h"

namespace lbm {
namespace comp {

// Buffers of one compressible level. Device pointers on the GPU.
struct View {
    const void* f_src;
    void* f_dst;
    double* m;     // [P][8][64]
    double* a;     // [P][64]
    int64_t* e;    // [P][64]
    int64_t* flux; // [P][3][64]
    const nbr_t* nbr; // [P][27]
    const uint64_t* wall_mask; // [P] or null
    // LBM_STORAGE_INT64: the range record, one word the passes OR their bits into
    // (compressible.md 17.8); null records nothing. The fp64 passes do not touch it.
    uint32_t* range = nullptr;
    // [P][3]: patch coordinates at the level in the frame of the body force (docs/spec/
    // force.md 2.4, F-D2); read only with LBM_FORCE_FIELD, may be null otherwise.
    const int32_t* origin = nullptr;
    // The Spalart-Allmaras model (docs/spec/turbulence.md 9.1), read only with prm.sa != 0:
    // nu~ [P][64] in the lattice units of level 0 and the wall distance [P][64] in cells.
    double* nt = nullptr;
    const float* dist = nullptr;
    // The k-omega SST model (turbulence.md 14.8), read only with sst_on(prm): omega
    // and S F2 [P][2][64], and their copies of the step, omega and the eddy viscosity,
    // [P][2][64]; nt holds k. All in the lattice units of level 0.
    double* sst = nullptr;
    double* mt = nullptr;
};

// True when the wall stage takes cell c of patch p: the passes skip it.
LBM_HD LBM_INLINE bool wall_cell(const View& v, patch_t p, uint32_t c) {
    return v.wall_mask != nullptr && ((v.wall_mask[p] >> c) & 1u) != 0;
}

struct CellRef {
    patch_t p;
    uint32_t c;
};

// The cell at offset (dx, dy, dz) from cell c of patch p, each offset in -4..4.
LBM_HD LBM_INLINE CellRef cell_at(const View& v, patch_t p, uint32_t c, int dx, int dy, int dz) {
    const int x = (int)(c & 3u) + dx;
    const int y = (int)((c >> 2) & 3u) + dy;
    const int z = (int)(c >> 4) + dz;
    const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    CellRef r;
    r.p = (patch_t)v.nbr[(size_t)p * NBR + slot];
    r.c = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
    return r;
}

LBM_HD LBM_INLINE CellRef shifted(const View& v, CellRef r, const int* d) {
    return cell_at(v, r.p, r.c, d[0], d[1], d[2]);
}

// The neighbour of r at distance `dir` along `axis`.
LBM_HD LBM_INLINE CellRef along(const View& v, CellRef r, int axis, int dir) {
    return cell_at(v, r.p, r.c, axis == 0 ? dir : 0, axis == 1 ? dir : 0, axis == 2 ? dir : 0);
}

// The centre of cell r in level-0 cells (docs/spec/force.md 2.4, F-D2): from the patch
// origin and the cell width of the level with LBM_FORCE_FIELD, zero otherwise (not read then).
LBM_HD LBM_INLINE void centre_of(const View& v, const lbm_comp_params& prm, CellRef r,
                                 double* x) {
    if ((prm.force.kind & LBM_FORCE_FIELD) != 0 && v.origin != nullptr) {
        force::centre(prm.force, v.origin + 3 * (size_t)r.p, r.c, x);
    } else {
        x[0] = 0.0;
        x[1] = 0.0;
        x[2] = 0.0;
    }
}

LBM_HD LBM_INLINE double mval(const View& v, CellRef r, int k) {
    return v.m[(size_t)r.p * MC_PER_PATCH + (size_t)k * PATCH_CELLS + r.c];
}

// Stored values of a cell.
struct Mac {
    double drho;
    double u[3];
    double theta;
    double a;
    double rpow; // rho^(gamma - 1)
};

LBM_HD LBM_INLINE Mac load_mac(const View& v, CellRef r) {
    const double* m = v.m + (size_t)r.p * MC_PER_PATCH + r.c;
    Mac s;
    s.drho = m[0];
    s.u[0] = m[PATCH_CELLS];
    s.u[1] = m[2 * PATCH_CELLS];
    s.u[2] = m[3 * PATCH_CELLS];
    s.theta = m[4 * PATCH_CELLS];
    s.a = m[5 * PATCH_CELLS];
    s.rpow = m[6 * PATCH_CELLS];
    return s;
}

LBM_HD LBM_INLINE void load_velocity(const View& v, CellRef r, double* u) {
    u[0] = mval(v, r, 1);
    u[1] = mval(v, r, 2);
    u[2] = mval(v, r, 3);
}

// ==================== k-omega SST: begin (turbulence.md 14.8)
// What the cells around read of a cell of the k-omega SST model during a step: k is the eighth
// value of M, omega and the eddy viscosity are in mt. sa_scale is a power of two wherever levels
// differ, so a value scaled to the level's units has the digits of the stored one.

LBM_HD LBM_INLINE double mt_val(const View& v, CellRef r, int k) {
    return v.mt[(size_t)r.p * MT_PER_PATCH + (size_t)k * PATCH_CELLS + r.c];
}

// A stored rate (omega, S F2) times this is the rate of the level.
LBM_HD LBM_INLINE double sst_rate_unit(const lbm_comp_params& prm) { return 1.0 / prm.sa_scale; }

// k, omega and the eddy viscosity of cell r before the step, lattice units of the level.
LBM_HD LBM_INLINE double sst_k(const View& v, CellRef r) { return mval(v, r, MC_NT); }
LBM_HD LBM_INLINE double sst_omega(const View& v, const lbm_comp_params& prm, CellRef r) {
    return mt_val(v, r, MT_OMEGA) * sst_rate_unit(prm);
}
LBM_HD LBM_INLINE double sst_nut(const View& v, const lbm_comp_params& prm, CellRef r) {
    return prm.sa_scale * mt_val(v, r, MT_NUT);
}

// The copies of cell c of patch p for the step: omega, and the eddy viscosity from k, omega and
// S F2 of the step before (spec 14.4, T-D11), all three in the stored units.
LBM_HD LBM_INLINE void sst_copy(const View& v, patch_t p, uint32_t c) {
    const double* s = v.sst + (size_t)p * MT_PER_PATCH + c;
    double* m = v.mt + (size_t)p * MT_PER_PATCH + c;
    m[(size_t)MT_OMEGA * PATCH_CELLS] = s[(size_t)SST_OMEGA * PATCH_CELLS];
    m[(size_t)MT_NUT * PATCH_CELLS] =
        sst::eddy_viscosity(v.nt[(size_t)p * PATCH_CELLS + c], s[(size_t)SST_OMEGA * PATCH_CELLS],
                            s[(size_t)SST_SF * PATCH_CELLS]);
}
// ==================== k-omega SST: end

// Layouts of lbm_comp_layout.
constexpr int LAYOUT_TWO = LBM_COMP_LAYOUT_TWO;
constexpr int LAYOUT_AA_EVEN = LBM_COMP_LAYOUT_AA_EVEN;
constexpr int LAYOUT_AA_ODD = LBM_COMP_LAYOUT_AA_ODD;

LBM_HD LBM_INLINE size_t f_elem(CellRef r, int q) {
    return ((size_t)r.p * Q + (size_t)q) * PATCH_CELLS + r.c;
}

// Element of F_src that holds the pre-collision value of direction q of cell r.
template <int L>
LBM_HD LBM_INLINE size_t pre_at(const View& v, CellRef r, int q) {
    if constexpr (L == LAYOUT_AA_ODD) {
        const CellRef s = cell_at(v, r.p, r.c, -dir_cx(q), -dir_cy(q), -dir_cz(q));
        return f_elem(s, Q - 1 - q);
    } else {
        return f_elem(r, q);
    }
}

// Element of F_dst that receives the post-collision value of direction q of cell r.
template <int L>
LBM_HD LBM_INLINE size_t post_at(const View& v, CellRef r, int q) {
    if constexpr (L == LAYOUT_AA_EVEN) {
        return f_elem(r, Q - 1 - q);
    } else {
        return f_elem(cell_at(v, r.p, r.c, dir_cx(q), dir_cy(q), dir_cz(q)), q);
    }
}

template <int L, class S>
LBM_HD LBM_INLINE void load_f(const View& v, const S& st, CellRef r, double* f) {
    for (int q = 0; q < Q; ++q) f[q] = st.load(v.f_src, pre_at<L>(v, r, q));
}

// --------------------------------------------------------------------- macroscopic pass

// M of the cell from its populations and stored A and E (lbm_comp::CompSim::select): the
// temperature from E where E is valid and E - rho |u|^2 / 2 > 0 (A rewritten from it), else
// from A (E rewritten from it). With `sync` the rewritten A and E are stored.
template <int L, class S>
LBM_HD LBM_INLINE void macro_cell(const View& v, const S& st, const lbm_comp_params& prm,
                                  patch_t p, uint32_t c, bool sync) {
    const CellRef self{p, c};
    double f[Q];
    load_f<L>(v, st, self, f);
    double drho, j[3];
    mass_and_momentum(f, drho, j);
    const double rho = 1.0 + drho;
    // E pairs with the stored velocity w = j / rho, M takes u = kick(w) (force.md 2.1, 2.3)
    double vk[3], u[3], x[3];
    raw_velocity(j, rho, vk);
    centre_of(v, prm, self, x);
    kick_velocity(prm, x, vk, u);
    const size_t ic = (size_t)p * PATCH_CELLS + c;
    // rho^(gamma - 1) once; theta_of and entropy_of with it give the same bits
    const double rpow = prm.gamma == 1.0 ? 1.0 : rho_pow(rho, prm);
    double theta = 0.0, a = 0.0;
    int64_t e = ENERGY_NONE;
    bool from_e = false;
    if (dual(prm) && v.e[ic] != ENERGY_NONE) {
        e = v.e[ic];
        const double rho_e = energy_to_f64(e) - kinetic_energy(rho, vk);
        if (rho_e > 0.0) {
            theta = theta_from_internal(rho, rho_e, prm.gamma);
            a = prm.gamma == 1.0 ? theta : theta / rpow;
            from_e = true;
        }
    }
    if (!from_e) {
        a = v.a[ic];
        theta = prm.gamma == 1.0 ? a : a * rpow;
        e = ENERGY_NONE;
        if (dual(prm)) {
            int64_t fixed;
            if (energy_to_fix(internal_energy(rho, theta, prm.gamma) + kinetic_energy(rho, vk),
                              fixed)) {
                e = fixed;
            }
        }
    }
    double* m = v.m + (size_t)p * MC_PER_PATCH + c;
    m[0] = drho;
    m[PATCH_CELLS] = u[0];
    m[2 * PATCH_CELLS] = u[1];
    m[3 * PATCH_CELLS] = u[2];
    m[4 * PATCH_CELLS] = theta;
    m[5 * PATCH_CELLS] = a;
    m[6 * PATCH_CELLS] = rpow;
    // nu~ of the step: the cells around read it from M while the collision pass writes nt.
    // 0 without the model: the pass writes every value of M
    m[(size_t)MC_NT * PATCH_CELLS] = prm.sa != LBM_COMP_SA_OFF ? v.nt[ic] : 0.0;
    if (sst_on(prm)) sst_copy(v, p, c);
    if (sync) {
        v.a[ic] = a;
        v.e[ic] = e;
    }
}

// --------------------------------------------------------------------- collision pass

// Velocity and density gradients by central differences: G[3 a + b] = d u_b / d x_a.
LBM_HD LBM_INLINE void gradients(const View& v, CellRef r, double* G, double* grho) {
    for (int axis = 0; axis < 3; ++axis) {
        const CellRef mi = along(v, r, axis, -1);
        const CellRef pl = along(v, r, axis, 1);
        for (int b = 0; b < 3; ++b) {
            G[3 * axis + b] = (mval(v, pl, 1 + b) - mval(v, mi, 1 + b)) * 0.5;
        }
        grho[axis] = (mval(v, pl, MC_DRHO) - mval(v, mi, MC_DRHO)) * 0.5;
    }
}

// Gamma_a of a cell: rho u_a (1 - theta), with cubic_fd also - rho u_a^3.
LBM_HD LBM_INLINE double defect_flux(const View& v, CellRef r, int axis,
                                     const lbm_comp_params& prm) {
    const double rho = 1.0 + mval(v, r, MC_DRHO);
    const double u = mval(v, r, 1 + axis);
    double g = 1.0 - mval(v, r, MC_THETA);
    if (has(prm, LBM_COMP_CUBIC_FD)) g = g - u * u;
    return rho * u * g;
}

// Defect source S_a = d_a Gamma_a (spec 4.2).
LBM_HD LBM_INLINE void defect_source(const View& v, CellRef r, const Mac& m,
                                     const lbm_comp_params& prm, double* s) {
    s[0] = 0.0;
    s[1] = 0.0;
    s[2] = 0.0;
    const bool thermal = has(prm, LBM_COMP_CUBIC_FD) || prm.gamma != 1.0;
    if (prm.defect == LBM_COMP_DEFECT_OFF || !thermal) return;
    const double speed = sqrt(m.u[0] * m.u[0] + m.u[1] * m.u[1] + m.u[2] * m.u[2]);
    double beta = 0.0;
    if (prm.defect == LBM_COMP_DEFECT_CHARACTERISTIC) {
        const double mach = speed / sound_speed(m.theta, prm.gamma);
        const double lo = prm.upwind_lo, hi = prm.upwind_hi;
        if (hi > lo) {
            // 0 up to lo without the division
            if (mach > lo) beta = clamp01((mach - lo) / (hi - lo));
        } else if (mach >= lo) {
            beta = 1.0;
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        const double gm = defect_flux(v, along(v, r, axis, -1), axis, prm);
        const double g0 = defect_flux(v, r, axis, prm);
        const double gp = defect_flux(v, along(v, r, axis, 1), axis, prm);
        const double central = (gp - gm) * 0.5;
        const double u = m.u[axis];
        if (prm.defect == LBM_COMP_DEFECT_CENTRAL) {
            s[axis] = central;
        } else if (prm.defect == LBM_COMP_DEFECT_UPWIND) {
            s[axis] = u >= 0.0 ? g0 - gm : gp - g0;
        } else if (beta > 0.0 && speed > 0.0) {
            s[axis] = central - beta * (u / speed) * (gp - 2.0 * g0 + gm) * 0.5;
        } else {
            s[axis] = central;
        }
    }
}

// Interpolation stencil of the semi-Lagrangian step along one axis: nodes i0 - 1 .. i0 + 2
// with cubic Lagrange weights, the departure clipped to the bracket [-1, 1].
struct Stencil1 {
    int i0;
    double w[4];
};

LBM_HD LBM_INLINE Stencil1 axis_stencil(double d) {
    double i0 = floor(d);
    double t = d - i0;
    if (i0 < -1.0) {
        i0 = -1.0;
        t = 0.0;
    } else if (i0 > 0.0) {
        i0 = 0.0;
        t = 1.0;
    }
    Stencil1 s;
    s.i0 = i0 == i0 ? (int)i0 : 0; // NaN becomes 0, as Rust's `as i32`
    s.w[0] = -t * (t - 1.0) * (t - 2.0) / 6.0;
    s.w[1] = (t + 1.0) * (t - 1.0) * (t - 2.0) * 0.5;
    s.w[2] = -(t + 1.0) * t * (t - 2.0) * 0.5;
    s.w[3] = (t + 1.0) * t * (t - 1.0) / 6.0;
    return s;
}

// The molecular dynamic viscosity of a cell from M. A constant one reads nothing.
LBM_HD LBM_INLINE double mu_at(const View& v, const lbm_comp_params& prm, CellRef r) {
    if (prm.visc == LBM_COMP_VISC_DYNAMIC) return prm.nu;
    return dynamic_viscosity(prm, 1.0 + mval(v, r, MC_DRHO), mval(v, r, MC_THETA));
}

// The dynamic viscosity of a cell and of the cells beside it, as the collision pass asks for
// it: computed where it is used.
struct MuHere {
    LBM_HD LBM_INLINE double self(const View& v, const lbm_comp_params& prm, CellRef r) const {
        return mu_at(v, prm, r);
    }
    LBM_HD LBM_INLINE double beside(const View& v, const lbm_comp_params& prm, CellRef,
                                    CellRef n, int, int) const {
        return mu_at(v, prm, n);
    }
};

// The same values computed once for all cells of a patch: on a GPU seven evaluations of
// Sutherland's law a cell become two and a half (docs/spec/load_queue.md Q-D20). Cells 0 .. 63
// of the patch, then the 6 x 16 cells beside its faces. The other laws cost less than the table.
struct MuOfPatch {
    static constexpr int SHELL = 6 * 16;
    static constexpr int CELLS = PATCH_CELLS + SHELL;
    const double* mu; // [CELLS], filled only where needed()

    static LBM_HD LBM_INLINE bool needed(const lbm_comp_params& prm) {
        return prm.visc == LBM_COMP_VISC_SUTHERLAND;
    }
    // The place of the cell beside cell c along `axis` (dir = -1 or 1).
    static LBM_HD LBM_INLINE int place(uint32_t c, int axis, int dir) {
        const int x[3] = {(int)(c & 3u), (int)((c >> 2) & 3u), (int)(c >> 4)};
        const int at = x[axis] + dir;
        if (at >= 0 && at < 4) return (int)c + dir * (1 << (2 * axis));
        const int i = axis == 0 ? x[1] : x[0];
        const int j = axis == 2 ? x[1] : x[2];
        return PATCH_CELLS + 16 * (2 * axis + (dir > 0 ? 1 : 0)) + i + 4 * j;
    }
    // The cell of patch p beside which shell cell k lies, and the direction to it.
    static LBM_HD LBM_INLINE uint32_t under(int k, int& axis, int& dir) {
        axis = k >> 5;
        dir = (k >> 4) & 1 ? 1 : -1;
        const uint32_t end = dir > 0 ? 3u : 0u, i = k & 3, j = (k >> 2) & 3;
        if (axis == 0) return end + 4 * i + 16 * j;
        if (axis == 1) return i + 4 * end + 16 * j;
        return i + 4 * j + 16 * end;
    }
    LBM_HD LBM_INLINE double self(const View& v, const lbm_comp_params& prm, CellRef r) const {
        return needed(prm) ? mu[r.c] : mu_at(v, prm, r);
    }
    LBM_HD LBM_INLINE double beside(const View& v, const lbm_comp_params& prm, CellRef r,
                                    CellRef n, int axis, int dir) const {
        return needed(prm) ? mu[place(r.c, axis, dir)] : mu_at(v, prm, n);
    }
};

// The entropy variable at the departure point of a cell: semi-Lagrangian advection, clipped to
// the cells around that point.
LBM_HD LBM_INLINE double entropy_advect(const View& v, CellRef r, const Mac& m, const double* G,
                                        bool has_grad, const lbm_comp_params& prm) {
    const double a0 = m.a;
    double d[3] = {-m.u[0], -m.u[1], -m.u[2]};
    if (has(prm, LBM_COMP_SECOND_ORDER) && has_grad) {
        for (int b = 0; b < 3; ++b) {
            const double adv = m.u[0] * G[b] + m.u[1] * G[3 + b] + m.u[2] * G[6 + b];
            d[b] += 0.5 * adv;
        }
    }
    const Stencil1 sx = axis_stencil(d[0]);
    const Stencil1 sy = axis_stencil(d[1]);
    const Stencil1 sz = axis_stencil(d[2]);
    double sum = 0.0;
    double lo = INFINITY, hi = -INFINITY;
    for (int kz = 0; kz < 4; ++kz) {
        for (int ky = 0; ky < 4; ++ky) {
            const double wyz = sy.w[ky] * sz.w[kz];
            for (int kx = 0; kx < 4; ++kx) {
                const CellRef n =
                    cell_at(v, r.p, r.c, sx.i0 - 1 + kx, sy.i0 - 1 + ky, sz.i0 - 1 + kz);
                const double aj = mval(v, n, MC_A);
                sum += sx.w[kx] * wyz * (aj - a0);
                const bool inner = (kx == 1 || kx == 2) && (ky == 1 || ky == 2) &&
                                   (kz == 1 || kz == 2);
                if (inner) {
                    lo = fmin(lo, aj);
                    hi = fmax(hi, aj);
                }
            }
        }
    }
    double a = a0 + sum;
    if (has(prm, LBM_COMP_CLIP) && lo <= hi) {
        if (a < lo) a = lo;
        if (a > hi) a = hi;
    }
    return a;
}

// What conduction and dissipation add to the entropy variable of a cell with gradients in the
// step whose collision had the eddy viscosity nu_t and the bulk viscosity zeta.
template <class N>
LBM_HD LBM_INLINE double entropy_heat(const View& v, CellRef r, const Mac& m, const double* G,
                                      double nu_t, double zeta, const lbm_comp_params& prm,
                                      const N& visc) {
    const double rho = 1.0 + m.drho;
    const double theta = m.theta;
    const double gamma = prm.gamma;
    const double inv_pr = 1.0 / prm.prandtl;
    const double mu = visc.self(v, prm, r);
    const double mu_t = rho * nu_t;
    const double kappa_t = mu_t / prm.prandtl_t;
    const double kappa_c = mu * inv_pr + kappa_t;
    double cond = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
        for (int dir = -1; dir <= 1; dir += 2) {
            const CellRef n = along(v, r, axis, dir);
            const double kj = visc.beside(v, prm, r, n, axis, dir) * inv_pr + kappa_t;
            cond += 0.5 * (kappa_c + kj) * (mval(v, n, MC_THETA) - theta);
        }
    }
    const double div = G[0] + G[4] + G[8];
    double ss = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            const double s = 0.5 * (G[3 * i + k] + G[3 * k + i]);
            ss += s * s;
        }
    }
    const double phi =
        2.0 * (mu + mu_t) * (ss - div * div * (1.0 / 3.0)) + rho * zeta * div * div;
    return m.a / (rho * theta) * (gamma * cond + 3.0 * (gamma - 1.0) * phi);
}

// The new entropy variable of a cell (lbm_comp::CompSim::entropy_step).
template <class N = MuHere>
LBM_HD LBM_INLINE double entropy_step(const View& v, CellRef r, const Mac& m, const double* G,
                                      bool has_grad, const lbm_comp_collision& col,
                                      const lbm_comp_params& prm, const N& visc = N{}) {
    double a = entropy_advect(v, r, m, G, has_grad, prm);
    if (has(prm, LBM_COMP_HEAT) && has_grad) {
        a += entropy_heat(v, r, m, G, col.nu_t, col.zeta, prm, visc);
    }
    return a;
}

// The fp64 inputs of the collision of a cell besides its populations: the gradients (zero
// without has_grad), and the temperature, viscosity, defect source, sensor viscosity and blend
// factor in `ex`.
template <class N = MuHere>
LBM_HD LBM_INLINE void cell_inputs(const View& v, CellRef self, const Mac& m,
                                   const lbm_comp_params& prm, bool has_grad, double* G,
                                   double* grho, lbm_comp_extras& ex, const N& visc = N{}) {
    const double rho = 1.0 + m.drho;
    const double theta = m.theta;
    for (int i = 0; i < 9; ++i) G[i] = 0.0;
    for (int i = 0; i < 3; ++i) grho[i] = 0.0;
    double psi = 0.0, zeta_a = 0.0;
    if (has_grad) {
        gradients(v, self, G, grho);
        sensor_of(G, theta, prm, psi, zeta_a);
    }
    double sigma = prm.sigma;
    if (has(prm, LBM_COMP_SCHEDULE)) {
        const double speed = sqrt(m.u[0] * m.u[0] + m.u[1] * m.u[1] + m.u[2] * m.u[2]);
        sigma = fmin(sigma, schedule_at(prm, speed / sound_speed(theta, prm.gamma)));
    }
    if (psi > 0.0) sigma -= (sigma - prm.sigma_shock) * psi;
    // under the wall columns the stress comes from the velocity gradient alone: the columns give
    // the cells their velocity, and a stress left over from the velocity before would carry
    // momentum out of them (docs/spec/wall_column.md)
    if (prm.sigma_dist > 0.0 &&
        (double)v.dist[(size_t)self.p * PATCH_CELLS + self.c] < prm.sigma_dist) {
        sigma = 0.0;
    }
    ex.theta = theta;
    ex.nu = prm.visc == LBM_COMP_VISC_KINEMATIC ? prm.nu : visc.self(v, prm, self) / rho;
    ex.source[0] = 0.0;
    ex.source[1] = 0.0;
    ex.source[2] = 0.0;
    if (has_grad) defect_source(v, self, m, prm, ex.source);
    ex.zeta_a = zeta_a;
    ex.sigma = sigma;
}

// ------------------------------------------------ Spalart-Allmaras model (turbulence.md 9.3)
//
// The functions follow lbm_wall::sim::WallSim::sa_node_with (crates/lbm-wall/src/sim.rs)
// operation by operation. nu~ of the step is read from M (MC_NT, the copy of the macroscopic
// pass) and scaled to the lattice units of the level.

// nu~ of cell r before the step, lattice units of the level.
LBM_HD LBM_INLINE double sa_value(const View& v, const lbm_comp_params& prm, CellRef r) {
    return prm.sa_scale * mval(v, r, MC_NT);
}

// Eddy viscosity of the model in a cell without a wall function, from M: nu~ f_v1(nu~ / nu)
// with the molecular viscosity of the cell, as its collision takes it.
LBM_HD LBM_INLINE double sa_eddy(const View& v, const lbm_comp_params& prm, CellRef r) {
    const double rho = 1.0 + mval(v, r, MC_DRHO);
    const double nu = kinematic_viscosity(prm, rho, mval(v, r, MC_THETA));
    return sa::eddy_viscosity(sa_value(v, prm, r), nu);
}

// floor(d) limited to -1..0 (Rust's `(d.floor() as i32).clamp(-1, 0)`, NaN gives 0).
LBM_HD LBM_INLINE int sa_cell_below(double d) {
    const double f = floor(d);
    if (!(f == f)) return 0;
    if (f < -1.0) return -1;
    if (f > 0.0) return 0;
    return (int)f;
}

// nu~ at the departure point `dep` of cell r by cubic interpolation over 4^3 cells, bound by
// the 2^3 cells around the point (class cubic: every cell of the 5^3 around r is a full cell).
LBM_HD LBM_INLINE double sa_advect_cubic(const View& v, const lbm_comp_params& prm, CellRef r,
                                         const double* dep, double x) {
    const Stencil1 sx = axis_stencil(dep[0]);
    const Stencil1 sy = axis_stencil(dep[1]);
    const Stencil1 sz = axis_stencil(dep[2]);
    double acc = 0.0;
    double lo = INFINITY, hi = -INFINITY;
    for (int kz = 0; kz < 4; ++kz) {
        for (int ky = 0; ky < 4; ++ky) {
            const double wyz = sy.w[ky] * sz.w[kz];
            for (int kx = 0; kx < 4; ++kx) {
                const CellRef n =
                    cell_at(v, r.p, r.c, sx.i0 - 1 + kx, sy.i0 - 1 + ky, sz.i0 - 1 + kz);
                const double vj = sa_value(v, prm, n);
                acc += sx.w[kx] * wyz * (vj - x);
                const bool inner = (kx == 1 || kx == 2) && (ky == 1 || ky == 2) &&
                                   (kz == 1 || kz == 2);
                if (inner) {
                    // comparisons, not fmin and fmax: the same zero on every machine
                    if (vj < lo) lo = vj;
                    if (vj > hi) hi = vj;
                }
            }
        }
    }
    double a = x + acc;
    if (lo <= hi) {
        if (a < lo) a = lo;
        if (a > hi) a = hi;
    }
    return a;
}

// nu~ at the departure point by quadratic interpolation over the 3^3 values
// val[(dx + 1) + 3 (dy + 1) + 9 (dz + 1)] around a cell, bound by the 2^3 values around the
// point (classes quadratic and near).
LBM_HD LBM_INLINE double sa_advect_quadratic(const double* val, const double* dep, double x) {
    double w[3][3];
    for (int a = 0; a < 3; ++a) sa::quadratic_weights(dep[a], w[a]);
    double acc = 0.0;
    for (int kz = 0; kz < 3; ++kz) {
        for (int ky = 0; ky < 3; ++ky) {
            const double wyz = w[1][ky] * w[2][kz];
            for (int kx = 0; kx < 3; ++kx) {
                acc += w[0][kx] * wyz * (val[kx + 3 * ky + 9 * kz] - x);
            }
        }
    }
    const int i0[3] = {sa_cell_below(dep[0]), sa_cell_below(dep[1]), sa_cell_below(dep[2])};
    double lo = INFINITY, hi = -INFINITY;
    for (int kz = 0; kz < 2; ++kz) {
        for (int ky = 0; ky < 2; ++ky) {
            for (int kx = 0; kx < 2; ++kx) {
                const double vj =
                    val[(i0[0] + kx + 1) + 3 * (i0[1] + ky + 1) + 9 * (i0[2] + kz + 1)];
                if (vj < lo) lo = vj;
                if (vj > hi) hi = vj;
            }
        }
    }
    double a = x + acc;
    if (lo <= hi) {
        if (a < lo) a = lo;
        if (a > hi) a = hi;
    }
    return a;
}

// The six axis neighbours -x, +x, -y, +y, -z, +z out of the 3^3 values of sa_advect_quadratic.
LBM_HD LBM_INLINE void sa_six(const double* val, double* nb) {
    nb[0] = val[12];
    nb[1] = val[14];
    nb[2] = val[10];
    nb[3] = val[16];
    nb[4] = val[4];
    nb[5] = val[22];
}

// First-order upwind value from the six neighbour values nb (class upwind; a wall face
// passes x).
LBM_HD LBM_INLINE double sa_advect_upwind(const double* nb, const double* u, double x) {
    double a = x;
    for (int k = 0; k < 3; ++k) {
        const double up = nb[2 * k + (u[k] > 0.0 ? 0 : 1)];
        a -= fabs(u[k]) * (x - up);
    }
    return a;
}

// Wall distance of cell r in cells of the level.
LBM_HD LBM_INLINE double sa_distance(const View& v, CellRef r) {
    return (double)v.dist[(size_t)r.p * PATCH_CELLS + r.c];
}

// Twice the gradient of the wall distance in cell r, from the distances of its own patch: the
// cells on both sides, at the edge of the patch the cell itself in place of the one beyond it
// (the distances of another patch may not be on the device; lbm_wall::sa::patch_difference).
LBM_HD LBM_INLINE void sa_wall_normal(const View& v, CellRef r, double* n) {
    const float* d = v.dist + (size_t)r.p * PATCH_CELLS;
    for (int a = 0; a < 3; ++a) {
        const uint32_t s = 1u << (2 * a);
        const uint32_t i = (r.c >> (2 * a)) & 3u;
        const double lo = (double)d[i > 0 ? r.c - s : r.c];
        const double hi = (double)d[i < 3 ? r.c + s : r.c];
        n[a] = (i == 0 || i == 3 ? 2.0 : 1.0) * (hi - lo);
    }
}

// Length of the model in cell r, which has no wall node (spec 3.2): the wall distance, and with
// LBM_COMP_SA_DDES that of DDES with the aligned shielding. x is nu~ before the step, u, G and
// nu are those of the cell's collision (WallSim::sa_model_eddy, sa_node_with).
LBM_HD LBM_INLINE double sa_length(const View& v, const lbm_comp_params& prm, CellRef r,
                                   const double* u, const double* G, double nu, double x) {
    const double d = sa_distance(v, r);
    if (prm.sa != LBM_COMP_SA_DDES) return d;
    double gg = 0.0;
    for (int k = 0; k < 9; ++k) gg += G[k] * G[k];
    double n[3];
    sa_wall_normal(v, r, n);
    const double c = sa::C_SHIELD * sa::flow_alignment(u, n);
    const double f_d = sa::shield(sa::eddy_viscosity(x, nu), nu, sqrt(gg), d, c);
    return sa::ddes_length(d, f_d, x / nu);
}

// The values two cells away along the axes, in the order of sa_six.
LBM_HD LBM_INLINE void sa_second(const View& v, const lbm_comp_params& prm, CellRef r,
                                 double* far) {
    for (int a = 0; a < 3; ++a) {
        far[2 * a] = sa_value(v, prm, along(v, along(v, r, a, -1), a, -1));
        far[2 * a + 1] = sa_value(v, prm, along(v, along(v, r, a, 1), a, 1));
    }
}

// The new nu~ of a cell of class cubic in the lattice units of the level from its value x of the
// step and its value at the departure point: G and `nu` (the molecular viscosity) are those of
// the cell's collision.
LBM_HD LBM_INLINE double sa_advance(const View& v, const lbm_comp_params& prm, CellRef r,
                                    const Mac& m, const double* G, double nu, double x,
                                    double advected) {
    double nb[6];
    for (int a = 0; a < 3; ++a) {
        nb[2 * a] = sa_value(v, prm, along(v, r, a, -1));
        nb[2 * a + 1] = sa_value(v, prm, along(v, r, a, 1));
    }
    double far[6];
    sa_second(v, prm, r, far);
    return sa::step(nu, x, advected, nb, sa::vorticity(G), sa_length(v, prm, r, m.u, G, nu, x),
                    far);
}

// The same with the advection in fp64.
LBM_HD LBM_INLINE double sa_step_cubic(const View& v, const lbm_comp_params& prm, CellRef r,
                                       const Mac& m, const double* G, double nu, double x) {
    double dep[3];
    sa::departure(m.u, G, dep);
    return sa_advance(v, prm, r, m, G, nu, x, sa_advect_cubic(v, prm, r, dep, x));
}

// Stores nu~ of cell r given in the lattice units of the level.
LBM_HD LBM_INLINE void sa_store(const View& v, const lbm_comp_params& prm, CellRef r,
                                double x) {
    v.nt[(size_t)r.p * PATCH_CELLS + r.c] = x / prm.sa_scale;
}

// ==================== k-omega SST: begin (turbulence.md 14.4)
//
// The functions follow lbm_wall::sim::WallSim::sst_node_with (crates/lbm-wall/src/sim/sst.rs)
// operation by operation, with k, omega and the eddy viscosity of the step from the copies of
// the macroscopic pass.

// S^2 = 2 S_ab S_ab and the divergence of the velocity from G[3 a + b] = d u_b / d x_a.
LBM_HD LBM_INLINE void sst_strain(const double* G, double& s2, double& div) {
    const double s01 = G[1] + G[3];
    const double s02 = G[2] + G[6];
    const double s12 = G[5] + G[7];
    s2 = 2.0 * (G[0] * G[0] + G[4] * G[4] + G[8] * G[8]) + (s01 * s01 + s02 * s02 + s12 * s12);
    div = G[0] + G[4] + G[8];
}

// The bounds of k and omega over the cells around a departure point, by comparisons: the same
// zero on every machine.
struct SstBound {
    double lo[2];
    double hi[2];
};

LBM_HD LBM_INLINE SstBound sst_bound() {
    SstBound b;
    b.lo[0] = INFINITY;
    b.lo[1] = INFINITY;
    b.hi[0] = -INFINITY;
    b.hi[1] = -INFINITY;
    return b;
}

LBM_HD LBM_INLINE void sst_bound_take(SstBound& b, const double* x) {
    for (int c = 0; c < 2; ++c) {
        if (x[c] < b.lo[c]) b.lo[c] = x[c];
        if (x[c] > b.hi[c]) b.hi[c] = x[c];
    }
}

// The interpolated values x held within the bounds; low takes the lower ones.
LBM_HD LBM_INLINE void sst_bound_hold(const SstBound& b, double* x, double* low) {
    for (int c = 0; c < 2; ++c) {
        if (x[c] < b.lo[c]) x[c] = b.lo[c];
        if (x[c] > b.hi[c]) x[c] = b.hi[c];
        low[c] = b.lo[c];
    }
}

// k and omega at the departure point `dep` of cell r by cubic interpolation over 4^3 cells, bound
// by the 2^3 cells around the point (class cubic). x: the two values of the cell itself.
LBM_HD LBM_INLINE void sst_advect_cubic(const View& v, const lbm_comp_params& prm, CellRef r,
                                        const double* dep, const double* x, double* advected,
                                        double* low) {
    const Stencil1 sx = axis_stencil(dep[0]);
    const Stencil1 sy = axis_stencil(dep[1]);
    const Stencil1 sz = axis_stencil(dep[2]);
    const double unit = sst_rate_unit(prm);
    double acc[2] = {0.0, 0.0};
    SstBound b = sst_bound();
    for (int kz = 0; kz < 4; ++kz) {
        for (int ky = 0; ky < 4; ++ky) {
            const double wyz = sy.w[ky] * sz.w[kz];
            for (int kx = 0; kx < 4; ++kx) {
                const CellRef n =
                    cell_at(v, r.p, r.c, sx.i0 - 1 + kx, sy.i0 - 1 + ky, sz.i0 - 1 + kz);
                const double vj[2] = {sst_k(v, n), mt_val(v, n, MT_OMEGA) * unit};
                const double wt = sx.w[kx] * wyz;
                acc[0] += wt * (vj[0] - x[0]);
                acc[1] += wt * (vj[1] - x[1]);
                const bool inner = (kx == 1 || kx == 2) && (ky == 1 || ky == 2) &&
                                   (kz == 1 || kz == 2);
                if (inner) sst_bound_take(b, vj);
            }
        }
    }
    advected[0] = x[0] + acc[0];
    advected[1] = x[1] + acc[1];
    sst_bound_hold(b, advected, low);
}

// The same by quadratic interpolation over the 3^3 values val[c][(dx + 1) + 3 (dy + 1) +
// 9 (dz + 1)] around a cell (c = 0: k, 1: omega), bound by the 2^3 values around the point
// (class quadratic).
LBM_HD LBM_INLINE void sst_advect_quadratic(const double (*val)[27], const double* dep,
                                            const double* x, double* advected, double* low) {
    double w[3][3];
    for (int a = 0; a < 3; ++a) sa::quadratic_weights(dep[a], w[a]);
    double acc[2] = {0.0, 0.0};
    for (int kz = 0; kz < 3; ++kz) {
        for (int ky = 0; ky < 3; ++ky) {
            const double wyz = w[1][ky] * w[2][kz];
            for (int kx = 0; kx < 3; ++kx) {
                const double wt = w[0][kx] * wyz;
                acc[0] += wt * (val[0][kx + 3 * ky + 9 * kz] - x[0]);
                acc[1] += wt * (val[1][kx + 3 * ky + 9 * kz] - x[1]);
            }
        }
    }
    const int i0[3] = {sa_cell_below(dep[0]), sa_cell_below(dep[1]), sa_cell_below(dep[2])};
    SstBound b = sst_bound();
    for (int kz = 0; kz < 2; ++kz) {
        for (int ky = 0; ky < 2; ++ky) {
            for (int kx = 0; kx < 2; ++kx) {
                const int at = (i0[0] + kx + 1) + 3 * (i0[1] + ky + 1) + 9 * (i0[2] + kz + 1);
                const double vj[2] = {val[0][at], val[1][at]};
                sst_bound_take(b, vj);
            }
        }
    }
    advected[0] = x[0] + acc[0];
    advected[1] = x[1] + acc[1];
    sst_bound_hold(b, advected, low);
}

// The same for a cell r whose 3^3 cells around are full cells.
LBM_HD LBM_INLINE void sst_advect_quadratic_at(const View& v, const lbm_comp_params& prm,
                                               CellRef r, const double* dep, const double* x,
                                               double* advected, double* low) {
    const double unit = sst_rate_unit(prm);
    double val[2][27];
    for (int k = 0; k < 27; ++k) {
        const CellRef n = cell_at(v, r.p, r.c, k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        val[0][k] = sst_k(v, n);
        val[1][k] = mt_val(v, n, MT_OMEGA) * unit;
    }
    sst_advect_quadratic(val, dep, x, advected, low);
}

// First-order upwind values of k and omega from the six neighbours' k6 and w6 (class upwind; a
// wall face passes the cell's own values); the lower bounds are the cell's own values.
LBM_HD LBM_INLINE void sst_advect_upwind(const double* k6, const double* w6, const double* u,
                                         const double* x, double* advected, double* low) {
    advected[0] = x[0];
    advected[1] = x[1];
    for (int a = 0; a < 3; ++a) {
        const int up = 2 * a + (u[a] > 0.0 ? 0 : 1);
        advected[0] -= fabs(u[a]) * (x[0] - k6[up]);
        advected[1] -= fabs(u[a]) * (x[1] - w6[up]);
    }
    low[0] = x[0];
    low[1] = x[1];
}

// k, omega and the eddy viscosity of the six cells `reach` cells from r along the axes, in the
// order -x, +x, -y, +y, -z, +z.
LBM_HD LBM_INLINE void sst_six(const View& v, const lbm_comp_params& prm, CellRef r, int reach,
                               double* k, double* w, double* nut) {
    const double unit = sst_rate_unit(prm);
    for (int a = 0; a < 3; ++a) {
        for (int side = 0; side < 2; ++side) {
            const int dir = side == 0 ? -1 : 1;
            CellRef n = along(v, r, a, dir);
            if (reach == 2) n = along(v, n, a, dir);
            k[2 * a + side] = sst_k(v, n);
            w[2 * a + side] = mt_val(v, n, MT_OMEGA) * unit;
            nut[2 * a + side] = sst_nut(v, prm, n);
        }
    }
}

// The shielding function of DDES in cell r, which has no wall node (turbulence.md 14.7): that of
// the Spalart-Allmaras model's DDES (sa_length) with the model's eddy viscosity nut of the step
// and its own strength; 0 without LBM_COMP_SST_DDES. u, G and nu are those of the cell's
// collision, d its wall distance (WallSim::sst_node_with).
LBM_HD LBM_INLINE double sst_shield(const View& v, const lbm_comp_params& prm, CellRef r,
                                    const double* u, const double* G, double nu, double nut,
                                    double d) {
    if (prm.sa != LBM_COMP_SST_DDES) return 0.0;
    double gg = 0.0;
    for (int k = 0; k < 9; ++k) gg += G[k] * G[k];
    double n[3];
    sa_wall_normal(v, r, n);
    const double c = sst::C_SHIELD * sa::flow_alignment(u, n);
    return sa::shield(nut, nu, sqrt(gg), d, c);
}

// What the step of the model reads of cell r itself, in the lattice units of the level: u, nu
// (the molecular viscosity) and G are those of the cell's collision, d its wall distance. S F2
// is the state of the cell: no other cell reads or writes it.
LBM_HD LBM_INLINE sst::Node sst_node(const View& v, const lbm_comp_params& prm, CellRef r,
                                     const double* u, const double* G, double nu, double d) {
    sst::Node n;
    n.nu = nu;
    n.k = sst_k(v, r);
    n.omega = sst_omega(v, prm, r);
    n.d = d;
    n.sf = v.sst[(size_t)r.p * MT_PER_PATCH + (size_t)SST_SF * PATCH_CELLS + r.c] *
           sst_rate_unit(prm);
    n.nut = sst_nut(v, prm, r);
    sst_strain(G, n.s2, n.div);
    n.fd = sst_shield(v, prm, r, u, G, nu, n.nut, d);
    return n;
}

// The step of a cell from its six neighbours (and, with far_k not null, those two cells away).
LBM_HD LBM_INLINE sst::Stepped sst_step_of(const lbm_comp_params& prm, const sst::Node& n,
                                           const double* advected, const double* low,
                                           const double* k6, const double* w6, const double* n6,
                                           const double* kf, const double* wf, const double* nf) {
    sst::Around a;
    a.advected[0] = advected[0];
    a.advected[1] = advected[1];
    a.low[0] = low[0];
    a.low[1] = low[1];
    a.k = k6;
    a.omega = w6;
    a.nut = n6;
    a.far_k = kf;
    a.far_omega = wf;
    a.far_nut = nf;
    return sst::step(n, prm.sst_k, prm.sst_omega, prm.sst_cd, a);
}

// The new k, omega and S F2 of a cell of class cubic in the lattice units of the level, from
// its values at the departure point and their lower bounds. u is the velocity of the cell.
LBM_HD LBM_INLINE sst::Stepped sst_advance(const View& v, const lbm_comp_params& prm, CellRef r,
                                           const double* u, const double* G, double nu,
                                           const double* advected, const double* low) {
    double k6[6], w6[6], n6[6], kf[6], wf[6], nf[6];
    sst_six(v, prm, r, 1, k6, w6, n6);
    sst_six(v, prm, r, 2, kf, wf, nf);
    const sst::Node n = sst_node(v, prm, r, u, G, nu, sa_distance(v, r));
    return sst_step_of(prm, n, advected, low, k6, w6, n6, kf, wf, nf);
}

// The same with the advection in fp64.
LBM_HD LBM_INLINE sst::Stepped sst_step_cubic(const View& v, const lbm_comp_params& prm, CellRef r,
                                              const Mac& m, const double* G, double nu) {
    double dep[3];
    sa::departure(m.u, G, dep);
    const double x[2] = {sst_k(v, r), sst_omega(v, prm, r)};
    double advected[2], low[2];
    sst_advect_cubic(v, prm, r, dep, x, advected, low);
    return sst_advance(v, prm, r, m.u, G, nu, advected, low);
}

// Stores k, omega and S F2 of cell r given in the lattice units of the level.
LBM_HD LBM_INLINE void sst_store(const View& v, const lbm_comp_params& prm, CellRef r,
                                 const sst::Stepped& s) {
    v.nt[(size_t)r.p * PATCH_CELLS + r.c] = s.k;
    double* x = v.sst + (size_t)r.p * MT_PER_PATCH + r.c;
    x[(size_t)SST_OMEGA * PATCH_CELLS] = s.omega * prm.sa_scale;
    x[(size_t)SST_SF * PATCH_CELLS] = s.sf * prm.sa_scale;
}
// ==================== k-omega SST: end

// Collision pass for one cell (lbm_comp::CompSim::update_cell, then the push). With the
// Spalart-Allmaras model the cell is one of class cubic without a wall function: every cell
// that sees a wall or has a cell that is not full within two cells is the wall stage's.
template <int L, class S, class N = MuHere>
LBM_HD LBM_INLINE void collide_cell(const View& v, const S& st, const lbm_comp_params& prm,
                                    patch_t p, uint32_t c, const N& visc = N{}) {
    const CellRef self{p, c};
    const Mac m = load_mac(v, self);
    const bool has_grad = has(prm, LBM_COMP_USE_GRAD);
    double G[9], grho[3];
    lbm_comp_extras ex;
    cell_inputs(v, self, m, prm, has_grad, G, grho, ex, visc);

    double f[Q], out[Q], x[3];
    load_f<L>(v, st, self, f);
    centre_of(v, prm, self, x);
    lbm_comp_collision col;
    if (sa_on(prm)) {
        // the model's eddy viscosity joins the viscosity of the collision, WALE is left out
        // (CompWallSim::collide_node); ex keeps the molecular one for the A step
        const double x0 = sa_value(v, prm, self);
        const double nu_t = sa::eddy_viscosity(x0, ex.nu);
        lbm_comp_extras exc = ex;
        exc.nu = ex.nu + nu_t;
        collide_with(prm, f, exc, G, grho, has_grad, x, out, col, false);
        col.nu_t = nu_t;
        if (!sa_hold(prm)) sa_store(v, prm, self, sa_step_cubic(v, prm, self, m, G, ex.nu, x0));
    } else if (sst_on(prm)) {
        // the eddy viscosity of the step in the same place (turbulence.md 14.4)
        const double nu_t = sst_nut(v, prm, self);
        lbm_comp_extras exc = ex;
        exc.nu = ex.nu + nu_t;
        collide_with(prm, f, exc, G, grho, has_grad, x, out, col, false);
        col.nu_t = nu_t;
        if (!sa_hold(prm)) sst_store(v, prm, self, sst_step_cubic(v, prm, self, m, G, ex.nu));
    } else {
        collide(prm, f, ex, G, grho, has_grad, x, out, col);
    }

    const double a_new = (has(prm, LBM_COMP_ENTROPY) && prm.gamma != 1.0)
                             ? entropy_step(v, self, m, G, has_grad, col, prm, visc)
                             : m.a;

    // in the AA pattern the cell writes exactly the elements it read: no other cell of the
    // pass touches them
    for (int q = 0; q < Q; ++q) st.store(v.f_dst, post_at<L>(v, self, q), out[q]);
    v.a[(size_t)p * PATCH_CELLS + c] = a_new;
    // the work of the body force joins E here, where w and u are those of the collision
    // (force.md 2.3, F-D1); nothing reads E between this pass and the energy pass
    if (forced(prm) && dual(prm)) add_work(v.e + (size_t)p * PATCH_CELLS + c, col.work_e);
}

// --------------------------------------------------------------------- energy pass

// Share of the orders of its axes in which a population that changes k + 1 coordinates
// crosses the face of one of them after s given others: s! (k - s)! / (k + 1)!.
LBM_HD LBM_INLINE double path_weight(int k, int s) {
    if (k == 0) return 1.0;
    if (k == 1) return 0.5;
    return s == 1 ? 1.0 / 6.0 : 1.0 / 3.0;
}

// Coefficients of the Gibbs relation dE = a drho + u . dj + c d(rho A) of a stored cell and
// its pressure (lbm_comp::CompSim::gibbs).
LBM_HD LBM_INLINE void gibbs(const Mac& m, const lbm_comp_params& prm, double& a, double& c,
                             double& p) {
    const double rho = 1.0 + m.drho;
    p = rho * m.theta * (1.0 / 3.0);
    a = p / rho - (m.u[0] * m.u[0] + m.u[1] * m.u[1] + m.u[2] * m.u[2]) * 0.5;
    c = m.rpow / (3.0 * (prm.gamma - 1.0)); // rho_pow of the same rho, stored by the macro pass
}

// The fp64 terms of the energy flux through the face between cell l and its +axis neighbour
// (spec 6.4): the Gibbs coefficients and the velocity of the face, which the carried sum
// takes, and the terms added to that sum.
struct FaceTerms {
    double a;    // a_bar
    double c;    // c_bar
    double u[3]; // u_bar
    double anti; // takes back the diffusion of A by the transport, c_bar (p/2) grad A
    double pu;   // mean of p u_axis
    double heat; // conduction
};

// Largest diffusion number (per axis, cells and steps) the difference between neighbours may
// take (spec 6.4, turbulence.md 5.2). A transport leaves the shortest wave a share g >= 0 of
// its amplitude, three axes of a difference with this number take at most 12 / 12 of it: the
// amplitude cannot change its sign and grow.
constexpr double COMPACT_MAX = 1.0 / 12.0;

LBM_HD LBM_INLINE FaceTerms face_terms(const View& v, const lbm_comp_params& prm, CellRef l,
                                       int axis) {
    const double gamma = prm.gamma;
    const CellRef r = along(v, l, axis, 1);
    const Mac ml = load_mac(v, l);
    const Mac mr = load_mac(v, r);
    const double rho_f = 1.0 + (ml.drho + mr.drho) * 0.5;
    const double theta_f = (ml.theta + mr.theta) * 0.5;
    double u_f[3];
    for (int k = 0; k < 3; ++k) u_f[k] = (ml.u[k] + mr.u[k]) * 0.5;
    double nu_t = 0.0;
    if (sa_on(prm)) {
        // the eddy viscosity of the collision of the two cells (turbulence.md 8, 9.3)
        nu_t = (sa_eddy(v, prm, l) + sa_eddy(v, prm, r)) * 0.5;
    } else if (sst_on(prm)) {
        nu_t = (sst_nut(v, prm, l) + sst_nut(v, prm, r)) * 0.5;
    } else if (prm.c_wale != 0.0) {
        // face gradient g[3 d + k] = d u_k / d x_d
        double g[9];
        for (int d = 0; d < 3; ++d) {
            if (d == axis) {
                for (int k = 0; k < 3; ++k) g[3 * d + k] = mr.u[k] - ml.u[k];
            } else {
                double lp[3], lm[3], rp[3], rm[3];
                load_velocity(v, along(v, l, d, 1), lp);
                load_velocity(v, along(v, l, d, -1), lm);
                load_velocity(v, along(v, r, d, 1), rp);
                load_velocity(v, along(v, r, d, -1), rm);
                for (int k = 0; k < 3; ++k) {
                    g[3 * d + k] = ((lp[k] - lm[k]) + (rp[k] - rm[k])) * 0.25;
                }
            }
        }
        nu_t = wale_ref(g, prm.c_wale);
    }
    const double nu = kinematic_viscosity(prm, rho_f, theta_f);
    double a_l, c_l, p_l, a_r, c_r, p_r;
    gibbs(ml, prm, a_l, c_l, p_l);
    gibbs(mr, prm, a_r, c_r, p_r);
    FaceTerms t;
    t.a = (a_l + a_r) * 0.5;
    t.c = (c_l + c_r) * 0.5;
    for (int k = 0; k < 3; ++k) t.u[k] = u_f[k];
    t.pu = (p_l * ml.u[axis] + p_r * mr.u[axis]) * 0.5;
    // the transport of A in the carried sum diffuses it by (p / 2) grad A; take it back
    const double a_ll = mval(v, along(v, l, axis, -1), MC_A);
    const double a_rr = mval(v, along(v, r, axis, 1), MC_A);
    const double j_l = p_l * ((mr.a - a_ll) * 0.5) * 0.5;
    const double j_r = p_r * ((a_rr - ml.a) * 0.5) * 0.5;
    t.anti = t.c * ((j_l + j_r) * 0.5);
    const double kappa = rho_f * nu / prm.prandtl + rho_f * nu_t / prm.prandtl_t;
    double dtheta = mr.theta - ml.theta;
    // above its explicit limit the difference of the two cells takes COMPACT_MAX of the
    // conduction and the one over two cells the rest (spec 6.4)
    const double number = gamma * kappa / rho_f;
    if (number > COMPACT_MAX) {
        const double t_ll = mval(v, along(v, l, axis, -1), MC_THETA);
        const double t_rr = mval(v, along(v, r, axis, 1), MC_THETA);
        const double wide = ((mr.theta - t_ll) + (t_rr - ml.theta)) * 0.25;
        dtheta = dtheta + (1.0 - COMPACT_MAX / number) * (wide - dtheta);
    }
    t.heat = -(gamma / (3.0 * (gamma - 1.0))) * kappa * dtheta;
    return t;
}

// Total-energy flux through the face between cell l and its +axis neighbour, in units of
// 2^-60 (lbm_comp::CompSim::face_flux, spec 6.4); false when it is not representable.
// Needs M, A and the post-collision values of this step within two cells of l. The flux
// pass stores it at l; the wall stage calls it for the +axis faces of its cells.
template <int L, class S>
LBM_HD LBM_INLINE bool face_flux(const View& v, const S& st, const lbm_comp_params& prm,
                                 CellRef l, int axis, int64_t& out) {
    const FaceTerms ft = face_terms(v, prm, l, axis);
    const CellRef r = along(v, l, axis, 1);
    const double a_f = ft.a;
    const double c_f = ft.c;
    const double* u_f = ft.u;

    // populations across the face
    double carried = 0.0;
    for (int q = 0; q < Q; ++q) {
        const int cq[3] = {dir_cx(q), dir_cy(q), dir_cz(q)};
        if (cq[axis] == 0) continue;
        const CellRef base = cq[axis] > 0 ? l : r;
        const double sign = cq[axis] > 0 ? 1.0 : -1.0;
        int others[2] = {0, 0};
        int k = 0;
        for (int b = 0; b < 3; ++b) {
            if (b != axis && cq[b] != 0) others[k++] = b;
        }
        const double unit = a_f + (u_f[0] * (double)cq[0] + u_f[1] * (double)cq[1]) +
                            u_f[2] * (double)cq[2];
        const double wq = dir_weight(q);
        // the axes crossed before `axis`: any subset, weighted by the share of orders
        for (int subset = 0; subset < (1 << k); ++subset) {
            int back[3] = {0, 0, 0};
            int before = 0;
            for (int i = 0; i < k; ++i) {
                if (subset & (1 << i)) {
                    back[others[i]] = -cq[others[i]];
                    ++before;
                }
            }
            const double weight = path_weight(k, before);
            const CellRef x = shifted(v, base, back);
            // post-collision value of x in direction q
            const double post = st.load(v.f_dst, post_at<L>(v, x, q));
            const double fx = wq + post;
            carried += weight * sign * fx * (unit + c_f * mval(v, x, MC_A));
        }
    }
    return energy_to_fix(carried + ft.anti - ft.pu + ft.heat, out);
}

LBM_HD LBM_INLINE size_t flux_at(CellRef r, int axis) {
    return ((size_t)r.p * 3 + (size_t)axis) * PATCH_CELLS + r.c;
}

// Flux pass for one cell: the fluxes through its +x, +y, +z faces (FLUX_NONE where not
// representable).
template <int L, class S>
LBM_HD LBM_INLINE void flux_cell(const View& v, const S& st, const lbm_comp_params& prm,
                                 patch_t p, uint32_t c) {
    const CellRef self{p, c};
    for (int axis = 0; axis < 3; ++axis) {
        int64_t f = 0;
        v.flux[flux_at(self, axis)] = face_flux<L>(v, st, prm, self, axis, f) ? f : FLUX_NONE;
    }
}

// Energy pass for one cell (lbm_comp::CompSim::energy_pass with the total energy): E minus
// the fluxes through its six faces from the flux buffer. The body force's work is the
// collision pass's (force.md 2.3, F-D1).
LBM_HD LBM_INLINE void energy_cell(const View& v, const lbm_comp_params& prm, patch_t p,
                                   uint32_t c) {
    (void)prm;
    const CellRef self{p, c};
    int64_t sum = 0;
    bool ok = true;
    for (int axis = 0; axis < 3; ++axis) {
        const int64_t fp = v.flux[flux_at(self, axis)];
        const int64_t fm = v.flux[flux_at(along(v, self, axis, -1), axis)];
        if (fp != FLUX_NONE && fm != FLUX_NONE) {
            sum = wrap_sub(wrap_add(sum, fp), fm);
        } else {
            ok = false;
        }
    }
    const size_t ic = (size_t)p * PATCH_CELLS + c;
    int64_t e = v.e[ic];
    const bool valid = ok && e != ENERGY_NONE;
    if (valid) e = wrap_sub(e, sum);
    v.e[ic] = valid ? e : ENERGY_NONE;
}

} // namespace comp
} // namespace lbm
