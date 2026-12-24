// The wall stages of the compressible kernels (docs/spec/wall_kernel.md 8.9, W4b), one function
// per node, ring cell, surfel or link and stage; the CPU loops call them and so does each GPU
// thread:
//   C1 MACRO          M (8 values), A and V E of the table nodes; macro_cell of the ring cells
//   C2 WALL_FUNCTION  the compressible wall law (8.6) of the wall-law nodes; with the
//                     Spalart-Allmaras model the given nu~ of the nodes that do not solve it
//   C3 COLLIDE        collision of the table nodes (wall-law eddy viscosity, 8.6) and of the
//                     ring cells (step_comp.h without the entropy step); with the model its
//                     eddy viscosity and the new nu~ of both (docs/spec/turbulence.md 9.4)
//   C4 REFLECT        surfels: reflection with the theta weights and the mixing pairs (8.8);
//                     nodes: reflected values, momentum given to the wall, stress
//   C5 GATHER         K6 of section 4 (wall::k6_values) with the R5 check of the integer path
//   C6 FLUX           the +axis faces of the ring cells, zero at the cells of the table nodes,
//                     and the energy flux of every link (8.2, 4)
//   C7 ENERGY         V E of the table nodes and E of the ring cells
//
// They follow lbm_wall::sim::comp::CompWallSim::step (crates/lbm-wall/src/sim/comp.rs)
// operation by operation; the ring cells take the cell functions of step_comp.h, which give
// the bits of lbm_comp::sim::CompSim (compressible.md 13.9), and CompWallSim gives those bits
// on its regular nodes. The table (wall_kernel.md 3 and 8.9) comes from
// CompWallSim::kernel_table.
//
// Storage of a table node: `ref` = node_slot >= 0 is a patch slot of the compressible level
// (its F, M [P][8][64], A, E, nu~); ref < 0 is node -1 - ref of the secondary buffers
// (F [S][27], M [S][8], A [S], E [S], nu~ [S]). The F slots are in the level's storage (fp64, or Fx64 on the
// integer path). A masked cell i is table node i below n and ring cell i - n above; a ring
// cell is a patch slot. On a one-buffer level (AA) the F of every table node is in the node
// buffers of wall::Buffers, as in section 7.
//
// Integer path (wall_kernel.md 8.10, LBM_STORAGE_INT64): the F slots hold Fx64(60). The table
// nodes keep the fp64 arithmetic on those slots (S = StorageFx64, as the open stages) and check
// every value they write into F against R5 (put_f); the ring cells take the cell functions of
// the integer kernels (comp_int.h), so they give the bits of a regular integer cell.
#pragma once

#include "comp_int.h"
#include "step_comp.h"
#include "wall_column.h"
#include "wall_step.h"
#include "lbm_wall.h"

namespace lbm {
namespace wall_comp {

using comp::CellRef;

constexpr int MC = comp::M_COMP; // values of M per node: drho, u, theta, A, rho^(gamma - 1), nu~
                                 // (k with the k-omega SST model)
constexpr int MIX = 8;           // per mixing slot: m_in, m_out, F[3], S~[3]

// lbm_wall::sim::comp::FACE_NONE, FACE_PLAIN and EG_*.
constexpr int64_t FACE_NONE = -1;
constexpr int64_t FACE_PLAIN = -2;
constexpr int64_t EG_INTO = 0;
constexpr int64_t EG_FROM = 1;
constexpr int64_t EG_MIX_INTO = 2;
constexpr int64_t EG_MIX_FROM = 3;

// Classes of a masked cell in the step of the Spalart-Allmaras model (lbm_wall_comp_table
// sa_class and sa_ring, docs/spec/turbulence.md 9.4). A node of class SA_CUBIC or above that
// has a wall function (KIND_WALL_LAW) is a full cell that sees the wall: it takes the slope
// of its wall law for the vorticity (4.1).
constexpr uint8_t SA_GIVEN = 0;     // nu~ = kappa u_tau sqrt(rho_w / rho) d
constexpr uint8_t SA_CURVE = 1;     // nu~ on the curve of the node's sampling node
constexpr uint8_t SA_CUBIC = 2;     // solved, every cell of the 5^3 around is full
constexpr uint8_t SA_QUADRATIC = 3; // solved, every cell of the 3^3 around is full
constexpr uint8_t SA_UPWIND = 4;    // solved over the six gradient neighbours
constexpr uint8_t SA_NEAR = 5;      // solved, quadratic with the node's wall curve in the
                                    // cells of the 3^3 that are not full (sa_full)
// With the k-omega SST model (turbulence.md 14.5) a node that sees the wall is of class SA_GIVEN:
// k and omega of the log layer at its wall distance, unless the wall columns gave it theirs in
// the step. The other nodes are of class SA_CUBIC, SA_QUADRATIC or SA_UPWIND.

// The compressible part of the table (lbm_wall_comp_table), device pointers on the GPU.
struct CTable {
    int64_t n_ring;
    int64_t n_links;
    // Tiers of a device's part of the table (wall_kernel.md 8.11): table nodes [0, n_own) are the
    // device's own, [n_own, n_col) collide for them, the rest take MACRO only; ring cells
    // [0, ring_own), [ring_own, ring_col) likewise. The whole table: every entry its own.
    int64_t n_own;
    int64_t n_col;
    int64_t ring_own;
    int64_t ring_col;
    const double* volume;      // [n]
    const int64_t* ring_slot;  // [R]
    const int64_t* ring_face;  // [R][3]
    const double* mf_keep;     // [mixed]
    const uint8_t* mf_excl;    // [mixed][27]
    const int64_t* lk_a;       // [L] masked cells
    const int64_t* lk_b;
    const uint8_t* lk_q;
    const double* lk_o;
    const int64_t* lk_bh_start; // [L + 1]
    const int64_t* lk_bh_ref;
    const double* lk_bh_w;
    const int64_t* lk_ah_start; // [L + 1]
    const int64_t* lk_ah_ref;
    const double* lk_ah_w;
    const int64_t* mx_start;    // [n_surfels + 1]
    const int64_t* mx_node;     // [slots]
    const int64_t* sf_slot;     // [surfel entries]
    const int64_t* eg_start;    // [n + R + 1]
    const int64_t* eg_item;     // [items]
    // Spalart-Allmaras model (turbulence.md 9.4); read only with prm.sa != 0
    const uint8_t* sa_class;    // [n] SA_* of the table nodes
    const uint8_t* sa_ring;     // [R] SA_CUBIC, SA_QUADRATIC or SA_UPWIND of the ring cells
    const double* sa_dist;      // [n] wall distance of the table nodes, cells
    const uint32_t* sa_full;    // [n] bit (dx + 1) + 3 (dy + 1) + 9 (dz + 1): that cell is full
};

// Buffers of one step. `w` holds F (the level's F with the secondary or node buffers), the
// post-collision and reflected values and the per-node values of section 3; its m and s_m are
// not used (M is the compressible level's, below).
struct CBuffers {
    wall::Buffers w;
    comp::View v;       // the compressible level
    double* s_m;        // [S][8]
    double* s_a;        // [S]
    int64_t* s_e;       // [S]
    double* s_nt;       // [S] nu~ of the secondary nodes (as the level's nt)
    double* s_sst;      // [S][2] omega and S F2 of the secondary nodes (as the level's sst)
    double* s_mt;       // [S][2] their copies of the step (as the level's mt)
    double* tau_w;      // [n] 8.6
    double* rho_w;      // [n]
    double* nu_w;       // [n]
    double* theta_w;    // [n]
    double* u_s;        // [n] transformed sample speed
    double* ring_nu_t;  // [R] eddy viscosity of the ring cells' collision
    double* sf_pu;      // [n_surfels][3] p_s u_w of the surfel state
    double* sf_t;       // [n_surfels] T_s = theta_s / 3
    double* mix;        // [slots][MIX]
    int64_t* mix_e;     // [slots][2] energy pairs (em, ew), FLUX_NONE when not representable
    int64_t* lk_flux;   // [L] energy flux of the links, FLUX_NONE when not representable
    const double* given; // [n][4] wall stress given to the node (tau, direction), tau < 0: none
};

struct CParams {
    lbm_comp_params prm;
    wall::Spalding law;
};

// ------------------------------------------------------------------ storage

LBM_HD LBM_INLINE CellRef cell_of(int64_t slot) {
    CellRef r;
    r.p = (patch_t)(slot >> 6);
    r.c = (uint32_t)(slot & 63);
    return r;
}

LBM_HD LBM_INLINE size_t mc_index(int64_t slot, int k) {
    return (size_t)(slot >> 6) * comp::MC_PER_PATCH + (size_t)k * PATCH_CELLS + (size_t)(slot & 63);
}

LBM_HD LBM_INLINE double cm_load(const CBuffers& b, int64_t ref, int k) {
    return ref >= 0 ? b.v.m[mc_index(ref, k)] : b.s_m[(size_t)(-1 - ref) * MC + k];
}

LBM_HD LBM_INLINE void cm_store(const CBuffers& b, int64_t ref, int k, double v) {
    if (ref >= 0) {
        b.v.m[mc_index(ref, k)] = v;
    } else {
        b.s_m[(size_t)(-1 - ref) * MC + k] = v;
    }
}

LBM_HD LBM_INLINE comp::Mac cmac(const CBuffers& b, int64_t ref) {
    comp::Mac s;
    s.drho = cm_load(b, ref, 0);
    s.u[0] = cm_load(b, ref, 1);
    s.u[1] = cm_load(b, ref, 2);
    s.u[2] = cm_load(b, ref, 3);
    s.theta = cm_load(b, ref, comp::MC_THETA);
    s.a = cm_load(b, ref, comp::MC_A);
    s.rpow = cm_load(b, ref, comp::MC_RPOW);
    return s;
}

LBM_HD LBM_INLINE double* a_ptr(const CBuffers& b, int64_t ref) {
    return ref >= 0 ? b.v.a + ref : b.s_a + (-1 - ref);
}

LBM_HD LBM_INLINE int64_t* e_ptr(const CBuffers& b, int64_t ref) {
    return ref >= 0 ? b.v.e + ref : b.s_e + (-1 - ref);
}

LBM_HD LBM_INLINE double* nt_ptr(const CBuffers& b, int64_t ref) {
    return ref >= 0 ? b.v.nt + ref : b.s_nt + (-1 - ref);
}

// nu~ of the node stored at `ref` before the step, lattice units of the level (its copy in M).
LBM_HD LBM_INLINE double sa_load(const CBuffers& b, const lbm_comp_params& prm, int64_t ref) {
    return prm.sa_scale * cm_load(b, ref, comp::MC_NT);
}

// ==================== k-omega SST: begin (turbulence.md 14.8)
// Row k of a cell in the level's sst or mt.
LBM_HD LBM_INLINE size_t sst_index(int64_t slot, int k) {
    return (size_t)(slot >> 6) * comp::MT_PER_PATCH + (size_t)k * PATCH_CELLS +
           (size_t)(slot & 63);
}

// omega (comp::SST_OMEGA) or S F2 (comp::SST_SF) of the node stored at `ref`: the state between
// steps, lattice units of level 0.
LBM_HD LBM_INLINE double* sst_ptr(const CBuffers& b, int64_t ref, int k) {
    return ref >= 0 ? b.v.sst + sst_index(ref, k) : b.s_sst + 2 * (size_t)(-1 - ref) + k;
}

// The copies of the step of that node: omega (comp::MT_OMEGA) and the eddy viscosity
// (comp::MT_NUT).
LBM_HD LBM_INLINE double* mt_ptr(const CBuffers& b, int64_t ref, int k) {
    return ref >= 0 ? b.v.mt + sst_index(ref, k) : b.s_mt + 2 * (size_t)(-1 - ref) + k;
}

// The row of sst that a buffer of lbm_wall_comp_*_set / get names; -1 for another buffer.
LBM_HD LBM_INLINE int sst_buf(int32_t buf) {
    return buf == LBM_WALL_COMP_BUF_OMEGA ? comp::SST_OMEGA
           : buf == LBM_WALL_COMP_BUF_SF  ? comp::SST_SF
                                          : -1;
}

// In place of the eddy viscosity of the step: the wall columns gave the node, one of class
// SA_GIVEN, its k and omega in this step. Stage WALL_FUNCTION leaves those values and puts the
// eddy viscosity there (WallSim::sst_boundary_with).
constexpr double SST_KEPT = -1.0;

// k, omega and the eddy viscosity of the node stored at `ref` before the step, lattice units of
// the level (the copies of stage MACRO).
LBM_HD LBM_INLINE void sst_load(const CBuffers& b, const lbm_comp_params& prm, int64_t ref,
                                double* x) {
    x[0] = cm_load(b, ref, comp::MC_NT);
    x[1] = *mt_ptr(b, ref, comp::MT_OMEGA) * comp::sst_rate_unit(prm);
    x[2] = prm.sa_scale * *mt_ptr(b, ref, comp::MT_NUT);
}

// The copies of the step of the node stored at `ref` from its state (comp::sst_copy).
LBM_HD LBM_INLINE void sst_copies(const CBuffers& b, int64_t ref) {
    const double w = *sst_ptr(b, ref, comp::SST_OMEGA);
    *mt_ptr(b, ref, comp::MT_OMEGA) = w;
    *mt_ptr(b, ref, comp::MT_NUT) =
        sst::eddy_viscosity(*nt_ptr(b, ref), w, *sst_ptr(b, ref, comp::SST_SF));
}
// ==================== k-omega SST: end

// The storage of M of masked cell i.
LBM_HD LBM_INLINE int64_t mref(const wall::Table& t, const CTable& ct, int64_t i) {
    return i < t.n ? t.node_slot[i] : ct.ring_slot[i - t.n];
}

LBM_HD LBM_INLINE double nu_t_of(const wall::Table& t, const CBuffers& b, int64_t i) {
    return i < t.n ? b.w.nu_t[i] : b.ring_nu_t[i - t.n];
}

// The integer path of the compressible kernels (compressible.md 17).
LBM_HD LBM_INLINE bool int_path(const lbm_comp_params& prm) {
    return prm.storage == LBM_STORAGE_INT64;
}

// Stores x, a value of direction q that a wall stage writes into F (wall_kernel.md 8.10). On
// the integer path it comes from fp64 and is checked against R5 as the open stages check
// theirs (comp_open.h written_r5): |x| < 4 is rounded to its integer, and R5 is set when that
// is outside the limit of q; a larger x (or NaN) is written as zero with R5, so that the CPU
// and the GPU agree out of range too. Other storages: the plain store.
LBM_HD LBM_INLINE void put_f(const StorageFp64& st, void* buf, size_t at, int q, double x,
                             const lbm_comp_params& prm, uint32_t& flags) {
    (void)q;
    (void)prm;
    (void)flags;
    st.store(buf, at, x);
}

LBM_HD LBM_INLINE void put_f(const StorageFx64& st, void* buf, size_t at, int q, double x,
                             const lbm_comp_params& prm, uint32_t& flags) {
    if (!int_path(prm)) {
        st.store(buf, at, x);
        return;
    }
    int64_t v = 0;
    if (fabs(x) < 4.0) {
        v = round_to_i64(x * st.scale);
        if (ik::outside(v, comp::ci::BITS - ik::r5_exp(q))) flags |= comp::ci::R5;
    } else {
        flags |= comp::ci::R5;
    }
    static_cast<int64_t*>(buf)[at] = v;
}

// Post-collision value of direction q of masked cell i: a table node's from `post`, a ring
// cell's from the level's F where its push put it.
template <int L, class S>
LBM_HD LBM_INLINE double post_of(const wall::Table& t, const CTable& ct, const CBuffers& b,
                                 const S& st, int64_t i, int q) {
    if (i < t.n) return b.w.post[(size_t)Q * i + q];
    return st.load(b.v.f_dst, comp::post_at<L>(b.v, cell_of(ct.ring_slot[i - t.n]), q));
}

// ------------------------------------------------------------------ theta weights (8.1)

LBM_HD LBM_INLINE int nonzero(int q) {
    return (dir_cx(q) != 0 ? 1 : 0) + (dir_cy(q) != 0 ? 1 : 0) + (dir_cz(q) != 0 ? 1 : 0);
}

// w~_p(T) = o_p / 3 (lbm_wall::sim::comp::theta_weight).
LBM_HD LBM_INLINE double theta_weight(int q, double t) {
    switch (nonzero(q)) {
    case 1: return ((1.0 - t) * (1.0 - t)) / 6.0;
    case 2: return (t * (1.0 - t)) / 12.0;
    case 3: return (t * t) / 24.0;
    default: return 0.0;
    }
}

// c_q . u with every component, zeros included (lbm-wall's dot(&cq(q), u)).
LBM_HD LBM_INLINE double cdot(int q, const double* u) {
    return wall::cdx(q) * u[0] + wall::cdy(q) * u[1] + wall::cdz(q) * u[2];
}

LBM_HD LBM_INLINE double dot3(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// The theta equilibrium (lbm_comp::collide::equilibrium) of direction q from the factors phi.
LBM_HD LBM_INLINE void theta_phi(double v, double t, double* p) {
    p[0] = (v * v - v + t) * 0.5;
    p[1] = 1.0 - v * v - t;
    p[2] = (v * v + v + t) * 0.5;
}

LBM_HD LBM_INLINE double theta_eq(double rho, const double (*phi)[3], int q) {
    return rho * phi[0][dir_cx(q) + 1] * phi[1][dir_cy(q) + 1] * phi[2][dir_cz(q) + 1] -
           dir_weight(q);
}

// ------------------------------------------------------------------ C1 macroscopic values

// M, A and V E of table node i (CompWallSim::macro_pass, spec 8.3): the temperature from
// E / V where it leaves a positive internal energy (A rewritten), else from A (E rewritten).
template <class S>
LBM_HD LBM_PART void kc1_macro(const wall::Table& t, const CTable& ct, const CBuffers& b,
                                 const lbm_comp_params& prm, const S& st, int64_t i) {
    const int64_t ref = t.node_slot[i];
    const int64_t fr = wall::f_ref(t, b.w, i);
    double f[Q];
    for (int q = 0; q < Q; ++q) f[q] = wall::f_load(st, b.w.f_src, b.w.s_src, fr, q);
    double drho, j[3], u[3];
    comp::mass_and_momentum(f, drho, j);
    const double rho = 1.0 + drho;
    // ==================== compressible: begin (kinetic energy of E, compressible.md 19.5)
    double vk[3];
    comp::raw_velocity(j, rho, vk);
    // ==================== compressible: end
    // M takes u = kick(w) at the centre of the node's cell; E pairs with w (force.md 2.1, 2.3)
    double xb[3];
    comp::kick_velocity(prm, wall::node_centre(t, prm.force, i, xb), vk, u);
    const double vol = ct.volume[i];
    const double rpow = comp::rho_pow(rho, prm);
    double* ap = a_ptr(b, ref);
    int64_t* ep = e_ptr(b, ref);
    double theta = 0.0, a = 0.0;
    int64_t e = comp::ENERGY_NONE;
    bool from_e = false;
    if (*ep != comp::ENERGY_NONE) {
        e = *ep;
        const double rho_e = comp::energy_to_f64(e) / vol - comp::kinetic_energy(rho, vk);  // compressible: V (19.5)
        if (rho_e > 0.0) {
            theta = comp::theta_from_internal(rho, rho_e, prm.gamma);
            a = theta / rpow;
            from_e = true;
        }
    }
    if (!from_e) {
        a = *ap;
        theta = a * rpow;
        e = comp::ENERGY_NONE;
        int64_t fixed;
        if (comp::energy_to_fix(
                (comp::internal_energy(rho, theta, prm.gamma) + comp::kinetic_energy(rho, vk)) * vol,  // compressible: V (19.5)
                fixed)) {
            e = fixed;
        }
    }
    cm_store(b, ref, 0, drho);
    cm_store(b, ref, 1, u[0]);
    cm_store(b, ref, 2, u[1]);
    cm_store(b, ref, 3, u[2]);
    cm_store(b, ref, comp::MC_THETA, theta);
    cm_store(b, ref, comp::MC_A, a);
    cm_store(b, ref, comp::MC_RPOW, rpow);
    cm_store(b, ref, comp::MC_NT, comp::model_on(prm) ? *nt_ptr(b, ref) : 0.0);
    if (comp::sst_on(prm)) sst_copies(b, ref);
    *ap = a;
    *ep = e;
}

// Ring cell r: the macroscopic pass of step_comp.h (the integer one of comp_int.h on the
// integer path) with the synchronised A and E.
template <int L, class S>
LBM_HD LBM_PART void kc1_ring(const CTable& ct, const CBuffers& b, const lbm_comp_params& prm,
                                const S& st, int64_t r) {
    const CellRef c = cell_of(ct.ring_slot[r]);
    if (int_path(prm)) {
        comp::ci::macro_cell<L>(b.v, prm, c.p, c.c, true);
    } else {
        comp::macro_cell<L>(b.v, st, prm, c.p, c.c, true);
    }
}

// ------------------------------------------------------------------ C2 wall function

// ==================== k-omega SST: begin (turbulence.md 14.5)
// k and omega of table node i where it sees the wall (WallSim::sst_boundary_with with
// CompWallSim::sst_local): the log layer's values at its wall distance from the node's molecular
// viscosity and its wall stress over its density (none without a wall function), S F2 = 0;
// into the state and the copies of the step. A node the wall columns gave their values in this
// step keeps them. tau_w of the node is that of this stage.
LBM_HD LBM_INLINE void sst_given(const wall::Table& t, const CTable& ct, const CBuffers& b,
                                 const lbm_comp_params& prm, int64_t i) {
    if (!comp::sst_on(prm) || ct.sa_class[i] != SA_GIVEN) return;
    const int64_t ref = t.node_slot[i];
    double* nut = mt_ptr(b, ref, comp::MT_NUT);
    if (*nut < 0.0) {
        *nut = sst::eddy_viscosity(*nt_ptr(b, ref), *sst_ptr(b, ref, comp::SST_OMEGA),
                                   *sst_ptr(b, ref, comp::SST_SF));
        return;
    }
    const double rho = 1.0 + cm_load(b, ref, comp::MC_DRHO);
    const double nu = comp::kinematic_viscosity(prm, rho, cm_load(b, ref, comp::MC_THETA));
    double kw[2];
    sst::wall_values(nu, b.tau_w[i] / rho, ct.sa_dist[i], kw);
    const double w = kw[1] * prm.sa_scale;
    *nt_ptr(b, ref) = kw[0];
    *sst_ptr(b, ref, comp::SST_OMEGA) = w;
    *sst_ptr(b, ref, comp::SST_SF) = 0.0;
    cm_store(b, ref, comp::MC_NT, kw[0]);
    *mt_ptr(b, ref, comp::MT_OMEGA) = w;
    *nut = sst::eddy_viscosity(kw[0], w, 0.0);
}
// ==================== k-omega SST: end

// The compressible wall law of table node i (CompWallSim::wall_functions, spec 8.6): wall
// temperature and density by the adiabatic Crocco relation (recovery factor Pr_t), the van
// Driest transformed sample speed, Spalding's u_tau at the wall viscosity, tau_w.
// With the Spalart-Allmaras model the given nu~ of a node that does not solve the model
// (WallSim::sa_boundary_with, turbulence.md 4.1): kappa u_tau sqrt(rho_w / rho) d, or the
// curve through the value of the node's sampling node; into nu~ and its copy in M. No other
// node of the stage reads that copy (a sampling node solves the model).
LBM_HD LBM_PART void kc2_wall_function(const wall::Table& t, const CTable& ct,
                                         const CBuffers& b, const CParams& cp, int64_t i) {
    double* td = b.w.t_dir + 3 * i;
    if (!(t.kind[i] & wall::KIND_WALL_LAW)) {
        b.w.u_tau[i] = 0.0;
        td[0] = 0.0;
        td[1] = 0.0;
        td[2] = 0.0;
        b.theta_w[i] = 0.0;
        b.rho_w[i] = 0.0;
        b.nu_w[i] = 0.0;
        b.u_s[i] = 0.0;
        b.tau_w[i] = 0.0;
        sst_given(t, ct, b, cp.prm, i);
        return;
    }
    const lbm_comp_params& prm = cp.prm;
    const double gamma = prm.gamma;
    const double k = prm.prandtl_t * (3.0 * (gamma - 1.0) / gamma);
    const double* n = t.frame + wall::FRAME * i;
    const int64_t s = t.sample_ref[i];
    const double* uw = t.uw + 3 * (size_t)t.uw_node[i];
    const double ur0 = cm_load(b, s, 1) - uw[0];
    const double ur1 = cm_load(b, s, 2) - uw[1];
    const double ur2 = cm_load(b, s, 3) - uw[2];
    const double un = ur0 * n[0] + ur1 * n[1] + ur2 * n[2];
    const double ut0 = ur0 - un * n[0];
    const double ut1 = ur1 - un * n[1];
    const double ut2 = ur2 - un * n[2];
    const double speed = sqrt(ut0 * ut0 + ut1 * ut1 + ut2 * ut2);
    if (speed > 0.0) {
        td[0] = ut0 / speed;
        td[1] = ut1 / speed;
        td[2] = ut2 / speed;
    } else {
        td[0] = 0.0;
        td[1] = 0.0;
        td[2] = 0.0;
    }
    const double theta_s = cm_load(b, s, comp::MC_THETA);
    const double rho_s = 1.0 + cm_load(b, s, comp::MC_DRHO);
    const double theta_w = theta_s + k * (speed * speed) * 0.5;
    const double rho_w = rho_s * theta_s / theta_w;
    const double nu_w = comp::kinematic_viscosity(prm, rho_w, theta_w);
    const double beta = sqrt(k / (2.0 * theta_w));
    const double bu = beta * speed;
    const double u_s = bu > 0.0 ? wall::det_asin(bu) / beta : speed;
    // the stress of the wall columns where the node has one (docs/spec/wall_column.md), else
    // that of the law
    const double* given = b.given + 4 * i;
    double ut;
    if (given[0] >= 0.0) {
        ut = sqrt(given[0] / rho_w);
        td[0] = given[1];
        td[1] = given[2];
        td[2] = given[3];
    } else {
        ut = wall::u_tau(cp.law, u_s, t.sample_y[i], nu_w);
    }
    b.w.u_tau[i] = ut;
    b.theta_w[i] = theta_w;
    b.rho_w[i] = rho_w;
    b.nu_w[i] = nu_w;
    b.u_s[i] = u_s;
    b.tau_w[i] = rho_w * (ut * ut);
    if (comp::sa_on(prm) && ct.sa_class[i] <= SA_CURVE) {
        const int64_t ref = t.node_slot[i];
        const double rho = 1.0 + cm_load(b, ref, comp::MC_DRHO);
        const double ks = sa::KAPPA * ut * sqrt(rho_w / rho);
        const double d = ct.sa_dist[i];
        double x = ks * d;
        if (ct.sa_class[i] == SA_CURVE) {
            x = sa::floor0(sa::wall_curve(ks, d, t.sample_y[i], sa_load(b, prm, s)));
        }
        const double stored = x / prm.sa_scale;
        *nt_ptr(b, ref) = stored;
        cm_store(b, ref, comp::MC_NT, stored);
    }
    sst_given(t, ct, b, prm, i);
}

// ==================== wall columns: begin (docs/spec/wall_column.md)
// What the columns (lbm/wall_column.h) read and write of the level after stage MACRO. A cell they
// know is `ref` >= 0, a patch slot of the level (patch * 64 + cell), ref < 0 table node -1 - ref,
// or CELL_AWAY, one the level does not hold.

constexpr int CELL_VALUES = LBM_WALL_COMP_CELL_VALUES;
constexpr int CELL_BACK = LBM_WALL_COMP_CELL_BACK;
constexpr int64_t CELL_AWAY = LBM_WALL_COMP_CELL_AWAY;

// Where M of the cell is.
LBM_HD LBM_INLINE int64_t cell_ref(const wall::Table& t, int64_t ref) {
    return ref < 0 ? t.node_slot[-1 - ref] : ref;
}

// What the columns read of a cell: drho, u, theta and nu~, or k and omega with the k-omega SST
// model (lattice units of the level).
LBM_HD LBM_INLINE void cell_values(const wall::Table& t, const CBuffers& b,
                                   const lbm_comp_params& prm, int64_t ref, double* out) {
    if (ref == CELL_AWAY) return;
    const int64_t at = cell_ref(t, ref);
    out[0] = cm_load(b, at, comp::MC_DRHO);
    for (int a = 0; a < 3; ++a) out[1 + a] = cm_load(b, at, 1 + a);
    out[4] = cm_load(b, at, comp::MC_THETA);
    if (comp::sst_on(prm)) {
        out[5] = cm_load(b, at, comp::MC_NT);
        out[6] = *mt_ptr(b, at, comp::MT_OMEGA) * comp::sst_rate_unit(prm);
    } else {
        out[5] = sa_load(b, prm, at);
        out[6] = 0.0;
    }
}

// The wall stress of the columns (size, direction) into table node i.
LBM_HD LBM_INLINE void put_stress(double* given, uint32_t i, const double* stress) {
    for (int a = 0; a < 4; ++a) given[4 * (size_t)i + a] = stress[a];
}

// Adds d to the 27 slots `at` of the populations f of one cell; the values d have no sum.
LBM_HD LBM_INLINE void add_f(const StorageFp64& st, void* const* f, const size_t* at,
                             const double* d, const lbm_comp_params& prm, uint32_t& flags) {
    (void)prm;
    (void)flags;
    for (int q = 0; q < Q; ++q) st.store(f[0], at[q], st.load(f[0], at[q]) + d[q]);
}

// The integers: each value rounded, the population at rest takes what the others are given, so
// that the cell keeps its mass to the last unit; R5 as put_f.
LBM_HD LBM_INLINE void add_f(const StorageFx64& st, void* const* f, const size_t* at,
                             const double* d, const lbm_comp_params& prm, uint32_t& flags) {
    constexpr int REST = (Q - 1) / 2;
    int64_t* x = static_cast<int64_t*>(f[0]);
    int64_t sum = 0;
    for (int q = 0; q < Q; ++q) {
        if (q == REST) continue;
        int64_t v = 0;
        if (fabs(d[q]) < 1.0) {
            v = round_to_i64(d[q] * st.scale);
        } else {
            flags |= comp::ci::R5;
        }
        sum = comp::wrap_add(sum, v);
        x[at[q]] = comp::wrap_add(x[at[q]], v);
    }
    x[at[REST]] = comp::wrap_sub(x[at[REST]], sum);
    if (!int_path(prm)) return;
    for (int q = 0; q < Q; ++q) {
        if (ik::outside(x[at[q]], comp::ci::BITS - ik::r5_exp(q))) flags |= comp::ci::R5;
    }
}

// What the columns give a cell: `back` = change of the velocity (3) and the new nu~, or the new
// k and omega of the k-omega SST model (lattice units of the level). The density and the energy E
// stay; the temperature follows from E with the new velocity, the entropy variable from it, and
// with `with_f` the populations take the difference of the equilibria
// (CompWallSim::step_columns). Without it: a copy of another device's cell, of which the device
// reads M alone.
template <int L, class S>
LBM_HD LBM_PART void put_cell(const wall::Table& t, const CTable& ct, const CBuffers& b,
                              const lbm_comp_params& prm, const S& st, int64_t ref, bool with_f,
                              const double* back) {
    if (ref == CELL_AWAY) return;
    double d[CELL_BACK];
    for (int k = 0; k < CELL_BACK; ++k) d[k] = back[k];
    const int64_t at = cell_ref(t, ref);
    const comp::Mac m = cmac(b, at);
    const double rho = 1.0 + m.drho;
    double u[3];
    for (int a = 0; a < 3; ++a) u[a] = m.u[a] + d[a];
    const double theta = m.theta - 1.5 * (prm.gamma - 1.0) * (dot3(u, u) - dot3(m.u, m.u));
    const double a = theta / m.rpow;
    const bool two = comp::sst_on(prm);
    const double nt = two ? d[3] : d[3] / prm.sa_scale;
    for (int k = 0; k < 3; ++k) cm_store(b, at, 1 + k, u[k]);
    cm_store(b, at, comp::MC_THETA, theta);
    cm_store(b, at, comp::MC_A, a);
    cm_store(b, at, comp::MC_NT, nt);
    *a_ptr(b, at) = a;
    *nt_ptr(b, at) = nt;
    if (two) {
        // omega too, and the eddy viscosity of the step from the new values and the cell's S F2
        // (WallSim::advance_columns, sst_boundary_with). A node that sees the wall, where the
        // device runs stage WALL_FUNCTION for it, is marked: that stage leaves it its values
        const double w = d[4] * prm.sa_scale;
        *sst_ptr(b, at, comp::SST_OMEGA) = w;
        *mt_ptr(b, at, comp::MT_OMEGA) = w;
        const int64_t i = ref < 0 ? -1 - ref : ct.n_col;
        const bool kept = i < ct.n_col && ct.sa_class[i] == SA_GIVEN;
        *mt_ptr(b, at, comp::MT_NUT) =
            kept ? SST_KEPT : sst::eddy_viscosity(nt, w, *sst_ptr(b, at, comp::SST_SF));
    }
    if (!with_f) return;
    double p0[3][3], p1[3][3], df[Q];
    for (int k = 0; k < 3; ++k) {
        theta_phi(m.u[k], m.theta / 3.0, p0[k]);
        theta_phi(u[k], theta / 3.0, p1[k]);
    }
    for (int q = 0; q < Q; ++q) df[q] = theta_eq(rho, p1, q) - theta_eq(rho, p0, q);
    size_t where[Q];
    void* f = const_cast<void*>(b.v.f_src);
    if (ref < 0) {
        const int64_t fr = wall::f_ref(t, b.w, -1 - ref);
        if (fr < 0) f = const_cast<void*>(b.w.s_src);
        for (int q = 0; q < Q; ++q) where[q] = fr < 0 ? wall::s_index(fr, q) : wall::f_index(fr, q);
    } else {
        const CellRef self = cell_of(ref);
        for (int q = 0; q < Q; ++q) where[q] = comp::pre_at<L>(b.v, self, q);
    }
    uint32_t flags = 0;
    add_f(st, &f, where, df, prm, flags);
    comp::ci::record(b.v.range, flags);
}
// ==================== wall columns: end

// ------------------------------------------------------------------ C3 collision

// A gradient neighbour of table node i (wall::neighbour with the compressible M).
LBM_HD LBM_INLINE wall::Nb cneighbour(const wall::Table& t, const CBuffers& b, int64_t i, int k) {
    wall::Nb r;
    const uint32_t w = t.grad_wall[6 * i + k];
    if (w != wall::NO_WALL) {
        const double* u = t.uw + 3 * (size_t)w;
        r.wall = true;
        r.drho = 0.0;
        r.u[0] = u[0];
        r.u[1] = u[1];
        r.u[2] = u[2];
    } else {
        const int64_t ref = t.grad_ref[6 * i + k];
        r.wall = false;
        r.drho = cm_load(b, ref, 0);
        r.u[0] = cm_load(b, ref, 1);
        r.u[1] = cm_load(b, ref, 2);
        r.u[2] = cm_load(b, ref, 3);
    }
    return r;
}

// Velocity and density gradient of table node i (wall::gradient_node on the compressible M).
LBM_HD LBM_PART void cgradient_node(const wall::Table& t, const CBuffers& b, int64_t i,
                                      double* G, double* grho) {
    const int64_t ref = t.node_slot[i];
    const double drho = cm_load(b, ref, 0);
    const double c[3] = {cm_load(b, ref, 1), cm_load(b, ref, 2), cm_load(b, ref, 3)};
    const bool modelled = (t.kind[i] & wall::KIND_WALL_MODEL) != 0;
    for (int a = 0; a < 3; ++a) {
        const wall::Nb mn = cneighbour(t, b, i, 2 * a);
        const wall::Nb pl = cneighbour(t, b, i, 2 * a + 1);
        double* g = G + 3 * a;
        for (int k = 0; k < 3; ++k) {
            double v;
            if (modelled && mn.wall && !pl.wall) {
                v = pl.u[k] - c[k];
            } else if (modelled && !mn.wall && pl.wall) {
                v = c[k] - mn.u[k];
            } else if (modelled && mn.wall && pl.wall) {
                v = 0.0;
            } else if (!mn.wall && !pl.wall) {
                v = (pl.u[k] - mn.u[k]) * 0.5;
            } else if (mn.wall && !pl.wall) {
                v = -(wall::FOUR_THIRDS * mn.u[k]) + c[k] + wall::THIRD * pl.u[k];
            } else if (!mn.wall && pl.wall) {
                v = wall::FOUR_THIRDS * pl.u[k] - c[k] - wall::THIRD * mn.u[k];
            } else {
                v = pl.u[k] - mn.u[k];
            }
            g[k] = v;
        }
        const double rm = mn.wall ? drho : mn.drho;
        const double rp = pl.wall ? drho : pl.drho;
        grho[a] = (rp - rm) * 0.5;
    }
}

// Gamma_a of the node stored at `ref` (CompWallSim::defect_flux).
LBM_HD LBM_INLINE double cdefect_flux(const CBuffers& b, int64_t ref, int axis,
                                      const lbm_comp_params& prm) {
    const double rho = 1.0 + cm_load(b, ref, comp::MC_DRHO);
    const double u = cm_load(b, ref, 1 + axis);
    double g = 1.0 - cm_load(b, ref, comp::MC_THETA);
    if (comp::has(prm, LBM_COMP_CUBIC_FD)) g = g - u * u;
    return rho * u * g;
}

// Defect source of table node i (CompWallSim::defect_source): an axis with a solid
// neighbour on either side gets none.
LBM_HD LBM_PART void cdefect_source(const wall::Table& t, const CBuffers& b, int64_t i,
                                      const comp::Mac& m, const lbm_comp_params& prm, double* s) {
    s[0] = 0.0;
    s[1] = 0.0;
    s[2] = 0.0;
    const bool thermal = comp::has(prm, LBM_COMP_CUBIC_FD) || prm.gamma != 1.0;
    if (prm.defect == LBM_COMP_DEFECT_OFF || !thermal) return;
    const double speed = sqrt(m.u[0] * m.u[0] + m.u[1] * m.u[1] + m.u[2] * m.u[2]);
    double beta = 0.0;
    if (prm.defect == LBM_COMP_DEFECT_CHARACTERISTIC) {
        const double mach = speed / comp::sound_speed(m.theta, prm.gamma);
        const double lo = prm.upwind_lo, hi = prm.upwind_hi;
        if (hi > lo) {
            beta = comp::clamp01((mach - lo) / (hi - lo));
        } else if (mach >= lo) {
            beta = 1.0;
        }
    }
    const int64_t ref = t.node_slot[i];
    for (int axis = 0; axis < 3; ++axis) {
        if (t.grad_wall[6 * i + 2 * axis] != wall::NO_WALL ||
            t.grad_wall[6 * i + 2 * axis + 1] != wall::NO_WALL) {
            continue;
        }
        const double gm = cdefect_flux(b, t.grad_ref[6 * i + 2 * axis], axis, prm);
        const double g0 = cdefect_flux(b, ref, axis, prm);
        const double gp = cdefect_flux(b, t.grad_ref[6 * i + 2 * axis + 1], axis, prm);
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

// Collision of table node i (CompWallSim::collide_node): gradient of section 3, sensor, blend
// factor, defect source; a wall-law node (with WALE on) takes the compressible wall-law eddy
// viscosity of 8.6 instead of WALE. The post-collision values go to `post`, and into F at
// t + 1 of a regular cell where the node sends to one (out_slot; AA: the place of the parity).
template <class S>
LBM_HD LBM_PART void kc3_collide(const wall::Table& t, const CTable& ct, const CBuffers& b,
                                   const CParams& cp, const S& st, int64_t i) {
    const lbm_comp_params& prm = cp.prm;
    const int64_t ref = t.node_slot[i];
    const comp::Mac m = cmac(b, ref);
    const double rho = 1.0 + m.drho;
    const double theta = m.theta;
    double G[9], grho[3];
    cgradient_node(t, b, i, G, grho);
    double psi = 0.0, zeta_a = 0.0;
    comp::sensor_of(G, theta, prm, psi, zeta_a);
    double sigma = prm.sigma;
    if (comp::has(prm, LBM_COMP_SCHEDULE)) {
        const double speed = sqrt(m.u[0] * m.u[0] + m.u[1] * m.u[1] + m.u[2] * m.u[2]);
        sigma = fmin(sigma, comp::schedule_at(prm, speed / comp::sound_speed(theta, prm.gamma)));
    }
    if (psi > 0.0) sigma -= (sigma - prm.sigma_shock) * psi;
    // under the wall columns no stress memory, as comp::cell_inputs
    if (prm.sigma_dist > 0.0 && ct.sa_dist[i] < prm.sigma_dist) sigma = 0.0;
    const double nu = comp::kinematic_viscosity(prm, rho, theta);
    lbm_comp_extras ex;
    ex.theta = theta;
    ex.nu = nu;
    cdefect_source(t, b, i, m, prm, ex.source);
    ex.zeta_a = zeta_a;
    ex.sigma = sigma;
    const int64_t fr = wall::f_ref(t, b.w, i);
    double f[Q], out[Q];
    for (int q = 0; q < Q; ++q) f[q] = wall::f_load(st, b.w.f_src, b.w.s_src, fr, q);
    double xb[3];
    const double* x = wall::node_centre(t, prm.force, i, xb);
    lbm_comp_collision col;
    double nu_t;
    const bool sa_model = comp::sa_on(prm);
    const bool sst_model = comp::sst_on(prm);
    const bool wall_law = (t.kind[i] & wall::KIND_WALL_LAW) != 0;
    // with the k-omega SST model the nodes that see the wall keep the wall law's eddy viscosity
    // (CompWallSim::collide_node, turbulence.md 14.5)
    const bool keeps = sst_model ? wall_law && ct.sa_class[i] == SA_GIVEN
                                 : wall_law && (sa_model || prm.c_wale != 0.0);
    if (keeps) {
        const double yp = t.wall_y[i] * b.w.u_tau[i] / b.nu_w[i];
        const double mu_w = b.rho_w[i] * b.nu_w[i];
        const double mu_t = mu_w * sqrt(rho / b.rho_w[i]) * (1.0 + wall::eddy_ratio(cp.law, yp)) -
                            rho * nu;
        nu_t = (mu_t > 0.0 ? mu_t : 0.0) / rho; // f64::max(mu_t, 0.0), NaN to 0
        lbm_comp_params pw = prm;
        pw.c_wale = 0.0;
        ex.nu = nu + nu_t;
        comp::collide(pw, f, ex, G, grho, true, x, out, col);
    } else if (sa_model) {
        // the model's eddy viscosity in a node without a wall function (turbulence.md 4.1)
        nu_t = sa::eddy_viscosity(sa_load(b, prm, ref), nu);
        ex.nu = nu + nu_t;
        comp::collide_with(prm, f, ex, G, grho, true, x, out, col, false);
    } else if (sst_model) {
        // the model's eddy viscosity of the step
        nu_t = prm.sa_scale * *mt_ptr(b, ref, comp::MT_NUT);
        ex.nu = nu + nu_t;
        comp::collide_with(prm, f, ex, G, grho, true, x, out, col, false);
    } else {
        comp::collide(prm, f, ex, G, grho, true, x, out, col);
        nu_t = col.nu_t;
    }
    if (sa_model && ct.sa_class[i] >= SA_CUBIC && i < ct.n_own) {
        // the step of nu~ (WallSim::sa_node_with): a full cell that sees the wall takes the
        // slope of its wall law for the vorticity and its wall curve in the cells that are
        // not full. A device's own nodes only: the nu~ of the nodes it collides for another
        // device (T3) comes from their owner with the wall exchange (wall_kernel.md 8.11),
        // and their stencils may leave the cells the device holds. A wall node keeps the wall
        // distance with DDES too (spec 3.2)
        const uint8_t cls = ct.sa_class[i];
        const double x0 = sa_load(b, prm, ref);
        const double d = ct.sa_dist[i];
        double omega, ks = 0.0;
        if (wall_law) {
            omega = b.tau_w[i] / (rho * (nu + nu_t));
            ks = sa::KAPPA * b.w.u_tau[i] * sqrt(b.rho_w[i] / rho);
        } else {
            omega = sa::vorticity(G);
        }
        double advected, nb[6], far[6];
        if (cls == SA_UPWIND) {
            for (int k = 0; k < 6; ++k) {
                nb[k] = t.grad_wall[6 * i + k] != wall::NO_WALL
                            ? x0
                            : sa_load(b, prm, t.grad_ref[6 * i + k]);
            }
            advected = comp::sa_advect_upwind(nb, m.u, x0);
        } else {
            // a full cell: the only node of its cell, in a patch slot
            const CellRef self = cell_of(ref);
            double dep[3];
            sa::departure(m.u, G, dep);
            if (cls == SA_CUBIC) {
                advected = comp::sa_advect_cubic(b.v, prm, self, dep, x0);
                for (int a = 0; a < 3; ++a) {
                    nb[2 * a] = comp::sa_value(b.v, prm, comp::along(b.v, self, a, -1));
                    nb[2 * a + 1] = comp::sa_value(b.v, prm, comp::along(b.v, self, a, 1));
                }
                comp::sa_second(b.v, prm, self, far);
            } else {
                const uint32_t full = cls == SA_NEAR ? ct.sa_full[i] : 0x7FFFFFFu;
                const double* n = t.frame + wall::FRAME * i;
                double val[27];
                for (int k = 0; k < 27; ++k) {
                    const int dx = k % 3 - 1, dy = (k / 3) % 3 - 1, dz = k / 9 - 1;
                    if ((full >> k) & 1u) {
                        val[k] = comp::sa_value(
                            b.v, prm, comp::cell_at(b.v, self.p, self.c, dx, dy, dz));
                    } else {
                        const double y =
                            d + n[0] * (double)dx + n[1] * (double)dy + n[2] * (double)dz;
                        val[k] = sa::wall_curve(ks, y, d, x0);
                    }
                }
                advected = comp::sa_advect_quadratic(val, dep, x0);
                comp::sa_six(val, nb);
            }
        }
        *nt_ptr(b, ref) =
            sa::step(nu, x0, advected, nb, omega, d, cls == SA_CUBIC ? far : nullptr) /
            prm.sa_scale;
    }
    // ==================== k-omega SST: begin (turbulence.md 14.4)
    if (sst_model && ct.sa_class[i] >= SA_CUBIC && i < ct.n_own) {
        // the step of k and omega (WallSim::sst_node_with) of a node that does not see the
        // wall, from the copies of the step; a device's own nodes only, as for nu~ above
        const uint8_t cls = ct.sa_class[i];
        double own[3];
        sst_load(b, prm, ref, own);
        double advected[2], low[2], k6[6], w6[6], n6[6], kf[6], wf[6], nf[6];
        if (cls == SA_UPWIND) {
            // the six gradient neighbours; a wall face passes the node's own values
            for (int k = 0; k < 6; ++k) {
                double x6[3] = {own[0], own[1], own[2]};
                if (t.grad_wall[6 * i + k] == wall::NO_WALL) {
                    sst_load(b, prm, t.grad_ref[6 * i + k], x6);
                }
                k6[k] = x6[0];
                w6[k] = x6[1];
                n6[k] = x6[2];
            }
            comp::sst_advect_upwind(k6, w6, m.u, own, advected, low);
        } else {
            // a full cell: the only node of its cell, in a patch slot
            const CellRef self = cell_of(ref);
            double dep[3];
            sa::departure(m.u, G, dep);
            comp::sst_six(b.v, prm, self, 1, k6, w6, n6);
            if (cls == SA_CUBIC) {
                comp::sst_advect_cubic(b.v, prm, self, dep, own, advected, low);
                comp::sst_six(b.v, prm, self, 2, kf, wf, nf);
            } else {
                comp::sst_advect_quadratic_at(b.v, prm, self, dep, own, advected, low);
            }
        }
        sst::Node nd;
        nd.nu = nu;
        nd.k = own[0];
        nd.omega = own[1];
        nd.d = ct.sa_dist[i];
        nd.sf = *sst_ptr(b, ref, comp::SST_SF) * comp::sst_rate_unit(prm);
        nd.nut = own[2];
        comp::sst_strain(G, nd.s2, nd.div);
        // a node of the table is at the wall: no shielding function (turbulence.md 14.7)
        nd.fd = 0.0;
        const bool far = cls == SA_CUBIC;
        const sst::Stepped next =
            comp::sst_step_of(prm, nd, advected, low, k6, w6, n6, far ? kf : nullptr,
                              far ? wf : nullptr, far ? nf : nullptr);
        *nt_ptr(b, ref) = next.k;
        *sst_ptr(b, ref, comp::SST_OMEGA) = next.omega * prm.sa_scale;
        *sst_ptr(b, ref, comp::SST_SF) = next.sf * prm.sa_scale;
    }
    // ==================== k-omega SST: end
    // the work of the body force joins the node's E here, where w and u are those of the
    // collision: W V_b (force.md 2.3, F-D1). A copy node's E (T3) is replaced by the owner's in
    // the wall exchange after SWAP (8.11); nothing reads E before the ENERGY stage.
    if (comp::forced(prm) && comp::dual(prm)) {
        int64_t work_e = 0;
        if (!comp::energy_to_fix(col.work * ct.volume[i], work_e)) work_e = comp::ENERGY_NONE;
        comp::add_work(e_ptr(b, ref), work_e);
    }
    double* post = b.w.post + (size_t)Q * i;
    for (int q = 0; q < Q; ++q) post[q] = out[q];
    b.w.nu_t[i] = nu_t;
    uint32_t flags = 0;
    for (int q = 0; q < Q; ++q) {
        const int64_t os = t.out_slot[(size_t)Q * i + q];
        if (os >= 0) {
            put_f(st, b.w.f_dst,
                  b.w.aa != wall::AA_NONE ? wall::aa_link_place(b.w, os, q) : wall::f_index(os, q),
                  q, out[q], prm, flags);
        }
    }
    comp::ci::record(b.v.range, flags);
}

// The step of nu~ of ring cell r from its value x0 of the step (WallSim::sa_node_with of a
// node without a wall function): cubic as an ordinary cell, quadratic, or upwind over its six
// neighbours, which are all nodes. fp64 on both paths.
LBM_HD LBM_PART void sa_ring_step(const CTable& ct, const CBuffers& b,
                                    const lbm_comp_params& prm, CellRef self, int64_t r,
                                    const comp::Mac& m, const double* G, double nu, double x0) {
    const uint8_t cls = ct.sa_ring[r];
    double x1;
    if (cls == SA_CUBIC) {
        x1 = comp::sa_step_cubic(b.v, prm, self, m, G, nu, x0);
    } else {
        double advected, nb[6];
        if (cls == SA_QUADRATIC) {
            double dep[3], val[27];
            sa::departure(m.u, G, dep);
            for (int k = 0; k < 27; ++k) {
                val[k] = comp::sa_value(
                    b.v, prm,
                    comp::cell_at(b.v, self.p, self.c, k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1));
            }
            advected = comp::sa_advect_quadratic(val, dep, x0);
            comp::sa_six(val, nb);
        } else {
            for (int a = 0; a < 3; ++a) {
                nb[2 * a] = comp::sa_value(b.v, prm, comp::along(b.v, self, a, -1));
                nb[2 * a + 1] = comp::sa_value(b.v, prm, comp::along(b.v, self, a, 1));
            }
            advected = comp::sa_advect_upwind(nb, m.u, x0);
        }
        x1 = sa::step(nu, x0, advected, nb, sa::vorticity(G),
                      comp::sa_length(b.v, prm, self, m.u, G, nu, x0));
    }
    comp::sa_store(b.v, prm, self, x1);
}

// ==================== k-omega SST: begin (turbulence.md 14.4)
// The step of k and omega of ring cell r (WallSim::sst_node_with of a node that does not see the
// wall): cubic as an ordinary cell, quadratic, or upwind over its six neighbours, which are all
// nodes. fp64 on both paths.
LBM_HD LBM_PART void sst_ring_step(const CTable& ct, const CBuffers& b,
                                     const lbm_comp_params& prm, CellRef self, int64_t r,
                                     const comp::Mac& m, const double* G, double nu) {
    const uint8_t cls = ct.sa_ring[r];
    if (cls == SA_CUBIC) {
        comp::sst_store(b.v, prm, self, comp::sst_step_cubic(b.v, prm, self, m, G, nu));
        return;
    }
    const double x[2] = {comp::sst_k(b.v, self), comp::sst_omega(b.v, prm, self)};
    double advected[2], low[2], k6[6], w6[6], n6[6];
    comp::sst_six(b.v, prm, self, 1, k6, w6, n6);
    if (cls == SA_QUADRATIC) {
        double dep[3];
        sa::departure(m.u, G, dep);
        comp::sst_advect_quadratic_at(b.v, prm, self, dep, x, advected, low);
    } else {
        comp::sst_advect_upwind(k6, w6, m.u, x, advected, low);
    }
    const sst::Node n =
        comp::sst_node(b.v, prm, self, m.u, G, nu, comp::sa_distance(b.v, self));
    comp::sst_store(b.v, prm, self,
                    comp::sst_step_of(prm, n, advected, low, k6, w6, n6, nullptr, nullptr,
                                      nullptr));
}
// ==================== k-omega SST: end

// Ring cell r: the collision and push of step_comp.h (collide_cell) without the entropy step,
// and the eddy viscosity the links of the cell use. On the integer path the collision and
// push of comp_int.h's collide_cell, again without the entropy step.
template <int L, class S>
LBM_HD LBM_PART void kc3_ring(const CTable& ct, const CBuffers& b, const lbm_comp_params& prm,
                                const S& st, int64_t r) {
    const CellRef self = cell_of(ct.ring_slot[r]);
    const comp::Mac m = comp::load_mac(b.v, self);
    const bool has_grad = comp::has(prm, LBM_COMP_USE_GRAD);
    double G[9], grho[3];
    lbm_comp_extras ex;
    comp::cell_inputs(b.v, self, m, prm, has_grad, G, grho, ex);
    if (int_path(prm)) {
        namespace ci = comp::ci;
        lbm_comp_int_scalars s;
        s.theta = ex.theta;
        s.nu = ex.nu;
        const bool model = comp::sa_on(prm);
        const bool two = comp::sst_on(prm);
        const double x0 = model ? comp::sa_value(b.v, prm, self) : 0.0;
        s.nu_t = model ? sa::eddy_viscosity(x0, ex.nu)
                 : two ? comp::sst_nut(b.v, prm, self)
                       : (has_grad && prm.c_wale != 0.0) ? comp::wale_ref(G, prm.c_wale) : 0.0;
        s.zeta_a = ex.zeta_a;
        s.sigma = ex.sigma;
        for (int a = 0; a < 3; ++a) s.source[a] = ex.source[a];
        s.trace = has_grad ? G[0] + G[4] + G[8] : 0.0;
        uint32_t flags = 0;
        ci::I64 g[9];
        if (has_grad) {
            for (int k = 0; k < 9; ++k) {
                int64_t gk = 0;
                if (!ci::fix(G[k], gk)) {
                    gk = 0;
                    flags |= ci::R4;
                }
                g[k] = ci::I64(gk);
            }
        }
        ci::I64 df[Q], fo[Q];
        ci::load_raw<L>(b.v, self, df);
        double x[3];
        comp::centre_of(b.v, prm, self, x);
        lbm_comp_collision col;
        flags |= ci::collide_scalars(prm, df, s, has_grad ? g : nullptr, x, fo, col);
        // the work of the body force joins E here (force.md 2.3, F-D1), as comp_int.h's
        // collide_cell
        if (comp::forced(prm) && comp::dual(prm)) comp::add_work(b.v.e + ct.ring_slot[r], col.work_e);
        int64_t* dst = static_cast<int64_t*>(b.v.f_dst);
        for (int q = 0; q < Q; ++q) dst[comp::post_at<L>(b.v, self, q)] = fo[q].v;
        b.ring_nu_t[r] = col.nu_t;
        ci::record(b.v.range, flags);
        if (model && r < ct.ring_own) sa_ring_step(ct, b, prm, self, r, m, G, ex.nu, x0);
        if (two && r < ct.ring_own) sst_ring_step(ct, b, prm, self, r, m, G, ex.nu);
        return;
    }
    double f[Q], out[Q], x[3];
    comp::load_f<L>(b.v, st, self, f);
    comp::centre_of(b.v, prm, self, x);
    lbm_comp_collision col;
    if (comp::sa_on(prm)) {
        // a ring cell has no wall function: the model's eddy viscosity, and the step of nu~
        // of its class (cubic as an ordinary cell, quadratic, or upwind over its six
        // neighbours, which are all nodes)
        const double x0 = comp::sa_value(b.v, prm, self);
        const double nu_t = sa::eddy_viscosity(x0, ex.nu);
        lbm_comp_extras exc = ex;
        exc.nu = ex.nu + nu_t;
        comp::collide_with(prm, f, exc, G, grho, has_grad, x, out, col, false);
        col.nu_t = nu_t;
        // (a device's own ring cells only, as the table nodes)
        if (r < ct.ring_own) sa_ring_step(ct, b, prm, self, r, m, G, ex.nu, x0);
    } else if (comp::sst_on(prm)) {
        // the same with the k-omega SST model: the eddy viscosity of the step, then the step of
        // k and omega of the cell's class
        const double nu_t = comp::sst_nut(b.v, prm, self);
        lbm_comp_extras exc = ex;
        exc.nu = ex.nu + nu_t;
        comp::collide_with(prm, f, exc, G, grho, has_grad, x, out, col, false);
        col.nu_t = nu_t;
        if (r < ct.ring_own) sst_ring_step(ct, b, prm, self, r, m, G, ex.nu);
    } else {
        comp::collide(prm, f, ex, G, grho, has_grad, x, out, col);
    }
    for (int q = 0; q < Q; ++q) st.store(b.v.f_dst, comp::post_at<L>(b.v, self, q), out[q]);
    b.ring_nu_t[r] = col.nu_t;
    // the work of the body force joins E here (force.md 2.3, F-D1), as step_comp.h's
    // collide_cell
    if (comp::forced(prm) && comp::dual(prm)) comp::add_work(b.v.e + ct.ring_slot[r], col.work_e);
}

// ------------------------------------------------------------------ C4 reflection

// Gibbs coefficients (a, c, p) of the node stored at `ref` (CompWallSim::gibbs).
LBM_HD LBM_INLINE void cgibbs(const comp::Mac& m, const lbm_comp_params& prm, double& a,
                              double& c, double& p) {
    comp::gibbs(m, prm, a, c, p);
}

// Surfel s (CompWallSim::surfel_reflection, then its part of surfel_mixing; spec 8.1, 8.8):
// the reflected values with the theta weights, the stress tau_w A t^ of its node, p_s u_w and
// T_s; then the mixing slots of the surfel (its overlaps summed per node in entry order), the
// entropy A_in that closes the surfel's energy, and the energy pairs (em, ew) of every slot
// node other than the surfel's own (fixed point; zero for the own node).
LBM_HD LBM_PART void kc4_surfel(const wall::Table& t, const CTable& ct, const CBuffers& b,
                                  const lbm_comp_params& prm, int64_t s) {
    double* r = b.w.sf_refl + (size_t)Q * s;
    double* phi = b.w.sf_phi + 3 * s;
    double* pu = b.sf_pu + 3 * s;
    for (int q = 0; q < Q; ++q) r[q] = 0.0;
    for (int a = 0; a < 3; ++a) {
        phi[a] = 0.0;
        pu[a] = 0.0;
    }
    b.sf_t[s] = 0.0;
    const int64_t e0 = t.sf_start[s], e1 = t.sf_start[s + 1];
    if (e0 == e1) return;
    double wv[Q], gv[Q];
    for (int q = 0; q < Q; ++q) {
        wv[q] = 0.0;
        gv[q] = 0.0;
    }
    double kw = 0.0, rho = 0.0, theta = 0.0;
    double u[3] = {0.0, 0.0, 0.0};
    for (int64_t e = e0; e < e1; ++e) {
        const int p = t.sf_dir[e];
        const int64_t i = t.sf_node[e];
        const double vol = t.sf_vol[e];
        wv[p] += vol;
        gv[p] += vol * b.w.post[(size_t)Q * i + p];
        const double k = vol * dir_weight(p);
        const int64_t ref = t.node_slot[i];
        kw += k;
        rho += k * (1.0 + cm_load(b, ref, comp::MC_DRHO));
        theta += k * cm_load(b, ref, comp::MC_THETA);
        u[0] += k * cm_load(b, ref, 1);
        u[1] += k * cm_load(b, ref, 2);
        u[2] += k * cm_load(b, ref, 3);
    }
    rho = rho / kw;
    theta = theta / kw;
    u[0] = u[0] / kw;
    u[1] = u[1] / kw;
    u[2] = u[2] / kw;
    const double tt = theta / 3.0;
    const int64_t o = t.sf_owner[s];
    const double* uw = t.uw + 3 * (size_t)t.uw_node[o];
    const double* n = t.sf_normal + 3 * s;
    const double ur[3] = {u[0] - uw[0], u[1] - uw[1], u[2] - uw[2]};
    const double un = dot3(ur, n);
    double pe[3][3];
    theta_phi(u[0] - un * n[0], tt, pe[0]);
    theta_phi(u[1] - un * n[1], tt, pe[1]);
    theta_phi(u[2] - un * n[2], tt, pe[2]);
    double wt[Q];
    double mm[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    double sv[3] = {0.0, 0.0, 0.0};
    double pt[3] = {0.0, 0.0, 0.0};
    for (int p = 0; p < Q; ++p) {
        wt[p] = 0.0;
        if (wv[p] <= 0.0) continue;
        wt[p] = theta_weight(p, tt);
        const double c[3] = {wall::cdx(p), wall::cdy(p), wall::cdz(p)};
        const double e = 0.5 * (theta_eq(rho, pe, p) + theta_eq(rho, pe, Q - 1 - p));
        for (int a = 0; a < 3; ++a) {
            sv[a] += wv[p] * wt[p] * c[a];
            pt[a] += (gv[p] - wv[p] * e) * c[a];
            for (int k = 0; k < 3; ++k) mm[a][k] += wv[p] * wt[p] * c[a] * c[k];
        }
    }
    const double* td = b.w.t_dir + 3 * o;
    const double ta = b.tau_w[o] * t.sf_area[s];
    const double ps[3] = {ta * td[0], ta * td[1], ta * td[2]};
    const double ls = sqrt(dot3(sv, sv));
    double nf[3];
    if (ls > 1e-14) {
        nf[0] = -sv[0] / ls;
        nf[1] = -sv[1] / ls;
        nf[2] = -sv[2] / ls;
    } else {
        nf[0] = n[0];
        nf[1] = n[1];
        nf[2] = n[2];
    }
    double t1[3];
    for (int a = 0; a < 3; ++a) t1[a] = td[a] - dot3(td, nf) * nf[a];
    if (dot3(t1, t1) < 1e-20) {
        const double h[3] = {fabs(nf[0]) < 0.9 ? 1.0 : 0.0, fabs(nf[0]) < 0.9 ? 0.0 : 1.0, 0.0};
        for (int a = 0; a < 3; ++a) t1[a] = h[a] - dot3(h, nf) * nf[a];
    }
    const double l1 = sqrt(dot3(t1, t1));
    for (int a = 0; a < 3; ++a) t1[a] = t1[a] / l1;
    const double t2[3] = {nf[1] * t1[2] - nf[2] * t1[1], nf[2] * t1[0] - nf[0] * t1[2],
                          nf[0] * t1[1] - nf[1] * t1[0]};
    double muw[3];
    for (int a = 0; a < 3; ++a) muw[a] = mm[a][0] * uw[0] + mm[a][1] * uw[1] + mm[a][2] * uw[2];
    double pr[3];
    for (int a = 0; a < 3; ++a) pr[a] = pt[a] - 3.0 * rho * muw[a];
    const double* tb[2] = {t1, t2};
    double am[2][2], rhs[2];
    for (int k = 0; k < 2; ++k) {
        const double* v = tb[k];
        double mk[3];
        for (int a = 0; a < 3; ++a) mk[a] = mm[a][0] * v[0] + mm[a][1] * v[1] + mm[a][2] * v[2];
        for (int l = 0; l < 2; ++l) am[k][l] = 6.0 * rho * dot3(tb[l], mk);
        rhs[k] = dot3(v, pr) * 2.0 - dot3(v, ps);
    }
    const double det = am[0][0] * am[1][1] - am[0][1] * am[1][0];
    const double tr = fabs(am[0][0]) + fabs(am[1][1]);
    double v1 = 0.0, v2 = 0.0;
    if (det > 1e-12 * tr * tr) {
        v1 = (am[1][1] * rhs[0] - am[0][1] * rhs[1]) / det;
        v2 = (am[0][0] * rhs[1] - am[1][0] * rhs[0]) / det;
    }
    double uref[3];
    for (int a = 0; a < 3; ++a) uref[a] = uw[a] + v1 * t1[a] + v2 * t2[a];
    for (int p = 0; p < Q; ++p) {
        if (wv[p] <= 0.0) continue;
        r[p] = gv[p] / wv[p] - 6.0 * wt[p] * rho * cdot(p, uref);
    }
    const double pres = rho * theta * wall::THIRD;
    for (int a = 0; a < 3; ++a) {
        phi[a] = ps[a];
        pu[a] = pres * uw[a];
    }
    b.sf_t[s] = tt;

    // the mixing slots: every slot's sums in the order of the surfel's entries
    const int64_t k0 = ct.mx_start[s], k1 = ct.mx_start[s + 1];
    for (int64_t k = k0; k < k1; ++k) {
        double* mk = b.mix + (size_t)MIX * k;
        bool first = true;
        for (int64_t e = e0; e < e1; ++e) {
            if (ct.sf_slot[e] != k) continue;
            const int p = t.sf_dir[e];
            const int64_t i = t.sf_node[e];
            const double vol = t.sf_vol[e];
            const double m_in = vol * (dir_weight(p) + r[p]);
            const double m_out = vol * (dir_weight(p) + b.w.post[(size_t)Q * i + p]);
            const double c[3] = {wall::cdx(p), wall::cdy(p), wall::cdz(p)};
            const double kk = theta_weight(p, tt) * vol;
            if (first) {
                mk[0] = m_in;
                mk[1] = m_out;
                for (int a = 0; a < 3; ++a) {
                    mk[2 + a] = (m_in + m_out) * c[a];
                    mk[5 + a] = kk * c[a];
                }
                first = false;
            } else {
                mk[0] += m_in;
                mk[1] += m_out;
                for (int a = 0; a < 3; ++a) {
                    mk[2 + a] += (m_in + m_out) * c[a];
                    mk[5 + a] += kk * c[a];
                }
            }
        }
    }
    double num = 0.0, den = 0.0;
    for (int64_t k = k0; k < k1; ++k) {
        const double* mk = b.mix + (size_t)MIX * k;
        const comp::Mac m = cmac(b, t.node_slot[ct.mx_node[k]]);
        double ga, gc, gp;
        cgibbs(m, prm, ga, gc, gp);
        const double work = 6.0 * gp * dot3(m.u, mk + 5);
        num += gc * mk[1] * m.a - (mk[0] - mk[1]) * ga + dot3(m.u, mk + 2) - work;
        den += gc * mk[0];
    }
    const double a_in = den > 0.0 ? num / den : 0.0;
    for (int64_t k = k0; k < k1; ++k) {
        int64_t* pair = b.mix_e + 2 * k;
        pair[0] = 0;
        pair[1] = 0;
        const int64_t node = ct.mx_node[k];
        if (node == o) continue;
        const double* mk = b.mix + (size_t)MIX * k;
        const comp::Mac m = cmac(b, t.node_slot[node]);
        double ga, gc, gp;
        cgibbs(m, prm, ga, gc, gp);
        const double work = 6.0 * gp * dot3(m.u, mk + 5);
        const double em = (mk[0] - mk[1]) * ga - dot3(m.u, mk + 2) + work +
                          gc * (mk[0] * a_in - mk[1] * m.a);
        const double ew = 6.0 * dot3(pu, mk + 5);
        int64_t v = 0;
        pair[0] = comp::energy_to_fix(em, v) ? v : comp::FLUX_NONE;
        pair[1] = comp::energy_to_fix(ew, v) ? v : comp::FLUX_NONE;
    }
}

// Reflected values of the directions table node i collects, the momentum it gives the wall
// and the stress it applies (CompWallSim::reflect_surfel_pass, after every surfel, and
// reflect_pass): wall elements: the overlap-weighted mean of the surfels' values, the theta
// bounce-back where no surfel reaches; bounce-back with the theta weights (5.1, D3), at a cut
// node with the mass-neutral lambda. Every other reflected value is zero.
LBM_HD LBM_PART void kc4_reflect(const wall::Table& t, const CBuffers& b, int64_t i) {
    const uint8_t kind = t.kind[i];
    double* refl = b.w.refl + (size_t)Q * i;
    double* ex = b.w.exch + 3 * i;
    double* fr = b.w.fric + 3 * i;
    for (int q = 0; q < Q; ++q) refl[q] = 0.0;
    for (int a = 0; a < 3; ++a) {
        ex[a] = 0.0;
        fr[a] = 0.0;
    }
    if (!(kind & wall::KIND_COLLECT)) return;
    const comp::Mac m = cmac(b, t.node_slot[i]);
    const double rho = 1.0 + m.drho;
    const double tt = m.theta / 3.0;
    const double* post = b.w.post + (size_t)Q * i;
    const int64_t k0 = t.col_start[i], k1 = t.col_start[i + 1];
    if (kind & wall::KIND_SURFEL) {
        double acc[Q], wsum[Q];
        for (int q = 0; q < Q; ++q) {
            acc[q] = 0.0;
            wsum[q] = 0.0;
        }
        for (int64_t e = t.nd_start[i]; e < t.nd_start[i + 1]; ++e) {
            const int p = t.nd_dir[e];
            const double v = t.nd_vol[e];
            acc[p] += v * b.w.sf_refl[(size_t)Q * t.nd_surfel[e] + p];
            wsum[p] += v;
        }
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            const double* uw = t.uw + 3 * (size_t)t.col_uw[k];
            refl[p] = wsum[p] > 0.0 ? acc[p] / t.col_vol[k]
                                    : post[p] - (theta_weight(p, tt) * rho * cdot(p, uw)) * 6.0;
        }
        const int64_t s = t.node_surfel[i];
        if (s != wall::NO_SURFEL) {
            fr[0] = b.w.sf_phi[3 * s];
            fr[1] = b.w.sf_phi[3 * s + 1];
            fr[2] = b.w.sf_phi[3 * s + 2];
        }
    } else if (!(kind & wall::KIND_CUT)) {
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            const double* uw = t.uw + 3 * (size_t)t.col_uw[k];
            refl[p] = post[p] - (theta_weight(p, tt) * rho * cdot(p, uw)) * 6.0;
        }
    } else {
        double num = 0.0, den = 0.0;
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            const double cp = t.col_vol[k];
            const double wp = theta_weight(p, tt);
            num += cp * wp * cdot(p, t.uw + 3 * (size_t)t.col_uw[k]);
            den += cp * wp;
        }
        const double lambda = den > 0.0 ? num / den : 0.0;
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            const double cu = cdot(p, t.uw + 3 * (size_t)t.col_uw[k]) - lambda;
            refl[p] = post[p] - 6.0 * theta_weight(p, tt) * rho * cu;
        }
    }
    for (int64_t k = k0; k < k1; ++k) {
        const int p = t.col_dir[k];
        const double v = t.col_vol[k] * (2.0 * dir_weight(p) + post[p] + refl[p]);
        ex[0] += v * wall::cdx(p);
        ex[1] += v * wall::cdy(p);
        ex[2] += v * wall::cdz(p);
    }
}

// ------------------------------------------------------------------ C5 gather

// F of table node i at t + 1: K6 of section 4 (wall::k6_values, no mass exchange here). What
// a regular cell wrote (IN_REGULAR) moves as its raw slot: on the integer path an exact copy of
// the integer (it was checked when the cell wrote it), on fp64 slots the same bits as a load and
// store. The other values are stored with put_f (the R5 check of the integer path, 8.10).
template <class S>
LBM_HD LBM_PART void kc5_gather(const wall::Table& t, const CBuffers& b,
                                  const lbm_comp_params& prm, const S& st, int64_t i) {
    double dst[Q];
    wall::k6_values(t, b.w, st, i, dst);
    const int64_t ref = t.node_slot[i];
    const int64_t fr = wall::f_ref(t, b.w, i);
    int64_t* f_dst = static_cast<int64_t*>(b.w.f_dst);
    int64_t* s_dst = static_cast<int64_t*>(b.w.s_dst);
    uint32_t flags = 0;
    for (int q = 0; q < Q; ++q) {
        void* to_buf = fr >= 0 ? b.w.f_dst : b.w.s_dst;
        const size_t to = fr >= 0 ? wall::f_index(fr, q) : wall::s_index(fr, q);
        if (t.in_case[(size_t)Q * i + q] == wall::IN_REGULAR) {
            const int64_t* from =
                b.w.aa != wall::AA_NONE && ref >= 0 ? f_dst + wall::aa_link_place(b.w, ref, q)
                : fr >= 0                            ? f_dst + wall::f_index(fr, q)
                                                     : s_dst + wall::s_index(fr, q);
            static_cast<int64_t*>(to_buf)[to] = *from;
        } else {
            put_f(st, to_buf, to, q, dst[q], prm, flags);
        }
    }
    comp::ci::record(b.v.range, flags);
}

// ------------------------------------------------------------------ C6 fluxes

// Energy flux through a mixed face, the +axis face of ring cell l (CompWallSim::face_flux
// with a FaceRec that is not plain): the populations a link counts are left out with their
// pressure work -3 w~_q(T_f) c_q,axis (c_q . (pu)_f), conduction and anti-diffusion scaled
// by `keep`.
template <int L, class S>
LBM_HD LBM_PART bool face_flux_mixed(const comp::View& v, const S& st,
                                       const lbm_comp_params& prm, CellRef l, int axis,
                                       double keep, const uint8_t* excl, int64_t& out) {
    const comp::FaceTerms ft = comp::face_terms(v, prm, l, axis);
    const CellRef r = comp::along(v, l, axis, 1);
    const comp::Mac ml = comp::load_mac(v, l);
    const comp::Mac mr = comp::load_mac(v, r);
    double a_l, c_l, p_l, a_r, c_r, p_r;
    comp::gibbs(ml, prm, a_l, c_l, p_l);
    comp::gibbs(mr, prm, a_r, c_r, p_r);
    double pu_vec[3];
    for (int k = 0; k < 3; ++k) pu_vec[k] = (p_l * ml.u[k] + p_r * mr.u[k]) * 0.5;
    const double t_f = ((ml.theta + mr.theta) * 0.5) / 3.0;
    const double a_f = ft.a;
    const double c_f = ft.c;
    const double* u_f = ft.u;
    double carried = 0.0;
    double work_out = 0.0;
    for (int q = 0; q < Q; ++q) {
        const int cq[3] = {dir_cx(q), dir_cy(q), dir_cz(q)};
        if (cq[axis] == 0) continue;
        const CellRef base = cq[axis] > 0 ? l : r;
        const double sign = cq[axis] > 0 ? 1.0 : -1.0;
        int others[2] = {0, 0};
        int k = 0;
        for (int bb = 0; bb < 3; ++bb) {
            if (bb != axis && cq[bb] != 0) others[k++] = bb;
        }
        const double unit = a_f + (u_f[0] * (double)cq[0] + u_f[1] * (double)cq[1]) +
                            u_f[2] * (double)cq[2];
        const double wq = dir_weight(q);
        for (int subset = 0; subset < (1 << k); ++subset) {
            int back[3] = {0, 0, 0};
            int before = 0;
            for (int i = 0; i < k; ++i) {
                if (subset & (1 << i)) {
                    back[others[i]] = -cq[others[i]];
                    ++before;
                }
            }
            const double weight = comp::path_weight(k, before);
            if (excl[q] & (1 << subset)) {
                work_out -= weight * (3.0 * theta_weight(q, t_f) * sign * cdot(q, pu_vec));
                continue;
            }
            const CellRef x = comp::shifted(v, base, back);
            const double post = st.load(v.f_dst, comp::post_at<L>(v, x, q));
            const double fx = wq + post;
            carried += weight * sign * fx * (unit + c_f * comp::mval(v, x, comp::MC_A));
        }
    }
    return comp::energy_to_fix(carried + keep * ft.anti - (ft.pu + work_out) + keep * ft.heat, out);
}

// Ring cell r: the fluxes through its +x, +y, +z faces (none: zero; plain: step_comp.h's
// face_flux, comp_int.h's on the integer path; mixed: face_flux_mixed).
template <int L, class S>
LBM_HD LBM_PART void kc6_ring(const CTable& ct, const CBuffers& b, const lbm_comp_params& prm,
                                const S& st, int64_t r) {
    const CellRef self = cell_of(ct.ring_slot[r]);
    for (int axis = 0; axis < 3; ++axis) {
        const int64_t code = ct.ring_face[3 * r + axis];
        int64_t f = 0;
        bool ok = true;
        if (code == FACE_PLAIN) {
            ok = int_path(prm) ? comp::ci::face_flux<L>(b.v, prm, self, axis, f)
                               : comp::face_flux<L>(b.v, st, prm, self, axis, f);
        } else if (code >= 0) {
            ok = face_flux_mixed<L>(b.v, st, prm, self, axis, ct.mf_keep[code],
                                    ct.mf_excl + (size_t)Q * code, f);
        }
        b.v.flux[comp::flux_at(self, axis)] = ok ? f : comp::FLUX_NONE;
    }
}

// Table node i: its cell's face fluxes are zero (the links carry its energy).
LBM_HD LBM_INLINE void kc6_node(const wall::Table& t, const CBuffers& b, int64_t i) {
    const int64_t ref = t.node_slot[i];
    if (ref < 0) return;
    const CellRef self = cell_of(ref);
    for (int axis = 0; axis < 3; ++axis) b.v.flux[comp::flux_at(self, axis)] = 0;
}

// The A of the nodes of a link's neighbour list, weighted by their shares; the own A when
// the list is empty (a solid cell).
LBM_HD LBM_INLINE double mean_a(const CBuffers& b, const int64_t* ref, const double* w,
                                int64_t k0, int64_t k1, double own) {
    if (k0 == k1) return own;
    double s = w[k0] * cm_load(b, ref[k0], comp::MC_A);
    for (int64_t k = k0 + 1; k < k1; ++k) s += w[k] * cm_load(b, ref[k], comp::MC_A);
    return s;
}

// Energy flux of link l from its cell a to its cell b (CompWallSim::link_parts, spec 8.2, 4):
// the populations along q and back with a + u . c + c A at the link's mean state, their
// pressure work -6 o w~_q(T) (c . pu), and the link's share 6 w_q o of the anti-diffusion of A
// and of conduction, summed in this order.
template <int L, class S>
LBM_HD LBM_PART void kc6_link(const wall::Table& t, const CTable& ct, const CBuffers& b,
                                const lbm_comp_params& prm, const S& st, int64_t l) {
    const int64_t ia = ct.lk_a[l], ib = ct.lk_b[l];
    const int q = ct.lk_q[l];
    const double o = ct.lk_o[l];
    const comp::Mac ma = cmac(b, mref(t, ct, ia));
    const comp::Mac mb = cmac(b, mref(t, ct, ib));
    double a_a, c_a, p_a, a_b, c_b, p_b;
    comp::gibbs(ma, prm, a_a, c_a, p_a);
    comp::gibbs(mb, prm, a_b, c_b, p_b);
    const double abar = (a_a + a_b) * 0.5;
    const double cbar = (c_a + c_b) * 0.5;
    double ubar[3];
    for (int k = 0; k < 3; ++k) ubar[k] = (ma.u[k] + mb.u[k]) * 0.5;
    const double uc = cdot(q, ubar);
    const double wq = dir_weight(q);
    const double fa = wq + post_of<L>(t, ct, b, st, ia, q);
    const double fb = wq + post_of<L>(t, ct, b, st, ib, Q - 1 - q);
    const double carried = o * (fa * (abar + uc + cbar * ma.a) - fb * (abar - uc + cbar * mb.a));
    const double theta_bar = (ma.theta + mb.theta) * 0.5;
    double pu[3];
    for (int k = 0; k < 3; ++k) pu[k] = (p_a * ma.u[k] + p_b * mb.u[k]) * 0.5;
    const double work = -(o * 6.0 * theta_weight(q, theta_bar / 3.0) * cdot(q, pu));
    const double six = o * 6.0 * wq;
    const double behind =
        mean_a(b, ct.lk_bh_ref, ct.lk_bh_w, ct.lk_bh_start[l], ct.lk_bh_start[l + 1], ma.a);
    const double ahead =
        mean_a(b, ct.lk_ah_ref, ct.lk_ah_w, ct.lk_ah_start[l], ct.lk_ah_start[l + 1], mb.a);
    const double j_a = p_a * (mb.a - behind) * 0.25;
    const double j_b = p_b * (ahead - ma.a) * 0.25;
    const double anti = cbar * six * ((j_a + j_b) * 0.5);
    const double rho_bar = 1.0 + (ma.drho + mb.drho) * 0.5;
    const double nu = comp::kinematic_viscosity(prm, rho_bar, theta_bar);
    const double nu_t = (nu_t_of(t, b, ia) + nu_t_of(t, b, ib)) * 0.5;
    const double kappa = rho_bar * nu / prm.prandtl + rho_bar * nu_t / prm.prandtl_t;
    const double gamma = prm.gamma;
    const double heat = -(gamma / (3.0 * (gamma - 1.0))) * kappa * six * (mb.theta - ma.theta);
    const double total = carried + work + anti + heat;
    int64_t v = 0;
    b.lk_flux[l] = comp::energy_to_fix(total, v) ? v : comp::FLUX_NONE;
}

// ------------------------------------------------------------------ C7 energy

// Adds the energy items of masked cell i to `sum`; false when one is not representable.
LBM_HD LBM_INLINE bool add_items(const CTable& ct, const CBuffers& b, int64_t i, int64_t& sum) {
    bool ok = true;
    for (int64_t e = ct.eg_start[i]; e < ct.eg_start[i + 1]; ++e) {
        const int64_t item = ct.eg_item[e];
        const int64_t k = item >> 2;
        const int64_t kind = item & 3;
        if (kind == EG_INTO || kind == EG_FROM) {
            const int64_t v = b.lk_flux[k];
            if (v == comp::FLUX_NONE) {
                ok = false;
            } else {
                sum = kind == EG_INTO ? comp::wrap_add(sum, v) : comp::wrap_sub(sum, v);
            }
        } else {
            for (int h = 0; h < 2; ++h) {
                const int64_t v = b.mix_e[2 * k + h];
                if (v == comp::FLUX_NONE) {
                    ok = false;
                } else {
                    sum = kind == EG_MIX_INTO ? comp::wrap_add(sum, v) : comp::wrap_sub(sum, v);
                }
            }
        }
    }
    return ok;
}

// V E of table node i (CompWallSim::energy_pass): plus its links and mixing pairs, minus the
// work u_w . F_b of a moving wall, plus the work of the body force times V.
LBM_HD LBM_PART void kc7_node(const wall::Table& t, const CTable& ct, const CBuffers& b,
                                const lbm_comp_params& prm, int64_t i) {
    const int64_t ref = t.node_slot[i];
    int64_t* ep = e_ptr(b, ref);
    int64_t e = *ep;
    int64_t sum = 0;
    bool ok = add_items(ct, b, i, sum) && e != comp::ENERGY_NONE;
    if (ok) e = comp::wrap_add(e, sum);
    const double* uw = t.uw + 3 * (size_t)t.uw_node[i];
    if (ok && (t.kind[i] & wall::KIND_COLLECT) && (uw[0] != 0.0 || uw[1] != 0.0 || uw[2] != 0.0)) {
        const double* fb = b.w.exch + 3 * i;
        int64_t w = 0;
        if (comp::energy_to_fix(-(uw[0] * fb[0] + uw[1] * fb[1] + uw[2] * fb[2]), w)) {
            e = comp::wrap_add(e, w);
        } else {
            ok = false;
        }
    }
    // the work of the body force joined E at the collision (kc3_collide, force.md 2.3, F-D1)
    *ep = ok ? e : comp::ENERGY_NONE;
}

// E of ring cell r: step_comp.h's energy_cell (six faces and the body force) plus its links.
LBM_HD LBM_PART void kc7_ring(const wall::Table& t, const CTable& ct, const CBuffers& b,
                                const lbm_comp_params& prm, int64_t r) {
    const CellRef c = cell_of(ct.ring_slot[r]);
    comp::energy_cell(b.v, prm, c.p, c.c);
    int64_t* ep = b.v.e + ct.ring_slot[r];
    if (*ep == comp::ENERGY_NONE) return;
    int64_t sum = 0;
    if (add_items(ct, b, t.n + r, sum)) {
        *ep = comp::wrap_add(*ep, sum);
    } else {
        *ep = comp::ENERGY_NONE;
    }
}

// Stage numbers of the C API (lbm_wall.h, LBM_WALL_COMP_STAGE_*).
enum CStage : int32_t {
    CSTAGE_MACRO = 1,
    CSTAGE_WALL_FUNCTION = 2,
    CSTAGE_COLLIDE = 3,
    CSTAGE_REFLECT = 4,
    CSTAGE_GATHER = 5,
    CSTAGE_FLUX = 6,
    CSTAGE_ENERGY = 7,
    CSTAGE_SWAP = 8,
};

// The table nodes a stage runs on, the first ones of the table (8.11): MACRO every one,
// WALL_FUNCTION and COLLIDE T0 and T3, REFLECT (the node pass), GATHER, FLUX (the node faces) and
// ENERGY the device's own. The wall elements and the links of a part are all its own work.
LBM_HD LBM_INLINE int64_t stage_nodes(int32_t stage, const CTable& ct, int64_t n) {
    switch (stage) {
    case CSTAGE_MACRO: return n;
    case CSTAGE_WALL_FUNCTION:
    case CSTAGE_COLLIDE: return ct.n_col;
    default: return ct.n_own;
    }
}

// The ring cells a stage runs on: MACRO every one, COLLIDE T0 and T3, FLUX (the faces) and ENERGY
// the own ones, none in the other stages.
LBM_HD LBM_INLINE int64_t stage_rings(int32_t stage, const CTable& ct) {
    switch (stage) {
    case CSTAGE_MACRO: return ct.n_ring;
    case CSTAGE_COLLIDE: return ct.ring_col;
    case CSTAGE_FLUX:
    case CSTAGE_ENERGY: return ct.ring_own;
    default: return 0;
    }
}

} // namespace wall_comp
} // namespace lbm
