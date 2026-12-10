// The wall-node stages of one step (docs/spec/wall_kernel.md section 4), one function per
// node and stage; the CPU loops call them and so does each GPU thread:
//   K1 macroscopic values, K2 wall function, K3 collision, K4 reflection,
//   K5 mass exchange (docs/spec/wall.md appendix A.2), K6 gather (pull-form streaming).
// Every node of a stage is independent; a stage reads only what earlier stages wrote. With
// wall elements (docs/spec/wall.md 5.2) K4 has two passes: K4s reflects every surfel (one
// thread per surfel), then K4 gathers each node's reflected values from its surfels.
//
// The wall stages K2, K4, K5 and K6 follow crates/lbm-wall (WallSim::step and the functions it
// calls, src/sim.rs) operation by operation, so on the same inputs they give the same bits.
// K1 and K3 use the regular kernel's functions (collision.h), which agree with lbm-ref to
// rounding only. The table (wall_kernel.md section 3) comes from
// lbm_wall::WallSim::kernel_table (crates/lbm-wall/src/sim/kernel_table.rs).
//
// Two F buffers, fp64 arithmetic. Storage of a node: `ref` >= 0 is a patch slot `patch * 64
// + cell` of the level's F and M buffers ([P][27][64] and [P][4][64]); `ref` < 0 is node
// -1 - ref of the secondary buffers ([S][27] and [S][4]). The F slots of both, patch and
// secondary, are 8 bytes in the level's storage (storage.h: fp64, or fx64 "store only", W3);
// the stages touch them only through the codec S. M is fp64. The integer path
// (wall_step_int.h) keeps F, M and the post-collision values as int64 of the small format in
// the same 8-byte slots; K2, K4 and K5 then read them through the codec MV = StorageFx64(s).
//
// On a level with one F buffer (AA pattern, docs/spec/layout.md section 8; wall_kernel.md
// section 7) the F of every node, first nodes included, is in two node buffers [n][27]
// (Buffers::s_src and s_dst, node i at -1 - i: f_ref), and the level's F holds at the cells
// of the first nodes only the values passed to and from regular cells, in the places of the
// step's parity (aa_link_place). M is where it is on a two-buffer level.
#pragma once

#include "collision.h"
#include "storage.h"
#include "wall.h"

namespace lbm {
namespace wall {

// Kind bits (lbm_wall::sim::kernel_table::KIND_*).
constexpr uint8_t KIND_COLLECT = 1;    // collects particles in some direction
constexpr uint8_t KIND_WALL_MODEL = 2; // wall-model wall: reflection 5.2, one-sided gradient
constexpr uint8_t KIND_WALL_LAW = 4;   // wall-model node with A > 0: wall function, 5.3 nu_t
constexpr uint8_t KIND_CUT = 8;        // cut node of a no-slip wall (5.1 with lambda)
constexpr uint8_t KIND_MASS = 16;      // node of the mass exchange (wall.md A.2)
constexpr uint8_t KIND_SURFEL = 32;    // wall-model node reflected by the wall elements (5.2)

// How a node receives a direction.
constexpr uint8_t IN_REGULAR = 0; // written by a regular cell
constexpr uint8_t IN_COPY = 1;    // the one sender's post-collision value
constexpr uint8_t IN_REFLECT = 2; // the node's own reflected value
constexpr uint8_t IN_SUM = 3;     // sum over the links plus the collected part

constexpr uint32_t NO_WALL = 0xffffffffu;
constexpr int64_t ADJ_OPEN = -1;
constexpr int64_t NO_SURFEL = -1;
constexpr int GEOM = 7;  // W, M_xx, M_yy, M_zz, M_xy, M_xz, M_yz
constexpr int FRAME = 9; // n, t1, t2

// Constants of lbm-ref's lattice (correctly rounded rationals).
constexpr double THIRD = 1.0 / 3.0;
constexpr double TWO_THIRDS = 2.0 / 3.0;
constexpr double FOUR_THIRDS = 4.0 / 3.0;

// The wall-node table (lbm_wall_table in lbm_wall.h), device pointers on the GPU.
struct Table {
    int64_t n;
    const int64_t* node_slot; // [n]
    const uint8_t* kind;      // [n]
    const uint8_t* in_case;   // [n][27]
    const int64_t* in_start;  // [n * 27 + 1]
    const int64_t* in_node;   // [links]
    const double* in_w;       // [links]
    const double* refl_w;     // [n][27]
    const int64_t* col_start; // [n + 1]
    const uint8_t* col_dir;   // [collected]
    const double* col_vol;    // [collected]
    const uint32_t* col_uw;   // [collected]
    const uint32_t* uw_node;  // [n]
    const double* uw;         // [rows][3]
    const double* geom;       // [n][GEOM]
    const double* frame;      // [n][FRAME]
    const double* cap_inv;    // [n][3]
    const double* wall_y;     // [n]
    const double* area;       // [n]
    const int64_t* sample_ref; // [n]
    const double* sample_y;    // [n]
    const int64_t* grad_ref;   // [n][6]
    const uint32_t* grad_wall; // [n][6]
    const double* mass_g;      // [n][3]
    const double* mass_vbar;   // [n]
    const int64_t* adj_start;  // [n + 1]
    const int64_t* adj_node;   // [edges]
    const double* adj_h;       // [edges][3]
    const int64_t* out_slot;   // [n][27]
    // wall elements (lbm_wall_table)
    int64_t n_surfels;
    const int64_t* sf_owner;    // [n_surfels]
    const double* sf_normal;    // [n_surfels][3]
    const double* sf_area;      // [n_surfels]
    const int64_t* sf_start;    // [n_surfels + 1]
    const int64_t* sf_node;     // [surfel entries]
    const uint8_t* sf_dir;      // [surfel entries]
    const double* sf_vol;       // [surfel entries]
    const int64_t* nd_start;    // [n + 1]
    const int64_t* nd_surfel;   // [node entries]
    const uint8_t* nd_dir;      // [node entries]
    const double* nd_vol;       // [node entries]
    const int64_t* node_surfel; // [n]
    const int32_t* node_cell;   // [n][3]: the cell in the frame of the patch origins
};

// Buffers of one step. The F buffers hold 8-byte slots of the level's storage.
struct Buffers {
    const void* f_src;   // patch F at time t
    void* f_dst;         // patch F at time t + 1
    const void* s_src;   // secondary F [S][27] at time t
    void* s_dst;         // secondary F at time t + 1
    double* m;           // patch M
    double* s_m;         // secondary M [S][4]
    double* post;        // [n][27] post-collision values
    double* refl;        // [n][27] reflected values (collected directions)
    double* u_tau;       // [n] friction velocity
    double* t_dir;       // [n][3] direction of the wall shear stress
    double* x;           // [n][3] rho U of the reflection (5.2a)
    double* exch;        // [n][3] momentum given to the wall
    double* fric;        // [n][3] wall shear stress applied (Phi)
    double* dm;          // [n] mass exchange delta m (5.2a)
    double* drho;        // [n] density increment applied after streaming (5.2a)
    double* nu_t;        // [n] eddy viscosity used by the collision
    double* carry;       // [n] integer path: rounding remainder of K6 (units of 2^-S)
    double* sf_refl;     // [n_surfels][27] reflected values of the surfels (K4s)
    double* sf_phi;      // [n_surfels][3] wall shear stress of the surfels (Phi, K4s)
    // AA_NONE on a level with two F buffers. On a level with one (wall_kernel.md section 7):
    // AA_EVEN or AA_ODD, the parity of the step; f_src and f_dst are then both the level's F,
    // s_src and s_dst the node buffers [n][27], and nbr the level's neighbour table.
    int32_t aa;
    const nbr_t* nbr;
};

// Buffers::aa (lbm_wall_params::aa_step).
constexpr int32_t AA_NONE = 0;
constexpr int32_t AA_EVEN = 1;
constexpr int32_t AA_ODD = 2;

struct StepParams {
    Params prm;
    Spalding law;
};

LBM_HD LBM_INLINE size_t f_index(int64_t slot, int q) {
    return (size_t)(slot >> 6) * F_PER_PATCH + (size_t)q * PATCH_CELLS + (size_t)(slot & 63);
}

LBM_HD LBM_INLINE size_t m_index(int64_t slot, int k) {
    return (size_t)(slot >> 6) * M_PER_PATCH + (size_t)k * PATCH_CELLS + (size_t)(slot & 63);
}

// Index of direction q of a secondary node `ref` < 0 in [S][27].
LBM_HD LBM_INLINE size_t s_index(int64_t ref, int q) { return (size_t)(-1 - ref) * Q + q; }

// The centre of table node i (its cell's) in level-0 cells, into x, with LBM_FORCE_FIELD:
// (node_cell + 1/2) 2^-l, the bits of force::centre (docs/spec/force.md 2.4, F-D2). Null
// otherwise: the position is not read then.
LBM_HD LBM_INLINE const double* node_centre(const Table& t, const lbm_force_step& s, int64_t i,
                                            double* x) {
    if ((s.kind & LBM_FORCE_FIELD) == 0) return nullptr;
    const int32_t* c = t.node_cell + 3 * i;
    for (int a = 0; a < 3; ++a) x[a] = ((double)c[a] + 0.5) * s.cell;
    return x;
}

// The storage of the F of node i for f_load and f_store: its patch slot or secondary node on
// a two-buffer level, node i of the node buffers on a one-buffer level.
LBM_HD LBM_INLINE int64_t f_ref(const Table& t, const Buffers& b, int64_t i) {
    return b.aa != AA_NONE ? -1 - i : t.node_slot[i];
}

// The patch slot of the cell at offset (dx, dy, dz), each in -1..1, from patch slot `slot`
// (offset_cell of aa_layout.h); -1 when its patch is missing.
LBM_HD LBM_INLINE int64_t offset_slot(const nbr_t* nbr, int64_t slot, int dx, int dy, int dz) {
    const int64_t p = slot >> 6;
    const int c = (int)(slot & 63);
    const int x = (c & 3) + dx, y = ((c >> 2) & 3) + dy, z = (c >> 4) + dz;
    const int s = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    const int64_t pn = (int64_t)nbr[(size_t)p * NBR + s];
    return pn < 0 ? -1 : pn * PATCH_CELLS + ((x & 3) + 4 * (y & 3) + 16 * (z & 3));
}

// One-buffer level: the element of the level's F that carries the value moving along q into
// the cell of patch slot `to` from the cell to - c_q in this step (layout.md section 8: the
// step writes it there, the next step reads it there): F[to][q] on an odd step,
// F[to - c_q][26 - q] on an even one. For the links of a wall node with a regular cell both
// cells are on the level.
LBM_HD LBM_INLINE size_t aa_link_place(const Buffers& b, int64_t to, int q) {
    if (b.aa == AA_ODD) return f_index(to, q);
    return f_index(offset_slot(b.nbr, to, -dir_cx(q), -dir_cy(q), -dir_cz(q)), Q - 1 - q);
}

template <class S>
LBM_HD LBM_INLINE double f_load(const S& st, const void* f, const void* s, int64_t ref, int q) {
    return ref >= 0 ? st.load(f, f_index(ref, q)) : st.load(s, s_index(ref, q));
}

template <class S>
LBM_HD LBM_INLINE void f_store(const S& st, void* f, void* s, int64_t ref, int q, double v) {
    if (ref >= 0) {
        st.store(f, f_index(ref, q), v);
    } else {
        st.store(s, s_index(ref, q), v);
    }
}

// Value k of M of node `ref` through the value codec MV.
template <class MV>
LBM_HD LBM_INLINE double m_load(const MV& mv, const Buffers& b, int64_t ref, int k) {
    return ref >= 0 ? mv.load(b.m, m_index(ref, k)) : mv.load(b.s_m, (size_t)(-1 - ref) * MACRO + k);
}

LBM_HD LBM_INLINE double m_load(const Buffers& b, int64_t ref, int k) {
    return m_load(StorageFp64{}, b, ref, k);
}

LBM_HD LBM_INLINE void m_store(const Buffers& b, int64_t ref, int k, double v) {
    if (ref >= 0) {
        b.m[m_index(ref, k)] = v;
    } else {
        b.s_m[(size_t)(-1 - ref) * MACRO + k] = v;
    }
}

// Table-node order <-> storage of node i: F (width 27) or M (width 4) of `ref` =
// node_slot[i], the patch buffer for ref >= 0 and the secondary buffer otherwise, through
// codec S (StorageFp64 for M).
template <class S>
LBM_HD LBM_INLINE void scatter_node(const int64_t* node_slot, int64_t i, int width, const S& st,
                                    const double* src, void* patch, void* sec) {
    const int64_t ref = node_slot[i];
    for (int k = 0; k < width; ++k) {
        const double v = src[(size_t)width * i + k];
        if (ref >= 0) {
            st.store(patch, width == Q ? f_index(ref, k) : m_index(ref, k), v);
        } else {
            st.store(sec, (size_t)(-1 - ref) * width + k, v);
        }
    }
}

template <class S>
LBM_HD LBM_INLINE void gather_node(const int64_t* node_slot, int64_t i, int width, const S& st,
                                   const void* patch, const void* sec, double* dst) {
    const int64_t ref = node_slot[i];
    for (int k = 0; k < width; ++k) {
        dst[(size_t)width * i + k] =
            ref >= 0 ? st.load(patch, width == Q ? f_index(ref, k) : m_index(ref, k))
                     : st.load(sec, (size_t)(-1 - ref) * width + k);
    }
}

// c_q as fp64.
LBM_HD LBM_INLINE double cdx(int q) { return (double)dir_cx(q); }
LBM_HD LBM_INLINE double cdy(int q) { return (double)dir_cy(q); }
LBM_HD LBM_INLINE double cdz(int q) { return (double)dir_cz(q); }

// ------------------------------------------------------------------ K1 macroscopic values

// drho and u of node i from its own distribution, into its M.
template <class S>
LBM_HD LBM_INLINE void k1_macro(const Table& t, const Buffers& b, const Params& prm, const S& st,
                                int64_t i) {
    const int64_t ref = t.node_slot[i];
    const int64_t fr = f_ref(t, b, i);
    double f[Q];
    for (int q = 0; q < Q; ++q) f[q] = f_load(st, b.f_src, b.s_src, fr, q);
    double xb[3];
    const CellMacro mac = macro_of(raw_moments(f), prm, node_centre(t, prm.force, i, xb));
    m_store(b, ref, 0, mac.drho);
    m_store(b, ref, 1, mac.ux);
    m_store(b, ref, 2, mac.uy);
    m_store(b, ref, 3, mac.uz);
}

// ------------------------------------------------------------------ K2 wall function

// Friction velocity and stress direction of node i (WallSim::wall_function); M through MV.
template <class MV>
LBM_HD LBM_INLINE void k2_wall_function(const Table& t, const Buffers& b, const StepParams& sp,
                                        const MV& mv, int64_t i) {
    double* td = b.t_dir + 3 * i;
    if (!(t.kind[i] & KIND_WALL_LAW)) {
        b.u_tau[i] = 0.0;
        td[0] = 0.0;
        td[1] = 0.0;
        td[2] = 0.0;
        return;
    }
    const double* n = t.frame + FRAME * i;
    const int64_t s = t.sample_ref[i];
    const double* uw = t.uw + 3 * (size_t)t.uw_node[i];
    const double ur0 = m_load(mv, b, s, 1) - uw[0];
    const double ur1 = m_load(mv, b, s, 2) - uw[1];
    const double ur2 = m_load(mv, b, s, 3) - uw[2];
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
    b.u_tau[i] = u_tau(sp.law, speed, t.sample_y[i], sp.prm.nu);
}

// ------------------------------------------------------------------ K3 collision

// A gradient neighbour: a node with its M, or a solid wall moving with u.
struct Nb {
    bool wall;
    double drho;
    double u[3];
};

LBM_HD LBM_INLINE Nb neighbour(const Table& t, const Buffers& b, int64_t i, int k) {
    Nb r;
    const uint32_t w = t.grad_wall[6 * i + k];
    if (w != NO_WALL) {
        const double* u = t.uw + 3 * (size_t)w;
        r.wall = true;
        r.drho = 0.0;
        r.u[0] = u[0];
        r.u[1] = u[1];
        r.u[2] = u[2];
    } else {
        const int64_t ref = t.grad_ref[6 * i + k];
        r.wall = false;
        r.drho = m_load(b, ref, 0);
        r.u[0] = m_load(b, ref, 1);
        r.u[1] = m_load(b, ref, 2);
        r.u[2] = m_load(b, ref, 3);
    }
    return r;
}

// Velocity and density gradient of node i from the stored M (WallSim::gradient with
// lbm_ref::gradient_row and density_slope): G[3 a + k] = d u_k / d x_a, grho[a] = d rho / d x_a.
LBM_HD LBM_INLINE void gradient_node(const Table& t, const Buffers& b, int64_t i, double* G,
                                     double* grho) {
    const int64_t ref = t.node_slot[i];
    const double drho = m_load(b, ref, 0);
    const double c[3] = {m_load(b, ref, 1), m_load(b, ref, 2), m_load(b, ref, 3)};
    const bool modelled = (t.kind[i] & KIND_WALL_MODEL) != 0;
    for (int a = 0; a < 3; ++a) {
        const Nb mn = neighbour(t, b, i, 2 * a);
        const Nb pl = neighbour(t, b, i, 2 * a + 1);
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
                v = -(FOUR_THIRDS * mn.u[k]) + c[k] + THIRD * pl.u[k];
            } else if (!mn.wall && pl.wall) {
                v = FOUR_THIRDS * pl.u[k] - c[k] - THIRD * mn.u[k];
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

// Collision of node i (WallSim::collide_node): gradient from the stored M, eddy viscosity
// of the wall law (5.3) in wall-model nodes with a wall area, WALE elsewhere, the operator of
// collision.h. The post-collision values go to `post`, and directly into F at t + 1 of a
// regular cell where the node sends to one (wall_kernel.md 2.2; on a one-buffer level into
// the place of the step's parity, section 7).
template <class S>
LBM_HD LBM_INLINE void k3_collide(const Table& t, const Buffers& b, const StepParams& sp,
                                  const S& st, int64_t i) {
    const Params& prm = sp.prm;
    const int64_t fr = f_ref(t, b, i);
    const bool has_grad = prm.use_grad != 0;
    double G[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double grho[3] = {0.0, 0.0, 0.0};
    if (has_grad) gradient_node(t, b, i, G, grho);
    double f[Q];
    for (int q = 0; q < Q; ++q) f[q] = f_load(st, b.f_src, b.s_src, fr, q);
    const RawMoments mo = raw_moments(f);
    double xb[3];
    const CellMacro mac = macro_of(mo, prm, node_centre(t, prm.force, i, xb));
    const bool wall_law = (t.kind[i] & KIND_WALL_LAW) != 0;
    CollideInfo info;
    double out[Q];
    collide_moments_with(
        mo, mac, G, grho, has_grad,
        [&] {
            if (has_grad && prm.c_wale != 0.0) {
                if (wall_law) {
                    const double yp = t.wall_y[i] * b.u_tau[i] / prm.nu;
                    return prm.nu * eddy_ratio(sp.law, yp);
                }
                return wale_viscosity(G, prm.c_wale);
            }
            return 0.0;
        },
        prm, out, info);
    // aimed at the momentum change rho (u - w) of the force's kick (force.md 2.2)
    double kick[3];
    kick_of(mac, kick);
    post_correction(f, info.rho, kick, out);
    double* post = b.post + (size_t)Q * i;
    for (int q = 0; q < Q; ++q) post[q] = out[q];
    b.nu_t[i] = info.nu_t;
    for (int q = 0; q < Q; ++q) {
        const int64_t os = t.out_slot[(size_t)Q * i + q];
        if (os >= 0) {
            st.store(b.f_dst, b.aa != AA_NONE ? aa_link_place(b, os, q) : f_index(os, q), out[q]);
        }
    }
}

// ------------------------------------------------------------------ K4 reflection

// lbm_ref::equilibrium of direction q (deviation from the weight).
LBM_HD LBM_INLINE double equilibrium_q(double rho, const double (*phi)[3], int q) {
    return rho * phi[0][dir_cx(q) + 1] * phi[1][dir_cy(q) + 1] * phi[2][dir_cz(q) + 1] -
           dir_weight(q);
}

LBM_HD LBM_INLINE void phi_of(double v, double* p) {
    p[0] = (v * v - v + THIRD) * 0.5;
    p[1] = TWO_THIRDS - v * v;
    p[2] = (v * v + v + THIRD) * 0.5;
}

LBM_HD LBM_INLINE double dot3(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Half-way bounce-back of direction p with the wall velocity u (lbm-wall's bounce).
LBM_HD LBM_INLINE double bounce_q(double value, int p, double rho, const double* u) {
    double cu = 0.0;
    if (dir_cx(p) == 1) cu += u[0];
    if (dir_cx(p) == -1) cu -= u[0];
    if (dir_cy(p) == 1) cu += u[1];
    if (dir_cy(p) == -1) cu -= u[1];
    if (dir_cz(p) == 1) cu += u[2];
    if (dir_cz(p) == -1) cu -= u[2];
    return value - (dir_weight(p) * rho * cu) * 6.0;
}

// ------------------------------------------------------------------ K4s wall elements

// Reflection of surfel s (docs/spec/wall.md 5.2; WallSim::surfel_reflection): the particles
// of its overlaps are reflected as at a plane wall with one tangential system, the even part
// of the equilibrium at the gathered velocity (its normal part relative to the wall taken
// out) in P~ and a tangent frame normal to the gathered first moment s~. Writes the reflected
// value of every direction it gathers to sf_refl (zero elsewhere) and the wall shear stress
// Phi = rho u_tau^2 A t^ (u_tau and t^ of the owner node) to sf_phi. M and the
// post-collision values through MV.
template <class MV>
LBM_HD LBM_INLINE void k4_surfel(const Table& t, const Buffers& b, const MV& mv, int64_t s) {
    double* r = b.sf_refl + (size_t)Q * s;
    double* phi = b.sf_phi + 3 * s;
    for (int q = 0; q < Q; ++q) r[q] = 0.0;
    phi[0] = 0.0;
    phi[1] = 0.0;
    phi[2] = 0.0;
    const int64_t e0 = t.sf_start[s], e1 = t.sf_start[s + 1];
    if (e0 == e1) return;
    // gathered volumes and values, and the gathered density and velocity
    double wv[Q], gv[Q];
    for (int q = 0; q < Q; ++q) {
        wv[q] = 0.0;
        gv[q] = 0.0;
    }
    double kw = 0.0, rho = 0.0;
    double u[3] = {0.0, 0.0, 0.0};
    for (int64_t e = e0; e < e1; ++e) {
        const int p = t.sf_dir[e];
        const int64_t i = t.sf_node[e];
        const double vol = t.sf_vol[e];
        wv[p] += vol;
        gv[p] += vol * mv.load(b.post, (size_t)Q * i + p);
        const double k = vol * dir_weight(p);
        const int64_t ref = t.node_slot[i];
        kw += k;
        rho += k * (1.0 + m_load(mv, b, ref, 0));
        u[0] += k * m_load(mv, b, ref, 1);
        u[1] += k * m_load(mv, b, ref, 2);
        u[2] += k * m_load(mv, b, ref, 3);
    }
    rho = rho / kw;
    u[0] = u[0] / kw;
    u[1] = u[1] / kw;
    u[2] = u[2] / kw;
    const int64_t o = t.sf_owner[s];
    const double* uw = t.uw + 3 * (size_t)t.uw_node[o];
    const double* n = t.sf_normal + 3 * s;
    // even part of the equilibrium at the gathered velocity, normal part relative to the wall
    // taken out
    const double un = (u[0] - uw[0]) * n[0] + (u[1] - uw[1]) * n[1] + (u[2] - uw[2]) * n[2];
    double pe[3][3];
    phi_of(u[0] - un * n[0], pe[0]);
    phi_of(u[1] - un * n[1], pe[1]);
    phi_of(u[2] - un * n[2], pe[2]);
    double mm[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    double st[3] = {0.0, 0.0, 0.0};
    double pt[3] = {0.0, 0.0, 0.0};
    for (int p = 0; p < Q; ++p) {
        if (wv[p] <= 0.0) continue;
        const double c[3] = {cdx(p), cdy(p), cdz(p)};
        const double e =
            0.5 * (equilibrium_q(rho, pe, p) + equilibrium_q(rho, pe, Q - 1 - p));
        for (int a = 0; a < 3; ++a) {
            st[a] += wv[p] * dir_weight(p) * c[a];
            pt[a] += (gv[p] - wv[p] * e) * c[a];
            for (int k = 0; k < 3; ++k) mm[a][k] += wv[p] * dir_weight(p) * c[a] * c[k];
        }
    }
    const double* td = b.t_dir + 3 * o;
    const double ut = b.u_tau[o];
    const double area = t.sf_area[s];
    const double ps[3] = {rho * ut * ut * area * td[0], rho * ut * ut * area * td[1],
                          rho * ut * ut * area * td[2]};
    // frame normal to s~ (no mass exchange at a wall at rest)
    const double ls = sqrt(dot3(st, st));
    double nf[3];
    if (ls > 1e-14) {
        nf[0] = -st[0] / ls;
        nf[1] = -st[1] / ls;
        nf[2] = -st[2] / ls;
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
        const double g = gv[p] / wv[p];
        const double cu = cdx(p) * uref[0] + cdy(p) * uref[1] + cdz(p) * uref[2];
        r[p] = g - 6.0 * dir_weight(p) * rho * cu;
    }
    phi[0] = ps[0];
    phi[1] = ps[1];
    phi[2] = ps[2];
}

// Reflected values of the directions node i collects, the momentum it gives the wall, the
// wall shear stress it applies and rho U for the mass exchange. Wall elements
// (WallSim::reflect_surfel, after K4s): the overlap-weighted mean of the surfels' values,
// bounce-back where no surfel reaches, the stress of the node's own surfel. The node
// reflection of wall.md appendix A (WallSim::reflect_variant with WallModelVariant::SPEC and
// no groups: wm3, the 2 x 2 tangential system, reflect_uref). No-slip walls:
// WallSim::reflect. M and the post-collision values through MV.
template <class MV>
LBM_HD LBM_INLINE void k4_reflect(const Table& t, const Buffers& b, const MV& mv, int64_t i) {
    const uint8_t kind = t.kind[i];
    double* xo = b.x + 3 * i;
    double* ex = b.exch + 3 * i;
    double* fr = b.fric + 3 * i;
    xo[0] = 0.0;
    xo[1] = 0.0;
    xo[2] = 0.0;
    ex[0] = 0.0;
    ex[1] = 0.0;
    ex[2] = 0.0;
    fr[0] = 0.0;
    fr[1] = 0.0;
    fr[2] = 0.0;
    if (!(kind & KIND_COLLECT)) return;
    const int64_t ref = t.node_slot[i];
    const double drho = m_load(mv, b, ref, 0);
    const double rho = 1.0 + drho;
    double post[Q];
    for (int q = 0; q < Q; ++q) post[q] = mv.load(b.post, (size_t)Q * i + q);
    double* refl = b.refl + (size_t)Q * i;
    const int64_t k0 = t.col_start[i], k1 = t.col_start[i + 1];
    if (kind & KIND_SURFEL) {
        double acc[Q], wsum[Q];
        for (int q = 0; q < Q; ++q) {
            acc[q] = 0.0;
            wsum[q] = 0.0;
        }
        for (int64_t e = t.nd_start[i]; e < t.nd_start[i + 1]; ++e) {
            const int p = t.nd_dir[e];
            const double v = t.nd_vol[e];
            acc[p] += v * b.sf_refl[(size_t)Q * t.nd_surfel[e] + p];
            wsum[p] += v;
        }
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            // no surfel in reach: bounce-back with the wall velocity
            refl[p] = wsum[p] > 0.0 ? acc[p] / t.col_vol[k]
                                    : bounce_q(post[p], p, rho, t.uw + 3 * (size_t)t.col_uw[k]);
        }
        const int64_t s = t.node_surfel[i];
        if (s != NO_SURFEL) {
            fr[0] = b.sf_phi[3 * s];
            fr[1] = b.sf_phi[3 * s + 1];
            fr[2] = b.sf_phi[3 * s + 2];
        }
    } else if (kind & KIND_WALL_MODEL) {
        const double* uw = t.uw + 3 * (size_t)t.uw_node[i];
        const double* gm = t.geom + GEOM * i;
        const double* fm = t.frame + FRAME * i;
        const double n[3] = {fm[0], fm[1], fm[2]};
        const double t1[3] = {fm[3], fm[4], fm[5]};
        const double t2[3] = {fm[6], fm[7], fm[8]};
        const double wsum = gm[0];
        const double mm[3][3] = {{gm[1], gm[4], gm[5]}, {gm[4], gm[2], gm[6]}, {gm[5], gm[6], gm[3]}};
        // collected momentum
        double pt[3] = {0.0, 0.0, 0.0};
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            const double cp = t.col_vol[k];
            const double d = cp * (post[p] - drho * dir_weight(p));
            pt[0] += d * cdx(p);
            pt[1] += d * cdy(p);
            pt[2] += d * cdz(p);
        }
        // less the even part of the node's equilibrium
        if (wsum > 0.0) {
            double ph[3][3];
            phi_of(m_load(mv, b, ref, 1), ph[0]);
            phi_of(m_load(mv, b, ref, 2), ph[1]);
            phi_of(m_load(mv, b, ref, 3), ph[2]);
            for (int64_t k = k0; k < k1; ++k) {
                const int p = t.col_dir[k];
                const double cp = t.col_vol[k];
                const double e =
                    0.5 * (equilibrium_q(rho, ph, p) + equilibrium_q(rho, ph, Q - 1 - p)) -
                    drho * dir_weight(p);
                pt[0] -= cp * e * cdx(p);
                pt[1] -= cp * e * cdy(p);
                pt[2] -= cp * e * cdz(p);
            }
        }
        // wall shear stress of the wall function, given in proportion to the node's
        // tangential capacity (5.2): Phi = rho u_tau^2 M_tt z, z = P(n)^-1 t^
        const double* td = b.t_dir + 3 * i;
        const double ut2 = b.u_tau[i] * b.u_tau[i];
        double phi[3] = {0.0, 0.0, 0.0};
        double uref[3] = {uw[0], uw[1], uw[2]};
        if (wsum > 0.0) {
            double m6[3][3];
            for (int r = 0; r < 3; ++r) {
                for (int k = 0; k < 3; ++k) m6[r][k] = 6.0 * rho * (mm[r][k] - 0.0);
            }
            // a_ij = t_j . (6 rho M) t_i for the tangent basis
            double mt1[3], mt2[3];
            for (int r = 0; r < 3; ++r) {
                mt1[r] = m6[r][0] * t1[0] + m6[r][1] * t1[1] + m6[r][2] * t1[2];
                mt2[r] = m6[r][0] * t2[0] + m6[r][1] * t2[1] + m6[r][2] * t2[2];
            }
            const double a00 = t1[0] * mt1[0] + t1[1] * mt1[1] + t1[2] * mt1[2];
            const double a01 = t2[0] * mt1[0] + t2[1] * mt1[1] + t2[2] * mt1[2];
            const double a11 = t2[0] * mt2[0] + t2[1] * mt2[1] + t2[2] * mt2[2];
            // the stress part of the reflection velocity, -(u_tau^2 / 6) z
            const double* ci = t.cap_inv + 3 * i;
            const double s1 = td[0] * t1[0] + td[1] * t1[1] + td[2] * t1[2];
            const double s2 = td[0] * t2[0] + td[1] * t2[1] + td[2] * t2[2];
            const double z1 = ci[0] * s1 + ci[1] * s2;
            const double z2 = ci[1] * s1 + ci[2] * s2;
            const double kk = ut2 / 6.0;
            const double up0 = -(kk * z1), up1 = -(kk * z2);
            const double f1 = a00 * z1 + a01 * z2;
            const double f2 = a01 * z1 + a11 * z2;
            for (int c = 0; c < 3; ++c) phi[c] = kk * (f1 * t1[c] + f2 * t2[c]);
            double p2[3];
            for (int r = 0; r < 3; ++r) {
                p2[r] = 2.0 * (pt[r] - 3.0 * rho * (mm[r][0] * uw[0] + mm[r][1] * uw[1] +
                                                    mm[r][2] * uw[2]));
            }
            // the right side carries no stress (it is in up); the zero vector keeps the
            // arithmetic of lbm-wall
            const double zero[3] = {0.0, 0.0, 0.0};
            const double r0 = (p2[0] * t1[0] + p2[1] * t1[1] + p2[2] * t1[2]) -
                              (zero[0] * t1[0] + zero[1] * t1[1] + zero[2] * t1[2]);
            const double r1 = (p2[0] * t2[0] + p2[1] * t2[1] + p2[2] * t2[2]) -
                              (zero[0] * t2[0] + zero[1] * t2[1] + zero[2] * t2[2]);
            const double tr = fabs(a00) + fabs(a11);
            const double det = a00 * a11 - a01 * a01;
            if (det > 1e-12 * tr * tr) {
                const double v0 = (a11 * r0 - a01 * r1) / det;
                const double v1 = (a00 * r1 - a01 * r0) / det;
                const double v2 = 0.0;
                for (int c = 0; c < 3; ++c) {
                    uref[c] = uw[c] + (v0 + up0) * t1[c] + (v1 + up1) * t2[c] + v2 * n[c];
                }
            } else {
                for (int c = 0; c < 3; ++c) uref[c] = uw[c] + up0 * t1[c] + up1 * t2[c];
            }
        } else {
            const double tau = rho * b.u_tau[i] * b.u_tau[i];
            for (int c = 0; c < 3; ++c) phi[c] = tau * t.area[i] * td[c];
        }
        // reflection with uref (no mass-neutral term)
        const double lambda = 0.0;
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            const double cu = cdx(p) * uref[0] + cdy(p) * uref[1] + cdz(p) * uref[2];
            refl[p] = post[p] - 6.0 * dir_weight(p) * rho * (cu - lambda);
        }
        xo[0] = rho * uref[0];
        xo[1] = rho * uref[1];
        xo[2] = rho * uref[2];
        fr[0] = phi[0];
        fr[1] = phi[1];
        fr[2] = phi[2];
    } else if (!(kind & KIND_CUT)) {
        // half-way bounce-back (lbm-wall's bounce)
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            refl[p] = bounce_q(post[p], p, rho, t.uw + 3 * (size_t)t.col_uw[k]);
        }
    } else {
        // cut node: moving-wall term with the mass-neutral lambda (5.1)
        double num = 0.0, den = 0.0;
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            const double cp = t.col_vol[k];
            const double* u = t.uw + 3 * (size_t)t.col_uw[k];
            num += cp * dir_weight(p) * (cdx(p) * u[0] + cdy(p) * u[1] + cdz(p) * u[2]);
            den += cp * dir_weight(p);
        }
        const double lambda = den > 0.0 ? num / den : 0.0;
        for (int64_t k = k0; k < k1; ++k) {
            const int p = t.col_dir[k];
            const double* u = t.uw + 3 * (size_t)t.col_uw[k];
            const double cu = (cdx(p) * u[0] + cdy(p) * u[1] + cdz(p) * u[2]) - lambda;
            refl[p] = post[p] - 6.0 * dir_weight(p) * rho * cu;
        }
    }
    // momentum given to the wall
    for (int64_t k = k0; k < k1; ++k) {
        const int p = t.col_dir[k];
        const double v = t.col_vol[k] * (2.0 * dir_weight(p) + post[p] + refl[p]);
        ex[0] += v * cdx(p);
        ex[1] += v * cdy(p);
        ex[2] += v * cdz(p);
    }
}

// ------------------------------------------------------------------ K5 mass exchange

// delta m_i = 6 (g_i . X_i - sum_e h_e . X_e), X_e the pair mean (5.2a).
LBM_HD LBM_INLINE void k5_mass(const Table& t, const Buffers& b, int64_t i) {
    if (!(t.kind[i] & KIND_MASS)) {
        b.dm[i] = 0.0;
        return;
    }
    const double* xi = b.x + 3 * i;
    const double* g = t.mass_g + 3 * i;
    double acc = g[0] * xi[0] + g[1] * xi[1] + g[2] * xi[2];
    for (int64_t e = t.adj_start[i]; e < t.adj_start[i + 1]; ++e) {
        const int64_t j = t.adj_node[e];
        const double* h = t.adj_h + 3 * e;
        double xe0, xe1, xe2;
        if (j == ADJ_OPEN) {
            xe0 = xi[0];
            xe1 = xi[1];
            xe2 = xi[2];
        } else {
            const double* xj = b.x + 3 * j;
            xe0 = 0.5 * (xi[0] + xj[0]);
            xe1 = 0.5 * (xi[1] + xj[1]);
            xe2 = 0.5 * (xi[2] + xj[2]);
        }
        acc -= h[0] * xe0 + h[1] * xe1 + h[2] * xe2;
    }
    b.dm[i] = 6.0 * acc;
}

// ------------------------------------------------------------------ K6 gather

// F of node i at t + 1 (WallSim::stream, case by case), plus w_q drho of the mass exchange,
// into dst[27] (k6_gather stores them; the compressible stages store them with the R5 check
// of the integer path, section 8.10). IN_REGULAR (first nodes only): what the regular cell
// wrote into the node's slot of F_dst, or on a one-buffer level into the place of the step's
// parity (section 7).
template <class S>
LBM_HD LBM_INLINE void k6_values(const Table& t, const Buffers& b, const S& st, int64_t i,
                                 double* dst) {
    const int64_t ref = t.node_slot[i];
    const int64_t fr = f_ref(t, b, i);
    const double* refl = b.refl + (size_t)Q * i;
    for (int q = 0; q < Q; ++q) {
        const size_t iq = (size_t)Q * i + q;
        switch (t.in_case[iq]) {
        case IN_REGULAR:
            dst[q] = b.aa != AA_NONE && ref >= 0 ? st.load(b.f_dst, aa_link_place(b, ref, q))
                                                  : f_load(st, b.f_dst, b.s_dst, fr, q);
            break;
        case IN_COPY:
            dst[q] = b.post[(size_t)Q * t.in_node[t.in_start[iq]] + q];
            break;
        case IN_REFLECT:
            dst[q] = refl[Q - 1 - q];
            break;
        default: {
            double acc = 0.0;
            for (int64_t l = t.in_start[iq]; l < t.in_start[iq + 1]; ++l) {
                acc += t.in_w[l] * b.post[(size_t)Q * t.in_node[l] + q];
            }
            const double rw = t.refl_w[iq];
            if (rw > 0.0) acc += rw * refl[Q - 1 - q];
            dst[q] = acc;
        }
        }
    }
    double dr = 0.0;
    if (t.kind[i] & KIND_MASS) {
        dr = b.dm[i] / t.mass_vbar[i];
        for (int64_t e = t.adj_start[i]; e < t.adj_start[i + 1]; ++e) {
            const int64_t j = t.adj_node[e];
            if (j != ADJ_OPEN) dr += b.dm[j] / t.mass_vbar[j];
        }
        if (dr != 0.0) {
            for (int q = 0; q < Q; ++q) dst[q] += dr * dir_weight(q);
        }
    }
    b.drho[i] = dr;
}

template <class S>
LBM_HD LBM_INLINE void k6_gather(const Table& t, const Buffers& b, const S& st, int64_t i) {
    double dst[Q];
    k6_values(t, b, st, i, dst);
    const int64_t fr = f_ref(t, b, i);
    for (int q = 0; q < Q; ++q) f_store(st, b.f_dst, b.s_dst, fr, q, dst[q]);
}

// K4s of every surfel in [begin, end) (the CPU loop of stage REFLECT; the GPU runs it as a
// kernel of its own before K4).
template <class MV>
inline void k4_surfels(const Table& t, const Buffers& b, const MV& mv, int64_t begin,
                       int64_t end) {
    for (int64_t s = begin; s < end; ++s) k4_surfel(t, b, mv, s);
}

// Stage numbers of the C API (lbm_wall.h).
enum Stage : int32_t {
    STAGE_MACRO = 1,
    STAGE_WALL_FUNCTION = 2,
    STAGE_COLLIDE = 3,
    STAGE_REFLECT = 4,
    STAGE_MASS = 5,
    STAGE_GATHER = 6,
};

template <class S>
LBM_HD LBM_INLINE void run_stage(int32_t stage, const Table& t, const Buffers& b,
                                 const StepParams& sp, const S& st, int64_t i) {
    switch (stage) {
    case STAGE_MACRO: k1_macro(t, b, sp.prm, st, i); break;
    case STAGE_WALL_FUNCTION: k2_wall_function(t, b, sp, StorageFp64{}, i); break;
    case STAGE_COLLIDE: k3_collide(t, b, sp, st, i); break;
    case STAGE_REFLECT: k4_reflect(t, b, StorageFp64{}, i); break;
    case STAGE_MASS: k5_mass(t, b, i); break;
    case STAGE_GATHER: k6_gather(t, b, st, i); break;
    default: break;
    }
}

} // namespace wall
} // namespace lbm
