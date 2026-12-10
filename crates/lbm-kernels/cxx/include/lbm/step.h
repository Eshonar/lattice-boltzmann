// The two phases of one time step on a single level, per cell (docs/DESIGN.md section 4.3):
//   (a) macro_cell:        density and velocity of the cell into M;
//   (b) collide_push_cell: velocity and density gradients from the neighbours' M, collision,
//                          and push of the 27 post-collision values into F_dst with the wall
//                          rule.
// The CPU loops over cells call these, and so does each GPU thread.
#pragma once

#include "collision.h"
#include "storage.h"
#include "variant.h"

namespace lbm {

// Buffers of one level (docs/spec/layout.md section 3). Device pointers on the GPU.
struct LevelView {
    const void* f_src;      // [P][27][64], 8-byte slots, pre-collision deviations at time t
    void* f_dst;            // same shape, receives time t+1
    double* m;              // [P][4][64]: drho, ux, uy, uz
    const uint8_t* flags;   // [P][64]
    const nbr_t* nbr;     // [P][27], -1 where there is no patch
    const double* wall_u;   // [n_wall][3]
    double* nu_t;           // [P][64] subgrid viscosity of the step (GRAD_WALE_STORED), or null
    // [P]: bit c set when cell c of patch p is the first node of a wall node, which the
    // wall stages (wall_step.h) collide and push instead of phase (b); null = no wall nodes
    // (docs/spec/wall_kernel.md section 2.3).
    const uint64_t* wall_mask;
    // [P][3]: the patch origins in the frame of the body force (force.md 2.4, F-D2), read
    // only with LBM_FORCE_FIELD; may be null otherwise.
    const int32_t* origin;
};

// True when phase (b) leaves cell c of patch p to the wall stages.
LBM_HD LBM_INLINE bool wall_node_cell(const LevelView& lv, patch_t p, uint32_t c) {
    return lv.wall_mask != nullptr && ((lv.wall_mask[p] >> c) & 1u) != 0;
}

// Phase (a) for one cell. Fluid: drho and u from the cell's own distribution. Solid:
// drho = 0 and the wall velocity. Inactive: M is left untouched.
template <class S>
LBM_HD LBM_INLINE void macro_cell(const LevelView& lv, const S& st, const Params& prm, patch_t p,
                                  uint32_t c) {
    const uint8_t flag = lv.flags[(size_t)p * PATCH_CELLS + c];
    if (flag == FLAG_INACTIVE) return;
    double* m = lv.m + (size_t)p * M_PER_PATCH + c;
    if (flag != FLAG_FLUID) {
        const double* uw = lv.wall_u + 3 * (size_t)(flag - 1);
        m[0] = 0.0;
        m[PATCH_CELLS] = uw[0];
        m[2 * PATCH_CELLS] = uw[1];
        m[3 * PATCH_CELLS] = uw[2];
        return;
    }
    double f[Q];
    const size_t base = (size_t)p * F_PER_PATCH + c;
    for (int q = 0; q < Q; ++q) f[q] = st.load(lv.f_src, base + (size_t)q * PATCH_CELLS);
    double x[3];
    const CellMacro mac =
        macro_of(raw_moments(f), prm, force::centre_at(prm.force, lv.origin, p, c, x));
    m[0] = mac.drho;
    m[PATCH_CELLS] = mac.ux;
    m[2 * PATCH_CELLS] = mac.uy;
    m[3 * PATCH_CELLS] = mac.uz;
}

// One axis of the gradients (spec section 7) at cell (p, c): g[b] = d u_b / d x_axis and
// *grho = d rho / d x_axis. `u` and `drho` are the cell's own values, needed next to a
// wall. A solid neighbour stands for a wall on the shared cell face: it moves with the
// velocity stored in its M entry, and for the density it is replaced by the cell itself
// (zero normal density gradient at the wall). A cell of a missing patch is a solid at rest
// (FLAG_MISSING, u_w = 0). An inactive neighbour on either side leaves the whole axis zero.
LBM_HD LBM_INLINE void gradient_axis(const LevelView& lv, patch_t p, uint32_t c, int axis,
                                     const double* u, double drho, double* g, double* grho) {
    const uint32_t stride = 1u << (2 * axis);
    const uint32_t coord = (c >> (2 * axis)) & 3u;
    const int slot = axis == 0 ? 1 : axis == 1 ? 3 : 9;
    // Neighbours in the same patch are found through the centre slot of the table, which
    // holds p itself: selects instead of branches.
    const bool first = coord == 0, last = coord == 3;
    const patch_t pm = lv.nbr[(size_t)p * NBR + (first ? NBR_SELF - slot : NBR_SELF)];
    const patch_t pp = lv.nbr[(size_t)p * NBR + (last ? NBR_SELF + slot : NBR_SELF)];
    const uint32_t cm = first ? c + 3 * stride : c - stride;
    const uint32_t cp = last ? c - 3 * stride : c + stride;
    g[0] = 0.0;
    g[1] = 0.0;
    g[2] = 0.0;
    *grho = 0.0;
    const bool miss_m = pm < 0, miss_p = pp < 0;
    const uint8_t fm = miss_m ? FLAG_MISSING : lv.flags[(size_t)pm * PATCH_CELLS + cm];
    const uint8_t fp = miss_p ? FLAG_MISSING : lv.flags[(size_t)pp * PATCH_CELLS + cp];
    if (fm == FLAG_INACTIVE || fp == FLAG_INACTIVE) return;
    // M of a missing cell is not read: it would be drho = 0 and u = 0
    const double* mm = lv.m + (miss_m ? 0 : (size_t)pm * M_PER_PATCH + cm);
    const double* mp = lv.m + (miss_p ? 0 : (size_t)pp * M_PER_PATCH + cp);
    const bool wall_m = fm != FLAG_FLUID;
    const bool wall_p = fp != FLAG_FLUID;
    const double rm = wall_m ? drho : mm[0];
    const double rp = wall_p ? drho : mp[0];
    *grho = (rp - rm) * 0.5;
    for (int b = 0; b < 3; ++b) {
        const double um = miss_m ? 0.0 : mm[(size_t)(1 + b) * PATCH_CELLS];
        const double up = miss_p ? 0.0 : mp[(size_t)(1 + b) * PATCH_CELLS];
        if (!wall_m && !wall_p) {
            g[b] = (up - um) * 0.5;
        } else if (!wall_p) { // wall on the minus side
            g[b] = -(4.0 / 3.0) * um + u[b] + (1.0 / 3.0) * up;
        } else if (!wall_m) { // wall on the plus side
            g[b] = (4.0 / 3.0) * up - u[b] - (1.0 / 3.0) * um;
        } else { // walls on both sides
            g[b] = up - um;
        }
    }
}

// G[3 a + b] = d u_b / d x_a and grho[a] = d rho / d x_a.
LBM_HD LBM_INLINE void gradients(const LevelView& lv, patch_t p, uint32_t c, const double* u,
                                 double drho, double* G, double* grho) {
    gradient_axis(lv, p, c, 0, u, drho, G, grho);
    gradient_axis(lv, p, c, 1, u, drho, G + 3, grho + 1);
    gradient_axis(lv, p, c, 2, u, drho, G + 6, grho + 2);
}

// gradient_axis() of a cell of an interior patch, where both neighbours are fluid: the
// central difference.
LBM_HD LBM_INLINE void gradient_axis_interior(const LevelView& lv, patch_t p, uint32_t c,
                                              int axis, double* g, double* grho) {
    const uint32_t stride = 1u << (2 * axis);
    const uint32_t coord = (c >> (2 * axis)) & 3u;
    const int slot = axis == 0 ? 1 : axis == 1 ? 3 : 9;
    const bool first = coord == 0, last = coord == 3;
    const patch_t pm = lv.nbr[(size_t)p * NBR + (first ? NBR_SELF - slot : NBR_SELF)];
    const patch_t pp = lv.nbr[(size_t)p * NBR + (last ? NBR_SELF + slot : NBR_SELF)];
    const uint32_t cm = first ? c + 3 * stride : c - stride;
    const uint32_t cp = last ? c - 3 * stride : c + stride;
    const double* mm = lv.m + (size_t)pm * M_PER_PATCH + cm;
    const double* mp = lv.m + (size_t)pp * M_PER_PATCH + cp;
    *grho = (mp[0] - mm[0]) * 0.5;
    for (int b = 0; b < 3; ++b) {
        g[b] = (mp[(size_t)(1 + b) * PATCH_CELLS] - mm[(size_t)(1 + b) * PATCH_CELLS]) * 0.5;
    }
}

// gradients() for the cells of patches of the kind CELLS.
template <int CELLS>
LBM_HD LBM_INLINE void gradients_of(const LevelView& lv, patch_t p, uint32_t c, const double* u,
                                    double drho, double* G, double* grho) {
    if constexpr (CELLS == CELLS_INTERIOR) {
        gradient_axis_interior(lv, p, c, 0, G, grho);
        gradient_axis_interior(lv, p, c, 1, G + 3, grho + 1);
        gradient_axis_interior(lv, p, c, 2, G + 6, grho + 2);
    } else {
        gradients(lv, p, c, u, drho, G, grho);
    }
}

// Sends the post-collision value of direction QD from fluid cell (p, c) (layout spec
// section 6). Fluid target: the value arrives there. Solid target: half-way bounce-back,
// the value returns to the sender in the opposite direction with the moving-wall term; a
// cell of a missing patch is such a target at rest (FLAG_MISSING, u_w = 0). Inactive
// target: the value is dropped.
template <int QD, class S>
LBM_HD LBM_INLINE void push_dir(const LevelView& lv, const S& st, patch_t p, uint32_t c,
                                double value, double rho) {
    if constexpr (QD == Q_REST) {
        // the rest value stays in the cell, which is fluid
        st.store(lv.f_dst, ((size_t)p * Q + Q_REST) * PATCH_CELLS + c, value);
    } else {
        // push_target() with the direction as compile-time constants, so that no compiler
        // is left to evaluate the direction tables at run time.
        constexpr int cx = dir_cx(QD), cy = dir_cy(QD), cz = dir_cz(QD);
        const int x = (int)(c & 3u) + cx;
        const int y = (int)((c >> 2) & 3u) + cy;
        const int z = (int)(c >> 4) + cz;
        const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
        const uint32_t tc = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
        // the centre slot of the neighbour table holds p itself
        const patch_t pn = lv.nbr[(size_t)p * NBR + slot];
        const uint8_t flag = pn < 0 ? FLAG_MISSING : lv.flags[(size_t)pn * PATCH_CELLS + tc];
        if (flag == FLAG_FLUID) {
            st.store(lv.f_dst, ((size_t)pn * Q + QD) * PATCH_CELLS + tc, value);
        } else if (flag != FLAG_INACTIVE) {
            // c_q . u_w, written without multiplications by 0 and +-1; 0 for a missing patch
            double cu = 0.0;
            if (pn >= 0) {
                const double* uw = lv.wall_u + 3 * (size_t)(flag - 1);
                if constexpr (dir_cx(QD) > 0) cu += uw[0];
                if constexpr (dir_cx(QD) < 0) cu -= uw[0];
                if constexpr (dir_cy(QD) > 0) cu += uw[1];
                if constexpr (dir_cy(QD) < 0) cu -= uw[1];
                if constexpr (dir_cz(QD) > 0) cu += uw[2];
                if constexpr (dir_cz(QD) < 0) cu -= uw[2];
            }
            constexpr double six_w = 6.0 * dir_weight(QD);
            st.store(lv.f_dst, ((size_t)p * Q + (Q - 1 - QD)) * PATCH_CELLS + c,
                     value - six_w * rho * cu);
        }
    }
}

// push_dir() from a cell of an interior patch, whose every target is a fluid cell.
template <int QD, class S>
LBM_HD LBM_INLINE void push_dir_interior(const LevelView& lv, const S& st, patch_t p, uint32_t c,
                                         double value) {
    if constexpr (QD == Q_REST) {
        st.store(lv.f_dst, ((size_t)p * Q + Q_REST) * PATCH_CELLS + c, value);
    } else {
        constexpr int cx = dir_cx(QD), cy = dir_cy(QD), cz = dir_cz(QD);
        const int x = (int)(c & 3u) + cx;
        const int y = (int)((c >> 2) & 3u) + cy;
        const int z = (int)(c >> 4) + cz;
        const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
        const uint32_t tc = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
        const patch_t pn = lv.nbr[(size_t)p * NBR + slot];
        st.store(lv.f_dst, ((size_t)pn * Q + QD) * PATCH_CELLS + tc, value);
    }
}

// The subgrid viscosity of a fluid cell for the copy GRAD of phase (b): computed from the
// gradient, read from the subgrid pass, or none.
template <int GRAD>
LBM_HD LBM_INLINE double subgrid_of(const LevelView& lv, const Params& prm, patch_t p, uint32_t c,
                                    const double* G, bool has_grad) {
    if constexpr (GRAD == GRAD_RUNTIME) {
        return subgrid_viscosity(G, has_grad, prm);
    } else if constexpr (GRAD == GRAD_WALE) {
        return wale_viscosity(G, prm.c_wale);
    } else if constexpr (GRAD == GRAD_WALE_STORED) {
        return lv.nu_t[(size_t)p * PATCH_CELLS + c];
    } else {
        return 0.0;
    }
}

// Phase (b) for one cell, in the copy for patches of the kind CELLS and the gradient
// variant GRAD (variant.h). Solid and inactive cells neither collide nor push, nor do the
// cells of wall nodes (the wall stages do; an interior patch may hold them too).
template <int CELLS, int GRAD, class S>
LBM_HD LBM_INLINE void collide_push_cell_v(const LevelView& lv, const S& st, const Params& prm,
                                           patch_t p, uint32_t c) {
    if (wall_node_cell(lv, p, c)) return;
    if constexpr (CELLS == CELLS_ANY) {
        if (lv.flags[(size_t)p * PATCH_CELLS + c] != FLAG_FLUID) return;
    }
    double f[Q];
    const size_t base = (size_t)p * F_PER_PATCH + c;
    for (int q = 0; q < Q; ++q) f[q] = st.load(lv.f_src, base + (size_t)q * PATCH_CELLS);
    const RawMoments mo = raw_moments(f);

    double x[3];
    const CellMacro mac = macro_of(mo, prm, force::centre_at(prm.force, lv.origin, p, c, x));

    const bool has_grad = GRAD == GRAD_RUNTIME ? prm.use_grad != 0 : GRAD != GRAD_NONE;
    double G[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double grho[3] = {0.0, 0.0, 0.0};
    if (has_grad) {
        const double u[3] = {mac.ux, mac.uy, mac.uz};
        gradients_of<CELLS>(lv, p, c, u, mac.drho, G, grho);
    }

    CollideInfo info;
    double g[Q];
    collide_moments_with(
        mo, mac, G, grho, has_grad, [&] { return subgrid_of<GRAD>(lv, prm, p, c, G, has_grad); },
        prm, g, info);
    double k[3];
    kick_of(mac, k);
    post_correction(f, info.rho, k, g);

    if constexpr (CELLS == CELLS_INTERIOR) {
#define LBM_PUSH(QD) push_dir_interior<QD>(lv, st, p, c, g[QD]);
        LBM_PUSH(0) LBM_PUSH(1) LBM_PUSH(2) LBM_PUSH(3) LBM_PUSH(4) LBM_PUSH(5) LBM_PUSH(6)
        LBM_PUSH(7) LBM_PUSH(8) LBM_PUSH(9) LBM_PUSH(10) LBM_PUSH(11) LBM_PUSH(12) LBM_PUSH(13)
        LBM_PUSH(14) LBM_PUSH(15) LBM_PUSH(16) LBM_PUSH(17) LBM_PUSH(18) LBM_PUSH(19) LBM_PUSH(20)
        LBM_PUSH(21) LBM_PUSH(22) LBM_PUSH(23) LBM_PUSH(24) LBM_PUSH(25) LBM_PUSH(26)
#undef LBM_PUSH
    } else {
#define LBM_PUSH(QD) push_dir<QD>(lv, st, p, c, g[QD], info.rho);
        LBM_PUSH(0) LBM_PUSH(1) LBM_PUSH(2) LBM_PUSH(3) LBM_PUSH(4) LBM_PUSH(5) LBM_PUSH(6)
        LBM_PUSH(7) LBM_PUSH(8) LBM_PUSH(9) LBM_PUSH(10) LBM_PUSH(11) LBM_PUSH(12) LBM_PUSH(13)
        LBM_PUSH(14) LBM_PUSH(15) LBM_PUSH(16) LBM_PUSH(17) LBM_PUSH(18) LBM_PUSH(19) LBM_PUSH(20)
        LBM_PUSH(21) LBM_PUSH(22) LBM_PUSH(23) LBM_PUSH(24) LBM_PUSH(25) LBM_PUSH(26)
#undef LBM_PUSH
    }
}

// Phase (b) for one cell in the generic copy: any patch, gradients and subgrid model as the
// parameters say.
template <class S>
LBM_HD LBM_INLINE void collide_push_cell(const LevelView& lv, const S& st, const Params& prm,
                                         patch_t p, uint32_t c) {
    collide_push_cell_v<CELLS_ANY, GRAD_RUNTIME>(lv, st, prm, p, c);
}

// The subgrid pass of a step (lbm_kernels KERNELS_SGS_PASS): the WALE viscosity of a fluid
// cell from the gradient of M, into lv.nu_t, for the collision of the same step to read.
// Needs M of the cell and of its face neighbours from phase (a). Other cells are left.
LBM_HD LBM_INLINE void sgs_cell(const LevelView& lv, const Params& prm, patch_t p, uint32_t c) {
    if (lv.flags[(size_t)p * PATCH_CELLS + c] != FLAG_FLUID) return;
    const double* m = lv.m + (size_t)p * M_PER_PATCH + c;
    const double u[3] = {m[PATCH_CELLS], m[2 * PATCH_CELLS], m[3 * PATCH_CELLS]};
    double G[9], grho[3];
    gradients(lv, p, c, u, m[0], G, grho);
    lv.nu_t[(size_t)p * PATCH_CELLS + c] = wale_viscosity(G, prm.c_wale);
}

} // namespace lbm
