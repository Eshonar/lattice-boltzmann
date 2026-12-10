// The two phases of a time step on a level with one F buffer (AA pattern, docs/spec/layout.md
// section 8), fp64 arithmetic: the counterpart of step.h. A step of parity PARITY reads and
// writes the places of aa_layout.h; between the load of the 27 values and the stores, the
// computation is that of step.h, call for call, so the results equal the two-buffer kernels
// bit for bit.
//
// The level is a LevelView whose f_src and f_dst both point at the one buffer F. Phase (a)
// reads F only; phase (b) of a cell reads 27 places and then writes 27 places, and no other
// cell reads or writes those, so patches may run in any order and concurrently.
#pragma once

#include "aa_layout.h"
#include "step.h"

namespace lbm {
namespace aa {

// The 27 pre-collision values of fluid cell (p, c) before a step of parity PARITY, from the
// places of the copy CELLS.
template <int PARITY, int CELLS, class S>
LBM_HD LBM_INLINE void load_cell(const LevelView& lv, const S& st, patch_t p, uint32_t c,
                                 double* f) {
    if constexpr (PARITY == PARITY_EVEN) {
        const size_t base = (size_t)p * F_PER_PATCH + c;
        for (int q = 0; q < Q; ++q) f[q] = st.load(lv.f_src, base + (size_t)q * PATCH_CELLS);
    } else {
#define LBM_AA_LOAD(QD)                                                                          \
    {                                                                                            \
        size_t at = 0;                                                                           \
        f[QD] = odd_source<QD, CELLS>(lv.nbr, lv.flags, p, c, at) ? st.load(lv.f_src, at) : 0.0; \
    }
        LBM_AA_LOAD(0) LBM_AA_LOAD(1) LBM_AA_LOAD(2) LBM_AA_LOAD(3) LBM_AA_LOAD(4) LBM_AA_LOAD(5)
        LBM_AA_LOAD(6) LBM_AA_LOAD(7) LBM_AA_LOAD(8) LBM_AA_LOAD(9) LBM_AA_LOAD(10) LBM_AA_LOAD(11)
        LBM_AA_LOAD(12) LBM_AA_LOAD(13) LBM_AA_LOAD(14) LBM_AA_LOAD(15) LBM_AA_LOAD(16)
        LBM_AA_LOAD(17) LBM_AA_LOAD(18) LBM_AA_LOAD(19) LBM_AA_LOAD(20) LBM_AA_LOAD(21)
        LBM_AA_LOAD(22) LBM_AA_LOAD(23) LBM_AA_LOAD(24) LBM_AA_LOAD(25) LBM_AA_LOAD(26)
#undef LBM_AA_LOAD
    }
}

// Phase (a) for one cell before a step of parity PARITY, as macro_cell() of step.h. With
// CELLS_INTERIOR the cell is known to be fluid.
template <int PARITY, int CELLS, class S>
LBM_HD LBM_INLINE void macro_cell(const LevelView& lv, const S& st, const Params& prm, patch_t p,
                                  uint32_t c) {
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
    // the places of a wall node's cell pass values to and from regular cells; the wall
    // stages keep its distribution, write its M (stage MACRO) and collide it
    if (lbm::wall_node_cell(lv, p, c)) return;
    // ==================== wall nodes: end
    double* m = lv.m + (size_t)p * M_PER_PATCH + c;
    if constexpr (CELLS == CELLS_ANY) {
        const uint8_t flag = lv.flags[(size_t)p * PATCH_CELLS + c];
        if (flag == FLAG_INACTIVE) return;
        if (flag != FLAG_FLUID) {
            const double* uw = lv.wall_u + 3 * (size_t)(flag - 1);
            m[0] = 0.0;
            m[PATCH_CELLS] = uw[0];
            m[2 * PATCH_CELLS] = uw[1];
            m[3 * PATCH_CELLS] = uw[2];
            return;
        }
    }
    double f[Q];
    load_cell<PARITY, CELLS>(lv, st, p, c, f);
    double x[3];
    const CellMacro mac =
        macro_of(raw_moments(f), prm, force::centre_at(prm.force, lv.origin, p, c, x));
    m[0] = mac.drho;
    m[PATCH_CELLS] = mac.ux;
    m[2 * PATCH_CELLS] = mac.uy;
    m[3 * PATCH_CELLS] = mac.uz;
}

// Sends the post-collision value of direction QD from fluid cell (p, c): push_dir() of
// step.h with the places of a step of parity PARITY. The bounced value is computed by the
// same expression.
template <int QD, int PARITY, class S>
LBM_HD LBM_INLINE void send_dir(const LevelView& lv, const S& st, patch_t p, uint32_t c,
                                double value, double rho) {
    if constexpr (QD == Q_REST) {
        // the rest value stays in the cell's own place in both layouts
        st.store(lv.f_dst, f_at(p, Q_REST, c), value);
    } else {
        const Target t = target_of<QD>(lv.nbr, lv.flags, p, c);
        size_t at = 0;
        if (!send_place<QD, PARITY>(t, p, c, at)) return; // inactive target
        if (t.flag == FLAG_FLUID) {
            st.store(lv.f_dst, at, value);
            return;
        }
        // c_q . u_w, written without multiplications by 0 and +-1; 0 for a missing patch
        double cu = 0.0;
        if (t.pn >= 0) {
            const double* uw = lv.wall_u + 3 * (size_t)(t.flag - 1);
            if constexpr (dir_cx(QD) > 0) cu += uw[0];
            if constexpr (dir_cx(QD) < 0) cu -= uw[0];
            if constexpr (dir_cy(QD) > 0) cu += uw[1];
            if constexpr (dir_cy(QD) < 0) cu -= uw[1];
            if constexpr (dir_cz(QD) > 0) cu += uw[2];
            if constexpr (dir_cz(QD) < 0) cu -= uw[2];
        }
        constexpr double six_w = 6.0 * dir_weight(QD);
        st.store(lv.f_dst, at, value - six_w * rho * cu);
    }
}

// send_dir() from a cell of an interior patch, whose every target is a fluid cell.
template <int QD, int PARITY, class S>
LBM_HD LBM_INLINE void send_dir_interior(const LevelView& lv, const S& st, patch_t p, uint32_t c,
                                         double value) {
    st.store(lv.f_dst, send_place_interior<QD, PARITY>(lv.nbr, p, c), value);
}

// Phase (b) for one cell in a step of parity PARITY, in the copy for patches of the kind
// CELLS and the gradient variant GRAD: collide_push_cell_v() of step.h with the loads and
// stores of the one-buffer layout. Solid and inactive cells neither collide nor send.
template <int PARITY, int CELLS, int GRAD, class S>
LBM_HD LBM_INLINE void collide_push_cell(const LevelView& lv, const S& st, const Params& prm,
                                         patch_t p, uint32_t c) {
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
    if (lbm::wall_node_cell(lv, p, c)) return;
    // ==================== wall nodes: end
    if constexpr (CELLS == CELLS_ANY) {
        if (lv.flags[(size_t)p * PATCH_CELLS + c] != FLAG_FLUID) return;
    }
    double f[Q];
    load_cell<PARITY, CELLS>(lv, st, p, c, f);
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
#define LBM_AA_SEND(QD) send_dir_interior<QD, PARITY>(lv, st, p, c, g[QD]);
        LBM_AA_SEND(0) LBM_AA_SEND(1) LBM_AA_SEND(2) LBM_AA_SEND(3) LBM_AA_SEND(4) LBM_AA_SEND(5)
        LBM_AA_SEND(6) LBM_AA_SEND(7) LBM_AA_SEND(8) LBM_AA_SEND(9) LBM_AA_SEND(10) LBM_AA_SEND(11)
        LBM_AA_SEND(12) LBM_AA_SEND(13) LBM_AA_SEND(14) LBM_AA_SEND(15) LBM_AA_SEND(16)
        LBM_AA_SEND(17) LBM_AA_SEND(18) LBM_AA_SEND(19) LBM_AA_SEND(20) LBM_AA_SEND(21)
        LBM_AA_SEND(22) LBM_AA_SEND(23) LBM_AA_SEND(24) LBM_AA_SEND(25) LBM_AA_SEND(26)
#undef LBM_AA_SEND
    } else {
#define LBM_AA_SEND(QD) send_dir<QD, PARITY>(lv, st, p, c, g[QD], info.rho);
        LBM_AA_SEND(0) LBM_AA_SEND(1) LBM_AA_SEND(2) LBM_AA_SEND(3) LBM_AA_SEND(4) LBM_AA_SEND(5)
        LBM_AA_SEND(6) LBM_AA_SEND(7) LBM_AA_SEND(8) LBM_AA_SEND(9) LBM_AA_SEND(10) LBM_AA_SEND(11)
        LBM_AA_SEND(12) LBM_AA_SEND(13) LBM_AA_SEND(14) LBM_AA_SEND(15) LBM_AA_SEND(16)
        LBM_AA_SEND(17) LBM_AA_SEND(18) LBM_AA_SEND(19) LBM_AA_SEND(20) LBM_AA_SEND(21)
        LBM_AA_SEND(22) LBM_AA_SEND(23) LBM_AA_SEND(24) LBM_AA_SEND(25) LBM_AA_SEND(26)
#undef LBM_AA_SEND
    }
}

} // namespace aa
} // namespace lbm
