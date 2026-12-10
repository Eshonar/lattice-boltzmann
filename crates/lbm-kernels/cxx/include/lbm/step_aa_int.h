// The two phases of a time step on a level with one F buffer (AA pattern, docs/spec/layout.md
// section 8) in integer arithmetic (LBM_STORAGE_INT64): the counterpart of step_int.h, as
// step_aa.h is of step.h. Between the load of the 27 values and the stores the computation
// is that of step_int.h, call for call, so the results and the range bits equal the
// two-buffer kernels bit for bit.
//
// The level is an ik::View whose f_src and f_dst both point at the one buffer F.
#pragma once

#include "aa_layout.h"
#include "step_int.h"

namespace lbm {
namespace aa {
namespace ik {

using lbm::ik::I64;
using lbm::ik::RANGE_R2;
using lbm::ik::RANGE_R5;
using lbm::ik::RANGE_WRAPPED;
using lbm::ik::View;

// The 27 stored values of fluid cell (p, c) before a step of parity PARITY.
template <int PARITY, int CELLS, class V>
LBM_HD LBM_INLINE void load_cell(const View& v, patch_t p, uint32_t c, V* f) {
    if constexpr (PARITY == PARITY_EVEN) {
        lbm::ik::load_cell(v, p, c, f);
    } else {
#define LBM_AA_LOAD(QD)                                                                          \
    {                                                                                            \
        size_t at = 0;                                                                           \
        f[QD] = odd_source<QD, CELLS>(v.nbr, v.flags, p, c, at) ? V(v.f_src[at]) : V(0);         \
    }
        LBM_AA_LOAD(0) LBM_AA_LOAD(1) LBM_AA_LOAD(2) LBM_AA_LOAD(3) LBM_AA_LOAD(4) LBM_AA_LOAD(5)
        LBM_AA_LOAD(6) LBM_AA_LOAD(7) LBM_AA_LOAD(8) LBM_AA_LOAD(9) LBM_AA_LOAD(10) LBM_AA_LOAD(11)
        LBM_AA_LOAD(12) LBM_AA_LOAD(13) LBM_AA_LOAD(14) LBM_AA_LOAD(15) LBM_AA_LOAD(16)
        LBM_AA_LOAD(17) LBM_AA_LOAD(18) LBM_AA_LOAD(19) LBM_AA_LOAD(20) LBM_AA_LOAD(21)
        LBM_AA_LOAD(22) LBM_AA_LOAD(23) LBM_AA_LOAD(24) LBM_AA_LOAD(25) LBM_AA_LOAD(26)
#undef LBM_AA_LOAD
    }
}

// Phase (a) for one cell before a step of parity PARITY, as ik::macro_cell(). With
// CELLS_INTERIOR the cell is known to be fluid. Returns the range bits.
template <int CHECK, int PARITY, int CELLS>
LBM_HD LBM_INLINE uint32_t macro_cell(const View& v, const lbm_int_consts& k, patch_t p,
                                      uint32_t c) {
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
    // the places of a wall node's cell pass values to and from regular cells; the wall
    // stages keep its distribution, write its M (stage MACRO) and collide it
    if (lbm::ik::wall_node_cell(v, p, c)) return 0;
    // ==================== wall nodes: end
    using V = typename lbm::ik::ValueOf<CHECK>::type;
    const bool check = CHECK != LBM_CHECK_NONE;
    int64_t* m = v.m + (size_t)p * M_PER_PATCH + c;
    if constexpr (CELLS == CELLS_ANY) {
        const uint8_t flag = v.flags[(size_t)p * PATCH_CELLS + c];
        if (flag == FLAG_INACTIVE) return 0;
        if (flag != FLAG_FLUID) {
            int64_t uw[3];
            const bool ok = lbm::ik::wall_velocity(v.wall_u + 3 * (size_t)(flag - 1), k.s, uw);
            m[0] = 0;
            m[PATCH_CELLS] = uw[0];
            m[2 * PATCH_CELLS] = uw[1];
            m[3 * PATCH_CELLS] = uw[2];
            return check && !ok ? RANGE_R2 : 0u;
        }
    }
    V f[Q];
    load_cell<PARITY, CELLS>(v, p, c, f);
    const lbm::ik::Moments<V> mo = lbm::ik::raw_moments(f);
    const lbm::ik::Ops o{k.s, k.w};
    uint32_t flags = 0;
    double x[3];
    const lbm::ik::Macro<V> mac = lbm::ik::macro_of(
        k, o, mo.m0, mo.j, check, flags, lbm::force::centre_at(k.force, v.origin, p, c, x));
    m[0] = lbm::ik::raw(mac.drho);
    m[PATCH_CELLS] = lbm::ik::raw(mac.u[0]);
    m[2 * PATCH_CELLS] = lbm::ik::raw(mac.u[1]);
    m[3 * PATCH_CELLS] = lbm::ik::raw(mac.u[2]);
    if (lbm::ik::bad_of(mac.drho) | lbm::ik::bad_of(mac.u[0]) | lbm::ik::bad_of(mac.u[1]) |
        lbm::ik::bad_of(mac.u[2])) {
        flags |= RANGE_WRAPPED;
    }
    return flags;
}

// Sends the post-collision value of direction QD from fluid cell (p, c): ik::push_dir() with
// the places of a step of parity PARITY. Returns range bits.
template <int QD, int PARITY, class V>
LBM_HD LBM_INLINE uint32_t send_dir(const View& v, const lbm_int_consts& k, patch_t p, uint32_t c,
                                    V value, V rho, bool check) {
    if constexpr (QD == Q_REST) {
        v.f_dst[f_at(p, Q_REST, c)] = lbm::ik::raw(value);
        return 0;
    } else {
        constexpr int cx = dir_cx(QD), cy = dir_cy(QD), cz = dir_cz(QD);
        const Target t = target_of<QD>(v.nbr, v.flags, p, c);
        size_t at = 0;
        if (!send_place<QD, PARITY>(t, p, c, at)) return 0; // inactive target
        if (t.flag == FLAG_FLUID) {
            v.f_dst[at] = lbm::ik::raw(value);
            return 0;
        }
        constexpr int cls = (cx != 0) + (cy != 0) + (cz != 0) - 1; // face, edge, corner
        // the term of a wall at rest is zero, as wall_term() of a zero row gives
        const V term = t.pn < 0 ? V(0)
                                : lbm::ik::wall_term(v.wall_u + 3 * (size_t)(t.flag - 1), k.s,
                                                     k.w, cx, cy, cz, rho, k.six_w[cls]);
        const V back = value - term;
        v.f_dst[at] = lbm::ik::raw(back);
        uint32_t flags = lbm::ik::bad_of(back) ? RANGE_WRAPPED : 0u;
        if (check && lbm::ik::outside(lbm::ik::raw(back), k.s - lbm::ik::r5_exp(QD))) {
            flags |= RANGE_R5;
        }
        return flags;
    }
}

// send_dir() from a cell of an interior patch, whose every target is a fluid cell.
template <int QD, int PARITY, class V>
LBM_HD LBM_INLINE void send_dir_interior(const View& v, patch_t p, uint32_t c, V value) {
    v.f_dst[send_place_interior<QD, PARITY>(v.nbr, p, c)] = lbm::ik::raw(value);
}

// Phase (b) for one cell in a step of parity PARITY: ik::collide_push_cell_v() with the
// loads and stores of the one-buffer layout. Returns the range bits.
template <int CHECK, int PARITY, int CELLS, int GRAD>
LBM_HD LBM_INLINE uint32_t collide_push_cell(const View& v, const lbm_int_consts& k, patch_t p,
                                             uint32_t c) {
    using V = typename lbm::ik::ValueOf<CHECK>::type;
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
    if (lbm::ik::wall_node_cell(v, p, c)) return 0;
    // ==================== wall nodes: end
    if constexpr (CELLS == CELLS_ANY) {
        if (v.flags[(size_t)p * PATCH_CELLS + c] != FLAG_FLUID) return 0;
    }
    const bool check = CHECK != LBM_CHECK_NONE;
    V f[Q];
    load_cell<PARITY, CELLS>(v, p, c, f);
    const lbm::ik::Moments<V> mo = lbm::ik::raw_moments(f);
    const lbm::ik::Ops o{k.s, k.w};
    uint32_t flags = 0;
    double x[3];
    const lbm::ik::Macro<V> mac = lbm::ik::macro_of(
        k, o, mo.m0, mo.j, check, flags, lbm::force::centre_at(k.force, v.origin, p, c, x));

    const bool has_grad = GRAD == GRAD_RUNTIME ? k.use_grad != 0 : GRAD != GRAD_NONE;
    V g[9], grho[3];
    for (int i = 0; i < 9; ++i) g[i] = V(0);
    for (int i = 0; i < 3; ++i) grho[i] = V(0);
    if (has_grad) lbm::ik::gradients_of<CELLS>(v, k, p, c, mac.u, mac.drho, g, grho);

    double nu_t = 0.0;
    if constexpr (GRAD == GRAD_WALE_STORED) nu_t = v.nu_t[(size_t)p * PATCH_CELLS + c];
    V ra[3];
    lbm::ik::collide_cell_v<GRAD>(k, mo, mac, g, grho, has_grad, check, nu_t, f, ra, flags);

    uint32_t bad = 0;
    for (int q = 0; q < Q; ++q) bad |= lbm::ik::bad_of(f[q]);
    if (bad) flags |= RANGE_WRAPPED;
    if constexpr (CELLS == CELLS_INTERIOR) {
#define LBM_AA_SEND(QD) send_dir_interior<QD, PARITY, V>(v, p, c, f[QD]);
        LBM_AA_SEND(0) LBM_AA_SEND(1) LBM_AA_SEND(2) LBM_AA_SEND(3) LBM_AA_SEND(4) LBM_AA_SEND(5)
        LBM_AA_SEND(6) LBM_AA_SEND(7) LBM_AA_SEND(8) LBM_AA_SEND(9) LBM_AA_SEND(10) LBM_AA_SEND(11)
        LBM_AA_SEND(12) LBM_AA_SEND(13) LBM_AA_SEND(14) LBM_AA_SEND(15) LBM_AA_SEND(16)
        LBM_AA_SEND(17) LBM_AA_SEND(18) LBM_AA_SEND(19) LBM_AA_SEND(20) LBM_AA_SEND(21)
        LBM_AA_SEND(22) LBM_AA_SEND(23) LBM_AA_SEND(24) LBM_AA_SEND(25) LBM_AA_SEND(26)
#undef LBM_AA_SEND
    } else {
#define LBM_AA_SEND(QD) flags |= send_dir<QD, PARITY, V>(v, k, p, c, f[QD], mac.rho, check);
        LBM_AA_SEND(0) LBM_AA_SEND(1) LBM_AA_SEND(2) LBM_AA_SEND(3) LBM_AA_SEND(4) LBM_AA_SEND(5)
        LBM_AA_SEND(6) LBM_AA_SEND(7) LBM_AA_SEND(8) LBM_AA_SEND(9) LBM_AA_SEND(10) LBM_AA_SEND(11)
        LBM_AA_SEND(12) LBM_AA_SEND(13) LBM_AA_SEND(14) LBM_AA_SEND(15) LBM_AA_SEND(16)
        LBM_AA_SEND(17) LBM_AA_SEND(18) LBM_AA_SEND(19) LBM_AA_SEND(20) LBM_AA_SEND(21)
        LBM_AA_SEND(22) LBM_AA_SEND(23) LBM_AA_SEND(24) LBM_AA_SEND(25) LBM_AA_SEND(26)
#undef LBM_AA_SEND
    }
    return flags;
}

} // namespace ik
} // namespace aa
} // namespace lbm
