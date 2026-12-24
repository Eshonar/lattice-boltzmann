// Element functions of the compressible multi-level step on the slots of a node pool
// (docs/spec/amr_pool.md section 14), shared by the CPU (pool_comp_step_cpu.cpp) and the GPU
// (pool_comp_step_gpu.cu) builds. The arithmetic is that of lbm/step_comp.h (the passes of one
// level) and lbm/comp_level.h (the level coupling of one cell); these functions pick the cells
// of a pass, gather what the coupling reads and store what it gives.
#pragma once

#include <cstdint>

#include "lbm/comp_int.h"
#include "lbm/comp_level.h"
#include "lbm/intk.h"
#include "lbm/pool_move.h"
#include "lbm/pool_tree.h"
#include "lbm/reflux.h"
#include "lbm/step_comp.h"
#include "lbm_pool_comp_step.h"

namespace lbm::pool {

LBM_HD LBM_INLINE bool comp_slot_ok(const lbm_pool_comp_fields& f, int64_t s) {
    return s >= 0 && (uint64_t)s < f.n_slots;
}

LBM_HD LBM_INLINE bool comp_real(const lbm_pool_comp_fields& f, int64_t s) {
    return comp_slot_ok(f, s) && f.slot_role[s] == LBM_POOL_SLOT_REAL;
}

// One buffer in the AA pattern (14.16): F[1] is null.
LBM_HD LBM_INLINE bool comp_aa(const lbm_pool_comp_fields& f) { return f.f[1] == nullptr; }

// The buffer that holds a level's state at `parity`: F[parity], or the one buffer of AA.
LBM_HD LBM_INLINE void* comp_buf(const lbm_pool_comp_fields& f, int parity) {
    return comp_aa(f) ? f.f[0] : f.f[parity];
}

// The layout (comp::LAYOUT_*) of a step of a level at `parity` (14.16).
LBM_HD LBM_INLINE int comp_layout(const lbm_pool_comp_fields& f, int parity) {
    if (!comp_aa(f)) return comp::LAYOUT_TWO;
    return parity == 0 ? comp::LAYOUT_AA_EVEN : comp::LAYOUT_AA_ODD;
}

// The centre of cell c of slot s in level-0 cells (docs/spec/force.md 2.4, F-D2) with the cell
// width of `prm`'s level, from the slot origins (f.origin, [slots][3]: patch coordinates of the
// pool tree) with LBM_FORCE_FIELD; zero otherwise, when no position is read (the entry points
// refuse a field without origins).
LBM_HD LBM_INLINE void comp_slot_centre(const lbm_pool_comp_fields& f, const lbm_comp_params& prm,
                                        int64_t s, uint32_t c, double* x) {
    if ((prm.force.kind & LBM_FORCE_FIELD) != 0 && f.origin != nullptr) {
        force::centre(prm.force, f.origin + 3 * (size_t)s, c, x);
    } else {
        x[0] = 0.0;
        x[1] = 0.0;
        x[2] = 0.0;
    }
}

// The slots of the integer path (14.18, C-D18): Fx64 words with 60 fractional bits. The passes
// of a level take the integer element functions of comp_int.h; the level coupling reads and
// writes the words as Fx64(60) with fp64 arithmetic, and a value it writes is checked against
// R5 (comp_written).
struct CompIntSlots : StorageFx64 {
    LBM_HD LBM_INLINE CompIntSlots() : StorageFx64(comp::ci::BITS) {}
};

template <class S>
struct CompIsInt {
    static constexpr bool value = false;
};
template <>
struct CompIsInt<CompIntSlots> {
    static constexpr bool value = true;
};

// After the level coupling stored direction q at element `at` of `buf` from fp64: on the
// integer path the stored word is checked against R5 and recorded in f.range (fixedpoint.md
// section 9, values written into F between steps; C-D19). Nothing on the other paths.
template <class S>
LBM_HD LBM_INLINE void comp_written(const lbm_pool_comp_fields& f, const S&, const void* buf,
                                    size_t at, int q) {
    if constexpr (CompIsInt<S>::value) {
        const int64_t raw = static_cast<const int64_t*>(buf)[at];
        if (ik::outside(raw, comp::ci::BITS - ik::r5_exp(q))) comp::ci::record(f.range, comp::ci::R5);
    }
}

// The element of comp_buf(f, parity) that holds f_q of cell c of slot s between steps (14.16):
// [s][q][c], except with AA at parity 1, element dir_opp(q) of the cell at -c_q. False when
// that cell's patch is missing.
LBM_HD LBM_INLINE bool comp_state_elem(const lbm_pool_comp_fields& f, const nbr_t* nbr, size_t s,
                                       uint32_t c, int q, int parity, size_t& at) {
    if (!comp_aa(f) || parity == 0) {
        at = (s * Q + (size_t)q) * PATCH_CELLS + c;
        return true;
    }
    const int x = (int)(c & 3u) - dir_cx(q);
    const int y = (int)((c >> 2) & 3u) - dir_cy(q);
    const int z = (int)(c >> 4) - dir_cz(q);
    const int k = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    const nbr_t p = nbr[s * NBR + (size_t)k];
    if (p < 0 || (uint64_t)p >= f.n_slots) return false;
    const uint32_t cn = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
    at = ((size_t)p * Q + (size_t)dir_opp(q)) * PATCH_CELLS + cn;
    return true;
}

// The level view of the passes with F_src = F[parity] and the tree's neighbour table (with
// AA both are the one buffer).
LBM_HD LBM_INLINE comp::View comp_view(const lbm_pool_comp_fields& f, const nbr_t* nbr,
                                       int parity) {
    comp::View v;
    v.f_src = comp_buf(f, parity);
    v.f_dst = comp_buf(f, 1 - parity);
    v.m = f.m;
    v.a = f.a;
    v.e = f.e;
    v.flux = f.flux;
    v.nbr = nbr;
    v.wall_mask = f.wall_mask;
    v.range = f.range;
    v.origin = f.origin;
    v.nt = f.nt;
    v.dist = f.dist;
    v.sst = f.sst;
    v.mt = f.mt;
    return v;
}

// ==================== k-omega SST: begin (turbulence.md 14.8)
// omega and S F2 of cell `ic` (slot * 64 + cell) of the fields, and their place.
LBM_HD LBM_INLINE double* comp_sst_at(const lbm_pool_comp_fields& f, size_t ic, int row) {
    return f.sst + (ic / PATCH_CELLS) * comp::MT_PER_PATCH + (size_t)row * PATCH_CELLS +
           ic % PATCH_CELLS;
}

LBM_HD LBM_INLINE void comp_put_sst(const lbm_pool_comp_fields& f, size_t ic, const double* two) {
    *comp_sst_at(f, ic, comp::SST_OMEGA) = two[0];
    *comp_sst_at(f, ic, comp::SST_SF) = two[1];
}
// ==================== k-omega SST: end

// The level view the wall stages of lbm_wall.h take (14.21): the buffers of comp_view at
// `parity`, the layout of the step and `n_patches` of the wall table (host code).
inline lbm_comp_view comp_wall_view(const lbm_pool_comp_fields& f, const nbr_t* nbr, int parity,
                                    uint64_t n_patches) {
    const comp::View v = comp_view(f, nbr, parity);
    lbm_comp_view o{};
    o.f_src = v.f_src;
    o.f_dst = v.f_dst;
    o.m = v.m;
    o.a = v.a;
    o.e = v.e;
    o.flux = v.flux;
    o.nbr = nbr;
    o.wall_mask = f.wall_mask;
    o.n_patches = n_patches;
    o.layout = comp_layout(f, parity);
    o.reserved = 0;
    o.range = f.range;
    o.origin = f.origin;
    o.nt = f.nt;
    o.dist = f.dist;
    o.sst = f.sst;
    o.mt = f.mt;
    return o;
}

// Depth of cell c of slot s (14.4): 0 in a real slot, else the Chebyshev distance to the
// nearest cell of a real slot among the 26 neighbour patches (every real cell within four
// cells lies there), 5 when there is none.
LBM_HD LBM_INLINE int comp_depth(const lbm_pool_comp_fields& f, const nbr_t* nbr, size_t s,
                                 uint32_t c) {
    if (f.slot_role[s] == LBM_POOL_SLOT_REAL) return 0;
    const int x[3] = {(int)(c & 3u), (int)((c >> 2) & 3u), (int)(c >> 4)};
    int best = 5;
    for (int k = 0; k < NBR; ++k) {
        if (k == NBR_SELF || !comp_real(f, nbr[s * NBR + (size_t)k])) continue;
        const int o[3] = {k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1};
        int d = 0;
        for (int a = 0; a < 3; ++a) {
            const int da = o[a] < 0 ? x[a] + 1 : (o[a] > 0 ? 4 - x[a] : 0);
            d = da > d ? da : d;
        }
        best = d < best ? d : best;
    }
    return best;
}

// ------------------------------------------------------------------ the passes of a level

// Whether slot s is a ghost in the second step of its level since the ghosts were rebuilt
// (14.4, C-D20): a level above 0 is at parity 0 at every Prolong (C-D16), so its second step
// runs at parity 1. Its ghost cells then hold valid values only to depth 2.
//
// A ring slot of a window of load movement (14.40) is the same in this: it holds the state
// before the window, valid to depth 4, and the window's second step runs at parity 1. In a window
// of one step at parity 1 (docs/spec/load_queue.md Q-D7) it is valid to depth 4 too, and depth 2
// is what the real cells need; so it is for the covered patches of a transit buffer.
LBM_HD LBM_INLINE bool comp_stale_ghost(const lbm_pool_comp_fields& f, size_t s, int parity) {
    return parity == 1 &&
           (f.slot_role[s] == LBM_POOL_SLOT_GHOST || f.slot_role[s] == LBM_POOL_SLOT_RING ||
            f.slot_role[s] == LBM_POOL_SLOT_COVERED_RING);
}

// ==================== load movement: begin (amr_pool.md 14.40)
// The cells of a ring slot are real cells that hold valid values to depth V of the window's
// step: 4 in its first step (parity 0), 2 in its second (parity 1). A face flux reads M within
// two cells of the face along its axis and the post-collision values next to it, so the faces
// with a cell within V - 2 of a real cell are valid, and so is the energy of the cells within
// V - 2: all of whose faces are.
LBM_HD LBM_INLINE int comp_ring_reach(int parity) { return parity == 1 ? 0 : 2; }

// Whether the flux pass at `parity` computes the +axis face of cell c of ring slot s.
LBM_HD LBM_INLINE bool comp_ring_face(const lbm_pool_comp_fields& f, const comp::View& v,
                                      size_t s, uint32_t c, int axis, int parity) {
    const comp::CellRef r = comp::along(v, comp::CellRef{(patch_t)s, c}, axis, 1);
    if (!comp_slot_ok(f, r.p)) return false;
    if (f.slot_role[r.p] == LBM_POOL_SLOT_REAL) return true;
    const int reach = comp_ring_reach(parity);
    if (reach == 0) return false;
    if (comp_depth(f, v.nbr, s, c) <= reach) return true;
    return f.slot_role[r.p] == LBM_POOL_SLOT_RING &&
           comp_depth(f, v.nbr, (size_t)r.p, r.c) <= reach;
}

// Whether the energy pass at `parity` runs on cell c of ring slot s.
LBM_HD LBM_INLINE bool comp_ring_energy(const lbm_pool_comp_fields& f, const comp::View& v,
                                        size_t s, uint32_t c, int parity) {
    const int reach = comp_ring_reach(parity);
    return reach > 0 && comp_depth(f, v.nbr, s, c) <= reach;
}

// Whether r is a cell of a ring slot whose energy the pass at `parity` computes: a ghost on its
// -side keeps the flux of the face between them (a ring patch at the edge of its level,
// docs/spec/load_queue.md Q-D2).
LBM_HD LBM_INLINE bool comp_ring_cell(const lbm_pool_comp_fields& f, const comp::View& v,
                                      comp::CellRef r, int parity) {
    return comp_slot_ok(f, r.p) && f.slot_role[r.p] == LBM_POOL_SLOT_RING &&
           comp_ring_energy(f, v, (size_t)r.p, r.c, parity);
}
// ==================== load movement: end

// Cell c of slot s in the collision pass of layout L (14.4, C-D1 and C-D20). Valid inputs reach
// depth 4 (2 in a stale ghost); a cell runs when the moments it reads (depth + 1) are valid,
// with the entropy step when A two cells on (depth + 2) is valid too, and otherwise without it
// (`no_entropy`: the parameters with LBM_COMP_ENTROPY cleared, which leaves A as the
// macroscopic pass gave it, and with the mark of comp::sa_hold, which leaves nu~ as it is: its
// step reads as far as the entropy step, turbulence.md 9.5). So depth <= 2 whole and depth 3 without the entropy step; in a
// stale ghost depth 1 without the entropy step and nothing beyond.
template <int L, class S, class N>
LBM_HD LBM_INLINE void comp_collide_at(const lbm_pool_comp_fields& f, const comp::View& v,
                                       const S& st, const lbm_comp_params& prm,
                                       const lbm_comp_params& no_entropy, bool stale, size_t s,
                                       uint32_t c, const N& visc) {
    const int d = comp_depth(f, v.nbr, s, c);
    const int reach = stale ? 2 : 4;
    if (d + 1 > reach) return;
    const lbm_comp_params& p = d + 2 <= reach ? prm : no_entropy;
    if constexpr (CompIsInt<S>::value) {
        comp::ci::collide_cell<L>(v, p, (patch_t)s, c, visc);
    } else {
        comp::collide_cell<L>(v, st, p, (patch_t)s, c, visc);
    }
}

// Cell c of slot s in the flux pass of layout L: its +x, +y, +z faces in a real slot
// (flux_cell), in a ghost or covered slot only the faces whose +side cell lies in a real slot
// (14.4) or is a cell of a ring slot whose energy the step computes (comp_ring_cell).
template <int L, class S>
LBM_HD LBM_INLINE void comp_flux_at(const lbm_pool_comp_fields& f, const comp::View& v,
                                    const S& st, const lbm_comp_params& prm, int parity,
                                    size_t s, uint32_t c) {
    const bool real = f.slot_role[s] == LBM_POOL_SLOT_REAL;
    // a ring slot of a window of load movement (14.40): the faces within its valid depth
    const bool ring = f.slot_role[s] == LBM_POOL_SLOT_RING;
    const comp::CellRef self{(patch_t)s, c};
    for (int axis = 0; axis < 3; ++axis) {
        if (ring) {
            if (!comp_ring_face(f, v, s, c, axis, parity)) continue;
        } else if (!real) {
            const comp::CellRef r = comp::along(v, self, axis, 1);
            if (!comp_real(f, r.p) && !comp_ring_cell(f, v, r, parity)) continue;
        }
        int64_t x = 0;
        bool ok;
        if constexpr (CompIsInt<S>::value) {
            ok = comp::ci::face_flux<L>(v, prm, self, axis, x);
        } else {
            ok = comp::face_flux<L>(v, st, prm, self, axis, x);
        }
        v.flux[comp::flux_at(self, axis)] = ok ? x : comp::FLUX_NONE;
    }
}

// Cell c of slot s in pass `pass` (LBM_POOL_COMP_*) of layout L at `parity`. In the odd AA
// layout a cell that is not real and lies at depth 4 has no macroscopic pass: its values may
// lie in a missing patch, and nothing valid reads its M (14.16). A stale ghost
// (`comp_stale_ghost`) has none beyond depth 2, where its F is not valid (C-D20).
template <int L, class S, class N = comp::MuHere>
LBM_HD LBM_INLINE void comp_pass_at(const lbm_pool_comp_fields& f, const comp::View& v,
                                    const S& st, const lbm_comp_params& prm,
                                    const lbm_comp_params& no_entropy, int pass, int arg,
                                    int parity, size_t s, uint32_t c,
                                    const N& visc = N{}) {
    // the cells of the wall stages (14.21), as the pass loops of a level skip them
    if (pass != LBM_POOL_COMP_COPY && comp::wall_cell(v, (patch_t)s, c)) return;
    // a patch another buffer computes in this window (load movement, 14.40)
    if (f.slot_role[s] == LBM_POOL_SLOT_AWAY) return;
    const bool stale = comp_stale_ghost(f, s, parity);
    switch (pass) {
    case LBM_POOL_COMP_MACRO:
        if (f.slot_role[s] != LBM_POOL_SLOT_REAL && (stale || L == comp::LAYOUT_AA_ODD) &&
            comp_depth(f, v.nbr, s, c) > (stale ? 2 : 3)) {
            break;
        }
        if constexpr (CompIsInt<S>::value) {
            comp::ci::macro_cell<L>(v, prm, (patch_t)s, c, arg != 0);
        } else {
            comp::macro_cell<L>(v, st, prm, (patch_t)s, c, arg != 0);
        }
        break;
    case LBM_POOL_COMP_COLLIDE:
        comp_collide_at<L>(f, v, st, prm, no_entropy, stale, s, c, visc);
        break;
    case LBM_POOL_COMP_FLUX: comp_flux_at<L>(f, v, st, prm, parity, s, c); break;
    case LBM_POOL_COMP_ENERGY:
        if (f.slot_role[s] == LBM_POOL_SLOT_REAL ||
            (f.slot_role[s] == LBM_POOL_SLOT_RING && comp_ring_energy(f, v, s, c, parity))) {
            comp::energy_cell(v, prm, (patch_t)s, c);
        }
        break;
    default: {
        // LBM_POOL_COMP_COPY: F_src -> F_dst, raw words
        const uint64_t* from = static_cast<const uint64_t*>(v.f_src);
        uint64_t* to = static_cast<uint64_t*>(v.f_dst);
        for (int q = 0; q < Q; ++q) {
            const size_t i = (s * Q + (size_t)q) * PATCH_CELLS + c;
            to[i] = from[i];
        }
        break;
    }
    }
}

// ------------------------------------------------------------------ level coupling

// The coarse stencil of fine cell c in octant `oct` of the coarse slot src, read through src's
// kernel row nb (14.6): drho, u and A of M on 4 x 4 x 4 cells from s0 = 2 o + (f >> 1) - 2 + high
// along each axis (full when all exist and are fluid), and the holder cell 2 o + (f >> 1).
LBM_HD LBM_INLINE void comp_gather_stencil(const lbm_pool_comp_fields& f, const nbr_t* nb,
                                           int64_t src, uint8_t oct, uint32_t c,
                                           lbm_comp_prolong_in& in) {
    const int fc[3] = {(int)(c & 3u), (int)((c >> 2) & 3u), (int)(c >> 4)};
    int kc[3], s0[3];
    for (int a = 0; a < 3; ++a) {
        const int o = (int)((oct >> a) & 1u);
        kc[a] = 2 * o + (fc[a] >> 1);
        const int high = fc[a] & 1;
        s0[a] = kc[a] - 2 + high;
        in.high[a] = high;
    }
    bool full = true;
    for (int z = 0; z < 4 && full; ++z) {
        const int ez = s0[2] + z;
        for (int y = 0; y < 4 && full; ++y) {
            const int ey = s0[1] + y;
            for (int x = 0; x < 4; ++x) {
                const int ex = s0[0] + x;
                const int slot = ((ex >> 2) + 1) + 3 * ((ey >> 2) + 1) + 9 * ((ez >> 2) + 1);
                const patch_t pc = nb[slot];
                const uint32_t cc = (uint32_t)((ex & 3) + 4 * (ey & 3) + 16 * (ez & 3));
                if (!comp_slot_ok(f, pc) || f.flags[(size_t)pc * PATCH_CELLS + cc] != FLAG_FLUID) {
                    full = false;
                    break;
                }
                const double* m = f.m + (size_t)pc * comp::MC_PER_PATCH + cc;
                const int k = x + 4 * y + 16 * z;
                for (int j = 0; j < 4; ++j) in.stencil[j][k] = m[(size_t)j * PATCH_CELLS];
                in.stencil[4][k] = m[(size_t)comp::MC_A * PATCH_CELLS];
                // the stored nu~ of M, with the Spalart-Allmaras model's fields
                if (f.nt) in.stencil[5][k] = m[(size_t)comp::MC_NT * PATCH_CELLS];
                // omega and the eddy viscosity of the step, with those of the k-omega SST model
                // (its k is the value above)
                if (f.mt) {
                    const double* mt = f.mt + (size_t)pc * comp::MT_PER_PATCH + cc;
                    in.stencil[6][k] = mt[(size_t)comp::MT_OMEGA * PATCH_CELLS];
                    in.stencil[7][k] = mt[(size_t)comp::MT_NUT * PATCH_CELLS];
                }
            }
        }
    }
    in.full = full ? 1 : 0;
    const double* h = f.m + (size_t)src * comp::MC_PER_PATCH + (size_t)(kc[0] + 4 * kc[1] + 16 * kc[2]);
    for (int j = 0; j < 4; ++j) in.holder[j] = h[(size_t)j * PATCH_CELLS];
    in.holder[4] = h[(size_t)comp::MC_A * PATCH_CELLS];
    if (f.nt) in.holder[5] = h[(size_t)comp::MC_NT * PATCH_CELLS];
    if (f.mt) {
        const double* mt = f.mt + (size_t)src * comp::MT_PER_PATCH +
                           (size_t)(kc[0] + 4 * kc[1] + 16 * kc[2]);
        in.holder[6] = mt[(size_t)comp::MT_OMEGA * PATCH_CELLS];
        in.holder[7] = mt[(size_t)comp::MT_NUT * PATCH_CELLS];
    }
}

// Cell c of ghost slot `dst` in octant `oct` of the coarse slot `src` (14.6): the coarse
// stencil of coupling.h prolong_cell (4 x 4 x 4 cells from s0 = 2 o + (f >> 1) - 2 + high
// along each axis) of drho, u and A from M, the holder cell 2 o + (f >> 1), then
// comp_prolong_cell with the forces of the two levels at that time (`fine`, `coarse`:
// docs/spec/force.md 4) and the fine cell's centre; F[fine_parity] and A of the cell take its
// result, E = ENERGY_NONE, r = 0. A cell that is not fluid is left as it is. Returns false
// when the holder cell gave the values.
template <class S>
LBM_HD LBM_INLINE bool comp_prolong_at(const lbm_pool_comp_fields& f, const nbr_t* nbr,
                                       const S& st, const lbm_comp_params& fine,
                                       const lbm_comp_params& coarse, int fine_parity,
                                       int64_t dst, int64_t src, uint8_t oct, uint32_t c) {
    const size_t ic = (size_t)dst * PATCH_CELLS + c;
    if (f.flags[ic] != FLAG_FLUID) return true;
    lbm_comp_prolong_in in;
    comp_gather_stencil(f, nbr + (size_t)src * NBR, src, oct, c, in);
    comp_slot_centre(f, fine, dst, c, in.x);
    lbm_comp_prolong_out out;
    comp::comp_prolong_cell(fine, coarse, in, out);
    void* to = comp_buf(f, fine_parity);
    for (int q = 0; q < Q; ++q) {
        const size_t at = ((size_t)dst * Q + (size_t)q) * PATCH_CELLS + c;
        st.store(to, at, out.f[q]);
        comp_written(f, st, to, at, q);
    }
    f.a[ic] = out.a;
    f.e[ic] = comp::ENERGY_NONE;
    f.r[ic] = 0u;
    if (comp::model_on(fine)) f.nt[ic] = out.nt;
    if (comp::sst_on(fine)) comp_put_sst(f, ic, out.sst);
    return out.from_stencil != 0;
}

LBM_HD LBM_INLINE bool comp_prolong_ok(const lbm_pool_comp_fields& f, int64_t dst, int64_t src) {
    return comp_slot_ok(f, dst) && comp_slot_ok(f, src);
}

// The eight fine cells under coarse cell c (14.6) from the child patches kids (octant order):
// F[fine_parity], E, A, r and the fluid marks. False when the cell's child patch is missing.
template <class S>
LBM_HD LBM_INLINE bool comp_gather_children(const lbm_pool_comp_fields& f, const S& st,
                                            int fine_parity, const int64_t* kids,
                                            uint32_t n_child, uint32_t c,
                                            lbm_comp_restrict_in& in) {
    const int cx = (int)(c & 3u), cy = (int)((c >> 2) & 3u), cz = (int)(c >> 4);
    const int oct = (cx >> 1) + 2 * (cy >> 1) + 4 * (cz >> 1);
    const int64_t child = kids[oct];
    if (child < 0) return false;
    for (int k = 0; k < comp::OCTANTS; ++k) {
        const int fx = 2 * (cx & 1) + (k & 1);
        const int fy = 2 * (cy & 1) + ((k >> 1) & 1);
        const int fz = 2 * (cz & 1) + (k >> 2);
        const size_t cell = (size_t)(fx + 4 * fy + 16 * fz);
        const size_t fcell = (size_t)child * PATCH_CELLS + cell;
        const bool fluid = f.flags[fcell] == FLAG_FLUID;
        in.fluid[k] = fluid ? 1 : 0;
        const size_t base = (size_t)child * F_PER_PATCH + cell;
        for (int q = 0; q < Q; ++q) {
            in.f[k][q] = fluid ? st.load(comp_buf(f, fine_parity), base + (size_t)q * PATCH_CELLS) : 0.0;
        }
        in.e[k] = f.e[fcell];
        in.a[k] = f.a[fcell];
        in.r[k] = f.r[fcell];
        in.nt[k] = f.nt ? f.nt[fcell] : 0.0;
        in.sst[0][k] = f.sst ? *comp_sst_at(f, fcell, comp::SST_OMEGA) : 0.0;
        in.sst[1][k] = f.sst ? *comp_sst_at(f, fcell, comp::SST_SF) : 0.0;
    }
    in.n_child = n_child;
    in.reserved = 0u;
    return true;
}

// Cell c of covered slot `dst` with children kids[0 .. 8) (14.6): the eight fine cells under
// it in octant order (F[fine_parity], E, A, r, fluid), then comp_restrict_cell; F[coarse_parity],
// E, A and r of the cell take its result. A cell that is not fluid, has no child patch or no
// fluid child is left as it is. With AA the values go where the next step of the coarse level
// reads them (comp_state_elem); a value whose place lies in a missing patch is dropped (14.16).
template <class S>
LBM_HD LBM_INLINE void comp_restrict_at(const lbm_pool_comp_fields& f, const S& st,
                                        const lbm_comp_params& fine,
                                        const lbm_comp_params& coarse, int fine_parity,
                                        int coarse_parity, int64_t dst, const int64_t* kids,
                                        uint32_t n_child, uint32_t c) {
    const size_t ic = (size_t)dst * PATCH_CELLS + c;
    if (f.flags[ic] != FLAG_FLUID) return;
    lbm_comp_restrict_in in;
    if (!comp_gather_children(f, st, fine_parity, kids, n_child, c, in)) return;
    comp_slot_centre(f, coarse, dst, c, in.x);
    lbm_comp_restrict_out out;
    if (!comp::comp_restrict_cell(fine, coarse, in, out)) return;
    void* to = comp_buf(f, coarse_parity);
    for (int q = 0; q < Q; ++q) {
        size_t at;
        if (comp_state_elem(f, f.nbr, (size_t)dst, c, q, coarse_parity, at)) {
            st.store(to, at, out.f[q]);
            comp_written(f, st, to, at, q);
        }
    }
    f.e[ic] = out.e;
    f.a[ic] = out.a;
    f.r[ic] = out.r;
    if (comp::model_on(coarse)) f.nt[ic] = out.nt;
    if (comp::sst_on(coarse)) comp_put_sst(f, ic, out.sst);
}

// ---- the covered cells above a moved patch (docs/spec/load_queue.md Q-D13): comp_restrict_at in
// two halves, the arithmetic where the patch was computed and the writes at home. The eight
// children of a covered cell lie in one patch and the arithmetic reads nothing else.

constexpr int COVER_CELLS = 8;
constexpr uint32_t COVER_NONE = 0xffffffffu;

// Cell k of the octant `oct` of a covered patch.
LBM_HD LBM_INLINE uint32_t cover_cell(int oct, int k) {
    const int x = 2 * (oct & 1) + (k & 1);
    const int y = 2 * ((oct >> 1) & 1) + ((k >> 1) & 1);
    const int z = 2 * (oct >> 2) + (k >> 2);
    return (uint32_t)(x + 4 * y + 16 * z);
}

// Covered cell k above patch `src` into rows i.
template <class S>
LBM_HD LBM_INLINE void comp_cover_make_at(const lbm_pool_comp_fields& f, const S& st,
                                          const lbm_comp_params& fine,
                                          const lbm_comp_params& coarse, int fine_parity,
                                          int64_t src, uint32_t n_child,
                                          const lbm_pool_cover_rows& rows, size_t i, int k) {
    int64_t kids[CHILDREN];
    for (int o = 0; o < CHILDREN; ++o) kids[o] = src;
    lbm_comp_restrict_in in;
    lbm_comp_restrict_out out;
    // the covered patch lies at half the patch coordinates of its child
    in.x[0] = 0.0;
    in.x[1] = 0.0;
    in.x[2] = 0.0;
    if ((coarse.force.kind & LBM_FORCE_FIELD) != 0 && f.origin != nullptr) {
        const int32_t* o = f.origin + 3 * (size_t)src;
        const int32_t up[3] = {o[0] >> 1, o[1] >> 1, o[2] >> 1};
        const int oct = (int)((o[0] & 1) + 2 * (o[1] & 1) + 4 * (o[2] & 1));
        force::centre(coarse.force, up, cover_cell(oct, k), in.x);
    }
    const bool ok = comp_gather_children(f, st, fine_parity, kids, n_child, cover_cell(0, k), in) &&
                    comp::comp_restrict_cell(fine, coarse, in, out);
    const size_t at = i * COVER_CELLS + (size_t)k;
    for (int q = 0; q < Q; ++q) {
        st.store(rows.f, (i * Q + (size_t)q) * COVER_CELLS + (size_t)k, ok ? out.f[q] : 0.0);
    }
    rows.e[at] = ok ? out.e : comp::ENERGY_NONE;
    rows.a[at] = ok ? out.a : 0.0;
    rows.r[at] = ok ? out.r : COVER_NONE;
    if (rows.nt) rows.nt[at] = ok ? out.nt : 0.0;
    if (rows.sst) {
        for (int j = 0; j < 2; ++j) {
            rows.sst[(2 * i + (size_t)j) * COVER_CELLS + (size_t)k] = ok ? out.sst[j] : 0.0;
        }
    }
}

// Cell k of rows i into octant `oct` of covered slot `dst`, as comp_restrict_at writes it.
template <class S>
LBM_HD LBM_INLINE void comp_cover_put_at(const lbm_pool_comp_fields& f, const S& st,
                                         const lbm_comp_params& coarse, int coarse_parity,
                                         int64_t dst, int oct, const lbm_pool_cover_rows& rows,
                                         size_t i, int k) {
    const uint32_t c = cover_cell(oct, k);
    const size_t ic = (size_t)dst * PATCH_CELLS + c;
    const size_t from = i * COVER_CELLS + (size_t)k;
    if (f.flags[ic] != FLAG_FLUID || rows.r[from] == COVER_NONE) return;
    void* to = comp_buf(f, coarse_parity);
    const uint64_t* words = static_cast<const uint64_t*>(rows.f);
    for (int q = 0; q < Q; ++q) {
        size_t at;
        if (comp_state_elem(f, f.nbr, (size_t)dst, c, q, coarse_parity, at)) {
            static_cast<uint64_t*>(to)[at] = words[(i * Q + (size_t)q) * COVER_CELLS + (size_t)k];
            comp_written(f, st, to, at, q);
        }
    }
    f.e[ic] = rows.e[from];
    f.a[ic] = rows.a[from];
    f.r[ic] = rows.r[from];
    if (comp::model_on(coarse)) f.nt[ic] = rows.nt[from];
    if (comp::sst_on(coarse)) {
        const double two[2] = {rows.sst[(2 * i) * COVER_CELLS + (size_t)k],
                               rows.sst[(2 * i + 1) * COVER_CELLS + (size_t)k]};
        comp_put_sst(f, ic, two);
    }
}

LBM_HD LBM_INLINE bool comp_restrict_ok(const lbm_pool_comp_fields& f, int64_t dst,
                                        const int64_t* kids) {
    bool ok = comp_slot_ok(f, dst);
    for (int o = 0; o < CHILDREN; ++o) ok = ok && (kids[o] == -1 || comp_slot_ok(f, kids[o]));
    return ok;
}

// ------------------------------------------------------------------ refluxing (14.7)

// What the refluxing passes of interface node n read: its slot and the slots of the ghosts of
// its group, -1 where there is none (lbm/pool_step.h interface_of).
struct CompInterface {
    nbr_t slot;
    nbr_t kids[CHILDREN];
    bool valid;
};

LBM_HD LBM_INLINE CompInterface comp_interface_of(const TreeView& t,
                                                  const lbm_pool_comp_fields& f, uint64_t n) {
    CompInterface it;
    it.valid = n < t.n_nodes;
    it.slot = -1;
    for (int o = 0; o < CHILDREN; ++o) it.kids[o] = -1;
    if (!it.valid) return it;
    it.slot = (nbr_t)table_slot(t, (int64_t)n);
    it.valid = comp_slot_ok(f, it.slot);
    const int64_t g = t.child[n];
    if (g < 0) return it;
    for (int o = 0; o < CHILDREN; ++o) {
        if (!((t.role[n] >> o) & 1)) continue;
        const int64_t s = table_slot(t, g + o);
        it.kids[o] = (nbr_t)s;
        it.valid = it.valid && (s == -1 || comp_slot_ok(f, s));
    }
    return it;
}

// Whether coarse cell r lies in a covered slot and is fluid.
LBM_HD LBM_INLINE bool comp_covered_fluid(const lbm_pool_comp_fields& f, comp::CellRef r) {
    return comp_slot_ok(f, r.p) &&
           (f.slot_role[r.p] == LBM_POOL_SLOT_COVERED ||
            f.slot_role[r.p] == LBM_POOL_SLOT_COVERED_RING) &&
           f.flags[(size_t)r.p * PATCH_CELLS + r.c] == FLAG_FLUID;
}

// Coarse energy pass of cell c of coarse slot pc (after the coarse buffer swap, with the flux
// buffer of that step): A_c = the sum over its faces shared with fluid covered cells of the
// outward coarse flux. The flux of the face on the -side lies at the covered cell. FLUX_NONE when
// one is missing.
LBM_HD LBM_INLINE int64_t comp_energy_coarse_sum(const lbm_pool_comp_fields& f,
                                                 const comp::View& v, size_t pc, uint32_t c) {
    int64_t sum = 0;
    bool ok = true;
    if (f.flags[pc * PATCH_CELLS + c] == FLAG_FLUID) {
        const comp::CellRef self{(patch_t)pc, c};
        for (int axis = 0; axis < 3; ++axis) {
            for (int side = -1; side <= 1; side += 2) {
                const comp::CellRef d = comp::along(v, self, axis, side);
                if (!comp_covered_fluid(f, d)) continue;
                const int64_t x = v.flux[comp::flux_at(side > 0 ? self : d, axis)];
                if (x == comp::FLUX_NONE) {
                    ok = false;
                } else {
                    sum = side > 0 ? comp::wrap_add(sum, x) : comp::wrap_sub(sum, x);
                }
            }
        }
    }
    return ok ? sum : comp::FLUX_NONE;
}

// A_c into ea[0]; A_f = 0, ea[64].
LBM_HD LBM_INLINE void comp_energy_coarse(const lbm_pool_comp_fields& f, const comp::View& v,
                                          size_t pc, uint32_t c, int64_t* ea) {
    ea[0] = comp_energy_coarse_sum(f, v, pc, c);
    ea[PATCH_CELLS] = 0;
}

// Fine energy pass of cell c of coarse slot pc after fine step `sub` (with the fine flux
// buffer of that step): for each face shared with a fluid covered cell, the four fine faces
// on it, octant order of the two other axes, outward from the coarse cell, added to A_f. The
// fine cells on the coarse cell's side are its children in ghost slot `gp` (the octant of c in
// the interface); a fine face on the coarse cell's +side keeps its flux at the child, one on
// its -side at the real fine cell below it.
//
// comp_energy_fine_sum: the sum of the fine faces of cell c on its faces of `faces` (bit 2 axis
// for the -side, 2 axis + 1 for the +side), whose children lie in ghost slot gp; false when a
// flux is missing. It reads only the fine level.
LBM_HD LBM_INLINE bool comp_energy_fine_sum(const lbm_pool_comp_fields& f, const comp::View& v,
                                            nbr_t gp, uint32_t c, uint32_t faces,
                                            int64_t& out) {
    const int cx[3] = {(int)(c & 3u), (int)((c >> 2) & 3u), (int)(c >> 4)};
    int64_t sum = 0;
    bool ok = true;
    for (int axis = 0; axis < 3; ++axis) {
        const int b1 = axis == 0 ? 1 : 0;
        const int b2 = axis == 2 ? 1 : 2;
        for (int side = -1; side <= 1; side += 2) {
            if (((faces >> (2 * axis + (side > 0 ? 1 : 0))) & 1u) == 0u) continue;
            for (int j = 0; j < 4; ++j) {
                int fc[3];
                fc[axis] = 2 * (cx[axis] & 1) + (side > 0 ? 1 : 0);
                fc[b1] = 2 * (cx[b1] & 1) + (j & 1);
                fc[b2] = 2 * (cx[b2] & 1) + (j >> 1);
                const comp::CellRef kid{gp, (uint32_t)(fc[0] + 4 * fc[1] + 16 * fc[2])};
                const comp::CellRef at = side > 0 ? kid : comp::along(v, kid, axis, -1);
                if (!comp_slot_ok(f, at.p)) {
                    ok = false;
                    continue;
                }
                const int64_t x = v.flux[comp::flux_at(at, axis)];
                if (x == comp::FLUX_NONE) {
                    ok = false;
                } else {
                    sum = side > 0 ? comp::wrap_add(sum, x) : comp::wrap_sub(sum, x);
                }
            }
        }
    }
    out = sum;
    return ok;
}

LBM_HD LBM_INLINE void comp_energy_fine(const lbm_pool_comp_fields& f, const comp::View& v,
                                        size_t pc, const CompInterface& it, uint32_t c,
                                        int64_t* ea) {
    const int oct = (int)((c & 3u) >> 1) + 2 * (int)(((c >> 2) & 3u) >> 1) + 4 * (int)(c >> 5);
    const nbr_t gp = it.kids[oct];
    if (gp < 0 || f.flags[pc * PATCH_CELLS + c] != FLAG_FLUID) return;
    if (ea[PATCH_CELLS] == comp::FLUX_NONE) return;
    const comp::CellRef self{(patch_t)pc, c};
    uint32_t faces = 0u;
    for (int axis = 0; axis < 3; ++axis) {
        for (int side = -1; side <= 1; side += 2) {
            if (comp_covered_fluid(f, comp::along(v, self, axis, side))) {
                faces |= 1u << (2 * axis + (side > 0 ? 1 : 0));
            }
        }
    }
    int64_t sum = 0;
    const bool ok = comp_energy_fine_sum(f, v, gp, c, faces, sum);
    ea[PATCH_CELLS] = ok ? comp::wrap_add(ea[PATCH_CELLS], sum) : comp::FLUX_NONE;
}

// The correction of cell c of coarse slot pc at the end of the coarse step (14.7): the mass and
// momentum of reflux_apply_cell put into F[coarse_parity] by comp_reflux_cell with theta of M,
// and with `energy` E and r by reflux_energy (skipped when an accumulator is FLUX_NONE). A
// coarse cell that is not fluid is left as it is.
template <class S>
LBM_HD LBM_INLINE void comp_apply_at(const lbm_pool_comp_fields& f, const S& st, int momentum,
                                     bool energy, int coarse_parity, size_t pc,
                                     const double* acc, const int64_t* ea, uint32_t n_child,
                                     uint32_t c) {
    const size_t ic = pc * PATCH_CELLS + c;
    if (f.flags[ic] != FLAG_FLUID) return;
    const double* a = acc + c;
    const double dm = -(a[0] + 0.125 * a[4 * PATCH_CELLS]);
    double dj[3] = {0.0, 0.0, 0.0};
    if (momentum) {
        for (int k = 0; k < 3; ++k) {
            dj[k] = -(a[(size_t)(1 + k) * PATCH_CELLS] + 0.125 * a[(size_t)(5 + k) * PATCH_CELLS]);
        }
    }
    // the values the next coarse step reads (comp_state_elem; a real cell has every neighbour)
    double fq[Q];
    size_t at[Q];
    void* buf = comp_buf(f, coarse_parity);
    for (int q = 0; q < Q; ++q) {
        if (!comp_state_elem(f, f.nbr, pc, c, q, coarse_parity, at[q])) return;
    }
    for (int q = 0; q < Q; ++q) fq[q] = st.load(buf, at[q]);
    const double theta = f.m[pc * comp::MC_PER_PATCH + (size_t)comp::MC_THETA * PATCH_CELLS + c];
    comp::comp_reflux_cell(theta, dm, dj, fq);
    for (int q = 0; q < Q; ++q) {
        st.store(buf, at[q], fq[q]);
        comp_written(f, st, buf, at[q], q);
    }
    if (energy) {
        const int64_t ac = ea[c], af = ea[PATCH_CELLS + c];
        if (ac != comp::FLUX_NONE && af != comp::FLUX_NONE) {
            comp::reflux_energy(f.e[ic], f.r[ic], ac, af, n_child);
        }
    }
}

// Cell c of the refluxing pass `pass` (LBM_POOL_REFLUX_*) for one interface, whose
// accumulators start at acc and ea. `energy`: the parameters keep the total energy.
template <class S>
LBM_HD LBM_INLINE void comp_reflux_at(const lbm_pool_comp_fields& f, const nbr_t* nbr,
                                      const S& st, int pass, int arg, int coarse_parity,
                                      int fine_parity, bool energy, const CompInterface& it,
                                      double* acc, int64_t* ea, uint32_t n_child, uint32_t c) {
    RefluxView rv;
    rv.coarse_f = comp_buf(f, coarse_parity);
    rv.coarse_flags = f.flags;
    rv.coarse_nbr = nbr;
    rv.covered_begin = 0;
    rv.covered_end = 0;
    rv.fine_f = comp_buf(f, fine_parity);
    rv.fine_flags = f.flags;
    rv.fine_nbr = nbr;
    rv.real_begin = 0;
    rv.real_end = 0;
    rv.ghost_begin = 0;
    rv.ghost_end = 0;
    rv.patches = &it.slot;
    rv.children = it.kids;
    rv.acc = acc;
    rv.slot_role = f.slot_role;
    // with AA, a level whose step just ended at parity 1 took an even step (14.16)
    rv.coarse_aa_even = comp_aa(f) && coarse_parity == 1 ? 1 : 0;
    rv.fine_aa_even = comp_aa(f) && fine_parity == 1 ? 1 : 0;
    const comp::View v = comp_view(f, nbr, 0); // the neighbour table and the flux buffer
    const size_t pc = (size_t)it.slot;
    switch (pass) {
    case LBM_POOL_REFLUX_COARSE:
        reflux_coarse_cell(rv, st, 0, c);
        if (energy) comp_energy_coarse(f, v, pc, c, ea + c);
        break;
    case LBM_POOL_REFLUX_FINE:
        // the first fine step of a coarse one starts the sums: the coarse pass may have run in a
        // transit buffer, which brings back its own sums alone (docs/spec/load_queue.md Q-D7)
        if (arg == 0) {
            for (int k = 4; k < REFLUX_K; ++k) acc[(size_t)k * PATCH_CELLS + c] = 0.0;
            if (energy) ea[PATCH_CELLS + c] = 0;
        }
        reflux_fine_cell(rv, st, arg, 0, c);
        if (energy) comp_energy_fine(f, v, pc, it, c, ea + c);
        break;
    default:
        comp_apply_at(f, st, arg, energy, coarse_parity, pc, acc, ea, n_child, c);
        break;
    }
}

// ==================== edge patches in a transit buffer: begin (docs/spec/load_queue.md Q-D2)
// Whether the ghost patches of `it` are slots of the fields or -1.
LBM_HD LBM_INLINE bool comp_moved_ok(const lbm_pool_comp_fields& f,
                                     const lbm_pool_moved_iface& it) {
    bool ok = true;
    for (int o = 0; o < CHILDREN; ++o) ok = ok && (it.kids[o] == -1 || comp_slot_ok(f, it.kids[o]));
    return ok;
}

// The fine refluxing pass of coarse cell c of interface patch `it` in fields that hold the fine
// level only (a transit buffer): what comp_reflux_at adds to the accumulators of the cell at
// home in LBM_POOL_REFLUX_FINE after fine step `sub`, into acc[0..3] and ea[0]. The step `sub`
// 0 starts them at zero, as the coarse pass does at home, so that after `sub` 1 they are the
// values the home's own two passes leave. The patches that hold the real cells of the crossings
// must be LBM_POOL_SLOT_REAL.
template <class S>
LBM_HD LBM_INLINE void comp_moved_fine_at(const lbm_pool_comp_fields& f, const nbr_t* nbr,
                                          const S& st, int sub, int fine_parity, bool energy,
                                          const lbm_pool_moved_iface& it, double* acc,
                                          int64_t* ea, uint32_t c) {
    const int oct = (int)((c & 3u) >> 1) + 2 * (int)(((c >> 2) & 3u) >> 1) + 4 * (int)(c >> 5);
    const nbr_t gp = it.kids[oct];
    double sum[4] = {0.0, 0.0, 0.0, 0.0};
    if (gp >= 0 && ((it.near_covered >> c) & 1u) != 0u) {
        RefluxView rv{};
        rv.fine_f = comp_buf(f, fine_parity);
        rv.fine_flags = f.flags;
        rv.fine_nbr = nbr;
        rv.slot_role = f.slot_role;
        rv.fine_aa_even = comp_aa(f) && fine_parity == 1 ? 1 : 0;
        reflux_fine_sum(rv, st, sub, (patch_t)gp, c, sum);
    }
    double* a = acc + c;
    for (int k = 0; k < 4; ++k) {
        const size_t at = (size_t)k * PATCH_CELLS;
        a[at] = (sub == 0 ? 0.0 : a[at]) + sum[k];
    }
    if (!energy) {
        if (sub == 0) ea[c] = 0;
        return;
    }
    const int64_t was = sub == 0 ? 0 : ea[c];
    int64_t x = 0;
    bool ok = was != comp::FLUX_NONE;
    if (gp >= 0 && ok) {
        uint32_t faces = 0u;
        for (int k = 0; k < 6; ++k) faces |= (uint32_t)((it.face_covered[k] >> c) & 1u) << k;
        ok = comp_energy_fine_sum(f, comp_view(f, nbr, 0), gp, c, faces, x);
    }
    ea[c] = ok ? comp::wrap_add(was, x) : comp::FLUX_NONE;
}

// The coarse refluxing pass of cell c of interface patch pc in fields that hold the coarse level
// only (a transit buffer, Q-D7): what comp_reflux_at leaves in acc[0..3] and ea[0] of the cell at
// home in LBM_POOL_REFLUX_COARSE, after the step of that level that ended at `coarse_parity`.
template <class S>
LBM_HD LBM_INLINE void comp_moved_coarse_at(const lbm_pool_comp_fields& f, const nbr_t* nbr,
                                            const S& st, int coarse_parity, bool energy,
                                            size_t pc, double* acc, int64_t* ea, uint32_t c) {
    RefluxView rv{};
    rv.coarse_f = comp_buf(f, coarse_parity);
    rv.coarse_flags = f.flags;
    rv.coarse_nbr = nbr;
    rv.slot_role = f.slot_role;
    rv.coarse_aa_even = comp_aa(f) && coarse_parity == 1 ? 1 : 0;
    double sum[4];
    reflux_coarse_sum(rv, st, pc, c, sum);
    for (int k = 0; k < 4; ++k) acc[(size_t)k * PATCH_CELLS + c] = sum[k];
    ea[c] = energy ? comp_energy_coarse_sum(f, comp_view(f, nbr, 0), pc, c) : 0;
}
// ==================== edge patches in a transit buffer: end

// ------------------------------------------------------------------ regrid (14.12)

// The level difference h (comp::comp_level_debt_of, docs/spec/force.md 2.3) of cell c of slot s
// from its F0 at its centre, with `prm`'s force. False when h is not representable.
template <class S>
LBM_HD LBM_INLINE bool comp_debt_at(const lbm_pool_comp_fields& f, const S& st,
                                    const lbm_comp_params& prm, int64_t s, uint32_t c,
                                    int64_t& h) {
    double v[Q], x[3];
    const size_t base = (size_t)s * F_PER_PATCH + c;
    for (int q = 0; q < Q; ++q) v[q] = st.load(f.f[0], base + (size_t)q * PATCH_CELLS);
    comp_slot_centre(f, prm, s, c, x);
    return comp::comp_level_debt_of(prm, v, x, h);
}

// E of cell c of slot s after its F0 was stored (force.md 3): E was set against the level
// difference `h_was` of the values the distribution was built from; E + h stays when h is that
// of the stored F0 (what a later step, regrid or census reads), so E takes h_was - h. ENERGY_NONE
// when the new h is not representable.
template <class S>
LBM_HD LBM_INLINE void comp_rebase_debt(const lbm_pool_comp_fields& f, const S& st,
                                        const lbm_comp_params& prm, int64_t s, uint32_t c,
                                        int64_t h_was) {
    const size_t ic = (size_t)s * PATCH_CELLS + c;
    if (f.e[ic] == comp::ENERGY_NONE) return;
    int64_t h = 0;
    if (comp_debt_at(f, st, prm, s, c, h)) {
        f.e[ic] = comp::wrap_add(comp::wrap_sub(f.e[ic], h), h_was);
    } else {
        f.e[ic] = comp::ENERGY_NONE;
        f.r[ic] = 0u;
    }
}

// Cell c of the F move m of a regrid (lbm_pool_cpu_comp_move); E and A of the cell are the E
// move's. `self` is the level of the move, `coarse` the level above (the parents of new
// children), `finer` the level below (the old children of a merged patch), each with its
// force at the regrid (docs/spec/force.md 4: prev = now on every level). Returns false when a
// new child's coarse stencil was not complete (the holder cell gave the values).
//
// With a body force (force.md 3, amr_pool.md 13.8) a new child is written about
// w = unpend_self(V) with V the parent level's pend at the child's centre, and its E moves as
// E + h: the E move gave the parent's E (with its slope), the child takes E + h_parent - h_child,
// so the children's E + h sums to eight times the parent's E + h exactly. A merged patch takes
// E and r of comp_restrict_cell (the children's E + h less its own h) in place of the E move's.
template <class S>
LBM_HD LBM_INLINE bool comp_move_cell(const lbm_pool_comp_fields& f, const nbr_t* nbr_old,
                                      const S& st, const lbm_comp_params& self,
                                      const lbm_comp_params& coarse,
                                      const lbm_comp_params& finer, uint32_t n_child,
                                      const MoveOf& m, uint32_t c) {
    if (m.kind == MOVE_NONE) return true;
    const size_t ic = (size_t)m.dst * PATCH_CELLS + c;
    if (f.flags[ic] != FLAG_FLUID) return true;
    if (m.kind == MOVE_PROLONG) {
        const int64_t src = m.src[0];
        lbm_comp_prolong_in in;
        comp_gather_stencil(f, nbr_old + (size_t)src * NBR, src, m.octant, c, in);
        comp_slot_centre(f, self, m.dst, c, in.x);
        lbm_comp_cell_state s;
        double a_stencil = 0.0, w[3], model[3];
        const bool used = comp::comp_prolong_state(self, coarse, in, s, a_stencil, w, model);
        // nu~ of a new child: the ghost's rule (turbulence.md 9.5); the rebuild below takes the
        // eddy viscosity of this value. k, omega and S F2 of the k-omega SST model the same way
        // (14.8)
        if (comp::sa_on(self)) f.nt[ic] = s.nt / self.sa_scale;
        if (comp::sst_on(self)) {
            f.nt[ic] = model[0];
            comp_put_sst(f, ic, model + 1);
        }
        const double rho = 1.0 + s.drho;
        // ==================== regrid E + h: begin (docs/spec/force.md 3)
        const bool debt = comp::forced(self) || comp::forced(coarse);
        int64_t h_c = 0;
        if (debt && f.e[ic] != comp::ENERGY_NONE) {
            // the parent cell: the holder of the stencil
            const uint32_t pc = (uint32_t)((2 * (m.octant & 1) + ((c & 3u) >> 1)) +
                                           4 * (2 * ((m.octant >> 1) & 1) + (((c >> 2) & 3u) >> 1)) +
                                           16 * (2 * ((m.octant >> 2) & 1) + ((c >> 4) >> 1)));
            int64_t h_p = 0;
            if (comp_debt_at(f, st, coarse, src, pc, h_p) &&
                comp::comp_level_debt(self, rho, w, s.x, h_c)) {
                f.e[ic] = comp::wrap_add(comp::wrap_sub(f.e[ic], h_c), h_p);
            } else {
                f.e[ic] = comp::ENERGY_NONE;
                f.r[ic] = 0u;
            }
        }
        // ==================== regrid E + h: end
        // theta of the E and A the cell holds (compressible.md 15.2, third row), E paired with
        // the stored velocity w; its gradient stays that of the interpolant
        s.theta = comp::comp_theta_of(self, rho, w, f.e[ic], f.a[ic]);
        double src_s[3];
        comp::comp_defect_source(self, s, src_s);
        double fq[Q];
        comp::comp_rebuild_about(self, s, w, src_s, fq);
        for (int q = 0; q < Q; ++q) {
            const size_t at = ((size_t)m.dst * Q + (size_t)q) * PATCH_CELLS + c;
            st.store(f.f[0], at, fq[q]);
            comp_written(f, st, f.f[0], at, q);
        }
        double* mm = f.m + (size_t)m.dst * comp::MC_PER_PATCH + c;
        mm[0] = s.drho;
        for (int a = 0; a < 3; ++a) mm[(size_t)(1 + a) * PATCH_CELLS] = s.u[a];
        mm[(size_t)comp::MC_THETA * PATCH_CELLS] = s.theta;
        mm[(size_t)comp::MC_A * PATCH_CELLS] = f.a[ic];
        // ==================== regrid E + h: begin (docs/spec/force.md 3)
        // E + h with h of the stored F0 (the rounding of the stored form, of the order of a unit)
        if (debt) comp_rebase_debt(f, st, self, m.dst, c, h_c);
        // ==================== regrid E + h: end
        return used;
    }
    // MOVE_RESTRICT: the eight old child cells under this cell, F0
    lbm_comp_restrict_in in;
    if (!comp_gather_children(f, st, 0, m.src, n_child, c, in)) return true;
    comp_slot_centre(f, self, m.dst, c, in.x);
    lbm_comp_restrict_out out;
    int64_t h_out = 0;
    if (!comp::comp_restrict_cell(finer, self, in, out, &h_out)) return true;
    for (int q = 0; q < Q; ++q) {
        const size_t at = ((size_t)m.dst * Q + (size_t)q) * PATCH_CELLS + c;
        st.store(f.f[0], at, out.f[q]);
        comp_written(f, st, f.f[0], at, q);
    }
    // nu~ of a merged cell: the covered cell's rule (turbulence.md 9.5); k, omega and S F2 of
    // the k-omega SST model too (14.8)
    if (comp::model_on(self)) f.nt[ic] = out.nt;
    if (comp::sst_on(self)) comp_put_sst(f, ic, out.sst);
    if (comp::forced(finer) || comp::forced(self)) {
        f.e[ic] = out.e;
        f.r[ic] = out.r;
        // ==================== regrid E + h: begin (docs/spec/force.md 3)
        comp_rebase_debt(f, st, self, m.dst, c, h_out);
        // ==================== regrid E + h: end
    }
    return true;
}

LBM_HD LBM_INLINE bool comp_move_ok(const lbm_pool_comp_fields& f, const MoveOf& m) {
    if (!m.valid) return false;
    if (m.kind == MOVE_NONE) return true;
    bool ok = comp_slot_ok(f, m.dst);
    const int n = m.kind == MOVE_PROLONG ? 1 : CHILDREN;
    for (int o = 0; o < n; ++o) ok = ok && comp_slot_ok(f, m.src[o]);
    return ok;
}

// Mass and momentum of cell c of slot s in F0 (13.8, S-D7: as lbm/pool_step.h
// conserve_moments): drho and rho V, V = pend(w) at the cell's centre with `prm`'s force
// (docs/spec/force.md 3); the raw j without a previous force (pend(w) = w).
struct CompCellMJ {
    double m, j[3];
};

template <class S>
LBM_HD LBM_INLINE CompCellMJ comp_conserve_moments(const lbm_pool_comp_fields& f, const S& st,
                                                   size_t s, uint32_t c,
                                                   const lbm_comp_params& prm) {
    double v[Q];
    const size_t base = s * F_PER_PATCH + c;
    for (int q = 0; q < Q; ++q) v[q] = st.load(f.f[0], base + (size_t)q * PATCH_CELLS);
    double drho = 0.0, j[3];
    comp::mass_and_momentum(v, drho, j);
    // ==================== regrid conservation of rho V: begin (docs/spec/force.md 3)
    if (comp::owes(prm)) {
        const double rho = 1.0 + drho;
        double x[3], w[3], cp[3], cn[3], vv[3];
        comp_slot_centre(f, prm, (int64_t)s, c, x);
        comp::raw_velocity(j, rho, w);
        comp::force_fields(prm, x, cp, cn);
        force::pend(prm.force, cp, w, vv);
        for (int a = 0; a < 3; ++a) j[a] = rho * vv[a];
    }
    // ==================== regrid conservation of rho V: end
    return CompCellMJ{drho, {j[0], j[1], j[2]}};
}

// The block of a cell of a child: the 2 x 2 x 2 fine cells one parent cell covers (x + 2 y + 4 z
// of the parent cell inside the child's octant), as lbm/pool_step.h conserve_block_of.
LBM_HD LBM_INLINE uint32_t comp_conserve_block_of(uint32_t c) {
    return ((c & 3u) >> 1) | ((((c >> 2) & 3u) >> 1) << 1) | (((c >> 4) >> 1) << 2);
}

struct CompBlockFix {
    double dm, dj[3];
    bool on;
};

// The correction of block b (comp_conserve_block_of) of a new child (move m of kind MOVE_PROLONG):
// the parent cell's mass and momentum (old slot, `coarse`) less the mean of the block's fluid
// cells (`fine`). Off when the move is not a refinement, the parent cell is not fluid or the
// block has no fluid cell. As lbm/pool_step.h conserve_block.
template <class S>
LBM_HD LBM_INLINE CompBlockFix comp_conserve_block(const lbm_pool_comp_fields& f, const S& st,
                                                   const lbm_comp_params& fine,
                                                   const lbm_comp_params& coarse,
                                                   const MoveOf& m, uint32_t b) {
    CompBlockFix r{0.0, {0.0, 0.0, 0.0}, false};
    if (m.kind != MOVE_PROLONG) return r;
    const uint32_t bx = b & 1u, by = (b >> 1) & 1u, bz = b >> 2;
    const uint32_t ox = m.octant & 1u, oy = (m.octant >> 1) & 1u, oz = (uint32_t)m.octant >> 2;
    const uint32_t pc = (2u * ox + bx) + 4u * (2u * oy + by) + 16u * (2u * oz + bz);
    const size_t parent = (size_t)m.src[0], child = (size_t)m.dst;
    if (f.flags[parent * PATCH_CELLS + pc] != FLAG_FLUID) return r;
    double sm = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
    int n = 0;
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t fc = (2u * bx + (k & 1u)) + 4u * (2u * by + ((k >> 1) & 1u)) +
                            16u * (2u * bz + (k >> 2));
        if (f.flags[child * PATCH_CELLS + fc] != FLAG_FLUID) continue;
        const CompCellMJ v = comp_conserve_moments(f, st, child, fc, fine);
        sm = sm + v.m;
        sx = sx + v.j[0];
        sy = sy + v.j[1];
        sz = sz + v.j[2];
        ++n;
    }
    if (n == 0) return r;
    const CompCellMJ p = comp_conserve_moments(f, st, parent, pc, coarse);
    const double dn = (double)n;
    r.dm = p.m - sm / dn;
    r.dj[0] = p.j[0] - sx / dn;
    r.dj[1] = p.j[1] - sy / dn;
    r.dj[2] = p.j[2] - sz / dn;
    r.on = true;
    return r;
}

// Cell c of the child of move m takes the correction x of its block by comp_reflux_cell with
// theta of M (the F move wrote it). x.dj is a change of rho V (comp_conserve_moments); the raw
// j of the cell changes by Q^-1 (dj - dm c_prev / 2) at its centre with `fine`'s force, so that
// its rho V = Q j + rho c_prev / 2 changes by dj (docs/spec/force.md 2.4); dj itself without a
// previous force. With one, E keeps E + h (force.md 3): h of the stored F0 before and after.
template <class S>
LBM_HD LBM_INLINE void comp_conserve_apply(const lbm_pool_comp_fields& f, const S& st,
                                           const lbm_comp_params& fine, const MoveOf& m,
                                           const CompBlockFix& x, uint32_t c) {
    if (!x.on) return;
    const size_t child = (size_t)m.dst;
    if (f.flags[child * PATCH_CELLS + c] != FLAG_FLUID) return;
    double fq[Q];
    const size_t base = child * F_PER_PATCH + c;
    for (int q = 0; q < Q; ++q) fq[q] = st.load(f.f[0], base + (size_t)q * PATCH_CELLS);
    const double theta = f.m[child * comp::MC_PER_PATCH + (size_t)comp::MC_THETA * PATCH_CELLS + c];
    double dj[3] = {x.dj[0], x.dj[1], x.dj[2]};
    // ==================== regrid E + h: begin (docs/spec/force.md 3)
    int64_t h_was = 0;
    const bool debt = comp::owes(fine) && f.e[child * PATCH_CELLS + c] != comp::ENERGY_NONE;
    if (debt && !comp_debt_at(f, st, fine, (int64_t)child, c, h_was)) {
        f.e[child * PATCH_CELLS + c] = comp::ENERGY_NONE;
        f.r[child * PATCH_CELLS + c] = 0u;
    }
    // ==================== regrid E + h: end
    if (comp::owes(fine)) {
        double xc[3], cp[3], cn[3], y[3];
        comp_slot_centre(f, fine, (int64_t)child, c, xc);
        comp::force_fields(fine, xc, cp, cn);
        for (int a = 0; a < 3; ++a) y[a] = x.dj[a] - x.dm * cp[a] * 0.5;
        if (force::has(fine.force, LBM_FORCE_SPIN_PREV)) {
            force::mat(fine.force.q_inv, y, dj);
        } else {
            for (int a = 0; a < 3; ++a) dj[a] = y[a];
        }
    }
    comp::comp_reflux_cell(theta, x.dm, dj, fq);
    for (int q = 0; q < Q; ++q) {
        st.store(f.f[0], base + (size_t)q * PATCH_CELLS, fq[q]);
        comp_written(f, st, f.f[0], base + (size_t)q * PATCH_CELLS, q);
    }
    // ==================== regrid E + h: begin (docs/spec/force.md 3)
    if (debt) comp_rebase_debt(f, st, fine, (int64_t)child, c, h_was);
    // ==================== regrid E + h: end
}

} // namespace lbm::pool
