// Element functions of the multi-level step on the slots of a node pool
// (docs/spec/amr_pool.md section 13), shared by the CPU (pool_step_cpu.cpp) and the GPU
// (pool_step_gpu.cu) builds. Each wraps an operator of lbm/coupling.h or lbm/reflux.h in a
// view of one element whose patch is a slot, so the arithmetic is the operator's.
#pragma once

#include <cstdint>

#include "lbm/coupling.h"
#include "lbm/pool_move.h"
#include "lbm/pool_tree.h"
#include "lbm/reflux.h"
#include "lbm/step.h"
#include "lbm_pool_step.h"

namespace lbm::pool {

static_assert(LBM_POOL_SLOT_REAL == REFLUX_REAL, "slot roles are the reflux roles");
static_assert(LBM_POOL_SLOT_GHOST == REFLUX_GHOST, "slot roles are the reflux roles");
static_assert(LBM_POOL_SLOT_COVERED == REFLUX_SLOT_COVERED, "slot roles are the reflux roles");
static_assert(LBM_POOL_SLOT_OTHER == REFLUX_OTHER, "slot roles are the reflux roles");

LBM_HD LBM_INLINE bool slot_ok(const lbm_pool_step_fields& f, int64_t s) {
    return s >= 0 && (uint64_t)s < f.n_slots;
}

// The level view of phase (a) and (b) with F_src = F[parity].
LBM_HD LBM_INLINE LevelView step_view(const lbm_pool_step_fields& f, const nbr_t* nbr,
                                      int parity) {
    LevelView v;
    v.f_src = f.f[parity];
    v.f_dst = f.f[1 - parity];
    v.m = f.m;
    v.flags = f.flags;
    v.nbr = nbr;
    v.wall_u = f.wall_u;
    v.nu_t = nullptr;
    v.wall_mask = nullptr;
    v.origin = f.origin;
    return v;
}

// Cell c of ghost slot `dst` in octant `oct` of the coarse slot `src`: the coarse-to-fine
// operator into F[fine_parity]. Returns false when the coarse stencil was not complete.
// `fine` and `coarse` carry the forces of the two levels (docs/spec/force.md 4).
template <class S>
LBM_HD LBM_INLINE bool step_prolong_cell(const lbm_pool_step_fields& f, const nbr_t* nbr,
                                         const S& st, const Params& fine, const Params& coarse,
                                         int fine_parity, int64_t dst, int64_t src, uint8_t oct,
                                         uint32_t c) {
    const nbr_t s = (nbr_t)src;
    const ProlongView v{f.m, f.flags, nbr, f.f[fine_parity], f.flags, &s, &oct, (uint64_t)dst,
                        f.origin};
    return prolong_cell(v, st, fine, coarse, 0, c);
}

// Whether a ghost element reads and writes inside the fields.
LBM_HD LBM_INLINE bool prolong_ok(const lbm_pool_step_fields& f, int64_t dst, int64_t src) {
    return slot_ok(f, dst) && slot_ok(f, src);
}

// Cell c of covered slot `dst` with children kids[0 .. 8): the fine-to-coarse operator from
// F[fine_parity] into F[coarse_parity].
template <class S>
LBM_HD LBM_INLINE void step_restrict_cell(const lbm_pool_step_fields& f, const S& st,
                                          const Params& fine, const Params& coarse,
                                          int fine_parity, int coarse_parity, int64_t dst,
                                          const int64_t* kids, uint32_t c) {
    nbr_t k[CHILDREN];
    for (int o = 0; o < CHILDREN; ++o) k[o] = (nbr_t)kids[o];
    const RestrictView v{f.f[fine_parity], f.flags, f.f[coarse_parity], f.flags, k,
                         (uint64_t)dst,    f.origin, f.origin};
    restrict_cell(v, st, fine, coarse, 0, c);
}

LBM_HD LBM_INLINE bool restrict_ok(const lbm_pool_step_fields& f, int64_t dst,
                                   const int64_t* kids) {
    bool ok = slot_ok(f, dst);
    for (int o = 0; o < CHILDREN; ++o) ok = ok && (kids[o] == -1 || slot_ok(f, kids[o]));
    return ok;
}

// What the refluxing passes of interface node n read: its slot and the slots of the ghosts of
// its group (lbm-mesh: the ghosts whose coarse leaf it is), -1 where there is none.
struct Interface {
    nbr_t slot;
    nbr_t kids[CHILDREN];
    bool valid;
};

LBM_HD LBM_INLINE Interface interface_of(const TreeView& t, const lbm_pool_step_fields& f,
                                         uint64_t n) {
    Interface it;
    it.valid = n < t.n_nodes;
    it.slot = -1;
    for (int o = 0; o < CHILDREN; ++o) it.kids[o] = -1;
    if (!it.valid) return it;
    it.slot = (nbr_t)table_slot(t, (int64_t)n);
    it.valid = slot_ok(f, it.slot);
    const int64_t g = t.child[n];
    if (g < 0) return it;
    for (int o = 0; o < CHILDREN; ++o) {
        if (!((t.role[n] >> o) & 1)) continue;
        const int64_t s = table_slot(t, g + o);
        it.kids[o] = (nbr_t)s;
        it.valid = it.valid && (s == -1 || slot_ok(f, s));
    }
    return it;
}

// Cell c of the refluxing pass `pass` (LBM_POOL_REFLUX_*) for one interface, whose
// accumulators start at acc.
template <class S>
LBM_HD LBM_INLINE void step_reflux_cell(const lbm_pool_step_fields& f, const nbr_t* nbr,
                                        const S& st, int pass, int arg, int coarse_parity,
                                        int fine_parity, const Interface& it, double* acc,
                                        uint32_t c) {
    RefluxView v;
    v.coarse_f = f.f[coarse_parity];
    v.coarse_flags = f.flags;
    v.coarse_nbr = nbr;
    v.covered_begin = 0;
    v.covered_end = 0;
    v.fine_f = f.f[fine_parity];
    v.fine_flags = f.flags;
    v.fine_nbr = nbr;
    v.real_begin = 0;
    v.real_end = 0;
    v.ghost_begin = 0;
    v.ghost_end = 0;
    v.patches = &it.slot;
    v.children = it.kids;
    v.acc = acc;
    v.slot_role = f.slot_role;
    switch (pass) {
    case LBM_POOL_REFLUX_COARSE: reflux_coarse_cell(v, st, 0, c); break;
    case LBM_POOL_REFLUX_FINE: reflux_fine_cell(v, st, arg, 0, c); break;
    default: reflux_apply_cell(v, st, arg, 0, c); break;
    }
}

// ------------------------------------------------ conservation after refinement (13.8, S-D3)

// Mass and momentum of cell c of slot s in F: drho and rho V, V = pend(w) at the cell's centre
// with `prm`'s force (docs/spec/force.md 3; `origin` the slot origins, read only with
// LBM_FORCE_FIELD); the raw j without a previous force (pend(w) = w). Under the V rule
// (amr_pool.md 14.28) a new child already has the parent's V, so matching rho u = j +
// rho a / 2 instead added rho (a_c - a_f) / 2 to the child (S-D7, 13.8).
struct CellMJ {
    double m, jx, jy, jz;
};

// True when the stored distributions of the level carry a half step of the previous force
// (force.md 2.1): pend(w) differs from w only then.
LBM_HD LBM_INLINE bool step_owes(const Params& prm) {
    const lbm_force_step& s = prm.force;
    if ((s.kind & (LBM_FORCE_FIELD | LBM_FORCE_SPIN_PREV)) != 0) return true;
    return s.prev.a0[0] != 0.0 || s.prev.a0[1] != 0.0 || s.prev.a0[2] != 0.0;
}

template <class S>
LBM_HD LBM_INLINE CellMJ conserve_moments(const void* f, const int32_t* origin, const S& st,
                                          size_t s, uint32_t c, const Params& prm) {
    double v[Q];
    const size_t base = s * F_PER_PATCH + c;
    for (int q = 0; q < Q; ++q) v[q] = st.load(f, base + (size_t)q * PATCH_CELLS);
    const RawMoments r = raw_moments(v);
    CellMJ out{r.drho, r.jx, r.jy, r.jz};
    // ==================== regrid conservation of rho V: begin (docs/spec/force.md 3)
    if (step_owes(prm)) {
        const double rho = 1.0 + r.drho;
        const double inv_rho = 1.0 / rho;
        const double w[3] = {r.jx * inv_rho, r.jy * inv_rho, r.jz * inv_rho};
        double x[3], cp[3], cn[3], vv[3];
        const double* px = force::centre_at(prm.force, origin, (uint64_t)s, c, x);
        force::fields(prm.force, px, cp, cn);
        force::pend(prm.force, cp, w, vv);
        out.jx = rho * vv[0];
        out.jy = rho * vv[1];
        out.jz = rho * vv[2];
    }
    // ==================== regrid conservation of rho V: end
    return out;
}

// The block of a cell of a child: the 2 x 2 x 2 fine cells one parent cell covers
// (x + 2 y + 4 z of the parent cell inside the child's octant).
LBM_HD LBM_INLINE uint32_t conserve_block_of(uint32_t c) {
    return ((c & 3u) >> 1) | ((((c >> 2) & 3u) >> 1) << 1) | (((c >> 4) >> 1) << 2);
}

// The correction of block b of a new child (move m of kind MOVE_PROLONG): the parent cell's
// mass and momentum (old slot, parameters `coarse`) less the mean of the block's fluid cells
// (parameters `fine`). Off when the move is not a refinement, the parent cell is not fluid
// or the block has no fluid cell.
struct BlockFix {
    double dm, dj[3];
    bool on;
};

template <class S>
LBM_HD LBM_INLINE BlockFix conserve_block(const void* f, const uint8_t* flags,
                                          const int32_t* origin, const S& st, const Params& fine,
                                          const Params& coarse, const MoveOf& m, uint32_t b) {
    BlockFix r{0.0, {0.0, 0.0, 0.0}, false};
    if (m.kind != MOVE_PROLONG) return r;
    const uint32_t bx = b & 1u, by = (b >> 1) & 1u, bz = b >> 2;
    const uint32_t ox = m.octant & 1u, oy = (m.octant >> 1) & 1u, oz = (uint32_t)m.octant >> 2;
    const uint32_t pc = (2u * ox + bx) + 4u * (2u * oy + by) + 16u * (2u * oz + bz);
    const size_t parent = (size_t)m.src[0], child = (size_t)m.dst;
    if (flags[parent * PATCH_CELLS + pc] != FLAG_FLUID) return r;
    double sm = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
    int n = 0;
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t fc = (2u * bx + (k & 1u)) + 4u * (2u * by + ((k >> 1) & 1u)) +
                            16u * (2u * bz + (k >> 2));
        if (flags[child * PATCH_CELLS + fc] != FLAG_FLUID) continue;
        const CellMJ v = conserve_moments(f, origin, st, child, fc, fine);
        sm = sm + v.m;
        sx = sx + v.jx;
        sy = sy + v.jy;
        sz = sz + v.jz;
        ++n;
    }
    if (n == 0) return r;
    const CellMJ p = conserve_moments(f, origin, st, parent, pc, coarse);
    const double dn = (double)n;
    r.dm = p.m - sm / dn;
    r.dj[0] = p.jx - sx / dn;
    r.dj[1] = p.jy - sy / dn;
    r.dj[2] = p.jz - sz / dn;
    r.on = true;
    return r;
}

// Cell c of the child of move m takes the correction x of its block, as reflux_apply_cell
// distributes one: the mass to every direction in proportion to its weight, the momentum by
// halves to the two axis directions with opposite signs. x.dj is a change of rho V
// (conserve_moments); the raw j of the cell changes by Q^-1 (dj - dm c_prev / 2) at its
// centre with `fine`'s force, so that its rho V = Q j + rho c_prev / 2 changes by dj
// (docs/spec/force.md 2.4); dj itself without a previous force.
template <class S>
LBM_HD LBM_INLINE void conserve_apply(void* f, const uint8_t* flags, const int32_t* origin,
                                      const S& st, const Params& fine, const MoveOf& m,
                                      const BlockFix& bx, uint32_t c) {
    if (!bx.on) return;
    const size_t child = (size_t)m.dst;
    if (flags[child * PATCH_CELLS + c] != FLAG_FLUID) return;
    BlockFix x = bx;
    if (step_owes(fine)) {
        double xc[3], cp[3], cn[3], y[3];
        const double* px = force::centre_at(fine.force, origin, (uint64_t)child, c, xc);
        force::fields(fine.force, px, cp, cn);
        for (int a = 0; a < 3; ++a) y[a] = bx.dj[a] - bx.dm * cp[a] * 0.5;
        if (force::has(fine.force, LBM_FORCE_SPIN_PREV)) {
            force::mat(fine.force.q_inv, y, x.dj);
        } else {
            for (int a = 0; a < 3; ++a) x.dj[a] = y[a];
        }
    }
    for (int q = 0; q < Q; ++q) {
        const size_t idx = (child * Q + (size_t)q) * PATCH_CELLS + c;
        double v = st.load(f, idx);
        v = v + dir_weight(q) * x.dm;
        // +x 14, -x 12, +y 16, -y 10, +z 22, -z 4
        if (q == 14) v = v + 0.5 * x.dj[0];
        if (q == 12) v = v - 0.5 * x.dj[0];
        if (q == 16) v = v + 0.5 * x.dj[1];
        if (q == 10) v = v - 0.5 * x.dj[1];
        if (q == 22) v = v + 0.5 * x.dj[2];
        if (q == 4) v = v - 0.5 * x.dj[2];
        st.store(f, idx, v);
    }
}


// ------------------------------------------------ several devices (13.9)

// Whether a device that holds a copy of slot b wrote entry q of its cell c in F_dst, so that
// the owner of b takes the value it sends back: the push (lbm/step.h push_dir) writes that
// entry from the cell c - c_q when the cell and c are fluid, and otherwise c itself writes it
// (bounce-back, the rest value) or nothing does. `owner[s]` is the device of slot s.
LBM_HD LBM_INLINE bool merge_takes(const lbm_pool_step_fields& f, const nbr_t* nbr,
                                   const uint8_t* owner, uint32_t sender, size_t b, int q,
                                   uint32_t c) {
    if (f.flags[b * PATCH_CELLS + c] != FLAG_FLUID) return false;
    const PushTarget from = push_target((int)c, dir_opp(q));
    const nbr_t s = nbr[b * NBR + from.nbr];
    if (s < 0 || (uint64_t)s >= f.n_slots || owner[s] != sender) return false;
    return f.flags[(size_t)s * PATCH_CELLS + from.cell] == FLAG_FLUID;
}

// Cell c of slot b takes from row (the [27][64] F_dst values of b that `sender` pushed into
// its copy) the entries the sender wrote, into F[parity]. A copy of 8-byte words: no
// arithmetic, any storage.
LBM_HD LBM_INLINE void merge_cell(const lbm_pool_step_fields& f, const nbr_t* nbr,
                                  const uint8_t* owner, uint32_t sender, int parity, size_t b,
                                  const uint64_t* row, uint32_t c) {
    uint64_t* dst = static_cast<uint64_t*>(f.f[parity]) + b * Q * PATCH_CELLS;
    for (int q = 0; q < Q; ++q) {
        if (merge_takes(f, nbr, owner, sender, b, q, c)) {
            dst[(size_t)q * PATCH_CELLS + c] = row[(size_t)q * PATCH_CELLS + c];
        }
    }
}

} // namespace lbm::pool
