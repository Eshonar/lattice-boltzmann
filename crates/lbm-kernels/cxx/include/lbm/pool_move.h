// Element functions of the data move of a regrid (docs/spec/amr_pool.md section 6.3), shared
// by the CPU (pool_move_cpu.cpp) and the GPU (pool_move_gpu.cu) builds. The move of a node is
// read from the tree between the derive and the finish (move_kind in lbm/pool_tree.h); the
// operators are those of lbm/coupling.h, called on a view of one element whose first patch is
// the destination slot.
#pragma once

#include <cstdint>

#include "lbm/coupling.h"
#include "lbm/pool_tree.h"
#include "lbm_pool_move.h"

namespace lbm::pool {

// What the move of a node reads and writes.
struct MoveOf {
    int kind;                // MOVE_*
    int64_t dst;             // slot of the node
    int64_t src[CHILDREN];   // PROLONG: src[0] the parent's slot; RESTRICT: the children's
    uint8_t octant;          // PROLONG: octant of the node in its parent
    bool valid;              // every index lies inside the pools
};

LBM_HD LBM_INLINE MoveOf move_of(const TreeView& t, uint64_t i, uint64_t n_slots) {
    MoveOf m;
    m.kind = MOVE_NONE;
    m.dst = -1;
    m.octant = (uint8_t)(i % CHILDREN);
    m.valid = i < t.n_nodes;
    for (int o = 0; o < CHILDREN; ++o) m.src[o] = -1;
    if (!m.valid) return m;
    m.kind = move_kind(t, i);
    m.dst = t.data[i];
    if (m.kind == MOVE_NONE) return m;
    m.valid = m.dst >= 0 && (uint64_t)m.dst < n_slots;
    if (m.kind == MOVE_PROLONG) {
        const int64_t p = t.parent[i / CHILDREN];
        m.src[0] = t.data[p];
        m.valid = m.valid && m.src[0] >= 0 && (uint64_t)m.src[0] < n_slots;
    } else {
        const int64_t c = t.child[i];
        if (c < 0 || (uint64_t)c + CHILDREN > t.n_nodes) {
            m.valid = false;
            return m;
        }
        for (int o = 0; o < CHILDREN; ++o) {
            m.src[o] = t.data[(uint64_t)c + (uint64_t)o];
            // a merged group was eight real leaves, each with a slot
            m.valid = m.valid && m.src[o] >= 0 && (uint64_t)m.src[o] < n_slots;
        }
    }
    return m;
}

// Cell c of the move m. `self` are the parameters of the node's level, `coarse` those of the
// level above (read by new children), `finer` those of the next level (read by merged
// patches); at a regrid every level's prev is its now (docs/spec/force.md 4). Returns 1 when
// a fluid cell of a new child fell back to its parent cell because the coarse stencil was not
// complete (coupling.md 3.3), else 0.
template <class S>
LBM_HD LBM_INLINE uint32_t move_cell(const lbm_pool_move_fields& f, const nbr_t* nbr_old,
                                     const S& st, const Params& self, const Params& coarse,
                                     const Params& finer, const MoveOf& m, uint32_t c) {
    if (m.kind == MOVE_PROLONG) {
        const nbr_t src = (nbr_t)m.src[0];
        const uint8_t oct = m.octant;
        const ProlongView v{f.m,    f.flags, nbr_old, f.f,
                            f.flags, &src,   &oct,    (uint64_t)m.dst, f.origin};
        return prolong_cell(v, st, self, coarse, 0, c) ? 0u : 1u;
    }
    if (m.kind == MOVE_RESTRICT) {
        nbr_t kids[CHILDREN];
        for (int o = 0; o < CHILDREN; ++o) kids[o] = (nbr_t)m.src[o];
        const RestrictView v{f.f, f.flags, f.f, f.flags, kids, (uint64_t)m.dst, f.origin, f.origin};
        restrict_cell(v, st, finer, self, 0, c);
    }
    return 0u;
}

} // namespace lbm::pool
