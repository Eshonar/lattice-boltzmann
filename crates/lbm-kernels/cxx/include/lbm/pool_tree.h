// Element functions of the node pool of device-resident AMR (docs/spec/amr_pool.md sections 4
// and 6.2): node rows, roles, ghost groups, data slots and kernel tables. Every function reads
// the state left by earlier passes and writes only the nodes and outputs of its own element,
// so a pass gives the same bits in any order, on any number of threads and on the GPU. The
// CPU entry points (pool_tree_cpu.cpp) run them over ranges, the GPU kernels
// (pool_tree_gpu.cu) over grid-stride loops; the sequence of passes is the Rust driver's
// (crates/lbm-pool/src/tree.rs).
//
// The rules are those of crates/lbm-mesh/src/build.rs (Tree::link, Tree::topology), with node
// numbers of the pool instead of ranks per level.
#pragma once

#include <cstdint>

#include "lbm/lattice.h"
#include "lbm/platform.h"
#include "lbm_pool.h"

namespace lbm::pool {

using TreeView = ::lbm_pool_tree_view;
using TreeArgs = ::lbm_pool_tree_args;

constexpr uint8_t ST_VOID = LBM_POOL_VOID;
constexpr uint8_t ST_REAL = LBM_POOL_REAL;
constexpr uint8_t ST_INNER = LBM_POOL_INNER;
constexpr uint8_t ST_ABSENT = LBM_POOL_ABSENT;
constexpr uint8_t ST_GHOST = LBM_POOL_GHOST;
constexpr uint8_t ROLE_COVERED = LBM_POOL_ROLE_COVERED;
constexpr uint8_t ROLE_UNBALANCED = LBM_POOL_ROLE_UNBALANCED;
constexpr uint8_t MARK_REFINE = LBM_POOL_MARK_REFINE;
constexpr uint8_t MARK_MERGE = LBM_POOL_MARK_MERGE;
constexpr int CHILDREN = 8;

// The neighbour in slot n of the child in octant o is the child in octant *co of the parent's
// neighbour in slot *pn (lbm-mesh key.rs CHILD_NBR).
LBM_HD LBM_INLINE void child_nbr(int o, int n, int* pn, int* co) {
    int p = 0;
    int c = 0;
    int stride = 1;
    for (int a = 0; a < 3; ++a) {
        const int off = (a == 0 ? n % 3 : (a == 1 ? (n / 3) % 3 : n / 9)) - 1;
        const int s = ((o >> a) & 1) + off;
        const int shift = s < 0 ? -1 : (s > 1 ? 1 : 0);
        p += (shift + 1) * stride;
        c |= (s & 1) << a;
        stride *= 3;
    }
    *pn = p;
    *co = c;
}

// Row entry for a position inside octant o of the leaf `leaf` one level up.
LBM_HD LBM_INLINE int64_t marker(int64_t leaf, int o) { return -2 - (leaf * CHILDREN + o); }

LBM_HD LBM_INLINE int popcount8(uint8_t m) {
    int n = 0;
    for (int o = 0; o < CHILDREN; ++o) n += (m >> o) & 1;
    return n;
}

// Whether the node holds a patch of some role, so a data slot.
LBM_HD LBM_INLINE bool needs_data(const TreeView& t, uint64_t i) {
    const uint8_t s = t.state[i];
    return s == ST_REAL || s == ST_GHOST || (s == ST_INNER && t.role[i] == ROLE_COVERED);
}

// ---------------------------------------------------------- decision (section 6.1)

constexpr uint8_t DEC_SEED = LBM_POOL_DEC_SEED;
constexpr uint8_t DEC_REQ = LBM_POOL_DEC_REQ;
constexpr uint8_t DEC_REF = LBM_POOL_DEC_REF;
constexpr uint8_t DEC_DENY = LBM_POOL_DEC_DENY;
constexpr uint8_t DEC_COK = LBM_POOL_DEC_COK;
constexpr uint8_t DEC_VETO = LBM_POOL_DEC_VETO;
constexpr uint8_t DEC_CAND = LBM_POOL_DEC_CAND;
constexpr uint8_t DEC_GRP = LBM_POOL_DEC_GRP;
constexpr uint8_t LOCK_BAND = LBM_POOL_LOCK_BAND;
constexpr uint8_t LOCK_NEXT = LBM_POOL_LOCK_NEXT;
constexpr uint8_t DIST_NONE = LBM_POOL_DIST_NONE;

LBM_HD LBM_INLINE bool is_covered(const TreeView& t, int64_t n) {
    return n >= 0 && t.state[n] == ST_INNER && t.role[n] == ROLE_COVERED;
}

// A patch the buffer sweep walks over: real or covered (lbm-mesh adapt.rs sweep_buffer).
LBM_HD LBM_INLINE bool sweep_node(const TreeView& t, int64_t n) {
    return n >= 0 && (t.state[n] == ST_REAL || is_covered(t, n));
}

// The octant of a sibling group whose neighbour in slot s lies in the adjacent group in that
// direction (lbm-mesh key.rs DIR_OCTANT).
LBM_HD LBM_INLINE int dir_octant(int s) {
    return (s % 3 == 2 ? 1 : 0) | ((s / 3) % 3 == 2 ? 2 : 0) | (s / 9 == 2 ? 4 : 0);
}

// Whether node p is the parent of a group that is still a merge candidate.
LBM_HD LBM_INLINE bool candidate_group(const TreeView& t, uint64_t p) {
    return t.state[p] == ST_INNER && t.child[p] >= 0 && (t.dec[t.child[p]] & DEC_CAND) != 0;
}

// Erosion (merge_level): the candidate group under p touches, in one of its 26 directions, a
// real patch that stays fine (not a candidate, not excused by a band) or a covered patch.
LBM_HD LBM_INLINE uint64_t erodes(const TreeView& t, uint64_t p) {
    if (!candidate_group(t, p)) return 0u;
    const uint64_t c0 = (uint64_t)t.child[p];
    for (int s = 0; s < NBR; ++s) {
        if (s == NBR_SELF) continue;
        const int64_t y = t.nbr[(c0 + (uint64_t)dir_octant(s)) * NBR + (uint64_t)s];
        if (y < 0) continue;
        if (t.state[y] == ST_REAL) {
            const uint8_t d = t.dec[y];
            const uint8_t k = t.lock[y];
            const bool excused = k == LOCK_BAND || (k == LOCK_NEXT && (d & DEC_COK) != 0);
            if ((d & DEC_CAND) == 0 && !excused) return 1u;
        } else if (is_covered(t, y)) {
            return 1u;
        }
    }
    return 0u;
}

// Balance of a merge (merge_level): after it the parent is a leaf one level up, so no real
// neighbour of the group may be refined and every covered one must be merged itself.
LBM_HD LBM_INLINE uint64_t merge_unbalanced(const TreeView& t, uint64_t p) {
    if (!candidate_group(t, p)) return 0u;
    const uint64_t c0 = (uint64_t)t.child[p];
    for (int o = 0; o < CHILDREN; ++o) {
        const int64_t* row = t.nbr + (c0 + (uint64_t)o) * NBR;
        for (int s = 0; s < NBR; ++s) {
            int pn, co;
            child_nbr(o, s, &pn, &co);
            if (pn == NBR_SELF) continue;
            const int64_t y = row[s];
            if (y < 0) continue;
            if (t.state[y] == ST_REAL) {
                if (t.dec[y] & DEC_REF) return 1u;
            } else if (is_covered(t, y)) {
                const uint64_t g = (uint64_t)t.child[y];
                for (int q = 0; q < CHILDREN; ++q) {
                    const uint64_t c = g + (uint64_t)q;
                    if (t.state[c] != ST_REAL || (t.dec[c] & DEC_GRP) == 0) return 1u;
                }
            }
        }
    }
    return 0u;
}

// ---------------------------------------------------------- several devices (section 8)

constexpr uint8_t NEED_OWN = LBM_POOL_NEED_OWN;
constexpr uint8_t NEED_HALO = LBM_POOL_NEED_HALO;
constexpr uint8_t NEED_GSRC = LBM_POOL_NEED_GSRC;
constexpr uint8_t NEED_CKID = LBM_POOL_NEED_CKID;
constexpr uint8_t NEED_MSRC = LBM_POOL_NEED_MSRC;
constexpr uint8_t NEED_MIG = LBM_POOL_NEED_MIG;
constexpr uint8_t NEED_RFX = LBM_POOL_NEED_RFX;

// Cut k of level l (8.2): levels past the last one with cuts take its cuts shifted by 3 bits
// a level; "the end" (UINT64_MAX) stays the end.
LBM_HD LBM_INLINE uint64_t cut_at(const uint64_t* cuts, uint32_t n_dev, uint32_t cut_levels,
                                  uint32_t l, uint32_t k) {
    const uint32_t m = n_dev - 1u;
    const uint32_t src = l < cut_levels ? l : cut_levels - 1u;
    const uint32_t shift = 3u * (l - src);
    const uint64_t c = cuts[(uint64_t)src * m + k];
    if (shift == 0u || c == UINT64_MAX) return c;
    if (shift >= 64u || c > (UINT64_MAX >> shift)) return UINT64_MAX;
    return c << shift;
}

// The device that owns the patch at level l with Morton code `key`: the number of the level's
// cuts at or below the key.
LBM_HD LBM_INLINE uint32_t owner_by(const uint64_t* cuts, uint32_t n_dev, uint32_t cut_levels,
                                    uint32_t l, uint64_t key) {
    if (n_dev <= 1u || !cuts || cut_levels == 0u) return 0u;
    uint32_t d = 0u;
    for (uint32_t k = 0u; k + 1u < n_dev; ++k) {
        d += cut_at(cuts, n_dev, cut_levels, l, k) <= key ? 1u : 0u;
    }
    return d;
}

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
constexpr uint64_t OWN_TOP = 1ull << 63;

// Whether `key` of the own level is in the own set (the keys are increasing).
LBM_HD LBM_INLINE bool in_own(const TreeView& t, uint64_t key) {
    uint64_t lo = 0u, hi = t.n_own;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2u;
        if (t.own_keys[mid] < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo < t.n_own && t.own_keys[lo] == key;
}

// Whether the patch at level l with Morton code `key` is in the own set: only patches of the own
// level are.
LBM_HD LBM_INLINE bool in_own_at(const TreeView& t, uint32_t l, uint64_t key) {
    return t.n_own != 0u && l == t.own_level && in_own(t, key);
}

// The key the cuts of level l order the patch `key` by: on the own level the top bit marks the
// part that comes second (Morton keys of a tree stay below it).
LBM_HD LBM_INLINE uint64_t cut_key(const TreeView& t, uint32_t l, uint64_t key) {
    if (t.n_own == 0u || l != t.own_level) return key;
    return (in_own_at(t, l, key) == (t.own_top != 0u)) ? key | OWN_TOP : key;
}
// ==================== own set of a level: end

LBM_HD LBM_INLINE uint32_t owner_at(const TreeView& t, uint32_t l, uint64_t key) {
    return owner_by(t.cuts, t.n_devices, t.cut_levels, l, cut_key(t, l, key));
}

LBM_HD LBM_INLINE uint32_t owner(const TreeView& t, uint64_t i) {
    return owner_at(t, t.level[i], t.key[i]);
}

// The owner under the cuts before a recut (the same cuts outside a recut).
LBM_HD LBM_INLINE uint32_t owner_old(const TreeView& t, uint64_t i) {
    return owner_by(t.cuts_old ? t.cuts_old : t.cuts, t.n_devices, t.cut_levels, t.level[i],
                    cut_key(t, t.level[i], t.key[i]));
}

// Whether node n holds a patch that this device keeps a slot for.
LBM_HD LBM_INLINE bool held(const TreeView& t, int64_t n) {
    return n >= 0 && needs_data(t, (uint64_t)n) && t.need[n] != 0;
}

// Whether node i has a covered patch among its 26 same-level neighbours (the interface patches
// of lbm-kernels RefluxLinks::new).
LBM_HD LBM_INLINE bool touches_covered(const TreeView& t, uint64_t i) {
    const int64_t* row = t.nbr + i * NBR;
    for (int s = 0; s < NBR; ++s) {
        if (s == NBR / 2) continue;
        const int64_t n = row[s];
        if (n >= 0 && t.state[n] == ST_INNER && t.role[n] == ROLE_COVERED) return true;
    }
    return false;
}

// The need bits (LBM_POOL_NEED_*, amr_pool.md 8.3) of node i on device d, of those in `mask`.
// Every bit is a pull over relations that are symmetric for patches (same-level rows), so
// any device can ask it of any device. MSRC reads the marks of the decision on the old tree.
LBM_HD LBM_INLINE uint8_t need_of(const TreeView& t, uint64_t i, uint32_t d, uint8_t mask) {
    if (!needs_data(t, i)) return 0u;
    uint8_t m = 0u;
    const uint32_t l = t.level[i];
    if ((mask & NEED_OWN) && owner(t, i) == d) m |= NEED_OWN;
    if (mask & (NEED_HALO | NEED_GSRC | NEED_MSRC)) {
        const int64_t* row = t.nbr + i * NBR;
        for (int s = 0; s < NBR; ++s) {
            const int64_t r = s == NBR_SELF ? (int64_t)i : row[s];
            if (r < 0) continue;
            if ((mask & NEED_HALO) && s != NBR_SELF && needs_data(t, (uint64_t)r) &&
                owner(t, (uint64_t)r) == d) {
                m |= NEED_HALO;
            }
            if (t.state[r] != ST_REAL || t.child[r] < 0) continue;
            // r is a leaf with children: a ghost group (or, during a regrid, nothing yet).
            if ((mask & NEED_GSRC) && !(m & NEED_GSRC)) {
                const uint64_t g0 = (uint64_t)t.child[r];
                for (int o = 0; o < CHILDREN; ++o) {
                    const uint64_t c = g0 + (uint64_t)o;
                    if (t.state[c] == ST_GHOST && owner(t, c) == d) {
                        m |= NEED_GSRC;
                        break;
                    }
                }
            }
        }
        // The coarse stencil of a refined leaf: the leaf and the patches of its row.
        if (mask & NEED_MSRC) {
            for (int s = 0; s < NBR && !(m & NEED_MSRC); ++s) {
                const int64_t r = s == NBR_SELF ? (int64_t)i : row[s];
                if (r < 0 || t.state[r] != ST_REAL || t.mark[r] != MARK_REFINE) continue;
                for (int o = 0; o < CHILDREN; ++o) {
                    const uint64_t key = t.key[r] * (uint64_t)CHILDREN + (uint64_t)o;
                    if (owner_at(t, l + 1u, key) == d) {
                        m |= NEED_MSRC;
                        break;
                    }
                }
            }
        }
    }
    if (l > 0u && (mask & (NEED_CKID | NEED_MSRC))) {
        const int64_t p = t.parent[i / CHILDREN];
        if (p >= 0) {
            if ((mask & NEED_CKID) && is_covered(t, p) && owner(t, (uint64_t)p) == d) m |= NEED_CKID;
            // an old child of a merged node
            if ((mask & NEED_MSRC) && t.state[p] == ST_INNER && t.mark[p] == MARK_MERGE &&
                owner(t, (uint64_t)p) == d) {
                m |= NEED_MSRC;
            }
        }
    }
    // The fine refluxing pass of an interface patch reads the F of its ghost children and of
    // their 26 neighbours (lbm/reflux.h reflux_fine_cell, 13.9): a ghost in i's row whose
    // coarse leaf is an interface patch of d.
    if (l > 0u && (mask & NEED_RFX)) {
        const int64_t* row = t.nbr + i * NBR;
        for (int s = 0; s < NBR; ++s) {
            const int64_t r = s == NBR_SELF ? (int64_t)i : row[s];
            if (r < 0 || t.state[r] != ST_GHOST) continue;
            const int64_t p = t.parent[r / CHILDREN];
            if (p >= 0 && owner(t, (uint64_t)p) == d && touches_covered(t, (uint64_t)p)) {
                m |= NEED_RFX;
                break;
            }
        }
    }
    if ((mask & NEED_MIG) && owner(t, i) == d && owner_old(t, i) != d) m |= NEED_MIG;
    return m;
}

// ------------------------------------------------------------- data move (section 6.3)

constexpr int MOVE_NONE = 0;     // the node kept its data, or holds none
constexpr int MOVE_PROLONG = 1;  // new child of a refined leaf: coarse to fine from the parent
constexpr int MOVE_RESTRICT = 2; // merged node: fine to coarse from its old children

// How node i gets its data between the derive and the finish (tree::transfer_of of
// crates/lbm-pool): the marks are still set and a merged node still points to its old
// children, whose slots are released by the finish only.
LBM_HD LBM_INLINE int move_kind(const TreeView& t, uint64_t i) {
    if (t.state[i] != ST_REAL) return MOVE_NONE;
    if (t.mark[i] == MARK_MERGE) return MOVE_RESTRICT;
    if (t.level[i] > 0) {
        const int64_t p = t.parent[i / CHILDREN];
        if (p >= 0 && t.mark[p] == MARK_REFINE) return MOVE_PROLONG;
    }
    return MOVE_NONE;
}

// Patches node i holds once derived (threshold search, amr_pool.md 6.8): a leaf is a real
// patch and one ghost patch per ghost octant, a covered refined node one patch. The roles are
// those of the role pass over the tree as it is.
LBM_HD LBM_INLINE uint64_t patches_held(const TreeView& t, uint64_t i) {
    const uint8_t s = t.state[i];
    if (s == ST_REAL) return 1u + (uint64_t)popcount8(t.role[i]);
    return (s == ST_INNER && t.role[i] == ROLE_COVERED) ? 1u : 0u;
}

// ------------------------------------------------------------------------ selection passes

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
// Bit o is set when octant o of node i is a ghost node whose key is in the own set (`own`) or
// is not.
LBM_HD LBM_INLINE uint8_t ghost_part(const TreeView& t, uint64_t i, bool own) {
    uint8_t bits = 0u;
    for (int o = 0; o < CHILDREN; ++o) {
        const uint64_t c = (uint64_t)t.child[i] + (uint64_t)o;
        if (((t.role[i] >> o) & 1) && in_own_at(t, t.level[c], t.key[c]) == own) {
            bits = (uint8_t)(bits | (1u << o));
        }
    }
    return bits;
}
// ==================== own set of a level: end

LBM_HD LBM_INLINE uint64_t select_count(const TreeView& t, int pass, uint64_t i) {
    const uint8_t s = t.state[i];
    switch (pass) {
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    case LBM_POOL_SEL_REAL_OWN:
    case LBM_POOL_SEL_REAL_REST:
        return (s == ST_REAL && in_own_at(t, t.level[i], t.key[i]) == (pass == LBM_POOL_SEL_REAL_OWN))
                   ? 1u
                   : 0u;
    case LBM_POOL_SEL_GHOST_OWN:
    case LBM_POOL_SEL_GHOST_REST:
        return (s == ST_REAL && t.child[i] >= 0)
                   ? (uint64_t)popcount8(ghost_part(t, i, pass == LBM_POOL_SEL_GHOST_OWN))
                   : 0u;
    case LBM_POOL_SEL_COVERED_OWN:
    case LBM_POOL_SEL_COVERED_REST:
        return (s == ST_INNER && t.role[i] == ROLE_COVERED &&
                in_own_at(t, t.level[i], t.key[i]) == (pass == LBM_POOL_SEL_COVERED_OWN))
                   ? 1u
                   : 0u;
    // ==================== own set of a level: end
    case LBM_POOL_SEL_EXPAND:
        return s == ST_INNER ? (uint64_t)CHILDREN : 0u;
    case LBM_POOL_SEL_REAL:
        return s == ST_REAL ? 1u : 0u;
    case LBM_POOL_SEL_GHOST:
        return (s == ST_REAL && t.child[i] >= 0) ? (uint64_t)popcount8(t.role[i]) : 0u;
    case LBM_POOL_SEL_COVERED:
        return (s == ST_INNER && t.role[i] == ROLE_COVERED) ? 1u : 0u;
    case LBM_POOL_SEL_ORPHAN: {
        if (i % CHILDREN != 0) return 0u;
        const int64_t p = t.parent[i / CHILDREN];
        return (p >= 0 && t.child[p] != (int64_t)i) ? 1u : 0u;
    }
    case LBM_POOL_SEL_SLOT_DROP:
        return (t.data[i] >= 0 && !held(t, (int64_t)i)) ? 1u : 0u;
    case LBM_POOL_SEL_ERODE:
        return erodes(t, i);
    case LBM_POOL_SEL_UNBALANCED:
        return merge_unbalanced(t, i);
    case LBM_POOL_SEL_MOVED:
        // only the patches this device owns are moved into (8.6)
        return (move_kind(t, i) != MOVE_NONE && (t.need[i] & NEED_OWN)) ? 1u : 0u;
    case LBM_POOL_SEL_PEER:
        return t.peer[i] != 0 ? 1u : 0u;
    case LBM_POOL_SEL_INTERFACE:
        return (s == ST_REAL && (t.need[i] & NEED_OWN) && touches_covered(t, i)) ? 1u : 0u;
    default:
        return 0u;
    }
}

// Writes the select_count(t, pass, i) selections of node i to out[0 ..].
LBM_HD LBM_INLINE void select_write(const TreeView& t, int pass, uint64_t i, uint64_t* out) {
    switch (pass) {
    case LBM_POOL_SEL_EXPAND:
        for (int o = 0; o < CHILDREN; ++o) out[o] = (uint64_t)t.child[i] + (uint64_t)o;
        return;
    case LBM_POOL_SEL_GHOST: {
        int k = 0;
        for (int o = 0; o < CHILDREN; ++o) {
            if ((t.role[i] >> o) & 1) out[k++] = (uint64_t)t.child[i] + (uint64_t)o;
        }
        return;
    }
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    case LBM_POOL_SEL_GHOST_OWN:
    case LBM_POOL_SEL_GHOST_REST: {
        const uint8_t bits = ghost_part(t, i, pass == LBM_POOL_SEL_GHOST_OWN);
        int k = 0;
        for (int o = 0; o < CHILDREN; ++o) {
            if ((bits >> o) & 1) out[k++] = (uint64_t)t.child[i] + (uint64_t)o;
        }
        return;
    }
    // ==================== own set of a level: end
    default:
        out[0] = i;
        return;
    }
}

// ------------------------------------------------------------------------------ map passes

// Row of tree node c (level >= 1) from its parent's row: same-level nodes, -1, or a marker for
// a position inside a leaf one level up. A parent slot that is itself a marker or -1 gives -1
// (a marker there is the parent's 2:1 violation, reported by its role).
LBM_HD LBM_INLINE void tree_row(const TreeView& t, uint64_t c) {
    const int64_t p = t.parent[c / CHILDREN];
    const int o = (int)(c % CHILDREN);
    const int64_t* prow = t.nbr + (uint64_t)p * NBR;
    int64_t* row = t.nbr + c * NBR;
    for (int s = 0; s < NBR; ++s) {
        int pn, co;
        child_nbr(o, s, &pn, &co);
        const int64_t n = prow[pn];
        int64_t v = -1;
        if (n >= 0) {
            const uint8_t st = t.state[n];
            if (st == ST_INNER) {
                v = t.child[n] + co;
            } else if (st == ST_REAL) {
                v = marker(n, co);
            }
        }
        row[s] = v;
    }
}

// Role byte of node i; returns 1 for an unbalanced refined node. The parents' roles are
// final (levels go in increasing order) and so are the states of the next level.
LBM_HD LBM_INLINE uint64_t tree_role(const TreeView& t, uint64_t i, bool has_next) {
    const uint8_t st = t.state[i];
    const int64_t* row = t.nbr + i * NBR;
    uint8_t role = 0;
    uint64_t err = 0;
    if (st == ST_INNER) {
        bool marked = false;
        bool real_nbr = false;
        for (int s = 0; s < NBR; ++s) {
            const int64_t n = row[s];
            if (n <= -2) marked = true;
            if (n >= 0 && t.state[n] == ST_REAL) real_nbr = true;
        }
        if (marked) {
            role = ROLE_UNBALANCED;
            err = 1;
        } else if (real_nbr) {
            role = ROLE_COVERED;
        } else if (t.level[i] > 0 && t.role[t.parent[i / CHILDREN]] == ROLE_COVERED) {
            // A covered patch holds the mean of its children, so refined children of a
            // covered patch are kept as covered too (build.rs mark_level).
            role = ROLE_COVERED;
        }
    } else if (st == ST_REAL && has_next) {
        // Octant o is a ghost patch when one of its 26 neighbours on the next level is a leaf.
        for (int o = 0; o < CHILDREN; ++o) {
            for (int s = 0; s < NBR; ++s) {
                int pn, co;
                child_nbr(o, s, &pn, &co);
                const int64_t n = row[pn];
                if (n >= 0 && t.state[n] == ST_INNER && t.state[t.child[n] + co] == ST_REAL) {
                    role |= (uint8_t)(1u << o);
                    break;
                }
            }
        }
    }
    t.role[i] = role;
    return err;
}

// 1 when the leaf needs a ghost group and has none.
LBM_HD LBM_INLINE uint64_t needs_group(const TreeView& t, uint64_t i) {
    return (t.state[i] == ST_REAL && t.role[i] != 0 && t.child[i] < 0) ? 1u : 0u;
}

// Ghost group of leaf i: the group it has, or the one the round gave it (`new_group`, read
// only when it needs one). Octants in the mask become GHOST, the others VOID. A group that
// is no longer needed becomes all VOID but stays linked and keeps its slots until the finish
// (a merged node's old children are the sources of its data). Either way the groups below
// these nodes (ghost groups of old children) are cut off and found as orphans.
LBM_HD LBM_INLINE void ghost_setup(const TreeView& t, uint64_t i, uint64_t new_group) {
    if (t.state[i] != ST_REAL) return;
    const uint8_t mask = t.role[i];
    if (mask != 0) {
        if (t.child[i] < 0) t.child[i] = (int64_t)(new_group * CHILDREN);
        const uint64_t g0 = (uint64_t)t.child[i];
        t.parent[g0 / CHILDREN] = (int64_t)i;
        for (int o = 0; o < CHILDREN; ++o) {
            const uint64_t n = g0 + (uint64_t)o;
            t.key[n] = (t.key[i] << 3) | (uint64_t)o;
            t.level[n] = (uint8_t)(t.level[i] + 1);
            t.state[n] = ((mask >> o) & 1) ? ST_GHOST : ST_VOID;
            t.role[n] = 0;
            t.child[n] = -1;
        }
    } else if (t.child[i] >= 0) {
        for (int o = 0; o < CHILDREN; ++o) {
            const uint64_t n = (uint64_t)t.child[i] + (uint64_t)o;
            t.state[n] = ST_VOID;
            t.role[n] = 0;
            t.child[n] = -1;
        }
    }
}

// Row of ghost node c from the row of its coarse leaf: a position in a refined node is that
// child, a position in a leaf is that leaf's ghost node if it has one there, else -1.
LBM_HD LBM_INLINE void ghost_row(const TreeView& t, uint64_t c) {
    const int64_t p = t.parent[c / CHILDREN];
    const int o = (int)(c % CHILDREN);
    const int64_t* prow = t.nbr + (uint64_t)p * NBR;
    int64_t* row = t.nbr + c * NBR;
    for (int s = 0; s < NBR; ++s) {
        int pn, co;
        child_nbr(o, s, &pn, &co);
        const int64_t n = prow[pn];
        int64_t v = -1;
        if (n >= 0) {
            const uint8_t st = t.state[n];
            if (st == ST_INNER) {
                v = t.child[n] + co;
            } else if (st == ST_REAL) {
                const int64_t g = t.child[n];
                if (g >= 0 && t.state[g + co] == ST_GHOST) v = g + co;
            }
        }
        row[s] = v;
    }
}

// Markers in the row of real node c become the ghost nodes they name; returns 1 when one of
// them names no ghost node (left -1).
LBM_HD LBM_INLINE uint64_t resolve_row(const TreeView& t, uint64_t c) {
    int64_t* row = t.nbr + c * NBR;
    uint64_t err = 0;
    for (int s = 0; s < NBR; ++s) {
        const int64_t e = row[s];
        if (e > -2) continue;
        const int64_t code = -2 - e;
        const int64_t g = t.child[code / CHILDREN];
        const int64_t n = g + code % CHILDREN;
        if (g >= 0 && t.state[n] == ST_GHOST) {
            row[s] = n;
        } else {
            row[s] = -1;
            err = 1;
        }
    }
    return err;
}

// Group of orphan head g0, released: its nodes go back to the unused state. Returns the
// group and sets *err when a node still holds a slot.
LBM_HD LBM_INLINE uint64_t group_free(const TreeView& t, uint64_t g0, uint64_t* err) {
    *err = 0;
    for (int o = 0; o < CHILDREN; ++o) {
        const uint64_t n = g0 + (uint64_t)o;
        if (t.data[n] >= 0) *err = 1;
        t.key[n] = 0;
        t.level[n] = 0;
        t.state[n] = ST_VOID;
        t.role[n] = 0;
        t.mark[n] = 0;
        t.dec[n] = 0;
        t.lock[n] = 0;
        t.dist[n] = 0;
        t.dist_next[n] = 0;
        t.child[n] = -1;
        int64_t* row = t.nbr + n * NBR;
        for (int s = 0; s < NBR; ++s) row[s] = -1;
    }
    t.parent[g0 / CHILDREN] = -1;
    return g0 / CHILDREN;
}

// ------------------------------------------------------- structural change from marks

// 1 when node i carries a mark it cannot take: REFINE on anything but a leaf, MERGE on
// anything but a refined node whose 8 children are unmarked leaves. Reads marks and states
// only, before any of them change.
LBM_HD LBM_INLINE uint64_t check_mark(const TreeView& t, uint64_t i) {
    const uint8_t m = t.mark[i];
    if (m == 0) return 0u;
    if (m == MARK_REFINE) return t.state[i] == ST_REAL ? 0u : 1u;
    if (m != MARK_MERGE || t.state[i] != ST_INNER || t.child[i] < 0) return 1u;
    for (int o = 0; o < CHILDREN; ++o) {
        const uint64_t c = (uint64_t)t.child[i] + (uint64_t)o;
        if (t.state[c] != ST_REAL || t.mark[c] != 0) return 1u;
    }
    return 0u;
}

// 1 when leaf i is to be refined and has no group to turn into its children.
LBM_HD LBM_INLINE uint64_t needs_refine_group(const TreeView& t, uint64_t i) {
    return (t.state[i] == ST_REAL && t.mark[i] == MARK_REFINE && t.child[i] < 0) ? 1u : 0u;
}

// The structural change of node i (section 6.2 B). A leaf to refine becomes a refined node
// whose children are 8 real leaves: its ghost group when it has one (ghost slots kept as
// the children's slots), else the group the round gave it (`new_group`). A node to merge
// becomes a leaf; its old children stay its group, which derive makes its ghost group or
// lets go. Slots are not touched: the old ones are the sources of the data move and are
// let go in the finish. Marks stay until then.
LBM_HD LBM_INLINE void structure(const TreeView& t, uint64_t i, uint64_t new_group) {
    const uint8_t m = t.mark[i];
    if (m == MARK_REFINE && t.state[i] == ST_REAL) {
        const bool fresh = t.child[i] < 0;
        if (fresh) t.child[i] = (int64_t)(new_group * CHILDREN);
        const uint64_t g0 = (uint64_t)t.child[i];
        t.parent[g0 / CHILDREN] = (int64_t)i;
        for (int o = 0; o < CHILDREN; ++o) {
            const uint64_t n = g0 + (uint64_t)o;
            t.key[n] = (t.key[i] << 3) | (uint64_t)o;
            t.level[n] = (uint8_t)(t.level[i] + 1);
            t.state[n] = ST_REAL;
            t.role[n] = 0;
            t.mark[n] = 0;
            t.child[n] = -1;
            if (fresh) t.data[n] = -1;
        }
        t.state[i] = ST_INNER;
        t.role[i] = 0;
    } else if (m == MARK_MERGE && t.state[i] == ST_INNER) {
        t.state[i] = ST_REAL;
        t.role[i] = 0;
    }
}

// A leaf with a group but no ghost octants lets the group go: it becomes an orphan.
LBM_HD LBM_INLINE void detach(const TreeView& t, uint64_t i) {
    if (t.state[i] == ST_REAL && t.role[i] == 0 && t.child[i] >= 0) t.child[i] = -1;
}

// Orphan group head g0: its nodes become VOID (slots kept for SLOT_DROP) and their links are
// cut, so groups below them are found in the next round; the group is no longer looked
// for (parent -1) and is freed with GROUP_FREE.
LBM_HD LBM_INLINE void orphan(const TreeView& t, uint64_t g0) {
    t.parent[g0 / CHILDREN] = -1;
    for (int o = 0; o < CHILDREN; ++o) {
        const uint64_t n = g0 + (uint64_t)o;
        t.state[n] = ST_VOID;
        t.role[n] = 0;
        t.mark[n] = 0;
        t.child[n] = -1;
    }
}

// The slot that kernel tables show for node n: only a node that needs data has one there
// (a node may keep an old slot until the finish).
// The coordinate in bits 0, 3, 6, ... of a Morton code (lbm-pool tree.rs compact3).
LBM_HD LBM_INLINE uint32_t morton_compact3(uint64_t m) {
    uint64_t x = m & 0x1249249249249249ull;
    x = (x | (x >> 2)) & 0x10c30c30c30c30c3ull;
    x = (x | (x >> 4)) & 0x100f00f00f00f00full;
    x = (x | (x >> 8)) & 0x001f0000ff0000ffull;
    x = (x | (x >> 16)) & 0x001f00000000ffffull;
    x = (x | (x >> 32)) & 0x00000000001fffffull;
    return (uint32_t)x;
}

LBM_HD LBM_INLINE int64_t table_slot(const TreeView& t, int64_t n) {
    return held(t, n) ? t.data[n] : -1;
}

// ---------------------------------------------------------- decision (section 6.1), maps

LBM_HD LBM_INLINE bool can_refine(const TreeArgs& a, int l) {
    return l < a.max_level && l + 1 >= a.min_level;
}

LBM_HD LBM_INLINE bool can_coarsen(const TreeArgs& a, int l) {
    return l >= 1 && l >= a.min_level;
}

// Requests to seeds (adapt.rs adapt_locked and the start of decide): only a REAL node keeps
// bits; a band patch keeps none. Seeds start the buffer at distance 0.
LBM_HD LBM_INLINE void decide_seed(const TreeView& t, const TreeArgs& a, uint64_t i) {
    uint8_t out = 0;
    uint8_t d = DIST_NONE;
    if (t.state[i] == ST_REAL) {
        const uint8_t in = t.dec[i];
        const int l = t.level[i];
        if ((in & DEC_SEED) && can_refine(a, l)) out |= DEC_SEED;
        // A refine request that cannot be honoured (finest level) still forbids merging.
        if ((in & DEC_COK) && can_coarsen(a, l) && !(in & DEC_SEED)) out |= DEC_COK;
        if (t.lock[i] == LOCK_BAND) out = 0;
        if (out & DEC_SEED) {
            out |= DEC_REQ;
            d = 0;
        }
    }
    t.dec[i] = out;
    t.dist[i] = d;
    t.dist_next[i] = d;
}

// One round of the buffer sweep: a real or covered node not reached yet is reached at one more
// than its nearest reached neighbour of the same kind. After k rounds the distance is the BFS
// distance of the sweep where it is at most k. Returns 1 when it changed.
LBM_HD LBM_INLINE uint64_t decide_relax(const TreeView& t, uint64_t y) {
    const uint8_t d = t.dist[y];
    uint8_t nd = d;
    if (d == DIST_NONE && sweep_node(t, (int64_t)y)) {
        const int64_t* row = t.nbr + y * NBR;
        uint8_t m = DIST_NONE;
        for (int s = 0; s < NBR; ++s) {
            if (s == NBR_SELF) continue;
            const int64_t z = row[s];
            if (sweep_node(t, z) && t.dist[z] < m) m = t.dist[z];
        }
        if (m != DIST_NONE) nd = (uint8_t)(m + 1);
    }
    t.dist_next[y] = nd;
    return nd != d ? 1u : 0u;
}

// What the buffer sweep asks of real node y: refinement where the buffer reaches it, VETO
// when its covered parent is reached, refinement when a node next to one of its ghosts is
// reached at a distance below the buffer (the sweep requests the source of every ghost it
// passes). Then REF = REQ.
LBM_HD LBM_INLINE void decide_buffer(const TreeView& t, const TreeArgs& a, uint64_t y) {
    if (t.state[y] != ST_REAL) return;
    uint8_t s = t.dec[y];
    const int l = t.level[y];
    if (t.dist[y] != DIST_NONE && can_refine(a, l)) s |= DEC_REQ;
    if (l > 0) {
        const int64_t p = t.parent[y / CHILDREN];
        if (is_covered(t, p) && t.dist[p] != DIST_NONE) s |= DEC_VETO;
    }
    if (t.child[y] >= 0 && a.buffer > 0 && can_refine(a, l) && !(s & DEC_REQ)) {
        const uint64_t g0 = (uint64_t)t.child[y];
        for (int o = 0; o < CHILDREN && !(s & DEC_REQ); ++o) {
            if (!((t.role[y] >> o) & 1)) continue;
            const int64_t* row = t.nbr + (g0 + (uint64_t)o) * NBR;
            for (int q = 0; q < NBR; ++q) {
                const int64_t z = row[q];
                if (q != NBR_SELF && sweep_node(t, z) && (int)t.dist[z] < a.buffer) {
                    s |= DEC_REQ;
                    break;
                }
            }
        }
    }
    if (s & DEC_REQ) s |= DEC_REF;
    t.dec[y] = s;
}

// 2:1 closure for leaf p one level below level l (close_refinement): it is refined when a
// real node next to one of its ghosts is.
LBM_HD LBM_INLINE void decide_close(const TreeView& t, uint64_t p) {
    if (t.state[p] != ST_REAL || t.child[p] < 0 || (t.dec[p] & DEC_REF)) return;
    const uint64_t g0 = (uint64_t)t.child[p];
    for (int o = 0; o < CHILDREN; ++o) {
        if (!((t.role[p] >> o) & 1)) continue;
        const int64_t* row = t.nbr + (g0 + (uint64_t)o) * NBR;
        for (int q = 0; q < NBR; ++q) {
            const int64_t z = row[q];
            if (z >= 0 && t.state[z] == ST_REAL && (t.dec[z] & DEC_REF)) {
                t.dec[p] |= DEC_REF;
                return;
            }
        }
    }
}

// A refinement that would create patches below min_level, refine a band patch, or needs a
// denied coarser leaf to follow (levels in increasing order). Returns 1 when denied.
LBM_HD LBM_INLINE uint64_t decide_deny(const TreeView& t, const TreeArgs& a, uint64_t x) {
    if (t.state[x] != ST_REAL || !(t.dec[x] & DEC_REF)) return 0u;
    bool denied = t.level[x] + 1 < a.min_level || t.lock[x] == LOCK_BAND;
    const int64_t* row = t.nbr + x * NBR;
    for (int s = 0; s < NBR && !denied; ++s) {
        const int64_t g = row[s];
        if (g >= 0 && t.state[g] == ST_GHOST && (t.dec[t.parent[g / CHILDREN]] & DEC_DENY)) {
            denied = true;
        }
    }
    if (!denied) return 0u;
    t.dec[x] |= DEC_DENY;
    return 1u;
}

// Merge candidates (merge_level): the 8 children of p are real leaves that may be merged and
// are neither refined nor vetoed.
LBM_HD LBM_INLINE void decide_cand(const TreeView& t, uint64_t p) {
    if (t.state[p] != ST_INNER || t.child[p] < 0) return;
    const uint64_t c0 = (uint64_t)t.child[p];
    for (int o = 0; o < CHILDREN; ++o) {
        const uint64_t c = c0 + (uint64_t)o;
        if (t.state[c] != ST_REAL || (t.dec[c] & (DEC_COK | DEC_REF | DEC_VETO)) != DEC_COK) return;
    }
    for (int o = 0; o < CHILDREN; ++o) t.dec[c0 + (uint64_t)o] |= DEC_CAND;
}

// One map pass element: element `e` of the list is node i. Returns 1 for an error.
LBM_HD LBM_INLINE uint64_t map_element(const TreeView& t, int pass, uint64_t e, uint64_t i,
                                       const TreeArgs& a) {
    switch (pass) {
    case LBM_POOL_MAP_ROWS:
        tree_row(t, i);
        return 0;
    case LBM_POOL_MAP_ROLES:
        return tree_role(t, i, a.has_next != 0);
    case LBM_POOL_MAP_COUNT_GROUP:
        a.out_u64[e] = needs_group(t, i);
        return 0;
    case LBM_POOL_MAP_GHOST_SETUP: {
        const uint64_t g = needs_group(t, i) ? a.round_slots[a.round_offsets[e]] : 0u;
        ghost_setup(t, i, g);
        return 0;
    }
    case LBM_POOL_MAP_GHOST_ROWS:
        ghost_row(t, i);
        return 0;
    case LBM_POOL_MAP_RESOLVE:
        return resolve_row(t, i);
    case LBM_POOL_MAP_COUNT_SLOT:
        a.out_u64[e] = (t.data[i] < 0 && t.need[i] != 0) ? 1u : 0u;
        return 0;
    case LBM_POOL_MAP_SLOT_ASSIGN:
        if (t.data[i] < 0 && t.need[i] != 0) {
            t.data[i] = (int64_t)a.round_slots[a.round_offsets[e]];
        }
        return 0;
    case LBM_POOL_MAP_DATA_DROP:
        a.out_u64[e] = (uint64_t)t.data[i];
        t.data[i] = -1;
        return 0;
    case LBM_POOL_MAP_GROUP_FREE: {
        uint64_t err = 0;
        a.out_u64[e] = group_free(t, i, &err);
        return err;
    }
    case LBM_POOL_MAP_TABLE_NBR: {
        const int64_t slot = t.data[i];
        // A patch this device does not keep has no row (a slot it still holds is released
        // by the finish).
        if (t.need[i] == 0) {
            a.out_u64[e] = (uint64_t)(int64_t)-1;
            return 0;
        }
        a.out_u64[e] = (uint64_t)slot;
        if (slot < 0 || (uint64_t)slot >= a.out_len / NBR) return 1;
        const int64_t* row = t.nbr + i * NBR;
        int64_t* out = a.out_i64 + (uint64_t)slot * NBR;
        for (int s = 0; s < NBR; ++s) out[s] = table_slot(t, row[s]);
        return 0;
    }
    case LBM_POOL_MAP_TABLE_GHOST: {
        const uint64_t k = a.out_base + e;
        if (k >= a.out_len) return 1;
        const int64_t v = table_slot(t, t.parent[i / CHILDREN]);
        a.out_i64[k] = v;
        // an owned ghost needs its source here (GSRC)
        return (v < 0 && (t.need[i] & NEED_OWN)) ? 1u : 0u;
    }
    case LBM_POOL_MAP_TABLE_COVERED: {
        const uint64_t k = a.out_base + e;
        if (k >= a.out_len / CHILDREN) return 1;
        uint64_t err = 0;
        for (int o = 0; o < CHILDREN; ++o) {
            const uint64_t n = (uint64_t)t.child[i] + (uint64_t)o;
            const int64_t v = table_slot(t, (int64_t)n);
            // An absent child has no patch; any other child of a covered patch is kept, and
            // held where the covered patch is owned (CKID).
            if (v < 0 && t.state[n] != ST_ABSENT && (t.need[i] & NEED_OWN)) err = 1;
            a.out_i64[k * CHILDREN + o] = v;
        }
        return err;
    }
    case LBM_POOL_MAP_CHECK_MARKS:
        return check_mark(t, i);
    case LBM_POOL_MAP_COUNT_REFINE:
        a.out_u64[e] = needs_refine_group(t, i);
        return 0;
    case LBM_POOL_MAP_STRUCTURE: {
        const uint64_t g = needs_refine_group(t, i) ? a.round_slots[a.round_offsets[e]] : 0u;
        structure(t, i, g);
        return 0;
    }
    case LBM_POOL_MAP_DETACH:
        detach(t, i);
        return 0;
    case LBM_POOL_MAP_ORPHAN:
        orphan(t, i);
        return 0;
    case LBM_POOL_MAP_CLEAR_MARK:
        t.mark[i] = 0;
        return 0;
    case LBM_POOL_MAP_DECIDE_SEED:
        decide_seed(t, a, i);
        return 0;
    case LBM_POOL_MAP_DECIDE_RELAX:
        return decide_relax(t, i);
    case LBM_POOL_MAP_DECIDE_COMMIT:
        t.dist[i] = t.dist_next[i];
        return 0;
    case LBM_POOL_MAP_DECIDE_BUFFER:
        decide_buffer(t, a, i);
        return 0;
    case LBM_POOL_MAP_DECIDE_CLOSE:
        decide_close(t, i);
        return 0;
    case LBM_POOL_MAP_DECIDE_DENY:
        return decide_deny(t, a, i);
    case LBM_POOL_MAP_DECIDE_REDO:
        if (t.state[i] == ST_REAL) {
            const uint8_t d = t.dec[i];
            const bool ref = (d & DEC_REQ) && !(d & DEC_DENY);
            t.dec[i] = (uint8_t)((d & ~DEC_REF) | (ref ? DEC_REF : 0));
        }
        return 0;
    case LBM_POOL_MAP_DECIDE_CAND:
        decide_cand(t, i);
        return 0;
    case LBM_POOL_MAP_DECIDE_UNCAND:
        for (int o = 0; o < CHILDREN; ++o) {
            const uint64_t c = (uint64_t)t.child[i] + (uint64_t)o;
            t.dec[c] = (uint8_t)(t.dec[c] & ~DEC_CAND);
        }
        return 0;
    case LBM_POOL_MAP_DECIDE_GROUP:
        if (!candidate_group(t, i)) return 0;
        for (int o = 0; o < CHILDREN; ++o) t.dec[(uint64_t)t.child[i] + (uint64_t)o] |= DEC_GRP;
        return 1;
    case LBM_POOL_MAP_DECIDE_MARK: {
        const uint8_t s = t.state[i];
        uint8_t m = 0;
        if (s == ST_REAL && (t.dec[i] & DEC_REF)) {
            m = MARK_REFINE;
        } else if (s == ST_INNER && t.child[i] >= 0 && (t.dec[t.child[i]] & DEC_GRP)) {
            m = MARK_MERGE;
        }
        t.mark[i] = m;
        return m == MARK_REFINE ? 1u : 0u;
    }
    case LBM_POOL_MAP_PLAN_COUNT:
        return patches_held(t, i);
    case LBM_POOL_MAP_NEED:
        t.need[i] = need_of(t, i, (uint32_t)a.target, (uint8_t)a.need_mask);
        return 0;
    case LBM_POOL_MAP_PEER: {
        uint8_t m = 0u;
        if (needs_data(t, i) && owner_old(t, i) == (uint32_t)a.from) {
            m = need_of(t, i, (uint32_t)a.target, (uint8_t)a.need_mask);
        }
        t.peer[i] = m;
        return m != 0u ? 1u : 0u;
    }
    case LBM_POOL_MAP_OWNER_BELOW:
        return (needs_data(t, i) && owner(t, i) < (uint32_t)a.target) ? 1u : 0u;
    case LBM_POOL_MAP_SLOT_OF:
        a.out_u64[e] = (uint64_t)t.data[i];
        return t.data[i] < 0 ? 1u : 0u;
    case LBM_POOL_MAP_TABLE_ORIGIN: {
        // the patches this device keeps, as TABLE_NBR; int32 x 3 per slot, two to an entry
        if (t.need[i] == 0) return 0;
        const int64_t slot = t.data[i];
        if (slot < 0 || 3 * (uint64_t)slot + 3 > 2 * a.out_len) return 1;
        int32_t* o = reinterpret_cast<int32_t*>(a.out_i64) + 3 * (uint64_t)slot;
        const uint64_t k = t.key[i];
        o[0] = (int32_t)morton_compact3(k);
        o[1] = (int32_t)morton_compact3(k >> 1);
        o[2] = (int32_t)morton_compact3(k >> 2);
        return 0;
    }
    default:
        return 1;
    }
}

// Whether a pass id names a map pass that the entry points accept.
LBM_HD LBM_INLINE bool valid_map(int pass) {
    return pass >= LBM_POOL_MAP_ROWS && pass <= LBM_POOL_MAP_TABLE_ORIGIN;
}

// What a map pass needs besides the view: the round of an allocation over its list, a u64
// output per element, an i64 table.
LBM_HD LBM_INLINE bool map_needs_round(int pass) {
    return pass == LBM_POOL_MAP_GHOST_SETUP || pass == LBM_POOL_MAP_SLOT_ASSIGN ||
           pass == LBM_POOL_MAP_STRUCTURE;
}

LBM_HD LBM_INLINE bool map_needs_u64(int pass) {
    return pass == LBM_POOL_MAP_COUNT_GROUP || pass == LBM_POOL_MAP_COUNT_SLOT ||
           pass == LBM_POOL_MAP_COUNT_REFINE || pass == LBM_POOL_MAP_DATA_DROP ||
           pass == LBM_POOL_MAP_GROUP_FREE || pass == LBM_POOL_MAP_TABLE_NBR ||
           pass == LBM_POOL_MAP_SLOT_OF;
}

LBM_HD LBM_INLINE bool map_needs_i64(int pass) {
    return (pass >= LBM_POOL_MAP_TABLE_NBR && pass <= LBM_POOL_MAP_TABLE_COVERED) ||
           pass == LBM_POOL_MAP_TABLE_ORIGIN;
}

// The passes that count the requests of an allocation round.
LBM_HD LBM_INLINE bool is_count_pass(int pass) {
    return pass == LBM_POOL_MAP_COUNT_GROUP || pass == LBM_POOL_MAP_COUNT_SLOT ||
           pass == LBM_POOL_MAP_COUNT_REFINE;
}

LBM_HD LBM_INLINE bool valid_select(int pass) {
    return pass >= LBM_POOL_SEL_EXPAND && pass <= LBM_POOL_SEL_COVERED_REST;
}

} // namespace lbm::pool
