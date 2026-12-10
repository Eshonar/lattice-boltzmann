// Host side of a wall-node level (lbm_wall.h, W1), shared by the CPU and the GPU entry
// points: the list of table arrays with their lengths, the check of a table, and the
// scatter and gather between table-node order and the storage of F and M.
#pragma once

#include <cstring>

#include "error.h"
#include "params.h"
#include "wall_step_int.h"
#include "lbm_wall.h"

// X(type, name, length) for every array of lbm_wall_table. The lengths use the locals n,
// links, col, edges, rows, surf (surfels), se (surfel entries) and ne (node entries).
#define LBM_WALL_TABLE_ARRAYS(X)                                                             \
    X(int64_t, node_slot, n)                                                                 \
    X(uint8_t, kind, n)                                                                      \
    X(uint8_t, in_case, n * 27)                                                              \
    X(int64_t, in_start, n * 27 + 1)                                                         \
    X(int64_t, in_node, links)                                                               \
    X(double, in_w, links)                                                                   \
    X(double, refl_w, n * 27)                                                                \
    X(int64_t, col_start, n + 1)                                                             \
    X(uint8_t, col_dir, col)                                                                 \
    X(double, col_vol, col)                                                                  \
    X(uint32_t, col_uw, col)                                                                 \
    X(uint32_t, uw_node, n)                                                                  \
    X(double, uw, rows * 3)                                                                  \
    X(double, geom, n * lbm::wall::GEOM)                                                     \
    X(double, frame, n * lbm::wall::FRAME)                                                   \
    X(double, cap_inv, n * 3)                                                                \
    X(double, wall_y, n)                                                                     \
    X(double, area, n)                                                                       \
    X(int64_t, sample_ref, n)                                                                \
    X(double, sample_y, n)                                                                   \
    X(int64_t, grad_ref, n * 6)                                                              \
    X(uint32_t, grad_wall, n * 6)                                                            \
    X(double, mass_g, n * 3)                                                                 \
    X(double, mass_vbar, n)                                                                  \
    X(int64_t, adj_start, n + 1)                                                             \
    X(int64_t, adj_node, edges)                                                              \
    X(double, adj_h, edges * 3)                                                              \
    X(int64_t, out_slot, n * 27)                                                             \
    X(int64_t, sf_owner, surf)                                                               \
    X(double, sf_normal, surf * 3)                                                           \
    X(double, sf_area, surf)                                                                 \
    X(int64_t, sf_start, surf + 1)                                                           \
    X(int64_t, sf_node, se)                                                                  \
    X(uint8_t, sf_dir, se)                                                                   \
    X(double, sf_vol, se)                                                                    \
    X(int64_t, nd_start, n + 1)                                                              \
    X(int64_t, nd_surfel, ne)                                                                \
    X(uint8_t, nd_dir, ne)                                                                   \
    X(double, nd_vol, ne)                                                                    \
    X(int64_t, node_surfel, n)                                                                   X(int32_t, node_cell, n * 3)

namespace lbm {
namespace wall {

// Values per node of a buffer of lbm_wall_*_set / get, 0 for an unknown buffer.
inline int buf_width(int32_t buf) {
    switch (buf) {
    case LBM_WALL_BUF_F:
    case LBM_WALL_BUF_F_DST:
    case LBM_WALL_BUF_POST:
    case LBM_WALL_BUF_REFL: return Q;
    case LBM_WALL_BUF_M: return MACRO;
    case LBM_WALL_BUF_T_DIR:
    case LBM_WALL_BUF_X:
    case LBM_WALL_BUF_EXCHANGE:
    case LBM_WALL_BUF_FRICTION: return 3;
    case LBM_WALL_BUF_U_TAU:
    case LBM_WALL_BUF_DM:
    case LBM_WALL_BUF_DRHO:
    case LBM_WALL_BUF_NU_T:
    case LBM_WALL_BUF_CARRY: return 1;
    default: return 0;
    }
}

// Elements of the level's patch F buffer, patch M buffer, secondary F and secondary M.
inline size_t patch_f_len(const lbm_wall_table& t) { return (size_t)t.n_patches * F_PER_PATCH; }
inline size_t patch_m_len(const lbm_wall_table& t) { return (size_t)t.n_patches * M_PER_PATCH; }
inline size_t sec_f_len(const lbm_wall_table& t) { return (size_t)t.n_secondary * Q; }
inline size_t sec_m_len(const lbm_wall_table& t) { return (size_t)t.n_secondary * MACRO; }

// True when `ref` names a stored node: a patch slot below n_patches * 64 or a secondary node.
inline bool valid_ref(const lbm_wall_table& t, int64_t ref) {
    return ref >= 0 ? ref < t.n_patches * PATCH_CELLS : -1 - ref < t.n_secondary;
}

inline bool csr_ok(const int64_t* start, int64_t n, int64_t total) {
    if (start[0] != 0 || start[n] != total) return false;
    for (int64_t i = 0; i < n; ++i) {
        if (start[i + 1] < start[i]) return false;
    }
    return true;
}

// Checks every count, array, offset and reference of a table.
inline int check_table(const lbm_wall_table* tp, const char* who) {
    if (!tp) return set_error(LBM_ERR_INVALID_ARG, "%s: table is null", who);
    const lbm_wall_table& t = *tp;
    const int64_t n = t.n_nodes, links = t.n_links, col = t.n_collected, edges = t.n_edges,
                  rows = t.n_rows, surf = t.n_surfels, se = t.n_surfel_entries,
                  ne = t.n_node_entries;
    if (n < 0 || t.n_patches < 0 || t.n_secondary < 0 || links < 0 || col < 0 || edges < 0 ||
        rows < 0 || surf < 0 || se < 0 || ne < 0) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: negative count", who);
    }
#define LBM_WALL_CHECK_NULL(type, name, len)                                                 \
    if ((len) > 0 && !t.name) return set_error(LBM_ERR_INVALID_ARG, "%s: " #name " is null", who);
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_CHECK_NULL)
#undef LBM_WALL_CHECK_NULL
    if (!csr_ok(t.in_start, n * Q, links) || !csr_ok(t.col_start, n, col) ||
        !csr_ok(t.adj_start, n, edges) || !csr_ok(t.sf_start, surf, se) ||
        !csr_ok(t.nd_start, n, ne)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: inconsistent offsets", who);
    }
    for (int64_t i = 0; i < n; ++i) {
        if (!valid_ref(t, t.node_slot[i]) || !valid_ref(t, t.sample_ref[i]) ||
            t.uw_node[i] >= (uint64_t)rows) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: node %lld: bad reference", who,
                             (long long)i);
        }
        if (t.node_surfel[i] < NO_SURFEL || t.node_surfel[i] >= surf) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: node %lld: bad surfel", who, (long long)i);
        }
        if ((t.kind[i] & KIND_MASS) && !(t.mass_vbar[i] > 0.0)) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: node %lld: V-bar not positive", who,
                             (long long)i);
        }
        for (int k = 0; k < 6; ++k) {
            const uint32_t w = t.grad_wall[6 * i + k];
            if (w == NO_WALL ? !valid_ref(t, t.grad_ref[6 * i + k]) : w >= (uint64_t)rows) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: node %lld: bad gradient neighbour",
                                 who, (long long)i);
            }
        }
        for (int q = 0; q < Q; ++q) {
            const int64_t iq = Q * i + q;
            const uint8_t c = t.in_case[iq];
            const int64_t nl = t.in_start[iq + 1] - t.in_start[iq];
            if (c > IN_SUM || (c == IN_COPY && nl != 1) ||
                ((c == IN_REGULAR || c == IN_REFLECT) && nl != 0)) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: node %lld, direction %d: bad case",
                                 who, (long long)i, q);
            }
            if (c == IN_REGULAR && t.node_slot[i] < 0) {
                return set_error(LBM_ERR_INVALID_ARG,
                                 "%s: node %lld: a secondary node cannot receive from a regular cell",
                                 who, (long long)i);
            }
            const int64_t os = t.out_slot[iq];
            if (os < -1 || os >= t.n_patches * PATCH_CELLS) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: node %lld: bad out slot", who,
                                 (long long)i);
            }
        }
    }
    for (int64_t l = 0; l < links; ++l) {
        if (t.in_node[l] < 0 || t.in_node[l] >= n) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: link %lld: bad sender", who, (long long)l);
        }
    }
    for (int64_t k = 0; k < col; ++k) {
        if (t.col_dir[k] >= Q || t.col_uw[k] >= (uint64_t)rows) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: collected entry %lld: bad direction or row",
                             who, (long long)k);
        }
    }
    for (int64_t e = 0; e < edges; ++e) {
        if (t.adj_node[e] < ADJ_OPEN || t.adj_node[e] >= n) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: edge %lld: bad neighbour", who,
                             (long long)e);
        }
    }
    for (int64_t s = 0; s < surf; ++s) {
        if (t.sf_owner[s] < 0 || t.sf_owner[s] >= n) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: surfel %lld: bad owner", who, (long long)s);
        }
    }
    for (int64_t e = 0; e < se; ++e) {
        if (t.sf_node[e] < 0 || t.sf_node[e] >= n || t.sf_dir[e] >= Q) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: surfel entry %lld: bad node or direction",
                             who, (long long)e);
        }
    }
    for (int64_t e = 0; e < ne; ++e) {
        if (t.nd_surfel[e] < 0 || t.nd_surfel[e] >= surf || t.nd_dir[e] >= Q) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: node entry %lld: bad surfel or direction",
                             who, (long long)e);
        }
    }
    return LBM_OK;
}

// Table-node order <-> storage of F (27 per node, slots of codec S) or M (4 per node,
// StorageFp64), on the host.
template <class S>
inline void scatter(const lbm_wall_table& t, int width, const S& st, const double* src,
                    void* patch, void* sec) {
    for (int64_t i = 0; i < t.n_nodes; ++i) scatter_node(t.node_slot, i, width, st, src, patch, sec);
}

template <class S>
inline void gather(const lbm_wall_table& t, int width, const S& st, const void* patch,
                   const void* sec, double* dst) {
    for (int64_t i = 0; i < t.n_nodes; ++i) gather_node(t.node_slot, i, width, st, patch, sec, dst);
}

// Node order <-> a buffer in node order (the node F buffers of AA mode), through codec S.
template <class S>
inline void scatter_nodes(uint64_t values, const S& st, const double* src, void* dst) {
    for (uint64_t k = 0; k < values; ++k) st.store(dst, (size_t)k, src[k]);
}

template <class S>
inline void gather_nodes(uint64_t values, const S& st, const void* src, double* dst) {
    for (uint64_t k = 0; k < values; ++k) dst[k] = st.load(src, (size_t)k);
}

// The storage of the wall stages (lbm_wall_params::storage, frac), checked: fp64, fx64
// "store only" or the integer path (W3a).
inline int check_wall_storage(int32_t storage, int32_t frac, const char* who) {
    return check_storage(storage, frac, who);
}

// check_wall_storage() of a stage's parameters, and the integer constants with INT64.
inline int check_wall_params(const lbm_wall_params& p, const char* who) {
    if (p.aa_step < LBM_WALL_AA_NONE || p.aa_step > LBM_WALL_AA_ODD) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: aa_step %d", who, p.aa_step);
    }
    if (int rc = check_wall_storage(p.storage, p.frac, who)) return rc;
    if (p.storage == LBM_STORAGE_INT64) return check_int_consts(p.int_consts, p.frac, who);
    return LBM_OK;
}

// Calls fn(codec) with the codec of the F slots of `storage` (checked before): fp64, or the
// int64 of 2^-frac of fx64 and of the integer path.
template <class Fn> void with_f_codec(int32_t storage, int32_t frac, Fn&& fn) {
    if (storage == LBM_STORAGE_FP64) {
        fn(StorageFp64{});
    } else {
        fn(StorageFx64(frac));
    }
}

// The same for M: int64 of the small format on the integer path, fp64 otherwise.
template <class Fn> void with_m_codec(int32_t storage, int32_t frac, Fn&& fn) {
    if (storage == LBM_STORAGE_INT64) {
        fn(StorageFx64(frac));
    } else {
        fn(StorageFp64{});
    }
}

} // namespace wall
} // namespace lbm
