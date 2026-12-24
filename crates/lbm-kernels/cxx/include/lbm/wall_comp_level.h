// Host side of the wall stages of the compressible kernels (lbm_wall.h, W4b), shared by the
// CPU and the GPU entry points: the list of the compressible table arrays with their lengths,
// the check of that table, the buffer widths, the checks of a part's tiers and rows and of a
// stage's parameters.
#pragma once

#include "comp_check.h"
#include "wall_comp_step.h"
#include "wall_level.h"

// X(type, name, length) for every array of lbm_wall_comp_table. The lengths use the locals
// n (table nodes), ring, mixed, lk (links), behind, ahead, surf (surfels), slots, se (surfel
// entries), items and sa (1 with the arrays of the Spalart-Allmaras model, else 0).
#define LBM_WALL_COMP_TABLE_ARRAYS(X)                                                        \
    X(double, volume, n)                                                                     \
    X(int64_t, ring_slot, ring)                                                              \
    X(int64_t, ring_face, ring * 3)                                                          \
    X(double, mf_keep, mixed)                                                                \
    X(uint8_t, mf_excl, mixed * 27)                                                          \
    X(int64_t, lk_a, lk)                                                                     \
    X(int64_t, lk_b, lk)                                                                     \
    X(uint8_t, lk_q, lk)                                                                     \
    X(double, lk_o, lk)                                                                      \
    X(int64_t, lk_bh_start, lk + 1)                                                          \
    X(int64_t, lk_bh_ref, behind)                                                            \
    X(double, lk_bh_w, behind)                                                               \
    X(int64_t, lk_ah_start, lk + 1)                                                          \
    X(int64_t, lk_ah_ref, ahead)                                                             \
    X(double, lk_ah_w, ahead)                                                                \
    X(int64_t, mx_start, surf + 1)                                                           \
    X(int64_t, mx_node, slots)                                                               \
    X(int64_t, sf_slot, se)                                                                  \
    X(int64_t, eg_start, n + ring + 1)                                                       \
    X(int64_t, eg_item, items)                                                               \
    X(uint8_t, sa_class, sa * n)                                                             \
    X(uint8_t, sa_ring, sa * ring)                                                           \
    X(double, sa_dist, sa * n)                                                               \
    X(uint32_t, sa_full, sa * n)

// The locals of LBM_WALL_COMP_TABLE_ARRAYS from the two tables.
#define LBM_WALL_COMP_COUNTS(t, ct)                                                          \
    const int64_t n = (t).n_nodes, ring = (ct).n_ring, mixed = (ct).n_mixed,                \
                  lk = (ct).n_links, behind = (ct).n_behind, ahead = (ct).n_ahead,           \
                  surf = (t).n_surfels, slots = (ct).n_slots, se = (t).n_surfel_entries,     \
                  items = (ct).n_items, sa = (ct).sa != 0 ? 1 : 0;                           \
    (void)sa;                                                                                \
    (void)n;                                                                                 \
    (void)ring;                                                                              \
    (void)mixed;                                                                             \
    (void)lk;                                                                                \
    (void)behind;                                                                            \
    (void)ahead;                                                                             \
    (void)surf;                                                                              \
    (void)slots;                                                                             \
    (void)se;                                                                                \
    (void)items

namespace lbm {
namespace wall_comp {

// ==================== wall level bytes: begin (amr_pool.md 14.49, C-D79)
// Bytes of the arrays of a wall level made from the two tables; the counts alone are read. The
// copies of the tables' arrays, and the level's own buffers, all of 8-byte values: F twice, M,
// A, E, nu~ and the four values of the k-omega SST model of the secondary nodes; with one F
// buffer F of every node twice; post and refl; four
// vectors and ten scalars per node, and the given stress (4); nu_t of the ring; refl, phi, pu
// and t of the surfels; the mixing slots and their flux; the flux of the links. The GPU level
// checks what it allocated
// against this count (wall_comp_gpu.cu, create_level), so the two cannot drift apart.
inline uint64_t level_bytes(const lbm_wall_table& t, const lbm_wall_comp_table& ct, bool aa) {
    uint64_t b = 0;
#define LBM_WALL_COMP_BYTES(type, name, len) b += (uint64_t)(len) * sizeof(type);
    {
        const int64_t n = t.n_nodes, links = t.n_links, col = t.n_collected, edges = t.n_edges,
                      rows = t.n_rows, surf = t.n_surfels, se = t.n_surfel_entries,
                      ne = t.n_node_entries;
        LBM_WALL_TABLE_ARRAYS(LBM_WALL_COMP_BYTES)
    }
    {
        LBM_WALL_COMP_COUNTS(t, ct);
        LBM_WALL_COMP_TABLE_ARRAYS(LBM_WALL_COMP_BYTES)
    }
#undef LBM_WALL_COMP_BYTES
    const uint64_t n = (uint64_t)t.n_nodes, sec = (uint64_t)t.n_secondary,
                   surf = (uint64_t)t.n_surfels, slots = (uint64_t)ct.n_slots;
    const uint64_t values = sec * (2 * Q + MC + 7) + (aa ? 2 * n * Q : 0) +
                            n * (2 * Q + 4 * 3 + 10 + 4) + (uint64_t)ct.n_ring +
                            surf * (Q + 3 + 3 + 1) + slots * (MIX + 2) + (uint64_t)ct.n_links;
    return b + values * 8;
}
// ==================== wall level bytes: end

// Values per entry of a buffer of lbm_wall_comp_*_set / get (0 for an unknown buffer), and
// whether its values are int64.
inline int buf_width(int32_t buf) {
    switch (buf) {
    case LBM_WALL_COMP_BUF_F:
    case LBM_WALL_COMP_BUF_F_DST:
    case LBM_WALL_COMP_BUF_POST:
    case LBM_WALL_COMP_BUF_REFL: return Q;
    case LBM_WALL_COMP_BUF_M: return MC;
    case LBM_WALL_COMP_BUF_T_DIR:
    case LBM_WALL_COMP_BUF_EXCHANGE:
    case LBM_WALL_COMP_BUF_FRICTION: return 3;
    case LBM_WALL_COMP_BUF_A:
    case LBM_WALL_COMP_BUF_E:
    case LBM_WALL_COMP_BUF_U_TAU:
    case LBM_WALL_COMP_BUF_NU_T:
    case LBM_WALL_COMP_BUF_TAU_W:
    case LBM_WALL_COMP_BUF_RHO_W:
    case LBM_WALL_COMP_BUF_NU_W:
    case LBM_WALL_COMP_BUF_THETA_W:
    case LBM_WALL_COMP_BUF_U_S:
    case LBM_WALL_COMP_BUF_RING_NU_T:
    case LBM_WALL_COMP_BUF_LINK_FLUX:
    case LBM_WALL_COMP_BUF_NT:
    case LBM_WALL_COMP_BUF_OMEGA:
    case LBM_WALL_COMP_BUF_SF: return 1;
    case LBM_WALL_COMP_BUF_MIX_FLUX: return 2;
    case LBM_WALL_COMP_BUF_STRESS: return 4;
    default: return 0;
    }
}

inline bool buf_int(int32_t buf) {
    return buf == LBM_WALL_COMP_BUF_E || buf == LBM_WALL_COMP_BUF_LINK_FLUX ||
           buf == LBM_WALL_COMP_BUF_MIX_FLUX;
}

// Whether a buffer lives in the slots of the nodes (F, F_DST, M, A, E, NT, OMEGA, SF: the
// level's for first nodes, the wall level's for secondary ones) rather than in a plain array of
// the wall level.
inline bool stored_by_slot(int32_t buf) {
    return buf == LBM_WALL_COMP_BUF_F || buf == LBM_WALL_COMP_BUF_F_DST ||
           buf == LBM_WALL_COMP_BUF_M || buf == LBM_WALL_COMP_BUF_A ||
           buf == LBM_WALL_COMP_BUF_E || buf == LBM_WALL_COMP_BUF_NT ||
           buf == LBM_WALL_COMP_BUF_OMEGA || buf == LBM_WALL_COMP_BUF_SF;
}

// Entries of a buffer: table nodes, ring cells, links or mixing slots.
inline int64_t buf_entries(const lbm_wall_table& t, const lbm_wall_comp_table& ct, int32_t buf) {
    switch (buf) {
    case LBM_WALL_COMP_BUF_RING_NU_T: return ct.n_ring;
    case LBM_WALL_COMP_BUF_LINK_FLUX: return ct.n_links;
    case LBM_WALL_COMP_BUF_MIX_FLUX: return ct.n_slots;
    default: return t.n_nodes;
    }
}

// Checks the compressible part of a table against its wall-node table (checked before).
inline int check_comp_table(const lbm_wall_table& t, const lbm_wall_comp_table* ctp,
                            const char* who) {
    if (!ctp) return set_error(LBM_ERR_INVALID_ARG, "%s: compressible table is null", who);
    const lbm_wall_comp_table& ct = *ctp;
    LBM_WALL_COMP_COUNTS(t, ct);
    if (ring < 0 || mixed < 0 || lk < 0 || behind < 0 || ahead < 0 || slots < 0 || items < 0) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: negative count", who);
    }
#define LBM_WALL_COMP_CHECK_NULL(type, name, len)                                            \
    if ((len) > 0 && !ct.name) return set_error(LBM_ERR_INVALID_ARG, "%s: " #name " is null", who);
    LBM_WALL_COMP_TABLE_ARRAYS(LBM_WALL_COMP_CHECK_NULL)
#undef LBM_WALL_COMP_CHECK_NULL
    if (!wall::csr_ok(ct.lk_bh_start, lk, behind) || !wall::csr_ok(ct.lk_ah_start, lk, ahead) ||
        !wall::csr_ok(ct.mx_start, surf, slots) || !wall::csr_ok(ct.eg_start, n + ring, items)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: inconsistent offsets", who);
    }
    const int64_t cells = t.n_patches * PATCH_CELLS;
    for (int64_t i = 0; i < n; ++i) {
        if (!(ct.volume[i] > 0.0)) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: node %lld: volume not positive", who,
                             (long long)i);
        }
    }
    for (int64_t r = 0; r < ring; ++r) {
        if (ct.ring_slot[r] < 0 || ct.ring_slot[r] >= cells) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: ring cell %lld: bad slot", who, (long long)r);
        }
        for (int a = 0; a < 3; ++a) {
            const int64_t f = ct.ring_face[3 * r + a];
            if (f < FACE_PLAIN || f >= mixed) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: ring cell %lld: bad face", who,
                                 (long long)r);
            }
        }
    }
    for (int64_t l = 0; l < lk; ++l) {
        if (ct.lk_a[l] < 0 || ct.lk_a[l] >= n + ring || ct.lk_b[l] < 0 || ct.lk_b[l] >= n + ring ||
            ct.lk_q[l] >= Q) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: link %lld: bad end or direction", who,
                             (long long)l);
        }
    }
    for (int64_t k = 0; k < behind; ++k) {
        if (!wall::valid_ref(t, ct.lk_bh_ref[k])) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: link node %lld: bad reference", who,
                             (long long)k);
        }
    }
    for (int64_t k = 0; k < ahead; ++k) {
        if (!wall::valid_ref(t, ct.lk_ah_ref[k])) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: link node %lld: bad reference", who,
                             (long long)k);
        }
    }
    for (int64_t k = 0; k < slots; ++k) {
        if (ct.mx_node[k] < 0 || ct.mx_node[k] >= n) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: mixing slot %lld: bad node", who,
                             (long long)k);
        }
    }
    for (int64_t s = 0; s < surf; ++s) {
        for (int64_t e = t.sf_start[s]; e < t.sf_start[s + 1]; ++e) {
            const int64_t k = ct.sf_slot[e];
            if (k < ct.mx_start[s] || k >= ct.mx_start[s + 1] || ct.mx_node[k] != t.sf_node[e]) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: surfel entry %lld: bad slot", who,
                                 (long long)e);
            }
        }
    }
    // the Spalart-Allmaras model (turbulence.md 9.4): a given value needs the wall function,
    // a full-cell stencil a patch slot. The k-omega SST model (14.5, sa = 2): no curves, and a
    // given node may be one without a wall function
    if (ct.sa < 0 || ct.sa > 2) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: sa %lld", who, (long long)ct.sa);
    }
    const bool two = ct.sa == 2;
    for (int64_t i = 0; i < sa * n; ++i) {
        const uint8_t c = ct.sa_class[i];
        const bool law = (t.kind[i] & wall::KIND_WALL_LAW) != 0;
        const bool cell = c == SA_CUBIC || c == SA_QUADRATIC || c == SA_NEAR;
        const bool given = two ? c != SA_CURVE && c != SA_NEAR : c > SA_CURVE || law;
        if (c > SA_NEAR || !given || (cell && t.node_slot[i] < 0) || !(ct.sa_dist[i] >= 0.0)) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: node %lld: bad class %d or distance of "
                             "the turbulence model", who, (long long)i, (int)c);
        }
    }
    for (int64_t r = 0; r < sa * ring; ++r) {
        const uint8_t c = ct.sa_ring[r];
        if (c != SA_CUBIC && c != SA_QUADRATIC && c != SA_UPWIND) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: ring cell %lld: bad class %d of the "
                             "turbulence model", who, (long long)r, (int)c);
        }
    }
    for (int64_t k = 0; k < items; ++k) {
        const int64_t item = ct.eg_item[k];
        const int64_t kind = item & 3;
        const int64_t j = item >> 2;
        const bool link = kind == EG_INTO || kind == EG_FROM;
        if (item < 0 || j >= (link ? lk : slots)) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: energy item %lld: bad entry", who,
                             (long long)k);
        }
    }
    return LBM_OK;
}

// The tiers of a device's part of the table (wall_kernel.md 8.11): 0 <= n_own <= n_col <= table
// nodes, 0 <= ring_own <= ring_col <= ring cells.
inline int check_tiers(const lbm_wall_table& t, const lbm_wall_comp_table& ct, int64_t n_own,
                       int64_t n_col, int64_t ring_own, int64_t ring_col, const char* who) {
    if (n_own < 0 || n_own > n_col || n_col > t.n_nodes || ring_own < 0 || ring_own > ring_col ||
        ring_col > ct.n_ring) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: tiers %lld <= %lld of %lld table nodes, %lld <= %lld of %lld ring "
                         "cells",
                         who, (long long)n_own, (long long)n_col, (long long)t.n_nodes,
                         (long long)ring_own, (long long)ring_col, (long long)ct.n_ring);
    }
    return LBM_OK;
}

// The rows of a row transfer (8.11): buffer F (27 raw slots per table node), A, E, nu~, or omega
// or S F2 of the k-omega SST model (one value per masked cell: table node i below n_nodes, ring
// cell i - n_nodes), values = rows * width.
inline int check_rows(const lbm_wall_table& t, const lbm_wall_comp_table& ct, int32_t buf,
                      const int64_t* rows, uint64_t n_rows, const void* data, uint64_t values,
                      const char* who) {
    if (buf != LBM_WALL_COMP_BUF_F && buf != LBM_WALL_COMP_BUF_A && buf != LBM_WALL_COMP_BUF_E &&
        buf != LBM_WALL_COMP_BUF_NT && buf != LBM_WALL_COMP_BUF_OMEGA &&
        buf != LBM_WALL_COMP_BUF_SF) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: buffer %d (rows of F, A, E, nt, omega or sf)",
                         who, buf);
    }
    const uint64_t width = buf == LBM_WALL_COMP_BUF_F ? (uint64_t)Q : 1;
    if ((n_rows > 0 && (!rows || !data)) || values != n_rows * width) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: invalid rows, data or count", who);
    }
    const int64_t hi = buf == LBM_WALL_COMP_BUF_F ? t.n_nodes : t.n_nodes + ct.n_ring;
    for (uint64_t k = 0; k < n_rows; ++k) {
        if (rows[k] < 0 || rows[k] >= hi) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: row %lld of %lld masked cells%s", who,
                             (long long)rows[k], (long long)hi,
                             buf == LBM_WALL_COMP_BUF_F ? " (F: table nodes only)" : "");
        }
    }
    return LBM_OK;
}

// The parameters the wall stages take: the compressible model's (checked), the total energy
// with gamma != 1, gradients on, fp64 slots.
inline int check_comp_params(const lbm_wall_comp_params* p, const char* who) {
    if (!p) return set_error(LBM_ERR_INVALID_ARG, "%s: params is null", who);
    if (int rc = comp::check_params(&p->comp, who)) return rc;
    const lbm_comp_params& c = p->comp;
    if (c.energy != LBM_COMP_ENERGY_TOTAL || c.gamma == 1.0 || !comp::has(c, LBM_COMP_USE_GRAD)) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: the wall stages need the total energy, gamma != 1 and gradients "
                         "(wall_kernel.md 8.9)",
                         who);
    }
    return LBM_OK;
}

// What a stage with the Spalart-Allmaras model needs besides its parameters: the model's
// arrays in the table and the level's nu~ and wall distance.
inline int check_sa(const lbm_comp_params& c, const lbm_wall_comp_table& ct,
                    const lbm_comp_view& on, const char* who) {
    if (c.sa == LBM_COMP_SA_OFF) return LBM_OK;
    // the classes of the model in the wall table (sa = 1: Spalart-Allmaras, 2: k-omega SST) and
    // the level's arrays
    const bool two = comp::sst_model(c.sa);
    if (ct.sa != (two ? 2 : 1) || !on.nt || !on.dist || (two && (!on.sst || !on.mt))) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: the turbulence model needs its arrays in the wall table (sa %lld) "
                         "and nt and dist of the level, with the k-omega SST model sst and mt "
                         "too (turbulence.md 9, 14.8)",
                         who, (long long)ct.sa);
    }
    return LBM_OK;
}

// ==================== wall columns: begin (docs/spec/wall_column.md)
// The references of a list of cells: patch slots of the level, table nodes -1 - ref, CELL_AWAY.
inline int check_cells(const lbm_wall_table& t, const int64_t* refs, uint64_t n, const char* who) {
    if (n > 0 && !refs) return set_error(LBM_ERR_INVALID_ARG, "%s: refs is null", who);
    const int64_t cells = t.n_patches * PATCH_CELLS;
    for (uint64_t k = 0; k < n; ++k) {
        if (refs[k] >= cells || (refs[k] < -t.n_nodes && refs[k] != CELL_AWAY)) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: cell %llu: reference %lld", who,
                             (unsigned long long)k, (long long)refs[k]);
        }
    }
    return LBM_OK;
}

// A range of the list and its values.
inline int check_cell_range(uint64_t n, uint64_t begin, uint64_t end, const void* data,
                            const char* who) {
    if (begin > end || end > n || (end > begin && !data)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: cells %llu..%llu of %llu", who,
                         (unsigned long long)begin, (unsigned long long)end, (unsigned long long)n);
    }
    return LBM_OK;
}

// The nodes that get a wall stress.
inline int check_stress(const lbm_wall_table& t, const void* nodes, const void* stress, uint64_t n,
                        const char* who) {
    if (n > (uint64_t)t.n_nodes || (n > 0 && (!nodes || !stress))) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: the stress of %llu nodes", who,
                         (unsigned long long)n);
    }
    return LBM_OK;
}
// ==================== wall columns: end

// The codec of the F slots the wall stages read and write: fp64, or Fx64 (frac 60 on the
// integer path, wall_kernel.md 8.10).
LBM_HD LBM_INLINE bool fx_slots(const lbm_comp_params& c) {
    return c.storage != LBM_STORAGE_FP64;
}

LBM_HD LBM_INLINE int slot_frac(const lbm_comp_params& c) {
    return c.storage == LBM_STORAGE_INT64 ? comp::ci::BITS : c.frac;
}

} // namespace wall_comp
} // namespace lbm
