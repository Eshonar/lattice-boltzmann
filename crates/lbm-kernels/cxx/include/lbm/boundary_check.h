// Checks of the arguments of the boundary passes (lbm_boundary.h), shared by the CPU and
// the GPU entry points. Host only.
#pragma once

#include "error.h"
#include "lattice.h"
#include "lbm_boundary.h"

namespace lbm {
namespace bc {

inline int check_step(const lbm_bc_step* st, const char* who) {
    if (!st) return set_error(LBM_ERR_INVALID_ARG, "%s: step is null", who);
    if (st->storage != LBM_STORAGE_FP64 && st->storage != LBM_STORAGE_FX64) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: storage %d: the boundary passes take fp64 or fx64 slots", who,
                         st->storage);
    }
    if (st->storage == LBM_STORAGE_FX64 && (st->frac < 1 || st->frac > 63)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: frac = %d is outside 1..63", who, st->frac);
    }
    for (int k = 0; k < 6; ++k) {
        if (st->face[k].rule < LBM_BC_NONE || st->face[k].rule > LBM_BC_SYMMETRY) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: face %d has rule %d", who, k,
                             st->face[k].rule);
        }
    }
    return LBM_OK;
}

inline int check_range(uint64_t begin, uint64_t end, uint64_t n, const char* table,
                       const char* who) {
    if (begin > end || end > n) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: items [%llu, %llu) outside the %llu of %s", who,
                         (unsigned long long)begin, (unsigned long long)end,
                         (unsigned long long)n, table);
    }
    return LBM_OK;
}

// The entries [begin, end) of the table named by `which` against a level of n_patches
// patches and n_wall wall rows. `which`: 1 macro, 2 layer, 4 inflows (with their folds),
// 8 walls, 16 reset, 32 groups, 64 rows of the matched layers. With `outputs` the buffers
// the pass writes and those the passes before it wrote must be there.
inline int check_tables(const lbm_bc_tables* t, uint64_t n_patches, uint32_t n_wall,
                        int which, uint64_t begin, uint64_t end, const char* who,
                        bool outputs = true) {
    if (!t) return set_error(LBM_ERR_INVALID_ARG, "%s: tables are null", who);
    const uint64_t cells = n_patches * PATCH_CELLS;
    auto cell_ok = [&](cell_t c) { return c < cells; };
    auto row_ok = [&](uint32_t r) { return r == LBM_BC_NO_ROW || r < n_wall; };
    auto bc_cell_ok = [&](const lbm_bc_cell& c) {
        if (!cell_ok(c.cell)) return false;
        for (int k = 0; k < 6; ++k) {
            if (c.sigma[k] != 0 && c.sigma[k] >= t->n_sigma) return false;
        }
        if (c.pml != -1 && (c.pml < 0 || (uint64_t)c.pml >= t->n_pml || !t->pml ||
                            (outputs && !t->pml_d))) {
            return false;
        }
        return true;
    };
    if (which & 1) {
        if (int rc = check_range(begin, end, t->n_macro, "macro items", who)) return rc;
        if (end > begin && !t->macro_items) return set_error(LBM_ERR_INVALID_ARG, "%s: no macro items", who);
        for (uint64_t i = begin; i < end; ++i) {
            const lbm_bc_macro_item& it = t->macro_items[i];
            if (!cell_ok(it.b) || !cell_ok(it.c) || !cell_ok(it.m) || it.face > 5) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: macro item %llu is out of range", who,
                                 (unsigned long long)i);
            }
        }
    }
    if (which & 2) {
        if (int rc = check_range(begin, end, t->n_layer, "layer cells", who)) return rc;
        if (end > begin && (!t->layer || (outputs && !t->layer_sums) || !t->sigma)) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: no layer table or sums", who);
        }
        for (uint64_t i = begin; i < end; ++i) {
            if (!bc_cell_ok(t->layer[i])) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: layer cell %llu is out of range", who,
                                 (unsigned long long)i);
            }
        }
    }
    if (which & 4) {
        if (int rc = check_range(begin, end, t->n_inflows, "inflow items", who)) return rc;
        if (end > begin && (!t->inflows || !t->folds || (outputs && !t->inflow_values))) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: no inflow table or values", who);
        }
        for (uint64_t i = begin; i < end; ++i) {
            const lbm_bc_inflow& it = t->inflows[i];
            const bool ok = cell_ok(it.dst) && cell_ok(it.sent) && cell_ok(it.out) &&
                            it.fold < t->n_folds && row_ok(it.row) && it.q < Q &&
                            it.sent_q < Q && it.sent_dir < Q && it.kind <= LBM_BC_SENT_BOUNCED &&
                            it.face < 6 && it.rule <= LBM_BC_SYMMETRY && it.mirror < 8;
            if (!ok || (it.fold < t->n_folds && (!t->sigma || !bc_cell_ok(t->folds[it.fold])))) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: inflow item %llu is out of range", who,
                                 (unsigned long long)i);
            }
        }
    }
    if (which & 8) {
        if (int rc = check_range(begin, end, t->n_walls, "wall items", who)) return rc;
        if (end > begin && (!t->walls || (outputs && !t->wall_values))) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: no wall table or values", who);
        }
        for (uint64_t i = begin; i < end; ++i) {
            const lbm_bc_wall& w = t->walls[i];
            if (!cell_ok(w.cell) || !row_ok(w.row) || w.q >= Q || w.counter > 6) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: wall item %llu is out of range", who,
                                 (unsigned long long)i);
            }
        }
    }
    if (which & 16) {
        if (int rc = check_range(begin, end, t->n_reset, "boundary cells", who)) return rc;
        if (end > begin && !t->reset) return set_error(LBM_ERR_INVALID_ARG, "%s: no reset table", who);
        for (uint64_t i = begin; i < end; ++i) {
            if (!cell_ok(t->reset[i])) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: boundary cell %llu is out of range", who,
                                 (unsigned long long)i);
            }
        }
    }
    if (which & 32) {
        if (int rc = check_range(begin, end, t->n_groups, "groups", who)) return rc;
        if (end > begin && (!t->groups || (outputs && !t->tally))) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: no groups or tally", who);
        }
        for (uint64_t i = begin; i < end; ++i) {
            const lbm_bc_group& g = t->groups[i];
            const bool ok = g.inflow_begin <= g.inflow_end && g.inflow_end <= t->n_inflows &&
                            g.wall_begin <= g.wall_end && g.wall_end <= t->n_walls &&
                            g.layer_begin <= g.layer_end && g.layer_end <= t->n_layer;
            const bool read = !outputs ||
                              ((g.inflow_end == g.inflow_begin || (t->inflows && t->inflow_values)) &&
                               (g.wall_end == g.wall_begin || (t->walls && t->wall_values)) &&
                               (g.layer_end == g.layer_begin || t->layer_sums));
            if (!ok || !read) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: group %llu is out of range", who,
                                 (unsigned long long)i);
            }
        }
    }
    if (which & 64) {
        if (int rc = check_range(begin, end, t->n_pml, "matched-layer rows", who)) return rc;
        if (end > begin && (!t->pml || !t->sigma ||
                            (outputs && (!t->pml_integrals || !t->pml_scratch || !t->pml_d)))) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: no matched-layer rows or integrals", who);
        }
        for (uint64_t i = begin; i < end; ++i) {
            const lbm_bc_pml_cell& r = t->pml[i];
            bool ok = cell_ok(r.cell);
            for (int k = 0; k < 6; ++k) {
                const int64_t code = r.nbr[k];
                ok = ok && (code == LBM_BC_PML_NONE || code == LBM_BC_PML_MIRROR || code == LBM_BC_PML_OPEN ||
                            (code >= 0 && (uint64_t)code < t->n_pml));
            }
            for (int a = 0; a < 3; ++a) {
                ok = ok && r.sigma[a] < t->n_sigma && (r.sigma[a] == 0 || r.face[a] / 2 == a);
            }
            if (!ok) {
                return set_error(LBM_ERR_INVALID_ARG, "%s: matched-layer row %llu is out of range",
                                 who, (unsigned long long)i);
            }
        }
    }
    return LBM_OK;
}

// The lists of the rows the matched layers exchange between devices: sent rows are own rows,
// received rows are copies.
inline int check_pml_lists(const lbm_bc_tables* t, const char* who) {
    if (t->n_pml_own > t->n_pml) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: %llu own matched-layer rows of %llu", who,
                         (unsigned long long)t->n_pml_own, (unsigned long long)t->n_pml);
    }
    if ((t->n_pml_send > 0 && !t->pml_send) || (t->n_pml_recv > 0 && !t->pml_recv)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: no matched-layer exchange lists", who);
    }
    for (uint64_t i = 0; i < t->n_pml_send; ++i) {
        if (t->pml_send[i] >= t->n_pml_own) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: sent row %llu is not an own row", who,
                             (unsigned long long)t->pml_send[i]);
        }
    }
    for (uint64_t i = 0; i < t->n_pml_recv; ++i) {
        if (t->pml_recv[i] < t->n_pml_own || t->pml_recv[i] >= t->n_pml) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: received row %llu is not a copy", who,
                             (unsigned long long)t->pml_recv[i]);
        }
    }
    return LBM_OK;
}

} // namespace bc
} // namespace lbm
