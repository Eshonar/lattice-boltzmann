// What the CPU and the GPU entry points of the wall columns share: the checks of a table and the
// arrays of a device (docs/spec/wall_column.md).
#pragma once

#include <cstdint>

#include "error.h"
#include "wall_column.h"

namespace lbm {
namespace columns {

// The arrays of the table and their lengths, in one order: f(field, length) for each of them.
template <class F> int each_array(const lbm_wall_columns_table& t, F&& f) {
    using T = lbm_wall_columns_table;
    const size_t s = (size_t)t.n_sites, u = (size_t)t.n_under, w = (size_t)t.n_walls;
    const size_t k = (size_t)t.n_rows;
    if (int rc = f(&T::grid, LBM_WALL_COLUMN_GRID * k)) return rc;
    if (int rc = f(&T::frame, FRAME * s)) return rc;
    if (int rc = f(&T::ring, s)) return rc;
    if (int rc = f(&T::side_start, s + 1)) return rc;
    if (int rc = f(&T::side_site, (size_t)t.n_sides)) return rc;
    if (int rc = f(&T::side, SIDE * (size_t)t.n_sides)) return rc;
    if (int rc = f(&T::top_start, s + 1)) return rc;
    if (int rc = f(&T::top_cell, (size_t)t.n_tops)) return rc;
    if (int rc = f(&T::top_w, (size_t)t.n_tops)) return rc;
    if (int rc = f(&T::share_start, s + 1)) return rc;
    if (int rc = f(&T::share_cell, (size_t)t.n_shares)) return rc;
    if (int rc = f(&T::share, SHARE * (size_t)t.n_shares)) return rc;
    if (int rc = f(&T::under, 4 * u)) return rc;
    if (int rc = f(&T::first_row, u)) return rc;
    if (int rc = f(&T::weight_start, u + 1)) return rc;
    if (int rc = f(&T::weights, (size_t)t.n_weights)) return rc;
    if (int rc = f(&T::entry_start, u + 1)) return rc;
    if (int rc = f(&T::entry_site, (size_t)t.n_entries)) return rc;
    if (int rc = f(&T::entry_share, (size_t)t.n_entries)) return rc;
    if (int rc = f(&T::wall_node, w)) return rc;
    if (int rc = f(&T::wall_site, w)) return rc;
    return f(&T::wall_cell, w);
}

inline int check_counts(const lbm_wall_columns_table* t, const char* who) {
    if (!t) return set_error(LBM_ERR_INVALID_ARG, "%s: null table", who);
    if (t->n_rows < 3 || t->n_sites < 0 || t->n_cells < t->n_under || t->n_under < 0 ||
        t->n_walls < 0 || t->n_sides < 0 || t->n_tops < 0 || t->n_shares < 0 ||
        t->n_weights < 0 || t->n_entries < 0 || t->n_sites >= NONE || t->n_cells >= NONE ||
        t->n_shares >= NONE) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: counts of the table", who);
    }
    if (t->model != SA && t->model != SST) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: model %d", who, t->model);
    }
    return LBM_OK;
}

// The lists of `n` owners start at 0, do not fall and end at `len`.
inline bool lists(const uint32_t* start, int64_t n, int64_t len) {
    if (start[0] != 0 || start[n] != (uint64_t)len) return false;
    for (int64_t i = 0; i < n; ++i) {
        if (start[i] > start[i + 1]) return false;
    }
    return true;
}
inline bool below(const uint32_t* v, int64_t n, int64_t end, bool none = false) {
    for (int64_t i = 0; i < n; ++i) {
        if (v[i] >= end && !(none && v[i] == NONE)) return false;
    }
    return true;
}

// Every index of the table inside its array: the kernels do not look.
inline int check_table(const lbm_wall_columns_table* t, const char* who) {
    if (int rc = check_counts(t, who)) return rc;
    const bool given = t->grid && t->frame && t->side_start && t->top_start && t->share_start &&
                       t->weight_start && t->entry_start;
    if (!given) return set_error(LBM_ERR_INVALID_ARG, "%s: an array of the table is null", who);
    if (t->model == SST && !(t->amb_k >= 0.0 && t->amb_omega > 0.0 && t->cd_min > 0.0)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: the stream of the k-omega SST model", who);
    }
    bool ok = lists(t->side_start, t->n_sites, t->n_sides) &&
              lists(t->top_start, t->n_sites, t->n_tops) &&
              lists(t->share_start, t->n_sites, t->n_shares) &&
              lists(t->weight_start, t->n_under, t->n_weights) &&
              lists(t->entry_start, t->n_under, t->n_entries) &&
              below(t->side_site, t->n_sides, t->n_sites, true) &&
              below(t->top_cell, t->n_tops, t->n_cells) &&
              below(t->share_cell, t->n_shares, t->n_under) &&
              below(t->entry_site, t->n_entries, t->n_sites) &&
              below(t->entry_share, t->n_entries, t->n_shares) &&
              below(t->wall_site, t->n_walls, t->n_sites, true) &&
              below(t->wall_cell, t->n_walls, t->n_under, true);
    for (int64_t i = 0; ok && i < t->n_walls; ++i) {
        ok = (t->wall_site[i] == NONE) != (t->wall_cell[i] == NONE);
    }
    for (int64_t i = 0; ok && i < t->n_under; ++i) {
        const uint64_t w = t->weight_start[i + 1] - t->weight_start[i];
        ok = t->first_row[i] + w <= (uint64_t)t->n_rows;
    }
    if (!ok) return set_error(LBM_ERR_INVALID_ARG, "%s: an index of the table", who);
    return LBM_OK;
}

// Entries of what a transfer moves, and the bytes of one.
inline int64_t entries(const lbm_wall_columns_table& t, int32_t what) {
    switch (what) {
    case LBM_WALL_COLUMN_ROWS: return t.n_sites;
    case LBM_WALL_COLUMN_VALUES: return t.n_cells;
    case LBM_WALL_COLUMN_GIVEN: return t.n_under;
    case LBM_WALL_COLUMN_FRICTION: return t.n_walls;
    default: return -1;
    }
}
inline size_t entry_bytes(const lbm_wall_columns_table& t, int32_t what) {
    if (what == LBM_WALL_COLUMN_ROWS) {
        return (size_t)state_lines(t) * (size_t)t.n_rows * sizeof(double);
    }
    if (what == LBM_WALL_COLUMN_VALUES) return (size_t)VALUES * sizeof(double);
    return (what == LBM_WALL_COLUMN_GIVEN ? (size_t)BACK : 4) * sizeof(double);
}

inline int check_transfer(const lbm_wall_columns_table& t, int32_t what, bool set,
                          const uint32_t* which, uint64_t n, const void* data, const char* who) {
    const int64_t all = set && what > LBM_WALL_COLUMN_VALUES ? -1 : entries(t, what);
    if (all < 0) return set_error(LBM_ERR_INVALID_ARG, "%s: what = %d", who, what);
    if (n > 0 && (!which || !data)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: an argument is null", who);
    }
    if (!below(which, (int64_t)n, all)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: an entry outside", who);
    }
    return LBM_OK;
}

// ------------------------------------------------------------------ the memory of a device

// Sites of one launch that needs scratch; the same memory holds what they give the cells.
constexpr int64_t SITE_CHUNK = 1 << 16;
// Shares there is room for in any case, however few sites there are.
constexpr int64_t SHARE_ROOM = 4096;
// Bytes of one piece of a transfer; two are under way at a time.
constexpr size_t STAGE = 8u << 20;

inline int64_t site_chunk(const lbm_wall_columns_table& t) {
    return t.n_sites < SITE_CHUNK ? t.n_sites : SITE_CHUNK;
}
inline int64_t scratch_len(const lbm_wall_columns_table& t) {
    return (scratch_lines(t) * (int64_t)t.n_rows + EXTRA) * site_chunk(t) + GOT * SHARE_ROOM;
}

// Bytes of columns with these counts on a device. A cell that two launches give something is in
// the lists of both: those are the cells along the borders of the pieces of the wall, taken here
// as a quarter of all.
inline uint64_t device_bytes(const lbm_wall_columns_table& t) {
    if (t.n_sites == 0 && t.n_cells == 0) return 0;
    uint64_t sum = 0;
    each_array(t, [&sum](const auto* lbm_wall_columns_table::*f, size_t n) {
        lbm_wall_columns_table none{};
        sum += (uint64_t)n * sizeof(*(none.*f));
        return 0;
    });
    const uint64_t k = (uint64_t)t.n_rows, s = (uint64_t)t.n_sites, u = (uint64_t)t.n_under;
    sum += VALUES * sizeof(double) * (uint64_t)t.n_cells;
    // rows, their change and the two lines of the air
    sum += (2 * (uint64_t)state_lines(t) + 2) * sizeof(double) * k * s + 4 * sizeof(double) * s;
    sum += (BACK * sizeof(double) + sizeof(uint32_t)) * u + sizeof(uint32_t) * (u / 4);
    sum += 4 * sizeof(double) * (uint64_t)t.n_walls;
    return sum + sizeof(double) * (uint64_t)scratch_len(t) + 2 * STAGE;
}

// Entry `at` of the state to or from `data`.
LBM_HD LBM_INLINE void move_entry(const View& c, int32_t what, bool set, int64_t at, void* data) {
    if (what == LBM_WALL_COLUMN_ROWS) {
        double* d = static_cast<double*>(data);
        for (int a = 0; a < state_lines(c.t); ++a) {
            for (int k = 0; k < c.t.n_rows; ++k, ++d) {
                if (set) {
                    row(c, at, a, k) = *d;
                } else {
                    *d = row(c, at, a, k);
                }
            }
        }
    } else {
        double* d = static_cast<double*>(data);
        if (what == LBM_WALL_COLUMN_VALUES) {
            for (int a = 0; a < VALUES; ++a) {
                double& v = c.values[VALUES * at + a];
                if (set) {
                    v = d[a];
                } else {
                    d[a] = v;
                }
            }
        } else {
            const bool given = what == LBM_WALL_COLUMN_GIVEN;
            const double* v = given ? c.back + BACK * at : c.stress + 4 * at;
            for (int a = 0; a < (given ? (int)BACK : 4); ++a) d[a] = v[a];
        }
    }
}

} // namespace columns
} // namespace lbm
