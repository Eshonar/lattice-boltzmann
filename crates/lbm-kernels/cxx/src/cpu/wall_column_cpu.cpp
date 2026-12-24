// CPU entry points of the wall columns (lbm_wall.h, docs/spec/wall_column.md). Everything
// numerical is in lbm/wall_column.h, shared with wall_column_gpu.cu; this file owns the arrays and
// runs ranges of the loops on the threads of the host.
#include <new>
#include <vector>

#include "lbm/wall_column_level.h"

namespace wcol = lbm::columns;

struct lbm_wall_columns_cpu {
    wcol::View v;
    std::vector<std::vector<double>> f64;
    std::vector<std::vector<uint32_t>> u32;
    std::vector<uint8_t> ring;
    std::vector<double> rows;
    std::vector<double> values, change, air, mu_w, got, back, left, stress;
};

namespace {

int copy(std::vector<std::vector<double>>& to, const double*& p, size_t n) {
    to.emplace_back(p, p + n);
    p = to.back().data();
    return LBM_OK;
}
int copy(std::vector<std::vector<uint32_t>>& to, const uint32_t*& p, size_t n) {
    to.emplace_back(p, p + n);
    p = to.back().data();
    return LBM_OK;
}

struct Take {
    lbm_wall_columns_cpu& c;
    int operator()(const double* lbm_wall_columns_table::*f, size_t n) const {
        return copy(c.f64, c.v.t.*f, n);
    }
    int operator()(const uint32_t* lbm_wall_columns_table::*f, size_t n) const {
        return copy(c.u32, c.v.t.*f, n);
    }
    int operator()(const uint8_t* lbm_wall_columns_table::*f, size_t n) const {
        const uint8_t*& p = c.v.t.*f;
        if (!p) return LBM_OK;
        c.ring.assign(p, p + n);
        p = c.ring.data();
        return LBM_OK;
    }
};

int64_t loop_count(const lbm_wall_columns_table& t, int32_t loop) {
    switch (loop) {
    case LBM_WALL_COLUMN_STRESS:
        return t.n_walls;
    case LBM_WALL_COLUMN_BACK:
    case LBM_WALL_COLUMN_EVEN:
        return t.n_under;
    default:
        return t.n_sites;
    }
}

// `lines` lines of a thread; `by_row`: the numbers of a row lie together.
wcol::Scratch scratch_of(const lbm_wall_columns_table& t, int lines, bool by_row) {
    static thread_local std::vector<double> line;
    const size_t n = (size_t)lines * (size_t)t.n_rows + wcol::EXTRA;
    if (line.size() < n) line.resize(n);
    double* p = line.data();
    if (by_row) return {p, 1, lines, nullptr};
    return {p, t.n_rows, 1, p + (size_t)wcol::part_line(t) * (size_t)t.n_rows};
}

} // namespace

extern "C" int32_t lbm_wall_columns_bytes(const lbm_wall_columns_table* table, uint64_t* out) {
    const char* who = "lbm_wall_columns_bytes";
    if (int rc = wcol::check_counts(table, who)) return rc;
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    *out = wcol::device_bytes(*table);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_columns_cpu_create(const lbm_wall_columns_table* table,
                                               lbm_wall_columns_cpu** out) {
    const char* who = "lbm_wall_columns_cpu_create";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    *out = nullptr;
    if (int rc = wcol::check_table(table, who)) return rc;
    lbm_wall_columns_cpu* c = nullptr;
    try {
        c = new lbm_wall_columns_cpu;
        c->v.t = *table;
        wcol::each_array(*table, Take{*c});
        const lbm_wall_columns_table& t = c->v.t;
        const size_t s = (size_t)t.n_sites, k = (size_t)t.n_rows, u = (size_t)t.n_under;
        const size_t lines = (size_t)wcol::state_lines(t);
        c->values.assign(wcol::VALUES * (size_t)t.n_cells, 0.0);
        c->rows.assign(lines * k * s, 0.0);
        c->change.assign(lines * k * s, 0.0);
        c->air.assign(2 * k * s, 1.0);
        c->mu_w.assign(s, 0.0);
        c->got.assign(wcol::GOT * (size_t)t.n_shares, 0.0);
        c->back.assign(wcol::BACK * u, 0.0);
        c->left.assign(3 * s, 0.0);
        c->stress.assign(4 * (size_t)t.n_walls, 0.0);
        wcol::View& v = c->v;
        v.values = c->values.data();
        v.rows = c->rows.data();
        v.change = c->change.data();
        v.air = c->air.data();
        v.mu_w = c->mu_w.data();
        v.got = c->got.data();
        v.back = c->back.data();
        v.left = c->left.data();
        v.stress = c->stress.data();
        v.site = (int64_t)(lines * k);
        v.air_site = 2 * (int64_t)k;
        v.line = 1;
    } catch (const std::bad_alloc&) {
        delete c;
        return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: memory", who);
    }
    *out = c;
    return LBM_OK;
}

extern "C" void lbm_wall_columns_cpu_destroy(lbm_wall_columns_cpu* columns) { delete columns; }

extern "C" int32_t lbm_wall_columns_cpu_ports(lbm_wall_columns_cpu* columns,
                                              lbm_wall_columns_ports* out) {
    if (!columns || !out) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_wall_columns_cpu_ports: null");
    }
    const wcol::View& v = columns->v;
    *out = {v.values, v.back, v.stress, v.t.wall_node};
    return LBM_OK;
}

extern "C" int32_t lbm_wall_columns_cpu_get(const lbm_wall_columns_cpu* columns, int32_t what,
                                            const uint32_t* which, uint64_t n, void* out) {
    const char* who = "lbm_wall_columns_cpu_get";
    if (!columns) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null", who);
    const wcol::View& v = columns->v;
    if (int rc = wcol::check_transfer(v.t, what, false, which, n, out, who)) return rc;
    const size_t step = wcol::entry_bytes(v.t, what);
    for (uint64_t i = 0; i < n; ++i) {
        wcol::move_entry(v, what, false, which[i], static_cast<char*>(out) + step * i);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_wall_columns_cpu_set(lbm_wall_columns_cpu* columns, int32_t what,
                                            const uint32_t* which, uint64_t n,
                                            const void* data) {
    const char* who = "lbm_wall_columns_cpu_set";
    if (!columns) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null", who);
    const wcol::View& v = columns->v;
    if (int rc = wcol::check_transfer(v.t, what, true, which, n, data, who)) return rc;
    const size_t step = wcol::entry_bytes(v.t, what);
    char* from = static_cast<char*>(const_cast<void*>(data));
    for (uint64_t i = 0; i < n; ++i) wcol::move_entry(v, what, true, which[i], from + step * i);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_columns_cpu_count(const lbm_wall_columns_cpu* columns, int32_t loop,
                                              int64_t* count) {
    if (!columns || !count || loop < 0 || loop >= LBM_WALL_COLUMN_LOOPS) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_wall_columns_cpu_count: loop %d", loop);
    }
    *count = loop_count(columns->v.t, loop);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_columns_cpu_run(lbm_wall_columns_cpu* columns, int32_t loop,
                                            int64_t begin, int64_t end) {
    const char* who = "lbm_wall_columns_cpu_run";
    if (!columns || loop < 0 || loop >= LBM_WALL_COLUMN_LOOPS) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: loop %d", who, loop);
    }
    const wcol::View& v = columns->v;
    if (begin < 0 || begin > end || end > loop_count(v.t, loop)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: loop %d: %lld..%lld", who, loop,
                              (long long)begin, (long long)end);
    }
    switch (loop) {
    case LBM_WALL_COLUMN_START:
        for (int64_t i = begin; i < end; ++i) wcol::start_site(v, i);
        break;
    case LBM_WALL_COLUMN_AIR:
        for (int64_t i = begin; i < end; ++i) wcol::air_site(v, i);
        break;
    case LBM_WALL_COLUMN_SOLVE: {
        const wcol::Scratch x = scratch_of(v.t, wcol::scratch_lines(v.t), false);
        for (int64_t i = begin; i < end; ++i) {
            if (!wcol::within(v, i, wcol::RING_SOLVE)) continue;
            wcol::exchange_rows(v, i, x);
            wcol::momentum(v, i, x);
            for (int it = 0; it < wcol::ITERATIONS; ++it) {
                wcol::velocity_site(v, i, x);
                wcol::change_site(v, i, x);
            }
            wcol::wall_viscosity(v, i);
        }
        break;
    }
    case LBM_WALL_COLUMN_ADD:
        for (int64_t i = begin; i < end; ++i) {
            if (wcol::within(v, i, wcol::RING_SOLVE)) wcol::rows_site(v, i);
        }
        break;
    case LBM_WALL_COLUMN_STRESS:
        for (int64_t i = begin; i < end; ++i) wcol::stress_wall(v, i);
        break;
    case LBM_WALL_COLUMN_GIVE: {
        const wcol::Scratch x = scratch_of(v.t, wcol::give_lines(v.t), true);
        for (int64_t i = begin; i < end; ++i) {
            if (!wcol::within(v, i, wcol::RING_GIVE)) continue;
            wcol::give_rows(v, i, x);
            wcol::give_cells(v, i, x, 0, 1);
        }
        break;
    }
    case LBM_WALL_COLUMN_BACK:
        for (int64_t i = begin; i < end; ++i) {
            for (int a = 0; a < wcol::BACK; ++a) v.back[wcol::BACK * i + a] = 0.0;
            wcol::back_cell(v, i, 0, (uint32_t)v.t.n_shares);
        }
        break;
    case LBM_WALL_COLUMN_LEFT:
        for (int64_t i = begin; i < end; ++i) wcol::left_site(v, i);
        break;
    default:
        for (int64_t i = begin; i < end; ++i) wcol::even_cell(v, i);
        break;
    }
    return LBM_OK;
}
