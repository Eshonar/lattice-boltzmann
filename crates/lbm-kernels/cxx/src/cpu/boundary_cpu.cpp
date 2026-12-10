// CPU entry points of the boundary passes: argument checks and loops over items. The
// numerics are in lbm/boundary.h, shared with the GPU build (boundary_gpu.cu).
#include "lbm/boundary.h"
#include "lbm/boundary_check.h"
#include "lbm/error.h"
#include "lbm_boundary.h"

// The layouts crates/lbm-kernels/src/bc.rs mirrors.
static_assert(sizeof(lbm_bc_face) == 104, "lbm_bc_face");
static_assert(sizeof(lbm_bc_step) == 632, "lbm_bc_step");
static_assert(sizeof(lbm_bc_macro_item) == 32, "lbm_bc_macro_item");
static_assert(sizeof(lbm_bc_cell) == 32, "lbm_bc_cell");
static_assert(sizeof(lbm_bc_inflow) == 48, "lbm_bc_inflow");
static_assert(sizeof(lbm_bc_wall) == 16, "lbm_bc_wall");
static_assert(sizeof(lbm_bc_group) == 56, "lbm_bc_group");
static_assert(sizeof(lbm_bc_pml_cell) == 72, "lbm_bc_pml_cell");
static_assert(sizeof(lbm_bc_tables) == 240, "lbm_bc_tables");

namespace {

using lbm::bc::Buffers;

int check_level(const lbm_level_view* level, const char* who) {
    if (!level || !level->f_src || !level->f_dst || !level->m || !level->flags || !level->nbr ||
        (level->n_wall > 0 && !level->wall_u)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a buffer of the level is null", who);
    }
    return LBM_OK;
}

Buffers buffers_of(const lbm_level_view* level) {
    // The finish passes write F_src: the host owns the buffer, the view only declares it
    // read-only for the phases.
    return Buffers{const_cast<void*>(level->f_src), level->f_dst, level->m, level->flags,
                   level->nbr, level->wall_u};
}

// Checks the level, the step and the items, then runs `body(storage)` with the codec of the
// step's storage.
template <class Body>
int32_t run(const lbm_level_view* level, const lbm_bc_step* step, const lbm_bc_tables* t,
            int which, uint64_t begin, uint64_t end, const char* who, Body&& body) {
    if (int rc = check_level(level, who)) return rc;
    if (int rc = lbm::bc::check_step(step, who)) return rc;
    if (int rc = lbm::bc::check_tables(t, level->n_patches, level->n_wall, which, begin, end, who)) {
        return rc;
    }
    if (step->storage == LBM_STORAGE_FP64) {
        body(lbm::StorageFp64{});
    } else {
        body(lbm::StorageFx64(step->frac));
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_cpu_bc_macro(const lbm_level_view* level, const lbm_bc_step* step,
                                    const lbm_bc_tables* tables, uint64_t begin, uint64_t end) {
    return run(level, step, tables, 1, begin, end, "lbm_cpu_bc_macro", [&](const auto&) {
        for (uint64_t i = begin; i < end; ++i) {
            lbm::bc::macro_item(level->m, *step, tables->macro_items[i]);
        }
    });
}

extern "C" int32_t lbm_cpu_bc_sponge(const lbm_level_view* level, const lbm_bc_step* step,
                                     const lbm_bc_tables* tables, uint64_t begin, uint64_t end) {
    const Buffers b = level ? buffers_of(level) : Buffers{};
    return run(level, step, tables, 2, begin, end, "lbm_cpu_bc_sponge", [&](const auto& st) {
        for (uint64_t i = begin; i < end; ++i) lbm::bc::sponge_cell(b, st, *step, *tables, i);
    });
}

extern "C" int32_t lbm_cpu_bc_inflow(const lbm_level_view* level, const lbm_bc_step* step,
                                     const lbm_bc_tables* tables, uint64_t begin, uint64_t end) {
    const Buffers b = level ? buffers_of(level) : Buffers{};
    return run(level, step, tables, 4, begin, end, "lbm_cpu_bc_inflow", [&](const auto& st) {
        for (uint64_t i = begin; i < end; ++i) lbm::bc::inflow_item(b, st, *step, *tables, i);
    });
}

extern "C" int32_t lbm_cpu_bc_walls(const lbm_level_view* level, const lbm_bc_step* step,
                                    const lbm_bc_tables* tables, uint64_t begin, uint64_t end) {
    const Buffers b = level ? buffers_of(level) : Buffers{};
    return run(level, step, tables, 8, begin, end, "lbm_cpu_bc_walls", [&](const auto& st) {
        for (uint64_t i = begin; i < end; ++i) lbm::bc::wall_item(b, st, *tables, i);
    });
}

extern "C" int32_t lbm_cpu_bc_reset(const lbm_level_view* level, const lbm_bc_step* step,
                                    const lbm_bc_tables* tables, uint64_t begin, uint64_t end) {
    const Buffers b = level ? buffers_of(level) : Buffers{};
    return run(level, step, tables, 16, begin, end, "lbm_cpu_bc_reset", [&](const auto& st) {
        for (uint64_t i = begin; i < end; ++i) lbm::bc::reset_item(b, st, *tables, i);
    });
}

extern "C" int32_t lbm_cpu_bc_tally(const lbm_bc_tables* tables, uint64_t begin, uint64_t end) {
    const char* who = "lbm_cpu_bc_tally";
    if (int rc = lbm::bc::check_tables(tables, 0, 0, 32, begin, end, who)) return rc;
    // what the counters index with
    for (uint64_t g = begin; g < end; ++g) {
        const lbm_bc_group& grp = tables->groups[g];
        for (uint64_t i = grp.inflow_begin; i < grp.inflow_end; ++i) {
            if (tables->inflows[i].face > 5 || tables->inflows[i].q >= lbm::Q) {
                return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: inflow item %llu is out of range", who,
                                      (unsigned long long)i);
            }
        }
        for (uint64_t i = grp.wall_begin; i < grp.wall_end; ++i) {
            if (tables->walls[i].counter > 6 || tables->walls[i].q >= lbm::Q) {
                return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: wall item %llu is out of range", who,
                                      (unsigned long long)i);
            }
        }
    }
    for (uint64_t g = begin; g < end; ++g) lbm::bc::tally_group(*tables, g);
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_bc_pml_d(const lbm_level_view* level, const lbm_bc_step* step,
                                    const lbm_bc_tables* tables, uint64_t begin, uint64_t end) {
    return run(level, step, tables, 64, begin, end, "lbm_cpu_bc_pml_d", [&](const auto&) {
        for (uint64_t r = begin; r < end; ++r) lbm::bc::pml_d_row(level->m, *step, *tables, r);
    });
}

extern "C" int32_t lbm_cpu_bc_pml_update(const lbm_level_view* level, const lbm_bc_step* step,
                                         const lbm_bc_tables* tables, int32_t pass,
                                         uint64_t begin, uint64_t end) {
    const char* who = "lbm_cpu_bc_pml_update";
    if (pass < 0 || pass >= LBM_BC_PML_PASSES) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d", who, pass);
    }
    return run(level, step, tables, 64, begin, end, who, [&](const auto&) {
        for (uint64_t r = begin; r < end; ++r) {
            lbm::bc::pml_update_row(level->m, *step, *tables, pass, r);
        }
    });
}
