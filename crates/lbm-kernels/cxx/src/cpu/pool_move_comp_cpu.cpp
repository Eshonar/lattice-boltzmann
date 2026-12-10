// CPU entry point of the compressible part of the data move of a regrid
// (docs/spec/amr_pool.md section 6.9): argument checks and the loop over one range. The
// element functions are lbm/pool_move_comp.h, shared with the GPU build; the Rust driver
// splits the list over threads.
#include "lbm/error.h"
#include "lbm/pool_move_comp.h"
#include "lbm_pool_move_comp.h"

extern "C" int32_t lbm_pool_cpu_move_comp(const lbm_pool_tree_view* t,
                                          const lbm_pool_comp_move_fields* f,
                                          const uint64_t* list, uint64_t begin, uint64_t end) {
    const char* who = "lbm_pool_cpu_move_comp";
    if (!t || !f) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (begin > end) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu)", who,
                              (unsigned long long)begin, (unsigned long long)end);
    }
    if (begin == end) return LBM_OK;
    if (!t->state || !t->level || !t->mark || !t->child || !t->data || !t->parent) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a tree array is null", who);
    }
    if (const char* p = lbm::pool::comp_fields_problem(*f, true)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %s", who, p);
    }
    for (uint64_t e = begin; e < end; ++e) {
        const uint64_t i = list ? list[e] : e;
        const lbm::pool::MoveOf m = lbm::pool::move_of(*t, i, f->n_slots);
        if (!m.valid) {
            return lbm::set_error(LBM_ERR_INVALID_ARG,
                                  "%s: element %llu (node %llu) moves outside the pools", who,
                                  (unsigned long long)e, (unsigned long long)i);
        }
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            if (!lbm::pool::move_comp_cell(*f, f->nbr_old, m, c)) {
                return lbm::set_error(
                    LBM_ERR_INVALID_ARG,
                    "%s: element %llu (node %llu), cell %u: a remainder is not below N of its "
                    "level, or a merge lies on the finest level",
                    who, (unsigned long long)e, (unsigned long long)i, c);
            }
        }
    }
    return LBM_OK;
}
