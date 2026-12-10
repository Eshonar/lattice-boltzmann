// CPU entry point of the data move of a regrid (docs/spec/amr_pool.md section 6.3): argument
// checks and the loop over one range. The element functions are lbm/pool_move.h, shared with
// the GPU build; the Rust driver splits the list over threads.
#include "lbm/error.h"
#include "lbm/params.h"
#include "lbm/pool_move.h"
#include "lbm_pool_move.h"

namespace {

int check_params(const lbm_params* p, lbm::Params& out, const char* who) {
    if (int rc = lbm::params_from_c(p, out, who)) return rc;
    if (p->storage == LBM_STORAGE_INT64) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: integer arithmetic is not supported by the level coupling yet",
                              who);
    }
    return LBM_OK;
}

// A force with LBM_FORCE_FIELD reads the cell centres from the slot origins.
int check_origin(const lbm_pool_move_fields* f, const lbm_params* p, const char* who) {
    if ((p->force.kind & LBM_FORCE_FIELD) != 0 && f->origin == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the force depends on the position and the fields have no slot origins",
                              who);
    }
    return LBM_OK;
}

template <class S>
int move_range(const lbm_pool_tree_view& t, const lbm_pool_move_fields& f, const S& st,
               const lbm::Params& self, const lbm::Params& coarse, const lbm::Params& finer,
               const uint64_t* list, uint64_t begin, uint64_t end, uint64_t* out_fallback,
               const char* who) {
    uint64_t fallback = 0;
    for (uint64_t e = begin; e < end; ++e) {
        const uint64_t i = list ? list[e] : e;
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, i, f.n_slots);
        if (!m.valid) {
            return lbm::set_error(LBM_ERR_INVALID_ARG,
                                  "%s: element %llu (node %llu) moves outside the pools", who,
                                  (unsigned long long)e, (unsigned long long)i);
        }
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            fallback += lbm::pool::move_cell(f, f.nbr_old, st, self, coarse, finer, m, c);
        }
    }
    *out_fallback = fallback;
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_cpu_move(const lbm_pool_tree_view* t, const lbm_pool_move_fields* f,
                                     const uint64_t* list, uint64_t begin, uint64_t end,
                                     const lbm_params* self, const lbm_params* coarse,
                                     const lbm_params* finer, uint64_t* out_fallback) {
    const char* who = "lbm_pool_cpu_move";
    if (!t || !f || !out_fallback) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out_fallback = 0;
    if (begin > end) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu)", who,
                              (unsigned long long)begin, (unsigned long long)end);
    }
    if (begin == end) return LBM_OK;
    if (!t->state || !t->level || !t->mark || !t->child || !t->data || !t->parent || !f->f ||
        !f->m || !f->flags || !f->nbr_old) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a buffer is null", who);
    }
    lbm::Params s{}, cs{}, n{};
    if (int rc = check_params(self, s, who)) return rc;
    if (int rc = check_params(coarse, cs, who)) return rc;
    if (int rc = check_params(finer, n, who)) return rc;
    if (self->storage != finer->storage || self->frac != finer->frac ||
        self->storage != coarse->storage || self->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the levels store differently", who);
    }
    if (int rc = check_origin(f, self, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (int rc = check_origin(f, finer, who)) return rc;
    if (self->storage == LBM_STORAGE_FX64) {
        return move_range(*t, *f, lbm::StorageFx64(self->frac), s, cs, n, list, begin, end,
                          out_fallback, who);
    }
    return move_range(*t, *f, lbm::StorageFp64{}, s, cs, n, list, begin, end, out_fallback, who);
}
