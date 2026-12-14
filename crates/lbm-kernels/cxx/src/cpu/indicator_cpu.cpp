// CPU entry points of the refinement indicator (docs/spec/amr_pool.md section 12): argument
// checks and loops over one range. The element functions are lbm/indicator.h, shared with
// the GPU build; the Rust driver splits the passes over threads.
#include "lbm/error.h"
#include "lbm/indicator.h"
#include "lbm_indicator.h"

namespace {

int check_view(const lbm_indicator_view* v, const lbm_indicator_params* a, const char* who) {
    if (!v || !a || !v->m || !v->flags || !v->nbr || !v->lap || !v->lap_ok) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: incomplete view", who);
    }
    if (v->n_macro != 4 && (v->n_macro < 6 || v->n_macro > 8)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_macro %d (4, 6, 7 or 8)", who,
                              (int)v->n_macro);
    }
    return LBM_OK;
}

int check_range(uint64_t begin, uint64_t end, uint64_t n, const char* who) {
    if (begin > end || end > n) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu) of %llu", who,
                              (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)n);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_indicator_cpu_lap(const lbm_indicator_view* v,
                                         const lbm_indicator_params* a, uint64_t begin,
                                         uint64_t end) {
    const char* who = "lbm_indicator_cpu_lap";
    if (int rc = check_view(v, a, who)) return rc;
    if (int rc = check_range(begin, end, v->n_patches, who)) return rc;
    for (uint64_t p = begin; p < end; ++p) {
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::indicator::lap_cell(*v, (int64_t)p, c);
        }
    }
    return LBM_OK;
}

extern "C" int32_t lbm_indicator_cpu_patches(const lbm_indicator_view* v,
                                             const lbm_indicator_params* a,
                                             const uint64_t* list, uint64_t begin,
                                             uint64_t end, lbm_indicator_out* out) {
    const char* who = "lbm_indicator_cpu_patches";
    if (int rc = check_view(v, a, who)) return rc;
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null output", who);
    if (begin > end) return check_range(begin, end, end, who);
    for (uint64_t e = begin; e < end; ++e) {
        const uint64_t p = list ? list[e] : e;
        if (p >= v->n_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: element %llu is patch %llu of %llu",
                                  who, (unsigned long long)e, (unsigned long long)p,
                                  (unsigned long long)v->n_patches);
        }
        lbm::indicator::CellOut acc{0.0, 0.0, 0.0, -1, 0};
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::indicator::merge(acc, lbm::indicator::eval_cell(*v, *a, (int64_t)p, c));
        }
        out[e] = lbm::indicator::finish(acc);
    }
    return LBM_OK;
}
