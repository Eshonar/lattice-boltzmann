// CPU entry points of the threshold search on the node pool (docs/spec/amr_pool.md 6.8):
// argument checks and the loop over one range. The element functions are lbm/pool_plan.h,
// shared with the GPU build; the Rust driver splits the list over threads.
#include "lbm/error.h"
#include "lbm/pool_plan.h"
#include "lbm_pool_plan.h"

namespace {

int check(const lbm_pool_tree_view* t, const void* ind, uint64_t begin, uint64_t end,
          const char* who) {
    if (!t || !ind) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (begin > end) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu)", who,
                              (unsigned long long)begin, (unsigned long long)end);
    }
    if (begin < end && (!t->state || !t->lock || !t->dec)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a node array is null", who);
    }
    return LBM_OK;
}

int bad_node(uint64_t e, uint64_t i, uint64_t n_nodes, const char* who) {
    return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: element %llu is node %llu of %llu", who,
                          (unsigned long long)e, (unsigned long long)i,
                          (unsigned long long)n_nodes);
}

} // namespace

extern "C" int32_t lbm_pool_cpu_plan_mask(const lbm_pool_tree_view* t, const uint64_t* list,
                                          uint64_t begin, uint64_t end, lbm_indicator_out* ind,
                                          uint64_t* out_count) {
    const char* who = "lbm_pool_cpu_plan_mask";
    if (!out_count) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out_count = 0;
    if (int rc = check(t, ind, begin, end, who)) return rc;
    uint64_t n = 0;
    for (uint64_t e = begin; e < end; ++e) {
        const uint64_t i = list ? list[e] : e;
        if (i >= t->n_nodes) return bad_node(e, i, t->n_nodes, who);
        n += lbm::pool::plan_mask(*t, i, ind[e]);
    }
    *out_count = n;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_plan_seed(const lbm_pool_tree_view* t, const uint64_t* list,
                                          uint64_t begin, uint64_t end,
                                          const lbm_indicator_out* ind,
                                          const lbm_pool_plan_args* a) {
    const char* who = "lbm_pool_cpu_plan_seed";
    if (!a) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = check(t, ind, begin, end, who)) return rc;
    for (uint64_t e = begin; e < end; ++e) {
        const uint64_t i = list ? list[e] : e;
        if (i >= t->n_nodes) return bad_node(e, i, t->n_nodes, who);
        lbm::pool::plan_seed(*t, i, ind[e], *a);
    }
    return LBM_OK;
}
