// CPU entry points of the node pool (docs/spec/amr_pool.md sections 4 and 6.2): argument
// checks and loops over one range of a list. The element functions are lbm/pool_tree.h,
// shared with the GPU build; the Rust driver splits every pass over threads and joins the
// range results in range order.
#include "lbm/error.h"
#include "lbm/pool_tree.h"
#include "lbm_pool.h"

namespace {

int check_view(const lbm_pool_tree_view* t, const char* who) {
    if (!t || !t->key || !t->level || !t->state || !t->role || !t->mark || !t->dec ||
        !t->lock || !t->dist || !t->dist_next || !t->child || !t->data || !t->nbr ||
        !t->parent || !t->need || !t->peer) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: incomplete node view", who);
    }
    if (t->n_devices < 1 || t->n_devices > LBM_POOL_MAX_DEVICES ||
        (t->n_devices > 1 && (!t->cuts || t->cut_levels == 0))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %u devices with %u cut levels", who,
                              (unsigned)t->n_devices, (unsigned)t->cut_levels);
    }
    if (t->n_own > 0 && !t->own_keys) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu own keys without an array", who,
                              (unsigned long long)t->n_own);
    }
    if (t->n_nodes % lbm::pool::CHILDREN != 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu nodes are not whole groups", who,
                              (unsigned long long)t->n_nodes);
    }
    return LBM_OK;
}

int check_range(uint64_t begin, uint64_t end, const char* who) {
    if (begin > end) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu) is reversed", who,
                              (unsigned long long)begin, (unsigned long long)end);
    }
    return LBM_OK;
}

// The node of list element e; an out-of-range node is an argument error.
inline bool node_of(const lbm_pool_tree_view* t, const uint64_t* list, uint64_t e,
                    uint64_t* node) {
    *node = list ? list[e] : e;
    return *node < t->n_nodes;
}

int bad_node(uint64_t e, uint64_t node, uint64_t n_nodes, const char* who) {
    return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: element %llu is node %llu of %llu", who,
                          (unsigned long long)e, (unsigned long long)node,
                          (unsigned long long)n_nodes);
}

} // namespace

extern "C" int32_t lbm_pool_cpu_tree_count(const lbm_pool_tree_view* t, int32_t pass,
                                           const uint64_t* list, uint64_t begin, uint64_t end,
                                           uint64_t* out_total) {
    const char* who = "lbm_pool_cpu_tree_count";
    if (!out_total) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = check_view(t, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (!lbm::pool::valid_select(pass)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: selection pass %d", who, (int)pass);
    }
    uint64_t total = 0;
    for (uint64_t e = begin; e < end; ++e) {
        uint64_t i;
        if (!node_of(t, list, e, &i)) return bad_node(e, i, t->n_nodes, who);
        total += lbm::pool::select_count(*t, pass, i);
    }
    *out_total = total;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_tree_scatter(const lbm_pool_tree_view* t, int32_t pass,
                                             const uint64_t* list, uint64_t begin, uint64_t end,
                                             uint64_t base, uint64_t* out) {
    const char* who = "lbm_pool_cpu_tree_scatter";
    if (int rc = check_view(t, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (!lbm::pool::valid_select(pass)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: selection pass %d", who, (int)pass);
    }
    if (begin < end && !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null output", who);
    uint64_t at = base;
    for (uint64_t e = begin; e < end; ++e) {
        uint64_t i;
        if (!node_of(t, list, e, &i)) return bad_node(e, i, t->n_nodes, who);
        const uint64_t c = lbm::pool::select_count(*t, pass, i);
        if (c > 0) lbm::pool::select_write(*t, pass, i, out + at);
        at += c;
    }
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_tree_map(const lbm_pool_tree_view* t, int32_t pass,
                                         const uint64_t* list, uint64_t begin, uint64_t end,
                                         const lbm_pool_tree_args* args, uint64_t* out_errors) {
    const char* who = "lbm_pool_cpu_tree_map";
    if (!args || !out_errors) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = check_view(t, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (!lbm::pool::valid_map(pass)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: map pass %d", who, (int)pass);
    }
    const bool needs_round = lbm::pool::map_needs_round(pass);
    const bool needs_u64 = lbm::pool::map_needs_u64(pass);
    const bool needs_i64 = lbm::pool::map_needs_i64(pass);
    if (begin < end && ((needs_round && (!args->round_offsets || !args->round_slots)) ||
                        (needs_u64 && !args->out_u64) || (needs_i64 && !args->out_i64))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d lacks an input or output", who,
                              (int)pass);
    }
    uint64_t errors = 0;
    for (uint64_t e = begin; e < end; ++e) {
        uint64_t i;
        if (!node_of(t, list, e, &i)) return bad_node(e, i, t->n_nodes, who);
        errors += lbm::pool::map_element(*t, pass, e, i, *args);
    }
    *out_errors = errors;
    return LBM_OK;
}
