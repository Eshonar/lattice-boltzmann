// CPU entry points of the patch pool (docs/spec/amr_pool.md): argument checks and loops over
// one range. The element functions are lbm/pool.h, shared with the GPU build; the caller
// splits a pass over threads and joins the range results in range order.
#include <cstring>

#include "lbm/error.h"
#include "lbm/pool.h"
#include "lbm_pool.h"

static_assert(sizeof(lbm_pool_i128) == sizeof(lbm::I128), "lbm_pool_i128 layout");

namespace {

int check_range(uint64_t begin, uint64_t end, const char* who) {
    if (begin > end) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu) is reversed", who,
                              (unsigned long long)begin, (unsigned long long)end);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_cpu_free_count(const uint8_t* live, uint64_t begin, uint64_t end,
                                           uint64_t* out_count) {
    const char* who = "lbm_pool_cpu_free_count";
    if (!out_count || (!live && begin < end)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_range(begin, end, who)) return rc;
    uint64_t n = 0;
    for (uint64_t i = begin; i < end; ++i) n += lbm::pool::free_flag(live, i);
    *out_count = n;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_free_scatter(const uint8_t* live, uint64_t begin, uint64_t end,
                                             uint64_t base, uint64_t* free_list) {
    const char* who = "lbm_pool_cpu_free_scatter";
    if (begin < end && (!live || !free_list)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_range(begin, end, who)) return rc;
    uint64_t at = base;
    for (uint64_t i = begin; i < end; ++i) {
        if (lbm::pool::free_flag(live, i)) free_list[at++] = i;
    }
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_count_sum(const uint64_t* counts, uint64_t begin, uint64_t end,
                                          uint64_t* out_total) {
    const char* who = "lbm_pool_cpu_count_sum";
    if (!out_total || (!counts && begin < end)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_range(begin, end, who)) return rc;
    uint64_t t = 0;
    for (uint64_t i = begin; i < end; ++i) {
        const uint64_t next = t + counts[i];
        if (next < t) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the counts exceed 64 bits at %llu",
                                  who, (unsigned long long)i);
        }
        t = next;
    }
    *out_total = t;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_count_scan(const uint64_t* counts, uint64_t begin, uint64_t end,
                                           uint64_t base, uint64_t* offsets) {
    const char* who = "lbm_pool_cpu_count_scan";
    if (begin < end && (!counts || !offsets)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_range(begin, end, who)) return rc;
    uint64_t at = base;
    for (uint64_t i = begin; i < end; ++i) {
        offsets[i] = at;
        at += counts[i];
    }
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_assign(const uint64_t* free_list, uint64_t n_free, uint64_t hwm,
                                       uint64_t begin, uint64_t end, uint64_t* slots) {
    const char* who = "lbm_pool_cpu_assign";
    if (begin < end && (!slots || (n_free > 0 && !free_list))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_range(begin, end, who)) return rc;
    for (uint64_t j = begin; j < end; ++j) slots[j] = lbm::pool::slot_of(j, free_list, n_free, hwm);
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_release_check(const uint8_t* live, uint64_t hwm,
                                              const uint64_t* slots, uint64_t begin, uint64_t end,
                                              uint64_t* out_bad) {
    const char* who = "lbm_pool_cpu_release_check";
    if (!out_bad || (begin < end && (!live || !slots))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_range(begin, end, who)) return rc;
    uint64_t bad = 0;
    for (uint64_t i = begin; i < end; ++i) bad += lbm::pool::release_bad(live, hwm, slots[i]);
    *out_bad = bad;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_set_live(uint8_t* live, const uint64_t* slots, uint64_t begin,
                                         uint64_t end, uint8_t value) {
    const char* who = "lbm_pool_cpu_set_live";
    if (begin < end && (!live || !slots)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (value > 1) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: live flag %u", who, (unsigned)value);
    }
    if (int rc = check_range(begin, end, who)) return rc;
    for (uint64_t i = begin; i < end; ++i) live[slots[i]] = value;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_patch_sum(const int64_t* f, uint64_t n_patches,
                                          const uint64_t* slots, uint64_t begin, uint64_t end,
                                          lbm_pool_i128* out_sum) {
    const char* who = "lbm_pool_cpu_patch_sum";
    if (!out_sum || (begin < end && (!f || !slots))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_range(begin, end, who)) return rc;
    for (uint64_t i = begin; i < end; ++i) {
        if (slots[i] >= n_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: slot %llu outside %llu patches", who,
                                  (unsigned long long)slots[i], (unsigned long long)n_patches);
        }
    }
    lbm::I128 s = lbm::i128_zero();
    for (uint64_t i = begin; i < end; ++i) s = lbm::i128_add(s, lbm::pool::patch_sum(f, slots[i]));
    std::memcpy(out_sum, &s, sizeof s);
    return LBM_OK;
}
