// CPU entry points of the slot exchange between devices (docs/spec/amr_pool.md section 8.4):
// argument checks and the loop over one range of packed rows. The element function is
// lbm/pool_multi.h, shared with the GPU build; the Rust driver splits the list over threads.
#include "lbm/error.h"
#include "lbm/pool_multi.h"
#include "lbm_pool_multi.h"

namespace {

int rows(uint8_t* base, uint64_t row_bytes, uint64_t n_rows, const uint64_t* slots,
         uint64_t begin, uint64_t end, uint8_t* packed, bool gather, const char* who) {
    if (begin > end) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: reversed range", who);
    if (begin == end) return LBM_OK;
    if (!base || !slots || !packed || row_bytes == 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null buffer or empty rows", who);
    }
    const uint64_t units = lbm::pool::row_units(row_bytes);
    for (uint64_t k = begin; k < end; ++k) {
        for (uint64_t w = 0; w < units; ++w) {
            if (!lbm::pool::move_row_word(base, row_bytes, n_rows, slots, k, w, packed, gather)) {
                return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: row %llu is slot %llu of %llu",
                                      who, (unsigned long long)k,
                                      (unsigned long long)slots[k], (unsigned long long)n_rows);
            }
        }
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_cpu_gather_rows(const void* base, uint64_t row_bytes, uint64_t n_rows,
                                            const uint64_t* slots, uint64_t begin, uint64_t end,
                                            void* packed) {
    // gather only reads the base
    return rows(const_cast<uint8_t*>(static_cast<const uint8_t*>(base)), row_bytes, n_rows,
                slots, begin, end, static_cast<uint8_t*>(packed), true,
                "lbm_pool_cpu_gather_rows");
}

extern "C" int32_t lbm_pool_cpu_scatter_rows(void* base, uint64_t row_bytes, uint64_t n_rows,
                                             const uint64_t* slots, uint64_t begin, uint64_t end,
                                             const void* packed) {
    // scatter only reads the packed rows
    return rows(static_cast<uint8_t*>(base), row_bytes, n_rows, slots, begin, end,
                const_cast<uint8_t*>(static_cast<const uint8_t*>(packed)), false,
                "lbm_pool_cpu_scatter_rows");
}
