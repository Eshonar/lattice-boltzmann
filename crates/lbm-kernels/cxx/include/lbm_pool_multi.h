// C ABI of the slot exchange between devices of device-resident AMR (docs/spec/amr_pool.md
// section 8.4): the rows of a slot-indexed buffer (all bytes of one slot) gathered into a
// packed buffer in the order of a slot list, and scattered from it. The lists come from the
// exchange lists of the node pool (LBM_POOL_MAP_PEER, LBM_POOL_SEL_PEER, LBM_POOL_MAP_SLOT_OF),
// which both devices of a pair build alike. Same conventions as lbm_capi.h: int32_t status,
// lbm_last_error(). Element functions: lbm/pool_multi.h.
#pragma once

#include "lbm_capi.h"

#ifdef __cplusplus
extern "C" {
#endif

// CPU, one range: packed row k (k in [begin, end)) = base row slots[k], and the reverse.
// Every slot must lie below n_rows; row_bytes > 0.
int32_t lbm_pool_cpu_gather_rows(const void* base, uint64_t row_bytes, uint64_t n_rows,
                                 const uint64_t* slots, uint64_t begin, uint64_t end,
                                 void* packed);
int32_t lbm_pool_cpu_scatter_rows(void* base, uint64_t row_bytes, uint64_t n_rows,
                                  const uint64_t* slots, uint64_t begin, uint64_t end,
                                  const void* packed);

// GPU: base, slots and packed are device memory of `device`; the call waits for its work.
int32_t lbm_pool_gpu_gather_rows(int32_t device, const void* base, uint64_t row_bytes,
                                 uint64_t n_rows, const uint64_t* slots, uint64_t n,
                                 void* packed);
int32_t lbm_pool_gpu_scatter_rows(int32_t device, void* base, uint64_t row_bytes,
                                  uint64_t n_rows, const uint64_t* slots, uint64_t n,
                                  const void* packed);

// GPU, queued on `stream` (lbm_pool_gpu_stream_new) without waiting and without an allocation
// (docs/spec/load_queue.md Q-D11): the gather (`gather` != 0) or the scatter above. A slot
// outside the rows is left out and sets `*bad` (device memory, written only then) to 1.
int32_t lbm_pool_gpu_rows_queue(int32_t device, void* stream, void* base, uint64_t row_bytes,
                                uint64_t n_rows, const uint64_t* slots, uint64_t n, void* packed,
                                int32_t gather, uint32_t* bad);

#ifdef __cplusplus
}
#endif
