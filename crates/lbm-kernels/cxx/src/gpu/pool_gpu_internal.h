// Internal to the GPU library: the parts of the slot allocator (pool_gpu.cu) that the node
// pool (pool_tree_gpu.cu) drives with counts and slot lists already in device memory. Same
// rules as the C ABI functions of the same names in lbm_pool.h.
#pragma once

#include <cstdint>

#include "lbm_pool.h"

namespace lbm::pool_gpu {

// lbm_pool_gpu_allocate with device counts d_counts[0 .. n). The caller's stream must be
// finished; the round is complete when the call returns.
int allocate_device(lbm_pool_gpu* p, const uint64_t* d_counts, uint64_t n, uint64_t* out_total,
                    uint64_t* out_available, int32_t* out_done);
// Device arrays of the last round that was done (null when there is none): offsets[0 .. n]
// and slots[0 .. total).
const uint64_t* round_offsets(const lbm_pool_gpu* p);
const uint64_t* round_slots(const lbm_pool_gpu* p);
// lbm_pool_gpu_release with device slots d_slots[0 .. n).
int release_device(lbm_pool_gpu* p, const uint64_t* d_slots, uint64_t n);
// dst (on the device of src) takes src's live flags and mark, its capacity raised to src's
// (the trial tree of the threshold search, amr_pool.md 6.8). No round is left.
int copy_state(lbm_pool_gpu* dst, const lbm_pool_gpu* src);

} // namespace lbm::pool_gpu
