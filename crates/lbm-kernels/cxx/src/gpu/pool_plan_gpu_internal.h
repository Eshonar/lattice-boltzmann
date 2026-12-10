// Internal to the GPU library: the kernels of the threshold search (pool_plan_gpu.cu) that the
// node pool (pool_tree_gpu.cu) launches on its own arrays and stream for
// lbm_pool_tree_gpu_plan_mask and lbm_pool_tree_gpu_plan_seed.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "lbm_pool_plan.h"

namespace lbm::pool_plan_gpu {

// Added to the count of an element whose node lies outside the pool.
constexpr uint64_t kBad = (uint64_t)1 << 40;

// Queue the passes over list[begin, begin + n) (list null: node begin + k) on `stream`;
// element begin + k has the values ind[begin + k]. counts[k] = 1 for a masked band patch
// (mask) or 0 (seed), plus kBad when the element's node is outside the pool. Return an LBM
// status; the stream is not waited for.
int launch_mask(const lbm_pool_tree_view& t, const uint64_t* list, uint64_t begin, uint64_t n,
                lbm_indicator_out* ind, uint64_t* counts, cudaStream_t stream, const char* who);
int launch_seed(const lbm_pool_tree_view& t, const uint64_t* list, uint64_t begin, uint64_t n,
                const lbm_indicator_out* ind, const lbm_pool_plan_args& a, uint64_t* counts,
                cudaStream_t stream, const char* who);

} // namespace lbm::pool_plan_gpu
