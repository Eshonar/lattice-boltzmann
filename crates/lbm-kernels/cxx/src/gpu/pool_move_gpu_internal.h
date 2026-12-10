// Internal to the GPU library: the data move kernel (pool_move_gpu.cu) that the node pool
// (pool_tree_gpu.cu) launches on its own arrays and stream for lbm_pool_tree_gpu_move.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "lbm_pool_move.h"
#include "lbm_pool_move_comp.h"

namespace lbm::pool_move_gpu {

// Added to the count of an element whose move would read or write outside the pools.
constexpr uint64_t kBad = (uint64_t)1 << 40;

// Checks the parameters and queues the moves of list[begin, begin + n) (list null: node
// begin + e) on `stream`: counts[e] = the fallback cells of element e, plus kBad when the
// element is not a valid move. Returns an LBM status; the stream is not waited for.
int launch(const lbm_pool_tree_view& t, const lbm_pool_move_fields& f, const int64_t* nbr_old,
           const lbm_params* self, const lbm_params* coarse, const lbm_params* finer,
           const uint64_t* list, uint64_t begin, uint64_t n, uint64_t* counts,
           cudaStream_t stream, const char* who);

// Checks the fields and queues the compressible moves of list[begin, begin + n) on `stream`:
// counts[e] = kBad when element e is not a valid move, else its cells whose remainder was out
// of range (or a merge on the finest level). Returns an LBM status; the stream is not waited
// for.
int launch_comp(const lbm_pool_tree_view& t, const lbm_pool_comp_move_fields& f,
                const int64_t* nbr_old, const uint64_t* list, uint64_t begin, uint64_t n,
                uint64_t* counts, cudaStream_t stream, const char* who);

} // namespace lbm::pool_move_gpu
