// GPU kernels of the threshold search on the node pool (docs/spec/amr_pool.md 6.8):
// grid-stride loops over a list with the element functions of lbm/pool_plan.h. The entry
// points that own the arrays are in pool_tree_gpu.cu.
#include <cuda_runtime.h>

#include "cuda_util.h"
#include "lbm/pool_plan.h"
#include "lbm_pool_plan.h"
#include "pool_plan_gpu_internal.h"

namespace {

constexpr unsigned kThreads = 256;
constexpr uint64_t kMaxBlocks = 1u << 16;

unsigned blocks_for(uint64_t n) {
    const uint64_t b = (n + kThreads - 1) / kThreads;
    return (unsigned)(b < 1 ? 1 : (b > kMaxBlocks ? kMaxBlocks : b));
}

__global__ void mask_kernel(lbm_pool_tree_view t, const uint64_t* list, uint64_t begin,
                            uint64_t n, lbm_indicator_out* ind, uint64_t* counts) {
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t k = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += stride) {
        const uint64_t e = begin + k;
        const uint64_t i = list ? list[e] : e;
        counts[k] = i < t.n_nodes ? lbm::pool::plan_mask(t, i, ind[e]) : lbm::pool_plan_gpu::kBad;
    }
}

__global__ void seed_kernel(lbm_pool_tree_view t, const uint64_t* list, uint64_t begin,
                            uint64_t n, const lbm_indicator_out* ind, lbm_pool_plan_args a,
                            uint64_t* counts) {
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t k = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += stride) {
        const uint64_t e = begin + k;
        const uint64_t i = list ? list[e] : e;
        if (i < t.n_nodes) {
            lbm::pool::plan_seed(t, i, ind[e], a);
            counts[k] = 0;
        } else {
            counts[k] = lbm::pool_plan_gpu::kBad;
        }
    }
}

} // namespace

namespace lbm::pool_plan_gpu {

int launch_mask(const lbm_pool_tree_view& t, const uint64_t* list, uint64_t begin, uint64_t n,
                lbm_indicator_out* ind, uint64_t* counts, cudaStream_t stream, const char* who) {
    if (n == 0) return LBM_OK;
    mask_kernel<<<blocks_for(n), kThreads, 0, stream>>>(t, list, begin, n, ind, counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

int launch_seed(const lbm_pool_tree_view& t, const uint64_t* list, uint64_t begin, uint64_t n,
                const lbm_indicator_out* ind, const lbm_pool_plan_args& a, uint64_t* counts,
                cudaStream_t stream, const char* who) {
    if (n == 0) return LBM_OK;
    seed_kernel<<<blocks_for(n), kThreads, 0, stream>>>(t, list, begin, n, ind, a, counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

} // namespace lbm::pool_plan_gpu
