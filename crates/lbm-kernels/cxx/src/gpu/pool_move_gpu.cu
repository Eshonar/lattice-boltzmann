// GPU kernel of the data move of a regrid (docs/spec/amr_pool.md section 6.3): one block of
// 64 threads per moved patch, one cell each, the element functions of lbm/pool_move.h. The
// fallback cells of a patch are summed in shared memory (integers, so in any order). The
// entry point that owns the arrays is lbm_pool_tree_gpu_move in pool_tree_gpu.cu.
#include <cuda_runtime.h>

#include "cuda_util.h"
#include "lbm/params.h"
#include "lbm/pool_move.h"
#include "lbm/pool_move_comp.h"
#include "lbm_pool_move.h"
#include "lbm_pool_move_comp.h"
#include "pool_move_gpu_internal.h"

namespace {

constexpr uint64_t kMaxBlocks = 1u << 16;

template <class S>
__global__ void move_kernel(lbm_pool_tree_view t, lbm_pool_move_fields f,
                            const lbm::nbr_t* nbr_old, S st, lbm::Params self,
                            lbm::Params coarse, lbm::Params finer, const uint64_t* list,
                            uint64_t begin, uint64_t n, uint64_t* counts) {
    __shared__ uint32_t fb[lbm::PATCH_CELLS];
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t i = list ? list[begin + e] : begin + e;
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, i, f.n_slots);
        fb[c] = m.valid ? lbm::pool::move_cell(f, nbr_old, st, self, coarse, finer, m, c) : 0u;
        __syncthreads();
        for (unsigned s = lbm::PATCH_CELLS / 2; s > 0; s >>= 1) {
            if (c < s) fb[c] += fb[c + s];
            __syncthreads();
        }
        if (c == 0) counts[e] = (uint64_t)fb[0] + (m.valid ? 0u : lbm::pool_move_gpu::kBad);
        __syncthreads();
    }
}

int check_params(const lbm_params* p, lbm::Params& out, const char* who) {
    if (int rc = lbm::params_from_c(p, out, who)) return rc;
    if (p->storage == LBM_STORAGE_INT64) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: integer arithmetic is not supported by the level coupling yet",
                              who);
    }
    return LBM_OK;
}

} // namespace

namespace lbm::pool_move_gpu {

int launch(const lbm_pool_tree_view& t, const lbm_pool_move_fields& f, const int64_t* nbr_old,
           const lbm_params* self, const lbm_params* coarse, const lbm_params* finer,
           const uint64_t* list, uint64_t begin, uint64_t n, uint64_t* counts,
           cudaStream_t stream, const char* who) {
    lbm::Params s{}, cs{}, fn{};
    if (int rc = check_params(self, s, who)) return rc;
    if (int rc = check_params(coarse, cs, who)) return rc;
    if (int rc = check_params(finer, fn, who)) return rc;
    if (self->storage != finer->storage || self->frac != finer->frac ||
        self->storage != coarse->storage || self->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the levels store differently", who);
    }
    if (f.origin == nullptr && (((self->force.kind | coarse->force.kind | finer->force.kind) &
                                 LBM_FORCE_FIELD) != 0)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the force depends on the position and the fields have no slot origins",
                              who);
    }
    if (n == 0) return LBM_OK;
    const unsigned blocks = (unsigned)(n < kMaxBlocks ? n : kMaxBlocks);
    const lbm::nbr_t* rows = reinterpret_cast<const lbm::nbr_t*>(nbr_old);
    if (self->storage == LBM_STORAGE_FX64) {
        move_kernel<<<blocks, lbm::PATCH_CELLS, 0, stream>>>(
            t, f, rows, lbm::StorageFx64(self->frac), s, cs, fn, list, begin, n, counts);
    } else {
        move_kernel<<<blocks, lbm::PATCH_CELLS, 0, stream>>>(t, f, rows, lbm::StorageFp64{}, s,
                                                             cs, fn, list, begin, n, counts);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

} // namespace lbm::pool_move_gpu

// ------------------------------------------- compressible part (lbm_pool_move_comp.h, 6.9)

namespace {

// One block of 64 threads per moved patch, one cell each. counts[e] = kBad when the node moves
// outside the pools, else the cells whose values were out of range.
__global__ void move_comp_kernel(lbm_pool_tree_view t, lbm_pool_comp_move_fields f,
                                 const lbm::nbr_t* nbr_old, const uint64_t* list,
                                 uint64_t begin, uint64_t n, uint64_t* counts) {
    __shared__ uint32_t bad[lbm::PATCH_CELLS];
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t i = list ? list[begin + e] : begin + e;
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, i, f.n_slots);
        bad[c] = (m.valid && !lbm::pool::move_comp_cell(f, nbr_old, m, c)) ? 1u : 0u;
        __syncthreads();
        for (unsigned s = lbm::PATCH_CELLS / 2; s > 0; s >>= 1) {
            if (c < s) bad[c] += bad[c + s];
            __syncthreads();
        }
        if (c == 0) counts[e] = m.valid ? (uint64_t)bad[0] : lbm::pool_move_gpu::kBad;
        __syncthreads();
    }
}

} // namespace

namespace lbm::pool_move_gpu {

int launch_comp(const lbm_pool_tree_view& t, const lbm_pool_comp_move_fields& f,
                const int64_t* nbr_old, const uint64_t* list, uint64_t begin, uint64_t n,
                uint64_t* counts, cudaStream_t stream, const char* who) {
    if (const char* p = lbm::pool::comp_fields_problem(f, false)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %s", who, p);
    }
    if (n == 0) return LBM_OK;
    const unsigned blocks = (unsigned)(n < kMaxBlocks ? n : kMaxBlocks);
    const lbm::nbr_t* rows = reinterpret_cast<const lbm::nbr_t*>(nbr_old);
    move_comp_kernel<<<blocks, lbm::PATCH_CELLS, 0, stream>>>(t, f, rows, list, begin, n,
                                                              counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

} // namespace lbm::pool_move_gpu
