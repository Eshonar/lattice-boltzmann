// GPU entry points of the refinement indicator (docs/spec/amr_pool.md section 12). Pass 1 is
// one thread per cell; pass 2 is one block of 64 threads per listed patch, each thread one
// cell, reduced by maxima in shared memory. A maximum does not depend on the order, so the
// bits equal the CPU's.
#include <cuda_runtime.h>

#include "cuda_util.h"
#include "lbm/indicator.h"
#include "lbm_indicator.h"

namespace {

constexpr int kThreads = 256;
constexpr uint64_t kMaxBlocks = 1u << 16;

unsigned blocks_for(uint64_t n, uint64_t per_block) {
    const uint64_t b = (n + per_block - 1) / per_block;
    return (unsigned)(b < 1 ? 1 : (b > kMaxBlocks ? kMaxBlocks : b));
}

__global__ void lap_kernel(lbm_indicator_view v) {
    const uint64_t n = v.n_patches * (uint64_t)lbm::PATCH_CELLS;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        lbm::indicator::lap_cell(v, (int64_t)(i / lbm::PATCH_CELLS),
                                 (uint32_t)(i % lbm::PATCH_CELLS));
    }
}

__global__ void patch_kernel(lbm_indicator_view v, lbm_indicator_params a, const uint64_t* list,
                             uint64_t n, lbm_indicator_out* out) {
    __shared__ double eta2[lbm::PATCH_CELLS];
    __shared__ double d2[lbm::PATCH_CELLS];
    __shared__ double amp2[lbm::PATCH_CELLS];
    __shared__ int32_t jj[lbm::PATCH_CELLS];
    __shared__ int32_t shock[lbm::PATCH_CELLS];
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t p = list ? list[e] : e;
        const lbm::indicator::CellOut o = lbm::indicator::eval_cell(v, a, (int64_t)p, c);
        eta2[c] = o.eta2;
        d2[c] = o.d2;
        amp2[c] = o.amp2;
        jj[c] = o.j;
        shock[c] = o.shock;
        __syncthreads();
        for (unsigned s = lbm::PATCH_CELLS / 2; s > 0; s >>= 1) {
            if (c < s) {
                lbm::indicator::CellOut x{eta2[c], d2[c], amp2[c], jj[c], shock[c]};
                const lbm::indicator::CellOut y{eta2[c + s], d2[c + s], amp2[c + s], jj[c + s],
                                                shock[c + s]};
                lbm::indicator::merge(x, y);
                eta2[c] = x.eta2;
                d2[c] = x.d2;
                amp2[c] = x.amp2;
                jj[c] = x.j;
                shock[c] = x.shock;
            }
            __syncthreads();
        }
        if (c == 0) {
            const lbm::indicator::CellOut acc{eta2[0], d2[0], amp2[0], jj[0], shock[0]};
            out[e] = lbm::indicator::finish(acc);
        }
        __syncthreads();
    }
}

int check_args(const lbm_indicator_view* v, const lbm_indicator_params* a, const char* who) {
    if (!v || !a || !v->m || !v->flags || !v->nbr || !v->lap || !v->lap_ok) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: incomplete view", who);
    }
    if (v->n_macro != 4 && (v->n_macro < 6 || v->n_macro > 8)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_macro %d (4, 6, 7 or 8)", who,
                              (int)v->n_macro);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_indicator_gpu_run(int32_t device, const lbm_indicator_view* v,
                                         const lbm_indicator_params* a, const uint64_t* list,
                                         uint64_t n, lbm_indicator_out* out) {
    const char* who = "lbm_indicator_gpu_run";
    if (int rc = check_args(v, a, who)) return rc;
    if (n > 0 && !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null output", who);
    if (!list && n > v->n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu patches of %llu", who,
                              (unsigned long long)n, (unsigned long long)v->n_patches);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    if (v->n_patches > 0) {
        const uint64_t cells = v->n_patches * (uint64_t)lbm::PATCH_CELLS;
        lap_kernel<<<blocks_for(cells, kThreads), kThreads>>>(*v);
        LBM_CUDA_CHECK(cudaGetLastError());
    }
    if (n > 0) {
        patch_kernel<<<blocks_for(n, 1), lbm::PATCH_CELLS>>>(*v, *a, list, n, out);
        LBM_CUDA_CHECK(cudaGetLastError());
    }
    LBM_CUDA_CHECK(cudaDeviceSynchronize());
    return LBM_OK;
}

extern "C" int32_t lbm_indicator_gpu_alloc(int32_t device, uint64_t bytes, void** out_ptr) {
    if (!out_ptr) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_indicator_gpu_alloc: null");
    *out_ptr = nullptr;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    if (bytes == 0) return LBM_OK;
    LBM_CUDA_CHECK(cudaMalloc(out_ptr, (size_t)bytes));
    return LBM_OK;
}

extern "C" int32_t lbm_indicator_gpu_free(int32_t device, void* ptr) {
    if (!ptr) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaFree(ptr));
    return LBM_OK;
}

extern "C" int32_t lbm_indicator_gpu_copy(int32_t device, void* dst, const void* src,
                                          uint64_t bytes, int32_t to_device) {
    if (bytes == 0) return LBM_OK;
    if (!dst || !src) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_indicator_gpu_copy: null");
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaMemcpy(dst, src, (size_t)bytes,
                              to_device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost));
    // A copy from pageable host memory returns once the data is staged, possibly before its
    // DMA ends (CUDA's API synchronisation rules). The callers hand the buffer to kernels on
    // non-blocking streams, which do not wait for the legacy stream, so the copy is finished
    // here (amr_pool.md 13.9.1).
    if (to_device) LBM_CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
    return LBM_OK;
}
