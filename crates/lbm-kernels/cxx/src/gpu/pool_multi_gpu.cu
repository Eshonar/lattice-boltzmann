// GPU entry points of the slot exchange between devices (docs/spec/amr_pool.md section 8.4):
// a grid-stride kernel over (packed row, unit) with the element function of lbm/pool_multi.h
// and a flag for slots outside the base. The work goes on the legacy default stream and is
// complete when the call returns.
#include <cuda_runtime.h>

#include "cuda_util.h"
#include "lbm/pool_multi.h"
#include "lbm_pool_multi.h"

namespace {

constexpr int kThreads = 256;
constexpr uint64_t kMaxBlocks = 1u << 16;

__global__ void rows_kernel(uint8_t* base, uint64_t row_bytes, uint64_t n_rows,
                            const uint64_t* slots, uint64_t n, uint8_t* packed, bool gather,
                            unsigned* bad) {
    const uint64_t units = lbm::pool::row_units(row_bytes);
    const uint64_t total = n * units;
    for (uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; j < total;
         j += (uint64_t)gridDim.x * blockDim.x) {
        if (!lbm::pool::move_row_word(base, row_bytes, n_rows, slots, j / units, j % units,
                                      packed, gather)) {
            *bad = 1u;
        }
    }
}

int rows(int32_t device, uint8_t* base, uint64_t row_bytes, uint64_t n_rows,
         const uint64_t* slots, uint64_t n, uint8_t* packed, bool gather, const char* who) {
    if (n == 0) return LBM_OK;
    if (!base || !slots || !packed || row_bytes == 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null buffer or empty rows", who);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    unsigned* bad = nullptr;
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&bad), sizeof(unsigned)));
    cudaError_t e = cudaMemset(bad, 0, sizeof(unsigned));
    const uint64_t total = n * lbm::pool::row_units(row_bytes);
    uint64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    if (e == cudaSuccess) {
        rows_kernel<<<(unsigned)blocks, kThreads>>>(base, row_bytes, n_rows, slots, n, packed,
                                                    gather, bad);
        e = cudaGetLastError();
    }
    unsigned h = 0;
    if (e == cudaSuccess) e = cudaMemcpy(&h, bad, sizeof h, cudaMemcpyDeviceToHost);
    const cudaError_t f = cudaFree(bad);
    if (e == cudaSuccess) e = f;
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    if (h != 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a slot lies outside %llu rows", who,
                              (unsigned long long)n_rows);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_gpu_gather_rows(int32_t device, const void* base, uint64_t row_bytes,
                                            uint64_t n_rows, const uint64_t* slots, uint64_t n,
                                            void* packed) {
    return rows(device, const_cast<uint8_t*>(static_cast<const uint8_t*>(base)), row_bytes,
                n_rows, slots, n, static_cast<uint8_t*>(packed), true, "lbm_pool_gpu_gather_rows");
}

extern "C" int32_t lbm_pool_gpu_scatter_rows(int32_t device, void* base, uint64_t row_bytes,
                                             uint64_t n_rows, const uint64_t* slots, uint64_t n,
                                             const void* packed) {
    return rows(device, static_cast<uint8_t*>(base), row_bytes, n_rows, slots, n,
                const_cast<uint8_t*>(static_cast<const uint8_t*>(packed)), false,
                "lbm_pool_gpu_scatter_rows");
}

extern "C" int32_t lbm_pool_gpu_rows_queue(int32_t device, void* stream, void* base,
                                           uint64_t row_bytes, uint64_t n_rows,
                                           const uint64_t* slots, uint64_t n, void* packed,
                                           int32_t gather, uint32_t* bad) {
    const char* who = "lbm_pool_gpu_rows_queue";
    if (n == 0) return LBM_OK;
    if (!stream || !base || !slots || !packed || !bad || row_bytes == 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument or empty rows", who);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    const uint64_t total = n * lbm::pool::row_units(row_bytes);
    uint64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    rows_kernel<<<(unsigned)blocks, kThreads, 0, (cudaStream_t)stream>>>(
        static_cast<uint8_t*>(base), row_bytes, n_rows, slots, n, static_cast<uint8_t*>(packed),
        gather != 0, bad);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? LBM_OK : lbm::cuda_fail(e, who);
}
