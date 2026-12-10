#include <cuda_runtime.h>
#include <cstring>

#include "lbm/error.h"
#include "lbm/fx64.h"
#include "lbm_capi.h"

namespace {

int cuda_fail(cudaError_t e, const char* what) {
    return lbm::set_error(LBM_ERR_CUDA, "%s: %s", what, cudaGetErrorString(e));
}

#define LBM_CUDA_CHECK(call)                                                                 \
    do {                                                                                     \
        cudaError_t lbm_e_ = (call);                                                         \
        if (lbm_e_ != cudaSuccess) return cuda_fail(lbm_e_, #call);                          \
    } while (0)

__global__ void selftest_kernel(const int64_t* a, const int64_t* b, const double* x,
                                int64_t* out_fx, double* out_fp, uint32_t n, int frac) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out_fx[i] = lbm::fx_mul(a[i], b[i], frac);
    out_fp[i] = lbm::selftest_fp(x[i]);
}

} // namespace

extern "C" int32_t lbm_gpu_count(int32_t* out_count) {
    if (!out_count) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_count: null argument");
    int n = 0;
    LBM_CUDA_CHECK(cudaGetDeviceCount(&n));
    *out_count = n;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_get_info(int32_t device, lbm_gpu_info* out_info) {
    if (!out_info) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_get_info: null argument");
    cudaDeviceProp prop;
    LBM_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    LBM_CUDA_CHECK(cudaSetDevice(device));
    size_t free_b = 0, total_b = 0;
    LBM_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::memset(out_info, 0, sizeof(*out_info));
    std::strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    out_info->total_bytes = total_b;
    out_info->free_bytes = free_b;
    out_info->device_index = device;
    out_info->sm_major = prop.major;
    out_info->sm_minor = prop.minor;
    out_info->multiprocessor_count = prop.multiProcessorCount;
    out_info->warp_size = prop.warpSize;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_selftest_eval(int32_t device, const int64_t* a, const int64_t* b,
                                         const double* x, int64_t* out_fx, double* out_fp,
                                         uint32_t n, int32_t frac) {
    if (!a || !b || !x || !out_fx || !out_fp || frac < 1 || frac > 63) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_selftest_eval: invalid argument");
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    const size_t bytes = (size_t)n * 8;
    void* d[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int rc = LBM_OK;
    cudaError_t e = cudaSuccess;
    for (int k = 0; k < 5 && e == cudaSuccess; ++k) e = cudaMalloc(&d[k], bytes);
    if (e == cudaSuccess) e = cudaMemcpy(d[0], a, bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(d[1], b, bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(d[2], x, bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) {
        const uint32_t block = 256;
        selftest_kernel<<<(n + block - 1) / block, block>>>(
            (const int64_t*)d[0], (const int64_t*)d[1], (const double*)d[2], (int64_t*)d[3],
            (double*)d[4], n, frac);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaMemcpy(out_fx, d[3], bytes, cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(out_fp, d[4], bytes, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) rc = cuda_fail(e, "lbm_gpu_selftest_eval");
    for (int k = 0; k < 5; ++k) {
        if (d[k]) cudaFree(d[k]);
    }
    return rc;
}
