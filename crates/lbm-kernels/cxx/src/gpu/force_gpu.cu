// F-T0 (docs/spec/force.md section 6): the maps of lbm/force.h on the GPU.
#include <cuda_runtime.h>

#include "lbm/error.h"
#include "lbm/force.h"
#include "lbm_capi.h"
#include "lbm_force.h"

namespace {

__global__ void force_maps_kernel(lbm_force_step s, uint32_t n, const int32_t* origin,
                                  const uint32_t* cell, const double* w, const int64_t* wi,
                                  int vbits, int mbits, double* out, int64_t* out_i) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    lbm::force::maps_cell(s, origin + 3 * (size_t)k, cell[k], w + 3 * (size_t)k,
                          wi + 3 * (size_t)k, vbits, mbits, out + 18 * (size_t)k,
                          out_i + 12 * (size_t)k);
}

} // namespace

extern "C" int32_t lbm_force_maps_gpu(int32_t device, const lbm_force_step* s, uint32_t n,
                                      const int32_t* origin, const uint32_t* cell, const double* w,
                                      const int64_t* wi, int32_t vbits, int32_t mbits, double* out,
                                      int64_t* out_i) {
    if (!s || !origin || !cell || !w || !wi || !out || !out_i || vbits < 1 || vbits > 62 ||
        mbits < 1 || mbits > 62) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_force_maps_gpu: invalid argument");
    }
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) {
        return lbm::set_error(LBM_ERR_CUDA, "lbm_force_maps_gpu: %s", cudaGetErrorString(e));
    }
    const size_t sizes[6] = {(size_t)n * 3 * 4, (size_t)n * 4, (size_t)n * 3 * 8,
                             (size_t)n * 3 * 8, (size_t)n * 18 * 8, (size_t)n * 12 * 8};
    const void* src[4] = {origin, cell, w, wi};
    void* d[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < 6 && e == cudaSuccess; ++i) e = cudaMalloc(&d[i], sizes[i] ? sizes[i] : 8);
    for (int i = 0; i < 4 && e == cudaSuccess; ++i) {
        e = cudaMemcpy(d[i], src[i], sizes[i], cudaMemcpyHostToDevice);
    }
    if (e == cudaSuccess && n > 0) {
        const uint32_t block = 128;
        force_maps_kernel<<<(n + block - 1) / block, block>>>(
            *s, n, (const int32_t*)d[0], (const uint32_t*)d[1], (const double*)d[2],
            (const int64_t*)d[3], vbits, mbits, (double*)d[4], (int64_t*)d[5]);
        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
    }
    if (e == cudaSuccess) e = cudaMemcpy(out, d[4], sizes[4], cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(out_i, d[5], sizes[5], cudaMemcpyDeviceToHost);
    int rc = LBM_OK;
    if (e != cudaSuccess) {
        rc = lbm::set_error(LBM_ERR_CUDA, "lbm_force_maps_gpu: %s", cudaGetErrorString(e));
    }
    for (int i = 0; i < 6; ++i) {
        if (d[i]) cudaFree(d[i]);
    }
    return rc;
}
