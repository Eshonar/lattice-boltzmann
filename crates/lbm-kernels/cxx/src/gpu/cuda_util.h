// Error handling shared by the GPU sources: every CUDA call goes through LBM_CUDA_CHECK or
// has its cudaError_t inspected by hand where cleanup is needed first.
#pragma once

#include <cuda_runtime.h>

#include "lbm/error.h"
#include "lbm_capi.h"

namespace lbm {

// Records the CUDA error text and maps the error to an lbm_status.
inline int cuda_fail(cudaError_t e, const char* what) {
    int code = LBM_ERR_CUDA;
    if (e == cudaErrorMemoryAllocation) code = LBM_ERR_OUT_OF_MEMORY;
    if (e == cudaErrorNoDevice || e == cudaErrorInvalidDevice) code = LBM_ERR_NO_DEVICE;
    return set_error(code, "%s: %s", what, cudaGetErrorString(e));
}

} // namespace lbm

#define LBM_CUDA_CHECK(call)                                                                 \
    do {                                                                                     \
        cudaError_t lbm_e_ = (call);                                                         \
        if (lbm_e_ != cudaSuccess) return lbm::cuda_fail(lbm_e_, #call);                     \
    } while (0)
