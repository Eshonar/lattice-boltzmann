// GPU side of two checks that do not belong to the time step: the lattice tables as device
// code computes them, and the arithmetic micro-benchmark.
#include <cuda_runtime.h>
#include <cstring>

#include "cuda_util.h"
#include "lbm/lattice.h"
#include "lbm/microbench.h"
#include "lbm_capi.h"

namespace {

// One thread per (cell, q) pair. The table functions get run-time arguments here, so the
// device arithmetic itself is what the host compares against lbm-core.
__global__ void lattice_kernel(int32_t* c, int32_t* opp, double* w, uint8_t* push_nbr,
                               uint8_t* push_cell) {
    const int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= lbm::PATCH_CELLS * lbm::Q) return;
    const int cell = t / lbm::Q;
    const int q = t % lbm::Q;
    const lbm::PushTarget target = lbm::push_target(cell, q);
    push_nbr[t] = target.nbr;
    push_cell[t] = target.cell;
    if (cell == 0) {
        c[3 * q] = lbm::dir_cx(q);
        c[3 * q + 1] = lbm::dir_cy(q);
        c[3 * q + 2] = lbm::dir_cz(q);
        opp[q] = lbm::dir_opp(q);
        w[q] = lbm::dir_weight(q);
    }
}

template <int OP>
__global__ void arith_kernel(const void* x, const void* y, void* out, uint64_t n, uint32_t iters,
                             int frac) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if constexpr (OP == LBM_ARITH_FP64_MULADD) {
        static_cast<double*>(out)[i] = lbm::chain_fp64_muladd(
            static_cast<const double*>(x)[i], static_cast<const double*>(y)[i], iters);
    } else if constexpr (OP == LBM_ARITH_FP64_FMA) {
        static_cast<double*>(out)[i] = lbm::chain_fp64_fma(
            static_cast<const double*>(x)[i], static_cast<const double*>(y)[i], iters);
    } else if constexpr (OP == LBM_ARITH_FP32_MULADD) {
        static_cast<float*>(out)[i] = lbm::chain_fp32_muladd(
            static_cast<const float*>(x)[i], static_cast<const float*>(y)[i], iters);
    } else if constexpr (OP == LBM_ARITH_FP32_FMA) {
        static_cast<float*>(out)[i] = lbm::chain_fp32_fma(
            static_cast<const float*>(x)[i], static_cast<const float*>(y)[i], iters);
    } else if constexpr (OP == LBM_ARITH_FX64_MULADD) {
        static_cast<int64_t*>(out)[i] = lbm::chain_fx64_muladd(
            static_cast<const int64_t*>(x)[i], static_cast<const int64_t*>(y)[i], iters, frac);
    } else if constexpr (OP == LBM_ARITH_I64_MULADD) {
        static_cast<int64_t*>(out)[i] = lbm::chain_i64_muladd(
            static_cast<const int64_t*>(x)[i], static_cast<const int64_t*>(y)[i], iters);
    } else if constexpr (OP == LBM_ARITH_FP64_DIVADD) {
        static_cast<double*>(out)[i] = lbm::chain_fp64_divadd(
            static_cast<const double*>(x)[i], static_cast<const double*>(y)[i], iters);
    } else {
        static_cast<double*>(out)[i] = lbm::chain_fp64_sqrtadd(
            static_cast<const double*>(x)[i], static_cast<const double*>(y)[i], iters);
    }
}

cudaError_t launch_arith(int op, const void* x, const void* y, void* out, uint64_t n,
                         uint32_t iters, int frac) {
    const uint32_t threads = 256;
    const uint32_t blocks = (uint32_t)((n + threads - 1) / threads);
    switch (op) {
    case LBM_ARITH_FP64_MULADD:
        arith_kernel<LBM_ARITH_FP64_MULADD><<<blocks, threads>>>(x, y, out, n, iters, frac);
        break;
    case LBM_ARITH_FP64_FMA:
        arith_kernel<LBM_ARITH_FP64_FMA><<<blocks, threads>>>(x, y, out, n, iters, frac);
        break;
    case LBM_ARITH_FP32_MULADD:
        arith_kernel<LBM_ARITH_FP32_MULADD><<<blocks, threads>>>(x, y, out, n, iters, frac);
        break;
    case LBM_ARITH_FP32_FMA:
        arith_kernel<LBM_ARITH_FP32_FMA><<<blocks, threads>>>(x, y, out, n, iters, frac);
        break;
    case LBM_ARITH_FX64_MULADD:
        arith_kernel<LBM_ARITH_FX64_MULADD><<<blocks, threads>>>(x, y, out, n, iters, frac);
        break;
    case LBM_ARITH_I64_MULADD:
        arith_kernel<LBM_ARITH_I64_MULADD><<<blocks, threads>>>(x, y, out, n, iters, frac);
        break;
    case LBM_ARITH_FP64_DIVADD:
        arith_kernel<LBM_ARITH_FP64_DIVADD><<<blocks, threads>>>(x, y, out, n, iters, frac);
        break;
    default:
        arith_kernel<LBM_ARITH_FP64_SQRTADD><<<blocks, threads>>>(x, y, out, n, iters, frac);
        break;
    }
    return cudaGetLastError();
}

} // namespace

extern "C" int32_t lbm_gpu_lattice_tables(int32_t device, lbm_lattice_tables* out) {
    const char* who = "lbm_gpu_lattice_tables";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    LBM_CUDA_CHECK(cudaSetDevice(device));
    std::memset(out, 0, sizeof(*out));
    out->q = lbm::Q;
    out->patch_n = lbm::PATCH_N;
    out->patch_cells = lbm::PATCH_CELLS;
    out->nbr = lbm::NBR;
    out->nbr_self = lbm::NBR_SELF;
    out->macro = lbm::MACRO;
    out->flag_fluid = lbm::FLAG_FLUID;
    out->flag_inactive = lbm::FLAG_INACTIVE;

    const size_t sizes[5] = {sizeof(out->c), sizeof(out->opp), sizeof(out->w), sizeof(out->push_nbr),
                             sizeof(out->push_cell)};
    void* host[5] = {out->c, out->opp, out->w, out->push_nbr, out->push_cell};
    void* dev[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaError_t e = cudaSuccess;
    for (int k = 0; k < 5 && e == cudaSuccess; ++k) e = cudaMalloc(&dev[k], sizes[k]);
    if (e == cudaSuccess) {
        const uint32_t threads = 64;
        lattice_kernel<<<lbm::Q, threads>>>(static_cast<int32_t*>(dev[0]),
                                            static_cast<int32_t*>(dev[1]),
                                            static_cast<double*>(dev[2]),
                                            static_cast<uint8_t*>(dev[3]),
                                            static_cast<uint8_t*>(dev[4]));
        e = cudaGetLastError();
    }
    for (int k = 0; k < 5 && e == cudaSuccess; ++k) {
        e = cudaMemcpy(host[k], dev[k], sizes[k], cudaMemcpyDeviceToHost);
    }
    int rc = LBM_OK;
    if (e != cudaSuccess) rc = lbm::cuda_fail(e, who);
    for (int k = 0; k < 5; ++k) {
        if (dev[k]) {
            const cudaError_t fe = cudaFree(dev[k]);
            if (fe != cudaSuccess && rc == LBM_OK) rc = lbm::cuda_fail(fe, who);
        }
    }
    return rc;
}

extern "C" int32_t lbm_gpu_arith_bench(int32_t device, int32_t op, const void* x, const void* y,
                                       void* out, uint64_t n, uint32_t iters, int32_t frac,
                                       double* out_seconds) {
    const char* who = "lbm_gpu_arith_bench";
    if (!x || !y || !out || !out_seconds || n == 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument or n = 0", who);
    }
    if (op < LBM_ARITH_FP64_MULADD || op > LBM_ARITH_FP64_SQRTADD) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown op %d", who, op);
    }
    if (op == LBM_ARITH_FX64_MULADD && (frac < 1 || frac > 63)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: frac outside 1..63", who);
    }
    if (n > ((uint64_t)1 << 31)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n exceeds 2^31", who);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    const size_t elem = (op == LBM_ARITH_FP32_MULADD || op == LBM_ARITH_FP32_FMA) ? 4 : 8;
    const size_t bytes = (size_t)n * elem;

    void* d[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    cudaError_t e = cudaSuccess;
    for (int k = 0; k < 3 && e == cudaSuccess; ++k) e = cudaMalloc(&d[k], bytes);
    for (int k = 0; k < 2 && e == cudaSuccess; ++k) e = cudaEventCreate(&ev[k]);
    if (e == cudaSuccess) e = cudaMemcpy(d[0], x, bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(d[1], y, bytes, cudaMemcpyHostToDevice);
    // warm-up run, then the timed run
    if (e == cudaSuccess) e = launch_arith(op, d[0], d[1], d[2], n, iters, frac);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = cudaEventRecord(ev[0]);
    if (e == cudaSuccess) e = launch_arith(op, d[0], d[1], d[2], n, iters, frac);
    if (e == cudaSuccess) e = cudaEventRecord(ev[1]);
    if (e == cudaSuccess) e = cudaEventSynchronize(ev[1]);
    float ms = 0.0f;
    if (e == cudaSuccess) e = cudaEventElapsedTime(&ms, ev[0], ev[1]);
    if (e == cudaSuccess) e = cudaMemcpy(out, d[2], bytes, cudaMemcpyDeviceToHost);

    int rc = LBM_OK;
    if (e != cudaSuccess) rc = lbm::cuda_fail(e, who);
    for (int k = 0; k < 2; ++k) {
        if (ev[k]) {
            const cudaError_t fe = cudaEventDestroy(ev[k]);
            if (fe != cudaSuccess && rc == LBM_OK) rc = lbm::cuda_fail(fe, who);
        }
    }
    for (int k = 0; k < 3; ++k) {
        if (d[k]) {
            const cudaError_t fe = cudaFree(d[k]);
            if (fe != cudaSuccess && rc == LBM_OK) rc = lbm::cuda_fail(fe, who);
        }
    }
    if (rc == LBM_OK) *out_seconds = (double)ms * 1e-3;
    return rc;
}
