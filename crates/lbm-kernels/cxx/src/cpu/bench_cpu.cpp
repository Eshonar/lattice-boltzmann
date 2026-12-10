// CPU side of the arithmetic micro-benchmark: the reference the GPU result is checked against.
#include "lbm/error.h"
#include "lbm/microbench.h"
#include "lbm_capi.h"

extern "C" int32_t lbm_cpu_arith_bench(int32_t op, const void* x, const void* y, void* out,
                                       uint64_t n, uint32_t iters, int32_t frac) {
    if (n > 0 && (!x || !y || !out)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_arith_bench: null argument");
    }
    const double* xd = static_cast<const double*>(x);
    const double* yd = static_cast<const double*>(y);
    double* od = static_cast<double*>(out);
    const float* xf = static_cast<const float*>(x);
    const float* yf = static_cast<const float*>(y);
    float* of = static_cast<float*>(out);
    const int64_t* xi = static_cast<const int64_t*>(x);
    const int64_t* yi = static_cast<const int64_t*>(y);
    int64_t* oi = static_cast<int64_t*>(out);
    switch (op) {
    case LBM_ARITH_FP64_MULADD:
        for (uint64_t i = 0; i < n; ++i) od[i] = lbm::chain_fp64_muladd(xd[i], yd[i], iters);
        break;
    case LBM_ARITH_FP64_FMA:
        for (uint64_t i = 0; i < n; ++i) od[i] = lbm::chain_fp64_fma(xd[i], yd[i], iters);
        break;
    case LBM_ARITH_FP32_MULADD:
        for (uint64_t i = 0; i < n; ++i) of[i] = lbm::chain_fp32_muladd(xf[i], yf[i], iters);
        break;
    case LBM_ARITH_FP32_FMA:
        for (uint64_t i = 0; i < n; ++i) of[i] = lbm::chain_fp32_fma(xf[i], yf[i], iters);
        break;
    case LBM_ARITH_FX64_MULADD:
        if (frac < 1 || frac > 63) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_arith_bench: frac outside 1..63");
        }
        for (uint64_t i = 0; i < n; ++i) oi[i] = lbm::chain_fx64_muladd(xi[i], yi[i], iters, frac);
        break;
    case LBM_ARITH_I64_MULADD:
        for (uint64_t i = 0; i < n; ++i) oi[i] = lbm::chain_i64_muladd(xi[i], yi[i], iters);
        break;
    case LBM_ARITH_FP64_DIVADD:
        for (uint64_t i = 0; i < n; ++i) od[i] = lbm::chain_fp64_divadd(xd[i], yd[i], iters);
        break;
    case LBM_ARITH_FP64_SQRTADD:
        for (uint64_t i = 0; i < n; ++i) od[i] = lbm::chain_fp64_sqrtadd(xd[i], yd[i], iters);
        break;
    default:
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_arith_bench: unknown op %d", op);
    }
    return LBM_OK;
}
