// Arithmetic chains for the throughput micro-benchmark (lbm_arith_op in lbm_capi.h).
// Each chain is `iters` operations where every operation needs the result of the previous
// one and the operands come from memory, so none of the work can be folded or skipped; the
// CPU build of the same function checks the GPU result.
#pragma once

#include "fx64.h"

namespace lbm {

LBM_HD LBM_INLINE double chain_fp64_muladd(double x, double y, uint32_t iters) {
    double acc = y;
    for (uint32_t i = 0; i < iters; ++i) acc = acc * x + y;
    return acc;
}

LBM_HD LBM_INLINE double chain_fp64_fma(double x, double y, uint32_t iters) {
    double acc = y;
    for (uint32_t i = 0; i < iters; ++i) acc = fma(acc, x, y);
    return acc;
}

LBM_HD LBM_INLINE float chain_fp32_muladd(float x, float y, uint32_t iters) {
    float acc = y;
    for (uint32_t i = 0; i < iters; ++i) acc = acc * x + y;
    return acc;
}

LBM_HD LBM_INLINE float chain_fp32_fma(float x, float y, uint32_t iters) {
    float acc = y;
    for (uint32_t i = 0; i < iters; ++i) acc = fmaf(acc, x, y);
    return acc;
}

LBM_HD LBM_INLINE int64_t chain_fx64_muladd(int64_t x, int64_t y, uint32_t iters, int frac) {
    int64_t acc = y;
    for (uint32_t i = 0; i < iters; ++i) acc = fx_mul(acc, x, frac) + y;
    return acc;
}

LBM_HD LBM_INLINE int64_t chain_i64_muladd(int64_t x, int64_t y, uint32_t iters) {
    uint64_t acc = (uint64_t)y;
    for (uint32_t i = 0; i < iters; ++i) acc = acc * (uint64_t)x + (uint64_t)y;
    return (int64_t)acc;
}

LBM_HD LBM_INLINE double chain_fp64_divadd(double x, double y, uint32_t iters) {
    double acc = y;
    for (uint32_t i = 0; i < iters; ++i) acc = y / (acc + x);
    return acc;
}

LBM_HD LBM_INLINE double chain_fp64_sqrtadd(double x, double y, uint32_t iters) {
    double acc = y;
    for (uint32_t i = 0; i < iters; ++i) acc = sqrt(acc + x);
    return acc;
}

} // namespace lbm
