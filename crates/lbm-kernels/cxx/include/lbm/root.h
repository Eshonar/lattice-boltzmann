// Roots by Newton's iteration from the exponent of the number: multiplications alone, the same
// bits on the CPU, the GPU and in the Rust reference (lbm_wall::sa::inverse_sixth_root).
#pragma once

#include <cstdint>
#include <cstring>

#include "platform.h"

namespace lbm {

// x^(-1/6) for x > 0.
LBM_HD LBM_INLINE double inverse_sixth_root(double x) {
    uint64_t b;
    double y;
#ifdef __CUDA_ARCH__
    b = (uint64_t)__double_as_longlong(x);
#else
    std::memcpy(&b, &x, sizeof b);
#endif
    // 1 / 6 of the bits: 1/8 + 1/32 + 1/128 + ..
    const uint64_t six = (b >> 3) + (b >> 5) + (b >> 7) + (b >> 9) + (b >> 11) + (b >> 13);
    b = 0x4a97400000000000u - six;
#ifdef __CUDA_ARCH__
    y = __longlong_as_double((long long)b);
#else
    std::memcpy(&y, &b, sizeof y);
#endif
    for (int i = 0; i < 5; ++i) {
        const double y2 = y * y;
        y *= (7.0 - x * (y2 * y2 * y2)) * (1.0 / 6.0);
    }
    return y;
}

} // namespace lbm
