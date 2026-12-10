// How an 8-byte slot of an F buffer is read and written (docs/spec/layout.md section 4).
// Kernels touch F only through load() and store() of one of these codecs.
#pragma once

#include "fx64.h"

namespace lbm {

constexpr int STORAGE_FP64 = 0;
constexpr int STORAGE_FX64 = 1;

// storage 0: the slot holds the fp64 value itself.
struct StorageFp64 {
    LBM_HD LBM_INLINE double load(const void* buf, size_t i) const {
        return static_cast<const double*>(buf)[i];
    }
    LBM_HD LBM_INLINE void store(void* buf, size_t i, double v) const {
        static_cast<double*>(buf)[i] = v;
    }
};

// storage 1, "store only": the slot holds round(v * 2^frac) as int64 and all arithmetic is
// fp64. Scaling by a power of two is exact, so load() equals fx_to_f64() and store() equals
// fx_from_f64() bit for bit, without a division per value.
struct StorageFx64 {
    double scale;     // 2^frac
    double inv_scale; // 2^-frac

    LBM_HD LBM_INLINE explicit StorageFx64(int frac)
        : scale((double)((uint64_t)1 << frac)), inv_scale(1.0 / (double)((uint64_t)1 << frac)) {}

    LBM_HD LBM_INLINE double load(const void* buf, size_t i) const {
        return (double)static_cast<const int64_t*>(buf)[i] * inv_scale;
    }
    LBM_HD LBM_INLINE void store(void* buf, size_t i, double v) const {
        static_cast<int64_t*>(buf)[i] = round_to_i64(v * scale);
    }
};

} // namespace lbm
