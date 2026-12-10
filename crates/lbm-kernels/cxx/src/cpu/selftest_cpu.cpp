#include "lbm/error.h"
#include "lbm/fx64.h"
#include "lbm_capi.h"

extern "C" const char* lbm_last_error(void) { return lbm::error_buffer(); }

extern "C" int32_t lbm_cpu_selftest_eval(const int64_t* a, const int64_t* b, const double* x,
                                         int64_t* out_fx, double* out_fp, uint32_t n,
                                         int32_t frac) {
    if (!a || !b || !x || !out_fx || !out_fp || frac < 1 || frac > 63) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_selftest_eval: invalid argument");
    }
    for (uint32_t i = 0; i < n; ++i) {
        out_fx[i] = lbm::fx_mul(a[i], b[i], frac);
        out_fp[i] = lbm::selftest_fp(x[i]);
    }
    return LBM_OK;
}
