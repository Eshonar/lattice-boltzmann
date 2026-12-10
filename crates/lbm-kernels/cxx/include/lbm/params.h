// Checks of the C ABI arguments shared by the CPU and the GPU entry points. Host only.
#pragma once

#include <cmath>

#include "collision.h"
#include "error.h"
#include "lbm_capi.h"
#include "storage.h"

namespace lbm {

// Every number of a force descriptor is finite (docs/spec/force.md 2.4).
inline bool force_finite(const lbm_force_step& s) {
    const double* v = &s.now.a0[0];
    const size_t n = (sizeof(lbm_force) * 2) / sizeof(double) + 4 * 9 + 1;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return (s.kind & ~(LBM_FORCE_FIELD | LBM_FORCE_SPIN | LBM_FORCE_SPIN_PREV)) == 0;
}

// The format fields of the integer kernel's constants. The values themselves are the
// host's (crates/lbm-kernels/src/intconst.rs).
inline int check_int_consts(const lbm_int_consts* k, int32_t frac, const char* who) {
    if (!k) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: LBM_STORAGE_INT64 without constants", who);
    }
    if (k->s < 8 || k->s > 63 || k->w < 8 || k->w > 62) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: binary points s = %d, w = %d outside 8..63 and 8..62", who, k->s,
                         k->w);
    }
    if (k->s != frac) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: constants for s = %d, slots with frac = %d",
                         who, k->s, frac);
    }
    if (k->check != LBM_CHECK_NONE && k->check != LBM_CHECK_RANGE && k->check != LBM_CHECK_FULL) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: unknown check %d", who, k->check);
    }
    if (k->check != LBM_CHECK_NONE && k->s > 62) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: the range checks need s <= 62, not %d", who,
                         k->s);
    }
    if (!force_finite(k->force)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: the force of the constants is not finite", who);
    }
    return LBM_OK;
}

// Validates `in` and copies the numerical part into `out`. `who` names the caller in the
// error message.
inline int params_from_c(const lbm_params* in, Params& out, const char* who) {
    if (!in) return set_error(LBM_ERR_INVALID_ARG, "%s: params is null", who);
    const bool finite = std::isfinite(in->nu) && std::isfinite(in->r_zeta) &&
                        std::isfinite(in->omega2) && std::isfinite(in->sigma) &&
                        std::isfinite(in->c_wale) && force_finite(in->force);
    if (!finite) return set_error(LBM_ERR_INVALID_ARG, "%s: a parameter is not finite", who);
    if (in->nu < 0.0) return set_error(LBM_ERR_INVALID_ARG, "%s: nu = %g is negative", who, in->nu);
    if (in->r_zeta < 0.0) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: r_zeta = %g is negative", who, in->r_zeta);
    }
    if (in->omega2 < 0.0 || in->omega2 >= 2.0) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: omega2 = %g is outside [0, 2)", who, in->omega2);
    }
    if (in->sigma < 0.0 || in->sigma > 1.0) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: sigma = %g is outside [0, 1]", who, in->sigma);
    }
    if (in->c_wale < 0.0) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: c_wale = %g is negative", who, in->c_wale);
    }
    if (in->storage != LBM_STORAGE_FP64 && in->storage != LBM_STORAGE_FX64 &&
        in->storage != LBM_STORAGE_INT64) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: unknown storage %d", who, in->storage);
    }
    if (in->storage == LBM_STORAGE_FX64 && (in->frac < 1 || in->frac > 63)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: frac = %d is outside 1..63", who, in->frac);
    }
    if (in->storage == LBM_STORAGE_INT64) {
        if (int rc = check_int_consts(in->int_consts, in->frac, who)) return rc;
    }
    out.nu = in->nu;
    out.r_zeta = in->r_zeta;
    out.omega2 = in->omega2;
    out.sigma = in->sigma;
    out.c_wale = in->c_wale;
    out.force = in->force;
    out.use_grad = in->use_grad != 0 ? 1 : 0;
    out.pad = 0;
    return LBM_OK;
}

// A force that reads cell positions (LBM_FORCE_FIELD) needs the patch origins of the view
// (docs/spec/force.md 2.4). The descriptor is the one the kernels of `in` read: that of the
// integer constants with LBM_STORAGE_INT64, else params.force. `in` was checked by
// params_from_c().
inline int check_origin(const lbm_params* in, const int32_t* origin, const char* who) {
    const lbm_force_step& s =
        in->storage == LBM_STORAGE_INT64 ? in->int_consts->force : in->force;
    if ((s.kind & LBM_FORCE_FIELD) != 0 && !origin) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: a force that reads cell positions (LBM_FORCE_FIELD) without "
                         "patch origins",
                         who);
    }
    return LBM_OK;
}

inline int check_storage(int32_t storage, int32_t frac, const char* who) {
    if (storage != LBM_STORAGE_FP64 && storage != LBM_STORAGE_FX64 &&
        storage != LBM_STORAGE_INT64) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: unknown storage %d", who, storage);
    }
    if (storage != LBM_STORAGE_FP64 && (frac < 1 || frac > 63)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: frac = %d is outside 1..63", who, frac);
    }
    return LBM_OK;
}

} // namespace lbm
