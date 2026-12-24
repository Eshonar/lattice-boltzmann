// Host-side checks of the compressible model's parameters (lbm_comp.h), shared by the CPU
// and the GPU entry points so that both accept exactly the same parameter sets.
#pragma once

#include <cmath>

#include "lbm_capi.h"
#include "lbm_comp.h"
#include "error.h"

namespace lbm {
namespace comp {

inline bool all_finite(const double* v, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

// The descriptor of the body force (docs/spec/force.md 2.4): finite, known kind bits, a cell
// width where the position is read.
inline bool force_ok(const lbm_force_step& s) {
    const lbm_force* f[2] = {&s.now, &s.prev};
    for (int k = 0; k < 2; ++k) {
        if (!all_finite(f[k]->a0, 3) || !all_finite(&f[k]->g[0][0], 9) ||
            !all_finite(f[k]->x0, 3) || !all_finite(&f[k]->m[0][0], 9)) {
            return false;
        }
    }
    if (!all_finite(&s.p[0][0], 9) || !all_finite(&s.p_inv[0][0], 9) ||
        !all_finite(&s.q[0][0], 9) || !all_finite(&s.q_inv[0][0], 9) || !std::isfinite(s.cell)) {
        return false;
    }
    if ((s.kind & ~(LBM_FORCE_FIELD | LBM_FORCE_SPIN | LBM_FORCE_SPIN_PREV)) != 0 ||
        s.reserved != 0) {
        return false;
    }
    return (s.kind & LBM_FORCE_FIELD) == 0 || s.cell > 0.0;
}

// The k-omega SST model, with or without the shielding of DDES (turbulence.md 14.7): the value
// of lbm_comp_params::sa.
inline bool sst_model(int sa) { return sa == LBM_COMP_SST || sa == LBM_COMP_SST_DDES; }

inline int check_params(const lbm_comp_params* prm, const char* who) {
    if (!prm) return set_error(LBM_ERR_INVALID_ARG, "%s: params is null", who);
    if (prm->storage != LBM_STORAGE_FP64 && prm->storage != LBM_STORAGE_FX64 &&
        prm->storage != LBM_STORAGE_INT64) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: storage %d (the compressible kernels take fp64 or fx64 slots, or "
                         "the integer path)",
                         who, prm->storage);
    }
    if (prm->storage == LBM_STORAGE_FX64 && (prm->frac < 1 || prm->frac > 63)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: frac = %d outside 1..63", who, prm->frac);
    }
    if (!(prm->gamma >= 1.0) || !std::isfinite(prm->gamma)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: gamma = %g", who, prm->gamma);
    }
    // spec 2 and 3.3: the adiabatic bulk factor g_b = 1 - (3/2)(gamma - 1) divides the bulk
    // rate, so gamma must stay below 5/3 (computed as the reference computes g_b)
    if (!(1.0 - 1.5 * (prm->gamma - 1.0) > 0.0)) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: gamma = %g; the model needs gamma < 5/3 (g_b > 0, spec 3.3)", who,
                         prm->gamma);
    }
    if (prm->gamma == 1.0) {
        if (prm->pow_p != 0 || prm->pow_q != 0) {
            return set_error(LBM_ERR_INVALID_ARG, "%s: gamma = 1 needs pow_p = pow_q = 0", who);
        }
    } else if (prm->pow_p < 1 || prm->pow_p > 16 || prm->pow_q < 1 || prm->pow_q > 8 ||
               !(fabs((double)prm->pow_p / (double)prm->pow_q - (prm->gamma - 1.0)) < 1e-12)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: gamma - 1 = %g is not pow_p / pow_q = %d / %d",
                         who, prm->gamma - 1.0, prm->pow_p, prm->pow_q);
    }
    if (prm->visc < LBM_COMP_VISC_KINEMATIC || prm->visc > LBM_COMP_VISC_SUTHERLAND) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: viscosity law %d", who, prm->visc);
    }
    if (prm->defect < LBM_COMP_DEFECT_OFF || prm->defect > LBM_COMP_DEFECT_CHARACTERISTIC) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: defect scheme %d", who, prm->defect);
    }
    if (prm->energy != LBM_COMP_ENERGY_ENTROPY && prm->energy != LBM_COMP_ENERGY_TOTAL) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: energy scheme %d", who, prm->energy);
    }
    if (prm->flags & ~4095) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: unknown flags 0x%x", who, prm->flags);
    }
    if (!(prm->nu >= 0.0) || !(prm->r_zeta >= 0.0) || !(prm->omega2 >= 0.0) ||
        !(prm->sigma >= 0.0 && prm->sigma <= 1.0) || !(prm->c_wale >= 0.0) ||
        !(prm->prandtl > 0.0) || !(prm->prandtl_t > 0.0)) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: nu, r_zeta, omega2, c_wale >= 0, sigma in 0..1, Pr > 0 required",
                         who);
    }
    if (!force_ok(prm->force)) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: the body force (params->force, docs/spec/force.md 2.4) has a value "
                         "that is not finite, unknown kind bits 0x%x, or LBM_FORCE_FIELD "
                         "without a cell width",
                         who, prm->force.kind);
    }
    if (prm->visc == LBM_COMP_VISC_SUTHERLAND && !(prm->theta_ref > 0.0)) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: Sutherland theta_ref = %g", who,
                         prm->theta_ref);
    }
    // spec 17.2, 17.8: the integer path has 60 fractional bits, the total energy and the
    // collision of cubic_fd only
    if (prm->storage == LBM_STORAGE_INT64 &&
        (prm->frac != 60 || prm->energy != LBM_COMP_ENERGY_TOTAL || prm->gamma == 1.0 ||
         !(prm->flags & LBM_COMP_CUBIC_FD))) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: the integer path needs frac = 60, the total energy with gamma > 1 "
                         "and LBM_COMP_CUBIC_FD (frac %d, energy %d, gamma %g, flags 0x%x)",
                         who, prm->frac, prm->energy, prm->gamma, prm->flags);
    }
    // spec 17.7: A and nu~ are interpolated at the same departure point there, and nu~ takes the
    // factor of the level as a shift
    int power = 0;
    if (prm->storage == LBM_STORAGE_INT64 && prm->sa != LBM_COMP_SA_OFF &&
        (!(prm->flags & LBM_COMP_SECOND_ORDER) || !(prm->sa_scale >= 1.0) ||
         std::frexp(prm->sa_scale, &power) != 0.5)) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: the integer path with a turbulence model needs "
                         "LBM_COMP_SECOND_ORDER and a power of two as sa_scale (flags 0x%x, "
                         "sa_scale %g)",
                         who, prm->flags, prm->sa_scale);
    }
    // docs/spec/turbulence.md 14.8: the k-omega SST model reads the velocity gradient too
    if (sst_model(prm->sa)) {
        if (prm->reserved != 0 || !(prm->flags & LBM_COMP_USE_GRAD) || !(prm->sa_scale > 0.0) ||
            !std::isfinite(prm->sa_scale) || !(prm->sst_k >= 0.0) || !std::isfinite(prm->sst_k) ||
            !(prm->sst_omega > 0.0) || !std::isfinite(prm->sst_omega) || !(prm->sst_cd > 0.0) ||
            !std::isfinite(prm->sst_cd)) {
            return set_error(LBM_ERR_INVALID_ARG,
                             "%s: the k-omega SST model needs gradients, sa_scale > 0, sst_k >= 0, "
                             "sst_omega > 0 and sst_cd > 0 (flags 0x%x, sa_scale %g, sst_k %g, "
                             "sst_omega %g, sst_cd %g)",
                             who, prm->flags, prm->sa_scale, prm->sst_k, prm->sst_omega,
                             prm->sst_cd);
        }
    } else
    // docs/spec/turbulence.md 9.2: the Spalart-Allmaras model reads the velocity gradient
    if (prm->sa != LBM_COMP_SA_OFF) {
        if ((prm->sa != LBM_COMP_SA_RANS && prm->sa != LBM_COMP_SA_DDES) || prm->reserved != 0 ||
            !(prm->flags & LBM_COMP_USE_GRAD) || !(prm->sa_scale > 0.0) ||
            !std::isfinite(prm->sa_scale) || !(prm->sa_far >= 0.0) ||
            !std::isfinite(prm->sa_far)) {
            return set_error(LBM_ERR_INVALID_ARG,
                             "%s: the Spalart-Allmaras model needs sa = 1 or 2, gradients, "
                             "sa_scale > 0 and sa_far >= 0 (sa %d, flags 0x%x, sa_scale %g, "
                             "sa_far %g)",
                             who, prm->sa, prm->flags, prm->sa_scale, prm->sa_far);
        }
    } else if (prm->reserved != 0) {
        return set_error(LBM_ERR_INVALID_ARG, "%s: reserved = %d", who, prm->reserved);
    }
    // docs/spec/wall_column.md: the distance to the wall is the model's
    if (!(prm->sigma_dist >= 0.0) || !std::isfinite(prm->sigma_dist) ||
        (prm->sigma_dist > 0.0 && prm->sa == LBM_COMP_SA_OFF)) {
        return set_error(LBM_ERR_INVALID_ARG,
                         "%s: sigma_dist = %g (>= 0, above 0 only with the Spalart-Allmaras model)",
                         who, prm->sigma_dist);
    }
    return LBM_OK;
}

// The layout code of a view or level: LBM_COMP_LAYOUT_*.
inline bool layout_known(int32_t layout) {
    return layout == LBM_COMP_LAYOUT_TWO || layout == LBM_COMP_LAYOUT_AA_EVEN ||
           layout == LBM_COMP_LAYOUT_AA_ODD;
}

} // namespace comp
} // namespace lbm
