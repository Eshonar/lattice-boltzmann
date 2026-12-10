// CPU entry points of the coupling of refinement levels: argument checks and loops. The
// numerics are in lbm/coupling.h, shared with the GPU build.
#include "lbm/coupling.h"
#include "lbm/error.h"
#include "lbm/params.h"
#include "lbm_coupling.h"

namespace {

int fp_storage(const lbm_params* p, const char* who) {
    if (p->storage == LBM_STORAGE_INT64) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: integer arithmetic is not supported by the level coupling yet",
                              who);
    }
    return LBM_OK;
}

int check_prolong(const lbm_prolong_args* a, const lbm_params* prm, lbm::Params& out,
                  uint64_t begin, uint64_t end) {
    const char* who = "lbm_cpu_prolong";
    if (!a) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: args is null", who);
    if (int rc = lbm::params_from_c(prm, out, who)) return rc;
    if (int rc = fp_storage(prm, who)) return rc;
    if (!a->coarse_m || !a->coarse_flags || !a->coarse_nbr || !a->fine_f || !a->fine_flags ||
        (a->n_ghost > 0 && (!a->ghost_src || !a->ghost_octant))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a buffer is null", who);
    }
    if ((uint64_t)a->ghost_first + a->n_ghost > a->fine_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: ghosts [%llu, +%llu) outside %llu fine patches", who,
                              (unsigned long long)a->ghost_first, (unsigned long long)a->n_ghost,
                              (unsigned long long)a->fine_patches);
    }
    if (begin > end || end > a->n_ghost) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu) outside 0..%llu", who,
                              (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)a->n_ghost);
    }
    for (uint64_t i = begin; i < end; ++i) {
        if (a->ghost_src[i] < 0 || (uint64_t)a->ghost_src[i] >= a->coarse_patches ||
            a->ghost_octant[i] > 7) {
            return lbm::set_error(LBM_ERR_INVALID_ARG,
                                  "%s: ghost %llu has source %lld, octant %u (%llu coarse patches)",
                                  who, (unsigned long long)i, (long long)a->ghost_src[i],
                                  (unsigned)a->ghost_octant[i],
                                  (unsigned long long)a->coarse_patches);
        }
    }
    return LBM_OK;
}

int check_restrict(const lbm_restrict_args* a, const lbm_params* fine, const lbm_params* coarse,
                   lbm::Params& f, lbm::Params& c, uint64_t begin, uint64_t end) {
    const char* who = "lbm_cpu_restrict";
    if (!a) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: args is null", who);
    if (int rc = lbm::params_from_c(fine, f, who)) return rc;
    if (int rc = lbm::params_from_c(coarse, c, who)) return rc;
    if (int rc = fp_storage(fine, who)) return rc;
    if (int rc = fp_storage(coarse, who)) return rc;
    if (fine->storage != coarse->storage || fine->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (!a->fine_f || !a->fine_flags || !a->coarse_f || !a->coarse_flags ||
        (a->n_covered > 0 && !a->children)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a buffer is null", who);
    }
    if ((uint64_t)a->covered_first + a->n_covered > a->coarse_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: covered [%llu, +%llu) outside %llu coarse patches", who,
                              (unsigned long long)a->covered_first,
                              (unsigned long long)a->n_covered,
                              (unsigned long long)a->coarse_patches);
    }
    if (begin > end || end > a->n_covered) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu) outside 0..%llu", who,
                              (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)a->n_covered);
    }
    for (uint64_t i = begin; i < end; ++i) {
        for (int k = 0; k < 8; ++k) {
            const lbm::patch_t ch = a->children[(size_t)i * 8 + k];
            if (ch < -1 || (ch >= 0 && (uint64_t)ch >= a->fine_patches)) {
                return lbm::set_error(LBM_ERR_INVALID_ARG,
                                      "%s: child %d of covered %llu is %lld (%llu fine patches)",
                                      who, k, (unsigned long long)i, (long long)ch,
                                      (unsigned long long)a->fine_patches);
            }
        }
    }
    return LBM_OK;
}

template <class S>
uint64_t prolong_range(const lbm::ProlongView& v, const S& st, const lbm::Params& prm,
                       const lbm::Params& coarse, uint64_t begin, uint64_t end) {
    uint64_t fallback = 0;
    for (uint64_t i = begin; i < end; ++i) {
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            if (!lbm::prolong_cell(v, st, prm, coarse, i, c)) ++fallback;
        }
    }
    return fallback;
}

// A force with LBM_FORCE_FIELD reads the cell centres from the patch origins.
int check_origin(const int32_t* origin, const lbm_params* p, const char* what, const char* who) {
    if ((p->force.kind & LBM_FORCE_FIELD) != 0 && origin == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the force depends on the position and the %s has no patch origins",
                              who, what);
    }
    return LBM_OK;
}

template <class S>
void restrict_range(const lbm::RestrictView& v, const S& st, const lbm::Params& fine,
                    const lbm::Params& coarse, uint64_t begin, uint64_t end) {
    for (uint64_t i = begin; i < end; ++i) {
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::restrict_cell(v, st, fine, coarse, i, c);
        }
    }
}

} // namespace

extern "C" int32_t lbm_cpu_prolong(const lbm_prolong_args* args, const lbm_params* fine_params,
                                   const lbm_params* coarse_params, uint64_t begin, uint64_t end,
                                   uint64_t* out_fallback) {
    const char* who = "lbm_cpu_prolong";
    lbm::Params prm{}, coarse{};
    if (int rc = check_prolong(args, fine_params, prm, begin, end)) return rc;
    if (int rc = lbm::params_from_c(coarse_params, coarse, who)) return rc;
    if (int rc = check_origin(args->fine_origin, fine_params, "fine level", who)) return rc;
    if (int rc = check_origin(args->fine_origin, coarse_params, "fine level", who)) return rc;
    const lbm::ProlongView v{args->coarse_m,     args->coarse_flags, args->coarse_nbr,
                             args->fine_f,       args->fine_flags,   args->ghost_src,
                             args->ghost_octant, args->ghost_first,  args->fine_origin};
    uint64_t fallback;
    if (fine_params->storage == LBM_STORAGE_FX64) {
        fallback = prolong_range(v, lbm::StorageFx64(fine_params->frac), prm, coarse, begin, end);
    } else {
        fallback = prolong_range(v, lbm::StorageFp64{}, prm, coarse, begin, end);
    }
    if (out_fallback) *out_fallback = fallback;
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_restrict(const lbm_restrict_args* args, const lbm_params* fine_params,
                                    const lbm_params* coarse_params, uint64_t begin,
                                    uint64_t end) {
    const char* who = "lbm_cpu_restrict";
    lbm::Params f{}, c{};
    if (int rc = check_restrict(args, fine_params, coarse_params, f, c, begin, end)) return rc;
    if (int rc = check_origin(args->fine_origin, fine_params, "fine level", who)) return rc;
    if (int rc = check_origin(args->coarse_origin, coarse_params, "coarse level", who)) return rc;
    const lbm::RestrictView v{args->fine_f,       args->fine_flags, args->coarse_f,
                              args->coarse_flags, args->children,   args->covered_first,
                              args->fine_origin,  args->coarse_origin};
    if (fine_params->storage == LBM_STORAGE_FX64) {
        restrict_range(v, lbm::StorageFx64(fine_params->frac), f, c, begin, end);
    } else {
        restrict_range(v, lbm::StorageFp64{}, f, c, begin, end);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_rebuild_cell(const lbm_params* params, double drho,
                                        const double* u, const double* w, const double* grad,
                                        const double* grho, double* out_df) {
    lbm::Params prm{};
    if (int rc = lbm::params_from_c(params, prm, "lbm_cpu_rebuild_cell")) return rc;
    if (!u || !grad || !grho || !out_df) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_rebuild_cell: a pointer is null");
    }
    if (w) {
        lbm::reconstruct_about(drho, u, w, grad, grho, prm, out_df);
        return LBM_OK;
    }
    if (int rc = check_origin(nullptr, params, "cell", "lbm_cpu_rebuild_cell")) return rc;
    lbm::reconstruct_cell(drho, u, grad, grho, prm, out_df);
    return LBM_OK;
}

// ------------------------------------------------------------ flux correction (refluxing)

#include "lbm/reflux.h"

static_assert(LBM_REFLUX_K == lbm::REFLUX_K, "reflux accumulator count");

namespace {

int check_reflux(const lbm_reflux_args* a, const lbm_params* prm, uint64_t begin, uint64_t end,
                 const char* who) {
    if (!a || !prm) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    lbm::Params p{};
    if (int rc = lbm::params_from_c(prm, p, who)) return rc;
    if (int rc = fp_storage(prm, who)) return rc;
    if (!a->coarse_f || !a->coarse_flags || !a->coarse_nbr || !a->fine_f || !a->fine_flags ||
        !a->fine_nbr || (a->n_reflux > 0 && (!a->patches || !a->children || !a->acc))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a buffer is null", who);
    }
    if (a->covered_begin > a->covered_end || a->covered_end > a->coarse_patches ||
        a->real_begin > a->real_end || a->real_end > a->fine_patches ||
        a->ghost_begin > a->ghost_end || a->ghost_end > a->fine_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: covered [%llu, %llu) of %llu, real [%llu, %llu) and ghost "
                              "[%llu, %llu) of %llu",
                              who, (unsigned long long)a->covered_begin,
                              (unsigned long long)a->covered_end,
                              (unsigned long long)a->coarse_patches,
                              (unsigned long long)a->real_begin, (unsigned long long)a->real_end,
                              (unsigned long long)a->ghost_begin,
                              (unsigned long long)a->ghost_end,
                              (unsigned long long)a->fine_patches);
    }
    if (begin > end || end > a->n_reflux) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu) outside 0..%llu", who,
                              (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)a->n_reflux);
    }
    for (uint64_t i = begin; i < end; ++i) {
        const lbm::patch_t p = a->patches[i];
        if (p < 0 || (uint64_t)p >= a->coarse_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: interface patch %llu is %lld (%llu patches)", who,
                                  (unsigned long long)i, (long long)p,
                                  (unsigned long long)a->coarse_patches);
        }
        for (int k = 0; k < 8; ++k) {
            const lbm::patch_t ch = a->children[(size_t)i * 8 + k];
            if (ch >= 0 && ((uint64_t)ch < a->ghost_begin || (uint64_t)ch >= a->ghost_end)) {
                return lbm::set_error(LBM_ERR_INVALID_ARG,
                                      "%s: child %d of interface patch %llu is %lld, not a ghost "
                                      "patch [%llu, %llu)",
                                      who, k, (unsigned long long)i, (long long)ch,
                                      (unsigned long long)a->ghost_begin,
                                      (unsigned long long)a->ghost_end);
            }
            if (ch < -1) {
                return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: child %d of interface patch %llu is %lld", who, k,
                                      (unsigned long long)i, (long long)ch);
            }
        }
    }
    return LBM_OK;
}

lbm::RefluxView reflux_view(const lbm_reflux_args* a) {
    return lbm::RefluxView{a->coarse_f,    a->coarse_flags,  a->coarse_nbr, a->covered_begin,
                           a->covered_end, a->fine_f,        a->fine_flags, a->fine_nbr,
                           a->real_begin,  a->real_end,      a->ghost_begin, a->ghost_end,
                           a->patches,     a->children,      a->acc};
}

enum class RefluxPass { Coarse, Fine, Apply };

template <class S>
void reflux_range(const lbm::RefluxView& v, const S& st, RefluxPass pass, int arg, uint64_t begin,
                  uint64_t end) {
    for (uint64_t i = begin; i < end; ++i) {
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            switch (pass) {
            case RefluxPass::Coarse: lbm::reflux_coarse_cell(v, st, i, c); break;
            case RefluxPass::Fine: lbm::reflux_fine_cell(v, st, arg, i, c); break;
            case RefluxPass::Apply: lbm::reflux_apply_cell(v, st, arg, i, c); break;
            }
        }
    }
}

int run_reflux(const lbm_reflux_args* args, const lbm_params* params, RefluxPass pass, int arg,
               uint64_t begin, uint64_t end, const char* who) {
    if (int rc = check_reflux(args, params, begin, end, who)) return rc;
    const lbm::RefluxView v = reflux_view(args);
    if (params->storage == LBM_STORAGE_FX64) {
        reflux_range(v, lbm::StorageFx64(params->frac), pass, arg, begin, end);
    } else {
        reflux_range(v, lbm::StorageFp64{}, pass, arg, begin, end);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_cpu_reflux_coarse(const lbm_reflux_args* args, const lbm_params* params,
                                         uint64_t begin, uint64_t end) {
    return run_reflux(args, params, RefluxPass::Coarse, 0, begin, end, "lbm_cpu_reflux_coarse");
}

extern "C" int32_t lbm_cpu_reflux_fine(const lbm_reflux_args* args, const lbm_params* params,
                                       int32_t sub, uint64_t begin, uint64_t end) {
    if (sub != 0 && sub != 1) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_reflux_fine: sub step %d", sub);
    }
    return run_reflux(args, params, RefluxPass::Fine, sub, begin, end, "lbm_cpu_reflux_fine");
}

extern "C" int32_t lbm_cpu_reflux_apply(const lbm_reflux_args* args, const lbm_params* params,
                                        int32_t momentum, uint64_t begin, uint64_t end) {
    return run_reflux(args, params, RefluxPass::Apply, momentum != 0 ? 1 : 0, begin, end,
                      "lbm_cpu_reflux_apply");
}
