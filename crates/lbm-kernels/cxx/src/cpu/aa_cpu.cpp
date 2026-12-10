// CPU entry points of the one-buffer (AA pattern) step: the two phases on a patch range or a
// patch list, for a step of either parity. Everything numerical comes from step_aa.h and
// step_aa_int.h; this file only loops and checks arguments, as step_cpu.cpp does for the
// two-buffer step.
#include <type_traits>

#include "lbm/error.h"
#include "lbm/params.h"
#include "lbm/step_aa.h"
#include "lbm/step_aa_int.h"
#include "lbm_capi.h"

namespace {

using lbm::aa::PARITY_EVEN;
using lbm::aa::PARITY_ODD;

int check_aa_level(const lbm_level_view* lv, int32_t parity, uint64_t begin, uint64_t end,
                   const char* who) {
    if (!lv) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    if (!lv->f_src || !lv->m || !lv->flags || !lv->nbr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a level buffer is null", who);
    }
    if (lv->f_dst && lv->f_dst != lv->f_src) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: a one-buffer level has f_dst null or equal to f_src", who);
    }
    if (lv->n_wall > 0 && !lv->wall_u) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: wall table is null", who);
    }
    if (parity != PARITY_EVEN && parity != PARITY_ODD) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: parity %d is neither 0 nor 1", who,
                              parity);
    }
    if (begin > end || end > lv->n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: patch range [%llu, %llu) outside 0..%llu",
                              who, (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)lv->n_patches);
    }
    if (lv->kernels != LBM_KERNELS_SPECIALISED && lv->kernels != LBM_KERNELS_GENERIC &&
        lv->kernels != LBM_KERNELS_SGS_PASS && lv->kernels != LBM_KERNELS_SHARED) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown kernels %d", who, lv->kernels);
    }
    return LBM_OK;
}

int check_aa_list(const lbm_level_view* lv, const uint64_t* patches, uint64_t count,
                  const char* who) {
    if (count > 0 && !patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: patch list is null", who);
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (patches[i] >= lv->n_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: entry %llu is patch %llu, outside 0..%llu", who,
                                  (unsigned long long)i, (unsigned long long)patches[i],
                                  (unsigned long long)lv->n_patches);
        }
    }
    return LBM_OK;
}

// Whether phase (b) with these parameters runs the subgrid pass, which needs lv->nu_t.
bool aa_uses_sgs_pass(const lbm_level_view* lv, const lbm_params* params) {
    if (lv->kernels != LBM_KERNELS_SGS_PASS) return false;
    if (params->storage == LBM_STORAGE_INT64) {
        const lbm_int_consts& k = *params->int_consts;
        return k.wale && k.use_grad && k.check != LBM_CHECK_FULL;
    }
    return params->storage == LBM_STORAGE_FP64 && params->use_grad && params->c_wale > 0.0;
}

// The views of the kernels: f_src and f_dst both name the one buffer.
// ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
// with the wall-node bits, which both phases skip (wall_kernel.md section 7)
lbm::LevelView aa_view_of(const lbm_level_view* lv) {
    return lbm::LevelView{lv->f_src,     const_cast<void*>(lv->f_src), lv->m,      lv->flags,
                          lv->nbr,       lv->wall_u,                   lv->nu_t,   lv->wall_mask,
                          lv->origin};
}

lbm::ik::View aa_int_view_of(const lbm_level_view* lv) {
    int64_t* f = static_cast<int64_t*>(const_cast<void*>(lv->f_src));
    return lbm::ik::View{f,          f,       reinterpret_cast<int64_t*>(lv->m), lv->flags,
                         lv->nbr,    lv->wall_u, lv->nu_t,                       lv->wall_mask,
                         lv->origin};
}
// ==================== wall nodes: end

// Whether patch p runs the interior copies: the mask is given and the generic copy is not
// asked for.
bool aa_interior(const lbm_level_view* level, lbm::patch_t p) {
    return level->kernels != LBM_KERNELS_GENERIC && level->interior && level->interior[p];
}

// ------------------------------------------------------------------ integer phases

template <int CHECK, int PARITY>
uint32_t aa_int_macro_patches(const lbm_level_view* level, const lbm::ik::View& v,
                              const lbm_int_consts& k, const uint64_t* patches, uint64_t begin,
                              uint64_t count) {
    uint32_t flags = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        if (aa_interior(level, p)) {
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
                flags |= lbm::aa::ik::macro_cell<CHECK, PARITY, lbm::CELLS_INTERIOR>(v, k, p, c);
            }
        } else {
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
                flags |= lbm::aa::ik::macro_cell<CHECK, PARITY, lbm::CELLS_ANY>(v, k, p, c);
            }
        }
    }
    return flags;
}

template <int CHECK, int PARITY, int CELLS, int GRAD>
uint32_t aa_int_collide_patch(const lbm::ik::View& v, const lbm_int_consts& k, lbm::patch_t p) {
    uint32_t flags = 0;
    for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
        flags |= lbm::aa::ik::collide_push_cell<CHECK, PARITY, CELLS, GRAD>(v, k, p, c);
    }
    return flags;
}

// Phase (b) in the gradient variant GRAD: the interior copy for interior patches, after the
// subgrid pass of the patch with GRAD_WALE_STORED.
template <int CHECK, int PARITY, int GRAD>
uint32_t aa_int_collide_patches(const lbm_level_view* level, const lbm::ik::View& v,
                                const lbm_int_consts& k, const uint64_t* patches, uint64_t begin,
                                uint64_t count) {
    uint32_t flags = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        if constexpr (GRAD == lbm::GRAD_WALE_STORED) {
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) lbm::ik::sgs_cell(v, k, p, c);
        }
        flags |= aa_interior(level, p)
                     ? aa_int_collide_patch<CHECK, PARITY, lbm::CELLS_INTERIOR, GRAD>(v, k, p)
                     : aa_int_collide_patch<CHECK, PARITY, lbm::CELLS_ANY, GRAD>(v, k, p);
    }
    return flags;
}

template <int CHECK, int PARITY>
uint32_t aa_int_phase(const lbm_level_view* level, const lbm::ik::View& v, const lbm_int_consts& k,
                      bool collide, const uint64_t* patches, uint64_t begin, uint64_t count) {
    if (!collide) return aa_int_macro_patches<CHECK, PARITY>(level, v, k, patches, begin, count);
    if constexpr (CHECK != LBM_CHECK_FULL) {
        if (level->kernels != LBM_KERNELS_GENERIC) {
            const bool has_grad = k.use_grad != 0;
            const bool wale = has_grad && k.wale != 0;
            switch (lbm::grad_variant(has_grad, wale, level->kernels == LBM_KERNELS_SGS_PASS)) {
            case lbm::GRAD_NONE:
                return aa_int_collide_patches<CHECK, PARITY, lbm::GRAD_NONE>(level, v, k, patches,
                                                                             begin, count);
            case lbm::GRAD_PLAIN:
                return aa_int_collide_patches<CHECK, PARITY, lbm::GRAD_PLAIN>(level, v, k, patches,
                                                                              begin, count);
            case lbm::GRAD_WALE:
                return aa_int_collide_patches<CHECK, PARITY, lbm::GRAD_WALE>(level, v, k, patches,
                                                                             begin, count);
            default:
                return aa_int_collide_patches<CHECK, PARITY, lbm::GRAD_WALE_STORED>(
                    level, v, k, patches, begin, count);
            }
        }
    }
    uint32_t flags = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        flags |= aa_int_collide_patch<CHECK, PARITY, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>(v, k, p);
    }
    return flags;
}

template <int PARITY>
uint32_t aa_int_phase_checked(const lbm_level_view* level, const lbm::ik::View& v,
                              const lbm_int_consts& k, bool collide, const uint64_t* patches,
                              uint64_t begin, uint64_t count) {
    switch (k.check) {
    case LBM_CHECK_NONE:
        return aa_int_phase<LBM_CHECK_NONE, PARITY>(level, v, k, collide, patches, begin, count);
    case LBM_CHECK_RANGE:
        return aa_int_phase<LBM_CHECK_RANGE, PARITY>(level, v, k, collide, patches, begin, count);
    default:
        return aa_int_phase<LBM_CHECK_FULL, PARITY>(level, v, k, collide, patches, begin, count);
    }
}

// ------------------------------------------------------------------ fp64 phases

template <int PARITY, class S>
void aa_macro_patches(const lbm_level_view* level, const lbm::LevelView& lv, const S& st,
                      const lbm::Params& prm, const uint64_t* patches, uint64_t begin,
                      uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        if (aa_interior(level, p)) {
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
                lbm::aa::macro_cell<PARITY, lbm::CELLS_INTERIOR>(lv, st, prm, p, c);
            }
        } else {
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
                lbm::aa::macro_cell<PARITY, lbm::CELLS_ANY>(lv, st, prm, p, c);
            }
        }
    }
}

template <int PARITY, int CELLS, int GRAD, class S>
void aa_collide_patch(const lbm::LevelView& lv, const S& st, const lbm::Params& prm, lbm::patch_t p) {
    for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
        lbm::aa::collide_push_cell<PARITY, CELLS, GRAD>(lv, st, prm, p, c);
    }
}

template <int PARITY, int GRAD, class S>
void aa_collide_patches_v(const lbm_level_view* level, const lbm::LevelView& lv, const S& st,
                          const lbm::Params& prm, const uint64_t* patches, uint64_t begin,
                          uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        if constexpr (GRAD == lbm::GRAD_WALE_STORED) {
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) lbm::sgs_cell(lv, prm, p, c);
        }
        if (aa_interior(level, p)) {
            aa_collide_patch<PARITY, lbm::CELLS_INTERIOR, GRAD>(lv, st, prm, p);
        } else {
            aa_collide_patch<PARITY, lbm::CELLS_ANY, GRAD>(lv, st, prm, p);
        }
    }
}

// fp64 phase (b): the specialised copies for fp64 slots, the generic one otherwise (as the
// two-buffer step).
template <int PARITY, class S>
void aa_collide_patches(const lbm_level_view* level, const lbm::LevelView& lv, const S& st,
                        const lbm::Params& prm, const uint64_t* patches, uint64_t begin,
                        uint64_t count) {
    if constexpr (std::is_same_v<S, lbm::StorageFp64>) {
        if (level->kernels != LBM_KERNELS_GENERIC) {
            const bool has_grad = prm.use_grad != 0;
            const bool wale = has_grad && prm.c_wale > 0.0;
            switch (lbm::grad_variant(has_grad, wale, level->kernels == LBM_KERNELS_SGS_PASS)) {
            case lbm::GRAD_NONE:
                return aa_collide_patches_v<PARITY, lbm::GRAD_NONE>(level, lv, st, prm, patches,
                                                                    begin, count);
            case lbm::GRAD_PLAIN:
                return aa_collide_patches_v<PARITY, lbm::GRAD_PLAIN>(level, lv, st, prm, patches,
                                                                     begin, count);
            case lbm::GRAD_WALE:
                return aa_collide_patches_v<PARITY, lbm::GRAD_WALE>(level, lv, st, prm, patches,
                                                                    begin, count);
            default:
                return aa_collide_patches_v<PARITY, lbm::GRAD_WALE_STORED>(level, lv, st, prm,
                                                                           patches, begin, count);
            }
        }
    }
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        aa_collide_patch<PARITY, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>(lv, st, prm, p);
    }
}

template <int PARITY, class S>
void aa_fp_phase(const lbm_level_view* level, const S& st, const lbm::Params& prm, bool collide,
                 const uint64_t* patches, uint64_t begin, uint64_t count) {
    const lbm::LevelView lv = aa_view_of(level);
    if (collide) {
        aa_collide_patches<PARITY>(level, lv, st, prm, patches, begin, count);
    } else {
        aa_macro_patches<PARITY>(level, lv, st, prm, patches, begin, count);
    }
}

template <int PARITY>
void aa_run_parity(const lbm_level_view* level, const lbm_params* params, const lbm::Params& prm,
                   bool collide, const uint64_t* patches, uint64_t begin, uint64_t count) {
    if (params->storage == LBM_STORAGE_INT64) {
        const uint32_t flags = aa_int_phase_checked<PARITY>(level, aa_int_view_of(level),
                                                            *params->int_consts, collide, patches,
                                                            begin, count);
        if (params->overflow) *params->overflow |= flags;
    } else if (params->storage == LBM_STORAGE_FX64) {
        aa_fp_phase<PARITY>(level, lbm::StorageFx64(params->frac), prm, collide, patches, begin,
                            count);
    } else {
        aa_fp_phase<PARITY>(level, lbm::StorageFp64(), prm, collide, patches, begin, count);
    }
}

// One phase on patches[0..end) when `list`, else on [begin, end).
int aa_run(const lbm_level_view* level, const lbm_params* params, int32_t parity, bool collide,
           bool list, const uint64_t* patches, uint64_t begin, uint64_t end, const char* who) {
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = lbm::check_origin(params, level ? level->origin : nullptr, who)) return rc;
    if (list) {
        if (int rc = check_aa_level(level, parity, 0, 0, who)) return rc;
        if (int rc = check_aa_list(level, patches, end, who)) return rc;
    } else {
        if (int rc = check_aa_level(level, parity, begin, end, who)) return rc;
    }
    if (collide && aa_uses_sgs_pass(level, params) && !level->nu_t) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: LBM_KERNELS_SGS_PASS with the subgrid model needs nu_t", who);
    }
    const uint64_t count = list ? end : end - begin;
    if (count == 0) return LBM_OK;
    const uint64_t* set = list ? patches : nullptr;
    if (parity == PARITY_EVEN) {
        aa_run_parity<PARITY_EVEN>(level, params, prm, collide, set, begin, count);
    } else {
        aa_run_parity<PARITY_ODD>(level, params, prm, collide, set, begin, count);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_cpu_aa_macro(const lbm_level_view* level, const lbm_params* params,
                                    int32_t parity, uint64_t patch_begin, uint64_t patch_end) {
    return aa_run(level, params, parity, false, false, nullptr, patch_begin, patch_end,
                  "lbm_cpu_aa_macro");
}

extern "C" int32_t lbm_cpu_aa_collide_push(const lbm_level_view* level, const lbm_params* params,
                                           int32_t parity, uint64_t patch_begin,
                                           uint64_t patch_end) {
    return aa_run(level, params, parity, true, false, nullptr, patch_begin, patch_end,
                  "lbm_cpu_aa_collide_push");
}

extern "C" int32_t lbm_cpu_aa_macro_list(const lbm_level_view* level, const lbm_params* params,
                                         int32_t parity, const uint64_t* patches,
                                         uint64_t count) {
    return aa_run(level, params, parity, false, true, patches, 0, count, "lbm_cpu_aa_macro_list");
}

extern "C" int32_t lbm_cpu_aa_collide_push_list(const lbm_level_view* level,
                                                const lbm_params* params, int32_t parity,
                                                const uint64_t* patches, uint64_t count) {
    return aa_run(level, params, parity, true, true, patches, 0, count,
                  "lbm_cpu_aa_collide_push_list");
}
