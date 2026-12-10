// CPU entry points: the two phases of a step on a patch range, the single-cell operators,
// storage conversion and the lattice tables. Everything numerical comes from the shared
// headers; this file only loops and checks arguments.
#include <cstring>
#include <type_traits>

#include "lbm/error.h"
#include "lbm/params.h"
#include "lbm/step.h"
#include "lbm/step_int.h"
#include "lbm_capi.h"

namespace {

int check_level(const lbm_level_view* lv, uint64_t begin, uint64_t end, const char* who) {
    if (!lv) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    if (!lv->f_src || !lv->f_dst || !lv->m || !lv->flags || !lv->nbr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a level buffer is null", who);
    }
    if (lv->n_wall > 0 && !lv->wall_u) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: wall table is null", who);
    }
    if (lv->f_src == lv->f_dst) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: f_src and f_dst are the same buffer", who);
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

// Whether phase (b) with these parameters runs the subgrid pass, which needs lv->nu_t.
bool uses_sgs_pass(const lbm_level_view* lv, const lbm_params* params) {
    if (lv->kernels != LBM_KERNELS_SGS_PASS) return false;
    if (params->storage == LBM_STORAGE_INT64) {
        const lbm_int_consts& k = *params->int_consts;
        return k.wale && k.use_grad && k.check != LBM_CHECK_FULL;
    }
    return params->storage == LBM_STORAGE_FP64 && params->use_grad && params->c_wale > 0.0;
}

int check_sgs(const lbm_level_view* lv, const lbm_params* params, const char* who) {
    if (uses_sgs_pass(lv, params) && !lv->nu_t) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: LBM_KERNELS_SGS_PASS with the subgrid model needs nu_t", who);
    }
    return LBM_OK;
}

lbm::LevelView view_of(const lbm_level_view* lv) {
    return lbm::LevelView{lv->f_src, lv->f_dst,  lv->m,         lv->flags, lv->nbr,
                          lv->wall_u, lv->nu_t, lv->wall_mask, lv->origin};
}

lbm::ik::View int_view_of(const lbm_level_view* lv) {
    return lbm::ik::View{static_cast<const int64_t*>(lv->f_src),
                         static_cast<int64_t*>(lv->f_dst),
                         reinterpret_cast<int64_t*>(lv->m),
                         lv->flags,
                         lv->nbr,
                         lv->wall_u,
                         lv->nu_t,
                         // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3)
                         lv->wall_mask,
                         // ==================== wall nodes: end
                         lv->origin};
}

bool is_interior(const lbm_level_view* level, lbm::patch_t p) {
    return level->interior && level->interior[p];
}

// ------------------------------------------------------------------ integer phases

template <int CHECK, int CELLS, int GRAD>
uint32_t int_collide_patch(const lbm::ik::View& v, const lbm_int_consts& k, lbm::patch_t p) {
    uint32_t flags = 0;
    for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
        flags |= lbm::ik::collide_push_cell_v<CHECK, CELLS, GRAD>(v, k, p, c);
    }
    return flags;
}

// Phase (b) in the gradient variant GRAD on patches[0..count), or on the range
// [begin, begin + count) when `patches` is null: the interior copy for interior patches,
// after the subgrid pass of the patch with GRAD_WALE_STORED.
template <int CHECK, int GRAD>
uint32_t int_collide_patches(const lbm_level_view* level, const lbm::ik::View& v,
                             const lbm_int_consts& k, const uint64_t* patches, uint64_t begin,
                             uint64_t count) {
    uint32_t flags = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        if constexpr (GRAD == lbm::GRAD_WALE_STORED) {
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) lbm::ik::sgs_cell(v, k, p, c);
        }
        flags |= is_interior(level, p) ? int_collide_patch<CHECK, lbm::CELLS_INTERIOR, GRAD>(v, k, p)
                                       : int_collide_patch<CHECK, lbm::CELLS_ANY, GRAD>(v, k, p);
    }
    return flags;
}

template <int CHECK>
uint32_t int_phase(const lbm_level_view* level, const lbm::ik::View& v, const lbm_int_consts& k,
                   bool collide, const uint64_t* patches, uint64_t begin, uint64_t count) {
    uint32_t flags = 0;
    if (!collide) {
        for (uint64_t i = 0; i < count; ++i) {
            const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
                flags |= lbm::ik::macro_cell<CHECK>(v, k, p, c);
            }
        }
        return flags;
    }
    if constexpr (CHECK != LBM_CHECK_FULL) {
        if (level->kernels != LBM_KERNELS_GENERIC) {
            const bool has_grad = k.use_grad != 0;
            const bool wale = has_grad && k.wale != 0;
            switch (lbm::grad_variant(has_grad, wale, level->kernels == LBM_KERNELS_SGS_PASS)) {
            case lbm::GRAD_NONE:
                return int_collide_patches<CHECK, lbm::GRAD_NONE>(level, v, k, patches, begin, count);
            case lbm::GRAD_PLAIN:
                return int_collide_patches<CHECK, lbm::GRAD_PLAIN>(level, v, k, patches, begin,
                                                                   count);
            case lbm::GRAD_WALE:
                return int_collide_patches<CHECK, lbm::GRAD_WALE>(level, v, k, patches, begin, count);
            default:
                return int_collide_patches<CHECK, lbm::GRAD_WALE_STORED>(level, v, k, patches, begin,
                                                                         count);
            }
        }
    }
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        flags |= int_collide_patch<CHECK, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>(v, k, p);
    }
    return flags;
}

void run_int_phase(const lbm_level_view* level, const lbm_params* params, bool collide,
                   const uint64_t* patches, uint64_t begin, uint64_t count) {
    const lbm::ik::View v = int_view_of(level);
    const lbm_int_consts& k = *params->int_consts;
    uint32_t flags = 0;
    switch (k.check) {
    case LBM_CHECK_NONE:
        flags = int_phase<LBM_CHECK_NONE>(level, v, k, collide, patches, begin, count);
        break;
    case LBM_CHECK_RANGE:
        flags = int_phase<LBM_CHECK_RANGE>(level, v, k, collide, patches, begin, count);
        break;
    default:
        flags = int_phase<LBM_CHECK_FULL>(level, v, k, collide, patches, begin, count);
        break;
    }
    if (params->overflow) *params->overflow |= flags;
}

// ------------------------------------------------------------------ fp64 phases

template <class S>
void macro_patches(const lbm::LevelView& lv, const S& st, const lbm::Params& prm,
                   const uint64_t* patches, uint64_t begin, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) lbm::macro_cell(lv, st, prm, p, c);
    }
}

template <int CELLS, int GRAD, class S>
void collide_patch(const lbm::LevelView& lv, const S& st, const lbm::Params& prm, lbm::patch_t p) {
    for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
        lbm::collide_push_cell_v<CELLS, GRAD>(lv, st, prm, p, c);
    }
}

// fp64 phase (b) in the gradient variant GRAD, as int_collide_patches().
template <int GRAD, class S>
void collide_patches_v(const lbm_level_view* level, const lbm::LevelView& lv, const S& st,
                       const lbm::Params& prm, const uint64_t* patches, uint64_t begin,
                       uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        if constexpr (GRAD == lbm::GRAD_WALE_STORED) {
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) lbm::sgs_cell(lv, prm, p, c);
        }
        if (is_interior(level, p)) {
            collide_patch<lbm::CELLS_INTERIOR, GRAD>(lv, st, prm, p);
        } else {
            collide_patch<lbm::CELLS_ANY, GRAD>(lv, st, prm, p);
        }
    }
}

// fp64 phase (b): the specialised copies for fp64 slots, the generic one otherwise.
template <class S>
void collide_patches(const lbm_level_view* level, const lbm::LevelView& lv, const S& st,
                     const lbm::Params& prm, const uint64_t* patches, uint64_t begin,
                     uint64_t count) {
    if constexpr (std::is_same_v<S, lbm::StorageFp64>) {
        if (level->kernels != LBM_KERNELS_GENERIC) {
            const bool has_grad = prm.use_grad != 0;
            const bool wale = has_grad && prm.c_wale > 0.0;
            switch (lbm::grad_variant(has_grad, wale, level->kernels == LBM_KERNELS_SGS_PASS)) {
            case lbm::GRAD_NONE:
                return collide_patches_v<lbm::GRAD_NONE>(level, lv, st, prm, patches, begin, count);
            case lbm::GRAD_PLAIN:
                return collide_patches_v<lbm::GRAD_PLAIN>(level, lv, st, prm, patches, begin, count);
            case lbm::GRAD_WALE:
                return collide_patches_v<lbm::GRAD_WALE>(level, lv, st, prm, patches, begin, count);
            default:
                return collide_patches_v<lbm::GRAD_WALE_STORED>(level, lv, st, prm, patches, begin,
                                                                count);
            }
        }
    }
    for (uint64_t i = 0; i < count; ++i) {
        const lbm::patch_t p = (lbm::patch_t)(patches ? patches[i] : begin + i);
        collide_patch<lbm::CELLS_ANY, lbm::GRAD_RUNTIME>(lv, st, prm, p);
    }
}

// One phase on patches[0..count), or on [begin, begin + count) when `patches` is null.
void run_phase(const lbm_level_view* level, const lbm_params* params, const lbm::Params& prm,
               bool collide, const uint64_t* patches, uint64_t begin, uint64_t count) {
    if (params->storage == LBM_STORAGE_INT64) {
        run_int_phase(level, params, collide, patches, begin, count);
        return;
    }
    const lbm::LevelView lv = view_of(level);
    if (params->storage == LBM_STORAGE_FX64) {
        const lbm::StorageFx64 st(params->frac);
        if (collide) {
            collide_patches(level, lv, st, prm, patches, begin, count);
        } else {
            macro_patches(lv, st, prm, patches, begin, count);
        }
    } else {
        const lbm::StorageFp64 st;
        if (collide) {
            collide_patches(level, lv, st, prm, patches, begin, count);
        } else {
            macro_patches(lv, st, prm, patches, begin, count);
        }
    }
}

} // namespace

extern "C" int32_t lbm_cpu_interior_mask(const lbm_level_view* level, uint8_t* out,
                                         uint64_t patch_begin, uint64_t patch_end) {
    const char* who = "lbm_cpu_interior_mask";
    if (!level || !level->flags || !level->nbr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level or its flags or nbr is null", who);
    }
    if (patch_begin > patch_end || patch_end > level->n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: patch range [%llu, %llu) outside 0..%llu",
                              who, (unsigned long long)patch_begin,
                              (unsigned long long)patch_end,
                              (unsigned long long)level->n_patches);
    }
    if (patch_end > patch_begin && !out) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    }
    for (uint64_t p = patch_begin; p < patch_end; ++p) {
        out[p - patch_begin] = lbm::patch_interior(level->flags, level->nbr, p) ? 1 : 0;
    }
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_macro(const lbm_level_view* level, const lbm_params* params,
                                 uint64_t patch_begin, uint64_t patch_end) {
    const char* who = "lbm_cpu_macro";
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = check_level(level, patch_begin, patch_end, who)) return rc;
    if (int rc = lbm::check_origin(params, level->origin, who)) return rc;
    run_phase(level, params, prm, false, nullptr, patch_begin, patch_end - patch_begin);
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_collide_push(const lbm_level_view* level, const lbm_params* params,
                                        uint64_t patch_begin, uint64_t patch_end) {
    const char* who = "lbm_cpu_collide_push";
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = check_level(level, patch_begin, patch_end, who)) return rc;
    if (int rc = lbm::check_origin(params, level->origin, who)) return rc;
    if (int rc = check_sgs(level, params, who)) return rc;
    run_phase(level, params, prm, true, nullptr, patch_begin, patch_end - patch_begin);
    return LBM_OK;
}

namespace {

int check_list(const lbm_level_view* lv, const uint64_t* patches, uint64_t count,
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

} // namespace

extern "C" int32_t lbm_cpu_macro_list(const lbm_level_view* level, const lbm_params* params,
                                      const uint64_t* patches, uint64_t count) {
    const char* who = "lbm_cpu_macro_list";
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = check_level(level, 0, 0, who)) return rc;
    if (int rc = lbm::check_origin(params, level->origin, who)) return rc;
    if (int rc = check_list(level, patches, count, who)) return rc;
    run_phase(level, params, prm, false, patches, 0, count);
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_collide_push_list(const lbm_level_view* level,
                                             const lbm_params* params, const uint64_t* patches,
                                             uint64_t count) {
    const char* who = "lbm_cpu_collide_push_list";
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = check_level(level, 0, 0, who)) return rc;
    if (int rc = lbm::check_origin(params, level->origin, who)) return rc;
    if (int rc = check_list(level, patches, count, who)) return rc;
    if (int rc = check_sgs(level, params, who)) return rc;
    run_phase(level, params, prm, true, patches, 0, count);
    return LBM_OK;
}

namespace {

int32_t collide_cell(const lbm_params* params, const double* df, const double* grad,
                     const double* grho, int32_t has_grad, bool corrected, double* out_df,
                     double* out_macro, double* out_nu_t, const char* who) {
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    // one cell has no position: a force that reads positions is refused
    if (int rc = lbm::check_origin(params, nullptr, who)) return rc;
    if (!df || !out_df || !out_macro || (has_grad && (!grad || !grho))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    double g[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double gr[3] = {0.0, 0.0, 0.0};
    if (has_grad) {
        std::memcpy(g, grad, sizeof(g));
        std::memcpy(gr, grho, sizeof(gr));
    }
    double out[lbm::Q];
    lbm::CollideInfo info;
    lbm::collide(df, g, gr, has_grad != 0, prm, corrected, out, info);
    std::memcpy(out_df, out, sizeof(out));
    out_macro[0] = info.drho;
    out_macro[1] = info.ux;
    out_macro[2] = info.uy;
    out_macro[3] = info.uz;
    if (out_nu_t) *out_nu_t = info.nu_t;
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_cpu_collide_cell(const lbm_params* params, const double* df,
                                        const double* grad, const double* grho,
                                        int32_t has_grad, double* out_df, double* out_macro,
                                        double* out_nu_t) {
    return collide_cell(params, df, grad, grho, has_grad, true, out_df, out_macro, out_nu_t,
                        "lbm_cpu_collide_cell");
}

extern "C" int32_t lbm_cpu_collide_cell_open(const lbm_params* params, const double* df,
                                             const double* grad, const double* grho,
                                             int32_t has_grad, double* out_df,
                                             double* out_macro, double* out_nu_t) {
    return collide_cell(params, df, grad, grho, has_grad, false, out_df, out_macro, out_nu_t,
                        "lbm_cpu_collide_cell_open");
}

extern "C" int32_t lbm_cpu_gradient_cell(const lbm_level_view* level, uint64_t patch,
                                         uint32_t cell, double* out_grad, double* out_grho) {
    const char* who = "lbm_cpu_gradient_cell";
    if (!level || !level->m || !level->flags || !level->nbr || !out_grad || !out_grho) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (patch >= level->n_patches || cell >= (uint32_t)lbm::PATCH_CELLS) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: cell (%llu, %u) outside the level", who,
                              (unsigned long long)patch, cell);
    }
    const lbm::LevelView lv = view_of(level);
    const double* m = lv.m + (size_t)patch * lbm::M_PER_PATCH + cell;
    const double u[3] = {m[lbm::PATCH_CELLS], m[2 * lbm::PATCH_CELLS], m[3 * lbm::PATCH_CELLS]};
    lbm::gradients(lv, patch, cell, u, m[0], out_grad, out_grho);
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_moments_cell(const double* df, double* out) {
    if (!df || !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_moments_cell: null argument");
    const lbm::RawMoments m = lbm::raw_moments(df);
    out[0] = m.drho;
    out[1] = m.jx;
    out[2] = m.jy;
    out[3] = m.jz;
    out[4] = m.pxx;
    out[5] = m.pyy;
    out[6] = m.pzz;
    out[7] = m.pxy;
    out[8] = m.pxz;
    out[9] = m.pyz;
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_reconstruct_cell(double drho, const double* u, const double* k,
                                            const double* m2, double* out_df) {
    if (!u || !k || !m2 || !out_df) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_reconstruct_cell: null argument");
    }
    if (!(1.0 + drho > 0.0)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "lbm_cpu_reconstruct_cell: density 1 + %g is not positive", drho);
    }
    const lbm::Stress s{m2[0], m2[1], m2[2], m2[3], m2[4], m2[5]};
    double out[lbm::Q];
    lbm::reconstruct(drho, 1.0 / (1.0 + drho), u[0], u[1], u[2], k[0], k[1], k[2], s, out);
    std::memcpy(out_df, out, sizeof(out));
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_wale(const double* grad, double c_wale, double* out_nu_t) {
    if (!grad || !out_nu_t) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_wale: null argument");
    *out_nu_t = lbm::wale_viscosity(grad, c_wale);
    return LBM_OK;
}

namespace {

// The integer collision of one cell, as phase (b) runs it, from its 27 values (`df`) or
// from its ten raw moments (`mo10`).
template <int CHECK>
uint32_t int_collide(const lbm_int_consts& k, const int64_t* df, const int64_t* mo10,
                     const int64_t* grad, const int64_t* grho, bool has_grad, int64_t* out_df,
                     int64_t* out_macro, int64_t* out_force) {
    using V = typename lbm::ik::ValueOf<CHECK>::type;
    const bool check = CHECK != LBM_CHECK_NONE;
    uint32_t flags = 0;
    lbm::ik::Moments<V> mo;
    if (df) {
        V f[lbm::Q];
        for (int q = 0; q < lbm::Q; ++q) f[q] = V(df[q]);
        mo = lbm::ik::raw_moments(f);
    } else {
        mo.m0 = V(mo10[0]);
        for (int a = 0; a < 3; ++a) mo.j[a] = V(mo10[1 + a]);
        for (int i = 0; i < 6; ++i) mo.p2[i] = V(mo10[4 + i]);
    }
    const lbm::ik::Ops o{k.s, k.w};
    const lbm::ik::Macro<V> mac = lbm::ik::macro_of(k, o, mo.m0, mo.j, check, flags);
    V g[9], gr[3];
    for (int i = 0; i < 9; ++i) g[i] = V(has_grad ? grad[i] : 0);
    for (int i = 0; i < 3; ++i) gr[i] = V(has_grad ? grho[i] : 0);
    V f[lbm::Q], ra[3];
    lbm::ik::collide_cell(k, mo, mac, g, gr, has_grad, check, f, ra, flags);
    uint32_t bad = 0;
    for (int q = 0; q < lbm::Q; ++q) {
        out_df[q] = lbm::ik::raw(f[q]);
        bad |= lbm::ik::bad_of(f[q]);
    }
    if (out_macro) {
        out_macro[0] = lbm::ik::raw(mac.drho);
        for (int a = 0; a < 3; ++a) out_macro[1 + a] = lbm::ik::raw(mac.u[a]);
    }
    if (out_force) {
        for (int a = 0; a < 3; ++a) out_force[a] = lbm::ik::raw(ra[a]);
    }
    if (bad) flags |= LBM_RANGE_WRAPPED;
    return flags;
}

uint32_t int_collide_any(const lbm_int_consts& k, const int64_t* df, const int64_t* mo10,
                         const int64_t* grad, const int64_t* grho, bool has_grad, int64_t* out_df,
                         int64_t* out_macro, int64_t* out_force) {
    switch (k.check) {
    case LBM_CHECK_NONE:
        return int_collide<LBM_CHECK_NONE>(k, df, mo10, grad, grho, has_grad, out_df, out_macro,
                                           out_force);
    case LBM_CHECK_RANGE:
        return int_collide<LBM_CHECK_RANGE>(k, df, mo10, grad, grho, has_grad, out_df, out_macro,
                                            out_force);
    default:
        return int_collide<LBM_CHECK_FULL>(k, df, mo10, grad, grho, has_grad, out_df, out_macro,
                                           out_force);
    }
}

} // namespace

extern "C" int32_t lbm_cpu_int_collide_cell(const lbm_int_consts* consts, const int64_t* df,
                                            const int64_t* grad, const int64_t* grho,
                                            int32_t has_grad, int64_t* out_df,
                                            int64_t* out_macro, int64_t* out_force,
                                            uint32_t* out_flags) {
    const char* who = "lbm_cpu_int_collide_cell";
    if (!consts) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: consts is null", who);
    if (int rc = lbm::check_int_consts(consts, consts->s, who)) return rc;
    if ((consts->force.kind & LBM_FORCE_FIELD) != 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: one cell has no position for LBM_FORCE_FIELD", who);
    }
    if (!df || !out_df || !out_flags || (has_grad && (!grad || !grho))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_flags = int_collide_any(*consts, df, nullptr, grad, grho, has_grad != 0, out_df,
                                 out_macro, out_force);
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_int_collide_moments(const lbm_int_consts* consts, const int64_t* mo,
                                               const int64_t* grad, const int64_t* grho,
                                               int32_t has_grad, int64_t* out_df,
                                               uint32_t* out_flags) {
    const char* who = "lbm_cpu_int_collide_moments";
    if (!consts) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: consts is null", who);
    if (int rc = lbm::check_int_consts(consts, consts->s, who)) return rc;
    if ((consts->force.kind & LBM_FORCE_FIELD) != 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: one cell has no position for LBM_FORCE_FIELD", who);
    }
    if (!mo || !out_df || !out_flags || (has_grad && (!grad || !grho))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_flags = int_collide_any(*consts, nullptr, mo, grad, grho, has_grad != 0, out_df, nullptr,
                                 nullptr);
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_encode(int32_t storage, int32_t frac, const double* values, void* slots,
                                  uint64_t n) {
    if (int rc = lbm::check_storage(storage, frac, "lbm_cpu_encode")) return rc;
    if (n > 0 && (!values || !slots)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_encode: null argument");
    }
    if (storage != LBM_STORAGE_FP64) {
        const lbm::StorageFx64 st(frac);
        for (uint64_t i = 0; i < n; ++i) st.store(slots, (size_t)i, values[i]);
    } else {
        const lbm::StorageFp64 st;
        for (uint64_t i = 0; i < n; ++i) st.store(slots, (size_t)i, values[i]);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_decode(int32_t storage, int32_t frac, const void* slots, double* values,
                                  uint64_t n) {
    if (int rc = lbm::check_storage(storage, frac, "lbm_cpu_decode")) return rc;
    if (n > 0 && (!values || !slots)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_decode: null argument");
    }
    if (storage != LBM_STORAGE_FP64) {
        const lbm::StorageFx64 st(frac);
        for (uint64_t i = 0; i < n; ++i) values[i] = st.load(slots, (size_t)i);
    } else {
        const lbm::StorageFp64 st;
        for (uint64_t i = 0; i < n; ++i) values[i] = st.load(slots, (size_t)i);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_lattice_tables(lbm_lattice_tables* out) {
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_lattice_tables: null argument");
    std::memset(out, 0, sizeof(*out));
    out->q = lbm::Q;
    out->patch_n = lbm::PATCH_N;
    out->patch_cells = lbm::PATCH_CELLS;
    out->nbr = lbm::NBR;
    out->nbr_self = lbm::NBR_SELF;
    out->macro = lbm::MACRO;
    out->flag_fluid = lbm::FLAG_FLUID;
    out->flag_inactive = lbm::FLAG_INACTIVE;
    for (int q = 0; q < lbm::Q; ++q) {
        out->c[q][0] = lbm::dir_cx(q);
        out->c[q][1] = lbm::dir_cy(q);
        out->c[q][2] = lbm::dir_cz(q);
        out->opp[q] = lbm::dir_opp(q);
        out->w[q] = lbm::dir_weight(q);
    }
    for (int c = 0; c < lbm::PATCH_CELLS; ++c) {
        for (int q = 0; q < lbm::Q; ++q) {
            const lbm::PushTarget t = lbm::push_target(c, q);
            out->push_nbr[c][q] = t.nbr;
            out->push_cell[c][q] = t.cell;
        }
    }
    return LBM_OK;
}
