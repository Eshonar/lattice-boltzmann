// CPU entry points of the compressible model (lbm_comp.h): the three passes on a patch range
// and the single-cell collision. Everything numerical is in lbm/comp.h and lbm/step_comp.h;
// this file only checks arguments and loops.
#include <cmath>
#include <type_traits>

#include "lbm/comp_check.h"
#include "lbm/comp_int.h"
#include "lbm/comp_level.h"
#include "lbm/error.h"
#include "lbm/step_comp.h"
#include "lbm_capi.h"
#include "lbm_comp.h"

namespace {

using lbm::comp::check_params;

int check_view(const lbm_comp_view* v, uint64_t begin, uint64_t end, const char* who) {
    if (!v) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    if (!v->f_src || !v->f_dst || !v->m || !v->a || !v->e || !v->flux || !v->nbr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a level buffer is null", who);
    }
    if (!lbm::comp::layout_known(v->layout) || v->reserved != 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: layout %d, reserved %d", who, v->layout,
                              v->reserved);
    }
    if ((v->layout == LBM_COMP_LAYOUT_TWO) == (v->f_src == v->f_dst)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: f_src and f_dst must differ with two buffers and be the same "
                              "buffer in the AA pattern",
                              who);
    }
    if (begin > end || end > v->n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: patch range [%llu, %llu) outside 0..%llu",
                              who, (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)v->n_patches);
    }
    return LBM_OK;
}

lbm::comp::View view_of(const lbm_comp_view* v) {
    return lbm::comp::View{v->f_src, v->f_dst,     v->m,     v->a,      v->e,  v->flux,
                           v->nbr,   v->wall_mask, v->range, v->origin, v->nt, v->dist,
                           v->sst,   v->mt};
}

enum class Pass { Macro, MacroSync, Collide, Flux, Energy };

// The slots of LBM_STORAGE_INT64: the integer path of spec 17 (lbm/comp_int.h).
struct IntPath {};

template <int L>
void run_int(const lbm::comp::View& v, const lbm_comp_params& prm, Pass pass, uint64_t begin,
             uint64_t end) {
    namespace ci = lbm::comp::ci;
    for (uint64_t pi = begin; pi < end; ++pi) {
        const lbm::patch_t p = (lbm::patch_t)pi;
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            if (lbm::comp::wall_cell(v, p, c)) continue;
            switch (pass) {
            case Pass::Macro:
                ci::macro_cell<L>(v, prm, p, c, false);
                break;
            case Pass::MacroSync:
                ci::macro_cell<L>(v, prm, p, c, true);
                break;
            case Pass::Collide:
                ci::collide_cell<L>(v, prm, p, c);
                break;
            case Pass::Flux:
                ci::flux_cell<L>(v, prm, p, c);
                break;
            case Pass::Energy:
                lbm::comp::energy_cell(v, prm, p, c);
                break;
            }
        }
    }
}

template <int L, class S>
void run(const lbm::comp::View& v, const S& st, const lbm_comp_params& prm, Pass pass,
         uint64_t begin, uint64_t end) {
    for (uint64_t pi = begin; pi < end; ++pi) {
        const lbm::patch_t p = (lbm::patch_t)pi;
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            if (lbm::comp::wall_cell(v, p, c)) continue;
            switch (pass) {
            case Pass::Macro:
                lbm::comp::macro_cell<L>(v, st, prm, p, c, false);
                break;
            case Pass::MacroSync:
                lbm::comp::macro_cell<L>(v, st, prm, p, c, true);
                break;
            case Pass::Collide:
                lbm::comp::collide_cell<L>(v, st, prm, p, c);
                break;
            case Pass::Flux:
                lbm::comp::flux_cell<L>(v, st, prm, p, c);
                break;
            case Pass::Energy:
                lbm::comp::energy_cell(v, prm, p, c);
                break;
            }
        }
    }
}

template <class S>
void run_layout(int32_t layout, const lbm::comp::View& v, const S& st,
                const lbm_comp_params& prm, Pass pass, uint64_t begin, uint64_t end) {
    if constexpr (std::is_same_v<S, IntPath>) {
        switch (layout) {
        case LBM_COMP_LAYOUT_AA_EVEN:
            run_int<lbm::comp::LAYOUT_AA_EVEN>(v, prm, pass, begin, end);
            break;
        case LBM_COMP_LAYOUT_AA_ODD:
            run_int<lbm::comp::LAYOUT_AA_ODD>(v, prm, pass, begin, end);
            break;
        default:
            run_int<lbm::comp::LAYOUT_TWO>(v, prm, pass, begin, end);
            break;
        }
    } else {
        switch (layout) {
        case LBM_COMP_LAYOUT_AA_EVEN:
            run<lbm::comp::LAYOUT_AA_EVEN>(v, st, prm, pass, begin, end);
            break;
        case LBM_COMP_LAYOUT_AA_ODD:
            run<lbm::comp::LAYOUT_AA_ODD>(v, st, prm, pass, begin, end);
            break;
        default:
            run<lbm::comp::LAYOUT_TWO>(v, st, prm, pass, begin, end);
            break;
        }
    }
}

int pass_entry(const lbm_comp_view* level, const lbm_comp_params* params, uint64_t begin,
               uint64_t end, Pass pass, const char* who) {
    if (int rc = check_params(params, who)) return rc;
    if (int rc = check_view(level, begin, end, who)) return rc;
    if ((params->force.kind & LBM_FORCE_FIELD) != 0 && level->origin == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the body force reads the cell position (LBM_FORCE_FIELD) but "
                              "the level has no patch origins",
                              who);
    }
    if (params->sa != LBM_COMP_SA_OFF && (level->nt == nullptr || level->dist == nullptr)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: a turbulence model needs nt and dist of the level "
                              "(docs/spec/turbulence.md 9.1)",
                              who);
    }
    if (lbm::comp::sst_model(params->sa) && (level->sst == nullptr || level->mt == nullptr)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the k-omega SST model needs sst and mt of the level "
                              "(docs/spec/turbulence.md 14.8)",
                              who);
    }
    if ((pass == Pass::Flux || pass == Pass::Energy) && !lbm::comp::dual(*params)) return LBM_OK;
    const lbm::comp::View v = view_of(level);
    if (params->storage == LBM_STORAGE_FP64) {
        run_layout(level->layout, v, lbm::StorageFp64{}, *params, pass, begin, end);
    } else if (params->storage == LBM_STORAGE_INT64) {
        run_layout(level->layout, v, IntPath{}, *params, pass, begin, end);
    } else {
        run_layout(level->layout, v, lbm::StorageFx64(params->frac), *params, pass, begin, end);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_cpu_comp_check(const lbm_comp_view* level, const lbm_comp_params* params) {
    const char* who = "lbm_cpu_comp_check";
    if (int rc = check_params(params, who)) return rc;
    if (int rc = check_view(level, 0, level ? level->n_patches : 0, who)) return rc;
    for (uint64_t p = 0; p < level->n_patches; ++p) {
        // a patch whose cells are all masked (boundary patches, spec 16.2) is never stepped
        // by the passes, so it may lack neighbours
        const bool masked = level->wall_mask != nullptr && level->wall_mask[p] == ~0ull;
        for (int s = 0; s < lbm::NBR; ++s) {
            const lbm_nbr_t n = level->nbr[p * lbm::NBR + s];
            if (n == -1 && masked && s != lbm::NBR_SELF) continue;
            if (n < 0 || (uint64_t)n >= level->n_patches) {
                return lbm::set_error(LBM_ERR_INVALID_ARG,
                                      "%s: neighbour %d of patch %llu is %lld (every neighbour must "
                                      "be a patch in this step, unless every cell of the patch is "
                                      "masked)",
                                      who, s, (unsigned long long)p, (long long)n);
            }
            if (s == lbm::NBR_SELF && (uint64_t)n != p) {
                return lbm::set_error(LBM_ERR_INVALID_ARG,
                                      "%s: entry 13 of patch %llu is %lld, not the patch", who,
                                      (unsigned long long)p, (long long)n);
            }
        }
    }
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_comp_macro(const lbm_comp_view* level, const lbm_comp_params* params,
                                      uint64_t patch_begin, uint64_t patch_end, int32_t sync) {
    return pass_entry(level, params, patch_begin, patch_end, sync ? Pass::MacroSync : Pass::Macro,
                      "lbm_cpu_comp_macro");
}

extern "C" int32_t lbm_cpu_comp_collide(const lbm_comp_view* level,
                                        const lbm_comp_params* params, uint64_t patch_begin,
                                        uint64_t patch_end) {
    return pass_entry(level, params, patch_begin, patch_end, Pass::Collide,
                      "lbm_cpu_comp_collide");
}

extern "C" int32_t lbm_cpu_comp_flux(const lbm_comp_view* level, const lbm_comp_params* params,
                                     uint64_t patch_begin, uint64_t patch_end) {
    return pass_entry(level, params, patch_begin, patch_end, Pass::Flux, "lbm_cpu_comp_flux");
}

extern "C" int32_t lbm_cpu_comp_energy(const lbm_comp_view* level, const lbm_comp_params* params,
                                       uint64_t patch_begin, uint64_t patch_end) {
    return pass_entry(level, params, patch_begin, patch_end, Pass::Energy, "lbm_cpu_comp_energy");
}

extern "C" int32_t lbm_cpu_comp_collide_cell(const lbm_comp_params* params, const double* df,
                                             const lbm_comp_extras* extras, const double* grad,
                                             const double* grho, int32_t has_grad,
                                             const double* x, double* out_df,
                                             lbm_comp_collision* out_info) {
    const char* who = "lbm_cpu_comp_collide_cell";
    if (int rc = check_params(params, who)) return rc;
    if (!df || !extras || !out_df) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: df, extras or out_df is null", who);
    }
    if (has_grad && (!grad || !grho)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: has_grad without grad or grho", who);
    }
    if ((params->force.kind & LBM_FORCE_FIELD) != 0 && !x) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: LBM_FORCE_FIELD without x", who);
    }
    const double zero[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    lbm_comp_collision info;
    double out[lbm::Q];
    lbm::comp::collide(*params, df, *extras, has_grad ? grad : zero, has_grad ? grho : zero,
                       has_grad != 0, x ? x : zero, out, info);
    for (int q = 0; q < lbm::Q; ++q) out_df[q] = out[q];
    if (out_info) *out_info = info;
    return LBM_OK;
}

// ------------------------------------------------- moving E and A between levels (13.8)

namespace {

int check_n_child(uint32_t n_child, const char* who) {
    for (uint32_t n = 1u; n <= (1u << 27); n *= 8u) {
        if (n == n_child) return LBM_OK;
    }
    return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child = %u is not 8^k, k in 0..9", who,
                          n_child);
}

} // namespace

extern "C" int32_t lbm_comp_restrict_energy(const int64_t* e8, const uint32_t* r8,
                                            int32_t all_fluid, uint32_t n_child, int64_t* out_e,
                                            uint32_t* out_r) {
    const char* who = "lbm_comp_restrict_energy";
    if (!e8 || !r8 || !out_e || !out_r) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_n_child(n_child, who)) return rc;
    for (int k = 0; k < lbm::comp::OCTANTS; ++k) {
        if (r8[k] >= n_child) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: r[%d] = %u not below %u", who, k,
                                  r8[k], n_child);
        }
    }
    lbm::comp::restrict_energy(e8, r8, all_fluid != 0, n_child, *out_e, *out_r);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_restrict_entropy(const double* drho8, const double* a8,
                                             const uint8_t* fluid8, double* out_a) {
    if (!drho8 || !a8 || !fluid8 || !out_a) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_comp_restrict_entropy: null argument");
    }
    bool fluid[lbm::comp::OCTANTS];
    for (int k = 0; k < lbm::comp::OCTANTS; ++k) fluid[k] = fluid8[k] != 0;
    *out_a = lbm::comp::restrict_entropy(drho8, a8, fluid);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_energy_slope(int64_t e_minus, int64_t e_0, int64_t e_plus,
                                         int64_t* out_slope) {
    if (!out_slope) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_comp_energy_slope: out_slope is null");
    }
    *out_slope = lbm::comp::energy_slope(e_minus, e_0, e_plus);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_prolong_energy(int64_t e_p, uint32_t r_p, const int64_t* slope3,
                                           uint32_t n_child, int64_t* out_e8,
                                           uint32_t* out_r8) {
    const char* who = "lbm_comp_prolong_energy";
    if (!slope3 || !out_e8 || !out_r8) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (int rc = check_n_child(n_child, who)) return rc;
    if ((uint64_t)r_p >= (uint64_t)n_child * 8u) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: r_p = %u not below 8 n_child", who, r_p);
    }
    lbm::comp::prolong_energy(e_p, r_p, slope3, n_child, out_e8, out_r8);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_reflux_energy(int64_t* e, uint32_t* r, int64_t a_coarse,
                                          int64_t a_fine, uint32_t n_child) {
    const char* who = "lbm_comp_reflux_energy";
    if (!e || !r) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = check_n_child(n_child, who)) return rc;
    if ((uint64_t)*r >= (uint64_t)n_child * 8u) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: r = %u not below 8 n_child", who, *r);
    }
    lbm::comp::reflux_energy(*e, *r, a_coarse, a_fine, n_child);
    return LBM_OK;
}

// ------------------------------------------- level coupling, one cell (spec 15)

extern "C" int32_t lbm_comp_defect_source(const lbm_comp_params* params,
                                          const lbm_comp_cell_state* state,
                                          double* out_source3) {
    const char* who = "lbm_comp_defect_source";
    if (int rc = check_params(params, who)) return rc;
    if (!state || !out_source3) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    lbm::comp::comp_defect_source(*params, *state, out_source3);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_rebuild_cell(const lbm_comp_params* params,
                                         const lbm_comp_cell_state* state, const double* source3,
                                         double* out_f27) {
    const char* who = "lbm_comp_rebuild_cell";
    if (int rc = check_params(params, who)) return rc;
    if (!state || !source3 || !out_f27) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    lbm::comp::comp_rebuild_cell(*params, *state, source3, out_f27);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_theta_of(const lbm_comp_params* params, double rho,
                                     const double* w3, int64_t e, double a, double* out_theta) {
    const char* who = "lbm_comp_theta_of";
    if (int rc = check_params(params, who)) return rc;
    if (!w3 || !out_theta) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out_theta = lbm::comp::comp_theta_of(*params, rho, w3, e, a);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_level_debt(const lbm_comp_params* params, const double* f27,
                                       const double* x3, int64_t* out_h) {
    const char* who = "lbm_comp_level_debt";
    if (int rc = check_params(params, who)) return rc;
    if (!f27 || !x3 || !out_h) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (!lbm::comp::comp_level_debt_of(*params, f27, x3, *out_h)) {
        *out_h = lbm::comp::ENERGY_NONE;
    }
    return LBM_OK;
}

extern "C" int32_t lbm_comp_prolong_cell(const lbm_comp_params* fine,
                                         const lbm_comp_params* coarse,
                                         const lbm_comp_prolong_in* in,
                                         lbm_comp_prolong_out* out) {
    const char* who = "lbm_comp_prolong_cell";
    if (int rc = check_params(fine, who)) return rc;
    if (int rc = check_params(coarse, who)) return rc;
    if (!in || !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    lbm::comp::comp_prolong_cell(*fine, *coarse, *in, *out);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_restrict_cell(const lbm_comp_params* fine,
                                          const lbm_comp_params* coarse,
                                          const lbm_comp_restrict_in* in,
                                          lbm_comp_restrict_out* out) {
    const char* who = "lbm_comp_restrict_cell";
    if (int rc = check_params(fine, who)) return rc;
    if (int rc = check_params(coarse, who)) return rc;
    if (!in || !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = check_n_child(in->n_child, who)) return rc;
    for (int k = 0; k < lbm::comp::OCTANTS; ++k) {
        if (in->r[k] >= in->n_child) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: r[%d] = %u not below %u", who, k,
                                  in->r[k], in->n_child);
        }
    }
    out->ok = 0;
    lbm::comp::comp_restrict_cell(*fine, *coarse, *in, *out);
    return LBM_OK;
}

extern "C" int32_t lbm_comp_reflux_cell(const lbm_comp_reflux_in* in, double* out_f27) {
    if (!in || !out_f27) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_comp_reflux_cell: null argument");
    }
    double f[lbm::Q];
    for (int q = 0; q < lbm::Q; ++q) f[q] = in->f[q];
    lbm::comp::comp_reflux_cell(in->theta, in->dm, in->dj, f);
    for (int q = 0; q < lbm::Q; ++q) out_f27[q] = f[q];
    return LBM_OK;
}

// ---------------------------------------------------------------- the integer path, one cell

namespace {

int check_int(const lbm_comp_params* params, const char* who) {
    if (int rc = check_params(params, who)) return rc;
    if (params->storage != LBM_STORAGE_INT64) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: params do not select the integer path",
                              who);
    }
    return LBM_OK;
}

// The post-collision values and A of the paths, from the tables of lbm_cpu_comp_int_carried.
struct PostOfTable {
    const int64_t* post;
    const double* a_x;
    void operator()(int q, const int* back, int64_t& f, double& a) const {
        const int o = (back[0] + 1) + 3 * (back[1] + 1) + 9 * (back[2] + 1);
        f = post[27 * q + o];
        a = a_x[27 * q + o];
    }
};

} // namespace

extern "C" int32_t lbm_cpu_comp_int_macro_cell(const lbm_comp_params* params, const int64_t* df,
                                               int64_t e, double a, const double* x,
                                               lbm_comp_int_macro* out) {
    const char* who = "lbm_cpu_comp_int_macro_cell";
    if (int rc = check_int(params, who)) return rc;
    if (!df || !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null pointer", who);
    if ((params->force.kind & LBM_FORCE_FIELD) != 0 && !x) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: LBM_FORCE_FIELD without x", who);
    }
    const double zero[3] = {0.0, 0.0, 0.0};
    lbm::ik::I64 f[lbm::Q];
    for (int q = 0; q < lbm::Q; ++q) f[q] = lbm::ik::I64(df[q]);
    *out = lbm::comp::ci::macro_of(*params, f, e, a, x ? x : zero);
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_comp_int_collide_cell(const lbm_comp_params* params,
                                                 const int64_t* df,
                                                 const lbm_comp_int_scalars* scalars,
                                                 const int64_t* grad, const double* x,
                                                 int64_t* out_df, uint32_t* out_range,
                                                 int64_t* out_work) {
    const char* who = "lbm_cpu_comp_int_collide_cell";
    if (int rc = check_int(params, who)) return rc;
    if (!df || !scalars || !out_df || !out_range) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null pointer", who);
    }
    if ((params->force.kind & LBM_FORCE_FIELD) != 0 && !x) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: LBM_FORCE_FIELD without x", who);
    }
    const double zero[3] = {0.0, 0.0, 0.0};
    lbm::ik::I64 f[lbm::Q], out[lbm::Q], g[9];
    for (int q = 0; q < lbm::Q; ++q) f[q] = lbm::ik::I64(df[q]);
    if (grad) {
        for (int i = 0; i < 9; ++i) g[i] = lbm::ik::I64(grad[i]);
    }
    lbm_comp_collision info;
    *out_range = lbm::comp::ci::collide_scalars(*params, f, *scalars, grad ? g : nullptr,
                                                x ? x : zero, out, info);
    for (int q = 0; q < lbm::Q; ++q) out_df[q] = out[q].v;
    if (out_work) *out_work = info.work_e;
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_comp_int_advect(const int64_t* u, const int64_t* g,
                                           const int64_t* nodes, int32_t clip, int64_t* out) {
    namespace ci = lbm::comp::ci;
    if (!u || !nodes || !out) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_comp_int_advect: null pointer");
    }
    ci::I64 uu[3], gg[9], d[3], at;
    for (int b = 0; b < 3; ++b) uu[b] = ci::I64(u[b]);
    for (int i = 0; g && i < 9; ++i) gg[i] = ci::I64(g[i]);
    ci::departure(uu, g ? gg : nullptr, d);
    const bool limit = clip != 0;
    const auto node = [nodes](int dx, int dy, int dz, int64_t* x) {
        *x = nodes[(dx + 2) + 5 * (dy + 2) + 25 * (dz + 2)];
    };
    ci::advect<1>(d, &limit, node, &at);
    *out = at.v;
    return LBM_OK;
}

extern "C" int32_t lbm_cpu_comp_int_carried(const lbm_comp_params* params, int32_t axis,
                                            const lbm_comp_int_face* face, const int64_t* post,
                                            const double* a_x, int64_t* out, int32_t* out_ok) {
    const char* who = "lbm_cpu_comp_int_carried";
    if (int rc = check_int(params, who)) return rc;
    if (axis < 0 || axis > 2 || !face || !post || !a_x || !out || !out_ok) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: axis %d or a null pointer", who, axis);
    }
    namespace ci = lbm::comp::ci;
    int64_t a_i, c_i, u_i[3];
    lbm::ik::I64 sum(0);
    const bool ok = ci::face_fixed(face->a, face->c, face->u, a_i, c_i, u_i) &&
                    ci::carried_sum(axis, a_i, c_i, u_i, PostOfTable{post, a_x}, sum);
    *out = ok ? sum.v : 0;
    *out_ok = ok ? 1 : 0;
    return LBM_OK;
}
