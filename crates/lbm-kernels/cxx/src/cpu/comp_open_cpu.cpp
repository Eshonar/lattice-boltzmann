// CPU entry point of the open boundaries and layers of the compressible model (lbm_comp.h,
// docs/spec/compressible.md 16.2): one stage on a range of its list. Everything numerical is
// in lbm/comp_open.h; this file only checks arguments and loops.
#include <cmath>

#include "lbm/comp_check.h"
#include "lbm/comp_open.h"
#include "lbm/error.h"
#include "lbm_capi.h"
#include "lbm_comp.h"

namespace {

using lbm::comp::check_params;

// Units of the list of a stage.
uint64_t stage_units(const lbm_comp_open_view& o, int32_t stage) {
    switch (stage) {
    case LBM_COMP_OPEN_MACRO:
    case LBM_COMP_OPEN_SEND_OPEN:
    case LBM_COMP_OPEN_SEND_SYMMETRY:
        return o.n_ghosts;
    case LBM_COMP_OPEN_FLUX:
        return o.n_gfaces;
    case LBM_COMP_OPEN_TALLY:
        return o.n_edge;
    default:
        return o.n_band;
    }
}

int check_open(const lbm_comp_view* v, const lbm_comp_open_view* o, int32_t stage, int32_t arg,
               uint64_t begin, uint64_t end, const char* who) {
    if (!v || !o) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level or open is null", who);
    if (!v->f_src || !v->f_dst || !v->m || !v->a || !v->e || !v->flux || !v->nbr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a level buffer is null", who);
    }
    if (!lbm::comp::layout_known(v->layout)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: layout %d", who, v->layout);
    }
    if (stage < LBM_COMP_OPEN_MACRO || stage > LBM_COMP_OPEN_TALLY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown stage %d", who, stage);
    }
    if (stage == LBM_COMP_OPEN_PML_ADVECT && (arg < 0 || arg > 8 || arg / 3 == arg % 3)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: advect arg %d (3 a + b, a != b)", who, arg);
    }
    if ((stage == LBM_COMP_OPEN_PML_D2 || stage == LBM_COMP_OPEN_PML_FILTER) &&
        (arg < 0 || arg > 2)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: axis %d", who, arg);
    }
    const uint64_t n = stage_units(*o, stage);
    if (begin > end || end > n) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu) outside 0..%llu", who,
                              (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)n);
    }
    const bool band = stage == LBM_COMP_OPEN_BAND || stage == LBM_COMP_OPEN_BAND_ENERGY ||
                      (stage >= LBM_COMP_OPEN_PML_COPY && stage <= LBM_COMP_OPEN_PML_LEAK);
    if (band && end > begin) {
        if (!o->band || !o->band_touch || !o->band_slot || !o->status || !o->band_tally ||
            !o->band_energy) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a band table is null", who);
        }
        if (o->absorb && !o->absorb_e) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: absorb_e is null", who);
        }
        const bool pml = stage >= LBM_COMP_OPEN_PML_COPY && stage <= LBM_COMP_OPEN_PML_LEAK;
        if ((pml || o->match) &&
            (!o->match || !o->integral || !o->scratch || !o->aux || !o->change)) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a matched-layer buffer is null", who);
        }
    }
    if ((stage == LBM_COMP_OPEN_MACRO || stage == LBM_COMP_OPEN_SEND_OPEN ||
         stage == LBM_COMP_OPEN_SEND_SYMMETRY) &&
        end > begin && !o->ghosts) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: ghosts is null", who);
    }
    if (stage == LBM_COMP_OPEN_FLUX && end > begin && !o->gfaces) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: gfaces is null", who);
    }
    if (stage == LBM_COMP_OPEN_TALLY && end > begin &&
        (!o->edge || !o->edge_touch || !o->edge_tally || !o->edge_energy)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: an edge table is null", who);
    }
    return LBM_OK;
}

int check_ghost(const lbm_comp_ghost& g, uint64_t n_patches, const char* who) {
    if (g.patch < 0 || (uint64_t)g.patch >= n_patches || g.image_patch < 0 ||
        (uint64_t)g.image_patch >= n_patches || g.cell >= 64 || g.image_cell >= 64 ||
        g.owner > 5 || g.layer < 1 || g.layer > 2 || g.flip > 7) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: boundary cell (%lld, %u) out of range",
                              who, (long long)g.patch, g.cell);
    }
    return LBM_OK;
}

template <int L, class S>
int run(const lbm::comp::View& v, const S& st, const lbm_comp_params& prm,
        const lbm_comp_open_params& op, const lbm_comp_open_view& o, uint64_t n_patches,
        int32_t stage, int32_t arg, uint64_t begin, uint64_t end, const char* who) {
    using namespace lbm::comp;
    for (uint64_t i = begin; i < end; ++i) {
        switch (stage) {
        case LBM_COMP_OPEN_MACRO:
            if (int rc = check_ghost(o.ghosts[i], n_patches, who)) return rc;
            ghost_macro(v, prm, op, o.ghosts[i]);
            break;
        case LBM_COMP_OPEN_SEND_OPEN:
        case LBM_COMP_OPEN_SEND_SYMMETRY: {
            const lbm_comp_ghost& g = o.ghosts[i];
            if (int rc = check_ghost(g, n_patches, who)) return rc;
            const bool open = op.face[g.owner].kind >= LBM_COMP_FACE_VELOCITY;
            if (g.first && open == (stage == LBM_COMP_OPEN_SEND_OPEN)) {
                ghost_send<L>(v, st, prm, g);
            }
            break;
        }
        case LBM_COMP_OPEN_BAND:
            band_patch<L>(v, st, prm, op, o, i);
            break;
        case LBM_COMP_OPEN_BAND_ENERGY:
            band_energy(v, prm, o, i);
            break;
        case LBM_COMP_OPEN_FLUX:
            ghost_flux<L>(v, st, prm, o.gfaces[i]);
            break;
        case LBM_COMP_OPEN_TALLY:
            face_tally<L>(v, st, prm, op, o.edge[i], o.edge_touch[i],
                          o.edge_tally + i * LBM_COMP_EDGE_TALLY, o.edge_energy + i * 12);
            break;
        default:
            for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
                switch (stage) {
                case LBM_COMP_OPEN_PML_COPY:
                    pml_copy(o, i, c);
                    break;
                case LBM_COMP_OPEN_PML_ADVECT:
                    pml_advect(v, op, o, i, c, arg / 3, arg % 3);
                    break;
                case LBM_COMP_OPEN_PML_SMOOTH:
                    pml_smooth(v, op, o, i, c);
                    break;
                case LBM_COMP_OPEN_PML_D2:
                    pml_d2(v, op, o, i, c, arg);
                    break;
                case LBM_COMP_OPEN_PML_FILTER:
                    pml_filter(v, op, o, i, c, arg);
                    break;
                default:
                    pml_leak(v, op, o, i, c);
                    break;
                }
            }
            break;
        }
    }
    return LBM_OK;
}

template <class S>
int run_layout(const lbm_comp_view* level, const S& st, const lbm_comp_params& prm,
               const lbm_comp_open_params& op, const lbm_comp_open_view& o, int32_t stage,
               int32_t arg, uint64_t begin, uint64_t end, const char* who) {
    // the range record takes the R5 bits of the values the stages write (spec 17.10); the
    // boundary cells of the k-omega SST model get their copies in mt (turbulence.md 14.6)
    const lbm::comp::View v{level->f_src, level->f_dst,  level->m,   level->a,    level->e,
                            level->flux,  level->nbr,    level->wall_mask,        level->range,
                            level->origin, level->nt,    level->dist, level->sst, level->mt};
    const uint64_t n = level->n_patches;
    switch (level->layout) {
    case LBM_COMP_LAYOUT_AA_EVEN:
        return run<lbm::comp::LAYOUT_AA_EVEN>(v, st, prm, op, o, n, stage, arg, begin, end, who);
    case LBM_COMP_LAYOUT_AA_ODD:
        return run<lbm::comp::LAYOUT_AA_ODD>(v, st, prm, op, o, n, stage, arg, begin, end, who);
    default:
        return run<lbm::comp::LAYOUT_TWO>(v, st, prm, op, o, n, stage, arg, begin, end, who);
    }
}

} // namespace

extern "C" int32_t lbm_cpu_comp_open_stage(const lbm_comp_view* level,
                                           const lbm_comp_open_view* open,
                                           const lbm_comp_params* params,
                                           const lbm_comp_open_params* oparams, int32_t stage,
                                           int32_t arg, uint64_t begin, uint64_t end) {
    const char* who = "lbm_cpu_comp_open_stage";
    if (int rc = check_params(params, who)) return rc;
    if (!oparams) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: oparams is null", who);
    if (int rc = check_open(level, open, stage, arg, begin, end, who)) return rc;
    if (lbm::comp::sst_model(params->sa) && !level->mt) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the k-omega SST model and no copies of the step (mt)", who);
    }
    if (stage == LBM_COMP_OPEN_FLUX && !lbm::comp::dual(*params)) return LBM_OK;
    if (params->storage == LBM_STORAGE_FP64) {
        return run_layout(level, lbm::StorageFp64{}, *params, *oparams, *open, stage, arg, begin,
                          end, who);
    }
    return run_layout(level, lbm::StorageFx64(params->frac), *params, *oparams, *open, stage, arg,
                      begin, end, who);
}
