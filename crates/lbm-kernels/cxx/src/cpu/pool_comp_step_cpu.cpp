// CPU entry points of the compressible multi-level step on the slots of a node pool
// (docs/spec/amr_pool.md section 14): argument checks and the loop over one range. The element
// functions are lbm/pool_comp_step.h, shared with the GPU build; the Rust driver splits the
// lists over threads.
#include "lbm/comp_check.h"
#include "lbm/error.h"
#include "lbm/pool_comp_step.h"
#include "lbm_pool_comp_step.h"

namespace {

// The parameters of one level: lbm_comp.h checks (the integer path, 14.18, included).
int check_comp(const lbm_comp_params* p, const char* who) {
    return lbm::comp::check_params(p, who);
}

int check_fields(const lbm_pool_comp_fields* f, const char* who) {
    if (!f) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: fields are null", who);
    // F[1] null: one buffer in the AA pattern (14.16)
    if (!f->f[0] || !f->m || !f->a || !f->e || !f->r || !f->flux || !f->flags || !f->nbr ||
        !f->slot_role) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (f->f[0] == f->f[1]) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: F0 and F1 are the same buffer", who);
    }
    return LBM_OK;
}

// A force with LBM_FORCE_FIELD reads the cell centres from the slot origins
// (docs/spec/force.md 2.4).
int check_origin(const lbm_pool_comp_fields* f, const lbm_comp_params* p, const char* who) {
    if ((p->force.kind & LBM_FORCE_FIELD) != 0 && !f->origin) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: a force with a position part and no slot origins", who);
    }
    // the Spalart-Allmaras model reads nu~ and the wall distance (docs/spec/turbulence.md 9.5)
    if (p->sa != LBM_COMP_SA_OFF && (!f->nt || !f->dist)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the Spalart-Allmaras model and no nu~ or wall distance field",
                              who);
    }
    // the k-omega SST model: omega, S F2 and the copies of the step too (turbulence.md 14.8)
    if (lbm::comp::sst_model(p->sa) && (!f->sst || !f->mt)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the k-omega SST model and no field of omega or of its copies",
                              who);
    }
    return LBM_OK;
}

int check_parity(int32_t p, const char* who) {
    if (p != 0 && p != 1) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: parity %d", who, p);
    return LBM_OK;
}

// With AA a ghost rebuild and the children of a covered cell are always at parity 0 (14.16).
int check_even(const lbm_pool_comp_fields* f, int32_t p, const char* who) {
    if (lbm::pool::comp_aa(*f) && p != 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: AA fine level at parity %d", who, p);
    }
    return LBM_OK;
}

int check_levels(const lbm_comp_params* a, const lbm_comp_params* b, const char* who) {
    if (int rc = check_comp(a, who)) return rc;
    if (int rc = check_comp(b, who)) return rc;
    if (a->storage != b->storage || a->frac != b->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    return LBM_OK;
}

int check_cover(const lbm_pool_cover_place* places, const lbm_pool_cover_rows* rows,
                const lbm_comp_params* coarse, const char* who) {
    if (!places || !rows || !rows->f || !rows->e || !rows->a || !rows->r ||
        (coarse->sa != LBM_COMP_SA_OFF && !rows->nt) ||
        (lbm::comp::sst_model(coarse->sa) && !rows->sst)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the places or a buffer of rows is null",
                              who);
    }
    return LBM_OK;
}

int check_range(uint64_t begin, uint64_t end, const char* who) {
    if (begin > end) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu)", who,
                              (unsigned long long)begin, (unsigned long long)end);
    }
    return LBM_OK;
}

int outside(uint64_t e, const char* what, const char* who) {
    return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: element %llu %s outside the fields", who,
                          (unsigned long long)e, what);
}

template <int L, class S>
int pass_layout(const lbm_pool_comp_fields& f, const S& st, const lbm_comp_params& prm,
                int pass, int arg, int parity, const uint64_t* slots, uint64_t begin,
                uint64_t end, const char* who) {
    const lbm::comp::View v = lbm::pool::comp_view(f, f.nbr, parity);
    lbm_comp_params no_entropy = prm;
    no_entropy.flags &= ~LBM_COMP_ENTROPY;
    no_entropy.reserved = 1; // comp::sa_hold: nu~ stays where the entropy step is left out
    for (uint64_t i = begin; i < end; ++i) {
        // no list: the slots [begin, end) themselves (fields of no tree, 14.40)
        const uint64_t s = slots ? slots[i] : i;
        if (s >= f.n_slots) return outside(i, "(slot)", who);
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::comp_pass_at<L>(f, v, st, prm, no_entropy, pass, arg, parity, (size_t)s, c);
        }
    }
    return LBM_OK;
}

template <class S>
int pass_range(const lbm_pool_comp_fields& f, const S& st, const lbm_comp_params& prm,
               int pass, int arg, int parity, const uint64_t* slots, uint64_t begin,
               uint64_t end, const char* who) {
    switch (lbm::pool::comp_layout(f, parity)) {
    case lbm::comp::LAYOUT_AA_EVEN:
        return pass_layout<lbm::comp::LAYOUT_AA_EVEN>(f, st, prm, pass, arg, parity, slots, begin,
                                                      end, who);
    case lbm::comp::LAYOUT_AA_ODD:
        return pass_layout<lbm::comp::LAYOUT_AA_ODD>(f, st, prm, pass, arg, parity, slots, begin,
                                                     end, who);
    default:
        return pass_layout<lbm::comp::LAYOUT_TWO>(f, st, prm, pass, arg, parity, slots, begin,
                                                  end, who);
    }
}

template <class S>
int prolong_range(const lbm_pool_comp_fields& f, const S& st, const lbm_comp_params& fine,
                  const lbm_comp_params& coarse, int par, const uint64_t* slots,
                  const uint64_t* nodes, const int64_t* src,
                  uint64_t begin, uint64_t end, uint64_t* out_fallback, const char* who) {
    uint64_t fallback = 0;
    for (uint64_t i = begin; i < end; ++i) {
        const int64_t dst = (int64_t)slots[i];
        if (!lbm::pool::comp_prolong_ok(f, dst, src[i])) {
            return outside(i, "(ghost) reads or writes", who);
        }
        const uint8_t oct = (uint8_t)(nodes[i] % lbm::pool::CHILDREN);
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            if (!lbm::pool::comp_prolong_at(f, f.nbr, st, fine, coarse, par, dst, src[i], oct, c)) {
                ++fallback;
            }
        }
    }
    *out_fallback = fallback;
    return LBM_OK;
}

template <class S>
int restrict_range(const lbm_pool_comp_fields& f, const S& st, const lbm_comp_params& fine,
                   const lbm_comp_params& coarse, int fpar, int cpar, const uint64_t* slots,
                   const int64_t* children, uint64_t begin, uint64_t end, uint32_t n_child,
                   const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        const int64_t dst = (int64_t)slots[i];
        const int64_t* kids = children + i * lbm::pool::CHILDREN;
        if (!lbm::pool::comp_restrict_ok(f, dst, kids)) {
            return outside(i, "(covered) reads or writes", who);
        }
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::comp_restrict_at(f, st, fine, coarse, fpar, cpar, dst, kids, n_child, c);
        }
    }
    return LBM_OK;
}

template <class S>
int reflux_range(const lbm_pool_tree_view& t, const lbm_pool_comp_fields& f, const S& st,
                 int pass, int arg, int cpar, int fpar, bool energy, const uint64_t* nodes,
                 const uint64_t* at, uint64_t begin, uint64_t end, double* acc, int64_t* eacc,
                 uint32_t n_child, const char* who) {
    for (uint64_t k = begin; k < end; ++k) {
        const uint64_t i = at ? at[k] : k;
        const lbm::pool::CompInterface it = lbm::pool::comp_interface_of(t, f, nodes[i]);
        if (!it.valid) return outside(i, "(interface) reads or writes", who);
        double* a = acc + i * (uint64_t)lbm::REFLUX_K * lbm::PATCH_CELLS;
        int64_t* ea = eacc + i * (uint64_t)LBM_POOL_COMP_EACC * lbm::PATCH_CELLS;
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::comp_reflux_at(f, f.nbr, st, pass, arg, cpar, fpar, energy, it, a, ea,
                                      n_child, c);
        }
    }
    return LBM_OK;
}

template <class S>
int moved_fine_range(const lbm_pool_comp_fields& f, const S& st, int sub, int fpar, bool energy,
                     const lbm_pool_moved_iface* ifaces, uint64_t begin, uint64_t end,
                     double* acc, int64_t* eacc, const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        if (!lbm::pool::comp_moved_ok(f, ifaces[i])) return outside(i, "(interface) reads", who);
        double* a = acc + i * 4u * (uint64_t)lbm::PATCH_CELLS;
        int64_t* ea = eacc + i * (uint64_t)lbm::PATCH_CELLS;
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::comp_moved_fine_at(f, f.nbr, st, sub, fpar, energy, ifaces[i], a, ea, c);
        }
    }
    return LBM_OK;
}

template <class S>
int moved_coarse_range(const lbm_pool_comp_fields& f, const S& st, int cpar, bool energy,
                       const int64_t* slots, uint64_t begin, uint64_t end, double* acc,
                       int64_t* eacc, const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        if (!lbm::pool::comp_slot_ok(f, slots[i])) return outside(i, "(interface) reads", who);
        double* a = acc + i * 4u * (uint64_t)lbm::PATCH_CELLS;
        int64_t* ea = eacc + i * (uint64_t)lbm::PATCH_CELLS;
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::comp_moved_coarse_at(f, f.nbr, st, cpar, energy, (size_t)slots[i], a, ea, c);
        }
    }
    return LBM_OK;
}

template <class S>
int cover_make_range(const lbm_pool_comp_fields& f, const S& st, const lbm_comp_params& fine,
                     const lbm_comp_params& coarse, int fpar, const lbm_pool_cover_place* places,
                     uint64_t begin, uint64_t end, uint32_t n_child,
                     const lbm_pool_cover_rows& rows, const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        if (!lbm::pool::comp_slot_ok(f, places[i].from)) return outside(i, "(covered) reads", who);
        for (int k = 0; k < lbm::pool::COVER_CELLS; ++k) {
            lbm::pool::comp_cover_make_at(f, st, fine, coarse, fpar, places[i].from, n_child, rows,
                                          (size_t)i, k);
        }
    }
    return LBM_OK;
}

template <class S>
int cover_put_range(const lbm_pool_comp_fields& f, const S& st, const lbm_comp_params& coarse,
                    int cpar, const lbm_pool_cover_place* places, uint64_t begin, uint64_t end,
                    const lbm_pool_cover_rows& rows, const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        const lbm_pool_cover_place& p = places[i];
        if (!lbm::pool::comp_slot_ok(f, p.to) || p.octant < 0 || p.octant >= lbm::pool::CHILDREN) {
            return outside(i, "(covered) writes", who);
        }
        for (int k = 0; k < lbm::pool::COVER_CELLS; ++k) {
            lbm::pool::comp_cover_put_at(f, st, coarse, cpar, p.to, (int)p.octant, rows, (size_t)i,
                                         k);
        }
    }
    return LBM_OK;
}

template <class S>
int move_range(const lbm_pool_tree_view& t, const lbm_pool_comp_fields& f,
               const lbm::nbr_t* nbr_old, const S& st, const lbm_comp_params& self,
               const lbm_comp_params& coarse, const lbm_comp_params& finer, uint32_t n_child,
               const uint64_t* list,
               uint64_t begin, uint64_t end, uint64_t* out_fallback, const char* who) {
    uint64_t fallback = 0;
    for (uint64_t i = begin; i < end; ++i) {
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, list ? list[i] : i, f.n_slots);
        if (!lbm::pool::comp_move_ok(f, m)) return outside(i, "(move) reads or writes", who);
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            if (!lbm::pool::comp_move_cell(f, nbr_old, st, self, coarse, finer, n_child, m, c)) {
                ++fallback;
            }
        }
    }
    *out_fallback = fallback;
    return LBM_OK;
}

template <class S>
int conserve_range(const lbm_pool_tree_view& t, const lbm_pool_comp_fields& f, const S& st,
                   const lbm_comp_params& fine, const lbm_comp_params& coarse,
                   const uint64_t* list, uint64_t begin, uint64_t end, const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, list ? list[i] : i, f.n_slots);
        if (!lbm::pool::comp_move_ok(f, m)) return outside(i, "(move) reads or writes", who);
        if (m.kind != lbm::pool::MOVE_PROLONG) continue;
        // every block's correction from the cells before any is applied (as the GPU block)
        lbm::pool::CompBlockFix x[8];
        for (uint32_t b = 0; b < 8u; ++b) x[b] = lbm::pool::comp_conserve_block(f, st, fine, coarse, m, b);
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::comp_conserve_apply(f, st, fine, m, x[lbm::pool::comp_conserve_block_of(c)], c);
        }
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_cpu_comp_pass(const lbm_pool_comp_fields* f, int32_t pass,
                                          int32_t arg, int32_t parity, const uint64_t* slots,
                                          uint64_t begin, uint64_t end,
                                          const lbm_comp_params* params) {
    const char* who = "lbm_pool_cpu_comp_pass";
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (pass < LBM_POOL_COMP_MACRO || pass > LBM_POOL_COMP_COPY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d", who, pass);
    }
    if (pass == LBM_POOL_COMP_COPY && lbm::pool::comp_aa(*f)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no copy pass with AA (regrid at even steps)", who);
    }
    if (int rc = check_comp(params, who)) return rc;
    if (int rc = check_origin(f, params, who)) return rc;
    if (begin == end) return LBM_OK;
    if ((pass == LBM_POOL_COMP_FLUX || pass == LBM_POOL_COMP_ENERGY) && !lbm::comp::dual(*params)) {
        return LBM_OK;
    }
    if (params->storage == LBM_STORAGE_INT64) {
        return pass_range(*f, lbm::pool::CompIntSlots{}, *params, pass, arg, parity, slots,
                          begin, end, who);
    }
    if (params->storage == LBM_STORAGE_FX64) {
        return pass_range(*f, lbm::StorageFx64(params->frac), *params, pass, arg, parity, slots,
                          begin, end, who);
    }
    return pass_range(*f, lbm::StorageFp64{}, *params, pass, arg, parity, slots, begin, end, who);
}

extern "C" int32_t lbm_pool_cpu_comp_prolong(const lbm_pool_comp_fields* f, int32_t fine_parity,
                                             const uint64_t* slots, const uint64_t* nodes,
                                             const int64_t* src, uint64_t begin, uint64_t end,
                                             const lbm_comp_params* fine,
                                             const lbm_comp_params* coarse,
                                             uint64_t* out_fallback) {
    const char* who = "lbm_pool_cpu_comp_prolong";
    if (!out_fallback) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out_fallback = 0;
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_even(f, fine_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (int rc = check_comp(fine, who)) return rc;
    if (int rc = check_comp(coarse, who)) return rc;
    if (int rc = check_origin(f, fine, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (begin == end) return LBM_OK;
    if (!slots || !nodes || !src) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list is null", who);
    if (fine->storage == LBM_STORAGE_INT64) {
        return prolong_range(*f, lbm::pool::CompIntSlots{}, *fine, *coarse, fine_parity, slots,
                             nodes, src, begin, end, out_fallback, who);
    }
    if (fine->storage == LBM_STORAGE_FX64) {
        return prolong_range(*f, lbm::StorageFx64(fine->frac), *fine, *coarse, fine_parity, slots,
                             nodes, src, begin, end, out_fallback, who);
    }
    return prolong_range(*f, lbm::StorageFp64{}, *fine, *coarse, fine_parity, slots, nodes, src,
                         begin, end, out_fallback, who);
}

extern "C" int32_t lbm_pool_cpu_comp_restrict(const lbm_pool_comp_fields* f, int32_t fine_parity,
                                              int32_t coarse_parity, const uint64_t* slots,
                                              const int64_t* children, uint64_t begin,
                                              uint64_t end, const lbm_comp_params* fine,
                                              const lbm_comp_params* coarse, uint32_t n_child) {
    const char* who = "lbm_pool_cpu_comp_restrict";
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_even(f, fine_parity, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (int rc = check_comp(fine, who)) return rc;
    if (int rc = check_comp(coarse, who)) return rc;
    if (int rc = check_origin(f, fine, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (fine->storage != coarse->storage || fine->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (n_child == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child 0", who);
    if (begin == end) return LBM_OK;
    if (!slots || !children) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list is null", who);
    if (fine->storage == LBM_STORAGE_INT64) {
        return restrict_range(*f, lbm::pool::CompIntSlots{}, *fine, *coarse, fine_parity,
                              coarse_parity, slots, children, begin, end, n_child, who);
    }
    if (fine->storage == LBM_STORAGE_FX64) {
        return restrict_range(*f, lbm::StorageFx64(fine->frac), *fine, *coarse, fine_parity,
                              coarse_parity, slots, children, begin, end, n_child, who);
    }
    return restrict_range(*f, lbm::StorageFp64{}, *fine, *coarse, fine_parity, coarse_parity,
                          slots, children, begin, end, n_child, who);
}

extern "C" int32_t lbm_pool_cpu_comp_reflux(const lbm_pool_tree_view* t,
                                            const lbm_pool_comp_fields* f, int32_t pass,
                                            int32_t arg, int32_t coarse_parity,
                                            int32_t fine_parity, const uint64_t* nodes,
                                            const uint64_t* at, uint64_t begin, uint64_t end,
                                            double* acc,
                                            int64_t* eacc, const lbm_comp_params* params,
                                            uint32_t n_child) {
    const char* who = "lbm_pool_cpu_comp_reflux";
    if (!t) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: tree is null", who);
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (pass != LBM_POOL_REFLUX_COARSE && pass != LBM_POOL_REFLUX_FINE &&
        pass != LBM_POOL_REFLUX_APPLY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d", who, pass);
    }
    if (pass == LBM_POOL_REFLUX_FINE && arg != 0 && arg != 1) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: sub step %d", who, arg);
    }
    if (pass == LBM_POOL_REFLUX_APPLY) arg = arg != 0 ? 1 : 0;
    if (int rc = check_comp(params, who)) return rc;
    if (n_child == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child 0", who);
    if (begin == end) return LBM_OK;
    if (!nodes || !acc || !eacc) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list or accumulator is null", who);
    }
    const bool energy = lbm::comp::dual(*params);
    if (params->storage == LBM_STORAGE_INT64) {
        return reflux_range(*t, *f, lbm::pool::CompIntSlots{}, pass, arg, coarse_parity,
                            fine_parity, energy, nodes, at, begin, end, acc, eacc, n_child, who);
    }
    if (params->storage == LBM_STORAGE_FX64) {
        return reflux_range(*t, *f, lbm::StorageFx64(params->frac), pass, arg, coarse_parity,
                            fine_parity, energy, nodes, at, begin, end, acc, eacc, n_child, who);
    }
    return reflux_range(*t, *f, lbm::StorageFp64{}, pass, arg, coarse_parity, fine_parity, energy,
                        nodes, at, begin, end, acc, eacc, n_child, who);
}

extern "C" int32_t lbm_pool_cpu_comp_moved_fine(const lbm_pool_comp_fields* f, int32_t sub,
                                                int32_t fine_parity,
                                                const lbm_pool_moved_iface* ifaces,
                                                uint64_t begin, uint64_t end, double* acc,
                                                int64_t* eacc, const lbm_comp_params* params) {
    const char* who = "lbm_pool_cpu_comp_moved_fine";
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (sub != 0 && sub != 1) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: sub step %d", who, sub);
    }
    if (int rc = check_comp(params, who)) return rc;
    if (begin == end) return LBM_OK;
    if (!ifaces || !acc || !eacc) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list or accumulator is null", who);
    }
    const bool energy = lbm::comp::dual(*params);
    if (params->storage == LBM_STORAGE_INT64) {
        return moved_fine_range(*f, lbm::pool::CompIntSlots{}, sub, fine_parity, energy, ifaces,
                                begin, end, acc, eacc, who);
    }
    if (params->storage == LBM_STORAGE_FX64) {
        return moved_fine_range(*f, lbm::StorageFx64(params->frac), sub, fine_parity, energy,
                                ifaces, begin, end, acc, eacc, who);
    }
    return moved_fine_range(*f, lbm::StorageFp64{}, sub, fine_parity, energy, ifaces, begin, end,
                            acc, eacc, who);
}

extern "C" int32_t lbm_pool_cpu_comp_moved_coarse(const lbm_pool_comp_fields* f,
                                                  int32_t coarse_parity, const int64_t* slots,
                                                  uint64_t begin, uint64_t end, double* acc,
                                                  int64_t* eacc, const lbm_comp_params* params) {
    const char* who = "lbm_pool_cpu_comp_moved_coarse";
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (int rc = check_comp(params, who)) return rc;
    if (begin == end) return LBM_OK;
    if (!slots || !acc || !eacc) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list or accumulator is null", who);
    }
    const bool energy = lbm::comp::dual(*params);
    if (params->storage == LBM_STORAGE_INT64) {
        return moved_coarse_range(*f, lbm::pool::CompIntSlots{}, coarse_parity, energy, slots,
                                  begin, end, acc, eacc, who);
    }
    if (params->storage == LBM_STORAGE_FX64) {
        return moved_coarse_range(*f, lbm::StorageFx64(params->frac), coarse_parity, energy, slots,
                                  begin, end, acc, eacc, who);
    }
    return moved_coarse_range(*f, lbm::StorageFp64{}, coarse_parity, energy, slots, begin, end,
                              acc, eacc, who);
}

extern "C" int32_t lbm_pool_cpu_comp_cover_make(const lbm_pool_comp_fields* f, int32_t fine_parity,
                                                const lbm_pool_cover_place* places,
                                                uint64_t begin, uint64_t end,
                                                const lbm_comp_params* fine,
                                                const lbm_comp_params* coarse, uint32_t n_child,
                                                const lbm_pool_cover_rows* rows) {
    const char* who = "lbm_pool_cpu_comp_cover_make";
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_even(f, fine_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (int rc = check_comp(fine, who)) return rc;
    if (int rc = check_comp(coarse, who)) return rc;
    if (int rc = check_origin(f, fine, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (int rc = check_levels(fine, coarse, who)) return rc;
    if (n_child == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child 0", who);
    if (begin == end) return LBM_OK;
    if (int rc = check_cover(places, rows, coarse, who)) return rc;
    if (fine->storage == LBM_STORAGE_INT64) {
        return cover_make_range(*f, lbm::pool::CompIntSlots{}, *fine, *coarse, fine_parity, places,
                                begin, end, n_child, *rows, who);
    }
    if (fine->storage == LBM_STORAGE_FX64) {
        return cover_make_range(*f, lbm::StorageFx64(fine->frac), *fine, *coarse, fine_parity,
                                places, begin, end, n_child, *rows, who);
    }
    return cover_make_range(*f, lbm::StorageFp64{}, *fine, *coarse, fine_parity, places, begin, end,
                            n_child, *rows, who);
}

extern "C" int32_t lbm_pool_cpu_comp_cover_put(const lbm_pool_comp_fields* f, int32_t coarse_parity,
                                               const lbm_pool_cover_place* places, uint64_t begin,
                                               uint64_t end, const lbm_comp_params* params,
                                               const lbm_pool_cover_rows* rows) {
    const char* who = "lbm_pool_cpu_comp_cover_put";
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (int rc = check_comp(params, who)) return rc;
    if (int rc = check_origin(f, params, who)) return rc;
    if (begin == end) return LBM_OK;
    if (int rc = check_cover(places, rows, params, who)) return rc;
    if (params->storage == LBM_STORAGE_INT64) {
        return cover_put_range(*f, lbm::pool::CompIntSlots{}, *params, coarse_parity, places, begin,
                               end, *rows, who);
    }
    if (params->storage == LBM_STORAGE_FX64) {
        return cover_put_range(*f, lbm::StorageFx64(params->frac), *params, coarse_parity, places,
                               begin, end, *rows, who);
    }
    return cover_put_range(*f, lbm::StorageFp64{}, *params, coarse_parity, places, begin, end,
                           *rows, who);
}

extern "C" int32_t lbm_pool_cpu_comp_move(const lbm_pool_tree_view* t,
                                          const lbm_pool_comp_fields* f,
                                          const lbm_nbr_t* nbr_old, const uint64_t* list,
                                          uint64_t begin, uint64_t end,
                                          const lbm_comp_params* self,
                                          const lbm_comp_params* coarse,
                                          const lbm_comp_params* finer, uint32_t n_child,
                                          uint64_t* out_fallback) {
    const char* who = "lbm_pool_cpu_comp_move";
    if (!out_fallback || !t) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out_fallback = 0;
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (int rc = check_comp(self, who)) return rc;
    if (int rc = check_comp(coarse, who)) return rc;
    if (int rc = check_comp(finer, who)) return rc;
    if (int rc = check_origin(f, self, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (int rc = check_origin(f, finer, who)) return rc;
    if (self->storage != finer->storage || self->frac != finer->frac ||
        self->storage != coarse->storage || self->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (n_child == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child 0", who);
    if (begin == end) return LBM_OK;
    if (!nbr_old) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the old rows are null", who);
    const lbm::nbr_t* rows = reinterpret_cast<const lbm::nbr_t*>(nbr_old);
    if (self->storage == LBM_STORAGE_INT64) {
        return move_range(*t, *f, rows, lbm::pool::CompIntSlots{}, *self, *coarse, *finer,
                          n_child, list, begin, end, out_fallback, who);
    }
    if (self->storage == LBM_STORAGE_FX64) {
        return move_range(*t, *f, rows, lbm::StorageFx64(self->frac), *self, *coarse, *finer,
                          n_child, list, begin, end, out_fallback, who);
    }
    return move_range(*t, *f, rows, lbm::StorageFp64{}, *self, *coarse, *finer, n_child, list,
                      begin, end, out_fallback, who);
}

extern "C" int32_t lbm_pool_cpu_comp_conserve(const lbm_pool_tree_view* t,
                                              const lbm_pool_comp_fields* f,
                                              const uint64_t* list, uint64_t begin,
                                              uint64_t end, const lbm_comp_params* fine,
                                              const lbm_comp_params* coarse) {
    const char* who = "lbm_pool_cpu_comp_conserve";
    if (!t) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: tree is null", who);
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (int rc = check_comp(fine, who)) return rc;
    if (int rc = check_comp(coarse, who)) return rc;
    if (int rc = check_origin(f, fine, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (fine->storage != coarse->storage || fine->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (begin == end) return LBM_OK;
    if (fine->storage == LBM_STORAGE_INT64) {
        return conserve_range(*t, *f, lbm::pool::CompIntSlots{}, *fine, *coarse, list, begin,
                              end, who);
    }
    if (fine->storage == LBM_STORAGE_FX64) {
        return conserve_range(*t, *f, lbm::StorageFx64(fine->frac), *fine, *coarse, list, begin,
                              end, who);
    }
    return conserve_range(*t, *f, lbm::StorageFp64{}, *fine, *coarse, list, begin, end, who);
}

// ------------------------------------------------------------- the wall stages (W4, 14.21)

extern "C" int32_t lbm_pool_cpu_comp_wall_view(const lbm_pool_comp_fields* f, int32_t parity,
                                               uint64_t n_patches, lbm_comp_view* out) {
    const char* who = "lbm_pool_cpu_comp_wall_view";
    if (int rc = check_fields(f, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    if (!f->wall_mask) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the fields have no wall mask", who);
    }
    if (n_patches > f->n_slots) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a wall table of %llu patches, %llu slots",
                              who, (unsigned long long)n_patches, (unsigned long long)f->n_slots);
    }
    *out = lbm::pool::comp_wall_view(*f, f->nbr, parity, n_patches);
    return LBM_OK;
}
