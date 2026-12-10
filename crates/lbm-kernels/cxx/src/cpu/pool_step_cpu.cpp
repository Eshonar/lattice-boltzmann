// CPU entry points of the multi-level step on the slots of a node pool (docs/spec/amr_pool.md
// section 13): argument checks and the loop over one range. The element functions are
// lbm/pool_step.h, shared with the GPU build; the Rust driver splits the lists over threads.
// Phases (a) and (b) are lbm_cpu_macro_list and lbm_cpu_collide_push_list on a level view of
// the fields.
#include <cstring>

#include "lbm/error.h"
#include "lbm/params.h"
#include "lbm/pool_step.h"
#include "lbm_pool_step.h"

namespace {

int check_params(const lbm_params* p, lbm::Params& out, const char* who) {
    if (int rc = lbm::params_from_c(p, out, who)) return rc;
    if (p->storage == LBM_STORAGE_INT64) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: integer arithmetic is not supported by the level coupling yet",
                              who);
    }
    return LBM_OK;
}

int check_fields(const lbm_pool_step_fields* f, bool nbr, bool role, const char* who) {
    if (!f) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: fields are null", who);
    if (!f->f[0] || !f->f[1] || !f->m || !f->flags || (nbr && !f->nbr) ||
        (role && !f->slot_role)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (f->f[0] == f->f[1]) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: F0 and F1 are the same buffer", who);
    }
    return LBM_OK;
}

// A force with LBM_FORCE_FIELD reads the cell centres from the slot origins.
int check_origin(const lbm_pool_step_fields* f, const lbm_params* p, const char* who) {
    if ((p->force.kind & LBM_FORCE_FIELD) != 0 && f->origin == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the force depends on the position and the fields have no slot origins",
                              who);
    }
    return LBM_OK;
}

int check_parity(int32_t p, const char* who) {
    if (p != 0 && p != 1) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: parity %d", who, p);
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

template <class S>
int prolong_range(const lbm_pool_step_fields& f, const S& st, const lbm::Params& fine,
                  const lbm::Params& coarse, int par, const uint64_t* slots,
                  const uint64_t* nodes, const int64_t* src, uint64_t begin, uint64_t end,
                  uint64_t* out_fallback, const char* who) {
    uint64_t fallback = 0;
    for (uint64_t i = begin; i < end; ++i) {
        const int64_t dst = (int64_t)slots[i];
        if (!lbm::pool::prolong_ok(f, dst, src[i])) return outside(i, "(ghost) reads or writes", who);
        const uint8_t oct = (uint8_t)(nodes[i] % lbm::pool::CHILDREN);
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            if (!lbm::pool::step_prolong_cell(f, f.nbr, st, fine, coarse, par, dst, src[i], oct, c)) {
                ++fallback;
            }
        }
    }
    *out_fallback = fallback;
    return LBM_OK;
}

template <class S>
int restrict_range(const lbm_pool_step_fields& f, const S& st, const lbm::Params& fine,
                   const lbm::Params& coarse, int fpar, int cpar, const uint64_t* slots,
                   const int64_t* children, uint64_t begin, uint64_t end, const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        const int64_t dst = (int64_t)slots[i];
        const int64_t* kids = children + i * lbm::pool::CHILDREN;
        if (!lbm::pool::restrict_ok(f, dst, kids)) return outside(i, "(covered) reads or writes", who);
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::step_restrict_cell(f, st, fine, coarse, fpar, cpar, dst, kids, c);
        }
    }
    return LBM_OK;
}

template <class S>
int reflux_range(const lbm_pool_tree_view& t, const lbm_pool_step_fields& f, const S& st,
                 int pass, int arg, int cpar, int fpar, const uint64_t* nodes, uint64_t begin,
                 uint64_t end, double* acc, const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        const lbm::pool::Interface it = lbm::pool::interface_of(t, f, nodes[i]);
        if (!it.valid) return outside(i, "(interface) reads or writes", who);
        double* a = acc + i * (uint64_t)lbm::REFLUX_K * lbm::PATCH_CELLS;
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::step_reflux_cell(f, f.nbr, st, pass, arg, cpar, fpar, it, a, c);
        }
    }
    return LBM_OK;
}

template <class S>
int conserve_range(const lbm_pool_tree_view& t, const lbm_pool_step_fields& f, const S& st,
                   const lbm::Params& fine, const lbm::Params& coarse, int par,
                   const uint64_t* list, uint64_t begin, uint64_t end, const char* who) {
    for (uint64_t i = begin; i < end; ++i) {
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, list ? list[i] : i, f.n_slots);
        if (!m.valid) return outside(i, "(move) reads or writes", who);
        if (m.kind != lbm::pool::MOVE_PROLONG) continue;
        lbm::pool::BlockFix x[lbm::pool::CHILDREN];
        for (uint32_t b = 0; b < (uint32_t)lbm::pool::CHILDREN; ++b) {
            x[b] = lbm::pool::conserve_block(f.f[par], f.flags, f.origin, st, fine, coarse, m, b);
        }
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::conserve_apply(f.f[par], f.flags, f.origin, st, fine, m,
                                      x[lbm::pool::conserve_block_of(c)], c);
        }
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_cpu_step_prolong(const lbm_pool_step_fields* f, int32_t fine_parity,
                                             const uint64_t* slots, const uint64_t* nodes,
                                             const int64_t* src, uint64_t begin, uint64_t end,
                                             const lbm_params* fine, const lbm_params* coarse,
                                             uint64_t* out_fallback) {
    const char* who = "lbm_pool_cpu_step_prolong";
    if (!out_fallback) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out_fallback = 0;
    if (int rc = check_fields(f, true, false, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (begin == end) return LBM_OK;
    if (!slots || !nodes || !src) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list is null", who);
    lbm::Params prm{}, cprm{};
    if (int rc = check_params(fine, prm, who)) return rc;
    if (int rc = check_params(coarse, cprm, who)) return rc;
    if (int rc = check_origin(f, fine, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (fine->storage == LBM_STORAGE_FX64) {
        return prolong_range(*f, lbm::StorageFx64(fine->frac), prm, cprm, fine_parity, slots, nodes,
                             src, begin, end, out_fallback, who);
    }
    return prolong_range(*f, lbm::StorageFp64{}, prm, cprm, fine_parity, slots, nodes, src, begin,
                         end, out_fallback, who);
}

extern "C" int32_t lbm_pool_cpu_step_restrict(const lbm_pool_step_fields* f, int32_t fine_parity,
                                              int32_t coarse_parity, const uint64_t* slots,
                                              const int64_t* children, uint64_t begin,
                                              uint64_t end, const lbm_params* fine,
                                              const lbm_params* coarse) {
    const char* who = "lbm_pool_cpu_step_restrict";
    if (int rc = check_fields(f, false, false, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (begin == end) return LBM_OK;
    if (!slots || !children) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list is null", who);
    lbm::Params fp{}, cp{};
    if (int rc = check_params(fine, fp, who)) return rc;
    if (int rc = check_params(coarse, cp, who)) return rc;
    if (int rc = check_origin(f, fine, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (fine->storage != coarse->storage || fine->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (fine->storage == LBM_STORAGE_FX64) {
        return restrict_range(*f, lbm::StorageFx64(fine->frac), fp, cp, fine_parity, coarse_parity,
                              slots, children, begin, end, who);
    }
    return restrict_range(*f, lbm::StorageFp64{}, fp, cp, fine_parity, coarse_parity, slots,
                          children, begin, end, who);
}

extern "C" int32_t lbm_pool_cpu_step_reflux(const lbm_pool_tree_view* t,
                                            const lbm_pool_step_fields* f, int32_t pass,
                                            int32_t arg, int32_t coarse_parity,
                                            int32_t fine_parity, const uint64_t* nodes,
                                            uint64_t begin, uint64_t end, double* acc,
                                            const lbm_params* params) {
    const char* who = "lbm_pool_cpu_step_reflux";
    if (!t) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: tree is null", who);
    if (int rc = check_fields(f, true, true, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (pass != LBM_POOL_REFLUX_COARSE && pass != LBM_POOL_REFLUX_FINE &&
        pass != LBM_POOL_REFLUX_APPLY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d", who, pass);
    }
    if (pass == LBM_POOL_REFLUX_FINE && arg != 0 && arg != 1) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: sub step %d", who, arg);
    }
    if (pass == LBM_POOL_REFLUX_APPLY) arg = arg != 0 ? 1 : 0;
    if (begin == end) return LBM_OK;
    if (!nodes || !acc || !t->state || !t->role || !t->child || !t->data || !t->need) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a buffer is null", who);
    }
    lbm::Params prm{};
    if (int rc = check_params(params, prm, who)) return rc;
    if (params->storage == LBM_STORAGE_FX64) {
        return reflux_range(*t, *f, lbm::StorageFx64(params->frac), pass, arg, coarse_parity,
                            fine_parity, nodes, begin, end, acc, who);
    }
    return reflux_range(*t, *f, lbm::StorageFp64{}, pass, arg, coarse_parity, fine_parity, nodes,
                        begin, end, acc, who);
}

extern "C" int32_t lbm_pool_cpu_step_copy(const lbm_pool_step_fields* f, int32_t from, int32_t to,
                                          const uint64_t* slots, uint64_t begin, uint64_t end) {
    const char* who = "lbm_pool_cpu_step_copy";
    if (int rc = check_fields(f, false, false, who)) return rc;
    if (int rc = check_parity(from, who)) return rc;
    if (int rc = check_parity(to, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (begin == end || from == to) return LBM_OK;
    if (!slots) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the list is null", who);
    const size_t row = (size_t)lbm::F_PER_PATCH * 8;
    for (uint64_t i = begin; i < end; ++i) {
        if (slots[i] >= f->n_slots) return outside(i, "(copy)", who);
        std::memcpy(static_cast<char*>(f->f[to]) + slots[i] * row,
                    static_cast<const char*>(f->f[from]) + slots[i] * row, row);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_step_conserve(const lbm_pool_tree_view* t,
                                              const lbm_pool_step_fields* f, int32_t parity,
                                              const uint64_t* list, uint64_t begin,
                                              uint64_t end, const lbm_params* fine,
                                              const lbm_params* coarse) {
    const char* who = "lbm_pool_cpu_step_conserve";
    if (!t) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: tree is null", who);
    if (int rc = check_fields(f, false, false, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (begin == end) return LBM_OK;
    if (!t->state || !t->child || !t->parent || !t->data) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a buffer is null", who);
    }
    lbm::Params fp{}, cp{};
    if (int rc = check_params(fine, fp, who)) return rc;
    if (int rc = check_params(coarse, cp, who)) return rc;
    if (int rc = check_origin(f, fine, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (fine->storage != coarse->storage || fine->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (fine->storage == LBM_STORAGE_FX64) {
        return conserve_range(*t, *f, lbm::StorageFx64(fine->frac), fp, cp, parity, list, begin,
                              end, who);
    }
    return conserve_range(*t, *f, lbm::StorageFp64{}, fp, cp, parity, list, begin, end, who);
}

// ------------------------------------------------------------------ several devices (13.9)

extern "C" int32_t lbm_pool_cpu_step_owners(const lbm_pool_tree_view* t, uint8_t* owner,
                                            uint64_t n_slots, const uint64_t* nodes,
                                            const uint64_t* slots, uint64_t begin,
                                            uint64_t end) {
    const char* who = "lbm_pool_cpu_step_owners";
    if (!t || !owner) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = check_range(begin, end, who)) return rc;
    if (begin == end) return LBM_OK;
    if (!nodes || !slots || !t->level || !t->key) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list or tree array is null", who);
    }
    for (uint64_t i = begin; i < end; ++i) {
        if (nodes[i] >= t->n_nodes) return outside(i, "(owner) names a node", who);
        if (slots[i] < n_slots) owner[slots[i]] = (uint8_t)lbm::pool::owner(*t, nodes[i]);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_pool_cpu_step_merge(const lbm_pool_step_fields* f, const uint8_t* owner,
                                           int32_t parity, uint32_t sender,
                                           const uint64_t* slots, uint64_t begin, uint64_t end,
                                           const void* packed) {
    const char* who = "lbm_pool_cpu_step_merge";
    if (int rc = check_fields(f, true, false, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    if (int rc = check_range(begin, end, who)) return rc;
    if (begin == end) return LBM_OK;
    if (!owner || !slots || !packed) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    const uint64_t* rows = static_cast<const uint64_t*>(packed);
    for (uint64_t i = begin; i < end; ++i) {
        if (slots[i] >= f->n_slots) return outside(i, "(merge)", who);
        const uint64_t* row = rows + i * (uint64_t)lbm::F_PER_PATCH;
        for (uint32_t c = 0; c < (uint32_t)lbm::PATCH_CELLS; ++c) {
            lbm::pool::merge_cell(*f, f->nbr, owner, sender, parity, (size_t)slots[i], row, c);
        }
    }
    return LBM_OK;
}
