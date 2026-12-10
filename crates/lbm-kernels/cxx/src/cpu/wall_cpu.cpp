// CPU entry points of the wall kernels (lbm_wall.h).
#include "lbm/error.h"
#include "lbm/wall.h"
#include "lbm_wall.h"

extern "C" int32_t lbm_cpu_wall_math_eval(int32_t fn, double kappa, double b, const double* in,
                                          double* out, uint32_t n) {
    if (!in || !out || fn < LBM_WALL_MATH_EXP || fn > LBM_WALL_MATH_ASIN) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_cpu_wall_math_eval: invalid argument");
    }
    const lbm::wall::Spalding s{kappa, b};
    const int32_t k = lbm::wall::math_inputs(fn);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = lbm::wall::math_eval(fn, s, in + (size_t)i * k);
    }
    return LBM_OK;
}

// ---------------------------------------------------------------- W1: wall-node level

#include <cstring>
#include <vector>

#include "lbm/wall_level.h"

struct lbm_wall_cpu {
    lbm_wall_table counts; // the counts of the table; its pointers name the arrays below
#define LBM_WALL_MEMBER(type, name, len) std::vector<type> name;
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_MEMBER)
#undef LBM_WALL_MEMBER
    // Patch and secondary F, [cur] is the source. The patch buffers f and m are allocated at
    // the first call that uses them (none of the _on calls does).
    std::vector<double> f[2], s[2];
    std::vector<double> m, sm, post, refl, u_tau, t_dir, x, exch, fric, dm, drho, nu_t, carry;
    // wall elements: reflected values [n_surfels][27] and stress [n_surfels][3] (K4s)
    std::vector<double> sf_refl, sf_phi;
    // AA mode (W3b): F of every node in node order, [n][27] each, [cur] is the source.
    std::vector<double> nf[2];
    bool aa = false;
    int cur = 0;
};

namespace {

lbm::wall::Table table_view(const lbm_wall_cpu& w) {
    lbm::wall::Table t;
    t.n = w.counts.n_nodes;
    t.n_surfels = w.counts.n_surfels;
#define LBM_WALL_VIEW(type, name, len) t.name = w.name.data();
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_VIEW)
#undef LBM_WALL_VIEW
    return t;
}

// The level's own patch buffers, allocated now if missing.
void ensure_own(lbm_wall_cpu& w) {
    if (!w.m.empty() || lbm::wall::patch_m_len(w.counts) == 0) return;
    for (int k = 0; k < 2; ++k) w.f[k].assign(lbm::wall::patch_f_len(w.counts), 0.0);
    w.m.assign(lbm::wall::patch_m_len(w.counts), 0.0);
}

lbm::wall::Buffers buffers_view(lbm_wall_cpu& w) {
    lbm::wall::Buffers b;
    b.f_src = w.f[w.cur].data();
    b.f_dst = w.f[1 - w.cur].data();
    b.s_src = w.s[w.cur].data();
    b.s_dst = w.s[1 - w.cur].data();
    b.m = w.m.data();
    b.s_m = w.sm.data();
    b.post = w.post.data();
    b.refl = w.refl.data();
    b.u_tau = w.u_tau.data();
    b.t_dir = w.t_dir.data();
    b.x = w.x.data();
    b.exch = w.exch.data();
    b.fric = w.fric.data();
    b.dm = w.dm.data();
    b.drho = w.drho.data();
    b.nu_t = w.nu_t.data();
    b.carry = w.carry.data();
    b.sf_refl = w.sf_refl.data();
    b.sf_phi = w.sf_phi.data();
    b.aa = lbm::wall::AA_NONE;
    b.nbr = nullptr;
    return b;
}

// The node-ordered buffer `buf` of a level, or null for F and M (stored by slot).
std::vector<double>* node_buffer(lbm_wall_cpu& w, int32_t buf) {
    switch (buf) {
    case LBM_WALL_BUF_POST: return &w.post;
    case LBM_WALL_BUF_REFL: return &w.refl;
    case LBM_WALL_BUF_U_TAU: return &w.u_tau;
    case LBM_WALL_BUF_T_DIR: return &w.t_dir;
    case LBM_WALL_BUF_X: return &w.x;
    case LBM_WALL_BUF_EXCHANGE: return &w.exch;
    case LBM_WALL_BUF_FRICTION: return &w.fric;
    case LBM_WALL_BUF_DM: return &w.dm;
    case LBM_WALL_BUF_DRHO: return &w.drho;
    case LBM_WALL_BUF_NU_T: return &w.nu_t;
    case LBM_WALL_BUF_CARRY: return &w.carry;
    default: return nullptr;
    }
}

lbm::wall::StepParams step_params(const lbm_wall_params& p) {
    lbm::wall::StepParams sp;
    sp.prm.nu = p.nu;
    sp.prm.r_zeta = p.r_zeta;
    sp.prm.omega2 = p.omega2;
    sp.prm.sigma = p.sigma;
    sp.prm.c_wale = p.c_wale;
    sp.prm.force = p.force;
    sp.prm.use_grad = p.use_grad;
    sp.prm.pad = 0;
    sp.law = lbm::wall::Spalding{p.kappa, p.b};
    return sp;
}

} // namespace

extern "C" int32_t lbm_wall_cpu_create(const lbm_wall_table* table, lbm_wall_cpu** out) {
    const char* who = "lbm_wall_cpu_create";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    *out = nullptr;
    const int rc = lbm::wall::check_table(table, who);
    if (rc != LBM_OK) return rc;
    lbm_wall_cpu* w = new lbm_wall_cpu();
    w->counts = *table;
    const size_t n = (size_t)table->n_nodes, links = (size_t)table->n_links,
                 col = (size_t)table->n_collected, edges = (size_t)table->n_edges,
                 rows = (size_t)table->n_rows, surf = (size_t)table->n_surfels,
                 se = (size_t)table->n_surfel_entries, ne = (size_t)table->n_node_entries;
#define LBM_WALL_COPY(type, name, len)                                                       \
    w->name.assign(table->name, table->name + (len));                                        \
    w->counts.name = w->name.data();
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_COPY)
#undef LBM_WALL_COPY
    for (int k = 0; k < 2; ++k) w->s[k].assign(lbm::wall::sec_f_len(*table), 0.0);
    w->sm.assign(lbm::wall::sec_m_len(*table), 0.0);
    w->post.assign(n * lbm::Q, 0.0);
    w->refl.assign(n * lbm::Q, 0.0);
    w->u_tau.assign(n, 0.0);
    w->t_dir.assign(n * 3, 0.0);
    w->x.assign(n * 3, 0.0);
    w->exch.assign(n * 3, 0.0);
    w->fric.assign(n * 3, 0.0);
    w->dm.assign(n, 0.0);
    w->drho.assign(n, 0.0);
    w->nu_t.assign(n, 0.0);
    w->carry.assign(n, 0.0);
    w->sf_refl.assign(surf * lbm::Q, 0.0);
    w->sf_phi.assign(surf * 3, 0.0);
    *out = w;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_cpu_destroy(lbm_wall_cpu* level) {
    delete level;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_cpu_set(lbm_wall_cpu* level, int32_t buf, const double* src,
                                    uint64_t values) {
    const char* who = "lbm_wall_cpu_set";
    const int width = lbm::wall::buf_width(buf);
    if (!level || !src || width == 0 ||
        values != (uint64_t)level->counts.n_nodes * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    const lbm_wall_table& t = level->counts;
    ensure_own(*level);
    const lbm::StorageFp64 fp;
    switch (buf) {
    case LBM_WALL_BUF_F:
        lbm::wall::scatter(t, width, fp, src, level->f[level->cur].data(),
                           level->s[level->cur].data());
        break;
    case LBM_WALL_BUF_F_DST:
        lbm::wall::scatter(t, width, fp, src, level->f[1 - level->cur].data(),
                           level->s[1 - level->cur].data());
        break;
    case LBM_WALL_BUF_M:
        lbm::wall::scatter(t, width, fp, src, level->m.data(), level->sm.data());
        break;
    default: std::memcpy(node_buffer(*level, buf)->data(), src, values * sizeof(double));
    }
    return LBM_OK;
}

extern "C" int32_t lbm_wall_cpu_get(const lbm_wall_cpu* level, int32_t buf, double* dst,
                                    uint64_t values) {
    const char* who = "lbm_wall_cpu_get";
    const int width = lbm::wall::buf_width(buf);
    if (!level || !dst || width == 0 ||
        values != (uint64_t)level->counts.n_nodes * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    const lbm_wall_table& t = level->counts;
    lbm_wall_cpu& w = const_cast<lbm_wall_cpu&>(*level);
    ensure_own(w);
    const lbm::StorageFp64 fp;
    switch (buf) {
    case LBM_WALL_BUF_F:
        lbm::wall::gather(t, width, fp, w.f[w.cur].data(), w.s[w.cur].data(), dst);
        break;
    case LBM_WALL_BUF_F_DST:
        lbm::wall::gather(t, width, fp, w.f[1 - w.cur].data(), w.s[1 - w.cur].data(), dst);
        break;
    case LBM_WALL_BUF_M: lbm::wall::gather(t, width, fp, w.m.data(), w.sm.data(), dst); break;
    default: std::memcpy(dst, node_buffer(w, buf)->data(), values * sizeof(double));
    }
    return LBM_OK;
}

extern "C" int32_t lbm_wall_cpu_stage(lbm_wall_cpu* level, int32_t stage,
                                      const lbm_wall_params* params, uint64_t begin,
                                      uint64_t end) {
    const char* who = "lbm_wall_cpu_stage";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    if (stage == LBM_WALL_STAGE_SWAP) {
        level->cur = 1 - level->cur;
        return LBM_OK;
    }
    if (!params || stage < LBM_WALL_STAGE_MACRO || stage > LBM_WALL_STAGE_GATHER ||
        begin > end || end > (uint64_t)level->counts.n_nodes) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    if (params->storage != LBM_STORAGE_FP64) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the level's own buffers hold fp64 slots only", who);
    }
    if (params->aa_step != LBM_WALL_AA_NONE || level->aa) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the level's own buffers are two F buffers (not AA)", who);
    }
    ensure_own(*level);
    const lbm::wall::Table t = table_view(*level);
    const lbm::wall::Buffers b = buffers_view(*level);
    const lbm::wall::StepParams sp = step_params(*params);
    const lbm::StorageFp64 fp;
    if (stage == LBM_WALL_STAGE_REFLECT) lbm::wall::k4_surfels(t, b, fp, 0, t.n_surfels);
    for (uint64_t i = begin; i < end; ++i) lbm::wall::run_stage(stage, t, b, sp, fp, (int64_t)i);
    return LBM_OK;
}

// ---------------------------------------------------------------- W2: on a regular level

namespace {

int check_on(const lbm_wall_cpu* level, const lbm_level_view* on, const char* who) {
    if (!level || !on) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if ((int64_t)on->n_patches != level->counts.n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the level has %llu patches, the wall table %lld", who,
                              (unsigned long long)on->n_patches,
                              (long long)level->counts.n_patches);
    }
    return LBM_OK;
}

// The patch buffer of `on` that holds `buf` (F: F_src, F_DST: F_dst, M) and the wall level's
// secondary buffer beside it; null for the node buffers.
void* level_buffer(const lbm_level_view* on, lbm_wall_cpu& w, int32_t buf, void** sec) {
    switch (buf) {
    case LBM_WALL_BUF_F: *sec = w.s[w.cur].data(); return const_cast<void*>(on->f_src);
    case LBM_WALL_BUF_F_DST: *sec = w.s[1 - w.cur].data(); return on->f_dst;
    case LBM_WALL_BUF_M: *sec = w.sm.data(); return on->m;
    default: *sec = nullptr; return nullptr;
    }
}

// AA mode: the node buffer that holds F (the source) or F_DST; null otherwise.
std::vector<double>* aa_f_buffer(lbm_wall_cpu& w, int32_t buf) {
    if (!w.aa) return nullptr;
    if (buf == LBM_WALL_BUF_F) return &w.nf[w.cur];
    if (buf == LBM_WALL_BUF_F_DST) return &w.nf[1 - w.cur];
    return nullptr;
}

} // namespace

extern "C" int32_t lbm_wall_cpu_set_on(lbm_wall_cpu* level, const lbm_level_view* on,
                                       int32_t storage, int32_t frac, int32_t buf,
                                       const double* src, uint64_t values) {
    const char* who = "lbm_wall_cpu_set_on";
    if (int rc = check_on(level, on, who)) return rc;
    if (int rc = lbm::wall::check_wall_storage(storage, frac, who)) return rc;
    const int width = lbm::wall::buf_width(buf);
    if (!src || width == 0 || values != (uint64_t)level->counts.n_nodes * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    const lbm_wall_table& t = level->counts;
    if (std::vector<double>* nf = aa_f_buffer(*level, buf)) {
        lbm::wall::with_f_codec(storage, frac, [&](const auto& st) {
            lbm::wall::scatter_nodes(values, st, src, nf->data());
        });
        return LBM_OK;
    }
    void* sec;
    void* patch = level_buffer(on, *level, buf, &sec);
    if (!patch) {
        std::memcpy(node_buffer(*level, buf)->data(), src, values * sizeof(double));
    } else if (buf == LBM_WALL_BUF_M) {
        lbm::wall::with_m_codec(storage, frac, [&](const auto& st) {
            lbm::wall::scatter(t, width, st, src, patch, sec);
        });
    } else {
        lbm::wall::with_f_codec(storage, frac, [&](const auto& st) {
            lbm::wall::scatter(t, width, st, src, patch, sec);
        });
    }
    return LBM_OK;
}

extern "C" int32_t lbm_wall_cpu_get_on(const lbm_wall_cpu* level, const lbm_level_view* on,
                                       int32_t storage, int32_t frac, int32_t buf, double* dst,
                                       uint64_t values) {
    const char* who = "lbm_wall_cpu_get_on";
    if (int rc = check_on(level, on, who)) return rc;
    if (int rc = lbm::wall::check_wall_storage(storage, frac, who)) return rc;
    const int width = lbm::wall::buf_width(buf);
    if (!dst || width == 0 || values != (uint64_t)level->counts.n_nodes * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    lbm_wall_cpu& w = const_cast<lbm_wall_cpu&>(*level);
    if (const std::vector<double>* nf = aa_f_buffer(w, buf)) {
        lbm::wall::with_f_codec(storage, frac, [&](const auto& st) {
            lbm::wall::gather_nodes(values, st, nf->data(), dst);
        });
        return LBM_OK;
    }
    void* sec;
    const void* patch = level_buffer(on, w, buf, &sec);
    if (!patch) {
        std::memcpy(dst, node_buffer(w, buf)->data(), values * sizeof(double));
    } else if (buf == LBM_WALL_BUF_M) {
        lbm::wall::with_m_codec(storage, frac, [&](const auto& st) {
            lbm::wall::gather(w.counts, width, st, patch, sec, dst);
        });
    } else {
        lbm::wall::with_f_codec(storage, frac, [&](const auto& st) {
            lbm::wall::gather(w.counts, width, st, patch, sec, dst);
        });
    }
    return LBM_OK;
}

extern "C" int32_t lbm_wall_cpu_stage_on(lbm_wall_cpu* level, const lbm_level_view* on,
                                         int32_t stage, const lbm_wall_params* params,
                                         uint64_t begin, uint64_t end) {
    const char* who = "lbm_wall_cpu_stage_on";
    if (int rc = check_on(level, on, who)) return rc;
    if (stage == LBM_WALL_STAGE_SWAP) {
        level->cur = 1 - level->cur;
        return LBM_OK;
    }
    if (!params || stage < LBM_WALL_STAGE_MACRO || stage > LBM_WALL_STAGE_GATHER ||
        begin > end || end > (uint64_t)level->counts.n_nodes) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    if (int rc = lbm::wall::check_wall_params(*params, who)) return rc;
    if ((params->aa_step != LBM_WALL_AA_NONE) != level->aa) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: aa_step %d on a wall level %s AA mode",
                              who, params->aa_step, level->aa ? "in" : "not in");
    }
    const lbm::wall::Table t = table_view(*level);
    lbm::wall::Buffers b = buffers_view(*level);
    b.f_src = on->f_src;
    b.f_dst = on->f_dst;
    b.m = on->m;
    if (level->aa) {
        // one F buffer on the level (its view's f_dst is not used), the nodes' own in nf
        b.f_dst = const_cast<void*>(on->f_src);
        b.s_src = level->nf[level->cur].data();
        b.s_dst = level->nf[1 - level->cur].data();
        b.aa = params->aa_step;
        b.nbr = on->nbr;
    }
    const lbm::wall::StepParams sp = step_params(*params);
    if (params->storage == LBM_STORAGE_INT64) {
        const lbm_int_consts& k = *params->int_consts;
        if (stage == LBM_WALL_STAGE_REFLECT) {
            lbm::wall::k4_surfels(t, b, lbm::StorageFx64(k.s), 0, t.n_surfels);
        }
        uint32_t flags = 0;
        for (uint64_t i = begin; i < end; ++i) {
            switch (k.check) {
            case LBM_CHECK_NONE:
                flags |= lbm::wall::run_stage_int<LBM_CHECK_NONE>(stage, t, b, sp, k, (int64_t)i);
                break;
            case LBM_CHECK_RANGE:
                flags |= lbm::wall::run_stage_int<LBM_CHECK_RANGE>(stage, t, b, sp, k, (int64_t)i);
                break;
            default:
                flags |= lbm::wall::run_stage_int<LBM_CHECK_FULL>(stage, t, b, sp, k, (int64_t)i);
                break;
            }
        }
        if (params->overflow) *params->overflow |= flags;
        return LBM_OK;
    }
    if (stage == LBM_WALL_STAGE_REFLECT) {
        lbm::wall::k4_surfels(t, b, lbm::StorageFp64{}, 0, t.n_surfels);
    }
    lbm::wall::with_f_codec(params->storage, params->frac, [&](const auto& st) {
        for (uint64_t i = begin; i < end; ++i) lbm::wall::run_stage(stage, t, b, sp, st, (int64_t)i);
    });
    return LBM_OK;
}

// ---------------------------------------------------------------- W3b: one-buffer levels

extern "C" int32_t lbm_wall_cpu_set_aa(lbm_wall_cpu* level, int32_t on) {
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_wall_cpu_set_aa: level is null");
    const size_t len = (size_t)level->counts.n_nodes * lbm::Q;
    for (int k = 0; k < 2; ++k) {
        if (on) {
            level->nf[k].assign(len, 0.0);
        } else {
            std::vector<double>().swap(level->nf[k]);
        }
    }
    level->aa = on != 0;
    return LBM_OK;
}
