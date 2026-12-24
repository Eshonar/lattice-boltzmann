// CPU entry points of the wall stages of the compressible kernels (lbm_wall.h, W4b). Everything
// numerical is in lbm/wall_comp_step.h; this file checks arguments, owns the buffers and loops.
#include <cstring>
#include <vector>

#include "lbm/error.h"
#include "lbm/wall_comp_level.h"
#include "lbm_wall.h"

struct lbm_wall_comp_cpu {
    lbm_wall_table counts;       // the counts of the table; its pointers name the arrays below
    lbm_wall_comp_table ccounts; // the same for the compressible part
#define LBM_WALL_MEMBER(type, name, len) std::vector<type> name;
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_MEMBER)
#undef LBM_WALL_MEMBER
#define LBM_WALL_COMP_MEMBER(type, name, len) std::vector<type> c_##name;
    LBM_WALL_COMP_TABLE_ARRAYS(LBM_WALL_COMP_MEMBER)
#undef LBM_WALL_COMP_MEMBER
    // secondary nodes: F [S][27] ([cur] is the source), M [S][8], A, E, nu~, and omega and S F2
    // of the k-omega SST model [S][2] with their copies of the step [S][2]
    std::vector<double> s[2], sm, sa, snt, ssst, smt;
    std::vector<int64_t> se;
    // AA mode: F of every table node in node order, [n][27] each, [cur] is the source
    std::vector<double> nf[2];
    std::vector<double> post, refl, u_tau, t_dir, x, exch, fric, dm, drho, nu_t, carry;
    std::vector<double> tau_w, rho_w, nu_w, theta_w, u_s, ring_nu_t;
    std::vector<double> sf_refl, sf_phi, sf_pu, sf_t, mix;
    std::vector<int64_t> mix_e, lk_flux;
    std::vector<double> given;  // [n][4] the stress of the wall columns
    std::vector<int64_t> cells; // the list of their cells
    bool aa = false;
    int cur = 0;
    // n_own, n_col, ring_own, ring_col (wall_kernel.md 8.11); the whole table at creation
    int64_t tiers[4] = {0, 0, 0, 0};
};

namespace {

namespace wc = lbm::wall_comp;

lbm::wall::Table table_view(const lbm_wall_comp_cpu& w) {
    lbm::wall::Table t;
    t.n = w.counts.n_nodes;
    t.n_surfels = w.counts.n_surfels;
#define LBM_WALL_VIEW(type, name, len) t.name = w.name.data();
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_VIEW)
#undef LBM_WALL_VIEW
    return t;
}

wc::CTable ctable_view(const lbm_wall_comp_cpu& w) {
    wc::CTable ct;
    ct.n_ring = w.ccounts.n_ring;
    ct.n_links = w.ccounts.n_links;
    ct.n_own = w.tiers[0];
    ct.n_col = w.tiers[1];
    ct.ring_own = w.tiers[2];
    ct.ring_col = w.tiers[3];
#define LBM_WALL_COMP_VIEW(type, name, len) ct.name = w.c_##name.data();
    LBM_WALL_COMP_TABLE_ARRAYS(LBM_WALL_COMP_VIEW)
#undef LBM_WALL_COMP_VIEW
    return ct;
}

lbm::comp::View level_view(const lbm_comp_view* v) {
    return lbm::comp::View{v->f_src, v->f_dst,     v->m,     v->a,      v->e,  v->flux,
                           v->nbr,   v->wall_mask, v->range, v->origin, v->nt, v->dist,
                           v->sst,   v->mt};
}

int32_t aa_of_layout(int32_t layout) {
    switch (layout) {
    case LBM_COMP_LAYOUT_AA_EVEN: return lbm::wall::AA_EVEN;
    case LBM_COMP_LAYOUT_AA_ODD: return lbm::wall::AA_ODD;
    default: return lbm::wall::AA_NONE;
    }
}

wc::CBuffers buffers_view(lbm_wall_comp_cpu& w, const lbm_comp_view* on) {
    wc::CBuffers b;
    lbm::wall::Buffers& x = b.w;
    x.aa = aa_of_layout(on->layout);
    x.nbr = on->nbr;
    x.f_src = on->f_src;
    x.f_dst = on->f_dst;
    if (w.aa) {
        x.s_src = w.nf[w.cur].data();
        x.s_dst = w.nf[1 - w.cur].data();
    } else {
        x.s_src = w.s[w.cur].data();
        x.s_dst = w.s[1 - w.cur].data();
    }
    x.m = nullptr;
    x.s_m = nullptr;
    x.post = w.post.data();
    x.refl = w.refl.data();
    x.u_tau = w.u_tau.data();
    x.t_dir = w.t_dir.data();
    x.x = w.x.data();
    x.exch = w.exch.data();
    x.fric = w.fric.data();
    x.dm = w.dm.data();
    x.drho = w.drho.data();
    x.nu_t = w.nu_t.data();
    x.carry = w.carry.data();
    x.sf_refl = w.sf_refl.data();
    x.sf_phi = w.sf_phi.data();
    b.v = level_view(on);
    b.s_m = w.sm.data();
    b.s_a = w.sa.data();
    b.s_e = w.se.data();
    b.s_nt = w.snt.data();
    b.s_sst = w.ssst.data();
    b.s_mt = w.smt.data();
    b.tau_w = w.tau_w.data();
    b.rho_w = w.rho_w.data();
    b.nu_w = w.nu_w.data();
    b.theta_w = w.theta_w.data();
    b.u_s = w.u_s.data();
    b.ring_nu_t = w.ring_nu_t.data();
    b.sf_pu = w.sf_pu.data();
    b.sf_t = w.sf_t.data();
    b.mix = w.mix.data();
    b.mix_e = w.mix_e.data();
    b.lk_flux = w.lk_flux.data();
    b.given = w.given.data();
    return b;
}

int check_on(const lbm_wall_comp_cpu* level, const lbm_comp_view* on, const char* who) {
    if (!level || !on) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if ((int64_t)on->n_patches != level->counts.n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the level has %llu patches, the wall table %lld", who,
                              (unsigned long long)on->n_patches,
                              (long long)level->counts.n_patches);
    }
    if (!on->f_src || !on->f_dst || !on->m || !on->a || !on->e || !on->flux || !on->nbr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a level buffer is null", who);
    }
    if (!lbm::comp::layout_known(on->layout)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: layout %d", who, on->layout);
    }
    if ((on->layout != LBM_COMP_LAYOUT_TWO) != level->aa) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a %s level for a wall level %s AA mode",
                              who, on->layout == LBM_COMP_LAYOUT_TWO ? "two-buffer" : "one-buffer",
                              level->aa ? "in" : "not in");
    }
    return LBM_OK;
}

// Element k of the node-ordered values of buffer `buf` of table node i, read or written: the
// level's patch buffers for first nodes, the wall level's otherwise.
struct Access {
    lbm_wall_comp_cpu& w;
    const lbm_comp_view* on;

    // F in fp64 slots: the source or destination of the level and the secondary or node buffer.
    double* f_node(bool dst, int64_t i, int q) const {
        const int side = dst ? 1 - w.cur : w.cur;
        if (w.aa) return w.nf[side].data() + (size_t)lbm::Q * i + q;
        const int64_t ref = w.node_slot[i];
        if (ref < 0) return w.s[side].data() + lbm::wall::s_index(ref, q);
        double* f = (double*)(dst ? on->f_dst : on->f_src);
        return f + lbm::wall::f_index(ref, q);
    }
    double* m_node(int64_t i, int k) const {
        const int64_t ref = w.node_slot[i];
        if (ref < 0) return w.sm.data() + (size_t)(-1 - ref) * wc::MC + k;
        return on->m + wc::mc_index(ref, k);
    }
    double* a_node(int64_t i) const {
        const int64_t ref = w.node_slot[i];
        return ref < 0 ? w.sa.data() + (-1 - ref) : on->a + ref;
    }
    int64_t* e_node(int64_t i) const {
        const int64_t ref = w.node_slot[i];
        return ref < 0 ? w.se.data() + (-1 - ref) : on->e + ref;
    }
    double* nt_node(int64_t i) const {
        const int64_t ref = w.node_slot[i];
        return ref < 0 ? w.snt.data() + (-1 - ref) : on->nt + ref;
    }
    // omega (k = 0) or S F2 (k = 1) of the k-omega SST model
    double* sst_node(int64_t i, int k) const {
        const int64_t ref = w.node_slot[i];
        return ref < 0 ? w.ssst.data() + 2 * (size_t)(-1 - ref) + k
                       : on->sst + wc::sst_index(ref, k);
    }
};

// The plain array of a buffer not stored by slot (one value block per entry; null when empty).
void* plain_buffer(lbm_wall_comp_cpu& w, int32_t buf) {
    switch (buf) {
    case LBM_WALL_COMP_BUF_POST: return w.post.data();
    case LBM_WALL_COMP_BUF_REFL: return w.refl.data();
    case LBM_WALL_COMP_BUF_U_TAU: return w.u_tau.data();
    case LBM_WALL_COMP_BUF_T_DIR: return w.t_dir.data();
    case LBM_WALL_COMP_BUF_EXCHANGE: return w.exch.data();
    case LBM_WALL_COMP_BUF_FRICTION: return w.fric.data();
    case LBM_WALL_COMP_BUF_NU_T: return w.nu_t.data();
    case LBM_WALL_COMP_BUF_TAU_W: return w.tau_w.data();
    case LBM_WALL_COMP_BUF_RHO_W: return w.rho_w.data();
    case LBM_WALL_COMP_BUF_NU_W: return w.nu_w.data();
    case LBM_WALL_COMP_BUF_THETA_W: return w.theta_w.data();
    case LBM_WALL_COMP_BUF_U_S: return w.u_s.data();
    case LBM_WALL_COMP_BUF_RING_NU_T: return w.ring_nu_t.data();
    case LBM_WALL_COMP_BUF_LINK_FLUX: return w.lk_flux.data();
    case LBM_WALL_COMP_BUF_MIX_FLUX: return w.mix_e.data();
    case LBM_WALL_COMP_BUF_STRESS: return w.given.data();
    default: return nullptr;
    }
}

// Copies between the node-ordered values `data` and the storage of `buf` (to_level: data
// into the buffers).
void transfer(lbm_wall_comp_cpu& w, const lbm_comp_view* on, int32_t buf, void* data,
              uint64_t values, bool to_level) {
    if (values == 0) return;
    if (!wc::stored_by_slot(buf)) {
        void* p = plain_buffer(w, buf);
        const size_t bytes = values * 8;
        if (to_level) {
            std::memcpy(p, data, bytes);
        } else {
            std::memcpy(data, p, bytes);
        }
        return;
    }
    const Access acc{w, on};
    const int64_t n = w.counts.n_nodes;
    double* d = (double*)data;
    int64_t* di = (int64_t*)data;
    for (int64_t i = 0; i < n; ++i) {
        switch (buf) {
        case LBM_WALL_COMP_BUF_F:
        case LBM_WALL_COMP_BUF_F_DST:
            // the raw slots, in the level's storage (wall_kernel.md 8.10)
            for (int q = 0; q < lbm::Q; ++q) {
                int64_t* s = (int64_t*)acc.f_node(buf == LBM_WALL_COMP_BUF_F_DST, i, q);
                int64_t* v = di + (size_t)lbm::Q * i + q;
                if (to_level) {
                    *s = *v;
                } else {
                    *v = *s;
                }
            }
            break;
        case LBM_WALL_COMP_BUF_M:
            for (int k = 0; k < wc::MC; ++k) {
                double* s = acc.m_node(i, k);
                double* v = d + (size_t)wc::MC * i + k;
                if (to_level) {
                    *s = *v;
                } else {
                    *v = *s;
                }
            }
            break;
        case LBM_WALL_COMP_BUF_A:
            if (to_level) {
                *acc.a_node(i) = d[i];
            } else {
                d[i] = *acc.a_node(i);
            }
            break;
        case LBM_WALL_COMP_BUF_NT:
            if (to_level) {
                *acc.nt_node(i) = d[i];
            } else {
                d[i] = *acc.nt_node(i);
            }
            break;
        case LBM_WALL_COMP_BUF_OMEGA:
        case LBM_WALL_COMP_BUF_SF:
            if (to_level) {
                *acc.sst_node(i, wc::sst_buf(buf)) = d[i];
            } else {
                d[i] = *acc.sst_node(i, wc::sst_buf(buf));
            }
            break;
        default: // E
            if (to_level) {
                *acc.e_node(i) = di[i];
            } else {
                di[i] = *acc.e_node(i);
            }
            break;
        }
    }
}

int check_values(const lbm_wall_comp_cpu* level, int32_t buf, const void* data, uint64_t values,
                 const char* who) {
    const int width = wc::buf_width(buf);
    if (!data || width == 0 ||
        values != (uint64_t)wc::buf_entries(level->counts, level->ccounts, buf) * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid buffer, data or count", who);
    }
    return LBM_OK;
}

// nu~ of the first nodes is the level's; so are omega and S F2 of the k-omega SST model.
int check_nt(const lbm_comp_view* on, int32_t buf, const char* who) {
    if (buf == LBM_WALL_COMP_BUF_NT && !on->nt) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the level has no nt", who);
    }
    if (wc::sst_buf(buf) >= 0 && !on->sst) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the level has no sst", who);
    }
    return LBM_OK;
}

// Copies between the row-ordered values `data` and buffer `buf` (F, A or E) of the masked cells
// `rows` (table node i below n_nodes, ring cell i - n_nodes; F of table nodes only, the raw
// slots of the source), as 8-byte words (to_level: data into the buffers).
void transfer_rows(lbm_wall_comp_cpu& w, const lbm_comp_view* on, int32_t buf, const int64_t* rows,
                   uint64_t n_rows, void* data, bool to_level) {
    const Access acc{w, on};
    const int64_t n = w.counts.n_nodes;
    int64_t* di = (int64_t*)data;
    for (uint64_t k = 0; k < n_rows; ++k) {
        const int64_t i = rows[k];
        if (buf == LBM_WALL_COMP_BUF_F) {
            for (int q = 0; q < lbm::Q; ++q) {
                int64_t* s = (int64_t*)acc.f_node(false, i, q);
                int64_t* v = di + (size_t)lbm::Q * k + q;
                if (to_level) {
                    *s = *v;
                } else {
                    *v = *s;
                }
            }
            continue;
        }
        // A, nu~, omega and S F2 move as their bits
        const int two = wc::sst_buf(buf);
        int64_t* s;
        if (i < n) {
            s = buf == LBM_WALL_COMP_BUF_A    ? (int64_t*)acc.a_node(i)
                : buf == LBM_WALL_COMP_BUF_NT ? (int64_t*)acc.nt_node(i)
                : two >= 0                    ? (int64_t*)acc.sst_node(i, two)
                                              : acc.e_node(i);
        } else {
            const int64_t slot = w.c_ring_slot[i - n];
            s = buf == LBM_WALL_COMP_BUF_A    ? (int64_t*)(on->a + slot)
                : buf == LBM_WALL_COMP_BUF_NT ? (int64_t*)(on->nt + slot)
                : two >= 0                    ? (int64_t*)(on->sst + wc::sst_index(slot, two))
                                              : on->e + slot;
        }
        if (to_level) {
            *s = di[k];
        } else {
            di[k] = *s;
        }
    }
}

template <int L, class S>
void run_stage(int32_t stage, const lbm::wall::Table& t, const wc::CTable& ct,
               const wc::CBuffers& b, const wc::CParams& cp, const S& st) {
    const lbm_comp_params& prm = cp.prm;
    // the table nodes and ring cells of the stage: every one of a whole table, the tiers of a
    // device's part (wall_kernel.md 8.11)
    const int64_t n = wc::stage_nodes(stage, ct, t.n);
    const int64_t nr = wc::stage_rings(stage, ct);
    switch (stage) {
    case LBM_WALL_COMP_STAGE_MACRO:
        for (int64_t i = 0; i < n; ++i) wc::kc1_macro(t, ct, b, prm, st, i);
        for (int64_t r = 0; r < nr; ++r) wc::kc1_ring<L>(ct, b, prm, st, r);
        break;
    case LBM_WALL_COMP_STAGE_WALL_FUNCTION:
        for (int64_t i = 0; i < n; ++i) wc::kc2_wall_function(t, ct, b, cp, i);
        break;
    case LBM_WALL_COMP_STAGE_COLLIDE:
        for (int64_t i = 0; i < n; ++i) wc::kc3_collide(t, ct, b, cp, st, i);
        for (int64_t r = 0; r < nr; ++r) wc::kc3_ring<L>(ct, b, prm, st, r);
        break;
    case LBM_WALL_COMP_STAGE_REFLECT:
        for (int64_t s = 0; s < t.n_surfels; ++s) wc::kc4_surfel(t, ct, b, prm, s);
        for (int64_t i = 0; i < n; ++i) wc::kc4_reflect(t, b, i);
        break;
    case LBM_WALL_COMP_STAGE_GATHER:
        for (int64_t i = 0; i < n; ++i) wc::kc5_gather(t, b, prm, st, i);
        break;
    case LBM_WALL_COMP_STAGE_FLUX:
        for (int64_t i = 0; i < n; ++i) wc::kc6_node(t, b, i);
        for (int64_t r = 0; r < nr; ++r) wc::kc6_ring<L>(ct, b, prm, st, r);
        for (int64_t l = 0; l < ct.n_links; ++l) wc::kc6_link<L>(t, ct, b, prm, st, l);
        break;
    case LBM_WALL_COMP_STAGE_ENERGY:
        for (int64_t i = 0; i < n; ++i) wc::kc7_node(t, ct, b, prm, i);
        for (int64_t r = 0; r < nr; ++r) wc::kc7_ring(t, ct, b, prm, r);
        break;
    default: break;
    }
}

template <class S>
void run_layout(int32_t layout, int32_t stage, const lbm::wall::Table& t, const wc::CTable& ct,
                const wc::CBuffers& b, const wc::CParams& cp, const S& st) {
    switch (layout) {
    case LBM_COMP_LAYOUT_AA_EVEN:
        run_stage<lbm::comp::LAYOUT_AA_EVEN>(stage, t, ct, b, cp, st);
        break;
    case LBM_COMP_LAYOUT_AA_ODD:
        run_stage<lbm::comp::LAYOUT_AA_ODD>(stage, t, ct, b, cp, st);
        break;
    default:
        run_stage<lbm::comp::LAYOUT_TWO>(stage, t, ct, b, cp, st);
        break;
    }
}

} // namespace

// ==================== wall level bytes: begin (amr_pool.md 14.49, C-D79)
extern "C" int32_t lbm_wall_comp_level_bytes(const lbm_wall_table* table,
                                             const lbm_wall_comp_table* comp, int32_t aa,
                                             uint64_t* out) {
    const char* who = "lbm_wall_comp_level_bytes";
    if (!table || !comp || !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null", who);
    *out = wc::level_bytes(*table, *comp, aa != 0);
    return LBM_OK;
}
// ==================== wall level bytes: end

extern "C" int32_t lbm_wall_comp_cpu_create(const lbm_wall_table* table,
                                            const lbm_wall_comp_table* comp, int32_t aa,
                                            lbm_wall_comp_cpu** out) {
    const char* who = "lbm_wall_comp_cpu_create";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    *out = nullptr;
    if (int rc = lbm::wall::check_table(table, who)) return rc;
    if (int rc = wc::check_comp_table(*table, comp, who)) return rc;
    for (int64_t i = 0; i < table->n_nodes; ++i) {
        if (table->kind[i] & (lbm::wall::KIND_MASS)) {
            return lbm::set_error(LBM_ERR_INVALID_ARG,
                                  "%s: node %lld: the compressible stages have no mass exchange",
                                  who, (long long)i);
        }
    }
    lbm_wall_comp_cpu* w = new lbm_wall_comp_cpu();
    w->counts = *table;
    w->ccounts = *comp;
    {
        const size_t n = (size_t)table->n_nodes, links = (size_t)table->n_links,
                     col = (size_t)table->n_collected, edges = (size_t)table->n_edges,
                     rows = (size_t)table->n_rows, surf = (size_t)table->n_surfels,
                     se = (size_t)table->n_surfel_entries, ne = (size_t)table->n_node_entries;
#define LBM_WALL_COPY(type, name, len)                                                       \
    w->name.assign(table->name, table->name + (len));                                        \
    w->counts.name = w->name.data();
        LBM_WALL_TABLE_ARRAYS(LBM_WALL_COPY)
#undef LBM_WALL_COPY
    }
    {
        LBM_WALL_COMP_COUNTS(*table, *comp);
#define LBM_WALL_COMP_COPY(type, name, len)                                                  \
    w->c_##name.assign(comp->name, comp->name + (size_t)(len));                              \
    w->ccounts.name = w->c_##name.data();
        LBM_WALL_COMP_TABLE_ARRAYS(LBM_WALL_COMP_COPY)
#undef LBM_WALL_COMP_COPY
    }
    const size_t n = (size_t)table->n_nodes, sec = (size_t)table->n_secondary,
                 surf = (size_t)table->n_surfels;
    for (int k = 0; k < 2; ++k) w->s[k].assign(sec * lbm::Q, 0.0);
    w->sm.assign(sec * wc::MC, 0.0);
    w->sa.assign(sec, 0.0);
    w->snt.assign(sec, 0.0);
    w->ssst.assign(sec * 2, 0.0);
    w->smt.assign(sec * 2, 0.0);
    w->se.assign(sec, lbm::comp::ENERGY_NONE);
    w->aa = aa != 0;
    if (w->aa) {
        for (int k = 0; k < 2; ++k) w->nf[k].assign(n * lbm::Q, 0.0);
    }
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
    w->tau_w.assign(n, 0.0);
    w->rho_w.assign(n, 0.0);
    w->nu_w.assign(n, 0.0);
    w->theta_w.assign(n, 0.0);
    w->u_s.assign(n, 0.0);
    w->ring_nu_t.assign((size_t)comp->n_ring, 0.0);
    w->sf_refl.assign(surf * lbm::Q, 0.0);
    w->sf_phi.assign(surf * 3, 0.0);
    w->sf_pu.assign(surf * 3, 0.0);
    w->sf_t.assign(surf, 0.0);
    w->mix.assign((size_t)comp->n_slots * wc::MIX, 0.0);
    w->mix_e.assign((size_t)comp->n_slots * 2, 0);
    w->lk_flux.assign((size_t)comp->n_links, 0);
    w->given.assign(n * 4, -1.0); // no stress is given
    w->tiers[0] = w->tiers[1] = table->n_nodes;
    w->tiers[2] = w->tiers[3] = comp->n_ring;
    *out = w;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_destroy(lbm_wall_comp_cpu* level) {
    delete level;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_set(lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                         int32_t buf, const void* src, uint64_t values) {
    const char* who = "lbm_wall_comp_cpu_set";
    if (int rc = check_on(level, on, who)) return rc;
    if (int rc = check_values(level, buf, src, values, who)) return rc;
    if (int rc = check_nt(on, buf, who)) return rc;
    transfer(*level, on, buf, const_cast<void*>(src), values, true);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_get(const lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                         int32_t buf, void* dst, uint64_t values) {
    const char* who = "lbm_wall_comp_cpu_get";
    if (int rc = check_on(level, on, who)) return rc;
    if (int rc = check_values(level, buf, dst, values, who)) return rc;
    if (int rc = check_nt(on, buf, who)) return rc;
    transfer(const_cast<lbm_wall_comp_cpu&>(*level), on, buf, dst, values, false);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_stage(lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                           int32_t stage, const lbm_wall_comp_params* params) {
    const char* who = "lbm_wall_comp_cpu_stage";
    if (int rc = check_on(level, on, who)) return rc;
    if (stage == LBM_WALL_COMP_STAGE_SWAP) {
        level->cur = 1 - level->cur;
        return LBM_OK;
    }
    if (stage < LBM_WALL_COMP_STAGE_MACRO || stage > LBM_WALL_COMP_STAGE_ENERGY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: stage %d", who, stage);
    }
    if (int rc = wc::check_comp_params(params, who)) return rc;
    if (int rc = wc::check_sa(params->comp, level->ccounts, *on, who)) return rc;
    const lbm::wall::Table t = table_view(*level);
    const wc::CTable ct = ctable_view(*level);
    const wc::CBuffers b = buffers_view(*level, on);
    wc::CParams cp;
    cp.prm = params->comp;
    cp.law = lbm::wall::Spalding{params->kappa, params->b};
    if (wc::fx_slots(cp.prm)) {
        run_layout(on->layout, stage, t, ct, b, cp, lbm::StorageFx64(wc::slot_frac(cp.prm)));
    } else {
        run_layout(on->layout, stage, t, ct, b, cp, lbm::StorageFp64{});
    }
    return LBM_OK;
}

// ---------------------------------------------------------------- parts (wall_kernel.md 8.11)

extern "C" int32_t lbm_wall_comp_cpu_set_tiers(lbm_wall_comp_cpu* level, int64_t n_own,
                                               int64_t n_col, int64_t ring_own,
                                               int64_t ring_col) {
    const char* who = "lbm_wall_comp_cpu_set_tiers";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null level", who);
    if (int rc = wc::check_tiers(level->counts, level->ccounts, n_own, n_col, ring_own, ring_col,
                                 who)) {
        return rc;
    }
    level->tiers[0] = n_own;
    level->tiers[1] = n_col;
    level->tiers[2] = ring_own;
    level->tiers[3] = ring_col;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_get_rows(const lbm_wall_comp_cpu* level,
                                              const lbm_comp_view* on, int32_t buf,
                                              const int64_t* rows, uint64_t n_rows, void* dst,
                                              uint64_t values) {
    const char* who = "lbm_wall_comp_cpu_get_rows";
    if (int rc = check_on(level, on, who)) return rc;
    if (int rc = check_nt(on, buf, who)) return rc;
    if (int rc = wc::check_rows(level->counts, level->ccounts, buf, rows, n_rows, dst, values,
                                who)) {
        return rc;
    }
    transfer_rows(const_cast<lbm_wall_comp_cpu&>(*level), on, buf, rows, n_rows, dst, false);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_set_rows(lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                              int32_t buf, const int64_t* rows, uint64_t n_rows,
                                              const void* src, uint64_t values) {
    const char* who = "lbm_wall_comp_cpu_set_rows";
    if (int rc = check_on(level, on, who)) return rc;
    if (int rc = check_nt(on, buf, who)) return rc;
    if (int rc = wc::check_rows(level->counts, level->ccounts, buf, rows, n_rows, src, values,
                                who)) {
        return rc;
    }
    transfer_rows(*level, on, buf, rows, n_rows, const_cast<void*>(src), true);
    return LBM_OK;
}

// ==================== wall columns: begin (docs/spec/wall_column.md)
namespace {

template <class S>
void put_cells(int32_t layout, const lbm::wall::Table& t, const wc::CTable& ct,
               const wc::CBuffers& b, const lbm_comp_params& prm, const S& st,
               const int64_t* refs, uint64_t begin, uint64_t end, bool with_f,
               const double* back) {
    for (uint64_t k = begin; k < end; ++k) {
        const double* d = back + wc::CELL_BACK * k;
        switch (layout) {
        case LBM_COMP_LAYOUT_AA_EVEN:
            wc::put_cell<lbm::comp::LAYOUT_AA_EVEN>(t, ct, b, prm, st, refs[k], with_f, d);
            break;
        case LBM_COMP_LAYOUT_AA_ODD:
            wc::put_cell<lbm::comp::LAYOUT_AA_ODD>(t, ct, b, prm, st, refs[k], with_f, d);
            break;
        default:
            wc::put_cell<lbm::comp::LAYOUT_TWO>(t, ct, b, prm, st, refs[k], with_f, d);
            break;
        }
    }
}

int check_cell_call(const lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                    const lbm_wall_comp_params* params, uint64_t begin, uint64_t end,
                    const void* data, const char* who) {
    if (int rc = check_on(level, on, who)) return rc;
    if (int rc = wc::check_comp_params(params, who)) return rc;
    if (params->comp.sa == LBM_COMP_SA_OFF) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the wall columns need a turbulence "
                              "model", who);
    }
    if (int rc = wc::check_sa(params->comp, level->ccounts, *on, who)) return rc;
    return wc::check_cell_range(level->cells.size(), begin, end, data, who);
}

} // namespace

extern "C" int32_t lbm_wall_comp_cpu_set_cells(lbm_wall_comp_cpu* level, const int64_t* refs,
                                               uint64_t n) {
    const char* who = "lbm_wall_comp_cpu_set_cells";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null level", who);
    if (int rc = wc::check_cells(level->counts, refs, n, who)) return rc;
    level->cells.assign(refs, refs + n);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_get_cells(const lbm_wall_comp_cpu* level,
                                               const lbm_comp_view* on,
                                               const lbm_wall_comp_params* params, uint64_t begin,
                                               uint64_t end, double* values) {
    const char* who = "lbm_wall_comp_cpu_get_cells";
    if (int rc = check_cell_call(level, on, params, begin, end, values, who)) return rc;
    const lbm::wall::Table t = table_view(*level);
    const wc::CBuffers b = buffers_view(const_cast<lbm_wall_comp_cpu&>(*level), on);
    for (uint64_t k = begin; k < end; ++k) {
        wc::cell_values(t, b, params->comp, level->cells[k], values + wc::CELL_VALUES * k);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_put_cells(lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                               const lbm_wall_comp_params* params, uint64_t begin,
                                               uint64_t end, int32_t with_f, const double* back) {
    const char* who = "lbm_wall_comp_cpu_put_cells";
    if (int rc = check_cell_call(level, on, params, begin, end, back, who)) return rc;
    const lbm::wall::Table t = table_view(*level);
    const wc::CTable ct = ctable_view(*level);
    const wc::CBuffers b = buffers_view(*level, on);
    const lbm_comp_params& prm = params->comp;
    const int64_t* refs = level->cells.data();
    if (!wc::fx_slots(prm)) {
        put_cells(on->layout, t, ct, b, prm, lbm::StorageFp64{}, refs, begin, end, with_f != 0,
                  back);
        return LBM_OK;
    }
    put_cells(on->layout, t, ct, b, prm, lbm::StorageFx64(wc::slot_frac(prm)), refs, begin, end,
              with_f != 0, back);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_put_stress(lbm_wall_comp_cpu* level, const uint32_t* nodes,
                                                const double* stress, uint64_t n) {
    const char* who = "lbm_wall_comp_cpu_put_stress";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null level", who);
    if (int rc = wc::check_stress(level->counts, nodes, stress, n, who)) return rc;
    for (uint64_t i = 0; i < n; ++i) {
        wc::put_stress(level->given.data(), nodes[i], stress + 4 * i);
    }
    return LBM_OK;
}
// ==================== wall columns: end

// ==================== ranges of a stage (the host's threads): begin
// run_stage() one loop at a time and a range of it: the same element functions in the same
// order within a range. The elements of one loop do not read what another element of that loop
// writes (the GPU build runs a loop as one launch, wall_comp_gpu.cu), so the ranges of one loop
// may run at the same time.
namespace {

int64_t part_count(int32_t stage, int32_t part, const lbm::wall::Table& t, const wc::CTable& ct) {
    switch (part) {
    case LBM_WALL_COMP_PART_SURFELS:
        return stage == LBM_WALL_COMP_STAGE_REFLECT ? t.n_surfels : 0;
    case LBM_WALL_COMP_PART_NODES:
        return wc::stage_nodes(stage, ct, t.n);
    case LBM_WALL_COMP_PART_RINGS:
        return wc::stage_rings(stage, ct);
    case LBM_WALL_COMP_PART_LINKS:
        return stage == LBM_WALL_COMP_STAGE_FLUX ? ct.n_links : 0;
    default:
        return 0;
    }
}

template <int L, class S>
void run_range(int32_t stage, int32_t part, const lbm::wall::Table& t, const wc::CTable& ct,
               const wc::CBuffers& b, const wc::CParams& cp, const S& st, int64_t begin,
               int64_t end) {
    const lbm_comp_params& prm = cp.prm;
    switch (part) {
    case LBM_WALL_COMP_PART_SURFELS:
        for (int64_t s = begin; s < end; ++s) wc::kc4_surfel(t, ct, b, prm, s);
        break;
    case LBM_WALL_COMP_PART_NODES:
        switch (stage) {
        case LBM_WALL_COMP_STAGE_MACRO:
            for (int64_t i = begin; i < end; ++i) wc::kc1_macro(t, ct, b, prm, st, i);
            break;
        case LBM_WALL_COMP_STAGE_WALL_FUNCTION:
            for (int64_t i = begin; i < end; ++i) wc::kc2_wall_function(t, ct, b, cp, i);
            break;
        case LBM_WALL_COMP_STAGE_COLLIDE:
            for (int64_t i = begin; i < end; ++i) wc::kc3_collide(t, ct, b, cp, st, i);
            break;
        case LBM_WALL_COMP_STAGE_REFLECT:
            for (int64_t i = begin; i < end; ++i) wc::kc4_reflect(t, b, i);
            break;
        case LBM_WALL_COMP_STAGE_GATHER:
            for (int64_t i = begin; i < end; ++i) wc::kc5_gather(t, b, prm, st, i);
            break;
        case LBM_WALL_COMP_STAGE_FLUX:
            for (int64_t i = begin; i < end; ++i) wc::kc6_node(t, b, i);
            break;
        case LBM_WALL_COMP_STAGE_ENERGY:
            for (int64_t i = begin; i < end; ++i) wc::kc7_node(t, ct, b, prm, i);
            break;
        default: break;
        }
        break;
    case LBM_WALL_COMP_PART_RINGS:
        switch (stage) {
        case LBM_WALL_COMP_STAGE_MACRO:
            for (int64_t r = begin; r < end; ++r) wc::kc1_ring<L>(ct, b, prm, st, r);
            break;
        case LBM_WALL_COMP_STAGE_COLLIDE:
            for (int64_t r = begin; r < end; ++r) wc::kc3_ring<L>(ct, b, prm, st, r);
            break;
        case LBM_WALL_COMP_STAGE_FLUX:
            for (int64_t r = begin; r < end; ++r) wc::kc6_ring<L>(ct, b, prm, st, r);
            break;
        case LBM_WALL_COMP_STAGE_ENERGY:
            for (int64_t r = begin; r < end; ++r) wc::kc7_ring(t, ct, b, prm, r);
            break;
        default: break;
        }
        break;
    case LBM_WALL_COMP_PART_LINKS:
        for (int64_t l = begin; l < end; ++l) wc::kc6_link<L>(t, ct, b, prm, st, l);
        break;
    default: break;
    }
}

template <class S>
void run_range_layout(int32_t layout, int32_t stage, int32_t part, const lbm::wall::Table& t,
                      const wc::CTable& ct, const wc::CBuffers& b, const wc::CParams& cp,
                      const S& st, int64_t begin, int64_t end) {
    switch (layout) {
    case LBM_COMP_LAYOUT_AA_EVEN:
        run_range<lbm::comp::LAYOUT_AA_EVEN>(stage, part, t, ct, b, cp, st, begin, end);
        break;
    case LBM_COMP_LAYOUT_AA_ODD:
        run_range<lbm::comp::LAYOUT_AA_ODD>(stage, part, t, ct, b, cp, st, begin, end);
        break;
    default:
        run_range<lbm::comp::LAYOUT_TWO>(stage, part, t, ct, b, cp, st, begin, end);
        break;
    }
}

int check_stage_part(int32_t stage, int32_t part, const char* who) {
    if (stage < LBM_WALL_COMP_STAGE_MACRO || stage > LBM_WALL_COMP_STAGE_ENERGY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: stage %d", who, stage);
    }
    if (part < 0 || part >= LBM_WALL_COMP_PARTS) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: part %d", who, part);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_wall_comp_cpu_stage_count(const lbm_wall_comp_cpu* level, int32_t stage,
                                                 int32_t part, int64_t* count) {
    const char* who = "lbm_wall_comp_cpu_stage_count";
    if (!level || !count) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = check_stage_part(stage, part, who)) return rc;
    *count = part_count(stage, part, table_view(*level), ctable_view(*level));
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_cpu_stage_range(lbm_wall_comp_cpu* level,
                                                 const lbm_comp_view* on, int32_t stage,
                                                 const lbm_wall_comp_params* params,
                                                 int32_t part, int64_t begin, int64_t end) {
    const char* who = "lbm_wall_comp_cpu_stage_range";
    if (int rc = check_on(level, on, who)) return rc;
    if (int rc = check_stage_part(stage, part, who)) return rc;
    if (int rc = wc::check_comp_params(params, who)) return rc;
    if (int rc = wc::check_sa(params->comp, level->ccounts, *on, who)) return rc;
    const lbm::wall::Table t = table_view(*level);
    const wc::CTable ct = ctable_view(*level);
    const int64_t n = part_count(stage, part, t, ct);
    if (begin < 0 || begin > end || end > n) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%lld, %lld) of %lld", who,
                              (long long)begin, (long long)end, (long long)n);
    }
    const wc::CBuffers b = buffers_view(*level, on);
    wc::CParams cp;
    cp.prm = params->comp;
    cp.law = lbm::wall::Spalding{params->kappa, params->b};
    if (wc::fx_slots(cp.prm)) {
        run_range_layout(on->layout, stage, part, t, ct, b, cp,
                         lbm::StorageFx64(wc::slot_frac(cp.prm)), begin, end);
    } else {
        run_range_layout(on->layout, stage, part, t, ct, b, cp, lbm::StorageFp64{}, begin, end);
    }
    return LBM_OK;
}
// ==================== ranges of a stage: end
