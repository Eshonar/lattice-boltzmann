// GPU entry points of the wall stages of the compressible kernels (lbm_wall.h, W4b). Everything
// numerical is in lbm/wall_comp_step.h, shared with wall_comp_cpu.cpp; this file owns the device
// copies of the tables and the buffers, and queues the stages on the stream of the level.
#include <cuda_runtime.h>

#include <cstring>
#include <vector>

#include "cuda_util.h"
#include "lbm/error.h"
#include "lbm/wall_comp_level.h"
#include "lbm_wall.h"

struct lbm_wall_comp_gpu {
    int32_t device = 0;
    lbm_wall_table counts;       // the counts; node_slot names the host copy below
    lbm_wall_comp_table ccounts; // the counts of the compressible part
    std::vector<int64_t> node_slot_host;
    lbm::wall::Table table;          // device pointers
    lbm::wall_comp::CTable ctable;   // device pointers
    std::vector<void*> owned;        // every device allocation
    uint64_t bytes = 0;              // and their bytes (amr_pool.md 14.49, C-D79)
    // secondary nodes: F [S][27] ([cur] is the source), M [S][8], A, E, nu~, and omega and S F2
    // of the k-omega SST model [S][2] with their copies of the step [S][2]
    double* s[2] = {nullptr, nullptr};
    double* sm = nullptr;
    double* sa = nullptr;
    int64_t* se = nullptr;
    double* snt = nullptr;
    double* ssst = nullptr;
    double* smt = nullptr;
    // AA mode: F of every table node in node order, [n][27] each, [cur] is the source
    double* nf[2] = {nullptr, nullptr};
    double *post = nullptr, *refl = nullptr, *u_tau = nullptr, *t_dir = nullptr, *x = nullptr,
           *exch = nullptr, *fric = nullptr, *dm = nullptr, *drho = nullptr, *nu_t = nullptr,
           *carry = nullptr;
    double *tau_w = nullptr, *rho_w = nullptr, *nu_w = nullptr, *theta_w = nullptr,
           *u_s = nullptr, *ring_nu_t = nullptr;
    double *sf_refl = nullptr, *sf_phi = nullptr, *sf_pu = nullptr, *sf_t = nullptr,
           *mix = nullptr;
    int64_t *mix_e = nullptr, *lk_flux = nullptr;
    double* given = nullptr;  // [n][4] the stress of the wall columns
    int64_t* cells = nullptr; // the list of their cells
    uint64_t n_cells = 0;
    bool aa = false;
    int cur = 0;
};

namespace {

namespace wc = lbm::wall_comp;

constexpr uint32_t BLOCK = 128;

uint32_t blocks(int64_t n) { return (uint32_t)((n + BLOCK - 1) / BLOCK); }

template <class T> int dev_alloc(lbm_wall_comp_gpu& w, T** p, size_t len) {
    *p = nullptr;
    if (len == 0) return LBM_OK;
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), len * sizeof(T)));
    w.owned.push_back(*p);
    w.bytes += (uint64_t)len * sizeof(T);
    LBM_CUDA_CHECK(cudaMemset(*p, 0, len * sizeof(T)));
    return LBM_OK;
}

template <class T> int dev_upload(lbm_wall_comp_gpu& w, T** p, const T* src, size_t len) {
    if (int rc = dev_alloc(w, p, len)) return rc;
    if (len) LBM_CUDA_CHECK(cudaMemcpy(*p, src, len * sizeof(T), cudaMemcpyHostToDevice));
    return LBM_OK;
}

// The list of cells goes; its device is the current one.
void free_cells(lbm_wall_comp_gpu* w) {
    cudaFree(w->cells);
    w->cells = nullptr;
    w->n_cells = 0;
}

void free_level(lbm_wall_comp_gpu* w) {
    free_cells(w);
    for (void* p : w->owned) cudaFree(p);
    delete w;
}

int create_level(int32_t device, const lbm_wall_table* table, const lbm_wall_comp_table* comp,
                 int32_t aa, lbm_wall_comp_gpu* w) {
    LBM_CUDA_CHECK(cudaSetDevice(device));
    w->device = device;
    w->counts = *table;
    w->ccounts = *comp;
    int rc = LBM_OK;
    {
        const size_t n = (size_t)table->n_nodes, links = (size_t)table->n_links,
                     col = (size_t)table->n_collected, edges = (size_t)table->n_edges,
                     rows = (size_t)table->n_rows, surf = (size_t)table->n_surfels,
                     se = (size_t)table->n_surfel_entries, ne = (size_t)table->n_node_entries;
        w->node_slot_host.assign(table->node_slot, table->node_slot + n);
        w->counts.node_slot = w->node_slot_host.data();
#define LBM_WALL_COMP_DEV_UPLOAD(type, name, len)                                            \
    {                                                                                        \
        type* d = nullptr;                                                                   \
        if (rc == LBM_OK) rc = dev_upload(*w, &d, table->name, (size_t)(len));               \
        w->table.name = d;                                                                   \
    }
        LBM_WALL_TABLE_ARRAYS(LBM_WALL_COMP_DEV_UPLOAD)
#undef LBM_WALL_COMP_DEV_UPLOAD
    }
    {
        LBM_WALL_COMP_COUNTS(*table, *comp);
#define LBM_WALL_COMP_DEV_UPLOAD(type, name, len)                                            \
    {                                                                                        \
        type* d = nullptr;                                                                   \
        if (rc == LBM_OK) rc = dev_upload(*w, &d, comp->name, (size_t)(len));                \
        w->ctable.name = d;                                                                  \
    }
        LBM_WALL_COMP_TABLE_ARRAYS(LBM_WALL_COMP_DEV_UPLOAD)
#undef LBM_WALL_COMP_DEV_UPLOAD
    }
    if (rc != LBM_OK) return rc;
    w->table.n = table->n_nodes;
    w->table.n_surfels = table->n_surfels;
    w->ctable.n_ring = comp->n_ring;
    w->ctable.n_links = comp->n_links;
    w->ctable.n_own = w->ctable.n_col = table->n_nodes; // the whole table (wall_kernel.md 8.11)
    w->ctable.ring_own = w->ctable.ring_col = comp->n_ring;
    const size_t n = (size_t)table->n_nodes, sec = (size_t)table->n_secondary,
                 surf = (size_t)table->n_surfels, slots = (size_t)comp->n_slots;
    for (int k = 0; k < 2 && rc == LBM_OK; ++k) rc = dev_alloc(*w, &w->s[k], sec * lbm::Q);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->sm, sec * wc::MC);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->sa, sec);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->snt, sec);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->ssst, sec * 2);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->smt, sec * 2);
    if (rc == LBM_OK) {
        const std::vector<int64_t> none(sec, lbm::comp::ENERGY_NONE);
        rc = dev_upload(*w, &w->se, none.data(), sec);
    }
    w->aa = aa != 0;
    for (int k = 0; k < 2 && rc == LBM_OK && w->aa; ++k) rc = dev_alloc(*w, &w->nf[k], n * lbm::Q);
    double** per_q[] = {&w->post, &w->refl};
    for (double** p : per_q) {
        if (rc == LBM_OK) rc = dev_alloc(*w, p, n * lbm::Q);
    }
    double** per_3[] = {&w->t_dir, &w->x, &w->exch, &w->fric};
    for (double** p : per_3) {
        if (rc == LBM_OK) rc = dev_alloc(*w, p, n * 3);
    }
    double** per_1[] = {&w->u_tau, &w->dm,   &w->drho,  &w->nu_t,    &w->carry, &w->tau_w,
                        &w->rho_w, &w->nu_w, &w->theta_w, &w->u_s};
    for (double** p : per_1) {
        if (rc == LBM_OK) rc = dev_alloc(*w, p, n);
    }
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->ring_nu_t, (size_t)comp->n_ring);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->sf_refl, surf * lbm::Q);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->sf_phi, surf * 3);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->sf_pu, surf * 3);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->sf_t, surf);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->mix, slots * wc::MIX);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->mix_e, slots * 2);
    if (rc == LBM_OK) rc = dev_alloc(*w, &w->lk_flux, (size_t)comp->n_links);
    if (rc == LBM_OK) {
        const std::vector<double> none(n * 4, -1.0); // no stress is given
        rc = dev_alloc(*w, &w->given, n * 4);
        if (rc == LBM_OK && n > 0) {
            LBM_CUDA_CHECK(cudaMemcpy(w->given, none.data(), n * 4 * sizeof(double),
                                      cudaMemcpyHostToDevice));
        }
    }
    if (rc == LBM_OK) LBM_CUDA_CHECK(cudaDeviceSynchronize());
    // ==================== wall level bytes: begin (amr_pool.md 14.49, C-D79)
    // the memory of a device is planned from wc::level_bytes: the level took just that
    if (rc == LBM_OK && w->bytes != wc::level_bytes(*table, *comp, w->aa)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "lbm_wall_comp_gpu_create: the level took %llu bytes of the device, "
                              "lbm_wall_comp_level_bytes counts %llu",
                              (unsigned long long)w->bytes,
                              (unsigned long long)wc::level_bytes(*table, *comp, w->aa));
    }
    // ==================== wall level bytes: end
    return rc;
}

int32_t aa_of_layout(int32_t layout) {
    switch (layout) {
    case LBM_COMP_LAYOUT_AA_EVEN: return lbm::wall::AA_EVEN;
    case LBM_COMP_LAYOUT_AA_ODD: return lbm::wall::AA_ODD;
    default: return lbm::wall::AA_NONE;
    }
}

wc::CBuffers buffers_view(const lbm_wall_comp_gpu& w, const lbm_comp_view& on) {
    wc::CBuffers b;
    lbm::wall::Buffers& x = b.w;
    x.aa = aa_of_layout(on.layout);
    x.nbr = on.nbr;
    x.f_src = on.f_src;
    x.f_dst = on.f_dst;
    if (w.aa) {
        x.s_src = w.nf[w.cur];
        x.s_dst = w.nf[1 - w.cur];
    } else {
        x.s_src = w.s[w.cur];
        x.s_dst = w.s[1 - w.cur];
    }
    x.m = nullptr;
    x.s_m = nullptr;
    x.post = w.post;
    x.refl = w.refl;
    x.u_tau = w.u_tau;
    x.t_dir = w.t_dir;
    x.x = w.x;
    x.exch = w.exch;
    x.fric = w.fric;
    x.dm = w.dm;
    x.drho = w.drho;
    x.nu_t = w.nu_t;
    x.carry = w.carry;
    x.sf_refl = w.sf_refl;
    x.sf_phi = w.sf_phi;
    b.v = lbm::comp::View{on.f_src, on.f_dst,     on.m,     on.a,      on.e,  on.flux,
                          on.nbr,   on.wall_mask, on.range, on.origin, on.nt, on.dist,
                          on.sst,   on.mt};
    b.s_m = w.sm;
    b.s_a = w.sa;
    b.s_e = w.se;
    b.s_nt = w.snt;
    b.s_sst = w.ssst;
    b.s_mt = w.smt;
    b.tau_w = w.tau_w;
    b.rho_w = w.rho_w;
    b.nu_w = w.nu_w;
    b.theta_w = w.theta_w;
    b.u_s = w.u_s;
    b.ring_nu_t = w.ring_nu_t;
    b.sf_pu = w.sf_pu;
    b.sf_t = w.sf_t;
    b.mix = w.mix;
    b.mix_e = w.mix_e;
    b.lk_flux = w.lk_flux;
    b.given = w.given;
    return b;
}

// The device view and the stream of `on`, checked against the wall level.
int view_on(const lbm_wall_comp_gpu* level, lbm_gpu_comp* on, lbm_comp_view* v,
            cudaStream_t* stream, const char* who) {
    if (!level || !on) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    int32_t device = -1;
    void* s = nullptr;
    if (int rc = lbm_gpu_comp_view(on, v, &device, &s)) return rc;
    if (device != level->device) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the level is on device %d, the wall level on %d", who, device,
                              level->device);
    }
    if ((int64_t)v->n_patches != level->counts.n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the level has %llu patches, the wall table %lld", who,
                              (unsigned long long)v->n_patches,
                              (long long)level->counts.n_patches);
    }
    if ((v->layout != LBM_COMP_LAYOUT_TWO) != level->aa) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a %s level for a wall level %s AA mode",
                              who, v->layout == LBM_COMP_LAYOUT_TWO ? "two-buffer" : "one-buffer",
                              level->aa ? "in" : "not in");
    }
    *stream = (cudaStream_t)s;
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    return LBM_OK;
}

// ---------------------------------------------------------------- transfers

// Where table node i keeps F, M, A and E (wall_comp_cpu.cpp's Access, on the device).
struct DevAccess {
    const int64_t* node_slot;
    bool aa;
    double* f[2];  // the level's F_src and F_dst
    double* sf[2]; // the secondary (two buffers) or node (AA) buffers: source, destination
    double* sm;
    double* sa;
    int64_t* se;
    double* snt;
    double* ssst;
    double* m;
    double* a;
    int64_t* e;
    double* nt;
    double* sst;

    __device__ double* f_node(int dst, int64_t i, int q) const {
        if (aa) return sf[dst] + (size_t)lbm::Q * i + q;
        const int64_t ref = node_slot[i];
        if (ref < 0) return sf[dst] + lbm::wall::s_index(ref, q);
        return f[dst] + lbm::wall::f_index(ref, q);
    }
    __device__ double* m_node(int64_t i, int k) const {
        const int64_t ref = node_slot[i];
        if (ref < 0) return sm + (size_t)(-1 - ref) * wc::MC + k;
        return m + wc::mc_index(ref, k);
    }
    __device__ double* a_node(int64_t i) const {
        const int64_t ref = node_slot[i];
        return ref < 0 ? sa + (-1 - ref) : a + ref;
    }
    __device__ int64_t* e_node(int64_t i) const {
        const int64_t ref = node_slot[i];
        return ref < 0 ? se + (-1 - ref) : e + ref;
    }
    __device__ double* nt_node(int64_t i) const {
        const int64_t ref = node_slot[i];
        return ref < 0 ? snt + (-1 - ref) : nt + ref;
    }
    // omega (k = 0) or S F2 (k = 1) of the k-omega SST model
    __device__ double* sst_node(int64_t i, int k) const {
        const int64_t ref = node_slot[i];
        return ref < 0 ? ssst + 2 * (size_t)(-1 - ref) + k : sst + wc::sst_index(ref, k);
    }
};

// The places of the values of the table nodes of `w` on the level `on`.
DevAccess access_of(const lbm_wall_comp_gpu& w, const lbm_comp_view& on) {
    DevAccess acc;
    acc.node_slot = w.table.node_slot;
    acc.aa = w.aa;
    acc.f[0] = (double*)on.f_src;
    acc.f[1] = (double*)on.f_dst;
    acc.sf[0] = w.aa ? w.nf[w.cur] : w.s[w.cur];
    acc.sf[1] = w.aa ? w.nf[1 - w.cur] : w.s[1 - w.cur];
    acc.sm = w.sm;
    acc.sa = w.sa;
    acc.se = w.se;
    acc.snt = w.snt;
    acc.ssst = w.ssst;
    acc.m = on.m;
    acc.a = on.a;
    acc.e = on.e;
    acc.nt = on.nt;
    acc.sst = on.sst;
    return acc;
}

template <bool TO_LEVEL>
__global__ void transfer_kernel(DevAccess acc, int32_t buf, int64_t n, void* data) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double* d = (double*)data;
    int64_t* di = (int64_t*)data;
    switch (buf) {
    case LBM_WALL_COMP_BUF_F:
    case LBM_WALL_COMP_BUF_F_DST:
        // the raw slots, in the level's storage (wall_kernel.md 8.10)
        for (int q = 0; q < lbm::Q; ++q) {
            int64_t* s = (int64_t*)acc.f_node(buf == LBM_WALL_COMP_BUF_F_DST ? 1 : 0, i, q);
            int64_t* v = di + (size_t)lbm::Q * i + q;
            if (TO_LEVEL) {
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
            if (TO_LEVEL) {
                *s = *v;
            } else {
                *v = *s;
            }
        }
        break;
    case LBM_WALL_COMP_BUF_A:
        if (TO_LEVEL) {
            *acc.a_node(i) = d[i];
        } else {
            d[i] = *acc.a_node(i);
        }
        break;
    case LBM_WALL_COMP_BUF_NT:
        if (TO_LEVEL) {
            *acc.nt_node(i) = d[i];
        } else {
            d[i] = *acc.nt_node(i);
        }
        break;
    case LBM_WALL_COMP_BUF_OMEGA:
    case LBM_WALL_COMP_BUF_SF:
        if (TO_LEVEL) {
            *acc.sst_node(i, wc::sst_buf(buf)) = d[i];
        } else {
            d[i] = *acc.sst_node(i, wc::sst_buf(buf));
        }
        break;
    default: // E
        if (TO_LEVEL) {
            *acc.e_node(i) = di[i];
        } else {
            di[i] = *acc.e_node(i);
        }
        break;
    }
}

// The plain device array of a buffer not stored by slot (one value block per entry; null when
// empty).
void* plain_buffer(const lbm_wall_comp_gpu& w, int32_t buf) {
    switch (buf) {
    case LBM_WALL_COMP_BUF_POST: return w.post;
    case LBM_WALL_COMP_BUF_REFL: return w.refl;
    case LBM_WALL_COMP_BUF_U_TAU: return w.u_tau;
    case LBM_WALL_COMP_BUF_T_DIR: return w.t_dir;
    case LBM_WALL_COMP_BUF_EXCHANGE: return w.exch;
    case LBM_WALL_COMP_BUF_FRICTION: return w.fric;
    case LBM_WALL_COMP_BUF_NU_T: return w.nu_t;
    case LBM_WALL_COMP_BUF_TAU_W: return w.tau_w;
    case LBM_WALL_COMP_BUF_RHO_W: return w.rho_w;
    case LBM_WALL_COMP_BUF_NU_W: return w.nu_w;
    case LBM_WALL_COMP_BUF_THETA_W: return w.theta_w;
    case LBM_WALL_COMP_BUF_U_S: return w.u_s;
    case LBM_WALL_COMP_BUF_RING_NU_T: return w.ring_nu_t;
    case LBM_WALL_COMP_BUF_LINK_FLUX: return w.lk_flux;
    case LBM_WALL_COMP_BUF_MIX_FLUX: return w.mix_e;
    case LBM_WALL_COMP_BUF_STRESS: return w.given;
    default: return nullptr;
    }
}

// Copies between the host values `data` (node order) and the storage of `buf`, ordered on the
// level's stream; waits for it.
int transfer(lbm_wall_comp_gpu& w, const lbm_comp_view& on, cudaStream_t stream, int32_t buf,
             void* data, uint64_t values, bool to_level) {
    const size_t bytes = values * 8;
    if (bytes == 0) return LBM_OK;
    if (buf == LBM_WALL_COMP_BUF_NT && !on.nt) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_wall_comp_gpu transfer: the level has no nt");
    }
    if (wc::sst_buf(buf) >= 0 && !on.sst) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "lbm_wall_comp_gpu transfer: the level has no sst");
    }
    if (!wc::stored_by_slot(buf)) {
        void* p = plain_buffer(w, buf);
        LBM_CUDA_CHECK(cudaMemcpyAsync(to_level ? p : data, to_level ? data : p, bytes,
                                       to_level ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost,
                                       stream));
        LBM_CUDA_CHECK(cudaStreamSynchronize(stream));
        return LBM_OK;
    }
    void* tmp = nullptr;
    LBM_CUDA_CHECK(cudaMalloc(&tmp, bytes));
    cudaError_t e = cudaSuccess;
    const DevAccess acc = access_of(w, on);
    const int64_t n = w.counts.n_nodes;
    if (to_level) {
        e = cudaMemcpyAsync(tmp, data, bytes, cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess) {
            transfer_kernel<true><<<blocks(n), BLOCK, 0, stream>>>(acc, buf, n, tmp);
            e = cudaGetLastError();
        }
    } else {
        transfer_kernel<false><<<blocks(n), BLOCK, 0, stream>>>(acc, buf, n, tmp);
        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaMemcpyAsync(data, tmp, bytes, cudaMemcpyDeviceToHost, stream);
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    cudaFree(tmp);
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_wall_comp_gpu transfer");
    return LBM_OK;
}

int check_values(const lbm_wall_comp_gpu* level, int32_t buf, const void* data, uint64_t values,
                 const char* who) {
    const int width = wc::buf_width(buf);
    if (!data || width == 0 ||
        values != (uint64_t)wc::buf_entries(level->counts, level->ccounts, buf) * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid buffer, data or count", who);
    }
    return LBM_OK;
}

// ---------------------------------------------------------------- stages

template <int L, class S>
__global__ void node_kernel(int32_t stage, lbm::wall::Table t, wc::CTable ct, wc::CBuffers b,
                            wc::CParams cp, S st) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= wc::stage_nodes(stage, ct, t.n)) return;
    switch (stage) {
    case LBM_WALL_COMP_STAGE_MACRO: wc::kc1_macro(t, ct, b, cp.prm, st, i); break;
    case LBM_WALL_COMP_STAGE_WALL_FUNCTION: wc::kc2_wall_function(t, ct, b, cp, i); break;
    case LBM_WALL_COMP_STAGE_COLLIDE: wc::kc3_collide(t, ct, b, cp, st, i); break;
    case LBM_WALL_COMP_STAGE_REFLECT: wc::kc4_reflect(t, b, i); break;
    case LBM_WALL_COMP_STAGE_GATHER: wc::kc5_gather(t, b, cp.prm, st, i); break;
    case LBM_WALL_COMP_STAGE_FLUX: wc::kc6_node(t, b, i); break;
    default: wc::kc7_node(t, ct, b, cp.prm, i); break;
    }
}

template <int L, class S>
__global__ void ring_kernel(int32_t stage, lbm::wall::Table t, wc::CTable ct, wc::CBuffers b,
                            wc::CParams cp, S st) {
    const int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= wc::stage_rings(stage, ct)) return;
    switch (stage) {
    case LBM_WALL_COMP_STAGE_MACRO: wc::kc1_ring<L>(ct, b, cp.prm, st, r); break;
    case LBM_WALL_COMP_STAGE_COLLIDE: wc::kc3_ring<L>(ct, b, cp.prm, st, r); break;
    case LBM_WALL_COMP_STAGE_FLUX: wc::kc6_ring<L>(ct, b, cp.prm, st, r); break;
    default: wc::kc7_ring(t, ct, b, cp.prm, r); break;
    }
}

template <int L, class S>
__global__ void link_kernel(lbm::wall::Table t, wc::CTable ct, wc::CBuffers b, wc::CParams cp,
                            S st) {
    const int64_t l = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= ct.n_links) return;
    wc::kc6_link<L>(t, ct, b, cp.prm, st, l);
}

__global__ void surfel_kernel(lbm::wall::Table t, wc::CTable ct, wc::CBuffers b, wc::CParams cp) {
    const int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= t.n_surfels) return;
    wc::kc4_surfel(t, ct, b, cp.prm, s);
}

// Queues one stage on `stream`, in the order of the CPU entry point (wall_comp_cpu.cpp): the
// table nodes and the ring cells of a stage are independent, the surfels go before the nodes.
// The nodes and ring cells of the stage: every one of a whole table, the tiers of a part (8.11).
template <int L, class S>
void launch_with(int32_t stage, cudaStream_t stream, const lbm::wall::Table& t,
                 const wc::CTable& ct, const wc::CBuffers& b, const wc::CParams& cp, const S& st) {
    const int64_t n = wc::stage_nodes(stage, ct, t.n);
    const int64_t nr = wc::stage_rings(stage, ct);
    if (stage == LBM_WALL_COMP_STAGE_REFLECT && t.n_surfels > 0) {
        surfel_kernel<<<blocks(t.n_surfels), BLOCK, 0, stream>>>(t, ct, b, cp);
    }
    if (n > 0) node_kernel<L, S><<<blocks(n), BLOCK, 0, stream>>>(stage, t, ct, b, cp, st);
    if (nr > 0) ring_kernel<L, S><<<blocks(nr), BLOCK, 0, stream>>>(stage, t, ct, b, cp, st);
    if (stage == LBM_WALL_COMP_STAGE_FLUX && ct.n_links > 0) {
        link_kernel<L, S><<<blocks(ct.n_links), BLOCK, 0, stream>>>(t, ct, b, cp, st);
    }
}

// launch_with() in the codec of the level's F slots (fp64, or Fx64 on the integer path).
template <int L>
void launch(int32_t stage, cudaStream_t stream, const lbm::wall::Table& t, const wc::CTable& ct,
            const wc::CBuffers& b, const wc::CParams& cp) {
    if (wc::fx_slots(cp.prm)) {
        launch_with<L>(stage, stream, t, ct, b, cp, lbm::StorageFx64(wc::slot_frac(cp.prm)));
    } else {
        launch_with<L>(stage, stream, t, ct, b, cp, lbm::StorageFp64{});
    }
}

} // namespace

extern "C" int32_t lbm_wall_comp_gpu_create(int32_t device, const lbm_wall_table* table,
                                            const lbm_wall_comp_table* comp, int32_t aa,
                                            lbm_wall_comp_gpu** out) {
    const char* who = "lbm_wall_comp_gpu_create";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    *out = nullptr;
    if (int rc = lbm::wall::check_table(table, who)) return rc;
    if (int rc = wc::check_comp_table(*table, comp, who)) return rc;
    for (int64_t i = 0; i < table->n_nodes; ++i) {
        if (table->kind[i] & lbm::wall::KIND_MASS) {
            return lbm::set_error(LBM_ERR_INVALID_ARG,
                                  "%s: node %lld: the compressible stages have no mass exchange",
                                  who, (long long)i);
        }
    }
    lbm_wall_comp_gpu* w = new lbm_wall_comp_gpu();
    const int rc = create_level(device, table, comp, aa, w);
    if (rc != LBM_OK) {
        free_level(w);
        return rc;
    }
    *out = w;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_gpu_destroy(lbm_wall_comp_gpu* level) {
    if (!level) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    LBM_CUDA_CHECK(cudaDeviceSynchronize());
    free_level(level);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_gpu_set(lbm_wall_comp_gpu* level, lbm_gpu_comp* on, int32_t buf,
                                         const void* src, uint64_t values) {
    const char* who = "lbm_wall_comp_gpu_set";
    lbm_comp_view v;
    cudaStream_t stream = nullptr;
    if (int rc = view_on(level, on, &v, &stream, who)) return rc;
    if (int rc = check_values(level, buf, src, values, who)) return rc;
    return transfer(*level, v, stream, buf, const_cast<void*>(src), values, true);
}

extern "C" int32_t lbm_wall_comp_gpu_get(lbm_wall_comp_gpu* level, lbm_gpu_comp* on, int32_t buf,
                                         void* dst, uint64_t values) {
    const char* who = "lbm_wall_comp_gpu_get";
    lbm_comp_view v;
    cudaStream_t stream = nullptr;
    if (int rc = view_on(level, on, &v, &stream, who)) return rc;
    if (int rc = check_values(level, buf, dst, values, who)) return rc;
    return transfer(*level, v, stream, buf, dst, values, false);
}

extern "C" int32_t lbm_wall_comp_gpu_stage(lbm_wall_comp_gpu* level, lbm_gpu_comp* on,
                                           int32_t stage, const lbm_wall_comp_params* params) {
    const char* who = "lbm_wall_comp_gpu_stage";
    lbm_comp_view v;
    cudaStream_t stream = nullptr;
    if (int rc = view_on(level, on, &v, &stream, who)) return rc;
    if (stage == LBM_WALL_COMP_STAGE_SWAP) {
        level->cur = 1 - level->cur;
        return LBM_OK;
    }
    if (stage < LBM_WALL_COMP_STAGE_MACRO || stage > LBM_WALL_COMP_STAGE_ENERGY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: stage %d", who, stage);
    }
    if (int rc = wc::check_comp_params(params, who)) return rc;
    if (int rc = wc::check_sa(params->comp, level->ccounts, v, who)) return rc;
    const wc::CBuffers b = buffers_view(*level, v);
    wc::CParams cp;
    cp.prm = params->comp;
    cp.law = lbm::wall::Spalding{params->kappa, params->b};
    switch (v.layout) {
    case LBM_COMP_LAYOUT_AA_EVEN:
        launch<lbm::comp::LAYOUT_AA_EVEN>(stage, stream, level->table, level->ctable, b, cp);
        break;
    case LBM_COMP_LAYOUT_AA_ODD:
        launch<lbm::comp::LAYOUT_AA_ODD>(stage, stream, level->table, level->ctable, b, cp);
        break;
    default:
        launch<lbm::comp::LAYOUT_TWO>(stage, stream, level->table, level->ctable, b, cp);
        break;
    }
    LBM_CUDA_CHECK(cudaGetLastError());
    return LBM_OK;
}

// ---------------------------------------------------------------- view entry points
// BEGIN AMR pool block (docs/spec/amr_pool.md 14.21; coordinator approved 2026-12-08)
// The entry points above for a level given by its device view and stream instead of a GPU
// compressible level (lbm_gpu_comp): the patch pool keeps its own slot buffers. The checks are
// those of view_on; the bodies those of the entry points above.

namespace {

int view_given(const lbm_wall_comp_gpu* level, const lbm_comp_view* on, int32_t device,
               const char* who) {
    if (!level || !on) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (device != level->device) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the level is on device %d, the wall level on %d", who, device,
                              level->device);
    }
    if ((int64_t)on->n_patches != level->counts.n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the level has %llu patches, the wall table %lld", who,
                              (unsigned long long)on->n_patches,
                              (long long)level->counts.n_patches);
    }
    if ((on->layout != LBM_COMP_LAYOUT_TWO) != level->aa) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a %s level for a wall level %s AA mode",
                              who, on->layout == LBM_COMP_LAYOUT_TWO ? "two-buffer" : "one-buffer",
                              level->aa ? "in" : "not in");
    }
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_wall_comp_gpu_set_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                              int32_t device, void* stream, int32_t buf,
                                              const void* src, uint64_t values) {
    const char* who = "lbm_wall_comp_gpu_set_view";
    if (int rc = view_given(level, on, device, who)) return rc;
    if (int rc = check_values(level, buf, src, values, who)) return rc;
    return transfer(*level, *on, (cudaStream_t)stream, buf, const_cast<void*>(src), values, true);
}

extern "C" int32_t lbm_wall_comp_gpu_get_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                              int32_t device, void* stream, int32_t buf,
                                              void* dst, uint64_t values) {
    const char* who = "lbm_wall_comp_gpu_get_view";
    if (int rc = view_given(level, on, device, who)) return rc;
    if (int rc = check_values(level, buf, dst, values, who)) return rc;
    return transfer(*level, *on, (cudaStream_t)stream, buf, dst, values, false);
}

extern "C" int32_t lbm_wall_comp_gpu_stage_view(lbm_wall_comp_gpu* level,
                                                const lbm_comp_view* on, int32_t device,
                                                void* stream, int32_t stage,
                                                const lbm_wall_comp_params* params) {
    const char* who = "lbm_wall_comp_gpu_stage_view";
    if (int rc = view_given(level, on, device, who)) return rc;
    if (stage == LBM_WALL_COMP_STAGE_SWAP) {
        level->cur = 1 - level->cur;
        return LBM_OK;
    }
    if (stage < LBM_WALL_COMP_STAGE_MACRO || stage > LBM_WALL_COMP_STAGE_ENERGY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: stage %d", who, stage);
    }
    if (int rc = wc::check_comp_params(params, who)) return rc;
    if (int rc = wc::check_sa(params->comp, level->ccounts, *on, who)) return rc;
    const lbm_comp_view& v = *on;
    const cudaStream_t s = (cudaStream_t)stream;
    const wc::CBuffers b = buffers_view(*level, v);
    wc::CParams cp;
    cp.prm = params->comp;
    cp.law = lbm::wall::Spalding{params->kappa, params->b};
    switch (v.layout) {
    case LBM_COMP_LAYOUT_AA_EVEN:
        launch<lbm::comp::LAYOUT_AA_EVEN>(stage, s, level->table, level->ctable, b, cp);
        break;
    case LBM_COMP_LAYOUT_AA_ODD:
        launch<lbm::comp::LAYOUT_AA_ODD>(stage, s, level->table, level->ctable, b, cp);
        break;
    default:
        launch<lbm::comp::LAYOUT_TWO>(stage, s, level->table, level->ctable, b, cp);
        break;
    }
    LBM_CUDA_CHECK(cudaGetLastError());
    return LBM_OK;
}
// END AMR pool block

// ---------------------------------------------------------------- parts (wall_kernel.md 8.11)

namespace {

// F, A or E of the masked cells `rows` (wall_comp_cpu.cpp's transfer_rows, on the device).
template <bool TO_LEVEL>
__global__ void rows_kernel(DevAccess acc, const int64_t* ring_slot, int64_t n, int32_t buf,
                            const int64_t* rows, int64_t n_rows, int64_t* data) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_rows) return;
    const int64_t i = rows[k];
    if (buf == LBM_WALL_COMP_BUF_F) {
        for (int q = 0; q < lbm::Q; ++q) {
            int64_t* s = (int64_t*)acc.f_node(0, i, q);
            int64_t* v = data + (size_t)lbm::Q * k + q;
            if (TO_LEVEL) {
                *s = *v;
            } else {
                *v = *s;
            }
        }
        return;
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
        const int64_t slot = ring_slot[i - n];
        s = buf == LBM_WALL_COMP_BUF_A    ? (int64_t*)(acc.a + slot)
            : buf == LBM_WALL_COMP_BUF_NT ? (int64_t*)(acc.nt + slot)
            : two >= 0                    ? (int64_t*)(acc.sst + wc::sst_index(slot, two))
                                          : acc.e + slot;
    }
    if (TO_LEVEL) {
        *s = data[k];
    } else {
        data[k] = *s;
    }
}

// Copies between the host values `data` (row order) and buffer `buf` of the masked cells `rows`,
// ordered on `stream`; waits for it.
int transfer_rows(lbm_wall_comp_gpu& w, const lbm_comp_view& on, cudaStream_t stream, int32_t buf,
                  const int64_t* rows, uint64_t n_rows, void* data, uint64_t values,
                  bool to_level) {
    if (n_rows == 0) return LBM_OK;
    if (buf == LBM_WALL_COMP_BUF_NT && !on.nt) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_wall_comp_gpu rows: the level has no nt");
    }
    if (wc::sst_buf(buf) >= 0 && !on.sst) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_wall_comp_gpu rows: the level has no sst");
    }
    int64_t* drows = nullptr;
    int64_t* ddata = nullptr;
    LBM_CUDA_CHECK(cudaMalloc((void**)&drows, n_rows * 8));
    cudaError_t e = cudaMalloc((void**)&ddata, values * 8);
    const DevAccess acc = access_of(w, on);
    const int64_t n = w.counts.n_nodes;
    if (e == cudaSuccess) {
        e = cudaMemcpyAsync(drows, rows, n_rows * 8, cudaMemcpyHostToDevice, stream);
    }
    if (to_level) {
        if (e == cudaSuccess) {
            e = cudaMemcpyAsync(ddata, data, values * 8, cudaMemcpyHostToDevice, stream);
        }
        if (e == cudaSuccess) {
            rows_kernel<true><<<blocks((int64_t)n_rows), BLOCK, 0, stream>>>(
                acc, w.ctable.ring_slot, n, buf, drows, (int64_t)n_rows, ddata);
            e = cudaGetLastError();
        }
    } else {
        if (e == cudaSuccess) {
            rows_kernel<false><<<blocks((int64_t)n_rows), BLOCK, 0, stream>>>(
                acc, w.ctable.ring_slot, n, buf, drows, (int64_t)n_rows, ddata);
            e = cudaGetLastError();
        }
        if (e == cudaSuccess) {
            e = cudaMemcpyAsync(data, ddata, values * 8, cudaMemcpyDeviceToHost, stream);
        }
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    cudaFree(drows);
    if (ddata) cudaFree(ddata);
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_wall_comp_gpu rows");
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_wall_comp_gpu_set_tiers(lbm_wall_comp_gpu* level, int64_t n_own,
                                               int64_t n_col, int64_t ring_own,
                                               int64_t ring_col) {
    const char* who = "lbm_wall_comp_gpu_set_tiers";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null level", who);
    if (int rc = wc::check_tiers(level->counts, level->ccounts, n_own, n_col, ring_own, ring_col,
                                 who)) {
        return rc;
    }
    level->ctable.n_own = n_own;
    level->ctable.n_col = n_col;
    level->ctable.ring_own = ring_own;
    level->ctable.ring_col = ring_col;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_comp_gpu_get_rows(lbm_wall_comp_gpu* level, lbm_gpu_comp* on,
                                              int32_t buf, const int64_t* rows, uint64_t n_rows,
                                              void* dst, uint64_t values) {
    const char* who = "lbm_wall_comp_gpu_get_rows";
    lbm_comp_view v;
    cudaStream_t stream = nullptr;
    if (int rc = view_on(level, on, &v, &stream, who)) return rc;
    if (int rc = wc::check_rows(level->counts, level->ccounts, buf, rows, n_rows, dst, values,
                                who)) {
        return rc;
    }
    return transfer_rows(*level, v, stream, buf, rows, n_rows, dst, values, false);
}

extern "C" int32_t lbm_wall_comp_gpu_set_rows(lbm_wall_comp_gpu* level, lbm_gpu_comp* on,
                                              int32_t buf, const int64_t* rows, uint64_t n_rows,
                                              const void* src, uint64_t values) {
    const char* who = "lbm_wall_comp_gpu_set_rows";
    lbm_comp_view v;
    cudaStream_t stream = nullptr;
    if (int rc = view_on(level, on, &v, &stream, who)) return rc;
    if (int rc = wc::check_rows(level->counts, level->ccounts, buf, rows, n_rows, src, values,
                                who)) {
        return rc;
    }
    return transfer_rows(*level, v, stream, buf, rows, n_rows, const_cast<void*>(src), values,
                         true);
}

extern "C" int32_t lbm_wall_comp_gpu_get_rows_view(lbm_wall_comp_gpu* level,
                                                   const lbm_comp_view* on, int32_t device,
                                                   void* stream, int32_t buf, const int64_t* rows,
                                                   uint64_t n_rows, void* dst, uint64_t values) {
    const char* who = "lbm_wall_comp_gpu_get_rows_view";
    if (int rc = view_given(level, on, device, who)) return rc;
    if (int rc = wc::check_rows(level->counts, level->ccounts, buf, rows, n_rows, dst, values,
                                who)) {
        return rc;
    }
    return transfer_rows(*level, *on, (cudaStream_t)stream, buf, rows, n_rows, dst, values, false);
}

extern "C" int32_t lbm_wall_comp_gpu_set_rows_view(lbm_wall_comp_gpu* level,
                                                   const lbm_comp_view* on, int32_t device,
                                                   void* stream, int32_t buf, const int64_t* rows,
                                                   uint64_t n_rows, const void* src,
                                                   uint64_t values) {
    const char* who = "lbm_wall_comp_gpu_set_rows_view";
    if (int rc = view_given(level, on, device, who)) return rc;
    if (int rc = wc::check_rows(level->counts, level->ccounts, buf, rows, n_rows, src, values,
                                who)) {
        return rc;
    }
    return transfer_rows(*level, *on, (cudaStream_t)stream, buf, rows, n_rows,
                         const_cast<void*>(src), values, true);
}

// ==================== wall columns: begin (docs/spec/wall_column.md)

namespace {

__global__ void get_cells_kernel(lbm::wall::Table t, wc::CBuffers b, lbm_comp_params prm,
                                 const int64_t* refs, int64_t n, double* values) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    wc::cell_values(t, b, prm, refs[k], values + wc::CELL_VALUES * k);
}

template <int L, class S>
__global__ void put_cells_kernel(lbm::wall::Table t, wc::CTable ct, wc::CBuffers b,
                                 lbm_comp_params prm, S st, const int64_t* refs, int64_t n,
                                 bool with_f, const double* back) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    wc::put_cell<L>(t, ct, b, prm, st, refs[k], with_f, back + wc::CELL_BACK * k);
}

__global__ void put_stress_kernel(double* given, const uint32_t* nodes, const double* stress,
                                  int64_t n) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) wc::put_stress(given, nodes[k], stress + 4 * k);
}

template <class S>
void launch_put(int32_t layout, cudaStream_t stream, const lbm::wall::Table& t,
                const wc::CTable& ct, const wc::CBuffers& b, const lbm_comp_params& prm,
                const S& st, const int64_t* refs, int64_t n, bool with_f, const double* back) {
    switch (layout) {
    case LBM_COMP_LAYOUT_AA_EVEN:
        put_cells_kernel<lbm::comp::LAYOUT_AA_EVEN, S>
            <<<blocks(n), BLOCK, 0, stream>>>(t, ct, b, prm, st, refs, n, with_f, back);
        break;
    case LBM_COMP_LAYOUT_AA_ODD:
        put_cells_kernel<lbm::comp::LAYOUT_AA_ODD, S>
            <<<blocks(n), BLOCK, 0, stream>>>(t, ct, b, prm, st, refs, n, with_f, back);
        break;
    default:
        put_cells_kernel<lbm::comp::LAYOUT_TWO, S>
            <<<blocks(n), BLOCK, 0, stream>>>(t, ct, b, prm, st, refs, n, with_f, back);
        break;
    }
}

int check_cell_call(const lbm_wall_comp_gpu* level, const lbm_comp_view& on,
                    const lbm_wall_comp_params* params, uint64_t begin, uint64_t end,
                    const void* data, const char* who) {
    if (int rc = wc::check_comp_params(params, who)) return rc;
    if (params->comp.sa == LBM_COMP_SA_OFF) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the wall columns need a turbulence "
                              "model", who);
    }
    if (int rc = wc::check_sa(params->comp, level->ccounts, on, who)) return rc;
    return wc::check_cell_range(level->n_cells, begin, end, data, who);
}

int get_cells(lbm_wall_comp_gpu& w, const lbm_comp_view& on, cudaStream_t stream,
              const lbm_wall_comp_params* params, uint64_t begin, uint64_t end, double* values) {
    const int64_t n = (int64_t)(end - begin);
    if (n == 0) return LBM_OK;
    get_cells_kernel<<<blocks(n), BLOCK, 0, stream>>>(w.table, buffers_view(w, on), params->comp,
                                                      w.cells + begin, n,
                                                      values + wc::CELL_VALUES * begin);
    LBM_CUDA_CHECK(cudaGetLastError());
    return LBM_OK;
}

int put_cells(lbm_wall_comp_gpu& w, const lbm_comp_view& on, cudaStream_t stream,
              const lbm_wall_comp_params* params, uint64_t begin, uint64_t end, bool with_f,
              const double* back) {
    const int64_t n = (int64_t)(end - begin);
    if (n == 0) return LBM_OK;
    const wc::CBuffers b = buffers_view(w, on);
    const lbm_comp_params& prm = params->comp;
    const int64_t* refs = w.cells + begin;
    back += wc::CELL_BACK * begin;
    if (!wc::fx_slots(prm)) {
        launch_put(on.layout, stream, w.table, w.ctable, b, prm, lbm::StorageFp64{}, refs, n,
                   with_f, back);
    } else {
        launch_put(on.layout, stream, w.table, w.ctable, b, prm,
                   lbm::StorageFx64(wc::slot_frac(prm)), refs, n, with_f, back);
    }
    LBM_CUDA_CHECK(cudaGetLastError());
    return LBM_OK;
}

int set_cells(lbm_wall_comp_gpu& w, const int64_t* refs, uint64_t n) {
    LBM_CUDA_CHECK(cudaSetDevice(w.device));
    LBM_CUDA_CHECK(cudaDeviceSynchronize());
    free_cells(&w);
    if (n == 0) return LBM_OK;
    LBM_CUDA_CHECK(cudaMalloc((void**)&w.cells, n * sizeof(int64_t)));
    w.n_cells = n;
    LBM_CUDA_CHECK(cudaMemcpy(w.cells, refs, n * sizeof(int64_t), cudaMemcpyHostToDevice));
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_wall_comp_gpu_set_cells(lbm_wall_comp_gpu* level, const int64_t* refs,
                                               uint64_t n) {
    const char* who = "lbm_wall_comp_gpu_set_cells";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null level", who);
    if (int rc = wc::check_cells(level->counts, refs, n, who)) return rc;
    const int rc = set_cells(*level, refs, n);
    if (rc != LBM_OK) free_cells(level);
    return rc;
}

extern "C" int32_t lbm_wall_comp_gpu_get_cells(lbm_wall_comp_gpu* level, lbm_gpu_comp* on,
                                               const lbm_wall_comp_params* params, uint64_t begin,
                                               uint64_t end, double* values) {
    const char* who = "lbm_wall_comp_gpu_get_cells";
    lbm_comp_view v;
    cudaStream_t stream = nullptr;
    if (int rc = view_on(level, on, &v, &stream, who)) return rc;
    if (int rc = check_cell_call(level, v, params, begin, end, values, who)) return rc;
    return get_cells(*level, v, stream, params, begin, end, values);
}

extern "C" int32_t lbm_wall_comp_gpu_put_cells(lbm_wall_comp_gpu* level, lbm_gpu_comp* on,
                                               const lbm_wall_comp_params* params, uint64_t begin,
                                               uint64_t end, int32_t with_f, const double* back) {
    const char* who = "lbm_wall_comp_gpu_put_cells";
    lbm_comp_view v;
    cudaStream_t stream = nullptr;
    if (int rc = view_on(level, on, &v, &stream, who)) return rc;
    if (int rc = check_cell_call(level, v, params, begin, end, back, who)) return rc;
    return put_cells(*level, v, stream, params, begin, end, with_f != 0, back);
}

extern "C" int32_t lbm_wall_comp_gpu_get_cells_view(lbm_wall_comp_gpu* level,
                                                    const lbm_comp_view* on, int32_t device,
                                                    void* stream,
                                                    const lbm_wall_comp_params* params,
                                                    uint64_t begin, uint64_t end, double* values) {
    const char* who = "lbm_wall_comp_gpu_get_cells_view";
    if (int rc = view_given(level, on, device, who)) return rc;
    if (int rc = check_cell_call(level, *on, params, begin, end, values, who)) return rc;
    return get_cells(*level, *on, (cudaStream_t)stream, params, begin, end, values);
}

extern "C" int32_t lbm_wall_comp_gpu_put_cells_view(lbm_wall_comp_gpu* level,
                                                    const lbm_comp_view* on, int32_t device,
                                                    void* stream,
                                                    const lbm_wall_comp_params* params,
                                                    uint64_t begin, uint64_t end, int32_t with_f,
                                                    const double* back) {
    const char* who = "lbm_wall_comp_gpu_put_cells_view";
    if (int rc = view_given(level, on, device, who)) return rc;
    if (int rc = check_cell_call(level, *on, params, begin, end, back, who)) return rc;
    return put_cells(*level, *on, (cudaStream_t)stream, params, begin, end, with_f != 0, back);
}

extern "C" int32_t lbm_wall_comp_gpu_put_stress(lbm_wall_comp_gpu* level, void* stream,
                                                const uint32_t* nodes, const double* stress,
                                                uint64_t n) {
    const char* who = "lbm_wall_comp_gpu_put_stress";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null level", who);
    if (int rc = wc::check_stress(level->counts, nodes, stress, n, who)) return rc;
    if (n == 0) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    put_stress_kernel<<<blocks((int64_t)n), BLOCK, 0, (cudaStream_t)stream>>>(
        level->given, nodes, stress, (int64_t)n);
    LBM_CUDA_CHECK(cudaGetLastError());
    return LBM_OK;
}
// ==================== wall columns: end
