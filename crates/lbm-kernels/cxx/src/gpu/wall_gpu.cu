// GPU entry points of the wall kernels (lbm_wall.h).
#include <cuda_runtime.h>

#include "lbm/error.h"
#include "lbm/wall.h"
#include "lbm_wall.h"

namespace {

int wall_cuda_fail(cudaError_t e, const char* what) {
    return lbm::set_error(LBM_ERR_CUDA, "%s: %s", what, cudaGetErrorString(e));
}

__global__ void wall_math_kernel(int32_t fn, lbm::wall::Spalding s, const double* in,
                                 double* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t k = lbm::wall::math_inputs(fn);
    out[i] = lbm::wall::math_eval(fn, s, in + (size_t)i * k);
}

} // namespace

extern "C" int32_t lbm_gpu_wall_math_eval(int32_t device, int32_t fn, double kappa, double b,
                                          const double* in, double* out, uint32_t n) {
    if (!in || !out || fn < LBM_WALL_MATH_EXP || fn > LBM_WALL_MATH_ASIN) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_wall_math_eval: invalid argument");
    }
    if (n == 0) return LBM_OK;
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) return wall_cuda_fail(e, "lbm_gpu_wall_math_eval: cudaSetDevice");
    const size_t in_bytes = (size_t)n * lbm::wall::math_inputs(fn) * sizeof(double);
    const size_t out_bytes = (size_t)n * sizeof(double);
    double* d_in = nullptr;
    double* d_out = nullptr;
    e = cudaMalloc(&d_in, in_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&d_out, out_bytes);
    if (e == cudaSuccess) e = cudaMemcpy(d_in, in, in_bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) {
        const uint32_t block = 128;
        wall_math_kernel<<<(n + block - 1) / block, block>>>(fn, lbm::wall::Spalding{kappa, b},
                                                              d_in, d_out, n);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost);
    int rc = LBM_OK;
    if (e != cudaSuccess) rc = wall_cuda_fail(e, "lbm_gpu_wall_math_eval");
    if (d_in) cudaFree(d_in);
    if (d_out) cudaFree(d_out);
    return rc;
}

// ---------------------------------------------------------------- W1: wall-node level

#include <vector>

#include "cuda_util.h"
#include "lbm/wall_level.h"

struct lbm_wall_gpu {
    int32_t device = 0;
    lbm_wall_table counts; // the counts of the table (host copy of the node slots below)
    std::vector<int64_t> node_slot_host;
    lbm::wall::Table table; // device pointers
#define LBM_WALL_DEV_MEMBER(type, name, len) type* d_##name = nullptr;
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_DEV_MEMBER)
#undef LBM_WALL_DEV_MEMBER
    // Patch and secondary F, [cur] is the source. The patch buffers f and m are allocated at
    // the first call that uses them (none of the _on calls does).
    double* f[2] = {nullptr, nullptr};
    double* s[2] = {nullptr, nullptr};
    double* m = nullptr;
    double* sm = nullptr;
    double* post = nullptr;
    double* refl = nullptr;
    double* u_tau = nullptr;
    double* t_dir = nullptr;
    double* x = nullptr;
    double* exch = nullptr;
    double* fric = nullptr;
    double* dm = nullptr;
    double* drho = nullptr;
    double* nu_t = nullptr;
    double* carry = nullptr;
    // wall elements: reflected values [n_surfels][27] and stress [n_surfels][3] (K4s)
    double* sf_refl = nullptr;
    double* sf_phi = nullptr;
    // AA mode (W3b): F of every node in node order, [n][27] each, [cur] is the source.
    double* nf[2] = {nullptr, nullptr};
    bool aa = false;
    int cur = 0;
};

namespace {

template <int STAGE, class S>
__global__ void wall_stage_kernel(lbm::wall::Table t, lbm::wall::Buffers b,
                                  lbm::wall::StepParams sp, S codec) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t.n) return;
    lbm::wall::run_stage(STAGE, t, b, sp, codec, i);
}

// K4s of every surfel (wall elements, before K4), M and the post-collision values through MV.
template <class MV>
__global__ void wall_surfel_kernel(lbm::wall::Table t, lbm::wall::Buffers b, MV mv) {
    const int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= t.n_surfels) return;
    lbm::wall::k4_surfel(t, b, mv, s);
}

template <class MV>
void launch_surfels(cudaStream_t stream, const lbm::wall::Table& t, const lbm::wall::Buffers& b,
                    const MV& mv) {
    if (t.n_surfels == 0) return;
    const uint32_t block = 128;
    const uint32_t grid = (uint32_t)((t.n_surfels + block - 1) / block);
    wall_surfel_kernel<MV><<<grid, block, 0, stream>>>(t, b, mv);
}

// Queues stage `stage` (MACRO..GATHER) on all n table nodes on `stream`; REFLECT reflects the
// surfels first.
template <class S>
void launch_stage(int32_t stage, int64_t n, cudaStream_t stream, const lbm::wall::Table& t,
                  const lbm::wall::Buffers& b, const lbm::wall::StepParams& sp, const S& codec) {
    const uint32_t block = 128;
    const uint32_t grid = (uint32_t)((n + block - 1) / block);
    if (stage == lbm::wall::STAGE_REFLECT) launch_surfels(stream, t, b, lbm::StorageFp64{});
    switch (stage) {
    case lbm::wall::STAGE_MACRO:
        wall_stage_kernel<lbm::wall::STAGE_MACRO, S><<<grid, block, 0, stream>>>(t, b, sp, codec);
        break;
    case lbm::wall::STAGE_WALL_FUNCTION:
        wall_stage_kernel<lbm::wall::STAGE_WALL_FUNCTION, S>
            <<<grid, block, 0, stream>>>(t, b, sp, codec);
        break;
    case lbm::wall::STAGE_COLLIDE:
        wall_stage_kernel<lbm::wall::STAGE_COLLIDE, S><<<grid, block, 0, stream>>>(t, b, sp, codec);
        break;
    case lbm::wall::STAGE_REFLECT:
        wall_stage_kernel<lbm::wall::STAGE_REFLECT, S><<<grid, block, 0, stream>>>(t, b, sp, codec);
        break;
    case lbm::wall::STAGE_MASS:
        wall_stage_kernel<lbm::wall::STAGE_MASS, S><<<grid, block, 0, stream>>>(t, b, sp, codec);
        break;
    default:
        wall_stage_kernel<lbm::wall::STAGE_GATHER, S><<<grid, block, 0, stream>>>(t, b, sp, codec);
        break;
    }
}

template <int STAGE, int CHECK>
__global__ void wall_stage_int_kernel(lbm::wall::Table t, lbm::wall::Buffers b,
                                      lbm::wall::StepParams sp, lbm_int_consts k,
                                      uint32_t* range_flags) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t.n) return;
    const uint32_t flags = lbm::wall::run_stage_int<CHECK>(STAGE, t, b, sp, k, i);
    if (flags) atomicOr(range_flags, flags);
}

// Queues stage `stage` of the integer path on all n table nodes on `stream`; the range bits
// go to the level's record.
template <int CHECK>
void launch_stage_int(int32_t stage, int64_t n, cudaStream_t stream, const lbm::wall::Table& t,
                      const lbm::wall::Buffers& b, const lbm::wall::StepParams& sp,
                      const lbm_int_consts& k, uint32_t* range) {
    const uint32_t block = 128;
    const uint32_t grid = (uint32_t)((n + block - 1) / block);
    if (stage == lbm::wall::STAGE_REFLECT) launch_surfels(stream, t, b, lbm::StorageFx64(k.s));
    switch (stage) {
    case lbm::wall::STAGE_MACRO:
        wall_stage_int_kernel<lbm::wall::STAGE_MACRO, CHECK><<<grid, block, 0, stream>>>(t, b, sp, k, range);
        break;
    case lbm::wall::STAGE_WALL_FUNCTION:
        wall_stage_int_kernel<lbm::wall::STAGE_WALL_FUNCTION, CHECK>
            <<<grid, block, 0, stream>>>(t, b, sp, k, range);
        break;
    case lbm::wall::STAGE_COLLIDE:
        wall_stage_int_kernel<lbm::wall::STAGE_COLLIDE, CHECK><<<grid, block, 0, stream>>>(t, b, sp, k, range);
        break;
    case lbm::wall::STAGE_REFLECT:
        wall_stage_int_kernel<lbm::wall::STAGE_REFLECT, CHECK><<<grid, block, 0, stream>>>(t, b, sp, k, range);
        break;
    case lbm::wall::STAGE_MASS:
        wall_stage_int_kernel<lbm::wall::STAGE_MASS, CHECK><<<grid, block, 0, stream>>>(t, b, sp, k, range);
        break;
    default:
        wall_stage_int_kernel<lbm::wall::STAGE_GATHER, CHECK><<<grid, block, 0, stream>>>(t, b, sp, k, range);
        break;
    }
}

template <class T> int dev_alloc(T** p, size_t len) {
    *p = nullptr;
    if (len == 0) return LBM_OK;
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), len * sizeof(T)));
    LBM_CUDA_CHECK(cudaMemset(*p, 0, len * sizeof(T)));
    return LBM_OK;
}

template <class T> int dev_upload(T** p, const T* src, size_t len) {
    const int rc = dev_alloc(p, len);
    if (rc != LBM_OK || len == 0) return rc;
    LBM_CUDA_CHECK(cudaMemcpy(*p, src, len * sizeof(T), cudaMemcpyHostToDevice));
    return LBM_OK;
}

void free_level(lbm_wall_gpu* w) {
#define LBM_WALL_DEV_FREE(type, name, len)                                                   \
    if (w->d_##name) cudaFree(w->d_##name);
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_DEV_FREE)
#undef LBM_WALL_DEV_FREE
    double* bufs[] = {w->f[0], w->f[1], w->s[0], w->s[1], w->m, w->sm, w->post, w->refl,
                      w->u_tau, w->t_dir, w->x, w->exch, w->fric, w->dm, w->drho, w->nu_t,
                      w->carry, w->sf_refl, w->sf_phi, w->nf[0], w->nf[1]};
    for (double* p : bufs) {
        if (p) cudaFree(p);
    }
    delete w;
}

// The level's own patch buffers, allocated now if missing (the device is selected).
int ensure_own(lbm_wall_gpu& w) {
    if (w.m || lbm::wall::patch_m_len(w.counts) == 0) return LBM_OK;
    for (int k = 0; k < 2; ++k) {
        if (int rc = dev_alloc(&w.f[k], lbm::wall::patch_f_len(w.counts))) return rc;
    }
    return dev_alloc(&w.m, lbm::wall::patch_m_len(w.counts));
}

lbm::wall::Buffers gpu_buffers(const lbm_wall_gpu& w) {
    lbm::wall::Buffers b;
    b.f_src = w.f[w.cur];
    b.f_dst = w.f[1 - w.cur];
    b.s_src = w.s[w.cur];
    b.s_dst = w.s[1 - w.cur];
    b.m = w.m;
    b.s_m = w.sm;
    b.post = w.post;
    b.refl = w.refl;
    b.u_tau = w.u_tau;
    b.t_dir = w.t_dir;
    b.x = w.x;
    b.exch = w.exch;
    b.fric = w.fric;
    b.dm = w.dm;
    b.drho = w.drho;
    b.nu_t = w.nu_t;
    b.carry = w.carry;
    b.sf_refl = w.sf_refl;
    b.sf_phi = w.sf_phi;
    b.aa = lbm::wall::AA_NONE;
    b.nbr = nullptr;
    return b;
}

double* gpu_node_buffer(const lbm_wall_gpu& w, int32_t buf) {
    switch (buf) {
    case LBM_WALL_BUF_POST: return w.post;
    case LBM_WALL_BUF_REFL: return w.refl;
    case LBM_WALL_BUF_U_TAU: return w.u_tau;
    case LBM_WALL_BUF_T_DIR: return w.t_dir;
    case LBM_WALL_BUF_X: return w.x;
    case LBM_WALL_BUF_EXCHANGE: return w.exch;
    case LBM_WALL_BUF_FRICTION: return w.fric;
    case LBM_WALL_BUF_DM: return w.dm;
    case LBM_WALL_BUF_DRHO: return w.drho;
    case LBM_WALL_BUF_NU_T: return w.nu_t;
    case LBM_WALL_BUF_CARRY: return w.carry;
    default: return nullptr;
    }
}

// The patch and secondary device buffers that hold `buf` (F, F_DST or M).
void slot_buffers(const lbm_wall_gpu& w, int32_t buf, double** patch, double** sec,
                  size_t* patch_len, size_t* sec_len) {
    if (buf == LBM_WALL_BUF_M) {
        *patch = w.m;
        *sec = w.sm;
        *patch_len = lbm::wall::patch_m_len(w.counts);
        *sec_len = lbm::wall::sec_m_len(w.counts);
    } else {
        const int k = buf == LBM_WALL_BUF_F ? w.cur : 1 - w.cur;
        *patch = w.f[k];
        *sec = w.s[k];
        *patch_len = lbm::wall::patch_f_len(w.counts);
        *sec_len = lbm::wall::sec_f_len(w.counts);
    }
}

lbm::wall::StepParams gpu_step_params(const lbm_wall_params& p) {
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

int create_level(int32_t device, const lbm_wall_table* table, lbm_wall_gpu* w) {
    LBM_CUDA_CHECK(cudaSetDevice(device));
    w->device = device;
    w->counts = *table;
    const size_t n = (size_t)table->n_nodes, links = (size_t)table->n_links,
                 col = (size_t)table->n_collected, edges = (size_t)table->n_edges,
                 rows = (size_t)table->n_rows, surf = (size_t)table->n_surfels,
                 se = (size_t)table->n_surfel_entries, ne = (size_t)table->n_node_entries;
    w->node_slot_host.assign(table->node_slot, table->node_slot + n);
    w->counts.node_slot = w->node_slot_host.data();
    int rc = LBM_OK;
#define LBM_WALL_DEV_UPLOAD(type, name, len)                                                 \
    if (rc == LBM_OK) rc = dev_upload(&w->d_##name, table->name, (len));                     \
    w->table.name = w->d_##name;
    LBM_WALL_TABLE_ARRAYS(LBM_WALL_DEV_UPLOAD)
#undef LBM_WALL_DEV_UPLOAD
    w->table.n = table->n_nodes;
    w->table.n_surfels = table->n_surfels;
    for (int k = 0; k < 2 && rc == LBM_OK; ++k) {
        rc = dev_alloc(&w->s[k], lbm::wall::sec_f_len(*table));
    }
    if (rc == LBM_OK) rc = dev_alloc(&w->sm, lbm::wall::sec_m_len(*table));
    if (rc == LBM_OK) rc = dev_alloc(&w->post, n * lbm::Q);
    if (rc == LBM_OK) rc = dev_alloc(&w->refl, n * lbm::Q);
    if (rc == LBM_OK) rc = dev_alloc(&w->u_tau, n);
    if (rc == LBM_OK) rc = dev_alloc(&w->t_dir, n * 3);
    if (rc == LBM_OK) rc = dev_alloc(&w->x, n * 3);
    if (rc == LBM_OK) rc = dev_alloc(&w->exch, n * 3);
    if (rc == LBM_OK) rc = dev_alloc(&w->fric, n * 3);
    if (rc == LBM_OK) rc = dev_alloc(&w->dm, n);
    if (rc == LBM_OK) rc = dev_alloc(&w->drho, n);
    if (rc == LBM_OK) rc = dev_alloc(&w->nu_t, n);
    if (rc == LBM_OK) rc = dev_alloc(&w->carry, n);
    if (rc == LBM_OK) rc = dev_alloc(&w->sf_refl, surf * lbm::Q);
    if (rc == LBM_OK) rc = dev_alloc(&w->sf_phi, surf * 3);
    // the uploads from pageable memory may still be in flight when cudaMemcpy returns; the
    // stages run on other streams
    if (rc == LBM_OK) LBM_CUDA_CHECK(cudaDeviceSynchronize());
    return rc;
}

} // namespace

extern "C" int32_t lbm_wall_gpu_create(int32_t device, const lbm_wall_table* table,
                                       lbm_wall_gpu** out) {
    const char* who = "lbm_wall_gpu_create";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    *out = nullptr;
    int rc = lbm::wall::check_table(table, who);
    if (rc != LBM_OK) return rc;
    lbm_wall_gpu* w = new lbm_wall_gpu();
    rc = create_level(device, table, w);
    if (rc != LBM_OK) {
        free_level(w);
        return rc;
    }
    *out = w;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_gpu_destroy(lbm_wall_gpu* level) {
    if (!level) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    free_level(level);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_gpu_set(lbm_wall_gpu* level, int32_t buf, const double* src,
                                    uint64_t values) {
    const char* who = "lbm_wall_gpu_set";
    const int width = lbm::wall::buf_width(buf);
    if (!level || !src || width == 0 ||
        values != (uint64_t)level->counts.n_nodes * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    if (int rc = ensure_own(*level)) return rc;
    if (values == 0) return LBM_OK;
    double* node = gpu_node_buffer(*level, buf);
    if (node) {
        LBM_CUDA_CHECK(cudaMemcpy(node, src, values * sizeof(double), cudaMemcpyHostToDevice));
        return LBM_OK;
    }
    double *patch, *sec;
    size_t plen, slen;
    slot_buffers(*level, buf, &patch, &sec, &plen, &slen);
    std::vector<double> hp(plen), hs(slen);
    if (plen) LBM_CUDA_CHECK(cudaMemcpy(hp.data(), patch, plen * sizeof(double), cudaMemcpyDeviceToHost));
    if (slen) LBM_CUDA_CHECK(cudaMemcpy(hs.data(), sec, slen * sizeof(double), cudaMemcpyDeviceToHost));
    lbm::wall::scatter(level->counts, width, lbm::StorageFp64{}, src, hp.data(), hs.data());
    if (plen) LBM_CUDA_CHECK(cudaMemcpy(patch, hp.data(), plen * sizeof(double), cudaMemcpyHostToDevice));
    if (slen) LBM_CUDA_CHECK(cudaMemcpy(sec, hs.data(), slen * sizeof(double), cudaMemcpyHostToDevice));
    return LBM_OK;
}

extern "C" int32_t lbm_wall_gpu_get(const lbm_wall_gpu* level, int32_t buf, double* dst,
                                    uint64_t values) {
    const char* who = "lbm_wall_gpu_get";
    const int width = lbm::wall::buf_width(buf);
    if (!level || !dst || width == 0 ||
        values != (uint64_t)level->counts.n_nodes * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    if (int rc = ensure_own(const_cast<lbm_wall_gpu&>(*level))) return rc;
    if (values == 0) return LBM_OK;
    double* node = gpu_node_buffer(*level, buf);
    if (node) {
        LBM_CUDA_CHECK(cudaMemcpy(dst, node, values * sizeof(double), cudaMemcpyDeviceToHost));
        return LBM_OK;
    }
    double *patch, *sec;
    size_t plen, slen;
    slot_buffers(*level, buf, &patch, &sec, &plen, &slen);
    std::vector<double> hp(plen), hs(slen);
    if (plen) LBM_CUDA_CHECK(cudaMemcpy(hp.data(), patch, plen * sizeof(double), cudaMemcpyDeviceToHost));
    if (slen) LBM_CUDA_CHECK(cudaMemcpy(hs.data(), sec, slen * sizeof(double), cudaMemcpyDeviceToHost));
    lbm::wall::gather(level->counts, width, lbm::StorageFp64{}, hp.data(), hs.data(), dst);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_gpu_stage(lbm_wall_gpu* level, int32_t stage,
                                      const lbm_wall_params* params) {
    const char* who = "lbm_wall_gpu_stage";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    if (stage == LBM_WALL_STAGE_SWAP) {
        level->cur = 1 - level->cur;
        return LBM_OK;
    }
    if (!params || stage < LBM_WALL_STAGE_MACRO || stage > LBM_WALL_STAGE_GATHER) {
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
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    if (int rc = ensure_own(*level)) return rc;
    const int64_t n = level->counts.n_nodes;
    if (n == 0) return LBM_OK;
    const lbm::wall::Buffers b = gpu_buffers(*level);
    const lbm::wall::StepParams sp = gpu_step_params(*params);
    launch_stage(stage, n, nullptr, level->table, b, sp, lbm::StorageFp64{});
    LBM_CUDA_CHECK(cudaGetLastError());
    LBM_CUDA_CHECK(cudaDeviceSynchronize());
    return LBM_OK;
}

// ---------------------------------------------------------------- W2: on a regular level

namespace {

// Table-node order <-> the storage of F (width 27, codec S) or M (width 4, fp64), on the
// device.
template <class S>
__global__ void wall_scatter_kernel(const int64_t* node_slot, int64_t n, int width, S codec,
                                    const double* src, void* patch, void* sec) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    lbm::wall::scatter_node(node_slot, i, width, codec, src, patch, sec);
}

template <class S>
__global__ void wall_gather_kernel(const int64_t* node_slot, int64_t n, int width, S codec,
                                   const void* patch, const void* sec, double* dst) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    lbm::wall::gather_node(node_slot, i, width, codec, patch, sec, dst);
}

// Node order <-> a buffer in node order (the node F buffers of AA mode), through codec S.
template <class S>
__global__ void wall_store_kernel(uint64_t values, S codec, const double* src, void* dst) {
    const uint64_t k = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= values) return;
    codec.store(dst, (size_t)k, src[k]);
}

template <class S>
__global__ void wall_load_kernel(uint64_t values, S codec, const void* src, double* dst) {
    const uint64_t k = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= values) return;
    dst[k] = codec.load(src, (size_t)k);
}

// Checks a level view against the wall level and selects the device.
int check_view(const lbm_wall_gpu* level, const lbm_gpu_level_view& v, const char* who) {
    if (v.device != level->device || (int64_t)v.n_patches != level->counts.n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: a level of %llu patches on device %d; the wall table has %lld "
                              "patches on device %d",
                              who, (unsigned long long)v.n_patches, v.device,
                              (long long)level->counts.n_patches, level->device);
    }
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    return LBM_OK;
}

// The view of a two-buffer level `on`, checked against the wall level (not in AA mode).
int view_on(const lbm_wall_gpu* level, lbm_gpu_level* on, lbm_gpu_level_view* v,
            const char* who) {
    if (!level || !on) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (level->aa) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the wall level is in AA mode; use the _aa calls", who);
    }
    if (int rc = lbm_gpu_level_get_view(on, v)) return rc;
    return check_view(level, *v, who);
}

// The view of a one-buffer level `on` (f_src = f_dst = its F), checked against the wall level
// (in AA mode).
int view_on_aa(const lbm_wall_gpu* level, lbm_gpu_aa_level* on, lbm_gpu_level_view* v,
               const char* who) {
    if (!level || !on) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (!level->aa) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the wall level is not in AA mode (lbm_wall_gpu_set_aa)", who);
    }
    if (int rc = lbm_gpu_aa_level_get_view(on, v)) return rc;
    return check_view(level, *v, who);
}

// The patch buffer of `on` that holds `buf` and the secondary buffer of the wall level.
void* level_buffer(const lbm_gpu_level_view& v, const lbm_wall_gpu& w, int32_t buf, void** sec) {
    switch (buf) {
    case LBM_WALL_BUF_F: *sec = w.s[w.cur]; return v.f_src;
    case LBM_WALL_BUF_F_DST: *sec = w.s[1 - w.cur]; return v.f_dst;
    case LBM_WALL_BUF_M: *sec = w.sm; return v.m;
    default: *sec = nullptr; return nullptr;
    }
}

// AA mode: the node buffer that holds F (the source) or F_DST; null otherwise.
double* aa_f_buffer(const lbm_wall_gpu& w, int32_t buf) {
    if (!w.aa) return nullptr;
    if (buf == LBM_WALL_BUF_F) return w.nf[w.cur];
    if (buf == LBM_WALL_BUF_F_DST) return w.nf[1 - w.cur];
    return nullptr;
}

int set_on_view(lbm_wall_gpu* level, const lbm_gpu_level_view& v, int32_t storage, int32_t frac,
                int32_t buf, const double* src, uint64_t values, const char* who) {
    if (int rc = lbm::wall::check_wall_storage(storage, frac, who)) return rc;
    const int width = lbm::wall::buf_width(buf);
    if (!src || width == 0 || values != (uint64_t)level->counts.n_nodes * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    cudaStream_t st = static_cast<cudaStream_t>(v.stream);
    LBM_CUDA_CHECK(cudaStreamSynchronize(st));
    if (values == 0) return LBM_OK;
    double* nf = aa_f_buffer(*level, buf);
    void* sec;
    void* patch = level_buffer(v, *level, buf, &sec);
    // copies on the level's stream, so that the stages queued after them see the data
    if (!nf && !patch) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(gpu_node_buffer(*level, buf), src, values * sizeof(double),
                                       cudaMemcpyHostToDevice, st));
        LBM_CUDA_CHECK(cudaStreamSynchronize(st));
        return LBM_OK;
    }
    double* tmp = nullptr;
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&tmp), values * sizeof(double)));
    cudaError_t e = cudaMemcpyAsync(tmp, src, values * sizeof(double), cudaMemcpyHostToDevice, st);
    if (e == cudaSuccess) {
        if (nf) {
            const uint32_t grid = (uint32_t)((values + 127) / 128);
            lbm::wall::with_f_codec(storage, frac, [&](auto codec) {
                wall_store_kernel<<<grid, 128, 0, st>>>(values, codec, tmp, nf);
            });
        } else {
            const int64_t n = level->counts.n_nodes;
            const uint32_t grid = (uint32_t)((n + 127) / 128);
            const int64_t* slots = level->table.node_slot;
            auto launch = [&](auto codec) {
                wall_scatter_kernel<<<grid, 128, 0, st>>>(slots, n, width, codec, tmp, patch, sec);
            };
            if (buf == LBM_WALL_BUF_M) {
                lbm::wall::with_m_codec(storage, frac, launch);
            } else {
                lbm::wall::with_f_codec(storage, frac, launch);
            }
        }
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    cudaFree(tmp);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

int get_on_view(lbm_wall_gpu* level, const lbm_gpu_level_view& v, int32_t storage, int32_t frac,
                int32_t buf, double* dst, uint64_t values, const char* who) {
    if (int rc = lbm::wall::check_wall_storage(storage, frac, who)) return rc;
    const int width = lbm::wall::buf_width(buf);
    if (!dst || width == 0 || values != (uint64_t)level->counts.n_nodes * (uint64_t)width) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    cudaStream_t st = static_cast<cudaStream_t>(v.stream);
    LBM_CUDA_CHECK(cudaStreamSynchronize(st));
    if (values == 0) return LBM_OK;
    const double* nf = aa_f_buffer(*level, buf);
    void* sec;
    const void* patch = level_buffer(v, *level, buf, &sec);
    if (!nf && !patch) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(dst, gpu_node_buffer(*level, buf), values * sizeof(double),
                                       cudaMemcpyDeviceToHost, st));
        LBM_CUDA_CHECK(cudaStreamSynchronize(st));
        return LBM_OK;
    }
    double* tmp = nullptr;
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&tmp), values * sizeof(double)));
    if (nf) {
        const uint32_t grid = (uint32_t)((values + 127) / 128);
        lbm::wall::with_f_codec(storage, frac, [&](auto codec) {
            wall_load_kernel<<<grid, 128, 0, st>>>(values, codec, nf, tmp);
        });
    } else {
        const int64_t n = level->counts.n_nodes;
        const uint32_t grid = (uint32_t)((n + 127) / 128);
        const int64_t* slots = level->table.node_slot;
        auto launch = [&](auto codec) {
            wall_gather_kernel<<<grid, 128, 0, st>>>(slots, n, width, codec, patch, sec, tmp);
        };
        if (buf == LBM_WALL_BUF_M) {
            lbm::wall::with_m_codec(storage, frac, launch);
        } else {
            lbm::wall::with_f_codec(storage, frac, launch);
        }
    }
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e == cudaSuccess) e = cudaMemcpy(dst, tmp, values * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(tmp);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

int stage_on_view(lbm_wall_gpu* level, const lbm_gpu_level_view& v, int32_t stage,
                  const lbm_wall_params* params, const char* who) {
    if (stage == LBM_WALL_STAGE_SWAP) {
        level->cur = 1 - level->cur;
        return LBM_OK;
    }
    if (!params || stage < LBM_WALL_STAGE_MACRO || stage > LBM_WALL_STAGE_GATHER) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: invalid argument", who);
    }
    if (int rc = lbm::wall::check_wall_params(*params, who)) return rc;
    if ((params->aa_step != LBM_WALL_AA_NONE) != level->aa) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: aa_step %d on a wall level %s AA mode",
                              who, params->aa_step, level->aa ? "in" : "not in");
    }
    const int64_t n = level->counts.n_nodes;
    if (n == 0) return LBM_OK;
    lbm::wall::Buffers b = gpu_buffers(*level);
    b.f_src = v.f_src;
    b.f_dst = v.f_dst;
    b.m = v.m;
    if (level->aa) {
        // one F buffer on the level (the view gives it as both), the nodes' own in nf
        b.s_src = level->nf[level->cur];
        b.s_dst = level->nf[1 - level->cur];
        b.aa = params->aa_step;
        b.nbr = v.nbr;
    }
    const lbm::wall::StepParams sp = gpu_step_params(*params);
    cudaStream_t st = static_cast<cudaStream_t>(v.stream);
    if (params->storage == LBM_STORAGE_INT64) {
        const lbm_int_consts& k = *params->int_consts;
        switch (k.check) {
        case LBM_CHECK_NONE:
            launch_stage_int<LBM_CHECK_NONE>(stage, n, st, level->table, b, sp, k, v.range_flags);
            break;
        case LBM_CHECK_RANGE:
            launch_stage_int<LBM_CHECK_RANGE>(stage, n, st, level->table, b, sp, k, v.range_flags);
            break;
        default:
            launch_stage_int<LBM_CHECK_FULL>(stage, n, st, level->table, b, sp, k, v.range_flags);
            break;
        }
    } else {
        lbm::wall::with_f_codec(params->storage, params->frac, [&](auto codec) {
            launch_stage(stage, n, st, level->table, b, sp, codec);
        });
    }
    LBM_CUDA_CHECK(cudaGetLastError());
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_wall_gpu_set_on(lbm_wall_gpu* level, lbm_gpu_level* on, int32_t storage,
                                       int32_t frac, int32_t buf, const double* src,
                                       uint64_t values) {
    const char* who = "lbm_wall_gpu_set_on";
    lbm_gpu_level_view v;
    if (int rc = view_on(level, on, &v, who)) return rc;
    return set_on_view(level, v, storage, frac, buf, src, values, who);
}

extern "C" int32_t lbm_wall_gpu_get_on(lbm_wall_gpu* level, lbm_gpu_level* on, int32_t storage,
                                       int32_t frac, int32_t buf, double* dst, uint64_t values) {
    const char* who = "lbm_wall_gpu_get_on";
    lbm_gpu_level_view v;
    if (int rc = view_on(level, on, &v, who)) return rc;
    return get_on_view(level, v, storage, frac, buf, dst, values, who);
}

extern "C" int32_t lbm_wall_gpu_stage_on(lbm_wall_gpu* level, lbm_gpu_level* on, int32_t stage,
                                         const lbm_wall_params* params) {
    const char* who = "lbm_wall_gpu_stage_on";
    lbm_gpu_level_view v;
    if (int rc = view_on(level, on, &v, who)) return rc;
    return stage_on_view(level, v, stage, params, who);
}

// ---------------------------------------------------------------- W3b: one-buffer levels

extern "C" int32_t lbm_wall_gpu_set_aa(lbm_wall_gpu* level, int32_t on) {
    const char* who = "lbm_wall_gpu_set_aa";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    LBM_CUDA_CHECK(cudaSetDevice(level->device));
    LBM_CUDA_CHECK(cudaDeviceSynchronize());
    for (int k = 0; k < 2; ++k) {
        if (level->nf[k]) LBM_CUDA_CHECK(cudaFree(level->nf[k]));
        level->nf[k] = nullptr;
    }
    level->aa = false;
    if (!on) return LBM_OK;
    const size_t len = (size_t)level->counts.n_nodes * lbm::Q;
    for (int k = 0; k < 2; ++k) {
        if (int rc = dev_alloc(&level->nf[k], len)) return rc;
    }
    level->aa = true;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_gpu_set_on_aa(lbm_wall_gpu* level, lbm_gpu_aa_level* on,
                                          int32_t storage, int32_t frac, int32_t buf,
                                          const double* src, uint64_t values) {
    const char* who = "lbm_wall_gpu_set_on_aa";
    lbm_gpu_level_view v;
    if (int rc = view_on_aa(level, on, &v, who)) return rc;
    return set_on_view(level, v, storage, frac, buf, src, values, who);
}

extern "C" int32_t lbm_wall_gpu_get_on_aa(lbm_wall_gpu* level, lbm_gpu_aa_level* on,
                                          int32_t storage, int32_t frac, int32_t buf,
                                          double* dst, uint64_t values) {
    const char* who = "lbm_wall_gpu_get_on_aa";
    lbm_gpu_level_view v;
    if (int rc = view_on_aa(level, on, &v, who)) return rc;
    return get_on_view(level, v, storage, frac, buf, dst, values, who);
}

extern "C" int32_t lbm_wall_gpu_stage_on_aa(lbm_wall_gpu* level, lbm_gpu_aa_level* on,
                                            int32_t stage, const lbm_wall_params* params) {
    const char* who = "lbm_wall_gpu_stage_on_aa";
    lbm_gpu_level_view v;
    if (int rc = view_on_aa(level, on, &v, who)) return rc;
    return stage_on_view(level, v, stage, params, who);
}
