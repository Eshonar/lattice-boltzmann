// GPU entry points of the compressible model (lbm_comp.h): the buffers of one level on a
// device (two F buffers or one in the AA pattern), blocking transfers, the three passes as
// kernels, buffer swap or parity flip, the wall mask, synchronisation and timing. One block of
// 64 threads per patch, one thread per cell. The numerical code is the shared headers
// lbm/comp.h and lbm/step_comp.h, as on the CPU.
#include <cuda_runtime.h>
#include <cmath>
#include <new>
#include <type_traits>

#include "cuda_util.h"
#include "lbm/comp_check.h"
#include "lbm/comp_int.h"
#include "lbm/comp_level.h"
#include "lbm/comp_open.h"
#include "lbm/step_comp.h"
#include "lbm_capi.h"
#include "lbm_comp.h"

struct lbm_gpu_comp {
    int device = 0;
    uint64_t n_patches = 0;
    bool aa = false;     // one F buffer in the AA pattern
    int parity = 0;      // AA: parity of the next step
    void* f[2] = {nullptr, nullptr};
    int src = 0; // f[src] is F_src (always 0 in the AA pattern)
    uint64_t* mask = nullptr; // wall mask [P] or null
    double* m = nullptr;
    double* a = nullptr;
    int64_t* e = nullptr;
    int64_t* flux = nullptr;
    lbm::nbr_t* nbr = nullptr;
    uint32_t* range = nullptr; // one word: the range record of the integer path (spec 17.8)
    int32_t* origin = nullptr; // patch origins [P][3] for LBM_FORCE_FIELD, or null (force.md 2.4)
    // the Spalart-Allmaras model (turbulence.md 9.1): allocated by their first upload
    double* nt = nullptr;      // nu~ [P][64]
    float* dist = nullptr;     // wall distance [P][64]
    // the k-omega SST model (turbulence.md 14.8): allocated by the first upload of sst
    double* sst = nullptr;     // omega and S F2 [P][2][64]
    double* mt = nullptr;      // their copies of the step [P][2][64]
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
};

namespace {

constexpr size_t F_BYTES = lbm::F_PER_PATCH * 8;
constexpr size_t M_BYTES = lbm::comp::MC_PER_PATCH * sizeof(double);
constexpr size_t A_BYTES = (size_t)lbm::PATCH_CELLS * sizeof(double);
constexpr size_t E_BYTES = (size_t)lbm::PATCH_CELLS * sizeof(int64_t);
constexpr size_t FLUX_BYTES = 3 * (size_t)lbm::PATCH_CELLS * sizeof(int64_t);
constexpr size_t NBR_BYTES = (size_t)lbm::NBR * sizeof(lbm::nbr_t);
constexpr size_t NT_BYTES = (size_t)lbm::PATCH_CELLS * sizeof(double);
constexpr size_t DIST_BYTES = (size_t)lbm::PATCH_CELLS * sizeof(float);
constexpr size_t SST_BYTES = lbm::comp::MT_PER_PATCH * sizeof(double);

// Patches per launch: the block index stays below the grid limit.
constexpr uint64_t LAUNCH_PATCHES = 1ull << 28;

enum PassKind {
    PASS_MACRO = 0,
    PASS_MACRO_SYNC = 1,
    PASS_COLLIDE = 2,
    PASS_FLUX = 3,
    PASS_ENERGY = 4
};

// The slots of LBM_STORAGE_INT64: the integer path of spec 17 (lbm/comp_int.h).
struct IntPath {};

template <int L, class S, int PASS>
__global__ void comp_kernel(lbm::comp::View v, S st, lbm_comp_params prm, uint64_t begin) {
    const lbm::patch_t p = (lbm::patch_t)(begin + blockIdx.x);
    const uint32_t c = threadIdx.x;
    if (lbm::comp::wall_cell(v, p, c)) return;
    if constexpr (std::is_same_v<S, IntPath>) {
        if constexpr (PASS == PASS_MACRO) {
            lbm::comp::ci::macro_cell<L>(v, prm, p, c, false);
        } else if constexpr (PASS == PASS_MACRO_SYNC) {
            lbm::comp::ci::macro_cell<L>(v, prm, p, c, true);
        } else if constexpr (PASS == PASS_COLLIDE) {
            lbm::comp::ci::collide_cell<L>(v, prm, p, c);
        } else if constexpr (PASS == PASS_FLUX) {
            lbm::comp::ci::flux_cell<L>(v, prm, p, c);
        } else {
            lbm::comp::energy_cell(v, prm, p, c);
        }
    } else if constexpr (PASS == PASS_MACRO) {
        lbm::comp::macro_cell<L>(v, st, prm, p, c, false);
    } else if constexpr (PASS == PASS_MACRO_SYNC) {
        lbm::comp::macro_cell<L>(v, st, prm, p, c, true);
    } else if constexpr (PASS == PASS_COLLIDE) {
        lbm::comp::collide_cell<L>(v, st, prm, p, c);
    } else if constexpr (PASS == PASS_FLUX) {
        lbm::comp::flux_cell<L>(v, st, prm, p, c);
    } else {
        lbm::comp::energy_cell(v, prm, p, c);
    }
}

__global__ void fill_i64(int64_t* dst, uint64_t n, int64_t value) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = value;
}

int use_level(const lbm_gpu_comp* lv, const char* who) {
    if (!lv) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    cudaError_t e = cudaSetDevice(lv->device);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

using lbm::comp::check_params;

lbm::comp::View view_of(const lbm_gpu_comp* lv) {
    void* dst = lv->aa ? lv->f[0] : lv->f[1 - lv->src];
    return lbm::comp::View{lv->f[lv->src], dst,      lv->m,     lv->a,      lv->e,  lv->flux,
                           lv->nbr,        lv->mask, lv->range, lv->origin, lv->nt, lv->dist,
                           lv->sst,        lv->mt};
}

template <int PASS, int L, class S>
void launch_layout(const lbm_gpu_comp* lv, const S& st, const lbm_comp_params& prm) {
    const lbm::comp::View v = view_of(lv);
    for (uint64_t done = 0; done < lv->n_patches; done += LAUNCH_PATCHES) {
        const uint64_t left = lv->n_patches - done;
        const uint32_t n = (uint32_t)(left < LAUNCH_PATCHES ? left : LAUNCH_PATCHES);
        comp_kernel<L, S, PASS><<<n, lbm::PATCH_CELLS, 0, lv->stream>>>(v, st, prm, done);
    }
}

template <int PASS, class S>
void launch_with(const lbm_gpu_comp* lv, const S& st, const lbm_comp_params& prm) {
    if (!lv->aa) {
        launch_layout<PASS, lbm::comp::LAYOUT_TWO>(lv, st, prm);
    } else if (lv->parity == 0) {
        launch_layout<PASS, lbm::comp::LAYOUT_AA_EVEN>(lv, st, prm);
    } else {
        launch_layout<PASS, lbm::comp::LAYOUT_AA_ODD>(lv, st, prm);
    }
}

template <int PASS>
int launch(lbm_gpu_comp* lv, const lbm_comp_params* prm, const char* who) {
    if (int rc = use_level(lv, who)) return rc;
    if (int rc = check_params(prm, who)) return rc;
    if ((prm->force.kind & LBM_FORCE_FIELD) != 0 && lv->origin == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the body force reads the cell position (LBM_FORCE_FIELD) but "
                              "the level has no patch origins",
                              who);
    }
    if (prm->sa != LBM_COMP_SA_OFF && (lv->nt == nullptr || lv->dist == nullptr)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: a turbulence model needs nt and dist of the level "
                              "(upload LBM_COMP_BUF_NT and LBM_COMP_BUF_DIST first)",
                              who);
    }
    if (lbm::comp::sst_model(prm->sa) && (lv->sst == nullptr || lv->mt == nullptr)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the k-omega SST model needs sst of the level (upload "
                              "LBM_COMP_BUF_SST first)",
                              who);
    }
    if ((PASS == PASS_FLUX || PASS == PASS_ENERGY) && !lbm::comp::dual(*prm)) return LBM_OK;
    if (prm->storage == LBM_STORAGE_FP64) {
        launch_with<PASS>(lv, lbm::StorageFp64{}, *prm);
    } else if (prm->storage == LBM_STORAGE_INT64) {
        launch_with<PASS>(lv, IntPath{}, *prm);
    } else {
        launch_with<PASS>(lv, lbm::StorageFx64(prm->frac), *prm);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

cudaError_t release(lbm_gpu_comp* lv) {
    cudaError_t first = cudaSuccess;
    auto keep = [&](cudaError_t e) {
        if (first == cudaSuccess) first = e;
    };
    if (lv->stream) keep(cudaStreamSynchronize(lv->stream));
    if (lv->f[0]) keep(cudaFree(lv->f[0]));
    if (lv->f[1]) keep(cudaFree(lv->f[1]));
    if (lv->mask) keep(cudaFree(lv->mask));
    if (lv->m) keep(cudaFree(lv->m));
    if (lv->a) keep(cudaFree(lv->a));
    if (lv->e) keep(cudaFree(lv->e));
    if (lv->flux) keep(cudaFree(lv->flux));
    if (lv->nbr) keep(cudaFree(lv->nbr));
    if (lv->range) keep(cudaFree(lv->range));
    if (lv->origin) keep(cudaFree(lv->origin));
    if (lv->nt) keep(cudaFree(lv->nt));
    if (lv->dist) keep(cudaFree(lv->dist));
    if (lv->sst) keep(cudaFree(lv->sst));
    if (lv->mt) keep(cudaFree(lv->mt));
    if (lv->ev_start) keep(cudaEventDestroy(lv->ev_start));
    if (lv->ev_stop) keep(cudaEventDestroy(lv->ev_stop));
    if (lv->stream) keep(cudaStreamDestroy(lv->stream));
    delete lv;
    return first;
}

// Device pointer and bytes per patch of a buffer.
bool buffer_of(lbm_gpu_comp* lv, int32_t buffer, char*& base, size_t& per_patch) {
    switch (buffer) {
    case LBM_COMP_BUF_F:
        base = static_cast<char*>(lv->f[lv->src]);
        per_patch = F_BYTES;
        return true;
    case LBM_COMP_BUF_M:
        base = reinterpret_cast<char*>(lv->m);
        per_patch = M_BYTES;
        return true;
    case LBM_COMP_BUF_A:
        base = reinterpret_cast<char*>(lv->a);
        per_patch = A_BYTES;
        return true;
    case LBM_COMP_BUF_E:
        base = reinterpret_cast<char*>(lv->e);
        per_patch = E_BYTES;
        return true;
    case LBM_COMP_BUF_NBR:
        base = reinterpret_cast<char*>(lv->nbr);
        per_patch = NBR_BYTES;
        return true;
    case LBM_COMP_BUF_FLUX:
        base = reinterpret_cast<char*>(lv->flux);
        per_patch = FLUX_BYTES;
        return true;
    case LBM_COMP_BUF_NT:
        base = reinterpret_cast<char*>(lv->nt);
        per_patch = NT_BYTES;
        return true;
    case LBM_COMP_BUF_DIST:
        base = reinterpret_cast<char*>(lv->dist);
        per_patch = DIST_BYTES;
        return true;
    case LBM_COMP_BUF_SST:
        base = reinterpret_cast<char*>(lv->sst);
        per_patch = SST_BYTES;
        return true;
    case LBM_COMP_BUF_MT:
        base = reinterpret_cast<char*>(lv->mt);
        per_patch = SST_BYTES;
        return true;
    default:
        return false;
    }
}

// The buffers of the turbulence models exist from their first upload on (zero elsewhere); the
// copies of the k-omega SST model, which the device alone writes, from that of its state.
int ensure_sa_buffer(lbm_gpu_comp* lv, int32_t buffer, bool upload, const char* who) {
    void** p = nullptr;
    size_t per_patch = 0;
    switch (buffer) {
    case LBM_COMP_BUF_NT:
        p = reinterpret_cast<void**>(&lv->nt);
        per_patch = NT_BYTES;
        break;
    case LBM_COMP_BUF_DIST:
        p = reinterpret_cast<void**>(&lv->dist);
        per_patch = DIST_BYTES;
        break;
    case LBM_COMP_BUF_SST:
        p = reinterpret_cast<void**>(&lv->sst);
        per_patch = SST_BYTES;
        break;
    case LBM_COMP_BUF_MT:
        p = reinterpret_cast<void**>(&lv->mt);
        per_patch = SST_BYTES;
        break;
    default:
        return LBM_OK;
    }
    const size_t bytes = (size_t)lv->n_patches * per_patch;
    if (*p == nullptr) {
        if (!upload) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: buffer %d was never uploaded", who,
                                  buffer);
        }
        LBM_CUDA_CHECK(cudaMalloc(p, bytes));
        LBM_CUDA_CHECK(cudaMemsetAsync(*p, 0, bytes, lv->stream));
    }
    if (buffer == LBM_COMP_BUF_SST && lv->mt == nullptr) {
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&lv->mt), bytes));
        LBM_CUDA_CHECK(cudaMemsetAsync(lv->mt, 0, bytes, lv->stream));
    }
    return LBM_OK;
}

int transfer(lbm_gpu_comp* lv, int32_t buffer, uint64_t first, uint64_t count, void* host,
             bool upload, const char* who) {
    if (int rc = use_level(lv, who)) return rc;
    if (!host && count > 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: host is null", who);
    if (int rc = ensure_sa_buffer(lv, buffer, upload, who)) return rc;
    char* base = nullptr;
    size_t per_patch = 0;
    if (!buffer_of(lv, buffer, base, per_patch)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown buffer %d", who, buffer);
    }
    if (first > lv->n_patches || count > lv->n_patches - first) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: patches [%llu, +%llu) outside 0..%llu",
                              who, (unsigned long long)first, (unsigned long long)count,
                              (unsigned long long)lv->n_patches);
    }
    if (upload && buffer == LBM_COMP_BUF_NBR) {
        const lbm_nbr_t* t = static_cast<const lbm_nbr_t*>(host);
        for (uint64_t i = 0; i < count; ++i) {
            for (int s = 0; s < lbm::NBR; ++s) {
                const lbm_nbr_t n = t[i * lbm::NBR + s];
                // -1: a missing neighbour, allowed for a patch whose cells are all masked
                // (spec 16.2; lbm_cpu_comp_check checks that with the mask)
                if (n == -1 && s != lbm::NBR_SELF) continue;
                if (n < 0 || (uint64_t)n >= lv->n_patches ||
                    (s == lbm::NBR_SELF && (uint64_t)n != first + i)) {
                    return lbm::set_error(LBM_ERR_INVALID_ARG,
                                          "%s: neighbour %d of patch %llu is %lld", who, s,
                                          (unsigned long long)(first + i), (long long)n);
                }
            }
        }
    }
    char* dev = base + first * per_patch;
    const size_t bytes = count * per_patch;
    if (upload) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, lv->stream));
    } else {
        LBM_CUDA_CHECK(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, lv->stream));
    }
    LBM_CUDA_CHECK(cudaStreamSynchronize(lv->stream));
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_gpu_comp_create(int32_t device, uint64_t n_patches, int32_t aa,
                                       lbm_gpu_comp** out_level) {
    const char* who = "lbm_gpu_comp_create";
    if (!out_level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out_level is null", who);
    *out_level = nullptr;
    if (n_patches == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_patches is 0", who);
    int count = 0;
    LBM_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        return lbm::set_error(LBM_ERR_NO_DEVICE, "%s: device %d not found (%d available)", who,
                              device, count);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    lbm_gpu_comp* lv = new (std::nothrow) lbm_gpu_comp();
    if (!lv) return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: host allocation failed", who);
    lv->device = device;
    lv->n_patches = n_patches;
    lv->aa = aa != 0;
    const size_t P = (size_t)n_patches;
    const uint64_t cells = (uint64_t)n_patches * lbm::PATCH_CELLS;
    cudaError_t e = cudaStreamCreate(&lv->stream);
    if (e == cudaSuccess) e = cudaEventCreate(&lv->ev_start);
    if (e == cudaSuccess) e = cudaEventCreate(&lv->ev_stop);
    if (e == cudaSuccess) e = cudaMalloc(&lv->f[0], P * F_BYTES);
    if (e == cudaSuccess && !lv->aa) e = cudaMalloc(&lv->f[1], P * F_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->m), P * M_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->a), P * A_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->e), P * E_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->flux), P * FLUX_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->nbr), P * NBR_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->range), sizeof(uint32_t));
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->range, 0, sizeof(uint32_t), lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->f[0], 0, P * F_BYTES, lv->stream);
    if (e == cudaSuccess && !lv->aa) e = cudaMemsetAsync(lv->f[1], 0, P * F_BYTES, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->m, 0, P * M_BYTES, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->a, 0, P * A_BYTES, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->flux, 0, P * FLUX_BYTES, lv->stream);
    // 0xFF bytes make every neighbour entry -1 until the table is uploaded
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->nbr, 0xFF, P * NBR_BYTES, lv->stream);
    if (e == cudaSuccess) {
        const uint64_t blocks = (cells + 255) / 256;
        fill_i64<<<(unsigned)blocks, 256, 0, lv->stream>>>(lv->e, cells, lbm::comp::ENERGY_NONE);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(lv->stream);
    if (e != cudaSuccess) {
        const int rc = lbm::cuda_fail(e, who);
        release(lv);
        return rc;
    }
    *out_level = lv;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_destroy(lbm_gpu_comp* level) {
    if (!level) return LBM_OK;
    cudaError_t e = cudaSetDevice(level->device);
    const cudaError_t r = release(level);
    if (e == cudaSuccess) e = r;
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_gpu_comp_destroy");
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_bytes(const lbm_gpu_comp* level, uint64_t* out_bytes) {
    if (!level || !out_bytes) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_comp_bytes: null argument");
    }
    const uint64_t f_buffers = level->aa ? 1 : 2;
    *out_bytes = level->n_patches * (f_buffers * F_BYTES + M_BYTES + A_BYTES + E_BYTES +
                                     FLUX_BYTES + NBR_BYTES +
                                     (level->mask ? sizeof(uint64_t) : 0) +
                                     (level->nt ? NT_BYTES : 0) + (level->dist ? DIST_BYTES : 0) +
                                     (level->sst ? SST_BYTES : 0) + (level->mt ? SST_BYTES : 0));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_upload(lbm_gpu_comp* level, int32_t buffer, uint64_t first,
                                       uint64_t count, const void* host) {
    return transfer(level, buffer, first, count, const_cast<void*>(host), true,
                    "lbm_gpu_comp_upload");
}

extern "C" int32_t lbm_gpu_comp_download(lbm_gpu_comp* level, int32_t buffer, uint64_t first,
                                         uint64_t count, void* host) {
    return transfer(level, buffer, first, count, host, false, "lbm_gpu_comp_download");
}

extern "C" int32_t lbm_gpu_comp_macro(lbm_gpu_comp* level, const lbm_comp_params* params,
                                      int32_t sync) {
    return sync ? launch<PASS_MACRO_SYNC>(level, params, "lbm_gpu_comp_macro")
                : launch<PASS_MACRO>(level, params, "lbm_gpu_comp_macro");
}

extern "C" int32_t lbm_gpu_comp_collide(lbm_gpu_comp* level, const lbm_comp_params* params) {
    return launch<PASS_COLLIDE>(level, params, "lbm_gpu_comp_collide");
}

extern "C" int32_t lbm_gpu_comp_flux(lbm_gpu_comp* level, const lbm_comp_params* params) {
    return launch<PASS_FLUX>(level, params, "lbm_gpu_comp_flux");
}

extern "C" int32_t lbm_gpu_comp_energy(lbm_gpu_comp* level, const lbm_comp_params* params) {
    return launch<PASS_ENERGY>(level, params, "lbm_gpu_comp_energy");
}

extern "C" int32_t lbm_gpu_comp_swap(lbm_gpu_comp* level) {
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_comp_swap: level is null");
    if (level->aa) {
        level->parity = 1 - level->parity;
    } else {
        level->src = 1 - level->src;
    }
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_parity(const lbm_gpu_comp* level, int32_t* out_parity) {
    if (!level || !out_parity) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_comp_parity: null argument");
    }
    *out_parity = level->parity;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_set_parity(lbm_gpu_comp* level, int32_t parity) {
    const char* who = "lbm_gpu_comp_set_parity";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    if (parity != 0 && (parity != 1 || !level->aa)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: parity %d (0 or 1 in the AA pattern, 0 with two buffers)", who,
                              parity);
    }
    level->parity = parity;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_set_wall_mask(lbm_gpu_comp* level, const uint64_t* host_mask) {
    const char* who = "lbm_gpu_comp_set_wall_mask";
    if (int rc = use_level(level, who)) return rc;
    const size_t bytes = (size_t)level->n_patches * sizeof(uint64_t);
    if (!host_mask) {
        if (level->mask) {
            LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
            LBM_CUDA_CHECK(cudaFree(level->mask));
            level->mask = nullptr;
        }
        return LBM_OK;
    }
    if (!level->mask) {
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&level->mask), bytes));
    }
    LBM_CUDA_CHECK(
        cudaMemcpyAsync(level->mask, host_mask, bytes, cudaMemcpyHostToDevice, level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_set_origin(lbm_gpu_comp* level, const int32_t* host_origin) {
    const char* who = "lbm_gpu_comp_set_origin";
    if (int rc = use_level(level, who)) return rc;
    const size_t bytes = (size_t)level->n_patches * 3 * sizeof(int32_t);
    if (!host_origin) {
        if (level->origin) {
            LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
            LBM_CUDA_CHECK(cudaFree(level->origin));
            level->origin = nullptr;
        }
        return LBM_OK;
    }
    if (!level->origin) {
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&level->origin), bytes));
    }
    LBM_CUDA_CHECK(cudaMemcpyAsync(level->origin, host_origin, bytes, cudaMemcpyHostToDevice,
                                   level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_step(lbm_gpu_comp* level, const lbm_comp_params* params,
                                     uint64_t steps) {
    for (uint64_t s = 0; s < steps; ++s) {
        if (int rc = launch<PASS_MACRO_SYNC>(level, params, "lbm_gpu_comp_step")) return rc;
        if (int rc = launch<PASS_COLLIDE>(level, params, "lbm_gpu_comp_step")) return rc;
        if (int rc = launch<PASS_FLUX>(level, params, "lbm_gpu_comp_step")) return rc;
        if (int rc = launch<PASS_ENERGY>(level, params, "lbm_gpu_comp_step")) return rc;
        if (level->aa) {
            level->parity = 1 - level->parity;
        } else {
            level->src = 1 - level->src;
        }
    }
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_sync(lbm_gpu_comp* level) {
    const char* who = "lbm_gpu_comp_sync";
    if (int rc = use_level(level, who)) return rc;
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    LBM_CUDA_CHECK(cudaGetLastError());
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_timer_start(lbm_gpu_comp* level) {
    const char* who = "lbm_gpu_comp_timer_start";
    if (int rc = use_level(level, who)) return rc;
    LBM_CUDA_CHECK(cudaEventRecord(level->ev_start, level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_timer_stop(lbm_gpu_comp* level, double* out_seconds) {
    const char* who = "lbm_gpu_comp_timer_stop";
    if (int rc = use_level(level, who)) return rc;
    if (!out_seconds) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out_seconds is null", who);
    LBM_CUDA_CHECK(cudaEventRecord(level->ev_stop, level->stream));
    LBM_CUDA_CHECK(cudaEventSynchronize(level->ev_stop));
    float ms = 0.0f;
    LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, level->ev_start, level->ev_stop));
    *out_seconds = (double)ms * 1e-3;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_range(lbm_gpu_comp* level, uint32_t* out_range) {
    const char* who = "lbm_gpu_comp_range";
    if (int rc = use_level(level, who)) return rc;
    if (!out_range) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out_range is null", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(out_range, level->range, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_range_clear(lbm_gpu_comp* level) {
    const char* who = "lbm_gpu_comp_range_clear";
    if (int rc = use_level(level, who)) return rc;
    LBM_CUDA_CHECK(cudaMemsetAsync(level->range, 0, sizeof(uint32_t), level->stream));
    return LBM_OK;
}

// ------------------------------------------- level coupling, one cell (spec 15)

namespace {

constexpr int LEVEL_THREADS = 64;

__global__ void level_rebuild_kernel(lbm_comp_params prm, const lbm_comp_cell_state* in,
                                     double* out, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * LEVEL_THREADS + threadIdx.x;
    if (i >= n) return;
    const lbm_comp_cell_state s = in[i];
    double src[3], f[lbm::Q];
    lbm::comp::comp_defect_source(prm, s, src);
    lbm::comp::comp_rebuild_cell(prm, s, src, f);
    double* o = out + i * 30u;
    for (int q = 0; q < lbm::Q; ++q) o[q] = f[q];
    o[27] = src[0];
    o[28] = src[1];
    o[29] = src[2];
}

__global__ void level_prolong_kernel(lbm_comp_params fine, lbm_comp_params coarse,
                                     const lbm_comp_prolong_in* in, lbm_comp_prolong_out* out,
                                     uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * LEVEL_THREADS + threadIdx.x;
    if (i >= n) return;
    lbm::comp::comp_prolong_cell(fine, coarse, in[i], out[i]);
}

__global__ void level_restrict_kernel(lbm_comp_params fine, lbm_comp_params coarse,
                                      const lbm_comp_restrict_in* in, lbm_comp_restrict_out* out,
                                      uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * LEVEL_THREADS + threadIdx.x;
    if (i >= n) return;
    out[i].ok = 0;
    lbm::comp::comp_restrict_cell(fine, coarse, in[i], out[i]);
}

__global__ void level_reflux_kernel(const lbm_comp_reflux_in* in, double* out, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * LEVEL_THREADS + threadIdx.x;
    if (i >= n) return;
    double f[lbm::Q];
    for (int q = 0; q < lbm::Q; ++q) f[q] = in[i].f[q];
    lbm::comp::comp_reflux_cell(in[i].theta, in[i].dm, in[i].dj, f);
    for (int q = 0; q < lbm::Q; ++q) out[i * lbm::Q + q] = f[q];
}

// Device memory freed on every return path.
struct DeviceBuffer {
    void* p = nullptr;
    ~DeviceBuffer() {
        if (p) cudaFree(p);
    }
};

} // namespace

extern "C" int32_t lbm_gpu_comp_level_cells(int32_t device, int32_t op,
                                            const lbm_comp_params* params0,
                                            const lbm_comp_params* params1, uint64_t n,
                                            const void* in, void* out) {
    const char* who = "lbm_gpu_comp_level_cells";
    size_t in_bytes = 0, out_bytes = 0;
    switch (op) {
    case LBM_COMP_OP_REBUILD:
        in_bytes = sizeof(lbm_comp_cell_state);
        out_bytes = 30 * sizeof(double);
        break;
    case LBM_COMP_OP_PROLONG:
        in_bytes = sizeof(lbm_comp_prolong_in);
        out_bytes = sizeof(lbm_comp_prolong_out);
        break;
    case LBM_COMP_OP_RESTRICT:
        in_bytes = sizeof(lbm_comp_restrict_in);
        out_bytes = sizeof(lbm_comp_restrict_out);
        break;
    case LBM_COMP_OP_REFLUX:
        in_bytes = sizeof(lbm_comp_reflux_in);
        out_bytes = lbm::Q * sizeof(double);
        break;
    default:
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown op %d", who, op);
    }
    if (op != LBM_COMP_OP_REFLUX) {
        if (int rc = lbm::comp::check_params(params0, who)) return rc;
    }
    if (op == LBM_COMP_OP_RESTRICT || op == LBM_COMP_OP_PROLONG) {
        if (int rc = lbm::comp::check_params(params1, who)) return rc;
    }
    if (n == 0) return LBM_OK;
    if (!in || !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: in or out is null", who);
    if (n > (1ull << 31)) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n = %llu too large", who, (unsigned long long)n);
    if (op == LBM_COMP_OP_RESTRICT) {
        const lbm_comp_restrict_in* rec = static_cast<const lbm_comp_restrict_in*>(in);
        for (uint64_t i = 0; i < n; ++i) {
            bool power = false;
            for (uint32_t m = 1u; m <= (1u << 27); m *= 8u) power = power || m == rec[i].n_child;
            if (!power) {
                return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: record %llu: n_child = %u", who,
                                      (unsigned long long)i, rec[i].n_child);
            }
            for (int k = 0; k < lbm::comp::OCTANTS; ++k) {
                if (rec[i].r[k] >= rec[i].n_child) {
                    return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: record %llu: r[%d] too large",
                                          who, (unsigned long long)i, k);
                }
            }
        }
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    DeviceBuffer d_in, d_out;
    LBM_CUDA_CHECK(cudaMalloc(&d_in.p, in_bytes * n));
    LBM_CUDA_CHECK(cudaMalloc(&d_out.p, out_bytes * n));
    LBM_CUDA_CHECK(cudaMemcpy(d_in.p, in, in_bytes * n, cudaMemcpyHostToDevice));
    LBM_CUDA_CHECK(cudaMemset(d_out.p, 0, out_bytes * n));
    const unsigned blocks = (unsigned)((n + LEVEL_THREADS - 1) / LEVEL_THREADS);
    switch (op) {
    case LBM_COMP_OP_REBUILD:
        level_rebuild_kernel<<<blocks, LEVEL_THREADS>>>(
            *params0, static_cast<const lbm_comp_cell_state*>(d_in.p),
            static_cast<double*>(d_out.p), n);
        break;
    case LBM_COMP_OP_PROLONG:
        level_prolong_kernel<<<blocks, LEVEL_THREADS>>>(
            *params0, *params1, static_cast<const lbm_comp_prolong_in*>(d_in.p),
            static_cast<lbm_comp_prolong_out*>(d_out.p), n);
        break;
    case LBM_COMP_OP_RESTRICT:
        level_restrict_kernel<<<blocks, LEVEL_THREADS>>>(
            *params0, *params1, static_cast<const lbm_comp_restrict_in*>(d_in.p),
            static_cast<lbm_comp_restrict_out*>(d_out.p), n);
        break;
    default:
        level_reflux_kernel<<<blocks, LEVEL_THREADS>>>(
            static_cast<const lbm_comp_reflux_in*>(d_in.p), static_cast<double*>(d_out.p), n);
        break;
    }
    LBM_CUDA_CHECK(cudaGetLastError());
    LBM_CUDA_CHECK(cudaDeviceSynchronize());
    LBM_CUDA_CHECK(cudaMemcpy(out, d_out.p, out_bytes * n, cudaMemcpyDeviceToHost));
    return LBM_OK;
}

// ------------------------------------------- open boundaries and layers (spec 16.2)

struct lbm_gpu_comp_open {
    int device = 0;
    uint64_t n_patches = 0; // of the level it was made for
    lbm_comp_open_view v{};  // device pointers
};

namespace {

constexpr unsigned OPEN_THREADS = 128;

// One unit of a stage per thread: boundary cells, boundary faces, band patches, edge patches.
template <int L, class S>
__global__ void open_unit_kernel(lbm::comp::View v, S st, lbm_comp_params prm,
                                 lbm_comp_open_params op, lbm_comp_open_view o, int32_t stage,
                                 uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * OPEN_THREADS + threadIdx.x;
    if (i >= n) return;
    using namespace lbm::comp;
    switch (stage) {
    case LBM_COMP_OPEN_MACRO:
        ghost_macro(v, prm, op, o.ghosts[i]);
        break;
    case LBM_COMP_OPEN_SEND_OPEN:
    case LBM_COMP_OPEN_SEND_SYMMETRY: {
        const lbm_comp_ghost g = o.ghosts[i];
        const bool open = op.face[g.owner].kind >= LBM_COMP_FACE_VELOCITY;
        if (g.first && open == (stage == LBM_COMP_OPEN_SEND_OPEN)) ghost_send<L>(v, st, prm, g);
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
    default: // LBM_COMP_OPEN_TALLY
        face_tally<L>(v, st, prm, op, o.edge[i], o.edge_touch[i],
                      o.edge_tally + i * LBM_COMP_EDGE_TALLY, o.edge_energy + i * 12);
        break;
    }
}

// The matched layer's integrals: one block per band patch, one thread per cell.
__global__ void open_cell_kernel(lbm::comp::View v, lbm_comp_open_params op,
                                 lbm_comp_open_view o, int32_t stage, int32_t arg,
                                 uint64_t begin) {
    const uint64_t slot = begin + blockIdx.x;
    const uint32_t c = threadIdx.x;
    using namespace lbm::comp;
    switch (stage) {
    case LBM_COMP_OPEN_PML_COPY:
        pml_copy(o, slot, c);
        break;
    case LBM_COMP_OPEN_PML_ADVECT:
        pml_advect(v, op, o, slot, c, arg / 3, arg % 3);
        break;
    case LBM_COMP_OPEN_PML_SMOOTH:
        pml_smooth(v, op, o, slot, c);
        break;
    case LBM_COMP_OPEN_PML_D2:
        pml_d2(v, op, o, slot, c, arg);
        break;
    case LBM_COMP_OPEN_PML_FILTER:
        pml_filter(v, op, o, slot, c, arg);
        break;
    default:
        pml_leak(v, op, o, slot, c);
        break;
    }
}

// T comes from dst alone (src is a non-deduced context), so a const table and a mutable
// state buffer take the same template.
template <class T>
cudaError_t copy_table(T*& dst, const std::remove_const_t<T>* src, uint64_t n, cudaStream_t s) {
    dst = nullptr;
    if (n == 0 || src == nullptr) return cudaSuccess;
    void* raw = nullptr;
    cudaError_t e = cudaMalloc(&raw, (size_t)n * sizeof(T));
    if (e == cudaSuccess) {
        dst = static_cast<T*>(raw);
        e = cudaMemcpyAsync(raw, src, (size_t)n * sizeof(T), cudaMemcpyHostToDevice, s);
    }
    return e;
}

template <class T>
cudaError_t zero_table(T*& dst, uint64_t n, cudaStream_t s) {
    dst = nullptr;
    if (n == 0) return cudaSuccess;
    void* raw = nullptr;
    cudaError_t e = cudaMalloc(&raw, (size_t)n * sizeof(T));
    if (e == cudaSuccess) {
        dst = static_cast<T*>(raw);
        e = cudaMemsetAsync(raw, 0, (size_t)n * sizeof(T), s);
    }
    return e;
}

// A state buffer of n elements: a copy of src, or zeros when src is null.
template <class T>
cudaError_t state_table(T*& dst, const T* src, uint64_t n, cudaStream_t s) {
    if (src == nullptr) return zero_table(dst, n, s);
    return copy_table(dst, src, n, s);
}

void free_open(lbm_gpu_comp_open* o) {
    lbm_comp_open_view& v = o->v;
    const void* p[] = {v.ghosts, v.gfaces, v.edge, v.edge_touch, v.edge_tally, v.edge_energy,
                       v.band, v.band_touch, v.band_slot, v.absorb, v.match, v.integral,
                       v.scratch, v.aux, v.change, v.absorb_e, v.status, v.band_tally,
                       v.band_energy};
    for (const void* q : p) {
        if (q) cudaFree(const_cast<void*>(q));
    }
    delete o;
}

int check_open_tables(const lbm_comp_open_view* h, uint64_t n_patches, const char* who) {
    for (uint64_t i = 0; i < h->n_ghosts; ++i) {
        const lbm_comp_ghost& g = h->ghosts[i];
        if (g.patch < 0 || (uint64_t)g.patch >= n_patches || g.image_patch < 0 ||
            (uint64_t)g.image_patch >= n_patches || g.cell >= 64 || g.image_cell >= 64 ||
            g.owner > 5 || g.layer < 1 || g.layer > 2 || g.flip > 7) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: boundary cell %llu out of range", who,
                                  (unsigned long long)i);
        }
    }
    for (uint64_t i = 0; i < h->n_gfaces; ++i) {
        const lbm_comp_ghost_face& f = h->gfaces[i];
        if (f.patch < 0 || (uint64_t)f.patch >= n_patches || f.cell >= 64 || f.axis < 0 ||
            f.axis > 2) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: boundary face %llu out of range", who,
                                  (unsigned long long)i);
        }
    }
    for (uint64_t i = 0; i < h->n_edge; ++i) {
        if (h->edge[i] < 0 || (uint64_t)h->edge[i] >= n_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: edge patch %llu out of range", who,
                                  (unsigned long long)i);
        }
    }
    if (h->n_band > 0) {
        if (!h->band || !h->band_touch || !h->band_slot) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a band table is null", who);
        }
        for (uint64_t i = 0; i < h->n_band; ++i) {
            const int64_t p = h->band[i];
            if (p < 0 || (uint64_t)p >= n_patches || h->band_slot[p] != (int64_t)i) {
                return lbm::set_error(LBM_ERR_INVALID_ARG,
                                      "%s: band patch %llu out of range or not in band_slot",
                                      who, (unsigned long long)i);
            }
        }
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_gpu_comp_open_create(lbm_gpu_comp* level, const lbm_comp_open_view* open,
                                            lbm_gpu_comp_open** out_open) {
    const char* who = "lbm_gpu_comp_open_create";
    if (!out_open) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out_open is null", who);
    *out_open = nullptr;
    if (int rc = use_level(level, who)) return rc;
    if (!open) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: open is null", who);
    if ((open->n_ghosts && !open->ghosts) || (open->n_gfaces && !open->gfaces) ||
        (open->n_edge && (!open->edge || !open->edge_touch))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a table is null", who);
    }
    if (int rc = check_open_tables(open, level->n_patches, who)) return rc;
    lbm_gpu_comp_open* o = new (std::nothrow) lbm_gpu_comp_open();
    if (!o) return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: host allocation failed", who);
    o->device = level->device;
    o->n_patches = level->n_patches;
    lbm_comp_open_view& d = o->v;
    const cudaStream_t s = level->stream;
    const uint64_t nb = open->n_band;
    const uint64_t cells = nb * lbm::PATCH_CELLS;
    const bool band = nb > 0;
    const bool match = band && open->match != nullptr;
    d.n_ghosts = open->n_ghosts;
    d.n_gfaces = open->n_gfaces;
    d.n_edge = open->n_edge;
    d.n_band = nb;
    cudaError_t e = cudaSuccess;
    {
        const lbm_comp_ghost* g = nullptr;
        e = copy_table(g, open->ghosts, open->n_ghosts, s);
        d.ghosts = g;
    }
    if (e == cudaSuccess) {
        const lbm_comp_ghost_face* f = nullptr;
        e = copy_table(f, open->gfaces, open->n_gfaces, s);
        d.gfaces = f;
    }
    if (e == cudaSuccess) {
        const lbm_patch_t* t = nullptr;
        e = copy_table(t, open->edge, open->n_edge, s);
        d.edge = t;
    }
    if (e == cudaSuccess) {
        const uint8_t* t = nullptr;
        e = copy_table(t, open->edge_touch, open->n_edge, s);
        d.edge_touch = t;
    }
    if (e == cudaSuccess) {
        e = state_table(d.edge_tally, open->edge_tally, open->n_edge * LBM_COMP_EDGE_TALLY, s);
    }
    if (e == cudaSuccess) e = state_table(d.edge_energy, open->edge_energy, open->n_edge * 12, s);
    if (band) {
        if (e == cudaSuccess) {
            const lbm_patch_t* t = nullptr;
            e = copy_table(t, open->band, nb, s);
            d.band = t;
        }
        if (e == cudaSuccess) {
            const uint8_t* t = nullptr;
            e = copy_table(t, open->band_touch, nb, s);
            d.band_touch = t;
        }
        if (e == cudaSuccess) {
            const int64_t* t = nullptr;
            e = copy_table(t, open->band_slot, level->n_patches, s);
            d.band_slot = t;
        }
        if (e == cudaSuccess && open->absorb) {
            const double* t = nullptr;
            e = copy_table(t, open->absorb, cells, s);
            d.absorb = t;
        }
        if (e == cudaSuccess && open->absorb) e = zero_table(d.absorb_e, cells, s);
        if (e == cudaSuccess && match) {
            const double* t = nullptr;
            e = copy_table(t, open->match, 3 * cells, s);
            d.match = t;
        }
        if (e == cudaSuccess && match) {
            e = state_table(d.integral, open->integral, cells * LBM_COMP_PML_VALUES, s);
        }
        if (e == cudaSuccess && match) e = zero_table(d.scratch, cells * LBM_COMP_PML_VALUES, s);
        if (e == cudaSuccess && match) e = zero_table(d.aux, cells * LBM_COMP_PML_VALUES, s);
        if (e == cudaSuccess && match) e = zero_table(d.change, 2 * cells, s);
        if (e == cudaSuccess) e = zero_table(d.status, cells, s);
        if (e == cudaSuccess) {
            e = state_table(d.band_tally, open->band_tally, nb * LBM_COMP_BAND_TALLY, s);
        }
        if (e == cudaSuccess) e = state_table(d.band_energy, open->band_energy, nb * 2, s);
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) {
        const int rc = lbm::cuda_fail(e, who);
        free_open(o);
        return rc;
    }
    *out_open = o;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_open_destroy(lbm_gpu_comp_open* open) {
    if (!open) return LBM_OK;
    cudaError_t e = cudaSetDevice(open->device);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    free_open(open);
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_gpu_comp_open_destroy");
    return LBM_OK;
}

namespace {

template <int L, class S>
void open_launch(const lbm_gpu_comp* lv, const lbm_gpu_comp_open* o, const S& st,
                 const lbm_comp_params& prm, const lbm_comp_open_params& op, int32_t stage,
                 int32_t arg) {
    const lbm::comp::View v = view_of(lv);
    const lbm_comp_open_view& d = o->v;
    if (stage >= LBM_COMP_OPEN_PML_COPY && stage <= LBM_COMP_OPEN_PML_LEAK) {
        for (uint64_t done = 0; done < d.n_band; done += LAUNCH_PATCHES) {
            const uint64_t left = d.n_band - done;
            const uint32_t n = (uint32_t)(left < LAUNCH_PATCHES ? left : LAUNCH_PATCHES);
            open_cell_kernel<<<n, lbm::PATCH_CELLS, 0, lv->stream>>>(v, op, d, stage, arg, done);
        }
        return;
    }
    uint64_t n = 0;
    switch (stage) {
    case LBM_COMP_OPEN_MACRO:
    case LBM_COMP_OPEN_SEND_OPEN:
    case LBM_COMP_OPEN_SEND_SYMMETRY:
        n = d.n_ghosts;
        break;
    case LBM_COMP_OPEN_FLUX:
        n = d.n_gfaces;
        break;
    case LBM_COMP_OPEN_TALLY:
        n = d.n_edge;
        break;
    default:
        n = d.n_band;
        break;
    }
    if (n == 0) return;
    const uint64_t blocks = (n + OPEN_THREADS - 1) / OPEN_THREADS;
    open_unit_kernel<L, S><<<(unsigned)blocks, OPEN_THREADS, 0, lv->stream>>>(v, st, prm, op, d,
                                                                              stage, n);
}

template <class S>
void open_with(const lbm_gpu_comp* lv, const lbm_gpu_comp_open* o, const S& st,
               const lbm_comp_params& prm, const lbm_comp_open_params& op, int32_t stage,
               int32_t arg) {
    if (!lv->aa) {
        open_launch<lbm::comp::LAYOUT_TWO>(lv, o, st, prm, op, stage, arg);
    } else if (lv->parity == 0) {
        open_launch<lbm::comp::LAYOUT_AA_EVEN>(lv, o, st, prm, op, stage, arg);
    } else {
        open_launch<lbm::comp::LAYOUT_AA_ODD>(lv, o, st, prm, op, stage, arg);
    }
}

} // namespace

extern "C" int32_t lbm_gpu_comp_open_stage(lbm_gpu_comp* level, lbm_gpu_comp_open* open,
                                           const lbm_comp_params* params,
                                           const lbm_comp_open_params* oparams, int32_t stage,
                                           int32_t arg) {
    const char* who = "lbm_gpu_comp_open_stage";
    if (int rc = use_level(level, who)) return rc;
    if (int rc = check_params(params, who)) return rc;
    if (!open || !oparams) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (open->n_patches != level->n_patches || open->device != level->device) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: open was made for another level", who);
    }
    if (lbm::comp::sst_model(params->sa) && level->mt == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the k-omega SST model and no copies of the step (mt)", who);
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
    const bool pml = stage >= LBM_COMP_OPEN_PML_COPY && stage <= LBM_COMP_OPEN_PML_LEAK;
    if (pml && open->v.n_band > 0 && open->v.match == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no matched layer", who);
    }
    if (stage == LBM_COMP_OPEN_FLUX && !lbm::comp::dual(*params)) return LBM_OK;
    if (params->storage == LBM_STORAGE_FP64) {
        open_with(level, open, lbm::StorageFp64{}, *params, *oparams, stage, arg);
    } else {
        open_with(level, open, lbm::StorageFx64(params->frac), *params, *oparams, stage, arg);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

namespace {

bool open_buffer(lbm_gpu_comp_open* o, int32_t buffer, void*& dev, size_t& bytes) {
    const lbm_comp_open_view& d = o->v;
    const uint64_t cells = d.n_band * lbm::PATCH_CELLS;
    switch (buffer) {
    case LBM_COMP_OPEN_BUF_EDGE_TALLY:
        dev = d.edge_tally;
        bytes = (size_t)d.n_edge * LBM_COMP_EDGE_TALLY * sizeof(double);
        return true;
    case LBM_COMP_OPEN_BUF_EDGE_ENERGY:
        dev = d.edge_energy;
        bytes = (size_t)d.n_edge * 12 * sizeof(int64_t);
        return true;
    case LBM_COMP_OPEN_BUF_BAND_TALLY:
        dev = d.band_tally;
        bytes = (size_t)d.n_band * LBM_COMP_BAND_TALLY * sizeof(double);
        return true;
    case LBM_COMP_OPEN_BUF_BAND_ENERGY:
        dev = d.band_energy;
        bytes = (size_t)d.n_band * 2 * sizeof(int64_t);
        return true;
    case LBM_COMP_OPEN_BUF_INTEGRAL:
        dev = d.integral;
        bytes = d.integral ? (size_t)cells * LBM_COMP_PML_VALUES * sizeof(double) : 0;
        return true;
    default:
        return false;
    }
}

} // namespace

extern "C" int32_t lbm_gpu_comp_open_download(lbm_gpu_comp* level, lbm_gpu_comp_open* open,
                                              int32_t buffer, void* host) {
    const char* who = "lbm_gpu_comp_open_download";
    if (int rc = use_level(level, who)) return rc;
    if (!open) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: open is null", who);
    void* dev = nullptr;
    size_t bytes = 0;
    if (!open_buffer(open, buffer, dev, bytes)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown buffer %d", who, buffer);
    }
    if (bytes == 0) return LBM_OK;
    if (!host) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: host is null", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_comp_open_upload(lbm_gpu_comp* level, lbm_gpu_comp_open* open,
                                            int32_t buffer, const void* host) {
    const char* who = "lbm_gpu_comp_open_upload";
    if (int rc = use_level(level, who)) return rc;
    if (!open) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: open is null", who);
    void* dev = nullptr;
    size_t bytes = 0;
    if (!open_buffer(open, buffer, dev, bytes)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown buffer %d", who, buffer);
    }
    if (bytes == 0) return LBM_OK;
    if (!host) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: host is null", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

// ==================== wall nodes: begin (wall_kernel.md W4b)
// The view of the level for the wall stages of the compressible kernels (lbm_wall.h, which
// declares it): device pointers, the layout of the next step and the range word, the device
// and the stream.
extern "C" int32_t lbm_gpu_comp_view(lbm_gpu_comp* level, lbm_comp_view* out, int32_t* out_device,
                                     void** out_stream) {
    if (!level || !out || !out_device || !out_stream) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_comp_view: null argument");
    }
    out->f_src = level->f[level->src];
    out->f_dst = level->aa ? level->f[0] : level->f[1 - level->src];
    out->m = level->m;
    out->a = level->a;
    out->e = level->e;
    out->flux = level->flux;
    out->nbr = (const lbm_nbr_t*)level->nbr;
    out->wall_mask = level->mask;
    out->n_patches = level->n_patches;
    out->layout = !level->aa            ? LBM_COMP_LAYOUT_TWO
                  : level->parity == 0 ? LBM_COMP_LAYOUT_AA_EVEN
                                       : LBM_COMP_LAYOUT_AA_ODD;
    out->reserved = 0;
    out->range = level->range;
    out->origin = level->origin; // force.md 2.4: the struct carries the patch origins
    out->nt = level->nt;         // turbulence.md 9.1: null until uploaded
    out->dist = level->dist;
    out->sst = level->sst;       // turbulence.md 14.8: as nt
    out->mt = level->mt;
    *out_device = level->device;
    *out_stream = (void*)level->stream;
    return LBM_OK;
}
// ==================== wall nodes: end

// ==================== AMR pool block: begin (docs/spec/amr_pool.md 14.23, C-D31; coordinator approved 2026-12-08)
// The open-boundary entry points above for a level given by its device view, device and stream
// instead of a GPU compressible level: the patch pool keeps its own slot buffers. Each builds
// the level the entry point reads (device, patches, layout and parity, buffers, range word,
// stream) as a temporary that owns nothing, and calls it.

namespace {

lbm_gpu_comp shell_of(const lbm_comp_view* on, int32_t device, void* stream) {
    lbm_gpu_comp s;
    s.device = device;
    s.stream = (cudaStream_t)stream;
    if (!on) return s;
    s.n_patches = on->n_patches;
    s.aa = on->layout != LBM_COMP_LAYOUT_TWO;
    s.parity = on->layout == LBM_COMP_LAYOUT_AA_ODD ? 1 : 0;
    s.f[0] = const_cast<void*>(on->f_src);
    s.f[1] = s.aa ? nullptr : on->f_dst;
    s.src = 0;
    s.mask = const_cast<uint64_t*>(on->wall_mask);
    s.m = on->m;
    s.a = on->a;
    s.e = on->e;
    s.flux = on->flux;
    s.nbr = const_cast<lbm::nbr_t*>(on->nbr);
    s.range = on->range;
    // the k-omega SST model: the boundary cells take the copies of the step (turbulence.md 14.6)
    s.sst = on->sst;
    s.mt = on->mt;
    return s;
}

int view_known(const lbm_comp_view* on, const char* who) {
    if (!on) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: on is null", who);
    if (!lbm::comp::layout_known(on->layout)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: layout %d", who, on->layout);
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_gpu_comp_open_create_view(const lbm_comp_view* on, int32_t device,
                                                 void* stream, const lbm_comp_open_view* open,
                                                 lbm_gpu_comp_open** out_open) {
    if (int rc = view_known(on, "lbm_gpu_comp_open_create_view")) return rc;
    lbm_gpu_comp level = shell_of(on, device, stream);
    return lbm_gpu_comp_open_create(&level, open, out_open);
}

extern "C" int32_t lbm_gpu_comp_open_stage_view(const lbm_comp_view* on, int32_t device,
                                                void* stream, lbm_gpu_comp_open* open,
                                                const lbm_comp_params* params,
                                                const lbm_comp_open_params* oparams,
                                                int32_t stage, int32_t arg) {
    if (int rc = view_known(on, "lbm_gpu_comp_open_stage_view")) return rc;
    lbm_gpu_comp level = shell_of(on, device, stream);
    return lbm_gpu_comp_open_stage(&level, open, params, oparams, stage, arg);
}

extern "C" int32_t lbm_gpu_comp_open_download_view(lbm_gpu_comp_open* open, int32_t device,
                                                   void* stream, int32_t buffer, void* host) {
    lbm_gpu_comp level = shell_of(nullptr, device, stream);
    return lbm_gpu_comp_open_download(&level, open, buffer, host);
}

extern "C" int32_t lbm_gpu_comp_open_upload_view(lbm_gpu_comp_open* open, int32_t device,
                                                 void* stream, int32_t buffer, const void* host) {
    lbm_gpu_comp level = shell_of(nullptr, device, stream);
    return lbm_gpu_comp_open_upload(&level, open, buffer, host);
}
// ==================== AMR pool block: end
