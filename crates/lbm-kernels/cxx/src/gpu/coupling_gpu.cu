// GPU entry points of the coupling of refinement levels (docs/spec/coupling.md): the tables
// of a level pair on the device, and the coarse-to-fine, fine-to-coarse and reflux operators
// as kernels on the buffers of two GPU levels (lbm_gpu_level_get_view). The numerics are the
// headers lbm/coupling.h and lbm/reflux.h that the CPU entry points run: one thread per cell
// in the same order, no atomics on values, so the results are the CPU's bit for bit.
#include <cuda_runtime.h>
#include <new>

#include "cuda_util.h"
#include "lbm/coupling.h"
#include "lbm/params.h"
#include "lbm/reflux.h"
#include "lbm_capi.h"
#include "lbm_coupling.h"

static_assert(LBM_REFLUX_K == lbm::REFLUX_K, "reflux accumulator count");

struct lbm_gpu_coupling {
    int device = 0;
    uint64_t coarse_patches = 0;
    uint64_t fine_patches = 0;
    uint64_t n_ghost = 0;
    uint64_t ghost_first = 0;
    lbm::nbr_t* ghost_src = nullptr;    // device [n_ghost]
    uint8_t* ghost_octant = nullptr;    // device [n_ghost]
    uint64_t n_covered = 0;
    uint64_t covered_first = 0;
    lbm::nbr_t* children = nullptr;     // device [n_covered][8]
    uint64_t n_reflux = 0;
    uint64_t real_begin = 0;
    uint64_t real_end = 0;
    lbm::nbr_t* reflux_patches = nullptr;  // device [n_reflux]
    lbm::nbr_t* reflux_children = nullptr; // device [n_reflux][8]
    double* acc = nullptr;              // device [n_reflux][REFLUX_K][64]
    unsigned long long* fallback = nullptr; // device, one counter
    cudaEvent_t ev = nullptr;           // orders the two levels' streams
};

namespace {

// A block per table entry, a thread per cell; a launch covers entries [first, first + n).
// Entries are numbered in 64 bits; one launch covers at most LAUNCH_ENTRIES of them, below
// the grid limit (2^31 - 1 blocks), and longer tables run as consecutive launches on the same
// stream. Each entry writes only its own cells (and accumulators), so the split changes no
// result.
constexpr uint64_t LAUNCH_ENTRIES = 1ull << 30;

// Calls part(first, n) for consecutive parts [first, first + n) of [0, count) of at most
// LAUNCH_ENTRIES entries.
template <class F>
void in_parts(uint64_t count, F&& part) {
    for (uint64_t first = 0; first < count; first += LAUNCH_ENTRIES) {
        const uint64_t left = count - first;
        part(first, (uint32_t)(left < LAUNCH_ENTRIES ? left : LAUNCH_ENTRIES));
    }
}

template <class S>
__global__ void prolong_kernel(lbm::ProlongView v, S st, lbm::Params prm, lbm::Params coarse,
                               uint64_t first, uint32_t n, unsigned long long* fallback) {
    const uint32_t c = threadIdx.x;
    if (blockIdx.x >= n || c >= (uint32_t)lbm::PATCH_CELLS) return;
    if (!lbm::prolong_cell(v, st, prm, coarse, first + blockIdx.x, c)) atomicAdd(fallback, 1ull);
}

// A force with LBM_FORCE_FIELD reads the cell centres from the patch origins.
int check_origin(const int32_t* origin, const lbm_params* p, const char* what, const char* who) {
    if ((p->force.kind & LBM_FORCE_FIELD) != 0 && origin == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the force depends on the position and the %s has no patch origins",
                              who, what);
    }
    return LBM_OK;
}

template <class S>
__global__ void restrict_kernel(lbm::RestrictView v, S st, lbm::Params fine, lbm::Params coarse,
                                uint64_t first, uint32_t n) {
    const uint32_t c = threadIdx.x;
    if (blockIdx.x >= n || c >= (uint32_t)lbm::PATCH_CELLS) return;
    lbm::restrict_cell(v, st, fine, coarse, first + blockIdx.x, c);
}

template <class S>
__global__ void reflux_coarse_kernel(lbm::RefluxView v, S st, uint64_t first, uint32_t n) {
    const uint32_t c = threadIdx.x;
    if (blockIdx.x >= n || c >= (uint32_t)lbm::PATCH_CELLS) return;
    lbm::reflux_coarse_cell(v, st, first + blockIdx.x, c);
}

template <class S>
__global__ void reflux_fine_kernel(lbm::RefluxView v, S st, int sub, uint64_t first, uint32_t n) {
    const uint32_t c = threadIdx.x;
    if (blockIdx.x >= n || c >= (uint32_t)lbm::PATCH_CELLS) return;
    lbm::reflux_fine_cell(v, st, sub, first + blockIdx.x, c);
}

template <class S>
__global__ void reflux_apply_kernel(lbm::RefluxView v, S st, int momentum, uint64_t first,
                                    uint32_t n) {
    const uint32_t c = threadIdx.x;
    if (blockIdx.x >= n || c >= (uint32_t)lbm::PATCH_CELLS) return;
    lbm::reflux_apply_cell(v, st, momentum, first + blockIdx.x, c);
}

// The views of both levels, checked to be on the coupling's device with its sizes, and that
// device selected.
int views(lbm_gpu_coupling* cp, lbm_gpu_level* coarse, lbm_gpu_level* fine,
          lbm_gpu_level_view& cv, lbm_gpu_level_view& fv, const char* who) {
    if (!cp || !coarse || !fine) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = lbm_gpu_level_get_view(coarse, &cv)) return rc;
    if (int rc = lbm_gpu_level_get_view(fine, &fv)) return rc;
    if (cv.device != cp->device || fv.device != cp->device ||
        cv.n_patches != cp->coarse_patches || fv.n_patches != cp->fine_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: levels of %llu and %llu patches on devices %d, %d; the coupling "
                              "was made for %llu and %llu on device %d",
                              who, (unsigned long long)cv.n_patches,
                              (unsigned long long)fv.n_patches, cv.device, fv.device,
                              (unsigned long long)cp->coarse_patches,
                              (unsigned long long)cp->fine_patches, cp->device);
    }
    LBM_CUDA_CHECK(cudaSetDevice(cp->device));
    return LBM_OK;
}

// `s` waits for the work queued so far on `other`.
int wait_for(lbm_gpu_coupling* cp, cudaStream_t s, cudaStream_t other) {
    LBM_CUDA_CHECK(cudaEventRecord(cp->ev, other));
    LBM_CUDA_CHECK(cudaStreamWaitEvent(s, cp->ev, 0));
    return LBM_OK;
}

// Runs `launch(stream)` on the stream `s` of the level that is written, after the work of
// the other level's stream `other`, and makes `other` wait for it.
template <class F>
int ordered(lbm_gpu_coupling* cp, cudaStream_t s, cudaStream_t other, F launch, const char* who) {
    if (int rc = wait_for(cp, s, other)) return rc;
    launch(s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return wait_for(cp, other, s);
}

int fp_storage(const lbm_params* p, const char* who) {
    if (p->storage == LBM_STORAGE_INT64) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: integer arithmetic is not supported by the level coupling yet",
                              who);
    }
    return LBM_OK;
}

lbm::RefluxView reflux_view(const lbm_gpu_coupling* cp, const lbm_gpu_level_view& cv,
                            const lbm_gpu_level_view& fv) {
    return lbm::RefluxView{cv.f_src,
                           cv.flags,
                           cv.nbr,
                           cp->covered_first,
                           cp->covered_first + cp->n_covered,
                           fv.f_src,
                           fv.flags,
                           fv.nbr,
                           cp->real_begin,
                           cp->real_end,
                           cp->ghost_first,
                           cp->ghost_first + cp->n_ghost,
                           cp->reflux_patches,
                           cp->reflux_children,
                           cp->acc};
}

cudaError_t release(lbm_gpu_coupling* cp) {
    cudaError_t first = cudaSuccess;
    auto note = [&](cudaError_t e) {
        if (first == cudaSuccess) first = e;
    };
    note(cudaFree(cp->ghost_src));
    note(cudaFree(cp->ghost_octant));
    note(cudaFree(cp->children));
    note(cudaFree(cp->reflux_patches));
    note(cudaFree(cp->reflux_children));
    note(cudaFree(cp->acc));
    note(cudaFree(cp->fallback));
    if (cp->ev) note(cudaEventDestroy(cp->ev));
    delete cp;
    return first;
}

template <class T>
cudaError_t copy_table(T** dst, const T* src, size_t n) {
    if (n == 0) return cudaSuccess;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(dst), n * sizeof(T));
    if (e == cudaSuccess) e = cudaMemcpy(*dst, src, n * sizeof(T), cudaMemcpyHostToDevice);
    return e;
}

int check_tables(const lbm_coupling_tables* t, const lbm_gpu_level_view& cv,
                 const lbm_gpu_level_view& fv, const char* who) {
    if ((t->n_ghost > 0 && (!t->ghost_src || !t->ghost_octant)) ||
        (t->n_covered > 0 && !t->children) ||
        (t->n_reflux > 0 && (!t->reflux_patches || !t->reflux_children))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a table is null", who);
    }
    if (t->ghost_first > fv.n_patches || t->n_ghost > fv.n_patches - t->ghost_first ||
        t->covered_first > cv.n_patches || t->n_covered > cv.n_patches - t->covered_first ||
        t->real_begin > t->real_end || t->real_end > fv.n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: ghosts [%llu, +%llu), real [%llu, %llu) of %llu fine patches, "
                              "covered [%llu, +%llu) of %llu coarse patches",
                              who, (unsigned long long)t->ghost_first,
                              (unsigned long long)t->n_ghost, (unsigned long long)t->real_begin,
                              (unsigned long long)t->real_end, (unsigned long long)fv.n_patches,
                              (unsigned long long)t->covered_first,
                              (unsigned long long)t->n_covered, (unsigned long long)cv.n_patches);
    }
    for (uint64_t i = 0; i < t->n_ghost; ++i) {
        const lbm::patch_t src = t->ghost_src[i];
        if (src < 0 || (uint64_t)src >= cv.n_patches || t->ghost_octant[i] > 7) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: ghost %llu has source %lld, octant %u",
                                  who, (unsigned long long)i, (long long)src,
                                  (unsigned)t->ghost_octant[i]);
        }
    }
    for (size_t k = 0; k < (size_t)t->n_covered * 8; ++k) {
        const lbm::patch_t ch = t->children[k];
        if (ch < -1 || (ch >= 0 && (uint64_t)ch >= fv.n_patches)) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: covered child %zu is %lld", who, k,
                                  (long long)ch);
        }
    }
    for (uint64_t i = 0; i < t->n_reflux; ++i) {
        const lbm::patch_t p = t->reflux_patches[i];
        if (p < 0 || (uint64_t)p >= cv.n_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: interface patch %llu is %lld", who,
                                  (unsigned long long)i, (long long)p);
        }
        for (int k = 0; k < 8; ++k) {
            const lbm::patch_t ch = t->reflux_children[(size_t)i * 8 + k];
            if (ch < -1 || (ch >= 0 && ((uint64_t)ch < t->ghost_first ||
                                        (uint64_t)ch >= t->ghost_first + t->n_ghost))) {
                return lbm::set_error(LBM_ERR_INVALID_ARG,
                                      "%s: child %d of interface patch %llu is %lld, not a ghost",
                                      who, k, (unsigned long long)i, (long long)ch);
            }
        }
    }
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_gpu_coupling_create(lbm_gpu_level* coarse, lbm_gpu_level* fine,
                                           const lbm_coupling_tables* t, lbm_gpu_coupling** out) {
    const char* who = "lbm_gpu_coupling_create";
    if (!coarse || !fine || !t || !out) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out = nullptr;
    lbm_gpu_level_view cv{}, fv{};
    if (int rc = lbm_gpu_level_get_view(coarse, &cv)) return rc;
    if (int rc = lbm_gpu_level_get_view(fine, &fv)) return rc;
    if (cv.device != fv.device) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the levels are on devices %d and %d", who,
                              cv.device, fv.device);
    }
    if (int rc = check_tables(t, cv, fv, who)) return rc;
    LBM_CUDA_CHECK(cudaSetDevice(cv.device));
    lbm_gpu_coupling* cp = new (std::nothrow) lbm_gpu_coupling();
    if (!cp) return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: host allocation failed", who);
    cp->device = cv.device;
    cp->coarse_patches = cv.n_patches;
    cp->fine_patches = fv.n_patches;
    cp->n_ghost = t->n_ghost;
    cp->ghost_first = t->ghost_first;
    cp->n_covered = t->n_covered;
    cp->covered_first = t->covered_first;
    cp->n_reflux = t->n_reflux;
    cp->real_begin = t->real_begin;
    cp->real_end = t->real_end;
    cudaError_t e = cudaEventCreateWithFlags(&cp->ev, cudaEventDisableTiming);
    if (e == cudaSuccess) e = copy_table(&cp->ghost_src, t->ghost_src, t->n_ghost);
    if (e == cudaSuccess) e = copy_table(&cp->ghost_octant, t->ghost_octant, t->n_ghost);
    if (e == cudaSuccess) e = copy_table(&cp->children, t->children, (size_t)t->n_covered * 8);
    if (e == cudaSuccess) e = copy_table(&cp->reflux_patches, t->reflux_patches, t->n_reflux);
    if (e == cudaSuccess) {
        e = copy_table(&cp->reflux_children, t->reflux_children, (size_t)t->n_reflux * 8);
    }
    const size_t acc_bytes = (size_t)t->n_reflux * lbm::REFLUX_K * lbm::PATCH_CELLS * sizeof(double);
    if (e == cudaSuccess && acc_bytes > 0) {
        e = cudaMalloc(reinterpret_cast<void**>(&cp->acc), acc_bytes);
        if (e == cudaSuccess) e = cudaMemset(cp->acc, 0, acc_bytes);
    }
    if (e == cudaSuccess) {
        e = cudaMalloc(reinterpret_cast<void**>(&cp->fallback), sizeof(unsigned long long));
    }
    if (e == cudaSuccess) e = cudaMemset(cp->fallback, 0, sizeof(unsigned long long));
    if (e != cudaSuccess) {
        const int rc = lbm::cuda_fail(e, who);
        release(cp);
        return rc;
    }
    *out = cp;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_coupling_destroy(lbm_gpu_coupling* cp) {
    if (!cp) return LBM_OK;
    cudaError_t e = cudaSetDevice(cp->device);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    const cudaError_t r = release(cp);
    if (e == cudaSuccess) e = r;
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_gpu_coupling_destroy");
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_prolong(lbm_gpu_coupling* cp, lbm_gpu_level* coarse,
                                   lbm_gpu_level* fine, const lbm_params* fine_params,
                                   const lbm_params* coarse_params) {
    const char* who = "lbm_gpu_prolong";
    lbm_gpu_level_view cv{}, fv{};
    if (int rc = views(cp, coarse, fine, cv, fv, who)) return rc;
    lbm::Params prm{}, cprm{};
    if (int rc = lbm::params_from_c(fine_params, prm, who)) return rc;
    if (int rc = lbm::params_from_c(coarse_params, cprm, who)) return rc;
    if (int rc = fp_storage(fine_params, who)) return rc;
    if (int rc = check_origin(fv.origin, fine_params, "fine level", who)) return rc;
    if (int rc = check_origin(fv.origin, coarse_params, "fine level", who)) return rc;
    if (cp->n_ghost == 0) return LBM_OK;
    const lbm::ProlongView v{cv.m,     cv.flags,      cv.nbr,           fv.f_src,
                             fv.flags, cp->ghost_src, cp->ghost_octant, cp->ghost_first,
                             fv.origin};
    unsigned long long* fb = cp->fallback;
    return ordered(
        cp, (cudaStream_t)fv.stream, (cudaStream_t)cv.stream,
        [&](cudaStream_t s) {
            in_parts(cp->n_ghost, [&](uint64_t first, uint32_t n) {
                if (fine_params->storage == LBM_STORAGE_FX64) {
                    prolong_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(
                        v, lbm::StorageFx64(fine_params->frac), prm, cprm, first, n, fb);
                } else {
                    prolong_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(v, lbm::StorageFp64{}, prm,
                                                                  cprm, first, n, fb);
                }
            });
        },
        who);
}

extern "C" int32_t lbm_gpu_restrict(lbm_gpu_coupling* cp, lbm_gpu_level* coarse,
                                    lbm_gpu_level* fine, const lbm_params* fine_params,
                                    const lbm_params* coarse_params) {
    const char* who = "lbm_gpu_restrict";
    lbm_gpu_level_view cv{}, fv{};
    if (int rc = views(cp, coarse, fine, cv, fv, who)) return rc;
    lbm::Params f{}, c{};
    if (int rc = lbm::params_from_c(fine_params, f, who)) return rc;
    if (int rc = lbm::params_from_c(coarse_params, c, who)) return rc;
    if (int rc = fp_storage(fine_params, who)) return rc;
    if (int rc = fp_storage(coarse_params, who)) return rc;
    if (fine_params->storage != coarse_params->storage || fine_params->frac != coarse_params->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (int rc = check_origin(fv.origin, fine_params, "fine level", who)) return rc;
    if (int rc = check_origin(cv.origin, coarse_params, "coarse level", who)) return rc;
    if (cp->n_covered == 0) return LBM_OK;
    const lbm::RestrictView v{fv.f_src,     fv.flags,          cv.f_src,  cv.flags,
                              cp->children, cp->covered_first, fv.origin, cv.origin};
    return ordered(
        cp, (cudaStream_t)cv.stream, (cudaStream_t)fv.stream,
        [&](cudaStream_t s) {
            in_parts(cp->n_covered, [&](uint64_t first, uint32_t n) {
                if (coarse_params->storage == LBM_STORAGE_FX64) {
                    restrict_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(
                        v, lbm::StorageFx64(coarse_params->frac), f, c, first, n);
                } else {
                    restrict_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(v, lbm::StorageFp64{}, f, c,
                                                                   first, n);
                }
            });
        },
        who);
}

extern "C" int32_t lbm_gpu_reflux_coarse(lbm_gpu_coupling* cp, lbm_gpu_level* coarse,
                                         lbm_gpu_level* fine, const lbm_params* coarse_params) {
    const char* who = "lbm_gpu_reflux_coarse";
    lbm_gpu_level_view cv{}, fv{};
    if (int rc = views(cp, coarse, fine, cv, fv, who)) return rc;
    lbm::Params p{};
    if (int rc = lbm::params_from_c(coarse_params, p, who)) return rc;
    if (int rc = fp_storage(coarse_params, who)) return rc;
    if (cp->n_reflux == 0) return LBM_OK;
    const lbm::RefluxView v = reflux_view(cp, cv, fv);
    return ordered(
        cp, (cudaStream_t)cv.stream, (cudaStream_t)fv.stream,
        [&](cudaStream_t s) {
            in_parts(cp->n_reflux, [&](uint64_t first, uint32_t n) {
                if (coarse_params->storage == LBM_STORAGE_FX64) {
                    reflux_coarse_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(
                        v, lbm::StorageFx64(coarse_params->frac), first, n);
                } else {
                    reflux_coarse_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(v, lbm::StorageFp64{},
                                                                        first, n);
                }
            });
        },
        who);
}

extern "C" int32_t lbm_gpu_reflux_fine(lbm_gpu_coupling* cp, lbm_gpu_level* coarse,
                                       lbm_gpu_level* fine, const lbm_params* fine_params,
                                       int32_t sub) {
    const char* who = "lbm_gpu_reflux_fine";
    if (sub != 0 && sub != 1) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: sub step %d", who, sub);
    lbm_gpu_level_view cv{}, fv{};
    if (int rc = views(cp, coarse, fine, cv, fv, who)) return rc;
    lbm::Params p{};
    if (int rc = lbm::params_from_c(fine_params, p, who)) return rc;
    if (int rc = fp_storage(fine_params, who)) return rc;
    if (cp->n_reflux == 0) return LBM_OK;
    const lbm::RefluxView v = reflux_view(cp, cv, fv);
    return ordered(
        cp, (cudaStream_t)fv.stream, (cudaStream_t)cv.stream,
        [&](cudaStream_t s) {
            in_parts(cp->n_reflux, [&](uint64_t first, uint32_t n) {
                if (fine_params->storage == LBM_STORAGE_FX64) {
                    reflux_fine_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(
                        v, lbm::StorageFx64(fine_params->frac), (int)sub, first, n);
                } else {
                    reflux_fine_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(v, lbm::StorageFp64{},
                                                                      (int)sub, first, n);
                }
            });
        },
        who);
}

extern "C" int32_t lbm_gpu_reflux_apply(lbm_gpu_coupling* cp, lbm_gpu_level* coarse,
                                        lbm_gpu_level* fine, const lbm_params* coarse_params,
                                        int32_t momentum) {
    const char* who = "lbm_gpu_reflux_apply";
    lbm_gpu_level_view cv{}, fv{};
    if (int rc = views(cp, coarse, fine, cv, fv, who)) return rc;
    lbm::Params p{};
    if (int rc = lbm::params_from_c(coarse_params, p, who)) return rc;
    if (int rc = fp_storage(coarse_params, who)) return rc;
    if (cp->n_reflux == 0) return LBM_OK;
    const lbm::RefluxView v = reflux_view(cp, cv, fv);
    const int mom = momentum != 0 ? 1 : 0;
    return ordered(
        cp, (cudaStream_t)cv.stream, (cudaStream_t)fv.stream,
        [&](cudaStream_t s) {
            in_parts(cp->n_reflux, [&](uint64_t first, uint32_t n) {
                if (coarse_params->storage == LBM_STORAGE_FX64) {
                    reflux_apply_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(
                        v, lbm::StorageFx64(coarse_params->frac), mom, first, n);
                } else {
                    reflux_apply_kernel<<<n, lbm::PATCH_CELLS, 0, s>>>(v, lbm::StorageFp64{}, mom,
                                                                       first, n);
                }
            });
        },
        who);
}

extern "C" int32_t lbm_gpu_coupling_fallback(lbm_gpu_coupling* cp, lbm_gpu_level* fine,
                                             uint64_t* out_count) {
    const char* who = "lbm_gpu_coupling_fallback";
    if (!cp || !fine || !out_count) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    lbm_gpu_level_view fv{};
    if (int rc = lbm_gpu_level_get_view(fine, &fv)) return rc;
    LBM_CUDA_CHECK(cudaSetDevice(cp->device));
    unsigned long long v = 0;
    LBM_CUDA_CHECK(cudaMemcpyAsync(&v, cp->fallback, sizeof(v), cudaMemcpyDeviceToHost,
                                   (cudaStream_t)fv.stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)fv.stream));
    *out_count = (uint64_t)v;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_reflux_download(lbm_gpu_coupling* cp, lbm_gpu_level* coarse,
                                           double* out_acc) {
    const char* who = "lbm_gpu_reflux_download";
    if (!cp || !coarse || (!out_acc && cp->n_reflux > 0)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (cp->n_reflux == 0) return LBM_OK;
    lbm_gpu_level_view cv{};
    if (int rc = lbm_gpu_level_get_view(coarse, &cv)) return rc;
    LBM_CUDA_CHECK(cudaSetDevice(cp->device));
    const size_t bytes = (size_t)cp->n_reflux * lbm::REFLUX_K * lbm::PATCH_CELLS * sizeof(double);
    LBM_CUDA_CHECK(cudaMemcpyAsync(out_acc, cp->acc, bytes, cudaMemcpyDeviceToHost,
                                   (cudaStream_t)cv.stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)cv.stream));
    return LBM_OK;
}
