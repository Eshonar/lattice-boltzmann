// GPU entry points of a level with one F buffer (AA pattern, docs/spec/layout.md section 8):
// device buffers, transfers, the two phases of a step of either parity, patch lists, exchange
// links, synchronisation and timing. The counterpart of level_gpu.cu for the two-buffer
// level; the numerical code is step_aa.h and step_aa_int.h, which a GPU thread calls per
// cell as the CPU loops do.
//
// Threads: 64 per patch, a thread per cell (layouts LBM_LAYOUT_PATCH_BLOCK and
// LBM_LAYOUT_4PATCH_BLOCK).
#include <cuda_runtime.h>
#include <cstring>
#include <new>
#include <vector>

#include "cuda_util.h"
#include "lbm/params.h"
#include "lbm/step_aa.h"
#include "lbm/step_aa_int.h"
#include "lbm_capi.h"

namespace {

using lbm::aa::PARITY_EVEN;
using lbm::aa::PARITY_ODD;

struct AaPatchList {
    bool live = false;
    uint64_t* dev = nullptr;
    uint64_t count = 0;
};

// One direction of an exchange over M or F (see the links of level_gpu.cu).
struct AaLink {
    bool live = false;
    int dir = LBM_LINK_SEND;
    bool is_f = false;
    uint64_t count = 0;
    uint64_t* index = nullptr; // device
    uint64_t* stage = nullptr; // device
    uint64_t* host = nullptr;  // pinned
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_packed = nullptr;
    cudaEvent_t ev_copy_begin = nullptr;
    cudaEvent_t ev_copy_end = nullptr;
    cudaEvent_t ev_wait_begin = nullptr;
    cudaEvent_t ev_wait_end = nullptr;
    cudaEvent_t ev_unpacked = nullptr;
    bool copy_queued = false;
    bool upload_pending = false;
    bool unpack_queued = false;
};

} // namespace

struct lbm_gpu_aa_level {
    int device = 0;
    uint64_t n_patches = 0;
    uint32_t n_wall = 0;
    void* f = nullptr; // the one distribution buffer
    double* m = nullptr;
    uint8_t* flags = nullptr;
    lbm::nbr_t* nbr = nullptr;
    double* wall_u = nullptr;
    uint32_t* range_flags = nullptr;
    uint8_t* interior = nullptr;
    bool interior_valid = false;
    int kernels = LBM_KERNELS_SPECIALISED;
    double* nu_t = nullptr;
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
    uint64_t* wall_mask = nullptr; // [P] wall-node bits of both phases, or null (lbm_wall.h)
    // ==================== wall nodes: end
    int32_t* origin = nullptr; // [P][3] patch origins of the body force, or null
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    uint32_t patches_per_block = 1;
    std::vector<AaPatchList> lists;
    std::vector<AaLink> links;
    cudaEvent_t marks[LBM_GPU_MARKS] = {};
    bool mark_set[LBM_GPU_MARKS] = {};
};

namespace {

constexpr uint32_t TPP = lbm::PATCH_CELLS; // threads per patch
constexpr size_t F_BYTES_PER_PATCH = lbm::F_PER_PATCH * 8;
constexpr size_t M_BYTES_PER_PATCH = lbm::M_PER_PATCH * 8;
constexpr size_t FLAG_BYTES_PER_PATCH = lbm::PATCH_CELLS;
constexpr size_t NBR_BYTES_PER_PATCH = lbm::NBR * sizeof(lbm::nbr_t);
constexpr size_t WALL_BYTES_PER_ROW = 3 * sizeof(double);

constexpr int PICK_ALL = 0;
constexpr int PICK_INTERIOR = 1;
constexpr int PICK_OTHER = 2;

__device__ __forceinline__ bool aa_picked(const uint8_t* mask, lbm::patch_t p, int pick) {
    return pick == PICK_ALL || (mask[p] != 0) == (pick == PICK_INTERIOR);
}

// The patch of thread group i of a launch: list[i], or begin + i without a list. A launch
// covers at most LAUNCH_PATCHES patches, so i is 32-bit; patch numbers are 64-bit.
__device__ __forceinline__ lbm::patch_t aa_patch_of(const uint64_t* list, uint64_t begin,
                                                    uint32_t i) {
    return (lbm::patch_t)(list ? list[i] : begin + i);
}

// Phase (a): a thread per cell. With a mask, the patches it marks read in the interior
// copy (no flag is read).
template <class S, int PARITY>
__global__ void aa_macro_kernel(lbm::LevelView lv, S st, lbm::Params prm, const uint64_t* list,
                                uint64_t begin, uint32_t count, const uint8_t* mask) {
    const uint32_t i = blockIdx.x * (blockDim.x / TPP) + threadIdx.x / TPP;
    if (i >= count) return;
    const lbm::patch_t p = aa_patch_of(list, begin, i);
    const uint32_t c = threadIdx.x % TPP;
    if (mask && mask[p]) {
        lbm::aa::macro_cell<PARITY, lbm::CELLS_INTERIOR>(lv, st, prm, p, c);
    } else {
        lbm::aa::macro_cell<PARITY, lbm::CELLS_ANY>(lv, st, prm, p, c);
    }
}

// Phase (b) in the copy CELLS, GRAD on the patches `pick` selects.
template <class S, int PARITY, int CELLS, int GRAD>
__global__ void aa_collide_kernel(lbm::LevelView lv, S st, lbm::Params prm, const uint64_t* list,
                                  uint64_t begin, uint32_t count, const uint8_t* mask, int pick) {
    const uint32_t i = blockIdx.x * (blockDim.x / TPP) + threadIdx.x / TPP;
    if (i >= count) return;
    const lbm::patch_t p = aa_patch_of(list, begin, i);
    if (!aa_picked(mask, p, pick)) return;
    lbm::aa::collide_push_cell<PARITY, CELLS, GRAD>(lv, st, prm, p, threadIdx.x % TPP);
}

constexpr uint32_t SGS_PATCHES_PER_BLOCK = 4;

__global__ void aa_sgs_kernel(lbm::LevelView lv, lbm::Params prm, const uint64_t* list,
                              uint64_t begin, uint32_t count) {
    const uint32_t i = blockIdx.x * SGS_PATCHES_PER_BLOCK + threadIdx.x / lbm::PATCH_CELLS;
    if (i >= count) return;
    lbm::sgs_cell(lv, prm, aa_patch_of(list, begin, i), threadIdx.x % lbm::PATCH_CELLS);
}

template <int CHECK, int PARITY>
__global__ void aa_int_macro_kernel(lbm::ik::View v, lbm_int_consts k, const uint64_t* list,
                                    uint64_t begin, uint32_t count, const uint8_t* mask,
                                    uint32_t* range_flags) {
    const uint32_t i = blockIdx.x * (blockDim.x / TPP) + threadIdx.x / TPP;
    if (i >= count) return;
    const lbm::patch_t p = aa_patch_of(list, begin, i);
    const uint32_t c = threadIdx.x % TPP;
    uint32_t flags;
    if (mask && mask[p]) {
        flags = lbm::aa::ik::macro_cell<CHECK, PARITY, lbm::CELLS_INTERIOR>(v, k, p, c);
    } else {
        flags = lbm::aa::ik::macro_cell<CHECK, PARITY, lbm::CELLS_ANY>(v, k, p, c);
    }
    if (flags) atomicOr(range_flags, flags);
}

// The register cap of the integer phase (b) of level_gpu.cu: at most 256 threads per block
// and two such blocks per SM.
constexpr int AA_INT_MAX_THREADS = 256;
constexpr int AA_INT_MIN_BLOCKS = 2;

template <int CHECK, int PARITY, int CELLS, int GRAD>
__global__ void __launch_bounds__(AA_INT_MAX_THREADS, AA_INT_MIN_BLOCKS)
    aa_int_collide_kernel(lbm::ik::View v, lbm_int_consts k, const uint64_t* list, uint64_t begin,
                          uint32_t count, uint32_t* range_flags, const uint8_t* mask, int pick) {
    const uint32_t i = blockIdx.x * (blockDim.x / TPP) + threadIdx.x / TPP;
    if (i >= count) return;
    const lbm::patch_t p = aa_patch_of(list, begin, i);
    if (!aa_picked(mask, p, pick)) return;
    const uint32_t flags =
        lbm::aa::ik::collide_push_cell<CHECK, PARITY, CELLS, GRAD>(v, k, p, threadIdx.x % TPP);
    if (flags) atomicOr(range_flags, flags);
}

__global__ void aa_int_sgs_kernel(lbm::ik::View v, lbm_int_consts k, const uint64_t* list,
                                  uint64_t begin, uint32_t count) {
    const uint32_t i = blockIdx.x * SGS_PATCHES_PER_BLOCK + threadIdx.x / lbm::PATCH_CELLS;
    if (i >= count) return;
    lbm::ik::sgs_cell(v, k, aa_patch_of(list, begin, i), threadIdx.x % lbm::PATCH_CELLS);
}

// The interior test of patches [first, first + n), a thread per patch.
__global__ void aa_interior_kernel(const uint8_t* flags, const lbm::nbr_t* nbr, uint64_t first,
                                   uint32_t n, uint8_t* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const lbm::patch_t p = (lbm::patch_t)(first + i);
    out[p] = lbm::patch_interior(flags, nbr, p) ? 1 : 0;
}

__global__ void aa_gather_kernel(const uint64_t* src, const uint64_t* index, uint64_t* out,
                                 uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = src[index[i]];
}

__global__ void aa_scatter_kernel(uint64_t* dst, const uint64_t* index, const uint64_t* in,
                                  uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[index[i]] = in[i];
}

constexpr uint32_t COPY_BLOCK = 256;

// The most patches one launch covers (as in level_gpu.cu). Longer ranges and lists run as
// consecutive launches on the level's stream; within an AA step every slot is read and
// written by one cell only, so the split changes no result.
constexpr uint64_t LAUNCH_PATCHES = 1ull << 28;

// Calls part(list part or nullptr, first patch of the part, patches in it) for consecutive
// parts of at most LAUNCH_PATCHES patches of list[0..count), or of [begin, begin + count).
template <class F>
void in_parts(const uint64_t* list, uint64_t begin, uint64_t count, F&& part) {
    for (uint64_t done = 0; done < count; done += LAUNCH_PATCHES) {
        const uint64_t left = count - done;
        const uint32_t n = (uint32_t)(left < LAUNCH_PATCHES ? left : LAUNCH_PATCHES);
        part(list ? list + done : nullptr, begin + done, n);
    }
}

struct Grid {
    uint32_t blocks;
    uint32_t threads;
};

Grid grid_of(const lbm_gpu_aa_level* lv, uint32_t count) {
    const uint32_t ppb = lv->patches_per_block;
    return Grid{(count + ppb - 1) / ppb, TPP * ppb};
}

Grid sgs_grid(uint32_t count) {
    return Grid{(count + SGS_PATCHES_PER_BLOCK - 1) / SGS_PATCHES_PER_BLOCK,
                SGS_PATCHES_PER_BLOCK * lbm::PATCH_CELLS};
}

int use_level(const lbm_gpu_aa_level* lv, const char* who) {
    if (!lv) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    cudaError_t e = cudaSetDevice(lv->device);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

// ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
// the views carry the wall-node bits, which both phases skip (wall_kernel.md section 7)
lbm::LevelView view_of(const lbm_gpu_aa_level* lv) {
    return lbm::LevelView{lv->f,   lv->f,      lv->m,    lv->flags,
                          lv->nbr, lv->wall_u, lv->nu_t, lv->wall_mask, lv->origin};
}

lbm::ik::View int_view_of(const lbm_gpu_aa_level* lv) {
    int64_t* f = static_cast<int64_t*>(lv->f);
    return lbm::ik::View{f,       f,          reinterpret_cast<int64_t*>(lv->m), lv->flags,
                         lv->nbr, lv->wall_u, lv->nu_t,                          lv->wall_mask,
                         lv->origin};
}
// ==================== wall nodes: end

enum class Phase { Macro, CollidePush };

int ensure_interior(lbm_gpu_aa_level* lv, const char* who) {
    if (lv->interior_valid) return LBM_OK;
    const uint32_t threads = 128;
    in_parts(nullptr, 0, lv->n_patches, [&](const uint64_t*, uint64_t first, uint32_t n) {
        aa_interior_kernel<<<(n + threads - 1) / threads, threads, 0, lv->stream>>>(
            lv->flags, lv->nbr, first, n, lv->interior);
    });
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    lv->interior_valid = true;
    return LBM_OK;
}

int ensure_nu_t(lbm_gpu_aa_level* lv, const char* who) {
    if (lv->nu_t) return LBM_OK;
    const size_t bytes = (size_t)lv->n_patches * lbm::PATCH_CELLS * sizeof(double);
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&lv->nu_t), bytes);
    if (e != cudaSuccess) {
        lv->nu_t = nullptr;
        return lbm::cuda_fail(e, who);
    }
    return LBM_OK;
}

// Whether phase (b) runs the specialised copies, as in level_gpu.cu: fp64 slots, or integers
// with checks up to LBM_CHECK_RANGE. LBM_KERNELS_SHARED counts as LBM_KERNELS_SPECIALISED.
bool specialised(const lbm_gpu_aa_level* lv, const lbm_params* params) {
    if (lv->kernels == LBM_KERNELS_GENERIC) return false;
    if (params->storage == LBM_STORAGE_INT64) return params->int_consts->check != LBM_CHECK_FULL;
    return params->storage == LBM_STORAGE_FP64;
}

// ------------------------------------------------------------------------- fp64 phases

template <int PARITY, int GRAD>
void launch_fp_split(const lbm_gpu_aa_level* lv, const lbm::Params& prm, const uint64_t* list,
                     uint64_t begin, uint32_t count) {
    const Grid g = grid_of(lv, count);
    const lbm::StorageFp64 st;
    aa_collide_kernel<lbm::StorageFp64, PARITY, lbm::CELLS_INTERIOR, GRAD>
        <<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list, begin, count,
                                                 lv->interior, PICK_INTERIOR);
    aa_collide_kernel<lbm::StorageFp64, PARITY, lbm::CELLS_ANY, GRAD>
        <<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list, begin, count,
                                                 lv->interior, PICK_OTHER);
}

template <int PARITY, class S>
void launch_fp_generic(const lbm_gpu_aa_level* lv, const S& st, const lbm::Params& prm,
                       const uint64_t* list, uint64_t begin, uint32_t count) {
    const Grid g = grid_of(lv, count);
    aa_collide_kernel<S, PARITY, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>
        <<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list, begin, count,
                                                 nullptr, PICK_ALL);
}

template <int PARITY, class S>
void launch_fp_macro(const lbm_gpu_aa_level* lv, const S& st, const lbm::Params& prm,
                     const uint64_t* list, uint64_t begin, uint32_t count, const uint8_t* mask) {
    const Grid g = grid_of(lv, count);
    aa_macro_kernel<S, PARITY><<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list,
                                                                       begin, count, mask);
}

template <int PARITY>
int run_fp(lbm_gpu_aa_level* lv, Phase phase, const lbm_params* params, const lbm::Params& prm,
           const uint64_t* list, uint64_t begin, uint32_t count, const char* who) {
    const bool special = specialised(lv, params);
    if (special || (phase == Phase::Macro && lv->kernels != LBM_KERNELS_GENERIC)) {
        if (int rc = ensure_interior(lv, who)) return rc;
    }
    if (phase == Phase::Macro) {
        const uint8_t* mask = lv->kernels != LBM_KERNELS_GENERIC ? lv->interior : nullptr;
        if (params->storage == LBM_STORAGE_FX64) {
            launch_fp_macro<PARITY>(lv, lbm::StorageFx64(params->frac), prm, list, begin, count,
                                    mask);
        } else {
            launch_fp_macro<PARITY>(lv, lbm::StorageFp64(), prm, list, begin, count, mask);
        }
        return LBM_OK;
    }
    if (!special) {
        if (params->storage == LBM_STORAGE_FX64) {
            launch_fp_generic<PARITY>(lv, lbm::StorageFx64(params->frac), prm, list, begin, count);
        } else {
            launch_fp_generic<PARITY>(lv, lbm::StorageFp64(), prm, list, begin, count);
        }
        return LBM_OK;
    }
    const bool has_grad = prm.use_grad != 0;
    const bool wale = has_grad && prm.c_wale > 0.0;
    const bool stored = wale && lv->kernels == LBM_KERNELS_SGS_PASS;
    if (stored) {
        if (int rc = ensure_nu_t(lv, who)) return rc;
        const Grid g = sgs_grid(count);
        aa_sgs_kernel<<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), prm, list, begin,
                                                               count);
    }
    switch (lbm::grad_variant(has_grad, wale, stored)) {
    case lbm::GRAD_NONE:
        launch_fp_split<PARITY, lbm::GRAD_NONE>(lv, prm, list, begin, count);
        break;
    case lbm::GRAD_PLAIN:
        launch_fp_split<PARITY, lbm::GRAD_PLAIN>(lv, prm, list, begin, count);
        break;
    case lbm::GRAD_WALE:
        launch_fp_split<PARITY, lbm::GRAD_WALE>(lv, prm, list, begin, count);
        break;
    default:
        launch_fp_split<PARITY, lbm::GRAD_WALE_STORED>(lv, prm, list, begin, count);
        break;
    }
    return LBM_OK;
}

// ---------------------------------------------------------------------- integer phases

template <int CHECK, int PARITY, int GRAD>
void launch_int_split(const lbm_gpu_aa_level* lv, const lbm_int_consts& k, const uint64_t* list,
                      uint64_t begin, uint32_t count) {
    const Grid g = grid_of(lv, count);
    aa_int_collide_kernel<CHECK, PARITY, lbm::CELLS_INTERIOR, GRAD>
        <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin, count,
                                                 lv->range_flags, lv->interior, PICK_INTERIOR);
    aa_int_collide_kernel<CHECK, PARITY, lbm::CELLS_ANY, GRAD>
        <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin, count,
                                                 lv->range_flags, lv->interior, PICK_OTHER);
}

template <int CHECK, int PARITY>
void launch_int_collide(const lbm_gpu_aa_level* lv, const lbm_int_consts& k, const uint64_t* list,
                        uint64_t begin, uint32_t count, bool special) {
    if constexpr (CHECK != LBM_CHECK_FULL) {
        if (special) {
            const bool has_grad = k.use_grad != 0;
            const bool wale = has_grad && k.wale != 0;
            const bool stored = wale && lv->kernels == LBM_KERNELS_SGS_PASS;
            if (stored) {
                const Grid g = sgs_grid(count);
                aa_int_sgs_kernel<<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list,
                                                                           begin, count);
            }
            switch (lbm::grad_variant(has_grad, wale, stored)) {
            case lbm::GRAD_NONE:
                launch_int_split<CHECK, PARITY, lbm::GRAD_NONE>(lv, k, list, begin, count);
                break;
            case lbm::GRAD_PLAIN:
                launch_int_split<CHECK, PARITY, lbm::GRAD_PLAIN>(lv, k, list, begin, count);
                break;
            case lbm::GRAD_WALE:
                launch_int_split<CHECK, PARITY, lbm::GRAD_WALE>(lv, k, list, begin, count);
                break;
            default:
                launch_int_split<CHECK, PARITY, lbm::GRAD_WALE_STORED>(lv, k, list, begin, count);
                break;
            }
            return;
        }
    }
    const Grid g = grid_of(lv, count);
    aa_int_collide_kernel<CHECK, PARITY, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>
        <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin, count,
                                                 lv->range_flags, nullptr, PICK_ALL);
}

template <int CHECK, int PARITY>
void launch_int(const lbm_gpu_aa_level* lv, Phase phase, const lbm_int_consts& k,
                const uint64_t* list, uint64_t begin, uint32_t count, bool special) {
    if (phase == Phase::Macro) {
        const Grid g = grid_of(lv, count);
        const uint8_t* mask = lv->kernels != LBM_KERNELS_GENERIC ? lv->interior : nullptr;
        aa_int_macro_kernel<CHECK, PARITY><<<g.blocks, g.threads, 0, lv->stream>>>(
            int_view_of(lv), k, list, begin, count, mask, lv->range_flags);
        return;
    }
    launch_int_collide<CHECK, PARITY>(lv, k, list, begin, count, special);
}

template <int PARITY>
int run_int(lbm_gpu_aa_level* lv, Phase phase, const lbm_params* params, const uint64_t* list,
            uint64_t begin, uint32_t count, const char* who) {
    const lbm_int_consts& k = *params->int_consts;
    const bool special = specialised(lv, params);
    if (special || (phase == Phase::Macro && lv->kernels != LBM_KERNELS_GENERIC)) {
        if (int rc = ensure_interior(lv, who)) return rc;
    }
    if (special && phase == Phase::CollidePush && lv->kernels == LBM_KERNELS_SGS_PASS && k.wale &&
        k.use_grad) {
        if (int rc = ensure_nu_t(lv, who)) return rc;
    }
    switch (k.check) {
    case LBM_CHECK_NONE:
        launch_int<LBM_CHECK_NONE, PARITY>(lv, phase, k, list, begin, count, special);
        break;
    case LBM_CHECK_RANGE:
        launch_int<LBM_CHECK_RANGE, PARITY>(lv, phase, k, list, begin, count, special);
        break;
    default:
        launch_int<LBM_CHECK_FULL, PARITY>(lv, phase, k, list, begin, count, special);
        break;
    }
    return LBM_OK;
}

// Runs a phase on [begin, begin + count), or on list[0..count) when `list` is given, in
// parts of at most LAUNCH_PATCHES patches.
int run_any(lbm_gpu_aa_level* lv, Phase phase, const lbm_params* params, const lbm::Params& prm,
            int32_t parity, const uint64_t* list, uint64_t begin, uint64_t count,
            const char* who) {
    if (parity != PARITY_EVEN && parity != PARITY_ODD) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: parity %d is neither 0 nor 1", who,
                              parity);
    }
    if (count == 0) return LBM_OK;
    int rc = LBM_OK;
    in_parts(list, begin, count, [&](const uint64_t* l, uint64_t b, uint32_t n) {
        if (rc) return;
        if (params->storage == LBM_STORAGE_INT64) {
            rc = parity == PARITY_EVEN ? run_int<PARITY_EVEN>(lv, phase, params, l, b, n, who)
                                       : run_int<PARITY_ODD>(lv, phase, params, l, b, n, who);
        } else {
            rc = parity == PARITY_EVEN
                     ? run_fp<PARITY_EVEN>(lv, phase, params, prm, l, b, n, who)
                     : run_fp<PARITY_ODD>(lv, phase, params, prm, l, b, n, who);
        }
    });
    if (rc) return rc;
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

int run_phase(lbm_gpu_aa_level* lv, Phase phase, const lbm_params* params, int32_t parity,
              uint64_t begin, uint64_t end, const char* who) {
    if (int rc = use_level(lv, who)) return rc;
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = lbm::check_origin(params, lv->origin, who)) return rc;
    if (begin > end || end > lv->n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: patch range [%llu, %llu) outside 0..%llu",
                              who, (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)lv->n_patches);
    }
    return run_any(lv, phase, params, prm, parity, nullptr, begin, end - begin, who);
}

AaPatchList* list_of(lbm_gpu_aa_level* lv, int32_t id, const char* who) {
    if (id < 0 || (size_t)id >= lv->lists.size() || !lv->lists[id].live) {
        lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %d is not a patch list of this level", who, id);
        return nullptr;
    }
    return &lv->lists[id];
}

int run_phase_list(lbm_gpu_aa_level* lv, Phase phase, const lbm_params* params, int32_t parity,
                   int32_t id, const char* who) {
    if (int rc = use_level(lv, who)) return rc;
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = lbm::check_origin(params, lv->origin, who)) return rc;
    const AaPatchList* list = list_of(lv, id, who);
    if (!list) return LBM_ERR_INVALID_ARG;
    return run_any(lv, phase, params, prm, parity, list->dev, 0, list->count, who);
}

AaLink* link_of(lbm_gpu_aa_level* lv, int32_t id, const char* who) {
    if (id < 0 || (size_t)id >= lv->links.size() || !lv->links[id].live) {
        lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %d is not a link of this level", who, id);
        return nullptr;
    }
    return &lv->links[id];
}

cudaError_t release_link(AaLink& ln) {
    cudaError_t first = cudaSuccess;
    auto note = [&first](cudaError_t e) {
        if (e != cudaSuccess && first == cudaSuccess) first = e;
    };
    if (ln.stream) note(cudaStreamSynchronize(ln.stream));
    if (ln.index) note(cudaFree(ln.index));
    if (ln.stage) note(cudaFree(ln.stage));
    if (ln.host) note(cudaFreeHost(ln.host));
    for (cudaEvent_t ev : {ln.ev_packed, ln.ev_copy_begin, ln.ev_copy_end, ln.ev_wait_begin,
                           ln.ev_wait_end, ln.ev_unpacked}) {
        if (ev) note(cudaEventDestroy(ev));
    }
    if (ln.stream) note(cudaStreamDestroy(ln.stream));
    ln = AaLink();
    return first;
}

// Device address and size of `count` patches (rows) of a buffer starting at `first`. F is
// LBM_BUF_F_SRC; LBM_BUF_F_DST does not exist on a one-buffer level.
int locate(const lbm_gpu_aa_level* lv, int32_t buffer, uint64_t first, uint64_t count, void** ptr,
           size_t* bytes, const char* who) {
    char* base = nullptr;
    size_t per = 0;
    uint64_t limit = lv->n_patches;
    switch (buffer) {
    case LBM_BUF_F_SRC:
        base = static_cast<char*>(lv->f);
        per = F_BYTES_PER_PATCH;
        break;
    case LBM_BUF_M:
        base = reinterpret_cast<char*>(lv->m);
        per = M_BYTES_PER_PATCH;
        break;
    case LBM_BUF_FLAGS:
        base = reinterpret_cast<char*>(lv->flags);
        per = FLAG_BYTES_PER_PATCH;
        break;
    case LBM_BUF_NBR:
        base = reinterpret_cast<char*>(lv->nbr);
        per = NBR_BYTES_PER_PATCH;
        break;
    case LBM_BUF_WALL:
        base = reinterpret_cast<char*>(lv->wall_u);
        per = WALL_BYTES_PER_ROW;
        limit = lv->n_wall;
        break;
    default:
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: buffer %d is not one of a one-buffer level", who, buffer);
    }
    if (first > limit || count > limit - first) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu + %llu) outside 0..%llu",
                              who, (unsigned long long)first, (unsigned long long)first,
                              (unsigned long long)count, (unsigned long long)limit);
    }
    *ptr = base + (size_t)first * per;
    *bytes = (size_t)count * per;
    return LBM_OK;
}

cudaError_t release(lbm_gpu_aa_level* lv) {
    cudaError_t first = cudaSuccess;
    auto note = [&first](cudaError_t e) {
        if (e != cudaSuccess && first == cudaSuccess) first = e;
    };
    if (lv->stream) note(cudaStreamSynchronize(lv->stream));
    for (AaLink& ln : lv->links) {
        if (ln.live) note(release_link(ln));
    }
    for (AaPatchList& pl : lv->lists) {
        if (pl.live && pl.dev) note(cudaFree(pl.dev));
    }
    for (cudaEvent_t ev : lv->marks) {
        if (ev) note(cudaEventDestroy(ev));
    }
    if (lv->f) note(cudaFree(lv->f));
    if (lv->m) note(cudaFree(lv->m));
    if (lv->flags) note(cudaFree(lv->flags));
    if (lv->nbr) note(cudaFree(lv->nbr));
    if (lv->wall_u) note(cudaFree(lv->wall_u));
    if (lv->range_flags) note(cudaFree(lv->range_flags));
    if (lv->interior) note(cudaFree(lv->interior));
    if (lv->nu_t) note(cudaFree(lv->nu_t));
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
    if (lv->wall_mask) note(cudaFree(lv->wall_mask));
    // ==================== wall nodes: end
    if (lv->origin) note(cudaFree(lv->origin));
    if (lv->ev_start) note(cudaEventDestroy(lv->ev_start));
    if (lv->ev_stop) note(cudaEventDestroy(lv->ev_stop));
    if (lv->stream) note(cudaStreamDestroy(lv->stream));
    delete lv;
    return first;
}

} // namespace

extern "C" int32_t lbm_gpu_aa_level_create(int32_t device, uint64_t n_patches, uint32_t n_wall,
                                           lbm_gpu_aa_level** out_level) {
    const char* who = "lbm_gpu_aa_level_create";
    if (!out_level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out_level is null", who);
    *out_level = nullptr;
    if (n_patches == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_patches is 0", who);
    if (n_wall > 254) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_wall = %u exceeds 254", who, n_wall);
    }
    int count = 0;
    LBM_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        return lbm::set_error(LBM_ERR_NO_DEVICE, "%s: device %d not found (%d available)", who,
                              device, count);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));

    lbm_gpu_aa_level* lv = new (std::nothrow) lbm_gpu_aa_level();
    if (!lv) return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: host allocation failed", who);
    lv->device = device;
    lv->n_patches = n_patches;
    lv->n_wall = n_wall;

    const size_t f_bytes = (size_t)n_patches * F_BYTES_PER_PATCH;
    const size_t m_bytes = (size_t)n_patches * M_BYTES_PER_PATCH;
    const size_t flag_bytes = (size_t)n_patches * FLAG_BYTES_PER_PATCH;
    const size_t nbr_bytes = (size_t)n_patches * NBR_BYTES_PER_PATCH;
    const size_t wall_bytes = (size_t)(n_wall > 0 ? n_wall : 1) * WALL_BYTES_PER_ROW;

    cudaError_t e = cudaStreamCreate(&lv->stream);
    if (e == cudaSuccess) e = cudaEventCreate(&lv->ev_start);
    if (e == cudaSuccess) e = cudaEventCreate(&lv->ev_stop);
    for (cudaEvent_t& ev : lv->marks) {
        if (e == cudaSuccess) e = cudaEventCreate(&ev);
    }
    if (e == cudaSuccess) e = cudaMalloc(&lv->f, f_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->m), m_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->flags), flag_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->nbr), nbr_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->wall_u), wall_bytes);
    if (e == cudaSuccess) {
        e = cudaMalloc(reinterpret_cast<void**>(&lv->range_flags), sizeof(uint32_t));
    }
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->interior), n_patches);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->interior, 0, n_patches, lv->stream);
    if (e == cudaSuccess) {
        e = cudaMemsetAsync(lv->range_flags, 0, sizeof(uint32_t), lv->stream);
    }
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->f, 0, f_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->m, 0, m_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->flags, 0, flag_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->nbr, 0xFF, nbr_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->wall_u, 0, wall_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(lv->stream);
    if (e != cudaSuccess) {
        const int rc = lbm::cuda_fail(e, who);
        release(lv);
        return rc;
    }
    *out_level = lv;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_level_destroy(lbm_gpu_aa_level* level) {
    if (!level) return LBM_OK;
    cudaError_t e = cudaSetDevice(level->device);
    const cudaError_t r = release(level);
    if (e == cudaSuccess) e = r;
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_gpu_aa_level_destroy");
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_level_bytes(const lbm_gpu_aa_level* level, uint64_t* out_bytes) {
    if (!level || !out_bytes) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_aa_level_bytes: null argument");
    }
    const uint64_t p = level->n_patches;
    *out_bytes = p * (F_BYTES_PER_PATCH + M_BYTES_PER_PATCH + FLAG_BYTES_PER_PATCH +
                      NBR_BYTES_PER_PATCH + 1) +
                 (uint64_t)(level->n_wall > 0 ? level->n_wall : 1) * WALL_BYTES_PER_ROW +
                 sizeof(uint32_t) + (level->nu_t ? p * lbm::PATCH_CELLS * sizeof(double) : 0);
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
    if (level->wall_mask) *out_bytes += p * sizeof(uint64_t);
    // ==================== wall nodes: end
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_level_set_layout(lbm_gpu_aa_level* level, int32_t layout) {
    const char* who = "lbm_gpu_aa_level_set_layout";
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    if (layout == LBM_LAYOUT_PATCH_BLOCK) {
        level->patches_per_block = 1;
    } else if (layout == LBM_LAYOUT_4PATCH_BLOCK) {
        level->patches_per_block = 4;
    } else {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: layout %d; a one-buffer level runs 64 threads per patch "
                              "(LBM_LAYOUT_PATCH_BLOCK or LBM_LAYOUT_4PATCH_BLOCK)",
                              who, layout);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_level_set_kernels(lbm_gpu_aa_level* level, int32_t kernels) {
    const char* who = "lbm_gpu_aa_level_set_kernels";
    if (int rc = use_level(level, who)) return rc;
    if (kernels != LBM_KERNELS_SPECIALISED && kernels != LBM_KERNELS_GENERIC &&
        kernels != LBM_KERNELS_SGS_PASS && kernels != LBM_KERNELS_SHARED) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown kernels %d", who, kernels);
    }
    if (kernels != LBM_KERNELS_SGS_PASS && level->nu_t) {
        LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
        LBM_CUDA_CHECK(cudaFree(level->nu_t));
        level->nu_t = nullptr;
    }
    level->kernels = kernels;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_interior_mask(lbm_gpu_aa_level* level, uint8_t* out) {
    const char* who = "lbm_gpu_aa_interior_mask";
    if (int rc = use_level(level, who)) return rc;
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    if (int rc = ensure_interior(level, who)) return rc;
    LBM_CUDA_CHECK(cudaMemcpyAsync(out, level->interior, level->n_patches, cudaMemcpyDeviceToHost,
                                   level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_range_flags(lbm_gpu_aa_level* level, uint32_t* out_flags) {
    const char* who = "lbm_gpu_aa_range_flags";
    if (int rc = use_level(level, who)) return rc;
    if (!out_flags) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(out_flags, level->range_flags, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_range_flags_clear(lbm_gpu_aa_level* level) {
    if (int rc = use_level(level, "lbm_gpu_aa_range_flags_clear")) return rc;
    LBM_CUDA_CHECK(cudaMemsetAsync(level->range_flags, 0, sizeof(uint32_t), level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_upload(lbm_gpu_aa_level* level, int32_t buffer, uint64_t first,
                                     uint64_t count, const void* host, int32_t blocking) {
    const char* who = "lbm_gpu_aa_upload";
    if (int rc = use_level(level, who)) return rc;
    void* dst = nullptr;
    size_t bytes = 0;
    if (int rc = locate(level, buffer, first, count, &dst, &bytes, who)) return rc;
    if (bytes == 0) return LBM_OK;
    if (!host) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: host is null", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, level->stream));
    if (buffer == LBM_BUF_FLAGS || buffer == LBM_BUF_NBR) level->interior_valid = false;
    if (blocking) LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_download(lbm_gpu_aa_level* level, int32_t buffer, uint64_t first,
                                       uint64_t count, void* host, int32_t blocking) {
    const char* who = "lbm_gpu_aa_download";
    if (int rc = use_level(level, who)) return rc;
    void* src = nullptr;
    size_t bytes = 0;
    if (int rc = locate(level, buffer, first, count, &src, &bytes, who)) return rc;
    if (bytes == 0) return LBM_OK;
    if (!host) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: host is null", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, level->stream));
    if (blocking) LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_macro(lbm_gpu_aa_level* level, const lbm_params* params,
                                    int32_t parity, uint64_t patch_begin, uint64_t patch_end) {
    return run_phase(level, Phase::Macro, params, parity, patch_begin, patch_end,
                     "lbm_gpu_aa_macro");
}

extern "C" int32_t lbm_gpu_aa_collide_push(lbm_gpu_aa_level* level, const lbm_params* params,
                                           int32_t parity, uint64_t patch_begin,
                                           uint64_t patch_end) {
    return run_phase(level, Phase::CollidePush, params, parity, patch_begin, patch_end,
                     "lbm_gpu_aa_collide_push");
}

extern "C" int32_t lbm_gpu_aa_sync(lbm_gpu_aa_level* level) {
    if (int rc = use_level(level, "lbm_gpu_aa_sync")) return rc;
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_timer_start(lbm_gpu_aa_level* level) {
    if (int rc = use_level(level, "lbm_gpu_aa_timer_start")) return rc;
    LBM_CUDA_CHECK(cudaEventRecord(level->ev_start, level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_timer_stop(lbm_gpu_aa_level* level, double* out_seconds) {
    if (int rc = use_level(level, "lbm_gpu_aa_timer_stop")) return rc;
    if (!out_seconds) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_aa_timer_stop: null argument");
    }
    LBM_CUDA_CHECK(cudaEventRecord(level->ev_stop, level->stream));
    LBM_CUDA_CHECK(cudaEventSynchronize(level->ev_stop));
    float ms = 0.0f;
    LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, level->ev_start, level->ev_stop));
    *out_seconds = (double)ms * 1e-3;
    return LBM_OK;
}

// ------------------------------------------------------------------------- patch lists

extern "C" int32_t lbm_gpu_aa_patch_list_create(lbm_gpu_aa_level* level, const uint64_t* patches,
                                                uint64_t count, int32_t* out_list) {
    const char* who = "lbm_gpu_aa_patch_list_create";
    if (int rc = use_level(level, who)) return rc;
    if (!out_list || (count > 0 && !patches)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_list = -1;
    for (uint64_t i = 0; i < count; ++i) {
        if (patches[i] >= level->n_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: entry %llu is patch %llu, outside 0..%llu",
                                  who, (unsigned long long)i, (unsigned long long)patches[i],
                                  (unsigned long long)level->n_patches);
        }
    }
    AaPatchList pl;
    pl.live = true;
    pl.count = count;
    const size_t bytes = (size_t)(count > 0 ? count : 1) * sizeof(uint64_t);
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pl.dev), bytes));
    if (count > 0) {
        const cudaError_t e = cudaMemcpy(pl.dev, patches, bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            cudaFree(pl.dev);
            return lbm::cuda_fail(e, who);
        }
    }
    size_t id = 0;
    while (id < level->lists.size() && level->lists[id].live) ++id;
    if (id == level->lists.size()) {
        level->lists.push_back(pl);
    } else {
        level->lists[id] = pl;
    }
    *out_list = (int32_t)id;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_patch_list_destroy(lbm_gpu_aa_level* level, int32_t list) {
    const char* who = "lbm_gpu_aa_patch_list_destroy";
    if (int rc = use_level(level, who)) return rc;
    AaPatchList* pl = list_of(level, list, who);
    if (!pl) return LBM_ERR_INVALID_ARG;
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    const cudaError_t e = cudaFree(pl->dev);
    *pl = AaPatchList();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_macro_list(lbm_gpu_aa_level* level, const lbm_params* params,
                                         int32_t parity, int32_t list) {
    return run_phase_list(level, Phase::Macro, params, parity, list, "lbm_gpu_aa_macro_list");
}

extern "C" int32_t lbm_gpu_aa_collide_push_list(lbm_gpu_aa_level* level, const lbm_params* params,
                                                int32_t parity, int32_t list) {
    return run_phase_list(level, Phase::CollidePush, params, parity, list,
                          "lbm_gpu_aa_collide_push_list");
}

// ----------------------------------------------------------------------- exchange links

extern "C" int32_t lbm_gpu_aa_link_create(lbm_gpu_aa_level* level, int32_t dir, int32_t buffer,
                                          const uint64_t* index, uint64_t count,
                                          int32_t* out_link) {
    const char* who = "lbm_gpu_aa_link_create";
    if (int rc = use_level(level, who)) return rc;
    if (!out_link || (count > 0 && !index)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_link = -1;
    if (dir != LBM_LINK_SEND && dir != LBM_LINK_RECV) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown direction %d", who, dir);
    }
    const bool is_f = buffer == LBM_BUF_F_SRC;
    if (!is_f && buffer != LBM_BUF_M) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: a link of a one-buffer level is over M or F (LBM_BUF_F_SRC), "
                              "not buffer %d",
                              who, buffer);
    }
    const uint64_t limit =
        (uint64_t)level->n_patches * (is_f ? lbm::F_PER_PATCH : lbm::M_PER_PATCH);
    for (uint64_t i = 0; i < count; ++i) {
        if (index[i] >= limit) {
            return lbm::set_error(LBM_ERR_INVALID_ARG,
                                  "%s: entry %llu is element %llu, outside 0..%llu", who,
                                  (unsigned long long)i, (unsigned long long)index[i],
                                  (unsigned long long)limit);
        }
    }
    AaLink ln;
    ln.live = true;
    ln.dir = dir;
    ln.is_f = is_f;
    ln.count = count;
    const size_t bytes = (size_t)(count > 0 ? count : 1) * sizeof(uint64_t);
    cudaError_t e = cudaStreamCreate(&ln.stream);
    for (cudaEvent_t* ev : {&ln.ev_packed, &ln.ev_copy_begin, &ln.ev_copy_end, &ln.ev_wait_begin,
                            &ln.ev_wait_end, &ln.ev_unpacked}) {
        if (e == cudaSuccess) e = cudaEventCreate(ev);
    }
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&ln.index), bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&ln.stage), bytes);
    if (e == cudaSuccess) {
        e = cudaHostAlloc(reinterpret_cast<void**>(&ln.host), bytes, cudaHostAllocDefault);
    }
    if (e == cudaSuccess) e = cudaMemset(ln.stage, 0, bytes);
    if (e == cudaSuccess && count > 0) {
        e = cudaMemcpy(ln.index, index, bytes, cudaMemcpyHostToDevice);
    }
    if (e != cudaSuccess) {
        const int rc = lbm::cuda_fail(e, who);
        release_link(ln);
        return rc;
    }
    std::memset(ln.host, 0, bytes);
    size_t id = 0;
    while (id < level->links.size() && level->links[id].live) ++id;
    if (id == level->links.size()) {
        level->links.push_back(ln);
    } else {
        level->links[id] = ln;
    }
    *out_link = (int32_t)id;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_link_destroy(lbm_gpu_aa_level* level, int32_t link) {
    const char* who = "lbm_gpu_aa_link_destroy";
    if (int rc = use_level(level, who)) return rc;
    AaLink* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    const cudaError_t e = release_link(*ln);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_link_host(lbm_gpu_aa_level* level, int32_t link, void** out_host,
                                        uint64_t* out_count) {
    const char* who = "lbm_gpu_aa_link_host";
    if (!level || !out_host || !out_count) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    const AaLink* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    *out_host = ln->host;
    *out_count = ln->count;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_link_send(lbm_gpu_aa_level* level, int32_t link) {
    const char* who = "lbm_gpu_aa_link_send";
    if (int rc = use_level(level, who)) return rc;
    AaLink* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    if (ln->dir != LBM_LINK_SEND) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: link %d receives", who, link);
    }
    const uint64_t* src = ln->is_f ? static_cast<const uint64_t*>(level->f)
                                   : reinterpret_cast<const uint64_t*>(level->m);
    if (ln->copy_queued) LBM_CUDA_CHECK(cudaStreamWaitEvent(level->stream, ln->ev_copy_end, 0));
    if (ln->count > 0) {
        const uint32_t blocks = (uint32_t)((ln->count + COPY_BLOCK - 1) / COPY_BLOCK);
        aa_gather_kernel<<<blocks, COPY_BLOCK, 0, level->stream>>>(src, ln->index, ln->stage,
                                                                    ln->count);
        LBM_CUDA_CHECK(cudaGetLastError());
    }
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_packed, level->stream));
    LBM_CUDA_CHECK(cudaStreamWaitEvent(ln->stream, ln->ev_packed, 0));
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_copy_begin, ln->stream));
    if (ln->count > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(ln->host, ln->stage, (size_t)ln->count * sizeof(uint64_t),
                                       cudaMemcpyDeviceToHost, ln->stream));
    }
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_copy_end, ln->stream));
    ln->copy_queued = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_link_upload(lbm_gpu_aa_level* level, int32_t link) {
    const char* who = "lbm_gpu_aa_link_upload";
    if (int rc = use_level(level, who)) return rc;
    AaLink* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    if (ln->dir != LBM_LINK_RECV) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: link %d sends", who, link);
    }
    if (ln->upload_pending) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the previous upload of link %d has not been unpacked", who,
                              link);
    }
    if (ln->unpack_queued) LBM_CUDA_CHECK(cudaStreamWaitEvent(ln->stream, ln->ev_unpacked, 0));
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_copy_begin, ln->stream));
    if (ln->count > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(ln->stage, ln->host, (size_t)ln->count * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, ln->stream));
    }
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_copy_end, ln->stream));
    ln->copy_queued = true;
    ln->upload_pending = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_link_unpack(lbm_gpu_aa_level* level, int32_t link) {
    const char* who = "lbm_gpu_aa_link_unpack";
    if (int rc = use_level(level, who)) return rc;
    AaLink* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    if (ln->dir != LBM_LINK_RECV) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: link %d sends", who, link);
    }
    if (!ln->upload_pending) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: link %d has no upload to unpack", who,
                              link);
    }
    uint64_t* dst = ln->is_f ? static_cast<uint64_t*>(level->f)
                             : reinterpret_cast<uint64_t*>(level->m);
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_wait_begin, level->stream));
    LBM_CUDA_CHECK(cudaStreamWaitEvent(level->stream, ln->ev_copy_end, 0));
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_wait_end, level->stream));
    if (ln->count > 0) {
        const uint32_t blocks = (uint32_t)((ln->count + COPY_BLOCK - 1) / COPY_BLOCK);
        aa_scatter_kernel<<<blocks, COPY_BLOCK, 0, level->stream>>>(dst, ln->index, ln->stage,
                                                                     ln->count);
        LBM_CUDA_CHECK(cudaGetLastError());
    }
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_unpacked, level->stream));
    ln->upload_pending = false;
    ln->unpack_queued = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_link_wait(lbm_gpu_aa_level* level, int32_t link) {
    const char* who = "lbm_gpu_aa_link_wait";
    if (int rc = use_level(level, who)) return rc;
    const AaLink* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    if (ln->copy_queued) LBM_CUDA_CHECK(cudaEventSynchronize(ln->ev_copy_end));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_link_times(lbm_gpu_aa_level* level, int32_t link,
                                         double* out_copy_seconds,
                                         double* out_stream_wait_seconds) {
    const char* who = "lbm_gpu_aa_link_times";
    if (int rc = use_level(level, who)) return rc;
    if (!out_copy_seconds || !out_stream_wait_seconds) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    const AaLink* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    *out_copy_seconds = 0.0;
    *out_stream_wait_seconds = 0.0;
    float ms = 0.0f;
    if (ln->copy_queued) {
        LBM_CUDA_CHECK(cudaEventSynchronize(ln->ev_copy_end));
        LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, ln->ev_copy_begin, ln->ev_copy_end));
        *out_copy_seconds = (double)ms * 1e-3;
    }
    if (ln->unpack_queued) {
        LBM_CUDA_CHECK(cudaEventSynchronize(ln->ev_wait_end));
        LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, ln->ev_wait_begin, ln->ev_wait_end));
        *out_stream_wait_seconds = (double)ms * 1e-3;
    }
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_mark(lbm_gpu_aa_level* level, int32_t mark) {
    const char* who = "lbm_gpu_aa_mark";
    if (int rc = use_level(level, who)) return rc;
    if (mark < 0 || mark >= LBM_GPU_MARKS) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: mark %d outside 0..%d", who, mark,
                              (int)LBM_GPU_MARKS);
    }
    LBM_CUDA_CHECK(cudaEventRecord(level->marks[mark], level->stream));
    level->mark_set[mark] = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_mark_elapsed(lbm_gpu_aa_level* level, int32_t from, int32_t to,
                                           double* out_seconds) {
    const char* who = "lbm_gpu_aa_mark_elapsed";
    if (int rc = use_level(level, who)) return rc;
    if (!out_seconds) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    for (int32_t m : {from, to}) {
        if (m < 0 || m >= LBM_GPU_MARKS || !level->mark_set[m]) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: mark %d has not been set", who, m);
        }
    }
    LBM_CUDA_CHECK(cudaEventSynchronize(level->marks[from]));
    LBM_CUDA_CHECK(cudaEventSynchronize(level->marks[to]));
    float ms = 0.0f;
    LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, level->marks[from], level->marks[to]));
    *out_seconds = (double)ms * 1e-3;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_flush(lbm_gpu_aa_level* level) {
    const char* who = "lbm_gpu_aa_flush";
    if (int rc = use_level(level, who)) return rc;
    cudaError_t e = cudaStreamQuery(level->stream);
    if (e != cudaSuccess && e != cudaErrorNotReady) return lbm::cuda_fail(e, who);
    for (const AaLink& ln : level->links) {
        if (!ln.live) continue;
        e = cudaStreamQuery(ln.stream);
        if (e != cudaSuccess && e != cudaErrorNotReady) return lbm::cuda_fail(e, who);
    }
    return LBM_OK;
}

// ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
extern "C" int32_t lbm_gpu_aa_level_set_wall_mask(lbm_gpu_aa_level* level,
                                                  const uint64_t* host_mask) {
    const char* who = "lbm_gpu_aa_level_set_wall_mask";
    if (int rc = use_level(level, who)) return rc;
    if (!host_mask) {
        if (level->wall_mask) {
            LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
            LBM_CUDA_CHECK(cudaFree(level->wall_mask));
            level->wall_mask = nullptr;
        }
        return LBM_OK;
    }
    const size_t bytes = (size_t)level->n_patches * sizeof(uint64_t);
    if (!level->wall_mask) {
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&level->wall_mask), bytes));
    }
    LBM_CUDA_CHECK(cudaMemcpyAsync(level->wall_mask, host_mask, bytes, cudaMemcpyHostToDevice,
                                   level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_aa_level_get_view(lbm_gpu_aa_level* level,
                                             lbm_gpu_level_view* out_view) {
    if (!level || !out_view) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_aa_level_get_view: null argument");
    }
    lbm_gpu_level_view v{};
    v.f_src = level->f;
    v.f_dst = level->f;
    v.m = level->m;
    v.flags = level->flags;
    v.nbr = level->nbr;
    v.wall_u = level->wall_u;
    v.range_flags = level->range_flags;
    v.stream = (void*)level->stream;
    v.n_patches = level->n_patches;
    v.n_wall = level->n_wall;
    v.device = level->device;
    v.reserved = 0;
    v.origin = level->origin;
    *out_view = v;
    return LBM_OK;
}
// ==================== wall nodes: end

// ==================== body force: begin (docs/spec/force.md 2.4)
extern "C" int32_t lbm_gpu_aa_level_set_origin(lbm_gpu_aa_level* level, const int32_t* host_origin) {
    const char* who = "lbm_gpu_aa_level_set_origin";
    if (int rc = use_level(level, who)) return rc;
    if (!host_origin) {
        if (level->origin) {
            LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
            LBM_CUDA_CHECK(cudaFree(level->origin));
            level->origin = nullptr;
        }
        return LBM_OK;
    }
    const size_t bytes = (size_t)level->n_patches * 3 * sizeof(int32_t);
    if (!level->origin) {
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&level->origin), bytes));
    }
    LBM_CUDA_CHECK(cudaMemcpyAsync(level->origin, host_origin, bytes, cudaMemcpyHostToDevice,
                                   level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}
// ==================== body force: end

