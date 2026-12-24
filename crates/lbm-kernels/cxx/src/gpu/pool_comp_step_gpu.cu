// GPU entry points of the compressible multi-level step on the slots of a node pool
// (docs/spec/amr_pool.md section 14). One block of 64 threads per patch, one cell each, the
// element functions of lbm/pool_comp_step.h. Work is queued on the tree's stream;
// lbm_pool_tree_gpu_step_sync waits. Problems and fallback cells go into a device counter
// (integer sums, so any order).
#include <cuda_runtime.h>

#include "cuda_util.h"
#include "lbm/comp_check.h"
#include "lbm/pool_comp_step.h"
#include "lbm_pool_comp_step.h"
#include "pool_tree_gpu_internal.h"

namespace {

constexpr uint64_t kMaxBlocks = 1u << 16;
constexpr unsigned long long kBad = 1ull << 40;

using Parts = lbm::pool_tree_gpu::Parts;

unsigned blocks_for(uint64_t n) { return (unsigned)(n < kMaxBlocks ? n : kMaxBlocks); }

__device__ __forceinline__ void add(uint64_t* counter, unsigned long long v) {
    if (v) atomicAdd(reinterpret_cast<unsigned long long*>(counter), v);
}

// Sum over the 64 threads of a block (cell counts of one patch).
__device__ __forceinline__ uint32_t block_sum(uint32_t* sh, uint32_t v) {
    const unsigned c = threadIdx.x;
    sh[c] = v;
    __syncthreads();
    for (unsigned s = lbm::PATCH_CELLS / 2; s > 0; s >>= 1) {
        if (c < s) sh[c] += sh[c + s];
        __syncthreads();
    }
    const uint32_t r = sh[0];
    __syncthreads();
    return r;
}

// One kernel per pass P (LBM_POOL_COMP_*): in one kernel for all of them every pass would hold the
// registers of the collision (docs/spec/load_queue.md Q-D15).
template <int L, int P, class S>
__global__ void pass_kernel(lbm_pool_comp_fields f, lbm::comp::View v, S st, lbm_comp_params prm,
                            lbm_comp_params no_entropy, int arg, int parity,
                            const uint64_t* slots, uint64_t begin, uint64_t n,
                            uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        // no list: the slots [begin, begin + n) themselves (fields of no tree, 14.40)
        const uint64_t s = slots ? slots[begin + e] : begin + e;
        if (s >= f.n_slots) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        lbm::pool::comp_pass_at<L>(f, v, st, prm, no_entropy, P, arg, parity, (size_t)s, c);
    }
}

// The collision pass: Sutherland's viscosity of the cells of the patch and beside it once, in
// the shared memory of the block (docs/spec/load_queue.md Q-D20).
template <int L, class S>
__global__ void collide_kernel(lbm_pool_comp_fields f, lbm::comp::View v, S st,
                               lbm_comp_params prm, lbm_comp_params no_entropy, int arg,
                               int parity, const uint64_t* slots, uint64_t begin, uint64_t n,
                               uint64_t* counter) {
    using lbm::comp::MuOfPatch;
    __shared__ double mu[MuOfPatch::CELLS];
    const unsigned c = threadIdx.x;
    const bool table = MuOfPatch::needed(prm);
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t s = slots ? slots[begin + e] : begin + e;
        if (s >= f.n_slots) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        if (f.slot_role[s] == LBM_POOL_SLOT_AWAY) continue;
        if (table) {
            mu[c] = lbm::comp::mu_at(v, prm, lbm::comp::CellRef{(lbm::patch_t)s, c});
            for (int k = (int)c; k < MuOfPatch::SHELL; k += (int)lbm::PATCH_CELLS) {
                int axis, dir;
                const uint32_t at = MuOfPatch::under(k, axis, dir);
                const lbm::comp::CellRef r =
                    lbm::comp::along(v, lbm::comp::CellRef{(lbm::patch_t)s, at}, axis, dir);
                // a cell that reads it has the patch
                if ((uint64_t)r.p < f.n_slots) {
                    mu[lbm::PATCH_CELLS + k] = lbm::comp::mu_at(v, prm, r);
                }
            }
        }
        __syncthreads();
        lbm::pool::comp_pass_at<L>(f, v, st, prm, no_entropy, LBM_POOL_COMP_COLLIDE, arg, parity,
                                   (size_t)s, c, MuOfPatch{mu});
        __syncthreads();
    }
}

template <class S>
__global__ void prolong_kernel(lbm_pool_comp_fields f, S st, lbm_comp_params fine,
                               lbm_comp_params coarse, int par,
                               const uint64_t* slots, const uint64_t* nodes, const int64_t* src,
                               uint64_t begin, uint64_t n, uint64_t* counter) {
    __shared__ uint32_t sh[lbm::PATCH_CELLS];
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const int64_t dst = (int64_t)slots[begin + e];
        const int64_t s = src[e];
        uint32_t fb = 0;
        const bool ok = lbm::pool::comp_prolong_ok(f, dst, s);
        if (ok) {
            const uint8_t oct = (uint8_t)(nodes[begin + e] % lbm::pool::CHILDREN);
            fb = lbm::pool::comp_prolong_at(f, f.nbr, st, fine, coarse, par, dst, s, oct, c) ? 0u
                                                                                           : 1u;
        }
        const uint32_t sum = block_sum(sh, fb);
        if (c == 0) add(counter, (unsigned long long)sum + (ok ? 0ull : kBad));
    }
}

template <class S>
__global__ void restrict_kernel(lbm_pool_comp_fields f, S st, lbm_comp_params fine,
                                lbm_comp_params coarse, int fpar, int cpar, const uint64_t* slots,
                                const int64_t* children, uint64_t begin, uint64_t n,
                                uint32_t n_child, uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const int64_t dst = (int64_t)slots[begin + e];
        const int64_t* kids = children + e * lbm::pool::CHILDREN;
        if (!lbm::pool::comp_restrict_ok(f, dst, kids)) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        lbm::pool::comp_restrict_at(f, st, fine, coarse, fpar, cpar, dst, kids, n_child, c);
    }
}

template <class S>
__global__ void reflux_kernel(lbm_pool_tree_view t, lbm_pool_comp_fields f, S st, int pass,
                              int arg, int cpar, int fpar, bool energy, const uint64_t* nodes,
                              const uint64_t* at, uint64_t begin, uint64_t n, uint64_t n_at,
                              double* acc, int64_t* eacc, uint32_t n_child, uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t k = blockIdx.x; k < n_at; k += gridDim.x) {
        const uint64_t e = at ? at[k] : k;
        if (e >= n) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        const lbm::pool::CompInterface it = lbm::pool::comp_interface_of(t, f, nodes[begin + e]);
        if (!it.valid) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        double* a = acc + e * (uint64_t)lbm::REFLUX_K * lbm::PATCH_CELLS;
        int64_t* ea = eacc + e * (uint64_t)LBM_POOL_COMP_EACC * lbm::PATCH_CELLS;
        lbm::pool::comp_reflux_at(f, f.nbr, st, pass, arg, cpar, fpar, energy, it, a, ea, n_child,
                                  c);
    }
}

template <class S>
__global__ void moved_fine_kernel(lbm_pool_comp_fields f, S st, int sub, int fpar, bool energy,
                                  const lbm_pool_moved_iface* ifaces, uint64_t n, double* acc,
                                  int64_t* eacc, uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        if (!lbm::pool::comp_moved_ok(f, ifaces[e])) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        double* a = acc + e * 4u * (uint64_t)lbm::PATCH_CELLS;
        int64_t* ea = eacc + e * (uint64_t)lbm::PATCH_CELLS;
        lbm::pool::comp_moved_fine_at(f, f.nbr, st, sub, fpar, energy, ifaces[e], a, ea, c);
    }
}

template <class S>
__global__ void moved_coarse_kernel(lbm_pool_comp_fields f, S st, int cpar, bool energy,
                                    const int64_t* slots, uint64_t n, double* acc, int64_t* eacc,
                                    uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        if (!lbm::pool::comp_slot_ok(f, slots[e])) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        double* a = acc + e * 4u * (uint64_t)lbm::PATCH_CELLS;
        int64_t* ea = eacc + e * (uint64_t)lbm::PATCH_CELLS;
        lbm::pool::comp_moved_coarse_at(f, f.nbr, st, cpar, energy, (size_t)slots[e], a, ea, c);
    }
}

// Eight threads a patch (COVER_CELLS), one block for eight patches.
template <class S>
__global__ void cover_make_kernel(lbm_pool_comp_fields f, S st, lbm_comp_params fine,
                                  lbm_comp_params coarse, int fpar,
                                  const lbm_pool_cover_place* places, uint64_t n, uint32_t n_child,
                                  lbm_pool_cover_rows rows, uint64_t* counter) {
    constexpr unsigned kAt = lbm::PATCH_CELLS / lbm::pool::COVER_CELLS;
    const int k = (int)(threadIdx.x % lbm::pool::COVER_CELLS);
    const unsigned of = threadIdx.x / lbm::pool::COVER_CELLS;
    for (uint64_t b = blockIdx.x; b * kAt < n; b += gridDim.x) {
        const uint64_t e = b * kAt + of;
        if (e >= n) continue;
        if (!lbm::pool::comp_slot_ok(f, places[e].from)) {
            if (k == 0) add(counter, kBad);
            continue;
        }
        lbm::pool::comp_cover_make_at(f, st, fine, coarse, fpar, places[e].from, n_child, rows,
                                      (size_t)e, k);
    }
}

template <class S>
__global__ void move_kernel(lbm_pool_tree_view t, lbm_pool_comp_fields f,
                            const lbm::nbr_t* nbr_old, S st, lbm_comp_params self,
                            lbm_comp_params coarse, lbm_comp_params finer, uint32_t n_child,
                            const uint64_t* list,
                            uint64_t begin, uint64_t n, uint64_t* counter) {
    __shared__ uint32_t sh[lbm::PATCH_CELLS];
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t i = begin + e;
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, list ? list[i] : i, f.n_slots);
        const bool ok = lbm::pool::comp_move_ok(f, m);
        uint32_t fb = 0;
        if (ok) {
            fb = lbm::pool::comp_move_cell(f, nbr_old, st, self, coarse, finer, n_child, m, c) ? 0u
                                                                                             : 1u;
        }
        const uint32_t sum = block_sum(sh, fb);
        if (c == 0) add(counter, (unsigned long long)sum + (ok ? 0ull : kBad));
    }
}

// Each thread computes its block's correction from the cells before any is applied (eight
// threads of a block give the same value), then the block waits and every cell takes its own.
template <class S>
__global__ void conserve_kernel(lbm_pool_tree_view t, lbm_pool_comp_fields f, S st,
                                lbm_comp_params fine, lbm_comp_params coarse,
                                const uint64_t* list, uint64_t begin, uint64_t n,
                                uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t i = begin + e;
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, list ? list[i] : i, f.n_slots);
        const bool ok = lbm::pool::comp_move_ok(f, m);
        lbm::pool::CompBlockFix x{0.0, {0.0, 0.0, 0.0}, false};
        if (ok) x = lbm::pool::comp_conserve_block(f, st, fine, coarse, m, lbm::pool::comp_conserve_block_of(c));
        __syncthreads();
        if (ok) lbm::pool::comp_conserve_apply(f, st, fine, m, x, c);
        if (!ok && c == 0) add(counter, kBad);
        __syncthreads();
    }
}

// ------------------------------------------------------------------------- checks

// The parameters of one level: lbm_comp.h checks (the integer path, 14.18, included).
int check_comp(const lbm_comp_params* p, const char* who) {
    return lbm::comp::check_params(p, who);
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

// With AA a ghost rebuild and the children of a covered cell are always at parity 0 (14.16).
int check_even(const lbm_pool_comp_fields* f, int32_t p, const char* who) {
    if (lbm::pool::comp_aa(*f) && p != 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: AA fine level at parity %d", who, p);
    }
    return LBM_OK;
}

// One pass on `stream` over slots[begin, begin + n), or the slots [begin, begin + n) themselves
// without a list.
template <int L, class S>
void launch_pass(cudaStream_t stream, const uint64_t* slots, const lbm_pool_comp_fields& g,
                 const S& st, const lbm_comp_params& prm, int pass, int arg, int parity,
                 uint64_t begin, uint64_t n, uint64_t* counter) {
    const lbm::comp::View v = lbm::pool::comp_view(g, g.nbr, parity);
    lbm_comp_params no_entropy = prm;
    no_entropy.flags &= ~LBM_COMP_ENTROPY;
    no_entropy.reserved = 1; // comp::sa_hold: nu~ stays where the entropy step is left out
    switch (pass) {
    case LBM_POOL_COMP_MACRO:
        pass_kernel<L, LBM_POOL_COMP_MACRO><<<blocks_for(n), lbm::PATCH_CELLS, 0, stream>>>(
            g, v, st, prm, no_entropy, arg, parity, slots, begin, n, counter);
        break;
    case LBM_POOL_COMP_COLLIDE:
        collide_kernel<L><<<blocks_for(n), lbm::PATCH_CELLS, 0, stream>>>(
            g, v, st, prm, no_entropy, arg, parity, slots, begin, n, counter);
        break;
    case LBM_POOL_COMP_FLUX:
        pass_kernel<L, LBM_POOL_COMP_FLUX><<<blocks_for(n), lbm::PATCH_CELLS, 0, stream>>>(
            g, v, st, prm, no_entropy, arg, parity, slots, begin, n, counter);
        break;
    case LBM_POOL_COMP_ENERGY:
        pass_kernel<L, LBM_POOL_COMP_ENERGY><<<blocks_for(n), lbm::PATCH_CELLS, 0, stream>>>(
            g, v, st, prm, no_entropy, arg, parity, slots, begin, n, counter);
        break;
    default: // LBM_POOL_COMP_COPY
        pass_kernel<L, LBM_POOL_COMP_COPY><<<blocks_for(n), lbm::PATCH_CELLS, 0, stream>>>(
            g, v, st, prm, no_entropy, arg, parity, slots, begin, n, counter);
        break;
    }
}

template <class S>
void launch_pass_layout(cudaStream_t stream, const uint64_t* slots,
                        const lbm_pool_comp_fields& g, const S& st, const lbm_comp_params& prm,
                        int pass, int arg, int parity, uint64_t begin, uint64_t n,
                        uint64_t* counter) {
    switch (lbm::pool::comp_layout(g, parity)) {
    case lbm::comp::LAYOUT_AA_EVEN:
        launch_pass<lbm::comp::LAYOUT_AA_EVEN>(stream, slots, g, st, prm, pass, arg, parity, begin,
                                               n, counter);
        break;
    case lbm::comp::LAYOUT_AA_ODD:
        launch_pass<lbm::comp::LAYOUT_AA_ODD>(stream, slots, g, st, prm, pass, arg, parity, begin,
                                              n, counter);
        break;
    default:
        launch_pass<lbm::comp::LAYOUT_TWO>(stream, slots, g, st, prm, pass, arg, parity, begin, n,
                                           counter);
        break;
    }
}

// The pass of any storage.
void launch_pass_storage(cudaStream_t stream, const uint64_t* slots,
                         const lbm_pool_comp_fields& g, const lbm_comp_params& prm, int pass,
                         int arg, int parity, uint64_t begin, uint64_t n, uint64_t* counter) {
    if (prm.storage == LBM_STORAGE_INT64) {
        launch_pass_layout(stream, slots, g, lbm::pool::CompIntSlots{}, prm, pass, arg, parity,
                           begin, n, counter);
    } else if (prm.storage == LBM_STORAGE_FX64) {
        launch_pass_layout(stream, slots, g, lbm::StorageFx64(prm.frac), prm, pass, arg, parity,
                           begin, n, counter);
    } else {
        launch_pass_layout(stream, slots, g, lbm::StorageFp64{}, prm, pass, arg, parity, begin, n,
                           counter);
    }
}

// The tree's parts, the fields with the tree's neighbour table, and the list span.
int prepare(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f, uint64_t begin, uint64_t n,
            uint64_t* counter, Parts& p, lbm_pool_comp_fields& out, const char* who) {
    if (!f || !counter) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = lbm::pool_tree_gpu::parts(t, &p, who)) return rc;
    // F[1] null: one buffer in the AA pattern (14.16)
    if (!f->f[0] || !f->m || !f->a || !f->e || !f->r || !f->flux || !f->flags || !f->slot_role) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (f->f[0] == f->f[1]) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: F0 and F1 are the same buffer", who);
    }
    const uint64_t rows = p.table_len[LBM_POOL_TABLE_NBR] / lbm::NBR;
    if (f->n_slots > rows) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots of fields, %llu table rows", who,
                              (unsigned long long)f->n_slots, (unsigned long long)rows);
    }
    const uint64_t len = p.v.n_nodes;
    if (begin > len || n > len - begin) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: [%llu, +%llu) outside %llu entries", who,
                              (unsigned long long)begin, (unsigned long long)n,
                              (unsigned long long)len);
    }
    if (p.table_len[LBM_POOL_TABLE_ORIGIN] * 2 < f->n_slots * 3) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots of fields, origins for %llu",
                              who, (unsigned long long)f->n_slots,
                              (unsigned long long)(p.table_len[LBM_POOL_TABLE_ORIGIN] * 2 / 3));
    }
    out = *f;
    out.nbr = p.tables[LBM_POOL_TABLE_NBR];
    // the slot origins of the tree (docs/spec/force.md 2.4)
    out.origin = reinterpret_cast<const int32_t*>(p.tables[LBM_POOL_TABLE_ORIGIN]);
    return LBM_OK;
}

int launched(const char* who) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_tree_gpu_comp_pass(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                               int32_t pass, int32_t arg, int32_t parity,
                                               uint64_t begin, uint64_t n,
                                               const lbm_comp_params* params, uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_comp_pass";
    Parts p{};
    lbm_pool_comp_fields g{};
    if (int rc = prepare(t, f, begin, n, counter, p, g, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    if (pass < LBM_POOL_COMP_MACRO || pass > LBM_POOL_COMP_COPY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d", who, pass);
    }
    if (pass == LBM_POOL_COMP_COPY && lbm::pool::comp_aa(g)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no copy pass with AA (regrid at even steps)", who);
    }
    if (int rc = check_comp(params, who)) return rc;
    if (int rc = check_origin(&g, params, who)) return rc;
    if (n == 0) return LBM_OK;
    if ((pass == LBM_POOL_COMP_FLUX || pass == LBM_POOL_COMP_ENERGY) && !lbm::comp::dual(*params)) {
        return LBM_OK;
    }
    launch_pass_storage(p.stream, p.lists[LBM_POOL_LIST_PATCH_SLOTS], g, *params, pass, arg,
                        parity, begin, n, counter);
    return launched(who);
}

// ------------------------------------------------------------- fields of no tree (14.40)

extern "C" int32_t lbm_pool_gpu_stream_new(int32_t device, void** out_stream) {
    if (!out_stream) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_pool_gpu_stream_new: null");
    *out_stream = nullptr;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    cudaStream_t s = nullptr;
    LBM_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    *out_stream = (void*)s;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_stream_free(int32_t device, void* stream) {
    if (!stream) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaStreamDestroy((cudaStream_t)stream));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_stream_sync(int32_t device, void* stream) {
    if (!stream) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_pool_gpu_stream_sync: null");
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)stream));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_event_new(int32_t device, void** out_event) {
    if (!out_event) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_pool_gpu_event_new: null");
    *out_event = nullptr;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    cudaEvent_t e = nullptr;
    // a thread that waits sleeps: the passes of a CPU device need the cores
    LBM_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventBlockingSync | cudaEventDisableTiming));
    *out_event = (void*)e;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_event_free(int32_t device, void* event) {
    if (!event) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_event_record(int32_t device, void* event, void* stream) {
    if (!event || !stream) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_pool_gpu_event_record: null");
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_event_sync(int32_t device, void* event) {
    if (!event) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_pool_gpu_event_sync: null");
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_host_alloc(int32_t device, uint64_t bytes, void** out_ptr) {
    if (!out_ptr) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_pool_gpu_host_alloc: null");
    *out_ptr = nullptr;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    if (bytes == 0) return LBM_OK;
    LBM_CUDA_CHECK(cudaHostAlloc(out_ptr, (size_t)bytes, cudaHostAllocDefault));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_host_free(int32_t device, void* ptr) {
    if (!ptr) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaFreeHost(ptr));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_stream_copy(int32_t device, void* stream, void* dst,
                                            const void* src, uint64_t bytes, int32_t to_device) {
    const char* who = "lbm_pool_gpu_stream_copy";
    if (bytes == 0) return LBM_OK;
    if (!stream || !dst || !src) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null", who);
    LBM_CUDA_CHECK(cudaSetDevice(device));
    LBM_CUDA_CHECK(cudaMemcpyAsync(dst, src, (size_t)bytes,
                                   to_device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost,
                                   (cudaStream_t)stream));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_comp_pass_range(int32_t device, void* stream,
                                                const lbm_pool_comp_fields* f, int32_t pass,
                                                int32_t arg, int32_t parity, uint64_t begin,
                                                uint64_t n, const lbm_comp_params* params,
                                                uint64_t* counter) {
    const char* who = "lbm_pool_gpu_comp_pass_range";
    if (!f || !counter || !stream) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    // F[1] null: one buffer in the AA pattern (14.16)
    if (!f->f[0] || !f->m || !f->a || !f->e || !f->r || !f->flux || !f->flags || !f->nbr ||
        !f->slot_role) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (f->f[0] == f->f[1]) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: F0 and F1 are the same buffer", who);
    }
    if (begin > f->n_slots || n > f->n_slots - begin) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: slots [%llu, +%llu) outside %llu", who,
                              (unsigned long long)begin, (unsigned long long)n,
                              (unsigned long long)f->n_slots);
    }
    if (int rc = check_parity(parity, who)) return rc;
    if (pass < LBM_POOL_COMP_MACRO || pass > LBM_POOL_COMP_ENERGY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d", who, pass);
    }
    if (int rc = check_comp(params, who)) return rc;
    if (int rc = check_origin(f, params, who)) return rc;
    if (n == 0) return LBM_OK;
    if ((pass == LBM_POOL_COMP_FLUX || pass == LBM_POOL_COMP_ENERGY) && !lbm::comp::dual(*params)) {
        return LBM_OK;
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    launch_pass_storage((cudaStream_t)stream, nullptr, *f, *params, pass, arg, parity, begin, n,
                        counter);
    return launched(who);
}

extern "C" int32_t lbm_pool_gpu_comp_moved_fine(int32_t device, void* stream,
                                                const lbm_pool_comp_fields* f, int32_t sub,
                                                int32_t fine_parity,
                                                const lbm_pool_moved_iface* ifaces, uint64_t n,
                                                double* acc, int64_t* eacc,
                                                const lbm_comp_params* params,
                                                uint64_t* counter) {
    const char* who = "lbm_pool_gpu_comp_moved_fine";
    if (!f || !counter || !stream) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (!f->f[0] || !f->flux || !f->flags || !f->nbr || !f->slot_role) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (sub != 0 && sub != 1) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: sub step %d", who, sub);
    }
    if (int rc = check_comp(params, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!ifaces || !acc || !eacc) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list or accumulator is null", who);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    const bool energy = lbm::comp::dual(*params);
    cudaStream_t s = (cudaStream_t)stream;
    if (params->storage == LBM_STORAGE_INT64) {
        moved_fine_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::pool::CompIntSlots{}, sub, fine_parity, energy, ifaces, n, acc, eacc,
            counter);
    } else if (params->storage == LBM_STORAGE_FX64) {
        moved_fine_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::StorageFx64(params->frac), sub, fine_parity, energy, ifaces, n, acc, eacc,
            counter);
    } else {
        moved_fine_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::StorageFp64{}, sub, fine_parity, energy, ifaces, n, acc, eacc, counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_gpu_comp_moved_coarse(int32_t device, void* stream,
                                                  const lbm_pool_comp_fields* f,
                                                  int32_t coarse_parity, const int64_t* slots,
                                                  uint64_t n, double* acc, int64_t* eacc,
                                                  const lbm_comp_params* params,
                                                  uint64_t* counter) {
    const char* who = "lbm_pool_gpu_comp_moved_coarse";
    if (!f || !counter || !stream) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (!f->f[0] || !f->flux || !f->flags || !f->nbr || !f->slot_role) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (int rc = check_comp(params, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!slots || !acc || !eacc) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a list or accumulator is null", who);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    const bool energy = lbm::comp::dual(*params);
    cudaStream_t s = (cudaStream_t)stream;
    if (params->storage == LBM_STORAGE_INT64) {
        moved_coarse_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::pool::CompIntSlots{}, coarse_parity, energy, slots, n, acc, eacc, counter);
    } else if (params->storage == LBM_STORAGE_FX64) {
        moved_coarse_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::StorageFx64(params->frac), coarse_parity, energy, slots, n, acc, eacc,
            counter);
    } else {
        moved_coarse_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::StorageFp64{}, coarse_parity, energy, slots, n, acc, eacc, counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_gpu_comp_cover_make(int32_t device, void* stream,
                                                const lbm_pool_comp_fields* f, int32_t fine_parity,
                                                const lbm_pool_cover_place* places, uint64_t n,
                                                const lbm_comp_params* fine,
                                                const lbm_comp_params* coarse, uint32_t n_child,
                                                const lbm_pool_cover_rows* rows,
                                                uint64_t* counter) {
    const char* who = "lbm_pool_gpu_comp_cover_make";
    if (!f || !counter || !stream) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (!f->f[0] || !f->a || !f->e || !f->r || !f->flags) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_even(f, fine_parity, who)) return rc;
    if (int rc = check_comp(fine, who)) return rc;
    if (int rc = check_comp(coarse, who)) return rc;
    if (int rc = check_origin(f, fine, who)) return rc;
    if (int rc = check_origin(f, coarse, who)) return rc;
    if (int rc = check_levels(fine, coarse, who)) return rc;
    if (n_child == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child 0", who);
    if (n == 0) return LBM_OK;
    if (int rc = check_cover(places, rows, coarse, who)) return rc;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    cudaStream_t s = (cudaStream_t)stream;
    const uint64_t blocks = (n + 7u) / 8u;
    if (fine->storage == LBM_STORAGE_INT64) {
        cover_make_kernel<<<blocks_for(blocks), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::pool::CompIntSlots{}, *fine, *coarse, fine_parity, places, n, n_child, *rows,
            counter);
    } else if (fine->storage == LBM_STORAGE_FX64) {
        cover_make_kernel<<<blocks_for(blocks), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::StorageFx64(fine->frac), *fine, *coarse, fine_parity, places, n, n_child,
            *rows, counter);
    } else {
        cover_make_kernel<<<blocks_for(blocks), lbm::PATCH_CELLS, 0, s>>>(
            *f, lbm::StorageFp64{}, *fine, *coarse, fine_parity, places, n, n_child, *rows,
            counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_comp_prolong(lbm_pool_tree_gpu* t,
                                                  const lbm_pool_comp_fields* f,
                                                  int32_t fine_parity, uint64_t begin, uint64_t n,
                                                  uint64_t table_begin,
                                                  const lbm_comp_params* fine,
                                                  const lbm_comp_params* coarse,
                                                  uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_comp_prolong";
    Parts p{};
    lbm_pool_comp_fields g{};
    if (int rc = prepare(t, f, begin, n, counter, p, g, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_even(f, fine_parity, who)) return rc;
    if (int rc = check_comp(fine, who)) return rc;
    if (int rc = check_comp(coarse, who)) return rc;
    if (int rc = check_origin(&g, fine, who)) return rc;
    if (int rc = check_origin(&g, coarse, who)) return rc;
    const uint64_t len = p.table_len[LBM_POOL_TABLE_GHOST];
    if (table_begin > len || n > len - table_begin) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: ghost table [%llu, +%llu) outside %llu", who,
                              (unsigned long long)table_begin, (unsigned long long)n,
                              (unsigned long long)len);
    }
    if (n == 0) return LBM_OK;
    const uint64_t* slots = p.lists[LBM_POOL_LIST_PATCH_SLOTS];
    const uint64_t* nodes = p.lists[LBM_POOL_LIST_PATCHES];
    const int64_t* src = p.tables[LBM_POOL_TABLE_GHOST] + table_begin;
    if (fine->storage == LBM_STORAGE_INT64) {
        prolong_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lbm::pool::CompIntSlots{}, *fine, *coarse, fine_parity, slots, nodes, src, begin,
            n, counter);
    } else if (fine->storage == LBM_STORAGE_FX64) {
        prolong_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lbm::StorageFx64(fine->frac), *fine, *coarse, fine_parity, slots, nodes, src,
            begin, n, counter);
    } else {
        prolong_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lbm::StorageFp64{}, *fine, *coarse, fine_parity, slots, nodes, src, begin, n,
            counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_comp_restrict(lbm_pool_tree_gpu* t,
                                                   const lbm_pool_comp_fields* f,
                                                   int32_t fine_parity, int32_t coarse_parity,
                                                   uint64_t begin, uint64_t n,
                                                   uint64_t table_begin,
                                                   const lbm_comp_params* fine,
                                                   const lbm_comp_params* coarse,
                                                   uint32_t n_child, uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_comp_restrict";
    Parts p{};
    lbm_pool_comp_fields g{};
    if (int rc = prepare(t, f, begin, n, counter, p, g, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_even(f, fine_parity, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (int rc = check_comp(fine, who)) return rc;
    if (int rc = check_comp(coarse, who)) return rc;
    if (int rc = check_origin(&g, fine, who)) return rc;
    if (int rc = check_origin(&g, coarse, who)) return rc;
    if (fine->storage != coarse->storage || fine->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (n_child == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child 0", who);
    const uint64_t len = p.table_len[LBM_POOL_TABLE_COVERED] / lbm::pool::CHILDREN;
    if (table_begin > len || n > len - table_begin) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: covered table [%llu, +%llu) outside %llu",
                              who, (unsigned long long)table_begin, (unsigned long long)n,
                              (unsigned long long)len);
    }
    if (n == 0) return LBM_OK;
    const uint64_t* slots = p.lists[LBM_POOL_LIST_PATCH_SLOTS];
    const int64_t* kids = p.tables[LBM_POOL_TABLE_COVERED] + table_begin * lbm::pool::CHILDREN;
    if (fine->storage == LBM_STORAGE_INT64) {
        restrict_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lbm::pool::CompIntSlots{}, *fine, *coarse, fine_parity, coarse_parity, slots,
            kids, begin, n, n_child, counter);
    } else if (fine->storage == LBM_STORAGE_FX64) {
        restrict_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lbm::StorageFx64(fine->frac), *fine, *coarse, fine_parity, coarse_parity, slots,
            kids, begin, n, n_child, counter);
    } else {
        restrict_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lbm::StorageFp64{}, *fine, *coarse, fine_parity, coarse_parity, slots, kids, begin,
            n, n_child, counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_comp_reflux(lbm_pool_tree_gpu* t,
                                                 const lbm_pool_comp_fields* f, int32_t pass,
                                                 int32_t arg, int32_t coarse_parity,
                                                 int32_t fine_parity, uint64_t begin, uint64_t n,
                                                 const uint64_t* at, uint64_t n_at, double* acc,
                                                 int64_t* eacc,
                                                 const lbm_comp_params* params, uint32_t n_child,
                                                 uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_comp_reflux";
    Parts p{};
    lbm_pool_comp_fields g{};
    if (int rc = prepare(t, f, begin, n, counter, p, g, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (pass != LBM_POOL_REFLUX_COARSE && pass != LBM_POOL_REFLUX_FINE &&
        pass != LBM_POOL_REFLUX_APPLY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d", who, pass);
    }
    if (pass == LBM_POOL_REFLUX_FINE && arg != 0 && arg != 1) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: sub step %d", who, arg);
    }
    if (pass == LBM_POOL_REFLUX_APPLY) arg = arg != 0 ? 1 : 0;
    if (int rc = check_comp(params, who)) return rc;
    if (int rc = check_origin(&g, params, who)) return rc;
    if (n_child == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child 0", who);
    if (!at) n_at = n;
    if (n == 0 || n_at == 0) return LBM_OK;
    if (!acc || !eacc) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: accumulators are null", who);
    const bool energy = lbm::comp::dual(*params);
    const uint64_t* nodes = p.lists[LBM_POOL_LIST_REFLUX];
    if (params->storage == LBM_STORAGE_INT64) {
        reflux_kernel<<<blocks_for(n_at), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, lbm::pool::CompIntSlots{}, pass, arg, coarse_parity, fine_parity, energy,
            nodes, at, begin, n, n_at, acc, eacc, n_child, counter);
    } else if (params->storage == LBM_STORAGE_FX64) {
        reflux_kernel<<<blocks_for(n_at), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, lbm::StorageFx64(params->frac), pass, arg, coarse_parity, fine_parity, energy,
            nodes, at, begin, n, n_at, acc, eacc, n_child, counter);
    } else {
        reflux_kernel<<<blocks_for(n_at), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, lbm::StorageFp64{}, pass, arg, coarse_parity, fine_parity, energy, nodes, at,
            begin, n, n_at, acc, eacc, n_child, counter);
    }
    return launched(who);
}

namespace {

// The tree list `list` for a move pass, the span checked against the node count.
int move_list(const Parts& p, int32_t list, uint64_t begin, uint64_t n, const uint64_t** out,
              const char* who) {
    if (list < 0 || list >= lbm::pool_tree_gpu::kPartLists) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: list %d", who, list);
    }
    *out = p.lists[list];
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_tree_gpu_comp_move(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                               int32_t list, uint64_t begin, uint64_t n,
                                               const lbm_comp_params* self,
                                               const lbm_comp_params* coarse,
                                               const lbm_comp_params* finer, uint32_t n_child,
                                               uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_comp_move";
    Parts p{};
    lbm_pool_comp_fields g{};
    if (int rc = prepare(t, f, begin, n, counter, p, g, who)) return rc;
    if (int rc = check_levels(self, finer, who)) return rc;
    if (int rc = check_levels(self, coarse, who)) return rc;
    if (int rc = check_origin(&g, self, who)) return rc;
    if (int rc = check_origin(&g, coarse, who)) return rc;
    if (int rc = check_origin(&g, finer, who)) return rc;
    if (n_child == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_child 0", who);
    const uint64_t* l = nullptr;
    if (int rc = move_list(p, list, begin, n, &l, who)) return rc;
    const uint64_t rows = p.table_len[LBM_POOL_TABLE_NBR_OLD] / lbm::NBR;
    if (g.n_slots > rows) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots of fields, %llu old rows", who,
                              (unsigned long long)g.n_slots, (unsigned long long)rows);
    }
    if (n == 0) return LBM_OK;
    const lbm::nbr_t* old = reinterpret_cast<const lbm::nbr_t*>(p.tables[LBM_POOL_TABLE_NBR_OLD]);
    if (self->storage == LBM_STORAGE_INT64) {
        move_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, old, lbm::pool::CompIntSlots{}, *self, *coarse, *finer, n_child, l, begin, n,
            counter);
    } else if (self->storage == LBM_STORAGE_FX64) {
        move_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, old, lbm::StorageFx64(self->frac), *self, *coarse, *finer, n_child, l, begin,
            n, counter);
    } else {
        move_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, old, lbm::StorageFp64{}, *self, *coarse, *finer, n_child, l, begin, n,
            counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_comp_conserve(lbm_pool_tree_gpu* t,
                                                   const lbm_pool_comp_fields* f, int32_t list,
                                                   uint64_t begin, uint64_t n,
                                                   const lbm_comp_params* fine,
                                                   const lbm_comp_params* coarse,
                                                   uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_comp_conserve";
    Parts p{};
    lbm_pool_comp_fields g{};
    if (int rc = prepare(t, f, begin, n, counter, p, g, who)) return rc;
    if (int rc = check_levels(fine, coarse, who)) return rc;
    if (int rc = check_origin(&g, fine, who)) return rc;
    if (int rc = check_origin(&g, coarse, who)) return rc;
    const uint64_t* l = nullptr;
    if (int rc = move_list(p, list, begin, n, &l, who)) return rc;
    if (n == 0) return LBM_OK;
    if (fine->storage == LBM_STORAGE_INT64) {
        conserve_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, lbm::pool::CompIntSlots{}, *fine, *coarse, l, begin, n, counter);
    } else if (fine->storage == LBM_STORAGE_FX64) {
        conserve_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, lbm::StorageFx64(fine->frac), *fine, *coarse, l, begin, n, counter);
    } else {
        conserve_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, lbm::StorageFp64{}, *fine, *coarse, l, begin, n, counter);
    }
    return launched(who);
}

// ------------------------------------------------------------- the wall stages (W4, 14.21)

extern "C" int32_t lbm_pool_tree_gpu_comp_wall_view(lbm_pool_tree_gpu* t,
                                                    const lbm_pool_comp_fields* f, int32_t parity,
                                                    uint64_t n_patches, lbm_comp_view* out,
                                                    int32_t* out_device, void** out_stream) {
    const char* who = "lbm_pool_tree_gpu_comp_wall_view";
    if (!out || !out_device || !out_stream) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    Parts p{};
    lbm_pool_comp_fields g{};
    uint64_t no_counter = 0; // the view launches nothing; prepare wants a counter address
    if (int rc = prepare(t, f, 0, 0, &no_counter, p, g, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    if (!g.wall_mask) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the fields have no wall mask", who);
    }
    if (n_patches > g.n_slots) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a wall table of %llu patches, %llu slots",
                              who, (unsigned long long)n_patches, (unsigned long long)g.n_slots);
    }
    *out = lbm::pool::comp_wall_view(g, g.nbr, parity, n_patches);
    *out_device = p.device;
    *out_stream = (void*)p.stream;
    return LBM_OK;
}

// ------------------------------------------------------------- the refinement indicator (12)

extern "C" int32_t lbm_pool_tree_gpu_comp_indicator(lbm_pool_tree_gpu* t,
                                                    const lbm_pool_comp_fields* f,
                                                    const lbm_indicator_params* params,
                                                    uint64_t n_used, uint64_t n, double* lap,
                                                    uint8_t* lap_ok, lbm_indicator_out* out) {
    const char* who = "lbm_pool_tree_gpu_comp_indicator";
    if (!params || !lap || !lap_ok || (n > 0 && !out)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    Parts p{};
    lbm_pool_comp_fields g{};
    uint64_t no_counter = 0; // nothing is counted; prepare wants a counter address
    if (int rc = prepare(t, f, 0, 0, &no_counter, p, g, who)) return rc;
    if (n_used == 0 || n_used > g.n_slots || n > p.v.n_nodes) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots in use of %llu, %llu patches", who,
                              (unsigned long long)n_used, (unsigned long long)g.n_slots,
                              (unsigned long long)n);
    }
    // the indicator's kernels run on the legacy stream: the pool's passes end first
    LBM_CUDA_CHECK(cudaStreamSynchronize(p.stream));
    lbm_indicator_view v{};
    v.m = g.m;
    v.flags = g.flags;
    v.nbr = g.nbr;
    v.lap = lap;
    v.lap_ok = lap_ok;
    v.n_patches = n_used;
    v.n_macro = lbm::comp::M_COMP; // M [slots][8][64] (lbm_comp.h)
    v.reserved = 0;
    return lbm_indicator_gpu_run(p.device, &v, params, p.lists[LBM_POOL_LIST_PATCH_SLOTS], n, out);
}
