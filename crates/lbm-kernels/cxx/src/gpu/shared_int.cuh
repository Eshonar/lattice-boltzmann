// The integer phase (b) of interior patches with shared memory (LBM_KERNELS_SHARED): the 64
// threads of a patch keep in shared memory what neighbouring cells read, namely M of the
// patch, the facing layer of M of its six face neighbours and the neighbour table. The
// copies go from global memory (L2) to shared memory without registers (cp.async, LDGSTS on
// sm_80 and later) and run while each thread loads its own distribution. The gradients are
// computed from shared memory where the collision uses them. Same bits as the copy
// collide_push_cell_v<CHECK, CELLS_INTERIOR, GRAD> of step_int.h: same integers, same
// operations. Included by level_gpu.cu.
#pragma once

#include <cuda_pipeline.h>

#include "lbm/step_int.h"

namespace lbm {
namespace ik {

// 7392 bytes per patch. Every array is indexed by cell: the neighbour of cell c on side
// +-1 of axis a is cell wrap_a(c +- 4^a), where wrap_a keeps the coordinate on axis a in
// 0..3, of the patch or of the face neighbour. The face arrays hold the facing layers of the
// face neighbours at the offsets they have in those patches. Over the 16 cells of a half warp
// (one z) these indices are distinct modulo 16, so the 8-byte reads of a half warp fall in
// 16 different bank pairs whichever array each cell reads.
struct __align__(16) PatchShared {
    int64_t core[4][64]; // drho, ux, uy, uz of the patch, laid out as in the M buffer
    int64_t fx[4][64];   // column x = 0 of the +x neighbour, column x = 3 of the -x neighbour
    int64_t fy[4][64];   // row y = 0 of the +y neighbour, row y = 3 of the -y neighbour
    int64_t fz[4][32];   // plane z = 0 of the +z neighbour, plane z = 3 of the -z neighbour (as
                         // cells 0..15 and 48..63 taken modulo 32)
    nbr_t nbr[28];       // the neighbour table of the patch (27 slots)
};

// The gradients of section 5.2 at cell c of an interior patch, from shared memory: the
// central differences of gradient_axis_interior().
template <class V>
struct SharedGrad {
    const PatchShared* s;
    uint32_t c;
    // M component q of the neighbour of c on the side `plus` of axis a
    __device__ __forceinline__ int64_t nb(int a, bool plus, int q) const {
        const uint32_t sh = 2u * (uint32_t)a;
        const uint32_t coord = (c >> sh) & 3u;
        const uint32_t n = (c & ~(3u << sh)) | (((plus ? coord + 1u : coord - 1u) & 3u) << sh);
        const bool edge = plus ? coord == 3 : coord == 0;
        if (a == 2) return edge ? s->fz[q][n & 31u] : s->core[q][n];
        const int64_t* face = a == 0 ? s->fx[q] : s->fy[q];
        return (edge ? face : s->core[q])[n];
    }
    __device__ __forceinline__ V g(int i) const {
        const int a = i / 3, b = i % 3;
        return half(V(nb(a, true, 1 + b)) - V(nb(a, false, 1 + b)));
    }
    __device__ __forceinline__ V grho(int a) const {
        return half(V(nb(a, true, 0)) - V(nb(a, false, 0)));
    }
};

// The face neighbours whose M thread c copies from (start_faces()): the z and y sides are
// the same for a warp (c >> 5).
struct FacePatches {
    patch_t z, y, xm, xp;
};

__device__ __forceinline__ FacePatches face_patches(const View& v, patch_t p, uint32_t c) {
    const nbr_t* nrow = v.nbr + (size_t)p * NBR;
    const bool hi = (c >> 5) != 0;
    FacePatches r;
    r.z = nrow[NBR_SELF + (hi ? 9 : -9)];
    r.y = nrow[NBR_SELF + (hi ? 3 : -3)];
    r.xm = nrow[NBR_SELF - 1];
    r.xp = nrow[NBR_SELF + 1];
    return r;
}

// Thread c of patch p starts its copies of the neighbour table and, with `halo`, of M of
// the patch (two 16-byte copies). 16-byte copies bypass L1. The M buffer and `s` are 16-byte
// aligned.
__device__ __forceinline__ void start_core(const View& v, patch_t p, uint32_t c, bool halo,
                                           PatchShared& s) {
    const nbr_t* nrow = v.nbr + (size_t)p * NBR;
    if (c < (uint32_t)NBR) __pipeline_memcpy_async(&s.nbr[c], nrow + c, sizeof(nbr_t));
    if (halo) {
        const int64_t* mp = v.m + (size_t)p * M_PER_PATCH;
        for (uint32_t j = c; j < 128; j += 64) { // 128 copies of two cells
            const uint32_t q = j >> 5, e = (j & 31u) * 2;
            __pipeline_memcpy_async(&s.core[q][e], mp + q * PATCH_CELLS + e, 16);
        }
    }
}

// Thread c starts its copies of the facing layers (four copies; the source offsets are the
// destination offsets, see PatchShared). The 8-byte copies of the x columns meet 4-way bank
// conflicts when they write shared memory; orders with fewer conflicts measured slower
// (section 11.8 of kernel_bench.md).
__device__ __forceinline__ void start_faces(const View& v, const FacePatches& r, uint32_t c,
                                            PatchShared& s) {
    const auto row = [&](patch_t pn, uint32_t q) {
        return v.m + (size_t)pn * M_PER_PATCH + q * PATCH_CELLS;
    };
    const bool hi = (c >> 5) != 0;
    const uint32_t q = (c >> 3) & 3u;
    { // z: two cells per copy; plane 0 of +z to 0..15, plane 3 of -z (48..63) to 16..31
        const uint32_t e = (c & 7u) * 2;
        __pipeline_memcpy_async(&s.fz[q][(hi ? 0u : 16u) + e], row(r.z, q) + (hi ? 0u : 48u) + e,
                                16);
    }
    { // y: two cells per copy; row 0 of +y, row 3 of -y
        const uint32_t e = (hi ? 0u : 12u) + 16u * ((c >> 1) & 3u) + 2u * (c & 1u);
        __pipeline_memcpy_async(&s.fy[q][e], row(r.y, q) + e, 16);
    }
    { // x: one cell per copy; column 3 of -x, then column 0 of +x
        const uint32_t qx = (c >> 4) & 3u, e = 4u * (c & 15u);
        __pipeline_memcpy_async(&s.fx[qx][e + 3u], row(r.xm, qx) + e + 3u, 8);
        __pipeline_memcpy_async(&s.fx[qx][e], row(r.xp, qx) + e, 8);
    }
}

// push_dir_interior() with the neighbour table from shared memory.
template <int QD, class V>
__device__ __forceinline__ void push_shared(const View& v, const PatchShared& s, patch_t p,
                                            uint32_t c, V value) {
    if constexpr (QD == Q_REST) {
        v.f_dst[((size_t)p * Q + Q_REST) * PATCH_CELLS + c] = raw(value);
    } else {
        constexpr int cx = dir_cx(QD), cy = dir_cy(QD), cz = dir_cz(QD);
        const int x = (int)(c & 3u) + cx;
        const int y = (int)((c >> 2) & 3u) + cy;
        const int z = (int)(c >> 4) + cz;
        const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
        const uint32_t tc = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
        const patch_t pn = s.nbr[slot];
        v.f_dst[((size_t)pn * Q + QD) * PATCH_CELLS + tc] = raw(value);
    }
}

// Phase (b) of cell c of interior patch p (when `active`) with the shared memory `s` of the
// patch; every thread of the block calls it, as it holds a barrier. Returns the range bits.
template <int CHECK, int GRAD>
__device__ __forceinline__ uint32_t collide_push_shared(const View& v, const lbm_int_consts& k,
                                                        patch_t p, uint32_t c, bool active,
                                                        PatchShared& s) {
    static_assert(GRAD == GRAD_NONE || GRAD == GRAD_PLAIN || GRAD == GRAD_WALE,
                  "the shared copy reads the gradients from M");
    using V = typename ValueOf<CHECK>::type;
    constexpr bool has_grad = GRAD != GRAD_NONE;
    const bool check = CHECK != LBM_CHECK_NONE;
    const Ops o{k.s, k.w};
    uint32_t flags = 0;
    V f[Q];
    Moments<V> mo;
    Macro<V> mac;
    if (active) {
        // the rows of the face neighbours first, the own distribution while they arrive
        FacePatches fp{};
        if constexpr (has_grad) fp = face_patches(v, p, c);
        start_core(v, p, c, has_grad, s);
        load_cell(v, p, c, f);
        if constexpr (has_grad) start_faces(v, fp, c, s);
        __pipeline_commit();
        // the own moments while the copies run (doing them after the WALE viscosity instead
        // gave the same speed, section 11 of kernel_bench.md)
        mo = raw_moments(f);
        double x[3];
        mac = macro_of(k, o, mo.m0, mo.j, check, flags,
                       lbm::force::centre_at(k.force, v.origin, p, c, x));
    }
    __pipeline_wait_prior(0);
    __syncthreads();
    if (!active) return 0;
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3)
    // the cell's M row is in shared memory for its neighbours; the wall stages collide it
    if (wall_node_cell(v, p, c)) return 0;
    // ==================== wall nodes: end
    const SharedGrad<V> gp{&s, c};
    Rates rt = base_rates(k);
    if constexpr (GRAD == GRAD_WALE) {
        V g[9];
        for (int a = 0; a < 9; ++a) g[a] = gp.g(a);
        const uint32_t r4 = wale_rates(k, o, g, rt);
        if (check) flags |= r4;
    }
    V ra[3];
    collide_gp(k, rt, mo, mac, gp, has_grad, check, f, ra, flags);
    uint32_t bad = 0;
    for (int q = 0; q < Q; ++q) bad |= bad_of(f[q]);
    if (bad) flags |= RANGE_WRAPPED;
#define LBM_IK_PUSH_SHARED(QD) push_shared<QD, V>(v, s, p, c, f[QD]);
    LBM_IK_PUSH_SHARED(0) LBM_IK_PUSH_SHARED(1) LBM_IK_PUSH_SHARED(2) LBM_IK_PUSH_SHARED(3)
    LBM_IK_PUSH_SHARED(4) LBM_IK_PUSH_SHARED(5) LBM_IK_PUSH_SHARED(6) LBM_IK_PUSH_SHARED(7)
    LBM_IK_PUSH_SHARED(8) LBM_IK_PUSH_SHARED(9) LBM_IK_PUSH_SHARED(10) LBM_IK_PUSH_SHARED(11)
    LBM_IK_PUSH_SHARED(12) LBM_IK_PUSH_SHARED(13) LBM_IK_PUSH_SHARED(14) LBM_IK_PUSH_SHARED(15)
    LBM_IK_PUSH_SHARED(16) LBM_IK_PUSH_SHARED(17) LBM_IK_PUSH_SHARED(18) LBM_IK_PUSH_SHARED(19)
    LBM_IK_PUSH_SHARED(20) LBM_IK_PUSH_SHARED(21) LBM_IK_PUSH_SHARED(22) LBM_IK_PUSH_SHARED(23)
    LBM_IK_PUSH_SHARED(24) LBM_IK_PUSH_SHARED(25) LBM_IK_PUSH_SHARED(26)
#undef LBM_IK_PUSH_SHARED
    return flags;
}

} // namespace ik
} // namespace lbm
