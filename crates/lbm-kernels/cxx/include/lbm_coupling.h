// C ABI of the coupling of refinement levels (docs/spec/coupling.md). Same conventions as
// lbm_capi.h: int32_t status, plain structs mirrored by #[repr(C)] in
// crates/lbm-kernels/src/coupling.rs, and the CPU entry points are thread-safe on disjoint
// ranges. Patch counts and ranges are 64-bit; stored patch-number tables are lbm_nbr_t
// (lbm_index.h). Storage LBM_STORAGE_FP64 and LBM_STORAGE_FX64 only for now.
#pragma once

#include "lbm_capi.h"

#ifdef __cplusplus
extern "C" {
#endif

// Coarse to fine: what fills the ghost patches of a fine level.
typedef struct lbm_prolong_args {
    const double* coarse_m;       // [Pc][4][64], M of the coarse level at the shared time
    const uint8_t* coarse_flags;  // [Pc][64]
    const lbm_nbr_t* coarse_nbr;  // [Pc][27], -1 = no patch
    uint64_t coarse_patches;      // Pc
    uint64_t n_ghost;             // ghost patches of the fine level
    void* fine_f;                 // [Pf][27][64], F_src of the fine level, written
    const uint8_t* fine_flags;    // [Pf][64]
    uint64_t fine_patches;        // Pf
    uint64_t ghost_first;         // fine index of the first ghost patch
    const lbm_nbr_t* ghost_src;   // [n_ghost]: coarse patch that contains each ghost
    const uint8_t* ghost_octant;  // [n_ghost]: octant of the ghost in it, x + 2 y + 4 z
    // [Pf][3]: patch origins of the fine level in the frame of the body force
    // (docs/spec/force.md 2.4); read only with LBM_FORCE_FIELD, which is refused while null
    const int32_t* fine_origin;
} lbm_prolong_args;

// Fine to coarse: what fills the covered patches of a coarse level.
typedef struct lbm_restrict_args {
    const void* fine_f;           // [Pf][27][64], F_src of the fine level at the shared time
    const uint8_t* fine_flags;    // [Pf][64]
    uint64_t fine_patches;        // Pf
    uint64_t n_covered;           // covered patches of the coarse level
    void* coarse_f;               // [Pc][27][64], F_src of the coarse level, written
    const uint8_t* coarse_flags;  // [Pc][64]
    uint64_t coarse_patches;      // Pc
    uint64_t covered_first;       // coarse index of the first covered patch
    const lbm_nbr_t* children;    // [n_covered][8], fine patches in octant order, -1 = none
    // [Pf][3], [Pc][3]: patch origins of the two levels in the frame of the body force
    // (docs/spec/force.md 2.4); read only with LBM_FORCE_FIELD, which is refused while null
    const int32_t* fine_origin;
    const int32_t* coarse_origin;
} lbm_restrict_args;

// F of the ghost patches i in [begin, end) from M of the coarse level, with the parameters
// of the fine level (the coarse ones read the coarse velocity as V, docs/spec/force.md 3).
// *out_fallback (may be null) receives the number of fine cells whose coarse stencil was
// incomplete (coupling.md section 3).
int32_t lbm_cpu_prolong(const lbm_prolong_args* args, const lbm_params* fine_params,
                        const lbm_params* coarse_params, uint64_t begin, uint64_t end,
                        uint64_t* out_fallback);

// F of the covered patches i in [begin, end) from F of the fine level, with the parameters
// of both levels (the fine ones read the fine velocity, the coarse ones rebuild).
int32_t lbm_cpu_restrict(const lbm_restrict_args* args, const lbm_params* fine_params,
                         const lbm_params* coarse_params, uint64_t begin, uint64_t end);

// The stored distribution of docs/spec/reconstruct.md for one cell: out_df[27] from the
// density deviation, the collision velocity u[3], the stored velocity w[3] (j / rho,
// docs/spec/force.md 3; null: w = unkick(u), refused with LBM_FORCE_FIELD), grad[3 a + b] =
// d u_b / d x_a and grho[3] with `params`.
int32_t lbm_cpu_rebuild_cell(const lbm_params* params, double drho, const double* u,
                             const double* w, const double* grad, const double* grho,
                             double* out_df);

// ------------------------------------------------------------ flux correction (refluxing)
//
// docs/spec/coupling.md section 7. Over one coarse step: lbm_*_reflux_coarse after the
// coarse step's buffer swap and before the covered cells are rebuilt, lbm_*_reflux_fine
// after the buffer swap of each of the two fine steps (sub = 0, then 1), lbm_*_reflux_apply
// after the second. The accumulators hold LBM_REFLUX_K values per interface cell.

#define LBM_REFLUX_K 8

typedef struct lbm_reflux_args {
    void* coarse_f;               // [Pc][27][64], F_src of the coarse level (apply writes)
    const uint8_t* coarse_flags;  // [Pc][64]
    const lbm_nbr_t* coarse_nbr;  // [Pc][27]
    uint64_t coarse_patches;      // Pc
    uint64_t covered_begin;       // covered patches of the coarse level: [begin, end)
    uint64_t covered_end;
    const void* fine_f;           // [Pf][27][64], F_src of the fine level
    const uint8_t* fine_flags;    // [Pf][64]
    const lbm_nbr_t* fine_nbr;    // [Pf][27]
    uint64_t fine_patches;        // Pf
    uint64_t real_begin;          // real patches of the fine level: [begin, end)
    uint64_t real_end;
    uint64_t ghost_begin;         // ghost patches of the fine level: [begin, end)
    uint64_t ghost_end;
    uint64_t n_reflux;            // interface patches
    const lbm_nbr_t* patches;     // [n_reflux]: coarse real patches with a covered neighbour
    const lbm_nbr_t* children;    // [n_reflux][8]: fine ghost patch in octant o, -1 = none
    double* acc;                  // [n_reflux][LBM_REFLUX_K][64]
} lbm_reflux_args;

// The passes over the interface patches i in [begin, end). params: those of the level the
// pass reads F of (coarse for the coarse pass and apply, fine for the fine pass); only the
// storage is used. Both levels must store alike. momentum == 0 corrects the mass only.
int32_t lbm_cpu_reflux_coarse(const lbm_reflux_args* args, const lbm_params* params,
                              uint64_t begin, uint64_t end);
int32_t lbm_cpu_reflux_fine(const lbm_reflux_args* args, const lbm_params* params, int32_t sub,
                            uint64_t begin, uint64_t end);
int32_t lbm_cpu_reflux_apply(const lbm_reflux_args* args, const lbm_params* params,
                             int32_t momentum, uint64_t begin, uint64_t end);

// ------------------------------------------------------------------- coupling on the GPU
//
// The same operators on two GPU levels (lbm_gpu_level) of one device. A coupling holds the
// device copies of the tables of one level pair, the reflux accumulators and the count of
// fallback cells. Each call queues its kernel on the stream of the level it writes, ordered
// after the work queued on both levels' streams, and makes the other stream wait for it:
// the operators keep the order of the calls. Results are bit-identical to the CPU entry
// points.

typedef struct lbm_gpu_coupling lbm_gpu_coupling;

typedef struct lbm_coupling_tables {
    // coarse to fine
    uint64_t n_ghost;
    uint64_t ghost_first;
    const lbm_nbr_t* ghost_src;   // [n_ghost]
    const uint8_t* ghost_octant;  // [n_ghost]
    // fine to coarse
    uint64_t n_covered;
    uint64_t covered_first;
    const lbm_nbr_t* children;    // [n_covered][8]
    // refluxing
    uint64_t n_reflux;
    uint64_t real_begin;          // real patches of the fine level
    uint64_t real_end;
    const lbm_nbr_t* reflux_patches;   // [n_reflux]
    const lbm_nbr_t* reflux_children;  // [n_reflux][8]
} lbm_coupling_tables;

// Copies the tables (host memory) to the device of both levels; checks them against the
// sizes of the levels. The ghost patches of the fine level are [ghost_first, + n_ghost) and
// the covered patches of the coarse level [covered_first, + n_covered).
int32_t lbm_gpu_coupling_create(lbm_gpu_level* coarse, lbm_gpu_level* fine,
                                const lbm_coupling_tables* tables, lbm_gpu_coupling** out);
int32_t lbm_gpu_coupling_destroy(lbm_gpu_coupling* coupling);

int32_t lbm_gpu_prolong(lbm_gpu_coupling* coupling, lbm_gpu_level* coarse, lbm_gpu_level* fine,
                        const lbm_params* fine_params, const lbm_params* coarse_params);
int32_t lbm_gpu_restrict(lbm_gpu_coupling* coupling, lbm_gpu_level* coarse, lbm_gpu_level* fine,
                         const lbm_params* fine_params, const lbm_params* coarse_params);
int32_t lbm_gpu_reflux_coarse(lbm_gpu_coupling* coupling, lbm_gpu_level* coarse,
                              lbm_gpu_level* fine, const lbm_params* coarse_params);
int32_t lbm_gpu_reflux_fine(lbm_gpu_coupling* coupling, lbm_gpu_level* coarse,
                            lbm_gpu_level* fine, const lbm_params* fine_params, int32_t sub);
int32_t lbm_gpu_reflux_apply(lbm_gpu_coupling* coupling, lbm_gpu_level* coarse,
                             lbm_gpu_level* fine, const lbm_params* coarse_params,
                             int32_t momentum);

// Fine cells with an incomplete coarse stencil since the coupling was made (waits for the
// fine level's stream).
int32_t lbm_gpu_coupling_fallback(lbm_gpu_coupling* coupling, lbm_gpu_level* fine,
                                  uint64_t* out_count);
// Copies the reflux accumulators, n_reflux * LBM_REFLUX_K * 64 values, into host memory
// (waits for the coarse level's stream).
int32_t lbm_gpu_reflux_download(lbm_gpu_coupling* coupling, lbm_gpu_level* coarse,
                                double* out_acc);

#ifdef __cplusplus
}
#endif
