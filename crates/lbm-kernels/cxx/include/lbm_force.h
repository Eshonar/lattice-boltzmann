// The body force of the kernels (docs/spec/force.md section 2.4): a descriptor of the force of
// a step at one level, the force of the level's previous step, and the matrices of the two
// half steps, made by the host (crates/lbm-kernels/src/force.rs). The maps the kernels apply
// are in lbm/force.h.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// a(x, u) = a0 + g (x - x0) + m u: lattice units of the level, x the cell centre in level-0
// cells. Zero-filled = no force.
typedef struct lbm_force {
    double a0[3];
    double g[3][3]; // g[a][b] = d a_a / d x_b
    double x0[3];
    double m[3][3]; // m[a][b] = d a_a / d u_b
} lbm_force;

// lbm_force_step::kind
enum lbm_force_kind {
    LBM_FORCE_FIELD = 1,     // now.g or prev.g nonzero: the cell position is read
    LBM_FORCE_SPIN = 2,      // now.m nonzero: P and P^-1 are applied
    LBM_FORCE_SPIN_PREV = 4  // prev.m nonzero: Q and Q^-1 are applied
};

// The force of a step of a level and that of the level's previous step, with the matrices of
// the two half steps (force.md 2.1). Zero-filled = no force.
typedef struct lbm_force_step {
    lbm_force now;      // a_n
    lbm_force prev;     // a_{n-1}: the half step the stored distributions still carry
    double p[3][3];     // P = (I - now.m / 2)^-1
    double p_inv[3][3]; // I - now.m / 2
    double q[3][3];     // Q = I + prev.m / 2
    double q_inv[3][3]; // Q^-1
    double cell;        // a cell of the level in level-0 cells, 2^-l
    int32_t kind;       // lbm_force_kind bits
    int32_t reserved;   // 0
} lbm_force_step;

// F-T0 (force.md section 6): the maps of lbm/force.h on n cells. Cell k is cell `cell[k]`
// (0..63) of the patch with origin `origin[k]` (patch coordinates at the level). fp64:
// `w[k]` in; `out[k]` = kick(w), pend(w), unpend(pend(w)), unkick(kick(w)), field(now, x),
// field(prev, x) (6 x 3 values). Integer: `wi[k]` with `vbits` fractional bits in, the
// matrices with `mbits`; `out_i[k]` = kick, pend, unpend(pend), unkick(kick) (4 x 3 values).
int32_t lbm_force_maps_cpu(const lbm_force_step* s, uint32_t n, const int32_t* origin,
                           const uint32_t* cell, const double* w, const int64_t* wi,
                           int32_t vbits, int32_t mbits, double* out, int64_t* out_i);
int32_t lbm_force_maps_gpu(int32_t device, const lbm_force_step* s, uint32_t n,
                           const int32_t* origin, const uint32_t* cell, const double* w,
                           const int64_t* wi, int32_t vbits, int32_t mbits, double* out,
                           int64_t* out_i);

#ifdef __cplusplus
}
#endif
