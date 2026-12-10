/* C ABI of the integer-kernel libraries (fxk_cpu built by MSVC, fxk_gpu built by nvcc).
 * Mirrored in crates/lbm-fxgpu/src/ffi.rs. Every function returns 0 on success; on failure
 * fxk_last_error() gives the text for the calling thread. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FXK_OK 0
#define FXK_ERR_INVALID_ARG 1
#define FXK_ERR_CUDA 2

/* What phase (b) does with a cell. */
#define FXK_MODE_FULL 0        /* gradients, collision, push */
#define FXK_MODE_STREAM_ONLY 1 /* push of the values as loaded: the memory traffic alone */

/* Buffers of a box. */
#define FXK_BUF_F_SRC 0
#define FXK_BUF_F_DST 1
#define FXK_BUF_M 2
#define FXK_BUF_FLAGS 3
#define FXK_BUF_NBR 4
#define FXK_BUF_WALL_U 5

/* Rows of the wall-velocity table. */
#define FXK_MAX_WALLS 254

/* Bits of the range record (docs/spec/fixedpoint.md section 9). */
#define FXK_RANGE_DENSITY 1u   /* R1: |drho| <= 5/8 */
#define FXK_RANGE_VELOCITY 2u  /* R2: |u| <= 3/4 */
#define FXK_RANGE_STRESS 4u    /* R3: |N| <= 1/4, before and after blending */
#define FXK_RANGE_VISCOSITY 8u /* R4: nu + nu_t <= 1/8, bulk viscosity <= 1/8 */
#define FXK_RANGE_STORED 16u   /* R5: a stored value exceeds the limit of its direction */

/* The integer kernel's constants (lbm_fxexp::intk::Constants) and the inputs of a step.
 * `s` and `w` are the fractional bits of the small and of the unit format; the integers
 * from `one` to `k` are in the unit format. */
typedef struct fxk_consts {
    int32_t s;
    int32_t w;
    int32_t blend;
    int32_t correction;
    int32_t defect;
    int32_t mode;
    int32_t grad;         /* phase (b) computes the gradients (has_grad of the spec) */
    int32_t wale;         /* subgrid model on: the coefficients of the rates are per cell */
    int32_t omega2_given; /* the bulk rate was given directly and stays constant */
    int32_t check;        /* the range checks R1 to R5 are made and recorded */
    int64_t one;
    int64_t third;
    int64_t ninth;
    int64_t two_ninths;
    int64_t two_thirds;
    int64_t four_thirds;
    int64_t inv27;
    int64_t four_ninths;
    int64_t inv36;
    int64_t one_m_w1;
    int64_t one_m_w2;
    int64_t inv_w1;
    int64_t inv_w2;
    int64_t inv_3w1;
    int64_t two_9w2;
    int64_t half_w1;
    int64_t half_w2;
    int64_t one_m_hw1;
    int64_t one_m_hw2;
    int64_t sigma_c;
    int64_t k[3][9];
    int64_t kick[3];  /* kick K = half2(A_prev, A) of the body force, small format
                         (docs/spec/force.md 2.4) */
    double c_w;       /* WALE constant */
    double nu;        /* molecular viscosity */
    double r_zeta;    /* bulk-to-shear viscosity ratio */
    double small_ulp; /* 2^-s */
    double unit_scale; /* 2^w */
} fxk_consts;

/* Buffers of a box of patches, laid out as in docs/spec/layout.md with integer slots:
 * F [P][27][64], M [P][4][64] (drho, ux, uy, uz in the small format), flags [P][64],
 * nbr [P][27], wall_u [FXK_MAX_WALLS][3] (small format; flag k selects row k - 1).
 * `range` is used by the GPU kernels only: one word on the device that collects the bits
 * of the failed range checks. */
typedef struct fxk_view {
    const int64_t* f_src;
    int64_t* f_dst;
    int64_t* m;
    const uint8_t* flags;
    const int32_t* nbr;
    const int64_t* wall_u;
    uint32_t* range;
} fxk_view;

const char* fxk_last_error(void);

/* The two phases on the patches [patch_begin, patch_end), on the calling thread. The bits
 * of the range checks that failed are ORed into *out_range. */
int32_t fxk_cpu_macro(const fxk_view* view, const fxk_consts* consts, uint32_t patch_begin,
                      uint32_t patch_end, uint32_t* out_range);
int32_t fxk_cpu_collide_push(const fxk_view* view, const fxk_consts* consts,
                             uint32_t patch_begin, uint32_t patch_end, uint32_t* out_range);

typedef struct fxk_gpu_box fxk_gpu_box;

int32_t fxk_gpu_create(int32_t device, uint32_t n_patches, fxk_gpu_box** out_box);
int32_t fxk_gpu_destroy(fxk_gpu_box* box);
/* Bytes of device memory held by the box. */
int32_t fxk_gpu_bytes(const fxk_gpu_box* box, uint64_t* out_bytes);
/* Whole-buffer transfers; both block until the copy is done. */
int32_t fxk_gpu_upload(fxk_gpu_box* box, int32_t buffer, const void* host);
int32_t fxk_gpu_download(fxk_gpu_box* box, int32_t buffer, void* host);
/* The phases are queued on the box's stream and return at once. */
int32_t fxk_gpu_macro(fxk_gpu_box* box, const fxk_consts* consts);
int32_t fxk_gpu_collide_push(fxk_gpu_box* box, const fxk_consts* consts);
int32_t fxk_gpu_swap(fxk_gpu_box* box);
int32_t fxk_gpu_sync(fxk_gpu_box* box);
/* Waits for everything queued and reads the range record; with `clear` it is then zeroed. */
int32_t fxk_gpu_range(fxk_gpu_box* box, uint32_t* out_range, int32_t clear);
/* Device-side timing of what is queued between the two calls. */
int32_t fxk_gpu_timer_start(fxk_gpu_box* box);
int32_t fxk_gpu_timer_stop(fxk_gpu_box* box, double* out_seconds);

#ifdef __cplusplus
}
#endif
