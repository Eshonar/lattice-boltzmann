/* C ABI of the compressible model (docs/spec/compressible.md, kernel port in section 13):
 * one level of fluid patches, two F buffers (push streaming) or one (AA pattern), fp64
 * arithmetic with LBM_STORAGE_FP64 or LBM_STORAGE_FX64 slots or the integer path of section
 * 17 (LBM_STORAGE_INT64), the total energy of spec 6.4,
 * and a per-patch mask of the cells that the wall stage (docs/spec/wall_kernel.md) takes.
 *
 * The arithmetic follows the Rust reference crates/lbm-comp operation by operation, so a
 * level with fp64 slots gives the same bits as lbm_comp::CompSim on the same periodic box,
 * and the CPU and the GPU builds give the same bits as each other in both storages.
 *
 * Conventions as lbm_capi.h: every function returns int32_t, 0 on success, a negative
 * lbm_status otherwise, with lbm_last_error() holding a message.
 *
 * Buffers of a level with P patches:
 *   F      [P][27][64] 8-byte slots: two buffers (time t and time t+1), or one in the AA
 *          pattern of docs/spec/layout.md section 8 (see lbm_comp_layout)
 *   M      [P][8][64] fp64: drho, ux, uy, uz, theta, A, rho^(gamma - 1) and nu~ of the cells
 *          at time t
 *   A      [P][64] fp64: the entropy variable theta / rho^(gamma - 1), the state between steps
 *   E      [P][64] int64: total energy in units of 2^-60 (LBM_COMP_ENERGY_NONE = none)
 *   nt     [P][64] fp64, with the Spalart-Allmaras model (docs/spec/turbulence.md 9): nu~ in
 *          the lattice units of level 0, the state between steps
 *   dist   [P][64] fp32, with the model: wall distance of the cell centre in cells of the
 *          level, set by the host
 *   sst    [P][2][64] fp64, with the k-omega SST model (docs/spec/turbulence.md 14.8): omega and
 *          S F2 in the lattice units of level 0, the state between steps beside k, which nt
 *          holds then
 *   mt     [P][2][64] fp64, with that model: omega and the eddy viscosity of the cells at time t
 *          (lattice units of level 0), written with M, whose eighth value is k then
 *   flux   [P][3][64] int64: total-energy flux through the +x, +y, +z faces of each cell in
 *          this step, units of 2^-60 (LBM_COMP_FLUX_NONE = not representable)
 *   nbr    [P][27] lbm_nbr_t: entry 13 of patch p is p itself. In this step every entry must
 *          name a patch: there are no open boundaries or missing neighbours.
 *   mask   [P] uint64, optional: bit c of mask[p] set when the wall stage takes cell c of
 *          patch p (c = x + 4y + 16z). The three passes skip those cells entirely; the wall
 *          stage writes their M, A, E and the values they send. The host sets bits so that
 *          every cell the passes read is a fluid cell. Null or all zero: no wall cells.
 *
 * One step: lbm_*_comp_macro (with sync), lbm_*_comp_collide, lbm_*_comp_flux,
 * lbm_*_comp_energy, then swap the F buffers (two buffers) or flip the parity (AA). */
#pragma once

#include <stdint.h>

#include "lbm_index.h"
#include "lbm_force.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Stored total energy of a cell that has none: the next macroscopic pass takes the
 * temperature from A and writes E from it (spec 6.4). */
#define LBM_COMP_ENERGY_NONE INT64_MIN

/* Face flux that could not be represented (a diverged computation). A representable flux is
 * never INT64_MIN: the conversion takes |F| * 2^60 < 2^63 only. */
#define LBM_COMP_FLUX_NONE INT64_MIN

/* Where the populations of a level lie (docs/spec/layout.md sections 3 and 8). In the AA
 * pattern F_src and F_dst are the same buffer; the parity is that of the step being taken.
 *
 *                       read direction q of cell x     post-collision value q of cell x
 *   LBM_COMP_LAYOUT_TWO      F_src[x][q]                    F_dst[x + c_q][q]
 *   LBM_COMP_LAYOUT_AA_EVEN  F[x][q]                        F[x][26 - q]
 *   LBM_COMP_LAYOUT_AA_ODD   F[x - c_q][26 - q]             F[x + c_q][q]
 *
 * Before an even AA step the buffer holds the normal layout, before an odd one the odd
 * layout. */
enum lbm_comp_layout {
    LBM_COMP_LAYOUT_TWO = 0,
    LBM_COMP_LAYOUT_AA_EVEN = 1,
    LBM_COMP_LAYOUT_AA_ODD = 2
};

/* Viscosity laws (lbm_comp::ViscLaw). */
enum lbm_comp_visc {
    LBM_COMP_VISC_KINEMATIC = 0, /* nu fixed */
    LBM_COMP_VISC_DYNAMIC = 1,   /* mu = nu fixed, nu / rho */
    LBM_COMP_VISC_SUTHERLAND = 2 /* Sutherland's law with theta_ref and suth_s */
};

/* Finite-difference part of the defect source (lbm_comp::DefectScheme). */
enum lbm_comp_defect {
    LBM_COMP_DEFECT_OFF = 0,
    LBM_COMP_DEFECT_CENTRAL = 1,
    LBM_COMP_DEFECT_UPWIND = 2,
    LBM_COMP_DEFECT_CHARACTERISTIC = 3
};

/* Energy variable of the temperature (lbm_comp::EnergyScheme without the Dual experiment). */
enum lbm_comp_energy {
    LBM_COMP_ENERGY_ENTROPY = 0, /* A everywhere, no E */
    LBM_COMP_ENERGY_TOTAL = 1    /* E wherever E - rho |u|^2 / 2 > 0 (spec 6.4) */
};

/* Bits of lbm_comp_params.flags. */
enum lbm_comp_flag {
    LBM_COMP_USE_GRAD = 1,         /* gradients computed and passed on (has_grad) */
    LBM_COMP_GALILEAN = 2,         /* Galilean correction (collision.md 4.4) */
    LBM_COMP_FD_DEFECT = 4,        /* lattice defect terms of the finite-difference stress */
    LBM_COMP_POST_CORRECTION = 8,  /* correction after the collision (collision.md 6.1) */
    LBM_COMP_CUBIC_FD = 16,        /* cubic part of the defect in the source too */
    LBM_COMP_SENSOR = 32,          /* shock sensor */
    LBM_COMP_DUCROS = 64,          /* Ducros factor in the sensor */
    LBM_COMP_SCHEDULE = 128,       /* blend factor as a function of the Mach number */
    LBM_COMP_ENTROPY = 256,        /* advance the entropy equation */
    LBM_COMP_SECOND_ORDER = 512,   /* second-order departure point of the A step */
    LBM_COMP_CLIP = 1024,          /* clip the interpolated A */
    LBM_COMP_HEAT = 2048           /* conduction and dissipation in the A step */
};

/* Range-record bit of the integer path (spec 17.5) besides those of lbm_range_flag
 * (lbm_capi.h), which keep their meaning: R6, the temperature ratio of a cell outside
 * (0, 2] or not finite. */
enum lbm_comp_range_flag {
    LBM_COMP_RANGE_THERMAL = 32
};

/* Turbulence model of the boundary layer (docs/spec/turbulence.md 9.2). */
enum lbm_comp_sa {
    LBM_COMP_SA_OFF = 0,
    LBM_COMP_SA_RANS = 1, /* Spalart-Allmaras without shielding: the eddy viscosity of every cell
                             is nu~ f_v1 (the wall law's in the cells of a wall function), WALE
                             is not used */
    LBM_COMP_SA_DDES = 2, /* the same with the length of DDES and the aligned shielding in place
                             of the wall distance in the cells away from the wall nodes: the
                             model in attached layers, its own subgrid model elsewhere (3.2) */
    /* ==================== k-omega SST: begin (turbulence.md 14) */
    LBM_COMP_SST = 3,     /* Menter's k-omega SST model: nt holds k, sst omega and S F2. The eddy
                             viscosity of every cell is a1 k / max(a1 omega, S F2) with S F2 of
                             the step before (the wall law's in the cells of a wall function),
                             WALE is not used */
    LBM_COMP_SST_DDES = 4 /* the same as a DDES: in the cells away from the wall nodes the
                             destruction of k has the length of the grid where the aligned
                             shielding function lets it, k^(3/2) / l (14.7). Everything else,
                             the arrays too, is that of LBM_COMP_SST */
    /* ==================== k-omega SST: end */
};

/* Parameters of the compressible operator and stepper (lbm_comp::CompParams), lattice
 * units. */
typedef struct lbm_comp_params {
    /* the parameters of collision.md */
    double nu;       /* viscosity, read as the viscosity law says */
    double r_zeta;   /* bulk ratio */
    double omega2;   /* > 0: bulk relaxation rate given directly; else 0 */
    double sigma;    /* stress blend 0..1 */
    double c_wale;   /* WALE constant, 0 = off */
    lbm_force_step force; /* the body force of the step and of the level's previous step
                             (docs/spec/force.md 2.4) */
    /* fluid */
    double gamma;     /* ratio of specific heats, 1 = isothermal */
    double prandtl;   /* Prandtl number, > 0 */
    double prandtl_t; /* turbulent Prandtl number, > 0 */
    double theta_ref; /* Sutherland: temperature ratio where the dynamic viscosity is nu */
    double suth_s;    /* Sutherland constant over the reference temperature */
    /* defect source */
    double upwind_lo; /* LBM_COMP_DEFECT_CHARACTERISTIC: Mach numbers of the upwind weight */
    double upwind_hi;
    /* shock sensor */
    double sensor_s0;
    double sensor_s1;
    double c_beta;
    double sigma_shock;
    /* blend schedule */
    double sched_s0;
    double sched_m1;
    double sched_s1;
    double sched_m2;
    double sched_m3;
    /* Spalart-Allmaras model, read only with sa != 0 */
    double sa_scale; /* 2^l on level l: nu~ of the level is sa_scale times the stored value */
    double sa_far;   /* nu~ of the free stream, lattice units of level 0 */
    double sigma_dist; /* wall columns (docs/spec/wall_column.md): cells of the level nearer to a
                          wall than this many of its cells take sigma = 0; 0: none (only with the
                          model) */
    /* k-omega SST model, read only with sa == LBM_COMP_SST or LBM_COMP_SST_DDES: the stream that
       the sustaining terms hold and that enters through open faces, in the lattice units of the
       level (sa_scale is the factor of the level as above: a stored eddy viscosity times it, a
       stored rate over it, are those of the level) */
    double sst_k;     /* k >= 0 */
    double sst_omega; /* omega > 0 */
    double sst_cd;    /* floor of the cross diffusion in F1, > 0 */
    int32_t visc;    /* lbm_comp_visc */
    int32_t defect;  /* lbm_comp_defect */
    int32_t energy;  /* lbm_comp_energy */
    int32_t pow_p;   /* gamma - 1 = pow_p / pow_q (small integers); both 0 when gamma == 1 */
    int32_t pow_q;
    int32_t flags;   /* lbm_comp_flag bits */
    int32_t storage; /* LBM_STORAGE_FP64, LBM_STORAGE_FX64, or LBM_STORAGE_INT64: the integer
                        path of spec 17 (FX64 slots with frac 60, the macroscopic, collision and
                        flux passes in 64-bit integers; needs LBM_COMP_CUBIC_FD and the total
                        energy) */
    int32_t frac;    /* fractional bits of the slots: 1..63 with LBM_STORAGE_FX64, 60 with
                        LBM_STORAGE_INT64 */
    int32_t sa;      /* lbm_comp_sa */
    int32_t reserved; /* 0. (The pool's passes set 1 in their own copy for the cells that leave
                         nu~ as it is, docs/spec/turbulence.md 9.5; a caller's 1 is refused.) */
} lbm_comp_params;

/* Caller-owned buffers of one level, for the CPU entry points. */
typedef struct lbm_comp_view {
    const void* f_src;    /* time t, read */
    void* f_dst;          /* time t+1, written by the collision pass (== f_src in AA) */
    double* m;            /* written by the macroscopic pass */
    double* a;            /* synchronised by the macroscopic pass, advanced by the collision pass */
    int64_t* e;           /* synchronised by the macroscopic pass, advanced by the energy pass */
    int64_t* flux;        /* written by the flux pass, read by the energy pass */
    const lbm_nbr_t* nbr;
    const uint64_t* wall_mask; /* [P] or null */
    uint64_t n_patches;
    int32_t layout;       /* lbm_comp_layout of this step */
    int32_t reserved;     /* 0 */
    uint32_t* range;      /* LBM_STORAGE_INT64: the range record (lbm_range_flag and
                             lbm_comp_range_flag bits), OR-ed atomically by the passes of
                             every thread; null records nothing. Unused by the fp64 path. */
    const int32_t* origin; /* [P][3]: patch coordinates at the level in the frame of the body
                              force (docs/spec/force.md 2.4, F-D2); read only when
                              params->force.kind has LBM_FORCE_FIELD, may be null otherwise */
    double* nt;           /* [P][64]: nu~, copied into M by the macroscopic pass and advanced by
                             the collision pass; read only with params->sa != 0, may be null
                             otherwise */
    const float* dist;    /* [P][64]: wall distance; as nt */
    double* sst;          /* [P][2][64]: omega and S F2, advanced by the collision pass; read
                             only with the k-omega SST model (params->sa LBM_COMP_SST or
                             LBM_COMP_SST_DDES), may be null otherwise */
    double* mt;           /* [P][2][64]: omega and the eddy viscosity of the step, written by the
                             macroscopic pass; as sst */
} lbm_comp_view;

/* What the collision of one cell takes besides its populations (lbm_comp::CellExtras). */
typedef struct lbm_comp_extras {
    double theta;
    double nu;        /* molecular kinematic viscosity of the cell */
    double source[3]; /* defect source S_a */
    double zeta_a;    /* bulk viscosity added by the sensor */
    double sigma;     /* blend factor of the cell */
} lbm_comp_extras;

/* What the collision of one cell reports (lbm_comp::CompCollision without f). */
typedef struct lbm_comp_collision {
    double drho;
    double u[3];
    double omega1;
    double omega2;
    double nu_t;
    double zeta;
    double work;     /* W = KE(rho, u) - KE(rho, w), the work of the body force on the cell
                        (docs/spec/force.md 2.3); 0 without a force */
    int64_t work_e;  /* W in the units of E (energy_to_fix(work); on the integer path
                        KE(U) - KE(W)), LBM_COMP_ENERGY_NONE if not representable; 0 without
                        a force */
} lbm_comp_collision;

/* Checks the parameters and the whole neighbour table of a view (every entry a patch below
 * n_patches, entry 13 of patch p equal to p). The pass functions check the parameters and
 * their range only: call this once after the table changes. */
int32_t lbm_cpu_comp_check(const lbm_comp_view* level, const lbm_comp_params* params);

/* Macroscopic pass on [patch_begin, patch_end): M of every cell; with sync != 0 also A and E
 * synchronised (spec 6.4), as the first part of a step. sync == 0 writes M only (for reading
 * the state between steps). */
int32_t lbm_cpu_comp_macro(const lbm_comp_view* level, const lbm_comp_params* params,
                           uint64_t patch_begin, uint64_t patch_end, int32_t sync);
/* Collision pass: gradients, sensor and defect source from M, collision, push into F_dst,
 * and the new A of the cell. Needs M of all cells within two cells of the range. */
int32_t lbm_cpu_comp_collide(const lbm_comp_view* level, const lbm_comp_params* params,
                             uint64_t patch_begin, uint64_t patch_end);
/* Flux pass (spec 6.4, 13.4): the total-energy flux through the +x, +y and +z faces of every
 * cell of the range into `flux`. Needs M and F_dst of the collision pass of all cells within
 * two cells of the range. Energy pass: E minus the six face fluxes of the cell (its own three
 * and those of its -x, -y, -z neighbours), plus the work of the body force; needs the flux
 * pass of the cells and their -axis neighbours. Both do nothing with LBM_COMP_ENERGY_ENTROPY
 * or gamma == 1. */
int32_t lbm_cpu_comp_flux(const lbm_comp_view* level, const lbm_comp_params* params,
                          uint64_t patch_begin, uint64_t patch_end);
int32_t lbm_cpu_comp_energy(const lbm_comp_view* level, const lbm_comp_params* params,
                            uint64_t patch_begin, uint64_t patch_end);

/* Collision of one cell, as the collision pass computes it: df[27] -> out_df[27] (the
 * correction after the collision applied when params->flags says so). grad[3 a + b] =
 * d u_b / d x_a and grho[a] are read only when has_grad != 0. x[3] is the centre of the cell
 * in level-0 cells (docs/spec/force.md 2.4), read only with LBM_FORCE_FIELD (may be null
 * otherwise). out_info may be null. */
int32_t lbm_cpu_comp_collide_cell(const lbm_comp_params* params, const double* df,
                                  const lbm_comp_extras* extras, const double* grad,
                                  const double* grho, int32_t has_grad, const double* x,
                                  double* out_df, lbm_comp_collision* out_info);

/* --------------------------------------- the integer path, one cell (spec 17) */

/* The macroscopic pass of one cell (spec 17.3). */
typedef struct lbm_comp_int_macro {
    int64_t drho;  /* density deviation, 60 fractional bits */
    int64_t u[3];  /* velocity of the collision, kick(w) (docs/spec/force.md 2.4), 60
                      fractional bits */
    double drho_f; /* the same as fp64, as the M buffer holds them */
    double u_f[3];
    double theta;
    double a;      /* entropy variable after the pass */
    int64_t e;     /* total energy after the pass (LBM_COMP_ENERGY_NONE if not representable) */
    double rpow;   /* rho^(gamma - 1) */
    uint32_t range; /* R1, R2, R6 (and R4 for a body force that cannot be represented) */
    int32_t reserved;
} lbm_comp_int_macro;

/* The fp64 inputs of the collision of one cell besides its populations (spec 17.4). */
typedef struct lbm_comp_int_scalars {
    double theta;
    double nu;        /* molecular kinematic viscosity */
    double nu_t;      /* subgrid viscosity (0 without WALE) */
    double zeta_a;    /* bulk viscosity of the sensor */
    double sigma;     /* blend factor */
    double source[3]; /* defect source */
    double trace;     /* trace of the velocity gradient (0 without gradients) */
} lbm_comp_int_scalars;

/* The face of the carried sum (spec 17.6): a_bar, c_bar, u_bar. */
typedef struct lbm_comp_int_face {
    double a;
    double c;
    double u[3];
} lbm_comp_int_face;

/* The functions of lbm/comp_int.h for one cell, run on the CPU (tests). params must select
 * LBM_STORAGE_INT64. df[27] are the stored deviations (60 fractional bits).
 *
 * macro_cell: e and a are the stored total energy and entropy variable of the cell.
 * collide_cell: grad[9] (g[3 a + b] = d u_b / d x_a, 60 bits) or null without gradients;
 *   writes the 27 post-collision deviations, the range bits R3, R4, R5 and, when out_work is
 *   not null, the work of the body force in the units of E (lbm_comp_collision::work_e).
 * x[3] (both) is the centre of the cell in level-0 cells, read only with LBM_FORCE_FIELD.
 * advect: one field at the departure point of a cell with the velocity u[3] and the gradients
 *   g[9] (or null: first order): nodes[125] are its values (60 bits) around the cell at
 *   (dx + 2) + 5 (dy + 2) + 25 (dz + 2); clip: limited to the 2^3 nodes around the point.
 * carried: the carried part of the flux through a face normal to `axis`; post[27 q + o] and
 *   a_x[27 q + o] are the post-collision value of direction q and the entropy variable of
 *   the cell at offset o = (bx + 1) + 3 (by + 1) + 9 (bz + 1) from the cell the population
 *   leaves (only the entries of the paths are read). *out_ok = 0 when a scalar cannot be
 *   represented. */
int32_t lbm_cpu_comp_int_macro_cell(const lbm_comp_params* params, const int64_t* df, int64_t e,
                                    double a, const double* x, lbm_comp_int_macro* out);
int32_t lbm_cpu_comp_int_collide_cell(const lbm_comp_params* params, const int64_t* df,
                                      const lbm_comp_int_scalars* scalars, const int64_t* grad,
                                      const double* x, int64_t* out_df, uint32_t* out_range,
                                      int64_t* out_work);
int32_t lbm_cpu_comp_int_advect(const int64_t* u, const int64_t* g, const int64_t* nodes,
                                int32_t clip, int64_t* out);
int32_t lbm_cpu_comp_int_carried(const lbm_comp_params* params, int32_t axis,
                                 const lbm_comp_int_face* face, const int64_t* post,
                                 const double* a_x, int64_t* out, int32_t* out_ok);

/* --------------------------------------- moving E and A between levels (spec 13.8) */

/* The element functions of lbm/comp_level.h for one parent cell, run on the CPU (tests and
 * host tools; the level kernels include the header). Arrays of eight are in octant order
 * o = x + 2y + 4z. n_child = 8^(L - l - 1) for a parent on level l under the finest level L:
 * 1, 8, ..., 8^9. Remainders r of children are below n_child, of a parent below 8 n_child. */
int32_t lbm_comp_restrict_energy(const int64_t* e8, const uint32_t* r8, int32_t all_fluid,
                                 uint32_t n_child, int64_t* out_e, uint32_t* out_r);
int32_t lbm_comp_restrict_entropy(const double* drho8, const double* a8, const uint8_t* fluid8,
                                  double* out_a);
int32_t lbm_comp_energy_slope(int64_t e_minus, int64_t e_0, int64_t e_plus, int64_t* out_slope);
int32_t lbm_comp_prolong_energy(int64_t e_p, uint32_t r_p, const int64_t* slope3,
                                uint32_t n_child, int64_t* out_e8, uint32_t* out_r8);
int32_t lbm_comp_reflux_energy(int64_t* e, uint32_t* r, int64_t a_coarse, int64_t a_fine,
                               uint32_t n_child);

/* ------------------------------------------- level coupling, one cell (spec section 15) */

/* Macroscopic state of one cell and its gradients, in the lattice units of its level:
 * grad[3 a + b] = d u_b / d x_a, grho[a] = d rho / d x_a, gtheta[a] = d theta / d x_a. u is
 * the velocity of the collision, kick(w) of the stored velocity w (docs/spec/force.md 2.1);
 * x is the centre of the cell in level-0 cells (force.md 2.4, F-D2), read only with
 * LBM_FORCE_FIELD. */
typedef struct lbm_comp_cell_state {
    double drho;
    double u[3];
    double theta;
    double grad[9];
    double grho[3];
    double gtheta[3];
    double x[3];
    double nt; /* nu~ of the Spalart-Allmaras model in the lattice units of the level, read
                  only with params->sa != 0: its eddy viscosity joins the rates of the cell's
                  first collision in place of WALE (docs/spec/turbulence.md 9.5). With the
                  k-omega SST model (LBM_COMP_SST) the eddy viscosity itself, in the same
                  units (14.8) */
} lbm_comp_cell_state;

/* What the coarse level gives one ghost cell (spec 15.3). */
typedef struct lbm_comp_prolong_in {
    double stencil[8][64]; /* coarse drho, ux, uy, uz, A at time t, index x + 4 y + 16 z; the
                              sixth, read only with the Spalart-Allmaras model of the fine
                              level, the stored nu~ (lattice units of level 0); with the
                              k-omega SST model of the fine level the sixth to the eighth
                              are the stored k, omega and eddy viscosity (turbulence.md 14.8) */
    double holder[8];      /* the same of the coarse cell that holds the fine cell */
    int32_t high[3];       /* != 0: the fine centre lies above the nearest coarse centre */
    int32_t full;          /* != 0: every stencil cell exists and is fluid */
    double x[3];           /* centre of the fine cell in level-0 cells (force.md 2.4), read
                              only with LBM_FORCE_FIELD */
} lbm_comp_prolong_in;

typedef struct lbm_comp_prolong_out {
    double f[27];       /* stored distribution, fine units */
    double a;           /* entropy variable; the ghost's total energy is LBM_COMP_ENERGY_NONE */
    int32_t from_stencil; /* 0: the holder cell was used */
    int32_t reserved;
    double nt;          /* stored nu~ of the ghost (lattice units of level 0), with the k-omega
                           SST model its stored k; 0 without a model */
    double sst[2];      /* stored omega and S F2 of the ghost with the k-omega SST model; 0
                           otherwise */
} lbm_comp_prolong_out;

/* The eight children of a covered cell (spec 15.4), octant order x + 2 y + 4 z. */
typedef struct lbm_comp_restrict_in {
    double f[8][27];
    int64_t e[8];
    double a[8];
    uint32_t r[8];
    uint8_t fluid[8];
    uint32_t n_child; /* sub-units N of the fine level (13.8) */
    uint32_t reserved;
    double x[3];      /* centre of the coarse cell in level-0 cells (force.md 2.4), read only
                         with LBM_FORCE_FIELD */
    double nt[8];     /* stored nu~ of the children, read only with the Spalart-Allmaras model
                         of the coarse level; with the k-omega SST model their stored k */
    double sst[2][8]; /* stored omega and S F2 of the children, read only with the k-omega SST
                         model of the coarse level */
} lbm_comp_restrict_in;

typedef struct lbm_comp_restrict_out {
    double f[27];   /* stored distribution, coarse units */
    int64_t e;
    double a;
    double theta;   /* the temperature ratio the distribution was built with */
    uint32_t r;
    int32_t ok;     /* 0: no child is fluid, nothing written */
    double nt;      /* stored nu~ (k with the k-omega SST model): the mass-weighted mean of the
                       fluid children; 0 without a model */
    double sst[2];  /* stored omega and S F2 with the k-omega SST model: the same mean; 0
                       otherwise */
} lbm_comp_restrict_out;

/* The flux correction of one coarse cell (spec 15.5). */
typedef struct lbm_comp_reflux_in {
    double f[27];   /* stored distribution before the correction */
    double theta;   /* the cell's macroscopic value */
    double dm;
    double dj[3];
} lbm_comp_reflux_in;

/* The element functions of lbm/comp_level.h on the CPU (tests and host tools; the level
 * kernels include the header). params is the level's; the flags LBM_COMP_USE_GRAD,
 * LBM_COMP_CUBIC_FD and the defect scheme decide the defect source as in the collision. */
int32_t lbm_comp_defect_source(const lbm_comp_params* params, const lbm_comp_cell_state* state,
                               double* out_source3);
int32_t lbm_comp_rebuild_cell(const lbm_comp_params* params, const lbm_comp_cell_state* state,
                              const double* source3, double* out_f27);
int32_t lbm_comp_theta_of(const lbm_comp_params* params, double rho, const double* w3,
                          int64_t e, double a, double* out_theta);
int32_t lbm_comp_level_debt(const lbm_comp_params* params, const double* f27, const double* x3,
                            int64_t* out_h);
int32_t lbm_comp_prolong_cell(const lbm_comp_params* fine, const lbm_comp_params* coarse,
                              const lbm_comp_prolong_in* in, lbm_comp_prolong_out* out);
int32_t lbm_comp_restrict_cell(const lbm_comp_params* fine, const lbm_comp_params* coarse,
                               const lbm_comp_restrict_in* in, lbm_comp_restrict_out* out);
int32_t lbm_comp_reflux_cell(const lbm_comp_reflux_in* in, double* out_f27);

/* ------------------------------------------------------------------------- GPU level */

/* Buffers of one compressible level on one device, with its own stream. Calls on one handle
 * must not overlap in time. */
typedef struct lbm_gpu_comp lbm_gpu_comp;

enum lbm_comp_buffer {
    LBM_COMP_BUF_F = 0,  /* F_src (the one buffer in AA), 8-byte slots [P][27][64] */
    LBM_COMP_BUF_M = 1,  /* fp64 [P][8][64] */
    LBM_COMP_BUF_A = 2,  /* fp64 [P][64] */
    LBM_COMP_BUF_E = 3,  /* int64 [P][64] */
    LBM_COMP_BUF_NBR = 4, /* lbm_nbr_t [P][27] */
    LBM_COMP_BUF_FLUX = 5, /* int64 [P][3][64] */
    LBM_COMP_BUF_NT = 6,  /* fp64 [P][64] */
    LBM_COMP_BUF_DIST = 7, /* fp32 [P][64] */
    LBM_COMP_BUF_SST = 8, /* fp64 [P][2][64]; its first upload allocates mt too */
    LBM_COMP_BUF_MT = 9   /* fp64 [P][2][64] */
};

/* Allocates the buffers of a level with n_patches patches on `device`: two F buffers, or
 * one in the AA pattern when aa != 0 (parity even). F, M, A and the fluxes zero, E
 * LBM_COMP_ENERGY_NONE,
 * the neighbour table -1 (upload it before stepping), no wall mask. */
int32_t lbm_gpu_comp_create(int32_t device, uint64_t n_patches, int32_t aa,
                            lbm_gpu_comp** out_level);
/* Waits for pending work and frees everything. Null is accepted. */
int32_t lbm_gpu_comp_destroy(lbm_gpu_comp* level);
/* Device memory held by the level. */
int32_t lbm_gpu_comp_bytes(const lbm_gpu_comp* level, uint64_t* out_bytes);
/* Blocking copies of `count` patches starting at `first`. An uploaded neighbour table is
 * checked on the host first (every entry a patch, entry 13 the patch itself). */
int32_t lbm_gpu_comp_upload(lbm_gpu_comp* level, int32_t buffer, uint64_t first, uint64_t count,
                            const void* host);
int32_t lbm_gpu_comp_download(lbm_gpu_comp* level, int32_t buffer, uint64_t first,
                              uint64_t count, void* host);
/* The passes on all patches, queued on the level's stream (see the CPU functions). */
int32_t lbm_gpu_comp_macro(lbm_gpu_comp* level, const lbm_comp_params* params, int32_t sync);
int32_t lbm_gpu_comp_collide(lbm_gpu_comp* level, const lbm_comp_params* params);
int32_t lbm_gpu_comp_flux(lbm_gpu_comp* level, const lbm_comp_params* params);
int32_t lbm_gpu_comp_energy(lbm_gpu_comp* level, const lbm_comp_params* params);
/* Ends a step: exchanges the roles of the two F buffers, or flips the AA parity. */
int32_t lbm_gpu_comp_swap(lbm_gpu_comp* level);
/* Parity of the next AA step (0 even, 1 odd; always 0 with two buffers), to read or to set
 * after uploading an F buffer that holds the odd layout. */
int32_t lbm_gpu_comp_parity(const lbm_gpu_comp* level, int32_t* out_parity);
int32_t lbm_gpu_comp_set_parity(lbm_gpu_comp* level, int32_t parity);
/* Copies the wall mask [n_patches] from the host (blocking); null removes it. */
int32_t lbm_gpu_comp_set_wall_mask(lbm_gpu_comp* level, const uint64_t* host_mask);
/* Copies the patch origins [n_patches][3] (lbm_comp_view::origin) from the host (blocking);
 * null removes them. */
int32_t lbm_gpu_comp_set_origin(lbm_gpu_comp* level, const int32_t* host_origin);
/* `steps` steps: macroscopic pass with sync, collision, flux, energy, swap. */
int32_t lbm_gpu_comp_step(lbm_gpu_comp* level, const lbm_comp_params* params, uint64_t steps);
/* Waits for the level's stream and reports any error raised while it ran. */
int32_t lbm_gpu_comp_sync(lbm_gpu_comp* level);
/* Device time of everything queued between start and stop (stop waits). */
int32_t lbm_gpu_comp_timer_start(lbm_gpu_comp* level);
int32_t lbm_gpu_comp_timer_stop(lbm_gpu_comp* level, double* out_seconds);
/* The range record of the integer path (spec 17.8): the bits the passes OR-ed since the last
 * clear (waits for the stream), and the clear. Zero after create. */
int32_t lbm_gpu_comp_range(lbm_gpu_comp* level, uint32_t* out_range);
int32_t lbm_gpu_comp_range_clear(lbm_gpu_comp* level);

/* The element functions of level coupling on `device`, one thread per record, for the bit
 * comparison with the CPU (blocking; copies in and out). op and records:
 *   LBM_COMP_OP_REBUILD:  in lbm_comp_cell_state, out double[30]: f[27] then the source of
 *                         comp_defect_source, which comp_rebuild_cell used (params0);
 *   LBM_COMP_OP_PROLONG:  lbm_comp_prolong_in -> lbm_comp_prolong_out (params0 = fine,
 *                         params1 = coarse);
 *   LBM_COMP_OP_RESTRICT: lbm_comp_restrict_in -> lbm_comp_restrict_out (params0 = fine,
 *                         params1 = coarse);
 *   LBM_COMP_OP_REFLUX:   lbm_comp_reflux_in -> double[27]. */
enum lbm_comp_level_op {
    LBM_COMP_OP_REBUILD = 0,
    LBM_COMP_OP_PROLONG = 1,
    LBM_COMP_OP_RESTRICT = 2,
    LBM_COMP_OP_REFLUX = 3
};
int32_t lbm_gpu_comp_level_cells(int32_t device, int32_t op, const lbm_comp_params* params0,
                                 const lbm_comp_params* params1, uint64_t n, const void* in,
                                 void* out);

/* ------------------------------ open boundaries and layers (spec 14, kernel form 16.2)
 *
 * The box of the level is a whole number of patches. Outside every face that is not periodic
 * lie boundary patches whose cells are all set in the wall mask: the passes above skip them,
 * and the stages below write what the passes read there (spec 14.1): M of the boundary cells
 * of two layers, the post-collision values of the first layer, the energy fluxes through the
 * faces on the -side of the box. A patch may have missing neighbours (-1) only when all its
 * cells are masked.
 *
 * A step with open faces (spec 14, the order of CompSim::step):
 *   macro pass (sync), MACRO;
 *   collision pass, SEND_OPEN, BAND, the PML_* stages, SEND_SYMMETRY;
 *   flux pass, FLUX; energy pass, BAND_ENERGY, TALLY; swap.
 * lbm_kernels::comp_open (Rust) runs this sequence on either device. */

/* Condition of a face (lbm_comp::FaceKind). */
enum lbm_comp_face_kind {
    LBM_COMP_FACE_PERIODIC = 0,
    LBM_COMP_FACE_SYMMETRY = 1,
    LBM_COMP_FACE_VELOCITY = 2,
    LBM_COMP_FACE_PRESSURE = 3,
    LBM_COMP_FACE_OUTFLOW = 4,
    LBM_COMP_FACE_FARFIELD = 5
};

/* One face, x-, x+, y-, y+, z-, z+ = 2 axis + side. Fields a kind does not use are ignored. */
typedef struct lbm_comp_face {
    int32_t kind; /* lbm_comp_face_kind */
    int32_t reserved;
    double u[3];   /* velocity on the face (VELOCITY), velocity of the boundary cells (FARFIELD) */
    double a;      /* VELOCITY: entropy variable theta / rho^(gamma - 1) on the face */
    double g_rho;  /* VELOCITY, OUTFLOW: outward normal gradient of the density, per cell */
    double p;      /* PRESSURE: pressure rho theta / 3 on the face */
    double g_u[3]; /* PRESSURE, OUTFLOW: outward normal gradient of the velocity, per cell */
    double rho;    /* FARFIELD: density of the boundary cells */
    double theta;  /* FARFIELD: temperature ratio of the boundary cells */
} lbm_comp_face;

/* The given values of a step: the faces, and the target states (rho, u_x, u_y, u_z, theta)
 * of the absorbing and of the matched layers. */
typedef struct lbm_comp_open_params {
    lbm_comp_face face[6];
    double absorb_target[5];
    double match_target[5];
} lbm_comp_open_params;

/* A boundary cell (spec 14.1): where it lies, its mirror image inside the box, the face that
 * owns it, its layer along that face's normal (1 or 2), the axes it is mirrored across a
 * symmetry face on (bit a), and whether it lies in the first layer on every axis it is
 * outside of (then it sends populations). */
typedef struct lbm_comp_ghost {
    lbm_patch_t patch;
    lbm_patch_t image_patch;
    uint32_t cell;
    uint32_t image_cell;
    uint8_t owner;
    uint8_t layer;
    uint8_t flip;
    uint8_t first;
    uint32_t reserved;
} lbm_comp_ghost;

/* A boundary cell of the first layer below the box along `axis` whose +axis neighbour is a
 * cell of the box: the flux through that face is computed for it (spec 14.4). */
typedef struct lbm_comp_ghost_face {
    lbm_patch_t patch;
    uint32_t cell;
    int32_t axis;
} lbm_comp_ghost_face;

/* Counters per edge patch, summed over the steps: 6 faces x (mass, momentum x, y, z) as
 * double-double (hi, lo). */
#define LBM_COMP_EDGE_TALLY 48
/* Counters per band patch, summed over the steps: (mass, momentum x, y, z) as double-double
 * (hi, lo). */
#define LBM_COMP_BAND_TALLY 8
/* Time integrals of a matched cell: 3 axes x (rho', u_x', u_y', u_z', p'). */
#define LBM_COMP_PML_VALUES 15

/* Tables and state of the open boundaries of a level. Host pointers for the CPU entry
 * point; lbm_gpu_comp_open holds device copies.
 *   touch bits of a patch: bit 2 a + s set when the patch lies at face 2 a + s of the box
 *   (s = 0 below, 1 above) and that face is not periodic.
 *   edge patches: patches of the box with a touch bit, for the face counters;
 *   band patches: patches of the box with a cell inside an absorbing or a matched layer. */
typedef struct lbm_comp_open_view {
    const lbm_comp_ghost* ghosts; /* every boundary cell */
    uint64_t n_ghosts;
    const lbm_comp_ghost_face* gfaces;
    uint64_t n_gfaces;
    const lbm_patch_t* edge;
    const uint8_t* edge_touch;
    uint64_t n_edge;
    double* edge_tally;   /* [n_edge][LBM_COMP_EDGE_TALLY], running sums, TALLY adds */
    int64_t* edge_energy; /* [n_edge][6][2]: energy into the box per face, int128 (lo, hi) */
    const lbm_patch_t* band;
    const uint8_t* band_touch;
    uint64_t n_band;
    const int64_t* band_slot; /* [n_patches]: the band slot of a patch, -1 when none */
    const double* absorb;     /* [B][64] strength of the absorbing layers, or null */
    const double* match;      /* [B][3][64] strength of the matched band of each axis, or null */
    double* integral;         /* [B][64][15] time integrals (with match) */
    double* scratch;          /* [B][64][15] */
    double* aux;              /* [B][64][15] */
    double* change;           /* [B][2][64] changes of E (f64) and A of the matched layer */
    int64_t* absorb_e;        /* [B][64] change of E of the absorbing layer */
    uint8_t* status;          /* [B][64] */
    double* band_tally;       /* [B][LBM_COMP_BAND_TALLY], running sums, BAND adds */
    int64_t* band_energy;     /* [B][2]: energy the layers added, int128 (lo, hi), running
                                 sums, BAND_ENERGY adds */
} lbm_comp_open_view;

/* Stages, and what one unit of their range is. */
enum lbm_comp_open_stage {
    LBM_COMP_OPEN_MACRO = 0,         /* ghosts: M of the boundary cells (spec 14.2) */
    LBM_COMP_OPEN_SEND_OPEN = 1,     /* ghosts: populations of the first layer of open faces */
    LBM_COMP_OPEN_SEND_SYMMETRY = 2, /* ghosts: the same of symmetry faces (spec 14.3) */
    LBM_COMP_OPEN_BAND = 3,          /* band patches: absorbing then matched layer on the
                                        post-collision values and on A (spec 14.8, 14.9) */
    LBM_COMP_OPEN_PML_COPY = 4,      /* band patches: scratch = integral */
    LBM_COMP_OPEN_PML_ADVECT = 5,    /* band patches, arg 3 a + b: transport of the integrals of
                                        axis a along b with the target flow */
    LBM_COMP_OPEN_PML_SMOOTH = 6,    /* band patches: smoothing along each band's normal */
    LBM_COMP_OPEN_PML_D2 = 7,        /* band patches, arg b: second difference along b to aux */
    LBM_COMP_OPEN_PML_FILTER = 8,    /* band patches, arg b: fourth-difference filter along b */
    LBM_COMP_OPEN_PML_LEAK = 9,      /* band patches: leak, then this step's deviation added */
    LBM_COMP_OPEN_FLUX = 10,         /* gfaces: energy flux of the -side boundary faces */
    LBM_COMP_OPEN_BAND_ENERGY = 11,  /* band patches: the layers' changes of E and A */
    LBM_COMP_OPEN_TALLY = 12         /* edge patches: face counters (spec 14.5) */
};

/* One stage on units [begin, end) of its list (CPU). */
int32_t lbm_cpu_comp_open_stage(const lbm_comp_view* level, const lbm_comp_open_view* open,
                                const lbm_comp_params* params,
                                const lbm_comp_open_params* oparams, int32_t stage, int32_t arg,
                                uint64_t begin, uint64_t end);

/* The tables and state of `open` on the device of `level` (blocking copies; `band_slot` has
 * the level's n_patches entries). The integrals and the counters start as `open` holds them
 * (zero where its pointer is null); the other state buffers need no start value. */
typedef struct lbm_gpu_comp_open lbm_gpu_comp_open;
int32_t lbm_gpu_comp_open_create(lbm_gpu_comp* level, const lbm_comp_open_view* open,
                                 lbm_gpu_comp_open** out_open);
int32_t lbm_gpu_comp_open_destroy(lbm_gpu_comp_open* open);
/* One stage on its whole list, queued on the level's stream. */
int32_t lbm_gpu_comp_open_stage(lbm_gpu_comp* level, lbm_gpu_comp_open* open,
                                const lbm_comp_params* params,
                                const lbm_comp_open_params* oparams, int32_t stage, int32_t arg);

enum lbm_comp_open_buffer {
    LBM_COMP_OPEN_BUF_EDGE_TALLY = 0,  /* double [n_edge][48] */
    LBM_COMP_OPEN_BUF_EDGE_ENERGY = 1, /* int64 [n_edge][12] */
    LBM_COMP_OPEN_BUF_BAND_TALLY = 2,  /* double [B][8] */
    LBM_COMP_OPEN_BUF_BAND_ENERGY = 3, /* int64 [B][2] */
    LBM_COMP_OPEN_BUF_INTEGRAL = 4     /* double [B][64][15] */
};
/* Blocking copy of a whole buffer (on the level's stream). */
int32_t lbm_gpu_comp_open_download(lbm_gpu_comp* level, lbm_gpu_comp_open* open,
                                   int32_t buffer, void* host);
int32_t lbm_gpu_comp_open_upload(lbm_gpu_comp* level, lbm_gpu_comp_open* open, int32_t buffer,
                                 const void* host);

/* BEGIN AMR pool block (docs/spec/amr_pool.md 14.23, C-D31; coordinator approved 2026-12-08)
 * The GPU open boundaries for a level given by its device view `on` (device pointers, the
 * layout of its next step, the range word, n_patches that of the tables), the device it is on
 * and the cudaStream_t `stream` the stages are queued on and the copies wait for: the patch
 * pool keeps its own slot buffers and has no lbm_gpu_comp. As the functions above. */
int32_t lbm_gpu_comp_open_create_view(const lbm_comp_view* on, int32_t device, void* stream,
                                      const lbm_comp_open_view* open,
                                      lbm_gpu_comp_open** out_open);
int32_t lbm_gpu_comp_open_stage_view(const lbm_comp_view* on, int32_t device, void* stream,
                                     lbm_gpu_comp_open* open, const lbm_comp_params* params,
                                     const lbm_comp_open_params* oparams, int32_t stage,
                                     int32_t arg);
int32_t lbm_gpu_comp_open_download_view(lbm_gpu_comp_open* open, int32_t device, void* stream,
                                        int32_t buffer, void* host);
int32_t lbm_gpu_comp_open_upload_view(lbm_gpu_comp_open* open, int32_t device, void* stream,
                                      int32_t buffer, const void* host);
/* END AMR pool block */

#ifdef __cplusplus
}
#endif
