// C ABI of the cut-cell wall and wall model kernels (docs/spec/wall_kernel.md). Same
// conventions as lbm_capi.h: int32_t status, lbm_last_error(); mirrored in
// crates/lbm-kernels/src/wall_ffi.rs.
//
// W0: the deterministic math of the wall model (lbm/wall.h), evaluated element by element
// on either device for the bit comparison between the CPU, the GPU and the Rust version.
// W1: a level of wall nodes (the table of wall_kernel.md section 3, built by
// lbm_wall::WallSim::kernel_table) with its own buffers, stepped stage by stage
// (lbm/wall_step.h), two F buffers, fp64.
// W2: the same on the buffers of a regular level. W3a: F slots in fp64 or fx64 "store only"
// storage with fp64 arithmetic, or the integer path (LBM_STORAGE_INT64, lbm/wall_step_int.h).
// W3b: on a level with one F buffer (AA pattern).
// W5: the reflection of the wall elements (docs/spec/wall.md 5.2): the surfel arrays of the
// table, reflected in stage REFLECT before the nodes.
// W4b: the wall stages of the compressible kernels (wall_kernel.md 8.9) on a compressible level
// (lbm_comp.h), lbm/wall_comp_step.h.
#pragma once

#include "lbm_capi.h"
#include "lbm_comp.h"

#ifdef __cplusplus
extern "C" {
#endif

// Function numbers of lbm_*_wall_math_eval (lbm::wall::MathFn).
enum {
    LBM_WALL_MATH_EXP = 0,        // det_exp(x)
    LBM_WALL_MATH_LN = 1,         // det_ln(x)
    LBM_WALL_MATH_U_PLUS = 2,     // Spalding u+ at y+ = x
    LBM_WALL_MATH_EDDY_RATIO = 3, // Spalding dy+/du+ - 1 at y+ = x
    LBM_WALL_MATH_U_TAU = 4,      // friction velocity, inputs (u, y, nu) per value
    LBM_WALL_MATH_ASIN = 5        // det_asin(x) (the compressible wall law, wall_kernel.md 8.6)
};

// out[i] = function `fn` of in[i * k .. i * k + k] for i < n, with k = 3 for
// LBM_WALL_MATH_U_TAU and 1 otherwise; Spalding's constants kappa and b.
int32_t lbm_cpu_wall_math_eval(int32_t fn, double kappa, double b, const double* in, double* out,
                               uint32_t n);
int32_t lbm_gpu_wall_math_eval(int32_t device, int32_t fn, double kappa, double b,
                               const double* in, double* out, uint32_t n);

// ---------------------------------------------------------------- W1: wall-node level

// The wall-node table (docs/spec/wall_kernel.md section 3; lbm::wall::Table). Host arrays;
// the create functions copy them. n = n_nodes.
typedef struct lbm_wall_table {
    int64_t n_nodes;
    int64_t n_patches;   // patches of the level's F and M buffers
    int64_t n_secondary; // nodes of the secondary buffers
    int64_t n_links;     // entries of in_node, in_w
    int64_t n_collected; // entries of col_dir, col_vol, col_uw
    int64_t n_edges;     // entries of adj_node, adj_h
    int64_t n_rows;      // rows of uw
    const int64_t* node_slot;  // [n]: patch * 64 + cell, or -1 - (secondary node)
    const uint8_t* kind;       // [n]: LBM_WALL_KIND_* bits
    const uint8_t* in_case;    // [n][27]: LBM_WALL_IN_*
    const int64_t* in_start;   // [n * 27 + 1]
    const int64_t* in_node;    // [n_links]: sending table node
    const double* in_w;        // [n_links]: O / V
    const double* refl_w;      // [n][27]: C_opp(q) / V, 0 where nothing is collected
    const int64_t* col_start;  // [n + 1]
    const uint8_t* col_dir;    // [n_collected]: collected direction p, ascending per node
    const double* col_vol;     // [n_collected]: C_p
    const uint32_t* col_uw;    // [n_collected]: wall velocity row of 5.1
    const uint32_t* uw_node;   // [n]: wall velocity row of 5.2
    const double* uw;          // [n_rows][3]
    const double* geom;        // [n][7]: W, M_xx, M_yy, M_zz, M_xy, M_xz, M_yz
    const double* frame;       // [n][9]: n, t1, t2
    const double* cap_inv;     // [n][3]: P(n)^-1 in (t1, t2) as 11, 12, 22 (spec 5.2)
    const double* wall_y;      // [n]: max(y, 0)
    const double* area;        // [n]: max(A, 0)
    const int64_t* sample_ref; // [n]: storage of the sampling node
    const double* sample_y;    // [n]
    const int64_t* grad_ref;   // [n][6]: storage of the gradient neighbour (2 axis + side)
    const uint32_t* grad_wall; // [n][6]: wall velocity row, LBM_WALL_NO_WALL for a node
    const double* mass_g;      // [n][3]
    const double* mass_vbar;   // [n]
    const int64_t* adj_start;  // [n + 1]
    const int64_t* adj_node;   // [n_edges]: neighbour table node, -1 for an open boundary
    const double* adj_h;       // [n_edges][3]
    const int64_t* out_slot;   // [n][27]: patch slot of a regular target cell, -1 for none
    // Wall elements (docs/spec/wall.md 5.2; nodes of kind LBM_WALL_KIND_SURFEL). A table
    // without them has n_surfels = 0, sf_start = {0}, nd_start all zero, node_surfel all -1.
    int64_t n_surfels;
    int64_t n_surfel_entries;  // entries of sf_node, sf_dir, sf_vol
    int64_t n_node_entries;    // entries of nd_surfel, nd_dir, nd_vol
    const int64_t* sf_owner;   // [n_surfels]: table node whose wall the surfel is
    const double* sf_normal;   // [n_surfels][3]: unit normal into the fluid
    const double* sf_area;     // [n_surfels]: wall area
    const int64_t* sf_start;   // [n_surfels + 1]
    const int64_t* sf_node;    // [n_surfel_entries]: table node the overlap belongs to
    const uint8_t* sf_dir;     // [n_surfel_entries]: direction p
    const double* sf_vol;      // [n_surfel_entries]: overlap volume
    const int64_t* nd_start;   // [n + 1]
    const int64_t* nd_surfel;  // [n_node_entries]: surfel the node gives the overlap to
    const uint8_t* nd_dir;     // [n_node_entries]: direction p
    const double* nd_vol;      // [n_node_entries]: overlap volume
    const int64_t* node_surfel; // [n]: surfel of the node's own wall, -1 for none
    // The node's cell in cells of the level, in the frame of the patch origins (origin * 4 +
    // cell; a node of a cut cell's secondary buffer has its cell's): the position of the body
    // force, x = (node_cell + 1/2) 2^-l (docs/spec/force.md 2.4, F-D2).
    const int32_t* node_cell;   // [n][3]
} lbm_wall_table;

#define LBM_WALL_NO_WALL 0xffffffffu

enum {
    LBM_WALL_KIND_COLLECT = 1,
    LBM_WALL_KIND_WALL_MODEL = 2,
    LBM_WALL_KIND_WALL_LAW = 4,
    LBM_WALL_KIND_CUT = 8,
    LBM_WALL_KIND_MASS = 16,
    LBM_WALL_KIND_SURFEL = 32
};

enum { LBM_WALL_IN_REGULAR = 0, LBM_WALL_IN_COPY = 1, LBM_WALL_IN_REFLECT = 2, LBM_WALL_IN_SUM = 3 };

// Parameters of a stage: those of the collision (lbm::Params), Spalding's constants and
// the storage of the F slots (patch and secondary), as lbm_params has them. The calls on the
// wall level's own buffers (lbm_wall_*_stage) take LBM_STORAGE_FP64 only; zero-filled = fp64.
typedef struct lbm_wall_params {
    double nu;
    double r_zeta;
    double omega2;
    double sigma;
    double c_wale;
    lbm_force_step force; // as lbm_params::force (docs/spec/force.md 2.4)
    int32_t use_grad;
    int32_t storage;  // LBM_STORAGE_FP64, _FX64 (store only) or _INT64, as the level's
    double kappa;
    double b;
    int32_t frac;     // fractional bits of LBM_STORAGE_FX64 and _INT64 (= int_consts->s), 1..63
    // LBM_WALL_AA_NONE on a level with two F buffers; on a level with one (W3b), the parity of
    // the step: LBM_WALL_AA_EVEN or LBM_WALL_AA_ODD (docs/spec/layout.md section 8).
    int32_t aa_step;
    // LBM_STORAGE_INT64: the constants of the integer kernel (lbm_params::int_consts); the
    // fp64 fields above other than kappa and b are then not used. Null otherwise.
    const lbm_int_consts* int_consts;
    // LBM_STORAGE_INT64, CPU: the range bits of the call are OR-ed into *overflow (may be
    // null). The GPU ORs them into the level's record (lbm_gpu_range_flags).
    uint32_t* overflow;
} lbm_wall_params;

enum { LBM_WALL_AA_NONE = 0, LBM_WALL_AA_EVEN = 1, LBM_WALL_AA_ODD = 2 };

// Stages (lbm::wall::Stage) and the exchange of the two F buffers.
enum {
    LBM_WALL_STAGE_MACRO = 1,
    LBM_WALL_STAGE_WALL_FUNCTION = 2,
    LBM_WALL_STAGE_COLLIDE = 3,
    LBM_WALL_STAGE_REFLECT = 4,
    LBM_WALL_STAGE_MASS = 5,
    LBM_WALL_STAGE_GATHER = 6,
    LBM_WALL_STAGE_SWAP = 7
};

// Buffers of lbm_wall_*_set and lbm_wall_*_get, in table-node order with the given number
// of values per node.
enum {
    LBM_WALL_BUF_F = 0,        // 27: F at time t (the source buffer)
    LBM_WALL_BUF_F_DST = 1,    // 27: F at time t + 1 (the destination buffer)
    LBM_WALL_BUF_M = 2,        // 4: drho, ux, uy, uz
    LBM_WALL_BUF_POST = 3,     // 27
    LBM_WALL_BUF_REFL = 4,     // 27
    LBM_WALL_BUF_U_TAU = 5,    // 1
    LBM_WALL_BUF_T_DIR = 6,    // 3
    LBM_WALL_BUF_X = 7,        // 3
    LBM_WALL_BUF_EXCHANGE = 8, // 3
    LBM_WALL_BUF_FRICTION = 9, // 3
    LBM_WALL_BUF_DM = 10,      // 1
    LBM_WALL_BUF_DRHO = 11,    // 1
    LBM_WALL_BUF_NU_T = 12,    // 1
    // 1: integer path: the rounding remainder K6 carries to the next step, in units of
    // 2^-frac, |r| <= 1/2 (docs/spec/wall_kernel.md 9.2). Part of the state; zero at creation.
    LBM_WALL_BUF_CARRY = 13
};

typedef struct lbm_wall_cpu lbm_wall_cpu;
typedef struct lbm_wall_gpu lbm_wall_gpu;

// A level of wall nodes: the table (checked and copied) and zeroed buffers.
int32_t lbm_wall_cpu_create(const lbm_wall_table* table, lbm_wall_cpu** out);
int32_t lbm_wall_cpu_destroy(lbm_wall_cpu* level);
// values = n_nodes * (values per node of buf).
int32_t lbm_wall_cpu_set(lbm_wall_cpu* level, int32_t buf, const double* src, uint64_t values);
int32_t lbm_wall_cpu_get(const lbm_wall_cpu* level, int32_t buf, double* dst, uint64_t values);
// One stage on the table nodes [begin, end); LBM_WALL_STAGE_SWAP ignores the range. With wall
// elements, LBM_WALL_STAGE_REFLECT first reflects every surfel (whatever the range), then the
// nodes of the range: call it once with the whole range.
int32_t lbm_wall_cpu_stage(lbm_wall_cpu* level, int32_t stage, const lbm_wall_params* params,
                           uint64_t begin, uint64_t end);

int32_t lbm_wall_gpu_create(int32_t device, const lbm_wall_table* table, lbm_wall_gpu** out);
int32_t lbm_wall_gpu_destroy(lbm_wall_gpu* level);
int32_t lbm_wall_gpu_set(lbm_wall_gpu* level, int32_t buf, const double* src, uint64_t values);
int32_t lbm_wall_gpu_get(const lbm_wall_gpu* level, int32_t buf, double* dst, uint64_t values);
// One stage on all table nodes.
int32_t lbm_wall_gpu_stage(lbm_wall_gpu* level, int32_t stage, const lbm_wall_params* params);

// ---------------------------------------------------------------- W2: on a regular level
//
// The wall level on the F and M buffers of a regular level of n_patches patches (two
// buffers, fp64 arithmetic) instead of its own: the regular level holds the first nodes (patch
// slots), the wall level its node buffers and the secondary nodes. Every call names the
// regular level; the wall level's own patch buffers are then never allocated. Do not mix
// these calls with lbm_wall_*_set, _get and _stage on one wall level.
//
// One step (docs/spec/wall_kernel.md section 4), with the level's wall_mask set to the first
// nodes of the table (bit node_slot & 63 of word node_slot >> 6 for node_slot >= 0):
//   phase (a) of the level (all patches); stages MACRO, WALL_FUNCTION;
//   phase (b) of the level (all patches; it skips the masked cells); stage COLLIDE;
//   stages REFLECT, MASS, GATHER; swap of the level's F buffers and stage SWAP.
// COLLIDE writes other slots than phase (b) and may run before it or beside it.

// As lbm_wall_cpu_set and _get, with F (F_src of `on`), F_DST (F_dst of `on`) and M (M of
// `on`) of the first nodes in the buffers of `on`. set_on writes on->f_src for F. The F
// slots of `on` and of the secondary nodes are in `storage` (with `frac`), as in the stages,
// and so is M with LBM_STORAGE_INT64 (int64 of the small format); the values passed are fp64
// (lbm_cpu_encode and _decode).
int32_t lbm_wall_cpu_set_on(lbm_wall_cpu* level, const lbm_level_view* on, int32_t storage,
                            int32_t frac, int32_t buf, const double* src, uint64_t values);
int32_t lbm_wall_cpu_get_on(const lbm_wall_cpu* level, const lbm_level_view* on,
                            int32_t storage, int32_t frac, int32_t buf, double* dst,
                            uint64_t values);
// One stage on the table nodes [begin, end) with the buffers of `on`; LBM_WALL_STAGE_SWAP
// exchanges the secondary buffers only (swap on's F buffers with it).
int32_t lbm_wall_cpu_stage_on(lbm_wall_cpu* level, const lbm_level_view* on, int32_t stage,
                              const lbm_wall_params* params, uint64_t begin, uint64_t end);

// The same on a GPU level of the same device. set_on and get_on wait for the level's stream
// and return when done; stage_on queues the stage on the level's stream and returns
// (lbm_gpu_sync reports its errors). LBM_WALL_STAGE_SWAP goes with lbm_gpu_swap(on).
int32_t lbm_wall_gpu_set_on(lbm_wall_gpu* level, lbm_gpu_level* on, int32_t storage,
                            int32_t frac, int32_t buf, const double* src, uint64_t values);
int32_t lbm_wall_gpu_get_on(lbm_wall_gpu* level, lbm_gpu_level* on, int32_t storage,
                            int32_t frac, int32_t buf, double* dst, uint64_t values);
int32_t lbm_wall_gpu_stage_on(lbm_wall_gpu* level, lbm_gpu_level* on, int32_t stage,
                              const lbm_wall_params* params);

// ---------------------------------------------------------------- W3b: one-buffer levels
//
// The wall level on a level with one F buffer (AA pattern, docs/spec/layout.md section 8;
// docs/spec/wall_kernel.md section 7). The F of every node, first nodes included, is then in
// two node buffers of the wall level ([n_nodes][27] in the storage of the stages), exchanged
// by LBM_WALL_STAGE_SWAP; the level's F holds at the cells of the first nodes only the values
// passed to and from regular cells. M is where it is on a two-buffer level. With the level's
// wall mask set (lbm_level_view::wall_mask, lbm_gpu_aa_level_set_wall_mask) both one-buffer
// phases skip the marked cells, and stage MACRO writes M of every node.
//
// One step of parity t (aa_step = LBM_WALL_AA_EVEN for an even step, _ODD for an odd one):
//   phase (a) of the level; stages MACRO, WALL_FUNCTION;
//   phase (b) of the level; stage COLLIDE (writes other places, may run before or beside it);
//   stages REFLECT, MASS, GATHER; the level's parity flips; stage SWAP.
//
// set_aa(level, 1) allocates the node buffers, zeroed, and puts the wall level in AA mode;
// set_aa(level, 0) frees them. In AA mode the _on calls take a one-buffer level (on the CPU
// the view's f_src is its F; f_dst is not used) and stages with aa_step EVEN or ODD; set_on
// and get_on then put F (and F_DST, the other node buffer) in the node buffers, not on the
// level, and the other buffers as before. Not in AA mode they take aa_step NONE. The GPU
// takes a one-buffer level through the _aa calls, which need AA mode; the others refuse it.
int32_t lbm_wall_cpu_set_aa(lbm_wall_cpu* level, int32_t on);
int32_t lbm_wall_gpu_set_aa(lbm_wall_gpu* level, int32_t on);
int32_t lbm_wall_gpu_set_on_aa(lbm_wall_gpu* level, lbm_gpu_aa_level* on, int32_t storage,
                               int32_t frac, int32_t buf, const double* src, uint64_t values);
int32_t lbm_wall_gpu_get_on_aa(lbm_wall_gpu* level, lbm_gpu_aa_level* on, int32_t storage,
                               int32_t frac, int32_t buf, double* dst, uint64_t values);
int32_t lbm_wall_gpu_stage_on_aa(lbm_wall_gpu* level, lbm_gpu_aa_level* on, int32_t stage,
                                 const lbm_wall_params* params);

// ---------------------------------------------------------------- W4b: compressible kernels
//
// The wall stages of the compressible kernels (docs/spec/wall_kernel.md 8.9) on a compressible
// level (lbm_comp_view of lbm_comp.h): the table of section 3 (lbm_wall_table, built by
// lbm_wall::sim::comp::CompWallSim::kernel_table) with the compressible part below. A masked
// cell i is table node i below n_nodes and ring cell i - n_nodes above. The total energy
// (LBM_COMP_ENERGY_TOTAL), gamma != 1, gradients on. The level's wall mask holds the first nodes
// of the table, the ring cells and the solid cells (the passes skip them). Any storage of the
// level: on fx64 slots and on the integer path (LBM_STORAGE_INT64, wall_kernel.md 8.10) the table
// nodes compute in fp64 on Fx64 slots and record R5 of what they write into F in the level's
// range word; the ring cells take the integer cell functions.
//
// One step: macro pass (sync); stages MACRO, WALL_FUNCTION, COLLIDE, REFLECT, GATHER; collision
// pass; stage FLUX; flux pass; stage ENERGY and the energy pass (either order); the level's swap
// and stage SWAP. With the Spalart-Allmaras model (lbm_comp_params.sa) stage WALL_FUNCTION
// writes the given nu~ of the nodes that do not solve it and stage COLLIDE advances the others
// (M of every masked cell and of the cells within two cells of a ring cell must be written
// before stage COLLIDE, as for the collision). A level with one F buffer (AA) needs a wall level created with aa = 1: the F
// of every table node is then in its two node buffers.
typedef struct lbm_wall_comp_table {
    int64_t n_ring;   // ring cells
    int64_t n_mixed;  // mixed faces
    int64_t n_links;
    int64_t n_behind; // entries of lk_bh_ref, lk_bh_w
    int64_t n_ahead;  // entries of lk_ah_ref, lk_ah_w
    int64_t n_slots;  // mixing slots of the wall elements
    int64_t n_items;  // entries of eg_item
    const double* volume;       // [n_nodes]: V of the table node (E holds V E)
    const int64_t* ring_slot;   // [n_ring]: patch * 64 + cell
    const int64_t* ring_face;   // [n_ring][3]: +x, +y, +z face: -1 none, -2 plain, else mixed face
    const double* mf_keep;      // [n_mixed]: share of conduction and anti-diffusion of the face
    const uint8_t* mf_excl;     // [n_mixed][27]: path subsets a link counts (bit per subset)
    const int64_t* lk_a;        // [n_links]: masked cell of the start
    const int64_t* lk_b;        // [n_links]: masked cell of the end
    const uint8_t* lk_q;        // [n_links]: direction (upper half)
    const double* lk_o;         // [n_links]: open volume
    const int64_t* lk_bh_start; // [n_links + 1]
    const int64_t* lk_bh_ref;   // [n_behind]: storage of a node in the cell a - c_q
    const double* lk_bh_w;      // [n_behind]: its share
    const int64_t* lk_ah_start; // [n_links + 1]
    const int64_t* lk_ah_ref;   // [n_ahead]: storage of a node in the cell b + c_q
    const double* lk_ah_w;      // [n_ahead]
    const int64_t* mx_start;    // [n_surfels + 1]
    const int64_t* mx_node;     // [n_slots]: table node, ascending within a surfel
    const int64_t* sf_slot;     // [n_surfel_entries]: mixing slot of the overlap
    const int64_t* eg_start;    // [n_nodes + n_ring + 1]
    const int64_t* eg_item;     // [n_items]: 4 k + kind (0 link k in, 1 out, 2 slot k in, 3 out)
    // The Spalart-Allmaras model (docs/spec/turbulence.md 9.4): sa = 1 with the four arrays
    // below, 0 without them (null). A stage with lbm_comp_params.sa set needs them.
    // The k-omega SST model (14.5): sa = 2 with the same arrays; a table node is of class 0 (k and
    // omega of the log layer at its wall distance, also without a wall function: the viscous
    // value then), 2, 3 or 4.
    int64_t sa;
    const uint8_t* sa_class;    // [sa * n_nodes]: 0 nu~ given as kappa u_tau sqrt(rho_w / rho) d,
                                // 1 given on the curve of the sampling node, 2 solved with the
                                // cubic stencil, 3 quadratic, 4 upwind over the gradient
                                // neighbours, 5 quadratic with the wall curve of the node in
                                // the cells that are not full
    const uint8_t* sa_ring;     // [sa * n_ring]: 2, 3 or 4 of the ring cells
    const double* sa_dist;      // [sa * n_nodes]: wall distance of the node, cells
    const uint32_t* sa_full;    // [sa * n_nodes]: bit (dx + 1) + 3 (dy + 1) + 9 (dz + 1) set
                                // where the cell at that offset is full (class 5)
} lbm_wall_comp_table;

// Parameters of a stage: the compressible level's and Spalding's constants.
typedef struct lbm_wall_comp_params {
    lbm_comp_params comp;
    double kappa;
    double b;
} lbm_wall_comp_params;

enum {
    LBM_WALL_COMP_STAGE_MACRO = 1,
    LBM_WALL_COMP_STAGE_WALL_FUNCTION = 2,
    LBM_WALL_COMP_STAGE_COLLIDE = 3,
    LBM_WALL_COMP_STAGE_REFLECT = 4,
    LBM_WALL_COMP_STAGE_GATHER = 5,
    LBM_WALL_COMP_STAGE_FLUX = 6,
    LBM_WALL_COMP_STAGE_ENERGY = 7,
    LBM_WALL_COMP_STAGE_SWAP = 8
};

// Buffers of lbm_wall_comp_*_set and _get: per table node in table order with the given
// number of values, unless noted. F, F_DST, M, A and E of first nodes are the level's (F_src,
// F_dst), of secondary nodes the wall level's; in AA mode F and F_DST are the node buffers.
// E, LINK_FLUX and MIX_FLUX are int64 (V E in units of 2^-60), the others fp64, except F and
// F_DST: the raw slots in the level's storage (fp64, or the int64 of Fx64).
enum {
    LBM_WALL_COMP_BUF_F = 0,          // 27
    LBM_WALL_COMP_BUF_F_DST = 1,      // 27
    LBM_WALL_COMP_BUF_M = 2,          // 8: drho, ux, uy, uz, theta, A, rho^(gamma - 1), nu~
    LBM_WALL_COMP_BUF_A = 3,          // 1
    LBM_WALL_COMP_BUF_E = 4,          // 1, int64
    LBM_WALL_COMP_BUF_POST = 5,       // 27
    LBM_WALL_COMP_BUF_REFL = 6,       // 27
    LBM_WALL_COMP_BUF_U_TAU = 7,      // 1
    LBM_WALL_COMP_BUF_T_DIR = 8,      // 3
    LBM_WALL_COMP_BUF_EXCHANGE = 9,   // 3
    LBM_WALL_COMP_BUF_FRICTION = 10,  // 3
    LBM_WALL_COMP_BUF_NU_T = 11,      // 1
    LBM_WALL_COMP_BUF_TAU_W = 12,     // 1 (8.6)
    LBM_WALL_COMP_BUF_RHO_W = 13,     // 1
    LBM_WALL_COMP_BUF_NU_W = 14,      // 1
    LBM_WALL_COMP_BUF_THETA_W = 15,   // 1
    LBM_WALL_COMP_BUF_U_S = 16,       // 1
    LBM_WALL_COMP_BUF_RING_NU_T = 17, // 1 per ring cell
    LBM_WALL_COMP_BUF_LINK_FLUX = 18, // 1 per link, int64
    LBM_WALL_COMP_BUF_MIX_FLUX = 19,  // 2 per mixing slot (em, ew), int64
    LBM_WALL_COMP_BUF_NT = 20,        // 1: nu~ of the Spalart-Allmaras model (first nodes: the
                                      // level's nt, which must not be null)
    LBM_WALL_COMP_BUF_STRESS = 21,    // 4: wall stress given to the node (wall_column.md): tau
                                      // and its direction, lattice units; tau < 0 (as made):
                                      // the wall law's
    LBM_WALL_COMP_BUF_OMEGA = 22,     // 1: omega of the k-omega SST model, whose k is buffer NT
                                      // (first nodes: the level's sst, which must not be null)
    LBM_WALL_COMP_BUF_SF = 23         // 1: S F2 of that model; as OMEGA
};

typedef struct lbm_wall_comp_cpu lbm_wall_comp_cpu;

// Bytes of the arrays of a level made from the two tables (the copies of the tables' arrays and
// the level's buffers); only the counts of the tables are read. lbm_wall_comp_gpu_create takes
// just this much of its device (amr_pool.md 14.49, C-D79).
int32_t lbm_wall_comp_level_bytes(const lbm_wall_table* table, const lbm_wall_comp_table* comp,
                                  int32_t aa, uint64_t* out);

// The tables (checked and copied) and zeroed buffers; aa = 1 for a level with one F buffer.
int32_t lbm_wall_comp_cpu_create(const lbm_wall_table* table, const lbm_wall_comp_table* comp,
                                 int32_t aa, lbm_wall_comp_cpu** out);
int32_t lbm_wall_comp_cpu_destroy(lbm_wall_comp_cpu* level);
// values = entries * width of buf; src and dst hold doubles, or int64 for the int64 buffers.
int32_t lbm_wall_comp_cpu_set(lbm_wall_comp_cpu* level, const lbm_comp_view* on, int32_t buf,
                              const void* src, uint64_t values);
int32_t lbm_wall_comp_cpu_get(const lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                              int32_t buf, void* dst, uint64_t values);
// One stage on everything it covers, on the calling thread.
int32_t lbm_wall_comp_cpu_stage(lbm_wall_comp_cpu* level, const lbm_comp_view* on, int32_t stage,
                                const lbm_wall_comp_params* params);

// The view of a GPU compressible level (device pointers, the layout of its next step, the range
// word), its device and its stream (a cudaStream_t), for the GPU wall stages. Defined in
// comp_gpu.cu (block "wall nodes").
int32_t lbm_gpu_comp_view(lbm_gpu_comp* level, lbm_comp_view* out, int32_t* out_device,
                          void** out_stream);

typedef struct lbm_wall_comp_gpu lbm_wall_comp_gpu;

// As the CPU functions, with the tables on `device` and the level `on` on the same device. The
// transfers wait for the level's stream; a stage is queued on it.
int32_t lbm_wall_comp_gpu_create(int32_t device, const lbm_wall_table* table,
                                 const lbm_wall_comp_table* comp, int32_t aa,
                                 lbm_wall_comp_gpu** out);
int32_t lbm_wall_comp_gpu_destroy(lbm_wall_comp_gpu* level);
int32_t lbm_wall_comp_gpu_set(lbm_wall_comp_gpu* level, lbm_gpu_comp* on, int32_t buf,
                              const void* src, uint64_t values);
int32_t lbm_wall_comp_gpu_get(lbm_wall_comp_gpu* level, lbm_gpu_comp* on, int32_t buf, void* dst,
                              uint64_t values);
int32_t lbm_wall_comp_gpu_stage(lbm_wall_comp_gpu* level, lbm_gpu_comp* on, int32_t stage,
                                const lbm_wall_comp_params* params);

// BEGIN AMR pool block (docs/spec/amr_pool.md 14.21; coordinator approved 2026-12-08)
// As the three functions above for a level given by its device view `on` (device pointers, the
// layout of its next step, the range word; n_patches that of the wall table), the device it is
// on and the cudaStream_t `stream` the stages are queued on and the transfers wait for. The
// patch pool keeps its own slot buffers and has no lbm_gpu_comp.
int32_t lbm_wall_comp_gpu_set_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                   int32_t device, void* stream, int32_t buf, const void* src,
                                   uint64_t values);
int32_t lbm_wall_comp_gpu_get_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                   int32_t device, void* stream, int32_t buf, void* dst,
                                   uint64_t values);
int32_t lbm_wall_comp_gpu_stage_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                     int32_t device, void* stream, int32_t stage,
                                     const lbm_wall_comp_params* params);
// END AMR pool block

// Several devices (docs/spec/wall_kernel.md 8.11). A device runs the stages on its part of the
// table (lbm_wall::CompWallSim::kernel_table_split): its own masked cells and those of other
// devices it repeats, in tier order. Tiers: table nodes [0, n_own) are its own and take every
// stage, [n_own, n_col) take MACRO, WALL_FUNCTION and COLLIDE, the rest MACRO; ring cells
// [0, ring_own) and [ring_own, ring_col) likewise (WALL_FUNCTION has none). The wall elements and
// links of a part all take their stages. A wall level starts with every entry its own (a whole
// table on one device).
int32_t lbm_wall_comp_cpu_set_tiers(lbm_wall_comp_cpu* level, int64_t n_own, int64_t n_col,
                                    int64_t ring_own, int64_t ring_col);
int32_t lbm_wall_comp_gpu_set_tiers(lbm_wall_comp_gpu* level, int64_t n_own, int64_t n_col,
                                    int64_t ring_own, int64_t ring_col);
// The persistent state of the masked cells `rows` (masked cell numbers: table node i below
// n_nodes, ring cell i - n_nodes), in the order of rows: buffer F (27 raw slots of the source
// F per table node; table nodes only), A (fp64) or E (int64), values = n_rows * width. The wall
// exchange between devices, checkpoints and recuts move them.
int32_t lbm_wall_comp_cpu_get_rows(const lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                   int32_t buf, const int64_t* rows, uint64_t n_rows, void* dst,
                                   uint64_t values);
int32_t lbm_wall_comp_cpu_set_rows(lbm_wall_comp_cpu* level, const lbm_comp_view* on, int32_t buf,
                                   const int64_t* rows, uint64_t n_rows, const void* src,
                                   uint64_t values);
int32_t lbm_wall_comp_gpu_get_rows(lbm_wall_comp_gpu* level, lbm_gpu_comp* on, int32_t buf,
                                   const int64_t* rows, uint64_t n_rows, void* dst,
                                   uint64_t values);
int32_t lbm_wall_comp_gpu_set_rows(lbm_wall_comp_gpu* level, lbm_gpu_comp* on, int32_t buf,
                                   const int64_t* rows, uint64_t n_rows, const void* src,
                                   uint64_t values);
// As the two above for a level given by its device view, device and stream (the patch pool).
int32_t lbm_wall_comp_gpu_get_rows_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                        int32_t device, void* stream, int32_t buf,
                                        const int64_t* rows, uint64_t n_rows, void* dst,
                                        uint64_t values);
int32_t lbm_wall_comp_gpu_set_rows_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                        int32_t device, void* stream, int32_t buf,
                                        const int64_t* rows, uint64_t n_rows, const void* src,
                                        uint64_t values);

// ==================== wall columns: begin (docs/spec/wall_column.md)
// On every wall element a line of fine rows normal to the wall that solves the layer the cells
// cannot hold. The columns advance after stage MACRO (and the exchange of M between devices) and
// before stage WALL_FUNCTION: they read the cells around them, give back changes of the velocity
// and nu~, and the wall stress of the nodes. The numbers are in lbm/wall_column.h; everything here
// is in lattice units of the level of the wall.
//
// The wall level keeps a list of the cells they know: refs[k] >= 0 is a patch slot of the level
// (patch * 64 + cell) that no table node lies in, refs[k] < 0 table node -1 - refs[k], and
// LBM_WALL_COMP_CELL_AWAY a cell the level does not hold. A later call replaces it.
enum {
    LBM_WALL_COMP_CELL_VALUES = 7, // drho, ux, uy, uz, theta; nu~ and 0, or k and omega (k-omega
                                   // SST, docs/spec/turbulence.md 14.5)
    LBM_WALL_COMP_CELL_BACK = 6    // change of ux, uy, uz; the new nu~ and 0, or the new k and
                                   // omega; how much of the cell is of the layer
                                   // (wall_column.md 4.2)
};
#define LBM_WALL_COMP_CELL_AWAY INT64_MIN
int32_t lbm_wall_comp_cpu_set_cells(lbm_wall_comp_cpu* level, const int64_t* refs, uint64_t n);
int32_t lbm_wall_comp_gpu_set_cells(lbm_wall_comp_gpu* level, const int64_t* refs, uint64_t n);
// What the columns read of entries [begin, end) of the list: values[k][7] of entry k (those of a
// cell away stay as they are). `values` is the array of the whole list, in the memory of the
// level's device. The GPU functions are queued on the level's stream and do not wait.
int32_t lbm_wall_comp_cpu_get_cells(const lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                    const lbm_wall_comp_params* params, uint64_t begin,
                                    uint64_t end, double* values);
int32_t lbm_wall_comp_gpu_get_cells(lbm_wall_comp_gpu* level, lbm_gpu_comp* on,
                                    const lbm_wall_comp_params* params, uint64_t begin,
                                    uint64_t end, double* values);
int32_t lbm_wall_comp_gpu_get_cells_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                         int32_t device, void* stream,
                                         const lbm_wall_comp_params* params, uint64_t begin,
                                         uint64_t end, double* values);
// The changes back[k][5] into entry k of [begin, end): M, A and nu~, and with with_f the
// populations at time t (the energy E stays). with_f = 0 for copies of another device's cells.
// Ranges that do not overlap may run on several threads at the same time.
int32_t lbm_wall_comp_cpu_put_cells(lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                    const lbm_wall_comp_params* params, uint64_t begin,
                                    uint64_t end, int32_t with_f, const double* back);
int32_t lbm_wall_comp_gpu_put_cells(lbm_wall_comp_gpu* level, lbm_gpu_comp* on,
                                    const lbm_wall_comp_params* params, uint64_t begin,
                                    uint64_t end, int32_t with_f, const double* back);
int32_t lbm_wall_comp_gpu_put_cells_view(lbm_wall_comp_gpu* level, const lbm_comp_view* on,
                                         int32_t device, void* stream,
                                         const lbm_wall_comp_params* params, uint64_t begin,
                                         uint64_t end, int32_t with_f, const double* back);
// The wall stress stress[i][4] (size, direction) into table node nodes[i] (buffer STRESS), i < n;
// both arrays in the memory of the level's device. The GPU function is queued on `stream`.
int32_t lbm_wall_comp_cpu_put_stress(lbm_wall_comp_cpu* level, const uint32_t* nodes,
                                     const double* stress, uint64_t n);
int32_t lbm_wall_comp_gpu_put_stress(lbm_wall_comp_gpu* level, void* stream,
                                     const uint32_t* nodes, const double* stress, uint64_t n);

// The columns a device works on, in its own numbers: sites (columns), shares, cells. Lists of
// owner i are the entries [start[i], start[i + 1]).
#define LBM_WALL_COLUMN_NONE 0xffffffffu
enum {
    LBM_WALL_COLUMN_FRAME = 13, // normal, two tangents, shape operator [2][2]
    LBM_WALL_COLUMN_SIDE = 8,   // edge [2], gradient [2], rotation less the identity [2][2]
    LBM_WALL_COLUMN_SHARE = 3,  // weight, offset [2]
    LBM_WALL_COLUMN_GRID = 6    // height; distance to the row below; the inverse distances to the
                                // rows below and above, of half their sum; inverse square height
};
// The turbulence model of the rows.
enum {
    LBM_WALL_COLUMN_SA = 0, // Spalart-Allmaras: a row has the velocity [2] and nu~
    LBM_WALL_COLUMN_SST = 1 // k-omega SST (docs/spec/turbulence.md 14.5): the velocity [2], k and
                            // omega
};
typedef struct lbm_wall_columns_table {
    int32_t n_rows;
    int32_t law; // 0 fixed kinematic, 1 fixed dynamic viscosity, 2 Sutherland's law
    int32_t model;    // LBM_WALL_COLUMN_SA or LBM_WALL_COLUMN_SST
    int32_t reserved; // 0
    // sites; cells whose values they read, the first n_under of them under the columns; wall
    // nodes they give the stress of; entries of the lists
    int64_t n_sites, n_cells, n_under, n_walls;
    int64_t n_sides, n_tops, n_shares, n_weights, n_entries;
    // half of the temperature given up per square of the velocity; viscosity, its reference
    // temperature, Sutherland's S and 1 + S; nu~ over nu of the stream
    double half, nu, theta_ref, suth, one_s, stream;
    // k-omega SST: k and omega of the stream, which the sustaining terms hold, and the floor of
    // the cross diffusion in F1 (> 0)
    double amb_k, amb_omega, cd_min;
    const double* grid;          // [6][n_rows]
    const double* frame;         // [n_sites][13]
    const uint8_t* ring;         // [n_sites] 0 and 1 give, 2 only solved, 3 only read; null: all
                                 // give
    const uint32_t* side_start;  // [n_sites + 1] neighbours along the wall
    const uint32_t* side_site;   // the neighbour, LBM_WALL_COLUMN_NONE where the wall ends
    const double* side;          // [n_sides][8]
    const uint32_t* top_start;   // [n_sites + 1] where the top takes its values
    const uint32_t* top_cell;
    const double* top_w;
    const uint32_t* share_start; // [n_sites + 1] the cells under a column
    const uint32_t* share_cell;
    const double* share;         // [n_shares][3]
    const double* under;         // [n_under][4] normal, volume
    const uint32_t* first_row;   // [n_under] the rows that make the mean of the cell
    const uint32_t* weight_start; // [n_under + 1]
    const double* weights;
    const uint32_t* entry_start; // [n_under + 1] the sites over a cell and their shares, ascending
    const uint32_t* entry_site;
    const uint32_t* entry_share;
    const uint32_t* wall_node;   // [n_walls] table node of the wall level
    const uint32_t* wall_site;   // its own site, or LBM_WALL_COLUMN_NONE
    const uint32_t* wall_cell;   // then the cell whose sites give its stress
} lbm_wall_columns_table;

typedef struct lbm_wall_columns_cpu lbm_wall_columns_cpu;
typedef struct lbm_wall_columns_gpu lbm_wall_columns_gpu;

// Bytes on a device of columns with the counts of `table` (its arrays are not read).
int32_t lbm_wall_columns_bytes(const lbm_wall_columns_table* table, uint64_t* out);
int32_t lbm_wall_columns_cpu_create(const lbm_wall_columns_table* table,
                                    lbm_wall_columns_cpu** out);
void lbm_wall_columns_cpu_destroy(lbm_wall_columns_cpu* columns);
int32_t lbm_wall_columns_gpu_create(const lbm_wall_columns_table* table, int32_t device,
                                    lbm_wall_columns_gpu** out);
int32_t lbm_wall_columns_gpu_destroy(lbm_wall_columns_gpu* columns);

// What the wall level reads and writes, in the memory of the device.
typedef struct lbm_wall_columns_ports {
    double* values;        // [n_cells][6], before a step
    const double* back;    // [n_under][4], after a step that was not the first
    const double* stress;  // [n_walls][4]
    const uint32_t* nodes; // [n_walls]
} lbm_wall_columns_ports;
int32_t lbm_wall_columns_cpu_ports(lbm_wall_columns_cpu* columns, lbm_wall_columns_ports* out);
int32_t lbm_wall_columns_gpu_ports(lbm_wall_columns_gpu* columns, lbm_wall_columns_ports* out);

// The state of the sites `which` (what = ROWS: rows[k][3 n_rows], the two components of the
// velocity and nu~; [4 n_rows] with k and omega), the values of the cells `which` (VALUES: [k][7])
// or, `get` alone, what a step gives the cells under the columns (GIVEN: [k][5]) and the wall
// nodes (FRICTION: [k][4]); all of them fp64. The GPU functions are ordered on `stream` and wait
// for it.
enum {
    LBM_WALL_COLUMN_ROWS = 0,
    LBM_WALL_COLUMN_VALUES = 1,
    LBM_WALL_COLUMN_GIVEN = 2,
    LBM_WALL_COLUMN_FRICTION = 3
};
int32_t lbm_wall_columns_cpu_get(const lbm_wall_columns_cpu* columns, int32_t what,
                                 const uint32_t* which, uint64_t n, void* out);
int32_t lbm_wall_columns_cpu_set(lbm_wall_columns_cpu* columns, int32_t what,
                                 const uint32_t* which, uint64_t n, const void* data);
int32_t lbm_wall_columns_gpu_get(lbm_wall_columns_gpu* columns, void* stream, int32_t what,
                                 const uint32_t* which, uint64_t n, void* out);
int32_t lbm_wall_columns_gpu_set(lbm_wall_columns_gpu* columns, void* stream, int32_t what,
                                 const uint32_t* which, uint64_t n, const void* data);

// The loops of a step in their order. START belongs to the first step of the columns alone, and
// GIVE and those after it to every other step. The elements of a loop are independent.
enum {
    LBM_WALL_COLUMN_START = 0, // sites: the rows take the stream
    LBM_WALL_COLUMN_AIR = 1,   // sites: density and pressure rise of the rows
    LBM_WALL_COLUMN_SOLVE = 2, // sites: the change of the rows
    LBM_WALL_COLUMN_ADD = 3,   // sites: the rows after the step
    LBM_WALL_COLUMN_STRESS = 4, // walls
    LBM_WALL_COLUMN_GIVE = 5,  // sites: what they give each cell under them
    LBM_WALL_COLUMN_BACK = 6,  // cells
    LBM_WALL_COLUMN_LEFT = 7,  // sites: the momentum this would add
    LBM_WALL_COLUMN_EVEN = 8,  // cells: it goes back evenly
    LBM_WALL_COLUMN_LOOPS = 9
};
int32_t lbm_wall_columns_cpu_count(const lbm_wall_columns_cpu* columns, int32_t loop,
                                   int64_t* count);
// Elements [begin, end) of a loop; ranges of one loop may run on several threads at once.
int32_t lbm_wall_columns_cpu_run(lbm_wall_columns_cpu* columns, int32_t loop, int64_t begin,
                                 int64_t end);
// The whole step, queued on `stream`.
int32_t lbm_wall_columns_gpu_step(lbm_wall_columns_gpu* columns, void* stream, int32_t first);
// ==================== wall columns: end

// ==================== ranges of a CPU stage (the host's threads): begin
// The loops of a stage, in the order lbm_wall_comp_cpu_stage() runs them: the surfels (REFLECT),
// the table nodes, the ring cells, the links (FLUX). The elements of one loop are independent
// (the GPU build runs a loop as one launch), so ranges of one loop may run on several threads at
// the same time; the loops of a stage follow one another.
enum {
    LBM_WALL_COMP_PART_SURFELS = 0,
    LBM_WALL_COMP_PART_NODES = 1,
    LBM_WALL_COMP_PART_RINGS = 2,
    LBM_WALL_COMP_PART_LINKS = 3,
    LBM_WALL_COMP_PARTS = 4
};
// The elements of loop `part` of `stage` (MACRO to ENERGY): 0 when the stage has no such loop.
int32_t lbm_wall_comp_cpu_stage_count(const lbm_wall_comp_cpu* level, int32_t stage,
                                      int32_t part, int64_t* count);
// Elements [begin, end) of loop `part` of `stage`. Every loop of the stage in the order of the
// parts, each over all of its elements once, is lbm_wall_comp_cpu_stage().
int32_t lbm_wall_comp_cpu_stage_range(lbm_wall_comp_cpu* level, const lbm_comp_view* on,
                                      int32_t stage, const lbm_wall_comp_params* params,
                                      int32_t part, int64_t begin, int64_t end);
// ==================== ranges of a CPU stage: end

#ifdef __cplusplus
}
#endif
