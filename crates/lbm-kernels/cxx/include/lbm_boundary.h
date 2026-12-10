// C ABI of the boundary passes of a level: open faces, symmetry planes, the absorbing layer
// and the counters of what crosses the boundaries (docs/spec/boundary.md). Same conventions
// as lbm_capi.h: int32_t status, plain structs mirrored by #[repr(C)] in
// crates/lbm-kernels/src/bc.rs, CPU entry points thread-safe on disjoint item ranges. The
// numerical code is lbm/boundary.h, compiled for the CPU and the GPU alike, so a pass gives
// the same bits on either device. Storage LBM_STORAGE_FP64 and LBM_STORAGE_FX64 (fp64
// arithmetic) only.
//
// The host builds tables of items in the patch numbering of the device that runs them. A
// cell is named by its cell id, patch * 64 + cell, an lbm_cell_t (64-bit, lbm_index.h); the
// indices into the tables and their lengths are 64-bit as well. Rows of the level's wall
// table stay 32-bit, as lbm_level_view.n_wall counts them. The passes of a step, in order:
//
//   macro    after phase (a): M of the boundary cells of the faces from M of the two fluid
//            cells behind them (spec section 5). The device of the fluid cell next to the
//            face and that of the boundary cell both run it, each on its own copy.
//   pml d    once M of the step is complete on the device, before the sponge pass: the
//            change d = (d rho, d u) of each cell of the matched layers (spec 8.1) from the
//            time integrals and M.
//   sponge   after phase (b), before F_dst leaves the device: the absorbing layer on the
//            values each layer cell pushed (spec section 8), by the device of the layer cell;
//            in a matched layer with its d.
//   pml      after the pml d pass: the update of the time integrals (spec 8.1), in passes.
//   finish   after the swap and the exchange, on F_src: the values that enter through the
//            open faces and symmetry planes (spec sections 4.2, 4.3) by the device of the
//            cell they enter; the links into solids, counted; the boundary cells reset to
//            rest; per patch the counters of the step (spec section 9).
#pragma once

#include "lbm_capi.h"
#include "lbm_index.h"

#ifdef __cplusplus
extern "C" {
#endif

// The rule of a face. 0: a periodic face or a wall, which has no boundary cells here.
enum lbm_bc_rule {
    LBM_BC_NONE = 0,
    LBM_BC_VELOCITY_INLET = 1,
    LBM_BC_PRESSURE_OUTLET = 2,
    LBM_BC_OUTFLOW = 3,
    LBM_BC_FAR_FIELD = 4,
    LBM_BC_SYMMETRY = 5
};

// The values of one face for one step, lattice units, frame of the domain (spec 2, 7).
typedef struct lbm_bc_face {
    double velocity[3];        // u-bar of an inlet or a far field
    double drho;               // delta-rho-bar of a pressure outlet or a far field
    double drho_step;          // g_rho: change of the density per cell along the outward normal
    double velocity_step[3];   // g_u
    double target_drho;        // target of the absorbing layer
    double target_velocity[3];
    int32_t rule;              // lbm_bc_rule
    int32_t reserved;          // 0
} lbm_bc_face;

// What a step of the passes reads besides the tables.
typedef struct lbm_bc_step {
    lbm_bc_face face[6];  // x-, x+, y-, y+, z-, z+
    int32_t storage;      // LBM_STORAGE_FP64 or LBM_STORAGE_FX64
    int32_t frac;         // fractional bits of LBM_STORAGE_FX64
} lbm_bc_step;

// A boundary cell of a face: its M is written from the fluid cell next to the face (c) and
// the one behind it (m).
typedef struct lbm_bc_macro_item {
    lbm_cell_t b;
    lbm_cell_t c;
    lbm_cell_t m;
    uint32_t face;  // 0..5
    uint32_t reserved;
} lbm_bc_macro_item;

// A fluid cell with the layers it lies in: sigma[k] indexes lbm_bc_tables.sigma for the
// layer of face k, 0 when the cell is not in it (sigma[0] is unused). A matched layer counts
// here too: its first term is the absorbing layer's (spec 8.1).
typedef struct lbm_bc_cell {
    lbm_cell_t cell;
    int64_t pml;      // its row in lbm_bc_tables.pml when it lies in a matched layer, else -1
    uint16_t sigma[6];
    uint32_t reserved;
} lbm_bc_cell;

// Codes of lbm_bc_pml_cell.nbr besides a row of the table.
#define LBM_BC_PML_NONE (-1)   // nothing to take a difference with: a wall, a solid, a
                               // missing patch, or a cell the table does not hold
#define LBM_BC_PML_MIRROR (-2) // the mirror image of the cell itself behind a symmetry plane
#define LBM_BC_PML_OPEN (-3)   // beyond an open face: as LBM_BC_PML_NONE, except that the
                               // tangential flow brings in zero from there (spec 8.1, step 1)

// A row of the matched layers (spec 8.1): a fluid cell that lies in the matched layer of at
// least one axis. Its integrals are lbm_bc_tables.pml_integrals[row][axis][k], k = rho',
// u'_x, u'_y, u'_z, for each axis whose matched layer holds it.
typedef struct lbm_bc_pml_cell {
    lbm_cell_t cell;
    int64_t nbr[6];       // the neighbours x-, x+, y-, y+, z-, z+: a row or an LBM_BC_PML_ code
    uint16_t sigma[3];    // per axis: index into lbm_bc_tables.sigma, 0 = not in its layer
    uint8_t face[3];      // per axis with sigma != 0: the face of that layer, 2 axis + upper
    uint8_t reserved[7];
} lbm_bc_pml_cell;

// Doubles per row of the integrals: [axis][rho', u'_x, u'_y, u'_z].
enum { LBM_BC_PML_VALUES = 12 };

// The passes of the update of the integrals, in order; each runs on every row of the device
// before the next starts (spec 8.1: steps 1 to 4).
enum lbm_bc_pml_pass {
    LBM_BC_PML_FLOW_X = 0,    // step 1 along x: integrals -> scratch 0
    LBM_BC_PML_FLOW_Y = 1,    // along y: scratch 0 -> scratch 1
    LBM_BC_PML_FLOW_Z = 2,    // along z: scratch 1 -> scratch 0
    LBM_BC_PML_SMOOTH = 3,    // step 2: scratch 0 -> integrals
    LBM_BC_PML_DIFF_X = 4,    // step 3 along x: its second difference -> scratch 1
    LBM_BC_PML_FILTER_X = 5,  //   integrals -= 0.0125 times the second difference of that
    LBM_BC_PML_DIFF_Y = 6,
    LBM_BC_PML_FILTER_Y = 7,
    LBM_BC_PML_DIFF_Z = 8,
    LBM_BC_PML_FILTER_Z = 9,
    LBM_BC_PML_ADD = 10,      // step 4: integrals = 0.999 integrals + q
    LBM_BC_PML_PASSES = 11
};

// What a fold cell j sent and where it is now (spec 4.1).
enum lbm_bc_sent { LBM_BC_SENT_SLOT = 0, LBM_BC_SENT_BOUNCED = 1 };

// The wall row of a bounce from a cell of a missing patch (a solid at rest).
#define LBM_BC_NO_ROW 0xffffffffu

// A value that enters fluid cell `dst` in direction q from a boundary cell.
typedef struct lbm_bc_inflow {
    lbm_cell_t dst;   // the fluid cell
    lbm_cell_t sent;  // the cell whose slot `sent_q` holds what j sent: the target, or j
    lbm_cell_t out;   // the boundary cell; its slot opp(q) holds what dst sent out
    uint64_t fold;    // index into lbm_bc_tables.folds: the cell j
    uint32_t row;     // LBM_BC_SENT_BOUNCED: wall row of the solid, LBM_BC_NO_ROW if missing
    uint8_t q;
    uint8_t sent_q;
    uint8_t sent_dir; // LBM_BC_SENT_BOUNCED: the direction j sent the value in
    uint8_t kind;     // lbm_bc_sent
    uint8_t face;     // the face that owns the link, 0..5
    uint8_t rule;     // lbm_bc_rule of that face
    uint8_t mirror;   // bit a: the boundary cell lies behind a symmetry plane along axis a
    uint8_t reserved; // 0
    uint32_t reserved2;
} lbm_bc_inflow;

// A value bounced back into fluid cell `cell` in direction q from a solid or a missing
// patch: counted, not changed.
typedef struct lbm_bc_wall {
    lbm_cell_t cell;
    uint32_t row;     // wall row of the solid, LBM_BC_NO_ROW for a missing patch
    uint8_t q;
    uint8_t counter;  // 0..5: the face, 6: the solids inside the domain
    uint8_t reserved[2];
} lbm_bc_wall;

// The items of one patch, for its counters: ranges of the inflow, wall and layer tables.
typedef struct lbm_bc_group {
    lbm_patch_t patch; // the patch in the numbering of the level (not of the device)
    uint64_t inflow_begin;
    uint64_t inflow_end;
    uint64_t wall_begin;
    uint64_t wall_end;
    uint64_t layer_begin;
    uint64_t layer_end;
} lbm_bc_group;

// Doubles per group in lbm_bc_tables.tally:
//   [8 k .. 8 k + 8)  face k: mass, momentum x, y, z, each as a double-length sum (hi, lo)
//   [48 .. 56)        the solids inside the domain, the same way
//   [56 .. 60)        the absorbing layer: mass, momentum x, y, z, plain sums
enum { LBM_BC_TALLY = 60 };

// The tables of one device, and the buffers the passes write besides F and M.
typedef struct lbm_bc_tables {
    const lbm_bc_macro_item* macro_items;
    const lbm_bc_cell* layer;   // the fluid cells of absorbing layers (the senders)
    const lbm_bc_cell* folds;
    const lbm_bc_inflow* inflows;
    const lbm_bc_wall* walls;
    const lbm_cell_t* reset;    // boundary cells, reset to rest by the finish pass
    const double* sigma;        // layer strengths; sigma[0] = 0
    const lbm_bc_group* groups;
    double* layer_sums;         // [n_layer][4]: mass and momentum the layer gave, per cell
    double* inflow_values;      // [n_inflows][2]: the value that entered, the one that left
    double* wall_values;        // [n_walls][2]: the value that came back, the one sent
    double* tally;              // [n_groups][LBM_BC_TALLY]
    uint64_t n_macro;
    uint64_t n_layer;
    uint64_t n_folds;
    uint64_t n_inflows;
    uint64_t n_walls;
    uint64_t n_reset;
    uint64_t n_sigma;
    uint64_t n_groups;
    // The matched layers (spec 8.1). Rows [0, n_pml_own) are cells of the device; the rest
    // are copies of cells of the other device whose integrals the passes of the own rows
    // read, updated along with them and then replaced by the other device's values.
    const lbm_bc_pml_cell* pml;
    const uint64_t* pml_send;   // own rows whose integrals the other device copies
    const uint64_t* pml_recv;   // copied rows, in the order of the other device's pml_send
    double* pml_integrals;      // [n_pml][LBM_BC_PML_VALUES]: I at the start of a step
    double* pml_scratch;        // [2][n_pml][LBM_BC_PML_VALUES]: values between passes
    double* pml_d;              // [n_pml][4]: d rho, d u of the step
    uint64_t n_pml;
    uint64_t n_pml_own;
    uint64_t n_pml_send;
    uint64_t n_pml_recv;
} lbm_bc_tables;

// ------------------------------------------------------------------------------- CPU
// On the host buffers of `level` (lbm_level_view; f_src is written by the finish passes).
// Each call processes items [begin, end) of its table on the calling thread.

int32_t lbm_cpu_bc_macro(const lbm_level_view* level, const lbm_bc_step* step,
                         const lbm_bc_tables* tables, uint64_t begin, uint64_t end);
// On F_dst, after phase (b) and before the swap.
int32_t lbm_cpu_bc_sponge(const lbm_level_view* level, const lbm_bc_step* step,
                          const lbm_bc_tables* tables, uint64_t begin, uint64_t end);
// On F_src, after the swap and the exchange. Items of the inflow table.
int32_t lbm_cpu_bc_inflow(const lbm_level_view* level, const lbm_bc_step* step,
                          const lbm_bc_tables* tables, uint64_t begin, uint64_t end);
// Items of the wall table: fills wall_values.
int32_t lbm_cpu_bc_walls(const lbm_level_view* level, const lbm_bc_step* step,
                         const lbm_bc_tables* tables, uint64_t begin, uint64_t end);
// Items of the reset table, after every inflow item of the device has run.
int32_t lbm_cpu_bc_reset(const lbm_level_view* level, const lbm_bc_step* step,
                         const lbm_bc_tables* tables, uint64_t begin, uint64_t end);
// Groups [begin, end): their counters from layer_sums, inflow_values and wall_values.
int32_t lbm_cpu_bc_tally(const lbm_bc_tables* tables, uint64_t begin, uint64_t end);
// Rows [begin, end) of the matched layers: their d from the integrals and M, once M of the
// step is complete for every row, before the sponge pass.
int32_t lbm_cpu_bc_pml_d(const lbm_level_view* level, const lbm_bc_step* step,
                         const lbm_bc_tables* tables, uint64_t begin, uint64_t end);
// Rows [begin, end) of pass `pass` (lbm_bc_pml_pass) of the update of the integrals, after
// the pml d pass of every row; a pass starts after the one before it has run on every row.
int32_t lbm_cpu_bc_pml_update(const lbm_level_view* level, const lbm_bc_step* step,
                              const lbm_bc_tables* tables, int32_t pass, uint64_t begin,
                              uint64_t end);

// ------------------------------------------------------------------------------- GPU
// The tables on the device of a level; passes queued on the level's stream.
typedef struct lbm_gpu_bc lbm_gpu_bc;

// Copies the tables (the pointers of `tables` are host pointers; the output buffers are
// ignored) to the device of `level` and allocates the output buffers there. Blocking.
int32_t lbm_gpu_bc_create(lbm_gpu_level* level, const lbm_bc_tables* tables,
                          lbm_gpu_bc** out_bc);
// Waits for the level's stream and frees everything. Null is accepted.
int32_t lbm_gpu_bc_destroy(lbm_gpu_level* level, lbm_gpu_bc* bc);
// Macro items [begin, end), after phase (a).
int32_t lbm_gpu_bc_macro(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step,
                         uint64_t begin, uint64_t end);
// Layer items [begin, end), on F_dst after phase (b).
int32_t lbm_gpu_bc_sponge(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step,
                          uint64_t begin, uint64_t end);
// All inflow, wall and reset items and the counters of all groups, on F_src after the swap
// and the exchange; then queues the copy of the counters to the host.
int32_t lbm_gpu_bc_finish(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step);
// Waits for the copy the last finish queued and points *out_tally at the counters on the
// host, [n_groups][LBM_BC_TALLY], valid until the next finish. *out_groups = n_groups.
int32_t lbm_gpu_bc_tally(lbm_gpu_level* level, lbm_gpu_bc* bc, const double** out_tally,
                         uint64_t* out_groups);
// The pml d pass on all rows, once M of the step is complete on the device.
int32_t lbm_gpu_bc_pml_d(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step);
// The passes of the update of the integrals on all rows, after the pml d pass; then queues
// the copy of the integrals of the pml_send rows to the host.
int32_t lbm_gpu_bc_pml_update(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step);
// Waits for the copy the last update queued and points *out at it on the host,
// [n_pml_send][LBM_BC_PML_VALUES], valid until the next update.
int32_t lbm_gpu_bc_pml_sent(lbm_gpu_bc* bc, const double** out);
// Queues the integrals of the pml_recv rows from `values`, [n_pml_recv][LBM_BC_PML_VALUES]
// in host memory, which the call has copied when it returns.
int32_t lbm_gpu_bc_pml_receive(lbm_gpu_level* level, lbm_gpu_bc* bc, const double* values);
// The integrals of rows [begin, end) from host memory `values` ([end - begin][12]), and to
// it. Both wait for the level's stream.
int32_t lbm_gpu_bc_pml_load(lbm_gpu_level* level, lbm_gpu_bc* bc, const double* values,
                            uint64_t begin, uint64_t end);
int32_t lbm_gpu_bc_pml_store(lbm_gpu_level* level, lbm_gpu_bc* bc, double* values,
                             uint64_t begin, uint64_t end);

#ifdef __cplusplus
}
#endif
