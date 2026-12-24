// C ABI of the compressible multi-level time step on the slots of a node pool
// (docs/spec/amr_pool.md section 14): the passes of lbm/step_comp.h (macro, collision, face
// fluxes, energy) on the real, ghost and covered patches of one level, the level coupling of
// lbm/comp_level.h (ghosts from the coarse M, covered patches from their children) and the
// refluxing of mass, momentum and total energy. Every level shares the fields and has its own
// buffer parity, as in lbm_pool_step.h, whose slot roles (LBM_POOL_SLOT_*), refluxing pass
// numbers (LBM_POOL_REFLUX_*), role and sync entry points this step uses as they are. Same
// conventions as lbm_capi.h: int32_t status, lbm_last_error().
//
// Fields are slot-indexed: F twice ([n_slots][27][64] 8-byte values, LBM_STORAGE_FP64 or
// LBM_STORAGE_FX64), M [n_slots][8][64] (lbm_comp.h), A, E, r [n_slots][64], the face fluxes
// [n_slots][3][64], flags [n_slots][64], and with the Spalart-Allmaras model nu~ and the wall
// distance [n_slots][64] (docs/spec/turbulence.md 9.5). Level l reads F_src = F[p_l] and writes
// F_dst = F[1 - p_l]; the caller keeps the parities p_l. One F buffer is the AA pattern
// (14.16); LBM_STORAGE_INT64 the integer path (14.18). Cells of the wall mask belong to the
// wall stages of lbm_wall.h (14.21): the passes skip them.
#pragma once

#include "lbm_capi.h"
#include "lbm_comp.h"
#include "lbm_indicator.h"
#include "lbm_pool.h"
#include "lbm_pool_step.h"

#ifdef __cplusplus
extern "C" {
#endif

// Energy accumulators per interface cell: [0] A_c, the outward coarse fluxes through faces
// shared with fluid covered cells, [1] A_f, the outward fine fluxes through the fine faces on
// them over both fine steps. LBM_COMP_FLUX_NONE when a flux was not representable. Stored as
// eacc[(i * LBM_POOL_COMP_EACC + k) * 64 + c].
#define LBM_POOL_COMP_EACC 2

// The passes of one level (lbm_pool_cpu_comp_pass).
#define LBM_POOL_COMP_MACRO 0   // M of every cell; arg != 0: A and E synchronised too
#define LBM_POOL_COMP_COLLIDE 1 // real cells; ghost and covered cells by depth (14.4)
#define LBM_POOL_COMP_FLUX 2    // faces with a real cell on a side (14.4)
#define LBM_POOL_COMP_ENERGY 3  // real cells
#define LBM_POOL_COMP_COPY 4    // F[parity] -> F[1 - parity], raw words (the align of a regrid);
                                // refused with AA

typedef struct lbm_pool_comp_fields {
    void* f[2];               // F0, F1: [n_slots][27][64]; F1 null: one buffer, AA (14.16)
    double* m;                // [n_slots][8][64]
    double* a;                // [n_slots][64]
    int64_t* e;               // [n_slots][64]
    uint32_t* r;              // [n_slots][64], remainder of E in 1/N_l of its unit
    int64_t* flux;            // [n_slots][3][64]
    const uint8_t* flags;     // [n_slots][64]
    const lbm_nbr_t* nbr;     // [n_slots][27] the tree's LBM_POOL_TABLE_NBR (CPU; the GPU
                              // entry points read the tree's own table)
    const uint8_t* slot_role; // [n_slots] LBM_POOL_SLOT_*
    uint64_t n_slots;
    uint32_t* range;          // the range record of the integer path (one word; CPU host
                              // memory, GPU device memory), null for none (14.18)
    const uint64_t* wall_mask; // [n_slots]: bit c of a slot's word = cell c belongs to the wall
                               // stages (14.21); null for none
    const int32_t* origin;     // [n_slots][3]: patch coordinates of the slot's node in the pool
                               // tree (docs/spec/force.md 2.4, F-D2), the cell centres of a
                               // force with LBM_FORCE_FIELD; null for none (such a force is
                               // then refused)
    double* nt;                // [n_slots][64]: stored nu~ of the Spalart-Allmaras model
                               // (lattice units of level 0, the same on every level); null for
                               // none (the model is then refused)
    const float* dist;         // [n_slots][64]: wall distance in cells of the slot's level, the
                               // caller's (also of the patches a regrid made); as nt
    double* sst;               // [n_slots][2][64]: omega and S F2 of the k-omega SST model
                               // (lbm_comp_view::sst, lattice units of level 0; its k is nt);
                               // null for none (the model is then refused)
    double* mt;                // [n_slots][2][64]: omega and the eddy viscosity of the step, the
                               // copies of the macroscopic pass (lbm_comp_view::mt); as sst
} lbm_pool_comp_fields;

// ------------------------------------------------------------- CPU: one range per call
//
// Every pass writes only its own elements (patches, or interface accumulators), so ranges of
// one pass may run on different threads.

// Pass `pass` (LBM_POOL_COMP_*) on the slots slots[i], i in [begin, end), with F_src =
// F[parity]. The collision of a ghost or covered cell at depth d (the Chebyshev distance to the
// nearest real cell of the level, from the neighbour table and the slot roles) is the whole
// collision for d <= 2, the collision without the entropy step for d = 3 (with the
// Spalart-Allmaras model also without the step of nu~, whose eddy viscosity it takes) and
// nothing beyond;
// the flux pass of such a cell computes only the faces whose other cell is real; the energy
// pass skips every slot that is not real. Flux and energy do nothing unless the parameters
// keep the total energy (LBM_COMP_ENERGY_TOTAL, gamma != 1).
//
// Load movement (14.40): a slot of role LBM_POOL_SLOT_AWAY is skipped by every pass; the cells
// of a slot of role LBM_POOL_SLOT_RING are real cells valid to depth V = 4 at parity 0 and 2 at
// parity 1 (so for LBM_POOL_SLOT_COVERED_RING, a covered patch): M (arg as for real cells) to depth V, the collision as for a ghost of that depth,
// the faces with a cell within V - 2 and the energy of the cells within V - 2. `slots` null:
// the slots [begin, end) themselves (fields of no tree, f->nbr the caller's table).
int32_t lbm_pool_cpu_comp_pass(const lbm_pool_comp_fields* f, int32_t pass, int32_t arg,
                               int32_t parity, const uint64_t* slots, uint64_t begin,
                               uint64_t end, const lbm_comp_params* params);

// Ghost patches i in [begin, end) of a level: slots[i] its slot, nodes[i] its tree node (the
// octant is the node number mod 8), src[i] the slot of its coarse leaf (LBM_POOL_TABLE_GHOST).
// Coarse M -> F[fine_parity], A of the ghost (lbm/comp_level.h comp_prolong_cell with `fine`
// and `coarse`, the parameters of the two levels with their forces at that time,
// docs/spec/force.md 4), E = LBM_COMP_ENERGY_NONE, r = 0; with the Spalart-Allmaras model nu~
// of the ghost from the coarse M too. *out_fallback = cells that took the
// holder cell's values.
int32_t lbm_pool_cpu_comp_prolong(const lbm_pool_comp_fields* f, int32_t fine_parity,
                                  const uint64_t* slots, const uint64_t* nodes,
                                  const int64_t* src, uint64_t begin, uint64_t end,
                                  const lbm_comp_params* fine, const lbm_comp_params* coarse,
                                  uint64_t* out_fallback);

// Covered patches i in [begin, end) of a level: slots[i] its slot, children[8 i ..] the slots
// of its children (LBM_POOL_TABLE_COVERED, -1 for none). F[fine_parity], E, A, r of the
// children -> F[coarse_parity], E, A, r of the covered cell (comp_restrict_cell), with the
// Spalart-Allmaras model nu~ too; n_child = N of the fine level (lbm_comp.h, 8^(L - l - 1)).
int32_t lbm_pool_cpu_comp_restrict(const lbm_pool_comp_fields* f, int32_t fine_parity,
                                   int32_t coarse_parity, const uint64_t* slots,
                                   const int64_t* children, uint64_t begin, uint64_t end,
                                   const lbm_comp_params* fine, const lbm_comp_params* coarse,
                                   uint32_t n_child);

// Refluxing pass `pass` (LBM_POOL_REFLUX_*) over the interface nodes nodes[i], i in
// [begin, end), as lbm_pool_cpu_step_reflux for mass and momentum, with the energy
// accumulators eacc beside acc (section 14.7). APPLY puts the mass and momentum correction
// into F with comp_reflux_cell (theta of M) and corrects E and r with reflux_energy, n_child
// = N of the fine level. `params`: those of the level whose F the pass reads (its storage, and
// whether it keeps the total energy). `at` null: the interfaces i themselves; else the
// interfaces at[i] (entries of `nodes` and of the accumulators), each once: those a window of
// load movement leaves at home (docs/spec/load_queue.md Q-D2).
int32_t lbm_pool_cpu_comp_reflux(const lbm_pool_tree_view* t, const lbm_pool_comp_fields* f,
                                 int32_t pass, int32_t arg, int32_t coarse_parity,
                                 int32_t fine_parity, const uint64_t* nodes, const uint64_t* at,
                                 uint64_t begin, uint64_t end, double* acc, int64_t* eacc,
                                 const lbm_comp_params* params, uint32_t n_child);

// One interface patch whose fine refluxing passes a transit buffer runs (load movement,
// docs/spec/load_queue.md Q-D2): what they read of the coarse level, made by the home.
typedef struct lbm_pool_moved_iface {
    lbm_nbr_t kids[8];        // its ghost children in octant order: slots of the buffer, -1: none
    uint64_t near_covered;    // bit c: cell c has a covered cell among its 26 neighbours
    uint64_t face_covered[6]; // bit c of [2 axis + (+side)]: cell c is fluid and the cell across
                              // that face is a fluid cell of a covered patch
} lbm_pool_moved_iface;

// The fine refluxing pass after fine step `sub` (the fine level then at `fine_parity`) of the
// interfaces [begin, end) in the fields `f` of a transit buffer, which hold the fine level only:
// acc[i][4][64] (mass, momentum) and eacc[i][64] take what lbm_pool_cpu_comp_reflux with
// LBM_POOL_REFLUX_FINE adds to acc[i][4 .. 8] and eacc[i][1] at home. `sub` 0 starts them at
// zero. Every real patch within the 26 neighbours of the ghost children must be a slot of role
// LBM_POOL_SLOT_REAL with its own 26 neighbours in the buffer.
int32_t lbm_pool_cpu_comp_moved_fine(const lbm_pool_comp_fields* f, int32_t sub,
                                     int32_t fine_parity, const lbm_pool_moved_iface* ifaces,
                                     uint64_t begin, uint64_t end, double* acc, int64_t* eacc,
                                     const lbm_comp_params* params);

// The coarse refluxing pass after a step of the level (then at `coarse_parity`) of the interface
// patches slots[i], i in [begin, end), in the fields `f` of a transit buffer, which hold that
// level only (docs/spec/load_queue.md Q-D7): acc[i][4][64] and eacc[i][64] take what
// lbm_pool_cpu_comp_reflux with LBM_POOL_REFLUX_COARSE leaves in acc[i][0 .. 4] and eacc[i][0] at
// home. The patches must be slots of role LBM_POOL_SLOT_REAL with their own 26 neighbours in the
// buffer, the covered ones of role LBM_POOL_SLOT_COVERED_RING.
int32_t lbm_pool_cpu_comp_moved_coarse(const lbm_pool_comp_fields* f, int32_t coarse_parity,
                                       const int64_t* slots, uint64_t begin, uint64_t end,
                                       double* acc, int64_t* eacc, const lbm_comp_params* params);

// The eight covered cells above one real patch whose steps a transit buffer computes
// (docs/spec/load_queue.md Q-D13).
typedef struct lbm_pool_cover_place {
    int64_t from;   // the patch: its slot in the buffer
    int64_t to;     // the covered patch above it: its slot at home
    int64_t octant; // which child of the covered patch it is
} lbm_pool_cover_place;

// What lbm_pool_cpu_comp_restrict writes for these cells, entry i of the places in rows i. Cell k
// of the eight: bit a of k is the cell's position along axis a in the octant. f[i][27][8] words of
// the storage, e, a, r and nt [i][8]; r 0xffffffff: the cell has no fluid child, nothing is
// written. nt is null without a turbulence model. sst [i][2][8]: omega and S F2 of the k-omega
// SST model, null without it.
typedef struct lbm_pool_cover_rows {
    void* f;
    int64_t* e;
    double* a;
    uint32_t* r;
    double* nt;
    double* sst;
} lbm_pool_cover_rows;

// The rows of places[i], i in [begin, end), from the patches places[i].from of the fields `f` of a
// transit buffer, which hold the fine level only, at `fine_parity`: the arithmetic of
// lbm_pool_cpu_comp_restrict.
int32_t lbm_pool_cpu_comp_cover_make(const lbm_pool_comp_fields* f, int32_t fine_parity,
                                     const lbm_pool_cover_place* places, uint64_t begin,
                                     uint64_t end, const lbm_comp_params* fine,
                                     const lbm_comp_params* coarse, uint32_t n_child,
                                     const lbm_pool_cover_rows* rows);

// Writes these rows into the fields `f` of the home: F[coarse_parity], E, A, r (and nu~) of the
// covered cells, where and as lbm_pool_cpu_comp_restrict writes them. `params`: those of the level
// of the covered patches.
int32_t lbm_pool_cpu_comp_cover_put(const lbm_pool_comp_fields* f, int32_t coarse_parity,
                                    const lbm_pool_cover_place* places, uint64_t begin,
                                    uint64_t end, const lbm_comp_params* params,
                                    const lbm_pool_cover_rows* rows);

// The F move of a regrid (section 14.12), between the derive and the finish, after the move of
// E, r and A of the same nodes (lbm_pool_move_comp.h): the nodes list[i], i in [begin, end), all
// of one level l (the list of LBM_POOL_SEL_MOVED over its real patches). A child of a refined
// leaf: the coarse stencil of drho, u and A of M around its parent from the kernel rows before
// the derive (nbr_old), comp_prolong_state with `self` (level l) and `coarse` (level l - 1),
// theta from the E and A the cell was given (E + h with a body force, lbm/pool_comp_step.h
// comp_move_cell), then comp_defect_source and the stored distribution about w with `self`;
// M of the cell takes drho, u, theta and A (rows 0 .. 5), which the conservation pass reads. A
// merged patch: comp_restrict_cell of its eight old children (F0, E, A, r) with `finer` (level
// l + 1) and `self`, n_child = N of level l + 1; only F is written (E, A and r are the E
// move's), and with a body force E and r too. With the Spalart-Allmaras model this move writes
// nu~ of both kinds of cell (the E move does not know it): a new child takes that of
// comp_prolong_state, a merged cell that of comp_restrict_cell. F0 is written; every level holds its state in F0
// (aligned). *out_fallback = cells of new children whose coarse stencil was not complete. The
// slot roles are not read.
int32_t lbm_pool_cpu_comp_move(const lbm_pool_tree_view* t, const lbm_pool_comp_fields* f,
                               const lbm_nbr_t* nbr_old, const uint64_t* list, uint64_t begin,
                               uint64_t end, const lbm_comp_params* self,
                               const lbm_comp_params* coarse, const lbm_comp_params* finer,
                               uint32_t n_child, uint64_t* out_fallback);

// The conservation after refinement (section 14.12, as 13.8): for the moves list[i] of one
// level that the F move just made, every 2 x 2 x 2 block of a new child takes the parent
// cell's mass and rho V = rho pend(w) (old parent slot, F0, `coarse`; the raw j without a
// previous force, docs/spec/force.md 3) less the mean of the block's fluid cells (`fine`), put
// into each fluid cell by comp_reflux_cell with theta of M. Merged patches are left alone.
int32_t lbm_pool_cpu_comp_conserve(const lbm_pool_tree_view* t, const lbm_pool_comp_fields* f,
                                   const uint64_t* list, uint64_t begin, uint64_t end,
                                   const lbm_comp_params* fine, const lbm_comp_params* coarse);

// ------------------------------------------------------------------------------ GPU
//
// On the tree's own stream and arrays, as the GPU half of lbm_pool_step.h: lists are tree
// lists, tables the tree's tables, the fields device buffers of the tree's device, the slot
// roles from lbm_pool_tree_gpu_step_roles. lbm_pool_tree_gpu_step_sync waits. Elements that
// would read or write outside the fields add 2^40 to *counter, fallback cells add 1 each.

// lbm_pool_cpu_comp_pass on the slots LBM_POOL_LIST_PATCH_SLOTS[begin, begin + n).
int32_t lbm_pool_tree_gpu_comp_pass(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                    int32_t pass, int32_t arg, int32_t parity, uint64_t begin,
                                    uint64_t n, const lbm_comp_params* params,
                                    uint64_t* counter);

// lbm_pool_cpu_comp_prolong for the ghosts at patch list positions [begin, begin + n), whose
// sources are LBM_POOL_TABLE_GHOST[table_begin ..].
int32_t lbm_pool_tree_gpu_comp_prolong(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                       int32_t fine_parity, uint64_t begin, uint64_t n,
                                       uint64_t table_begin, const lbm_comp_params* fine,
                                       const lbm_comp_params* coarse, uint64_t* counter);

// lbm_pool_cpu_comp_restrict for the covered patches at patch list positions
// [begin, begin + n), whose children are LBM_POOL_TABLE_COVERED[8 table_begin ..].
int32_t lbm_pool_tree_gpu_comp_restrict(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                        int32_t fine_parity, int32_t coarse_parity,
                                        uint64_t begin, uint64_t n, uint64_t table_begin,
                                        const lbm_comp_params* fine,
                                        const lbm_comp_params* coarse, uint32_t n_child,
                                        uint64_t* counter);

// lbm_pool_cpu_comp_reflux over LBM_POOL_LIST_REFLUX[begin, begin + n); acc and eacc (device)
// hold the n entries. `at` (device) null: all of them; else the n_at entries at[0 .. n_at), each
// below n.
int32_t lbm_pool_tree_gpu_comp_reflux(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                      int32_t pass, int32_t arg, int32_t coarse_parity,
                                      int32_t fine_parity, uint64_t begin, uint64_t n,
                                      const uint64_t* at, uint64_t n_at, double* acc,
                                      int64_t* eacc,
                                      const lbm_comp_params* params, uint32_t n_child,
                                      uint64_t* counter);

// lbm_pool_cpu_comp_move over the tree list `list` [begin, begin + n) with the tree's saved rows
// (LBM_POOL_TABLE_NBR_OLD, lbm_pool_tree_gpu_save_rows).
int32_t lbm_pool_tree_gpu_comp_move(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                    int32_t list, uint64_t begin, uint64_t n,
                                    const lbm_comp_params* self, const lbm_comp_params* coarse,
                                    const lbm_comp_params* finer, uint32_t n_child,
                                    uint64_t* counter);

// lbm_pool_cpu_comp_conserve over the tree list `list` [begin, begin + n).
int32_t lbm_pool_tree_gpu_comp_conserve(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                        int32_t list, uint64_t begin, uint64_t n,
                                        const lbm_comp_params* fine,
                                        const lbm_comp_params* coarse, uint64_t* counter);

// ------------------------------------------------------------- GPU fields of no tree (14.40)
//
// The transit buffer of load movement: fields in the memory of `device` that belong to no
// tree, with a stream of their own, so their passes and copies run beside the work queued on a
// tree's stream and wait for nothing but each other.

// A stream of `device` that does not wait for the legacy stream (a cudaStream_t).
int32_t lbm_pool_gpu_stream_new(int32_t device, void** out_stream);
int32_t lbm_pool_gpu_stream_free(int32_t device, void* stream);
// Waits for the work queued on `stream`.
int32_t lbm_pool_gpu_stream_sync(int32_t device, void* stream);

// A mark in the work queued on a stream: record puts it behind what is queued so far, sync waits
// until the stream has come past the last record (at once when there is none).
int32_t lbm_pool_gpu_event_new(int32_t device, void** out_event);
int32_t lbm_pool_gpu_event_free(int32_t device, void* event);
int32_t lbm_pool_gpu_event_record(int32_t device, void* event, void* stream);
int32_t lbm_pool_gpu_event_sync(int32_t device, void* event);

// Host memory the device copies to and from without a staging copy (page-locked).
int32_t lbm_pool_gpu_host_alloc(int32_t device, uint64_t bytes, void** out_ptr);
int32_t lbm_pool_gpu_host_free(int32_t device, void* ptr);

// Queues a copy of `bytes` on `stream`, after the work queued on it: host to device
// (to_device != 0, `src` host memory) or device to host. With host memory of
// lbm_pool_gpu_host_alloc the call returns at once and the memory must stay as it is until
// lbm_pool_gpu_stream_sync; with other host memory it returns when the host side is done.
int32_t lbm_pool_gpu_stream_copy(int32_t device, void* stream, void* dst, const void* src,
                                 uint64_t bytes, int32_t to_device);

// lbm_pool_cpu_comp_pass on the slots [begin, begin + n) of device fields whose neighbour table
// f->nbr ([n_slots][27]) and origins f->origin are device memory of the caller, queued on
// `stream`. *counter (device) as for the tree's passes.
int32_t lbm_pool_gpu_comp_pass_range(int32_t device, void* stream, const lbm_pool_comp_fields* f,
                                     int32_t pass, int32_t arg, int32_t parity, uint64_t begin,
                                     uint64_t n, const lbm_comp_params* params,
                                     uint64_t* counter);

// lbm_pool_cpu_comp_moved_fine for the interfaces [0, n) (`ifaces`, `acc` and `eacc` device
// memory), queued on `stream`. *counter (device) as for the tree's passes.
int32_t lbm_pool_gpu_comp_moved_fine(int32_t device, void* stream, const lbm_pool_comp_fields* f,
                                     int32_t sub, int32_t fine_parity,
                                     const lbm_pool_moved_iface* ifaces, uint64_t n, double* acc,
                                     int64_t* eacc, const lbm_comp_params* params,
                                     uint64_t* counter);

// lbm_pool_cpu_comp_moved_coarse for the patches slots[0 .. n) (`slots`, `acc` and `eacc` device
// memory), queued on `stream`. *counter (device) as for the tree's passes.
int32_t lbm_pool_gpu_comp_moved_coarse(int32_t device, void* stream,
                                       const lbm_pool_comp_fields* f, int32_t coarse_parity,
                                       const int64_t* slots, uint64_t n, double* acc,
                                       int64_t* eacc, const lbm_comp_params* params,
                                       uint64_t* counter);
// lbm_pool_cpu_comp_cover_make for places[0 .. n) (`places` and `rows` device memory), queued on
// `stream`.
int32_t lbm_pool_gpu_comp_cover_make(int32_t device, void* stream, const lbm_pool_comp_fields* f,
                                     int32_t fine_parity, const lbm_pool_cover_place* places,
                                     uint64_t n, const lbm_comp_params* fine,
                                     const lbm_comp_params* coarse, uint32_t n_child,
                                     const lbm_pool_cover_rows* rows, uint64_t* counter);

// ------------------------------------------------------------- the wall stages (W4, 14.21)
//
// The view of the fields the wall stages of lbm_wall.h take for the level at `parity`: F_src and
// F_dst of the parity (the one buffer with AA, layout of the step), M, A, E, the face fluxes,
// the neighbour table, the wall mask and the range word as they are; slots are its patches.
// `n_patches` is the wall table's (every slot of the table lies below it, <= n_slots). The GPU
// entry gives the tree's neighbour table, the device and the stream (a cudaStream_t) the pool's
// passes are queued on.
int32_t lbm_pool_cpu_comp_wall_view(const lbm_pool_comp_fields* f, int32_t parity,
                                    uint64_t n_patches, lbm_comp_view* out);
int32_t lbm_pool_tree_gpu_comp_wall_view(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                         int32_t parity, uint64_t n_patches, lbm_comp_view* out,
                                         int32_t* out_device, void** out_stream);

// ------------------------------------------------------------- the refinement indicator (12)
//
// The indicator of lbm_indicator.h (amr_pool.md section 12, n_macro 8: M is [slots][8][64]) of
// the patches [0, n) of the tree's patch list (LBM_POOL_LIST_PATCH_SLOTS, their slots) from the
// fields' M and flags and the tree's neighbour table, on the tree's device, so that a regrid
// reads no M back. The Laplacian pass runs over the slots [0, n_used) (the slots in use,
// <= n_slots); `lap` ([n_used][64] doubles) and `lap_ok` ([n_used][64] bytes) are device
// scratch, `out` device memory for n results. Waits for the tree's stream first; the work is
// finished on return. The host fields take lbm_indicator_cpu_* directly (same bits).
int32_t lbm_pool_tree_gpu_comp_indicator(lbm_pool_tree_gpu* t, const lbm_pool_comp_fields* f,
                                         const lbm_indicator_params* params, uint64_t n_used,
                                         uint64_t n, double* lap, uint8_t* lap_ok,
                                         lbm_indicator_out* out);

#ifdef __cplusplus
}
#endif
