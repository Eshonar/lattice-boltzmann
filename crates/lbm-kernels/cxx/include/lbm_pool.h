// C ABI of the patch pool of device-resident AMR (docs/spec/amr_pool.md): the slot allocator
// of one pool (sections 4.6 and 5) and the integer sums (section 7). Same conventions as
// lbm_capi.h: int32_t status, lbm_last_error(), plain structs mirrored by #[repr(C)] in
// crates/lbm-kernels/src/pool_ffi.rs.
//
// The element functions are lbm/pool.h, shared by both devices. The CPU entry points run one
// range on the calling thread: the caller splits a pass over threads and joins the range
// results in range order. The GPU runs CUB scans and grid-stride kernels. Counts, offsets
// and slot numbers are 64-bit throughout; the results are the same bits on both devices
// because every combination of partial results is an integer addition.
#pragma once

#include "lbm_capi.h"

#ifdef __cplusplus
extern "C" {
#endif

// A two's-complement 128-bit integer: value = hi * 2^64 + lo.
typedef struct lbm_pool_i128 {
    uint64_t lo;
    int64_t hi;
} lbm_pool_i128;

// ------------------------------------------------------------- CPU: one range per call

// *out_count = the number of free slots (live[i] == 0) among i in [begin, end).
int32_t lbm_pool_cpu_free_count(const uint8_t* live, uint64_t begin, uint64_t end,
                                uint64_t* out_count);
// free_list[base + k] = the k-th free slot of [begin, end), in increasing order.
int32_t lbm_pool_cpu_free_scatter(const uint8_t* live, uint64_t begin, uint64_t end,
                                  uint64_t base, uint64_t* free_list);
// *out_total = counts[begin] + ... + counts[end - 1]. Fails when the sum exceeds 64 bits.
int32_t lbm_pool_cpu_count_sum(const uint64_t* counts, uint64_t begin, uint64_t end,
                               uint64_t* out_total);
// offsets[i] = base + counts[begin] + ... + counts[i - 1] for i in [begin, end): the range's
// part of an exclusive scan whose earlier ranges add up to `base`.
int32_t lbm_pool_cpu_count_scan(const uint64_t* counts, uint64_t begin, uint64_t end,
                                uint64_t base, uint64_t* offsets);
// slots[j] = the slot of allocation number j, j in [begin, end), for the free list
// free_list[0 .. n_free) of the slots below the high-water mark hwm.
int32_t lbm_pool_cpu_assign(const uint64_t* free_list, uint64_t n_free, uint64_t hwm,
                            uint64_t begin, uint64_t end, uint64_t* slots);
// *out_bad = the number of slots[i], i in [begin, end), that are not live slots below hwm.
int32_t lbm_pool_cpu_release_check(const uint8_t* live, uint64_t hwm, const uint64_t* slots,
                                   uint64_t begin, uint64_t end, uint64_t* out_bad);
// live[slots[i]] = value (0 or 1) for i in [begin, end). The slots of one pass must be
// distinct, as for the GPU, so that ranges on different threads never write the same flag.
int32_t lbm_pool_cpu_set_live(uint8_t* live, const uint64_t* slots, uint64_t begin,
                              uint64_t end, uint8_t value);
// *out_sum = the sum of all 27 x 64 stored values of the patches slots[i], i in [begin, end),
// of an F buffer of n_patches patches with 64-bit integer slots (LBM_STORAGE_FX64,
// LBM_STORAGE_INT64).
int32_t lbm_pool_cpu_patch_sum(const int64_t* f, uint64_t n_patches, const uint64_t* slots,
                               uint64_t begin, uint64_t end, lbm_pool_i128* out_sum);

// ------------------------------------------------------------- GPU: the allocator of a pool
//
// Live flags of `capacity` slots on one device, the free list, scratch for the scans and a
// stream of its own. Calls on one handle must not overlap in time; every call waits for its
// work before it returns.
typedef struct lbm_pool_gpu lbm_pool_gpu;

// A pool of `capacity` free slots (high-water mark 0).
int32_t lbm_pool_gpu_create(int32_t device, uint64_t capacity, lbm_pool_gpu** out_pool);
// Waits for pending work and frees everything. Null is accepted.
int32_t lbm_pool_gpu_destroy(lbm_pool_gpu* pool);
int32_t lbm_pool_gpu_state(const lbm_pool_gpu* pool, uint64_t* out_capacity, uint64_t* out_hwm);
// Raises the capacity to `capacity` (never lowers it). Live flags and the mark are kept.
int32_t lbm_pool_gpu_grow(lbm_pool_gpu* pool, uint64_t capacity);
// Sets the live flags of [0, hwm) from live[0 .. hwm) (0 or 1 each), clears the rest and sets
// the high-water mark: a pool state from a checkpoint or another device.
int32_t lbm_pool_gpu_restore(lbm_pool_gpu* pool, const uint8_t* live, uint64_t hwm);
// out_live[k] = the live flag of slot first + k, k < count.
int32_t lbm_pool_gpu_live(lbm_pool_gpu* pool, uint8_t* out_live, uint64_t first, uint64_t count);
// Builds the free list of [0, hwm) (section 5, step 1) and copies it into out_list, which has
// room for out_len entries (out_list may be null: only the count).
int32_t lbm_pool_gpu_free_list(lbm_pool_gpu* pool, uint64_t* out_list, uint64_t out_len,
                               uint64_t* out_n_free);
// One allocation round (section 5, steps 1 to 3): requester i asks for counts[i] slots,
// i < n. *out_total = the slots asked for, *out_available = the slots the pool can give
// (free below the mark plus capacity minus mark). When the total fits, the slots are taken,
// marked live and *out_done = 1. Otherwise nothing changes and *out_done = 0: the host grows
// the pool and repeats the round. Fails when the counts add up to more than 64 bits.
int32_t lbm_pool_gpu_allocate(lbm_pool_gpu* pool, const uint64_t* counts, uint64_t n,
                              uint64_t* out_total, uint64_t* out_available, int32_t* out_done);
// The last round that was done: its number of requesters n and slots total, offsets[0 .. n]
// (exclusive scan of the counts, offsets[n] = total) and slots[0 .. total); requester i holds
// slots[offsets[i] .. offsets[i + 1]). allocate, scan and restore end a round, done or not;
// these calls fail when there is none.
int32_t lbm_pool_gpu_round_sizes(const lbm_pool_gpu* pool, uint64_t* out_n, uint64_t* out_total);
int32_t lbm_pool_gpu_round_offsets(lbm_pool_gpu* pool, uint64_t* out, uint64_t count);
int32_t lbm_pool_gpu_round_slots(lbm_pool_gpu* pool, uint64_t* out, uint64_t count);
// Clears the live flags of slots[0 .. n) (section 5, step 4). The slots must be distinct;
// fails, changing nothing, when one of them is not a live slot below the mark.
int32_t lbm_pool_gpu_release(lbm_pool_gpu* pool, const uint64_t* slots, uint64_t n);
// out_offsets[0 .. n] = the exclusive scan of counts[0 .. n), out_offsets[n] = the total.
// Fails when the counts add up to more than 64 bits.
int32_t lbm_pool_gpu_scan(lbm_pool_gpu* pool, const uint64_t* counts, uint64_t n,
                          uint64_t* out_offsets);
// *out_sum as lbm_pool_cpu_patch_sum, for an F buffer in device memory (`f`, a device
// pointer, e.g. f_src of lbm_gpu_level_view) of n_patches patches. The caller makes sure
// the buffer is complete before the call (lbm_gpu_sync).
int32_t lbm_pool_gpu_patch_sum(lbm_pool_gpu* pool, const int64_t* f, uint64_t n_patches,
                               const uint64_t* slots, uint64_t n, lbm_pool_i128* out_sum);
// Checks the 64-bit path of the CUB scan without memory for the items: an exclusive scan of
// n + 1 generated counts (2, 1, 0 repeating) is compared with its closed form inside the
// kernel. *out_total = the scan's last entry (the sum of the n counts), *out_bad = entries
// that differ from the closed form.
int32_t lbm_pool_gpu_selftest_scan64(int32_t device, uint64_t n, uint64_t* out_total,
                                     uint64_t* out_bad);

// ============================================================= node pool (section 4, step 2)
//
// The octree of one device as a node pool: sibling groups of 8 nodes, node 8 g + o is octant
// o of group g. The level-0 nodes come first, in Morton order of the box; the first groups
// cover them and are never released. Arrays are indexed by node, `parent` by group. The CPU
// entry points take a view of host arrays and run one range; the GPU keeps the same arrays on
// the device (lbm_pool_tree_gpu). Element functions: lbm/pool_tree.h.

// Node states.
#define LBM_POOL_VOID 0   // unused, or an octant of a ghost group that holds no ghost
#define LBM_POOL_REAL 1   // leaf: carries the solution
#define LBM_POOL_INNER 2  // refined: its children are the nodes child .. child + 7
#define LBM_POOL_ABSENT 3 // absent position: no patch here or below
#define LBM_POOL_GHOST 4  // octant of a coarse leaf that is a ghost patch of the next level

// Role byte. REAL: bit o is set when octant o is a ghost patch. INNER: one of these or 0.
#define LBM_POOL_ROLE_COVERED 1    // kept as a covered patch
#define LBM_POOL_ROLE_UNBALANCED 2 // touches a leaf two levels coarser (2:1 violation)

// Selection passes: every list element contributes count(node) outputs, in list order.
#define LBM_POOL_SEL_EXPAND 0     // INNER -> its 8 children (the next level's node list)
#define LBM_POOL_SEL_REAL 1       // REAL -> itself
#define LBM_POOL_SEL_GHOST 2      // REAL leaf -> its ghost nodes in octant order
#define LBM_POOL_SEL_COVERED 3    // covered INNER -> itself
#define LBM_POOL_SEL_ORPHAN 4     // first node of a group its parent no longer points to
#define LBM_POOL_SEL_SLOT_DROP 5  // node that holds a slot it no longer needs -> itself
#define LBM_POOL_SEL_ERODE 6      // parent of a merge candidate group next to something fine
#define LBM_POOL_SEL_UNBALANCED 7 // parent of a candidate group whose merge breaks the 2:1 rule
// Data move (section 6.3, lbm_pool_move.h): REAL node whose parent is marked REFINE (a new
// child) or that is marked MERGE (a merged patch)
#define LBM_POOL_SEL_MOVED 8
// Several devices (amr_pool.md 8.4): node whose `peer` byte is not 0 -> itself (in the order of
// the list, the patch list for the exchange lists).
#define LBM_POOL_SEL_PEER 9
// Multi-level step (amr_pool.md 13.4): REAL node this device owns with a covered patch among its
// 26 same-level neighbours (an interface patch of the refluxing) -> itself.
#define LBM_POOL_SEL_INTERFACE 10
// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
// REAL, GHOST and COVERED of the nodes whose key is in the own set (lbm_pool_tree_view::own_keys)
// and of those whose key is not: the patch list of the own level is made of the two parts.
#define LBM_POOL_SEL_REAL_OWN 11
#define LBM_POOL_SEL_REAL_REST 12
#define LBM_POOL_SEL_GHOST_OWN 13
#define LBM_POOL_SEL_GHOST_REST 14
#define LBM_POOL_SEL_COVERED_OWN 15
#define LBM_POOL_SEL_COVERED_REST 16
// ==================== own set of a level: end

// Map passes: one call per list element, which writes its own nodes and outputs only.
#define LBM_POOL_MAP_ROWS 0           // rows of a level >= 1 from the parents' rows
#define LBM_POOL_MAP_ROLES 1          // role byte; error = unbalanced
#define LBM_POOL_MAP_COUNT_GROUP 2    // out_u64[i] = 1 if the leaf needs a new ghost group
#define LBM_POOL_MAP_GHOST_SETUP 3    // ghost groups from the group round; a dropped one VOID
#define LBM_POOL_MAP_GHOST_ROWS 4     // rows of ghost nodes
#define LBM_POOL_MAP_RESOLVE 5        // markers in real rows -> ghost nodes; error = unresolved
#define LBM_POOL_MAP_COUNT_SLOT 6     // out_u64[i] = 1 if the patch has no slot yet
#define LBM_POOL_MAP_SLOT_ASSIGN 7    // data slot from the slot round
#define LBM_POOL_MAP_DATA_DROP 8      // out_u64[i] = the node's slot, which it lets go
#define LBM_POOL_MAP_GROUP_FREE 9     // orphan group head: group cleared, out_u64[i] = group
#define LBM_POOL_MAP_TABLE_NBR 10     // kernel neighbour row of the patch's slot; out_u64 = slot
#define LBM_POOL_MAP_TABLE_GHOST 11   // coarse source slot of a ghost patch
#define LBM_POOL_MAP_TABLE_COVERED 12 // the 8 child slots of a covered patch (-1 when absent)
// Structural change from marks (section 6.2, step 3 of section 10).
#define LBM_POOL_MAP_CHECK_MARKS 13   // error = a mark the node cannot take
#define LBM_POOL_MAP_COUNT_REFINE 14  // out_u64[i] = 1 if a leaf to refine needs a new group
#define LBM_POOL_MAP_STRUCTURE 15     // REFINE: leaf -> refined node with 8 real children;
                                      // MERGE: refined node -> leaf (group round)
#define LBM_POOL_MAP_DETACH 16        // a leaf with a group but no ghosts lets the group go
#define LBM_POOL_MAP_ORPHAN 17        // orphan group head: nodes VOID, links cut (slots kept)
#define LBM_POOL_MAP_CLEAR_MARK 18    // mark = 0

#define LBM_POOL_MARK_REFINE 1 // on a REAL leaf: refine it
#define LBM_POOL_MARK_MERGE 2  // on an INNER node whose 8 children are REAL leaves: merge them

// The decision (section 6.1, step 4 of section 10): lbm-mesh adapt.rs Engine::decide as pull
// passes. A map's count is the number of elements that return 1.
#define LBM_POOL_MAP_DECIDE_SEED 19   // requests -> seeds (all nodes); distance 0 at the seeds
#define LBM_POOL_MAP_DECIDE_RELAX 20  // buffer distance, one Jacobi round into dist_next;
                                     // count = changed
#define LBM_POOL_MAP_DECIDE_COMMIT 21 // dist = dist_next
#define LBM_POOL_MAP_DECIDE_BUFFER 22 // REQ from the buffer and the ghosts, VETO, REF = REQ
#define LBM_POOL_MAP_DECIDE_CLOSE 23  // leaf: REF when a real neighbour of its ghosts has REF
#define LBM_POOL_MAP_DECIDE_DENY 24   // a refinement that cannot be honoured; count = denied
#define LBM_POOL_MAP_DECIDE_REDO 25   // REF = REQ and not denied
#define LBM_POOL_MAP_DECIDE_CAND 26   // parent of a complete real group: merge candidates
#define LBM_POOL_MAP_DECIDE_UNCAND 27 // parent: its group is no candidate any more
#define LBM_POOL_MAP_DECIDE_GROUP 28  // parent of a candidate group: GRP; count = groups
#define LBM_POOL_MAP_DECIDE_MARK 29   // REF -> MARK_REFINE, GRP below -> MARK_MERGE;
                                     // count = refined leaves
// Threshold search (amr_pool.md 6.8, lbm_pool_plan.h): the patches a tree node holds once
// derived, from the roles of the derivation's role pass (a leaf one real patch and one ghost
// patch per ghost octant, a covered refined node one); count = their sum.
#define LBM_POOL_MAP_PLAN_COUNT 30
// Several devices (amr_pool.md 8.3, 8.4). The owner of a node is its level's cut count at or
// below its key (lbm_pool_tree_view cuts); `target`, `from` and `need_mask` are map arguments.
#define LBM_POOL_MAP_NEED 31        // need = the need bits of device `target` & need_mask
#define LBM_POOL_MAP_PEER 32        // peer = the need bits of `target` & need_mask when the old
                                    // owner is `from`, else 0; count = nodes with peer != 0
#define LBM_POOL_MAP_OWNER_BELOW 33 // count = patches whose owner is below `target`
#define LBM_POOL_MAP_SLOT_OF 34     // out_u64[i] = the node's slot (-1 as u64); error = none
// Slot origins (docs/spec/force.md 2.4): TABLE_ORIGIN of the slot of every patch this device
// keeps = the patch coordinates at its level (its Morton code decoded); error = no slot.
#define LBM_POOL_MAP_TABLE_ORIGIN 35

// Need bits of a node on a device (amr_pool.md 8.3): why the device holds a slot for it.
#define LBM_POOL_NEED_OWN 1   // the device owns it
#define LBM_POOL_NEED_HALO 2  // a same-level neighbour (26) is owned by the device
#define LBM_POOL_NEED_GSRC 4  // source of an owned ghost, or one of that source's 26 neighbours
#define LBM_POOL_NEED_CKID 8  // child of an owned covered patch
#define LBM_POOL_NEED_MSRC 16 // during a regrid: read by the data move of an owned new patch
#define LBM_POOL_NEED_MIG 32  // during a recut: owned under the new cuts, not under the old ones
#define LBM_POOL_NEED_RFX 64  // within one patch of a ghost whose coarse leaf is an owned interface
                              // patch (the fine refluxing pass reads it, amr_pool.md 13.9)
#define LBM_POOL_NEED_STEP 79 // OWN | HALO | GSRC | CKID | RFX: what a device holds between regrids
#define LBM_POOL_MAX_DEVICES 16

// Decision bits of a node (lbm-mesh adapt.rs; DENY takes the place of VIS, which the
// distance replaces).
#define LBM_POOL_DEC_SEED 1  // input on a REAL node: refinement requested
#define LBM_POOL_DEC_REQ 2   // requested, the buffer included
#define LBM_POOL_DEC_REF 4   // will be refined
#define LBM_POOL_DEC_DENY 8  // refinement that cannot be honoured
#define LBM_POOL_DEC_COK 16  // input on a REAL node: merging allowed
#define LBM_POOL_DEC_VETO 32 // must not be merged: the parent lies in a buffer
#define LBM_POOL_DEC_CAND 64 // member of a group that is still a merge candidate
#define LBM_POOL_DEC_GRP 128 // member of a group that will be merged

// Lock of a REAL node (wall bands, lbm-mesh bands.rs locks), set before every decision.
#define LBM_POOL_LOCK_BAND 1 // band patch: keeps its level
#define LBM_POOL_LOCK_NEXT 2 // leaf of the base mesh: never merged
#define LBM_POOL_DIST_NONE 255 // distance of a node the buffer does not reach

// Arrays of a node pool, in host memory (CPU) or device memory (GPU).
typedef struct lbm_pool_tree_view {
    uint64_t* key;    // [n_nodes] Morton code within the level
    uint8_t* level;   // [n_nodes]
    uint8_t* state;   // [n_nodes] LBM_POOL_VOID ..
    uint8_t* role;    // [n_nodes]
    uint8_t* mark;    // [n_nodes] LBM_POOL_MARK_*, 0 none; kept until the finish (6.3)
    uint8_t* dec;     // [n_nodes] LBM_POOL_DEC_* bits of the decision
    uint8_t* lock;    // [n_nodes] LBM_POOL_LOCK_* of a REAL node, else 0
    uint8_t* dist;    // [n_nodes] buffer distance of the decision
    uint8_t* dist_next; // [n_nodes] the next Jacobi round of dist
    int64_t* child;   // [n_nodes] first node of the child group, or -1
    int64_t* data;    // [n_nodes] data slot, or -1
    int64_t* nbr;     // [n_nodes * 27] same-level nodes; -1 none; <= -2 a marker (6.2)
    int64_t* parent;  // [n_nodes / 8] parent node of every group, or -1
    uint64_t n_nodes; // a multiple of 8
    // Several devices (amr_pool.md 8). One device: n_devices 1, cuts null, every patch owned.
    uint8_t* need;            // [n_nodes] LBM_POOL_NEED_* bits on this device (MAP_NEED)
    uint8_t* peer;            // [n_nodes] work space of MAP_PEER
    const uint64_t* cuts;     // [cut_levels * (n_devices - 1)] Morton keys, non-decreasing per level
    const uint64_t* cuts_old; // the cuts before a recut (8.7); null: the same as cuts
    uint32_t n_devices;       // 1 .. LBM_POOL_MAX_DEVICES
    uint32_t cut_levels;      // levels with cuts; finer levels shift the last one (8.2)
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    // n_own keys of level own_level (increasing) that the cuts of the level order apart from
    // the others: the owner of a key of that level is found from its key with the top bit set
    // for the keys of the set (own_top 1) or for the others (own_top 0), so the set comes after
    // or before the others, and the patch list of the level lists the two parts in that order.
    // n_own 0: no such level.
    const uint64_t* own_keys; // [n_own]
    uint64_t n_own;
    uint32_t own_level;
    uint32_t own_top;
    // ==================== own set of a level: end
} lbm_pool_tree_view;

// Extra inputs and outputs of a CPU map pass.
typedef struct lbm_pool_tree_args {
    const uint64_t* round_offsets; // GHOST_SETUP, SLOT_ASSIGN: the round over this list
    const uint64_t* round_slots;
    uint64_t* out_u64; // one entry per list element
    int64_t* out_i64;  // TABLE_*: the table
    uint64_t out_base; // TABLE_GHOST, TABLE_COVERED: entry of the list's first element
    uint64_t out_len;  // entries of out_i64
    int32_t has_next;  // ROLES: 1 when the next level has nodes
    int32_t max_level; // DECIDE_*: lbm-mesh AdaptOptions
    int32_t min_level;
    int32_t buffer;
    int32_t target;    // NEED, PEER, OWNER_BELOW: the device whose needs are asked
    int32_t from;      // PEER: the sending device (the old owner)
    int32_t need_mask; // NEED, PEER: LBM_POOL_NEED_* bits to keep
} lbm_pool_tree_args;

// ------------------------------------------------------------- CPU: one range per call
//
// `list` null is the identity: element i is node i.

// *out_total = the sum of the selection counts of list[begin .. end).
int32_t lbm_pool_cpu_tree_count(const lbm_pool_tree_view* t, int32_t pass, const uint64_t* list,
                                uint64_t begin, uint64_t end, uint64_t* out_total);
// Writes the selections of list[begin .. end) to out[base ..], in list order.
int32_t lbm_pool_cpu_tree_scatter(const lbm_pool_tree_view* t, int32_t pass,
                                  const uint64_t* list, uint64_t begin, uint64_t end,
                                  uint64_t base, uint64_t* out);
// Runs a map pass over list[begin .. end); *out_errors = the elements that report an error.
int32_t lbm_pool_cpu_tree_map(const lbm_pool_tree_view* t, int32_t pass, const uint64_t* list,
                              uint64_t begin, uint64_t end, const lbm_pool_tree_args* args,
                              uint64_t* out_errors);

// ------------------------------------------------------------- GPU: the node pool of a device
//
// Node arrays, two allocators (groups and data slots), work lists and kernel tables on one
// device. Calls on one handle must not overlap in time; every call waits for its work.
typedef struct lbm_pool_tree_gpu lbm_pool_tree_gpu;

// Allocators of a tree.
#define LBM_POOL_GROUPS 0
#define LBM_POOL_SLOTS 1
// Lists of u64, node capacity entries each. LBM_POOL_LIST_NODES is the identity (read only).
#define LBM_POOL_LIST_NODES (-1)
#define LBM_POOL_LIST_LEVELS 0
#define LBM_POOL_LIST_PATCHES 1
#define LBM_POOL_LIST_SCRATCH 2
#define LBM_POOL_LIST_VALUES 3
#define LBM_POOL_LIST_PATCH_SLOTS 4
#define LBM_POOL_LIST_DROPS 5 // orphan group heads of the finish
#define LBM_POOL_LIST_MOVES 6 // moved patches of one level (data move)
#define LBM_POOL_LIST_REFLUX 7 // interface patches of every level pair (multi-level step, 13.4)
// Tables of i64.
#define LBM_POOL_TABLE_NBR 0     // [slot capacity * 27]
#define LBM_POOL_TABLE_GHOST 1   // [node capacity]
#define LBM_POOL_TABLE_COVERED 2 // [node capacity * 8]
#define LBM_POOL_TABLE_NBR_OLD 3 // [slot capacity * 27]: TABLE_NBR before the derive (data move)
// [slot capacity * 3] int32 patch coordinates of every slot's patch at its level, two to an
// entry: ceil(3 slots / 2) entries (the slot origins of docs/spec/force.md 2.4). A slot keeps
// its entry until it is assigned again, so the old slots a data move reads still hold theirs.
#define LBM_POOL_TABLE_ORIGIN 4

// What a GPU map pass uses besides the nodes; -1 for none.
typedef struct lbm_pool_gpu_tree_args {
    int32_t round;   // LBM_POOL_GROUPS or LBM_POOL_SLOTS: that allocator's last round
    int32_t out_u64; // a list
    int32_t table;   // a table
    int32_t has_next;
    uint64_t out_base;
    int32_t max_level; // DECIDE_*: lbm-mesh AdaptOptions
    int32_t min_level;
    int32_t buffer;
    int32_t target;    // as lbm_pool_tree_args
    int32_t from;
    int32_t need_mask;
} lbm_pool_gpu_tree_args;

// A tree of n_groups groups (8 VOID nodes each, rows -1) and n_slots data slots, both
// allocators empty.
int32_t lbm_pool_tree_gpu_create(int32_t device, uint64_t n_groups, uint64_t n_slots,
                                 lbm_pool_tree_gpu** out);
// Waits for pending work and frees everything. Null is accepted.
int32_t lbm_pool_tree_gpu_destroy(lbm_pool_tree_gpu* t);
// The cuts of several devices (amr_pool.md 8.2): cuts[cut_levels * (n_devices - 1)] and the
// cuts before a recut (null: none). n_devices 1 with null cuts is one device.
int32_t lbm_pool_tree_gpu_set_cuts(lbm_pool_tree_gpu* t, uint32_t n_devices, uint32_t cut_levels,
                                   const uint64_t* cuts, const uint64_t* cuts_old);
// The own set of a level (amr_pool.md 14.64, C-D96, lbm_pool_tree_view::own_keys): n_own keys
// (increasing) of level own_level, ordered after the others when own_top is 1. n_own 0 drops it.
int32_t lbm_pool_tree_gpu_set_own(lbm_pool_tree_gpu* t, uint32_t own_level, uint32_t own_top,
                                  uint64_t n_own, const uint64_t* own_keys);
// Raises the capacity of an allocator (never lowers it). New groups come with VOID nodes.
int32_t lbm_pool_tree_gpu_grow(lbm_pool_tree_gpu* t, int32_t pool, uint64_t capacity);
int32_t lbm_pool_tree_gpu_pool_state(const lbm_pool_tree_gpu* t, int32_t pool,
                                     uint64_t* out_capacity, uint64_t* out_hwm);
// As lbm_pool_gpu_restore and lbm_pool_gpu_live, for one allocator of the tree.
int32_t lbm_pool_tree_gpu_restore(lbm_pool_tree_gpu* t, int32_t pool, const uint8_t* live,
                                  uint64_t hwm);
int32_t lbm_pool_tree_gpu_live(lbm_pool_tree_gpu* t, int32_t pool, uint8_t* out, uint64_t first,
                               uint64_t count);
// Copies groups [first, first + count) between the device and a host view whose arrays start
// at node 8 first (parent at group first).
int32_t lbm_pool_tree_gpu_put_groups(lbm_pool_tree_gpu* t, const lbm_pool_tree_view* host,
                                     uint64_t first, uint64_t count);
int32_t lbm_pool_tree_gpu_get_groups(lbm_pool_tree_gpu* t, const lbm_pool_tree_view* host,
                                     uint64_t first, uint64_t count);
int32_t lbm_pool_tree_gpu_put_list(lbm_pool_tree_gpu* t, int32_t list, uint64_t at,
                                   const uint64_t* src, uint64_t n);
int32_t lbm_pool_tree_gpu_get_list(lbm_pool_tree_gpu* t, int32_t list, uint64_t at,
                                   uint64_t* dst, uint64_t n);
int32_t lbm_pool_tree_gpu_get_table(lbm_pool_tree_gpu* t, int32_t table, uint64_t at,
                                    int64_t* dst, uint64_t n);
// Selection pass from list src [begin, begin + n) into list dst from `at`; *out_count = the
// entries written.
int32_t lbm_pool_tree_gpu_select(lbm_pool_tree_gpu* t, int32_t pass, int32_t src, uint64_t begin,
                                 uint64_t n, int32_t dst, uint64_t at, uint64_t* out_count);
// Map pass over list [begin, begin + n); *out_errors = the elements that report an error.
int32_t lbm_pool_tree_gpu_map(lbm_pool_tree_gpu* t, int32_t pass, int32_t list, uint64_t begin,
                              uint64_t n, const lbm_pool_gpu_tree_args* args,
                              uint64_t* out_errors);
// One allocation round of `pool` (as lbm_pool_gpu_allocate) whose counts are the map pass
// count_pass over the list; the round stays on the device for the next map pass.
int32_t lbm_pool_tree_gpu_allocate(lbm_pool_tree_gpu* t, int32_t pool, int32_t count_pass,
                                   int32_t list, uint64_t begin, uint64_t n,
                                   uint64_t* out_total, uint64_t* out_available,
                                   int32_t* out_done);
// Releases the values list [begin, begin + n) to `pool` (as lbm_pool_gpu_release).
int32_t lbm_pool_tree_gpu_release(lbm_pool_tree_gpu* t, int32_t pool, int32_t list,
                                  uint64_t begin, uint64_t n);

#ifdef __cplusplus
}
#endif
