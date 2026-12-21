//! Raw declarations of the C ABI in `cxx/include/lbm_pool.h`: the slot allocator, the integer
//! sums and the node pool of the patch pool of device-resident AMR (`docs/spec/amr_pool.md`).
//! Keep this file in step with that header: same names, same field order. The safe types are
//! in the `lbm-pool` crate.

/// `lbm_pool_i128`: a two's-complement 128-bit integer, `hi * 2^64 + lo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LbmPoolI128 {
    pub lo: u64,
    pub hi: i64,
}

impl LbmPoolI128 {
    pub fn get(self) -> i128 {
        ((self.hi as i128) << 64) | self.lo as i128
    }
}

impl From<i128> for LbmPoolI128 {
    fn from(v: i128) -> Self {
        LbmPoolI128 {
            lo: v as u64,
            hi: (v >> 64) as i64,
        }
    }
}

/// Opaque `lbm_pool_gpu`.
#[repr(C)]
pub struct LbmPoolGpu {
    _private: [u8; 0],
}

unsafe extern "C" {
    // ------------------------------------------------------------ CPU: one range per call
    pub fn lbm_pool_cpu_free_count(
        live: *const u8,
        begin: u64,
        end: u64,
        out_count: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_free_scatter(
        live: *const u8,
        begin: u64,
        end: u64,
        base: u64,
        free_list: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_count_sum(
        counts: *const u64,
        begin: u64,
        end: u64,
        out_total: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_count_scan(
        counts: *const u64,
        begin: u64,
        end: u64,
        base: u64,
        offsets: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_assign(
        free_list: *const u64,
        n_free: u64,
        hwm: u64,
        begin: u64,
        end: u64,
        slots: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_release_check(
        live: *const u8,
        hwm: u64,
        slots: *const u64,
        begin: u64,
        end: u64,
        out_bad: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_set_live(
        live: *mut u8,
        slots: *const u64,
        begin: u64,
        end: u64,
        value: u8,
    ) -> i32;
    pub fn lbm_pool_cpu_patch_sum(
        f: *const i64,
        n_patches: u64,
        slots: *const u64,
        begin: u64,
        end: u64,
        out_sum: *mut LbmPoolI128,
    ) -> i32;

    // ------------------------------------------------------------ GPU: the allocator of a pool
    pub fn lbm_pool_gpu_create(device: i32, capacity: u64, out_pool: *mut *mut LbmPoolGpu) -> i32;
    pub fn lbm_pool_gpu_destroy(pool: *mut LbmPoolGpu) -> i32;
    pub fn lbm_pool_gpu_state(
        pool: *const LbmPoolGpu,
        out_capacity: *mut u64,
        out_hwm: *mut u64,
    ) -> i32;
    pub fn lbm_pool_gpu_grow(pool: *mut LbmPoolGpu, capacity: u64) -> i32;
    pub fn lbm_pool_gpu_restore(pool: *mut LbmPoolGpu, live: *const u8, hwm: u64) -> i32;
    pub fn lbm_pool_gpu_live(
        pool: *mut LbmPoolGpu,
        out_live: *mut u8,
        first: u64,
        count: u64,
    ) -> i32;
    pub fn lbm_pool_gpu_free_list(
        pool: *mut LbmPoolGpu,
        out_list: *mut u64,
        out_len: u64,
        out_n_free: *mut u64,
    ) -> i32;
    pub fn lbm_pool_gpu_allocate(
        pool: *mut LbmPoolGpu,
        counts: *const u64,
        n: u64,
        out_total: *mut u64,
        out_available: *mut u64,
        out_done: *mut i32,
    ) -> i32;
    pub fn lbm_pool_gpu_round_sizes(
        pool: *const LbmPoolGpu,
        out_n: *mut u64,
        out_total: *mut u64,
    ) -> i32;
    pub fn lbm_pool_gpu_round_offsets(pool: *mut LbmPoolGpu, out: *mut u64, count: u64) -> i32;
    pub fn lbm_pool_gpu_round_slots(pool: *mut LbmPoolGpu, out: *mut u64, count: u64) -> i32;
    pub fn lbm_pool_gpu_release(pool: *mut LbmPoolGpu, slots: *const u64, n: u64) -> i32;
    pub fn lbm_pool_gpu_scan(
        pool: *mut LbmPoolGpu,
        counts: *const u64,
        n: u64,
        out_offsets: *mut u64,
    ) -> i32;
    pub fn lbm_pool_gpu_patch_sum(
        pool: *mut LbmPoolGpu,
        f: *const i64,
        n_patches: u64,
        slots: *const u64,
        n: u64,
        out_sum: *mut LbmPoolI128,
    ) -> i32;
    pub fn lbm_pool_gpu_selftest_scan64(
        device: i32,
        n: u64,
        out_total: *mut u64,
        out_bad: *mut u64,
    ) -> i32;
}

// ============================================================= node pool (section 4, step 2)

pub const LBM_POOL_VOID: u8 = 0;
pub const LBM_POOL_REAL: u8 = 1;
pub const LBM_POOL_INNER: u8 = 2;
pub const LBM_POOL_ABSENT: u8 = 3;
pub const LBM_POOL_GHOST: u8 = 4;

pub const LBM_POOL_ROLE_COVERED: u8 = 1;
pub const LBM_POOL_ROLE_UNBALANCED: u8 = 2;

pub const LBM_POOL_SEL_EXPAND: i32 = 0;
pub const LBM_POOL_SEL_REAL: i32 = 1;
pub const LBM_POOL_SEL_GHOST: i32 = 2;
pub const LBM_POOL_SEL_COVERED: i32 = 3;
pub const LBM_POOL_SEL_ORPHAN: i32 = 4;
pub const LBM_POOL_SEL_SLOT_DROP: i32 = 5;
pub const LBM_POOL_SEL_ERODE: i32 = 6;
pub const LBM_POOL_SEL_UNBALANCED: i32 = 7;
pub const LBM_POOL_SEL_MOVED: i32 = 8;
/// Several devices (`amr_pool.md` 8.4): a node whose `peer` byte is not 0.
pub const LBM_POOL_SEL_PEER: i32 = 9;
/// Multi-level step (`amr_pool.md` 13.4): REAL node this device owns with a covered patch
/// among its 26 same-level neighbours.
pub const LBM_POOL_SEL_INTERFACE: i32 = 10;
// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
/// REAL, GHOST and COVERED of the nodes whose key is in the own set of the view
/// (`LbmPoolTreeView::own_keys`), and of those whose key is not.
pub const LBM_POOL_SEL_REAL_OWN: i32 = 11;
pub const LBM_POOL_SEL_REAL_REST: i32 = 12;
pub const LBM_POOL_SEL_GHOST_OWN: i32 = 13;
pub const LBM_POOL_SEL_GHOST_REST: i32 = 14;
pub const LBM_POOL_SEL_COVERED_OWN: i32 = 15;
pub const LBM_POOL_SEL_COVERED_REST: i32 = 16;
// ==================== own set of a level: end

pub const LBM_POOL_MAP_ROWS: i32 = 0;
pub const LBM_POOL_MAP_ROLES: i32 = 1;
pub const LBM_POOL_MAP_COUNT_GROUP: i32 = 2;
pub const LBM_POOL_MAP_GHOST_SETUP: i32 = 3;
pub const LBM_POOL_MAP_GHOST_ROWS: i32 = 4;
pub const LBM_POOL_MAP_RESOLVE: i32 = 5;
pub const LBM_POOL_MAP_COUNT_SLOT: i32 = 6;
pub const LBM_POOL_MAP_SLOT_ASSIGN: i32 = 7;
pub const LBM_POOL_MAP_DATA_DROP: i32 = 8;
pub const LBM_POOL_MAP_GROUP_FREE: i32 = 9;
pub const LBM_POOL_MAP_TABLE_NBR: i32 = 10;
pub const LBM_POOL_MAP_TABLE_GHOST: i32 = 11;
pub const LBM_POOL_MAP_TABLE_COVERED: i32 = 12;
pub const LBM_POOL_MAP_CHECK_MARKS: i32 = 13;
pub const LBM_POOL_MAP_COUNT_REFINE: i32 = 14;
pub const LBM_POOL_MAP_STRUCTURE: i32 = 15;
pub const LBM_POOL_MAP_DETACH: i32 = 16;
pub const LBM_POOL_MAP_ORPHAN: i32 = 17;
pub const LBM_POOL_MAP_CLEAR_MARK: i32 = 18;

pub const LBM_POOL_MARK_REFINE: u8 = 1;
pub const LBM_POOL_MARK_MERGE: u8 = 2;

pub const LBM_POOL_MAP_DECIDE_SEED: i32 = 19;
pub const LBM_POOL_MAP_DECIDE_RELAX: i32 = 20;
pub const LBM_POOL_MAP_DECIDE_COMMIT: i32 = 21;
pub const LBM_POOL_MAP_DECIDE_BUFFER: i32 = 22;
pub const LBM_POOL_MAP_DECIDE_CLOSE: i32 = 23;
pub const LBM_POOL_MAP_DECIDE_DENY: i32 = 24;
pub const LBM_POOL_MAP_DECIDE_REDO: i32 = 25;
pub const LBM_POOL_MAP_DECIDE_CAND: i32 = 26;
pub const LBM_POOL_MAP_DECIDE_UNCAND: i32 = 27;
pub const LBM_POOL_MAP_DECIDE_GROUP: i32 = 28;
pub const LBM_POOL_MAP_DECIDE_MARK: i32 = 29;
/// Threshold search (`pool_plan_ffi.rs`): patches a node holds once derived; count = the sum.
pub const LBM_POOL_MAP_PLAN_COUNT: i32 = 30;
/// Several devices (`amr_pool.md` 8.3, 8.4).
pub const LBM_POOL_MAP_NEED: i32 = 31;
pub const LBM_POOL_MAP_PEER: i32 = 32;
pub const LBM_POOL_MAP_OWNER_BELOW: i32 = 33;
pub const LBM_POOL_MAP_SLOT_OF: i32 = 34;
/// Slot origins (`docs/spec/force.md` 2.4): the patch coordinates of every kept patch's slot.
pub const LBM_POOL_MAP_TABLE_ORIGIN: i32 = 35;

/// Need bits of a node on a device (`amr_pool.md` 8.3).
pub const LBM_POOL_NEED_OWN: u8 = 1;
pub const LBM_POOL_NEED_HALO: u8 = 2;
pub const LBM_POOL_NEED_GSRC: u8 = 4;
pub const LBM_POOL_NEED_CKID: u8 = 8;
pub const LBM_POOL_NEED_MSRC: u8 = 16;
pub const LBM_POOL_NEED_MIG: u8 = 32;
pub const LBM_POOL_NEED_RFX: u8 = 64;
pub const LBM_POOL_NEED_STEP: u8 = 79;
pub const LBM_POOL_MAX_DEVICES: u32 = 16;

pub const LBM_POOL_DEC_SEED: u8 = 1;
pub const LBM_POOL_DEC_REQ: u8 = 2;
pub const LBM_POOL_DEC_REF: u8 = 4;
pub const LBM_POOL_DEC_DENY: u8 = 8;
pub const LBM_POOL_DEC_COK: u8 = 16;
pub const LBM_POOL_DEC_VETO: u8 = 32;
pub const LBM_POOL_DEC_CAND: u8 = 64;
pub const LBM_POOL_DEC_GRP: u8 = 128;
pub const LBM_POOL_LOCK_BAND: u8 = 1;
pub const LBM_POOL_LOCK_NEXT: u8 = 2;
pub const LBM_POOL_DIST_NONE: u8 = 255;

pub const LBM_POOL_GROUPS: i32 = 0;
pub const LBM_POOL_SLOTS: i32 = 1;

pub const LBM_POOL_LIST_NODES: i32 = -1;
pub const LBM_POOL_LIST_LEVELS: i32 = 0;
pub const LBM_POOL_LIST_PATCHES: i32 = 1;
pub const LBM_POOL_LIST_SCRATCH: i32 = 2;
pub const LBM_POOL_LIST_VALUES: i32 = 3;
pub const LBM_POOL_LIST_PATCH_SLOTS: i32 = 4;
pub const LBM_POOL_LIST_DROPS: i32 = 5;
pub const LBM_POOL_LIST_MOVES: i32 = 6;
pub const LBM_POOL_LIST_REFLUX: i32 = 7;

pub const LBM_POOL_TABLE_NBR: i32 = 0;
pub const LBM_POOL_TABLE_GHOST: i32 = 1;
pub const LBM_POOL_TABLE_COVERED: i32 = 2;
pub const LBM_POOL_TABLE_NBR_OLD: i32 = 3;
/// `[slot][3]` int32 patch coordinates, two to an entry (`ceil(3 slots / 2)` entries).
pub const LBM_POOL_TABLE_ORIGIN: i32 = 4;

/// `lbm_pool_tree_view`: arrays of a node pool.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmPoolTreeView {
    pub key: *mut u64,
    pub level: *mut u8,
    pub state: *mut u8,
    pub role: *mut u8,
    pub mark: *mut u8,
    pub dec: *mut u8,
    pub lock: *mut u8,
    pub dist: *mut u8,
    pub dist_next: *mut u8,
    pub child: *mut i64,
    pub data: *mut i64,
    pub nbr: *mut i64,
    pub parent: *mut i64,
    pub n_nodes: u64,
    pub need: *mut u8,
    pub peer: *mut u8,
    pub cuts: *const u64,
    pub cuts_old: *const u64,
    pub n_devices: u32,
    pub cut_levels: u32,
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    pub own_keys: *const u64,
    pub n_own: u64,
    pub own_level: u32,
    pub own_top: u32,
    // ==================== own set of a level: end
}

/// `lbm_pool_tree_args`: extra inputs and outputs of a CPU map pass.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmPoolTreeArgs {
    pub round_offsets: *const u64,
    pub round_slots: *const u64,
    pub out_u64: *mut u64,
    pub out_i64: *mut i64,
    pub out_base: u64,
    pub out_len: u64,
    pub has_next: i32,
    pub max_level: i32,
    pub min_level: i32,
    pub buffer: i32,
    pub target: i32,
    pub from: i32,
    pub need_mask: i32,
}

impl Default for LbmPoolTreeArgs {
    fn default() -> Self {
        LbmPoolTreeArgs {
            round_offsets: std::ptr::null(),
            round_slots: std::ptr::null(),
            out_u64: std::ptr::null_mut(),
            out_i64: std::ptr::null_mut(),
            out_base: 0,
            out_len: 0,
            has_next: 0,
            max_level: 0,
            min_level: 0,
            buffer: 0,
            target: 0,
            from: 0,
            need_mask: 0,
        }
    }
}

/// `lbm_pool_gpu_tree_args`: what a GPU map pass uses besides the nodes, -1 for none.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmPoolGpuTreeArgs {
    pub round: i32,
    pub out_u64: i32,
    pub table: i32,
    pub has_next: i32,
    pub out_base: u64,
    pub max_level: i32,
    pub min_level: i32,
    pub buffer: i32,
    pub target: i32,
    pub from: i32,
    pub need_mask: i32,
}

impl Default for LbmPoolGpuTreeArgs {
    fn default() -> Self {
        LbmPoolGpuTreeArgs {
            round: -1,
            out_u64: -1,
            table: -1,
            has_next: 0,
            out_base: 0,
            max_level: 0,
            min_level: 0,
            buffer: 0,
            target: 0,
            from: 0,
            need_mask: 0,
        }
    }
}

/// Opaque `lbm_pool_tree_gpu`.
#[repr(C)]
pub struct LbmPoolTreeGpu {
    _private: [u8; 0],
}

unsafe extern "C" {
    // ------------------------------------------------------------ CPU: one range per call
    pub fn lbm_pool_cpu_tree_count(
        t: *const LbmPoolTreeView,
        pass: i32,
        list: *const u64,
        begin: u64,
        end: u64,
        out_total: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_tree_scatter(
        t: *const LbmPoolTreeView,
        pass: i32,
        list: *const u64,
        begin: u64,
        end: u64,
        base: u64,
        out: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_tree_map(
        t: *const LbmPoolTreeView,
        pass: i32,
        list: *const u64,
        begin: u64,
        end: u64,
        args: *const LbmPoolTreeArgs,
        out_errors: *mut u64,
    ) -> i32;

    // ------------------------------------------------------------ GPU: the node pool of a device
    pub fn lbm_pool_tree_gpu_create(
        device: i32,
        n_groups: u64,
        n_slots: u64,
        out: *mut *mut LbmPoolTreeGpu,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_destroy(t: *mut LbmPoolTreeGpu) -> i32;
    pub fn lbm_pool_tree_gpu_grow(t: *mut LbmPoolTreeGpu, pool: i32, capacity: u64) -> i32;
    pub fn lbm_pool_tree_gpu_set_cuts(
        t: *mut LbmPoolTreeGpu,
        n_devices: u32,
        cut_levels: u32,
        cuts: *const u64,
        cuts_old: *const u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_set_own(t: *mut LbmPoolTreeGpu, own_level: u32, own_top: u32, n_own: u64, own_keys: *const u64) -> i32;
    pub fn lbm_pool_tree_gpu_pool_state(
        t: *const LbmPoolTreeGpu,
        pool: i32,
        out_capacity: *mut u64,
        out_hwm: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_restore(
        t: *mut LbmPoolTreeGpu,
        pool: i32,
        live: *const u8,
        hwm: u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_live(
        t: *mut LbmPoolTreeGpu,
        pool: i32,
        out: *mut u8,
        first: u64,
        count: u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_put_groups(
        t: *mut LbmPoolTreeGpu,
        host: *const LbmPoolTreeView,
        first: u64,
        count: u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_get_groups(
        t: *mut LbmPoolTreeGpu,
        host: *const LbmPoolTreeView,
        first: u64,
        count: u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_put_list(
        t: *mut LbmPoolTreeGpu,
        list: i32,
        at: u64,
        src: *const u64,
        n: u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_get_list(
        t: *mut LbmPoolTreeGpu,
        list: i32,
        at: u64,
        dst: *mut u64,
        n: u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_get_table(
        t: *mut LbmPoolTreeGpu,
        table: i32,
        at: u64,
        dst: *mut i64,
        n: u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_select(
        t: *mut LbmPoolTreeGpu,
        pass: i32,
        src: i32,
        begin: u64,
        n: u64,
        dst: i32,
        at: u64,
        out_count: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_map(
        t: *mut LbmPoolTreeGpu,
        pass: i32,
        list: i32,
        begin: u64,
        n: u64,
        args: *const LbmPoolGpuTreeArgs,
        out_errors: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_allocate(
        t: *mut LbmPoolTreeGpu,
        pool: i32,
        count_pass: i32,
        list: i32,
        begin: u64,
        n: u64,
        out_total: *mut u64,
        out_available: *mut u64,
        out_done: *mut i32,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_release(
        t: *mut LbmPoolTreeGpu,
        pool: i32,
        list: i32,
        begin: u64,
        n: u64,
    ) -> i32;
}
