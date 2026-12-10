//! Raw declarations of the C ABI in `cxx/include/lbm_wall.h`: the cut-cell wall and wall model
//! kernels (`docs/spec/wall_kernel.md`). Keep this file in step with that header.

use crate::ffi::{LbmGpuAaLevel, LbmGpuLevel, LbmLevelView};

/// Function numbers of [`lbm_cpu_wall_math_eval`] and [`lbm_gpu_wall_math_eval`].
pub const LBM_WALL_MATH_EXP: i32 = 0;
pub const LBM_WALL_MATH_LN: i32 = 1;
pub const LBM_WALL_MATH_U_PLUS: i32 = 2;
pub const LBM_WALL_MATH_EDDY_RATIO: i32 = 3;
/// Three inputs per value: `u`, `y`, `nu`.
pub const LBM_WALL_MATH_U_TAU: i32 = 4;
/// `det_asin(x)` (the compressible wall law, `wall_kernel.md` 8.6).
pub const LBM_WALL_MATH_ASIN: i32 = 5;

unsafe extern "C" {
    /// `out[i]` = function `fun` of `input[i k .. i k + k]` (`k` = 3 for
    /// [`LBM_WALL_MATH_U_TAU`], else 1), Spalding's constants `kappa` and `b`.
    pub fn lbm_cpu_wall_math_eval(
        fun: i32,
        kappa: f64,
        b: f64,
        input: *const f64,
        out: *mut f64,
        n: u32,
    ) -> i32;
    pub fn lbm_gpu_wall_math_eval(
        device: i32,
        fun: i32,
        kappa: f64,
        b: f64,
        input: *const f64,
        out: *mut f64,
        n: u32,
    ) -> i32;
}

// ---------------------------------------------------------------- W1: wall-node level

/// `lbm_wall_table`: the wall-node table of `docs/spec/wall_kernel.md` 3 (host arrays; the
/// create functions copy them). `lbm_wall::KernelTable` holds the same arrays.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmWallTable {
    pub n_nodes: i64,
    pub n_patches: i64,
    pub n_secondary: i64,
    pub n_links: i64,
    pub n_collected: i64,
    pub n_edges: i64,
    pub n_rows: i64,
    pub node_slot: *const i64,
    pub kind: *const u8,
    pub in_case: *const u8,
    pub in_start: *const i64,
    pub in_node: *const i64,
    pub in_w: *const f64,
    pub refl_w: *const f64,
    pub col_start: *const i64,
    pub col_dir: *const u8,
    pub col_vol: *const f64,
    pub col_uw: *const u32,
    pub uw_node: *const u32,
    pub uw: *const f64,
    pub geom: *const f64,
    pub frame: *const f64,
    pub cap_inv: *const f64,
    pub wall_y: *const f64,
    pub area: *const f64,
    pub sample_ref: *const i64,
    pub sample_y: *const f64,
    pub grad_ref: *const i64,
    pub grad_wall: *const u32,
    pub mass_g: *const f64,
    pub mass_vbar: *const f64,
    pub adj_start: *const i64,
    pub adj_node: *const i64,
    pub adj_h: *const f64,
    pub out_slot: *const i64,
    /// Wall elements (`docs/spec/wall.md` 5.2): `n_surfels = 0` without them, with
    /// `sf_start = [0]`, `nd_start` all zero and `node_surfel` all -1.
    pub n_surfels: i64,
    pub n_surfel_entries: i64,
    pub n_node_entries: i64,
    pub sf_owner: *const i64,
    pub sf_normal: *const f64,
    pub sf_area: *const f64,
    pub sf_start: *const i64,
    pub sf_node: *const i64,
    pub sf_dir: *const u8,
    pub sf_vol: *const f64,
    pub nd_start: *const i64,
    pub nd_surfel: *const i64,
    pub nd_dir: *const u8,
    pub nd_vol: *const f64,
    pub node_surfel: *const i64,
    /// `[n][3]`: the node's cell in cells of the level, in the frame of the patch origins
    /// (origin * 4 + cell): the position of the body force (`docs/spec/force.md` 2.4).
    pub node_cell: *const i32,
}

/// `lbm_wall_params`: the collision parameters (`lbm::Params`), Spalding's constants and
/// the storage of the F slots (`LBM_STORAGE_FP64`, `_FX64` or `_INT64`, with `frac`), and for
/// the integer path the constants and the CPU range record.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmWallParams {
    pub nu: f64,
    pub r_zeta: f64,
    pub omega2: f64,
    pub sigma: f64,
    pub c_wale: f64,
    /// As `LbmParams::force` (`docs/spec/force.md` 2.4).
    pub force: crate::ffi::LbmForceStep,
    pub use_grad: i32,
    pub storage: i32,
    pub kappa: f64,
    pub b: f64,
    pub frac: i32,
    /// [`LBM_WALL_AA_NONE`] on a two-buffer level; [`LBM_WALL_AA_EVEN`] or
    /// [`LBM_WALL_AA_ODD`], the parity of the step, on a one-buffer level (W3b).
    pub aa_step: i32,
    pub int_consts: *const crate::ffi::LbmIntConsts,
    pub overflow: *mut u32,
}

impl Default for LbmWallParams {
    fn default() -> Self {
        LbmWallParams {
            nu: 0.0,
            r_zeta: 0.0,
            omega2: 0.0,
            sigma: 0.0,
            c_wale: 0.0,
            force: crate::ffi::LbmForceStep::default(),
            use_grad: 0,
            storage: 0,
            kappa: 0.0,
            b: 0.0,
            frac: 0,
            aa_step: LBM_WALL_AA_NONE,
            int_consts: std::ptr::null(),
            overflow: std::ptr::null_mut(),
        }
    }
}

/// `LbmWallParams::aa_step`.
pub const LBM_WALL_AA_NONE: i32 = 0;
pub const LBM_WALL_AA_EVEN: i32 = 1;
pub const LBM_WALL_AA_ODD: i32 = 2;

/// Stages of `lbm_wall_*_stage`.
pub const LBM_WALL_STAGE_MACRO: i32 = 1;
pub const LBM_WALL_STAGE_WALL_FUNCTION: i32 = 2;
pub const LBM_WALL_STAGE_COLLIDE: i32 = 3;
pub const LBM_WALL_STAGE_REFLECT: i32 = 4;
pub const LBM_WALL_STAGE_MASS: i32 = 5;
pub const LBM_WALL_STAGE_GATHER: i32 = 6;
pub const LBM_WALL_STAGE_SWAP: i32 = 7;

/// Buffers of `lbm_wall_*_set` and `lbm_wall_*_get` (values per node in the comment).
pub const LBM_WALL_BUF_F: i32 = 0; // 27
pub const LBM_WALL_BUF_F_DST: i32 = 1; // 27
pub const LBM_WALL_BUF_M: i32 = 2; // 4
pub const LBM_WALL_BUF_POST: i32 = 3; // 27
pub const LBM_WALL_BUF_REFL: i32 = 4; // 27
pub const LBM_WALL_BUF_U_TAU: i32 = 5; // 1
pub const LBM_WALL_BUF_T_DIR: i32 = 6; // 3
pub const LBM_WALL_BUF_X: i32 = 7; // 3
pub const LBM_WALL_BUF_EXCHANGE: i32 = 8; // 3
pub const LBM_WALL_BUF_FRICTION: i32 = 9; // 3
pub const LBM_WALL_BUF_DM: i32 = 10; // 1
pub const LBM_WALL_BUF_DRHO: i32 = 11; // 1
pub const LBM_WALL_BUF_NU_T: i32 = 12; // 1
pub const LBM_WALL_BUF_CARRY: i32 = 13; // 1: integer path, K6 rounding remainder (units 2^-frac)

/// Opaque CPU and GPU wall-node levels.
#[repr(C)]
pub struct LbmWallCpu {
    _private: [u8; 0],
}
#[repr(C)]
pub struct LbmWallGpu {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn lbm_wall_cpu_create(table: *const LbmWallTable, out: *mut *mut LbmWallCpu) -> i32;
    pub fn lbm_wall_cpu_destroy(level: *mut LbmWallCpu) -> i32;
    pub fn lbm_wall_cpu_set(level: *mut LbmWallCpu, buf: i32, src: *const f64, values: u64)
    -> i32;
    pub fn lbm_wall_cpu_get(level: *const LbmWallCpu, buf: i32, dst: *mut f64, values: u64)
    -> i32;
    /// One stage on the table nodes `[begin, end)`.
    pub fn lbm_wall_cpu_stage(
        level: *mut LbmWallCpu,
        stage: i32,
        params: *const LbmWallParams,
        begin: u64,
        end: u64,
    ) -> i32;
    pub fn lbm_wall_gpu_create(
        device: i32,
        table: *const LbmWallTable,
        out: *mut *mut LbmWallGpu,
    ) -> i32;
    pub fn lbm_wall_gpu_destroy(level: *mut LbmWallGpu) -> i32;
    pub fn lbm_wall_gpu_set(level: *mut LbmWallGpu, buf: i32, src: *const f64, values: u64)
    -> i32;
    pub fn lbm_wall_gpu_get(level: *const LbmWallGpu, buf: i32, dst: *mut f64, values: u64)
    -> i32;
    /// One stage on all table nodes.
    pub fn lbm_wall_gpu_stage(level: *mut LbmWallGpu, stage: i32, params: *const LbmWallParams)
    -> i32;
}

// W2: the wall level on the buffers of a regular level (`lbm_wall.h`), and the wall-node bits
// of a GPU level (`lbm_capi.h`).
unsafe extern "C" {
    pub fn lbm_wall_cpu_set_on(
        level: *mut LbmWallCpu,
        on: *const LbmLevelView,
        storage: i32,
        frac: i32,
        buf: i32,
        src: *const f64,
        values: u64,
    ) -> i32;
    pub fn lbm_wall_cpu_get_on(
        level: *const LbmWallCpu,
        on: *const LbmLevelView,
        storage: i32,
        frac: i32,
        buf: i32,
        dst: *mut f64,
        values: u64,
    ) -> i32;
    /// One stage on the table nodes `[begin, end)` with the buffers of `on`.
    pub fn lbm_wall_cpu_stage_on(
        level: *mut LbmWallCpu,
        on: *const LbmLevelView,
        stage: i32,
        params: *const LbmWallParams,
        begin: u64,
        end: u64,
    ) -> i32;
    pub fn lbm_wall_gpu_set_on(
        level: *mut LbmWallGpu,
        on: *mut LbmGpuLevel,
        storage: i32,
        frac: i32,
        buf: i32,
        src: *const f64,
        values: u64,
    ) -> i32;
    pub fn lbm_wall_gpu_get_on(
        level: *mut LbmWallGpu,
        on: *mut LbmGpuLevel,
        storage: i32,
        frac: i32,
        buf: i32,
        dst: *mut f64,
        values: u64,
    ) -> i32;
    /// One stage on all table nodes, queued on the stream of `on`.
    pub fn lbm_wall_gpu_stage_on(
        level: *mut LbmWallGpu,
        on: *mut LbmGpuLevel,
        stage: i32,
        params: *const LbmWallParams,
    ) -> i32;
    /// The wall-node bits of a GPU level, `[n_patches]` host words (null removes them).
    pub fn lbm_gpu_level_set_wall_mask(level: *mut LbmGpuLevel, host_mask: *const u64) -> i32;
}

// W3b: the wall level on a one-buffer level (`lbm_wall.h`), and the wall-node bits and view of
// a one-buffer GPU level (`lbm_capi.h`).
unsafe extern "C" {
    /// AA mode on (`on` = 1: node F buffers allocated, zeroed) or off.
    pub fn lbm_wall_cpu_set_aa(level: *mut LbmWallCpu, on: i32) -> i32;
    pub fn lbm_wall_gpu_set_aa(level: *mut LbmWallGpu, on: i32) -> i32;
    pub fn lbm_wall_gpu_set_on_aa(
        level: *mut LbmWallGpu,
        on: *mut LbmGpuAaLevel,
        storage: i32,
        frac: i32,
        buf: i32,
        src: *const f64,
        values: u64,
    ) -> i32;
    pub fn lbm_wall_gpu_get_on_aa(
        level: *mut LbmWallGpu,
        on: *mut LbmGpuAaLevel,
        storage: i32,
        frac: i32,
        buf: i32,
        dst: *mut f64,
        values: u64,
    ) -> i32;
    /// One stage on all table nodes, queued on the stream of `on`.
    pub fn lbm_wall_gpu_stage_on_aa(
        level: *mut LbmWallGpu,
        on: *mut LbmGpuAaLevel,
        stage: i32,
        params: *const LbmWallParams,
    ) -> i32;
    /// The wall-node bits of a one-buffer GPU level, `[n_patches]` host words (null removes
    /// them).
    pub fn lbm_gpu_aa_level_set_wall_mask(level: *mut LbmGpuAaLevel, host_mask: *const u64)
    -> i32;
}
