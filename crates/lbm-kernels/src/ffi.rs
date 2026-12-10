//! Raw declarations of the C ABI in `cxx/include/lbm_capi.h`. Keep this file in step with
//! that header: same names, same field order.

use std::os::raw::{c_char, c_void};

pub const LBM_OK: i32 = 0;
pub const LBM_ERR_INVALID_ARG: i32 = -1;
pub const LBM_ERR_CUDA: i32 = -2;
pub const LBM_ERR_OUT_OF_MEMORY: i32 = -3;
pub const LBM_ERR_NO_DEVICE: i32 = -4;

pub const LBM_STORAGE_FP64: i32 = 0;
pub const LBM_STORAGE_FX64: i32 = 1;
pub const LBM_STORAGE_INT64: i32 = 2;

pub const LBM_CHECK_NONE: i32 = 0;
pub const LBM_CHECK_RANGE: i32 = 1;
pub const LBM_CHECK_FULL: i32 = 2;

pub const LBM_RANGE_DENSITY: u32 = 1;
pub const LBM_RANGE_VELOCITY: u32 = 2;
pub const LBM_RANGE_STRESS: u32 = 4;
pub const LBM_RANGE_VISCOSITY: u32 = 8;
pub const LBM_RANGE_VALUE: u32 = 16;
pub const LBM_RANGE_WRAPPED: u32 = 64;

pub const LBM_BUF_F_SRC: i32 = 0;
pub const LBM_BUF_F_DST: i32 = 1;
pub const LBM_BUF_M: i32 = 2;
pub const LBM_BUF_FLAGS: i32 = 3;
pub const LBM_BUF_NBR: i32 = 4;
pub const LBM_BUF_WALL: i32 = 5;

pub const LBM_LINK_SEND: i32 = 0;
pub const LBM_LINK_RECV: i32 = 1;

pub const LBM_GPU_MARKS: i32 = 16;

pub const LBM_LAYOUT_PATCH_BLOCK: i32 = 0;
pub const LBM_LAYOUT_4PATCH_BLOCK: i32 = 1;
pub const LBM_LAYOUT_WARP_PATCH: i32 = 2;
pub const LBM_LAYOUT_4WARP_BLOCK: i32 = 3;

pub const LBM_KERNELS_SPECIALISED: i32 = 0;
pub const LBM_KERNELS_GENERIC: i32 = 1;
pub const LBM_KERNELS_SGS_PASS: i32 = 2;
pub const LBM_KERNELS_SHARED: i32 = 3;

pub const LBM_ARITH_FP64_MULADD: i32 = 0;
pub const LBM_ARITH_FP64_FMA: i32 = 1;
pub const LBM_ARITH_FP32_MULADD: i32 = 2;
pub const LBM_ARITH_FP32_FMA: i32 = 3;
pub const LBM_ARITH_FX64_MULADD: i32 = 4;
pub const LBM_ARITH_I64_MULADD: i32 = 5;
pub const LBM_ARITH_FP64_DIVADD: i32 = 6;
pub const LBM_ARITH_FP64_SQRTADD: i32 = 7;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LbmGpuInfo {
    pub name: [c_char; 128],
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub device_index: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LbmLatticeTables {
    pub q: i32,
    pub patch_n: i32,
    pub patch_cells: i32,
    pub nbr: i32,
    pub nbr_self: i32,
    pub macro_: i32,
    pub flag_fluid: i32,
    pub flag_inactive: i32,
    pub c: [[i32; 3]; 27],
    pub opp: [i32; 27],
    pub w: [f64; 27],
    pub push_nbr: [[u8; 27]; 64],
    pub push_cell: [[u8; 27]; 64],
}

/// `lbm_force`, `lbm_force_step` and `lbm_force_kind` (`lbm_force.h`), defined in
/// [`lbm_core::force`].
pub use lbm_core::force::{LBM_FORCE_FIELD, LBM_FORCE_SPIN, LBM_FORCE_SPIN_PREV, LbmForce, LbmForceStep};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LbmIntConsts {
    pub s: i32,
    pub w: i32,
    pub blend: i32,
    pub wale: i32,
    pub use_grad: i32,
    pub check: i32,
    pub omega2_given: i32,
    pub reserved: i32,
    pub one: i64,
    pub third: i64,
    pub ninth: i64,
    pub two_ninths: i64,
    pub two_thirds: i64,
    pub four_thirds: i64,
    pub inv27: i64,
    pub one_m_w1: i64,
    pub one_m_w2: i64,
    pub inv_w1: i64,
    pub inv_w2: i64,
    pub inv_3w1: i64,
    pub two_9w2: i64,
    pub half_w1: i64,
    pub half_w2: i64,
    pub one_m_hw1: i64,
    pub one_m_hw2: i64,
    pub sigma_c: i64,
    pub k: [[i64; 9]; 3],
    pub six_w: [i64; 3],
    pub accel: [i64; 3],
    /// `A_prev = to_fix(force.prev.a0)`: the half step left in F (`docs/spec/force.md` 2.4).
    pub accel_prev: [i64; 3],
    /// `K = half2(A_prev, A)`, the uniform kick of the collision (force.md 2.4).
    pub kick: [i64; 3],
    pub nu: f64,
    pub r_zeta: f64,
    pub c_wale: f64,
    /// The body force of the step (force.md 2.4); kind 0 takes the shortcut above.
    pub force: LbmForceStep,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmParams {
    pub nu: f64,
    pub r_zeta: f64,
    pub omega2: f64,
    pub sigma: f64,
    pub c_wale: f64,
    /// The body force of the step and of the level's previous step (`docs/spec/force.md` 2.4).
    pub force: LbmForceStep,
    pub storage: i32,
    pub frac: i32,
    pub use_grad: i32,
    pub reserved: i32,
    pub int_consts: *const LbmIntConsts,
    pub overflow: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LbmLevelView {
    pub f_src: *const c_void,
    pub f_dst: *mut c_void,
    pub m: *mut f64,
    pub flags: *const u8,
    pub nbr: *const NbrIx,
    pub wall_u: *const f64,
    pub n_patches: u64,
    pub n_wall: u32,
    pub interior: *const u8,
    pub nu_t: *mut f64,
    pub kernels: i32,
    pub reserved: i32,
    /// [P] wall-node bits of phase (b) (`lbm_capi.h`), or null.
    pub wall_mask: *const u64,
    /// [P][3] patch origins of the body force (`docs/spec/force.md` 2.4), or null.
    pub origin: *const i32,
}

/// Opaque handle of a level on a GPU.
#[repr(C)]
pub struct LbmGpuLevel {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn lbm_last_error() -> *const c_char;
    pub fn lbm_gpu_count(out_count: *mut i32) -> i32;
    pub fn lbm_gpu_get_info(device: i32, out_info: *mut LbmGpuInfo) -> i32;
    pub fn lbm_cpu_selftest_eval(
        a: *const i64,
        b: *const i64,
        x: *const f64,
        out_fx: *mut i64,
        out_fp: *mut f64,
        n: u32,
        frac: i32,
    ) -> i32;
    pub fn lbm_gpu_selftest_eval(
        device: i32,
        a: *const i64,
        b: *const i64,
        x: *const f64,
        out_fx: *mut i64,
        out_fp: *mut f64,
        n: u32,
        frac: i32,
    ) -> i32;

    // F-T0 (`docs/spec/force.md` section 6): the maps of `lbm/force.h` (`lbm_force.h`).
    pub fn lbm_force_maps_cpu(
        s: *const LbmForceStep,
        n: u32,
        origin: *const i32,
        cell: *const u32,
        w: *const f64,
        wi: *const i64,
        vbits: i32,
        mbits: i32,
        out: *mut f64,
        out_i: *mut i64,
    ) -> i32;
    pub fn lbm_force_maps_gpu(
        device: i32,
        s: *const LbmForceStep,
        n: u32,
        origin: *const i32,
        cell: *const u32,
        w: *const f64,
        wi: *const i64,
        vbits: i32,
        mbits: i32,
        out: *mut f64,
        out_i: *mut i64,
    ) -> i32;

    pub fn lbm_cpu_lattice_tables(out: *mut LbmLatticeTables) -> i32;
    pub fn lbm_gpu_lattice_tables(device: i32, out: *mut LbmLatticeTables) -> i32;

    pub fn lbm_cpu_collide_cell(
        params: *const LbmParams,
        df: *const f64,
        grad: *const f64,
        grho: *const f64,
        has_grad: i32,
        out_df: *mut f64,
        out_macro: *mut f64,
        out_nu_t: *mut f64,
    ) -> i32;
    pub fn lbm_cpu_collide_cell_open(
        params: *const LbmParams,
        df: *const f64,
        grad: *const f64,
        grho: *const f64,
        has_grad: i32,
        out_df: *mut f64,
        out_macro: *mut f64,
        out_nu_t: *mut f64,
    ) -> i32;
    pub fn lbm_cpu_gradient_cell(
        level: *const LbmLevelView,
        patch: u64,
        cell: u32,
        out_grad: *mut f64,
        out_grho: *mut f64,
    ) -> i32;
    pub fn lbm_cpu_moments_cell(df: *const f64, out: *mut f64) -> i32;
    pub fn lbm_cpu_reconstruct_cell(
        drho: f64,
        u: *const f64,
        k: *const f64,
        m2: *const f64,
        out_df: *mut f64,
    ) -> i32;
    pub fn lbm_cpu_wale(grad: *const f64, c_wale: f64, out_nu_t: *mut f64) -> i32;
    pub fn lbm_cpu_int_collide_cell(
        consts: *const LbmIntConsts,
        df: *const i64,
        grad: *const i64,
        grho: *const i64,
        has_grad: i32,
        out_df: *mut i64,
        out_macro: *mut i64,
        out_force: *mut i64,
        out_flags: *mut u32,
    ) -> i32;
    pub fn lbm_cpu_int_collide_moments(
        consts: *const LbmIntConsts,
        mo: *const i64,
        grad: *const i64,
        grho: *const i64,
        has_grad: i32,
        out_df: *mut i64,
        out_flags: *mut u32,
    ) -> i32;
    pub fn lbm_cpu_encode(
        storage: i32,
        frac: i32,
        values: *const f64,
        slots: *mut c_void,
        n: u64,
    ) -> i32;
    pub fn lbm_cpu_decode(
        storage: i32,
        frac: i32,
        slots: *const c_void,
        values: *mut f64,
        n: u64,
    ) -> i32;

    pub fn lbm_cpu_interior_mask(
        level: *const LbmLevelView,
        out: *mut u8,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    pub fn lbm_cpu_macro(
        level: *const LbmLevelView,
        params: *const LbmParams,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    pub fn lbm_cpu_collide_push(
        level: *const LbmLevelView,
        params: *const LbmParams,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;

    pub fn lbm_cpu_macro_list(
        level: *const LbmLevelView,
        params: *const LbmParams,
        patches: *const u64,
        count: u64,
    ) -> i32;
    pub fn lbm_cpu_collide_push_list(
        level: *const LbmLevelView,
        params: *const LbmParams,
        patches: *const u64,
        count: u64,
    ) -> i32;

    pub fn lbm_gpu_level_create(
        device: i32,
        n_patches: u64,
        n_wall: u32,
        out_level: *mut *mut LbmGpuLevel,
    ) -> i32;
    pub fn lbm_gpu_level_destroy(level: *mut LbmGpuLevel) -> i32;
    pub fn lbm_gpu_level_bytes(level: *const LbmGpuLevel, out_bytes: *mut u64) -> i32;
    pub fn lbm_gpu_level_set_layout(level: *mut LbmGpuLevel, layout: i32) -> i32;
    pub fn lbm_gpu_level_set_kernels(level: *mut LbmGpuLevel, kernels: i32) -> i32;
    pub fn lbm_gpu_interior_mask(level: *mut LbmGpuLevel, out: *mut u8) -> i32;
    pub fn lbm_gpu_upload(
        level: *mut LbmGpuLevel,
        buffer: i32,
        first: u64,
        count: u64,
        host: *const c_void,
        blocking: i32,
    ) -> i32;
    pub fn lbm_gpu_download(
        level: *mut LbmGpuLevel,
        buffer: i32,
        first: u64,
        count: u64,
        host: *mut c_void,
        blocking: i32,
    ) -> i32;
    pub fn lbm_gpu_macro(
        level: *mut LbmGpuLevel,
        params: *const LbmParams,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    pub fn lbm_gpu_collide_push(
        level: *mut LbmGpuLevel,
        params: *const LbmParams,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    pub fn lbm_gpu_swap(level: *mut LbmGpuLevel) -> i32;
    pub fn lbm_gpu_sync(level: *mut LbmGpuLevel) -> i32;
    pub fn lbm_gpu_range_flags(level: *mut LbmGpuLevel, out_flags: *mut u32) -> i32;
    pub fn lbm_gpu_range_flags_clear(level: *mut LbmGpuLevel) -> i32;
    pub fn lbm_gpu_timer_start(level: *mut LbmGpuLevel) -> i32;
    pub fn lbm_gpu_timer_stop(level: *mut LbmGpuLevel, out_seconds: *mut f64) -> i32;
    pub fn lbm_gpu_patch_list_create(
        level: *mut LbmGpuLevel,
        patches: *const u64,
        count: u64,
        out_list: *mut i32,
    ) -> i32;
    pub fn lbm_gpu_patch_list_destroy(level: *mut LbmGpuLevel, list: i32) -> i32;
    pub fn lbm_gpu_macro_list(level: *mut LbmGpuLevel, params: *const LbmParams, list: i32) -> i32;
    pub fn lbm_gpu_collide_push_list(
        level: *mut LbmGpuLevel,
        params: *const LbmParams,
        list: i32,
    ) -> i32;
    pub fn lbm_gpu_link_create(
        level: *mut LbmGpuLevel,
        dir: i32,
        buffer: i32,
        index: *const u64,
        count: u64,
        out_link: *mut i32,
    ) -> i32;
    pub fn lbm_gpu_link_destroy(level: *mut LbmGpuLevel, link: i32) -> i32;
    pub fn lbm_gpu_link_host(
        level: *mut LbmGpuLevel,
        link: i32,
        out_host: *mut *mut c_void,
        out_count: *mut u64,
    ) -> i32;
    pub fn lbm_gpu_link_send(level: *mut LbmGpuLevel, link: i32, buffer: i32) -> i32;
    pub fn lbm_gpu_link_upload(level: *mut LbmGpuLevel, link: i32) -> i32;
    pub fn lbm_gpu_link_unpack(level: *mut LbmGpuLevel, link: i32, buffer: i32) -> i32;
    pub fn lbm_gpu_link_ready(level: *mut LbmGpuLevel, link: i32, out_ready: *mut i32) -> i32;
    pub fn lbm_gpu_link_wait(level: *mut LbmGpuLevel, link: i32) -> i32;
    pub fn lbm_gpu_link_times(
        level: *mut LbmGpuLevel,
        link: i32,
        out_copy_seconds: *mut f64,
        out_stream_wait_seconds: *mut f64,
    ) -> i32;
    pub fn lbm_gpu_mark(level: *mut LbmGpuLevel, mark: i32) -> i32;
    pub fn lbm_gpu_mark_elapsed(
        level: *mut LbmGpuLevel,
        from: i32,
        to: i32,
        out_seconds: *mut f64,
    ) -> i32;
    pub fn lbm_gpu_flush(level: *mut LbmGpuLevel) -> i32;
    pub fn lbm_gpu_alloc_pinned(device: i32, bytes: u64, out_ptr: *mut *mut c_void) -> i32;
    pub fn lbm_gpu_free_pinned(ptr: *mut c_void) -> i32;
    pub fn lbm_gpu_fmad_enabled(out_enabled: *mut i32) -> i32;

    pub fn lbm_cpu_arith_bench(
        op: i32,
        x: *const c_void,
        y: *const c_void,
        out: *mut c_void,
        n: u64,
        iters: u32,
        frac: i32,
    ) -> i32;
    pub fn lbm_gpu_arith_bench(
        device: i32,
        op: i32,
        x: *const c_void,
        y: *const c_void,
        out: *mut c_void,
        n: u64,
        iters: u32,
        frac: i32,
        out_seconds: *mut f64,
    ) -> i32;
}

// ==================== one-buffer (AA) streaming: begin (M4, see aa.rs)

/// Opaque handle of a one-buffer level on a GPU.
#[repr(C)]
pub struct LbmGpuAaLevel {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn lbm_cpu_aa_macro(
        level: *const LbmLevelView,
        params: *const LbmParams,
        parity: i32,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    pub fn lbm_cpu_aa_collide_push(
        level: *const LbmLevelView,
        params: *const LbmParams,
        parity: i32,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    pub fn lbm_cpu_aa_macro_list(
        level: *const LbmLevelView,
        params: *const LbmParams,
        parity: i32,
        patches: *const u64,
        count: u64,
    ) -> i32;
    pub fn lbm_cpu_aa_collide_push_list(
        level: *const LbmLevelView,
        params: *const LbmParams,
        parity: i32,
        patches: *const u64,
        count: u64,
    ) -> i32;

    pub fn lbm_gpu_aa_level_create(
        device: i32,
        n_patches: u64,
        n_wall: u32,
        out_level: *mut *mut LbmGpuAaLevel,
    ) -> i32;
    pub fn lbm_gpu_aa_level_destroy(level: *mut LbmGpuAaLevel) -> i32;
    pub fn lbm_gpu_aa_level_bytes(level: *const LbmGpuAaLevel, out_bytes: *mut u64) -> i32;
    pub fn lbm_gpu_aa_level_set_layout(level: *mut LbmGpuAaLevel, layout: i32) -> i32;
    pub fn lbm_gpu_aa_level_set_kernels(level: *mut LbmGpuAaLevel, kernels: i32) -> i32;
    pub fn lbm_gpu_aa_interior_mask(level: *mut LbmGpuAaLevel, out: *mut u8) -> i32;
    pub fn lbm_gpu_aa_upload(
        level: *mut LbmGpuAaLevel,
        buffer: i32,
        first: u64,
        count: u64,
        host: *const c_void,
        blocking: i32,
    ) -> i32;
    pub fn lbm_gpu_aa_download(
        level: *mut LbmGpuAaLevel,
        buffer: i32,
        first: u64,
        count: u64,
        host: *mut c_void,
        blocking: i32,
    ) -> i32;
    pub fn lbm_gpu_aa_macro(
        level: *mut LbmGpuAaLevel,
        params: *const LbmParams,
        parity: i32,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    pub fn lbm_gpu_aa_collide_push(
        level: *mut LbmGpuAaLevel,
        params: *const LbmParams,
        parity: i32,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    pub fn lbm_gpu_aa_sync(level: *mut LbmGpuAaLevel) -> i32;
    pub fn lbm_gpu_aa_range_flags(level: *mut LbmGpuAaLevel, out_flags: *mut u32) -> i32;
    pub fn lbm_gpu_aa_range_flags_clear(level: *mut LbmGpuAaLevel) -> i32;
    pub fn lbm_gpu_aa_timer_start(level: *mut LbmGpuAaLevel) -> i32;
    pub fn lbm_gpu_aa_timer_stop(level: *mut LbmGpuAaLevel, out_seconds: *mut f64) -> i32;
    pub fn lbm_gpu_aa_patch_list_create(
        level: *mut LbmGpuAaLevel,
        patches: *const u64,
        count: u64,
        out_list: *mut i32,
    ) -> i32;
    pub fn lbm_gpu_aa_patch_list_destroy(level: *mut LbmGpuAaLevel, list: i32) -> i32;
    pub fn lbm_gpu_aa_macro_list(
        level: *mut LbmGpuAaLevel,
        params: *const LbmParams,
        parity: i32,
        list: i32,
    ) -> i32;
    pub fn lbm_gpu_aa_collide_push_list(
        level: *mut LbmGpuAaLevel,
        params: *const LbmParams,
        parity: i32,
        list: i32,
    ) -> i32;
    pub fn lbm_gpu_aa_link_create(
        level: *mut LbmGpuAaLevel,
        dir: i32,
        buffer: i32,
        index: *const u64,
        count: u64,
        out_link: *mut i32,
    ) -> i32;
    pub fn lbm_gpu_aa_link_destroy(level: *mut LbmGpuAaLevel, link: i32) -> i32;
    pub fn lbm_gpu_aa_link_host(
        level: *mut LbmGpuAaLevel,
        link: i32,
        out_host: *mut *mut c_void,
        out_count: *mut u64,
    ) -> i32;
    pub fn lbm_gpu_aa_link_send(level: *mut LbmGpuAaLevel, link: i32) -> i32;
    pub fn lbm_gpu_aa_link_upload(level: *mut LbmGpuAaLevel, link: i32) -> i32;
    pub fn lbm_gpu_aa_link_unpack(level: *mut LbmGpuAaLevel, link: i32) -> i32;
    pub fn lbm_gpu_aa_link_wait(level: *mut LbmGpuAaLevel, link: i32) -> i32;
    pub fn lbm_gpu_aa_link_times(
        level: *mut LbmGpuAaLevel,
        link: i32,
        out_copy_seconds: *mut f64,
        out_stream_wait_seconds: *mut f64,
    ) -> i32;
    pub fn lbm_gpu_aa_mark(level: *mut LbmGpuAaLevel, mark: i32) -> i32;
    pub fn lbm_gpu_aa_mark_elapsed(
        level: *mut LbmGpuAaLevel,
        from: i32,
        to: i32,
        out_seconds: *mut f64,
    ) -> i32;
    pub fn lbm_gpu_aa_flush(level: *mut LbmGpuAaLevel) -> i32;
}
// ==================== one-buffer (AA) streaming: end

// ==================== GPU level view: begin (boundary passes, level coupling)
/// `lbm_gpu_level_view`: the device buffers of a [`LbmGpuLevel`] as they are now.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmGpuLevelView {
    pub f_src: *mut c_void,
    pub f_dst: *mut c_void,
    pub m: *mut f64,
    pub flags: *const u8,
    pub nbr: *const NbrIx,
    pub wall_u: *const f64,
    pub range_flags: *mut u32,
    pub stream: *mut c_void,
    pub n_patches: u64,
    pub n_wall: u32,
    pub device: i32,
    pub reserved: i32,
    /// [P][3] patch origins of the body force, or null.
    pub origin: *const i32,
}

unsafe extern "C" {
    pub fn lbm_gpu_level_set_origin(level: *mut LbmGpuLevel, host_origin: *const i32) -> i32;
    pub fn lbm_gpu_aa_level_set_origin(level: *mut LbmGpuAaLevel, host_origin: *const i32) -> i32;
    pub fn lbm_gpu_level_get_view(level: *mut LbmGpuLevel, out_view: *mut LbmGpuLevelView)
    -> i32;
}
// ==================== GPU level view: end

// ==================== index widths: begin (docs/spec/amr_pool.md section 3.1)
/// `lbm_patch_t`: a patch number in index arithmetic, `-1` = none.
pub type PatchIx = i64;
/// `lbm_cell_t`: a cell number, patch * 64 + cell.
pub type CellIx = u64;
/// `lbm_nbr_t`: an entry of a stored patch-number table (neighbours, ghost sources,
/// children), a patch number or `-1`.
pub type NbrIx = i64;
/// `LBM_NBR_MAX`: the largest patch number a stored table holds.
pub const LBM_NBR_MAX: NbrIx = i64::MAX;
// ==================== index widths: end
