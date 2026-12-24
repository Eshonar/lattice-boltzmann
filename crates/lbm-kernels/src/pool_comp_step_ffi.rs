//! Raw declarations of the C ABI in `cxx/include/lbm_pool_comp_step.h`: the compressible
//! multi-level time step on the slots of a node pool (`docs/spec/amr_pool.md` section 14). Keep
//! this file in step with that header: same names, same field order. The slot roles, refluxing
//! pass numbers, role and sync entry points are those of [`crate::pool_step_ffi`]. The safe
//! driver is in the `lbm-pool` crate.

use std::ffi::c_void;

use crate::comp::CompParams;
use crate::ffi::NbrIx;
use crate::pool_ffi::{LbmPoolTreeGpu, LbmPoolTreeView};

/// Energy accumulators per interface cell (A_c, A_f).
pub const LBM_POOL_COMP_EACC: usize = 2;

pub const LBM_POOL_COMP_MACRO: i32 = 0;
pub const LBM_POOL_COMP_COLLIDE: i32 = 1;
pub const LBM_POOL_COMP_FLUX: i32 = 2;
pub const LBM_POOL_COMP_ENERGY: i32 = 3;
/// `F[parity]` -> `F[1 - parity]` (the align of a regrid).
pub const LBM_POOL_COMP_COPY: i32 = 4;

/// `lbm_pool_comp_fields`: the slot-indexed fields every level shares.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmPoolCompFields {
    pub f: [*mut c_void; 2],
    pub m: *mut f64,
    pub a: *mut f64,
    pub e: *mut i64,
    pub r: *mut u32,
    pub flux: *mut i64,
    pub flags: *const u8,
    pub nbr: *const NbrIx,
    pub slot_role: *const u8,
    pub n_slots: u64,
    /// The range record of the integer path (one word), null for none (`amr_pool.md` 14.18).
    pub range: *mut u32,
    /// `[n_slots]`: bit c of a slot's word = cell c belongs to the wall stages (14.21); null
    /// for none.
    pub wall_mask: *const u64,
    /// `[n_slots][3]`: patch coordinates of the slot's node in the pool tree, the cell centres
    /// of a force with a position part (`docs/spec/force.md` 2.4, F-D2); null for none (such a
    /// force is then refused).
    pub origin: *const i32,
    /// `[n_slots][64]`: stored `nu~` of the Spalart-Allmaras model (lattice units of level 0,
    /// `docs/spec/turbulence.md` 9.5); null for none (the model is then refused).
    pub nt: *mut f64,
    /// `[n_slots][64]`: wall distance in cells of the slot's level; as `nt`.
    pub dist: *const f32,
    /// `[n_slots][2][64]`: `omega` and `S F2` of the k-omega SST model, whose `k` is `nt`
    /// (`docs/spec/turbulence.md` 14.8); null for none (the model is then refused).
    pub sst: *mut f64,
    /// `[n_slots][2][64]`: `omega` and the eddy viscosity of the step, the copies of the
    /// macroscopic pass; as `sst`.
    pub mt: *mut f64,
}

/// One interface patch whose fine refluxing passes a transit buffer runs
/// (`lbm_pool_moved_iface`, `docs/spec/load_queue.md` Q-D2).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LbmPoolMovedIface {
    /// Its ghost children in octant order: slots of the buffer, -1 for none.
    pub kids: [NbrIx; 8],
    /// Bit c: cell c has a covered cell among its 26 neighbours.
    pub near_covered: u64,
    /// Bit c of `[2 axis + (+side)]`: cell c is fluid and the cell across that face is a fluid
    /// cell of a covered patch.
    pub face_covered: [u64; 6],
}

/// `lbm_pool_cover_place`: one real patch of a transit buffer (`from`) and the octant of the
/// covered patch above it (`to`, a slot of the home) that its steps end in
/// (`docs/spec/load_queue.md` Q-D13).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LbmPoolCoverPlace {
    pub from: i64,
    pub to: i64,
    pub octant: i64,
}

/// `lbm_pool_cover_rows`: what the restriction writes for the eight covered cells above each of
/// these patches. `sst` (`[i][2][8]`, `omega` and `S F2`) is null without the k-omega SST model.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmPoolCoverRows {
    pub f: *mut c_void,
    pub e: *mut i64,
    pub a: *mut f64,
    pub r: *mut u32,
    pub nt: *mut f64,
    pub sst: *mut f64,
}

unsafe extern "C" {
    pub fn lbm_pool_cpu_comp_pass(
        f: *const LbmPoolCompFields,
        pass: i32,
        arg: i32,
        parity: i32,
        slots: *const u64,
        begin: u64,
        end: u64,
        params: *const CompParams,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_prolong(
        f: *const LbmPoolCompFields,
        fine_parity: i32,
        slots: *const u64,
        nodes: *const u64,
        src: *const NbrIx,
        begin: u64,
        end: u64,
        fine: *const CompParams,
        coarse: *const CompParams,
        out_fallback: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_restrict(
        f: *const LbmPoolCompFields,
        fine_parity: i32,
        coarse_parity: i32,
        slots: *const u64,
        children: *const NbrIx,
        begin: u64,
        end: u64,
        fine: *const CompParams,
        coarse: *const CompParams,
        n_child: u32,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_reflux(
        t: *const LbmPoolTreeView,
        f: *const LbmPoolCompFields,
        pass: i32,
        arg: i32,
        coarse_parity: i32,
        fine_parity: i32,
        nodes: *const u64,
        at: *const u64,
        begin: u64,
        end: u64,
        acc: *mut f64,
        eacc: *mut i64,
        params: *const CompParams,
        n_child: u32,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_moved_fine(
        f: *const LbmPoolCompFields,
        sub: i32,
        fine_parity: i32,
        ifaces: *const LbmPoolMovedIface,
        begin: u64,
        end: u64,
        acc: *mut f64,
        eacc: *mut i64,
        params: *const CompParams,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_cover_make(
        f: *const LbmPoolCompFields,
        fine_parity: i32,
        places: *const LbmPoolCoverPlace,
        begin: u64,
        end: u64,
        fine: *const CompParams,
        coarse: *const CompParams,
        n_child: u32,
        rows: *const LbmPoolCoverRows,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_cover_put(
        f: *const LbmPoolCompFields,
        coarse_parity: i32,
        places: *const LbmPoolCoverPlace,
        begin: u64,
        end: u64,
        params: *const CompParams,
        rows: *const LbmPoolCoverRows,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_moved_coarse(
        f: *const LbmPoolCompFields,
        coarse_parity: i32,
        slots: *const i64,
        begin: u64,
        end: u64,
        acc: *mut f64,
        eacc: *mut i64,
        params: *const CompParams,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_move(
        t: *const LbmPoolTreeView,
        f: *const LbmPoolCompFields,
        nbr_old: *const NbrIx,
        list: *const u64,
        begin: u64,
        end: u64,
        self_: *const CompParams,
        coarse: *const CompParams,
        finer: *const CompParams,
        n_child: u32,
        out_fallback: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_comp_conserve(
        t: *const LbmPoolTreeView,
        f: *const LbmPoolCompFields,
        list: *const u64,
        begin: u64,
        end: u64,
        fine: *const CompParams,
        coarse: *const CompParams,
    ) -> i32;

    pub fn lbm_pool_tree_gpu_comp_pass(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompFields,
        pass: i32,
        arg: i32,
        parity: i32,
        begin: u64,
        n: u64,
        params: *const CompParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_comp_prolong(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompFields,
        fine_parity: i32,
        begin: u64,
        n: u64,
        table_begin: u64,
        fine: *const CompParams,
        coarse: *const CompParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_comp_restrict(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompFields,
        fine_parity: i32,
        coarse_parity: i32,
        begin: u64,
        n: u64,
        table_begin: u64,
        fine: *const CompParams,
        coarse: *const CompParams,
        n_child: u32,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_comp_reflux(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompFields,
        pass: i32,
        arg: i32,
        coarse_parity: i32,
        fine_parity: i32,
        begin: u64,
        n: u64,
        at: *const u64,
        n_at: u64,
        acc: *mut f64,
        eacc: *mut i64,
        params: *const CompParams,
        n_child: u32,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_comp_move(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompFields,
        list: i32,
        begin: u64,
        n: u64,
        self_: *const CompParams,
        coarse: *const CompParams,
        finer: *const CompParams,
        n_child: u32,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_comp_conserve(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompFields,
        list: i32,
        begin: u64,
        n: u64,
        fine: *const CompParams,
        coarse: *const CompParams,
        counter: *mut u64,
    ) -> i32;
}

// The refinement indicator of the fields on the tree's device (amr_pool.md 12, lbm_pool_comp_step.h).
unsafe extern "C" {
    pub fn lbm_pool_tree_gpu_comp_indicator(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompFields,
        params: *const crate::indicator_ffi::LbmIndicatorParams,
        n_used: u64,
        n: u64,
        lap: *mut f64,
        lap_ok: *mut u8,
        out: *mut crate::indicator_ffi::LbmIndicatorOut,
    ) -> i32;
}

// ==================== load movement: begin (amr_pool.md 14.40)
// GPU fields of no tree (the transit buffer): a stream of their own, page-locked host memory,
// copies queued on the stream and the passes of a level on a range of slots.
unsafe extern "C" {
    pub fn lbm_pool_gpu_stream_new(device: i32, out_stream: *mut *mut c_void) -> i32;
    pub fn lbm_pool_gpu_stream_free(device: i32, stream: *mut c_void) -> i32;
    pub fn lbm_pool_gpu_stream_sync(device: i32, stream: *mut c_void) -> i32;
    pub fn lbm_pool_gpu_event_new(device: i32, out_event: *mut *mut c_void) -> i32;
    pub fn lbm_pool_gpu_event_free(device: i32, event: *mut c_void) -> i32;
    pub fn lbm_pool_gpu_event_record(device: i32, event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn lbm_pool_gpu_event_sync(device: i32, event: *mut c_void) -> i32;
    pub fn lbm_pool_gpu_host_alloc(device: i32, bytes: u64, out_ptr: *mut *mut c_void) -> i32;
    pub fn lbm_pool_gpu_host_free(device: i32, ptr: *mut c_void) -> i32;
    pub fn lbm_pool_gpu_stream_copy(
        device: i32,
        stream: *mut c_void,
        dst: *mut c_void,
        src: *const c_void,
        bytes: u64,
        to_device: i32,
    ) -> i32;
    pub fn lbm_pool_gpu_comp_pass_range(
        device: i32,
        stream: *mut c_void,
        f: *const LbmPoolCompFields,
        pass: i32,
        arg: i32,
        parity: i32,
        begin: u64,
        n: u64,
        params: *const CompParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_gpu_comp_moved_fine(
        device: i32,
        stream: *mut c_void,
        f: *const LbmPoolCompFields,
        sub: i32,
        fine_parity: i32,
        ifaces: *const LbmPoolMovedIface,
        n: u64,
        acc: *mut f64,
        eacc: *mut i64,
        params: *const CompParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_gpu_comp_cover_make(
        device: i32,
        stream: *mut c_void,
        f: *const LbmPoolCompFields,
        fine_parity: i32,
        places: *const LbmPoolCoverPlace,
        n: u64,
        fine: *const CompParams,
        coarse: *const CompParams,
        n_child: u32,
        rows: *const LbmPoolCoverRows,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_gpu_comp_moved_coarse(
        device: i32,
        stream: *mut c_void,
        f: *const LbmPoolCompFields,
        coarse_parity: i32,
        slots: *const i64,
        n: u64,
        acc: *mut f64,
        eacc: *mut i64,
        params: *const CompParams,
        counter: *mut u64,
    ) -> i32;
}
// ==================== load movement: end
