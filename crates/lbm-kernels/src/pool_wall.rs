//! The wall stages of the compressible kernels (`docs/spec/wall_kernel.md` 8.9) on one level of
//! the slots of a node pool (`docs/spec/amr_pool.md` 14.21, step W4): the level view of the
//! pool fields ([`LbmPoolCompFields`]) that the wall stages take, filled by the pool's entry
//! points (`cxx/include/lbm_pool_comp_step.h`), and the wall levels [`PoolCpuCompWall`] and
//! [`PoolGpuCompWall`] over [`CpuCompWall`] and [`GpuCompWall`].
//!
//! The table's slots are pool slots of the level (`slot * 64 + cell`), its `n_patches` at most
//! the fields' slots; the fields carry the table's wall mask (`LbmPoolCompFields::wall_mask`),
//! so the pool's passes skip the cells the wall stages take. The safe driver is in the
//! `lbm-pool` crate.

use std::ffi::c_void;

use lbm_core::ColumnTable;

use crate::comp::CompView;
use crate::error::{KernelError, check};
use crate::ffi::NbrIx;
use crate::pool_comp_step_ffi::LbmPoolCompFields;
use crate::pool_ffi::LbmPoolTreeGpu;
use crate::wall_column::{CpuColumns, GpuColumns, Stream};
use crate::wall_comp::{CELL_VALUES, CpuCompWall, GpuCompWall, LbmWallCompParams, LbmWallCompTable};
use crate::wall_ffi::LbmWallTable;

/// `lbm_comp_view` as the pool's entry points fill it: the layout of the compressible level
/// view the wall stages take.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PoolCompView {
    pub f_src: *const c_void,
    pub f_dst: *mut c_void,
    pub m: *mut f64,
    pub a: *mut f64,
    pub e: *mut i64,
    pub flux: *mut i64,
    pub nbr: *const NbrIx,
    pub wall_mask: *const u64,
    pub n_patches: u64,
    pub layout: i32,
    pub reserved: i32,
    pub range: *mut u32,
    // ==================== body force: begin (docs/spec/force.md 2.4; lbm_comp_view::origin)
    pub origin: *const i32,
    // ==================== body force: end
    /// `lbm_comp_view::nt` and `dist` (`docs/spec/turbulence.md` 9.1): null, the pool does not
    /// carry the Spalart-Allmaras model yet.
    pub nt: *mut f64,
    pub dist: *const f32,
    /// `lbm_comp_view::sst` and `mt` (`docs/spec/turbulence.md` 14.8): null without the k-omega
    /// SST model.
    pub sst: *mut f64,
    pub mt: *mut f64,
}

// the same C struct as crate::comp's view
const _: () = assert!(std::mem::size_of::<PoolCompView>() == std::mem::size_of::<CompView>());
const _: () = assert!(std::mem::align_of::<PoolCompView>() == std::mem::align_of::<CompView>());

impl PoolCompView {
    pub(crate) fn empty() -> Self {
        PoolCompView {
            f_src: std::ptr::null(),
            f_dst: std::ptr::null_mut(),
            m: std::ptr::null_mut(),
            a: std::ptr::null_mut(),
            e: std::ptr::null_mut(),
            flux: std::ptr::null_mut(),
            nbr: std::ptr::null(),
            wall_mask: std::ptr::null(),
            n_patches: 0,
            layout: 0,
            reserved: 0,
            range: std::ptr::null_mut(),
            origin: std::ptr::null(), // body force (force.md 2.4)
            nt: std::ptr::null_mut(),
            dist: std::ptr::null(),
            sst: std::ptr::null_mut(),
            mt: std::ptr::null_mut(),
        }
    }

    pub(crate) fn raw(&self) -> *const CompView {
        (self as *const PoolCompView).cast()
    }
}

unsafe extern "C" {
    pub fn lbm_pool_cpu_comp_wall_view(
        f: *const LbmPoolCompFields,
        parity: i32,
        n_patches: u64,
        out: *mut PoolCompView,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_comp_wall_view(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompFields,
        parity: i32,
        n_patches: u64,
        out: *mut PoolCompView,
        out_device: *mut i32,
        out_stream: *mut *mut c_void,
    ) -> i32;
}

fn n_patches_of(table: &LbmWallTable, who: &str) -> Result<u64, KernelError> {
    u64::try_from(table.n_patches).map_err(|_| KernelError::invalid(format!("{who}: n_patches {}", table.n_patches)))
}

fn same_len(len: usize, n: usize, who: &str) -> Result<(), KernelError> {
    if len != n {
        return Err(KernelError::invalid(format!("{who}: {len} values for {n}")));
    }
    Ok(())
}

// ==================== CPU

/// The wall stages of one level of a pool's fields in host memory, run on the calling thread.
pub struct PoolCpuCompWall {
    wall: CpuCompWall,
    n_patches: u64,
    /// The wall columns (`docs/spec/wall_column.md`).
    columns: Option<CpuColumns>,
}

impl PoolCpuCompWall {
    /// Checks and copies the tables (slots: pool slots of the level); `aa` for fields with one
    /// F buffer.
    ///
    /// # Safety
    /// As [`CpuCompWall::new`].
    pub unsafe fn new(table: &LbmWallTable, comp: &LbmWallCompTable, aa: bool) -> Result<Self, KernelError> {
        let n_patches = n_patches_of(table, "PoolCpuCompWall::new")?;
        // SAFETY: the caller vouches for the tables.
        let wall = unsafe { CpuCompWall::new(table, comp, aa) }?;
        Ok(PoolCpuCompWall { wall, n_patches, columns: None })
    }

    pub fn n_nodes(&self) -> usize {
        self.wall.n_nodes()
    }

    pub fn n_ring(&self) -> usize {
        self.wall.n_ring()
    }

    /// The table's patches: every slot of the table lies below.
    pub fn n_patches(&self) -> u64 {
        self.n_patches
    }

    fn view(&self, f: &LbmPoolCompFields, parity: u8) -> Result<PoolCompView, KernelError> {
        let mut v = PoolCompView::empty();
        // SAFETY: f and the out view are valid; the entry checks the fields' pointers.
        check(unsafe { lbm_pool_cpu_comp_wall_view(f, i32::from(parity), self.n_patches, &mut v) })?;
        Ok(v)
    }

    fn set_raw(&mut self, f: &LbmPoolCompFields, parity: u8, buf: i32, src: *const c_void, len: usize, int: bool) -> Result<(), KernelError> {
        same_len(len, self.wall.view_values(buf, int)?, "PoolCpuCompWall::set")?;
        let v = self.view(f, parity)?;
        // SAFETY: the caller of the public call vouches for the fields; src holds len values.
        unsafe { self.wall.set_view(v.raw(), buf, src, len, int) }
    }

    fn get_raw(&self, f: &LbmPoolCompFields, parity: u8, buf: i32, dst: *mut c_void, len: usize, int: bool) -> Result<(), KernelError> {
        let v = self.view(f, parity)?;
        // SAFETY: as set_raw; dst holds len values.
        unsafe { self.wall.get_view(v.raw(), buf, dst, len, int) }
    }

    /// [`CpuCompWall::set`] on the level of `f` at `parity` (first nodes into the slots of
    /// F at the parity, M and A).
    ///
    /// # Safety
    /// `f` holds host buffers of `n_slots` slots whose neighbour table is the tree's, alive and
    /// not used elsewhere during the call.
    pub unsafe fn set(&mut self, f: &LbmPoolCompFields, parity: u8, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        self.set_raw(f, parity, buf, data.as_ptr().cast(), data.len(), false)
    }

    /// As [`PoolCpuCompWall::set`] for an int64 buffer (`E`: `V E` in units of `2^-60`).
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn set_i64(&mut self, f: &LbmPoolCompFields, parity: u8, buf: i32, data: &[i64]) -> Result<(), KernelError> {
        self.set_raw(f, parity, buf, data.as_ptr().cast(), data.len(), true)
    }

    /// Buffer `buf` (f64) of every entry, in table order.
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn get(&self, f: &LbmPoolCompFields, parity: u8, buf: i32) -> Result<Vec<f64>, KernelError> {
        let mut out = vec![0.0; self.wall.view_values(buf, false)?];
        self.get_raw(f, parity, buf, out.as_mut_ptr().cast(), out.len(), false)?;
        Ok(out)
    }

    /// An int64 buffer.
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn get_i64(&self, f: &LbmPoolCompFields, parity: u8, buf: i32) -> Result<Vec<i64>, KernelError> {
        let mut out = vec![0i64; self.wall.view_values(buf, true)?];
        self.get_raw(f, parity, buf, out.as_mut_ptr().cast(), out.len(), true)?;
        Ok(out)
    }

    /// Stage `stage` (`LBM_WALL_COMP_STAGE_*`) of the level at `parity`.
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn stage(&mut self, f: &LbmPoolCompFields, parity: u8, stage: i32, prm: &LbmWallCompParams) -> Result<(), KernelError> {
        let v = self.view(f, parity)?;
        // SAFETY: the caller vouches for the fields.
        unsafe { self.wall.stage_view(v.raw(), stage, prm) }
    }
}

// ==================== GPU

/// The wall stages of one level of a pool's fields on a CUDA device, queued on the tree's
/// stream after the pool's passes.
pub struct PoolGpuCompWall {
    wall: GpuCompWall,
    n_patches: u64,
    /// The wall columns (`docs/spec/wall_column.md`).
    columns: Option<GpuColumns>,
}

impl PoolGpuCompWall {
    /// Checks the tables and copies them to `device` (the tree's); `aa` for fields with one F
    /// buffer.
    ///
    /// # Safety
    /// As [`CpuCompWall::new`].
    pub unsafe fn new(device: i32, table: &LbmWallTable, comp: &LbmWallCompTable, aa: bool) -> Result<Self, KernelError> {
        let n_patches = n_patches_of(table, "PoolGpuCompWall::new")?;
        // SAFETY: the caller vouches for the tables.
        let wall = unsafe { GpuCompWall::new(device, table, comp, aa) }?;
        Ok(PoolGpuCompWall { wall, n_patches, columns: None })
    }

    pub fn n_nodes(&self) -> usize {
        self.wall.n_nodes()
    }

    pub fn n_patches(&self) -> u64 {
        self.n_patches
    }

    /// The view, the device and the stream of the tree.
    ///
    /// # Safety
    /// `t` is a live tree.
    unsafe fn view(&self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8) -> Result<(PoolCompView, i32, *mut c_void), KernelError> {
        let mut v = PoolCompView::empty();
        let (mut device, mut stream) = (-1i32, std::ptr::null_mut());
        // SAFETY: live tree (the caller); valid out pointers.
        check(unsafe { lbm_pool_tree_gpu_comp_wall_view(t, f, i32::from(parity), self.n_patches, &mut v, &mut device, &mut stream) })?;
        Ok((v, device, stream))
    }

    /// As [`PoolCpuCompWall::set`] on device fields of tree `t` (waits for its stream).
    ///
    /// # Safety
    /// `t` is a live tree; `f` holds device buffers of `n_slots` slots on its device.
    pub unsafe fn set(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for t and f.
        unsafe { self.set_raw(t, f, parity, buf, data.as_ptr().cast(), data.len(), false) }
    }

    /// As [`PoolGpuCompWall::set`] for an int64 buffer.
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn set_i64(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, buf: i32, data: &[i64]) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for t and f.
        unsafe { self.set_raw(t, f, parity, buf, data.as_ptr().cast(), data.len(), true) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn set_raw(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, buf: i32, src: *const c_void, len: usize, int: bool) -> Result<(), KernelError> {
        same_len(len, self.wall.view_values(buf, int)?, "PoolGpuCompWall::set")?;
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { self.view(t, f, parity) }?;
        // SAFETY: the view of t's device; src holds len values.
        unsafe { self.wall.set_view(v.raw(), device, stream, buf, src, len, int) }
    }

    /// Buffer `buf` (f64) of every entry (waits for the tree's stream).
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn get(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, buf: i32) -> Result<Vec<f64>, KernelError> {
        let mut out = vec![0.0; self.wall.view_values(buf, false)?];
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { self.view(t, f, parity) }?;
        let len = out.len();
        // SAFETY: the view of t's device; out holds len values.
        unsafe { self.wall.get_view(v.raw(), device, stream, buf, out.as_mut_ptr().cast(), len, false) }?;
        Ok(out)
    }

    /// An int64 buffer.
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn get_i64(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, buf: i32) -> Result<Vec<i64>, KernelError> {
        let mut out = vec![0i64; self.wall.view_values(buf, true)?];
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { self.view(t, f, parity) }?;
        let len = out.len();
        // SAFETY: the view of t's device; out holds len values.
        unsafe { self.wall.get_view(v.raw(), device, stream, buf, out.as_mut_ptr().cast(), len, true) }?;
        Ok(out)
    }

    /// Stage `stage` of the level at `parity`, queued on the tree's stream.
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn stage(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, stage: i32, prm: &LbmWallCompParams) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { self.view(t, f, parity) }?;
        // SAFETY: the view of t's device, its stream.
        unsafe { self.wall.stage_view(v.raw(), device, stream, stage, prm) }
    }
}

// ==================== compressible walls on devices: begin (wall_kernel.md 8.11)

pub use crate::wall_comp::WallTiers;

impl PoolCpuCompWall {
    /// The tiers of a device's part of the table ([`WallTiers`]).
    pub fn set_tiers(&mut self, t: WallTiers) -> Result<(), KernelError> {
        self.wall.set_tiers(t)
    }

    /// Buffer `buf` (F, A or E) of the masked cells `rows` (table node `i`, ring cell
    /// `n_nodes + r`) on the level of `f` at `parity`, as words ([`CpuCompWall::get_rows`]).
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn get_rows(&self, f: &LbmPoolCompFields, parity: u8, buf: i32, rows: &[i64]) -> Result<Vec<u64>, KernelError> {
        let v = self.view(f, parity)?;
        // SAFETY: the caller vouches for the fields.
        unsafe { self.wall.get_rows_view(v.raw(), buf, rows) }
    }

    /// Writes what [`PoolCpuCompWall::get_rows`] reads.
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn set_rows(&mut self, f: &LbmPoolCompFields, parity: u8, buf: i32, rows: &[i64], data: &[u64]) -> Result<(), KernelError> {
        let v = self.view(f, parity)?;
        // SAFETY: the caller vouches for the fields.
        unsafe { self.wall.set_rows_view(v.raw(), buf, rows, data) }
    }
}

impl PoolGpuCompWall {
    pub fn n_ring(&self) -> usize {
        self.wall.n_ring()
    }

    /// As [`PoolCpuCompWall::set_tiers`].
    pub fn set_tiers(&mut self, t: WallTiers) -> Result<(), KernelError> {
        self.wall.set_tiers(t)
    }

    /// As [`PoolCpuCompWall::get_rows`] on device fields of tree `t` (waits for its stream).
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn get_rows(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, buf: i32, rows: &[i64]) -> Result<Vec<u64>, KernelError> {
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { self.view(t, f, parity) }?;
        // SAFETY: the view of t's device, its stream.
        unsafe { self.wall.get_rows_view(v.raw(), device, stream, buf, rows) }
    }

    /// Writes what [`PoolGpuCompWall::get_rows`] reads (waits for the tree's stream).
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn set_rows(
        &mut self,
        t: *mut LbmPoolTreeGpu,
        f: &LbmPoolCompFields,
        parity: u8,
        buf: i32,
        rows: &[i64],
        data: &[u64],
    ) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { self.view(t, f, parity) }?;
        // SAFETY: the view of t's device, its stream.
        unsafe { self.wall.set_rows_view(v.raw(), device, stream, buf, rows, data) }
    }
}

// ==================== compressible walls on devices: end

// ==================== ranges of a CPU stage (the host's threads): begin
/// A view that the ranges of one loop share read-only.
#[derive(Clone, Copy)]
struct SharedView(*const crate::comp::CompView);
// SAFETY: the view is plain data that lives through the loop; the ranges only read it.
unsafe impl Send for SharedView {}
unsafe impl Sync for SharedView {}

impl PoolCpuCompWall {
    /// [`PoolCpuCompWall::stage`] with every loop of the stage handed to `run(n, range)`: `n`
    /// elements, and `range(begin, end)` computes those of `[begin, end)`. `run` calls `range`
    /// for ranges that cover `[0, n)` once, on threads of its choice, and returns when all are
    /// done; the result does not depend on the ranges (the elements of a loop are
    /// independent). SWAP has no loop and runs as in [`PoolCpuCompWall::stage`].
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn stage_split<R>(&mut self, f: &LbmPoolCompFields, parity: u8, stage: i32, prm: &LbmWallCompParams, mut run: R) -> Result<(), KernelError>
    where
        R: FnMut(u64, &(dyn Fn(u64, u64) -> Result<(), KernelError> + Sync)) -> Result<(), KernelError>,
    {
        if stage == crate::wall_comp::LBM_WALL_COMP_STAGE_SWAP {
            // SAFETY: the caller vouches for the fields.
            return unsafe { self.stage(f, parity, stage, prm) };
        }
        let v = self.view(f, parity)?;
        let view = SharedView(v.raw());
        let prm = *prm;
        for part in 0..crate::wall_comp::LBM_WALL_COMP_PARTS {
            let n = self.wall.stage_count(stage, part)?;
            if n == 0 {
                continue;
            }
            let wall = self.wall.ranges();
            run(n, &move |begin, end| {
                let view = view;
                // SAFETY: the caller vouches for the fields; one loop at a time, and `run`
                // gives ranges that do not overlap.
                unsafe { wall.run(view.0, stage, &prm, part, begin, end) }
            })?;
        }
        Ok(())
    }
}
// ==================== ranges of a CPU stage: end

// ==================== wall columns: begin (docs/spec/wall_column.md)

impl PoolCpuCompWall {
    /// The columns of `table` on this level, in place of those before, with rows of zero;
    /// `refs`: where each of their cells lies ([`CpuCompWall::set_cells`]: pool slots of the
    /// level, `slot * 64 + cell`, and table nodes).
    pub fn set_columns(&mut self, table: &ColumnTable, refs: &[i64]) -> Result<(), KernelError> {
        same_len(refs.len(), table.n_cells, "PoolCpuCompWall::set_columns")?;
        self.columns = None;
        self.wall.set_cells(refs)?;
        self.columns = Some(CpuColumns::new(table)?);
        Ok(())
    }

    /// After stage MACRO of the level of `f` at `parity`: what the columns read of its cells.
    /// The loop is handed to `run` as in [`PoolCpuCompWall::stage_split`].
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn read_columns<R>(&mut self, f: &LbmPoolCompFields, parity: u8, prm: &LbmWallCompParams, run: R) -> Result<(), KernelError>
    where
        R: FnOnce(u64, &(dyn Fn(u64, u64) -> Result<(), KernelError> + Sync)) -> Result<(), KernelError>,
    {
        let v = self.view(f, parity)?;
        let columns = self.columns.as_mut().ok_or_else(no_columns)?;
        let n = columns.counts().cells as u64;
        let (view, cells, prm) = (SharedView(v.raw()), self.wall.cell_ranges(columns), *prm);
        if n == 0 {
            return Ok(());
        }
        run(n, &move |begin, end| {
            let view = view;
            // SAFETY: the caller vouches for the fields, M is only read; `run` gives ranges that
            // do not overlap.
            unsafe { cells.get(view.0, &prm, begin, end) }
        })
    }

    /// Their step ([`CpuColumns::step`]).
    pub fn step_columns<R>(&mut self, first: bool, run: R) -> Result<(), KernelError>
    where
        R: FnMut(u64, &(dyn Fn(u64, u64) -> Result<(), KernelError> + Sync)) -> Result<(), KernelError>,
    {
        self.columns.as_mut().ok_or_else(no_columns)?.step(first, run)
    }

    /// What they give back, before stage WALL_FUNCTION: the first `cells[0]` cells of the list
    /// with their populations, the `cells[1]` after them without
    /// ([`CpuCompWall::put_cells`]), and the stress of the table nodes.
    ///
    /// # Safety
    /// As [`PoolCpuCompWall::set`].
    pub unsafe fn write_columns<R>(
        &mut self,
        f: &LbmPoolCompFields,
        parity: u8,
        prm: &LbmWallCompParams,
        cells: [u64; 2],
        run: R,
    ) -> Result<(), KernelError>
    where
        R: FnOnce(u64, &(dyn Fn(u64, u64) -> Result<(), KernelError> + Sync)) -> Result<(), KernelError>,
    {
        let v = self.view(f, parity)?;
        let columns = self.columns.as_mut().ok_or_else(no_columns)?;
        let ([with_f, copies], under) = (cells, columns.counts().under as u64);
        let n = with_f + copies;
        if n > under {
            return Err(KernelError::invalid(format!("PoolCpuCompWall::write_columns: {n} cells of {under}")));
        }
        if n > 0 {
            let (view, cells, prm) = (SharedView(v.raw()), self.wall.cell_ranges(columns), *prm);
            run(n, &move |begin, end| {
                let view = view;
                let mid = with_f.clamp(begin, end);
                // SAFETY: as read_columns; every range writes its own cells.
                unsafe {
                    if begin < mid {
                        cells.put(view.0, &prm, begin, mid, true)?;
                    }
                    if mid < end {
                        cells.put(view.0, &prm, mid, end, false)?;
                    }
                }
                Ok(())
            })?;
        }
        self.wall.put_stress(columns)
    }

    /// The rows of the columns `sites` and the values of the cells `cells`.
    pub fn get_columns(&self, sites: &[u32], cells: &[u32]) -> Result<(Vec<f64>, Vec<f64>), KernelError> {
        let c = self.columns.as_ref().ok_or_else(no_columns)?;
        let mut rows = vec![0.0; sites.len() * c.counts().lines * c.counts().rows];
        let mut values = vec![0.0; cells.len() * CELL_VALUES];
        c.rows(sites, &mut rows)?;
        c.values(cells, &mut values)?;
        Ok((rows, values))
    }

    pub fn put_columns(&mut self, sites: &[u32], rows: &[f64], cells: &[u32], values: &[f64]) -> Result<(), KernelError> {
        let c = self.columns.as_mut().ok_or_else(no_columns)?;
        c.set_rows(sites, rows)?;
        c.set_values(cells, values)
    }
}

fn no_columns() -> KernelError {
    KernelError::invalid("the wall level has no wall columns")
}

impl PoolGpuCompWall {
    /// As [`PoolCpuCompWall::set_columns`]; takes [`crate::wall_column::columns_bytes`] of the
    /// device and 8 bytes for each cell.
    pub fn set_columns(&mut self, device: i32, table: &ColumnTable, refs: &[i64]) -> Result<(), KernelError> {
        same_len(refs.len(), table.n_cells, "PoolGpuCompWall::set_columns")?;
        self.columns = None;
        self.wall.set_cells(refs)?;
        self.columns = Some(GpuColumns::new(device, table)?);
        Ok(())
    }

    /// As [`PoolCpuCompWall::read_columns`] on device fields of tree `t`, queued on its stream.
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn read_columns(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, prm: &LbmWallCompParams) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { self.view(t, f, parity) }?;
        let columns = self.columns.as_mut().ok_or_else(no_columns)?;
        same_device(device, columns)?;
        let n = columns.counts().cells as u64;
        if n == 0 {
            return Ok(());
        }
        // SAFETY: the view of t's device, its stream.
        unsafe { self.wall.get_cells_view(v.raw(), device, stream, prm, 0..n, columns) }
    }

    /// As [`PoolCpuCompWall::step_columns`], queued on the stream of tree `t`.
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn step_columns(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, first: bool) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for t and f.
        let (_, device, stream) = unsafe { self.view(t, f, parity) }?;
        let columns = self.columns.as_mut().ok_or_else(no_columns)?;
        same_device(device, columns)?;
        columns.step(Stream(stream), first)
    }

    /// As [`PoolCpuCompWall::write_columns`] on device fields of tree `t`, queued on its stream.
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn write_columns(
        &mut self,
        t: *mut LbmPoolTreeGpu,
        f: &LbmPoolCompFields,
        parity: u8,
        prm: &LbmWallCompParams,
        cells: [u64; 2],
    ) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { self.view(t, f, parity) }?;
        let columns = self.columns.as_mut().ok_or_else(no_columns)?;
        same_device(device, columns)?;
        let [with_f, copies] = cells;
        for (range, whole) in [(0..with_f, true), (with_f..with_f + copies, false)] {
            if !range.is_empty() {
                // SAFETY: the view of t's device, its stream.
                unsafe { self.wall.put_cells_view(v.raw(), device, stream, prm, range, whole, columns) }?;
            }
        }
        self.wall.put_stress(Stream(stream), columns)
    }

    /// As [`PoolCpuCompWall::get_columns`], after what is queued on the stream of tree `t`.
    ///
    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    pub unsafe fn get_columns(
        &mut self,
        t: *mut LbmPoolTreeGpu,
        f: &LbmPoolCompFields,
        parity: u8,
        sites: &[u32],
        cells: &[u32],
    ) -> Result<(Vec<f64>, Vec<f64>), KernelError> {
        // SAFETY: the caller vouches for t and f.
        let stream = Stream(unsafe { self.view(t, f, parity) }?.2);
        let c = self.columns.as_mut().ok_or_else(no_columns)?;
        let mut rows = vec![0.0; sites.len() * c.counts().lines * c.counts().rows];
        let mut values = vec![0.0; cells.len() * CELL_VALUES];
        c.rows(stream, sites, &mut rows)?;
        c.values(stream, cells, &mut values)?;
        Ok((rows, values))
    }

    /// # Safety
    /// As [`PoolGpuCompWall::set`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn put_columns(
        &mut self,
        t: *mut LbmPoolTreeGpu,
        f: &LbmPoolCompFields,
        parity: u8,
        sites: &[u32],
        rows: &[f64],
        cells: &[u32],
        values: &[f64],
    ) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for t and f.
        let stream = Stream(unsafe { self.view(t, f, parity) }?.2);
        let c = self.columns.as_mut().ok_or_else(no_columns)?;
        c.set_rows(stream, sites, rows)?;
        c.set_values(stream, cells, values)
    }
}

fn same_device(device: i32, columns: &GpuColumns) -> Result<(), KernelError> {
    if device != columns.device() {
        return Err(KernelError::invalid(format!("wall columns of device {} on device {device}", columns.device())));
    }
    Ok(())
}
// ==================== wall columns: end
