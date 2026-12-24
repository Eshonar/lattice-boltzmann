//! The wall columns of a device (`docs/spec/wall_column.md`) on the wall level of the
//! compressible kernels: the C ABI of `cxx/include/lbm_wall.h` (section wall columns),
//! [`CpuColumns`] and [`GpuColumns`].
//!
//! A step after stage MACRO: the wall level writes what the columns read of its cells
//! ([`crate::wall_comp::CpuCompWall::get_cells`]), the columns step, and the wall level takes
//! what they give back (`put_cells`, `put_stress`).

use std::ffi::c_void;
use std::ptr::NonNull;

pub use lbm_core::column_table::{ColumnCounts, ColumnTable};

use crate::comp::{CompView, GpuCompLevel, RawGpuComp};
use crate::error::{KernelError, check};
use crate::wall_comp::{CELL_BACK, CELL_VALUES};

/// `lbm_wall_columns_table` (host arrays; the create functions copy them).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmWallColumnsTable {
    pub n_rows: i32,
    pub law: i32,
    /// 0 the Spalart-Allmaras model, 1 the k-omega SST model.
    pub model: i32,
    pub reserved: i32,
    pub n_sites: i64,
    pub n_cells: i64,
    pub n_under: i64,
    pub n_walls: i64,
    pub n_sides: i64,
    pub n_tops: i64,
    pub n_shares: i64,
    pub n_weights: i64,
    pub n_entries: i64,
    pub half: f64,
    pub nu: f64,
    pub theta_ref: f64,
    pub suth: f64,
    pub one_s: f64,
    pub stream: f64,
    pub amb_k: f64,
    pub amb_omega: f64,
    pub cd_min: f64,
    pub grid: *const f64,
    pub frame: *const f64,
    pub ring: *const u8,
    pub side_start: *const u32,
    pub side_site: *const u32,
    pub side: *const f64,
    pub top_start: *const u32,
    pub top_cell: *const u32,
    pub top_w: *const f64,
    pub share_start: *const u32,
    pub share_cell: *const u32,
    pub share: *const f64,
    pub under: *const f64,
    pub first_row: *const u32,
    pub weight_start: *const u32,
    pub weights: *const f64,
    pub entry_start: *const u32,
    pub entry_site: *const u32,
    pub entry_share: *const u32,
    pub wall_node: *const u32,
    pub wall_site: *const u32,
    pub wall_cell: *const u32,
}

impl LbmWallColumnsTable {
    /// The counts alone.
    fn counts(c: &ColumnCounts) -> Self {
        let (f, u) = (std::ptr::null::<f64>(), std::ptr::null::<u32>());
        LbmWallColumnsTable {
            n_rows: c.rows as i32,
            law: 0,
            model: i32::from(c.lines == 4),
            reserved: 0,
            n_sites: c.sites as i64,
            n_cells: c.cells as i64,
            n_under: c.under as i64,
            n_walls: c.walls as i64,
            n_sides: c.sides as i64,
            n_tops: c.tops as i64,
            n_shares: c.shares as i64,
            n_weights: c.weights as i64,
            n_entries: c.entries as i64,
            half: 0.0,
            nu: 0.0,
            theta_ref: 0.0,
            suth: 0.0,
            one_s: 0.0,
            stream: 0.0,
            amb_k: 0.0,
            amb_omega: 0.0,
            cd_min: 0.0,
            grid: f,
            frame: f,
            ring: std::ptr::null(),
            side_start: u,
            side_site: u,
            side: f,
            top_start: u,
            top_cell: u,
            top_w: f,
            share_start: u,
            share_cell: u,
            share: f,
            under: f,
            first_row: u,
            weight_start: u,
            weights: f,
            entry_start: u,
            entry_site: u,
            entry_share: u,
            wall_node: u,
            wall_site: u,
            wall_cell: u,
        }
    }

    /// The table of `t`, whose arrays it borrows.
    fn of(t: &ColumnTable) -> Result<Self, KernelError> {
        if !t.consistent() {
            return Err(KernelError::invalid("wall columns: the arrays of the table do not fit each other"));
        }
        Ok(LbmWallColumnsTable {
            law: t.law,
            half: t.half,
            nu: t.nu,
            theta_ref: t.theta_ref,
            suth: t.suth,
            one_s: t.one_s,
            stream: t.stream,
            amb_k: t.ambient[0],
            amb_omega: t.ambient[1],
            cd_min: t.ambient[2],
            grid: t.grid.as_ptr(),
            frame: t.frame.as_ptr(),
            ring: t.ring.as_ptr(),
            side_start: t.side_start.as_ptr(),
            side_site: t.side_site.as_ptr(),
            side: t.side.as_ptr(),
            top_start: t.top_start.as_ptr(),
            top_cell: t.top_cell.as_ptr(),
            top_w: t.top_w.as_ptr(),
            share_start: t.share_start.as_ptr(),
            share_cell: t.share_cell.as_ptr(),
            share: t.share.as_ptr(),
            under: t.under.as_ptr(),
            first_row: t.first_row.as_ptr(),
            weight_start: t.weight_start.as_ptr(),
            weights: t.weights.as_ptr(),
            entry_start: t.entry_start.as_ptr(),
            entry_site: t.entry_site.as_ptr(),
            entry_share: t.entry_share.as_ptr(),
            wall_node: t.wall_node.as_ptr(),
            wall_site: t.wall_site.as_ptr(),
            wall_cell: t.wall_cell.as_ptr(),
            ..Self::counts(&t.counts())
        })
    }
}

/// `lbm_wall_columns_ports`: what the wall level writes and reads, in the device's memory.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ports {
    pub values: *mut f64,
    pub back: *const f64,
    pub stress: *const f64,
    pub nodes: *const u32,
}

impl Ports {
    const NONE: Ports = Ports {
        values: std::ptr::null_mut(),
        back: std::ptr::null(),
        stress: std::ptr::null(),
        nodes: std::ptr::null(),
    };
}

#[repr(C)]
pub struct LbmWallColumnsCpu {
    _private: [u8; 0],
}
#[repr(C)]
pub struct LbmWallColumnsGpu {
    _private: [u8; 0],
}

/// What `get` and `set` move: `lines rows` numbers of a site, [`CELL_VALUES`] of a cell; `get`
/// alone: [`CELL_BACK`] of a cell under the columns and four of a wall node.
const ROWS: i32 = 0;
const VALUES: i32 = 1;
const GIVEN: i32 = 2;
const FRICTION: i32 = 3;
/// The loop of the first step alone, the first of those of the other steps alone, all loops.
const LOOP_START: i32 = 0;
const LOOP_GIVE: i32 = 5;
const LOOPS: i32 = 9;

unsafe extern "C" {
    fn lbm_wall_columns_bytes(table: *const LbmWallColumnsTable, out: *mut u64) -> i32;
    fn lbm_wall_columns_cpu_create(table: *const LbmWallColumnsTable, out: *mut *mut LbmWallColumnsCpu) -> i32;
    fn lbm_wall_columns_cpu_destroy(columns: *mut LbmWallColumnsCpu);
    fn lbm_wall_columns_gpu_create(table: *const LbmWallColumnsTable, device: i32, out: *mut *mut LbmWallColumnsGpu) -> i32;
    fn lbm_wall_columns_gpu_destroy(columns: *mut LbmWallColumnsGpu) -> i32;
    fn lbm_wall_columns_cpu_ports(columns: *mut LbmWallColumnsCpu, out: *mut Ports) -> i32;
    fn lbm_wall_columns_gpu_ports(columns: *mut LbmWallColumnsGpu, out: *mut Ports) -> i32;
    fn lbm_wall_columns_cpu_get(columns: *const LbmWallColumnsCpu, what: i32, which: *const u32, n: u64, out: *mut c_void) -> i32;
    fn lbm_wall_columns_cpu_set(columns: *mut LbmWallColumnsCpu, what: i32, which: *const u32, n: u64, data: *const c_void) -> i32;
    fn lbm_wall_columns_gpu_get(
        columns: *mut LbmWallColumnsGpu,
        stream: *mut c_void,
        what: i32,
        which: *const u32,
        n: u64,
        out: *mut c_void,
    ) -> i32;
    fn lbm_wall_columns_gpu_set(
        columns: *mut LbmWallColumnsGpu,
        stream: *mut c_void,
        what: i32,
        which: *const u32,
        n: u64,
        data: *const c_void,
    ) -> i32;
    fn lbm_wall_columns_cpu_count(columns: *const LbmWallColumnsCpu, part: i32, count: *mut i64) -> i32;
    fn lbm_wall_columns_cpu_run(columns: *mut LbmWallColumnsCpu, part: i32, begin: i64, end: i64) -> i32;
    fn lbm_gpu_comp_view(level: *mut RawGpuComp, out: *mut CompView, out_device: *mut i32, out_stream: *mut *mut c_void) -> i32;
    fn lbm_wall_columns_gpu_step(columns: *mut LbmWallColumnsGpu, stream: *mut c_void, first: i32) -> i32;
}

/// Bytes that columns with these counts take of a device's memory.
pub fn columns_bytes(counts: &ColumnCounts) -> Result<u64, KernelError> {
    let mut out = 0u64;
    // SAFETY: the function reads the counts and writes `out`.
    check(unsafe { lbm_wall_columns_bytes(&LbmWallColumnsTable::counts(counts), &mut out) })?;
    Ok(out)
}

fn same_len(len: usize, n: usize, who: &str) -> Result<(), KernelError> {
    if len != n {
        return Err(KernelError::invalid(format!("{who}: {len} numbers for {n}")));
    }
    Ok(())
}

/// The columns of a device in host memory.
pub struct CpuColumns {
    raw: NonNull<LbmWallColumnsCpu>,
    counts: ColumnCounts,
    pub(crate) ports: Ports,
}

// SAFETY: the handle owns host memory; every call that writes takes `&mut self`.
unsafe impl Send for CpuColumns {}

/// The handle of a [`CpuColumns`] for the ranges of one loop on several threads.
#[derive(Clone, Copy)]
struct Ranges(*mut LbmWallColumnsCpu);
// SAFETY: the ranges of one loop write their own elements only.
unsafe impl Send for Ranges {}
unsafe impl Sync for Ranges {}

impl Ranges {
    /// # Safety
    /// The columns live; the ranges that run at the same time are of one loop and do not
    /// overlap.
    unsafe fn run(self, part: i32, begin: u64, end: u64) -> Result<(), KernelError> {
        // SAFETY: the caller vouches for the handle and the ranges.
        check(unsafe { lbm_wall_columns_cpu_run(self.0, part, begin as i64, end as i64) })
    }
}

impl CpuColumns {
    /// Checks and copies the table; the rows are zero.
    pub fn new(table: &ColumnTable) -> Result<Self, KernelError> {
        let t = LbmWallColumnsTable::of(table)?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: the arrays of `t` are those of `table` with the lengths of its counts.
        check(unsafe { lbm_wall_columns_cpu_create(&t, &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| KernelError::invalid("CpuColumns::new: no handle"))?;
        let mut c = CpuColumns { raw, counts: table.counts(), ports: Ports::NONE };
        // SAFETY: live handle, valid out pointer.
        check(unsafe { lbm_wall_columns_cpu_ports(raw.as_ptr(), &mut c.ports) })?;
        Ok(c)
    }

    pub fn counts(&self) -> &ColumnCounts {
        &self.counts
    }

    /// One step with the values of the cells. The first step of the columns (`first`) gives
    /// them the stream and gives nothing back. Every loop of the step is handed to
    /// `run(n, range)`: `n` elements, and `range(begin, end)` computes those of `[begin, end)`.
    /// `run` calls `range` for ranges that cover `[0, n)` once, on threads of its choice, and
    /// returns when all are done.
    pub fn step<R>(&mut self, first: bool, mut run: R) -> Result<(), KernelError>
    where
        R: FnMut(u64, &(dyn Fn(u64, u64) -> Result<(), KernelError> + Sync)) -> Result<(), KernelError>,
    {
        for part in 0..LOOPS {
            let other = if first { part >= LOOP_GIVE } else { part == LOOP_START };
            if other {
                continue;
            }
            let mut n = 0i64;
            // SAFETY: live handle, valid out pointer.
            check(unsafe { lbm_wall_columns_cpu_count(self.raw.as_ptr(), part, &mut n) })?;
            if n > 0 {
                let raw = Ranges(self.raw.as_ptr());
                // SAFETY: the columns are held mutably; one loop at a time, and `run` gives
                // ranges that do not overlap.
                run(n as u64, &move |begin, end| unsafe { raw.run(part, begin, end) })?;
            }
        }
        Ok(())
    }

    /// The rows of the sites `which`, `lines rows` numbers each ([`ColumnCounts::lines`]).
    pub fn rows(&self, which: &[u32], out: &mut [f64]) -> Result<(), KernelError> {
        same_len(out.len(), which.len() * self.counts.lines * self.counts.rows, "CpuColumns::rows")?;
        self.get(ROWS, which, out.as_mut_ptr().cast())
    }

    pub fn set_rows(&mut self, which: &[u32], data: &[f64]) -> Result<(), KernelError> {
        same_len(data.len(), which.len() * self.counts.lines * self.counts.rows, "CpuColumns::set_rows")?;
        self.set(ROWS, which, data.as_ptr().cast())
    }

    /// The values of the cells `which`, [`CELL_VALUES`] each.
    pub fn values(&self, which: &[u32], out: &mut [f64]) -> Result<(), KernelError> {
        same_len(out.len(), which.len() * CELL_VALUES, "CpuColumns::values")?;
        self.get(VALUES, which, out.as_mut_ptr().cast())
    }

    pub fn set_values(&mut self, which: &[u32], data: &[f64]) -> Result<(), KernelError> {
        same_len(data.len(), which.len() * CELL_VALUES, "CpuColumns::set_values")?;
        self.set(VALUES, which, data.as_ptr().cast())
    }

    /// What the last step gave the cells `which` under the columns: the change of their velocity
    /// and their `nu~` (or `k` and `omega`).
    pub fn given(&self, which: &[u32]) -> Result<Vec<[f64; CELL_BACK]>, KernelError> {
        let mut out = vec![[0.0f64; CELL_BACK]; which.len()];
        self.get(GIVEN, which, out.as_mut_ptr().cast())?;
        Ok(out)
    }

    /// The wall stress of the nodes `which` of the table's list: size and direction.
    pub fn friction(&self, which: &[u32]) -> Result<Vec<[f64; 4]>, KernelError> {
        let mut out = vec![[0.0f64; 4]; which.len()];
        self.get(FRICTION, which, out.as_mut_ptr().cast())?;
        Ok(out)
    }

    fn get(&self, what: i32, which: &[u32], out: *mut c_void) -> Result<(), KernelError> {
        // SAFETY: live handle; the callers checked the length of `out`; the function checks
        // `which`.
        check(unsafe { lbm_wall_columns_cpu_get(self.raw.as_ptr(), what, which.as_ptr(), which.len() as u64, out) })
    }

    fn set(&mut self, what: i32, which: &[u32], data: *const c_void) -> Result<(), KernelError> {
        // SAFETY: as get.
        check(unsafe { lbm_wall_columns_cpu_set(self.raw.as_ptr(), what, which.as_ptr(), which.len() as u64, data) })
    }
}

impl Drop for CpuColumns {
    fn drop(&mut self) {
        // SAFETY: the handle is live and dropped once.
        unsafe { lbm_wall_columns_cpu_destroy(self.raw.as_ptr()) };
    }
}

/// The columns of a device in the memory of a CUDA device.
pub struct GpuColumns {
    raw: NonNull<LbmWallColumnsGpu>,
    counts: ColumnCounts,
    device: i32,
    pub(crate) ports: Ports,
}

// SAFETY: the handle owns device memory; every call takes `&mut self`.
unsafe impl Send for GpuColumns {}

/// The stream that the calls of a [`GpuColumns`] are ordered on.
#[derive(Clone, Copy, Debug)]
pub struct Stream(pub(crate) *mut c_void);

impl Stream {
    /// The device's default stream.
    pub const DEFAULT: Stream = Stream(std::ptr::null_mut());

    /// The stream of a level.
    pub fn of(level: &mut GpuCompLevel) -> Result<Stream, KernelError> {
        let mut view = std::mem::MaybeUninit::<CompView>::zeroed();
        let (mut device, mut stream) = (-1, std::ptr::null_mut());
        // SAFETY: live handle, valid out pointers.
        check(unsafe { lbm_gpu_comp_view(level.raw(), view.as_mut_ptr(), &mut device, &mut stream) })?;
        Ok(Stream(stream))
    }
}

impl GpuColumns {
    /// As [`CpuColumns::new`] on `device`; takes [`columns_bytes`] of its memory.
    pub fn new(device: i32, table: &ColumnTable) -> Result<Self, KernelError> {
        let t = LbmWallColumnsTable::of(table)?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: as CpuColumns::new.
        check(unsafe { lbm_wall_columns_gpu_create(&t, device, &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| KernelError::invalid("GpuColumns::new: no handle"))?;
        let mut c = GpuColumns { raw, counts: table.counts(), device, ports: Ports::NONE };
        // SAFETY: live handle, valid out pointer.
        check(unsafe { lbm_wall_columns_gpu_ports(raw.as_ptr(), &mut c.ports) })?;
        Ok(c)
    }

    pub fn counts(&self) -> &ColumnCounts {
        &self.counts
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    /// As [`CpuColumns::step`], queued on `stream`.
    pub fn step(&mut self, stream: Stream, first: bool) -> Result<(), KernelError> {
        // SAFETY: live handle; a stream of the device.
        check(unsafe { lbm_wall_columns_gpu_step(self.raw.as_ptr(), stream.0, i32::from(first)) })
    }

    /// As [`CpuColumns::rows`] (waits for `stream`).
    pub fn rows(&mut self, stream: Stream, which: &[u32], out: &mut [f64]) -> Result<(), KernelError> {
        same_len(out.len(), which.len() * self.counts.lines * self.counts.rows, "GpuColumns::rows")?;
        self.get(stream, ROWS, which, out.as_mut_ptr().cast())
    }

    pub fn set_rows(&mut self, stream: Stream, which: &[u32], data: &[f64]) -> Result<(), KernelError> {
        same_len(data.len(), which.len() * self.counts.lines * self.counts.rows, "GpuColumns::set_rows")?;
        self.set(stream, ROWS, which, data.as_ptr().cast())
    }

    /// As [`CpuColumns::values`] (waits for `stream`).
    pub fn values(&mut self, stream: Stream, which: &[u32], out: &mut [f64]) -> Result<(), KernelError> {
        same_len(out.len(), which.len() * CELL_VALUES, "GpuColumns::values")?;
        self.get(stream, VALUES, which, out.as_mut_ptr().cast())
    }

    pub fn set_values(&mut self, stream: Stream, which: &[u32], data: &[f64]) -> Result<(), KernelError> {
        same_len(data.len(), which.len() * CELL_VALUES, "GpuColumns::set_values")?;
        self.set(stream, VALUES, which, data.as_ptr().cast())
    }

    /// As [`CpuColumns::given`] (waits for `stream`).
    pub fn given(&mut self, stream: Stream, which: &[u32]) -> Result<Vec<[f64; CELL_BACK]>, KernelError> {
        let mut out = vec![[0.0f64; CELL_BACK]; which.len()];
        self.get(stream, GIVEN, which, out.as_mut_ptr().cast())?;
        Ok(out)
    }

    /// As [`CpuColumns::friction`] (waits for `stream`).
    pub fn friction(&mut self, stream: Stream, which: &[u32]) -> Result<Vec<[f64; 4]>, KernelError> {
        let mut out = vec![[0.0f64; 4]; which.len()];
        self.get(stream, FRICTION, which, out.as_mut_ptr().cast())?;
        Ok(out)
    }

    fn get(&mut self, stream: Stream, what: i32, which: &[u32], out: *mut c_void) -> Result<(), KernelError> {
        // SAFETY: live handle; the callers checked the length of `out`; the function checks
        // `which` and waits.
        check(unsafe { lbm_wall_columns_gpu_get(self.raw.as_ptr(), stream.0, what, which.as_ptr(), which.len() as u64, out) })
    }

    fn set(&mut self, stream: Stream, what: i32, which: &[u32], data: *const c_void) -> Result<(), KernelError> {
        // SAFETY: as get.
        check(unsafe { lbm_wall_columns_gpu_set(self.raw.as_ptr(), stream.0, what, which.as_ptr(), which.len() as u64, data) })
    }
}

impl Drop for GpuColumns {
    fn drop(&mut self) {
        // SAFETY: the handle is live and dropped once.
        unsafe {
            lbm_wall_columns_gpu_destroy(self.raw.as_ptr());
        }
    }
}
