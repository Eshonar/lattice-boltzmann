//! Load movement (`docs/spec/amr_pool.md` 14.40): patches of the finest level leave the device
//! that owns them (their home) for the two sub-steps between two steps of the level above (a
//! window), are computed in a buffer of another device (the transit buffer) and come back.
//! The home keeps every patch in its own slots; only the rows of the patches of one chunk are
//! in the buffer at a time.
//!
//! A chunk is loaded with one patch of neighbours around it (its ring). Two sub-steps on a
//! ring of four cells give the bits of the home's own step without any exchange: the passes
//! compute a ring cell only as deep as its inputs are valid (`pool_comp_step.h`, the role
//! `LBM_POOL_SLOT_RING`). At home the moved patches next to patches that stay are that ring
//! for the home's own cells, the others are skipped (`LBM_POOL_SLOT_AWAY`).
//!
//! * [`plan`]: which patches move, in which chunks, and where each row comes from and goes;
//! * [`TransitExec`]: the buffer, on a CPU ([`CpuTransit`]) or a GPU ([`GpuTransit`]);
//! * [`RowsAccess`]: the home's rows for the thread that loads and unloads the buffer;
//! * [`crate::comp_devices::step_transit`]: the step with windows.

use std::ffi::c_void;
use std::time::Instant;

use lbm_kernels::comp::CompParams;
use lbm_kernels::pool_comp_step_ffi as cffi;
use lbm_kernels::pool_step_ffi::{LBM_POOL_SLOT_AWAY, LBM_POOL_SLOT_REAL, LBM_POOL_SLOT_RING};
use lbm_kernels::{KernelError, check};

use crate::comp_step::{CELLS, CompMultiStep, CompRows, CompStepExec, CompStepFields, GpuCompStepFields, M_ROWS};
use crate::devbuf::DeviceBuf;
use crate::multi::{DevRows, HostRows};
use crate::split::{Shared, Split, run};
use crate::tree::{List, Table};

/// Kernel neighbour entries of one slot.
const NBR: usize = 27;
/// Distributions of one cell.
const Q: usize = 27;

/// The rows a chunk takes into the buffer: the state before the window.
pub const UP_ROWS: [CompRows; 2] = [CompRows::F(0), CompRows::State];
/// The rows a chunk brings back: the state after the window and its M. The buffers of
/// [`UP_ROWS`] come first, so one [`RowsAccess`] of these rows serves both ways.
pub const DOWN_ROWS: [CompRows; 3] = [CompRows::F(0), CompRows::State, CompRows::M];
/// The bytes of the buffers of [`DOWN_ROWS`] per slot: F, E, A, r, M. The first four are
/// those of [`UP_ROWS`].
pub const ROW_BYTES: [usize; 5] = [Q * CELLS * 8, CELLS * 8, CELLS * 8, CELLS * 4, M_ROWS * CELLS * 8];
// ==================== turbulence: begin (docs/spec/turbulence.md 9.6)
/// [`UP_ROWS`] of a run with the Spalart-Allmaras model: `nu~` and the wall distance go with
/// the patches.
pub const UP_ROWS_SA: [CompRows; 4] = [CompRows::F(0), CompRows::State, CompRows::Nt, CompRows::Dist];
/// [`DOWN_ROWS`] of a run with the model. The wall distance comes back as it went, so that
/// the rows on the way back are again those on the way in and M.
pub const DOWN_ROWS_SA: [CompRows; 5] = [CompRows::F(0), CompRows::State, CompRows::Nt, CompRows::Dist, CompRows::M];
/// The bytes of the buffers of [`DOWN_ROWS_SA`] per slot: F, E, A, r, `nu~`, the wall
/// distance, M.
pub const ROW_BYTES_SA: [usize; 7] = [Q * CELLS * 8, CELLS * 8, CELLS * 8, CELLS * 4, CELLS * 8, CELLS * 4, M_ROWS * CELLS * 8];
/// The most buffers the rows of a window have.
const MAX_DOWN: usize = 7;

/// Which rows the windows of a run move: with the Spalart-Allmaras model those of the model
/// too. The buffers of the rows on the way back are those on the way in and, last, M.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransitRows {
    pub sa: bool,
}

impl TransitRows {
    /// The rows a chunk takes into the buffer.
    pub fn up_rows(self) -> &'static [CompRows] {
        if self.sa { &UP_ROWS_SA } else { &UP_ROWS }
    }

    /// The rows a chunk brings back.
    pub fn down_rows(self) -> &'static [CompRows] {
        if self.sa { &DOWN_ROWS_SA } else { &DOWN_ROWS }
    }

    /// The bytes per slot of the buffers of [`TransitRows::down_rows`].
    pub fn row_bytes(self) -> &'static [usize] {
        if self.sa { &ROW_BYTES_SA } else { &ROW_BYTES }
    }

    /// Buffers of the rows on the way in.
    pub fn up(self) -> usize {
        self.row_bytes().len() - 1
    }

    /// Buffers of the rows on the way back.
    pub fn down(self) -> usize {
        self.row_bytes().len()
    }

    /// Bytes one slot takes into the buffer.
    pub fn up_bytes(self) -> usize {
        self.row_bytes()[..self.up()].iter().sum()
    }

    /// Bytes one slot brings back.
    pub fn down_bytes(self) -> usize {
        self.row_bytes().iter().sum()
    }
}

/// The rows a list of buffers is: those of a run with the model have `nu~` where the others
/// have M, which their bytes tell apart.
fn kind_of(bufs: &[Buf]) -> TransitRows {
    TransitRows {
        sa: bufs.get(4).is_some_and(|b| b.row_bytes as usize == ROW_BYTES_SA[4]),
    }
}
// ==================== turbulence: end

/// Rows per thread range of the copies of rows.
const ROW_GRAIN: u64 = 32;

fn row_split(threads: usize) -> Split {
    Split {
        threads: threads.max(1),
        grain: ROW_GRAIN,
    }
}

/// Seconds and counts of the windows of [`crate::comp_devices::step_transit`] since the last
/// [`crate::comp_devices::take_times`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransitTimes {
    /// Windows with moved patches.
    pub windows: u64,
    /// Patches computed in a buffer, and patches loaded for them (with the rings), summed
    /// over the windows.
    pub moved: u64,
    pub loaded: u64,
    /// Bytes into the buffers and back.
    pub bytes_up: u64,
    pub bytes_down: u64,
    /// The home's thread: the snapshot at the start of a window, the wait for the buffer at
    /// its end, the held rows put back.
    pub snapshot: f64,
    pub wait: f64,
    pub commit: f64,
    /// The home's thread: from the start of a window to the end of its own passes (the
    /// snapshot included, the wait and the rows put back not).
    pub open: f64,
    /// The buffer's thread: the rows packed, the launches of the chunks (on a GPU the work is
    /// only queued; on the CPU the passes run there), the waits for the ends of the chunks,
    /// the rows put into the home's slots (C-D69).
    pub fill: f64,
    pub load: f64,
    pub compute: f64,
    pub back: f64,
}

impl TransitTimes {
    pub(crate) const ZERO: TransitTimes = TransitTimes {
        windows: 0,
        moved: 0,
        loaded: 0,
        bytes_up: 0,
        bytes_down: 0,
        snapshot: 0.0,
        wait: 0.0,
        commit: 0.0,
        open: 0.0,
        fill: 0.0,
        load: 0.0,
        compute: 0.0,
        back: 0.0,
    };

    pub(crate) fn add(&mut self, o: &TransitTimes) {
        self.windows += o.windows;
        self.moved += o.moved;
        self.loaded += o.loaded;
        self.bytes_up += o.bytes_up;
        self.bytes_down += o.bytes_down;
        self.snapshot += o.snapshot;
        self.wait += o.wait;
        self.commit += o.commit;
        self.open += o.open;
        self.fill += o.fill;
        self.load += o.load;
        self.compute += o.compute;
        self.back += o.back;
    }
}

// ==================== window roles

/// The roles of a window: `role` with the slots `ring` as `LBM_POOL_SLOT_RING` and the slots
/// `away` as `LBM_POOL_SLOT_AWAY`; None when both are empty. Every listed slot must be a real
/// patch's, listed once.
pub(crate) fn window_roles(role: &[u8], ring: &[u64], away: &[u64], who: &str) -> Result<Option<Vec<u8>>, KernelError> {
    if ring.is_empty() && away.is_empty() {
        return Ok(None);
    }
    let mut w = role.to_vec();
    for (list, v) in [(ring, LBM_POOL_SLOT_RING), (away, LBM_POOL_SLOT_AWAY)] {
        for &s in list {
            match w.get_mut(s as usize) {
                Some(r) if *r == LBM_POOL_SLOT_REAL => *r = v,
                Some(r) => {
                    return Err(KernelError::invalid(format!("{who}: slot {s} has role {} (a moved patch is a real patch, listed once)", *r)));
                }
                None => return Err(KernelError::invalid(format!("{who}: slot {s} outside {} slots", role.len()))),
            }
        }
    }
    Ok(Some(w))
}

// ==================== the home's rows

#[derive(Clone, Copy)]
struct Buf {
    base: *mut c_void,
    row_bytes: u64,
    n_rows: u64,
}

/// The row buffers of a device's fields for the thread that loads and unloads a transit
/// buffer during a window: it reads and writes rows of slots that no pass of the window
/// touches while the device's own thread steps the other slots. Host memory or the memory of
/// one CUDA device.
#[derive(Clone)]
pub struct RowsAccess {
    device: Option<i32>,
    /// Which rows of a window the buffers are ([`kind_of`]).
    kind: TransitRows,
    bufs: Vec<Buf>,
    // ==================== side rows (amr_pool.md 14.50, C-D81)
    side: Option<Side>,
}

/// The side rows of an access ([`RowsAccess::with_side`]).
#[derive(Clone, Copy)]
struct Side {
    base: [*mut u8; MAX_DOWN],
    /// Side rows `0..kept` are kept rows (no row of M), `kept..rows` held results.
    kept: u64,
    rows: u64,
}

// SAFETY: the buffers are plain memory of fields that outlive the window; the callers keep
// the threads at different rows (see the methods).
unsafe impl Send for RowsAccess {}
unsafe impl Sync for RowsAccess {}

impl RowsAccess {
    pub(crate) fn host(rows: &[HostRows]) -> Self {
        let bufs: Vec<Buf> = rows
            .iter()
            .map(|r| Buf {
                base: r.base,
                row_bytes: r.row_bytes,
                n_rows: r.n_rows,
            })
            .collect();
        RowsAccess {
            device: None,
            kind: kind_of(&bufs),
            bufs,
            side: None,
        }
    }

    pub(crate) fn dev(device: i32, rows: &[DevRows]) -> Self {
        let bufs: Vec<Buf> = rows
            .iter()
            .map(|r| Buf {
                base: r.base,
                row_bytes: r.row_bytes,
                n_rows: r.n_rows,
            })
            .collect();
        RowsAccess {
            device: Some(device),
            kind: kind_of(&bufs),
            bufs,
            side: None,
        }
    }

    // ==================== side rows: begin (amr_pool.md 14.50, C-D81)
    /// Whether the rows are in host memory.
    pub(crate) fn in_host(&self) -> bool {
        self.device.is_none()
    }

    /// Which rows of a window the buffers are.
    pub(crate) fn kind(&self) -> TransitRows {
        self.kind
    }

    /// The access with the side rows of a lane: a place `SIDE | i` in the lists of the calls
    /// is side row `i` of `side`. Only for rows of [`DOWN_ROWS`] (or the first of them) in
    /// host memory.
    pub(crate) fn with_side(mut self, side: Option<&SideRows>) -> Result<Self, KernelError> {
        let who = "RowsAccess::with_side";
        let Some(s) = side else {
            return Ok(self);
        };
        if self.device.is_some() {
            return Err(KernelError::invalid(format!("{who}: side rows are host memory, the rows are those of a device")));
        }
        let kind = self.kind;
        if s.kind != kind || self.bufs.len() > kind.down() || self.bufs.iter().zip(kind.row_bytes()).any(|(b, &rb)| b.row_bytes as usize != rb) {
            return Err(KernelError::invalid(format!("{who}: the rows are not those of the transit buffer")));
        }
        self.side = Some(Side {
            base: std::array::from_fn(|k| s.bufs.get(k).map_or(std::ptr::null_mut(), |b| b.ptr)),
            kept: s.kept,
            rows: s.kept + s.held,
        });
        Ok(self)
    }

    /// The row of place `at` in buffer `k` of rows in host memory: a row of the fields, or a
    /// side row. The M buffer of the side rows holds the held results only.
    fn row(&self, k: usize, at: u64, who: &str) -> Result<*mut u8, KernelError> {
        let b = self.bufs.get(k).ok_or_else(|| KernelError::invalid(format!("{who}: no row buffer {k}")))?;
        if at & SIDE == 0 {
            if at >= b.n_rows {
                return Err(KernelError::invalid(format!("{who}: slot {at} of {} rows", b.n_rows)));
            }
            // SAFETY: a row of the base.
            return Ok(unsafe { (b.base as *mut u8).add(at as usize * b.row_bytes as usize) });
        }
        let i = at & !SIDE;
        let Some(s) = &self.side else {
            return Err(KernelError::invalid(format!("{who}: side row {i} and the access has no side rows")));
        };
        let first = if k + 1 == self.kind.down() { s.kept } else { 0 };
        if i < first || i >= s.rows {
            return Err(KernelError::invalid(format!("{who}: side row {i} of buffer {k}, which holds the rows {first}..{}", s.rows)));
        }
        // SAFETY: a row of the side buffer (`with_side` checked the buffers' rows).
        Ok(unsafe { s.base[k].add((i - first) as usize * self.kind.row_bytes()[k]) })
    }

    /// Refuses side rows in a list for the rows of a device.
    fn no_side(&self, lists: &[&[u64]], who: &str) -> Result<(), KernelError> {
        match lists.iter().flat_map(|l| l.iter()).find(|&&s| s & SIDE != 0) {
            Some(s) => Err(KernelError::invalid(format!("{who}: side row {} for the rows of a device", s & !SIDE))),
            None => Ok(()),
        }
    }
    // ==================== side rows: end

    fn buf(&self, k: usize, rows: usize, bytes: usize, who: &str) -> Result<Buf, KernelError> {
        let b = *self.bufs.get(k).ok_or_else(|| KernelError::invalid(format!("{who}: no row buffer {k}")))?;
        if bytes != rows * b.row_bytes as usize {
            return Err(KernelError::invalid(format!("{who}: {bytes} bytes for {rows} rows of {}", b.row_bytes)));
        }
        Ok(b)
    }

    /// The rows of `slots` in buffer `k` into `out`, row after row.
    ///
    /// # Safety
    /// The fields the access was made of are alive and have not changed their size, and no
    /// thread writes the rows of `slots` meanwhile.
    pub(crate) unsafe fn gather(&self, k: usize, slots: &[u64], out: &mut [u8], split: Split) -> Result<(), KernelError> {
        let b = self.buf(k, slots.len(), out.len(), "RowsAccess::gather")?;
        if slots.is_empty() {
            return Ok(());
        }
        match self.device {
            None => {
                let rb = b.row_bytes as usize;
                let dst = Shared::new(out.as_mut_ptr());
                run(slots.len() as u64, split, |_, begin, end| {
                    for p in begin as usize..end as usize {
                        let src = self.row(k, slots[p], "RowsAccess::gather")?;
                        // SAFETY: a row of the fields or a side row (`row`), the packed buffer
                        // one row per listed slot; ranges write their own.
                        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst.get().add(p * rb), rb) };
                    }
                    Ok(())
                })?;
            }
            Some(device) => {
                self.no_side(&[slots], "RowsAccess::gather")?;
                let rows = [DevRows {
                    base: b.base,
                    row_bytes: b.row_bytes,
                    n_rows: b.n_rows,
                }];
                out.copy_from_slice(&crate::multi::dev_gather(device, &rows, slots)?);
            }
        }
        Ok(())
    }

    /// The rows `src`, row after row, into the rows of `slots` in buffer `k`.
    ///
    /// # Safety
    /// As [`RowsAccess::gather`]; no thread reads or writes the rows of `slots` meanwhile, and
    /// the slots are distinct.
    pub(crate) unsafe fn scatter(&self, k: usize, slots: &[u64], src: &[u8], split: Split) -> Result<(), KernelError> {
        let b = self.buf(k, slots.len(), src.len(), "RowsAccess::scatter")?;
        if slots.is_empty() {
            return Ok(());
        }
        match self.device {
            None => {
                let rb = b.row_bytes as usize;
                let from = Shared::new(src.as_ptr() as *mut u8);
                run(slots.len() as u64, split, |_, begin, end| {
                    for p in begin as usize..end as usize {
                        let dst = self.row(k, slots[p], "RowsAccess::scatter")?;
                        // SAFETY: as in `gather`; distinct slots, so ranges write their own rows.
                        unsafe { std::ptr::copy_nonoverlapping(from.get().add(p * rb) as *const u8, dst, rb) };
                    }
                    Ok(())
                })?;
            }
            Some(device) => {
                self.no_side(&[slots], "RowsAccess::scatter")?;
                let rows = [DevRows {
                    base: b.base,
                    row_bytes: b.row_bytes,
                    n_rows: b.n_rows,
                }];
                crate::multi::dev_scatter(device, &rows, slots, src)?;
            }
        }
        Ok(())
    }

    // ==================== async load movement: begin (amr_pool.md 14.42, C-D69)
    /// The offsets of the buffers `0..bufs` packed buffer after buffer for `rows` rows (the
    /// layout of [`offsets`]): the access's rows must be those of a window
    /// ([`TransitRows::row_bytes`]).
    fn packed(&self, bufs: usize, rows: usize, bytes: usize, who: &str) -> Result<[usize; MAX_DOWN + 1], KernelError> {
        let rb = self.kind.row_bytes();
        if bufs > rb.len() || bufs > self.bufs.len() {
            return Err(KernelError::invalid(format!("{who}: {bufs} row buffers of {}", self.bufs.len())));
        }
        for (k, b) in self.bufs[..bufs].iter().enumerate() {
            if b.row_bytes as usize != rb[k] {
                return Err(KernelError::invalid(format!("{who}: row buffer {k} has rows of {} bytes, not {}", b.row_bytes, rb[k])));
            }
        }
        let o = offsets(self.kind, rows);
        if bytes != o[bufs] {
            return Err(KernelError::invalid(format!("{who}: {bytes} bytes for {rows} rows of {bufs} buffers ({})", o[bufs])));
        }
        Ok(o)
    }

    /// The rows of `slots` in the buffers `0..bufs` into `out`, packed buffer after buffer (the
    /// layout of [`offsets`]): in host memory one split of the threads for all buffers.
    ///
    /// # Safety
    /// As [`RowsAccess::gather`].
    pub(crate) unsafe fn gather_packed(&self, bufs: usize, slots: &[u64], out: &mut [u8], split: Split) -> Result<(), KernelError> {
        let o = self.packed(bufs, slots.len(), out.len(), "RowsAccess::gather_packed")?;
        if slots.is_empty() {
            return Ok(());
        }
        if self.device.is_some() {
            for k in 0..bufs {
                // SAFETY: the caller's.
                unsafe { self.gather(k, slots, &mut out[o[k]..o[k + 1]], split)? };
            }
            return Ok(());
        }
        let dst = Shared::new(out.as_mut_ptr());
        run(slots.len() as u64, split, |_, begin, end| {
            for (k, &rb) in self.kind.row_bytes().iter().enumerate().take(bufs) {
                for p in begin as usize..end as usize {
                    let src = self.row(k, slots[p], "RowsAccess::gather_packed")?;
                    // SAFETY: as in `gather`, buffer by buffer into its own part of the packed rows.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst.get().add(o[k] + p * rb), rb) };
                }
            }
            Ok(())
        })?;
        Ok(())
    }

    /// The rows `src`, packed buffer after buffer (the layout of [`offsets`]), into the rows of
    /// `slots` in the buffers `0..bufs`: in host memory one split of the threads for all
    /// buffers.
    ///
    /// # Safety
    /// As [`RowsAccess::scatter`].
    pub(crate) unsafe fn scatter_packed(&self, bufs: usize, slots: &[u64], src: &[u8], split: Split) -> Result<(), KernelError> {
        let o = self.packed(bufs, slots.len(), src.len(), "RowsAccess::scatter_packed")?;
        if slots.is_empty() {
            return Ok(());
        }
        if self.device.is_some() {
            for k in 0..bufs {
                // SAFETY: the caller's.
                unsafe { self.scatter(k, slots, &src[o[k]..o[k + 1]], split)? };
            }
            return Ok(());
        }
        let from = Shared::new(src.as_ptr() as *mut u8);
        run(slots.len() as u64, split, |_, begin, end| {
            for (k, &rb) in self.kind.row_bytes().iter().enumerate().take(bufs) {
                for p in begin as usize..end as usize {
                    let dst = self.row(k, slots[p], "RowsAccess::scatter_packed")?;
                    // SAFETY: as in `scatter`: distinct slots, so ranges write their own rows.
                    unsafe { std::ptr::copy_nonoverlapping(from.get().add(o[k] + p * rb) as *const u8, dst, rb) };
                }
            }
            Ok(())
        })?;
        Ok(())
    }
    // ==================== async load movement: end

    /// The rows of the slots `from` in buffer `k` into the rows of the slots `to`, entry by
    /// entry.
    ///
    /// # Safety
    /// As [`RowsAccess::gather`] for `from` and [`RowsAccess::scatter`] for `to`; no slot is in
    /// both lists.
    pub(crate) unsafe fn copy(&self, k: usize, from: &[u64], to: &[u64], split: Split) -> Result<(), KernelError> {
        let who = "RowsAccess::copy";
        let b = *self.bufs.get(k).ok_or_else(|| KernelError::invalid(format!("{who}: no row buffer {k}")))?;
        if from.len() != to.len() {
            return Err(KernelError::invalid(format!("{who}: {} rows into {}", from.len(), to.len())));
        }
        if from.is_empty() {
            return Ok(());
        }
        match self.device {
            None => {
                let rb = b.row_bytes as usize;
                run(from.len() as u64, split, |_, begin, end| {
                    for p in begin as usize..end as usize {
                        let (s, d) = (from[p], to[p]);
                        if s == d {
                            return Err(KernelError::invalid(format!("{who}: entry {p} is place {s} into itself")));
                        }
                        let (src, dst) = (self.row(k, s, who)?, self.row(k, d, who)?);
                        // SAFETY: two different rows (of the fields or side rows); no other
                        // range writes row d.
                        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst, rb) };
                    }
                    Ok(())
                })?;
            }
            Some(device) => {
                self.no_side(&[from, to], who)?;
                let rows = [DevRows {
                    base: b.base,
                    row_bytes: b.row_bytes,
                    n_rows: b.n_rows,
                }];
                crate::multi::dev_copy(device, &rows, from, to)?;
            }
        }
        Ok(())
    }
}

/// `src` into `dst` over the threads of `split`.
fn par_copy(dst: &mut [u8], src: &[u8], threads: usize) -> Result<(), KernelError> {
    assert_eq!(dst.len(), src.len());
    const PIECE: usize = 1 << 20;
    let n = dst.len();
    let (to, from) = (Shared::new(dst.as_mut_ptr()), Shared::new(src.as_ptr() as *mut u8));
    let split = Split {
        threads: threads.max(1),
        grain: 4,
    };
    run(n.div_ceil(PIECE) as u64, split, |_, b, e| {
        let (b, e) = (b as usize * PIECE, (e as usize * PIECE).min(n));
        // SAFETY: the pieces of one range lie in both slices; ranges write their own bytes.
        unsafe { std::ptr::copy_nonoverlapping(from.get().add(b) as *const u8, to.get().add(b), e - b) };
        Ok(())
    })?;
    Ok(())
}

/// The offsets of the buffers' parts in rows packed buffer after buffer, `n` rows each (the
/// entries after the last buffer of `kind` are not set).
fn offsets(kind: TransitRows, n: usize) -> [usize; MAX_DOWN + 1] {
    let mut o = [0usize; MAX_DOWN + 1];
    for (k, &rb) in kind.row_bytes().iter().enumerate() {
        o[k + 1] = o[k] + n * rb;
    }
    o
}

// ==================== side rows: begin (amr_pool.md 14.50, C-D81)

/// Marks a place outside the home's fields in the lists of a plan ([`TransitPlan::kept_at`],
/// [`TransitPlan::held_at`], [`Chunk::src`], [`Chunk::dst`]): `SIDE | i` is side row `i` of
/// the lane's [`SideRows`]. No slot of a pool has this bit.
pub const SIDE: u64 = 1 << 63;

/// One buffer of [`SideRows`]: zeroed host memory.
struct SideBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl SideBuf {
    /// `rows` rows of `row_bytes`; an error when the host does not give the memory.
    fn new(rows: u64, row_bytes: usize) -> Result<SideBuf, KernelError> {
        let who = "SideRows::new";
        let no = || KernelError::invalid(format!("{who}: the host gives no memory for {rows} rows of {row_bytes} bytes"));
        let bytes = usize::try_from(rows).ok().and_then(|r| r.checked_mul(row_bytes)).ok_or_else(no)?;
        let layout = std::alloc::Layout::from_size_align(bytes.max(1), 64).map_err(|_| no())?;
        // SAFETY: the layout has a size above zero.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(no());
        }
        Ok(SideBuf { ptr, layout })
    }
}

impl Drop for SideBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`, freed once.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

/// Host memory outside a home's fields for the rows of a plan that wait there during a window
/// (14.50): `kept` rows of [`UP_ROWS`] (the side rows `0..kept`) and `held` results of
/// [`DOWN_ROWS`] (the side rows `kept..kept + held`). The buffers are those of [`ROW_BYTES`]
/// (with the Spalart-Allmaras model of [`ROW_BYTES_SA`]); the one of M has rows for the held
/// results only.
pub struct SideRows {
    kind: TransitRows,
    bufs: Vec<SideBuf>,
    kept: u64,
    held: u64,
}

// SAFETY: plain memory. The threads of a window keep to different rows of it as they do in
// the free slots of the home (`window_work`).
unsafe impl Send for SideRows {}
unsafe impl Sync for SideRows {}

impl SideRows {
    /// Bytes of `kept` kept rows and `held` held results of the rows `kind`.
    pub fn bytes_of(kind: TransitRows, kept: u64, held: u64) -> u64 {
        kept.saturating_mul(kind.up_bytes() as u64).saturating_add(held.saturating_mul(kind.down_bytes() as u64))
    }

    /// Memory for `kept` kept rows and `held` held results of the rows `kind`; an error when
    /// the host does not give it.
    pub fn new(kind: TransitRows, kept: u64, held: u64) -> Result<SideRows, KernelError> {
        let rows = kept.checked_add(held).ok_or_else(|| KernelError::invalid("SideRows::new: too many rows"))?;
        let mut bufs = Vec::with_capacity(kind.down());
        for (k, &rb) in kind.row_bytes().iter().enumerate() {
            bufs.push(SideBuf::new(if k < kind.up() { rows } else { held }, rb)?);
        }
        Ok(SideRows { kind, bufs, kept, held })
    }

    /// Kept rows and held results the memory is for.
    pub fn rows(&self) -> (u64, u64) {
        (self.kept, self.held)
    }

    pub fn bytes(&self) -> u64 {
        Self::bytes_of(self.kind, self.kept, self.held)
    }
}

/// Of `kept` kept rows and `held` held results, those that find no place among `free` free
/// slots: the held results take the slots first (outside the fields theirs are the larger
/// rows), the kept rows what is left.
fn outside(kept: usize, held: usize, free: usize) -> (usize, usize) {
    let held_out = held.saturating_sub(free);
    let kept_out = kept.saturating_sub(free - (held - held_out));
    (kept_out, held_out)
}
// ==================== side rows: end

// ==================== the plan

/// What [`plan`] needs of the home: the real patches of one level it owns.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransitInputs {
    /// The slots of the patches, in the order of the patch list (Morton order).
    pub slots: Vec<u64>,
    /// Their kernel neighbour rows, `[n][27]` slots (-1: none).
    pub nbr: Vec<i64>,
    /// Their slot origins, `[n][3]`.
    pub origin: Vec<i32>,
    /// The patch has no bit of the wall mask and every cell is fluid.
    pub plain: Vec<bool>,
    /// The slots of the home's fields that hold no patch, in ascending order: where rows wait
    /// during a window (14.40.7).
    pub free: Vec<u64>,
    /// The home steps with the Spalart-Allmaras model: its rows move too
    /// (`docs/spec/turbulence.md` 9.6).
    pub sa: bool,
}

/// The inputs of [`plan`] for level `l` of a device, after its queued passes.
pub fn inputs<E: CompStepExec>(ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, l: usize) -> Result<TransitInputs, KernelError> {
    let who = "transit::inputs";
    let Some(own) = ms.own_ranges().get(l) else {
        return Err(KernelError::invalid(format!("{who}: no level {l}")));
    };
    let [b, e] = own[0];
    if e <= b {
        return Ok(TransitInputs {
            sa: ms.sa(),
            ..TransitInputs::default()
        });
    }
    let slots = ex.get_list(List::PatchSlots, b, e - b)?;
    let (lo, hi) = (*slots.iter().min().unwrap(), *slots.iter().max().unwrap());
    // the rows of the slot range the patches lie in
    let rows = ex.get_table(Table::Nbr, lo * NBR as u64, (hi - lo + 1) * NBR as u64)?;
    let mut nbr = Vec::with_capacity(slots.len() * NBR);
    for &s in &slots {
        let at = (s - lo) as usize * NBR;
        nbr.extend_from_slice(&rows[at..at + NBR]);
    }
    drop(rows);
    // origins: int32 triples, two values to a table entry
    let (e0, e1) = (lo * 3 / 2, (hi * 3 + 3).div_ceil(2));
    let o = crate::tree::origins_of(&ex.get_table(Table::Origin, e0, e1 - e0)?);
    let mut origin = Vec::with_capacity(slots.len() * 3);
    for &s in &slots {
        let at = (s * 3 - e0 * 2) as usize;
        origin.extend_from_slice(&o[at..at + 3]);
    }
    let mask = ex.comp_mask(f)?;
    let flags = ex.comp_gather(f, &[CompRows::Flags], &slots)?;
    let plain = slots
        .iter()
        .enumerate()
        .map(|(i, &s)| mask.get(s as usize).is_none_or(|&w| w == 0) && flags[i * CELLS..(i + 1) * CELLS].iter().all(|&x| x == 0))
        .collect();
    let free = ex.comp_free_slots(f)?;
    Ok(TransitInputs {
        slots,
        nbr,
        origin,
        plain,
        free,
        sa: ms.sa(),
    })
}

/// One load of the transit buffer: patches whose two sub-steps it computes (owned), and the
/// patches around them (the ring).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Chunk {
    /// The home's slots of the chunk's patches, in the order of the buffer's slots: the owned
    /// patches whose results go back at once (`n_direct`), the owned patches whose results
    /// wait for the end of the window (up to `n_owned`), then the ring.
    pub slots: Vec<u64>,
    pub n_direct: usize,
    pub n_owned: usize,
    /// Where each patch's rows come from at the load: its slot, or the place that keeps its
    /// rows of the start of the window (a free slot of the home, or a side row: [`SIDE`]).
    pub src: Vec<u64>,
    /// Where the results of the owned patches go: their slots (the first `n_direct`), or the
    /// places where they wait for the end of the window (free slots of the home, or side
    /// rows).
    pub dst: Vec<u64>,
    /// The kernel neighbour rows in the buffer, `[n][27]` (-1: outside the chunk and its ring).
    pub nbr: Vec<i64>,
    /// The slot origins, `[n][3]`.
    pub origin: Vec<i32>,
}

impl Chunk {
    /// Patches loaded: owned and ring.
    pub fn n(&self) -> usize {
        self.slots.len()
    }
}

/// The load movement of one home for the windows of one patch list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransitPlan {
    /// The level whose patches move: the finest of the tree.
    pub level: usize,
    /// The rows that move.
    pub rows: TransitRows,
    pub chunks: Vec<Chunk>,
    /// The home's slots that are `LBM_POOL_SLOT_RING` in a window: moved patches next to a
    /// patch that stays.
    pub ring: Vec<u64>,
    /// The home's slots that are `LBM_POOL_SLOT_AWAY` in a window: the other moved patches.
    pub away: Vec<u64>,
    /// The home's slots whose rows of [`UP_ROWS`] are kept at the start of a window: the home's
    /// passes change them before the last chunk that reads them is loaded.
    pub snapshot: Vec<u64>,
    /// The places that keep the rows of `snapshot`, entry by entry: free slots of the home,
    /// then side rows ([`SIDE`]).
    pub kept_at: Vec<u64>,
    /// The home's slots whose results wait for the end of the window, chunk after chunk.
    pub held: Vec<u64>,
    /// The places where the results of `held` wait, entry by entry: free slots of the home,
    /// then side rows.
    pub held_at: Vec<u64>,
    // ==================== side rows (amr_pool.md 14.50, C-D81)
    /// Rows that wait outside the home's fields: the kept ones are the side rows
    /// `0..side_kept`, the held results `side_kept..side_kept + side_held` (the rows of
    /// [`SideRows::new`]).
    pub side_kept: u64,
    pub side_held: u64,
    /// The real patches of the level the home owns, and those of them that may move.
    pub candidates: u64,
    pub eligible: u64,
    /// Slots of the home that held no patch when the plan was made.
    pub free: u64,
    /// Rows that would wait if as many patches moved as were asked for.
    pub wanted: u64,
    /// The places set how many patches move: more would have more rows wait than the home
    /// has free slots and the side rows hold.
    pub short: bool,
}

impl TransitPlan {
    /// Patches computed in the buffer in every window.
    pub fn moved(&self) -> u64 {
        self.chunks.iter().map(|c| c.n_owned as u64).sum()
    }

    /// Patches loaded in every window (owned and rings).
    pub fn loaded(&self) -> u64 {
        self.chunks.iter().map(|c| c.n() as u64).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Rows that wait during a window, in free slots of the home or in side rows: those kept
    /// at its start and the results held to its end.
    pub fn waiting(&self) -> u64 {
        (self.snapshot.len() + self.held.len()) as u64
    }

    // ==================== side rows: begin (amr_pool.md 14.50, C-D81)
    /// Rows that wait outside the home's fields.
    pub fn side_rows(&self) -> u64 {
        self.side_kept + self.side_held
    }

    /// Bytes of the rows that wait outside the home's fields.
    pub fn side_bytes(&self) -> u64 {
        SideRows::bytes_of(self.rows, self.side_kept, self.side_held)
    }
    // ==================== side rows: end
}

const NONE: u32 = u32::MAX;

/// The patches that move and their chunks, before the rows are laid out.
struct Cut {
    /// The chunk of every patch that moves (`NONE`: it stays).
    chunk_of: Vec<u32>,
    /// The last chunk that took the patch into its ring (or met it as a neighbour before it
    /// took the patch itself).
    stamp: Vec<u32>,
    owned: Vec<Vec<usize>>,
    rings: Vec<Vec<usize>>,
    /// Moved patches next to a patch that stays: the home's ring.
    border: Vec<bool>,
}

impl Cut {
    /// The home's passes change the border and the ring patches that stay: their rows of the
    /// start of the window are kept.
    fn kept(&self, i: usize) -> bool {
        if self.chunk_of[i] != NONE { self.border[i] } else { self.stamp[i] != NONE }
    }

    /// Results wait when the home still computes on the patch (border), or when a later chunk
    /// reads its rows of the start of the window (it is in that chunk's ring).
    fn held(&self, i: usize) -> bool {
        self.chunk_of[i] != NONE && (self.border[i] || (self.stamp[i] != NONE && self.stamp[i] > self.chunk_of[i]))
    }

    fn moved(&self) -> u64 {
        self.owned.iter().map(|o| o.len() as u64).sum()
    }

    /// Rows kept at the start of a window and results held to its end.
    fn counts(&self) -> (usize, usize) {
        (0..self.chunk_of.len()).fold((0, 0), |(k, h), i| (k + self.kept(i) as usize, h + self.held(i) as usize))
    }

    /// Rows that wait during a window.
    fn waiting(&self) -> usize {
        let (kept, held) = self.counts();
        kept + held
    }

    /// Bytes outside the home's fields when the home has `free` free slots (14.50).
    fn side_bytes(&self, kind: TransitRows, free: usize) -> u64 {
        let (kept, held) = self.counts();
        let (kept_out, held_out) = outside(kept, held, free);
        SideRows::bytes_of(kind, kept_out as u64, held_out as u64)
    }
}

/// Plans the windows of level `level`: at most `max_moved` patches of `inp` in chunks that fit
/// a buffer of `capacity` slots with their rings. `barred`: slots of the home that take part
/// in an exchange of the level inside a window.
///
/// A patch may move when it and its 26 neighbours are real patches of the level that the home
/// owns, distinct, without a bit of the wall mask and with fluid cells only, and it is not
/// barred: then nothing but the passes of the level touches the cells within four cells of
/// it during a window (14.40). The patches are taken in Morton order; the results do not
/// depend on which are taken.
///
/// The rows that wait during a window (those kept at its start, the results held to its end)
/// lie in the free slots `inp.free` of the home's own fields, one slot each (14.40.7), and
/// those that find no slot in at most `side_bytes` bytes outside the fields (side rows, 14.50:
/// 0 where the home's rows are not in host memory); fewer patches move when both are too few.
pub fn plan(level: usize, inp: &TransitInputs, barred: &[u64], capacity: u64, max_moved: u64, side_bytes: u64) -> Result<TransitPlan, KernelError> {
    let who = "transit::plan";
    let n = inp.slots.len();
    if inp.nbr.len() != n * NBR || inp.origin.len() != n * 3 || inp.plain.len() != n {
        return Err(KernelError::invalid(format!("{who}: the inputs do not match {n} patches")));
    }
    let kind = TransitRows { sa: inp.sa };
    let mut out = TransitPlan {
        level,
        rows: kind,
        candidates: n as u64,
        ..TransitPlan::default()
    };
    if n == 0 {
        return Ok(out);
    }
    let top = *inp.slots.iter().max().unwrap() as usize + 1;
    let mut ix = vec![NONE; top];
    for (i, &s) in inp.slots.iter().enumerate() {
        if ix[s as usize] != NONE {
            return Err(KernelError::invalid(format!("{who}: slot {s} twice")));
        }
        ix[s as usize] = i as u32;
    }
    // patch k of the 27 around patch i, when it is one of the inputs
    let nb = |i: usize, k: usize| -> Option<usize> {
        let s = inp.nbr[i * NBR + k];
        if s < 0 || s as usize >= top {
            return None;
        }
        let j = ix[s as usize];
        (j != NONE).then_some(j as usize)
    };
    let mut bar = vec![false; n];
    for &s in barred {
        if let Some(&j) = ix.get(s as usize) {
            if j != NONE {
                bar[j as usize] = true;
            }
        }
    }
    let eligible: Vec<bool> = (0..n)
        .map(|i| {
            if !inp.plain[i] || bar[i] {
                return false;
            }
            let mut seen = [usize::MAX; NBR];
            for k in 0..NBR {
                let Some(j) = nb(i, k) else { return false };
                if !inp.plain[j] || (k == NBR / 2) != (j == i) || seen[..k].contains(&j) {
                    return false;
                }
                seen[k] = j;
            }
            true
        })
        .collect();
    out.eligible = eligible.iter().filter(|&&e| e).count() as u64;
    out.free = inp.free.len() as u64;
    let cap = capacity.min(usize::MAX as u64) as usize;
    if cap < NBR || max_moved == 0 || out.eligible == 0 {
        return Ok(out);
    }
    if let Some(&s) = inp.free.iter().find(|&&s| ix.get(s as usize).is_some_and(|&j| j != NONE)) {
        return Err(KernelError::invalid(format!("{who}: slot {s} holds a patch and is listed as free")));
    }

    // chunks: eligible patches in order while the chunk and its ring fit the buffer
    let make = |max_moved: u64| -> Cut {
        let mut chunk_of = vec![NONE; n];
        let mut stamp = vec![NONE; n];
        let mut owned: Vec<Vec<usize>> = Vec::new();
        let mut rings: Vec<Vec<usize>> = Vec::new();
        let (mut cur, mut cur_ring): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let mut ring_count = 0usize;
        let mut c = 0u32;
        let mut moved = 0u64;
        for i in (0..n).filter(|&i| eligible[i]) {
            if moved >= max_moved {
                break;
            }
            loop {
                let fresh = (0..NBR)
                    .filter(|&k| k != NBR / 2)
                    .filter(|&k| {
                        let j = nb(i, k).expect("an eligible patch has its neighbours");
                        chunk_of[j] != c && stamp[j] != c
                    })
                    .count();
                let was_ring = stamp[i] == c;
                if cur.len() + 1 + ring_count + fresh - was_ring as usize <= cap {
                    for k in (0..NBR).filter(|&k| k != NBR / 2) {
                        let j = nb(i, k).expect("an eligible patch has its neighbours");
                        if chunk_of[j] != c && stamp[j] != c {
                            stamp[j] = c;
                            cur_ring.push(j);
                        }
                    }
                    ring_count = ring_count + fresh - was_ring as usize;
                    chunk_of[i] = c;
                    cur.push(i);
                    moved += 1;
                    break;
                }
                // cap >= 27: one patch and its ring always fit an empty chunk
                debug_assert!(!cur.is_empty());
                owned.push(std::mem::take(&mut cur));
                rings.push(cur_ring.drain(..).filter(|&j| chunk_of[j] != c).collect());
                ring_count = 0;
                c += 1;
            }
        }
        if !cur.is_empty() {
            owned.push(cur);
            rings.push(cur_ring.into_iter().filter(|&j| chunk_of[j] != c).collect());
        }
        let border = (0..n)
            .map(|i| chunk_of[i] != NONE && (0..NBR).any(|k| nb(i, k).is_none_or(|j| chunk_of[j] == NONE)))
            .collect();
        Cut {
            chunk_of,
            stamp,
            owned,
            rings,
            border,
        }
    };
    let free = inp.free.len();
    let mut cut = make(max_moved);
    out.wanted = cut.waiting() as u64;
    if cut.side_bytes(kind, free) > side_bytes {
        // fewer patches until the rows that wait fit the free slots of the home and the side
        // rows: a run of the eligible patches found by halving (a longer run may need fewer
        // rows where it closes a gap, so this is a run that fits and not always the longest
        // one)
        out.short = true;
        let (mut lo, mut hi) = (0u64, cut.moved());
        let mut best = None;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            let c = make(mid);
            if c.side_bytes(kind, free) <= side_bytes {
                (lo, best) = (mid, Some(c));
            } else {
                hi = mid;
            }
        }
        match best {
            Some(c) => cut = c,
            None => return Ok(out),
        }
    }
    let owned = std::mem::take(&mut cut.owned);
    let rings = std::mem::take(&mut cut.rings);

    // the places of the rows that wait (14.50): the held results take the free slots first,
    // the kept rows the next ones; the rest are side rows, the kept ones first
    let (n_kept, n_held) = cut.counts();
    let (kept_out, held_out) = outside(n_kept, n_held, free);
    let (kept_in, held_in) = (n_kept - kept_out, n_held - held_out);
    (out.side_kept, out.side_held) = (kept_out as u64, held_out as u64);
    let kept_place = |p: usize| if p < kept_in { inp.free[held_in + p] } else { SIDE | (p - kept_in) as u64 };
    let held_place = |q: usize| if q < held_in { inp.free[q] } else { SIDE | (kept_out + q - held_in) as u64 };
    // the rows of the start of the window that are kept, and the places that keep them
    let mut snap = vec![NONE; n];
    for i in 0..n {
        if cut.kept(i) {
            snap[i] = out.snapshot.len() as u32;
            out.kept_at.push(kept_place(out.snapshot.len()));
            out.snapshot.push(inp.slots[i]);
        }
    }
    for i in 0..n {
        if cut.chunk_of[i] != NONE {
            if cut.border[i] { &mut out.ring } else { &mut out.away }.push(inp.slots[i]);
        }
    }
    let mut at_chunk = vec![NONE; n];
    let mut at_pos = vec![0u32; n];
    for (ci, (own, mut ring)) in owned.into_iter().zip(rings).enumerate() {
        ring.sort_unstable();
        let direct: Vec<usize> = own.iter().copied().filter(|&i| !cut.held(i)).collect();
        let wait: Vec<usize> = own.iter().copied().filter(|&i| cut.held(i)).collect();
        let (n_direct, n_owned) = (direct.len(), own.len());
        let order: Vec<usize> = direct.into_iter().chain(wait).chain(ring).collect();
        for (p, &i) in order.iter().enumerate() {
            at_chunk[i] = ci as u32;
            at_pos[i] = p as u32;
        }
        let mut ch = Chunk {
            n_direct,
            n_owned,
            ..Chunk::default()
        };
        for &i in &order {
            ch.slots.push(inp.slots[i]);
            ch.src.push(if snap[i] != NONE { out.kept_at[snap[i] as usize] } else { inp.slots[i] });
            ch.origin.extend_from_slice(&inp.origin[i * 3..i * 3 + 3]);
            for k in 0..NBR {
                ch.nbr.push(match nb(i, k) {
                    Some(j) if at_chunk[j] == ci as u32 => at_pos[j] as i64,
                    _ => -1,
                });
            }
        }
        ch.dst.extend_from_slice(&ch.slots[..n_direct]);
        for &s in &ch.slots[n_direct..n_owned] {
            let at = held_place(out.held.len());
            ch.dst.push(at);
            out.held_at.push(at);
            out.held.push(s);
        }
        out.chunks.push(ch);
    }
    Ok(out)
}

// ==================== the buffer

// ==================== async load movement: begin (amr_pool.md 14.42, C-D69)
/// The passes of a sub-step of a window in order, `(pass, arg)`: the buffer runs them at
/// parity 0 and then at parity 1.
const WINDOW_PASSES: [(i32, i32); 4] = [
    (cffi::LBM_POOL_COMP_MACRO, 1),
    (cffi::LBM_POOL_COMP_COLLIDE, 0),
    (cffi::LBM_POOL_COMP_FLUX, 0),
    (cffi::LBM_POOL_COMP_ENERGY, 0),
];

/// A transit buffer: fields on some device that take the rows of chunks, run the passes of the
/// level on them and give the results back. It has [`TransitExec::depth`] sets of fields of
/// [`TransitExec::capacity`] slots each: while one set runs a chunk the buffer's thread empties
/// and fills another (C-D69). The buffer's thread is the only one that uses it.
pub trait TransitExec: Send {
    /// Slots of one set: the most patches a chunk loads.
    fn capacity(&self) -> u64;
    /// Sets of fields: chunks in flight at once.
    fn depth(&self) -> usize;
    /// The rows the buffer carries: those of the home's run.
    fn rows(&self) -> TransitRows;
    /// Host memory of `bytes` bytes for the rows of the next chunk of set `at`, packed buffer
    /// after buffer ([`UP_ROWS`]), until that chunk's [`TransitExec::launch`]. What
    /// [`TransitExec::finish`] returned for the set is no longer valid.
    fn stage(&mut self, at: usize, bytes: usize) -> Result<&mut [u8], KernelError>;
    /// Set `at` takes `chunk`: the chunk's tables and the staged rows of its patches into the
    /// slots `[0, n)` (the owned patches real, the ring `LBM_POOL_SLOT_RING`), the passes of
    /// the two sub-steps `prm` ([`WINDOW_PASSES`] at parity 0, then at parity 1), the rows
    /// [`DOWN_ROWS`] of the owned patches on their way back. A GPU only queues the work.
    fn launch(&mut self, at: usize, chunk: &Chunk, prm: &[CompParams; 2]) -> Result<(), KernelError>;
    /// The end of the last launch of set `at`: the rows [`DOWN_ROWS`] of its owned patches,
    /// packed buffer after buffer, and the range record of its passes.
    fn finish(&mut self, at: usize) -> Result<(&[u8], u32), KernelError>;
}
// ==================== async load movement: end

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain integers and floats without padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn bytes_of_mut<T: Copy>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: plain integers and floats without padding; every bit pattern is a value.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

fn check_chunk(chunk: &Chunk, cap: u64, who: &str) -> Result<usize, KernelError> {
    let n = chunk.n();
    if n as u64 > cap || chunk.n_owned > n || chunk.n_direct > chunk.n_owned || chunk.nbr.len() != n * NBR || chunk.origin.len() != n * 3 {
        return Err(KernelError::invalid(format!(
            "{who}: a chunk of {n} patches ({} owned) and {} table rows in a buffer of {cap} slots",
            chunk.n_owned,
            chunk.nbr.len() / NBR
        )));
    }
    Ok(n)
}

fn chunk_roles(chunk: &Chunk) -> Vec<u8> {
    let mut r = vec![LBM_POOL_SLOT_RING; chunk.n()];
    r[..chunk.n_owned].fill(LBM_POOL_SLOT_REAL);
    r
}

/// A view of fields that the ranges of one pass share (raw pointers inside).
#[derive(Clone, Copy)]
struct PassView(cffi::LbmPoolCompFields, CompParams);
// SAFETY: the ranges of one pass write the cells of their own slots (and the pushed entries
// only their cells send), and the pass ends before the fields are used otherwise.
unsafe impl Send for PassView {}
unsafe impl Sync for PassView {}

/// A transit buffer in host memory: one set; the passes run on the threads of its split when
/// a chunk is launched.
pub struct CpuTransit {
    f: CompStepFields,
    nbr: Vec<i64>,
    origin: Vec<i64>,
    split: Split,
    stage: Vec<u8>,
    cap: u64,
    rows: TransitRows,
    /// The bytes of the rows of the last launch in `stage` and its range record, until
    /// [`TransitExec::finish`].
    done: Option<(usize, u32)>,
}

/// Buffer `k` of the rows `kind` in the fields of a buffer in host memory.
fn cpu_field(f: &mut CompStepFields, kind: TransitRows, k: usize) -> &mut [u8] {
    if k + 1 == kind.down() {
        return bytes_of_mut(&mut f.comp.m);
    }
    match k {
        0 => bytes_of_mut(&mut f.f[0]),
        1 => bytes_of_mut(&mut f.comp.e),
        2 => bytes_of_mut(&mut f.comp.a),
        3 => bytes_of_mut(&mut f.comp.r),
        4 => bytes_of_mut(&mut f.comp.nt),
        _ => bytes_of_mut(&mut f.comp.dist),
    }
}

impl CpuTransit {
    /// Host bytes of one slot of the buffer: the fields and tables of a set
    /// ([`GpuTransit::set_device_bytes`]) and the rows on their way.
    pub fn host_bytes(rows: TransitRows) -> u64 {
        GpuTransit::set_device_bytes(rows) + rows.down_bytes() as u64
    }

    /// A buffer of `capacity` slots; `split` the threads of its passes.
    pub fn new(capacity: u64, split: Split) -> Self {
        Self::new_rows(capacity, split, TransitRows::default())
    }

    /// [`CpuTransit::new`] for the rows `rows`.
    pub fn new_rows(capacity: u64, split: Split, rows: TransitRows) -> Self {
        let mut f = CompStepFields::new_aa(capacity);
        if rows.sa {
            f.comp.enable_sa();
        }
        CpuTransit {
            f,
            rows,
            nbr: vec![-1; capacity as usize * NBR],
            origin: vec![0; crate::tree::origin_entries(capacity) as usize],
            split,
            stage: Vec::new(),
            cap: capacity,
            done: None,
        }
    }

    fn set(&self, at: usize, who: &str) -> Result<(), KernelError> {
        if at != 0 {
            return Err(KernelError::invalid(format!("{who}: set {at} of a buffer of one set")));
        }
        Ok(())
    }

    fn pass(&mut self, pass: i32, arg: i32, parity: u8, n: u64, prm: &CompParams) -> Result<(), KernelError> {
        let who = "CpuTransit::pass";
        let view = PassView(self.f.raw(&self.nbr, &self.origin, who)?, *prm);
        run(n, self.split, |_, b, e| {
            let v = view;
            // SAFETY: fields of `cap` slots with their own neighbour table, whose entries are
            // slots of the buffer or -1; no slot list: the slots [b, e) themselves.
            check(unsafe { cffi::lbm_pool_cpu_comp_pass(&v.0, pass, arg, parity as i32, std::ptr::null(), b, e, &v.1) })
        })?;
        Ok(())
    }
}

impl TransitExec for CpuTransit {
    fn capacity(&self) -> u64 {
        self.cap
    }

    fn depth(&self) -> usize {
        1
    }

    fn rows(&self) -> TransitRows {
        self.rows
    }

    fn stage(&mut self, at: usize, bytes: usize) -> Result<&mut [u8], KernelError> {
        self.set(at, "CpuTransit::stage")?;
        self.done = None;
        if self.stage.len() < bytes {
            self.stage.resize(bytes, 0);
        }
        Ok(&mut self.stage[..bytes])
    }

    fn launch(&mut self, at: usize, chunk: &Chunk, prm: &[CompParams; 2]) -> Result<(), KernelError> {
        let who = "CpuTransit::launch";
        self.set(at, who)?;
        let n = check_chunk(chunk, self.cap, who)?;
        let kind = self.rows;
        if self.stage.len() < n * kind.up_bytes() {
            return Err(KernelError::invalid(format!("{who}: no staged rows for {n} patches")));
        }
        // the chunk in
        self.nbr[..n * NBR].copy_from_slice(&chunk.nbr);
        bytes_of_mut(&mut self.origin)[..n * 12].copy_from_slice(bytes_of(&chunk.origin));
        self.f.role.fill(0);
        self.f.role[..n].copy_from_slice(&chunk_roles(chunk));
        let o = offsets(kind, n);
        let threads = self.split.threads;
        // the large buffers (F, M) on the threads
        let large = CELLS * 8;
        for (k, &rb) in kind.row_bytes().iter().enumerate().take(kind.up()) {
            let (dst, src) = (&mut cpu_field(&mut self.f, kind, k)[..n * rb], &self.stage[o[k]..o[k + 1]]);
            if rb > large {
                par_copy(dst, src, threads)?;
            } else {
                dst.copy_from_slice(src);
            }
        }
        self.f.range = 0;
        // the two sub-steps
        for (parity, p) in [(0u8, &prm[0]), (1, &prm[1])] {
            for (pass, arg) in WINDOW_PASSES {
                self.pass(pass, arg, parity, n as u64, p)?;
            }
        }
        // the owned patches out
        let no = chunk.n_owned;
        let o = offsets(kind, no);
        let bytes = o[kind.down()];
        if self.stage.len() < bytes {
            self.stage.resize(bytes, 0);
        }
        for (k, &rb) in kind.row_bytes().iter().enumerate() {
            let (dst, src) = (&mut self.stage[o[k]..o[k + 1]], &cpu_field(&mut self.f, kind, k)[..no * rb]);
            if rb > large {
                par_copy(dst, src, threads)?;
            } else {
                dst.copy_from_slice(src);
            }
        }
        self.done = Some((bytes, std::mem::take(&mut self.f.range)));
        Ok(())
    }

    fn finish(&mut self, at: usize) -> Result<(&[u8], u32), KernelError> {
        let who = "CpuTransit::finish";
        self.set(at, who)?;
        let (bytes, range) = self.done.take().ok_or_else(|| KernelError::invalid(format!("{who}: no chunk was launched")))?;
        Ok((&self.stage[..bytes], range))
    }
}

// ==================== async load movement: begin (amr_pool.md 14.42, C-D69)
/// Where the parts of the page-locked memory of a set of `cap` slots lie: the rows of a chunk
/// (at 0, those of [`UP_ROWS`] on the way in and of [`DOWN_ROWS`] on the way out), its tables
/// (neighbours, origins, roles), the counter and the range record of its passes, and zeros
/// that clear them.
#[derive(Clone, Copy)]
struct HostLayout {
    nbr: usize,
    origin: usize,
    role: usize,
    counter: usize,
    range: usize,
    zero: usize,
    bytes: usize,
}

impl HostLayout {
    fn new(cap: usize, rows: TransitRows) -> Self {
        let up8 = |x: usize| x.div_ceil(8) * 8;
        let nbr = cap * rows.down_bytes();
        let origin = nbr + cap * NBR * 8;
        let role = origin + up8(cap * 12);
        let counter = role + up8(cap);
        let range = counter + 8;
        let zero = range + 8;
        HostLayout {
            nbr,
            origin,
            role,
            counter,
            range,
            zero,
            bytes: zero + 16,
        }
    }
}

/// One set of a transit buffer on a CUDA device: fields of no tree with their tables, a
/// stream of their own and page-locked host memory for the rows and tables of one chunk.
struct GpuSet {
    device: i32,
    f: GpuCompStepFields,
    nbr: DeviceBuf,
    origin: DeviceBuf,
    stream: *mut c_void,
    host: *mut u8,
    /// The owned patches of a launch not finished yet.
    pending: Option<usize>,
}

impl GpuSet {
    fn new(device: i32, capacity: u64, lay: &HostLayout, rows: TransitRows) -> Result<Self, KernelError> {
        let cap = capacity as usize;
        let mut f = GpuCompStepFields::new_aa(device, capacity)?;
        if rows.sa {
            f.enable_sa()?;
        }
        let nbr = DeviceBuf::filled(device, (cap * NBR).max(1), -1i64)?;
        let origin = DeviceBuf::filled(device, (cap * 3).max(1), 0i32)?;
        let mut stream = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe { cffi::lbm_pool_gpu_stream_new(device, &mut stream) })?;
        let mut host = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        if let Err(e) = check(unsafe { cffi::lbm_pool_gpu_host_alloc(device, lay.bytes as u64, &mut host) }) {
            // SAFETY: the stream made above.
            let _ = unsafe { cffi::lbm_pool_gpu_stream_free(device, stream) };
            return Err(e);
        }
        // SAFETY: the page-locked memory just made: the zeros that clear the counters
        unsafe { std::ptr::write_bytes((host as *mut u8).add(lay.zero), 0, lay.bytes - lay.zero) };
        Ok(GpuSet {
            device,
            f,
            nbr,
            origin,
            stream,
            host: host as *mut u8,
            pending: None,
        })
    }

    /// Queues a copy between the page-locked memory at `at` and device memory.
    fn copy(&self, dev: *mut c_void, at: usize, bytes: usize, to_device: bool) -> Result<(), KernelError> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: the host range lies in the page-locked memory of the set (the callers keep to
        // its layout), the device range in a buffer of the set; the host memory is not written
        // before the stream is waited for (`pending`).
        let host = unsafe { self.host.add(at) } as *mut c_void;
        let (dst, src) = if to_device { (dev, host as *const c_void) } else { (host, dev as *const c_void) };
        // SAFETY: as above.
        check(unsafe { cffi::lbm_pool_gpu_stream_copy(self.device, self.stream, dst, src, bytes as u64, to_device as i32) })
    }

    /// The device buffers of the rows `rows`, in their order.
    fn row_bufs(&self, rows: TransitRows) -> Result<[*mut c_void; MAX_DOWN], KernelError> {
        let c = &self.f.comp;
        let mut b = [std::ptr::null_mut(); MAX_DOWN];
        b[..4].copy_from_slice(&[self.f.f[0].ptr(), c.e.ptr(), c.a.ptr(), c.r.ptr()]);
        if rows.sa {
            let (nt, dist) = c
                .sa
                .as_ref()
                .ok_or_else(|| KernelError::invalid("GpuTransit: the fields have no rows of the Spalart-Allmaras model"))?;
            b[4] = nt.ptr();
            b[5] = dist.ptr();
        }
        b[rows.up()] = c.m.ptr();
        Ok(b)
    }
}

impl Drop for GpuSet {
    fn drop(&mut self) {
        // SAFETY: made by the library on this device; the stream is waited for first.
        unsafe {
            let _ = cffi::lbm_pool_gpu_stream_sync(self.device, self.stream);
            let _ = cffi::lbm_pool_gpu_host_free(self.device, self.host as *mut c_void);
            let _ = cffi::lbm_pool_gpu_stream_free(self.device, self.stream);
        }
    }
}

/// A transit buffer on a CUDA device: [`GpuTransit::SETS`] sets of fields, each with a stream
/// of its own and page-locked host memory (C-D69). Every copy (rows, tables, the counters of
/// the passes) and every pass of a chunk is queued on its set's stream, so the device's own
/// passes go on meanwhile, one set's copies overlap the other set's passes, and the buffer's
/// thread waits once per chunk.
pub struct GpuTransit {
    device: i32,
    cap: u64,
    rows: TransitRows,
    lay: HostLayout,
    sets: Vec<GpuSet>,
}

// SAFETY: the handle owns its device and host memory and its streams; every library call
// selects the device for the calling thread first.
unsafe impl Send for GpuTransit {}

impl GpuTransit {
    /// Sets of fields: one runs a chunk while the buffer's thread empties and fills the other.
    pub const SETS: usize = 2;
    /// Device bytes of one slot of one set (fields and tables); with the Spalart-Allmaras
    /// model `nu~` and the wall distance too.
    pub fn set_device_bytes(rows: TransitRows) -> u64 {
        let sa = if rows.sa { CELLS * (8 + 4) } else { 0 };
        (Q * CELLS * 8 + M_ROWS * CELLS * 8 + 3 * CELLS * 8 + CELLS * (8 + 8 + 4 + 1) + 2 + NBR * 8 + 12 + sa) as u64
    }

    /// Device bytes of one slot of the buffer: every set.
    pub fn device_bytes(rows: TransitRows) -> u64 {
        Self::SETS as u64 * Self::set_device_bytes(rows)
    }

    /// Page-locked host bytes of one slot of the buffer: the rows and tables of every set.
    pub fn host_bytes(rows: TransitRows) -> u64 {
        Self::SETS as u64 * (rows.down_bytes() + NBR * 8 + 12 + 1) as u64
    }

    /// A buffer of [`GpuTransit::SETS`] sets of `capacity` slots on `device`.
    pub fn new(device: i32, capacity: u64) -> Result<Self, KernelError> {
        Self::new_rows(device, capacity, TransitRows::default())
    }

    /// [`GpuTransit::new`] for the rows `rows`.
    pub fn new_rows(device: i32, capacity: u64, rows: TransitRows) -> Result<Self, KernelError> {
        let lay = HostLayout::new(capacity as usize, rows);
        let mut sets = Vec::with_capacity(Self::SETS);
        for _ in 0..Self::SETS {
            sets.push(GpuSet::new(device, capacity, &lay, rows)?);
        }
        Ok(GpuTransit {
            device,
            cap: capacity,
            rows,
            lay,
            sets,
        })
    }

    fn set(&mut self, at: usize, idle: bool, who: &str) -> Result<&mut GpuSet, KernelError> {
        let n = self.sets.len();
        let set = self.sets.get_mut(at).ok_or_else(|| KernelError::invalid(format!("{who}: set {at} of {n}")))?;
        if idle && set.pending.is_some() {
            return Err(KernelError::invalid(format!("{who}: set {at} still runs a chunk (finish it first)")));
        }
        Ok(set)
    }
}

impl TransitExec for GpuTransit {
    fn capacity(&self) -> u64 {
        self.cap
    }

    fn depth(&self) -> usize {
        self.sets.len()
    }

    fn rows(&self) -> TransitRows {
        self.rows
    }

    fn stage(&mut self, at: usize, bytes: usize) -> Result<&mut [u8], KernelError> {
        let rows = self.lay.nbr;
        let set = self.set(at, true, "GpuTransit::stage")?;
        if bytes > rows {
            return Err(KernelError::invalid(format!("GpuTransit::stage: {bytes} bytes, {rows} page-locked for rows")));
        }
        // SAFETY: the rows of the set's page-locked memory; no copy of its stream is queued.
        Ok(unsafe { std::slice::from_raw_parts_mut(set.host, bytes) })
    }

    fn launch(&mut self, at: usize, chunk: &Chunk, prm: &[CompParams; 2]) -> Result<(), KernelError> {
        let who = "GpuTransit::launch";
        let n = check_chunk(chunk, self.cap, who)?;
        let (lay, device, kind) = (self.lay, self.device, self.rows);
        let set = self.set(at, true, who)?;
        // the tables into the page-locked memory (no copy of the stream is queued)
        {
            // SAFETY: the set's page-locked memory of `lay.bytes` bytes.
            let host = unsafe { std::slice::from_raw_parts_mut(set.host, lay.bytes) };
            host[lay.nbr..lay.nbr + n * NBR * 8].copy_from_slice(bytes_of(&chunk.nbr));
            host[lay.origin..lay.origin + n * 12].copy_from_slice(bytes_of(&chunk.origin));
            host[lay.role..lay.role + n].copy_from_slice(&chunk_roles(chunk));
        }
        // in: tables, cleared counters, rows
        set.copy(set.nbr.ptr(), lay.nbr, n * NBR * 8, true)?;
        set.copy(set.origin.ptr(), lay.origin, n * 12, true)?;
        set.copy(set.f.role.ptr(), lay.role, n, true)?;
        set.copy(set.f.counter.ptr(), lay.zero, 8, true)?;
        set.copy(set.f.range.ptr(), lay.zero, 4, true)?;
        let bufs = set.row_bufs(kind)?;
        let o = offsets(kind, n);
        for (k, &rb) in kind.row_bytes().iter().enumerate().take(kind.up()) {
            set.copy(bufs[k], o[k], n * rb, true)?;
        }
        // the two sub-steps
        let mut raw = set.f.raw();
        raw.nbr = set.nbr.ptr() as *const i64;
        raw.origin = set.origin.ptr() as *const i32;
        for (parity, p) in [(0i32, &prm[0]), (1, &prm[1])] {
            for (pass, arg) in WINDOW_PASSES {
                // SAFETY: device fields of `cap` slots with their own tables on this device; the
                // pass is queued on the set's stream after the copies in.
                check(unsafe { cffi::lbm_pool_gpu_comp_pass_range(device, set.stream, &raw, pass, arg, parity, 0, n as u64, p, set.f.counter.ptr() as *mut u64) })?;
            }
        }
        // out: the owned patches' rows, the counters
        let no = chunk.n_owned;
        let o = offsets(kind, no);
        for (k, &rb) in kind.row_bytes().iter().enumerate() {
            set.copy(bufs[k], o[k], no * rb, false)?;
        }
        set.copy(set.f.counter.ptr(), lay.counter, 8, false)?;
        set.copy(set.f.range.ptr(), lay.range, 4, false)?;
        set.pending = Some(no);
        Ok(())
    }

    fn finish(&mut self, at: usize) -> Result<(&[u8], u32), KernelError> {
        let who = "GpuTransit::finish";
        let (lay, kind) = (self.lay, self.rows);
        let set = self.set(at, false, who)?;
        let no = set.pending.take().ok_or_else(|| KernelError::invalid(format!("{who}: set {at} runs no chunk")))?;
        // SAFETY: the set's stream.
        check(unsafe { cffi::lbm_pool_gpu_stream_sync(set.device, set.stream) })?;
        // SAFETY: the set's page-locked memory; the copies into it are done.
        let host = unsafe { std::slice::from_raw_parts(set.host as *const u8, lay.bytes) };
        let count = u64::from_ne_bytes(host[lay.counter..lay.counter + 8].try_into().expect("8 bytes"));
        if count >= 1 << 40 {
            return Err(KernelError::invalid(format!("{who}: {} elements read or wrote outside the fields", count >> 40)));
        }
        let range = u32::from_ne_bytes(host[lay.range..lay.range + 4].try_into().expect("4 bytes"));
        Ok((&host[..offsets(kind, no)[kind.down()]], range))
    }
}
// ==================== async load movement: end

// ==================== one window

/// What the home's thread hands the buffer's thread at the start of a window.
pub(crate) struct WindowJob {
    /// The home's rows of [`DOWN_ROWS`].
    pub access: RowsAccess,
    /// The parameters of the two sub-steps.
    pub prm: [CompParams; 2],
}

/// The rows [`UP_ROWS`] of the plan's snapshot slots into the places that keep them (the
/// home's thread, before the passes of the window).
///
/// # Safety
/// As [`RowsAccess::copy`]: the fields of the plan, and no thread uses them meanwhile.
pub(crate) unsafe fn snapshot(access: &RowsAccess, plan: &TransitPlan, threads: usize) -> Result<(), KernelError> {
    for k in 0..plan.rows.up() {
        // SAFETY: the caller's; free slots are no patch's slots.
        unsafe { access.copy(k, &plan.snapshot, &plan.kept_at, row_split(threads))? };
    }
    Ok(())
}

/// The held results from the places where they waited into their patches' slots (the home's
/// thread, after the passes of the window).
///
/// # Safety
/// As [`snapshot`].
pub(crate) unsafe fn commit(access: &RowsAccess, plan: &TransitPlan, threads: usize) -> Result<(), KernelError> {
    for k in 0..plan.rows.down() {
        // SAFETY: the caller's.
        unsafe { access.copy(k, &plan.held_at, &plan.held, row_split(threads))? };
    }
    Ok(())
}

/// One window of the buffer's thread: every chunk loaded (its rows from the home's slots, or
/// from the free slots that keep them where the home's passes change them), stepped twice and
/// unloaded; the results go straight back into the patches' slots, or into free slots where
/// the home or a later chunk still needs the old rows. Returns the range record of the passes.
///
/// The chunks go through the buffer's sets in turn (C-D69): chunk `i` runs in set `i % depth`,
/// and while it runs this thread puts back the rows of the chunk before it and packs those of
/// the chunk `depth` after that one. The rows a chunk reads are never those an earlier chunk
/// writes (a patch that a later chunk takes into its ring keeps its result in a free slot to
/// the end of the window, [`TransitPlan::held`]), and every chunk is packed before any later
/// chunk puts its rows back, as in the order of one set: the bits are those of one chunk after
/// the other.
///
/// # Safety
/// The home's thread runs only the passes of the window meanwhile, with the plan's window
/// roles: it does not touch the slots [`TransitPlan::away`] or a free slot, and of the others
/// this thread reads only the kept rows. The fields of the access are alive and keep their
/// size, and their free slots are those of the plan (no derive since).
pub(crate) unsafe fn window_work(
    exec: &mut dyn TransitExec,
    plan: &TransitPlan,
    job: &mut WindowJob,
    threads: usize,
    times: &mut TransitTimes,
) -> Result<u32, KernelError> {
    let who = "transit::window_work";
    let kind = plan.rows;
    if !plan.chunks.is_empty() && (exec.rows() != kind || job.access.kind() != kind) {
        return Err(KernelError::invalid(format!(
            "{who}: a plan of the rows {kind:?}, a buffer of {:?} and rows of {:?}",
            exec.rows(),
            job.access.kind()
        )));
    }
    for c in &plan.chunks {
        if c.src.len() != c.n() || c.dst.len() != c.n_owned {
            return Err(KernelError::invalid(format!(
                "{who}: a chunk of {} patches ({} owned) with {} sources and {} places for results",
                c.n(),
                c.n_owned,
                c.src.len(),
                c.dst.len()
            )));
        }
    }
    let split = row_split(threads);
    let depth = exec.depth().max(1);
    let chunks = &plan.chunks;
    let mut range = 0u32;
    times.windows += 1;
    for (i, chunk) in chunks.iter().enumerate().take(depth) {
        // SAFETY: the caller's.
        unsafe { start_chunk(exec, i % depth, chunk, job, split, times)? };
    }
    for (i, chunk) in chunks.iter().enumerate() {
        let at = i % depth;
        let no = chunk.n_owned;
        let t0 = Instant::now();
        let (rows, r) = exec.finish(at)?;
        range |= r;
        let t1 = Instant::now();
        // SAFETY: the caller's: slots that are away and that no later chunk reads, or free
        // slots.
        unsafe { job.access.scatter_packed(kind.down(), &chunk.dst, rows, split)? };
        let t2 = Instant::now();
        times.moved += no as u64;
        times.bytes_down += (no * kind.down_bytes()) as u64;
        times.compute += (t1 - t0).as_secs_f64();
        times.back += (t2 - t1).as_secs_f64();
        if let Some(next) = chunks.get(i + depth) {
            // SAFETY: the caller's.
            unsafe { start_chunk(exec, at, next, job, split, times)? };
        }
    }
    Ok(range)
}

/// The rows of `chunk` packed into set `at` of the buffer and the chunk launched there.
///
/// # Safety
/// As [`window_work`].
unsafe fn start_chunk(
    exec: &mut dyn TransitExec,
    at: usize,
    chunk: &Chunk,
    job: &WindowJob,
    split: Split,
    times: &mut TransitTimes,
) -> Result<(), KernelError> {
    let n = chunk.n();
    let kind = exec.rows();
    let t0 = Instant::now();
    {
        let stage = exec.stage(at, n * kind.up_bytes())?;
        // SAFETY: the caller's: rows of slots the home's passes skip, or kept rows.
        unsafe { job.access.gather_packed(kind.up(), &chunk.src, stage, split)? };
    }
    let t1 = Instant::now();
    exec.launch(at, chunk, &job.prm)?;
    let t2 = Instant::now();
    times.loaded += n as u64;
    times.bytes_up += (n * kind.up_bytes()) as u64;
    times.fill += (t1 - t0).as_secs_f64();
    times.load += (t2 - t1).as_secs_f64();
    Ok(())
}
