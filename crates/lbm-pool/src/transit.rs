//! Load movement (`docs/spec/amr_pool.md` 14.40): patches of a level leave the device that owns
//! them (their home) for a window, are computed in a buffer of another device (the transit
//! buffer) and come back. A window of the finest level is the two sub-steps between two steps of
//! the level above, a window of another level one step of it (`docs/spec/load_queue.md` Q-D7).
//! The home keeps every patch in its own slots; only the rows of the patches of one chunk are
//! in the buffer at a time.
//!
//! A chunk is loaded with one patch of neighbours around it (its ring). Two sub-steps on a
//! ring of four cells give the bits of the home's own step without any exchange: the passes
//! compute a ring cell only as deep as its inputs are valid (`pool_comp_step.h`, the role
//! `LBM_POOL_SLOT_RING`). At home the moved patches next to patches that stay are that ring
//! for the home's own cells, the others are skipped (`LBM_POOL_SLOT_AWAY`).
//!
//! A patch at the edge of its level moves too (`docs/spec/load_queue.md` Q-D2): its ghosts are
//! loaded with it, and the fine refluxing passes of the interface patches around it run in the
//! buffer. The sums of one interface patch are made by one chunk as a whole, which computes
//! every real patch they read; the patches of other chunks among these are computed twice. In a
//! window of one step the rows of ghosts and covered patches come back too, each made whole by
//! one chunk in the same way, and the coarse refluxing pass of the moved interface patches runs in
//! the buffer (Q-D7).
//!
//! * [`plan`]: which patches move, in which chunks, and where each row comes from and goes;
//! * [`TransitExec`]: the buffer, on a CPU ([`CpuTransit`]) or a GPU ([`GpuTransit`]);
//! * [`RowsAccess`]: the home's rows for the thread that loads and unloads the buffer;
//! * [`crate::comp_devices::step_transit`]: the step with windows.

use std::ffi::c_void;
use std::time::Instant;

use lbm_kernels::comp::CompParams;
use lbm_kernels::pool_comp_step_ffi as cffi;
pub use lbm_kernels::pool_comp_step_ffi::LbmPoolMovedIface as MovedIface;
use lbm_kernels::pool_step_ffi::{
    LBM_POOL_SLOT_AWAY, LBM_POOL_SLOT_COVERED, LBM_POOL_SLOT_COVERED_RING, LBM_POOL_SLOT_GHOST, LBM_POOL_SLOT_REAL, LBM_POOL_SLOT_RING,
};
use lbm_kernels::{KernelError, check};

use crate::comp_step::{CELLS, CompMultiStep, CompRows, CompStepExec, CompStepFields, GpuCompStepFields, M_ROWS};
use crate::devbuf::DeviceBuf;
use crate::multi::{DevRows, HostRows};
use crate::split::{Shared, Split, run};
use crate::step::Reflux;
use crate::tree::{List, Pool, Table};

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
    /// The windows of every level.
    pub levels: Vec<LevelTimes>,
}

/// The windows of one level in [`TransitTimes`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LevelTimes {
    pub windows: u64,
    /// Patches computed in the buffer and patches loaded, summed over the windows.
    pub moved: u64,
    pub loaded: u64,
    /// The home's thread: [`TransitTimes::open`] and [`TransitTimes::wait`] of these windows.
    pub open: f64,
    pub wait: f64,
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
        levels: Vec::new(),
    };

    pub(crate) fn level(&mut self, l: usize, o: &LevelTimes) {
        if self.levels.len() <= l {
            self.levels.resize(l + 1, LevelTimes::default());
        }
        let t = &mut self.levels[l];
        t.windows += o.windows;
        t.moved += o.moved;
        t.loaded += o.loaded;
        t.open += o.open;
        t.wait += o.wait;
    }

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
        for (l, t) in o.levels.iter().enumerate() {
            self.level(l, t);
        }
    }
}

// ==================== window roles

/// What a window of load movement changes in the passes of the home, for the windows of one
/// level.
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowRoles<'a> {
    /// The level whose patches move.
    pub level: usize,
    /// Moved patches next to a patch that stays: `LBM_POOL_SLOT_RING`.
    pub ring: &'a [u64],
    /// The other moved patches: `LBM_POOL_SLOT_AWAY`.
    pub away: &'a [u64],
    /// Ghost and covered patches no patch that stays reads: `LBM_POOL_SLOT_AWAY`.
    pub idle: &'a [u64],
    /// The interface patches of the pair of levels `level - 1` and `level` (entries of the
    /// home's span of `List::Reflux`, each once) whose fine refluxing passes the buffer runs.
    pub fine: &'a [u64],
    /// Those of the pair `level` and `level + 1` whose coarse refluxing pass the buffer runs
    /// (`docs/spec/load_queue.md` Q-D7).
    pub coarse: &'a [u64],
}

impl WindowRoles<'_> {
    /// `role` with the window's roles; None when no slot has one. Every slot must be listed
    /// once, of a real patch in `ring` and `away`, of a ghost or covered patch in `idle`.
    pub(crate) fn slot_roles(&self, role: &[u8], who: &str) -> Result<Option<Vec<u8>>, KernelError> {
        if self.ring.is_empty() && self.away.is_empty() && self.idle.is_empty() {
            return Ok(None);
        }
        let mut w = role.to_vec();
        for (list, was, v) in [
            (self.ring, &[LBM_POOL_SLOT_REAL][..], LBM_POOL_SLOT_RING),
            (self.away, &[LBM_POOL_SLOT_REAL][..], LBM_POOL_SLOT_AWAY),
            (self.idle, &[LBM_POOL_SLOT_GHOST, LBM_POOL_SLOT_COVERED][..], LBM_POOL_SLOT_AWAY),
        ] {
            for &s in list {
                match w.get_mut(s as usize) {
                    Some(r) if was.contains(r) => *r = v,
                    Some(r) => {
                        return Err(KernelError::invalid(format!(
                            "{who}: slot {s} has role {}, not one of {was:?} (a slot of a window is listed once)",
                            *r
                        )));
                    }
                    None => return Err(KernelError::invalid(format!("{who}: slot {s} outside {} slots", role.len()))),
                }
            }
        }
        Ok(Some(w))
    }

    /// The interface patches whose fine passes and those whose coarse passes stay at home, when
    /// pair `k` has `n_of(k)` of them; None when that is all of them.
    #[allow(clippy::type_complexity)]
    pub(crate) fn ifaces_kept(&self, n_of: impl Fn(usize) -> u64, who: &str) -> Result<(Option<Vec<u64>>, Option<Vec<u64>>), KernelError> {
        let kept = |gone: &[u64], pair: usize| -> Result<Option<Vec<u64>>, KernelError> {
            if gone.is_empty() {
                return Ok(None);
            }
            let n = n_of(pair);
            let mut away = vec![false; n as usize];
            for &i in gone {
                match away.get_mut(i as usize) {
                    Some(g) if !*g => *g = true,
                    _ => return Err(KernelError::invalid(format!("{who}: interface patch {i} twice or outside the {n} of pair {pair}"))),
                }
            }
            Ok(Some((0..n).filter(|&i| !away[i as usize]).collect()))
        };
        Ok((kept(self.fine, self.level.saturating_sub(1))?, kept(self.coarse, self.level)?))
    }
}

/// The bytes of the rows of [`CompStepExec::comp_iface_access`]: mass and momentum, energy of
/// the coarse or of the fine refluxing passes of one interface patch.
pub const ACC_BYTES: [usize; 2] = [4 * CELLS * 8, CELLS * 8];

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
    ///
    /// The memory serves the plans of several levels, one after the other: `kept` and `held` are
    /// the rows of the plan in use, its kept ones first.
    pub(crate) fn with_side(mut self, side: Option<&SideRows>, kept: u64, held: u64) -> Result<Self, KernelError> {
        let who = "RowsAccess::with_side";
        if kept + held == 0 {
            return Ok(self);
        }
        let Some(s) = side.filter(|s| held <= s.held && kept + held <= s.kept + s.held) else {
            return Err(KernelError::invalid(format!("{who}: no memory for {kept} kept rows and {held} held results")));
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
            kept,
            rows: kept + held,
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

/// What [`plan`] needs of the home: the patches of one level it owns and the interface patches
/// around them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransitInputs {
    /// The slots of the patches, each part in the order of the patch list (Morton order): the
    /// real ones (`n_real`), the ghosts (`n_ghost`), then the covered ones.
    pub slots: Vec<u64>,
    pub n_real: usize,
    pub n_ghost: usize,
    /// Their kernel neighbour rows, `[n][27]` slots (-1: none).
    pub nbr: Vec<i64>,
    /// Their slot origins, `[n][3]`.
    pub origin: Vec<i32>,
    /// The patch has no bit of the wall mask, every cell is fluid, and no stage of a hook
    /// touches it ([`TransitInputs::not_plain`]).
    pub plain: Vec<bool>,
    /// The interface patches of the level above whose refluxing passes the home runs, in the
    /// order of its accumulators, with the slots of their ghost children at home. Empty without
    /// refluxing.
    pub ifaces: Vec<MovedIface>,
    /// The interface patches of this level, those next to a covered one, in the order of the
    /// home's accumulators of the pair with the level below: their places in `slots`. Empty
    /// without refluxing.
    pub coarse: Vec<u32>,
    /// Steps of the level in one window: two for the finest level below another one, one for the
    /// others (`docs/spec/load_queue.md` Q-D7).
    pub steps: usize,
    /// The slots of the home's fields that hold no patch, in ascending order: where rows wait
    /// during a window (14.40.7).
    pub free: Vec<u64>,
    /// The home steps with the Spalart-Allmaras model: its rows move too
    /// (`docs/spec/turbulence.md` 9.6).
    pub sa: bool,
}

impl TransitInputs {
    /// Marks the patches in `slots` (those a hook's stages touch, `CompDeviceHook::touched`).
    pub fn not_plain(&mut self, slots: &[u64]) {
        if slots.is_empty() {
            return;
        }
        let touched: std::collections::HashSet<u64> = slots.iter().copied().collect();
        for (p, s) in self.plain.iter_mut().zip(&self.slots) {
            *p &= !touched.contains(s);
        }
    }
}

/// The inputs of [`plan`] for level `l` of a device, after its queued passes.
pub fn inputs<E: CompStepExec>(ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, l: usize) -> Result<TransitInputs, KernelError> {
    let who = "transit::inputs";
    let Some(own) = ms.own_ranges().get(l) else {
        return Err(KernelError::invalid(format!("{who}: no level {l}")));
    };
    let finer = l + 1 < ms.own_ranges().len();
    let steps = if l > 0 && !finer { 2 } else { 1 };
    let [b, e] = own[0];
    if e <= b {
        return Ok(TransitInputs {
            steps,
            sa: ms.sa(),
            ..TransitInputs::default()
        });
    }
    let mut slots = ex.get_list(List::PatchSlots, b, e - b)?;
    let n_real = slots.len();
    let [gb, ge] = own[1];
    if ge > gb {
        slots.extend(ex.get_list(List::PatchSlots, gb, ge - gb)?);
    }
    let n_ghost = slots.len() - n_real;
    let [cb, ce] = own[2];
    if ce > cb {
        slots.extend(ex.get_list(List::PatchSlots, cb, ce - cb)?);
    }
    let rows = SlotTable::nbr(ex, &slots)?;
    let mut nbr = Vec::with_capacity(slots.len() * NBR);
    for &s in &slots {
        nbr.extend_from_slice(rows.row(s));
    }
    drop(rows);
    let origins = SlotTable::origin(ex, &slots)?;
    let mut origin = Vec::with_capacity(slots.len() * 3);
    for &s in &slots {
        origin.extend_from_slice(origins.row(s));
    }
    drop(origins);
    let mask = ex.comp_mask(f)?;
    let flags = ex.comp_gather(f, &[CompRows::Flags], &slots)?;
    let plain = slots
        .iter()
        .enumerate()
        .map(|(i, &s)| mask.get(s as usize).is_none_or(|&w| w == 0) && flags[i * CELLS..(i + 1) * CELLS].iter().all(|&x| x == 0))
        .collect();
    let reflux = ms.reflux() != Reflux::Off;
    let ifaces = if l > 0 && reflux { iface_inputs(ex, f, ms, l)? } else { Vec::new() };
    let coarse = if finer && reflux { iface_places(ex, ms, l)? } else { Vec::new() };
    let free = ex.comp_free_slots(f)?;
    Ok(TransitInputs {
        slots,
        n_real,
        n_ghost,
        nbr,
        origin,
        plain,
        ifaces,
        coarse,
        steps,
        free,
        sa: ms.sa(),
    })
}

/// The interface patches of the levels `k` and `k + 1` whose refluxing passes the device runs, in
/// the order of its accumulators: their places among its real patches of level `k`.
fn iface_places<E: CompStepExec>(ex: &mut E, ms: &CompMultiStep, k: usize) -> Result<Vec<u32>, KernelError> {
    let (at, n) = ms.iface_span(k);
    if n == 0 {
        return Ok(Vec::new());
    }
    // the list is a part of the device's real patches of the level, in order
    let nodes = ex.get_list(List::Reflux, at, n)?;
    let [b, e] = ms.own_ranges()[k][0];
    let patches = ex.get_list(List::Patches, b, e - b)?;
    let mut out = Vec::with_capacity(nodes.len());
    let mut i = 0;
    for &node in &nodes {
        while i < patches.len() && patches[i] != node {
            i += 1;
        }
        if i == patches.len() {
            return Err(KernelError::invalid(format!(
                "transit::iface_places: interface node {node} is no patch of level {k} this device holds"
            )));
        }
        out.push(i as u32);
    }
    Ok(out)
}

/// Rows of `W` values of a table by slot, for a range of slots.
struct SlotTable<T, const W: usize> {
    first: u64,
    rows: Vec<T>,
}

impl<T, const W: usize> SlotTable<T, W> {
    fn row(&self, s: u64) -> &[T] {
        let at = (s - self.first) as usize * W;
        &self.rows[at..at + W]
    }
}

impl SlotTable<i64, NBR> {
    /// The kernel neighbour rows of the slot range the slots lie in.
    fn nbr<E: CompStepExec>(ex: &mut E, slots: &[u64]) -> Result<Self, KernelError> {
        let (lo, hi) = span(slots);
        Ok(SlotTable {
            first: lo,
            rows: ex.get_table(Table::Nbr, lo * NBR as u64, (hi - lo) * NBR as u64)?,
        })
    }
}

impl SlotTable<i32, 3> {
    /// The slot origins of the slot range the slots lie in (int32 triples, two values to a
    /// table entry).
    fn origin<E: CompStepExec>(ex: &mut E, slots: &[u64]) -> Result<Self, KernelError> {
        let (lo, hi) = span(slots);
        let (e0, e1) = (lo * 3 / 2, (hi * 3).div_ceil(2));
        let mut rows = crate::tree::origins_of(&ex.get_table(Table::Origin, e0, e1 - e0)?);
        rows.drain(..(lo * 3 - e0 * 2) as usize);
        Ok(SlotTable { first: lo, rows })
    }
}

/// The range `[lo, hi)` the slots lie in.
fn span(slots: &[u64]) -> (u64, u64) {
    match (slots.iter().min(), slots.iter().max()) {
        (Some(&lo), Some(&hi)) => (lo, hi + 1),
        _ => (0, 0),
    }
}

/// Per kernel neighbour entry: the cells of a patch with a cell of that neighbour patch among
/// their 26 neighbours, bit c for cell c.
fn near_cells() -> [u64; NBR] {
    let mut near = [0u64; NBR];
    for c in 0..CELLS as i32 {
        let (x, y, z) = (c & 3, (c >> 2) & 3, c >> 4);
        for d in 0..NBR as i32 {
            let to = [x + d % 3 - 1, y + (d / 3) % 3 - 1, z + d / 9 - 1].map(|v| v.div_euclid(4) + 1);
            near[(to[0] + 3 * to[1] + 9 * to[2]) as usize] |= 1u64 << c;
        }
    }
    near
}

/// The kernel neighbour entries of the patches across the faces -x, +x, -y, +y, -z, +z.
const FACE: [usize; 6] = [12, 14, 10, 16, 4, 22];

/// The interface patches of the levels `l - 1` and `l` whose refluxing passes the device runs
/// ([`TransitInputs::ifaces`]).
fn iface_inputs<E: CompStepExec>(ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, l: usize) -> Result<Vec<MovedIface>, KernelError> {
    let who = "transit::iface_inputs";
    if ms.iface_span(l - 1).1 == 0 {
        return Ok(Vec::new());
    }
    let cap = ex.capacity(Pool::Slots)?;
    // their slots
    let places = iface_places(ex, ms, l - 1)?;
    let [b, e] = ms.own_ranges()[l - 1][0];
    let patch_slots = ex.get_list(List::PatchSlots, b, e - b)?;
    let mut slots = Vec::with_capacity(places.len());
    for &i in &places {
        match patch_slots.get(i as usize) {
            Some(&s) if s < cap => slots.push(s),
            _ => return Err(KernelError::invalid(format!("{who}: interface patch {i} of level {} has no slot", l - 1))),
        }
    }
    drop(patch_slots);
    // the covered patches of that level, of every device: those that have a slot here
    let r = ms.derived().ranges[l - 1];
    let mut covered = vec![false; cap as usize];
    for s in ex.get_list(List::PatchSlots, r[2], r[3] - r[2])? {
        if let Some(c) = covered.get_mut(s as usize) {
            *c = true;
        }
    }
    // the ghost children, by the place of their parent
    let none = MovedIface {
        kids: [-1; 8],
        ..MovedIface::default()
    };
    let mut out = vec![none; slots.len()];
    let origins = SlotTable::<i32, 3>::origin(ex, &slots)?;
    let place = |t: &SlotTable<i32, 3>, s: u64| -> [i32; 3] { std::array::from_fn(|a| t.row(s)[a]) };
    let by_origin: std::collections::HashMap<[i32; 3], usize> = slots.iter().enumerate().map(|(i, &s)| (place(&origins, s), i)).collect();
    if by_origin.len() != slots.len() {
        return Err(KernelError::invalid(format!("{who}: two interface patches at one place")));
    }
    let g = ms.derived().ranges[l];
    let ghosts: Vec<u64> = ex.get_list(List::PatchSlots, g[1], g[2] - g[1])?.into_iter().filter(|&s| s < cap).collect();
    if !ghosts.is_empty() {
        let origins = SlotTable::<i32, 3>::origin(ex, &ghosts)?;
        for &s in &ghosts {
            let o = place(&origins, s);
            if let Some(&i) = by_origin.get(&o.map(|x| x >> 1)) {
                out[i].kids[((o[0] & 1) + 2 * (o[1] & 1) + 4 * (o[2] & 1)) as usize] = s as i64;
            }
        }
    }
    // what the passes read of the coarse level: the cells near covered ones and the faces
    // between a fluid cell and a fluid covered one
    let rows = SlotTable::<i64, NBR>::nbr(ex, &slots)?;
    let is_covered = |s: i64| s >= 0 && covered.get(s as usize).copied().unwrap_or(false);
    let mut read: Vec<u64> = slots.clone();
    for &s in &slots {
        read.extend(FACE.iter().map(|&k| rows.row(s)[k]).filter(|&p| is_covered(p)).map(|p| p as u64));
    }
    read.sort_unstable();
    read.dedup();
    let flags = ex.comp_gather(f, &[CompRows::Flags], &read)?;
    let fluid = |s: u64| -> Result<u64, KernelError> {
        let p = read
            .binary_search(&s)
            .map_err(|_| KernelError::invalid(format!("{who}: no flags of slot {s}")))?;
        Ok((0..CELLS).filter(|&c| flags[p * CELLS + c] == 0).fold(0, |m, c| m | (1u64 << c)))
    };
    let near = near_cells();
    for (it, &s) in out.iter_mut().zip(&slots) {
        let row = rows.row(s);
        for k in (0..NBR).filter(|&k| k != NBR / 2 && is_covered(row[k])) {
            it.near_covered |= near[k];
        }
        let own = fluid(s)?;
        for (face, &k) in FACE.iter().enumerate() {
            if !is_covered(row[k]) {
                continue;
            }
            let there = fluid(row[k] as u64)?;
            let step = [1usize, 4, 16][face / 2];
            for c in (0..CELLS).filter(|&c| (own >> c) & 1 == 1) {
                // the cell across the face lies at the other end of the axis in its patch
                let across = match (face % 2 == 1, (c / step) % 4) {
                    (true, 3) => c - 3 * step,
                    (false, 0) => c + 3 * step,
                    _ => continue,
                };
                it.face_covered[face] |= ((there >> across) & 1) << c;
            }
        }
    }
    Ok(out)
}

/// One load of the transit buffer: patches whose steps it computes (owned), and the patches
/// around them (the ring, the covered ones and the ghosts).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Chunk {
    /// The home's slots of the chunk's patches, in the order of the buffer's slots: the patches
    /// whose results go back at once (`n_direct`), those whose results wait for the end of the
    /// window (up to `n_owned`), the real patches computed for the results of others only, whose
    /// own results are dropped (up to `n_calc`), the ring (up to `n_real`), then the covered
    /// patches and the ghosts.
    pub slots: Vec<u64>,
    pub n_direct: usize,
    pub n_owned: usize,
    pub n_calc: usize,
    pub n_real: usize,
    /// The real patches among the first `n_owned`; the others are ghosts and covered patches
    /// (a window of one step, `docs/spec/load_queue.md` Q-D7).
    pub n_moved: usize,
    /// The roles of the buffer's slots (`LBM_POOL_SLOT_*`).
    pub roles: Vec<u8>,
    /// Where each patch's rows come from at the load: its slot, or the place that keeps its
    /// rows of the start of the window (a free slot of the home, or a side row: [`SIDE`]).
    pub src: Vec<u64>,
    /// Where the results of the first `n_owned` patches go: their slots (the first `n_direct`),
    /// or the places where they wait for the end of the window (free slots of the home, or side
    /// rows).
    pub dst: Vec<u64>,
    /// The kernel neighbour rows in the buffer, `[n][27]` (-1: not loaded).
    pub nbr: Vec<i64>,
    /// The slot origins, `[n][3]`.
    pub origin: Vec<i32>,
    /// The interface patches whose fine refluxing passes run in the buffer, with the buffer's
    /// slots of their ghost children, and the rows of [`CompStepExec::comp_iface_access`] that
    /// take their sums.
    pub ifaces: Vec<MovedIface>,
    pub acc_rows: Vec<u64>,
    /// The buffer's slots of the moved interface patches of the pair with the level below, whose
    /// coarse refluxing pass runs in the buffer, and the rows that take their sums.
    pub coarse: Vec<i64>,
    pub coarse_rows: Vec<u64>,
}

impl Chunk {
    /// Patches loaded: owned, computed twice, ring, covered and ghosts.
    pub fn n(&self) -> usize {
        self.slots.len()
    }
}

/// The interface patches one set of a transit buffer of `capacity` slots takes, those of the
/// pair with the level above and those of the pair with the level below together.
pub fn iface_capacity(capacity: u64) -> u64 {
    capacity / 2
}

/// The load movement of one home for the windows of one level of one patch list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransitPlan {
    /// The level whose patches move.
    pub level: usize,
    /// Steps of the level in one window ([`TransitInputs::steps`]).
    pub steps: usize,
    /// The rows that move.
    pub rows: TransitRows,
    pub chunks: Vec<Chunk>,
    /// The home's slots that are `LBM_POOL_SLOT_RING` in a window: moved patches next to a
    /// patch that stays.
    pub ring: Vec<u64>,
    /// The home's slots that are `LBM_POOL_SLOT_AWAY` in a window: the other moved patches.
    pub away: Vec<u64>,
    /// The home's ghosts and covered patches that are `LBM_POOL_SLOT_AWAY` in a window: no patch
    /// that stays reads them.
    pub ghosts: Vec<u64>,
    /// The interface patches of the pair with the level above whose fine refluxing passes the
    /// buffer runs (entries of the home's span of `List::Reflux`).
    pub ifaces: Vec<u64>,
    /// Those of the pair with the level below whose coarse refluxing pass the buffer runs.
    pub coarse: Vec<u64>,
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
    /// Real patches computed in the buffer in every window.
    pub fn moved(&self) -> u64 {
        self.chunks.iter().map(|c| c.n_moved as u64).sum()
    }

    /// Ghosts and covered patches whose rows come back from the buffer in every window.
    pub fn back(&self) -> u64 {
        self.chunks.iter().map(|c| (c.n_owned - c.n_moved) as u64).sum()
    }

    /// Patches computed in the buffer in every window whose results are dropped: for the sums
    /// of an interface patch, or the rows of a ghost or covered patch, next to which another
    /// chunk or the home has patches too.
    pub fn twice(&self) -> u64 {
        self.chunks.iter().map(|c| (c.n_calc - c.n_owned) as u64).sum()
    }

    /// What the windows change in the passes of the home.
    pub fn roles(&self) -> WindowRoles<'_> {
        WindowRoles {
            level: self.level,
            ring: &self.ring,
            away: &self.away,
            idle: &self.ghosts,
            fine: &self.ifaces,
            coarse: &self.coarse,
        }
    }

    /// Patches loaded in every window (owned, computed twice, rings, covered and ghosts).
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

/// Real patches that one chunk computes together, because what it gives back needs all of them:
/// the sums of an interface patch of the level above (the real patches next to its ghost
/// children), in a window of one step with the rows of these ghosts, or the rows of a covered
/// patch (the real patches next to it).
struct Group {
    members: Vec<u32>,
    /// The ghosts or the covered patch whose rows come back.
    back: Vec<u32>,
}

/// The patches that move and their chunks, before the rows are laid out.
struct Cut {
    /// The chunk of every patch that moves, and of every ghost or covered patch whose rows come
    /// back (`NONE`: it stays).
    chunk_of: Vec<u32>,
    /// The last chunk that loads the patch, for whatever reason (`NONE`: none).
    stamp: Vec<u32>,
    /// Per chunk, the patches it moves, the ghosts and covered patches it gives back, and all it
    /// loads.
    owned: Vec<Vec<usize>>,
    back: Vec<Vec<usize>>,
    loads: Vec<Vec<usize>>,
    /// The chunk of every group (`NONE`: the home computes its members).
    group_of: Vec<u32>,
    /// Patches with results of the buffer next to a patch that stays: the home computes on them
    /// too (of the moved patches its ring).
    border: Vec<bool>,
    /// Ghosts and covered patches next to no patch that stays: the home's passes skip them.
    idle: Vec<bool>,
    n_real: usize,
}

impl Cut {
    /// The home's passes change the border and the patches that stay, the ghosts and covered
    /// patches next to them too: their rows of the start of the window are kept when a chunk
    /// loads them.
    fn kept(&self, i: usize) -> bool {
        if i < self.n_real && self.chunk_of[i] != NONE { self.border[i] } else { self.stamp[i] != NONE && !self.idle[i] }
    }

    /// Results wait when the home still computes on the patch (border), or when a later chunk
    /// loads its rows of the start of the window.
    fn held(&self, i: usize) -> bool {
        self.chunk_of[i] != NONE && (self.border[i] || self.stamp[i] > self.chunk_of[i])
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
/// A patch is whole when it and its 26 neighbours are patches of the level that the home owns
/// (the neighbours real, ghost or covered), without a bit of the wall mask, with fluid cells
/// only and touched by no stage of a hook (the open boundaries' bands): then nothing but the passes of the level touches the cells within four cells of it
/// during a window (14.40), and a buffer can compute it. A neighbour may be there twice, or be
/// the patch itself (a periodic span of one or two patches). A whole patch may move when it is
/// not barred and every [`Group`] it is in is one the buffer can take: the home owns the ghosts
/// and covered patches of the group, and all its members are whole (`docs/spec/load_queue.md`
/// Q-D2, Q-D7). The patches are taken in Morton order; the results do not depend on which are
/// taken.
///
/// A group goes to the first chunk that takes a patch of it. That chunk computes all the real
/// patches of the group: the sums of an interface patch are made in one place in one order, so
/// they are those of the home, and the cells of a ghost or covered patch that the passes of the
/// level compute are all computed there.
///
/// In a window of one step the home takes back the rows of ghosts and covered patches too: the
/// ghosts are filled for two steps, and after a step that starts at parity 0 the populations
/// that enter a real patch lie in the rows of the patch they come from, which the restriction
/// does not write (Q-D7). A ghost no interface patch of the home has, and a barred one, keep the
/// real patches next to them at home.
///
/// The rows that wait during a window (those kept at its start, the results held to its end)
/// lie in the free slots `inp.free` of the home's own fields, one slot each (14.40.7), and
/// those that find no slot in at most `side_bytes` bytes outside the fields (side rows, 14.50:
/// 0 where the home's rows are not in host memory); fewer patches move when both are too few.
pub fn plan(level: usize, inp: &TransitInputs, barred: &[u64], capacity: u64, max_moved: u64, side_bytes: u64) -> Result<TransitPlan, KernelError> {
    let who = "transit::plan";
    let n = inp.slots.len();
    if inp.nbr.len() != n * NBR || inp.origin.len() != n * 3 || inp.plain.len() != n || inp.n_real + inp.n_ghost > n {
        return Err(KernelError::invalid(format!("{who}: the inputs do not match {n} patches")));
    }
    let kind = TransitRows { sa: inp.sa };
    // a window of one step of the level
    let one = inp.steps != 2;
    let mut out = TransitPlan {
        level,
        steps: if one { 1 } else { 2 },
        rows: kind,
        candidates: inp.n_real as u64,
        ..TransitPlan::default()
    };
    if inp.n_real == 0 {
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
    let n_real = inp.n_real;
    let covered_from = n_real + inp.n_ghost;
    let whole: Vec<bool> = (0..n_real)
        .map(|i| inp.plain[i] && nb(i, NBR / 2) == Some(i) && (0..NBR).all(|k| nb(i, k).is_some_and(|j| inp.plain[j])))
        .collect();
    // the real patches next to ghost or covered patch g into `list`; false when one of its
    // neighbours is a patch of another device
    let next_to = |g: usize, list: &mut Vec<u32>| -> bool {
        let mut own = true;
        for k in 0..NBR {
            match nb(g, k) {
                Some(j) if j < n_real => list.push(j as u32),
                Some(_) => {}
                None => own = own && inp.nbr[g * NBR + k] < 0,
            }
        }
        own
    };
    // the groups: those of the interface patches of the level above first, entry by entry
    let n_ifaces = inp.ifaces.len();
    let mut groups: Vec<Group> = Vec::with_capacity(n_ifaces);
    let mut groups_of: Vec<Vec<u32>> = vec![Vec::new(); n_real];
    let mut fixed = vec![false; n_real];
    let mut add_group = |groups: &mut Vec<Group>, mut members: Vec<u32>, back: Vec<u32>, ok: bool| {
        members.sort_unstable();
        members.dedup();
        let ok = ok && members.iter().all(|&j| whole[j as usize]);
        for &j in &members {
            fixed[j as usize] |= !ok;
            groups_of[j as usize].push(groups.len() as u32);
        }
        groups.push(Group { members, back });
    };
    let mut has_parent = vec![false; inp.n_ghost];
    for it in &inp.ifaces {
        let mut list: Vec<u32> = Vec::new();
        let mut back = Vec::new();
        let mut ok = true;
        for &kid in it.kids.iter().filter(|&&k| k >= 0) {
            match ix.get(kid as usize) {
                Some(&g) if g != NONE && (n_real..covered_from).contains(&(g as usize)) => {
                    ok &= next_to(g as usize, &mut list);
                    has_parent[g as usize - n_real] = true;
                    if one {
                        back.push(g);
                    }
                }
                // a ghost of another device
                _ => ok = false,
            }
        }
        add_group(&mut groups, list, back, ok);
    }
    if one {
        for (g, &barred) in bar.iter().enumerate().take(n).skip(covered_from) {
            let mut list = Vec::new();
            let own = next_to(g, &mut list);
            if !list.is_empty() {
                add_group(&mut groups, list, vec![g as u32], own && !barred);
            }
        }
        // a ghost whose rows no chunk gives back, and one whose rows go to another device in the
        // window
        let mut list = Vec::new();
        for g in (n_real..covered_from).filter(|&g| bar[g] || !has_parent[g - n_real]) {
            list.clear();
            next_to(g, &mut list);
            for &j in &list {
                fixed[j as usize] = true;
            }
        }
    }
    let eligible: Vec<bool> = (0..n_real).map(|i| whole[i] && !bar[i] && !fixed[i]).collect();
    // the entry of a real patch among the interface patches of the pair with the level below
    let mut coarse_of = vec![NONE; if one && !inp.coarse.is_empty() { n_real } else { 0 }];
    if one {
        for (e, &i) in inp.coarse.iter().enumerate() {
            match coarse_of.get_mut(i as usize) {
                Some(c) if *c == NONE => *c = e as u32,
                _ => return Err(KernelError::invalid(format!("{who}: interface patch {e} is patch {i} of {n_real}, or that patch twice"))),
            }
        }
    }
    let coarse_entry = |i: usize| coarse_of.get(i).copied().filter(|&e| e != NONE);
    out.eligible = eligible.iter().filter(|&&e| e).count() as u64;
    out.free = inp.free.len() as u64;
    let cap = capacity.min(usize::MAX as u64) as usize;
    let iface_cap = iface_capacity(capacity) as usize;
    if max_moved == 0 || out.eligible == 0 {
        return Ok(out);
    }
    if let Some(&s) = inp.free.iter().find(|&&s| ix.get(s as usize).is_some_and(|&j| j != NONE)) {
        return Err(KernelError::invalid(format!("{who}: slot {s} holds a patch and is listed as free")));
    }

    // chunks: eligible patches in order while what they need fits the buffer
    let make = |max_moved: u64| -> Cut {
        let mut chunk_of = vec![NONE; n];
        let mut stamp = vec![NONE; n];
        // the last chunk that loads the patch with all its neighbours
        let mut calc = vec![NONE; n_real];
        let mut group_of = vec![NONE; groups.len()];
        let mut owned: Vec<Vec<usize>> = Vec::new();
        let mut back: Vec<Vec<usize>> = Vec::new();
        let mut loads: Vec<Vec<usize>> = Vec::new();
        let (mut cur, mut cur_back, mut cur_load): (Vec<usize>, Vec<usize>, Vec<usize>) = Default::default();
        let mut cur_ifaces = 0usize;
        let mut c = 0u32;
        let mut moved = 0u64;
        // what one patch adds to the chunk, with the marks it changes, to take it back
        let mut was_stamp: Vec<(usize, u32)> = Vec::new();
        let mut was_calc: Vec<(usize, u32)> = Vec::new();
        let mut fresh: Vec<usize> = Vec::new();
        for i in (0..n_real).filter(|&i| eligible[i]) {
            if moved >= max_moved {
                break;
            }
            loop {
                was_stamp.clear();
                was_calc.clear();
                fresh.clear();
                fresh.extend(groups_of[i].iter().map(|&e| e as usize).filter(|&e| group_of[e] == NONE));
                let of_groups = fresh.iter().flat_map(|&e| groups[e].members.iter().map(|&j| j as usize));
                for j in std::iter::once(i).chain(of_groups) {
                    if calc[j] == c {
                        continue;
                    }
                    was_calc.push((j, calc[j]));
                    calc[j] = c;
                    for k in 0..NBR {
                        let p = nb(j, k).expect("a whole patch has its neighbours");
                        if stamp[p] != c {
                            was_stamp.push((p, stamp[p]));
                            stamp[p] = c;
                        }
                    }
                }
                let ifaces = fresh.iter().filter(|&&e| e < n_ifaces).count() + coarse_entry(i).is_some() as usize;
                if cur_load.len() + was_stamp.len() <= cap && cur_ifaces + ifaces <= iface_cap {
                    cur_load.extend(was_stamp.iter().map(|&(p, _)| p));
                    cur_ifaces += ifaces;
                    for &e in &fresh {
                        group_of[e] = c;
                        // (a ghost that is not loaded is next to no real patch)
                        for p in groups[e].back.iter().map(|&p| p as usize).filter(|&p| stamp[p] == c) {
                            chunk_of[p] = c;
                            cur_back.push(p);
                        }
                    }
                    chunk_of[i] = c;
                    cur.push(i);
                    moved += 1;
                    break;
                }
                for &(p, v) in &was_stamp {
                    stamp[p] = v;
                }
                for &(j, v) in &was_calc {
                    calc[j] = v;
                }
                if cur.is_empty() {
                    // a patch whose groups do not fit an empty buffer stays
                    break;
                }
                owned.push(std::mem::take(&mut cur));
                back.push(std::mem::take(&mut cur_back));
                loads.push(std::mem::take(&mut cur_load));
                cur_ifaces = 0;
                c += 1;
            }
        }
        if !cur.is_empty() {
            owned.push(cur);
            back.push(cur_back);
            loads.push(cur_load);
        }
        // whether a neighbour of patch i is a real patch that stays (a patch of another device
        // does)
        let stays = |i: usize| {
            (0..NBR).any(|k| match nb(i, k) {
                Some(j) => j < n_real && chunk_of[j] == NONE,
                None => inp.nbr[i * NBR + k] >= 0,
            })
        };
        let border = (0..n).map(|i| chunk_of[i] != NONE && ((i >= n_real && bar[i]) || stays(i))).collect();
        // (a covered patch next to no real patch stays as it is)
        let idle = (0..n)
            .map(|i| i >= n_real && !bar[i] && !stays(i) && (i < covered_from || (0..NBR).any(|k| nb(i, k).is_some_and(|j| j < n_real))))
            .collect();
        Cut {
            chunk_of,
            stamp,
            owned,
            back,
            loads,
            group_of,
            border,
            idle,
            n_real,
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
    let back = std::mem::take(&mut cut.back);
    let loads = std::mem::take(&mut cut.loads);
    if owned.is_empty() {
        return Ok(out);
    }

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
        if i < n_real && cut.chunk_of[i] != NONE {
            if cut.border[i] { &mut out.ring } else { &mut out.away }.push(inp.slots[i]);
        } else if cut.idle[i] {
            out.ghosts.push(inp.slots[i]);
        }
    }
    let mut chunk_groups: Vec<Vec<usize>> = vec![Vec::new(); owned.len()];
    for (e, &c) in cut.group_of.iter().enumerate() {
        if c != NONE {
            chunk_groups[c as usize].push(e);
            if e < n_ifaces {
                out.ifaces.push(e as u64);
            }
        }
    }
    let mut at_chunk = vec![NONE; n];
    let mut at_pos = vec![0u32; n];
    // the last chunk that computes the patch for a group
    let mut calc = vec![NONE; n];
    let covered = |i: usize| i >= covered_from;
    for (ci, (((own, mut give), mut load), of_chunk)) in owned.into_iter().zip(back).zip(loads).zip(chunk_groups).enumerate() {
        let c = ci as u32;
        load.sort_unstable();
        give.sort_unstable();
        for &j in of_chunk.iter().flat_map(|&e| &groups[e].members) {
            calc[j as usize] = c;
        }
        // the parts in an order that keeps the patches the macroscopic pass synchronises (all but
        // the ghosts) in few runs
        let mut order: Vec<usize> = Vec::with_capacity(load.len());
        order.extend(own.iter().copied().filter(|&i| !cut.held(i)));
        order.extend(give.iter().copied().filter(|&i| !cut.held(i) && covered(i)));
        order.extend(give.iter().copied().filter(|&i| !cut.held(i) && !covered(i)));
        let n_direct = order.len();
        order.extend(give.iter().copied().filter(|&i| cut.held(i) && !covered(i)));
        order.extend(give.iter().copied().filter(|&i| cut.held(i) && covered(i)));
        order.extend(own.iter().copied().filter(|&i| cut.held(i)));
        let n_owned = order.len();
        let others = || load.iter().copied().filter(|&i| cut.chunk_of[i] != c);
        order.extend(others().filter(|&i| i < n_real && calc[i] == c));
        let n_calc = order.len();
        order.extend(others().filter(|&i| i < n_real && calc[i] != c));
        let n_in = order.len();
        order.extend(others().filter(|&i| covered(i)));
        order.extend(others().filter(|&i| i >= n_real && !covered(i)));
        for (p, &i) in order.iter().enumerate() {
            at_chunk[i] = c;
            at_pos[i] = p as u32;
        }
        let mut ch = Chunk {
            n_direct,
            n_owned,
            n_calc,
            n_real: n_in,
            n_moved: own.len(),
            ..Chunk::default()
        };
        for e in of_chunk.into_iter().filter(|&e| e < n_ifaces) {
            let it = &inp.ifaces[e];
            ch.ifaces.push(MovedIface {
                // a ghost child that is not loaded is next to no real patch
                kids: it.kids.map(|s| match ix.get(s.max(0) as usize) {
                    Some(&g) if s >= 0 && g != NONE && at_chunk[g as usize] == c => at_pos[g as usize] as i64,
                    _ => -1,
                }),
                ..*it
            });
            ch.acc_rows.push(2 * e as u64 + 1);
        }
        for (p, &i) in order.iter().enumerate() {
            ch.slots.push(inp.slots[i]);
            ch.roles.push(if covered(i) {
                LBM_POOL_SLOT_COVERED_RING
            } else if i >= n_real {
                LBM_POOL_SLOT_GHOST
            } else if p < n_calc {
                LBM_POOL_SLOT_REAL
            } else {
                LBM_POOL_SLOT_RING
            });
            if let Some(e) = coarse_entry(i).filter(|_| p < n_owned) {
                ch.coarse.push(p as i64);
                ch.coarse_rows.push(2 * e as u64);
                out.coarse.push(e as u64);
            }
            ch.src.push(if snap[i] != NONE { out.kept_at[snap[i] as usize] } else { inp.slots[i] });
            ch.origin.extend_from_slice(&inp.origin[i * 3..i * 3 + 3]);
            for k in 0..NBR {
                ch.nbr.push(match nb(i, k) {
                    Some(j) if at_chunk[j] == c => at_pos[j] as i64,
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
    out.coarse.sort_unstable();
    Ok(out)
}

// ==================== the buffer

// ==================== async load movement: begin (amr_pool.md 14.42, C-D69)
/// One pass of a step of a window over slots of the buffer.
#[derive(Clone, Copy)]
struct WindowPass {
    pass: i32,
    arg: i32,
    begin: u64,
    n: u64,
}

/// The passes of one step of a window in order: the buffer runs them at the parity of the step,
/// each time followed by the fine refluxing pass of the chunk's interface patches
/// (`lbm_pool_cpu_comp_moved_fine`), as in the schedule. The macroscopic pass synchronises A and E
/// of the real and covered patches, not of the ghosts (amr_pool.md 14.3, C-D2), as
/// [`CompMultiStep::run`] does at home.
fn window_passes(chunk: &Chunk) -> Vec<WindowPass> {
    let n = chunk.n() as u64;
    let mut out: Vec<WindowPass> = Vec::new();
    for (i, &r) in chunk.roles.iter().enumerate() {
        let sync = (r != LBM_POOL_SLOT_GHOST) as i32;
        match out.last_mut() {
            Some(w) if w.arg == sync => w.n += 1,
            _ => out.push(WindowPass {
                pass: cffi::LBM_POOL_COMP_MACRO,
                arg: sync,
                begin: i as u64,
                n: 1,
            }),
        }
    }
    for pass in [cffi::LBM_POOL_COMP_COLLIDE, cffi::LBM_POOL_COMP_FLUX, cffi::LBM_POOL_COMP_ENERGY] {
        out.push(WindowPass { pass, arg: 0, begin: 0, n });
    }
    out
}

/// The steps of the level in one window.
#[derive(Clone, Copy, Debug)]
pub struct WindowSteps {
    /// The parity of the level at the start of the window (0 for two steps).
    pub parity: u8,
    /// One step or two.
    pub n: usize,
    /// The parameters of the steps ([`CompMultiStep::window_params`]).
    pub prm: [CompParams; 2],
}

impl WindowSteps {
    /// The parity and the parameters of every step. Of a level above 0 the parity is the number
    /// of the step in the step of the level above.
    fn each(&self) -> impl Iterator<Item = (u8, CompParams)> + '_ {
        (0..self.n).map(|k| (self.parity ^ k as u8, self.prm[k]))
    }

    /// The parity of the level after the window.
    fn after(&self) -> u8 {
        self.parity ^ (self.n & 1) as u8
    }

    /// The fine refluxing pass goes on from the sums of the window before: the second step of the
    /// level in a window of its own.
    fn carries(&self) -> bool {
        self.n == 1 && self.parity == 1
    }

    fn check(&self, who: &str) -> Result<(), KernelError> {
        if !matches!((self.n, self.parity), (1, 0 | 1) | (2, 0)) {
            return Err(KernelError::invalid(format!("{who}: a window of {} steps from parity {}", self.n, self.parity)));
        }
        Ok(())
    }
}

/// What a chunk gives back.
pub struct ChunkOut<'a> {
    /// The rows [`DOWN_ROWS`] of its first [`Chunk::n_owned`] patches, packed buffer after
    /// buffer.
    pub rows: &'a [u8],
    /// The sums of its interface patches: the rows of [`ACC_BYTES`], in the order of
    /// [`Chunk::ifaces`], then those of [`Chunk::coarse`].
    pub acc: [&'a [u8]; 2],
    /// The range record of its passes.
    pub range: u32,
}

/// Host memory for what a chunk takes into the buffer ([`TransitExec::stage`]).
pub struct Staged<'a> {
    /// The rows of its patches, packed buffer after buffer ([`UP_ROWS`]).
    pub rows: &'a mut [u8],
    /// The sums of its interface patches [`Chunk::ifaces`] so far, the rows of [`ACC_BYTES`].
    pub acc: [&'a mut [u8]; 2],
}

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
    /// Host memory for `bytes` bytes of rows and the sums of `n_acc` interface patches of the
    /// next chunk of set `at`, until that chunk's [`TransitExec::launch`]. What
    /// [`TransitExec::finish`] returned for the set is no longer valid.
    fn stage(&mut self, at: usize, bytes: usize, n_acc: usize) -> Result<Staged<'_>, KernelError>;
    /// Set `at` takes `chunk`: the chunk's tables and the staged rows of its patches into the
    /// slots `[0, n)` with the roles [`Chunk::roles`], the passes of the steps `win`
    /// ([`window_passes`]), the fine refluxing pass after each (from the staged sums when the
    /// window is the second step of its level), the coarse one after the last, the rows
    /// [`DOWN_ROWS`] of the first [`Chunk::n_owned`] patches and the sums of the interface patches
    /// on their way back. A GPU only queues the work.
    fn launch(&mut self, at: usize, chunk: &Chunk, win: &WindowSteps) -> Result<(), KernelError>;
    /// The end of the last launch of set `at` and its results.
    fn finish(&mut self, at: usize) -> Result<ChunkOut<'_>, KernelError>;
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
    let ordered = chunk.n_direct <= chunk.n_owned && chunk.n_owned <= chunk.n_calc && chunk.n_calc <= chunk.n_real && chunk.n_real <= n;
    if n as u64 > cap || !ordered || chunk.nbr.len() != n * NBR || chunk.origin.len() != n * 3 || chunk.roles.len() != n {
        return Err(KernelError::invalid(format!(
            "{who}: a chunk of {n} patches ({} owned, {} computed, {} real), {} table rows and {} roles in a buffer of {cap} slots",
            chunk.n_owned,
            chunk.n_calc,
            chunk.n_real,
            chunk.nbr.len() / NBR,
            chunk.roles.len()
        )));
    }
    let (ni, nc) = (chunk.ifaces.len(), chunk.coarse.len());
    if (ni + nc) as u64 > iface_capacity(cap) || chunk.acc_rows.len() != ni || chunk.coarse_rows.len() != nc {
        return Err(KernelError::invalid(format!(
            "{who}: a chunk of {ni} + {nc} interface patches with {} + {} places for sums in a buffer of {}",
            chunk.acc_rows.len(),
            chunk.coarse_rows.len(),
            iface_capacity(cap)
        )));
    }
    Ok(n)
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
    /// The sums of the interface patches of a chunk.
    acc: Vec<f64>,
    eacc: Vec<i64>,
    cap: u64,
    rows: TransitRows,
    /// The bytes of the rows of the last launch in `stage`, its interface patches and its range
    /// record, until [`TransitExec::finish`].
    done: Option<(usize, usize, u32)>,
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
            acc: vec![0.0; iface_capacity(capacity) as usize * ACC_BYTES[0] / 8],
            eacc: vec![0; iface_capacity(capacity) as usize * ACC_BYTES[1] / 8],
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

    fn pass(&mut self, w: WindowPass, parity: u8, prm: &CompParams) -> Result<(), KernelError> {
        let who = "CpuTransit::pass";
        let view = PassView(self.f.raw(&self.nbr, &self.origin, who)?, *prm);
        run(w.n, self.split, |_, b, e| {
            let v = view;
            // SAFETY: fields of `cap` slots with their own neighbour table, whose entries are
            // slots of the buffer or -1; no slot list: the slots themselves.
            check(unsafe { cffi::lbm_pool_cpu_comp_pass(&v.0, w.pass, w.arg, parity as i32, std::ptr::null(), w.begin + b, w.begin + e, &v.1) })
        })?;
        Ok(())
    }

    /// The fine refluxing pass after step `sub` of the level in the step of the level above.
    fn fine(&mut self, ifaces: &[MovedIface], sub: u8, prm: &CompParams) -> Result<(), KernelError> {
        if ifaces.is_empty() {
            return Ok(());
        }
        let view = PassView(self.f.raw(&self.nbr, &self.origin, "CpuTransit::fine")?, *prm);
        let (acc, eacc) = (Shared::new(self.acc.as_mut_ptr()), Shared::new(self.eacc.as_mut_ptr()));
        run(ifaces.len() as u64, self.split, |_, b, e| {
            let v = view;
            // SAFETY: as in `pass`; accumulators for `iface_capacity(cap)` interface patches, no
            // fewer than the list has (`check_chunk`), and each range writes its own.
            check(unsafe {
                cffi::lbm_pool_cpu_comp_moved_fine(&v.0, sub as i32, 1 - sub as i32, ifaces.as_ptr(), b, e, acc.get(), eacc.get(), &v.1)
            })
        })?;
        Ok(())
    }

    /// The coarse refluxing pass of the interface patches `slots` after the window, the level then
    /// at `parity`; their sums behind those of the first `first` interface patches.
    fn coarse(&mut self, slots: &[i64], first: usize, parity: u8, prm: &CompParams) -> Result<(), KernelError> {
        if slots.is_empty() {
            return Ok(());
        }
        let view = PassView(self.f.raw(&self.nbr, &self.origin, "CpuTransit::coarse")?, *prm);
        let acc = Shared::new(self.acc[first * ACC_BYTES[0] / 8..].as_mut_ptr());
        let eacc = Shared::new(self.eacc[first * ACC_BYTES[1] / 8..].as_mut_ptr());
        run(slots.len() as u64, self.split, |_, b, e| {
            let v = view;
            // SAFETY: as in `fine`.
            check(unsafe { cffi::lbm_pool_cpu_comp_moved_coarse(&v.0, parity as i32, slots.as_ptr(), b, e, acc.get(), eacc.get(), &v.1) })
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

    fn stage(&mut self, at: usize, bytes: usize, n_acc: usize) -> Result<Staged<'_>, KernelError> {
        let who = "CpuTransit::stage";
        self.set(at, who)?;
        self.done = None;
        if n_acc as u64 > iface_capacity(self.cap) {
            return Err(KernelError::invalid(format!("{who}: the sums of {n_acc} interface patches in a buffer of {}", iface_capacity(self.cap))));
        }
        if self.stage.len() < bytes {
            self.stage.resize(bytes, 0);
        }
        Ok(Staged {
            rows: &mut self.stage[..bytes],
            acc: [
                &mut bytes_of_mut(&mut self.acc)[..n_acc * ACC_BYTES[0]],
                &mut bytes_of_mut(&mut self.eacc)[..n_acc * ACC_BYTES[1]],
            ],
        })
    }

    fn launch(&mut self, at: usize, chunk: &Chunk, win: &WindowSteps) -> Result<(), KernelError> {
        let who = "CpuTransit::launch";
        self.set(at, who)?;
        win.check(who)?;
        let n = check_chunk(chunk, self.cap, who)?;
        let kind = self.rows;
        if self.stage.len() < n * kind.up_bytes() {
            return Err(KernelError::invalid(format!("{who}: no staged rows for {n} patches")));
        }
        // the chunk in
        self.nbr[..n * NBR].copy_from_slice(&chunk.nbr);
        bytes_of_mut(&mut self.origin)[..n * 12].copy_from_slice(bytes_of(&chunk.origin));
        self.f.role.fill(0);
        self.f.role[..n].copy_from_slice(&chunk.roles);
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
        // the steps
        let passes = window_passes(chunk);
        for (parity, p) in win.each() {
            for &w in &passes {
                self.pass(w, parity, &p)?;
            }
            self.fine(&chunk.ifaces, parity, &p)?;
        }
        self.coarse(&chunk.coarse, chunk.ifaces.len(), win.after(), &win.prm[0])?;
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
        self.done = Some((bytes, chunk.ifaces.len() + chunk.coarse.len(), std::mem::take(&mut self.f.range)));
        Ok(())
    }

    fn finish(&mut self, at: usize) -> Result<ChunkOut<'_>, KernelError> {
        let who = "CpuTransit::finish";
        self.set(at, who)?;
        let (bytes, ni, range) = self.done.take().ok_or_else(|| KernelError::invalid(format!("{who}: no chunk was launched")))?;
        Ok(ChunkOut {
            rows: &self.stage[..bytes],
            acc: [
                &bytes_of(&self.acc)[..ni * ACC_BYTES[0]],
                &bytes_of(&self.eacc)[..ni * ACC_BYTES[1]],
            ],
            range,
        })
    }
}

// ==================== async load movement: begin (amr_pool.md 14.42, C-D69)
/// Where the parts of the page-locked memory of a set of `cap` slots lie: the rows of a chunk
/// (at 0, those of [`UP_ROWS`] on the way in and of [`DOWN_ROWS`] on the way out), its tables
/// (neighbours, origins, interface patches, roles), the sums of its interface patches, the
/// counter and the range record of its passes, and zeros that clear them.
#[derive(Clone, Copy)]
struct HostLayout {
    nbr: usize,
    origin: usize,
    ifaces: usize,
    acc: [usize; 2],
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
        let ifaces = origin + up8(cap * 12);
        let n_ifaces = iface_capacity(cap as u64) as usize;
        let acc = ifaces + n_ifaces * std::mem::size_of::<MovedIface>();
        let eacc = acc + n_ifaces * ACC_BYTES[0];
        let role = eacc + n_ifaces * ACC_BYTES[1];
        let counter = role + up8(cap);
        let range = counter + 8;
        let zero = range + 8;
        HostLayout {
            nbr,
            origin,
            ifaces,
            acc: [acc, eacc],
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
    /// The interface patches of a chunk and their sums ([`ACC_BYTES`]).
    ifaces: DeviceBuf,
    acc: [DeviceBuf; 2],
    stream: *mut c_void,
    host: *mut u8,
    /// The owned patches and the interface patches of a launch not finished yet.
    pending: Option<(usize, usize)>,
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
        let n_ifaces = iface_capacity(capacity) as usize;
        let words = |bytes: usize| DeviceBuf::filled(device, (n_ifaces * bytes / 8).max(1), 0u64);
        let ifaces = words(std::mem::size_of::<MovedIface>())?;
        let acc = [words(ACC_BYTES[0])?, words(ACC_BYTES[1])?];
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
            ifaces,
            acc,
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
    /// Bytes of the interface patches and their sums per slot of one set
    /// ([`iface_capacity`]: one interface patch to two slots).
    const IFACE_BYTES: usize = (std::mem::size_of::<MovedIface>() + ACC_BYTES[0] + ACC_BYTES[1]) / 2;

    /// Device bytes of one slot of one set (fields and tables); with the Spalart-Allmaras
    /// model `nu~` and the wall distance too.
    pub fn set_device_bytes(rows: TransitRows) -> u64 {
        let sa = if rows.sa { CELLS * (8 + 4) } else { 0 };
        (Q * CELLS * 8 + M_ROWS * CELLS * 8 + 3 * CELLS * 8 + CELLS * (8 + 8 + 4 + 1) + 2 + NBR * 8 + 12 + sa + Self::IFACE_BYTES) as u64
    }

    /// Device bytes of one slot of the buffer: every set.
    pub fn device_bytes(rows: TransitRows) -> u64 {
        Self::SETS as u64 * Self::set_device_bytes(rows)
    }

    /// Page-locked host bytes of one slot of the buffer: the rows and tables of every set.
    pub fn host_bytes(rows: TransitRows) -> u64 {
        Self::SETS as u64 * (rows.down_bytes() + NBR * 8 + 12 + 1 + Self::IFACE_BYTES) as u64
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

    fn stage(&mut self, at: usize, bytes: usize, n_acc: usize) -> Result<Staged<'_>, KernelError> {
        let who = "GpuTransit::stage";
        let (lay, most) = (self.lay, iface_capacity(self.cap) as usize);
        let set = self.set(at, true, who)?;
        if bytes > lay.nbr || n_acc > most {
            return Err(KernelError::invalid(format!(
                "{who}: {bytes} bytes and the sums of {n_acc} interface patches, {} and {most} page-locked",
                lay.nbr
            )));
        }
        // SAFETY: the rows and the sums of the set's page-locked memory, three parts that do not
        // overlap (`HostLayout`); no copy of its stream is queued.
        unsafe {
            Ok(Staged {
                rows: std::slice::from_raw_parts_mut(set.host, bytes),
                acc: std::array::from_fn(|k| std::slice::from_raw_parts_mut(set.host.add(lay.acc[k]), n_acc * ACC_BYTES[k])),
            })
        }
    }

    fn launch(&mut self, at: usize, chunk: &Chunk, win: &WindowSteps) -> Result<(), KernelError> {
        let who = "GpuTransit::launch";
        win.check(who)?;
        let n = check_chunk(chunk, self.cap, who)?;
        let (lay, device, kind) = (self.lay, self.device, self.rows);
        let set = self.set(at, true, who)?;
        let (ni, nc) = (chunk.ifaces.len(), chunk.coarse.len());
        let (iface_bytes, coarse_bytes) = (ni * std::mem::size_of::<MovedIface>(), nc * 8);
        // the tables into the page-locked memory (no copy of the stream is queued): the slots of
        // the coarse pass behind the interface patches of the fine one, in the room of as many
        // more (`check_chunk`)
        {
            // SAFETY: the set's page-locked memory of `lay.bytes` bytes.
            let host = unsafe { std::slice::from_raw_parts_mut(set.host, lay.bytes) };
            host[lay.nbr..lay.nbr + n * NBR * 8].copy_from_slice(bytes_of(&chunk.nbr));
            host[lay.origin..lay.origin + n * 12].copy_from_slice(bytes_of(&chunk.origin));
            host[lay.role..lay.role + n].copy_from_slice(&chunk.roles);
            let tables = &mut host[lay.ifaces..lay.ifaces + iface_bytes + coarse_bytes];
            tables[..iface_bytes].copy_from_slice(bytes_of(&chunk.ifaces));
            tables[iface_bytes..].copy_from_slice(bytes_of(&chunk.coarse));
        }
        // in: tables, cleared counters, rows, the sums the fine pass goes on from
        set.copy(set.nbr.ptr(), lay.nbr, n * NBR * 8, true)?;
        set.copy(set.origin.ptr(), lay.origin, n * 12, true)?;
        set.copy(set.f.role.ptr(), lay.role, n, true)?;
        set.copy(set.ifaces.ptr(), lay.ifaces, iface_bytes + coarse_bytes, true)?;
        set.copy(set.f.counter.ptr(), lay.zero, 8, true)?;
        set.copy(set.f.range.ptr(), lay.zero, 4, true)?;
        let bufs = set.row_bufs(kind)?;
        let o = offsets(kind, n);
        for (k, &rb) in kind.row_bytes().iter().enumerate().take(kind.up()) {
            set.copy(bufs[k], o[k], n * rb, true)?;
        }
        if win.carries() {
            for (k, &rb) in ACC_BYTES.iter().enumerate() {
                set.copy(set.acc[k].ptr(), lay.acc[k], ni * rb, true)?;
            }
        }
        // the steps
        let mut raw = set.f.raw();
        raw.nbr = set.nbr.ptr() as *const i64;
        raw.origin = set.origin.ptr() as *const i32;
        let passes = window_passes(chunk);
        let counter = set.f.counter.ptr() as *mut u64;
        for (parity, p) in win.each() {
            let parity = parity as i32;
            for w in &passes {
                // SAFETY: device fields of `cap` slots with their own tables on this device; the
                // pass is queued on the set's stream after the copies in.
                check(unsafe { cffi::lbm_pool_gpu_comp_pass_range(device, set.stream, &raw, w.pass, w.arg, parity, w.begin, w.n, &p, counter) })?;
            }
            // SAFETY: as above, with the set's interface patches and their sums (no more than
            // `iface_capacity(cap)`: `check_chunk`).
            check(unsafe {
                cffi::lbm_pool_gpu_comp_moved_fine(
                    device,
                    set.stream,
                    &raw,
                    parity,
                    1 - parity,
                    set.ifaces.ptr() as *const MovedIface,
                    ni as u64,
                    set.acc[0].ptr() as *mut f64,
                    set.acc[1].ptr() as *mut i64,
                    &p,
                    counter,
                )
            })?;
        }
        // SAFETY: as above: the slots behind the interface patches of the fine pass and the sums
        // behind theirs.
        check(unsafe {
            cffi::lbm_pool_gpu_comp_moved_coarse(
                device,
                set.stream,
                &raw,
                win.after() as i32,
                (set.ifaces.ptr() as *const u8).add(iface_bytes) as *const i64,
                nc as u64,
                (set.acc[0].ptr() as *mut u8).add(ni * ACC_BYTES[0]) as *mut f64,
                (set.acc[1].ptr() as *mut u8).add(ni * ACC_BYTES[1]) as *mut i64,
                &win.prm[0],
                counter,
            )
        })?;
        // out: the owned patches' rows, the sums, the counters
        let no = chunk.n_owned;
        let o = offsets(kind, no);
        for (k, &rb) in kind.row_bytes().iter().enumerate() {
            set.copy(bufs[k], o[k], no * rb, false)?;
        }
        for (k, &rb) in ACC_BYTES.iter().enumerate() {
            set.copy(set.acc[k].ptr(), lay.acc[k], (ni + nc) * rb, false)?;
        }
        set.copy(set.f.counter.ptr(), lay.counter, 8, false)?;
        set.copy(set.f.range.ptr(), lay.range, 4, false)?;
        set.pending = Some((no, ni + nc));
        Ok(())
    }

    fn finish(&mut self, at: usize) -> Result<ChunkOut<'_>, KernelError> {
        let who = "GpuTransit::finish";
        let (lay, kind) = (self.lay, self.rows);
        let set = self.set(at, false, who)?;
        let (no, ni) = set.pending.take().ok_or_else(|| KernelError::invalid(format!("{who}: set {at} runs no chunk")))?;
        // SAFETY: the set's stream.
        check(unsafe { cffi::lbm_pool_gpu_stream_sync(set.device, set.stream) })?;
        // SAFETY: the set's page-locked memory; the copies into it are done.
        let host = unsafe { std::slice::from_raw_parts(set.host as *const u8, lay.bytes) };
        let count = u64::from_ne_bytes(host[lay.counter..lay.counter + 8].try_into().expect("8 bytes"));
        if count >= 1 << 40 {
            return Err(KernelError::invalid(format!("{who}: {} elements read or wrote outside the fields", count >> 40)));
        }
        let range = u32::from_ne_bytes(host[lay.range..lay.range + 4].try_into().expect("4 bytes"));
        Ok(ChunkOut {
            rows: &host[..offsets(kind, no)[kind.down()]],
            acc: std::array::from_fn(|k| &host[lay.acc[k]..lay.acc[k] + ni * ACC_BYTES[k]]),
            range,
        })
    }
}
// ==================== async load movement: end

// ==================== one window

/// What the home's thread hands the buffer's thread at the start of a window.
pub(crate) struct WindowJob {
    /// The home's rows of [`DOWN_ROWS`].
    pub access: RowsAccess,
    /// The home's accumulators of the pair with the level above, whose fine passes the buffer
    /// runs, and of the pair with the level below, whose coarse pass it runs
    /// ([`CompStepExec::comp_iface_access`]); None for a plan without interface patches there.
    pub fine: Option<RowsAccess>,
    pub coarse: Option<RowsAccess>,
    /// The steps of the window.
    pub win: WindowSteps,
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
/// from the free slots that keep them where the home's passes change them), stepped and
/// unloaded; the results go straight back into the patches' slots, or into free slots where
/// the home or a later chunk still needs the old rows. The sums of a chunk's interface patches
/// go into the home's accumulators, whose passes leave these patches out. Returns the range
/// record of the passes.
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
/// roles: it does not touch the slots [`TransitPlan::away`] and [`TransitPlan::ghosts`], a free
/// slot, the accumulators of the fine passes of [`TransitPlan::ifaces`] or those of the coarse
/// passes of [`TransitPlan::coarse`], and of the other slots this thread reads only the kept
/// rows. The fields of the access are alive and keep their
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
    if (!plan.ifaces.is_empty() && job.fine.is_none()) || (!plan.coarse.is_empty() && job.coarse.is_none()) {
        return Err(KernelError::invalid(format!(
            "{who}: no accumulators for {} and {} interface patches",
            plan.ifaces.len(),
            plan.coarse.len()
        )));
    }
    if job.win.n != plan.steps {
        return Err(KernelError::invalid(format!("{who}: a window of {} steps for a plan of {}", job.win.n, plan.steps)));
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
        let out = exec.finish(at)?;
        range |= out.range;
        let t1 = Instant::now();
        // SAFETY: the caller's: slots that are away and that no later chunk reads, or free
        // slots.
        unsafe { job.access.scatter_packed(kind.down(), &chunk.dst, out.rows, split)? };
        for (k, rows) in out.acc.iter().enumerate() {
            let (fine, coarse) = rows.split_at(chunk.ifaces.len() * ACC_BYTES[k]);
            for (acc, at, rows) in [(&job.fine, &chunk.acc_rows, fine), (&job.coarse, &chunk.coarse_rows, coarse)] {
                if let Some(acc) = acc.as_ref().filter(|_| !at.is_empty()) {
                    // SAFETY: the caller's: rows of interface patches of this chunk alone.
                    unsafe { acc.scatter(k, at, rows, split)? };
                }
            }
        }
        let t2 = Instant::now();
        times.moved += chunk.n_moved as u64;
        times.bytes_down += (no * kind.down_bytes() + (chunk.ifaces.len() + chunk.coarse.len()) * (ACC_BYTES[0] + ACC_BYTES[1])) as u64;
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
        let n_acc = if job.win.carries() { chunk.ifaces.len() } else { 0 };
        let stage = exec.stage(at, n * kind.up_bytes(), n_acc)?;
        // SAFETY: the caller's: rows of slots the home's passes skip, or kept rows.
        unsafe { job.access.gather_packed(kind.up(), &chunk.src, stage.rows, split)? };
        if let Some(acc) = job.fine.as_ref().filter(|_| n_acc > 0) {
            for (k, rows) in stage.acc.into_iter().enumerate() {
                // SAFETY: the caller's: the sums the window before this one gave back.
                unsafe { acc.gather(k, &chunk.acc_rows, rows, split)? };
            }
        }
    }
    let t1 = Instant::now();
    exec.launch(at, chunk, &job.win)?;
    let t2 = Instant::now();
    times.loaded += n as u64;
    times.bytes_up += (n * kind.up_bytes()) as u64;
    times.fill += (t1 - t0).as_secs_f64();
    times.load += (t2 - t1).as_secs_f64();
    Ok(())
}
