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
pub use lbm_kernels::pool_comp_step_ffi::LbmPoolCoverPlace as CoverPlace;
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
// ==================== k-omega SST: begin (docs/spec/turbulence.md 14.8)
/// [`UP_ROWS`] of a run with the k-omega SST model: `k` (the row of `nu~`), the wall distance,
/// and `omega` and `S F2` go with the patches.
pub const UP_ROWS_SST: [CompRows; 5] = [CompRows::F(0), CompRows::State, CompRows::Nt, CompRows::Dist, CompRows::Sst];
/// [`DOWN_ROWS`] of a run with that model: with M the copies of `omega` and of the eddy
/// viscosity, which the prolongation reads beside it.
pub const DOWN_ROWS_SST: [CompRows; 7] =
    [CompRows::F(0), CompRows::State, CompRows::Nt, CompRows::Dist, CompRows::Sst, CompRows::M, CompRows::Mt];
/// The bytes of the buffers of [`DOWN_ROWS_SST`] per slot: F, E, A, r, `k`, the wall distance,
/// `omega` and `S F2`, M, the copies.
pub const ROW_BYTES_SST: [usize; 9] =
    [Q * CELLS * 8, CELLS * 8, CELLS * 8, CELLS * 4, CELLS * 8, CELLS * 4, 2 * CELLS * 8, M_ROWS * CELLS * 8, 2 * CELLS * 8];
// ==================== k-omega SST: end
/// The most buffers the rows of a window have.
const MAX_DOWN: usize = 9;

/// Which rows the windows of a run move: with the Spalart-Allmaras model those of the model
/// too. The buffers of the rows on the way back are those on the way in and then M (with the
/// k-omega SST model M and the copies of the macroscopic pass).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransitRows {
    pub sa: bool,
    /// The k-omega SST model, which has the rows of `sa` too (`docs/spec/turbulence.md` 14.8).
    pub sst: bool,
}

impl TransitRows {
    /// The rows a chunk takes into the buffer.
    pub fn up_rows(self) -> &'static [CompRows] {
        if self.sst {
            &UP_ROWS_SST
        } else if self.sa {
            &UP_ROWS_SA
        } else {
            &UP_ROWS
        }
    }

    /// The rows a chunk brings back.
    pub fn down_rows(self) -> &'static [CompRows] {
        if self.sst {
            &DOWN_ROWS_SST
        } else if self.sa {
            &DOWN_ROWS_SA
        } else {
            &DOWN_ROWS
        }
    }

    /// The bytes per slot of the buffers of [`TransitRows::down_rows`].
    pub fn row_bytes(self) -> &'static [usize] {
        if self.sst {
            &ROW_BYTES_SST
        } else if self.sa {
            &ROW_BYTES_SA
        } else {
            &ROW_BYTES
        }
    }

    /// Buffers of the rows on the way in: the others only come back.
    pub fn up(self) -> usize {
        self.row_bytes().len() - if self.sst { 2 } else { 1 }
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
/// have M, and those of a run with the k-omega SST model `omega` and `S F2` where these have M,
/// which their bytes tell apart.
fn kind_of(bufs: &[Buf]) -> TransitRows {
    let sa = bufs.get(4).is_some_and(|b| b.row_bytes as usize == ROW_BYTES_SA[4]);
    TransitRows {
        sa,
        sst: sa && bufs.get(6).is_some_and(|b| b.row_bytes as usize == ROW_BYTES_SST[6]),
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
    /// The home's thread (Q-D22): the ghosts it fills while a window is open, and those it fills
    /// before for its own passes. Not of the homes that fill all of them at once.
    pub ghosts: f64,
    pub ghosts_before: f64,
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
    /// The seconds of the chunks from the first to the last: less than the four above together
    /// when two threads share the work ([`TransitExec::sides`]).
    pub wall: f64,
    /// The part of it until the first chunk of every window is home, and the patches of these
    /// chunks: the chunks after them come at the pace of a buffer whose sets are all at work
    /// (`docs/spec/load_queue.md` Q-D25).
    pub first: f64,
    pub first_moved: u64,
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
        ghosts: 0.0,
        ghosts_before: 0.0,
        open: 0.0,
        fill: 0.0,
        load: 0.0,
        compute: 0.0,
        back: 0.0,
        wall: 0.0,
        first: 0.0,
        first_moved: 0,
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
        self.wall += o.wall;
        self.first += o.first;
        self.first_moved += o.first_moved;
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
    /// The octants of covered patches of the level above that the buffer restricts (Q-D13): the
    /// home's slots of the covered patches (`to`) and the octants; `from` means nothing here.
    pub covers: &'a [CoverPlace],
    /// The covered patches of that level the home restricts ([`TransitInputs::covered`]).
    pub covered: (u64, u64, u64),
    /// Chunk after chunk, the ghosts of `idle` the chunk is the first to load (Q-D22), and the
    /// ghosts of the level the home fills ([`TransitInputs::ghost`]).
    pub fills: &'a [Vec<u64>],
    pub ghost: (u64, u64, u64),
}

/// The ghosts of a level the home fills, in the order a window wants them
/// (`docs/spec/load_queue.md` Q-D22): those its own passes read, then those each chunk of the
/// buffer is the first to load, then the rest. `slots`, `nodes` and `src` are the entries of the
/// ghost filling of the level, each once.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GhostFill {
    pub(crate) slots: Vec<u64>,
    pub(crate) nodes: Vec<u64>,
    pub(crate) src: Vec<i64>,
    /// The end of each part: part 0 is the home's, part `k + 1` that of chunk `k`.
    pub(crate) ends: Vec<u64>,
}

impl WindowRoles<'_> {
    /// [`GhostFill`] of the entries `slots`, `nodes`, `src` of the level's ghost filling; None
    /// when no chunk loads a ghost the home's passes skip.
    pub(crate) fn ghost_fill(&self, slots: &[u64], nodes: &[u64], src: &[i64], who: &str) -> Result<Option<GhostFill>, KernelError> {
        if self.fills.iter().all(|f| f.is_empty()) {
            return Ok(None);
        }
        if nodes.len() != slots.len() || src.len() != slots.len() {
            return Err(KernelError::invalid(format!("{who}: {} ghosts, {} nodes, {} sources", slots.len(), nodes.len(), src.len())));
        }
        let n = self.fills.len();
        let mut part: std::collections::HashMap<u64, usize> = self.idle.iter().map(|&s| (s, n)).collect();
        for (k, f) in self.fills.iter().enumerate() {
            for &s in f {
                match part.insert(s, k + 1) {
                    Some(p) if p == n => {}
                    _ => return Err(KernelError::invalid(format!("{who}: ghost {s} is not idle in the window, or two chunks fill it"))),
                }
            }
        }
        let mut lists: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (i, s) in slots.iter().enumerate() {
            lists[part.get(s).copied().unwrap_or(0)].push(i);
        }
        let mut f = GhostFill {
            slots: Vec::with_capacity(slots.len()),
            nodes: Vec::with_capacity(slots.len()),
            src: Vec::with_capacity(slots.len()),
            ends: Vec::with_capacity(n + 1),
        };
        for i in lists.iter() {
            f.slots.extend(i.iter().map(|&i| slots[i]));
            f.nodes.extend(i.iter().map(|&i| nodes[i]));
            f.src.extend(i.iter().map(|&i| src[i]));
            f.ends.push(f.slots.len() as u64);
        }
        Ok(Some(f))
    }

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

    /// The covered patches of the level above with their children, `slots` and `kids` (`[n][8]`),
    /// without the children the buffer restricts; a patch with no child left is left out. None
    /// when the buffer restricts none.
    #[allow(clippy::type_complexity)]
    pub(crate) fn covered_kept(&self, slots: &[u64], kids: &[i64], who: &str) -> Result<Option<(Vec<u64>, Vec<i64>)>, KernelError> {
        const KIDS: usize = 8;
        if self.covers.is_empty() {
            return Ok(None);
        }
        let mut gone: std::collections::HashMap<u64, u8> = std::collections::HashMap::with_capacity(self.covers.len() / 4);
        for c in self.covers {
            let g = gone.entry(c.to as u64).or_default();
            if !(0..KIDS as i64).contains(&c.octant) || *g >> c.octant & 1 == 1 {
                return Err(KernelError::invalid(format!("{who}: octant {} of covered slot {} twice or outside", c.octant, c.to)));
            }
            *g |= 1 << c.octant;
        }
        let (mut s, mut k) = (Vec::new(), Vec::new());
        for (&slot, row) in slots.iter().zip(kids.as_chunks::<KIDS>().0) {
            let g = gone.remove(&slot).unwrap_or(0);
            let left: [i64; KIDS] = std::array::from_fn(|o| if g >> o & 1 == 1 { -1 } else { row[o] });
            if (0..KIDS).any(|o| g >> o & 1 == 1 && row[o] < 0) {
                return Err(KernelError::invalid(format!("{who}: covered slot {slot} has no child in an octant of the window")));
            }
            if left.iter().any(|&c| c >= 0) {
                s.push(slot);
                k.extend_from_slice(&left);
            }
        }
        if let Some((slot, _)) = gone.iter().next() {
            return Err(KernelError::invalid(format!("{who}: slot {slot} is no covered patch of level {}", self.level.wrapping_sub(1))));
        }
        Ok(Some((s, k)))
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
    /// Side rows `0..kept` are kept rows (no row of the buffers that only come back, M and the
    /// copies of the k-omega SST model), `kept..rows` held results.
    kept: u64,
    rows: u64,
}

// SAFETY: the buffers are plain memory of fields that outlive the window; the callers keep
// the threads at different rows (see the methods).
unsafe impl Send for RowsAccess {}
unsafe impl Sync for RowsAccess {}

/// Copies `n` bytes into memory that this core does not read next: past the caches where the
/// processor can, so that the lines of `dst` are not read first (`docs/spec/load_queue.md`
/// Q-D19). [`stream_end`] follows the last one of a thread.
///
/// # Safety
/// As [`std::ptr::copy_nonoverlapping`].
unsafe fn stream_copy(src: *const u8, dst: *mut u8, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_stream_si128};
        const LINE: usize = 64;
        let head = dst.align_offset(LINE).min(n);
        let lines = (n - head) / LINE * LINE;
        // SAFETY: the caller's; the streamed part starts at a multiple of 64 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, head);
            for at in (head..head + lines).step_by(size_of::<__m128i>()) {
                _mm_stream_si128(dst.add(at) as *mut __m128i, _mm_loadu_si128(src.add(at) as *const __m128i));
            }
            let done = head + lines;
            std::ptr::copy_nonoverlapping(src.add(done), dst.add(done), n - done);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: the caller's.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, n)
    }
}

/// The copies of [`stream_copy`] before it are in memory for every thread that comes after.
fn stream_end() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: part of every x86-64 processor.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    }
}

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
        let first = if k >= self.kind.up() { s.kept } else { 0 };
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
                    unsafe { stream_copy(src as *const u8, dst.get().add(o[k] + p * rb), rb) };
                }
            }
            stream_end();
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
                    unsafe { stream_copy(from.get().add(o[k] + p * rb) as *const u8, dst, rb) };
                }
            }
            stream_end();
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
    /// Of every real patch, the home's slot of the covered patch above it and its octant there,
    /// when a transit buffer may make the restriction of that octant
    /// (`docs/spec/load_queue.md` Q-D13): the home owns the covered patch, keeps its fields in
    /// host memory, and nothing changes the patch between the end of the window and the
    /// restriction. `None` for the others; empty for a level whose restriction stays at home.
    pub covers: Vec<Option<(u64, u8)>>,
    /// The covered patches of the level above the home restricts: the first in the patch list,
    /// their number and the first of their rows in the covered table.
    pub covered: (u64, u64, u64),
    /// The ghosts of the level the home fills: the first in the patch list, their number and the
    /// first of their rows in the ghost table.
    pub ghost: (u64, u64, u64),
    /// The children of those covered patches, where a buffer may restrict (`covers`).
    pub kids: u64,
    /// Steps of the level in one window: two for the finest level below another one, one for the
    /// others (`docs/spec/load_queue.md` Q-D7).
    pub steps: usize,
    /// The slots of the home's fields that hold no patch, in ascending order: where rows wait
    /// during a window (14.40.7).
    pub free: Vec<u64>,
    /// The home steps with the Spalart-Allmaras model: its rows move too
    /// (`docs/spec/turbulence.md` 9.6).
    pub sa: bool,
    /// The home steps with the k-omega SST model (14.8): `sa` and the rows of that model.
    pub sst: bool,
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
            sst: ms.sst(),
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
    let (covers, kids) = if l > 0 && E::COVERS { cover_inputs(ex, ms, l, &slots[..n_real], &coarse)? } else { (Vec::new(), 0) };
    Ok(TransitInputs {
        covered: if l > 0 { ms.covered_span(l - 1).unwrap_or_default() } else { (0, 0, 0) },
        ghost: ms.ghost_span(l).unwrap_or_default(),
        covers,
        kids,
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
        sst: ms.sst(),
    })
}

/// [`TransitInputs::covers`] and [`TransitInputs::kids`].
type Covers = (Vec<Option<(u64, u8)>>, u64);

/// [`TransitInputs::covers`] and [`TransitInputs::kids`] of level `l`, whose real patches of this
/// device are `slots`. The interface patches `ifaces` of the pair with the level below take its
/// refluxing after their window, so the home restricts them.
fn cover_inputs<E: CompStepExec>(
    ex: &mut E,
    ms: &CompMultiStep,
    l: usize,
    slots: &[u64],
    ifaces: &[u32],
) -> Result<Covers, KernelError> {
    let mut out = vec![None; slots.len()];
    let Some((b, n, table)) = ms.covered_span(l - 1) else {
        return Ok((out, 0));
    };
    let covered = ex.get_list(List::PatchSlots, b, n)?;
    let kids = ex.get_table(Table::Covered, table * 8, n * 8)?;
    let place: std::collections::HashMap<u64, usize> = slots.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    for (&to, row) in covered.iter().zip(kids.as_chunks::<8>().0) {
        for (o, &k) in row.iter().enumerate() {
            if let Some(&i) = place.get(&(k as u64)).filter(|_| k >= 0) {
                out[i] = Some((to, o as u8));
            }
        }
    }
    for &i in ifaces {
        out[i as usize] = None;
    }
    Ok((out, kids.iter().filter(|&&k| k >= 0).count() as u64))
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
    /// The moved patches whose octant of the covered patch above the buffer restricts after the
    /// second step of the level (`docs/spec/load_queue.md` Q-D13).
    pub covers: Vec<CoverPlace>,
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
    /// The octants of covered patches the buffer restricts, chunk after chunk.
    pub covers: Vec<CoverPlace>,
    /// [`TransitInputs::covered`].
    pub covered: (u64, u64, u64),
    /// Chunk after chunk, the ghosts of `ghosts` the chunk is the first to load (Q-D22).
    pub fills: Vec<Vec<u64>>,
    /// [`TransitInputs::ghost`].
    pub ghost: (u64, u64, u64),
    /// [`TransitInputs::kids`].
    pub kids: u64,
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
    /// Chunk after chunk, the end of its part of `held`.
    pub held_ends: Vec<usize>,
    /// The chunks may run in any order, on several buffers; else one after the other on one.
    pub any_order: bool,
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
            covers: &self.covers,
            covered: self.covered,
            fills: &self.fills,
            ghost: self.ghost,
        }
    }

    /// Whether the home may restrict the level above while the window is still open
    /// (`docs/spec/load_queue.md` Q-D21): the buffer restricts every patch it moves that lies
    /// under a covered patch (the finest level has no refluxing after its window that would leave
    /// one to the home, [`TransitInputs::covers`]), so that the home's part reads only patches
    /// that stay, whose steps are done. The exchange of the children before it has no moved patch
    /// ([`plan`]'s `barred`).
    pub fn restricts_open(&self) -> bool {
        self.steps == 2 && !self.covers.is_empty() && self.coarse.is_empty()
    }

    /// Ghosts the home fills while the window is open, and children it restricts before the
    /// window ends (`docs/spec/load_queue.md` Q-D23).
    pub fn home_work(&self) -> (u64, u64) {
        let kids = if self.restricts_open() { self.kids - self.covers.len() as u64 } else { 0 };
        (self.fills.iter().map(|f| f.len() as u64).sum(), kids)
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
    /// The first chunk that loads the patch.
    first: Vec<u32>,
    /// [`TransitPlan::any_order`].
    any_order: bool,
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
    /// loads its rows of the start of the window; where the chunks have no order, when any other
    /// chunk loads them.
    fn held(&self, i: usize) -> bool {
        let c = self.chunk_of[i];
        c != NONE && (self.border[i] || self.stamp[i] > c || (self.any_order && self.first[i] < c))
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

/// The part of a window a buffer may wait for the others at its end (user decision 2026-12-16: a
/// device idles for 2 % of a step at most).
const IDLE_PART: f64 = 0.02;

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
///
/// `buffers` buffers take the chunks, each the next one when it has room. With several a chunk
/// holds no more patches than its part of those that are left, so the chunks get smaller towards
/// the end of the queue and all buffers end together whatever their speeds are (guided
/// self-scheduling, `docs/spec/load_queue.md` Q-D26). The smallest holds [`IDLE_PART`] of the
/// patches of a buffer.
pub fn plan(
    level: usize,
    inp: &TransitInputs,
    barred: &[u64],
    capacity: u64,
    max_moved: u64,
    side_bytes: u64,
    buffers: usize,
) -> Result<TransitPlan, KernelError> {
    let who = "transit::plan";
    let n = inp.slots.len();
    let covers_fit = inp.covers.is_empty() || inp.covers.len() == inp.n_real;
    if inp.nbr.len() != n * NBR || inp.origin.len() != n * 3 || inp.plain.len() != n || inp.n_real + inp.n_ghost > n || !covers_fit {
        return Err(KernelError::invalid(format!("{who}: the inputs do not match {n} patches")));
    }
    let kind = TransitRows {
        sa: inp.sa,
        sst: inp.sst,
    };
    // a window of one step of the level
    let one = inp.steps != 2;
    let mut out = TransitPlan {
        level,
        steps: if one { 1 } else { 2 },
        rows: kind,
        candidates: inp.n_real as u64,
        covered: inp.covered,
        ghost: inp.ghost,
        kids: inp.kids,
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
    let eligible_all = out.eligible;
    let make = |max_moved: u64| -> Cut {
        // the patches a chunk may take when `moved` are in the ones before it
        let most = max_moved.min(eligible_all);
        let least = ((IDLE_PART * most as f64) as u64 / buffers.max(1) as u64).max(1);
        let share = |moved: u64| if buffers > 1 { (most - moved).div_ceil(buffers as u64).max(least) } else { u64::MAX };
        let mut limit = share(0);
        let mut first = vec![NONE; n];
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
                let shared = cur.len() as u64 >= limit;
                if !shared && cur_load.len() + was_stamp.len() <= cap && cur_ifaces + ifaces <= iface_cap {
                    for &(p, _) in &was_stamp {
                        first[p] = first[p].min(c);
                    }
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
                limit = share(moved);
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
            first,
            any_order: buffers > 1,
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
    let mut filled = vec![false; n];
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
            if let Some(&Some((to, octant))) = inp.covers.get(i).filter(|_| p < n_owned) {
                let place = CoverPlace {
                    from: p as i64,
                    to: to as i64,
                    octant: octant as i64,
                };
                ch.covers.push(place);
                out.covers.push(place);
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
        // (the first chunk that loads a ghost waits for it alone, Q-D22)
        let first = order.iter().copied().filter(|&i| i >= n_real && !covered(i) && cut.idle[i]);
        out.fills.push(first.filter(|&i| !std::mem::replace(&mut filled[i], true)).map(|i| inp.slots[i]).collect());
        ch.dst.extend_from_slice(&ch.slots[..n_direct]);
        for &s in &ch.slots[n_direct..n_owned] {
            let at = held_place(out.held.len());
            ch.dst.push(at);
            out.held_at.push(at);
            out.held.push(s);
        }
        out.held_ends.push(out.held.len());
        out.chunks.push(ch);
    }
    out.any_order = cut.any_order;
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
    /// The parameters of the level above, and the sub-units of this level, for the restriction
    /// after the second step (`docs/spec/load_queue.md` Q-D13); None: the buffer makes none.
    pub above: Option<(CompParams, u32)>,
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

    /// The parameters of the level after the window, of the level above and the sub-units of the
    /// restriction, when the window ends with the second step of the level.
    fn restricts(&self) -> Option<(CompParams, CompParams, u32)> {
        // after both steps the stored distributions carry the force of the last one, as the second
        // entry of the parameters says whether the window has one step or two
        self.above.filter(|_| self.after() == 0).map(|(coarse, n_child)| (self.prm[1], coarse, n_child))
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
    /// The covered cells above its patches [`Chunk::covers`], after a window that ends with the
    /// second step of the level.
    pub covers: Option<CoverRows<'a>>,
    /// The range record of its passes.
    pub range: u32,
}

/// What the restriction writes for the eight covered cells above each of `n` patches
/// (`lbm_pool_cover_rows`), in host memory.
pub struct CoverRows<'a> {
    raw: cffi::LbmPoolCoverRows,
    n: u64,
    of: std::marker::PhantomData<&'a [u8]>,
}

/// Bytes of the buffers of [`CoverRows`] of one patch: F, E, A, nu~, `omega` and `S F2` of the
/// k-omega SST model, r.
const COVER_BYTES: [usize; 6] = [Q * 8 * 8, 8 * 8, 8 * 8, 8 * 8, 2 * 8 * 8, 8 * 4];

/// Bytes of [`COVER_BYTES`] of one patch together (the rows of the models counted whether there
/// is one or not).
const COVER_ALL: usize = COVER_BYTES[0] + COVER_BYTES[1] + COVER_BYTES[2] + COVER_BYTES[3] + COVER_BYTES[4] + COVER_BYTES[5];

/// The buffers of [`CoverRows`] of `cap` patches behind each other at `base`, which is aligned to
/// 8 bytes.
///
/// # Safety
/// `base` is memory of `cap * COVER_ALL` bytes.
unsafe fn cover_rows(base: *mut u8, cap: usize) -> cffi::LbmPoolCoverRows {
    // SAFETY: the caller's.
    let at = |k: usize| unsafe { base.add(cap * COVER_BYTES[..k].iter().sum::<usize>()) };
    cffi::LbmPoolCoverRows {
        f: at(0) as *mut c_void,
        e: at(1) as *mut i64,
        a: at(2) as *mut f64,
        nt: at(3) as *mut f64,
        sst: at(4) as *mut f64,
        r: at(5) as *mut u32,
    }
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
    /// The rows the buffer carries: those of the home's run.
    fn rows(&self) -> TransitRows;
    /// Threads [`TransitExec::run`] works with: two when `pack` and `put` run at once.
    fn sides(&self) -> usize;
    /// The chunks `work.take` names, one after the other until it names none (it is asked when
    /// there is room for one): `work.pack` fills host memory with the rows of the chunk's patches
    /// (and, when the window is the second step of its level, the sums of its interface patches);
    /// the chunk's tables and these rows go into the slots `[0, n)` with the roles
    /// [`Chunk::roles`], then come the passes of the steps `win` ([`window_passes`]), the fine
    /// refluxing pass after each, the coarse one after the last and the covered cells above;
    /// `work.put` takes the rows [`DOWN_ROWS`] of the first [`Chunk::n_owned`] patches, the sums
    /// and the covered cells. A chunk is packed before any later one is put back; a later one may
    /// be packed while an earlier one is put back.
    fn run(&mut self, chunks: &[Chunk], win: &WindowSteps, work: ChunkWork<'_>) -> Result<RunTimes, KernelError>;
    /// The size of the pieces the work of a chunk is handed to the device in ([`Pieces`]); a
    /// buffer in host memory has none.
    fn set_pieces(&mut self, _pieces: Pieces) {}
}

/// How much of a chunk's work is queued on a device at once: patches of a pass and bytes of a
/// copy. The device runs what is queued in the order it came in, whatever the stream, so the
/// passes of its own patches wait for a piece or two.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pieces {
    pub slots: u64,
    pub bytes: usize,
}

impl Pieces {
    /// Seconds a piece takes: long against the time it takes to queue it (some ten
    /// microseconds), short against an exchange between two passes.
    const TIME: f64 = 2e-3;

    /// The pieces of a device that steps `speed` cells a second and takes `rate` bytes a second.
    /// A collision or a flux pass is about half of a step.
    pub fn of(speed: f64, rate: Option<f64>) -> Pieces {
        let slots = 2.0 * Self::TIME * speed / CELLS as f64;
        Pieces {
            slots: if slots >= 1.0 { slots as u64 } else { Pieces::default().slots },
            bytes: rate.filter(|&r| r * Self::TIME >= 1.0).map_or(Pieces::default().bytes, |r| (r * Self::TIME) as usize),
        }
    }
}

impl Default for Pieces {
    /// Before a device is measured.
    fn default() -> Self {
        Pieces { slots: 4096, bytes: 32 << 20 }
    }
}

/// The host's side of [`TransitExec::run`].
pub struct ChunkWork<'a> {
    /// The next chunk for this buffer; None when there is none left for it.
    pub take: &'a mut (dyn FnMut() -> Option<usize> + Send),
    pub pack: &'a mut (dyn FnMut(usize, Staged<'_>) -> Result<(), KernelError> + Send),
    pub put: &'a mut (dyn FnMut(usize, ChunkOut<'_>) -> Result<(), KernelError> + Send),
}

/// Seconds of one [`TransitExec::run`], as in [`TransitTimes`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RunTimes {
    pub fill: f64,
    pub load: f64,
    pub compute: f64,
    pub back: f64,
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
    if chunk.covers.len() > chunk.n_moved {
        return Err(KernelError::invalid(format!("{who}: a chunk of {} moved patches with {} covered octants", chunk.n_moved, chunk.covers.len())));
    }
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
    /// The covered cells above the patches of a chunk ([`cover_rows`]).
    covers: Vec<u64>,
    cap: u64,
    rows: TransitRows,
    /// The last launch until [`CpuTransit::finish`].
    done: Option<CpuDone>,
}

/// A chunk a [`CpuTransit`] has run.
#[derive(Clone, Copy)]
struct CpuDone {
    /// The bytes of its rows in the stage.
    bytes: usize,
    n_ifaces: usize,
    /// The patches whose covered cells the buffer made; None: the window made none.
    n_covers: Option<usize>,
    range: u32,
}

/// Buffer `k` of the rows `kind` in the fields of a buffer in host memory.
fn cpu_field(f: &mut CompStepFields, kind: TransitRows, k: usize) -> &mut [u8] {
    // the buffers that only come back: M and, with the k-omega SST model, the copies after it
    if k == kind.up() {
        return bytes_of_mut(&mut f.comp.m);
    }
    if k > kind.up() {
        return bytes_of_mut(&mut f.comp.mt);
    }
    match k {
        0 => bytes_of_mut(&mut f.f[0]),
        1 => bytes_of_mut(&mut f.comp.e),
        2 => bytes_of_mut(&mut f.comp.a),
        3 => bytes_of_mut(&mut f.comp.r),
        4 => bytes_of_mut(&mut f.comp.nt),
        5 => bytes_of_mut(&mut f.comp.dist),
        _ => bytes_of_mut(&mut f.comp.sst),
    }
}

impl CpuTransit {
    /// Host bytes of one slot of the buffer: the fields and tables of a set
    /// ([`GpuTransit::set_device_bytes`]) and the rows on their way.
    pub fn host_bytes(rows: TransitRows) -> u64 {
        GpuTransit::set_device_bytes(rows) + rows.down_bytes() as u64
    }

    /// A buffer of `capacity` slots; `split` as that of the trees ([`Split::new`]).
    pub fn new(capacity: u64, split: Split) -> Self {
        Self::new_rows(capacity, split, TransitRows::default())
    }

    /// [`CpuTransit::new`] for the rows `rows`.
    pub fn new_rows(capacity: u64, split: Split, rows: TransitRows) -> Self {
        let mut f = CompStepFields::new_aa(capacity);
        if rows.sa {
            f.comp.enable_sa();
        }
        if rows.sst {
            f.comp.enable_sst();
        }
        CpuTransit {
            f,
            rows,
            nbr: vec![-1; capacity as usize * NBR],
            origin: vec![0; crate::tree::origin_entries(capacity) as usize],
            split: split.patches(),
            stage: Vec::new(),
            acc: vec![0.0; iface_capacity(capacity) as usize * ACC_BYTES[0] / 8],
            eacc: vec![0; iface_capacity(capacity) as usize * ACC_BYTES[1] / 8],
            covers: Vec::new(),
            cap: capacity,
            done: None,
        }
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

impl CpuTransit {
    /// The covered cells above the patches `places`, whose steps are done.
    fn cover(&mut self, places: &[CoverPlace], fine: &CompParams, coarse: &CompParams, n_child: u32) -> Result<(), KernelError> {
        if places.is_empty() {
            return Ok(());
        }
        let cap = self.cap as usize;
        self.covers.resize(cap * COVER_ALL / 8, 0);
        // SAFETY: memory for `cap` patches.
        let rows = CoverView(unsafe { cover_rows(self.covers.as_mut_ptr() as *mut u8, cap) });
        let view = PassView(self.f.raw(&self.nbr, &self.origin, "CpuTransit::cover")?, *fine);
        run(places.len() as u64, self.split, |_, b, e| {
            let (v, to) = (view, rows);
            // SAFETY: as in `pass`; rows for no fewer patches than the list has (`check_chunk`), and
            // each range writes its own.
            check(unsafe { cffi::lbm_pool_cpu_comp_cover_make(&v.0, 0, places.as_ptr(), b, e, &v.1, coarse, n_child, &to.0) })
        })?;
        Ok(())
    }
}

impl CpuTransit {
    /// Host memory for `bytes` bytes of rows and the sums of `n_acc` interface patches of the
    /// next chunk, until its [`CpuTransit::launch`].
    fn stage(&mut self, bytes: usize, n_acc: usize) -> Result<Staged<'_>, KernelError> {
        let who = "CpuTransit::stage";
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

    /// The staged chunk in, its passes, and its results into the stage.
    fn launch(&mut self, chunk: &Chunk, win: &WindowSteps) -> Result<(), KernelError> {
        let who = "CpuTransit::launch";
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
        let mut n_covers = None;
        if let Some((fine, coarse, n_child)) = win.restricts() {
            self.cover(&chunk.covers, &fine, &coarse, n_child)?;
            n_covers = Some(chunk.covers.len());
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
        self.done = Some(CpuDone {
            bytes,
            n_ifaces: chunk.ifaces.len() + chunk.coarse.len(),
            n_covers,
            range: std::mem::take(&mut self.f.range),
        });
        Ok(())
    }

    /// The results of the last launch.
    fn finish(&mut self) -> Result<ChunkOut<'_>, KernelError> {
        let who = "CpuTransit::finish";
        let d = self.done.take().ok_or_else(|| KernelError::invalid(format!("{who}: no chunk was launched")))?;
        let base = self.covers.as_mut_ptr() as *mut u8;
        Ok(ChunkOut {
            rows: &self.stage[..d.bytes],
            acc: [
                &bytes_of(&self.acc)[..d.n_ifaces * ACC_BYTES[0]],
                &bytes_of(&self.eacc)[..d.n_ifaces * ACC_BYTES[1]],
            ],
            covers: d.n_covers.filter(|&n| n > 0).map(|n| CoverRows {
                // SAFETY: the memory of `cap` patches the launch made the rows in.
                raw: unsafe { cover_rows(base, self.cap as usize) },
                n: n as u64,
                of: std::marker::PhantomData,
            }),
            range: d.range,
        })
    }
}

impl TransitExec for CpuTransit {
    fn capacity(&self) -> u64 {
        self.cap
    }

    fn rows(&self) -> TransitRows {
        self.rows
    }

    fn sides(&self) -> usize {
        1
    }

    fn run(&mut self, chunks: &[Chunk], win: &WindowSteps, work: ChunkWork<'_>) -> Result<RunTimes, KernelError> {
        let mut times = RunTimes::default();
        let up = self.rows.up_bytes();
        while let Some(c) = (work.take)() {
            let chunk = &chunks[c];
            let t0 = Instant::now();
            let n_acc = if win.carries() { chunk.ifaces.len() } else { 0 };
            (work.pack)(c, self.stage(chunk.n() * up, n_acc)?)?;
            let t1 = Instant::now();
            self.launch(chunk, win)?;
            let t2 = Instant::now();
            (work.put)(c, self.finish()?)?;
            times.fill += (t1 - t0).as_secs_f64();
            times.compute += (t2 - t1).as_secs_f64();
            times.back += t2.elapsed().as_secs_f64();
        }
        Ok(times)
    }
}

// ==================== async load movement: begin (amr_pool.md 14.42, C-D69)
/// Where the parts of the page-locked memory of the way into a set of `cap` slots lie: the rows
/// of a chunk ([`UP_ROWS`], at 0), its tables (neighbours, origins, interface patches, the
/// patches whose covered cells come back, roles), the sums its first fine pass goes on from, and
/// zeros that clear the counter and the range record.
#[derive(Clone, Copy)]
struct UpLayout {
    nbr: usize,
    origin: usize,
    ifaces: usize,
    acc: [usize; 2],
    places: usize,
    role: usize,
    zero: usize,
    bytes: usize,
}

/// The same of the way back: the rows ([`DOWN_ROWS`], at 0), the sums of the interface patches,
/// the covered cells, the counter and the range record of the passes.
#[derive(Clone, Copy)]
struct DownLayout {
    acc: [usize; 2],
    covers: usize,
    counter: usize,
    range: usize,
    bytes: usize,
}

impl UpLayout {
    fn new(cap: usize, rows: TransitRows) -> Self {
        let up8 = |x: usize| x.div_ceil(8) * 8;
        let n_ifaces = iface_capacity(cap as u64) as usize;
        let nbr = up8(cap * rows.up_bytes());
        let origin = nbr + cap * NBR * 8;
        let ifaces = origin + up8(cap * 12);
        let acc = ifaces + n_ifaces * std::mem::size_of::<MovedIface>();
        let eacc = acc + n_ifaces * ACC_BYTES[0];
        let places = eacc + n_ifaces * ACC_BYTES[1];
        let role = places + cap * std::mem::size_of::<CoverPlace>();
        let zero = role + up8(cap);
        UpLayout {
            nbr,
            origin,
            ifaces,
            acc: [acc, eacc],
            places,
            role,
            zero,
            bytes: zero + 16,
        }
    }
}

impl DownLayout {
    fn new(cap: usize, rows: TransitRows) -> Self {
        let n_ifaces = iface_capacity(cap as u64) as usize;
        let acc = (cap * rows.down_bytes()).div_ceil(8) * 8;
        let eacc = acc + n_ifaces * ACC_BYTES[0];
        let covers = eacc + n_ifaces * ACC_BYTES[1];
        let counter = covers + cap * COVER_ALL;
        let range = counter + 8;
        DownLayout {
            acc: [acc, eacc],
            covers,
            counter,
            range,
            bytes: range + 8,
        }
    }
}

/// Page-locked host memory for one chunk on its way into a set or back, with a mark in the
/// stream of the set behind the last copy that uses it.
struct HostPart {
    device: i32,
    host: *mut u8,
    bytes: usize,
    done: *mut c_void,
}

impl HostPart {
    fn new(device: i32, bytes: usize) -> Result<Self, KernelError> {
        let mut done = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe { cffi::lbm_pool_gpu_event_new(device, &mut done) })?;
        let mut host = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        if let Err(e) = check(unsafe { cffi::lbm_pool_gpu_host_alloc(device, bytes as u64, &mut host) }) {
            // SAFETY: the event made above.
            let _ = unsafe { cffi::lbm_pool_gpu_event_free(device, done) };
            return Err(e);
        }
        // SAFETY: the memory just made.
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, bytes) };
        Ok(HostPart {
            device,
            host: host as *mut u8,
            bytes,
            done,
        })
    }

    /// Waits for the copies before the last mark.
    fn wait(&self) -> Result<(), KernelError> {
        // SAFETY: the part's event.
        check(unsafe { cffi::lbm_pool_gpu_event_sync(self.device, self.done) })
    }

    /// The mark behind what `set` has queued.
    fn mark(&self, set: &GpuSet) -> Result<(), KernelError> {
        // SAFETY: the part's event and the set's stream.
        check(unsafe { cffi::lbm_pool_gpu_event_record(self.device, self.done, set.stream) })
    }

    /// `n` values at `at`.
    ///
    /// # Safety
    /// No copy that is queued uses them, and no other reference to them lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part<T: Copy>(&self, at: usize, n: usize) -> &mut [T] {
        assert!(at + n * std::mem::size_of::<T>() <= self.bytes, "page-locked memory of {} bytes", self.bytes);
        // SAFETY: the caller's; the layouts align every part to 8 bytes.
        unsafe { std::slice::from_raw_parts_mut(self.host.add(at) as *mut T, n) }
    }
}

impl Drop for HostPart {
    fn drop(&mut self) {
        // SAFETY: made by the library on this device; the copies that use the memory are waited
        // for first.
        unsafe {
            let _ = cffi::lbm_pool_gpu_event_sync(self.device, self.done);
            let _ = cffi::lbm_pool_gpu_host_free(self.device, self.host as *mut c_void);
            let _ = cffi::lbm_pool_gpu_event_free(self.device, self.done);
        }
    }
}

/// A macroscopic pass takes about an eighth of the time of a collision or a flux pass.
const MACRO_PIECES: u64 = 8;

/// One set of a transit buffer on a CUDA device: fields of no tree with their tables and a
/// stream of their own.
struct GpuSet {
    device: i32,
    f: GpuCompStepFields,
    nbr: DeviceBuf,
    origin: DeviceBuf,
    /// The interface patches of a chunk and their sums ([`ACC_BYTES`]).
    ifaces: DeviceBuf,
    acc: [DeviceBuf; 2],
    /// The patches [`Chunk::covers`] and the covered cells above them ([`cover_rows`]).
    places: DeviceBuf,
    covers: DeviceBuf,
    stream: *mut c_void,
    /// Marks behind the last pieces queued on the stream ([`Pace`]).
    marks: [*mut c_void; Pace::QUEUED],
}

/// The work a set queues for one chunk, held short: a piece is queued once the piece
/// [`Pace::QUEUED`] before it is done. The device runs what is queued in the order it came in,
/// whatever the stream, so the passes and copies of the device's own patches wait for a few
/// pieces and not for whole chunks (`docs/spec/load_queue.md` Q-D18).
struct Pace<'a> {
    set: &'a GpuSet,
    /// Bytes of copies in one piece.
    most: usize,
    at: usize,
    /// Bytes of copies queued since the last mark.
    bytes: usize,
}

impl<'a> Pace<'a> {
    /// Pieces of one set that are queued at once: one runs, the next one waits for it.
    const QUEUED: usize = 2;

    fn new(set: &'a GpuSet, most: usize) -> Self {
        Pace { set, most, at: 0, bytes: 0 }
    }

    /// The end of a piece: marks it, and waits until no more than `QUEUED - 1` are left.
    fn piece(&mut self) -> Result<(), KernelError> {
        let set = self.set;
        // SAFETY: the set's event and stream.
        check(unsafe { cffi::lbm_pool_gpu_event_record(set.device, set.marks[self.at], set.stream) })?;
        self.at = (self.at + 1) % Self::QUEUED;
        self.bytes = 0;
        // SAFETY: as above.
        check(unsafe { cffi::lbm_pool_gpu_event_sync(set.device, set.marks[self.at]) })
    }

    /// [`GpuSet::copy`] in pieces.
    fn copy(&mut self, dev: *mut c_void, part: &HostPart, at: usize, bytes: usize, to_device: bool) -> Result<(), KernelError> {
        let mut done = 0;
        while done < bytes {
            let n = (bytes - done).min(self.most - self.bytes);
            // SAFETY: inside the device buffer, whose part of `bytes` bytes the caller names.
            let dev = unsafe { (dev as *mut u8).add(done) } as *mut c_void;
            self.set.copy(dev, part, at + done, n, to_device)?;
            done += n;
            self.bytes += n;
            if self.bytes == self.most {
                self.piece()?;
            }
        }
        Ok(())
    }
}

/// What the launch of a chunk tells the other threads of the window and waits for.
///
/// The sets take turns with their passes, in the order of the chunks. A device runs the pieces
/// of two streams in turn, so two sets that compute at the same time end at the same time, copy
/// at the same time and never come apart again: nothing overlaps then but pieces of the same
/// kind, and a chunk takes its copies and its passes one after the other. With turns one set's
/// copies go on during the other set's passes (`docs/spec/load_queue.md` Q-D24).
struct Signals<L, T, P, R> {
    /// The copies in are queued.
    loaded: L,
    /// Waits for the passes of the chunk before: false when they will not come.
    turn: T,
    /// The passes are queued.
    passed: P,
    /// Waits for room for the results: false when there will be none.
    room: R,
}

/// A chunk a [`GpuTransit`] has queued: its owned patches, its interface patches and the patches
/// whose covered cells come back.
#[derive(Clone, Copy)]
struct Launched {
    owned: usize,
    ifaces: usize,
    covers: usize,
}

impl GpuSet {
    fn new(device: i32, capacity: u64, rows: TransitRows) -> Result<Self, KernelError> {
        let cap = capacity as usize;
        let mut f = GpuCompStepFields::new_aa(device, capacity)?;
        if rows.sa {
            f.enable_sa()?;
        }
        if rows.sst {
            f.enable_sst()?;
        }
        let nbr = DeviceBuf::filled(device, (cap * NBR).max(1), -1i64)?;
        let origin = DeviceBuf::filled(device, (cap * 3).max(1), 0i32)?;
        let n_ifaces = iface_capacity(capacity) as usize;
        let words = |bytes: usize| DeviceBuf::filled(device, (n_ifaces * bytes / 8).max(1), 0u64);
        let ifaces = words(std::mem::size_of::<MovedIface>())?;
        let acc = [words(ACC_BYTES[0])?, words(ACC_BYTES[1])?];
        let places = DeviceBuf::filled(device, (cap * std::mem::size_of::<CoverPlace>() / 8).max(1), 0u64)?;
        let covers = DeviceBuf::filled(device, (cap * COVER_ALL / 8).max(1), 0u64)?;
        let mut stream = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe { cffi::lbm_pool_gpu_stream_new(device, &mut stream) })?;
        let mut set = GpuSet {
            device,
            f,
            nbr,
            origin,
            ifaces,
            acc,
            places,
            covers,
            stream,
            marks: [std::ptr::null_mut(); Pace::QUEUED],
        };
        for mark in &mut set.marks {
            // SAFETY: valid out pointer; a set with fewer marks frees what it has.
            check(unsafe { cffi::lbm_pool_gpu_event_new(device, mark) })?;
        }
        Ok(set)
    }

    /// Queues a copy between the page-locked memory `part` at `at` and device memory.
    fn copy(&self, dev: *mut c_void, part: &HostPart, at: usize, bytes: usize, to_device: bool) -> Result<(), KernelError> {
        if bytes == 0 {
            return Ok(());
        }
        assert!(at + bytes <= part.bytes, "page-locked memory of {} bytes", part.bytes);
        // SAFETY: inside the part, as just checked; the device range lies in a buffer of the set
        // (the callers keep to its capacity); the host memory is not used before its mark is
        // waited for.
        let host = unsafe { part.host.add(at) } as *mut c_void;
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
        if rows.sst {
            let (sst, mt) = c
                .sst
                .as_ref()
                .ok_or_else(|| KernelError::invalid("GpuTransit: the fields have no rows of the k-omega SST model"))?;
            b[6] = sst.ptr();
            b[rows.up() + 1] = mt.ptr();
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
            for &mark in &self.marks {
                let _ = cffi::lbm_pool_gpu_event_free(self.device, mark);
            }
            let _ = cffi::lbm_pool_gpu_stream_free(self.device, self.stream);
        }
    }
}

/// A transit buffer on a CUDA device: [`GpuTransit::SETS`] sets of fields, each with a stream
/// of its own (C-D69), and page-locked host memory for the chunks on their way in
/// ([`GpuTransit::UPS`]) and back ([`GpuTransit::DOWNS`]). Every copy (rows, tables, the counters
/// of the passes) and every pass of a chunk is queued on its set's stream, so the device's own
/// passes go on meanwhile and one set's copies overlap the other set's passes. One thread packs
/// the chunks, one a set queues them piece by piece, another waits for them and puts their
/// results back (`docs/spec/load_queue.md` Q-D16, Q-D18): chunk `j` takes the set, the memory in
/// and the memory back of the numbers `j % SETS`, `j % UPS` and `j % DOWNS`.
pub struct GpuTransit {
    device: i32,
    cap: u64,
    rows: TransitRows,
    up: UpLayout,
    down: DownLayout,
    // (dropped in this order: the memory waits for the copies of the streams)
    ups: Vec<HostPart>,
    downs: Vec<HostPart>,
    sets: Vec<GpuSet>,
    pieces: Pieces,
}

// SAFETY: the handle owns its device and host memory and its streams; every library call
// selects the device for the calling thread first.
unsafe impl Send for GpuTransit {}

impl GpuTransit {
    /// Sets of fields: one runs a chunk while the other is emptied and filled.
    pub const SETS: usize = 2;
    /// Page-locked memory for chunks on their way in: one is packed while another is copied. As
    /// many as sets, so that the memory of a chunk is the one its set's chunk before has used.
    const UPS: usize = Self::SETS;
    /// Page-locked memory for chunks on their way back: one is put into its places while the
    /// sets copy theirs.
    const DOWNS: usize = 3;
    /// Bytes of the interface patches and their sums per slot of one set
    /// ([`iface_capacity`]: one interface patch to two slots).
    const IFACE_BYTES: usize = (std::mem::size_of::<MovedIface>() + ACC_BYTES[0] + ACC_BYTES[1]) / 2;
    /// Bytes of a patch whose covered cells come back, and of these cells.
    const COVER_SLOT_BYTES: usize = std::mem::size_of::<CoverPlace>() + COVER_ALL;

    /// Device bytes of one slot of one set (fields and tables); with the Spalart-Allmaras
    /// model `nu~` and the wall distance too, and with the k-omega SST model `omega`, `S F2`
    /// and the two copies as well.
    pub fn set_device_bytes(rows: TransitRows) -> u64 {
        let sa = if rows.sa { CELLS * (8 + 4) } else { 0 } + if rows.sst { 4 * CELLS * 8 } else { 0 };
        (Q * CELLS * 8 + M_ROWS * CELLS * 8 + 3 * CELLS * 8 + CELLS * (8 + 8 + 4 + 1) + 2 + NBR * 8 + 12 + sa + Self::IFACE_BYTES + Self::COVER_SLOT_BYTES) as u64
    }

    /// Device bytes of one slot of the buffer: every set.
    pub fn device_bytes(rows: TransitRows) -> u64 {
        Self::SETS as u64 * Self::set_device_bytes(rows)
    }

    /// Page-locked host bytes of one slot of the buffer: the rows and tables on their way in and
    /// the results on their way back.
    pub fn host_bytes(rows: TransitRows) -> u64 {
        let up = rows.up_bytes() + NBR * 8 + 12 + 1 + Self::IFACE_BYTES + std::mem::size_of::<CoverPlace>();
        let down = rows.down_bytes() + (ACC_BYTES[0] + ACC_BYTES[1]) / 2 + COVER_ALL;
        (Self::UPS * up + Self::DOWNS * down) as u64
    }

    /// A buffer of [`GpuTransit::SETS`] sets of `capacity` slots on `device`.
    pub fn new(device: i32, capacity: u64) -> Result<Self, KernelError> {
        Self::new_rows(device, capacity, TransitRows::default())
    }

    /// [`GpuTransit::new`] for the rows `rows`.
    pub fn new_rows(device: i32, capacity: u64, rows: TransitRows) -> Result<Self, KernelError> {
        let (up, down) = (UpLayout::new(capacity as usize, rows), DownLayout::new(capacity as usize, rows));
        let parts = |n: usize, bytes: usize| (0..n).map(|_| HostPart::new(device, bytes)).collect::<Result<Vec<_>, _>>();
        Ok(GpuTransit {
            device,
            cap: capacity,
            rows,
            up,
            down,
            ups: parts(Self::UPS, up.bytes)?,
            downs: parts(Self::DOWNS, down.bytes)?,
            sets: (0..Self::SETS).map(|_| GpuSet::new(device, capacity, rows)).collect::<Result<_, _>>()?,
            pieces: Pieces::default(),
        })
    }

    /// The tables of chunk `j` in its page-locked memory, and the room for its rows and for the
    /// sums of its interface patches, once the copies of the chunk before it there are done.
    ///
    /// # Safety
    /// One thread calls this, for one chunk after the other; the copies of chunk `j - UPS` are
    /// queued (the `loaded` of its [`GpuTransit::launch`]), and what this returned is gone before
    /// the launch of chunk `j`.
    unsafe fn stage(&self, j: usize, chunk: &Chunk, win: &WindowSteps) -> Result<Staged<'_>, KernelError> {
        let n = check_chunk(chunk, self.cap, "GpuTransit::stage")?;
        let (lay, part) = (&self.up, &self.ups[j % Self::UPS]);
        part.wait()?;
        let (ni, nc) = (chunk.ifaces.len(), chunk.coarse.len());
        let n_acc = if win.carries() { ni } else { 0 };
        // SAFETY: the caller's: no copy is queued that uses the memory; the parts of the layout
        // do not overlap. The slots of the coarse pass lie behind the interface patches of the
        // fine one, in the room of as many more (`check_chunk`).
        unsafe {
            part.part::<i64>(lay.nbr, n * NBR).copy_from_slice(&chunk.nbr);
            part.part::<i32>(lay.origin, n * 3).copy_from_slice(&chunk.origin);
            part.part::<u8>(lay.role, n).copy_from_slice(&chunk.roles);
            part.part::<MovedIface>(lay.ifaces, ni).copy_from_slice(&chunk.ifaces);
            part.part::<i64>(lay.ifaces + ni * std::mem::size_of::<MovedIface>(), nc).copy_from_slice(&chunk.coarse);
            part.part::<CoverPlace>(lay.places, chunk.covers.len()).copy_from_slice(&chunk.covers);
            Ok(Staged {
                rows: part.part(0, n * self.rows.up_bytes()),
                acc: std::array::from_fn(|k| part.part(lay.acc[k], n_acc * ACC_BYTES[k])),
            })
        }
    }

    /// Queues chunk `j`, packed in the memory of its [`GpuTransit::stage`], piece by piece
    /// ([`Pace`]): the copies in, the passes once the set has its turn, and the copies into its
    /// memory for the way back once there is room, with the calls of [`Signals`] between them.
    /// None when one of the calls that wait returns false.
    ///
    /// # Safety
    /// One thread launches the chunks of a set, one after the other. The memory of the stage is
    /// not touched before `loaded`, and the results of chunk `j - DOWNS` are no longer used when
    /// `room` returns true.
    unsafe fn launch(
        &self,
        j: usize,
        chunk: &Chunk,
        win: &WindowSteps,
        at: Signals<impl FnOnce(), impl FnOnce() -> bool, impl FnOnce(), impl FnOnce() -> bool>,
    ) -> Result<Option<Launched>, KernelError> {
        let who = "GpuTransit::launch";
        win.check(who)?;
        let n = check_chunk(chunk, self.cap, who)?;
        let (device, kind) = (self.device, self.rows);
        let (set, part, lay) = (&self.sets[j % Self::SETS], &self.ups[j % Self::UPS], &self.up);
        let (ni, nc) = (chunk.ifaces.len(), chunk.coarse.len());
        let (iface_bytes, coarse_bytes) = (ni * std::mem::size_of::<MovedIface>(), nc * 8);
        let covers = win.restricts().map(|r| (r, chunk.covers.len()));
        let mut q = Pace::new(set, self.pieces.bytes);
        // in: tables, cleared counters, rows, the sums the fine pass goes on from
        q.copy(set.nbr.ptr(), part, lay.nbr, n * NBR * 8, true)?;
        q.copy(set.origin.ptr(), part, lay.origin, n * 12, true)?;
        q.copy(set.f.role.ptr(), part, lay.role, n, true)?;
        q.copy(set.ifaces.ptr(), part, lay.ifaces, iface_bytes + coarse_bytes, true)?;
        if let Some((_, nv)) = covers {
            q.copy(set.places.ptr(), part, lay.places, nv * std::mem::size_of::<CoverPlace>(), true)?;
        }
        q.copy(set.f.counter.ptr(), part, lay.zero, 8, true)?;
        q.copy(set.f.range.ptr(), part, lay.zero, 4, true)?;
        let bufs = set.row_bufs(kind)?;
        let o = offsets(kind, n);
        for (k, &rb) in kind.row_bytes().iter().enumerate().take(kind.up()) {
            q.copy(bufs[k], part, o[k], n * rb, true)?;
        }
        if win.carries() {
            for (k, &rb) in ACC_BYTES.iter().enumerate() {
                q.copy(set.acc[k].ptr(), part, lay.acc[k], ni * rb, true)?;
            }
        }
        part.mark(set)?;
        q.piece()?;
        (at.loaded)();
        if !(at.turn)() {
            return Ok(None);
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
                let most = match w.pass {
                    cffi::LBM_POOL_COMP_COLLIDE | cffi::LBM_POOL_COMP_FLUX => self.pieces.slots,
                    cffi::LBM_POOL_COMP_MACRO => MACRO_PIECES * self.pieces.slots,
                    _ => u64::MAX,
                };
                let mut done = 0;
                while done < w.n {
                    let m = most.min(w.n - done);
                    // SAFETY: device fields of `cap` slots with their own tables on this device;
                    // the pass is queued on the set's stream after the copies in. A cell of a pass
                    // reads nothing that another cell of it writes, so its slots may go apart.
                    check(unsafe { cffi::lbm_pool_gpu_comp_pass_range(device, set.stream, &raw, w.pass, w.arg, parity, w.begin + done, m, &p, counter) })?;
                    q.piece()?;
                    done += m;
                }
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
        // the covered cells above the moved patches, after the second step of the level
        let mut nv = 0;
        if let Some(((fine, coarse, n_child), n_covers)) = covers {
            nv = n_covers;
            // packed for the `nv` patches, so that one copy brings them back
            // SAFETY: the set's device memory for `cap` patches, no fewer than `nv` (`check_chunk`).
            let mut rows = unsafe { cover_rows(set.covers.ptr() as *mut u8, nv) };
            if !kind.sa {
                rows.nt = std::ptr::null_mut();
            }
            if !kind.sst {
                rows.sst = std::ptr::null_mut();
            }
            // SAFETY: as for the passes; the kernel writes the rows of the `nv` patches.
            check(unsafe {
                cffi::lbm_pool_gpu_comp_cover_make(
                    device,
                    set.stream,
                    &raw,
                    0,
                    set.places.ptr() as *const CoverPlace,
                    nv as u64,
                    &fine,
                    &coarse,
                    n_child,
                    &rows,
                    counter,
                )
            })?;
        }
        (at.passed)();
        q.piece()?;
        if !(at.room)() {
            return Ok(None);
        }
        let (part, lay) = (&self.downs[j % Self::DOWNS], &self.down);
        q.copy(set.covers.ptr(), part, lay.covers, nv * COVER_ALL, false)?;
        // out: the owned patches' rows, the sums, the counters
        let no = chunk.n_owned;
        let o = offsets(kind, no);
        for (k, &rb) in kind.row_bytes().iter().enumerate() {
            q.copy(bufs[k], part, o[k], no * rb, false)?;
        }
        for (k, &rb) in ACC_BYTES.iter().enumerate() {
            q.copy(set.acc[k].ptr(), part, lay.acc[k], (ni + nc) * rb, false)?;
        }
        q.copy(set.f.counter.ptr(), part, lay.counter, 8, false)?;
        q.copy(set.f.range.ptr(), part, lay.range, 4, false)?;
        part.mark(set)?;
        q.piece()?;
        Ok(Some(Launched {
            owned: no,
            ifaces: ni + nc,
            covers: nv,
        }))
    }

    /// The end of chunk `j` and its results.
    ///
    /// # Safety
    /// Its launch returned `l`, and what this returns is gone before the launch of chunk
    /// `j + DOWNS`.
    unsafe fn finish(&self, j: usize, l: &Launched) -> Result<ChunkOut<'_>, KernelError> {
        let who = "GpuTransit::finish";
        let (part, lay) = (&self.downs[j % Self::DOWNS], &self.down);
        part.wait()?;
        // SAFETY: the copies into the memory are done, and the next ones are queued only after
        // the caller has let go of it.
        unsafe {
            let count = part.part::<u64>(lay.counter, 1)[0];
            if count >= 1 << 40 {
                return Err(KernelError::invalid(format!("{who}: {} elements read or wrote outside the fields", count >> 40)));
            }
            Ok(ChunkOut {
                rows: part.part(0, offsets(self.rows, l.owned)[self.rows.down()]),
                acc: std::array::from_fn(|k| &*part.part(lay.acc[k], l.ifaces * ACC_BYTES[k])),
                covers: (l.covers > 0).then(|| CoverRows {
                    raw: cover_rows(part.host.add(lay.covers), l.covers),
                    n: l.covers as u64,
                    of: std::marker::PhantomData,
                }),
                range: part.part::<u32>(lay.range, 1)[0],
            })
        }
    }
}

/// A buffer the threads of one window use.
#[derive(Clone, Copy)]
struct Common<'a>(&'a GpuTransit);
// SAFETY: the library may be called from every thread; one thread stages, one a set launches,
// and one waits for chunks that are launched and reads their results ([`GpuTransit::run`]).
unsafe impl Send for Common<'_> {}

impl<'a> Common<'a> {
    /// A method rather than the field, so that closures capture the `Send` wrapper.
    fn get(self) -> &'a GpuTransit {
        self.0
    }
}

impl TransitExec for GpuTransit {
    fn capacity(&self) -> u64 {
        self.cap
    }

    fn rows(&self) -> TransitRows {
        self.rows
    }

    fn sides(&self) -> usize {
        2
    }

    fn set_pieces(&mut self, pieces: Pieces) {
        self.pieces = Pieces {
            slots: pieces.slots.max(1),
            bytes: pieces.bytes.max(1),
        };
    }

    fn run(&mut self, chunks: &[Chunk], win: &WindowSteps, work: ChunkWork<'_>) -> Result<RunTimes, KernelError> {
        use std::sync::mpsc::channel;
        let ChunkWork { take, pack, put } = work;
        let this = Common(self);
        // a thread that ends takes its ends of the channels with it, so the others end after it,
        // each with the error that counts where one has failed
        let (mut to_launch, mut loaded, mut launched, mut emptied) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        // the turns of the passes: a message to a set for each chunk whose passes may be queued
        let (mut turns, mut turn_of): (Vec<_>, Vec<_>) = (0..Self::SETS).map(|_| channel::<()>()).unzip();
        turns.rotate_left(1);
        let (ours, queued, theirs) = std::thread::scope(|s| {
            let mut queues = Vec::new();
            for (set, (next, mine)) in turns.drain(..).zip(turn_of.drain(..)).enumerate() {
                let (packed, packed_of) = channel::<usize>();
                let (in_place, in_place_of) = channel::<()>();
                let (sent, sent_of) = channel::<(usize, Launched)>();
                let (room, room_of) = channel::<()>();
                to_launch.push(packed);
                loaded.push(in_place_of);
                launched.push(sent_of);
                emptied.push(room);
                queues.push(s.spawn(move || -> Result<(), KernelError> {
                    let this = this.get();
                    // (chunk `j` of this buffer is chunk `c` of the window)
                    for j in (set..).step_by(Self::SETS) {
                        let Ok(c) = packed_of.recv() else { break };
                        let chunk = &chunks[c];
                        // (chunks whose memory has had no results yet have none to wait for)
                        let room = || j < Self::DOWNS || room_of.recv().is_ok();
                        let loaded = || {
                            // (nobody waits for the last ones)
                            let _ = in_place.send(());
                        };
                        // (the first chunk has none before it)
                        let turn = || j == 0 || mine.recv().is_ok();
                        let passed = || {
                            // (nobody waits after the last chunk)
                            let _ = next.send(());
                        };
                        // SAFETY: this thread alone launches the set's chunks; the packing thread
                        // is done with the stage and takes it again after the first message; as
                        // many messages of room have come as chunks `DOWNS` before are put back.
                        let l = unsafe { this.launch(j, chunk, win, Signals { loaded, turn, passed, room })? };
                        if l.is_none_or(|l| sent.send((c, l)).is_err()) {
                            break;
                        }
                    }
                    Ok(())
                }));
            }
            let putter = s.spawn(move || -> Result<[f64; 2], KernelError> {
                let (this, mut t) = (this.get(), [0.0; 2]);
                for j in 0.. {
                    let t0 = Instant::now();
                    let Ok((c, l)) = launched[j % Self::SETS].recv() else { break };
                    // SAFETY: launched, and its memory is launched into again only after the
                    // message below.
                    let out = unsafe { this.finish(j, &l)? };
                    let t1 = Instant::now();
                    put(c, out)?;
                    t[0] += (t1 - t0).as_secs_f64();
                    t[1] += t1.elapsed().as_secs_f64();
                    // (nobody takes the last ones)
                    let _ = emptied[(j + Self::DOWNS) % Self::SETS].send(());
                }
                Ok(t)
            });
            let mut packer = move || -> Result<[f64; 2], KernelError> {
                let (this, mut t) = (this.get(), [0.0; 2]);
                for j in 0.. {
                    let t0 = Instant::now();
                    if j >= Self::UPS && loaded[j % Self::SETS].recv().is_err() {
                        break;
                    }
                    // (as late as it can be, so that the chunks go to who has room)
                    let Some(c) = take() else { break };
                    let t1 = Instant::now();
                    // SAFETY: this thread alone stages, one chunk after the other, and the copies
                    // of chunk `j - UPS` are queued: the message of its set.
                    pack(c, unsafe { this.stage(j, &chunks[c], win)? })?;
                    t[0] += t1.elapsed().as_secs_f64();
                    t[1] += (t1 - t0).as_secs_f64();
                    if to_launch[j % Self::SETS].send(c).is_err() {
                        break;
                    }
                }
                Ok(t)
            };
            let ours = packer();
            // its ends of the channels go with it: the other threads end after the last chunk
            drop(packer);
            let queued: Result<(), KernelError> = queues
                .into_iter()
                .try_for_each(|q| q.join().unwrap_or_else(|_| Err(KernelError::invalid("GpuTransit::run: a thread that queues the chunks panicked"))));
            (ours, queued, putter.join())
        });
        let theirs = theirs.unwrap_or_else(|_| Err(KernelError::invalid("GpuTransit::run: the thread that puts the results back panicked")));
        match (ours, queued, theirs) {
            (Ok([fill, load]), Ok(()), Ok([compute, back])) => Ok(RunTimes { fill, load, compute, back }),
            (ours, queued, theirs) => {
                // nothing of this window is queued any more when the error is returned
                for set in &self.sets {
                    // SAFETY: the set's stream.
                    let _ = unsafe { cffi::lbm_pool_gpu_stream_sync(set.device, set.stream) };
                }
                Err(theirs.err().or(queued.err()).or(ours.err()).expect("one of them failed"))
            }
        }
    }
}
// ==================== async load movement: end

// ==================== one window

/// The chunks of a window in one queue: every buffer takes the next one when it has room for it
/// (`docs/spec/load_queue.md` Q-D26). Where a patch is computed changes none of its bits, so the
/// answer does not depend on which buffer was faster.
pub(crate) struct ChunkQueue {
    n: usize,
    state: std::sync::Mutex<QueueState>,
    moved_on: std::sync::Condvar,
}

struct QueueState {
    /// The next chunk: no buffer has taken it yet.
    next: usize,
    /// Chunks from the first on whose ghosts are filled (Q-D22).
    filled: usize,
    /// Chunks whose rows have been read, and those whose results are home, as they came.
    packed: usize,
    put: Vec<usize>,
    /// A taker ended before the window did.
    stopped: bool,
}

impl ChunkQueue {
    /// The chunks of `plan`; `filled`: the ghosts they load are there already.
    pub(crate) fn new(plan: &TransitPlan, filled: bool) -> Self {
        let n = plan.chunks.len();
        ChunkQueue {
            n,
            state: std::sync::Mutex::new(QueueState {
                next: 0,
                filled: if filled { n } else { 0 },
                packed: 0,
                put: Vec::with_capacity(n),
                stopped: false,
            }),
            moved_on: std::sync::Condvar::new(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn change(&self, f: impl FnOnce(&mut QueueState)) {
        f(&mut self.state());
        self.moved_on.notify_all();
    }

    /// The next chunk, once the ghosts it loads are filled.
    fn take(&self) -> Option<usize> {
        let mut s = self.state();
        if s.stopped || s.next >= self.n {
            return None;
        }
        let c = s.next;
        s.next += 1;
        while s.filled <= c && !s.stopped {
            s = self.moved_on.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        (!s.stopped).then_some(c)
    }

    /// The ghosts of the next chunk are filled.
    pub(crate) fn fill(&self) {
        self.change(|s| s.filled += 1);
    }

    /// A taker ends before the window does, or the window is over: nobody waits any more.
    pub(crate) fn stop(&self) {
        self.change(|s| s.stopped = true);
    }

    fn stopped(&self) -> bool {
        self.state().stopped
    }

    /// Once every chunk has been read: the chunks whose results have come home after the first
    /// `seen` ones, at least one. Empty when there are no more, or a taker stopped.
    pub(crate) fn arrivals(&self, seen: usize) -> Vec<usize> {
        let mut s = self.state();
        loop {
            if s.stopped || seen >= self.n {
                return Vec::new();
            }
            if s.packed == self.n && s.put.len() > seen {
                return s.put[seen..].to_vec();
            }
            s = self.moved_on.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Stops the queue of a window when its holder goes before it has let go of it.
pub(crate) struct Holder(pub std::sync::Arc<WindowJob>);

impl Holder {
    /// The holder has done its part.
    pub(crate) fn done(self) {
        // (the job without the stop)
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: read once; `this` is never dropped.
        drop(unsafe { std::ptr::read(&this.0) });
    }
}

impl Drop for Holder {
    fn drop(&mut self) {
        self.0.queue.stop();
    }
}

/// What those who compute the chunks of a window work with.
pub(crate) struct WindowJob {
    /// The home's rows of [`DOWN_ROWS`].
    pub access: RowsAccess,
    /// The home's accumulators of the pair with the level above, whose fine passes the buffer
    /// runs, and of the pair with the level below, whose coarse pass it runs
    /// ([`CompStepExec::comp_iface_access`]); None for a plan without interface patches there.
    pub fine: Option<RowsAccess>,
    pub coarse: Option<RowsAccess>,
    /// The home's covered patches of the level above, which take what the buffer restricts; None
    /// for a window without a restriction.
    pub covers: Option<CoverAccess>,
    /// The steps of the window.
    pub win: WindowSteps,
    pub queue: ChunkQueue,
}

/// The fields of a home in host memory for the rows of [`CoverRows`]: the buffer's thread writes
/// covered cells of the level above, which no pass reads or writes before that level's restriction
/// (`docs/spec/load_queue.md` Q-D13).
pub struct CoverAccess {
    f: cffi::LbmPoolCompFields,
    /// The parity and the parameters of the level above.
    parity: u8,
    prm: CompParams,
}

// SAFETY: pointers into the home's fields, which outlive the window; the thread that gets the
// access is the only one that uses the cells it writes (see above).
unsafe impl Send for CoverAccess {}
// SAFETY: as above: a window's thread that packs does not use it.
unsafe impl Sync for CoverAccess {}

impl CoverAccess {
    /// The fields `f` of the home with the level above the window at `parity`.
    pub(crate) fn new(f: cffi::LbmPoolCompFields, parity: u8, prm: CompParams) -> Self {
        CoverAccess { f, parity, prm }
    }

    /// The covered cells above the patches `places`; returns the range record of the writes.
    ///
    /// # Safety
    /// The fields are alive and keep their size, the places are of their patch list, and no other
    /// thread uses the covered cells meanwhile.
    unsafe fn put(&self, places: &[CoverPlace], rows: &CoverRows<'_>, split: Split) -> Result<u32, KernelError> {
        let who = "CoverAccess::put";
        if rows.n != places.len() as u64 {
            return Err(KernelError::invalid(format!("{who}: rows of {} patches for {}", rows.n, places.len())));
        }
        let (view, from, parity) = (PassView(self.f, self.prm), CoverView(rows.raw), self.parity as i32);
        let bits = run(rows.n, split, |_, b, e| {
            let (mut v, from) = (view, from);
            let mut range = 0u32;
            v.0.range = &mut range;
            // SAFETY: the caller's; every octant of a covered patch is listed once, so the ranges
            // write different cells.
            check(unsafe { cffi::lbm_pool_cpu_comp_cover_put(&v.0, parity, places.as_ptr(), b, e, &v.1, &from.0) })?;
            Ok(range)
        })?;
        Ok(bits.into_iter().fold(0, |a, b| a | b))
    }
}

/// Rows the ranges of one pass share (raw pointers inside).
#[derive(Clone, Copy)]
struct CoverView(cffi::LbmPoolCoverRows);
// SAFETY: each range reads or writes the rows of its own patches, and the pass ends before they
// are used otherwise.
unsafe impl Send for CoverView {}
unsafe impl Sync for CoverView {}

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

/// The held results of `chunks` from the places where they waited into their patches' slots (the
/// home's thread, after the passes of the window, once every chunk has read its rows).
///
/// # Safety
/// As [`snapshot`]; the results of `chunks` are home.
pub(crate) unsafe fn commit(access: &RowsAccess, plan: &TransitPlan, chunks: &mut [usize], threads: usize) -> Result<(), KernelError> {
    chunks.sort_unstable();
    // chunks that follow one another go together
    for run in chunks.chunk_by(|a, b| a + 1 == *b) {
        let begin = if run[0] == 0 { 0 } else { plan.held_ends[run[0] - 1] };
        let held = begin..plan.held_ends[run[run.len() - 1]];
        if held.is_empty() {
            continue;
        }
        for k in 0..plan.rows.down() {
            // SAFETY: the caller's.
            unsafe { access.copy(k, &plan.held_at[held.clone()], &plan.held[held.clone()], row_split(threads))? };
        }
    }
    Ok(())
}

/// A buffer's part of a window: every chunk it takes loaded (its rows from the home's slots, or
/// from the free slots that keep them where the home's passes change them), stepped and
/// unloaded; the results go straight back into the patches' slots, or into free slots where
/// the home or a later chunk still needs the old rows. The sums of a chunk's interface patches
/// go into the home's accumulators, whose passes leave these patches out. Returns the range
/// record of the passes.
///
/// The buffer may hold several chunks at once and pack a later one while the results of an
/// earlier one are put back (C-D69, `docs/spec/load_queue.md` Q-D16). The rows a chunk reads are
/// never those an earlier chunk writes (a patch that a later chunk takes into its ring keeps its
/// result in a free slot to the end of the window, [`TransitPlan::held`]), and every chunk is
/// packed before any later chunk puts its rows back: the bits are those of one chunk after the
/// other. With several buffers ([`TransitPlan::any_order`]) a chunk keeps every row another one
/// loads in a free slot, so it may run before the ones in front of it.
///
/// # Safety
/// The home's thread runs only the passes of the window meanwhile, with the plan's window
/// roles: it does not touch the slots [`TransitPlan::away`] and [`TransitPlan::ghosts`], a free
/// slot, the accumulators of the fine passes of [`TransitPlan::ifaces`] or those of the coarse
/// passes of [`TransitPlan::coarse`], and of the other slots this thread reads only the kept
/// rows. It still fills the ghosts of a chunk until it has told the queue
/// ([`ChunkQueue::fill`]). After its passes it may restrict the patches that stay
/// ([`TransitPlan::restricts_open`]). The fields of the access are alive and keep their
/// size, and their free slots are those of the plan (no derive since).
pub(crate) unsafe fn window_work(
    exec: &mut dyn TransitExec,
    plan: &TransitPlan,
    job: &WindowJob,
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
    if !plan.covers.is_empty() && (job.win.above.is_none() || job.covers.is_none()) {
        return Err(KernelError::invalid(format!("{who}: no covered patches for {} octants", plan.covers.len())));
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
    // (two threads of the buffer share the threads of the copies)
    let split = row_split(threads / exec.sides().max(1));
    let (access, win, queue) = (&job.access, &job.win, &job.queue);
    let (fine, coarse, covers) = (&job.fine, &job.coarse, &job.covers);
    let mut range = 0u32;
    let (mut moved, mut bytes_down) = (0u64, 0u64);
    let mut first = None;
    let mut loaded = 0u64;
    let t0 = Instant::now();
    let mut take = || queue.take();
    let mut pack = |c: usize, stage: Staged<'_>| -> Result<(), KernelError> {
        let chunk = &plan.chunks[c];
        loaded += chunk.n() as u64;
        // SAFETY: the caller's: rows of slots the home's passes skip, or kept rows; no chunk
        // before this one writes them.
        unsafe { access.gather_packed(kind.up(), &chunk.src, stage.rows, split)? };
        if let Some(acc) = fine.as_ref().filter(|_| win.carries() && !chunk.ifaces.is_empty()) {
            for (k, rows) in stage.acc.into_iter().enumerate() {
                // SAFETY: the caller's: the sums the window before this one gave back.
                unsafe { acc.gather(k, &chunk.acc_rows, rows, split)? };
            }
        }
        queue.change(|s| s.packed += 1);
        Ok(())
    };
    let mut put = |c: usize, out: ChunkOut<'_>| -> Result<(), KernelError> {
        let chunk = &plan.chunks[c];
        range |= out.range;
        // SAFETY: the caller's: slots that are away and that no later chunk reads, or free
        // slots.
        unsafe { access.scatter_packed(kind.down(), &chunk.dst, out.rows, split)? };
        for (k, rows) in out.acc.iter().enumerate() {
            let (of_fine, of_coarse) = rows.split_at(chunk.ifaces.len() * ACC_BYTES[k]);
            for (acc, at, rows) in [(fine, &chunk.acc_rows, of_fine), (coarse, &chunk.coarse_rows, of_coarse)] {
                if let Some(acc) = acc.as_ref().filter(|_| !at.is_empty()) {
                    // SAFETY: the caller's: rows of interface patches of this chunk alone.
                    unsafe { acc.scatter(k, at, rows, split)? };
                }
            }
        }
        let mut n_covers = 0;
        if let (Some(rows), Some(to)) = (&out.covers, covers) {
            // SAFETY: the caller's: covered cells of the level above, which nothing uses before
            // that level's restriction, and that restriction has other cells.
            range |= unsafe { to.put(&chunk.covers, rows, split)? };
            n_covers = chunk.covers.len();
        }
        moved += chunk.n_moved as u64;
        first.get_or_insert_with(|| (t0.elapsed().as_secs_f64(), moved));
        bytes_down += (out.rows.len() + (chunk.ifaces.len() + chunk.coarse.len()) * (ACC_BYTES[0] + ACC_BYTES[1]) + n_covers * COVER_ALL) as u64;
        queue.change(|s| s.put.push(c));
        Ok(())
    };
    let work = ChunkWork {
        take: &mut take,
        pack: &mut pack,
        put: &mut put,
    };
    let t = exec.run(&plan.chunks, win, work)?;
    if queue.stopped() {
        return Err(KernelError::invalid(format!("{who}: the window ended early {}", crate::comp_devices::PEER_STOPPED)));
    }
    times.windows += 1;
    times.moved += moved;
    times.loaded += loaded;
    times.bytes_up += loaded * kind.up_bytes() as u64;
    times.bytes_down += bytes_down;
    times.fill += t.fill;
    times.load += t.load;
    times.compute += t.compute;
    times.back += t.back;
    times.wall += t0.elapsed().as_secs_f64();
    if let Some((s, n)) = first {
        times.first += s;
        times.first_moved += n;
    }
    Ok(range)
}
