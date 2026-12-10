//! The two phases of a time step on a [`HostLevel`], with the patches split over threads.
//!
//! The C entry points process a patch range or a patch list on the calling thread. Within
//! one phase two sets of patches never write the same memory: phase (a) writes only M of its
//! own patches, and in phase (b) every `(cell, direction)` slot of `F_dst` has exactly one
//! writer. The result is therefore the same bit for bit for any number of threads.

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::error::{KernelError, check};
use crate::ffi;
use crate::level::HostLevel;
use crate::params::{Kernels, Params};
use crate::patchlist::{PatchList, SlotList};
use crate::pool::SpinPool;

/// Pieces of work handed out per thread: several, so uneven patches (solid regions) balance.
const CHUNKS_PER_THREAD: usize = 4;

/// Elements of an exchange list that one task packs or unpacks. Lists shorter than four of
/// these are handled on the calling thread.
const PACK_CHUNK: usize = 8 * 1024;

#[derive(Clone, Copy)]
enum Phase {
    Macro,
    CollidePush,
}

/// The patches of one call: a range, or entries of a list.
#[derive(Clone, Copy)]
enum Patches<'a> {
    Range,
    List(&'a [u64]),
}

/// The level view crosses threads; the disjoint-writes argument above makes that sound.
#[derive(Clone, Copy)]
struct SharedView(ffi::LbmLevelView);
// SAFETY: see the module documentation. The buffers outlive the phase because the caller
// holds `&mut HostLevel` for its duration.
unsafe impl Send for SharedView {}
unsafe impl Sync for SharedView {}

/// The parameters cross threads with their pointer to the constants of the integer kernel,
/// which the caller of the phase keeps alive and nobody writes.
#[derive(Clone, Copy)]
struct SharedParams(ffi::LbmParams);
// SAFETY: plain data and a pointer to constants that outlive the phase.
unsafe impl Send for SharedParams {}
unsafe impl Sync for SharedParams {}

/// The integer kernel needs every wall velocity inside the working range
/// (`docs/spec/fixedpoint.md` section 9).
fn check_wall_range(wall_u: &[[f64; 3]]) -> Result<(), KernelError> {
    match wall_u
        .iter()
        .position(|u| u.iter().any(|c| c.abs() > 0.25 || c.is_nan()))
    {
        Some(row) => Err(KernelError::invalid(format!(
            "integer kernel: wall velocity {:?} of row {row} has a component above 1/4",
            wall_u[row]
        ))),
        None => Ok(()),
    }
}

/// Runs the phases of a step on host buffers with a fixed number of threads.
pub struct CpuStepper {
    pool: Option<SpinPool>,
    threads: usize,
    kernels: Kernels,
}

impl CpuStepper {
    /// A stepper that computes on `threads` threads, the calling thread included; 1 runs on
    /// the calling thread alone. The other threads keep spinning for a few milliseconds
    /// after a call, so that the sections of a step follow each other without waking them.
    pub fn new(threads: usize) -> Result<Self, KernelError> {
        if threads == 0 {
            return Err(KernelError::invalid("CpuStepper: 0 threads"));
        }
        let pool = if threads == 1 {
            None
        } else {
            Some(
                SpinPool::new(threads)
                    .map_err(|e| KernelError::invalid(format!("CpuStepper: {e}")))?,
            )
        };
        Ok(CpuStepper {
            pool,
            threads,
            kernels: Kernels::default(),
        })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Selects the compiled copies of phase (b); the default is [`Kernels::Specialised`].
    /// All choices give the same bits. [`Kernels::SubgridPass`] keeps a buffer of 8 bytes
    /// per cell in each level it runs on with the subgrid model.
    pub fn set_kernels(&mut self, kernels: Kernels) {
        self.kernels = kernels;
    }

    pub fn kernels(&self) -> Kernels {
        self.kernels
    }

    /// Phase (a) on all patches: density and velocity into M.
    pub fn macro_pass(&self, level: &mut HostLevel, params: &Params) -> Result<(), KernelError> {
        let n = level.n_patches();
        self.run(level, params, 0..n, Phase::Macro)
    }

    /// Phase (a) on a patch range.
    pub fn macro_range(
        &self,
        level: &mut HostLevel,
        params: &Params,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        self.run(level, params, patches, Phase::Macro)
    }

    /// Phase (b) on all patches: gradient, collision and push into `F_dst`. Needs M from
    /// phase (a) at the same time level.
    pub fn collide_push(&self, level: &mut HostLevel, params: &Params) -> Result<(), KernelError> {
        let n = level.n_patches();
        self.run(level, params, 0..n, Phase::CollidePush)
    }

    /// Phase (b) on a patch range.
    pub fn collide_push_range(
        &self,
        level: &mut HostLevel,
        params: &Params,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        self.run(level, params, patches, Phase::CollidePush)
    }

    /// Phase (a) on the patches of a list.
    pub fn macro_list(
        &self,
        level: &mut HostLevel,
        params: &Params,
        patches: &PatchList,
    ) -> Result<(), KernelError> {
        self.run_list(level, params, patches, Phase::Macro)
    }

    /// Phase (b) on the patches of a list. Needs M of these patches and of their face
    /// neighbours at the same time level.
    pub fn collide_push_list(
        &self,
        level: &mut HostLevel,
        params: &Params,
        patches: &PatchList,
    ) -> Result<(), KernelError> {
        self.run_list(level, params, patches, Phase::CollidePush)
    }

    /// Packs the elements `index` of an F buffer (raw slots) into `out`, in list order, on
    /// this stepper's threads.
    pub fn pack(&self, src: &[u64], index: &SlotList, out: &mut [u64]) -> Result<(), KernelError> {
        check_pack(src.len(), index, out.len())?;
        self.gather(index.as_slice(), out, |i| src[i]);
        Ok(())
    }

    /// Packs the elements `index` of the M buffer into `out` as bit patterns.
    pub fn pack_m(
        &self,
        src: &[f64],
        index: &SlotList,
        out: &mut [u64],
    ) -> Result<(), KernelError> {
        check_pack(src.len(), index, out.len())?;
        self.gather(index.as_slice(), out, |i| src[i].to_bits());
        Ok(())
    }

    /// Unpacks `data` into the elements `index` of an F buffer. With an element named twice
    /// the later value stays. A list in increasing order is unpacked on this stepper's
    /// threads, any other list on the calling thread.
    pub fn unpack(
        &self,
        dst: &mut [u64],
        index: &SlotList,
        data: &[u64],
    ) -> Result<(), KernelError> {
        check_pack(dst.len(), index, data.len())?;
        self.scatter(dst, index, data, |v| v);
        Ok(())
    }

    /// Unpacks bit patterns into the elements `index` of the M buffer.
    pub fn unpack_m(
        &self,
        dst: &mut [f64],
        index: &SlotList,
        data: &[u64],
    ) -> Result<(), KernelError> {
        check_pack(dst.len(), index, data.len())?;
        self.scatter(dst, index, data, f64::from_bits);
        Ok(())
    }

    /// One time step: phase (a), phase (b), swap.
    pub fn step(&self, level: &mut HostLevel, params: &Params) -> Result<(), KernelError> {
        self.macro_pass(level, params)?;
        self.collide_push(level, params)?;
        level.swap();
        Ok(())
    }

    fn run(
        &self,
        level: &mut HostLevel,
        params: &Params,
        patches: Range<usize>,
        phase: Phase,
    ) -> Result<(), KernelError> {
        if patches.start > patches.end || patches.end > level.n_patches() {
            return Err(KernelError::invalid(format!(
                "patch range {}..{} outside 0..{}",
                patches.start,
                patches.end,
                level.n_patches()
            )));
        }
        self.run_phase(level, params, patches, Patches::Range, phase)
    }

    fn run_list(
        &self,
        level: &mut HostLevel,
        params: &Params,
        patches: &PatchList,
        phase: Phase,
    ) -> Result<(), KernelError> {
        if patches.bound() > level.n_patches() {
            return Err(KernelError::invalid(format!(
                "patch list reaches patch {}, outside 0..{}",
                patches.bound() - 1,
                level.n_patches()
            )));
        }
        let list = patches.as_slice();
        self.run_phase(level, params, 0..list.len(), Patches::List(list), phase)
    }

    /// Runs a phase on the pieces of `span`: patches of a range, or positions in the list.
    fn run_phase(
        &self,
        level: &mut HostLevel,
        params: &Params,
        span: Range<usize>,
        patches: Patches<'_>,
        phase: Phase,
    ) -> Result<(), KernelError> {
        level.validate()?;
        let ffi_params = params.to_ffi(level.storage())?;
        let integer = ffi_params.prm.storage == ffi::LBM_STORAGE_INT64;
        if integer {
            check_wall_range(level.wall_u())?;
        }
        let prm = SharedParams(ffi_params.prm);
        // the subgrid pass needs its buffer only in phase (b) with the subgrid model
        let sgs = matches!(phase, Phase::CollidePush)
            && self.kernels == Kernels::SubgridPass
            && params.has_grad()
            && params.c_wale > 0.0;
        let view = SharedView(level.view_for(self.kernels, sgs));
        // range bits of the integer kernel, gathered from all threads
        let range_flags = AtomicU32::new(0);
        let flags_ref = &range_flags;
        let call = move |r: Range<usize>| -> Result<(), KernelError> {
            let v = view;
            let shared = prm;
            let mut local = 0u32;
            let mut prm = shared.0;
            if integer {
                prm.overflow = &mut local;
            }
            // SAFETY: the view points at the buffers of `level`, which is mutably borrowed
            // for this whole function; flags and nbr were validated, and the interior mask
            // computed from them. The pieces are disjoint sets of patches: sub-ranges of a
            // range, or parts of a list of distinct patches below n_patches; nu_t is
            // written per patch as F_dst is.
            let rc = unsafe {
                match (patches, phase) {
                    (Patches::Range, Phase::Macro) => {
                        ffi::lbm_cpu_macro(&v.0, &prm, r.start as u64, r.end as u64)
                    }
                    (Patches::Range, Phase::CollidePush) => {
                        ffi::lbm_cpu_collide_push(&v.0, &prm, r.start as u64, r.end as u64)
                    }
                    (Patches::List(list), Phase::Macro) => {
                        let part = &list[r];
                        ffi::lbm_cpu_macro_list(&v.0, &prm, part.as_ptr(), part.len() as u64)
                    }
                    (Patches::List(list), Phase::CollidePush) => {
                        let part = &list[r];
                        ffi::lbm_cpu_collide_push_list(&v.0, &prm, part.as_ptr(), part.len() as u64)
                    }
                }
            };
            if local != 0 {
                flags_ref.fetch_or(local, Ordering::Relaxed);
            }
            // The error text is per thread, so it is read here, on the thread that failed.
            check(rc)
        };
        let result = match &self.pool {
            None => call(span),
            Some(pool) => {
                let chunks = split(span, self.threads * CHUNKS_PER_THREAD);
                let next = AtomicUsize::new(0);
                let failed: Mutex<Option<KernelError>> = Mutex::new(None);
                pool.run(&|_| {
                    while let Some(chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if let Err(e) = call(chunk.clone()) {
                            // the first error is kept; the other threads finish their work
                            failed
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .get_or_insert(e);
                            break;
                        }
                    }
                });
                match failed.into_inner().unwrap_or_else(|p| p.into_inner()) {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            }
        };
        level.add_range_flags(range_flags.into_inner());
        result
    }

    /// `out[i] = get(index[i])`, split over the threads when the list is long enough.
    fn gather(&self, index: &[u64], out: &mut [u64], get: impl Fn(usize) -> u64 + Sync) {
        match &self.pool {
            Some(pool) if index.len() >= 4 * PACK_CHUNK => {
                let pieces: Vec<Mutex<(&mut [u64], &[u64])>> = out
                    .chunks_mut(PACK_CHUNK)
                    .zip(index.chunks(PACK_CHUNK))
                    .map(Mutex::new)
                    .collect();
                for_each_piece(pool, &pieces, |(o, ix)| {
                    for (o, &i) in o.iter_mut().zip(ix.iter()) {
                        *o = get(i as usize);
                    }
                });
            }
            _ => {
                for (o, &i) in out.iter_mut().zip(index) {
                    *o = get(i as usize);
                }
            }
        }
    }

    /// `dst[index[i]] = put(data[i])`. An increasing list is cut into pieces, each of which
    /// writes its own piece of `dst`, so the pieces can go to different threads.
    fn scatter<T: Send>(
        &self,
        dst: &mut [T],
        index: &SlotList,
        data: &[u64],
        put: impl Fn(u64) -> T + Sync,
    ) {
        let list = index.as_slice();
        match &self.pool {
            Some(pool) if index.is_increasing() && list.len() >= 4 * PACK_CHUNK => {
                // (first element of the piece of dst, that piece, its indices, its data)
                let mut pieces = Vec::with_capacity(list.len() / PACK_CHUNK + 1);
                let mut rest = dst;
                let mut base = 0usize;
                for (ix, values) in list.chunks(PACK_CHUNK).zip(data.chunks(PACK_CHUNK)) {
                    let end = ix[ix.len() - 1] as usize + 1;
                    let (piece, tail) = rest.split_at_mut(end - base);
                    pieces.push(Mutex::new((base, piece, ix, values)));
                    rest = tail;
                    base = end;
                }
                for_each_piece(pool, &pieces, |(base, piece, ix, values)| {
                    for (&i, &v) in ix.iter().zip(values.iter()) {
                        piece[i as usize - *base] = put(v);
                    }
                });
            }
            _ => {
                for (&i, &v) in list.iter().zip(data) {
                    dst[i as usize] = put(v);
                }
            }
        }
    }
}

/// Runs `work` on every piece: each thread of the pool takes the next piece until none is
/// left. A piece is locked by the one thread that takes it.
fn for_each_piece<P: Send>(pool: &SpinPool, pieces: &[Mutex<P>], work: impl Fn(&mut P) + Sync) {
    let next = AtomicUsize::new(0);
    pool.run(&|_| {
        while let Some(piece) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) {
            work(&mut piece.lock().unwrap_or_else(|p| p.into_inner()));
        }
    });
}

/// An exchange buffer of `len` elements must match the list, and the list must stay inside
/// a level buffer of `buffer_len` elements.
fn check_pack(buffer_len: usize, index: &SlotList, len: usize) -> Result<(), KernelError> {
    if index.len() != len {
        return Err(KernelError::invalid(format!(
            "exchange buffer of {len} elements for a list of {}",
            index.len()
        )));
    }
    if index.bound() > buffer_len as u64 {
        return Err(KernelError::invalid(format!(
            "exchange list reaches element {}, outside a buffer of {buffer_len}",
            index.bound() - 1
        )));
    }
    Ok(())
}

/// Splits a range into at most `parts` contiguous ranges of nearly equal length.
fn split(range: Range<usize>, parts: usize) -> Vec<Range<usize>> {
    let n = range.len();
    let parts = parts.clamp(1, n.max(1));
    (0..parts)
        .map(|i| (range.start + n * i / parts)..(range.start + n * (i + 1) / parts))
        .filter(|r| !r.is_empty())
        .collect()
}

// ==================== one-buffer (AA) streaming: begin (M4, see aa.rs)
impl CpuStepper {
    /// The threads of this stepper (`None` with one thread), for the one-buffer phases of
    /// [`crate::aa`].
    pub(crate) fn aa_pool(&self) -> Option<&SpinPool> {
        self.pool.as_ref()
    }
}
// ==================== one-buffer (AA) streaming: end

#[cfg(test)]
mod tests {
    use super::split;

    #[test]
    fn split_covers_the_range_once() {
        for (start, end, parts) in [(0, 10, 3), (5, 6, 8), (0, 0, 4), (7, 1000, 64), (0, 64, 64)] {
            let chunks = split(start..end, parts);
            let mut next = start;
            for c in &chunks {
                assert_eq!(c.start, next);
                assert!(c.end > c.start);
                next = c.end;
            }
            assert_eq!(next, end);
            assert!(chunks.len() <= parts.max(1));
        }
    }
}
