//! One-buffer (AA pattern) streaming (`docs/spec/layout.md` section 8, `docs/DESIGN.md`
//! section 4.3): a level with a single F buffer, updated in place.
//!
//! * [`AaLevel`]: the buffers of one level in host memory and the parity of their layout;
//! * the `aa_*` phases of [`CpuStepper`] ([`CpuStepper::aa_step`] and the range and list
//!   forms);
//! * [`GpuAaLevel`]: the same buffers and phases on a CUDA device, with patch lists and
//!   exchange links for a level shared with the CPU.
//!
//! Before a step of parity [`Parity::Even`] the buffer holds the normal layout of
//! `layout.md` section 3; a step of parity `t` leaves the layout of the other parity, which
//! [`AaLevel::advance`] records (as `swap` does for two buffers). Phases (a) and (b) of a step
//! use the parity of the level. After an even number of steps F of every fluid cell and all
//! of M equal the two-buffer level bit for bit; in the odd layout [`AaLevel::cell_bits`] and
//! [`AaLevel::normal_f_bits`] read the values where they lie. Slots of solid cells differ from
//! the two-buffer level: its kernels never write them, while the one-buffer kernels park the
//! values bounced at a solid cell there during even steps.

use std::ops::Range;
use std::os::raw::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, NBR, OPP, PATCH_CELLS, PUSH, Q, f_index, macro_index};

use crate::cell;
use crate::cpu::CpuStepper;
use crate::error::{KernelError, check};
use crate::exchange::{PartView, direction_lists};
use crate::ffi::{self, LBM_NBR_MAX, NbrIx};
use crate::gpu::{Buffer, GPU_MARKS, GpuLayout, LinkData, LinkTimes, Plain};
use crate::level::{F_PER_PATCH, HostLevel, M_PER_PATCH, check_flags, check_nbr, isolated_nbr};
use crate::params::{Arithmetic, Kernels, Params, Storage};
use crate::patchlist::{PatchList, SlotList};

/// The parity of a step, and of the layout the buffer holds before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Parity {
    /// The normal layout: the value of direction `q` of cell `x` in `F[x][q]`.
    #[default]
    Even,
    /// The layout after an odd number of steps: that value in `F[x - c_q][26 - q]`.
    Odd,
}

impl Parity {
    /// The parity of step number `step` (counted from 0 in the normal layout).
    pub fn of_step(step: u64) -> Parity {
        if step.is_multiple_of(2) {
            Parity::Even
        } else {
            Parity::Odd
        }
    }

    pub fn flipped(self) -> Parity {
        match self {
            Parity::Even => Parity::Odd,
            Parity::Odd => Parity::Even,
        }
    }

    fn code(self) -> i32 {
        match self {
            Parity::Even => 0,
            Parity::Odd => 1,
        }
    }
}

/// Bytes per cell of a level of `n_patches` patches with `f_buffers` distribution buffers:
/// F, M, flags, the neighbour table and the interior mask (the wall table and the subgrid
/// buffer are left out).
pub fn level_bytes_per_cell(f_buffers: usize) -> f64 {
    let per_patch =
        f_buffers * F_PER_PATCH * 8 + M_PER_PATCH * 8 + PATCH_CELLS + NBR * size_of::<NbrIx>() + 1;
    per_patch as f64 / PATCH_CELLS as f64
}

/// Host-side buffers of one level with a single distribution buffer, the macroscopic
/// buffer, flags, the neighbour table and the wall table (`docs/spec/layout.md` sections 3
/// and 8). F slots are raw 8-byte patterns as in [`HostLevel`].
#[derive(Clone, Debug)]
pub struct AaLevel {
    n_patches: usize,
    storage: Storage,
    f: Vec<u64>,
    m: Vec<f64>,
    flags: Vec<u8>,
    nbr: Vec<NbrIx>,
    wall_u: Vec<[f64; 3]>,
    checked: bool,
    interior: Vec<u8>,
    nu_t: Vec<f64>,
    range_flags: u32,
    parity: Parity,
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
    /// [P]: the wall-node bits ([`AaLevel::set_wall_mask`]); empty = none.
    wall_mask: Vec<u64>,
    // ==================== wall nodes: end
    /// [P][3]: the patch origins of the body force ([`AaLevel::set_origin`]); empty = none.
    origin: Vec<i32>,
}

impl AaLevel {
    /// A level of `n_patches` patches, all cells fluid with zero deviations, no neighbours,
    /// in the normal layout.
    pub fn new(
        n_patches: usize,
        storage: Storage,
        wall_u: Vec<[f64; 3]>,
    ) -> Result<Self, KernelError> {
        // HostLevel::new checks the same arguments; its buffers are not kept
        if n_patches == 0 || n_patches > LBM_NBR_MAX as usize {
            return Err(KernelError::invalid(format!(
                "AaLevel: {n_patches} patches"
            )));
        }
        if wall_u.len() > 254 {
            return Err(KernelError::invalid(
                "AaLevel: more than 254 wall-velocity rows",
            ));
        }
        if let Storage::Fx64 { frac } = storage
            && !(1..=63).contains(&frac)
        {
            return Err(KernelError::invalid(format!(
                "AaLevel: frac = {frac} outside 1..63"
            )));
        }
        Ok(AaLevel {
            n_patches,
            storage,
            f: vec![0u64; n_patches * F_PER_PATCH],
            m: vec![0.0; n_patches * M_PER_PATCH],
            flags: vec![FLAG_FLUID; n_patches * PATCH_CELLS],
            nbr: isolated_nbr(n_patches),
            wall_u,
            checked: false,
            interior: vec![0; n_patches],
            nu_t: Vec::new(),
            range_flags: 0,
            parity: Parity::Even,
            wall_mask: Vec::new(), // wall nodes (W3b)
            origin: Vec::new(),
        })
    }

    /// Sets or removes the patch origins (`docs/spec/force.md` 2.4): entry `3 p + a` is the
    /// coordinate of patch `p` along axis `a` in patches of the level, in the frame of the
    /// body force (F-D2); the cell centres are `ForceStep::centre`. A force with
    /// `LBM_FORCE_FIELD` needs them; the phases refuse it without them.
    pub fn set_origin(&mut self, origin: Option<Vec<i32>>) -> Result<(), KernelError> {
        match origin {
            None => self.origin = Vec::new(),
            Some(o) if o.len() == 3 * self.n_patches => self.origin = o,
            Some(o) => {
                return Err(KernelError::invalid(format!(
                    "AaLevel::set_origin: {} entries for {} patches",
                    o.len(),
                    self.n_patches
                )));
            }
        }
        Ok(())
    }

    /// The patch origins `[P][3]`, if any.
    pub fn origin(&self) -> Option<&[i32]> {
        (!self.origin.is_empty()).then_some(&self.origin[..])
    }

    /// The one-buffer level holding the state of a two-buffer level: its `F_src` (the
    /// normal layout), M, flags, neighbour table, wall table and wall-node bits.
    pub fn from_host(host: &HostLevel) -> Result<Self, KernelError> {
        let mut level = AaLevel::new(host.n_patches(), host.storage(), host.wall_u().to_vec())?;
        level.f.copy_from_slice(host.f_src_bits());
        level.m.copy_from_slice(host.m());
        level.flags.copy_from_slice(host.flags());
        level.nbr.copy_from_slice(host.nbr());
        level.wall_mask = host.wall_mask().to_vec(); // wall nodes (W3b)
        level.origin = host.origin().map(<[i32]>::to_vec).unwrap_or_default();
        level.validate()?;
        Ok(level)
    }

    pub fn n_patches(&self) -> usize {
        self.n_patches
    }

    pub fn storage(&self) -> Storage {
        self.storage
    }

    /// The parity of the next step: the layout the buffer holds now.
    pub fn parity(&self) -> Parity {
        self.parity
    }

    /// Declares the layout the buffer holds, for a buffer filled from elsewhere (a
    /// checkpoint, a device).
    pub fn set_parity(&mut self, parity: Parity) {
        self.parity = parity;
    }

    /// Records that a step has been taken: the buffer now holds the layout of the other
    /// parity.
    pub fn advance(&mut self) {
        self.parity = self.parity.flipped();
    }

    /// Host memory of the level's buffers in bytes (F, M, flags, neighbour table, interior
    /// mask, wall table and the subgrid buffer if it exists).
    pub fn bytes(&self) -> usize {
        self.f.len() * 8
            + self.m.len() * 8
            + self.flags.len()
            + self.nbr.len() * size_of::<NbrIx>()
            + self.interior.len()
            + self.wall_u.len() * 24
            + self.nu_t.len() * 8
    }

    pub fn range_flags(&self) -> u32 {
        self.range_flags
    }

    pub fn clear_range_flags(&mut self) {
        self.range_flags = 0;
    }

    pub fn flags(&self) -> &[u8] {
        &self.flags
    }

    pub fn flags_mut(&mut self) -> &mut [u8] {
        self.checked = false;
        &mut self.flags
    }

    pub fn nbr(&self) -> &[NbrIx] {
        &self.nbr
    }

    pub fn nbr_mut(&mut self) -> &mut [NbrIx] {
        self.checked = false;
        &mut self.nbr
    }

    pub fn wall_u(&self) -> &[[f64; 3]] {
        &self.wall_u
    }

    pub fn wall_u_mut(&mut self) -> &mut [[f64; 3]] {
        &mut self.wall_u
    }

    pub fn m(&self) -> &[f64] {
        &self.m
    }

    pub fn m_mut(&mut self) -> &mut [f64] {
        &mut self.m
    }

    /// The raw slots of the one buffer, `[patch][q][cell]`, in the layout of
    /// [`AaLevel::parity`].
    pub fn f_bits(&self) -> &[u64] {
        &self.f
    }

    pub fn f_bits_mut(&mut self) -> &mut [u64] {
        &mut self.f
    }

    /// `[drho, ux, uy, uz]` of one cell from the M buffer.
    pub fn macro_at(&self, patch: usize, cell: usize) -> [f64; 4] {
        std::array::from_fn(|k| self.m[macro_index(patch, k, cell)])
    }

    /// `[drho, ux, uy, uz]` of one cell as the integer kernel wrote it.
    pub fn macro_at_int(&self, patch: usize, cell: usize) -> [i64; 4] {
        std::array::from_fn(|k| self.m[macro_index(patch, k, cell)].to_bits() as i64)
    }

    /// `[drho, ux, uy, uz]` of one cell, whichever arithmetic wrote M.
    pub fn macro_at_with(&self, patch: usize, cell: usize, arithmetic: Arithmetic) -> [f64; 4] {
        match (arithmetic, self.storage) {
            (Arithmetic::Int64 { .. }, Storage::Fx64 { frac }) => {
                let scale = 1.0 / (1u64 << frac) as f64;
                self.macro_at_int(patch, cell).map(|v| v as f64 * scale)
            }
            _ => self.macro_at(patch, cell),
        }
    }

    /// The element of F that holds the pre-collision value of direction `q` of cell
    /// `(patch, cell)` in the present layout (`layout.md` section 8), or `None` when that
    /// value is zero: in the odd layout, a source cell `x - c_q` that is inactive. For
    /// fluid cells; for other cells the element is where the rule points.
    pub fn place(&self, patch: usize, cell: usize, q: usize) -> Option<usize> {
        if self.parity == Parity::Even || q == Q / 2 {
            return Some(f_index(patch, q, cell));
        }
        // the source x - c_q is the target of the opposite direction
        let t = PUSH[cell][OPP[q]];
        let ps = self.nbr[patch * NBR + t.nbr as usize];
        if ps < 0 {
            return Some(f_index(patch, q, cell));
        }
        let ps = ps as usize;
        if self.flags[ps * PATCH_CELLS + t.cell as usize] == FLAG_INACTIVE {
            return None;
        }
        Some(f_index(ps, OPP[q], t.cell as usize))
    }

    /// The 27 raw pre-collision slots of a fluid cell, wherever the layout keeps them.
    pub fn cell_bits(&self, patch: usize, cell: usize) -> [u64; 27] {
        std::array::from_fn(|q| self.place(patch, cell, q).map_or(0, |i| self.f[i]))
    }

    /// Writes the 27 raw pre-collision slots of a fluid cell into the places of the present
    /// layout. A value whose place does not exist (an inactive source) is dropped.
    pub fn set_cell_bits(&mut self, patch: usize, cell: usize, bits: &[u64; 27]) {
        for (q, &b) in bits.iter().enumerate() {
            if let Some(i) = self.place(patch, cell, q) {
                self.f[i] = b;
            }
        }
    }

    /// The 27 deviations of a fluid cell, decoded.
    pub fn cell_df(&self, patch: usize, cell: usize) -> [f64; 27] {
        let bits = self.cell_bits(patch, cell);
        let mut out = [0.0f64; 27];
        match self.storage {
            Storage::Fp64 => out = bits.map(f64::from_bits),
            Storage::Fx64 { .. } => cell::decode(self.storage, &bits, &mut out)
                .expect("storage format was validated at construction"),
        }
        out
    }

    /// Writes the 27 deviations of a fluid cell, encoded, into the places of the present
    /// layout.
    pub fn set_cell_df(&mut self, patch: usize, cell: usize, df: &[f64; 27]) {
        let mut bits = [0u64; 27];
        match self.storage {
            Storage::Fp64 => bits = df.map(f64::to_bits),
            Storage::Fx64 { .. } => cell::encode(self.storage, df, &mut bits)
                .expect("storage format was validated at construction"),
        }
        self.set_cell_bits(patch, cell, &bits);
    }

    /// F in the normal layout: for every fluid cell its 27 pre-collision values in its own
    /// slots; the slots of other cells as they are. In the even layout this is a copy of the
    /// buffer.
    pub fn normal_f_bits(&self) -> Vec<u64> {
        let mut out = self.f.clone();
        if self.parity == Parity::Odd {
            for p in 0..self.n_patches {
                for c in 0..PATCH_CELLS {
                    if self.flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                        continue;
                    }
                    for (q, b) in self.cell_bits(p, c).into_iter().enumerate() {
                        out[f_index(p, q, c)] = b;
                    }
                }
            }
        }
        out
    }

    /// Brings the buffer into the normal layout (for output, a checkpoint or a regrid after
    /// an odd number of steps). Stepping on from there gives the same bits as stepping on
    /// from the odd layout.
    pub fn make_even(&mut self) {
        if self.parity == Parity::Odd {
            self.f = self.normal_f_bits();
            self.parity = Parity::Even;
        }
    }

    /// Sum of the deviations of all fluid cells (the mass above the rest state) and the
    /// momentum, accumulated in `f64`.
    pub fn mass_and_momentum(&self) -> (f64, [f64; 3]) {
        let mut mass = 0.0;
        let mut mom = [0.0; 3];
        for p in 0..self.n_patches {
            for c in 0..PATCH_CELLS {
                if self.flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                let mo = cell::raw_moments(&self.cell_df(p, c));
                mass += mo[0];
                mom[0] += mo[1];
                mom[1] += mo[2];
                mom[2] += mo[3];
            }
        }
        (mass, mom)
    }

    /// Checks the neighbour table and the flags (as [`HostLevel::validate`]) and computes the
    /// interior mask.
    pub fn validate(&mut self) -> Result<(), KernelError> {
        if self.checked {
            return Ok(());
        }
        check_nbr(&self.nbr, 0, self.n_patches)?;
        check_flags(&self.flags, self.wall_u.len())?;
        let view = ffi::LbmLevelView {
            interior: std::ptr::null(),
            ..self.view_parts(Kernels::Generic)
        };
        // SAFETY: flags and nbr were checked above; the call reads them and writes
        // n_patches bytes to `interior`, which has that length.
        check(unsafe {
            ffi::lbm_cpu_interior_mask(&view, self.interior.as_mut_ptr(), 0, self.n_patches as u64)
        })?;
        self.checked = true;
        Ok(())
    }

    /// The interior test of every patch (see [`HostLevel::interior_mask`]).
    pub fn interior_mask(&mut self) -> Result<&[u8], KernelError> {
        self.validate()?;
        Ok(&self.interior)
    }

    fn view_for(&mut self, kernels: Kernels, sgs: bool) -> ffi::LbmLevelView {
        if sgs && self.nu_t.is_empty() {
            self.nu_t = vec![0.0; self.n_patches * PATCH_CELLS];
        }
        self.view_parts(kernels)
    }

    fn view_parts(&mut self, kernels: Kernels) -> ffi::LbmLevelView {
        ffi::LbmLevelView {
            f_src: self.f.as_ptr().cast(),
            f_dst: std::ptr::null_mut(),
            m: self.m.as_mut_ptr(),
            flags: self.flags.as_ptr(),
            nbr: self.nbr.as_ptr(),
            wall_u: self.wall_u.as_ptr().cast(),
            n_patches: self.n_patches as u64,
            n_wall: self.wall_u.len() as u32,
            interior: self.interior.as_ptr(),
            nu_t: if self.nu_t.is_empty() {
                std::ptr::null_mut()
            } else {
                self.nu_t.as_mut_ptr()
            },
            kernels: kernels.code(),
            reserved: 0,
            // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
            // both phases skip the wall-node cells (wall_kernel.md section 7)
            wall_mask: if self.wall_mask.is_empty() {
                std::ptr::null()
            } else {
                self.wall_mask.as_ptr()
            },
            // ==================== wall nodes: end
            origin: if self.origin.is_empty() {
                std::ptr::null()
            } else {
                self.origin.as_ptr()
            },
        }
    }
}

// --------------------------------------------------------------------- exchange lists

/// What one device sends the other every step when the two share a level stepped with one
/// buffer (`docs/DESIGN.md` section 7.2 with the places of `layout.md` section 8). M is the
/// same as for two buffers. F has two lists, by the parity of the step just taken; both are
/// sent after phase (b) of the border patches and unpacked before phase (a) of the next
/// step, as for two buffers.
#[derive(Clone, Debug, Default)]
pub struct AaDirectionLists {
    /// M elements on the sending device (its owned patches), packed after phase (a).
    pub m_src: SlotList,
    /// The same elements on the receiving device (its copies).
    pub m_dst: SlotList,
    /// After an even step: `F[x][26 - q]` of the sender's owned fluid cells `x` whose
    /// neighbour `x + c_q` is a fluid cell of the receiver. The sender wrote them into its
    /// own patch; the receiver's cell reads them in its copy on the odd step.
    pub even_f_src: SlotList,
    /// The same elements in the receiver's copies.
    pub even_f_dst: SlotList,
    /// After an odd step: `F[x + c_q][q]`, written by the sender into its copy of the
    /// receiver's patch; the receiver's owned cell reads them on the even step. The same
    /// pairs as the F lists of [`direction_lists`].
    pub odd_f_src: SlotList,
    pub odd_f_dst: SlotList,
}

impl AaDirectionLists {
    /// The F lists (sender, receiver) to exchange after a step of parity `parity`.
    pub fn f_lists(&self, parity: Parity) -> (&SlotList, &SlotList) {
        match parity {
            Parity::Even => (&self.even_f_src, &self.even_f_dst),
            Parity::Odd => (&self.odd_f_src, &self.odd_f_dst),
        }
    }

    /// Bytes this direction moves per step (the two F lists have the same length).
    pub fn bytes_per_step(&self) -> u64 {
        self.m_src.bytes() + self.even_f_src.bytes()
    }
}

/// What `from` sends to `to` every step of a level stepped with one buffer. The views are
/// those of [`direction_lists`], with the same requirements.
pub fn aa_direction_lists(
    from: &PartView<'_>,
    to: &PartView<'_>,
) -> Result<AaDirectionLists, KernelError> {
    let two = direction_lists(from, to)?;
    // (element on the receiver, element on the sender)
    let mut even: Vec<(u64, u64)> = Vec::new();
    for p in 0..from.n_patches() {
        if from.is_copy[p] {
            continue;
        }
        let nbr = &from.nbr[p * NBR..(p + 1) * NBR];
        for c in 0..PATCH_CELLS {
            if from.flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            for (dir, target) in PUSH[c].iter().enumerate() {
                let pn = nbr[target.nbr as usize];
                if pn < 0 || !from.is_copy[pn as usize] {
                    continue;
                }
                let tc = target.cell as usize;
                if from.flags[pn as usize * PATCH_CELLS + tc] != FLAG_FLUID {
                    continue;
                }
                // the receiver must hold this owned patch as a copy with the same flags
                let q = from.peer[p];
                if q < 0
                    || q as usize >= to.n_patches()
                    || !to.is_copy[q as usize]
                    || to.peer[q as usize] != p as NbrIx
                {
                    return Err(KernelError::invalid(format!(
                        "aa exchange: patch {p} of the sending device has no matching copy on the receiving device"
                    )));
                }
                let q = q as usize;
                if to.flags[q * PATCH_CELLS + c] != FLAG_FLUID {
                    return Err(KernelError::invalid(format!(
                        "aa exchange: cell {c} of patch {p} is fluid on the sending device only"
                    )));
                }
                even.push((
                    f_index(q, OPP[dir], c) as u64,
                    f_index(p, OPP[dir], c) as u64,
                ));
            }
        }
    }
    even.sort_unstable();
    let lists = AaDirectionLists {
        m_src: two.m_src,
        m_dst: two.m_dst,
        even_f_src: SlotList::new(even.iter().map(|e| e.1).collect()),
        even_f_dst: SlotList::new(even.iter().map(|e| e.0).collect()),
        odd_f_src: two.f_src,
        odd_f_dst: two.f_dst,
    };
    if !lists.even_f_dst.is_distinct() || lists.even_f_src.len() != lists.odd_f_src.len() {
        return Err(KernelError::invalid(
            "aa exchange: the even and odd lists do not pair up",
        ));
    }
    Ok(lists)
}

// ------------------------------------------------------------------------- CPU phases

/// Pieces of work per thread, as in `cpu.rs`.
const CHUNKS_PER_THREAD: usize = 4;

#[derive(Clone, Copy)]
enum Phase {
    Macro,
    CollidePush,
}

#[derive(Clone, Copy)]
enum Patches<'a> {
    Range,
    List(&'a [u64]),
}

/// The level view crosses threads. Within a phase two sets of patches never write the same
/// memory: phase (a) writes M of its own patches, and in phase (b) a cell writes only the 27
/// places it read, which no other cell reads or writes (`layout.md` section 8).
#[derive(Clone, Copy)]
struct SharedView(ffi::LbmLevelView);
// SAFETY: see above. The buffers outlive the phase: the caller holds `&mut AaLevel`.
unsafe impl Send for SharedView {}
unsafe impl Sync for SharedView {}

#[derive(Clone, Copy)]
struct SharedParams(ffi::LbmParams);
// SAFETY: plain data and a pointer to constants that outlive the phase and nobody writes.
unsafe impl Send for SharedParams {}
unsafe impl Sync for SharedParams {}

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

fn split(range: Range<usize>, parts: usize) -> Vec<Range<usize>> {
    let n = range.len();
    let parts = parts.clamp(1, n.max(1));
    (0..parts)
        .map(|i| (range.start + n * i / parts)..(range.start + n * (i + 1) / parts))
        .filter(|r| !r.is_empty())
        .collect()
}

/// The one-buffer phases. Each uses the parity of the level; [`CpuStepper::aa_step`]
/// advances it.
impl CpuStepper {
    /// Phase (a) on all patches of a one-buffer level.
    pub fn aa_macro_pass(&self, level: &mut AaLevel, params: &Params) -> Result<(), KernelError> {
        let n = level.n_patches();
        self.aa_run(level, params, 0..n, Patches::Range, Phase::Macro)
    }

    /// Phase (a) on a patch range.
    pub fn aa_macro_range(
        &self,
        level: &mut AaLevel,
        params: &Params,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        check_range(&patches, level.n_patches())?;
        self.aa_run(level, params, patches, Patches::Range, Phase::Macro)
    }

    /// Phase (a) on the patches of a list.
    pub fn aa_macro_list(
        &self,
        level: &mut AaLevel,
        params: &Params,
        patches: &PatchList,
    ) -> Result<(), KernelError> {
        check_list(patches, level.n_patches())?;
        let list = patches.as_slice();
        self.aa_run(
            level,
            params,
            0..list.len(),
            Patches::List(list),
            Phase::Macro,
        )
    }

    /// Phase (b) on all patches: gradient, collision, and the values stored in the places
    /// of the step's parity. Needs M from phase (a) of the same step.
    pub fn aa_collide_push(&self, level: &mut AaLevel, params: &Params) -> Result<(), KernelError> {
        let n = level.n_patches();
        self.aa_run(level, params, 0..n, Patches::Range, Phase::CollidePush)
    }

    /// Phase (b) on a patch range.
    pub fn aa_collide_push_range(
        &self,
        level: &mut AaLevel,
        params: &Params,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        check_range(&patches, level.n_patches())?;
        self.aa_run(level, params, patches, Patches::Range, Phase::CollidePush)
    }

    /// Phase (b) on the patches of a list.
    pub fn aa_collide_push_list(
        &self,
        level: &mut AaLevel,
        params: &Params,
        patches: &PatchList,
    ) -> Result<(), KernelError> {
        check_list(patches, level.n_patches())?;
        let list = patches.as_slice();
        self.aa_run(
            level,
            params,
            0..list.len(),
            Patches::List(list),
            Phase::CollidePush,
        )
    }

    /// One time step of a one-buffer level: phase (a), phase (b), advance.
    pub fn aa_step(&self, level: &mut AaLevel, params: &Params) -> Result<(), KernelError> {
        self.aa_macro_pass(level, params)?;
        self.aa_collide_push(level, params)?;
        level.advance();
        Ok(())
    }

    fn aa_run(
        &self,
        level: &mut AaLevel,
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
        let sgs = matches!(phase, Phase::CollidePush)
            && self.kernels() == Kernels::SubgridPass
            && params.has_grad()
            && params.c_wale > 0.0;
        let view = SharedView(level.view_for(self.kernels(), sgs));
        let parity = level.parity().code();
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
            // SAFETY: the view points at the buffers of `level`, mutably borrowed for this
            // whole function; flags and nbr were validated and the interior mask computed
            // from them. The pieces are disjoint sets of patches.
            let rc = unsafe {
                match (patches, phase) {
                    (Patches::Range, Phase::Macro) => {
                        ffi::lbm_cpu_aa_macro(&v.0, &prm, parity, r.start as u64, r.end as u64)
                    }
                    (Patches::Range, Phase::CollidePush) => ffi::lbm_cpu_aa_collide_push(
                        &v.0,
                        &prm,
                        parity,
                        r.start as u64,
                        r.end as u64,
                    ),
                    (Patches::List(list), Phase::Macro) => {
                        let part = &list[r];
                        ffi::lbm_cpu_aa_macro_list(
                            &v.0,
                            &prm,
                            parity,
                            part.as_ptr(),
                            part.len() as u64,
                        )
                    }
                    (Patches::List(list), Phase::CollidePush) => {
                        let part = &list[r];
                        ffi::lbm_cpu_aa_collide_push_list(
                            &v.0,
                            &prm,
                            parity,
                            part.as_ptr(),
                            part.len() as u64,
                        )
                    }
                }
            };
            if local != 0 {
                flags_ref.fetch_or(local, Ordering::Relaxed);
            }
            check(rc)
        };
        let result = match self.aa_pool() {
            None => call(span),
            Some(pool) => {
                let chunks = split(span, self.threads() * CHUNKS_PER_THREAD);
                let next = AtomicUsize::new(0);
                let failed: Mutex<Option<KernelError>> = Mutex::new(None);
                pool.run(&|_| {
                    while let Some(chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if let Err(e) = call(chunk.clone()) {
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
        level.range_flags |= range_flags.into_inner();
        result
    }
}

fn check_range(patches: &Range<usize>, n: usize) -> Result<(), KernelError> {
    if patches.start > patches.end || patches.end > n {
        return Err(KernelError::invalid(format!(
            "patch range {}..{} outside 0..{n}",
            patches.start, patches.end
        )));
    }
    Ok(())
}

fn check_list(patches: &PatchList, n: usize) -> Result<(), KernelError> {
    if patches.bound() > n {
        return Err(KernelError::invalid(format!(
            "patch list reaches patch {}, outside 0..{n}",
            patches.bound() - 1
        )));
    }
    Ok(())
}

// ----------------------------------------------------------------------------- GPU level

static NEXT_AA_TAG: AtomicU64 = AtomicU64::new(1);

/// A [`PatchList`] on the device of one [`GpuAaLevel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuAaPatchList {
    id: i32,
    level: u64,
    len: usize,
}

impl GpuAaPatchList {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A device-to-host exchange link of one [`GpuAaLevel`] (see [`crate::GpuSendLink`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuAaSendLink {
    id: i32,
    level: u64,
    len: usize,
}

/// A host-to-device exchange link of one [`GpuAaLevel`] (see [`crate::GpuRecvLink`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuAaRecvLink {
    id: i32,
    level: u64,
    len: usize,
}

impl GpuAaSendLink {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl GpuAaRecvLink {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The buffers of a one-buffer level on a GPU, with the parity of their layout. Kernel
/// launches are queued on the level's stream. Dropping the handle waits for queued work and
/// frees the device memory. [`Buffer::FSrc`] names the one F buffer; [`Buffer::FDst`] does
/// not exist here.
pub struct GpuAaLevel {
    raw: NonNull<ffi::LbmGpuAaLevel>,
    device: i32,
    n_patches: usize,
    n_wall: usize,
    storage: Storage,
    parity: Parity,
    tag: u64,
}

// SAFETY: the handle owns its device resources; every library call selects the device first.
// `&mut self` on all mutating calls prevents overlapping use.
unsafe impl Send for GpuAaLevel {}

fn buffer_code(buffer: Buffer) -> Result<i32, KernelError> {
    match buffer {
        Buffer::FSrc => Ok(ffi::LBM_BUF_F_SRC),
        Buffer::FDst => Err(KernelError::invalid(
            "GpuAaLevel: a one-buffer level has no F_dst; its F is Buffer::FSrc",
        )),
        Buffer::M => Ok(ffi::LBM_BUF_M),
        Buffer::Flags => Ok(ffi::LBM_BUF_FLAGS),
        Buffer::Nbr => Ok(ffi::LBM_BUF_NBR),
        Buffer::Wall => Ok(ffi::LBM_BUF_WALL),
    }
}

fn is<T: 'static, U: 'static>() -> bool {
    std::any::TypeId::of::<T>() == std::any::TypeId::of::<U>()
}

fn cast_slice<T: Plain, U: Plain>(data: &[T]) -> &[U] {
    assert!(is::<T, U>());
    // SAFETY: T and U are the same type.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len()) }
}

impl GpuAaLevel {
    /// Allocates zero-filled buffers for `n_patches` patches and `n_wall` wall rows, in the
    /// normal layout. The neighbour table starts with no neighbours.
    pub fn new(
        device: i32,
        n_patches: usize,
        n_wall: usize,
        storage: Storage,
    ) -> Result<Self, KernelError> {
        if n_patches == 0 || n_patches > LBM_NBR_MAX as usize {
            return Err(KernelError::invalid(format!(
                "GpuAaLevel: {n_patches} patches"
            )));
        }
        if n_wall > 254 {
            return Err(KernelError::invalid(
                "GpuAaLevel: more than 254 wall-velocity rows",
            ));
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe {
            ffi::lbm_gpu_aa_level_create(device, n_patches as u64, n_wall as u32, &mut raw)
        })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("GpuAaLevel: library returned a null handle"))?;
        let mut level = GpuAaLevel {
            raw,
            device,
            n_patches,
            n_wall,
            storage,
            parity: Parity::Even,
            tag: NEXT_AA_TAG.fetch_add(1, Ordering::Relaxed),
        };
        level.upload(Buffer::Nbr, 0, &isolated_nbr(n_patches))?;
        Ok(level)
    }

    /// A device copy of a host level: same sizes and parity, all buffers uploaded.
    pub fn from_host(device: i32, host: &mut AaLevel) -> Result<Self, KernelError> {
        let mut level = GpuAaLevel::new(
            device,
            host.n_patches(),
            host.wall_u().len(),
            host.storage(),
        )?;
        level.upload_level(host)?;
        Ok(level)
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn n_patches(&self) -> usize {
        self.n_patches
    }

    pub fn storage(&self) -> Storage {
        self.storage
    }

    /// The parity of the next step: the layout the buffer holds now.
    pub fn parity(&self) -> Parity {
        self.parity
    }

    pub fn set_parity(&mut self, parity: Parity) {
        self.parity = parity;
    }

    /// Records that a step has been taken.
    pub fn advance(&mut self) {
        self.parity = self.parity.flipped();
    }

    /// Device memory held by the level in bytes.
    pub fn bytes(&self) -> Result<u64, KernelError> {
        let mut b = 0u64;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { ffi::lbm_gpu_aa_level_bytes(self.raw.as_ptr(), &mut b) })?;
        Ok(b)
    }

    /// [`GpuLayout::PatchPerBlock`] (the default) or [`GpuLayout::FourPatchesPerBlock`].
    pub fn set_layout(&mut self, layout: GpuLayout) -> Result<(), KernelError> {
        let code = match layout {
            GpuLayout::PatchPerBlock => ffi::LBM_LAYOUT_PATCH_BLOCK,
            GpuLayout::FourPatchesPerBlock => ffi::LBM_LAYOUT_4PATCH_BLOCK,
            GpuLayout::WarpPerPatch => ffi::LBM_LAYOUT_WARP_PATCH,
            GpuLayout::FourWarpsPerBlock => ffi::LBM_LAYOUT_4WARP_BLOCK,
        };
        // SAFETY: live handle. The library rejects the layouts it does not run.
        check(unsafe { ffi::lbm_gpu_aa_level_set_layout(self.raw.as_ptr(), code) })
    }

    /// Selects the compiled copies of phase (b), as [`crate::GpuLevel::set_kernels`];
    /// [`Kernels::Shared`] runs as [`Kernels::Specialised`].
    pub fn set_kernels(&mut self, kernels: Kernels) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_aa_level_set_kernels(self.raw.as_ptr(), kernels.code()) })
    }

    /// The interior test of every patch as the device computes it.
    pub fn interior_mask(&mut self) -> Result<Vec<u8>, KernelError> {
        let mut out = vec![0u8; self.n_patches];
        // SAFETY: live handle; `out` holds n_patches bytes.
        check(unsafe { ffi::lbm_gpu_aa_interior_mask(self.raw.as_ptr(), out.as_mut_ptr()) })?;
        Ok(out)
    }

    // ------------------------------------------------------------------------ transfers

    /// Uploads every buffer of `host`, its wall-node bits included, and takes over its parity.
    pub fn upload_level(&mut self, host: &mut AaLevel) -> Result<(), KernelError> {
        self.same_shape(host)?;
        host.validate()?;
        self.upload(Buffer::FSrc, 0, host.f_bits())?;
        self.upload(Buffer::M, 0, host.m())?;
        self.upload(Buffer::Flags, 0, host.flags())?;
        self.upload(Buffer::Nbr, 0, host.nbr())?;
        self.upload(Buffer::Wall, 0, host.wall_u())?;
        let mask = host.wall_mask(); // wall nodes (W3b)
        self.set_wall_mask((!mask.is_empty()).then_some(mask))?;
        self.set_origin(host.origin())?;
        self.parity = host.parity();
        Ok(())
    }

    /// Sets or removes the patch origins on the device (`[P][3]`, see
    /// [`AaLevel::set_origin`]).
    pub fn set_origin(&mut self, origin: Option<&[i32]>) -> Result<(), KernelError> {
        let ptr = match origin {
            Some(o) if o.len() != 3 * self.n_patches => {
                return Err(KernelError::invalid(format!(
                    "GpuAaLevel::set_origin: {} entries for {} patches",
                    o.len(),
                    self.n_patches
                )));
            }
            Some(o) => o.as_ptr(),
            None => std::ptr::null(),
        };
        // SAFETY: live handle; the origins hold 3 n_patches entries or are null.
        check(unsafe { ffi::lbm_gpu_aa_level_set_origin(self.raw.as_ptr(), ptr) })
    }

    /// Downloads F and M into `host` and gives it this level's parity.
    pub fn download_level(&mut self, host: &mut AaLevel) -> Result<(), KernelError> {
        self.same_shape(host)?;
        self.download(Buffer::FSrc, 0, host.f_bits_mut())?;
        self.download(Buffer::M, 0, host.m_mut())?;
        host.set_parity(self.parity);
        Ok(())
    }

    /// Copies `data` into a device buffer starting at patch (or wall row) `first` and waits.
    pub fn upload<T: Plain>(
        &mut self,
        buffer: Buffer,
        first: usize,
        data: &[T],
    ) -> Result<(), KernelError> {
        let count = self.count_of::<T>(buffer, first, data.len())?;
        match buffer {
            Buffer::Flags => check_flags(cast_slice::<T, u8>(data), self.n_wall)?,
            Buffer::Nbr => check_nbr(cast_slice::<T, NbrIx>(data), first, self.n_patches)?,
            _ => {}
        }
        // SAFETY: `data` covers `count` patches of this buffer and the copy has completed
        // when the call returns.
        unsafe { self.upload_raw(buffer, first, count, data.as_ptr().cast(), true) }
    }

    /// Copies a device buffer range into `data` and waits for it and everything queued
    /// before it.
    pub fn download<T: Plain>(
        &mut self,
        buffer: Buffer,
        first: usize,
        data: &mut [T],
    ) -> Result<(), KernelError> {
        let count = self.count_of::<T>(buffer, first, data.len())?;
        // SAFETY: as in upload.
        unsafe { self.download_raw(buffer, first, count, data.as_mut_ptr().cast(), true) }
    }

    /// Queues a host-to-device copy of `count` patches (rows) on the level's stream.
    ///
    /// # Safety
    /// As [`crate::GpuLevel::upload_raw`].
    pub unsafe fn upload_raw(
        &mut self,
        buffer: Buffer,
        first: usize,
        count: usize,
        host: *const c_void,
        blocking: bool,
    ) -> Result<(), KernelError> {
        let code = buffer_code(buffer)?;
        let (first, count) = (first as u64, count as u64);
        // SAFETY: live handle; the caller guarantees `host`. The library checks the range.
        check(unsafe {
            ffi::lbm_gpu_aa_upload(self.raw.as_ptr(), code, first, count, host, blocking as i32)
        })
    }

    /// Queues a device-to-host copy of `count` patches (rows) on the level's stream.
    ///
    /// # Safety
    /// As [`crate::GpuLevel::download_raw`].
    pub unsafe fn download_raw(
        &mut self,
        buffer: Buffer,
        first: usize,
        count: usize,
        host: *mut c_void,
        blocking: bool,
    ) -> Result<(), KernelError> {
        let code = buffer_code(buffer)?;
        let (first, count) = (first as u64, count as u64);
        // SAFETY: live handle; the caller guarantees `host`. The library checks the range.
        check(unsafe {
            ffi::lbm_gpu_aa_download(self.raw.as_ptr(), code, first, count, host, blocking as i32)
        })
    }

    // --------------------------------------------------------------------------- phases

    /// Phase (a) on all patches, with the level's parity.
    pub fn macro_pass(&mut self, params: &Params) -> Result<(), KernelError> {
        self.macro_range(params, 0..self.n_patches)
    }

    pub fn macro_range(
        &mut self,
        params: &Params,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        let prm = params.to_ffi(self.storage)?;
        let (b, e) = (patches.start as u64, patches.end as u64);
        // SAFETY: live handle, valid params pointer. The library checks the range.
        check(unsafe {
            ffi::lbm_gpu_aa_macro(self.raw.as_ptr(), &prm.prm, self.parity.code(), b, e)
        })
    }

    /// Phase (b) on all patches, with the level's parity.
    pub fn collide_push(&mut self, params: &Params) -> Result<(), KernelError> {
        self.collide_push_range(params, 0..self.n_patches)
    }

    pub fn collide_push_range(
        &mut self,
        params: &Params,
        patches: Range<usize>,
    ) -> Result<(), KernelError> {
        let prm = params.to_ffi(self.storage)?;
        let (b, e) = (patches.start as u64, patches.end as u64);
        // SAFETY: live handle, valid params pointer. The library checks the range.
        check(unsafe {
            ffi::lbm_gpu_aa_collide_push(self.raw.as_ptr(), &prm.prm, self.parity.code(), b, e)
        })
    }

    /// One time step: phase (a), phase (b), advance. Returns once the kernels are queued.
    pub fn step(&mut self, params: &Params) -> Result<(), KernelError> {
        self.macro_pass(params)?;
        self.collide_push(params)?;
        self.advance();
        Ok(())
    }

    /// Range flags of all integer phases since creation or the last clear. Waits.
    pub fn range_flags(&mut self) -> Result<u32, KernelError> {
        let mut flags = 0u32;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { ffi::lbm_gpu_aa_range_flags(self.raw.as_ptr(), &mut flags) })?;
        Ok(flags)
    }

    pub fn clear_range_flags(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_aa_range_flags_clear(self.raw.as_ptr()) })
    }

    /// Waits for everything queued on the level's stream.
    pub fn sync(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_aa_sync(self.raw.as_ptr()) })
    }

    pub fn timer_start(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_aa_timer_start(self.raw.as_ptr()) })
    }

    /// Device seconds of everything queued since [`GpuAaLevel::timer_start`]. Waits.
    pub fn timer_stop(&mut self) -> Result<f64, KernelError> {
        let mut s = 0.0f64;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { ffi::lbm_gpu_aa_timer_stop(self.raw.as_ptr(), &mut s) })?;
        Ok(s)
    }

    // ---------------------------------------------------------------------- patch lists

    pub fn create_patch_list(
        &mut self,
        patches: &PatchList,
    ) -> Result<GpuAaPatchList, KernelError> {
        check_list(patches, self.n_patches)?;
        let mut id = -1i32;
        // SAFETY: live handle; the slice holds `len` entries, which the library copies.
        check(unsafe {
            ffi::lbm_gpu_aa_patch_list_create(
                self.raw.as_ptr(),
                patches.as_slice().as_ptr(),
                patches.len() as u64,
                &mut id,
            )
        })?;
        Ok(GpuAaPatchList {
            id,
            level: self.tag,
            len: patches.len(),
        })
    }

    pub fn destroy_patch_list(&mut self, list: GpuAaPatchList) -> Result<(), KernelError> {
        self.owns(list.level, "patch list")?;
        // SAFETY: live handle. The library checks the list number.
        check(unsafe { ffi::lbm_gpu_aa_patch_list_destroy(self.raw.as_ptr(), list.id) })
    }

    /// Phase (a) on the patches of a list, with the level's parity.
    pub fn macro_list(
        &mut self,
        params: &Params,
        list: &GpuAaPatchList,
    ) -> Result<(), KernelError> {
        self.owns(list.level, "patch list")?;
        let prm = params.to_ffi(self.storage)?;
        // SAFETY: live handle, valid params pointer. The library checks the list number.
        check(unsafe {
            ffi::lbm_gpu_aa_macro_list(self.raw.as_ptr(), &prm.prm, self.parity.code(), list.id)
        })
    }

    /// Phase (b) on the patches of a list, with the level's parity.
    pub fn collide_push_list(
        &mut self,
        params: &Params,
        list: &GpuAaPatchList,
    ) -> Result<(), KernelError> {
        self.owns(list.level, "patch list")?;
        let prm = params.to_ffi(self.storage)?;
        // SAFETY: live handle, valid params pointer. The library checks the list number.
        check(unsafe {
            ffi::lbm_gpu_aa_collide_push_list(
                self.raw.as_ptr(),
                &prm.prm,
                self.parity.code(),
                list.id,
            )
        })
    }

    // ------------------------------------------------------------------- exchange links

    pub fn create_send_link(
        &mut self,
        data: LinkData,
        index: &SlotList,
    ) -> Result<GpuAaSendLink, KernelError> {
        let id = self.create_link(ffi::LBM_LINK_SEND, data, index)?;
        Ok(GpuAaSendLink {
            id,
            level: self.tag,
            len: index.len(),
        })
    }

    /// The elements must be distinct.
    pub fn create_recv_link(
        &mut self,
        data: LinkData,
        index: &SlotList,
    ) -> Result<GpuAaRecvLink, KernelError> {
        if !index.is_distinct() {
            return Err(KernelError::invalid(
                "GpuAaLevel: a receive link names an element twice",
            ));
        }
        let id = self.create_link(ffi::LBM_LINK_RECV, data, index)?;
        Ok(GpuAaRecvLink {
            id,
            level: self.tag,
            len: index.len(),
        })
    }

    fn create_link(
        &mut self,
        dir: i32,
        data: LinkData,
        index: &SlotList,
    ) -> Result<i32, KernelError> {
        let buffer = match data {
            LinkData::M => ffi::LBM_BUF_M,
            LinkData::F => ffi::LBM_BUF_F_SRC,
        };
        let mut id = -1i32;
        // SAFETY: live handle; the slice holds `len` indices, which the library checks and
        // copies.
        check(unsafe {
            ffi::lbm_gpu_aa_link_create(
                self.raw.as_ptr(),
                dir,
                buffer,
                index.as_slice().as_ptr(),
                index.len() as u64,
                &mut id,
            )
        })?;
        Ok(id)
    }

    pub fn destroy_send_link(&mut self, link: GpuAaSendLink) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number.
        check(unsafe { ffi::lbm_gpu_aa_link_destroy(self.raw.as_ptr(), link.id) })
    }

    pub fn destroy_recv_link(&mut self, link: GpuAaRecvLink) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number.
        check(unsafe { ffi::lbm_gpu_aa_link_destroy(self.raw.as_ptr(), link.id) })
    }

    /// Packs the link's elements as they are after everything queued so far and starts the
    /// copy to the host on the link's stream.
    pub fn link_send(&mut self, link: &GpuAaSendLink) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number.
        check(unsafe { ffi::lbm_gpu_aa_link_send(self.raw.as_ptr(), link.id) })
    }

    /// The data of the last [`GpuAaLevel::link_send`] and the seconds this call waited.
    pub fn link_wait(&mut self, link: &GpuAaSendLink) -> Result<(&[u64], f64), KernelError> {
        self.owns(link.level, "link")?;
        let start = Instant::now();
        // SAFETY: live handle. The library checks the link number.
        check(unsafe { ffi::lbm_gpu_aa_link_wait(self.raw.as_ptr(), link.id) })?;
        let waited = start.elapsed().as_secs_f64();
        let (ptr, len) = self.link_host(link.id)?;
        // SAFETY: the host buffer holds `len` elements and lives as long as the link, which
        // cannot be destroyed while `self` is borrowed; the copy into it has finished.
        Ok((unsafe { std::slice::from_raw_parts(ptr, len) }, waited))
    }

    /// The host buffer of a receive link. Waits for a copy that is still reading it.
    pub fn link_buffer_mut(&mut self, link: &GpuAaRecvLink) -> Result<&mut [u64], KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number.
        check(unsafe { ffi::lbm_gpu_aa_link_wait(self.raw.as_ptr(), link.id) })?;
        let (ptr, len) = self.link_host(link.id)?;
        // SAFETY: as in link_wait; no copy is reading the buffer.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    pub fn link_upload(&mut self, link: &GpuAaRecvLink) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle; the host buffer belongs to the link.
        check(unsafe { ffi::lbm_gpu_aa_link_upload(self.raw.as_ptr(), link.id) })
    }

    /// Queues the unpack of the uploaded data on the level's stream.
    pub fn link_unpack(&mut self, link: &GpuAaRecvLink) -> Result<(), KernelError> {
        self.owns(link.level, "link")?;
        // SAFETY: live handle. The library checks the link number and that an upload is
        // pending.
        check(unsafe { ffi::lbm_gpu_aa_link_unpack(self.raw.as_ptr(), link.id) })
    }

    pub fn send_times(&mut self, link: &GpuAaSendLink) -> Result<LinkTimes, KernelError> {
        self.owns(link.level, "link")?;
        self.link_times(link.id)
    }

    pub fn recv_times(&mut self, link: &GpuAaRecvLink) -> Result<LinkTimes, KernelError> {
        self.owns(link.level, "link")?;
        self.link_times(link.id)
    }

    fn link_times(&mut self, id: i32) -> Result<LinkTimes, KernelError> {
        let mut t = LinkTimes::default();
        // SAFETY: live handle, valid out pointers.
        check(unsafe {
            ffi::lbm_gpu_aa_link_times(self.raw.as_ptr(), id, &mut t.copy, &mut t.stream_wait)
        })?;
        Ok(t)
    }

    fn link_host(&mut self, id: i32) -> Result<(*mut u64, usize), KernelError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut count = 0u64;
        // SAFETY: live handle, valid out pointers.
        check(unsafe { ffi::lbm_gpu_aa_link_host(self.raw.as_ptr(), id, &mut ptr, &mut count) })?;
        if ptr.is_null() {
            return Err(KernelError::invalid(
                "GpuAaLevel: library returned a null link buffer",
            ));
        }
        Ok((ptr.cast::<u64>(), count as usize))
    }

    pub fn mark(&mut self, mark: usize) -> Result<(), KernelError> {
        // SAFETY: live handle. The library checks the mark number.
        check(unsafe { ffi::lbm_gpu_aa_mark(self.raw.as_ptr(), mark.min(GPU_MARKS) as i32) })
    }

    pub fn mark_elapsed(&mut self, from: usize, to: usize) -> Result<f64, KernelError> {
        let mut s = 0.0f64;
        // SAFETY: live handle, valid out pointer. The library checks the mark numbers.
        check(unsafe {
            ffi::lbm_gpu_aa_mark_elapsed(
                self.raw.as_ptr(),
                from.min(GPU_MARKS) as i32,
                to.min(GPU_MARKS) as i32,
                &mut s,
            )
        })?;
        Ok(s)
    }

    pub fn flush(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_gpu_aa_flush(self.raw.as_ptr()) })
    }

    fn owns(&self, tag: u64, what: &str) -> Result<(), KernelError> {
        if tag != self.tag {
            return Err(KernelError::invalid(format!(
                "GpuAaLevel: the {what} belongs to another level"
            )));
        }
        Ok(())
    }

    fn same_shape(&self, host: &AaLevel) -> Result<(), KernelError> {
        if host.n_patches() != self.n_patches
            || host.wall_u().len() != self.n_wall
            || host.storage() != self.storage
        {
            return Err(KernelError::invalid(
                "GpuAaLevel: host level differs in patch count, wall rows or storage",
            ));
        }
        Ok(())
    }

    fn count_of<T: Plain>(
        &self,
        buffer: Buffer,
        first: usize,
        len: usize,
    ) -> Result<usize, KernelError> {
        buffer_code(buffer)?;
        let (elem, stride, type_ok) = match buffer {
            Buffer::FSrc | Buffer::FDst => (
                8,
                F_PER_PATCH * 8,
                is::<T, u64>() || is::<T, i64>() || is::<T, f64>(),
            ),
            Buffer::M => (8, M_PER_PATCH * 8, is::<T, f64>()),
            Buffer::Flags => (1, PATCH_CELLS, is::<T, u8>()),
            Buffer::Nbr => (
                size_of::<NbrIx>(),
                NBR * size_of::<NbrIx>(),
                is::<T, NbrIx>(),
            ),
            Buffer::Wall => (24, 24, is::<T, [f64; 3]>()),
        };
        if !type_ok || std::mem::size_of::<T>() != elem {
            return Err(KernelError::invalid(format!(
                "GpuAaLevel: element type {} does not fit buffer {buffer:?}",
                std::any::type_name::<T>()
            )));
        }
        let bytes = len * elem;
        let limit = if buffer == Buffer::Wall {
            self.n_wall
        } else {
            self.n_patches
        };
        if !bytes.is_multiple_of(stride) || first > limit || bytes / stride > limit - first {
            return Err(KernelError::invalid(format!(
                "GpuAaLevel: {len} elements at {first} do not fit buffer {buffer:?} ({limit} patches or rows)"
            )));
        }
        Ok(bytes / stride)
    }
}

impl Drop for GpuAaLevel {
    fn drop(&mut self) {
        // SAFETY: the handle is live and is not used after this call.
        let _ = unsafe { ffi::lbm_gpu_aa_level_destroy(self.raw.as_ptr()) };
    }
}

// ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
impl AaLevel {
    /// The wall-node bits, as [`HostLevel::set_wall_mask`]: bit `c` of `mask[p]` set when cell
    /// `c` of patch `p` holds the first node of a wall node. Both one-buffer phases then skip
    /// the cell: its places carry values to and from regular cells, and the wall stages
    /// ([`crate::CpuWall::aa_step`]) keep its distribution, write its M and collide it
    /// (`docs/spec/wall_kernel.md` section 7). `None` or all zero: no wall nodes.
    pub fn set_wall_mask(&mut self, mask: Option<Vec<u64>>) -> Result<(), KernelError> {
        match mask {
            None => self.wall_mask = Vec::new(),
            Some(m) if m.len() == self.n_patches => {
                self.wall_mask = if m.iter().all(|&b| b == 0) { Vec::new() } else { m };
            }
            Some(m) => {
                return Err(KernelError::invalid(format!(
                    "AaLevel::set_wall_mask: {} entries for {} patches",
                    m.len(),
                    self.n_patches
                )));
            }
        }
        Ok(())
    }

    /// The wall-node bits, empty when there are none.
    pub fn wall_mask(&self) -> &[u64] {
        &self.wall_mask
    }

    /// The view the wall stages take: `f_src` is the one F buffer.
    pub(crate) fn wall_view(&mut self) -> ffi::LbmLevelView {
        self.view_parts(Kernels::Generic)
    }

    /// ORs the range bits of the wall stages into the level's record.
    pub(crate) fn add_range_flags(&mut self, flags: u32) {
        self.range_flags |= flags;
    }
}

impl GpuAaLevel {
    /// The wall-node bits on the device ([`AaLevel::set_wall_mask`]); `None` removes them.
    pub fn set_wall_mask(&mut self, mask: Option<&[u64]>) -> Result<(), KernelError> {
        let ptr = match mask {
            Some(m) if m.len() != self.n_patches => {
                return Err(KernelError::invalid(format!(
                    "GpuAaLevel::set_wall_mask: {} entries for {} patches",
                    m.len(),
                    self.n_patches
                )));
            }
            Some(m) if m.iter().any(|&b| b != 0) => m.as_ptr(),
            _ => std::ptr::null(),
        };
        // SAFETY: live handle; the mask holds n_patches words or is null.
        check(unsafe { crate::wall_ffi::lbm_gpu_aa_level_set_wall_mask(self.raw.as_ptr(), ptr) })
    }

    pub(crate) fn raw_handle(&mut self) -> *mut ffi::LbmGpuAaLevel {
        self.raw.as_ptr()
    }
}
// ==================== wall nodes: end
