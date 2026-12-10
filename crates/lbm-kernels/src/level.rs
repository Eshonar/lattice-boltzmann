//! The buffers of one level in host memory (`docs/spec/layout.md` section 3).

use lbm_core::{
    FLAG_FLUID, FLAG_INACTIVE, MACRO, NBR, NBR_SELF, PATCH_CELLS, Q, f_index, macro_index,
};

use crate::cell;
use crate::error::KernelError;
use crate::ffi::{self, LBM_NBR_MAX, NbrIx};
use crate::params::{Arithmetic, Kernels, Storage};

/// Elements of one patch in an F buffer.
pub const F_PER_PATCH: usize = Q * PATCH_CELLS;
/// Elements of one patch in the M buffer.
pub const M_PER_PATCH: usize = MACRO * PATCH_CELLS;

/// Host-side buffers of one level: two distribution buffers, the macroscopic buffer, cell
/// flags, the patch neighbour table and the wall-velocity table.
///
/// F slots are kept as raw 8-byte patterns (`u64`): the bits of an `f64` or of an `i64`,
/// depending on [`Storage`]. `F_src` holds the pre-collision deviations at the current time.
#[derive(Clone, Debug)]
pub struct HostLevel {
    n_patches: usize,
    storage: Storage,
    f: [Vec<u64>; 2],
    src: usize,
    m: Vec<f64>,
    flags: Vec<u8>,
    nbr: Vec<NbrIx>,
    wall_u: Vec<[f64; 3]>,
    /// `flags`, `nbr` and the wall table are known to be consistent, and `interior` is
    /// computed from them.
    checked: bool,
    /// [P]: 1 for the patches the interior test passes (`lbm_cpu_interior_mask`).
    interior: Vec<u8>,
    /// [P][64]: the WALE viscosity of the subgrid pass ([`Kernels::SubgridPass`]); empty
    /// until a phase needs it.
    nu_t: Vec<f64>,
    /// Range record of the integer phases run on this level.
    range_flags: u32,
    /// [P]: the wall-node bits of phase (b) ([`HostLevel::set_wall_mask`]); empty = none.
    wall_mask: Vec<u64>,
    /// [P][3]: the patch origins of the body force ([`HostLevel::set_origin`]); empty = none.
    origin: Vec<i32>,
}

impl HostLevel {
    /// A level of `n_patches` patches, all cells fluid with zero deviations, no neighbours.
    /// `wall_u[i]` is the velocity of solid cells with flag `i + 1`.
    pub fn new(
        n_patches: usize,
        storage: Storage,
        wall_u: Vec<[f64; 3]>,
    ) -> Result<Self, KernelError> {
        if n_patches == 0 || n_patches > LBM_NBR_MAX as usize {
            return Err(KernelError::invalid(format!(
                "HostLevel: {n_patches} patches"
            )));
        }
        if wall_u.len() > 254 {
            return Err(KernelError::invalid(
                "HostLevel: more than 254 wall-velocity rows",
            ));
        }
        if let Storage::Fx64 { frac } = storage
            && !(1..=63).contains(&frac)
        {
            return Err(KernelError::invalid(format!(
                "HostLevel: frac = {frac} outside 1..63"
            )));
        }
        Ok(HostLevel {
            n_patches,
            storage,
            f: [
                vec![0u64; n_patches * F_PER_PATCH],
                vec![0u64; n_patches * F_PER_PATCH],
            ],
            src: 0,
            m: vec![0.0; n_patches * M_PER_PATCH],
            flags: vec![FLAG_FLUID; n_patches * PATCH_CELLS],
            nbr: isolated_nbr(n_patches),
            wall_u,
            checked: false,
            interior: vec![0; n_patches],
            nu_t: Vec::new(),
            range_flags: 0,
            wall_mask: Vec::new(),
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
                    "HostLevel::set_origin: {} entries for {} patches",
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

    /// The wall-node bits (`docs/spec/wall_kernel.md` section 2.3): bit `c` of `mask[p]` set
    /// when cell `c` of patch `p` holds the first node of a wall node. Phase (b) of the
    /// two-buffer fp64 step then leaves the cell to the wall stages
    /// ([`crate::wall_ffi`]). `None` or all zero: no wall nodes, the results are those of a
    /// level without a mask bit for bit. The AA and integer phases do not take it yet.
    pub fn set_wall_mask(&mut self, mask: Option<Vec<u64>>) -> Result<(), KernelError> {
        match mask {
            None => self.wall_mask = Vec::new(),
            Some(m) if m.len() == self.n_patches => {
                self.wall_mask = if m.iter().all(|&b| b == 0) { Vec::new() } else { m };
            }
            Some(m) => {
                return Err(KernelError::invalid(format!(
                    "HostLevel::set_wall_mask: {} entries for {} patches",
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

    /// Range record ([`crate::range`]) of all integer phases a [`crate::CpuStepper`] ran on
    /// this level since it was created or the record was cleared: zero when every cell
    /// stayed in the working range. A nonzero record voids the step that set it and every
    /// step after it.
    pub fn range_flags(&self) -> u32 {
        self.range_flags
    }

    pub fn clear_range_flags(&mut self) {
        self.range_flags = 0;
    }

    pub(crate) fn add_range_flags(&mut self, flags: u32) {
        self.range_flags |= flags;
    }

    /// Tests the values of all fluid cells in `F_src` against R5 of
    /// `docs/spec/fixedpoint.md`, which the specification asks of the host for every value
    /// it writes into F itself (the initial state, boundary values): returns
    /// [`crate::range::VALUE`] if one is outside and zero otherwise. For levels with
    /// [`Storage::Fx64`] slots; an fp64 level returns zero.
    pub fn stored_range_flags(&self) -> u32 {
        let Storage::Fx64 { frac } = self.storage else {
            return 0;
        };
        let f = &self.f[self.src];
        // limits 1/2 (rest), 1/4 (faces), 1/8 (edges), 1/32 (corners) as raw integers
        let limit: [u64; Q] = std::array::from_fn(|q| {
            let n = lbm_core::C[q].iter().filter(|&&c| c != 0).count();
            let exp = [1, 2, 3, 5][n];
            1u64 << (u32::from(frac).saturating_sub(exp))
        });
        for p in 0..self.n_patches {
            for c in 0..PATCH_CELLS {
                if self.flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                for (q, &lim) in limit.iter().enumerate() {
                    if (f[f_index(p, q, c)] as i64).unsigned_abs() > lim {
                        return ffi::LBM_RANGE_VALUE;
                    }
                }
            }
        }
        0
    }

    /// `[drho, ux, uy, uz]` of one cell from the M buffer as the integer kernel wrote it:
    /// raw `i64` in the small format.
    pub fn macro_at_int(&self, patch: usize, cell: usize) -> [i64; 4] {
        std::array::from_fn(|k| self.m[macro_index(patch, k, cell)].to_bits() as i64)
    }

    /// `[drho, ux, uy, uz]` of one cell from the M buffer, whichever arithmetic wrote it:
    /// the `f64` values, or `to_f64` of the integers.
    pub fn macro_at_with(&self, patch: usize, cell: usize, arithmetic: Arithmetic) -> [f64; 4] {
        match (arithmetic, self.storage) {
            (Arithmetic::Int64 { .. }, Storage::Fx64 { frac }) => {
                let scale = 1.0 / (1u64 << frac) as f64;
                self.macro_at_int(patch, cell).map(|v| v as f64 * scale)
            }
            _ => self.macro_at(patch, cell),
        }
    }

    pub fn n_patches(&self) -> usize {
        self.n_patches
    }

    pub fn storage(&self) -> Storage {
        self.storage
    }

    /// Cell flags, `[patch][cell]`.
    pub fn flags(&self) -> &[u8] {
        &self.flags
    }

    pub fn flags_mut(&mut self) -> &mut [u8] {
        self.checked = false;
        &mut self.flags
    }

    /// Patch neighbour table, `[patch][slot]`, `-1` where there is no patch.
    pub fn nbr(&self) -> &[NbrIx] {
        &self.nbr
    }

    pub fn nbr_mut(&mut self) -> &mut [NbrIx] {
        self.checked = false;
        &mut self.nbr
    }

    /// Wall-velocity table: row `i` belongs to flag `i + 1`.
    pub fn wall_u(&self) -> &[[f64; 3]] {
        &self.wall_u
    }

    /// Changes wall velocities in place (the number of rows is fixed).
    pub fn wall_u_mut(&mut self) -> &mut [[f64; 3]] {
        &mut self.wall_u
    }

    /// Macroscopic buffer `[patch][k][cell]`, `k = 0` density deviation, `1..=3` velocity.
    /// Filled by phase (a).
    pub fn m(&self) -> &[f64] {
        &self.m
    }

    pub fn m_mut(&mut self) -> &mut [f64] {
        &mut self.m
    }

    /// Raw slots of `F_src`, `[patch][q][cell]`.
    pub fn f_src_bits(&self) -> &[u64] {
        &self.f[self.src]
    }

    pub fn f_src_bits_mut(&mut self) -> &mut [u64] {
        &mut self.f[self.src]
    }

    /// Raw slots of `F_dst`.
    pub fn f_dst_bits(&self) -> &[u64] {
        &self.f[1 - self.src]
    }

    pub fn f_dst_bits_mut(&mut self) -> &mut [u64] {
        &mut self.f[1 - self.src]
    }

    /// Exchanges the roles of `F_src` and `F_dst`.
    pub fn swap(&mut self) {
        self.src = 1 - self.src;
    }

    /// `[drho, ux, uy, uz]` of one cell from the M buffer.
    pub fn macro_at(&self, patch: usize, cell: usize) -> [f64; 4] {
        std::array::from_fn(|k| self.m[macro_index(patch, k, cell)])
    }

    /// The 27 deviations of one cell in `F_src`, decoded.
    pub fn cell_df(&self, patch: usize, cell: usize) -> [f64; 27] {
        let f = &self.f[self.src];
        let bits: [u64; 27] = std::array::from_fn(|q| f[f_index(patch, q, cell)]);
        let mut out = [0.0f64; 27];
        match self.storage {
            Storage::Fp64 => out = bits.map(f64::from_bits),
            // The storage was validated in new(), so the conversion cannot fail.
            Storage::Fx64 { .. } => cell::decode(self.storage, &bits, &mut out)
                .expect("storage format was validated at construction"),
        }
        out
    }

    /// Writes the 27 deviations of one cell into `F_src`, encoded.
    pub fn set_cell_df(&mut self, patch: usize, cell: usize, df: &[f64; 27]) {
        let mut bits = [0u64; 27];
        match self.storage {
            Storage::Fp64 => bits = df.map(f64::to_bits),
            Storage::Fx64 { .. } => cell::encode(self.storage, df, &mut bits)
                .expect("storage format was validated at construction"),
        }
        let f = &mut self.f[self.src];
        for (q, b) in bits.into_iter().enumerate() {
            f[f_index(patch, q, cell)] = b;
        }
    }

    /// Sum of the deviations of all fluid cells in `F_src` (the mass above the rest state)
    /// and the momentum, accumulated in `f64`.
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

    /// Checks that every neighbour entry is `-1` or a patch index and that every solid flag
    /// has a row in the wall table. The kernels index memory with these values.
    pub fn validate(&mut self) -> Result<(), KernelError> {
        if self.checked {
            return Ok(());
        }
        check_nbr(&self.nbr, 0, self.n_patches)?;
        check_flags(&self.flags, self.wall_u.len())?;
        let view = ffi::LbmLevelView {
            interior: std::ptr::null(),
            ..self.view_parts(Kernels::Generic, false)
        };
        // SAFETY: flags and nbr were checked above; the call reads them and writes
        // n_patches bytes to `interior`, which has that length.
        crate::check(unsafe {
            ffi::lbm_cpu_interior_mask(&view, self.interior.as_mut_ptr(), 0, self.n_patches as u64)
        })?;
        self.checked = true;
        Ok(())
    }

    /// For every patch 1 if it is interior, else 0: the patch and its 26 neighbours exist
    /// and every cell of the 6 x 6 x 6 block made of the patch and the layer of cells around
    /// it is fluid. Phase (b) runs these patches in a copy without the wall rule and the
    /// rules for missing or inactive neighbours ([`Kernels::Specialised`]).
    pub fn interior_mask(&mut self) -> Result<&[u8], KernelError> {
        self.validate()?;
        Ok(&self.interior)
    }

    /// The C view of the buffers for the generic kernels. The pointers are valid while
    /// `self` is mutably borrowed.
    pub(crate) fn view(&mut self) -> ffi::LbmLevelView {
        self.view_parts(Kernels::Generic, false)
    }

    /// The C view of the buffers for phases run with `kernels`; `sgs` allocates the buffer
    /// of the subgrid pass if it is missing. The interior mask must be current
    /// ([`HostLevel::validate`]).
    pub(crate) fn view_for(&mut self, kernels: Kernels, sgs: bool) -> ffi::LbmLevelView {
        if sgs && self.nu_t.is_empty() {
            self.nu_t = vec![0.0; self.n_patches * PATCH_CELLS];
        }
        self.view_parts(kernels, true)
    }

    fn view_parts(&mut self, kernels: Kernels, interior: bool) -> ffi::LbmLevelView {
        let (a, b) = self.f.split_at_mut(1);
        let (src, dst) = if self.src == 0 {
            (&a[0], &mut b[0])
        } else {
            (&b[0], &mut a[0])
        };
        ffi::LbmLevelView {
            f_src: src.as_ptr().cast(),
            f_dst: dst.as_mut_ptr().cast(),
            m: self.m.as_mut_ptr(),
            flags: self.flags.as_ptr(),
            nbr: self.nbr.as_ptr(),
            wall_u: self.wall_u.as_ptr().cast(),
            n_patches: self.n_patches as u64,
            n_wall: self.wall_u.len() as u32,
            interior: if interior {
                self.interior.as_ptr()
            } else {
                std::ptr::null()
            },
            nu_t: if self.nu_t.is_empty() {
                std::ptr::null_mut()
            } else {
                self.nu_t.as_mut_ptr()
            },
            kernels: kernels.code(),
            reserved: 0,
            wall_mask: if self.wall_mask.is_empty() {
                std::ptr::null()
            } else {
                self.wall_mask.as_ptr()
            },
            origin: if self.origin.is_empty() {
                std::ptr::null()
            } else {
                self.origin.as_ptr()
            },
        }
    }
}

/// The neighbour table of `n_patches` patches without neighbours: every entry `-1` except
/// the centre one, which is the patch itself.
pub(crate) fn isolated_nbr(n_patches: usize) -> Vec<NbrIx> {
    let mut nbr = vec![-1; n_patches * NBR];
    for (p, row) in nbr.as_chunks_mut::<NBR>().0.iter_mut().enumerate() {
        row[NBR_SELF] = p as NbrIx;
    }
    nbr
}

/// Checks the neighbour table of the patches `first..`: every entry must be `-1` or a patch
/// index below `n_patches`, and the centre slot must hold the patch itself (the kernels
/// look every target up in the table, their own patch included).
pub(crate) fn check_nbr(nbr: &[NbrIx], first: usize, n_patches: usize) -> Result<(), KernelError> {
    if let Some(i) = nbr
        .iter()
        .position(|&n| n < -1 || n as i64 >= n_patches as i64)
    {
        return Err(KernelError::invalid(format!(
            "neighbour table: entry {} of patch {} is {}, outside -1..{}",
            i % NBR,
            first + i / NBR,
            nbr[i],
            n_patches
        )));
    }
    for (k, row) in nbr.as_chunks::<NBR>().0.iter().enumerate() {
        if row[NBR_SELF] as i64 != (first + k) as i64 {
            return Err(KernelError::invalid(format!(
                "neighbour table: the centre entry of patch {} is {}, not the patch itself",
                first + k,
                row[NBR_SELF]
            )));
        }
    }
    Ok(())
}

/// Every solid flag `f` needs row `f - 1` of the wall table.
pub(crate) fn check_flags(flags: &[u8], n_wall: usize) -> Result<(), KernelError> {
    match flags
        .iter()
        .position(|&f| f != FLAG_FLUID && f != FLAG_INACTIVE && f as usize > n_wall)
    {
        Some(i) => Err(KernelError::invalid(format!(
            "flags: cell {} of patch {} has flag {}, but the wall table has {} rows",
            i % PATCH_CELLS,
            i / PATCH_CELLS,
            flags[i],
            n_wall
        ))),
        None => Ok(()),
    }
}

// ==================== boundary passes: begin (see bc.rs)
impl HostLevel {
    /// [`HostLevel::view`] with `F_src` writable: the finish passes of [`crate::bc`] write
    /// it after the swap. The pointers are valid while `self` is mutably borrowed.
    pub(crate) fn view_writing_src(&mut self) -> ffi::LbmLevelView {
        let mut view = self.view();
        view.f_src = self.f[self.src].as_mut_ptr().cast_const().cast();
        view
    }
}
// ==================== boundary passes: end
