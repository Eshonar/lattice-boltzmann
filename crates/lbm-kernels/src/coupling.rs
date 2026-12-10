//! Coupling of refinement levels on the CPU (`docs/spec/coupling.md`): the coarse level
//! fills the ghost patches of the fine level, the fine level fills the covered patches of
//! the coarse level, both by rebuilding the stored distribution from density, velocity and
//! their gradients (`docs/spec/reconstruct.md`). fp64 arithmetic on [`Storage::Fp64`] or
//! [`Storage::Fx64`] slots; integer arithmetic is refused for now.

use std::ffi::c_void;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cpu::CpuStepper;
use crate::error::{KernelError, check};
use crate::ffi::{LbmParams, NbrIx};
use crate::gpu::GpuLevel;
use crate::level::HostLevel;
use crate::params::{Arithmetic, Params, Storage};

#[repr(C)]
struct LbmProlongArgs {
    coarse_m: *const f64,
    coarse_flags: *const u8,
    coarse_nbr: *const NbrIx,
    coarse_patches: u64,
    n_ghost: u64,
    fine_f: *mut c_void,
    fine_flags: *const u8,
    fine_patches: u64,
    ghost_first: u64,
    ghost_src: *const NbrIx,
    ghost_octant: *const u8,
    fine_origin: *const i32,
}

#[repr(C)]
struct LbmRestrictArgs {
    fine_f: *const c_void,
    fine_flags: *const u8,
    fine_patches: u64,
    n_covered: u64,
    coarse_f: *mut c_void,
    coarse_flags: *const u8,
    coarse_patches: u64,
    covered_first: u64,
    children: *const NbrIx,
    fine_origin: *const i32,
    coarse_origin: *const i32,
}

/// The patch origins of a level for the C side, or null (`docs/spec/force.md` 2.4).
fn origin_ptr(level: &HostLevel) -> *const i32 {
    level.origin().map_or(std::ptr::null(), <[i32]>::as_ptr)
}

unsafe extern "C" {
    fn lbm_cpu_prolong(
        args: *const LbmProlongArgs,
        fine_params: *const LbmParams,
        coarse_params: *const LbmParams,
        begin: u64,
        end: u64,
        out_fallback: *mut u64,
    ) -> i32;
    fn lbm_cpu_restrict(
        args: *const LbmRestrictArgs,
        fine_params: *const LbmParams,
        coarse_params: *const LbmParams,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_rebuild_cell(
        params: *const LbmParams,
        drho: f64,
        u: *const f64,
        w: *const f64,
        grad: *const f64,
        grho: *const f64,
        out_df: *mut f64,
    ) -> i32;
}

/// The ghost patches of a fine level: they are the level's patches `first ..
/// first + src.len()`; ghost `i` lies in octant `octant[i]` (x + 2 y + 4 z) of the patch
/// `src[i]` of the coarse level, in that level's numbering.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GhostLinks {
    pub first: u64,
    pub src: Vec<NbrIx>,
    pub octant: Vec<u8>,
}

/// The covered patches of a coarse level: they are the level's patches `first ..
/// first + children.len() / 8`; `children[8 i + o]` is the fine patch in octant `o` of
/// covered patch `i`, in the fine level's numbering, or -1 where the fine level has none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoveredLinks {
    pub first: u64,
    pub children: Vec<NbrIx>,
}

impl CoveredLinks {
    pub fn len(&self) -> usize {
        self.children.len() / 8
    }

    pub fn is_empty(&self) -> bool {
        self.children.is_empty()
    }
}

fn fp_params(params: &Params, storage: Storage, who: &str) -> Result<LbmParams, KernelError> {
    if !matches!(params.arithmetic, Arithmetic::Fp64) {
        return Err(KernelError::invalid(format!(
            "{who}: integer arithmetic is not supported by the level coupling yet"
        )));
    }
    Ok(params.to_ffi_fp64(storage))
}

/// Coarse to fine (`coupling.md` section 3): rebuilds `F_src` of every ghost patch of
/// `fine` from M of `coarse`, which must hold the coarse state at the time `F_src` of
/// `fine` stands for (phase (a) of the coarse step). `coarse_params` and `fine_params` carry
/// the forces of the two levels at that time (`docs/spec/force.md` 3, 4: the velocity moves as
/// V). Returns the number of fine cells whose coarse stencil was incomplete and that took the
/// value of the coarse cell holding them, with zero gradient.
pub fn prolong(
    coarse: &HostLevel,
    coarse_params: &Params,
    fine: &mut HostLevel,
    fine_params: &Params,
    links: &GhostLinks,
) -> Result<u64, KernelError> {
    if links.src.len() != links.octant.len() {
        return Err(KernelError::invalid(
            "prolong: one octant per ghost source is needed",
        ));
    }
    if coarse.storage() != fine.storage() {
        return Err(KernelError::invalid(
            "prolong: the levels store differently",
        ));
    }
    let prm = fp_params(fine_params, fine.storage(), "prolong")?;
    let cprm = fp_params(coarse_params, coarse.storage(), "prolong")?;
    let n = links.src.len() as u64;
    let fine_origin = origin_ptr(fine);
    let fine_patches = fine.n_patches() as u64;
    let fine_flags = fine.flags().as_ptr();
    let args = LbmProlongArgs {
        coarse_m: coarse.m().as_ptr(),
        coarse_flags: coarse.flags().as_ptr(),
        coarse_nbr: coarse.nbr().as_ptr(),
        coarse_patches: coarse.n_patches() as u64,
        n_ghost: n,
        fine_f: fine.f_src_bits_mut().as_mut_ptr().cast(),
        fine_flags,
        fine_patches,
        ghost_first: links.first,
        ghost_src: links.src.as_ptr(),
        ghost_octant: links.octant.as_ptr(),
        fine_origin,
    };
    let mut fallback = 0u64;
    // SAFETY: every pointer refers to a live buffer of the stated length, which the C++
    // side checks the indices against; the fine F buffer is borrowed mutably.
    check(unsafe { lbm_cpu_prolong(&args, &prm, &cprm, 0, n, &mut fallback) })?;
    Ok(fallback)
}

/// Fine to coarse (`coupling.md` section 4): rebuilds `F_src` of every covered patch of
/// `coarse` from `F_src` of `fine` at the same time.
pub fn restrict(
    fine: &HostLevel,
    fine_params: &Params,
    coarse: &mut HostLevel,
    coarse_params: &Params,
    links: &CoveredLinks,
) -> Result<(), KernelError> {
    if !links.children.len().is_multiple_of(8) {
        return Err(KernelError::invalid(
            "restrict: eight children per covered patch are needed",
        ));
    }
    if coarse.storage() != fine.storage() {
        return Err(KernelError::invalid(
            "restrict: the levels store differently",
        ));
    }
    let fp = fp_params(fine_params, fine.storage(), "restrict")?;
    let cp = fp_params(coarse_params, coarse.storage(), "restrict")?;
    let n = links.len() as u64;
    let coarse_patches = coarse.n_patches() as u64;
    let coarse_flags = coarse.flags().as_ptr();
    let coarse_origin = origin_ptr(coarse);
    let args = LbmRestrictArgs {
        fine_f: fine.f_src_bits().as_ptr().cast(),
        fine_flags: fine.flags().as_ptr(),
        fine_patches: fine.n_patches() as u64,
        n_covered: n,
        coarse_f: coarse.f_src_bits_mut().as_mut_ptr().cast(),
        coarse_flags,
        coarse_patches,
        covered_first: links.first,
        children: links.children.as_ptr(),
        fine_origin: origin_ptr(fine),
        coarse_origin,
    };
    // SAFETY: as in `prolong`; the coarse F buffer is borrowed mutably.
    check(unsafe { lbm_cpu_restrict(&args, &fp, &cp, 0, n) })
}

/// The stored distribution of `reconstruct.md` for one cell (27 deviations), from the
/// density deviation, the collision velocity u, `grad[a][b] = d u_b / d x_a` and
/// `grho[a] = d rho / d x_a`, with the parameters of the cell's level: what the coupling writes
/// into a cell. The stored velocity is w = unkick(u) (`docs/spec/force.md` 2.4), so a force
/// that depends on the position is refused: give w with [`rebuild_cell_about`].
pub fn rebuild_cell(
    params: &Params,
    drho: f64,
    u: [f64; 3],
    grad: &[[f64; 3]; 3],
    grho: [f64; 3],
) -> Result<[f64; 27], KernelError> {
    rebuild_cell_with(params, drho, u, None, grad, grho)
}

/// [`rebuild_cell`] about the stored velocity `w` (j / rho), with the stress from `u`
/// (`docs/spec/force.md` 3).
pub fn rebuild_cell_about(
    params: &Params,
    drho: f64,
    u: [f64; 3],
    w: [f64; 3],
    grad: &[[f64; 3]; 3],
    grho: [f64; 3],
) -> Result<[f64; 27], KernelError> {
    rebuild_cell_with(params, drho, u, Some(w), grad, grho)
}

fn rebuild_cell_with(
    params: &Params,
    drho: f64,
    u: [f64; 3],
    w: Option<[f64; 3]>,
    grad: &[[f64; 3]; 3],
    grho: [f64; 3],
) -> Result<[f64; 27], KernelError> {
    let prm = fp_params(params, Storage::Fp64, "rebuild_cell")?;
    let g: Vec<f64> = grad.iter().flatten().copied().collect();
    let mut out = [0.0f64; 27];
    let w_ptr = w.as_ref().map_or(std::ptr::null(), |w| w.as_ptr());
    // SAFETY: the arrays have the lengths the C++ side reads and writes (3, 3 or null, 9, 3,
    // 27).
    check(unsafe {
        lbm_cpu_rebuild_cell(
            &prm,
            drho,
            u.as_ptr(),
            w_ptr,
            g.as_ptr(),
            grho.as_ptr(),
            out.as_mut_ptr(),
        )
    })?;
    Ok(out)
}

// ------------------------------------------------------------ flux correction (refluxing)

/// Accumulators per interface cell of the refluxing passes (`LBM_REFLUX_K`): coarse net mass
/// and momentum, then the fine ones.
pub const REFLUX_K: usize = 8;

#[repr(C)]
struct LbmRefluxArgs {
    coarse_f: *mut c_void,
    coarse_flags: *const u8,
    coarse_nbr: *const NbrIx,
    coarse_patches: u64,
    covered_begin: u64,
    covered_end: u64,
    fine_f: *const c_void,
    fine_flags: *const u8,
    fine_nbr: *const NbrIx,
    fine_patches: u64,
    real_begin: u64,
    real_end: u64,
    ghost_begin: u64,
    ghost_end: u64,
    n_reflux: u64,
    patches: *const NbrIx,
    children: *const NbrIx,
    acc: *mut f64,
}

unsafe extern "C" {
    fn lbm_cpu_reflux_coarse(
        args: *const LbmRefluxArgs,
        params: *const LbmParams,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_reflux_fine(
        args: *const LbmRefluxArgs,
        params: *const LbmParams,
        sub: i32,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_reflux_apply(
        args: *const LbmRefluxArgs,
        params: *const LbmParams,
        momentum: i32,
        begin: u64,
        end: u64,
    ) -> i32;
}

/// The interface of a level pair as the refluxing passes see it (`coupling.md` section 7):
/// the coarse real patches that have a covered patch among their 26 neighbours, and for each
/// the ghost patch of the fine level in each octant. Indices are each level's own.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RefluxLinks {
    /// Interface patches of the coarse level.
    pub patches: Vec<NbrIx>,
    /// `children[8 i + o]`: the fine ghost patch in octant `o` of interface patch `i`, or -1.
    pub children: Vec<NbrIx>,
    /// Covered patches of the coarse level.
    pub covered: Range<u64>,
    /// Real patches of the fine level.
    pub fine_real: Range<u64>,
    /// Ghost patches of the fine level.
    pub fine_ghost: Range<u64>,
}

impl RefluxLinks {
    /// The interface from the coarse level's neighbour table `coarse_nbr`, its real and
    /// covered patches, and the ghost patches of the fine level (`ghost`) with its real ones.
    pub fn new(
        coarse_nbr: &[NbrIx],
        coarse_real: Range<u64>,
        covered: Range<u64>,
        ghost: &GhostLinks,
        fine_real: Range<u64>,
    ) -> Self {
        let mut patches = Vec::new();
        let mut index = std::collections::HashMap::new();
        for p in coarse_real {
            let nb = &coarse_nbr[p as usize * 27..p as usize * 27 + 27];
            let touches = nb
                .iter()
                .enumerate()
                .any(|(n, &q)| n != 13 && q >= 0 && covered.contains(&(q as u64)));
            if touches {
                index.insert(p as NbrIx, patches.len());
                patches.push(p as NbrIx);
            }
        }
        let mut children: Vec<NbrIx> = vec![-1; patches.len() * 8];
        for (i, (&src, &oct)) in ghost.src.iter().zip(&ghost.octant).enumerate() {
            if let Some(&j) = index.get(&src) {
                children[j * 8 + oct as usize] = (ghost.first as usize + i) as NbrIx;
            }
        }
        let n_ghost = ghost.src.len() as u64;
        RefluxLinks {
            patches,
            children,
            covered,
            fine_real,
            fine_ghost: ghost.first..ghost.first + n_ghost,
        }
    }

    pub fn len(&self) -> usize {
        self.patches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }

    /// Length of the accumulator buffer of the passes.
    pub fn acc_len(&self) -> usize {
        self.patches.len() * REFLUX_K * lbm_core::PATCH_CELLS
    }

    fn args(
        &self,
        coarse_f: *mut c_void,
        coarse: &HostLevel,
        fine: &HostLevel,
        acc: &mut [f64],
    ) -> Result<LbmRefluxArgs, KernelError> {
        if acc.len() != self.acc_len() || self.children.len() != 8 * self.patches.len() {
            return Err(KernelError::invalid(format!(
                "reflux: {} accumulators and {} children for {} interface patches",
                acc.len(),
                self.children.len(),
                self.patches.len()
            )));
        }
        if coarse.storage() != fine.storage() {
            return Err(KernelError::invalid("reflux: the levels store differently"));
        }
        Ok(LbmRefluxArgs {
            coarse_f,
            coarse_flags: coarse.flags().as_ptr(),
            coarse_nbr: coarse.nbr().as_ptr(),
            coarse_patches: coarse.n_patches() as u64,
            covered_begin: self.covered.start,
            covered_end: self.covered.end,
            fine_f: fine.f_src_bits().as_ptr().cast(),
            fine_flags: fine.flags().as_ptr(),
            fine_nbr: fine.nbr().as_ptr(),
            fine_patches: fine.n_patches() as u64,
            real_begin: self.fine_real.start,
            real_end: self.fine_real.end,
            ghost_begin: self.fine_ghost.start,
            ghost_end: self.fine_ghost.end,
            n_reflux: self.patches.len() as u64,
            patches: self.patches.as_ptr(),
            children: self.children.as_ptr(),
            acc: acc.as_mut_ptr(),
        })
    }
}

/// Coarse pass of the refluxing (`coupling.md` 7.3): after the buffer swap of the coarse
/// step and before [`restrict`], what each interface cell exchanged with the covered cells,
/// into `acc` (length [`RefluxLinks::acc_len`]); clears the fine part.
pub fn reflux_coarse(
    stepper: &CpuStepper,
    coarse: &HostLevel,
    fine: &HostLevel,
    coarse_params: &Params,
    links: &RefluxLinks,
    acc: &mut [f64],
) -> Result<(), KernelError> {
    let prm = fp_params(coarse_params, coarse.storage(), "reflux_coarse")?;
    // The coarse pass only reads the coarse F; the pointer is mutable for the shared struct.
    let f = coarse.f_src_bits().as_ptr().cast_mut().cast();
    let args = links.args(f, coarse, fine, acc)?;
    let args = SharedArgs(args, prm);
    // SAFETY: every pointer refers to a live buffer of the stated length; the C++ side checks
    // the tables and writes only `acc`, the entries of the patches of its range.
    reflux_chunks(stepper, &args, &|b, e| unsafe {
        lbm_cpu_reflux_coarse(args.get(), args.params(), b, e)
    })
}

/// Fine pass of the refluxing: after the buffer swap of fine step `sub` (0 or 1) of the
/// coarse step, the crossings between real and ghost cells of that step, added to `acc`.
pub fn reflux_fine(
    stepper: &CpuStepper,
    coarse: &HostLevel,
    fine: &HostLevel,
    fine_params: &Params,
    links: &RefluxLinks,
    sub: u32,
    acc: &mut [f64],
) -> Result<(), KernelError> {
    let prm = fp_params(fine_params, fine.storage(), "reflux_fine")?;
    let f = coarse.f_src_bits().as_ptr().cast_mut().cast();
    let args = links.args(f, coarse, fine, acc)?;
    let args = SharedArgs(args, prm);
    // SAFETY: as in reflux_coarse; only `acc` is written.
    reflux_chunks(stepper, &args, &|b, e| unsafe {
        lbm_cpu_reflux_fine(args.get(), args.params(), sub as i32, b, e)
    })
}

/// The correction at the end of the coarse step (after both fine passes): mass, and with
/// `momentum` the momentum, of each interface cell of `coarse` by what `acc` holds.
pub fn reflux_apply(
    stepper: &CpuStepper,
    coarse: &mut HostLevel,
    fine: &HostLevel,
    coarse_params: &Params,
    links: &RefluxLinks,
    momentum: bool,
    acc: &mut [f64],
) -> Result<(), KernelError> {
    let prm = fp_params(coarse_params, coarse.storage(), "reflux_apply")?;
    let f = coarse.f_src_bits_mut().as_mut_ptr().cast();
    let args = links.args(f, coarse, fine, acc)?;
    let args = SharedArgs(args, prm);
    // SAFETY: as in reflux_coarse; the coarse F buffer was borrowed mutably above and is
    // written through `coarse_f` only, in the cells of the interface patches of each range.
    reflux_chunks(stepper, &args, &|b, e| unsafe {
        lbm_cpu_reflux_apply(args.get(), args.params(), momentum as i32, b, e)
    })
}

/// The pointers of a pass and its fp64 parameters, shared by the threads of a stepper: each
/// range of interface patches writes only its own entries of `acc` (and, in the correction,
/// its own patches of the coarse level), and reads what no pass of the same call writes.
struct SharedArgs(LbmRefluxArgs, LbmParams);

// SAFETY: see above; the buffers outlive the call that the threads run in.
unsafe impl Sync for SharedArgs {}

impl SharedArgs {
    // Methods, so that a closure captures the whole wrapper and not its fields.
    fn get(&self) -> &LbmRefluxArgs {
        &self.0
    }

    fn params(&self) -> &LbmParams {
        &self.1
    }
}

/// Runs `call(begin, end)` over the interface patches in chunks, on the threads of
/// `stepper`. A coarse cell is computed by one thread whatever the split, so the result does
/// not depend on the number of threads.
fn reflux_chunks(
    stepper: &CpuStepper,
    args: &SharedArgs,
    call: &(dyn Fn(u64, u64) -> i32 + Sync),
) -> Result<(), KernelError> {
    let n = args.0.n_reflux;
    let Some(pool) = stepper.aa_pool() else {
        return check(call(0, n));
    };
    let size = n.div_ceil(4 * stepper.threads() as u64).max(1);
    let next = AtomicU64::new(0);
    let failed: Mutex<Option<KernelError>> = Mutex::new(None);
    pool.run(&|_| {
        loop {
            let begin = next.fetch_add(size, Ordering::Relaxed);
            if begin >= n {
                break;
            }
            // the error text is per thread, so it is read on the thread that failed
            if let Err(e) = check(call(begin, (begin + size).min(n))) {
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

// ------------------------------------------------------------------- coupling on the GPU

#[repr(C)]
struct LbmGpuCoupling {
    _private: [u8; 0],
}

#[repr(C)]
struct LbmCouplingTables {
    n_ghost: u64,
    ghost_first: u64,
    ghost_src: *const NbrIx,
    ghost_octant: *const u8,
    n_covered: u64,
    covered_first: u64,
    children: *const NbrIx,
    n_reflux: u64,
    real_begin: u64,
    real_end: u64,
    reflux_patches: *const NbrIx,
    reflux_children: *const NbrIx,
}

unsafe extern "C" {
    fn lbm_gpu_coupling_create(
        coarse: *mut crate::ffi::LbmGpuLevel,
        fine: *mut crate::ffi::LbmGpuLevel,
        tables: *const LbmCouplingTables,
        out: *mut *mut LbmGpuCoupling,
    ) -> i32;
    fn lbm_gpu_coupling_destroy(coupling: *mut LbmGpuCoupling) -> i32;
    fn lbm_gpu_prolong(
        coupling: *mut LbmGpuCoupling,
        coarse: *mut crate::ffi::LbmGpuLevel,
        fine: *mut crate::ffi::LbmGpuLevel,
        fine_params: *const LbmParams,
        coarse_params: *const LbmParams,
    ) -> i32;
    fn lbm_gpu_restrict(
        coupling: *mut LbmGpuCoupling,
        coarse: *mut crate::ffi::LbmGpuLevel,
        fine: *mut crate::ffi::LbmGpuLevel,
        fine_params: *const LbmParams,
        coarse_params: *const LbmParams,
    ) -> i32;
    fn lbm_gpu_reflux_coarse(
        coupling: *mut LbmGpuCoupling,
        coarse: *mut crate::ffi::LbmGpuLevel,
        fine: *mut crate::ffi::LbmGpuLevel,
        coarse_params: *const LbmParams,
    ) -> i32;
    fn lbm_gpu_reflux_fine(
        coupling: *mut LbmGpuCoupling,
        coarse: *mut crate::ffi::LbmGpuLevel,
        fine: *mut crate::ffi::LbmGpuLevel,
        fine_params: *const LbmParams,
        sub: i32,
    ) -> i32;
    fn lbm_gpu_reflux_apply(
        coupling: *mut LbmGpuCoupling,
        coarse: *mut crate::ffi::LbmGpuLevel,
        fine: *mut crate::ffi::LbmGpuLevel,
        coarse_params: *const LbmParams,
        momentum: i32,
    ) -> i32;
    fn lbm_gpu_coupling_fallback(
        coupling: *mut LbmGpuCoupling,
        fine: *mut crate::ffi::LbmGpuLevel,
        out_count: *mut u64,
    ) -> i32;
    fn lbm_gpu_reflux_download(
        coupling: *mut LbmGpuCoupling,
        coarse: *mut crate::ffi::LbmGpuLevel,
        out_acc: *mut f64,
    ) -> i32;
}

/// The coupling of two [`GpuLevel`]s of one device: device copies of the tables of the pair,
/// the reflux accumulators and the fallback count. The operators are those of the CPU
/// functions above, with the same results bit for bit; each is queued on the stream of the
/// level it writes, in the order of the calls with the work of both levels.
pub struct GpuCoupling {
    raw: std::ptr::NonNull<LbmGpuCoupling>,
    n_reflux: usize,
}

// SAFETY: the handle owns its device memory; every call selects the device first, and
// `&mut self` keeps calls from overlapping.
unsafe impl Send for GpuCoupling {}

impl GpuCoupling {
    /// Copies the tables of a level pair to the device of `coarse` and `fine`.
    pub fn new(
        coarse: &mut GpuLevel,
        fine: &mut GpuLevel,
        ghost: &GhostLinks,
        covered: &CoveredLinks,
        reflux: &RefluxLinks,
    ) -> Result<Self, KernelError> {
        if ghost.src.len() != ghost.octant.len()
            || !covered.children.len().is_multiple_of(8)
            || reflux.children.len() != 8 * reflux.patches.len()
        {
            return Err(KernelError::invalid("GpuCoupling: inconsistent tables"));
        }
        if reflux.fine_ghost != (ghost.first..ghost.first + ghost.src.len() as u64)
            || reflux.covered != (covered.first..covered.first + covered.len() as u64)
        {
            return Err(KernelError::invalid(
                "GpuCoupling: the reflux links name other ghost or covered patches",
            ));
        }
        let tables = LbmCouplingTables {
            n_ghost: ghost.src.len() as u64,
            ghost_first: ghost.first,
            ghost_src: ghost.src.as_ptr(),
            ghost_octant: ghost.octant.as_ptr(),
            n_covered: covered.len() as u64,
            covered_first: covered.first,
            children: covered.children.as_ptr(),
            n_reflux: reflux.patches.len() as u64,
            real_begin: reflux.fine_real.start,
            real_end: reflux.fine_real.end,
            reflux_patches: reflux.patches.as_ptr(),
            reflux_children: reflux.children.as_ptr(),
        };
        let mut raw = std::ptr::null_mut();
        // SAFETY: live level handles; the tables point at host arrays of the stated lengths,
        // which the call copies and checks.
        check(unsafe {
            lbm_gpu_coupling_create(coarse.raw_handle(), fine.raw_handle(), &tables, &mut raw)
        })?;
        let raw = std::ptr::NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("GpuCoupling: null handle"))?;
        Ok(GpuCoupling {
            raw,
            n_reflux: reflux.patches.len(),
        })
    }

    /// Coarse to fine on the device: as [`prolong`].
    pub fn prolong(
        &mut self,
        coarse: &mut GpuLevel,
        fine: &mut GpuLevel,
        fine_params: &Params,
        coarse_params: &Params,
    ) -> Result<(), KernelError> {
        let prm = fp_params(fine_params, fine.storage(), "GpuCoupling::prolong")?;
        let cprm = fp_params(coarse_params, coarse.storage(), "GpuCoupling::prolong")?;
        // SAFETY: live handles; the call checks that the levels are the coupling's.
        check(unsafe {
            lbm_gpu_prolong(
                self.raw.as_ptr(),
                coarse.raw_handle(),
                fine.raw_handle(),
                &prm,
                &cprm,
            )
        })
    }

    /// Fine to coarse on the device: as [`restrict`].
    pub fn restrict(
        &mut self,
        coarse: &mut GpuLevel,
        fine: &mut GpuLevel,
        fine_params: &Params,
        coarse_params: &Params,
    ) -> Result<(), KernelError> {
        let fp = fp_params(fine_params, fine.storage(), "GpuCoupling::restrict")?;
        let cp = fp_params(coarse_params, coarse.storage(), "GpuCoupling::restrict")?;
        // SAFETY: as in prolong.
        check(unsafe {
            lbm_gpu_restrict(
                self.raw.as_ptr(),
                coarse.raw_handle(),
                fine.raw_handle(),
                &fp,
                &cp,
            )
        })
    }

    /// Coarse pass of the refluxing: as [`reflux_coarse`].
    pub fn reflux_coarse(
        &mut self,
        coarse: &mut GpuLevel,
        fine: &mut GpuLevel,
        coarse_params: &Params,
    ) -> Result<(), KernelError> {
        let prm = fp_params(
            coarse_params,
            coarse.storage(),
            "GpuCoupling::reflux_coarse",
        )?;
        // SAFETY: as in prolong.
        check(unsafe {
            lbm_gpu_reflux_coarse(
                self.raw.as_ptr(),
                coarse.raw_handle(),
                fine.raw_handle(),
                &prm,
            )
        })
    }

    /// Fine pass of the refluxing for fine step `sub`: as [`reflux_fine`].
    pub fn reflux_fine(
        &mut self,
        coarse: &mut GpuLevel,
        fine: &mut GpuLevel,
        fine_params: &Params,
        sub: u32,
    ) -> Result<(), KernelError> {
        let prm = fp_params(fine_params, fine.storage(), "GpuCoupling::reflux_fine")?;
        // SAFETY: as in prolong.
        check(unsafe {
            lbm_gpu_reflux_fine(
                self.raw.as_ptr(),
                coarse.raw_handle(),
                fine.raw_handle(),
                &prm,
                sub as i32,
            )
        })
    }

    /// The correction at the end of the coarse step: as [`reflux_apply`].
    pub fn reflux_apply(
        &mut self,
        coarse: &mut GpuLevel,
        fine: &mut GpuLevel,
        coarse_params: &Params,
        momentum: bool,
    ) -> Result<(), KernelError> {
        let prm = fp_params(coarse_params, coarse.storage(), "GpuCoupling::reflux_apply")?;
        // SAFETY: as in prolong.
        check(unsafe {
            lbm_gpu_reflux_apply(
                self.raw.as_ptr(),
                coarse.raw_handle(),
                fine.raw_handle(),
                &prm,
                momentum as i32,
            )
        })
    }

    /// Fine cells with an incomplete coarse stencil since the coupling was made; waits for
    /// the fine level.
    pub fn fallback_cells(&mut self, fine: &mut GpuLevel) -> Result<u64, KernelError> {
        let mut n = 0u64;
        // SAFETY: live handles, valid out pointer.
        check(unsafe { lbm_gpu_coupling_fallback(self.raw.as_ptr(), fine.raw_handle(), &mut n) })?;
        Ok(n)
    }

    /// The reflux accumulators as the last pass left them; waits for the coarse level.
    pub fn reflux_acc(&mut self, coarse: &mut GpuLevel) -> Result<Vec<f64>, KernelError> {
        let mut out = vec![0.0f64; self.n_reflux * REFLUX_K * lbm_core::PATCH_CELLS];
        // SAFETY: `out` holds every accumulator of the coupling.
        check(unsafe {
            lbm_gpu_reflux_download(self.raw.as_ptr(), coarse.raw_handle(), out.as_mut_ptr())
        })?;
        Ok(out)
    }
}

impl Drop for GpuCoupling {
    fn drop(&mut self) {
        // SAFETY: the handle came from lbm_gpu_coupling_create and is not used again.
        let _ = unsafe { lbm_gpu_coupling_destroy(self.raw.as_ptr()) };
    }
}
