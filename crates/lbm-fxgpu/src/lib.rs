//! The integer time step of `docs/spec/fixedpoint.md` in C++, compiled by MSVC for the CPU
//! and by nvcc for the GPU from one header (`cxx/include/fxk/kernel.h`): macroscopic pass,
//! gradients with walls, collision with body force and the subgrid model, push with the
//! moving-wall rule, range checks. It exists to show that the three implementations (Rust
//! in `lbm-fxexp`, C++ on the CPU, C++ on the GPU) give the same bits, and to time the
//! integer kernel against the fp64 kernel of `lbm-kernels` on the same box of patches; the
//! results are in `docs/reports/fixedpoint.md`.
//!
//! * [`Consts`]: the constants of an [`IntKernel`] and the inputs of a step;
//! * [`FxBox`]: host buffers of a box of patches with integer slots, laid out as in
//!   `docs/spec/layout.md`;
//! * [`CpuFx`]: the two phases on an [`FxBox`], patches split over threads;
//! * [`GpuFx`]: the same buffers and phases on a CUDA device.

pub mod ffi;

use std::ffi::CStr;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, MACRO, NBR, PATCH_CELLS, Q, f_index, macro_index};
use lbm_fxexp::intk::{IntKernel, Recip};
use lbm_kernels::HostLevel;
use rayon::prelude::*;

/// Elements of one patch in an F buffer.
pub const F_PER_PATCH: usize = Q * PATCH_CELLS;
/// Elements of one patch in the M buffer.
pub const M_PER_PATCH: usize = MACRO * PATCH_CELLS;

/// Error of the integer-kernel library or of an argument check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FxError {
    /// One of the `FXK_ERR_*` codes.
    pub code: i32,
    pub message: String,
}

impl FxError {
    fn invalid(message: impl Into<String>) -> Self {
        FxError {
            code: ffi::FXK_ERR_INVALID_ARG,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for FxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "integer kernel error {}: {}", self.code, self.message)
    }
}

impl std::error::Error for FxError {}

/// Turns a status code into a `Result`, on the thread that made the call.
fn check(code: i32) -> Result<(), FxError> {
    if code == ffi::FXK_OK {
        return Ok(());
    }
    // SAFETY: fxk_last_error returns a pointer to a NUL-terminated thread-local buffer.
    let message = unsafe { CStr::from_ptr(ffi::fxk_last_error()) }
        .to_string_lossy()
        .into_owned();
    Err(FxError { code, message })
}

/// What phase (b) does with a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Gradients, collision and push.
    Full,
    /// Push of the values as they were loaded: the memory traffic of the phase without its
    /// arithmetic.
    StreamOnly,
}

/// The constants of an integer kernel and the inputs of a step in the form the C++ code
/// takes. The range checks are on and there is no body force until the `with_` methods say
/// otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Consts(ffi::FxkConsts);

impl Consts {
    /// The C++ kernel has the division-free reciprocal only and 64-bit shifts only, so the
    /// kernel must use [`Recip::Series`] and at most 63 fractional bits.
    pub fn new(kernel: &IntKernel) -> Result<Self, FxError> {
        let c = kernel.constants();
        if c.recip != Recip::Series {
            return Err(FxError::invalid(
                "Consts: the C++ kernel needs Recip::Series",
            ));
        }
        if c.s > 63 {
            return Err(FxError::invalid(format!(
                "Consts: s = {} exceeds 63 fractional bits",
                c.s
            )));
        }
        Ok(Consts(ffi::FxkConsts {
            s: c.s as i32,
            w: c.w as i32,
            blend: c.blend as i32,
            correction: c.correction as i32,
            defect: c.defect as i32,
            mode: ffi::FXK_MODE_FULL,
            grad: kernel.needs_gradients() as i32,
            wale: c.wale.is_some() as i32,
            omega2_given: c.wale.is_some_and(|w| w.omega2_given) as i32,
            check: 1,
            one: c.one,
            third: c.third,
            ninth: c.ninth,
            two_ninths: c.two_ninths,
            two_thirds: c.two_thirds,
            four_thirds: c.four_thirds,
            inv27: c.inv27,
            four_ninths: c.four_ninths,
            inv36: c.inv36,
            one_m_w1: c.one_m_w1,
            one_m_w2: c.one_m_w2,
            inv_w1: c.inv_w1,
            inv_w2: c.inv_w2,
            inv_3w1: c.inv_3w1,
            two_9w2: c.two_9w2,
            half_w1: c.half_w1,
            half_w2: c.half_w2,
            one_m_hw1: c.one_m_hw1,
            one_m_hw2: c.one_m_hw2,
            sigma_c: c.sigma_c,
            k: c.k,
            kick: [0; 3],
            c_w: c.wale.map_or(0.0, |w| w.c_w),
            nu: c.wale.map_or(0.0, |w| w.nu),
            r_zeta: c.wale.map_or(0.0, |w| w.r_zeta),
            small_ulp: 2f64.powi(-(c.s as i32)),
            unit_scale: 2f64.powi(c.w as i32),
        }))
    }

    /// The same constants with the kick `kick` of the body force (small format): for a
    /// uniform force `half2(A_prev, A)` (`lbm_fxexp::intk::kick_of`, `docs/spec/force.md`
    /// 2.4), A_prev zero in the first step of a run.
    pub fn with_kick(mut self, kick: [i64; 3]) -> Self {
        self.0.kick = kick;
        self
    }

    /// The same constants with the range checks of the spec on or off. Without them the
    /// range record stays zero; the results inside the range are the same.
    pub fn with_range_checks(mut self, on: bool) -> Self {
        self.0.check = on as i32;
        self
    }

    /// The same constants with another mode of phase (b).
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.0.mode = match mode {
            Mode::Full => ffi::FXK_MODE_FULL,
            Mode::StreamOnly => ffi::FXK_MODE_STREAM_ONLY,
        };
        self
    }

    /// Fractional bits of the stored values.
    pub fn small_bits(&self) -> u32 {
        self.0.s as u32
    }
}

/// Host buffers of a box of patches with integer slots: two distribution buffers, the
/// macroscopic buffer, cell flags, the patch neighbour table, the wall-velocity table and
/// the range record.
#[derive(Clone, Debug)]
pub struct FxBox {
    n_patches: usize,
    f: [Vec<i64>; 2],
    src: usize,
    m: Vec<i64>,
    flags: Vec<u8>,
    nbr: Vec<i32>,
    /// `[FXK_MAX_WALLS][3]` in the small format; flag `k` selects row `k - 1`.
    wall_u: Vec<i64>,
    range: u32,
}

impl FxBox {
    /// A box with the neighbour table and the flags of `level`, zero deviations and every
    /// wall at rest.
    pub fn from_level(level: &HostLevel) -> Result<Self, FxError> {
        let n_patches = level.n_patches();
        // The experiment kernel keeps a 32-bit neighbour table: an entry that does not fit
        // becomes i32::MIN and is refused below.
        let nbr: Vec<i32> = level
            .nbr()
            .iter()
            .map(|&p| i32::try_from(p).unwrap_or(i32::MIN))
            .collect();
        if n_patches > i32::MAX as usize
            || nbr.len() != n_patches * NBR
            || nbr.iter().any(|&p| p < -1 || p >= n_patches as i32)
        {
            return Err(FxError::invalid("FxBox: bad neighbour table"));
        }
        Ok(FxBox {
            n_patches,
            f: [
                vec![0; n_patches * F_PER_PATCH],
                vec![0; n_patches * F_PER_PATCH],
            ],
            src: 0,
            m: vec![0; n_patches * M_PER_PATCH],
            flags: level.flags().to_vec(),
            nbr,
            wall_u: vec![0; ffi::FXK_MAX_WALLS * 3],
            range: 0,
        })
    }

    /// Sets the velocity (small format) of the wall that solid flag `flag` selects.
    pub fn set_wall_velocity(&mut self, flag: u8, velocity: [i64; 3]) -> Result<(), FxError> {
        if flag == FLAG_FLUID || flag == FLAG_INACTIVE {
            return Err(FxError::invalid(format!(
                "FxBox: flag {flag} is not a solid flag"
            )));
        }
        let row = 3 * (usize::from(flag) - 1);
        self.wall_u[row..row + 3].copy_from_slice(&velocity);
        Ok(())
    }

    /// Flag of a cell.
    pub fn flag(&self, patch: usize, cell: usize) -> u8 {
        self.flags[patch * PATCH_CELLS + cell]
    }

    /// Sets the flag of a cell: fluid (0), solid (1 to 254) or inactive (255). The
    /// deviations of a cell that is not fluid are set to zero in both buffers.
    pub fn set_flag(&mut self, patch: usize, cell: usize, flag: u8) {
        self.flags[patch * PATCH_CELLS + cell] = flag;
        if flag != FLAG_FLUID {
            for q in 0..Q {
                self.f[0][f_index(patch, q, cell)] = 0;
                self.f[1][f_index(patch, q, cell)] = 0;
            }
        }
    }

    /// The range record of the CPU phases run on this box: the `FXK_RANGE_*` bits (those of
    /// `lbm_fxexp::intk::range`) of every check that failed since it was cleared.
    pub fn range(&self) -> u32 {
        self.range
    }

    /// Clears the range record.
    pub fn clear_range(&mut self) {
        self.range = 0;
    }

    pub fn n_patches(&self) -> usize {
        self.n_patches
    }

    /// `F_src`: the pre-collision deviations at the current time, `[P][27][64]`.
    pub fn f_src(&self) -> &[i64] {
        &self.f[self.src]
    }

    pub fn f_src_mut(&mut self) -> &mut [i64] {
        &mut self.f[self.src]
    }

    /// The macroscopic buffer `[P][4][64]`: drho, ux, uy, uz in the small format.
    pub fn m(&self) -> &[i64] {
        &self.m
    }

    /// Exchanges `F_src` and `F_dst`.
    pub fn swap(&mut self) {
        self.src = 1 - self.src;
    }

    /// The 27 stored values of a cell of `F_src`.
    pub fn cell(&self, patch: usize, cell: usize) -> [i64; Q] {
        std::array::from_fn(|q| self.f[self.src][f_index(patch, q, cell)])
    }

    pub fn set_cell(&mut self, patch: usize, cell: usize, df: &[i64; Q]) {
        for (q, &v) in df.iter().enumerate() {
            self.f[self.src][f_index(patch, q, cell)] = v;
        }
    }

    /// `[drho, ux, uy, uz]` of a cell as left by the last macroscopic pass.
    pub fn macro_at(&self, patch: usize, cell: usize) -> [i64; MACRO] {
        std::array::from_fn(|k| self.m[macro_index(patch, k, cell)])
    }

    /// Bytes of the buffers.
    pub fn bytes(&self) -> usize {
        self.n_patches * (2 * F_PER_PATCH * 8 + M_PER_PATCH * 8 + PATCH_CELLS + NBR * 4)
            + self.wall_u.len() * 8
    }

    fn view(&mut self) -> ffi::FxkView {
        let (a, b) = self.f.split_at_mut(1);
        let (src, dst) = if self.src == 0 {
            (&a[0], &mut b[0])
        } else {
            (&b[0], &mut a[0])
        };
        ffi::FxkView {
            f_src: src.as_ptr(),
            f_dst: dst.as_mut_ptr(),
            m: self.m.as_mut_ptr(),
            flags: self.flags.as_ptr(),
            nbr: self.nbr.as_ptr(),
            wall_u: self.wall_u.as_ptr(),
            range: std::ptr::null_mut(),
        }
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Macro,
    CollidePush,
}

/// The view crosses threads. Within one phase two patch ranges never write the same memory:
/// phase (a) writes only M of its own patches, and in phase (b) every `(cell, direction)`
/// slot of `F_dst` has at most one writer (a slot that a wall fills is written by the cell
/// itself, and the solid cell that would have filled it writes nothing).
#[derive(Clone, Copy)]
struct SharedView(ffi::FxkView);
// SAFETY: see above. The buffers outlive the phase because the caller holds `&mut FxBox`.
unsafe impl Send for SharedView {}
unsafe impl Sync for SharedView {}

/// Patch ranges handed out per thread.
const CHUNKS_PER_THREAD: usize = 4;

/// Runs the phases of a step on host buffers with a fixed number of threads.
pub struct CpuFx {
    pool: Option<rayon::ThreadPool>,
    threads: usize,
}

impl CpuFx {
    /// A stepper with `threads` worker threads; 1 runs on the calling thread.
    pub fn new(threads: usize) -> Result<Self, FxError> {
        if threads == 0 {
            return Err(FxError::invalid("CpuFx: 0 threads"));
        }
        let pool = if threads == 1 {
            None
        } else {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| FxError::invalid(format!("CpuFx: {e}")))?,
            )
        };
        Ok(CpuFx { pool, threads })
    }

    /// Phase (a): density and velocity into M.
    pub fn macro_pass(&self, fx: &mut FxBox, consts: &Consts) -> Result<(), FxError> {
        self.run(fx, consts, Phase::Macro)
    }

    /// Phase (b): gradients, collision and push into `F_dst`.
    pub fn collide_push(&self, fx: &mut FxBox, consts: &Consts) -> Result<(), FxError> {
        self.run(fx, consts, Phase::CollidePush)
    }

    /// One time step: phase (a), phase (b), swap.
    pub fn step(&self, fx: &mut FxBox, consts: &Consts) -> Result<(), FxError> {
        self.macro_pass(fx, consts)?;
        self.collide_push(fx, consts)?;
        fx.swap();
        Ok(())
    }

    fn run(&self, fx: &mut FxBox, consts: &Consts, phase: Phase) -> Result<(), FxError> {
        let n = fx.n_patches();
        let view = SharedView(fx.view());
        let k = consts.0;
        let record = AtomicU32::new(0);
        let call = |r: Range<usize>| -> Result<(), FxError> {
            let v = view;
            let mut bits = 0u32;
            let (begin, end) = (r.start as u32, r.end as u32);
            // SAFETY: the view points at the buffers of `fx`, mutably borrowed for this whole
            // function; the neighbour table was checked when the box was built and every
            // solid flag has a row in the wall table; the ranges are disjoint.
            let rc = unsafe {
                match phase {
                    Phase::Macro => ffi::fxk_cpu_macro(&v.0, &k, begin, end, &mut bits),
                    Phase::CollidePush => {
                        ffi::fxk_cpu_collide_push(&v.0, &k, begin, end, &mut bits)
                    }
                }
            };
            record.fetch_or(bits, Ordering::Relaxed);
            check(rc)
        };
        let result = match &self.pool {
            None => call(0..n),
            Some(pool) => {
                let parts = (self.threads * CHUNKS_PER_THREAD).clamp(1, n.max(1));
                let chunks: Vec<Range<usize>> = (0..parts)
                    .map(|i| (n * i / parts)..(n * (i + 1) / parts))
                    .filter(|r| !r.is_empty())
                    .collect();
                pool.install(|| chunks.into_par_iter().try_for_each(call))
            }
        };
        fx.range |= record.load(Ordering::Relaxed);
        result
    }
}

/// The buffers of an [`FxBox`] on a CUDA device.
pub struct GpuFx {
    raw: *mut ffi::FxkGpuBox,
    n_patches: usize,
}

// SAFETY: the handle is used by one thread at a time (`&mut self` on every call that touches
// the device) and the library selects the device on each call.
unsafe impl Send for GpuFx {}

impl GpuFx {
    /// Allocates the device buffers and uploads `fx`.
    pub fn new(device: i32, fx: &FxBox) -> Result<Self, FxError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer.
        check(unsafe { ffi::fxk_gpu_create(device, fx.n_patches as u32, &mut raw) })?;
        let mut gpu = GpuFx {
            raw,
            n_patches: fx.n_patches,
        };
        gpu.upload(ffi::FXK_BUF_FLAGS, fx.flags.as_ptr().cast())?;
        gpu.upload(ffi::FXK_BUF_NBR, fx.nbr.as_ptr().cast())?;
        gpu.upload(ffi::FXK_BUF_WALL_U, fx.wall_u.as_ptr().cast())?;
        gpu.upload_f(fx)?;
        Ok(gpu)
    }

    /// Waits for everything queued and returns the range record of the device: the
    /// `FXK_RANGE_*` bits of every check that failed since it was cleared. With `clear` the
    /// record is then zeroed.
    pub fn range(&mut self, clear: bool) -> Result<u32, FxError> {
        let mut bits = 0;
        // SAFETY: valid handle and out pointer.
        check(unsafe { ffi::fxk_gpu_range(self.raw, &mut bits, clear as i32) })?;
        Ok(bits)
    }

    fn upload(&mut self, buffer: i32, host: *const u8) -> Result<(), FxError> {
        // SAFETY: every caller passes a host buffer of the size of the device buffer.
        check(unsafe { ffi::fxk_gpu_upload(self.raw, buffer, host) })
    }

    /// Copies `F_src` of `fx` to the device.
    pub fn upload_f(&mut self, fx: &FxBox) -> Result<(), FxError> {
        self.same_size(fx)?;
        self.upload(ffi::FXK_BUF_F_SRC, fx.f_src().as_ptr().cast())
    }

    /// Copies `F_src` and M of the device into `fx`.
    pub fn download(&mut self, fx: &mut FxBox) -> Result<(), FxError> {
        self.same_size(fx)?;
        // SAFETY: the host buffers have the size of the device buffers (same patch count).
        unsafe {
            check(ffi::fxk_gpu_download(
                self.raw,
                ffi::FXK_BUF_F_SRC,
                fx.f_src_mut().as_mut_ptr().cast(),
            ))?;
            check(ffi::fxk_gpu_download(
                self.raw,
                ffi::FXK_BUF_M,
                fx.m.as_mut_ptr().cast(),
            ))
        }
    }

    fn same_size(&self, fx: &FxBox) -> Result<(), FxError> {
        if fx.n_patches == self.n_patches {
            Ok(())
        } else {
            Err(FxError::invalid(
                "GpuFx: the box has a different patch count",
            ))
        }
    }

    /// Bytes of device memory held.
    pub fn bytes(&self) -> Result<u64, FxError> {
        let mut bytes = 0;
        // SAFETY: valid handle and out pointer.
        check(unsafe { ffi::fxk_gpu_bytes(self.raw, &mut bytes) })?;
        Ok(bytes)
    }

    /// Queues phase (a).
    pub fn macro_pass(&mut self, consts: &Consts) -> Result<(), FxError> {
        // SAFETY: valid handle; the constants are copied by the call.
        check(unsafe { ffi::fxk_gpu_macro(self.raw, &consts.0) })
    }

    /// Queues phase (b).
    pub fn collide_push(&mut self, consts: &Consts) -> Result<(), FxError> {
        // SAFETY: as above.
        check(unsafe { ffi::fxk_gpu_collide_push(self.raw, &consts.0) })
    }

    /// Exchanges `F_src` and `F_dst`.
    pub fn swap(&mut self) -> Result<(), FxError> {
        // SAFETY: valid handle.
        check(unsafe { ffi::fxk_gpu_swap(self.raw) })
    }

    /// Queues one time step: phase (a), phase (b), swap.
    pub fn step(&mut self, consts: &Consts) -> Result<(), FxError> {
        self.macro_pass(consts)?;
        self.collide_push(consts)?;
        self.swap()
    }

    /// Waits for everything queued.
    pub fn sync(&mut self) -> Result<(), FxError> {
        // SAFETY: valid handle.
        check(unsafe { ffi::fxk_gpu_sync(self.raw) })
    }

    /// Marks the start of a device-side time measurement.
    pub fn timer_start(&mut self) -> Result<(), FxError> {
        // SAFETY: valid handle.
        check(unsafe { ffi::fxk_gpu_timer_start(self.raw) })
    }

    /// Seconds the device spent on what was queued since [`Self::timer_start`].
    pub fn timer_stop(&mut self) -> Result<f64, FxError> {
        let mut seconds = 0.0;
        // SAFETY: valid handle and out pointer.
        check(unsafe { ffi::fxk_gpu_timer_stop(self.raw, &mut seconds) })?;
        Ok(seconds)
    }
}

impl Drop for GpuFx {
    fn drop(&mut self) {
        // SAFETY: the handle came from fxk_gpu_create and is destroyed once.
        let _ = unsafe { ffi::fxk_gpu_destroy(self.raw) };
    }
}
