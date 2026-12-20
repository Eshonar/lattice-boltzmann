//! The refinement indicator of one level (`docs/spec/amr_pool.md` section 12) on the CPU and
//! the GPU, from the element functions of `cxx/include/lbm/indicator.h`: per real patch the
//! flow indicator eta (12.1), the acoustic demand of the pressure's derivative invariants
//! (12.2) and the shock band (12.5). Every patch value is a maximum over cells, so the CPU
//! with any split and the GPU give the same bits.

use lbm_kernels::comp::CompParams;
use lbm_kernels::ffi::NbrIx;
use lbm_kernels::indicator_ffi as ffi;
use lbm_kernels::{KernelError, check};

use crate::devbuf::DeviceBuf;
use crate::split::{Shared, Split, run};

/// What one patch asks for (`lbm_indicator_out`).
pub use ffi::LbmIndicatorOut as PatchIndicator;

/// Cells per patch.
const CELLS: usize = 64;

/// The settings of the indicator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndicatorParams {
    /// Acoustic amplitude threshold eps q_inf in lattice pressure units (p = rho theta / 3);
    /// 0 turns the acoustic demand off (no free stream).
    pub amp_min: f64,
    /// Cells per wavelength N that the acoustic demand keeps (12.3: 16).
    pub cells_per_wave: f64,
    /// Weights of the relative density and temperature gradients beside the velocity's in the
    /// flow indicator (12.1): 1 takes them as they are, 0 leaves the variable out.
    pub rho_weight: f64,
    pub theta_weight: f64,
    /// The shock sensor of the compressible model: `flags` (`SENSOR`, `DUCROS`), `gamma`,
    /// `sensor_s0` and `sensor_s1` are read; flags 0 turns it off.
    pub comp: CompParams,
}

impl Default for IndicatorParams {
    /// No acoustic demand, no shock sensor, every variable of the flow indicator as it is.
    fn default() -> Self {
        IndicatorParams {
            amp_min: 0.0,
            cells_per_wave: 16.0,
            rho_weight: 1.0,
            theta_weight: 1.0,
            comp: CompParams::default(),
        }
    }
}

impl IndicatorParams {
    /// eps q_inf for the threshold `eps` (a fraction: 0.04 % is 4e-4) and the free stream
    /// density and speed in lattice units.
    pub fn amp_for(eps: f64, rho_inf: f64, u_inf: f64) -> f64 {
        eps * (0.5 * rho_inf * u_inf * u_inf)
    }

    /// kappa*^2 = (2 pi / N)^2.
    pub fn kappa2(&self) -> f64 {
        let k = 2.0 * std::f64::consts::PI / self.cells_per_wave;
        k * k
    }

    pub(crate) fn raw(&self) -> Result<ffi::LbmIndicatorParams, KernelError> {
        let weight = |w: f64| w >= 0.0 && w.is_finite();
        if !(self.cells_per_wave > 0.0) || !(self.amp_min >= 0.0) || !weight(self.rho_weight) || !weight(self.theta_weight) {
            return Err(KernelError::invalid(format!("indicator: parameters {self:?}")));
        }
        Ok(ffi::LbmIndicatorParams {
            amp_min: self.amp_min,
            kappa2: self.kappa2(),
            rho_weight2: self.rho_weight * self.rho_weight,
            theta_weight2: self.theta_weight * self.theta_weight,
            comp: self.comp,
        })
    }
}

/// The buffers of one level on the host, `layout.md` 3: `m` is `[P][n_macro][64]` with
/// `n_macro` 4 (drho, u; theta = 1), 6 (drho, u, theta, A), 7 (drho, u, theta, A,
/// rho^(gamma-1), `compressible.md` 13.3) or 8 (with the turbulence model's variable,
/// `turbulence.md` 9.1; not read here), `flags` `[P][64]`, `nbr` `[P][27]`.
#[derive(Clone, Copy, Debug)]
pub struct LevelFields<'a> {
    pub m: &'a [f64],
    pub flags: &'a [u8],
    pub nbr: &'a [NbrIx],
    pub n_macro: usize,
}

impl LevelFields<'_> {
    fn patches(&self, who: &str) -> Result<u64, KernelError> {
        let p = self.flags.len() / CELLS;
        if !matches!(self.n_macro, 4 | 6 | 7 | 8)
            || self.flags.len() != p * CELLS
            || self.m.len() != p * self.n_macro * CELLS
            || self.nbr.len() != p * 27
        {
            return Err(KernelError::invalid(format!(
                "{who}: buffers of {} M, {} flag and {} neighbour entries with n_macro {} are no level",
                self.m.len(),
                self.flags.len(),
                self.nbr.len(),
                self.n_macro
            )));
        }
        Ok(p as u64)
    }
}

/// A view that the ranges of one pass share; each range writes its own patches.
#[derive(Clone, Copy)]
struct View(ffi::LbmIndicatorView);
// SAFETY: the ranges of one pass write disjoint patches of the scratch and of the output, and
// the pass ends before the buffers are used otherwise.
unsafe impl Send for View {}
unsafe impl Sync for View {}

impl View {
    fn raw(&self) -> &ffi::LbmIndicatorView {
        &self.0
    }
}

/// The indicator of the patches `list` (`None`: patches `0 .. n`) of a level on the CPU.
/// Pass 1 runs over every patch of the level, pass 2 over the list.
pub fn cpu_indicator(
    level: &LevelFields,
    params: &IndicatorParams,
    list: Option<&[u64]>,
    n: u64,
    split: Split,
) -> Result<Vec<PatchIndicator>, KernelError> {
    let who = "cpu_indicator";
    let np = level.patches(who)?;
    let a = params.raw()?;
    let n = match list {
        Some(l) => l.len() as u64,
        None if n <= np => n,
        None => return Err(KernelError::invalid(format!("{who}: {n} patches of {np}"))),
    };
    let mut lap = vec![0.0f64; np as usize * CELLS];
    let mut lap_ok = vec![0u8; np as usize * CELLS];
    let view = View(ffi::LbmIndicatorView {
        m: level.m.as_ptr(),
        flags: level.flags.as_ptr(),
        nbr: level.nbr.as_ptr(),
        lap: lap.as_mut_ptr(),
        lap_ok: lap_ok.as_mut_ptr(),
        n_patches: np,
        n_macro: level.n_macro as i32,
        reserved: 0,
    });
    run(np, split, |_, b, e| {
        // SAFETY: valid buffers of np patches; this range writes the scratch of its patches.
        check(unsafe { ffi::lbm_indicator_cpu_lap(view.raw(), &a, b, e) })
    })?;
    let mut out = vec![PatchIndicator::default(); n as usize];
    let dst = Shared::new(out.as_mut_ptr());
    let lp = list.map_or(std::ptr::null(), |l| l.as_ptr());
    let lp = Shared::new(lp as *mut u64);
    run(n, split, |_, b, e| {
        // SAFETY: valid buffers; this range writes out[b .. e].
        check(unsafe { ffi::lbm_indicator_cpu_patches(view.raw(), &a, lp.get(), b, e, dst.get()) })
    })?;
    drop((lap, lap_ok));
    Ok(out)
}

/// [`cpu_indicator`] on GPU `device`: uploads the level, runs both passes there and
/// downloads the patch values. For callers whose fields stay on the device see
/// [`gpu_indicator_resident`].
pub fn gpu_indicator(
    device: i32,
    level: &LevelFields,
    params: &IndicatorParams,
    list: Option<&[u64]>,
    n: u64,
) -> Result<Vec<PatchIndicator>, KernelError> {
    let who = "gpu_indicator";
    let np = level.patches(who)?;
    let n = match list {
        Some(l) => l.len() as u64,
        None if n <= np => n,
        None => return Err(KernelError::invalid(format!("{who}: {n} patches of {np}"))),
    };
    let m = DeviceBuf::with(device, level.m)?;
    let flags = DeviceBuf::with(device, level.flags)?;
    let nbr = DeviceBuf::with(device, level.nbr)?;
    let lap = DeviceBuf::new(device, np as usize * CELLS * 8)?;
    let lap_ok = DeviceBuf::new(device, np as usize * CELLS)?;
    let dlist = match list {
        Some(l) => Some(DeviceBuf::with(device, l)?),
        None => None,
    };
    let out = DeviceBuf::new(device, n as usize * std::mem::size_of::<PatchIndicator>())?;
    let view = ffi::LbmIndicatorView {
        m: m.ptr() as *const f64,
        flags: flags.ptr() as *const u8,
        nbr: nbr.ptr() as *const NbrIx,
        lap: lap.ptr() as *mut f64,
        lap_ok: lap_ok.ptr() as *mut u8,
        n_patches: np,
        n_macro: level.n_macro as i32,
        reserved: 0,
    };
    let lp = dlist.as_ref().map_or(std::ptr::null(), |b| b.ptr() as *const u64);
    // SAFETY: device buffers of the sizes the view states.
    unsafe { gpu_indicator_resident(device, &view, params, lp, n, out.ptr() as *mut PatchIndicator)? };
    let mut host = vec![PatchIndicator::default(); n as usize];
    out.read(&mut host)?;
    Ok(host)
}

/// Both passes on GPU `device` over buffers that live there.
///
/// # Safety
/// `view` holds device pointers of `device` with the sizes it states, `list` is null or `n`
/// patch indices in device memory, and `out` is device memory for `n` results.
pub unsafe fn gpu_indicator_resident(
    device: i32,
    view: &ffi::LbmIndicatorView,
    params: &IndicatorParams,
    list: *const u64,
    n: u64,
    out: *mut PatchIndicator,
) -> Result<(), KernelError> {
    let a = params.raw()?;
    // SAFETY: the caller's contract.
    check(unsafe { ffi::lbm_indicator_gpu_run(device, view, &a, list, n, out) })
}
