//! Single-cell operators of the kernel library, evaluated on the CPU: the collision, the
//! moments, the reconstruction of a distribution from macroscopic data, and the lattice
//! tables as the C++ side sees them. Used by tests and to initialise fields.

use crate::error::{KernelError, check};
use crate::ffi;
use crate::level::HostLevel;
use crate::params::{Params, Storage};

/// Result of [`collide`].
#[derive(Clone, Copy, Debug)]
pub struct Collision {
    /// Post-collision deviations.
    pub df: [f64; 27],
    /// Density deviation of the cell.
    pub drho: f64,
    /// Velocity of the cell (includes half the body-force acceleration).
    pub u: [f64; 3],
    /// Subgrid viscosity that was used.
    pub nu_t: f64,
}

/// The gradients the collision takes from the neighbour cells (`docs/spec/collision.md`
/// section 7).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gradients {
    /// `velocity[a][b] = d u_b / d x_a`.
    pub velocity: [[f64; 3]; 3],
    /// `density[a] = d rho / d x_a`.
    pub density: [f64; 3],
}

/// Collision of one cell (`docs/spec/collision.md` sections 3 to 6, with the correction
/// after the collision of section 6.1). With `None` the operator runs without gradients
/// (`has_grad` false): no stress blend, no subgrid model.
pub fn collide(
    params: &Params,
    df: &[f64; 27],
    grad: Option<&Gradients>,
) -> Result<Collision, KernelError> {
    collide_with(params, df, grad, true)
}

/// The collision without the correction of section 6.1 of the specification. The kernels
/// always correct; this is for checks of the formulas themselves.
pub fn collide_open(
    params: &Params,
    df: &[f64; 27],
    grad: Option<&Gradients>,
) -> Result<Collision, KernelError> {
    collide_with(params, df, grad, false)
}

fn collide_with(
    params: &Params,
    df: &[f64; 27],
    grad: Option<&Gradients>,
    corrected: bool,
) -> Result<Collision, KernelError> {
    let prm = params.to_ffi_fp64(Storage::Fp64);
    let mut out = Collision {
        df: [0.0; 27],
        drho: 0.0,
        u: [0.0; 3],
        nu_t: 0.0,
    };
    let mut mac = [0.0f64; 4];
    let grad_ptr = grad.map_or(std::ptr::null(), |g| g.velocity.as_ptr() as *const f64);
    let grho_ptr = grad.map_or(std::ptr::null(), |g| g.density.as_ptr());
    let entry = if corrected {
        ffi::lbm_cpu_collide_cell
    } else {
        ffi::lbm_cpu_collide_cell_open
    };
    // SAFETY: df and out.df hold 27 values, the gradients 9 and 3 when present, mac 4.
    check(unsafe {
        entry(
            &prm,
            df.as_ptr(),
            grad_ptr,
            grho_ptr,
            grad.is_some() as i32,
            out.df.as_mut_ptr(),
            mac.as_mut_ptr(),
            &mut out.nu_t,
        )
    })?;
    out.drho = mac[0];
    out.u = [mac[1], mac[2], mac[3]];
    Ok(out)
}

/// Result of [`int_collide`]. All values are raw integers in the small format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntCollision {
    /// Post-collision deviations.
    pub df: [i64; 27],
    /// `[drho, ux, uy, uz]` as phase (a) writes them into M.
    pub macros: [i64; 4],
    /// The momentum the body force gave the cell: `ra` of `docs/spec/fixedpoint.md`.
    pub force: [i64; 3],
    /// The range bits ([`crate::range`]) the cell set; when not zero, `df` is void.
    pub flags: u32,
}

/// The gradients of the integer kernel: raw integers in the small format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntGradients {
    /// `velocity[a][b] = d u_b / d x_a`.
    pub velocity: [[i64; 3]; 3],
    /// `density[a] = d rho / d x_a`.
    pub density: [i64; 3],
}

/// The collision of one cell in integer arithmetic, as phase (b) of a level with
/// `Storage::Fx64 { frac }` runs it (`docs/spec/fixedpoint.md` section 5). `params` must
/// ask for [`crate::Arithmetic::Int64`]. With `None` the operator runs without gradients.
pub fn int_collide(
    params: &Params,
    frac: u8,
    df: &[i64; 27],
    grad: Option<&IntGradients>,
) -> Result<IntCollision, KernelError> {
    let consts = params.int_constants(frac)?;
    let mut out = IntCollision {
        df: [0; 27],
        macros: [0; 4],
        force: [0; 3],
        flags: 0,
    };
    let grad_ptr = grad.map_or(std::ptr::null(), |g| g.velocity.as_ptr() as *const i64);
    let grho_ptr = grad.map_or(std::ptr::null(), |g| g.density.as_ptr());
    // SAFETY: df and out.df hold 27 values, the gradients 9 and 3 when present, the macros
    // 4 and the force 3.
    check(unsafe {
        ffi::lbm_cpu_int_collide_cell(
            &consts,
            df.as_ptr(),
            grad_ptr,
            grho_ptr,
            grad.is_some() as i32,
            out.df.as_mut_ptr(),
            out.macros.as_mut_ptr(),
            out.force.as_mut_ptr(),
            &mut out.flags,
        )
    })?;
    Ok(out)
}

/// The integer collision from the ten raw moments
/// `[drho, jx, jy, jz, Pxx, Pyy, Pzz, Pxy, Pxz, Pyz]` instead of the 27 values: for tests of
/// the working range, whose corners are stated in moments. Returns the post-collision
/// deviations and the range bits.
pub fn int_collide_moments(
    params: &Params,
    frac: u8,
    moments: &[i64; 10],
    grad: Option<&IntGradients>,
) -> Result<([i64; 27], u32), KernelError> {
    let consts = params.int_constants(frac)?;
    let mut df = [0i64; 27];
    let mut flags = 0u32;
    let grad_ptr = grad.map_or(std::ptr::null(), |g| g.velocity.as_ptr() as *const i64);
    let grho_ptr = grad.map_or(std::ptr::null(), |g| g.density.as_ptr());
    // SAFETY: the moments hold 10 values, df 27, the gradients 9 and 3 when present.
    check(unsafe {
        ffi::lbm_cpu_int_collide_moments(
            &consts,
            moments.as_ptr(),
            grad_ptr,
            grho_ptr,
            grad.is_some() as i32,
            df.as_mut_ptr(),
            &mut flags,
        )
    })?;
    Ok((df, flags))
}

/// `to_fix(x, frac)` of `docs/spec/fixedpoint.md` section 10 for `|x| < 1`: the integer
/// nearest to `x 2^frac`, ties to even. The conversion of everything that enters the
/// integer kernel from fp64.
pub fn to_fix(x: f64, frac: u8) -> i64 {
    crate::intconst::to_fix(x, u32::from(frac))
}

/// `to_f64(v, frac)` of the same section: the fp64 value nearest to `v 2^-frac`.
pub fn to_f64(v: i64, frac: u8) -> f64 {
    v as f64 / (1u64 << frac) as f64
}

/// The gradients phase (b) uses for cell `(patch, cell)`: central differences of the M
/// buffer with the wall rules of `docs/spec/collision.md` section 7. The cell's own values
/// are read from M too.
pub fn gradients_at(
    level: &mut HostLevel,
    patch: usize,
    cell: usize,
) -> Result<Gradients, KernelError> {
    level.validate()?;
    if patch >= level.n_patches() || cell >= lbm_core::PATCH_CELLS {
        return Err(KernelError::invalid(format!(
            "gradients_at: no cell ({patch}, {cell})"
        )));
    }
    let view = level.view();
    let mut g = Gradients::default();
    // SAFETY: the view points at the buffers of `level`, whose flags and neighbour table
    // were validated; the outputs hold 9 and 3 values.
    check(unsafe {
        ffi::lbm_cpu_gradient_cell(
            &view,
            patch as u64,
            cell as u32,
            g.velocity.as_mut_ptr() as *mut f64,
            g.density.as_mut_ptr(),
        )
    })?;
    Ok(g)
}

/// Raw moments of one cell: `[drho, jx, jy, jz, Pxx, Pyy, Pzz, Pxy, Pxz, Pyz]`.
pub fn raw_moments(df: &[f64; 27]) -> [f64; 10] {
    let mut out = [0.0f64; 10];
    // SAFETY: df holds 27 values and out 10. The call fails only on null pointers.
    let rc = unsafe { ffi::lbm_cpu_moments_cell(df.as_ptr(), out.as_mut_ptr()) };
    debug_assert_eq!(rc, ffi::LBM_OK);
    out
}

/// Distribution deviations with density `1 + drho`, velocity `u`, first central moments `-k`,
/// second central-moment deviations `m2 = [xx, yy, zz, xy, xz, yz]` and zero cumulants above
/// second order (`docs/spec/collision.md` sections 5 and 6). The correction of section 6.1
/// belongs to a collision and is not applied.
pub fn reconstruct(
    drho: f64,
    u: [f64; 3],
    k: [f64; 3],
    m2: [f64; 6],
) -> Result<[f64; 27], KernelError> {
    let mut out = [0.0f64; 27];
    // SAFETY: the arrays have the sizes the function reads and writes.
    check(unsafe {
        ffi::lbm_cpu_reconstruct_cell(drho, u.as_ptr(), k.as_ptr(), m2.as_ptr(), out.as_mut_ptr())
    })?;
    Ok(out)
}

/// Equilibrium deviations `f_eq - w` for density `rho` and velocity `u`: the fixed point of
/// the collision.
pub fn equilibrium(rho: f64, u: [f64; 3]) -> Result<[f64; 27], KernelError> {
    let drho = rho - 1.0;
    let third = drho * (1.0 / 3.0);
    reconstruct(drho, u, [0.0; 3], [third, third, third, 0.0, 0.0, 0.0])
}

/// WALE subgrid viscosity for the gradient `grad[a][b] = d u_b / d x_a`
/// (`docs/spec/collision.md` section 8).
pub fn wale(grad: &[[f64; 3]; 3], c_wale: f64) -> f64 {
    let mut out = 0.0f64;
    // SAFETY: grad holds 9 values. The call fails only on null pointers.
    let rc = unsafe { ffi::lbm_cpu_wale(grad.as_ptr() as *const f64, c_wale, &mut out) };
    debug_assert_eq!(rc, ffi::LBM_OK);
    out
}

/// Converts values to F-buffer slots.
pub fn encode(storage: Storage, values: &[f64], slots: &mut [u64]) -> Result<(), KernelError> {
    if values.len() != slots.len() {
        return Err(KernelError::invalid("encode: slices differ in length"));
    }
    // SAFETY: both slices hold `len` 8-byte elements.
    check(unsafe {
        ffi::lbm_cpu_encode(
            storage.code(),
            storage.frac(),
            values.as_ptr(),
            slots.as_mut_ptr().cast(),
            values.len() as u64,
        )
    })
}

/// Converts F-buffer slots to values.
pub fn decode(storage: Storage, slots: &[u64], values: &mut [f64]) -> Result<(), KernelError> {
    if values.len() != slots.len() {
        return Err(KernelError::invalid("decode: slices differ in length"));
    }
    // SAFETY: both slices hold `len` 8-byte elements.
    check(unsafe {
        ffi::lbm_cpu_decode(
            storage.code(),
            storage.frac(),
            slots.as_ptr().cast(),
            values.as_mut_ptr(),
            values.len() as u64,
        )
    })
}

/// The lattice and patch tables compiled into the kernels.
pub type LatticeTables = ffi::LbmLatticeTables;

fn empty_tables() -> Box<LatticeTables> {
    // SAFETY: the struct is plain integers and floats; all-zero is a valid value.
    Box::new(unsafe { std::mem::zeroed() })
}

/// The tables as the host compiler evaluated them.
pub fn cpu_lattice_tables() -> Result<Box<LatticeTables>, KernelError> {
    let mut t = empty_tables();
    // SAFETY: valid out pointer.
    check(unsafe { ffi::lbm_cpu_lattice_tables(&mut *t) })?;
    Ok(t)
}

/// The tables computed by a kernel on the device.
pub fn gpu_lattice_tables(device: i32) -> Result<Box<LatticeTables>, KernelError> {
    let mut t = empty_tables();
    // SAFETY: valid out pointer.
    check(unsafe { ffi::lbm_gpu_lattice_tables(device, &mut *t) })?;
    Ok(t)
}
