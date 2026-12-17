//! Run-time parameters of one level and the slot format of its F buffers.

use crate::error::KernelError;
use crate::ffi;
use crate::intconst;

/// How an 8-byte slot of an F buffer holds a value (`docs/spec/layout.md` section 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// The fp64 value itself.
    Fp64,
    /// `round(value * 2^frac)` as `i64`; arithmetic stays fp64 ("store only").
    /// `frac` is in `1..=63` and values must stay below `2^(63 - frac)` in magnitude.
    Fx64 { frac: u8 },
}

impl Storage {
    pub(crate) fn code(self) -> i32 {
        match self {
            Storage::Fp64 => ffi::LBM_STORAGE_FP64,
            Storage::Fx64 { .. } => ffi::LBM_STORAGE_FX64,
        }
    }

    pub(crate) fn frac(self) -> i32 {
        match self {
            Storage::Fp64 => 0,
            Storage::Fx64 { frac } => frac as i32,
        }
    }
}

/// What the integer kernel tests in every cell (`Arithmetic::Int64`). A failed test sets
/// bits of the range record, which the host reads after the step
/// ([`crate::HostLevel::range_flags`], [`crate::GpuLevel::range_flags`]); the results of
/// that step and of all later ones are then void (`docs/spec/fixedpoint.md` section 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeCheck {
    /// Nothing. Outside the working range the results are wrong without a sign of it: for
    /// timing only, the specification requires the tests.
    Off,
    /// The working range R1 to R5 of the specification.
    On,
    /// The working range, and every sum and product for leaving 64 bits. Slow; it is the
    /// build that shows the working range to be sufficient.
    Full,
}

/// Which compiled copies of phase (b) run ([`crate::CpuStepper::set_kernels`],
/// [`crate::GpuLevel::set_kernels`]). Every choice gives the same bits; they differ in speed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kernels {
    /// Copies compiled for one case each (the default): interior patches, whose 6^3 block
    /// of cells is all fluid ([`crate::HostLevel::interior_mask`]), run a copy without the
    /// wall rule and the rules for missing or inactive neighbours; and every copy carries
    /// only the gradient and subgrid code the parameters need.
    #[default]
    Specialised,
    /// [`Kernels::Specialised`], with the WALE viscosity computed by a separate pass over the
    /// patches of phase (b) into a buffer of 8 bytes per cell, which the collision reads.
    SubgridPass,
    /// One copy with every path for all patches, decided at run time: for comparisons.
    Generic,
    /// [`Kernels::Specialised`], and on the GPU the integer copy of interior patches keeps M
    /// of the patch and of the facing layers of its face neighbours, and the neighbour table,
    /// in shared memory (7280 bytes per patch), filled by asynchronous copies while each
    /// thread loads its own distribution. fp64 runs and the CPU take
    /// [`Kernels::Specialised`].
    Shared,
}

impl Kernels {
    pub(crate) fn code(self) -> i32 {
        match self {
            Kernels::Specialised => ffi::LBM_KERNELS_SPECIALISED,
            Kernels::SubgridPass => ffi::LBM_KERNELS_SGS_PASS,
            Kernels::Generic => ffi::LBM_KERNELS_GENERIC,
            Kernels::Shared => ffi::LBM_KERNELS_SHARED,
        }
    }
}

/// The number format the two phases compute in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Arithmetic {
    /// fp64: the operator of `docs/spec/collision.md` as written, the reference.
    #[default]
    Fp64,
    /// 64-bit integers throughout, as `docs/spec/fixedpoint.md` prescribes. The level must
    /// use [`Storage::Fx64`]: its `frac` is the binary point S of the small format (stored
    /// values, velocity, gradients, and the M buffer, which then holds `i64` instead of
    /// `f64`). `unit_bits` is the binary point W of quantities of order one (density,
    /// relaxation coefficients, constants). The normative format is S = W = 60.
    /// Mass is conserved to the last bit, and so is momentum up to what walls and the body
    /// force give.
    Int64 { unit_bits: u8, check: RangeCheck },
}

impl Arithmetic {
    /// The normative integer format with the range tests on: use with
    /// `Storage::Fx64 { frac: 60 }`.
    pub const INT64: Arithmetic = Arithmetic::Int64 {
        unit_bits: 60,
        check: RangeCheck::On,
    };
}

/// Bits of the range record of the integer kernel (`docs/spec/fixedpoint.md` section 9).
pub mod range {
    use crate::ffi;

    /// R1: `|drho|` above 1/2.
    pub const DENSITY: u32 = ffi::LBM_RANGE_DENSITY;
    /// R2: a velocity component of a cell above 3/4, or of a wall above 1/4.
    pub const VELOCITY: u32 = ffi::LBM_RANGE_VELOCITY;
    /// R3: a non-equilibrium second moment above 1/4, before or after blending.
    pub const STRESS: u32 = ffi::LBM_RANGE_STRESS;
    /// R4: `nu + nu_t` or `r_zeta (nu + nu_t)` above 1/8 (the compressible integer path:
    /// `nu + nu_t` above 3/16).
    pub const VISCOSITY: u32 = ffi::LBM_RANGE_VISCOSITY;
    /// R5: a value written above 1/2 (rest direction), 1/2 (faces), 1/8 (edges) or 1/32
    /// (corners).
    pub const VALUE: u32 = ffi::LBM_RANGE_VALUE;
    /// [`super::RangeCheck::Full`] only: an operation left the 64-bit range.
    pub const WRAPPED: u32 = ffi::LBM_RANGE_WRAPPED;
}

/// A [`Params`] in the form the C ABI takes, with the constants of the integer kernel it
/// points at when there are any.
pub(crate) struct FfiParams {
    pub(crate) prm: ffi::LbmParams,
    /// Keeps `prm.int_consts` alive; the box does not move with `self`.
    _consts: Option<Box<ffi::LbmIntConsts>>,
}

/// Parameters of the collision operator in lattice units (`docs/spec/collision.md` section 2).
/// The fields are checked by the kernel library when a phase is called.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Molecular viscosity.
    pub nu: f64,
    /// Bulk viscosity over shear viscosity: a property of the fluid, about 0.6 for air.
    /// With 2/3 the two relaxation rates are equal.
    pub r_zeta: f64,
    /// Bulk relaxation rate given directly; `r_zeta` is then ignored.
    pub omega2: Option<f64>,
    /// Stress blend in `0..=1`: 1 keeps the cumulant stress, 0 takes the finite-difference one.
    pub sigma: f64,
    /// WALE constant; 0 switches the subgrid model off.
    pub c_wale: f64,
    /// The body force of the step and of the level's previous step, whose half step the stored
    /// distributions still carry (`docs/spec/force.md` 2.4, 4).
    pub force: crate::force::ForceStep,
    /// Whether phase (b) computes the velocity gradient. `None` computes it exactly when
    /// the blend or the subgrid model needs it.
    pub use_grad: Option<bool>,
    /// fp64 (the default) or integer arithmetic.
    pub arithmetic: Arithmetic,
}

impl Params {
    /// The fluid's viscosity and bulk-to-shear viscosity ratio, with the defaults of the
    /// specification for the rest: `sigma = 0.98`, WALE with `C_w = 0.325`, no body force.
    pub fn new(nu: f64, r_zeta: f64) -> Self {
        Params {
            nu,
            r_zeta,
            omega2: None,
            sigma: 0.98,
            c_wale: 0.325,
            force: crate::force::ForceStep::NONE,
            use_grad: None,
            arithmetic: Arithmetic::Fp64,
        }
    }

    /// The cumulant collision alone: no stress blend, no subgrid model, so no gradient.
    pub fn without_gradient(nu: f64, r_zeta: f64) -> Self {
        Params {
            sigma: 1.0,
            c_wale: 0.0,
            ..Params::new(nu, r_zeta)
        }
    }

    /// Whether phase (b) computes the velocity gradient with these parameters.
    pub fn has_grad(&self) -> bool {
        self.use_grad
            .unwrap_or(self.sigma < 1.0 || self.c_wale > 0.0)
    }

    /// The parameters for fp64 arithmetic on slots of `storage`, whatever `arithmetic` says.
    pub(crate) fn to_ffi_fp64(self, storage: Storage) -> ffi::LbmParams {
        ffi::LbmParams {
            nu: self.nu,
            r_zeta: self.r_zeta,
            omega2: self.omega2.unwrap_or(0.0),
            sigma: self.sigma,
            c_wale: self.c_wale,
            force: self.force,
            storage: storage.code(),
            frac: storage.frac(),
            use_grad: self.has_grad() as i32,
            reserved: 0,
            int_consts: std::ptr::null(),
            overflow: std::ptr::null_mut(),
        }
    }

    /// The parameters for the phases on a level with slots of `storage`.
    pub(crate) fn to_ffi(self, storage: Storage) -> Result<FfiParams, KernelError> {
        let mut prm = self.to_ffi_fp64(storage);
        let Arithmetic::Int64 { unit_bits, check } = self.arithmetic else {
            return Ok(FfiParams { prm, _consts: None });
        };
        let Storage::Fx64 { frac } = storage else {
            return Err(KernelError::invalid(
                "integer arithmetic needs a level with Storage::Fx64 slots",
            ));
        };
        let consts = Box::new(intconst::int_consts(&self, frac, unit_bits, check)?);
        prm.storage = ffi::LBM_STORAGE_INT64;
        prm.int_consts = &*consts;
        Ok(FfiParams {
            prm,
            _consts: Some(consts),
        })
    }

    /// The constants of the integer kernel for these parameters on slots with `frac`
    /// fractional bits, as the kernels receive them: for tests against other
    /// implementations of the same arithmetic.
    pub fn int_constants(&self, frac: u8) -> Result<ffi::LbmIntConsts, KernelError> {
        match self.arithmetic {
            Arithmetic::Int64 { unit_bits, check } => {
                intconst::int_consts(self, frac, unit_bits, check)
            }
            Arithmetic::Fp64 => Err(KernelError::invalid(
                "int_constants: the parameters ask for fp64 arithmetic",
            )),
        }
    }
}
