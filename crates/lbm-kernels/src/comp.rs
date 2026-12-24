//! Kernels of the compressible model (`docs/spec/compressible.md`, port in section 13): one
//! level of fluid patches, two F buffers or one in the AA pattern ([`CompLayout`]), fp64
//! arithmetic with [`Storage::Fp64`] or [`Storage::Fx64`] slots, the total energy of spec 6.4,
//! and the wall mask of the cells the wall stage takes. The C ABI is
//! `cxx/include/lbm_comp.h`; the arithmetic follows `lbm_comp` operation by operation, so a
//! level with fp64 slots gives the same bits as `lbm_comp::CompSim` on the same periodic box,
//! and the CPU and the GPU give the same bits as each other.
//!
//! * [`CompParams`]: the parameters, `#[repr(C)]` as the C struct;
//! * [`CompLevel`]: the buffers of a level in host memory and the passes on the CPU;
//! * [`GpuCompLevel`]: the same buffers and passes on a CUDA device;
//! * [`collide_cell`]: the collision of one cell;
//! * [`int`]: the integer path of spec 17 ([`CompParams::with_int_arithmetic`]) one cell at a
//!   time, for the bit comparison with `lbm_comp::int`;
//! * [`level`]: the element functions that move `E`, `A` and whole cells between refinement
//!   levels (spec 13.8 and 15), on the CPU and, for the bit comparison, on a GPU.
//!
//! One step is the macroscopic pass with synchronisation of `A` and `E`, the collision pass,
//! the flux pass (total-energy fluxes of every face, once), the energy pass and the swap of
//! the F buffers (or the flip of the AA parity).

use std::ffi::c_void;
use std::ptr::NonNull;

use lbm_core::{C, NBR, PATCH_CELLS, Q, cell_coords, cell_index, f_index, nbr_index};

use crate::boxgrid::{AxisBc, UniformBox};
use crate::cell;
use crate::error::{KernelError, check};
use crate::ffi::{LBM_NBR_MAX, LBM_STORAGE_INT64, NbrIx};
use crate::level::check_nbr;
use crate::params::Storage;

/// Stored macroscopic values per cell: `drho, ux, uy, uz, theta, A, rho^(gamma - 1)` and the
/// copy of `nu~` of the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.1).
pub const COMP_M: usize = 8;
/// Index of `theta` in the stored values.
pub const COMP_M_THETA: usize = 4;
/// Index of `A` in the stored values.
pub const COMP_M_A: usize = 5;
/// Index of `rho^(gamma - 1)` in the stored values.
pub const COMP_M_RPOW: usize = 6;
/// Index of the copy of `nu~` in the stored values (written only with the model).
pub const COMP_M_NT: usize = 7;
/// Turbulence models of the boundary layer (`lbm_comp_sa`).
pub const SA_OFF: i32 = 0;
pub const SA_RANS: i32 = 1;
/// [`SA_RANS`] with the length of DDES and the aligned shielding (`docs/spec/turbulence.md` 3.2).
pub const SA_DDES: i32 = 2;
/// The k-omega SST model (`docs/spec/turbulence.md` 14): `k` in the field of `nu~`, `omega` and
/// `S F2` in the fields of [`CompLevel::set_sst`].
pub const SA_SST: i32 = 3;
/// [`SA_SST`] as a DDES (`docs/spec/turbulence.md` 14.7): the destruction of `k` has the length
/// of the grid where the aligned shielding lets it. The fields are those of [`SA_SST`].
pub const SA_SST_DDES: i32 = 4;

/// True for the k-omega SST model, with or without the shielding of DDES: the value of
/// [`CompParams::sa`].
pub fn is_sst(sa: i32) -> bool {
    sa == SA_SST || sa == SA_SST_DDES
}
/// Rows of the fields of the SST model, `[P][2][64]`: `omega` and `S F2`.
pub const SST_OMEGA: usize = 0;
pub const SST_SF: usize = 1;
/// Rows of the copies the macroscopic pass writes with the SST model, `[P][2][64]`: `omega`
/// and the eddy viscosity of the step.
pub const MT_OMEGA: usize = 0;
pub const MT_NUT: usize = 1;
/// Face flux that could not be represented.
pub const FLUX_NONE: i64 = i64::MIN;
/// Marker of a cell without a valid total energy.
pub const ENERGY_NONE: i64 = i64::MIN;

/// Viscosity laws (`lbm_comp_visc`).
pub const VISC_KINEMATIC: i32 = 0;
pub const VISC_DYNAMIC: i32 = 1;
pub const VISC_SUTHERLAND: i32 = 2;

/// Defect schemes (`lbm_comp_defect`).
pub const DEFECT_OFF: i32 = 0;
pub const DEFECT_CENTRAL: i32 = 1;
pub const DEFECT_UPWIND: i32 = 2;
pub const DEFECT_CHARACTERISTIC: i32 = 3;

/// Where the populations of a level lie (`lbm_comp_layout`, `docs/spec/layout.md` 3 and 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompLayout {
    /// Two F buffers, push streaming.
    TwoBuffers,
    /// One F buffer in the AA pattern: before an even step it holds the normal layout, before
    /// an odd step the odd one.
    Aa,
}

const LAYOUT_TWO: i32 = 0;
const LAYOUT_AA_EVEN: i32 = 1;
const LAYOUT_AA_ODD: i32 = 2;

/// Energy schemes (`lbm_comp_energy`).
pub const ENERGY_ENTROPY: i32 = 0;
pub const ENERGY_TOTAL: i32 = 1;

/// Bits of [`CompParams::flags`] (`lbm_comp_flag`).
pub mod flag {
    pub const USE_GRAD: i32 = 1;
    pub const GALILEAN: i32 = 2;
    pub const FD_DEFECT: i32 = 4;
    pub const POST_CORRECTION: i32 = 8;
    pub const CUBIC_FD: i32 = 16;
    pub const SENSOR: i32 = 32;
    pub const DUCROS: i32 = 64;
    pub const SCHEDULE: i32 = 128;
    pub const ENTROPY: i32 = 256;
    pub const SECOND_ORDER: i32 = 512;
    pub const CLIP: i32 = 1024;
    pub const HEAT: i32 = 2048;
}

/// Parameters of the compressible operator and stepper (`lbm_comp_params`); the fields
/// mirror `lbm_comp::CompParams`, see there and `lbm_comp.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompParams {
    pub nu: f64,
    pub r_zeta: f64,
    /// Bulk relaxation rate given directly when `> 0`.
    pub omega2: f64,
    pub sigma: f64,
    pub c_wale: f64,
    /// The body force of the step and of the level's previous step (`docs/spec/force.md` 2.4).
    pub force: crate::ffi::LbmForceStep,
    pub gamma: f64,
    pub prandtl: f64,
    pub prandtl_t: f64,
    pub theta_ref: f64,
    pub suth_s: f64,
    pub upwind_lo: f64,
    pub upwind_hi: f64,
    pub sensor_s0: f64,
    pub sensor_s1: f64,
    pub c_beta: f64,
    pub sigma_shock: f64,
    pub sched_s0: f64,
    pub sched_m1: f64,
    pub sched_s1: f64,
    pub sched_m2: f64,
    pub sched_m3: f64,
    /// Spalart-Allmaras model, read only with `sa != 0`: `2^l` on level `l` (`nu~` of the
    /// level is `sa_scale` times the stored value), and `nu~` of the free stream in lattice
    /// units of level 0.
    pub sa_scale: f64,
    pub sa_far: f64,
    /// Wall columns (`docs/spec/wall_column.md`): cells of the level nearer to a wall than this
    /// many of its cells take `sigma = 0`; 0 for none, above 0 only with the model.
    pub sigma_dist: f64,
    /// The k-omega SST model, read only with [`SA_SST`]: `k`, `omega` and the floor of the cross
    /// diffusion of the stream, in the lattice units of the level (`sa_scale` is the factor of
    /// the level as above).
    pub sst_k: f64,
    pub sst_omega: f64,
    pub sst_cd: f64,
    pub visc: i32,
    pub defect: i32,
    pub energy: i32,
    /// `gamma - 1 = pow_p / pow_q`; both 0 when `gamma == 1`.
    pub pow_p: i32,
    pub pow_q: i32,
    pub flags: i32,
    pub storage: i32,
    pub frac: i32,
    /// [`SA_OFF`], [`SA_RANS`], [`SA_DDES`], [`SA_SST`] or [`SA_SST_DDES`].
    pub sa: i32,
    pub reserved: i32,
}

impl CompParams {
    /// Sets the slot format.
    pub fn with_storage(mut self, storage: Storage) -> Self {
        self.storage = storage.code();
        self.frac = storage.frac();
        self
    }

    /// Selects the integer path (`docs/spec/compressible.md` 17): `Fx64 { frac: 60 }` slots,
    /// the macroscopic, collision and flux passes in 64-bit integers. Needs the total energy
    /// and `CUBIC_FD`; the level is a `Storage::Fx64 { frac: 60 }` level.
    pub fn with_int_arithmetic(mut self) -> Self {
        self.storage = LBM_STORAGE_INT64;
        self.frac = INT_BITS;
        self
    }

    /// Whether the parameters select the integer path.
    pub fn int_arithmetic(&self) -> bool {
        self.storage == LBM_STORAGE_INT64
    }
}

/// Fractional bits of the integer path.
pub const INT_BITS: i32 = 60;

/// Range-record bit R6 of the integer path (`LBM_COMP_RANGE_THERMAL`): the temperature ratio
/// outside `(0, 2]`. The other bits are those of `crate::ffi::LBM_RANGE_*`.
pub const RANGE_THERMAL: u32 = 32;

/// What the collision of one cell takes besides its populations (`lbm_comp_extras`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompExtras {
    pub theta: f64,
    pub nu: f64,
    pub source: [f64; 3],
    pub zeta_a: f64,
    pub sigma: f64,
}

/// What the collision of one cell reports (`lbm_comp_collision`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompCollisionInfo {
    pub drho: f64,
    pub u: [f64; 3],
    pub omega1: f64,
    pub omega2: f64,
    pub nu_t: f64,
    pub zeta: f64,
    /// `KE(rho, u) - KE(rho, w)`: the work of the body force on the cell
    /// (`docs/spec/force.md` 2.3); 0 without a force.
    pub work: f64,
    /// The work in the units of `E` (on the integer path `KE(U) - KE(W)`), [`ENERGY_NONE`]
    /// when not representable; 0 without a force.
    pub work_e: i64,
}

/// Macroscopic state of one cell and its gradients for the level coupling: the state part of
/// `lbm_comp_cell_state`, `grad[3 a + b] = d u_b / d x_a`. The cell's centre, the last field
/// of the C struct, is an argument of the functions that read it (`*_at`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompCellState {
    pub drho: f64,
    pub u: [f64; 3],
    pub theta: f64,
    pub grad: [f64; 9],
    pub grho: [f64; 3],
    pub gtheta: [f64; 3],
}

/// `lbm_comp_cell_state` as the C side reads it: the state, the cell's centre and `nu~` of the
/// Spalart-Allmaras model in the lattice units of the level (read only with the model,
/// `docs/spec/turbulence.md` 9.5); with the k-omega SST model the eddy viscosity of the cell in
/// the same units (14.8).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawCellState {
    state: CompCellState,
    x: [f64; 3],
    nt: f64,
}

/// What the coarse level gives one ghost cell (`lbm_comp_prolong_in`, spec 15.3).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompProlongIn {
    /// Coarse `drho, ux, uy, uz, A` of the 4 x 4 x 4 stencil, index `x + 4y + 16z`; the
    /// sixth, read only with the Spalart-Allmaras model of the fine level, the stored `nu~`
    /// (lattice units of level 0, `docs/spec/turbulence.md` 9.5); with the k-omega SST model of
    /// the fine level the sixth to the eighth are the stored `k`, `omega` and eddy viscosity
    /// (14.8).
    pub stencil: [[f64; 64]; 8],
    /// The same of the coarse cell that holds the fine cell.
    pub holder: [f64; 8],
    /// Nonzero: the fine centre lies above the nearest coarse centre on that axis.
    pub high: [i32; 3],
    /// Nonzero: every stencil cell exists and is fluid.
    pub full: i32,
    /// Centre of the fine cell in level-0 cells (`docs/spec/force.md` 2.4), read only with
    /// `LBM_FORCE_FIELD`.
    pub x: [f64; 3],
}

/// A ghost cell (`lbm_comp_prolong_out`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompProlongOut {
    pub f: [f64; Q],
    pub a: f64,
    pub from_stencil: i32,
    pub reserved: i32,
    /// Stored `nu~` of the ghost (lattice units of level 0), with the k-omega SST model its
    /// stored `k`; 0 without a model.
    pub nt: f64,
    /// Stored `omega` and `S F2` of the ghost with the k-omega SST model; 0 otherwise.
    pub sst: [f64; 2],
}

/// The eight children of a covered cell (`lbm_comp_restrict_in`, spec 15.4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompRestrictIn {
    pub f: [[f64; Q]; 8],
    pub e: [i64; 8],
    pub a: [f64; 8],
    pub r: [u32; 8],
    pub fluid: [u8; 8],
    pub n_child: u32,
    pub reserved: u32,
    /// Centre of the coarse cell in level-0 cells (`docs/spec/force.md` 2.4), read only with
    /// `LBM_FORCE_FIELD`.
    pub x: [f64; 3],
    /// Stored `nu~` of the children, read only with the Spalart-Allmaras model of the coarse
    /// level; with the k-omega SST model their stored `k`.
    pub nt: [f64; 8],
    /// Stored `omega` and `S F2` of the children, read only with the k-omega SST model of the
    /// coarse level.
    pub sst: [[f64; 8]; 2],
}

/// A covered cell (`lbm_comp_restrict_out`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompRestrictOut {
    pub f: [f64; Q],
    pub e: i64,
    pub a: f64,
    pub theta: f64,
    pub r: u32,
    /// Zero when no child is fluid (nothing else written).
    pub ok: i32,
    /// Stored `nu~` (`k` with the k-omega SST model): the mass-weighted mean of the fluid
    /// children; 0 without a model.
    pub nt: f64,
    /// Stored `omega` and `S F2` with the k-omega SST model: the same mean; 0 otherwise.
    pub sst: [f64; 2],
}

/// The flux correction of one coarse cell (`lbm_comp_reflux_in`, spec 15.5).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompRefluxIn {
    pub f: [f64; Q],
    pub theta: f64,
    pub dm: f64,
    pub dj: [f64; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CompView {
    f_src: *const c_void,
    f_dst: *mut c_void,
    m: *mut f64,
    a: *mut f64,
    e: *mut i64,
    flux: *mut i64,
    nbr: *const NbrIx,
    wall_mask: *const u64,
    n_patches: u64,
    layout: i32,
    reserved: i32,
    range: *mut u32,
    origin: *const i32,
    nt: *mut f64,
    dist: *const f32,
    sst: *mut f64,
    mt: *mut f64,
}

/// The view crosses threads: within one pass the ranges of different threads write disjoint
/// memory (M, A and E of their own cells; F slots with one writer each, also in the AA
/// pattern, where a cell writes exactly the slots it read).
#[derive(Clone, Copy)]
struct SharedView(CompView);
// SAFETY: see above; the buffers outlive the pass because the caller holds `&mut CompLevel`.
unsafe impl Send for SharedView {}
unsafe impl Sync for SharedView {}

#[repr(C)]
pub(crate) struct RawGpuComp {
    _private: [u8; 0],
}

const BUF_F: i32 = 0;
const BUF_M: i32 = 1;
const BUF_A: i32 = 2;
const BUF_E: i32 = 3;
const BUF_NBR: i32 = 4;
const BUF_FLUX: i32 = 5;
const BUF_NT: i32 = 6;
const BUF_DIST: i32 = 7;
const BUF_SST: i32 = 8;
const BUF_MT: i32 = 9;

unsafe extern "C" {
    fn lbm_cpu_comp_check(level: *const CompView, params: *const CompParams) -> i32;
    fn lbm_cpu_comp_macro(
        level: *const CompView,
        params: *const CompParams,
        patch_begin: u64,
        patch_end: u64,
        sync: i32,
    ) -> i32;
    fn lbm_cpu_comp_collide(
        level: *const CompView,
        params: *const CompParams,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    fn lbm_cpu_comp_flux(
        level: *const CompView,
        params: *const CompParams,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    fn lbm_cpu_comp_energy(
        level: *const CompView,
        params: *const CompParams,
        patch_begin: u64,
        patch_end: u64,
    ) -> i32;
    fn lbm_cpu_comp_int_macro_cell(
        params: *const CompParams,
        df: *const i64,
        e: i64,
        a: f64,
        x: *const f64,
        out: *mut int::IntMacro,
    ) -> i32;
    fn lbm_cpu_comp_int_collide_cell(
        params: *const CompParams,
        df: *const i64,
        scalars: *const int::IntScalars,
        grad: *const i64,
        x: *const f64,
        out_df: *mut i64,
        out_range: *mut u32,
        out_work: *mut i64,
    ) -> i32;
    fn lbm_cpu_comp_int_advect(u: *const i64, g: *const i64, nodes: *const i64, clip: i32, out: *mut i64) -> i32;
    fn lbm_cpu_comp_int_carried(
        params: *const CompParams,
        axis: i32,
        face: *const int::IntFace,
        post: *const i64,
        a_x: *const f64,
        out: *mut i64,
        out_ok: *mut i32,
    ) -> i32;
    fn lbm_gpu_comp_range(level: *mut RawGpuComp, out_range: *mut u32) -> i32;
    fn lbm_gpu_comp_range_clear(level: *mut RawGpuComp) -> i32;
    fn lbm_cpu_comp_collide_cell(
        params: *const CompParams,
        df: *const f64,
        extras: *const CompExtras,
        grad: *const f64,
        grho: *const f64,
        has_grad: i32,
        x: *const f64,
        out_df: *mut f64,
        out_info: *mut CompCollisionInfo,
    ) -> i32;
    fn lbm_comp_restrict_energy(
        e8: *const i64,
        r8: *const u32,
        all_fluid: i32,
        n_child: u32,
        out_e: *mut i64,
        out_r: *mut u32,
    ) -> i32;
    fn lbm_comp_restrict_entropy(
        drho8: *const f64,
        a8: *const f64,
        fluid8: *const u8,
        out_a: *mut f64,
    ) -> i32;
    fn lbm_comp_energy_slope(e_minus: i64, e_0: i64, e_plus: i64, out_slope: *mut i64) -> i32;
    fn lbm_comp_prolong_energy(
        e_p: i64,
        r_p: u32,
        slope3: *const i64,
        n_child: u32,
        out_e8: *mut i64,
        out_r8: *mut u32,
    ) -> i32;
    fn lbm_comp_reflux_energy(
        e: *mut i64,
        r: *mut u32,
        a_coarse: i64,
        a_fine: i64,
        n_child: u32,
    ) -> i32;
    fn lbm_comp_defect_source(params: *const CompParams, state: *const RawCellState, out_source3: *mut f64) -> i32;
    fn lbm_comp_rebuild_cell(
        params: *const CompParams,
        state: *const RawCellState,
        source3: *const f64,
        out_f27: *mut f64,
    ) -> i32;
    fn lbm_comp_theta_of(
        params: *const CompParams,
        rho: f64,
        w3: *const f64,
        e: i64,
        a: f64,
        out_theta: *mut f64,
    ) -> i32;
    fn lbm_comp_level_debt(params: *const CompParams, f27: *const f64, x3: *const f64, out_h: *mut i64) -> i32;
    fn lbm_comp_prolong_cell(
        fine: *const CompParams,
        coarse: *const CompParams,
        input: *const CompProlongIn,
        out: *mut CompProlongOut,
    ) -> i32;
    fn lbm_comp_restrict_cell(
        fine: *const CompParams,
        coarse: *const CompParams,
        input: *const CompRestrictIn,
        out: *mut CompRestrictOut,
    ) -> i32;
    fn lbm_comp_reflux_cell(input: *const CompRefluxIn, out_f27: *mut f64) -> i32;
    fn lbm_gpu_comp_level_cells(
        device: i32,
        op: i32,
        params0: *const CompParams,
        params1: *const CompParams,
        n: u64,
        input: *const c_void,
        out: *mut c_void,
    ) -> i32;
    fn lbm_gpu_comp_create(
        device: i32,
        n_patches: u64,
        aa: i32,
        out_level: *mut *mut RawGpuComp,
    ) -> i32;
    fn lbm_gpu_comp_destroy(level: *mut RawGpuComp) -> i32;
    fn lbm_gpu_comp_bytes(level: *const RawGpuComp, out_bytes: *mut u64) -> i32;
    fn lbm_gpu_comp_upload(
        level: *mut RawGpuComp,
        buffer: i32,
        first: u64,
        count: u64,
        host: *const c_void,
    ) -> i32;
    fn lbm_gpu_comp_download(
        level: *mut RawGpuComp,
        buffer: i32,
        first: u64,
        count: u64,
        host: *mut c_void,
    ) -> i32;
    fn lbm_gpu_comp_macro(level: *mut RawGpuComp, params: *const CompParams, sync: i32) -> i32;
    fn lbm_gpu_comp_collide(level: *mut RawGpuComp, params: *const CompParams) -> i32;
    fn lbm_gpu_comp_flux(level: *mut RawGpuComp, params: *const CompParams) -> i32;
    fn lbm_gpu_comp_energy(level: *mut RawGpuComp, params: *const CompParams) -> i32;
    fn lbm_gpu_comp_swap(level: *mut RawGpuComp) -> i32;
    fn lbm_gpu_comp_parity(level: *const RawGpuComp, out_parity: *mut i32) -> i32;
    fn lbm_gpu_comp_set_parity(level: *mut RawGpuComp, parity: i32) -> i32;
    fn lbm_gpu_comp_set_wall_mask(level: *mut RawGpuComp, host_mask: *const u64) -> i32;
    fn lbm_gpu_comp_set_origin(level: *mut RawGpuComp, host_origin: *const i32) -> i32;
    fn lbm_gpu_comp_step(level: *mut RawGpuComp, params: *const CompParams, steps: u64) -> i32;
    fn lbm_gpu_comp_sync(level: *mut RawGpuComp) -> i32;
    fn lbm_gpu_comp_timer_start(level: *mut RawGpuComp) -> i32;
    fn lbm_gpu_comp_timer_stop(level: *mut RawGpuComp, out_seconds: *mut f64) -> i32;
}

/// The collision of one cell as the collision pass computes it: the post-collision
/// deviations and what the collision reports. `grad` is the velocity gradient
/// `G[a][b] = d u_b / d x_a` and the density gradient, when the cell has them. `x` is the
/// centre of the cell in level-0 cells (`docs/spec/force.md` 2.4), which the body force
/// reads with `LBM_FORCE_FIELD` only.
pub fn collide_cell_at(
    params: &CompParams,
    df: &[f64; Q],
    extras: &CompExtras,
    grad: Option<(&[[f64; 3]; 3], &[f64; 3])>,
    x: &[f64; 3],
) -> Result<([f64; Q], CompCollisionInfo), KernelError> {
    collide_raw(params, df, extras, grad, x.as_ptr())
}

fn collide_raw(
    params: &CompParams,
    df: &[f64; Q],
    extras: &CompExtras,
    grad: Option<(&[[f64; 3]; 3], &[f64; 3])>,
    x: *const f64,
) -> Result<([f64; Q], CompCollisionInfo), KernelError> {
    let mut out = [0.0f64; Q];
    let mut info = CompCollisionInfo::default();
    let (g, r, has) = match grad {
        Some((g, r)) => (g.as_ptr().cast::<f64>(), r.as_ptr(), 1),
        None => (std::ptr::null(), std::ptr::null(), 0),
    };
    // SAFETY: df and out hold 27 values, g 9 and r 3 when has_grad is set, x 3 or is null.
    check(unsafe {
        lbm_cpu_comp_collide_cell(params, df.as_ptr(), extras, g, r, has, x, out.as_mut_ptr(), &mut info)
    })?;
    Ok((out, info))
}

/// The integer path of `docs/spec/compressible.md` 17 one cell at a time, on the CPU: the
/// functions of `lbm/comp_int.h` that the passes use, for the bit comparison with
/// `lbm_comp::int`. Every integer has 60 fractional bits.
pub mod int {
    use super::*;

    /// The macroscopic pass of one cell (`lbm_comp_int_macro`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct IntMacro {
        pub drho: i64,
        pub u: [i64; 3],
        pub drho_f: f64,
        pub u_f: [f64; 3],
        pub theta: f64,
        pub a: f64,
        pub e: i64,
        pub rpow: f64,
        pub range: u32,
        pub reserved: i32,
    }

    /// The fp64 inputs of the collision of one cell (`lbm_comp_int_scalars`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct IntScalars {
        pub theta: f64,
        pub nu: f64,
        pub nu_t: f64,
        pub zeta_a: f64,
        pub sigma: f64,
        pub source: [f64; 3],
        pub trace: f64,
    }

    /// The fp64 scalars of a face for the carried sum (`lbm_comp_int_face`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct IntFace {
        pub a: f64,
        pub c: f64,
        pub u: [f64; 3],
    }

    /// The macroscopic pass of a cell from its stored deviations `df`, total energy `e` and
    /// entropy variable `a`, its centre `x` in level-0 cells (`docs/spec/force.md` 2.4).
    /// `params` must select the integer path.
    pub fn macro_cell_at(
        params: &CompParams,
        df: &[i64; Q],
        e: i64,
        a: f64,
        x: &[f64; 3],
    ) -> Result<IntMacro, KernelError> {
        macro_raw(params, df, e, a, x.as_ptr())
    }

    fn macro_raw(params: &CompParams, df: &[i64; Q], e: i64, a: f64, x: *const f64) -> Result<IntMacro, KernelError> {
        let mut out = IntMacro::default();
        // SAFETY: df holds 27 values, x 3 or is null.
        check(unsafe { lbm_cpu_comp_int_macro_cell(params, df.as_ptr(), e, a, x, &mut out) })?;
        Ok(out)
    }

    /// The collision of a cell whose centre is `x`: the post-collision deviations, the range
    /// bits R3, R4, R5 and the work of the body force in the units of `E`, `KE(U) - KE(W)`
    /// (`docs/spec/force.md` 2.3; 0 without a force, [`ENERGY_NONE`] when not
    /// representable). `grad[3 a + b] = d u_b / d x_a` when the cell has gradients.
    pub fn collide_cell_at(
        params: &CompParams,
        df: &[i64; Q],
        scalars: &IntScalars,
        grad: Option<&[i64; 9]>,
        x: &[f64; 3],
    ) -> Result<([i64; Q], u32, i64), KernelError> {
        collide_raw(params, df, scalars, grad, x.as_ptr())
    }

    fn collide_raw(
        params: &CompParams,
        df: &[i64; Q],
        scalars: &IntScalars,
        grad: Option<&[i64; 9]>,
        x: *const f64,
    ) -> Result<([i64; Q], u32, i64), KernelError> {
        let mut out = [0i64; Q];
        let mut range = 0u32;
        let mut work = 0i64;
        let g = grad.map_or(std::ptr::null(), |g| g.as_ptr());
        // SAFETY: df and out hold 27 values, grad 9 or is null, x 3 or is null.
        check(unsafe {
            lbm_cpu_comp_int_collide_cell(params, df.as_ptr(), scalars, g, x, out.as_mut_ptr(), &mut range, &mut work)
        })?;
        Ok((out, range, work))
    }

    /// One field at the departure point of a cell with the velocity `u` and the gradient
    /// `grad[3 a + b] = d u_b / d x_a` (`None`: first order). `nodes` are its values around the
    /// cell at `(dx + 2) + 5 (dy + 2) + 25 (dz + 2)`; with `clip` the result is limited to the
    /// 2^3 nodes around the point.
    pub fn advect(
        u: &[i64; 3],
        grad: Option<&[i64; 9]>,
        nodes: &[i64; 125],
        clip: bool,
    ) -> Result<i64, KernelError> {
        let mut out = 0i64;
        let g = grad.map_or(std::ptr::null(), |g| g.as_ptr());
        // SAFETY: u holds 3 values, grad 9 or is null, nodes 125.
        check(unsafe { lbm_cpu_comp_int_advect(u.as_ptr(), g, nodes.as_ptr(), i32::from(clip), &mut out) })?;
        Ok(out)
    }

    /// The carried part of the flux through a face normal to `axis`. `post[27 q + o]` and
    /// `a_x[27 q + o]` are the post-collision value of direction `q` and the entropy variable
    /// of the cell at offset `o = (bx + 1) + 3 (by + 1) + 9 (bz + 1)` from the cell the
    /// population leaves. `None` when a scalar cannot be represented.
    pub fn carried(
        params: &CompParams,
        axis: usize,
        face: &IntFace,
        post: &[i64; Q * Q],
        a_x: &[f64; Q * Q],
    ) -> Result<Option<i64>, KernelError> {
        let (mut out, mut ok) = (0i64, 0i32);
        // SAFETY: the tables hold 27 x 27 values.
        check(unsafe {
            lbm_cpu_comp_int_carried(params, axis as i32, face, post.as_ptr(), a_x.as_ptr(), &mut out, &mut ok)
        })?;
        Ok((ok != 0).then_some(out))
    }
}

/// Moving `E` and `A` between two refinement levels (`docs/spec/compressible.md` 13.8), one
/// parent cell at a time, on the CPU: the element functions of `lbm/comp_level.h` that the
/// level kernels use. Children are in octant order `x + 2y + 4z`; `n_child = 8^(L - l - 1)`
/// for a parent on level `l` under the finest level `L`. A cell's energy in units of `2^-60`
/// times the volume of a finest cell is `E * N + r` with `N` its level's sub-units.
pub mod level {
    use super::*;

    /// `8^levels_below`: the sub-units `N` of a level `levels_below` above the finest.
    pub fn energy_subunits(levels_below: u32) -> u32 {
        8u32.pow(levels_below)
    }

    /// `(E, r)` of the parent of eight children: their exact sum ([`ENERGY_NONE`] when a
    /// child has none or `all_fluid` is false).
    pub fn restrict_energy(
        e: &[i64; 8],
        r: &[u32; 8],
        all_fluid: bool,
        n_child: u32,
    ) -> Result<(i64, u32), KernelError> {
        let (mut ep, mut rp) = (0i64, 0u32);
        // SAFETY: arrays of eight, outputs valid.
        check(unsafe {
            lbm_comp_restrict_energy(e.as_ptr(), r.as_ptr(), i32::from(all_fluid), n_child, &mut ep, &mut rp)
        })?;
        Ok((ep, rp))
    }

    /// `A` of the parent: the mass-weighted mean over the fluid children.
    pub fn restrict_entropy(drho: &[f64; 8], a: &[f64; 8], fluid: &[bool; 8]) -> Result<f64, KernelError> {
        let f = fluid.map(u8::from);
        let mut out = 0.0;
        // SAFETY: arrays of eight, output valid.
        check(unsafe { lbm_comp_restrict_entropy(drho.as_ptr(), a.as_ptr(), f.as_ptr(), &mut out) })?;
        Ok(out)
    }

    /// Limited slope of `E` along one axis for prolongation.
    pub fn energy_slope(e_minus: i64, e_0: i64, e_plus: i64) -> i64 {
        let mut out = 0i64;
        // SAFETY: output valid.
        check(unsafe { lbm_comp_energy_slope(e_minus, e_0, e_plus, &mut out) })
            .expect("lbm_comp_energy_slope has no failing input");
        out
    }

    /// `(E, r)` of the eight children of a parent, with the slopes of the three axes.
    pub fn prolong_energy(
        e_p: i64,
        r_p: u32,
        slope: &[i64; 3],
        n_child: u32,
    ) -> Result<([i64; 8], [u32; 8]), KernelError> {
        let (mut e, mut r) = ([0i64; 8], [0u32; 8]);
        // SAFETY: arrays of three and eight.
        check(unsafe {
            lbm_comp_prolong_energy(e_p, r_p, slope.as_ptr(), n_child, e.as_mut_ptr(), r.as_mut_ptr())
        })?;
        Ok((e, r))
    }

    /// Flux correction of a coarse interface cell: `E += a_coarse - a_fine / 8`, exactly.
    pub fn reflux_energy(
        e: &mut i64,
        r: &mut u32,
        a_coarse: i64,
        a_fine: i64,
        n_child: u32,
    ) -> Result<(), KernelError> {
        // SAFETY: valid references.
        check(unsafe { lbm_comp_reflux_energy(e, r, a_coarse, a_fine, n_child) })
    }

    /// Defect source `S` of a cell from its gradients (spec 15.1, `comp_defect_source`).
    pub fn defect_source(params: &CompParams, state: &CompCellState) -> Result<[f64; 3], KernelError> {
        let raw = RawCellState { state: *state, x: [0.0; 3], nt: 0.0 };
        let mut out = [0.0; 3];
        // SAFETY: valid references, out holds 3.
        check(unsafe { lbm_comp_defect_source(params, &raw, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Stored distribution of the cell whose centre is `x` in level-0 cells (spec 15.1,
    /// `comp_rebuild_cell`; `docs/spec/force.md` 2.4): about `w = unkick(u)` there.
    pub fn rebuild_cell_at(
        params: &CompParams,
        state: &CompCellState,
        x: &[f64; 3],
        source: &[f64; 3],
    ) -> Result<[f64; Q], KernelError> {
        rebuild_cell_sa(params, state, x, 0.0, source)
    }

    /// [`rebuild_cell_at`] of a cell whose `nu~` of the Spalart-Allmaras model is `nt` in the
    /// lattice units of the level (read only with `CompParams::sa`, whose eddy viscosity then
    /// takes the place of WALE in the rates of the first collision,
    /// `docs/spec/turbulence.md` 9.5). With the k-omega SST model `nt` is the eddy viscosity
    /// itself (14.8).
    pub fn rebuild_cell_sa(
        params: &CompParams,
        state: &CompCellState,
        x: &[f64; 3],
        nt: f64,
        source: &[f64; 3],
    ) -> Result<[f64; Q], KernelError> {
        let raw = RawCellState { state: *state, x: *x, nt };
        let mut out = [0.0; Q];
        // SAFETY: valid references, source holds 3 and out 27.
        check(unsafe { lbm_comp_rebuild_cell(params, &raw, source.as_ptr(), out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Temperature ratio of the macroscopic pass's rule from the stored velocity `w`
    /// (spec 6.4, `comp_theta_of`; `docs/spec/force.md` 2.3).
    pub fn theta_of(params: &CompParams, rho: f64, w: &[f64; 3], e: i64, a: f64) -> Result<f64, KernelError> {
        let mut out = 0.0;
        // SAFETY: w holds 3, out valid.
        check(unsafe { lbm_comp_theta_of(params, rho, w.as_ptr(), e, a, &mut out) })?;
        Ok(out)
    }

    /// `h = KE(rho, pend(w)) - KE(rho, w)` of a stored distribution at `x` in the units of
    /// `E` (`docs/spec/force.md` 2.3, `comp_level_debt_of`); [`ENERGY_NONE`] when not
    /// representable, 0 without a previous force.
    pub fn level_debt(params: &CompParams, f: &[f64; Q], x: &[f64; 3]) -> Result<i64, KernelError> {
        let mut out = 0i64;
        // SAFETY: f holds 27 values, x 3, out valid.
        check(unsafe { lbm_comp_level_debt(params, f.as_ptr(), x.as_ptr(), &mut out) })?;
        Ok(out)
    }

    /// Ghost cell from the coarse stencil (spec 15.3, `comp_prolong_cell`); `coarse` carries
    /// the coarse level's force at the same time (`docs/spec/force.md` 4).
    pub fn prolong_cell(
        fine: &CompParams,
        coarse: &CompParams,
        input: &CompProlongIn,
    ) -> Result<CompProlongOut, KernelError> {
        let mut out = CompProlongOut::default();
        // SAFETY: valid references.
        check(unsafe { lbm_comp_prolong_cell(fine, coarse, input, &mut out) })?;
        Ok(out)
    }

    /// Covered cell from its children (spec 15.4, `comp_restrict_cell`).
    pub fn restrict_cell(
        fine: &CompParams,
        coarse: &CompParams,
        input: &CompRestrictIn,
    ) -> Result<CompRestrictOut, KernelError> {
        let mut out = CompRestrictOut::default();
        // SAFETY: valid references.
        check(unsafe { lbm_comp_restrict_cell(fine, coarse, input, &mut out) })?;
        Ok(out)
    }

    /// Mass and momentum correction of a coarse cell (spec 15.5, `comp_reflux_cell`).
    pub fn reflux_cell(input: &CompRefluxIn) -> Result<[f64; Q], KernelError> {
        let mut out = [0.0; Q];
        // SAFETY: valid reference, out holds 27.
        check(unsafe { lbm_comp_reflux_cell(input, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// The same element functions on a CUDA device, one thread per record (for the bit
    /// comparison with the CPU).
    pub mod gpu {
        use super::*;

        const OP_REBUILD: i32 = 0;
        const OP_PROLONG: i32 = 1;
        const OP_RESTRICT: i32 = 2;
        const OP_REFLUX: i32 = 3;

        fn run<I, O: Clone>(
            device: i32,
            op: i32,
            p0: Option<&CompParams>,
            p1: Option<&CompParams>,
            input: &[I],
            zero: O,
        ) -> Result<Vec<O>, KernelError> {
            let mut out = vec![zero; input.len()];
            let ptr = |p: Option<&CompParams>| p.map_or(std::ptr::null(), |p| p as *const CompParams);
            // SAFETY: `input` and `out` hold `len` records of the sizes the op reads and writes.
            check(unsafe {
                lbm_gpu_comp_level_cells(
                    device,
                    op,
                    ptr(p0),
                    ptr(p1),
                    input.len() as u64,
                    input.as_ptr().cast(),
                    out.as_mut_ptr().cast(),
                )
            })?;
            Ok(out)
        }

        /// The distribution of a rebuilt cell and the source it used.
        pub type RebuiltCell = ([f64; Q], [f64; 3]);

        /// `comp_defect_source` then `comp_rebuild_cell` of cells whose centres are `x`: per
        /// cell the distribution and the source it used.
        pub fn rebuild_cells_at(
            device: i32,
            params: &CompParams,
            states: &[CompCellState],
            x: &[[f64; 3]],
        ) -> Result<Vec<RebuiltCell>, KernelError> {
            rebuild_cells_sa(device, params, states, x, &vec![0.0; states.len()])
        }

        /// [`rebuild_cells_at`] of cells whose `nu~` of the Spalart-Allmaras model is `nt`
        /// (lattice units of the level; [`super::rebuild_cell_sa`]).
        pub fn rebuild_cells_sa(
            device: i32,
            params: &CompParams,
            states: &[CompCellState],
            x: &[[f64; 3]],
            nt: &[f64],
        ) -> Result<Vec<RebuiltCell>, KernelError> {
            if x.len() != states.len() || nt.len() != states.len() {
                return Err(KernelError::invalid("rebuild_cells_sa: one centre and one nu~ per state"));
            }
            let input: Vec<RawCellState> = states
                .iter()
                .zip(x)
                .zip(nt)
                .map(|((s, x), nt)| RawCellState { state: *s, x: *x, nt: *nt })
                .collect();
            let raw = run(device, OP_REBUILD, Some(params), None, &input, [0.0f64; 30])?;
            Ok(raw
                .iter()
                .map(|r| {
                    let mut f = [0.0; Q];
                    f.copy_from_slice(&r[..Q]);
                    (f, [r[27], r[28], r[29]])
                })
                .collect())
        }

        pub fn prolong_cells(
            device: i32,
            fine: &CompParams,
            coarse: &CompParams,
            input: &[CompProlongIn],
        ) -> Result<Vec<CompProlongOut>, KernelError> {
            run(device, OP_PROLONG, Some(fine), Some(coarse), input, CompProlongOut::default())
        }

        pub fn restrict_cells(
            device: i32,
            fine: &CompParams,
            coarse: &CompParams,
            input: &[CompRestrictIn],
        ) -> Result<Vec<CompRestrictOut>, KernelError> {
            run(device, OP_RESTRICT, Some(fine), Some(coarse), input, CompRestrictOut::default())
        }

        pub fn reflux_cells(device: i32, input: &[CompRefluxIn]) -> Result<Vec<[f64; Q]>, KernelError> {
            run(device, OP_REFLUX, None, None, input, [0.0f64; Q])
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Macro { sync: bool },
    Collide,
    Flux,
    Energy,
}

/// The buffers of one compressible level in host memory.
#[derive(Clone, Debug)]
pub struct CompLevel {
    n_patches: usize,
    storage: Storage,
    layout: CompLayout,
    /// F buffers of raw 8-byte slots; `f[src]` is `F_src`. In the AA pattern `f[1]` is empty
    /// and `src` is 0.
    f: [Vec<u64>; 2],
    src: usize,
    /// AA: the next step is odd (the buffer holds the odd layout).
    odd: bool,
    wall_mask: Option<Vec<u64>>,
    /// Patch origins `[P][3]` for `LBM_FORCE_FIELD` (`lbm_comp_view::origin`), if any.
    origin: Option<Vec<i32>>,
    /// `nu~` `[P][64]` and the wall distance `[P][64]` of the Spalart-Allmaras model
    /// (`lbm_comp_view::nt` and `dist`), if any.
    sa: Option<(Vec<f64>, Vec<f32>)>,
    /// `omega` and `S F2` of the k-omega SST model and their copies of the step, `[P][2][64]`
    /// each (`lbm_comp_view::sst` and `mt`), if any.
    sst: Option<(Vec<f64>, Vec<f64>)>,
    m: Vec<f64>,
    a: Vec<f64>,
    e: Vec<i64>,
    /// Total-energy fluxes through the +x, +y, +z faces, `[P][3][64]`.
    flux: Vec<i64>,
    nbr: Vec<NbrIx>,
    /// The neighbour table and the last parameters passed the checks of the C side.
    checked: Option<CompParams>,
    /// The range record of the integer path (spec 17.8): the passes of every thread OR their
    /// bits into this word.
    range: Box<u32>,
}

impl CompLevel {
    /// A level of `n_patches` patches with zero deviations, `A = 1`, no total energy, no wall
    /// mask and no neighbour table (all -1): fill it before stepping.
    pub fn new(n_patches: usize, storage: Storage, layout: CompLayout) -> Result<Self, KernelError> {
        if n_patches == 0 || n_patches > LBM_NBR_MAX as usize {
            return Err(KernelError::invalid(format!("CompLevel: {n_patches} patches")));
        }
        if let Storage::Fx64 { frac } = storage
            && !(1..=63).contains(&frac)
        {
            return Err(KernelError::invalid(format!("CompLevel: frac {frac}")));
        }
        let cells = n_patches * PATCH_CELLS;
        let second = match layout {
            CompLayout::TwoBuffers => vec![0; cells * Q],
            CompLayout::Aa => Vec::new(),
        };
        Ok(CompLevel {
            n_patches,
            storage,
            layout,
            f: [vec![0; cells * Q], second],
            src: 0,
            odd: false,
            wall_mask: None,
            origin: None,
            sa: None,
            sst: None,
            m: vec![0.0; cells * COMP_M],
            a: vec![1.0; cells],
            e: vec![ENERGY_NONE; cells],
            flux: vec![0; cells * 3],
            nbr: vec![-1; n_patches * NBR],
            checked: None,
            range: Box::new(0),
        })
    }

    /// A periodic box of `np` patches with the neighbour table filled, and the box that maps
    /// cell positions to `(patch, cell)` ([`UniformBox::locate`]).
    pub fn periodic_box(
        np: [usize; 3],
        storage: Storage,
        layout: CompLayout,
        morton: bool,
    ) -> Result<(Self, UniformBox), KernelError> {
        let ub = UniformBox::new(np, [AxisBc::Periodic; 3], morton)?;
        let host = ub.build(Storage::Fp64, Vec::new())?;
        let mut level = CompLevel::new(ub.n_patches(), storage, layout)?;
        level.nbr.copy_from_slice(host.nbr());
        Ok((level, ub))
    }

    pub fn n_patches(&self) -> usize {
        self.n_patches
    }

    pub fn storage(&self) -> Storage {
        self.storage
    }

    pub fn layout(&self) -> CompLayout {
        self.layout
    }

    /// AA pattern: the next step is odd. Always false with two buffers.
    pub fn odd(&self) -> bool {
        self.odd
    }

    /// Sets the parity of the next AA step, after the F buffer was filled with the layout of
    /// that parity.
    pub fn set_odd(&mut self, odd: bool) -> Result<(), KernelError> {
        if odd && self.layout != CompLayout::Aa {
            return Err(KernelError::invalid("CompLevel: two-buffer levels have no odd steps"));
        }
        self.odd = odd;
        Ok(())
    }

    /// The wall mask `[P]` (bit `c` of entry `p`: the wall stage takes cell `c` of patch
    /// `p`), if any.
    pub fn wall_mask(&self) -> Option<&[u64]> {
        self.wall_mask.as_deref()
    }

    /// Sets or removes the wall mask; it must have one entry per patch.
    pub fn set_wall_mask(&mut self, mask: Option<Vec<u64>>) -> Result<(), KernelError> {
        if let Some(m) = &mask
            && m.len() != self.n_patches
        {
            return Err(KernelError::invalid(format!(
                "CompLevel: wall mask of {} entries for {} patches",
                m.len(),
                self.n_patches
            )));
        }
        self.wall_mask = mask;
        Ok(())
    }

    /// The patch origins `[P][3]`, if any.
    pub fn origin(&self) -> Option<&[i32]> {
        self.origin.as_deref()
    }

    /// Sets or removes the patch origins (`docs/spec/force.md` 2.4): entry `3 p + a` is the
    /// coordinate of patch `p` along axis `a` in patches of the level, in the frame of the
    /// body force (F-D2); the cell centres are `force::centre`. A force with
    /// `LBM_FORCE_FIELD` needs them. Three entries per patch.
    pub fn set_origin(&mut self, origin: Option<Vec<i32>>) -> Result<(), KernelError> {
        if let Some(o) = &origin
            && o.len() != 3 * self.n_patches
        {
            return Err(KernelError::invalid(format!(
                "CompLevel: {} origin entries for {} patches",
                o.len(),
                self.n_patches
            )));
        }
        self.origin = origin;
        Ok(())
    }

    /// Sets or removes the fields of the Spalart-Allmaras model (`docs/spec/turbulence.md`
    /// 9.1): `nu~` of every cell in lattice units of level 0 (`CompParams::sa_scale`) and the
    /// wall distance of every cell centre in cells of the level, `[P][64]` each. A step with
    /// `CompParams::sa` needs them.
    pub fn set_sa(&mut self, fields: Option<(Vec<f64>, Vec<f32>)>) -> Result<(), KernelError> {
        if let Some((nt, dist)) = &fields
            && (nt.len() != self.n_patches * PATCH_CELLS || dist.len() != nt.len())
        {
            return Err(KernelError::invalid(format!(
                "CompLevel: {} values of nu~ and {} wall distances for {} patches",
                nt.len(),
                dist.len(),
                self.n_patches
            )));
        }
        self.sa = fields;
        Ok(())
    }

    /// `nu~` of the Spalart-Allmaras model, `[P][64]`, if any.
    pub fn nu_tilde(&self) -> Option<&[f64]> {
        self.sa.as_ref().map(|(nt, _)| nt.as_slice())
    }

    pub fn nu_tilde_mut(&mut self) -> Option<&mut [f64]> {
        self.sa.as_mut().map(|(nt, _)| nt.as_mut_slice())
    }

    /// The wall distances of the Spalart-Allmaras model, `[P][64]`, if any.
    pub fn wall_distance(&self) -> Option<&[f32]> {
        self.sa.as_ref().map(|(_, d)| d.as_slice())
    }

    /// Sets or removes the fields of the k-omega SST model (`docs/spec/turbulence.md` 14.8):
    /// `omega` (row [`SST_OMEGA`]) and `S F2` (row [`SST_SF`]) of every cell, `[P][2][64]`, in
    /// the lattice units of level 0 (a rate of the level is the stored one over
    /// `CompParams::sa_scale`). `k` is the field `nu~` of [`CompLevel::set_sa`]: a step with
    /// [`SA_SST`] needs both, and the wall distances.
    pub fn set_sst(&mut self, fields: Option<Vec<f64>>) -> Result<(), KernelError> {
        if let Some(f) = &fields
            && f.len() != self.n_patches * 2 * PATCH_CELLS
        {
            return Err(KernelError::invalid(format!(
                "CompLevel: {} values of omega and S F2 for {} patches",
                f.len(),
                self.n_patches
            )));
        }
        self.sst = fields.map(|f| {
            let copies = vec![0.0; f.len()];
            (f, copies)
        });
        Ok(())
    }

    /// `omega` and `S F2` of the k-omega SST model, `[P][2][64]`, if any.
    pub fn sst_fields(&self) -> Option<&[f64]> {
        self.sst.as_ref().map(|(f, _)| f.as_slice())
    }

    pub fn sst_fields_mut(&mut self) -> Option<&mut [f64]> {
        self.sst.as_mut().map(|(f, _)| f.as_mut_slice())
    }

    /// What the last macroscopic pass wrote with the SST model, `[P][2][64]`: `omega` (row
    /// [`MT_OMEGA`]) and the eddy viscosity of the step (row [`MT_NUT`], the level's over
    /// `CompParams::sa_scale`).
    pub fn sst_copies(&self) -> Option<&[f64]> {
        self.sst.as_ref().map(|(_, c)| c.as_slice())
    }

    /// The cell at offset `d` (each component in -4..=4) from `cell` of `patch`.
    fn offset_cell(&self, patch: usize, cell: usize, d: [i32; 3]) -> (usize, usize) {
        let xyz = cell_coords(cell);
        let mut slot = [0i32; 3];
        let mut local = [0usize; 3];
        for k in 0..3 {
            let x = xyz[k] as i32 + d[k];
            slot[k] = x.div_euclid(4);
            local[k] = x.rem_euclid(4) as usize;
        }
        let n = self.nbr[patch * NBR + nbr_index(slot[0], slot[1], slot[2])];
        assert!(n >= 0, "CompLevel: neighbour of patch {patch} missing");
        (n as usize, cell_index(local[0], local[1], local[2]))
    }

    /// Slot of `F_src` that holds the pre-collision value of direction `q` of a cell in the
    /// next step (`lbm_comp_layout`).
    pub fn pre_slot(&self, patch: usize, cell: usize, q: usize) -> usize {
        if self.odd {
            let c = C[q];
            let (ps, cs) = self.offset_cell(patch, cell, [-c[0], -c[1], -c[2]]);
            f_index(ps, Q - 1 - q, cs)
        } else {
            f_index(patch, q, cell)
        }
    }

    /// Slot of `F_dst` that receives the post-collision value of direction `q` of a cell in
    /// the next step (`lbm_comp_layout`).
    pub fn post_slot(&self, patch: usize, cell: usize, q: usize) -> usize {
        if self.layout == CompLayout::Aa && !self.odd {
            f_index(patch, Q - 1 - q, cell)
        } else {
            let (pt, ct) = self.offset_cell(patch, cell, C[q]);
            f_index(pt, q, ct)
        }
    }
    pub fn nbr(&self) -> &[NbrIx] {
        &self.nbr
    }

    /// The neighbour table, `[P][27]`; every entry must name a patch in this step.
    pub fn nbr_mut(&mut self) -> &mut [NbrIx] {
        self.checked = None;
        &mut self.nbr
    }

    /// Raw slots of `F_src` (the one buffer in the AA pattern, in the layout of the parity).
    pub fn f_src_bits(&self) -> &[u64] {
        &self.f[self.src]
    }

    /// Mutable raw slots of `F_src`.
    pub fn f_src_bits_mut(&mut self) -> &mut [u64] {
        &mut self.f[self.src]
    }

    /// Raw slots of `F_dst` (the same buffer as `F_src` in the AA pattern).
    pub fn f_dst_bits(&self) -> &[u64] {
        match self.layout {
            CompLayout::TwoBuffers => &self.f[1 - self.src],
            CompLayout::Aa => &self.f[0],
        }
    }

    /// Mutable raw slots of `F_dst`, for the wall stage.
    pub fn f_dst_bits_mut(&mut self) -> &mut [u64] {
        match self.layout {
            CompLayout::TwoBuffers => &mut self.f[1 - self.src],
            CompLayout::Aa => &mut self.f[0],
        }
    }

    /// The 27 deviations of a cell that the next step reads, decoded.
    pub fn df(&self, patch: usize, cell: usize) -> [f64; Q] {
        let f = &self.f[self.src];
        let bits: [u64; Q] = std::array::from_fn(|q| f[self.pre_slot(patch, cell, q)]);
        let mut out = [0.0f64; Q];
        cell::decode(self.storage, &bits, &mut out).expect("storage checked at construction");
        out
    }

    /// Writes the 27 deviations of a cell that the next step reads, encoded.
    pub fn set_df(&mut self, patch: usize, cell: usize, df: &[f64; Q]) {
        let mut bits = [0u64; Q];
        cell::encode(self.storage, df, &mut bits).expect("storage checked at construction");
        for (q, b) in bits.into_iter().enumerate() {
            let at = self.pre_slot(patch, cell, q);
            self.f[self.src][at] = b;
        }
    }

    /// `[P][6][64]`: `drho, ux, uy, uz, theta, A` of the last macroscopic pass.
    pub fn m(&self) -> &[f64] {
        &self.m
    }

    /// Mutable M, for the wall stage.
    pub fn m_mut(&mut self) -> &mut [f64] {
        &mut self.m
    }

    /// The six stored values of a cell.
    pub fn macro_at(&self, patch: usize, cell: usize) -> [f64; COMP_M] {
        std::array::from_fn(|k| self.m[(patch * COMP_M + k) * PATCH_CELLS + cell])
    }

    /// Entropy variables `[P][64]`.
    pub fn a(&self) -> &[f64] {
        &self.a
    }

    pub fn a_mut(&mut self) -> &mut [f64] {
        &mut self.a
    }

    /// Total energies `[P][64]` in units of `2^-60` ([`ENERGY_NONE`] where there is none).
    pub fn e(&self) -> &[i64] {
        &self.e
    }

    pub fn e_mut(&mut self) -> &mut [i64] {
        &mut self.e
    }

    /// Face fluxes of the last flux pass, `[P][3][64]`: entry `(p * 3 + axis) * 64 + c` is
    /// the flux through the +axis face of cell `c` of patch `p` ([`FLUX_NONE`]: not
    /// representable).
    pub fn flux(&self) -> &[i64] {
        &self.flux
    }

    /// Mutable face fluxes, for the wall stage.
    pub fn flux_mut(&mut self) -> &mut [i64] {
        &mut self.flux
    }

    /// Ends a step: exchanges the roles of the two F buffers, or flips the AA parity.
    pub fn swap(&mut self) {
        match self.layout {
            CompLayout::TwoBuffers => self.src = 1 - self.src,
            CompLayout::Aa => self.odd = !self.odd,
        }
    }

    fn view(&mut self) -> CompView {
        let (f_src, f_dst, layout) = match self.layout {
            CompLayout::TwoBuffers => {
                let (a, b) = self.f.split_at_mut(1);
                let (src, dst) = if self.src == 0 {
                    (&a[0], &mut b[0])
                } else {
                    (&b[0], &mut a[0])
                };
                (src.as_ptr().cast(), dst.as_mut_ptr().cast(), LAYOUT_TWO)
            }
            CompLayout::Aa => {
                let ptr: *mut c_void = self.f[0].as_mut_ptr().cast();
                let layout = if self.odd { LAYOUT_AA_ODD } else { LAYOUT_AA_EVEN };
                (ptr.cast_const(), ptr, layout)
            }
        };
        CompView {
            f_src,
            f_dst,
            m: self.m.as_mut_ptr(),
            a: self.a.as_mut_ptr(),
            e: self.e.as_mut_ptr(),
            flux: self.flux.as_mut_ptr(),
            nbr: self.nbr.as_ptr(),
            wall_mask: self.wall_mask.as_ref().map_or(std::ptr::null(), |m| m.as_ptr()),
            n_patches: self.n_patches as u64,
            layout,
            reserved: 0,
            range: &mut *self.range,
            origin: self.origin.as_ref().map_or(std::ptr::null(), |o| o.as_ptr()),
            nt: self.sa.as_mut().map_or(std::ptr::null_mut(), |(nt, _)| nt.as_mut_ptr()),
            dist: self.sa.as_ref().map_or(std::ptr::null(), |(_, d)| d.as_ptr()),
            sst: self.sst.as_mut().map_or(std::ptr::null_mut(), |(f, _)| f.as_mut_ptr()),
            mt: self.sst.as_mut().map_or(std::ptr::null_mut(), |(_, c)| c.as_mut_ptr()),
        }
    }

    /// The view of the buffers for a pass with `params`, after the checks of the C side
    /// (also for the stages of `comp_open`).
    pub(crate) fn checked_view(&mut self, params: &CompParams) -> Result<CompView, KernelError> {
        // the integer path runs on Fx64 slots with 60 fractional bits
        let same = if params.int_arithmetic() {
            self.storage == Storage::Fx64 { frac: INT_BITS as u8 } && params.frac == INT_BITS
        } else {
            params.storage == self.storage.code() && params.frac == self.storage.frac()
        };
        if !same {
            return Err(KernelError::invalid(
                "CompLevel: the parameters name another storage than the level's",
            ));
        }
        let view = self.view();
        if self.checked != Some(*params) {
            // SAFETY: the view's buffers have the sizes of n_patches patches.
            check(unsafe { lbm_cpu_comp_check(&view, params) })?;
            self.checked = Some(*params);
        }
        Ok(view)
    }

    fn run(&mut self, params: &CompParams, threads: usize, pass: Pass) -> Result<(), KernelError> {
        let view = SharedView(self.checked_view(params)?);
        let n = self.n_patches;
        let threads = threads.clamp(1, n);
        let call = |v: SharedView, begin: usize, end: usize| -> i32 {
            let (b, e) = (begin as u64, end as u64);
            // SAFETY: the table was checked; ranges of different threads are disjoint and
            // every pass writes only what belongs to its range (see SharedView).
            unsafe {
                match pass {
                    Pass::Macro { sync } => lbm_cpu_comp_macro(&v.0, params, b, e, i32::from(sync)),
                    Pass::Collide => lbm_cpu_comp_collide(&v.0, params, b, e),
                    Pass::Flux => lbm_cpu_comp_flux(&v.0, params, b, e),
                    Pass::Energy => lbm_cpu_comp_energy(&v.0, params, b, e),
                }
            }
        };
        if threads == 1 {
            return check(call(view, 0, n));
        }
        let chunk = n.div_ceil(threads);
        let results: Vec<Result<(), KernelError>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let (begin, end) = ((t * chunk).min(n), ((t + 1) * chunk).min(n));
                    s.spawn(move || check(call(view, begin, end)))
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("CompLevel thread")).collect()
        });
        results.into_iter().collect()
    }

    /// The macroscopic pass; `sync` also writes the synchronised `A` and `E`, as the first
    /// part of a step does. Without it only M changes (to read the state between steps).
    pub fn macro_pass(
        &mut self,
        params: &CompParams,
        threads: usize,
        sync: bool,
    ) -> Result<(), KernelError> {
        self.run(params, threads, Pass::Macro { sync })
    }

    /// The collision pass (after a macroscopic pass with `sync`).
    pub fn collide_pass(&mut self, params: &CompParams, threads: usize) -> Result<(), KernelError> {
        self.run(params, threads, Pass::Collide)
    }

    /// The flux pass (after the collision pass): the face fluxes of every cell.
    pub fn flux_pass(&mut self, params: &CompParams, threads: usize) -> Result<(), KernelError> {
        self.run(params, threads, Pass::Flux)
    }

    /// The energy pass (after the flux pass, before the swap).
    pub fn energy_pass(&mut self, params: &CompParams, threads: usize) -> Result<(), KernelError> {
        self.run(params, threads, Pass::Energy)
    }

    /// The range record of the integer path (spec 17.8): the bits the passes set since the
    /// last clear (`crate::ffi::LBM_RANGE_*` and [`RANGE_THERMAL`]).
    pub fn range_record(&self) -> u32 {
        *self.range
    }

    /// Clears the range record.
    pub fn clear_range_record(&mut self) {
        *self.range = 0;
    }

    /// One step on `threads` threads. The result does not depend on the number of threads.
    pub fn step(&mut self, params: &CompParams, threads: usize) -> Result<(), KernelError> {
        self.macro_pass(params, threads, true)?;
        self.collide_pass(params, threads)?;
        self.flux_pass(params, threads)?;
        self.energy_pass(params, threads)?;
        self.swap();
        Ok(())
    }
}

/// The buffers and passes of a compressible level on a CUDA device.
pub struct GpuCompLevel {
    raw: NonNull<RawGpuComp>,
    n_patches: usize,
    layout: CompLayout,
}

// SAFETY: the handle owns device memory and a stream; calls on one handle are serialised by
// `&mut self`.
unsafe impl Send for GpuCompLevel {}

impl GpuCompLevel {
    /// A level of `n_patches` patches on `device`: zero F, M and A, no total energy, no
    /// neighbour table, no wall mask.
    pub fn new(device: i32, n_patches: usize, layout: CompLayout) -> Result<Self, KernelError> {
        let mut raw = std::ptr::null_mut();
        let aa = i32::from(layout == CompLayout::Aa);
        // SAFETY: raw receives a handle on success.
        check(unsafe { lbm_gpu_comp_create(device, n_patches as u64, aa, &mut raw) })?;
        Ok(GpuCompLevel {
            raw: NonNull::new(raw).expect("lbm_gpu_comp_create returned a null handle"),
            n_patches,
            layout,
        })
    }

    pub fn layout(&self) -> CompLayout {
        self.layout
    }

    /// The device handle, for the stages of `comp_open`.
    pub(crate) fn raw(&self) -> *mut RawGpuComp {
        self.raw.as_ptr()
    }

    /// Sets or removes the wall mask (`[P]`).
    pub fn set_wall_mask(&mut self, mask: Option<&[u64]>) -> Result<(), KernelError> {
        let ptr = match mask {
            Some(m) if m.len() != self.n_patches => {
                return Err(KernelError::invalid(format!(
                    "GpuCompLevel: wall mask of {} entries for {} patches",
                    m.len(),
                    self.n_patches
                )));
            }
            Some(m) => m.as_ptr(),
            None => std::ptr::null(),
        };
        // SAFETY: live handle; the mask holds n_patches entries.
        check(unsafe { lbm_gpu_comp_set_wall_mask(self.raw.as_ptr(), ptr) })
    }

    /// Sets or removes the patch origins (`[P][3]`, see [`CompLevel::set_origin`]).
    pub fn set_origin(&mut self, origin: Option<&[i32]>) -> Result<(), KernelError> {
        let ptr = match origin {
            Some(o) if o.len() != 3 * self.n_patches => {
                return Err(KernelError::invalid(format!(
                    "GpuCompLevel: {} origin entries for {} patches",
                    o.len(),
                    self.n_patches
                )));
            }
            Some(o) => o.as_ptr(),
            None => std::ptr::null(),
        };
        // SAFETY: live handle; the origins hold 3 n_patches entries.
        check(unsafe { lbm_gpu_comp_set_origin(self.raw.as_ptr(), ptr) })
    }

    pub fn n_patches(&self) -> usize {
        self.n_patches
    }

    /// Device memory held by the level.
    pub fn bytes(&self) -> Result<u64, KernelError> {
        let mut out = 0u64;
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_bytes(self.raw.as_ptr(), &mut out) })?;
        Ok(out)
    }

    fn same_size(&self, level: &CompLevel) -> Result<(), KernelError> {
        if level.n_patches != self.n_patches || level.layout != self.layout {
            return Err(KernelError::invalid(format!(
                "GpuCompLevel: {} patches ({:?}) on the device, {} ({:?}) on the host",
                self.n_patches, self.layout, level.n_patches, level.layout
            )));
        }
        Ok(())
    }

    /// Copies `F_src`, M, A, E, the fluxes, the neighbour table, the wall mask and the AA parity of a
    /// host level to the device.
    pub fn upload_from(&mut self, level: &CompLevel) -> Result<(), KernelError> {
        self.same_size(level)?;
        self.set_wall_mask(level.wall_mask())?;
        self.set_origin(level.origin())?;
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_set_parity(self.raw.as_ptr(), i32::from(level.odd)) })?;
        check_nbr(&level.nbr, 0, level.n_patches)?;
        let n = self.n_patches as u64;
        let parts: [(i32, *const c_void); 6] = [
            (BUF_F, level.f[level.src].as_ptr().cast()),
            (BUF_M, level.m.as_ptr().cast()),
            (BUF_A, level.a.as_ptr().cast()),
            (BUF_E, level.e.as_ptr().cast()),
            (BUF_FLUX, level.flux.as_ptr().cast()),
            (BUF_NBR, level.nbr.as_ptr().cast()),
        ];
        for (buf, ptr) in parts {
            // SAFETY: every host buffer holds n patches of the buffer's element size.
            check(unsafe { lbm_gpu_comp_upload(self.raw.as_ptr(), buf, 0, n, ptr) })?;
        }
        if let Some((nt, dist)) = &level.sa {
            // SAFETY: as above; the device level makes the two buffers at their first upload.
            check(unsafe { lbm_gpu_comp_upload(self.raw.as_ptr(), BUF_NT, 0, n, nt.as_ptr().cast()) })?;
            check(unsafe { lbm_gpu_comp_upload(self.raw.as_ptr(), BUF_DIST, 0, n, dist.as_ptr().cast()) })?;
        }
        if let Some((fields, copies)) = &level.sst {
            // SAFETY: as above; the first upload of the fields makes both buffers.
            check(unsafe { lbm_gpu_comp_upload(self.raw.as_ptr(), BUF_SST, 0, n, fields.as_ptr().cast()) })?;
            check(unsafe { lbm_gpu_comp_upload(self.raw.as_ptr(), BUF_MT, 0, n, copies.as_ptr().cast()) })?;
        }
        Ok(())
    }

    /// Copies `F_src`, M, A, E, the fluxes and the AA parity of the device into a host level (its
    /// `F_src`).
    pub fn download_into(&mut self, level: &mut CompLevel) -> Result<(), KernelError> {
        self.same_size(level)?;
        let mut parity = 0i32;
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_parity(self.raw.as_ptr(), &mut parity) })?;
        level.odd = parity != 0;
        let n = self.n_patches as u64;
        let src = level.src;
        let parts: [(i32, *mut c_void); 5] = [
            (BUF_F, level.f[src].as_mut_ptr().cast()),
            (BUF_M, level.m.as_mut_ptr().cast()),
            (BUF_A, level.a.as_mut_ptr().cast()),
            (BUF_E, level.e.as_mut_ptr().cast()),
            (BUF_FLUX, level.flux.as_mut_ptr().cast()),
        ];
        for (buf, ptr) in parts {
            // SAFETY: every host buffer holds n patches of the buffer's element size.
            check(unsafe { lbm_gpu_comp_download(self.raw.as_ptr(), buf, 0, n, ptr) })?;
        }
        if let Some((nt, _)) = &mut level.sa {
            // SAFETY: as above (the level was uploaded from a host level with these fields).
            check(unsafe { lbm_gpu_comp_download(self.raw.as_ptr(), BUF_NT, 0, n, nt.as_mut_ptr().cast()) })?;
        }
        if let Some((fields, copies)) = &mut level.sst {
            // SAFETY: as above.
            check(unsafe { lbm_gpu_comp_download(self.raw.as_ptr(), BUF_SST, 0, n, fields.as_mut_ptr().cast()) })?;
            check(unsafe { lbm_gpu_comp_download(self.raw.as_ptr(), BUF_MT, 0, n, copies.as_mut_ptr().cast()) })?;
        }
        Ok(())
    }

    /// The macroscopic pass on all patches (queued).
    pub fn macro_pass(&mut self, params: &CompParams, sync: bool) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_macro(self.raw.as_ptr(), params, i32::from(sync)) })
    }

    /// The collision pass on all patches (queued).
    pub fn collide_pass(&mut self, params: &CompParams) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_collide(self.raw.as_ptr(), params) })
    }

    /// The flux pass on all patches (queued).
    pub fn flux_pass(&mut self, params: &CompParams) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_flux(self.raw.as_ptr(), params) })
    }

    /// The energy pass on all patches (queued).
    pub fn energy_pass(&mut self, params: &CompParams) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_energy(self.raw.as_ptr(), params) })
    }

    /// Ends a step: exchanges the F buffers, or flips the AA parity.
    pub fn swap(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_swap(self.raw.as_ptr()) })
    }

    /// `steps` steps (queued).
    pub fn step(&mut self, params: &CompParams, steps: u64) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_step(self.raw.as_ptr(), params, steps) })
    }

    /// Waits for the queued work and reports its errors.
    pub fn sync(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_sync(self.raw.as_ptr()) })
    }

    /// Starts the device stopwatch.
    pub fn timer_start(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_timer_start(self.raw.as_ptr()) })
    }

    /// Device seconds since [`GpuCompLevel::timer_start`] (waits for the queued work).
    pub fn timer_stop(&mut self) -> Result<f64, KernelError> {
        let mut s = 0.0;
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_timer_stop(self.raw.as_ptr(), &mut s) })?;
        Ok(s)
    }

    /// The range record of the integer path (spec 17.8): the bits the passes set since the
    /// last clear. Waits for the passes.
    pub fn range_record(&mut self) -> Result<u32, KernelError> {
        let mut r = 0u32;
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_range(self.raw.as_ptr(), &mut r) })?;
        Ok(r)
    }

    /// Clears the range record.
    pub fn clear_range_record(&mut self) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_gpu_comp_range_clear(self.raw.as_ptr()) })
    }
}

impl Drop for GpuCompLevel {
    fn drop(&mut self) {
        // SAFETY: the handle is live and not used after this call.
        let _ = unsafe { lbm_gpu_comp_destroy(self.raw.as_ptr()) };
    }
}
