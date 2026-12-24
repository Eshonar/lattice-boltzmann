//! The compressible run (`docs/spec/compressible.md` sections 16.5 to 16.7): a case with
//! `[compressible]` on one level and one device.
//!
//! [`CompRun`] holds the level of the padded box (`lbm_kernels::comp_open::PaddedBox`), the
//! tables of its open faces and layers, and the device that steps it. [`run`] is the time
//! loop with history, face counters, volume files and checkpoints; like [`crate::run()`] it
//! ends in [`lbm_ctl::RunControl::finalise`].
//!
//! | checkpoint section | type | content |
//! | --- | --- | --- |
//! | `level0/f` | `u64` | raw slots of `F_src` (AA pattern; the parity is in the header) |
//! | `level0/a` | `f64` | entropy variables A |
//! | `level0/e` | `i64` | total energies E (`ENERGY_NONE` where there is none) |
//! | `level0/open/<buffer>` | `f64`, `i64` | the matched layer's integrals and the per-patch counters ([`OpenSnapshot`]); only non-empty buffers |
//! | `config.toml` | text | the configuration in effect |
//!
//! M and the face fluxes are rewritten by every step before they are read, so they are not
//! kept. A run continued from a checkpoint has the bits of the run that did not stop.
//!
//! `compressible.arithmetic = "int64"` selects the integer path (spec 17.10): the start
//! checks the stored values of the free stream against R5, [`run`] reads the range record
//! after every step and stops at the first step that left the working range, and the
//! checkpoint header names the arithmetic.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use lbm_comp::{CompParams as RefParams, DefectScheme, EnergyScheme, ViscLaw};
use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, PATCH_CELLS, Q};
use lbm_ctl::{Action, Finalised, Progress, RunControl, SliceDone, due};
use lbm_io::config::{
    CompArithmetic, CompUnits, CompressibleConfig, EnergyVariable,
    Face as ConfigFace, Field, FloatPrecision, LayerKind, SliceConfig, SliceDataConfig, ViscosityLaw,
};
use lbm_io::{
    CellArray, CellMask, CheckpointInfo, CheckpointReader, CheckpointStore, Config, FieldView, OutputLayout,
    PatchGeom, PatchSet, PvdIndex, SliceArray, SliceDataInfo, SliceDataSummary, SliceImage, SliceSource, VtuOptions,
    render_slice, write_slice_data, write_vtu,
};
use lbm_kernels::comp::{self, COMP_M_THETA, CompLayout, CompLevel, ENERGY_NONE, GpuCompLevel, flag};
use lbm_kernels::comp_open::{
    CompOpen, Counters, FACES, Face, GpuCompOpen, Layer, OpenParams, OpenSnapshot, OpenTables,
    PaddedBox, Tally,
};
use lbm_kernels::force::{Force, ForceStep};
use lbm_kernels::{KernelError, Storage, range as range_bit};
use serde_json::json;

use crate::device::Owner;
use crate::error::SimError;
use crate::monitor::CompensatedSum;
use crate::run::{RunOptions, faces_path, history_path};
use crate::time_velocity::TimeVelocity;

pub mod command;
pub mod fields;
pub mod initial;
pub mod pool;
mod pool_pack;
mod pool_place;
// ==================== compressible pool walls: begin (amr_pool.md 14.26)
mod pool_wall;
// ==================== compressible pool walls: end
use command::CompCommands;
use fields::{LevelFields, Wanted, box_fields};
// ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
use crate::comp_wall::{
    AFTER_COLLIDE, AFTER_FLUX, AFTER_MACRO, AFTER_SWAP, CompWallPlan, CompWalls, WallLevel,
    WallSlots, WallState,
};
use lbm_io::checkpoint::Dtype;
// ==================== compressible wall stages: end

/// Version of the checkpoint sections described above.
pub const CONTENT_VERSION: u64 = 1;

/// `writer` of the checkpoint header: the isothermal solver refuses these files and this one
/// refuses the isothermal ones.
const WRITER: &str = "lbm-sim-comp";

/// Fractional bits of the total energy E (spec 6.4).
const ENERGY_FRAC: i32 = 60;

/// True when the case at `path` has `[compressible]`. A file that does not load counts as
/// not compressible: the isothermal path reports its errors.
pub fn is_compressible(path: &Path) -> bool {
    Config::load(path).is_ok_and(|c| c.compressible.is_some())
}

/// The reference parameters of a case (spec 16.3): [`RefParams::air`] with the gas of
/// `[compressible]`, the viscosity of `[fluid]` and the blend and subgrid constants of
/// `[collision]`. The numerical constants of the model keep their defaults.
pub fn reference_params(config: &Config, comp: &CompressibleConfig, units: &CompUnits) -> RefParams {
    let mut par = RefParams::air(units.lattice_viscosity0, config.fluid.bulk_viscosity_ratio);
    par.base.sigma = config.collision.sigma;
    par.base.c_wale = config.collision.wale_constant;
    par.gamma = comp.gamma;
    par.prandtl = comp.prandtl;
    par.prandtl_t = comp.turbulent_prandtl;
    // `nu` is the kinematic viscosity of the reference state (density 1, theta = theta_inf)
    par.visc = match comp.viscosity_law {
        ViscosityLaw::Sutherland => ViscLaw::Sutherland {
            theta_ref: comp.theta,
            s: comp.sutherland_temperature / comp.temperature,
        },
        ViscosityLaw::ConstantDynamic => ViscLaw::Dynamic,
        ViscosityLaw::ConstantKinematic => ViscLaw::Kinematic,
    };
    par.energy = match comp.energy {
        EnergyVariable::Total => EnergyScheme::Total,
        EnergyVariable::Entropy => EnergyScheme::Entropy,
    };
    par
}

/// The kernel parameters of reference parameters, with gradients on and no body force.
/// The same conversion as the bit tests of `lbm-comp` (`tests/support/mod.rs`).
pub fn kernel_params(par: &RefParams, storage: Storage) -> Result<comp::CompParams, SimError> {
    let b = &par.base;
    let unsupported = |what: &str| Err(SimError::Unsupported(format!("{what} in the compressible kernels")));
    if b.momentum_closure || b.rest_from_sum || par.zone_halo != 0 {
        return unsupported("experiments of the reference");
    }
    let (pow_p, pow_q) = if par.gamma == 1.0 {
        (0, 0)
    } else {
        match lbm_comp::thermo::rational_exponent(par.gamma) {
            Some((p, q)) => (p as i32, q as i32),
            None => return unsupported("gamma - 1 that is not a small ratio p / q"),
        }
    };
    let (visc, theta_ref, suth_s) = match par.visc {
        ViscLaw::Kinematic => (comp::VISC_KINEMATIC, 0.0, 0.0),
        ViscLaw::Dynamic => (comp::VISC_DYNAMIC, 0.0, 0.0),
        ViscLaw::Sutherland { theta_ref, s } => (comp::VISC_SUTHERLAND, theta_ref, s),
    };
    let defect = match par.defect {
        DefectScheme::Off => comp::DEFECT_OFF,
        DefectScheme::Central => comp::DEFECT_CENTRAL,
        DefectScheme::Upwind => comp::DEFECT_UPWIND,
        DefectScheme::Characteristic => comp::DEFECT_CHARACTERISTIC,
    };
    let energy = match par.energy {
        EnergyScheme::Entropy => comp::ENERGY_ENTROPY,
        EnergyScheme::Total => comp::ENERGY_TOTAL,
        EnergyScheme::Dual => return unsupported("the Dual energy experiment"),
    };
    let mut flags = flag::USE_GRAD;
    for (on, bit) in [
        (b.galilean_correction, flag::GALILEAN),
        (b.fd_defect, flag::FD_DEFECT),
        (b.post_correction, flag::POST_CORRECTION),
        (par.cubic_fd, flag::CUBIC_FD),
        (par.sensor.on, flag::SENSOR),
        (par.sensor.ducros, flag::DUCROS),
        (par.sigma_schedule.is_some(), flag::SCHEDULE),
        (par.entropy, flag::ENTROPY),
        (par.second_order_departure, flag::SECOND_ORDER),
        (par.clip, flag::CLIP),
        (par.heat_sources, flag::HEAT),
    ] {
        if on {
            flags |= bit;
        }
    }
    let sch = par.sigma_schedule.unwrap_or(lbm_comp::SigmaSchedule {
        s0: 0.0,
        m1: 0.0,
        s1: 0.0,
        m2: 0.0,
        m3: 0.0,
    });
    Ok(comp::CompParams {
        nu: b.nu,
        r_zeta: b.bulk_ratio,
        omega2: b.omega2.unwrap_or(0.0),
        sigma: b.sigma,
        c_wale: b.c_wale,
        force: Default::default(),
        gamma: par.gamma,
        prandtl: par.prandtl,
        prandtl_t: par.prandtl_t,
        theta_ref,
        suth_s,
        upwind_lo: par.upwind_mach[0],
        upwind_hi: par.upwind_mach[1],
        sensor_s0: par.sensor.s0,
        sensor_s1: par.sensor.s1,
        c_beta: par.sensor.c_beta,
        sigma_shock: par.sensor.sigma_shock,
        sched_s0: sch.s0,
        sched_m1: sch.m1,
        sched_s1: sch.s1,
        sched_m2: sch.m2,
        sched_m3: sch.m3,
        visc,
        defect,
        energy,
        pow_p,
        pow_q,
        flags,
        storage: 0,
        frac: 0,
        sa_scale: 1.0,
        sa_far: 0.0,
        sigma_dist: 0.0,
        sst_k: 0.0,
        sst_omega: 0.0,
        sst_cd: 0.0,
        sa: 0,
        reserved: 0,
    }
    .with_storage(storage))
}

/// The faces of the case in kernel form (spec 16.4). Velocities are those of the inertial
/// frame plus the free stream; pressures are relative to the reference state.
pub fn kernel_faces(config: &Config, units: &CompUnits) -> Result<[Face; FACES], SimError> {
    command::faces_at_targets(config, units)
}

/// Writes the state of a file into the box cells of the level (spec 20.3); on the integer path
/// every stored value must lie inside R5 (fixedpoint.md section 9).
fn put_initial(bx: &PaddedBox, host: &mut CompLevel, field: &initial::InitialField, int: bool) -> Result<(), SimError> {
    let n = field.n;
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = field.index([x, y, z]);
                if int {
                    if let Some(q) = (0..Q).find(|&q| field.df[i][q].abs() > r5_limit(q)) {
                        return Err(SimError::Invalid(format!(
                            "compressible.arithmetic = \"int64\": the state of [initial] in cell {:?} has a stored value {:.4} in direction {q}, above its limit {} (R5, spec 17.9); use arithmetic = \"fp64\" for this start",
                            [x, y, z],
                            field.df[i][q],
                            r5_limit(q)
                        )));
                    }
                }
                let (p, c) = bx
                    .locate([x as i64, y as i64, z as i64])
                    .ok_or_else(|| SimError::Invalid(format!("[initial]: cell {:?} is not in the box", [x, y, z])))?;
                host.set_df(p, c, &field.df[i]);
                host.a_mut()[p * PATCH_CELLS + c] = field.a[i];
            }
        }
    }
    Ok(())
}

/// The absorbing and the matched layers of the case: thickness in cells, strength
/// `LayerConfig::sigma_max(dx0)`.
pub fn kernel_layers(config: &Config) -> (Vec<Layer>, Vec<Layer>) {
    let dx0 = config.domain.dx0;
    let (mut absorbing, mut matched) = (Vec::new(), Vec::new());
    for (i, face) in ConfigFace::ALL.into_iter().enumerate() {
        if let Some(layer) = config.face(face).layer() {
            let band = Layer {
                face: i,
                thickness: layer.thickness / dx0,
                sigma_max: layer.sigma_max(dx0),
            };
            match layer.kind {
                LayerKind::Sponge => absorbing.push(band),
                LayerKind::Pml => matched.push(band),
            }
        }
    }
    (absorbing, matched)
}

/// The device that steps the level.
enum Device {
    Cpu {
        threads: usize,
    },
    Gpu {
        index: i32,
        level: GpuCompLevel,
        open: GpuCompOpen,
    },
}

/// What [`CompRun::sample`] measures over the cells of the box, in lattice units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompSample {
    pub step: u64,
    /// Simulated time in s.
    pub time: f64,
    /// Sum of the density deviations: the mass relative to the reference state.
    pub mass: f64,
    /// Sum of `rho u`.
    pub momentum: [f64; 3],
    /// Sum of the stored total energies, from the exact integer sum.
    pub energy: f64,
    /// Cells without a total energy (their temperature came from A).
    pub cells_without_energy: u64,
    pub theta_min: f64,
    pub theta_max: f64,
    /// Largest local Mach number `|u| / sqrt(gamma theta / 3)`.
    pub mach_max: f64,
    /// False when a density, velocity or temperature is not finite or not positive.
    pub finite: bool,
}

/// A compressible case in memory: one level, its open faces and layers, one device.
pub struct CompRun {
    units: CompUnits,
    storage: Storage,
    bx: PaddedBox,
    params: comp::CompParams,
    open_params: OpenParams,
    /// The level in host memory: the state on the CPU, a copy on the GPU.
    host: CompLevel,
    /// The open boundaries in host memory (their state on the CPU).
    open: CompOpen,
    device: Device,
    step: u64,
    /// The host level holds the state of the device (always on the CPU).
    host_current: bool,
    /// Patches of the box (not boundary patches), in level order.
    box_patches: Vec<usize>,
    cells: u64,
    /// The start-up ramp and the schedule (spec 19), brought to `step`.
    commands: CompCommands,
    /// Lines on the state of `[initial]` for the log (empty without one).
    initial_summary: Vec<String>,
    /// The body force the stored distributions carry (`docs/spec/force.md` 2.1, 4): that of
    /// the last step, zero before the first.
    force_prev: Force,
    /// Lines for the log since the last [`CompCase::take_notes`] (a resumed run's).
    notes: Vec<String>,
    // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
    /// The bodies of `[[geometry]]` and their wall stages ([`crate::comp_wall`]).
    walls: Option<CompWalls>,
    // ==================== compressible wall stages: end
}

impl CompRun {
    /// Builds the case of `config` at the free stream: density 1, the lattice velocity of
    /// `frame.free_stream`, `theta_inf`, `A = theta_inf`, no total energy yet (the first
    /// macroscopic pass makes it from A). `owner` picks the device: the GPU when it is
    /// `gpu` or `both`; the CPU when it is `cpu` or the kernels are built without CUDA, on
    /// `cpu_threads` threads (default `devices.cpu_threads`). Built with CUDA and without a
    /// CUDA device, `gpu` and `both` are an error ([`Owner::on_this_machine`]).
    pub fn new(config: &Config, owner: Owner, cpu_threads: Option<usize>) -> Result<CompRun, SimError> {
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        Self::new_in(config, owner, cpu_threads, Path::new("."))
    }

    /// As [`CompRun::new`], with the surface files of `[[geometry]]` relative to `config_dir`.
    pub fn new_in(
        config: &Config,
        owner: Owner,
        cpu_threads: Option<usize>,
        config_dir: &Path,
    ) -> Result<CompRun, SimError> {
        // ==================== compressible wall stages: end
        // the CPU in a build without CUDA; an error in a build with CUDA and no device
        let owner = owner.on_this_machine()?;
        let Some(comp_config) = &config.compressible else {
            return Err(SimError::Invalid("the configuration has no [compressible] table".into()));
        };
        // the checks of `lbm-io`, also for configurations built in memory
        config.validate()?;
        let units = CompUnits::new(config, comp_config);
        let storage = crate::sim::storage_of(config)?;
        let reference = reference_params(config, comp_config, &units);
        let params = kernel_params(&reference, storage)?;
        let params = match comp_config.arithmetic {
            CompArithmetic::Fp64 => params,
            CompArithmetic::Int64 => params.with_int_arithmetic(),
        };
        let faces = kernel_faces(config, &units)?;
        let (absorbing, matched) = kernel_layers(config);
        let n = config.level0_cells().map(|v| v as usize);
        let periodic = [0, 1, 2].map(|a| faces[2 * a].is_periodic());
        let bx = PaddedBox::new(n, periodic, true)?;
        let tables = OpenTables::build(&bx, &faces, &absorbing, &matched)?;
        // the start-up ramp and the schedule (spec 19): the faces and layers of step 0, and
        // the fluid at the free stream the frame starts from
        let commands = CompCommands::new(config, &units)?;
        let open_params = commands.open_params(0)?;
        let free = commands.initial_velocity();

        let mut host = bx.level(storage, CompLayout::Aa)?;
        // the patch origins of a force with a position part (docs/spec/force.md 2.4, 5.2) in
        // the domain frame (the pad below zero); the device level takes them with the host's
        let origin = (0..bx.n_patches())
            .flat_map(|p| bx.position(p, 0).map(|v| v.div_euclid(4) as i32))
            .collect();
        host.set_origin(Some(origin))?;
        let lattice = lbm_ref::Lattice::<f64>::new();
        let df = lbm_comp::equilibrium(&lattice, 1.0, &free, units.theta);
        if params.int_arithmetic() {
            // the first values written into F (fixedpoint.md section 9), and those of the free
            // stream the ramp brings the fluid to
            let goal = commands.target_velocity();
            let dg = lbm_comp::equilibrium(&lattice, 1.0, &goal, units.theta);
            if let Some(q) = (0..Q).find(|&q| df[q].abs().max(dg[q].abs()) > r5_limit(q)) {
                return Err(SimError::Invalid(format!(
                    "compressible.arithmetic = \"int64\": the free stream (theta {}, lattice velocity {:?}) has a stored value {:.4} in direction {q}, above its limit {} (R5, spec 17.9); use arithmetic = \"fp64\" for this case",
                    units.theta, goal, dg[q].abs().max(df[q].abs()), r5_limit(q)
                )));
            }
            check_int_accel(&commands)?;
        }
        let a = lbm_comp::thermo::entropy_of(1.0, units.theta, units.gamma);
        let box_patches: Vec<usize> = (0..bx.n_patches()).filter(|&p| bx.in_box(p)).collect();
        for &p in &box_patches {
            for c in 0..PATCH_CELLS {
                host.set_df(p, c, &df);
                host.a_mut()[p * PATCH_CELLS + c] = a;
                host.e_mut()[p * PATCH_CELLS + c] = ENERGY_NONE;
            }
        }
        // the state of a file instead of the free stream (spec 20)
        let start = initial::load(config, config_dir, &units, &reference)?;
        if let Some(field) = &start {
            put_initial(&bx, &mut host, field, params.int_arithmetic())?;
        }
        let initial_summary = start.map(|f| f.summary).unwrap_or_default();
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        // the wall mask of the bodies goes with the host level to the device
        let wall_plan = CompWallPlan::build(config, config_dir, &bx, &reference, &params, storage)?;
        if let Some(plan) = &wall_plan {
            plan.prepare(&mut host, units.theta, a)?;
        }
        // ==================== compressible wall stages: end
        let open = CompOpen::new(tables);
        // `owner` is the one of this machine: both devices only where a GPU was found
        let use_gpu = match owner {
            Owner::Gpu | Owner::Both => true,
            Owner::Cpu => false,
        };
        let device = if use_gpu {
            let index = config.devices.gpus.first().copied().unwrap_or(0) as i32;
            let mut level = GpuCompLevel::new(index, bx.n_patches(), CompLayout::Aa)?;
            level.upload_from(&host)?;
            let open = GpuCompOpen::new(&mut level, &open)?;
            Device::Gpu { index, level, open }
        } else {
            let threads = cpu_threads
                .unwrap_or_else(|| config.devices.resolved_cpu_threads())
                .max(1);
            Device::Cpu { threads }
        };
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        let mut device = device;
        let walls = match wall_plan {
            None => None,
            Some(plan) => Some(match &mut device {
                Device::Cpu { .. } => plan.attach(WallLevel::Cpu(&mut host), 0, &params, &df, a)?,
                Device::Gpu { index, level, .. } => {
                    plan.attach(WallLevel::Gpu(level), *index, &params, &df, a)?
                }
            }),
        };
        // ==================== compressible wall stages: end
        let cells = n.iter().map(|&v| v as u64).product();
        Ok(CompRun {
            units,
            storage,
            bx,
            params,
            open_params,
            host,
            open,
            device,
            step: 0,
            host_current: true,
            box_patches,
            cells,
            commands,
            initial_summary,
            force_prev: Force::NONE,
            notes: Vec::new(),
            // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
            walls,
            // ==================== compressible wall stages: end
        })
    }

    /// One step (spec 16.2): the passes of the level with the stages of the open faces and
    /// layers after each.
    pub fn step(&mut self) -> Result<(), SimError> {
        self.apply_commands()?;
        let (kp, op) = (&self.params, &self.open_params);
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        let walls = &mut self.walls;
        // ==================== compressible wall stages: end
        match &mut self.device {
            Device::Cpu { threads } => {
                let (t, level, open) = (*threads, &mut self.host, &mut self.open);
                level.macro_pass(kp, t, true)?;
                open.after_macro(level, kp, op, t)?;
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                // after the macroscopic pass: MACRO to GATHER (the masked cells' collision)
                if let Some(w) = walls.as_mut() {
                    w.cpu_stages(level, kp, AFTER_MACRO)?;
                }
                // ==================== compressible wall stages: end
                level.collide_pass(kp, t)?;
                open.after_collide(level, kp, op, t)?;
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                if let Some(w) = walls.as_mut() {
                    w.cpu_stages(level, kp, AFTER_COLLIDE)?;
                }
                // ==================== compressible wall stages: end
                level.flux_pass(kp, t)?;
                open.after_flux(level, kp, op, t)?;
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                if let Some(w) = walls.as_mut() {
                    w.cpu_stages(level, kp, AFTER_FLUX)?;
                }
                // ==================== compressible wall stages: end
                level.energy_pass(kp, t)?;
                open.after_energy(level, kp, op, t)?;
                level.swap();
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                if let Some(w) = walls.as_mut() {
                    w.cpu_stages(level, kp, AFTER_SWAP)?;
                }
                // ==================== compressible wall stages: end
            }
            Device::Gpu { level, open, .. } => {
                level.macro_pass(kp, true)?;
                open.after_macro(level, kp, op)?;
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                if let Some(w) = walls.as_mut() {
                    w.gpu_stages(level, kp, AFTER_MACRO)?;
                }
                // ==================== compressible wall stages: end
                level.collide_pass(kp)?;
                open.after_collide(level, kp, op)?;
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                if let Some(w) = walls.as_mut() {
                    w.gpu_stages(level, kp, AFTER_COLLIDE)?;
                }
                // ==================== compressible wall stages: end
                level.flux_pass(kp)?;
                open.after_flux(level, kp, op)?;
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                if let Some(w) = walls.as_mut() {
                    w.gpu_stages(level, kp, AFTER_FLUX)?;
                }
                // ==================== compressible wall stages: end
                level.energy_pass(kp)?;
                open.after_energy(level, kp, op)?;
                level.swap()?;
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                if let Some(w) = walls.as_mut() {
                    w.gpu_stages(level, kp, AFTER_SWAP)?;
                }
                // ==================== compressible wall stages: end
                self.host_current = false;
            }
        }
        // the stored distributions now carry this step's force (force.md 4)
        self.force_prev = self.params.force.now;
        self.step += 1;
        Ok(())
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Simulated time in s.
    pub fn time(&self) -> f64 {
        self.units.time(self.step)
    }

    pub fn units(&self) -> &CompUnits {
        &self.units
    }

    /// Cells of the box.
    pub fn cells(&self) -> u64 {
        self.cells
    }

    pub fn box_dims(&self) -> [usize; 3] {
        self.bx.n()
    }

    /// Patches of the level, boundary patches included.
    pub fn patches(&self) -> usize {
        self.bx.n_patches()
    }

    pub fn storage(&self) -> Storage {
        self.storage
    }

    pub fn tables(&self) -> &OpenTables {
        self.open.tables()
    }

    /// `gpu <index>` or `cpu (<threads> threads)`.
    pub fn device_name(&self) -> String {
        match &self.device {
            Device::Cpu { threads } => format!("CPU ({threads} threads)"),
            Device::Gpu { index, .. } => format!("GPU {index}"),
        }
    }

    pub fn on_gpu(&self) -> bool {
        matches!(self.device, Device::Gpu { .. })
    }

    /// Solid cells of the level (a word per patch, bit `c` for cell `c`): walls at rest for
    /// the derived output fields of their neighbours ([`fields`]). Cut and perimeter cells,
    /// whose M is a physical state, are not solid. `None` without bodies.
    pub fn solid_mask(&self) -> Option<Vec<u64>> {
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        self.walls.as_ref().map(|w| w.solid_mask().to_vec())
        // ==================== compressible wall stages: end
    }

    /// Whether the passes run on the integer path (spec 17).
    pub fn int_arithmetic(&self) -> bool {
        self.params.int_arithmetic()
    }

    /// The range record of the integer path since the start or the last restore (bits of
    /// [`describe_range`]); always 0 in fp64 arithmetic. A non-zero record makes the state
    /// from that step on invalid (`docs/spec/fixedpoint.md` section 9).
    pub fn range_record(&mut self) -> Result<u32, SimError> {
        if !self.int_arithmetic() {
            return Ok(0);
        }
        match &mut self.device {
            Device::Cpu { .. } => Ok(self.host.range_record()),
            Device::Gpu { level, .. } => Ok(level.range_record()?),
        }
    }

    /// Bytes of the level on the GPU; 0 on the CPU.
    pub fn gpu_memory_bytes(&self) -> Result<u64, SimError> {
        match &self.device {
            Device::Gpu { level, .. } => Ok(level.bytes()?),
            Device::Cpu { .. } => Ok(0),
        }
    }

    /// Bytes of the host level's main buffers.
    pub fn host_memory_bytes(&self) -> u64 {
        let p = self.bx.n_patches() as u64;
        let cells = p * PATCH_CELLS as u64;
        // F (one buffer in the AA pattern), M, A, E, fluxes
        cells * (27 + comp::COMP_M as u64 + 1 + 1 + 3) * 8
    }

    /// Puts the commanded values of the present step into effect (spec 19.2): the body force
    /// of the frame in the parameters, the face values and the layers' targets. They are
    /// functions of the step alone, so a second call changes nothing.
    fn apply_commands(&mut self) -> Result<(), SimError> {
        self.commands.advance(self.step)?;
        let accel = self.commands.accel(self.step)?;
        // the step's force after the one the stored distributions carry (force.md 2.4, 4)
        self.params.force = ForceStep::new(&Force::uniform(accel), &self.force_prev, 0).map_err(KernelError::from)?;
        self.open_params = self.commands.open_params(self.step)?;
        Ok(())
    }

    /// The start-up ramp and the schedule.
    pub fn commands(&self) -> &CompCommands {
        &self.commands
    }

    /// Lines on the state `[initial]` gave (empty without one).
    pub fn initial_summary(&self) -> &[String] {
        &self.initial_summary
    }

    /// Makes the host level hold the state of the device. With `with_macros` the stored
    /// macroscopic values are those of the present distributions first (a macroscopic pass
    /// that writes M only, which the next step rewrites anyway).
    fn sync_host(&mut self, with_macros: bool) -> Result<(), SimError> {
        if with_macros {
            // the velocity of M holds half the body force of the coming step
            self.apply_commands()?;
        }
        match &mut self.device {
            Device::Cpu { threads } => {
                if with_macros {
                    self.host.macro_pass(&self.params, *threads, false)?;
                }
            }
            Device::Gpu { level, .. } => {
                if with_macros {
                    level.macro_pass(&self.params, false)?;
                } else if self.host_current {
                    return Ok(());
                }
                level.download_into(&mut self.host)?;
                self.host_current = true;
            }
        }
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        // the macroscopic pass skips the masked cells: their values from the state
        if with_macros && self.walls.is_some() {
            let gamma = self.units.gamma;
            if let Some(nodes) = self.wall_state()? {
                if let Some(w) = &mut self.walls {
                    w.refresh(&mut self.host, &nodes, gamma, &self.params)?;
                }
            }
        }
        // ==================== compressible wall stages: end
        Ok(())
    }

    // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
    /// The populations, A and E of the table nodes of the bodies, in table order (`None`
    /// without bodies). In the AA pattern the populations of the table nodes are not in the
    /// level's `F_src`.
    pub fn wall_state(&mut self) -> Result<Option<WallState>, SimError> {
        let kp = &self.params;
        let Some(w) = &mut self.walls else {
            return Ok(None);
        };
        let level = match &mut self.device {
            Device::Cpu { .. } => WallLevel::Cpu(&mut self.host),
            Device::Gpu { level, .. } => WallLevel::Gpu(level),
        };
        Ok(Some(w.state(level, kp)?))
    }

    /// As [`CompRun::wall_state`] with the populations as raw slots of the level's storage
    /// (`docs/spec/wall_kernel.md` 8.10), as the checkpoint keeps them.
    pub fn wall_slots(&mut self) -> Result<Option<WallSlots>, SimError> {
        let kp = &self.params;
        let Some(w) = &mut self.walls else {
            return Ok(None);
        };
        let level = match &mut self.device {
            Device::Cpu { .. } => WallLevel::Cpu(&mut self.host),
            Device::Gpu { level, .. } => WallLevel::Gpu(level),
        };
        Ok(Some(w.slots(level, kp)?))
    }

    /// `(table nodes, secondary nodes)` of the bodies, `None` without bodies.
    pub fn wall_nodes(&self) -> Option<(usize, usize)> {
        self.walls.as_ref().map(|w| w.nodes())
    }

    /// Level slot of every table node of the bodies, in table order (`-1 - k` for node `k`
    /// of the secondary buffer); `None` without bodies.
    pub fn wall_node_slots(&self) -> Option<&[i64]> {
        self.walls.as_ref().map(|w| w.node_slots())
    }

    /// One line on the bodies for the log, `None` without bodies.
    pub fn bodies_summary(&self) -> Option<String> {
        self.walls.as_ref().map(|w| w.describe())
    }
    // ==================== compressible wall stages: end

    /// Waits until the device has finished the queued steps.
    pub fn flush(&mut self) -> Result<(), SimError> {
        if let Device::Gpu { level, .. } = &mut self.device {
            level.sync()?;
        }
        Ok(())
    }

    /// What crossed the faces and what the layers put in since the start (spec 14.5).
    pub fn counters(&mut self) -> Result<Counters, SimError> {
        match &mut self.device {
            Device::Cpu { .. } => Ok(self.open.counters()),
            Device::Gpu { level, open, .. } => Ok(open.counters(level)?),
        }
    }

    /// The state of the open boundaries a checkpoint keeps.
    pub fn open_snapshot(&mut self) -> Result<OpenSnapshot, SimError> {
        match &mut self.device {
            Device::Cpu { .. } => Ok(self.open.snapshot()),
            Device::Gpu { level, open, .. } => Ok(open.snapshot(level)?),
        }
    }

    /// The raw `F_src` slots, A, E and the AA parity (for comparisons).
    pub fn state(&mut self) -> Result<(Vec<u64>, Vec<f64>, Vec<i64>, bool), SimError> {
        self.sync_host(false)?;
        let h = &self.host;
        Ok((h.f_src_bits().to_vec(), h.a().to_vec(), h.e().to_vec(), h.odd()))
    }

    /// Sums and extremes over the box at the present step.
    pub fn sample(&mut self) -> Result<CompSample, SimError> {
        self.sync_host(true)?;
        let gamma = self.units.gamma;
        // the velocity at the time of the step (docs/spec/force.md 3.1)
        let tv = TimeVelocity::new(&self.params.force);
        let mut mass = CompensatedSum::default();
        let mut momentum = [CompensatedSum::default(); 3];
        let mut energy: i128 = 0;
        let mut s = CompSample {
            step: self.step,
            time: self.time(),
            theta_min: f64::INFINITY,
            theta_max: f64::NEG_INFINITY,
            finite: true,
            ..CompSample::default()
        };
        for &p in &self.box_patches {
            for c in 0..PATCH_CELLS {
                // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
                // first nodes and cells without fluid: below, with the table nodes
                if self.walls.as_ref().is_some_and(|w| w.skipped(p, c)) {
                    continue;
                }
                // ==================== compressible wall stages: end
                let m = self.host.macro_at(p, c);
                let (drho, u, theta) = (m[0], self.time_velocity_at(&tv, p, c, [m[1], m[2], m[3]]), m[COMP_M_THETA]);
                let rho = 1.0 + drho;
                if !(rho > 0.0 && theta > 0.0 && rho.is_finite() && theta.is_finite())
                    || u.iter().any(|v| !v.is_finite())
                {
                    s.finite = false;
                    continue;
                }
                mass.add(drho);
                for a in 0..3 {
                    momentum[a].add(rho * u[a]);
                }
                s.theta_min = s.theta_min.min(theta);
                s.theta_max = s.theta_max.max(theta);
                let speed = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                s.mach_max = s.mach_max.max(speed / (gamma * theta / 3.0).sqrt());
                let e = self.host.e()[p * PATCH_CELLS + c];
                if e == ENERGY_NONE {
                    s.cells_without_energy += 1;
                } else {
                    energy += i128::from(e);
                }
            }
        }
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        // the table nodes with their fluid volumes; their stored energies are V E
        if let Some(w) = &self.walls {
            for node in w.fresh() {
                let (m, v) = (&node.m, node.volume);
                let (drho, u, theta) = (m[0], node.velocity, m[COMP_M_THETA]);
                let rho = 1.0 + drho;
                if !(rho > 0.0 && theta > 0.0 && rho.is_finite() && theta.is_finite())
                    || u.iter().any(|v| !v.is_finite())
                {
                    s.finite = false;
                    continue;
                }
                mass.add(v * drho);
                for a in 0..3 {
                    momentum[a].add(v * rho * u[a]);
                }
                s.theta_min = s.theta_min.min(theta);
                s.theta_max = s.theta_max.max(theta);
                let speed = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                s.mach_max = s.mach_max.max(speed / (gamma * theta / 3.0).sqrt());
                if node.e == ENERGY_NONE {
                    s.cells_without_energy += 1;
                } else {
                    energy += i128::from(node.e);
                }
            }
        }
        // ==================== compressible wall stages: end
        s.mass = mass.value();
        s.momentum = momentum.map(|m| m.value());
        s.energy = energy as f64 * (-ENERGY_FRAC as f64).exp2();
        Ok(s)
    }

    // ==================== output velocity V: begin (docs/spec/force.md 3.1)
    /// The velocity at the time of the step of cell `c` of patch `p` whose M holds `u`: `tv`
    /// of the force step of the macroscopic pass of [`Self::sync_host`], at the cell centre in
    /// the frame of the kernels' origins.
    fn time_velocity_at(&self, tv: &TimeVelocity, p: usize, c: usize, u: [f64; 3]) -> [f64; 3] {
        if tv.is_identity() {
            return u;
        }
        let o = self.bx.position(p, 0).map(|v| v.div_euclid(4) as i32);
        tv.at_cell(o, c as u32, u)
    }
    // ==================== output velocity V: end

    /// The output values of the box in SI units, with the derived fields `fields` asks for
    /// (spec 16.9). Reads M after [`Self::sync_host`] with macros; the velocities are those at
    /// the time of the step (`docs/spec/force.md` 3.1).
    fn outputs(&mut self, config: &Config, fields: &[Field]) -> Result<Outputs, SimError> {
        self.sync_host(true)?;
        let u = self.units;
        let n_patches = self.bx.n_patches();
        let dx0 = config.domain.dx0;
        let min = config.domain.min;
        let patches: Vec<PatchGeom> = (0..n_patches)
            .map(|p| {
                let x = self.bx.position(p, 0);
                PatchGeom {
                    origin: [0, 1, 2].map(|a| min[a] + x[a] as f64 * dx0),
                    dx: dx0,
                    level: 0,
                }
            })
            .collect();
        let hidden: Vec<bool> = (0..n_patches).map(|p| !self.bx.in_box(p)).collect();
        let solid = self.solid_mask();
        let len = n_patches * PATCH_CELLS;
        // fluid, solid (1) or outside the box
        let mut flags = vec![FLAG_INACTIVE; len];
        let (mut density, mut pressure, mut temperature, mut mach) =
            (vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len]);
        let mut velocity = vec![0.0; 3 * len];
        let mut speed = vec![0.0; len];
        let vs = u.velocity_scale();
        // the velocity at the time of the step (docs/spec/force.md 3.1)
        let tv = TimeVelocity::new(&self.params.force);
        for &p in &self.box_patches {
            for c in 0..PATCH_CELLS {
                let i = p * PATCH_CELLS + c;
                if solid.as_ref().is_some_and(|m| (m[p] >> c) & 1 == 1) {
                    flags[i] = 1;
                    continue;
                }
                flags[i] = FLAG_FLUID;
                let m = self.host.macro_at(p, c);
                let (rho, theta) = (1.0 + m[0], m[COMP_M_THETA]);
                density[i] = u.density * rho;
                pressure[i] = u.pressure_to_pa(rho * theta / 3.0);
                temperature[i] = u.temperature_of(theta);
                let v = self.time_velocity_at(&tv, p, c, [m[1], m[2], m[3]]);
                let mut s2 = 0.0;
                for a in 0..3 {
                    velocity[(p * 3 + a) * PATCH_CELLS + c] = v[a] * vs;
                    s2 += v[a] * v[a];
                }
                speed[i] = s2.sqrt() * vs;
                mach[i] = s2.sqrt() / (u.gamma * theta / 3.0).sqrt();
            }
        }
        // (the single-level run has no Spalart-Allmaras model, turbulence.md 9.8: no nu~; and
        // no k-omega SST model)
        let wanted = Wanted {
            nu_tilde: false,
            turbulent_energy: false,
            specific_dissipation: false,
            ..wanted_of(fields)
        };
        let derived = match &config.compressible {
            Some(comp_config) if wanted.any() => {
                let par = reference_params(config, comp_config, &u);
                box_fields(
                    &self.host,
                    &self.bx,
                    &self.box_patches,
                    &par,
                    solid.as_deref(),
                    wanted,
                    u.dx0,
                    u.dt0,
                    &|p, c, v| self.time_velocity_at(&tv, p, c, v),
                )
            }
            _ => LevelFields::new(n_patches, Wanted::default()),
        };
        Ok(Outputs {
            patches,
            hidden,
            flags,
            density,
            pressure,
            temperature,
            mach,
            velocity,
            speed,
            derived,
        })
    }

    /// Writes a `.vtu` file of the box with the fields of `output.vtk.fields` that this
    /// model has, and the local Mach number. Returns the fields left out.
    pub fn write_volume(&mut self, config: &Config, path: &Path) -> Result<Vec<Field>, SimError> {
        let out = self.outputs(config, &config.output.vtk.fields)?;
        volume_of(&out, config, path, self.time(), self.step)
    }

    /// Draws `slice` from the current step (spec 16.9): the fluid cells of the box.
    pub fn render_slice(&mut self, slice: &SliceConfig, config: &Config) -> Result<SliceImage, SimError> {
        let out = self.outputs(config, &[slice.field])?;
        slice_of(&out, slice, self.time(), self.step)
    }

    /// Writes the slice data file `data` of the current step to `path` (spec 16.10). Returns
    /// what the file holds and the fields left out.
    pub fn write_slice_data(&mut self, data: &SliceDataConfig, config: &Config, path: &Path) -> Result<(SliceDataSummary, Vec<Field>), SimError> {
        let out = self.outputs(config, &data.fields)?;
        slice_data_of(&out, data, path, self.time(), self.step)
    }

    /// The checkpoint header; `case` is the case name.
    fn meta(&self, case: &str, diverged: bool) -> serde_json::Value {
        let bits = |v: f64| format!("{:016x}", v.to_bits());
        json!({
            "writer": WRITER,
            "content": CONTENT_VERSION,
            "case": case,
            "layout": "aa",
            "odd": self.host.odd(),
            "storage": storage_json(self.storage),
            "arithmetic": if self.int_arithmetic() { "int64" } else { "fp64" },
            "dt0": self.units.dt0,
            "dt0_bits": bits(self.units.dt0),
            "theta_bits": bits(self.units.theta),
            "gamma_bits": bits(self.units.gamma),
            "cells": self.bx.n(),
            "periodic": self.bx.periodic(),
            "patches": self.bx.n_patches(),
            "device": self.device_name(),
            "diverged": diverged,
            // the force the stored distributions carry (docs/spec/force.md 3)
            "force_prev": crate::checkpoint::force_bits(&self.force_prev),
        })
    }

    /// Writes the present state through `store` (temporary file, rename, pointer file,
    /// rotation to `checkpoint.keep`). `diverged` marks a state kept for inspection only.
    pub fn write_checkpoint(
        &mut self,
        store: &CheckpointStore,
        config: &Config,
        diverged: bool,
    ) -> Result<CheckpointInfo, SimError> {
        self.sync_host(false)?;
        let snapshot = self.open_snapshot()?;
        let mut writer = store.begin(self.step, self.time(), self.meta(&config.case.name, diverged))?;
        writer.write("level0/f", self.host.f_src_bits())?;
        writer.write("level0/a", self.host.a())?;
        writer.write("level0/e", self.host.e())?;
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        // the populations as raw slots, as `level0/f` (Fx64 decoded to f64 loses bits)
        if let Some(nodes) = self.wall_slots()? {
            writer.write("level0/wall/f", &nodes.f[..])?;
            writer.write("level0/wall/a", &nodes.a[..])?;
            writer.write("level0/wall/e", &nodes.e[..])?;
        }
        // ==================== compressible wall stages: end
        for (name, values) in snapshot_f64(&snapshot) {
            if !values.is_empty() {
                writer.write(&format!("level0/open/{name}"), values)?;
            }
        }
        for (name, values) in snapshot_i64(&snapshot) {
            if !values.is_empty() {
                writer.write(&format!("level0/open/{name}"), values)?;
            }
        }
        writer.write_text("config.toml", &config.to_toml_string()?)?;
        let keep = if diverged {
            usize::MAX
        } else {
            config.checkpoint.keep as usize
        };
        Ok(store.commit(writer, keep)?)
    }

    /// Replaces the state by the checkpoint at `path`. The case must have the same box,
    /// faces and layers, storage format, gas and time step; anything else is refused and
    /// leaves the state untouched.
    pub fn restore(&mut self, path: &Path) -> Result<(), SimError> {
        let mismatch = |reason: String| SimError::CheckpointMismatch {
            path: path.to_path_buf(),
            reason,
        };
        let mut reader = CheckpointReader::open(path)?;
        let meta = reader.meta().clone();
        if meta["writer"] != WRITER || meta["content"] != CONTENT_VERSION {
            return Err(mismatch(format!(
                "written by `{}` with content version {}, this build reads {WRITER} version {CONTENT_VERSION}",
                meta["writer"], meta["content"]
            )));
        }
        if meta["diverged"] == true {
            return Err(mismatch(
                "it holds a state that had diverged; delete the file to continue from the checkpoint before it"
                    .into(),
            ));
        }
        let now = self.meta("", false);
        for (key, what) in [
            ("layout", "distribution layout"),
            ("storage", "storage format"),
            ("dt0_bits", "time step"),
            ("theta_bits", "reference temperature ratio (compressible.theta)"),
            ("gamma_bits", "ratio of specific heats"),
            ("cells", "box"),
            ("periodic", "periodic axes"),
            ("patches", "patches"),
        ] {
            if meta[key] != now[key] {
                return Err(mismatch(format!(
                    "its {what} is {}, the configuration gives {}",
                    meta[key], now[key]
                )));
            }
        }
        let Some(odd) = meta["odd"].as_bool() else {
            return Err(mismatch("its header has no AA parity".into()));
        };
        // the force the stored distributions carry (docs/spec/force.md 3)
        let mut notes = Vec::new();
        let commanded = Force::uniform(self.commands.accel_before(reader.step())?);
        let force_prev = crate::checkpoint::checkpoint_force_prev(meta.get("force_prev"), &commanded, "level 0", &mut notes)
            .map_err(mismatch)?;
        let mut snapshot = self.open_snapshot()?;
        let wanted_f64 = snapshot_f64(&snapshot).map(|(n, v)| (n, v.len()));
        let wanted_i64 = snapshot_i64(&snapshot).map(|(n, v)| (n, v.len()));
        for (name, len) in wanted_f64.into_iter().chain(wanted_i64) {
            let section = format!("level0/open/{name}");
            let stored = if reader.has_section(&section) {
                reader.section(&section)?.count
            } else {
                0
            };
            if stored != len as u64 {
                return Err(mismatch(format!(
                    "it holds {stored} values of `{name}` of the open faces and layers, the configuration has {len} (other faces or layers)"
                )));
            }
        }
        for (name, len) in [
            ("level0/f", self.host.f_src_bits().len()),
            ("level0/a", self.host.a().len()),
            ("level0/e", self.host.e().len()),
        ] {
            let stored = reader.section(name)?.count;
            if stored != len as u64 {
                return Err(mismatch(format!("`{name}` holds {stored} values, the level has {len}")));
            }
        }
        // The integer path takes the stored values only inside R5 (fixedpoint.md section 9:
        // values written into F, also from a checkpoint of either arithmetic; spec 17.10).
        let mut f = vec![0u64; self.host.f_src_bits().len()];
        reader.read_into("level0/f", &mut f)?;
        if self.int_arithmetic() {
            let outside = f
                .iter()
                .enumerate()
                .filter(|&(s, &b)| {
                    let q = (s / PATCH_CELLS) % Q;
                    (b as i64).unsigned_abs() > (r5_limit(q) * (1u64 << 60) as f64) as u64
                })
                .count();
            if outside > 0 {
                return Err(mismatch(format!(
                    "{outside} of its stored values are above their R5 limits, outside the working range of the integer path (spec 17.9); continue it with compressible.arithmetic = \"fp64\""
                )));
            }
        }
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        // the table nodes of the bodies (their populations are not in `level0/f`)
        let has_walls = reader.has_section("level0/wall/f");
        let wall_state = match self.walls.as_ref().map(|w| w.state_lens()) {
            None if has_walls => {
                return Err(mismatch(
                    "it holds compressible wall nodes, the configuration has no [[geometry]]".into(),
                ));
            }
            None => None,
            Some(_) if !has_walls => {
                return Err(mismatch(
                    "it holds no compressible wall nodes, the configuration has [[geometry]]".into(),
                ));
            }
            Some(lens) => {
                let names = ["level0/wall/f", "level0/wall/a", "level0/wall/e"];
                for (name, len) in names.into_iter().zip(lens) {
                    let stored = reader.section(name)?.count;
                    if stored != len as u64 {
                        return Err(mismatch(format!(
                            "`{name}` holds {stored} values, the bodies of the configuration have {len}"
                        )));
                    }
                }
                let mut nodes = WallSlots {
                    f: vec![0; lens[0]],
                    a: vec![0.0; lens[1]],
                    e: vec![0; lens[2]],
                };
                // raw slots (u64); checkpoints before the integer path of the wall stages keep
                // f64 values, which only fp64 slots took: their bits are the slots
                let dtype = reader.section(names[0])?.dtype;
                if dtype == Dtype::F64 && self.storage == Storage::Fp64 {
                    let mut values = vec![0.0f64; lens[0]];
                    reader.read_into(names[0], &mut values[..])?;
                    for (slot, v) in nodes.f.iter_mut().zip(&values) {
                        *slot = v.to_bits();
                    }
                } else {
                    reader.read_into(names[0], &mut nodes.f[..])?;
                }
                reader.read_into(names[1], &mut nodes.a[..])?;
                reader.read_into(names[2], &mut nodes.e[..])?;
                // the integer path takes the populations of the table nodes only inside R5, as
                // those of the cells (spec 8.10)
                if self.int_arithmetic() {
                    let outside = nodes
                        .f
                        .iter()
                        .enumerate()
                        .filter(|&(i, &b)| (b as i64).unsigned_abs() > (r5_limit(i % Q) * (1u64 << 60) as f64) as u64)
                        .count();
                    if outside > 0 {
                        return Err(mismatch(format!(
                            "{outside} of the stored populations of its compressible wall nodes are above their R5 limits, outside the working range of the integer path (spec 17.9); continue it with compressible.arithmetic = \"fp64\""
                        )));
                    }
                }
                Some(nodes)
            }
        };
        // ==================== compressible wall stages: end
        // Everything was checked; from here on the state is replaced.
        self.host.set_odd(odd)?;
        self.host.f_src_bits_mut().copy_from_slice(&f);
        reader.read_into("level0/a", self.host.a_mut())?;
        reader.read_into("level0/e", self.host.e_mut())?;
        for (name, values) in snapshot_f64_mut(&mut snapshot) {
            if !values.is_empty() {
                reader.read_into(&format!("level0/open/{name}"), values)?;
            }
        }
        for (name, values) in snapshot_i64_mut(&mut snapshot) {
            if !values.is_empty() {
                reader.read_into(&format!("level0/open/{name}"), values)?;
            }
        }
        // the record belonged to the state that was replaced
        self.host.clear_range_record();
        match &mut self.device {
            Device::Cpu { .. } => self.open.restore(&snapshot)?,
            Device::Gpu { level, open, .. } => {
                level.upload_from(&self.host)?;
                level.clear_range_record()?;
                open.restore(level, &snapshot)?;
            }
        }
        // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
        if let (Some(nodes), Some(w)) = (&wall_state, &mut self.walls) {
            let level = match &mut self.device {
                Device::Cpu { .. } => WallLevel::Cpu(&mut self.host),
                Device::Gpu { level, .. } => WallLevel::Gpu(level),
            };
            w.set_slots(level, &self.params, nodes)?;
        }
        // ==================== compressible wall stages: end
        self.host_current = true;
        self.step = reader.step();
        self.force_prev = force_prev;
        self.notes.extend(notes);
        // the ramp and the schedule of the configuration, brought to the step (spec 19.3)
        self.commands.rewind();
        self.apply_commands()?;
        Ok(())
    }
}

/// The output values of a single-level box in SI units, laid out like the level
/// (`CompRun::outputs`).
struct Outputs {
    patches: Vec<PatchGeom>,
    hidden: Vec<bool>,
    /// `FLAG_FLUID`, 1 for a solid cell, `FLAG_INACTIVE` outside the box.
    flags: Vec<u8>,
    density: Vec<f64>,
    pressure: Vec<f64>,
    temperature: Vec<f64>,
    mach: Vec<f64>,
    /// Three blocks of `PATCH_CELLS` per patch.
    velocity: Vec<f64>,
    speed: Vec<f64>,
    derived: LevelFields,
}

impl Outputs {
    /// The values of `field`: a scalar, one component of a vector (as a scalar view of
    /// its block), or a whole vector (`Magnitude` holding the vector view); `None` for a
    /// field this run does not compute or that was not asked for.
    fn view(&self, field: Field) -> Option<SliceSource<'_>> {
        fn scalar(v: &[f64]) -> Option<SliceSource<'_>> {
            (!v.is_empty()).then(|| SliceSource::Scalar(FieldView::scalar(v)))
        }
        fn component(v: &[f64], a: usize) -> Option<SliceSource<'_>> {
            (!v.is_empty()).then(|| SliceSource::Component(FieldView::blocks(v, 3, a, 1), a))
        }
        fn vector(v: &[f64]) -> Option<SliceSource<'_>> {
            (!v.is_empty()).then(|| SliceSource::Magnitude(FieldView::vector(v)))
        }
        let d = &self.derived;
        match field {
            Field::Density => scalar(&self.density),
            Field::Pressure => scalar(&self.pressure),
            Field::Temperature => scalar(&self.temperature),
            Field::Velocity => vector(&self.velocity),
            Field::VelocityX => component(&self.velocity, 0),
            Field::VelocityY => component(&self.velocity, 1),
            Field::VelocityZ => component(&self.velocity, 2),
            Field::VelocityMagnitude => scalar(&self.speed),
            Field::Vorticity => vector(&d.vorticity),
            Field::VorticityX => component(&d.vorticity, 0),
            Field::VorticityY => component(&d.vorticity, 1),
            Field::VorticityZ => component(&d.vorticity, 2),
            Field::VorticityMagnitude => scalar(&d.vorticity_magnitude),
            Field::QCriterion => scalar(&d.q),
            Field::EddyViscosity => scalar(&d.eddy_viscosity),
            Field::Sensor => scalar(&d.sensor),
            Field::Schlieren => scalar(&d.schlieren),
            Field::NuTilde => scalar(&d.nu_tilde),
            Field::TurbulentKineticEnergy => scalar(&d.turbulent_energy),
            Field::SpecificDissipation => scalar(&d.specific_dissipation),
            _ => None,
        }
    }
}

/// Writes the `.vtu` file of `out` with the fields of `output.vtk.fields` it has and the local
/// Mach number (spec 16.9, 18.6). Returns the fields left out.
fn volume_of(out: &Outputs, config: &Config, path: &Path, time: f64, step: u64) -> Result<Vec<Field>, SimError> {
    let vtk = &config.output.vtk;
    let mut arrays = Vec::new();
    let mut skipped = Vec::new();
    let mut level_array = false;
    for &field in &vtk.fields {
        if field == Field::Level {
            level_array = true;
            continue;
        }
        // `Magnitude` holds a whole vector field: written as the vector
        match out.view(field) {
            Some(SliceSource::Scalar(view) | SliceSource::Component(view, _) | SliceSource::Magnitude(view)) => {
                arrays.push(CellArray::new(field.name(), view))
            }
            _ => skipped.push(field),
        }
    }
    arrays.push(CellArray::new("mach", FieldView::scalar(&out.mach[..])));
    if vtk.precision == FloatPrecision::Float32 {
        arrays = arrays.into_iter().map(CellArray::as_f32).collect();
    }
    let set = PatchSet::new(&out.patches).with_mask(vtk.mask(&out.flags)).with_hidden(&out.hidden);
    let options = VtuOptions {
        compression: vtk.compress.then_some(1),
        level_array,
        time: Some(time),
        step: Some(step),
        ..VtuOptions::default()
    };
    write_vtu(path, &set, &arrays, &options)?;
    Ok(skipped)
}

/// Draws `slice` of `out`: the fluid cells (spec 16.9).
fn slice_of(out: &Outputs, slice: &SliceConfig, time: f64, step: u64) -> Result<SliceImage, SimError> {
    let source = match slice.field {
        Field::Level => SliceSource::Level,
        // a vector field is drawn as its magnitude
        Field::Velocity => SliceSource::Magnitude(FieldView::vector(&out.velocity[..])),
        Field::Vorticity => SliceSource::Scalar(FieldView::scalar(&out.derived.vorticity_magnitude[..])),
        other => match out.view(other) {
            Some(SliceSource::Component(view, _)) | Some(SliceSource::Scalar(view)) => SliceSource::Scalar(view),
            _ => {
                return Err(SimError::Unsupported(format!(
                    "slices of the field `{}` in the compressible run",
                    other.name()
                )));
            }
        },
    };
    let title = format!(
        "{}  {} = {}  step {}  t = {:.4} s",
        slice.field.name(),
        slice.plane.name(),
        slice.position,
        step,
        time
    );
    let set = PatchSet::new(&out.patches).with_mask(CellMask::fluid_only(&out.flags)).with_hidden(&out.hidden);
    Ok(render_slice(&set, slice.plane(), &source, &slice.options(Some(title)))?)
}

// ==================== slice data: begin (spec 16.10)
/// Writes the fields of `data` on its raster to the `.vti` file `path`: the fluid cells of
/// `out`. Returns what the file holds and the fields this run does not compute, which are
/// left out. The level of the cell under each pixel is in every file.
fn slice_data_of(out: &Outputs, data: &SliceDataConfig, path: &Path, time: f64, step: u64) -> Result<(SliceDataSummary, Vec<Field>), SimError> {
    let mut arrays = Vec::new();
    let mut skipped = Vec::new();
    for &field in &data.fields {
        let name = field.name();
        match (field, out.view(field)) {
            (Field::Level, _) => {}
            // one component of a vector is a scalar view of its block
            (_, Some(SliceSource::Component(view, _))) => arrays.push(SliceArray {
                name,
                source: SliceSource::Scalar(view),
            }),
            // `Magnitude` holds a whole vector field: stored as the vector
            (_, Some(source)) => arrays.push(SliceArray { name, source }),
            (_, None) => skipped.push(field),
        }
    }
    let set = PatchSet::new(&out.patches).with_mask(CellMask::fluid_only(&out.flags)).with_hidden(&out.hidden);
    let info = SliceDataInfo {
        time: Some(time),
        step: Some(step),
        compression: data.compress.then_some(1),
    };
    let summary = write_slice_data(path, &set, data.plane(), &arrays, &data.options(), &info)?;
    Ok((summary, skipped))
}
// ==================== slice data: end

/// The derived fields `fields` asks for (spec 16.9).
fn wanted_of(fields: &[Field]) -> Wanted {
    Wanted {
        vorticity: fields.iter().any(|f| {
            matches!(
                f,
                Field::Vorticity | Field::VorticityX | Field::VorticityY | Field::VorticityZ | Field::VorticityMagnitude
            )
        }),
        q: fields.contains(&Field::QCriterion),
        eddy_viscosity: fields.contains(&Field::EddyViscosity),
        sensor: fields.contains(&Field::Sensor),
        schlieren: fields.contains(&Field::Schlieren),
        nu_tilde: fields.contains(&Field::NuTilde),
        turbulent_energy: fields.contains(&Field::TurbulentKineticEnergy),
        specific_dissipation: fields.contains(&Field::SpecificDissipation),
    }
}

/// The R5 limit of the stored value of direction `q`: 1/2 at rest, 1/2, 1/8 and 1/32 along
/// faces, edges and corners (`docs/spec/fixedpoint.md` section 9).
fn r5_limit(q: usize) -> f64 {
    let c = lbm_core::C[q];
    match c.iter().filter(|&&v| v != 0).count() {
        0 => 0.5,
        1 => 0.5,
        2 => 0.125,
        _ => 1.0 / 32.0,
    }
}

/// The body force of the integer path stays inside the working range of
/// `docs/spec/fixedpoint.md` section 9, |a| <= 1/64 per step of level 0 (the finer levels take
/// smaller steps): checked once at the start over every step of the ramp and the schedule
/// (spec 19.2). The kernel itself flags only an acceleration it cannot represent at all.
pub(crate) fn check_int_accel(commands: &CompCommands) -> Result<(), SimError> {
    const LIMIT: f64 = 1.0 / 64.0;
    let (a, step) = commands.largest_accel()?;
    if a > LIMIT {
        return Err(SimError::Invalid(format!(
            "compressible.arithmetic = \"int64\": the body force of the start-up ramp or the schedule reaches {a:.4e} per step (lattice units) at step {step}, above the limit 1/64 of the integer path (fixedpoint.md 9, spec 19.2); make startup.ramp_time, or the duration of the schedule entry, at least {:.2} times longer, or use arithmetic = \"fp64\"",
            a / LIMIT
        )));
    }
    Ok(())
}

/// The checks of the integer path that a range record names (spec 17.5).
pub fn describe_range(record: u32) -> String {
    let checks = [
        (range_bit::DENSITY, "R1 drho outside -15/16 to 5/8"),
        (range_bit::VELOCITY, "R2 a velocity component above 3/4, or a momentum above the density"),
        (range_bit::STRESS, "R3 a non-equilibrium second moment above min(1/4, 2 rho / 3)"),
        (range_bit::VISCOSITY, "R4 a collision coefficient (nu + nu_t above 3/16, bulk stress, sigma, a gradient, or a source above min(1/4, 2 rho / 3))"),
        (range_bit::VALUE, "R5 a stored value above its limit"),
        (comp::RANGE_THERMAL, "R6 a temperature ratio outside (0, 2] or an entropy variable above 3"),
    ];
    let named: Vec<&str> = checks.iter().filter(|(b, _)| record & b != 0).map(|(_, s)| *s).collect();
    let rest = record & !checks.iter().fold(0, |m, (b, _)| m | b);
    let mut text = named.join(", ");
    if rest != 0 {
        if !text.is_empty() {
            text.push_str(", ");
        }
        text.push_str(&format!("other bits {rest:#x}"));
    }
    text
}

fn storage_json(storage: Storage) -> serde_json::Value {
    match storage {
        Storage::Fp64 => json!({ "format": "fp64", "frac_bits": 0 }),
        Storage::Fx64 { frac } => json!({ "format": "fx64", "frac_bits": frac }),
    }
}

fn snapshot_f64(s: &OpenSnapshot) -> [(&'static str, &[f64]); 3] {
    [
        ("integral", &s.integral),
        ("edge_tally", &s.edge_tally),
        ("band_tally", &s.band_tally),
    ]
}

fn snapshot_i64(s: &OpenSnapshot) -> [(&'static str, &[i64]); 2] {
    [("edge_energy", &s.edge_energy), ("band_energy", &s.band_energy)]
}

fn snapshot_f64_mut(s: &mut OpenSnapshot) -> [(&'static str, &mut [f64]); 3] {
    [
        ("integral", &mut s.integral),
        ("edge_tally", &mut s.edge_tally),
        ("band_tally", &mut s.band_tally),
    ]
}

fn snapshot_i64_mut(s: &mut OpenSnapshot) -> [(&'static str, &mut [i64]); 2] {
    [("edge_energy", &mut s.edge_energy), ("band_energy", &mut s.band_energy)]
}

// ------------------------------------------------------------------------------ the run

/// How a compressible run ended.
pub struct CompOutcome<C = CompRun> {
    /// Why the run stopped, with the checkpoint written for it.
    pub finalised: Finalised,
    pub first_step: u64,
    pub last_step: u64,
    /// True when the run ended because a value was no longer finite, or because the
    /// integer path left its working range.
    pub diverged: bool,
    /// The samples of this run, oldest first.
    pub history: Vec<CompSample>,
    pub wall_seconds: f64,
    /// Million cell updates per wall-clock second over this run, output included.
    pub mlups: f64,
    /// The state at the last step.
    pub run: C,
}

/// What the time loop ([`run`], [`run_pool`]) needs of a compressible case: the single level
/// ([`CompRun`]) or the levels on the AMR pool ([`pool::CompPoolRun`]).
pub trait CompCase {
    fn step(&mut self) -> Result<(), SimError>;
    fn step_count(&self) -> u64;
    /// Simulated time in s.
    fn time(&self) -> f64;
    fn units(&self) -> &CompUnits;
    /// Fluid cells per level.
    fn cells_per_level(&self) -> Vec<u64>;
    /// Cell updates of one step (level `l` steps `2^l` times).
    fn cell_updates(&self) -> f64;
    fn device_name(&self) -> String;
    fn host_memory_bytes(&self) -> u64;
    fn gpu_memory_bytes(&self) -> Result<u64, SimError>;
    fn int_arithmetic(&self) -> bool;
    /// The range record of the integer path since the start (0 on the other paths).
    fn range_record(&mut self) -> Result<u32, SimError>;
    fn sample(&mut self) -> Result<CompSample, SimError>;
    fn counters(&mut self) -> Result<Counters, SimError>;
    fn write_volume(&mut self, config: &Config, path: &Path) -> Result<Vec<Field>, SimError>;
    fn render_slice(&mut self, slice: &SliceConfig, config: &Config) -> Result<SliceImage, SimError>;
    fn write_slice_data(&mut self, data: &SliceDataConfig, config: &Config, path: &Path) -> Result<(SliceDataSummary, Vec<Field>), SimError>;
    fn write_checkpoint(&mut self, store: &CheckpointStore, config: &Config, diverged: bool) -> Result<CheckpointInfo, SimError>;
    fn restore(&mut self, path: &Path) -> Result<(), SimError>;
    fn flush(&mut self) -> Result<(), SimError>;
    /// Lines that describe the case at the start of a run.
    fn describe(&self, config: &Config) -> Vec<String>;
    /// Work between steps after the outputs of the step (the regrids of the pool).
    fn between_steps(&mut self, _config: &Config, _layout: &OutputLayout, _log: &mut dyn FnMut(String)) -> Result<(), SimError> {
        Ok(())
    }
    /// Lines for the log since the last call (what a resume found, `docs/spec/force.md` 3).
    fn take_notes(&mut self) -> Vec<String> {
        Vec::new()
    }
    /// One line on where the steps since the last call spent their time, device by device
    /// (`amr_pool.md` 14.33); `None` where nothing is measured.
    fn step_times(&mut self) -> Option<String> {
        None
    }
    // ==================== wall forces: begin (amr_pool.md 14.34)
    /// The force on the bodies (`[output.forces]`); `None` where the case has no bodies or
    /// does not compute it.
    fn forces(&mut self, _config: &Config) -> Result<Option<pool::BodyForces>, SimError> {
        Ok(None)
    }
    /// The wall surface to `path` (`[output.surface]`): the triangles and the fields written,
    /// `None` where the case has no bodies or does not write it.
    fn write_surface(
        &mut self,
        _config: &Config,
        _path: &Path,
    ) -> Result<Option<(usize, Vec<lbm_io::config::SurfaceField>)>, SimError> {
        Ok(None)
    }
    // ==================== wall forces: end
}

impl CompCase for CompRun {
    fn step(&mut self) -> Result<(), SimError> {
        CompRun::step(self)
    }
    fn step_count(&self) -> u64 {
        CompRun::step_count(self)
    }
    fn time(&self) -> f64 {
        CompRun::time(self)
    }
    fn units(&self) -> &CompUnits {
        CompRun::units(self)
    }
    fn cells_per_level(&self) -> Vec<u64> {
        vec![self.cells()]
    }
    fn cell_updates(&self) -> f64 {
        self.cells() as f64
    }
    fn device_name(&self) -> String {
        CompRun::device_name(self)
    }
    fn host_memory_bytes(&self) -> u64 {
        CompRun::host_memory_bytes(self)
    }
    fn gpu_memory_bytes(&self) -> Result<u64, SimError> {
        CompRun::gpu_memory_bytes(self)
    }
    fn int_arithmetic(&self) -> bool {
        CompRun::int_arithmetic(self)
    }
    fn range_record(&mut self) -> Result<u32, SimError> {
        CompRun::range_record(self)
    }
    fn sample(&mut self) -> Result<CompSample, SimError> {
        CompRun::sample(self)
    }
    fn counters(&mut self) -> Result<Counters, SimError> {
        CompRun::counters(self)
    }
    fn write_volume(&mut self, config: &Config, path: &Path) -> Result<Vec<Field>, SimError> {
        CompRun::write_volume(self, config, path)
    }
    fn render_slice(&mut self, slice: &SliceConfig, config: &Config) -> Result<SliceImage, SimError> {
        CompRun::render_slice(self, slice, config)
    }
    fn write_slice_data(&mut self, data: &SliceDataConfig, config: &Config, path: &Path) -> Result<(SliceDataSummary, Vec<Field>), SimError> {
        CompRun::write_slice_data(self, data, config, path)
    }
    fn write_checkpoint(&mut self, store: &CheckpointStore, config: &Config, diverged: bool) -> Result<CheckpointInfo, SimError> {
        CompRun::write_checkpoint(self, store, config, diverged)
    }
    fn restore(&mut self, path: &Path) -> Result<(), SimError> {
        CompRun::restore(self, path)
    }
    fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }
    fn flush(&mut self) -> Result<(), SimError> {
        CompRun::flush(self)
    }
    fn describe(&self, config: &Config) -> Vec<String> {
        let units = self.units();
        let n = self.box_dims();
        let tables = self.tables();
        let mut lines = vec![format!(
            "compressible case `{}`: {} x {} x {} cells on the {} ({} patches with the boundary layer), dx0 = {} m, dt0 = {:e} s",
            config.case.name,
            n[0],
            n[1],
            n[2],
            self.device_name(),
            self.patches(),
            units.dx0,
            units.dt0
        )];
        lines.push(describe_gas(config, units));
        lines.push(format!(
            "open boundaries: {} boundary cells, {} boundary faces, {} edge patches, {} band patches (spec 16.2)",
            tables.ghosts().len(),
            tables.ghost_faces().len(),
            tables.edge_patches().len(),
            tables.band_patches().len()
        ));
        lines
    }
}

/// The line about the gas and the lattice of a compressible case.
fn describe_gas(config: &Config, units: &CompUnits) -> String {
    format!(
        "Mach {:.4}, Re = {:.6}, gamma = {}, theta_inf = {} (lattice speed of sound {:.4}, lattice velocity {:.4}), lattice viscosity {:.4e}, sigma = {}, WALE constant {}",
        units.mach,
        units.reynolds,
        units.gamma,
        units.theta,
        units.lattice_sound_speed,
        units.lattice_velocity,
        units.lattice_viscosity0,
        config.collision.sigma,
        config.collision.wale_constant
    )
}

const HISTORY_HEADER: &str = "step,time_s,mass_change_kg,momentum_x_kg_m_s,momentum_y_kg_m_s,momentum_z_kg_m_s,total_energy_j,cells_without_energy,temperature_min_k,temperature_max_k,mach_max";

fn history_line(s: &CompSample, u: &CompUnits) -> String {
    let kg = u.density * u.dx0.powi(3);
    let vs = u.velocity_scale();
    format!(
        "{},{:e},{:e},{:e},{:e},{:e},{:e},{},{:e},{:e},{:e}",
        s.step,
        s.time,
        s.mass * kg,
        s.momentum[0] * kg * vs,
        s.momentum[1] * kg * vs,
        s.momentum[2] * kg * vs,
        s.energy * kg * vs * vs,
        s.cells_without_energy,
        u.temperature_of(s.theta_min),
        u.temperature_of(s.theta_max),
        s.mach_max
    )
}

/// `forces.csv` (`[output.forces]`, `amr_pool.md` 14.34).
const FORCES_HEADER: &str = "step,time_s,force_x_n,force_y_n,force_z_n,moment_x_n_m,moment_y_n_m,moment_z_n_m,drag_coefficient,lift_coefficient,pitching_moment_coefficient";

const FACES_HEADER: &str = "step,time_s,mass_in_xmin_kg,mass_in_xmax_kg,mass_in_ymin_kg,mass_in_ymax_kg,mass_in_zmin_kg,mass_in_zmax_kg,mass_in_layers_kg,energy_in_xmin_j,energy_in_xmax_j,energy_in_ymin_j,energy_in_ymax_j,energy_in_zmin_j,energy_in_zmax_j,energy_in_layers_j";

/// Mass and total energy that entered through each face and from the layers since the
/// start (spec 14.5), in kg and J.
fn faces_line(c: &Counters, step: u64, time: f64, u: &CompUnits) -> String {
    let kg = u.density * u.dx0.powi(3);
    let joule = kg * u.velocity_scale() * u.velocity_scale();
    let all: Vec<&Tally> = c.faces.iter().chain(std::iter::once(&c.absorbed)).collect();
    let mut line = format!("{step},{time:e}");
    for t in &all {
        line += &format!(",{:e}", t.mass.value() * kg + 0.0);
    }
    for t in &all {
        line += &format!(",{:e}", t.energy as f64 * (-ENERGY_FRAC as f64).exp2() * joule + 0.0);
    }
    line
}

/// Opens a file of one line per step (the first column) under `header`, keeping the lines
/// of an earlier run up to `step`, where this one starts (as `crate::run` does).
fn open_series(path: &Path, header: &str, step: u64) -> Result<std::fs::File, SimError> {
    let mut text = String::from(header);
    text.push('\n');
    if step > 0
        && let Ok(old) = std::fs::read_to_string(path)
    {
        for line in old.lines().skip(1) {
            let kept = line
                .split(',')
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .is_some_and(|s| s <= step);
            if kept {
                text.push_str(line);
                text.push('\n');
            }
        }
    }
    std::fs::write(path, text).map_err(SimError::io(path))?;
    std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(SimError::io(path))
}

/// Moves checkpoints of steps after `step`, left by an earlier run that this one repeats,
/// into `replaced/` (as `crate::run` does).
fn set_aside_later_checkpoints(store: &CheckpointStore, step: u64) -> Result<Vec<PathBuf>, SimError> {
    let mut moved = Vec::new();
    for (checkpoint_step, path) in store.list()? {
        if checkpoint_step <= step {
            continue;
        }
        let directory = store.dir().join("replaced");
        std::fs::create_dir_all(&directory).map_err(SimError::io(&directory))?;
        let Some(name) = path.file_name() else { continue };
        let target = directory.join(name);
        if target.exists() {
            std::fs::remove_file(&target).map_err(SimError::io(&target))?;
        }
        std::fs::rename(&path, &target).map_err(SimError::io(&path))?;
        moved.push(target);
    }
    if !moved.is_empty() {
        let pointer = store.pointer_path();
        if pointer.exists() {
            std::fs::remove_file(&pointer).map_err(SimError::io(&pointer))?;
        }
    }
    Ok(moved)
}

fn describe(s: &CompSample, u: &CompUnits, mlups: f64) -> String {
    format!(
        "step {}  t = {:.5e} s  mass {:+.3e} kg  energy {:.6e} J  T {:.1} .. {:.1} K  max Mach {:.3}  {mlups:.1} MLUPS",
        s.step,
        s.time,
        s.mass * u.density * u.dx0.powi(3),
        s.energy * u.density * u.dx0.powi(3) * u.velocity_scale().powi(2),
        u.temperature_of(s.theta_min),
        u.temperature_of(s.theta_max),
        s.mach_max
    )
}

/// Runs the compressible case at `config_path` until it is stopped. `log` receives one
/// line per event.
pub fn run(
    config_path: &Path,
    options: RunOptions,
    log: &mut dyn FnMut(String),
) -> Result<CompOutcome, SimError> {
    // before anything of the run is started: a build with CUDA that finds no CUDA device
    options.sim.owner.on_this_machine()?;
    let control = start_control(config_path, &options, log)?;
    if control.config().max_level() > 0 {
        return Err(SimError::Invalid(
            "amr.max_level > 0: the compressible run with refinement is `lbm_sim::comp::run_pool` (spec 18.1)".into(),
        ));
    }
    // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
    let config_dir = config_path.parent().unwrap_or(Path::new("."));
    let sim = CompRun::new_in(
        control.config(),
        options.sim.owner,
        options.sim.cpu_threads,
        config_dir,
    )?;
    if let Some(bodies) = sim.bodies_summary() {
        log(format!("bodies: {bodies}"));
    }
    // ==================== compressible wall stages: end
    log(format!("start: {}", sim.commands().describe()));
    for line in sim.initial_summary() {
        log(line.clone());
    }
    drive(control, sim, &options, log)
}

/// The compressible case at `path` runs on several levels (`amr.max_level > 0`, spec 18.1):
/// [`run_pool`] runs it, [`run`] the single level. False for a file that does not load.
pub fn uses_pool(path: &Path) -> bool {
    Config::load(path).is_ok_and(|c| c.compressible.is_some() && c.max_level() > 0)
}

/// [`run`] for a case with refinement: the levels on the AMR pool (spec 18).
pub fn run_pool(
    config_path: &Path,
    options: RunOptions,
    log: &mut dyn FnMut(String),
) -> Result<CompOutcome<pool::CompPoolRun>, SimError> {
    // before anything of the run is started: a build with CUDA that finds no CUDA device
    options.sim.owner.on_this_machine()?;
    let control = start_control(config_path, &options, log)?;
    // ==================== compressible pool walls: begin (amr_pool.md 14.26)
    let config_dir = config_path.parent().unwrap_or(Path::new("."));
    let sim = pool::CompPoolRun::new_in(control.config(), options.sim.owner, options.sim.cpu_threads, config_dir)?;
    // ==================== compressible pool walls: end
    log(format!("start: {}", sim.commands().describe()));
    for line in sim.initial_summary() {
        log(line.clone());
    }
    drive(control, sim, &options, log)
}

/// The run control of the case at `config_path`, its lints logged.
fn start_control(config_path: &Path, options: &RunOptions, log: &mut dyn FnMut(String)) -> Result<RunControl, SimError> {
    let control = RunControl::start(config_path, options.control.clone())?;
    for lint in control.config().lints() {
        log(format!("note: {lint}"));
    }
    Ok(control)
}

/// The size of a checkpoint and the time it took since `since`, for the run log
/// (`amr_pool.md` 14.54).
fn written_in(info: &CheckpointInfo, since: Instant) -> String {
    format!(", {:.2} GiB in {:.1} s", info.bytes as f64 / (1u64 << 30) as f64, since.elapsed().as_secs_f64())
}

/// The time loop of a compressible case: history, face counters, volume files, slices,
/// checkpoints, the stops of `control`, and the final checkpoint.
fn drive<C: CompCase>(
    mut control: RunControl,
    mut sim: C,
    options: &RunOptions,
    log: &mut dyn FnMut(String),
) -> Result<CompOutcome<C>, SimError> {
    let layout: OutputLayout = control.layout().clone();
    let store = CheckpointStore::new(layout.checkpoint_dir());
    let mut pvd = PvdIndex::open(layout.pvd_path())?;
    let units = *sim.units();
    for line in sim.describe(control.config()) {
        log(line);
    }
    if sim.int_arithmetic() {
        log("arithmetic: the integer path (spec 17); the run stops at the first step that leaves its working range".to_string());
    } else {
        log("arithmetic: fp64 (spec 17.10: [storage] or compressible.energy keeps it, or it was asked for); the integer path runs on fx64 slots with 60 fractional bits and the total energy".to_string());
    }
    // ==================== placement: begin (amr_pool.md 14.39, C-D49)
    // what the start has to say: the memory of the devices and the pools made from it
    for line in sim.take_notes() {
        log(line);
    }
    // ==================== placement: end
    if let Some(checkpoint) = control.restart_checkpoint()? {
        sim.restore(&checkpoint.path)?;
        pvd.truncate_after(sim.time());
        log(format!(
            "continuing from {} (step {}, t = {} s)",
            checkpoint.path.display(),
            sim.step_count(),
            sim.time()
        ));
        for line in sim.take_notes() {
            log(line);
        }
    }
    let first_step = sim.step_count();
    for path in set_aside_later_checkpoints(&store, first_step)? {
        log(format!(
            "a checkpoint of an earlier run lies after step {first_step}, where this run starts; it was moved to {}",
            path.display()
        ));
    }
    let cells = sim.cell_updates();
    let sample_interval = {
        let config = control.config();
        let convective = config.reference.length / config.reference.velocity / units.dt0;
        options
            .sample_interval
            .unwrap_or_else(|| convective.round().max(1.0) as u64)
            .max(1)
    };
    let mut history_file = open_series(&history_path(&layout), HISTORY_HEADER, first_step)?;
    let mut faces_file = open_series(&faces_path(&layout), FACES_HEADER, first_step)?;
    // ==================== wall forces: begin (amr_pool.md 14.34)
    let forces_path = layout.root().join("forces.csv");
    // opened with the first row or file: both intervals can be set while the run goes on
    let mut forces_file = None;
    let mut surface_pvd = None;
    let start_time = sim.time();
    let mut forces_reported = false;
    let mut surface_reported = false;
    // ==================== wall forces: end
    let mut history = Vec::new();
    if first_step == 0 {
        let initial = sim.sample()?;
        writeln!(history_file, "{}", history_line(&initial, &units))
            .map_err(SimError::io(history_path(&layout)))?;
        let counters = sim.counters()?;
        writeln!(faces_file, "{}", faces_line(&counters, 0, 0.0, &units))
            .map_err(SimError::io(faces_path(&layout)))?;
        history.push(initial);
    }

    let started = Instant::now();
    let mut interval_start = (Instant::now(), first_step);
    let mut mlups = 0.0;
    let mut diverged = false;
    let gpu_memory = sim.gpu_memory_bytes()?;
    let progress = |sim: &C, mlups: f64| Progress {
        step: sim.step_count(),
        time: sim.time(),
        cells_per_level: sim.cells_per_level(),
        mlups,
        host_memory_bytes: sim.host_memory_bytes(),
        gpu_memory_bytes: vec![gpu_memory],
        extra: json!({ "solver": WRITER, "device": sim.device_name() }),
    };
    let mut skipped_reported = false;
    // the slice data files whose left-out fields were said
    let mut slice_data_reported: Vec<String> = Vec::new();

    loop {
        for action in control.poll(&progress(&sim, mlups)) {
            match action {
                Action::ConfigChanged { .. } => {
                    log(action.to_string());
                    log("the compressible run reads the run limits and output intervals of the new configuration; the values of faces and of the fluid stay as they were".to_string());
                }
                Action::Checkpoint(request) => {
                    let since = Instant::now();
                    let written = sim
                        .write_checkpoint(&store, control.config(), false)
                        .map_err(|e| e.to_string());
                    if let Ok(info) = &written {
                        log(format!("checkpoint on request: {}{}", info.path.display(), written_in(info, since)));
                    }
                    control.complete_checkpoint(request, written);
                }
                Action::Slice(request) => {
                    let drawn = sim
                        .render_slice(&request.slice, control.config())
                        .map_err(|e| e.to_string())
                        .and_then(|image| {
                            image.write_png(&request.path).map_err(|e| e.to_string())?;
                            Ok(SliceDone::new(&request.path, &image))
                        });
                    log(format!("slice on request: {}", request.path.display()));
                    control.complete_slice(request, drawn);
                }
                other => log(other.to_string()),
            }
        }
        if let Some(reason) = control.should_stop() {
            log(format!("stopping at step {}: {reason}", sim.step_count()));
            break;
        }
        if control.is_paused() {
            sim.flush()?;
            control.idle(Duration::from_millis(50));
            continue;
        }

        sim.step()?;
        let step = sim.step_count();
        let record = sim.range_record()?;
        if record != 0 {
            // the state of this step is not valid: no files of it but the marked checkpoint
            diverged = true;
            control.request_stop(format!(
                "the integer path left its working range at step {step}: {}; the checkpoint of this state is marked as diverged; an earlier checkpoint can continue with compressible.arithmetic = \"fp64\"",
                describe_range(record)
            ));
            continue;
        }
        let config = control.config();
        if due(step, config.output.vtk.interval) {
            let path = layout.vtu_path(step);
            let skipped = sim.write_volume(config, &path)?;
            if !skipped.is_empty() && !skipped_reported {
                let names: Vec<&str> = skipped.iter().map(|f| f.name()).collect();
                log(format!(
                    "output.vtk.fields: {} are not computed by the compressible run and are left out",
                    names.join(", ")
                ));
                skipped_reported = true;
            }
            pvd.add(sim.time(), &pvd.relative(&path))?;
        }
        // ==================== wall forces: begin (amr_pool.md 14.34)
        if due(step, config.output.forces.interval) {
            let file = match forces_file.as_mut() {
                Some(file) => file,
                None => forces_file.insert(open_series(&forces_path, FORCES_HEADER, first_step)?),
            };
            match sim.forces(config)? {
                Some(f) => writeln!(
                    file,
                    "{step},{:e},{:e},{:e},{:e},{:e},{:e},{:e},{:e},{:e},{:e}",
                    sim.time(),
                    f.force[0],
                    f.force[1],
                    f.force[2],
                    f.moment[0],
                    f.moment[1],
                    f.moment[2],
                    f.drag,
                    f.lift,
                    f.pitch
                )
                .map_err(SimError::io(&forces_path))?,
                None if !forces_reported => {
                    log("output.forces: the case has no bodies or does not compute the force on them; no rows are written".to_string());
                    forces_reported = true;
                }
                None => {}
            }
        }
        if due(step, config.output.surface.interval) {
            let index = match surface_pvd.as_mut() {
                Some(index) => index,
                None => {
                    let index = surface_pvd.insert(PvdIndex::open(layout.surface_pvd_path())?);
                    index.truncate_after(start_time);
                    index
                }
            };
            let path = layout.surface_path(step);
            match sim.write_surface(config, &path)? {
                Some((_, written)) => {
                    let left: Vec<&str> = config
                        .output
                        .surface
                        .fields
                        .iter()
                        .filter(|f| !written.contains(f))
                        .map(|f| f.name())
                        .collect();
                    if !left.is_empty() && !surface_reported {
                        log(format!(
                            "output.surface.fields: {} are not computed by the compressible run (adiabatic walls) and are left out",
                            left.join(", ")
                        ));
                    }
                    surface_reported = true;
                    index.add(sim.time(), &index.relative(&path))?;
                }
                None if !surface_reported => {
                    log("output.surface: the case has no bodies or does not write their wall; no files are written".to_string());
                    surface_reported = true;
                }
                None => {}
            }
        }
        // ==================== wall forces: end
        // the time the images take is said: the devices do not step meanwhile
        let (slices_since, mut slices_drawn) = (Instant::now(), 0);
        for slice in &config.output.slice {
            if due(step, slice.interval) {
                match sim.render_slice(slice, config) {
                    Ok(image) => {
                        image.write_png(&layout.slice_path(&slice.name, step))?;
                        image.write_png(&layout.slice_latest_path(&slice.name))?;
                        slices_drawn += 1;
                    }
                    Err(error) => log(format!("slice `{}` not written: {error}", slice.name)),
                }
            }
        }
        if slices_drawn > 0 {
            log(format!("slices of step {step}: {slices_drawn} images in {:.1} s", slices_since.elapsed().as_secs_f64()));
        }
        // ==================== slice data: begin (spec 16.10)
        let (data_since, mut data_files, mut data_bytes) = (Instant::now(), 0, 0u64);
        for data in &config.output.slice_data {
            if due(step, data.interval) {
                match sim.write_slice_data(data, config, &layout.slice_data_path(&data.name, step)) {
                    Ok((summary, skipped)) => {
                        data_files += 1;
                        data_bytes += summary.bytes;
                        if !skipped.is_empty() && !slice_data_reported.contains(&data.name) {
                            let names: Vec<&str> = skipped.iter().map(|f| f.name()).collect();
                            log(format!(
                                "output.slice_data `{}`: {} are not computed by the compressible run and are left out",
                                data.name,
                                names.join(", ")
                            ));
                            slice_data_reported.push(data.name.clone());
                        }
                    }
                    Err(error) => log(format!("slice data `{}` not written: {error}", data.name)),
                }
            }
        }
        if data_files > 0 {
            log(format!(
                "slice data of step {step}: {data_files} files, {:.1} MiB in {:.1} s",
                data_bytes as f64 / (1u64 << 20) as f64,
                data_since.elapsed().as_secs_f64()
            ));
        }
        // ==================== slice data: end
        if due(step, config.checkpoint.interval) {
            let since = Instant::now();
            let info = sim.write_checkpoint(&store, config, false)?;
            log(format!("checkpoint: {}{}", info.path.display(), written_in(&info, since)));
            control.checkpoint_written(&info);
        }
        if due(step, sample_interval) {
            let sample = sim.sample()?;
            let (since, from) = interval_start;
            mlups = cells * (step - from) as f64 / since.elapsed().as_secs_f64().max(1e-9) / 1e6;
            interval_start = (Instant::now(), step);
            log(describe(&sample, &units, mlups));
            if let Some(line) = sim.step_times() {
                log(line);
            }
            writeln!(history_file, "{}", history_line(&sample, &units))
                .map_err(SimError::io(history_path(&layout)))?;
            let counters = sim.counters()?;
            writeln!(faces_file, "{}", faces_line(&counters, step, sample.time, &units))
                .map_err(SimError::io(faces_path(&layout)))?;
            history.push(sample);
            if !sample.finite {
                diverged = true;
                control.request_stop(format!(
                    "a density, velocity or temperature is not finite or not positive at step {step}; the checkpoint of this state is marked as diverged"
                ));
                continue;
            }
        }
        sim.between_steps(control.config(), &layout, log)?;
    }

    sim.flush()?;
    let wall_seconds = started.elapsed().as_secs_f64();
    let last_step = sim.step_count();
    let overall = cells * (last_step - first_step) as f64 / wall_seconds.max(1e-9) / 1e6;
    let config = control.config().clone();
    let since = Instant::now();
    let finalised = control
        .finalise(&progress(&sim, overall), |_reason| {
            sim.write_checkpoint(&store, &config, diverged)
        })
        .map_err(|e| SimError::Finalise(e.to_string()))?;
    log(format!(
        "final checkpoint: {} (step {}){}",
        finalised.checkpoint.path.display(),
        finalised.checkpoint.step,
        written_in(&finalised.checkpoint, since)
    ));
    Ok(CompOutcome {
        finalised,
        first_step,
        last_step,
        diverged,
        history,
        wall_seconds,
        mlups: overall,
        run: sim,
    })
}
