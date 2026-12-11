//! The state of a run and one time step of it.
//!
//! A [`Simulation`] holds the grid, one [`Level`] of buffers per refinement level and the
//! devices. A step runs phase (a) and phase (b) of `docs/DESIGN.md` section 4.3 and swaps
//! the distribution buffers. A level that the two devices share is stepped by
//! [`crate::split::Shared`] in the overlapped order of section 7.2; a level that one
//! device owns runs the phases as work items ([`crate::device::Work`]). The place where
//! values will cross a level border (milestone 5) is marked in [`Simulation::step`].
//!
//! The host buffers of a level are the working buffers of the CPU device. For the patches
//! of the GPU they are staging memory: [`Simulation::sync_macros`] and
//! [`Simulation::sync_distributions`] bring them up to date for output, diagnostics and
//! checkpoints.
//!
//! Which device owns a patch does not change a result: the cut of a shared level may sit
//! anywhere and may move between any two steps ([`Simulation::move_split`]), and the
//! distributions stay those of a run on one device, bit for bit.

use std::borrow::Cow;

use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, MACRO, NBR, PATCH_CELLS, Q, macro_index};
use lbm_io::Config;
use lbm_io::config::{StorageFormat, Units};
use lbm_kernels::{CpuStepper, DeviceCounters, GpuLevel, HostLevel, Params, StepCounters, Storage};
use lbm_mesh::Partition;

use crate::balance::{BalanceEvent, BalanceSettings, BalanceTuning, Balancer};
use crate::boundary::DomainBoundary;
use crate::device::{DEVICE_CPU, DEVICE_GPU, Device, Owner, Work, level_work};
use crate::error::SimError;
use crate::grid::Grid;
use crate::open::{BoundaryCounters, FaceValues, OpenLevel, Placement, face_values};
use crate::ramp::Commands;
use crate::split::{CpuPart, ExchangeSizes, NoHooks, Recut, Shared, StepHooks, Tuning};
use crate::time_velocity::TimeVelocity;

/// Share of the patches of a level the GPU starts with when the two devices share it and
/// nothing else is asked for. The load balancing takes it from there.
pub const DEFAULT_GPU_SHARE: f64 = 0.85;

/// How a [`Simulation`] is set up beyond what the configuration file says. These are
/// choices of the test code and of the environment, not of the user of a case file.
#[derive(Clone, Debug, PartialEq)]
pub struct SimOptions {
    /// Which devices step the grid (see [`crate::device`]).
    pub owner: Owner,
    /// Threads of the CPU device; `None` takes `devices.cpu_threads` of the configuration.
    /// Where that is 0, a run on both devices takes three quarters of the logical cores
    /// (`docs/reports/kernel_bench.md` section 8.5: the host thread that feeds the GPU
    /// needs a core that is not stepping patches) and a run on the CPU alone all of them.
    pub cpu_threads: Option<usize>,
    /// Share of the patches of every level the GPU starts with when both devices step
    /// the grid; `None` is [`DEFAULT_GPU_SHARE`]. Both devices keep at least one patch.
    pub gpu_share: Option<f64>,
    /// Whether patches move between the devices from measured step times; `None` takes
    /// `devices.balance.enabled` of the configuration.
    pub balance: Option<bool>,
    /// The constants of the load balancing that the configuration does not carry.
    pub balance_tuning: BalanceTuning,
    /// The order of a step on a shared level.
    pub tuning: Tuning,
    /// Steps queued on the GPU before the solver waits for the device.
    pub gpu_queue: u32,
    /// A box of solid cells at rest inside the domain, `[lower, upper)` in cells of level
    /// 0 counted from the lower corner of the domain. A stand-in for a body in
    /// experiments until `[[geometry]]` is supported.
    pub solid_box: Option<[[i64; 3]; 2]>,
    /// The walls of a step take the commanded velocity at the end of the step instead of
    /// its middle. Half a step ahead of the fluid; for measuring what the mid-step rule
    /// of `docs/DESIGN.md` section 4.9 is worth.
    pub wall_at_step_end: bool,
}

impl Default for SimOptions {
    fn default() -> Self {
        SimOptions {
            owner: Owner::Both,
            cpu_threads: None,
            gpu_share: None,
            balance: None,
            balance_tuning: BalanceTuning::default(),
            tuning: Tuning::default(),
            gpu_queue: 8,
            solid_box: None,
            wall_at_step_end: false,
        }
    }
}

/// Flag of a solid cell at rest: row 0 of the wall-velocity table.
const FLAG_SOLID_AT_REST: u8 = 1;

impl SimOptions {
    /// The defaults, with the owner taken from [`crate::device::OWNER_ENV`].
    pub fn from_env() -> Result<SimOptions, SimError> {
        Ok(SimOptions {
            owner: Owner::from_env()?,
            ..SimOptions::default()
        })
    }
}

/// The buffers of one level and what steps them.
pub(crate) struct Level {
    pub host: HostLevel,
    /// The level on the GPU, when the GPU owns all of it.
    pub gpu: Option<GpuLevel>,
    /// The GPU's part and the exchange, when the two devices share the level.
    pub shared: Option<Shared>,
    pub params: Params,
    pub work: Vec<Work>,
    pub fluid_cells: u64,
    /// The flags as the domain sees them: the boundary cells of open faces and symmetry
    /// planes, which the kernels step as fluid, are inactive here.
    pub view_flags: Vec<u8>,
    /// Open faces, symmetry planes and absorbing layers.
    pub open: Option<OpenLevel>,
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
    /// Wall nodes of the bodies inside the domain (`[[geometry]]`).
    pub walls: Option<crate::wall::Walls>,
    // ==================== wall nodes: end
    /// The body force the stored distributions of the level carry (`docs/spec/force.md` 2.1,
    /// 4): that of the level's last step, zero before the first.
    pub force_prev: lbm_kernels::force::Force,
}

impl Level {
    /// The buffers of the level on the GPU, whole or in part.
    fn on_gpu(&mut self) -> Option<&mut GpuLevel> {
        match &mut self.shared {
            Some(shared) => Some(shared.gpu_mut()),
            None => self.gpu.as_mut(),
        }
    }

    /// Patches `0..n` of the level that the GPU owns.
    fn gpu_owned(&self) -> usize {
        match (&self.shared, &self.gpu) {
            (Some(shared), _) => shared.split(),
            (None, Some(_)) => self.host.n_patches(),
            (None, None) => 0,
        }
    }

    /// Cuts the tables of the open boundaries for the current owner of each patch.
    fn attach_open(&mut self) -> Result<(), SimError> {
        let n = self.host.n_patches();
        let owned = self.gpu_owned();
        let Level {
            host,
            gpu,
            shared,
            open,
            ..
        } = self;
        let Some(open) = open else {
            return Ok(());
        };
        let nbr = host.nbr();
        match shared {
            Some(shared) => {
                let (g_border, c_border) = shared.border_sets();
                let (g_border, c_border) = (g_border.to_vec(), c_border.to_vec());
                let copies = shared.copies().to_vec();
                let place = Placement {
                    split: owned,
                    copies: &copies,
                    gpu_border: &g_border,
                    cpu_border: &c_border,
                };
                open.attach(Some(shared.gpu_mut()), n, nbr, &place)
            }
            None => {
                let place = Placement {
                    split: owned,
                    copies: &[],
                    gpu_border: &[],
                    cpu_border: &[],
                };
                open.attach(gpu.as_mut(), n, nbr, &place)
            }
        }
    }

    /// The time integrals of the matched layers of the level (`OpenLevel::pml_state`);
    /// `None` without matched layers.
    fn pml_state(&mut self) -> Result<Option<Vec<f64>>, SimError> {
        let Level {
            gpu, shared, open, ..
        } = self;
        let Some(open) = open else {
            return Ok(None);
        };
        if open.matched_cells() == 0 {
            return Ok(None);
        }
        let device = match shared {
            Some(shared) => Some(shared.gpu_mut()),
            None => gpu.as_mut(),
        };
        open.pml_state(device).map(Some)
    }

    /// Replaces the time integrals of the matched layers of the level; `None` sets them to
    /// zero.
    fn set_pml_state(&mut self, values: Option<&[f64]>) -> Result<(), SimError> {
        let Level {
            gpu, shared, open, ..
        } = self;
        let Some(open) = open else {
            return Ok(());
        };
        let device = match shared {
            Some(shared) => Some(shared.gpu_mut()),
            None => gpu.as_mut(),
        };
        match values {
            Some(values) => open.set_pml_state(device, values),
            None => {
                let zeros = vec![0.0; open.pml_len()];
                open.set_pml_state(device, &zeros)
            }
        }
    }

    fn detach_open(&mut self) -> Result<(), SimError> {
        let Level {
            gpu, shared, open, ..
        } = self;
        if let Some(open) = open {
            let device = match shared {
                Some(shared) => Some(shared.gpu_mut()),
                None => gpu.as_mut(),
            };
            open.detach(device)?;
        }
        Ok(())
    }
}

/// The flags of a level as the domain sees them ([`Level::view_flags`]).
fn view_flags(grid: &Grid, level: usize, flags: &[u8]) -> Vec<u8> {
    flags
        .iter()
        .enumerate()
        .map(|(index, &flag)| {
            let x = grid.cell_position(level, index / PATCH_CELLS, index % PATCH_CELLS);
            if flag == FLAG_FLUID && grid.outside(level, x) != [0; 3] {
                FLAG_INACTIVE
            } else {
                flag
            }
        })
        .collect()
}

/// Means of the counters of the steps of a shared level since they were last taken
/// ([`Simulation::take_device_report`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeviceReport {
    /// Steps without device timers, and the mean of their host-side times in seconds:
    /// wall clock of the step, compute time of the CPU, time the CPU waited for the GPU.
    pub untimed_steps: u64,
    pub wall: f64,
    pub cpu_compute: f64,
    pub cpu_wait: f64,
    /// Steps with device timers and the means over them. The three timers of a device
    /// are compute, transfer (its data on the bus, overlapped with computing) and wait.
    pub timed_steps: u64,
    pub timed: StepCounters,
}

#[derive(Clone, Copy, Default)]
struct DeviceTotals {
    untimed_steps: u64,
    wall: f64,
    cpu_compute: f64,
    cpu_wait: f64,
    timed_steps: u64,
    timed: StepCounters,
}

impl DeviceTotals {
    fn add(&mut self, c: &StepCounters, timed: bool) {
        if !timed {
            self.untimed_steps += 1;
            self.wall += c.wall;
            self.cpu_compute += c.cpu.compute;
            self.cpu_wait += c.cpu.wait;
            return;
        }
        self.timed_steps += 1;
        let t = &mut self.timed;
        t.wall += c.wall;
        t.gpu_lag += c.gpu_lag;
        for (sum, v) in t.cpu_parts.iter_mut().zip(c.cpu_parts) {
            *sum += v;
        }
        for (sum, v) in t.gpu_parts.iter_mut().zip(c.gpu_parts) {
            *sum += v;
        }
        for (sum, v) in [(&mut t.gpu, &c.gpu), (&mut t.cpu, &c.cpu)] {
            sum.compute += v.compute;
            sum.transfer += v.transfer;
            sum.wait += v.wait;
            sum.bytes_sent = v.bytes_sent;
        }
    }

    fn report(&self) -> DeviceReport {
        let per = |n: u64| if n > 0 { 1.0 / n as f64 } else { 0.0 };
        let (u, k) = (per(self.untimed_steps), per(self.timed_steps));
        let scale = |d: &DeviceCounters| DeviceCounters {
            compute: d.compute * k,
            transfer: d.transfer * k,
            wait: d.wait * k,
            bytes_sent: d.bytes_sent,
        };
        DeviceReport {
            untimed_steps: self.untimed_steps,
            wall: self.wall * u,
            cpu_compute: self.cpu_compute * u,
            cpu_wait: self.cpu_wait * u,
            timed_steps: self.timed_steps,
            timed: StepCounters {
                wall: self.timed.wall * k,
                gpu: scale(&self.timed.gpu),
                cpu: scale(&self.timed.cpu),
                gpu_lag: self.timed.gpu_lag * k,
                cpu_parts: self.timed.cpu_parts.map(|v| v * k),
                gpu_parts: self.timed.gpu_parts.map(|v| v * k),
            },
        }
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Macro,
    CollidePush,
}

/// Density deviation and velocity of the fluid cells of a single-level grid as a dense
/// array in lattice units, for probing and validation.
#[derive(Clone, Debug)]
pub struct DenseMacros {
    /// Cells of the domain along each axis.
    pub cells: [usize; 3],
    /// `[drho, ux, uy, uz]` of cell `(i, j, k)` at `i + cells[0] * (j + cells[1] * k)`.
    pub values: Vec<[f64; 4]>,
}

impl DenseMacros {
    pub fn at(&self, i: usize, j: usize, k: usize) -> [f64; 4] {
        self.values[i + self.cells[0] * (j + self.cells[1] * k)]
    }
}

/// A run in memory: grid, buffers, devices, step counter.
pub struct Simulation {
    pub(crate) grid: Grid,
    pub(crate) boundary: DomainBoundary,
    pub(crate) units: Units,
    pub(crate) storage: Storage,
    pub(crate) owner: Owner,
    devices: Vec<Device>,
    cpu_threads: usize,
    partition: Partition,
    pub(crate) levels: Vec<Level>,
    /// The load balancing of each level, when the devices share the grid.
    balancers: Vec<Balancer>,
    /// Device timers are read at every step, whatever the load balancing asks for.
    timing_forced: bool,
    totals: DeviceTotals,
    pub(crate) step: u64,
    gpu_queue: u32,
    queued: u32,
    /// The step whose macroscopic values the host M buffers hold.
    host_macros: Option<u64>,
    /// The step whose distributions the host F buffers hold.
    host_f: Option<u64>,
    /// The commanded velocities and where they are on their way to their targets.
    pub(crate) commands: Commands,
    /// Length of a transition that starts now, in steps of level 0
    /// (`startup.ramp_time`).
    ramp_steps: f64,
    /// What the wall tables of the devices were built from: the wall velocities (m/s)
    /// and which walls counted as moving.
    applied_walls: Option<([[f64; 3]; 6], [bool; 6])>,
    wall_at_step_end: bool,
    /// `frame.free_stream` of the configuration in m/s.
    free_stream: [f64; 3],
    /// What a restore found worth telling (a body force the checkpoint stored that differs
    /// from the commanded one, `docs/spec/force.md` 3), until [`Simulation::take_notes`].
    pub(crate) notes: Vec<String>,
}

/// The ramp time of the configuration in steps of level 0.
fn ramp_steps_of(config: &Config, units: &Units) -> f64 {
    config.ramp_time() / units.dt0
}

/// The storage format the configuration asks for.
pub(crate) fn storage_of(config: &Config) -> Result<Storage, SimError> {
    match config.storage.format {
        StorageFormat::Fp64 => Ok(Storage::Fp64),
        StorageFormat::Fx64 => match config.storage.frac_bits {
            Some(frac) => Ok(Storage::Fx64 { frac }),
            None => Err(SimError::Invalid(
                "storage.format = \"fx64\" needs storage.frac_bits".into(),
            )),
        },
    }
}

/// Collision parameters of `level`: the physical viscosities in lattice units of that
/// level and the numerical parameters of `[collision]`.
pub(crate) fn level_params(config: &Config, units: &Units, level: usize) -> Params {
    let mut params = Params::new(
        units.lattice_viscosity(level as u32),
        config.fluid.bulk_viscosity_ratio,
    );
    params.sigma = config.collision.sigma;
    params.c_wale = config.collision.wale_constant;
    params
}

impl Simulation {
    /// Builds the run of `config` with the fluid at rest at the reference density.
    /// Relative `[[geometry]]` files are looked up in the current directory
    /// ([`Simulation::new_in`] takes the directory of the configuration file).
    pub fn new(config: &Config, options: &SimOptions) -> Result<Simulation, SimError> {
        Self::new_in(config, options, std::path::Path::new("."))
    }

    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
    /// As [`Simulation::new`], with the files of `[[geometry]]` relative to `config_dir`.
    pub fn new_in(
        config: &Config,
        options: &SimOptions,
        config_dir: &std::path::Path,
    ) -> Result<Simulation, SimError> {
        // ==================== wall nodes: end
        // Built without CUDA every patch is stepped by the CPU; built with CUDA, a run
        // that finds no CUDA device ends here (`Owner::on_this_machine`).
        let on_this_machine;
        let options = match options.owner.on_this_machine()? {
            owner if owner == options.owner => options,
            owner => {
                on_this_machine = SimOptions {
                    owner,
                    ..options.clone()
                };
                &on_this_machine
            }
        };
        // ==================== compressible: begin (docs/spec/compressible.md 16)
        if config.compressible.is_some() {
            return Err(SimError::Unsupported(
                "a [compressible] case in the isothermal solver: run it with `lbm_sim::comp::run`"
                    .into(),
            ));
        }
        // ==================== compressible: end
        if !config.rotating.is_empty() {
            return Err(SimError::Unsupported("[[rotating]] regions".into()));
        }
        // Keys that load without error and that this solver would otherwise not look at:
        // the case would run as a different one.
        if config.frame.omega != 0.0 {
            return Err(SimError::Unsupported(
                "[frame]: a turning frame (`frame.omega`); a free stream is supported".into(),
            ));
        }
        if !config.rotating_wall.is_empty() {
            return Err(SimError::Unsupported("[[rotating_wall]]".into()));
        }
        if let Some(entry) = config.schedule.first() {
            return Err(SimError::Unsupported(format!(
                "[[schedule]] (the entry for `{}`): commanded values change only through the configuration file or a command while the run is in progress",
                entry.key
            )));
        }
        if config.initial.is_some() {
            return Err(SimError::Unsupported(
                "[initial]: the run starts from the fluid at rest".into(),
            ));
        }
        if config.max_level() > 0 {
            return Err(SimError::Unsupported(format!(
                "refinement (the configuration allows level {}): this milestone runs a single level",
                config.max_level()
            )));
        }
        let Some(&gpu_index) = config.devices.gpus.first() else {
            return Err(SimError::Invalid("devices.gpus is empty".into()));
        };
        let grid = Grid::from_config(config)?;
        let boundary = DomainBoundary::from_config(config)?;
        let units = config.units();
        let storage = storage_of(config)?;
        let partition = initial_partition(&grid, options)?;
        let cpu_threads = cpu_threads_of(config, options);
        let mut devices = vec![
            Device::Gpu {
                index: gpu_index as i32,
            },
            Device::Cpu { stepper: None },
        ];
        debug_assert!(matches!(devices[DEVICE_GPU], Device::Gpu { .. }));

        // The walls, the values of the open faces and the free stream start from zero
        // and rise to those of the configuration.
        let ramp_steps = ramp_steps_of(config, &units);
        let commands = Commands::starting_with(
            boundary.face_velocities(),
            boundary.face_pressures(),
            boundary.face_velocity_gradients(),
            config.frame.free_stream,
            ramp_steps,
        );
        let first_walls = (
            if options.wall_at_step_end {
                commands.wall_velocities_at_step_end(0)
            } else {
                commands.wall_velocities(0)
            },
            commands.moving_walls(0),
        );
        let wall_table = boundary.wall_table_at(&units, first_walls.0, first_walls.1);
        let mut levels = Vec::with_capacity(grid.num_levels());
        for level in 0..grid.num_levels() {
            let work = level_work(grid.topology(), &partition, level)?;
            let mut host = HostLevel::new(grid.level_patches(level), storage, wall_table.clone())?;
            // the patch origins of a force with a position part (docs/spec/force.md 2.4, 5.2),
            // which the device levels take with the host's buffers
            host.set_origin(Some(grid.level_origins(level)))?;
            host.nbr_mut()
                .copy_from_slice(&grid.topology().nbr_local(level));
            let mut flags = boundary.flags(&grid, level);
            if let Some([lower, upper]) = options.solid_box {
                for (index, flag) in flags.iter_mut().enumerate() {
                    let x = grid.cell_position(level, index / PATCH_CELLS, index % PATCH_CELLS);
                    // cells of level 0 are 2^level cells of this level wide
                    let inside = (0..3).all(|a| (lower[a]..upper[a]).contains(&(x[a] >> level)));
                    if inside && *flag == FLAG_FLUID {
                        *flag = FLAG_SOLID_AT_REST;
                    }
                }
            }
            // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
            if options.solid_box.is_some() && !config.geometry.is_empty() {
                return Err(SimError::Unsupported(
                    "`solid_box` together with [[geometry]]".into(),
                ));
            }
            let wall_plan = crate::wall::WallPlan::build(
                config,
                config_dir,
                &grid,
                &boundary,
                level,
                &level_params(config, &units, level),
                &flags,
                options.owner == Owner::Both,
            )?;
            if let Some(plan) = &wall_plan {
                plan.mark_solid(&mut flags, FLAG_SOLID_AT_REST);
            }
            // ==================== wall nodes: end
            let view = view_flags(&grid, level, &flags);
            let fluid_cells = view.iter().filter(|f| **f == FLAG_FLUID).count() as u64;
            host.flags_mut().copy_from_slice(&flags);
            host.validate()?;
            // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
            if let Some(plan) = &wall_plan {
                plan.set_mask(&mut host)?;
            }
            // ==================== wall nodes: end
            let open = if boundary.has_open_faces() {
                Some(OpenLevel::new(&grid, level, &boundary, &host)?)
            } else {
                None
            };
            if work.iter().any(|item| item.device == DEVICE_CPU)
                && let Device::Cpu { stepper } = &mut devices[DEVICE_CPU]
                && stepper.is_none()
            {
                *stepper = Some(CpuStepper::new(cpu_threads)?);
            }
            let (mut gpu, mut shared) = (None, None);
            if options.owner == Owner::Both {
                let split = partition.split_point(level) as usize;
                let extras = open
                    .as_ref()
                    .map(|o| o.cross_inputs(host.nbr(), split))
                    .unwrap_or_default();
                shared = Some(Shared::new(
                    gpu_index as i32,
                    &host,
                    split,
                    gpu_copies(&grid, &partition, level),
                    options.tuning,
                    extras,
                )?);
            } else if work.iter().any(|item| item.device == DEVICE_GPU) {
                gpu = Some(GpuLevel::from_host(gpu_index as i32, &mut host)?);
            }
            let mut built = Level {
                host,
                gpu,
                shared,
                params: level_params(config, &units, level),
                work,
                fluid_cells,
                view_flags: view,
                open,
                walls: None,
                force_prev: lbm_kernels::force::Force::NONE,
            };
            built.attach_open()?;
            // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
            if let Some(plan) = wall_plan {
                let device = built.gpu.as_ref().map(|_| gpu_index as i32);
                built.walls = Some(plan.into_walls(device)?);
            }
            // ==================== wall nodes: end
            levels.push(built);
        }
        let balancers = if options.owner == Owner::Both {
            let mut settings = BalanceSettings::from_config(config);
            if let Some(enabled) = options.balance {
                settings.enabled = enabled;
            }
            (0..levels.len())
                .map(|level| Balancer::new(level, settings, options.balance_tuning))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Simulation {
            grid,
            boundary,
            units,
            storage,
            owner: options.owner,
            devices,
            cpu_threads,
            partition,
            levels,
            balancers,
            timing_forced: false,
            totals: DeviceTotals::default(),
            step: 0,
            gpu_queue: options.gpu_queue.max(1),
            queued: 0,
            host_macros: None,
            host_f: Some(0),
            commands,
            ramp_steps,
            applied_walls: Some(first_walls),
            wall_at_step_end: options.wall_at_step_end,
            free_stream: config.frame.free_stream,
            notes: Vec::new(),
        })
    }

    /// What the last restore found worth telling; empties the list.
    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }

    /// The prescribed values of the open faces for the current step, on `level`.
    fn open_values(&self, level: usize) -> [FaceValues; 6] {
        face_values(
            &self.boundary,
            &self.units,
            self.grid.dx(level),
            &self.commands.face_commands(self.step),
        )
    }

    /// Puts the commanded values of the current step into effect: the wall velocities in
    /// the wall tables and the acceleration of the frame in the collision parameters.
    /// They are functions of the step number alone, so calling this twice changes
    /// nothing.
    fn apply_commands(&mut self) -> Result<(), SimError> {
        let walls = (
            if self.wall_at_step_end {
                self.commands.wall_velocities_at_step_end(self.step)
            } else {
                self.commands.wall_velocities(self.step)
            },
            self.commands.moving_walls(self.step),
        );
        if self.applied_walls != Some(walls) {
            let table = self.boundary.wall_table_at(&self.units, walls.0, walls.1);
            for level in &mut self.levels {
                level.host.wall_u_mut().copy_from_slice(&table);
                if let Some(gpu) = level.on_gpu() {
                    gpu.upload_wall(&table)?;
                }
            }
            self.applied_walls = Some(walls);
            // Solid cells of M hold the wall velocity.
            self.host_macros = None;
        }
        // The body force of this step: the change of the frame velocity over it, in
        // lattice units of level 0. A finer level takes two steps of half the length in
        // this time and needs the increments of its own steps (milestone 5).
        let accel = self
            .units
            .velocity_to_lattice(self.commands.frame_increment(self.step));
        for (l, level) in self.levels.iter_mut().enumerate() {
            // the step's force at the level after the one its stored distributions carry
            // (docs/spec/force.md 2.4, 4, 5.2)
            let now = lbm_kernels::force::Force::uniform(accel).at_level(l);
            let force = lbm_kernels::force::ForceStep::new(&now, &level.force_prev, l)
                .map_err(lbm_kernels::KernelError::from)?;
            if level.params.force != force {
                level.params.force = force;
                self.host_macros = None;
            }
        }
        Ok(())
    }

    /// Runs one phase of a level: every device on the patch range it owns.
    fn run_phase(devices: &[Device], level: &mut Level, phase: Phase) -> Result<(), SimError> {
        for i in 0..level.work.len() {
            let patches = level.work[i].patches.clone();
            match &devices[level.work[i].device] {
                Device::Gpu { .. } => {
                    let gpu = level.gpu.as_mut().ok_or_else(missing_buffers)?;
                    match phase {
                        Phase::Macro => gpu.macro_range(&level.params, patches)?,
                        Phase::CollidePush => gpu.collide_push_range(&level.params, patches)?,
                    }
                }
                Device::Cpu { stepper } => {
                    let stepper = stepper.as_ref().ok_or_else(missing_buffers)?;
                    match phase {
                        Phase::Macro => {
                            stepper.macro_range(&mut level.host, &level.params, patches)?
                        }
                        Phase::CollidePush => {
                            stepper.collide_push_range(&mut level.host, &level.params, patches)?
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// One step of a level that one device holds: the phases, the swap, and the passes of
    /// `hooks` at their points ([`crate::split::Shared::step`] for a shared level).
    fn step_single(
        devices: &[Device],
        level: &mut Level,
        hooks: &mut dyn StepHooks,
    ) -> Result<(), SimError> {
        let on = |device: usize| level.work.iter().any(|w| w.device == device);
        let (on_gpu, on_cpu) = (on(DEVICE_GPU), on(DEVICE_CPU));
        let stepper = match &devices[DEVICE_CPU] {
            Device::Cpu {
                stepper: Some(stepper),
            } => Some(stepper),
            _ => None,
        };
        let cpu = || stepper.ok_or_else(missing_buffers);
        Self::run_phase(devices, level, Phase::Macro)?;
        if on_gpu {
            let gpu = level.gpu.as_mut().ok_or_else(missing_buffers)?;
            hooks.gpu_after_macro(gpu)?;
            hooks.gpu_after_m_exchange(gpu)?;
        }
        if on_cpu {
            hooks.cpu_after_m_exchange(&mut level.host, cpu()?)?;
        }
        Self::run_phase(devices, level, Phase::CollidePush)?;
        if on_gpu {
            let gpu = level.gpu.as_mut().ok_or_else(missing_buffers)?;
            hooks.gpu_after_border_push(gpu)?;
            hooks.gpu_after_interior_push(gpu)?;
        }
        if on_cpu {
            hooks.cpu_after_push(&mut level.host, cpu()?, CpuPart::All)?;
        }
        Self::swap(level)?;
        if on_gpu {
            let gpu = level.gpu.as_mut().ok_or_else(missing_buffers)?;
            hooks.gpu_after_f_exchange(gpu)?;
        }
        if on_cpu {
            hooks.cpu_after_f_exchange(&mut level.host, cpu()?)?;
        }
        Ok(())
    }

    /// Exchanges the two distribution buffers on every device that stepped the level.
    fn swap(level: &mut Level) -> Result<(), SimError> {
        let on = |device: usize| level.work.iter().any(|w| w.device == device);
        let (on_gpu, on_cpu) = (on(DEVICE_GPU), on(DEVICE_CPU));
        if on_gpu {
            level.gpu.as_mut().ok_or_else(missing_buffers)?.swap()?;
        }
        if on_cpu {
            level.host.swap();
        }
        Ok(())
    }

    /// Advances every level by one step of level 0.
    ///
    /// GPU work is queued. On a grid the GPU owns alone the call waits for the device
    /// only every `gpu_queue` steps; on a shared grid the CPU waits for the GPU's data in
    /// every step and for nothing else. [`Simulation::flush`] waits for what is queued.
    ///
    /// On a shared grid the load balancing sees the counters of the step and may move the
    /// cut before the call returns.
    pub fn step(&mut self) -> Result<(), SimError> {
        self.apply_commands()?;
        // the prescribed values of the open faces for this step
        let values: Vec<Option<[FaceValues; 6]>> = (0..self.levels.len())
            .map(|i| self.levels[i].open.is_some().then(|| self.open_values(i)))
            .collect();
        let mut shared_step = false;
        let mut open_step = false;
        let mut moves = Vec::new();
        // One level in this milestone. With several, the finer levels take two steps
        // inside this loop, and ghost fill and restriction go between the level steps.
        for (index, level) in self.levels.iter_mut().enumerate() {
            // what the collision adds to the velocity of every cell (docs/spec/force.md 2.2):
            // the kick of a uniform force, (a_prev + a) / 2; the budget of the open boundaries
            // counts it
            let f = &level.params.force;
            let kick: [f64; 3] = std::array::from_fn(|a| (f.prev.a0[a] + f.now.a0[a]) * 0.5);
            // the passes of the open boundaries run at their points of the step
            let mut open = level.open.take();
            let mut passes = match (&mut open, &values[index]) {
                (Some(o), Some(v)) => Some(o.begin_step(v)),
                _ => None,
            };
            let mut none = NoHooks;
            let hooks: &mut dyn StepHooks = match &mut passes {
                Some(p) => p,
                None => &mut none,
            };
            // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
            // the wall stages run after the passes of the open boundaries at each point
            let mut walls = level.walls.take();
            let mut wall_step;
            let hooks: &mut dyn StepHooks = match &mut walls {
                Some(w) => {
                    wall_step = w.step_hooks(hooks, &level.params);
                    &mut wall_step
                }
                None => hooks,
            };
            // ==================== wall nodes: end
            let result = (|| -> Result<(), SimError> {
                if let Some(shared) = &mut level.shared {
                    let Device::Cpu {
                        stepper: Some(stepper),
                    } = &self.devices[DEVICE_CPU]
                    else {
                        return Err(missing_buffers());
                    };
                    let mut balancer = self.balancers.get_mut(index);
                    let timing = self.timing_forced
                        || balancer.as_ref().is_some_and(|b| b.wants_timing());
                    let counters =
                        shared.step(&mut level.host, stepper, &level.params, timing, hooks)?;
                    self.totals.add(&counters, timing);
                    if let Some(balancer) = &mut balancer
                        && let Some(k) =
                            balancer.observe(self.step + 1, &counters, timing, &self.partition)
                    {
                        moves.push((index, k));
                    }
                    shared_step = true;
                } else {
                    Self::step_single(&self.devices, level, hooks)?;
                }
                Ok(())
            })();
            drop(passes);
            // the counters of the step, once the passes of all devices have run
            let result = result.and_then(|()| match &mut open {
                Some(o) => o.end_step(level.on_gpu(), kick),
                None => Ok(()),
            });
            // the stored distributions now carry this step's force (force.md 4)
            if result.is_ok() {
                level.force_prev = level.params.force.now;
            }
            open_step |= open.is_some();
            level.open = open;
            // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
            level.walls = walls;
            // ==================== wall nodes: end
            result?;
        }
        if open_step {
            // the counters waited for the GPU
            self.queued = 0;
        }
        self.step += 1;
        self.queued += 1;
        if self.queued >= self.gpu_queue && !shared_step {
            self.flush()?;
        }
        for (level, k) in moves {
            let recut = self.move_split(level, k)?;
            self.balancers[level].moved(&recut);
        }
        Ok(())
    }

    /// Waits for the work queued on the GPU and reports errors raised by it.
    pub fn flush(&mut self) -> Result<(), SimError> {
        if self.queued > 0 {
            for level in &mut self.levels {
                if let Some(gpu) = level.on_gpu() {
                    gpu.sync()?;
                }
            }
            self.queued = 0;
        }
        Ok(())
    }

    /// Moves the cut of a shared level by `k` patches between two steps: positive `k`
    /// gives the next `k` CPU patches of the curve to the GPU, negative `k` the last `-k`
    /// GPU patches to the CPU. Both devices keep at least one patch, so fewer may move.
    /// The result of the run does not depend on it.
    pub fn move_split(&mut self, level: usize, k: i64) -> Result<Recut, SimError> {
        let n = self.levels[level].host.n_patches() as i64;
        let Some(old) = self.levels[level].shared.as_ref().map(Shared::split) else {
            return Err(SimError::Invalid(format!(
                "level {level} is not shared by the two devices: there is no cut to move"
            )));
        };
        let target = (old as i64 + k).clamp(1, n - 1);
        self.partition.move_split(level, target - old as i64);
        let split = self.partition.split_point(level) as usize;
        let copies = gpu_copies(&self.grid, &self.partition, level);
        let extras = self.levels[level]
            .open
            .as_ref()
            .map(|o| o.cross_inputs(self.levels[level].host.nbr(), split))
            .unwrap_or_default();
        let work = level_work(self.grid.topology(), &self.partition, level)?;
        self.levels[level].detach_open()?;
        let Level { host, shared, .. } = &mut self.levels[level];
        let Some(shared) = shared else {
            return Err(missing_buffers());
        };
        let Device::Gpu { index } = &self.devices[DEVICE_GPU] else {
            return Err(missing_buffers());
        };
        let recut = shared.recut(*index, host, split, copies, extras)?;
        self.levels[level].work = work;
        self.levels[level].attach_open()?;
        self.queued = 0;
        // M of the patches that moved is recomputed by their new owner.
        self.host_macros = None;
        Ok(recut)
    }

    /// Patches of `level` the GPU owns when the two devices share it: the position of
    /// the cut.
    pub fn split(&self, level: usize) -> Option<usize> {
        self.levels[level].shared.as_ref().map(Shared::split)
    }

    /// Patches of `level`, boundary layer included.
    pub fn level_patches(&self, level: usize) -> usize {
        self.levels[level].host.n_patches()
    }

    /// Sizes of the two parts of a shared level and of the exchange between them.
    pub fn exchange_sizes(&self, level: usize) -> Option<ExchangeSizes> {
        let level = &self.levels[level];
        level
            .shared
            .as_ref()
            .map(|shared| shared.sizes(level.host.n_patches()))
    }

    /// Threads of the CPU device.
    pub fn cpu_threads(&self) -> usize {
        self.cpu_threads
    }

    /// Reads the device timers at every step (they make each step wait for the GPU), or
    /// leaves it to the load balancing, which reads them a few steps per cycle.
    pub fn set_device_timing(&mut self, every_step: bool) {
        self.timing_forced = every_step;
    }

    /// Means of the step counters of the shared levels since the last call.
    pub fn take_device_report(&mut self) -> DeviceReport {
        std::mem::take(&mut self.totals).report()
    }

    /// The decisions of the load balancing of `level` since the last call, oldest first.
    pub fn take_balance_events(&mut self, level: usize) -> Vec<BalanceEvent> {
        self.balancers
            .get_mut(level)
            .map(Balancer::take_events)
            .unwrap_or_default()
    }

    /// The settings of the load balancing in effect, `None` on a grid one device owns.
    pub fn balance_settings(&self) -> Option<BalanceSettings> {
        self.balancers.first().map(|b| *b.settings())
    }

    /// Replaces the settings of the load balancing (`[devices.balance]`).
    pub fn set_balance(&mut self, settings: BalanceSettings) {
        for balancer in &mut self.balancers {
            balancer.set_settings(settings);
        }
    }

    /// Replaces the constants of the load balancing.
    pub fn set_balance_tuning(&mut self, tuning: BalanceTuning) {
        for balancer in &mut self.balancers {
            balancer.set_tuning(tuning);
        }
    }

    /// Changes the order of a step on the shared levels.
    pub fn set_tuning(&mut self, tuning: Tuning) -> Result<(), SimError> {
        for level in &mut self.levels {
            if let Some(shared) = &mut level.shared {
                shared.set_tuning(&level.host, tuning)?;
            }
        }
        Ok(())
    }

    /// Brings the host M buffers to the current step: density deviation and velocity of
    /// every fluid cell, zero and the wall velocity in solid cells. Phase (a) is run for
    /// this; the next step runs it again with the same result.
    pub fn sync_macros(&mut self) -> Result<(), SimError> {
        // The velocity of a cell contains half the body force of the coming step.
        self.apply_commands()?;
        if self.host_macros == Some(self.step) {
            return Ok(());
        }
        for level in &mut self.levels {
            if let Some(shared) = &mut level.shared {
                let Device::Cpu {
                    stepper: Some(stepper),
                } = &self.devices[DEVICE_CPU]
                else {
                    return Err(missing_buffers());
                };
                shared.macro_pass(&mut level.host, stepper, &level.params)?;
                shared.download_m(&mut level.host)?;
                continue;
            }
            Self::run_phase(&self.devices, level, Phase::Macro)?;
            for i in 0..level.work.len() {
                if level.work[i].device == DEVICE_GPU {
                    let patches = level.work[i].patches.clone();
                    let gpu = level.gpu.as_mut().ok_or_else(missing_buffers)?;
                    gpu.download_m(&mut level.host, patches)?;
                }
            }
        }
        self.queued = 0;
        self.host_macros = Some(self.step);
        Ok(())
    }

    /// Brings the host `F_src` buffers to the current step.
    pub fn sync_distributions(&mut self) -> Result<(), SimError> {
        if self.host_f == Some(self.step) {
            return Ok(());
        }
        for level in &mut self.levels {
            if let Some(shared) = &mut level.shared {
                shared.download_f(&mut level.host)?;
                continue;
            }
            for i in 0..level.work.len() {
                if level.work[i].device == DEVICE_GPU {
                    let patches = level.work[i].patches.clone();
                    let gpu = level.gpu.as_mut().ok_or_else(missing_buffers)?;
                    gpu.download_f(&mut level.host, patches)?;
                }
            }
        }
        self.queued = 0;
        self.host_f = Some(self.step);
        Ok(())
    }

    /// Sends the host `F_src` buffers to the devices and sets the step counter: the state
    /// of a checkpoint becomes the state of the run.
    pub(crate) fn adopt_host_distributions(&mut self, step: u64) -> Result<(), SimError> {
        for level in &mut self.levels {
            if let Some(shared) = &mut level.shared {
                shared.upload_f(&level.host)?;
                continue;
            }
            for i in 0..level.work.len() {
                if level.work[i].device == DEVICE_GPU {
                    let patches = level.work[i].patches.clone();
                    let gpu = level.gpu.as_mut().ok_or_else(missing_buffers)?;
                    gpu.upload_f(&level.host, patches)?;
                }
            }
        }
        // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
        // the secondary nodes start from the first node of their cell
        for level in &mut self.levels {
            if let Some(walls) = &mut level.walls {
                walls.seed_secondary(&mut level.host, level.gpu.as_mut())?;
            }
        }
        // ==================== wall nodes: end
        self.step = step;
        self.queued = 0;
        self.host_f = Some(step);
        self.host_macros = None;
        self.applied_walls = None;
        Ok(())
    }

    /// Takes the runtime keys of `config`: the viscosities, the collision parameters,
    /// the ramp time and the wall velocities. The parameters are in effect from the next
    /// step. A wall velocity that differs from the one commanded so far moves to its new
    /// value over the ramp time, starting now from the value it has reached; with a ramp
    /// time of zero it is in effect from the next step.
    pub fn apply_runtime(&mut self, config: &Config) -> Result<(), SimError> {
        let boundary = DomainBoundary::from_config(config)?;
        let units = config.units();
        if units.dt0.to_bits() != self.units.dt0.to_bits() {
            return Err(SimError::Invalid(format!(
                "the time step changed from {} s to {} s while the run is in progress",
                self.units.dt0, units.dt0
            )));
        }
        for (index, level) in self.levels.iter_mut().enumerate() {
            level.params = level_params(config, &units, index);
        }
        self.ramp_steps = ramp_steps_of(config, &units);
        let mut balance = BalanceSettings::from_config(config);
        for balancer in &mut self.balancers {
            // switched on or off by the options of the run, not by the file
            balance.enabled = balancer.settings().enabled;
            balancer.set_settings(balance);
        }
        if boundary.faces().map(|f| std::mem::discriminant(&f))
            != self.boundary.faces().map(|f| std::mem::discriminant(&f))
            || boundary.has_open_faces()
                && (0..6).any(|k| {
                    let face = lbm_io::config::Face::ALL[k];
                    boundary.layer(face) != self.boundary.layer(face)
                })
        {
            return Err(SimError::Invalid(
                "the type of a face or its absorbing layer changed while the run is in progress"
                    .into(),
            ));
        }
        if config.frame.omega != 0.0 {
            return Err(SimError::Unsupported(
                "[frame]: a turning frame (`frame.omega`)".into(),
            ));
        }
        self.boundary = boundary;
        self.units = units;
        self.retarget_walls();
        if config.frame.free_stream != self.free_stream {
            self.free_stream = config.frame.free_stream;
            self.commands
                .frame
                .retarget(self.step, self.free_stream, self.ramp_steps);
        }
        self.host_macros = None;
        self.applied_walls = None;
        self.apply_commands()
    }

    /// Sends every wall whose commanded target differs from the configuration on its way
    /// to the configured velocity.
    pub(crate) fn retarget_walls(&mut self) {
        let (step, ramp) = (self.step, self.ramp_steps);
        let commands = &mut self.commands;
        for (list, targets) in [
            (&mut commands.walls, self.boundary.face_velocities()),
            (&mut commands.pressures, self.boundary.face_pressures()),
            (
                &mut commands.gradients,
                self.boundary.face_velocity_gradients(),
            ),
        ] {
            for (t, target) in list.iter_mut().zip(targets) {
                if t.to != target {
                    t.retarget(step, target, ramp);
                }
            }
        }
    }

    /// Commands a velocity of the free stream in the frame of the grid, in m/s. Every
    /// fluid cell is accelerated uniformly so that a flow far from walls follows the
    /// commanded value, which moves from where it is now to `velocity` over the ramp
    /// time (`docs/DESIGN.md` section 4.9); with a ramp time of zero the whole change is
    /// the body force of the next step.
    pub fn command_frame_velocity(&mut self, velocity: [f64; 3]) {
        self.commands
            .frame
            .retarget(self.step, velocity, self.ramp_steps);
    }

    /// The commanded velocities and their transitions.
    pub fn commands(&self) -> &Commands {
        &self.commands
    }

    /// The velocity of the free stream the fluid has at the start of the current step,
    /// m/s.
    pub fn frame_velocity(&self) -> [f64; 3] {
        self.commands.frame.value_before(self.step)
    }

    /// True when no commanded velocity changes any more.
    pub fn commands_settled(&self) -> bool {
        self.commands.settled_at(self.step)
    }

    /// The ramp time in effect, in steps of level 0.
    pub fn ramp_steps(&self) -> f64 {
        self.ramp_steps
    }

    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    pub fn boundary(&self) -> &DomainBoundary {
        &self.boundary
    }

    pub fn units(&self) -> &Units {
        &self.units
    }

    pub fn owner(&self) -> Owner {
        self.owner
    }

    /// The partition of the patches between the GPU (device 0) and the CPU (device 1).
    pub fn partition(&self) -> &Partition {
        &self.partition
    }

    /// The work items of one step of `level`.
    pub fn work(&self, level: usize) -> &[Work] {
        &self.levels[level].work
    }

    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Completed steps of level 0.
    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Simulated time in s. It is the step count times the time step, so it does not
    /// depend on how a run was divided by restarts.
    pub fn time(&self) -> f64 {
        self.units.time(self.step)
    }

    /// Fluid cells of the domain on `level` (boundary cells not included).
    pub fn fluid_cells(&self, level: usize) -> u64 {
        self.levels[level].fluid_cells
    }

    /// The counters of what crossed the faces of the domain on `level`
    /// (`docs/spec/boundary.md` section 9). `None` for a grid with walls and periodic
    /// faces only, whose step does not count.
    pub fn boundary_counters(&self, level: usize) -> Option<&BoundaryCounters> {
        self.levels[level].open.as_ref().map(OpenLevel::counters)
    }

    /// Restarts the counters of every level from zero. Calls
    /// [`Simulation::sync_distributions`] to measure the mass the body force acts on.
    pub fn reset_boundary_counters(&mut self) -> Result<(), SimError> {
        self.sync_distributions()?;
        for level in 0..self.levels.len() {
            let (mass, _) = self.mass_and_momentum(level);
            if let Some(open) = &mut self.levels[level].open {
                open.reset_counters(mass);
            }
        }
        Ok(())
    }

    /// The time integrals of the matched layers of `level`, `[rows][12]` in the order of
    /// the rows of the level (for a checkpoint); `None` without matched layers.
    pub(crate) fn pml_state(&mut self, level: usize) -> Result<Option<Vec<f64>>, SimError> {
        self.levels[level].pml_state()
    }

    /// Replaces the time integrals of the matched layers of `level` (from a checkpoint);
    /// `None` sets them to zero.
    pub(crate) fn set_pml_state(
        &mut self,
        level: usize,
        values: Option<&[f64]>,
    ) -> Result<(), SimError> {
        self.levels[level].set_pml_state(values)
    }

    /// The number of time integrals the matched layers of `level` hold.
    pub(crate) fn pml_len(&self, level: usize) -> usize {
        self.levels[level].open.as_ref().map_or(0, OpenLevel::pml_len)
    }

    /// Replaces the counters of `level` (from a checkpoint).
    pub(crate) fn set_boundary_counters(&mut self, level: usize, counters: BoundaryCounters) {
        if let Some(open) = &mut self.levels[level].open {
            open.set_counters(counters);
        }
    }

    /// Sets the distributions of the fluid cells of the domain to the equilibrium of
    /// `state(x)`: density deviation and velocity in lattice units at the cell `x`, in
    /// cells from the lower corner of the domain. Single-level grids. The run continues
    /// from this state instead of rest, and the counters of the open boundaries start
    /// anew. As at the start, the distributions carry no half step of a body force
    /// (`docs/spec/force.md` 2.1): their momentum is `rho u`, and the next step's force follows
    /// none. For experiments and tests: the configuration knows only the start at rest.
    pub fn set_equilibrium(
        &mut self,
        state: impl Fn([i64; 3]) -> (f64, [f64; 3]),
    ) -> Result<(), SimError> {
        if self.levels.len() != 1 {
            return Err(SimError::Unsupported(
                "an initial state on a grid with several levels".into(),
            ));
        }
        self.sync_distributions()?;
        let level = &mut self.levels[0];
        for p in 0..level.host.n_patches() {
            for c in 0..PATCH_CELLS {
                if level.view_flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                let (drho, u) = state(self.grid.cell_position(0, p, c));
                level
                    .host
                    .set_cell_df(p, c, &crate::open::equilibrium(drho, &u));
            }
        }
        self.adopt_host_distributions(self.step)?;
        self.levels[0].set_pml_state(None)?;
        // ==================== body force: begin (docs/spec/force.md 2.1, 4)
        self.levels[0].force_prev = lbm_kernels::force::Force::NONE;
        // ==================== body force: end
        self.reset_boundary_counters()
    }

    /// The open boundaries of `level`, if it has any.
    pub fn open_level(&self, level: usize) -> Option<&OpenLevel> {
        self.levels[level].open.as_ref()
    }

    /// The free stream in the frame of the grid that step `step` works with, in lattice
    /// units: the mean of its values at the two ends of the step.
    pub fn free_stream_lattice(&self, step: u64) -> [f64; 3] {
        self.units
            .velocity_to_lattice(self.commands.face_commands(step).frame)
    }

    /// Collision parameters of `level` in lattice units.
    pub fn params(&self, level: usize) -> &Params {
        &self.levels[level].params
    }

    /// Cell flags of `level`, `[patch][cell]`, as the domain sees them: the boundary
    /// cells of open faces and symmetry planes, which the kernels step as fluid cells,
    /// are shown inactive. [`Simulation::kernel_flags`] gives the flags of the kernels.
    pub fn flags(&self, level: usize) -> &[u8] {
        &self.levels[level].view_flags
    }

    /// Cell flags of `level` as the kernels have them.
    pub fn kernel_flags(&self, level: usize) -> &[u8] {
        self.levels[level].host.flags()
    }

    /// Wall-velocity table of `level` in lattice units.
    pub fn wall_table(&self, level: usize) -> &[[f64; 3]] {
        self.levels[level].host.wall_u()
    }

    /// Replaces rows of the wall-velocity table of every level, bypassing the boundary
    /// conditions of the configuration. For experiments with the wall treatment; the
    /// next [`Simulation::apply_runtime`] restores the configured table.
    pub fn override_wall_table(&mut self, table: &[[f64; 3]]) -> Result<(), SimError> {
        for level in &mut self.levels {
            if table.len() != level.host.wall_u().len() {
                return Err(SimError::Invalid(format!(
                    "wall table of {} rows given, the level has {}",
                    table.len(),
                    level.host.wall_u().len()
                )));
            }
            level.host.wall_u_mut().copy_from_slice(table);
            if let Some(gpu) = level.on_gpu() {
                gpu.upload_wall(table)?;
            }
        }
        self.host_macros = None;
        Ok(())
    }

    /// The host M buffer of `level`, `[patch][k][cell]` in lattice units. Current after
    /// [`Simulation::sync_macros`].
    pub fn macros(&self, level: usize) -> &[f64] {
        self.levels[level].host.m()
    }

    // ==================== output velocity V: begin (docs/spec/force.md 3.1)
    /// What turns the velocity of M of `level` into the velocity at the time of the step: the
    /// force step of the macroscopic pass of [`Simulation::sync_macros`].
    pub fn time_velocity(&self, level: usize) -> TimeVelocity {
        TimeVelocity::new(&self.levels[level].params.force)
    }

    /// [`Simulation::macros`] with the velocity rows at the time of the step, `V` (the values
    /// the outputs and samples show, `docs/spec/force.md` 3.1). Borrows M while no force is
    /// coming.
    pub fn macros_at_time(&self, level: usize) -> Cow<'_, [f64]> {
        let m = self.macros(level);
        let t = self.time_velocity(level);
        if t.is_identity() {
            return Cow::Borrowed(m);
        }
        let origins = t.needs_position().then(|| self.grid.level_origins(level));
        let mut out = m.to_vec();
        for p in 0..m.len() / (MACRO * PATCH_CELLS) {
            let o = origins.as_ref().map_or([0; 3], |v| [v[3 * p], v[3 * p + 1], v[3 * p + 2]]);
            for c in 0..PATCH_CELLS {
                let u: [f64; 3] = std::array::from_fn(|k| m[macro_index(p, 1 + k, c)]);
                let v = t.at_cell(o, c as u32, u);
                for k in 0..3 {
                    out[macro_index(p, 1 + k, c)] = v[k];
                }
            }
        }
        Cow::Owned(out)
    }
    // ==================== output velocity V: end

    /// The raw slots of the host `F_src` buffer of `level`, `[patch][q][cell]`. Current
    /// after [`Simulation::sync_distributions`].
    pub fn distribution_bits(&self, level: usize) -> &[u64] {
        self.levels[level].host.f_src_bits()
    }

    /// Mass above the rest state and momentum of the fluid cells of the domain on
    /// `level`, summed from the distributions in the host buffers
    /// ([`Simulation::sync_distributions`]).
    pub fn mass_and_momentum(&self, level: usize) -> (f64, [f64; 3]) {
        let level = &self.levels[level];
        if level.open.is_none() {
            return level.host.mass_and_momentum();
        }
        let mut mass = 0.0;
        let mut momentum = [0.0; 3];
        for p in 0..level.host.n_patches() {
            for c in 0..PATCH_CELLS {
                if level.view_flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                let df = level.host.cell_df(p, c);
                for (q, v) in df.iter().enumerate() {
                    mass += v;
                    for (a, m) in momentum.iter_mut().enumerate() {
                        *m += f64::from(lbm_core::C[q][a]) * v;
                    }
                }
            }
        }
        (mass, momentum)
    }

    /// Bytes of the host buffers of all levels.
    pub fn host_memory_bytes(&self) -> u64 {
        self.levels
            .iter()
            .map(|level| {
                let patches = level.host.n_patches() as u64;
                patches
                    * ((2 * Q * PATCH_CELLS + MACRO * PATCH_CELLS) * 8 + PATCH_CELLS + NBR * 4)
                        as u64
            })
            .sum()
    }

    /// Bytes held on the GPU by all levels.
    pub fn gpu_memory_bytes(&self) -> Result<u64, SimError> {
        let mut bytes = 0;
        for level in &self.levels {
            if let Some(shared) = &level.shared {
                bytes += shared.gpu().bytes()?;
            }
            if let Some(gpu) = &level.gpu {
                bytes += gpu.bytes()?;
            }
        }
        Ok(bytes)
    }

    /// The macroscopic values of the fluid cells as a dense array. Single-level grids
    /// only; calls [`Simulation::sync_macros`].
    pub fn dense_macros(&mut self) -> Result<DenseMacros, SimError> {
        if self.levels.len() != 1 {
            return Err(SimError::Unsupported(
                "a dense array of a grid with several levels".into(),
            ));
        }
        self.sync_macros()?;
        let cells = self.grid.cells(0);
        let mut values = vec![[0.0; 4]; cells[0] * cells[1] * cells[2]];
        // the velocity at the time of the step (docs/spec/force.md 3.1)
        let m = self.macros_at_time(0);
        let level = &self.levels[0];
        let (m, flags) = (&m[..], &level.view_flags);
        for p in 0..level.host.n_patches() {
            for c in 0..PATCH_CELLS {
                if flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                let x = self.grid.cell_position(0, p, c);
                let index = x[0] as usize + cells[0] * (x[1] as usize + cells[1] * x[2] as usize);
                values[index] = std::array::from_fn(|k| m[macro_index(p, k, c)]);
            }
        }
        Ok(DenseMacros { cells, values })
    }
}

/// The partition a run starts with.
fn initial_partition(grid: &Grid, options: &SimOptions) -> Result<Partition, SimError> {
    let topology = grid.topology();
    let shares = match options.owner {
        Owner::Gpu => [1.0, 0.0],
        Owner::Cpu => [0.0, 1.0],
        Owner::Both => {
            let share = options.gpu_share.unwrap_or(DEFAULT_GPU_SHARE);
            if !(0.0..=1.0).contains(&share) {
                return Err(SimError::Invalid(format!(
                    "the GPU's share of the patches is {share}, outside 0..=1"
                )));
            }
            [share, 1.0 - share]
        }
    };
    let mut partition = Partition::by_shares(topology, &shares, None)?;
    if options.owner == Owner::Both {
        // Both devices always take part (`docs/DESIGN.md` section 7.1).
        for level in 0..partition.num_levels() {
            let n = topology.level_range(level).len() as i64;
            if n < 2 {
                return Err(SimError::Invalid(format!(
                    "level {level} has {n} patch: two devices cannot share it"
                )));
            }
            let split = i64::from(partition.split_point(level));
            let wanted = split.clamp(1, n - 1);
            partition.move_split(level, wanted - split);
        }
    }
    Ok(partition)
}

/// The patches of the CPU that the GPU needs copies of, by their index in the level.
fn gpu_copies(grid: &Grid, partition: &Partition, level: usize) -> Vec<u32> {
    let topology = grid.topology();
    let first = topology.level_range(level).start;
    partition
        .halo(topology, level)
        .copies_for(topology, DEVICE_GPU)
        .into_iter()
        .map(|patch| patch - first)
        .collect()
}

/// Threads of the CPU device (see [`SimOptions::cpu_threads`]).
fn cpu_threads_of(config: &Config, options: &SimOptions) -> usize {
    if let Some(threads) = options.cpu_threads {
        return threads.max(1);
    }
    if config.devices.cpu_threads > 0 {
        return config.devices.cpu_threads as usize;
    }
    let cores = config.devices.resolved_cpu_threads();
    match options.owner {
        Owner::Both => (cores * 3 / 4).max(1),
        Owner::Gpu | Owner::Cpu => cores,
    }
}

fn missing_buffers() -> SimError {
    SimError::Invalid("a device was given work on a level it holds no buffers of".into())
}
