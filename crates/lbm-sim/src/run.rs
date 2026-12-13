//! The time loop: runs a case file until something stops it.
//!
//! [`run`] is the only way a run ends normally, and it ends in
//! [`lbm_ctl::RunControl::finalise`]: every stop source (step, time and wall-clock limits,
//! `run.stop`, the `STOP` file, the `stop` command, Ctrl+C, a diverged or steady flow)
//! leads to one checkpoint of the last step. The [`Finalised`] value in the outcome is
//! the proof.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use lbm_ctl::{Action, ControlOptions, Finalised, Progress, RunControl, SliceDone, due};
use lbm_io::config::Field;
use lbm_io::{CheckpointStore, Config, OutputLayout, PvdIndex};

use crate::balance::{BalanceAction, TRACE_HEADER};
use crate::device::Owner;
use crate::error::SimError;
use crate::monitor::{Monitor, Sample, SteadyCriterion};
use crate::sim::{SimOptions, Simulation};

/// How [`run`] behaves beyond the configuration file.
#[derive(Clone, Debug)]
pub struct RunOptions {
    pub sim: SimOptions,
    pub control: ControlOptions,
    /// End the run when the flow is steady by this measure. Not given, the tolerance
    /// is `run.steady_tolerance` of the configuration as it is at each sample, with
    /// [`STEADY_SAMPLES`] samples; neither given, the run does not look for a steady
    /// state.
    pub steady: Option<SteadyCriterion>,
    /// Steps between two samples of the history; `None` samples once per convective time
    /// (reference length over reference velocity).
    pub sample_interval: Option<u64>,
}

impl RunOptions {
    /// The options of a run started by a user: the owner of the grid from the
    /// environment, and the defaults of the control. With those Ctrl+C is handled, and
    /// the configuration file and the `STOP` file are watched by the probe thread of
    /// `lbm-ctl`, so the poll at every step boundary costs no system call.
    pub fn from_env() -> Result<RunOptions, SimError> {
        Ok(RunOptions {
            sim: SimOptions::from_env()?,
            control: ControlOptions::default(),
            steady: None,
            sample_interval: None,
        })
    }
}

/// How a run ended.
pub struct RunOutcome {
    /// Why the run stopped, with the checkpoint written for it.
    pub finalised: Finalised,
    /// The step the run started from: 0, or the step of the checkpoint it continued.
    pub first_step: u64,
    pub last_step: u64,
    /// True when the run ended because the steady criterion was met.
    pub steady: bool,
    /// True when the run ended because a value was no longer finite.
    pub diverged: bool,
    /// The samples taken during this run, oldest first.
    pub history: Vec<Sample>,
    /// Wall-clock seconds between the first and the last step of this run.
    pub wall_seconds: f64,
    /// Million fluid-cell updates per wall-clock second over this run, output included.
    pub mlups: f64,
    /// The state at the last step.
    pub sim: Simulation,
}

/// Path of the history file of a run: one line per sample.
pub fn history_path(layout: &OutputLayout) -> PathBuf {
    layout.root().join("history.csv")
}

/// Path of the trace of the load balancing of a run: one line per decision
/// ([`crate::balance::TRACE_HEADER`]).
pub fn balance_path(layout: &OutputLayout) -> PathBuf {
    layout.root().join("balance.csv")
}

const HISTORY_HEADER: &str = "step,time_s,mass,mass_per_cell,max_speed,change_max,change_rms";

/// Path of the file of what crossed the faces of the domain: one line per sample, for
/// runs with open faces or symmetry planes.
pub fn faces_path(layout: &OutputLayout) -> PathBuf {
    layout.root().join("faces.csv")
}

const FACES_HEADER: &str = "step,time_s,mass_in_xmin_kg,mass_in_xmax_kg,mass_in_ymin_kg,mass_in_ymax_kg,mass_in_zmin_kg,mass_in_zmax_kg,mass_in_layers_kg,force_on_solids_x_n,force_on_solids_y_n,force_on_solids_z_n";

/// A line of the faces file: mass that entered through each face and the absorbing layers
/// since the counters started (`docs/spec/boundary.md` section 9), and the force on the
/// solid cells inside the domain in the last step. `None` without open faces.
fn faces_line(sim: &Simulation, step: u64, time: f64) -> Option<String> {
    let c = sim.boundary_counters(0)?;
    let u = sim.units();
    let kg = u.density * u.dx0.powi(3);
    let newton = u.density * u.dx0.powi(4) / (u.dt0 * u.dt0);
    let mut line = format!("{step},{time:e}");
    for face in &c.total.faces {
        line += &format!(",{:e}", face.mass() * kg);
    }
    line += &format!(",{:e}", c.total.sponge.mass() * kg);
    for m in c.last.solids.momentum() {
        // + 0.0: no negative zero in the file
        line += &format!(",{:e}", -m * newton + 0.0);
    }
    Some(line)
}

fn history_line(sample: &Sample, cells: u64) -> String {
    let optional = |v: Option<f64>| v.map_or(String::new(), |v| format!("{v:e}"));
    format!(
        "{},{:e},{:e},{:e},{:e},{},{}",
        sample.step,
        sample.time,
        sample.mass,
        sample.mass / cells.max(1) as f64,
        sample.max_speed,
        optional(sample.change_max),
        optional(sample.change_rms)
    )
}

/// Opens a file of one line per step number (the first column) under `header`, for
/// appending to what an earlier run wrote up to `step`, the step this run starts from.
/// Lines of later steps are dropped first: they belong to a part of the earlier run that
/// this one repeats. A run that starts at step 0 keeps nothing.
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

/// Consecutive samples below `run.steady_tolerance` that end a run.
pub const STEADY_SAMPLES: u32 = 2;

/// Name of the directory, inside the checkpoint directory, for checkpoints that a new
/// start has made obsolete.
const REPLACED_DIR: &str = "replaced";

/// Moves the checkpoints of steps after `step` out of the way and returns where they
/// went.
///
/// They are left from an earlier run in the same output directory, and this run, which
/// starts at `step`, is about to compute those steps again. The store counts the file
/// written last as the newest, so they would lose that place with the first checkpoint
/// of this run; until then a restart would continue from them, that is from the state of
/// the earlier run.
fn set_aside_later_checkpoints(
    store: &CheckpointStore,
    step: u64,
) -> Result<Vec<PathBuf>, SimError> {
    let mut moved = Vec::new();
    for (checkpoint_step, path) in store.list()? {
        if checkpoint_step <= step {
            continue;
        }
        let directory = store.dir().join(REPLACED_DIR);
        std::fs::create_dir_all(&directory).map_err(SimError::io(&directory))?;
        let Some(name) = path.file_name() else {
            continue;
        };
        let target = directory.join(name);
        if target.exists() {
            std::fs::remove_file(&target).map_err(SimError::io(&target))?;
        }
        std::fs::rename(&path, &target).map_err(SimError::io(&path))?;
        moved.push(target);
    }
    if !moved.is_empty() {
        // The pointer names one of the files that were moved; the next checkpoint writes
        // it again.
        let pointer = store.pointer_path();
        if pointer.exists() {
            std::fs::remove_file(&pointer).map_err(SimError::io(&pointer))?;
        }
    }
    Ok(moved)
}

fn describe(sample: &Sample, cells: u64, mlups: f64) -> String {
    let change = match (sample.change_max, sample.change_rms) {
        (Some(max), Some(rms)) => format!("  change per convective time {max:.3e} (rms {rms:.3e})"),
        _ => String::new(),
    };
    format!(
        "step {}  t = {:.4} s  mass {:+.3e} ({:+.3e} per cell)  max |u| / U = {:.4}{change}  {mlups:.1} MLUPS",
        sample.step,
        sample.time,
        sample.mass,
        sample.mass / cells.max(1) as f64,
        sample.max_speed,
    )
}

struct Writer<'a> {
    layout: &'a OutputLayout,
    store: CheckpointStore,
    pvd: PvdIndex,
    /// Fields already reported as not available.
    reported: Vec<Field>,
}

impl Writer<'_> {
    fn volume(
        &mut self,
        sim: &mut Simulation,
        config: &Config,
        log: &mut dyn FnMut(String),
    ) -> Result<(), SimError> {
        let path = self.layout.vtu_path(sim.step_count());
        let written = sim.write_volume(config, &path)?;
        for field in written.skipped {
            if !self.reported.contains(&field) {
                log(format!(
                    "output.vtk.fields: `{}` is not computed yet and is left out of the volume files",
                    field.name()
                ));
                self.reported.push(field);
            }
        }
        self.pvd.add(sim.time(), &self.pvd.relative(&path))?;
        Ok(())
    }
}

/// Runs the case at `config_path` until it is stopped. `log` receives one line per event.
pub fn run(
    config_path: &Path,
    options: RunOptions,
    log: &mut dyn FnMut(String),
) -> Result<RunOutcome, SimError> {
    // before anything of the run is started: a build with CUDA that finds no CUDA device
    options.sim.owner.on_this_machine()?;
    let mut control = RunControl::start(config_path, options.control.clone())?;
    for lint in control.config().lints() {
        log(format!("note: {lint}"));
    }
    let layout = control.layout().clone();
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
    // `[[geometry]]` files are relative to the configuration file
    let config_dir = config_path.parent().unwrap_or(Path::new("."));
    let mut sim = Simulation::new_in(control.config(), &options.sim, config_dir)?;
    if let Some(line) = sim.bodies_summary(0) {
        log(line);
    }
    // ==================== wall nodes: end
    let mut writer = Writer {
        layout: &layout,
        store: CheckpointStore::new(layout.checkpoint_dir()),
        pvd: PvdIndex::open(layout.pvd_path())?,
        reported: Vec::new(),
    };
    {
        let config = control.config();
        let units = config.units();
        let cells = sim.grid().cells(0);
        log(format!(
            "case `{}`: {} x {} x {} cells ({} fluid cells in {} patches, boundary layer included), dx0 = {} m, dt0 = {:e} s",
            config.case.name,
            cells[0],
            cells[1],
            cells[2],
            sim.fluid_cells(0),
            sim.grid().level_patches(0),
            units.dx0,
            units.dt0
        ));
        log(format!(
            "Re = {:.6}, lattice velocity {:.6} (Mach {:.4}), lattice viscosity {:.6e}, bulk/shear viscosity {}, sigma = {}, WALE constant {}",
            units.reynolds,
            units.lattice_velocity,
            units.mach,
            units.lattice_viscosity0,
            config.fluid.bulk_viscosity_ratio,
            config.collision.sigma,
            config.collision.wale_constant
        ));
        match (sim.exchange_sizes(0), sim.balance_settings()) {
            (Some(sizes), Some(balance)) => {
                log(format!(
                    "the GPU and the CPU share the grid: the GPU steps {} of {} patches ({:.1} %, {} of them along the cut, {} copies of CPU patches), the CPU {} on {} threads; {} bytes cross per step",
                    sizes.gpu_owned,
                    sizes.gpu_owned + sizes.cpu_owned,
                    100.0 * sizes.gpu_owned as f64 / (sizes.gpu_owned + sizes.cpu_owned) as f64,
                    sizes.gpu_border,
                    sizes.gpu_copies,
                    sizes.cpu_owned,
                    sim.cpu_threads(),
                    sizes.bytes_per_step()
                ));
                log(if balance.enabled {
                    format!(
                        "load balancing: a decision every {} steps while the cut moves, tolerance {}, at most {} patches per move (devices.balance); trace in {}",
                        balance.window,
                        balance.tolerance,
                        balance.max_patches,
                        balance_path(&layout).display()
                    )
                } else {
                    "load balancing is off (devices.balance.enabled): the cut stays where it is"
                        .to_string()
                });
                if let Some(limit) = config.devices.balance.gpu_memory_gb {
                    log(format!(
                        "devices.balance.gpu_memory_gb = {limit} is not applied yet: the GPU's share is not limited by memory ({:.2} GiB in use for this grid)",
                        sim.gpu_memory_bytes()? as f64 / (1u64 << 30) as f64
                    ));
                }
            }
            _ if sim.owner() != options.sim.owner => log(format!(
                "the kernels are built without CUDA: every patch is stepped by the CPU on {} threads",
                sim.cpu_threads()
            )),
            _ => log(format!(
                "every patch is stepped by the {} ({} = `{}`; without it both devices share the grid)",
                sim.owner().name(),
                crate::device::OWNER_ENV,
                sim.owner().name()
            )),
        }
    }
    if let Some(checkpoint) = control.restart_checkpoint()? {
        sim.restore(&checkpoint.path)?;
        writer.pvd.truncate_after(sim.time());
        log(format!(
            "continuing from {} (step {}, t = {} s)",
            checkpoint.path.display(),
            sim.step_count(),
            sim.time()
        ));
        for note in sim.take_notes() {
            log(note);
        }
    }
    let first_step = sim.step_count();
    for path in set_aside_later_checkpoints(&writer.store, first_step)? {
        log(format!(
            "a checkpoint of an earlier run lies after step {first_step}, where this run starts; it was moved to {}",
            path.display()
        ));
    }
    if sim.commands_settled() {
        log("the commanded velocities are at their targets (no ramp in progress)".to_string());
    } else {
        log(format!(
            "the commanded velocities move to their targets smoothly; a transition takes {:.6} s ({:.1} steps, startup.ramp_time)",
            sim.ramp_steps() * sim.units().dt0,
            sim.ramp_steps()
        ));
    }
    if control.config().output.surface.interval > 0 {
        log(
            "output.surface: wall-surface files are not written in this milestone; the setting is ignored"
                .to_string(),
        );
    }
    let cells = sim.fluid_cells(0);

    let (reference_velocity, convective_steps) = {
        let config = control.config();
        let units = config.units();
        (
            units.lattice_velocity,
            config.reference.length / config.reference.velocity / units.dt0,
        )
    };
    let sample_interval = options
        .sample_interval
        .unwrap_or_else(|| convective_steps.round().max(1.0) as u64)
        .max(1);
    let mut monitor = Monitor::new(reference_velocity, convective_steps);
    let mut history_file = open_series(&history_path(&layout), HISTORY_HEADER, first_step)?;
    let mut balance_file = match sim.owner() {
        Owner::Both => Some(open_series(
            &balance_path(&layout),
            TRACE_HEADER,
            first_step,
        )?),
        Owner::Gpu | Owner::Cpu => None,
    };
    let mut faces_file = match sim.boundary_counters(0) {
        Some(_) => Some(open_series(&faces_path(&layout), FACES_HEADER, first_step)?),
        None => None,
    };
    let mut history = Vec::new();
    // The sample at the first step is the reference of the first change; step 0 is also
    // the first line of the history.
    let initial = monitor.sample(&mut sim)?;
    if first_step == 0 {
        writeln!(history_file, "{}", history_line(&initial, cells))
            .map_err(SimError::io(history_path(&layout)))?;
        if let (Some(file), Some(line)) = (
            &mut faces_file,
            faces_line(&sim, initial.step, initial.time),
        ) {
            writeln!(file, "{line}").map_err(SimError::io(faces_path(&layout)))?;
        }
        history.push(initial);
    }

    let started = Instant::now();
    let mut interval_start = (Instant::now(), first_step);
    let mut mlups = 0.0;
    let mut steady = false;
    let mut slice_data_reported = false;
    let mut diverged = false;
    let mut gpu_memory = sim.gpu_memory_bytes()?;
    let progress = |sim: &Simulation, mlups: f64, gpu_memory: u64| Progress {
        step: sim.step_count(),
        time: sim.time(),
        cells_per_level: (0..sim.num_levels()).map(|l| sim.fluid_cells(l)).collect(),
        mlups,
        host_memory_bytes: sim.host_memory_bytes(),
        gpu_memory_bytes: vec![gpu_memory],
        extra: serde_json::json!({
            "solver": "lbm-sim",
            "owner": sim.owner().name(),
            "gpu_patches": (0..sim.num_levels()).map(|l| sim.split(l)).collect::<Vec<_>>(),
        }),
    };

    loop {
        for action in control.poll(&progress(&sim, mlups, gpu_memory)) {
            match action {
                Action::ConfigChanged { .. } => {
                    log(action.to_string());
                    sim.apply_runtime(control.config())?;
                }
                Action::Checkpoint(request) => {
                    let written = sim
                        .write_checkpoint(&writer.store, control.config(), false)
                        .map_err(|e| e.to_string());
                    if let Ok(info) = &written {
                        log(format!("checkpoint on request: {}", info.path.display()));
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
        if let Some(file) = &mut balance_file {
            for event in sim.take_balance_events(0) {
                writeln!(file, "{}", event.csv()).map_err(SimError::io(balance_path(&layout)))?;
                if let BalanceAction::Move(k) = event.action {
                    gpu_memory = sim.gpu_memory_bytes()?;
                    log(format!(
                        "load balancing at step {}: GPU computes {:.3} ms, CPU {:.3} ms per step; {} patches go to the {} ({:.1} ms), the GPU now steps {:.2} %",
                        event.step,
                        event.gpu.compute * 1e3,
                        event.cpu.compute * 1e3,
                        k.unsigned_abs(),
                        if k > 0 { "GPU" } else { "CPU" },
                        event.move_seconds * 1e3,
                        100.0 * (event.split as i64 + k) as f64 / event.n_patches.max(1) as f64
                    ));
                }
            }
        }

        // The configuration is read again at every step, so runtime changes of the
        // intervals take effect at once.
        let config = control.config();
        // a runtime key: the tolerance in effect at this step
        let steady_of_config = config
            .run
            .steady_tolerance
            .map(|tolerance| SteadyCriterion {
                tolerance,
                samples: STEADY_SAMPLES,
            });
        if due(step, config.output.vtk.interval) {
            writer.volume(&mut sim, config, log)?;
        }
        if !config.output.slice_data.is_empty() && !slice_data_reported {
            log("output.slice_data: only the compressible run writes slice data files; none are written".to_string());
            slice_data_reported = true;
        }
        for slice in &config.output.slice {
            if due(step, slice.interval) {
                match sim.render_slice(slice, config) {
                    Ok(image) => {
                        image.write_png(&layout.slice_path(&slice.name, step))?;
                        image.write_png(&layout.slice_latest_path(&slice.name))?;
                    }
                    Err(error) => log(format!("slice `{}` not written: {error}", slice.name)),
                }
            }
        }
        if due(step, config.checkpoint.interval) {
            let info = sim.write_checkpoint(&writer.store, config, false)?;
            log(format!("checkpoint: {}", info.path.display()));
            control.checkpoint_written(&info);
        }
        if due(step, sample_interval) {
            let sample = monitor.sample(&mut sim)?;
            let (since, from) = interval_start;
            mlups =
                cells as f64 * (step - from) as f64 / since.elapsed().as_secs_f64().max(1e-9) / 1e6;
            interval_start = (Instant::now(), step);
            log(describe(&sample, cells, mlups));
            if let Some(split) = sim.split(0) {
                let report = sim.take_device_report();
                log(format!(
                    "    devices: GPU {:.2} % of the patches; per step {:.3} ms, of which the CPU computes {:.3} ms and waits for the GPU {:.3} ms ({} steps without device timers, {} with)",
                    100.0 * split as f64 / sim.level_patches(0) as f64,
                    report.wall * 1e3,
                    report.cpu_compute * 1e3,
                    report.cpu_wait * 1e3,
                    report.untimed_steps,
                    report.timed_steps
                ));
            }
            writeln!(history_file, "{}", history_line(&sample, cells))
                .map_err(SimError::io(history_path(&layout)))?;
            if let (Some(file), Some(line)) =
                (&mut faces_file, faces_line(&sim, sample.step, sample.time))
            {
                writeln!(file, "{line}").map_err(SimError::io(faces_path(&layout)))?;
            }
            history.push(sample);
            if !sample.finite {
                diverged = true;
                control.request_stop(format!(
                    "a density or velocity is not finite at step {step}; the checkpoint of this state is marked as diverged"
                ));
            } else if let Some(criterion) = &options.steady.or(steady_of_config)
                // a flow whose lid is still being brought up to speed is not steady
                && sim.commands_settled()
                && monitor.is_steady(&sample, criterion)
            {
                steady = true;
                control.request_stop(format!(
                    "steady: the velocity changed by less than {:e} of the reference velocity per convective time in {} consecutive samples",
                    criterion.tolerance,
                    criterion.samples.max(1)
                ));
            }
        }
    }

    sim.flush()?;
    let wall_seconds = started.elapsed().as_secs_f64();
    let last_step = sim.step_count();
    let overall = cells as f64 * (last_step - first_step) as f64 / wall_seconds.max(1e-9) / 1e6;
    let config = control.config().clone();
    let store = writer.store.clone();
    let finalised = control
        .finalise(&progress(&sim, overall, gpu_memory), |_reason| {
            sim.write_checkpoint(&store, &config, diverged)
        })
        .map_err(|e| SimError::Finalise(e.to_string()))?;
    log(format!(
        "final checkpoint: {} (step {})",
        finalised.checkpoint.path.display(),
        finalised.checkpoint.step
    ));
    Ok(RunOutcome {
        finalised,
        first_step,
        last_step,
        steady,
        diverged,
        history,
        wall_seconds,
        mlups: overall,
        sim,
    })
}
