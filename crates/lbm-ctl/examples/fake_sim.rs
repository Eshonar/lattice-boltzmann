//! A stand-in for the solver's time loop, to try the control path without a solver.
//!
//! ```text
//! cargo run -p lbm-ctl --release --example fake_sim -- cases/cavity3d.toml --step-ms 20
//! python tools/lbmctl.py --run-dir runs/cavity3d status
//! python tools/lbmctl.py --run-dir runs/cavity3d set output.slice[0].interval 10
//! python tools/lbmctl.py --run-dir runs/cavity3d slice --name mid_speed
//! python tools/lbmctl.py --run-dir runs/cavity3d stop
//! ```
//!
//! The "flow" is a made-up field that relaxes towards a travelling wave. Everything
//! around it is the real thing: the configuration with its file watcher, the control
//! server, pausing, VTK output of the volume and of a wall (the floor of the domain
//! stands in for one), PNG slices, checkpoints, restart, and the single stop path that
//! ends in `RunControl::finalise`. `tests/lbmctl.rs` runs this loop and drives it
//! with `tools/lbmctl.py`.

use std::path::Path;
use std::time::{Duration, Instant};

use lbm_core::PATCH_CELLS;
use lbm_ctl::{Action, ControlOptions, Finalised, Progress, RunControl, SliceDone, due};
use lbm_io::config::{Config, Field, SliceConfig, SurfaceField};
use lbm_io::{
    CellArray, CheckpointInfo, CheckpointReader, CheckpointStore, FieldView, OutputLayout,
    PatchGeom, PatchSet, PvdIndex, SliceImage, SliceSource, SurfaceArray, SurfaceMesh, VtpOptions,
    VtuOptions, render_slice, write_vtp, write_vtu,
};

type AnyError = Box<dyn std::error::Error + Send + Sync>;

/// The state of the made-up flow: the macroscopic buffer of `docs/spec/layout.md`
/// (density deviation and velocity, `macros[(p * 4 + k) * 64 + c]`) on level-0 patches.
pub struct FakeSim {
    patches: Vec<PatchGeom>,
    macros: Vec<f64>,
    pub step: u64,
    pub time: f64,
}

impl FakeSim {
    /// Covers the domain of `config` with level-0 patches, the fluid at rest.
    pub fn new(config: &Config) -> FakeSim {
        let cells = config.level0_cells();
        let dx = config.domain.dx0;
        let mut patches = Vec::new();
        for k in 0..cells[2] / 4 {
            for j in 0..cells[1] / 4 {
                for i in 0..cells[0] / 4 {
                    patches.push(PatchGeom {
                        origin: [
                            config.domain.min[0] + 4.0 * dx * i as f64,
                            config.domain.min[1] + 4.0 * dx * j as f64,
                            config.domain.min[2] + 4.0 * dx * k as f64,
                        ],
                        dx,
                        level: 0,
                    });
                }
            }
        }
        let macros = vec![0.0; patches.len() * 4 * PATCH_CELLS];
        FakeSim {
            patches,
            macros,
            step: 0,
            time: 0.0,
        }
    }

    pub fn cells(&self) -> u64 {
        (self.patches.len() * PATCH_CELLS) as u64
    }

    /// One step: every value moves a fraction of the way to a wave that travels in x.
    /// The fraction grows with the lattice viscosity, so `set fluid.viscosity` shows.
    pub fn advance(&mut self, config: &Config) {
        let units = config.units();
        let rate = (20.0 * units.lattice_viscosity0).clamp(0.0, 1.0);
        let wave = 2.0 * std::f64::consts::PI / (config.domain.max[0] - config.domain.min[0]);
        let phase = wave * units.lattice_velocity * self.step as f64;
        for (p, geom) in self.patches.iter().enumerate() {
            for c in 0..PATCH_CELLS {
                let x = geom.cell_center(c);
                let s = (wave * (x[0] - config.domain.min[0]) - phase).sin();
                let h = (wave * (x[2] - config.domain.min[2])).cos();
                let target = [
                    1.0e-3 * s * h,
                    units.lattice_velocity * (0.5 + 0.5 * s * h),
                    0.0,
                    units.lattice_velocity * 0.3 * (1.0 - h * h) * s,
                ];
                for (k, goal) in target.iter().enumerate() {
                    let value = &mut self.macros[(p * 4 + k) * PATCH_CELLS + c];
                    *value += rate * (goal - *value);
                }
            }
        }
        self.step += 1;
        self.time += units.dt0;
    }

    /// CRC-32 of the state, to compare two runs bit for bit.
    pub fn state_crc(&self) -> u32 {
        let mut bytes = Vec::with_capacity(self.macros.len() * 8);
        for value in &self.macros {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        crc32(&bytes)
    }

    fn progress(&self, started: Instant, steps_run: u64) -> Progress {
        let seconds = started.elapsed().as_secs_f64().max(1.0e-9);
        Progress {
            step: self.step,
            time: self.time,
            cells_per_level: vec![self.cells()],
            mlups: self.cells() as f64 * steps_run as f64 / seconds / 1.0e6,
            host_memory_bytes: (self.macros.len() * 8) as u64,
            gpu_memory_bytes: Vec::new(),
            extra: serde_json::json!({ "solver": "fake_sim" }),
        }
    }

    /// Writes the state through the store: temporary file, flush, rename, pointer file,
    /// rotation.
    fn write_checkpoint(
        &self,
        layout: &OutputLayout,
        config: &Config,
    ) -> Result<CheckpointInfo, AnyError> {
        let store = CheckpointStore::new(layout.checkpoint_dir());
        let meta = serde_json::json!({ "case": config.case.name, "patches": self.patches.len() });
        let mut writer = store.begin(self.step, self.time, meta)?;
        writer.write("level0/macros", &self.macros)?;
        writer.write_text("config.toml", &config.to_toml_string()?)?;
        Ok(store.commit(writer, config.checkpoint.keep as usize)?)
    }

    /// Continues from a checkpoint: the state comes back bit for bit.
    fn restore(&mut self, info: &CheckpointInfo) -> Result<(), AnyError> {
        let mut reader = CheckpointReader::open(&info.path)?;
        reader.read_into("level0/macros", &mut self.macros)?;
        self.step = reader.step();
        self.time = reader.time();
        Ok(())
    }

    fn source(&self, field: Field, config: &Config) -> Result<SliceSource<'_>, String> {
        let units = config.units();
        let velocity =
            FieldView::blocks(&self.macros[..], 4, 1, 3).scaled(units.velocity_scale(), 0.0);
        Ok(match field {
            Field::Density => SliceSource::Scalar(
                FieldView::blocks(&self.macros[..], 4, 0, 1).scaled(units.density, units.density),
            ),
            Field::VelocityX => SliceSource::Component(velocity, 0),
            Field::VelocityY => SliceSource::Component(velocity, 1),
            Field::VelocityZ => SliceSource::Component(velocity, 2),
            Field::VelocityMagnitude => SliceSource::Magnitude(velocity),
            Field::Level => SliceSource::Level,
            other => {
                return Err(format!(
                    "the fake simulation has no field `{}`",
                    other.name()
                ));
            }
        })
    }

    /// Draws one slice and writes it to `path`.
    fn write_slice(
        &self,
        slice: &SliceConfig,
        config: &Config,
        path: &Path,
    ) -> Result<SliceImage, String> {
        let source = self.source(slice.field, config)?;
        let title = format!(
            "{}  {} = {}  step {}  t = {:.4} s",
            slice.field.name(),
            slice.plane.name(),
            slice.position,
            self.step,
            self.time
        );
        let set = PatchSet::new(&self.patches);
        let image = render_slice(&set, slice.plane(), &source, &slice.options(Some(title)))
            .map_err(|e| e.to_string())?;
        image.write_png(path).map_err(|e| e.to_string())?;
        Ok(image)
    }

    fn write_vtk(
        &self,
        layout: &OutputLayout,
        config: &Config,
        index: &mut PvdIndex,
    ) -> Result<(), AnyError> {
        let units = config.units();
        let density =
            FieldView::blocks(&self.macros[..], 4, 0, 1).scaled(units.density, units.density);
        let velocity =
            FieldView::blocks(&self.macros[..], 4, 1, 3).scaled(units.velocity_scale(), 0.0);
        // `VtkConfig::array` gives the arrays the precision of output.vtk.precision.
        let vtk = &config.output.vtk;
        let mut arrays: Vec<CellArray> = Vec::new();
        for field in &vtk.fields {
            match field {
                Field::Density => arrays.push(vtk.array("density", density)),
                Field::Velocity => arrays.push(vtk.array("velocity", velocity)),
                _ => {}
            }
        }
        let options = VtuOptions {
            compression: config.output.vtk.compress.then_some(1),
            time: Some(self.time),
            step: Some(self.step),
            ..VtuOptions::default()
        };
        let path = layout.vtu_path(self.step);
        write_vtu(&path, &PatchSet::new(&self.patches), &arrays, &options)?;
        index.add(self.time, &index.relative(&path))?;
        Ok(())
    }

    /// Writes the floor of the domain as the wall surface: every cell on it is a wall
    /// element of two triangles, with values taken from the cell.
    fn write_surface(
        &self,
        layout: &OutputLayout,
        config: &Config,
        index: &mut PvdIndex,
    ) -> Result<(), AnyError> {
        let units = config.units();
        let floor = config.domain.min[2];
        let mut points = Vec::new();
        let mut element_of = Vec::new();
        let mut pressure = Vec::new();
        let mut shear = Vec::new();
        let mut level = Vec::new();
        for (p, geom) in self.patches.iter().enumerate() {
            if geom.origin[2] != floor {
                continue;
            }
            // The 16 cells of the patch that touch the floor are cells 0..16.
            for c in 0..16 {
                let centre = geom.cell_center(c);
                let h = 0.5 * geom.dx;
                let corner = |sx: f64, sy: f64| [centre[0] + sx * h, centre[1] + sy * h, floor];
                let element = pressure.len() as u32;
                points.extend([corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0)]);
                points.extend([corner(-1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)]);
                element_of.extend([element, element]);
                let value = |k: usize| self.macros[(p * 4 + k) * PATCH_CELLS + c];
                pressure.push(value(0) * units.pressure_scale());
                // A made-up wall friction: proportional to the velocity above the wall.
                let friction = units.density * config.fluid.viscosity * units.velocity_scale() / h;
                shear.push([value(1) * friction, value(2) * friction, 0.0]);
                level.push(geom.level);
            }
        }
        let mesh = SurfaceMesh::new(&points).with_elements(&element_of, pressure.len());
        let mut arrays = Vec::new();
        for field in &config.output.surface.fields {
            match field {
                SurfaceField::Pressure => {
                    arrays.push(SurfaceArray::per_element(field.name(), &pressure).as_f32());
                }
                SurfaceField::WallShearStress => {
                    arrays.push(SurfaceArray::per_element_vectors(field.name(), &shear).as_f32());
                }
                SurfaceField::Level => arrays.push(SurfaceArray::per_element(field.name(), &level)),
                _ => {}
            }
        }
        let options = VtpOptions {
            compression: config.output.surface.compress.then_some(1),
            element_array: config
                .output
                .surface
                .fields
                .contains(&SurfaceField::Element),
            time: Some(self.time),
            step: Some(self.step),
            ..VtpOptions::default()
        };
        let path = layout.surface_path(self.step);
        write_vtp(&path, &mesh, &arrays, &options)?;
        index.add(self.time, &index.relative(&path))?;
        Ok(())
    }
}

/// CRC-32 (IEEE) without a table, for the few kilobytes compared here.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (!(crc & 1)).wrapping_add(1));
        }
    }
    !crc
}

/// How a run of the loop ended.
pub struct Outcome {
    pub finalised: Finalised,
    /// The step the run started from: 0, or the step of the checkpoint it continued.
    pub first_step: u64,
    pub last_step: u64,
    pub state_crc: u32,
}

/// Runs the loop until something stops it. `step_delay` stands for the time a real
/// step takes; `log` receives one line per event.
pub fn run(
    config_path: &Path,
    options: ControlOptions,
    step_delay: Duration,
    log: &mut dyn FnMut(String),
) -> Result<Outcome, AnyError> {
    let mut control = RunControl::start(config_path, options)?;
    for lint in control.config().lints() {
        log(format!("note: {lint}"));
    }
    let layout = control.layout().clone();
    let mut sim = FakeSim::new(control.config());
    let mut pvd = PvdIndex::open(layout.pvd_path())?;
    let mut surface_pvd = PvdIndex::open(layout.surface_pvd_path())?;
    if let Some(checkpoint) = control.restart_checkpoint()? {
        sim.restore(&checkpoint)?;
        pvd.truncate_after(sim.time);
        surface_pvd.truncate_after(sim.time);
        log(format!(
            "continuing from {} (step {}, t = {} s)",
            checkpoint.path.display(),
            sim.step,
            sim.time
        ));
    }
    let first_step = sim.step;
    let started = Instant::now();

    loop {
        let progress = sim.progress(started, sim.step - first_step);
        for action in control.poll(&progress) {
            match action {
                Action::Checkpoint(request) => {
                    let written = sim
                        .write_checkpoint(&layout, control.config())
                        .map_err(|e| e.to_string());
                    if let Ok(info) = &written {
                        log(format!("checkpoint on request: {}", info.path.display()));
                    }
                    control.complete_checkpoint(request, written);
                }
                Action::Slice(request) => {
                    let drawn = sim
                        .write_slice(&request.slice, control.config(), &request.path)
                        .map(|image| SliceDone::new(&request.path, &image));
                    log(format!("slice on request: {}", request.path.display()));
                    control.complete_slice(request, drawn);
                }
                other => log(other.to_string()),
            }
        }
        if let Some(reason) = control.should_stop() {
            log(format!("stopping at step {}: {reason}", sim.step));
            break;
        }
        if control.is_paused() {
            control.idle(Duration::from_millis(50));
            continue;
        }

        std::thread::sleep(step_delay);
        // The configuration is read again every step, so runtime changes take effect.
        let config = control.config().clone();
        sim.advance(&config);

        if due(sim.step, config.output.vtk.interval) {
            sim.write_vtk(&layout, &config, &mut pvd)?;
        }
        if due(sim.step, config.output.surface.interval) {
            sim.write_surface(&layout, &config, &mut surface_pvd)?;
        }
        for slice in &config.output.slice {
            if due(sim.step, slice.interval) {
                let path = layout.slice_path(&slice.name, sim.step);
                match sim.write_slice(slice, &config, &path) {
                    Ok(image) => image.write_png(&layout.slice_latest_path(&slice.name))?,
                    Err(error) => log(format!("slice `{}` not written: {error}", slice.name)),
                }
            }
        }
        if due(sim.step, config.checkpoint.interval) {
            let info = sim.write_checkpoint(&layout, &config)?;
            control.checkpoint_written(&info);
            log(format!("checkpoint: {}", info.path.display()));
        }
    }

    let progress = sim.progress(started, sim.step - first_step);
    let config = control.config().clone();
    let finalised =
        control.finalise(&progress, |_reason| sim.write_checkpoint(&layout, &config))?;
    log(format!(
        "final checkpoint: {} (step {})",
        finalised.checkpoint.path.display(),
        finalised.checkpoint.step
    ));
    Ok(Outcome {
        finalised,
        first_step,
        last_step: sim.step,
        state_crc: sim.state_crc(),
    })
}

#[allow(dead_code)]
fn main() {
    let mut config_path = None;
    let mut step_ms = 20u64;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--step-ms" {
            step_ms = args
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| usage("--step-ms needs a number of milliseconds"));
        } else if config_path.is_none() {
            config_path = Some(arg);
        } else {
            usage(&format!("unexpected argument `{arg}`"));
        }
    }
    let Some(config_path) = config_path else {
        usage("no configuration file given");
    };
    let mut log = |line: String| println!("{line}");
    match run(
        Path::new(&config_path),
        ControlOptions::default(),
        Duration::from_millis(step_ms),
        &mut log,
    ) {
        Ok(outcome) => println!(
            "ran steps {}..{}; {}",
            outcome.first_step, outcome.last_step, outcome.finalised.reason
        ),
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    }
}

fn usage(problem: &str) -> ! {
    eprintln!("{problem}\nusage: fake_sim <config.toml> [--step-ms N]");
    std::process::exit(2);
}
