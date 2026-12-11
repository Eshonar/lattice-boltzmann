//! Case files and helpers shared by the integration tests.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::time::Duration;

use lbm_ctl::{ControlOptions, Interrupt};
use lbm_io::Config;
use lbm_sim::{Owner, RunOptions, SimOptions, Simulation};

/// A box with walls on its non-periodic faces whose `zmax` wall slides with `lid`.
#[derive(Clone, Debug)]
pub struct Case {
    pub name: String,
    /// Cells of the domain along each axis (multiples of 4).
    pub cells: [u32; 3],
    pub periodic: [bool; 3],
    /// Velocity of the wall at `zmax` in m/s; the reference velocity is 1 m/s.
    pub lid: [f64; 3],
    /// Velocity of the wall at `zmin` in m/s.
    pub floor: [f64; 3],
    /// Speed of 1 m/s in lattice units.
    pub lattice_velocity: f64,
    /// Kinematic viscosity in m^2/s; the reference length is 1 m.
    pub viscosity: f64,
    pub max_steps: u64,
    pub restart: &'static str,
    pub vtk_interval: u64,
    pub solid_cells: bool,
    pub slice_interval: u64,
    pub checkpoint_interval: u64,
    /// Lines appended to the `[storage]` table.
    pub storage: &'static str,
    /// `startup.ramp_time` in s; 0 starts the walls at full speed.
    pub ramp_time: f64,
    /// Lines of the `[devices.balance]` table.
    pub balance: &'static str,
}

impl Case {
    /// A closed cube of `n` cells along each edge of 1 m, Re = 100.
    pub fn cube(name: &str, n: u32) -> Case {
        Case {
            name: name.into(),
            cells: [n; 3],
            periodic: [false; 3],
            lid: [1.0, 0.0, 0.0],
            floor: [0.0; 3],
            lattice_velocity: 0.05,
            viscosity: 0.01,
            max_steps: 100,
            restart: "never",
            vtk_interval: 0,
            solid_cells: false,
            slice_interval: 0,
            checkpoint_interval: 0,
            storage: "format = \"fp64\"",
            ramp_time: 0.0,
            balance: "",
        }
    }

    /// The case as a configuration file whose output goes to `output_dir`.
    pub fn toml(&self, output_dir: &Path) -> String {
        // The edge along z is 1 m.
        let dx = 1.0 / f64::from(self.cells[2]);
        let max: Vec<f64> = self.cells.iter().map(|n| f64::from(*n) * dx).collect();
        format!(
            r#"[case]
name = "{name}"
output_dir = "{output}"

[reference]
length = 1.0
velocity = 1.0
lattice_velocity = {lattice_velocity}

[fluid]
density = 1.0
viscosity = {viscosity:e}
bulk_viscosity_ratio = 0.6

[domain]
min = [0.0, 0.0, 0.0]
max = [{mx}, {my}, {mz}]
dx0 = {dx}
periodic = [{px}, {py}, {pz}]

{lid}
[collision]
sigma = 0.98
wale_constant = 0.0

[startup]
ramp_time = {ramp_time:e}

[storage]
{storage}

[output.vtk]
interval = {vtk}
fields = ["density", "pressure", "velocity", "velocity_magnitude", "flags", "level"]
compress = true
solid_cells = {solid}

[[output.slice]]
name = "speed"
plane = "y"
position = {slice_at}
field = "velocity_magnitude"
interval = {slice}

[checkpoint]
interval = {checkpoint}
keep = 2

[control]
tcp = false

[devices.balance]
{balance}

[run]
max_steps = {max_steps}
restart = "{restart}"
"#,
            name = self.name,
            output = output_dir.display().to_string().replace('\\', "/"),
            lattice_velocity = self.lattice_velocity,
            viscosity = self.viscosity,
            mx = max[0],
            my = max[1],
            mz = max[2],
            px = self.periodic[0],
            py = self.periodic[1],
            pz = self.periodic[2],
            lid = if self.periodic[2] {
                String::new()
            } else {
                let mut walls = format!(
                    "[boundary.zmax]\ntype = \"wall\"\nvelocity = [{}, {}, {}]\n",
                    self.lid[0], self.lid[1], self.lid[2]
                );
                if self.floor != [0.0; 3] {
                    walls.push_str(&format!(
                        "\n[boundary.zmin]\ntype = \"wall\"\nvelocity = [{}, {}, {}]\n",
                        self.floor[0], self.floor[1], self.floor[2]
                    ));
                }
                walls
            },
            ramp_time = self.ramp_time,
            storage = self.storage,
            balance = self.balance,
            vtk = self.vtk_interval,
            solid = self.solid_cells,
            slice_at = 0.5 * max[1],
            slice = self.slice_interval,
            checkpoint = self.checkpoint_interval,
            max_steps = self.max_steps,
            restart = self.restart,
        )
    }

    /// The configuration of the case; the output directory is not used.
    pub fn config(&self) -> Config {
        self.config_in(Path::new("unused"))
    }

    /// The configuration of the case with its output in `output_dir`.
    pub fn config_in(&self, output_dir: &Path) -> Config {
        Config::from_toml_str(&self.toml(output_dir)).expect("test case is valid")
    }

    /// A simulation of the case on `owner`.
    pub fn simulation(&self, owner: Owner) -> Simulation {
        self.simulation_with(&sim_options(owner))
    }

    /// A simulation of the case with `options`.
    pub fn simulation_with(&self, options: &SimOptions) -> Simulation {
        Simulation::new(&self.config(), options).expect("simulation is built")
    }

    /// The time step in s.
    pub fn dt(&self) -> f64 {
        self.config().units().dt0
    }

    /// Writes the case file into a fresh directory and returns `(case file, output
    /// directory)`.
    pub fn write(&self, test: &str) -> (PathBuf, PathBuf) {
        let dir = fresh_dir(test);
        let output = dir.join("out");
        let path = dir.join("case.toml");
        std::fs::write(&path, self.toml(&output)).expect("case file is written");
        (path, output)
    }
}

/// An empty directory for one test under the target directory.
pub fn fresh_dir(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("old test directory is removed");
    }
    std::fs::create_dir_all(&dir).expect("test directory is created");
    dir
}

/// The owner a test runs on when it asks for `owner`. Built without CUDA
/// (`lbm_kernels::gpu_built`) the CPU takes the part of the GPU: a test then compares the
/// CPU with itself where it compares the devices, and checks everything else it checks.
pub fn test_owner(owner: Owner) -> Owner {
    if lbm_kernels::gpu_built() {
        owner
    } else {
        Owner::Cpu
    }
}

/// The options of a simulation inside a test. The load balancing depends on the clock
/// and is off unless a test asks for it.
pub fn sim_options(owner: Owner) -> SimOptions {
    SimOptions {
        owner: test_owner(owner),
        cpu_threads: Some(4),
        balance: Some(false),
        ..SimOptions::default()
    }
}

/// Options of a run inside a test: no Ctrl+C handler, and the files looked at by the
/// poll itself at every step (no probe thread).
pub fn run_options(owner: Owner) -> RunOptions {
    RunOptions {
        sim: sim_options(owner),
        control: ControlOptions {
            interrupt: Interrupt::None,
            settle: Duration::from_millis(20),
            file_check_interval: Duration::ZERO,
            ..ControlOptions::default()
        },
        steady: None,
        sample_interval: None,
    }
}

/// As [`run_options`], with the files watched the way a real run watches them: by the
/// probe thread of the control at its default interval.
pub fn run_options_with_probe(owner: Owner) -> RunOptions {
    let mut options = run_options(owner);
    options.control.file_check_interval = ControlOptions::DEFAULT_FILE_CHECK_INTERVAL;
    options
}

/// Advances `sim` by `steps` steps and waits for the device.
pub fn advance(sim: &mut Simulation, steps: u64) {
    for _ in 0..steps {
        sim.step().expect("step");
    }
    sim.flush().expect("flush");
}

/// The raw distribution slots of level 0 at the current step.
pub fn distribution_bits(sim: &mut Simulation) -> Vec<u64> {
    sim.sync_distributions().expect("download");
    sim.distribution_bits(0).to_vec()
}

/// Number of slots in which two buffers differ.
pub fn differing(a: &[u64], b: &[u64]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}
