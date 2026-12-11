//! Open faces, symmetry planes, the absorbing layer and the free stream in the solver
//! driver (`docs/spec/boundary.md`), measured against the reference implementation
//! `lbm-bc` (`docs/reports/boundary.md`). The report of this work is
//! `docs/reports/farfield.md`.
//!
//! The boxes use cells of 1 m and steps of 1 s (reference velocity = lattice velocity),
//! so that every value of the case file is the lattice value: a pressure of `p` Pa is a
//! density deviation of `3 p`.

use std::f64::consts::PI;

use lbm_io::Config;
use lbm_sim::{Owner, SimOptions, Simulation};

const CS: f64 = 0.577_350_269_189_625_8;
const FACES: [&str; 6] = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"];

/// A box in lattice units.
#[derive(Clone, Debug)]
struct OpenBox {
    name: String,
    cells: [u32; 3],
    periodic: [bool; 3],
    /// Body of `[boundary.<face>]` for each face; `None` leaves the default (periodic or
    /// a wall at rest). A layer is given as more lines of the same text.
    faces: [Option<String>; 6],
    nu: f64,
    free_stream: [f64; 3],
    ramp_steps: f64,
    /// Reference velocity, which is also its lattice value.
    velocity: f64,
    length: f64,
    storage: &'static str,
}

impl OpenBox {
    fn new(name: &str, cells: [u32; 3], periodic: [bool; 3], nu: f64) -> OpenBox {
        OpenBox {
            name: name.into(),
            cells,
            periodic,
            faces: Default::default(),
            nu,
            free_stream: [0.0; 3],
            ramp_steps: 0.0,
            velocity: 0.05,
            length: f64::from(cells[1]),
            storage: "format = \"fp64\"",
        }
    }

    fn face(mut self, k: usize, body: &str) -> OpenBox {
        self.faces[k] = Some(body.to_string());
        self
    }

    fn toml(&self) -> String {
        let mut boundary = String::new();
        for (k, body) in self.faces.iter().enumerate() {
            if let Some(body) = body {
                let body = body.replace("LAYER", &format!("[boundary.{}.layer]", FACES[k]));
                boundary += &format!("[boundary.{}]\n{body}\n\n", FACES[k]);
            }
        }
        let c = self.cells;
        let p = self.periodic;
        format!(
            r#"[case]
name = "{name}"
output_dir = "runs/farfield/{name}"

[reference]
length = {length:e}
velocity = {velocity:e}
lattice_velocity = {velocity:e}

[fluid]
density = 1.0
viscosity = {nu:e}
bulk_viscosity_ratio = 0.6

[domain]
min = [0.0, 0.0, 0.0]
max = [{x}.0, {y}.0, {z}.0]
dx0 = 1.0
periodic = [{px}, {py}, {pz}]

[frame]
free_stream = [{u0:e}, {u1:e}, {u2:e}]

[startup]
ramp_time = {ramp:e}

[collision]
sigma = 0.98
wale_constant = 0.0

[storage]
{storage}

[control]
tcp = false

{boundary}"#,
            name = self.name,
            length = self.length,
            velocity = self.velocity,
            nu = self.nu,
            x = c[0],
            y = c[1],
            z = c[2],
            px = p[0],
            py = p[1],
            pz = p[2],
            u0 = self.free_stream[0],
            u1 = self.free_stream[1],
            u2 = self.free_stream[2],
            ramp = self.ramp_steps,
            storage = self.storage,
        )
    }

    fn simulation(&self, owner: Owner) -> Simulation {
        let config = Config::from_toml_str(&self.toml()).expect("case file");
        let options = SimOptions {
            owner: test_owner(owner),
            cpu_threads: Some(8),
            gpu_share: Some(0.5),
            balance: Some(false),
            ..SimOptions::default()
        };
        Simulation::new(&config, &options).expect("simulation")
    }
}

/// `[boundary.<face>]` bodies.
fn far_field() -> String {
    "type = \"far_field\"".into()
}

fn with_layer(body: &str, thickness: f64, attenuation: f64) -> String {
    format!(
        "{body}\nLAYER\nkind = \"sponge\"\nthickness = {thickness:e}\nattenuation = {attenuation:e}"
    )
}

/// Largest `|drho|` and `|u - u0|` over the fluid cells of the domain.
/// The free stream at the time of the step in lattice units: the velocity the outputs show
/// (`docs/spec/force.md` 3.1). [`Simulation::free_stream_lattice`] is its mean over the coming
/// step, half a step of the ramp ahead.
fn stream_at_time(sim: &Simulation) -> [f64; 3] {
    sim.units().velocity_to_lattice(sim.commands().frame.value_before(sim.step_count()))
}

fn deviation(sim: &mut Simulation, u0: [f64; 3]) -> (f64, f64) {
    let dense = sim.dense_macros().expect("macros");
    let mut worst = (0.0f64, 0.0f64);
    for v in &dense.values {
        worst.0 = worst.0.max(v[0].abs());
        for a in 0..3 {
            worst.1 = worst.1.max((v[1 + a] - u0[a]).abs());
        }
    }
    worst
}

// ------------------------------------------------------------------ free stream

/// A uniform free stream brought up from rest by the body force of the frame stays
/// uniform through every kind of open face (spec check 8; `lbm-bc`: largest density
/// deviation 2.6e-16 with mid-step values).
#[test]
fn free_stream_from_rest_stays_uniform() {
    let u = [0.094, 0.034, 0.0];
    let layer = |body: &str| with_layer(body, 6.0, 1.25);
    let cases: Vec<(&str, OpenBox)> = vec![
        (
            "far field on four faces",
            OpenBox::new("ramp_far", [24, 16, 4], [false, false, true], 1e-3)
                .face(0, &far_field())
                .face(1, &far_field())
                .face(2, &far_field())
                .face(3, &far_field()),
        ),
        (
            "velocity inlet, pressure outlet, far field",
            OpenBox::new("ramp_inlet", [24, 16, 4], [false, false, true], 1e-3)
                .face(
                    0,
                    "type = \"velocity_inlet\"
velocity = [0.0, 0.0, 0.0]",
                )
                .face(1, "type = \"pressure_outlet\"")
                .face(2, &far_field())
                .face(3, &far_field()),
        ),
        (
            "outflow, symmetry and layers on all open faces",
            OpenBox::new("ramp_layers", [24, 16, 8], [false, false, false], 1e-3)
                .face(
                    0,
                    &layer(
                        "type = \"velocity_inlet\"
velocity = [0.0, 0.0, 0.0]",
                    ),
                )
                .face(1, &layer("type = \"outflow\""))
                .face(2, &layer(&far_field()))
                .face(3, &layer("type = \"pressure_outlet\""))
                .face(4, "type = \"symmetry\"")
                .face(5, "type = \"symmetry\""),
        ),
    ];
    let tolerance = 1e-13;
    for (name, mut case) in cases {
        case.free_stream = u;
        case.ramp_steps = 300.0;
        let mut sim = case.simulation(Owner::Cpu);
        let mut worst = (0.0f64, 0.0f64);
        for _ in 0..40 {
            for _ in 0..10 {
                sim.step().expect("step");
            }
            let u_now = stream_at_time(&sim);
            let d = deviation(&mut sim, u_now);
            worst = (worst.0.max(d.0), worst.1.max(d.1));
        }
        let u_end = sim.free_stream_lattice(sim.step_count());
        println!(
            "{name}: ramp to {u:?} over 300 steps, 400 steps: max |drho| {:.2e}, max |u - U| {:.2e} (tolerance {tolerance:e}); U at the end {:?}",
            worst.0, worst.1, u_end
        );
        assert!((u_end[0] - u[0]).abs() < 1e-15);
        assert!(worst.0 < tolerance && worst.1 < tolerance);
    }
}

// --------------------------------------------------------------- plane waves

/// A plane sound-wave packet under a Gaussian envelope in x, periodic in y, as in
/// `crates/lbm-bc/tests/common/reflect.rs`.
#[derive(Clone, Copy, Debug)]
struct Packet {
    lambda: f64,
    theta_deg: f64,
    ny: u32,
    amp: f64,
    width: f64,
}

impl Packet {
    /// Wavelength 32 cells at 0 and 30 degrees. At 60 degrees `lbm-bc` took 37 cells in y
    /// (32.04 cells); patches of 4 cells allow 36, and the wavelength becomes 31.18.
    fn new(theta_deg: f64) -> Packet {
        let theta = theta_deg.to_radians();
        let (ny, lambda) = if theta_deg == 0.0 {
            (4, 32.0)
        } else {
            let ny = ((32.0 / theta.sin()) / 4.0).round() * 4.0;
            (ny as u32, ny * theta.sin())
        };
        Packet {
            lambda,
            theta_deg,
            ny,
            amp: 1e-5,
            width: 1.25 * lambda / theta.cos(),
        }
    }

    fn state(&self, x0: f64, x: [i64; 3]) -> (f64, [f64; 3]) {
        let theta = self.theta_deg.to_radians();
        let k = 2.0 * PI / self.lambda;
        let dx = x[0] as f64 - x0;
        let env = (-(dx / self.width).powi(2)).exp();
        let s = self.amp * env * (k * theta.cos() * dx + k * theta.sin() * x[1] as f64).cos();
        (s, [CS * s * theta.cos(), CS * s * theta.sin(), 0.0])
    }

    fn speed(&self) -> f64 {
        CS * self.theta_deg.to_radians().cos()
    }
}

const WINDOW: usize = 32;

/// Density deviation of the cells `interior - WINDOW <= x < interior`.
fn window(sim: &mut Simulation, interior: usize) -> Vec<f64> {
    let dense = sim.dense_macros().expect("macros");
    let mut out = Vec::new();
    for y in 0..dense.cells[1] {
        for x in interior - WINDOW..interior {
            out.push(dense.at(x, y, 0)[0]);
        }
    }
    out
}

/// Reflection coefficients of the faces `uppers` (body of `[boundary.xmax]`, depth of
/// its layer in cells) for `packet`, by the method of `lbm-bc`: a test box and a long
/// reference box start from the same packet, and the largest density difference in the
/// window in front of the layer, over the run, divided by the amplitude.
fn reflection(packet: &Packet, uppers: &[(String, f64)], nu: f64) -> Vec<(f64, usize)> {
    let thickest = uppers.iter().map(|u| u.1).fold(0.0, f64::max);
    let reach = 2.3 * packet.width;
    let x0 = (reach + 20.0).ceil();
    let v = packet.speed();
    let window_f = WINDOW as f64;
    let interior = (((thickest + 2.0 * reach + window_f) / v + (thickest + reach) / v) / (2.0 / v))
        .max(x0 + reach + window_f)
        .ceil() as usize
        + 8;
    // whole patches: every box length is `interior` plus a multiple of 4
    let interior = interior.div_ceil(4) * 4;
    let steps =
        ((interior as f64 - x0 + thickest + reach) / v + (thickest + reach) / v).ceil() as usize;
    let extension =
        (((steps as f64 - (interior as f64 - x0 - reach) / v) / (2.0 / v)).ceil() as usize + 16)
            .div_ceil(4)
            * 4;
    let make = |name: &str, length: usize, upper: &str| {
        let mut case = OpenBox::new(name, [length as u32, packet.ny, 4], [false, true, true], nu)
            .face(0, &far_field())
            .face(1, upper);
        case.length = 32.0;
        let mut sim = case.simulation(Owner::Cpu);
        sim.set_equilibrium(|x| packet.state(x0, x))
            .expect("initial packet");
        sim
    };
    let mut reference = make("wave_reference", interior + extension, &far_field());
    let mut boxes: Vec<Simulation> = uppers
        .iter()
        .enumerate()
        .map(|(i, (upper, depth))| make(&format!("wave_{i}"), interior + *depth as usize, upper))
        .collect();
    let mut worst = vec![(0.0f64, 0usize); boxes.len()];
    for step in 1..=steps {
        reference.step().expect("step");
        for sim in &mut boxes {
            sim.step().expect("step");
        }
        if step % 2 != 0 {
            continue;
        }
        let want = window(&mut reference, interior);
        for (sim, w) in boxes.iter_mut().zip(&mut worst) {
            let got = window(sim, interior);
            let d = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            if d > w.0 {
                *w = (d, step);
            }
        }
    }
    worst
        .into_iter()
        .map(|(d, s)| (d / packet.amp, s))
        .collect()
}

fn db(r: f64) -> f64 {
    20.0 * r.log10()
}

/// Reflection of a plane wave at a far-field face with and without an absorbing layer,
/// against the numbers of `lbm-bc` (`docs/reports/boundary.md` sections 4 and 6).
#[test]
#[ignore = "about four minutes: reflection measurement for docs/reports/farfield.md"]
fn plane_wave_reflection_matches_lbm_bc() {
    let nu = 1e-5;
    let layer = |l: f64, attenuation: f64| (with_layer(&far_field(), l, attenuation), l);
    let uppers = vec![
        (far_field(), 0.0),
        ("type = \"pressure_outlet\"".to_string(), 0.0),
        (
            "type = \"velocity_inlet\"
velocity = [0.0, 0.0, 0.0]"
                .to_string(),
            0.0,
        ),
        ("type = \"outflow\"".to_string(), 0.0),
        layer(32.0, 1.25),
        layer(32.0, 5.0),
        layer(64.0, 1.25),
    ];
    let names = [
        "far field, no layer",
        "pressure outlet, no layer",
        "velocity inlet, no layer",
        "outflow, no layer",
        "far field, layer 32 cells, attenuation 1.25",
        "far field, layer 32 cells, attenuation 5",
        "far field, layer 64 cells, attenuation 1.25",
    ];
    // lbm-bc, docs/reports/boundary.md: dB at 0, 30, 60 degrees
    let lbm_bc: [[f64; 3]; 7] = [
        [-11.3, -14.1, -20.7],
        [-0.2, -0.2, -0.5],
        [-0.0, -0.1, -0.7],
        [-11.4, -14.3, -21.1],
        [-31.0, -33.3, -15.1],
        [-74.4, -25.1, -10.9],
        [-30.6, -35.5, -27.0],
    ];
    let mut table = vec![[0.0; 3]; uppers.len()];
    for (j, theta) in [0.0, 30.0, 60.0].into_iter().enumerate() {
        let packet = Packet::new(theta);
        let r = reflection(&packet, &uppers, nu);
        for (i, (coefficient, at)) in r.into_iter().enumerate() {
            table[i][j] = db(coefficient);
            println!(
                "{theta:>4} deg (wavelength {:.2}, {} cells in y): {:<45} {:>7.1} dB (lbm-bc {:>6.1} dB), largest at step {at}",
                packet.lambda, packet.ny, names[i], table[i][j], lbm_bc[i][j]
            );
        }
    }
    // the same rules as lbm-bc: within 0.5 dB at 0 and 30 degrees, where the wave is the
    // same; at 60 degrees the wavelength differs by 3 % and only the trend is compared
    let tolerance = 0.5;
    for i in 0..uppers.len() {
        for j in 0..2 {
            let d = (table[i][j] - lbm_bc[i][j]).abs();
            println!(
                "{} at {} deg: {:.2} dB from lbm-bc (tolerance {tolerance})",
                names[i],
                [0, 30, 60][j],
                d
            );
            assert!(d < tolerance || table[i][j] < -60.0 && lbm_bc[i][j] < -60.0);
        }
    }
}

// ------------------------------------------------------------------------ ducts

/// Pressure-driven plane channel, 16 cells high and 32 long, nu = 0.05: flow rate and
/// profile against Poiseuille (`lbm-bc`: flow rate -0.205 %, profile 0.283 %).
#[test]
fn pressure_driven_duct_matches_poiseuille() {
    let (h, l, nu, drop) = (16usize, 32usize, 0.05, 2e-3);
    let (hf, lf) = (h as f64, l as f64);
    let flow = hf.powi(3) * drop / 3.0 / (12.0 * nu * lf);
    let rho_at = |x: f64| 1.0 + 0.5 * drop - drop * (x + 0.5) / lf;
    let u_at = |x: f64, y: f64| {
        let eta = y + 0.5;
        flow / (rho_at(x) * hf) * 6.0 * eta * (hf - eta) / (hf * hf)
    };
    // a pressure of p Pa is a density deviation of 3 p here
    let case = OpenBox::new(
        "duct_pressure",
        [l as u32, h as u32, 4],
        [false, false, true],
        nu,
    )
    .face(
        0,
        &format!(
            "type = \"pressure_outlet\"\npressure = {:e}",
            0.5 * drop / 3.0
        ),
    )
    .face(
        1,
        &format!(
            "type = \"pressure_outlet\"\npressure = {:e}",
            -0.5 * drop / 3.0
        ),
    );
    let mut sim = case.simulation(Owner::Cpu);
    sim.set_equilibrium(|x| {
        (
            rho_at(x[0] as f64) - 1.0,
            [u_at(x[0] as f64, x[1] as f64), 0.0, 0.0],
        )
    })
    .expect("initial state");
    for _ in 0..20_000 {
        sim.step().expect("step");
    }
    sim.reset_boundary_counters().expect("reset");
    for _ in 0..100 {
        sim.step().expect("step");
    }
    let c = *sim.boundary_counters(0).expect("counters");
    // per cell of depth: the box is 4 cells deep in z
    let inflow = c.total.faces[0].mass() / 100.0 / 4.0;
    let outflow = -c.total.faces[1].mass() / 100.0 / 4.0;
    let walls = c.total.faces[2].mass() + c.total.faces[3].mass();
    let dense = sim.dense_macros().expect("macros");
    let peak = u_at((l / 2) as f64, (h / 2) as f64);
    let profile = (0..h)
        .map(|y| (dense.at(l / 2, y, 0)[1] - u_at((l / 2) as f64, y as f64)).abs())
        .fold(0.0, f64::max)
        / peak;
    let error = inflow / flow - 1.0;
    println!(
        "pressure-driven channel {h} x {l}, nu = {nu}, 20000 steps: flow rate error {:+.3} % (lbm-bc -0.205 %), profile error {:.3} % of the peak (lbm-bc 0.283 %), (in - out) / flow {:+.1e}, walls {walls:.1e}; tolerance 0.5 % and 1e-6",
        100.0 * error,
        100.0 * profile,
        (inflow - outflow) / flow
    );
    assert!(error.abs() < 5e-3 && profile < 5e-3);
    assert!(((inflow - outflow) / flow).abs() < 1e-6);
    assert!(walls.abs() < 1e-15);
}

/// Duct 16 x 48 with a uniform velocity inlet and a pressure outlet: mass balance and
/// the flow the inlet carries (`lbm-bc`: in + out = -1.3e-16 of the inflow, inflow over
/// the sum of rho u over the inlet cells 0.985648).
#[test]
fn velocity_inlet_and_pressure_outlet_balance() {
    let (h, l, nu) = (16usize, 48usize, 0.05);
    let hf = h as f64;
    let u_in = 0.02 * 2.0 / 3.0;
    let case = OpenBox::new(
        "duct_inlet",
        [l as u32, h as u32, 4],
        [false, false, true],
        nu,
    )
    .face(
        0,
        &format!("type = \"velocity_inlet\"\nvelocity = [{u_in:e}, 0.0, 0.0]"),
    )
    .face(1, "type = \"pressure_outlet\"");
    let mut sim = case.simulation(Owner::Cpu);
    sim.set_equilibrium(|x| {
        let eta = x[1] as f64 + 0.5;
        (0.0, [u_in * 6.0 * eta * (hf - eta) / (hf * hf), 0.0, 0.0])
    })
    .expect("initial state");
    sim.sync_distributions().expect("sync");
    let (mass_before, _) = sim.mass_and_momentum(0);
    let steps = 12_000;
    for _ in 0..steps {
        sim.step().expect("step");
    }
    sim.sync_distributions().expect("sync");
    let (mass_after, _) = sim.mass_and_momentum(0);
    let counted = sim
        .boundary_counters(0)
        .expect("counters")
        .total
        .total()
        .mass();
    let closure = (mass_after - mass_before) - counted;
    sim.reset_boundary_counters().expect("reset");
    for _ in 0..100 {
        sim.step().expect("step");
    }
    let c = *sim.boundary_counters(0).expect("counters");
    let per_step = |k: usize| c.total.faces[k].mass() / 100.0;
    let (inflow, outflow, walls) = (per_step(0), per_step(1), per_step(2) + per_step(3));
    let dense = sim.dense_macros().expect("macros");
    let nominal: f64 = (0..h)
        .map(|y| (1.0 + dense.at(0, y, 0)[0]) * u_in * 4.0)
        .sum();
    let cells = (h * l * 4) as f64;
    println!(
        "duct {h} x {l}, uniform inlet {u_in:.5}, {steps} steps: mass per step in {inflow:.9e}, out {outflow:.9e}, walls {walls:.1e}; (in + out) / in = {:+.2e} (tolerance 1e-7); counted / sum of rho u over the inlet cells = {:.6} (lbm-bc 0.985648); mass change minus counters over the run {closure:.2e} = {:.1e} per cell and step (tolerance 1e-17)",
        (inflow + outflow) / inflow,
        inflow / nominal,
        closure / (cells * steps as f64)
    );
    assert!(((inflow + outflow) / inflow).abs() < 1e-7);
    assert!(walls.abs() < 1e-15);
    assert!(closure.abs() < 1e-17 * cells * steps as f64);
    assert!((inflow / nominal - 0.985648).abs() < 2e-3);
}

// ---------------------------------------------------------------- devices

/// A box with every kind of face, layers, a solid block and a free stream that rises
/// during the run.
fn mixed_box(name: &str) -> OpenBox {
    let mut case = OpenBox::new(name, [32, 24, 12], [false, false, false], 2e-3)
        .face(
            0,
            &with_layer(
                "type = \"velocity_inlet\"\nvelocity = [0.01, 0.002, 0.0]",
                8.0,
                1.25,
            ),
        )
        .face(
            1,
            &with_layer("type = \"pressure_outlet\"\npressure = 1e-5", 8.0, 1.25),
        )
        .face(2, &with_layer(&far_field(), 6.0, 1.25))
        .face(
            3,
            "type = \"outflow\"\nvelocity_gradient = [1e-5, 0.0, 0.0]",
        )
        .face(4, "type = \"symmetry\"")
        .face(5, "type = \"wall\"\nvelocity = [0.01, 0.0, 0.0]");
    case.free_stream = [0.05, 0.01, 0.0];
    case.ramp_steps = 40.0;
    case
}

/// The owner a test runs on when it asks for `owner`: built without CUDA the CPU takes the
/// part of the GPU, as in `common::test_owner` of the other tests.
fn test_owner(owner: Owner) -> Owner {
    if lbm_kernels::gpu_built() {
        owner
    } else {
        Owner::Cpu
    }
}

fn solid_block(case: &OpenBox, owner: Owner, share: f64) -> Simulation {
    let config = Config::from_toml_str(&case.toml()).expect("case file");
    let options = SimOptions {
        owner: test_owner(owner),
        cpu_threads: Some(8),
        gpu_share: Some(share),
        balance: Some(false),
        solid_box: Some([[12, 8, 4], [18, 14, 8]]),
        ..SimOptions::default()
    };
    Simulation::new(&config, &options).expect("simulation")
}

fn state_bits(sim: &mut Simulation) -> (Vec<u64>, String) {
    sim.sync_distributions().expect("sync");
    let f = sim.distribution_bits(0).to_vec();
    let counters = sim
        .boundary_counters(0)
        .expect("counters")
        .to_json()
        .to_string();
    (f, counters)
}

/// The CPU, the GPU and the two together give the same bits, also when the cut moves
/// during the run.
#[test]
fn open_faces_are_bit_identical_on_every_device_split() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    for (case, storage) in [
        (mixed_box("mixed_fp64"), "format = \"fp64\""),
        (mixed_box("mixed_fx64"), "format = \"fx64\"\nfrac_bits = 52"),
    ] {
        let case = OpenBox { storage, ..case };
        let steps = 60;
        let mut cpu = solid_block(&case, Owner::Cpu, 0.5);
        for _ in 0..steps {
            cpu.step().expect("step");
        }
        let want = state_bits(&mut cpu);
        let mut runs = Vec::new();
        let mut gpu = solid_block(&case, Owner::Gpu, 0.5);
        for _ in 0..steps {
            gpu.step().expect("step");
        }
        runs.push(("GPU alone".to_string(), state_bits(&mut gpu)));
        for share in [0.3, 0.8] {
            let mut both = solid_block(&case, Owner::Both, share);
            for step in 0..steps {
                if step == 25 {
                    let n = both.level_patches(0) as i64;
                    both.move_split(0, n / 5).expect("move the cut");
                }
                if step == 45 {
                    both.move_split(0, -7).expect("move the cut");
                }
                both.step().expect("step");
            }
            runs.push((
                format!("both, GPU share {share}, cut moved twice"),
                state_bits(&mut both),
            ));
        }
        for (name, got) in runs {
            let differing = got.0.iter().zip(&want.0).filter(|(a, b)| a != b).count();
            println!(
                "{} ({}): {name}: {differing} of {} distribution slots differ from the CPU run, counters {}",
                case.name,
                storage.replace('\n', ", "),
                want.0.len(),
                if got.1 == want.1 {
                    "identical"
                } else {
                    "differ"
                }
            );
            assert_eq!(differing, 0);
            assert_eq!(got.1, want.1);
        }
    }
}

/// The absorbing layer runs on several threads when it is large; the number of threads
/// does not change a bit.
#[test]
fn the_number_of_threads_does_not_change_the_layer() {
    let mut case = OpenBox::new("layer_threads", [64, 64, 8], [false, false, true], 2e-3)
        .face(0, &with_layer(&far_field(), 16.0, 1.25))
        .face(1, &with_layer("type = \"outflow\"", 16.0, 1.25))
        .face(2, &with_layer(&far_field(), 16.0, 1.25))
        .face(3, &with_layer(&far_field(), 16.0, 1.25));
    case.free_stream = [0.05, 0.02, 0.0];
    case.ramp_steps = 20.0;
    let config = Config::from_toml_str(&case.toml()).expect("case file");
    let run = |threads: usize| {
        let options = SimOptions {
            owner: Owner::Cpu,
            cpu_threads: Some(threads),
            balance: Some(false),
            ..SimOptions::default()
        };
        let mut sim = Simulation::new(&config, &options).expect("simulation");
        // a disturbance, so that the layer has something to do
        sim.set_equilibrium(|x| {
            let r2 = ((x[0] - 40) * (x[0] - 40) + (x[1] - 20) * (x[1] - 20)) as f64;
            (1e-3 * (-r2 / 50.0).exp(), [0.0; 3])
        })
        .expect("initial state");
        for _ in 0..30 {
            sim.step().expect("step");
        }
        let layer_cells = sim.open_level(0).map_or(0, |o| o.layer_cells());
        (state_bits(&mut sim), layer_cells)
    };
    let (want, cells) = run(1);
    for threads in [3, 8] {
        let (got, _) = run(threads);
        let differing = got.0.iter().zip(&want.0).filter(|(a, b)| a != b).count();
        println!(
            "{cells} layer cells, 30 steps on {threads} threads against one: {differing} distribution slots differ (tolerance 0), counters {}",
            if got.1 == want.1 {
                "identical"
            } else {
                "differ"
            }
        );
        assert_eq!(differing, 0);
        assert_eq!(got.1, want.1);
    }
}

/// A run restarted from a checkpoint taken while the free stream is still rising goes
/// on bit for bit, counters included, also on another device.
#[test]
fn a_restart_continues_open_faces_and_counters_bit_for_bit() {
    let case = mixed_box("mixed_restart");
    let config = Config::from_toml_str(&case.toml()).expect("case file");
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("farfield_restart");
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("old test directory");
    }
    std::fs::create_dir_all(&dir).expect("test directory");
    let store = lbm_io::CheckpointStore::new(dir);
    let mut live = solid_block(&case, Owner::Cpu, 0.5);
    for _ in 0..25 {
        live.step().expect("step");
    }
    let info = live
        .write_checkpoint(&store, &config, false)
        .expect("checkpoint");
    for _ in 0..30 {
        live.step().expect("step");
    }
    let want = state_bits(&mut live);
    for owner in [Owner::Cpu, Owner::Both] {
        let mut restarted = solid_block(&case, owner, 0.5);
        restarted.restore(&info.path).expect("restore");
        for _ in 0..30 {
            restarted.step().expect("step");
        }
        let got = state_bits(&mut restarted);
        let differing = got.0.iter().zip(&want.0).filter(|(a, b)| a != b).count();
        println!(
            "checkpoint at step 25 of 40 ramp steps, 30 more steps on {owner:?}: {differing} distribution slots differ from the uninterrupted run (tolerance 0), counters {}",
            if got.1 == want.1 {
                "identical"
            } else {
                "differ"
            }
        );
        assert_eq!(differing, 0);
        assert_eq!(got.1, want.1);
    }
}

/// The counters close the balance of mass and momentum of the whole domain
/// (spec checks 11 and 12): change of the total minus the counted faces, solids, layers
/// and body force.
#[test]
fn counters_close_the_balance() {
    for storage in ["format = \"fp64\"", "format = \"fx64\"\nfrac_bits = 52"] {
        let case = OpenBox {
            storage,
            ..mixed_box("mixed_balance")
        };
        balance_of(&case);
    }
}

fn balance_of(case: &OpenBox) {
    let mut sim = solid_block(case, Owner::Cpu, 0.5);
    sim.sync_distributions().expect("sync");
    let (mass0, mom0) = sim.mass_and_momentum(0);
    let steps = 120;
    let mut worst_step = 0.0f64;
    let mut previous = mass0;
    for _ in 0..steps {
        sim.step().expect("step");
        sim.sync_distributions().expect("sync");
        let (mass, _) = sim.mass_and_momentum(0);
        let c = sim.boundary_counters(0).expect("counters");
        worst_step = worst_step.max((mass - previous - c.last.total().mass()).abs());
        previous = mass;
    }
    let (mass1, mom1) = sim.mass_and_momentum(0);
    let c = *sim.boundary_counters(0).expect("counters");
    let total = c.total.total();
    let cells = sim.fluid_cells(0) as f64;
    let mass_error = (mass1 - mass0) - total.mass();
    let momentum_error: [f64; 3] = std::array::from_fn(|a| {
        (mom1[a] - mom0[a]) - total.momentum()[a] - c.body_force[a].value()
    });
    let scale = c.body_force[0].value().abs();
    println!(
        "{}: {steps} steps, {cells} cells: mass change minus counters {mass_error:.2e} = {:.1e} per cell and step (tolerance 1e-17), worst single step {worst_step:.2e}; momentum change minus counters and body force [{:.2e}, {:.2e}, {:.2e}] (body force put in {scale:.3e}, tolerance 1e-12 of it); faces: {:?}",
        case.storage.replace('\n', ", "),
        mass_error / (cells * steps as f64),
        momentum_error[0],
        momentum_error[1],
        momentum_error[2],
        c.total.faces.map(|t| t.mass())
    );
    assert!(mass_error.abs() < 1e-17 * cells * steps as f64);
    for e in momentum_error {
        assert!(e.abs() < 1e-12 * scale.max(1.0));
    }
}

// ------------------------------------------------------------------------- cost

/// Time per step of the box of `cases/farfield_box.toml` (192 x 128 x 4 cells) with
/// periodic faces, with open faces, and with open faces and absorbing or matched layers 16
/// cells deep (matched: sigma_max 0.2, the limit of spec 8.1), on each device. The runs take
/// turns, and the best of three rounds counts: the machine is shared with other work.
#[test]
#[ignore = "timing for docs/reports/farfield.md, about a minute"]
fn cost_of_open_faces_and_layers() {
    let make = |name: &str, depth: Option<f64>, matched: bool| {
        let periodic = depth.is_none();
        let mut case = OpenBox::new(name, [192, 128, 4], [periodic, periodic, true], 0.004);
        if let Some(depth) = depth {
            let body = |b: &str| {
                if depth > 0.0 && matched {
                    with_pml(b, depth, 0.2 * depth)
                } else if depth > 0.0 {
                    with_layer(b, depth, 1.25)
                } else {
                    b.to_string()
                }
            };
            case = case
                .face(0, &body(&far_field()))
                .face(1, &body("type = \"outflow\""))
                .face(2, &body(&far_field()))
                .face(3, &body(&far_field()));
        }
        case.free_stream = [0.05, 0.0, 0.0];
        case.ramp_steps = 100.0;
        case
    };
    let cases = [
        ("periodic", make("cost_periodic", None, false)),
        ("open faces, no layer", make("cost_open", Some(0.0), false)),
        (
            "open faces, layers 16 cells",
            make("cost_layers", Some(16.0), false),
        ),
        (
            "open faces, matched layers 16 cells",
            make("cost_matched", Some(16.0), true),
        ),
    ];
    let cells = 192.0 * 128.0 * 4.0;
    let steps = 200;
    for owner in [Owner::Cpu, Owner::Gpu, Owner::Both] {
        let mut sims: Vec<Simulation> = cases
            .iter()
            .map(|(_, case)| {
                let config = Config::from_toml_str(&case.toml()).expect("case file");
                let options = SimOptions {
                    owner,
                    cpu_threads: Some(8),
                    balance: Some(false),
                    ..SimOptions::default()
                };
                Simulation::new(&config, &options).expect("simulation")
            })
            .collect();
        for sim in &mut sims {
            for _ in 0..20 {
                sim.step().expect("step");
            }
            sim.flush().expect("flush");
        }
        let mut best = vec![f64::INFINITY; cases.len()];
        for _ in 0..3 {
            for (i, sim) in sims.iter_mut().enumerate() {
                let started = std::time::Instant::now();
                for _ in 0..steps {
                    sim.step().expect("step");
                }
                sim.flush().expect("flush");
                best[i] = best[i].min(started.elapsed().as_secs_f64() / steps as f64);
            }
        }
        for (i, (name, _)) in cases.iter().enumerate() {
            let layer_cells = sims[i].open_level(0).map_or(0, |o| o.layer_cells());
            let matched = sims[i].open_level(0).map_or(0, |o| o.matched_cells());
            println!(
                "{owner:?}, {name}: {:.3} ms per step, {:.1} MLUPS over the {cells} cells of the domain, {:+.3} ms per step against periodic ({layer_cells} layer cells, {matched} of them matched)",
                best[i] * 1e3,
                cells / best[i] / 1e6,
                (best[i] - best[0]) * 1e3
            );
        }
    }
}

// --------------------------------------------------------------- square cylinder

/// A square cylinder (walls on cell faces) of 8 cells in a free stream started from rest,
/// Re = 100, far field on the x and y faces with a layer in front of the outlet: the run
/// is stable, and drag and Strouhal number are compared with the literature (Sohankar et
/// al. 1998: Cd 1.48, St 0.146 at 5 % blockage; Darekar & Sherwin 2001: Cd 1.49,
/// St 0.145). The blockage here is 6.25 %.
#[test]
#[ignore = "about seven minutes on the CPU: drag and shedding for docs/reports/farfield.md"]
fn square_cylinder_drag_and_strouhal() {
    use std::io::Write;
    let d = 8i64;
    let (nx, ny) = (24 * d, 16 * d);
    let u = 0.05;
    let re = 100.0;
    let nu = u * d as f64 / re;
    let mut case = OpenBox::new(
        "square_cylinder",
        [nx as u32, ny as u32, 4],
        [false, false, true],
        nu,
    )
    .face(0, &far_field())
    .face(1, &with_layer(&far_field(), (2 * d) as f64, 1.25))
    .face(2, &far_field())
    .face(3, &far_field());
    case.free_stream = [u, 0.0, 0.0];
    case.velocity = u;
    case.length = d as f64;
    case.ramp_steps = 5.0 * d as f64 / u;
    let config = Config::from_toml_str(&case.toml()).expect("case file");
    let x0 = 8 * d;
    let y0 = ny / 2 - d / 2;
    // the CPU unless LBM_SIM_OWNER asks for a device
    let owner = if std::env::var(lbm_sim::OWNER_ENV).is_ok() {
        Owner::from_env().expect("owner")
    } else {
        Owner::Cpu
    };
    let options = SimOptions {
        owner,
        cpu_threads: Some(8),
        balance: Some(false),
        solid_box: Some([[x0, y0, 0], [x0 + d, y0 + d, 4]]),
        ..SimOptions::default()
    };
    let mut sim = Simulation::new(&config, &options).expect("simulation");
    // The box and the body are mirror-symmetric about y = ny / 2, and so is the
    // arithmetic: without a seed the wake stays symmetric (lift 0 to rounding after 70
    // D/U). A blob of cross flow behind the body, of 1 % of the free stream, seeds the
    // antisymmetric mode.
    let (xc, yc) = ((x0 + 2 * d) as f64, ny as f64 / 2.0);
    let df = d as f64;
    sim.set_equilibrium(|x| {
        let r2 = (x[0] as f64 + 0.5 - xc).powi(2) + (x[1] as f64 + 0.5 - yc).powi(2);
        (0.0, [0.0, 0.01 * u * (-r2 / (df * df)).exp(), 0.0])
    })
    .expect("seed");
    let convective = d as f64 / u;
    let steps = (150.0 * convective) as usize;
    let measure_from = (70.0 * convective) as usize;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/farfield");
    std::fs::create_dir_all(&dir).expect("runs/farfield");
    let mut out = std::fs::File::create(dir.join("square_cylinder_forces.csv")).expect("file");
    writeln!(out, "step,time_convective,cd,cl").expect("write");
    let norm = 0.5 * u * u * d as f64 * 4.0;
    let mut cd = Vec::new();
    let mut cl = Vec::new();
    let started = std::time::Instant::now();
    for step in 0..steps {
        sim.step().expect("step");
        let c = sim.boundary_counters(0).expect("counters");
        // the force on the body is what the fluid lost to it
        let f = c.last.solids.momentum().map(|m| -m);
        let (drag, lift) = (f[0] / norm, f[1] / norm);
        assert!(
            drag.is_finite() && lift.is_finite(),
            "diverged at step {step}"
        );
        if step % 10 == 0 {
            writeln!(
                out,
                "{step},{:.4},{drag:.6},{lift:.6}",
                step as f64 / convective
            )
            .expect("write");
        }
        if step >= measure_from {
            cd.push(drag);
            cl.push(lift);
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let mean_cd = cd.iter().sum::<f64>() / cd.len() as f64;
    // shedding period from the upward zero crossings of the lift
    let mean_cl = cl.iter().sum::<f64>() / cl.len() as f64;
    let crossings: Vec<f64> = cl
        .windows(2)
        .enumerate()
        .filter(|(_, w)| w[0] - mean_cl < 0.0 && w[1] - mean_cl >= 0.0)
        .map(|(i, w)| i as f64 + (mean_cl - w[0]) / (w[1] - w[0]))
        .collect();
    let periods = crossings.len().saturating_sub(1);
    assert!(
        periods >= 5,
        "{periods} shedding periods; mean Cd {mean_cd}"
    );
    let period = (crossings[crossings.len() - 1] - crossings[0]) / periods as f64;
    let st = d as f64 / (period * u);
    let cl_amp = cl.iter().map(|v| (v - mean_cl).abs()).fold(0.0, f64::max);
    sim.sync_distributions().expect("sync");
    let (mass, _) = sim.mass_and_momentum(0);
    println!(
        "square cylinder D = {d} cells in {nx} x {ny}, Re = {re}, U = {u}, {steps} steps ({:.0} D/U) in {seconds:.1} s on {:?}: mean Cd {mean_cd:.4} (Sohankar 1.48, Darekar & Sherwin 1.49), St {st:.4} over {periods} periods (literature 0.145 to 0.148), lift amplitude {cl_amp:.3}, mass deviation per cell at the end {:.2e}",
        steps as f64 / convective,
        owner,
        mass / sim.fluid_cells(0) as f64
    );
    assert!((1.3..1.8).contains(&mean_cd), "Cd {mean_cd}");
    assert!((0.13..0.17).contains(&st), "St {st}");
}

// --------------------------------------------------------------- matched layers

/// A body of `[boundary.<face>]` with a matched layer (`docs/spec/boundary.md` 8.1).
fn with_pml(body: &str, thickness: f64, attenuation: f64) -> String {
    format!(
        "{body}\nLAYER\nkind = \"pml\"\nthickness = {thickness:e}\nattenuation = {attenuation:e}"
    )
}

/// White noise of amplitude `amp` in `[-amp, amp)`, the same for the same cell and `salt`.
fn noise(x: [i64; 3], salt: u64, amp: f64) -> f64 {
    let mut h = salt.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for v in x {
        h = (h ^ (v as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 31;
    }
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 29;
    amp * (2.0 * ((h >> 11) as f64 / (1u64 << 53) as f64) - 1.0)
}

/// A box with matched layers on four faces and symmetry planes on the other two. Every
/// face's target is the free stream.
fn matched_box(name: &str, cells: [u32; 3]) -> OpenBox {
    // sigma_max = 0.2, the limit of spec 8.1
    let pml_x = |body: &str| with_pml(body, 8.0, 1.6);
    let pml_y = |body: &str| with_pml(body, 6.0, 1.2);
    OpenBox::new(name, cells, [false, false, false], 1e-3)
        .face(
            0,
            &pml_x(
                "type = \"velocity_inlet\"
velocity = [0.0, 0.0, 0.0]",
            ),
        )
        .face(1, &pml_x("type = \"outflow\""))
        .face(2, &pml_y(&far_field()))
        .face(3, &pml_y("type = \"pressure_outlet\""))
        .face(4, "type = \"symmetry\"")
        .face(5, "type = \"symmetry\"")
}

/// Fluid in the target state of the matched layers stays in it, and the layers write
/// nothing outside their bands (spec check 20).
#[test]
fn matched_layers_leave_the_target_state_alone() {
    let u = [0.094, 0.034, 0.0];
    // A free stream brought up from rest: the target moves with the commanded stream, and
    // the fluid follows it everywhere (as spec check 8 for the absorbing layer).
    let mut case = matched_box("pml_ramp", [24, 16, 8]);
    case.free_stream = u;
    case.ramp_steps = 300.0;
    let mut sim = case.simulation(Owner::Cpu);
    let matched = sim.open_level(0).map_or(0, |o| o.matched_cells());
    let mut worst = (0.0f64, 0.0f64);
    for _ in 0..40 {
        for _ in 0..10 {
            sim.step().expect("step");
        }
        let u_now = stream_at_time(&sim);
        let d = deviation(&mut sim, u_now);
        worst = (worst.0.max(d.0), worst.1.max(d.1));
    }
    println!(
        "matched layers on four faces ({matched} cells), ramp to {u:?} over 300 steps, 400 steps: max |drho| {:.2e}, max |u - U| {:.2e} (tolerance 1e-13)",
        worst.0, worst.1
    );
    assert!(matched > 0);
    assert!(worst.0 < 1e-13 && worst.1 < 1e-13);

    // The stream at the target from the start. Without a ramp the stream jumps to its
    // value during the first step; the uniform state is put in after it.
    let mut case = matched_box("pml_steady", [24, 16, 8]);
    case.free_stream = u;
    let mut sim = case.simulation(Owner::Cpu);
    sim.step().expect("step");
    let u0 = sim.free_stream_lattice(sim.step_count());
    sim.set_equilibrium(|_| (0.0, u0)).expect("uniform stream");
    let mut worst = (0.0f64, 0.0f64);
    for _ in 0..30 {
        for _ in 0..10 {
            sim.step().expect("step");
        }
        let u_now = sim.free_stream_lattice(sim.step_count());
        let d = deviation(&mut sim, u_now);
        worst = (worst.0.max(d.0), worst.1.max(d.1));
    }
    println!(
        "the same box in the stream {u0:?} from the start, 300 steps: max |drho| {:.2e}, max |u - U| {:.2e} (tolerance 1e-14)",
        worst.0, worst.1
    );
    assert!(worst.0 < 1e-14 && worst.1 < 1e-14);

    // One step from a disturbed state, against the same box with absorbing layers of the
    // same strength: the two differ only in the bands and in the cells next to them, which
    // the band cells stream into.
    let cells = [32u32, 24, 8];
    let disturbed = |x: [i64; 3]| {
        (
            noise(x, 1, 1e-3),
            [noise(x, 2, 1e-3), noise(x, 3, 1e-3), noise(x, 4, 1e-3)],
        )
    };
    let run = |case: OpenBox| {
        let mut sim = case.simulation(Owner::Cpu);
        sim.set_equilibrium(disturbed).expect("disturbance");
        sim.step().expect("step");
        sim.dense_macros().expect("macros")
    };
    let matched = run(matched_box("pml_one_step", cells));
    let plain = {
        let mut case = matched_box("sponge_one_step", cells);
        for body in case.faces.iter_mut().flatten() {
            *body = body.replace("kind = \"pml\"", "kind = \"sponge\"");
        }
        run(case)
    };
    let (tx, ty) = (8usize, 6usize);
    let (nx, ny, nz) = (cells[0] as usize, cells[1] as usize, cells[2] as usize);
    let (mut outside, mut outside_differ, mut near_differ) = (0usize, 0usize, 0usize);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let a = matched.at(x, y, z).map(f64::to_bits);
                let b = plain.at(x, y, z).map(f64::to_bits);
                let far = x > tx && x + tx + 1 < nx && y > ty && y + ty + 1 < ny;
                if far {
                    outside += 1;
                    outside_differ += usize::from(a != b);
                } else {
                    near_differ += usize::from(a != b);
                }
            }
        }
    }
    println!(
        "one step from noise, matched against absorbing layers: {near_differ} cells differ in the bands and next to them, {outside_differ} of the {outside} cells further away (tolerance 0)"
    );
    assert!(near_differ > 0);
    assert_eq!(outside_differ, 0);
}

/// Reflection of a plane wave at matched layers 8 and 16 cells deep in front of a far-field
/// face (spec check 21), against `lbm-bc` (`docs/reports/boundary.md` 11.8).
#[test]
#[ignore = "about two minutes: reflection of the matched layer for docs/reports/farfield.md"]
fn matched_layer_reflection_matches_lbm_bc() {
    let nu = 1e-5;
    // sigma_max = attenuation / thickness = 0.2, as lbm-bc: min(8 / thickness, 0.2)
    let uppers = vec![
        (with_pml(&far_field(), 8.0, 1.6), 8.0),
        (with_pml(&far_field(), 16.0, 3.2), 16.0),
    ];
    let names = ["matched layer 8 cells", "matched layer 16 cells"];
    // lbm-bc with the layer of spec 8.1 (filter 0.0125, leak 0.001): dB at 0, 30, 60 degrees
    let lbm_bc: [[f64; 3]; 2] = [[-43.2, -39.8, -35.4], [-58.7, -48.1, -34.5]];
    let mut table = vec![[0.0; 3]; uppers.len()];
    for (j, theta) in [0.0, 30.0, 60.0].into_iter().enumerate() {
        let packet = Packet::new(theta);
        let r = reflection(&packet, &uppers, nu);
        for (i, (coefficient, at)) in r.into_iter().enumerate() {
            table[i][j] = db(coefficient);
            println!(
                "{theta:>4} deg (wavelength {:.2}, {} cells in y): {:<25} {:>7.1} dB (lbm-bc {:>6.1} dB), largest at step {at}",
                packet.lambda, packet.ny, names[i], table[i][j], lbm_bc[i][j]
            );
        }
    }
    // within 0.5 dB at 0 and 30 degrees; at 60 degrees the wavelength differs by 3 %
    // (whole patches in y) and the number is only printed
    let tolerance = 0.5;
    for i in 0..uppers.len() {
        for j in 0..2 {
            let d = (table[i][j] - lbm_bc[i][j]).abs();
            println!(
                "{} at {} deg: {:.2} dB from lbm-bc (tolerance {tolerance})",
                names[i],
                [0, 30][j],
                d
            );
            assert!(d < tolerance);
        }
    }
}

/// Largest `|drho|` or `|u - u0|` over the fluid cells; infinite once a value is not finite.
fn largest_deviation(sim: &mut Simulation, u0: [f64; 3]) -> f64 {
    let dense = sim.dense_macros().expect("macros");
    let mut worst = 0.0f64;
    for v in &dense.values {
        if v.iter().any(|x| !x.is_finite()) {
            return f64::INFINITY;
        }
        worst = worst.max(v[0].abs());
        for a in 0..3 {
            worst = worst.max((v[1 + a] - u0[a]).abs());
        }
    }
    worst
}

/// Noise of 1e-8 in every cell of a box of 24 cells along each axis in the stream `u`. The
/// faces are far-field faces; `layer` (a body of `[boundary.<face>]`) replaces those marked
/// in `with_layer_on`. Returns log10 of the largest deviation against the start after each
/// of `samples` equal parts of `steps` steps.
fn noise_run(
    with_layer_on: [bool; 6],
    layer: &str,
    u: [f64; 3],
    steps: usize,
    samples: usize,
) -> Vec<f64> {
    let mut case = OpenBox::new("pml_quiet", [24, 24, 24], [false; 3], 1e-5);
    for (k, &on) in with_layer_on.iter().enumerate() {
        case = case.face(k, &if on { layer.to_string() } else { far_field() });
    }
    case.free_stream = u;
    let mut sim = case.simulation(Owner::Cpu);
    // the stream jumps to its value during the first step
    sim.step().expect("step");
    let u0 = sim.free_stream_lattice(sim.step_count());
    sim.set_equilibrium(|x| {
        (
            noise(x, 5, 1e-8),
            std::array::from_fn(|a| u0[a] + noise(x, 6 + a as u64, 1e-8)),
        )
    })
    .expect("noise");
    let start = largest_deviation(&mut sim, u0);
    (0..samples)
        .map(|_| {
            for _ in 0..steps / samples {
                sim.step().expect("step");
            }
            let u_now = sim.free_stream_lattice(sim.step_count());
            (largest_deviation(&mut sim, u_now) / start).log10()
        })
        .collect()
}

fn log_row(logs: &[f64]) -> String {
    logs.iter()
        .map(|v| format!("{v:6.2}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Noise in a box of 24 cells along each axis with matched layers 10 cells deep on all six
/// faces, so that nearly every cell lies in the bands of three axes, does not grow (spec
/// check 22, and check 25 for the layers on open faces). The spec's check 22 box is periodic
/// with a band of constant strength (run in `lbm-bc`); layers sit on open faces here, and
/// their strength rises from zero at the inner edge to `sigma` at the face. At rest and in a
/// stream of Mach 0.1, 0.3 and 0.73 along x and of Mach 0.3 along (1, 1, 1): where the
/// stream enters, the integrals that it carries along a face come in as zero (spec 8.1).
/// Passes when no sample is above the start and the last is not above the first.
/// `LBM_PML_STEPS` sets the length (default 50000).
#[test]
#[ignore = "several minutes: long run of matched layers in three dimensions"]
fn matched_layers_stay_quiet_in_three_dimensions() {
    let steps: usize = std::env::var("LBM_PML_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50_000);
    let samples = 10;
    let mach = 0.3 * CS;
    let diagonal = mach / 3f64.sqrt();
    let flows = [
        ("at rest", [0.0; 3]),
        ("Mach 0.1 along x", [0.1 * CS, 0.0, 0.0]),
        ("Mach 0.3 along x", [mach, 0.0, 0.0]),
        ("Mach 0.73 along x", [0.73 * CS, 0.0, 0.0]),
        ("Mach 0.3 along (1, 1, 1)", [diagonal; 3]),
    ];
    let mut failed = Vec::new();
    for (flow, u) in flows {
        for sigma in [0.05, 0.2] {
            let layer = with_pml(&far_field(), 10.0, 10.0 * sigma);
            let logs = noise_run([true; 6], &layer, u, steps, samples);
            println!(
                "{flow:<25} sigma {sigma:>4}: log10 of the disturbance against the start every {} steps: {}",
                steps / samples,
                log_row(&logs)
            );
            let first = logs[0];
            let last = *logs.last().expect("samples");
            if logs.iter().any(|v| !v.is_finite() || *v > 0.0) || last > first {
                failed.push(format!("{flow}, sigma {sigma}"));
            }
        }
    }
    assert!(failed.is_empty(), "grew: {failed:?}");
}

/// The noise box of the check above with other layers, to find what grows. Environment:
/// `LBM_X_KIND` = pml | sponge | none, `LBM_X_FACES` = faces with the layer (e.g.
/// `xmin,xmax`; default all), `LBM_X_SIGMA` (default 0.05), `LBM_X_THICKNESS` (default 10),
/// `LBM_X_FLOW` = rest | x | y | diagonal, `LBM_X_MACH` (default 0.3), `LBM_X_STEPS`
/// (default 5000).
#[test]
#[ignore = "exploration"]
fn explore_noise_in_layers() {
    let var = |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let kind = var("LBM_X_KIND", "pml");
    let faces = var("LBM_X_FACES", "xmin,xmax,ymin,ymax,zmin,zmax");
    let sigma: f64 = var("LBM_X_SIGMA", "0.05").parse().expect("sigma");
    let thickness: f64 = var("LBM_X_THICKNESS", "10").parse().expect("thickness");
    let mach: f64 = var("LBM_X_MACH", "0.3").parse().expect("Mach number");
    let steps: usize = var("LBM_X_STEPS", "5000").parse().expect("steps");
    let flow = var("LBM_X_FLOW", "x");
    let m = mach * CS;
    let u = match flow.as_str() {
        "rest" => [0.0; 3],
        "x" => [m, 0.0, 0.0],
        "y" => [0.0, m, 0.0],
        "diagonal" => [m / 3f64.sqrt(); 3],
        other => panic!("flow {other}"),
    };
    let on: [bool; 6] = std::array::from_fn(|k| {
        kind != "none" && faces.split(',').any(|f| f.trim() == FACES[k])
    });
    let layer = format!(
        "{}\nLAYER\nkind = \"{kind}\"\nthickness = {thickness:e}\nattenuation = {:e}",
        far_field(),
        thickness * sigma
    );
    let logs = noise_run(on, &layer, u, steps, 10);
    println!(
        "{kind} on {faces}, sigma {sigma}, thickness {thickness}, flow {flow} Mach {mach}: log10 every {} steps: {}",
        steps / 10,
        log_row(&logs)
    );
}

/// A pressure pulse in the mirror corner of a box of 40 x 40 x 12 cells with layers on the
/// three far faces, as `lbm-bc`'s `point_source_in_three_dimensions` (40 x 40 x 10 there;
/// every box length must be a whole number of patches here): largest density difference to
/// a reference box that reaches far beyond, over the cells in front of the layers, against
/// the largest density the pulse had where the layers begin.
fn point_source_echo(layer: Option<(f64, f64, &str)>, steps: usize) -> (f64, f64, bool) {
    let interior = [40usize, 40, 12];
    let (amp, width) = (1e-4, 4.0);
    let state = |x: [i64; 3]| {
        let b2 = width * width;
        let r2: f64 = x.iter().map(|&v| (v as f64 + 0.5).powi(2)).sum();
        let shape = (1.0 - r2 / (3.0 * b2)) * (-r2 / (2.0 * b2)).exp();
        (amp * shape, [0.0; 3])
    };
    let make = |name: &str, extra: usize, upper: &str| {
        let mut case = OpenBox::new(
            name,
            std::array::from_fn(|a| (interior[a] + extra) as u32),
            [false; 3],
            1e-5,
        );
        for a in 0..3 {
            case = case
                .face(2 * a, "type = \"symmetry\"")
                .face(2 * a + 1, upper);
        }
        let mut sim = case.simulation(Owner::Cpu);
        sim.set_equilibrium(state).expect("pulse");
        sim
    };
    // whole patches: the interior and the layers are multiples of 4 already
    let extension = ((0.5 * steps as f64 * CS).ceil() as usize + 8).div_ceil(4) * 4;
    let mut reference = make("point_reference", extension, &far_field());
    let mut test = match layer {
        Some((thickness, attenuation, kind)) => make(
            "point_test",
            thickness as usize,
            &format!(
                "{}\nLAYER\nkind = \"{kind}\"\nthickness = {thickness:e}\nattenuation = {attenuation:e}",
                far_field()
            ),
        ),
        None => make("point_test", 0, &far_field()),
    };
    let late_from = steps - steps / 8;
    let (mut overall, mut late, mut peak, mut blew_up) = (0.0f64, 0.0f64, 0.0f64, false);
    for step in 1..=steps {
        reference.step().expect("step");
        test.step().expect("step");
        if step % 2 != 0 {
            continue;
        }
        let want = reference.dense_macros().expect("macros");
        let got = test.dense_macros().expect("macros");
        for z in 0..interior[2] {
            for y in 0..interior[1] {
                for x in 0..interior[0] {
                    let (w, g) = (want.at(x, y, z)[0], got.at(x, y, z)[0]);
                    blew_up |= !g.is_finite();
                    let d = (g - w).abs();
                    overall = overall.max(d);
                    if step > late_from {
                        late = late.max(d);
                    }
                    if x + 1 == interior[0] || y + 1 == interior[1] || z + 1 == interior[2] {
                        peak = peak.max(w.abs());
                    }
                }
            }
        }
    }
    (overall / peak, late / peak, blew_up)
}

/// The point source of `lbm-bc` (spec check 23): finite after 260 steps, and the echo of
/// matched layers 8 and 16 cells deep with sigma_max = 0.2, the limit of spec 8.1; `lbm-bc`
/// measured -34.2 / -48.3 dB (`docs/reports/boundary.md` 11.8).
#[test]
#[ignore = "about two minutes: point source for docs/reports/farfield.md"]
fn matched_layers_absorb_a_point_source() {
    let steps = 260;
    let mut results = Vec::new();
    for (thickness, bound) in [(8.0, -34.0), (16.0, -48.0)] {
        for kind in ["sponge", "pml"] {
            let attenuation = if kind == "pml" {
                0.2 * thickness
            } else {
                1.25
            };
            let (overall, late, blew_up) =
                point_source_echo(Some((thickness, attenuation, kind)), steps);
            println!(
                "point source, {steps} steps, {kind} {thickness} cells, attenuation {attenuation:.3}: {:7.1} dB, late {:7.1} dB{}",
                db(overall),
                db(late),
                if blew_up { ", NOT FINITE" } else { "" }
            );
            if kind == "pml" {
                results.push((thickness, db(overall), bound, blew_up));
            }
        }
    }
    let (bare, _, _) = point_source_echo(None, steps);
    println!("point source, far-field faces without layers: {:7.1} dB", db(bare));
    for (thickness, got, bound, blew_up) in results {
        println!(
            "matched {thickness} cells: {got:.1} dB, spec bound {bound} dB (tolerance 1 dB)"
        );
        assert!(!blew_up && got < bound + 1.0);
    }
}

/// The box of the device tests with matched layers in place of the absorbing layers:
/// next to a symmetry plane, a wall and the solid block, in a stream that rises during the
/// run, with a pulse in the layer of `ymin` (spec check 24).
fn mixed_matched_box(name: &str) -> OpenBox {
    let mut case = mixed_box(name);
    for (k, thickness) in [(0usize, 8.0), (1, 8.0), (2, 6.0)] {
        let body = case.faces[k].take().expect("a face with a layer");
        let (body, _) = body.split_once("\nLAYER").expect("a layer");
        // sigma_max = 0.2, the limit of spec 8.1
        case.faces[k] = Some(with_pml(body, thickness, thickness / 5.0));
    }
    case
}

fn pulse_in_layer(x: [i64; 3]) -> (f64, [f64; 3]) {
    let r2 = ((x[0] - 20).pow(2) + (x[1] - 3).pow(2) + (x[2] - 6).pow(2)) as f64;
    (1e-3 * (-r2 / 8.0).exp(), [0.0; 3])
}

/// The CPU, the GPU and the two together give the same bits with matched layers, also when
/// the cut moves during the run (spec check 24).
#[test]
fn matched_layers_are_bit_identical_on_every_device_split() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    for storage in ["format = \"fp64\"", "format = \"fx64\"\nfrac_bits = 52"] {
        let case = OpenBox {
            storage,
            ..mixed_matched_box("mixed_pml")
        };
        let steps = 60;
        let start = |owner: Owner, share: f64| {
            let mut sim = solid_block(&case, owner, share);
            sim.set_equilibrium(pulse_in_layer).expect("pulse");
            sim
        };
        let mut cpu = start(Owner::Cpu, 0.5);
        let matched = cpu.open_level(0).map_or(0, |o| o.matched_cells());
        for _ in 0..steps {
            cpu.step().expect("step");
        }
        let want = state_bits(&mut cpu);
        let mut runs = Vec::new();
        let mut gpu = start(Owner::Gpu, 0.5);
        for _ in 0..steps {
            gpu.step().expect("step");
        }
        runs.push(("GPU alone".to_string(), state_bits(&mut gpu)));
        for share in [0.3, 0.8] {
            let mut both = start(Owner::Both, share);
            for step in 0..steps {
                if step == 25 {
                    let n = both.level_patches(0) as i64;
                    both.move_split(0, n / 5).expect("move the cut");
                }
                if step == 45 {
                    both.move_split(0, -7).expect("move the cut");
                }
                both.step().expect("step");
            }
            runs.push((
                format!("both, GPU share {share}, cut moved twice"),
                state_bits(&mut both),
            ));
        }
        assert!(matched > 0);
        for (name, got) in runs {
            let differing = got.0.iter().zip(&want.0).filter(|(a, b)| a != b).count();
            println!(
                "matched layers ({matched} cells, {}): {name}: {differing} of {} distribution slots differ from the CPU run, counters {}",
                storage.replace('\n', ", "),
                want.0.len(),
                if got.1 == want.1 {
                    "identical"
                } else {
                    "differ"
                }
            );
            assert_eq!(differing, 0);
            assert_eq!(got.1, want.1);
        }
    }
}

/// A run with matched layers restarted from a checkpoint goes on bit for bit, on the CPU
/// and on both devices: the checkpoint holds the time integrals of the layers (spec check
/// 24).
#[test]
fn a_restart_continues_matched_layers_bit_for_bit() {
    let case = mixed_matched_box("mixed_pml_restart");
    let config = Config::from_toml_str(&case.toml()).expect("case file");
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("farfield_pml_restart");
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("old test directory");
    }
    std::fs::create_dir_all(&dir).expect("test directory");
    let store = lbm_io::CheckpointStore::new(dir);
    let mut live = solid_block(&case, Owner::Both, 0.5);
    live.set_equilibrium(pulse_in_layer).expect("pulse");
    for _ in 0..25 {
        live.step().expect("step");
    }
    let info = live
        .write_checkpoint(&store, &config, false)
        .expect("checkpoint");
    for _ in 0..30 {
        live.step().expect("step");
    }
    let want = state_bits(&mut live);
    for owner in [Owner::Cpu, Owner::Both, Owner::Gpu] {
        let mut restarted = solid_block(&case, owner, 0.5);
        restarted.restore(&info.path).expect("restore");
        for _ in 0..30 {
            restarted.step().expect("step");
        }
        let got = state_bits(&mut restarted);
        let differing = got.0.iter().zip(&want.0).filter(|(a, b)| a != b).count();
        println!(
            "matched layers, checkpoint at step 25 on both devices, 30 more steps on {owner:?}: {differing} distribution slots differ from the uninterrupted run (tolerance 0), counters {}",
            if got.1 == want.1 {
                "identical"
            } else {
                "differ"
            }
        );
        assert_eq!(differing, 0);
        assert_eq!(got.1, want.1);
    }
    // Without the integrals the run would not go on as it was: a box with absorbing layers
    // of the same strength refuses the checkpoint.
    let plain = mixed_box("mixed_pml_restart_plain");
    let mut other = solid_block(&plain, Owner::Cpu, 0.5);
    let refused = other.restore(&info.path);
    println!("the same checkpoint in the box with absorbing layers: {refused:?}");
    assert!(refused.is_err());
}
