//! The checkerboard filter (spec 9.1, report section 4.6): what it conserves, that it leaves a
//! subsonic flow alone, the linear stability it gives the 45 degree supersonic flow of the RAE
//! adiabat, a disturbed flow, and what it costs a smooth supersonic flow.

use std::f64::consts::PI;
use std::io::Write;

use lbm_comp::{
    Checkerboard, CompParams, CompSim, FilterStage, M_DRHO, M_THETA, linear::linearise,
};

const THETA_INF: f64 = 0.55;
const MACH_INF: f64 = 0.75;
const GAMMA: f64 = 1.4;

fn sound(theta: f64) -> f64 {
    (GAMMA * theta / 3.0).sqrt()
}

/// Temperature ratio on the adiabat of the RAE free stream (theta 0.55, Mach 0.75) at Mach `m`.
fn theta_on_path(m: f64) -> f64 {
    THETA_INF * (1.0 + 0.2 * MACH_INF * MACH_INF) / (1.0 + 0.2 * m * m)
}

/// The defaults with the viscosity of the RAE case at chord 2048 cells (as `tests/stability.rs`).
fn params(filter: Option<Checkerboard>) -> CompParams {
    let u = MACH_INF * sound(THETA_INF);
    let mut p = CompParams::air((u * 2048.0 / 6.2e6).max(2e-5), 0.6);
    // WALE adds nothing at a uniform state and its root is not differentiable there
    p.base.c_wale = 0.0;
    p.checkerboard = filter;
    p
}

fn velocity(theta: f64, mach: f64, angle: f64) -> [f64; 3] {
    let u = mach * sound(theta);
    let a = angle.to_radians();
    [u * a.cos(), u * a.sin(), 0.0]
}

/// Largest `|lambda| - 1` of the linearised step on the RAE adiabat at Mach `m`, direction
/// `angle` in the x-y plane (5 x 5 cells, 16 x 16 wavenumbers).
fn growth(filter: Option<Checkerboard>, m: f64, angle: f64) -> f64 {
    let th = theta_on_path(m);
    linearise(&params(filter), [5, 5, 1], 1.0, velocity(th, m, angle), th)
        .scan(16)
        .max_abs
        - 1.0
}

/// Pseudo-random numbers in [-1, 1) (xorshift), reproducible.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// A box of `dims` cells at Mach `mach` along `angle` on the RAE adiabat, disturbed by `amp`
/// in density, velocity and temperature.
fn disturbed(dims: [usize; 3], par: CompParams, mach: f64, angle: f64, amp: f64) -> CompSim {
    let th = theta_on_path(mach);
    let u = velocity(th, mach, angle);
    let mut rng = Noise(0x9e37_79b9_7f4a_7c15);
    let cells = dims[0] * dims[1] * dims[2];
    let values: Vec<[f64; 5]> = (0..cells)
        .map(|_| [rng.next(), rng.next(), rng.next(), rng.next(), rng.next()])
        .collect();
    let mut sim = CompSim::new(dims[0], dims[1], dims[2], par);
    let speed = mach * sound(th);
    sim.set_state(|x, y, z| {
        let r = values[x + dims[0] * (y + dims[1] * z)];
        (
            1.0 + amp * r[0],
            [
                u[0] + amp * r[1] * speed,
                u[1] + amp * r[2] * speed,
                if dims[2] > 1 { amp * r[3] * speed } else { 0.0 },
            ],
            th * (1.0 + amp * r[4]),
        )
    });
    sim
}

/// Every vertex gives its four cells the same values: the stored total energy is exact, and
/// mass and momentum change by rounding only, in two and in three dimensions. The sums are
/// taken from the initial state on: in the first step no cell has a stored energy yet, and the
/// filter has to keep the energy sum there too.
#[test]
fn the_filter_conserves_mass_momentum_and_energy() {
    for dims in [[16, 16, 1], [8, 8, 8]] {
        for stage in [FilterStage::State, FilterStage::Post] {
            let filter = Checkerboard {
                stage,
                ..Checkerboard::DEFAULT
            };
            let mut sim = disturbed(dims, params(Some(filter)), 1.35, 45.0, 0.05);
            let (m0, j0, _) = sim.totals();
            let e0 = sim.energy_fixed().unwrap();
            sim.step();
            let e_first = sim.energy_fixed().unwrap();
            sim.run(20);
            let (m1, j1, _) = sim.totals();
            let e1 = sim.energy_fixed().unwrap();
            let cells = (dims[0] * dims[1] * dims[2]) as f64;
            let dj = (0..3).fold(0.0f64, |m, a| m.max((j1[a] - j0[a]).abs()));
            println!(
                "{dims:?} {stage:?}: energy {e0} -> {e_first} after the first step -> {e1} (2^-60), mass change {:.1e}, momentum change {dj:.1e} per cell",
                (m1 - m0) / cells,
                dj = dj / cells
            );
            assert_eq!(e0, e_first, "the energy sum is exact in the first step");
            assert_eq!(e0, e1, "the energy sum is exact");
            assert!(((m1 - m0) / cells).abs() < 1e-14);
            assert!(dj / cells < 1e-14);
        }
    }
}

/// Where no in-plane speed exceeds the onset the filter changes no bit (Mach 0.75 at 45
/// degrees: in-plane Mach 0.75, onset 0.93), and a box of one active axis has no plane.
#[test]
fn subsonic_flows_and_lines_are_not_touched() {
    let cases: [([usize; 3], f64, f64); 2] = [([16, 16, 1], 0.75, 45.0), ([32, 1, 1], 1.35, 0.0)];
    for (dims, mach, angle) in cases {
        let mut off = disturbed(dims, params(None), mach, angle, 1e-3);
        let mut on = disturbed(dims, params(Some(Checkerboard::DEFAULT)), mach, angle, 1e-3);
        off.run(50);
        on.run(50);
        let same = off
            .populations()
            .iter()
            .zip(on.populations())
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()))
            && off.stored_energy() == on.stored_energy()
            && off
                .entropy()
                .iter()
                .zip(on.entropy())
                .all(|(x, y)| x.to_bits() == y.to_bits());
        println!("{dims:?} Mach {mach} at {angle} deg: same bits with the filter: {same}");
        assert!(same);
    }
}

/// The 45 degree flow of the RAE adiabat is linearly unstable from Mach 1.15 (report 4.3); with
/// the filter every direction 0..45 degrees is stable from Mach 0.75 to 1.6.
#[test]
fn the_filter_makes_the_adiabat_linearly_stable_in_every_direction() {
    let without = growth(None, 1.35, 45.0);
    println!("without the filter, Mach 1.35 at 45 deg: max |lambda| - 1 = {without:+.2e}");
    assert!(without > 1e-2);
    let mut worst = f64::NEG_INFINITY;
    for angle in [0.0, 15.0, 22.5, 30.0, 37.5, 45.0] {
        let mut line = format!("with the filter, {angle:>4} deg:");
        for m in [0.75, 0.9, 1.0, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.6] {
            let g = growth(Some(Checkerboard::DEFAULT), m, angle);
            line += &format!(" {m}:{g:+.0e}");
            worst = worst.max(g);
        }
        println!("{line}");
    }
    // three dimensions (5 x 5 x 5 cells, 8 x 8 x 8 wavenumbers): out of the x-y plane up to
    // the body diagonal
    for (azimuth, elevation) in [
        (45.0, 10.0),
        (45.0, 20.0),
        (45.0, 35.26),
        (30.0, 20.0),
        (0.0, 45.0),
    ] {
        for m in [1.2, 1.35, 1.5] {
            let th = theta_on_path(m);
            let u = m * sound(th);
            let (a, e) = (f64::to_radians(azimuth), f64::to_radians(elevation));
            let vel = [u * a.cos() * e.cos(), u * a.sin() * e.cos(), u * e.sin()];
            let g = |f| {
                linearise(&params(f), [5, 5, 5], 1.0, vel, th)
                    .scan(8)
                    .max_abs
                    - 1.0
            };
            let (off, on) = (g(None), g(Some(Checkerboard::DEFAULT)));
            println!(
                "3D, azimuth {azimuth} elevation {elevation}, Mach {m}: without {off:+.1e}, with {on:+.1e}"
            );
            worst = worst.max(on);
        }
    }
    println!("worst max |lambda| - 1 = {worst:+.2e} (tol 1e-8)");
    assert!(worst < 1e-8);
}

/// Root mean square of the density disturbance.
fn rms_density(sim: &CompSim) -> f64 {
    let mac = sim.macroscopic();
    let n = mac.len() as f64;
    let mean = mac.iter().map(|m| m[M_DRHO]).sum::<f64>() / n;
    (mac.iter().map(|m| (m[M_DRHO] - mean).powi(2)).sum::<f64>() / n).sqrt()
}

/// The disturbed flow of the supersonic pocket at 45 degrees, which blows up in 500 steps
/// without the filter (`tests/stability.rs`), decays with it.
#[test]
fn a_disturbed_45_degree_supersonic_flow_decays_with_the_filter() {
    let mut sim = disturbed(
        [32, 32, 1],
        params(Some(Checkerboard::DEFAULT)),
        1.35,
        45.0,
        1e-3,
    );
    let mut out = Vec::new();
    let mut done = 0;
    for c in [100, 500, 2000] {
        sim.run(c - done);
        done = c;
        assert!(sim.is_finite());
        out.push(rms_density(&sim));
    }
    println!(
        "rms density disturbance after 100, 500, 2000 steps: {:.3e}, {:.3e}, {:.3e}",
        out[0], out[1], out[2]
    );
    assert!(out[2] < out[0]);
}

/// Temperature wave `theta = theta_m (1 + eps sin(k (x + y)))` at uniform pressure, carried by
/// a uniform flow at Mach `mach` along `angle` on an `n x n` periodic box for `steps` steps.
/// Returns the relative L2 error of theta against the exact wave (carried and decayed by
/// the heat conduction), or infinity once the run blows up.
fn entropy_wave(
    filter: Option<Checkerboard>,
    n: usize,
    mach: f64,
    angle: f64,
    steps: usize,
) -> f64 {
    let eps = 0.01;
    let th = theta_on_path(mach);
    let u = velocity(th, mach, angle);
    let k = 2.0 * PI / n as f64;
    let mut par = params(filter);
    par.base.c_wale = 0.0;
    let nu = par.base.nu;
    let mut sim = CompSim::new(n, n, 1, par);
    let shape = |x: f64, y: f64| (k * (x + y)).sin();
    sim.set_state(|x, y, _| {
        let t = th * (1.0 + eps * shape(x as f64, y as f64));
        (th / t, u, t)
    });
    sim.run(steps);
    if !sim.is_finite() {
        return f64::INFINITY;
    }
    // constant dynamic viscosity: the diffusivity at density 1 is nu / Pr
    let decay = (-(nu / 0.71) * 2.0 * k * k * steps as f64).exp();
    let (sx, sy) = (u[0] * steps as f64, u[1] * steps as f64);
    let (mut err2, mut ref2) = (0.0, 0.0);
    for (i, m) in sim.macroscopic().iter().enumerate() {
        let (x, y) = ((i % n) as f64, (i / n) as f64);
        let exact = th * eps * decay * shape(x - sx, y - sy);
        err2 += (m[M_THETA] - th - exact).powi(2);
        ref2 += exact.powi(2);
    }
    (err2 / ref2).sqrt()
}

/// On a smooth supersonic flow the filter is a fourth difference: at 30 degrees, where the
/// flow is stable without it, it changes the error of a carried temperature wave little, and
/// at 45 degrees it carries the wave that blows up without it (600 steps, about five box
/// lengths along x).
#[test]
fn a_supersonic_temperature_wave_is_carried_with_the_filter() {
    let n = 64;
    let steps = 600;
    let e30_off = entropy_wave(None, n, 1.35, 30.0, steps);
    let e30_on = entropy_wave(Some(Checkerboard::DEFAULT), n, 1.35, 30.0, steps);
    let e45_off = entropy_wave(None, n, 1.35, 45.0, steps);
    let e45_on = entropy_wave(Some(Checkerboard::DEFAULT), n, 1.35, 45.0, steps);
    println!("relative L2 error of theta after {steps} steps, {n} x {n}, Mach 1.35:");
    println!("  30 deg: without {e30_off:.3e}, with {e30_on:.3e}");
    println!("  45 deg: without {e45_off:.3e}, with {e45_on:.3e}");
    assert!(e30_off.is_finite() && (e30_on - e30_off).abs() < 1e-3 * e30_off);
    assert!(!e45_off.is_finite());
    assert!(e45_on < 1.2 * e30_off);
}

/// Amplitude of the wave `sin(k (x + y))` in theta on an `n x n` box (its Fourier coefficient).
fn wave_amplitude(sim: &CompSim, n: usize, th: f64) -> f64 {
    let k = 2.0 * PI / n as f64;
    let (mut c, mut s) = (0.0, 0.0);
    for (i, m) in sim.macroscopic().iter().enumerate() {
        let (x, y) = ((i % n) as f64, (i / n) as f64);
        let d = m[M_THETA] - th;
        c += d * (k * (x + y)).cos();
        s += d * (k * (x + y)).sin();
    }
    2.0 * (c * c + s * s).sqrt() / (n * n) as f64
}

/// What the filter takes from a smooth wave is what its stencil says: a plane wave of the
/// conserved values is multiplied by `1 - eps sin^2(k_a / 2) sin^2(k_b / 2)` per step (spec
/// 9.1). A temperature wave `sin(k (x + y))` of 64, 32 and 16 cells per period, carried at Mach
/// 1.35 along 30 degrees (stable without the filter, `eps` = 0.40) for 600 steps, keeps that
/// factor to the power 600 of the amplitude it has without the filter: 0.9986 at 64 cells, but
/// 0.978 at 32 and 0.70 at 16.
#[test]
fn the_filter_damps_a_wave_as_its_stencil_says() {
    let (mach, angle, steps) = (1.35, 30.0, 600);
    let th = theta_on_path(mach);
    let u = velocity(th, mach, angle);
    let f = Checkerboard::DEFAULT;
    let eps = (f.strength * (u[0] * u[0] + u[1] * u[1] - f.onset * th / 3.0)).min(0.5);
    for n in [64usize, 32, 16] {
        let k = 2.0 * PI / n as f64;
        let left = |filter: Option<Checkerboard>| {
            let mut sim = CompSim::new(n, n, 1, params(filter));
            sim.set_state(|x, y, _| {
                let t = th * (1.0 + 0.01 * (k * (x as f64 + y as f64)).sin());
                (th / t, u, t)
            });
            let start = wave_amplitude(&sim, n, th);
            sim.run(steps);
            assert!(sim.is_finite());
            wave_amplitude(&sim, n, th) / start
        };
        let (off, on) = (left(None), left(Some(f)));
        let stencil = (1.0 - eps * (k / 2.0).sin().powi(4)).powi(steps as i32);
        println!(
            "{n} cells per period, {steps} steps: amplitude left without {off:.4}, with {on:.4}, ratio {:.4}, the stencil gives {stencil:.4} (eps {eps:.3})",
            on / off
        );
        assert!((on / off - stencil).abs() < 1e-3);
    }
}

/// Report (section 4.6): the (pi, pi) growth of the operator against the closed form of the
/// product equilibrium streamed alone, and the stability map of the two places of the filter.
#[test]
#[ignore]
fn checkerboard_report() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/comp/checkerboard.txt");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut out = std::fs::File::create(&path).unwrap();
    let mut both = |s: String| {
        println!("{s}");
        writeln!(out, "{s}").unwrap();
    };
    both("The (pi, pi) mode at 45 degrees on the RAE adiabat: growth per step of the linearised default".into());
    both(
        "operator at k = (pi, pi), the largest over 16 x 16 wavenumbers, and the closed form"
            .into(),
    );
    both("lambda = 1 - 2T - (ux^2 + uy^2) + sqrt((ux^2 - uy^2)^2 + 16 ux^2 uy^2), T = theta / 3, of the".into());
    both("product equilibrium streamed alone (derived for an earlier implementation).".into());
    for m in [1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 1.6] {
        let th = theta_on_path(m);
        let u = velocity(th, m, 45.0);
        let ls = linearise(&params(None), [5, 5, 1], 1.0, u, th);
        let g = ls.scan(16);
        let (x2, y2) = (u[0] * u[0], u[1] * u[1]);
        let lam = 1.0 - 2.0 * th / 3.0 - (x2 + y2) + ((x2 - y2).powi(2) + 16.0 * x2 * y2).sqrt();
        both(format!(
            "  M {m:.2} theta {th:.4}: (pi, pi) {:+.3e}, max {:+.3e} at k = ({:.2}, {:.2}), closed form {:+.3e}",
            ls.amplification([PI, PI, 0.0]) - 1.0,
            g.max_abs - 1.0,
            g.k[0],
            g.k[1],
            lam - 1.0
        ));
    }
    both("".into());
    both("Largest |lambda| - 1 on the RAE adiabat (5 x 5 cells, 16 x 16 wavenumbers); '.' below 1e-8".into());
    let machs = [0.75, 1.0, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 1.6];
    both(format!(
        "{:<44} {}",
        "",
        machs.map(|m| format!("{m:>8.2}")).join("")
    ));
    let mut filters: Vec<(String, Option<Checkerboard>)> = vec![("off".into(), None)];
    for stage in [FilterStage::State, FilterStage::Post] {
        for (k, v) in [(1.0, 1.7), (2.0, 1.7), (4.0, 1.7), (2.0, 1.2)] {
            filters.push((
                format!("{stage:?} K {k} V {v}"),
                Some(Checkerboard {
                    strength: k,
                    onset: v,
                    stage,
                }),
            ));
        }
    }
    for (name, filter) in filters {
        for angle in [0.0, 22.5, 30.0, 45.0] {
            let cells: Vec<String> = machs
                .iter()
                .map(|&m| {
                    let g = growth(filter, m, angle);
                    if g < 1e-8 {
                        format!("{:>8}", ".")
                    } else {
                        format!("{g:>8.1e}")
                    }
                })
                .collect();
            both(format!(
                "{:<44} {}",
                format!("{name}, {angle} deg"),
                cells.join("")
            ));
        }
    }
}

/// Report (section 4.6): the disturbed flows and the temperature wave over longer runs (about
/// three minutes).
#[test]
#[ignore]
fn checkerboard_long_runs() {
    for (name, filter, angle) in [
        ("without the filter, 5 deg", None, 5.0),
        ("without the filter, 30 deg", None, 30.0),
        ("with the filter, 30 deg", Some(Checkerboard::DEFAULT), 30.0),
        ("with the filter, 45 deg", Some(Checkerboard::DEFAULT), 45.0),
    ] {
        let mut sim = disturbed([32, 32, 1], params(filter), 1.35, angle, 1e-3);
        let mut done = 0;
        let mut line = format!("rms density, Mach 1.35, {name}:");
        for c in [100, 500, 1000, 2000, 4000, 8000, 16000] {
            sim.run(c - done);
            done = c;
            if !sim.is_finite() {
                line += " blew up";
                break;
            }
            line += &format!(" {c}:{:.2e}", rms_density(&sim));
        }
        println!("{line}");
    }
    for steps in [200, 600, 1000] {
        for angle in [30.0, 45.0] {
            println!(
                "temperature wave, {steps} steps, {angle} deg: without {:.3e}, with {:.3e}",
                entropy_wave(None, 64, 1.35, angle, steps),
                entropy_wave(Some(Checkerboard::DEFAULT), 64, 1.35, angle, steps)
            );
        }
    }
}
