//! Stationary normal shock on the adiabatic path of the RAE 2822 case (free stream Mach 0.75,
//! `theta_inf = 0.55`): upstream state at local Mach 1.2, 1.3 and 1.4, downstream state from
//! the exact Rankine-Hugoniot relations, both held in three frozen cells at the ends of a 1D
//! box. A scheme that conserves mass, momentum and total energy has the exact states as a
//! steady solution, so the shock stays where it is; an energy error moves it, and the
//! downstream plateau and the total enthalpy (constant through a steady adiabatic shock) show
//! the size of the error (report section 7.4). Written to `runs/comp/normal_shock.txt`.

use std::io::Write;

use lbm_comp::{
    CompParams, CompSim, EnergyScheme, EnergySource, M_DRHO, M_THETA, Sensor, internal_energy,
    kinetic_energy,
};

const GAMMA: f64 = 1.4;
const THETA_INF: f64 = 0.55;
const MACH_INF: f64 = 0.75;
const FROZEN: usize = 3;

/// `(rho, u, theta)` of the state at local Mach `m` on the adiabat of the free stream.
fn upstream(m: f64) -> (f64, f64, f64) {
    let theta0 = THETA_INF * (1.0 + 0.5 * (GAMMA - 1.0) * MACH_INF * MACH_INF);
    let theta = theta0 / (1.0 + 0.5 * (GAMMA - 1.0) * m * m);
    let rho = (theta / THETA_INF).powf(1.0 / (GAMMA - 1.0));
    (rho, m * (GAMMA * theta / 3.0).sqrt(), theta)
}

/// Downstream state of a normal shock with upstream Mach `m`.
fn downstream(m: f64) -> (f64, f64, f64) {
    let (rho1, u1, theta1) = upstream(m);
    let m2 = m * m;
    let r = (GAMMA + 1.0) * m2 / ((GAMMA - 1.0) * m2 + 2.0);
    let pr = 1.0 + 2.0 * GAMMA / (GAMMA + 1.0) * (m2 - 1.0);
    let rho2 = rho1 * r;
    let p2 = rho1 * theta1 / 3.0 * pr;
    (rho2, u1 / r, 3.0 * p2 / rho2)
}

/// Specific total enthalpy `gamma theta / (3 (gamma - 1)) + |u|^2 / 2`.
fn enthalpy(u: f64, theta: f64) -> f64 {
    GAMMA * theta / (3.0 * (GAMMA - 1.0)) + 0.5 * u * u
}

struct Outcome {
    finite: bool,
    steps: usize,
    /// Shock position (mid-density crossing) after every chunk of steps.
    track: Vec<f64>,
    /// Downstream plateau errors after every chunk (see [`plateau`]).
    history: Vec<[f64; 4]>,
    /// Final `x, rho, u, p, h / h0 - 1, psi` of every cell.
    profile: Vec<[f64; 6]>,
    /// Downstream plateau `(rho, u, p)` relative errors.
    down: [f64; 3],
    /// Downstream plateau total enthalpy error.
    h_down: f64,
    /// Upstream plateau density error.
    up_rho: f64,
    /// Largest `|h - h0| / h0` outside the frozen cells.
    h_err: f64,
    /// Same, inside the shock (5 cells either side).
    h_err_shock: f64,
    flagged: usize,
    energy_cells: usize,
    rejected: usize,
}

/// Mean of `f` over the cells in `[lo, hi]`.
fn avg(mac: &[[f64; 6]], lo: f64, hi: f64, f: &dyn Fn(&[f64; 6]) -> f64) -> f64 {
    let cells: Vec<usize> = (0..mac.len())
        .filter(|&x| (x as f64) >= lo && (x as f64) <= hi)
        .collect();
    cells.iter().map(|&x| f(&mac[x])).sum::<f64>() / cells.len() as f64
}

/// Relative errors of the downstream plateau (10 cells clear of the shock and of the frozen
/// cells): density, velocity, pressure and total enthalpy.
fn plateau(sim: &CompSim, xs: f64, n: usize, s2: (f64, f64, f64)) -> [f64; 4] {
    let mac = sim.macroscopic();
    let (lo, hi) = (xs + 10.0, (n - FROZEN) as f64 - 10.0);
    let rho = avg(&mac, lo, hi, &|q| 1.0 + q[M_DRHO]);
    let u = avg(&mac, lo, hi, &|q| q[1]);
    let p = avg(&mac, lo, hi, &|q| (1.0 + q[M_DRHO]) * q[M_THETA] / 3.0);
    let h = avg(&mac, lo, hi, &|q| enthalpy(q[1], q[M_THETA]));
    [
        rho / s2.0 - 1.0,
        u / s2.1 - 1.0,
        p / (s2.0 * s2.2 / 3.0) - 1.0,
        h / enthalpy(s2.1, s2.2) - 1.0,
    ]
}

fn run(m: f64, n: usize, chunks: usize, chunk: usize, par: CompParams) -> Outcome {
    let s1 = upstream(m);
    let s2 = downstream(m);
    let mut sim = CompSim::new(n, 1, 1, par);
    let x_mid = n / 2;
    sim.set_state(|x, _, _| {
        let s = if x < x_mid { s1 } else { s2 };
        (s.0, [s.1, 0.0, 0.0], s.2)
    });
    let frozen: Vec<usize> = (0..FROZEN).chain(n - FROZEN..n).collect();
    sim.fix_cells(&frozen);
    let mid = 0.5 * (s1.0 + s2.0);
    let shock_at = |sim: &CompSim| {
        let mac = sim.macroscopic();
        for x in FROZEN..n - FROZEN - 1 {
            let (a, b) = (1.0 + mac[x][M_DRHO], 1.0 + mac[x + 1][M_DRHO]);
            if a <= mid && b > mid {
                return x as f64 + (mid - a) / (b - a);
            }
        }
        f64::NAN
    };
    let mut track = Vec::new();
    let mut history = Vec::new();
    let mut finite = true;
    let mut steps = 0;
    for _ in 0..chunks {
        sim.run(chunk);
        steps += chunk;
        if !sim.is_finite() {
            finite = false;
            break;
        }
        let xs = shock_at(&sim);
        track.push(xs);
        history.push(plateau(&sim, xs, n, s2));
    }
    let mac = sim.macroscopic();
    let xs = *track.last().unwrap_or(&f64::NAN);
    let h0 = enthalpy(s1.1, s1.2);
    let (mut h_err, mut h_err_shock) = (0.0f64, 0.0f64);
    for (x, mm) in mac.iter().enumerate().take(n - FROZEN).skip(FROZEN) {
        let e = (enthalpy(mm[1], mm[M_THETA]) / h0 - 1.0).abs();
        h_err = h_err.max(e);
        if (x as f64 - xs).abs() <= 5.0 {
            h_err_shock = h_err_shock.max(e);
        }
    }
    let rho_u = avg(&mac, FROZEN as f64 + 10.0, xs - 10.0, &|q| 1.0 + q[M_DRHO]);
    let diag = sim.diagnostics();
    let src = sim.energy_sources();
    let last = history.last().copied().unwrap_or([f64::NAN; 4]);
    let profile = mac
        .iter()
        .enumerate()
        .map(|(x, q)| {
            let rho = 1.0 + q[M_DRHO];
            [
                x as f64,
                rho,
                q[1],
                rho * q[M_THETA] / 3.0,
                enthalpy(q[1], q[M_THETA]) / h0 - 1.0,
                diag[x].psi,
            ]
        })
        .collect();
    Outcome {
        finite,
        steps,
        track,
        history,
        profile,
        down: [last[0], last[1], last[2]],
        h_down: last[3],
        up_rho: rho_u / s1.0 - 1.0,
        h_err,
        h_err_shock,
        flagged: diag.iter().filter(|d| d.psi > 0.0).count(),
        energy_cells: src.iter().filter(|&&s| s == EnergySource::Energy).count(),
        rejected: src.iter().filter(|&&s| s == EnergySource::Rejected).count(),
    }
}

fn params(scheme: EnergyScheme, c_beta: f64) -> CompParams {
    let mut p = CompParams::air(1e-4, 0.6);
    p.energy = scheme;
    p.sensor = Sensor {
        c_beta,
        ..Sensor::DEFAULT
    };
    p
}

/// Shock drift per step over the second half of the track, in cells per step.
fn drift(o: &Outcome, chunk: usize) -> f64 {
    let k = o.track.len();
    if k < 2 {
        return f64::NAN;
    }
    let h = k / 2;
    (o.track[k - 1] - o.track[h - 1]) / ((k - h) * chunk) as f64
}

/// The exact states, as a check of the set-up: mass, momentum and enthalpy fluxes agree.
#[test]
fn rankine_hugoniot_states_balance() {
    for m in [1.2, 1.3, 1.4] {
        let (r1, u1, t1) = upstream(m);
        let (r2, u2, t2) = downstream(m);
        let mass = (r2 * u2 / (r1 * u1) - 1.0).abs();
        let mom = ((r2 * u2 * u2 + r2 * t2 / 3.0) / (r1 * u1 * u1 + r1 * t1 / 3.0) - 1.0).abs();
        let h = (enthalpy(u2, t2) / enthalpy(u1, t1) - 1.0).abs();
        let e1 = internal_energy(r1, t1, GAMMA) + kinetic_energy(r1, &[u1, 0.0, 0.0]);
        println!(
            "M1 {m}: rho1 {r1:.4} u1 {u1:.4} theta1 {t1:.4} E1 {e1:.4} -> rho2 {r2:.4} u2 {u2:.4} theta2 {t2:.4} M2 {:.4}; flux mismatch mass {mass:.1e} momentum {mom:.1e} enthalpy {h:.1e}",
            u2 / (GAMMA * t2 / 3.0).sqrt()
        );
        assert!(mass < 1e-14 && mom < 1e-14 && h < 1e-14);
    }
}

/// Entropy equation, the energy only where the sensor acts and the total energy (each with a
/// `c_beta` sweep) on the stationary shock (report section 7.4; about 15 minutes in release).
#[test]
#[ignore]
fn stationary_shock_energy_schemes() {
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/normal_shock.txt").unwrap();
    let (n, chunks, chunk) = (200, 20, 1000);
    writeln!(
        out,
        "Stationary normal shock, RAE 2822 adiabat (theta_inf {THETA_INF}, M_inf {MACH_INF}), n {n}, {FROZEN} frozen cells per end, nu 1e-4, {} steps; shock starts at {}",
        chunks * chunk,
        n / 2
    )
    .unwrap();
    let mut variants: Vec<(String, EnergyScheme, f64)> = Vec::new();
    for cb in [1.0, 2.0, 4.0, 6.0] {
        variants.push((format!("entropy c_beta {cb}"), EnergyScheme::Entropy, cb));
    }
    for cb in [1.0, 2.0, 4.0, 6.0] {
        variants.push((format!("dual c_beta {cb}"), EnergyScheme::Dual, cb));
    }
    for cb in [1.0, 4.0, 6.0] {
        variants.push((format!("total c_beta {cb}"), EnergyScheme::Total, cb));
    }
    for m in [1.2, 1.3, 1.4] {
        let (r2, u2, t2) = downstream(m);
        writeln!(
            out,
            "M1 {m}: exact downstream rho {r2:.5} u {u2:.5} p {:.5}",
            r2 * t2 / 3.0
        )
        .unwrap();
        for (name, scheme, cb) in &variants {
            let o = run(m, n, chunks, chunk, params(*scheme, *cb));
            let line = format!(
                "  {name:<20} finite {} steps {:>5} shock x {:>7.2} drift {:+.2e} cells/step | downstream err rho {:+.2e} u {:+.2e} p {:+.2e} h {:+.2e} | upstream rho {:+.2e} | max |h/h0-1| {:.2e} (shock {:.2e}) | flagged {} energy cells {} rejected {}",
                o.finite,
                o.steps,
                o.track.last().copied().unwrap_or(f64::NAN),
                drift(&o, chunk),
                o.down[0],
                o.down[1],
                o.down[2],
                o.h_down,
                o.up_rho,
                o.h_err,
                o.h_err_shock,
                o.flagged,
                o.energy_cells,
                o.rejected
            );
            println!("{line}");
            writeln!(out, "{line}").unwrap();
            let track: Vec<String> = o.track.iter().map(|x| format!("{x:.2}")).collect();
            writeln!(out, "    track: {}", track.join(" ")).unwrap();
        }
    }
}

/// Convergence of the stationary shock in time and box length at local Mach 1.4: shock
/// position and downstream errors every 5000 steps, and the final profiles. Written to
/// `runs/comp/normal_shock_convergence.txt` and `runs/comp/normal_shock_profile_*.txt`.
#[test]
#[ignore]
fn stationary_shock_convergence() {
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/normal_shock_convergence.txt").unwrap();
    let chunk = 5000;
    for (name, scheme, n, chunks) in [
        ("total", EnergyScheme::Total, 200, 16),
        ("total", EnergyScheme::Total, 400, 16),
        ("entropy", EnergyScheme::Entropy, 200, 16),
    ] {
        let o = run(1.4, n, chunks, chunk, params(scheme, 4.0));
        writeln!(out, "{name} c_beta 4, M1 1.4, n {n}: finite {}", o.finite).unwrap();
        for (k, (x, h)) in o.track.iter().zip(&o.history).enumerate() {
            let line = format!(
                "  step {:>6}: shock x {x:>8.3} downstream err rho {:+.3e} u {:+.3e} p {:+.3e} h {:+.3e}",
                (k + 1) * chunk,
                h[0],
                h[1],
                h[2],
                h[3]
            );
            println!("{line}");
            writeln!(out, "{line}").unwrap();
        }
        let mut f =
            std::fs::File::create(format!("../../runs/comp/normal_shock_profile_{name}_n{n}.txt"))
                .unwrap();
        writeln!(f, "# x rho u p h/h0-1 psi").unwrap();
        for r in &o.profile {
            writeln!(
                f,
                "{} {:.10} {:.10} {:.10} {:+.4e} {:.3}",
                r[0], r[1], r[2], r[3], r[4], r[5]
            )
            .unwrap();
        }
    }
}
