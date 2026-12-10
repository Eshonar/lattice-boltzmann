//! Shock tubes against the exact Riemann solution (report section 6): Sod's problem and a
//! stronger tube (shock Mach number 2.64, supersonic flow behind the shock), on a periodic
//! double tube `[right | left | right]` in 1D. The standard tube is the interface at
//! `3n/4 - 1/2`; the waves of the two interfaces do not meet before the end time.

use std::io::Write;

use lbm_comp::{CompParams, CompSim, M_DRHO, M_THETA, Prim, Riemann, Sensor};

/// A tube in physical units and its lattice scaling: lattice velocity `s u`, temperature
/// ratio `theta = 3 s^2 p / rho`, so that the largest `|u| + c` is 0.85.
struct Tube {
    name: &'static str,
    rs: Riemann,
    s: f64,
}

impl Tube {
    fn new(name: &'static str, left: Prim, right: Prim) -> Self {
        let rs = Riemann::new(left, right, 1.4);
        let mut fastest = 0.0f64;
        for i in -500..=500 {
            let q = rs.sample(f64::from(i) * 0.01);
            fastest = fastest.max(q.u.abs() + (1.4 * q.p / q.rho).sqrt());
        }
        Tube {
            name,
            rs,
            s: 0.85 / fastest,
        }
    }

    /// `(rho, u, theta)` of the exact solution at the lattice similarity variable `x / t`.
    fn exact(&self, xi: f64) -> (f64, f64, f64) {
        let q = self.rs.sample(xi / self.s);
        (q.rho, self.s * q.u, 3.0 * self.s * self.s * q.p / q.rho)
    }

    fn state(&self, q: Prim) -> (f64, [f64; 3], f64) {
        (
            q.rho,
            [self.s * q.u, 0.0, 0.0],
            3.0 * self.s * self.s * q.p / q.rho,
        )
    }

    fn shock_speed(&self) -> f64 {
        self.s * self.rs.right_shock_speed().expect("right shock")
    }
}

struct Outcome {
    steps: usize,
    finite: bool,
    l1: f64,
    shock_dx: f64,
    shock_travel: f64,
    star_r: [f64; 3],
    star_l_rho: f64,
    overshoot: f64,
    energy_drift: f64,
    flagged: usize,
    flagged_far: usize,
    zeta_max: f64,
    profile: Vec<[f64; 7]>,
}

fn params(nu: f64, sensor: bool) -> CompParams {
    let mut p = CompParams::air(nu, 0.6);
    if !sensor {
        p.sensor = Sensor::OFF;
    }
    p
}

fn run_tube(tube: &Tube, n: usize, par: CompParams) -> Outcome {
    let rs = &tube.rs;
    let c_left = (1.4 * rs.left.p / rs.left.rho).sqrt();
    let front = rs.right_shock_speed().unwrap().max(c_left) * tube.s;
    let steps = (0.2 * n as f64 / front).round() as usize;
    let t = steps as f64;
    let x0 = 0.75 * n as f64 - 0.5;
    let mut sim = CompSim::new(n, 1, 1, par);
    let (left, right) = (tube.state(rs.left), tube.state(rs.right));
    sim.set_state(|x, _, _| {
        if x >= n / 4 && x < 3 * n / 4 {
            left
        } else {
            right
        }
    });
    let e0 = sim.totals().2;
    sim.run(steps);
    let finite = sim.is_finite();
    let e1 = sim.totals().2;
    let mac = sim.macroscopic();
    let diag = sim.diagnostics();
    let (rho_sr, rho_r) = (rs.rho_star_right(), rs.right.rho);
    let s = tube.s;
    let mut l1 = 0.0;
    let mut profile = Vec::new();
    for (x, m) in mac.iter().enumerate().skip(n / 2) {
        let rho = 1.0 + m[M_DRHO];
        let (re, ue, te) = tube.exact((x as f64 - x0) / t);
        l1 += (rho - re).abs();
        profile.push([
            x as f64,
            rho,
            m[1],
            rho * m[M_THETA] / 3.0,
            re,
            ue,
            re * te / 3.0,
        ]);
    }
    l1 /= (n / 2) as f64;
    // shock: last crossing of the mid density, from the right
    let mid = 0.5 * (rho_sr + rho_r);
    let x_exact = x0 + tube.shock_speed() * t;
    let mut x_shock = f64::NAN;
    for x in (n / 2..n - 1).rev() {
        let (a, b) = (1.0 + mac[x][M_DRHO], 1.0 + mac[x + 1][M_DRHO]);
        if a >= mid && b < mid {
            x_shock = x as f64 + (a - mid) / (a - b);
            break;
        }
    }
    // plateau averages over the middle 40 % of the exact regions
    let x_contact = x0 + s * rs.u_star * t;
    let c_sl = (1.4 * rs.p_star / rs.rho_star_left()).sqrt();
    let x_tail = x0 + s * (rs.u_star - c_sl) * t;
    let avg = |a: f64, b: f64, f: &dyn Fn(&[f64; 6]) -> f64| {
        let (lo, hi) = (a + 0.3 * (b - a), b - 0.3 * (b - a));
        let cells: Vec<usize> = (n / 2..n)
            .filter(|&x| (x as f64) >= lo && (x as f64) <= hi)
            .collect();
        cells.iter().map(|&x| f(&mac[x])).sum::<f64>() / cells.len() as f64
    };
    let star_r = [
        avg(x_contact, x_exact, &|m| 1.0 + m[M_DRHO]),
        avg(x_contact, x_exact, &|m| m[1] / s),
        avg(x_contact, x_exact, &|m| {
            (1.0 + m[M_DRHO]) * m[M_THETA] / 3.0 / (s * s)
        }),
    ];
    let star_l_rho = avg(x_tail, x_contact, &|m| 1.0 + m[M_DRHO]);
    // overshoot behind the shock, outside the smeared contact
    let x_mid = 0.5 * (x_contact + x_exact);
    let peak = (n / 2..n)
        .filter(|&x| (x as f64) > x_mid && (x as f64) < x_exact + 5.0)
        .map(|x| 1.0 + mac[x][M_DRHO])
        .fold(f64::NEG_INFINITY, f64::max);
    let flagged = (n / 2..n).filter(|&x| diag[x].psi > 0.0).count();
    let flagged_far = (n / 2..n)
        .filter(|&x| diag[x].psi > 0.0 && (x as f64 - x_exact).abs() > 6.0)
        .count();
    Outcome {
        steps,
        finite,
        l1,
        shock_dx: x_shock - x_exact,
        shock_travel: x_exact - x0,
        star_r,
        star_l_rho,
        overshoot: (peak - rho_sr) / (rho_sr - rho_r),
        energy_drift: (e1 - e0) / e0,
        flagged,
        flagged_far,
        zeta_max: diag.iter().map(|d| d.zeta_a).fold(0.0, f64::max),
        profile,
    }
}

fn report(
    tube: &Tube,
    nu: f64,
    sensor: bool,
    sizes: &[usize],
    out: &mut std::fs::File,
) -> Vec<Outcome> {
    let rs = &tube.rs;
    let head = format!(
        "{}: s = {:.4}, theta_L = {:.4}, exact p* {:.4} u* {:.4} rho*L {:.4} rho*R {:.4}, shock speed {:.4} (lattice {:.4}); nu {nu:.0e}, sensor {}",
        tube.name,
        tube.s,
        3.0 * tube.s * tube.s * rs.left.p / rs.left.rho,
        rs.p_star,
        rs.u_star,
        rs.rho_star_left(),
        rs.rho_star_right(),
        rs.right_shock_speed().unwrap(),
        tube.shock_speed(),
        if sensor { "on" } else { "off" }
    );
    println!("{head}");
    writeln!(out, "{head}").unwrap();
    let mut res: Vec<Outcome> = Vec::new();
    for &n in sizes {
        let o = run_tube(tube, n, params(nu, sensor));
        let order = res.last().map_or(String::from("   -"), |p| {
            format!("{:4.2}", (p.l1 / o.l1).log2())
        });
        let line = format!(
            "  n {n:>5} steps {:>4} finite {}: L1(rho) {:.3e} order {order} | shock dx {:+.2} cells ({:+.2e} of travel {:.0}) | rho*R {:.4} u* {:.4} p* {:.4} rho*L {:.4} | overshoot {:+.3} | energy drift {:+.2e} | flagged {} ({} > 6 cells from shock), zeta_a max {:.3}",
            o.steps,
            o.finite,
            o.l1,
            o.shock_dx,
            o.shock_dx / o.shock_travel,
            o.shock_travel,
            o.star_r[0],
            o.star_r[1],
            o.star_r[2],
            o.star_l_rho,
            o.overshoot,
            o.energy_drift,
            o.flagged,
            o.flagged_far,
            o.zeta_max
        );
        println!("{line}");
        writeln!(out, "{line}").unwrap();
        res.push(o);
    }
    res
}

fn write_profile(path: &str, o: &Outcome) {
    let mut f = std::fs::File::create(path).unwrap();
    writeln!(f, "# x rho u_lat p_lat | exact rho u_lat p_lat").unwrap();
    for r in &o.profile {
        writeln!(
            f,
            "{} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6]
        )
        .unwrap();
    }
}

fn sod() -> Tube {
    Tube::new(
        "Sod",
        Prim {
            rho: 1.0,
            u: 0.0,
            p: 1.0,
        },
        Prim {
            rho: 0.125,
            u: 0.0,
            p: 0.1,
        },
    )
}

fn strong() -> Tube {
    Tube::new(
        "strong (Ms 2.64)",
        Prim {
            rho: 1.0,
            u: 0.0,
            p: 1.0,
        },
        Prim {
            rho: 0.125,
            u: 0.0,
            p: 0.03,
        },
    )
}

#[test]
fn sod_and_strong_shock_tubes_match_the_exact_solution() {
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/shocktube.txt").unwrap();
    let nu = 1e-4;
    let sizes = [200, 400, 800, 1600];
    let mut ok = true;
    for tube in [sod(), strong()] {
        let res = report(&tube, nu, true, &sizes, &mut out);
        let fine = res.last().unwrap();
        let rs = &tube.rs;
        let errs = [
            (fine.star_r[0] / rs.rho_star_right() - 1.0).abs(),
            (fine.star_r[1] / rs.u_star - 1.0).abs(),
            (fine.star_r[2] / rs.p_star - 1.0).abs(),
            (fine.star_l_rho / rs.rho_star_left() - 1.0).abs(),
        ];
        let worst = errs.iter().copied().fold(0.0f64, f64::max);
        let speed = (fine.shock_dx / fine.shock_travel).abs();
        let msg = format!(
            "  {} at n {}: worst plateau error {worst:.2e} (tol 5e-3), shock speed error {speed:.2e} (tol 3e-3), L1 order 800->1600 {:.2} (tol > 0.7), all finite {}, flagged cells > 6 from the shock {} (tol 0)",
            tube.name,
            sizes[sizes.len() - 1],
            (res[res.len() - 2].l1 / fine.l1).log2(),
            res.iter().all(|o| o.finite),
            res.iter().map(|o| o.flagged_far).sum::<usize>()
        );
        println!("{msg}");
        writeln!(out, "{msg}").unwrap();
        ok &= worst < 5e-3
            && speed < 3e-3
            && res.iter().all(|o| o.finite && o.flagged_far == 0)
            && (res[res.len() - 2].l1 / fine.l1).log2() > 0.7;
        let file = format!(
            "../../runs/comp/shocktube_{}_n800.txt",
            if tube.name == "Sod" { "sod" } else { "strong" }
        );
        write_profile(&file, &res[2]);
    }
    // without the sensor
    for tube in [sod(), strong()] {
        report(&tube, nu, false, &[400], &mut out);
    }
    assert!(ok);
}

/// Calibration of `c_beta` (about 20 s): Rankine-Hugoniot errors and energy drift of both
/// tubes, written to `runs/comp/shocktube_cbeta.txt`.
#[test]
#[ignore]
fn sensor_coefficient_sweep() {
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/shocktube_cbeta.txt").unwrap();
    for tube in [sod(), strong()] {
        for cb in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0] {
            for n in [200, 800, 1600] {
                let mut p = params(1e-4, true);
                p.sensor.c_beta = cb;
                let o = run_tube(&tube, n, p);
                let rs = &tube.rs;
                writeln!(
                    out,
                    "{} c_beta {cb} n {n}: finite {} zeta_a max {:.3} L1 {:.3e} shock speed err {:+.2e} rho*R err {:+.2e} u* err {:+.2e} p* err {:+.2e} rho*L err {:+.2e} overshoot {:+.3} energy drift {:+.2e} flagged {}",
                    tube.name,
                    o.finite,
                    o.zeta_max,
                    o.l1,
                    o.shock_dx / o.shock_travel,
                    o.star_r[0] / rs.rho_star_right() - 1.0,
                    o.star_r[1] / rs.u_star - 1.0,
                    o.star_r[2] / rs.p_star - 1.0,
                    o.star_l_rho / rs.rho_star_left() - 1.0,
                    o.overshoot,
                    o.energy_drift,
                    o.flagged
                )
                .unwrap();
            }
        }
    }
}

/// Mach range of the upwind weight of the characteristic defect difference (spec 4.2) in both
/// tubes, written to `runs/comp/upwind_switch_shocktube.txt`.
#[test]
#[ignore]
fn upwind_switch_shocktube() {
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/upwind_switch_shocktube.txt").unwrap();
    writeln!(
        out,
        "Sod and strong tube, nu 1e-4, sensor on; errors against the exact solution"
    )
    .unwrap();
    for (name, sw) in [
        ("ramp M 0.9 -> 1.1", [0.9, 1.1]),
        ("ramp M 0.8 -> 0.9", [0.8, 0.9]),
        ("ramp M 0.7 -> 0.9", [0.7, 0.9]),
        ("ramp M 0.5 -> 0.9", [0.5, 0.9]),
        ("ramp M 1.0 -> 1.2", [1.0, 1.2]),
        ("upwind along u everywhere", [0.0, 0.0]),
    ] {
        writeln!(out, "{name}").unwrap();
        for tube in [sod(), strong()] {
            for n in [400, 1600] {
                let mut p = params(1e-4, true);
                p.upwind_mach = sw;
                let o = run_tube(&tube, n, p);
                let rs = &tube.rs;
                let worst = [
                    o.star_r[0] / rs.rho_star_right() - 1.0,
                    o.star_r[1] / rs.u_star - 1.0,
                    o.star_r[2] / rs.p_star - 1.0,
                    o.star_l_rho / rs.rho_star_left() - 1.0,
                ]
                .iter()
                .fold(0.0f64, |m, e| m.max(e.abs()));
                writeln!(
                    out,
                    "  {:<17} n {n:>4}: finite {} worst plateau err {worst:.2e} shock speed err {:+.2e} rho*R err {:+.2e} rho*L err {:+.2e} L1 {:.3e} overshoot {:+.3} energy drift {:+.2e} flagged far {}",
                    tube.name,
                    o.finite,
                    o.shock_dx / o.shock_travel,
                    o.star_r[0] / rs.rho_star_right() - 1.0,
                    o.star_l_rho / rs.rho_star_left() - 1.0,
                    o.l1,
                    o.overshoot,
                    o.energy_drift,
                    o.flagged_far
                )
                .unwrap();
            }
        }
    }
}

/// Energy schemes on both tubes (spec 6.4): the entropy equation with the calibrated sensor,
/// the dual energy (zone = sensor on in the cell or on a face), the same zone widened, and
/// the total energy everywhere. Written to `runs/comp/dual_energy_shocktube.txt`.
#[test]
#[ignore]
fn energy_scheme_variants() {
    use lbm_comp::EnergyScheme;
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/dual_energy_shocktube.txt").unwrap();
    let variants: [(&str, EnergyScheme, usize); 6] = [
        ("entropy", EnergyScheme::Entropy, 0),
        ("dual", EnergyScheme::Dual, 0),
        ("dual halo 1", EnergyScheme::Dual, 1),
        ("dual halo 2", EnergyScheme::Dual, 2),
        ("dual halo 4", EnergyScheme::Dual, 4),
        ("total", EnergyScheme::Total, 0),
    ];
    for (name, scheme, halo) in variants {
        for tube in [sod(), strong()] {
            for n in [400, 1600] {
                let mut p = params(1e-4, true);
                p.energy = scheme;
                p.zone_halo = halo;
                let o = run_tube(&tube, n, p);
                let rs = &tube.rs;
                let line = format!(
                    "{name:<12} {:<17} n {n:>4}: finite {} shock speed err {:+.2e} rho*R err {:+.2e} u* err {:+.2e} p* err {:+.2e} rho*L err {:+.2e} L1 {:.3e} overshoot {:+.3} energy drift {:+.2e} flagged {}",
                    tube.name,
                    o.finite,
                    o.shock_dx / o.shock_travel,
                    o.star_r[0] / rs.rho_star_right() - 1.0,
                    o.star_r[1] / rs.u_star - 1.0,
                    o.star_r[2] / rs.p_star - 1.0,
                    o.star_l_rho / rs.rho_star_left() - 1.0,
                    o.l1,
                    o.overshoot,
                    o.energy_drift,
                    o.flagged
                );
                println!("{line}");
                writeln!(out, "{line}").unwrap();
            }
        }
    }
}
