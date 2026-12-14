//! The Spalart-Allmaras model in the compressible reference stepper
//! (`docs/spec/turbulence.md` 8): at a low Mach number the turbulent channel of
//! `tests/sa_channel.rs` steps as with the isothermal stepper, and the total energy changes
//! by the work of the force as without the model.

mod common;

use common::{Channel, geometry};
use lbm_comp::params::CompParams;
use lbm_comp::thermo::{ENERGY_BITS, kinetic_energy};
use lbm_ref::mass_and_momentum;
use lbm_wall::{
    AxisKind, CompWallSim, Face, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallGeometry,
    WallRule, WallSim, sa,
};

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

const U_TAU: f64 = 0.004;
const NU: f64 = 2.0e-5;

/// Channel of height `h` between walls at `tan alpha = p / q` (`p = 0`: along the lattice,
/// cut at `a`).
fn channel(p: u32, q: u32, a: f64, h: f64) -> (Channel, WallGeometry) {
    let (ch, n) = if p == 0 {
        let k = (h + 3.0).ceil() as usize;
        (
            Channel {
                alpha: 0.0,
                a,
                h,
                period: k as f64,
            },
            [1, k, 1],
        )
    } else {
        let r = f64::from(p * p + q * q).sqrt();
        let k = ((h + 2.5) * r / f64::from(p * q)).ceil() as usize;
        (
            Channel {
                alpha: f64::from(p).atan2(f64::from(q)),
                a,
                h,
                period: f64::from(p * q) * k as f64 / r,
            },
            [q as usize * k, p as usize * k, 1],
        )
    };
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    (ch, geometry(&mesh, n, P3, 1, |_| [0.0; 3]))
}

/// The wall-model stepper on the channel with the model on, the velocity of the wall law
/// and `nu~ = kappa u_tau d (1 - d / h)` as the start.
fn start(ch: Channel, geo: WallGeometry, base: lbm_ref::Params<f64>) -> WallSim {
    let law = Spalding::default();
    let mut sim = WallSim::new(geo, base, FP, WallRule::WallModel { law, y_min: 0.75 });
    let dist = move |x: [f64; 3]| {
        let s = ch.s(x).min(ch.h);
        s.min(ch.h - s).max(0.0)
    };
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
        distance: Box::new(dist),
        free_stream: 3.0,
        outer: SaOuter::Rans,
        wall_nodes: SaWallNodes::Solved { model_eddy: false },
    }));
    sim.set_nu_tilde(move |x| {
        let d = dist(x);
        sa::KAPPA * U_TAU * d * (1.0 - d / ch.h) + 3.0 * NU
    });
    sim
}

fn velocity(ch: Channel, x: [f64; 3]) -> [f64; 3] {
    let s = ch.s(x).min(ch.h);
    let d = s.min(ch.h - s).max(0.0);
    let u = U_TAU * Spalding::default().u_plus(d * U_TAU / NU);
    ch.tangent().map(|t| u * t)
}

fn force(ch: Channel) -> lbm_core::force::Force {
    let g = U_TAU * U_TAU / (0.5 * ch.h);
    lbm_core::force::Force::uniform(ch.tangent().map(|t| g * t))
}

fn comp_params() -> CompParams {
    let mut p = CompParams::air(NU, 0.6);
    p.base.c_wale = 0.0;
    p
}

/// Volume mean of the velocity along the channel and of `nu~`.
fn means(geo: &WallGeometry, t: [f64; 3], u: impl Fn(usize) -> [f64; 3], nt: &[f64]) -> (f64, f64) {
    let (mut su, mut sn, mut v) = (0.0, 0.0, 0.0);
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        let ub = u(b);
        su += node.volume * (ub[0] * t[0] + ub[1] * t[1] + ub[2] * t[2]);
        sn += node.volume * nt[b];
        v += node.volume;
    }
    (su / v, sn / v)
}

/// At Mach 0.12 the density and the temperature change by a few parts in a thousand, so
/// the compressible stepper with the model follows the isothermal one: the same bulk
/// velocity and the same `nu~` after 4000 steps, on walls along the lattice and inclined
/// (with the same blend factor of the collision in both).
#[test]
fn the_compressible_channel_follows_the_isothermal_one_at_low_mach() {
    for (p, q, a) in [(0u32, 0u32, 1.25), (1, 2, 0.47)] {
        let h = if p == 0 { 12.5 } else { 12.0 };
        let mut par = comp_params();
        // The two steppers collide with the same blend of the kinetic and the
        // finite-difference stress: the schedule of the compressible collision lowers the
        // blend factor with the Mach number (0.74 here), and that alone moves the bulk
        // velocity by 2.7 % and nu~ by 18 % (`docs/spec/turbulence.md` 8.3).
        // LBM_SA_COMP_SCHEDULE=on shows it; LBM_SA_ISO_SIGMA=0.74 beside it gives the
        // isothermal stepper the same factor, and the two agree again.
        if std::env::var("LBM_SA_COMP_SCHEDULE").as_deref() != Ok("on") {
            par.sigma_schedule = None;
        }
        let env = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok());
        // a fixed blend factor of the compressible collision, and the temperature of the
        // start (the finite-difference stress carries the factor theta)
        if let Some(s) = env("LBM_SA_COMP_SIGMA") {
            par.sigma_schedule = None;
            par.base.sigma = s;
        }
        let theta0 = env("LBM_SA_COMP_THETA").unwrap_or(1.0);
        let mut iso_base = par.base;
        if let Some(s) = env("LBM_SA_ISO_SIGMA") {
            iso_base.sigma = s;
        }
        let steps: usize = std::env::var("LBM_SA_COMP_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4000);
        // isothermal
        let (ch, geo) = channel(p, q, a, h);
        let mut iso = start(ch, geo, iso_base);
        iso.set_force(force(ch));
        iso.set_equilibrium(|x| (0.0, velocity(ch, x)));
        iso.run(steps);
        let mac = iso.macroscopic();
        let nt_iso = iso.nu_tilde().to_vec();
        let (ub_iso, mean_iso) = means(
            iso.geometry(),
            ch.tangent(),
            |b| [mac[b][1], mac[b][2], mac[b][3]],
            &nt_iso,
        );
        // compressible
        let (_, geo) = channel(p, q, a, h);
        let mut comp = CompWallSim::new(start(ch, geo, par.base), par);
        comp.set_state(|x| (1.0, velocity(ch, x), theta0));
        comp.set_force(force(ch));
        comp.run(steps);
        assert_eq!(comp.energy_failures(), 0);
        let m = comp.macroscopic();
        let nt_comp = comp.wall_sim().nu_tilde().to_vec();
        let (ub_comp, mean_comp) = means(
            comp.wall_sim().geometry(),
            ch.tangent(),
            |b| [m[b][1], m[b][2], m[b][3]],
            &nt_comp,
        );
        let top = nt_iso.iter().cloned().fold(0.0, f64::max);
        let geo = comp.wall_sim().geometry();
        let mut worst = 0.0f64;
        let (mut theta_lo, mut theta_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.ghost {
                continue;
            }
            assert!(nt_comp[b].is_finite() && nt_comp[b] >= 0.0);
            worst = worst.max((nt_comp[b] - nt_iso[b]).abs() / top);
            theta_lo = theta_lo.min(m[b][4]);
            theta_hi = theta_hi.max(m[b][4]);
        }
        println!(
            "tan {p}/{} a {a} H {h}: U_b isothermal {ub_iso:.6}, compressible {ub_comp:.6} ({:+.4}); \
             mean nu~/nu {:.2}, {:.2} ({:+.4}); largest |nu~ difference| / max nu~ {worst:.4}; \
             theta {theta_lo:.5}..{theta_hi:.5}; classes {:?}",
            q.max(1),
            ub_comp / ub_iso - 1.0,
            mean_iso / NU,
            mean_comp / NU,
            mean_comp / mean_iso - 1.0,
            comp.wall_sim().sa_classes(),
        );
        if std::env::var("LBM_SA_COMP_ROWS").is_ok() {
            let (wi, wc) = (iso.node_walls(), comp.wall_sim().node_walls());
            let (ei, ec) = (iso.eddy_viscosity(), comp.eddy_viscosity());
            let mut rows: Vec<(f64, String)> = Vec::new();
            for (b, node) in geo.nodes.iter().enumerate() {
                let s = ch.s(node.centroid);
                if node.ghost || s > 0.5 * ch.h || node.cell[0] != 0 {
                    continue;
                }
                let t = ch.tangent();
                let ui = mac[b][1] * t[0] + mac[b][2] * t[1];
                let uc = m[b][1] * t[0] + m[b][2] * t[1];
                rows.push((
                    s,
                    format!(
                        "  d {s:.3} vol {:.3} area {:.3}  u {ui:.5} {uc:.5}  nu~/nu {:7.2} {:7.2}  nu_t/nu {:7.2} {:7.2}  u_tau {:.6} {:.6}  rho {:.5} theta {:.5}",
                        node.volume,
                        wi[b].area,
                        nt_iso[b] / NU,
                        nt_comp[b] / NU,
                        ei[b] / NU,
                        ec[b] / NU,
                        wi[b].u_tau,
                        wc[b].u_tau,
                        1.0 + m[b][0],
                        m[b][4],
                    ),
                ));
            }
            rows.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, r) in rows {
                println!("{r}");
            }
        }
        if std::env::var("LBM_SA_COMP_SCHEDULE").is_ok() || env("LBM_SA_ISO_SIGMA").is_some() {
            // a measurement of the blend factor, not the comparison of the test
            continue;
        }
        assert!((ub_comp / ub_iso - 1.0).abs() < 0.001, "{ub_comp} {ub_iso}");
        assert!(
            (mean_comp / mean_iso - 1.0).abs() < 0.003,
            "{mean_comp} {mean_iso}"
        );
        assert!(worst < 0.01, "{worst}");
    }
}

/// With the model the total energy still changes by the work of the force and by nothing
/// else (`tests/comp_walls.rs`, `forced_channel_heats_by_the_work_of_the_force`): the eddy
/// viscosity only moves energy between cells.
#[test]
fn the_total_energy_changes_by_the_work_of_the_force_with_the_model() {
    let (p, q, a, h) = (1u32, 2u32, 0.47, 12.0);
    let par = comp_params();
    let (ch, geo) = channel(p, q, a, h);
    let mut comp = CompWallSim::new(start(ch, geo, par.base), par);
    comp.set_state(|x| (1.0, velocity(ch, x), 1.0));
    comp.set_force(force(ch));
    // the first step writes E from A and has no previous force
    comp.step();
    let vol: Vec<f64> = comp
        .wall_sim()
        .geometry()
        .nodes
        .iter()
        .map(|n| n.volume)
        .collect();
    let nn = vol.len();
    let unit = (2.0f64).powi(-ENERGY_BITS);
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut worst = 0.0f64;
    let mut eddy = 0.0f64;
    for _ in 1..400 {
        let fs = comp.force_step().expect("force step");
        let (cp, cn) = fs.fields([0.0; 3]);
        let mut work = 0.0;
        for (b, f) in comp.populations().iter().enumerate() {
            let (d, j) = mass_and_momentum(f);
            let rho = 1.0 + d;
            let w = j.map(|v| v / rho);
            work += rho * dot(cn, fs.pend(cp, w)) * vol[b];
            // (the kinetic energy is part of E: nothing to add)
            let _ = kinetic_energy(rho, &w);
        }
        let e0 = comp.totals().2.expect("energy");
        comp.step();
        assert_eq!(comp.energy_failures(), 0, "nodes without energy");
        let e1 = comp.totals().2.expect("energy");
        let de = (e1 - e0) as f64 * unit;
        worst = worst.max((de - work).abs() / unit);
        eddy = comp.eddy_viscosity().iter().cloned().fold(eddy, f64::max);
    }
    println!(
        "{nn} nodes: |dE - work| max {worst:.2} units of E over the steps; largest nu_t / nu {:.1}",
        eddy / NU
    );
    assert!(
        eddy > 50.0 * NU,
        "the model's eddy viscosity is in the collision: {eddy}"
    );
    assert!(
        worst <= nn as f64,
        "the energy gained differs from the work by {worst} units"
    );
}
