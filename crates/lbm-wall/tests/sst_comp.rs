//! The k-omega SST model in the compressible reference stepper (`docs/spec/turbulence.md`
//! 14): at a low Mach number the turbulent channel of `tests/sst_channel.rs` steps as with the
//! isothermal stepper, and the total energy changes by the work of the force as without the
//! model. The counterpart of `tests/sa_comp.rs`.

mod common;

use common::{Channel, geometry};
use lbm_comp::params::CompParams;
use lbm_comp::thermo::ENERGY_BITS;
use lbm_ref::mass_and_momentum;
use lbm_wall::{AxisKind, CompWallSim, Face, MenterSst, Spalding, WallGeometry, WallRule, WallSim, sst};

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

const U_TAU: f64 = 0.004;
const NU: f64 = 2.0e-5;

/// Channel of height `h` between walls at `tan alpha = p / q` (`p = 0`: along the lattice,
/// cut at `a`).
fn channel(p: u32, q: u32, a: f64, h: f64) -> (Channel, WallGeometry) {
    let (ch, n) = if p == 0 {
        let k = (h + 3.0).ceil() as usize;
        (Channel { alpha: 0.0, a, h, period: k as f64 }, [1, k, 1])
    } else {
        let r = f64::from(p * p + q * q).sqrt();
        let k = ((h + 2.5) * r / f64::from(p * q)).ceil() as usize;
        let ch = Channel { alpha: f64::from(p).atan2(f64::from(q)), a, h, period: f64::from(p * q) * k as f64 / r };
        (ch, [q as usize * k, p as usize * k, 1])
    };
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    (ch, geometry(&mesh, n, P3, 1, |_| [0.0; 3]))
}

/// The wall-model stepper on the channel with the model on and the values of the log layer,
/// lowered with the stress towards the centre line, as the start.
fn start(ch: Channel, geo: WallGeometry, base: lbm_ref::Params<f64>) -> WallSim {
    let law = Spalding::default();
    let mut sim = WallSim::new(geo, base, FP, WallRule::WallModel { law, y_min: 0.75 });
    let dist = move |x: [f64; 3]| {
        let s = ch.s(x).min(ch.h);
        s.min(ch.h - s).max(0.0)
    };
    let ambient = sst::Ambient { k: 1.0e-12, omega: 1.0e-6, cd_min: 1.0e-30 };
    sim.set_sst(Some(MenterSst { distance: Box::new(dist), ambient, shield: None }));
    sim.set_sst_values(move |x| {
        let d = dist(x).max(0.25);
        let [k, w] = sst::wall_values(NU, U_TAU * U_TAU, d);
        [k * (1.0 - d / ch.h), w]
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

/// Volume mean of the velocity along the channel and of `v`.
fn means(geo: &WallGeometry, t: [f64; 3], u: impl Fn(usize) -> [f64; 3], v: &[f64]) -> (f64, f64) {
    let (mut su, mut sn, mut vol) = (0.0, 0.0, 0.0);
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        let ub = u(b);
        su += node.volume * (ub[0] * t[0] + ub[1] * t[1] + ub[2] * t[2]);
        sn += node.volume * v[b];
        vol += node.volume;
    }
    (su / vol, sn / vol)
}

/// At Mach 0.12 the density and the temperature change by a few parts in a thousand, so the
/// compressible stepper with the model follows the isothermal one: the same bulk velocity and
/// the same eddy viscosity after 4000 steps, on walls along the lattice and inclined (with the
/// same blend factor of the collision in both, `docs/spec/turbulence.md` 8.3).
#[test]
fn the_compressible_channel_follows_the_isothermal_one_at_low_mach() {
    for (p, q, a) in [(0u32, 0u32, 1.25), (1, 2, 0.47)] {
        let h = if p == 0 { 12.5 } else { 12.0 };
        let mut par = comp_params();
        par.sigma_schedule = None;
        let steps: usize = std::env::var("LBM_SST_COMP_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
        // isothermal
        let (ch, geo) = channel(p, q, a, h);
        let mut iso = start(ch, geo, par.base);
        iso.set_force(force(ch));
        iso.set_equilibrium(|x| (0.0, velocity(ch, x)));
        iso.run(steps);
        let mac = iso.macroscopic();
        let (k_iso, w_iso) = (iso.turbulent_energy().to_vec(), iso.specific_dissipation().to_vec());
        let nt_iso = iso.sst_eddy_viscosity().to_vec();
        let (ub_iso, mean_iso) = means(iso.geometry(), ch.tangent(), |b| [mac[b][1], mac[b][2], mac[b][3]], &nt_iso);
        // compressible
        let (_, geo) = channel(p, q, a, h);
        let mut comp = CompWallSim::new(start(ch, geo, par.base), par);
        comp.set_state(|x| (1.0, velocity(ch, x), 1.0));
        comp.set_force(force(ch));
        comp.run(steps);
        assert_eq!(comp.energy_failures(), 0);
        let m = comp.macroscopic();
        let sim = comp.wall_sim();
        let (k_comp, w_comp, nt_comp) = (sim.turbulent_energy(), sim.specific_dissipation(), sim.sst_eddy_viscosity());
        let (ub_comp, mean_comp) = means(sim.geometry(), ch.tangent(), |b| [m[b][1], m[b][2], m[b][3]], nt_comp);
        let top = nt_iso.iter().cloned().fold(0.0, f64::max);
        let k_top = k_iso.iter().cloned().fold(0.0, f64::max);
        let (mut worst, mut worst_k, mut worst_w) = (0.0f64, 0.0f64, 0.0f64);
        let (mut theta_lo, mut theta_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (b, node) in sim.geometry().nodes.iter().enumerate() {
            if node.ghost {
                continue;
            }
            assert!(k_comp[b].is_finite() && k_comp[b] >= 0.0 && w_comp[b].is_finite() && w_comp[b] > 0.0);
            worst = worst.max((nt_comp[b] - nt_iso[b]).abs() / top);
            worst_k = worst_k.max((k_comp[b] - k_iso[b]).abs() / k_top);
            worst_w = worst_w.max((w_comp[b] / w_iso[b] - 1.0).abs());
            theta_lo = theta_lo.min(m[b][4]);
            theta_hi = theta_hi.max(m[b][4]);
        }
        println!(
            "tan {p}/{} a {a} H {h}: U_b isothermal {ub_iso:.6}, compressible {ub_comp:.6} ({:+.4}); mean nu_t/nu {:.2}, {:.2} ({:+.4}); \
             largest differences: nu_t / max {worst:.4}, k / max {worst_k:.4}, omega (relative) {worst_w:.4}; theta {theta_lo:.5}..{theta_hi:.5}",
            q.max(1),
            ub_comp / ub_iso - 1.0,
            mean_iso / NU,
            mean_comp / NU,
            mean_comp / mean_iso - 1.0,
        );
        assert!((ub_comp / ub_iso - 1.0).abs() < 0.001, "{ub_comp} {ub_iso}");
        assert!((mean_comp / mean_iso - 1.0).abs() < 0.005, "{mean_comp} {mean_iso}");
        assert!(worst < 0.01 && worst_k < 0.01 && worst_w < 0.01, "{worst} {worst_k} {worst_w}");
    }
}

/// With the model the total energy still changes by the work of the force and by nothing else
/// (`tests/comp_walls.rs`, `forced_channel_heats_by_the_work_of_the_force`): the eddy viscosity
/// only moves energy between cells, and `k` is not a part of the energy the stepper keeps
/// (`docs/spec/turbulence.md` 14.3).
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
    let vol: Vec<f64> = comp.wall_sim().geometry().nodes.iter().map(|n| n.volume).collect();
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
        }
        let e0 = comp.totals().2.expect("energy");
        comp.step();
        assert_eq!(comp.energy_failures(), 0, "nodes without energy");
        let e1 = comp.totals().2.expect("energy");
        let de = (e1 - e0) as f64 * unit;
        worst = worst.max((de - work).abs() / unit);
        eddy = comp.eddy_viscosity().iter().cloned().fold(eddy, f64::max);
    }
    println!("{nn} nodes: |dE - work| max {worst:.2} units of E over the steps; largest nu_t / nu {:.1}", eddy / NU);
    assert!(eddy > 50.0 * NU, "the model's eddy viscosity is in the collision: {eddy}");
    assert!(worst <= nn as f64, "the energy gained differs from the work by {worst} units");
}
