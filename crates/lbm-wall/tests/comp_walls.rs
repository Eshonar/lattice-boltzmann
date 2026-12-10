//! Compressible walls (`docs/spec/wall_kernel.md` 8, step W4a): the reference stepper
//! `CompWallSim` against `lbm_comp::sim::CompSim` without bodies, the exact total energy of a
//! closed box with walls, and the fixed point of a uniform flow sliding along moving walls.

mod common;

use common::{Channel, geometry, out_file, prism, tee};
use lbm_comp::params::CompParams;
use lbm_comp::sim::CompSim;
use lbm_comp::thermo::{ENERGY_BITS, kinetic_energy, rho_pow};
use lbm_core::Q;
use lbm_geom::{GridFrame, Surface, SurfaceOptions, shapes, vec3};
use lbm_ref::mass_and_momentum;
use lbm_wall::{
    AxisKind, CompWallSim, Face, Spalding, WallGeometry, WallModelVariant, WallRule, WallSim,
};

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

fn wall_model() -> WallRule {
    WallRule::WallModel {
        law: Spalding::default(),
        y_min: 0.75,
    }
}

/// A periodic box without bodies (a small block far outside it stands for "no surface").
fn empty_box(n: [usize; 3]) -> WallGeometry {
    let far = 1.0e3;
    let mesh = prism(
        &[(far, far), (far + 1.0, far), (far + 1.0, far + 1.0), (far, far + 1.0)],
        far,
        far + 1.0,
    );
    geometry(&mesh, n, P3, 1, |_| [0.0; 3])
}

/// The channel with `tan alpha = 1/2` of `tests/inclined.rs` (box `2 k x k`), walls moving with
/// `u_wall`.
fn channel(n_scale: usize, u_wall: [f64; 3]) -> (Channel, WallGeometry) {
    let (p, q, k) = (1u32, 2u32, n_scale);
    let r = f64::from(p * p + q * q).sqrt();
    let alpha = f64::from(p).atan2(f64::from(q));
    let n = [q as usize * k, p as usize * k, 1];
    let period = f64::from(p * q) * k as f64 / r;
    let ch = Channel {
        alpha,
        a: 0.3,
        h: 0.75 * period,
        period,
    };
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    (ch, geometry(&mesh, n, P3, 1, move |_| u_wall))
}

fn sphere_box(n: usize, r: f64) -> WallGeometry {
    let c = 0.5 * n as f64;
    let mesh = shapes::icosphere(vec3(c + 0.13, c - 0.21, c + 0.07), r, 4);
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    WallGeometry::from_surface(&surface, &frame, 1, [n, n, n], P3, |_| [0.0; 3])
}

/// The compressible stepper on `geo`; for the wall model `surfel` selects the reflection of
/// the wall elements, otherwise the per-node reflection (`WallSim::new` makes the surfels the
/// default of the wall model, spec 8.8).
fn comp_sim(geo: WallGeometry, par: CompParams, rule: WallRule, surfel: bool) -> CompWallSim {
    let mut sim = WallSim::new(geo, par.base, FP, rule);
    if matches!(rule, WallRule::WallModel { .. }) {
        sim.set_wall_model_variant(if surfel { WallModelVariant::SURFEL } else { WallModelVariant::SPEC });
    }
    CompWallSim::new(sim, par)
}

fn params() -> CompParams {
    let mut p = CompParams::air(0.02, 0.6);
    p.base.c_wale = 0.0;
    p
}

/// Without bodies every node is regular: the reference gives the bits of `CompSim` (populations
/// and stored total energy after every step).
#[test]
fn no_bodies_give_the_bits_of_comp_sim() {
    let mut out = out_file("w4a_comp_identity.txt");
    for (n, wale) in [([10usize, 8, 6], 0.0), ([12, 10, 1], 0.0), ([8, 6, 5], 0.5)] {
        let mut par = params();
        par.base.c_wale = wale;
        let tau = std::f64::consts::TAU;
        let nf = n.map(|v| v as f64);
        let state = move |x: f64, y: f64, z: f64| {
            let (sx, cy, sz) = ((tau * x / nf[0]).sin(), (tau * y / nf[1]).cos(), (tau * z / nf[2]).sin());
            (
                1.0 + 0.02 * sx * cy,
                [0.08 + 0.03 * cy, 0.02 * sx - 0.01 * sz, 0.015 * sx * cy],
                1.0 + 0.1 * sx * sz - 0.05 * cy,
            )
        };
        let mut reference = CompSim::new(n[0], n[1], n[2], par);
        reference.set_state(|x, y, z| state(x as f64, y as f64, z as f64));
        let sim = WallSim::new(empty_box(n), par.base, FP, WallRule::BounceBack);
        let mut comp = CompWallSim::new(sim, par);
        comp.set_state(|c| state(c[0] - 0.5, c[1] - 0.5, c[2] - 0.5));
        let geo = comp.wall_sim().geometry().clone();
        let index: Vec<usize> = geo
            .nodes
            .iter()
            .map(|nd| {
                let c = nd.cell.map(|v| v as usize);
                reference.index(c[0], c[1], c[2])
            })
            .collect();
        let (faces, mixed, links) = comp.energy_paths();
        assert_eq!((mixed, links), (0, 0), "no wall region without bodies");
        let mut worst = (0usize, 0usize);
        for step in 1..=25 {
            reference.step();
            comp.step();
            let (rf, re) = (reference.populations(), reference.stored_energy());
            let (cf, ce) = (comp.populations(), comp.stored_energy());
            let mut df = 0;
            let mut de = 0;
            for (b, &i) in index.iter().enumerate() {
                df += (0..Q).filter(|&q| rf[i][q].to_bits() != cf[b][q].to_bits()).count();
                de += usize::from(re[i] != ce[b]);
            }
            if df + de > 0 && worst == (0, 0) {
                tee(&mut out, &format!("{n:?}: first difference at step {step}: {df} populations, {de} energies"));
            }
            worst = (worst.0.max(df), worst.1.max(de));
        }
        tee(
            &mut out,
            &format!(
                "{n:?}, c_wale {wale}: {} nodes, {faces} faces; differing populations {}, energies {} (25 steps)",
                index.len(),
                worst.0,
                worst.1
            ),
        );
        assert_eq!(worst, (0, 0), "{n:?}");
    }
}

/// An acoustic pulse with a mean flow in closed boxes with walls: the sum of the stored total
/// energies does not change by one unit in any step (spec 8.2: adiabatic fixed walls, no body
/// force), the mass changes by rounding only, and the temperature stays near the pulse's (no
/// spike on small cut cells).
#[test]
fn closed_boxes_keep_the_total_energy_to_the_unit() {
    let mut out = out_file("w4a_comp_energy.txt");
    let steps = 400;
    let cases: Vec<(&str, WallGeometry, WallRule, bool)> = vec![
        ("channel tan 1/2, bounce-back", channel(8, [0.0; 3]).1, WallRule::BounceBack, false),
        ("channel tan 1/2, wall model", channel(8, [0.0; 3]).1, wall_model(), false),
        ("channel tan 1/2, wall model (surfels)", channel(8, [0.0; 3]).1, wall_model(), true),
        ("sphere r 3.3, bounce-back", sphere_box(12, 3.3), WallRule::BounceBack, false),
        ("sphere r 3.3, wall model", sphere_box(12, 3.3), wall_model(), false),
        ("sphere r 3.3, wall model (surfels)", sphere_box(12, 3.3), wall_model(), true),
    ];
    for (name, geo, rule, surfel) in cases {
        let par = params();
        let gamma = par.gamma;
        let n = geo.n.map(|v| v as f64);
        let mut comp = comp_sim(geo, par, rule, surfel);
        let c = n.map(|v| 0.3 * v);
        comp.set_state(|x| {
            let r2: f64 = (0..3).filter(|&a| n[a] > 1.0).map(|a| (x[a] - c[a]).powi(2)).sum();
            let rho = 1.0 + 0.03 * (-r2 / 4.0).exp();
            // adiabatic: theta = rho^(gamma - 1) (A = 1)
            (rho, [0.06, -0.02, 0.01 * f64::from(u8::from(n[2] > 1.0))], rho_pow(rho, gamma))
        });
        comp.step();
        let (m0, _, e0) = comp.totals();
        let e0 = e0.expect("energy after the first step");
        let mut worst_e = 0i128;
        let mut worst_m = 0.0f64;
        let mut failures = 0;
        // largest |theta - 1| and |A - 1| (NaN kept: it fails the comparison below)
        let mut peak = [0.0f64; 2];
        for _ in 1..steps {
            comp.step();
            let (m, _, e) = comp.totals();
            let e = e.expect("energy");
            worst_e = worst_e.max((e - e0).abs());
            worst_m = worst_m.max((m - m0).abs());
            failures += comp.energy_failures();
            for m in comp.macroscopic() {
                for (k, v) in [m[4], m[5]].iter().enumerate() {
                    let d = (v - 1.0).abs();
                    peak[k] = if d.is_nan() || peak[k].is_nan() { f64::NAN } else { peak[k].max(d) };
                }
            }
        }
        let (faces, mixed, links) = comp.energy_paths();
        let wall = comp.wall_nodes().iter().filter(|&&w| w).count();
        tee(
            &mut out,
            &format!(
                "{name}: {} nodes ({wall} wall), {faces} regular faces ({mixed} partly by links), \
                 {links} links; {steps} steps: |E - E0| max {worst_e} units, \
                 |mass - mass0| max {worst_m:.2e} (mass {m0:.6}), nodes without E {failures}, \
                 over the run max |theta - 1| {:.2e}, max |A - 1| {:.2e}",
                comp.populations().len(),
                peak[0],
                peak[1]
            ),
        );
        assert_eq!(worst_e, 0, "{name}: total energy changed");
        assert!(peak.iter().all(|v| v.is_finite()), "{name}: {peak:?}");
        assert_eq!(failures, 0, "{name}: nodes without energy");
        assert!(worst_m < 1e-11 * m0, "{name}: mass changed by {worst_m}");
    }
}

/// Largest `|drho|`, `|u - U|`, `|theta - theta0|` after 200 steps of a uniform state sliding
/// with walls that move with it along the inclined channel (NaN kept).
fn slide_deviation(rule: WallRule, surfel: bool, speed: f64, theta0: f64) -> [f64; 3] {
    let (ch, _) = channel(8, [0.0; 3]);
    let u = ch.tangent().map(|v| speed * v);
    let (_, geo) = channel(8, u);
    let par = params();
    let mut comp = comp_sim(geo, par, rule, surfel);
    comp.set_state(|_| (1.0, u, theta0));
    comp.run(200);
    comp.step();
    let mut dev = [0.0f64; 3];
    let keep_nan = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) };
    for m in comp.macroscopic() {
        dev[0] = keep_nan(dev[0], m[0].abs());
        for a in 0..3 {
            dev[1] = keep_nan(dev[1], (m[1 + a] - u[a]).abs());
        }
        dev[2] = keep_nan(dev[2], (m[4] - theta0).abs());
    }
    dev
}

/// A uniform state at `theta != 1` sliding with walls that move with it along an inclined
/// channel is the fixed point of the wall model up to the cubic terms of the product
/// equilibrium, as in the isothermal model (spec 8.1, 8.7): the deviations after 200 steps fall
/// with the cube of the speed. Bounce-back keeps the error of 5.1 proportional to the speed
/// (as without the energy); it is reported.
#[test]
fn uniform_flow_sliding_with_the_walls_stays() {
    let mut out = out_file("w4a_comp_slide.txt");
    for theta0 in [0.7, 1.0, 1.3] {
        for (rule_name, rule, surfel) in [
            ("bounce-back", WallRule::BounceBack, false),
            ("wall model", wall_model(), false),
            ("wall model (surfels)", wall_model(), true),
        ] {
            let mut devs = Vec::new();
            for speed in [0.025, 0.05] {
                let dev = slide_deviation(rule, surfel, speed, theta0);
                tee(
                    &mut out,
                    &format!(
                        "theta {theta0}, {rule_name}, |u| {speed}: after 200 steps max |drho| {:.2e}, \
                         max |u - U| {:.2e}, max |theta - theta0| {:.2e}",
                        dev[0], dev[1], dev[2]
                    ),
                );
                assert!(dev.iter().all(|v| v.is_finite()), "{theta0} {rule_name} {speed}");
                devs.push(dev);
            }
            if matches!(rule, WallRule::WallModel { .. }) {
                for k in 0..3 {
                    let ratio = devs[1][k] / devs[0][k];
                    assert!(ratio > 6.0, "{theta0}: deviation {k} grows by {ratio} for twice the speed");
                }
                assert!(devs[1][2] < 1e-3, "{theta0}: theta deviation {}", devs[1][2]);
            }
        }
    }
}

/// An isentropic plane sound wave meeting the inclined channel walls at 53 degrees to their
/// normal (spec 8.5, 3): it stays bounded, and the entropy variable (largest `|A - 1|` over 400
/// steps) stays of the size the same wave has without bodies. Conduction of the wave's
/// temperature makes a first-order `A` in the bulk too. Measured (spec 8.7): bounce-back 1.9
/// times the wave without bodies, wall model 3.8 times (the local edge work `6 g~ . (p U)` that
/// keeps the sliding fixed point; 1.7 without it). The bound guards that.
#[test]
fn oblique_sound_wave_on_inclined_walls_makes_no_extra_entropy() {
    let mut out = out_file("w4a_comp_oblique_wave.txt");
    let steps = 400;
    let cases: Vec<(&str, Option<WallRule>, bool)> = vec![
        ("no bodies", None, false),
        ("bounce-back", Some(WallRule::BounceBack), false),
        ("wall model", Some(wall_model()), false),
        ("wall model (surfels)", Some(wall_model()), true),
    ];
    let mut reference = Vec::new();
    for (name, rule, surfel) in cases {
        let mut peaks = Vec::new();
        for eps in [1e-3, 2e-3] {
            let par = params();
            let gamma = par.gamma;
            let (geo, rule) = match rule {
                Some(r) => (channel(8, [0.0; 3]).1, r),
                None => (empty_box([16, 8, 1]), WallRule::BounceBack),
            };
            let n = geo.n.map(|v| v as f64);
            let mut comp = comp_sim(geo, par, rule, surfel);
            // wave vector 2 pi (1/16, 2/16) (box-periodic), along (1, 2)/sqrt 5
            let k = [std::f64::consts::TAU / n[0], 2.0 * std::f64::consts::TAU / n[0]];
            let kn = (k[0] * k[0] + k[1] * k[1]).sqrt();
            let cs = lbm_comp::thermo::sound_speed(1.0, gamma);
            comp.set_state(|x| {
                let ph = (k[0] * x[0] + k[1] * x[1]).cos();
                let rho = 1.0 + eps * ph;
                let s = eps * cs * ph;
                (rho, [s * k[0] / kn, s * k[1] / kn, 0.0], rho_pow(rho, gamma))
            });
            let mut peak = [0.0f64; 2];
            for _ in 0..steps {
                comp.step();
                for m in comp.macroscopic() {
                    for (j, v) in [m[0], m[5] - 1.0].iter().enumerate() {
                        let d = v.abs();
                        peak[j] = if d.is_nan() || peak[j].is_nan() { f64::NAN } else { peak[j].max(d) };
                    }
                }
            }
            tee(
                &mut out,
                &format!(
                    "{name}, amplitude {eps:.0e}: {steps} steps, max |drho| {:.3e}, max |A - 1| {:.3e}",
                    peak[0], peak[1]
                ),
            );
            assert!(peak.iter().all(|v| v.is_finite()), "{name} {eps}");
            assert!(peak[0] < 3.0 * eps, "{name} {eps}: the wave grew to {}", peak[0]);
            peaks.push(peak[1]);
        }
        let ratio = peaks[1] / peaks[0];
        if reference.is_empty() {
            tee(&mut out, &format!("{name}: |A - 1| grows by {ratio:.2} for twice the amplitude"));
            reference = peaks;
        } else {
            let rel: Vec<f64> = peaks.iter().zip(&reference).map(|(p, r)| p / r).collect();
            tee(
                &mut out,
                &format!(
                    "{name}: |A - 1| grows by {ratio:.2} for twice the amplitude; \
                     {:.2} and {:.2} times the wave without bodies",
                    rel[0], rel[1]
                ),
            );
            assert!(rel.iter().all(|&v| v < 5.0), "{name}: walls add entropy ({rel:?})");
        }
    }
}

/// A body force along the closed inclined channel (`force.md` 2.3 F-D1 and F-T7, spec 8.12):
/// the collision adds the work `W = KE(rho, u) - KE(rho, w)` of the force to `E`, so in every
/// step (with the same force as the step before) the sum of the stored energies grows by
/// `sum rho a . V vol`, `V = pend(w) = w + a/2`, to the rounding of one unit per node (fixed
/// adiabatic walls add nothing). In the steady flow that heating is the viscous dissipation:
/// the internal energy `E - KE(w)` grows by the work of the force, without the `rho a^2 / 2`
/// per cell and step of the first proposal (`E` paired with `V`, work `rho u . a`), which is
/// reported for scale.
#[test]
fn forced_channel_heats_by_the_work_of_the_force() {
    let mut out = out_file("f_t7_comp_force.txt");
    let (ch, _) = channel(8, [0.0; 3]);
    let par = params();
    let nu = par.base.nu;
    // steady Poiseuille with u_max 0.01 across the width h: g = 8 nu u_max / h^2
    let g = 8.0 * nu * 0.01 / (ch.h * ch.h);
    let accel = ch.tangent().map(|v| g * v);
    let steps = (30.0 * ch.h * ch.h / (nu * std::f64::consts::PI.powi(2))).ceil() as usize;
    let unit = (2.0f64).powi(-ENERGY_BITS);
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    tee(
        &mut out,
        &format!(
            "closed channel tan alpha = 1/2 (h {:.2}), fixed walls, nu {nu}, |a| {g:.3e} along the channel \
             (u_max 0.01), {steps} steps (30 h^2/(nu pi^2))",
            ch.h
        ),
    );
    for (name, rule, variant) in [
        ("bounce-back", WallRule::BounceBack, None),
        ("wall model (per node)", wall_model(), Some(WallModelVariant::SPEC)),
        ("wall model (surfels)", wall_model(), Some(WallModelVariant::SURFEL)),
    ] {
        let mut sim = WallSim::new(channel(8, [0.0; 3]).1, par.base, FP, rule);
        if let Some(v) = variant {
            sim.set_wall_model_variant(v);
        }
        let mut comp = CompWallSim::new(sim, par);
        comp.set_state(|_| (1.0, [0.0; 3], 1.0));
        comp.set_force(lbm_core::force::Force::uniform(accel));
        // the first step writes E from A and has no previous force
        comp.step();
        let vol: Vec<f64> = comp.wall_sim().geometry().nodes.iter().map(|n| n.volume).collect();
        let nn = vol.len();
        // largest |dE - P| over the steps, in units of E
        let mut worst = 0.0f64;
        // (P, internal energy gain, kinetic energy change, rho a^2/2 sum) of the last step
        let mut last = [0.0f64; 4];
        let mut u_max = 0.0f64;
        for _ in 1..steps {
            let fs = comp.force_step().expect("force step");
            let (cp, cn) = fs.fields([0.0; 3]);
            assert_eq!(cp, cn, "{name}: the force of the step before is the same");
            let mut work = 0.0;
            let mut ke0 = 0.0;
            let mut extra = 0.0;
            for (b, f) in comp.populations().iter().enumerate() {
                let (d, j) = mass_and_momentum(f);
                let rho = 1.0 + d;
                let w = j.map(|v| v / rho);
                work += rho * dot(cn, fs.pend(cp, w)) * vol[b];
                ke0 += kinetic_energy(rho, &w) * vol[b];
                extra += 0.5 * rho * dot(cn, cn) * vol[b];
            }
            let e0 = comp.totals().2.expect("energy");
            comp.step();
            assert_eq!(comp.energy_failures(), 0, "{name}: nodes without energy");
            let e1 = comp.totals().2.expect("energy");
            let de = (e1 - e0) as f64 * unit;
            worst = worst.max((de - work).abs() / unit);
            let mut ke1 = 0.0;
            u_max = 0.0;
            for (b, f) in comp.populations().iter().enumerate() {
                let (d, j) = mass_and_momentum(f);
                let rho = 1.0 + d;
                let w = j.map(|v| v / rho);
                ke1 += kinetic_energy(rho, &w) * vol[b];
                u_max = u_max.max(dot(fs.pend(cp, w), ch.tangent()));
            }
            last = [work, de - (ke1 - ke0), ke1 - ke0, extra];
        }
        let [work, heat, dke, extra] = last;
        tee(
            &mut out,
            &format!(
                "  {name:<22} {nn} nodes: |dE - sum rho a.V vol| max {worst:.2} units of E over the steps; \
                 last step: work {work:.6e}, internal energy gain {heat:.6e} (rel {:+.1e}), dKE {dke:+.1e}, \
                 first proposal's extra sum rho a^2/2 vol {extra:.3e} ({:.1e} of the work), max V along {u_max:.4}",
                (heat - work) / work,
                extra / work
            ),
        );
        assert!(worst <= nn as f64, "{name}: the energy gained differs from the work by {worst} units");
        assert!((heat - work).abs() < 0.1 * extra, "{name}: heating {heat} vs work {work} (extra {extra})");
    }
}

/// The faces and the links of the energy pass are made node by node on the threads
/// (`amr_pool.md` 14.47): those the stepper holds are, bit for bit and in their order, those of
/// one thread. A sphere in a periodic box with more nodes than the threads start at, both wall
/// rules.
#[test]
fn the_faces_and_links_made_on_the_threads_are_those_of_one_thread() {
    for (name, rule, surfel) in [("bounce-back", WallRule::BounceBack, false), ("wall model", wall_model(), true)] {
        let comp = comp_sim(sphere_box(24, 7.3), params(), rule, surfel);
        let nodes = comp.wall_sim().geometry().nodes.len();
        assert!(nodes >= 2048, "{name}: {nodes} nodes are made on one thread");
        let (same, faces, links) = comp.faces_and_links_in_order();
        println!("  {name}: {nodes} nodes, {faces} faces and {links} links, the same on one thread and on the threads");
        assert!(same, "{name}: the faces or the links differ");
        assert!(faces > 0 && links > 0);
    }
}
