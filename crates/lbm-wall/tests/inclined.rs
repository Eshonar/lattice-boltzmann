//! Poiseuille flow in plane channels inclined to the lattice: mass conservation, profile
//! error and its order of convergence.

mod common;

use common::{Channel, geometry, out_file, tee};
use lbm_ref::Params;
use lbm_wall::{AxisKind, Face, Spalding, WallRule, WallSim};

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

pub struct Result {
    pub h: f64,
    pub max_err: f64,
    pub l2_err: f64,
    pub max_normal: f64,
    pub dmass: f64,
    pub nodes: usize,
    pub cut: usize,
    pub steps: usize,
}

/// Channel with `tan alpha = p / q` (q = 0 means alpha = 0 with box width 1), box scale
/// `k`, fluid width 3/4 of the period, lower wall at offset `a`.
#[allow(clippy::too_many_arguments)]
pub fn poiseuille(
    p: u32,
    q: u32,
    k: usize,
    a: f64,
    nu: f64,
    params: Params<f64>,
    rule: WallRule,
    steps_factor: f64,
) -> Result {
    let (alpha, n, period) = if p == 0 {
        (0.0, [1usize, k, 1], k as f64)
    } else {
        let r = f64::from(p * p + q * q).sqrt();
        let alpha = f64::from(p).atan2(f64::from(q));
        (
            alpha,
            [q as usize * k, p as usize * k, 1],
            f64::from(p * q) * k as f64 / r,
        )
    };
    let ch = Channel {
        alpha,
        a,
        h: 0.75 * period,
        period,
    };
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
    let u_max = 0.02;
    let h = ch.h;
    let g = 8.0 * nu * u_max / (h * h);
    let t = ch.tangent();
    let nrm = ch.normal();
    let mut sim = WallSim::new(geo, params, FP, rule);
    sim.set_force(lbm_core::force::Force::uniform(t.map(|v| g * v)));
    sim.set_equilibrium(|_| (0.0, [0.0; 3]));
    let (m0, _) = sim.totals();
    let steps = (steps_factor * h * h / (nu * std::f64::consts::PI.powi(2))) as usize;
    sim.run(steps);
    let (m1, _) = sim.totals();
    let geo = sim.geometry();
    let vol = geo.fluid_volume();
    let mac = sim.macroscopic();
    let (mut max_err, mut l2, mut wsum, mut max_normal) = (0.0f64, 0.0, 0.0, 0.0f64);
    let mut cut = 0;
    for (b, node) in geo.nodes.iter().enumerate() {
        let u = [mac[b][1], mac[b][2], mac[b][3]];
        let s = ch.s(node.centroid);
        let exact = g * s * (h - s) / (2.0 * nu);
        let ut = u[0] * t[0] + u[1] * t[1] + u[2] * t[2];
        let un = u[0] * nrm[0] + u[1] * nrm[1] + u[2] * nrm[2];
        let e = (ut - exact).abs() / u_max;
        max_err = max_err.max(e);
        max_normal = max_normal.max(un.abs() / u_max);
        l2 += node.volume * e * e;
        wsum += node.volume;
        if node.cut {
            cut += 1;
        }
    }
    Result {
        h,
        max_err,
        l2_err: (l2 / wsum).sqrt(),
        max_normal,
        dmass: (m1 - m0).to_f64() / vol,
        nodes: geo.nodes.len(),
        cut,
        steps,
    }
}

#[test]
fn inclined_channel_conserves_mass_to_rounding() {
    let mut f = out_file("inclined_mass.txt");
    tee(
        &mut f,
        "Poiseuille in inclined channels, short runs (10 H^2/(nu pi^2) steps), nu 0.1, default parameters:",
    );
    for (p, q, k, a) in [
        (0u32, 0u32, 12usize, 1.37),
        (1, 2, 8, 0.37),
        (1, 1, 12, 0.21),
        (1, 3, 5, 0.6),
    ] {
        let r = poiseuille(
            p,
            q,
            k,
            a,
            0.1,
            Params::new(0.1, 0.6),
            WallRule::BounceBack,
            10.0,
        );
        tee(
            &mut f,
            &format!(
                "  tan alpha = {p}/{q}  H = {:6.2}  nodes {:5} (cut {:4})  steps {:6}  mass change / fluid volume {:+.2e} (tolerance 1e-13)",
                r.h, r.nodes, r.cut, r.steps, r.dmass
            ),
        );
        assert!(r.dmass.abs() < 1e-13);
    }
}

#[test]
#[ignore = "about two minutes; writes runs/wall/inclined_convergence.txt"]
fn inclined_poiseuille_convergence() {
    let mut f = out_file("inclined_convergence.txt");
    for (label, rule) in [
        ("volumetric bounce-back", WallRule::BounceBack),
        (
            "specular + friction (Spalding, linear at these y+), sampling below y = 0.75",
            WallRule::WallModel {
                law: Spalding::default(),
                y_min: 0.75,
            },
        ),
    ] {
        tee(&mut f, &format!("{label}:"));
        tee(
            &mut f,
            "Poiseuille in inclined channels, nu 0.1, u_max 0.02, default parameters (sigma 0.98, WALE), 45 H^2/(nu pi^2) steps",
        );
        tee(
            &mut f,
            "errors relative to u_max of the exact parabola at the node centroids; order between successive H",
        );
        for (p, q, ks, a) in [
            (0u32, 0u32, [8usize, 16, 32], 1.37),
            (1, 2, [5, 10, 20], 0.37),
            (1, 1, [8, 16, 32], 0.21),
            (1, 3, [4, 8, 16], 0.6),
        ] {
            let mut prev: Option<Result> = None;
            for k in ks {
                let r = poiseuille(p, q, k, a, 0.1, Params::new(0.1, 0.6), rule, 45.0);
                let orders = prev
                    .as_ref()
                    .map(|o| {
                        let lh = (r.h / o.h).ln();
                        (
                            format!("{:5.2}", (o.max_err / r.max_err).ln() / lh),
                            format!("{:5.2}", (o.l2_err / r.l2_err).ln() / lh),
                        )
                    })
                    .unwrap_or(("    -".into(), "    -".into()));
                tee(
                    &mut f,
                    &format!(
                        "  tan alpha = {p}/{q}  H = {:6.2}  nodes {:5} (cut {:4})  max err {:.3e} (order {})  L2 err {:.3e} (order {})  max |u_n| {:.1e}  mass change {:+.1e}",
                        r.h,
                        r.nodes,
                        r.cut,
                        r.max_err,
                        orders.0,
                        r.l2_err,
                        orders.1,
                        r.max_normal,
                        r.dmass
                    ),
                );
                assert!(r.dmass.abs() < 1e-12);
                prev = Some(r);
            }
        }
    }
}

#[test]
#[ignore = "about half a minute; writes runs/wall/wall_force.txt"]
fn wall_force_balances_the_body_force() {
    // Steady channel: the momentum the walls take per step equals the body force on the
    // fluid. Checked for the momentum exchanged by the wall treatment and for the force
    // integrated over the reconstructed wall elements (pressure rho/3 on the area vector
    // plus the wall shear stress).
    let mut f = out_file("wall_force.txt");
    tee(
        &mut f,
        "steady Poiseuille, tan alpha = 1/2, box 20 x 10 (H = 6.71), nu 0.1, 45 H^2/(nu pi^2) steps",
    );
    for (label, rule) in [
        ("volumetric bounce-back", WallRule::BounceBack),
        (
            "specular + friction",
            WallRule::WallModel {
                law: Spalding::default(),
                y_min: 0.75,
            },
        ),
    ] {
        let (p, q, k, nu) = (1u32, 2u32, 10usize, 0.1);
        let r = f64::from(p * p + q * q).sqrt();
        let alpha = f64::from(p).atan2(f64::from(q));
        let n = [q as usize * k, p as usize * k, 1];
        let period = f64::from(p * q) * k as f64 / r;
        let ch = Channel {
            alpha,
            a: 0.37,
            h: 0.75 * period,
            period,
        };
        let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
        let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
        let g = 8.0 * nu * 0.02 / (ch.h * ch.h);
        let t = ch.tangent();
        let mut sim = WallSim::new(geo, Params::new(nu, 0.6), FP, rule);
        sim.set_force(lbm_core::force::Force::uniform(t.map(|v| g * v)));
        sim.set_equilibrium(|_| (0.0, [0.0; 3]));
        let steps = (45.0 * ch.h * ch.h / (nu * std::f64::consts::PI.powi(2))) as usize;
        sim.run(steps);
        let (dm, _) = sim.totals();
        let mass = sim.geometry().fluid_volume() + dm.to_f64();
        let body = t.map(|v| g * v * mass);
        let ex = sim.wall_exchange();
        let sf = sim.surface_force();
        let mut surf = [0.0; 3];
        for v in &sf {
            for a in 0..3 {
                surf[a] += v[a];
            }
        }
        let along = |v: [f64; 3]| v[0] * t[0] + v[1] * t[1];
        let fric: f64 = sim.node_walls().iter().map(|w| along(w.friction)).sum();
        let pres: f64 = sim
            .geometry()
            .nodes
            .iter()
            .zip(sim.macroscopic())
            .map(|(n, m)| along(n.wall_vector.map(|v| -(1.0 + m[0]) / 3.0 * v)))
            .sum();
        tee(
            &mut f,
            &format!(
                "    parts of the surface integral along the channel: friction {fric:.5e}, pressure {pres:.3e}"
            ),
        );
        let rel_ex = along(ex) / along(body) - 1.0;
        let rel_sf = along(surf) / along(body) - 1.0;
        tee(
            &mut f,
            &format!(
                "  {label:<24} body force {:.5e}  exchanged momentum {:.5e} ({rel_ex:+.1e}, tolerance 1e-6)  surface integral {:.5e} ({rel_sf:+.2e})",
                along(body),
                along(ex),
                along(surf)
            ),
        );
        assert!(rel_ex.abs() < 1e-6);
    }
}
