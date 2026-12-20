//! Backward-facing step with the wall model: the Spalart-Allmaras model without shielding and
//! as a DDES with the aligned shielding (`docs/spec/turbulence.md` 3.2, form (d)) in a flow
//! that leaves the wall at an edge and comes back to it.
//!
//! The plates of `tests/adverse.rs` show what the shielding does in an attached layer. They
//! cannot show the other side: their pressure gradient is a body force, which drives the slow
//! fluid of a separated layer backwards through the outlet. Here the edge of the step fixes
//! the separation and no force is needed. Without shielding the model gives the steady bubble
//! of a RANS solution; as a DDES its eddy viscosity must fall to the size of the grid's
//! behind the edge, and the shear layer must roll up.
//!
//! Box: a floor at the height `H` from the inlet to the edge, then at 0; the upper side is a
//! mirror, at 9 H above the lower floor (the expansion 9 / 8 of Driver and Seegmiller, AIAA J.
//! 23 (1985) 163, and their Reynolds number 37 400 of `H`; the layer at the edge is thinner
//! here, so their length of the bubble, 6.3 H, is an orientation and not a reference).

mod common;

use common::{geometry, out_file, prism, tee};
use lbm_ref::Params;
use lbm_wall::{AxisKind, Face, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallRule, WallSim};
use std::io::Write;

fn number(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// `LBM_STEP=sa|sa-aligned`, `LBM_STEP_H` (cells, 12), `LBM_STEP_SPAN` (cells, 1: two
/// dimensions), `LBM_STEP_TIMES` (length of the run in passages of the box, 12; the second half
/// is averaged).
#[test]
#[ignore = "an hour; LBM_STEP=sa|sa-aligned; writes runs/wall/step_<model>_h<H>_z<span>*.txt"]
fn backward_facing_step() {
    let model = std::env::var("LBM_STEP").unwrap_or_else(|_| "sa-aligned".into());
    let outer = match model.as_str() {
        "sa" => SaOuter::Rans,
        "sa-aligned" => SaOuter::DdesAligned,
        _ => panic!("LBM_STEP=sa|sa-aligned"),
    };
    let (h, nz, times) = (number("LBM_STEP_H", 12), number("LBM_STEP_SPAN", 1), number("LBM_STEP_TIMES", 12));
    let (x_s, nx, ny) = (8 * h, 8 * h + 24 * h, 9 * h);
    let (hf, xf) = (h as f64, x_s as f64);
    let u_0 = 0.1;
    let nu = u_0 * hf / 37_400.0;
    let name = format!("step_{model}_h{h}_z{nz}");
    let mut f = out_file(&format!("{name}.txt"));
    tee(
        &mut f,
        &format!("backward-facing step, model {model}: H = {h} cells, box {nx} x {ny} x {nz}, edge at x = {x_s}, U = {u_0}, nu = {nu:.3e}"),
    );

    let far = 20.0;
    let mesh = prism(
        &[
            (-far, -far),
            (nx as f64 + far, -far),
            (nx as f64 + far, 0.0),
            (xf, 0.0),
            (xf, hf),
            (-far, hf),
        ],
        -2.0,
        nz as f64 + 2.0,
    );
    let axes = [AxisKind::Open, AxisKind::Open, AxisKind::Periodic];
    let geo = geometry(&mesh, [nx, ny, nz], axes, 1, |_| [0.0; 3]);
    let faces = [
        [Face::FarField { drho: 0.0, u: [u_0, 0.0, 0.0] }, Face::Pressure { drho: 0.0 }],
        [Face::Symmetry, Face::Symmetry],
        [Face::Periodic, Face::Periodic],
    ];
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    let rule = WallRule::WallModel { law: Spalding::default(), y_min: 0.75 };
    let mut sim = WallSim::new(geo, params, faces, rule);
    let tau = std::f64::consts::TAU;
    sim.set_equilibrium(|p| {
        if p[1] <= hf {
            return (0.0, [0.0; 3]);
        }
        // a small wave along the span, for the flow to become three-dimensional
        let w = if nz > 1 { 0.02 * u_0 * (tau * 2.0 * p[2] / nz as f64).sin() * (tau * p[0] / (3.0 * hf)).sin() } else { 0.0 };
        (0.0, [u_0, w, w])
    });
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
        distance: Box::new(move |p| {
            if p[0] <= xf {
                p[1] - hf
            } else {
                p[1].min((p[0] - xf).hypot((p[1] - hf).max(0.0)))
            }
            .abs()
        }),
        free_stream: 3.0,
        outer,
        wall_nodes: SaWallNodes::Solved { model_eddy: false },
    }));

    // the nodes of the box by place (none is split here)
    let mut node = vec![u32::MAX; nx * ny * nz];
    let mut bottom = vec![u32::MAX; nx * nz];
    for (b, n) in sim.geometry().nodes.iter().enumerate() {
        if n.ghost {
            continue;
        }
        let [x, y, z] = n.cell.map(|v| v as usize);
        node[(z * ny + y) * nx + x] = b as u32;
        if y == if x < x_s { h } else { 0 } {
            bottom[z * nx + x] = b as u32;
        }
    }
    let at = |x: usize, y: usize, z: usize| node[(z * ny + y) * nx + x] as usize;

    let passage = (nx as f64 / u_0) as usize;
    let steps = passage * times;
    let every = 20usize;
    let t = std::time::Instant::now();
    let mut probe = out_file(&format!("{name}_probe.txt"));
    let _ = writeln!(probe, "# step  u v w / U  nu_t / nu at (2 H, H) and (5 H, H) behind the edge, first row of cells with forward friction behind 2 H");
    // sums over the second half: u, v, u u, v v, w w, u v, nu_t, f_d per place of the mid plane
    // (averaged over the span), friction per column
    let mut mean = vec![[0.0f64; 8]; nx * ny];
    let mut friction = vec![0.0f64; nx];
    let mut samples = 0usize;
    let mut back = Vec::new();
    for k in 1..=steps / every {
        sim.run(every);
        let mac = sim.macroscopic();
        let nut = sim.eddy_viscosity();
        let walls = sim.node_walls();
        let cf = |x: usize| (0..nz).map(|z| walls[bottom[z * nx + x] as usize].friction[0]).sum::<f64>();
        let reattached = (x_s + 2 * h..nx).find(|&x| (0..h / 2).all(|i| x + i >= nx || cf(x + i) > 0.0));
        let p = |d: usize| {
            let b = at(x_s + d * h, h, nz / 2);
            let m = &mac[b];
            format!("{:.4} {:.4} {:.4} {:.2}", m[1] / u_0, m[2] / u_0, m[3] / u_0, nut[b] / nu)
        };
        let r = reattached.map_or(f64::NAN, |x| (x as f64 + 0.5 - xf) / hf);
        let _ = writeln!(probe, "{} {} {} {r:.2}", sim.steps(), p(2), p(5));
        assert!(mac.iter().all(|m| m.iter().all(|v| v.is_finite())), "not finite at step {}", sim.steps());
        if k * every > steps / 2 {
            let fd = sim.shielding();
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let b = node[(z * ny + y) * nx + x];
                        if b == u32::MAX {
                            continue;
                        }
                        let (b, s) = (b as usize, &mut mean[y * nx + x]);
                        let [_, u, v, w] = mac[b];
                        for (q, a) in s.iter_mut().zip([u, v, u * u, v * v, w * w, u * v, nut[b], fd[b]]) {
                            *q += a;
                        }
                    }
                }
            }
            for (x, q) in friction.iter_mut().enumerate() {
                *q += cf(x);
            }
            back.push(r);
            samples += 1;
        }
        if (k * every) % passage < every {
            tee(
                &mut f,
                &format!(
                    "  passage {} of {times} ({} steps, {:.0} s): reattached at {r:.2} H, at (5 H, H): u v w / U, nu_t / nu = {}",
                    (k * every) / passage,
                    sim.steps(),
                    t.elapsed().as_secs_f64(),
                    p(5)
                ),
            );
        }
    }
    let n = (samples * nz) as f64;
    // the flow at the end, in the middle of the span, and the means
    let mac = sim.macroscopic();
    let mut g = out_file(&format!("{name}_field.txt"));
    let _ = writeln!(
        g,
        "# x y | at the end, mid plane: u v w / U, vorticity about z times H / U, nu_t / nu, nu~ / nu, f_d | means: u v uu vv ww uv (fluctuations / U^2), nu_t / nu, f_d"
    );
    for y in 0..ny {
        for x in 0..nx {
            let b = at(x, y, nz / 2);
            if b == u32::MAX as usize {
                continue;
            }
            let m = &mac[b];
            let gr = sim.gradient(b).u;
            let s = mean[y * nx + x].map(|v| v / n);
            let var = |a: f64, b: f64, c: f64| (a - b * c) / (u_0 * u_0);
            let _ = writeln!(
                g,
                "{x} {y} {:.4} {:.4} {:.4} {:.3} {:.2} {:.2} {:.3} {:.4} {:.4} {:.3e} {:.3e} {:.3e} {:.3e} {:.2} {:.3}",
                m[1] / u_0,
                m[2] / u_0,
                m[3] / u_0,
                (gr[0][1] - gr[1][0]) * hf / u_0,
                sim.eddy_viscosity()[b] / nu,
                sim.nu_tilde()[b] / nu,
                sim.shielding()[b],
                s[0] / u_0,
                s[1] / u_0,
                var(s[2], s[0], s[0]),
                var(s[3], s[1], s[1]),
                s[4] / (u_0 * u_0),
                var(s[5], s[0], s[1]),
                s[6] / nu,
                s[7]
            );
        }
    }
    let x_r = (x_s + 2 * h..nx - 1).find(|&x| friction[x] <= 0.0 && friction[x + 1] > 0.0);
    let (lo, hi) = back.iter().filter(|v| v.is_finite()).fold((f64::MAX, f64::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
    let line = |d: f64| {
        let x = (xf + d * hf) as usize;
        let peak = |k: usize| (0..2 * h).map(|y| { let s = mean[y * nx + x].map(|v| v / n); (s[k] - s[k - 2] * s[k - 2]).max(0.0).sqrt() / u_0 }).fold(0.0, f64::max);
        let nt = (0..2 * h).map(|y| mean[y * nx + x][6] / n / nu).fold(0.0, f64::max);
        format!("    {d:.0} H: largest rms of u {:.4} and v {:.4} of U, largest mean nu_t {nt:.1} nu", peak(2), peak(3))
    };
    tee(
        &mut f,
        &format!(
            "  means over {samples} samples: the friction turns forward at {:.2} H behind the edge (the same at single times: {lo:.2} to {hi:.2})",
            x_r.map_or(f64::NAN, |x| (x as f64 + 1.0 - xf) / hf)
        ),
    );
    for d in [1.0, 2.0, 4.0, 6.0, 10.0, 16.0] {
        tee(&mut f, &line(d));
    }
    tee(&mut f, &format!("  {} steps in {:.0} s", sim.steps(), t.elapsed().as_secs_f64()));
}
