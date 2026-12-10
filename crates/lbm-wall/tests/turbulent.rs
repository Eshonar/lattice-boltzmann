//! Turbulent flat plate at y+ of about 100 with the wall model, against the turbulent
//! skin-friction correlation of White, Cf = 0.455 / ln^2(0.06 Re_x), and against a
//! wall-resolved boundary-layer solution with the same eddy-viscosity model.
//!
//! The flow is two-dimensional and steady: the eddy viscosity is a mixing-length model
//! (`l = min(kappa d, 0.09 delta)`), a RANS stand-in that lets the wall model be checked at
//! the Reynolds number of the airfoil case without a three-dimensional LES. It tests the wall
//! function and the way the stress is applied, not a turbulence model.

mod common;

use common::{ColumnStress, out_file, plate_sim, tee};
use lbm_ref::Params;
use lbm_wall::{MixingLength, Spalding, WallRule};

const KAPPA: f64 = 0.41;

/// Accepted |Cf / White - 1| where the boundary layer is at least 10 cells thick. Set after
/// the first measurement (worst -0.062 with the wall inside the first cell row) as a guard;
/// the M6 acceptance value is the user's to decide. Thinner layers are reported only.
const TOL: f64 = 0.07;

/// Boundary-layer thickness estimate (one-seventh power law), used to cap the mixing length.
fn delta99(x: f64, u: f64, nu: f64) -> f64 {
    let x = x.max(1.0);
    (0.37 * x * (u * x / nu).powf(-0.2)).max(1.0)
}

/// Wall-resolved steady boundary layer with the mixing-length model and van Driest damping,
/// marched from the leading edge. Returns Cf at the requested distances.
fn reference_cf(u: f64, nu: f64, stations: &[f64]) -> Vec<f64> {
    reference(u, nu, stations).0
}

/// [`reference_cf`] and the profiles `u / U` at `y = 0.5, 1.5, ..., 11.5` at the stations.
fn reference(u: f64, nu: f64, stations: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    // stretched grid: first point at about y+ = 0.3 for u_tau = 0.05 u
    let y1 = 0.3 * nu / (0.05 * u);
    let mut y = vec![0.0, y1];
    while *y.last().unwrap() < 60.0 {
        let n = y.len();
        let dy = (y[n - 1] - y[n - 2]) * 1.04;
        y.push(y[n - 1] + dy);
    }
    let jn = y.len();
    let mut uu: Vec<f64> = y.iter().map(|&yy| u * (yy / 0.05).min(1.0)).collect();
    uu[0] = 0.0;
    let mut vv = vec![0.0; jn];
    let dx = 0.05;
    let mut x = 0.05;
    let mut out = Vec::new();
    let mut profiles = Vec::new();
    let mut next = 0;
    while next < stations.len() {
        // eddy viscosity from the current profile
        let tau_w = nu * uu[1] / y[1];
        let ut = tau_w.max(0.0).sqrt();
        let lmax = 0.09 * delta99(x, u, nu);
        let mut nut = vec![0.0; jn];
        for j in 1..jn - 1 {
            let dudy = (uu[j + 1] - uu[j - 1]) / (y[j + 1] - y[j - 1]);
            let yp = y[j] * ut / nu;
            let l = (KAPPA * y[j] * (1.0 - (-yp / 26.0).exp())).min(lmax);
            nut[j] = l * l * dudy.abs();
        }
        // implicit step in x (coefficients lagged), Thomas algorithm
        let mut a = vec![0.0; jn];
        let mut b = vec![1.0; jn];
        let mut c = vec![0.0; jn];
        let mut d = vec![0.0; jn];
        d[jn - 1] = u;
        for j in 1..jn - 1 {
            let nup = nu + 0.5 * (nut[j] + nut[j + 1]);
            let num = nu + 0.5 * (nut[j] + nut[j - 1]);
            let h = 0.5 * (y[j + 1] - y[j - 1]);
            let cp = nup / ((y[j + 1] - y[j]) * h);
            let cm = num / ((y[j] - y[j - 1]) * h);
            let conv = vv[j] / (y[j + 1] - y[j - 1]);
            let ui = uu[j].max(1e-6 * u);
            a[j] = -cm - conv;
            c[j] = -cp + conv;
            b[j] = ui / dx + cp + cm;
            d[j] = ui * uu[j] / dx;
        }
        for j in 1..jn {
            let m = a[j] / b[j - 1];
            b[j] -= m * c[j - 1];
            d[j] -= m * d[j - 1];
        }
        let mut un = vec![0.0; jn];
        un[jn - 1] = d[jn - 1] / b[jn - 1];
        for j in (0..jn - 1).rev() {
            un[j] = (d[j] - c[j] * un[j + 1]) / b[j];
        }
        un[0] = 0.0;
        for j in 1..jn {
            let dudx = 0.5 * ((un[j] - uu[j]) + (un[j - 1] - uu[j - 1])) / dx;
            vv[j] = vv[j - 1] - (y[j] - y[j - 1]) * dudx;
        }
        uu = un;
        x += dx;
        if x >= stations[next] {
            out.push(2.0 * nu * uu[1] / y[1] / (u * u));
            let prof = (0..12)
                .map(|k| {
                    let yy = k as f64 + 0.5;
                    let j = y.iter().position(|&v| v >= yy).unwrap_or(jn - 1).max(1);
                    let t = (yy - y[j - 1]) / (y[j] - y[j - 1]);
                    (uu[j - 1] + t * (uu[j] - uu[j - 1])) / u
                })
                .collect();
            profiles.push(prof);
            next += 1;
        }
    }
    (out, profiles)
}

fn white(re: f64) -> f64 {
    0.455 / (0.06 * re).ln().powi(2)
}

#[test]
#[ignore = "several minutes; writes runs/wall/turbulent_plate.txt"]
fn turbulent_plate_with_wall_model() {
    // LBM_WALL_LONG=1: a plate 2.5 times longer, whose boundary layer has the thickness in
    // cells of the RAE 2822 case at c/2048 (about 15 cells at the end)
    let long = std::env::var("LBM_WALL_LONG").is_ok();
    let (u, nu) = if long { (0.1, 2.0e-5) } else { (0.08, 1.6e-5) };
    let (nx, ny, x_le) = if long {
        (940usize, 48usize, 40.0)
    } else {
        (440usize, 40usize, 40.0)
    };
    let stations: Vec<f64> = if long {
        vec![100.0, 200.0, 350.0, 500.0, 650.0, 800.0]
    } else {
        vec![100.0, 150.0, 200.0, 250.0, 300.0, 350.0]
    };
    // The wall elements (spec 5.2, the default; output names with `_surfel`); LBM_NODE=1: the
    // node reflection of spec appendix A (the plain output names, as before 2026-12-08)
    let surfel = std::env::var("LBM_NODE").is_err();
    let mut f = out_file(match (long, surfel) {
        (true, false) => "turbulent_plate_long.txt",
        (false, false) => "turbulent_plate.txt",
        (true, true) => "turbulent_plate_long_surfel.txt",
        (false, true) => "turbulent_plate_surfel.txt",
    });
    let (reference, ref_prof) = reference(u, nu, &stations);
    for (k, xs) in [(0usize, stations[0]), (4, stations[4])] {
        let p: Vec<String> = ref_prof[k].iter().map(|v| format!("{v:.3}")).collect();
        tee(
            &mut f,
            &format!(
                "  wall-resolved reference u/U at y = 0.5, 1.5, ... at x - x_le = {xs}: {}",
                p.join(" ")
            ),
        );
    }
    tee(
        &mut f,
        &format!(
            "turbulent flat plate, U = {u}, nu = {nu} (Re per cell {:.0}), box {nx} x {ny}, leading edge x = {x_le}, mixing length min(0.41 d, 0.09 delta99)",
            u / nu
        ),
    );
    tee(
        &mut f,
        "wall model: Spalding (kappa 0.41, B 5.2), velocity sampled at the node or, below y = 0.75, at the next node out",
    );
    let walls_env = std::env::var("LBM_WALL_Y").ok();
    let ys: Vec<f64> = match &walls_env {
        Some(v) => v.split(',').filter_map(|t| t.parse().ok()).collect(),
        None => vec![0.0, 0.35, 0.7],
    };
    for y_wall in ys {
        let mut params = Params::<f64>::new(nu, 0.6);
        params.c_wale = 0.0;
        let rule = WallRule::WallModel {
            law: Spalding::default(),
            y_min: 0.75,
        };
        let mut sim = plate_sim(nx, ny, x_le, y_wall, u, params, rule);
        sim.set_wall_model_variant(if surfel {
            lbm_wall::WallModelVariant::SURFEL
        } else {
            lbm_wall::WallModelVariant::SPEC
        });
        sim.set_mixing_length(Some(MixingLength {
            kappa: KAPPA,
            distance: Box::new(move |p| {
                if p[0] >= x_le {
                    (p[1] - y_wall).max(0.0)
                } else {
                    1e9
                }
            }),
            l_max: Box::new(move |p| 0.09 * delta99(p[0] - x_le, u, nu)),
        }));
        let flow_through = (nx as f64 / u) as usize;
        let t = std::time::Instant::now();
        let mut finite = true;
        let parts = if long { 3 } else { 4 };
        for _ in 0..parts {
            sim.run(flow_through / 2);
            finite &= sim
                .macroscopic()
                .iter()
                .all(|m| m.iter().all(|v| v.is_finite()));
            if !finite {
                break;
            }
        }
        let mut acc = ColumnStress::new(nx);
        for _ in 0..500 {
            sim.step();
            acc.add(&sim);
        }
        let secs = t.elapsed().as_secs_f64();
        tee(
            &mut f,
            &format!(
                "  wall at y = {y_wall}: {} steps in {secs:.0} s, finite {finite}",
                sim.steps()
            ),
        );
        assert!(finite);
        let walls = sim.node_walls();
        let geo = sim.geometry();
        {
            let mac = sim.macroscopic();
            let nut = sim.eddy_viscosity();
            let mut g = out_file(&format!(
                "turbulent_profile{}{}_{y_wall}.txt",
                if long { "_long" } else { "" },
                if surfel { "_surfel" } else { "" }
            ));
            for xs in [100i64, 300, 650] {
                for (b, node) in geo.nodes.iter().enumerate() {
                    if node.cell[0] == x_le as i64 + xs && !node.ghost && node.cell[1] < 16 {
                        let _ = std::io::Write::write_all(
                            &mut g,
                            format!("{xs} {:.3} u/U {:.4} v/U {:+.4} drho {:+.2e} nu_t {:.3e} u_tau {:.4e}
", node.centroid[1] - y_wall, mac[b][1] / u, mac[b][2] / u, mac[b][0], nut[b], walls[b].u_tau).as_bytes(),
                        );
                    }
                }
            }
        }
        let mut worst_white = 0.0f64;
        let mut worst_ref = 0.0f64;
        for (k, &xs) in stations.iter().enumerate() {
            let x = (x_le + xs) as usize;
            let xd = x as f64 + 0.5 - x_le;
            let re = u * xd / nu;
            let cf = acc.tau(x) / (0.5 * u * u);
            // y+ of the wall-function input in this column
            let mut ypl = Vec::new();
            for (b, node) in geo.nodes.iter().enumerate() {
                if node.cell[0] == x as i64 && walls[b].u_tau > 0.0 {
                    ypl.push(format!(
                        "{:.0}(row {})",
                        walls[b].sample.1 * walls[b].u_tau / nu,
                        node.cell[1]
                    ));
                }
            }
            // boundary layer thickness in cells decides the tolerance: the wall model is
            // checked where the layer is at least 10 cells thick (RAE 2822 at c/2048: 15 to
            // 40); thinner layers are reported only
            let d99 = delta99(xd, u, nu);
            let tol = if d99 >= 10.0 { TOL } else { f64::INFINITY };
            let (w, r) = (white(re), reference[k]);
            if d99 >= 10.0 {
                worst_white = worst_white.max((cf / w - 1.0).abs());
                worst_ref = worst_ref.max((cf / r - 1.0).abs());
            }
            tee(
                &mut f,
                &format!(
                    "    x - x_le = {xd:6.1}  Re_x = {re:9.0}  delta99 ~ {d99:4.1} cells  Cf = {cf:.4e}  White {w:.4e} ({:+.3}, tolerance {tol})  wall-resolved reference {r:.4e} ({:+.3})  y+ of samples {}",
                    cf / w - 1.0,
                    cf / r - 1.0,
                    ypl.join(",")
                ),
            );
        }
        tee(
            &mut f,
            &format!(
                "    where delta99 >= 10 cells: largest |Cf / White - 1| = {worst_white:.3} (tolerance {TOL}), largest |Cf / reference - 1| = {worst_ref:.3}"
            ),
        );
        assert!(
            worst_white < TOL,
            "wall at y = {y_wall}: |Cf / White - 1| = {worst_white} where delta99 >= 10 cells"
        );
    }
}

#[test]
fn reference_boundary_layer_against_white() {
    // The wall-resolved reference itself: how far the mixing-length model is from the
    // correlation. This sets what the wall-modelled plate can be expected to match.
    let (u, nu) = (0.08, 1.6e-5);
    let stations = [100.0, 200.0, 350.0];
    let cf = reference_cf(u, nu, &stations);
    for (x, c) in stations.iter().zip(&cf) {
        let re = u * x / nu;
        println!(
            "reference BL: Re_x = {re:9.0}  Cf = {c:.4e}  White {:.4e}  ratio - 1 = {:+.3} (tolerance 0.10)",
            white(re),
            c / white(re) - 1.0
        );
        assert!((c / white(re) - 1.0).abs() < 0.10);
    }
}
