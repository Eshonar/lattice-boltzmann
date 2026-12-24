//! Turbulent flat plate under a rising pressure, with the wall model, once with the subgrid
//! model of the main runs (WALE, the wall node's eddy viscosity from the wall law) and once
//! with the mixing-length model of `turbulent.rs`, against a wall-resolved boundary-layer
//! solution with that mixing-length model; and with the Spalart-Allmaras model
//! (`docs/spec/turbulence.md`: without shielding, as DDES, blended with WALE) against a
//! wall-resolved solution with that model.
//!
//! The question (`docs/reports/rae2822_boundary_layer.md`): the boundary layers of the RAE 2822
//! run stop under the pressure rise of the rear half. Its layers are a few cells thick, the
//! grid resolves no turbulence in them and WALE is zero in a steady shear layer, so above the
//! wall node nothing carries the wall shear stress. Here the same plate is run with both
//! models: if the layer of the WALE run stops where the mixing-length run and the
//! wall-resolved solution stay attached, the missing eddy viscosity is the cause.
//!
//! The pressure gradient is a body force against the stream that grows linearly with x from
//! zero at the inflow, `a_x = -g (x - x0)` (`lbm_core::force::Force`): the top and the outlet
//! are pressure faces, so the stream follows `U_e^2 = U_m^2 - g (x - x0)^2`, and a boundary
//! layer cannot tell a body force from a pressure gradient. The Reynolds number per cell and
//! the lengths in cells are those of the airfoil at c/1024.

mod common;

use common::{ColumnStress, out_file, plate_sim, tee};
use lbm_core::force::Force;
use lbm_ref::Params;
use lbm_wall::{
    ColumnFluid, ColumnOptions, MenterSst, MixingLength, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallColumns, WallRule, sa, sst,
};
use std::io::Write;

const KAPPA: f64 = 0.41;
/// Share of its dynamic pressure that the stream has lost at the end of the compared plate.
const RISE: f64 = 0.40;

/// The stream outside the layer: `U_e(x)^2 = u_m^2 - g (x - x0)^2` (box coordinates).
#[derive(Clone, Copy, Debug)]
struct Stream {
    u_m: f64,
    x0: f64,
    g: f64,
}

impl Stream {
    fn speed(&self, x: f64) -> f64 {
        (self.u_m * self.u_m - self.g * (x - self.x0).powi(2))
            .max(1e-12)
            .sqrt()
    }
    fn accel(&self, x: f64) -> f64 {
        -self.g * (x - self.x0)
    }
    fn force(&self) -> Force {
        let mut f = Force::NONE;
        f.g[0][0] = -self.g;
        f.x0 = [self.x0, 0.0, 0.0];
        f
    }
}

/// What the wall-resolved solution holds at a distance from the leading edge.
#[derive(Clone, Debug, Default)]
struct RefStation {
    cf_local: f64,
    delta99: f64,
    delta_star: f64,
    theta: f64,
    /// `u / U_e` at `y = 0.5, 1.5, ...`.
    profile: Vec<f64>,
    /// `nu_t / nu` at `y = 0.5, 1.5, ...`, and its largest value.
    nut_profile: Vec<f64>,
    nut_max: f64,
}

/// The eddy viscosity of the wall-resolved solution.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RefModel {
    /// `l = min(kappa y D, 0.09 delta99)`, van Driest damping, `delta99` of the layer itself.
    Mixing,
    /// Spalart-Allmaras without `f_t2` (`lbm_wall::sa`), `nu~ = free nu` in the stream.
    Sa { free: f64 },
    /// k-omega SST (`lbm_wall::sst`) with `k` and `omega` of the stream at the leading edge.
    /// `sustain`: the sustaining terms hold these values; without them the stream decays.
    Sst { k: f64, omega: f64, sustain: bool },
}

/// Wall-resolved steady boundary layer with the eddy viscosity of `model` under the stream's
/// force, marched from the leading edge at `x_le`. Returns one station per cell of plate
/// (index = whole cells from the leading edge) up to `cells`, and the distance at which the
/// wall shear first vanished, if it did.
fn reference(
    s: &Stream,
    nu: f64,
    x_le: f64,
    cells: usize,
    model: RefModel,
) -> (Vec<RefStation>, Option<f64>) {
    let u0 = s.speed(x_le);
    let y1 = 0.3 * nu / (0.05 * u0);
    let mut y = vec![0.0, y1];
    // the transported variable has a front at the edge of the layer: rows of at most a fifth
    // of a cell through the layer for it
    let (dy_max, y_fine) = match model {
        RefModel::Mixing => (f64::INFINITY, 0.0),
        RefModel::Sa { .. } | RefModel::Sst { .. } => (0.2, 70.0),
    };
    // LBM_REF_ROWS = "first,growth,largest": the rows of the wall columns instead (first row in
    // wall units of u_tau = 0.04 U, growth of the spacing, largest spacing in cells), to see
    // what their coarser rows do to a model
    let rows: Option<Vec<f64>> = std::env::var("LBM_REF_ROWS").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect());
    if let Some(r) = &rows {
        y[1] = r[0] * nu / (0.04 * u0);
    }
    while *y.last().unwrap() < 140.0 {
        let n = y.len();
        let mut dy = (y[n - 1] - y[n - 2]) * 1.04;
        if y[n - 1] < y_fine {
            dy = dy.min(dy_max);
        }
        if let Some(r) = &rows {
            dy = ((y[n - 1] - y[n - 2]) * r[1]).min(r[2]);
        }
        y.push(y[n - 1] + dy);
    }
    let jn = y.len();
    let mut nt = match model {
        RefModel::Mixing | RefModel::Sst { .. } => vec![0.0; jn],
        RefModel::Sa { free } => {
            let mut v = vec![free * nu; jn];
            v[0] = 0.0;
            v
        }
    };
    // k and omega of the SST model: the stream's values, at the wall k = 0 and Menter's omega
    let (mut kk, mut ww) = match model {
        RefModel::Sst { k, omega, .. } => {
            let (mut a, mut b) = (vec![k; jn], vec![omega; jn]);
            a[0] = 0.0;
            b[0] = sst::wall_omega(nu, y[1]);
            (a, b)
        }
        _ => (Vec::new(), Vec::new()),
    };
    let ambient = match model {
        RefModel::Sst { k, omega, sustain: true } => sst::Ambient { k, omega, cd_min: 1.0e-30 },
        _ => sst::Ambient { k: 0.0, omega: 0.0, cd_min: 1.0e-30 },
    };
    // the eddy viscosity of the SST model in every row from `k`, `omega` and the velocity, with
    // the blending functions and the cross diffusion of the row
    let sst_rows = |u: &[f64], k: &[f64], w: &[f64]| {
        let (mut t, mut f1, mut cross) = (vec![0.0; jn], vec![1.0; jn], vec![0.0; jn]);
        for j in 1..jn - 1 {
            let h2 = y[j + 1] - y[j - 1];
            let shear = ((u[j + 1] - u[j - 1]) / h2).abs();
            let gkgw = (k[j + 1] - k[j - 1]) * (w[j + 1] - w[j - 1]) / (h2 * h2);
            let b = sst::blend(nu, k[j], w[j], y[j], gkgw, ambient.cd_min);
            t[j] = sst::eddy_viscosity(k[j], w[j], shear * b.f2);
            f1[j] = b.f1;
            cross[j] = (1.0 - b.f1) * b.cross;
        }
        t[jn - 1] = k[jn - 1] / w[jn - 1];
        f1[jn - 1] = f1[jn - 2];
        (t, f1, cross)
    };
    let mut uu: Vec<f64> = y.iter().map(|&yy| u0 * (yy / 0.05).min(1.0)).collect();
    uu[0] = 0.0;
    let mut vv = vec![0.0; jn];
    let dx = 0.05;
    let mut x = 0.05;
    let mut out = vec![RefStation::default(); cells + 1];
    let mut next = 1usize;
    let mut separated = None;
    let at = |uu: &[f64], yy: f64| {
        let j = y.iter().position(|&v| v >= yy).unwrap_or(jn - 1).max(1);
        let t = (yy - y[j - 1]) / (y[j] - y[j - 1]);
        uu[j - 1] + t * (uu[j] - uu[j - 1])
    };
    while next <= cells {
        let ue = s.speed(x_le + x);
        // thickness of the layer as it is
        let mut d99 = y[jn - 1];
        for j in 1..jn {
            if uu[j] >= 0.99 * ue {
                let t = (0.99 * ue - uu[j - 1]) / (uu[j] - uu[j - 1]).max(1e-300);
                d99 = y[j - 1] + t.clamp(0.0, 1.0) * (y[j] - y[j - 1]);
                break;
            }
        }
        let tau_w = nu * uu[1] / y[1];
        if tau_w <= 0.0 && separated.is_none() {
            separated = Some(x);
        }
        let ut = tau_w.max(0.0).sqrt();
        let lmax = 0.09 * d99.max(1.0);
        let mut nut = vec![0.0; jn];
        for j in 1..jn - 1 {
            nut[j] = match model {
                RefModel::Mixing => {
                    let dudy = (uu[j + 1] - uu[j - 1]) / (y[j + 1] - y[j - 1]);
                    let yp = y[j] * ut / nu;
                    let l = (KAPPA * y[j] * (1.0 - (-yp / 26.0).exp())).min(lmax);
                    l * l * dudy.abs()
                }
                RefModel::Sa { .. } => sa::eddy_viscosity(nt[j], nu),
                RefModel::Sst { .. } => 0.0,
            };
        }
        if let RefModel::Sst { .. } = model {
            nut = sst_rows(&uu, &kk, &ww).0;
        }
        let acc = s.accel(x_le + x + 0.5 * dx);
        let ue_new = s.speed(x_le + x + dx);
        let mut a = vec![0.0; jn];
        let mut b = vec![1.0; jn];
        let mut c = vec![0.0; jn];
        let mut d = vec![0.0; jn];
        d[jn - 1] = ue_new;
        for j in 1..jn - 1 {
            let nup = nu + 0.5 * (nut[j] + nut[j + 1]);
            let num = nu + 0.5 * (nut[j] + nut[j - 1]);
            let h = 0.5 * (y[j + 1] - y[j - 1]);
            let cp = nup / ((y[j + 1] - y[j]) * h);
            let cm = num / ((y[j] - y[j - 1]) * h);
            let conv = vv[j] / (y[j + 1] - y[j - 1]);
            let ui = uu[j].max(1e-6 * u0);
            a[j] = -cm - conv;
            c[j] = -cp + conv;
            b[j] = ui / dx + cp + cm;
            d[j] = ui * uu[j] / dx + acc;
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
        if let RefModel::Sa { free } = model {
            // the transported variable with the new velocity: implicit along x, the
            // diffusion in the form of `docs/spec/turbulence.md` 5.2. Next to the wall the
            // sources balance among themselves (both go as (nu~ / y)^2) and the marching term
            // is nothing, so the sweeps are a Newton step for the destruction and are damped:
            // with the destruction rate of the last sweep alone they jump between two states.
            let sweeps: usize = std::env::var("LBM_REF_SWEEPS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8);
            let mut lag = nt.clone();
            let mut sol = vec![0.0; jn];
            for _ in 0..sweeps {
                d[0] = 0.0;
                b[0] = 1.0;
                c[0] = 0.0;
                a[jn - 1] = 0.0;
                b[jn - 1] = 1.0;
                d[jn - 1] = free * nu;
                for j in 1..jn - 1 {
                    let (dym, dyp) = (y[j] - y[j - 1], y[j + 1] - y[j]);
                    let h = 0.5 * (y[j + 1] - y[j - 1]);
                    let k0 = nu + lag[j];
                    let kp = nu + 0.5 * (lag[j] + lag[j + 1]);
                    let km = nu + 0.5 * (lag[j] + lag[j - 1]);
                    let cp = ((1.0 + sa::C_B2) * kp - sa::C_B2 * k0) / (dyp * h * sa::SIGMA);
                    let cm = ((1.0 + sa::C_B2) * km - sa::C_B2 * k0) / (dym * h * sa::SIGMA);
                    let conv = vv[j] / (y[j + 1] - y[j - 1]);
                    let ui = un[j].max(1e-6 * u0);
                    let omega = ((un[j + 1] - un[j - 1]) / (y[j + 1] - y[j - 1])).abs();
                    let s = sa::wall_vorticity(lag[j], y[j]);
                    let st = sa::s_tilde(omega, s, lag[j] / nu);
                    let fw = sa::f_w(s, st);
                    // destruction k x^2 about the last sweep: 2 k lag x - k lag^2
                    let k = sa::c_w1() * fw / (y[j] * y[j]);
                    a[j] = -cm - conv;
                    c[j] = -cp + conv;
                    b[j] = ui / dx + cp + cm + 2.0 * k * lag[j];
                    d[j] = ui * nt[j] / dx + sa::C_B1 * st * lag[j] + k * lag[j] * lag[j];
                }
                for j in 1..jn {
                    let m = a[j] / b[j - 1];
                    b[j] -= m * c[j - 1];
                    d[j] -= m * d[j - 1];
                }
                sol[jn - 1] = d[jn - 1] / b[jn - 1];
                for j in (0..jn - 1).rev() {
                    sol[j] = ((d[j] - c[j] * sol[j + 1]) / b[j]).max(0.0);
                }
                for j in 0..jn {
                    lag[j] = 0.5 * (lag[j] + sol[j]);
                }
            }
            nt = lag;
        }
        if let RefModel::Sst { .. } = model {
            // k and omega with the new velocity: implicit along x and across the layer, the
            // sources of the model (`docs/spec/turbulence.md` 14.3) about the last sweep. The
            // destruction of omega is a Newton step, and the sweeps are damped as above.
            let sweeps: usize = std::env::var("LBM_REF_SWEEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
            let (mut lk, mut lw) = (kk.clone(), ww.clone());
            let (mut sk, mut sw) = (vec![0.0; jn], vec![0.0; jn]);
            let top = jn - 1;
            for _ in 0..sweeps {
                let (t, f1, cross) = sst_rows(&un, &lk, &lw);
                // the stream above the layer: nothing but the decay and the sustaining terms
                let rate = ue_new / dx;
                let k_top = (rate * kk[top] + sst::BETA_STAR * ambient.omega * ambient.k) / (rate + sst::BETA_STAR * lw[top]);
                let b2 = sst::BETA_2;
                let w_top = (rate * ww[top] + b2 * lw[top] * lw[top] + b2 * ambient.omega * ambient.omega)
                    / (rate + 2.0 * b2 * lw[top]);
                for (omega_eq, sol) in [(false, &mut sk), (true, &mut sw)] {
                    let old = if omega_eq { &ww } else { &kk };
                    d[0] = old[0];
                    b[0] = 1.0;
                    c[0] = 0.0;
                    a[top] = 0.0;
                    b[top] = 1.0;
                    d[top] = if omega_eq { w_top } else { k_top };
                    for j in 1..top {
                        let (dym, dyp) = (y[j] - y[j - 1], y[j + 1] - y[j]);
                        let h = 0.5 * (y[j + 1] - y[j - 1]);
                        let sigma = |r: usize| {
                            if omega_eq {
                                sst::SIGMA_W2 + f1[r] * (sst::SIGMA_W1 - sst::SIGMA_W2)
                            } else {
                                sst::SIGMA_K2 + f1[r] * (sst::SIGMA_K1 - sst::SIGMA_K2)
                            }
                        };
                        let cp = (nu + 0.5 * (sigma(j) * t[j] + sigma(j + 1) * t[j + 1])) / (dyp * h);
                        let cm = (nu + 0.5 * (sigma(j) * t[j] + sigma(j - 1) * t[j - 1])) / (dym * h);
                        let conv = vv[j] / (y[j + 1] - y[j - 1]);
                        let ui = un[j].max(1e-6 * u0);
                        let shear = ((un[j + 1] - un[j - 1]) / (y[j + 1] - y[j - 1])).abs();
                        let s2 = shear * shear;
                        let limit = sst::P_LIMIT * sst::BETA_STAR * lw[j];
                        a[j] = -cm - conv;
                        c[j] = -cp + conv;
                        b[j] = ui / dx + cp + cm;
                        d[j] = ui * old[j] / dx;
                        if omega_eq {
                            let beta = sst::BETA_2 + f1[j] * (sst::BETA_1 - sst::BETA_2);
                            let gamma = sst::GAMMA_2 + f1[j] * (sst::GAMMA_1 - sst::GAMMA_2);
                            // k / nu_t = max(omega, S F2 / a1), which has a value where k = 0
                            let r = if t[j] > 0.0 { lk[j] / t[j] } else { lw[j] };
                            b[j] += 2.0 * beta * lw[j];
                            d[j] += gamma * s2.min(limit * r) + beta * lw[j] * lw[j] + beta * ambient.omega * ambient.omega;
                            if cross[j] > 0.0 {
                                d[j] += cross[j];
                            } else {
                                b[j] -= cross[j] / lw[j];
                            }
                        } else {
                            b[j] += sst::BETA_STAR * lw[j];
                            d[j] += (t[j] * s2).min(limit * lk[j]) + sst::BETA_STAR * ambient.omega * ambient.k;
                        }
                    }
                    // LBM_REF_SUBLAYER = r: the rows below y+ = r (with u_tau = 0.04 U) hold the
                    // solution of the viscous sublayer, omega = 6 nu / (beta_1 y^2)
                    if let (true, Some(r)) = (omega_eq, std::env::var("LBM_REF_SUBLAYER").ok().and_then(|v| v.parse::<f64>().ok())) {
                        for j in 1..top {
                            if y[j] < r * nu / (0.04 * u0) {
                                (a[j], b[j], c[j]) = (0.0, 1.0, 0.0);
                                d[j] = 6.0 * nu / (sst::BETA_1 * y[j] * y[j]);
                            }
                        }
                    }
                    for j in 1..jn {
                        let m = a[j] / b[j - 1];
                        b[j] -= m * c[j - 1];
                        d[j] -= m * d[j - 1];
                    }
                    sol[top] = d[top] / b[top];
                    for j in (0..top).rev() {
                        sol[j] = ((d[j] - c[j] * sol[j + 1]) / b[j]).max(0.0);
                    }
                }
                for j in 0..jn {
                    lk[j] = 0.5 * (lk[j] + sk[j]);
                    lw[j] = 0.5 * (lw[j] + sw[j]);
                }
            }
            kk = lk;
            ww = lw;
            nut = sst_rows(&un, &kk, &ww).0;
        }
        uu = un;
        x += dx;
        if x >= next as f64 {
            let ue = s.speed(x_le + x);
            let (mut ds, mut th) = (0.0, 0.0);
            for j in 1..jn {
                if y[j] > d99.max(1.0) * 1.5 {
                    break;
                }
                let f0 = (uu[j - 1] / ue).min(1.0);
                let f1 = (uu[j] / ue).min(1.0);
                let dy = y[j] - y[j - 1];
                ds += 0.5 * ((1.0 - f0) + (1.0 - f1)) * dy;
                th += 0.5 * (f0 * (1.0 - f0) + f1 * (1.0 - f1)) * dy;
            }
            if std::env::var("LBM_REF_DEBUG").is_ok() && next == 970 {
                let ut = (nu * uu[1] / y[1]).sqrt();
                for j in (1..jn).step_by(6) {
                    let yp = y[j] * ut / nu;
                    if yp > 400.0 {
                        break;
                    }
                    let dudy = (uu[j + 1] - uu[j - 1]) / (y[j + 1] - y[j - 1]);
                    let s = sa::wall_vorticity(nt[j], y[j]);
                    let st = sa::s_tilde(dudy.abs(), s, nt[j] / nu);
                    let fw = sa::f_w(s, st);
                    let sc = ut.powi(4) / nu;
                    let prod = sa::C_B1 * st * nt[j] / sc;
                    let dest = sa::c_w1() * fw * (nt[j] / y[j]).powi(2) / sc;
                    let (dym, dyp) = (y[j] - y[j - 1], y[j + 1] - y[j]);
                    let h = 0.5 * (y[j + 1] - y[j - 1]);
                    let kp = nu + 0.5 * (nt[j] + nt[j + 1]);
                    let km = nu + 0.5 * (nt[j] + nt[j - 1]);
                    let k0 = nu + nt[j];
                    let diff = (((1.0 + sa::C_B2) * kp - sa::C_B2 * k0) * (nt[j + 1] - nt[j])
                        / dyp
                        - ((1.0 + sa::C_B2) * km - sa::C_B2 * k0) * (nt[j] - nt[j - 1]) / dym)
                        / (h * sa::SIGMA)
                        / sc;
                    println!(
                        "DEBUG {model:?} y+ {yp:8.3} u+ {:7.3} nt/(k ut y) {:.4} nut/nu {:8.3} (1+nut/nu) du+/dy+ {:.4} S~+ {:.4} fw {:.3} P {prod:.4} D {dest:.4} diff {diff:.4} sum {:.4}",
                        uu[j] / ut,
                        nt[j] / (KAPPA * ut * y[j]),
                        nut[j] / nu,
                        (1.0 + nut[j] / nu) * dudy * nu / (ut * ut),
                        st * nu / (ut * ut),
                        fw,
                        prod - dest + diff
                    );
                }
            }
            out[next] = RefStation {
                cf_local: 2.0 * nu * uu[1] / y[1] / (ue * ue),
                delta99: d99,
                delta_star: ds,
                theta: th,
                profile: (0..40).map(|k| at(&uu, k as f64 + 0.5) / ue).collect(),
                nut_profile: (0..40).map(|k| at(&nut, k as f64 + 0.5) / nu).collect(),
                nut_max: nut.iter().fold(0.0f64, |m, &v| m.max(v)) / nu,
            };
            next += 1;
        }
    }
    out[0] = out[1].clone();
    (out, separated)
}

/// The case: speeds and lengths in lattice units.
struct Case {
    stream: Stream,
    nu: f64,
    nx: usize,
    ny: usize,
    x_le: f64,
    /// Cells of plate that are compared (the rest, to the outlet, is the outlet's).
    measured: usize,
}

/// The blend factor that gives this plate, node by node, the finite-difference stress of a
/// compressible boundary layer whose edge is at Mach `mach` and temperature ratio `theta`
/// (`docs/spec/turbulence.md` 8.3). The stress is `-rho c d3u/dy3` with
/// `c = (theta / 6) (1/4 - sigma / (2 (1 + sigma)))`, and against the turbulent stress it
/// counts as `c / U`: the node at the fraction `u / u_m` of the stream has the Mach number
/// and the temperature of an adiabatic layer there, the blend factor of the schedule
/// (`compressible.md` 5.2) and with it `c`, which is brought to the speed of this plate.
fn mirror_blend(u_m: f64, mach: f64, theta: f64) -> lbm_wall::SpeedBlend {
    let schedule = lbm_comp::params::SigmaSchedule::DEFAULT;
    let u_ref = mach * (1.4 * theta / 3.0f64).sqrt();
    Box::new(move |speed: f64| {
        let f = (speed / u_m).min(1.0);
        // adiabatic wall, recovery factor 0.89
        let th = theta * (1.0 + 0.89 * 0.2 * mach * mach * (1.0 - f * f));
        let m = mach * f * (theta / th).sqrt();
        let sig = schedule.at(m);
        let c = th / 6.0 * (0.25 - sig / (2.0 * (1.0 + sig)));
        let q = 0.25 - 6.0 * c * u_m / u_ref;
        (2.0 * q / (1.0 - 2.0 * q)).clamp(0.0, 1.0)
    })
}

fn case() -> Case {
    // Re per cell 5000. The force is zero at the inflow and grows with x, so the stream
    // enters uniform, as the inflow face gives it, and everything that leaves the box above
    // leaves through the top face: no fluid enters there, whose total pressure the face
    // would not set. (With the force's zero inside the box, fluid entered through the top
    // of the front part and the stream below it came 6 % slow.) The stream has lost `rise`
    // of its dynamic pressure 900 cells behind the leading edge (Re_x about 4e6).
    let u_m = 0.1;
    let rise: f64 = std::env::var("LBM_ADVERSE_RISE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(RISE);
    let (x_le, measured) = (40.0, 900usize);
    let end = x_le + measured as f64;
    Case {
        stream: Stream {
            u_m,
            x0: 0.0,
            g: rise * u_m * u_m / (end * end),
        },
        nu: 2.0e-5,
        nx: 1060,
        ny: 96,
        x_le,
        measured,
    }
}

#[test]
fn the_reference_layer_stays_attached() {
    // The wall-resolved solution alone: under this pressure rise a layer with the
    // mixing-length model keeps a wall shear above a fifth of its largest value over the
    // compared part of the plate, and its wall shear does not vanish inside the box. Without
    // that the comparison below would say nothing.
    let c = case();
    let cells = c.nx - c.x_le as usize - 10;
    let (r, separated) = reference(&c.stream, c.nu, c.x_le, cells, RefModel::Mixing);
    println!("x - x_le   U_e/U_m   Cp     Cf local   delta99  delta*  theta   H     u(0.5)/U_e");
    for x in (50..=cells).step_by(50) {
        let ue = c.stream.speed(c.x_le + x as f64);
        let s = &r[x];
        println!(
            "{x:7}   {:.4}   {:+.3}   {:.5}   {:6.2}  {:6.2}  {:5.2}  {:.2}   {:.3}",
            ue / c.stream.u_m,
            1.0 - (ue / c.stream.u_m).powi(2),
            s.cf_local,
            s.delta99,
            s.delta_star,
            s.theta,
            s.delta_star / s.theta,
            s.profile[0]
        );
    }
    println!("wall shear vanished at x - x_le = {separated:?}");
    assert!(separated.is_none());
    let top = (100..=c.measured)
        .map(|x| r[x].cf_local)
        .fold(0.0, f64::max);
    let last = r[c.measured].cf_local;
    assert!(last > 0.2 * top, "Cf at the end {last} of {top}");
}

#[test]
fn the_sa_reference_matches_the_public_flat_plate() {
    // The wall-resolved solution with the Spalart-Allmaras model on the plate without a
    // pressure gradient, against the verification case of the NASA Turbulence Modeling
    // Resource (2D zero pressure gradient flat plate, SA, Mach 0.2, Re 5e6 per unit length;
    // finest grid of CFL3D, `cf_plate.dat` and `find_peak_mut.dat`, read 2026-12-14). Here
    // the Reynolds number per cell is 5000, so x = 1 there is 1000 cells.
    let s = Stream {
        u_m: 0.1,
        x0: 0.0,
        g: 0.0,
    };
    let nu = 2.0e-5;
    let (r, separated) = reference(&s, nu, 40.0, 1000, RefModel::Sa { free: 3.0 });
    assert!(separated.is_none());
    println!("x - x_le   Cf local   (TMR)      delta99  delta*  theta   H     nu_t/nu max");
    let tmr_cf = [
        (0.105700091, 3.76388221e-3),
        (0.257120997, 3.29012237e-3),
        (0.529825449, 2.95289466e-3),
        (0.868228912, 2.74867285e-3),
        (0.970084071, 2.70562153e-3),
    ];
    let mut worst = 0.0f64;
    for (x, cf) in tmr_cf {
        let k = (x * 1000.0f64).round() as usize;
        let st = &r[k];
        println!(
            "{k:7}   {:.6}   {cf:.6}   {:6.2}  {:6.3}  {:5.3}  {:.3}   {:.1}",
            st.cf_local,
            st.delta99,
            st.delta_star,
            st.theta,
            st.delta_star / st.theta,
            st.nut_max
        );
        if x > 0.2 {
            worst = worst.max((st.cf_local / cf - 1.0).abs());
        }
    }
    // the profile in wall units at half a cell and a cell and a half, against the log law
    for model in [RefModel::Sa { free: 3.0 }, RefModel::Mixing] {
        let (q, _) = reference(&s, nu, 40.0, 1000, model);
        for k in [257usize, 530, 970] {
            let st = &q[k];
            let ut = (0.5 * st.cf_local).sqrt() * s.u_m;
            let line: Vec<String> = [0usize, 1, 3]
                .iter()
                .map(|&j| {
                    let yp = (j as f64 + 0.5) * ut / nu;
                    let up = st.profile[j] * s.u_m / ut;
                    format!(
                        "y+ {yp:.0}: u+ {up:.3} (log law B = {:.2}), nu_t/(kappa u_tau y) {:.3}",
                        up - yp.ln() / KAPPA,
                        st.nut_profile[j] * nu / (KAPPA * ut * (j as f64 + 0.5))
                    )
                })
                .collect();
            println!("{model:?} {k}: Cf {:.6}  {}", st.cf_local, line.join("; "));
        }
    }
    // largest eddy viscosity of the profile over the molecular one
    let tmr_peak = [(0.51949, 124.35), (0.98547, 211.02)];
    for (x, peak) in tmr_peak {
        let k = (x * 1000.0f64).round() as usize;
        println!("{k:7}   nu_t/nu max {:.1} (TMR {peak})", r[k].nut_max);
        assert!(
            (r[k].nut_max / peak - 1.0).abs() < 0.03,
            "{} {peak}",
            r[k].nut_max
        );
    }
    println!("largest |Cf / TMR - 1| behind Re_x = 1e6: {worst:.4}");
    assert!(worst < 0.01, "{worst}");
}

/// The stream of the public SST plate at the leading edge: `k = 1.125 U^2 / Re_L` and
/// `omega = 125 U / L` at the inflow face a third of `L` ahead of the plate, decayed over that
/// third as the model without sustaining terms decays in a uniform stream.
fn public_sst_stream(u: f64, l: f64, re_l: f64) -> (f64, f64) {
    let (k0, w0) = (1.125 * u * u / re_l, 125.0 * u / l);
    let w = w0 / (1.0 + sst::BETA_2 * w0 * (l / 3.0) / u);
    (k0 * (w / w0).powf(sst::BETA_STAR / sst::BETA_2), w)
}

#[test]
fn the_sst_reference_matches_the_public_flat_plate() {
    // The wall-resolved solution with the k-omega SST model on the plate without a pressure
    // gradient, against the verification case of the NASA Turbulence Modeling Resource (2D
    // zero pressure gradient flat plate, Mach 0.2, Re 5e6 per unit length; finest grid
    // 545 x 385 of CFL3D, `cf_plate_sstv.dat` and `find_peak_mut_sstv.dat`, read 2026-12-22).
    // Those results are of the version SST-Vm: the production from the vorticity, the constants
    // of 1994. In a thin layer the vorticity is the strain rate, and the constants of 2003
    // differ in the production of omega by 0.4 % (5/9 for 0.5532). Here the Reynolds number per
    // cell is 5000, so x = 1 there is 1000 cells.
    let s = Stream { u_m: 0.1, x0: 0.0, g: 0.0 };
    let nu = 2.0e-5;
    let (k, omega) = public_sst_stream(s.u_m, 1000.0, 5.0e6);
    println!("stream at the leading edge: k / U^2 {:.3e}, omega L / U {:.2}, nu_t / nu {:.5}", k / 0.01, omega * 1.0e4, k / omega / nu);
    let (r, separated) = reference(&s, nu, 40.0, 1000, RefModel::Sst { k, omega, sustain: false });
    assert!(separated.is_none());
    println!("x - x_le   Cf local   (TMR)      delta99  delta*  theta   H     nu_t/nu max");
    let tmr_cf = [
        (0.105700091, 3.792765085e-3),
        (0.257120997, 3.284734674e-3),
        (0.529825449, 2.939776983e-3),
        (0.868228912, 2.734008478e-3),
        (0.970084071, 2.690853551e-3),
    ];
    let mut worst = 0.0f64;
    for (x, cf) in tmr_cf {
        let k = (x * 1000.0f64).round() as usize;
        let st = &r[k];
        println!(
            "{k:7}   {:.6}   {cf:.6}   {:6.2}  {:6.3}  {:5.3}  {:.3}   {:.1}",
            st.cf_local,
            st.delta99,
            st.delta_star,
            st.theta,
            st.delta_star / st.theta,
            st.nut_max
        );
        if x > 0.2 {
            worst = worst.max((st.cf_local / cf - 1.0).abs());
        }
    }
    // the profile in wall units at half a cell and a cell and a half, against the log law
    for k in [257usize, 530, 970] {
        let st = &r[k];
        let ut = (0.5 * st.cf_local).sqrt() * s.u_m;
        let line: Vec<String> = [0usize, 1, 3]
            .iter()
            .map(|&j| {
                let yp = (j as f64 + 0.5) * ut / nu;
                let up = st.profile[j] * s.u_m / ut;
                format!(
                    "y+ {yp:.0}: u+ {up:.3} (log law B = {:.2}), nu_t/(kappa u_tau y) {:.3}",
                    up - yp.ln() / KAPPA,
                    st.nut_profile[j] * nu / (KAPPA * ut * (j as f64 + 0.5))
                )
            })
            .collect();
        println!("SST {k}: Cf {:.6}  {}", st.cf_local, line.join("; "));
    }
    // largest eddy viscosity of the profile over the molecular one
    let tmr_peak = [(0.51949, 131.09), (0.98547, 224.33)];
    for (x, peak) in tmr_peak {
        let k = (x * 1000.0f64).round() as usize;
        println!("{k:7}   nu_t/nu max {:.1} (TMR {peak})", r[k].nut_max);
        assert!((r[k].nut_max / peak - 1.0).abs() < 0.03, "{} {peak}", r[k].nut_max);
    }
    println!("largest |Cf / TMR - 1| behind Re_x = 1e6: {worst:.4}");
    assert!(worst < 0.01, "{worst}");
    // with the sustaining terms and the stream values of the spec (k = 1e-6 U^2,
    // omega = 5 U / L): the same layer
    let amb = sst::Ambient::of_stream(s.u_m, 1000.0, 1.0e-30);
    let (q, _) = reference(&s, nu, 40.0, 1000, RefModel::Sst { k: amb.k, omega: amb.omega, sustain: true });
    for k in [257usize, 530, 970] {
        println!("sustained stream {k}: Cf {:.6} against {:.6}, nu_t/nu max {:.1} against {:.1}", q[k].cf_local, r[k].cf_local, q[k].nut_max, r[k].nut_max);
        assert!((q[k].cf_local / r[k].cf_local - 1.0).abs() < 0.01);
    }
}

#[test]
#[ignore = "half an hour; LBM_ADVERSE=wale|mixing|sa|sa-ddes|sa-blend|sa-aligned|sst|sst-ddes (LBM_ADVERSE_SHIELD: its strength), LBM_ADVERSE_COLUMNS=1 for the wall columns; writes runs/wall/adverse_<model>.txt"]
fn plate_under_a_pressure_gradient() {
    let model = std::env::var("LBM_ADVERSE").unwrap_or_else(|_| "wale".into());
    let sa_outer = match model.as_str() {
        "wale" | "mixing" | "sst" | "sst-ddes" => None,
        "sa" => Some(SaOuter::Rans),
        "sa-ddes" => Some(SaOuter::Ddes),
        "sa-blend" => Some(SaOuter::BlendWale),
        "sa-aligned" => Some(SaOuter::DdesAligned),
        _ => panic!("LBM_ADVERSE=wale|mixing|sa|sa-ddes|sa-blend|sa-aligned|sst|sst-ddes"),
    };
    // the k-omega SST model (`docs/spec/turbulence.md` 14), as DDES with the strength of the
    // kernels' shielding or LBM_ADVERSE_SHIELD (14.7); the wall columns
    // (`docs/spec/wall_column.md`) with the rows of a run
    let sst_on = model == "sst" || model == "sst-ddes";
    let shield_given: Option<f64> = std::env::var("LBM_ADVERSE_SHIELD").ok().map(|v| v.parse().expect("LBM_ADVERSE_SHIELD"));
    let sst_shield = (model == "sst-ddes").then(|| shield_given.unwrap_or(sst::C_SHIELD_ALIGNED));
    let columns = std::env::var("LBM_ADVERSE_COLUMNS").is_ok_and(|v| v == "1");
    assert!(!columns || sst_on || sa_outer.is_some(), "the wall columns need a turbulence model");
    let parts: usize = std::env::var("LBM_ADVERSE_PARTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let y_wall: f64 = std::env::var("LBM_WALL_Y")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let c = case();
    let (s, nu, nx, ny, x_le) = (c.stream, c.nu, c.nx, c.ny, c.x_le);
    let cells = nx - x_le as usize - 10;
    // the wall-resolved solution with the model of the run (the mixing length for WALE)
    // the stream of the k-omega SST model: the values of the spec for the compared plate
    let ambient = sst::Ambient::of_stream(s.u_m, c.measured as f64, 1.0e-10 * (s.u_m / c.measured as f64).powi(2));
    let ref_model = if sa_outer.is_some() {
        RefModel::Sa { free: 3.0 }
    } else if sst_on {
        RefModel::Sst { k: ambient.k, omega: ambient.omega, sustain: true }
    } else {
        RefModel::Mixing
    };
    let (refs, separated) = reference(&s, nu, x_le, cells, ref_model);
    let end = x_le + c.measured as f64;
    let rise = s.g * end * end / (s.u_m * s.u_m);
    let mut tag = if (rise - RISE).abs() < 1e-9 {
        String::new()
    } else {
        format!("_rise{rise:.2}")
    };
    // the blend factor of the kinetic and the finite-difference stress (collision.md 4.3):
    // the compressible collision lowers it with the Mach number (compressible.md 5.2)
    let sigma: Option<f64> = std::env::var("LBM_ADVERSE_SIGMA")
        .ok()
        .and_then(|v| v.parse().ok());
    if let Some(v) = sigma {
        tag.push_str(&format!("_sigma{v:.2}"));
    }
    // "M,theta": every node collides with the blend factor that gives, at the speed of this
    // plate, the finite-difference stress a compressible run has in a layer whose edge is
    // at Mach M and temperature ratio theta (`docs/spec/turbulence.md` 8.3)
    let mirror: Option<(f64, f64)> = std::env::var("LBM_ADVERSE_MIRROR").ok().map(|v| {
        let p: Vec<f64> = v
            .split(',')
            .map(|t| t.trim().parse().expect("M,theta"))
            .collect();
        (p[0], p[1])
    });
    if let Some((m, _)) = mirror {
        tag.push_str(&format!("_mirror{m:.2}"));
    }
    if let (Some(v), Some(_)) = (shield_given, sst_shield) {
        tag.push_str(&format!("_shield{v:.0}"));
    }
    if columns {
        tag.push_str("_wallcolumns");
    }
    // a name of the run's own, for runs that are compared with each other
    if let Ok(v) = std::env::var("LBM_ADVERSE_NAME") {
        tag.push_str(&format!("_{v}"));
    }
    let mut f = out_file(&format!("adverse_{model}{tag}.txt"));
    tee(
        &mut f,
        &format!(
            "plate under a pressure gradient, model {model}: U_m = {}, nu = {nu} (Re per cell {:.0}), box {nx} x {ny}, leading edge x = {x_le}, wall at y = {y_wall}, stream U_e^2 = U_m^2 - g (x - {})^2 with g = {:.4e} (dynamic pressure down {rise} at {} cells behind the leading edge), inflow {:.5}",
            s.u_m,
            s.u_m / nu,
            s.x0,
            s.g,
            c.measured,
            s.speed(0.0)
        ),
    );
    tee(
        &mut f,
        &format!("wall-resolved reference: wall shear vanished at x - x_le = {separated:?}"),
    );
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = if model == "wale" || model == "sa-blend" {
        0.325
    } else {
        0.0
    };
    if let Some(v) = sigma {
        params.sigma = v;
        tee(&mut f, &format!("blend factor sigma = {v}"));
    }
    let rule = WallRule::WallModel {
        law: Spalding::default(),
        y_min: 0.75,
    };
    let mut sim = plate_sim(nx, ny, x_le, y_wall, s.speed(0.0), params, rule);
    if let Some((mach, theta)) = mirror {
        let rule = mirror_blend(s.u_m, mach, theta);
        let at = |f: f64| rule(f * s.u_m);
        tee(
            &mut f,
            &format!(
                "blend factor of a compressible layer with the edge at Mach {mach}, theta {theta}: {:.3}, {:.3}, {:.3}, {:.3}, {:.3} at 0, 0.25, 0.5, 0.75, 1 of U_m",
                at(0.0),
                at(0.25),
                at(0.5),
                at(0.75),
                at(1.0)
            ),
        );
        sim.set_sigma_by_speed(Some(rule));
    }
    sim.set_force(s.force());
    sim.set_equilibrium(|p| {
        let u = s.speed(p[0]);
        // continuity of a stream that is uniform across: v = -U' y
        (0.0, [u, s.g * (p[0] - s.x0) / u * p[1].max(0.0), 0.0])
    });
    if model == "mixing" {
        let d99: Vec<f64> = refs.iter().map(|r| r.delta99.max(1.0)).collect();
        sim.set_mixing_length(Some(MixingLength {
            kappa: KAPPA,
            distance: Box::new(move |p| {
                if p[0] >= x_le {
                    (p[1] - y_wall).max(0.0)
                } else {
                    1e9
                }
            }),
            l_max: Box::new(move |p| {
                let k = ((p[0] - x_le).max(0.0) as usize).min(d99.len() - 1);
                0.09 * d99[k]
            }),
        }));
    }
    if let Some(outer) = sa_outer {
        sim.set_spalart_allmaras(Some(SpalartAllmaras {
            // to the plate's surface, or to its leading edge
            distance: Box::new(move |p| (x_le - p[0]).max(0.0).hypot(p[1] - y_wall)),
            free_stream: 3.0,
            outer,
            wall_nodes: match std::env::var("LBM_SA_WALL_NODES").as_deref() {
                Ok("given") => SaWallNodes::Given,
                Ok("solved-m") => SaWallNodes::Solved { model_eddy: true },
                _ => SaWallNodes::Solved { model_eddy: false },
            },
        }));
        let n = sim.sa_classes();
        tee(
            &mut f,
            &format!(
                "Spalart-Allmaras, {outer:?}: {} nodes with a given value, {} solved with the wall law's slope, {} cubic, {} quadratic, {} upwind",
                n[0], n[4], n[1], n[2], n[3]
            ),
        );
    }
    if sst_on {
        let distance = Box::new(move |p: [f64; 3]| (x_le - p[0]).max(0.0).hypot(p[1] - y_wall));
        sim.set_sst(Some(MenterSst { distance, ambient, shield: sst_shield }));
        if let Some(c) = sst_shield {
            tee(&mut f, &format!("DDES: f_d = 1 - tanh((C beta r_d)^3) with C = {c}, C_DES {} and {}", sst::C_DES_1, sst::C_DES_2));
        }
        let n = sim.sa_classes();
        tee(
            &mut f,
            &format!(
                "k-omega SST, stream k / U_m^2 {:.1e}, omega {:.3e} per step (nu_t / nu {:.2}): {} nodes with a given value, {} cubic, {} quadratic, {} upwind",
                ambient.k / (s.u_m * s.u_m),
                ambient.omega,
                ambient.k / ambient.omega / nu,
                n[0],
                n[1],
                n[2],
                n[3]
            ),
        );
    }
    if columns {
        // the rows of a run (`lbm-sim`): 8 cells high, the first at y+ = 0.2 for a friction
        // velocity of 4 % of the stream, growth 1.3
        let opt = ColumnOptions {
            height: 8.0,
            first: 0.2 * nu / (0.04 * s.u_m),
            grow: 1.3,
            free_stream: 3.0,
            sst: sst_on.then_some(ambient),
        };
        let col = WallColumns::new(sim.geometry(), ColumnFluid::Incompressible(nu), opt);
        tee(&mut f, &format!("wall columns: {} of {} rows, {} walls without one", col.sites.len(), col.rows(), col.skipped));
        sim.set_columns(Some(col));
    }
    // (column, row) -> node
    let geo = sim.geometry();
    let mut node = vec![u32::MAX; nx * ny];
    for (b, n) in geo.nodes.iter().enumerate() {
        if !n.ghost && n.cell[2] == 0 {
            node[n.cell[1] as usize * nx + n.cell[0] as usize] = b as u32;
        }
    }
    let row0 = (0..ny)
        .find(|&j| node[j * nx + nx / 2] != u32::MAX)
        .expect("a fluid row");
    let top = ny - row0;
    let flow_through = (nx as f64 / (0.9 * s.u_m)) as usize;
    let part_steps: usize = std::env::var("LBM_ADVERSE_PART_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(flow_through / 2);
    let t = std::time::Instant::now();
    let first = x_le as usize + 20;
    for part in 0..parts {
        sim.run(part_steps);
        let mac = sim.macroscopic();
        let finite = mac.iter().all(|m| m.iter().all(|v| v.is_finite()));
        let walls = sim.node_walls();
        // wall shear of the wall function over the target stream's dynamic pressure
        let cf = |i: usize| {
            let b = node[row0 * nx + i] as usize;
            let ue = s.speed(i as f64 + 0.5);
            let sign = if walls[b].friction[0] >= 0.0 {
                1.0
            } else {
                -1.0
            };
            sign * 2.0 * walls[b].u_tau * walls[b].u_tau / (ue * ue)
        };
        // where it has fallen below a tenth of the level of an attached layer
        let stall = (first..nx - 14)
            .find(|&i| (0..4).all(|k| cf(i + k) < 3.0e-4))
            .map(|i| i as f64 + 0.5 - x_le);
        let show: Vec<String> = (100..=c.measured)
            .step_by(100)
            .map(|x| format!("{:.5}", cf(x_le as usize + x)))
            .collect();
        tee(
            &mut f,
            &format!(
                "  part {} of {parts} ({} steps, {:.0} s): finite {finite}, wall shear gone from x - x_le = {stall:?}, Cf local at 100, 200, ..: {}",
                part + 1,
                sim.steps(),
                t.elapsed().as_secs_f64(),
                show.join(" ")
            ),
        );
        assert!(finite);
    }
    // means over the last steps: u, v, u u, density deviation; eddy viscosity; wall shear
    let mut acc = ColumnStress::new(nx);
    let mut mean = vec![[0.0f64; 4]; nx * ny];
    let mut nut_mean = vec![0.0f64; nx * ny];
    // nu~ and the shielding function (Spalart-Allmaras)
    let mut sa_mean = vec![[0.0f64; 2]; nx * ny];
    let mut utau = vec![0.0f64; nx];
    let samples = 200usize;
    for _ in 0..samples {
        for _ in 0..5 {
            sim.step();
            acc.add(&sim);
        }
        let mac = sim.macroscopic();
        let nut = sim.eddy_viscosity();
        let walls = sim.node_walls();
        for k in 0..nx * ny {
            if node[k] != u32::MAX {
                let m = &mac[node[k] as usize];
                mean[k][0] += m[1];
                mean[k][1] += m[2];
                mean[k][2] += m[1] * m[1];
                mean[k][3] += m[0];
                nut_mean[k] += nut[node[k] as usize];
                if sa_outer.is_some() {
                    sa_mean[k][0] += sim.nu_tilde()[node[k] as usize];
                    sa_mean[k][1] += sim.shielding()[node[k] as usize];
                } else if sst_shield.is_some() {
                    sa_mean[k][1] += sim.shielding()[node[k] as usize];
                }
            }
        }
        for (i, u) in utau.iter_mut().enumerate() {
            let b = node[row0 * nx + i];
            if b != u32::MAX {
                let w = &walls[b as usize];
                *u += if w.friction[0] >= 0.0 {
                    w.u_tau * w.u_tau
                } else {
                    -w.u_tau * w.u_tau
                };
            }
        }
    }
    let n = samples as f64;
    let q_m = 0.5 * s.u_m * s.u_m;
    let u_at = |i: usize, j: usize| mean[(row0 + j) * nx + i][0] / n;
    // total pressure with the force's potential, over the dynamic pressure of the inflow:
    // 1 in the stream, less in the layer
    let total = |i: usize, j: usize| {
        let m = &mean[(row0 + j) * nx + i];
        let (u, v, d) = (m[0] / n, m[1] / n, m[3] / n);
        let x = i as f64 + 0.5;
        (d / 3.0 + 0.5 * (u * u + v * v) + 0.5 * s.g * (x - s.x0).powi(2)) / q_m
    };
    {
        // the mean fields, for a look at the stream outside the layer
        let mut h = out_file(&format!("adverse_{model}{tag}_field.txt"));
        let _ = writeln!(
            h,
            "# column  row above the wall  u  v  density deviation  nu_t/nu  nu~/nu  f_d"
        );
        for i in 0..nx {
            for j in row0..ny {
                let k = j * nx + i;
                if node[k] != u32::MAX {
                    let _ = writeln!(
                        h,
                        "{i} {} {:.7e} {:.7e} {:.7e} {:.4} {:.4} {:.4}",
                        j - row0,
                        mean[k][0] / n,
                        mean[k][1] / n,
                        mean[k][3] / n,
                        nut_mean[k] / n / nu,
                        sa_mean[k][0] / n / nu,
                        sa_mean[k][1] / n
                    );
                }
            }
        }
    }
    if let Some(col) = sim.columns() {
        // the rows of the wall columns as they are at the end, and how much of each cell under
        // them is of the layer (`docs/spec/wall_column.md` 4.2)
        let mut h = out_file(&format!("adverse_{model}{tag}_rows.txt"));
        let _ = writeln!(h, "# x - x_le of the site  row  height  u  second number of the row over nu (nu~, or k)");
        let mut order: Vec<usize> = (0..col.sites.len()).collect();
        order.sort_by(|&a, &b| col.sites[a].x[0].total_cmp(&col.sites[b].x[0]));
        for s in order {
            for k in 0..col.rows() {
                let (u, t) = if sst_on {
                    let (u, t) = col.row_sst(s, k);
                    (u, t[0])
                } else {
                    col.row(s, k)
                };
                let _ = writeln!(h, "{:.3} {k} {:.5} {:.7e} {:.5e}", col.sites[s].x[0] - x_le, col.y[k], u[0].hypot(u[1]), t / nu);
            }
        }
        let mut h = out_file(&format!("adverse_{model}{tag}_layer.txt"));
        let _ = writeln!(h, "# column  row above the wall  part of the layer  velocity taken from the columns in the last step (x, y)");
        for (c, b) in col.cells().iter().zip(col.back()) {
            let _ = writeln!(h, "{} {} {:.5} {:.5e} {:.5e}", c.cell[0], c.cell[1] - row0 as i32, b[5], b[0], b[1]);
        }
    }
    let mut g = out_file(&format!("adverse_{model}{tag}_columns.txt"));
    let _ = writeln!(
        g,
        "# x-x_le  Ue_target  Ue  total pressure of the stream  edge row  tau_exchange  tau_wall_function  cf_local  u/Ue in rows 0, 1, 3  delta99  delta*  theta  H  nut/nu in rows 0, 1, 2 and its largest value in the layer  carried in row 2 / wall shear  rms_max/Ue | reference: cf_local delta99 delta* theta u/Ue at y 0.5"
    );
    tee(
        &mut f,
        "  x-x_le   Ue/Um  (target)  total   Cf local (reference)   u/Ue row 0 (ref)  row 1   delta99 (ref)   delta* (ref)   theta (ref)    H   (ref)   nu_t/nu in rows 0 (wall node), 1, 2   carried in row 2 / wall shear",
    );
    let mut attached_to = None;
    let mut worst = 0.0f64;
    for i in first..(nx - 12) {
        let x = i as f64 + 0.5;
        let xd = x - x_le;
        // the stream: rows far above the layer; the layer ends where the total pressure is
        // back to the stream's
        let stream = (top - 40..top - 24).map(|j| total(i, j)).sum::<f64>() / 16.0;
        let edge = (1..top - 24)
            .find(|&j| total(i, j) >= stream - 0.01)
            .unwrap_or(top - 25);
        let ue = u_at(i, edge);
        let prof: Vec<f64> = (0..=edge).map(|j| u_at(i, j) / ue).collect();
        let j99 = prof.iter().position(|&v| v >= 0.99).unwrap_or(edge);
        let d99 = if j99 == 0 {
            0.5
        } else {
            let t = (0.99 - prof[j99 - 1]) / (prof[j99] - prof[j99 - 1]).max(1e-300);
            j99 as f64 - 0.5 + t.clamp(0.0, 1.0)
        };
        let ds: f64 = prof.iter().map(|&v| 1.0 - v).sum();
        let th: f64 = prof.iter().map(|&v| v * (1.0 - v)).sum();
        let tau = acc.tau(i);
        let tau_f = utau[i] / n;
        let nut_at = |j: usize| nut_mean[(row0 + j) * nx + i] / n / nu;
        let nut_max = (0..=edge).map(nut_at).fold(0.0, f64::max);
        let carried = if tau_f.abs() > 1e-12 {
            (nu + nut_at(2) * nu) * 0.5 * (u_at(i, 3) - u_at(i, 1)) / tau_f
        } else {
            f64::NAN
        };
        let rms = (0..=edge)
            .map(|j| {
                let k = (row0 + j) * nx + i;
                (mean[k][2] / n - (mean[k][0] / n).powi(2)).max(0.0).sqrt() / ue
            })
            .fold(0.0, f64::max);
        let r = &refs[(xd as usize).min(cells)];
        let cf = 2.0 * tau_f / (ue * ue);
        let u_row = |j: usize| u_at(i, j) / ue;
        if xd as usize <= c.measured {
            if cf <= 0.0 && attached_to.is_none() {
                attached_to = Some(xd);
            }
            if xd >= 100.0 {
                worst = worst.max((cf / r.cf_local - 1.0).abs());
            }
        }
        let _ = writeln!(
            g,
            "{xd:.1} {:.6} {ue:.6} {stream:.4} {edge} {tau:.4e} {tau_f:.4e} {cf:.6} {:.4} {:.4} {:.4} {d99:.2} {ds:.3} {th:.3} {:.3} {:.3} {:.3} {:.3} {nut_max:.3} {carried:.4} {rms:.2e} | {:.6} {:.2} {:.3} {:.3} {:.4}",
            s.speed(x),
            u_row(0),
            u_row(1),
            u_row(3),
            ds / th,
            nut_at(0),
            nut_at(1),
            nut_at(2),
            r.cf_local,
            r.delta99,
            r.delta_star,
            r.theta,
            r.profile[0]
        );
        if (xd as usize).is_multiple_of(50) && xd >= 100.0 {
            tee(
                &mut f,
                &format!(
                    "  {xd:6.1}   {:.3}  ({:.3})  {stream:.3}   {cf:+.5}  ({:.5})      {:+.3} ({:.3})   {:+.3}   {d99:5.1} ({:5.1})   {ds:6.2} ({:5.2})  {th:5.2} ({:5.2})  {:5.2} ({:.2})   {:6.1} {:6.1} {:6.1}     {carried:+.3}",
                    ue / s.u_m,
                    s.speed(x) / s.u_m,
                    r.cf_local,
                    u_row(0),
                    r.profile[0],
                    u_row(1),
                    r.delta99,
                    r.delta_star,
                    r.theta,
                    ds / th,
                    r.delta_star / r.theta,
                    nut_at(0),
                    nut_at(1),
                    nut_at(2)
                ),
            );
        }
    }
    tee(
        &mut f,
        &format!(
            "  over the compared {} cells: wall shear first not positive at x - x_le = {attached_to:?}, largest |Cf / reference - 1| behind 100 cells = {worst:.3}",
            c.measured
        ),
    );
    tee(
        &mut f,
        &format!(
            "  {} steps in {:.0} s",
            sim.steps(),
            t.elapsed().as_secs_f64()
        ),
    );
    if model == "mixing" {
        // the model that was validated on the plate without a gradient keeps the layer on
        // the wall under this one too
        assert!(attached_to.is_none());
    }
}
