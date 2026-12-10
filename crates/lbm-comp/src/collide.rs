//! The compressible collision (proposal `docs/spec/compressible.md`, sections 3 to 5).
//!
//! It is the operator of `docs/spec/collision.md` with four changes:
//!
//! 1. the equilibrium second central moments are `rho theta / 3` instead of `rho / 3`;
//! 2. the relaxation rates and the finite-difference stress use the pressure
//!    `p = rho theta / 3` and the adiabatic bulk factor `g_b = 1 - (3/2)(gamma - 1)`;
//! 3. a source `S_a = d_a Gamma_a` on the diagonal second moments cancels the lattice defect
//!    of the third diagonal moment, `Gamma_a = rho u_a (1 - theta - u_a^2)` (with `cubic_fd`;
//!    without it only the theta part, and the kinetic Galilean correction keeps the cubic part),
//!    applied with the factor `1 - omega / 2`;
//! 4. the shock sensor may add a bulk viscosity and lower the blend factor in a cell.
//!
//! Every change multiplies by one or adds zero when `theta == 1`, `gamma == 1`, the source is
//! zero and the sensor is off; the code then performs exactly the floating-point operations
//! of `lbm_ref::collide` in the same order (checked bit for bit in `tests/identity.rs`).

#![allow(clippy::assign_op_pattern)] // `x = x + y` as in `lbm_ref::collide`, line by line

use lbm_core::Q;
use lbm_ref::{Gradients, Lattice, backward, mi, post_correction, raw_moments, wale};

use crate::force::{ForceStep, forced, kick_velocity, work_of};
use crate::params::CompParams;

/// What the stepper hands the collision of one cell besides its populations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellExtras {
    /// Temperature ratio `theta` of the cell.
    pub theta: f64,
    /// Molecular kinematic viscosity of the cell.
    pub nu: f64,
    /// Defect source `S_a` (spec 4.2), one per axis. Zero when the source is off.
    pub source: [f64; 3],
    /// Bulk viscosity added by the shock sensor (kinematic, lattice units).
    pub zeta_a: f64,
    /// Blend factor of the cell.
    pub sigma: f64,
}

impl CellExtras {
    /// The isothermal state: theta 1, no source, no sensor.
    pub fn isothermal(par: &CompParams) -> Self {
        CellExtras {
            theta: 1.0,
            nu: par.base.nu,
            source: [0.0; 3],
            zeta_a: 0.0,
            sigma: par.base.sigma,
        }
    }
}

/// Result of one collision.
#[derive(Clone, Copy, Debug)]
pub struct CompCollision {
    /// Post-collision deviations.
    pub f: [f64; Q],
    /// Density deviation.
    pub drho: f64,
    /// Collision velocity `u = kick(w)` (`docs/spec/force.md` 2.1), the velocity of M.
    pub u: [f64; 3],
    /// Shear relaxation rate.
    pub omega1: f64,
    /// Bulk relaxation rate.
    pub omega2: f64,
    /// Subgrid viscosity.
    pub nu_t: f64,
    /// Total kinematic bulk viscosity: physical (and subgrid) plus sensor.
    pub zeta: f64,
    /// Work of the body force on the cell, `KE(rho, u) - KE(rho, w)` (force.md 2.3); 0
    /// without a force.
    pub work: f64,
    /// The work in the units of `E`, [`crate::ENERGY_NONE`] when not representable; 0
    /// without a force.
    pub work_e: i64,
}

/// Equilibrium deviations `f_eq - w` for density `rho`, velocity `u` and temperature ratio
/// `theta`: the product of the one-dimensional equilibria
/// `phi(0) = 1 - u^2 - theta/3`, `phi(+-1) = (u^2 +- u + theta/3) / 2`.
pub fn equilibrium(lat: &Lattice<f64>, rho: f64, u: &[f64; 3], theta: f64) -> [f64; Q] {
    let t = theta / 3.0;
    let phi = u.map(|v| {
        [
            (v * v - v + t) * 0.5,
            1.0 - v * v - t,
            (v * v + v + t) * 0.5,
        ]
    });
    let mut f = [0.0; Q];
    for (q, fq) in f.iter_mut().enumerate() {
        let c = lbm_core::C[q];
        *fq = rho
            * phi[0][(c[0] + 1) as usize]
            * phi[1][(c[1] + 1) as usize]
            * phi[2][(c[2] + 1) as usize]
            - lat.w[q];
    }
    f
}

/// Relaxation rates of a cell (spec 3.3): `omega1 = 1 / (3 nu_eff / theta + 1/2)`,
/// `omega2 = 1 / ((9/2) zeta / (theta g_b) + 1/2)` with `zeta = r_zeta nu_eff + zeta_a`, or the
/// given `omega2`.
pub fn rates(par: &CompParams, theta: f64, nu_eff: f64, zeta_a: f64) -> (f64, f64, f64) {
    let gb = par.bulk_factor();
    let omega1 = 1.0 / (nu_eff * 3.0 / theta + 0.5);
    let (omega2, zeta) = match par.base.omega2 {
        Some(w) => (w, (1.0 / w - 0.5) * theta * gb * (2.0 / 9.0) + zeta_a),
        None => {
            let mut zeta = par.base.bulk_ratio * nu_eff;
            if zeta_a != 0.0 {
                zeta = zeta + zeta_a;
            }
            (1.0 / (zeta * 9.0 * 0.5 / (theta * gb) + 0.5), zeta)
        }
    };
    (omega1, omega2, zeta)
}

/// One collision of the compressible operator.
///
/// * `df`: pre-collision deviations; `ex`: theta, viscosity, defect source, sensor output;
/// * `grad`: velocity and density gradients (`has_grad`);
/// * `force`, `x`: the body force of the step and the cell's centre in level-0 cells (read
///   only with `LBM_FORCE_FIELD`). The force enters as the shift `w -> u = kick(w)` of the
///   velocity (`docs/spec/force.md` 2.2): second central moments about the stored velocity
///   `w = j / rho`, the first ones about `w` reflected (zero up to rounding), relaxation and
///   inverse transform about `u`, the correction after the collision aimed at the momentum
///   change `rho (u - w)`, and the work `KE(u) - KE(w)`.
pub fn collide_at(
    lat: &Lattice<f64>,
    df: &[f64; Q],
    ex: &CellExtras,
    grad: Option<&Gradients<f64>>,
    force: &ForceStep,
    x: [f64; 3],
    par: &CompParams,
) -> CompCollision {
    let third = lat.third;
    let one = 1.0f64;
    let theta = ex.theta;
    let gb = par.bulk_factor();
    let thermal = theta != 1.0;
    let src = ex.source;
    let has_src = src != [0.0; 3];

    // 3. moments before collision (collision.md section 3)
    let rm = raw_moments(df);
    let drho = rm.m0;
    let j = rm.j;
    let [pxx, pyy, pzz, pxy, pxz, pyz] = rm.p;
    let rho = one + drho;
    let w = [0, 1, 2].map(|a| j[a] / rho);
    let u = kick_velocity(force, x, w);
    let diag = |p: f64, a: usize| p - w[a] * 2.0 * j[a] + rho * w[a] * w[a];
    let off = |p: f64, a: usize, b: usize| p - w[a] * j[b] - w[b] * j[a] + rho * w[a] * w[b];
    let (mxx, myy, mzz) = (diag(pxx, 0), diag(pyy, 1), diag(pzz, 2));
    let (mxy, mxz, myz) = (off(pxy, 0, 1), off(pxz, 0, 2), off(pyz, 1, 2));
    let k1 = [0, 1, 2].map(|a| j[a] - rho * w[a]);

    // Excess of the equilibrium normal moments over the isothermal ones: rho (theta - 1) / 3.
    let e_theta = if thermal {
        rho * (theta - one) * third
    } else {
        0.0
    };

    // 4.1 non-equilibrium part, about the theta equilibrium
    let sub = |m: f64| {
        let n = m - drho * third;
        if thermal { n - e_theta } else { n }
    };
    let mut nxx = sub(mxx);
    let mut nyy = sub(myy);
    let mut nzz = sub(mzz);
    let (mut nxy, mut nxz, mut nyz) = (mxy, mxz, myz);
    let (ux2, uy2, uz2) = (u[0] * u[0], u[1] * u[1], u[2] * u[2]);

    // 4.2 relaxation rates
    let nu_t = match grad {
        Some(g) if par.base.c_wale != 0.0 => wale(&g.u, par.base.c_wale),
        _ => 0.0,
    };
    let nu_eff = ex.nu + nu_t;
    let (omega1, omega2, zeta) = rates(par, theta, nu_eff, ex.zeta_a);

    // Pressure-like factors: rho theta and rho theta g_b (both rho when isothermal).
    let rt = rho * theta;
    let rtg = rt * gb;

    // 4.3 finite-difference stress and blending
    if let Some(grad) = grad {
        let g = &grad.u;
        let tr = g[0][0] + g[1][1] + g[2][2];
        let cs = -(rt / omega1 * third);
        let cd = cs * 2.0;
        let cb = -(rtg / omega2 * lat.two_ninths) * tr;
        let fxy = cs * (g[0][1] + g[1][0]);
        let fxz = cs * (g[0][2] + g[2][0]);
        let fyz = cs * (g[1][2] + g[2][1]);
        let mut fxx = cd * (g[0][0] - tr * third) + cb;
        let mut fyy = cd * (g[1][1] - tr * third) + cb;
        let mut fzz = cd * (g[2][2] - tr * third) + cb;
        if par.base.galilean_correction && par.base.fd_defect && !par.cubic_fd {
            fxx = fxx + (rho * ux2 * g[0][0]) * 3.0 * 0.5;
            fyy = fyy + (rho * uy2 * g[1][1]) * 3.0 * 0.5;
            fzz = fzz + (rho * uz2 * g[2][2]) * 3.0 * 0.5;
            let rx = ux2 * u[0] * grad.rho[0];
            let ry = uy2 * u[1] * grad.rho[1];
            let rz = uz2 * u[2] * grad.rho[2];
            let rmean = (rx + ry + rz) * third;
            fxx = fxx + (rx - rmean) / omega1 + rmean / omega2;
            fyy = fyy + (ry - rmean) / omega1 + rmean / omega2;
            fzz = fzz + (rz - rmean) / omega1 + rmean / omega2;
        }
        if has_src {
            // The kinetic stress carries -S/2 in steady state (spec 4.3).
            fxx = fxx - src[0] * 0.5;
            fyy = fyy - src[1] * 0.5;
            fzz = fzz - src[2] * 0.5;
        }
        let s = ex.sigma;
        let t = one - s;
        nxx = s * nxx + t * fxx;
        nyy = s * nyy + t * fyy;
        nzz = s * nzz + t * fzz;
        nxy = s * nxy + t * fxy;
        nxz = s * nxz + t * fxz;
        nyz = s * nyz + t * fyz;
    }

    // 4.4 relaxation, Galilean correction and defect source
    let a = nxx - nyy;
    let b = nxx - nzz;
    let t = nxx + nyy + nzz;
    let h1 = omega1 / rt * 0.5;
    let h2 = omega2 / rtg * 0.5;
    // The strain read from the moments; the steady -S/2 is taken out first (spec 4.3).
    let (ad, bd, td) = if has_src {
        (
            a + (src[0] - src[1]) * 0.5,
            b + (src[0] - src[2]) * 0.5,
            t + (src[0] + src[1] + src[2]) * 0.5,
        )
    } else {
        (a, b, t)
    };
    let dx = -(h1 * (ad + bd)) - h2 * td;
    let dy = dx + h1 * ad * 3.0;
    let dz = dx + h1 * bd * 3.0;
    let mut a_star = (one - omega1) * a;
    let mut b_star = (one - omega1) * b;
    let mut t_star = (one - omega2) * t;
    if par.base.galilean_correction && !par.cubic_fd {
        let g1 = rho * (one - omega1 * 0.5);
        let g2 = rho * (one - omega2 * 0.5);
        a_star = a_star - (g1 * (ux2 * dx - uy2 * dy)) * 3.0;
        b_star = b_star - (g1 * (ux2 * dx - uz2 * dz)) * 3.0;
        t_star = t_star - (g2 * (ux2 * dx + uy2 * dy + uz2 * dz)) * 3.0;
    }
    if has_src {
        let s1 = one - omega1 * 0.5;
        let s2 = one - omega2 * 0.5;
        a_star = a_star + s1 * (src[0] - src[1]);
        b_star = b_star + s1 * (src[0] - src[2]);
        t_star = t_star + s2 * (src[0] + src[1] + src[2]);
    }
    let nstar = [
        (a_star + b_star + t_star) * third,
        (t_star - a_star * 2.0 + b_star) * third,
        (t_star + a_star - b_star * 2.0) * third,
        (one - omega1) * nxy,
        (one - omega1) * nxz,
        (one - omega1) * nyz,
    ];

    // 4.5 post-collision second moments
    let add = |n: f64| {
        let m = n + drho * third;
        if thermal { m + e_theta } else { m }
    };
    let a = add(nstar[0]);
    let b = add(nstar[1]);
    let c = add(nstar[2]);
    let (p, q, r) = (nstar[3], nstar[4], nstar[5]);

    // 5. higher moments, cumulants of order three and more zero; 6. inverse transform
    let mut f = closure(lat, drho, rho, [-k1[0], -k1[1], -k1[2]], [a, b, c, p, q, r], &u);
    // 6.1 correction, aimed at the momentum change rho (u - w)
    if par.base.post_correction {
        let kick = [0, 1, 2].map(|a| u[a] - w[a]);
        f = post_correction(df, &f, rho, &kick);
    }
    let (work, work_e) = if forced(force) { work_of(rho, &w, &u) } else { (0.0, 0) };
    CompCollision {
        f,
        drho,
        u,
        omega1,
        omega2,
        nu_t,
        zeta,
        work,
        work_e,
    }
}

/// Sections 5 and 6 of `collision.md`: the central moments with every cumulant of order three
/// and more zero, from the density, the first central moments `first` and the second central
/// moments `[a, b, c, p, q, r]` (xx, yy, zz as deviations from the weights' moments, then xy,
/// xz, yz), and the inverse transform about `u`. The collision writes minus the first central
/// moments about the stored velocity `w` (zero up to rounding, force.md 2.2), the rebuild of
/// a stored state (`level.rs`) zero about `w`.
pub(crate) fn closure(
    lat: &Lattice<f64>,
    drho: f64,
    rho: f64,
    first: [f64; 3],
    second: [f64; 6],
    u: &[f64; 3],
) -> [f64; Q] {
    let third = lat.third;
    let ninth = lat.ninth;
    let [a, b, c, p, q, r] = second;
    let mut m = [0.0f64; Q];
    m[mi(0, 0, 0)] = drho;
    m[mi(1, 0, 0)] = first[0];
    m[mi(0, 1, 0)] = first[1];
    m[mi(0, 0, 1)] = first[2];
    m[mi(2, 0, 0)] = a;
    m[mi(0, 2, 0)] = b;
    m[mi(0, 0, 2)] = c;
    m[mi(1, 1, 0)] = p;
    m[mi(1, 0, 1)] = q;
    m[mi(0, 1, 1)] = r;
    let a2 = (a * b + (p * p) * 2.0 + (a + b) * third - drho * ninth) / rho;
    let b2 = (a * c + (q * q) * 2.0 + (a + c) * third - drho * ninth) / rho;
    let c2 = (b * c + (r * r) * 2.0 + (b + c) * third - drho * ninth) / rho;
    let d1 = ((a + third) * r + (p * q) * 2.0) / rho;
    let d2 = ((b + third) * q + (p * r) * 2.0) / rho;
    let d3 = ((c + third) * p + (q * r) * 2.0) / rho;
    m[mi(2, 2, 0)] = a2;
    m[mi(2, 0, 2)] = b2;
    m[mi(0, 2, 2)] = c2;
    m[mi(2, 1, 1)] = d1;
    m[mi(1, 2, 1)] = d2;
    m[mi(1, 1, 2)] = d3;
    let t1 = (a * c2
        + b * b2
        + c * a2
        + (a + b + c) * ninth
        + (a2 + b2 + c2) * third
        + (r * d1 + q * d2 + p * d3) * 4.0)
        / rho;
    let t2 = ((p * q * r) * 16.0
        + (q * q * b + r * r * a + p * p * c) * 4.0
        + lat.four_thirds * (p * p + q * q + r * r)
        + (a * b * c) * 2.0
        + lat.two_thirds * (a * b + b * c + c * a)
        + lat.two_ninths * (a + b + c))
        / (rho * rho);
    let t3 = (drho - drho * drho) * lat.one_27th / (rho * rho);
    m[mi(2, 2, 2)] = t1 - t2 + t3;

    backward(lat, &m, u, None)
}
