//! The collision operator of `docs/spec/collision.md` with every ingredient switchable.
//!
//! With the default switches this is the operator of the spec (it agrees with
//! `lbm_ref::collide` to rounding, see the tests). The switches exist to find out which
//! ingredient carries the wall instability:
//!
//! * separate blend weights for the deviatoric and the trace part of the stress;
//! * the Galilean correction and the lattice defect terms on or off;
//! * relaxation rates of the cumulants of order three to six (the spec sets them all to 1,
//!   which makes the post-collision state a function of density, velocity and stress only);
//! * the post-collision correction of section 6.1.
//!
//! The higher cumulants are relaxed in the full-moment form (`kappa = m + g g g`), with the
//! cumulant definitions of Geier et al. (2015). With all rates equal to 1 they reduce to the
//! formulas of section 5 of the spec.

use lbm_core::{C, Q};
use lbm_ref::{CellForce, Gradients, Lattice, backward, forward, mi, raw_moments};

/// Switches and parameters of one collision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Col {
    /// Shear viscosity in lattice units.
    pub nu: f64,
    /// Bulk-to-shear viscosity ratio.
    pub bulk_ratio: f64,
    /// Bulk relaxation rate; replaces the value from `bulk_ratio` when set.
    pub omega2: Option<f64>,
    /// Blend weight of the deviatoric stress (`A`, `B` and the off-diagonal components).
    pub sigma: f64,
    /// Blend weight of the trace `T`. The spec uses one weight for all six components.
    pub sigma_trace: f64,
    /// Whether the finite-difference stress is used at all (`has_grad`).
    pub has_grad: bool,
    /// Galilean correction of section 4.4.
    pub galilean: bool,
    /// Lattice defect terms of the finite-difference stress (section 4.3).
    pub fd_defect: bool,
    /// Relaxation rates of the cumulants of order 3, 4, 5, 6. The spec: all 1. The rate of
    /// order 3 applies to the six cumulants with exponents (2, 1, 0) in some order.
    pub omega_high: [f64; 4],
    /// Relaxation rate of the third-order cumulant with exponents (1, 1, 1). The spec: 1.
    pub omega_111: f64,
    /// Body force acting on the third-order moments as well: on the general path they are
    /// relaxed about the stored velocity `w = j / rho` (the frame of the distribution before
    /// the force's half step) and put back about `u = kick(w)`, the frame move of
    /// `docs/spec/force.md` 2.2 applied to them as to the second-order moments. The spec:
    /// false, the third-order moments about `u` are relaxed as they are.
    pub force_third: bool,
    /// Post-collision correction of section 6.1.
    pub post_correction: bool,
}

impl Col {
    /// The defaults of the spec for air-like bulk viscosity: `sigma = 0.98`, `r_zeta = 0.6`,
    /// no subgrid model.
    pub fn spec(nu: f64) -> Self {
        Col {
            nu,
            bulk_ratio: 0.6,
            omega2: None,
            sigma: 0.98,
            sigma_trace: 0.98,
            has_grad: true,
            galilean: true,
            fd_defect: true,
            omega_high: [1.0; 4],
            omega_111: 1.0,
            force_third: false,
            post_correction: true,
        }
    }

    /// The same with the rate `omega3` for all seven third-order cumulants.
    pub fn with_omega3(self, omega3: f64) -> Self {
        let mut omega_high = self.omega_high;
        omega_high[0] = omega3;
        Col {
            omega_high,
            omega_111: omega3,
            ..self
        }
    }

    /// The rate of the third-order cumulants for which `(1/omega3 - 1/2) * 3 nu = lambda`:
    /// the product of the two-relaxation-time models that fixes where a half-way
    /// bounce-back wall lies.
    pub fn omega3_for(nu: f64, lambda: f64) -> f64 {
        1.0 / (0.5 + lambda / (3.0 * nu))
    }

    /// The same with one blend weight for all components.
    pub fn with_sigma(self, sigma: f64) -> Self {
        Col {
            sigma,
            sigma_trace: sigma,
            ..self
        }
    }

    /// Shear relaxation rate.
    pub fn omega1(&self) -> f64 {
        1.0 / (3.0 * self.nu + 0.5)
    }

    /// Bulk relaxation rate.
    pub fn omega2(&self) -> f64 {
        match self.omega2 {
            Some(w) => w,
            None => 1.0 / (4.5 * self.bulk_ratio * self.nu + 0.5),
        }
    }

    /// Bulk viscosity implied by the bulk relaxation rate.
    pub fn zeta(&self) -> f64 {
        (2.0 / 9.0) * (1.0 / self.omega2() - 0.5)
    }

    /// True when only parameters that `lbm_ref::Params` also has differ from the spec.
    pub fn is_plain(&self) -> bool {
        self.sigma_trace == self.sigma
            && self.omega_high == [1.0; 4]
            && self.omega_111 == 1.0
            && !self.force_third
    }
}

/// Result of [`collide`].
#[derive(Clone, Copy, Debug)]
pub struct Out {
    /// Post-collision deviations.
    pub f: [f64; Q],
    /// Density deviation.
    pub drho: f64,
    /// Velocity.
    pub u: [f64; 3],
}

const G1: [f64; 3] = [1.0, 0.0, 1.0 / 3.0];

/// Rest-state central moment `g_a g_b g_c` of order `(a, b, c)`.
fn rest(a: usize, b: usize, c: usize) -> f64 {
    G1[a] * G1[b] * G1[c]
}

/// Product terms of the cumulants of order four to six: `kappa = cumulant + these`. `k` are
/// full central moments indexed by [`mi`].
struct Products {
    k220: f64,
    k202: f64,
    k022: f64,
    k211: f64,
    k121: f64,
    k112: f64,
    k122: f64,
    k212: f64,
    k221: f64,
}

fn products(k: &[f64; Q], rho: f64) -> Products {
    let (k200, k020, k002) = (k[mi(2, 0, 0)], k[mi(0, 2, 0)], k[mi(0, 0, 2)]);
    let (k110, k101, k011) = (k[mi(1, 1, 0)], k[mi(1, 0, 1)], k[mi(0, 1, 1)]);
    let (k210, k201, k120) = (k[mi(2, 1, 0)], k[mi(2, 0, 1)], k[mi(1, 2, 0)]);
    let (k021, k102, k012) = (k[mi(0, 2, 1)], k[mi(1, 0, 2)], k[mi(0, 1, 2)]);
    let k111 = k[mi(1, 1, 1)];
    Products {
        k220: (k200 * k020 + 2.0 * k110 * k110) / rho,
        k202: (k200 * k002 + 2.0 * k101 * k101) / rho,
        k022: (k020 * k002 + 2.0 * k011 * k011) / rho,
        k211: (k200 * k011 + 2.0 * k110 * k101) / rho,
        k121: (k020 * k101 + 2.0 * k110 * k011) / rho,
        k112: (k002 * k110 + 2.0 * k101 * k011) / rho,
        k122: (k002 * k120 + k020 * k102 + 4.0 * k011 * k111 + 2.0 * (k101 * k021 + k110 * k012))
            / rho,
        k212: (k002 * k210 + k200 * k012 + 4.0 * k101 * k111 + 2.0 * (k011 * k201 + k110 * k102))
            / rho,
        k221: (k020 * k201 + k200 * k021 + 4.0 * k110 * k111 + 2.0 * (k011 * k210 + k101 * k120))
            / rho,
    }
}

/// Product term of the sixth-order cumulant; needs the fourth-order moments of `k`.
fn product6(k: &[f64; Q], rho: f64) -> f64 {
    let (k200, k020, k002) = (k[mi(2, 0, 0)], k[mi(0, 2, 0)], k[mi(0, 0, 2)]);
    let (k110, k101, k011) = (k[mi(1, 1, 0)], k[mi(1, 0, 1)], k[mi(0, 1, 1)]);
    let (k210, k201, k120) = (k[mi(2, 1, 0)], k[mi(2, 0, 1)], k[mi(1, 2, 0)]);
    let (k021, k102, k012) = (k[mi(0, 2, 1)], k[mi(1, 0, 2)], k[mi(0, 1, 2)]);
    let k111 = k[mi(1, 1, 1)];
    let (k220, k202, k022) = (k[mi(2, 2, 0)], k[mi(2, 0, 2)], k[mi(0, 2, 2)]);
    let (k211, k121, k112) = (k[mi(2, 1, 1)], k[mi(1, 2, 1)], k[mi(1, 1, 2)]);
    (4.0 * k111 * k111
        + k200 * k022
        + k020 * k202
        + k002 * k220
        + 4.0 * (k011 * k211 + k101 * k121 + k110 * k112)
        + 2.0 * (k120 * k102 + k210 * k012 + k201 * k021))
        / rho
        - (16.0 * k110 * k101 * k011
            + 4.0 * (k101 * k101 * k020 + k011 * k011 * k200 + k110 * k110 * k002)
            + 2.0 * k200 * k020 * k002)
            / (rho * rho)
}

const THIRD_ORDER: [(usize, usize, usize); 7] = [
    (2, 1, 0),
    (2, 0, 1),
    (1, 2, 0),
    (0, 2, 1),
    (1, 0, 2),
    (0, 1, 2),
    (1, 1, 1),
];

/// One collision with the body force `force` of the cell (`docs/spec/force.md` 2.2, the
/// rules of `lbm_ref::collide`): the second central moments about the stored velocity
/// `w = j / rho`, relaxation and closure about `u = kick(w)`, the post-collision correction
/// towards the momentum change `rho (u - w)`. `grad` is ignored when `par.has_grad` is false.
pub fn collide(
    lat: &Lattice<f64>,
    df: &[f64; Q],
    grad: &Gradients<f64>,
    force: &CellForce<f64>,
    par: &Col,
) -> Out {
    let third = 1.0 / 3.0;
    let rm = raw_moments(df);
    let (drho, j) = (rm.m0, rm.j);
    let [pxx, pyy, pzz, pxy, pxz, pyz] = rm.p;
    let rho = 1.0 + drho;
    let w = [0, 1, 2].map(|a| j[a] / rho);
    let u = force.kick(&w);
    let kick = [0, 1, 2].map(|a| u[a] - w[a]);
    let diag = |p: f64, a: usize| p - 2.0 * w[a] * j[a] + rho * w[a] * w[a];
    let off = |p: f64, a: usize, b: usize| p - w[a] * j[b] - w[b] * j[a] + rho * w[a] * w[b];
    let (mxx, myy, mzz) = (diag(pxx, 0), diag(pyy, 1), diag(pzz, 2));
    let (mxy, mxz, myz) = (off(pxy, 0, 1), off(pxz, 0, 2), off(pyz, 1, 2));
    let k1 = [0, 1, 2].map(|a| j[a] - rho * w[a]);

    // 4.1
    let (nxx, nyy, nzz) = (mxx - drho * third, myy - drho * third, mzz - drho * third);
    let (mut nxy, mut nxz, mut nyz) = (mxy, mxz, myz);
    let mut a = nxx - nyy;
    let mut b = nxx - nzz;
    let mut t = nxx + nyy + nzz;

    // 4.2
    let omega1 = par.omega1();
    let omega2 = par.omega2();
    let (ux2, uy2, uz2) = (u[0] * u[0], u[1] * u[1], u[2] * u[2]);

    // 4.3, written for A, B, T so that the trace can have its own weight.
    if par.has_grad {
        let g = &grad.u;
        let tr = g[0][0] + g[1][1] + g[2][2];
        let cs = -rho / (3.0 * omega1);
        let cd = 2.0 * cs;
        let cb = -(2.0 * rho / (9.0 * omega2)) * tr;
        let fxy = cs * (g[0][1] + g[1][0]);
        let fxz = cs * (g[0][2] + g[2][0]);
        let fyz = cs * (g[1][2] + g[2][1]);
        let mut fxx = cd * (g[0][0] - tr * third) + cb;
        let mut fyy = cd * (g[1][1] - tr * third) + cb;
        let mut fzz = cd * (g[2][2] - tr * third) + cb;
        if par.galilean && par.fd_defect {
            fxx += 1.5 * rho * ux2 * g[0][0];
            fyy += 1.5 * rho * uy2 * g[1][1];
            fzz += 1.5 * rho * uz2 * g[2][2];
            let rx = ux2 * u[0] * grad.rho[0];
            let ry = uy2 * u[1] * grad.rho[1];
            let rz = uz2 * u[2] * grad.rho[2];
            let rmean = (rx + ry + rz) * third;
            fxx += (rx - rmean) / omega1 + rmean / omega2;
            fyy += (ry - rmean) / omega1 + rmean / omega2;
            fzz += (rz - rmean) / omega1 + rmean / omega2;
        }
        let (s, st) = (par.sigma, par.sigma_trace);
        a = s * a + (1.0 - s) * (fxx - fyy);
        b = s * b + (1.0 - s) * (fxx - fzz);
        t = st * t + (1.0 - st) * (fxx + fyy + fzz);
        nxy = s * nxy + (1.0 - s) * fxy;
        nxz = s * nxz + (1.0 - s) * fxz;
        nyz = s * nyz + (1.0 - s) * fyz;
    }

    // 4.4
    let h1 = omega1 / (2.0 * rho);
    let h2 = omega2 / (2.0 * rho);
    let dx = -(h1 * (a + b)) - h2 * t;
    let dy = dx + 3.0 * h1 * a;
    let dz = dx + 3.0 * h1 * b;
    let mut a_star = (1.0 - omega1) * a;
    let mut b_star = (1.0 - omega1) * b;
    let mut t_star = (1.0 - omega2) * t;
    if par.galilean {
        let g1 = rho * (1.0 - 0.5 * omega1);
        let g2 = rho * (1.0 - 0.5 * omega2);
        a_star -= 3.0 * g1 * (ux2 * dx - uy2 * dy);
        b_star -= 3.0 * g1 * (ux2 * dx - uz2 * dz);
        t_star -= 3.0 * g2 * (ux2 * dx + uy2 * dy + uz2 * dz);
    }
    let sxx = (a_star + b_star + t_star) * third;
    let syy = (t_star - 2.0 * a_star + b_star) * third;
    let szz = (t_star + a_star - 2.0 * b_star) * third;
    let sxy = (1.0 - omega1) * nxy;
    let sxz = (1.0 - omega1) * nxz;
    let syz = (1.0 - omega1) * nyz;

    // Post-collision full central moments.
    let mut ks = [0.0; Q];
    ks[mi(0, 0, 0)] = rho;
    ks[mi(1, 0, 0)] = -k1[0];
    ks[mi(0, 1, 0)] = -k1[1];
    ks[mi(0, 0, 1)] = -k1[2];
    ks[mi(2, 0, 0)] = sxx + rho * third;
    ks[mi(0, 2, 0)] = syy + rho * third;
    ks[mi(0, 0, 2)] = szz + rho * third;
    ks[mi(1, 1, 0)] = sxy;
    ks[mi(1, 0, 1)] = sxz;
    ks[mi(0, 1, 1)] = syz;

    let keep: [f64; 4] = par.omega_high.map(|w| 1.0 - w);
    let keep_111 = 1.0 - par.omega_111;
    if keep == [0.0; 4] && keep_111 == 0.0 && !par.force_third {
        // All higher cumulants vanish after the collision: section 5 of the spec.
        let p = products(&ks, rho);
        ks[mi(2, 2, 0)] = p.k220;
        ks[mi(2, 0, 2)] = p.k202;
        ks[mi(0, 2, 2)] = p.k022;
        ks[mi(2, 1, 1)] = p.k211;
        ks[mi(1, 2, 1)] = p.k121;
        ks[mi(1, 1, 2)] = p.k112;
        ks[mi(2, 2, 2)] = product6(&ks, rho);
    } else {
        // Cumulants before the collision, from the full central moments about `u`, or about
        // `w` when the force acts on them too (see `Col::force_third`).
        let m = forward(lat, df, if par.force_third { &w } else { &u });
        let mut k = [0.0; Q];
        for c in 0..3 {
            for bb in 0..3 {
                for aa in 0..3 {
                    k[mi(aa, bb, c)] = m[mi(aa, bb, c)] + rest(aa, bb, c);
                }
            }
        }
        let p = products(&k, rho);
        let c4 = [
            k[mi(2, 2, 0)] - p.k220,
            k[mi(2, 0, 2)] - p.k202,
            k[mi(0, 2, 2)] - p.k022,
            k[mi(2, 1, 1)] - p.k211,
            k[mi(1, 2, 1)] - p.k121,
            k[mi(1, 1, 2)] - p.k112,
        ];
        let c5 = [
            k[mi(1, 2, 2)] - p.k122,
            k[mi(2, 1, 2)] - p.k212,
            k[mi(2, 2, 1)] - p.k221,
        ];
        let c6 = k[mi(2, 2, 2)] - product6(&k, rho);

        for (aa, bb, c) in THIRD_ORDER {
            let keep3 = if (aa, bb, c) == (1, 1, 1) {
                keep_111
            } else {
                keep[0]
            };
            ks[mi(aa, bb, c)] = keep3 * k[mi(aa, bb, c)];
        }
        let ps = products(&ks, rho);
        ks[mi(2, 2, 0)] = keep[1] * c4[0] + ps.k220;
        ks[mi(2, 0, 2)] = keep[1] * c4[1] + ps.k202;
        ks[mi(0, 2, 2)] = keep[1] * c4[2] + ps.k022;
        ks[mi(2, 1, 1)] = keep[1] * c4[3] + ps.k211;
        ks[mi(1, 2, 1)] = keep[1] * c4[4] + ps.k121;
        ks[mi(1, 1, 2)] = keep[1] * c4[5] + ps.k112;
        ks[mi(1, 2, 2)] = keep[2] * c5[0] + ps.k122;
        ks[mi(2, 1, 2)] = keep[2] * c5[1] + ps.k212;
        ks[mi(2, 2, 1)] = keep[2] * c5[2] + ps.k221;
        ks[mi(2, 2, 2)] = keep[3] * c6 + product6(&ks, rho);
    }

    // Back to deviations of central moments, then to populations (section 6).
    let mut ms = [0.0; Q];
    for c in 0..3 {
        for bb in 0..3 {
            for aa in 0..3 {
                ms[mi(aa, bb, c)] = ks[mi(aa, bb, c)] - rest(aa, bb, c);
            }
        }
    }
    // The deviation of the zeroth moment is known without cancellation.
    ms[mi(0, 0, 0)] = drho;
    let mut f = backward(lat, &ms, &u, None);

    if par.post_correction {
        post_correction(df, &mut f, rho, &kick);
    }
    Out { f, drho, u }
}

/// Section 6.1: the mismatch of mass and momentum of the change `f° - f` (the latter against
/// `rho k`, `k = u - w` the kick of the body force) goes back into the rest and the axis
/// populations.
fn post_correction(df: &[f64; Q], f: &mut [f64; Q], rho: f64, kick: &[f64; 3]) {
    let mut d = [0.0; Q];
    for q in 0..Q {
        d[q] = f[q] - df[q];
    }
    let mut r0 = 0.0;
    for v in &d {
        r0 += v;
    }
    let mut r = [0.0; 3];
    for a in 0..3 {
        let mut s = 0.0;
        for q in 0..Q {
            match C[q][a] {
                1 => s += d[q],
                -1 => s -= d[q],
                _ => {}
            }
        }
        r[a] = s - rho * kick[a];
    }
    const PLUS: [usize; 3] = [14, 16, 22];
    const MINUS: [usize; 3] = [12, 10, 4];
    for a in 0..3 {
        d[PLUS[a]] -= 0.5 * r[a];
        d[MINUS[a]] += 0.5 * r[a];
    }
    d[13] -= r0;
    for q in 0..Q {
        f[q] = df[q] + d[q];
    }
}

/// Equilibrium `rho * phi_x phi_y phi_z` divided by `rho`, for the velocity `u`.
pub fn unit_equilibrium(u: &[f64; 3], q: usize) -> f64 {
    let phi = |v: f64, c: i32| match c {
        -1 => (v * v - v + 1.0 / 3.0) * 0.5,
        0 => 2.0 / 3.0 - v * v,
        _ => (v * v + v + 1.0 / 3.0) * 0.5,
    };
    phi(u[0], C[q][0]) * phi(u[1], C[q][1]) * phi(u[2], C[q][2])
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_ref::{Params, equilibrium};

    fn rng(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    fn sample(seed: &mut u64) -> ([f64; Q], Gradients<f64>) {
        let lat = Lattice::<f64>::new();
        let u = [0.08 * rng(seed), 0.08 * rng(seed), 0.08 * rng(seed)];
        let mut f = equilibrium(&lat, 1.0 + 0.02 * rng(seed), &u);
        for v in f.iter_mut() {
            *v += 2e-3 * rng(seed);
        }
        let mut g = Gradients::zero();
        for a in 0..3 {
            for v in g.u[a].iter_mut() {
                *v = 0.01 * rng(seed);
            }
            g.rho[a] = 0.01 * rng(seed);
        }
        (f, g)
    }

    /// With the default switches the operator is that of `lbm-ref`.
    #[test]
    fn default_switches_agree_with_lbm_ref() {
        let lat = Lattice::<f64>::new();
        let mut seed = 11;
        let mut worst = 0.0f64;
        for case in 0..200 {
            let (f, g) = sample(&mut seed);
            let nu = [1e-5, 1e-3, 3e-2][case % 3];
            let sigma = [0.98, 0.9, 1.0, 0.5][case % 4];
            // a constant force, one that changes (a_prev != a), none
            let force = match case % 5 {
                0 => CellForce::uniform([1e-4, -2e-4, 3e-5], [1e-4, -2e-4, 3e-5]),
                1 => CellForce::uniform([8e-5, -2e-4, 0.0], [1e-4, -2e-4, 3e-5]),
                _ => CellForce::none(),
            };
            let reference = Params {
                sigma,
                c_wale: 0.0,
                ..Params::new(nu, 0.6)
            };
            let mine = Col::spec(nu).with_sigma(sigma);
            let want = lbm_ref::collide(&lat, &f, Some(&g), &force, &reference);
            let got = collide(&lat, &f, &g, &force, &mine);
            for q in 0..Q {
                worst = worst.max((want.f[q] - got.f[q]).abs());
            }
            // has_grad off against grad = None
            let want = lbm_ref::collide(&lat, &f, None, &force, &reference);
            let got = collide(
                &lat,
                &f,
                &g,
                &force,
                &Col {
                    has_grad: false,
                    ..mine
                },
            );
            for q in 0..Q {
                worst = worst.max((want.f[q] - got.f[q]).abs());
            }
        }
        println!(
            "largest |f*(lbm-stab) - f*(lbm-ref)| over 400 collisions: {worst:.2e} (limit 2e-15)"
        );
        assert!(worst < 2e-15);
    }

    /// The general path (cumulants computed before the collision) with all rates 1 gives the
    /// same result as the short path, and with rate 0 for every order above two and no
    /// relaxation of the stress the collision changes nothing.
    #[test]
    fn higher_cumulant_path_is_consistent() {
        let lat = Lattice::<f64>::new();
        let mut seed = 5;
        let mut worst_same = 0.0f64;
        let mut worst_identity = 0.0f64;
        for _ in 0..100 {
            let (f, g) = sample(&mut seed);
            let base = Col {
                post_correction: false,
                ..Col::spec(1e-3)
            };
            let short = collide(&lat, &f, &g, &CellForce::none(), &base);
            // A rate one rounding step below 1 takes the general path.
            let long = collide(
                &lat,
                &f,
                &g,
                &CellForce::none(),
                &Col {
                    omega_high: [1.0, 1.0, 1.0, 0.999_999_999_999_999_9],
                    ..base
                },
            );
            for q in 0..Q {
                worst_same = worst_same.max((short.f[q] - long.f[q]).abs());
            }
            // Identity: nothing relaxes. omega1 = omega2 = 0 needs nu = infinity, so use
            // the override for omega2 and a huge viscosity for omega1.
            let frozen = Col {
                nu: 1e300,
                omega2: Some(0.0),
                has_grad: false,
                galilean: false,
                omega_high: [0.0; 4],
                omega_111: 0.0,
                post_correction: false,
                ..base
            };
            let same = collide(&lat, &f, &g, &CellForce::none(), &frozen);
            for q in 0..Q {
                worst_identity = worst_identity.max((same.f[q] - f[q]).abs());
            }
        }
        println!(
            "general path against short path: {worst_same:.2e}; frozen collision against its input: \
             {worst_identity:.2e} (limits 1e-14)"
        );
        assert!(worst_same < 1e-14);
        assert!(worst_identity < 1e-14);
    }
}
