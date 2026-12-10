//! Populations from density, velocity and their gradients: `docs/spec/reconstruct.md`.
//!
//! Everything here is per cell and does not care where the gradients come from, so the same
//! functions serve the start from an external solution and the coupling of refinement
//! levels. All quantities are in lattice units of the level the cell belongs to.
//!
//! The reconstructed state is the stored, pre-collision state of `docs/spec/collision.md`:
//! second-order central moments at the value a developed flow holds before the collision,
//! every cumulant of third order and higher at its equilibrium value zero.

use lbm_core::Q;
use rayon::prelude::*;

use crate::target::{Target, Topology};

/// Finite-difference inputs of the reconstruction, in the convention of the collision spec.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Gradients {
    /// Velocity gradient `u[a][b] = d u_b / d x_a`.
    pub u: [[f64; 3]; 3],
    /// Density gradient `rho[a] = d rho / d x_a`.
    pub rho: [f64; 3],
}

/// Relaxation rates of the second-order moments (collision spec section 4.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    /// Shear rate `omega1 = 1 / (3 (nu + nu_t) + 1/2)`.
    pub omega1: f64,
    /// Bulk rate `omega2 = 1 / (9 zeta / 2 + 1/2)`.
    pub omega2: f64,
}

impl Rates {
    /// Rates for the molecular viscosity `nu`, the bulk ratio `r_zeta = zeta / nu` and the
    /// subgrid viscosity `nu_t`. `omega2`, when given, replaces the value derived from the
    /// bulk ratio, as in the collision.
    pub fn new(nu: f64, bulk_ratio: f64, omega2: Option<f64>, nu_t: f64) -> Self {
        let nu_eff = nu + nu_t;
        let omega1 = 1.0 / (3.0 * nu_eff + 0.5);
        let omega2 = omega2.unwrap_or_else(|| 1.0 / (4.5 * bulk_ratio * nu_eff + 0.5));
        Rates { omega1, omega2 }
    }
}

/// WALE subgrid viscosity of collision spec section 8 for the gradient
/// `grad[a][b] = d u_b / d x_a`; the filter width is one cell.
pub fn wale(grad: &[[f64; 3]; 3], c_w: f64) -> f64 {
    if c_w == 0.0 {
        return 0.0;
    }
    // g(i, j) = d u_i / d x_j
    let g = |i: usize, j: usize| grad[j][i];
    let mut g2 = [[0.0f64; 3]; 3];
    for (i, row) in g2.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = g(i, 0) * g(0, j) + g(i, 1) * g(1, j) + g(i, 2) * g(2, j);
        }
    }
    let trace_third = (g2[0][0] + g2[1][1] + g2[2][2]) / 3.0;
    let (mut ss, mut sdsd) = (0.0, 0.0);
    for i in 0..3 {
        for j in 0..3 {
            let s = 0.5 * (g(i, j) + g(j, i));
            let mut sd = 0.5 * (g2[i][j] + g2[j][i]);
            if i == j {
                sd -= trace_third;
            }
            ss += s * s;
            sdsd += sd * sd;
        }
    }
    let op1 = sdsd * sdsd.sqrt();
    let op2 = ss * ss * ss.sqrt() + sdsd * sdsd.sqrt().sqrt();
    c_w * c_w * op1 / (op2 + 1e-30)
}

/// Non-equilibrium second-order central moments of the stored state, in the order
/// xx, yy, zz, xy, xz, yz (`reconstruct.md` section 3): the fixed point, to first order in
/// the gradients, of streaming followed by the relaxation of collision spec section 4.4.
pub fn stored_stress(rho: f64, u: &[f64; 3], grad: &Gradients, rates: &Rates) -> [f64; 6] {
    let g = &grad.u;
    let (w1, w2) = (rates.omega1, rates.omega2);
    let u2 = [u[0] * u[0], u[1] * u[1], u[2] * u[2]];
    // Unknowns D_a, the diagonal velocity gradients the collision reads from the moments:
    //   D_a (1 - (9/2)(1 - w1/2) u_a^2) - (3/4)(w1 - w2) sum_b u_b^2 D_b
    //     = G_aa (1 - (9/2) u_a^2) - (3 / (2 rho)) u_a^3 grho_a
    let mut m = [[0.0f64; 3]; 3];
    let mut rhs = [0.0f64; 3];
    for a in 0..3 {
        for b in 0..3 {
            m[a][b] = -0.75 * (w1 - w2) * u2[b];
        }
        m[a][a] += 1.0 - 4.5 * (1.0 - 0.5 * w1) * u2[a];
        rhs[a] = g[a][a] * (1.0 - 4.5 * u2[a]) - 1.5 / rho * u2[a] * u[a] * grad.rho[a];
    }
    let d = solve3(&m, &rhs);
    let dm = (d[0] + d[1] + d[2]) / 3.0;
    let diag = |a: usize| -2.0 * rho / (3.0 * w1) * (d[a] - dm) - 2.0 * rho / (3.0 * w2) * dm;
    let cs = -rho / (3.0 * w1);
    [
        diag(0),
        diag(1),
        diag(2),
        cs * (g[0][1] + g[1][0]),
        cs * (g[0][2] + g[2][0]),
        cs * (g[1][2] + g[2][1]),
    ]
}

/// The finite-difference stress `N^FD` of collision spec section 4.3, which the collision
/// blends into the kinetic stress. It is [`stored_stress`] expanded to second order in the
/// velocity: the two differ on the diagonal by terms of order `u^4` times the gradient
/// (`reconstruct.md` section 3.4). Kept for measuring that difference.
pub fn fd_stress(rho: f64, u: &[f64; 3], grad: &Gradients, rates: &Rates) -> [f64; 6] {
    let g = &grad.u;
    let (w1, w2) = (rates.omega1, rates.omega2);
    let tr = g[0][0] + g[1][1] + g[2][2];
    let cs = -rho / (3.0 * w1);
    let cd = 2.0 * cs;
    let cb = -2.0 * rho / (9.0 * w2) * tr;
    let r = [0, 1, 2].map(|a| u[a] * u[a] * u[a] * grad.rho[a]);
    let rm = (r[0] + r[1] + r[2]) / 3.0;
    let diag = |a: usize| {
        cd * (g[a][a] - tr / 3.0)
            + cb
            + 1.5 * rho * u[a] * u[a] * g[a][a]
            + (r[a] - rm) / w1
            + rm / w2
    };
    [
        diag(0),
        diag(1),
        diag(2),
        cs * (g[0][1] + g[1][0]),
        cs * (g[0][2] + g[2][0]),
        cs * (g[1][2] + g[2][1]),
    ]
}

/// Solves a 3x3 system by Cramer's rule. The matrices met here are close to the identity.
fn solve3(m: &[[f64; 3]; 3], b: &[f64; 3]) -> [f64; 3] {
    let det3 = |c: [[f64; 3]; 3]| {
        c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1])
            - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0])
            + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0])
    };
    let det = det3(*m);
    [0, 1, 2].map(|k| {
        let mut c = *m;
        for row in 0..3 {
            c[row][k] = b[row];
        }
        det3(c) / det
    })
}

/// One-dimensional weights for the velocities -1, 0, +1.
const W1: [(i64, i64); 3] = [(1, 6), (2, 3), (1, 6)];
/// One-dimensional rest-state central moments of order 0, 1, 2.
const G1: [(i64, i64); 3] = [(1, 1), (0, 1), (1, 3)];

/// Index of the moment of order `(a, b, c)`, and of the population with velocity indices
/// `(a, b, c)`.
const fn mi(a: usize, b: usize, c: usize) -> usize {
    a + 3 * b + 9 * c
}

/// The constant `K` of line `u + 3 v` of the pass along `axis` (collision spec section 6),
/// each a single rounding of its rational value.
fn line_k(axis: usize, u: usize, v: usize) -> f64 {
    let (p, q) = match axis {
        0 => (G1[u], G1[v]),
        1 => (W1[u], G1[v]),
        _ => (W1[u], W1[v]),
    };
    (p.0 * q.0) as f64 / (p.1 * q.1) as f64
}

/// The three array positions of line `u + 3 v` of the pass along `axis`.
fn line_idx(axis: usize, u: usize, v: usize) -> [usize; 3] {
    match axis {
        0 => [mi(0, u, v), mi(1, u, v), mi(2, u, v)],
        1 => [mi(u, 0, v), mi(u, 1, v), mi(u, 2, v)],
        _ => [mi(u, v, 0), mi(u, v, 1), mi(u, v, 2)],
    }
}

/// Lines, counted from line 0, that carry the momentum of an axis out of its pass, and the
/// line of each pass that is closed (collision spec section 6.1).
const CARRY: [usize; 3] = [1, 3, 9];
const CLOSE: [usize; 3] = [0, 1, 4];

/// Inverse transform with the momentum closure: central-moment deviations about `u` to
/// population deviations (collision spec sections 6 and 6.1).
fn backward(m: &[f64; Q], u: &[f64; 3], mom: &[f64; 3]) -> [f64; Q] {
    let mut f = *m;
    for axis in 0..3 {
        let ua = u[axis];
        for line in 0..9 {
            if line == CLOSE[axis] {
                continue;
            }
            let idx = line_idx(axis, line % 3, line / 3);
            let k = line_k(axis, line % 3, line / 3);
            let (m0, m1, m2) = (f[idx[0]], f[idx[1]], f[idx[2]]);
            let two_u = 2.0 * ua;
            f[idx[0]] = 0.5 * ((m0 + k) * (ua * ua - ua) + m1 * (two_u - 1.0) + m2);
            f[idx[2]] = 0.5 * ((m0 + k) * (ua * ua + ua) + m1 * (two_u + 1.0) + m2);
            f[idx[1]] = m0 * (1.0 - ua * ua) - two_u * m1 - m2 - k * ua * ua;
        }
        let mut d = mom[axis];
        for line in 0..CARRY[axis] {
            if line != CLOSE[axis] {
                let idx = line_idx(axis, line % 3, line / 3);
                d -= f[idx[2]] - f[idx[0]];
            }
        }
        let line = CLOSE[axis];
        let idx = line_idx(axis, line % 3, line / 3);
        let k = line_k(axis, line % 3, line / 3);
        let (m0, m1, m2) = (f[idx[0]], f[idx[1]], f[idx[2]]);
        let s = (m0 + k) * ua * ua + 2.0 * ua * m1 + m2;
        f[idx[0]] = 0.5 * (s - d);
        f[idx[1]] = m0 - s;
        f[idx[2]] = 0.5 * (s + d);
    }
    f
}

/// Population deviations `f - w` of the stored state with density deviation `drho`,
/// collision velocity `u`, non-equilibrium second moments `n` (order xx, yy, zz, xy, xz, yz)
/// and body-force kick `kick` (`reconstruct.md` sections 4 and 5, `docs/spec/force.md` 3):
/// the distribution is built about the stored velocity `v = u - kick` with zero first central
/// moments, `n` about `v`. `kick` is the `u - w` of the first step the state meets: half the
/// acceleration at the start of a run ([`Model::kick`]), `(a_prev + a) / 2` of a uniform
/// force inside one.
///
/// The result has exactly the density `1 + drho`; its momentum is `rho (u - kick)` to
/// rounding, so the macroscopic pass of the solver returns `u`.
pub fn populations(drho: f64, u: &[f64; 3], n: &[f64; 6], kick: &[f64; 3]) -> [f64; Q] {
    let third = 1.0 / 3.0;
    let ninth = 1.0 / 9.0;
    let rho = 1.0 + drho;
    let v = [0, 1, 2].map(|k| u[k] - kick[k]);
    let a = n[0] + drho * third;
    let b = n[1] + drho * third;
    let c = n[2] + drho * third;
    let (p, q, r) = (n[3], n[4], n[5]);

    let mut m = [0.0f64; Q];
    m[mi(0, 0, 0)] = drho;
    // The first central moments about the stored velocity are zero.
    m[mi(2, 0, 0)] = a;
    m[mi(0, 2, 0)] = b;
    m[mi(0, 0, 2)] = c;
    m[mi(1, 1, 0)] = p;
    m[mi(1, 0, 1)] = q;
    m[mi(0, 1, 1)] = r;
    let a2 = (a * b + 2.0 * (p * p) + (a + b) * third - drho * ninth) / rho;
    let b2 = (a * c + 2.0 * (q * q) + (a + c) * third - drho * ninth) / rho;
    let c2 = (b * c + 2.0 * (r * r) + (b + c) * third - drho * ninth) / rho;
    let d1 = ((a + third) * r + 2.0 * (p * q)) / rho;
    let d2 = ((b + third) * q + 2.0 * (p * r)) / rho;
    let d3 = ((c + third) * p + 2.0 * (q * r)) / rho;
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
        + 4.0 * (r * d1 + q * d2 + p * d3))
        / rho;
    let t2 = (16.0 * (p * q * r)
        + 4.0 * (q * q * b + r * r * a + p * p * c)
        + 4.0 / 3.0 * (p * p + q * q + r * r)
        + 2.0 * (a * b * c)
        + 2.0 / 3.0 * (a * b + b * c + c * a)
        + 2.0 / 9.0 * (a + b + c))
        / (rho * rho);
    let t3 = (drho - drho * drho) / 27.0 / (rho * rho);
    m[mi(2, 2, 2)] = t1 - t2 + t3;

    let mom = [0, 1, 2].map(|k| rho * v[k]);
    backward(&m, &v, &mom)
}

/// Equilibrium deviations for the density deviation `drho` and the velocity `u`.
pub fn equilibrium(drho: f64, u: &[f64; 3]) -> [f64; Q] {
    populations(drho, u, &[0.0; 6], &[0.0; 3])
}

/// The stored state of one cell from its density deviation, velocity, gradients, body-force
/// kick and relaxation rates: [`stored_stress`] followed by [`populations`].
pub fn reconstruct(
    drho: f64,
    u: &[f64; 3],
    grad: &Gradients,
    kick: &[f64; 3],
    rates: &Rates,
) -> [f64; Q] {
    let n = stored_stress(1.0 + drho, u, grad, rates);
    populations(drho, u, &n, kick)
}

/// Density deviation, velocity and non-equilibrium second moments (order xx, yy, zz, xy,
/// xz, yz) of a set of population deviations: collision spec sections 3 and 4.1. This is
/// the inverse of [`populations`] on the moments it sets: `u = j / rho + kick`, `n` about
/// the stored velocity `j / rho` (`docs/spec/force.md` 2.2).
pub fn moments(df: &[f64; Q], kick: &[f64; 3]) -> (f64, [f64; 3], [f64; 6]) {
    let mut drho = 0.0;
    let mut j = [0.0f64; 3];
    let mut p = [0.0f64; 6];
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    for (q, &v) in df.iter().enumerate() {
        let c = lbm_core::C[q];
        drho += v;
        for a in 0..3 {
            j[a] += f64::from(c[a]) * v;
        }
        for (k, &(a, b)) in PAIRS.iter().enumerate() {
            p[k] += f64::from(c[a] * c[b]) * v;
        }
    }
    let rho = 1.0 + drho;
    let v = [0, 1, 2].map(|a| j[a] / rho);
    let u = [0, 1, 2].map(|a| v[a] + kick[a]);
    let mut n = [0.0f64; 6];
    for (k, &(a, b)) in PAIRS.iter().enumerate() {
        n[k] = p[k] - v[a] * j[b] - v[b] * j[a] + rho * v[a] * v[b];
        if a == b {
            n[k] -= drho / 3.0;
        }
    }
    (drho, u, n)
}

/// Properties of the fluid and of the operator that the stored state depends on, in lattice
/// units of the target level. They are the parameters of the collision with the same names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Model {
    /// Molecular kinematic viscosity.
    pub nu: f64,
    /// Bulk-to-shear viscosity ratio `r_zeta`.
    pub bulk_ratio: f64,
    /// Bulk relaxation rate; when set it replaces the value derived from `bulk_ratio`.
    pub omega2: Option<f64>,
    /// WALE constant; zero switches the subgrid model off.
    pub c_wale: f64,
    /// Body-force acceleration at the first step.
    pub accel: [f64; 3],
}

impl Model {
    /// A fluid with viscosity `nu` and bulk ratio `bulk_ratio`, the WALE constant of the
    /// collision spec (0.325) and no body force.
    pub fn new(nu: f64, bulk_ratio: f64) -> Self {
        Model {
            nu,
            bulk_ratio,
            omega2: None,
            c_wale: 0.325,
            accel: [0.0; 3],
        }
    }

    /// The kick `u - w` of the first step of a run started from a reconstructed state: half
    /// the acceleration, since such a state has no remaining half step of an earlier force
    /// (`docs/spec/force.md` 2.1, `a_-1 = 0`).
    pub fn kick(&self) -> [f64; 3] {
        self.accel.map(|a| 0.5 * a)
    }

    /// Relaxation rates of a cell with the velocity gradient `grad_u`, with the subgrid
    /// viscosity the collision computes from the same gradient.
    pub fn rates(&self, grad_u: &[[f64; 3]; 3]) -> Rates {
        Rates::new(
            self.nu,
            self.bulk_ratio,
            self.omega2,
            wale(grad_u, self.c_wale),
        )
    }
}

/// The stored state of every fluid cell of `target` from the macroscopic values
/// `mac[cell] = [drho, u_x, u_y, u_z]`, with the gradients taken on the target grid
/// (`reconstruct.md` section 6). Cells that are not fluid get zeros.
///
/// With `equilibrium_only` the non-equilibrium part is left out; this exists to measure
/// what the reconstruction is worth.
pub fn field(
    target: &Target,
    topology: &Topology,
    mac: &[[f64; 4]],
    model: &Model,
    equilibrium_only: bool,
) -> Vec<[f64; Q]> {
    field_and_divergence(target, topology, mac, model, equilibrium_only).0
}

/// [`field`] together with the divergence of the velocity `G[0][0] + G[1][1] + G[2][2]` of
/// every cell on the target grid.
pub fn field_and_divergence(
    target: &Target,
    topology: &Topology,
    mac: &[[f64; 4]],
    model: &Model,
    equilibrium_only: bool,
) -> (Vec<[f64; Q]>, Vec<f64>) {
    (0..target.len())
        .into_par_iter()
        .map(|i| {
            if !target.is_fluid(i) {
                return ([0.0; Q], 0.0);
            }
            let m = mac[i];
            let u = [m[1], m[2], m[3]];
            let grad = target.gradient(topology, mac, i);
            let div = grad.u[0][0] + grad.u[1][1] + grad.u[2][2];
            let f = if equilibrium_only {
                populations(m[0], &u, &[0.0; 6], &model.kick())
            } else {
                reconstruct(m[0], &u, &grad, &model.kick(), &model.rates(&grad.u))
            };
            (f, div)
        })
        .unzip()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_and_finite_difference_stress_agree_to_fourth_order_in_the_velocity() {
        let grad = Gradients {
            u: [
                [0.011, -0.004, 0.007],
                [0.002, -0.009, 0.013],
                [-0.006, 0.005, -0.001],
            ],
            rho: [0.003, -0.002, 0.001],
        };
        let rates = Rates::new(0.01, 0.6, None, 0.0);
        let mut last = f64::NAN;
        for scale in [0.2, 0.1, 0.05] {
            let u = [0.8 * scale, -0.6 * scale, 0.5 * scale];
            let a = stored_stress(1.02, &u, &grad, &rates);
            let b = fd_stress(1.02, &u, &grad, &rates);
            let diff = (0..6).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max);
            println!("|u| scale {scale}: largest difference {diff:.3e}");
            for k in 3..6 {
                assert_eq!(a[k], b[k]);
            }
            if last.is_finite() {
                let order = (last / diff).log2();
                println!("  order {order:.2} (expected 4, tolerance 0.3)");
                assert!((order - 4.0).abs() < 0.3);
            }
            last = diff;
        }
    }

    #[test]
    fn moments_invert_populations() {
        let u = [0.07, -0.03, 0.05];
        let n = [1e-3, -2e-3, 5e-4, 7e-4, -3e-4, 2e-4];
        let kick = [1e-4, -2e-4, 3e-4];
        let df = populations(0.013, &u, &n, &kick);
        let (drho, u2, n2) = moments(&df, &kick);
        println!(
            "drho error {:.2e}, u error {:.2e}, N error {:.2e} (tolerance 1e-15)",
            (drho - 0.013).abs(),
            (0..3).map(|a| (u[a] - u2[a]).abs()).fold(0.0, f64::max),
            (0..6).map(|k| (n[k] - n2[k]).abs()).fold(0.0, f64::max)
        );
        assert!((drho - 0.013).abs() < 1e-15);
        for a in 0..3 {
            assert!((u[a] - u2[a]).abs() < 1e-15);
        }
        for k in 0..6 {
            assert!((n[k] - n2[k]).abs() < 1e-15);
        }
    }
}
